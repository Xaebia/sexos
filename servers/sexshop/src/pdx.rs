// SPDX-License-Identifier: GPL-3.0-only
//! PDX dispatcher, wire framing, and caller authorization policy for Sexshop (`0x31C..=0x31E`).

use crate::transactions::SexshopService;
use crate::{OP_SEXSHOP_GRAFT, OP_SEXSHOP_PRUNE, OP_SEXSHOP_QUERY};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_pkg::catalogue::TrustPolicy;
use sex_pkg::journal::StoreBackend;

/// Canonical BOOT domain ID for Silk Shell (`sex_pdx::boot_routes::Svc::Shell`).
pub const SHELL_PD: u32 = 3;
/// Canonical BOOT domain ID for the primary Spindle terminal (`sex_pdx::app_catalog::SPINDLE_TARGETS[0]`).
pub const BOOT_SPINDLE_PD: u32 = 12;
/// All BOOT-reserved Spindle domain IDs (`sex_pdx::app_catalog::SPINDLE_TARGETS`).
pub const SPINDLE_PDS: &[u32] = &[12, 17, 24, 25, 26, 27, 28, 29, 40];
/// Kernel app-exit notification opcode (`sex_pdx::app_lifecycle::OP_APP_EXIT`).
pub const OP_APP_EXIT: u64 = 0x107;

/// Maximum number of dynamically granted PDs tracked simultaneously.
pub const MAX_GRANTED_PDS: usize = 64;
/// Maximum number of concurrent per-caller graft/trust staging sessions.
pub const MAX_STAGING_SESSIONS: usize = 4;
/// Maximum combined declared bytes across all active staging sessions (512 KiB).
pub const MAX_TOTAL_STAGED_BYTES: usize = 512 * 1024;
/// Maximum catalogue manifest size accepted over PDX (256 KiB).
pub const MAX_CATALOGUE_BYTES: usize = 256 * 1024;
/// Maximum detached signature size accepted over PDX (16 KiB — fits `HYBRID1:` Ed25519+ML-DSA-87).
pub const MAX_SIG_BYTES: usize = 16 * 1024;
/// Maximum `.sexpkg` archive size accepted over PDX staging (512 KiB).
pub const MAX_PKG_BYTES: usize = 512 * 1024;
/// Maximum icon payload size accepted over PDX staging (64 KiB).
pub const MAX_ICON_BYTES: usize = 64 * 1024;
/// Maximum package/repo name bytes accepted in staging.
pub const MAX_STAGED_NAME_BYTES: usize = 64;
/// Maximum hybrid verify key bytes accepted over PDX staging (4 KiB — fits 2624B Ed25519+ML-DSA-87).
pub const MAX_HYBRID_KEY_BYTES: usize = 4096;

/// Reply status bit: bit 63 == 1 denotes an error code, bit 63 == 0 denotes a success value.
pub const REPLY_ERR_BIT: u64 = 1u64 << 63;
pub const ERR_STORE_FAILED: u64 = REPLY_ERR_BIT | 1;
pub const ERR_NOT_FOUND: u64 = REPLY_ERR_BIT | 2;
pub const ERR_SESSION_LIMIT: u64 = REPLY_ERR_BIT | 12;
pub const ERR_DENIED: u64 = REPLY_ERR_BIT | 13;
pub const ERR_INVALID_REQUEST: u64 = REPLY_ERR_BIT | 22;
pub const ERR_PAYLOAD_TOO_LARGE: u64 = REPLY_ERR_BIT | 27;
pub const ERR_BAD_OFFSET: u64 = REPLY_ERR_BIT | 29;
pub const ERR_INCOMPLETE: u64 = REPLY_ERR_BIT | 74;

/// Returns `true` if `reply` encodes a PDX error code.
pub const fn is_reply_error(reply: u64) -> bool {
    (reply & REPLY_ERR_BIT) != 0
}

/// Extracts the error code when `is_reply_error(reply)` is `true`.
pub const fn reply_error_code(reply: u64) -> Option<u64> {
    if is_reply_error(reply) {
        Some(reply & !REPLY_ERR_BIT)
    } else {
        None
    }
}

// ── OP_SEXSHOP_GRAFT (`0x31C`) wire sub-operations ───────────────────────────
pub const GRAFT_SUBOP_BEGIN: u8 = 1;
pub const GRAFT_SUBOP_CHUNK: u8 = 2;
pub const GRAFT_SUBOP_COMMIT: u8 = 3;
pub const GRAFT_SUBOP_ABORT: u8 = 4;
pub const GRAFT_SUBOP_GRANT_PD: u8 = 5;
pub const GRAFT_SUBOP_REVOKE_PD: u8 = 6;
pub const GRAFT_SUBOP_ROLLBACK: u8 = 7;
pub const GRAFT_SUBOP_TRUST_HYBRID_BEGIN: u8 = 8;
pub const GRAFT_SUBOP_TRUST_HYBRID_COMMIT: u8 = 9;

/// Flag bit in `GRAFT_SUBOP_BEGIN`: keep previous version snapshot for rollback.
pub const GRAFT_FLAG_KEEP_PREVIOUS: u8 = 1;

// Staging sections for `GRAFT_SUBOP_CHUNK`.
pub const SECTION_CATALOGUE: u8 = 0;
pub const SECTION_SIG: u8 = 1;
pub const SECTION_PKG: u8 = 2;
pub const SECTION_ICON: u8 = 3;
pub const SECTION_PKG_NAME: u8 = 4;
pub const SECTION_REPO_NAME: u8 = 5;
pub const SECTION_HYBRID_KEY: u8 = 6;

// Dynamic PD grant tier codes for `GRAFT_SUBOP_GRANT_PD`.
pub const GRANT_TIER_READ_ONLY_AUDIT: u64 = 1;
pub const GRANT_TIER_PKG_GRANTED: u64 = 2;
pub const GRANT_TIER_SYSTEM_SEXSHOP: u64 = 3;

// ── OP_SEXSHOP_QUERY (`0x31E`) wire sub-operations ───────────────────────────
pub const QUERY_SUBOP_CAS_BYTES: u8 = 0;
pub const QUERY_SUBOP_INSTALLED_COUNT: u8 = 1;
pub const QUERY_SUBOP_METADATA_VERSION: u8 = 2;
pub const QUERY_SUBOP_CAS_BLOBS: u8 = 3;
pub const QUERY_SUBOP_ORPHAN_BYTES: u8 = 4;
pub const QUERY_SUBOP_COMMITTED_COUNTS: u8 = 5;

/// Caller privilege tier derived strictly from the kernel-stamped `caller_pd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallerPrivilege {
    /// Ordinary program without `+pkg` authority: mutation ops are always denied.
    Unprivileged,
    /// Read-only auditor: allowed `OP_SEXSHOP_QUERY` only.
    ReadOnlyAudit,
    /// Program explicitly launched by the person with `run +pkg`.
    PkgGranted,
    /// The system's own Patchwork / Sexshop frontend.
    SystemSexshop,
    /// Spindle (the person's terminal).
    Spindle,
}

/// Maps a kernel-stamped `caller_pd` to its privilege tier. Unknown callers are
/// always [`CallerPrivilege::Unprivileged`].
pub fn caller_for_pd(caller_pd: u32, spindle_pd: u32, sexshop_pd: u32) -> CallerPrivilege {
    if caller_pd != 0 && caller_pd == spindle_pd {
        CallerPrivilege::Spindle
    } else if caller_pd != 0 && caller_pd == sexshop_pd {
        CallerPrivilege::SystemSexshop
    } else {
        CallerPrivilege::Unprivileged
    }
}

/// Authoritative domain-to-privilege table backed by BOOT catalog Spindle PDs,
/// the Silk Shell coordinator PD, and bounded dynamic grants (`SystemSexshop`,
/// `PkgGranted`, `ReadOnlyAudit`) that are automatically revoked on app exit.
#[derive(Clone, Debug)]
pub struct CallerAuthority {
    shell_pd: u32,
    spindle_pds: Vec<u32>,
    grants: BTreeMap<u32, CallerPrivilege>,
}

impl CallerAuthority {
    /// Builds an authority table preloaded with SexOS's canonical BOOT Spindle PDs
    /// (`SPINDLE_PDS`) and Silk Shell coordinator (`SHELL_PD`), failing closed for
    /// all other domains until explicitly granted by Shell or Spindle.
    pub fn new_sexos_defaults() -> Self {
        Self::new(SHELL_PD, SPINDLE_PDS.to_vec(), 0)
    }

    /// Builds a custom authority table (primarily for unit tests or alternate topologies).
    pub fn new(shell_pd: u32, spindle_pds: Vec<u32>, sexshop_pd: u32) -> Self {
        let filtered_spindles: Vec<u32> = spindle_pds.into_iter().filter(|&pd| pd != 0).collect();
        let mut grants = BTreeMap::new();
        if sexshop_pd != 0 && !filtered_spindles.contains(&sexshop_pd) {
            grants.insert(sexshop_pd, CallerPrivilege::SystemSexshop);
        }
        Self {
            shell_pd,
            spindle_pds: filtered_spindles,
            grants,
        }
    }

    pub fn shell_pd(&self) -> u32 {
        self.shell_pd
    }

    pub fn spindle_pds(&self) -> &[u32] {
        &self.spindle_pds
    }

    pub fn granted_count(&self) -> usize {
        self.grants.len()
    }

    /// Classifies a kernel-stamped `caller_pd`. PD 0 and unknown PDs always fail closed
    /// as [`CallerPrivilege::Unprivileged`].
    pub fn classify(&self, caller_pd: u32) -> CallerPrivilege {
        if caller_pd == 0 {
            return CallerPrivilege::Unprivileged;
        }
        if self.spindle_pds.contains(&caller_pd) {
            return CallerPrivilege::Spindle;
        }
        self.grants
            .get(&caller_pd)
            .copied()
            .unwrap_or(CallerPrivilege::Unprivileged)
    }

    /// Only Silk Shell or a BOOT Spindle domain may grant or revoke dynamic PD privileges.
    pub fn can_manage_grants(&self, caller_pd: u32) -> bool {
        caller_pd != 0
            && (caller_pd == self.shell_pd || self.spindle_pds.contains(&caller_pd))
    }

    /// Grants `tier` (`ReadOnlyAudit`, `PkgGranted`, or `SystemSexshop`) to `target_pd`.
    /// Only Shell or Spindle may delegate authority; `Spindle` can never be dynamically granted.
    pub fn grant(
        &mut self,
        granter_pd: u32,
        target_pd: u32,
        tier: CallerPrivilege,
    ) -> Result<(), &'static str> {
        if !self.can_manage_grants(granter_pd) {
            return Err("denied: caller may not grant sexshop PD authority");
        }
        if target_pd == 0
            || target_pd == self.shell_pd
            || self.spindle_pds.contains(&target_pd)
        {
            return Err("invalid target PD for dynamic grant");
        }
        match tier {
            CallerPrivilege::ReadOnlyAudit
            | CallerPrivilege::PkgGranted
            | CallerPrivilege::SystemSexshop => {}
            CallerPrivilege::Spindle | CallerPrivilege::Unprivileged => {
                return Err("cannot dynamically grant Spindle or Unprivileged tier");
            }
        }
        if !self.grants.contains_key(&target_pd) && self.grants.len() >= MAX_GRANTED_PDS {
            return Err("dynamic PD grant table full");
        }
        self.grants.insert(target_pd, tier);
        Ok(())
    }

    /// Revokes any dynamic grant held by `target_pd`. Only Shell or Spindle may call this.
    pub fn revoke(&mut self, granter_pd: u32, target_pd: u32) -> Result<bool, &'static str> {
        if !self.can_manage_grants(granter_pd) {
            return Err("denied: caller may not revoke sexshop PD authority");
        }
        if target_pd == 0 {
            return Err("invalid target PD");
        }
        Ok(self.grants.remove(&target_pd).is_some())
    }

    /// Automatically revokes dynamic authority when the kernel reports an app exit (`OP_APP_EXIT`).
    pub fn revoke_on_exit(&mut self, exited_pd: u32) -> bool {
        if exited_pd == 0 {
            return false;
        }
        self.grants.remove(&exited_pd).is_some()
    }
}

/// Pure authorization policy checked before EVERY Sexshop PDX opcode.
pub fn authorize_op(op: u64, caller: CallerPrivilege) -> Result<(), &'static str> {
    match op {
        OP_SEXSHOP_GRAFT | OP_SEXSHOP_PRUNE => match caller {
            CallerPrivilege::Spindle
            | CallerPrivilege::SystemSexshop
            | CallerPrivilege::PkgGranted => Ok(()),
            CallerPrivilege::Unprivileged | CallerPrivilege::ReadOnlyAudit => {
                Err("denied: caller lacks +pkg privilege for sexshop mutation")
            }
        },
        OP_SEXSHOP_QUERY => match caller {
            CallerPrivilege::Spindle
            | CallerPrivilege::SystemSexshop
            | CallerPrivilege::PkgGranted
            | CallerPrivilege::ReadOnlyAudit => Ok(()),
            CallerPrivilege::Unprivileged => Err("denied: caller may not query sexshop store"),
        },
        _ => Err("invalid sexshop opcode"),
    }
}

/// Typed request payloads handled by [`dispatch`].
pub enum SexshopRequest<'a> {
    /// `OP_SEXSHOP_GRAFT` (`0x31C`).
    Graft {
        catalogue_bytes: &'a [u8],
        catalogue_sig: &'a [u8],
        policy: TrustPolicy,
        package_name: &'a str,
        pkg_bytes: &'a [u8],
        icon_bytes: Option<&'a [u8]>,
        keep_previous: bool,
    },
    /// `OP_SEXSHOP_PRUNE` (`0x31D`).
    Prune { name_or_program: &'a str },
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryMetadata { program: &'a str },
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryStats,
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryInstalled,
}

impl SexshopRequest<'_> {
    pub fn opcode(&self) -> u64 {
        match self {
            Self::Graft { .. } => OP_SEXSHOP_GRAFT,
            Self::Prune { .. } => OP_SEXSHOP_PRUNE,
            Self::QueryMetadata { .. } | Self::QueryStats | Self::QueryInstalled => OP_SEXSHOP_QUERY,
        }
    }
}

/// Reply returned by [`dispatch`] (`status == 0` means success, negative means error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SexshopReply {
    pub status: i64,
    pub tx_id: u64,
    pub bytes_freed: u64,
    pub cas_blobs: usize,
    pub cas_bytes: u64,
    pub orphan_bytes: u64,
    pub lines: Vec<String>,
}

impl SexshopReply {
    fn ok(
        tx_id: u64,
        bytes_freed: u64,
        stats: crate::transactions::ServiceStats,
        lines: Vec<String>,
    ) -> Self {
        Self {
            status: 0,
            tx_id,
            bytes_freed,
            cas_blobs: stats.cas_blobs,
            cas_bytes: stats.cas_bytes,
            orphan_bytes: stats.orphan_bytes,
            lines,
        }
    }

    fn err(status: i64, stats: crate::transactions::ServiceStats, msg: String) -> Self {
        Self {
            status,
            tx_id: 0,
            bytes_freed: 0,
            cas_blobs: stats.cas_blobs,
            cas_bytes: stats.cas_bytes,
            orphan_bytes: stats.orphan_bytes,
            lines: alloc::vec![msg],
        }
    }
}

/// Dispatches a Sexshop request after strictly validating opcode and caller privilege.
pub fn dispatch<B: StoreBackend>(
    service: &mut SexshopService<B>,
    caller: CallerPrivilege,
    req: SexshopRequest<'_>,
) -> SexshopReply {
    service.record_op();
    let op = req.opcode();
    if let Err(reason) = authorize_op(op, caller) {
        service.record_denied();
        return SexshopReply::err(-13, service.stats(), reason.to_string());
    }
    match req {
        SexshopRequest::Graft {
            catalogue_bytes,
            catalogue_sig,
            policy,
            package_name,
            pkg_bytes,
            icon_bytes,
            keep_previous,
        } => {
            // Never allow downgrade through the PDX graft RPC.
            match service.graft_from_catalogue(
                catalogue_bytes,
                catalogue_sig,
                policy,
                package_name,
                pkg_bytes,
                icon_bytes,
                false,
                keep_previous,
            ) {
                Ok(receipt) => SexshopReply::ok(
                    receipt.tx_id,
                    receipt.gc.freed_bytes,
                    service.stats(),
                    alloc::vec![format!(
                        "{} {} {} (dedup_reused={} new_blobs={} freed={})",
                        receipt.kind.as_str(),
                        receipt.name,
                        receipt.version,
                        receipt.dedup_blobs_reused,
                        receipt.new_blobs_written,
                        receipt.gc.freed_bytes
                    )],
                ),
                Err(e) => SexshopReply::err(-1, service.stats(), e.to_string()),
            }
        }
        SexshopRequest::Prune { name_or_program } => match service.prune(name_or_program) {
            Ok(receipt) => SexshopReply::ok(
                receipt.tx_id,
                receipt.gc.freed_bytes,
                service.stats(),
                alloc::vec![format!(
                    "pruned {} {} (removed_blobs={} freed={} remaining_bytes={})",
                    receipt.name,
                    receipt.version,
                    receipt.gc.removed_blobs,
                    receipt.gc.freed_bytes,
                    receipt.gc.remaining_bytes
                )],
            ),
            Err(e) => SexshopReply::err(-2, service.stats(), e.to_string()),
        },
        SexshopRequest::QueryMetadata { program } => match service.execution_metadata(program) {
            Some(meta) => SexshopReply::ok(0, 0, service.stats(), alloc::vec![meta.to_text()]),
            None => SexshopReply::err(-2, service.stats(), format!("not installed: {program}")),
        },
        SexshopRequest::QueryInstalled => {
            let lines = service
                .list_installed()
                .into_iter()
                .map(|m| {
                    format!(
                        "{} {} {} repo={} grants={}",
                        m.program,
                        m.name,
                        m.version,
                        m.repo,
                        m.grant_words()
                    )
                })
                .collect();
            SexshopReply::ok(0, 0, service.stats(), lines)
        }
        SexshopRequest::QueryStats => {
            let st = service.stats();
            SexshopReply::ok(
                0,
                0,
                st,
                alloc::vec![format!(
                    "ops={} denied={} grafts={} prunes={} rollbacks={} cas_blobs={} cas_bytes={} orphan_bytes={}",
                    st.ops_total,
                    st.denied_ops,
                    st.grafts_committed,
                    st.prunes_committed,
                    st.rollbacks_executed,
                    st.cas_blobs,
                    st.cas_bytes,
                    st.orphan_bytes
                )],
            )
        }
    }
}

// ── Wire helpers for register-based PDX IPC (arg0, arg1, arg2) ───────────────

/// Packs up to 16 ASCII bytes into two little-endian `u64` registers and returns `(w0, w1, len)`.
pub fn pack_inline_name(name: &str) -> Option<(u64, u64, usize)> {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 16 || !sex_pkg::valid_name(name) {
        return None;
    }
    let mut raw = [0u8; 16];
    raw[..bytes.len()].copy_from_slice(bytes);
    Some((
        u64::from_le_bytes(raw[0..8].try_into().ok()?),
        u64::from_le_bytes(raw[8..16].try_into().ok()?),
        bytes.len(),
    ))
}

/// Decodes a packed 1..=16 byte name from `(w0, w1, len)`, rejecting non-zero padding bytes
/// or invalid package/program names.
pub fn unpack_inline_name(w0: u64, w1: u64, len: usize) -> Option<String> {
    if len == 0 || len > 16 {
        return None;
    }
    let mut raw = [0u8; 16];
    raw[0..8].copy_from_slice(&w0.to_le_bytes());
    raw[8..16].copy_from_slice(&w1.to_le_bytes());
    if raw[len..].iter().any(|&b| b != 0) {
        return None;
    }
    let s = core::str::from_utf8(&raw[..len]).ok()?;
    if !sex_pkg::valid_name(s) {
        return None;
    }
    Some(s.to_string())
}

/// Encodes `(arg0, arg1, arg2)` for `OP_SEXSHOP_PRUNE`.
pub fn encode_prune_args(name: &str) -> Option<(u64, u64, u64)> {
    let (w0, w1, len) = pack_inline_name(name)?;
    Some((w0, w1, len as u64))
}

/// Encodes `(arg0, arg1, arg2)` for `OP_SEXSHOP_QUERY` metadata version lookup.
pub fn encode_query_metadata_args(program: &str) -> Option<(u64, u64, u64)> {
    let (w0, w1, len) = pack_inline_name(program)?;
    let arg0 = (QUERY_SUBOP_METADATA_VERSION as u64) | ((len as u64) << 16);
    Some((arg0, w0, w1))
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_BEGIN`.
pub fn encode_graft_begin_args(
    catalogue_len: u32,
    sig_len: u32,
    pkg_len: u32,
    icon_len: u32,
    keep_previous: bool,
) -> (u64, u64, u64) {
    let flags = if keep_previous { GRAFT_FLAG_KEEP_PREVIOUS } else { 0 };
    let arg0 = (GRAFT_SUBOP_BEGIN as u64) | ((flags as u64) << 8);
    let arg1 = (catalogue_len as u64) | ((sig_len as u64) << 32);
    let arg2 = (pkg_len as u64) | ((icon_len as u64) << 32);
    (arg0, arg1, arg2)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_CHUNK` (1..=16 bytes at `offset`).
pub fn encode_graft_chunk_args(section: u8, offset: u32, chunk: &[u8]) -> Option<(u64, u64, u64)> {
    if chunk.is_empty() || chunk.len() > 16 {
        return None;
    }
    let mut raw = [0u8; 16];
    raw[..chunk.len()].copy_from_slice(chunk);
    let arg0 = (GRAFT_SUBOP_CHUNK as u64)
        | ((section as u64) << 8)
        | ((chunk.len() as u64) << 16)
        | ((offset as u64) << 32);
    let arg1 = u64::from_le_bytes(raw[0..8].try_into().ok()?);
    let arg2 = u64::from_le_bytes(raw[8..16].try_into().ok()?);
    Some((arg0, arg1, arg2))
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_COMMIT`.
pub const fn encode_graft_commit_args() -> (u64, u64, u64) {
    (GRAFT_SUBOP_COMMIT as u64, 0, 0)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_ABORT`.
pub const fn encode_graft_abort_args() -> (u64, u64, u64) {
    (GRAFT_SUBOP_ABORT as u64, 0, 0)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_GRANT_PD` (Shell/Spindle only).
pub const fn encode_grant_pd_args(target_pd: u32, tier_code: u64) -> (u64, u64, u64) {
    (GRAFT_SUBOP_GRANT_PD as u64, target_pd as u64, tier_code)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_REVOKE_PD` (Shell/Spindle only).
pub const fn encode_revoke_pd_args(target_pd: u32) -> (u64, u64, u64) {
    (GRAFT_SUBOP_REVOKE_PD as u64, target_pd as u64, 0)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_ROLLBACK` (Spindle only).
pub fn encode_rollback_args(program: &str) -> Option<(u64, u64, u64)> {
    let (w0, w1, len) = pack_inline_name(program)?;
    let arg0 = (GRAFT_SUBOP_ROLLBACK as u64) | ((len as u64) << 16);
    Some((arg0, w0, w1))
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_TRUST_HYBRID_BEGIN` (Spindle only).
pub const fn encode_trust_hybrid_begin_args(key_len: u32) -> (u64, u64, u64) {
    (GRAFT_SUBOP_TRUST_HYBRID_BEGIN as u64, key_len as u64, 0)
}

/// Encodes `(arg0, arg1, arg2)` for `GRAFT_SUBOP_TRUST_HYBRID_COMMIT` (Spindle only).
pub const fn encode_trust_hybrid_commit_args() -> (u64, u64, u64) {
    (GRAFT_SUBOP_TRUST_HYBRID_COMMIT as u64, 0, 0)
}

#[derive(Clone, Debug)]
struct StagingSession {
    is_trust_key: bool,
    keep_previous: bool,
    expected_catalogue: usize,
    expected_sig: usize,
    expected_pkg: usize,
    expected_icon: usize,
    expected_hybrid_key: usize,
    catalogue: Vec<u8>,
    sig: Vec<u8>,
    pkg: Vec<u8>,
    icon: Vec<u8>,
    pkg_name: Vec<u8>,
    repo_name: Vec<u8>,
    hybrid_key: Vec<u8>,
}

impl StagingSession {
    fn new_graft(
        expected_catalogue: usize,
        expected_sig: usize,
        expected_pkg: usize,
        expected_icon: usize,
        keep_previous: bool,
    ) -> Self {
        Self {
            is_trust_key: false,
            keep_previous,
            expected_catalogue,
            expected_sig,
            expected_pkg,
            expected_icon,
            expected_hybrid_key: 0,
            catalogue: Vec::new(),
            sig: Vec::new(),
            pkg: Vec::new(),
            icon: Vec::new(),
            pkg_name: Vec::new(),
            repo_name: Vec::new(),
            hybrid_key: Vec::new(),
        }
    }

    fn new_trust_hybrid(expected_hybrid_key: usize) -> Self {
        Self {
            is_trust_key: true,
            keep_previous: false,
            expected_catalogue: 0,
            expected_sig: 0,
            expected_pkg: 0,
            expected_icon: 0,
            expected_hybrid_key,
            catalogue: Vec::new(),
            sig: Vec::new(),
            pkg: Vec::new(),
            icon: Vec::new(),
            pkg_name: Vec::new(),
            repo_name: Vec::new(),
            hybrid_key: Vec::new(),
        }
    }

    fn declared_budget(&self) -> usize {
        if self.is_trust_key {
            self.expected_hybrid_key
        } else {
            self.expected_catalogue
                .saturating_add(self.expected_sig)
                .saturating_add(self.expected_pkg)
                .saturating_add(self.expected_icon)
                .saturating_add(2 * MAX_STAGED_NAME_BYTES)
        }
    }
}

/// Complete register-based PDX server wrapping [`SexshopService`] and [`CallerAuthority`],
/// shared identically between bare-metal `x86_64-sex` (`main.rs`) and host unit tests.
pub struct PdxServer<B: StoreBackend> {
    service: SexshopService<B>,
    authority: CallerAuthority,
    sessions: BTreeMap<u32, StagingSession>,
}

impl<B: StoreBackend> PdxServer<B> {
    pub fn new(service: SexshopService<B>, authority: CallerAuthority) -> Self {
        Self {
            service,
            authority,
            sessions: BTreeMap::new(),
        }
    }

    pub fn service(&self) -> &SexshopService<B> {
        &self.service
    }

    pub fn service_mut(&mut self) -> &mut SexshopService<B> {
        &mut self.service
    }

    pub fn authority(&self) -> &CallerAuthority {
        &self.authority
    }

    pub fn authority_mut(&mut self) -> &mut CallerAuthority {
        &mut self.authority
    }

    pub fn active_staging_sessions(&self) -> usize {
        self.sessions.len()
    }

    fn total_declared_staged_excluding(&self, caller_pd: u32) -> usize {
        self.sessions
            .iter()
            .filter(|(&pd, _)| pd != caller_pd)
            .map(|(_, s)| s.declared_budget())
            .fold(0usize, usize::saturating_add)
    }

    /// Handles one incoming PDX message. Returns `Some(reply_word)` for client RPCs,
    /// or `None` for one-way kernel notices (`OP_APP_EXIT`).
    pub fn handle_message(
        &mut self,
        caller_pd: u32,
        type_id: u64,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> Option<u64> {
        // Kernel app-exit notification: revoke dynamic grants and drop any staged payload
        // for the exited PD so reused program rows never inherit authority or stale buffers.
        if type_id == OP_APP_EXIT && caller_pd == 0 {
            if let Ok(exited_pd) = u32::try_from(arg0) {
                if exited_pd != 0 {
                    self.authority.revoke_on_exit(exited_pd);
                    self.sessions.remove(&exited_pd);
                }
            }
            return None;
        }

        // Dynamic PD authority handover/revocation (`OP_SEXSHOP_GRAFT` subops 5 & 6):
        // strictly restricted to Silk Shell or BOOT Spindle domains.
        if type_id == OP_SEXSHOP_GRAFT {
            let subop = (arg0 & 0xFF) as u8;
            if subop == GRAFT_SUBOP_GRANT_PD || subop == GRAFT_SUBOP_REVOKE_PD {
                self.service.record_op();
                if arg0 >> 8 != 0 {
                    return Some(ERR_INVALID_REQUEST);
                }
                if !self.authority.can_manage_grants(caller_pd) {
                    self.service.record_denied();
                    return Some(ERR_DENIED);
                }
                let Ok(target_pd) = u32::try_from(arg1) else {
                    return Some(ERR_INVALID_REQUEST);
                };
                if subop == GRAFT_SUBOP_GRANT_PD {
                    let tier = match arg2 {
                        GRANT_TIER_READ_ONLY_AUDIT => CallerPrivilege::ReadOnlyAudit,
                        GRANT_TIER_PKG_GRANTED => CallerPrivilege::PkgGranted,
                        GRANT_TIER_SYSTEM_SEXSHOP => CallerPrivilege::SystemSexshop,
                        _ => return Some(ERR_INVALID_REQUEST),
                    };
                    return match self.authority.grant(caller_pd, target_pd, tier) {
                        Ok(()) => Some(0),
                        Err(_) => Some(ERR_INVALID_REQUEST),
                    };
                } else {
                    if arg2 != 0 {
                        return Some(ERR_INVALID_REQUEST);
                    }
                    return match self.authority.revoke(caller_pd, target_pd) {
                        Ok(removed) => {
                            self.sessions.remove(&target_pd);
                            Some(removed as u64)
                        }
                        Err(_) => Some(ERR_INVALID_REQUEST),
                    };
                }
            }
        }

        let priv_tier = self.authority.classify(caller_pd);
        if authorize_op(type_id, priv_tier).is_err() {
            self.service.record_op();
            self.service.record_denied();
            return Some(match type_id {
                OP_SEXSHOP_GRAFT | OP_SEXSHOP_PRUNE | OP_SEXSHOP_QUERY => ERR_DENIED,
                _ => ERR_INVALID_REQUEST,
            });
        }

        let reply = match type_id {
            OP_SEXSHOP_GRAFT => self.handle_graft(caller_pd, priv_tier, arg0, arg1, arg2),
            OP_SEXSHOP_PRUNE => self.handle_prune(priv_tier, arg0, arg1, arg2),
            OP_SEXSHOP_QUERY => self.handle_query(priv_tier, arg0, arg1, arg2),
            _ => ERR_INVALID_REQUEST,
        };
        Some(reply)
    }

    fn handle_graft(
        &mut self,
        caller_pd: u32,
        priv_tier: CallerPrivilege,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> u64 {
        let subop = (arg0 & 0xFF) as u8;
        match subop {
            GRAFT_SUBOP_BEGIN => {
                self.service.record_op();
                let flags = ((arg0 >> 8) & 0xFF) as u8;
                if (arg0 >> 16) != 0 || (flags & !GRAFT_FLAG_KEEP_PREVIOUS) != 0 {
                    return ERR_INVALID_REQUEST;
                }
                let cat_len = (arg1 & 0xFFFF_FFFF) as usize;
                let sig_len = (arg1 >> 32) as usize;
                let pkg_len = (arg2 & 0xFFFF_FFFF) as usize;
                let icon_len = (arg2 >> 32) as usize;
                if cat_len == 0 || sig_len == 0 || pkg_len == 0 {
                    return ERR_INVALID_REQUEST;
                }
                if cat_len > MAX_CATALOGUE_BYTES
                    || sig_len > MAX_SIG_BYTES
                    || pkg_len > MAX_PKG_BYTES
                    || icon_len > MAX_ICON_BYTES
                {
                    return ERR_PAYLOAD_TOO_LARGE;
                }
                if !self.sessions.contains_key(&caller_pd)
                    && self.sessions.len() >= MAX_STAGING_SESSIONS
                {
                    return ERR_SESSION_LIMIT;
                }
                let session = StagingSession::new_graft(
                    cat_len,
                    sig_len,
                    pkg_len,
                    icon_len,
                    (flags & GRAFT_FLAG_KEEP_PREVIOUS) != 0,
                );
                let other_bytes = self.total_declared_staged_excluding(caller_pd);
                if other_bytes.saturating_add(session.declared_budget()) > MAX_TOTAL_STAGED_BYTES {
                    return ERR_PAYLOAD_TOO_LARGE;
                }
                self.sessions.insert(caller_pd, session);
                0
            }
            GRAFT_SUBOP_TRUST_HYBRID_BEGIN => {
                self.service.record_op();
                if priv_tier != CallerPrivilege::Spindle {
                    self.service.record_denied();
                    return ERR_DENIED;
                }
                if (arg0 >> 8) != 0 || arg2 != 0 {
                    return ERR_INVALID_REQUEST;
                }
                let Ok(key_len) = usize::try_from(arg1) else {
                    return ERR_PAYLOAD_TOO_LARGE;
                };
                if key_len == 0 {
                    return ERR_INVALID_REQUEST;
                }
                if key_len > MAX_HYBRID_KEY_BYTES {
                    return ERR_PAYLOAD_TOO_LARGE;
                }
                if !self.sessions.contains_key(&caller_pd)
                    && self.sessions.len() >= MAX_STAGING_SESSIONS
                {
                    return ERR_SESSION_LIMIT;
                }
                let session = StagingSession::new_trust_hybrid(key_len);
                let other_bytes = self.total_declared_staged_excluding(caller_pd);
                if other_bytes.saturating_add(session.declared_budget()) > MAX_TOTAL_STAGED_BYTES {
                    return ERR_PAYLOAD_TOO_LARGE;
                }
                self.sessions.insert(caller_pd, session);
                0
            }
            GRAFT_SUBOP_CHUNK => {
                self.service.record_op();
                let section = ((arg0 >> 8) & 0xFF) as u8;
                let chunk_len = ((arg0 >> 16) & 0xFFFF) as usize;
                let offset = (arg0 >> 32) as usize;
                if chunk_len == 0 || chunk_len > 16 {
                    return ERR_INVALID_REQUEST;
                }
                let mut raw = [0u8; 16];
                raw[0..8].copy_from_slice(&arg1.to_le_bytes());
                raw[8..16].copy_from_slice(&arg2.to_le_bytes());
                if raw[chunk_len..].iter().any(|&b| b != 0) {
                    return ERR_INVALID_REQUEST;
                }
                let Some(session) = self.sessions.get_mut(&caller_pd) else {
                    return ERR_NOT_FOUND;
                };
                let (buf, max_len) = match (session.is_trust_key, section) {
                    (false, SECTION_CATALOGUE) => (&mut session.catalogue, session.expected_catalogue),
                    (false, SECTION_SIG) => (&mut session.sig, session.expected_sig),
                    (false, SECTION_PKG) => (&mut session.pkg, session.expected_pkg),
                    (false, SECTION_ICON) => (&mut session.icon, session.expected_icon),
                    (false, SECTION_PKG_NAME) => (&mut session.pkg_name, MAX_STAGED_NAME_BYTES),
                    (false, SECTION_REPO_NAME) => (&mut session.repo_name, MAX_STAGED_NAME_BYTES),
                    (true, SECTION_HYBRID_KEY) => {
                        (&mut session.hybrid_key, session.expected_hybrid_key)
                    }
                    _ => return ERR_INVALID_REQUEST,
                };
                if offset != buf.len() {
                    return ERR_BAD_OFFSET;
                }
                let Some(end) = offset.checked_add(chunk_len) else {
                    return ERR_PAYLOAD_TOO_LARGE;
                };
                if end > max_len {
                    return ERR_PAYLOAD_TOO_LARGE;
                }
                buf.extend_from_slice(&raw[..chunk_len]);
                buf.len() as u64
            }
            GRAFT_SUBOP_COMMIT => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let Some(session) = self.sessions.remove(&caller_pd) else {
                    self.service.record_op();
                    return ERR_NOT_FOUND;
                };
                if session.is_trust_key {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                if session.catalogue.len() != session.expected_catalogue
                    || session.sig.len() != session.expected_sig
                    || session.pkg.len() != session.expected_pkg
                    || session.icon.len() != session.expected_icon
                    || session.pkg_name.is_empty()
                {
                    self.service.record_op();
                    return ERR_INCOMPLETE;
                }
                let Ok(package_name) = core::str::from_utf8(&session.pkg_name) else {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                };
                if !sex_pkg::valid_name(package_name) {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let mut policy = TrustPolicy::ed25519([0u8; 32], 0);
                if !session.repo_name.is_empty() {
                    let Ok(repo) = core::str::from_utf8(&session.repo_name) else {
                        self.service.record_op();
                        return ERR_INVALID_REQUEST;
                    };
                    if !sex_pkg::valid_name(repo) {
                        self.service.record_op();
                        return ERR_INVALID_REQUEST;
                    }
                    policy = policy.with_repo(repo);
                }
                let icon = if session.expected_icon > 0 {
                    Some(session.icon.as_slice())
                } else {
                    None
                };
                let reply = dispatch(
                    &mut self.service,
                    priv_tier,
                    SexshopRequest::Graft {
                        catalogue_bytes: &session.catalogue,
                        catalogue_sig: &session.sig,
                        policy,
                        package_name,
                        pkg_bytes: &session.pkg,
                        icon_bytes: icon,
                        keep_previous: session.keep_previous,
                    },
                );
                if reply.status == 0 {
                    reply.tx_id & !REPLY_ERR_BIT
                } else if reply.status == -13 {
                    ERR_DENIED
                } else {
                    ERR_STORE_FAILED
                }
            }
            GRAFT_SUBOP_TRUST_HYBRID_COMMIT => {
                self.service.record_op();
                if priv_tier != CallerPrivilege::Spindle {
                    self.service.record_denied();
                    return ERR_DENIED;
                }
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    return ERR_INVALID_REQUEST;
                }
                let Some(session) = self.sessions.remove(&caller_pd) else {
                    return ERR_NOT_FOUND;
                };
                if !session.is_trust_key {
                    return ERR_INVALID_REQUEST;
                }
                if session.hybrid_key.len() != session.expected_hybrid_key {
                    return ERR_INCOMPLETE;
                }
                match self.service.trust_hybrid_key(&session.hybrid_key) {
                    Ok(()) => 0,
                    Err(_) => ERR_STORE_FAILED,
                }
            }
            GRAFT_SUBOP_ABORT => {
                self.service.record_op();
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    return ERR_INVALID_REQUEST;
                }
                self.sessions.remove(&caller_pd);
                0
            }
            GRAFT_SUBOP_ROLLBACK => {
                self.service.record_op();
                if priv_tier != CallerPrivilege::Spindle {
                    self.service.record_denied();
                    return ERR_DENIED;
                }
                if ((arg0 >> 8) & 0xFF) != 0 || (arg0 >> 24) != 0 {
                    return ERR_INVALID_REQUEST;
                }
                let name_len = ((arg0 >> 16) & 0xFF) as usize;
                let Some(program) = unpack_inline_name(arg1, arg2, name_len) else {
                    return ERR_INVALID_REQUEST;
                };
                match self.service.rollback(&program) {
                    Ok(receipt) => receipt.tx_id & !REPLY_ERR_BIT,
                    Err(sex_pkg::journal::StoreError::NotInstalled(_))
                    | Err(sex_pkg::journal::StoreError::NoPreviousVersion(_)) => ERR_NOT_FOUND,
                    Err(_) => ERR_STORE_FAILED,
                }
            }
            _ => {
                self.service.record_op();
                ERR_INVALID_REQUEST
            }
        }
    }

    fn handle_prune(
        &mut self,
        priv_tier: CallerPrivilege,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> u64 {
        if arg2 == 0 || arg2 > 16 {
            self.service.record_op();
            return ERR_INVALID_REQUEST;
        }
        let Some(name) = unpack_inline_name(arg0, arg1, arg2 as usize) else {
            self.service.record_op();
            return ERR_INVALID_REQUEST;
        };
        let reply = dispatch(
            &mut self.service,
            priv_tier,
            SexshopRequest::Prune {
                name_or_program: &name,
            },
        );
        if reply.status == 0 {
            reply.tx_id & !REPLY_ERR_BIT
        } else if reply.status == -13 {
            ERR_DENIED
        } else {
            ERR_NOT_FOUND
        }
    }

    fn handle_query(
        &mut self,
        priv_tier: CallerPrivilege,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> u64 {
        let subop = (arg0 & 0xFF) as u8;
        match subop {
            QUERY_SUBOP_CAS_BYTES => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let r = dispatch(&mut self.service, priv_tier, SexshopRequest::QueryStats);
                if r.status == 0 {
                    r.cas_bytes & !REPLY_ERR_BIT
                } else {
                    ERR_STORE_FAILED
                }
            }
            QUERY_SUBOP_INSTALLED_COUNT => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let r = dispatch(&mut self.service, priv_tier, SexshopRequest::QueryInstalled);
                if r.status == 0 {
                    (r.lines.len() as u64) & !REPLY_ERR_BIT
                } else {
                    ERR_STORE_FAILED
                }
            }
            QUERY_SUBOP_METADATA_VERSION => {
                if ((arg0 >> 8) & 0xFF) != 0 || (arg0 >> 24) != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let name_len = ((arg0 >> 16) & 0xFF) as usize;
                let Some(program) = unpack_inline_name(arg1, arg2, name_len) else {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                };
                self.service.record_op();
                match self.service.execution_metadata(&program) {
                    Some(meta) => {
                        let major = (meta.version.0[0] as u64) & 0x7FFF_FFFF;
                        let minor = (meta.version.0[1] as u64) & 0xFFFF;
                        let patch = (meta.version.0[2] as u64) & 0xFFFF;
                        (major << 32) | (minor << 16) | patch
                    }
                    None => ERR_NOT_FOUND,
                }
            }
            QUERY_SUBOP_CAS_BLOBS => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let r = dispatch(&mut self.service, priv_tier, SexshopRequest::QueryStats);
                if r.status == 0 {
                    (r.cas_blobs as u64) & !REPLY_ERR_BIT
                } else {
                    ERR_STORE_FAILED
                }
            }
            QUERY_SUBOP_ORPHAN_BYTES => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                let r = dispatch(&mut self.service, priv_tier, SexshopRequest::QueryStats);
                if r.status == 0 {
                    r.orphan_bytes & !REPLY_ERR_BIT
                } else {
                    ERR_STORE_FAILED
                }
            }
            QUERY_SUBOP_COMMITTED_COUNTS => {
                if (arg0 >> 8) != 0 || arg1 != 0 || arg2 != 0 {
                    self.service.record_op();
                    return ERR_INVALID_REQUEST;
                }
                self.service.record_op();
                let st = self.service.stats();
                let grafts = st.grafts_committed & 0x7FFF_FFFF;
                let prunes = st.prunes_committed & 0xFFFF_FFFF;
                (grafts << 32) | prunes
            }
            _ => {
                self.service.record_op();
                ERR_INVALID_REQUEST
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{WorkspaceBuildCache, MAX_CACHE_METADATA_BYTES};
    use crate::storage::{
        validate_store_path, DurableBacking, DurableStore, MemoryBacking, MemoryStore,
        DURABLE_HEADER_BYTES,
    };
    use alloc::vec;
    use sex_pkg::build_cache::{BuildInputs, CacheError};
    use sex_pkg::catalogue::{
        sign_catalogue_ed25519, sign_catalogue_hybrid, CatalogueEntry, CatalogueManifest,
    };
    use sex_pkg::journal::StoreBackend;
    use sex_pkg::{build, public_key, Manifest, GRANT_NETWORK};

    fn make_pkg(name: &str, ver: &str, bin: &[u8], shared: &[u8], seed: [u8; 32]) -> Vec<u8> {
        let mut m = Manifest::new(name, ver);
        m.summary = format!("{name} {ver}");
        m.license = "GPL-3.0-only".into();
        m.grants = GRANT_NETWORK;
        build(
            &m,
            &[(&format!("bin/{name}"), bin), ("data/common.bin", shared)],
            seed,
        )
        .unwrap()
    }

    fn send_section<B: StoreBackend>(
        server: &mut PdxServer<B>,
        caller_pd: u32,
        section: u8,
        data: &[u8],
    ) {
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + 16).min(data.len());
            let (a0, a1, a2) = encode_graft_chunk_args(section, off as u32, &data[off..end]).unwrap();
            let rep = server
                .handle_message(caller_pd, OP_SEXSHOP_GRAFT, a0, a1, a2)
                .unwrap();
            assert!(!is_reply_error(rep), "chunk failed at offset {off}: {rep:#x}");
            assert_eq!(rep, end as u64);
            off = end;
        }
    }

    #[test]
    fn caller_policy_enforces_least_privilege() {
        assert_eq!(caller_for_pd(4, 4, 7), CallerPrivilege::Spindle);
        assert_eq!(caller_for_pd(7, 4, 7), CallerPrivilege::SystemSexshop);
        assert_eq!(caller_for_pd(9, 4, 7), CallerPrivilege::Unprivileged);
        assert_eq!(caller_for_pd(0, 0, 0), CallerPrivilege::Unprivileged);

        for op in [OP_SEXSHOP_GRAFT, OP_SEXSHOP_PRUNE] {
            assert!(authorize_op(op, CallerPrivilege::Spindle).is_ok());
            assert!(authorize_op(op, CallerPrivilege::SystemSexshop).is_ok());
            assert!(authorize_op(op, CallerPrivilege::PkgGranted).is_ok());
            assert!(authorize_op(op, CallerPrivilege::ReadOnlyAudit).is_err());
            assert!(authorize_op(op, CallerPrivilege::Unprivileged).is_err());
        }
        assert!(authorize_op(OP_SEXSHOP_QUERY, CallerPrivilege::ReadOnlyAudit).is_ok());
        assert!(authorize_op(OP_SEXSHOP_QUERY, CallerPrivilege::Unprivileged).is_err());
        assert!(authorize_op(0x999, CallerPrivilege::Spindle).is_err());
    }

    #[test]
    fn caller_authority_uses_real_sexos_pds_and_revokes_on_exit() {
        let mut auth = CallerAuthority::new_sexos_defaults();
        // Every BOOT Spindle incarnation is recognized.
        for &pd in SPINDLE_PDS {
            assert_eq!(auth.classify(pd), CallerPrivilege::Spindle);
        }
        // PD 0 and ordinary programs fail closed.
        assert_eq!(auth.classify(0), CallerPrivilege::Unprivileged);
        assert_eq!(auth.classify(41), CallerPrivilege::Unprivileged);
        // Shell itself is not a package client, only a granter.
        assert_eq!(auth.classify(SHELL_PD), CallerPrivilege::Unprivileged);
        assert!(auth.can_manage_grants(SHELL_PD));
        assert!(auth.can_manage_grants(BOOT_SPINDLE_PD));
        assert!(!auth.can_manage_grants(41));

        // Ordinary program cannot self-grant.
        assert!(auth.grant(41, 41, CallerPrivilege::SystemSexshop).is_err());
        // Shell can bind Patchwork/sexshop (row 41) and +pkg program (row 42) and auditor (row 43).
        assert!(auth.grant(SHELL_PD, 41, CallerPrivilege::SystemSexshop).is_ok());
        assert!(auth.grant(BOOT_SPINDLE_PD, 42, CallerPrivilege::PkgGranted).is_ok());
        assert!(auth.grant(SHELL_PD, 43, CallerPrivilege::ReadOnlyAudit).is_ok());
        assert_eq!(auth.classify(41), CallerPrivilege::SystemSexshop);
        assert_eq!(auth.classify(42), CallerPrivilege::PkgGranted);
        assert_eq!(auth.classify(43), CallerPrivilege::ReadOnlyAudit);

        // Granted SystemSexshop cannot escalate itself or grant others.
        assert!(auth.grant(41, 44, CallerPrivilege::PkgGranted).is_err());
        assert!(auth.grant(SHELL_PD, 44, CallerPrivilege::Spindle).is_err());
        assert!(auth.grant(SHELL_PD, 0, CallerPrivilege::PkgGranted).is_err());
        assert!(auth.grant(SHELL_PD, BOOT_SPINDLE_PD, CallerPrivilege::ReadOnlyAudit).is_err());

        // App exit revokes dynamic authority so reused rows cannot inherit stale grants.
        assert!(auth.revoke_on_exit(41));
        assert_eq!(auth.classify(41), CallerPrivilege::Unprivileged);
        assert!(!auth.revoke_on_exit(41));
        // Explicit revocation by Spindle works; revocation by non-manager fails.
        assert!(auth.revoke(42, 42).is_err());
        assert_eq!(auth.revoke(BOOT_SPINDLE_PD, 42), Ok(true));
        assert_eq!(auth.classify(42), CallerPrivilege::Unprivileged);
    }

    #[test]
    fn pdx_dispatch_pq_graft_upgrade_rollback_and_prune_zero_orphans() {
        let ed_seed = [0x51; 32];
        let mldsa_seed = [0x62; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();

        let shared = b"shared-shader-lut";
        let v1_pkg = make_pkg("demo", "1.0", b"\x7fELFdemo-v1", shared, ed_seed);
        let v2_pkg = make_pkg("demo", "2.0", b"\x7fELFdemo-v2-longer", shared, ed_seed);
        let sib_pkg = make_pkg("ally", "1.0", b"\x7fELFally-v1", shared, ed_seed);

        let e_v1 = CatalogueEntry::from_package("demo-1.0.sexpkg", &v1_pkg, &[ed_pk]).unwrap();
        let e_sib = CatalogueEntry::from_package("ally-1.0.sexpkg", &sib_pkg, &[ed_pk]).unwrap();
        let cat1 = CatalogueManifest::new("thirdparty", 1, ed_pk, vec![e_v1, e_sib]);
        let cat1_txt = cat1.to_canonical_text();
        let cat1_sig = sign_catalogue_hybrid(cat1_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let mut svc = SexshopService::new(MemoryStore::new());
        svc.engine_mut().trust_hybrid_key(&hybrid_vk).unwrap();

        // Classical-only downgrade is refused.
        let ed_only_sig = sign_catalogue_ed25519(cat1_txt.as_bytes(), ed_seed);
        let classical_policy = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: ed_only_sig.as_bytes(),
                policy: TrustPolicy::ed25519(ed_pk, 0),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(classical_policy.status, -1);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Rogue ML-DSA pairing with trusted Ed25519 key is refused.
        let rogue_mldsa = [0x77; 32];
        let rogue_hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, rogue_mldsa)
            .verifying_key()
            .to_bytes();
        let rogue_hybrid_sig =
            sign_catalogue_hybrid(cat1_txt.as_bytes(), ed_seed, rogue_mldsa).unwrap();
        let rogue_pq = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: rogue_hybrid_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, rogue_hybrid_vk, 1),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(rogue_pq.status, -1);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Unprivileged caller refused before any write.
        let denied = dispatch(
            &mut svc,
            CallerPrivilege::Unprivileged,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(denied.status, -13);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Smuggled untrusted key refused.
        let rogue_seed = [0x99; 32];
        let rogue_pk = public_key(rogue_seed);
        let rogue_pkg = make_pkg("rogue", "1.0", b"\x7fELFrogue", shared, rogue_seed);
        let rogue_entry =
            CatalogueEntry::from_package("rogue-1.0.sexpkg", &rogue_pkg, &[rogue_pk]).unwrap();
        let rogue_cat = CatalogueManifest::new("rogue", 1, rogue_pk, vec![rogue_entry]);
        let rogue_txt = rogue_cat.to_canonical_text();
        let rogue_sig =
            sign_catalogue_hybrid(rogue_txt.as_bytes(), rogue_seed, [0x98; 32]).unwrap();
        let rogue_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(rogue_seed, [0x98; 32])
            .verifying_key()
            .to_bytes();
        let smuggled = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: rogue_txt.as_bytes(),
                catalogue_sig: rogue_sig.as_bytes(),
                policy: TrustPolicy::hybrid(rogue_pk, rogue_vk, 1),
                package_name: "rogue",
                pkg_bytes: &rogue_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(smuggled.status, -1);
        assert!(smuggled.lines[0].contains("does not trust"));

        // Missing package in trusted catalogue.
        let missing = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "absent",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(missing.status, -1);
        assert!(missing.lines[0].contains("not found"));

        // Graft demo v1 and ally v1 with PQ hybrid verification.
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::SystemSexshop,
                SexshopRequest::Graft {
                    catalogue_bytes: cat1_txt.as_bytes(),
                    catalogue_sig: cat1_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1)
                        .with_repo("thirdparty"),
                    package_name: "demo",
                    pkg_bytes: &v1_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::Spindle,
                SexshopRequest::Graft {
                    catalogue_bytes: cat1_txt.as_bytes(),
                    catalogue_sig: cat1_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1)
                        .with_repo("thirdparty"),
                    package_name: "ally",
                    pkg_bytes: &sib_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );

        // Upgrade demo v1 -> v2 with injected write failure + crash WAL recovery.
        let e_v2 = CatalogueEntry::from_package("demo-2.0.sexpkg", &v2_pkg, &[ed_pk]).unwrap();
        let cat2 = CatalogueManifest::new("thirdparty", 2, ed_pk, vec![e_v2]);
        let cat2_txt = cat2.to_canonical_text();
        let cat2_sig = sign_catalogue_hybrid(cat2_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        svc.engine_mut().backend_mut().inject_write_failure("bin/demo");
        let failed = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat2_txt.as_bytes(),
                catalogue_sig: cat2_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v2_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(failed.status, -1);
        assert!(failed.lines[0].contains("rolled_back=false"));
        svc.engine_mut().backend_mut().clear_write_failure();
        let recovered = svc.recover_pending().unwrap();
        assert_eq!(recovered.recovered, 1);
        assert!(svc.stats().rollbacks_executed >= 1);
        assert_eq!(svc.execution_metadata("demo").unwrap().version.to_string(), "1.0");
        assert_eq!(svc.stats().orphan_bytes, 0);

        // Upgrade succeeds cleanly.
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::SystemSexshop,
                SexshopRequest::Graft {
                    catalogue_bytes: cat2_txt.as_bytes(),
                    catalogue_sig: cat2_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1)
                        .with_repo("thirdparty"),
                    package_name: "demo",
                    pkg_bytes: &v2_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );
        let q = dispatch(
            &mut svc,
            CallerPrivilege::ReadOnlyAudit,
            SexshopRequest::QueryMetadata { program: "demo" },
        );
        assert_eq!(q.status, 0);
        assert!(q.lines[0].contains("version=2.0"));

        // Replaying epoch 1 is refused.
        let stale = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk, 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(stale.status, -1);

        // Prune demo: zero orphan bytes, ally untouched.
        let p = dispatch(
            &mut svc,
            CallerPrivilege::PkgGranted,
            SexshopRequest::Prune {
                name_or_program: "demo",
            },
        );
        assert_eq!(p.status, 0);
        assert_eq!(p.orphan_bytes, 0);
        assert!(p.bytes_freed > 0);
        assert!(svc.execution_metadata("ally").is_some());

        // Prune ally: zero blobs, zero bytes!
        let p2 = dispatch(
            &mut svc,
            CallerPrivilege::Spindle,
            SexshopRequest::Prune {
                name_or_program: "ally",
            },
        );
        assert_eq!(p2.status, 0);
        assert_eq!((p2.cas_blobs, p2.cas_bytes, p2.orphan_bytes), (0, 0, 0));
    }

    #[test]
    fn pdx_server_end_to_end_wire_graft_query_rollback_and_prune() {
        let ed_seed = [0x31; 32];
        let mldsa_seed = [0x42; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();

        let shared = b"wire-shared-lut";
        let v1_pkg = make_pkg("loom", "1.2", b"\x7fELFloom-v1", shared, ed_seed);
        let v2_pkg = make_pkg("loom", "2.0", b"\x7fELFloom-v2", shared, ed_seed);
        let e_v1 = CatalogueEntry::from_package("loom-1.2.sexpkg", &v1_pkg, &[ed_pk]).unwrap();
        let e_v2 = CatalogueEntry::from_package("loom-2.0.sexpkg", &v2_pkg, &[ed_pk]).unwrap();
        let cat1 = CatalogueManifest::new("main", 1, ed_pk, vec![e_v1]);
        let cat2 = CatalogueManifest::new("main", 2, ed_pk, vec![e_v2]);
        let cat1_txt = cat1.to_canonical_text();
        let cat2_txt = cat2.to_canonical_text();
        let cat1_sig = sign_catalogue_hybrid(cat1_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();
        let cat2_sig = sign_catalogue_hybrid(cat2_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let backing = MemoryBacking::new(256 * 1024);
        let store = DurableStore::open(backing).unwrap();
        let mut server = PdxServer::new(
            SexshopService::new(store),
            CallerAuthority::new_sexos_defaults(),
        );

        // Unprivileged PD 41 is denied all opcodes.
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_QUERY, 0, 0, 0),
            Some(ERR_DENIED)
        );
        let (p0, p1, p2) = encode_prune_args("loom").unwrap();
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_PRUNE, p0, p1, p2),
            Some(ERR_DENIED)
        );

        // Shell grants PD 41 SystemSexshop and PD 45 ReadOnlyAudit.
        let (g0, g1, g2) = encode_grant_pd_args(41, GRANT_TIER_SYSTEM_SEXSHOP);
        assert_eq!(
            server.handle_message(SHELL_PD, OP_SEXSHOP_GRAFT, g0, g1, g2),
            Some(0)
        );
        let (g0, g1, g2) = encode_grant_pd_args(45, GRANT_TIER_READ_ONLY_AUDIT);
        assert_eq!(
            server.handle_message(SHELL_PD, OP_SEXSHOP_GRAFT, g0, g1, g2),
            Some(0)
        );

        // SystemSexshop (41) CANNOT enroll a hybrid trust key (Spindle-only).
        let (t0, t1, t2) = encode_trust_hybrid_begin_args(hybrid_vk.len() as u32);
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_GRAFT, t0, t1, t2),
            Some(ERR_DENIED)
        );

        // Spindle enrolls the PQ hybrid trust key over the wire.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, t0, t1, t2),
            Some(0)
        );
        send_section(&mut server, BOOT_SPINDLE_PD, SECTION_HYBRID_KEY, &hybrid_vk);
        let (tc0, tc1, tc2) = encode_trust_hybrid_commit_args();
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, tc0, tc1, tc2),
            Some(0)
        );

        // SystemSexshop (PD 41) stages and commits v1 over the wire.
        let (b0, b1, b2) = encode_graft_begin_args(
            cat1_txt.len() as u32,
            cat1_sig.len() as u32,
            v1_pkg.len() as u32,
            0,
            true,
        );
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(0)
        );
        send_section(&mut server, 41, SECTION_CATALOGUE, cat1_txt.as_bytes());
        send_section(&mut server, 41, SECTION_SIG, cat1_sig.as_bytes());
        send_section(&mut server, 41, SECTION_PKG, &v1_pkg);
        send_section(&mut server, 41, SECTION_PKG_NAME, b"loom");
        send_section(&mut server, 41, SECTION_REPO_NAME, b"main");
        let (c0, c1, c2) = encode_graft_commit_args();
        let tx1 = server
            .handle_message(41, OP_SEXSHOP_GRAFT, c0, c1, c2)
            .unwrap();
        assert!(!is_reply_error(tx1) && tx1 >= 1);
        assert_eq!(server.active_staging_sessions(), 0);

        // ReadOnlyAudit (PD 45) can query installed count, CAS usage, and metadata version.
        assert_eq!(
            server.handle_message(45, OP_SEXSHOP_QUERY, QUERY_SUBOP_INSTALLED_COUNT as u64, 0, 0),
            Some(1)
        );
        let cas_bytes = server
            .handle_message(45, OP_SEXSHOP_QUERY, QUERY_SUBOP_CAS_BYTES as u64, 0, 0)
            .unwrap();
        assert!(!is_reply_error(cas_bytes) && cas_bytes > 0);
        let (q0, q1, q2) = encode_query_metadata_args("loom").unwrap();
        let ver_word = server
            .handle_message(45, OP_SEXSHOP_QUERY, q0, q1, q2)
            .unwrap();
        assert_eq!(ver_word, (1u64 << 32) | (2u64 << 16));

        // ReadOnlyAudit (PD 45) CANNOT graft or prune.
        assert_eq!(
            server.handle_message(45, OP_SEXSHOP_PRUNE, p0, p1, p2),
            Some(ERR_DENIED)
        );

        // Upgrade loom v1.2 -> v2.0 via PD 41.
        let (b0, b1, b2) = encode_graft_begin_args(
            cat2_txt.len() as u32,
            cat2_sig.len() as u32,
            v2_pkg.len() as u32,
            0,
            true,
        );
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(0)
        );
        send_section(&mut server, 41, SECTION_CATALOGUE, cat2_txt.as_bytes());
        send_section(&mut server, 41, SECTION_SIG, cat2_sig.as_bytes());
        send_section(&mut server, 41, SECTION_PKG, &v2_pkg);
        send_section(&mut server, 41, SECTION_PKG_NAME, b"loom");
        send_section(&mut server, 41, SECTION_REPO_NAME, b"main");
        let tx2 = server
            .handle_message(41, OP_SEXSHOP_GRAFT, c0, c1, c2)
            .unwrap();
        assert!(!is_reply_error(tx2) && tx2 > tx1);
        assert_eq!(
            server.handle_message(45, OP_SEXSHOP_QUERY, q0, q1, q2),
            Some(2u64 << 32)
        );

        // Rollback is Spindle-only: PD 41 denied, Spindle succeeds back to 1.2!
        let (r0, r1, r2) = encode_rollback_args("loom").unwrap();
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_GRAFT, r0, r1, r2),
            Some(ERR_DENIED)
        );
        let rtx = server
            .handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, r0, r1, r2)
            .unwrap();
        assert!(!is_reply_error(rtx));
        assert_eq!(
            server.handle_message(45, OP_SEXSHOP_QUERY, q0, q1, q2),
            Some((1u64 << 32) | (2u64 << 16))
        );

        // OP_APP_EXIT revokes PD 41 immediately so PD 41 is denied afterwards.
        assert_eq!(server.handle_message(0, OP_APP_EXIT, 41, 1, 0), None);
        assert_eq!(
            server.handle_message(41, OP_SEXSHOP_PRUNE, p0, p1, p2),
            Some(ERR_DENIED)
        );

        // Spindle prunes loom cleanly -> 0 installed, 0 CAS bytes, 0 orphan bytes.
        let ptx = server
            .handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_PRUNE, p0, p1, p2)
            .unwrap();
        assert!(!is_reply_error(ptx));
        assert_eq!(
            server.handle_message(
                BOOT_SPINDLE_PD,
                OP_SEXSHOP_QUERY,
                QUERY_SUBOP_INSTALLED_COUNT as u64,
                0,
                0
            ),
            Some(0)
        );
        assert_eq!(
            server.handle_message(
                BOOT_SPINDLE_PD,
                OP_SEXSHOP_QUERY,
                QUERY_SUBOP_CAS_BYTES as u64,
                0,
                0
            ),
            Some(0)
        );
        assert_eq!(
            server.handle_message(
                BOOT_SPINDLE_PD,
                OP_SEXSHOP_QUERY,
                QUERY_SUBOP_ORPHAN_BYTES as u64,
                0,
                0
            ),
            Some(0)
        );
    }

    #[test]
    fn malformed_ipc_payloads_are_rejected_without_state_corruption() {
        let mut server = PdxServer::new(
            SexshopService::new(MemoryStore::new()),
            CallerAuthority::new_sexos_defaults(),
        );

        // Unknown opcode rejected.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, 0x999, 0, 0, 0),
            Some(ERR_INVALID_REQUEST)
        );

        // Malformed PRUNE: length 0, length > 16, non-zero trailing padding, invalid name chars.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_PRUNE, 0, 0, 0),
            Some(ERR_INVALID_REQUEST)
        );
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_PRUNE, 0, 0, 17),
            Some(ERR_INVALID_REQUEST)
        );
        let (w0, _, _) = pack_inline_name("demo").unwrap();
        // Non-zero trailing byte at index 10 when len=4 must be rejected.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_PRUNE, w0, 0xFF00, 4),
            Some(ERR_INVALID_REQUEST)
        );
        // Path traversal in prune name rejected.
        let bad_w0 = u64::from_le_bytes(*b"../etc\0\0");
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_PRUNE, bad_w0, 0, 6),
            Some(ERR_INVALID_REQUEST)
        );

        // Malformed QUERY: unknown subop, reserved non-zero args, non-zero padding in metadata query.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_QUERY, 99, 0, 0),
            Some(ERR_INVALID_REQUEST)
        );
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_QUERY, 0, 1, 0),
            Some(ERR_INVALID_REQUEST)
        );
        assert_eq!(
            server.handle_message(
                BOOT_SPINDLE_PD,
                OP_SEXSHOP_QUERY,
                (QUERY_SUBOP_METADATA_VERSION as u64) | (4u64 << 16),
                w0,
                1,
            ),
            Some(ERR_INVALID_REQUEST)
        );

        // Malformed GRAFT_BEGIN: unknown flags, zero lengths, oversized lengths.
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, (GRAFT_SUBOP_BEGIN as u64) | (0x80 << 8), 1 | (1 << 32), 1),
            Some(ERR_INVALID_REQUEST)
        );
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, GRAFT_SUBOP_BEGIN as u64, 0, 1),
            Some(ERR_INVALID_REQUEST)
        );
        let (ov0, ov1, ov2) =
            encode_graft_begin_args((MAX_CATALOGUE_BYTES + 1) as u32, 16, 16, 0, false);
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, ov0, ov1, ov2),
            Some(ERR_PAYLOAD_TOO_LARGE)
        );

        // CHUNK without BEGIN -> ERR_NOT_FOUND.
        let (ch0, ch1, ch2) = encode_graft_chunk_args(SECTION_CATALOGUE, 0, b"abc").unwrap();
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, ch0, ch1, ch2),
            Some(ERR_NOT_FOUND)
        );

        // Valid BEGIN, then bad offset, bad padding, section overflow, and incomplete commit.
        let (b0, b1, b2) = encode_graft_begin_args(8, 8, 8, 0, false);
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(0)
        );
        // Wrong offset (expected 0, got 4).
        let (bo0, bo1, bo2) = encode_graft_chunk_args(SECTION_CATALOGUE, 4, b"abcd").unwrap();
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, bo0, bo1, bo2),
            Some(ERR_BAD_OFFSET)
        );
        // Overflow declared section length (10 > 8).
        let (of0, of1, of2) =
            encode_graft_chunk_args(SECTION_CATALOGUE, 0, b"0123456789").unwrap();
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, of0, of1, of2),
            Some(ERR_PAYLOAD_TOO_LARGE)
        );
        // Non-zero padding byte beyond chunk_len=3.
        let padded_arg0 = (GRAFT_SUBOP_CHUNK as u64)
            | ((SECTION_CATALOGUE as u64) << 8)
            | (3u64 << 16);
        assert_eq!(
            server.handle_message(
                BOOT_SPINDLE_PD,
                OP_SEXSHOP_GRAFT,
                padded_arg0,
                u64::from_le_bytes(*b"abc\x01\0\0\0\0"),
                0,
            ),
            Some(ERR_INVALID_REQUEST)
        );
        // Premature commit fails with ERR_INCOMPLETE and cleans up session!
        let (c0, c1, c2) = encode_graft_commit_args();
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, c0, c1, c2),
            Some(ERR_INCOMPLETE)
        );
        assert_eq!(server.active_staging_sessions(), 0);

        // Session count limit enforced across distinct Spindle PDs.
        for &pd in &SPINDLE_PDS[..MAX_STAGING_SESSIONS] {
            assert_eq!(
                server.handle_message(pd, OP_SEXSHOP_GRAFT, b0, b1, b2),
                Some(0)
            );
        }
        assert_eq!(
            server.handle_message(SPINDLE_PDS[MAX_STAGING_SESSIONS], OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(ERR_SESSION_LIMIT)
        );
        // Abort frees a session slot cleanly.
        let (ab0, ab1, ab2) = encode_graft_abort_args();
        assert_eq!(
            server.handle_message(SPINDLE_PDS[0], OP_SEXSHOP_GRAFT, ab0, ab1, ab2),
            Some(0)
        );
        assert_eq!(
            server.handle_message(SPINDLE_PDS[MAX_STAGING_SESSIONS], OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(0)
        );
    }

    #[test]
    fn durable_store_persists_survives_torn_write_and_recovers_on_reopen() {
        let ed_seed = [0x11; 32];
        let mldsa_seed = [0x22; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();
        let pkg = make_pkg("loom", "1.0", b"\x7fELFloom", b"asset-data", ed_seed);
        let entry = CatalogueEntry::from_package("loom-1.0.sexpkg", &pkg, &[ed_pk]).unwrap();
        let cat = CatalogueManifest::new("main", 1, ed_pk, vec![entry]);
        let cat_txt = cat.to_canonical_text();
        let cat_sig = sign_catalogue_hybrid(cat_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let backing = MemoryBacking::new(256 * 1024);
        let store = DurableStore::open(backing).unwrap();
        assert_eq!(store.generation(), 0);

        let mut svc = SexshopService::new(store);
        svc.trust_hybrid_key(&hybrid_vk).unwrap();
        let res = dispatch(
            &mut svc,
            CallerPrivilege::Spindle,
            SexshopRequest::Graft {
                catalogue_bytes: cat_txt.as_bytes(),
                catalogue_sig: cat_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("main"),
                package_name: "loom",
                pkg_bytes: &pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(res.status, 0);
        let gen_before_crash = svc.engine().backend().generation();
        assert!(gen_before_crash > 0);
        assert!(svc.engine().backend().backing().sync_count() >= gen_before_crash);

        // Simulate a torn power-cut write into the inactive slot: must fail cleanly without
        // mutating in-memory view or corrupting the previously committed active slot!
        let inactive_slot = svc.engine().backend().active_slot() ^ 1;
        svc.engine_mut().backend_mut().backing_mut().inject_torn_write(DURABLE_HEADER_BYTES + 12);
        assert!(svc.engine_mut().backend_mut().write_atomic("extra/file", b"torn").is_err());
        assert!(!svc.engine().backend().exists("extra/file"));
        svc.engine_mut().backend_mut().backing_mut().clear_write_fault();

        // Simulate a full service restart from the same durable backing media!
        let raw_backing = svc.engine().backend().backing().clone();
        // Verify the inactive slot really has torn bytes on media.
        let slot_size = raw_backing.capacity_bytes() / 2;
        assert_eq!(&raw_backing.raw_bytes()[inactive_slot * slot_size..inactive_slot * slot_size + 8], b"SXSHOP01");

        let reopened = DurableStore::open(raw_backing).unwrap();
        assert_eq!(reopened.generation(), gen_before_crash);
        let mut svc2 = SexshopService::new(reopened);
        let recovery = svc2.recover_pending().unwrap();
        assert_eq!(recovery.recovered, 0);
        assert_eq!(svc2.execution_metadata("loom").unwrap().version.to_string(), "1.0");
        assert!(!svc2.engine().backend().exists("extra/file"));
        assert_eq!(svc2.stats().orphan_bytes, 0);

        // Corrupting BOTH slots causes explicit open error rather than silent data loss.
        let mut double_corrupt = svc2.engine().backend().backing().clone();
        double_corrupt.raw_bytes_mut()[0] ^= 0xFF;
        double_corrupt.raw_bytes_mut()[slot_size] ^= 0xFF;
        assert!(DurableStore::open(double_corrupt).is_err());
    }

    #[test]
    fn prune_failure_rolls_back_atomically_and_updates_stats() {
        let ed_seed = [0x71; 32];
        let mldsa_seed = [0x82; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();
        let pkg = make_pkg("quill", "1.0", b"\x7fELFquill", b"quill-data", ed_seed);
        let entry = CatalogueEntry::from_package("quill-1.0.sexpkg", &pkg, &[ed_pk]).unwrap();
        let cat = CatalogueManifest::new("main", 1, ed_pk, vec![entry]);
        let cat_txt = cat.to_canonical_text();
        let cat_sig = sign_catalogue_hybrid(cat_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let mut svc = SexshopService::new(MemoryStore::new());
        svc.trust_hybrid_key(&hybrid_vk).unwrap();
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::Spindle,
                SexshopRequest::Graft {
                    catalogue_bytes: cat_txt.as_bytes(),
                    catalogue_sig: cat_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk, 1).with_repo("main"),
                    package_name: "quill",
                    pkg_bytes: &pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );

        // Inject a remove failure mid-prune on registry metadata after bin/quill was removed:
        // StoreEngine must restore bin/quill from CAS backup and roll back atomically!
        svc.engine_mut().backend_mut().inject_remove_failure("registry/quill");
        let failed_prune = svc.prune("quill");
        assert!(failed_prune.is_err());
        svc.engine_mut().backend_mut().clear_remove_failure();

        assert!(svc.stats().rollbacks_executed >= 1);
        assert_eq!(svc.stats().prunes_committed, 0);
        assert!(svc.execution_metadata("quill").is_some());
        assert_eq!(
            svc.engine().backend().read("bin/quill").unwrap(),
            b"\x7fELFquill"
        );
        assert_eq!(svc.stats().orphan_bytes, 0);
    }

    #[test]
    fn storage_path_validation_and_cache_bounds_enforced() {
        for bad in ["", "/abs", "dir/", "../escape", "a/../b", "a/./b", "a\\b", "a\0b", "a//b"] {
            assert!(validate_store_path(bad).is_err(), "expected rejection for '{bad}'");
        }
        assert!(validate_store_path("bin/demo").is_ok());

        let mut mem = MemoryStore::with_budget(32);
        assert!(mem.write_atomic("bin/a", &[1u8; 20]).is_ok());
        assert!(mem.write_atomic("bin/b", &[2u8; 20]).is_err());
        assert!(mem.write_atomic("bin/a", &[3u8; 32]).is_ok());
        assert!(mem.write_atomic("../bad", b"x").is_err());

        // Cache enforces both byte budget and entry-count budget (even for 0-byte payloads)
        // plus metadata truncation.
        let mut cache = WorkspaceBuildCache::with_limits(16, 2);
        let mk_fp = |tag: &str| {
            WorkspaceBuildCache::fingerprint(&BuildInputs {
                compiler_version: "rustc-1.99".into(),
                target_triple: "x86_64-sex".into(),
                flags: vec![tag.into()],
                source_hashes: vec![],
                dep_fingerprints: vec![],
            })
        };
        let fp1 = mk_fp("a");
        let fp2 = mk_fp("b");
        let fp3 = mk_fp("c");
        let huge_meta = "m".repeat(MAX_CACHE_METADATA_BYTES + 100);
        assert_eq!(cache.store(fp1, vec![], huge_meta).unwrap(), 0);
        assert_eq!(
            cache.fetch(&fp1).unwrap().unwrap().metadata.len(),
            MAX_CACHE_METADATA_BYTES
        );
        assert_eq!(cache.store(fp2, vec![], "b").unwrap(), 0);
        // Touching fp1 makes fp2 the LRU victim; inserting 0-byte fp3 must evict fp2!
        assert!(cache.fetch(&fp1).unwrap().is_some());
        assert_eq!(cache.store(fp3, vec![], "c").unwrap(), 1);
        assert!(cache.contains(&fp1));
        assert!(!cache.contains(&fp2));
        assert!(cache.contains(&fp3));
        assert_eq!(cache.stats().entry_count, 2);
        assert!(cache.stats().evictions >= 1);

        // Payload exceeding max_bytes is rejected without evicting valid entries.
        assert!(matches!(
            cache.store(mk_fp("big"), vec![0u8; 17], "big"),
            Err(CacheError::ExceedsBudget { .. })
        ));
        assert_eq!(cache.stats().entry_count, 2);
    }

    #[test]
    fn durable_store_sync_failure_preserves_in_memory_and_on_media_consistency() {
        let backing = MemoryBacking::new(64 * 1024);
        let mut store = DurableStore::open(backing).unwrap();
        store.write_atomic("bin/demo", b"v1").unwrap();
        let gen_ok = store.generation();

        // Inject sync failure on write: in-memory state must roll back cleanly to v1.
        store.backing_mut().inject_sync_failure();
        assert!(store.write_atomic("bin/demo", b"v2").is_err());
        assert_eq!(store.generation(), gen_ok);
        assert_eq!(store.read("bin/demo").unwrap(), b"v1");

        // Inject sync failure on remove: entry must remain present in memory.
        assert!(store.remove("bin/demo").is_err());
        assert_eq!(store.generation(), gen_ok);
        assert_eq!(store.read("bin/demo").unwrap(), b"v1");
        store.backing_mut().clear_sync_failure();

        // Subsequent clean write succeeds with monotonic generation +1.
        store.write_atomic("bin/demo", b"v2").unwrap();
        assert_eq!(store.generation(), gen_ok + 1);
        let reopened = DurableStore::open(store.into_backing()).unwrap();
        assert_eq!(reopened.generation(), gen_ok + 1);
        assert_eq!(reopened.read("bin/demo").unwrap(), b"v2");
    }

    #[test]
    fn durable_store_wal_crash_recovery_persists_across_restart() {
        let ed_seed = [0xA1; 32];
        let mldsa_seed = [0xB2; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();

        let shared = b"durable-wal-shared";
        let v1_pkg = make_pkg("shuttle", "1.0", b"\x7fELFshuttle-v1", shared, ed_seed);
        let v2_pkg = make_pkg("shuttle", "2.0", b"\x7fELFshuttle-v2", shared, ed_seed);
        let e1 = CatalogueEntry::from_package("shuttle-1.0.sexpkg", &v1_pkg, &[ed_pk]).unwrap();
        let e2 = CatalogueEntry::from_package("shuttle-2.0.sexpkg", &v2_pkg, &[ed_pk]).unwrap();
        let cat1 = CatalogueManifest::new("main", 1, ed_pk, vec![e1]).to_canonical_text();
        let cat2 = CatalogueManifest::new("main", 2, ed_pk, vec![e2]).to_canonical_text();
        let sig1 = sign_catalogue_hybrid(cat1.as_bytes(), ed_seed, mldsa_seed).unwrap();
        let sig2 = sign_catalogue_hybrid(cat2.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let backing = MemoryBacking::new(256 * 1024);
        let mut svc = SexshopService::new(DurableStore::open(backing).unwrap());
        svc.trust_hybrid_key(&hybrid_vk).unwrap();
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::Spindle,
                SexshopRequest::Graft {
                    catalogue_bytes: cat1.as_bytes(),
                    catalogue_sig: sig1.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("main"),
                    package_name: "shuttle",
                    pkg_bytes: &v1_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );

        // Crash mid-upgrade on durable media: Prepared WAL is persisted, bin write fails.
        svc.engine_mut().backend_mut().inject_write_failure("bin/shuttle");
        let failed = dispatch(
            &mut svc,
            CallerPrivilege::Spindle,
            SexshopRequest::Graft {
                catalogue_bytes: cat2.as_bytes(),
                catalogue_sig: sig2.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk, 1).with_repo("main"),
                package_name: "shuttle",
                pkg_bytes: &v2_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(failed.status, -1);
        assert!(failed.lines[0].contains("rolled_back=false"));

        // Cold restart from raw media: WAL recovery restores v1.0 and commits cleanup durably.
        let crashed_media = svc.engine().backend().backing().clone();
        let mut svc_after_crash =
            SexshopService::new(DurableStore::open(crashed_media).unwrap());
        let report = svc_after_crash.recover_pending().unwrap();
        assert_eq!(report.recovered, 1);
        assert_eq!(
            svc_after_crash.execution_metadata("shuttle").unwrap().version.to_string(),
            "1.0"
        );
        assert_eq!(svc_after_crash.stats().orphan_bytes, 0);

        // Second cold restart sees clean store with 0 pending WALs and v1.0 intact.
        let clean_media = svc_after_crash.engine().backend().backing().clone();
        let mut svc_clean = SexshopService::new(DurableStore::open(clean_media).unwrap());
        assert_eq!(svc_clean.recover_pending().unwrap().recovered, 0);
        assert_eq!(
            svc_clean.execution_metadata("shuttle").unwrap().version.to_string(),
            "1.0"
        );
    }

    #[test]
    fn graft_staging_enforces_aggregate_byte_budget_and_cleans_up_on_exit() {
        let mut server = PdxServer::new(
            SexshopService::new(MemoryStore::new()),
            CallerAuthority::new_sexos_defaults(),
        );
        let (g0, g1, g2) = encode_grant_pd_args(41, GRANT_TIER_PKG_GRANTED);
        assert_eq!(server.handle_message(SHELL_PD, OP_SEXSHOP_GRAFT, g0, g1, g2), Some(0));

        // PD 41 reserves 300 KiB; Spindle then trying to reserve another 300 KiB exceeds 512 KiB.
        let (b0, b1, b2) = encode_graft_begin_args(100 * 1024, 1024, 200 * 1024, 0, false);
        assert_eq!(server.handle_message(41, OP_SEXSHOP_GRAFT, b0, b1, b2), Some(0));
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(ERR_PAYLOAD_TOO_LARGE)
        );
        assert_eq!(server.active_staging_sessions(), 1);

        // When PD 41 exits (OP_APP_EXIT), both its dynamic grant and its staged buffer are purged.
        assert_eq!(server.handle_message(0, OP_APP_EXIT, 41, 7, 0), None);
        assert_eq!(server.active_staging_sessions(), 0);
        assert_eq!(
            server.handle_message(BOOT_SPINDLE_PD, OP_SEXSHOP_GRAFT, b0, b1, b2),
            Some(0)
        );
    }
}
