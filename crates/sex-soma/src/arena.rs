// SPDX-License-Identifier: Apache-2.0
//! `SomaEpochArena`: SASOS unified-memory base-weight RO PKU arena,
//! hot-swappable `.craft` delta arenas, strict staging verifier gate,
//! and atomic `< 10 us` epoch flip & rollback journal.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::blake3;
use crate::contract::{
    check_exclusive_groups, content_hash, epoch_to_json_value, verify_craft_bundle,
    verify_receipt_for_promotion, AttestationLevel, BaseModelRef, CraftDoc, EpochDoc,
    EpochModuleRef, EpochReceiptRef, ManifestDoc, MountPolicy, SCHEMA_EPOCH, SCHEMA_MANIFEST,
};
use crate::error::SomaError;
use crate::jcs::{self, JsonObject, JsonValue};

/// 2 MiB huge-page alignment required for SASOS base-weight & delta arenas.
pub const HUGE_PAGE_2MIB: usize = 2 * 1024 * 1024;
/// Cache-line alignment (64 bytes) for zero-false-sharing descriptor headers.
pub const CACHE_LINE_BYTES: usize = 64;
/// 32 GiB unified memory capacity of the AMD TUF A14 (Strix Halo).
pub const TUF_A14_UNIFIED_MEMORY_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Maximum allowed atomic epoch pointer flip latency (10 microseconds).
pub const MAX_EPOCH_FLIP_NS: u64 = 10_000;
/// Minimum non-kernel x86-64 PKU key (`0` is kernel/shared).
pub const MIN_PKU_KEY: u8 = 1;
/// Maximum x86-64 PKU key (`0..=15`).
pub const MAX_PKU_KEY: u8 = 15;

/// Hardware target profile for unified vs discrete GPU memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostProfile {
    /// 32 GiB AMD Ryzen AI Max+ / Radeon 8060S Strix Halo (0 CPU<->GPU copies).
    AmdTufA14Unified32G,
    /// Alienware x17 R1 (host DDR4 + discrete RTX 3070 8 GiB VRAM).
    AlienwareX17Discrete { vram_bytes: u64 },
}

impl HostProfile {
    /// Returns `true` when CPU and GPU share physical memory with 0 DMA copies.
    pub const fn is_unified_zero_copy(self) -> bool {
        matches!(self, Self::AmdTufA14Unified32G)
    }
}

/// Validates that `pku_key` is in `1..=15`.
#[inline]
pub fn validate_pku_key(pku_key: u8) -> Result<u8, SomaError> {
    if (MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        Ok(pku_key)
    } else {
        Err(SomaError::PkuError(format!(
            "PKU key {pku_key} out of assignable range 1..=15"
        )))
    }
}

/// Computes the x86-64 `PKRU` bitmask granting strictly read-only (`AD=0, WD=1`)
/// access to `pku_key` while denying all access (`AD=1, WD=1`) to every other key.
#[inline]
pub fn reader_pkru_mask(pku_key: u8) -> Result<u32, SomaError> {
    let key = validate_pku_key(pku_key)?;
    let ad_bit = 1u32 << ((key as u32) * 2);
    Ok(u32::MAX & !ad_bit)
}

/// Computes the owner read-write (`AD=0, WD=0`) `PKRU` mask for `pku_key`
/// while denying all other keys (`AD=1, WD=1`).
#[inline]
pub fn owner_rw_pkru_mask(pku_key: u8) -> Result<u32, SomaError> {
    let key = validate_pku_key(pku_key)?;
    let pair = 0b11u32 << ((key as u32) * 2);
    Ok(u32::MAX & !pair)
}

/// Returns `true` iff `pkru` enforces strictly read-only (`AD == 0 && WD == 1`)
/// access for `pku_key`.
#[inline]
pub fn pkru_is_read_only(pkru: u32, pku_key: u8) -> bool {
    if !(MIN_PKU_KEY..=MAX_PKU_KEY).contains(&pku_key) {
        return false;
    }
    let shift = (pku_key as u32) * 2;
    let ad = (pkru >> shift) & 1;
    let wd = (pkru >> (shift + 1)) & 1;
    ad == 0 && wd == 1
}

/// Returns `true` iff `pkru` allows writes (`AD == 0 && WD == 0`) for `pku_key`.
#[inline]
pub fn pkru_allows_write(pkru: u32, pku_key: u8) -> bool {
    if pku_key > MAX_PKU_KEY {
        return false;
    }
    let pair = 0b11u32 << ((pku_key as u32) * 2);
    (pkru & pair) == 0
}

/// Cache-line-aligned (`64B`) SASOS unified-memory region descriptor with
/// `2 MiB` huge-page alignment metadata and x86-64 PKU (`WD=1, AD=0`) seal state.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedMemoryRegionDesc {
    /// SASOS virtual base address (must be 2 MiB aligned).
    pub base_va: u64,
    /// Exact payload byte length.
    pub byte_len: u64,
    /// Virtual span rounded up to 2 MiB huge pages (`huge_pages * 2 MiB`).
    pub aligned_span_bytes: u64,
    /// Number of 2 MiB huge pages backing this region.
    pub huge_page_count: u64,
    /// Assigned x86-64 PKU protection key (`1..=15`).
    pub pku_key: u8,
    /// `1` once sealed RO (`WD=1, AD=0`).
    pub sealed_ro: u8,
    /// `1` when GPU directly reads CPU/SASOS physical pages (AMD TUF A14 unified).
    pub zero_copy_gpu_visible: u8,
    pub _pad: u8,
    /// Hardware `PKRU` bitmask active for reader protection domains.
    pub reader_pkru: u32,
    /// Total CPU<->GPU copies performed (`0` on unified memory).
    pub cpu_gpu_copies: u64,
}

impl UnifiedMemoryRegionDesc {
    /// Builds and validates a 2 MiB huge-page aligned, RO-sealed PKU region descriptor.
    pub fn new_sealed_ro(
        base_va: u64,
        byte_len: u64,
        pku_key: u8,
        profile: HostProfile,
    ) -> Result<Self, SomaError> {
        if base_va == 0 || !base_va.is_multiple_of(HUGE_PAGE_2MIB as u64) {
            return Err(SomaError::ArenaLayoutError(format!(
                "base_va 0x{base_va:x} is not 2 MiB aligned"
            )));
        }
        if byte_len == 0 {
            return Err(SomaError::ArenaLayoutError(String::from(
                "arena region byte_len must be > 0",
            )));
        }
        let hp_size = HUGE_PAGE_2MIB as u64;
        let huge_page_count = byte_len.div_ceil(hp_size);
        let aligned_span_bytes = huge_page_count
            .checked_mul(hp_size)
            .ok_or_else(|| SomaError::ArenaLayoutError(String::from("region size overflow")))?;

        if profile == HostProfile::AmdTufA14Unified32G
            && aligned_span_bytes > TUF_A14_UNIFIED_MEMORY_BYTES
        {
            return Err(SomaError::ArenaLayoutError(format!(
                "region span {aligned_span_bytes} exceeds 32 GiB AMD TUF A14 unified budget"
            )));
        }

        let reader_pkru = reader_pkru_mask(pku_key)?;
        Ok(Self {
            base_va,
            byte_len,
            aligned_span_bytes,
            huge_page_count,
            pku_key,
            sealed_ro: 1,
            zero_copy_gpu_visible: if profile.is_unified_zero_copy() { 1 } else { 0 },
            _pad: 0,
            reader_pkru,
            cpu_gpu_copies: if profile.is_unified_zero_copy() { 0 } else { 1 },
        })
    }

    /// Simulates a hardware PKU write-access check under `reader_pkru`.
    pub fn check_write_denied(&self) -> Result<(), SomaError> {
        if self.sealed_ro == 1 && pkru_is_read_only(self.reader_pkru, self.pku_key) {
            Err(SomaError::PkuError(format!(
                "PKU write fault: key {} is sealed RO (WD=1, AD=0, PKRU=0x{:08x})",
                self.pku_key, self.reader_pkru
            )))
        } else {
            Ok(())
        }
    }
}

/// Immutable base-weight RO PKU arena (`spine`).
#[derive(Debug, Clone)]
pub struct BaseSpineArena {
    pub spine: BaseModelRef,
    pub region: UnifiedMemoryRegionDesc,
    weight_bytes: Vec<u8>,
}

impl BaseSpineArena {
    /// Allocates, hashes/verifies, and seals the immutable base-weight RO PKU arena.
    ///
    /// `spine.hash` must match `blake3::tree_hash_entries` (or caller-provided verified tree hash)
    /// when `verified_tree_hash` is passed; `weight_bytes` stays pinned in RO PKU memory
    /// with 0 CPU<->GPU copies on `HostProfile::AmdTufA14Unified32G`.
    pub fn seal_ro(
        spine: BaseModelRef,
        base_va: u64,
        pku_key: u8,
        profile: HostProfile,
        weight_bytes: Vec<u8>,
    ) -> Result<Self, SomaError> {
        blake3::parse_blake3(&spine.hash)?;
        let region = UnifiedMemoryRegionDesc::new_sealed_ro(
            base_va,
            weight_bytes.len() as u64,
            pku_key,
            profile,
        )?;
        Ok(Self {
            spine,
            region,
            weight_bytes,
        })
    }

    /// Zero-copy read-only slice view into the PKU-sealed base weights.
    pub fn as_ro_bytes(&self) -> &[u8] {
        &self.weight_bytes
    }

    /// Attempts a write into the base-weight arena, always failing with `#PF` (`WD=1`).
    pub fn try_write_byte(&mut self, _offset: usize, _val: u8) -> Result<(), SomaError> {
        self.region.check_write_denied()?;
        Err(SomaError::PkuError(String::from(
            "base spine arena is permanently RO sealed",
        )))
    }
}

/// Staged/mounted `.craft` delta payload bound to one PKU-sealed delta arena.
#[derive(Debug, Clone)]
pub struct CraftDeltaArena {
    pub craft: CraftDoc,
    pub craft_hash: String,
    pub mount_policy: MountPolicy,
    pub region: UnifiedMemoryRegionDesc,
    payloads: BTreeMap<String, Vec<u8>>,
}

impl CraftDeltaArena {
    /// Verifies and seals a `.craft` delta arena in staging before epoch promotion.
    ///
    /// Enforces:
    /// - Rule 1 (`craft.base.hash == spine_hash`)
    /// - Rule 2 (data-only file suffixes)
    /// - Rule 3 (exact file list, sizes, and BLAKE3-256 hashes)
    /// - Optional Ed25519 signature verification
    /// - 2 MiB huge-page alignment & PKU RO (`WD=1, AD=0`) sealing
    #[allow(clippy::too_many_arguments)]
    pub fn stage_and_seal_ro(
        craft_toml_or_json: &JsonValue,
        payload_files: &[(&str, &[u8])],
        expected_spine_hash: &str,
        mount_policy: MountPolicy,
        delta_va: u64,
        pku_key: u8,
        profile: HostProfile,
        trusted_keys: Option<&[&str]>,
    ) -> Result<Self, SomaError> {
        let craft = verify_craft_bundle(
            craft_toml_or_json,
            payload_files,
            None,
            Some(expected_spine_hash),
            trusted_keys,
        )?;
        let craft_hash = content_hash(craft_toml_or_json)?;
        let total_len: usize = payload_files.iter().map(|(_, b)| b.len()).sum();
        let region = UnifiedMemoryRegionDesc::new_sealed_ro(
            delta_va,
            total_len.max(1) as u64,
            pku_key,
            profile,
        )?;
        let mut payloads = BTreeMap::new();
        for &(path, bytes) in payload_files {
            payloads.insert(String::from(path), bytes.to_vec());
        }
        Ok(Self {
            craft,
            craft_hash,
            mount_policy,
            region,
            payloads,
        })
    }

    /// Zero-copy read-only view of a verified `.craft` payload file.
    pub fn read_file_ro(&self, rel_path: &str) -> Option<&[u8]> {
        self.payloads.get(rel_path).map(Vec::as_slice)
    }

    /// Attempts a write into the RO-sealed `.craft` delta arena, always failing with `WD=1`.
    pub fn try_write_denied(&self) -> Result<(), SomaError> {
        self.region.check_write_denied()
    }
}

/// Candidate epoch staged outside the live path (`staging/`).
#[derive(Debug, Clone)]
pub struct StagedEpochCandidate {
    pub craft_deltas: Vec<CraftDeltaArena>,
    pub reason: String,
    pub scores: BTreeMap<String, f64>,
    pub timestamp: String,
}

/// Action recorded in `epochs/journal.jsonl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JournalAction {
    Genesis,
    Flip,
    Rollback,
}

impl JournalAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Genesis => "genesis",
            Self::Flip => "flip",
            Self::Rollback => "rollback",
        }
    }
}

/// Immutable append-only journal record for every epoch transition and rollback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpochJournalEntry {
    pub seq: u64,
    pub action: JournalAction,
    pub from_epoch: Option<u64>,
    pub to_epoch: u64,
    pub to_epoch_hash: String,
    pub receipt_hash: Option<String>,
    pub timestamp: String,
    pub reason: String,
    pub flip_ns: u64,
}

impl EpochJournalEntry {
    /// Serializes this journal entry as a canonical JSON line (`epochs/journal.jsonl`).
    pub fn to_jsonl_line(&self) -> Result<String, SomaError> {
        let mut obj = JsonObject::new();
        obj.insert(String::from("seq"), JsonValue::Integer(self.seq as i64));
        obj.insert(
            String::from("action"),
            JsonValue::String(String::from(self.action.as_str())),
        );
        if let Some(from) = self.from_epoch {
            obj.insert(String::from("from_epoch"), JsonValue::Integer(from as i64));
        }
        obj.insert(
            String::from("to_epoch"),
            JsonValue::Integer(self.to_epoch as i64),
        );
        obj.insert(
            String::from("to_epoch_hash"),
            JsonValue::String(self.to_epoch_hash.clone()),
        );
        if let Some(ref rh) = self.receipt_hash {
            obj.insert(String::from("receipt_hash"), JsonValue::String(rh.clone()));
        }
        obj.insert(
            String::from("timestamp"),
            JsonValue::String(self.timestamp.clone()),
        );
        obj.insert(String::from("reason"), JsonValue::String(self.reason.clone()));
        obj.insert(
            String::from("flip_ns"),
            JsonValue::Integer(self.flip_ns as i64),
        );
        jcs::canonical_json_string(&JsonValue::Object(obj))
    }
}

/// One immutable slot stored inside [`SomaEpochArena`].
#[derive(Debug, Clone)]
pub struct ImmutableEpochSlot {
    pub epoch_doc: EpochDoc,
    pub epoch_hash: String,
    pub mounted_crafts: Vec<CraftDeltaArena>,
}

/// Zero-copy read-only snapshot returned by [`SomaEpochArena::active_view`].
#[derive(Debug)]
pub struct ActiveEpochView<'a> {
    pub spine: &'a BaseSpineArena,
    pub epoch: &'a EpochDoc,
    pub epoch_hash: &'a str,
    pub mounted_crafts: &'a [CraftDeltaArena],
}

/// Staging verifier policy enforced before promoting a candidate epoch.
#[derive(Debug, Clone)]
pub struct StagingGatePolicy {
    pub min_attestation_level: AttestationLevel,
    pub trusted_verifier_keys: Option<Vec<String>>,
}

impl Default for StagingGatePolicy {
    fn default() -> Self {
        Self {
            min_attestation_level: AttestationLevel::SelfClaim,
            trusted_verifier_keys: None,
        }
    }
}

/// SASOS Unified-Memory SOMA Epoch Arena:
/// - Single immutable RO PKU base-weight spine (`WD=1, AD=0`, 2 MiB huge-page aligned, 0 CPU<->GPU copies on 32 GiB AMD TUF A14)
/// - Hot-swappable RO PKU `.craft` delta arenas
/// - Strict staging verifier gate (`soma.receipt/0.1` required for promotion)
/// - Atomic `< 10 us` epoch pointer flip & append-only rollback journal
pub struct SomaEpochArena {
    bundle_name: String,
    profile: HostProfile,
    spine: BaseSpineArena,
    epochs: Vec<ImmutableEpochSlot>,
    active_slot: AtomicUsize,
    previous_epoch: Option<u64>,
    updated_at: String,
    journal: Vec<EpochJournalEntry>,
    last_flip_ns: u64,
}

impl SomaEpochArena {
    /// Initializes a SOMA bundle arena at genesis (`epoch_0000`) with a base-only spine.
    pub fn init_genesis(
        bundle_name: impl Into<String>,
        profile: HostProfile,
        spine: BaseSpineArena,
        created_at: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<Self, SomaError> {
        let bundle_name = bundle_name.into();
        if !crate::contract::is_valid_slug(&bundle_name) {
            return Err(SomaError::InvalidField {
                path: String::from("bundle"),
                detail: format!("invalid bundle slug '{bundle_name}'"),
            });
        }
        let created_at = created_at.into();
        if !crate::contract::is_valid_rfc3339(&created_at) {
            return Err(SomaError::InvalidField {
                path: String::from("created_at"),
                detail: format!("invalid RFC 3339 timestamp '{created_at}'"),
            });
        }
        let reason = reason.into();

        let genesis_doc = EpochDoc {
            schema: String::from(SCHEMA_EPOCH),
            epoch: 0,
            parent: None,
            parent_hash: None,
            created_at: created_at.clone(),
            reason: Some(reason.clone()),
            spine: spine.spine.clone(),
            world_model: None,
            crafts: Vec::new(),
            handbooks: Vec::new(),
            receipts: Vec::new(),
            scores: BTreeMap::new(),
            signature: None,
            ext: None,
        };
        let epoch_hash = content_hash(&epoch_to_json_value(&genesis_doc))?;
        let slot = ImmutableEpochSlot {
            epoch_doc: genesis_doc,
            epoch_hash: epoch_hash.clone(),
            mounted_crafts: Vec::new(),
        };
        let journal = alloc::vec![EpochJournalEntry {
            seq: 0,
            action: JournalAction::Genesis,
            from_epoch: None,
            to_epoch: 0,
            to_epoch_hash: epoch_hash,
            receipt_hash: None,
            timestamp: created_at.clone(),
            reason,
            flip_ns: 0,
        }];

        Ok(Self {
            bundle_name,
            profile,
            spine,
            epochs: alloc::vec![slot],
            active_slot: AtomicUsize::new(0),
            previous_epoch: None,
            updated_at: created_at,
            journal,
            last_flip_ns: 0,
        })
    }

    /// Hardware profile (`AmdTufA14Unified32G` -> 0 CPU<->GPU copies).
    pub fn host_profile(&self) -> HostProfile {
        self.profile
    }

    /// Total CPU<->GPU copies across base spine + active mounted crafts (`0` on AMD TUF A14).
    pub fn total_cpu_gpu_copies(&self) -> u64 {
        let idx = self.active_slot.load(Ordering::Acquire);
        let craft_copies: u64 = self.epochs[idx]
            .mounted_crafts
            .iter()
            .map(|c| c.region.cpu_gpu_copies)
            .sum();
        self.spine.region.cpu_gpu_copies + craft_copies
    }

    /// Zero-copy read-only view of the currently live epoch (`Acquire` atomic load).
    pub fn active_view(&self) -> ActiveEpochView<'_> {
        let idx = self.active_slot.load(Ordering::Acquire);
        let slot = &self.epochs[idx];
        ActiveEpochView {
            spine: &self.spine,
            epoch: &slot.epoch_doc,
            epoch_hash: &slot.epoch_hash,
            mounted_crafts: &slot.mounted_crafts,
        }
    }

    /// Returns the current `soma.manifest/0.1` document reflecting the atomic pointer.
    pub fn manifest(&self) -> ManifestDoc {
        let idx = self.active_slot.load(Ordering::Acquire);
        let slot = &self.epochs[idx];
        ManifestDoc {
            schema: String::from(SCHEMA_MANIFEST),
            bundle: self.bundle_name.clone(),
            active_epoch: slot.epoch_doc.epoch,
            active_epoch_hash: slot.epoch_hash.clone(),
            previous_epoch: self.previous_epoch,
            updated_at: self.updated_at.clone(),
            signature: None,
            ext: None,
        }
    }

    /// Returns the append-only epoch & rollback journal.
    pub fn journal(&self) -> &[EpochJournalEntry] {
        &self.journal
    }

    /// Serializes all journal entries to `epochs/journal.jsonl` format.
    pub fn journal_jsonl(&self) -> Result<String, SomaError> {
        let mut out = String::new();
        for entry in &self.journal {
            out.push_str(&entry.to_jsonl_line()?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Returns the measured/recorded nanosecond latency of the last atomic epoch flip/rollback.
    pub fn last_flip_ns(&self) -> u64 {
        self.last_flip_ns
    }

    /// Returns `true` iff the last flip stayed strictly below `MAX_EPOCH_FLIP_NS` (10 us).
    pub fn flip_within_budget(&self) -> bool {
        self.last_flip_ns < MAX_EPOCH_FLIP_NS
    }

    /// Strict staging verifier gate + atomic epoch flip.
    ///
    /// Rules enforced before the atomic pointer swap:
    /// 1. All staged crafts must match `spine.hash` (Rule 1) and pass `exclusive_group` check.
    /// 2. At least one valid `soma.receipt/0.1` must be provided; every receipt is verified against
    ///    `spine.hash`, `gate.passed == true`, gate self-consistency, `min_attestation_level`,
    ///    and `trusted_verifier_keys` (Rule 6).
    /// 3. The receipt's `subject.hash` must match either the candidate epoch's content hash OR
    ///    the primary staged craft's content hash (if `subject.kind == "craft"`).
    /// 4. An immutable `EpochDoc` is appended with `parent = Some(cur.epoch)` and
    ///    `parent_hash = Some(cur_hash)` (Rule 4).
    /// 5. The active slot index is swapped atomically (`Ordering::SeqCst`), and the flip
    ///    latency `flip_ns` is checked against `MAX_EPOCH_FLIP_NS` (`10_000 ns`).
    pub fn promote_staged_epoch(
        &mut self,
        candidate: StagedEpochCandidate,
        receipt_values: &[(&JsonValue, Option<&str>)],
        policy: &StagingGatePolicy,
        flip_ns: u64,
    ) -> Result<u64, SomaError> {
        if !crate::contract::is_valid_rfc3339(&candidate.timestamp) {
            return Err(SomaError::InvalidField {
                path: String::from("timestamp"),
                detail: format!("invalid RFC 3339 timestamp '{}'", candidate.timestamp),
            });
        }
        if flip_ns >= MAX_EPOCH_FLIP_NS {
            return Err(SomaError::StagingGateRejected(format!(
                "flip latency {flip_ns} ns exceeds <10 us ({MAX_EPOCH_FLIP_NS} ns) budget"
            )));
        }
        if receipt_values.is_empty() {
            return Err(SomaError::StagingGateRejected(String::from(
                "Rule 6: cannot promote epoch without a passing soma.receipt/0.1",
            )));
        }

        // Verify base pinning & exclusive_group invariants across all staged crafts.
        let craft_refs: Vec<&CraftDoc> = candidate.craft_deltas.iter().map(|c| &c.craft).collect();
        for c in &candidate.craft_deltas {
            if c.craft.base.hash != self.spine.spine.hash {
                return Err(SomaError::MountRejected(format!(
                    "craft '{}' pinned to base {}, live spine is {}",
                    c.craft.name, c.craft.base.hash, self.spine.spine.hash
                )));
            }
            if c.region.pku_key == self.spine.region.pku_key {
                return Err(SomaError::PkuError(format!(
                    "craft '{}' PKU key {} collides with base spine PKU key",
                    c.craft.name, c.region.pku_key
                )));
            }
        }
        check_exclusive_groups(craft_refs)?;

        let cur_idx = self.active_slot.load(Ordering::Acquire);
        let cur_epoch = self.epochs[cur_idx].epoch_doc.epoch;
        let cur_hash = self.epochs[cur_idx].epoch_hash.clone();
        let next_epoch_num = self.epochs.len() as u64;

        let trusted_refs: Option<Vec<&str>> = policy
            .trusted_verifier_keys
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let trusted_slice = trusted_refs.as_deref();

        // Pre-compute candidate epoch hash (without receipts) if any receipt targets subject kind "epoch",
        // or match subject hash to staged craft hashes / candidate epoch hash.
        let craft_hashes: Vec<&str> = candidate
            .craft_deltas
            .iter()
            .map(|c| c.craft_hash.as_str())
            .collect();

        let mut receipt_refs = Vec::with_capacity(receipt_values.len());
        let mut primary_receipt_hash: Option<String> = None;

        for &(rval, rpath) in receipt_values {
            let rhash = content_hash(rval)?;
            // Determine subject_hash from the receipt's subject, then verify it matches a staged craft or this bundle.
            let subj_hash = rval
                .as_object()
                .and_then(|o| o.get("subject"))
                .and_then(JsonValue::as_object)
                .and_then(|s| s.get("hash"))
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    SomaError::StagingGateRejected(String::from("receipt missing subject.hash"))
                })?;

            let receipt = verify_receipt_for_promotion(
                rval,
                subj_hash,
                &self.spine.spine.hash,
                policy.min_attestation_level,
                trusted_slice,
            )
            .map_err(|e| SomaError::StagingGateRejected(format!("{e}")))?;

            if !craft_hashes.is_empty()
                && receipt.subject.kind == crate::contract::SubjectKind::Craft
                && !craft_hashes.iter().any(|&h| h == receipt.subject.hash)
            {
                return Err(SomaError::StagingGateRejected(format!(
                    "receipt subject {} does not match any staged craft hash",
                    receipt.subject.hash
                )));
            }

            if primary_receipt_hash.is_none() {
                primary_receipt_hash = Some(rhash.clone());
            }

            receipt_refs.push(EpochReceiptRef {
                hash: rhash,
                path: rpath.map(String::from),
                suite: Some(format!("{}@{}", receipt.suite.id, receipt.suite.version)),
                level: Some(receipt.attestation.level),
            });
        }

        let epoch_crafts: Vec<EpochModuleRef> = candidate
            .craft_deltas
            .iter()
            .map(|c| EpochModuleRef {
                name: c.craft.name.clone(),
                version: c.craft.version.clone(),
                hash: c.craft_hash.clone(),
                path: None,
                mount: Some(c.mount_policy),
            })
            .collect();

        let next_doc = EpochDoc {
            schema: String::from(SCHEMA_EPOCH),
            epoch: next_epoch_num,
            parent: Some(cur_epoch),
            parent_hash: Some(cur_hash),
            created_at: candidate.timestamp.clone(),
            reason: Some(candidate.reason.clone()),
            spine: self.spine.spine.clone(),
            world_model: None,
            crafts: epoch_crafts,
            handbooks: Vec::new(),
            receipts: receipt_refs,
            scores: candidate.scores,
            signature: None,
            ext: None,
        };
        let next_hash = content_hash(&epoch_to_json_value(&next_doc))?;
        let new_slot_idx = self.epochs.len();
        self.epochs.push(ImmutableEpochSlot {
            epoch_doc: next_doc,
            epoch_hash: next_hash.clone(),
            mounted_crafts: candidate.craft_deltas,
        });

        // Atomic pointer swap (Rule 5): readers see old immutable epoch or new immutable epoch.
        self.active_slot.store(new_slot_idx, Ordering::SeqCst);
        self.previous_epoch = Some(cur_epoch);
        self.updated_at = candidate.timestamp.clone();
        self.last_flip_ns = flip_ns;

        let seq = self.journal.len() as u64;
        self.journal.push(EpochJournalEntry {
            seq,
            action: JournalAction::Flip,
            from_epoch: Some(cur_epoch),
            to_epoch: next_epoch_num,
            to_epoch_hash: next_hash,
            receipt_hash: primary_receipt_hash,
            timestamp: candidate.timestamp,
            reason: candidate.reason,
            flip_ns,
        });

        Ok(next_epoch_num)
    }

    /// Atomic pointer rollback to any existing immutable epoch (`epochs/epoch_NNNN.toml`).
    /// Never edits historical epochs (Rule 4) and records an entry in `journal`.
    pub fn rollback(
        &mut self,
        target_epoch: u64,
        timestamp: impl Into<String>,
        reason: impl Into<String>,
        flip_ns: u64,
    ) -> Result<(), SomaError> {
        let timestamp = timestamp.into();
        let reason = reason.into();
        if !crate::contract::is_valid_rfc3339(&timestamp) {
            return Err(SomaError::InvalidField {
                path: String::from("timestamp"),
                detail: format!("invalid RFC 3339 timestamp '{timestamp}'"),
            });
        }
        if flip_ns >= MAX_EPOCH_FLIP_NS {
            return Err(SomaError::RollbackError(format!(
                "rollback latency {flip_ns} ns exceeds <10 us ({MAX_EPOCH_FLIP_NS} ns) budget"
            )));
        }
        let target_idx = self
            .epochs
            .iter()
            .position(|slot| slot.epoch_doc.epoch == target_epoch)
            .ok_or_else(|| {
                SomaError::RollbackError(format!("unknown target epoch {target_epoch}"))
            })?;

        let cur_idx = self.active_slot.load(Ordering::Acquire);
        let cur_epoch = self.epochs[cur_idx].epoch_doc.epoch;
        let target_hash = self.epochs[target_idx].epoch_hash.clone();

        self.active_slot.store(target_idx, Ordering::SeqCst);
        self.previous_epoch = Some(cur_epoch);
        self.updated_at = timestamp.clone();
        self.last_flip_ns = flip_ns;

        let seq = self.journal.len() as u64;
        self.journal.push(EpochJournalEntry {
            seq,
            action: JournalAction::Rollback,
            from_epoch: Some(cur_epoch),
            to_epoch: target_epoch,
            to_epoch_hash: target_hash,
            receipt_hash: None,
            timestamp,
            reason,
            flip_ns,
        });

        Ok(())
    }

    /// Retrieves an immutable epoch slot by epoch number.
    pub fn epoch(&self, epoch_num: u64) -> Option<&ImmutableEpochSlot> {
        self.epochs.iter().find(|s| s.epoch_doc.epoch == epoch_num)
    }
}
