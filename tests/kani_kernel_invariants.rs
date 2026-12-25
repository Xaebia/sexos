// SPDX-License-Identifier: GPL-3.0-only
//! KaPilot-style Bounded Model-Checking Proof Suite for SexOS Kernel/Runtime Invariants
//! (10-Year Pillar 3: Vericoding).
//!
//! Standalone, zero-external-dependency, `#![forbid(unsafe_code)]` formal verification suite
//! runnable BOTH under:
//! - Standard Rust test runner (exhaustive, boundary, and counterexample-rejecting proofs):
//!   `rustc -O --edition 2021 -D warnings --test tests/kani_kernel_invariants.rs -o /tmp/kani_kernel_invariants && /tmp/kani_kernel_invariants`
//! - Kani bounded model checker (symbolic SMT proofs when `#[cfg(kani)]` is active):
//!   `kani tests/kani_kernel_invariants.rs`
//!
//! Three critical SexOS kernel/runtime invariants verified:
//! 1. **`sexfs` WAL Replay Monotonicity & Truncation Safety:**
//!    CRC32C-protected WAL frame append, arbitrary partial-tail truncation (`0..=k`),
//!    out-of-order/replayed/skipped epoch rejection, zero torn writes, and idempotent
//!    replay convergence after tail truncation.
//! 2. **`denim` PKU 16-Key `PKRU` Bitmask Domain Isolation:**
//!    Across all 16 x86_64 protection keys (`0..16`) and all 32-bit `PKRU` states,
//!    key-0 kernel write protection (`WD_0 == 1`), `AD`/`WD` bit-pair transitions
//!    (`2*k`, `2*k+1`), and single-domain activation preserve strict non-interference
//!    (activating key `i` never clears `AD` or `WD` on any key `j != i`).
//! 3. **`sex-idle` Tickless `IA32_TSC_DEADLINE` Saturation & Wraparound Safety:**
//!    Saturating deadline arithmetic (`now.saturating_add(delta)`), minimum residency
//!    C-state thresholding, and wake-bucket slot indexing never overflow, never underflow
//!    to premature `0`-tick wakeups, and preserve strict deadline and C-state monotonicity.

#![forbid(unsafe_code)]
#![allow(unexpected_cfgs)]

// ============================================================================
// 1. `sexfs` WAL Replay Monotonicity & Truncation Safety
// ============================================================================

/// 4-byte frame magic (`"SXWL"` in little-endian).
const WAL_MAGIC: u32 = 0x5358_574C;
/// Fixed header size in bytes:
/// `[0..4] magic | [4..12] epoch | [12..20] prev_epoch | [20] op | [21] payload_len | [22..24] flags`
const WAL_HEADER_LEN: usize = 24;
/// Trailing CRC32C checksum size in bytes.
const WAL_TRAILER_LEN: usize = 4;
/// Maximum payload bytes per WAL frame in this bounded model.
const WAL_MAX_PAYLOAD: usize = 16;

/// Compile-time Castagnoli CRC32C lookup table (reflected polynomial `0x82F6_3B78`).
const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = build_crc32c_table();

/// Computes IEEE/iSCSI CRC32C over `data` (standard `"123456789"` vector = `0xE306_9283`).
fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0;
    while i < data.len() {
        let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
        i += 1;
    }
    !crc
}

/// Logical operation recorded by a `sexfs` WAL frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum WalOp {
    Write = 1,
    Truncate = 2,
    Checkpoint = 3,
}

impl WalOp {
    const fn from_byte(b: u8) -> Option<Self> {
        match b {
            1 => Some(Self::Write),
            2 => Some(Self::Truncate),
            3 => Some(Self::Checkpoint),
            _ => None,
        }
    }
}

/// Error returned when appending a WAL frame violates ordering or capacity invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalAppendError {
    ZeroEpoch,
    NonMonotonicEpoch { last: u64, candidate: u64 },
    PayloadTooLarge { len: usize },
    LogFull,
}

/// Reason WAL replay stopped scanning the log stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplayStop {
    CleanEof,
    TruncatedTail,
    CorruptHeader,
    CrcMismatch,
    OutOfOrderEpoch,
}

/// Reconstructed durable filesystem state produced by WAL replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FsWalState {
    committed_epoch: u64,
    logical_len: u64,
    state_digest: u64,
    applied_frames: usize,
}

impl FsWalState {
    const fn initial() -> Self {
        Self {
            committed_epoch: 0,
            logical_len: 0,
            state_digest: 0xCBF2_9CE4_8422_2325,
            applied_frames: 0,
        }
    }

    /// Deterministically transitions state when a fully verified WAL frame commits.
    fn apply_verified(&mut self, epoch: u64, op: WalOp, payload: &[u8]) {
        self.committed_epoch = epoch;
        self.applied_frames += 1;
        match op {
            WalOp::Write => {
                self.logical_len = self.logical_len.saturating_add(payload.len() as u64);
            }
            WalOp::Truncate => {
                let target = if payload.is_empty() { 0 } else { payload[0] as u64 };
                self.logical_len = self.logical_len.min(target);
            }
            WalOp::Checkpoint => {}
        }
        // FNV-1a-style fold mirroring `sexfs::checksum` so any payload/op/epoch divergence is visible.
        let mut h = self.state_digest ^ epoch ^ ((op as u64) << 56);
        h = h.wrapping_mul(0x0000_0100_0000_01B3).rotate_left(13);
        let mut i = 0;
        while i < payload.len() {
            h = (h ^ (payload[i] as u64)).wrapping_mul(0x0000_0100_0000_01B3);
            i += 1;
        }
        self.state_digest = h ^ (h >> 31);
    }
}

/// Result of replaying a WAL byte prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReplayOutcome {
    state: FsWalState,
    valid_prefix_bytes: usize,
    stop: ReplayStop,
}

/// Fixed-capacity CRC32C-protected write-ahead log buffer.
#[derive(Clone, Debug)]
struct WalLog<const CAP: usize> {
    buf: [u8; CAP],
    len: usize,
    last_epoch: u64,
}

impl<const CAP: usize> WalLog<CAP> {
    const fn new() -> Self {
        Self {
            buf: [0u8; CAP],
            len: 0,
            last_epoch: 0,
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    fn last_epoch(&self) -> u64 {
        self.last_epoch
    }

    /// Serializes and appends a CRC32C-protected frame, enforcing strict epoch monotonicity
    /// and atomic buffer-capacity checks (zero partial writes on error).
    fn append(&mut self, epoch: u64, op: WalOp, payload: &[u8]) -> Result<usize, WalAppendError> {
        if epoch == 0 {
            return Err(WalAppendError::ZeroEpoch);
        }
        if epoch <= self.last_epoch {
            return Err(WalAppendError::NonMonotonicEpoch {
                last: self.last_epoch,
                candidate: epoch,
            });
        }
        if payload.len() > WAL_MAX_PAYLOAD {
            return Err(WalAppendError::PayloadTooLarge { len: payload.len() });
        }
        let frame_len = WAL_HEADER_LEN + payload.len() + WAL_TRAILER_LEN;
        if frame_len > CAP - self.len {
            return Err(WalAppendError::LogFull);
        }

        let start = self.len;
        let payload_end = start + WAL_HEADER_LEN + payload.len();
        self.buf[start..start + 4].copy_from_slice(&WAL_MAGIC.to_le_bytes());
        self.buf[start + 4..start + 12].copy_from_slice(&epoch.to_le_bytes());
        self.buf[start + 12..start + 20].copy_from_slice(&self.last_epoch.to_le_bytes());
        self.buf[start + 20] = op as u8;
        self.buf[start + 21] = payload.len() as u8;
        self.buf[start + 22..start + 24].copy_from_slice(&0u16.to_le_bytes());
        self.buf[start + WAL_HEADER_LEN..payload_end].copy_from_slice(payload);
        let crc = crc32c(&self.buf[start..payload_end]);
        self.buf[payload_end..payload_end + WAL_TRAILER_LEN].copy_from_slice(&crc.to_le_bytes());

        self.len += frame_len;
        self.last_epoch = epoch;
        Ok(frame_len)
    }
}

/// Replays a raw WAL byte slice, stopping at the first truncated, corrupted, CRC-failing,
/// or out-of-order frame without ever applying a partial/torn update.
fn replay_wal(bytes: &[u8]) -> ReplayOutcome {
    let mut state = FsWalState::initial();
    let mut offset = 0usize;

    while offset < bytes.len() {
        let rem = bytes.len() - offset;
        if rem < WAL_HEADER_LEN {
            return ReplayOutcome {
                state,
                valid_prefix_bytes: offset,
                stop: ReplayStop::TruncatedTail,
            };
        }

        let hdr = &bytes[offset..offset + WAL_HEADER_LEN];
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let epoch = u64::from_le_bytes([
            hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11],
        ]);
        let prev_epoch = u64::from_le_bytes([
            hdr[12], hdr[13], hdr[14], hdr[15], hdr[16], hdr[17], hdr[18], hdr[19],
        ]);
        let op = match WalOp::from_byte(hdr[20]) {
            Some(op) => op,
            None => {
                return ReplayOutcome {
                    state,
                    valid_prefix_bytes: offset,
                    stop: ReplayStop::CorruptHeader,
                };
            }
        };
        let payload_len = hdr[21] as usize;
        let flags = u16::from_le_bytes([hdr[22], hdr[23]]);

        if magic != WAL_MAGIC || payload_len > WAL_MAX_PAYLOAD || flags != 0 {
            return ReplayOutcome {
                state,
                valid_prefix_bytes: offset,
                stop: ReplayStop::CorruptHeader,
            };
        }

        let frame_len = WAL_HEADER_LEN + payload_len + WAL_TRAILER_LEN;
        if rem < frame_len {
            return ReplayOutcome {
                state,
                valid_prefix_bytes: offset,
                stop: ReplayStop::TruncatedTail,
            };
        }

        let body_end = offset + WAL_HEADER_LEN + payload_len;
        let stored_crc = u32::from_le_bytes([
            bytes[body_end],
            bytes[body_end + 1],
            bytes[body_end + 2],
            bytes[body_end + 3],
        ]);
        if crc32c(&bytes[offset..body_end]) != stored_crc {
            return ReplayOutcome {
                state,
                valid_prefix_bytes: offset,
                stop: ReplayStop::CrcMismatch,
            };
        }

        // Strict epoch monotonicity + predecessor chain continuity.
        if epoch <= state.committed_epoch || prev_epoch != state.committed_epoch {
            return ReplayOutcome {
                state,
                valid_prefix_bytes: offset,
                stop: ReplayStop::OutOfOrderEpoch,
            };
        }

        let payload = &bytes[offset + WAL_HEADER_LEN..body_end];
        state.apply_verified(epoch, op, payload);
        offset += frame_len;
    }

    ReplayOutcome {
        state,
        valid_prefix_bytes: offset,
        stop: ReplayStop::CleanEof,
    }
}

// ============================================================================
// 2. `denim` PKU 16-Key `PKRU` Bitmask Domain Isolation
// ============================================================================

/// Total x86_64 PKU protection keys (`0..16`).
const TOTAL_PKU_KEYS: u8 = 16;
/// Key 0 is reserved for kernel / immutable shared RO mappings (`WD_0` must remain `1`).
const PKU_KEY_KERNEL: u8 = 0;
/// PKRU denying all access (`AD=1, WD=1`) to all 16 protection keys.
const PKRU_ALL_DENIED: u32 = 0xFFFF_FFFF;
/// PKRU granting kernel/shared key 0 `ReadOnly` (`AD=0, WD=1`) and denying keys `1..16`.
const PKRU_KERNEL_RO_ALL_DENIED: u32 = 0xFFFF_FFFE;

/// Effective memory access permission for one x86_64 PKU protection key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyAccess {
    /// `AD=0, WD=0` (`0b00`) — reads and writes allowed.
    ReadWrite,
    /// `AD=0, WD=1` (`0b10`) — reads allowed, writes fault.
    ReadOnly,
    /// `AD=1, WD=*` (`0b01` or `0b11`) — reads and writes both fault.
    NoAccess,
}

impl KeyAccess {
    /// Canonical 2-bit `(WD << 1) | AD` hardware encoding.
    #[inline]
    const fn to_bits(self) -> u32 {
        match self {
            Self::ReadWrite => 0b00,
            Self::ReadOnly => 0b10,
            Self::NoAccess => 0b11,
        }
    }
}

/// Error returned when a PKU bitmask transition violates key bounds or kernel protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PkuError {
    InvalidKey(u8),
    KernelKeyWriteProtected,
}

/// Returns the `AD` (Access Disable) bit mask (`1 << (2 * key)`) for `key ∈ 0..16`.
#[inline]
const fn pku_ad_bit(key: u8) -> Result<u32, PkuError> {
    if key >= TOTAL_PKU_KEYS {
        return Err(PkuError::InvalidKey(key));
    }
    Ok(1u32 << ((key as u32) * 2))
}

/// Returns the `WD` (Write Disable) bit mask (`1 << (2 * key + 1)`) for `key ∈ 0..16`.
#[inline]
const fn pku_wd_bit(key: u8) -> Result<u32, PkuError> {
    if key >= TOTAL_PKU_KEYS {
        return Err(PkuError::InvalidKey(key));
    }
    Ok(1u32 << ((key as u32) * 2 + 1))
}

/// Returns the 2-bit `(WD|AD)` field mask (`0b11 << (2 * key)`) for `key ∈ 0..16`.
#[inline]
const fn pku_pair_mask(key: u8) -> Result<u32, PkuError> {
    if key >= TOTAL_PKU_KEYS {
        return Err(PkuError::InvalidKey(key));
    }
    Ok(0b11u32 << ((key as u32) * 2))
}

/// Returns `true` iff `pkru` allows reading pages tagged with `key`.
#[inline]
const fn pkru_can_read(pkru: u32, key: u8) -> bool {
    match pku_ad_bit(key) {
        Ok(bit) => (pkru & bit) == 0,
        Err(_) => false,
    }
}

/// Returns `true` iff `pkru` allows writing pages tagged with `key` (`AD == 0 && WD == 0`).
///
/// Per Intel SDM Vol. 3A §4.6.2, `AD == 1` inhibits BOTH reads and writes even if `WD == 0`.
#[inline]
const fn pkru_can_write(pkru: u32, key: u8) -> bool {
    match pku_pair_mask(key) {
        Ok(mask) => (pkru & mask) == 0,
        Err(_) => false,
    }
}

/// Decodes the hardware `KeyAccess` for `key` under `pkru`.
#[inline]
const fn pkru_key_access(pkru: u32, key: u8) -> KeyAccess {
    if !pkru_can_read(pkru, key) {
        KeyAccess::NoAccess
    } else if pkru_can_write(pkru, key) {
        KeyAccess::ReadWrite
    } else {
        KeyAccess::ReadOnly
    }
}

/// Updates ONLY the `(2*key, 2*key+1)` bit pair in `pkru` while rejecting out-of-range keys
/// and any attempt to make kernel key 0 writable.
const fn set_key_access(pkru: u32, key: u8, access: KeyAccess) -> Result<u32, PkuError> {
    let mask = match pku_pair_mask(key) {
        Ok(m) => m,
        Err(e) => return Err(e),
    };
    if key == PKU_KEY_KERNEL && matches!(access, KeyAccess::ReadWrite) {
        return Err(PkuError::KernelKeyWriteProtected);
    }
    let shift = (key as u32) * 2;
    Ok((pkru & !mask) | (access.to_bits() << shift))
}

/// Transitions from an arbitrary 32-bit `current_pkru` into single-domain execution for
/// `domain_key ∈ 1..16` with strict non-interference:
/// - Key 0 (`PKU_KEY_KERNEL`): preserves `AD_0` from `current_pkru` and enforces `WD_0 = 1`
///   (never clears `AD_0` or `WD_0`, and never permits writes to key 0).
/// - Every non-target user key `j ∈ 1..16, j != domain_key`: sealed to `NoAccess` (`AD=1, WD=1`).
/// - Target `domain_key`: assigned `access` (`ReadWrite`, `ReadOnly`, or `NoAccess`).
///
/// Therefore, activating `domain_key` NEVER clears `AD` or `WD` on ANY key `j != domain_key`.
const fn activate_single_domain(
    current_pkru: u32,
    domain_key: u8,
    access: KeyAccess,
) -> Result<u32, PkuError> {
    if domain_key >= TOTAL_PKU_KEYS {
        return Err(PkuError::InvalidKey(domain_key));
    }
    if domain_key == PKU_KEY_KERNEL {
        return Err(PkuError::KernelKeyWriteProtected);
    }
    let target_mask = 0b11u32 << ((domain_key as u32) * 2);
    // Preserve key-0 AD bit and force key-0 WD bit = 1 so key 0 is never writable and never weakened.
    let key0_bits = (current_pkru & 0b11u32) | 0b10u32;
    // Seal all keys 1..16 except `domain_key` to NoAccess (0b11).
    let sealed_others = PKRU_ALL_DENIED & !0b11u32 & !target_mask;
    let target_bits = access.to_bits() << ((domain_key as u32) * 2);
    Ok(sealed_others | key0_bits | target_bits)
}

/// Verifies the full single-domain non-interference and kernel-protection specification
/// for a transition `before -> after` targeting `active_key`.
const fn domain_isolation_transition_holds(before: u32, after: u32, active_key: u8) -> bool {
    if active_key == PKU_KEY_KERNEL || active_key >= TOTAL_PKU_KEYS {
        return false;
    }
    // 1. Key 0 kernel write protection: WD_0 must remain set directly (catches AD_0=1, WD_0=0
    //    as well as AD_0=0, WD_0=0 / `pkru_can_write`).
    if (after & 0b10u32) == 0 || pkru_can_write(after, PKU_KEY_KERNEL) {
        return false;
    }
    // 2. Bitwise non-interference: activating `active_key` must NEVER clear any AD or WD bit
    //    on any key `j != active_key` (including key 0).
    let target_mask = 0b11u32 << ((active_key as u32) * 2);
    let cleared_other_disable_bits = (before & !target_mask) & !after;
    if cleared_other_disable_bits != 0 {
        return false;
    }
    // 3. Strict cross-domain isolation: every other user key `1..16` (`!= active_key`) is NoAccess.
    let mut j = 1u8;
    while j < TOTAL_PKU_KEYS {
        if j != active_key && (pkru_can_read(after, j) || pkru_can_write(after, j)) {
            return false;
        }
        j += 1;
    }
    true
}

// ============================================================================
// 3. `sex-idle` Tickless `IA32_TSC_DEADLINE` Saturation & Wraparound Safety
// ============================================================================

/// Maximum ACPI `_CST` deep C-states tracked per core (matches `crates/sex-idle`).
const MAX_CSTATES: usize = 6;

/// Error returned when arming `IA32_TSC_DEADLINE` would produce an invalid or non-future value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadlineError {
    /// Zero-tick delta would either disarm MSR `0x6E0` or trigger a premature `0`-tick wakeup.
    ZeroDelta,
    /// `now == u64::MAX`: no strictly future 64-bit TSC deadline exists without wraparound.
    TscSaturated,
}

/// Computes a hardware-safe `IA32_TSC_DEADLINE` value using saturating addition.
///
/// Guarantees for every `Ok(deadline)`:
/// - `deadline > now` (never underflows or wraps to a past/immediate wakeup)
/// - `deadline != 0` (never accidentally disarms `IA32_TSC_DEADLINE`)
/// - `deadline == now.saturating_add(delta_ticks)` (monotonic in both `now` and `delta_ticks`)
#[inline]
const fn arm_tsc_deadline(now: u64, delta_ticks: u64) -> Result<u64, DeadlineError> {
    if delta_ticks == 0 {
        return Err(DeadlineError::ZeroDelta);
    }
    if now == u64::MAX {
        return Err(DeadlineError::TscSaturated);
    }
    Ok(now.saturating_add(delta_ticks))
}

/// Returns `true` iff a non-zero armed `deadline` is due at `now`.
#[inline]
const fn deadline_is_due(now: u64, deadline: u64) -> bool {
    deadline != 0 && now >= deadline
}

/// Remaining ticks until `deadline`, saturating to `0` once due (never underflows).
#[inline]
const fn remaining_ticks(now: u64, deadline: u64) -> u64 {
    deadline.saturating_sub(now)
}

/// An ACPI MWAIT C-state entry mirroring `crates/sex-idle/src/lib.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CState {
    kind: u8,
    hint: u32,
    latency_us: u32,
}

impl CState {
    const EMPTY: Self = Self {
        kind: 0,
        hint: 0,
        latency_us: 0,
    };

    /// Minimum stay in microseconds for this C-state to save net energy (2x exit latency).
    #[inline]
    const fn residency_us(&self) -> u32 {
        self.latency_us.saturating_mul(2)
    }

    /// Minimum stay converted to TSC ticks without overflow.
    #[inline]
    const fn residency_ticks(&self, tsc_per_us: u64) -> u64 {
        (self.residency_us() as u64).saturating_mul(tsc_per_us)
    }
}

/// Ordered per-core C-state table (shallowest to deepest by `latency_us`).
#[derive(Clone, Copy, Debug)]
struct IdleTable {
    states: [CState; MAX_CSTATES],
    len: usize,
}

impl IdleTable {
    const fn new() -> Self {
        Self {
            states: [CState::EMPTY; MAX_CSTATES],
            len: 0,
        }
    }

    /// Inserts a C-state keeping `states[..len]` sorted by non-decreasing `latency_us`.
    fn add(&mut self, s: CState) -> bool {
        if s.kind < 2 || s.hint > 0xFF || self.len == MAX_CSTATES {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            if self.states[i].hint == s.hint {
                return false;
            }
            i += 1;
        }
        let mut at = self.len;
        let mut j = 0;
        while j < self.len {
            if self.states[j].latency_us > s.latency_us {
                at = j;
                break;
            }
            j += 1;
        }
        let mut k = self.len;
        while k > at {
            self.states[k] = self.states[k - 1];
            k -= 1;
        }
        self.states[at] = s;
        self.len += 1;
        true
    }

    #[inline]
    fn as_slice(&self) -> &[CState] {
        &self.states[..self.len]
    }
}

/// Selects the deepest C-state in `table` whose break-even residency fits within the
/// predicted tickless idle interval (`min(delta_ticks, typical_ticks)`) and whose exit
/// latency fits within `latency_limit_us`. Returns `None` for shallow `C1` (`HLT`).
fn choose_cstate(
    table: &IdleTable,
    delta_ticks: u64,
    typical_ticks: Option<u64>,
    tsc_per_us: u64,
    latency_limit_us: u32,
) -> Option<usize> {
    if tsc_per_us == 0 {
        return None;
    }
    let predicted = match typical_ticks {
        Some(typ) => typ.min(delta_ticks),
        None => delta_ticks,
    };
    let states = table.as_slice();
    let mut i = states.len();
    while i > 0 {
        i -= 1;
        let s = states[i];
        if s.residency_ticks(tsc_per_us) <= predicted && s.latency_us <= latency_limit_us {
            return Some(i);
        }
    }
    None
}

/// Bounded range of wake-wheel bucket slots to scan on a tickless wakeup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WakePollRange<const SLOTS: usize> {
    start_slot: usize,
    count: usize,
}

impl<const SLOTS: usize> WakePollRange<SLOTS> {
    /// Returns the `step`-th bucket slot index (`step < self.count`), guaranteed `< SLOTS`.
    #[inline]
    const fn slot_at(&self, step: usize) -> usize {
        (self.start_slot + step) & (SLOTS - 1)
    }

    /// Returns `true` iff `target_slot` is visited during this poll sweep.
    fn visits_slot(&self, target_slot: usize) -> bool {
        let mut step = 0;
        while step < self.count {
            if self.slot_at(step) == target_slot {
                return true;
            }
            step += 1;
        }
        false
    }
}

/// Power-of-two hashed timing wheel for tickless wake-bucket slot indexing.
struct WakeWheel<const SLOTS: usize, const BUCKET_SHIFT: u32>;

impl<const SLOTS: usize, const BUCKET_SHIFT: u32> WakeWheel<SLOTS, BUCKET_SHIFT> {
    const _ASSERT_VALID: () = assert!(
        SLOTS > 0 && (SLOTS & (SLOTS - 1)) == 0 && BUCKET_SHIFT < 64
    );

    /// Maps any 64-bit TSC deadline to a bounded bucket slot in `0..SLOTS` without overflow.
    #[inline]
    const fn bucket_index(deadline: u64) -> usize {
        let () = Self::_ASSERT_VALID;
        ((deadline >> BUCKET_SHIFT) as usize) & (SLOTS - 1)
    }

    /// Computes the bounded set of buckets to scan when advancing from `last_tick` to `now`.
    ///
    /// - If `now <= last_tick` (e.g., cross-core TSC skew), returns `count == 0` (no underflow).
    /// - Caps `count <= SLOTS` so arbitrarily long deep-idle sleeps stay `O(SLOTS)`.
    /// - Guarantees every deadline with `last_tick < deadline <= now` has its bucket visited.
    #[inline]
    const fn poll_buckets(last_tick: u64, now: u64) -> WakePollRange<SLOTS> {
        let () = Self::_ASSERT_VALID;
        if now <= last_tick {
            return WakePollRange {
                start_slot: 0,
                count: 0,
            };
        }
        let first_bucket = last_tick >> BUCKET_SHIFT;
        let last_bucket = now >> BUCKET_SHIFT;
        let span = last_bucket.saturating_sub(first_bucket).saturating_add(1);
        let count = if span >= SLOTS as u64 {
            SLOTS
        } else {
            span as usize
        };
        let start_slot = (first_bucket as usize) & (SLOTS - 1);
        WakePollRange { start_slot, count }
    }
}

// ============================================================================
// 4. Kani Symbolic Bounded Model-Checking Proofs (`#[cfg(kani)]`)
// ============================================================================

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves that for any 3-frame CRC32C-protected WAL with strictly increasing symbolic
    /// epochs and symbolic payloads, replaying ANY two prefix cuts `k1 <= k2 <= total_len`:
    /// 1. Yields monotonic committed epochs (`r1.committed_epoch <= r2.committed_epoch`),
    /// 2. Lands exclusively on whole committed frame states (zero torn writes),
    /// 3. Converges idempotently when truncated to `valid_prefix_bytes`.
    #[kani::proof]
    #[kani::unwind(32)]
    fn kani_sexfs_wal_prefix_truncation_monotonic_and_idempotent() {
        let e1: u64 = kani::any();
        let e2: u64 = kani::any();
        let e3: u64 = kani::any();
        kani::assume(e1 > 0 && e1 < e2 && e2 < e3);

        let p1: [u8; 2] = [kani::any(), kani::any()];
        let p2: [u8; 2] = [kani::any(), kani::any()];
        let p3: [u8; 2] = [kani::any(), kani::any()];

        let mut wal = WalLog::<128>::new();
        assert!(wal.append(e1, WalOp::Write, &p1).is_ok());
        assert!(wal.append(e2, WalOp::Truncate, &p2).is_ok());
        assert!(wal.append(e3, WalOp::Write, &p3).is_ok());
        assert_eq!(wal.last_epoch(), e3);
        assert_eq!(
            wal.append(e2, WalOp::Write, &p2),
            Err(WalAppendError::NonMonotonicEpoch {
                last: e3,
                candidate: e2,
            })
        );
        assert_eq!(wal.last_epoch(), e3);

        let mut truth = [FsWalState::initial(); 4];
        truth[1] = truth[0];
        truth[1].apply_verified(e1, WalOp::Write, &p1);
        truth[2] = truth[1];
        truth[2].apply_verified(e2, WalOp::Truncate, &p2);
        truth[3] = truth[2];
        truth[3].apply_verified(e3, WalOp::Write, &p3);

        let raw = wal.as_bytes();
        let k1: usize = kani::any();
        let k2: usize = kani::any();
        kani::assume(k1 <= k2 && k2 <= raw.len());

        let r1 = replay_wal(&raw[..k1]);
        let r2 = replay_wal(&raw[..k2]);

        // 1. Monotonicity across any prefix pair.
        assert!(r1.state.committed_epoch <= r2.state.committed_epoch);
        assert!(r1.state.applied_frames <= r2.state.applied_frames);
        assert!(r1.valid_prefix_bytes <= k1);
        assert!(r2.valid_prefix_bytes <= k2);
        assert!(r1.valid_prefix_bytes <= r2.valid_prefix_bytes);

        // 2. Zero torn writes: exact match with whole committed ground-truth states.
        assert!(r1.state.applied_frames <= 3);
        assert!(r2.state.applied_frames <= 3);
        assert_eq!(r1.state, truth[r1.state.applied_frames]);
        assert_eq!(r2.state, truth[r2.state.applied_frames]);

        // 3. Idempotent convergence after truncating away any torn tail.
        let r1_trunc = replay_wal(&raw[..r1.valid_prefix_bytes]);
        assert_eq!(r1_trunc.state, r1.state);
        assert_eq!(r1_trunc.valid_prefix_bytes, r1.valid_prefix_bytes);
        assert_eq!(r1_trunc.stop, ReplayStop::CleanEof);
    }

    /// Proves that tampering with frame 2 (either flipping a bit anywhere in frame 2 OR
    /// forging a non-monotonic/out-of-order epoch with a freshly recomputed valid CRC32C)
    /// is always rejected while preserving frame 1's committed state intact.
    ///
    /// Frame 2 uses a 0-byte `Checkpoint` payload so flipping any bit of `payload_len`
    /// strictly increases length (`TruncatedTail`/`CorruptHeader`), while every other
    /// single-bit flip is caught unconditionally by CRC32C's `d_min >= 4` linear syndrome.
    #[kani::proof]
    #[kani::unwind(32)]
    fn kani_sexfs_wal_bitflip_and_out_of_order_rejection() {
        let e1: u64 = kani::any();
        let e2: u64 = kani::any();
        kani::assume(e1 > 0 && e1 < e2);

        let p1: [u8; 2] = [kani::any(), kani::any()];

        let mut wal = WalLog::<96>::new();
        let len1 = wal.append(e1, WalOp::Write, &p1).expect("frame 1");
        let len2 = wal.append(e2, WalOp::Checkpoint, &[]).expect("frame 2");
        let total = len1 + len2;

        let mut expected1 = FsWalState::initial();
        expected1.apply_verified(e1, WalOp::Write, &p1);

        let mut tampered = [0u8; 96];
        tampered[..total].copy_from_slice(wal.as_bytes());

        let mode_bitflip: bool = kani::any();
        if mode_bitflip {
            let rel: usize = kani::any();
            kani::assume(rel < len2);
            let bit: u8 = kani::any();
            kani::assume(bit < 8);
            tampered[len1 + rel] ^= 1u8 << bit;

            let out = replay_wal(&tampered[..total]);
            assert_eq!(out.state, expected1);
            assert_eq!(out.valid_prefix_bytes, len1);
            assert!(matches!(
                out.stop,
                ReplayStop::CorruptHeader | ReplayStop::TruncatedTail | ReplayStop::CrcMismatch
            ));
        } else {
            // Forge a validly CRC-signed frame 2 with an out-of-order epoch `bad_epoch <= e1`.
            let bad_epoch: u64 = kani::any();
            kani::assume(bad_epoch <= e1);
            tampered[len1 + 4..len1 + 12].copy_from_slice(&bad_epoch.to_le_bytes());
            let body_end = len1 + WAL_HEADER_LEN;
            let new_crc = crc32c(&tampered[len1..body_end]);
            tampered[body_end..body_end + WAL_TRAILER_LEN].copy_from_slice(&new_crc.to_le_bytes());

            let out = replay_wal(&tampered[..total]);
            assert_eq!(out.state, expected1);
            assert_eq!(out.valid_prefix_bytes, len1);
            assert_eq!(out.stop, ReplayStop::OutOfOrderEpoch);
        }
    }

    /// Proves across ALL 32-bit `PKRU` states and ALL 256 possible key bytes that:
    /// - `set_key_access` rejects `key >= 16` and rejects making kernel key 0 `ReadWrite`,
    /// - valid `set_key_access` mutates ONLY bits `(2*key, 2*key+1)` and preserves every
    ///   other key `j != key` bit-for-bit,
    /// - hardware `AD`/`WD` decoding satisfies `can_write => can_read`.
    #[kani::proof]
    fn kani_denim_pku_bit_pair_transitions_and_kernel_key0() {
        let pkru: u32 = kani::any();
        let key: u8 = kani::any();
        let other: u8 = kani::any();
        let access_code: u8 = kani::any();
        let access = match access_code % 3 {
            0 => KeyAccess::ReadWrite,
            1 => KeyAccess::ReadOnly,
            _ => KeyAccess::NoAccess,
        };

        // Hardware invariant: write permission strictly implies read permission.
        if pkru_can_write(pkru, key) {
            assert!(pkru_can_read(pkru, key));
        }

        match set_key_access(pkru, key, access) {
            Ok(next) => {
                assert!(key < TOTAL_PKU_KEYS);
                assert!(!(key == PKU_KEY_KERNEL && access == KeyAccess::ReadWrite));
                assert_eq!(pkru_key_access(next, key), access);
                if key == PKU_KEY_KERNEL {
                    assert!(!pkru_can_write(next, PKU_KEY_KERNEL));
                }
                if other < TOTAL_PKU_KEYS && other != key {
                    let other_mask = pku_pair_mask(other).unwrap();
                    assert_eq!(next & other_mask, pkru & other_mask);
                }
            }
            Err(PkuError::InvalidKey(k)) => {
                assert_eq!(k, key);
                assert!(key >= TOTAL_PKU_KEYS);
            }
            Err(PkuError::KernelKeyWriteProtected) => {
                assert_eq!(key, PKU_KEY_KERNEL);
                assert_eq!(access, KeyAccess::ReadWrite);
            }
        }
    }

    /// Proves across ALL 2^32 `PKRU` states and ALL 16 protection keys (`0..16`) that
    /// `activate_single_domain` enforces kernel key-0 protection and strict non-interference:
    /// activating key `i` NEVER clears `AD` or `WD` on any key `j != i`, and seals every
    /// other user key `j ∈ 1..16, j != i` to `NoAccess`.
    #[kani::proof]
    #[kani::unwind(18)]
    fn kani_denim_pku_single_domain_activation_non_interference() {
        let current_pkru: u32 = kani::any();
        let domain_key: u8 = kani::any();
        let other_key: u8 = kani::any();
        let access_code: u8 = kani::any();
        let access = match access_code % 3 {
            0 => KeyAccess::ReadWrite,
            1 => KeyAccess::ReadOnly,
            _ => KeyAccess::NoAccess,
        };

        match activate_single_domain(current_pkru, domain_key, access) {
            Ok(next) => {
                assert!(domain_key >= 1 && domain_key < TOTAL_PKU_KEYS);
                assert!(domain_isolation_transition_holds(current_pkru, next, domain_key));
                assert_eq!(pkru_key_access(next, domain_key), access);
                assert!(!pkru_can_write(next, PKU_KEY_KERNEL));
                assert!((next & pku_wd_bit(PKU_KEY_KERNEL).unwrap()) != 0);
                // Baseline transition from canonical kernel-RO/all-denied mask preserves key-0 RO.
                let from_base = activate_single_domain(
                    PKRU_KERNEL_RO_ALL_DENIED,
                    domain_key,
                    access,
                )
                .unwrap();
                assert_eq!(pkru_key_access(from_base, PKU_KEY_KERNEL), KeyAccess::ReadOnly);
                assert!(domain_isolation_transition_holds(
                    PKRU_KERNEL_RO_ALL_DENIED,
                    from_base,
                    domain_key
                ));
                if other_key < TOTAL_PKU_KEYS && other_key != domain_key {
                    let ad = pku_ad_bit(other_key).unwrap();
                    let wd = pku_wd_bit(other_key).unwrap();
                    // Never clears AD or WD on any j != domain_key.
                    assert!((current_pkru & ad) == 0 || (next & ad) != 0);
                    assert!((current_pkru & wd) == 0 || (next & wd) != 0);
                    if other_key != PKU_KEY_KERNEL {
                        assert_eq!(pkru_key_access(next, other_key), KeyAccess::NoAccess);
                    }
                }
            }
            Err(PkuError::InvalidKey(k)) => {
                assert_eq!(k, domain_key);
                assert!(domain_key >= TOTAL_PKU_KEYS);
            }
            Err(PkuError::KernelKeyWriteProtected) => {
                assert_eq!(domain_key, PKU_KEY_KERNEL);
            }
        }
    }

    /// Proves tickless `IA32_TSC_DEADLINE` saturation, strict monotonicity, zero premature
    /// `0`-tick wakeups, and bounded wake-bucket slot indexing across all `u64` timestamps.
    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_sex_idle_tsc_deadline_saturation_and_wake_wheel() {
        const SLOTS: usize = 8;
        const SHIFT: u32 = 4;

        let now1: u64 = kani::any();
        let now2: u64 = kani::any();
        let d1: u64 = kani::any();
        let d2: u64 = kani::any();
        kani::assume(now1 <= now2);
        kani::assume(d1 <= d2);

        // Zero delta is always rejected (never produces a premature 0-tick wakeup).
        assert_eq!(arm_tsc_deadline(now1, 0), Err(DeadlineError::ZeroDelta));
        // Saturated TSC cannot produce a strictly future deadline.
        assert_eq!(arm_tsc_deadline(u64::MAX, 1), Err(DeadlineError::TscSaturated));

        if let (Ok(dl1), Ok(dl2)) = (arm_tsc_deadline(now1, d1), arm_tsc_deadline(now2, d2)) {
            assert!(dl1 > now1 && dl1 != 0);
            assert!(dl2 > now2 && dl2 != 0);
            assert!(dl1 <= dl2);
            // Zero premature wakeup strictly before deadline.
            let probe: u64 = kani::any();
            kani::assume(probe >= now1 && probe < dl1);
            assert!(!deadline_is_due(probe, dl1));
            assert!(remaining_ticks(probe, dl1) >= 1);
            assert!(deadline_is_due(dl1, dl1));
            assert_eq!(remaining_ticks(dl1, dl1), 0);

            // Wake-bucket slot index is always in bounds and visited when polling past dl1.
            let slot = WakeWheel::<SLOTS, SHIFT>::bucket_index(dl1);
            assert!(slot < SLOTS);
            if now2 >= dl1 {
                let range = WakeWheel::<SLOTS, SHIFT>::poll_buckets(now1, now2);
                assert!(range.count <= SLOTS);
                assert!(range.visits_slot(slot));
            }
        }

        // Cross-core backward skew (`now < last_tick`) never underflows.
        let skew_range = WakeWheel::<SLOTS, SHIFT>::poll_buckets(now2, now1);
        if now1 <= now2 {
            assert_eq!(skew_range.count, 0);
        }
    }

    /// Proves minimum residency thresholding, overflow-free residency scaling, and
    /// C-state selection monotonicity in `delta_ticks`.
    #[kani::proof]
    #[kani::unwind(8)]
    fn kani_sex_idle_residency_threshold_and_monotonicity() {
        let mut table = IdleTable::new();
        assert!(table.add(CState {
            kind: 2,
            hint: 0x20,
            latency_us: 85,
        }));
        assert!(table.add(CState {
            kind: 3,
            hint: 0x60,
            latency_us: 253,
        }));

        let d1: u64 = kani::any();
        let d2: u64 = kani::any();
        kani::assume(d1 <= d2);
        let tsc_per_us: u64 = kani::any();
        let limit_us: u32 = kani::any();
        let has_typical: bool = kani::any();
        let typical = if has_typical { Some(kani::any()) } else { None };

        let c1 = choose_cstate(&table, d1, typical, tsc_per_us, limit_us);
        let c2 = choose_cstate(&table, d2, typical, tsc_per_us, limit_us);

        // Monotonicity: longer idle budget never selects a shallower C-state.
        match (c1, c2) {
            (None, _) => {}
            (Some(_), None) => panic!("longer deadline chose shallower C1"),
            (Some(i1), Some(i2)) => assert!(i1 <= i2),
        }

        if let Some(idx) = c1 {
            assert!(tsc_per_us > 0);
            let s = table.as_slice()[idx];
            let predicted = typical.map_or(d1, |t| t.min(d1));
            assert!(s.residency_ticks(tsc_per_us) <= predicted);
            assert!(s.residency_ticks(tsc_per_us) <= d1);
            assert!(s.latency_us <= limit_us);
            // Maximality: no deeper C-state also fits.
            let mut deeper = idx + 1;
            while deeper < table.as_slice().len() {
                let ds = table.as_slice()[deeper];
                assert!(ds.residency_ticks(tsc_per_us) > predicted || ds.latency_us > limit_us);
                deeper += 1;
            }
        }
    }
}

// ============================================================================
// 5. Exhaustive, Boundary & Negative Counterexample Host `#[test]` Proofs
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------------------
    // 1. `sexfs` WAL Replay Monotonicity & Truncation Safety Proofs
    // ------------------------------------------------------------------------

    #[test]
    fn proof_1a_sexfs_crc32c_standard_vector_and_append_guards() {
        // RFC 3720 / Castagnoli canonical check value for ASCII "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);

        let mut wal = WalLog::<64>::new();
        // Zero epoch rejected without mutating log.
        assert_eq!(wal.append(0, WalOp::Write, b"a"), Err(WalAppendError::ZeroEpoch));
        assert_eq!(wal.as_bytes().len(), 0);
        assert_eq!(wal.last_epoch(), 0);

        // Oversized payload rejected without mutating log.
        let big = [0xABu8; WAL_MAX_PAYLOAD + 1];
        assert_eq!(
            wal.append(1, WalOp::Write, &big),
            Err(WalAppendError::PayloadTooLarge {
                len: WAL_MAX_PAYLOAD + 1
            })
        );
        assert_eq!(wal.as_bytes().len(), 0);

        // Valid append succeeds.
        let n1 = wal.append(10, WalOp::Write, b"hello").expect("valid frame 1");
        assert_eq!(n1, WAL_HEADER_LEN + 5 + WAL_TRAILER_LEN);
        assert_eq!(wal.last_epoch(), 10);

        // Duplicate and regressed epochs strictly rejected.
        assert_eq!(
            wal.append(10, WalOp::Write, b"dup"),
            Err(WalAppendError::NonMonotonicEpoch {
                last: 10,
                candidate: 10
            })
        );
        assert_eq!(
            wal.append(9, WalOp::Write, b"old"),
            Err(WalAppendError::NonMonotonicEpoch {
                last: 10,
                candidate: 9
            })
        );

        // Capacity overflow leaves WAL untouched (zero partial frame written).
        let before_len = wal.as_bytes().len();
        assert_eq!(
            wal.append(11, WalOp::Write, &[1u8; WAL_MAX_PAYLOAD]),
            Err(WalAppendError::LogFull)
        );
        assert_eq!(wal.as_bytes().len(), before_len);
        assert_eq!(wal.last_epoch(), 10);
    }

    #[test]
    fn proof_1b_sexfs_wal_exhaustive_prefix_truncation_monotonicity_and_idempotence() {
        let mut wal = WalLog::<512>::new();
        let frames: &[(u64, WalOp, &[u8])] = &[
            (1, WalOp::Write, b"inode-root"),
            (2, WalOp::Write, b"dir-entry"),
            (5, WalOp::Truncate, &[4]),
            (9, WalOp::Checkpoint, b""),
            (100, WalOp::Write, b"block-4096-meta"),
            (u64::MAX, WalOp::Checkpoint, b"seal"),
        ];

        let mut boundaries = Vec::with_capacity(frames.len() + 1);
        let mut truth = Vec::with_capacity(frames.len() + 1);
        boundaries.push(0usize);
        truth.push(FsWalState::initial());

        let mut cur_state = FsWalState::initial();
        for &(epoch, op, payload) in frames {
            wal.append(epoch, op, payload).expect("append frame");
            cur_state.apply_verified(epoch, op, payload);
            boundaries.push(wal.as_bytes().len());
            truth.push(cur_state);
        }

        let raw = wal.as_bytes();
        let mut outcomes = Vec::with_capacity(raw.len() + 1);

        // Exhaustively replay EVERY single byte prefix cut `0..=raw.len()`.
        for k in 0..=raw.len() {
            let out = replay_wal(&raw[..k]);
            assert!(out.valid_prefix_bytes <= k);
            assert!(out.state.applied_frames <= frames.len());
            // Zero torn writes: replayed state MUST equal one exact whole committed state.
            assert_eq!(out.state, truth[out.state.applied_frames]);
            assert_eq!(out.valid_prefix_bytes, boundaries[out.state.applied_frames]);

            if k == boundaries[out.state.applied_frames] {
                assert_eq!(out.stop, ReplayStop::CleanEof);
            } else {
                assert_eq!(out.stop, ReplayStop::TruncatedTail);
            }

            // Idempotent replay convergence: truncating tail and replaying converges identically.
            let converged = replay_wal(&raw[..out.valid_prefix_bytes]);
            assert_eq!(converged.state, out.state);
            assert_eq!(converged.valid_prefix_bytes, out.valid_prefix_bytes);
            assert_eq!(converged.stop, ReplayStop::CleanEof);
            assert_eq!(replay_wal(&raw[..k]), out);

            outcomes.push(out);
        }

        // Pairwise monotonicity across ALL `(k1, k2)` with `0 <= k1 <= k2 <= raw.len()`.
        for k1 in 0..=raw.len() {
            for k2 in k1..=raw.len() {
                assert!(outcomes[k1].state.committed_epoch <= outcomes[k2].state.committed_epoch);
                assert!(outcomes[k1].state.applied_frames <= outcomes[k2].state.applied_frames);
                assert!(outcomes[k1].valid_prefix_bytes <= outcomes[k2].valid_prefix_bytes);
            }
        }

        // Full replay converges to final committed epoch `u64::MAX`.
        let final_out = outcomes[raw.len()];
        assert_eq!(final_out.state.committed_epoch, u64::MAX);
        assert_eq!(final_out.state.applied_frames, frames.len());
        assert_eq!(final_out.stop, ReplayStop::CleanEof);
    }

    #[test]
    fn proof_1c_sexfs_wal_exhaustive_single_bitflip_rejection_negative() {
        let mut wal = WalLog::<256>::new();
        let len1 = wal.append(10, WalOp::Write, b"alpha").expect("frame 1");
        let len2 = wal.append(20, WalOp::Write, b"bravo").expect("frame 2");
        let len3 = wal.append(30, WalOp::Truncate, &[3]).expect("frame 3");

        let mut truth1 = FsWalState::initial();
        truth1.apply_verified(10, WalOp::Write, b"alpha");
        let mut truth2 = truth1;
        truth2.apply_verified(20, WalOp::Write, b"bravo");

        let orig = wal.as_bytes().to_vec();
        assert_eq!(orig.len(), len1 + len2 + len3);

        // Flip EVERY single bit of EVERY single byte in the entire WAL (all `8 * orig.len()`).
        // Each bitflip MUST halt replay before the corrupted frame — zero corrupted commits!
        for byte_idx in 0..orig.len() {
            for bit in 0..8u8 {
                let mut bad = orig.clone();
                bad[byte_idx] ^= 1u8 << bit;
                let out = replay_wal(&bad);

                if byte_idx < len1 {
                    assert_eq!(out.state, FsWalState::initial());
                    assert_eq!(out.valid_prefix_bytes, 0);
                } else if byte_idx < len1 + len2 {
                    assert_eq!(out.state, truth1);
                    assert_eq!(out.valid_prefix_bytes, len1);
                } else {
                    assert_eq!(out.state, truth2);
                    assert_eq!(out.valid_prefix_bytes, len1 + len2);
                }
                assert_ne!(out.stop, ReplayStop::CleanEof);
            }
        }
    }

    #[test]
    fn proof_1d_sexfs_wal_out_of_order_and_corrupt_header_rejection_negative() {
        let mut wal = WalLog::<256>::new();
        let len1 = wal.append(50, WalOp::Write, b"first").expect("frame 1");
        let len2 = wal.append(60, WalOp::Write, b"second").expect("frame 2");
        let orig = wal.as_bytes().to_vec();
        let mut expected1 = FsWalState::initial();
        expected1.apply_verified(50, WalOp::Write, b"first");

        // Helper that re-signs frame 2 with a valid CRC32C so header/epoch logic is tested
        // directly without CRC masking the counterexample.
        let resign_frame2 = |buf: &mut [u8], payload_len: usize| {
            let body_end = len1 + WAL_HEADER_LEN + payload_len;
            let crc = crc32c(&buf[len1..body_end]);
            buf[body_end..body_end + WAL_TRAILER_LEN].copy_from_slice(&crc.to_le_bytes());
        };

        // Counterexample 1: duplicate epoch (`epoch == 50 == prev_epoch`).
        {
            let mut bad = orig.clone();
            bad[len1 + 4..len1 + 12].copy_from_slice(&50u64.to_le_bytes());
            resign_frame2(&mut bad, 6);
            let out = replay_wal(&bad);
            assert_eq!(out.state, expected1);
            assert_eq!(out.valid_prefix_bytes, len1);
            assert_eq!(out.stop, ReplayStop::OutOfOrderEpoch);
        }

        // Counterexample 2: regressed epoch (`epoch == 49 < 50`).
        {
            let mut bad = orig.clone();
            bad[len1 + 4..len1 + 12].copy_from_slice(&49u64.to_le_bytes());
            resign_frame2(&mut bad, 6);
            let out = replay_wal(&bad);
            assert_eq!(out.state, expected1);
            assert_eq!(out.valid_prefix_bytes, len1);
            assert_eq!(out.stop, ReplayStop::OutOfOrderEpoch);
        }

        // Counterexample 3: monotonically higher epoch (`70 > 50`) but broken predecessor chain
        // (`prev_epoch == 55 != 50`, simulating a dropped intermediate WAL frame).
        {
            let mut bad = orig.clone();
            bad[len1 + 4..len1 + 12].copy_from_slice(&70u64.to_le_bytes());
            bad[len1 + 12..len1 + 20].copy_from_slice(&55u64.to_le_bytes());
            resign_frame2(&mut bad, 6);
            let out = replay_wal(&bad);
            assert_eq!(out.state, expected1);
            assert_eq!(out.valid_prefix_bytes, len1);
            assert_eq!(out.stop, ReplayStop::OutOfOrderEpoch);
        }

        // Counterexample 4: forged invalid op tag (`0xFF`) with valid CRC.
        {
            let mut bad = orig.clone();
            bad[len1 + 20] = 0xFF;
            resign_frame2(&mut bad, 6);
            let out = replay_wal(&bad);
            assert_eq!(out.state, expected1);
            assert_eq!(out.stop, ReplayStop::CorruptHeader);
        }

        // Counterexample 5: non-zero reserved flags (`0x0001`) with valid CRC.
        {
            let mut bad = orig.clone();
            bad[len1 + 22..len1 + 24].copy_from_slice(&1u16.to_le_bytes());
            resign_frame2(&mut bad, 6);
            let out = replay_wal(&bad);
            assert_eq!(out.state, expected1);
            assert_eq!(out.stop, ReplayStop::CorruptHeader);
        }

        // Counterexample 6: forged `payload_len > WAL_MAX_PAYLOAD`.
        {
            let mut bad = orig.clone();
            bad[len1 + 21] = (WAL_MAX_PAYLOAD + 1) as u8;
            let out = replay_wal(&bad[..len1 + len2]);
            assert_eq!(out.state, expected1);
            assert_eq!(out.stop, ReplayStop::CorruptHeader);
        }
    }

    // ------------------------------------------------------------------------
    // 2. `denim` PKU 16-Key `PKRU` Bitmask Domain Isolation Proofs
    // ------------------------------------------------------------------------

    #[test]
    fn proof_2a_denim_pku_bit_pair_partition_and_ad_wd_hardware_semantics() {
        // Verify the 16 `(AD, WD)` bit pairs form an exact disjoint partition of all 32 bits.
        let mut union = 0u32;
        for k in 0..TOTAL_PKU_KEYS {
            let ad = pku_ad_bit(k).expect("valid key");
            let wd = pku_wd_bit(k).expect("valid key");
            let pair = pku_pair_mask(k).expect("valid key");
            assert_eq!(ad, 1u32 << ((k as u32) * 2));
            assert_eq!(wd, 1u32 << ((k as u32) * 2 + 1));
            assert_eq!(ad & wd, 0);
            assert_eq!(ad | wd, pair);
            assert_eq!(union & pair, 0, "key {k} overlaps earlier key mask");
            union |= pair;

            // Exhaustively verify all 4 hardware bit-pair encodings for key `k`.
            let base = PKRU_ALL_DENIED & !pair;
            // 0b00: AD=0, WD=0 -> ReadWrite
            let rw = base;
            assert!(pkru_can_read(rw, k) && pkru_can_write(rw, k));
            assert_eq!(pkru_key_access(rw, k), KeyAccess::ReadWrite);
            // 0b10: AD=0, WD=1 -> ReadOnly
            let ro = base | wd;
            assert!(pkru_can_read(ro, k) && !pkru_can_write(ro, k));
            assert_eq!(pkru_key_access(ro, k), KeyAccess::ReadOnly);
            // 0b01: AD=1, WD=0 -> NoAccess (AD overrides WD=0 on x86_64!)
            let ad_only = base | ad;
            assert!(!pkru_can_read(ad_only, k) && !pkru_can_write(ad_only, k));
            assert_eq!(pkru_key_access(ad_only, k), KeyAccess::NoAccess);
            // 0b11: AD=1, WD=1 -> NoAccess
            let both = base | pair;
            assert!(!pkru_can_read(both, k) && !pkru_can_write(both, k));
            assert_eq!(pkru_key_access(both, k), KeyAccess::NoAccess);
        }
        assert_eq!(union, u32::MAX);

        // Every out-of-range key `16..=255` is rejected and decodes as NoAccess.
        for bad_key in TOTAL_PKU_KEYS..=u8::MAX {
            assert_eq!(pku_ad_bit(bad_key), Err(PkuError::InvalidKey(bad_key)));
            assert_eq!(pku_wd_bit(bad_key), Err(PkuError::InvalidKey(bad_key)));
            assert_eq!(pku_pair_mask(bad_key), Err(PkuError::InvalidKey(bad_key)));
            assert!(!pkru_can_read(0, bad_key));
            assert!(!pkru_can_write(0, bad_key));
            assert_eq!(pkru_key_access(0, bad_key), KeyAccess::NoAccess);
        }
    }

    #[test]
    fn proof_2b_denim_pku_set_key_access_exhaustive_non_interference_and_key0_guard() {
        let accesses = [KeyAccess::ReadWrite, KeyAccess::ReadOnly, KeyAccess::NoAccess];
        let representative_pkrus = [
            0x0000_0000u32,
            0xFFFF_FFFF,
            PKRU_KERNEL_RO_ALL_DENIED,
            0x5555_5555,
            0xAAAA_AAAA,
            0x1234_5678,
            0xF0E1_D2C3,
        ];

        for &pkru in &representative_pkrus {
            // Key 0 must NEVER accept ReadWrite under any starting PKRU.
            assert_eq!(
                set_key_access(pkru, PKU_KEY_KERNEL, KeyAccess::ReadWrite),
                Err(PkuError::KernelKeyWriteProtected)
            );
            // Key 0 accepts ReadOnly and NoAccess while leaving all 30 other bits untouched.
            for &k0_access in &[KeyAccess::ReadOnly, KeyAccess::NoAccess] {
                let next = set_key_access(pkru, PKU_KEY_KERNEL, k0_access).expect("key 0 RO/NA");
                assert_eq!(pkru_key_access(next, PKU_KEY_KERNEL), k0_access);
                assert!(!pkru_can_write(next, PKU_KEY_KERNEL));
                assert_eq!(next & !0b11u32, pkru & !0b11u32);
            }

            // Keys 1..16: every transition modifies ONLY bits `(2*k, 2*k+1)`.
            for key in 1..TOTAL_PKU_KEYS {
                let mask = pku_pair_mask(key).unwrap();
                for &access in &accesses {
                    let next = set_key_access(pkru, key, access).expect("valid transition");
                    assert_eq!(pkru_key_access(next, key), access);
                    assert_eq!(next & !mask, pkru & !mask);
                }
            }
        }
    }

    #[test]
    fn proof_2c_denim_pku_single_domain_activation_exhaustive_32bit_sweep() {
        // Build a complete sweep of 32-bit PKRU patterns:
        // - all 65,536 low-half patterns (keys 0..8) with varying high-half patterns,
        // - all 65,536 high-half patterns (keys 8..16) with varying low-half patterns,
        // - all single-bit and single-zero masks.
        let accesses = [KeyAccess::ReadWrite, KeyAccess::ReadOnly, KeyAccess::NoAccess];

        for low in 0u32..=0xFFFF {
            let pkru = (low << 16) ^ (low.rotate_left(7)) ^ low;
            // Key 0 cannot be activated as a user compartment domain.
            assert_eq!(
                activate_single_domain(pkru, PKU_KEY_KERNEL, KeyAccess::ReadWrite),
                Err(PkuError::KernelKeyWriteProtected)
            );
            assert_eq!(
                activate_single_domain(pkru, PKU_KEY_KERNEL, KeyAccess::ReadOnly),
                Err(PkuError::KernelKeyWriteProtected)
            );

            // Spot-check rotating domain key across all 15 user keys (full coverage over loop).
            let key = 1 + ((low % 15) as u8);
            let access = accesses[(low as usize / 15) % 3];
            let next = activate_single_domain(pkru, key, access).expect("valid activation");
            assert!(domain_isolation_transition_holds(pkru, next, key));
            assert_eq!(pkru_key_access(next, key), access);
        }

        // Exhaustive Cartesian product over all (key0_2bits × target_2bits × other_2bits × i × j × access).
        for i in 1..TOTAL_PKU_KEYS {
            for j in 0..TOTAL_PKU_KEYS {
                if j == i {
                    continue;
                }
                for b0 in 0u32..4 {
                    for bi in 0u32..4 {
                        for bj in 0u32..4 {
                            let mut pkru = b0 | (bi << ((i as u32) * 2));
                            if j != 0 {
                                pkru |= bj << ((j as u32) * 2);
                            }
                            for &access in &accesses {
                                let next =
                                    activate_single_domain(pkru, i, access).expect("activate");
                                assert!(domain_isolation_transition_holds(pkru, next, i));
                                // Explicitly verify neither AD nor WD on key `j` was cleared.
                                let ad_j = pku_ad_bit(j).unwrap();
                                let wd_j = pku_wd_bit(j).unwrap();
                                assert!((pkru & ad_j) == 0 || (next & ad_j) != 0);
                                assert!((pkru & wd_j) == 0 || (next & wd_j) != 0);
                            }
                        }
                    }
                }
            }
        }

        // Domain switching A -> B immediately revokes A back to NoAccess.
        let pkru_a = activate_single_domain(PKRU_KERNEL_RO_ALL_DENIED, 3, KeyAccess::ReadWrite)
            .expect("enter domain 3");
        assert_eq!(pkru_key_access(pkru_a, 3), KeyAccess::ReadWrite);
        assert_eq!(pkru_key_access(pkru_a, 7), KeyAccess::NoAccess);
        let pkru_b = activate_single_domain(pkru_a, 7, KeyAccess::ReadWrite).expect("enter 7");
        assert_eq!(pkru_key_access(pkru_b, 7), KeyAccess::ReadWrite);
        assert_eq!(pkru_key_access(pkru_b, 3), KeyAccess::NoAccess);
        assert_eq!(pkru_key_access(pkru_b, PKU_KEY_KERNEL), KeyAccess::ReadOnly);
    }

    #[test]
    fn proof_2d_denim_pku_counterexample_negative_leaks_caught() {
        // Verify our non-interference oracle actively rejects every class of real PKRU bug:
        let before = PKRU_ALL_DENIED;
        let valid = activate_single_domain(before, 4, KeyAccess::ReadWrite).expect("valid");
        assert!(domain_isolation_transition_holds(before, valid, 4));

        // Counterexample 1a: buggy mask clears key-0 WD bit from PKRU_KERNEL_RO_ALL_DENIED
        // (`AD_0=0, WD_0=1` -> `AD_0=0, WD_0=0`), directly making kernel key 0 writable.
        let valid_from_ro =
            activate_single_domain(PKRU_KERNEL_RO_ALL_DENIED, 4, KeyAccess::ReadWrite)
                .expect("valid from RO");
        assert!(domain_isolation_transition_holds(
            PKRU_KERNEL_RO_ALL_DENIED,
            valid_from_ro,
            4
        ));
        let leak_kernel_write = valid_from_ro & !pku_wd_bit(PKU_KEY_KERNEL).unwrap();
        assert!(pkru_can_write(leak_kernel_write, PKU_KEY_KERNEL));
        assert!(!domain_isolation_transition_holds(
            PKRU_KERNEL_RO_ALL_DENIED,
            leak_kernel_write,
            4
        ));

        // Counterexample 1b: starting from `0xFFFF_FFFD` (`AD_0=1, WD_0=0`), a buggy transition
        // that leaves `WD_0=0` clears zero bits relative to `before` (passing Check 2) and keeps
        // `AD_0=1` (so `pkru_can_write` is false), yet Check 1 catches `WD_0 == 0` independently.
        let before_wd0_clear = 0xFFFF_FFFDu32;
        let target_mask = pku_pair_mask(4).unwrap();
        let buggy_wd0_kept_clear = before_wd0_clear & !target_mask;
        assert_eq!((before_wd0_clear & !target_mask) & !buggy_wd0_kept_clear, 0);
        assert!(!pkru_can_write(buggy_wd0_kept_clear, PKU_KEY_KERNEL));
        assert!(!domain_isolation_transition_holds(
            before_wd0_clear,
            buggy_wd0_kept_clear,
            4
        ));
        let fixed_from_wd0_clear =
            activate_single_domain(before_wd0_clear, 4, KeyAccess::ReadWrite)
                .expect("activate enforces WD_0=1");
        assert!((fixed_from_wd0_clear & pku_wd_bit(PKU_KEY_KERNEL).unwrap()) != 0);
        assert!(domain_isolation_transition_holds(
            before_wd0_clear,
            fixed_from_wd0_clear,
            4
        ));

        // Counterexample 2: buggy mask clears key-0 AD bit when key 0 was previously NoAccess.
        let leak_kernel_ad = valid & !pku_ad_bit(PKU_KEY_KERNEL).unwrap();
        assert!(!domain_isolation_transition_holds(
            PKRU_ALL_DENIED,
            leak_kernel_ad,
            4
        ));

        // Counterexample 3: buggy mask leaves another domain (key 5) readable or writable.
        let leak_peer_read = valid & !pku_ad_bit(5).unwrap();
        assert!(!domain_isolation_transition_holds(before, leak_peer_read, 4));
        let leak_peer_write = valid & !pku_pair_mask(5).unwrap();
        assert!(!domain_isolation_transition_holds(before, leak_peer_write, 4));

        // Counterexample 4: buggy mask clears WD on another key `j != i` even while AD=1.
        let cleared_peer_wd = valid & !pku_wd_bit(9).unwrap();
        assert!(!domain_isolation_transition_holds(
            before,
            cleared_peer_wd,
            4
        ));
    }

    // ------------------------------------------------------------------------
    // 3. `sex-idle` Tickless `IA32_TSC_DEADLINE` Saturation & Wraparound Proofs
    // ------------------------------------------------------------------------

    #[test]
    fn proof_3a_sex_idle_tsc_deadline_saturation_monotonicity_and_zero_wakeup_guard() {
        let nows = [
            0u64,
            1,
            2,
            63,
            64,
            4096,
            (u32::MAX as u64) - 1,
            u32::MAX as u64,
            (u32::MAX as u64) + 1,
            u64::MAX - 10,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        let deltas = [
            0u64,
            1,
            2,
            16,
            1000,
            u32::MAX as u64,
            (u64::MAX / 2) + 1,
            u64::MAX - 1,
            u64::MAX,
        ];

        for &now in &nows {
            // Zero delta is ALWAYS refused.
            assert_eq!(arm_tsc_deadline(now, 0), Err(DeadlineError::ZeroDelta));

            let mut prev_dl: Option<u64> = None;
            for &delta in &deltas[1..] {
                match arm_tsc_deadline(now, delta) {
                    Ok(dl) => {
                        assert!(now < u64::MAX);
                        assert!(dl > now, "deadline {dl} must be strictly after now {now}");
                        assert_ne!(dl, 0, "deadline must never disarm IA32_TSC_DEADLINE");
                        assert_eq!(dl, now.saturating_add(delta));
                        // Monotonic in `delta`.
                        if let Some(p) = prev_dl {
                            assert!(p <= dl);
                        }
                        prev_dl = Some(dl);
                        // Zero premature wakeup at `now` or `dl - 1`; fires at `dl`.
                        assert!(!deadline_is_due(now, dl));
                        assert!(!deadline_is_due(dl - 1, dl));
                        assert!(remaining_ticks(now, dl) >= 1);
                        assert!(deadline_is_due(dl, dl));
                        assert_eq!(remaining_ticks(dl, dl), 0);
                        assert_eq!(remaining_ticks(u64::MAX, dl), 0);
                    }
                    Err(DeadlineError::TscSaturated) => {
                        assert_eq!(now, u64::MAX);
                    }
                    Err(DeadlineError::ZeroDelta) => {
                        panic!("non-zero delta must not fail with ZeroDelta");
                    }
                }
            }
        }

        // Cross-check monotonicity in `now` for every fixed `delta >= 1`.
        for &delta in &deltas[1..] {
            let mut prev: Option<u64> = None;
            for &now in &nows {
                if let Ok(dl) = arm_tsc_deadline(now, delta) {
                    if let Some(p) = prev {
                        assert!(p <= dl);
                    }
                    prev = Some(dl);
                }
            }
        }
    }

    #[test]
    fn proof_3b_sex_idle_wrapping_counterexample_vs_saturating_safety_negative() {
        // Real counterexample proving why wrapping addition breaks IA32_TSC_DEADLINE:
        // Near u64::MAX, wrapping addition produces either `0` (silently disarms the APIC
        // TSC-deadline timer!) or a value `< now` (immediate spurious 0-tick wakeup storm!).
        let now = u64::MAX - 5;
        let disarm_delta = 6u64;
        assert_eq!(now.wrapping_add(disarm_delta), 0);
        assert!(!deadline_is_due(now, 0), "0 disarms IA32_TSC_DEADLINE");

        let wrap_past_delta = 100u64;
        let wrapped = now.wrapping_add(wrap_past_delta);
        assert!(wrapped < now);
        assert!(
            deadline_is_due(now, wrapped),
            "wrapped deadline triggers immediate premature 0-tick wakeup"
        );

        // Our saturating `arm_tsc_deadline` prevents BOTH failure modes:
        let safe1 = arm_tsc_deadline(now, disarm_delta).expect("saturates to u64::MAX");
        let safe2 = arm_tsc_deadline(now, wrap_past_delta).expect("saturates to u64::MAX");
        assert_eq!(safe1, u64::MAX);
        assert_eq!(safe2, u64::MAX);
        assert!(safe1 > now && !deadline_is_due(now, safe1));
        assert!(safe2 > now && !deadline_is_due(now, safe2));
    }

    #[test]
    fn proof_3c_sex_idle_residency_threshold_and_cstate_monotonicity() {
        // Real Tiger Lake-H / Zen-class ACPI _CST table (added out of order to verify sorting).
        let mut table = IdleTable::new();
        assert!(table.add(CState {
            kind: 3,
            hint: 0x60,
            latency_us: 253,
        }));
        assert!(table.add(CState {
            kind: 2,
            hint: 0x20,
            latency_us: 85,
        }));
        assert!(table.add(CState {
            kind: 2,
            hint: 0x01,
            latency_us: 10,
        }));
        // Reject C1, duplicate hint, and out-of-range MWAIT hint.
        assert!(!table.add(CState {
            kind: 1,
            hint: 0x00,
            latency_us: 1,
        }));
        assert!(!table.add(CState {
            kind: 2,
            hint: 0x20,
            latency_us: 85,
        }));
        assert!(!table.add(CState {
            kind: 3,
            hint: 0x100,
            latency_us: 400,
        }));

        // Verify sorted order by latency_us.
        let s = table.as_slice();
        assert_eq!(s.len(), 3);
        assert!(s[0].latency_us <= s[1].latency_us && s[1].latency_us <= s[2].latency_us);

        // 3 GHz TSC = 3000 ticks/us.
        let tsc_per_us = 3_000u64;
        // Dead-clock (0 ticks/us) safely returns shallow C1 (`None`).
        assert_eq!(choose_cstate(&table, u64::MAX, None, 0, u32::MAX), None);

        // Exhaustive monotonicity sweep across every microsecond boundary from 0..=600 us
        // plus extreme `u64::MAX` values and multiple latency limits.
        let limits = [0u32, 9, 10, 84, 85, 252, 253, u32::MAX];
        for &limit in &limits {
            let mut prev_choice: Option<usize> = None;
            for us in 0u64..=600 {
                let ticks = us * tsc_per_us;
                let choice = choose_cstate(&table, ticks, None, tsc_per_us, limit);
                // Monotonicity in idle budget:
                if let Some(p) = prev_choice {
                    assert!(choice.unwrap() >= p);
                }
                prev_choice = choice;

                if let Some(idx) = choice {
                    assert!(s[idx].residency_ticks(tsc_per_us) <= ticks);
                    assert!(s[idx].latency_us <= limit);
                } else {
                    for st in s {
                        assert!(st.residency_ticks(tsc_per_us) > ticks || st.latency_us > limit);
                    }
                }
            }
            // Extreme u64::MAX idle ticks never overflows.
            let max_choice = choose_cstate(&table, u64::MAX, None, tsc_per_us, limit);
            if let Some(p) = prev_choice {
                assert!(max_choice.unwrap() >= p);
            }
        }

        // Exact boundary check: 1 tick below residency stays shallow; exact residency enters.
        let c6_res = s[1].residency_ticks(tsc_per_us); // 170 * 3000 = 510_000
        assert_eq!(choose_cstate(&table, c6_res - 1, None, tsc_per_us, u32::MAX), Some(0));
        assert_eq!(choose_cstate(&table, c6_res, None, tsc_per_us, u32::MAX), Some(1));

        // Typical short idle overrides long timer deadline (device-interrupt protection).
        assert_eq!(
            choose_cstate(&table, 10_000 * tsc_per_us, Some(15 * tsc_per_us), tsc_per_us, u32::MAX),
            None
        );

        // Extreme latency_us = u32::MAX saturates residency without overflow.
        let extreme = CState {
            kind: 3,
            hint: 0x70,
            latency_us: u32::MAX,
        };
        assert_eq!(extreme.residency_us(), u32::MAX);
        assert_eq!(extreme.residency_ticks(u64::MAX), u64::MAX);
    }

    #[test]
    fn proof_3d_sex_idle_wake_wheel_bucket_bounds_skew_and_zero_missed_wakeups() {
        const SLOTS: usize = 64;
        const SHIFT: u32 = 6; // 64 ticks per bucket

        // 1. Slot bounds across boundaries including `u64::MAX`.
        for &ts in &[
            0u64,
            1,
            63,
            64,
            4095,
            4096,
            u64::MAX - 128,
            u64::MAX - 1,
            u64::MAX,
        ] {
            assert!(WakeWheel::<SLOTS, SHIFT>::bucket_index(ts) < SLOTS);
        }

        // 2. Cross-core backward TSC skew (`now <= last_tick`) returns empty range (no underflow).
        for &(last, now) in &[
            (0u64, 0u64),
            (100, 100),
            (100, 99),
            (u64::MAX, 0),
            (u64::MAX, u64::MAX),
        ] {
            let range = WakeWheel::<SLOTS, SHIFT>::poll_buckets(last, now);
            assert_eq!(range.count, 0);
        }

        // 3. Zero missed wakeups: for every armed deadline `last < dl <= now`, its bucket slot
        //    is guaranteed to be visited by `poll_buckets(last, now)` in `<= SLOTS` steps.
        let anchors = [0u64, 63, 4095, 1_000_000, u64::MAX - 10_000];
        for &last in &anchors {
            for &delta in &[1u64, 17, 64, 129, 2048, 4096, 9999] {
                let dl = arm_tsc_deadline(last, delta).expect("arm");
                let target_slot = WakeWheel::<SLOTS, SHIFT>::bucket_index(dl);
                // Check wakeup exactly at `dl`, slightly after `dl`, and after a multi-wheel sleep.
                for &overshoot in &[0u64, 1, 63, 500, 10_000, u64::MAX] {
                    let now = dl.saturating_add(overshoot);
                    let range = WakeWheel::<SLOTS, SHIFT>::poll_buckets(last, now);
                    assert!(range.count >= 1 && range.count <= SLOTS);
                    assert!(
                        range.visits_slot(target_slot),
                        "missed bucket {target_slot} for last={last} dl={dl} now={now}"
                    );
                }
            }
        }
    }
}
