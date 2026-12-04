// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Live Time-Travel Server Snapshots.
//!
//! Maintains a bounded copy-on-write ring buffer ([`TimeTravelRing`]) of up to
//! [`MAX_SNAPSHOTS`] (`32`) immutable server state checkpoints per SexOS system
//! server, capped by a strict total byte budget (`max_total_bytes`) with
//! deterministic oldest-checkpoint eviction.
//!
//! Every checkpoint is sealed with a pure-Rust FIPS 180-4 SHA-256 digest over
//! its serialized state payload and bound to the server's capability digest.
//! Rewinding via [`TimeTravelRing::rewind_to`] verifies:
//!
//! 1. **Cryptographic integrity:** Recomputes SHA-256 over `state_bytes` and
//!    refuses any tampered or corrupted checkpoint
//!    ([`TimeTravelError::IntegrityMismatch`]).
//! 2. **Zero capability inflation:** Refuses rewinds whose snapshot capability
//!    digest diverges from the live server's expected capability digest
//!    ([`TimeTravelError::CapabilityDigestMismatch`]), or whose capability mask
//!    contains rights outside the live capability set
//!    ([`TimeTravelError::CapabilityInflation`]).
//! 3. **Sub-2 ms instant rewind SLA:** Enforces `< 2_000 us`
//!    ([`INSTANT_REWIND_BUDGET_US`]) rewind latency and records deterministic
//!    integer-only SLA telemetry ([`RewindTelemetry`]).
//!
//! Rewinding to an earlier checkpoint increments `rewind_epoch`, emits a
//! [`RewindReceipt`], and archives superseded future checkpoints onto a bounded
//! `redo_stack` for forward-stepping ([`TimeTravelRing::step_forward`]) until
//! the next [`TimeTravelRing::capture_snapshot`] creates a new timeline branch
//! and prunes the obsolete redo branch.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Maximum number of active checkpoints retained per server ring buffer.
pub const MAX_SNAPSHOTS: usize = 32;

/// Default total byte budget across active snapshots per server (`16 MiB`).
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;

/// Strict upper bound for instant rewind SLA telemetry (`< 2_000 us` = `< 2 ms`).
pub const INSTANT_REWIND_BUDGET_US: u64 = 2_000;

/// Maximum number of historical [`RewindReceipt`] records retained for audit.
pub const MAX_RECEIPT_HISTORY: usize = 64;

/// Length in bytes of a FIPS 180-4 SHA-256 digest.
pub const SHA256_LEN: usize = 32;

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external dependencies, #![no_std])
// ---------------------------------------------------------------------------

/// FIPS 180-4 initial hash values `H0..H7`.
const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// FIPS 180-4 round constants `K0..K63`.
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    /// Creates a new SHA-256 hasher initialized with FIPS 180-4 IVs.
    pub const fn new() -> Self {
        Self {
            state: SHA256_IV,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Feeds bytes into the running SHA-256 state.
    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut offset = 0usize;

        if self.buffer_len > 0 {
            let take = core::cmp::min(64 - self.buffer_len, data.len());
            self.buffer[self.buffer_len..self.buffer_len + take]
                .copy_from_slice(&data[..take]);
            self.buffer_len += take;
            offset += take;
            if self.buffer_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }

        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            Self::compress(&mut self.state, &block);
            offset += 64;
        }

        if offset < data.len() {
            let rem = data.len() - offset;
            self.buffer[..rem].copy_from_slice(&data[offset..]);
            self.buffer_len = rem;
        }
    }

    /// Finalizes the hash and returns the 32-byte FIPS 180-4 digest.
    pub fn finalize(mut self) -> [u8; SHA256_LEN] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            for b in &mut self.buffer[self.buffer_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buffer = [0u8; 64];
            self.buffer_len = 0;
        } else {
            for b in &mut self.buffer[self.buffer_len..56] {
                *b = 0;
            }
        }

        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; SHA256_LEN];
        for (idx, word) in self.state.iter().enumerate() {
            out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let base = i * 4;
            w[i] = u32::from_be_bytes([
                block[base],
                block[base + 1],
                block[base + 2],
                block[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7)
                ^ w[i - 15].rotate_right(18)
                ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17)
                ^ w[i - 2].rotate_right(19)
                ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; SHA256_LEN] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Derives a deterministic capability digest from a 64-bit capability rights mask
/// and an optional domain salt (for servers that represent capability sets as
/// bitmasks).
pub fn capability_digest_from_mask(cap_mask: u64, domain_tag: &[u8]) -> [u8; SHA256_LEN] {
    let mut hasher = Sha256::new();
    hasher.update(b"sexos-cap-mask-v1:");
    hasher.update(domain_tag);
    hasher.update(&cap_mask.to_le_bytes());
    hasher.finalize()
}

// ---------------------------------------------------------------------------
// Data Model
// ---------------------------------------------------------------------------

/// Immutable copy-on-write checkpoint entry stored inside [`TimeTravelRing`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotEntry {
    /// Monotonically increasing snapshot identifier within the ring.
    pub snapshot_id: u64,
    /// Server hotswap generation at the time this snapshot was captured.
    pub generation: u64,
    /// Monotonic microsecond timestamp when the snapshot was captured.
    pub timestamp_us: u64,
    /// Serialized server state payload (immutable once sealed).
    pub state_bytes: Vec<u8>,
    /// Digest binding this checkpoint to the server's capability set.
    pub capability_digest: [u8; SHA256_LEN],
    /// FIPS 180-4 SHA-256 digest of `state_bytes` computed at capture time.
    pub payload_sha256: [u8; SHA256_LEN],
    /// Operator- or coordinator-supplied checkpoint label.
    pub label: String,
}

impl SnapshotEntry {
    /// Verifies that `self.state_bytes` still matches `self.payload_sha256`.
    pub fn verify_integrity(&self) -> Result<(), TimeTravelError> {
        let actual = sha256(&self.state_bytes);
        if actual != self.payload_sha256 {
            return Err(TimeTravelError::IntegrityMismatch {
                snapshot_id: self.snapshot_id,
                expected: self.payload_sha256,
                actual,
            });
        }
        Ok(())
    }

    /// Size of the serialized state payload in bytes.
    pub fn payload_len(&self) -> usize {
        self.state_bytes.len()
    }
}

/// Direction of a timeline transition recorded in a [`RewindReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineDirection {
    /// Rewound backward (or re-hydrated current head) to an active checkpoint.
    Rewind,
    /// Stepped forward into an archived checkpoint from the redo stack.
    Forward,
}

/// Audit receipt emitted on every successful rewind or forward-step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewindReceipt {
    /// Monotonically increasing rewind epoch after this transition.
    pub rewind_epoch: u64,
    /// Direction of the timeline transition.
    pub direction: TimelineDirection,
    /// Snapshot ID restored as the new timeline head.
    pub target_snapshot_id: u64,
    /// Previous head snapshot ID before the transition (if any).
    pub previous_snapshot_id: Option<u64>,
    /// Server generation of the restored checkpoint.
    pub restored_generation: u64,
    /// Verified SHA-256 digest of the restored state payload.
    pub verified_payload_sha256: [u8; SHA256_LEN],
    /// Verified capability digest bound to the restored checkpoint.
    pub verified_capability_digest: [u8; SHA256_LEN],
    /// Number of future checkpoints moved onto `redo_stack` by this rewind.
    pub superseded_count: usize,
    /// Observed rewind latency in microseconds.
    pub elapsed_us: u64,
    /// Configured instant-rewind SLA budget in microseconds (`2_000 us`).
    pub sla_budget_us: u64,
    /// True when `elapsed_us < sla_budget_us`.
    pub sla_met: bool,
    /// Copy-on-write cloned state bytes ready for server hydration.
    pub restored_state_bytes: Vec<u8>,
}

/// Integer-only SLA telemetry counters for rewind/redo operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewindTelemetry {
    /// Total successful rewind / forward-step operations.
    pub total_rewinds: u64,
    /// Count of operations completed strictly under [`INSTANT_REWIND_BUDGET_US`].
    pub sla_met_count: u64,
    /// Count of rejected operations that exceeded or met [`INSTANT_REWIND_BUDGET_US`].
    pub sla_breach_count: u64,
    /// Maximum observed rewind latency in microseconds (including breaches).
    pub max_rewind_us: u64,
    /// Most recent observed rewind latency in microseconds.
    pub last_rewind_us: u64,
    /// Cumulative latency in microseconds across successful rewinds.
    pub cumulative_rewind_us: u64,
}

impl RewindTelemetry {
    /// Integer average latency in microseconds across successful rewinds.
    pub const fn avg_rewind_us(&self) -> u64 {
        if self.total_rewinds == 0 {
            0
        } else {
            self.cumulative_rewind_us / self.total_rewinds
        }
    }
}

/// Byte-level diff summary between two [`SnapshotEntry`] checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotDelta {
    /// Source checkpoint ID.
    pub from_snapshot_id: u64,
    /// Destination checkpoint ID.
    pub to_snapshot_id: u64,
    /// Source server generation.
    pub from_generation: u64,
    /// Destination server generation.
    pub to_generation: u64,
    /// Source payload length in bytes.
    pub from_bytes: usize,
    /// Destination payload length in bytes.
    pub to_bytes: usize,
    /// Signed size difference (`to_bytes - from_bytes`).
    pub byte_size_delta: i64,
    /// Total differing bytes: mismatched positions in the overlapping prefix
    /// plus any added or removed tail bytes.
    pub changed_bytes: usize,
    /// Number of identical byte positions within the overlapping prefix.
    pub unchanged_bytes: usize,
    /// True when both payload bytes and SHA-256 digests are identical.
    pub identical_payload: bool,
    /// True when the capability digest differs between the two checkpoints.
    pub capability_digest_changed: bool,
    /// Signed timestamp difference in microseconds (`to_timestamp_us - from_timestamp_us`).
    pub timestamp_delta_us: i64,
}

/// Computes a deterministic byte-level diff summary between two checkpoints.
pub fn snapshot_delta_bytes(from: &SnapshotEntry, to: &SnapshotEntry) -> SnapshotDelta {
    let min_len = core::cmp::min(from.state_bytes.len(), to.state_bytes.len());
    let max_len = core::cmp::max(from.state_bytes.len(), to.state_bytes.len());

    let mut unchanged = 0usize;
    let mut prefix_changed = 0usize;
    for i in 0..min_len {
        if from.state_bytes[i] == to.state_bytes[i] {
            unchanged += 1;
        } else {
            prefix_changed += 1;
        }
    }
    let tail_diff = max_len - min_len;
    let changed_bytes = prefix_changed + tail_diff;

    let from_i64 = i64::try_from(from.state_bytes.len()).unwrap_or(i64::MAX);
    let to_i64 = i64::try_from(to.state_bytes.len()).unwrap_or(i64::MAX);
    let byte_size_delta = to_i64.saturating_sub(from_i64);

    let ts_delta = if to.timestamp_us >= from.timestamp_us {
        i64::try_from(to.timestamp_us - from.timestamp_us).unwrap_or(i64::MAX)
    } else {
        let mag = i64::try_from(from.timestamp_us - to.timestamp_us).unwrap_or(i64::MAX);
        mag.saturating_neg()
    };

    SnapshotDelta {
        from_snapshot_id: from.snapshot_id,
        to_snapshot_id: to.snapshot_id,
        from_generation: from.generation,
        to_generation: to.generation,
        from_bytes: from.state_bytes.len(),
        to_bytes: to.state_bytes.len(),
        byte_size_delta,
        changed_bytes,
        unchanged_bytes: unchanged,
        identical_payload: from.payload_sha256 == to.payload_sha256
            && from.state_bytes == to.state_bytes,
        capability_digest_changed: from.capability_digest != to.capability_digest,
        timestamp_delta_us: ts_delta,
    }
}

/// Errors returned by [`TimeTravelRing`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeTravelError {
    /// Ring configuration violated bounds (`max_snapshots` in `1..=MAX_SNAPSHOTS`,
    /// `max_total_bytes >= 1`).
    InvalidConfig {
        max_snapshots: usize,
        max_total_bytes: usize,
    },
    /// A single snapshot payload exceeds the ring's total byte budget.
    SnapshotExceedsBudget {
        snapshot_bytes: usize,
        max_total_bytes: usize,
    },
    /// Requested snapshot ID does not exist in the active ring (or was evicted).
    SnapshotNotFound {
        snapshot_id: u64,
    },
    /// SHA-256 verification detected payload tampering or corruption.
    IntegrityMismatch {
        snapshot_id: u64,
        expected: [u8; SHA256_LEN],
        actual: [u8; SHA256_LEN],
    },
    /// Snapshot capability digest does not match the live server's expected digest.
    CapabilityDigestMismatch {
        snapshot_id: u64,
        snapshot_digest: [u8; SHA256_LEN],
        expected_digest: [u8; SHA256_LEN],
    },
    /// Snapshot capability rights mask exceeds the live server's granted rights
    /// (capability inflation refused).
    CapabilityInflation {
        snapshot_id: u64,
        snapshot_caps_mask: u64,
        current_caps_mask: u64,
        inflated_bits: u64,
    },
    /// Observed rewind latency violated the `< 2_000 us` instant-rewind SLA.
    RewindSlaExceeded {
        snapshot_id: u64,
        elapsed_us: u64,
        budget_us: u64,
    },
    /// Forward-step requested when no archived future checkpoints exist.
    RedoStackEmpty,
}

impl fmt::Display for TimeTravelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig {
                max_snapshots,
                max_total_bytes,
            } => write!(
                f,
                "invalid time-travel ring config: max_snapshots={} (allowed 1..={}), max_total_bytes={}",
                max_snapshots, MAX_SNAPSHOTS, max_total_bytes
            ),
            Self::SnapshotExceedsBudget {
                snapshot_bytes,
                max_total_bytes,
            } => write!(
                f,
                "snapshot payload ({} bytes) exceeds ring byte budget ({} bytes)",
                snapshot_bytes, max_total_bytes
            ),
            Self::SnapshotNotFound { snapshot_id } => {
                write!(f, "snapshot_id {} not found in time-travel ring", snapshot_id)
            }
            Self::IntegrityMismatch { snapshot_id, .. } => write!(
                f,
                "SHA-256 integrity mismatch on snapshot_id {} (tampering refused)",
                snapshot_id
            ),
            Self::CapabilityDigestMismatch { snapshot_id, .. } => write!(
                f,
                "capability digest mismatch on snapshot_id {} (capability inflation refused)",
                snapshot_id
            ),
            Self::CapabilityInflation {
                snapshot_id,
                inflated_bits,
                ..
            } => write!(
                f,
                "capability inflation refused on snapshot_id {}: extra rights mask {:#x}",
                snapshot_id, inflated_bits
            ),
            Self::RewindSlaExceeded {
                snapshot_id,
                elapsed_us,
                budget_us,
            } => write!(
                f,
                "rewind to snapshot_id {} exceeded instant-rewind SLA: {} us >= {} us",
                snapshot_id, elapsed_us, budget_us
            ),
            Self::RedoStackEmpty => f.write_str("redo stack is empty; no future checkpoint to step forward into"),
        }
    }
}

// ---------------------------------------------------------------------------
// TimeTravelRing
// ---------------------------------------------------------------------------

/// Bounded copy-on-write snapshot ring buffer for a single SexOS system server.
///
/// Checkpoints are ordered oldest-to-newest in `entries` (capped at
/// `max_snapshots <= MAX_SNAPSHOTS` and `max_total_bytes`). Rewinding to an
/// earlier checkpoint moves superseded future checkpoints onto `redo_stack`
/// (LIFO, top is the immediate next chronological checkpoint) until the next
/// `capture_snapshot` creates a new timeline branch and prunes `redo_stack`.
#[derive(Clone, Debug)]
pub struct TimeTravelRing {
    server_name: String,
    max_snapshots: usize,
    max_total_bytes: usize,
    entries: Vec<SnapshotEntry>,
    redo_stack: Vec<SnapshotEntry>,
    active_bytes: usize,
    redo_bytes: usize,
    next_snapshot_id: u64,
    rewind_epoch: u64,
    evicted_by_count: u64,
    evicted_by_budget: u64,
    branch_pruned_count: u64,
    telemetry: RewindTelemetry,
    receipt_history: Vec<RewindReceipt>,
}

impl TimeTravelRing {
    /// Creates a new ring buffer with capacity [`MAX_SNAPSHOTS`] (`32`) and
    /// byte budget `max_total_bytes`.
    pub fn new(
        server_name: impl Into<String>,
        max_total_bytes: usize,
    ) -> Result<Self, TimeTravelError> {
        Self::with_capacity(server_name, MAX_SNAPSHOTS, max_total_bytes)
    }

    /// Creates a new ring buffer with explicit checkpoint count cap
    /// (`1..=MAX_SNAPSHOTS`) and byte budget (`>= 1`).
    pub fn with_capacity(
        server_name: impl Into<String>,
        max_snapshots: usize,
        max_total_bytes: usize,
    ) -> Result<Self, TimeTravelError> {
        if max_snapshots == 0 || max_snapshots > MAX_SNAPSHOTS || max_total_bytes == 0 {
            return Err(TimeTravelError::InvalidConfig {
                max_snapshots,
                max_total_bytes,
            });
        }
        Ok(Self {
            server_name: server_name.into(),
            max_snapshots,
            max_total_bytes,
            entries: Vec::new(),
            redo_stack: Vec::new(),
            active_bytes: 0,
            redo_bytes: 0,
            next_snapshot_id: 1,
            rewind_epoch: 0,
            evicted_by_count: 0,
            evicted_by_budget: 0,
            branch_pruned_count: 0,
            telemetry: RewindTelemetry::default(),
            receipt_history: Vec::new(),
        })
    }

    /// Name of the SexOS system server owned by this ring.
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Maximum active checkpoint count configured for this ring.
    pub const fn max_snapshots(&self) -> usize {
        self.max_snapshots
    }

    /// Maximum total active payload byte budget configured for this ring.
    pub const fn max_total_bytes(&self) -> usize {
        self.max_total_bytes
    }

    /// Number of active checkpoints currently stored in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no active checkpoints are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of archived future checkpoints available on the redo stack.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Total serialized payload bytes across active checkpoints.
    pub const fn active_bytes(&self) -> usize {
        self.active_bytes
    }

    /// Total serialized payload bytes archived in the redo stack.
    pub const fn redo_bytes(&self) -> usize {
        self.redo_bytes
    }

    /// Current timeline rewind epoch (incremented on every rewind or forward-step).
    pub const fn rewind_epoch(&self) -> u64 {
        self.rewind_epoch
    }

    /// Total checkpoints evicted because `max_snapshots` was reached.
    pub const fn evicted_by_count(&self) -> u64 {
        self.evicted_by_count
    }

    /// Total checkpoints evicted because `max_total_bytes` would be exceeded.
    pub const fn evicted_by_budget(&self) -> u64 {
        self.evicted_by_budget
    }

    /// Total checkpoints evicted for any reason (count + byte budget).
    pub const fn total_evicted(&self) -> u64 {
        self.evicted_by_count.saturating_add(self.evicted_by_budget)
    }

    /// Total redo-stack checkpoints pruned when a new timeline branch was captured.
    pub const fn branch_pruned_count(&self) -> u64 {
        self.branch_pruned_count
    }

    /// Current integer-only rewind SLA telemetry.
    pub const fn telemetry(&self) -> RewindTelemetry {
        self.telemetry
    }

    /// Read-only view of active checkpoints ordered oldest-to-newest.
    pub fn entries(&self) -> &[SnapshotEntry] {
        &self.entries
    }

    /// Read-only view of the redo stack (top is the immediate next checkpoint).
    pub fn redo_stack(&self) -> &[SnapshotEntry] {
        &self.redo_stack
    }

    /// Read-only view of bounded audit receipt history.
    pub fn receipt_history(&self) -> &[RewindReceipt] {
        &self.receipt_history
    }

    /// Returns the current head (newest active) checkpoint, if any.
    pub fn latest(&self) -> Option<&SnapshotEntry> {
        self.entries.last()
    }

    /// Looks up an active checkpoint by `snapshot_id`.
    pub fn get(&self, snapshot_id: u64) -> Option<&SnapshotEntry> {
        self.entries.iter().find(|e| e.snapshot_id == snapshot_id)
    }

    /// Looks up a checkpoint across both active entries and the redo stack.
    pub fn get_any(&self, snapshot_id: u64) -> Option<&SnapshotEntry> {
        self.get(snapshot_id)
            .or_else(|| self.redo_stack.iter().find(|e| e.snapshot_id == snapshot_id))
    }

    /// Captures and seals a new immutable server state checkpoint.
    ///
    /// - Refuses payloads whose size alone exceeds `max_total_bytes` without
    ///   evicting existing checkpoints or pruning the redo stack.
    /// - Computes FIPS 180-4 SHA-256 over `state_bytes`.
    /// - Prunes any existing `redo_stack` entries (timeline branching: capturing
    ///   after a rewind invalidates the old future branch).
    /// - Evicts the oldest active checkpoints as needed to stay within both
    ///   `max_snapshots` and `max_total_bytes`.
    pub fn capture_snapshot(
        &mut self,
        generation: u64,
        timestamp_us: u64,
        state_bytes: Vec<u8>,
        capability_digest: [u8; SHA256_LEN],
        label: impl Into<String>,
    ) -> Result<&SnapshotEntry, TimeTravelError> {
        let payload_len = state_bytes.len();
        if payload_len > self.max_total_bytes {
            return Err(TimeTravelError::SnapshotExceedsBudget {
                snapshot_bytes: payload_len,
                max_total_bytes: self.max_total_bytes,
            });
        }

        let payload_sha256 = sha256(&state_bytes);

        // Capturing a new checkpoint after a rewind starts a new timeline branch,
        // cleanly invalidating any archived redo checkpoints.
        if !self.redo_stack.is_empty() {
            let pruned = self.redo_stack.len() as u64;
            self.redo_stack.clear();
            self.redo_bytes = 0;
            self.branch_pruned_count = self.branch_pruned_count.saturating_add(pruned);
        }

        // Enforce checkpoint count cap (oldest eviction).
        while self.entries.len() >= self.max_snapshots {
            let removed = self.entries.remove(0);
            self.active_bytes = self.active_bytes.saturating_sub(removed.state_bytes.len());
            self.evicted_by_count = self.evicted_by_count.saturating_add(1);
        }

        // Enforce total byte-budget cap (oldest eviction).
        while self.active_bytes.saturating_add(payload_len) > self.max_total_bytes
            && !self.entries.is_empty()
        {
            let removed = self.entries.remove(0);
            self.active_bytes = self.active_bytes.saturating_sub(removed.state_bytes.len());
            self.evicted_by_budget = self.evicted_by_budget.saturating_add(1);
        }

        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);

        let entry = SnapshotEntry {
            snapshot_id,
            generation,
            timestamp_us,
            state_bytes,
            capability_digest,
            payload_sha256,
            label: label.into(),
        };

        self.active_bytes = self.active_bytes.saturating_add(payload_len);
        self.entries.push(entry);

        // Safe: we just pushed `entry`.
        Ok(&self.entries[self.entries.len() - 1])
    }

    /// Rewinds the server timeline to `snapshot_id` with exact capability-digest
    /// verification, SHA-256 integrity check, and `< 2_000 us` SLA enforcement.
    ///
    /// Superseded future checkpoints are archived onto `redo_stack` for optional
    /// forward-stepping until the next `capture_snapshot`.
    pub fn rewind_to(
        &mut self,
        snapshot_id: u64,
        current_cap_digest: [u8; SHA256_LEN],
        elapsed_us: u64,
    ) -> Result<RewindReceipt, TimeTravelError> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.snapshot_id == snapshot_id)
            .ok_or(TimeTravelError::SnapshotNotFound { snapshot_id })?;

        // 1. Verify FIPS 180-4 SHA-256 payload integrity before any mutation.
        self.entries[idx].verify_integrity()?;

        // 2. Refuse capability digest mismatch (prevents capability inflation).
        let snap_cap = self.entries[idx].capability_digest;
        if snap_cap != current_cap_digest {
            return Err(TimeTravelError::CapabilityDigestMismatch {
                snapshot_id,
                snapshot_digest: snap_cap,
                expected_digest: current_cap_digest,
            });
        }

        // 3. Enforce `< 2_000 us` instant-rewind SLA and update telemetry.
        self.check_and_record_sla(snapshot_id, elapsed_us)?;

        Ok(self.commit_rewind_at_index(idx, elapsed_us))
    }

    /// Rewinds the server timeline to `snapshot_id` using capability-mask subset
    /// verification in addition to SHA-256 and `< 2_000 us` SLA enforcement.
    ///
    /// Permits rewinding when the checkpoint's capability digest matches the
    /// derived digest of `snapshot_caps_mask` AND `snapshot_caps_mask` is a
    /// strict subset of (or equal to) `current_caps_mask`. Refuses any bit in
    /// `snapshot_caps_mask` not granted in `current_caps_mask`
    /// ([`TimeTravelError::CapabilityInflation`]).
    pub fn rewind_to_with_cap_mask(
        &mut self,
        snapshot_id: u64,
        snapshot_caps_mask: u64,
        current_caps_mask: u64,
        domain_tag: &[u8],
        elapsed_us: u64,
    ) -> Result<RewindReceipt, TimeTravelError> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.snapshot_id == snapshot_id)
            .ok_or(TimeTravelError::SnapshotNotFound { snapshot_id })?;

        // 1. Verify SHA-256 payload integrity.
        self.entries[idx].verify_integrity()?;

        // 2. Verify claimed snapshot_caps_mask binds to snapshot.capability_digest.
        let expected_snap_digest = capability_digest_from_mask(snapshot_caps_mask, domain_tag);
        let actual_snap_digest = self.entries[idx].capability_digest;
        if actual_snap_digest != expected_snap_digest {
            return Err(TimeTravelError::CapabilityDigestMismatch {
                snapshot_id,
                snapshot_digest: actual_snap_digest,
                expected_digest: expected_snap_digest,
            });
        }

        // 3. Refuse capability inflation: every bit in snapshot must be present in current.
        let inflated_bits = snapshot_caps_mask & !current_caps_mask;
        if inflated_bits != 0 {
            return Err(TimeTravelError::CapabilityInflation {
                snapshot_id,
                snapshot_caps_mask,
                current_caps_mask,
                inflated_bits,
            });
        }

        // 4. Enforce `< 2_000 us` instant-rewind SLA.
        self.check_and_record_sla(snapshot_id, elapsed_us)?;

        Ok(self.commit_rewind_at_index(idx, elapsed_us))
    }

    /// Steps forward one checkpoint from `redo_stack` back onto the active
    /// timeline, applying the same SHA-256, capability-digest, and `< 2_000 us`
    /// SLA checks as [`Self::rewind_to`].
    pub fn step_forward(
        &mut self,
        current_cap_digest: [u8; SHA256_LEN],
        elapsed_us: u64,
    ) -> Result<RewindReceipt, TimeTravelError> {
        let top = self.redo_stack.last().ok_or(TimeTravelError::RedoStackEmpty)?;
        let target_id = top.snapshot_id;

        // 1. Verify SHA-256 integrity.
        top.verify_integrity()?;

        // 2. Verify capability digest.
        if top.capability_digest != current_cap_digest {
            return Err(TimeTravelError::CapabilityDigestMismatch {
                snapshot_id: target_id,
                snapshot_digest: top.capability_digest,
                expected_digest: current_cap_digest,
            });
        }

        // 3. Enforce `< 2_000 us` SLA.
        self.check_and_record_sla(target_id, elapsed_us)?;

        let previous_snapshot_id = self.entries.last().map(|e| e.snapshot_id);

        // Safe: verified non-empty above.
        let entry = self.redo_stack.pop().ok_or(TimeTravelError::RedoStackEmpty)?;
        let entry_len = entry.state_bytes.len();
        self.redo_bytes = self.redo_bytes.saturating_sub(entry_len);
        self.active_bytes = self.active_bytes.saturating_add(entry_len);

        self.rewind_epoch = self.rewind_epoch.saturating_add(1);
        let receipt = RewindReceipt {
            rewind_epoch: self.rewind_epoch,
            direction: TimelineDirection::Forward,
            target_snapshot_id: entry.snapshot_id,
            previous_snapshot_id,
            restored_generation: entry.generation,
            verified_payload_sha256: entry.payload_sha256,
            verified_capability_digest: entry.capability_digest,
            superseded_count: 0,
            elapsed_us,
            sla_budget_us: INSTANT_REWIND_BUDGET_US,
            sla_met: true,
            restored_state_bytes: entry.state_bytes.clone(),
        };

        self.entries.push(entry);
        self.record_receipt(receipt.clone());
        Ok(receipt)
    }

    /// Computes a [`SnapshotDelta`] between any two checkpoints present in
    /// either the active ring or the redo stack.
    pub fn diff_snapshots(
        &self,
        from_snapshot_id: u64,
        to_snapshot_id: u64,
    ) -> Result<SnapshotDelta, TimeTravelError> {
        let from = self.get_any(from_snapshot_id).ok_or(
            TimeTravelError::SnapshotNotFound {
                snapshot_id: from_snapshot_id,
            },
        )?;
        let to = self.get_any(to_snapshot_id).ok_or(
            TimeTravelError::SnapshotNotFound {
                snapshot_id: to_snapshot_id,
            },
        )?;
        Ok(snapshot_delta_bytes(from, to))
    }

    /// Verifies SHA-256 integrity across all active and redo checkpoints.
    pub fn verify_all_integrity(&self) -> Result<(), TimeTravelError> {
        for entry in &self.entries {
            entry.verify_integrity()?;
        }
        for entry in &self.redo_stack {
            entry.verify_integrity()?;
        }
        Ok(())
    }

    fn check_and_record_sla(
        &mut self,
        snapshot_id: u64,
        elapsed_us: u64,
    ) -> Result<(), TimeTravelError> {
        self.telemetry.last_rewind_us = elapsed_us;
        if elapsed_us > self.telemetry.max_rewind_us {
            self.telemetry.max_rewind_us = elapsed_us;
        }
        if elapsed_us >= INSTANT_REWIND_BUDGET_US {
            self.telemetry.sla_breach_count = self.telemetry.sla_breach_count.saturating_add(1);
            return Err(TimeTravelError::RewindSlaExceeded {
                snapshot_id,
                elapsed_us,
                budget_us: INSTANT_REWIND_BUDGET_US,
            });
        }
        self.telemetry.total_rewinds = self.telemetry.total_rewinds.saturating_add(1);
        self.telemetry.sla_met_count = self.telemetry.sla_met_count.saturating_add(1);
        self.telemetry.cumulative_rewind_us = self
            .telemetry
            .cumulative_rewind_us
            .saturating_add(elapsed_us);
        Ok(())
    }

    fn commit_rewind_at_index(&mut self, idx: usize, elapsed_us: u64) -> RewindReceipt {
        let previous_snapshot_id = self.entries.last().map(|e| e.snapshot_id);

        // Pop superseded future checkpoints from the tail onto `redo_stack`
        // so the immediate next chronological checkpoint ends up on top.
        let mut superseded_count = 0usize;
        while self.entries.len() > idx + 1 {
            if let Some(future_entry) = self.entries.pop() {
                let len = future_entry.state_bytes.len();
                self.active_bytes = self.active_bytes.saturating_sub(len);
                self.redo_bytes = self.redo_bytes.saturating_add(len);
                self.redo_stack.push(future_entry);
                superseded_count += 1;
            }
        }

        self.rewind_epoch = self.rewind_epoch.saturating_add(1);
        let target = &self.entries[idx];
        let receipt = RewindReceipt {
            rewind_epoch: self.rewind_epoch,
            direction: TimelineDirection::Rewind,
            target_snapshot_id: target.snapshot_id,
            previous_snapshot_id,
            restored_generation: target.generation,
            verified_payload_sha256: target.payload_sha256,
            verified_capability_digest: target.capability_digest,
            superseded_count,
            elapsed_us,
            sla_budget_us: INSTANT_REWIND_BUDGET_US,
            sla_met: true,
            restored_state_bytes: target.state_bytes.clone(),
        };

        self.record_receipt(receipt.clone());
        receipt
    }

    fn record_receipt(&mut self, receipt: RewindReceipt) {
        if self.receipt_history.len() >= MAX_RECEIPT_HISTORY {
            self.receipt_history.remove(0);
        }
        self.receipt_history.push(receipt);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    fn cap_digest(tag: u8) -> [u8; SHA256_LEN] {
        sha256(&[tag; 16])
    }

    fn to_hex(digest: &[u8; SHA256_LEN]) -> String {
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    #[test]
    fn test_01_sha256_fips_180_4_known_vectors() {
        // FIPS 180-4 / NIST CAVP standard test vectors.
        assert_eq!(
            to_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Streaming update matches single-shot digest across block boundaries.
        let mut hasher = Sha256::new();
        hasher.update(b"abcdbcdecdefdefgefghfghighij");
        hasher.update(b"hijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            to_hex(&hasher.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_02_capture_and_lookup_preserves_metadata_and_digest() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x11);
        let payload = b"sexnet-state-gen-1".to_vec();
        let expected_hash = sha256(&payload);

        let entry = ring
            .capture_snapshot(1, 10_000, payload.clone(), cap, "boot-ready")
            .unwrap();
        assert_eq!(entry.snapshot_id, 1);
        assert_eq!(entry.generation, 1);
        assert_eq!(entry.timestamp_us, 10_000);
        assert_eq!(entry.state_bytes, payload);
        assert_eq!(entry.capability_digest, cap);
        assert_eq!(entry.payload_sha256, expected_hash);
        assert_eq!(entry.label, "boot-ready");
        assert_eq!(ring.server_name(), "sexnet");
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.active_bytes(), payload.len());
        assert_eq!(ring.latest().unwrap().snapshot_id, 1);
    }

    #[test]
    fn test_03_ring_evicts_oldest_beyond_max_snapshots() {
        let mut ring = TimeTravelRing::new("sexfs", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x22);

        for i in 1..=(MAX_SNAPSHOTS as u64 + 8) {
            let payload = format!("checkpoint-{}", i).into_bytes();
            ring.capture_snapshot(i, i * 1_000, payload, cap, format!("snap-{}", i))
                .unwrap();
        }

        assert_eq!(ring.len(), MAX_SNAPSHOTS);
        assert_eq!(ring.evicted_by_count(), 8);
        assert_eq!(ring.evicted_by_budget(), 0);
        assert_eq!(ring.total_evicted(), 8);
        assert!(ring.get(1).is_none());
        assert!(ring.get(8).is_none());
        assert_eq!(ring.entries()[0].snapshot_id, 9);
        assert_eq!(ring.latest().unwrap().snapshot_id, MAX_SNAPSHOTS as u64 + 8);
    }

    #[test]
    fn test_04_byte_budget_cap_evicts_oldest_entries() {
        let mut ring = TimeTravelRing::new("sexgpu", 256).unwrap();
        let cap = cap_digest(0x33);

        for i in 1..=4u64 {
            ring.capture_snapshot(i, i * 500, vec![i as u8; 100], cap, format!("g{}", i))
                .unwrap();
            assert!(ring.active_bytes() <= 256);
        }

        // Only 2 x 100-byte snapshots fit inside 256 bytes.
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.active_bytes(), 200);
        assert_eq!(ring.evicted_by_budget(), 2);
        assert_eq!(ring.entries()[0].snapshot_id, 3);
        assert_eq!(ring.entries()[1].snapshot_id, 4);
    }

    #[test]
    fn test_05_single_snapshot_exceeding_budget_refused_atomically() {
        let mut ring = TimeTravelRing::new("sexaudio", 128).unwrap();
        let cap = cap_digest(0x44);

        ring.capture_snapshot(1, 100, vec![1u8; 64], cap, "ok")
            .unwrap();
        let err = ring
            .capture_snapshot(2, 200, vec![2u8; 129], cap, "too-big")
            .unwrap_err();

        assert_eq!(
            err,
            TimeTravelError::SnapshotExceedsBudget {
                snapshot_bytes: 129,
                max_total_bytes: 128,
            }
        );
        // Existing checkpoint must remain intact.
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.active_bytes(), 64);
        assert_eq!(ring.get(1).unwrap().label, "ok");
    }

    #[test]
    fn test_06_instant_rewind_under_2ms_sla_succeeds() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x55);

        for i in 1..=4u64 {
            ring.capture_snapshot(
                i,
                i * 1_000,
                format!("state-v{}", i).into_bytes(),
                cap,
                format!("v{}", i),
            )
            .unwrap();
        }

        let receipt = ring.rewind_to(2, cap, 420).unwrap();
        assert_eq!(receipt.rewind_epoch, 1);
        assert_eq!(receipt.direction, TimelineDirection::Rewind);
        assert_eq!(receipt.target_snapshot_id, 2);
        assert_eq!(receipt.previous_snapshot_id, Some(4));
        assert_eq!(receipt.restored_generation, 2);
        assert_eq!(receipt.superseded_count, 2);
        assert_eq!(receipt.elapsed_us, 420);
        assert_eq!(receipt.sla_budget_us, INSTANT_REWIND_BUDGET_US);
        assert!(receipt.sla_met);
        assert_eq!(receipt.restored_state_bytes, b"state-v2");

        assert_eq!(ring.rewind_epoch(), 1);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.redo_len(), 2);
        assert_eq!(ring.latest().unwrap().snapshot_id, 2);
        assert_eq!(ring.telemetry().total_rewinds, 1);
        assert_eq!(ring.telemetry().sla_met_count, 1);
        assert_eq!(ring.telemetry().sla_breach_count, 0);
        assert_eq!(ring.telemetry().avg_rewind_us(), 420);
        assert_eq!(ring.receipt_history().len(), 1);
    }

    #[test]
    fn test_07_rewind_exceeding_2ms_sla_refused_atomically() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x56);

        ring.capture_snapshot(1, 100, b"s1".to_vec(), cap, "s1")
            .unwrap();
        ring.capture_snapshot(2, 200, b"s2".to_vec(), cap, "s2")
            .unwrap();

        // Exact boundary (2_000 us) violates strict `< 2_000 us`.
        let err_boundary = ring.rewind_to(1, cap, INSTANT_REWIND_BUDGET_US).unwrap_err();
        assert_eq!(
            err_boundary,
            TimeTravelError::RewindSlaExceeded {
                snapshot_id: 1,
                elapsed_us: 2_000,
                budget_us: 2_000,
            }
        );

        let err_slow = ring.rewind_to(1, cap, 3_500).unwrap_err();
        assert_eq!(
            err_slow,
            TimeTravelError::RewindSlaExceeded {
                snapshot_id: 1,
                elapsed_us: 3_500,
                budget_us: 2_000,
            }
        );

        // Ring timeline must remain untouched on SLA refusal.
        assert_eq!(ring.rewind_epoch(), 0);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.redo_len(), 0);
        assert_eq!(ring.telemetry().sla_breach_count, 2);
        assert_eq!(ring.telemetry().max_rewind_us, 3_500);
        assert_eq!(ring.telemetry().total_rewinds, 0);
    }

    #[test]
    fn test_08_tampered_snapshot_payload_refused_on_rewind() {
        let mut ring = TimeTravelRing::new("sexusb", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x66);

        ring.capture_snapshot(1, 100, b"clean-payload".to_vec(), cap, "s1")
            .unwrap();
        ring.capture_snapshot(2, 200, b"head-payload".to_vec(), cap, "s2")
            .unwrap();

        let expected_hash = ring.entries[0].payload_sha256;
        // Inject a single-bit flip directly into archived snapshot #1.
        ring.entries[0].state_bytes[0] ^= 0x01;
        let tampered_hash = sha256(&ring.entries[0].state_bytes);

        let err = ring.rewind_to(1, cap, 150).unwrap_err();
        assert_eq!(
            err,
            TimeTravelError::IntegrityMismatch {
                snapshot_id: 1,
                expected: expected_hash,
                actual: tampered_hash,
            }
        );
        assert!(ring.verify_all_integrity().is_err());
        assert_eq!(ring.rewind_epoch(), 0);
        assert_eq!(ring.len(), 2);
    }

    #[test]
    fn test_09_capability_digest_mismatch_refused_on_rewind() {
        let mut ring = TimeTravelRing::new("sexacpi", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap_old = cap_digest(0x77);
        let cap_live = cap_digest(0x88);

        ring.capture_snapshot(1, 100, b"acpi-old".to_vec(), cap_old, "old")
            .unwrap();
        ring.capture_snapshot(2, 200, b"acpi-live".to_vec(), cap_live, "live")
            .unwrap();

        let err = ring.rewind_to(1, cap_live, 300).unwrap_err();
        assert_eq!(
            err,
            TimeTravelError::CapabilityDigestMismatch {
                snapshot_id: 1,
                snapshot_digest: cap_old,
                expected_digest: cap_live,
            }
        );
        assert_eq!(ring.rewind_epoch(), 0);
        assert_eq!(ring.len(), 2);
    }

    #[test]
    fn test_10_capability_subset_allows_subset_and_refuses_inflation() {
        let mut ring = TimeTravelRing::new("sexinput", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let domain = b"sexinput";

        let subset_mask: u64 = 0b0000_0101;
        let current_mask: u64 = 0b0000_0111;
        let inflated_mask: u64 = 0b0000_1101; // bit 3 not in current_mask

        let d_subset = capability_digest_from_mask(subset_mask, domain);
        let d_inflated = capability_digest_from_mask(inflated_mask, domain);
        let d_current = capability_digest_from_mask(current_mask, domain);

        ring.capture_snapshot(1, 100, b"subset".to_vec(), d_subset, "subset")
            .unwrap();
        ring.capture_snapshot(2, 200, b"inflated".to_vec(), d_inflated, "inflated")
            .unwrap();
        ring.capture_snapshot(3, 300, b"current".to_vec(), d_current, "current")
            .unwrap();

        // Inflated capability mask must be refused.
        let err = ring
            .rewind_to_with_cap_mask(2, inflated_mask, current_mask, domain, 250)
            .unwrap_err();
        assert_eq!(
            err,
            TimeTravelError::CapabilityInflation {
                snapshot_id: 2,
                snapshot_caps_mask: inflated_mask,
                current_caps_mask: current_mask,
                inflated_bits: 0b0000_1000,
            }
        );

        // Strict subset capability mask is permitted.
        let receipt = ring
            .rewind_to_with_cap_mask(1, subset_mask, current_mask, domain, 250)
            .unwrap();
        assert_eq!(receipt.target_snapshot_id, 1);
        assert_eq!(receipt.restored_state_bytes, b"subset");
    }

    #[test]
    fn test_11_redo_forward_step_restores_archived_future_checkpoints() {
        let mut ring = TimeTravelRing::new("cufflinks", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0x99);

        for i in 1..=4u64 {
            ring.capture_snapshot(i, i * 100, vec![i as u8; 8], cap, format!("c{}", i))
                .unwrap();
        }

        ring.rewind_to(2, cap, 100).unwrap();
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.redo_len(), 2);

        let r3 = ring.step_forward(cap, 120).unwrap();
        assert_eq!(r3.direction, TimelineDirection::Forward);
        assert_eq!(r3.target_snapshot_id, 3);
        assert_eq!(r3.previous_snapshot_id, Some(2));
        assert_eq!(r3.restored_state_bytes, vec![3u8; 8]);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.redo_len(), 1);

        let r4 = ring.step_forward(cap, 130).unwrap();
        assert_eq!(r4.target_snapshot_id, 4);
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.redo_len(), 0);
        assert_eq!(ring.redo_bytes(), 0);

        assert_eq!(
            ring.step_forward(cap, 50).unwrap_err(),
            TimeTravelError::RedoStackEmpty
        );
    }

    #[test]
    fn test_12_new_capture_invalidates_redo_branch() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0xAA);

        for i in 1..=4u64 {
            ring.capture_snapshot(i, i * 100, vec![i as u8; 16], cap, format!("s{}", i))
                .unwrap();
        }

        ring.rewind_to(2, cap, 200).unwrap();
        assert_eq!(ring.redo_len(), 2);
        assert_eq!(ring.redo_bytes(), 32);

        // New capture starts an alternate timeline branch and prunes S3 & S4.
        let s5 = ring
            .capture_snapshot(5, 500, vec![5u8; 16], cap, "branch-b")
            .unwrap();
        assert_eq!(s5.snapshot_id, 5);
        assert_eq!(ring.redo_len(), 0);
        assert_eq!(ring.redo_bytes(), 0);
        assert_eq!(ring.branch_pruned_count(), 2);
        assert_eq!(ring.len(), 3);
        assert_eq!(
            ring.entries()
                .iter()
                .map(|e| e.snapshot_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 5]
        );
    }

    #[test]
    fn test_13_nested_rewinds_preserve_chronological_redo_order() {
        let mut ring = TimeTravelRing::new("sexfs", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0xBB);

        for i in 1..=4u64 {
            ring.capture_snapshot(i, i * 100, vec![i as u8; 4], cap, format!("f{}", i))
                .unwrap();
        }

        ring.rewind_to(3, cap, 100).unwrap(); // redo: [4]
        ring.rewind_to(1, cap, 100).unwrap(); // redo: [4, 3, 2]
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.redo_len(), 3);

        assert_eq!(ring.step_forward(cap, 90).unwrap().target_snapshot_id, 2);
        assert_eq!(ring.step_forward(cap, 90).unwrap().target_snapshot_id, 3);
        assert_eq!(ring.step_forward(cap, 90).unwrap().target_snapshot_id, 4);
        assert_eq!(ring.redo_len(), 0);
    }

    #[test]
    fn test_14_snapshot_delta_bytes_computes_exact_diff() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap_a = cap_digest(0xC1);
        let cap_b = cap_digest(0xC2);

        ring.capture_snapshot(1, 1_000, b"abcdef".to_vec(), cap_a, "s1")
            .unwrap();
        ring.capture_snapshot(2, 2_500, b"abXdefYZ".to_vec(), cap_b, "s2")
            .unwrap();
        ring.capture_snapshot(3, 4_000, b"abcdef".to_vec(), cap_a, "s3")
            .unwrap();

        // s1 -> s2: index 2 differs ('c' vs 'X') + 2 tail bytes ('Y','Z') = 3 changed, 5 unchanged.
        let d12 = ring.diff_snapshots(1, 2).unwrap();
        assert_eq!(d12.from_bytes, 6);
        assert_eq!(d12.to_bytes, 8);
        assert_eq!(d12.byte_size_delta, 2);
        assert_eq!(d12.changed_bytes, 3);
        assert_eq!(d12.unchanged_bytes, 5);
        assert!(!d12.identical_payload);
        assert!(d12.capability_digest_changed);
        assert_eq!(d12.timestamp_delta_us, 1_500);

        // s1 -> s3: identical payload & capability digest.
        let d13 = ring.diff_snapshots(1, 3).unwrap();
        assert_eq!(d13.changed_bytes, 0);
        assert_eq!(d13.unchanged_bytes, 6);
        assert!(d13.identical_payload);
        assert!(!d13.capability_digest_changed);

        // Reverse diff s2 -> s1 works with negative deltas and across redo stack.
        ring.rewind_to(1, cap_a, 100).unwrap();
        let d21 = ring.diff_snapshots(2, 1).unwrap();
        assert_eq!(d21.byte_size_delta, -2);
        assert_eq!(d21.changed_bytes, 3);
        assert_eq!(d21.timestamp_delta_us, -1_500);
    }

    #[test]
    fn test_15_rewind_to_unknown_snapshot_id_refused() {
        let mut ring = TimeTravelRing::new("sexnet", DEFAULT_MAX_TOTAL_BYTES).unwrap();
        let cap = cap_digest(0xDD);
        ring.capture_snapshot(1, 100, b"only".to_vec(), cap, "s1")
            .unwrap();

        assert_eq!(
            ring.rewind_to(99, cap, 100).unwrap_err(),
            TimeTravelError::SnapshotNotFound { snapshot_id: 99 }
        );
    }

    #[test]
    fn test_16_invalid_ring_configuration_refused() {
        assert!(matches!(
            TimeTravelRing::with_capacity("s", 0, 1024),
            Err(TimeTravelError::InvalidConfig { .. })
        ));
        assert!(matches!(
            TimeTravelRing::with_capacity("s", MAX_SNAPSHOTS + 1, 1024),
            Err(TimeTravelError::InvalidConfig { .. })
        ));
        assert!(matches!(
            TimeTravelRing::new("s", 0),
            Err(TimeTravelError::InvalidConfig { .. })
        ));
    }
}
