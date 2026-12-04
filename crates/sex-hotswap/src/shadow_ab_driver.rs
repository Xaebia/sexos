// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Live Side-by-Side Shadow-Canary A/B Driver Runner.
//!
//! Mirrors live IPC requests simultaneously to an active `primary` (v1) driver
//! or system server that owns real hardware/state and a candidate `shadow` (v2)
//! instance running in strict side-effect-isolated sandbox mode.
//!
//! # Key Guarantees
//!
//! - **Strict Shadow Side-Effect Isolation:** While in [`ShadowAbState::Shadowing`]
//!   (or [`ShadowAbState::ReadyToPromote`] prior to `hotswap`), shadow driver
//!   outputs are captured in a bounded [`ShadowVirtualSink`] and are **never**
//!   committed to hardware MMIO, DMA, or disk. Under
//!   [`ShadowPolicy::DenyExternalSideEffects`], any shadow attempt to issue a
//!   real MMIO write, DMA commit, disk write, or external side-effect commit is
//!   rejected immediately with [`MirrorOutcome::PruneShadowSideEffectViolation`]
//!   and transitions the runner to [`ShadowAbState::PrunedSideEffectViolation`].
//! - **Exact Parity & Bounded Latency Telemetry:** Compares every mirrored
//!   request's `(status_code, response_sha256, latency_us)` between `primary`
//!   (A) and `shadow` (B), maintaining bounded 256-sample exact integer
//!   `p50`/`p95`/`p99` latency rings ([`LatencyRing`]) for both A and B, a
//!   bounded mismatch log, and exact integer speedup/regression ratios in basis
//!   points (`10_000 bps = 1.00x`).
//! - **Atomic Promotion via `hotswap` and `prune`:** Once `min_requests` pass
//!   with `0` mismatches, `0` side-effect violations, and
//!   `shadow_p99 <= primary_p99 * max_p99_ratio_bps / 10_000` (evaluated with
//!   exact `u128` cross-multiplication), [`ShadowAbRunner::promote_shadow`]
//!   atomically swaps `primary <- shadow` via `hotswap` and `prune`s the old
//!   primary instance without a `Reboot`.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate
//! dependencies, and pure integer arithmetic (`+soft-float` safe).

#[cfg(test)]
extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Basis-point denominator (`10_000 bps = 1.00x`).
pub const BPS_SCALE: u64 = 10_000;

/// Bounded capacity of each A/B exact integer latency ring buffer.
pub const LATENCY_RING_CAPACITY: usize = 256;

/// Bounded capacity of the shadow virtual sink capture ring.
pub const VIRTUAL_SINK_CAPACITY: usize = 256;

/// Bounded capacity of the retained mismatch audit log.
pub const MAX_MISMATCH_LOG: usize = 64;

/// Default minimum mirrored requests required before promotion.
pub const DEFAULT_MIN_REQUESTS: u64 = 64;

/// Default maximum permitted shadow-to-primary `p99` latency ratio (`11_500 bps = 1.15x`).
pub const DEFAULT_MAX_P99_RATIO_BPS: u64 = 11_500;

/// Role of a driver/server instance within the A/B runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverRole {
    /// Active hardware and state owner serving live callers.
    Primary,
    /// Candidate instance executing in side-effect-isolated sandbox mode.
    Shadow,
}

/// Identity descriptor for a driver or system server instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverInstance {
    /// Unique kernel-assigned instance identifier.
    pub id: u64,
    /// Monotonic generation number for live `hotswap` lineage tracking.
    pub generation: u64,
    /// Human-readable driver/server version label (e.g., `"sexnvme-v2.1"`).
    pub version_tag: String,
    /// IPC endpoint capability handle for this instance.
    pub endpoint_cap: u64,
    /// Current role in the A/B runner.
    pub role: DriverRole,
}

impl DriverInstance {
    /// Construct a new [`DriverInstance`] descriptor.
    pub fn new(
        id: u64,
        generation: u64,
        version_tag: impl Into<String>,
        endpoint_cap: u64,
        role: DriverRole,
    ) -> Self {
        Self {
            id,
            generation,
            version_tag: version_tag.into(),
            endpoint_cap,
            role,
        }
    }
}

/// Side-effect isolation policy applied to the `shadow` driver instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowPolicy {
    /// Strict sandbox: all shadow outputs are captured into the virtual sink
    /// and never committed to hardware MMIO/DMA/disk; any external side-effect
    /// attempt immediately prunes the shadow instance.
    DenyExternalSideEffects,
}

impl Default for ShadowPolicy {
    fn default() -> Self {
        Self::DenyExternalSideEffects
    }
}

/// Classification of a forbidden external side effect attempted by a shadow driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideEffectKind {
    /// Attempted write to a hardware MMIO register BAR.
    MmioWrite,
    /// Attempted live DMA descriptor commit or doorbell ring.
    DmaCommit,
    /// Attempted persistent block/disk write commit.
    DiskWrite,
    /// Attempted external IPC mutation outside the virtual sink.
    ExternalCommit,
}

/// Audit record of a rejected shadow side-effect attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SideEffectAttempt {
    /// Request identifier during which the violation occurred (`0` if out-of-band).
    pub request_id: u64,
    /// Category of forbidden external side effect.
    pub kind: SideEffectKind,
    /// Target physical/MMIO/LBA address or capability handle.
    pub target_addr: u64,
    /// Attempted write/commit byte length.
    pub len: u32,
    /// Monotonic microsecond timestamp of the interception.
    pub timestamp_us: u64,
}

/// A single shadow output captured by [`ShadowVirtualSink`] without committing
/// to hardware MMIO/DMA/disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualSinkEntry {
    /// Mirrored request identifier.
    pub request_id: u64,
    /// Shadow driver status code.
    pub status_code: i32,
    /// SHA-256 digest of the shadow response payload.
    pub response_sha256: [u8; 32],
    /// Output byte count absorbed by the virtual sink.
    pub output_bytes: u32,
    /// Monotonic microsecond timestamp when captured.
    pub timestamp_us: u64,
}

/// Bounded virtual sink that absorbs all shadow outputs while preventing any
/// real hardware MMIO/DMA/disk commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowVirtualSink {
    entries: Vec<VirtualSinkEntry>,
    write_idx: usize,
    total_captured: u64,
    total_bytes_captured: u64,
    external_commits: u64,
    blocked_side_effects: u64,
}

impl Default for ShadowVirtualSink {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowVirtualSink {
    /// Create an empty virtual sink with bounded [`VIRTUAL_SINK_CAPACITY`].
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            write_idx: 0,
            total_captured: 0,
            total_bytes_captured: 0,
            external_commits: 0,
            blocked_side_effects: 0,
        }
    }

    /// Capture a shadow output into the bounded virtual sink ring.
    pub fn capture(&mut self, entry: VirtualSinkEntry) {
        if self.entries.len() < VIRTUAL_SINK_CAPACITY {
            self.entries.push(entry);
        } else {
            self.entries[self.write_idx] = entry;
        }
        self.write_idx = (self.write_idx + 1) % VIRTUAL_SINK_CAPACITY;
        self.total_captured = self.total_captured.saturating_add(1);
        self.total_bytes_captured = self
            .total_bytes_captured
            .saturating_add(u64::from(entry.output_bytes));
    }

    /// Record a rejected external side-effect attempt.
    pub fn record_blocked_side_effect(&mut self) {
        self.blocked_side_effects = self.blocked_side_effects.saturating_add(1);
    }

    /// Clear captured entries and counters for a newly grafted shadow instance.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.write_idx = 0;
        self.total_captured = 0;
        self.total_bytes_captured = 0;
        self.external_commits = 0;
        self.blocked_side_effects = 0;
    }

    /// Number of entries currently retained in the ring (`<= VIRTUAL_SINK_CAPACITY`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the virtual sink has no captured entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total shadow outputs absorbed by the virtual sink across its lifetime.
    pub const fn total_captured(&self) -> u64 {
        self.total_captured
    }

    /// Total shadow output bytes absorbed by the virtual sink.
    pub const fn total_bytes_captured(&self) -> u64 {
        self.total_bytes_captured
    }

    /// Number of shadow outputs committed externally (always `0` while isolated).
    pub const fn external_commits(&self) -> u64 {
        self.external_commits
    }

    /// Number of forbidden shadow side-effect attempts blocked by the sandbox.
    pub const fn blocked_side_effects(&self) -> u64 {
        self.blocked_side_effects
    }

    /// Read-only slice of currently retained virtual sink entries.
    pub fn entries(&self) -> &[VirtualSinkEntry] {
        &self.entries
    }
}

/// Exact integer latency percentiles computed from a [`LatencyRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LatencyPercentiles {
    /// Exact integer 50th percentile (median) in microseconds.
    pub p50_us: u64,
    /// Exact integer 95th percentile in microseconds.
    pub p95_us: u64,
    /// Exact integer 99th percentile in microseconds.
    pub p99_us: u64,
    /// Minimum sample currently in the ring in microseconds.
    pub min_us: u64,
    /// Maximum sample currently in the ring in microseconds.
    pub max_us: u64,
    /// Integer truncated arithmetic mean of samples currently in the ring in microseconds.
    pub mean_us: u64,
    /// Number of active samples currently in the ring (`<= LATENCY_RING_CAPACITY`).
    pub sample_count: usize,
}

/// Bounded 256-sample exact integer latency ring buffer for `p50`/`p95`/`p99`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatencyRing {
    samples: [u64; LATENCY_RING_CAPACITY],
    write_idx: usize,
    len: usize,
    total_recorded: u64,
}

impl Default for LatencyRing {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyRing {
    /// Create an empty 256-sample latency ring.
    pub const fn new() -> Self {
        Self {
            samples: [0; LATENCY_RING_CAPACITY],
            write_idx: 0,
            len: 0,
            total_recorded: 0,
        }
    }

    /// Push a latency sample in microseconds, overwriting the oldest sample on wrap-around.
    pub fn push(&mut self, latency_us: u64) {
        self.samples[self.write_idx] = latency_us;
        self.write_idx = (self.write_idx + 1) % LATENCY_RING_CAPACITY;
        if self.len < LATENCY_RING_CAPACITY {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// Clear all samples from the ring.
    pub fn reset(&mut self) {
        self.samples = [0; LATENCY_RING_CAPACITY];
        self.write_idx = 0;
        self.len = 0;
        self.total_recorded = 0;
    }

    /// Number of active samples currently stored (`<= 256`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the ring contains zero samples.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total number of samples ever pushed (including overwritten samples).
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Compute exact integer nearest-rank `p50`, `p95`, `p99`, `min`, `max`, and `mean`.
    pub fn percentiles(&self) -> LatencyPercentiles {
        if self.len == 0 {
            return LatencyPercentiles::default();
        }
        let mut sorted = [0u64; LATENCY_RING_CAPACITY];
        let slice = &mut sorted[..self.len];
        slice.copy_from_slice(&self.samples[..self.len]);
        slice.sort_unstable();

        let mut sum: u128 = 0;
        for &v in slice.iter() {
            sum += u128::from(v);
        }
        let mean_us = (sum / (self.len as u128)) as u64;

        LatencyPercentiles {
            p50_us: nearest_rank(slice, 50),
            p95_us: nearest_rank(slice, 95),
            p99_us: nearest_rank(slice, 99),
            min_us: slice[0],
            max_us: slice[self.len - 1],
            mean_us,
            sample_count: self.len,
        }
    }
}

/// Exact integer nearest-rank percentile on a non-empty sorted slice.
#[inline]
fn nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    let n = sorted.len();
    let rank = (pct * n).div_ceil(100);
    let idx = rank.saturating_sub(1).min(n - 1);
    sorted[idx]
}

/// Compute `numerator * BPS_SCALE / denominator` using exact `u128` integer math.
///
/// - If both are `0`, returns `BPS_SCALE` (`1.00x` parity).
/// - If `denominator == 0` and `numerator > 0`, returns `u64::MAX`.
#[inline]
fn ratio_bps(numerator: u64, denominator: u64) -> u64 {
    if denominator == 0 {
        return if numerator == 0 { BPS_SCALE } else { u64::MAX };
    }
    let scaled = (u128::from(numerator) * u128::from(BPS_SCALE)) / u128::from(denominator);
    if scaled > u128::from(u64::MAX) {
        u64::MAX
    } else {
        scaled as u64
    }
}

/// Compute signed `(shadow - primary) * BPS_SCALE / primary` in basis points.
///
/// Negative values indicate shadow is faster than primary (e.g., `-5_000` = 50% lower latency);
/// positive values indicate regression (e.g., `+2_000` = 20% higher latency).
#[inline]
fn delta_bps(primary: u64, shadow: u64) -> i64 {
    if primary == 0 {
        return if shadow == 0 { 0 } else { i64::MAX };
    }
    let diff = i128::from(shadow) - i128::from(primary);
    let scaled = (diff * i128::from(BPS_SCALE)) / i128::from(primary);
    if scaled > i128::from(i64::MAX) {
        i64::MAX
    } else if scaled < i128::from(i64::MIN) {
        i64::MIN
    } else {
        scaled as i64
    }
}

/// Exact integer A/B latency comparison between `primary` (A) and `shadow` (B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencyComparison {
    /// Latency percentiles for `primary` (A).
    pub primary: LatencyPercentiles,
    /// Latency percentiles for `shadow` (B).
    pub shadow: LatencyPercentiles,
    /// `shadow.p50 / primary.p50` in basis points (`10_000` = parity).
    pub p50_ratio_bps: u64,
    /// `shadow.p95 / primary.p95` in basis points (`10_000` = parity).
    pub p95_ratio_bps: u64,
    /// `shadow.p99 / primary.p99` in basis points (`10_000` = parity, `> 10_000` = regression).
    pub p99_ratio_bps: u64,
    /// `primary.p99 / shadow.p99` in basis points (`20_000` = 2.00x shadow speedup).
    pub p99_speedup_factor_bps: u64,
    /// Signed `(shadow.p99 - primary.p99) / primary.p99` in basis points
    /// (negative = shadow faster, positive = shadow regression).
    pub p99_delta_bps: i64,
}

impl LatencyComparison {
    /// Compute exact integer A/B comparison from primary and shadow percentiles.
    pub fn from_percentiles(primary: LatencyPercentiles, shadow: LatencyPercentiles) -> Self {
        Self {
            primary,
            shadow,
            p50_ratio_bps: ratio_bps(shadow.p50_us, primary.p50_us),
            p95_ratio_bps: ratio_bps(shadow.p95_us, primary.p95_us),
            p99_ratio_bps: ratio_bps(shadow.p99_us, primary.p99_us),
            p99_speedup_factor_bps: ratio_bps(primary.p99_us, shadow.p99_us),
            p99_delta_bps: delta_bps(primary.p99_us, shadow.p99_us),
        }
    }

    /// Returns `true` if `shadow.p99 <= primary.p99 * max_p99_ratio_bps / 10_000`
    /// using exact `u128` cross-multiplication with zero rounding loss.
    pub const fn p99_within_budget(&self, max_p99_ratio_bps: u64) -> bool {
        let lhs = (self.shadow.p99_us as u128) * (BPS_SCALE as u128);
        let rhs = (self.primary.p99_us as u128) * (max_p99_ratio_bps as u128);
        lhs <= rhs
    }
}

/// Live IPC request mirrored simultaneously to `primary` and `shadow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirroredRequest {
    /// Monotonic request correlation identifier.
    pub request_id: u64,
    /// Driver/server IPC opcode.
    pub opcode: u32,
    /// Request payload length in bytes.
    pub payload_len: u32,
    /// Monotonic microsecond timestamp of request dispatch.
    pub timestamp_us: u64,
}

/// Response observation returned by either `primary` or `shadow` for a mirrored request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverResponse {
    /// IPC return status code (`0` = OK, negative = error).
    pub status_code: i32,
    /// SHA-256 digest of the serialized response payload.
    pub response_sha256: [u8; 32],
    /// End-to-end handling latency in microseconds.
    pub latency_us: u64,
    /// Response payload size in bytes.
    pub output_bytes: u32,
    /// Optional forbidden external side effect attempted during handling.
    pub attempted_side_effect: Option<SideEffectAttempt>,
}

impl DriverResponse {
    /// Construct a clean response with no attempted external side effects.
    pub const fn clean(
        status_code: i32,
        response_sha256: [u8; 32],
        latency_us: u64,
        output_bytes: u32,
    ) -> Self {
        Self {
            status_code,
            response_sha256,
            latency_us,
            output_bytes,
            attempted_side_effect: None,
        }
    }

    /// Attach a captured side-effect attempt to this response.
    pub const fn with_side_effect(mut self, attempt: SideEffectAttempt) -> Self {
        self.attempted_side_effect = Some(attempt);
        self
    }
}

/// Category of divergence detected between `primary` and `shadow` responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MismatchKind {
    /// `status_code` differed while `response_sha256` matched.
    StatusCodeMismatch,
    /// `response_sha256` differed while `status_code` matched.
    ResponseHashMismatch,
    /// Both `status_code` and `response_sha256` differed.
    StatusAndHashMismatch,
}

/// Detailed audit record of a single A/B response divergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MismatchRecord {
    /// Mirrored request identifier.
    pub request_id: u64,
    /// Mirrored IPC opcode.
    pub opcode: u32,
    /// Kind of divergence observed.
    pub kind: MismatchKind,
    /// Primary status code.
    pub primary_status: i32,
    /// Shadow status code.
    pub shadow_status: i32,
    /// Primary response SHA-256 digest.
    pub primary_sha256: [u8; 32],
    /// Shadow response SHA-256 digest.
    pub shadow_sha256: [u8; 32],
    /// Primary latency in microseconds.
    pub primary_latency_us: u64,
    /// Shadow latency in microseconds.
    pub shadow_latency_us: u64,
}

/// Promotion and pruning state machine for [`ShadowAbRunner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowAbState {
    /// No shadow driver is grafted; only `primary` is serving traffic.
    Inactive,
    /// `shadow` is grafted and receiving mirrored IPC traffic in sandbox mode.
    Shadowing,
    /// `shadow` passed `min_requests` with `0` mismatches, `0` side-effect
    /// violations, and `p99` within budget; ready for atomic `hotswap` promotion.
    ReadyToPromote,
    /// `shadow` was atomically promoted to `primary` via `hotswap` and the old
    /// `primary` was `prune`d.
    PromotedViaHotswap,
    /// `shadow` was automatically `prune`d due to status/payload hash divergence.
    PrunedMismatch,
    /// `shadow` was automatically `prune`d due to `p99` latency regression.
    PrunedLatencyRegression,
    /// `shadow` was immediately `prune`d for attempting a forbidden external side effect.
    PrunedSideEffectViolation,
}

impl ShadowAbState {
    /// Returns `true` if the runner is in a pruned terminal state.
    pub const fn is_pruned(self) -> bool {
        matches!(
            self,
            Self::PrunedMismatch
                | Self::PrunedLatencyRegression
                | Self::PrunedSideEffectViolation
        )
    }

    /// Returns `true` if live mirroring is currently active.
    pub const fn is_mirroring(self) -> bool {
        matches!(self, Self::Shadowing | Self::ReadyToPromote)
    }
}

/// Outcome returned for each mirrored IPC request or side-effect interception.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirrorOutcome {
    /// Request matched with zero side-effect violations; still accumulating `min_requests`.
    Matched,
    /// Request matched and all promotion gates are satisfied (`ReadyToPromote`).
    ReadyToPromote,
    /// Shadow diverged from primary and was automatically `prune`d.
    PrunedMismatch(MismatchRecord),
    /// Shadow `p99` latency regressed beyond `max_p99_ratio_bps` and was automatically `prune`d.
    PrunedLatencyRegression {
        /// Primary `p99` latency in microseconds.
        primary_p99_us: u64,
        /// Shadow `p99` latency in microseconds.
        shadow_p99_us: u64,
        /// Observed `shadow_p99 / primary_p99` ratio in basis points.
        ratio_bps: u64,
    },
    /// Shadow attempted a forbidden external side effect and was immediately `prune`d.
    PruneShadowSideEffectViolation(SideEffectAttempt),
}

/// Configuration thresholds for [`ShadowAbRunner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowAbConfig {
    /// Minimum mirrored requests required before promotion is allowed.
    pub min_requests: u64,
    /// Maximum allowed `shadow_p99 / primary_p99` ratio in basis points (`10_000 = 1.00x`).
    pub max_p99_ratio_bps: u64,
    /// Side-effect isolation policy applied to the shadow instance.
    pub policy: ShadowPolicy,
}

impl Default for ShadowAbConfig {
    fn default() -> Self {
        Self {
            min_requests: DEFAULT_MIN_REQUESTS,
            max_p99_ratio_bps: DEFAULT_MAX_P99_RATIO_BPS,
            policy: ShadowPolicy::DenyExternalSideEffects,
        }
    }
}

impl ShadowAbConfig {
    /// Validate configuration invariants.
    pub const fn validate(&self) -> Result<(), ShadowAbError> {
        if self.min_requests == 0 {
            return Err(ShadowAbError::ZeroMinRequests);
        }
        if self.max_p99_ratio_bps == 0 {
            return Err(ShadowAbError::ZeroMaxP99RatioBps);
        }
        Ok(())
    }
}

/// Errors returned by [`ShadowAbRunner`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowAbError {
    /// `min_requests` must be at least `1`.
    ZeroMinRequests,
    /// `max_p99_ratio_bps` must be greater than `0`.
    ZeroMaxP99RatioBps,
    /// Cannot `graft` a shadow instance unless the runner is [`ShadowAbState::Inactive`].
    ShadowAlreadyActive,
    /// Shadow instance ID must differ from the active primary instance ID.
    DuplicateInstanceId,
    /// Mirroring requires an active shadow (`Shadowing` or `ReadyToPromote`).
    NotShadowing,
    /// Promotion requires [`ShadowAbState::ReadyToPromote`] with all gates passing.
    NotReadyToPromote,
    /// Cannot reset while actively shadowing; prune or promote first.
    CannotResetWhileShadowing,
}

impl fmt::Display for ShadowAbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroMinRequests => f.write_str("shadow A/B min_requests must be >= 1"),
            Self::ZeroMaxP99RatioBps => f.write_str("shadow A/B max_p99_ratio_bps must be > 0"),
            Self::ShadowAlreadyActive => f.write_str("cannot graft shadow while runner is not Inactive"),
            Self::DuplicateInstanceId => f.write_str("shadow instance id must differ from primary id"),
            Self::NotShadowing => f.write_str("runner is not actively mirroring to a shadow instance"),
            Self::NotReadyToPromote => f.write_str("shadow instance is not in ReadyToPromote state"),
            Self::CannotResetWhileShadowing => {
                f.write_str("cannot reset runner to Inactive while mirroring is active")
            }
        }
    }
}

/// Receipt returned when [`ShadowAbRunner::promote_shadow`] atomically swaps
/// `primary <- shadow` via `hotswap` and `prune`s the old `primary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotswapPromotionReceipt {
    /// Newly promoted active `primary` instance (formerly `shadow`).
    pub promoted_primary: DriverInstance,
    /// Old `primary` instance that was `prune`d during atomic `hotswap`.
    pub pruned_old_primary: DriverInstance,
    /// Total mirrored requests verified before promotion.
    pub total_mirrored: u64,
    /// Final exact integer A/B latency comparison at promotion time.
    pub latency_comparison: LatencyComparison,
}

/// Live Side-by-Side Shadow-Canary A/B Driver Runner.
#[derive(Clone, Debug)]
pub struct ShadowAbRunner {
    config: ShadowAbConfig,
    state: ShadowAbState,
    primary: DriverInstance,
    shadow: Option<DriverInstance>,
    pruned_instances: Vec<DriverInstance>,
    primary_latency: LatencyRing,
    shadow_latency: LatencyRing,
    virtual_sink: ShadowVirtualSink,
    mismatch_log: Vec<MismatchRecord>,
    total_mirrored: u64,
    mismatch_count: u64,
    side_effect_violations: u64,
    last_side_effect_violation: Option<SideEffectAttempt>,
}

impl ShadowAbRunner {
    /// Create a new [`ShadowAbRunner`] in [`ShadowAbState::Inactive`] owning `primary`.
    pub fn new(
        mut primary: DriverInstance,
        config: ShadowAbConfig,
    ) -> Result<Self, ShadowAbError> {
        config.validate()?;
        primary.role = DriverRole::Primary;
        Ok(Self {
            config,
            state: ShadowAbState::Inactive,
            primary,
            shadow: None,
            pruned_instances: Vec::new(),
            primary_latency: LatencyRing::new(),
            shadow_latency: LatencyRing::new(),
            virtual_sink: ShadowVirtualSink::new(),
            mismatch_log: Vec::new(),
            total_mirrored: 0,
            mismatch_count: 0,
            side_effect_violations: 0,
            last_side_effect_violation: None,
        })
    }

    /// `graft` a candidate `shadow` driver/server in sandboxed side-effect-isolated
    /// mode, transitioning `Inactive -> Shadowing`.
    pub fn graft_shadow(&mut self, mut shadow: DriverInstance) -> Result<(), ShadowAbError> {
        if self.state != ShadowAbState::Inactive {
            return Err(ShadowAbError::ShadowAlreadyActive);
        }
        if shadow.id == self.primary.id {
            return Err(ShadowAbError::DuplicateInstanceId);
        }
        shadow.role = DriverRole::Shadow;
        self.shadow = Some(shadow);
        self.primary_latency.reset();
        self.shadow_latency.reset();
        self.virtual_sink.reset();
        self.mismatch_log.clear();
        self.total_mirrored = 0;
        self.mismatch_count = 0;
        self.side_effect_violations = 0;
        self.last_side_effect_violation = None;
        self.state = ShadowAbState::Shadowing;
        Ok(())
    }

    /// Record a mirrored live IPC request observation across `primary` (A) and `shadow` (B).
    ///
    /// Evaluates gates in strict priority order:
    /// 1. Shadow side-effect isolation (`DenyExternalSideEffects`) -> immediate `prune`.
    /// 2. Virtual sink capture (zero external commits).
    /// 3. Bounded 256-sample A/B latency ring recording.
    /// 4. Exact `(status_code, response_sha256)` parity comparison -> auto-`prune` on mismatch.
    /// 5. Once `total_mirrored >= min_requests`, exact `p99` ratio check ->
    ///    `ReadyToPromote` or auto-`prune` on `PrunedLatencyRegression`.
    pub fn mirror_request(
        &mut self,
        req: MirroredRequest,
        primary_resp: DriverResponse,
        shadow_resp: DriverResponse,
    ) -> Result<MirrorOutcome, ShadowAbError> {
        if !self.state.is_mirroring() || self.shadow.is_none() {
            return Err(ShadowAbError::NotShadowing);
        }

        // 1. Strict shadow side-effect isolation check before accepting output.
        if let Some(attempt) = shadow_resp.attempted_side_effect {
            if self.config.policy == ShadowPolicy::DenyExternalSideEffects {
                return Ok(self.prune_for_side_effect(attempt));
            }
        }

        // 2. Capture shadow output into bounded virtual sink (never committed to HW).
        self.virtual_sink.capture(VirtualSinkEntry {
            request_id: req.request_id,
            status_code: shadow_resp.status_code,
            response_sha256: shadow_resp.response_sha256,
            output_bytes: shadow_resp.output_bytes,
            timestamp_us: req.timestamp_us,
        });

        // 3. Record exact integer latencies in both bounded 256-sample rings.
        self.primary_latency.push(primary_resp.latency_us);
        self.shadow_latency.push(shadow_resp.latency_us);
        self.total_mirrored = self.total_mirrored.saturating_add(1);

        // 4. Compare (status_code, response_sha256) between primary and shadow.
        let status_diff = primary_resp.status_code != shadow_resp.status_code;
        let hash_diff = primary_resp.response_sha256 != shadow_resp.response_sha256;
        if status_diff || hash_diff {
            let kind = match (status_diff, hash_diff) {
                (true, true) => MismatchKind::StatusAndHashMismatch,
                (true, false) => MismatchKind::StatusCodeMismatch,
                (false, true) => MismatchKind::ResponseHashMismatch,
                (false, false) => unreachable!(),
            };
            let record = MismatchRecord {
                request_id: req.request_id,
                opcode: req.opcode,
                kind,
                primary_status: primary_resp.status_code,
                shadow_status: shadow_resp.status_code,
                primary_sha256: primary_resp.response_sha256,
                shadow_sha256: shadow_resp.response_sha256,
                primary_latency_us: primary_resp.latency_us,
                shadow_latency_us: shadow_resp.latency_us,
            };
            self.mismatch_count = self.mismatch_count.saturating_add(1);
            if self.mismatch_log.len() < MAX_MISMATCH_LOG {
                self.mismatch_log.push(record);
            }
            self.prune_active_shadow(ShadowAbState::PrunedMismatch);
            return Ok(MirrorOutcome::PrunedMismatch(record));
        }

        // 5. Evaluate p99 latency gate once minimum request count is met.
        if self.total_mirrored >= self.config.min_requests {
            let cmp = self.latency_comparison();
            if !cmp.p99_within_budget(self.config.max_p99_ratio_bps) {
                self.prune_active_shadow(ShadowAbState::PrunedLatencyRegression);
                return Ok(MirrorOutcome::PrunedLatencyRegression {
                    primary_p99_us: cmp.primary.p99_us,
                    shadow_p99_us: cmp.shadow.p99_us,
                    ratio_bps: cmp.p99_ratio_bps,
                });
            }
            self.state = ShadowAbState::ReadyToPromote;
            return Ok(MirrorOutcome::ReadyToPromote);
        }

        Ok(MirrorOutcome::Matched)
    }

    /// Out-of-band kernel/sandbox hook invoked immediately if the shadow driver
    /// attempts a direct hardware MMIO/DMA/disk write outside an IPC reply.
    pub fn record_shadow_side_effect(
        &mut self,
        attempt: SideEffectAttempt,
    ) -> Result<MirrorOutcome, ShadowAbError> {
        if !self.state.is_mirroring() || self.shadow.is_none() {
            return Err(ShadowAbError::NotShadowing);
        }
        match self.config.policy {
            ShadowPolicy::DenyExternalSideEffects => Ok(self.prune_for_side_effect(attempt)),
        }
    }

    /// Atomically swap `primary <- shadow` via `hotswap` and `prune` the old
    /// `primary` instance once [`ShadowAbState::ReadyToPromote`] is reached.
    pub fn promote_shadow(&mut self) -> Result<HotswapPromotionReceipt, ShadowAbError> {
        if self.state != ShadowAbState::ReadyToPromote {
            return Err(ShadowAbError::NotReadyToPromote);
        }
        if self.total_mirrored < self.config.min_requests
            || self.mismatch_count > 0
            || self.side_effect_violations > 0
        {
            return Err(ShadowAbError::NotReadyToPromote);
        }
        let cmp = self.latency_comparison();
        if !cmp.p99_within_budget(self.config.max_p99_ratio_bps) {
            self.prune_active_shadow(ShadowAbState::PrunedLatencyRegression);
            return Err(ShadowAbError::NotReadyToPromote);
        }

        let mut promoted = self.shadow.take().ok_or(ShadowAbError::NotReadyToPromote)?;
        promoted.role = DriverRole::Primary;
        let old_primary = core::mem::replace(&mut self.primary, promoted.clone());
        self.pruned_instances.push(old_primary.clone());
        self.state = ShadowAbState::PromotedViaHotswap;

        Ok(HotswapPromotionReceipt {
            promoted_primary: promoted,
            pruned_old_primary: old_primary,
            total_mirrored: self.total_mirrored,
            latency_comparison: cmp,
        })
    }

    /// Return the runner to [`ShadowAbState::Inactive`] after a promotion or
    /// prune so a new candidate shadow can be grafted against the current `primary`.
    pub fn reset_to_inactive(&mut self) -> Result<(), ShadowAbError> {
        if self.state.is_mirroring() {
            return Err(ShadowAbError::CannotResetWhileShadowing);
        }
        self.shadow = None;
        self.state = ShadowAbState::Inactive;
        Ok(())
    }

    /// Current state of the A/B state machine.
    pub const fn state(&self) -> ShadowAbState {
        self.state
    }

    /// Active configuration thresholds.
    pub const fn config(&self) -> ShadowAbConfig {
        self.config
    }

    /// Currently active `primary` driver/server instance.
    pub fn primary(&self) -> &DriverInstance {
        &self.primary
    }

    /// Currently grafted `shadow` driver/server instance, if active.
    pub fn shadow(&self) -> Option<&DriverInstance> {
        self.shadow.as_ref()
    }

    /// All driver/server instances `prune`d by this runner (rejected shadows and
    /// superseded primaries after `hotswap`).
    pub fn pruned_instances(&self) -> &[DriverInstance] {
        &self.pruned_instances
    }

    /// Bounded 256-sample latency ring for `primary` (A).
    pub fn primary_latency_ring(&self) -> &LatencyRing {
        &self.primary_latency
    }

    /// Bounded 256-sample latency ring for `shadow` (B).
    pub fn shadow_latency_ring(&self) -> &LatencyRing {
        &self.shadow_latency
    }

    /// Compute exact integer A/B latency comparison (`p50`/`p95`/`p99` & ratios).
    pub fn latency_comparison(&self) -> LatencyComparison {
        LatencyComparison::from_percentiles(
            self.primary_latency.percentiles(),
            self.shadow_latency.percentiles(),
        )
    }

    /// Bounded virtual sink capturing shadow outputs without external commits.
    pub fn virtual_sink(&self) -> &ShadowVirtualSink {
        &self.virtual_sink
    }

    /// Bounded log of observed A/B response mismatches.
    pub fn mismatch_log(&self) -> &[MismatchRecord] {
        &self.mismatch_log
    }

    /// Total mirrored requests processed for the current/most recent shadow run.
    pub const fn total_mirrored(&self) -> u64 {
        self.total_mirrored
    }

    /// Total status/payload mismatches observed for the current/most recent shadow run.
    pub const fn mismatch_count(&self) -> u64 {
        self.mismatch_count
    }

    /// Total forbidden shadow side-effect attempts intercepted.
    pub const fn side_effect_violations(&self) -> u64 {
        self.side_effect_violations
    }

    /// Most recent intercepted shadow side-effect attempt, if any.
    pub const fn last_side_effect_violation(&self) -> Option<SideEffectAttempt> {
        self.last_side_effect_violation
    }

    fn prune_for_side_effect(&mut self, attempt: SideEffectAttempt) -> MirrorOutcome {
        self.side_effect_violations = self.side_effect_violations.saturating_add(1);
        self.last_side_effect_violation = Some(attempt);
        self.virtual_sink.record_blocked_side_effect();
        self.prune_active_shadow(ShadowAbState::PrunedSideEffectViolation);
        MirrorOutcome::PruneShadowSideEffectViolation(attempt)
    }

    fn prune_active_shadow(&mut self, terminal_state: ShadowAbState) {
        if let Some(shadow) = self.shadow.take() {
            self.pruned_instances.push(shadow);
        }
        self.state = terminal_state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash_byte(b: u8) -> [u8; 32] {
        [b; 32]
    }

    fn make_primary() -> DriverInstance {
        DriverInstance::new(1, 1, "sexnvme-v1", 0x1001, DriverRole::Primary)
    }

    fn make_shadow(id: u64, gen: u64, tag: &str) -> DriverInstance {
        DriverInstance::new(id, gen, tag, 0x2000 + id, DriverRole::Shadow)
    }

    fn make_req(id: u64) -> MirroredRequest {
        MirroredRequest {
            request_id: id,
            opcode: 0x01,
            payload_len: 4096,
            timestamp_us: id * 100,
        }
    }

    #[test]
    fn mirrored_traffic_parity_and_promotion_via_hotswap() {
        let cfg = ShadowAbConfig {
            min_requests: 16,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        assert_eq!(runner.state(), ShadowAbState::Inactive);

        runner.graft_shadow(make_shadow(2, 2, "sexnvme-v2")).unwrap();
        assert_eq!(runner.state(), ShadowAbState::Shadowing);

        for i in 1..=16u64 {
            let h = hash_byte((i & 0xFF) as u8);
            let p = DriverResponse::clean(0, h, 1_000, 512);
            let s = DriverResponse::clean(0, h, 1_020, 512);
            let outcome = runner.mirror_request(make_req(i), p, s).unwrap();
            if i < 16 {
                assert_eq!(outcome, MirrorOutcome::Matched);
                assert_eq!(runner.state(), ShadowAbState::Shadowing);
            } else {
                assert_eq!(outcome, MirrorOutcome::ReadyToPromote);
                assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);
            }
        }

        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert_eq!(runner.virtual_sink().total_captured(), 16);
        assert_eq!(runner.mismatch_count(), 0);
        assert_eq!(runner.side_effect_violations(), 0);

        let receipt = runner.promote_shadow().unwrap();
        assert_eq!(runner.state(), ShadowAbState::PromotedViaHotswap);
        assert_eq!(receipt.promoted_primary.id, 2);
        assert_eq!(receipt.promoted_primary.role, DriverRole::Primary);
        assert_eq!(receipt.pruned_old_primary.id, 1);
        assert_eq!(receipt.total_mirrored, 16);
        assert_eq!(runner.primary().id, 2);
        assert!(runner.shadow().is_none());
        assert_eq!(runner.pruned_instances().len(), 1);
        assert_eq!(runner.pruned_instances()[0].id, 1);
    }

    #[test]
    fn payload_hash_mismatch_auto_prunes_shadow() {
        let cfg = ShadowAbConfig {
            min_requests: 10,
            max_p99_ratio_bps: 12_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "sexnvme-v2")).unwrap();

        for i in 1..=4u64 {
            let h = hash_byte(i as u8);
            let out = runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 500, 128),
                    DriverResponse::clean(0, h, 500, 128),
                )
                .unwrap();
            assert_eq!(out, MirrorOutcome::Matched);
        }

        let out = runner
            .mirror_request(
                make_req(5),
                DriverResponse::clean(0, hash_byte(0xAA), 500, 128),
                DriverResponse::clean(0, hash_byte(0xBB), 500, 128),
            )
            .unwrap();

        match out {
            MirrorOutcome::PrunedMismatch(rec) => {
                assert_eq!(rec.request_id, 5);
                assert_eq!(rec.kind, MismatchKind::ResponseHashMismatch);
                assert_eq!(rec.primary_sha256, hash_byte(0xAA));
                assert_eq!(rec.shadow_sha256, hash_byte(0xBB));
            }
            other => panic!("expected PrunedMismatch, got {other:?}"),
        }

        assert_eq!(runner.state(), ShadowAbState::PrunedMismatch);
        assert!(runner.state().is_pruned());
        assert!(runner.shadow().is_none());
        assert_eq!(runner.mismatch_count(), 1);
        assert_eq!(runner.mismatch_log().len(), 1);
        assert_eq!(runner.pruned_instances().len(), 1);
        assert_eq!(runner.pruned_instances()[0].id, 2);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));
    }

    #[test]
    fn status_code_and_combined_mismatch_classification() {
        let cfg = ShadowAbConfig {
            min_requests: 8,
            max_p99_ratio_bps: 12_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();

        let out = runner
            .mirror_request(
                make_req(1),
                DriverResponse::clean(0, hash_byte(0x11), 200, 64),
                DriverResponse::clean(-5, hash_byte(0x11), 200, 64),
            )
            .unwrap();
        match out {
            MirrorOutcome::PrunedMismatch(rec) => {
                assert_eq!(rec.kind, MismatchKind::StatusCodeMismatch);
                assert_eq!(rec.primary_status, 0);
                assert_eq!(rec.shadow_status, -5);
            }
            other => panic!("expected StatusCodeMismatch, got {other:?}"),
        }

        runner.reset_to_inactive().unwrap();
        runner.graft_shadow(make_shadow(3, 3, "v3")).unwrap();

        let out2 = runner
            .mirror_request(
                make_req(2),
                DriverResponse::clean(0, hash_byte(0x11), 200, 64),
                DriverResponse::clean(-22, hash_byte(0x22), 200, 64),
            )
            .unwrap();
        match out2 {
            MirrorOutcome::PrunedMismatch(rec) => {
                assert_eq!(rec.kind, MismatchKind::StatusAndHashMismatch);
            }
            other => panic!("expected StatusAndHashMismatch, got {other:?}"),
        }
    }

    #[test]
    fn shadow_side_effect_violation_immediate_prune() {
        let cfg = ShadowAbConfig::default();
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "sexnvme-v2-rogue")).unwrap();

        let violation = SideEffectAttempt {
            request_id: 1,
            kind: SideEffectKind::DmaCommit,
            target_addr: 0xDEAD_BEEF_0000,
            len: 4096,
            timestamp_us: 100,
        };
        let p = DriverResponse::clean(0, hash_byte(0x01), 400, 4096);
        let s = DriverResponse::clean(0, hash_byte(0x01), 350, 4096).with_side_effect(violation);

        let out = runner.mirror_request(make_req(1), p, s).unwrap();
        assert_eq!(out, MirrorOutcome::PruneShadowSideEffectViolation(violation));
        assert_eq!(runner.state(), ShadowAbState::PrunedSideEffectViolation);
        assert_eq!(runner.side_effect_violations(), 1);
        assert_eq!(runner.last_side_effect_violation(), Some(violation));
        assert_eq!(runner.virtual_sink().external_commits(), 0);
        assert_eq!(runner.virtual_sink().blocked_side_effects(), 1);
        assert_eq!(runner.virtual_sink().total_captured(), 0);
        assert!(runner.shadow().is_none());
        assert_eq!(runner.pruned_instances().len(), 1);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));
    }

    #[test]
    fn out_of_band_side_effect_hook_immediate_prune() {
        let cfg = ShadowAbConfig {
            min_requests: 2,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();

        for i in 1..=2u64 {
            let h = hash_byte(i as u8);
            runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 300, 64),
                    DriverResponse::clean(0, h, 300, 64),
                )
                .unwrap();
        }
        assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);

        let mmio_attempt = SideEffectAttempt {
            request_id: 0,
            kind: SideEffectKind::MmioWrite,
            target_addr: 0xFE00_1000,
            len: 4,
            timestamp_us: 999,
        };
        let out = runner.record_shadow_side_effect(mmio_attempt).unwrap();
        assert_eq!(
            out,
            MirrorOutcome::PruneShadowSideEffectViolation(mmio_attempt)
        );
        assert_eq!(runner.state(), ShadowAbState::PrunedSideEffectViolation);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));
    }

    #[test]
    fn p99_latency_regression_auto_prunes_shadow() {
        let cfg = ShadowAbConfig {
            min_requests: 20,
            max_p99_ratio_bps: 11_500, // max 1.15x
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "sexnvme-v2-slow")).unwrap();

        let mut last_outcome = MirrorOutcome::Matched;
        for i in 1..=20u64 {
            let h = hash_byte(i as u8);
            let p_lat = 1_000;
            // Make shadow 50% slower at the tail so p99 regresses to 1500us (15_000 bps).
            let s_lat = if i == 20 { 1_500 } else { 1_000 };
            last_outcome = runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, p_lat, 256),
                    DriverResponse::clean(0, h, s_lat, 256),
                )
                .unwrap();
        }

        assert_eq!(
            last_outcome,
            MirrorOutcome::PrunedLatencyRegression {
                primary_p99_us: 1_000,
                shadow_p99_us: 1_500,
                ratio_bps: 15_000,
            }
        );
        assert_eq!(runner.state(), ShadowAbState::PrunedLatencyRegression);
        assert!(runner.shadow().is_none());
        assert_eq!(runner.pruned_instances().len(), 1);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));
    }

    #[test]
    fn p99_latency_exact_boundary_allows_promotion_and_one_us_over_prunes() {
        let cfg = ShadowAbConfig {
            min_requests: 10,
            max_p99_ratio_bps: 11_500, // 1.15x of 1000us == 1150us exact
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2-exact")).unwrap();

        for i in 1..=10u64 {
            let h = hash_byte(i as u8);
            let out = runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 1_000, 64),
                    DriverResponse::clean(0, h, 1_150, 64),
                )
                .unwrap();
            if i == 10 {
                assert_eq!(out, MirrorOutcome::ReadyToPromote);
            }
        }
        assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);

        // Next sample pushes shadow p99 to 1151us (> 1150us exact boundary) -> immediate prune.
        let out = runner
            .mirror_request(
                make_req(11),
                DriverResponse::clean(0, hash_byte(11), 1_000, 64),
                DriverResponse::clean(0, hash_byte(11), 1_151, 64),
            )
            .unwrap();
        assert_eq!(
            out,
            MirrorOutcome::PrunedLatencyRegression {
                primary_p99_us: 1_000,
                shadow_p99_us: 1_151,
                ratio_bps: 11_510,
            }
        );
        assert_eq!(runner.state(), ShadowAbState::PrunedLatencyRegression);
    }

    #[test]
    fn shadow_faster_than_primary_speedup_calculation() {
        let cfg = ShadowAbConfig {
            min_requests: 10,
            max_p99_ratio_bps: 10_500,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "sexnvme-v2-fast")).unwrap();

        for i in 1..=10u64 {
            let h = hash_byte(i as u8);
            runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 2_000, 512),
                    DriverResponse::clean(0, h, 500, 512),
                )
                .unwrap();
        }

        let cmp = runner.latency_comparison();
        assert_eq!(cmp.primary.p99_us, 2_000);
        assert_eq!(cmp.shadow.p99_us, 500);
        assert_eq!(cmp.p50_ratio_bps, 2_500); // 0.25x latency
        assert_eq!(cmp.p95_ratio_bps, 2_500);
        assert_eq!(cmp.p99_ratio_bps, 2_500);
        assert_eq!(cmp.p99_speedup_factor_bps, 40_000); // 4.00x speedup
        assert_eq!(cmp.p99_delta_bps, -7_500); // -75.00% latency reduction
        assert!(cmp.p99_within_budget(cfg.max_p99_ratio_bps));

        let receipt = runner.promote_shadow().unwrap();
        assert_eq!(receipt.latency_comparison.p99_speedup_factor_bps, 40_000);
        assert_eq!(runner.state(), ShadowAbState::PromotedViaHotswap);
    }

    #[test]
    fn bounded_latency_ring_wrap_around_evicts_old_samples() {
        let mut ring = LatencyRing::new();
        // Push 300 slow samples (9_000 us), then 256 fast samples (120 us).
        for _ in 0..300 {
            ring.push(9_000);
        }
        assert_eq!(ring.len(), LATENCY_RING_CAPACITY);
        assert_eq!(ring.total_recorded(), 300);
        assert_eq!(ring.percentiles().p99_us, 9_000);

        for i in 1..=256u64 {
            ring.push(i * 10);
        }
        assert_eq!(ring.len(), LATENCY_RING_CAPACITY);
        assert_eq!(ring.total_recorded(), 556);

        let pct = ring.percentiles();
        // Sorted 10, 20, ..., 2560 (256 samples):
        // p50: ceil(50*256/100) = 128 -> idx 127 -> 1280
        // p95: ceil(95*256/100) = 244 -> idx 243 -> 2440
        // p99: ceil(99*256/100) = 254 -> idx 253 -> 2540
        assert_eq!(pct.sample_count, 256);
        assert_eq!(pct.min_us, 10);
        assert_eq!(pct.max_us, 2_560);
        assert_eq!(pct.p50_us, 1_280);
        assert_eq!(pct.p95_us, 2_440);
        assert_eq!(pct.p99_us, 2_540);
    }

    #[test]
    fn virtual_sink_captures_bounded_outputs_without_external_commit() {
        let cfg = ShadowAbConfig {
            min_requests: 300,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();

        for i in 1..=300u64 {
            let h = hash_byte((i & 0xFF) as u8);
            runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 400, 100),
                    DriverResponse::clean(0, h, 380, 100),
                )
                .unwrap();
        }

        let sink = runner.virtual_sink();
        assert_eq!(sink.len(), VIRTUAL_SINK_CAPACITY);
        assert_eq!(sink.total_captured(), 300);
        assert_eq!(sink.total_bytes_captured(), 30_000);
        assert_eq!(sink.external_commits(), 0);
        assert_eq!(sink.blocked_side_effects(), 0);
        assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);
    }

    #[test]
    fn ready_to_promote_prunes_on_late_mismatch() {
        let cfg = ShadowAbConfig {
            min_requests: 4,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();

        for i in 1..=4u64 {
            let h = hash_byte(i as u8);
            runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 500, 64),
                    DriverResponse::clean(0, h, 500, 64),
                )
                .unwrap();
        }
        assert_eq!(runner.state(), ShadowAbState::ReadyToPromote);

        let out = runner
            .mirror_request(
                make_req(5),
                DriverResponse::clean(0, hash_byte(0x01), 500, 64),
                DriverResponse::clean(0, hash_byte(0xFF), 500, 64),
            )
            .unwrap();
        assert!(matches!(out, MirrorOutcome::PrunedMismatch(_)));
        assert_eq!(runner.state(), ShadowAbState::PrunedMismatch);
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));
    }

    #[test]
    fn reset_after_prune_and_graft_new_shadow_promotes_cleanly() {
        let cfg = ShadowAbConfig {
            min_requests: 3,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();

        // First candidate fails with mismatch and is pruned.
        runner.graft_shadow(make_shadow(2, 2, "v2-bad")).unwrap();
        runner
            .mirror_request(
                make_req(1),
                DriverResponse::clean(0, hash_byte(1), 500, 64),
                DriverResponse::clean(0, hash_byte(2), 500, 64),
            )
            .unwrap();
        assert_eq!(runner.state(), ShadowAbState::PrunedMismatch);
        assert_eq!(runner.primary().id, 1);

        // Reset and graft v3 candidate; v3 passes and promotes via hotswap.
        runner.reset_to_inactive().unwrap();
        assert_eq!(runner.state(), ShadowAbState::Inactive);
        runner.graft_shadow(make_shadow(3, 3, "v3-good")).unwrap();

        for i in 1..=3u64 {
            let h = hash_byte(i as u8);
            runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 500, 64),
                    DriverResponse::clean(0, h, 450, 64),
                )
                .unwrap();
        }
        let receipt = runner.promote_shadow().unwrap();
        assert_eq!(receipt.promoted_primary.id, 3);
        assert_eq!(receipt.pruned_old_primary.id, 1);
        assert_eq!(runner.primary().id, 3);
        assert_eq!(runner.pruned_instances().len(), 2); // v2-bad and old primary v1
    }

    #[test]
    fn config_validation_and_invalid_state_transitions() {
        let bad_min = ShadowAbConfig {
            min_requests: 0,
            ..ShadowAbConfig::default()
        };
        assert_eq!(
            ShadowAbRunner::new(make_primary(), bad_min).unwrap_err(),
            ShadowAbError::ZeroMinRequests
        );

        let bad_ratio = ShadowAbConfig {
            max_p99_ratio_bps: 0,
            ..ShadowAbConfig::default()
        };
        assert_eq!(
            ShadowAbRunner::new(make_primary(), bad_ratio).unwrap_err(),
            ShadowAbError::ZeroMaxP99RatioBps
        );

        let mut runner = ShadowAbRunner::new(make_primary(), ShadowAbConfig::default()).unwrap();
        // Cannot mirror or promote while Inactive.
        assert_eq!(
            runner.mirror_request(
                make_req(1),
                DriverResponse::clean(0, hash_byte(0), 10, 0),
                DriverResponse::clean(0, hash_byte(0), 10, 0),
            ),
            Err(ShadowAbError::NotShadowing)
        );
        assert_eq!(runner.promote_shadow(), Err(ShadowAbError::NotReadyToPromote));

        // Duplicate ID rejected.
        assert_eq!(
            runner.graft_shadow(make_shadow(1, 2, "dup-id")),
            Err(ShadowAbError::DuplicateInstanceId)
        );

        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();
        // Cannot graft a second shadow or reset while actively shadowing.
        assert_eq!(
            runner.graft_shadow(make_shadow(3, 3, "v3")),
            Err(ShadowAbError::ShadowAlreadyActive)
        );
        assert_eq!(
            runner.reset_to_inactive(),
            Err(ShadowAbError::CannotResetWhileShadowing)
        );
    }

    #[test]
    fn zero_primary_latency_handling_without_div_by_zero() {
        let cfg = ShadowAbConfig {
            min_requests: 2,
            max_p99_ratio_bps: 11_000,
            policy: ShadowPolicy::DenyExternalSideEffects,
        };
        let mut runner = ShadowAbRunner::new(make_primary(), cfg).unwrap();
        runner.graft_shadow(make_shadow(2, 2, "v2")).unwrap();

        // Both 0us -> exact parity (10_000 bps) -> ReadyToPromote.
        for i in 1..=2u64 {
            let h = hash_byte(i as u8);
            let out = runner
                .mirror_request(
                    make_req(i),
                    DriverResponse::clean(0, h, 0, 16),
                    DriverResponse::clean(0, h, 0, 16),
                )
                .unwrap();
            if i == 2 {
                assert_eq!(out, MirrorOutcome::ReadyToPromote);
            }
        }
        let cmp = runner.latency_comparison();
        assert_eq!(cmp.p99_ratio_bps, BPS_SCALE);
        assert_eq!(cmp.p99_speedup_factor_bps, BPS_SCALE);
        assert_eq!(cmp.p99_delta_bps, 0);
    }
}
