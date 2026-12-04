// SPDX-License-Identifier: GPL-3.0-only
//! Adaptive Poll-Mode & Zero-Copy Scatter-Gather DMA Engine for NVMe and NIC Queues.
//!
//! Pure-Rust `#![no_std]`-compatible (zero `alloc`, pure `core`),
//! `#![forbid(unsafe_code)]`, zero-dependency, integer-only (`+soft-float` safe)
//! implementation of SexOS's high-throughput, low-latency DMA queue engine:
//!
//! - **Adaptive Poll-Mode Controller (`AdaptivePollController`):**
//!   - Hysteresis state machine (`IrqSleep` <-> `HybridCoalesce` <-> `BusyPoll`)
//!     driven by observed IOPS/packet rate (`events_per_ms`), queue depth, and
//!     idle streak microseconds.
//!   - Escalates to zero-interrupt `BusyPoll` under burst load, drops cleanly
//!     back to `IrqSleep` with explicit IRQ re-arming during idle to save power,
//!     and enforces anti-flap dwell hysteresis to prevent mode oscillation.
//! - **Zero-Copy Scatter-Gather List Validator (`ScatterGatherList`):**
//!   - Bounded up to 64 `SglSegment { phys_addr: u64, len: u32, flags: u32 }`
//!     entries with zero heap allocation.
//!   - Enforces non-zero `phys_addr`, non-zero `len`, optional 4 KiB
//!     page-boundary alignment, overflow-free `phys_addr + len`, total transfer
//!     byte cap, and pairwise physical non-overlap for writable DMA targets.
//! - **Coalesced Doorbell & Quiesce-Safe DMA Queue Pair (`DmaQueuePair`):**
//!   - Tracks submitted vs. completed descriptors across bounded NVMe/NIC queues.
//!   - Coalesces MMIO doorbell writes with `doorbell_writes_saved` telemetry.
//!   - Supports clean quiesce drain (`Active` -> `Quiescing` -> `Quiesced`) with
//!     immediate pending-doorbell flush and post-hotswap resume for live server
//!     hotswap integration.

#![forbid(unsafe_code)]

/// Maximum number of segments permitted in a single [`ScatterGatherList`].
pub const MAX_SGL_SEGMENTS: usize = 64;

/// Standard 4 KiB DMA page size in bytes.
pub const DMA_PAGE_SIZE: u64 = 4096;

/// Mask for checking 4 KiB page-boundary alignment.
pub const DMA_PAGE_MASK: u64 = DMA_PAGE_SIZE - 1;

/// Maximum descriptor capacity of a [`DmaQueuePair`].
pub const MAX_DMA_QUEUE_CAPACITY: usize = 256;

/// Default maximum total transfer size per SGL (4 MiB).
pub const DEFAULT_MAX_SGL_BYTES: u64 = 4 * 1024 * 1024;

/// SGL segment flag: no special attributes (read-only host buffer).
pub const SGL_FLAG_NONE: u32 = 0;

/// SGL segment flag: device writes into this host physical buffer (DMA_FROM_DEVICE).
pub const SGL_FLAG_WRITABLE: u32 = 1 << 0;

/// SGL segment flag: marks the terminal segment in a scatter-gather chain.
pub const SGL_FLAG_LAST: u32 = 1 << 1;

/// SGL segment flag: segment is backed by a pinned zero-copy IPC/user page.
pub const SGL_FLAG_ZERO_COPY: u32 = 1 << 2;

/// SGL segment flag: hardware metadata/chain descriptor hint.
pub const SGL_FLAG_CHAIN: u32 = 1 << 3;

// ============================================================================
// Adaptive Poll-Mode Controller
// ============================================================================

/// Operating mode of the adaptive poll-mode controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollMode {
    /// Interrupts armed; queue consumer sleeps until hardware IRQ wakes it.
    IrqSleep,
    /// Interrupt-coalesced hybrid polling (NAPI-style bounded poll budget).
    HybridCoalesce,
    /// Zero-interrupt tight polling for minimum tail latency under burst load.
    BusyPoll,
}

/// Configuration validation errors for [`AdaptivePollConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollConfigError {
    /// `hybrid_enter_events_per_ms` must be >= 1 and <= `busy_enter_events_per_ms`.
    InvalidEventThresholds,
    /// `busy_exit_events_per_ms` must be <= `busy_enter_events_per_ms`.
    InvalidBusyExitRate,
    /// `hybrid_enter_queue_depth` must be >= 1 and <= `busy_enter_queue_depth`.
    InvalidQueueDepthThresholds,
    /// `busy_exit_idle_us` must be <= `hybrid_exit_idle_us` and both > 0.
    InvalidIdleThresholds,
    /// Poll budgets must be non-zero and `hybrid_poll_budget <= busy_poll_budget`.
    InvalidPollBudgets,
}

/// Tunable thresholds and hysteresis parameters for [`AdaptivePollController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptivePollConfig {
    /// Observed `events_per_ms` at or above which `IrqSleep` escalates to `HybridCoalesce`.
    pub hybrid_enter_events_per_ms: u32,
    /// Observed queue depth at or above which `IrqSleep` escalates to `HybridCoalesce`.
    pub hybrid_enter_queue_depth: u32,
    /// Observed `events_per_ms` at or above which controller escalates to `BusyPoll`.
    pub busy_enter_events_per_ms: u32,
    /// Observed queue depth at or above which controller escalates to `BusyPoll`.
    pub busy_enter_queue_depth: u32,
    /// Hysteresis drop threshold: `BusyPoll` may step down when rate <= this value.
    pub busy_exit_events_per_ms: u32,
    /// Idle streak (microseconds) to step down from `BusyPoll` to `HybridCoalesce`.
    pub busy_exit_idle_us: u64,
    /// Idle streak (microseconds) to drop to `IrqSleep` and re-arm IRQs.
    pub hybrid_exit_idle_us: u64,
    /// Minimum dwell time (microseconds) in a mode before another transition is allowed.
    pub min_dwell_us: u64,
    /// Maximum descriptors polled per iteration in `HybridCoalesce`.
    pub hybrid_poll_budget: u16,
    /// Maximum descriptors polled per iteration in `BusyPoll`.
    pub busy_poll_budget: u16,
    /// Interrupt coalescing timer (microseconds) programmed in `HybridCoalesce`.
    pub coalesce_irq_us: u32,
    /// If true, a heavy burst while in `IrqSleep` jumps straight to `BusyPoll`.
    pub allow_direct_burst_jump: bool,
}

impl AdaptivePollConfig {
    /// Sensible default profile tuned for NVMe I/O submission/completion queues.
    pub const fn nvme_default() -> Self {
        Self {
            hybrid_enter_events_per_ms: 4,
            hybrid_enter_queue_depth: 4,
            busy_enter_events_per_ms: 32,
            busy_enter_queue_depth: 16,
            busy_exit_events_per_ms: 12,
            busy_exit_idle_us: 200,
            hybrid_exit_idle_us: 1_000,
            min_dwell_us: 250,
            hybrid_poll_budget: 32,
            busy_poll_budget: 128,
            coalesce_irq_us: 50,
            allow_direct_burst_jump: false,
        }
    }

    /// Sensible default profile tuned for high-rate NIC RX/TX queues.
    pub const fn nic_default() -> Self {
        Self {
            hybrid_enter_events_per_ms: 8,
            hybrid_enter_queue_depth: 8,
            busy_enter_events_per_ms: 64,
            busy_enter_queue_depth: 32,
            busy_exit_events_per_ms: 20,
            busy_exit_idle_us: 150,
            hybrid_exit_idle_us: 800,
            min_dwell_us: 200,
            hybrid_poll_budget: 64,
            busy_poll_budget: 256,
            coalesce_irq_us: 25,
            allow_direct_burst_jump: true,
        }
    }

    /// Validates that all thresholds and hysteresis invariants are well-ordered.
    pub const fn validate(&self) -> Result<(), PollConfigError> {
        if self.hybrid_enter_events_per_ms == 0
            || self.hybrid_enter_events_per_ms > self.busy_enter_events_per_ms
        {
            return Err(PollConfigError::InvalidEventThresholds);
        }
        if self.busy_exit_events_per_ms > self.busy_enter_events_per_ms {
            return Err(PollConfigError::InvalidBusyExitRate);
        }
        if self.hybrid_enter_queue_depth == 0
            || self.hybrid_enter_queue_depth > self.busy_enter_queue_depth
        {
            return Err(PollConfigError::InvalidQueueDepthThresholds);
        }
        if self.busy_exit_idle_us == 0
            || self.hybrid_exit_idle_us == 0
            || self.busy_exit_idle_us > self.hybrid_exit_idle_us
        {
            return Err(PollConfigError::InvalidIdleThresholds);
        }
        if self.hybrid_poll_budget == 0
            || self.busy_poll_budget == 0
            || self.hybrid_poll_budget > self.busy_poll_budget
        {
            return Err(PollConfigError::InvalidPollBudgets);
        }
        Ok(())
    }
}

impl Default for AdaptivePollConfig {
    fn default() -> Self {
        Self::nvme_default()
    }
}

/// Telemetry observation fed into [`AdaptivePollController::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollTelemetrySample {
    /// Observed completion/packet rate in events per millisecond.
    pub events_per_ms: u32,
    /// Current in-flight descriptor depth of the queue pair.
    pub queue_depth: u32,
    /// Continuous idle duration (microseconds) with no observed completions.
    pub idle_streak_us: u64,
    /// Elapsed time (microseconds) since the previous controller update.
    pub dt_us: u64,
}

/// Actionable decision emitted by [`AdaptivePollController::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollDecision {
    /// Active poll mode after applying this sample.
    pub mode: PollMode,
    /// Poll mode prior to this sample.
    pub previous_mode: PollMode,
    /// True if `mode != previous_mode`.
    pub transitioned: bool,
    /// True if hardware interrupts should be armed in `mode`.
    pub irq_armed: bool,
    /// True if the driver must issue an explicit IRQ re-arm write now.
    pub rearm_irq_now: bool,
    /// True if the driver must mask/suppress hardware IRQs now (entering `BusyPoll`).
    pub mask_irq_now: bool,
    /// Per-iteration descriptor polling budget (0 in `IrqSleep`).
    pub poll_budget: u16,
    /// True if a desired transition was blocked by `min_dwell_us` anti-flap hysteresis.
    pub flap_suppressed: bool,
}

/// Cumulative telemetry counters for [`AdaptivePollController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdaptivePollStats {
    pub transitions_to_irq_sleep: u64,
    pub transitions_to_hybrid: u64,
    pub transitions_to_busy_poll: u64,
    pub irq_rearms: u64,
    pub irq_masks: u64,
    pub suppressed_flaps: u64,
    pub time_in_irq_sleep_us: u64,
    pub time_in_hybrid_us: u64,
    pub time_in_busy_poll_us: u64,
    pub peak_events_per_ms: u32,
    pub peak_queue_depth: u32,
}

/// Hysteresis state machine switching a queue between `IrqSleep`, `HybridCoalesce`,
/// and zero-interrupt `BusyPoll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptivePollController {
    config: AdaptivePollConfig,
    mode: PollMode,
    irq_armed: bool,
    time_in_mode_us: u64,
    stats: AdaptivePollStats,
}

impl AdaptivePollController {
    /// Creates a new controller starting in `IrqSleep` with interrupts armed.
    pub const fn new(config: AdaptivePollConfig) -> Result<Self, PollConfigError> {
        match config.validate() {
            Ok(()) => Ok(Self {
                config,
                mode: PollMode::IrqSleep,
                irq_armed: true,
                time_in_mode_us: 0,
                stats: AdaptivePollStats {
                    transitions_to_irq_sleep: 0,
                    transitions_to_hybrid: 0,
                    transitions_to_busy_poll: 0,
                    irq_rearms: 0,
                    irq_masks: 0,
                    suppressed_flaps: 0,
                    time_in_irq_sleep_us: 0,
                    time_in_hybrid_us: 0,
                    time_in_busy_poll_us: 0,
                    peak_events_per_ms: 0,
                    peak_queue_depth: 0,
                },
            }),
            Err(e) => Err(e),
        }
    }

    /// Returns the current operating [`PollMode`].
    pub const fn mode(&self) -> PollMode {
        self.mode
    }

    /// Returns whether hardware interrupts are currently armed.
    pub const fn irq_armed(&self) -> bool {
        self.irq_armed
    }

    /// Returns how many microseconds have elapsed in the current mode.
    pub const fn time_in_mode_us(&self) -> u64 {
        self.time_in_mode_us
    }

    /// Returns the active configuration.
    pub const fn config(&self) -> &AdaptivePollConfig {
        &self.config
    }

    /// Returns cumulative controller statistics.
    pub const fn stats(&self) -> &AdaptivePollStats {
        &self.stats
    }

    /// Returns the descriptor poll budget for a given mode.
    const fn budget_for_mode(&self, mode: PollMode) -> u16 {
        match mode {
            PollMode::IrqSleep => 0,
            PollMode::HybridCoalesce => self.config.hybrid_poll_budget,
            PollMode::BusyPoll => self.config.busy_poll_budget,
        }
    }

    /// Computes the desired next mode from the current mode and telemetry sample.
    fn desired_mode(&self, sample: &PollTelemetrySample) -> PollMode {
        let busy_load = sample.events_per_ms >= self.config.busy_enter_events_per_ms
            || sample.queue_depth >= self.config.busy_enter_queue_depth;
        let hybrid_load = sample.events_per_ms >= self.config.hybrid_enter_events_per_ms
            || sample.queue_depth >= self.config.hybrid_enter_queue_depth;

        match self.mode {
            PollMode::IrqSleep => {
                if busy_load && self.config.allow_direct_burst_jump {
                    PollMode::BusyPoll
                } else if busy_load || hybrid_load {
                    PollMode::HybridCoalesce
                } else {
                    PollMode::IrqSleep
                }
            }
            PollMode::HybridCoalesce => {
                if busy_load {
                    PollMode::BusyPoll
                } else if sample.idle_streak_us >= self.config.hybrid_exit_idle_us
                    && sample.queue_depth == 0
                    && sample.events_per_ms < self.config.hybrid_enter_events_per_ms
                {
                    PollMode::IrqSleep
                } else {
                    PollMode::HybridCoalesce
                }
            }
            PollMode::BusyPoll => {
                if sample.idle_streak_us >= self.config.hybrid_exit_idle_us
                    && sample.queue_depth == 0
                    && sample.events_per_ms == 0
                {
                    PollMode::IrqSleep
                } else if (sample.idle_streak_us >= self.config.busy_exit_idle_us
                    && sample.queue_depth == 0)
                    || (sample.events_per_ms <= self.config.busy_exit_events_per_ms
                        && sample.queue_depth < self.config.hybrid_enter_queue_depth)
                {
                    PollMode::HybridCoalesce
                } else {
                    PollMode::BusyPoll
                }
            }
        }
    }

    /// Evaluates a new telemetry sample and returns the resulting [`PollDecision`].
    pub fn update(&mut self, sample: PollTelemetrySample) -> PollDecision {
        // Account elapsed time in the current mode before deciding transitions.
        self.time_in_mode_us = self.time_in_mode_us.saturating_add(sample.dt_us);
        match self.mode {
            PollMode::IrqSleep => {
                self.stats.time_in_irq_sleep_us =
                    self.stats.time_in_irq_sleep_us.saturating_add(sample.dt_us);
            }
            PollMode::HybridCoalesce => {
                self.stats.time_in_hybrid_us =
                    self.stats.time_in_hybrid_us.saturating_add(sample.dt_us);
            }
            PollMode::BusyPoll => {
                self.stats.time_in_busy_poll_us =
                    self.stats.time_in_busy_poll_us.saturating_add(sample.dt_us);
            }
        }

        if sample.events_per_ms > self.stats.peak_events_per_ms {
            self.stats.peak_events_per_ms = sample.events_per_ms;
        }
        if sample.queue_depth > self.stats.peak_queue_depth {
            self.stats.peak_queue_depth = sample.queue_depth;
        }

        let previous_mode = self.mode;
        let target = self.desired_mode(&sample);

        if target == previous_mode {
            return PollDecision {
                mode: self.mode,
                previous_mode,
                transitioned: false,
                irq_armed: self.irq_armed,
                rearm_irq_now: false,
                mask_irq_now: false,
                poll_budget: self.budget_for_mode(self.mode),
                flap_suppressed: false,
            };
        }

        // Anti-flap dwell hysteresis: block transitions until min_dwell_us has elapsed.
        if self.time_in_mode_us < self.config.min_dwell_us {
            self.stats.suppressed_flaps = self.stats.suppressed_flaps.saturating_add(1);
            return PollDecision {
                mode: self.mode,
                previous_mode,
                transitioned: false,
                irq_armed: self.irq_armed,
                rearm_irq_now: false,
                mask_irq_now: false,
                poll_budget: self.budget_for_mode(self.mode),
                flap_suppressed: true,
            };
        }

        self.apply_transition(target)
    }

    /// Forces an immediate transition to `IrqSleep` with IRQ re-arming (e.g., during
    /// live server hotswap quiesce or power-down), bypassing dwell hysteresis.
    pub fn force_irq_sleep(&mut self) -> PollDecision {
        if self.mode == PollMode::IrqSleep {
            let rearm = !self.irq_armed;
            self.irq_armed = true;
            if rearm {
                self.stats.irq_rearms = self.stats.irq_rearms.saturating_add(1);
            }
            return PollDecision {
                mode: PollMode::IrqSleep,
                previous_mode: PollMode::IrqSleep,
                transitioned: false,
                irq_armed: true,
                rearm_irq_now: rearm,
                mask_irq_now: false,
                poll_budget: 0,
                flap_suppressed: false,
            };
        }
        self.apply_transition(PollMode::IrqSleep)
    }

    fn apply_transition(&mut self, target: PollMode) -> PollDecision {
        let previous_mode = self.mode;
        self.mode = target;
        self.time_in_mode_us = 0;

        let new_irq_armed = !matches!(target, PollMode::BusyPoll);
        let mask_irq_now =
            !matches!(previous_mode, PollMode::BusyPoll) && matches!(target, PollMode::BusyPoll);
        // Re-arm IRQs whenever leaving BusyPoll OR whenever entering IrqSleep so
        // the hardware interrupt line is guaranteed live before halting.
        let rearm_irq_now = (matches!(previous_mode, PollMode::BusyPoll) && new_irq_armed)
            || (!matches!(previous_mode, PollMode::IrqSleep)
                && matches!(target, PollMode::IrqSleep));

        self.irq_armed = new_irq_armed;

        match target {
            PollMode::IrqSleep => {
                self.stats.transitions_to_irq_sleep =
                    self.stats.transitions_to_irq_sleep.saturating_add(1);
            }
            PollMode::HybridCoalesce => {
                self.stats.transitions_to_hybrid =
                    self.stats.transitions_to_hybrid.saturating_add(1);
            }
            PollMode::BusyPoll => {
                self.stats.transitions_to_busy_poll =
                    self.stats.transitions_to_busy_poll.saturating_add(1);
            }
        }
        if mask_irq_now {
            self.stats.irq_masks = self.stats.irq_masks.saturating_add(1);
        }
        if rearm_irq_now {
            self.stats.irq_rearms = self.stats.irq_rearms.saturating_add(1);
        }

        PollDecision {
            mode: self.mode,
            previous_mode,
            transitioned: true,
            irq_armed: self.irq_armed,
            rearm_irq_now,
            mask_irq_now,
            poll_budget: self.budget_for_mode(self.mode),
            flap_suppressed: false,
        }
    }
}

// ============================================================================
// Zero-Copy Scatter-Gather List (SGL) Validator
// ============================================================================

/// Single physical scatter-gather DMA descriptor segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SglSegment {
    /// Physical base address of the DMA buffer.
    pub phys_addr: u64,
    /// Length of the buffer in bytes.
    pub len: u32,
    /// Bitmask of `SGL_FLAG_*` attributes.
    pub flags: u32,
}

impl SglSegment {
    /// Sentinel empty segment used for fixed-array initialization.
    pub const EMPTY: Self = Self {
        phys_addr: 0,
        len: 0,
        flags: SGL_FLAG_NONE,
    };

    /// Creates a new scatter-gather segment.
    pub const fn new(phys_addr: u64, len: u32, flags: u32) -> Self {
        Self {
            phys_addr,
            len,
            flags,
        }
    }

    /// Returns true if this segment is marked writable by the device.
    pub const fn is_writable(&self) -> bool {
        (self.flags & SGL_FLAG_WRITABLE) != 0
    }

    /// Returns the exclusive physical end address `phys_addr + len`, or `None` on overflow.
    pub const fn checked_end(&self) -> Option<u64> {
        self.phys_addr.checked_add(self.len as u64)
    }
}

/// Validation policy applied to a [`ScatterGatherList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SglValidationPolicy {
    /// If true, every segment's `phys_addr` must be 4 KiB page-boundary aligned.
    pub require_page_alignment: bool,
    /// Maximum cumulative transfer length in bytes across all segments.
    pub max_total_bytes: u64,
    /// Maximum allowed number of segments (must be `1..=MAX_SGL_SEGMENTS`).
    pub max_segments: usize,
    /// If true, treat all segments as writable DMA targets (DMA_FROM_DEVICE) and
    /// enforce pairwise physical non-overlap across the entire list.
    pub target_writable: bool,
}

impl SglValidationPolicy {
    /// Policy for NVMe 4 KiB page-aligned DMA transfers.
    pub const fn nvme_page_aligned(target_writable: bool) -> Self {
        Self {
            require_page_alignment: true,
            max_total_bytes: DEFAULT_MAX_SGL_BYTES,
            max_segments: MAX_SGL_SEGMENTS,
            target_writable,
        }
    }

    /// Policy for NIC zero-copy packet buffers (sub-page packet offsets permitted).
    pub const fn nic_zero_copy(target_writable: bool) -> Self {
        Self {
            require_page_alignment: false,
            max_total_bytes: 65_536,
            max_segments: 16,
            target_writable,
        }
    }
}

impl Default for SglValidationPolicy {
    fn default() -> Self {
        Self::nvme_page_aligned(false)
    }
}

/// Validation errors returned by [`ScatterGatherList`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SglError {
    /// The validation policy itself is malformed (e.g., `max_segments == 0` or `> 64`).
    InvalidPolicy,
    /// An SGL must contain at least one segment.
    EmptyList,
    /// Segment count exceeds the configured or hardware limit (64).
    TooManySegments { count: usize, max: usize },
    /// A segment has a null physical address (`phys_addr == 0`).
    ZeroPhysAddr { index: usize },
    /// A segment has a zero byte length (`len == 0`).
    ZeroLength { index: usize },
    /// `phys_addr + len` overflows `u64`.
    AddressOverflow {
        index: usize,
        phys_addr: u64,
        len: u32,
    },
    /// Segment `phys_addr` violates required 4 KiB page-boundary alignment.
    UnalignedPhysAddr {
        index: usize,
        phys_addr: u64,
        required_align: u64,
    },
    /// Cumulative byte count across segments overflows `u64`.
    TotalBytesOverflow,
    /// Cumulative byte count exceeds `max_total_bytes`.
    TotalBytesExceeded {
        total_bytes: u64,
        max_total_bytes: u64,
    },
    /// Two segments overlap in physical memory and at least one is a writable DMA target.
    WritableOverlap {
        first_index: usize,
        second_index: usize,
    },
    /// `SGL_FLAG_LAST` was set on a segment that is not the final entry.
    InvalidLastFlag { index: usize },
}

/// Summary returned upon successful [`ScatterGatherList::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedSglSummary {
    pub segment_count: usize,
    pub total_bytes: u64,
    pub writable_segments: usize,
    pub all_page_aligned: bool,
}

/// Bounded zero-allocation scatter-gather list holding up to [`MAX_SGL_SEGMENTS`] (64) segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScatterGatherList {
    segments: [SglSegment; MAX_SGL_SEGMENTS],
    len: usize,
}

impl ScatterGatherList {
    /// Creates an empty scatter-gather list.
    pub const fn new() -> Self {
        Self {
            segments: [SglSegment::EMPTY; MAX_SGL_SEGMENTS],
            len: 0,
        }
    }

    /// Constructs a [`ScatterGatherList`] from a slice of segments (up to 64).
    pub fn from_slice(src: &[SglSegment]) -> Result<Self, SglError> {
        if src.len() > MAX_SGL_SEGMENTS {
            return Err(SglError::TooManySegments {
                count: src.len(),
                max: MAX_SGL_SEGMENTS,
            });
        }
        let mut list = Self::new();
        let mut i = 0;
        while i < src.len() {
            list.segments[i] = src[i];
            i += 1;
        }
        list.len = src.len();
        Ok(list)
    }

    /// Appends a segment to the list.
    pub fn push(&mut self, seg: SglSegment) -> Result<(), SglError> {
        if self.len >= MAX_SGL_SEGMENTS {
            return Err(SglError::TooManySegments {
                count: self.len + 1,
                max: MAX_SGL_SEGMENTS,
            });
        }
        self.segments[self.len] = seg;
        self.len += 1;
        Ok(())
    }

    /// Returns the active segments as a slice.
    pub fn as_slice(&self) -> &[SglSegment] {
        &self.segments[..self.len]
    }

    /// Returns the number of segments currently stored.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns true if the list has zero segments.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Validates all segments against `policy`:
    /// - non-empty and within `policy.max_segments <= 64`
    /// - non-zero `phys_addr` and non-zero `len`
    /// - optional 4 KiB page-boundary alignment
    /// - overflow-free `phys_addr + len`
    /// - cumulative transfer cap (`max_total_bytes`)
    /// - valid `SGL_FLAG_LAST` placement
    /// - pairwise physical non-overlap whenever either segment is a writable DMA target
    pub fn validate(&self, policy: &SglValidationPolicy) -> Result<ValidatedSglSummary, SglError> {
        if policy.max_segments == 0
            || policy.max_segments > MAX_SGL_SEGMENTS
            || policy.max_total_bytes == 0
        {
            return Err(SglError::InvalidPolicy);
        }
        if self.len == 0 {
            return Err(SglError::EmptyList);
        }
        if self.len > policy.max_segments {
            return Err(SglError::TooManySegments {
                count: self.len,
                max: policy.max_segments,
            });
        }

        let mut total_bytes: u64 = 0;
        let mut writable_segments: usize = 0;
        let mut all_page_aligned = true;

        // Precompute validated [start, end) ranges on the stack for O(n^2) pairwise checks (n <= 64).
        let mut ends = [0u64; MAX_SGL_SEGMENTS];

        let mut i = 0;
        while i < self.len {
            let seg = self.segments[i];

            if seg.phys_addr == 0 {
                return Err(SglError::ZeroPhysAddr { index: i });
            }
            if seg.len == 0 {
                return Err(SglError::ZeroLength { index: i });
            }
            if (seg.flags & SGL_FLAG_LAST) != 0 && i + 1 != self.len {
                return Err(SglError::InvalidLastFlag { index: i });
            }

            let aligned = (seg.phys_addr & DMA_PAGE_MASK) == 0;
            if !aligned {
                all_page_aligned = false;
                if policy.require_page_alignment {
                    return Err(SglError::UnalignedPhysAddr {
                        index: i,
                        phys_addr: seg.phys_addr,
                        required_align: DMA_PAGE_SIZE,
                    });
                }
            }

            let end = match seg.checked_end() {
                Some(e) => e,
                None => {
                    return Err(SglError::AddressOverflow {
                        index: i,
                        phys_addr: seg.phys_addr,
                        len: seg.len,
                    });
                }
            };
            ends[i] = end;

            total_bytes = match total_bytes.checked_add(seg.len as u64) {
                Some(sum) => sum,
                None => return Err(SglError::TotalBytesOverflow),
            };
            if total_bytes > policy.max_total_bytes {
                return Err(SglError::TotalBytesExceeded {
                    total_bytes,
                    max_total_bytes: policy.max_total_bytes,
                });
            }

            if policy.target_writable || seg.is_writable() {
                writable_segments += 1;
            }

            i += 1;
        }

        // Pairwise physical non-overlap check for writable DMA targets.
        let mut a = 0;
        while a < self.len {
            let seg_a = self.segments[a];
            let start_a = seg_a.phys_addr;
            let end_a = ends[a];
            let writable_a = policy.target_writable || seg_a.is_writable();

            let mut b = a + 1;
            while b < self.len {
                let seg_b = self.segments[b];
                let writable_b = policy.target_writable || seg_b.is_writable();

                if writable_a || writable_b {
                    let start_b = seg_b.phys_addr;
                    let end_b = ends[b];
                    // Half-open ranges [start_a, end_a) and [start_b, end_b) overlap iff
                    // start_a < end_b && start_b < end_a.
                    if start_a < end_b && start_b < end_a {
                        return Err(SglError::WritableOverlap {
                            first_index: a,
                            second_index: b,
                        });
                    }
                }
                b += 1;
            }
            a += 1;
        }

        Ok(ValidatedSglSummary {
            segment_count: self.len,
            total_bytes,
            writable_segments,
            all_page_aligned,
        })
    }
}

impl Default for ScatterGatherList {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// DMA Queue Pair with Coalesced Doorbell Batching & Hotswap Quiesce Drain
// ============================================================================

/// Hardware queue class managed by [`DmaQueuePair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueKind {
    NvmeIo,
    NicRx,
    NicTx,
}

/// DMA transfer direction for a submitted descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaDirection {
    /// Host RAM -> Device (NVMe Write / NIC TX).
    HostToDevice,
    /// Device -> Host RAM (NVMe Read / NIC RX; writable DMA target).
    DeviceToHost,
}

/// Lifecycle state of a [`DmaQueuePair`] for live server hotswap integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueState {
    /// Normal operation: accepts submissions and completions.
    Active,
    /// Draining in-flight descriptors before live server hotswap; rejects new submissions.
    Quiescing,
    /// Fully drained (`inflight == 0`, `pending_doorbell == 0`); safe to hand off or replace.
    Quiesced,
}

/// Configuration for a [`DmaQueuePair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaQueueConfig {
    pub queue_id: u16,
    pub kind: QueueKind,
    /// Maximum simultaneous in-flight descriptors (`1..=MAX_DMA_QUEUE_CAPACITY`).
    pub capacity: usize,
    /// Number of queued submissions before an automatic MMIO doorbell write is issued.
    pub doorbell_batch_threshold: u16,
    /// Base SGL validation policy enforced on every submission.
    pub sgl_policy: SglValidationPolicy,
}

impl DmaQueueConfig {
    /// Validates the queue configuration.
    pub const fn validate(&self) -> Result<(), DmaQueueError> {
        if self.capacity == 0 || self.capacity > MAX_DMA_QUEUE_CAPACITY {
            return Err(DmaQueueError::InvalidConfig);
        }
        if self.doorbell_batch_threshold == 0
            || (self.doorbell_batch_threshold as usize) > self.capacity
        {
            return Err(DmaQueueError::InvalidConfig);
        }
        if self.sgl_policy.max_segments == 0
            || self.sgl_policy.max_segments > MAX_SGL_SEGMENTS
            || self.sgl_policy.max_total_bytes == 0
        {
            return Err(DmaQueueError::InvalidConfig);
        }
        Ok(())
    }
}

/// Errors returned by [`DmaQueuePair`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaQueueError {
    InvalidConfig,
    InvalidSgl(SglError),
    QueueFull { inflight: usize, capacity: usize },
    DuplicateTag { tag: u32 },
    UnknownTag { tag: u32 },
    QueueQuiescing,
    QueueQuiesced,
    NotQuiesced,
}

/// Record of an in-flight DMA submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaDescriptor {
    pub tag: u32,
    pub direction: DmaDirection,
    pub segment_count: u8,
    pub total_bytes: u64,
    pub submitted_at_us: u64,
}

/// Hardware completion entry matched against an in-flight [`DmaDescriptor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaCompletion {
    pub tag: u32,
    /// Device status code (`0` = success, non-zero = hardware/media error).
    pub status: u16,
    pub bytes_transferred: u64,
    pub completed_at_us: u64,
}

/// Result returned by [`DmaQueuePair::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmitOutcome {
    pub tag: u32,
    /// True if this submission triggered a coalesced MMIO doorbell write.
    pub doorbell_rung: bool,
    /// Current number of in-flight descriptors after this submission.
    pub inflight: usize,
    /// Current un-rung submissions waiting for the next doorbell write.
    pub pending_doorbell: u16,
}

/// Snapshot returned by [`DmaQueuePair::begin_quiesce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuiesceStatus {
    pub state: QueueState,
    pub inflight_remaining: usize,
    pub flushed_doorbell: bool,
}

/// Cumulative telemetry counters for [`DmaQueuePair`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DmaQueueStats {
    pub submitted_total: u64,
    pub completed_total: u64,
    pub failed_completions: u64,
    pub bytes_submitted: u64,
    pub bytes_completed: u64,
    pub doorbell_writes: u64,
    pub doorbell_writes_saved: u64,
    pub quiesce_rejections: u64,
    pub peak_inflight: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InflightSlot {
    occupied: bool,
    desc: DmaDescriptor,
}

impl InflightSlot {
    const EMPTY: Self = Self {
        occupied: false,
        desc: DmaDescriptor {
            tag: 0,
            direction: DmaDirection::HostToDevice,
            segment_count: 0,
            total_bytes: 0,
            submitted_at_us: 0,
        },
    };
}

/// Bounded NVMe/NIC submission+completion queue pair with SGL validation,
/// coalesced doorbell batching, and live-hotswap quiesce drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaQueuePair {
    config: DmaQueueConfig,
    state: QueueState,
    slots: [InflightSlot; MAX_DMA_QUEUE_CAPACITY],
    inflight_count: usize,
    pending_doorbell: u16,
    stats: DmaQueueStats,
}

impl DmaQueuePair {
    /// Creates a new active [`DmaQueuePair`].
    pub const fn new(config: DmaQueueConfig) -> Result<Self, DmaQueueError> {
        match config.validate() {
            Ok(()) => Ok(Self {
                config,
                state: QueueState::Active,
                slots: [InflightSlot::EMPTY; MAX_DMA_QUEUE_CAPACITY],
                inflight_count: 0,
                pending_doorbell: 0,
                stats: DmaQueueStats {
                    submitted_total: 0,
                    completed_total: 0,
                    failed_completions: 0,
                    bytes_submitted: 0,
                    bytes_completed: 0,
                    doorbell_writes: 0,
                    doorbell_writes_saved: 0,
                    quiesce_rejections: 0,
                    peak_inflight: 0,
                },
            }),
            Err(e) => Err(e),
        }
    }

    /// Returns the queue configuration.
    pub const fn config(&self) -> &DmaQueueConfig {
        &self.config
    }

    /// Returns the current lifecycle state.
    pub const fn state(&self) -> QueueState {
        self.state
    }

    /// Returns the number of descriptors currently in flight.
    pub const fn inflight_count(&self) -> usize {
        self.inflight_count
    }

    /// Returns the number of submitted descriptors not yet flushed via a doorbell write.
    pub const fn pending_doorbell(&self) -> u16 {
        self.pending_doorbell
    }

    /// Returns true when the queue has completely drained and entered [`QueueState::Quiesced`].
    pub const fn is_quiesced(&self) -> bool {
        matches!(self.state, QueueState::Quiesced)
    }

    /// Returns cumulative queue statistics.
    pub const fn stats(&self) -> &DmaQueueStats {
        &self.stats
    }

    /// Validates `sgl` and enqueues a DMA descriptor, batching the MMIO doorbell write
    /// until `doorbell_batch_threshold` submissions accumulate (or `flush_doorbell` is called).
    pub fn submit(
        &mut self,
        tag: u32,
        sgl: &ScatterGatherList,
        direction: DmaDirection,
        now_us: u64,
    ) -> Result<SubmitOutcome, DmaQueueError> {
        match self.state {
            QueueState::Active => {}
            QueueState::Quiescing => {
                self.stats.quiesce_rejections = self.stats.quiesce_rejections.saturating_add(1);
                return Err(DmaQueueError::QueueQuiescing);
            }
            QueueState::Quiesced => {
                self.stats.quiesce_rejections = self.stats.quiesce_rejections.saturating_add(1);
                return Err(DmaQueueError::QueueQuiesced);
            }
        }

        if self.inflight_count >= self.config.capacity {
            return Err(DmaQueueError::QueueFull {
                inflight: self.inflight_count,
                capacity: self.config.capacity,
            });
        }

        // Enforce writable non-overlap automatically for DeviceToHost transfers.
        let mut effective_policy = self.config.sgl_policy;
        if matches!(direction, DmaDirection::DeviceToHost) {
            effective_policy.target_writable = true;
        }
        let summary = sgl
            .validate(&effective_policy)
            .map_err(DmaQueueError::InvalidSgl)?;

        // Check for duplicate in-flight tag and locate the first free slot.
        let mut free_idx: Option<usize> = None;
        let mut i = 0;
        while i < self.config.capacity {
            if self.slots[i].occupied {
                if self.slots[i].desc.tag == tag {
                    return Err(DmaQueueError::DuplicateTag { tag });
                }
            } else if free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }

        let idx = match free_idx {
            Some(idx) => idx,
            None => {
                return Err(DmaQueueError::QueueFull {
                    inflight: self.inflight_count,
                    capacity: self.config.capacity,
                });
            }
        };

        self.slots[idx] = InflightSlot {
            occupied: true,
            desc: DmaDescriptor {
                tag,
                direction,
                segment_count: summary.segment_count as u8,
                total_bytes: summary.total_bytes,
                submitted_at_us: now_us,
            },
        };
        self.inflight_count += 1;
        self.pending_doorbell = self.pending_doorbell.saturating_add(1);

        self.stats.submitted_total = self.stats.submitted_total.saturating_add(1);
        self.stats.bytes_submitted = self
            .stats
            .bytes_submitted
            .saturating_add(summary.total_bytes);
        if self.inflight_count > self.stats.peak_inflight {
            self.stats.peak_inflight = self.inflight_count;
        }

        let doorbell_rung = if self.pending_doorbell >= self.config.doorbell_batch_threshold {
            self.flush_doorbell()
        } else {
            false
        };

        Ok(SubmitOutcome {
            tag,
            doorbell_rung,
            inflight: self.inflight_count,
            pending_doorbell: self.pending_doorbell,
        })
    }

    /// Flushes all pending un-rung submissions with a single coalesced MMIO doorbell write.
    /// Returns `true` if a doorbell write was issued, `false` if nothing was pending.
    pub fn flush_doorbell(&mut self) -> bool {
        if self.pending_doorbell == 0 {
            return false;
        }
        let batch = self.pending_doorbell as u64;
        self.stats.doorbell_writes = self.stats.doorbell_writes.saturating_add(1);
        self.stats.doorbell_writes_saved = self
            .stats
            .doorbell_writes_saved
            .saturating_add(batch.saturating_sub(1));
        self.pending_doorbell = 0;
        true
    }

    /// Records a hardware completion for an in-flight descriptor.
    /// If the queue is in [`QueueState::Quiescing`] and the final in-flight descriptor
    /// completes, the queue automatically transitions to [`QueueState::Quiesced`].
    pub fn complete(&mut self, completion: DmaCompletion) -> Result<DmaDescriptor, DmaQueueError> {
        let mut i = 0;
        while i < self.config.capacity {
            if self.slots[i].occupied && self.slots[i].desc.tag == completion.tag {
                let desc = self.slots[i].desc;
                self.slots[i] = InflightSlot::EMPTY;
                self.inflight_count -= 1;

                self.stats.completed_total = self.stats.completed_total.saturating_add(1);
                if completion.status != 0 {
                    self.stats.failed_completions =
                        self.stats.failed_completions.saturating_add(1);
                }
                self.stats.bytes_completed = self
                    .stats
                    .bytes_completed
                    .saturating_add(completion.bytes_transferred);

                if matches!(self.state, QueueState::Quiescing)
                    && self.inflight_count == 0
                    && self.pending_doorbell == 0
                {
                    self.state = QueueState::Quiesced;
                }

                return Ok(desc);
            }
            i += 1;
        }
        Err(DmaQueueError::UnknownTag {
            tag: completion.tag,
        })
    }

    /// Initiates a clean quiesce drain for live server hotswap:
    /// 1. Stops accepting new submissions.
    /// 2. Immediately flushes any pending un-rung doorbell submissions so hardware
    ///    can complete them.
    /// 3. Transitions to [`QueueState::Quiesced`] immediately if zero descriptors
    ///    remain in flight, or [`QueueState::Quiescing`] until they drain.
    pub fn begin_quiesce(&mut self) -> QuiesceStatus {
        let flushed_doorbell = self.flush_doorbell();
        if self.inflight_count == 0 {
            self.state = QueueState::Quiesced;
        } else if matches!(self.state, QueueState::Active) {
            self.state = QueueState::Quiescing;
        }
        QuiesceStatus {
            state: self.state,
            inflight_remaining: self.inflight_count,
            flushed_doorbell,
        }
    }

    /// Resumes normal operation after a live server hotswap completes.
    pub fn resume_after_hotswap(&mut self) -> Result<(), DmaQueueError> {
        if !matches!(self.state, QueueState::Quiesced) || self.inflight_count != 0 {
            return Err(DmaQueueError::NotQuiesced);
        }
        self.state = QueueState::Active;
        Ok(())
    }

    /// Feeds this queue's live depth into an [`AdaptivePollController`].
    /// When the queue is [`QueueState::Quiesced`], forces `IrqSleep` with IRQ re-arming.
    pub fn adapt_polling(
        &self,
        controller: &mut AdaptivePollController,
        events_per_ms: u32,
        idle_streak_us: u64,
        dt_us: u64,
    ) -> PollDecision {
        if matches!(self.state, QueueState::Quiesced) {
            return controller.force_irq_sleep();
        }
        controller.update(PollTelemetrySample {
            events_per_ms,
            queue_depth: self.inflight_count as u32,
            idle_streak_us,
            dt_us,
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_nvme_queue(batch_threshold: u16) -> DmaQueuePair {
        DmaQueuePair::new(DmaQueueConfig {
            queue_id: 1,
            kind: QueueKind::NvmeIo,
            capacity: 64,
            doorbell_batch_threshold: batch_threshold,
            sgl_policy: SglValidationPolicy::nvme_page_aligned(false),
        })
        .expect("valid nvme queue config")
    }

    #[test]
    fn test_adaptive_poll_irq_to_hybrid_to_busypoll_ramp_up() {
        let cfg = AdaptivePollConfig::nvme_default();
        let mut ctrl = AdaptivePollController::new(cfg).expect("valid config");
        assert_eq!(ctrl.mode(), PollMode::IrqSleep);
        assert!(ctrl.irq_armed());

        // Moderate load after dwell time -> IrqSleep -> HybridCoalesce.
        let d1 = ctrl.update(PollTelemetrySample {
            events_per_ms: 8,
            queue_depth: 6,
            idle_streak_us: 0,
            dt_us: 300,
        });
        assert!(d1.transitioned);
        assert_eq!(d1.previous_mode, PollMode::IrqSleep);
        assert_eq!(d1.mode, PollMode::HybridCoalesce);
        assert!(d1.irq_armed);
        assert!(!d1.mask_irq_now);
        assert_eq!(d1.poll_budget, cfg.hybrid_poll_budget);

        // Burst load after dwell time -> HybridCoalesce -> BusyPoll (zero-interrupt).
        let d2 = ctrl.update(PollTelemetrySample {
            events_per_ms: 64,
            queue_depth: 24,
            idle_streak_us: 0,
            dt_us: 300,
        });
        assert!(d2.transitioned);
        assert_eq!(d2.previous_mode, PollMode::HybridCoalesce);
        assert_eq!(d2.mode, PollMode::BusyPoll);
        assert!(!d2.irq_armed);
        assert!(d2.mask_irq_now);
        assert!(!d2.rearm_irq_now);
        assert_eq!(d2.poll_budget, cfg.busy_poll_budget);
        assert_eq!(ctrl.stats().transitions_to_hybrid, 1);
        assert_eq!(ctrl.stats().transitions_to_busy_poll, 1);
        assert_eq!(ctrl.stats().irq_masks, 1);
    }

    #[test]
    fn test_adaptive_poll_idle_return_to_irq_sleep_with_rearm() {
        let mut cfg = AdaptivePollConfig::nic_default();
        cfg.allow_direct_burst_jump = true;
        let mut ctrl = AdaptivePollController::new(cfg).expect("valid config");

        // Jump straight to BusyPoll on heavy burst.
        let d_busy = ctrl.update(PollTelemetrySample {
            events_per_ms: 120,
            queue_depth: 40,
            idle_streak_us: 0,
            dt_us: 250,
        });
        assert_eq!(d_busy.mode, PollMode::BusyPoll);
        assert!(!ctrl.irq_armed());

        // Short idle -> step down to HybridCoalesce and re-arm IRQ.
        let d_hyb = ctrl.update(PollTelemetrySample {
            events_per_ms: 10,
            queue_depth: 0,
            idle_streak_us: 200,
            dt_us: 250,
        });
        assert!(d_hyb.transitioned);
        assert_eq!(d_hyb.mode, PollMode::HybridCoalesce);
        assert!(d_hyb.irq_armed);
        assert!(d_hyb.rearm_irq_now);

        // Sustained idle -> drop cleanly to IrqSleep with explicit IRQ re-arm.
        let d_sleep = ctrl.update(PollTelemetrySample {
            events_per_ms: 0,
            queue_depth: 0,
            idle_streak_us: 1_000,
            dt_us: 800,
        });
        assert!(d_sleep.transitioned);
        assert_eq!(d_sleep.mode, PollMode::IrqSleep);
        assert!(d_sleep.irq_armed);
        assert!(d_sleep.rearm_irq_now);
        assert_eq!(d_sleep.poll_budget, 0);
        assert_eq!(ctrl.stats().transitions_to_irq_sleep, 1);
        assert_eq!(ctrl.stats().irq_rearms, 2);
    }

    #[test]
    fn test_adaptive_poll_direct_idle_drop_from_busypoll_to_irq_sleep() {
        let mut cfg = AdaptivePollConfig::nvme_default();
        cfg.allow_direct_burst_jump = true;
        let mut ctrl = AdaptivePollController::new(cfg).expect("valid config");

        let _ = ctrl.update(PollTelemetrySample {
            events_per_ms: 100,
            queue_depth: 32,
            idle_streak_us: 0,
            dt_us: 300,
        });
        assert_eq!(ctrl.mode(), PollMode::BusyPoll);
        assert!(!ctrl.irq_armed());

        // Long idle streak drops directly from BusyPoll to IrqSleep and re-arms IRQ.
        let d = ctrl.update(PollTelemetrySample {
            events_per_ms: 0,
            queue_depth: 0,
            idle_streak_us: 1_500,
            dt_us: 1_500,
        });
        assert!(d.transitioned);
        assert_eq!(d.previous_mode, PollMode::BusyPoll);
        assert_eq!(d.mode, PollMode::IrqSleep);
        assert!(d.irq_armed);
        assert!(d.rearm_irq_now);
    }

    #[test]
    fn test_adaptive_poll_anti_flap_dwell_hysteresis() {
        let cfg = AdaptivePollConfig::nvme_default(); // min_dwell_us = 250
        let mut ctrl = AdaptivePollController::new(cfg).expect("valid config");

        // Burst arrives after only 100 us (< 250 us dwell) -> flap suppressed.
        let d1 = ctrl.update(PollTelemetrySample {
            events_per_ms: 50,
            queue_depth: 20,
            idle_streak_us: 0,
            dt_us: 100,
        });
        assert!(!d1.transitioned);
        assert!(d1.flap_suppressed);
        assert_eq!(d1.mode, PollMode::IrqSleep);
        assert_eq!(ctrl.stats().suppressed_flaps, 1);

        // Another 100 us (total 200 us < 250 us) -> still suppressed.
        let d2 = ctrl.update(PollTelemetrySample {
            events_per_ms: 50,
            queue_depth: 20,
            idle_streak_us: 0,
            dt_us: 100,
        });
        assert!(!d2.transitioned);
        assert!(d2.flap_suppressed);
        assert_eq!(ctrl.stats().suppressed_flaps, 2);

        // Another 60 us (total 260 us >= 250 us) -> transition allowed.
        let d3 = ctrl.update(PollTelemetrySample {
            events_per_ms: 50,
            queue_depth: 20,
            idle_streak_us: 0,
            dt_us: 60,
        });
        assert!(d3.transitioned);
        assert!(!d3.flap_suppressed);
        assert_eq!(d3.mode, PollMode::HybridCoalesce);

        // Immediate idle drop attempt at 50 us into HybridCoalesce -> suppressed.
        let d4 = ctrl.update(PollTelemetrySample {
            events_per_ms: 0,
            queue_depth: 0,
            idle_streak_us: 5_000,
            dt_us: 50,
        });
        assert!(!d4.transitioned);
        assert!(d4.flap_suppressed);
        assert_eq!(d4.mode, PollMode::HybridCoalesce);
        assert_eq!(ctrl.stats().suppressed_flaps, 3);
    }

    #[test]
    fn test_adaptive_poll_config_validation() {
        let mut bad = AdaptivePollConfig::nvme_default();
        bad.busy_exit_events_per_ms = bad.busy_enter_events_per_ms + 1;
        assert_eq!(
            AdaptivePollController::new(bad),
            Err(PollConfigError::InvalidBusyExitRate)
        );

        let mut bad_idle = AdaptivePollConfig::nvme_default();
        bad_idle.busy_exit_idle_us = bad_idle.hybrid_exit_idle_us + 10;
        assert_eq!(
            AdaptivePollController::new(bad_idle),
            Err(PollConfigError::InvalidIdleThresholds)
        );

        let mut bad_budget = AdaptivePollConfig::nvme_default();
        bad_budget.hybrid_poll_budget = 0;
        assert_eq!(
            AdaptivePollController::new(bad_budget),
            Err(PollConfigError::InvalidPollBudgets)
        );
    }

    #[test]
    fn test_sgl_rejects_zero_addr_and_zero_len() {
        let policy = SglValidationPolicy::nvme_page_aligned(true);

        let empty = ScatterGatherList::new();
        assert_eq!(empty.validate(&policy), Err(SglError::EmptyList));

        let mut zero_addr = ScatterGatherList::new();
        zero_addr
            .push(SglSegment::new(0, 4096, SGL_FLAG_WRITABLE))
            .unwrap();
        assert_eq!(
            zero_addr.validate(&policy),
            Err(SglError::ZeroPhysAddr { index: 0 })
        );

        let mut zero_len = ScatterGatherList::new();
        zero_len
            .push(SglSegment::new(0x10_0000, 0, SGL_FLAG_WRITABLE))
            .unwrap();
        assert_eq!(
            zero_len.validate(&policy),
            Err(SglError::ZeroLength { index: 0 })
        );
    }

    #[test]
    fn test_sgl_page_alignment_and_nic_unaligned_option() {
        let mut sgl = ScatterGatherList::new();
        sgl.push(SglSegment::new(0x20_0040, 1500, SGL_FLAG_ZERO_COPY))
            .unwrap();

        // Rejected under 4 KiB page-alignment policy.
        let nvme_policy = SglValidationPolicy::nvme_page_aligned(false);
        assert_eq!(
            sgl.validate(&nvme_policy),
            Err(SglError::UnalignedPhysAddr {
                index: 0,
                phys_addr: 0x20_0040,
                required_align: DMA_PAGE_SIZE,
            })
        );

        // Accepted under NIC zero-copy policy where sub-page offsets are valid.
        let nic_policy = SglValidationPolicy::nic_zero_copy(true);
        let summary = sgl.validate(&nic_policy).expect("nic unaligned ok");
        assert_eq!(summary.segment_count, 1);
        assert_eq!(summary.total_bytes, 1500);
        assert!(!summary.all_page_aligned);
        assert_eq!(summary.writable_segments, 1);
    }

    #[test]
    fn test_sgl_rejects_overflow_and_total_transfer_cap() {
        let policy = SglValidationPolicy {
            require_page_alignment: false,
            max_total_bytes: 8192,
            max_segments: MAX_SGL_SEGMENTS,
            target_writable: false,
        };

        // u64 address overflow.
        let mut overflow_sgl = ScatterGatherList::new();
        overflow_sgl
            .push(SglSegment::new(u64::MAX - 1023, 2048, SGL_FLAG_NONE))
            .unwrap();
        assert_eq!(
            overflow_sgl.validate(&policy),
            Err(SglError::AddressOverflow {
                index: 0,
                phys_addr: u64::MAX - 1023,
                len: 2048,
            })
        );

        // Exceeds total transfer cap (12288 > 8192).
        let mut cap_sgl = ScatterGatherList::new();
        cap_sgl
            .push(SglSegment::new(0x10_0000, 4096, SGL_FLAG_NONE))
            .unwrap();
        cap_sgl
            .push(SglSegment::new(0x20_0000, 8192, SGL_FLAG_LAST))
            .unwrap();
        assert_eq!(
            cap_sgl.validate(&policy),
            Err(SglError::TotalBytesExceeded {
                total_bytes: 12_288,
                max_total_bytes: 8192,
            })
        );
    }

    #[test]
    fn test_sgl_pairwise_writable_overlap_rejected_and_readonly_allowed() {
        // Two overlapping segments: [0x10_0000, 0x10_2000) and [0x10_1000, 0x10_3000).
        let mut sgl = ScatterGatherList::new();
        sgl.push(SglSegment::new(0x10_0000, 8192, SGL_FLAG_NONE))
            .unwrap();
        sgl.push(SglSegment::new(0x10_1000, 8192, SGL_FLAG_LAST))
            .unwrap();

        // Allowed for read-only DMA (e.g., TX zero-page scatter gather).
        let ro_policy = SglValidationPolicy::nvme_page_aligned(false);
        let summary = sgl.validate(&ro_policy).expect("read-only overlap allowed");
        assert_eq!(summary.total_bytes, 16_384);
        assert_eq!(summary.writable_segments, 0);

        // Rejected when policy marks target writable (DeviceToHost).
        let rw_policy = SglValidationPolicy::nvme_page_aligned(true);
        assert_eq!(
            sgl.validate(&rw_policy),
            Err(SglError::WritableOverlap {
                first_index: 0,
                second_index: 1,
            })
        );

        // Also rejected under read-only policy if an individual segment has SGL_FLAG_WRITABLE.
        let mut mixed = ScatterGatherList::new();
        mixed
            .push(SglSegment::new(0x10_0000, 4096, SGL_FLAG_NONE))
            .unwrap();
        mixed
            .push(SglSegment::new(0x10_0000, 4096, SGL_FLAG_WRITABLE))
            .unwrap();
        assert_eq!(
            mixed.validate(&ro_policy),
            Err(SglError::WritableOverlap {
                first_index: 0,
                second_index: 1,
            })
        );

        // Adjacent non-overlapping writable segments [0x10_0000, 0x10_1000) and [0x10_1000, 0x10_2000) are valid.
        let mut adjacent = ScatterGatherList::new();
        adjacent
            .push(SglSegment::new(0x10_0000, 4096, SGL_FLAG_WRITABLE))
            .unwrap();
        adjacent
            .push(SglSegment::new(
                0x10_1000,
                4096,
                SGL_FLAG_WRITABLE | SGL_FLAG_LAST,
            ))
            .unwrap();
        assert!(adjacent.validate(&rw_policy).is_ok());
    }

    #[test]
    fn test_sgl_max_64_segments_and_invalid_last_flag() {
        let mut full = ScatterGatherList::new();
        for i in 0..MAX_SGL_SEGMENTS {
            let flags = if i + 1 == MAX_SGL_SEGMENTS {
                SGL_FLAG_WRITABLE | SGL_FLAG_LAST
            } else {
                SGL_FLAG_WRITABLE
            };
            full.push(SglSegment::new(
                0x100_0000 + (i as u64) * DMA_PAGE_SIZE,
                DMA_PAGE_SIZE as u32,
                flags,
            ))
            .unwrap();
        }
        assert_eq!(full.len(), 64);
        assert_eq!(
            full.push(SglSegment::new(0x200_0000, 4096, SGL_FLAG_NONE)),
            Err(SglError::TooManySegments { count: 65, max: 64 })
        );

        let summary = full
            .validate(&SglValidationPolicy::nvme_page_aligned(true))
            .expect("64 valid segments");
        assert_eq!(summary.segment_count, 64);
        assert_eq!(summary.total_bytes, 64 * DMA_PAGE_SIZE);
        assert!(summary.all_page_aligned);

        // SGL_FLAG_LAST on non-final segment must be rejected.
        let mut bad_last = ScatterGatherList::new();
        bad_last
            .push(SglSegment::new(0x10_0000, 4096, SGL_FLAG_LAST))
            .unwrap();
        bad_last
            .push(SglSegment::new(0x20_0000, 4096, SGL_FLAG_LAST))
            .unwrap();
        assert_eq!(
            bad_last.validate(&SglValidationPolicy::nvme_page_aligned(false)),
            Err(SglError::InvalidLastFlag { index: 0 })
        );
    }

    #[test]
    fn test_dma_queue_doorbell_batching_telemetry() {
        let mut qp = make_nvme_queue(4);

        let mut sgl = ScatterGatherList::new();
        sgl.push(SglSegment::new(0x40_0000, 4096, SGL_FLAG_LAST))
            .unwrap();

        // First 3 submissions coalesce without ringing the doorbell.
        for tag in 1..=3u32 {
            let out = qp
                .submit(tag, &sgl, DmaDirection::HostToDevice, tag as u64 * 10)
                .expect("submit ok");
            assert!(!out.doorbell_rung);
            assert_eq!(out.pending_doorbell, tag as u16);
        }
        assert_eq!(qp.stats().doorbell_writes, 0);
        assert_eq!(qp.stats().doorbell_writes_saved, 0);

        // 4th submission hits batch threshold -> 1 doorbell write, 3 writes saved.
        let out4 = qp
            .submit(4, &sgl, DmaDirection::HostToDevice, 40)
            .expect("submit 4 ok");
        assert!(out4.doorbell_rung);
        assert_eq!(out4.pending_doorbell, 0);
        assert_eq!(qp.stats().doorbell_writes, 1);
        assert_eq!(qp.stats().doorbell_writes_saved, 3);

        // 2 more submissions + manual flush -> +1 doorbell write, +1 write saved.
        qp.submit(5, &sgl, DmaDirection::HostToDevice, 50).unwrap();
        qp.submit(6, &sgl, DmaDirection::HostToDevice, 60).unwrap();
        assert!(qp.flush_doorbell());
        assert!(!qp.flush_doorbell());
        assert_eq!(qp.stats().doorbell_writes, 2);
        assert_eq!(qp.stats().doorbell_writes_saved, 4);
        assert_eq!(qp.inflight_count(), 6);
        assert_eq!(qp.stats().peak_inflight, 6);
    }

    #[test]
    fn test_dma_queue_live_hotswap_quiesce_drain_and_resume() {
        let mut qp = make_nvme_queue(8);
        let mut poll = AdaptivePollController::new(AdaptivePollConfig::nic_default()).unwrap();

        let mut sgl = ScatterGatherList::new();
        sgl.push(SglSegment::new(
            0x80_0000,
            4096,
            SGL_FLAG_WRITABLE | SGL_FLAG_LAST,
        ))
        .unwrap();

        // Submit 3 un-rung descriptors and ramp controller into BusyPoll.
        for tag in 10..=12u32 {
            qp.submit(tag, &sgl, DmaDirection::DeviceToHost, 100)
                .unwrap();
        }
        assert_eq!(qp.pending_doorbell(), 3);
        let d_busy = qp.adapt_polling(&mut poll, 100, 0, 300);
        assert_eq!(d_busy.mode, PollMode::BusyPoll);
        assert!(!poll.irq_armed());

        // Begin quiesce for live server hotswap: flushes pending doorbell immediately.
        let qstat = qp.begin_quiesce();
        assert_eq!(qstat.state, QueueState::Quiescing);
        assert_eq!(qstat.inflight_remaining, 3);
        assert!(qstat.flushed_doorbell);
        assert_eq!(qp.pending_doorbell(), 0);
        assert_eq!(qp.stats().doorbell_writes, 1);
        assert_eq!(qp.stats().doorbell_writes_saved, 2);

        // New submissions must be rejected while quiescing.
        assert_eq!(
            qp.submit(13, &sgl, DmaDirection::DeviceToHost, 200),
            Err(DmaQueueError::QueueQuiescing)
        );
        assert_eq!(qp.stats().quiesce_rejections, 1);
        assert_eq!(qp.resume_after_hotswap(), Err(DmaQueueError::NotQuiesced));

        // Drain completions 10, 11, 12.
        for tag in 10..=11u32 {
            let desc = qp
                .complete(DmaCompletion {
                    tag,
                    status: 0,
                    bytes_transferred: 4096,
                    completed_at_us: 250,
                })
                .unwrap();
            assert_eq!(desc.tag, tag);
            assert_eq!(qp.state(), QueueState::Quiescing);
        }

        // Final completion transitions queue cleanly to Quiesced.
        qp.complete(DmaCompletion {
            tag: 12,
            status: 0,
            bytes_transferred: 4096,
            completed_at_us: 260,
        })
        .unwrap();
        assert!(qp.is_quiesced());
        assert_eq!(qp.inflight_count(), 0);

        // Submissions while Quiesced are also rejected.
        assert_eq!(
            qp.submit(14, &sgl, DmaDirection::DeviceToHost, 300),
            Err(DmaQueueError::QueueQuiesced)
        );
        assert_eq!(qp.stats().quiesce_rejections, 2);

        // Adapting polling on a Quiesced queue forces IrqSleep with IRQ re-arming.
        let d_quiesced = qp.adapt_polling(&mut poll, 0, 0, 10);
        assert_eq!(d_quiesced.mode, PollMode::IrqSleep);
        assert!(d_quiesced.irq_armed);
        assert!(d_quiesced.rearm_irq_now);

        // Resume cleanly after hotswap completes.
        qp.resume_after_hotswap().expect("resume ok");
        assert_eq!(qp.state(), QueueState::Active);
        qp.submit(15, &sgl, DmaDirection::DeviceToHost, 400)
            .expect("submit after resume ok");
        assert_eq!(qp.inflight_count(), 1);
    }

    #[test]
    fn test_dma_queue_rejects_duplicate_tags_full_queue_and_overlapping_rx_sgl() {
        let mut qp = DmaQueuePair::new(DmaQueueConfig {
            queue_id: 2,
            kind: QueueKind::NicRx,
            capacity: 2,
            doorbell_batch_threshold: 2,
            sgl_policy: SglValidationPolicy::nic_zero_copy(false),
        })
        .unwrap();

        let mut valid_sgl = ScatterGatherList::new();
        valid_sgl
            .push(SglSegment::new(0x50_0000, 1500, SGL_FLAG_LAST))
            .unwrap();

        qp.submit(1, &valid_sgl, DmaDirection::DeviceToHost, 10)
            .unwrap();
        assert_eq!(
            qp.submit(1, &valid_sgl, DmaDirection::DeviceToHost, 20),
            Err(DmaQueueError::DuplicateTag { tag: 1 })
        );

        // Overlapping SGL must be rejected on DeviceToHost even though base policy had target_writable=false.
        let mut overlap_sgl = ScatterGatherList::new();
        overlap_sgl
            .push(SglSegment::new(0x60_0000, 1500, SGL_FLAG_NONE))
            .unwrap();
        overlap_sgl
            .push(SglSegment::new(0x60_0200, 1500, SGL_FLAG_LAST))
            .unwrap();
        assert_eq!(
            qp.submit(2, &overlap_sgl, DmaDirection::DeviceToHost, 30),
            Err(DmaQueueError::InvalidSgl(SglError::WritableOverlap {
                first_index: 0,
                second_index: 1,
            }))
        );

        // Fill second slot, then verify QueueFull.
        qp.submit(2, &valid_sgl, DmaDirection::DeviceToHost, 40)
            .unwrap();
        assert_eq!(
            qp.submit(3, &valid_sgl, DmaDirection::DeviceToHost, 50),
            Err(DmaQueueError::QueueFull {
                inflight: 2,
                capacity: 2,
            })
        );

        // Unknown completion tag fails cleanly; failed completion status increments counter.
        assert_eq!(
            qp.complete(DmaCompletion {
                tag: 99,
                status: 0,
                bytes_transferred: 0,
                completed_at_us: 60,
            }),
            Err(DmaQueueError::UnknownTag { tag: 99 })
        );

        qp.complete(DmaCompletion {
            tag: 2,
            status: 0x0002,
            bytes_transferred: 0,
            completed_at_us: 70,
        })
        .unwrap();
        assert_eq!(qp.stats().completed_total, 1);
        assert_eq!(qp.stats().failed_completions, 1);
    }
}
