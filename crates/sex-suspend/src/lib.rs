// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Deterministic, zero-alloc `no_std` suspend/resume orchestrator.
//!
//! Coordinates multi-phase system sleep and wake across subsystems in strict
//! topological dependency order (and exact reverse order on resume), enforcing
//! per-subsystem timeouts, veto handling with exact partial-rollback, wake-source
//! attribution, spurious-wake re-entry, monotonic cycle counters, and
//! stuck-subsystem diagnostics.
//!
//! Its own crate, not part of sex-idle: sex-idle is linked into the kernel and
//! this orchestrator runs in userspace (kernel-mode ceiling, PR 1200).
#![no_std]

/// Number of canonical subsystems managed by the orchestrator.
pub const SUBSYSTEM_COUNT: usize = 7;

/// Number of recent wake events retained in the zero-alloc history ring.
pub const WAKE_HISTORY_LEN: usize = 16;

/// Default per-subsystem suspend/resume timeout budget (500 ms).
pub const DEFAULT_TIMEOUT_US: u32 = 500_000;

/// Default maximum consecutive spurious wakes before forcing a full resume.
pub const DEFAULT_MAX_SPURIOUS_REENTRIES: u32 = 4;

/// Coarse suspend/resume phase for grouping and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Phase {
    /// Quiesce user applications and flush user-space buffers.
    Quiesce = 0,
    /// Quiesce peripheral buses and I/O devices (network, USB, audio).
    Peripherals = 1,
    /// Power down display pipeline and GPU.
    Graphics = 2,
    /// Flush and power down root storage (NVMe) last on suspend, first on resume.
    Storage = 3,
}

/// Canonical system subsystems participating in suspend/resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Subsystem {
    Apps = 0,
    Network = 1,
    Usb = 2,
    Audio = 3,
    Display = 4,
    Gpu = 5,
    Nvme = 6,
}

impl Subsystem {
    /// All subsystems in canonical index order.
    pub const ALL: [Subsystem; SUBSYSTEM_COUNT] = [
        Subsystem::Apps,
        Subsystem::Network,
        Subsystem::Usb,
        Subsystem::Audio,
        Subsystem::Display,
        Subsystem::Gpu,
        Subsystem::Nvme,
    ];

    /// Zero-based dense index (`0..SUBSYSTEM_COUNT`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Single-bit mask for dependency bitsets.
    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Convert a dense index back to a `Subsystem`.
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Subsystem> {
        match idx {
            0 => Some(Subsystem::Apps),
            1 => Some(Subsystem::Network),
            2 => Some(Subsystem::Usb),
            3 => Some(Subsystem::Audio),
            4 => Some(Subsystem::Display),
            5 => Some(Subsystem::Gpu),
            6 => Some(Subsystem::Nvme),
            _ => None,
        }
    }

    /// Coarse phase this subsystem belongs to.
    #[inline]
    pub const fn phase(self) -> Phase {
        match self {
            Subsystem::Apps => Phase::Quiesce,
            Subsystem::Network | Subsystem::Usb | Subsystem::Audio => Phase::Peripherals,
            Subsystem::Display | Subsystem::Gpu => Phase::Graphics,
            Subsystem::Nvme => Phase::Storage,
        }
    }

    /// Static human-readable name for logs and diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Subsystem::Apps => "apps",
            Subsystem::Network => "network",
            Subsystem::Usb => "usb",
            Subsystem::Audio => "audio",
            Subsystem::Display => "display",
            Subsystem::Gpu => "gpu",
            Subsystem::Nvme => "nvme",
        }
    }
}

/// Target low-power sleep state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepTarget {
    /// Modern Standby / Suspend-to-Idle (S0ix).
    S0ix,
    /// ACPI Suspend-to-RAM (S3).
    S3,
}

/// High-level state of the orchestrator state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrchestratorState {
    Awake,
    Suspending,
    Suspended,
    Resuming,
    RollingBack,
}

/// Runtime state of an individual subsystem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubsystemState {
    Awake,
    Suspended,
    Vetoed,
    TimedOut,
    Failed,
}

/// Hardware or platform wake source attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WakeSource {
    Lid = 0,
    PowerButton = 1,
    Keyboard = 2,
    Rtc = 3,
    Pme = 4,
    Spurious = 5,
}

impl WakeSource {
    /// Bitmask representing this wake source in `WakeMask`.
    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Static human-readable name for diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            WakeSource::Lid => "lid",
            WakeSource::PowerButton => "power-button",
            WakeSource::Keyboard => "keyboard",
            WakeSource::Rtc => "rtc",
            WakeSource::Pme => "pme",
            WakeSource::Spurious => "spurious",
        }
    }
}

/// Bitmask of enabled wake sources (excluding `Spurious`, which is never valid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeMask(u8);

impl WakeMask {
    /// All standard hardware wake sources enabled.
    pub const ALL: WakeMask = WakeMask(
        WakeSource::Lid.bit()
            | WakeSource::PowerButton.bit()
            | WakeSource::Keyboard.bit()
            | WakeSource::Rtc.bit()
            | WakeSource::Pme.bit(),
    );

    /// Empty mask (no wake sources enabled).
    pub const NONE: WakeMask = WakeMask(0);

    #[inline]
    pub const fn from_bits(bits: u8) -> WakeMask {
        WakeMask(bits & !WakeSource::Spurious.bit())
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn with(self, source: WakeSource) -> WakeMask {
        match source {
            WakeSource::Spurious => self,
            _ => WakeMask(self.0 | source.bit()),
        }
    }

    #[inline]
    pub const fn without(self, source: WakeSource) -> WakeMask {
        WakeMask(self.0 & !source.bit())
    }

    #[inline]
    pub const fn is_enabled(self, source: WakeSource) -> bool {
        match source {
            WakeSource::Spurious => false,
            _ => (self.0 & source.bit()) != 0,
        }
    }
}

/// Platform wake event returned when exiting sleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeEvent {
    pub source: WakeSource,
    /// Monotonic platform timestamp in microseconds.
    pub timestamp_us: u64,
    /// Raw ACPI GPE / IRQ / PME vector for low-level debugging.
    pub raw_vector: u32,
}

/// Recorded wake event with cycle correlation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeRecord {
    pub cycle_id: u64,
    pub event: WakeEvent,
    pub accepted: bool,
}

/// Per-source wake attribution counters and recent history ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakeAttribution {
    pub lid: u64,
    pub power_button: u64,
    pub keyboard: u64,
    pub rtc: u64,
    pub pme: u64,
    pub spurious: u64,
    pub masked_ignored: u64,
    pub last_wake: Option<WakeRecord>,
    history: [Option<WakeRecord>; WAKE_HISTORY_LEN],
    history_head: usize,
    history_len: usize,
}

impl WakeAttribution {
    pub const fn new() -> Self {
        Self {
            lid: 0,
            power_button: 0,
            keyboard: 0,
            rtc: 0,
            pme: 0,
            spurious: 0,
            masked_ignored: 0,
            last_wake: None,
            history: [None; WAKE_HISTORY_LEN],
            history_head: 0,
            history_len: 0,
        }
    }

    fn record(&mut self, cycle_id: u64, event: WakeEvent, accepted: bool) {
        match event.source {
            WakeSource::Lid => self.lid += 1,
            WakeSource::PowerButton => self.power_button += 1,
            WakeSource::Keyboard => self.keyboard += 1,
            WakeSource::Rtc => self.rtc += 1,
            WakeSource::Pme => self.pme += 1,
            WakeSource::Spurious => self.spurious += 1,
        }
        if !accepted && event.source != WakeSource::Spurious {
            self.masked_ignored += 1;
        }
        let rec = WakeRecord {
            cycle_id,
            event,
            accepted,
        };
        self.last_wake = Some(rec);
        self.history[self.history_head] = Some(rec);
        self.history_head = (self.history_head + 1) % WAKE_HISTORY_LEN;
        if self.history_len < WAKE_HISTORY_LEN {
            self.history_len += 1;
        }
    }

    /// Count of wake events attributed to a specific `WakeSource`.
    pub const fn count_for(&self, source: WakeSource) -> u64 {
        match source {
            WakeSource::Lid => self.lid,
            WakeSource::PowerButton => self.power_button,
            WakeSource::Keyboard => self.keyboard,
            WakeSource::Rtc => self.rtc,
            WakeSource::Pme => self.pme,
            WakeSource::Spurious => self.spurious,
        }
    }

    /// Total wake events observed across all sources.
    pub const fn total(&self) -> u64 {
        self.lid + self.power_button + self.keyboard + self.rtc + self.pme + self.spurious
    }

    /// Number of entries currently stored in the recent wake history ring.
    pub const fn history_len(&self) -> usize {
        self.history_len
    }

    /// Retrieve the `i`-th oldest entry (`0..history_len()`) from the history ring.
    pub fn history_get(&self, i: usize) -> Option<WakeRecord> {
        if i >= self.history_len {
            return None;
        }
        let start = if self.history_len == WAKE_HISTORY_LEN {
            self.history_head
        } else {
            0
        };
        let idx = (start + i) % WAKE_HISTORY_LEN;
        self.history[idx]
    }
}

impl Default for WakeAttribution {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors returned when validating a custom dependency DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DagError {
    /// A subsystem depends on itself directly.
    SelfDependency(Subsystem),
    /// The dependency graph contains a cycle and cannot be topologically ordered.
    CycleDetected,
}

/// Directed acyclic graph of suspend dependencies.
///
/// An edge `prereq -> dependent` means `prereq` MUST suspend before `dependent`
/// (and therefore `dependent` resumes before `prereq`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuspendDag {
    /// For each subsystem `i`, bitmask of prerequisites that must suspend before `i`.
    prereqs: [u16; SUBSYSTEM_COUNT],
}

impl SuspendDag {
    /// Empty DAG with no dependency edges.
    pub const fn empty() -> Self {
        Self {
            prereqs: [0; SUBSYSTEM_COUNT],
        }
    }

    /// Canonical SexOS / x17 suspend DAG:
    /// - `Apps` quiesces first.
    /// - `Network`, `Usb`, `Audio` depend on `Apps`.
    /// - `Display` depends on `Apps` and `Audio` (HDMI/DP audio teardown before display).
    /// - `Gpu` depends on `Display` and `Apps`.
    /// - `Nvme` depends on all other subsystems (last to suspend, first to resume).
    pub const fn default_x17() -> Self {
        let mut prereqs = [0u16; SUBSYSTEM_COUNT];
        let apps = Subsystem::Apps.bit();
        let net = Subsystem::Network.bit();
        let usb = Subsystem::Usb.bit();
        let audio = Subsystem::Audio.bit();
        let display = Subsystem::Display.bit();
        let gpu = Subsystem::Gpu.bit();

        prereqs[Subsystem::Apps.index()] = 0;
        prereqs[Subsystem::Network.index()] = apps;
        prereqs[Subsystem::Usb.index()] = apps;
        prereqs[Subsystem::Audio.index()] = apps;
        prereqs[Subsystem::Display.index()] = apps | audio;
        prereqs[Subsystem::Gpu.index()] = apps | display;
        prereqs[Subsystem::Nvme.index()] = apps | net | usb | audio | display | gpu;

        Self { prereqs }
    }

    /// Declare that `prereq` must suspend before `dependent`.
    pub fn add_edge(&mut self, prereq: Subsystem, dependent: Subsystem) -> Result<(), DagError> {
        if prereq == dependent {
            return Err(DagError::SelfDependency(prereq));
        }
        self.prereqs[dependent.index()] |= prereq.bit();
        Ok(())
    }

    /// Return the prerequisite bitmask for `sub`.
    #[inline]
    pub const fn prereqs_of(&self, sub: Subsystem) -> u16 {
        self.prereqs[sub.index()]
    }

    /// Compute a deterministic topological suspend order using Kahn's algorithm,
    /// tie-breaking ready nodes by `(Phase, Subsystem::index)` so the order is
    /// completely deterministic and stable.
    pub fn resolve_suspend_order(&self) -> Result<[Subsystem; SUBSYSTEM_COUNT], DagError> {
        // Check for self-dependencies first.
        let mut i = 0;
        while i < SUBSYSTEM_COUNT {
            if (self.prereqs[i] & (1u16 << i)) != 0 {
                return Err(DagError::SelfDependency(Subsystem::ALL[i]));
            }
            i += 1;
        }

        let mut resolved = [Subsystem::Apps; SUBSYSTEM_COUNT];
        let mut resolved_len = 0usize;
        let mut done_mask = 0u16;

        while resolved_len < SUBSYSTEM_COUNT {
            // Pick the lowest-index subsystem whose prerequisites are all satisfied.
            // Because `Subsystem::ALL` is already ordered by `Phase` then canonical index,
            // scanning `0..SUBSYSTEM_COUNT` deterministically breaks ties by phase & index.
            let mut picked: Option<Subsystem> = None;
            let mut idx = 0;
            while idx < SUBSYSTEM_COUNT {
                let bit = 1u16 << idx;
                if (done_mask & bit) == 0 && (self.prereqs[idx] & !done_mask) == 0 {
                    picked = Some(Subsystem::ALL[idx]);
                    break;
                }
                idx += 1;
            }

            match picked {
                Some(sub) => {
                    resolved[resolved_len] = sub;
                    resolved_len += 1;
                    done_mask |= sub.bit();
                }
                None => return Err(DagError::CycleDetected),
            }
        }

        Ok(resolved)
    }
}

impl Default for SuspendDag {
    fn default() -> Self {
        Self::default_x17()
    }
}

/// Result returned by a subsystem suspend or resume hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepResult {
    /// Transition completed cleanly in `elapsed_us` microseconds.
    Ok { elapsed_us: u32 },
    /// Subsystem actively vetoed suspend (still awake, safe to abort).
    Veto { code: u16, elapsed_us: u32 },
    /// Subsystem did not respond within its deadline and is considered stuck.
    Timeout { elapsed_us: u32 },
    /// Subsystem encountered a driver/hardware error during transition.
    Error { code: u16, elapsed_us: u32 },
}

/// Platform hooks invoked by the orchestrator during a sleep/wake cycle.
pub trait PlatformOps {
    /// Suspend a single subsystem within `timeout_us`.
    fn suspend_subsystem(
        &mut self,
        subsystem: Subsystem,
        target: SleepTarget,
        timeout_us: u32,
    ) -> StepResult;

    /// Resume a single subsystem within `timeout_us`.
    fn resume_subsystem(
        &mut self,
        subsystem: Subsystem,
        target: SleepTarget,
        timeout_us: u32,
    ) -> StepResult;

    /// Enter the hardware sleep state after all subsystems have suspended,
    /// returning the wake event that exited sleep.
    fn enter_sleep(&mut self, target: SleepTarget) -> WakeEvent;
}

/// Per-subsystem configuration and policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrchestratorConfig {
    /// Per-subsystem suspend timeout budgets in microseconds.
    pub suspend_timeout_us: [u32; SUBSYSTEM_COUNT],
    /// Per-subsystem resume timeout budgets in microseconds.
    pub resume_timeout_us: [u32; SUBSYSTEM_COUNT],
    /// Enabled wake sources. Events from disabled sources are treated as spurious.
    pub wake_mask: WakeMask,
    /// Maximum consecutive spurious/masked wakes to absorb by re-entering sleep
    /// before forcing a full resume to avoid an infinite dark-screen loop.
    pub max_spurious_reentries: u32,
}

impl OrchestratorConfig {
    pub const fn new() -> Self {
        Self {
            suspend_timeout_us: [DEFAULT_TIMEOUT_US; SUBSYSTEM_COUNT],
            resume_timeout_us: [DEFAULT_TIMEOUT_US; SUBSYSTEM_COUNT],
            wake_mask: WakeMask::ALL,
            max_spurious_reentries: DEFAULT_MAX_SPURIOUS_REENTRIES,
        }
    }

    pub const fn with_suspend_timeout(mut self, sub: Subsystem, timeout_us: u32) -> Self {
        self.suspend_timeout_us[sub.index()] = timeout_us;
        self
    }

    pub const fn with_resume_timeout(mut self, sub: Subsystem, timeout_us: u32) -> Self {
        self.resume_timeout_us[sub.index()] = timeout_us;
        self
    }

    pub const fn with_wake_mask(mut self, mask: WakeMask) -> Self {
        self.wake_mask = mask;
        self
    }

    pub const fn with_max_spurious_reentries(mut self, max: u32) -> Self {
        self.max_spurious_reentries = max;
        self
    }
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Reason a suspend transition was aborted and rolled back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortReason {
    Veto {
        subsystem: Subsystem,
        code: u16,
    },
    Timeout {
        subsystem: Subsystem,
        elapsed_us: u32,
        budget_us: u32,
    },
    Error {
        subsystem: Subsystem,
        code: u16,
    },
}

/// Final outcome of a single sleep/wake cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleOutcome {
    /// All subsystems suspended, platform slept, woke cleanly, and all subsystems resumed.
    Completed,
    /// Platform woke and resumed, but one or more subsystems timed out or errored on resume.
    CompletedDegraded { resume_failures: u8 },
    /// Suspend aborted before entering hardware sleep; all previously suspended subsystems
    /// were rolled back in exact reverse order.
    Aborted {
        reason: AbortReason,
        rolled_back: u8,
        rollback_failures: u8,
    },
}

/// Summary report returned after every sleep/wake cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleReport {
    pub cycle_id: u64,
    pub target: SleepTarget,
    pub outcome: CycleOutcome,
    pub wake_event: Option<WakeEvent>,
    pub forced_wake_from_spurious: bool,
    pub spurious_wakes_in_cycle: u32,
    pub suspended_count: u8,
    pub resumed_count: u8,
    pub suspend_elapsed_us: u64,
    pub resume_elapsed_us: u64,
}

/// Per-subsystem health and stuck-subsystem diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubsystemDiag {
    pub subsystem: Subsystem,
    pub state: SubsystemState,
    pub suspend_ok: u64,
    pub resume_ok: u64,
    pub vetoes: u64,
    pub suspend_timeouts: u64,
    pub resume_timeouts: u64,
    pub errors: u64,
    pub max_suspend_us: u32,
    pub max_resume_us: u32,
    pub last_fault_cycle: Option<u64>,
    pub last_error_code: u16,
}

impl SubsystemDiag {
    const fn new(subsystem: Subsystem) -> Self {
        Self {
            subsystem,
            state: SubsystemState::Awake,
            suspend_ok: 0,
            resume_ok: 0,
            vetoes: 0,
            suspend_timeouts: 0,
            resume_timeouts: 0,
            errors: 0,
            max_suspend_us: 0,
            max_resume_us: 0,
            last_fault_cycle: None,
            last_error_code: 0,
        }
    }

    /// Total timeout count (suspend + resume) for stuck-subsystem detection.
    #[inline]
    pub const fn total_timeouts(&self) -> u64 {
        self.suspend_timeouts + self.resume_timeouts
    }

    /// Whether this subsystem has ever timed out or is currently in a faulted/timed-out state.
    #[inline]
    pub const fn is_suspect(&self) -> bool {
        self.total_timeouts() > 0
            || self.errors > 0
            || matches!(self.state, SubsystemState::TimedOut | SubsystemState::Failed)
    }
}

/// Monotonic cycle counters tracked across the lifetime of the orchestrator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CycleCounters {
    pub attempts: u64,
    pub completed_clean: u64,
    pub consecutive_clean: u64,
    pub max_consecutive_clean: u64,
    pub completed_degraded: u64,
    pub aborted_veto: u64,
    pub aborted_timeout: u64,
    pub aborted_error: u64,
    pub rollbacks: u64,
    pub rollback_resume_failures: u64,
    pub spurious_wakes: u64,
    pub forced_wakes_from_spurious: u64,
}

/// Deterministic, zero-alloc suspend/resume orchestrator.
#[derive(Clone, Copy, Debug)]
pub struct SuspendOrchestrator {
    dag: SuspendDag,
    suspend_order: [Subsystem; SUBSYSTEM_COUNT],
    config: OrchestratorConfig,
    state: OrchestratorState,
    counters: CycleCounters,
    wake_attribution: WakeAttribution,
    diags: [SubsystemDiag; SUBSYSTEM_COUNT],
}

impl SuspendOrchestrator {
    /// Construct an orchestrator using the canonical x17 DAG and default timeouts.
    pub fn new() -> Self {
        Self::with_config(OrchestratorConfig::new())
    }

    /// Construct an orchestrator using the canonical x17 DAG and custom config.
    pub fn with_config(config: OrchestratorConfig) -> Self {
        let dag = SuspendDag::default_x17();
        let suspend_order = match dag.resolve_suspend_order() {
            Ok(order) => order,
            Err(_) => Subsystem::ALL,
        };
        Self::from_parts(dag, suspend_order, config)
    }

    /// Construct an orchestrator with a custom validated DAG and configuration.
    pub fn with_dag(dag: SuspendDag, config: OrchestratorConfig) -> Result<Self, DagError> {
        let suspend_order = dag.resolve_suspend_order()?;
        Ok(Self::from_parts(dag, suspend_order, config))
    }

    const fn from_parts(
        dag: SuspendDag,
        suspend_order: [Subsystem; SUBSYSTEM_COUNT],
        config: OrchestratorConfig,
    ) -> Self {
        Self {
            dag,
            suspend_order,
            config,
            state: OrchestratorState::Awake,
            counters: CycleCounters {
                attempts: 0,
                completed_clean: 0,
                consecutive_clean: 0,
                max_consecutive_clean: 0,
                completed_degraded: 0,
                aborted_veto: 0,
                aborted_timeout: 0,
                aborted_error: 0,
                rollbacks: 0,
                rollback_resume_failures: 0,
                spurious_wakes: 0,
                forced_wakes_from_spurious: 0,
            },
            wake_attribution: WakeAttribution::new(),
            diags: [
                SubsystemDiag::new(Subsystem::Apps),
                SubsystemDiag::new(Subsystem::Network),
                SubsystemDiag::new(Subsystem::Usb),
                SubsystemDiag::new(Subsystem::Audio),
                SubsystemDiag::new(Subsystem::Display),
                SubsystemDiag::new(Subsystem::Gpu),
                SubsystemDiag::new(Subsystem::Nvme),
            ],
        }
    }

    /// Current orchestrator state.
    #[inline]
    pub const fn state(&self) -> OrchestratorState {
        self.state
    }

    /// Active configuration.
    #[inline]
    pub const fn config(&self) -> &OrchestratorConfig {
        &self.config
    }

    /// Mutable access to configuration (e.g., updating wake mask or timeout budgets).
    #[inline]
    pub fn config_mut(&mut self) -> &mut OrchestratorConfig {
        &mut self.config
    }

    /// Active dependency DAG.
    #[inline]
    pub const fn dag(&self) -> &SuspendDag {
        &self.dag
    }

    /// Resolved topological suspend order.
    #[inline]
    pub const fn suspend_order(&self) -> &[Subsystem; SUBSYSTEM_COUNT] {
        &self.suspend_order
    }

    /// Resolved resume order (exact reverse of `suspend_order`).
    pub const fn resume_order(&self) -> [Subsystem; SUBSYSTEM_COUNT] {
        let mut rev = [Subsystem::Apps; SUBSYSTEM_COUNT];
        let mut i = 0;
        while i < SUBSYSTEM_COUNT {
            rev[i] = self.suspend_order[SUBSYSTEM_COUNT - 1 - i];
            i += 1;
        }
        rev
    }

    /// Monotonic cycle counters.
    #[inline]
    pub const fn counters(&self) -> &CycleCounters {
        &self.counters
    }

    /// Wake-source attribution counters and history ring.
    #[inline]
    pub const fn wake_attribution(&self) -> &WakeAttribution {
        &self.wake_attribution
    }

    /// Per-subsystem diagnostic record.
    #[inline]
    pub const fn diag(&self, sub: Subsystem) -> &SubsystemDiag {
        &self.diags[sub.index()]
    }

    /// All per-subsystem diagnostic records.
    #[inline]
    pub const fn all_diags(&self) -> &[SubsystemDiag; SUBSYSTEM_COUNT] {
        &self.diags
    }

    /// Return the subsystem with the highest timeout/fault count, if any subsystem
    /// has timed out or faulted. Useful for pinpointing stuck drivers.
    pub fn worst_stuck_subsystem(&self) -> Option<&SubsystemDiag> {
        let mut worst: Option<&SubsystemDiag> = None;
        let mut i = 0;
        while i < SUBSYSTEM_COUNT {
            let d = &self.diags[i];
            if d.is_suspect() {
                let score = d.total_timeouts().saturating_mul(1000).saturating_add(d.errors);
                let replace = match worst {
                    None => true,
                    Some(prev) => {
                        let prev_score = prev
                            .total_timeouts()
                            .saturating_mul(1000)
                            .saturating_add(prev.errors);
                        score > prev_score
                    }
                };
                if replace {
                    worst = Some(d);
                }
            }
            i += 1;
        }
        worst
    }

    /// Collect all suspect/stuck subsystems into a caller-provided fixed buffer,
    /// returning the number of entries written.
    pub fn collect_stuck_subsystems(&self, out: &mut [Subsystem; SUBSYSTEM_COUNT]) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < SUBSYSTEM_COUNT {
            if self.diags[i].is_suspect() {
                out[n] = self.diags[i].subsystem;
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Execute a full deterministic suspend/resume cycle.
    pub fn run_cycle<P: PlatformOps>(&mut self, ops: &mut P, target: SleepTarget) -> CycleReport {
        self.counters.attempts += 1;
        let cycle_id = self.counters.attempts;
        self.state = OrchestratorState::Suspending;

        let mut suspended_stack = [Subsystem::Apps; SUBSYSTEM_COUNT];
        let mut suspended_len: usize = 0;
        let mut suspend_elapsed_us: u64 = 0;
        let mut abort_reason: Option<AbortReason> = None;

        // Phase 1: Ordered suspend across the DAG.
        let mut idx = 0;
        while idx < SUBSYSTEM_COUNT {
            let sub = self.suspend_order[idx];
            let budget_us = self.config.suspend_timeout_us[sub.index()];
            let res = ops.suspend_subsystem(sub, target, budget_us);
            let diag = &mut self.diags[sub.index()];

            match res {
                StepResult::Ok { elapsed_us } => {
                    suspend_elapsed_us = suspend_elapsed_us.saturating_add(elapsed_us as u64);
                    if elapsed_us > diag.max_suspend_us {
                        diag.max_suspend_us = elapsed_us;
                    }
                    if elapsed_us > budget_us {
                        // Subsystem did complete suspend, but blew its deadline.
                        // Record it as suspended so rollback wakes it cleanly,
                        // and abort the sleep cycle as a timeout.
                        diag.suspend_timeouts += 1;
                        diag.state = SubsystemState::Suspended;
                        diag.last_fault_cycle = Some(cycle_id);
                        suspended_stack[suspended_len] = sub;
                        suspended_len += 1;
                        self.counters.aborted_timeout += 1;
                        abort_reason = Some(AbortReason::Timeout {
                            subsystem: sub,
                            elapsed_us,
                            budget_us,
                        });
                        break;
                    }
                    diag.suspend_ok += 1;
                    diag.state = SubsystemState::Suspended;
                    suspended_stack[suspended_len] = sub;
                    suspended_len += 1;
                }
                StepResult::Veto { code, elapsed_us } => {
                    suspend_elapsed_us = suspend_elapsed_us.saturating_add(elapsed_us as u64);
                    diag.vetoes += 1;
                    diag.state = SubsystemState::Vetoed;
                    diag.last_error_code = code;
                    self.counters.aborted_veto += 1;
                    abort_reason = Some(AbortReason::Veto {
                        subsystem: sub,
                        code,
                    });
                    break;
                }
                StepResult::Timeout { elapsed_us } => {
                    suspend_elapsed_us = suspend_elapsed_us.saturating_add(elapsed_us as u64);
                    if elapsed_us > diag.max_suspend_us {
                        diag.max_suspend_us = elapsed_us;
                    }
                    diag.suspend_timeouts += 1;
                    diag.state = SubsystemState::TimedOut;
                    diag.last_fault_cycle = Some(cycle_id);
                    self.counters.aborted_timeout += 1;
                    abort_reason = Some(AbortReason::Timeout {
                        subsystem: sub,
                        elapsed_us,
                        budget_us,
                    });
                    break;
                }
                StepResult::Error { code, elapsed_us } => {
                    suspend_elapsed_us = suspend_elapsed_us.saturating_add(elapsed_us as u64);
                    diag.errors += 1;
                    diag.state = SubsystemState::Failed;
                    diag.last_fault_cycle = Some(cycle_id);
                    diag.last_error_code = code;
                    self.counters.aborted_error += 1;
                    abort_reason = Some(AbortReason::Error {
                        subsystem: sub,
                        code,
                    });
                    break;
                }
            }

            idx += 1;
        }

        // If any subsystem vetoed, timed out, or errored: exact partial rollback.
        if let Some(reason) = abort_reason {
            self.state = OrchestratorState::RollingBack;
            self.counters.rollbacks += 1;
            self.counters.consecutive_clean = 0;

            let (resumed_count, rollback_failures, resume_elapsed_us) =
                self.resume_stack(ops, target, cycle_id, &suspended_stack[..suspended_len]);
            self.counters.rollback_resume_failures += rollback_failures as u64;

            // Reset vetoed subsystem back to Awake so diagnostics reflect current state.
            if let AbortReason::Veto { subsystem, .. } = reason {
                self.diags[subsystem.index()].state = SubsystemState::Awake;
            }

            self.state = OrchestratorState::Awake;
            return CycleReport {
                cycle_id,
                target,
                outcome: CycleOutcome::Aborted {
                    reason,
                    rolled_back: resumed_count,
                    rollback_failures,
                },
                wake_event: None,
                forced_wake_from_spurious: false,
                spurious_wakes_in_cycle: 0,
                suspended_count: suspended_len as u8,
                resumed_count,
                suspend_elapsed_us,
                resume_elapsed_us,
            };
        }

        // Phase 2: All subsystems suspended -> enter hardware sleep, handling spurious wakes.
        self.state = OrchestratorState::Suspended;
        let mut spurious_in_cycle: u32 = 0;
        let mut forced_wake = false;
        let final_wake: WakeEvent;

        loop {
            let wake = ops.enter_sleep(target);
            let accepted = self.config.wake_mask.is_enabled(wake.source);
            self.wake_attribution.record(cycle_id, wake, accepted);

            if accepted {
                final_wake = wake;
                break;
            }

            // Spurious or masked wake: absorb and re-enter sleep up to the configured cap.
            spurious_in_cycle = spurious_in_cycle.saturating_add(1);
            self.counters.spurious_wakes += 1;

            if spurious_in_cycle > self.config.max_spurious_reentries {
                forced_wake = true;
                self.counters.forced_wakes_from_spurious += 1;
                final_wake = wake;
                break;
            }
        }

        // Phase 3: Reverse-order resume of all suspended subsystems.
        self.state = OrchestratorState::Resuming;
        let (resumed_count, resume_failures, resume_elapsed_us) =
            self.resume_stack(ops, target, cycle_id, &suspended_stack[..suspended_len]);

        self.state = OrchestratorState::Awake;

        let outcome = if resume_failures == 0 {
            self.counters.completed_clean += 1;
            self.counters.consecutive_clean += 1;
            if self.counters.consecutive_clean > self.counters.max_consecutive_clean {
                self.counters.max_consecutive_clean = self.counters.consecutive_clean;
            }
            CycleOutcome::Completed
        } else {
            self.counters.completed_degraded += 1;
            self.counters.consecutive_clean = 0;
            CycleOutcome::CompletedDegraded { resume_failures }
        };

        CycleReport {
            cycle_id,
            target,
            outcome,
            wake_event: Some(final_wake),
            forced_wake_from_spurious: forced_wake,
            spurious_wakes_in_cycle: spurious_in_cycle,
            suspended_count: suspended_len as u8,
            resumed_count,
            suspend_elapsed_us,
            resume_elapsed_us,
        }
    }

    /// Resume every subsystem in `stack` in exact reverse (LIFO) order.
    /// Returns `(resumed_attempted_count, failure_count, total_resume_elapsed_us)`.
    fn resume_stack<P: PlatformOps>(
        &mut self,
        ops: &mut P,
        target: SleepTarget,
        cycle_id: u64,
        stack: &[Subsystem],
    ) -> (u8, u8, u64) {
        let mut resumed: u8 = 0;
        let mut failures: u8 = 0;
        let mut elapsed_total: u64 = 0;

        let mut i = stack.len();
        while i > 0 {
            i -= 1;
            let sub = stack[i];
            let budget_us = self.config.resume_timeout_us[sub.index()];
            let res = ops.resume_subsystem(sub, target, budget_us);
            let diag = &mut self.diags[sub.index()];
            resumed += 1;

            match res {
                StepResult::Ok { elapsed_us } => {
                    elapsed_total = elapsed_total.saturating_add(elapsed_us as u64);
                    if elapsed_us > diag.max_resume_us {
                        diag.max_resume_us = elapsed_us;
                    }
                    if elapsed_us > budget_us {
                        diag.resume_timeouts += 1;
                        diag.state = SubsystemState::TimedOut;
                        diag.last_fault_cycle = Some(cycle_id);
                        failures += 1;
                    } else {
                        diag.resume_ok += 1;
                        diag.state = SubsystemState::Awake;
                    }
                }
                StepResult::Timeout { elapsed_us } => {
                    elapsed_total = elapsed_total.saturating_add(elapsed_us as u64);
                    if elapsed_us > diag.max_resume_us {
                        diag.max_resume_us = elapsed_us;
                    }
                    diag.resume_timeouts += 1;
                    diag.state = SubsystemState::TimedOut;
                    diag.last_fault_cycle = Some(cycle_id);
                    failures += 1;
                }
                StepResult::Veto { code, elapsed_us } | StepResult::Error { code, elapsed_us } => {
                    elapsed_total = elapsed_total.saturating_add(elapsed_us as u64);
                    diag.errors += 1;
                    diag.state = SubsystemState::Failed;
                    diag.last_fault_cycle = Some(cycle_id);
                    diag.last_error_code = code;
                    failures += 1;
                }
            }
        }

        (resumed, failures, elapsed_total)
    }
}

impl Default for SuspendOrchestrator {
    fn default() -> Self {
        Self::new()
    }
}

/// Number of hardware device classes tracked during a sleep soak run.
pub const SOAK_DEVICE_COUNT: usize = 6;

/// Hardware devices monitored for zero-loss recovery across sleep soak cycles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SoakDevice {
    Nvme = 0,
    Wifi = 1,
    Hda = 2,
    Igpu = 3,
    Rtx = 4,
    Usb = 5,
}

impl SoakDevice {
    pub const ALL: [SoakDevice; SOAK_DEVICE_COUNT] = [
        Self::Nvme,
        Self::Wifi,
        Self::Hda,
        Self::Igpu,
        Self::Rtx,
        Self::Usb,
    ];

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nvme => "nvme",
            Self::Wifi => "wifi",
            Self::Hda => "hda",
            Self::Igpu => "igpu",
            Self::Rtx => "rtx",
            Self::Usb => "usb",
        }
    }
}

/// Per-cycle bitmask of devices present before sleep and alive after wake.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceHealthMask {
    pub present: u8,
    pub alive: u8,
}

impl DeviceHealthMask {
    pub const fn new() -> Self {
        Self { present: 0, alive: 0 }
    }

    pub fn set(&mut self, dev: SoakDevice, present: bool, alive: bool) {
        let b = dev.bit();
        if present {
            self.present |= b;
        } else {
            self.present &= !b;
        }
        if present && alive {
            self.alive |= b;
        } else {
            self.alive &= !b;
        }
    }

    #[inline]
    pub const fn is_present(&self, dev: SoakDevice) -> bool {
        (self.present & dev.bit()) != 0
    }

    #[inline]
    pub const fn is_alive(&self, dev: SoakDevice) -> bool {
        (self.alive & dev.bit()) != 0
    }

    /// Mask of devices that were present at baseline / before sleep but failed to recover.
    #[inline]
    pub const fn lost_mask(&self) -> u8 {
        self.present & !self.alive
    }

    #[inline]
    pub const fn lost_count(&self) -> u32 {
        self.lost_mask().count_ones()
    }
}

/// Per-cycle summary emitted during a `sleep soak <cycles>` run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoakCycleReport {
    pub cycle: u32,
    pub target: SleepTarget,
    pub wake_source: Option<WakeSource>,
    pub elapsed_ms: u64,
    pub health: DeviceHealthMask,
    pub lost_this_cycle: u32,
    pub cumulative_lost: u64,
    pub clean: bool,
}

/// Zero-alloc soak progress tracker across `(nvme, wifi, hda, igpu, rtx, usb)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepSoakTracker {
    pub target_cycles: u32,
    pub completed: u32,
    pub clean_cycles: u32,
    pub failed_cycles: u32,
    pub baseline_present: u8,
    pub cumulative_lost: u64,
    pub device_losses: [u32; SOAK_DEVICE_COUNT],
    pub max_elapsed_ms: u64,
    pub last_wake: Option<WakeSource>,
}

impl SleepSoakTracker {
    pub const fn new(target_cycles: u32, baseline_present: u8) -> Self {
        Self {
            target_cycles,
            completed: 0,
            clean_cycles: 0,
            failed_cycles: 0,
            baseline_present,
            cumulative_lost: 0,
            device_losses: [0; SOAK_DEVICE_COUNT],
            max_elapsed_ms: 0,
            last_wake: None,
        }
    }

    pub fn record_cycle(
        &mut self,
        target: SleepTarget,
        wake_source: Option<WakeSource>,
        elapsed_ms: u64,
        mut health: DeviceHealthMask,
        sleep_ok: bool,
    ) -> SoakCycleReport {
        // Any device present in baseline must remain present & alive after every wake.
        health.present |= self.baseline_present;
        let lost_mask = health.lost_mask();
        let lost_this_cycle = lost_mask.count_ones();
        self.completed = self.completed.saturating_add(1);
        for dev in SoakDevice::ALL {
            if (lost_mask & dev.bit()) != 0 {
                self.device_losses[dev.index()] = self.device_losses[dev.index()].saturating_add(1);
            }
        }
        self.cumulative_lost = self.cumulative_lost.saturating_add(lost_this_cycle as u64);
        if elapsed_ms > self.max_elapsed_ms {
            self.max_elapsed_ms = elapsed_ms;
        }
        if let Some(w) = wake_source {
            self.last_wake = Some(w);
        }
        let clean = sleep_ok && lost_this_cycle == 0;
        if clean {
            self.clean_cycles = self.clean_cycles.saturating_add(1);
        } else {
            self.failed_cycles = self.failed_cycles.saturating_add(1);
        }
        SoakCycleReport {
            cycle: self.completed,
            target,
            wake_source,
            elapsed_ms,
            health,
            lost_this_cycle,
            cumulative_lost: self.cumulative_lost,
            clean,
        }
    }

    #[inline]
    pub const fn passed(&self) -> bool {
        self.completed == self.target_cycles
            && self.failed_cycles == 0
            && self.cumulative_lost == 0
    }
}

/// Zero-alloc kernel ring-buffer line scanner shared by Spindle's `sleep soak`
/// and host tests so emitted wake failure markers cannot cause false greens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SoakLogScan {
    pub present: DeviceHealthMask,
    pub faults: [u32; SOAK_DEVICE_COUNT],
    pub acpi_refused: u32,
}

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

impl SoakLogScan {
    pub const fn new() -> Self {
        Self {
            present: DeviceHealthMask::new(),
            faults: [0; SOAK_DEVICE_COUNT],
            acpi_refused: 0,
        }
    }

    pub fn feed_line(&mut self, line: &[u8]) {
        use SoakDevice as D;
        if has_bytes(line, b"[sexdrive.nvme.drive]") || has_bytes(line, b"[kernel.pci.nvme.found]") {
            self.present.set(D::Nvme, true, true);
        }
        if has_bytes(line, b"[wifi.chip]") || has_bytes(line, b"[wifi.ready]") || has_bytes(line, b"[sexnet.wifi.") {
            self.present.set(D::Wifi, true, true);
        }
        if has_bytes(line, b"[bell.hda.ready]") || has_bytes(line, b"[bell.hda.codec]") || has_bytes(line, b"[bell.acp") {
            self.present.set(D::Hda, true, true);
        }
        if has_bytes(line, b"[display.intel") || has_bytes(line, b"[display.amd") {
            self.present.set(D::Igpu, true, true);
        }
        if has_bytes(line, b"[nvidia.gpu]") || has_bytes(line, b"[nvidia.rm.ready]") {
            self.present.set(D::Rtx, true, true);
        }
        if has_bytes(line, b"[sexusb.xhci.") || has_bytes(line, b"[usb.host.controller.found]") || has_bytes(line, b"[sexusb.controllers]") {
            self.present.set(D::Usb, true, true);
        }

        if has_bytes(line, b"[sexdrive.nvme.reprovision.err]")
            || (has_bytes(line, b"[sexdrive.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=2 "))
        {
            self.faults[D::Nvme.index()] = self.faults[D::Nvme.index()].saturating_add(1);
        }
        if (has_bytes(line, b"[sexnet.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[wifi.sleep]") && has_bytes(line, b"ok=0"))
            || has_bytes(line, b"[wifi.failed]")
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=13 "))
        {
            self.faults[D::Wifi.index()] = self.faults[D::Wifi.index()].saturating_add(1);
        }
        if (has_bytes(line, b"[bell.sleep]") && has_bytes(line, b"ok=0"))
            || has_bytes(line, b"[bell.hda.resume.fail]")
            || (has_bytes(line, b"[bell.acp.sleep]") && has_bytes(line, b"ok=false"))
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=10 "))
        {
            self.faults[D::Hda.index()] = self.faults[D::Hda.index()].saturating_add(1);
        }
        if (has_bytes(line, b"[display.intel.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[display.amd.backlight.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[sexdisplay.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=1 "))
        {
            self.faults[D::Igpu.index()] = self.faults[D::Igpu.index()].saturating_add(1);
        }
        if has_bytes(line, b"[nvidia.sleep] wake_fault=")
            || (has_bytes(line, b"[nvidia.sleep]") && has_bytes(line, b"ok=0"))
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=53 "))
        {
            self.faults[D::Rtx.index()] = self.faults[D::Rtx.index()].saturating_add(1);
        }
        if (has_bytes(line, b"[sexusb.xhci.crs]") && has_bytes(line, b"running=0"))
            || (has_bytes(line, b"[sexusb.sleep]") && (has_bytes(line, b"running=0") || has_bytes(line, b"ok=0")))
            || (has_bytes(line, b"[service.restarted]") && has_bytes(line, b"pd=5 "))
        {
            self.faults[D::Usb.index()] = self.faults[D::Usb.index()].saturating_add(1);
        }
        if has_bytes(line, b"[sexacpi.suspend.refused]") {
            self.acpi_refused = self.acpi_refused.saturating_add(1);
        }
    }

    pub fn health_delta(&self, prev: &Self, baseline: DeviceHealthMask, timed_out: bool) -> (DeviceHealthMask, bool) {
        let mut health = DeviceHealthMask::new();
        for d in SoakDevice::ALL {
            let p = baseline.is_present(d);
            let faulted = timed_out || self.faults[d.index()] > prev.faults[d.index()];
            health.set(d, p, p && !faulted);
        }
        let refused = self.acpi_refused > prev.acpi_refused;
        (health, refused)
    }
}

/// Pure clamshell lid-close sleep policy:
/// - Triggers only on an open->closed edge (`prev != Some(false) && lid_open == Some(false)`).
/// - Respects user preference (`lid_sleep_enabled`).
/// - Suppresses lid suspend when docked with an external display (`docked_external_display && docked_lid_override`).
#[inline]
pub const fn should_suspend_on_lid_edge(
    prev_lid_open: Option<bool>,
    lid_open: Option<bool>,
    lid_sleep_enabled: bool,
    docked_external_display: bool,
    docked_lid_override: bool,
) -> bool {
    let closed_edge = !matches!(prev_lid_open, Some(false)) && matches!(lid_open, Some(false));
    if !closed_edge || !lid_sleep_enabled {
        return false;
    }
    !(docked_external_display && docked_lid_override)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixed-capacity trace log for verifying exact suspend/resume sequences without alloc.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TraceOp {
        Suspend(Subsystem),
        Sleep(SleepTarget),
        Resume(Subsystem),
    }

    struct TraceLog {
        entries: [Option<TraceOp>; 64],
        len: usize,
    }

    impl TraceLog {
        const fn new() -> Self {
            Self {
                entries: [None; 64],
                len: 0,
            }
        }

        fn push(&mut self, op: TraceOp) {
            if self.len < self.entries.len() {
                self.entries[self.len] = Some(op);
                self.len += 1;
            }
        }

        fn clear(&mut self) {
            self.len = 0;
        }

        fn slice(&self) -> &[Option<TraceOp>] {
            &self.entries[..self.len]
        }
    }

    /// Deterministic mock platform supporting fault injection, spurious wakes, and order tracing.
    struct MockPlatform {
        trace: TraceLog,
        suspend_results: [StepResult; SUBSYSTEM_COUNT],
        resume_results: [StepResult; SUBSYSTEM_COUNT],
        wake_queue: [WakeEvent; 16],
        wake_len: usize,
        wake_cursor: usize,
        sleep_entries: u64,
        clock_us: u64,
    }

    impl MockPlatform {
        fn new() -> Self {
            Self {
                trace: TraceLog::new(),
                suspend_results: [StepResult::Ok { elapsed_us: 1_000 }; SUBSYSTEM_COUNT],
                resume_results: [StepResult::Ok { elapsed_us: 1_500 }; SUBSYSTEM_COUNT],
                wake_queue: [WakeEvent {
                    source: WakeSource::Lid,
                    timestamp_us: 0,
                    raw_vector: 0,
                }; 16],
                wake_len: 0,
                wake_cursor: 0,
                sleep_entries: 0,
                clock_us: 10_000,
            }
        }

        fn set_wake_sequence(&mut self, events: &[WakeEvent]) {
            assert!(events.len() <= self.wake_queue.len());
            for (i, &ev) in events.iter().enumerate() {
                self.wake_queue[i] = ev;
            }
            self.wake_len = events.len();
            self.wake_cursor = 0;
        }

        fn set_single_wake(&mut self, source: WakeSource, vector: u32) {
            self.clock_us += 50_000;
            self.set_wake_sequence(&[WakeEvent {
                source,
                timestamp_us: self.clock_us,
                raw_vector: vector,
            }]);
        }
    }

    impl PlatformOps for MockPlatform {
        fn suspend_subsystem(
            &mut self,
            subsystem: Subsystem,
            _target: SleepTarget,
            _timeout_us: u32,
        ) -> StepResult {
            self.trace.push(TraceOp::Suspend(subsystem));
            self.suspend_results[subsystem.index()]
        }

        fn resume_subsystem(
            &mut self,
            subsystem: Subsystem,
            _target: SleepTarget,
            _timeout_us: u32,
        ) -> StepResult {
            self.trace.push(TraceOp::Resume(subsystem));
            self.resume_results[subsystem.index()]
        }

        fn enter_sleep(&mut self, target: SleepTarget) -> WakeEvent {
            self.trace.push(TraceOp::Sleep(target));
            self.sleep_entries += 1;
            if self.wake_len == 0 {
                self.clock_us += 100_000;
                return WakeEvent {
                    source: WakeSource::PowerButton,
                    timestamp_us: self.clock_us,
                    raw_vector: 0x01,
                };
            }
            let idx = if self.wake_cursor < self.wake_len {
                let c = self.wake_cursor;
                self.wake_cursor += 1;
                c
            } else {
                self.wake_len - 1
            };
            self.wake_queue[idx]
        }
    }

    #[test]
    fn dag_resolves_canonical_order_and_exact_reverse_resume() {
        let mut orch = SuspendOrchestrator::new();
        let expected_suspend = [
            Subsystem::Apps,
            Subsystem::Network,
            Subsystem::Usb,
            Subsystem::Audio,
            Subsystem::Display,
            Subsystem::Gpu,
            Subsystem::Nvme,
        ];
        let expected_resume = [
            Subsystem::Nvme,
            Subsystem::Gpu,
            Subsystem::Display,
            Subsystem::Audio,
            Subsystem::Usb,
            Subsystem::Network,
            Subsystem::Apps,
        ];

        assert_eq!(orch.suspend_order(), &expected_suspend);
        assert_eq!(orch.resume_order(), expected_resume);

        let mut plat = MockPlatform::new();
        plat.set_single_wake(WakeSource::Lid, 0x10);
        let report = orch.run_cycle(&mut plat, SleepTarget::S0ix);

        assert_eq!(report.outcome, CycleOutcome::Completed);
        assert_eq!(report.suspended_count, SUBSYSTEM_COUNT as u8);
        assert_eq!(report.resumed_count, SUBSYSTEM_COUNT as u8);
        assert_eq!(orch.state(), OrchestratorState::Awake);

        // Verify exact trace: 7 suspends, 1 sleep, 7 reverse resumes.
        let trace = plat.trace.slice();
        assert_eq!(trace.len(), 15);
        for (i, &sub) in expected_suspend.iter().enumerate() {
            assert_eq!(trace[i], Some(TraceOp::Suspend(sub)));
        }
        assert_eq!(trace[7], Some(TraceOp::Sleep(SleepTarget::S0ix)));
        for (i, &sub) in expected_resume.iter().enumerate() {
            assert_eq!(trace[8 + i], Some(TraceOp::Resume(sub)));
        }
    }

    #[test]
    fn dag_detects_cycles_and_self_dependencies() {
        let mut self_dep = SuspendDag::empty();
        assert_eq!(
            self_dep.add_edge(Subsystem::Gpu, Subsystem::Gpu),
            Err(DagError::SelfDependency(Subsystem::Gpu))
        );

        let mut cyclic = SuspendDag::empty();
        assert!(cyclic.add_edge(Subsystem::Display, Subsystem::Gpu).is_ok());
        assert!(cyclic.add_edge(Subsystem::Gpu, Subsystem::Nvme).is_ok());
        assert!(cyclic.add_edge(Subsystem::Nvme, Subsystem::Display).is_ok());
        assert_eq!(cyclic.resolve_suspend_order(), Err(DagError::CycleDetected));
        assert_eq!(
            SuspendOrchestrator::with_dag(cyclic, OrchestratorConfig::new()).err(),
            Some(DagError::CycleDetected)
        );
    }

    #[test]
    fn mid_suspend_veto_rolls_back_only_suspended_subsystems_in_reverse() {
        let mut orch = SuspendOrchestrator::new();
        let mut plat = MockPlatform::new();
        // Display vetoes suspend (e.g., DRM flip in progress).
        plat.suspend_results[Subsystem::Display.index()] = StepResult::Veto {
            code: 0x0016,
            elapsed_us: 400,
        };

        let report = orch.run_cycle(&mut plat, SleepTarget::S3);

        assert_eq!(
            report.outcome,
            CycleOutcome::Aborted {
                reason: AbortReason::Veto {
                    subsystem: Subsystem::Display,
                    code: 0x0016,
                },
                rolled_back: 4,
                rollback_failures: 0,
            }
        );
        assert_eq!(report.wake_event, None);
        assert_eq!(plat.sleep_entries, 0);
        assert_eq!(orch.state(), OrchestratorState::Awake);
        assert_eq!(orch.counters().aborted_veto, 1);
        assert_eq!(orch.counters().rollbacks, 1);
        assert_eq!(orch.diag(Subsystem::Display).vetoes, 1);
        assert_eq!(orch.diag(Subsystem::Display).state, SubsystemState::Awake);
        assert_eq!(orch.diag(Subsystem::Gpu).suspend_ok, 0);
        assert_eq!(orch.diag(Subsystem::Nvme).suspend_ok, 0);

        // Exact trace: Apps, Network, Usb, Audio suspend -> Display vetoes ->
        // Audio, Usb, Network, Apps resume (Display/Gpu/Nvme NEVER resumed).
        let expected = [
            Some(TraceOp::Suspend(Subsystem::Apps)),
            Some(TraceOp::Suspend(Subsystem::Network)),
            Some(TraceOp::Suspend(Subsystem::Usb)),
            Some(TraceOp::Suspend(Subsystem::Audio)),
            Some(TraceOp::Suspend(Subsystem::Display)),
            Some(TraceOp::Resume(Subsystem::Audio)),
            Some(TraceOp::Resume(Subsystem::Usb)),
            Some(TraceOp::Resume(Subsystem::Network)),
            Some(TraceOp::Resume(Subsystem::Apps)),
        ];
        assert_eq!(plat.trace.slice(), &expected);
    }

    #[test]
    fn timeout_rollback_records_stuck_subsystem_diagnostics() {
        let cfg = OrchestratorConfig::new().with_suspend_timeout(Subsystem::Gpu, 100_000);
        let mut orch = SuspendOrchestrator::with_config(cfg);
        let mut plat = MockPlatform::new();

        // GPU hangs during suspend.
        plat.suspend_results[Subsystem::Gpu.index()] = StepResult::Timeout {
            elapsed_us: 100_000,
        };

        let report = orch.run_cycle(&mut plat, SleepTarget::S0ix);

        assert_eq!(
            report.outcome,
            CycleOutcome::Aborted {
                reason: AbortReason::Timeout {
                    subsystem: Subsystem::Gpu,
                    elapsed_us: 100_000,
                    budget_us: 100_000,
                },
                rolled_back: 5,
                rollback_failures: 0,
            }
        );
        assert_eq!(plat.sleep_entries, 0);
        assert_eq!(orch.counters().aborted_timeout, 1);
        assert_eq!(orch.counters().rollbacks, 1);

        let gpu_diag = orch.diag(Subsystem::Gpu);
        assert_eq!(gpu_diag.state, SubsystemState::TimedOut);
        assert_eq!(gpu_diag.suspend_timeouts, 1);
        assert_eq!(gpu_diag.last_fault_cycle, Some(1));
        assert!(gpu_diag.is_suspect());
        assert_eq!(orch.worst_stuck_subsystem().map(|d| d.subsystem), Some(Subsystem::Gpu));

        let mut stuck = [Subsystem::Apps; SUBSYSTEM_COUNT];
        let stuck_n = orch.collect_stuck_subsystems(&mut stuck);
        assert_eq!(stuck_n, 1);
        assert_eq!(stuck[0], Subsystem::Gpu);

        // Verify exact reverse rollback of the 5 subsystems before GPU.
        let expected = [
            Some(TraceOp::Suspend(Subsystem::Apps)),
            Some(TraceOp::Suspend(Subsystem::Network)),
            Some(TraceOp::Suspend(Subsystem::Usb)),
            Some(TraceOp::Suspend(Subsystem::Audio)),
            Some(TraceOp::Suspend(Subsystem::Display)),
            Some(TraceOp::Suspend(Subsystem::Gpu)),
            Some(TraceOp::Resume(Subsystem::Display)),
            Some(TraceOp::Resume(Subsystem::Audio)),
            Some(TraceOp::Resume(Subsystem::Usb)),
            Some(TraceOp::Resume(Subsystem::Network)),
            Some(TraceOp::Resume(Subsystem::Apps)),
        ];
        assert_eq!(plat.trace.slice(), &expected);
    }

    #[test]
    fn over_budget_ok_triggers_timeout_and_resumes_slow_subsystem_too() {
        let cfg = OrchestratorConfig::new().with_suspend_timeout(Subsystem::Usb, 5_000);
        let mut orch = SuspendOrchestrator::with_config(cfg);
        let mut plat = MockPlatform::new();

        // USB eventually returned Ok, but took 12 ms (> 5 ms budget).
        plat.suspend_results[Subsystem::Usb.index()] = StepResult::Ok { elapsed_us: 12_000 };

        let report = orch.run_cycle(&mut plat, SleepTarget::S0ix);
        assert_eq!(
            report.outcome,
            CycleOutcome::Aborted {
                reason: AbortReason::Timeout {
                    subsystem: Subsystem::Usb,
                    elapsed_us: 12_000,
                    budget_us: 5_000,
                },
                rolled_back: 3,
                rollback_failures: 0,
            }
        );
        // Because USB actually entered suspended state, rollback resumes Usb -> Network -> Apps.
        let expected = [
            Some(TraceOp::Suspend(Subsystem::Apps)),
            Some(TraceOp::Suspend(Subsystem::Network)),
            Some(TraceOp::Suspend(Subsystem::Usb)),
            Some(TraceOp::Resume(Subsystem::Usb)),
            Some(TraceOp::Resume(Subsystem::Network)),
            Some(TraceOp::Resume(Subsystem::Apps)),
        ];
        assert_eq!(plat.trace.slice(), &expected);
        assert_eq!(orch.diag(Subsystem::Usb).suspend_timeouts, 1);
    }

    #[test]
    fn spurious_wakes_reenter_sleep_until_valid_wake_or_cap() {
        let cfg = OrchestratorConfig::new()
            .with_wake_mask(WakeMask::ALL.without(WakeSource::Pme))
            .with_max_spurious_reentries(3);
        let mut orch = SuspendOrchestrator::with_config(cfg);
        let mut plat = MockPlatform::new();

        // Two spurious wakes + one masked PME wake -> absorbed; 4th is Keyboard -> accepted!
        plat.set_wake_sequence(&[
            WakeEvent {
                source: WakeSource::Spurious,
                timestamp_us: 1_000,
                raw_vector: 0,
            },
            WakeEvent {
                source: WakeSource::Pme,
                timestamp_us: 2_000,
                raw_vector: 0x44,
            },
            WakeEvent {
                source: WakeSource::Spurious,
                timestamp_us: 3_000,
                raw_vector: 0,
            },
            WakeEvent {
                source: WakeSource::Keyboard,
                timestamp_us: 4_000,
                raw_vector: 0x21,
            },
        ]);

        let report = orch.run_cycle(&mut plat, SleepTarget::S0ix);
        assert_eq!(report.outcome, CycleOutcome::Completed);
        assert!(!report.forced_wake_from_spurious);
        assert_eq!(report.spurious_wakes_in_cycle, 3);
        assert_eq!(
            report.wake_event.map(|w| w.source),
            Some(WakeSource::Keyboard)
        );
        assert_eq!(plat.sleep_entries, 4);
        assert_eq!(orch.wake_attribution().spurious, 2);
        assert_eq!(orch.wake_attribution().pme, 1);
        assert_eq!(orch.wake_attribution().masked_ignored, 1);
        assert_eq!(orch.wake_attribution().keyboard, 1);

        // Now exceed the cap (4 consecutive spurious wakes with cap=3) -> forced wake.
        plat.trace.clear();
        plat.set_wake_sequence(&[WakeEvent {
            source: WakeSource::Spurious,
            timestamp_us: 9_000,
            raw_vector: 0xFF,
        }]);
        let report2 = orch.run_cycle(&mut plat, SleepTarget::S0ix);
        assert_eq!(report2.outcome, CycleOutcome::Completed);
        assert!(report2.forced_wake_from_spurious);
        assert_eq!(report2.spurious_wakes_in_cycle, 4);
        assert_eq!(orch.counters().forced_wakes_from_spurious, 1);
    }

    #[test]
    fn degraded_resume_still_resumes_all_subsystems_and_resets_streak() {
        let mut orch = SuspendOrchestrator::new();
        let mut plat = MockPlatform::new();

        // One clean cycle first.
        plat.set_single_wake(WakeSource::Lid, 0x10);
        assert_eq!(
            orch.run_cycle(&mut plat, SleepTarget::S0ix).outcome,
            CycleOutcome::Completed
        );
        assert_eq!(orch.counters().consecutive_clean, 1);

        // Next cycle: Audio times out on resume, but Usb, Network, Apps still resume.
        plat.trace.clear();
        plat.resume_results[Subsystem::Audio.index()] = StepResult::Timeout {
            elapsed_us: 500_000,
        };
        plat.set_single_wake(WakeSource::Rtc, 0x08);
        let report = orch.run_cycle(&mut plat, SleepTarget::S0ix);

        assert_eq!(
            report.outcome,
            CycleOutcome::CompletedDegraded { resume_failures: 1 }
        );
        assert_eq!(report.resumed_count, SUBSYSTEM_COUNT as u8);
        assert_eq!(orch.counters().completed_degraded, 1);
        assert_eq!(orch.counters().consecutive_clean, 0);
        assert_eq!(orch.counters().max_consecutive_clean, 1);
        assert_eq!(orch.diag(Subsystem::Audio).resume_timeouts, 1);
        assert_eq!(
            orch.worst_stuck_subsystem().map(|d| d.subsystem),
            Some(Subsystem::Audio)
        );
    }

    #[test]
    fn soak_100_consecutive_sleep_wake_cycles() {
        let mut orch = SuspendOrchestrator::new();
        let mut plat = MockPlatform::new();

        let wake_sources = [
            WakeSource::Lid,
            WakeSource::PowerButton,
            WakeSource::Keyboard,
            WakeSource::Rtc,
            WakeSource::Pme,
        ];
        let expected_suspend = *orch.suspend_order();
        let expected_resume = orch.resume_order();

        for cycle in 0..100u64 {
            plat.trace.clear();
            let src = wake_sources[(cycle as usize) % wake_sources.len()];
            let target = if cycle % 2 == 0 {
                SleepTarget::S0ix
            } else {
                SleepTarget::S3
            };
            plat.set_single_wake(src, (cycle as u32) + 1);

            let report = orch.run_cycle(&mut plat, target);

            assert_eq!(report.cycle_id, cycle + 1);
            assert_eq!(report.target, target);
            assert_eq!(report.outcome, CycleOutcome::Completed);
            assert_eq!(report.wake_event.map(|w| w.source), Some(src));
            assert_eq!(report.suspended_count, SUBSYSTEM_COUNT as u8);
            assert_eq!(report.resumed_count, SUBSYSTEM_COUNT as u8);
            assert_eq!(orch.state(), OrchestratorState::Awake);

            // Verify strict suspend & reverse-resume ordering on every single cycle.
            let trace = plat.trace.slice();
            assert_eq!(trace.len(), SUBSYSTEM_COUNT * 2 + 1);
            for (i, &sub) in expected_suspend.iter().enumerate() {
                assert_eq!(trace[i], Some(TraceOp::Suspend(sub)));
            }
            assert_eq!(trace[SUBSYSTEM_COUNT], Some(TraceOp::Sleep(target)));
            for (i, &sub) in expected_resume.iter().enumerate() {
                assert_eq!(trace[SUBSYSTEM_COUNT + 1 + i], Some(TraceOp::Resume(sub)));
            }
        }

        // Verify M1 exit gate counters and wake attribution across all 100 cycles.
        let c = orch.counters();
        assert_eq!(c.attempts, 100);
        assert_eq!(c.completed_clean, 100);
        assert_eq!(c.consecutive_clean, 100);
        assert_eq!(c.max_consecutive_clean, 100);
        assert_eq!(c.completed_degraded, 0);
        assert_eq!(c.aborted_veto, 0);
        assert_eq!(c.aborted_timeout, 0);
        assert_eq!(c.aborted_error, 0);
        assert_eq!(c.rollbacks, 0);

        let w = orch.wake_attribution();
        assert_eq!(w.total(), 100);
        assert_eq!(w.lid, 20);
        assert_eq!(w.power_button, 20);
        assert_eq!(w.keyboard, 20);
        assert_eq!(w.rtc, 20);
        assert_eq!(w.pme, 20);
        assert_eq!(w.spurious, 0);
        assert_eq!(w.history_len(), WAKE_HISTORY_LEN);
        assert_eq!(w.history_get(0).map(|r| r.cycle_id), Some(85));
        assert_eq!(
            w.history_get(WAKE_HISTORY_LEN - 1).map(|r| r.cycle_id),
            Some(100)
        );

        // Every subsystem cleanly suspended and resumed 100 times with zero faults.
        assert_eq!(orch.worst_stuck_subsystem(), None);
        for &sub in &Subsystem::ALL {
            let d = orch.diag(sub);
            assert_eq!(d.state, SubsystemState::Awake);
            assert_eq!(d.suspend_ok, 100);
            assert_eq!(d.resume_ok, 100);
            assert_eq!(d.total_timeouts(), 0);
            assert_eq!(d.errors, 0);
            assert!(!d.is_suspect());
        }
    }

    #[test]
    fn soak_tracker_100_cycles_tracks_all_six_devices_and_detects_loss() {
        let mut baseline = DeviceHealthMask::new();
        for dev in SoakDevice::ALL {
            baseline.set(dev, true, true);
        }
        let mut tracker = SleepSoakTracker::new(100, baseline.present);
        for c in 0..100u32 {
            let tgt = if c % 2 == 0 { SleepTarget::S0ix } else { SleepTarget::S3 };
            let rep = tracker.record_cycle(tgt, Some(WakeSource::Rtc), 120, baseline, true);
            assert!(rep.clean);
            assert_eq!(rep.lost_this_cycle, 0);
            assert_eq!(rep.cumulative_lost, 0);
        }
        assert!(tracker.passed());
        assert_eq!(tracker.clean_cycles, 100);
        assert_eq!(tracker.failed_cycles, 0);

        // Fault check: if HDA or Wi-Fi fails to recover after wake, lost_count > 0.
        let mut fault = SleepSoakTracker::new(2, baseline.present);
        fault.record_cycle(SleepTarget::S3, Some(WakeSource::Lid), 80, baseline, true);
        let mut degraded = baseline;
        degraded.set(SoakDevice::Hda, true, false);
        degraded.set(SoakDevice::Wifi, false, false);
        let r2 = fault.record_cycle(SleepTarget::S3, Some(WakeSource::Lid), 90, degraded, true);
        assert!(!r2.clean);
        assert_eq!(r2.lost_this_cycle, 2);
        assert_eq!(fault.device_losses[SoakDevice::Hda.index()], 1);
        assert_eq!(fault.device_losses[SoakDevice::Wifi.index()], 1);
        assert!(!fault.passed());
    }

    #[test]
    fn clamshell_lid_policy_respects_docked_external_display_override() {
        // Normal laptop: open -> closed suspends.
        assert!(should_suspend_on_lid_edge(Some(true), Some(false), true, false, true));
        // Already closed: no edge re-trigger.
        assert!(!should_suspend_on_lid_edge(Some(false), Some(false), true, false, true));
        // Docked with external display + override enabled: stays awake.
        assert!(!should_suspend_on_lid_edge(Some(true), Some(false), true, true, true));
        // Docked with override disabled: still suspends.
        assert!(should_suspend_on_lid_edge(Some(true), Some(false), true, true, false));
        // User disabled lid sleep: stays awake.
        assert!(!should_suspend_on_lid_edge(Some(true), Some(false), false, false, true));
    }

    #[test]
    fn soak_log_scan_catches_real_ok0_resume_failures_and_acp_baseline() {
        let mut base = SoakLogScan::new();
        for line in [
            b"[sexdrive.nvme.drive] disk=0".as_slice(),
            b"[wifi.chip] vendor=0x8086".as_slice(),
            b"[bell.acp] card=0".as_slice(),
            b"[display.amd] panel=1".as_slice(),
            b"[nvidia.gpu] vendor=0x10de".as_slice(),
            b"[sexusb.xhci.running] ports=4".as_slice(),
        ] {
            base.feed_line(line);
        }
        for d in SoakDevice::ALL {
            assert!(base.present.is_present(d), "missing baseline {:?}", d);
        }

        // Exact failure strings emitted by all 6 drivers + sexacpi refused must register.
        let mut after = base;
        for bad in [
            b"[sexdrive.sleep] disk=nvme asleep=0 d0=1 ok=0".as_slice(),
            b"[sexnet.sleep] asleep=0 ok=0 d0=0 wifi=0".as_slice(),
            b"[bell.sleep] asleep=0 ok=0 codec_groups=0".as_slice(),
            b"[display.intel.sleep] asleep=0 ok=0 edp=1 panel_power=0 backlight=0".as_slice(),
            b"[nvidia.sleep] wake_fault=bar0_lost recovery=Recovered".as_slice(),
            b"[sexusb.sleep] asleep=0 ok=0 running=0 devices=2 ports=1".as_slice(),
            b"[sexacpi.suspend.refused] target=s3 reason=s3_unavailable".as_slice(),
        ] {
            after.feed_line(bad);
        }
        let (health, refused) = after.health_delta(&base, base.present, false);
        assert!(refused);
        assert_eq!(health.lost_count(), 6, "all 6 resume failures must trigger lost > 0");
    }
}
