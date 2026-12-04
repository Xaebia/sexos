// SPDX-License-Identifier: GPL-3.0-only
//! Heterogeneous P-Core / E-Core Energy-Aware Microkernel Scheduler.
//!
//! Pure-Rust `#![no_std]`, `#![forbid(unsafe_code)]`, zero-dependency,
//! integer-only (`+soft-float` safe) scheduler for asymmetric Performance /
//! Efficiency microkernel topologies (up to 64 cores):
//!
//! - **Core topology**: `CoreKind::Performance` and `CoreKind::Efficiency`
//!   described by `CoreDescriptor` (`core_id`, `kind`, `max_freq_mhz`,
//!   `thermal_throttled`, `online`).
//! - **Task classes**:
//!   - `SchedClass::HardRealtime { period_us, runtime_us, deadline_us }`
//!   - `SchedClass::InteractiveUi` (240 Hz display / input / audio responsiveness)
//!   - `SchedClass::Normal`
//!   - `SchedClass::BackgroundEfficiency` (indexing / compaction / OTA)
//! - **Placement & EDF dispatch**:
//!   - Routes `HardRealtime` and `InteractiveUi` onto the least-loaded
//!     non-throttled P-core.
//!   - Dispatches `HardRealtime` tasks in Earliest-Deadline-First (EDF) order.
//!   - Enforces integer admission control capping `HardRealtime` utilization at
//!     `<= 800` permille (`80%`) per core so `Normal` and `InteractiveUi` tasks
//!     never starve.
//!   - Routes `BackgroundEfficiency` onto E-cores, falling back to P-cores only
//!     when no online E-core is eligible.
//! - **Thermal throttle evacuation**:
//!   - Migrates non-pinned tasks off a thermally throttled P-core onto healthy
//!     P-cores while strictly honoring explicit `affinity_mask`.
//! - **Tickless idle calculation**:
//!   - Computes per-core `next_wake_us`, `idle_duration_us`, and deep C-state
//!     target (`C0Active`, `C1Halt`, `C3Sleep`, `C6DeepPowerDown`).

#![forbid(unsafe_code)]

/// Maximum number of logical CPU cores supported (indexed `0..64`, matching a `u64` affinity mask).
pub const MAX_CORES: usize = 64;

/// Maximum number of concurrent tasks tracked in the fixed-capacity scheduler table.
pub const MAX_TASKS: usize = 256;

/// Maximum aggregate `HardRealtime` utilization per core in permille (800 = 80.0%).
///
/// Reserving at least 200 permille guarantees `InteractiveUi` and `Normal` tasks
/// never suffer starvation on P-cores.
pub const MAX_RT_UTIL_PERMILLE: u32 = 800;

/// Affinity mask permitting execution on any online core.
pub const AFFINITY_ANY: u64 = u64::MAX;

/// Nominal frame period for 240 Hz display / interactive UI pipelines (`1_000_000 / 240 = 4_166 us`).
pub const DISPLAY_240HZ_PERIOD_US: u64 = 4_166;

/// Nominal low-latency audio quantum (128 samples at 48 kHz = `2_667 us`).
pub const AUDIO_QUANTUM_PERIOD_US: u64 = 2_667;

/// Minimum idle duration (us) to enter `C3Sleep`.
pub const C3_MIN_IDLE_US: u64 = 100;

/// Minimum idle duration (us) to enter `C6DeepPowerDown`.
pub const C6_MIN_IDLE_US: u64 = 1_000;

/// Synthetic load weight contributed by an `InteractiveUi` task for load balancing.
const INTERACTIVE_UI_LOAD_WEIGHT: u32 = 120;

/// Synthetic load weight contributed by a `Normal` task for load balancing.
const NORMAL_LOAD_WEIGHT: u32 = 80;

/// Synthetic load weight contributed by a `BackgroundEfficiency` task for load balancing.
const BACKGROUND_LOAD_WEIGHT: u32 = 40;

/// Heterogeneous CPU core microarchitecture class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKind {
    /// High-IPC, high-clock performance core (P-core).
    Performance,
    /// Power-optimized efficiency core (E-core).
    Efficiency,
}

/// Static and dynamic descriptor for a single logical CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreDescriptor {
    /// Logical core identifier in `0..MAX_CORES`.
    pub core_id: u8,
    /// Core microarchitecture kind (P-core or E-core).
    pub kind: CoreKind,
    /// Maximum turbo/nominal frequency in MHz (used for tie-breaking).
    pub max_freq_mhz: u32,
    /// Whether hardware thermal telemetry currently marks this core throttled.
    pub thermal_throttled: bool,
    /// Whether this core is online and eligible to execute tasks.
    pub online: bool,
}

/// Scheduling class controlling core placement, admission control, and dispatch priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedClass {
    /// Periodic hard real-time task scheduled by Earliest-Deadline-First (EDF)
    /// with strict `<= 800` permille admission control.
    HardRealtime {
        /// Period between consecutive releases in microseconds (`> 0`).
        period_us: u64,
        /// Worst-case execution time per period in microseconds (`> 0`).
        runtime_us: u64,
        /// Relative deadline from release in microseconds (`runtime_us <= deadline_us <= period_us`).
        deadline_us: u64,
    },
    /// Latency-sensitive 240 Hz display, input, and audio UI work routed to P-cores.
    InteractiveUi,
    /// General-purpose interactive/compute workload.
    Normal,
    /// Energy-opportunistic background work (indexing, compaction, OTA) routed to E-cores.
    BackgroundEfficiency,
}

impl SchedClass {
    /// Returns the integer utilization in permille (0..=1000) for `HardRealtime` tasks
    /// using ceiling division so admission control never under-accounts utilization.
    /// Returns `0` for non-RT classes.
    #[inline]
    pub const fn rt_util_permille(&self) -> u32 {
        match *self {
            SchedClass::HardRealtime {
                period_us,
                runtime_us,
                ..
            } => {
                if period_us == 0 {
                    return 1001;
                }
                let num = (runtime_us as u128) * 1000u128;
                let den = period_us as u128;
                let ceil_val = (num + den - 1) / den;
                if ceil_val > 1001 {
                    1001
                } else {
                    ceil_val as u32
                }
            }
            SchedClass::InteractiveUi | SchedClass::Normal | SchedClass::BackgroundEfficiency => 0,
        }
    }

    /// Returns the load-balancing weight used to select the least-loaded core.
    #[inline]
    pub const fn load_weight(&self) -> u32 {
        match *self {
            SchedClass::HardRealtime { .. } => self.rt_util_permille(),
            SchedClass::InteractiveUi => INTERACTIVE_UI_LOAD_WEIGHT,
            SchedClass::Normal => NORMAL_LOAD_WEIGHT,
            SchedClass::BackgroundEfficiency => BACKGROUND_LOAD_WEIGHT,
        }
    }

    /// Returns the dispatch priority tier (lower number = higher priority).
    #[inline]
    const fn priority_tier(&self) -> u8 {
        match *self {
            SchedClass::HardRealtime { .. } => 0,
            SchedClass::InteractiveUi => 1,
            SchedClass::Normal => 2,
            SchedClass::BackgroundEfficiency => 3,
        }
    }
}

/// Execution state of a scheduled task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    /// Ready to execute immediately on its assigned core.
    Runnable,
    /// Blocked/sleeping until `wake_at_us` (monotonic microseconds).
    Sleeping { wake_at_us: u64 },
}

/// Target hardware C-state computed from a core's tickless idle window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CStateTarget {
    /// Core has runnable work and must remain active.
    C0Active,
    /// Short idle window (`1..100 us`): fast-wake clock-gated halt.
    C1Halt,
    /// Medium idle window (`100..1000 us`): deeper sleep retaining L1/L2 coherency.
    C3Sleep,
    /// Long or indefinite idle window (`>= 1000 us` or no scheduled wakes): deep power-down.
    C6DeepPowerDown,
}

/// Tickless idle computation result for a single online core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TicklessIdlePlan {
    /// Logical core ID.
    pub core_id: u8,
    /// Next timestamp (us) at which this core must wake, or `None` for indefinite sleep.
    pub next_wake_us: Option<u64>,
    /// Idle duration from `now_us` until `next_wake_us`, or `None` if indefinite.
    pub idle_duration_us: Option<u64>,
    /// Recommended hardware C-state for the computed idle window.
    pub target_cstate: CStateTarget,
}

/// Summary of task migrations triggered by thermal throttling or core hot-unplug.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MigrationSummary {
    /// Core that triggered evacuation.
    pub source_core: u8,
    /// Number of tasks migrated to another eligible core.
    pub migrated: usize,
    /// Number of tasks retained because they are explicitly pinned to `source_core`.
    pub pinned_kept: usize,
    /// Number of non-pinned tasks that could not migrate (no healthy/eligible target).
    pub unmovable: usize,
}

/// Point-in-time load and health snapshot for a single core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreLoadSnapshot {
    pub core_id: u8,
    pub kind: CoreKind,
    pub online: bool,
    pub thermal_throttled: bool,
    pub rt_util_permille: u32,
    pub total_load: u32,
    pub task_count: u16,
    pub runnable_count: u16,
}

/// Descriptor for an admitted task inside [`PeCoreScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedTask {
    /// Unique non-zero task identifier.
    pub task_id: u32,
    /// Scheduling class.
    pub class: SchedClass,
    /// Bitmask of allowed logical core IDs (bit `i` == `core_id i`).
    pub affinity_mask: u64,
    /// Core currently owning this task.
    pub assigned_core: u8,
    /// Current runnable/sleeping state.
    pub state: TaskState,
    /// Monotonic release timestamp in microseconds.
    pub last_release_us: u64,
    /// Absolute deadline in microseconds (used for EDF ordering).
    pub abs_deadline_us: u64,
    /// Remaining RT runtime budget in microseconds for the current period.
    pub remaining_runtime_us: u64,
}

impl SchedTask {
    /// Returns `true` if the task is strictly pinned to a single core.
    #[inline]
    pub const fn is_pinned(&self) -> bool {
        self.affinity_mask.count_ones() == 1
    }

    /// Returns `true` if `core_id` is permitted by this task's `affinity_mask`.
    #[inline]
    pub const fn allows_core(&self, core_id: u8) -> bool {
        if (core_id as usize) >= MAX_CORES {
            return false;
        }
        (self.affinity_mask & (1u64 << core_id)) != 0
    }
}

/// Errors returned by [`PeCoreScheduler`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedError {
    /// Topology exceeds `MAX_CORES` (64).
    TooManyCores,
    /// Duplicate `core_id` in topology registration.
    DuplicateCoreId,
    /// Referenced `core_id` is out of range or not registered.
    InvalidCoreId,
    /// Operation requires an online core, but the core is offline.
    CoreOffline,
    /// Fixed-capacity task table (`MAX_TASKS`) is full.
    TaskTableFull,
    /// A task with the same `task_id` is already admitted.
    DuplicateTaskId,
    /// `task_id` must be non-zero.
    InvalidTaskId,
    /// Referenced `task_id` does not exist in the scheduler.
    TaskNotFound,
    /// `affinity_mask` is zero (forbids all cores).
    InvalidAffinityMask,
    /// Invalid `HardRealtime` parameters (`period_us == 0`, `runtime_us == 0`,
    /// `runtime_us > deadline_us`, or `deadline_us > period_us`).
    InvalidRtParams,
    /// Admitting the `HardRealtime` task would exceed `MAX_RT_UTIL_PERMILLE` (800)
    /// on every eligible core.
    RtAdmissionRejected,
    /// No online core matches the task's `affinity_mask`.
    NoEligibleCore,
    /// Operation is only valid on a `HardRealtime` task.
    NotRealtimeTask,
}

/// Internal per-core accounting record.
#[derive(Debug, Clone, Copy)]
struct CoreSlot {
    desc: CoreDescriptor,
    rt_util_permille: u32,
    total_load: u32,
    task_count: u16,
}

/// Heterogeneous P-Core / E-Core Energy-Aware Microkernel Scheduler.
///
/// Stores up to [`MAX_CORES`] (64) core descriptors and up to [`MAX_TASKS`] (256)
/// tasks in fixed-size arrays with zero heap allocation and zero `unsafe` code.
pub struct PeCoreScheduler {
    cores: [Option<CoreSlot>; MAX_CORES],
    core_count: usize,
    tasks: [Option<SchedTask>; MAX_TASKS],
    task_count: usize,
}

impl PeCoreScheduler {
    /// Creates an empty scheduler with no registered cores.
    pub const fn new() -> Self {
        Self {
            cores: [None; MAX_CORES],
            core_count: 0,
            tasks: [None; MAX_TASKS],
            task_count: 0,
        }
    }

    /// Creates a scheduler initialized with a slice of [`CoreDescriptor`]s.
    pub fn from_topology(descriptors: &[CoreDescriptor]) -> Result<Self, SchedError> {
        if descriptors.len() > MAX_CORES {
            return Err(SchedError::TooManyCores);
        }
        let mut sched = Self::new();
        for &desc in descriptors {
            sched.register_core(desc)?;
        }
        Ok(sched)
    }

    /// Registers a single core into the topology.
    pub fn register_core(&mut self, desc: CoreDescriptor) -> Result<(), SchedError> {
        let idx = desc.core_id as usize;
        if idx >= MAX_CORES {
            return Err(SchedError::InvalidCoreId);
        }
        if self.cores[idx].is_some() {
            return Err(SchedError::DuplicateCoreId);
        }
        self.cores[idx] = Some(CoreSlot {
            desc,
            rt_util_permille: 0,
            total_load: 0,
            task_count: 0,
        });
        self.core_count += 1;
        Ok(())
    }

    /// Returns the number of registered cores.
    #[inline]
    pub const fn core_count(&self) -> usize {
        self.core_count
    }

    /// Returns the number of admitted tasks.
    #[inline]
    pub const fn task_count(&self) -> usize {
        self.task_count
    }

    /// Returns the descriptor for `core_id` if registered.
    pub fn core_descriptor(&self, core_id: u8) -> Option<CoreDescriptor> {
        let idx = core_id as usize;
        if idx >= MAX_CORES {
            return None;
        }
        self.cores[idx].map(|slot| slot.desc)
    }

    /// Returns a load and health snapshot for `core_id`.
    pub fn core_load(&self, core_id: u8) -> Result<CoreLoadSnapshot, SchedError> {
        let slot = self.core_slot(core_id)?;
        let mut runnable_count: u16 = 0;
        for task in self.tasks.iter().flatten() {
            if task.assigned_core == core_id && matches!(task.state, TaskState::Runnable) {
                runnable_count = runnable_count.saturating_add(1);
            }
        }
        Ok(CoreLoadSnapshot {
            core_id: slot.desc.core_id,
            kind: slot.desc.kind,
            online: slot.desc.online,
            thermal_throttled: slot.desc.thermal_throttled,
            rt_util_permille: slot.rt_util_permille,
            total_load: slot.total_load,
            task_count: slot.task_count,
            runnable_count,
        })
    }

    /// Returns a copy of the task descriptor for `task_id`.
    pub fn get_task(&self, task_id: u32) -> Option<SchedTask> {
        for task in self.tasks.iter().flatten() {
            if task.task_id == task_id {
                return Some(*task);
            }
        }
        None
    }

    /// Admits and places a new task at timestamp `now_us`, returning its assigned `core_id`.
    ///
    /// - Validates `task_id != 0`, unique `task_id`, `affinity_mask != 0`, and RT parameters.
    /// - Enforces `<= MAX_RT_UTIL_PERMILLE` (800) RT admission control per core.
    /// - Routes `HardRealtime` and `InteractiveUi` to the least-loaded non-throttled P-core.
    /// - Routes `BackgroundEfficiency` to the least-loaded E-core (falling back to P-cores
    ///   only when no online E-core is permitted by `affinity_mask`).
    pub fn admit_task(
        &mut self,
        task_id: u32,
        class: SchedClass,
        affinity_mask: u64,
        now_us: u64,
    ) -> Result<u8, SchedError> {
        if task_id == 0 {
            return Err(SchedError::InvalidTaskId);
        }
        if affinity_mask == 0 {
            return Err(SchedError::InvalidAffinityMask);
        }
        if self.task_count >= MAX_TASKS {
            return Err(SchedError::TaskTableFull);
        }
        if self.find_task_index(task_id).is_some() {
            return Err(SchedError::DuplicateTaskId);
        }

        validate_sched_class(class)?;

        let target_core = self.select_placement_core(class, affinity_mask, None)?;

        let (abs_deadline_us, remaining_runtime_us) = match class {
            SchedClass::HardRealtime {
                runtime_us,
                deadline_us,
                ..
            } => (now_us.saturating_add(deadline_us), runtime_us),
            SchedClass::InteractiveUi => (now_us.saturating_add(DISPLAY_240HZ_PERIOD_US), 0),
            SchedClass::Normal | SchedClass::BackgroundEfficiency => (u64::MAX, 0),
        };

        let task = SchedTask {
            task_id,
            class,
            affinity_mask,
            assigned_core: target_core,
            state: TaskState::Runnable,
            last_release_us: now_us,
            abs_deadline_us,
            remaining_runtime_us,
        };

        let free_idx = self
            .tasks
            .iter()
            .position(|slot| slot.is_none())
            .ok_or(SchedError::TaskTableFull)?;

        self.tasks[free_idx] = Some(task);
        self.task_count += 1;
        self.add_core_accounting(target_core, class);

        Ok(target_core)
    }

    /// Removes a task from the scheduler and reclaims its core utilization/load.
    pub fn remove_task(&mut self, task_id: u32) -> Result<SchedTask, SchedError> {
        let idx = self
            .find_task_index(task_id)
            .ok_or(SchedError::TaskNotFound)?;
        let task = self.tasks[idx].take().ok_or(SchedError::TaskNotFound)?;
        self.task_count -= 1;
        self.sub_core_accounting(task.assigned_core, task.class);
        Ok(task)
    }

    /// Places a task into `TaskState::Sleeping { wake_at_us }` until `wake_at_us`.
    pub fn sleep_task(&mut self, task_id: u32, wake_at_us: u64) -> Result<(), SchedError> {
        let idx = self
            .find_task_index(task_id)
            .ok_or(SchedError::TaskNotFound)?;
        if let Some(task) = self.tasks[idx].as_mut() {
            task.state = TaskState::Sleeping { wake_at_us };
            Ok(())
        } else {
            Err(SchedError::TaskNotFound)
        }
    }

    /// Wakes a sleeping task at `now_us` and refreshes its release timestamp (and
    /// deadline for `InteractiveUi` / `HardRealtime` tasks).
    pub fn wake_task(&mut self, task_id: u32, now_us: u64) -> Result<(), SchedError> {
        let idx = self
            .find_task_index(task_id)
            .ok_or(SchedError::TaskNotFound)?;
        if let Some(task) = self.tasks[idx].as_mut() {
            task.state = TaskState::Runnable;
            task.last_release_us = now_us;
            match task.class {
                SchedClass::HardRealtime {
                    runtime_us,
                    deadline_us,
                    ..
                } => {
                    task.abs_deadline_us = now_us.saturating_add(deadline_us);
                    task.remaining_runtime_us = runtime_us;
                }
                SchedClass::InteractiveUi => {
                    task.abs_deadline_us = now_us.saturating_add(DISPLAY_240HZ_PERIOD_US);
                }
                SchedClass::Normal | SchedClass::BackgroundEfficiency => {}
            }
            Ok(())
        } else {
            Err(SchedError::TaskNotFound)
        }
    }

    /// Marks the current period of a `HardRealtime` task complete at `now_us`,
    /// advancing it to its next periodic release (`last_release_us + period_us`).
    ///
    /// If the next release is in the future (`> now_us`), the task enters
    /// `TaskState::Sleeping { wake_at_us: next_release }` so the core can enter
    /// tickless idle. Returns `next_release`.
    pub fn complete_rt_period(&mut self, task_id: u32, now_us: u64) -> Result<u64, SchedError> {
        let idx = self
            .find_task_index(task_id)
            .ok_or(SchedError::TaskNotFound)?;
        let task = self.tasks[idx].as_mut().ok_or(SchedError::TaskNotFound)?;

        let (period_us, runtime_us, deadline_us) = match task.class {
            SchedClass::HardRealtime {
                period_us,
                runtime_us,
                deadline_us,
            } => (period_us, runtime_us, deadline_us),
            _ => return Err(SchedError::NotRealtimeTask),
        };

        let next_release = task.last_release_us.saturating_add(period_us);
        task.remaining_runtime_us = runtime_us;

        if next_release > now_us {
            task.last_release_us = next_release;
            task.abs_deadline_us = next_release.saturating_add(deadline_us);
            task.state = TaskState::Sleeping {
                wake_at_us: next_release,
            };
            Ok(next_release)
        } else {
            task.last_release_us = now_us;
            task.abs_deadline_us = now_us.saturating_add(deadline_us);
            task.state = TaskState::Runnable;
            Ok(now_us)
        }
    }

    /// Wakes all `Sleeping` tasks whose `wake_at_us <= now_us` across all cores.
    /// Returns the number of tasks transitioned to `TaskState::Runnable`.
    pub fn advance_time(&mut self, now_us: u64) -> usize {
        let mut woken = 0usize;
        for task in self.tasks.iter_mut().flatten() {
            if let TaskState::Sleeping { wake_at_us } = task.state {
                if wake_at_us <= now_us {
                    task.state = TaskState::Runnable;
                    woken += 1;
                }
            }
        }
        woken
    }

    /// Picks the next task to run on `core_id` at timestamp `now_us`.
    ///
    /// First wakes any due sleepers on `core_id` (`wake_at_us <= now_us`), then
    /// selects by strict priority tier:
    /// 1. `HardRealtime` — Earliest Deadline First (`abs_deadline_us` ascending)
    /// 2. `InteractiveUi` — Earliest `abs_deadline_us` ascending
    /// 3. `Normal` — Earliest `last_release_us` (FIFO)
    /// 4. `BackgroundEfficiency` — Earliest `last_release_us` (FIFO)
    ///
    /// Ties within a tier are broken deterministically by lower `task_id`.
    pub fn pick_next_task(
        &mut self,
        core_id: u8,
        now_us: u64,
    ) -> Result<Option<u32>, SchedError> {
        let slot = self.core_slot(core_id)?;
        if !slot.desc.online {
            return Err(SchedError::CoreOffline);
        }

        // Wake any sleepers on this core that are due by `now_us`.
        for task in self.tasks.iter_mut().flatten() {
            if task.assigned_core == core_id {
                if let TaskState::Sleeping { wake_at_us } = task.state {
                    if wake_at_us <= now_us {
                        task.state = TaskState::Runnable;
                    }
                }
            }
        }

        let mut best: Option<&SchedTask> = None;
        for task in self.tasks.iter().flatten() {
            if task.assigned_core != core_id || !matches!(task.state, TaskState::Runnable) {
                continue;
            }
            match best {
                None => best = Some(task),
                Some(curr) => {
                    if task_outranks(task, curr) {
                        best = Some(task);
                    }
                }
            }
        }

        Ok(best.map(|t| t.task_id))
    }

    /// Updates thermal throttling state on `core_id`.
    ///
    /// When `throttled == true` on a `Performance` core, evacuates all non-pinned
    /// tasks onto healthy (non-throttled) eligible cores while strictly honoring
    /// each task's `affinity_mask` and RT admission control (`<= 800` permille).
    pub fn set_thermal_throttled(
        &mut self,
        core_id: u8,
        throttled: bool,
    ) -> Result<MigrationSummary, SchedError> {
        let kind = {
            let slot = self.core_slot_mut(core_id)?;
            slot.desc.thermal_throttled = throttled;
            slot.desc.kind
        };

        let mut summary = MigrationSummary {
            source_core: core_id,
            migrated: 0,
            pinned_kept: 0,
            unmovable: 0,
        };

        if !throttled || kind != CoreKind::Performance {
            return Ok(summary);
        }

        for idx in 0..MAX_TASKS {
            let task = match self.tasks[idx] {
                Some(t) if t.assigned_core == core_id => t,
                _ => continue,
            };

            if task.is_pinned() {
                summary.pinned_kept += 1;
                continue;
            }

            if let Some(target_core) =
                self.select_healthy_evacuation_core(task.class, task.affinity_mask, core_id)
            {
                self.sub_core_accounting(core_id, task.class);
                self.add_core_accounting(target_core, task.class);
                if let Some(t) = self.tasks[idx].as_mut() {
                    t.assigned_core = target_core;
                }
                summary.migrated += 1;
            } else {
                summary.unmovable += 1;
            }
        }

        Ok(summary)
    }

    /// Brings a core online or offline.
    ///
    /// When setting a core offline, migrates all movable tasks off `core_id` to
    /// other eligible online cores while honoring `affinity_mask`.
    pub fn set_core_online(
        &mut self,
        core_id: u8,
        online: bool,
    ) -> Result<MigrationSummary, SchedError> {
        {
            let slot = self.core_slot_mut(core_id)?;
            slot.desc.online = online;
        }

        let mut summary = MigrationSummary {
            source_core: core_id,
            migrated: 0,
            pinned_kept: 0,
            unmovable: 0,
        };

        if online {
            return Ok(summary);
        }

        for idx in 0..MAX_TASKS {
            let task = match self.tasks[idx] {
                Some(t) if t.assigned_core == core_id => t,
                _ => continue,
            };

            if task.is_pinned() {
                summary.pinned_kept += 1;
                continue;
            }

            if let Ok(target_core) =
                self.select_placement_core(task.class, task.affinity_mask, Some(core_id))
            {
                self.sub_core_accounting(core_id, task.class);
                self.add_core_accounting(target_core, task.class);
                if let Some(t) = self.tasks[idx].as_mut() {
                    t.assigned_core = target_core;
                }
                summary.migrated += 1;
            } else {
                summary.unmovable += 1;
            }
        }

        Ok(summary)
    }

    /// Computes the next wake timestamp (`next_wake_us`) for `core_id` at `now_us`.
    ///
    /// - Returns `Ok(Some(now_us))` if any task on `core_id` is runnable or already due.
    /// - Returns `Ok(Some(t))` (`t > now_us`) for the earliest sleeping task on `core_id`.
    /// - Returns `Ok(None)` if no tasks are assigned to `core_id` (indefinite deep sleep).
    pub fn core_next_wake_us(
        &self,
        core_id: u8,
        now_us: u64,
    ) -> Result<Option<u64>, SchedError> {
        let plan = self.core_idle_plan(core_id, now_us)?;
        Ok(plan.next_wake_us)
    }

    /// Computes the full tickless idle plan (next wake timestamp, idle duration,
    /// and recommended deep C-state) for `core_id` at `now_us`.
    pub fn core_idle_plan(
        &self,
        core_id: u8,
        now_us: u64,
    ) -> Result<TicklessIdlePlan, SchedError> {
        let slot = self.core_slot(core_id)?;
        if !slot.desc.online {
            return Err(SchedError::CoreOffline);
        }

        let mut earliest_wake: Option<u64> = None;

        for task in self.tasks.iter().flatten() {
            if task.assigned_core != core_id {
                continue;
            }
            match task.state {
                TaskState::Runnable => {
                    return Ok(TicklessIdlePlan {
                        core_id,
                        next_wake_us: Some(now_us),
                        idle_duration_us: Some(0),
                        target_cstate: CStateTarget::C0Active,
                    });
                }
                TaskState::Sleeping { wake_at_us } => {
                    if wake_at_us <= now_us {
                        return Ok(TicklessIdlePlan {
                            core_id,
                            next_wake_us: Some(now_us),
                            idle_duration_us: Some(0),
                            target_cstate: CStateTarget::C0Active,
                        });
                    }
                    earliest_wake = match earliest_wake {
                        None => Some(wake_at_us),
                        Some(prev) if wake_at_us < prev => Some(wake_at_us),
                        Some(prev) => Some(prev),
                    };
                }
            }
        }

        match earliest_wake {
            None => Ok(TicklessIdlePlan {
                core_id,
                next_wake_us: None,
                idle_duration_us: None,
                target_cstate: CStateTarget::C6DeepPowerDown,
            }),
            Some(wake_us) => {
                let idle_us = wake_us.saturating_sub(now_us);
                let target_cstate = if idle_us >= C6_MIN_IDLE_US {
                    CStateTarget::C6DeepPowerDown
                } else if idle_us >= C3_MIN_IDLE_US {
                    CStateTarget::C3Sleep
                } else {
                    CStateTarget::C1Halt
                };
                Ok(TicklessIdlePlan {
                    core_id,
                    next_wake_us: Some(wake_us),
                    idle_duration_us: Some(idle_us),
                    target_cstate,
                })
            }
        }
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn core_slot(&self, core_id: u8) -> Result<&CoreSlot, SchedError> {
        let idx = core_id as usize;
        if idx >= MAX_CORES {
            return Err(SchedError::InvalidCoreId);
        }
        self.cores[idx].as_ref().ok_or(SchedError::InvalidCoreId)
    }

    fn core_slot_mut(&mut self, core_id: u8) -> Result<&mut CoreSlot, SchedError> {
        let idx = core_id as usize;
        if idx >= MAX_CORES {
            return Err(SchedError::InvalidCoreId);
        }
        self.cores[idx].as_mut().ok_or(SchedError::InvalidCoreId)
    }

    fn find_task_index(&self, task_id: u32) -> Option<usize> {
        for (i, slot) in self.tasks.iter().enumerate() {
            if let Some(t) = slot {
                if t.task_id == task_id {
                    return Some(i);
                }
            }
        }
        None
    }

    fn add_core_accounting(&mut self, core_id: u8, class: SchedClass) {
        if let Some(slot) = self.cores[core_id as usize].as_mut() {
            slot.rt_util_permille = slot
                .rt_util_permille
                .saturating_add(class.rt_util_permille());
            slot.total_load = slot.total_load.saturating_add(class.load_weight());
            slot.task_count = slot.task_count.saturating_add(1);
        }
    }

    fn sub_core_accounting(&mut self, core_id: u8, class: SchedClass) {
        if let Some(slot) = self.cores[core_id as usize].as_mut() {
            slot.rt_util_permille = slot
                .rt_util_permille
                .saturating_sub(class.rt_util_permille());
            slot.total_load = slot.total_load.saturating_sub(class.load_weight());
            slot.task_count = slot.task_count.saturating_sub(1);
        }
    }

    /// Selects the best core for initial placement (or offline migration) according
    /// to `class`, `affinity_mask`, thermal health, and RT admission control.
    fn select_placement_core(
        &self,
        class: SchedClass,
        affinity_mask: u64,
        exclude_core: Option<u8>,
    ) -> Result<u8, SchedError> {
        let rt_util = class.rt_util_permille();
        let is_rt = matches!(class, SchedClass::HardRealtime { .. });

        let has_online_p = self.has_eligible_core(CoreKind::Performance, affinity_mask, exclude_core);
        let has_online_e = self.has_eligible_core(CoreKind::Efficiency, affinity_mask, exclude_core);

        if !has_online_p && !has_online_e {
            return Err(SchedError::NoEligibleCore);
        }

        match class {
            SchedClass::HardRealtime { .. } => {
                if has_online_p {
                    // Prefer healthy P-cores first, then throttled P-cores; never exceed 800 permille.
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Performance),
                        false,
                        affinity_mask,
                        exclude_core,
                        rt_util,
                        is_rt,
                    ) {
                        return Ok(id);
                    }
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Performance),
                        true,
                        affinity_mask,
                        exclude_core,
                        rt_util,
                        is_rt,
                    ) {
                        return Ok(id);
                    }
                    Err(SchedError::RtAdmissionRejected)
                } else {
                    // Explicit E-core affinity or E-core-only topology: still enforce 800 permille cap.
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Efficiency),
                        false,
                        affinity_mask,
                        exclude_core,
                        rt_util,
                        is_rt,
                    ) {
                        return Ok(id);
                    }
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Efficiency),
                        true,
                        affinity_mask,
                        exclude_core,
                        rt_util,
                        is_rt,
                    ) {
                        return Ok(id);
                    }
                    Err(SchedError::RtAdmissionRejected)
                }
            }
            SchedClass::InteractiveUi => {
                if let Some(id) = self.pick_least_loaded(
                    Some(CoreKind::Performance),
                    false,
                    affinity_mask,
                    exclude_core,
                    0,
                    false,
                ) {
                    return Ok(id);
                }
                if let Some(id) = self.pick_least_loaded(
                    Some(CoreKind::Performance),
                    true,
                    affinity_mask,
                    exclude_core,
                    0,
                    false,
                ) {
                    return Ok(id);
                }
                self.pick_least_loaded(
                    Some(CoreKind::Efficiency),
                    false,
                    affinity_mask,
                    exclude_core,
                    0,
                    false,
                )
                .or_else(|| {
                    self.pick_least_loaded(
                        Some(CoreKind::Efficiency),
                        true,
                        affinity_mask,
                        exclude_core,
                        0,
                        false,
                    )
                })
                .ok_or(SchedError::NoEligibleCore)
            }
            SchedClass::Normal => {
                // Prefer any healthy (non-throttled) core with lowest load; fall back to throttled.
                self.pick_least_loaded(None, false, affinity_mask, exclude_core, 0, false)
                    .or_else(|| {
                        self.pick_least_loaded(None, true, affinity_mask, exclude_core, 0, false)
                    })
                    .ok_or(SchedError::NoEligibleCore)
            }
            SchedClass::BackgroundEfficiency => {
                // Route to E-cores first; fall back to P-cores ONLY if no online E-core is eligible.
                if has_online_e {
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Efficiency),
                        false,
                        affinity_mask,
                        exclude_core,
                        0,
                        false,
                    ) {
                        return Ok(id);
                    }
                    if let Some(id) = self.pick_least_loaded(
                        Some(CoreKind::Efficiency),
                        true,
                        affinity_mask,
                        exclude_core,
                        0,
                        false,
                    ) {
                        return Ok(id);
                    }
                }
                self.pick_least_loaded(
                    Some(CoreKind::Performance),
                    false,
                    affinity_mask,
                    exclude_core,
                    0,
                    false,
                )
                .or_else(|| {
                    self.pick_least_loaded(
                        Some(CoreKind::Performance),
                        true,
                        affinity_mask,
                        exclude_core,
                        0,
                        false,
                    )
                })
                .ok_or(SchedError::NoEligibleCore)
            }
        }
    }

    /// Selects a strictly non-throttled evacuation target core different from `source_core`.
    fn select_healthy_evacuation_core(
        &self,
        class: SchedClass,
        affinity_mask: u64,
        source_core: u8,
    ) -> Option<u8> {
        let rt_util = class.rt_util_permille();
        let is_rt = matches!(class, SchedClass::HardRealtime { .. });

        match class {
            SchedClass::HardRealtime { .. } | SchedClass::InteractiveUi => self.pick_least_loaded(
                Some(CoreKind::Performance),
                false,
                affinity_mask,
                Some(source_core),
                rt_util,
                is_rt,
            ),
            SchedClass::Normal => self.pick_least_loaded(
                Some(CoreKind::Performance),
                false,
                affinity_mask,
                Some(source_core),
                0,
                false,
            ).or_else(|| {
                self.pick_least_loaded(
                    Some(CoreKind::Efficiency),
                    false,
                    affinity_mask,
                    Some(source_core),
                    0,
                    false,
                )
            }),
            SchedClass::BackgroundEfficiency => self
                .pick_least_loaded(
                    Some(CoreKind::Efficiency),
                    false,
                    affinity_mask,
                    Some(source_core),
                    0,
                    false,
                )
                .or_else(|| {
                    self.pick_least_loaded(
                        Some(CoreKind::Performance),
                        false,
                        affinity_mask,
                        Some(source_core),
                        0,
                        false,
                    )
                }),
        }
    }

    fn has_eligible_core(
        &self,
        kind: CoreKind,
        affinity_mask: u64,
        exclude_core: Option<u8>,
    ) -> bool {
        for slot in self.cores.iter().flatten() {
            if !slot.desc.online || slot.desc.kind != kind {
                continue;
            }
            if exclude_core == Some(slot.desc.core_id) {
                continue;
            }
            if (affinity_mask & (1u64 << slot.desc.core_id)) != 0 {
                return true;
            }
        }
        false
    }

    /// Picks the least-loaded core matching the filter criteria.
    fn pick_least_loaded(
        &self,
        required_kind: Option<CoreKind>,
        allow_throttled: bool,
        affinity_mask: u64,
        exclude_core: Option<u8>,
        rt_util_add: u32,
        check_rt_cap: bool,
    ) -> Option<u8> {
        let mut best: Option<&CoreSlot> = None;

        for slot in self.cores.iter().flatten() {
            if !slot.desc.online {
                continue;
            }
            if let Some(kind) = required_kind {
                if slot.desc.kind != kind {
                    continue;
                }
            }
            if !allow_throttled && slot.desc.thermal_throttled {
                continue;
            }
            if exclude_core == Some(slot.desc.core_id) {
                continue;
            }
            if (affinity_mask & (1u64 << slot.desc.core_id)) == 0 {
                continue;
            }
            if check_rt_cap && slot.rt_util_permille.saturating_add(rt_util_add) > MAX_RT_UTIL_PERMILLE
            {
                continue;
            }

            match best {
                None => best = Some(slot),
                Some(curr) => {
                    if core_is_better_candidate(slot, curr, check_rt_cap) {
                        best = Some(slot);
                    }
                }
            }
        }

        best.map(|s| s.desc.core_id)
    }
}

impl Default for PeCoreScheduler {
    fn default() -> Self {
        Self::new()
    }
}

/// Validates `SchedClass` parameters prior to admission.
fn validate_sched_class(class: SchedClass) -> Result<(), SchedError> {
    if let SchedClass::HardRealtime {
        period_us,
        runtime_us,
        deadline_us,
    } = class
    {
        if period_us == 0 || runtime_us == 0 || deadline_us == 0 {
            return Err(SchedError::InvalidRtParams);
        }
        if runtime_us > deadline_us || deadline_us > period_us {
            return Err(SchedError::InvalidRtParams);
        }
    }
    Ok(())
}

/// Returns `true` if `candidate` is strictly preferred over `current` for placement.
fn core_is_better_candidate(candidate: &CoreSlot, current: &CoreSlot, is_rt: bool) -> bool {
    if is_rt {
        // For RT tasks: lowest RT utilization first, then lowest total load,
        // then highest max frequency, then lowest core_id.
        if candidate.rt_util_permille != current.rt_util_permille {
            return candidate.rt_util_permille < current.rt_util_permille;
        }
    }
    if candidate.total_load != current.total_load {
        return candidate.total_load < current.total_load;
    }
    if candidate.desc.max_freq_mhz != current.desc.max_freq_mhz {
        return candidate.desc.max_freq_mhz > current.desc.max_freq_mhz;
    }
    candidate.desc.core_id < current.desc.core_id
}

/// Returns `true` if `candidate` outranks `current` for dispatch on the same core.
fn task_outranks(candidate: &SchedTask, current: &SchedTask) -> bool {
    let c_tier = candidate.class.priority_tier();
    let cur_tier = current.class.priority_tier();
    if c_tier != cur_tier {
        return c_tier < cur_tier;
    }

    match candidate.class {
        SchedClass::HardRealtime { .. } | SchedClass::InteractiveUi => {
            if candidate.abs_deadline_us != current.abs_deadline_us {
                return candidate.abs_deadline_us < current.abs_deadline_us;
            }
        }
        SchedClass::Normal | SchedClass::BackgroundEfficiency => {
            if candidate.last_release_us != current.last_release_us {
                return candidate.last_release_us < current.last_release_us;
            }
        }
    }

    candidate.task_id < current.task_id
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p_core(core_id: u8, max_freq_mhz: u32) -> CoreDescriptor {
        CoreDescriptor {
            core_id,
            kind: CoreKind::Performance,
            max_freq_mhz,
            thermal_throttled: false,
            online: true,
        }
    }

    fn e_core(core_id: u8, max_freq_mhz: u32) -> CoreDescriptor {
        CoreDescriptor {
            core_id,
            kind: CoreKind::Efficiency,
            max_freq_mhz,
            thermal_throttled: false,
            online: true,
        }
    }

    fn standard_hybrid_topology() -> [CoreDescriptor; 6] {
        [
            p_core(0, 4_800),
            p_core(1, 4_800),
            e_core(2, 3_200),
            e_core(3, 3_200),
            e_core(4, 3_200),
            e_core(5, 3_200),
        ]
    }

    #[test]
    fn test_p_core_vs_e_core_placement() {
        let mut sched = PeCoreScheduler::from_topology(&standard_hybrid_topology()).unwrap();

        let rt_core = sched
            .admit_task(
                1,
                SchedClass::HardRealtime {
                    period_us: DISPLAY_240HZ_PERIOD_US,
                    runtime_us: 1_000,
                    deadline_us: DISPLAY_240HZ_PERIOD_US,
                },
                AFFINITY_ANY,
                0,
            )
            .unwrap();
        let ui_core = sched
            .admit_task(2, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
            .unwrap();
        let bg1_core = sched
            .admit_task(3, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .unwrap();
        let bg2_core = sched
            .admit_task(4, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .unwrap();

        // RT and InteractiveUi land on distinct least-loaded P-cores (0 and 1).
        assert_eq!(rt_core, 0);
        assert_eq!(ui_core, 1);
        assert_eq!(
            sched.core_descriptor(rt_core).unwrap().kind,
            CoreKind::Performance
        );
        assert_eq!(
            sched.core_descriptor(ui_core).unwrap().kind,
            CoreKind::Performance
        );

        // BackgroundEfficiency lands on distinct least-loaded E-cores (2 and 3).
        assert_eq!(bg1_core, 2);
        assert_eq!(bg2_core, 3);
        assert_eq!(
            sched.core_descriptor(bg1_core).unwrap().kind,
            CoreKind::Efficiency
        );
        assert_eq!(
            sched.core_descriptor(bg2_core).unwrap().kind,
            CoreKind::Efficiency
        );
    }

    #[test]
    fn test_edf_240hz_display_and_audio_deadline_ordering() {
        // Single P-core so both 240 Hz display and audio RT tasks compete via EDF.
        let mut sched = PeCoreScheduler::from_topology(&[p_core(0, 5_000)]).unwrap();

        // Display: 240 Hz (4_166 us period/deadline, 1_000 us runtime -> 241 permille).
        let display_core = sched
            .admit_task(
                10,
                SchedClass::HardRealtime {
                    period_us: DISPLAY_240HZ_PERIOD_US,
                    runtime_us: 1_000,
                    deadline_us: DISPLAY_240HZ_PERIOD_US,
                },
                1u64 << 0,
                1_000,
            )
            .unwrap();
        // Audio: 2_667 us period/deadline, 500 us runtime -> 188 permille.
        let audio_core = sched
            .admit_task(
                20,
                SchedClass::HardRealtime {
                    period_us: AUDIO_QUANTUM_PERIOD_US,
                    runtime_us: 500,
                    deadline_us: AUDIO_QUANTUM_PERIOD_US,
                },
                1u64 << 0,
                1_000,
            )
            .unwrap();
        assert_eq!(display_core, 0);
        assert_eq!(audio_core, 0);

        // At t = 1_000: audio deadline (3_667) < display deadline (5_166) -> audio wins.
        assert_eq!(sched.pick_next_task(0, 1_000).unwrap(), Some(20));

        // Audio finishes at t = 1_500 and sleeps until its next release (3_667).
        let audio_next = sched.complete_rt_period(20, 1_500).unwrap();
        assert_eq!(audio_next, 3_667);

        // Now display (deadline 5_166) is the only runnable RT task -> display wins.
        assert_eq!(sched.pick_next_task(0, 1_500).unwrap(), Some(10));

        // At t = 3_667, audio wakes with new deadline 3_667 + 2_667 = 6_334.
        // Display's current deadline (5_166) is earlier than audio's (6_334) -> display still wins!
        assert_eq!(sched.pick_next_task(0, 3_667).unwrap(), Some(10));

        // Once display finishes at t = 3_700 (sleeps until 5_166), audio runs.
        assert_eq!(sched.complete_rt_period(10, 3_700).unwrap(), 5_166);
        assert_eq!(sched.pick_next_task(0, 3_700).unwrap(), Some(20));
    }

    #[test]
    fn test_rt_admission_control_caps_at_800_permille() {
        let mut sched =
            PeCoreScheduler::from_topology(&[p_core(0, 4_800), e_core(1, 3_000)]).unwrap();

        // 500 permille RT task -> admitted on P-core 0.
        assert_eq!(
            sched
                .admit_task(
                    1,
                    SchedClass::HardRealtime {
                        period_us: 1_000,
                        runtime_us: 500,
                        deadline_us: 1_000,
                    },
                    AFFINITY_ANY,
                    0,
                )
                .unwrap(),
            0
        );

        // 300 permille RT task -> total 800 permille (exact cap) -> admitted on P-core 0.
        assert_eq!(
            sched
                .admit_task(
                    2,
                    SchedClass::HardRealtime {
                        period_us: 1_000,
                        runtime_us: 300,
                        deadline_us: 1_000,
                    },
                    AFFINITY_ANY,
                    0,
                )
                .unwrap(),
            0
        );
        assert_eq!(sched.core_load(0).unwrap().rt_util_permille, 800);

        // Even a tiny 1 permille RT task would push P-core 0 to 801 -> rejected!
        let err = sched
            .admit_task(
                3,
                SchedClass::HardRealtime {
                    period_us: 1_000,
                    runtime_us: 1,
                    deadline_us: 1_000,
                },
                AFFINITY_ANY,
                0,
            )
            .unwrap_err();
        assert_eq!(err, SchedError::RtAdmissionRejected);

        // Normal task can still be admitted because 200 permille headroom was preserved.
        let normal_core = sched
            .admit_task(4, SchedClass::Normal, 1u64 << 0, 0)
            .unwrap();
        assert_eq!(normal_core, 0);
    }

    #[test]
    fn test_rt_admission_ceiling_rounding_and_multi_pcore_balancing() {
        let mut sched =
            PeCoreScheduler::from_topology(&[p_core(0, 4_800), p_core(1, 4_800)]).unwrap();

        // 1/3 utilization = 334 permille (ceiling division).
        let class = SchedClass::HardRealtime {
            period_us: 3_000,
            runtime_us: 1_000,
            deadline_us: 3_000,
        };
        assert_eq!(class.rt_util_permille(), 334);

        // Four tasks of 334 permille balance 2 per P-core (668 permille each).
        assert_eq!(sched.admit_task(1, class, AFFINITY_ANY, 0).unwrap(), 0);
        assert_eq!(sched.admit_task(2, class, AFFINITY_ANY, 0).unwrap(), 1);
        assert_eq!(sched.admit_task(3, class, AFFINITY_ANY, 0).unwrap(), 0);
        assert_eq!(sched.admit_task(4, class, AFFINITY_ANY, 0).unwrap(), 1);

        // A 5th task would require 668 + 334 = 1002 > 800 on both P-cores -> rejected.
        assert_eq!(
            sched.admit_task(5, class, AFFINITY_ANY, 0).unwrap_err(),
            SchedError::RtAdmissionRejected
        );
    }

    #[test]
    fn test_thermal_throttle_evacuates_non_pinned_tasks() {
        let mut sched = PeCoreScheduler::from_topology(&standard_hybrid_topology()).unwrap();

        // Place an RT task and an InteractiveUi task on P-core 0.
        let rt_class = SchedClass::HardRealtime {
            period_us: 4_000,
            runtime_us: 1_000,
            deadline_us: 4_000,
        };
        assert_eq!(sched.admit_task(1, rt_class, AFFINITY_ANY, 0).unwrap(), 0);
        // Pin a dummy task on P-core 1 first so task 2 also lands on P-core 0? Better:
        // Use affinity {0, 1} and give P-core 0 higher initial load after placing both on 0.
        let ui_id = 2;
        assert_eq!(
            sched
                .admit_task(ui_id, SchedClass::InteractiveUi, 1u64 << 0 | 1u64 << 1, 0)
                .unwrap(),
            1
        );
        // Add a second InteractiveUi task with affinity {0, 1}; P-core 1 has weight 120,
        // P-core 0 has weight 250 -> lands on 1. Now throttle P-core 1!
        let summary = sched.set_thermal_throttled(1, true).unwrap();
        assert_eq!(summary.source_core, 1);
        assert_eq!(summary.migrated, 1);
        assert_eq!(summary.pinned_kept, 0);
        assert_eq!(summary.unmovable, 0);

        // Task 2 migrated to healthy P-core 0.
        assert_eq!(sched.get_task(ui_id).unwrap().assigned_core, 0);
        assert_eq!(sched.core_load(1).unwrap().task_count, 0);
        assert_eq!(sched.core_load(0).unwrap().task_count, 2);

        // New InteractiveUi task skips throttled P-core 1 and lands on healthy P-core 0.
        assert_eq!(
            sched
                .admit_task(3, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
                .unwrap(),
            0
        );
    }

    #[test]
    fn test_thermal_throttle_respects_pinned_and_partial_affinity() {
        // 3 P-cores: 0 (healthy), 1 (already throttled), 2 (healthy).
        let mut topo = [p_core(0, 4_800), p_core(1, 4_800), p_core(2, 4_800)];
        topo[1].thermal_throttled = true;
        let mut sched = PeCoreScheduler::from_topology(&topo).unwrap();

        // Task 1: strictly pinned to P-core 0.
        assert_eq!(
            sched
                .admit_task(1, SchedClass::InteractiveUi, 1u64 << 0, 0)
                .unwrap(),
            0
        );
        // Task 2: affinity {0, 2} (can evacuate to healthy P-core 2).
        // Put load on core 2 first or place task 2 with {0, 2} after checking placement:
        // Core 2 currently has 0 load, so to put task 2 on core 0 first, let's throttle core 2,
        // admit task 2 on core 0, then unthrottle core 2!
        sched.set_thermal_throttled(2, true).unwrap();
        assert_eq!(
            sched
                .admit_task(2, SchedClass::InteractiveUi, (1u64 << 0) | (1u64 << 2), 0)
                .unwrap(),
            0
        );
        // Task 3: affinity {0, 1} (only peer is throttled core 1 -> unmovable).
        assert_eq!(
            sched
                .admit_task(3, SchedClass::InteractiveUi, (1u64 << 0) | (1u64 << 1), 0)
                .unwrap(),
            0
        );
        // Unthrottle core 2 so it becomes a healthy evacuation target for task 2.
        sched.set_thermal_throttled(2, false).unwrap();

        // Now throttle P-core 0.
        let summary = sched.set_thermal_throttled(0, true).unwrap();
        assert_eq!(summary.pinned_kept, 1);
        assert_eq!(summary.migrated, 1);
        assert_eq!(summary.unmovable, 1);

        assert_eq!(sched.get_task(1).unwrap().assigned_core, 0); // pinned
        assert_eq!(sched.get_task(2).unwrap().assigned_core, 2); // evacuated to healthy peer
        assert_eq!(sched.get_task(3).unwrap().assigned_core, 0); // affinity peer 1 was throttled
    }

    #[test]
    fn test_background_efficiency_fallback_when_no_e_cores_online() {
        // Case 1: Topology with P-cores only.
        let mut sched =
            PeCoreScheduler::from_topology(&[p_core(0, 4_800), p_core(1, 4_800)]).unwrap();
        let core = sched
            .admit_task(1, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .unwrap();
        assert_eq!(core, 0);

        // Case 2: Hybrid topology where all E-cores are offline.
        let mut hybrid = PeCoreScheduler::from_topology(&standard_hybrid_topology()).unwrap();
        for e_id in 2..=5 {
            hybrid.set_core_online(e_id, false).unwrap();
        }
        let fallback_core = hybrid
            .admit_task(10, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .unwrap();
        assert!(fallback_core == 0 || fallback_core == 1);
        assert_eq!(
            hybrid.core_descriptor(fallback_core).unwrap().kind,
            CoreKind::Performance
        );
    }

    #[test]
    fn test_affinity_mask_enforcement_and_rejection() {
        let mut sched = PeCoreScheduler::from_topology(&standard_hybrid_topology()).unwrap();

        // Pin InteractiveUi explicitly to E-core 4 -> affinity must be honored.
        let c1 = sched
            .admit_task(1, SchedClass::InteractiveUi, 1u64 << 4, 0)
            .unwrap();
        assert_eq!(c1, 4);

        // Pin BackgroundEfficiency explicitly to P-core 1 -> affinity must be honored.
        let c2 = sched
            .admit_task(2, SchedClass::BackgroundEfficiency, 1u64 << 1, 0)
            .unwrap();
        assert_eq!(c2, 1);

        // Zero affinity mask -> InvalidAffinityMask.
        assert_eq!(
            sched.admit_task(3, SchedClass::Normal, 0, 0).unwrap_err(),
            SchedError::InvalidAffinityMask
        );

        // Mask referencing only unregistered core 60 -> NoEligibleCore.
        assert_eq!(
            sched
                .admit_task(4, SchedClass::Normal, 1u64 << 60, 0)
                .unwrap_err(),
            SchedError::NoEligibleCore
        );
    }

    #[test]
    fn test_tickless_idle_duration_and_cstate_selection() {
        let mut sched =
            PeCoreScheduler::from_topology(&[p_core(0, 4_800), e_core(1, 3_000)]).unwrap();

        // Empty E-core 1 -> indefinite C6DeepPowerDown.
        let empty_plan = sched.core_idle_plan(1, 10_000).unwrap();
        assert_eq!(empty_plan.next_wake_us, None);
        assert_eq!(empty_plan.idle_duration_us, None);
        assert_eq!(empty_plan.target_cstate, CStateTarget::C6DeepPowerDown);

        // Runnable task on P-core 0 -> C0Active, idle_duration = 0.
        sched
            .admit_task(1, SchedClass::InteractiveUi, 1u64 << 0, 10_000)
            .unwrap();
        let active_plan = sched.core_idle_plan(0, 10_000).unwrap();
        assert_eq!(active_plan.next_wake_us, Some(10_000));
        assert_eq!(active_plan.idle_duration_us, Some(0));
        assert_eq!(active_plan.target_cstate, CStateTarget::C0Active);

        // Short sleep (50 us) -> C1Halt.
        sched.sleep_task(1, 10_050).unwrap();
        let c1_plan = sched.core_idle_plan(0, 10_000).unwrap();
        assert_eq!(c1_plan.next_wake_us, Some(10_050));
        assert_eq!(c1_plan.idle_duration_us, Some(50));
        assert_eq!(c1_plan.target_cstate, CStateTarget::C1Halt);

        // Medium sleep (400 us) -> C3Sleep.
        sched.sleep_task(1, 10_400).unwrap();
        let c3_plan = sched.core_idle_plan(0, 10_000).unwrap();
        assert_eq!(c3_plan.idle_duration_us, Some(400));
        assert_eq!(c3_plan.target_cstate, CStateTarget::C3Sleep);

        // Long sleep (4_166 us, 240 Hz display frame) -> C6DeepPowerDown.
        sched
            .sleep_task(1, 10_000 + DISPLAY_240HZ_PERIOD_US)
            .unwrap();
        let c6_plan = sched.core_idle_plan(0, 10_000).unwrap();
        assert_eq!(c6_plan.next_wake_us, Some(14_166));
        assert_eq!(c6_plan.idle_duration_us, Some(DISPLAY_240HZ_PERIOD_US));
        assert_eq!(c6_plan.target_cstate, CStateTarget::C6DeepPowerDown);
    }

    #[test]
    fn test_tickless_idle_picks_earliest_wake_among_multiple_sleepers() {
        let mut sched = PeCoreScheduler::from_topology(&[p_core(0, 5_000)]).unwrap();

        sched
            .admit_task(1, SchedClass::InteractiveUi, 1u64 << 0, 0)
            .unwrap();
        sched
            .admit_task(2, SchedClass::Normal, 1u64 << 0, 0)
            .unwrap();
        sched
            .admit_task(3, SchedClass::BackgroundEfficiency, 1u64 << 0, 0)
            .unwrap();

        sched.sleep_task(1, DISPLAY_240HZ_PERIOD_US).unwrap();
        sched.sleep_task(2, AUDIO_QUANTUM_PERIOD_US).unwrap();
        sched.sleep_task(3, 10_000).unwrap();

        // Earliest wake is audio (2_667 us).
        assert_eq!(
            sched.core_next_wake_us(0, 0).unwrap(),
            Some(AUDIO_QUANTUM_PERIOD_US)
        );

        // Advancing time to 2_667 wakes only task 2.
        assert_eq!(sched.advance_time(AUDIO_QUANTUM_PERIOD_US), 1);
        assert_eq!(
            sched.pick_next_task(0, AUDIO_QUANTUM_PERIOD_US).unwrap(),
            Some(2)
        );
        // Core is now active until task 2 sleeps again.
        assert_eq!(
            sched.core_next_wake_us(0, AUDIO_QUANTUM_PERIOD_US).unwrap(),
            Some(AUDIO_QUANTUM_PERIOD_US)
        );
    }

    #[test]
    fn test_class_priority_hierarchy_on_same_core() {
        let mut sched = PeCoreScheduler::from_topology(&[p_core(0, 4_800)]).unwrap();

        // Admit in reverse priority order.
        sched
            .admit_task(1, SchedClass::BackgroundEfficiency, 1u64 << 0, 0)
            .unwrap();
        sched
            .admit_task(2, SchedClass::Normal, 1u64 << 0, 0)
            .unwrap();
        sched
            .admit_task(3, SchedClass::InteractiveUi, 1u64 << 0, 0)
            .unwrap();
        sched
            .admit_task(
                4,
                SchedClass::HardRealtime {
                    period_us: 4_000,
                    runtime_us: 500,
                    deadline_us: 4_000,
                },
                1u64 << 0,
                0,
            )
            .unwrap();

        assert_eq!(sched.pick_next_task(0, 0).unwrap(), Some(4));
        sched.sleep_task(4, 4_000).unwrap();

        assert_eq!(sched.pick_next_task(0, 0).unwrap(), Some(3));
        sched.sleep_task(3, 4_000).unwrap();

        assert_eq!(sched.pick_next_task(0, 0).unwrap(), Some(2));
        sched.sleep_task(2, 4_000).unwrap();

        assert_eq!(sched.pick_next_task(0, 0).unwrap(), Some(1));
    }

    #[test]
    fn test_core_offline_migrates_tasks_and_blocks_dispatch() {
        let mut sched =
            PeCoreScheduler::from_topology(&[p_core(0, 4_800), p_core(1, 4_800)]).unwrap();

        assert_eq!(
            sched
                .admit_task(1, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
                .unwrap(),
            0
        );
        let summary = sched.set_core_online(0, false).unwrap();
        assert_eq!(summary.migrated, 1);
        assert_eq!(sched.get_task(1).unwrap().assigned_core, 1);

        // Dispatching or computing idle plan on offline core 0 returns CoreOffline.
        assert_eq!(
            sched.pick_next_task(0, 0).unwrap_err(),
            SchedError::CoreOffline
        );
        assert_eq!(
            sched.core_idle_plan(0, 0).unwrap_err(),
            SchedError::CoreOffline
        );
    }

    #[test]
    fn test_task_removal_reclaims_rt_utilization() {
        let mut sched = PeCoreScheduler::from_topology(&[p_core(0, 5_000)]).unwrap();

        let heavy_rt = SchedClass::HardRealtime {
            period_us: 1_000,
            runtime_us: 600,
            deadline_us: 1_000,
        };
        sched.admit_task(1, heavy_rt, AFFINITY_ANY, 0).unwrap();
        assert_eq!(sched.core_load(0).unwrap().rt_util_permille, 600);

        // Second 600 permille task rejected (1200 > 800).
        assert_eq!(
            sched.admit_task(2, heavy_rt, AFFINITY_ANY, 0).unwrap_err(),
            SchedError::RtAdmissionRejected
        );

        // Remove task 1 -> utilization drops to 0, task 2 now admitted.
        sched.remove_task(1).unwrap();
        assert_eq!(sched.core_load(0).unwrap().rt_util_permille, 0);
        assert_eq!(sched.admit_task(2, heavy_rt, AFFINITY_ANY, 0).unwrap(), 0);
    }

    #[test]
    fn test_invalid_topology_and_rt_parameter_validation() {
        // Out-of-range core_id (>= 64).
        assert_eq!(
            PeCoreScheduler::from_topology(&[p_core(64, 4_000)]).err(),
            Some(SchedError::InvalidCoreId)
        );
        // Duplicate core_id.
        assert_eq!(
            PeCoreScheduler::from_topology(&[p_core(0, 4_000), e_core(0, 3_000)]).err(),
            Some(SchedError::DuplicateCoreId)
        );

        let mut sched = PeCoreScheduler::from_topology(&[p_core(0, 4_800)]).unwrap();
        // task_id == 0 rejected.
        assert_eq!(
            sched
                .admit_task(0, SchedClass::Normal, AFFINITY_ANY, 0)
                .unwrap_err(),
            SchedError::InvalidTaskId
        );
        // Invalid RT params: period == 0, runtime > deadline, deadline > period.
        assert_eq!(
            sched
                .admit_task(
                    1,
                    SchedClass::HardRealtime {
                        period_us: 0,
                        runtime_us: 100,
                        deadline_us: 100,
                    },
                    AFFINITY_ANY,
                    0,
                )
                .unwrap_err(),
            SchedError::InvalidRtParams
        );
        assert_eq!(
            sched
                .admit_task(
                    2,
                    SchedClass::HardRealtime {
                        period_us: 1_000,
                        runtime_us: 600,
                        deadline_us: 500,
                    },
                    AFFINITY_ANY,
                    0,
                )
                .unwrap_err(),
            SchedError::InvalidRtParams
        );
        assert_eq!(
            sched
                .admit_task(
                    3,
                    SchedClass::HardRealtime {
                        period_us: 1_000,
                        runtime_us: 500,
                        deadline_us: 1_500,
                    },
                    AFFINITY_ANY,
                    0,
                )
                .unwrap_err(),
            SchedError::InvalidRtParams
        );

        // Duplicate task_id rejected.
        sched
            .admit_task(10, SchedClass::Normal, AFFINITY_ANY, 0)
            .unwrap();
        assert_eq!(
            sched
                .admit_task(10, SchedClass::Normal, AFFINITY_ANY, 0)
                .unwrap_err(),
            SchedError::DuplicateTaskId
        );
    }

    #[test]
    fn test_64_core_full_topology_scaling() {
        let mut sched = PeCoreScheduler::new();
        for id in 0..16u8 {
            sched.register_core(p_core(id, 5_200)).unwrap();
        }
        for id in 16..64u8 {
            sched.register_core(e_core(id, 3_400)).unwrap();
        }
        assert_eq!(sched.core_count(), MAX_CORES);

        // Pin a background task to core 63 (highest bit in u64 affinity mask).
        let c63 = sched
            .admit_task(1, SchedClass::BackgroundEfficiency, 1u64 << 63, 0)
            .unwrap();
        assert_eq!(c63, 63);

        // Admit 16 InteractiveUi tasks -> spread cleanly across all 16 P-cores (0..16).
        for tid in 10..26u32 {
            let assigned = sched
                .admit_task(tid, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
                .unwrap();
            assert!(assigned < 16);
        }
        for id in 0..16u8 {
            assert_eq!(sched.core_load(id).unwrap().task_count, 1);
        }

        // Throttle P-core 0 -> evacuates its task to another healthy P-core.
        let summary = sched.set_thermal_throttled(0, true).unwrap();
        assert_eq!(summary.migrated, 1);
        assert_eq!(sched.core_load(0).unwrap().task_count, 0);
        assert_eq!(
            sched.core_idle_plan(0, 5_000).unwrap().target_cstate,
            CStateTarget::C6DeepPowerDown
        );
    }
}
