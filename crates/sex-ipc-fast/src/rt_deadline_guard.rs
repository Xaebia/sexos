// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Hard Real-Time Budget Enforcer & Transitive Priority-Inheritance Protocol.
//!
//! Provides deterministic, zero-heap, `#![no_std]`-compatible real-time
//! deadline/budget enforcement and transitive priority inheritance for
//! SexOS IPC and scheduler fast paths:
//!
//! - **Hard Real-Time Budgets ([`RtBudget`], [`RtBudgetState`]):**
//!   Enforces periodic runtime budgets for 240 Hz display
//!   ([`DISPLAY_240HZ_PERIOD_US`] = `4_166` us), pro-audio
//!   ([`AUDIO_QUANTUM_PERIOD_US`] = `2_667` us), and custom RT tasks with
//!   exact integer period-boundary replenishment, overrun throttling
//!   (`budget_overruns`), and deadline-miss accounting (`deadline_misses`).
//! - **Transitive Priority Inheritance ([`PriorityInheritanceTable`]):**
//!   Tracks tasks (`base_priority`, `effective_priority`, where higher numeric
//!   value = higher priority), locks (`LockId`, `owner`), and wait edges
//!   (`blocked_on`). When a high-priority task blocks on a lock held by a
//!   lower-priority task—including multi-hop chains
//!   `T_high -> L1 -> T_mid -> L2 -> T_low`—every holder along the chain is
//!   transitively boosted to `effective_priority = max(...)`. Lock cycles are
//!   detected and rejected *before* mutating state
//!   ([`LockError::DeadlockCycleDetected`]), and `unlock` cleanly restores
//!   each holder's `effective_priority` from its base priority and any
//!   remaining held locks' waiters.
//! - **Unified Guard ([`RtDeadlineGuard`]):**
//!   Combines [`PriorityInheritanceTable`] with per-task [`RtBudgetState`]
//!   and deterministic next-runnable-task selection.
//!
//! Pure `#![no_std]` (no `alloc` required), `#![forbid(unsafe_code)]`, zero
//! external dependencies, and pure integer arithmetic (`+soft-float` safe).

use core::fmt;

/// Period in microseconds for a 240 Hz display compositor frame (`1_000_000 / 240`).
pub const DISPLAY_240HZ_PERIOD_US: u64 = 4_166;

/// Period in microseconds for a pro-audio quantum (128 samples @ 48 kHz = `2_666.67` us).
pub const AUDIO_QUANTUM_PERIOD_US: u64 = 2_667;

/// Maximum number of tasks tracked in a fixed-capacity [`PriorityInheritanceTable`].
pub const MAX_TASKS: usize = 64;

/// Maximum number of locks tracked in a fixed-capacity [`PriorityInheritanceTable`].
pub const MAX_LOCKS: usize = 64;

/// Opaque task identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u32);

/// Opaque mutex / resource lock identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LockId(pub u32);

/// Hard real-time periodic budget specification (all durations in microseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtBudget {
    /// Period length in microseconds (`period_us > 0`).
    pub period_us: u64,
    /// Maximum CPU runtime permitted per period (`0 < max_runtime_us <= deadline_us`).
    pub max_runtime_us: u64,
    /// Relative deadline within each period (`max_runtime_us <= deadline_us <= period_us`).
    pub deadline_us: u64,
}

/// Errors returned when constructing or validating an [`RtBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// One or more budget parameters are zero or violate `max_runtime_us <= deadline_us <= period_us`.
    InvalidBudget,
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetError::InvalidBudget => f.write_str("invalid RT budget parameters"),
        }
    }
}

impl RtBudget {
    /// Constructs and validates a custom [`RtBudget`].
    pub const fn new(
        period_us: u64,
        max_runtime_us: u64,
        deadline_us: u64,
    ) -> Result<Self, BudgetError> {
        if period_us == 0
            || max_runtime_us == 0
            || deadline_us == 0
            || max_runtime_us > deadline_us
            || deadline_us > period_us
        {
            return Err(BudgetError::InvalidBudget);
        }
        Ok(Self {
            period_us,
            max_runtime_us,
            deadline_us,
        })
    }

    /// Preset budget for a 240 Hz display compositor task (`period = deadline = 4_166 us`).
    pub const fn display_240hz(max_runtime_us: u64) -> Result<Self, BudgetError> {
        Self::new(
            DISPLAY_240HZ_PERIOD_US,
            max_runtime_us,
            DISPLAY_240HZ_PERIOD_US,
        )
    }

    /// Preset budget for a pro-audio quantum task (`period = deadline = 2_667 us`).
    pub const fn audio_quantum(max_runtime_us: u64) -> Result<Self, BudgetError> {
        Self::new(
            AUDIO_QUANTUM_PERIOD_US,
            max_runtime_us,
            AUDIO_QUANTUM_PERIOD_US,
        )
    }

    /// Validates this budget's invariants.
    pub const fn validate(&self) -> Result<(), BudgetError> {
        if self.period_us == 0
            || self.max_runtime_us == 0
            || self.deadline_us == 0
            || self.max_runtime_us > self.deadline_us
            || self.deadline_us > self.period_us
        {
            return Err(BudgetError::InvalidBudget);
        }
        Ok(())
    }

    /// Returns the CPU utilization in parts-per-million (`0..=1_000_000`) using pure integer math.
    pub const fn utilization_ppm(&self) -> u64 {
        if self.period_us == 0 {
            return 0;
        }
        let num = (self.max_runtime_us as u128) * 1_000_000u128;
        let den = self.period_us as u128;
        (num / den) as u64
    }
}

/// Outcome of charging runtime against an [`RtBudgetState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetStatus {
    /// Execution remained strictly within the period's runtime budget.
    WithinBudget {
        /// Remaining runtime microseconds in the current period.
        remaining_us: u64,
    },
    /// Execution consumed the exact remaining budget; task is now throttled until next period.
    Exhausted,
    /// Execution exceeded the period's runtime budget (or was charged while already throttled).
    Overrun {
        /// Microseconds by which the charge exceeded the remaining budget.
        overrun_us: u64,
    },
}

/// Outcome of completing a periodic RT job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlineVerdict {
    /// Job completed on or before `abs_deadline_us`.
    Met {
        /// Microseconds of slack remaining before the deadline.
        slack_us: u64,
    },
    /// Job completed after `abs_deadline_us`.
    Missed {
        /// Microseconds past the deadline.
        lateness_us: u64,
    },
}

/// Runtime accounting and throttling state for a single hard real-time task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtBudgetState {
    budget: RtBudget,
    period_start_us: u64,
    abs_deadline_us: u64,
    runtime_used_us: u64,
    throttled: bool,
    job_completed: bool,
    deadline_miss_recorded: bool,
    budget_overruns: u64,
    deadline_misses: u64,
    completed_periods: u64,
}

impl RtBudgetState {
    /// Creates a new budget tracker starting at `start_us`.
    pub const fn new(budget: RtBudget, start_us: u64) -> Result<Self, BudgetError> {
        if let Err(e) = budget.validate() {
            return Err(e);
        }
        Ok(Self {
            budget,
            period_start_us: start_us,
            abs_deadline_us: start_us.saturating_add(budget.deadline_us),
            runtime_used_us: 0,
            throttled: false,
            job_completed: false,
            deadline_miss_recorded: false,
            budget_overruns: 0,
            deadline_misses: 0,
            completed_periods: 0,
        })
    }

    /// Returns the static [`RtBudget`] specification.
    pub const fn budget(&self) -> RtBudget {
        self.budget
    }

    /// Returns the current period's start timestamp in microseconds.
    pub const fn period_start_us(&self) -> u64 {
        self.period_start_us
    }

    /// Returns the current period's absolute deadline in microseconds.
    pub const fn abs_deadline_us(&self) -> u64 {
        self.abs_deadline_us
    }

    /// Returns the runtime consumed in the current period (capped at `max_runtime_us`).
    pub const fn runtime_used_us(&self) -> u64 {
        self.runtime_used_us
    }

    /// Returns the remaining runtime budget in the current period.
    pub const fn remaining_budget_us(&self) -> u64 {
        self.budget.max_runtime_us.saturating_sub(self.runtime_used_us)
    }

    /// Returns `true` if the task is currently throttled for the remainder of this period.
    pub const fn is_throttled(&self) -> bool {
        self.throttled
    }

    /// Returns `true` if the current period's job has been marked complete.
    pub const fn is_job_completed(&self) -> bool {
        self.job_completed
    }

    /// Returns total cumulative budget overrun events.
    pub const fn budget_overruns(&self) -> u64 {
        self.budget_overruns
    }

    /// Returns total cumulative deadline misses.
    pub const fn deadline_misses(&self) -> u64 {
        self.deadline_misses
    }

    /// Returns total number of period boundaries crossed.
    pub const fn completed_periods(&self) -> u64 {
        self.completed_periods
    }

    /// Advances the period window if `now_us` has crossed one or more period boundaries.
    ///
    /// If the previous period's job was not completed before rollover, records a
    /// deadline miss (without double-counting if already recorded). Also checks
    /// whether the current period's deadline has elapsed.
    ///
    /// Returns the number of period boundaries crossed.
    pub fn replenish_if_due(&mut self, now_us: u64) -> u64 {
        if now_us < self.period_start_us {
            return 0;
        }
        let elapsed = now_us - self.period_start_us;
        if elapsed >= self.budget.period_us {
            if !self.job_completed && !self.deadline_miss_recorded {
                self.deadline_misses = self.deadline_misses.saturating_add(1);
            }
            let periods = elapsed / self.budget.period_us;
            let advance = periods.saturating_mul(self.budget.period_us);
            self.period_start_us = self.period_start_us.saturating_add(advance);
            self.abs_deadline_us = self.period_start_us.saturating_add(self.budget.deadline_us);
            self.runtime_used_us = 0;
            self.throttled = false;
            self.job_completed = false;
            self.deadline_miss_recorded = false;
            self.completed_periods = self.completed_periods.saturating_add(periods);

            // Check whether the newly entered period's deadline is already past.
            if now_us > self.abs_deadline_us {
                self.deadline_misses = self.deadline_misses.saturating_add(1);
                self.deadline_miss_recorded = true;
            }
            return periods;
        }

        if !self.job_completed && !self.deadline_miss_recorded && now_us > self.abs_deadline_us {
            self.deadline_misses = self.deadline_misses.saturating_add(1);
            self.deadline_miss_recorded = true;
        }
        0
    }

    /// Charges `delta_us` of execution at timestamp `now_us`.
    ///
    /// Automatically replenishes if `now_us` has crossed a period boundary.
    /// Exceeding `max_runtime_us` (or charging while already throttled) throttles
    /// the task for the rest of the period and increments `budget_overruns`.
    pub fn charge_runtime(&mut self, now_us: u64, delta_us: u64) -> BudgetStatus {
        self.replenish_if_due(now_us);

        if delta_us == 0 {
            if self.throttled {
                return BudgetStatus::Exhausted;
            }
            return BudgetStatus::WithinBudget {
                remaining_us: self.remaining_budget_us(),
            };
        }

        if self.throttled {
            self.budget_overruns = self.budget_overruns.saturating_add(1);
            return BudgetStatus::Overrun {
                overrun_us: delta_us,
            };
        }

        let new_used = self.runtime_used_us.saturating_add(delta_us);
        if new_used > self.budget.max_runtime_us {
            let overrun_us = new_used - self.budget.max_runtime_us;
            self.runtime_used_us = self.budget.max_runtime_us;
            self.throttled = true;
            self.budget_overruns = self.budget_overruns.saturating_add(1);
            BudgetStatus::Overrun { overrun_us }
        } else if new_used == self.budget.max_runtime_us {
            self.runtime_used_us = new_used;
            self.throttled = true;
            BudgetStatus::Exhausted
        } else {
            self.runtime_used_us = new_used;
            BudgetStatus::WithinBudget {
                remaining_us: self.budget.max_runtime_us - new_used,
            }
        }
    }

    /// Marks the current period's job complete at `now_us` and evaluates deadline compliance.
    pub fn complete_job(&mut self, now_us: u64) -> DeadlineVerdict {
        if now_us <= self.abs_deadline_us {
            self.job_completed = true;
            DeadlineVerdict::Met {
                slack_us: self.abs_deadline_us - now_us,
            }
        } else {
            if !self.deadline_miss_recorded {
                self.deadline_misses = self.deadline_misses.saturating_add(1);
                self.deadline_miss_recorded = true;
            }
            self.job_completed = true;
            DeadlineVerdict::Missed {
                lateness_us: now_us - self.abs_deadline_us,
            }
        }
    }
}

/// Errors returned by [`PriorityInheritanceTable`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockError {
    /// Task table capacity (`MAX_TASKS`) exceeded.
    TaskTableFull,
    /// Lock table capacity (`MAX_LOCKS`) exceeded.
    LockTableFull,
    /// Task ID is already registered.
    DuplicateTask,
    /// Lock ID is already registered.
    DuplicateLock,
    /// Referenced task ID is not registered.
    UnknownTask,
    /// Referenced lock ID is not registered.
    UnknownLock,
    /// Task is already blocked waiting on a lock.
    TaskAlreadyBlocked,
    /// Task is not currently blocked on any lock.
    TaskNotBlocked,
    /// Acquiring this lock would form a wait-for cycle (deadlock); rejected before mutating state.
    DeadlockCycleDetected,
    /// Caller does not own the lock being unlocked.
    NotLockOwner,
    /// Cannot unregister a task that still owns locks or is blocked on a lock.
    TaskBusy,
    /// Cannot unregister a lock that is currently owned or has waiting tasks.
    LockBusy,
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LockError::TaskTableFull => f.write_str("priority inheritance task table full"),
            LockError::LockTableFull => f.write_str("priority inheritance lock table full"),
            LockError::DuplicateTask => f.write_str("duplicate task ID"),
            LockError::DuplicateLock => f.write_str("duplicate lock ID"),
            LockError::UnknownTask => f.write_str("unknown task ID"),
            LockError::UnknownLock => f.write_str("unknown lock ID"),
            LockError::TaskAlreadyBlocked => f.write_str("task is already blocked on a lock"),
            LockError::TaskNotBlocked => f.write_str("task is not blocked on any lock"),
            LockError::DeadlockCycleDetected => {
                f.write_str("deadlock cycle detected; lock acquisition refused")
            }
            LockError::NotLockOwner => f.write_str("task does not own the specified lock"),
            LockError::TaskBusy => f.write_str("task still owns or waits on a lock"),
            LockError::LockBusy => f.write_str("lock is currently held or has waiters"),
        }
    }
}

/// Outcome of a successful [`PriorityInheritanceTable::try_lock`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockOutcome {
    /// Lock was uncontended and acquired immediately.
    Acquired,
    /// Lock was held by `owner`; caller is now blocked and transitive PI was applied.
    Blocked {
        /// Current owner of the contended lock.
        owner: TaskId,
        /// Number of lock holders along the wait-for chain whose `effective_priority` increased.
        boosted_holders: usize,
    },
}

/// Invariant violation reported by [`PriorityInheritanceTable::verify_invariants`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantViolation {
    /// A task has `effective_priority < base_priority`.
    EffectiveBelowBase(TaskId),
    /// A blocked task points to a missing or unowned lock.
    DanglingWaitEdge(TaskId, LockId),
    /// A lock holder has lower `effective_priority` than a waiter blocked on its lock.
    PriorityInversion {
        /// Lock holder whose priority is too low.
        holder: TaskId,
        /// Waiter whose effective priority exceeds the holder's.
        waiter: TaskId,
    },
    /// A task's `effective_priority` does not match the exact least fixed point (stale boost).
    StaleEffectivePriority {
        /// Task with mismatched effective priority.
        task: TaskId,
        /// Expected exact effective priority.
        expected: u8,
        /// Actual stored effective priority.
        actual: u8,
    },
    /// A cycle exists in the wait-for graph.
    CyclePresent(TaskId),
}

/// Per-task entry in [`PriorityInheritanceTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PiTask {
    /// Task identifier.
    pub id: TaskId,
    /// Static base priority (higher number = higher priority).
    pub base_priority: u8,
    /// Dynamic effective priority (`>= base_priority` and `>= max(waiter.effective_priority)`).
    pub effective_priority: u8,
    /// Lock this task is currently blocked on, if any.
    pub blocked_on: Option<LockId>,
    /// Monotonic wait sequence number for deterministic FIFO tie-breaking among equal-priority waiters.
    wait_seq: u64,
}

/// Per-lock entry in [`PriorityInheritanceTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PiLock {
    /// Lock identifier.
    pub id: LockId,
    /// Current lock owner, if held.
    pub owner: Option<TaskId>,
}

/// Fixed-capacity Transitive Priority-Inheritance Protocol table.
///
/// Guarantees:
/// - `effective_priority >= base_priority` for every registered task.
/// - For every task `w` blocked on lock `L` held by `h`, `h.effective_priority >= w.effective_priority`.
/// - No stale boosts: `h.effective_priority == max(h.base_priority, max_{w waiting on locks held by h} w.effective_priority)`.
/// - Acyclicity: any `try_lock` that would introduce a cycle is rejected with
///   [`LockError::DeadlockCycleDetected`] before modifying any state.
#[derive(Debug, Clone)]
pub struct PriorityInheritanceTable {
    tasks: [Option<PiTask>; MAX_TASKS],
    locks: [Option<PiLock>; MAX_LOCKS],
    next_wait_seq: u64,
}

impl Default for PriorityInheritanceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorityInheritanceTable {
    /// Creates an empty [`PriorityInheritanceTable`].
    pub const fn new() -> Self {
        Self {
            tasks: [None; MAX_TASKS],
            locks: [None; MAX_LOCKS],
            next_wait_seq: 1,
        }
    }

    fn find_task_idx(&self, id: TaskId) -> Option<usize> {
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(t) = self.tasks[i] {
                if t.id == id {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    fn find_lock_idx(&self, id: LockId) -> Option<usize> {
        let mut i = 0;
        while i < MAX_LOCKS {
            if let Some(l) = self.locks[i] {
                if l.id == id {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    /// Registers a new task with `base_priority` (higher number = higher priority).
    pub fn register_task(&mut self, id: TaskId, base_priority: u8) -> Result<(), LockError> {
        if self.find_task_idx(id).is_some() {
            return Err(LockError::DuplicateTask);
        }
        let mut i = 0;
        while i < MAX_TASKS {
            if self.tasks[i].is_none() {
                self.tasks[i] = Some(PiTask {
                    id,
                    base_priority,
                    effective_priority: base_priority,
                    blocked_on: None,
                    wait_seq: 0,
                });
                return Ok(());
            }
            i += 1;
        }
        Err(LockError::TaskTableFull)
    }

    /// Unregisters a task that neither owns any locks nor is blocked on any lock.
    pub fn unregister_task(&mut self, id: TaskId) -> Result<(), LockError> {
        let idx = self.find_task_idx(id).ok_or(LockError::UnknownTask)?;
        if let Some(task) = self.tasks[idx] {
            if task.blocked_on.is_some() {
                return Err(LockError::TaskBusy);
            }
        }
        let mut i = 0;
        while i < MAX_LOCKS {
            if let Some(l) = self.locks[i] {
                if l.owner == Some(id) {
                    return Err(LockError::TaskBusy);
                }
            }
            i += 1;
        }
        self.tasks[idx] = None;
        Ok(())
    }

    /// Registers a new unowned lock.
    pub fn register_lock(&mut self, id: LockId) -> Result<(), LockError> {
        if self.find_lock_idx(id).is_some() {
            return Err(LockError::DuplicateLock);
        }
        let mut i = 0;
        while i < MAX_LOCKS {
            if self.locks[i].is_none() {
                self.locks[i] = Some(PiLock { id, owner: None });
                return Ok(());
            }
            i += 1;
        }
        Err(LockError::LockTableFull)
    }

    /// Unregisters a lock that is neither owned nor waited on by any task.
    pub fn unregister_lock(&mut self, id: LockId) -> Result<(), LockError> {
        let idx = self.find_lock_idx(id).ok_or(LockError::UnknownLock)?;
        if let Some(l) = self.locks[idx] {
            if l.owner.is_some() {
                return Err(LockError::LockBusy);
            }
        }
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(t) = self.tasks[i] {
                if t.blocked_on == Some(id) {
                    return Err(LockError::LockBusy);
                }
            }
            i += 1;
        }
        self.locks[idx] = None;
        Ok(())
    }

    /// Updates a task's `base_priority` and recomputes transitive effective priorities.
    pub fn set_base_priority(&mut self, id: TaskId, new_base: u8) -> Result<(), LockError> {
        let idx = self.find_task_idx(id).ok_or(LockError::UnknownTask)?;
        if let Some(ref mut task) = self.tasks[idx] {
            task.base_priority = new_base;
        }
        self.recompute_all_effective_priorities();
        Ok(())
    }

    /// Returns a reference to a registered task's PI state.
    pub fn task(&self, id: TaskId) -> Option<&PiTask> {
        let idx = self.find_task_idx(id)?;
        self.tasks[idx].as_ref()
    }

    /// Returns a reference to a registered lock's state.
    pub fn lock(&self, id: LockId) -> Option<&PiLock> {
        let idx = self.find_lock_idx(id)?;
        self.locks[idx].as_ref()
    }

    /// Returns the task's current `effective_priority`.
    pub fn effective_priority(&self, id: TaskId) -> Option<u8> {
        self.task(id).map(|t| t.effective_priority)
    }

    /// Returns the task's static `base_priority`.
    pub fn base_priority(&self, id: TaskId) -> Option<u8> {
        self.task(id).map(|t| t.base_priority)
    }

    /// Returns the current owner of `lock_id`, if any.
    pub fn lock_owner(&self, lock_id: LockId) -> Option<TaskId> {
        self.lock(lock_id).and_then(|l| l.owner)
    }

    /// Returns the lock `task_id` is currently blocked on, if any.
    pub fn blocked_on(&self, task_id: TaskId) -> Option<LockId> {
        self.task(task_id).and_then(|t| t.blocked_on)
    }

    /// Attempts to acquire `lock_id` on behalf of `task_id`.
    ///
    /// - If `lock_id` is free, `task_id` immediately becomes the owner ([`LockOutcome::Acquired`]).
    /// - If `lock_id` is held by another task, checks for wait-for cycles **before**
    ///   mutating state; if a cycle would form (including self-deadlock `T -> L -> T`),
    ///   returns [`Err(LockError::DeadlockCycleDetected)`].
    /// - Otherwise marks `task_id` as blocked on `lock_id` and transitively boosts
    ///   every lock holder along the chain to `effective_priority = max(...)`.
    pub fn try_lock(&mut self, task_id: TaskId, lock_id: LockId) -> Result<LockOutcome, LockError> {
        let task_idx = self.find_task_idx(task_id).ok_or(LockError::UnknownTask)?;
        let lock_idx = self.find_lock_idx(lock_id).ok_or(LockError::UnknownLock)?;

        let task_snapshot = self.tasks[task_idx].ok_or(LockError::UnknownTask)?;
        if task_snapshot.blocked_on.is_some() {
            return Err(LockError::TaskAlreadyBlocked);
        }

        let lock_snapshot = self.locks[lock_idx].ok_or(LockError::UnknownLock)?;
        let holder = match lock_snapshot.owner {
            None => {
                if let Some(ref mut l) = self.locks[lock_idx] {
                    l.owner = Some(task_id);
                }
                return Ok(LockOutcome::Acquired);
            }
            Some(owner) if owner == task_id => {
                return Err(LockError::DeadlockCycleDetected);
            }
            Some(owner) => owner,
        };

        // Cycle detection BEFORE any state mutation:
        // Walk holder -> blocked_on -> owner -> ... and verify we never reach task_id or lock_id.
        let mut cursor = holder;
        let mut steps = 0usize;
        while let Some(waited_lock) = self.blocked_on(cursor) {
            steps += 1;
            if steps > MAX_TASKS || waited_lock == lock_id {
                return Err(LockError::DeadlockCycleDetected);
            }
            match self.lock_owner(waited_lock) {
                Some(next_holder) => {
                    if next_holder == task_id {
                        return Err(LockError::DeadlockCycleDetected);
                    }
                    cursor = next_holder;
                }
                None => break,
            }
        }

        // Safe to block: record wait edge.
        let seq = self.next_wait_seq;
        self.next_wait_seq = self.next_wait_seq.saturating_add(1);
        if let Some(ref mut t) = self.tasks[task_idx] {
            t.blocked_on = Some(lock_id);
            t.wait_seq = seq;
        }

        // Transitive priority inheritance propagation along the holder chain.
        let mut boost_prio = task_snapshot.effective_priority;
        let mut cur_holder = holder;
        let mut boosted_holders = 0usize;
        let mut hops = 0usize;

        while hops <= MAX_TASKS {
            hops += 1;
            let h_idx = match self.find_task_idx(cur_holder) {
                Some(i) => i,
                None => break,
            };
            let next_lock = {
                let h_task = match self.tasks[h_idx].as_mut() {
                    Some(t) => t,
                    None => break,
                };
                if h_task.effective_priority < boost_prio {
                    h_task.effective_priority = boost_prio;
                    boosted_holders += 1;
                }
                boost_prio = h_task.effective_priority;
                h_task.blocked_on
            };

            match next_lock {
                Some(nl) => match self.lock_owner(nl) {
                    Some(nh) => cur_holder = nh,
                    None => break,
                },
                None => break,
            }
        }

        Ok(LockOutcome::Blocked {
            owner: holder,
            boosted_holders,
        })
    }

    /// Releases `lock_id` held by `task_id`.
    ///
    /// - If one or more tasks are blocked on `lock_id`, hands ownership directly
    ///   to the highest-`effective_priority` waiter (FIFO on equal priority) and
    ///   returns `Ok(Some(new_owner))`.
    /// - Cleanly restores `task_id`'s (and every affected task's) `effective_priority`
    ///   by recomputing from base priorities and all remaining held locks' waiters.
    pub fn unlock(
        &mut self,
        task_id: TaskId,
        lock_id: LockId,
    ) -> Result<Option<TaskId>, LockError> {
        let _task_idx = self.find_task_idx(task_id).ok_or(LockError::UnknownTask)?;
        let lock_idx = self.find_lock_idx(lock_id).ok_or(LockError::UnknownLock)?;

        let current_owner = self.locks[lock_idx].and_then(|l| l.owner);
        if current_owner != Some(task_id) {
            return Err(LockError::NotLockOwner);
        }

        // Select the highest-effective-priority waiter blocked on lock_id (FIFO tie-break).
        let mut best_waiter_idx: Option<usize> = None;
        let mut best_prio: u8 = 0;
        let mut best_seq: u64 = u64::MAX;

        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(t) = self.tasks[i] {
                if t.blocked_on == Some(lock_id) {
                    let is_better = match best_waiter_idx {
                        None => true,
                        Some(_) => {
                            t.effective_priority > best_prio
                                || (t.effective_priority == best_prio && t.wait_seq < best_seq)
                        }
                    };
                    if is_better {
                        best_waiter_idx = Some(i);
                        best_prio = t.effective_priority;
                        best_seq = t.wait_seq;
                    }
                }
            }
            i += 1;
        }

        let new_owner = if let Some(w_idx) = best_waiter_idx {
            let w_id = self.tasks[w_idx].map(|t| t.id);
            if let Some(ref mut w) = self.tasks[w_idx] {
                w.blocked_on = None;
                w.wait_seq = 0;
            }
            if let Some(ref mut l) = self.locks[lock_idx] {
                l.owner = w_id;
            }
            w_id
        } else {
            if let Some(ref mut l) = self.locks[lock_idx] {
                l.owner = None;
            }
            None
        };

        // Recompute exact effective priorities across the DAG.
        self.recompute_all_effective_priorities();
        Ok(new_owner)
    }

    /// Removes a blocked task from its lock wait (e.g. timeout or signal) and
    /// recomputes transitive effective priorities for all remaining holders.
    pub fn cancel_wait(&mut self, task_id: TaskId) -> Result<(), LockError> {
        let task_idx = self.find_task_idx(task_id).ok_or(LockError::UnknownTask)?;
        let is_blocked = self.tasks[task_idx].and_then(|t| t.blocked_on).is_some();
        if !is_blocked {
            return Err(LockError::TaskNotBlocked);
        }
        if let Some(ref mut t) = self.tasks[task_idx] {
            t.blocked_on = None;
            t.wait_seq = 0;
        }
        self.recompute_all_effective_priorities();
        Ok(())
    }

    /// Computes the exact least fixed point:
    /// `eff(u) = max(base(u), max_{w blocked on lock held by u} eff(w))`.
    ///
    /// Because the wait-for graph is acyclic, convergence is guaranteed in at
    /// most `MAX_TASKS` passes.
    fn recompute_all_effective_priorities(&mut self) {
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(ref mut t) = self.tasks[i] {
                t.effective_priority = t.base_priority;
            }
            i += 1;
        }

        let mut pass = 0;
        while pass <= MAX_TASKS {
            let mut changed = false;
            let mut t_idx = 0;
            while t_idx < MAX_TASKS {
                if let Some(waiter) = self.tasks[t_idx] {
                    if let Some(lock_id) = waiter.blocked_on {
                        if let Some(owner_id) = self.lock_owner(lock_id) {
                            if let Some(owner_idx) = self.find_task_idx(owner_id) {
                                if let Some(ref mut owner) = self.tasks[owner_idx] {
                                    if owner.effective_priority < waiter.effective_priority {
                                        owner.effective_priority = waiter.effective_priority;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                t_idx += 1;
            }
            if !changed {
                break;
            }
            pass += 1;
        }
    }

    /// Verifies all priority-inheritance and deadlock-freedom invariants:
    /// 1. Every task has `effective_priority >= base_priority`.
    /// 2. Every blocked task points to an existing, owned lock.
    /// 3. No wait-for cycle exists.
    /// 4. For every waiter `w` blocked on a lock held by `h`,
    ///    `h.effective_priority >= w.effective_priority`.
    /// 5. No stale priority boosts remain: each task's `effective_priority`
    ///    equals the exact least fixed point.
    pub fn verify_invariants(&self) -> Result<(), InvariantViolation> {
        // 1, 2, 3, 4: direct per-task checks.
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(t) = self.tasks[i] {
                if t.effective_priority < t.base_priority {
                    return Err(InvariantViolation::EffectiveBelowBase(t.id));
                }
                if let Some(lock_id) = t.blocked_on {
                    let owner_id = match self.lock_owner(lock_id) {
                        Some(o) if self.find_task_idx(o).is_some() => o,
                        _ => return Err(InvariantViolation::DanglingWaitEdge(t.id, lock_id)),
                    };
                    let owner_eff = self
                        .effective_priority(owner_id)
                        .ok_or(InvariantViolation::DanglingWaitEdge(t.id, lock_id))?;
                    if owner_eff < t.effective_priority {
                        return Err(InvariantViolation::PriorityInversion {
                            holder: owner_id,
                            waiter: t.id,
                        });
                    }

                    // Walk chain from t to guarantee acyclicity.
                    let mut cursor = owner_id;
                    let mut steps = 0usize;
                    while let Some(next_lock) = self.blocked_on(cursor) {
                        steps += 1;
                        if steps > MAX_TASKS || cursor == t.id {
                            return Err(InvariantViolation::CyclePresent(t.id));
                        }
                        match self.lock_owner(next_lock) {
                            Some(next_owner) => {
                                if next_owner == t.id {
                                    return Err(InvariantViolation::CyclePresent(t.id));
                                }
                                cursor = next_owner;
                            }
                            None => break,
                        }
                    }
                }
            }
            i += 1;
        }

        // 5: exact fixed-point verification (ensures zero leaked/stale boosts).
        let mut expected = [0u8; MAX_TASKS];
        let mut k = 0;
        while k < MAX_TASKS {
            if let Some(t) = self.tasks[k] {
                expected[k] = t.base_priority;
            }
            k += 1;
        }

        let mut pass = 0;
        while pass <= MAX_TASKS {
            let mut changed = false;
            let mut idx = 0;
            while idx < MAX_TASKS {
                if let Some(waiter) = self.tasks[idx] {
                    if let Some(lock_id) = waiter.blocked_on {
                        if let Some(owner_id) = self.lock_owner(lock_id) {
                            if let Some(owner_idx) = self.find_task_idx(owner_id) {
                                if expected[owner_idx] < expected[idx] {
                                    expected[owner_idx] = expected[idx];
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                idx += 1;
            }
            if !changed {
                break;
            }
            pass += 1;
        }

        let mut idx = 0;
        while idx < MAX_TASKS {
            if let Some(t) = self.tasks[idx] {
                if t.effective_priority != expected[idx] {
                    return Err(InvariantViolation::StaleEffectivePriority {
                        task: t.id,
                        expected: expected[idx],
                        actual: t.effective_priority,
                    });
                }
            }
            idx += 1;
        }

        Ok(())
    }
}

/// Errors returned by [`RtDeadlineGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardError {
    /// Underlying lock / priority-inheritance error.
    Lock(LockError),
    /// Underlying RT budget validation error.
    Budget(BudgetError),
    /// Task does not have an RT budget attached.
    NoRtBudget,
}

impl From<LockError> for GuardError {
    fn from(e: LockError) -> Self {
        GuardError::Lock(e)
    }
}

impl From<BudgetError> for GuardError {
    fn from(e: BudgetError) -> Self {
        GuardError::Budget(e)
    }
}

/// Unified Hard Real-Time Budget Enforcer & Transitive Priority-Inheritance Guard.
#[derive(Debug, Clone)]
pub struct RtDeadlineGuard {
    pi: PriorityInheritanceTable,
    budgets: [Option<(TaskId, RtBudgetState)>; MAX_TASKS],
}

impl Default for RtDeadlineGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl RtDeadlineGuard {
    /// Creates an empty [`RtDeadlineGuard`].
    pub const fn new() -> Self {
        Self {
            pi: PriorityInheritanceTable::new(),
            budgets: [None; MAX_TASKS],
        }
    }

    fn find_budget_idx(&self, task_id: TaskId) -> Option<usize> {
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some((id, _)) = self.budgets[i] {
                if id == task_id {
                    return Some(i);
                }
            }
            i += 1;
        }
        None
    }

    /// Registers a hard real-time task with both a priority and a periodic [`RtBudget`].
    pub fn register_rt_task(
        &mut self,
        id: TaskId,
        base_priority: u8,
        budget: RtBudget,
        start_us: u64,
    ) -> Result<(), GuardError> {
        let state = RtBudgetState::new(budget, start_us)?;
        self.pi.register_task(id, base_priority)?;
        let mut i = 0;
        while i < MAX_TASKS {
            if self.budgets[i].is_none() {
                self.budgets[i] = Some((id, state));
                return Ok(());
            }
            i += 1;
        }
        // Roll back PI registration if budget slots were somehow exhausted.
        let _ = self.pi.unregister_task(id);
        Err(GuardError::Lock(LockError::TaskTableFull))
    }

    /// Registers a non-RT (best-effort / background) task participating in priority inheritance.
    pub fn register_normal_task(
        &mut self,
        id: TaskId,
        base_priority: u8,
    ) -> Result<(), GuardError> {
        self.pi.register_task(id, base_priority)?;
        Ok(())
    }

    /// Registers a mutex / resource lock.
    pub fn register_lock(&mut self, lock_id: LockId) -> Result<(), GuardError> {
        self.pi.register_lock(lock_id)?;
        Ok(())
    }

    /// Exposes the underlying [`PriorityInheritanceTable`].
    pub const fn pi_table(&self) -> &PriorityInheritanceTable {
        &self.pi
    }

    /// Exposes a mutable reference to the underlying [`PriorityInheritanceTable`].
    pub fn pi_table_mut(&mut self) -> &mut PriorityInheritanceTable {
        &mut self.pi
    }

    /// Returns the RT budget state for `task_id`, if registered as an RT task.
    pub fn budget_state(&self, task_id: TaskId) -> Option<&RtBudgetState> {
        let idx = self.find_budget_idx(task_id)?;
        self.budgets[idx].as_ref().map(|(_, s)| s)
    }

    /// Delegates [`PriorityInheritanceTable::try_lock`].
    pub fn try_lock(&mut self, task_id: TaskId, lock_id: LockId) -> Result<LockOutcome, LockError> {
        self.pi.try_lock(task_id, lock_id)
    }

    /// Delegates [`PriorityInheritanceTable::unlock`].
    pub fn unlock(
        &mut self,
        task_id: TaskId,
        lock_id: LockId,
    ) -> Result<Option<TaskId>, LockError> {
        self.pi.unlock(task_id, lock_id)
    }

    /// Charges `delta_us` of CPU runtime to an RT task at timestamp `now_us`.
    pub fn charge_runtime(
        &mut self,
        task_id: TaskId,
        now_us: u64,
        delta_us: u64,
    ) -> Result<BudgetStatus, GuardError> {
        let idx = self.find_budget_idx(task_id).ok_or(GuardError::NoRtBudget)?;
        let (_, ref mut state) = self.budgets[idx].as_mut().ok_or(GuardError::NoRtBudget)?;
        Ok(state.charge_runtime(now_us, delta_us))
    }

    /// Marks an RT task's current period job complete at `now_us`.
    pub fn complete_job(
        &mut self,
        task_id: TaskId,
        now_us: u64,
    ) -> Result<DeadlineVerdict, GuardError> {
        let idx = self.find_budget_idx(task_id).ok_or(GuardError::NoRtBudget)?;
        let (_, ref mut state) = self.budgets[idx].as_mut().ok_or(GuardError::NoRtBudget)?;
        Ok(state.complete_job(now_us))
    }

    /// Replenishes all RT tasks whose period boundary has passed as of `now_us`.
    /// Returns total period boundaries crossed across all RT tasks.
    pub fn replenish_all(&mut self, now_us: u64) -> u64 {
        let mut total = 0u64;
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some((_, ref mut state)) = self.budgets[i] {
                total = total.saturating_add(state.replenish_if_due(now_us));
            }
            i += 1;
        }
        total
    }

    /// Sum of CPU utilizations across all registered RT tasks in parts-per-million.
    pub fn total_utilization_ppm(&self) -> u64 {
        let mut total = 0u64;
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some((_, ref state)) = self.budgets[i] {
                total = total.saturating_add(state.budget().utilization_ppm());
            }
            i += 1;
        }
        total
    }

    /// Selects the highest-`effective_priority` runnable task (not blocked, not throttled).
    ///
    /// Tie-breaking among equal `effective_priority`:
    /// 1. Earlier `abs_deadline_us` (RT tasks beat non-RT tasks at equal priority).
    /// 2. Lowest `TaskId`.
    pub fn next_runnable_task(&mut self, now_us: u64) -> Option<TaskId> {
        self.replenish_all(now_us);

        let mut best: Option<(TaskId, u8, u64)> = None;
        let mut i = 0;
        while i < MAX_TASKS {
            if let Some(task) = self.pi.tasks[i] {
                if task.blocked_on.is_some() {
                    i += 1;
                    continue;
                }
                let deadline = match self.budget_state(task.id) {
                    Some(b) if b.is_throttled() => {
                        i += 1;
                        continue;
                    }
                    Some(b) => b.abs_deadline_us(),
                    None => u64::MAX,
                };
                let replace = match best {
                    None => true,
                    Some((best_id, best_prio, best_dl)) => {
                        task.effective_priority > best_prio
                            || (task.effective_priority == best_prio && deadline < best_dl)
                            || (task.effective_priority == best_prio
                                && deadline == best_dl
                                && task.id < best_id)
                    }
                };
                if replace {
                    best = Some((task.id, task.effective_priority, deadline));
                }
            }
            i += 1;
        }
        best.map(|(id, _, _)| id)
    }

    /// Verifies all priority-inheritance invariants.
    pub fn verify_invariants(&self) -> Result<(), InvariantViolation> {
        self.pi.verify_invariants()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_display_240hz_budget_and_replenishment() {
        assert_eq!(DISPLAY_240HZ_PERIOD_US, 4_166);
        let budget = RtBudget::display_240hz(2_000).expect("valid 240Hz budget");
        let mut state = RtBudgetState::new(budget, 0).expect("valid state");

        assert_eq!(state.abs_deadline_us(), 4_166);
        assert_eq!(
            state.charge_runtime(500, 1_200),
            BudgetStatus::WithinBudget { remaining_us: 800 }
        );
        assert_eq!(
            state.charge_runtime(1_800, 800),
            BudgetStatus::Exhausted
        );
        assert!(state.is_throttled());
        assert_eq!(state.budget_overruns(), 0);

        // Complete job before deadline with slack.
        assert_eq!(
            state.complete_job(2_500),
            DeadlineVerdict::Met { slack_us: 1_666 }
        );
        assert_eq!(state.deadline_misses(), 0);

        // Cross period boundary at 4_166 us -> budget replenishes and unthrottles.
        let periods = state.replenish_if_due(4_166);
        assert_eq!(periods, 1);
        assert!(!state.is_throttled());
        assert_eq!(state.runtime_used_us(), 0);
        assert_eq!(state.remaining_budget_us(), 2_000);
        assert_eq!(state.period_start_us(), 4_166);
        assert_eq!(state.abs_deadline_us(), 8_332);
        assert_eq!(state.completed_periods(), 1);
        assert_eq!(state.deadline_misses(), 0);
    }

    #[test]
    fn test_audio_quantum_budget_and_replenishment() {
        assert_eq!(AUDIO_QUANTUM_PERIOD_US, 2_667);
        let budget = RtBudget::audio_quantum(1_000).expect("valid audio budget");
        // 1_000 / 2_667 = 0.374953... -> 374_953 ppm (pure integer floor).
        assert_eq!(budget.utilization_ppm(), 374_953);

        let mut state = RtBudgetState::new(budget, 10_000).expect("valid state");
        assert_eq!(state.abs_deadline_us(), 12_667);
        assert_eq!(
            state.charge_runtime(10_500, 600),
            BudgetStatus::WithinBudget { remaining_us: 400 }
        );
        assert_eq!(
            state.complete_job(11_000),
            DeadlineVerdict::Met { slack_us: 1_667 }
        );

        // Jump 3 full audio quanta ahead.
        let periods = state.replenish_if_due(10_000 + 3 * AUDIO_QUANTUM_PERIOD_US + 100);
        assert_eq!(periods, 3);
        assert_eq!(state.period_start_us(), 10_000 + 3 * AUDIO_QUANTUM_PERIOD_US);
        assert_eq!(state.remaining_budget_us(), 1_000);
        assert_eq!(state.deadline_misses(), 0);
    }

    #[test]
    fn test_budget_overrun_throttling_and_recovery() {
        let budget = RtBudget::new(5_000, 1_500, 4_000).expect("valid custom budget");
        let mut state = RtBudgetState::new(budget, 0).expect("valid state");

        assert_eq!(
            state.charge_runtime(500, 1_000),
            BudgetStatus::WithinBudget { remaining_us: 500 }
        );
        // Exceed remaining 500 us by 300 us -> throttled & overrun counted.
        assert_eq!(
            state.charge_runtime(1_300, 800),
            BudgetStatus::Overrun { overrun_us: 300 }
        );
        assert!(state.is_throttled());
        assert_eq!(state.budget_overruns(), 1);
        assert_eq!(state.remaining_budget_us(), 0);

        // Further execution attempt while throttled also counts as overrun.
        assert_eq!(
            state.charge_runtime(2_000, 200),
            BudgetStatus::Overrun { overrun_us: 200 }
        );
        assert_eq!(state.budget_overruns(), 2);

        // Complete job before deadline (4_000), then replenish at 5_000.
        assert_eq!(
            state.complete_job(3_500),
            DeadlineVerdict::Met { slack_us: 500 }
        );
        assert_eq!(
            state.charge_runtime(5_100, 400),
            BudgetStatus::WithinBudget {
                remaining_us: 1_100
            }
        );
        assert!(!state.is_throttled());
        assert_eq!(state.budget_overruns(), 2);
    }

    #[test]
    fn test_deadline_miss_accounting_no_double_count() {
        let budget = RtBudget::new(4_000, 1_000, 3_000).expect("valid budget");
        let mut state = RtBudgetState::new(budget, 0).expect("valid state");

        // Charge after deadline (3_000) within same period -> records 1 miss.
        let _ = state.charge_runtime(3_200, 200);
        assert_eq!(state.deadline_misses(), 1);

        // Completing late in the same period must NOT double-count the miss.
        assert_eq!(
            state.complete_job(3_500),
            DeadlineVerdict::Missed { lateness_us: 500 }
        );
        assert_eq!(state.deadline_misses(), 1);

        // Next period: do NOT complete job at all, roll over at 8_000 -> records 2nd miss.
        state.replenish_if_due(4_000);
        assert_eq!(state.deadline_misses(), 1);
        state.replenish_if_due(8_000);
        assert_eq!(state.deadline_misses(), 2);
    }

    #[test]
    fn test_invalid_budget_rejection() {
        assert_eq!(RtBudget::new(0, 100, 100), Err(BudgetError::InvalidBudget));
        assert_eq!(RtBudget::new(1_000, 0, 500), Err(BudgetError::InvalidBudget));
        assert_eq!(RtBudget::new(1_000, 100, 0), Err(BudgetError::InvalidBudget));
        assert_eq!(
            RtBudget::new(1_000, 600, 500),
            Err(BudgetError::InvalidBudget)
        );
        assert_eq!(
            RtBudget::new(1_000, 500, 1_200),
            Err(BudgetError::InvalidBudget)
        );
        assert_eq!(
            RtBudget::display_240hz(DISPLAY_240HZ_PERIOD_US + 1),
            Err(BudgetError::InvalidBudget)
        );
        assert_eq!(
            RtBudget::audio_quantum(AUDIO_QUANTUM_PERIOD_US + 1),
            Err(BudgetError::InvalidBudget)
        );
    }

    #[test]
    fn test_one_hop_priority_inheritance_and_restore() {
        let mut pi = PriorityInheritanceTable::new();
        let t_low = TaskId(1);
        let t_high = TaskId(2);
        let l1 = LockId(10);

        pi.register_task(t_low, 10).unwrap();
        pi.register_task(t_high, 200).unwrap();
        pi.register_lock(l1).unwrap();

        assert_eq!(pi.try_lock(t_low, l1), Ok(LockOutcome::Acquired));
        assert_eq!(
            pi.try_lock(t_high, l1),
            Ok(LockOutcome::Blocked {
                owner: t_low,
                boosted_holders: 1
            })
        );
        assert_eq!(pi.effective_priority(t_low), Some(200));
        assert_eq!(pi.base_priority(t_low), Some(10));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Unlocking L1 hands ownership to t_high and restores t_low to base priority 10.
        assert_eq!(pi.unlock(t_low, l1), Ok(Some(t_high)));
        assert_eq!(pi.lock_owner(l1), Some(t_high));
        assert_eq!(pi.blocked_on(t_high), None);
        assert_eq!(pi.effective_priority(t_low), Some(10));
        assert_eq!(pi.effective_priority(t_high), Some(200));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_three_hop_transitive_priority_inheritance() {
        // Chain: T_high(240) -> L1 -> T_mid1(100) -> L2 -> T_mid2(50) -> L3 -> T_low(10)
        let mut pi = PriorityInheritanceTable::new();
        let t_low = TaskId(1);
        let t_mid2 = TaskId(2);
        let t_mid1 = TaskId(3);
        let t_high = TaskId(4);
        let l1 = LockId(1);
        let l2 = LockId(2);
        let l3 = LockId(3);

        pi.register_task(t_low, 10).unwrap();
        pi.register_task(t_mid2, 50).unwrap();
        pi.register_task(t_mid1, 100).unwrap();
        pi.register_task(t_high, 240).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();
        pi.register_lock(l3).unwrap();

        assert_eq!(pi.try_lock(t_low, l3), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t_mid2, l2), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t_mid1, l1), Ok(LockOutcome::Acquired));

        // T_mid2 blocks on L3 (boosts T_low to 50)
        assert_eq!(
            pi.try_lock(t_mid2, l3),
            Ok(LockOutcome::Blocked {
                owner: t_low,
                boosted_holders: 1
            })
        );
        assert_eq!(pi.effective_priority(t_low), Some(50));

        // T_mid1 blocks on L2 (boosts T_mid2 and T_low to 100)
        assert_eq!(
            pi.try_lock(t_mid1, l2),
            Ok(LockOutcome::Blocked {
                owner: t_mid2,
                boosted_holders: 2
            })
        );
        assert_eq!(pi.effective_priority(t_mid2), Some(100));
        assert_eq!(pi.effective_priority(t_low), Some(100));

        // T_high blocks on L1 (transitively boosts all 3 holders to 240!)
        assert_eq!(
            pi.try_lock(t_high, l1),
            Ok(LockOutcome::Blocked {
                owner: t_mid1,
                boosted_holders: 3
            })
        );
        assert_eq!(pi.effective_priority(t_mid1), Some(240));
        assert_eq!(pi.effective_priority(t_mid2), Some(240));
        assert_eq!(pi.effective_priority(t_low), Some(240));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Unwind step by step: T_low unlocks L3 -> T_low drops to 10, T_mid2 stays 240.
        assert_eq!(pi.unlock(t_low, l3), Ok(Some(t_mid2)));
        assert_eq!(pi.effective_priority(t_low), Some(10));
        assert_eq!(pi.effective_priority(t_mid2), Some(240));
        assert_eq!(pi.effective_priority(t_mid1), Some(240));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T_mid2 unlocks L2 -> T_mid2 drops to 50, T_mid1 stays 240.
        assert_eq!(pi.unlock(t_mid2, l2), Ok(Some(t_mid1)));
        assert_eq!(pi.effective_priority(t_mid2), Some(50));
        assert_eq!(pi.effective_priority(t_mid1), Some(240));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T_mid1 unlocks L1 -> T_mid1 drops to 100, T_high acquires L1.
        assert_eq!(pi.unlock(t_mid1, l1), Ok(Some(t_high)));
        assert_eq!(pi.effective_priority(t_mid1), Some(100));
        assert_eq!(pi.lock_owner(l1), Some(t_high));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_priority_restoration_with_multiple_held_locks() {
        let mut pi = PriorityInheritanceTable::new();
        let t_low = TaskId(1);
        let t_mid = TaskId(2);
        let t_high = TaskId(3);
        let l1 = LockId(10);
        let l2 = LockId(20);

        pi.register_task(t_low, 15).unwrap();
        pi.register_task(t_mid, 120).unwrap();
        pi.register_task(t_high, 220).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();

        // T_low acquires both L1 and L2.
        assert_eq!(pi.try_lock(t_low, l1), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t_low, l2), Ok(LockOutcome::Acquired));

        // T_high blocks on L1 (T_low -> 220); T_mid blocks on L2 (T_low stays 220).
        assert!(pi.try_lock(t_high, l1).is_ok());
        assert_eq!(pi.effective_priority(t_low), Some(220));
        assert_eq!(
            pi.try_lock(t_mid, l2),
            Ok(LockOutcome::Blocked {
                owner: t_low,
                boosted_holders: 0
            })
        );
        assert_eq!(pi.effective_priority(t_low), Some(220));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T_low unlocks L1 -> MUST drop to 120 (from T_mid on L2), NOT 15!
        assert_eq!(pi.unlock(t_low, l1), Ok(Some(t_high)));
        assert_eq!(pi.effective_priority(t_low), Some(120));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T_low unlocks L2 -> now drops cleanly to base priority 15.
        assert_eq!(pi.unlock(t_low, l2), Ok(Some(t_mid)));
        assert_eq!(pi.effective_priority(t_low), Some(15));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_deadlock_cycle_refusal_self_and_two_hop() {
        let mut pi = PriorityInheritanceTable::new();
        let t1 = TaskId(1);
        let t2 = TaskId(2);
        let l1 = LockId(1);
        let l2 = LockId(2);

        pi.register_task(t1, 50).unwrap();
        pi.register_task(t2, 150).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();

        assert_eq!(pi.try_lock(t1, l1), Ok(LockOutcome::Acquired));
        // Self-deadlock refused immediately.
        assert_eq!(pi.try_lock(t1, l1), Err(LockError::DeadlockCycleDetected));
        assert_eq!(pi.blocked_on(t1), None);

        // 2-hop cycle: T2 holds L2 and blocks on L1; T1 tries to lock L2 -> refused!
        assert_eq!(pi.try_lock(t2, l2), Ok(LockOutcome::Acquired));
        assert!(pi.try_lock(t2, l1).is_ok());
        assert_eq!(pi.effective_priority(t1), Some(150));

        assert_eq!(pi.try_lock(t1, l2), Err(LockError::DeadlockCycleDetected));
        assert_eq!(pi.blocked_on(t1), None);
        assert_eq!(pi.effective_priority(t1), Some(150));
        assert_eq!(pi.effective_priority(t2), Some(150));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_deadlock_cycle_refusal_three_hop_chain() {
        let mut pi = PriorityInheritanceTable::new();
        let t1 = TaskId(1);
        let t2 = TaskId(2);
        let t3 = TaskId(3);
        let l1 = LockId(1);
        let l2 = LockId(2);
        let l3 = LockId(3);

        pi.register_task(t1, 20).unwrap();
        pi.register_task(t2, 80).unwrap();
        pi.register_task(t3, 210).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();
        pi.register_lock(l3).unwrap();

        assert_eq!(pi.try_lock(t1, l1), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t2, l2), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t3, l3), Ok(LockOutcome::Acquired));

        // T3 -> L2 -> T2 -> L1 -> T1
        assert!(pi.try_lock(t2, l1).is_ok());
        assert!(pi.try_lock(t3, l2).is_ok());
        assert_eq!(pi.effective_priority(t1), Some(210));
        assert_eq!(pi.effective_priority(t2), Some(210));

        // T1 trying to acquire L3 would close the 3-hop cycle -> refused cleanly!
        assert_eq!(pi.try_lock(t1, l3), Err(LockError::DeadlockCycleDetected));
        assert_eq!(pi.blocked_on(t1), None);
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_multiple_waiters_highest_priority_handoff_and_fifo_tiebreak() {
        let mut pi = PriorityInheritanceTable::new();
        let owner = TaskId(1);
        let w_low = TaskId(2);
        let w_high_a = TaskId(3);
        let w_high_b = TaskId(4);
        let l1 = LockId(100);

        pi.register_task(owner, 10).unwrap();
        pi.register_task(w_low, 50).unwrap();
        pi.register_task(w_high_a, 180).unwrap();
        pi.register_task(w_high_b, 180).unwrap();
        pi.register_lock(l1).unwrap();

        assert_eq!(pi.try_lock(owner, l1), Ok(LockOutcome::Acquired));
        assert!(pi.try_lock(w_low, l1).is_ok());
        assert!(pi.try_lock(w_high_a, l1).is_ok());
        assert!(pi.try_lock(w_high_b, l1).is_ok());
        assert_eq!(pi.effective_priority(owner), Some(180));

        // First unlock -> w_high_a wins over w_low (higher prio) and w_high_b (FIFO tie-break).
        assert_eq!(pi.unlock(owner, l1), Ok(Some(w_high_a)));
        assert_eq!(pi.effective_priority(owner), Some(10));
        assert_eq!(pi.lock_owner(l1), Some(w_high_a));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Second unlock -> w_high_b wins over w_low.
        assert_eq!(pi.unlock(w_high_a, l1), Ok(Some(w_high_b)));
        assert_eq!(pi.lock_owner(l1), Some(w_high_b));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Third unlock -> w_low acquires.
        assert_eq!(pi.unlock(w_high_b, l1), Ok(Some(w_low)));
        assert_eq!(pi.lock_owner(l1), Some(w_low));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_cancel_wait_recomputes_transitive_priorities() {
        let mut pi = PriorityInheritanceTable::new();
        let t_low = TaskId(1);
        let t_mid = TaskId(2);
        let t_high = TaskId(3);
        let l1 = LockId(1);
        let l2 = LockId(2);

        pi.register_task(t_low, 10).unwrap();
        pi.register_task(t_mid, 60).unwrap();
        pi.register_task(t_high, 250).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();

        assert_eq!(pi.try_lock(t_low, l2), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t_mid, l1), Ok(LockOutcome::Acquired));
        assert!(pi.try_lock(t_mid, l2).is_ok());
        assert!(pi.try_lock(t_high, l1).is_ok());
        assert_eq!(pi.effective_priority(t_low), Some(250));
        assert_eq!(pi.effective_priority(t_mid), Some(250));

        // T_high cancels its wait -> T_mid drops to 60 and T_low drops to 60.
        assert_eq!(pi.cancel_wait(t_high), Ok(()));
        assert_eq!(pi.blocked_on(t_high), None);
        assert_eq!(pi.effective_priority(t_mid), Some(60));
        assert_eq!(pi.effective_priority(t_low), Some(60));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_base_priority_update_propagates_transitively() {
        let mut pi = PriorityInheritanceTable::new();
        let t_low = TaskId(1);
        let t_mid = TaskId(2);
        let t_wait = TaskId(3);
        let l1 = LockId(1);
        let l2 = LockId(2);

        pi.register_task(t_low, 10).unwrap();
        pi.register_task(t_mid, 40).unwrap();
        pi.register_task(t_wait, 70).unwrap();
        pi.register_lock(l1).unwrap();
        pi.register_lock(l2).unwrap();

        assert_eq!(pi.try_lock(t_low, l2), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(t_mid, l1), Ok(LockOutcome::Acquired));
        assert!(pi.try_lock(t_mid, l2).is_ok());
        assert!(pi.try_lock(t_wait, l1).is_ok());
        assert_eq!(pi.effective_priority(t_low), Some(70));

        // Raise t_wait's base priority to 230 -> propagates to t_mid and t_low.
        assert_eq!(pi.set_base_priority(t_wait, 230), Ok(()));
        assert_eq!(pi.effective_priority(t_mid), Some(230));
        assert_eq!(pi.effective_priority(t_low), Some(230));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Lower t_wait's base priority to 30 -> t_mid and t_low drop to 40.
        assert_eq!(pi.set_base_priority(t_wait, 30), Ok(()));
        assert_eq!(pi.effective_priority(t_wait), Some(30));
        assert_eq!(pi.effective_priority(t_mid), Some(40));
        assert_eq!(pi.effective_priority(t_low), Some(40));
        assert_eq!(pi.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_guard_integrated_rt_scheduler_and_pi() {
        let mut guard = RtDeadlineGuard::new();
        let t_bg = TaskId(1);
        let t_display = TaskId(2);
        let t_audio = TaskId(3);
        let fb_lock = LockId(7);

        guard.register_normal_task(t_bg, 20).unwrap();
        guard
            .register_rt_task(
                t_display,
                220,
                RtBudget::display_240hz(1_500).unwrap(),
                0,
            )
            .unwrap();
        guard
            .register_rt_task(
                t_audio,
                240,
                RtBudget::audio_quantum(800).unwrap(),
                0,
            )
            .unwrap();
        guard.register_lock(fb_lock).unwrap();

        // Total RT utilization: (1500/4166)*1e6 + (800/2667)*1e6 = 360057 + 299962 = 660019 ppm.
        assert_eq!(guard.total_utilization_ppm(), 660_019);

        // Background task holds fb_lock; audio is highest priority runnable.
        assert_eq!(guard.try_lock(t_bg, fb_lock), Ok(LockOutcome::Acquired));
        assert_eq!(guard.next_runnable_task(100), Some(t_audio));

        // Audio exhausts its 800 us budget -> becomes throttled.
        assert_eq!(
            guard.charge_runtime(t_audio, 900, 800),
            Ok(BudgetStatus::Exhausted)
        );
        assert_eq!(guard.next_runnable_task(900), Some(t_display));

        // Display blocks on fb_lock -> t_bg inherits priority 220 and becomes next runnable!
        assert_eq!(
            guard.try_lock(t_display, fb_lock),
            Ok(LockOutcome::Blocked {
                owner: t_bg,
                boosted_holders: 1
            })
        );
        assert_eq!(guard.next_runnable_task(950), Some(t_bg));
        assert_eq!(guard.verify_invariants(), Ok(()));

        // t_bg unlocks fb_lock -> display acquires it, t_bg drops to 20, display runs next.
        assert_eq!(guard.unlock(t_bg, fb_lock), Ok(Some(t_display)));
        assert_eq!(guard.pi_table().effective_priority(t_bg), Some(20));
        assert_eq!(guard.next_runnable_task(1_000), Some(t_display));
        assert_eq!(guard.verify_invariants(), Ok(()));
    }

    #[test]
    fn test_invariant_verifier_across_complex_dag_transitions() {
        let mut pi = PriorityInheritanceTable::new();
        let tasks = [
            (TaskId(1), 10u8),
            (TaskId(2), 30),
            (TaskId(3), 60),
            (TaskId(4), 90),
            (TaskId(5), 140),
            (TaskId(6), 210),
        ];
        for &(id, prio) in &tasks {
            pi.register_task(id, prio).unwrap();
        }
        for lid in 1..=5 {
            pi.register_lock(LockId(lid)).unwrap();
        }

        // Build a branching DAG:
        // T1 owns L1 & L5; T2 owns L2 and waits on L1; T3 owns L3 and waits on L2;
        // T4 owns L4 and waits on L5; T5 waits on L3; T6 waits on L4.
        assert_eq!(pi.try_lock(TaskId(1), LockId(1)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(1), LockId(5)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(2), LockId(2)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(3), LockId(3)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(4), LockId(4)), Ok(LockOutcome::Acquired));

        assert!(pi.try_lock(TaskId(2), LockId(1)).is_ok());
        assert!(pi.try_lock(TaskId(3), LockId(2)).is_ok());
        assert!(pi.try_lock(TaskId(4), LockId(5)).is_ok());
        assert!(pi.try_lock(TaskId(5), LockId(3)).is_ok());
        assert!(pi.try_lock(TaskId(6), LockId(4)).is_ok());

        // T1 should inherit 210 (from T6 -> L4 -> T4 -> L5 -> T1).
        assert_eq!(pi.effective_priority(TaskId(1)), Some(210));
        assert_eq!(pi.effective_priority(TaskId(4)), Some(210));
        assert_eq!(pi.effective_priority(TaskId(2)), Some(140));
        assert_eq!(pi.effective_priority(TaskId(3)), Some(140));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Attempt cycle from T1 -> L3 (via T3 -> L2 -> T2 -> L1 -> T1): refused!
        assert_eq!(
            pi.try_lock(TaskId(1), LockId(3)),
            Err(LockError::DeadlockCycleDetected)
        );
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T1 unlocks L5 -> T1 must drop from 210 to 140 (still holding L1 for T2->T3->T5).
        assert_eq!(pi.unlock(TaskId(1), LockId(5)), Ok(Some(TaskId(4))));
        assert_eq!(pi.effective_priority(TaskId(1)), Some(140));
        assert_eq!(pi.effective_priority(TaskId(4)), Some(210));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // T1 unlocks L1 -> T1 drops to base 10.
        assert_eq!(pi.unlock(TaskId(1), LockId(1)), Ok(Some(TaskId(2))));
        assert_eq!(pi.effective_priority(TaskId(1)), Some(10));
        assert_eq!(pi.verify_invariants(), Ok(()));

        // Verify explicit invariant inequalities for every task.
        for &(id, base) in &tasks {
            let eff = pi.effective_priority(id).unwrap();
            assert!(eff >= base);
        }
    }
}
