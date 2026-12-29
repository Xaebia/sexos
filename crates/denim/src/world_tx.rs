// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Atomic 3-domain `WorldEpoch` Two-Phase Coordinator.
//!
//! Coordinates atomic `fork`, two-phase `prepare` + `commit`, and `rollback` across the
//! three SexOS state domains:
//! - **RAM** (`world_snapshot`)
//! - **Disk** (`SexFS WorldEpoch`)
//! - **GPU** (`sexgpu-nv` compositor epoch)
//!
//! Strict `#![forbid(unsafe_code)]`, `#![no_std]`, zero-allocation, panic-free.

#![forbid(unsafe_code)]

use core::fmt;

/// Maximum nested transaction depth supported without heap allocation.
pub const MAX_DEPTH: usize = 16;

/// Monotonic epoch identifier.
pub type EpochId = u64;

/// The three SexOS state domains coordinated by [`WorldTxCoordinator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    /// RAM state (`world_snapshot`).
    Ram,
    /// Persistent filesystem state (`SexFS WorldEpoch`).
    Disk,
    /// GPU compositor state (`sexgpu-nv` epoch).
    Gpu,
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ram => f.write_str("RAM(world_snapshot)"),
            Self::Disk => f.write_str("Disk(SexFS)"),
            Self::Gpu => f.write_str("GPU(sexgpu-nv)"),
        }
    }
}

/// Zero-allocation error returned by an [`EpochParticipant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainError {
    pub code: u32,
    pub reason: &'static str,
}

impl DomainError {
    /// Creates a new domain error with a numeric code and static reason.
    pub const fn new(code: u32, reason: &'static str) -> Self {
        Self { code, reason }
    }
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "domain error {}: {}", self.code, self.reason)
    }
}

/// Participant interface for each SexOS state domain.
pub trait EpochParticipant {
    /// Branches a new epoch snapshot for `epoch_id`.
    fn branch_epoch(&mut self, epoch_id: EpochId) -> Result<(), DomainError>;
    /// Phase 1 of 2PC: validates and durably stages `epoch_id` for commit.
    fn prepare(&mut self, epoch_id: EpochId) -> Result<(), DomainError>;
    /// Phase 2 of 2PC: atomically publishes/commits `epoch_id`.
    fn commit(&mut self, epoch_id: EpochId) -> Result<(), DomainError>;
    /// Aborts and discards `epoch_id`, restoring pre-fork state.
    fn rollback(&mut self, epoch_id: EpochId) -> Result<(), DomainError>;
}

/// Coordinator state machine states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxState {
    Idle,
    Forked,
    Prepared,
    Committed,
    RolledBack,
    Faulted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameState {
    Forked,
    Prepared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TxFrame {
    epoch_id: EpochId,
    state: FrameState,
}

impl TxFrame {
    const EMPTY: Self = Self {
        epoch_id: 0,
        state: FrameState::Forked,
    };
}

/// Per-domain outcome of a rollback sweep (in reverse order: `GPU -> RAM -> Disk`).
///
/// `None` means that domain was not forked and therefore did not need rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RollbackReport {
    pub gpu: Option<Result<(), DomainError>>,
    pub ram: Option<Result<(), DomainError>>,
    pub disk: Option<Result<(), DomainError>>,
}

impl RollbackReport {
    /// Returns `true` if every attempted domain rollback succeeded.
    pub const fn all_ok(&self) -> bool {
        let gpu_ok = !matches!(self.gpu, Some(Err(_)));
        let ram_ok = !matches!(self.ram, Some(Err(_)));
        let disk_ok = !matches!(self.disk, Some(Err(_)));
        gpu_ok && ram_ok && disk_ok
    }

    /// Returns the first domain that failed to roll back, if any (in `GPU -> RAM -> Disk` order).
    pub const fn first_failure(&self) -> Option<(Domain, DomainError)> {
        if let Some(Err(e)) = self.gpu {
            return Some((Domain::Gpu, e));
        }
        if let Some(Err(e)) = self.ram {
            return Some((Domain::Ram, e));
        }
        if let Some(Err(e)) = self.disk {
            return Some((Domain::Disk, e));
        }
        None
    }
}

/// Exact per-domain telemetry captured when a post-prepare commit fails.
///
/// Commit order is deterministic: `Disk -> RAM -> GPU`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitFaultTelemetry {
    pub epoch_id: EpochId,
    pub failed_domain: Domain,
    pub error: DomainError,
    pub disk: Option<Result<(), DomainError>>,
    pub ram: Option<Result<(), DomainError>>,
    pub gpu: Option<Result<(), DomainError>>,
}

/// Recorded fault telemetry when the coordinator enters [`TxState::Faulted`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultTelemetry {
    Commit(CommitFaultTelemetry),
    Rollback {
        epoch_id: EpochId,
        report: RollbackReport,
    },
}

/// Errors returned by [`WorldTxCoordinator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxError {
    /// Coordinator is in [`TxState::Faulted`] and must be inspected/cleared before new forks.
    CoordinatorFaulted,
    /// Nested transaction depth limit (`MAX_DEPTH = 16`) reached.
    MaxDepthExceeded { max: usize },
    /// Monotonic `epoch_id` counter reached `u64::MAX`.
    EpochOverflow,
    /// No active transaction on the stack.
    NoActiveTransaction,
    /// LIFO violation: attempted to operate on an outer epoch while an inner epoch is open.
    NotTopOfStack {
        expected: EpochId,
        got: EpochId,
    },
    /// Operation is invalid in the current transaction state.
    InvalidState {
        expected: TxState,
        actual: TxState,
    },
    /// Fork failed on `failed_domain`; any already-forked domains were automatically rolled back.
    ForkFailed {
        epoch_id: EpochId,
        failed_domain: Domain,
        error: DomainError,
        rollback_report: RollbackReport,
    },
    /// Prepare failed on `failed_domain`; all 3 domains were automatically rolled back.
    PrepareFailed {
        epoch_id: EpochId,
        failed_domain: Domain,
        error: DomainError,
        rollback_report: RollbackReport,
    },
    /// Post-prepare commit failed; coordinator transitioned to [`TxState::Faulted`].
    CommitFailed(CommitFaultTelemetry),
    /// One or more domains failed during rollback (all remaining domains were still attempted).
    RollbackPartialFailure {
        epoch_id: EpochId,
        report: RollbackReport,
    },
}

impl fmt::Display for TxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinatorFaulted => f.write_str("coordinator is faulted"),
            Self::MaxDepthExceeded { max } => write!(f, "max nested depth ({max}) exceeded"),
            Self::EpochOverflow => f.write_str("epoch_id overflow"),
            Self::NoActiveTransaction => f.write_str("no active transaction"),
            Self::NotTopOfStack { expected, got } => {
                write!(f, "LIFO violation: expected epoch {expected}, got {got}")
            }
            Self::InvalidState { expected, actual } => {
                write!(f, "invalid state: expected {expected:?}, got {actual:?}")
            }
            Self::ForkFailed { epoch_id, failed_domain, error, .. } => {
                write!(f, "fork failed for epoch {epoch_id} on {failed_domain}: {error}")
            }
            Self::PrepareFailed { epoch_id, failed_domain, error, .. } => {
                write!(f, "prepare failed for epoch {epoch_id} on {failed_domain}: {error}")
            }
            Self::CommitFailed(t) => {
                write!(f, "commit faulted for epoch {} on {}: {}", t.epoch_id, t.failed_domain, t.error)
            }
            Self::RollbackPartialFailure { epoch_id, .. } => {
                write!(f, "partial rollback failure for epoch {epoch_id}")
            }
        }
    }
}

/// Atomic 3-domain (`RAM`, `Disk`, `GPU`) Two-Phase `WorldEpoch` Coordinator.
#[derive(Debug)]
pub struct WorldTxCoordinator<R, D, G> {
    ram: R,
    disk: D,
    gpu: G,
    next_epoch_id: EpochId,
    stack: [TxFrame; MAX_DEPTH],
    depth: usize,
    last_outcome: TxState,
    last_fault: Option<FaultTelemetry>,
}

impl<R: EpochParticipant, D: EpochParticipant, G: EpochParticipant> WorldTxCoordinator<R, D, G> {
    /// Creates a new coordinator in [`TxState::Idle`] with `epoch_id` starting at `1`.
    pub const fn new(ram: R, disk: D, gpu: G) -> Self {
        Self {
            ram,
            disk,
            gpu,
            next_epoch_id: 1,
            stack: [TxFrame::EMPTY; MAX_DEPTH],
            depth: 0,
            last_outcome: TxState::Idle,
            last_fault: None,
        }
    }

    /// Returns the current coordinator state.
    ///
    /// If faulted, returns [`TxState::Faulted`]. Otherwise returns the active top-of-stack
    /// state (`Forked` / `Prepared`), or the last completed outcome (`Idle` / `Committed` / `RolledBack`).
    pub fn state(&self) -> TxState {
        if self.last_outcome == TxState::Faulted {
            return TxState::Faulted;
        }
        if let Some(top) = self.top_frame() {
            match top.state {
                FrameState::Forked => TxState::Forked,
                FrameState::Prepared => TxState::Prepared,
            }
        } else {
            self.last_outcome
        }
    }

    /// Returns the outcome of the most recent operation.
    pub const fn last_outcome(&self) -> TxState {
        self.last_outcome
    }

    /// Returns the current nesting depth (`0..=MAX_DEPTH`).
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Returns the active top-of-stack `epoch_id`, if any.
    pub fn active_epoch(&self) -> Option<EpochId> {
        self.top_frame().map(|f| f.epoch_id)
    }

    /// Returns the next `epoch_id` that will be assigned on `fork()`.
    pub const fn next_epoch_id(&self) -> EpochId {
        self.next_epoch_id
    }

    /// Returns recorded fault telemetry if the coordinator is in [`TxState::Faulted`].
    pub const fn last_fault(&self) -> Option<&FaultTelemetry> {
        self.last_fault.as_ref()
    }

    /// Clears a [`TxState::Faulted`] state after external recovery, returning to `Idle`
    /// (or the outer frame's state if nested transactions remain).
    pub fn clear_fault(&mut self) {
        if self.last_outcome == TxState::Faulted {
            self.last_outcome = TxState::Idle;
            self.last_fault = None;
        }
    }

    /// Read-only access to the RAM domain participant.
    pub const fn ram(&self) -> &R {
        &self.ram
    }

    /// Read-only access to the Disk domain participant.
    pub const fn disk(&self) -> &D {
        &self.disk
    }

    /// Read-only access to the GPU domain participant.
    pub const fn gpu(&self) -> &G {
        &self.gpu
    }

    /// Mutable access to the RAM domain participant.
    pub fn ram_mut(&mut self) -> &mut R {
        &mut self.ram
    }

    /// Mutable access to the Disk domain participant.
    pub fn disk_mut(&mut self) -> &mut D {
        &mut self.disk
    }

    /// Mutable access to the GPU domain participant.
    pub fn gpu_mut(&mut self) -> &mut G {
        &mut self.gpu
    }

    fn top_frame(&self) -> Option<&TxFrame> {
        let idx = self.depth.checked_sub(1)?;
        self.stack.get(idx)
    }

    fn top_frame_mut(&mut self) -> Option<&mut TxFrame> {
        let idx = self.depth.checked_sub(1)?;
        self.stack.get_mut(idx)
    }

    fn verify_top(&self, epoch_id: EpochId) -> Result<FrameState, TxError> {
        let top = self.top_frame().ok_or(TxError::NoActiveTransaction)?;
        if top.epoch_id != epoch_id {
            return Err(TxError::NotTopOfStack {
                expected: top.epoch_id,
                got: epoch_id,
            });
        }
        Ok(top.state)
    }

    fn record_fault(&mut self, fault: FaultTelemetry) {
        self.last_outcome = TxState::Faulted;
        self.last_fault = Some(fault);
    }

    /// Rolls back all 3 domains in reverse order (`GPU -> RAM -> Disk`), always attempting
    /// every domain even if an earlier domain fails.
    fn rollback_all_three(&mut self, epoch_id: EpochId) -> RollbackReport {
        let gpu = Some(self.gpu.rollback(epoch_id));
        let ram = Some(self.ram.rollback(epoch_id));
        let disk = Some(self.disk.rollback(epoch_id));
        RollbackReport { gpu, ram, disk }
    }

    /// Atomically branches a new `WorldEpoch` across `RAM`, `Disk`, and `GPU`.
    ///
    /// If `Disk` or `GPU` fails to branch, every already-branched domain is automatically
    /// rolled back in reverse order so zero leaked epochs remain.
    pub fn branch_epoch(&mut self) -> Result<EpochId, TxError> {
        if self.last_outcome == TxState::Faulted {
            return Err(TxError::CoordinatorFaulted);
        }
        if self.depth >= MAX_DEPTH {
            return Err(TxError::MaxDepthExceeded { max: MAX_DEPTH });
        }
        let epoch_id = self.next_epoch_id;
        let next = epoch_id.checked_add(1).ok_or(TxError::EpochOverflow)?;

        if let Err(error) = self.ram.branch_epoch(epoch_id) {
            return Err(TxError::ForkFailed {
                epoch_id,
                failed_domain: Domain::Ram,
                error,
                rollback_report: RollbackReport {
                    gpu: None,
                    ram: None,
                    disk: None,
                },
            });
        }

        if let Err(error) = self.disk.branch_epoch(epoch_id) {
            let ram_rb = self.ram.rollback(epoch_id);
            let rollback_report = RollbackReport {
                gpu: None,
                ram: Some(ram_rb),
                disk: None,
            };
            if !rollback_report.all_ok() {
                self.last_outcome = TxState::Faulted;
                self.last_fault = Some(FaultTelemetry::Rollback {
                    epoch_id,
                    report: rollback_report,
                });
            }
            return Err(TxError::ForkFailed {
                epoch_id,
                failed_domain: Domain::Disk,
                error,
                rollback_report,
            });
        }

        if let Err(error) = self.gpu.branch_epoch(epoch_id) {
            let disk_rb = self.disk.rollback(epoch_id);
            let ram_rb = self.ram.rollback(epoch_id);
            let rollback_report = RollbackReport {
                gpu: None,
                ram: Some(ram_rb),
                disk: Some(disk_rb),
            };
            if !rollback_report.all_ok() {
                self.record_fault(FaultTelemetry::Rollback {
                    epoch_id,
                    report: rollback_report,
                });
            }
            return Err(TxError::ForkFailed {
                epoch_id,
                failed_domain: Domain::Gpu,
                error,
                rollback_report,
            });
        }

        let Some(slot) = self.stack.get_mut(self.depth) else {
            return Err(TxError::MaxDepthExceeded { max: MAX_DEPTH });
        };
        *slot = TxFrame {
            epoch_id,
            state: FrameState::Forked,
        };
        self.depth += 1;
        self.next_epoch_id = next;
        self.last_outcome = TxState::Forked;
        Ok(epoch_id)
    }

    /// Phase 1 of Two-Phase Commit: prepares all 3 domains for `epoch_id`.
    ///
    /// If ANY domain fails `prepare`, all 3 domains are automatically rolled back in
    /// reverse order (`GPU -> RAM -> Disk`) and the epoch is popped.
    pub fn prepare(&mut self, epoch_id: EpochId) -> Result<(), TxError> {
        if self.last_outcome == TxState::Faulted {
            return Err(TxError::CoordinatorFaulted);
        }
        let frame_state = self.verify_top(epoch_id)?;
        if frame_state != FrameState::Forked {
            return Err(TxError::InvalidState {
                expected: TxState::Forked,
                actual: self.state(),
            });
        }

        if let Err(error) = self.ram.prepare(epoch_id) {
            return self.abort_on_prepare_fail(epoch_id, Domain::Ram, error);
        }
        if let Err(error) = self.disk.prepare(epoch_id) {
            return self.abort_on_prepare_fail(epoch_id, Domain::Disk, error);
        }
        if let Err(error) = self.gpu.prepare(epoch_id) {
            return self.abort_on_prepare_fail(epoch_id, Domain::Gpu, error);
        }

        if let Some(top) = self.top_frame_mut() {
            top.state = FrameState::Prepared;
        }
        self.last_outcome = TxState::Prepared;
        Ok(())
    }

    fn abort_on_prepare_fail(
        &mut self,
        epoch_id: EpochId,
        failed_domain: Domain,
        error: DomainError,
    ) -> Result<(), TxError> {
        let rollback_report = self.rollback_all_three(epoch_id);
        self.depth = self.depth.saturating_sub(1);
        if rollback_report.all_ok() {
            self.last_outcome = TxState::RolledBack;
        } else {
            self.last_outcome = TxState::Faulted;
            self.last_fault = Some(FaultTelemetry::Rollback {
                epoch_id,
                report: rollback_report,
            });
        }
        Err(TxError::PrepareFailed {
            epoch_id,
            failed_domain,
            error,
            rollback_report,
        })
    }

    /// Phase 2 of Two-Phase Commit: commits `epoch_id` in deterministic order (`Disk -> RAM -> GPU`).
    ///
    /// If any post-prepare commit fails, records exact [`CommitFaultTelemetry`] and transitions
    /// the coordinator to [`TxState::Faulted`].
    pub fn commit(&mut self, epoch_id: EpochId) -> Result<(), TxError> {
        if self.last_outcome == TxState::Faulted {
            return Err(TxError::CoordinatorFaulted);
        }
        let frame_state = self.verify_top(epoch_id)?;
        if frame_state != FrameState::Prepared {
            return Err(TxError::InvalidState {
                expected: TxState::Prepared,
                actual: self.state(),
            });
        }

        let disk_res = self.disk.commit(epoch_id);
        if let Err(error) = disk_res {
            let telemetry = CommitFaultTelemetry {
                epoch_id,
                failed_domain: Domain::Disk,
                error,
                disk: Some(disk_res),
                ram: None,
                gpu: None,
            };
            self.depth = self.depth.saturating_sub(1);
            self.last_outcome = TxState::Faulted;
            self.last_fault = Some(FaultTelemetry::Commit(telemetry));
            return Err(TxError::CommitFailed(telemetry));
        }

        let ram_res = self.ram.commit(epoch_id);
        if let Err(error) = ram_res {
            let telemetry = CommitFaultTelemetry {
                epoch_id,
                failed_domain: Domain::Ram,
                error,
                disk: Some(disk_res),
                ram: Some(ram_res),
                gpu: None,
            };
            self.depth = self.depth.saturating_sub(1);
            self.last_outcome = TxState::Faulted;
            self.last_fault = Some(FaultTelemetry::Commit(telemetry));
            return Err(TxError::CommitFailed(telemetry));
        }

        let gpu_res = self.gpu.commit(epoch_id);
        if let Err(error) = gpu_res {
            let telemetry = CommitFaultTelemetry {
                epoch_id,
                failed_domain: Domain::Gpu,
                error,
                disk: Some(disk_res),
                ram: Some(ram_res),
                gpu: Some(gpu_res),
            };
            self.depth = self.depth.saturating_sub(1);
            self.last_outcome = TxState::Faulted;
            self.last_fault = Some(FaultTelemetry::Commit(telemetry));
            return Err(TxError::CommitFailed(telemetry));
        }

        self.depth = self.depth.saturating_sub(1);
        self.last_outcome = TxState::Committed;
        Ok(())
    }

    /// Convenience Two-Phase Commit: runs [`prepare`](Self::prepare) then [`commit`](Self::commit).
    pub fn two_phase_commit(&mut self, epoch_id: EpochId) -> Result<(), TxError> {
        self.prepare(epoch_id)?;
        self.commit(epoch_id)
    }

    /// Atomically rolls back `epoch_id` across all 3 domains in reverse order (`GPU -> RAM -> Disk`).
    ///
    /// Always attempts rollback on all 3 domains even if an earlier domain fails.
    pub fn rollback(&mut self, epoch_id: EpochId) -> Result<RollbackReport, TxError> {
        if self.last_outcome == TxState::Faulted {
            return Err(TxError::CoordinatorFaulted);
        }
        let _ = self.verify_top(epoch_id)?;
        let report = self.rollback_all_three(epoch_id);
        self.depth = self.depth.saturating_sub(1);
        if report.all_ok() {
            self.last_outcome = TxState::RolledBack;
            Ok(report)
        } else {
            self.last_outcome = TxState::Faulted;
            self.last_fault = Some(FaultTelemetry::Rollback { epoch_id, report });
            Err(TxError::RollbackPartialFailure { epoch_id, report })
        }
    }
}
