// SPDX-License-Identifier: GPL-3.0-only
//! Ring-3 Program Manager Core (`sex-program-mgr`).
//!
//! Extracted from ring-0 kernel modules (`app_resources.rs`, `program_records.rs`,
//! `program_workers.rs`, `program_tenancy.rs`) as part of Phase K-Ext 2.
//! Ring 0 retains only a minimal protection-domain/thread exit watchdog, while
//! lifecycle policy, resource quotas, tenancy/worker placement, and owner-exit
//! watch fanout run safely in ring 3 under `#![forbid(unsafe_code)]`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod exit_fanout;
pub mod records;
pub mod resources;
pub mod tenancy;

use alloc::vec::Vec;

use crate::exit_fanout::{ExitDispatch, ExitNoticeFanout, FanoutError, ServiceRole};
use crate::records::{
    ExitDisposition, ExitStatus, LifecycleState, ProgramInstanceId, ProgramRecord,
    ProgramRecordTable, RecordError,
};
use crate::resources::{
    GlobalResourceBudget, GpuPreference, NetworkPolicy, ProgramQuotaPolicy, ReclaimReceipt,
    ResourceError, ResourceQuotaLedger,
};
use crate::tenancy::{
    CoreTopology, TenancyAndWorkerPlanner, TenancyError, TenancyGrant, WorkerPlacement,
    WorkloadClass,
};

/// Parameters required to launch a new ring-3 program incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchRequest {
    pub target_pd: u32,
    pub surface_id: u64,
    pub parent: Option<ProgramInstanceId>,
    pub reusable: bool,
    pub protection_key: u8,
    pub quota: ProgramQuotaPolicy,
    pub now_tick: u64,
}

/// Receipt returned on successful program launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchReceipt {
    pub record: ProgramRecord,
    pub tenancy: TenancyGrant,
}

/// Report returned when a program exits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExitReport {
    pub already_exiting: bool,
    pub status: ExitStatus,
    pub workers_signalled: Vec<u32>,
    pub exit_dispatches: Vec<ExitDispatch>,
    pub reclaimed: ReclaimReceipt,
}

/// Unified error type for `ProgramManager`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagerError {
    Record(RecordError),
    Resource(ResourceError),
    Tenancy(TenancyError),
    Fanout(FanoutError),
    ProgramNotLive,
    FixedHoldersPending,
}

impl From<RecordError> for ManagerError {
    fn from(e: RecordError) -> Self {
        Self::Record(e)
    }
}

impl From<ResourceError> for ManagerError {
    fn from(e: ResourceError) -> Self {
        Self::Resource(e)
    }
}

impl From<TenancyError> for ManagerError {
    fn from(e: TenancyError) -> Self {
        Self::Tenancy(e)
    }
}

impl From<FanoutError> for ManagerError {
    fn from(e: FanoutError) -> Self {
        Self::Fanout(e)
    }
}

/// Integrated Ring-3 Program Manager combining record registry, resource quotas,
/// tenancy/worker placement, and owner-exit notice fanout.
pub struct ProgramManager {
    pub records: ProgramRecordTable,
    pub ledger: ResourceQuotaLedger,
    pub planner: TenancyAndWorkerPlanner,
    pub fanout: ExitNoticeFanout,
    fixed_holders: Vec<(u32, ServiceRole, u8)>,
}

impl ProgramManager {
    pub fn new(
        max_programs: usize,
        global_budget: GlobalResourceBudget,
        tenancy_slots: u16,
        arena_stride_bytes: u64,
        arena_base_start: u64,
        topology: CoreTopology,
        fixed_holders: Vec<(u32, ServiceRole, u8)>,
    ) -> Self {
        Self {
            records: ProgramRecordTable::new(max_programs),
            ledger: ResourceQuotaLedger::new(global_budget),
            planner: TenancyAndWorkerPlanner::new(
                tenancy_slots,
                arena_stride_bytes,
                arena_base_start,
                topology,
            ),
            fanout: ExitNoticeFanout::new(),
            fixed_holders,
        }
    }

    /// Launches a program atomically across records, quota ledger, tenancy planner,
    /// and fixed-holder fanout. Rolls back cleanly on any failure.
    pub fn launch_program(&mut self, req: LaunchRequest) -> Result<LaunchReceipt, ManagerError> {
        let record = self.records.launch(
            req.target_pd,
            req.surface_id,
            req.parent,
            req.reusable,
            req.now_tick,
        )?;

        if let Err(err) = self.ledger.register(record.id, req.quota) {
            self.rollback_launch(record.id, req.now_tick);
            return Err(ManagerError::Resource(err));
        }

        let tenancy = match self
            .planner
            .allocate_tenancy(record.id, req.protection_key)
        {
            Ok(grant) => grant,
            Err(err) => {
                let _ = self.ledger.reclaim_on_exit(record.id);
                self.rollback_launch(record.id, req.now_tick);
                return Err(ManagerError::Tenancy(err));
            }
        };

        if let Err(err) = self.fanout.register_fixed_holders(
            record.id,
            record.target_pd,
            record.task_id,
            &self.fixed_holders,
        ) {
            let _ = self.planner.release_tenancy(record.id);
            let _ = self.ledger.reclaim_on_exit(record.id);
            self.rollback_launch(record.id, req.now_tick);
            return Err(ManagerError::Fanout(err));
        }

        self.records.mark_running(record.id)?;
        let running = self
            .records
            .get(record.id)
            .copied()
            .unwrap_or(record);
        Ok(LaunchReceipt {
            record: running,
            tenancy,
        })
    }

    /// Admits physical frames for a live program.
    pub fn admit_frames(
        &mut self,
        id: ProgramInstanceId,
        count: u64,
    ) -> Result<u64, ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.admit_frames(id, count)?)
    }

    /// Admits a window/surface for a live program.
    pub fn admit_surface(&mut self, id: ProgramInstanceId) -> Result<u32, ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.admit_surface(id)?)
    }

    /// Admits an IPC endpoint for a live program.
    pub fn admit_ipc_endpoint(&mut self, id: ProgramInstanceId) -> Result<u32, ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.admit_ipc_endpoint(id)?)
    }

    /// Admits a service-lent page for a live program.
    pub fn admit_service_loan(&mut self, id: ProgramInstanceId) -> Result<u32, ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.admit_service_loan(id)?)
    }

    /// Checks `#1187` network access policy for a live program.
    pub fn check_network(
        &self,
        id: ProgramInstanceId,
        is_local: bool,
    ) -> Result<(), ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.check_network(id, is_local)?)
    }

    /// Queries `#1172` H2 GPU preference for a live program.
    pub fn gpu_preference(&self, id: ProgramInstanceId) -> Result<GpuPreference, ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.gpu_preference(id)?)
    }

    /// Updates `#1187` network access policy for a live program.
    pub fn set_network_policy(
        &mut self,
        id: ProgramInstanceId,
        policy: NetworkPolicy,
    ) -> Result<(), ManagerError> {
        self.ensure_live(id)?;
        Ok(self.ledger.set_network_policy(id, policy)?)
    }

    /// Spawns a worker thread for a live program.
    pub fn spawn_worker(
        &mut self,
        id: ProgramInstanceId,
        workload: WorkloadClass,
        pinned_core: Option<u32>,
        now_tick: u64,
    ) -> Result<WorkerPlacement, ManagerError> {
        self.ensure_live(id)?;
        Ok(self
            .planner
            .spawn_worker(id, workload, pinned_core, now_tick)?)
    }

    /// Subscribes a dynamic owner-exit watcher (`#1088`) for a live program.
    pub fn subscribe_exit_watch(
        &mut self,
        id: ProgramInstanceId,
        watcher_pd: u32,
        role: ServiceRole,
    ) -> Result<(), ManagerError> {
        let rec = self.ensure_live(id)?;
        Ok(self
            .fanout
            .subscribe_watch(rec.id, rec.target_pd, rec.task_id, watcher_pd, role)?)
    }

    /// Initiates program exit: transitions state, signals workers, fans out
    /// owner-exit notices, and reclaims all resource quotas immediately.
    ///
    /// Idempotent on double-exit: a second call preserves the original exit status
    /// and emits zero duplicate notices or double-reclaims.
    pub fn exit_program(
        &mut self,
        id: ProgramInstanceId,
        status: ExitStatus,
    ) -> Result<ExitReport, ManagerError> {
        let disposition = self.records.begin_exit(id, status)?;
        match disposition {
            ExitDisposition::AlreadyExiting(existing) => Ok(ExitReport {
                already_exiting: true,
                status: existing,
                workers_signalled: Vec::new(),
                exit_dispatches: Vec::new(),
                reclaimed: ReclaimReceipt::default(),
            }),
            ExitDisposition::Transitioned => {
                let workers_signalled = self.planner.begin_worker_teardown(id);
                let exit_dispatches = self.fanout.trigger_exit(id, status.exited_at_tick);
                let reclaimed = self.ledger.reclaim_on_exit(id);
                Ok(ExitReport {
                    already_exiting: false,
                    status,
                    workers_signalled,
                    exit_dispatches,
                    reclaimed,
                })
            }
        }
    }

    /// Reaps an exiting program once all workers are dead and all fixed holders
    /// have acknowledged cleanup. Frees both the tenancy slot and program record slot.
    pub fn reap_program(&mut self, id: ProgramInstanceId) -> Result<ExitStatus, ManagerError> {
        if !self.planner.all_workers_dead(id) {
            return Err(ManagerError::Tenancy(TenancyError::WorkersStillAlive));
        }
        if !self.fanout.all_fixed_acked(id) {
            return Err(ManagerError::FixedHoldersPending);
        }
        let _ = self.planner.release_tenancy(id)?;
        let status = self.records.reap(id)?;
        self.fanout.purge_reaped(id);
        Ok(status)
    }

    fn ensure_live(&self, id: ProgramInstanceId) -> Result<ProgramRecord, ManagerError> {
        let rec = self.records.get(id).ok_or(ManagerError::ProgramNotLive)?;
        if !matches!(rec.state, LifecycleState::Launching | LifecycleState::Running) {
            return Err(ManagerError::ProgramNotLive);
        }
        Ok(*rec)
    }

    fn rollback_launch(&mut self, id: ProgramInstanceId, now_tick: u64) {
        let _ = self.records.begin_exit(
            id,
            ExitStatus {
                reason: records::ExitReason::ForcedClose,
                exited_at_tick: now_tick,
            },
        );
        let _ = self.records.reap(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    use crate::exit_fanout::{
        backoff_ticks, REQUIRED_FIXED_MASK, ROLE_BIT_BELL, ROLE_BIT_DISPLAY, ROLE_BIT_FILES,
        ROLE_BIT_NET, ROLE_BIT_SHELL,
    };
    use crate::records::{ExitReason, RUN_TASK_START};
    use crate::resources::GlobalResourceUsage;
    use crate::tenancy::{CoreClass, CoreInfo, MAX_WORKERS_PER_PROGRAM, SPAN_BYTES, WORKER_REUSE_TICKS};

    const PD_SHELL: u32 = 3;
    const PD_DISPLAY: u32 = 4;
    const PD_FILES: u32 = 5;
    const PD_NET: u32 = 6;
    const PD_BELL: u32 = 7;
    const PD_GPU_NV: u32 = 12;

    fn default_fixed_holders() -> Vec<(u32, ServiceRole, u8)> {
        vec![
            (PD_SHELL, ServiceRole::Shell, ROLE_BIT_SHELL),
            (PD_DISPLAY, ServiceRole::Display, ROLE_BIT_DISPLAY),
            (PD_FILES, ServiceRole::Files, ROLE_BIT_FILES),
            (PD_NET, ServiceRole::Net, ROLE_BIT_NET),
            (PD_BELL, ServiceRole::Bell, ROLE_BIT_BELL),
        ]
    }

    fn make_manager() -> ProgramManager {
        ProgramManager::new(
            16,
            GlobalResourceBudget {
                total_frames: 1000,
                total_surfaces: 16,
                total_ipc_endpoints: 64,
                total_service_loans: 32,
            },
            4,
            16 * 1024 * 1024,
            0x6000_0000_0000,
            CoreTopology::hybrid(&[0, 1, 2, 3], &[4, 5, 6, 7]),
            default_fixed_holders(),
        )
    }

    #[test]
    fn full_lifecycle_launch_admit_worker_watch_exit_reclaim_zero_leaks() {
        let mut mgr = make_manager();
        let launch = mgr
            .launch_program(LaunchRequest {
                target_pd: 100,
                surface_id: 0xAA01,
                parent: None,
                reusable: true,
                protection_key: 9,
                quota: ProgramQuotaPolicy {
                    max_frames: 256,
                    max_surfaces: 4,
                    max_ipc_endpoints: 8,
                    max_service_loans: 4,
                    network: NetworkPolicy::LocalOnly,
                    gpu: GpuPreference::Rtx,
                },
                now_tick: 10,
            })
            .expect("launch");
        let id = launch.record.id;
        assert_eq!(launch.record.state, LifecycleState::Running);
        assert_eq!(launch.record.task_id, RUN_TASK_START);

        // Admit resources
        assert_eq!(mgr.admit_frames(id, 128).unwrap(), 128);
        assert_eq!(mgr.admit_surface(id).unwrap(), 1);
        assert_eq!(mgr.admit_ipc_endpoint(id).unwrap(), 1);
        assert_eq!(mgr.admit_ipc_endpoint(id).unwrap(), 2);
        assert_eq!(mgr.admit_service_loan(id).unwrap(), 1);

        // Place P-core interactive + E-core background workers
        let w_ui = mgr
            .spawn_worker(id, WorkloadClass::Interactive, None, 11)
            .unwrap();
        let w_bg = mgr
            .spawn_worker(id, WorkloadClass::Background, None, 11)
            .unwrap();
        assert_eq!(w_ui.core_class, CoreClass::Performance);
        assert_eq!(w_bg.core_class, CoreClass::Efficiency);

        // Subscribe dynamic owner-exit watchers (#1088)
        mgr.subscribe_exit_watch(id, PD_GPU_NV, ServiceRole::GpuNv)
            .unwrap();
        mgr.subscribe_exit_watch(id, PD_DISPLAY, ServiceRole::Display)
            .unwrap();
        mgr.subscribe_exit_watch(id, PD_FILES, ServiceRole::Files)
            .unwrap();
        mgr.subscribe_exit_watch(id, PD_NET, ServiceRole::Net)
            .unwrap();

        // Exit program -> fanout + immediate quota reclaim
        let report = mgr
            .exit_program(
                id,
                ExitStatus {
                    reason: ExitReason::Normal(0),
                    exited_at_tick: 50,
                },
            )
            .unwrap();
        assert!(!report.already_exiting);
        assert_eq!(report.workers_signalled.len(), 2);
        // 5 fixed holders + 4 dynamic owner-exit watchers = 9 dispatches
        assert_eq!(report.exit_dispatches.len(), 9);
        assert!(report
            .exit_dispatches
            .iter()
            .any(|d| d.watcher_pd == PD_GPU_NV && d.is_watched));
        assert_eq!(report.reclaimed.frames_reclaimed, 128);
        assert_eq!(report.reclaimed.surfaces_reclaimed, 1);
        assert_eq!(report.reclaimed.ipc_endpoints_reclaimed, 2);
        assert_eq!(report.reclaimed.service_loans_reclaimed, 1);
        // Zero leaked quotas globally!
        assert_eq!(mgr.ledger.global_used(), GlobalResourceUsage::default());
        assert_eq!(mgr.ledger.tracked_programs(), 0);

        // Mark workers dead and ack all fixed holders + GPU watcher
        mgr.planner.mark_worker_dead(w_ui.worker_id, 51).unwrap();
        mgr.planner.mark_worker_dead(w_bg.worker_id, 51).unwrap();
        for &(pd, _, _) in &default_fixed_holders() {
            assert!(mgr.fanout.acknowledge(id, pd).unwrap());
        }
        assert!(mgr.fanout.acknowledge(id, PD_GPU_NV).unwrap());
        assert_eq!(mgr.fanout.acked_fixed_mask(id), REQUIRED_FIXED_MASK);
        assert_eq!(mgr.fanout.pending_watchers(id), 0);

        // Reap succeeds and frees tenancy + record slot
        let final_status = mgr.reap_program(id).unwrap();
        assert_eq!(final_status.reason, ExitReason::Normal(0));
        assert_eq!(mgr.records.live_count(), 0);
        assert_eq!(mgr.planner.active_tenancies(), 0);
    }

    #[test]
    fn program_instance_id_pack_unpack_and_zero_gen_rejected() {
        let id = ProgramInstanceId {
            slot: 42,
            generation: 7,
        };
        let packed = id.pack();
        assert_eq!(ProgramInstanceId::unpack(packed), Some(id));
        assert_eq!(ProgramInstanceId::unpack(0), None);
        assert_eq!(ProgramInstanceId::unpack(42), None); // generation == 0
    }

    #[test]
    fn slot_reuse_generation_safety_rejects_stale_handles() {
        let mut table = ProgramRecordTable::new(1);
        let first = table.launch(10, 1, None, true, 1).unwrap();
        table.mark_running(first.id).unwrap();
        table
            .begin_exit(
                first.id,
                ExitStatus {
                    reason: ExitReason::Normal(0),
                    exited_at_tick: 5,
                },
            )
            .unwrap();
        table.reap(first.id).unwrap();

        let second = table.launch(10, 2, None, true, 6).unwrap();
        assert_eq!(second.id.slot, first.id.slot);
        assert_eq!(second.id.generation, first.id.generation + 1);
        assert_ne!(second.task_id, first.task_id);

        // Stale handle from generation 1 must fail everywhere.
        assert!(table.get(first.id).is_none());
        assert_eq!(
            table.mark_running(first.id),
            Err(RecordError::StaleGeneration)
        );
        assert_eq!(
            table.begin_exit(
                first.id,
                ExitStatus {
                    reason: ExitReason::ForcedClose,
                    exited_at_tick: 7,
                },
            ),
            Err(RecordError::StaleGeneration)
        );
        assert_eq!(table.reap(first.id), Err(RecordError::StaleGeneration));
    }

    #[test]
    fn parent_child_tracking_and_invalid_parent_rejection() {
        let mut table = ProgramRecordTable::new(8);
        let parent = table.launch(10, 1, None, true, 1).unwrap();
        table.mark_running(parent.id).unwrap();
        let c1 = table.launch(11, 2, Some(parent.id), true, 2).unwrap();
        let c2 = table.launch(12, 3, Some(parent.id), true, 3).unwrap();

        let children = table.live_children(parent.id);
        assert_eq!(children.len(), 2);
        assert!(children.contains(&c1.id));
        assert!(children.contains(&c2.id));

        // Exiting parent cannot spawn new children.
        table
            .begin_exit(
                parent.id,
                ExitStatus {
                    reason: ExitReason::Normal(0),
                    exited_at_tick: 10,
                },
            )
            .unwrap();
        assert_eq!(
            table.launch(13, 4, Some(parent.id), true, 11),
            Err(RecordError::InvalidParent)
        );
    }

    #[test]
    fn double_exit_idempotency_preserves_status_and_avoids_notice_storm() {
        let mut mgr = make_manager();
        let launch = mgr
            .launch_program(LaunchRequest {
                target_pd: 200,
                surface_id: 1,
                parent: None,
                reusable: true,
                protection_key: 5,
                quota: ProgramQuotaPolicy::standard_desktop(),
                now_tick: 1,
            })
            .unwrap();
        let id = launch.record.id;
        mgr.admit_frames(id, 64).unwrap();

        let first = mgr
            .exit_program(
                id,
                ExitStatus {
                    reason: ExitReason::WorkerFault {
                        worker_id: 99,
                        fault_code: 14,
                    },
                    exited_at_tick: 20,
                },
            )
            .unwrap();
        assert!(!first.already_exiting);
        assert_eq!(first.exit_dispatches.len(), 5);
        assert_eq!(first.reclaimed.frames_reclaimed, 64);

        // Second exit with a different reason is a safe no-op preserving the original status.
        let second = mgr
            .exit_program(
                id,
                ExitStatus {
                    reason: ExitReason::ForcedClose,
                    exited_at_tick: 25,
                },
            )
            .unwrap();
        assert!(second.already_exiting);
        assert_eq!(
            second.status.reason,
            ExitReason::WorkerFault {
                worker_id: 99,
                fault_code: 14,
            }
        );
        assert_eq!(second.status.exited_at_tick, 20);
        assert!(second.exit_dispatches.is_empty());
        assert!(!second.reclaimed.reclaimed);
        assert_eq!(mgr.ledger.global_used().frames_used, 0);
    }

    #[test]
    fn quota_exhaustion_refuses_frames_per_program_and_globally() {
        let mut ledger = ResourceQuotaLedger::new(GlobalResourceBudget {
            total_frames: 150,
            total_surfaces: 10,
            total_ipc_endpoints: 10,
            total_service_loans: 10,
        });
        let p1 = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        let p2 = ProgramInstanceId {
            slot: 1,
            generation: 1,
        };
        let mut pol = ProgramQuotaPolicy::standard_desktop();
        pol.max_frames = 100;
        ledger.register(p1, pol).unwrap();
        ledger.register(p2, pol).unwrap();

        assert_eq!(ledger.admit_frames(p1, 90).unwrap(), 90);
        // Exceeds per-program cap (90 + 11 > 100) — all-or-none!
        assert_eq!(
            ledger.admit_frames(p1, 11),
            Err(ResourceError::FrameQuotaExceeded)
        );
        assert_eq!(ledger.usage(p1).unwrap().frames_used, 90);

        // Exceeds global budget (90 + 61 > 150) — all-or-none!
        assert_eq!(
            ledger.admit_frames(p2, 61),
            Err(ResourceError::GlobalFramesExhausted)
        );
        assert_eq!(ledger.usage(p2).unwrap().frames_used, 0);
        assert_eq!(ledger.admit_frames(p2, 60).unwrap(), 60);
        assert_eq!(ledger.global_available().total_frames, 0);
    }

    #[test]
    fn quota_exhaustion_refuses_surfaces_endpoints_and_service_loans() {
        let mut ledger = ResourceQuotaLedger::new(GlobalResourceBudget {
            total_frames: 100,
            total_surfaces: 2,
            total_ipc_endpoints: 2,
            total_service_loans: 2,
        });
        let p1 = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        ledger
            .register(
                p1,
                ProgramQuotaPolicy {
                    max_frames: 100,
                    max_surfaces: 1,
                    max_ipc_endpoints: 1,
                    max_service_loans: 1,
                    network: NetworkPolicy::Denied,
                    gpu: GpuPreference::Auto,
                },
            )
            .unwrap();

        assert_eq!(ledger.admit_surface(p1).unwrap(), 1);
        assert_eq!(
            ledger.admit_surface(p1),
            Err(ResourceError::SurfaceQuotaExceeded)
        );
        assert_eq!(ledger.admit_ipc_endpoint(p1).unwrap(), 1);
        assert_eq!(
            ledger.admit_ipc_endpoint(p1),
            Err(ResourceError::EndpointQuotaExceeded)
        );
        assert_eq!(ledger.admit_service_loan(p1).unwrap(), 1);
        assert_eq!(
            ledger.admit_service_loan(p1),
            Err(ResourceError::ServiceLoanQuotaExceeded)
        );
    }

    #[test]
    fn denim_packed_frames_roundtrip_and_exit_reclaim_accounting() {
        let mut ledger = ResourceQuotaLedger::new(GlobalResourceBudget {
            total_frames: 100,
            total_surfaces: 4,
            total_ipc_endpoints: 4,
            total_service_loans: 4,
        });
        let p1 = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        ledger
            .register(p1, ProgramQuotaPolicy::standard_desktop())
            .unwrap();
        ledger.admit_frames(p1, 80).unwrap();
        ledger.mark_denim_out(p1, 30).unwrap();
        assert_eq!(ledger.usage(p1).unwrap().frames_used, 50);
        assert_eq!(ledger.usage(p1).unwrap().denim_packed_frames, 30);
        assert_eq!(ledger.global_used().frames_used, 50);

        ledger.mark_denim_in(p1, 10).unwrap();
        assert_eq!(ledger.usage(p1).unwrap().frames_used, 60);
        assert_eq!(ledger.usage(p1).unwrap().denim_packed_frames, 20);

        let receipt = ledger.reclaim_on_exit(p1);
        assert_eq!(receipt.frames_reclaimed, 60);
        assert_eq!(receipt.denim_packed_discarded, 20);
        assert_eq!(ledger.global_used().frames_used, 0);
    }

    #[test]
    fn network_policy_denied_local_only_and_allowed_1187() {
        let mut mgr = make_manager();
        let id = mgr
            .launch_program(LaunchRequest {
                target_pd: 300,
                surface_id: 1,
                parent: None,
                reusable: true,
                protection_key: 4,
                quota: ProgramQuotaPolicy::standard_desktop(), // Denied by default
                now_tick: 1,
            })
            .unwrap()
            .record
            .id;

        assert_eq!(mgr.check_network(id, true), Err(ManagerError::Resource(ResourceError::NetworkDenied)));
        assert_eq!(mgr.check_network(id, false), Err(ManagerError::Resource(ResourceError::NetworkDenied)));

        mgr.set_network_policy(id, NetworkPolicy::LocalOnly).unwrap();
        assert!(mgr.check_network(id, true).is_ok());
        assert_eq!(mgr.check_network(id, false), Err(ManagerError::Resource(ResourceError::NetworkDenied)));

        mgr.set_network_policy(id, NetworkPolicy::Allowed).unwrap();
        assert!(mgr.check_network(id, true).is_ok());
        assert!(mgr.check_network(id, false).is_ok());
    }

    #[test]
    fn gpu_preference_intel_rtx_auto_h2_rules_1172() {
        let mut ledger = ResourceQuotaLedger::new(GlobalResourceBudget {
            total_frames: 100,
            total_surfaces: 4,
            total_ipc_endpoints: 4,
            total_service_loans: 4,
        });
        let p = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        ledger
            .register(p, ProgramQuotaPolicy::standard_desktop())
            .unwrap();
        assert_eq!(ledger.gpu_preference(p).unwrap(), GpuPreference::Auto);

        ledger.set_gpu_preference(p, GpuPreference::Intel).unwrap();
        assert_eq!(ledger.gpu_preference(p).unwrap(), GpuPreference::Intel);

        ledger.set_gpu_preference(p, GpuPreference::Rtx).unwrap();
        assert_eq!(ledger.gpu_preference(p).unwrap(), GpuPreference::Rtx);
    }

    #[test]
    fn worker_placement_p_core_interactive_vs_e_core_background() {
        let mut planner = TenancyAndWorkerPlanner::new(
            2,
            16 * 1024 * 1024,
            0x6000_0000_0000,
            CoreTopology::hybrid(&[0, 1], &[2, 3]),
        );
        let owner = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        planner.allocate_tenancy(owner, 6).unwrap();

        let p_a = planner
            .spawn_worker(owner, WorkloadClass::Interactive, None, 10)
            .unwrap();
        let p_b = planner
            .spawn_worker(owner, WorkloadClass::Interactive, None, 10)
            .unwrap();
        assert_eq!(p_a.core_class, CoreClass::Performance);
        assert_eq!(p_b.core_class, CoreClass::Performance);
        assert_ne!(p_a.home_core, p_b.home_core); // spread across both P-cores

        let e_a = planner
            .spawn_worker(owner, WorkloadClass::Background, None, 10)
            .unwrap();
        let e_b = planner
            .spawn_worker(owner, WorkloadClass::Background, None, 10)
            .unwrap();
        assert_eq!(e_a.core_class, CoreClass::Efficiency);
        assert_eq!(e_b.core_class, CoreClass::Efficiency);
        assert_ne!(e_a.home_core, e_b.home_core); // spread across both E-cores

        // Fallback when no E-core is online: background lands on online P-core.
        let mut p_only = TenancyAndWorkerPlanner::new(
            1,
            SPAN_BYTES,
            0x6000_0000_0000,
            CoreTopology::new(vec![
                CoreInfo {
                    core_id: 0,
                    class: CoreClass::Performance,
                    online: true,
                },
                CoreInfo {
                    core_id: 1,
                    class: CoreClass::Efficiency,
                    online: false,
                },
            ]),
        );
        p_only.allocate_tenancy(owner, 6).unwrap();
        let fallback = p_only
            .spawn_worker(owner, WorkloadClass::Background, None, 10)
            .unwrap();
        assert_eq!(fallback.home_core, 0);
        assert_eq!(fallback.core_class, CoreClass::Performance);
    }

    #[test]
    fn worker_limit_and_cooldown_slot_reuse_after_4_ticks() {
        let mut planner = TenancyAndWorkerPlanner::new(
            1,
            SPAN_BYTES,
            0x6000_0000_0000,
            CoreTopology::uniform(4),
        );
        let owner = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        planner.allocate_tenancy(owner, 6).unwrap();

        let mut ids = Vec::new();
        for _ in 0..MAX_WORKERS_PER_PROGRAM {
            let p = planner
                .spawn_worker(owner, WorkloadClass::Interactive, None, 100)
                .unwrap();
            ids.push(p.worker_id);
        }
        assert_eq!(
            planner.spawn_worker(owner, WorkloadClass::Interactive, None, 100),
            Err(TenancyError::WorkerLimitReached)
        );

        // Kill one worker at tick 100; before 4 ticks elapse, a fresh slot is allocated.
        planner.mark_worker_dead(ids[0], 100).unwrap();
        let before_cooldown = planner
            .spawn_worker(owner, WorkloadClass::Interactive, None, 100 + WORKER_REUSE_TICKS - 1)
            .unwrap();
        assert!(!before_cooldown.reused_slot);

        // Kill another at tick 100; at tick 104 (>= WORKER_REUSE_TICKS), slot is reused!
        planner.mark_worker_dead(ids[1], 100).unwrap();
        let reused = planner
            .spawn_worker(owner, WorkloadClass::Interactive, None, 100 + WORKER_REUSE_TICKS)
            .unwrap();
        assert!(reused.reused_slot);
    }

    #[test]
    fn tenancy_release_blocked_while_workers_alive_then_succeeds() {
        let mut planner = TenancyAndWorkerPlanner::new(
            1,
            4 * SPAN_BYTES,
            0x6000_0000_0000,
            CoreTopology::uniform(2),
        );
        let owner1 = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        let g1 = planner.allocate_tenancy(owner1, 8).unwrap();
        let w = planner
            .spawn_worker(owner1, WorkloadClass::Interactive, None, 1)
            .unwrap();

        assert_eq!(
            planner.release_tenancy(owner1),
            Err(TenancyError::WorkersStillAlive)
        );
        let signalled = planner.begin_worker_teardown(owner1);
        assert_eq!(signalled, vec![w.worker_id]);
        // Still Exiting, not yet Dead!
        assert_eq!(
            planner.release_tenancy(owner1),
            Err(TenancyError::WorkersStillAlive)
        );

        planner.mark_worker_dead(w.worker_id, 5).unwrap();
        let rel = planner.release_tenancy(owner1).unwrap();
        assert_eq!(rel.slot_index, g1.slot_index);
        assert_eq!(rel.slot_generation, g1.slot_generation);

        // Reusing the same tenancy slot increments its slot generation.
        let owner2 = ProgramInstanceId {
            slot: 0,
            generation: 2,
        };
        let g2 = planner.allocate_tenancy(owner2, 8).unwrap();
        assert_eq!(g2.slot_index, g1.slot_index);
        assert_eq!(g2.slot_generation, g1.slot_generation + 1);
    }

    #[test]
    fn tenancy_2mib_span_bounds_and_flush_tracking() {
        let mut planner = TenancyAndWorkerPlanner::new(
            1,
            2 * SPAN_BYTES,
            0x6000_0000_0000,
            CoreTopology::uniform(1),
        );
        let owner = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        let g = planner.allocate_tenancy(owner, 9).unwrap();

        // First page in span 0 -> needs flush; second page in same span -> no flush.
        assert!(planner.note_span(owner, g.arena_base + 0x1000).unwrap());
        assert!(!planner.note_span(owner, g.arena_base + 0x2000).unwrap());
        // Page in span 1 -> needs flush.
        assert!(planner
            .note_span(owner, g.arena_base + SPAN_BYTES + 0x3000)
            .unwrap());
        // Out-of-bounds address rejected.
        assert_eq!(
            planner.note_span(owner, g.arena_base + g.arena_bytes),
            Err(TenancyError::SpanOutOfBounds)
        );
    }

    #[test]
    fn exit_fanout_exponential_backoff_16_to_128_ticks() {
        assert_eq!(backoff_ticks(0), 16);
        assert_eq!(backoff_ticks(1), 32);
        assert_eq!(backoff_ticks(2), 64);
        assert_eq!(backoff_ticks(3), 128);
        assert_eq!(backoff_ticks(9), 128);

        let mut fanout = ExitNoticeFanout::new();
        let target = ProgramInstanceId {
            slot: 0,
            generation: 1,
        };
        fanout
            .subscribe_watch(target, 100, RUN_TASK_START, PD_GPU_NV, ServiceRole::GpuNv)
            .unwrap();

        let wave0 = fanout.trigger_exit(target, 1000);
        assert_eq!(wave0.len(), 1);
        assert_eq!(wave0[0].attempt, 0);

        // At +15 ticks, backoff (16) has not elapsed.
        assert!(fanout.poll_retries(1015).is_empty());
        // At +16 ticks, attempt 1 fires.
        let wave1 = fanout.poll_retries(1016);
        assert_eq!(wave1.len(), 1);
        assert_eq!(wave1[0].attempt, 1);

        // Next backoff is 32 ticks (1016 + 32 = 1048).
        assert!(fanout.poll_retries(1047).is_empty());
        let wave2 = fanout.poll_retries(1048);
        assert_eq!(wave2.len(), 1);
        assert_eq!(wave2[0].attempt, 2);

        // Ack clears the watcher; no more retries.
        assert!(fanout.acknowledge(target, PD_GPU_NV).unwrap());
        assert!(fanout.poll_retries(2000).is_empty());
    }

    #[test]
    fn exit_fanout_gone_service_unblocks_retirement() {
        let mut fanout = ExitNoticeFanout::new();
        let target = ProgramInstanceId {
            slot: 1,
            generation: 1,
        };
        fanout
            .register_fixed_holders(target, 101, RUN_TASK_START, &default_fixed_holders())
            .unwrap();
        fanout
            .subscribe_watch(target, 101, RUN_TASK_START, PD_GPU_NV, ServiceRole::GpuNv)
            .unwrap();
        let _ = fanout.trigger_exit(target, 10);

        // Four services ack normally; PD_NET crashes and is marked gone.
        for pd in [PD_SHELL, PD_DISPLAY, PD_FILES, PD_BELL] {
            fanout.acknowledge(target, pd).unwrap();
        }
        assert!(!fanout.all_fixed_acked(target));

        assert_eq!(fanout.mark_service_gone(PD_NET), 1);
        assert!(fanout.all_fixed_acked(target));
        assert_eq!(fanout.acked_fixed_mask(target), REQUIRED_FIXED_MASK);

        // Gone GPU watcher is also dropped cleanly.
        assert_eq!(fanout.mark_service_gone(PD_GPU_NV), 1);
        assert_eq!(fanout.pending_watchers(target), 0);
    }

    #[test]
    fn manager_launch_rollback_on_tenancy_exhaustion_leaves_zero_leaks() {
        let mut mgr = ProgramManager::new(
            8,
            GlobalResourceBudget {
                total_frames: 100,
                total_surfaces: 8,
                total_ipc_endpoints: 8,
                total_service_loans: 8,
            },
            1, // only 1 tenancy slot
            SPAN_BYTES,
            0x6000_0000_0000,
            CoreTopology::uniform(2),
            default_fixed_holders(),
        );
        let req1 = LaunchRequest {
            target_pd: 50,
            surface_id: 1,
            parent: None,
            reusable: true,
            protection_key: 4,
            quota: ProgramQuotaPolicy::standard_desktop(),
            now_tick: 1,
        };
        let _ok = mgr.launch_program(req1).unwrap();

        let mut req2 = req1;
        req2.target_pd = 51;
        assert_eq!(
            mgr.launch_program(req2),
            Err(ManagerError::Tenancy(TenancyError::NoFreeTenancySlot))
        );
        // Rollback left zero leaked records or ledger entries.
        assert_eq!(mgr.records.live_count(), 1);
        assert_eq!(mgr.ledger.tracked_programs(), 1);
        assert!(mgr.records.find_by_pd(51).is_none());
    }

    #[test]
    fn reap_requires_all_workers_dead_and_all_fixed_holders_acked() {
        let mut mgr = make_manager();
        let id = mgr
            .launch_program(LaunchRequest {
                target_pd: 60,
                surface_id: 1,
                parent: None,
                reusable: true,
                protection_key: 4,
                quota: ProgramQuotaPolicy::standard_desktop(),
                now_tick: 1,
            })
            .unwrap()
            .record
            .id;
        let w = mgr
            .spawn_worker(id, WorkloadClass::Interactive, None, 2)
            .unwrap();
        mgr.exit_program(
            id,
            ExitStatus {
                reason: ExitReason::Normal(0),
                exited_at_tick: 10,
            },
        )
        .unwrap();

        // Blocked by worker still exiting
        assert_eq!(
            mgr.reap_program(id),
            Err(ManagerError::Tenancy(TenancyError::WorkersStillAlive))
        );
        mgr.planner.mark_worker_dead(w.worker_id, 11).unwrap();

        // Blocked by missing fixed-holder ACKs
        assert_eq!(
            mgr.reap_program(id),
            Err(ManagerError::FixedHoldersPending)
        );
        for &(pd, _, _) in &default_fixed_holders() {
            mgr.fanout.acknowledge(id, pd).unwrap();
        }

        assert!(mgr.reap_program(id).is_ok());
    }
}
