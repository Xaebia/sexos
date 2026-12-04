// SPDX-License-Identifier: GPL-3.0-only
//! Wave 43 Lane 9 (W43-L9) Standalone E2E Integration & Invariant Test Suite
//! for the 8 Wave 42 `crates/sex-ipc-fast/` Microkernel IPC & Scheduling Modules:
//!
//! - `direct_switch_ipc`
//! - `io_uring_ipc_ring`
//! - `pe_core_scheduler`
//! - `per_core_slab_cap`
//! - `adaptive_poll_dma`
//! - `zc_pipe_splice`
//! - `tlb_shootdown_batch`
//! - `rt_deadline_guard`
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, zero external crate dependencies,
//! verifiable directly via:
//! `rustc --edition=2021 --test -D warnings tests/e2e_w42_ipc_fast_invariants.rs -o /tmp/w43_l9_e2e && /tmp/w43_l9_e2e`

#![forbid(unsafe_code)]

#[path = "../crates/sex-ipc-fast/src/adaptive_poll_dma.rs"]
pub mod adaptive_poll_dma;
#[path = "../crates/sex-ipc-fast/src/direct_switch_ipc.rs"]
pub mod direct_switch_ipc;
#[path = "../crates/sex-ipc-fast/src/io_uring_ipc_ring.rs"]
pub mod io_uring_ipc_ring;
#[path = "../crates/sex-ipc-fast/src/pe_core_scheduler.rs"]
pub mod pe_core_scheduler;
#[path = "../crates/sex-ipc-fast/src/per_core_slab_cap.rs"]
pub mod per_core_slab_cap;
#[path = "../crates/sex-ipc-fast/src/rt_deadline_guard.rs"]
pub mod rt_deadline_guard;
#[path = "../crates/sex-ipc-fast/src/tlb_shootdown_batch.rs"]
pub mod tlb_shootdown_batch;
#[path = "../crates/sex-ipc-fast/src/zc_pipe_splice.rs"]
pub mod zc_pipe_splice;

#[cfg(test)]
mod e2e_w42_tests {
    use crate::adaptive_poll_dma::{
        AdaptivePollConfig, AdaptivePollController, DmaCompletion, DmaDirection, DmaQueueConfig,
        DmaQueueError, DmaQueuePair, PollMode, QueueKind, QueueState,
        ScatterGatherList, SglError, SglSegment, SglValidationPolicy, SGL_FLAG_LAST,
        SGL_FLAG_NONE, SGL_FLAG_WRITABLE, SGL_FLAG_ZERO_COPY,
    };
    use crate::direct_switch_ipc::{
        CallOutcome, CapRights, CoreId as IpcCoreId, DirectSwitchEngine, IpcError, ReplyCap,
        ReplyRecvOutcome, ServerRecvOutcome, ThreadState,
    };
    use crate::io_uring_ipc_ring::{
        CqEntry, CqFlags, CqStatus, IoUringIpcEngine, SqEntry, SqFlags, SqOp, SqPollState,
        DEFAULT_SQPOLL_IDLE_TIMEOUT_US,
    };
    use crate::pe_core_scheduler::{
        CStateTarget, CoreDescriptor, CoreKind, PeCoreScheduler, SchedClass, SchedError,
        AFFINITY_ANY, AUDIO_QUANTUM_PERIOD_US as SCHED_AUDIO_PERIOD_US,
        DISPLAY_240HZ_PERIOD_US as SCHED_DISPLAY_PERIOD_US,
    };
    use crate::per_core_slab_cap::{
        CapPayload, FreeOutcome, PerCoreSlabPool, PoolConfig, SlabError, SlotState,
        RETIRED_GENERATION,
    };
    use crate::rt_deadline_guard::{
        BudgetStatus, DeadlineVerdict, LockError, LockId, LockOutcome, RtBudget, RtDeadlineGuard,
        TaskId, AUDIO_QUANTUM_PERIOD_US, DISPLAY_240HZ_PERIOD_US,
    };
    use crate::tlb_shootdown_batch::{
        AckStatus, AsidId, AsidWidth, CoreState, LocalFlushAction, ShootdownError, ShootdownOp,
        TlbShootdownBatcher, PAGE_SIZE,
    };
    use crate::zc_pipe_splice::{
        PagePerm, PdId as SplicePdId, PhysPageFrame, PipeState, RevokePolicy, SpliceDesc,
        SpliceError, SpliceFrameReq, ZcPageOwnershipTable, ZcSplicePipe, KERNEL_QUARANTINE_PD,
        PAGE_SIZE_4K, PAGE_SIZE_4K_U32,
    };

    /// Build a standard 8-core asymmetric desktop/workstation topology:
    /// cores 0..4 are Performance (P-cores), cores 4..8 are Efficiency (E-cores).
    fn desktop_pe_topology() -> [CoreDescriptor; 8] {
        [
            CoreDescriptor {
                core_id: 0,
                kind: CoreKind::Performance,
                max_freq_mhz: 5_200,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 1,
                kind: CoreKind::Performance,
                max_freq_mhz: 5_200,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 2,
                kind: CoreKind::Performance,
                max_freq_mhz: 5_000,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 3,
                kind: CoreKind::Performance,
                max_freq_mhz: 5_000,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 4,
                kind: CoreKind::Efficiency,
                max_freq_mhz: 3_600,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 5,
                kind: CoreKind::Efficiency,
                max_freq_mhz: 3_600,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 6,
                kind: CoreKind::Efficiency,
                max_freq_mhz: 3_400,
                thermal_throttled: false,
                online: true,
            },
            CoreDescriptor {
                core_id: 7,
                kind: CoreKind::Efficiency,
                max_freq_mhz: 3_400,
                thermal_throttled: false,
                online: true,
            },
        ]
    }

    // =========================================================================
    // Scenario 1: Full 240 Hz Display + Pro-Audio Pipeline
    // (PeCoreScheduler -> RtDeadlineGuard PI & Budgets -> DirectSwitchEngine)
    // =========================================================================
    #[test]
    fn e2e_01_display_240hz_and_pro_audio_pipeline_with_pi_and_direct_switch() {
        assert_eq!(SCHED_DISPLAY_PERIOD_US, 4_166);
        assert_eq!(SCHED_AUDIO_PERIOD_US, 2_667);
        assert_eq!(DISPLAY_240HZ_PERIOD_US, 4_166);
        assert_eq!(AUDIO_QUANTUM_PERIOD_US, 2_667);

        // 1. PeCoreScheduler placement: RT display + pro-audio on P-cores, OTA/indexer on E-cores.
        let mut sched =
            PeCoreScheduler::from_topology(&desktop_pe_topology()).expect("valid 8-core topology");

        let display_tid = 10u32;
        let audio_tid = 11u32;
        let ota_tid = 20u32;
        let indexer_tid = 21u32;

        let display_core = sched
            .admit_task(
                display_tid,
                SchedClass::HardRealtime {
                    period_us: SCHED_DISPLAY_PERIOD_US,
                    runtime_us: 1_200,
                    deadline_us: SCHED_DISPLAY_PERIOD_US,
                },
                AFFINITY_ANY,
                0,
            )
            .expect("admit 240Hz display");
        let audio_core = sched
            .admit_task(
                audio_tid,
                SchedClass::HardRealtime {
                    period_us: SCHED_AUDIO_PERIOD_US,
                    runtime_us: 800,
                    deadline_us: SCHED_AUDIO_PERIOD_US,
                },
                AFFINITY_ANY,
                0,
            )
            .expect("admit pro-audio");
        let ota_core = sched
            .admit_task(ota_tid, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .expect("admit background OTA");
        let indexer_core = sched
            .admit_task(
                indexer_tid,
                SchedClass::BackgroundEfficiency,
                AFFINITY_ANY,
                0,
            )
            .expect("admit background indexer");

        assert_eq!(
            sched.core_descriptor(display_core).unwrap().kind,
            CoreKind::Performance
        );
        assert_eq!(
            sched.core_descriptor(audio_core).unwrap().kind,
            CoreKind::Performance
        );
        assert_eq!(
            sched.core_descriptor(ota_core).unwrap().kind,
            CoreKind::Efficiency
        );
        assert_eq!(
            sched.core_descriptor(indexer_core).unwrap().kind,
            CoreKind::Efficiency
        );

        // Also co-locate a second RT task on display_core to confirm EDF picks earlier deadline first.
        let co_audio_tid = 12u32;
        let co_core = sched
            .admit_task(
                co_audio_tid,
                SchedClass::HardRealtime {
                    period_us: SCHED_AUDIO_PERIOD_US,
                    runtime_us: 600,
                    deadline_us: SCHED_AUDIO_PERIOD_US,
                },
                1u64 << display_core,
                0,
            )
            .expect("admit co-located audio on display P-core");
        assert_eq!(co_core, display_core);
        assert_eq!(
            sched.pick_next_task(display_core, 0).unwrap(),
            Some(co_audio_tid),
            "EDF must dispatch 2_667 us audio before 4_166 us display"
        );

        // 2. RtDeadlineGuard: enforce budgets + transitive priority inheritance on shared compositor locks.
        let mut guard = RtDeadlineGuard::new();
        let t_display = TaskId(display_tid);
        let t_audio = TaskId(audio_tid);
        let t_comp_worker = TaskId(30);
        let t_gpu_logger = TaskId(31);
        let lock_comp = LockId(1);
        let lock_gpu = LockId(2);

        guard
            .register_rt_task(
                t_display,
                90,
                RtBudget::display_240hz(1_200).unwrap(),
                0,
            )
            .unwrap();
        guard
            .register_rt_task(t_audio, 95, RtBudget::audio_quantum(800).unwrap(), 0)
            .unwrap();
        guard.register_normal_task(t_comp_worker, 40).unwrap();
        guard.register_normal_task(t_gpu_logger, 10).unwrap();
        guard.register_lock(lock_comp).unwrap();
        guard.register_lock(lock_gpu).unwrap();

        // Low-priority logger holds lock_gpu; compositor worker holds lock_comp and blocks on lock_gpu.
        assert_eq!(
            guard.try_lock(t_gpu_logger, lock_gpu),
            Ok(LockOutcome::Acquired)
        );
        assert_eq!(
            guard.try_lock(t_comp_worker, lock_comp),
            Ok(LockOutcome::Acquired)
        );
        assert_eq!(
            guard.try_lock(t_comp_worker, lock_gpu),
            Ok(LockOutcome::Blocked {
                owner: t_gpu_logger,
                boosted_holders: 1,
            })
        );
        assert_eq!(guard.pi_table().effective_priority(t_gpu_logger), Some(40));

        // 240 Hz display contends on lock_comp -> transitive boost propagates across 2 hops to 90.
        assert_eq!(
            guard.try_lock(t_display, lock_comp),
            Ok(LockOutcome::Blocked {
                owner: t_comp_worker,
                boosted_holders: 2,
            })
        );
        assert_eq!(guard.pi_table().effective_priority(t_comp_worker), Some(90));
        assert_eq!(guard.pi_table().effective_priority(t_gpu_logger), Some(90));
        guard.verify_invariants().expect("PI invariants hold under 2-hop boost");

        // Audio (prio 95) runs first and completes within its 2_667 us quantum.
        assert_eq!(guard.next_runnable_task(100), Some(t_audio));
        assert_eq!(
            guard.charge_runtime(t_audio, 600, 500).unwrap(),
            BudgetStatus::WithinBudget { remaining_us: 300 }
        );
        assert_eq!(
            guard.complete_job(t_audio, 700).unwrap(),
            DeadlineVerdict::Met { slack_us: 1_967 }
        );

        // Unwind locks: logger releases lock_gpu -> drops to base prio 10, worker acquires lock_gpu.
        assert_eq!(guard.unlock(t_gpu_logger, lock_gpu), Ok(Some(t_comp_worker)));
        assert_eq!(guard.pi_table().effective_priority(t_gpu_logger), Some(10));
        assert_eq!(guard.pi_table().effective_priority(t_comp_worker), Some(90));

        // Worker releases lock_gpu and lock_comp -> hands lock_comp to display, drops to base prio 40.
        assert_eq!(guard.unlock(t_comp_worker, lock_gpu), Ok(None));
        assert_eq!(guard.unlock(t_comp_worker, lock_comp), Ok(Some(t_display)));
        assert_eq!(guard.pi_table().effective_priority(t_comp_worker), Some(40));
        assert_eq!(guard.pi_table().lock_owner(lock_comp), Some(t_display));
        guard.verify_invariants().expect("PI invariants hold after unwind");

        // 3. DirectSwitchEngine: 6-word synchronous call/reply on display_core with 0 runqueue touches.
        let mut ipc = DirectSwitchEngine::new();
        let pd_display = ipc.create_pd(101);
        let pd_compositor = ipc.create_pd(102);
        let core = IpcCoreId(display_core as u16);

        let srv_thread = ipc
            .create_thread(pd_compositor, core, ThreadState::Running)
            .unwrap();
        let ep_comp = ipc.create_endpoint(16, false).unwrap();
        assert!(matches!(
            ipc.server_enter_recv(srv_thread, ep_comp).unwrap(),
            ServerRecvOutcome::BlockedWaiting { .. }
        ));

        let cli_thread = ipc
            .create_thread(pd_display, core, ThreadState::Running)
            .unwrap();
        let cap_call = ipc
            .mint_cap(pd_display, ep_comp, CapRights::CALL, 0xD15A_0240)
            .unwrap();

        let frame_req: [u64; 6] = [0x240, 3840, 2160, 4_166, 1, 0xCAFE_BABE];
        let call_res = ipc
            .call_reply_direct(cap_call, frame_req, None)
            .expect("fast-path direct switch call");
        let reply_cap = match call_res {
            CallOutcome::DirectSwitch {
                caller,
                server,
                badge,
                payload,
                reply_cap,
                ..
            } => {
                assert_eq!(caller, cli_thread);
                assert_eq!(server, srv_thread);
                assert_eq!(badge, 0xD15A_0240);
                assert_eq!(payload, frame_req);
                reply_cap
            }
            other => panic!("expected DirectSwitch, got {other:?}"),
        };

        let frame_ack: [u64; 6] = [0, 0x240, 1_050, 0, 0, 0xFACE_FEED];
        let reply_res = ipc
            .reply_recv_direct(reply_cap, frame_ack, ep_comp)
            .expect("fast-path reply_recv");
        match reply_res {
            ReplyRecvOutcome::DirectSwitchToCaller {
                caller,
                server,
                payload,
                server_state,
                ..
            } => {
                assert_eq!(caller, cli_thread);
                assert_eq!(server, srv_thread);
                assert_eq!(payload, frame_ack);
                assert_eq!(server_state, ThreadState::BlockedRecv);
            }
            other => panic!("expected DirectSwitchToCaller, got {other:?}"),
        }

        // Verify zero global runqueue touches on the fast path and display finishes within 4_166 us.
        let telem = ipc.telemetry();
        assert_eq!(telem.runqueue_touches, 0);
        assert_eq!(telem.fast_path_calls, 1);
        assert_eq!(telem.fast_path_reply_recvs, 1);
        assert_eq!(telem.fast_path_ratio_permille(), 1_000);
        assert_eq!(telem.address_space_switches, 2);
        ipc.verify_invariants().expect("IPC invariants hold");

        assert_eq!(guard.unlock(t_display, lock_comp), Ok(None));
        assert_eq!(
            guard.charge_runtime(t_display, 1_900, 950).unwrap(),
            BudgetStatus::WithinBudget { remaining_us: 250 }
        );
        assert_eq!(
            guard.complete_job(t_display, 2_000).unwrap(),
            DeadlineVerdict::Met { slack_us: 2_166 }
        );
        assert_eq!(guard.budget_state(t_display).unwrap().deadline_misses(), 0);
        assert_eq!(guard.budget_state(t_audio).unwrap().deadline_misses(), 0);
    }

    // =========================================================================
    // Scenario 2: Thermal Evacuation + Tickless Idle C-State + Lazy TLB Flush
    // (PeCoreScheduler + TlbShootdownBatcher)
    // =========================================================================
    #[test]
    fn e2e_02_thermal_evacuation_and_tickless_idle_with_lazy_tlb_flush() {
        let mut sched =
            PeCoreScheduler::from_topology(&desktop_pe_topology()).expect("valid topology");

        // Admit movable RT task 101 first (lands on P-core 0), then pin task 100 to that same core.
        let throttled_core = sched
            .admit_task(
                101,
                SchedClass::HardRealtime {
                    period_us: SCHED_DISPLAY_PERIOD_US,
                    runtime_us: 1_000,
                    deadline_us: SCHED_DISPLAY_PERIOD_US,
                },
                (1u64 << 0) | (1u64 << 1),
                0,
            )
            .unwrap();
        let pinned_core = sched
            .admit_task(100, SchedClass::InteractiveUi, 1u64 << throttled_core, 0)
            .unwrap();
        assert_eq!(pinned_core, throttled_core);

        let migration = sched.set_thermal_throttled(throttled_core, true).unwrap();
        assert_eq!(migration.source_core, throttled_core);
        assert_eq!(migration.migrated, 1);
        assert_eq!(migration.pinned_kept, 1);
        assert_eq!(migration.unmovable, 0);
        let new_core = sched.get_task(101).unwrap().assigned_core;
        assert_ne!(new_core, throttled_core);
        assert_eq!(
            sched.core_descriptor(new_core).unwrap().kind,
            CoreKind::Performance
        );

        // Complete RT period -> clean target core enters deep tickless C6 sleep.
        let next_release = sched.complete_rt_period(101, 500).unwrap();
        assert_eq!(next_release, SCHED_DISPLAY_PERIOD_US);
        let idle_plan = sched.core_idle_plan(new_core, 500).unwrap();
        assert_eq!(idle_plan.next_wake_us, Some(SCHED_DISPLAY_PERIOD_US));
        assert_eq!(
            idle_plan.idle_duration_us,
            Some(SCHED_DISPLAY_PERIOD_US - 500)
        );
        assert_eq!(idle_plan.target_cstate, CStateTarget::C6DeepPowerDown);

        // Coordinate tickless idle core with TlbShootdownBatcher: idle core gets zero IPIs.
        let mut tlb = TlbShootdownBatcher::with_defaults(8).unwrap();
        let asid = AsidId::new_asid(42);
        tlb.set_core_state(throttled_core, CoreState::Active, Some(asid))
            .unwrap();
        tlb.set_core_state(new_core, CoreState::Active, Some(asid))
            .unwrap();
        tlb.enter_idle_lazy(new_core).unwrap();

        tlb.queue_page_invalidate(asid, 0x0000_7000_0000, 4).unwrap();
        let committed = tlb.commit_shootdown(throttled_core).unwrap();
        assert_eq!(committed.target_ipi_mask, 0, "idle core must not receive IPI");
        assert_eq!(committed.lazy_deferred_mask, 1u64 << new_core);
        assert_eq!(tlb.telemetry().ipis_sent, 0);
        assert_eq!(tlb.telemetry().ipis_saved_lazy, 1);

        // When tickless idle core wakes up for the next frame, it performs a local ASID flush.
        let action = tlb.on_core_wake(new_core, asid).unwrap();
        assert_eq!(action, LocalFlushAction::FlushAsid(asid));
        assert_eq!(tlb.telemetry().lazy_flushes_executed, 1);
    }

    // =========================================================================
    // Scenario 3: Zero-Copy Storage / Network Burst Pipeline
    // (IoUringIpcEngine -> AdaptivePollController + DmaQueuePair -> ZcSplicePipe -> TlbShootdownBatcher)
    // =========================================================================
    #[test]
    fn e2e_03_zero_copy_storage_network_burst_pipeline() {
        // 1. IoUringIpcEngine submits batched fixed-buffer I/O on the zero-syscall path.
        let mut ring = IoUringIpcEngine::new(64, 128, DEFAULT_SQPOLL_IDLE_TIMEOUT_US).unwrap();
        ring.buf_table_mut()
            .register(0, 0x2000_0000, 8 * PAGE_SIZE_4K_U32, true, true)
            .unwrap();

        let mut sq_batch = [SqEntry::EMPTY; 8];
        for (i, slot) in sq_batch.iter_mut().enumerate() {
            *slot = SqEntry::new(
                1000 + i as u64,
                7,
                SqOp::ReadFixed,
                0,
                (i as u32) * PAGE_SIZE_4K_U32,
                PAGE_SIZE_4K_U32,
                SqFlags::FIXED_BUF,
            );
        }
        assert_eq!(ring.submit_batch(&sq_batch).unwrap(), 8);
        assert_eq!(ring.telemetry().zero_syscall_batches, 1);
        assert_eq!(ring.process_sq(), 8);

        let mut cqes = [CqEntry::EMPTY; 8];
        assert_eq!(ring.poll_completions(&mut cqes), 8);
        for (i, cqe) in cqes.iter().enumerate() {
            assert_eq!(cqe.user_data, 1000 + i as u64);
            assert_eq!(cqe.status, CqStatus::Ok);
            assert_eq!(cqe.bytes_transferred, PAGE_SIZE_4K_U32);
            assert!(cqe.flags.contains(CqFlags::FIXED_BUF_USED));
        }

        // 2. AdaptivePollController + DmaQueuePair: IrqSleep -> HybridCoalesce -> BusyPoll -> IrqSleep.
        let poll_cfg = AdaptivePollConfig::nvme_default();
        let mut poll_ctrl = AdaptivePollController::new(poll_cfg).unwrap();
        assert_eq!(poll_ctrl.mode(), PollMode::IrqSleep);
        assert!(poll_ctrl.irq_armed());

        let mut dma = DmaQueuePair::new(DmaQueueConfig {
            queue_id: 0,
            kind: QueueKind::NvmeIo,
            capacity: 64,
            doorbell_batch_threshold: 4,
            sgl_policy: SglValidationPolicy::nvme_page_aligned(true),
        })
        .unwrap();

        // Submit 8 valid 4 KiB page-aligned non-overlapping SGL descriptors (2 coalesced doorbells).
        for i in 0..8u32 {
            let phys = 0x4000_0000u64 + (i as u64) * PAGE_SIZE;
            let sgl = ScatterGatherList::from_slice(&[SglSegment::new(
                phys,
                PAGE_SIZE_4K_U32,
                SGL_FLAG_WRITABLE | SGL_FLAG_ZERO_COPY | SGL_FLAG_LAST,
            )])
            .unwrap();
            let out = dma
                .submit(i + 1, &sgl, DmaDirection::DeviceToHost, 100 + i as u64)
                .unwrap();
            assert_eq!(out.doorbell_rung, (i + 1) % 4 == 0);
        }
        assert_eq!(dma.inflight_count(), 8);
        assert_eq!(dma.stats().doorbell_writes, 2);
        assert_eq!(dma.stats().doorbell_writes_saved, 6);

        // Ramp IrqSleep -> HybridCoalesce under moderate load.
        let d_hybrid = dma.adapt_polling(&mut poll_ctrl, 10, 0, 300);
        assert!(d_hybrid.transitioned);
        assert_eq!(d_hybrid.mode, PollMode::HybridCoalesce);
        assert!(d_hybrid.irq_armed);

        // Ramp HybridCoalesce -> BusyPoll under burst load (zero interrupts).
        let d_busy = dma.adapt_polling(&mut poll_ctrl, 80, 0, 300);
        assert!(d_busy.transitioned);
        assert_eq!(d_busy.mode, PollMode::BusyPoll);
        assert!(!d_busy.irq_armed);
        assert!(d_busy.mask_irq_now);

        // Complete all 8 DMA transfers.
        for i in 0..8u32 {
            dma.complete(DmaCompletion {
                tag: i + 1,
                status: 0,
                bytes_transferred: PAGE_SIZE_4K as u64,
                completed_at_us: 700 + i as u64,
            })
            .unwrap();
        }
        assert_eq!(dma.inflight_count(), 0);
        assert_eq!(dma.stats().bytes_completed, 8 * PAGE_SIZE_4K as u64);

        // Idle streak drops BusyPoll -> IrqSleep and re-arms hardware IRQs.
        let d_sleep = dma.adapt_polling(&mut poll_ctrl, 0, 1_500, 300);
        assert!(d_sleep.transitioned);
        assert_eq!(d_sleep.mode, PollMode::IrqSleep);
        assert!(d_sleep.irq_armed);
        assert!(d_sleep.rearm_irq_now);

        // 3. ZcSplicePipe: page-flip the 8 DMA frames from storage PD to consumer PD with 0 bytes copied.
        let pd_storage = SplicePdId::new(10);
        let pd_consumer = SplicePdId::new(20);
        let mut own_table: ZcPageOwnershipTable<32> = ZcPageOwnershipTable::new();
        let mut reqs = [SpliceFrameReq::full_page(PhysPageFrame::from_pfn(0)); 8];

        for i in 0..8usize {
            let phys = 0x4000_0000u64 + (i as u64) * PAGE_SIZE;
            let frame = PhysPageFrame::from_phys_addr(phys).unwrap();
            own_table
                .register_frame(frame, pd_storage, PagePerm::ReadWrite)
                .unwrap();
            reqs[i] = SpliceFrameReq::full_page(frame);
        }

        let mut pipe: ZcSplicePipe<16> = ZcSplicePipe::new(pd_storage, pd_consumer).unwrap();
        assert_eq!(
            pipe.splice_pages(&mut own_table, pd_storage, pd_consumer, &reqs)
                .unwrap(),
            8
        );
        assert_eq!(own_table.count_by_perm(PagePerm::InTransit), 8);
        own_table
            .verify_exclusive_rw_invariant()
            .expect("exclusive ownership invariant holds in transit");

        let mut accepted = [SpliceDesc {
            frame: PhysPageFrame::from_pfn(0),
            len: 0,
            offset: 0,
            src_pd: pd_storage,
            dst_pd: pd_consumer,
            epoch: 0,
        }; 8];
        assert_eq!(
            pipe.accept_batch(&mut own_table, pd_consumer, &mut accepted)
                .unwrap(),
            8
        );
        assert_eq!(pipe.telemetry().bytes_copied, 0);
        assert_eq!(pipe.telemetry().bytes_spliced, 8 * PAGE_SIZE_4K as u64);
        assert_eq!(pipe.telemetry().bytes_accepted, 8 * PAGE_SIZE_4K as u64);
        assert_eq!(own_table.count_by_pd(pd_consumer), 8);
        assert_eq!(own_table.count_by_pd(pd_storage), 0);
        own_table
            .verify_exclusive_rw_invariant()
            .expect("exclusive ownership invariant holds after accept");

        // 4. TlbShootdownBatcher: coalesce the 8 unmapped pages for storage ASID & skip idle cores.
        let mut tlb = TlbShootdownBatcher::with_defaults(8).unwrap();
        let storage_asid = AsidId::new_asid(10);
        let other_asid = AsidId::new_asid(99);
        tlb.set_core_state(0, CoreState::Active, Some(storage_asid))
            .unwrap();
        tlb.set_core_state(1, CoreState::Active, Some(storage_asid))
            .unwrap();
        tlb.set_core_state(2, CoreState::Active, Some(storage_asid))
            .unwrap();
        tlb.set_core_state(3, CoreState::IdleLazy, Some(storage_asid))
            .unwrap();
        tlb.set_core_state(4, CoreState::IdleLazy, Some(storage_asid))
            .unwrap();
        tlb.set_core_state(5, CoreState::Active, Some(other_asid))
            .unwrap();
        tlb.set_core_offline(6).unwrap();
        tlb.set_core_offline(7).unwrap();

        for i in 0..8u64 {
            tlb.queue_page_invalidate(storage_asid, 0x0000_5000_0000 + i * PAGE_SIZE, 1)
                .unwrap();
        }
        let committed = tlb.commit_shootdown(0).unwrap();
        match committed.op {
            ShootdownOp::Ranges {
                ranges,
                count,
                total_pages,
            } => {
                assert_eq!(count, 1, "8 contiguous pages must coalesce into 1 range");
                assert_eq!(total_pages, 8);
                assert_eq!(ranges[0].start_vaddr, 0x0000_5000_0000);
                assert_eq!(ranges[0].page_count, 8);
            }
            ShootdownOp::FullAsidFlush => panic!("8 pages should not promote to full ASID flush"),
        }
        assert_eq!(committed.target_ipi_mask, (1u64 << 1) | (1u64 << 2));
        assert_eq!(committed.lazy_deferred_mask, (1u64 << 3) | (1u64 << 4));
        assert_eq!(committed.skipped_offline_mask, (1u64 << 6) | (1u64 << 7));
        assert_eq!(tlb.telemetry().ipis_sent, 2);
        assert_eq!(tlb.telemetry().ipis_saved_lazy, 2);
        assert_eq!(tlb.telemetry().ipis_saved_coalesced, 14);

        assert_eq!(
            tlb.ack_shootdown(1).unwrap(),
            AckStatus::Pending {
                remaining_mask: 1u64 << 2
            }
        );
        assert_eq!(tlb.ack_shootdown(2).unwrap(), AckStatus::BarrierComplete);
        assert!(tlb.is_barrier_complete());
    }

    // =========================================================================
    // Scenario 4: io_uring IO_LINK Fail-Fast, DRAIN Barriers, CQ Overflow & SQPoll
    // =========================================================================
    #[test]
    fn e2e_04_io_uring_link_chain_drain_barrier_and_cq_overflow_backpressure() {
        // Small CQ (4) to deterministically exercise lossless CQ overflow spillover.
        let mut ring = IoUringIpcEngine::new(16, 4, 500).unwrap();
        let buf = ring
            .buf_table_mut()
            .register(0, 0x3000_0000, 8192, true, true)
            .unwrap();
        assert_eq!(buf.cap_epoch, 1);

        // Advance capability epoch to 2 so SQE pinned to epoch 1 fails mid-IO_LINK chain.
        assert_eq!(ring.buf_table_mut().advance_epoch(), 2);
        ring.buf_table_mut()
            .register(1, 0x3000_4000, 4096, true, true)
            .unwrap();

        // Chain: [valid Notify (IO_LINK) -> stale-epoch ReadFixed (IO_LINK) -> valid WriteFixed]
        let chain = [
            SqEntry::new(1, 5, SqOp::Notify, 0, 0, 64, SqFlags::IO_LINK),
            SqEntry::new(
                2,
                5,
                SqOp::ReadFixed,
                0,
                0,
                128,
                SqFlags::IO_LINK | SqFlags::FIXED_BUF,
            )
            .with_cap_epoch(1),
            SqEntry::new(3, 5, SqOp::WriteFixed, 1, 0, 128, SqFlags::FIXED_BUF),
        ];
        assert_eq!(ring.submit_batch(&chain).unwrap(), 3);
        assert_eq!(ring.process_sq(), 3);

        let mut out = [CqEntry::EMPTY; 4];
        assert_eq!(ring.poll_completions(&mut out), 3);
        assert_eq!(out[0].status, CqStatus::Ok);
        assert_eq!(out[1].status, CqStatus::BufEpochMismatch);
        assert_eq!(out[2].status, CqStatus::Cancelled);
        assert_eq!(ring.telemetry().linked_cancellations, 1);

        // Async DRAIN barrier: submit 2 normal + 1 DRAIN + 1 trailing.
        let drain_batch = [
            SqEntry::new(10, 5, SqOp::Notify, 0, 0, 32, SqFlags::NONE),
            SqEntry::new(11, 5, SqOp::Notify, 0, 0, 32, SqFlags::NONE),
            SqEntry::new(12, 5, SqOp::Notify, 0, 0, 32, SqFlags::DRAIN),
            SqEntry::new(13, 5, SqOp::Notify, 0, 0, 32, SqFlags::NONE),
        ];
        ring.submit_batch(&drain_batch).unwrap();
        assert_eq!(ring.dispatch_sq_async(), 2, "DRAIN must wait for prior ops");
        assert_eq!(ring.in_flight_count(), 2);

        ring.complete_in_flight(10, CqStatus::Ok, 32).unwrap();
        ring.complete_in_flight(11, CqStatus::Ok, 32).unwrap();
        assert_eq!(ring.dispatch_sq_async(), 1, "only DRAIN op may run alone");
        ring.complete_in_flight(12, CqStatus::Ok, 32).unwrap();
        assert_eq!(ring.dispatch_sq_async(), 1, "trailing op runs after DRAIN");
        ring.complete_in_flight(13, CqStatus::Ok, 32).unwrap();

        // Drain the 4 CQEs, then trigger lossless CQ overflow with 6 completions on a 4-slot CQ.
        assert_eq!(ring.poll_completions(&mut out), 4);
        let burst = [
            SqEntry::new(20, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(21, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(22, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(23, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(24, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(25, 5, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
        ];
        ring.submit_batch(&burst).unwrap();
        assert_eq!(ring.process_sq(), 6);
        assert_eq!(ring.cq_overflow_count(), 2);
        assert_eq!(ring.overflow_backlog_len(), 2);

        let mut overflow_out = [CqEntry::EMPTY; 6];
        assert_eq!(ring.poll_completions(&mut overflow_out), 6);
        assert_eq!(overflow_out[4].user_data, 24);
        assert!(overflow_out[4]
            .flags
            .contains(CqFlags::FROM_OVERFLOW_BACKLOG));
        assert_eq!(overflow_out[5].user_data, 25);

        // SQPoll idle timeout -> IdleSleep + NEEDS_WAKEUP -> auto-wakeup on next batch.
        assert_eq!(ring.tick_sqpoll(600).unwrap(), SqPollState::IdleSleep);
        assert!(ring.needs_wakeup());
        ring.submit_batch(&[SqEntry::new(30, 5, SqOp::Notify, 0, 0, 8, SqFlags::NONE)])
            .unwrap();
        assert_eq!(ring.sqpoll_state(), SqPollState::ActivePolling);
        assert!(!ring.needs_wakeup());
        assert_eq!(ring.telemetry().sqpoll_wakeups, 1);
    }

    // =========================================================================
    // Scenario 5: DMA Quiesce Hotswap + ZcSplicePipe Disconnect / Quarantine Recovery
    // =========================================================================
    #[test]
    fn e2e_05_dma_quiesce_hotswap_and_zc_splice_consumer_disconnect_recovery() {
        let mut poll_ctrl = AdaptivePollController::new(AdaptivePollConfig::nic_default()).unwrap();
        let mut dma = DmaQueuePair::new(DmaQueueConfig {
            queue_id: 2,
            kind: QueueKind::NicRx,
            capacity: 16,
            doorbell_batch_threshold: 4,
            sgl_policy: SglValidationPolicy::nic_zero_copy(true),
        })
        .unwrap();

        let sgl1 = ScatterGatherList::from_slice(&[SglSegment::new(
            0x6000_0000,
            1500,
            SGL_FLAG_WRITABLE | SGL_FLAG_LAST,
        )])
        .unwrap();
        let sgl2 = ScatterGatherList::from_slice(&[SglSegment::new(
            0x6000_2000,
            1500,
            SGL_FLAG_WRITABLE | SGL_FLAG_LAST,
        )])
        .unwrap();

        // Submit 2 (below batch threshold 4 -> pending_doorbell == 2).
        dma.submit(1, &sgl1, DmaDirection::DeviceToHost, 10).unwrap();
        dma.submit(2, &sgl2, DmaDirection::DeviceToHost, 20).unwrap();
        assert_eq!(dma.pending_doorbell(), 2);

        // Escalate poll controller directly to BusyPoll (nic_default allows direct burst jump).
        let burst_dec = dma.adapt_polling(&mut poll_ctrl, 128, 0, 250);
        assert_eq!(burst_dec.mode, PollMode::BusyPoll);

        // Initiate hotswap quiesce: flushes pending doorbell and blocks new submits.
        let q_status = dma.begin_quiesce();
        assert_eq!(q_status.state, QueueState::Quiescing);
        assert_eq!(q_status.inflight_remaining, 2);
        assert!(q_status.flushed_doorbell);
        assert_eq!(
            dma.submit(3, &sgl1, DmaDirection::DeviceToHost, 30),
            Err(DmaQueueError::QueueQuiescing)
        );

        // Drain in-flight completions -> auto-transitions to Quiesced.
        dma.complete(DmaCompletion {
            tag: 1,
            status: 0,
            bytes_transferred: 1500,
            completed_at_us: 40,
        })
        .unwrap();
        dma.complete(DmaCompletion {
            tag: 2,
            status: 0,
            bytes_transferred: 1500,
            completed_at_us: 50,
        })
        .unwrap();
        assert!(dma.is_quiesced());

        // Quiesced queue forces poll controller back to IrqSleep with IRQ re-arm.
        let q_dec = dma.adapt_polling(&mut poll_ctrl, 128, 0, 10);
        assert_eq!(q_dec.mode, PollMode::IrqSleep);
        assert!(q_dec.irq_armed);
        assert!(q_dec.rearm_irq_now);

        dma.resume_after_hotswap().expect("resume after hotswap");
        assert_eq!(dma.state(), QueueState::Active);

        // ZcSplicePipe disconnect recovery: both ReturnToSource and QuarantineZeroed leak 0 frames.
        let pd_src = SplicePdId::new(100);
        let pd_dst_a = SplicePdId::new(200);
        let pd_dst_b = SplicePdId::new(201);
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();
        let f1 = PhysPageFrame::from_pfn(500);
        let f2 = PhysPageFrame::from_pfn(501);
        let f3 = PhysPageFrame::from_pfn(502);
        table.register_frame(f1, pd_src, PagePerm::ReadWrite).unwrap();
        table.register_frame(f2, pd_src, PagePerm::ReadWrite).unwrap();
        table.register_frame(f3, pd_src, PagePerm::ReadWrite).unwrap();

        let mut pipe_a: ZcSplicePipe<8> = ZcSplicePipe::new(pd_src, pd_dst_a).unwrap();
        pipe_a
            .splice_pages(
                &mut table,
                pd_src,
                pd_dst_a,
                &[SpliceFrameReq::full_page(f1), SpliceFrameReq::full_page(f2)],
            )
            .unwrap();
        let rep_a = pipe_a
            .disconnect_consumer(&mut table, RevokePolicy::ReturnToSource)
            .unwrap();
        assert_eq!(rep_a.frames_reclaimed, 2);
        assert_eq!(rep_a.frames_returned_to_src, 2);
        assert_eq!(pipe_a.state(), PipeState::ConsumerDisconnected);
        assert_eq!(table.get(f1).unwrap().owner_pd, pd_src);
        assert_eq!(table.get(f1).unwrap().perm, PagePerm::ReadWrite);

        let mut pipe_b: ZcSplicePipe<8> = ZcSplicePipe::new(pd_src, pd_dst_b).unwrap();
        pipe_b
            .splice_pages(&mut table, pd_src, pd_dst_b, &[SpliceFrameReq::full_page(f3)])
            .unwrap();
        let rep_b = pipe_b
            .abort_splice(&mut table, RevokePolicy::QuarantineZeroed)
            .unwrap();
        assert_eq!(rep_b.frames_reclaimed, 1);
        assert_eq!(rep_b.frames_quarantined, 1);
        assert_eq!(pipe_b.state(), PipeState::Aborted);
        let q_entry = table.get(f3).unwrap();
        assert_eq!(q_entry.owner_pd, KERNEL_QUARANTINE_PD);
        assert_eq!(q_entry.perm, PagePerm::ReadOnly);
        assert!(q_entry.quarantined && q_entry.zeroed);
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
        table.verify_exclusive_rw_invariant().unwrap();
    }

    // =========================================================================
    // Scenario 6: 16-Core Capability Lifecycle, ABA Safety & IPC Revocation
    // (PerCoreSlabPool + DirectSwitchEngine)
    // =========================================================================
    #[test]
    fn e2e_06_multicore_slab_cap_lifecycle_aba_and_direct_switch_revocation() {
        // 1. 16-core PerCoreSlabPool: local fast allocs, cross-core frees, ABA protection.
        let cfg = PoolConfig {
            num_cores: 16,
            total_slots: 512,
            initial_local_slots: 16,
            magazine_capacity: 32,
            refill_batch: 8,
            remote_inbox_capacity: 32,
            lookup_cache_size: 64,
        };
        let mut pool = PerCoreSlabPool::new(cfg).unwrap();

        let mut handles = [[crate::per_core_slab_cap::CapHandle::new(0, 0, 0); 8]; 16];
        for core in 0..16usize {
            for k in 0..8usize {
                let obj_id = ((core as u64) << 16) | (k as u64);
                let h = pool
                    .alloc(core, CapPayload::new(obj_id, obj_id ^ 0xA5A5, 0xF, 1, core as u32))
                    .unwrap();
                assert_eq!(h.home_core, core as u8);
                // Warm lookup cache on a remote core too to prove cross-core invalidation.
                let remote = (core + 1) % 16;
                assert_eq!(pool.lookup(remote, h).unwrap().object_id, obj_id);
                handles[core][k] = h;
            }
            // All 8 allocs satisfied from local magazine with zero central locks.
            assert_eq!(pool.core_telemetry(core).unwrap().central_lock_acquisitions, 0);
        }

        // Cross-core revoke: core (c + 1) % 16 frees handles allocated on core c.
        for core in 0..16usize {
            let revoker = (core + 1) % 16;
            for k in 0..8usize {
                let stale = handles[core][k];
                let outcome = pool.revoke(revoker, stale).unwrap();
                assert_eq!(
                    outcome,
                    FreeOutcome::RemoteQueued {
                        target_core: core as u8
                    }
                );
                // Immediate use-after-revoke refusal on both revoker and home core.
                assert_eq!(pool.lookup(revoker, stale), Err(SlabError::NotAllocated));
                assert_eq!(pool.lookup(core, stale), Err(SlabError::NotAllocated));
                // Double-free refused.
                assert_eq!(pool.free(revoker, stale), Err(SlabError::DoubleFree));
            }
        }

        // Each home core drains its remote inbox and reallocates: new handles have bumped generation.
        for core in 0..16usize {
            let drained = pool.drain_remote_frees(core).unwrap();
            assert_eq!(drained.drained_total, 8);
            assert_eq!(drained.moved_to_local, 8);

            // Reallocate 8 slots and prove stale handles from generation 1 are rejected with GenerationMismatch
            // or NotAllocated (never resolving the new payload).
            for k in 0..8usize {
                let fresh = pool
                    .alloc(core, CapPayload::new(0xBEEF_0000 + k as u64, 99, 0x1, 2, 7))
                    .unwrap();
                let stale = handles[core][k];
                if fresh.slot_id == stale.slot_id {
                    assert_eq!(fresh.generation, stale.generation + 1);
                    assert_eq!(
                        pool.lookup(core, stale),
                        Err(SlabError::GenerationMismatch {
                            expected: fresh.generation,
                            actual: stale.generation,
                        })
                    );
                }
            }
        }
        assert!(pool.capacity_summary().accounting_consistent());

        // Verify permanent retirement at u32::MAX prevents generation wrap-around ABA.
        let retire_h = pool
            .alloc(0, CapPayload::new(0xDEAD, 1, 1, 1, 1))
            .unwrap();
        let slot_id = retire_h.slot_id;
        pool.free(0, retire_h).unwrap();
        pool.fast_forward_generation(slot_id, RETIRED_GENERATION - 1)
            .unwrap();
        let near_max_h = pool
            .alloc(0, CapPayload::new(0xDEAD, 2, 1, 1, 1))
            .unwrap();
        assert_eq!(near_max_h.slot_id, slot_id);
        assert_eq!(near_max_h.generation, RETIRED_GENERATION - 1);
        assert_eq!(
            pool.revoke(0, near_max_h).unwrap(),
            FreeOutcome::Retired { slot_id }
        );
        assert_eq!(pool.slot_info(slot_id).unwrap().0, SlotState::Retired);
        assert_eq!(pool.lookup(0, near_max_h), Err(SlabError::SlotRetired));
        assert!(pool.capacity_summary().accounting_consistent());

        // 2. Coordinate revocation with DirectSwitchEngine: in-flight ReplyCap + stale endpoint gen.
        let mut ipc = DirectSwitchEngine::new();
        let pd_cli = ipc.create_pd(201);
        let pd_srv = ipc.create_pd(202);
        let srv = ipc
            .create_thread(pd_srv, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        let ep = ipc.create_endpoint(8, true).unwrap();
        ipc.server_enter_recv(srv, ep).unwrap();

        let cli = ipc
            .create_thread(pd_cli, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        let cap1 = ipc.mint_cap(pd_cli, ep, CapRights::CALL, 0x1111).unwrap();
        let cap2 = ipc.mint_cap(pd_cli, ep, CapRights::CALL, 0x2222).unwrap();

        let reply_cap = match ipc.call_reply_direct(cap1, [1, 2, 3, 4, 5, 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            other => panic!("expected DirectSwitch, got {other:?}"),
        };

        // Revoke cap1 while server holds the in-flight ReplyCap -> invalidates ReplyCap & wakes caller.
        let rev_rep = ipc.revoke_cap(cap1).unwrap();
        assert_eq!(rev_rep.invalidated_reply_caps, 1);
        assert_eq!(
            ipc.reply_recv_direct(reply_cap, [0; 6], ep),
            Err(IpcError::ReplyCapRevoked)
        );
        assert_eq!(ipc.thread(cli).unwrap().state, ThreadState::Ready);

        // Bump endpoint generation -> cap2 is now stale in O(1).
        ipc.revoke_endpoint_generation(ep).unwrap();
        ipc.set_current_thread(cli).unwrap();
        assert_eq!(
            ipc.call_reply_direct(cap2, [0; 6], None),
            Err(IpcError::StaleCapGeneration {
                cap: cap2,
                cap_gen: 1,
                endpoint_gen: 2,
            })
        );
        ipc.verify_invariants().unwrap();
    }

    // =========================================================================
    // Scenario 7: 64-Core TLB Shootdown Full-ASID Promotion & 12-Bit PCID Bounds
    // =========================================================================
    #[test]
    fn e2e_07_tlb_shootdown_64_core_promotion_and_pcid12_bounds() {
        let mut tlb = TlbShootdownBatcher::new(64, 32, AsidWidth::Pcid12).unwrap();
        assert_eq!(tlb.core_mask_all(), u64::MAX);

        // 12-bit PCID boundary check: 4095 valid, 4096 rejected.
        let max_pcid = AsidId::new_pcid(4095).expect("max 12-bit PCID");
        assert_eq!(
            AsidId::new_pcid(4096),
            Err(ShootdownError::PcidOutOfRange { id: 4096 })
        );

        tlb.set_core_state(0, CoreState::Active, Some(max_pcid))
            .unwrap();
        tlb.set_core_state(63, CoreState::Active, Some(max_pcid))
            .unwrap();
        tlb.set_core_state(32, CoreState::IdleLazy, Some(max_pcid))
            .unwrap();

        // Validation refusals: unaligned address & u64 overflow.
        assert_eq!(
            tlb.queue_page_invalidate(max_pcid, 0x1001, 1),
            Err(ShootdownError::UnalignedAddress { vaddr: 0x1001 })
        );
        assert_eq!(
            tlb.queue_page_invalidate(max_pcid, u64::MAX - 4095, 2),
            Err(ShootdownError::AddressOverflow {
                vaddr: u64::MAX - 4095,
                page_count: 2,
            })
        );

        // Queue 33 pages (> 32 threshold) -> promotes to FullAsidFlush.
        tlb.queue_page_invalidate(max_pcid, 0x0001_0000, 16)
            .unwrap();
        tlb.queue_page_invalidate(max_pcid, 0x0002_0000, 17)
            .unwrap();
        let committed = tlb.commit_shootdown(0).unwrap();
        assert_eq!(committed.op, ShootdownOp::FullAsidFlush);
        assert_eq!(committed.target_ipi_mask, 1u64 << 63);
        assert_eq!(committed.lazy_deferred_mask, 1u64 << 32);
        assert_eq!(tlb.telemetry().full_asid_promotions, 1);

        // Cannot commit another batch while core 63 has not acked.
        tlb.queue_page_invalidate(max_pcid, 0x0004_0000, 1).unwrap();
        assert_eq!(
            tlb.commit_shootdown(0),
            Err(ShootdownError::ShootdownInFlight {
                pending_ack_mask: 1u64 << 63
            })
        );

        assert_eq!(tlb.ack_shootdown(63).unwrap(), AckStatus::BarrierComplete);
        assert_eq!(
            tlb.on_core_wake(32, max_pcid).unwrap(),
            LocalFlushAction::FlushAsid(max_pcid)
        );
    }

    // =========================================================================
    // Scenario 8: Security Refusal — RT Admission > 80% Rejected & Budget Overrun
    // =========================================================================
    #[test]
    fn e2e_08_security_refusal_rt_admission_over_80_percent_and_budget_overrun() {
        let single_pcore = [CoreDescriptor {
            core_id: 0,
            kind: CoreKind::Performance,
            max_freq_mhz: 5_000,
            thermal_throttled: false,
            online: true,
        }];
        let mut sched = PeCoreScheduler::from_topology(&single_pcore).unwrap();

        // Admit 500 permille + 300 permille = 800 permille (exact 80% ceiling allowed).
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

        // Any additional RT task pushing utilization > 800 permille MUST be refused.
        assert_eq!(
            sched.admit_task(
                3,
                SchedClass::HardRealtime {
                    period_us: 1_000,
                    runtime_us: 10,
                    deadline_us: 1_000,
                },
                AFFINITY_ANY,
                0,
            ),
            Err(SchedError::RtAdmissionRejected)
        );
        assert_eq!(sched.task_count(), 2);

        // Non-RT InteractiveUi task is still admitted because 20% headroom is preserved.
        assert_eq!(
            sched
                .admit_task(4, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
                .unwrap(),
            0
        );

        // RtDeadlineGuard: overrun throttles misbehaving RT task so normal work runs, then replenishes.
        let mut guard = RtDeadlineGuard::new();
        let rt_bad = TaskId(1);
        let ui_good = TaskId(4);
        guard
            .register_rt_task(rt_bad, 90, RtBudget::new(4_000, 1_000, 4_000).unwrap(), 0)
            .unwrap();
        guard.register_normal_task(ui_good, 50).unwrap();

        assert_eq!(
            guard.charge_runtime(rt_bad, 1_200, 1_250).unwrap(),
            BudgetStatus::Overrun { overrun_us: 250 }
        );
        assert!(guard.budget_state(rt_bad).unwrap().is_throttled());
        assert_eq!(guard.budget_state(rt_bad).unwrap().budget_overruns(), 1);
        assert_eq!(
            guard.next_runnable_task(1_300),
            Some(ui_good),
            "throttled RT task must not preempt runnable tasks until replenishment"
        );

        // At next period boundary (4_000 us), RT task replenishes and unthrottles.
        assert_eq!(guard.next_runnable_task(4_000), Some(rt_bad));
        assert!(!guard.budget_state(rt_bad).unwrap().is_throttled());
    }

    // =========================================================================
    // Scenario 9: Security Refusal — Deadlock Cycles Rejected Before Blocking
    // =========================================================================
    #[test]
    fn e2e_09_security_refusal_deadlock_cycle_rejected_before_blocking() {
        let mut guard = RtDeadlineGuard::new();
        let t1 = TaskId(1);
        let t2 = TaskId(2);
        let t3 = TaskId(3);
        let l1 = LockId(10);
        let l2 = LockId(20);
        let l3 = LockId(30);

        guard.register_normal_task(t1, 80).unwrap();
        guard.register_normal_task(t2, 60).unwrap();
        guard.register_normal_task(t3, 40).unwrap();
        guard.register_lock(l1).unwrap();
        guard.register_lock(l2).unwrap();
        guard.register_lock(l3).unwrap();

        // Each task acquires its own lock.
        assert_eq!(guard.try_lock(t1, l1), Ok(LockOutcome::Acquired));
        assert_eq!(guard.try_lock(t2, l2), Ok(LockOutcome::Acquired));
        assert_eq!(guard.try_lock(t3, l3), Ok(LockOutcome::Acquired));

        // 1. Self-deadlock T1 -> L1 -> T1 refused before blocking.
        assert_eq!(guard.try_lock(t1, l1), Err(LockError::DeadlockCycleDetected));
        assert_eq!(guard.pi_table().blocked_on(t1), None);

        // 2. Build chain T1 -> L2 -> T2 -> L3 -> T3.
        assert!(matches!(
            guard.try_lock(t1, l2),
            Ok(LockOutcome::Blocked { .. })
        ));
        assert!(matches!(
            guard.try_lock(t2, l3),
            Ok(LockOutcome::Blocked { .. })
        ));
        assert_eq!(guard.pi_table().effective_priority(t3), Some(80));

        // 3. Closing 3-task cycle T3 -> L1 -> T1 MUST be rejected before mutating T3.
        assert_eq!(guard.try_lock(t3, l1), Err(LockError::DeadlockCycleDetected));
        assert_eq!(guard.pi_table().blocked_on(t3), None);
        assert_eq!(guard.pi_table().effective_priority(t3), Some(80));
        guard
            .verify_invariants()
            .expect("PI graph remains strictly acyclic after cycle refusal");
    }

    // =========================================================================
    // Scenario 10: Security Refusal — Double-Splice & Exclusive-Ownership Violations
    // =========================================================================
    #[test]
    fn e2e_10_security_refusal_double_splice_and_aliasing_violations() {
        let pd_a = SplicePdId::new(1);
        let pd_b = SplicePdId::new(2);
        let pd_c = SplicePdId::new(3);
        let mut table: ZcPageOwnershipTable<16> = ZcPageOwnershipTable::new();

        let f1 = PhysPageFrame::from_pfn(10);
        let f2 = PhysPageFrame::from_pfn(11);
        let f_ro = PhysPageFrame::from_pfn(12);

        table.register_frame(f1, pd_a, PagePerm::ReadWrite).unwrap();
        table.register_frame(f2, pd_a, PagePerm::ReadWrite).unwrap();
        table.register_frame(f_ro, pd_a, PagePerm::ReadOnly).unwrap();

        // Duplicate registration (aliasing across PDs) refused.
        assert_eq!(
            table.register_frame(f1, pd_b, PagePerm::ReadWrite),
            Err(SpliceError::FrameAlreadyRegistered(f1))
        );

        let mut pipe_ab: ZcSplicePipe<8> = ZcSplicePipe::new(pd_a, pd_b).unwrap();
        let mut pipe_ac: ZcSplicePipe<8> = ZcSplicePipe::new(pd_a, pd_c).unwrap();

        // Intra-batch duplicate frame refused atomically (neither f1 nor f2 mutated).
        assert_eq!(
            pipe_ab.splice_pages(
                &mut table,
                pd_a,
                pd_b,
                &[SpliceFrameReq::full_page(f1), SpliceFrameReq::full_page(f1)],
            ),
            Err(SpliceError::DuplicateFrameInBatch(f1))
        );
        assert_eq!(table.get(f1).unwrap().perm, PagePerm::ReadWrite);

        // ReadOnly frame cannot be spliced as writable page flip.
        assert_eq!(
            pipe_ab.splice_pages(&mut table, pd_a, pd_b, &[SpliceFrameReq::full_page(f_ro)]),
            Err(SpliceError::InvalidPermission {
                frame: f_ro,
                perm: PagePerm::ReadOnly,
            })
        );

        // Splice f1 into pipe_ab, then attempt double-splice of f1 into pipe_ac -> refused.
        assert_eq!(
            pipe_ab
                .splice_pages(&mut table, pd_a, pd_b, &[SpliceFrameReq::full_page(f1)])
                .unwrap(),
            1
        );
        assert_eq!(
            pipe_ac.splice_pages(&mut table, pd_a, pd_c, &[SpliceFrameReq::full_page(f1)]),
            Err(SpliceError::FrameAlreadyInTransit(f1))
        );

        // Accept f1 in pd_b -> pd_a is no longer owner and cannot splice f1 again.
        pipe_ab.accept_splice(&mut table, pd_b).unwrap();
        assert_eq!(
            pipe_ab.splice_pages(&mut table, pd_a, pd_b, &[SpliceFrameReq::full_page(f1)]),
            Err(SpliceError::NotFrameOwner(f1))
        );

        // Quarantined frame cannot be spliced.
        pipe_ac
            .splice_pages(&mut table, pd_a, pd_c, &[SpliceFrameReq::full_page(f2)])
            .unwrap();
        pipe_ac
            .abort_splice(&mut table, RevokePolicy::QuarantineZeroed)
            .unwrap();
        assert_eq!(
            pipe_ab.splice_pages(&mut table, pd_a, pd_b, &[SpliceFrameReq::full_page(f2)]),
            Err(SpliceError::FrameQuarantined(f2))
        );
        assert_eq!(pipe_ab.telemetry().bytes_copied, 0);
        table.verify_exclusive_rw_invariant().unwrap();
    }

    // =========================================================================
    // Scenario 11: Security Refusal — Writable SGL Overlap & Malformed DMA Descriptors
    // =========================================================================
    #[test]
    fn e2e_11_security_refusal_writable_sgl_overlap_and_dma_malformed_descriptors() {
        let mut dma = DmaQueuePair::new(DmaQueueConfig {
            queue_id: 3,
            kind: QueueKind::NvmeIo,
            capacity: 16,
            doorbell_batch_threshold: 4,
            sgl_policy: SglValidationPolicy::nvme_page_aligned(false),
        })
        .unwrap();

        // Overlapping physical segments: [0x8000_0000, 0x8000_2000) and [0x8000_1000, 0x8000_3000).
        let overlapping = ScatterGatherList::from_slice(&[
            SglSegment::new(0x8000_0000, 8192, SGL_FLAG_NONE),
            SglSegment::new(0x8000_1000, 8192, SGL_FLAG_LAST),
        ])
        .unwrap();

        // DeviceToHost (writable DMA target) MUST refuse overlapping physical segments.
        assert_eq!(
            dma.submit(1, &overlapping, DmaDirection::DeviceToHost, 100),
            Err(DmaQueueError::InvalidSgl(SglError::WritableOverlap {
                first_index: 0,
                second_index: 1,
            }))
        );

        // Explicit SGL_FLAG_WRITABLE on HostToDevice also refuses overlap.
        let explicit_writable = ScatterGatherList::from_slice(&[
            SglSegment::new(0x8000_0000, 8192, SGL_FLAG_WRITABLE),
            SglSegment::new(0x8000_1000, 8192, SGL_FLAG_LAST),
        ])
        .unwrap();
        assert_eq!(
            dma.submit(2, &explicit_writable, DmaDirection::HostToDevice, 110),
            Err(DmaQueueError::InvalidSgl(SglError::WritableOverlap {
                first_index: 0,
                second_index: 1,
            }))
        );

        // Read-only HostToDevice scatter-gather overlap is permitted.
        assert!(dma
            .submit(3, &overlapping, DmaDirection::HostToDevice, 120)
            .is_ok());
        // Duplicate in-flight tag refused.
        assert_eq!(
            dma.submit(3, &overlapping, DmaDirection::HostToDevice, 125),
            Err(DmaQueueError::DuplicateTag { tag: 3 })
        );

        // Malformed SGL refusals: null phys_addr, unaligned page, address overflow, premature LAST.
        let null_sgl =
            ScatterGatherList::from_slice(&[SglSegment::new(0, 4096, SGL_FLAG_LAST)]).unwrap();
        assert_eq!(
            dma.submit(4, &null_sgl, DmaDirection::DeviceToHost, 130),
            Err(DmaQueueError::InvalidSgl(SglError::ZeroPhysAddr {
                index: 0
            }))
        );

        let unaligned_sgl =
            ScatterGatherList::from_slice(&[SglSegment::new(0x9000_0080, 4096, SGL_FLAG_LAST)])
                .unwrap();
        assert_eq!(
            dma.submit(5, &unaligned_sgl, DmaDirection::DeviceToHost, 140),
            Err(DmaQueueError::InvalidSgl(SglError::UnalignedPhysAddr {
                index: 0,
                phys_addr: 0x9000_0080,
                required_align: 4096,
            }))
        );

        let overflow_sgl = ScatterGatherList::from_slice(&[SglSegment::new(
            u64::MAX - 4095,
            8192,
            SGL_FLAG_LAST,
        )])
        .unwrap();
        assert_eq!(
            dma.submit(6, &overflow_sgl, DmaDirection::DeviceToHost, 150),
            Err(DmaQueueError::InvalidSgl(SglError::AddressOverflow {
                index: 0,
                phys_addr: u64::MAX - 4095,
                len: 8192,
            }))
        );

        let bad_last_sgl = ScatterGatherList::from_slice(&[
            SglSegment::new(0x9000_0000, 4096, SGL_FLAG_LAST),
            SglSegment::new(0x9000_1000, 4096, SGL_FLAG_LAST),
        ])
        .unwrap();
        assert_eq!(
            dma.submit(7, &bad_last_sgl, DmaDirection::DeviceToHost, 160),
            Err(DmaQueueError::InvalidSgl(SglError::InvalidLastFlag {
                index: 0
            }))
        );
    }

    // =========================================================================
    // Scenario 12: Security Refusal — One-Shot ReplyCap Replay, Forgery & Cap Denials
    // =========================================================================
    #[test]
    fn e2e_12_security_refusal_one_shot_reply_cap_replay_forgery_and_cap_denials() {
        let mut ipc = DirectSwitchEngine::new();
        let pd_cli = ipc.create_pd(301);
        let pd_srv = ipc.create_pd(302);
        let pd_attacker = ipc.create_pd(303);

        let srv = ipc
            .create_thread(pd_srv, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        let ep = ipc.create_endpoint(8, false).unwrap();
        ipc.server_enter_recv(srv, ep).unwrap();

        let cli = ipc
            .create_thread(pd_cli, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        let attacker = ipc
            .create_thread(pd_attacker, IpcCoreId(0), ThreadState::Ready)
            .unwrap();

        let cap_call = ipc.mint_cap(pd_cli, ep, CapRights::CALL, 0xABCD).unwrap();
        let cap_send_only = ipc.mint_cap(pd_cli, ep, CapRights::SEND, 0x1234).unwrap();

        // Missing CALL right refused.
        assert_eq!(
            ipc.call_reply_direct(cap_send_only, [0; 6], None),
            Err(IpcError::InsufficientRights {
                required: CapRights::CALL,
                actual: CapRights::SEND,
            })
        );

        // Missing GRANT_CAP right when attempting capability delegation refused.
        assert_eq!(
            ipc.call_reply_direct(cap_call, [0; 6], Some(cap_send_only)),
            Err(IpcError::InsufficientRights {
                required: CapRights::CALL.union(CapRights::GRANT_CAP),
                actual: CapRights::CALL,
            })
        );

        // Cross-PD capability theft refused.
        ipc.set_current_thread(attacker).unwrap();
        assert_eq!(
            ipc.call_reply_direct(cap_call, [0; 6], None),
            Err(IpcError::CapOwnershipMismatch {
                cap: cap_call,
                owner_pd: pd_cli,
                caller_pd: pd_attacker,
            })
        );

        // Legitimate call mints a one-shot ReplyCap.
        ipc.set_current_thread(cli).unwrap();
        let reply_cap = match ipc.call_reply_direct(cap_call, [9; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            other => panic!("expected DirectSwitch, got {other:?}"),
        };

        // Forged ReplyCap token refused before consuming the real one.
        let forged = ReplyCap {
            token: reply_cap.token ^ 0xFFFF,
            ..reply_cap
        };
        assert_eq!(
            ipc.reply_recv_direct(forged, [0; 6], ep),
            Err(IpcError::InvalidReplyCap)
        );

        // First legitimate reply consumes the one-shot ReplyCap.
        assert!(matches!(
            ipc.reply_recv_direct(reply_cap, [42; 6], ep).unwrap(),
            ReplyRecvOutcome::DirectSwitchToCaller { .. }
        ));

        // Second call puts server back in Running so it can attempt to replay the consumed ReplyCap.
        let _second_reply_cap = match ipc.call_reply_direct(cap_call, [10; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            other => panic!("expected DirectSwitch, got {other:?}"),
        };
        assert_eq!(
            ipc.reply_recv_direct(reply_cap, [99; 6], ep),
            Err(IpcError::InvalidReplyCap)
        );

        // Also test direct replay when caller's reply slot is still marked consumed (no second call).
        assert!(matches!(
            ipc.reply_recv_direct(_second_reply_cap, [77; 6], ep)
                .unwrap(),
            ReplyRecvOutcome::DirectSwitchToCaller { .. }
        ));
        // Park cli on a second endpoint or switch server to Ready/Running via a helper to test exact
        // ReplyCapAlreadyConsumed error when slot.consumed == true.
        let ep2 = ipc.create_endpoint(4, false).unwrap();
        let cap_ep2 = ipc.mint_cap(pd_cli, ep2, CapRights::CALL, 0x5555).unwrap();
        let srv2 = ipc
            .create_thread(pd_srv, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        ipc.server_enter_recv(srv2, ep2).unwrap();
        ipc.set_current_thread(cli).unwrap();
        let rc2 = match ipc.call_reply_direct(cap_ep2, [1; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            other => panic!("expected DirectSwitch, got {other:?}"),
        };
        assert!(matches!(
            ipc.reply_recv_direct(rc2, [2; 6], ep2).unwrap(),
            ReplyRecvOutcome::DirectSwitchToCaller { .. }
        ));
        // Force server2 into Running without minting a new reply slot on cli by using another caller
        // on ep2: cli's reply_slot still holds rc2 with consumed == true!
        let cli2 = ipc
            .create_thread(pd_attacker, IpcCoreId(0), ThreadState::Running)
            .unwrap();
        let cap_atk_ep2 = ipc
            .mint_cap(pd_attacker, ep2, CapRights::CALL, 0x6666)
            .unwrap();
        let rc_atk = match ipc.call_reply_direct(cap_atk_ep2, [3; 6], None).unwrap() {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            other => panic!("expected DirectSwitch, got {other:?}"),
        };
        // Server2 attempts to replay rc2 against cli -> ReplyCapAlreadyConsumed!
        assert_eq!(
            ipc.reply_recv_direct(rc2, [0xBAD; 6], ep2),
            Err(IpcError::ReplyCapAlreadyConsumed)
        );
        // Cleanly complete rc_atk.
        assert!(matches!(
            ipc.reply_recv_direct(rc_atk, [4; 6], ep2).unwrap(),
            ReplyRecvOutcome::DirectSwitchToCaller { caller, .. } if caller == cli2
        ));
        assert!(ipc.telemetry().reply_cap_rejections >= 3);
        assert!(ipc.telemetry().cap_denials >= 3);
        ipc.verify_invariants().unwrap();
    }
}
