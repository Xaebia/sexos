// SPDX-License-Identifier: GPL-3.0-only
//! Standalone deterministic Rust invariant/property test suite for `crates/sex-ipc-fast`.
//!
//! NOTE: This is a deterministic Rust invariant and property-testing suite (not an
//! interactive theorem-prover or SMT proof). It directly includes
//! `crates/sex-ipc-fast/src/lib.rs` and exercises all 9 high-performance microkernel
//! IPC, scheduling, slab, DMA, zero-copy splice, TLB shootdown, RT priority-inheritance,
//! and capability-membrane primitives under deterministic property sweeps and edge-case
//! adversarial scenarios.

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../crates/sex-ipc-fast/src/lib.rs"]
mod sex_ipc_fast;

#[cfg(test)]
mod ipc_fast_invariants {
    use crate::sex_ipc_fast::adaptive_poll_dma::{
        AdaptivePollConfig, AdaptivePollController, PollMode, PollTelemetrySample,
        ScatterGatherList, SglError, SglSegment, SglValidationPolicy, SGL_FLAG_NONE,
        SGL_FLAG_WRITABLE,
    };
    use crate::sex_ipc_fast::capability_membrane::{
        MembraneError, MembraneId, MembraneRegistry, ObjectId, MAX_MEMBRANES, MAX_MEMBRANE_DEPTH,
        RIGHT_ALL, RIGHT_EXEC, RIGHT_GRANT, RIGHT_MAP, RIGHT_READ, RIGHT_RECV, RIGHT_REVOKE,
        RIGHT_SEND, RIGHT_WRITE,
    };
    use crate::sex_ipc_fast::direct_switch_ipc::{
        CallOutcome, CapRights, CoreId, DirectSwitchEngine, IpcError, ReplyCap, ReplyRecvOutcome,
        ServerRecvOutcome, ThreadState,
    };
    use crate::sex_ipc_fast::io_uring_ipc_ring::{
        CqEntry, CqStatus, IoUringIpcEngine, SqEntry, SqFlags, SqOp,
    };
    use crate::sex_ipc_fast::pe_core_scheduler::{
        CoreDescriptor, CoreKind, PeCoreScheduler, SchedClass, SchedError, AFFINITY_ANY,
        MAX_RT_UTIL_PERMILLE,
    };
    use crate::sex_ipc_fast::per_core_slab_cap::{
        CapPayload, FreeOutcome, PerCoreSlabPool, PoolConfig, SlabError, SlotState,
        RETIRED_GENERATION,
    };
    use crate::sex_ipc_fast::rt_deadline_guard::{
        BudgetStatus, LockError, LockId, LockOutcome, PriorityInheritanceTable, RtBudget,
        RtDeadlineGuard, TaskId,
    };
    use crate::sex_ipc_fast::tlb_shootdown_batch::{
        AckStatus, AsidId, AsidWidth, CoreState, LocalFlushAction, ShootdownOp,
        TlbShootdownBatcher, PAGE_SIZE,
    };
    use crate::sex_ipc_fast::zc_pipe_splice::{
        PagePerm, PdId as SplicePdId, PhysPageFrame, PipeState, RevokePolicy, SpliceError,
        SpliceFrameReq, ZcPageOwnershipTable, ZcSplicePipe, KERNEL_QUARANTINE_PD, PAGE_SIZE_4K_U32,
    };

    /// Deterministic SplitMix64 PRNG for reproducible property sweeps.
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    // =========================================================================
    // 1-2. Direct-switch synchronous IPC
    // =========================================================================

    #[test]
    fn inv_01_direct_switch_reply_cap_non_replay_and_zero_runqueue_touch() {
        let mut engine = DirectSwitchEngine::new();
        let client_pd = engine.create_pd(10);
        let server_pd = engine.create_pd(20);
        let ep = engine
            .create_endpoint(16, false)
            .expect("create endpoint");

        let server = engine
            .create_thread(server_pd, CoreId(0), ThreadState::Running)
            .expect("create server");
        let client = engine
            .create_thread(client_pd, CoreId(0), ThreadState::Ready)
            .expect("create client");

        let call_cap = engine
            .mint_cap(client_pd, ep, CapRights::CALL, 0xCAFE_BABE)
            .expect("mint CALL cap");

        // Server enters BlockedRecv; client is scheduled from runqueue.
        let recv = engine
            .server_enter_recv(server, ep)
            .expect("server enter recv");
        assert!(matches!(
            recv,
            ServerRecvOutcome::BlockedWaiting {
                next_running: Some(t),
                ..
            } if t == client
        ));
        assert_eq!(engine.runqueue_len(), 0);
        let rq_touches_baseline = engine.telemetry().runqueue_touches;

        let mut consumed_caps: Vec<ReplyCap> = Vec::new();
        for round in 0u64..128 {
            let req = [round, round ^ 0x55, 2, 3, 4, 5];
            let call_out = engine
                .call_reply_direct(call_cap, req, None)
                .expect("fast-path call");
            let reply_cap = match call_out {
                CallOutcome::DirectSwitch {
                    caller,
                    server: srv,
                    badge,
                    payload,
                    reply_cap,
                    ..
                } => {
                    assert_eq!(caller, client);
                    assert_eq!(srv, server);
                    assert_eq!(badge, 0xCAFE_BABE);
                    assert_eq!(payload, req);
                    reply_cap
                }
                other => panic!("expected DirectSwitch fast path, got {other:?}"),
            };

            // Fast-path must never touch global runqueue.
            assert_eq!(engine.runqueue_len(), 0);
            assert_eq!(engine.telemetry().runqueue_touches, rq_touches_baseline);
            engine.verify_invariants().expect("invariants after call");

            // Forged ReplyCap with mutated endpoint_generation must be rejected without consuming valid cap.
            let mut forged = reply_cap;
            forged.endpoint_generation = forged.endpoint_generation.wrapping_add(1);
            assert!(engine
                .reply_recv_direct(forged, [0; 6], ep)
                .is_err());

            // Valid ReplyRecv consumes the one-shot ReplyCap and returns directly to client.
            let resp = [round.wrapping_add(1000), 1, 2, 3, 4, 5];
            let rep_out = engine
                .reply_recv_direct(reply_cap, resp, ep)
                .expect("fast-path reply_recv");
            assert!(matches!(
                rep_out,
                ReplyRecvOutcome::DirectSwitchToCaller {
                    caller,
                    server: srv,
                    payload,
                    server_state: ThreadState::BlockedRecv,
                    ..
                } if caller == client && srv == server && payload == resp
            ));
            assert_eq!(engine.runqueue_len(), 0);
            assert_eq!(engine.telemetry().runqueue_touches, rq_touches_baseline);
            assert_eq!(engine.telemetry().total_slow_path_ops(), 0);
            engine.verify_invariants().expect("invariants after reply");

            consumed_caps.push(reply_cap);

            // Attempt replaying an older consumed ReplyCap on the next round when server runs.
            if round > 0 {
                let stale = consumed_caps[(round as usize) - 1];
                // Make another call so server is Running, then try replaying stale cap.
                let next_call = engine
                    .call_reply_direct(call_cap, [99; 6], None)
                    .expect("call for replay check");
                let live_reply = match next_call {
                    CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
                    other => panic!("expected DirectSwitch, got {other:?}"),
                };
                assert!(
                    engine.reply_recv_direct(stale, [0xDEAD; 6], ep).is_err(),
                    "replayed ReplyCap must be rejected"
                );
                // Finish cleanly with live_reply.
                engine
                    .reply_recv_direct(live_reply, [1; 6], ep)
                    .expect("consume live reply");
                engine.verify_invariants().expect("invariants after replay test");
            }
        }
    }

    #[test]
    fn inv_02_direct_switch_strict_right_and_generation_enforcement() {
        let mut engine = DirectSwitchEngine::new();
        let pd_a = engine.create_pd(1);
        let pd_b = engine.create_pd(2);
        let pd_srv = engine.create_pd(3);
        let ep = engine.create_endpoint(8, true).expect("endpoint");
        let ep2 = engine.create_endpoint(8, true).expect("endpoint 2");

        let server = engine
            .create_thread(pd_srv, CoreId(0), ThreadState::Running)
            .expect("server");
        let client_a = engine
            .create_thread(pd_a, CoreId(0), ThreadState::Ready)
            .expect("client_a");
        let _client_b = engine
            .create_thread(pd_b, CoreId(1), ThreadState::Ready)
            .expect("client_b");

        engine
            .server_enter_recv(server, ep)
            .expect("server wait");
        engine
            .set_current_thread(client_a)
            .expect("switch to client_a");

        // Cap without CALL right must be rejected.
        let send_only = engine
            .mint_cap(pd_a, ep, CapRights::SEND, 1)
            .expect("send_only");
        assert!(matches!(
            engine.call_reply_direct(send_only, [1; 6], None),
            Err(IpcError::InsufficientRights { .. })
        ));

        // Cap owned by pd_b cannot be invoked by client_a (pd_a).
        let wrong_owner = engine
            .mint_cap(pd_b, ep, CapRights::CALL, 2)
            .expect("wrong_owner");
        assert!(matches!(
            engine.call_reply_direct(wrong_owner, [2; 6], None),
            Err(IpcError::CapOwnershipMismatch { .. })
        ));

        // Delegating a cap without GRANT_CAP right must be rejected.
        let call_no_grant = engine
            .mint_cap(pd_a, ep, CapRights::CALL, 3)
            .expect("call_no_grant");
        let delegatee = engine
            .mint_cap(pd_a, ep2, CapRights::SEND, 4)
            .expect("delegatee");
        assert!(matches!(
            engine.call_reply_direct(call_no_grant, [3; 6], Some(delegatee)),
            Err(IpcError::InsufficientRights { .. })
        ));

        // Revoking a capability immediately blocks its use.
        engine.revoke_cap(call_no_grant).expect("revoke cap");
        assert!(matches!(
            engine.call_reply_direct(call_no_grant, [4; 6], None),
            Err(IpcError::CapRevoked(_))
        ));

        // Revoking endpoint generation invalidates all previously minted caps for that endpoint.
        let call_valid = engine
            .mint_cap(pd_a, ep, CapRights::CALL.union(CapRights::GRANT_CAP), 5)
            .expect("call_valid");
        engine
            .revoke_endpoint_generation(ep)
            .expect("bump endpoint gen");
        assert!(matches!(
            engine.call_reply_direct(call_valid, [5; 6], None),
            Err(IpcError::StaleCapGeneration { .. })
        ));

        // Fresh cap minted after generation bump succeeds and can delegate.
        let fresh_cap = engine
            .mint_cap(pd_a, ep, CapRights::CALL.union(CapRights::GRANT_CAP), 6)
            .expect("fresh_cap");
        let out = engine
            .call_reply_direct(fresh_cap, [6; 6], Some(delegatee))
            .expect("fresh cap call");
        let reply_cap = match out {
            CallOutcome::DirectSwitch {
                reply_cap,
                granted_cap,
                ..
            } => {
                assert!(granted_cap.is_some());
                reply_cap
            }
            other => panic!("expected DirectSwitch, got {other:?}"),
        };

        // Revoking endpoint generation while reply_cap is in flight invalidates the reply_cap.
        let report = engine
            .revoke_endpoint_generation(ep)
            .expect("revoke gen with active reply");
        assert_eq!(report.invalidated_reply_caps, 1);
        assert!(engine.reply_recv_direct(reply_cap, [0; 6], ep).is_err());
        engine.verify_invariants().expect("final invariants");
    }

    // =========================================================================
    // 3-4. io_uring async IPC ring
    // =========================================================================

    #[test]
    fn inv_03_io_uring_lossless_cq_overflow_and_u32_wraparound() {
        // Place SQ and CQ cursors just before u32::MAX to force wrap-around across 0.
        let mut engine =
            IoUringIpcEngine::with_initial_cursors(16, 8, 1_000, u32::MAX - 5, u32::MAX - 3)
                .expect("create ring near u32::MAX");

        let mut expected_user_data: Vec<u64> = Vec::new();
        let mut observed_user_data: Vec<u64> = Vec::new();
        let mut next_ud: u64 = 1;

        // Push 40 batches of 12 SQEs each into a CQ of capacity 8, deliberately triggering
        // CQ overflow backlog while crossing u32::MAX -> 0 multiple times.
        for batch_idx in 0..40usize {
            let mut sqes = [SqEntry::EMPTY; 12];
            for slot in &mut sqes {
                *slot = SqEntry::new(next_ud, 1, SqOp::Notify, 0, 0, 64, SqFlags::NONE);
                expected_user_data.push(next_ud);
                next_ud += 1;
            }
            let submitted = engine.submit_batch(&sqes).expect("submit batch");
            assert_eq!(submitted, 12);

            let processed = engine.process_sq();
            assert_eq!(processed, 12);
            if batch_idx == 0 {
                // 12 > CQ capacity 8, so at least 4 entries must be in overflow backlog.
                assert!(engine.cq_overflow_count() >= 4);
                assert_eq!(engine.overflow_backlog_len(), 4);
            }

            // Drain completions in smaller chunks to exercise backlog-to-CQ promotion.
            let mut out = [CqEntry::EMPTY; 5];
            loop {
                let n = engine.poll_completions(&mut out);
                if n == 0 {
                    break;
                }
                for cqe in &out[..n] {
                    assert_eq!(cqe.status, CqStatus::Ok);
                    observed_user_data.push(cqe.user_data);
                }
            }
            assert_eq!(engine.overflow_backlog_len(), 0);
            assert!(engine.cq().is_empty());
        }

        // Verify wrap-around occurred and zero completions were lost or reordered.
        assert!(engine.sq().head() < 1000);
        assert!(engine.cq().head() < 1000);
        assert_eq!(observed_user_data, expected_user_data);
        assert_eq!(engine.telemetry().sq_submitted, expected_user_data.len() as u64);
        assert_eq!(engine.telemetry().cq_completed, expected_user_data.len() as u64);
        assert!(engine.cq_overflow_count() > 0);
    }

    #[test]
    fn inv_04_io_uring_io_link_fail_fast_and_fixed_buf_bounds_epoch() {
        let mut engine = IoUringIpcEngine::new(32, 32, 1_000).expect("create ring");

        // Register fixed buffer 0 (read+write, len=4096) and buffer 1 (read-only, len=1024).
        let buf0 = engine
            .buf_table_mut()
            .register(0, 0x1000_0000, 4096, true, true)
            .expect("reg buf 0");
        let _buf1 = engine
            .buf_table_mut()
            .register(1, 0x2000_0000, 1024, true, false)
            .expect("reg buf 1");
        let epoch0 = buf0.cap_epoch;

        // Chain 1: OK -> Fail (OutOfBounds with u32::MAX overflow) -> Linked (must Cancel) -> Unlinked (must OK)
        let batch1 = [
            SqEntry::new(10, 1, SqOp::ReadFixed, 0, 0, 512, SqFlags::IO_LINK)
                .with_cap_epoch(epoch0),
            SqEntry::new(
                11,
                1,
                SqOp::WriteFixed,
                0,
                u32::MAX - 8,
                64,
                SqFlags::IO_LINK,
            )
            .with_cap_epoch(epoch0),
            SqEntry::new(12, 1, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
            SqEntry::new(13, 1, SqOp::Notify, 0, 0, 16, SqFlags::NONE),
        ];
        engine.submit_batch(&batch1).expect("submit batch1");
        assert_eq!(engine.process_sq(), 4);

        let mut cqes = [CqEntry::EMPTY; 8];
        let n = engine.poll_completions(&mut cqes);
        assert_eq!(n, 4);
        assert_eq!((cqes[0].user_data, cqes[0].status), (10, CqStatus::Ok));
        assert_eq!(
            (cqes[1].user_data, cqes[1].status),
            (11, CqStatus::BufOutOfBounds)
        );
        assert_eq!(
            (cqes[2].user_data, cqes[2].status),
            (12, CqStatus::Cancelled)
        );
        assert_eq!((cqes[3].user_data, cqes[3].status), (13, CqStatus::Ok));
        assert_eq!(engine.telemetry().linked_cancellations, 1);

        // Permission check: ReadFixed into read-only buffer 1 (ReadFixed writes into buffer) must fail.
        let batch2 = [
            SqEntry::new(20, 1, SqOp::ReadFixed, 1, 0, 128, SqFlags::IO_LINK),
            SqEntry::new(21, 1, SqOp::Call, 0, 0, 32, SqFlags::NONE),
        ];
        engine.submit_batch(&batch2).expect("submit batch2");
        engine.process_sq();
        let n2 = engine.poll_completions(&mut cqes);
        assert_eq!(n2, 2);
        assert_eq!(cqes[0].status, CqStatus::BufPermissionDenied);
        assert_eq!(cqes[1].status, CqStatus::Cancelled);

        // Epoch revocation: advancing epoch invalidates buffer 0 until re-registered.
        let new_epoch = engine.buf_table_mut().advance_epoch();
        assert!(new_epoch > epoch0);
        let stale_sqe = [SqEntry::new(30, 1, SqOp::WriteFixed, 0, 0, 64, SqFlags::NONE)
            .with_cap_epoch(epoch0)];
        engine.submit_batch(&stale_sqe).expect("submit stale epoch");
        engine.process_sq();
        let n3 = engine.poll_completions(&mut cqes);
        assert_eq!(n3, 1);
        assert_eq!(cqes[0].status, CqStatus::BufEpochMismatch);
    }

    // =========================================================================
    // 5-6. P/E-core heterogeneous scheduler
    // =========================================================================

    fn build_pe_topology(p_cores: u8, e_cores: u8) -> PeCoreScheduler {
        let mut descs = Vec::new();
        for c in 0..p_cores {
            descs.push(CoreDescriptor {
                core_id: c,
                kind: CoreKind::Performance,
                max_freq_mhz: 4800,
                thermal_throttled: false,
                online: true,
            });
        }
        for c in p_cores..(p_cores + e_cores) {
            descs.push(CoreDescriptor {
                core_id: c,
                kind: CoreKind::Efficiency,
                max_freq_mhz: 3200,
                thermal_throttled: false,
                online: true,
            });
        }
        PeCoreScheduler::from_topology(&descs).expect("build topology")
    }

    #[test]
    fn inv_05_pe_scheduler_rt_admission_never_exceeds_800_permille() {
        let mut sched = build_pe_topology(4, 4);
        let mut rng = SplitMix64::new(0x5EED_4405);
        let mut next_tid: u32 = 1;
        let mut admitted_ids: Vec<u32> = Vec::new();

        for step in 0u64..300 {
            let period = 1_000 + (rng.next_u64() % 9_000);
            let runtime = 1 + (rng.next_u64() % period);
            let deadline = runtime + (rng.next_u64() % (period - runtime + 1));
            let class = SchedClass::HardRealtime {
                period_us: period,
                runtime_us: runtime,
                deadline_us: deadline,
            };
            // Random non-zero affinity mask over cores 0..8
            let mask = (rng.next_u64() & 0xFF).max(1);
            let tid = next_tid;
            next_tid += 1;

            if sched.admit_task(tid, class, mask, step * 100).is_ok() {
                admitted_ids.push(tid);
            }

            // Invariant: no core may EVER exceed MAX_RT_UTIL_PERMILLE (800).
            for c in 0u8..8 {
                let load = sched.core_load(c).expect("core_load");
                assert!(
                    load.rt_util_permille <= MAX_RT_UTIL_PERMILLE,
                    "core {c} exceeded RT admission cap: {} > {MAX_RT_UTIL_PERMILLE}",
                    load.rt_util_permille
                );
            }

            // Occasionally remove a task to churn utilization.
            if step % 7 == 0 && !admitted_ids.is_empty() {
                let idx = rng.range(admitted_ids.len());
                let rem = admitted_ids.swap_remove(idx);
                sched.remove_task(rem).expect("remove admitted task");
            }
        }

        // Exact boundary test: single P-core accepts 400 + 400 = 800 permille, rejects +1 permille.
        let mut single = build_pe_topology(1, 0);
        let rt400 = SchedClass::HardRealtime {
            period_us: 1000,
            runtime_us: 400,
            deadline_us: 1000,
        };
        let rt1 = SchedClass::HardRealtime {
            period_us: 1000,
            runtime_us: 1,
            deadline_us: 1000,
        };
        assert_eq!(single.admit_task(1, rt400, 1, 0), Ok(0));
        assert_eq!(single.admit_task(2, rt400, 1, 0), Ok(0));
        assert_eq!(single.core_load(0).unwrap().rt_util_permille, 800);
        assert_eq!(
            single.admit_task(3, rt1, 1, 0),
            Err(SchedError::RtAdmissionRejected)
        );
    }

    #[test]
    fn inv_06_pe_scheduler_class_routing_and_thermal_evacuation_affinity() {
        let mut sched = build_pe_topology(2, 2); // P-cores: 0, 1; E-cores: 2, 3

        // HardRealtime & InteractiveUi route to P-cores; BackgroundEfficiency routes to E-cores.
        let rt_core = sched
            .admit_task(
                10,
                SchedClass::HardRealtime {
                    period_us: 4_000,
                    runtime_us: 1_000,
                    deadline_us: 4_000,
                },
                AFFINITY_ANY,
                0,
            )
            .expect("admit RT");
        assert!(rt_core <= 1, "RT must route to P-core, got {rt_core}");

        let ui_core = sched
            .admit_task(11, SchedClass::InteractiveUi, AFFINITY_ANY, 0)
            .expect("admit UI");
        assert!(ui_core <= 1, "InteractiveUi must route to P-core, got {ui_core}");

        let bg_core = sched
            .admit_task(12, SchedClass::BackgroundEfficiency, AFFINITY_ANY, 0)
            .expect("admit BG");
        assert!(bg_core >= 2, "BackgroundEfficiency must route to E-core, got {bg_core}");

        // Place a pinned task on core 0, a Normal task allowed on {0, 3} (admitted when core 3
        // is already loaded so it lands on core 0), and an InteractiveUi task allowed on {0, 3}
        // (cannot migrate to P-core 1 because 1 is outside its mask).
        let mut evac = build_pe_topology(2, 2); // P-cores: 0, 1; E-cores: 2, 3
        assert_eq!(
            evac.admit_task(19, SchedClass::Normal, 1u64 << 3, 0),
            Ok(3)
        );
        let mask_0_or_3 = (1u64 << 0) | (1u64 << 3);
        let t21_core = evac
            .admit_task(21, SchedClass::Normal, mask_0_or_3, 0)
            .expect("admit t21");
        assert_eq!(t21_core, 0);
        assert_eq!(
            evac.admit_task(20, SchedClass::Normal, 1u64 << 0, 0),
            Ok(0)
        );
        let t22_core = evac
            .admit_task(22, SchedClass::InteractiveUi, mask_0_or_3, 0)
            .expect("admit t22");
        assert_eq!(t22_core, 0);

        // Thermally throttle P-core 0:
        // - pinned task 20 stays on 0 (pinned_kept)
        // - Normal task 21 evacuates to core 3 (respecting mask_0_or_3, never core 1 or 2)
        // - InteractiveUi task 22 stays on 0 (unmovable: no healthy P-core in mask_0_or_3)
        let summary = evac
            .set_thermal_throttled(0, true)
            .expect("throttle core 0");
        assert_eq!(summary.source_core, 0);
        assert_eq!(summary.pinned_kept, 1);
        assert_eq!(summary.migrated, 1);
        assert_eq!(summary.unmovable, 1);

        let t20 = evac.get_task(20).expect("t20");
        assert_eq!(t20.assigned_core, 0);
        let t21 = evac.get_task(21).expect("t21");
        assert_eq!(t21.assigned_core, 3);
        assert!(t21.allows_core(t21.assigned_core));
        let t22 = evac.get_task(22).expect("t22");
        assert_eq!(t22.assigned_core, 0);
        assert!(t22.allows_core(t22.assigned_core));

        // Every admitted task on every core obeys its affinity_mask and RT cap.
        for tid in [19u32, 20, 21, 22] {
            let t = evac.get_task(tid).expect("task exists");
            assert!(t.allows_core(t.assigned_core));
        }
        for c in 0u8..4 {
            assert!(evac.core_load(c).unwrap().rt_util_permille <= MAX_RT_UTIL_PERMILLE);
            if let Ok(Some(picked)) = evac.pick_next_task(c, 50) {
                let t = evac.get_task(picked).expect("picked exists");
                assert!(t.allows_core(c));
            }
        }
    }

    // =========================================================================
    // 7-8. Per-core slab & generation-tagged capability cache
    // =========================================================================

    #[test]
    fn inv_07_slab_zero_aba_and_slot_retirement_at_u32_max() {
        let cfg = PoolConfig {
            num_cores: 2,
            total_slots: 8,
            initial_local_slots: 2,
            magazine_capacity: 4,
            refill_batch: 2,
            remote_inbox_capacity: 8,
            lookup_cache_size: 8,
        };
        let mut pool = PerCoreSlabPool::new(cfg).expect("create slab pool");

        let p1 = CapPayload::new(0x1111, 1, 0xF, 1, 100);
        let h1 = pool.alloc(0, p1).expect("alloc h1");
        // Populate direct-mapped lookup cache on both cores.
        assert_eq!(pool.lookup(0, h1), Ok(p1));
        assert_eq!(pool.lookup(1, h1), Ok(p1));

        // Free h1 locally; generation bumps.
        assert_eq!(pool.free(0, h1), Ok(FreeOutcome::LocalFast));
        // Stale lookup must fail on both cores (zero ABA via cache or table).
        assert!(pool.lookup(0, h1).is_err());
        assert!(pool.lookup(1, h1).is_err());

        // Reallocate same slot on core 0 with a new payload.
        let p2 = CapPayload::new(0x2222, 2, 0x3, 2, 200);
        let h2 = pool.alloc(0, p2).expect("alloc h2");
        assert_eq!(h2.slot_id, h1.slot_id);
        assert!(h2.generation > h1.generation);
        assert_eq!(pool.lookup(0, h2), Ok(p2));
        assert_eq!(pool.lookup(1, h2), Ok(p2));
        // Old handle h1 MUST still fail with GenerationMismatch (zero ABA).
        assert_eq!(
            pool.lookup(0, h1),
            Err(SlabError::GenerationMismatch {
                expected: h2.generation,
                actual: h1.generation,
            })
        );
        assert_eq!(
            pool.lookup(1, h1),
            Err(SlabError::GenerationMismatch {
                expected: h2.generation,
                actual: h1.generation,
            })
        );

        // Slot retirement at u32::MAX: free h2, fast-forward to u32::MAX - 1, alloc & free.
        pool.free(0, h2).expect("free h2");
        pool.fast_forward_generation(h2.slot_id, RETIRED_GENERATION - 1)
            .expect("fast forward gen");
        let h_last = pool.alloc(0, p1).expect("alloc before retirement");
        assert_eq!(h_last.slot_id, h2.slot_id);
        assert_eq!(h_last.generation, RETIRED_GENERATION - 1);

        let outcome = pool.free(0, h_last).expect("free into retirement");
        assert_eq!(
            outcome,
            FreeOutcome::Retired {
                slot_id: h_last.slot_id
            }
        );
        let (state, slot_gen, _) = pool.slot_info(h_last.slot_id).expect("slot_info");
        assert_eq!(state, SlotState::Retired);
        assert_eq!(slot_gen, RETIRED_GENERATION);
        assert!(pool.lookup(0, h_last).is_err());
        assert!(pool.free(0, h_last).is_err());
        assert!(pool.capacity_summary().accounting_consistent());
        assert_eq!(pool.capacity_summary().retired_slots, 1);
    }

    #[test]
    fn inv_08_slab_double_free_rejection_and_exact_capacity_conservation() {
        let cfg = PoolConfig::balanced(4, 64);
        let mut pool = PerCoreSlabPool::new(cfg).expect("create balanced pool");
        let mut rng = SplitMix64::new(0x5EED_4408);
        let mut live = Vec::new();
        let mut freed = Vec::new();

        for step in 0u64..400 {
            let core = rng.range(4);
            match rng.range(5) {
                0 | 1 => {
                    let payload = CapPayload::new(step, step * 3, 0x7, 1, core as u32);
                    if let Ok(h) = pool.alloc(core, payload) {
                        assert_eq!(pool.lookup(core, h), Ok(payload));
                        live.push(h);
                    }
                }
                2 => {
                    if !live.is_empty() {
                        let idx = rng.range(live.len());
                        let h = live.swap_remove(idx);
                        let res = pool.free(core, h).expect("first free succeeds");
                        assert!(matches!(
                            res,
                            FreeOutcome::LocalFast
                                | FreeOutcome::LocalOverflowRebalanced { .. }
                                | FreeOutcome::RemoteQueued { .. }
                                | FreeOutcome::RemoteInboxOverflowToCentral
                                | FreeOutcome::Retired { .. }
                        ));
                        // Immediate double-free on local or remote core MUST be rejected.
                        let df_core = rng.range(4);
                        assert!(
                            pool.free(df_core, h).is_err(),
                            "double-free must be rejected"
                        );
                        freed.push(h);
                    }
                }
                3 => {
                    let _ = pool.drain_remote_frees(core).expect("drain remote");
                    if !freed.is_empty() {
                        let stale = freed[rng.range(freed.len())];
                        assert!(pool.free(core, stale).is_err());
                        assert!(pool.lookup(core, stale).is_err());
                    }
                }
                _ => {
                    let _ = pool.rebalance_core_to_central(core, 4).expect("rebalance");
                }
            }

            let summary = pool.capacity_summary();
            assert!(
                summary.accounting_consistent(),
                "capacity conservation broken at step {step}: {summary:?}"
            );
            assert_eq!(summary.total_slots, 64);
            assert_eq!(summary.allocated_slots, live.len());
        }
    }

    // =========================================================================
    // 9-10. Adaptive poll-mode & scatter-gather DMA
    // =========================================================================

    #[test]
    fn inv_09_adaptive_poll_anti_flap_dwell_hysteresis() {
        let cfg = AdaptivePollConfig::nvme_default();
        assert!(cfg.validate().is_ok());
        let mut ctrl = AdaptivePollController::new(cfg).expect("create poll ctrl");
        assert_eq!(ctrl.mode(), PollMode::IrqSleep);
        assert!(ctrl.irq_armed());

        // Rapid burst shorter than min_dwell_us (250 us) must be suppressed.
        let d1 = ctrl.update(PollTelemetrySample {
            events_per_ms: 100,
            queue_depth: 32,
            idle_streak_us: 0,
            dt_us: 100,
        });
        assert!(!d1.transitioned);
        assert!(d1.flap_suppressed);
        assert_eq!(d1.mode, PollMode::IrqSleep);
        assert!(d1.irq_armed);

        // Once dwell reaches min_dwell_us, transition IrqSleep -> HybridCoalesce occurs.
        let d2 = ctrl.update(PollTelemetrySample {
            events_per_ms: 100,
            queue_depth: 32,
            idle_streak_us: 0,
            dt_us: 150,
        });
        assert!(d2.transitioned);
        assert!(!d2.flap_suppressed);
        assert_eq!(d2.mode, PollMode::HybridCoalesce);
        assert!(d2.irq_armed);

        // Immediately oscillating idle/burst below min_dwell_us must be suppressed (zero flapping).
        for _ in 0..4 {
            let d = ctrl.update(PollTelemetrySample {
                events_per_ms: 0,
                queue_depth: 0,
                idle_streak_us: 5_000,
                dt_us: 50,
            });
            assert!(!d.transitioned);
            assert!(d.flap_suppressed);
            assert_eq!(d.mode, PollMode::HybridCoalesce);
        }

        // Sustain burst past min_dwell_us -> transitions to BusyPoll with IRQ masked.
        let d3 = ctrl.update(PollTelemetrySample {
            events_per_ms: 100,
            queue_depth: 32,
            idle_streak_us: 0,
            dt_us: 60,
        });
        assert!(d3.transitioned);
        assert_eq!(d3.mode, PollMode::BusyPoll);
        assert!(!d3.irq_armed);
        assert!(d3.mask_irq_now);

        // In BusyPoll, idle sample before min_dwell_us is suppressed.
        let d4 = ctrl.update(PollTelemetrySample {
            events_per_ms: 0,
            queue_depth: 0,
            idle_streak_us: 10_000,
            dt_us: 100,
        });
        assert!(!d4.transitioned);
        assert!(d4.flap_suppressed);
        assert_eq!(d4.mode, PollMode::BusyPoll);
        assert!(!d4.irq_armed);

        // force_irq_sleep bypasses hysteresis and immediately re-arms IRQ.
        let forced = ctrl.force_irq_sleep();
        assert_eq!(forced.mode, PollMode::IrqSleep);
        assert!(forced.irq_armed);
        assert!(forced.rearm_irq_now);
        assert!(ctrl.stats().suppressed_flaps >= 6);
    }

    #[test]
    fn inv_10_sgl_writable_pairwise_non_overlap_and_overflow_free_ranges() {
        let mut rng = SplitMix64::new(0x5EED_4410);
        let policy_rw = SglValidationPolicy::nic_zero_copy(true);
        let policy_ro = SglValidationPolicy::nic_zero_copy(false);

        // 1. Overflow check: phys_addr + len overflowing u64 must be rejected.
        let overflow_sgl =
            ScatterGatherList::from_slice(&[SglSegment::new(u64::MAX - 15, 32, SGL_FLAG_NONE)])
                .expect("build overflow sgl");
        assert!(matches!(
            overflow_sgl.validate(&policy_ro),
            Err(SglError::AddressOverflow { index: 0, .. })
        ));

        // 2. Randomized pairwise overlap property test.
        for _ in 0..200 {
            let count = 2 + rng.range(6);
            let mut segs = Vec::with_capacity(count);
            for _ in 0..count {
                let base = 0x10_0000 + (rng.next_u64() % 0x4000);
                let len = 64 + ((rng.next_u64() as u32) % 2048);
                let flags = if (rng.next_u64() & 1) == 0 {
                    SGL_FLAG_WRITABLE
                } else {
                    SGL_FLAG_NONE
                };
                segs.push(SglSegment::new(base, len, flags));
            }
            let sgl = ScatterGatherList::from_slice(&segs).expect("sgl from slice");

            // Reference oracle for pairwise overlap.
            let mut any_overlap = false;
            let mut any_writable_overlap = false;
            for i in 0..segs.len() {
                let a_start = segs[i].phys_addr;
                let a_end = segs[i].checked_end().unwrap();
                for j in (i + 1)..segs.len() {
                    let b_start = segs[j].phys_addr;
                    let b_end = segs[j].checked_end().unwrap();
                    if a_start < b_end && b_start < a_end {
                        any_overlap = true;
                        if segs[i].is_writable() || segs[j].is_writable() {
                            any_writable_overlap = true;
                        }
                    }
                }
            }

            // Under target_writable=true, ANY overlap must be rejected as WritableOverlap.
            match sgl.validate(&policy_rw) {
                Ok(_) => assert!(!any_overlap, "writable policy accepted overlapping SGL"),
                Err(SglError::WritableOverlap { .. }) => {
                    assert!(any_overlap, "WritableOverlap reported on disjoint SGL")
                }
                Err(other) => panic!("unexpected error on valid-size SGL: {other:?}"),
            }

            // Under target_writable=false, overlap is rejected iff at least one overlapping seg is WRITABLE.
            match sgl.validate(&policy_ro) {
                Ok(_) => assert!(
                    !any_writable_overlap,
                    "read-only policy accepted overlap involving SGL_FLAG_WRITABLE segment"
                ),
                Err(SglError::WritableOverlap { .. }) => assert!(
                    any_writable_overlap,
                    "WritableOverlap reported when overlapping segments were all read-only"
                ),
                Err(other) => panic!("unexpected error on read-only policy: {other:?}"),
            }
        }
    }

    // =========================================================================
    // 11-12. Zero-copy page-flipping pipe splice
    // =========================================================================

    #[test]
    fn inv_11_zc_splice_exclusive_rw_ownership_and_zero_bytes_copied() {
        let pd_a = SplicePdId::new(10);
        let pd_b = SplicePdId::new(20);
        let mut table: ZcPageOwnershipTable<64> = ZcPageOwnershipTable::new();
        let mut pipe_ab: ZcSplicePipe<16> = ZcSplicePipe::new(pd_a, pd_b).expect("pipe A->B");
        let mut pipe_ba: ZcSplicePipe<16> = ZcSplicePipe::new(pd_b, pd_a).expect("pipe B->A");

        let frames: Vec<PhysPageFrame> = (1u64..=12).map(PhysPageFrame::from_pfn).collect();
        for &f in &frames {
            table
                .register_frame(f, pd_a, PagePerm::ReadWrite)
                .expect("register frame");
            // Duplicate registration in another PD (RW aliasing) must be refused.
            assert_eq!(
                table.register_frame(f, pd_b, PagePerm::ReadWrite),
                Err(SpliceError::FrameAlreadyRegistered(f))
            );
        }
        table
            .verify_exclusive_rw_invariant()
            .expect("exclusive RW after reg");

        // Intra-batch duplicate aliasing must be refused atomically with zero mutation.
        let dup_batch = [
            SpliceFrameReq::full_page(frames[0]),
            SpliceFrameReq::full_page(frames[0]),
        ];
        assert_eq!(
            pipe_ab.splice_pages(&mut table, pd_a, pd_b, &dup_batch),
            Err(SpliceError::DuplicateFrameInBatch(frames[0]))
        );
        assert_eq!(pipe_ab.in_flight(), 0);

        // Ping-pong all 12 frames A -> B -> A across 20 rounds.
        for _ in 0..20 {
            let reqs: Vec<SpliceFrameReq> = frames
                .iter()
                .map(|&f| SpliceFrameReq::slice(f, 0, PAGE_SIZE_4K_U32))
                .collect();
            pipe_ab
                .splice_pages(&mut table, pd_a, pd_b, &reqs)
                .expect("splice A->B");
            assert_eq!(table.count_by_perm(PagePerm::InTransit), 12);
            assert_eq!(table.count_by_perm(PagePerm::ReadWrite), 0);
            // In-transit frame cannot be re-spliced or unregistered.
            assert!(pipe_ab
                .splice_pages(&mut table, pd_a, pd_b, &[reqs[0]])
                .is_err());
            assert!(table.unregister_frame(frames[0], pd_a).is_err());
            table.verify_exclusive_rw_invariant().expect("in-transit invariant");

            for _ in 0..12 {
                let desc = pipe_ab.accept_splice(&mut table, pd_b).expect("accept B");
                let entry = table.get(desc.frame).expect("entry");
                assert_eq!(entry.owner_pd, pd_b);
                assert_eq!(entry.perm, PagePerm::ReadWrite);
                table.verify_exclusive_rw_invariant().expect("accept invariant");
            }
            assert_eq!(table.count_by_pd(pd_a), 0);
            assert_eq!(table.count_by_pd(pd_b), 12);

            // Flip back B -> A.
            pipe_ba
                .splice_pages(&mut table, pd_b, pd_a, &reqs)
                .expect("splice B->A");
            for _ in 0..12 {
                let _ = pipe_ba.accept_splice(&mut table, pd_a).expect("accept A");
            }
            assert_eq!(table.count_by_pd(pd_a), 12);
            assert_eq!(table.count_by_pd(pd_b), 0);
            table.verify_exclusive_rw_invariant().expect("round invariant");
        }

        // Strict zero-copy invariant: bytes_copied == 0.
        assert_eq!(pipe_ab.telemetry().bytes_copied, 0);
        assert_eq!(pipe_ba.telemetry().bytes_copied, 0);
        assert_eq!(
            pipe_ab.telemetry().bytes_spliced,
            20 * 12 * (PAGE_SIZE_4K_U32 as u64)
        );
        assert_eq!(
            pipe_ab.telemetry().bytes_accepted,
            pipe_ab.telemetry().bytes_spliced
        );
    }

    #[test]
    fn inv_12_zc_splice_zero_leaked_frames_on_disconnect_and_abort() {
        let pd_src = SplicePdId::new(100);
        let pd_dst = SplicePdId::new(200);
        let mut table: ZcPageOwnershipTable<32> = ZcPageOwnershipTable::new();

        // Case A: disconnect_consumer with ReturnToSource.
        let mut pipe1: ZcSplicePipe<16> = ZcSplicePipe::new(pd_src, pd_dst).expect("pipe1");
        let batch_a: Vec<SpliceFrameReq> = (10u64..16)
            .map(|pfn| {
                let f = PhysPageFrame::from_pfn(pfn);
                table.register_frame(f, pd_src, PagePerm::ReadWrite).unwrap();
                SpliceFrameReq::slice(f, 0, 2048)
            })
            .collect();
        pipe1
            .splice_pages(&mut table, pd_src, pd_dst, &batch_a)
            .expect("splice batch_a");
        let rep1 = pipe1
            .disconnect_consumer(&mut table, RevokePolicy::ReturnToSource)
            .expect("disconnect ReturnToSource");
        assert_eq!(rep1.frames_reclaimed, 6);
        assert_eq!(rep1.frames_returned_to_src, 6);
        assert_eq!(rep1.frames_quarantined, 0);
        assert_eq!(rep1.bytes_reclaimed, 6 * 2048);
        assert_eq!(pipe1.in_flight(), 0);
        assert_eq!(pipe1.state(), PipeState::ConsumerDisconnected);
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
        assert_eq!(table.count_by_pd(pd_src), 6);
        assert_eq!(
            pipe1.accept_splice(&mut table, pd_dst),
            Err(SpliceError::PipeClosed(PipeState::ConsumerDisconnected))
        );

        // Case B: abort_splice with QuarantineZeroed.
        let mut pipe2: ZcSplicePipe<16> = ZcSplicePipe::new(pd_src, pd_dst).expect("pipe2");
        let batch_b: Vec<SpliceFrameReq> = (20u64..25)
            .map(|pfn| {
                let f = PhysPageFrame::from_pfn(pfn);
                table.register_frame(f, pd_src, PagePerm::ReadWrite).unwrap();
                SpliceFrameReq::full_page(f)
            })
            .collect();
        pipe2
            .splice_pages(&mut table, pd_src, pd_dst, &batch_b)
            .expect("splice batch_b");
        let rep2 = pipe2
            .abort_splice(&mut table, RevokePolicy::QuarantineZeroed)
            .expect("abort QuarantineZeroed");
        assert_eq!(rep2.frames_reclaimed, 5);
        assert_eq!(rep2.frames_quarantined, 5);
        assert_eq!(pipe2.in_flight(), 0);
        assert_eq!(pipe2.state(), PipeState::Aborted);
        assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
        assert_eq!(table.count_quarantined(), 5);
        for pfn in 20u64..25 {
            let e = table.get(PhysPageFrame::from_pfn(pfn)).unwrap();
            assert_eq!(e.owner_pd, KERNEL_QUARANTINE_PD);
            assert!(e.quarantined && e.zeroed);
        }
        table
            .verify_exclusive_rw_invariant()
            .expect("exclusive RW after teardown");
    }

    // =========================================================================
    // 13-14. Coalesced TLB shootdown
    // =========================================================================

    #[test]
    fn inv_13_tlb_shootdown_lazy_idle_never_drops_stale_flush_on_wake() {
        let mut batcher = TlbShootdownBatcher::new(8, 16, AsidWidth::Pcid12).expect("batcher");
        let asid_a = AsidId::new_pcid(42).expect("pcid 42");
        let asid_b = AsidId::new_pcid(99).expect("pcid 99");

        // Core 0: Active(A); Core 1: IdleLazy(A); Core 2: IdleLazy(A); Core 3: Offline(A).
        batcher
            .set_core_state(0, CoreState::Active, Some(asid_a))
            .unwrap();
        batcher
            .set_core_state(1, CoreState::Active, Some(asid_a))
            .unwrap();
        batcher.enter_idle_lazy(1).unwrap();
        batcher
            .set_core_state(2, CoreState::Active, Some(asid_a))
            .unwrap();
        batcher.enter_idle_lazy(2).unwrap();
        batcher.set_core_offline(3).unwrap();

        // Commit shootdown on ASID A from core 0.
        batcher
            .queue_page_invalidate(asid_a, 0x1000, 4)
            .expect("queue");
        let committed = batcher.commit_shootdown(0).expect("commit");
        assert_eq!(committed.target_ipi_mask, 0);
        assert_eq!(committed.lazy_deferred_mask, (1u64 << 1) | (1u64 << 2));
        // Cores 3..8 are offline (core 3 explicitly, cores 4..8 default offline).
        assert_eq!(committed.skipped_offline_mask, 0b1111_1000);
        assert_eq!(batcher.telemetry().ipis_sent, 0);
        assert_eq!(batcher.telemetry().ipis_saved_lazy, 2);

        // Core 1 wakes into same ASID A -> MUST flush ASID A (never None).
        let act1 = batcher.on_core_wake(1, asid_a).expect("wake core 1");
        assert_eq!(act1, LocalFlushAction::FlushAsid(asid_a));

        // Core 2 wakes into a different ASID B while stale on A -> MUST NOT return None.
        let act2 = batcher.on_core_wake(2, asid_b).expect("wake core 2");
        assert_ne!(
            act2,
            LocalFlushAction::None,
            "lazy idle core waking into another ASID must never drop stale flush"
        );

        // Offline core 3 wakes -> MUST perform FlushAll.
        let act3 = batcher.on_core_wake(3, asid_a).expect("wake core 3");
        assert_eq!(act3, LocalFlushAction::FlushAll);

        // Subsequent idle/wake with no intervening shootdown requires no flush.
        batcher.enter_idle_lazy(1).unwrap();
        assert_eq!(
            batcher.on_core_wake(1, asid_a).unwrap(),
            LocalFlushAction::None
        );
    }

    #[test]
    fn inv_14_tlb_shootdown_64_core_mask_accuracy_and_coalescing() {
        let mut batcher =
            TlbShootdownBatcher::new(64, 32, AsidWidth::Asid16).expect("64-core batcher");
        assert_eq!(batcher.core_mask_all(), u64::MAX);

        let asid1 = AsidId::new_asid(1001);
        let asid2 = AsidId::new_asid(2002);

        let mut expected_active_asid1: u64 = 0;
        let mut expected_idle_asid1: u64 = 0;
        let mut expected_offline: u64 = 0;

        for c in 0u8..64 {
            match c % 4 {
                0 => {
                    batcher
                        .set_core_state(c, CoreState::Active, Some(asid1))
                        .unwrap();
                    expected_active_asid1 |= 1u64 << c;
                }
                1 => {
                    batcher
                        .set_core_state(c, CoreState::Active, Some(asid1))
                        .unwrap();
                    batcher.enter_idle_lazy(c).unwrap();
                    expected_idle_asid1 |= 1u64 << c;
                }
                2 => {
                    batcher
                        .set_core_state(c, CoreState::Active, Some(asid2))
                        .unwrap();
                }
                _ => {
                    batcher.set_core_offline(c).unwrap();
                    expected_offline |= 1u64 << c;
                }
            }
        }
        // Also ensure core 63 (highest bit 1u64 << 63) is tested as Active on asid1.
        batcher
            .set_core_state(63, CoreState::Active, Some(asid1))
            .unwrap();
        expected_active_asid1 |= 1u64 << 63;
        expected_offline &= !(1u64 << 63);

        // Queue adjacent + overlapping ranges; verify coalescing into 1 contiguous range.
        batcher.queue_page_invalidate(asid1, 0x4000, 2).unwrap();
        batcher.queue_page_invalidate(asid1, 0x6000, 3).unwrap();
        batcher.queue_page_invalidate(asid1, 0x5000, 2).unwrap();

        let initiator = 0u8;
        let committed = batcher.commit_shootdown(initiator).expect("commit 64-core");
        let expected_ipi = expected_active_asid1 & !(1u64 << initiator);
        assert_eq!(committed.target_ipi_mask, expected_ipi);
        assert_eq!(committed.target_ipi_mask & (1u64 << initiator), 0);
        assert_eq!(committed.lazy_deferred_mask, expected_idle_asid1);
        assert_eq!(committed.skipped_offline_mask, expected_offline);
        assert_eq!(
            committed.target_ipi_mask & committed.lazy_deferred_mask,
            0
        );
        assert_eq!(
            committed.target_ipi_mask & committed.skipped_offline_mask,
            0
        );

        match committed.op {
            ShootdownOp::Ranges {
                ranges,
                count,
                total_pages,
            } => {
                assert_eq!(count, 1);
                assert_eq!(ranges[0].start_vaddr, 0x4000);
                assert_eq!(total_pages, 5);
            }
            ShootdownOp::FullAsidFlush => panic!("expected coalesced ranges"),
        }

        // Ack every targeted core including core 63; barrier completes on exact last ack.
        let mut remaining = committed.target_ipi_mask;
        for c in 0u8..64 {
            let bit = 1u64 << c;
            if (remaining & bit) != 0 {
                remaining &= !bit;
                let st = batcher.ack_shootdown(c).expect("ack");
                if remaining == 0 {
                    assert_eq!(st, AckStatus::BarrierComplete);
                } else {
                    assert_eq!(
                        st,
                        AckStatus::Pending {
                            remaining_mask: remaining
                        }
                    );
                }
            }
        }
        assert!(batcher.is_barrier_complete());

        // Threshold promotion: > 32 pages promotes to FullAsidFlush.
        batcher
            .queue_page_invalidate(asid1, 0x10_0000, 33)
            .expect("queue > threshold");
        let promoted = batcher.commit_shootdown(0).expect("commit promoted");
        assert_eq!(promoted.op, ShootdownOp::FullAsidFlush);
        assert_eq!(
            promoted.target_ipi_mask & (1u64 << 63),
            1u64 << 63,
            "core 63 bit must be preserved"
        );
        // Acknowledge so state is clean.
        for c in 0u8..64 {
            if (promoted.target_ipi_mask & (1u64 << c)) != 0 {
                batcher.ack_shootdown(c).unwrap();
            }
        }
        assert_eq!(batcher.telemetry().full_asid_promotions, 1);
        assert!(PAGE_SIZE == 4096);
    }

    // =========================================================================
    // 15-16. Hard RT budget & Priority Inheritance
    // =========================================================================

    #[test]
    fn inv_15_rt_pi_transitive_boost_3plus_hops_and_exact_restore() {
        let mut pi = PriorityInheritanceTable::new();
        // 5 tasks with ascending base priorities: T0(10) < T1(20) < T2(30) < T3(40) < T4(200)
        // Plus T5(120) contending on an auxiliary lock L_aux owned by T0.
        let prios = [(0, 10u8), (1, 20), (2, 30), (3, 40), (4, 200), (5, 120)];
        for (id, p) in prios {
            pi.register_task(TaskId(id), p).unwrap();
        }
        for l in 0..5 {
            pi.register_lock(LockId(l)).unwrap();
        }

        // Build 4-hop chain: T0 owns L0 & L4; T1 owns L1; T2 owns L2; T3 owns L3.
        assert_eq!(pi.try_lock(TaskId(0), LockId(0)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(0), LockId(4)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(1), LockId(1)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(2), LockId(2)), Ok(LockOutcome::Acquired));
        assert_eq!(pi.try_lock(TaskId(3), LockId(3)), Ok(LockOutcome::Acquired));

        // T5(120) blocks on L4 -> boosts T0 to 120.
        assert!(matches!(
            pi.try_lock(TaskId(5), LockId(4)),
            Ok(LockOutcome::Blocked { .. })
        ));
        assert_eq!(pi.effective_priority(TaskId(0)), Some(120));

        // Chain T1 -> L0, T2 -> L1, T3 -> L2, T4(200) -> L3 (4 hops to T0).
        pi.try_lock(TaskId(1), LockId(0)).unwrap();
        pi.try_lock(TaskId(2), LockId(1)).unwrap();
        pi.try_lock(TaskId(3), LockId(2)).unwrap();
        let out = pi.try_lock(TaskId(4), LockId(3)).unwrap();
        assert_eq!(
            out,
            LockOutcome::Blocked {
                owner: TaskId(3),
                boosted_holders: 4,
            }
        );
        // All 4 holders along the transitive chain MUST be boosted to 200.
        for id in 0..=4 {
            assert_eq!(pi.effective_priority(TaskId(id)), Some(200));
        }
        pi.verify_invariants().expect("invariants at peak 4-hop boost");

        // T0 unlocks L0 -> ownership transfers to T1; T0 still holds L4 (waiter T5=120),
        // so T0 MUST restore to exactly 120 (not 200, not 10).
        assert_eq!(pi.unlock(TaskId(0), LockId(0)), Ok(Some(TaskId(1))));
        assert_eq!(pi.effective_priority(TaskId(0)), Some(120));
        pi.verify_invariants().expect("invariants after L0 unlock");

        // T0 unlocks L4 -> T0 holds no locks, MUST restore to exact base priority 10.
        assert_eq!(pi.unlock(TaskId(0), LockId(4)), Ok(Some(TaskId(5))));
        assert_eq!(pi.effective_priority(TaskId(0)), Some(10));
        pi.verify_invariants().expect("invariants after L4 unlock");

        // Unwind remaining chain L1 -> L2 -> L3; verify exact restoration to base priorities.
        assert_eq!(pi.unlock(TaskId(1), LockId(0)), Ok(None));
        assert_eq!(pi.unlock(TaskId(1), LockId(1)), Ok(Some(TaskId(2))));
        assert_eq!(pi.effective_priority(TaskId(1)), Some(20));

        assert_eq!(pi.unlock(TaskId(2), LockId(1)), Ok(None));
        assert_eq!(pi.unlock(TaskId(2), LockId(2)), Ok(Some(TaskId(3))));
        assert_eq!(pi.effective_priority(TaskId(2)), Some(30));

        assert_eq!(pi.unlock(TaskId(3), LockId(2)), Ok(None));
        assert_eq!(pi.unlock(TaskId(3), LockId(3)), Ok(Some(TaskId(4))));
        assert_eq!(pi.effective_priority(TaskId(3)), Some(40));

        assert_eq!(pi.unlock(TaskId(4), LockId(3)), Ok(None));
        assert_eq!(pi.unlock(TaskId(5), LockId(4)), Ok(None));
        for (id, base) in prios {
            assert_eq!(pi.effective_priority(TaskId(id)), Some(base));
        }
        pi.verify_invariants().expect("invariants after full unwind");
    }

    #[test]
    fn inv_16_rt_pi_deadlock_cycle_refusal_and_budget_enforcement() {
        let mut guard = RtDeadlineGuard::new();
        let budget = RtBudget::display_240hz(1_000).expect("240Hz budget");
        guard
            .register_rt_task(TaskId(1), 100, budget, 0)
            .expect("reg RT 1");
        guard
            .register_normal_task(TaskId(2), 50)
            .expect("reg normal 2");
        guard
            .register_normal_task(TaskId(3), 80)
            .expect("reg normal 3");
        for l in 1..=3 {
            guard.register_lock(LockId(l)).unwrap();
        }

        // T1 owns L1, T2 owns L2, T3 owns L3.
        assert_eq!(guard.try_lock(TaskId(1), LockId(1)), Ok(LockOutcome::Acquired));
        assert_eq!(guard.try_lock(TaskId(2), LockId(2)), Ok(LockOutcome::Acquired));
        assert_eq!(guard.try_lock(TaskId(3), LockId(3)), Ok(LockOutcome::Acquired));

        // Self-deadlock refused before blocking.
        assert_eq!(
            guard.try_lock(TaskId(1), LockId(1)),
            Err(LockError::DeadlockCycleDetected)
        );
        assert_eq!(guard.pi_table().blocked_on(TaskId(1)), None);

        // 3-node cycle: T1 -> L2, T2 -> L3, then T3 -> L1 MUST be refused before blocking.
        guard.try_lock(TaskId(1), LockId(2)).unwrap();
        guard.try_lock(TaskId(2), LockId(3)).unwrap();
        assert_eq!(
            guard.try_lock(TaskId(3), LockId(1)),
            Err(LockError::DeadlockCycleDetected)
        );
        // T3 must remain unblocked and boosted to 100 (from T1->L2->T2->L3->T3).
        assert_eq!(guard.pi_table().blocked_on(TaskId(3)), None);
        assert_eq!(guard.pi_table().effective_priority(TaskId(3)), Some(100));
        guard.verify_invariants().expect("invariants after cycle refusal");

        // Unwind locks so T1 is runnable and test RT budget throttling + replenishment.
        guard.unlock(TaskId(3), LockId(3)).unwrap();
        guard.unlock(TaskId(2), LockId(3)).unwrap();
        guard.unlock(TaskId(2), LockId(2)).unwrap();
        guard.unlock(TaskId(1), LockId(2)).unwrap();
        guard.unlock(TaskId(1), LockId(1)).unwrap();

        assert_eq!(guard.next_runnable_task(100), Some(TaskId(1)));
        let st1 = guard.charge_runtime(TaskId(1), 500, 600).expect("charge 600");
        assert!(matches!(st1, BudgetStatus::WithinBudget { remaining_us: 400 }));
        let st2 = guard
            .charge_runtime(TaskId(1), 1_000, 500)
            .expect("charge 500 overrun");
        assert!(matches!(st2, BudgetStatus::Overrun { overrun_us: 100 }));
        assert!(guard.budget_state(TaskId(1)).unwrap().is_throttled());
        // Throttled RT task is skipped by scheduler in favor of runnable normal task T3(80).
        assert_eq!(guard.next_runnable_task(1_100), Some(TaskId(3)));

        // Replenishing at next period restores T1's budget and runnability.
        let replenished = guard.replenish_all(5_000);
        assert!(replenished >= 1);
        assert!(!guard.budget_state(TaskId(1)).unwrap().is_throttled());
        assert_eq!(guard.next_runnable_task(5_000), Some(TaskId(1)));
        guard.verify_invariants().expect("final guard invariants");
    }

    // =========================================================================
    // 17-18. CapabilityMembrane
    // =========================================================================

    #[test]
    fn inv_17_membrane_o1_subtree_revocation_nested_depth_8() {
        let mut reg = MembraneRegistry::new();
        let root_rights =
            RIGHT_READ | RIGHT_WRITE | RIGHT_EXEC | RIGHT_GRANT | RIGHT_SEND | RIGHT_RECV | RIGHT_MAP | RIGHT_REVOKE;
        let root = reg
            .create_root_membrane(root_rights)
            .expect("root membrane");

        let mut chain = vec![root];
        let mut caps = vec![reg
            .delegate_cap(root, ObjectId(1), RIGHT_READ | RIGHT_SEND)
            .expect("root cap")];

        // Build full nested chain depth 1..=MAX_MEMBRANE_DEPTH (8).
        for depth in 1..=MAX_MEMBRANE_DEPTH {
            let parent = *chain.last().unwrap();
            let child = reg
                .derive_sub_membrane(parent, RIGHT_READ | RIGHT_SEND)
                .expect("derive nested membrane");
            assert_eq!(reg.membrane(child).unwrap().depth, depth);
            let cap = reg
                .delegate_cap(child, ObjectId(100 + depth as u64), RIGHT_READ)
                .expect("delegate cap");
            chain.push(child);
            caps.push(cap);
        }

        // Depth > MAX_MEMBRANE_DEPTH (9) MUST be rejected.
        let deepest = *chain.last().unwrap();
        assert!(matches!(
            reg.derive_sub_membrane(deepest, RIGHT_READ),
            Err(MembraneError::MaxDepthExceeded { .. })
        ));

        // All 9 levels (0..=8) validate before revocation.
        for cap in &caps {
            assert_eq!(reg.validate_cap(cap, RIGHT_READ), Ok(()));
        }
        reg.verify_invariants().expect("invariants before revoke");

        // O(1) revoke intermediate membrane at depth 2.
        let rev_target = chain[2];
        reg.revoke_membrane(rev_target)
            .expect("O(1) revoke depth 2");
        assert_eq!(reg.telemetry().revocations, 1);

        // Depths 0 and 1 remain live and valid.
        assert!(reg.is_membrane_live(chain[0]));
        assert!(reg.is_membrane_live(chain[1]));
        assert_eq!(reg.validate_cap(&caps[0], RIGHT_READ), Ok(()));
        assert_eq!(reg.validate_cap(&caps[1], RIGHT_READ), Ok(()));

        // Entire subtree depths 2..=8 is instantaneously dead without walking descendants.
        for depth in 2..=MAX_MEMBRANE_DEPTH as usize {
            assert!(
                !reg.is_membrane_live(chain[depth]),
                "depth {depth} must be non-live after depth-2 revoke"
            );
            assert!(
                reg.validate_cap(&caps[depth], RIGHT_READ).is_err(),
                "cap at depth {depth} must fail validation"
            );
        }
        reg.verify_invariants().expect("invariants after O(1) revoke");
    }

    #[test]
    fn inv_18_membrane_monotonic_attenuation_and_recycled_slot_non_resurrection() {
        let mut reg = MembraneRegistry::new();

        // 1. Strict monotonic attenuation across derive, delegate, and attenuate.
        let root = reg
            .create_root_membrane(RIGHT_READ | RIGHT_WRITE)
            .expect("root RW");
        assert!(matches!(
            reg.derive_sub_membrane(root, RIGHT_READ | RIGHT_EXEC),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));
        let child = reg
            .derive_sub_membrane(root, RIGHT_READ)
            .expect("child R");
        assert!(matches!(
            reg.delegate_cap(child, ObjectId(7), RIGHT_READ | RIGHT_WRITE),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));
        let parent_cap = reg
            .delegate_cap(root, ObjectId(7), RIGHT_READ | RIGHT_WRITE)
            .expect("parent RW cap");
        assert!(matches!(
            reg.attenuate_cap(&parent_cap, child, RIGHT_READ | RIGHT_WRITE),
            Err(MembraneError::PrivilegeEscalation { .. })
        ));
        let child_cap = reg
            .attenuate_cap(&parent_cap, child, RIGHT_READ)
            .expect("attenuated R cap");
        assert_eq!(reg.validate_cap(&child_cap, RIGHT_READ), Ok(()));
        assert!(matches!(
            reg.validate_cap(&child_cap, RIGHT_WRITE),
            Err(MembraneError::InsufficientRights { .. })
        ));

        // 2. Recycled slot non-resurrection across full MAX_MEMBRANES (128) exhaustion & reuse.
        reg.revoke_membrane(root).expect("revoke root");
        reg.revoke_membrane(child).expect("revoke child");

        let mut old_caps = Vec::new();
        let mut active_ids = Vec::new();
        for i in 0..MAX_MEMBRANES {
            let id = reg
                .create_root_membrane(RIGHT_ALL)
                .expect("fill all 128 slots");
            let cap = reg
                .delegate_cap(id, ObjectId(i as u64), RIGHT_READ | RIGHT_WRITE)
                .expect("delegate in slot");
            old_caps.push(cap);
            active_ids.push(id);
        }
        assert_eq!(reg.active_membrane_count(), MAX_MEMBRANES);
        assert_eq!(
            reg.create_root_membrane(RIGHT_READ),
            Err(MembraneError::RegistryFull)
        );

        // Revoke all 128 slots and recycle every single slot for a new generation.
        for &id in &active_ids {
            reg.revoke_membrane(id).expect("revoke slot");
        }
        assert_eq!(reg.active_membrane_count(), 0);

        let mut recycled_ids = Vec::new();
        for _ in 0..MAX_MEMBRANES {
            let id = reg
                .create_root_membrane(RIGHT_ALL)
                .expect("recycle slot");
            recycled_ids.push(id);
        }
        assert!(reg.telemetry().slots_recycled >= MAX_MEMBRANES as u64);

        // Every old capability from the previous generation MUST be rejected even though
        // its MembraneId slot is active again with RIGHT_ALL!
        for stale in &old_caps {
            assert!(
                matches!(
                    reg.validate_cap(stale, RIGHT_READ),
                    Err(MembraneError::GenerationMismatch { .. })
                ),
                "stale cap from prior generation must never resurrect on recycled slot {:?}",
                stale.membrane_id
            );
        }

        // Also check the very first revoked cap from slot 0/1 never resurrects.
        assert!(reg.validate_cap(&parent_cap, RIGHT_READ).is_err());
        assert!(reg.validate_cap(&child_cap, RIGHT_READ).is_err());
        assert_eq!(recycled_ids.len(), MAX_MEMBRANES);
        let _ = MembraneId(0);
        reg.verify_invariants()
            .expect("invariants after full slot recycling");
    }
}
