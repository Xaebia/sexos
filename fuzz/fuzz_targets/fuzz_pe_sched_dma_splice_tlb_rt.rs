// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 43 L10: Wave 42 Scheduler, Adaptive DMA, Zero-Copy Splice, TLB & RT Guard
//   - crates/sex-ipc-fast/src/pe_core_scheduler.rs
//   - crates/sex-ipc-fast/src/adaptive_poll_dma.rs
//   - crates/sex-ipc-fast/src/zc_pipe_splice.rs
//   - crates/sex-ipc-fast/src/tlb_shootdown_batch.rs
//   - crates/sex-ipc-fast/src/rt_deadline_guard.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/pe_core_scheduler.rs"]
mod pe_core_scheduler;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/adaptive_poll_dma.rs"]
mod adaptive_poll_dma;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/zc_pipe_splice.rs"]
mod zc_pipe_splice;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/tlb_shootdown_batch.rs"]
mod tlb_shootdown_batch;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/rt_deadline_guard.rs"]
mod rt_deadline_guard;

use adaptive_poll_dma::{
    AdaptivePollConfig, AdaptivePollController, DmaCompletion, DmaDirection, DmaQueueConfig,
    DmaQueueError, DmaQueuePair, PollMode, PollTelemetrySample, QueueKind, ScatterGatherList,
    SglSegment, SglValidationPolicy, DMA_PAGE_SIZE, SGL_FLAG_NONE, SGL_FLAG_WRITABLE,
    SGL_FLAG_ZERO_COPY,
};
use pe_core_scheduler::{
    CoreDescriptor, CoreKind, PeCoreScheduler, SchedClass, AFFINITY_ANY, AUDIO_QUANTUM_PERIOD_US,
    DISPLAY_240HZ_PERIOD_US, MAX_RT_UTIL_PERMILLE,
};
use rt_deadline_guard::{LockId, RtBudget, RtDeadlineGuard, TaskId};
use tlb_shootdown_batch::{AsidId, AsidWidth, CoreState, TlbShootdownBatcher, PAGE_SIZE};
use zc_pipe_splice::{
    PagePerm, PdId, PhysPageFrame, RevokePolicy, SpliceDesc, SpliceFrameReq, ZcPageOwnershipTable,
    ZcSplicePipe, KERNEL_QUARANTINE_PD, PAGE_SIZE_4K_U32,
};

const MAX_INPUT_LEN: usize = 8192;

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u8() & 1) != 0
    }

    fn next_u16(&mut self) -> u16 {
        u16::from_le_bytes([self.next_u8(), self.next_u8()])
    }

    fn next_u32(&mut self) -> u32 {
        u32::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }

    fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes([
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
            self.next_u8(),
        ])
    }
}

/// Mode 0: `PeCoreScheduler` heterogeneous P-core/E-core placement, EDF RT
/// admission control (`<= 800` permille), thermal/offline migration, and
/// tickless C-state idle planning.
fn fuzz_pe_core_scheduler(c: &mut ByteCursor<'_>) {
    let core_count = (c.next_u8() % 7) + 2; // 2..=8 cores
    let mut descs = Vec::with_capacity(usize::from(core_count));
    for cid in 0..core_count {
        let kind = if cid < core_count / 2 {
            CoreKind::Performance
        } else {
            CoreKind::Efficiency
        };
        descs.push(CoreDescriptor {
            core_id: cid,
            kind,
            max_freq_mhz: if kind == CoreKind::Performance {
                5_200
            } else {
                3_400
            },
            thermal_throttled: false,
            online: true,
        });
    }

    let mut sched =
        PeCoreScheduler::from_topology(&descs).expect("valid heterogeneous topology must init");
    let mut now_us: u64 = 1_000;
    let mut next_tid: u32 = 1;
    let mut active_tids: Vec<u32> = Vec::new();
    let ops = usize::from(c.next_u8() % 36) + 8;

    for _ in 0..ops {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 2_000));
        match c.next_u8() % 9 {
            0 | 1 => {
                // Admit task across all 4 scheduling classes.
                let tid = next_tid;
                next_tid = next_tid.wrapping_add(1).max(1);
                let class = match c.next_u8() % 4 {
                    0 => {
                        let period = match c.next_u8() % 3 {
                            0 => DISPLAY_240HZ_PERIOD_US,
                            1 => AUDIO_QUANTUM_PERIOD_US,
                            _ => u64::from(c.next_u16() % 10_000) + 100,
                        };
                        let runtime = u64::from(c.next_u16() % 4_000);
                        let deadline = u64::from(c.next_u16() % 10_000);
                        SchedClass::HardRealtime {
                            period_us: period,
                            runtime_us: runtime,
                            deadline_us: deadline,
                        }
                    }
                    1 => SchedClass::InteractiveUi,
                    2 => SchedClass::Normal,
                    _ => SchedClass::BackgroundEfficiency,
                };
                let affinity = if c.next_bool() {
                    AFFINITY_ANY
                } else {
                    u64::from(c.next_u8())
                };
                if sched.admit_task(tid, class, affinity, now_us).is_ok() && active_tids.len() < 32
                {
                    active_tids.push(tid);
                }
            }
            2 => {
                // Remove task.
                if !active_tids.is_empty() {
                    let tid = active_tids[usize::from(c.next_u8()) % active_tids.len()];
                    let _ = sched.remove_task(tid);
                }
            }
            3 => {
                // Sleep task.
                if !active_tids.is_empty() {
                    let tid = active_tids[usize::from(c.next_u8()) % active_tids.len()];
                    let wake_at = now_us.saturating_add(u64::from(c.next_u16() % 5_000));
                    let _ = sched.sleep_task(tid, wake_at);
                }
            }
            4 => {
                // Wake task.
                if !active_tids.is_empty() {
                    let tid = active_tids[usize::from(c.next_u8()) % active_tids.len()];
                    let _ = sched.wake_task(tid, now_us);
                }
            }
            5 => {
                // Complete RT period.
                if !active_tids.is_empty() {
                    let tid = active_tids[usize::from(c.next_u8()) % active_tids.len()];
                    let _ = sched.complete_rt_period(tid, now_us);
                }
            }
            6 => {
                // Pick next task on a core & verify affinity invariant.
                let cid = c.next_u8() % core_count;
                if let Ok(Some(picked)) = sched.pick_next_task(cid, now_us) {
                    let task = sched
                        .get_task(picked)
                        .expect("picked task must exist in scheduler");
                    assert!(
                        task.allows_core(cid),
                        "picked task must honor affinity_mask for core {cid}"
                    );
                }
            }
            7 => {
                // Toggle thermal throttle or online state.
                let cid = c.next_u8() % core_count;
                if c.next_bool() {
                    let _ = sched.set_thermal_throttled(cid, c.next_bool());
                } else {
                    let _ = sched.set_core_online(cid, c.next_bool());
                }
            }
            _ => {
                // Advance time & query tickless idle plan.
                let _ = sched.advance_time(now_us);
                let cid = c.next_u8() % core_count;
                let _ = sched.core_next_wake_us(cid, now_us);
                let _ = sched.core_idle_plan(cid, now_us);
            }
        }

        // Invariant: no core may ever exceed MAX_RT_UTIL_PERMILLE (800).
        for cid in 0..core_count {
            if let Ok(load) = sched.core_load(cid) {
                assert!(
                    load.rt_util_permille <= MAX_RT_UTIL_PERMILLE,
                    "core {cid} exceeded RT admission cap: {}",
                    load.rt_util_permille
                );
            }
        }
    }
}

/// Mode 1: `AdaptivePollController`, `ScatterGatherList` SGL safety checks,
/// and `DmaQueuePair` coalesced doorbells & quiesce/resume lifecycle.
fn fuzz_adaptive_poll_dma(c: &mut ByteCursor<'_>) {
    let poll_cfg = if c.next_bool() {
        AdaptivePollConfig::nvme_default()
    } else {
        AdaptivePollConfig::nic_default()
    };
    let mut ctrl =
        AdaptivePollController::new(poll_cfg).expect("default AdaptivePollConfig must be valid");

    let q_cap = usize::from(c.next_u8() % 28) + 4; // 4..=31
    let db_thresh = u16::from(c.next_u8() % (q_cap as u8).min(8)) + 1;
    let nvme_mode = c.next_bool();
    let policy = if nvme_mode {
        SglValidationPolicy::nvme_page_aligned(false)
    } else {
        SglValidationPolicy::nic_zero_copy(false)
    };
    let q_cfg = DmaQueueConfig {
        queue_id: u16::from(c.next_u8()),
        kind: if nvme_mode {
            QueueKind::NvmeIo
        } else if c.next_bool() {
            QueueKind::NicRx
        } else {
            QueueKind::NicTx
        },
        capacity: q_cap,
        doorbell_batch_threshold: db_thresh,
        sgl_policy: policy,
    };
    let mut queue = DmaQueuePair::new(q_cfg).expect("valid DmaQueueConfig must initialize");

    // Explicit SGL writable physical overlap safety check.
    let base_a = (u64::from(c.next_u16()).max(1)) * DMA_PAGE_SIZE;
    let mut overlap_sgl = ScatterGatherList::new();
    let _ = overlap_sgl.push(SglSegment::new(
        base_a,
        (DMA_PAGE_SIZE * 2) as u32,
        SGL_FLAG_WRITABLE,
    ));
    let _ = overlap_sgl.push(SglSegment::new(
        base_a + DMA_PAGE_SIZE,
        DMA_PAGE_SIZE as u32,
        SGL_FLAG_WRITABLE,
    ));
    assert!(
        overlap_sgl
            .validate(&SglValidationPolicy::nvme_page_aligned(true))
            .is_err(),
        "overlapping writable SGL segments must be rejected"
    );

    let mut now_us: u64 = 1_000;
    let mut inflight_tags: Vec<u32> = Vec::new();
    let ops = usize::from(c.next_u8() % 36) + 8;

    for _ in 0..ops {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 500));
        match c.next_u8() % 7 {
            0 | 1 => {
                // Build an arbitrary SGL and submit.
                let seg_count = usize::from(c.next_u8() % 6) + 1;
                let mut sgl = ScatterGatherList::new();
                for s in 0..seg_count {
                    let aligned = c.next_u8() % 5 != 0;
                    let phys = if c.next_u8() % 12 == 0 {
                        0
                    } else if aligned {
                        (0x1000 + u64::from(c.next_u8()) * 4 + (s as u64) * 8) * DMA_PAGE_SIZE
                    } else {
                        c.next_u64()
                    };
                    let len = if aligned {
                        (u32::from(c.next_u8() % 4) + 1) * (DMA_PAGE_SIZE as u32)
                    } else {
                        c.next_u32() % 65_536
                    };
                    let flags = match c.next_u8() % 3 {
                        0 => SGL_FLAG_NONE,
                        1 => SGL_FLAG_WRITABLE,
                        _ => SGL_FLAG_ZERO_COPY,
                    };
                    let _ = sgl.push(SglSegment::new(phys, len, flags));
                }
                let _ = sgl.validate(&policy);

                let tag = u32::from(c.next_u16() % 64) + 1;
                let dir = if c.next_bool() {
                    DmaDirection::HostToDevice
                } else {
                    DmaDirection::DeviceToHost
                };
                if queue.submit(tag, &sgl, dir, now_us).is_ok() && inflight_tags.len() < 32 {
                    inflight_tags.push(tag);
                }
            }
            2 => {
                // Flush pending coalesced doorbell.
                let _ = queue.flush_doorbell();
            }
            3 => {
                // Complete an in-flight (or unknown) tag.
                let tag = if !inflight_tags.is_empty() && c.next_bool() {
                    inflight_tags[usize::from(c.next_u8()) % inflight_tags.len()]
                } else {
                    u32::from(c.next_u16() % 64)
                };
                let _ = queue.complete(DmaCompletion {
                    tag,
                    status: if c.next_u8() % 8 == 0 { 1 } else { 0 },
                    bytes_transferred: u64::from(c.next_u16()),
                    completed_at_us: now_us,
                });
            }
            4 => {
                // Quiesce or resume after hotswap.
                if c.next_bool() {
                    let _ = queue.begin_quiesce();
                } else {
                    let _ = queue.resume_after_hotswap();
                }
            }
            5 => {
                // Adapt polling mode via queue.
                let dec = queue.adapt_polling(
                    &mut ctrl,
                    u32::from(c.next_u16()),
                    u64::from(c.next_u16()),
                    u64::from(c.next_u16() % 1_000),
                );
                if dec.mode == PollMode::IrqSleep {
                    assert!(dec.irq_armed);
                } else if dec.mode == PollMode::BusyPoll {
                    assert!(!dec.irq_armed);
                }
            }
            _ => {
                // Direct controller telemetry update or force_irq_sleep.
                if c.next_u8() % 6 == 0 {
                    let dec = ctrl.force_irq_sleep();
                    assert_eq!(dec.mode, PollMode::IrqSleep);
                    assert!(dec.irq_armed);
                } else {
                    let _ = ctrl.update(PollTelemetrySample {
                        events_per_ms: u32::from(c.next_u16()),
                        queue_depth: u32::from(c.next_u8()),
                        idle_streak_us: u64::from(c.next_u16()),
                        dt_us: u64::from(c.next_u16() % 1_000),
                    });
                }
            }
        }

        // Queue & poll controller invariants.
        assert!(queue.inflight_count() <= queue.config().capacity);
        if queue.is_quiesced() {
            assert_eq!(queue.inflight_count(), 0);
            assert_eq!(queue.pending_doorbell(), 0);
            let mut probe = ScatterGatherList::new();
            let _ = probe.push(SglSegment::new(
                0x2000 * DMA_PAGE_SIZE,
                DMA_PAGE_SIZE as u32,
                SGL_FLAG_NONE,
            ));
            assert!(matches!(
                queue.submit(99_999, &probe, DmaDirection::HostToDevice, now_us),
                Err(DmaQueueError::QueueQuiesced)
            ));
        }
    }

    let _ = queue.stats();
    let _ = ctrl.stats();
}

/// Mode 2: `ZcPageOwnershipTable` & `ZcSplicePipe` zero-copy page-flipping,
/// exclusive `ReadWrite` page ownership invariant, zero byte-copy enforcement,
/// and leak-free revoke/abort/disconnect recovery.
fn fuzz_zc_pipe_splice(c: &mut ByteCursor<'_>) {
    let pd_src = PdId::new(10);
    let pd_dst = PdId::new(20);

    // Reject quarantine or identical-PD pipes.
    assert!(ZcSplicePipe::<8>::new(KERNEL_QUARANTINE_PD, pd_dst).is_err());
    assert!(ZcSplicePipe::<8>::new(pd_src, pd_src).is_err());

    let mut table: ZcPageOwnershipTable<64> = ZcPageOwnershipTable::new();
    let mut pipe: ZcSplicePipe<16> =
        ZcSplicePipe::new(pd_src, pd_dst).expect("distinct non-quarantine PDs must open pipe");

    let init_frames = usize::from(c.next_u8() % 16) + 4;
    for i in 0..init_frames {
        let frame = PhysPageFrame::from_pfn(0x100 + i as u64);
        let owner = if c.next_u8() % 5 == 0 { pd_dst } else { pd_src };
        let perm = if c.next_u8() % 6 == 0 {
            PagePerm::ReadOnly
        } else {
            PagePerm::ReadWrite
        };
        let _ = table.register_frame(frame, owner, perm);
    }

    let ops = usize::from(c.next_u8() % 36) + 8;
    for _ in 0..ops {
        match c.next_u8() % 7 {
            0 | 1 => {
                // Splice a batch of 1..=4 frames.
                let batch_len = usize::from(c.next_u8() % 4) + 1;
                let mut reqs = Vec::with_capacity(batch_len);
                for _ in 0..batch_len {
                    let pfn = 0x100 + u64::from(c.next_u8() % 24);
                    let frame = PhysPageFrame::from_pfn(pfn);
                    let req = if c.next_bool() {
                        SpliceFrameReq::full_page(frame)
                    } else {
                        let off = u32::from(c.next_u16() % 5_000);
                        let len = u32::from(c.next_u16() % 5_000);
                        SpliceFrameReq::slice(frame, off, len)
                    };
                    reqs.push(req);
                }
                let s_pd = if c.next_u8() % 10 == 0 { pd_dst } else { pd_src };
                let _ = pipe.splice_pages(&mut table, s_pd, pd_dst, &reqs);
            }
            2 => {
                // Accept single frame.
                let d_pd = if c.next_u8() % 10 == 0 { pd_src } else { pd_dst };
                let _ = pipe.accept_splice(&mut table, d_pd);
            }
            3 => {
                // Accept batch.
                let dummy = SpliceDesc {
                    frame: PhysPageFrame::from_pfn(0),
                    len: 0,
                    offset: 0,
                    src_pd: pd_src,
                    dst_pd: pd_dst,
                    epoch: 0,
                };
                let mut out = [dummy; 4];
                let want = usize::from(c.next_u8() % 4) + 1;
                let _ = pipe.accept_batch(&mut table, pd_dst, &mut out[..want]);
            }
            4 => {
                // Register or unregister a frame (tests aliasing & InTransit protection).
                let frame = PhysPageFrame::from_pfn(0x100 + u64::from(c.next_u8() % 32));
                if c.next_bool() {
                    let owner = match c.next_u8() % 3 {
                        0 => pd_src,
                        1 => pd_dst,
                        _ => KERNEL_QUARANTINE_PD,
                    };
                    let perm = match c.next_u8() % 3 {
                        0 => PagePerm::ReadWrite,
                        1 => PagePerm::ReadOnly,
                        _ => PagePerm::InTransit,
                    };
                    let _ = table.register_frame(frame, owner, perm);
                } else {
                    let owner = if c.next_bool() { pd_src } else { pd_dst };
                    let _ = table.unregister_frame(frame, owner);
                }
            }
            5 => {
                // Revoke all in-transit frames without closing pipe.
                let policy = if c.next_bool() {
                    RevokePolicy::ReturnToSource
                } else {
                    RevokePolicy::QuarantineZeroed
                };
                if pipe.revoke_in_transit(&mut table, policy).is_ok() {
                    assert_eq!(pipe.in_flight(), 0);
                }
            }
            _ => {
                // Test PhysPageFrame address validation & counts.
                let addr = u64::from(c.next_u16()) * u64::from(PAGE_SIZE_4K_U32)
                    + u64::from(c.next_u8() % 2);
                let _ = PhysPageFrame::from_phys_addr(addr);
                let _ = table.count_by_pd(pd_src);
                let _ = table.count_by_perm(PagePerm::InTransit);
                let _ = table.count_quarantined();
            }
        }

        // Core microkernel invariants after every op:
        table
            .verify_exclusive_rw_invariant()
            .expect("ZcPageOwnershipTable exclusive RW invariant must hold");
        assert_eq!(
            pipe.telemetry().bytes_copied,
            0,
            "zero-copy splice must never copy bytes"
        );
        assert_eq!(pipe.in_flight() + pipe.free_slots(), pipe.capacity());
    }

    // Exercise terminal disconnect / abort and confirm zero leaked in-transit frames.
    let policy = if c.next_bool() {
        RevokePolicy::ReturnToSource
    } else {
        RevokePolicy::QuarantineZeroed
    };
    if c.next_bool() {
        let _ = pipe.abort_splice(&mut table, policy);
    } else {
        let _ = pipe.disconnect_consumer(&mut table, policy);
    }
    assert_eq!(pipe.in_flight(), 0);
    assert_eq!(table.count_by_perm(PagePerm::InTransit), 0);
    table
        .verify_exclusive_rw_invariant()
        .expect("exclusive RW invariant must hold after pipe teardown");
}

/// Mode 3: `TlbShootdownBatcher` coalesced range invalidation, automatic
/// `FullAsidFlush` promotion, lazy idle-core flush deferral, and ack-barrier
/// safety across 12-bit PCID and 16-bit ASID modes.
fn fuzz_tlb_shootdown_batch(c: &mut ByteCursor<'_>) {
    let core_count = (c.next_u8() % 16) + 1; // 1..=16 cores
    let threshold = u64::from(c.next_u8() % 32) + 1;
    let width = if c.next_bool() {
        AsidWidth::Pcid12
    } else {
        AsidWidth::Asid16
    };

    let mut batcher = TlbShootdownBatcher::new(core_count, threshold, width)
        .expect("valid TlbShootdownBatcher config must initialize");

    // Bring initial cores online.
    for cid in 0..core_count {
        let asid = AsidId::new_asid(u16::from(c.next_u8() % 4) + 1);
        let state = match c.next_u8() % 3 {
            0 => CoreState::Active,
            1 => CoreState::IdleLazy,
            _ => CoreState::Offline,
        };
        let _ = batcher.set_core_state(cid, state, Some(asid));
    }

    let ops = usize::from(c.next_u8() % 40) + 8;
    for _ in 0..ops {
        let cid = c.next_u8() % (core_count + 2); // intentionally includes OOB core probes
        let asid_raw = if width == AsidWidth::Pcid12 && c.next_u8() % 8 != 0 {
            u16::from(c.next_u8() % 6) + 1
        } else {
            c.next_u16()
        };
        let asid = AsidId::new_asid(asid_raw);

        match c.next_u8() % 7 {
            0 => {
                let state = match c.next_u8() % 3 {
                    0 => CoreState::Active,
                    1 => CoreState::IdleLazy,
                    _ => CoreState::Offline,
                };
                let opt_asid = if c.next_bool() { Some(asid) } else { None };
                let _ = batcher.set_core_state(cid, state, opt_asid);
            }
            1 => {
                if c.next_bool() {
                    let _ = batcher.enter_idle_lazy(cid);
                } else {
                    let _ = batcher.set_core_offline(cid);
                }
            }
            2 | 3 => {
                let aligned = c.next_u8() % 6 != 0;
                let vaddr = if aligned {
                    (0x100 + u64::from(c.next_u8() % 64)) * PAGE_SIZE
                } else {
                    c.next_u64()
                };
                let pages = u64::from(c.next_u8() % 20);
                let _ = batcher.queue_page_invalidate(asid, vaddr, pages);
            }
            4 => {
                if let Ok(committed) = batcher.commit_shootdown(cid) {
                    // Initiator core must never send an IPI to itself.
                    assert_eq!(
                        committed.target_ipi_mask & (1u64 << cid),
                        0,
                        "initiator core must not be targeted by its own shootdown IPI"
                    );
                    assert_eq!(committed.target_ipi_mask & !batcher.core_mask_all(), 0);
                }
            }
            5 => {
                let _ = batcher.ack_shootdown(cid);
            }
            _ => {
                let _ = batcher.on_core_wake(cid, asid);
            }
        }

        // Mask & barrier invariants.
        let all_mask = batcher.core_mask_all();
        assert_eq!(batcher.pending_ack_mask() & !all_mask, 0);
        assert_eq!(batcher.deferred_stale_mask() & !all_mask, 0);
        assert_eq!(
            batcher.is_barrier_complete(),
            batcher.pending_ack_mask() == 0
        );
    }

    let _ = batcher.telemetry();
}

/// Mode 4: `RtDeadlineGuard` & `PriorityInheritanceTable` hard real-time budget
/// enforcement, transitive priority inheritance, deadlock-freedom cycle
/// rejection, and full structural invariant verification.
fn fuzz_rt_deadline_guard(c: &mut ByteCursor<'_>) {
    let mut guard = RtDeadlineGuard::new();

    let task_count = usize::from(c.next_u8() % 7) + 2; // 2..=8 tasks
    let mut tids = Vec::with_capacity(task_count);
    let mut now_us: u64 = 1_000;

    for i in 0..task_count {
        let tid = TaskId((i as u32) + 1);
        let prio = c.next_u8();
        if i % 2 == 0 {
            let budget = match c.next_u8() % 3 {
                0 => RtBudget::display_240hz(u64::from(c.next_u16() % 3_000) + 100),
                1 => RtBudget::audio_quantum(u64::from(c.next_u16() % 2_000) + 100),
                _ => {
                    let period = u64::from(c.next_u16() % 8_000) + 200;
                    let deadline = period;
                    let max_rt = (u64::from(c.next_u16()) % period).max(1);
                    RtBudget::new(period, max_rt, deadline)
                }
            };
            if let Ok(b) = budget {
                if guard.register_rt_task(tid, prio, b, now_us).is_ok() {
                    tids.push(tid);
                }
            }
        } else if guard.register_normal_task(tid, prio).is_ok() {
            tids.push(tid);
        }
    }

    let lock_count = usize::from(c.next_u8() % 5) + 2; // 2..=6 locks
    let mut lids = Vec::with_capacity(lock_count);
    for i in 0..lock_count {
        let lid = LockId((i as u32) + 1);
        if guard.register_lock(lid).is_ok() {
            lids.push(lid);
        }
    }

    let ops = usize::from(c.next_u8() % 44) + 8;
    for _ in 0..ops {
        now_us = now_us.saturating_add(u64::from(c.next_u16() % 1_500));
        let tid = if !tids.is_empty() && c.next_u8() % 12 != 0 {
            tids[usize::from(c.next_u8()) % tids.len()]
        } else {
            TaskId(u32::from(c.next_u8() % 16))
        };
        let lid = if !lids.is_empty() && c.next_u8() % 12 != 0 {
            lids[usize::from(c.next_u8()) % lids.len()]
        } else {
            LockId(u32::from(c.next_u8() % 16))
        };

        match c.next_u8() % 8 {
            0 | 1 => {
                // Attempt lock acquisition (triggers transitive PI or DeadlockDetected).
                let _ = guard.try_lock(tid, lid);
            }
            2 => {
                // Unlock & hand off to highest-priority waiter.
                let _ = guard.unlock(tid, lid);
            }
            3 => {
                // Cancel blocked wait and recompute inherited priorities.
                let _ = guard.pi_table_mut().cancel_wait(tid);
            }
            4 => {
                // Dynamically adjust base priority.
                let _ = guard.pi_table_mut().set_base_priority(tid, c.next_u8());
            }
            5 => {
                // Charge runtime against RT budget.
                let delta = u64::from(c.next_u16() % 2_500);
                let _ = guard.charge_runtime(tid, now_us, delta);
            }
            6 => {
                // Complete RT period job.
                let _ = guard.complete_job(tid, now_us);
            }
            _ => {
                // Replenish all RT periods & select next runnable task.
                let _ = guard.replenish_all(now_us);
                if let Some(next) = guard.next_runnable_task(now_us) {
                    assert!(
                        guard.pi_table().blocked_on(next).is_none(),
                        "next_runnable_task must never return a lock-blocked task"
                    );
                }
            }
        }

        // Priority-inheritance & deadlock-freedom invariant verification after every op:
        guard
            .verify_invariants()
            .expect("RtDeadlineGuard PI & deadlock-freedom invariants must hold");
    }

    let _ = guard.total_utilization_ppm();
    guard
        .verify_invariants()
        .expect("RtDeadlineGuard final invariants must hold");
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 6 {
        0 => fuzz_pe_core_scheduler(&mut cursor),
        1 => fuzz_adaptive_poll_dma(&mut cursor),
        2 => fuzz_zc_pipe_splice(&mut cursor),
        3 => fuzz_tlb_shootdown_batch(&mut cursor),
        4 => fuzz_rt_deadline_guard(&mut cursor),
        _ => {
            fuzz_pe_core_scheduler(&mut cursor);
            fuzz_adaptive_poll_dma(&mut cursor);
            fuzz_zc_pipe_splice(&mut cursor);
            fuzz_tlb_shootdown_batch(&mut cursor);
            fuzz_rt_deadline_guard(&mut cursor);
        }
    }
});
