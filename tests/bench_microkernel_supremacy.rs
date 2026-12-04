// SPDX-License-Identifier: GPL-3.0-only
//! Host-Side Compiled Release (`-O`) Microbenchmark Suite for SexOS Microkernel
//! Fast-Path IPC, Scheduling, Zero-Copy Splice, TLB Shootdown, and Zero-Reboot
//! Live Hotswap (`crates/sex-ipc-fast` & `crates/sex-hotswap`).
//!
//! Directly includes `crates/sex-ipc-fast/src/lib.rs` and
//! `crates/sex-hotswap/src/lib.rs` via `#[path = ...]` under `#![forbid(unsafe_code)]`.
//!
//! Benchmarks (9 tests, 11 structured `BENCH_METRIC` measurements):
//! 1. `bench_direct_switch_sync_ipc`                 — `call_reply_direct` + `reply_recv_direct` (ns/op & ops/sec)
//! 2. `bench_io_uring_batched_async_ipc`             — `submit_batch` + `process_sq` + `poll_completions` (ops/sec)
//! 3. `bench_pe_core_scheduler_edf_dispatch`         — P-core/E-core heterogeneous EDF dispatch (ns/op)
//! 4. `bench_per_core_slab_cap_alloc_free`           — Per-core lock-free slab & cap cache alloc/lookup/free (ns/op)
//! 5. `bench_zc_pipe_page_flip_splice`               — Zero-copy page-flipping splice (pages/sec, `bytes_copied == 0`)
//! 6. `bench_tlb_shootdown_coalesced_lazy_skip`      — Coalesced TLB shootdown + lazy idle skip (`ipis_saved`)
//! 7. `bench_sxsx_and_sxkc_capsule_sha256_roundtrip` — `SXSX` server & `SXKC` kernel capsule encode + SHA-256 verify + decode (µs)
//! 8. `bench_time_travel_snapshot_and_instant_rewind`— Time-Travel snapshot capture + `< 2 ms` instant rewind (µs)
//! 9. `bench_capability_membrane_o1_revocation`      — O(1) capability membrane revocation + denial check (ns/op)
//!
//! Run with:
//!   rustc --edition=2021 -O --test -D warnings tests/bench_microkernel_supremacy.rs -o /tmp/w44_l2_bench && /tmp/w44_l2_bench --nocapture

#![forbid(unsafe_code)]

extern crate alloc;

#[allow(dead_code)]
#[path = "../crates/sex-ipc-fast/src/lib.rs"]
pub mod sex_ipc_fast;

#[allow(dead_code)]
#[path = "../crates/sex-hotswap/src/lib.rs"]
pub mod sex_hotswap;

use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_hotswap::sxkc_kernel_capsule::{
    compute_capability_table_sha256, decode_kernel_capsule_verified, encode_kernel_capsule,
    KernelArch, PhysRangeKind, PreservedCapEntry, PreservedPd, PreservedTask, ReservedPhysRange,
    SxkcCapsule, SxkcHeader,
};
use sex_hotswap::sxsx_capsule::{
    decode_capsule, encode_capsule, hash_capability_set, SxsxCapsule,
};
use sex_hotswap::time_travel_snapshot::{capability_digest_from_mask, TimeTravelRing};

use sex_ipc_fast::capability_membrane::{MembraneRegistry, ObjectId};
use sex_ipc_fast::direct_switch_ipc::{
    CallOutcome, CapRights, CoreId, DirectSwitchEngine, ReplyRecvOutcome, ThreadState,
};
use sex_ipc_fast::io_uring_ipc_ring::{CqEntry, IoUringIpcEngine, SqEntry, SqFlags, SqOp};
use sex_ipc_fast::pe_core_scheduler::{CoreDescriptor, CoreKind, PeCoreScheduler, SchedClass};
use sex_ipc_fast::per_core_slab_cap::{CapPayload, PerCoreSlabPool, PoolConfig};
use sex_ipc_fast::tlb_shootdown_batch::{AsidId, AsidWidth, CoreState, TlbShootdownBatcher};
use sex_ipc_fast::zc_pipe_splice::{
    PagePerm, PdId as SplicePdId, PhysPageFrame, SpliceFrameReq, ZcPageOwnershipTable, ZcSplicePipe,
};

// ============================================================================
// 1. Direct-Switch Synchronous IPC (`call_reply_direct` + `reply_recv_direct`)
// ============================================================================

#[test]
fn bench_direct_switch_sync_ipc() {
    let mut engine = DirectSwitchEngine::new();
    let client_pd = engine.create_pd(10);
    let server_pd = engine.create_pd(20);

    let client = engine
        .create_thread(client_pd, CoreId(0), ThreadState::Running)
        .expect("create client thread");
    let server = engine
        .create_thread(server_pd, CoreId(0), ThreadState::Ready)
        .expect("create server thread");

    let ep = engine
        .create_endpoint(16, false)
        .expect("create sync IPC endpoint");
    let cap = engine
        .mint_cap(client_pd, ep, CapRights::CALL, 0xCAFE_BABE)
        .expect("mint call cap");

    engine.set_current_thread(server).expect("switch to server");
    engine
        .server_enter_recv(server, ep)
        .expect("park server in BlockedRecv");
    engine.set_current_thread(client).expect("switch to client");

    let req_payload = [0x11u64, 0x22, 0x33, 0x44, 0x55, 0x66];
    let rep_payload = [0xAAu64, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];

    // Warmup
    for _ in 0..1_000 {
        let out = engine
            .call_reply_direct(cap, req_payload, None)
            .expect("warmup call");
        let reply_cap = match out {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            CallOutcome::QueuedSlowPath { .. } => panic!("expected direct-switch fast path"),
        };
        let rep = engine
            .reply_recv_direct(reply_cap, rep_payload, ep)
            .expect("warmup reply_recv");
        assert!(matches!(rep, ReplyRecvOutcome::DirectSwitchToCaller { .. }));
    }

    let iters: u64 = 200_000;
    let t0 = Instant::now();
    for i in 0..iters {
        let mut req = req_payload;
        req[0] = i;
        let out = engine
            .call_reply_direct(black_box(cap), black_box(req), None)
            .expect("direct call");
        let reply_cap = match out {
            CallOutcome::DirectSwitch { reply_cap, .. } => reply_cap,
            CallOutcome::QueuedSlowPath { .. } => panic!("unexpected slow path"),
        };
        let rep = engine
            .reply_recv_direct(black_box(reply_cap), black_box(rep_payload), black_box(ep))
            .expect("direct reply_recv");
        black_box(rep);
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_op = total_ns / (iters as f64);
    let ops_per_sec = (iters as f64) / elapsed.as_secs_f64();

    let tel = engine.telemetry();
    assert!(tel.fast_path_calls >= iters);
    assert_eq!(tel.slow_path_calls, 0);

    println!(
        "BENCH_METRIC direct_switch_sync_ipc iters={} ns_per_op={:.2} ops_per_sec={:.0} fast_path_calls={} slow_path_calls={}",
        iters, ns_per_op, ops_per_sec, tel.fast_path_calls, tel.slow_path_calls
    );
}

// ============================================================================
// 2. `io_uring` Batched Async IPC Ring (`submit_batch` + `poll_completions`)
// ============================================================================

#[test]
fn bench_io_uring_batched_async_ipc() {
    let mut engine = IoUringIpcEngine::new(64, 64, 500).expect("create io_uring engine");
    const BATCH_SIZE: usize = 32;

    let mut sqes = [SqEntry::EMPTY; BATCH_SIZE];
    for (i, slot) in sqes.iter_mut().enumerate() {
        *slot = SqEntry::new(
            (i as u64) + 1,
            1,
            SqOp::Call,
            0,
            0,
            64,
            SqFlags::NONE,
        );
    }
    let mut cqes = [CqEntry::EMPTY; BATCH_SIZE];

    // Warmup
    for _ in 0..200 {
        let submitted = engine.submit_batch(&sqes).expect("warmup submit_batch");
        assert_eq!(submitted, BATCH_SIZE);
        let processed = engine.process_sq();
        assert_eq!(processed, BATCH_SIZE);
        let polled = engine.poll_completions(&mut cqes);
        assert_eq!(polled, BATCH_SIZE);
    }

    let batches: u64 = 10_000;
    let total_ops = batches * (BATCH_SIZE as u64);
    let t0 = Instant::now();
    for b in 0..batches {
        sqes[0].user_data = b;
        let submitted = engine
            .submit_batch(black_box(&sqes))
            .expect("submit_batch");
        let processed = engine.process_sq();
        let polled = engine.poll_completions(black_box(&mut cqes));
        debug_assert_eq!(submitted, BATCH_SIZE);
        debug_assert_eq!(processed, BATCH_SIZE);
        debug_assert_eq!(polled, BATCH_SIZE);
        black_box(cqes[0].user_data);
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_op = total_ns / (total_ops as f64);
    let ops_per_sec = (total_ops as f64) / elapsed.as_secs_f64();

    let tel = engine.telemetry();
    assert_eq!(tel.cq_overflow_count, 0);
    assert!(tel.sq_submitted >= total_ops);

    println!(
        "BENCH_METRIC io_uring_batched_async_ipc batches={} batch_size={} ops={} ns_per_op={:.2} ops_per_sec={:.0} cq_overflows={}",
        batches, BATCH_SIZE, total_ops, ns_per_op, ops_per_sec, tel.cq_overflow_count
    );
}

// ============================================================================
// 3. P-Core / E-Core Scheduler EDF Dispatch
// ============================================================================

#[test]
fn bench_pe_core_scheduler_edf_dispatch() {
    let topology = [
        CoreDescriptor { core_id: 0, kind: CoreKind::Performance, max_freq_mhz: 4800, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 1, kind: CoreKind::Performance, max_freq_mhz: 4800, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 2, kind: CoreKind::Performance, max_freq_mhz: 4800, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 3, kind: CoreKind::Performance, max_freq_mhz: 4800, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 4, kind: CoreKind::Efficiency,  max_freq_mhz: 3200, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 5, kind: CoreKind::Efficiency,  max_freq_mhz: 3200, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 6, kind: CoreKind::Efficiency,  max_freq_mhz: 3200, thermal_throttled: false, online: true },
        CoreDescriptor { core_id: 7, kind: CoreKind::Efficiency,  max_freq_mhz: 3200, thermal_throttled: false, online: true },
    ];
    let mut sched = PeCoreScheduler::from_topology(&topology).expect("create PE scheduler");

    // Admit 4 HardRealtime tasks pinned to P-core 0 (total RT util = 600 permille <= 800)
    // plus interactive UI and background efficiency tasks across the topology.
    let p0_mask = 1u64 << 0;
    let all_mask = 0xFFu64;
    let rt_specs = [
        (101u32, 4_166u64, 500u64, 2_000u64),
        (102u32, 2_666u64, 400u64, 1_500u64),
        (103u32, 8_000u64, 800u64, 4_000u64),
        (104u32, 10_000u64, 1_000u64, 5_000u64),
    ];
    for &(tid, period_us, runtime_us, deadline_us) in &rt_specs {
        let core = sched
            .admit_task(
                tid,
                SchedClass::HardRealtime {
                    period_us,
                    runtime_us,
                    deadline_us,
                },
                p0_mask,
                0,
            )
            .expect("admit RT task");
        assert_eq!(core, 0);
    }
    sched
        .admit_task(201, SchedClass::InteractiveUi, p0_mask, 0)
        .expect("admit UI task");
    sched
        .admit_task(301, SchedClass::BackgroundEfficiency, all_mask, 0)
        .expect("admit E-core task");

    // Warmup
    let mut now_us: u64 = 100;
    for _ in 0..1_000 {
        let picked = sched.pick_next_task(0, now_us).expect("warmup pick");
        assert!(picked.is_some());
        now_us += 500;
    }

    let iters: u64 = 100_000;
    let t0 = Instant::now();
    for i in 0..iters {
        now_us += 500;
        let picked = sched
            .pick_next_task(black_box(0), black_box(now_us))
            .expect("edf pick_next_task");
        let tid = picked.expect("at least one runnable task on P-core 0");
        if (i & 3) == 0 && tid < 200 {
            let _ = sched.complete_rt_period(tid, now_us);
        }
        black_box(tid);
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_op = total_ns / (iters as f64);
    let ops_per_sec = (iters as f64) / elapsed.as_secs_f64();

    println!(
        "BENCH_METRIC pe_core_scheduler_edf_dispatch iters={} ns_per_op={:.2} ops_per_sec={:.0} cores=8 rt_tasks=4",
        iters, ns_per_op, ops_per_sec
    );
}

// ============================================================================
// 4. Per-Core Lock-Free Slab & Capability Cache Alloc/Lookup/Free
// ============================================================================

#[test]
fn bench_per_core_slab_cap_alloc_free() {
    let cfg = PoolConfig::balanced(8, 2048);
    let mut pool = PerCoreSlabPool::new(cfg).expect("create per-core slab pool");
    let payload = CapPayload::new(0x1000, 0x42, 0x0F, 1, 7);

    // Warmup
    for _ in 0..1_000 {
        let h = pool.alloc(0, payload).expect("warmup alloc");
        let p = pool.lookup(0, h).expect("warmup lookup");
        assert_eq!(p.object_id, 0x1000);
        pool.free(0, h).expect("warmup free");
    }

    let iters: u64 = 200_000;
    let t0 = Instant::now();
    for i in 0..iters {
        let core = (i as usize) & 7;
        let p_in = CapPayload::new(i, 0x42, 0x0F, 1, 7);
        let handle = pool
            .alloc(black_box(core), black_box(p_in))
            .expect("local slab alloc");
        let resolved = pool
            .lookup(black_box(core), black_box(handle))
            .expect("cap cache lookup");
        debug_assert_eq!(resolved.object_id, i);
        let outcome = pool
            .free(black_box(core), black_box(handle))
            .expect("local slab free");
        black_box(outcome);
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_op = total_ns / (iters as f64);
    let ops_per_sec = (iters as f64) / elapsed.as_secs_f64();

    let agg = pool.aggregate_telemetry();
    assert!(agg.local_fast_allocs >= iters);
    assert!(agg.cache_hits >= iters);

    println!(
        "BENCH_METRIC per_core_slab_cap_alloc_free iters={} ns_per_op={:.2} ops_per_sec={:.0} local_fast_allocs={} cache_hits={}",
        iters, ns_per_op, ops_per_sec, agg.local_fast_allocs, agg.cache_hits
    );
}

// ============================================================================
// 5. Zero-Copy Page-Flipping Splice (`splice_pages` + `accept_splice`)
// ============================================================================

#[test]
fn bench_zc_pipe_page_flip_splice() {
    const BATCH_PAGES: usize = 16;
    let pd_a = SplicePdId(1);
    let pd_b = SplicePdId(2);

    let mut table: ZcPageOwnershipTable<64> = ZcPageOwnershipTable::new();
    let mut reqs = [SpliceFrameReq::full_page(PhysPageFrame(0)); BATCH_PAGES];
    for (i, req) in reqs.iter_mut().enumerate() {
        let frame = PhysPageFrame(0x10_0000 + (i as u64) * 4096);
        table
            .register_frame(frame, pd_a, PagePerm::ReadWrite)
            .expect("register source frame");
        *req = SpliceFrameReq::full_page(frame);
    }

    let mut pipe_a_to_b: ZcSplicePipe<32> = ZcSplicePipe::new(pd_a, pd_b).expect("pipe A->B");
    let mut pipe_b_to_a: ZcSplicePipe<32> = ZcSplicePipe::new(pd_b, pd_a).expect("pipe B->A");

    // Warmup
    for _ in 0..50 {
        let n = pipe_a_to_b
            .splice_pages(&mut table, pd_a, pd_b, &reqs)
            .expect("warmup splice A->B");
        assert_eq!(n, BATCH_PAGES);
        for _ in 0..BATCH_PAGES {
            let _ = pipe_a_to_b
                .accept_splice(&mut table, pd_b)
                .expect("warmup accept B");
        }
        let n2 = pipe_b_to_a
            .splice_pages(&mut table, pd_b, pd_a, &reqs)
            .expect("warmup splice B->A");
        assert_eq!(n2, BATCH_PAGES);
        for _ in 0..BATCH_PAGES {
            let _ = pipe_b_to_a
                .accept_splice(&mut table, pd_a)
                .expect("warmup accept A");
        }
    }

    let round_trips: u64 = 5_000;
    let total_pages = round_trips * 2 * (BATCH_PAGES as u64);
    let t0 = Instant::now();
    for _ in 0..round_trips {
        let n1 = pipe_a_to_b
            .splice_pages(&mut table, pd_a, pd_b, black_box(&reqs))
            .expect("splice A->B");
        debug_assert_eq!(n1, BATCH_PAGES);
        for _ in 0..BATCH_PAGES {
            let desc = pipe_a_to_b
                .accept_splice(&mut table, pd_b)
                .expect("accept B");
            black_box(desc.epoch);
        }

        let n2 = pipe_b_to_a
            .splice_pages(&mut table, pd_b, pd_a, black_box(&reqs))
            .expect("splice B->A");
        debug_assert_eq!(n2, BATCH_PAGES);
        for _ in 0..BATCH_PAGES {
            let desc = pipe_b_to_a
                .accept_splice(&mut table, pd_a)
                .expect("accept A");
            black_box(desc.epoch);
        }
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_page = total_ns / (total_pages as f64);
    let pages_per_sec = (total_pages as f64) / elapsed.as_secs_f64();

    let bytes_copied = pipe_a_to_b.telemetry().bytes_copied + pipe_b_to_a.telemetry().bytes_copied;
    assert_eq!(bytes_copied, 0, "zero-copy invariant violated");

    println!(
        "BENCH_METRIC zc_pipe_page_flip_splice batches={} batch_pages={} pages={} ns_per_page={:.2} pages_per_sec={:.0} bytes_copied={}",
        round_trips * 2,
        BATCH_PAGES,
        total_pages,
        ns_per_page,
        pages_per_sec,
        bytes_copied
    );
}

// ============================================================================
// 6. Coalesced TLB Shootdown Batching + Lazy Idle Skip (`ipis_saved`)
// ============================================================================

#[test]
fn bench_tlb_shootdown_coalesced_lazy_skip() {
    let mut batcher = TlbShootdownBatcher::new(16, 32, AsidWidth::Asid16).expect("create batcher");
    let asid = AsidId(7);

    // Cores 0..8 Active on ASID 7; cores 8..16 IdleLazy on ASID 7 (skipped with zero IPI).
    for c in 0..8u8 {
        batcher
            .set_core_state(c, CoreState::Active, Some(asid))
            .expect("set active core");
    }
    for c in 8..16u8 {
        batcher
            .set_core_state(c, CoreState::Active, Some(asid))
            .expect("init core");
        batcher.enter_idle_lazy(c).expect("enter idle lazy");
    }

    const PAGES_PER_BATCH: u64 = 16;
    let base_vaddr: u64 = 0x0000_7FFF_0000_0000;

    // Warmup
    for _ in 0..200 {
        for p in 0..PAGES_PER_BATCH {
            batcher
                .queue_page_invalidate(asid, base_vaddr + p * 4096, 1)
                .expect("warmup queue");
        }
        let committed = batcher.commit_shootdown(0).expect("warmup commit");
        assert_eq!(committed.target_ipi_mask, 0x00FE);
        for c in 1..8u8 {
            batcher.ack_shootdown(c).expect("warmup ack");
        }
        assert!(batcher.is_barrier_complete());
    }

    let batches: u64 = 50_000;
    let t0 = Instant::now();
    for b in 0..batches {
        let vbase = base_vaddr + (b & 0xFF) * 0x10_0000;
        for p in 0..PAGES_PER_BATCH {
            batcher
                .queue_page_invalidate(black_box(asid), black_box(vbase + p * 4096), 1)
                .expect("queue invalidate");
        }
        let committed = batcher.commit_shootdown(0).expect("commit shootdown");
        black_box(committed.target_ipi_mask);
        for c in 1..8u8 {
            let status = batcher.ack_shootdown(c).expect("ack shootdown");
            black_box(status);
        }
    }
    let elapsed = t0.elapsed();
    let total_ns = elapsed.as_secs_f64() * 1e9;
    let ns_per_batch = total_ns / (batches as f64);

    let tel = batcher.telemetry();
    let ipis_saved = tel.ipis_saved_lazy.saturating_add(tel.ipis_saved_coalesced);
    assert!(ipis_saved > tel.ipis_sent);

    println!(
        "BENCH_METRIC tlb_shootdown_coalesced_lazy_skip batches={} pages_per_batch={} active_cores=8 idle_lazy_cores=8 ns_per_batch={:.2} ipis_sent={} ipis_saved={} ipis_saved_lazy={} ipis_saved_coalesced={}",
        batches,
        PAGES_PER_BATCH,
        ns_per_batch,
        tel.ipis_sent,
        ipis_saved,
        tel.ipis_saved_lazy,
        tel.ipis_saved_coalesced
    );
}

// ============================================================================
// 7. `SXSX` Server Capsule & `SXKC` Kernel Capsule Encode + SHA-256 + Decode
// ============================================================================

#[test]
fn bench_sxsx_and_sxkc_capsule_sha256_roundtrip() {
    // 7a. SXSX v1 Server State Capsule (4 KiB state across 4 TLV sections)
    let caps = [0x01u64, 0x02, 0x04, 0x08, 0x10, 0x20];
    let cap_hash = hash_capability_set(&caps);
    let mut sxsx = SxsxCapsule::new(0x5345_5844_4953_5001, 42, 7, 1, 1, cap_hash);
    for tag in 1..=4u16 {
        let payload: Vec<u8> = (0..1024usize)
            .map(|i| ((i.wrapping_mul(31) ^ (tag as usize)) & 0xFF) as u8)
            .collect();
        sxsx.push_section(tag, payload).expect("push sxsx section");
    }

    let wire_sxsx_sample = encode_capsule(&sxsx).expect("encode sxsx");
    let wire_sxsx_len = wire_sxsx_sample.len();
    for _ in 0..50 {
        let enc = encode_capsule(&sxsx).expect("warmup sxsx enc");
        let dec = decode_capsule(&enc, 1, &cap_hash).expect("warmup sxsx dec");
        assert_eq!(dec.sections.len(), 4);
    }

    let sxsx_iters: u64 = 2_000;
    let t0 = Instant::now();
    for _ in 0..sxsx_iters {
        let enc = encode_capsule(black_box(&sxsx)).expect("sxsx encode");
        let dec = decode_capsule(black_box(&enc), 1, black_box(&cap_hash)).expect("sxsx decode");
        black_box(dec.header.generation_epoch);
    }
    let sxsx_elapsed = t0.elapsed();
    let us_per_sxsx = (sxsx_elapsed.as_secs_f64() * 1e6) / (sxsx_iters as f64);
    let sxsx_mb_s = ((wire_sxsx_len as f64) * (sxsx_iters as f64))
        / (1024.0 * 1024.0 * sxsx_elapsed.as_secs_f64());

    println!(
        "BENCH_METRIC sxsx_capsule_sha256_roundtrip payload_bytes=4096 wire_bytes={} iters={} us_per_capsule={:.2} throughput_mb_s={:.2}",
        wire_sxsx_len, sxsx_iters, us_per_sxsx, sxsx_mb_s
    );

    // 7b. SXKC v1 Live Microkernel State Capsule (16 PDs, 64 tasks, 128 caps, 8 phys ranges)
    let pds: Vec<PreservedPd> = (1..=16u64)
        .map(|i| PreservedPd {
            pd_id: i,
            root_pt_pa: 0x1000_0000 + i * 0x1000,
            pku_or_asid: i as u32,
            parent_pd: if i == 1 { 0 } else { 1 },
        })
        .collect();
    let tasks: Vec<PreservedTask> = (1..=64u64)
        .map(|i| PreservedTask {
            task_id: i,
            pd_id: ((i - 1) % 16) + 1,
            ip: 0x0000_4000_0000 + i * 0x100,
            sp: 0x0000_7FFF_0000 - i * 0x1000,
            priority: (i % 32) as u8,
            cpu_affinity_mask: 0xFF,
        })
        .collect();
    let cap_entries: Vec<PreservedCapEntry> = (1..=128u64)
        .map(|i| PreservedCapEntry {
            cap_id: i,
            owner_pd: ((i - 1) % 16) + 1,
            target_pd: ((i + 3) % 16) + 1,
            rights_mask: 0x0F,
        })
        .collect();
    let phys_ranges: Vec<ReservedPhysRange> = (0..8u64)
        .map(|i| ReservedPhysRange {
            base_pa: 0x2000_0000 + i * 0x0100_0000,
            len_bytes: 0x0040_0000,
            kind: match i % 4 {
                0 => PhysRangeKind::UserPd,
                1 => PhysRangeKind::DmaBuffer,
                2 => PhysRangeKind::Framebuffer,
                _ => PhysRangeKind::SxkcCapsule,
            },
        })
        .collect();

    let cap_table_sha = compute_capability_table_sha256(&cap_entries);
    let sxkc = SxkcCapsule {
        header: SxkcHeader {
            arch: KernelArch::X86_64,
            abi_version: 1,
            old_kernel_epoch: 43,
            new_kernel_epoch: 44,
            monotonic_ns: 9_876_543_210,
            tsc_or_cntpct: 12_345_678_900,
            freq_hz: 3_000_000_000,
            capability_table_sha256: cap_table_sha,
        },
        pds,
        tasks,
        caps: cap_entries,
        phys_ranges,
    };

    let wire_sxkc_sample = encode_kernel_capsule(&sxkc).expect("encode sxkc");
    let wire_sxkc_len = wire_sxkc_sample.len();
    for _ in 0..30 {
        let enc = encode_kernel_capsule(&sxkc).expect("warmup sxkc enc");
        let dec = decode_kernel_capsule_verified(&enc, KernelArch::X86_64, 43, &cap_table_sha)
            .expect("warmup sxkc dec");
        assert_eq!(dec.tasks.len(), 64);
    }

    let sxkc_iters: u64 = 1_000;
    let t1 = Instant::now();
    for _ in 0..sxkc_iters {
        let enc = encode_kernel_capsule(black_box(&sxkc)).expect("sxkc encode");
        let dec = decode_kernel_capsule_verified(
            black_box(&enc),
            KernelArch::X86_64,
            43,
            black_box(&cap_table_sha),
        )
        .expect("sxkc decode");
        black_box(dec.header.new_kernel_epoch);
    }
    let sxkc_elapsed = t1.elapsed();
    let us_per_sxkc = (sxkc_elapsed.as_secs_f64() * 1e6) / (sxkc_iters as f64);
    let sxkc_mb_s = ((wire_sxkc_len as f64) * (sxkc_iters as f64))
        / (1024.0 * 1024.0 * sxkc_elapsed.as_secs_f64());

    println!(
        "BENCH_METRIC sxkc_kernel_capsule_sha256_roundtrip pds=16 tasks=64 caps=128 wire_bytes={} iters={} us_per_capsule={:.2} throughput_mb_s={:.2}",
        wire_sxkc_len, sxkc_iters, us_per_sxkc, sxkc_mb_s
    );
}

// ============================================================================
// 8. Time-Travel Snapshot Capture + `< 2 ms` Instant Rewind Latency
// ============================================================================

#[test]
fn bench_time_travel_snapshot_and_instant_rewind() {
    let cap_digest = capability_digest_from_mask(0x000F_FFFF, b"sexdisplay-v44");
    let payload: Vec<u8> = (0..4096usize)
        .map(|i| ((i.wrapping_mul(17) ^ 0x5A) & 0xFF) as u8)
        .collect();

    // 8a. Snapshot capture throughput & latency (includes FIPS 180-4 SHA-256)
    let mut ring = TimeTravelRing::with_capacity("sexdisplay", 16, 16 * 8192)
        .expect("create time-travel ring");
    for g in 0..20u64 {
        ring.capture_snapshot(g, g * 1_000, payload.clone(), cap_digest, "warmup")
            .expect("warmup capture");
    }

    let capture_iters: u64 = 1_000;
    let t0 = Instant::now();
    for i in 0..capture_iters {
        let entry = ring
            .capture_snapshot(
                100 + i,
                100_000 + i * 1_000,
                black_box(payload.clone()),
                black_box(cap_digest),
                "frame-checkpoint",
            )
            .expect("capture_snapshot");
        black_box(entry.snapshot_id);
    }
    let cap_elapsed = t0.elapsed();
    let us_per_capture = (cap_elapsed.as_secs_f64() * 1e6) / (capture_iters as f64);
    let cap_mb_s = ((payload.len() as f64) * (capture_iters as f64))
        / (1024.0 * 1024.0 * cap_elapsed.as_secs_f64());

    println!(
        "BENCH_METRIC time_travel_snapshot_capture payload_bytes={} iters={} us_per_capture={:.2} throughput_mb_s={:.2}",
        payload.len(),
        capture_iters,
        us_per_capture,
        cap_mb_s
    );

    // 8b. Instant rewind latency (`< 2,000 us` SLA verified on real wall-clock)
    let mut rewind_ring = TimeTravelRing::with_capacity("sexdisplay", 8, 8 * 8192)
        .expect("create rewind ring");
    let mut target_id = 0u64;
    for g in 1..=8u64 {
        let e = rewind_ring
            .capture_snapshot(g, g * 1_000, payload.clone(), cap_digest, "ckpt")
            .expect("seed snapshot");
        if g == 4 {
            target_id = e.snapshot_id;
        }
    }

    let rewind_iters: u64 = 1_000;
    let mut rewind_total = Duration::ZERO;
    for _ in 0..rewind_iters {
        let tr = Instant::now();
        let receipt = rewind_ring
            .rewind_to(black_box(target_id), black_box(cap_digest), 50)
            .expect("instant rewind_to");
        rewind_total += tr.elapsed();
        black_box(receipt.target_snapshot_id);

        // Step forward back to latest outside the rewind timer so every iteration
        // rewinds across 4 live snapshots with SHA-256 + capability verification.
        for _ in 0..4 {
            rewind_ring
                .step_forward(cap_digest, 20)
                .expect("step_forward");
        }
    }
    let us_per_rewind = (rewind_total.as_secs_f64() * 1e6) / (rewind_iters as f64);
    let sla_budget_us = 2_000.0;
    let pct_budget = (us_per_rewind / sla_budget_us) * 100.0;
    assert!(
        us_per_rewind < sla_budget_us,
        "Time-Travel instant rewind exceeded 2 ms SLA: {:.2} us",
        us_per_rewind
    );

    println!(
        "BENCH_METRIC time_travel_instant_rewind payload_bytes={} iters={} us_per_rewind={:.2} sla_budget_us=2000 pct_budget={:.2}%",
        payload.len(),
        rewind_iters,
        us_per_rewind,
        pct_budget
    );
}

// ============================================================================
// 9. O(1) Capability Membrane Revocation + Instant Denial Check
// ============================================================================

#[test]
fn bench_capability_membrane_o1_revocation() {
    let mut reg = MembraneRegistry::new();
    let root = reg
        .create_root_membrane(0xFFFF_FFFF)
        .expect("create root membrane");

    const BATCH: usize = 64;
    let rounds: u64 = 2_000;
    let total_ops = rounds * (BATCH as u64);

    let mut sub_ids = [root; BATCH];
    let mut caps = Vec::with_capacity(BATCH);
    let mut revoke_and_check_dur = Duration::ZERO;

    for r in 0..rounds {
        caps.clear();
        for (i, slot) in sub_ids.iter_mut().enumerate() {
            let sub = reg
                .derive_sub_membrane(root, 0x0000_FFFF)
                .expect("derive sub-membrane");
            let cap = reg
                .delegate_cap(sub, ObjectId(r * 1000 + (i as u64) + 1), 0x00FF)
                .expect("delegate cap");
            *slot = sub;
            caps.push(cap);
        }

        let t0 = Instant::now();
        for i in 0..BATCH {
            let new_gen = reg
                .revoke_membrane(black_box(sub_ids[i]))
                .expect("O(1) revoke_membrane");
            black_box(new_gen);
            let check = reg.validate_cap(black_box(&caps[i]), 0x0001);
            debug_assert!(check.is_err());
            let _ = black_box(check);
        }
        revoke_and_check_dur += t0.elapsed();
    }

    let total_ns = revoke_and_check_dur.as_secs_f64() * 1e9;
    let ns_per_op = total_ns / (total_ops as f64);
    let ops_per_sec = (total_ops as f64) / revoke_and_check_dur.as_secs_f64();

    let tel = reg.telemetry();
    assert_eq!(tel.revocations, total_ops);
    assert_eq!(tel.denied_revoked, total_ops);

    println!(
        "BENCH_METRIC capability_membrane_o1_revocation iters={} ns_per_op={:.2} ops_per_sec={:.0} revocations={} denied_revoked={}",
        total_ops, ns_per_op, ops_per_sec, tel.revocations, tel.denied_revoked
    );
}
