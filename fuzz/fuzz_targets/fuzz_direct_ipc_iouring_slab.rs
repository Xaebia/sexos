// SPDX-License-Identifier: GPL-3.0-only
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use libfuzzer_sys::fuzz_target;

// ---------------------------------------------------------------------------
// Wave 43 L10: Wave 42 High-Performance IPC & Slab Fuzzing
//   - crates/sex-ipc-fast/src/direct_switch_ipc.rs
//   - crates/sex-ipc-fast/src/io_uring_ipc_ring.rs
//   - crates/sex-ipc-fast/src/per_core_slab_cap.rs
// ---------------------------------------------------------------------------

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/direct_switch_ipc.rs"]
mod direct_switch_ipc;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/io_uring_ipc_ring.rs"]
mod io_uring_ipc_ring;

#[allow(dead_code, unused_imports)]
#[path = "../../crates/sex-ipc-fast/src/per_core_slab_cap.rs"]
mod per_core_slab_cap;

use direct_switch_ipc::{
    CallOutcome, CapId, CapRights, CoreId, DirectSwitchEngine, EndpointId, PdId, ReplyCap,
    ReplyRecvOutcome, ServerRecvOutcome, ThreadId, ThreadState,
};
use io_uring_ipc_ring::{
    CqEntry, CqStatus, IoUringIpcEngine, SqEntry, SqFlags, SqOp, SqPollState,
    MAX_CQ_OVERFLOW_BACKLOG, MAX_IN_FLIGHT, MAX_REGISTERED_BUFS,
};
use per_core_slab_cap::{
    CapHandle, CapPayload, PerCoreSlabPool, PoolConfig, BPS_SCALE, RETIRED_GENERATION,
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

/// Mode 0: `DirectSwitchEngine` synchronous direct-switch IPC fast-path,
/// one-shot `ReplyCap` anti-replay/anti-forgery, capability revocation, and
/// structural invariant verification.
fn fuzz_direct_switch_ipc(c: &mut ByteCursor<'_>) {
    let mut engine = DirectSwitchEngine::new();

    let pd_count = usize::from(c.next_u8() % 4) + 2;
    let mut pds = Vec::with_capacity(pd_count);
    for i in 0..pd_count {
        pds.push(engine.create_pd((i as u16) + 1));
    }

    let thread_count = usize::from(c.next_u8() % 5) + 2;
    let mut threads = Vec::with_capacity(thread_count);
    for i in 0..thread_count {
        let pd = pds[i % pd_count];
        let core = CoreId(u16::from(c.next_u8() % 2));
        let init_state = if i == 0 {
            ThreadState::Running
        } else {
            ThreadState::Ready
        };
        if let Ok(tid) = engine.create_thread(pd, core, init_state) {
            threads.push(tid);
        }
    }

    let ep_count = usize::from(c.next_u8() % 3) + 1;
    let mut endpoints = Vec::with_capacity(ep_count);
    for _ in 0..ep_count {
        let depth = usize::from(c.next_u8() % 8) + 1;
        let cross_core = c.next_bool();
        if let Ok(ep) = engine.create_endpoint(depth, cross_core) {
            endpoints.push(ep);
        }
    }

    let mut caps: Vec<CapId> = Vec::new();
    for &pd in &pds {
        for &ep in &endpoints {
            let rights = CapRights::from_bits_truncate(c.next_u8() | CapRights::CALL.bits());
            let badge = u64::from(c.next_u16());
            if let Ok(cap_id) = engine.mint_cap(pd, ep, rights, badge) {
                caps.push(cap_id);
            }
        }
    }

    let mut reply_caps: Vec<ReplyCap> = Vec::new();
    let ops = usize::from(c.next_u8() % 40) + 8;

    for _ in 0..ops {
        let op = c.next_u8() % 8;
        match op {
            0 => {
                // Switch active current_thread.
                let tid = threads[usize::from(c.next_u8()) % threads.len()];
                let _ = engine.set_current_thread(tid);
            }
            1 => {
                // Server enters BlockedRecv on an endpoint.
                let tid = threads[usize::from(c.next_u8()) % threads.len()];
                let ep = endpoints[usize::from(c.next_u8()) % endpoints.len()];
                if let Ok(ServerRecvOutcome::ReceivedQueued { reply_cap, .. }) =
                    engine.server_enter_recv(tid, ep)
                {
                    if reply_caps.len() < 16 {
                        reply_caps.push(reply_cap);
                    }
                }
            }
            2 | 3 => {
                // Synchronous Call (fast path direct-switch or slow path FIFO).
                if !caps.is_empty() {
                    let cap = if c.next_u8() % 12 == 0 {
                        CapId(c.next_u32() % 32)
                    } else {
                        caps[usize::from(c.next_u8()) % caps.len()]
                    };
                    let payload = [
                        c.next_u64(),
                        u64::from(c.next_u32()),
                        u64::from(c.next_u16()),
                        u64::from(c.next_u8()),
                        0xCAFE_BABE,
                        0x1337,
                    ];
                    let grant = if c.next_bool() && !caps.is_empty() {
                        Some(caps[usize::from(c.next_u8()) % caps.len()])
                    } else {
                        None
                    };
                    if let Ok(CallOutcome::DirectSwitch { reply_cap, .. }) =
                        engine.call_reply_direct(cap, payload, grant)
                    {
                        if reply_caps.len() < 16 {
                            reply_caps.push(reply_cap);
                        }
                    }
                }
            }
            4 => {
                // Atomic ReplyRecv with either a saved or forged ReplyCap.
                let ep = endpoints[usize::from(c.next_u8()) % endpoints.len()];
                let rcap = if !reply_caps.is_empty() && c.next_u8() % 5 != 0 {
                    let idx = usize::from(c.next_u8()) % reply_caps.len();
                    reply_caps[idx]
                } else {
                    ReplyCap {
                        token: c.next_u64(),
                        caller: ThreadId(u32::from(c.next_u8() % 8)),
                        server: ThreadId(u32::from(c.next_u8() % 8)),
                        endpoint: EndpointId(u32::from(c.next_u8() % 4)),
                        endpoint_generation: u64::from(c.next_u8() % 4) + 1,
                        cap_id: CapId(u32::from(c.next_u8() % 16)),
                        cap_generation: u64::from(c.next_u8() % 4) + 1,
                        caller_generation: u64::from(c.next_u8() % 4) + 1,
                        rights: CapRights::REPLY,
                    }
                };
                let reply_payload = [
                    u64::from(c.next_u32()),
                    u64::from(c.next_u16()),
                    0,
                    0,
                    0,
                    0,
                ];
                match engine.reply_recv_direct(rcap, reply_payload, ep) {
                    Ok(ReplyRecvOutcome::RepliedAndDequeuedNext {
                        next_reply_cap, ..
                    }) => {
                        // Consumed one-shot ReplyCap must not succeed a second time.
                        assert!(
                            engine.reply_recv_direct(rcap, reply_payload, ep).is_err(),
                            "one-shot ReplyCap must reject replay"
                        );
                        if reply_caps.len() < 16 {
                            reply_caps.push(next_reply_cap);
                        }
                    }
                    Ok(ReplyRecvOutcome::DirectSwitchToCaller { .. }) => {
                        assert!(
                            engine.reply_recv_direct(rcap, reply_payload, ep).is_err(),
                            "one-shot ReplyCap must reject replay after direct switch"
                        );
                    }
                    Err(_) => {}
                }
            }
            5 => {
                // Mint additional capability.
                if caps.len() < 24 {
                    let pd = pds[usize::from(c.next_u8()) % pds.len()];
                    let ep = endpoints[usize::from(c.next_u8()) % endpoints.len()];
                    let rights = CapRights::from_bits_truncate(c.next_u8());
                    if let Ok(cid) = engine.mint_cap(pd, ep, rights, u64::from(c.next_u16())) {
                        caps.push(cid);
                    }
                }
            }
            6 => {
                // Revoke a capability.
                if !caps.is_empty() {
                    let cid = caps[usize::from(c.next_u8()) % caps.len()];
                    let _ = engine.revoke_cap(cid);
                }
            }
            _ => {
                // Revoke endpoint generation.
                let ep = endpoints[usize::from(c.next_u8()) % endpoints.len()];
                let _ = engine.revoke_endpoint_generation(ep);
            }
        }

        engine
            .verify_invariants()
            .expect("DirectSwitchEngine structural invariants must hold after every op");
    }

    // Exercise invalid IDs and telemetry readers.
    let _ = engine.create_thread(PdId(999), CoreId(0), ThreadState::Ready);
    let _ = engine.create_endpoint(0, false);
    let tel = engine.telemetry();
    let _ = tel.total_fast_path_ops();
    let _ = tel.total_slow_path_ops();
    let _ = tel.avg_fast_path_cycles();
    let _ = tel.avg_fast_path_ns();
    assert!(tel.fast_path_ratio_permille() <= 1_000);
    let _ = engine.runqueue_len();
    engine
        .verify_invariants()
        .expect("DirectSwitchEngine final invariants must hold");
}

/// Mode 1: `IoUringIpcEngine` batched submission/completion rings, `u32` cursor
/// wraparound, `IO_LINK` failure cancellation, `DRAIN` barriers, fixed-buffer
/// epoch revocation, `SQPOLL` idle/wake hysteresis, and CQ overflow backlog.
fn fuzz_io_uring_ipc_ring(c: &mut ByteCursor<'_>) {
    let sq_cap = 1usize << (usize::from(c.next_u8() % 4) + 2); // 4, 8, 16, 32
    let cq_cap = 1usize << (usize::from(c.next_u8() % 4) + 2); // 4, 8, 16, 32
    let idle_timeout_us = u64::from(c.next_u16() % 4_000) + 100;
    let sq_cursor = if c.next_bool() {
        u32::MAX.wrapping_sub(u32::from(c.next_u8() % 8))
    } else {
        c.next_u32()
    };
    let cq_cursor = if c.next_bool() {
        u32::MAX.wrapping_sub(u32::from(c.next_u8() % 8))
    } else {
        c.next_u32()
    };

    let mut engine = IoUringIpcEngine::with_initial_cursors(
        sq_cap,
        cq_cap,
        idle_timeout_us,
        sq_cursor,
        cq_cursor,
    )
    .expect("valid power-of-two SQ/CQ capacities must initialize");

    // Pre-register a few fixed buffers.
    let init_bufs = usize::from(c.next_u8() % 4) + 1;
    for i in 0..init_bufs {
        let base = 0x1000_0000u64 + (i as u64) * 0x1_0000;
        let len = (u32::from(c.next_u8() % 16) + 1) * 4096;
        let _ = engine
            .buf_table_mut()
            .register(i as u16, base, len, true, c.next_bool());
    }

    let mut now_us: u64 = 1_000;
    let mut next_ud: u64 = 1;
    let mut tracked_ud: Vec<u64> = Vec::new();
    let ops = usize::from(c.next_u8() % 40) + 8;

    for _ in 0..ops {
        let op = c.next_u8() % 8;
        match op {
            0 | 1 => {
                // Submit a batch of 1..=6 SQEs.
                let batch_len = usize::from(c.next_u8() % 6) + 1;
                let mut batch = Vec::with_capacity(batch_len);
                for _ in 0..batch_len {
                    let ud = next_ud;
                    next_ud = next_ud.wrapping_add(1);
                    let ep = u32::from(c.next_u8() % 5); // 0 intentionally exercises invalid endpoint
                    let sq_op = match c.next_u8() % 5 {
                        0 => SqOp::Call,
                        1 => SqOp::Notify,
                        2 => SqOp::ReadFixed,
                        3 => SqOp::WriteFixed,
                        _ => SqOp::Splice,
                    };
                    let buf_idx = u16::from(c.next_u8() % 8);
                    let offset = u32::from(c.next_u16());
                    let len = u32::from(c.next_u16());
                    let flags = SqFlags::from_bits(u32::from(c.next_u8() & 0x7));
                    let mut entry = SqEntry::new(ud, ep, sq_op, buf_idx, offset, len, flags);
                    if c.next_bool() {
                        entry = entry.with_cap_epoch(u64::from(c.next_u8() % 4));
                    }
                    batch.push(entry);
                    if tracked_ud.len() < 32 {
                        tracked_ud.push(ud);
                    }
                }
                let _ = engine.submit_batch(&batch);
            }
            2 => {
                // Synchronous SQ processing (default or custom handler).
                if c.next_bool() {
                    let _ = engine.process_sq();
                } else {
                    let mode_bit = c.next_u8();
                    let _ = engine.process_sq_with(|sqe| {
                        if (sqe.user_data as u8 ^ mode_bit) % 5 == 0 {
                            Err(CqStatus::IoError)
                        } else {
                            Ok(sqe.len)
                        }
                    });
                }
            }
            3 => {
                // Async dispatch into in-flight slots.
                let _ = engine.dispatch_sq_async();
            }
            4 => {
                // Complete an in-flight async op.
                let ud = if !tracked_ud.is_empty() && c.next_bool() {
                    tracked_ud[usize::from(c.next_u8()) % tracked_ud.len()]
                } else {
                    c.next_u64()
                };
                let status = match c.next_u8() % 4 {
                    0 => CqStatus::Ok,
                    1 => CqStatus::IoError,
                    2 => CqStatus::Cancelled,
                    _ => CqStatus::BufOutOfBounds,
                };
                let _ = engine.complete_in_flight(ud, status, u32::from(c.next_u16()));
            }
            5 => {
                // Poll completions from CQ (and drain overflow backlog).
                let want = usize::from(c.next_u8() % 12) + 1;
                let mut out = [CqEntry::EMPTY; 16];
                let drained = engine.poll_completions(&mut out[..want]);
                assert!(drained <= want);
            }
            6 => {
                // Tick SQPOLL clock.
                if c.next_u8() % 10 == 0 {
                    // Non-monotonic clock probe.
                    let _ = engine.tick_sqpoll(now_us.saturating_sub(50));
                } else {
                    now_us = now_us.saturating_add(u64::from(c.next_u16() % 2_000));
                    let _ = engine.tick_sqpoll(now_us);
                }
            }
            _ => {
                // Mutate fixed-buffer table or advance capability epoch.
                match c.next_u8() % 3 {
                    0 => {
                        let idx = u16::from(c.next_u8() % (MAX_REGISTERED_BUFS as u8 + 2));
                        let base = if c.next_u8() % 8 == 0 {
                            0
                        } else {
                            0x2000_0000u64 + u64::from(idx) * 0x1000
                        };
                        let len = u32::from(c.next_u16());
                        let _ = engine.buf_table_mut().register(
                            idx,
                            base,
                            len,
                            c.next_bool(),
                            c.next_bool(),
                        );
                    }
                    1 => {
                        let idx = u16::from(c.next_u8() % (MAX_REGISTERED_BUFS as u8 + 2));
                        let _ = engine.buf_table_mut().unregister(idx);
                    }
                    _ => {
                        let _ = engine.buf_table_mut().advance_epoch();
                    }
                }
            }
        }

        // Ring accounting & state invariants.
        assert_eq!(
            engine.sq().len() + engine.sq().free_slots(),
            engine.sq().capacity()
        );
        assert_eq!(
            engine.cq().len() + engine.cq().free_slots(),
            engine.cq().capacity()
        );
        assert!(engine.in_flight_count() <= MAX_IN_FLIGHT);
        assert!(engine.overflow_backlog_len() <= MAX_CQ_OVERFLOW_BACKLOG);
        if engine.sqpoll_state() == SqPollState::IdleSleep {
            assert!(
                engine.needs_wakeup(),
                "IdleSleep SQPOLL state must advertise NEEDS_WAKEUP"
            );
        }
    }

    let _ = engine.telemetry();
}

/// Mode 2: `PerCoreSlabPool` lock-free per-core magazines, generation-tagged
/// ABA-safe `CapHandle`s, cross-core remote-free inboxes, O(1) lookup cache,
/// generation retirement, and exact slot-conservation accounting.
fn fuzz_per_core_slab_cap(c: &mut ByteCursor<'_>) {
    // Also exercise arbitrary PoolConfig validation.
    let probe_cfg = PoolConfig {
        num_cores: usize::from(c.next_u8() % 70),
        total_slots: usize::from(c.next_u8() % 64),
        initial_local_slots: usize::from(c.next_u8() % 32),
        magazine_capacity: usize::from(c.next_u8() % 32),
        refill_batch: usize::from(c.next_u8() % 16),
        remote_inbox_capacity: usize::from(c.next_u8() % 32),
        lookup_cache_size: usize::from(c.next_u8() % 32),
    };
    let _ = probe_cfg.validate();

    let num_cores = usize::from(c.next_u8() % 6) + 1; // 1..=6 cores
    let total_slots = usize::from(c.next_u8() % 48) + 8; // 8..=55 slots
    let cfg = PoolConfig::balanced(num_cores, total_slots);
    let mut pool = PerCoreSlabPool::new(cfg).expect("balanced PoolConfig must succeed");

    let mut handles: Vec<CapHandle> = Vec::new();
    let ops = usize::from(c.next_u8() % 56) + 8;

    for _ in 0..ops {
        let core_id = usize::from(c.next_u8()) % num_cores;
        match c.next_u8() % 8 {
            0 | 1 => {
                // Allocate on core_id.
                let payload = CapPayload::new(
                    c.next_u64(),
                    u64::from(c.next_u32()),
                    u32::from(c.next_u16()),
                    c.next_u16(),
                    u32::from(c.next_u8()),
                );
                if let Ok(handle) = pool.alloc(core_id, payload) {
                    assert!(handle.is_well_formed());
                    assert!(!handle.is_retired());
                    // Immediate lookup of a freshly allocated handle must succeed.
                    let looked = pool
                        .lookup(core_id, handle)
                        .expect("freshly allocated CapHandle must resolve");
                    assert_eq!(looked, payload);
                    if handles.len() < 48 {
                        handles.push(handle);
                    }
                }
            }
            2 => {
                // Lookup a tracked or forged CapHandle from any core.
                let handle = if !handles.is_empty() && c.next_u8() % 6 != 0 {
                    handles[usize::from(c.next_u8()) % handles.len()]
                } else {
                    CapHandle::new(
                        u32::from(c.next_u8() % 64),
                        u32::from(c.next_u8() % 8),
                        c.next_u8() % 8,
                    )
                };
                let _ = pool.lookup(core_id, handle);
            }
            3 => {
                // Free (local or cross-core remote) + double-free rejection check.
                if !handles.is_empty() {
                    let h = handles[usize::from(c.next_u8()) % handles.len()];
                    if pool.free(core_id, h).is_ok() {
                        // A freed handle must fail subsequent lookup AND double-free.
                        assert!(
                            pool.lookup(core_id, h).is_err(),
                            "freed CapHandle must fail lookup (ABA protection)"
                        );
                        assert!(
                            pool.free(core_id, h).is_err(),
                            "double-free of CapHandle must be rejected"
                        );
                    }
                }
            }
            4 => {
                // Revoke capability handle.
                if !handles.is_empty() {
                    let h = handles[usize::from(c.next_u8()) % handles.len()];
                    if pool.revoke(core_id, h).is_ok() {
                        assert!(
                            pool.lookup(core_id, h).is_err(),
                            "revoked CapHandle must fail lookup"
                        );
                    }
                }
            }
            5 => {
                // Drain remote-free inbox on core_id.
                let _ = pool.drain_remote_frees(core_id);
            }
            6 => {
                // Rebalance excess local slots back to central pool.
                let target = usize::from(c.next_u8() % 16);
                let _ = pool.rebalance_core_to_central(core_id, target);
            }
            _ => {
                // Stress generation fast-forward near RETIRED_GENERATION.
                let slot_id = u32::from(c.next_u8()) % (total_slots as u32);
                let new_gen = if c.next_bool() {
                    RETIRED_GENERATION.saturating_sub(u32::from(c.next_u8() % 3))
                } else {
                    u32::from(c.next_u16()).max(2)
                };
                let _ = pool.fast_forward_generation(slot_id, new_gen);
                let _ = pool.slot_info(slot_id);
            }
        }

        // Conservation invariant: active + local_free + central_free + remote_pending + retired == total_slots.
        let summary = pool.capacity_summary();
        assert!(
            summary.accounting_consistent(),
            "PerCoreSlabPool slot accounting must remain conserved: {summary:?}"
        );
    }

    let agg = pool.aggregate_telemetry();
    assert!(u64::from(agg.local_alloc_hit_rate_bps()) <= BPS_SCALE);
    assert!(u64::from(agg.cache_hit_rate_bps()) <= BPS_SCALE);
    assert!(u64::from(agg.central_contention_rate_bps()) <= BPS_SCALE);
    let _ = agg.total_allocs();
    let _ = pool.central_free_len();
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_INPUT_LEN {
        return;
    }

    let mode = data[0];
    let mut cursor = ByteCursor::new(&data[1..]);

    match mode % 4 {
        0 => fuzz_direct_switch_ipc(&mut cursor),
        1 => fuzz_io_uring_ipc_ring(&mut cursor),
        2 => fuzz_per_core_slab_cap(&mut cursor),
        _ => {
            fuzz_direct_switch_ipc(&mut cursor);
            fuzz_io_uring_ipc_ring(&mut cursor);
            fuzz_per_core_slab_cap(&mut cursor);
        }
    }
});
