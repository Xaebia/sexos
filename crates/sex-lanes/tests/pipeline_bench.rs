// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests and 2-thread before/after benchmark for `sex_lanes::pipeline`.

use sex_lanes::pipeline::{coalesce_adjacent, BlockLaneClient, BlockLaneWorker, CoalescedRun, SlotPool};
use sex_lanes::ring::{
    bytes_for, init, BlockCompletion, BlockRequest, Consumer, Producer, BLOCK_FLUSH, BLOCK_READ,
    BLOCK_WRITE,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[repr(C, align(64))]
struct RingMem([u8; 8192]);
fn ring_mem() -> Box<RingMem> {
    Box::new(RingMem([0u8; 8192]))
}

#[test]
fn slot_pool_acquire_release_and_bounds() {
    assert!(SlotPool::new(0x1000, 4096, 0).is_none());
    assert!(SlotPool::new(0x1000, 4096, 65).is_none());
    assert!(SlotPool::new(0x1000, 0, 8).is_none());

    let mut pool = SlotPool::new(0x10_0000, 65536, 4).unwrap();
    assert_eq!(pool.free_count(), 4);
    assert_eq!(pool.in_flight(), 0);

    let (s0, a0) = pool.acquire().unwrap();
    let (s1, a1) = pool.acquire().unwrap();
    let (s2, a2) = pool.acquire().unwrap();
    let (s3, a3) = pool.acquire().unwrap();
    assert_eq!((s0, s1, s2, s3), (0, 1, 2, 3));
    assert_eq!(a0, 0x10_0000);
    assert_eq!(a1, 0x11_0000);
    assert_eq!(a2, 0x12_0000);
    assert_eq!(a3, 0x13_0000);
    assert!(pool.acquire().is_none());
    assert_eq!(pool.in_flight(), 4);

    assert!(pool.release(2));
    assert!(!pool.release(2), "double release must fail");
    assert!(!pool.release(99), "out-of-range release must fail");
    let (s_re, a_re) = pool.acquire().unwrap();
    assert_eq!((s_re, a_re), (2, 0x12_0000));
}

#[test]
fn coalesce_adjacent_merges_contiguous_and_respects_boundaries() {
    let reqs = [
        BlockRequest { op: BLOCK_READ, flags: 0, tag: 0, len: 65536, offset: 0, buffer: 0x10_0000 },
        BlockRequest { op: BLOCK_READ, flags: 0, tag: 1, len: 65536, offset: 65536, buffer: 0x11_0000 },
        BlockRequest { op: BLOCK_READ, flags: 0, tag: 2, len: 65536, offset: 131072, buffer: 0x12_0000 },
        // Gap in device offset -> new run
        BlockRequest { op: BLOCK_READ, flags: 0, tag: 3, len: 65536, offset: 262144, buffer: 0x13_0000 },
        // Different op -> never merged
        BlockRequest { op: BLOCK_FLUSH, flags: 0, tag: 4, len: 0, offset: 0, buffer: 0 },
        BlockRequest { op: BLOCK_WRITE, flags: 0, tag: 5, len: 4096, offset: 0, buffer: 0x20_0000 },
        BlockRequest { op: BLOCK_WRITE, flags: 0, tag: 6, len: 4096, offset: 4096, buffer: 0x20_1000 },
    ];
    let mut runs = [CoalescedRun::default(); 8];
    let n = coalesce_adjacent(&reqs, 1024 * 1024, &mut runs);
    assert_eq!(n, 4);
    assert_eq!((runs[0].offset, runs[0].total_len, runs[0].count), (0, 3 * 65536, 3));
    assert_eq!((runs[1].offset, runs[1].total_len, runs[1].count), (262144, 65536, 1));
    assert_eq!((runs[2].op, runs[2].count), (BLOCK_FLUSH, 1));
    assert_eq!((runs[3].op, runs[3].total_len, runs[3].count), (BLOCK_WRITE, 8192, 2));
}

#[test]
fn pipelined_lane_round_trip_and_data_integrity() {
    const ENTRIES: u32 = 32;
    const SLOT_BYTES: usize = 4096;
    const SLOTS: u8 = 16;
    assert!(bytes_for::<BlockRequest>(ENTRIES) <= 8192);
    assert!(bytes_for::<BlockCompletion>(ENTRIES) <= 8192);

    let mut sq_mem = ring_mem();
    let mut cq_mem = ring_mem();
    unsafe {
        assert!(init::<BlockRequest>(sq_mem.0.as_mut_ptr(), ENTRIES));
        assert!(init::<BlockCompletion>(cq_mem.0.as_mut_ptr(), ENTRIES));
    }

    // Backing "disk" (256 KiB) and pre-loaned DMA pool (16 * 4 KiB = 64 KiB)
    let disk: Vec<u8> = (0..(256 * 1024)).map(|i| ((i * 131 + 17) & 0xff) as u8).collect();
    let mut dma_pool = vec![0u8; SLOTS as usize * SLOT_BYTES];
    let pool_base = dma_pool.as_mut_ptr() as u64;

    let mut client = BlockLaneClient::new(
        unsafe { Producer::attach(sq_mem.0.as_mut_ptr(), ENTRIES).unwrap() },
        unsafe { Consumer::attach(cq_mem.0.as_mut_ptr(), ENTRIES).unwrap() },
        SlotPool::new(pool_base, SLOT_BYTES as u32, SLOTS).unwrap(),
    );
    let mut worker = BlockLaneWorker::new(
        unsafe { Consumer::attach(sq_mem.0.as_mut_ptr(), ENTRIES).unwrap() },
        unsafe { Producer::attach(cq_mem.0.as_mut_ptr(), ENTRIES).unwrap() },
    );

    let mut offset = 0u64;
    let total = disk.len() as u64;
    let mut verified_bytes = 0u64;
    let mut total_runs = 0usize;
    let mut comps = [BlockCompletion::default(); 32];

    while verified_bytes < total {
        let (bytes, _chunks, _sig) = client
            .submit_read_window(offset, total - offset, SLOT_BYTES as u32)
            .unwrap();
        offset += bytes;

        let (_done, runs, _sig2) = worker
            .poll_and_dispatch(64 * 1024, |run| {
                let dst = run.buffer as *mut u8;
                let src = &disk[run.offset as usize..run.offset as usize + run.total_len as usize];
                unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()); }
                0
            })
            .unwrap();
        total_runs += runs;

        let n = client.drain_completions(&mut comps).unwrap();
        for c in &comps[..n] {
            assert_eq!(c.status, 0);
            let slot_ptr = client.pool().iova(c.tag).unwrap() as *const u8;
            let got = unsafe { core::slice::from_raw_parts(slot_ptr, c.len as usize) };
            let expected = &disk[verified_bytes as usize..verified_bytes as usize + c.len as usize];
            assert_eq!(got, expected);
            verified_bytes += c.len as u64;
        }
    }
    // 256 KiB / 4 KiB = 64 chunks coalesced into 4 x 64 KiB runs!
    assert_eq!(verified_bytes, total);
    assert_eq!(total_runs, 4, "64 x 4KiB sequential chunks should coalesce into 4 x 64KiB runs");
}

#[test]
fn bench_sync_64k_ipc_vs_pipelined_zero_copy_lane() {
    // 2-thread real cross-thread benchmark over 64 MiB of 64 KiB chunks:
    // BEFORE: Synchronous 1-at-a-time 64 KiB request/reply (lock+condvar wakeup every 64 KiB
    //         + copy through staging buffer, modeling SexFiles's 64 KiB PDX v1 shared-region loop)
    // AFTER:  Lock-free SPSC `BlockLaneClient`/`BlockLaneWorker` with QD=32 pre-loaned zero-copy
    //         slots, adjacent-run coalescing (up to 1 MiB), and `NEED_WAKEUP` wakeup suppression!
    const CHUNK: usize = 64 * 1024;
    const TOTAL_CHUNKS: usize = 1024; // 64 MiB
    const TOTAL_BYTES: usize = CHUNK * TOTAL_CHUNKS;

    // 4 MiB cyclic source buffer (fits in L3 so we measure transport/IPC/copy overhead cleanly)
    let backing = Arc::new(vec![0xA5u8; 4 * 1024 * 1024]);
    let mask = backing.len() - 1;

    // --- BEFORE: Synchronous 1-at-a-time 64 KiB IPC + double copy ---
    struct SyncSlot {
        req_ready: bool,
        rep_ready: bool,
        done: bool,
        offset: usize,
        buf: Vec<u8>,
    }
    let shared = Arc::new((
        Mutex::new(SyncSlot {
            req_ready: false,
            rep_ready: false,
            done: false,
            offset: 0,
            buf: vec![0u8; CHUNK],
        }),
        Condvar::new(),
    ));
    let s_srv = shared.clone();
    let b_srv = backing.clone();
    let sync_wakeups = Arc::new(AtomicU64::new(0));
    let w_srv = sync_wakeups.clone();

    let srv_sync = std::thread::spawn(move || {
        let mut own = vec![0u8; CHUNK];
        let (lock, cv) = &*s_srv;
        let mut guard = lock.lock().unwrap();
        loop {
            while !guard.req_ready && !guard.done {
                guard = cv.wait(guard).unwrap();
            }
            if guard.done {
                break;
            }
            let off = guard.offset & mask;
            // Models Files's OWN copy + shared-region copy
            own.copy_from_slice(&b_srv[off..off + CHUNK]);
            guard.buf.copy_from_slice(&own);
            guard.req_ready = false;
            guard.rep_ready = true;
            w_srv.fetch_add(1, Ordering::Relaxed);
            cv.notify_one();
        }
    });

    let t0 = Instant::now();
    let mut client_buf = vec![0u8; CHUNK];
    {
        let (lock, cv) = &*shared;
        let mut guard = lock.lock().unwrap();
        for i in 0..TOTAL_CHUNKS {
            guard.offset = i * CHUNK;
            guard.req_ready = true;
            guard.rep_ready = false;
            sync_wakeups.fetch_add(1, Ordering::Relaxed);
            cv.notify_one();
            while !guard.rep_ready {
                guard = cv.wait(guard).unwrap();
            }
            client_buf.copy_from_slice(&guard.buf);
            core::hint::black_box(client_buf[0]);
        }
        guard.done = true;
        cv.notify_one();
    }
    srv_sync.join().unwrap();
    let dt_sync = t0.elapsed().as_secs_f64();
    let sync_signals = sync_wakeups.load(Ordering::Relaxed);

    // --- AFTER: Lock-free SPSC pipelined QD=32 zero-copy lane with run coalescing ---
    const ENTRIES: u32 = 64;
    const SLOTS: u8 = 32;
    let mut sq_mem = ring_mem();
    let mut cq_mem = ring_mem();
    let sq_addr = sq_mem.0.as_mut_ptr() as usize;
    let cq_addr = cq_mem.0.as_mut_ptr() as usize;
    unsafe {
        assert!(init::<BlockRequest>(sq_addr as *mut u8, ENTRIES));
        assert!(init::<BlockCompletion>(cq_addr as *mut u8, ENTRIES));
    }

    let mut dma_pool = vec![0u8; SLOTS as usize * CHUNK];
    let pool_base = dma_pool.as_mut_ptr() as u64;
    let lane_done = Arc::new(AtomicBool::new(false));
    let lane_signals = Arc::new(AtomicU64::new(0));
    let lane_runs = Arc::new(AtomicU64::new(0));

    let b_lane = backing.clone();
    let d_lane = lane_done.clone();
    let sig_lane = lane_signals.clone();
    let runs_lane = lane_runs.clone();

    let srv_lane = std::thread::spawn(move || {
        let mut worker = BlockLaneWorker::new(
            unsafe { Consumer::attach(sq_addr as *mut u8, ENTRIES).unwrap() },
            unsafe { Producer::attach(cq_addr as *mut u8, ENTRIES).unwrap() },
        );
        while !d_lane.load(Ordering::Relaxed) {
            let (done, runs, sig) = worker
                .poll_and_dispatch(1024 * 1024, |run| {
                    // Zero-copy direct DMA into client's pre-loaned slot(s)
                    let mut left = run.total_len as usize;
                    let mut off = run.offset as usize;
                    let mut dst = run.buffer as *mut u8;
                    while left > 0 {
                        let at = off & mask;
                        let take = left.min(b_lane.len() - at);
                        unsafe { core::ptr::copy_nonoverlapping(b_lane.as_ptr().add(at), dst, take); }
                        off += take;
                        dst = unsafe { dst.add(take) };
                        left -= take;
                    }
                    0
                })
                .unwrap();
            if runs > 0 {
                runs_lane.fetch_add(runs as u64, Ordering::Relaxed);
            }
            if sig {
                sig_lane.fetch_add(1, Ordering::Relaxed);
            }
            if done == 0 {
                core::hint::spin_loop();
            }
        }
    });

    let mut client = BlockLaneClient::new(
        unsafe { Producer::attach(sq_addr as *mut u8, ENTRIES).unwrap() },
        unsafe { Consumer::attach(cq_addr as *mut u8, ENTRIES).unwrap() },
        SlotPool::new(pool_base, CHUNK as u32, SLOTS).unwrap(),
    );

    let t1 = Instant::now();
    let mut submitted = 0u64;
    let mut completed = 0u64;
    let mut comps = [BlockCompletion::default(); 64];
    while completed < TOTAL_BYTES as u64 {
        if submitted < TOTAL_BYTES as u64 {
            let (bytes, _chunks, sig) = client
                .submit_read_window(submitted, TOTAL_BYTES as u64 - submitted, CHUNK as u32)
                .unwrap();
            submitted += bytes;
            if sig {
                lane_signals.fetch_add(1, Ordering::Relaxed);
            }
        }
        let n = client.drain_completions(&mut comps).unwrap();
        for c in &comps[..n] {
            let ptr = client.pool().iova(c.tag).unwrap() as *const u8;
            // Zero-copy direct read from pre-loaned slot
            core::hint::black_box(unsafe { *ptr });
            completed += c.len as u64;
        }
        if n == 0 {
            core::hint::spin_loop();
        }
    }
    let dt_lane = t1.elapsed().as_secs_f64();
    lane_done.store(true, Ordering::Relaxed);
    srv_lane.join().unwrap();

    let total_mib = TOTAL_BYTES as f64 / (1024.0 * 1024.0);
    let mib_sync = total_mib / dt_sync;
    let mib_lane = total_mib / dt_lane;
    let runs_count = lane_runs.load(Ordering::Relaxed);
    let lane_sigs = lane_signals.load(Ordering::Relaxed);

    println!(
        "[bench.lane_64m] BEFORE (sync 64K IPC + copy): {:.0} MiB/s ({:.2}ms) wakeups={} cmds={}",
        mib_sync,
        dt_sync * 1e3,
        sync_signals,
        TOTAL_CHUNKS
    );
    println!(
        "[bench.lane_64m] AFTER  (QD=32 SPSC zero-copy): {:.0} MiB/s ({:.2}ms) wakeups={} coalesced_runs={}",
        mib_lane,
        dt_lane * 1e3,
        lane_sigs,
        runs_count
    );
    println!(
        "[bench.lane_64m] GAIN: throughput={:.2}x cmds_coalesced={:.2}x wakeups={} -> {}",
        mib_lane / mib_sync,
        TOTAL_CHUNKS as f64 / runs_count.max(1) as f64,
        sync_signals,
        lane_sigs
    );

    assert!(mib_lane / mib_sync >= 2.0, "expected >=2x throughput gain");
    assert!(runs_count < TOTAL_CHUNKS as u64, "expected adjacent runs to coalesce");
}
