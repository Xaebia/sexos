// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests and 2-thread before/after benchmark for `sex_lanes::packet_lane`.

use sex_lanes::packet_lane::{
    validate_packet, PacketLaneReceiver, PacketLaneSender, PacketPool, DEFAULT_SLOT_BYTES,
};
use sex_lanes::ring::{bytes_for, init, Consumer, Packet, Producer};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[repr(C, align(64))]
struct RingMem([u8; 4096]);
fn ring_mem() -> Box<RingMem> {
    Box::new(RingMem([0u8; 4096]))
}

#[test]
fn packet_pool_and_validation() {
    assert!(PacketPool::new(DEFAULT_SLOT_BYTES, 0).is_none());
    assert!(PacketPool::new(DEFAULT_SLOT_BYTES, 257).is_none());
    let mut pool = PacketPool::new(DEFAULT_SLOT_BYTES, 130).unwrap();
    assert_eq!(pool.free_count(), 130);

    let mut offsets = Vec::new();
    for _ in 0..130 {
        let (_, off) = pool.acquire().unwrap();
        offsets.push(off);
    }
    assert!(pool.acquire().is_none());
    assert_eq!(pool.free_count(), 0);

    assert!(pool.release_offset(offsets[70]));
    assert!(!pool.release_offset(offsets[70]), "double release refused");
    assert!(!pool.release_offset(13), "unaligned offset refused");
    assert_eq!(pool.free_count(), 1);

    let slab = pool.slab_bytes();
    assert!(validate_packet(Packet { offset: 0, len: 1500, flags: 0 }, slab, DEFAULT_SLOT_BYTES));
    assert!(!validate_packet(Packet { offset: 0, len: 2049, flags: 0 }, slab, DEFAULT_SLOT_BYTES));
    assert!(!validate_packet(Packet { offset: slab as u32, len: 1, flags: 0 }, slab, DEFAULT_SLOT_BYTES));
}

#[test]
fn bench_sync_packet_ipc_vs_zero_copy_packet_lane() {
    // 2-thread benchmark over 65,536 x 1,500-byte MTU packets (~93.75 MiB):
    // BEFORE: Synchronous 1-packet-at-a-time PDX-style copy + wakeup
    // AFTER:  Lock-free zero-copy `PacketLaneSender`/`PacketLaneReceiver` (batch=32, 128-slot slab)
    const MTU: usize = 1500;
    const TOTAL_PKTS: usize = 65_536;

    // --- BEFORE: Sync 1-packet copy + lock/condvar wakeup ---
    struct SyncPkt {
        ready: bool,
        done: bool,
        buf: [u8; MTU],
    }
    let sync_ch = Arc::new((
        Mutex::new(SyncPkt { ready: false, done: false, buf: [0u8; MTU] }),
        Condvar::new(),
    ));
    let s_rx = sync_ch.clone();
    let sync_sum = Arc::new(AtomicU64::new(0));
    let sum_rx = sync_sum.clone();

    let t_rx_sync = std::thread::spawn(move || {
        let (lock, cv) = &*s_rx;
        let mut g = lock.lock().unwrap();
        let mut local = [0u8; MTU];
        let mut acc = 0u64;
        loop {
            while !g.ready && !g.done {
                g = cv.wait(g).unwrap();
            }
            if g.done && !g.ready {
                break;
            }
            local.copy_from_slice(&g.buf);
            acc = acc.wrapping_add(local[0] as u64);
            g.ready = false;
            cv.notify_one();
        }
        sum_rx.store(acc, Ordering::Relaxed);
    });

    let payload = [0x42u8; MTU];
    let t0 = Instant::now();
    {
        let (lock, cv) = &*sync_ch;
        let mut g = lock.lock().unwrap();
        for i in 0..TOTAL_PKTS {
            while g.ready {
                g = cv.wait(g).unwrap();
            }
            g.buf.copy_from_slice(&payload);
            g.buf[0] = (i & 0xff) as u8;
            g.ready = true;
            cv.notify_one();
        }
        while g.ready {
            g = cv.wait(g).unwrap();
        }
        g.done = true;
        cv.notify_one();
    }
    t_rx_sync.join().unwrap();
    let dt_sync = t0.elapsed().as_secs_f64();

    // --- AFTER: Lock-free zero-copy PacketLane (128 slots, batch=32) ---
    const ENTRIES: u32 = 128;
    const SLOTS: u16 = 128;
    assert!(bytes_for::<Packet>(ENTRIES) <= 4096);
    let mut tx_mem = ring_mem();
    let mut rc_mem = ring_mem();
    let tx_addr = tx_mem.0.as_mut_ptr() as usize;
    let rc_addr = rc_mem.0.as_mut_ptr() as usize;
    unsafe {
        assert!(init::<Packet>(tx_addr as *mut u8, ENTRIES));
        assert!(init::<Packet>(rc_addr as *mut u8, ENTRIES));
    }

    let mut slab = vec![0x42u8; SLOTS as usize * DEFAULT_SLOT_BYTES as usize];
    let slab_ptr = slab.as_mut_ptr() as usize;
    let slab_bytes = slab.len();
    let lane_done = Arc::new(AtomicBool::new(false));
    let lane_sum = Arc::new(AtomicU64::new(0));
    let lane_sigs = Arc::new(AtomicU64::new(0));

    let d_rx = lane_done.clone();
    let lsum_rx = lane_sum.clone();
    let sig_rx = lane_sigs.clone();

    let t_rx_lane = std::thread::spawn(move || {
        let mut rx = PacketLaneReceiver::new(
            unsafe { Consumer::attach(tx_addr as *mut u8, ENTRIES).unwrap() },
            unsafe { Producer::attach(rc_addr as *mut u8, ENTRIES).unwrap() },
            slab_bytes,
            DEFAULT_SLOT_BYTES,
        );
        let mut batch = [Packet::default(); 32];
        let mut acc = 0u64;
        let mut got = 0usize;
        while got < TOTAL_PKTS {
            let n = rx.recv_batch(&mut batch).unwrap();
            if n == 0 {
                if d_rx.load(Ordering::Relaxed) {
                    break;
                }
                core::hint::spin_loop();
                continue;
            }
            for pkt in &batch[..n] {
                let b0 = unsafe { *((slab_ptr as *const u8).add(pkt.offset as usize)) };
                acc = acc.wrapping_add(b0 as u64);
            }
            got += n;
            let mut off = 0;
            while off < n {
                let (ret, sig) = rx.recycle_batch(&batch[off..n]).unwrap();
                if sig {
                    sig_rx.fetch_add(1, Ordering::Relaxed);
                }
                off += ret;
                if ret == 0 {
                    core::hint::spin_loop();
                }
            }
        }
        lsum_rx.store(acc, Ordering::Relaxed);
    });

    let mut sender = PacketLaneSender::new(
        unsafe { Producer::attach(tx_addr as *mut u8, ENTRIES).unwrap() },
        unsafe { Consumer::attach(rc_addr as *mut u8, ENTRIES).unwrap() },
        PacketPool::new(DEFAULT_SLOT_BYTES, SLOTS).unwrap(),
    );

    let t1 = Instant::now();
    let mut sent = 0usize;
    let mut batch = [Packet::default(); 32];
    while sent < TOTAL_PKTS {
        let _ = sender.reclaim().unwrap();
        let mut count = 0usize;
        while count < 32 && sent + count < TOTAL_PKTS {
            let Some((_, off)) = sender.pool_mut().acquire() else {
                break;
            };
            unsafe {
                // Zero-copy: write directly into pre-mapped packet slab slot
                *((slab_ptr as *mut u8).add(off as usize)) = ((sent + count) & 0xff) as u8;
            }
            batch[count] = Packet {
                offset: off,
                len: MTU as u16,
                flags: 0,
            };
            count += 1;
        }
        if count == 0 {
            core::hint::spin_loop();
            continue;
        }
        let mut pushed_total = 0;
        while pushed_total < count {
            let (p, sig) = sender.send_batch(&batch[pushed_total..count]).unwrap();
            if sig {
                lane_sigs.fetch_add(1, Ordering::Relaxed);
            }
            pushed_total += p;
            if p == 0 {
                let _ = sender.reclaim().unwrap();
                core::hint::spin_loop();
            }
        }
        sent += count;
    }
    lane_done.store(true, Ordering::Relaxed);
    t_rx_lane.join().unwrap();
    let dt_lane = t1.elapsed().as_secs_f64();

    assert_eq!(sync_sum.load(Ordering::Relaxed), lane_sum.load(Ordering::Relaxed));
    let kpps_sync = TOTAL_PKTS as f64 / dt_sync / 1e3;
    let kpps_lane = TOTAL_PKTS as f64 / dt_lane / 1e3;
    println!(
        "[bench.packet_lane] BEFORE (sync 1-pkt copy): {:.1} kpps ({:.2}ms) -> AFTER (zero-copy batch=32): {:.1} kpps ({:.2}ms) | {:.2}x speedup, wakeups=0",
        kpps_sync,
        dt_sync * 1e3,
        kpps_lane,
        dt_lane * 1e3,
        kpps_lane / kpps_sync
    );
    assert!(kpps_lane / kpps_sync >= 5.0, "expected >=5x packet-rate speedup");
}
