// SPDX-License-Identifier: MIT
//! Falsification harness & host-only latency benchmark for NVK v3 direct-doorbell
//! SPSC ring submission (`crates/sex-pdx/src/nvk_ring.rs`).
//!
//! Validates:
//! - True two-sided `SeqCst` Dekker wake-skip ordering (matching
//!   `crates/sex-gpu-nv/src/doorbell.rs`), with a 2-thread SPSC stress test.
//! - Slot indexing decoupled from `u32` sequence wraparound (`2^32 % 63 == 4`
//!   would overwrite 4 unread slots if indexed as `(tail as usize) % 63`!),
//!   verifying exact sequence payloads across `u32::MAX -> 0`.
//! - Full-ring backpressure (`RECORDS = 63`) and `awake`-flag kick coalescing.
//!
//! Note: Latency numbers are host userspace measurements (no syscall, no PCIe
//! doorbell write, no cross-core GPU service). Use them for prototyping only;
//! target x17 numbers gate shipping.

use core::cell::UnsafeCell;
use core::hint::black_box;
use core::sync::atomic::{AtomicU32, Ordering, fence};
use sex_pdx::nvk_ring::{OP_EXEC, OP_SEAL, RECORDS, Record};
use std::time::Instant;

struct SpscRing {
    tail: AtomicU32,
    head: AtomicU32,
    awake: AtomicU32,
    slots: [UnsafeCell<Record>; RECORDS],
}

// SAFETY: Single-producer (`slots[push_idx]`) / single-consumer (`slots[pop_idx]`)
// synchronized by `tail` (`Release`/`Acquire`) and `head` (`Release`/`Acquire`).
unsafe impl Sync for SpscRing {}

impl SpscRing {
    fn new(start_seq: u32) -> Self {
        let empty = Record { op: 0, flags: 0, w: [0; 7] };
        Self {
            tail: AtomicU32::new(start_seq),
            head: AtomicU32::new(start_seq),
            awake: AtomicU32::new(0),
            slots: core::array::from_fn(|_| UnsafeCell::new(empty)),
        }
    }

    /// Push one record at `push_slot` (decoupled from `u32` `tail` modulo `63`
    /// because `2^32 % 63 == 4`). Returns `Ok(true)` if the consumer may be
    /// sleeping and needs a doorbell kick (full two-sided `SeqCst` Dekker).
    #[inline]
    fn try_push(&self, push_slot: &mut usize, rec: Record) -> Result<bool, ()> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= RECORDS as u32 {
            return Err(());
        }
        // SAFETY: Producer exclusively owns `*push_slot` until `tail` advances.
        unsafe { *self.slots[*push_slot].get() = rec };
        *push_slot = if *push_slot + 1 == RECORDS { 0 } else { *push_slot + 1 };
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        fence(Ordering::SeqCst);
        Ok(self.awake.load(Ordering::SeqCst) == 0)
    }

    /// Consume up to `out.len()` records using `pop_slot` decoupled from `head`.
    /// Returns `(count, may_sleep)`. On empty queue, clears `awake = 0`, issues
    /// `SeqCst` fence, and re-checks `tail` so no producer push can be lost.
    #[inline]
    fn pop_batch(&self, pop_slot: &mut usize, out: &mut [Record]) -> (usize, bool) {
        self.awake.store(1, Ordering::Release);
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head) as usize;
        let take = avail.min(out.len());
        for dst in out.iter_mut().take(take) {
            // SAFETY: Consumer exclusively owns `*pop_slot` until `head` advances.
            *dst = unsafe { *self.slots[*pop_slot].get() };
            *pop_slot = if *pop_slot + 1 == RECORDS { 0 } else { *pop_slot + 1 };
        }
        if take > 0 {
            self.head.store(head.wrapping_add(take as u32), Ordering::Release);
        }
        if take == avail {
            self.awake.store(0, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            let recheck = self.tail.load(Ordering::SeqCst);
            if recheck != head.wrapping_add(take as u32) {
                self.awake.store(1, Ordering::Release);
                return (take, false);
            }
            return (take, true);
        }
        (take, false)
    }
}

#[test]
fn doorbell_ring_wraps_u32_max_with_exact_payloads_and_coalesces_kicks() {
    let start = u32::MAX - 5;
    let ring = SpscRing::new(start);
    let mut push_slot = 0usize;
    let mut pop_slot = 0usize;

    // Fill to exact capacity across u32::MAX -> 0 with unique sequence tags.
    let mut kicks = 0usize;
    for i in 0..RECORDS {
        let seq = start.wrapping_add(i as u32) as u64;
        let r = if i + 1 == RECORDS {
            Record { op: OP_SEAL, flags: 0, w: [seq + 1, 0, 0, 0, 0, 0, 0] }
        } else {
            Record { op: OP_EXEC, flags: 0, w: [0x1_0000 + seq * 4, 64, seq, 0, 0, 0, 0] }
        };
        if ring.try_push(&mut push_slot, r).expect("ring has capacity") {
            kicks += 1;
        }
    }
    assert_eq!(kicks, RECORDS, "sleeping service needs kick hint");
    let overflow = Record { op: OP_EXEC, flags: 0, w: [0x2_0000, 64, 0, 0, 0, 0, 0] };
    assert_eq!(ring.try_push(&mut push_slot, overflow), Err(()), "full ring must backpressure");

    // Drain 16 entries and verify exact sequence order across u32::MAX -> 0 wrap.
    let mut drained = [Record { op: 0, flags: 0, w: [0; 7] }; 16];
    let (n, may_sleep) = ring.pop_batch(&mut pop_slot, &mut drained);
    assert_eq!(n, 16);
    assert!(!may_sleep, "remaining items keep consumer awake");
    for (i, rec) in drained[..n].iter().enumerate() {
        let expected_seq = start.wrapping_add(i as u32) as u64;
        assert_eq!(rec.w[2], expected_seq, "slot overwrite detected at index {i}");
        assert!(rec.request().is_some());
    }

    // Awake service receives 0 kicks on the next 16 pushes.
    let mut coalesced_kicks = 0usize;
    for i in RECORDS..(RECORDS + 16) {
        let seq = start.wrapping_add(i as u32) as u64;
        let r = Record { op: OP_EXEC, flags: 0, w: [0x1_0000 + seq * 4, 64, seq, 0, 0, 0, 0] };
        if ring.try_push(&mut push_slot, r).unwrap() {
            coalesced_kicks += 1;
        }
    }
    assert_eq!(coalesced_kicks, 0, "awake service skips doorbell kick");

    let mut next_i = 16usize;
    loop {
        let (k, sleep) = ring.pop_batch(&mut pop_slot, &mut drained);
        if k == 0 {
            assert!(sleep);
            break;
        }
        for rec in &drained[..k] {
            let expected_seq = start.wrapping_add(next_i as u32) as u64;
            if next_i + 1 == RECORDS {
                assert_eq!(rec.op, OP_SEAL);
                assert_eq!(rec.w[0], expected_seq + 1);
            } else {
                assert_eq!(rec.w[2], expected_seq, "slot overwrite detected at index {next_i}");
            }
            assert!(rec.request().is_some());
            next_i += 1;
        }
    }
    assert_eq!(next_i, RECORDS + 16);
}

#[test]
fn two_thread_seqcst_dekker_loses_zero_records() {
    const TOTAL: u32 = 100_000;
    let ring = SpscRing::new(u32::MAX - 20);
    let ring_ref = &ring;
    let seen_count = std::thread::scope(|s| {
        let producer = s.spawn(move || {
            let mut slot = 0usize;
            for i in 0..TOTAL {
                let rec = Record { op: OP_EXEC, flags: 0, w: [0x4_0000, 64, i as u64, 0, 0, 0, 0] };
                while ring_ref.try_push(&mut slot, rec).is_err() {
                    core::hint::spin_loop();
                }
            }
        });
        let consumer = s.spawn(move || {
            let mut slot = 0usize;
            let mut buf = [Record { op: 0, flags: 0, w: [0; 7] }; 16];
            let mut expected = 0u32;
            while expected < TOTAL {
                let (n, _may_sleep) = ring_ref.pop_batch(&mut slot, &mut buf);
                if n == 0 {
                    core::hint::spin_loop();
                    continue;
                }
                for rec in &buf[..n] {
                    assert_eq!(rec.w[2], expected as u64, "out-of-order or lost record");
                    expected += 1;
                }
            }
            expected
        });
        producer.join().unwrap();
        consumer.join().unwrap()
    });
    assert_eq!(seen_count, TOTAL);
}

#[test]
fn doorbell_ring_submit_latency_bench() {
    const ITERS: usize = 200_000;
    const SAMPLES: usize = 20;
    let ring = SpscRing::new(0);
    let mut push_slot = 0usize;
    let mut pop_slot = 0usize;
    let rec = Record { op: OP_EXEC, flags: 0, w: [0x2_0000, 128, 0, 0, 0, 0, 0] };
    let mut out = [Record { op: 0, flags: 0, w: [0; 7] }; 32];

    ring.awake.store(1, Ordering::Release);
    for _ in 0..2_000 {
        let _ = black_box(ring.try_push(&mut push_slot, black_box(rec)));
        if ring.tail.load(Ordering::Relaxed).wrapping_sub(ring.head.load(Ordering::Relaxed)) >= 32 {
            black_box(ring.pop_batch(&mut pop_slot, &mut out));
            ring.awake.store(1, Ordering::Release);
        }
    }
    while ring.pop_batch(&mut pop_slot, &mut out).0 > 0 {}
    ring.awake.store(1, Ordering::Release);

    let mut per_op_ns = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..(ITERS / SAMPLES) {
            let _ = black_box(ring.try_push(&mut push_slot, black_box(rec)));
            if ring.tail.load(Ordering::Relaxed).wrapping_sub(ring.head.load(Ordering::Relaxed)) >= 32 {
                black_box(ring.pop_batch(&mut pop_slot, &mut out));
                ring.awake.store(1, Ordering::Release);
            }
        }
        per_op_ns.push(t0.elapsed().as_nanos() as f64 / (ITERS / SAMPLES) as f64);
    }
    per_op_ns.sort_by(|a, b| a.total_cmp(b));
    let min = per_op_ns[0];
    let p50 = per_op_ns[SAMPLES / 2];
    let max = per_op_ns[SAMPLES - 1];
    println!(
        "[nvk_doorbell.bench] HOST_ONLY_SINGLE_THREAD iters={} min_ns={:.2} p50_ns={:.2} max_ns={:.2} vs_x17_pdx_ipc_2075ns={:.1}x",
        ITERS,
        min,
        p50,
        max,
        2075.0 / p50.max(0.01)
    );
}
