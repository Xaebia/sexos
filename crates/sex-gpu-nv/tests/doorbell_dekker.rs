// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Deterministic Dekker interleaving proofs, 1,000,000-item multi-threaded
//! stress test, and fast-path vs forced-wake micro-benchmark for
//! `sex_gpu_nv::doorbell`.

use core::hint::black_box;
use core::mem::{align_of, size_of};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use sex_gpu_nv::doorbell::{Doorbell, DoorbellStats, NeedKick, SleepState, AWAKE_ACTIVE, AWAKE_SLEEPING};

#[test]
fn cache_line_layout_is_isolated() {
    assert_eq!(align_of::<Doorbell>(), 64);
    assert_eq!(size_of::<Doorbell>(), 192);
}

#[test]
fn initial_asleep_first_submit_kicks() {
    let db = Doorbell::new(0);
    assert_eq!(db.awake(), AWAKE_SLEEPING);
    assert!(!db.is_awake());
    assert_eq!(db.poll(), None);
    assert_eq!(db.pending(), 0);

    assert_eq!(db.submit(1), NeedKick::Yes);
    assert_eq!(db.pending(), 1);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 1, kicks_skipped: 0, spurious_rechecks: 0 });

    assert_eq!(db.wake_ack(), 1);
    assert_eq!(db.awake(), AWAKE_ACTIVE);
    assert_eq!(db.poll(), Some(1));
    db.mark_seen(1);
    assert_eq!(db.poll(), None);
    assert_eq!(db.pending(), 0);
}

#[test]
fn interleaving_consumer_first_triggers_kick() {
    let db = Doorbell::new_awake(0);

    // Consumer stores awake = 0, fences, re-reads put == seen (0) -> sleeps.
    db.consumer_arm_sleep();
    assert_eq!(db.awake(), AWAKE_SLEEPING);
    assert_eq!(db.consumer_finish_sleep_check(), SleepState::Sleep);
    assert_eq!(db.awake(), AWAKE_SLEEPING);
    assert_eq!(db.stats().spurious_rechecks, 0);

    // Producer publishes put = 1, fences, observes awake == 0 -> kicks.
    assert_eq!(db.submit(1), NeedKick::Yes);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 1, kicks_skipped: 0, spurious_rechecks: 0 });

    // Consumer wakes, acks, drains, and can sleep again cleanly.
    assert_eq!(db.wake_ack(), 1);
    assert_eq!(db.awake(), AWAKE_ACTIVE);
    db.mark_seen(1);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);
    assert_eq!(db.awake(), AWAKE_SLEEPING);
}

#[test]
fn interleaving_producer_first_aborts_sleep_and_skips_kick() {
    let db = Doorbell::new_awake(0);

    // Producer publishes put = 1 and fences before consumer arms sleep.
    db.producer_publish(1);
    // Consumer stores awake = 0, fences, sees put == 1 != 0 -> restores awake = 1.
    db.consumer_arm_sleep();
    assert_eq!(db.consumer_finish_sleep_check(), SleepState::StayAwake { put: 1 });
    assert_eq!(db.awake(), AWAKE_ACTIVE);

    // Producer now reads awake == 1 -> skips kick, consumer already stayed awake.
    assert_eq!(db.producer_check_awake(), NeedKick::No);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 0, kicks_skipped: 1, spurious_rechecks: 1 });

    db.mark_seen(1);
    assert_eq!(db.poll(), None);
}

#[test]
fn interleaving_both_fences_overlap_both_observe_safe() {
    let db = Doorbell::new_awake(0);

    // Both sides write and fence before either reads the peer's word.
    db.producer_publish(1);
    db.consumer_arm_sleep();

    // Producer sees awake == 0 -> sends kick (safe extra wake).
    assert_eq!(db.producer_check_awake(), NeedKick::Yes);
    // Consumer sees put == 1 -> aborts sleep and restores awake = 1.
    assert_eq!(db.consumer_finish_sleep_check(), SleepState::StayAwake { put: 1 });
    assert_eq!(db.awake(), AWAKE_ACTIVE);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 1, kicks_skipped: 0, spurious_rechecks: 1 });
}

#[test]
fn interleaving_consumer_arm_before_full_submit_both_safe() {
    let db = Doorbell::new_awake(0);

    // Consumer stores awake = 0 and fences.
    db.consumer_arm_sleep();
    // Producer completes full submit before consumer re-reads put.
    assert_eq!(db.submit(1), NeedKick::Yes);
    // Consumer re-reads put, observes 1, restores awake = 1.
    assert_eq!(db.consumer_finish_sleep_check(), SleepState::StayAwake { put: 1 });
    assert_eq!(db.awake(), AWAKE_ACTIVE);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 1, kicks_skipped: 0, spurious_rechecks: 1 });
}

#[test]
fn delayed_kick_after_stay_awake_and_resleep_is_benign() {
    let db = Doorbell::new_awake(0);

    // Overlap: producer observes awake == 0 (kick in flight) while consumer stays awake.
    db.producer_publish(1);
    db.consumer_arm_sleep();
    let pending_kick = db.producer_check_awake();
    assert_eq!(pending_kick, NeedKick::Yes);
    assert_eq!(db.consumer_finish_sleep_check(), SleepState::StayAwake { put: 1 });

    // Consumer drains item 1 and sleeps cleanly before delayed kick arrives.
    db.mark_seen(1);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);

    // Delayed kick wakes consumer spuriously: wake_ack sees put == seen.
    assert_eq!(db.wake_ack(), 1);
    assert_eq!(db.poll(), None);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);
    assert_eq!(db.stats().spurious_rechecks, 1);

    // Next item still wakes properly.
    assert_eq!(db.submit(2), NeedKick::Yes);
    assert_eq!(db.wake_ack(), 2);
}

#[test]
fn spurious_wake_without_work_returns_to_sleep() {
    let db = Doorbell::new_awake(42);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);
    assert_eq!(db.wake_ack(), 42);
    assert_eq!(db.poll(), None);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 0, kicks_skipped: 0, spurious_rechecks: 0 });
}

#[test]
fn burst_submit_skips_all_kicks_while_awake() {
    let db = Doorbell::new_awake(0);

    for seq in 1..=100u32 {
        assert_eq!(db.submit(seq), NeedKick::No);
    }
    assert_eq!(db.pending(), 100);
    assert_eq!(db.poll(), Some(100));
    assert_eq!(db.stats(), DoorbellStats { kicks_sent: 0, kicks_skipped: 100, spurious_rechecks: 0 });

    // Batch consume to 100, then burst-jump to 163 (full NVK3 ring depth).
    db.mark_seen(100);
    assert_eq!(db.poll(), None);
    assert_eq!(db.submit(163), NeedKick::No);
    assert_eq!(db.pending(), 63);
    assert_eq!(db.stats().kicks_skipped, 101);
}

#[test]
fn wrap_around_u32_max_to_zero() {
    let start = u32::MAX.wrapping_sub(2);
    let db = Doorbell::new_awake(start);

    let seqs = [
        start.wrapping_add(1), // u32::MAX - 1
        start.wrapping_add(2), // u32::MAX
        start.wrapping_add(3), // 0
        start.wrapping_add(4), // 1
        start.wrapping_add(5), // 2
    ];
    assert_eq!(seqs, [u32::MAX - 1, u32::MAX, 0, 1, 2]);

    for (idx, &seq) in seqs.iter().enumerate() {
        assert_eq!(db.submit(seq), NeedKick::No);
        assert_eq!(db.pending(), (idx + 1) as u32);
        assert_eq!(db.poll(), Some(seq));
    }

    // Drain up to u32::MAX: still sees wrapped pending items 0, 1, 2.
    db.mark_seen(u32::MAX);
    assert_eq!(db.pending(), 3);
    assert_eq!(db.sleep_if_idle(), SleepState::StayAwake { put: 2 });
    assert_eq!(db.awake(), AWAKE_ACTIVE);

    // Drain to 0: still sees 1, 2.
    db.mark_seen(0);
    assert_eq!(db.pending(), 2);
    assert_eq!(db.poll(), Some(2));

    // Drain to 2: empty, sleeps cleanly, next submit kicks.
    db.mark_seen(2);
    assert_eq!(db.pending(), 0);
    assert_eq!(db.sleep_if_idle(), SleepState::Sleep);
    assert_eq!(db.submit(3), NeedKick::Yes);
    assert_eq!(db.wake_ack(), 3);
}

#[test]
fn explicit_request_kick_forces_kick_until_wake_ack() {
    let db = Doorbell::new_awake(0);

    // Idle consumer requests a kick even though awake == 1.
    assert_eq!(db.request_kick(), None);
    assert!(db.kick_requested());
    assert_eq!(db.awake(), AWAKE_ACTIVE);

    // Producer must still kick because kick_requested != 0.
    assert_eq!(db.submit(1), NeedKick::Yes);
    assert_eq!(db.stats().kicks_sent, 1);

    // wake_ack clears kick_requested and returns latest put.
    assert_eq!(db.wake_ack(), 1);
    assert!(!db.kick_requested());
    assert_eq!(db.submit(2), NeedKick::No);
    assert_eq!(db.stats().kicks_skipped, 1);

    // Calling request_kick with pending work returns Some(put).
    assert_eq!(db.request_kick(), Some(2));
    assert_eq!(db.wake_ack(), 2);
}

#[inline]
fn payload_for(seq: u32) -> u32 {
    seq.wrapping_mul(0x9e37_79b1) ^ 0xa5a5_5a5a
}

#[test]
fn stress_one_million_items_zero_missed_wakeups() {
    const TOTAL_ITEMS: u32 = 1_000_000;
    const RING_CAP: usize = 64;
    const RING_MASK: usize = RING_CAP - 1;
    const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(20);

    struct Shared {
        doorbell: Doorbell,
        slots: [AtomicU32; RING_CAP],
        consumed: AtomicU32,
        producer_done: AtomicBool,
        consumer_done: AtomicBool,
        timed_out: AtomicBool,
        os_wakes: AtomicU64,
        os_sleeps: AtomicU64,
    }

    let shared = Arc::new(Shared {
        doorbell: Doorbell::new(0),
        slots: core::array::from_fn(|_| AtomicU32::new(0)),
        consumed: AtomicU32::new(0),
        producer_done: AtomicBool::new(false),
        consumer_done: AtomicBool::new(false),
        timed_out: AtomicBool::new(false),
        os_wakes: AtomicU64::new(0),
        os_sleeps: AtomicU64::new(0),
    });

    let start = Instant::now();
    let deadline = start + WATCHDOG_TIMEOUT;

    let cons_shared = Arc::clone(&shared);
    let consumer = thread::spawn(move || {
        let mut expected = 1u32;
        let mut seen = 0u32;
        let mut idle_spins = 0u32;

        // Initial wake ack announces readiness before waiting.
        let mut avail = cons_shared.doorbell.wake_ack();
        while seen < TOTAL_ITEMS {
            if cons_shared.timed_out.load(Ordering::Relaxed) {
                panic!("watchdog timeout in consumer at seen={seen}");
            }
            if avail != seen {
                idle_spins = 0;
                let count = avail.wrapping_sub(seen);
                assert!(count <= RING_CAP as u32, "ring overflow: avail={avail} seen={seen}");
                while seen != avail {
                    let next = seen.wrapping_add(1);
                    assert_eq!(next, expected, "sequence mismatch");
                    let got = cons_shared.slots[(next as usize) & RING_MASK].load(Ordering::Relaxed);
                    assert_eq!(got, payload_for(next), "payload corruption at seq={next}");
                    seen = next;
                    expected = expected.wrapping_add(1);
                }
                cons_shared.doorbell.mark_seen(seen);
                cons_shared.consumed.store(seen, Ordering::Relaxed);
                if let Some(p) = cons_shared.doorbell.poll() {
                    avail = p;
                }
                continue;
            }
            if idle_spins < 4 {
                idle_spins += 1;
                core::hint::spin_loop();
                if let Some(p) = cons_shared.doorbell.poll() {
                    avail = p;
                }
                continue;
            }
            idle_spins = 0;
            match cons_shared.doorbell.sleep_if_idle() {
                SleepState::StayAwake { put } => {
                    avail = put;
                }
                SleepState::Sleep => {
                    cons_shared.os_sleeps.fetch_add(1, Ordering::Relaxed);
                    thread::park_timeout(Duration::from_millis(50));
                    avail = cons_shared.doorbell.wake_ack();
                }
            }
        }
        cons_shared.consumer_done.store(true, Ordering::Release);
    });

    let consumer_thread = consumer.thread().clone();
    let wd_shared = Arc::clone(&shared);
    let watchdog = thread::spawn(move || {
        while !(wd_shared.producer_done.load(Ordering::Acquire)
            && wd_shared.consumer_done.load(Ordering::Acquire))
        {
            if Instant::now() >= deadline {
                wd_shared.timed_out.store(true, Ordering::Release);
                consumer_thread.unpark();
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    });

    let prod_shared = Arc::clone(&shared);
    let prod_consumer_thread = consumer.thread().clone();
    let producer = thread::spawn(move || {
        let mut seq = 0u32;
        while seq < TOTAL_ITEMS {
            if prod_shared.timed_out.load(Ordering::Relaxed) {
                panic!("watchdog timeout in producer at seq={seq}");
            }
            // Vary batch size 1..=8 and periodically pause so consumer sleeps & wakes often.
            let burst = ((seq.wrapping_mul(17)) & 7) + 1;
            let batch_end = seq.saturating_add(burst).min(TOTAL_ITEMS);
            while seq < batch_end {
                let next = seq + 1;
                while next.wrapping_sub(prod_shared.doorbell.head()) > RING_CAP as u32 {
                    if prod_shared.timed_out.load(Ordering::Relaxed) {
                        panic!("watchdog timeout waiting for ring room at seq={next}");
                    }
                    thread::yield_now();
                }
                prod_shared.slots[(next as usize) & RING_MASK]
                    .store(payload_for(next), Ordering::Relaxed);
                seq = next;
            }
            if prod_shared.doorbell.submit(seq).is_yes() {
                prod_shared.os_wakes.fetch_add(1, Ordering::Relaxed);
                prod_consumer_thread.unpark();
            }
            if seq % 2048 < burst {
                thread::yield_now();
            }
        }
        prod_shared.producer_done.store(true, Ordering::Release);
    });

    producer.join().expect("producer panicked");
    consumer.join().expect("consumer panicked");
    watchdog.join().expect("watchdog panicked");

    let elapsed = start.elapsed();
    let stats = shared.doorbell.stats();
    assert!(!shared.timed_out.load(Ordering::Acquire), "stress test hit watchdog timeout");
    assert_eq!(shared.consumed.load(Ordering::Acquire), TOTAL_ITEMS);
    assert_eq!(shared.doorbell.head(), TOTAL_ITEMS);
    assert_eq!(shared.doorbell.pending(), 0);
    assert!(stats.kicks_sent + stats.kicks_skipped > 0);

    eprintln!(
        "[doorbell_dekker] 1M stress OK in {:.2} ms | kicks_sent={} kicks_skipped={} spurious_rechecks={} os_sleeps={} os_wakes={}",
        elapsed.as_secs_f64() * 1000.0,
        stats.kicks_sent,
        stats.kicks_skipped,
        stats.spurious_rechecks,
        shared.os_sleeps.load(Ordering::Relaxed),
        shared.os_wakes.load(Ordering::Relaxed),
    );
}

#[test]
fn stress_dekker_sleep_wake_torture() {
    const ITERS: u32 = 100_000;
    const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(20);

    let doorbell = Arc::new(Doorbell::new(0));
    let timed_out = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));

    let c_db = Arc::clone(&doorbell);
    let c_to = Arc::clone(&timed_out);
    let c_done = Arc::clone(&done);
    let consumer = thread::spawn(move || {
        let mut seen = 0u32;
        while seen < ITERS {
            if c_to.load(Ordering::Relaxed) {
                panic!("torture watchdog timeout in consumer at seen={seen}");
            }
            match c_db.sleep_if_idle() {
                SleepState::StayAwake { put } => {
                    seen = put;
                    c_db.mark_seen(seen);
                }
                SleepState::Sleep => {
                    thread::park_timeout(Duration::from_millis(50));
                    let put = c_db.wake_ack();
                    if put != seen {
                        seen = put;
                        c_db.mark_seen(seen);
                    }
                }
            }
        }
        c_done.store(true, Ordering::Release);
    });

    let c_thread = consumer.thread().clone();
    let deadline = Instant::now() + WATCHDOG_TIMEOUT;
    let wd_to = Arc::clone(&timed_out);
    let wd_done = Arc::clone(&done);
    let wd_thread = consumer.thread().clone();
    let watchdog = thread::spawn(move || {
        while !wd_done.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                wd_to.store(true, Ordering::Release);
                wd_thread.unpark();
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    });

    for seq in 1..=ITERS {
        if doorbell.submit(seq).is_yes() {
            c_thread.unpark();
        }
        if seq & 7 == 0 {
            core::hint::spin_loop();
        }
    }

    consumer.join().expect("torture consumer panicked");
    watchdog.join().expect("torture watchdog panicked");
    assert!(!timed_out.load(Ordering::Acquire), "torture test timed out");
    assert_eq!(doorbell.head(), ITERS);
    let stats = doorbell.stats();
    eprintln!(
        "[doorbell_dekker] torture 100k OK | kicks_sent={} kicks_skipped={} spurious_rechecks={}",
        stats.kicks_sent, stats.kicks_skipped, stats.spurious_rechecks
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
fn bench_fast_path_vs_forced_wake() {
    const SAMPLES: usize = 2_000;
    const BATCH: u32 = 64;

    // Warmup
    let warm = Doorbell::new_awake(0);
    for i in 1..=10_000u32 {
        black_box(warm.submit(black_box(i)));
    }

    // 1. Dekker fast-path (awake == 1, kicks_skipped == 100%)
    let db_fast = Doorbell::new_awake(0);
    let mut fast_ns = Vec::with_capacity(SAMPLES);
    let mut seq = 0u32;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            seq = seq.wrapping_add(1);
            let k = db_fast.submit(black_box(seq));
            debug_assert_eq!(k, NeedKick::No);
            black_box(k);
        }
        let dt = t0.elapsed().as_nanos() as f64 / f64::from(BATCH);
        fast_ns.push(dt);
    }
    fast_ns.sort_by(|a, b| a.total_cmp(b));
    let fast_stats = db_fast.stats();
    assert_eq!(fast_stats.kicks_sent, 0);
    assert_eq!(fast_stats.kicks_skipped, SAMPLES as u64 * u64::from(BATCH));

    // 2. Forced wake path (awake == 0, every submit returns NeedKick::Yes and
    //    calls thread::unpark on a live idle peer thread, modeling an OS wake).
    let stop = Arc::new(AtomicBool::new(false));
    let s_stop = Arc::clone(&stop);
    let waiter = thread::spawn(move || {
        while !s_stop.load(Ordering::Relaxed) {
            thread::park();
        }
    });
    let waiter_thread = waiter.thread().clone();
    let db_wake = Doorbell::new(0);
    let mut wake_ns = Vec::with_capacity(SAMPLES);
    seq = 0;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            seq = seq.wrapping_add(1);
            let k = db_wake.submit(black_box(seq));
            debug_assert_eq!(k, NeedKick::Yes);
            if k.is_yes() {
                waiter_thread.unpark();
            }
            black_box(k);
        }
        let dt = t0.elapsed().as_nanos() as f64 / f64::from(BATCH);
        wake_ns.push(dt);
    }
    stop.store(true, Ordering::Release);
    waiter_thread.unpark();
    waiter.join().expect("waiter panicked");
    wake_ns.sort_by(|a, b| a.total_cmp(b));
    let wake_stats = db_wake.stats();
    assert_eq!(wake_stats.kicks_sent, SAMPLES as u64 * u64::from(BATCH));
    assert_eq!(wake_stats.kicks_skipped, 0);

    // 3. Forced-wake decision only (no OS unpark) to isolate Dekker branch cost.
    let db_kick_only = Doorbell::new(0);
    let mut kick_only_ns = Vec::with_capacity(SAMPLES);
    seq = 0;
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..BATCH {
            seq = seq.wrapping_add(1);
            let k = db_kick_only.submit(black_box(seq));
            debug_assert_eq!(k, NeedKick::Yes);
            black_box(k);
        }
        let dt = t0.elapsed().as_nanos() as f64 / f64::from(BATCH);
        kick_only_ns.push(dt);
    }
    kick_only_ns.sort_by(|a, b| a.total_cmp(b));

    eprintln!(
        "[doorbell_dekker] bench (BATCH={BATCH}, SAMPLES={SAMPLES}, host={} {} — NOT x86_64 x17 R1 PDX ~8.5us kick):",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    eprintln!(
        "  dekker_fast_path (kicks_skipped): min={:.1}ns p50={:.1}ns p99={:.1}ns",
        fast_ns[0],
        percentile(&fast_ns, 0.50),
        percentile(&fast_ns, 0.99),
    );
    eprintln!(
        "  dekker_need_kick (no unpark):     min={:.1}ns p50={:.1}ns p99={:.1}ns",
        kick_only_ns[0],
        percentile(&kick_only_ns, 0.50),
        percentile(&kick_only_ns, 0.99),
    );
    eprintln!(
        "  forced_wake (submit + unpark):    min={:.1}ns p50={:.1}ns p99={:.1}ns",
        wake_ns[0],
        percentile(&wake_ns, 0.50),
        percentile(&wake_ns, 0.99),
    );
}
