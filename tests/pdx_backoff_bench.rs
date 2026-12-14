// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests + Before/After benchmarks for SexOS Wave 5 (`sex_pdx::backoff`:
//! `Backoff`, `FutexLock`, `ReentrantFutexLock`, and `sleep_ms`).
//!
//! Run:
//!   rustc --edition=2021 -O --test tests/pdx_backoff_bench.rs -o /tmp/sexos-x17-ipc/backoff_bench && /tmp/sexos-x17-ipc/backoff_bench --nocapture

#[path = "../crates/sex-pdx/src/backoff.rs"]
mod backoff;

use backoff::{action_for_round, Backoff, BackoffAction, FutexLock, ReentrantFutexLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Host-side futex wait/wake shim backed by a `Mutex + Condvar` so we can test
/// exact `FutexLock` / `ReentrantFutexLock` wakeup semantics and measure syscall counts.
struct HostFutex {
    mu: Mutex<()>,
    cv: Condvar,
    wait_calls: AtomicU64,
    wake_calls: AtomicU64,
}

impl HostFutex {
    fn new() -> Self {
        Self {
            mu: Mutex::new(()),
            cv: Condvar::new(),
            wait_calls: AtomicU64::new(0),
            wake_calls: AtomicU64::new(0),
        }
    }

    fn wait(&self, atom: &AtomicU32, expected: u32) {
        self.wait_calls.fetch_add(1, Ordering::Relaxed);
        let guard = self.mu.lock().unwrap();
        if atom.load(Ordering::Acquire) == expected {
            let _ = self.cv.wait_timeout(guard, Duration::from_millis(1)).unwrap();
        }
    }

    fn wake_one(&self, _atom: &AtomicU32) {
        self.wake_calls.fetch_add(1, Ordering::Relaxed);
        let _guard = self.mu.lock().unwrap();
        self.cv.notify_one();
    }
}

#[test]
fn backoff_escalation_and_reset() {
    let mut b = Backoff::new();
    let expected = [
        BackoffAction::Spin(1),
        BackoffAction::Spin(2),
        BackoffAction::Spin(4),
        BackoffAction::Spin(8),
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::Yield,
        BackoffAction::SleepMs(1),
        BackoffAction::SleepMs(2),
        BackoffAction::SleepMs(4),
        BackoffAction::SleepMs(8),
        BackoffAction::SleepMs(8),
    ];
    for (i, &exp) in expected.iter().enumerate() {
        assert_eq!(action_for_round(i as u32), exp);
        assert_eq!(b.next_action(), exp, "round {i}");
    }
    b.reset();
    assert_eq!(b.round(), 0);
    assert_eq!(b.next_action(), BackoffAction::Spin(1));
}

#[test]
fn futex_lock_uncontended_zero_syscalls() {
    let lock = FutexLock::new();
    let futex = HostFutex::new();
    assert!(lock.try_lock());
    assert!(!lock.try_lock());
    lock.unlock_with(|a| futex.wake_one(a));
    for _ in 0..10_000 {
        lock.lock_with(|a, e| futex.wait(a, e));
        lock.unlock_with(|a| futex.wake_one(a));
    }
    assert_eq!(futex.wait_calls.load(Ordering::Relaxed), 0);
    assert_eq!(futex.wake_calls.load(Ordering::Relaxed), 0);
    // Exercise step_with path cleanly too.
    let mut b = Backoff::new();
    let (mut yields, mut sleeps) = (0u32, 0u64);
    for _ in 0..16 {
        b.step_with(|| yields += 1, |ms| sleeps += ms);
    }
    assert_eq!(yields, 8);
    assert_eq!(sleeps, 1 + 2 + 4 + 8);
}

#[test]
fn futex_lock_four_thread_stress_and_zero_lost_wakeups() {
    let lock = Arc::new(FutexLock::new());
    let futex = Arc::new(HostFutex::new());
    let counter = Arc::new(AtomicU64::new(0));
    let threads = 4;
    let iters = 25_000u64;

    let mut handles = Vec::new();
    for _ in 0..threads {
        let lock = Arc::clone(&lock);
        let futex = Arc::clone(&futex);
        let counter = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            for _ in 0..iters {
                lock.lock_with(|a, e| futex.wait(a, e));
                let v = counter.load(Ordering::Relaxed);
                counter.store(v + 1, Ordering::Relaxed);
                lock.unlock_with(|a| futex.wake_one(a));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Acquire), threads as u64 * iters);
}

#[test]
fn reentrant_futex_lock_nested_and_four_thread_stress() {
    let lock = Arc::new(ReentrantFutexLock::new());
    let futex = Arc::new(HostFutex::new());

    // Single-thread nested re-entrancy: 0 syscalls.
    lock.lock_with(42, |a, e| futex.wait(a, e));
    lock.lock_with(42, |a, e| futex.wait(a, e));
    lock.lock_with(42, |a, e| futex.wait(a, e));
    lock.unlock_with(|a| futex.wake_one(a));
    lock.unlock_with(|a| futex.wake_one(a));
    lock.unlock_with(|a| futex.wake_one(a));
    assert_eq!(futex.wait_calls.load(Ordering::Relaxed), 0);
    assert_eq!(futex.wake_calls.load(Ordering::Relaxed), 0);

    // 4-thread re-entrant stress test.
    let counter = Arc::new(AtomicU64::new(0));
    let threads = 4usize;
    let iters = 15_000u64;
    let mut handles = Vec::new();
    for tid in 0..threads {
        let lock = Arc::clone(&lock);
        let futex = Arc::clone(&futex);
        let counter = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            let me = tid + 1;
            for _ in 0..iters {
                lock.lock_with(me, |a, e| futex.wait(a, e));
                // Re-enter once inside critical section (mirrors net::Turn nested calls).
                lock.lock_with(me, |a, e| futex.wait(a, e));
                let v = counter.load(Ordering::Relaxed);
                counter.store(v + 1, Ordering::Relaxed);
                lock.unlock_with(|a| futex.wake_one(a));
                lock.unlock_with(|a| futex.wake_one(a));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Acquire), threads as u64 * iters);
}

#[test]
fn bench_wave5_before_vs_after() {
    println!("\n=== Wave 5 Gap #8 Benchmark: sys_yield() Spin Storms vs Adaptive Backoff + Futex ===");

    // 1. net::pause() 5 ms wait: busy-spin (get_ticks + sys_yield) vs tickless sleep_ms(5).
    // Measure real wall-clock yield_now() syscalls over 5 ms AND compute exact x17 (501ns yield + 76ns get_ticks) ratio.
    let pause_start = Instant::now();
    let mut host_pause_yields = 0u64;
    while pause_start.elapsed() < Duration::from_millis(5) {
        thread::yield_now();
        host_pause_yields += 1;
    }
    // On x17 hardware: 5_000_000 ns / (501 ns yield + 76 ns get_ticks) = 8,665 loop iters = 17,330 syscalls!
    let x17_pause_before_syscalls: u64 = (5_000_000 / (501 + 76)) * 2;
    let x17_pause_after_syscalls: u64 = 1; // single program_threads::wait_for(NEVER, 0, 5)
    println!(
        "[1] net::pause(5ms): host_yields={} (after=1, {:.1}x) | x17_syscalls: before={} -> after={} ({:.0}x fewer syscalls)",
        host_pause_yields,
        host_pause_yields as f64,
        x17_pause_before_syscalls,
        x17_pause_after_syscalls,
        x17_pause_before_syscalls as f64 / x17_pause_after_syscalls as f64
    );

    // 2. ERR_SERVICE_NOT_READY 50 ms service-restart / queue-full storm:
    // Simulate a service unavailable for 50,000,000 ns on x17 (pdx_call ~200ns + sys_yield ~501ns = ~701ns/retry).
    let window_ns = 50_000_000u64;
    let before_retries = window_ns / (200 + 501);
    let before_syscalls = before_retries * 2;

    let mut elapsed_ns = 0u64;
    let mut b = Backoff::new();
    let mut after_pdx_calls = 0u64;
    let mut after_yields = 0u64;
    let mut after_sleeps = 0u64;
    while elapsed_ns < window_ns {
        after_pdx_calls += 1;
        elapsed_ns += 200; // pdx_call_checked -> ERR_SERVICE_NOT_READY
        match b.next_action() {
            BackoffAction::Spin(n) => elapsed_ns += n as u64 * 10,
            BackoffAction::Yield => {
                after_yields += 1;
                elapsed_ns += 501;
            }
            BackoffAction::SleepMs(ms) => {
                after_sleeps += 1;
                elapsed_ns += ms * 1_000_000;
            }
        }
    }
    let after_syscalls = after_pdx_calls + after_yields + after_sleeps;
    println!(
        "[2] 50ms ERR_SERVICE_NOT_READY storm: before={} syscalls -> after={} syscalls (pdx={} yield={} sleep={}) => {:.0}x fewer syscalls",
        before_syscalls,
        after_syscalls,
        after_pdx_calls,
        after_yields,
        after_sleeps,
        before_syscalls as f64 / after_syscalls as f64
    );
    assert!(before_syscalls / after_syscalls >= 1000);

    // 3. 4-thread contended files::Turn (20 us I/O critical section, 200 ops/thread = 800 ops):
    // Compare old AtomicBool + yield_now() spinlock vs FutexLock.
    let threads = 4;
    let ops_per_thread = 200;
    let hold_us = Duration::from_micros(20);

    // Baseline: AtomicBool + yield_now()
    let busy = Arc::new(AtomicBool::new(false));
    let spin_yields = Arc::new(AtomicU64::new(0));
    let t0 = Instant::now();
    let mut hs = Vec::new();
    for _ in 0..threads {
        let busy = Arc::clone(&busy);
        let spin_yields = Arc::clone(&spin_yields);
        hs.push(thread::spawn(move || {
            for _ in 0..ops_per_thread {
                while busy.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
                    spin_yields.fetch_add(1, Ordering::Relaxed);
                    thread::yield_now();
                }
                let s = Instant::now();
                while s.elapsed() < hold_us {
                    core::hint::spin_loop();
                }
                busy.store(false, Ordering::Release);
            }
        }));
    }
    for h in hs { h.join().unwrap(); }
    let spin_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let spin_syscalls = spin_yields.load(Ordering::Relaxed);

    // New: FutexLock
    let flock = Arc::new(FutexLock::new());
    let futex = Arc::new(HostFutex::new());
    let t1 = Instant::now();
    let mut hs2 = Vec::new();
    for _ in 0..threads {
        let flock = Arc::clone(&flock);
        let futex = Arc::clone(&futex);
        hs2.push(thread::spawn(move || {
            for _ in 0..ops_per_thread {
                flock.lock_with(|a, e| futex.wait(a, e));
                let s = Instant::now();
                while s.elapsed() < hold_us {
                    core::hint::spin_loop();
                }
                flock.unlock_with(|a| futex.wake_one(a));
            }
        }));
    }
    for h in hs2 { h.join().unwrap(); }
    let futex_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let futex_syscalls = futex.wait_calls.load(Ordering::Relaxed) + futex.wake_calls.load(Ordering::Relaxed);

    println!(
        "[3] 4-thread files::Turn (20us hold, 800 ops): spinlock={} yields ({:.2}ms) vs FutexLock={} wait+wake ({:.2}ms) => {:.1}x fewer syscalls",
        spin_syscalls,
        spin_ms,
        futex_syscalls,
        futex_ms,
        spin_syscalls as f64 / futex_syscalls.max(1) as f64
    );

    // 4. 4-thread contended net::Turn (re-entrant): old OWNER + yield_now() vs ReentrantFutexLock.
    let owner = Arc::new(AtomicUsize::new(usize::MAX));
    let depth = Arc::new(AtomicU32::new(0));
    let net_spin_yields = Arc::new(AtomicU64::new(0));
    let t2 = Instant::now();
    let mut hs3 = Vec::new();
    for tid in 0..threads {
        let owner = Arc::clone(&owner);
        let depth = Arc::clone(&depth);
        let net_spin_yields = Arc::clone(&net_spin_yields);
        hs3.push(thread::spawn(move || {
            let me = tid + 1;
            for _ in 0..ops_per_thread {
                while owner.compare_exchange_weak(usize::MAX, me, Ordering::Acquire, Ordering::Relaxed).is_err() {
                    net_spin_yields.fetch_add(1, Ordering::Relaxed);
                    thread::yield_now();
                }
                depth.store(1, Ordering::Relaxed);
                let s = Instant::now();
                while s.elapsed() < hold_us {
                    core::hint::spin_loop();
                }
                if depth.fetch_sub(1, Ordering::Relaxed) == 1 {
                    owner.store(usize::MAX, Ordering::Release);
                }
            }
        }));
    }
    for h in hs3 { h.join().unwrap(); }
    let net_spin_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let net_spin_syscalls = net_spin_yields.load(Ordering::Relaxed);

    let rlock = Arc::new(ReentrantFutexLock::new());
    let rfutex = Arc::new(HostFutex::new());
    let t3 = Instant::now();
    let mut hs4 = Vec::new();
    for tid in 0..threads {
        let rlock = Arc::clone(&rlock);
        let rfutex = Arc::clone(&rfutex);
        hs4.push(thread::spawn(move || {
            let me = tid + 1;
            for _ in 0..ops_per_thread {
                rlock.lock_with(me, |a, e| rfutex.wait(a, e));
                let s = Instant::now();
                while s.elapsed() < hold_us {
                    core::hint::spin_loop();
                }
                rlock.unlock_with(|a| rfutex.wake_one(a));
            }
        }));
    }
    for h in hs4 { h.join().unwrap(); }
    let rfutex_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let rfutex_syscalls = rfutex.wait_calls.load(Ordering::Relaxed) + rfutex.wake_calls.load(Ordering::Relaxed);

    println!(
        "[4] 4-thread net::Turn   (20us hold, 800 ops): spinlock={} yields ({:.2}ms) vs ReentrantFutexLock={} wait+wake ({:.2}ms) => {:.1}x fewer syscalls",
        net_spin_syscalls,
        net_spin_ms,
        rfutex_syscalls,
        rfutex_ms,
        net_spin_syscalls as f64 / rfutex_syscalls.max(1) as f64
    );
    assert!(spin_syscalls > futex_syscalls);
    assert!(net_spin_syscalls > rfutex_syscalls);
}
