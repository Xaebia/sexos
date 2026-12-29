// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host regression test for MW10-B (SMP `IF=0` TLB shootdown deadlock
//! closure on `views::VIEWS` and `program_tenancy::POOL`):
//!
//! 1. 2-thread contention proof:
//!    - Negative case: Core 0 holds a spinlock and requests a TLB shootdown while Core 1
//!      spins on raw `.lock()` with `IF=0` (no `tlb::service()`) -> deadlocks (hits timeout).
//!    - Positive case: Core 1 contends via `try_lock() + tlb::service()` -> answers Core 0's
//!      shootdown from the pre-acquire spin loop, Core 0 releases, Core 1 acquires cleanly.
//!    - Multi-round stress across `POOL -> VIEWS` lock nesting with zero deadlocks and
//!      strictly pre-acquire `tlb::service()` invocations.
//! 2. Source-wiring audit:
//!    - Zero raw `VIEWS.lock()` / `POOL.lock()` calls remain in `kernel/src/views.rs` or
//!      `kernel/src/program_tenancy.rs`.
//!    - `lock_views()` and `lock_pool()` pump `crate::smp::tlb::service()` strictly in the
//!      pre-acquire `try_lock()` spin loop (never while holding the guard).
//!
//! Compile & run:
//!   rustc --edition=2021 --test tests/views_tlb_lock.rs -o /tmp/mw10-b-tlb && /tmp/mw10-b-tlb

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Minimal test spinlock mirroring `spin::Mutex` (no OS sleep, pure CAS spin).
struct SpinLock {
    locked: AtomicBool,
}

struct SpinGuard<'a>(&'a SpinLock);

impl Drop for SpinGuard<'_> {
    fn drop(&mut self) {
        self.0.locked.store(false, Ordering::Release);
    }
}

impl SpinLock {
    const fn new() -> Self {
        Self { locked: AtomicBool::new(false) }
    }

    fn try_lock(&self) -> Option<SpinGuard<'_>> {
        self.locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| SpinGuard(self))
    }

    /// Raw spinlock acquisition WITHOUT pumping `tlb::service()` (the buggy `IF=0` pattern).
    fn raw_lock(&self) -> SpinGuard<'_> {
        loop {
            if let Some(g) = self.try_lock() {
                return g;
            }
            core::hint::spin_loop();
        }
    }

    /// Kintsugi `IF=0`-safe acquisition: pumps `tlb::service()` strictly while contending.
    fn lock_with_tlb_service(&self, bus: &ShootdownBus) -> SpinGuard<'_> {
        loop {
            if let Some(g) = self.try_lock() {
                return g;
            }
            bus.tlb_service();
            core::hint::spin_loop();
        }
    }
}

/// Simulated 2-core TLB shootdown rendezvous under `IF=0` (IPIs masked on Core 1,
/// so Core 1 can only acknowledge a shootdown by polling `tlb_service()`).
struct ShootdownBus {
    pending_for_core1: AtomicBool,
    acked_by_core1: AtomicBool,
    serviced: AtomicUsize,
}

impl ShootdownBus {
    const fn new() -> Self {
        Self {
            pending_for_core1: AtomicBool::new(false),
            acked_by_core1: AtomicBool::new(false),
            serviced: AtomicUsize::new(0),
        }
    }

    /// Core 0 requests a TLB shootdown and waits for Core 1's ACK (bounded timeout).
    fn request_shootdown(&self, timeout: Duration) -> Result<(), &'static str> {
        self.acked_by_core1.store(false, Ordering::Relaxed);
        self.pending_for_core1.store(true, Ordering::Release);
        let start = Instant::now();
        while !self.acked_by_core1.load(Ordering::Acquire) {
            if start.elapsed() >= timeout {
                self.pending_for_core1.store(false, Ordering::Relaxed);
                return Err("TLB_SHOOTDOWN_DEADLOCK");
            }
            core::hint::spin_loop();
        }
        Ok(())
    }

    /// Mirrors `crate::smp::tlb::service()` on Core 1.
    fn tlb_service(&self) {
        if self.pending_for_core1.swap(false, Ordering::AcqRel) {
            self.serviced.fetch_add(1, Ordering::Relaxed);
            self.acked_by_core1.store(true, Ordering::Release);
        }
    }
}

#[test]
fn raw_spinlock_under_if0_deadlocks_on_tlb_shootdown() {
    let lock = Arc::new(SpinLock::new());
    let bus = Arc::new(ShootdownBus::new());
    let core1_spinning = Arc::new(AtomicBool::new(false));

    // Core 0 acquires the lock first.
    let guard = lock.raw_lock();

    let l1 = Arc::clone(&lock);
    let s1 = Arc::clone(&core1_spinning);
    let t1 = std::thread::spawn(move || {
        s1.store(true, Ordering::Release);
        // Core 1 spins on raw `.lock()` with IF=0 and never pumps `tlb_service()`.
        let _g = l1.raw_lock();
    });

    while !core1_spinning.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    // Give Core 1 a moment to enter the raw spin loop.
    std::thread::sleep(Duration::from_millis(5));

    // Core 0 requests a TLB shootdown while holding the lock -> MUST time out (deadlock)!
    let res = bus.request_shootdown(Duration::from_millis(40));
    assert_eq!(res, Err("TLB_SHOOTDOWN_DEADLOCK"), "raw .lock() must deadlock on shootdown");
    assert_eq!(bus.serviced.load(Ordering::Relaxed), 0);

    // Release lock so Core 1 exits cleanly.
    drop(guard);
    t1.join().unwrap();
}

#[test]
fn try_lock_with_tlb_service_resolves_shootdown_without_deadlock() {
    let lock = Arc::new(SpinLock::new());
    let bus = Arc::new(ShootdownBus::new());
    let core1_spinning = Arc::new(AtomicBool::new(false));

    let guard = lock.lock_with_tlb_service(&bus);

    let l1 = Arc::clone(&lock);
    let b1 = Arc::clone(&bus);
    let s1 = Arc::clone(&core1_spinning);
    let t1 = std::thread::spawn(move || {
        s1.store(true, Ordering::Release);
        // Core 1 contends via `try_lock() + tlb_service()`.
        let _g = l1.lock_with_tlb_service(&b1);
    });

    while !core1_spinning.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    // Core 0 requests a TLB shootdown while holding the lock -> Core 1 answers immediately!
    bus.request_shootdown(Duration::from_secs(2))
        .expect("try_lock + tlb::service must answer shootdown without deadlock");
    assert_eq!(bus.serviced.load(Ordering::Relaxed), 1);

    drop(guard);
    t1.join().unwrap();
}

#[test]
fn nested_pool_to_views_stress_200_rounds_zero_deadlocks() {
    let pool = Arc::new(SpinLock::new());
    let views = Arc::new(SpinLock::new());
    let bus = Arc::new(ShootdownBus::new());
    let done = Arc::new(AtomicBool::new(false));
    let core1_acquired = Arc::new(AtomicUsize::new(0));

    let p1 = Arc::clone(&pool);
    let v1 = Arc::clone(&views);
    let b1 = Arc::clone(&bus);
    let d1 = Arc::clone(&done);
    let a1 = Arc::clone(&core1_acquired);
    let t1 = std::thread::spawn(move || {
        while !d1.load(Ordering::Acquire) {
            // Contend on POOL, then VIEWS (matching `program_tenancy::with_row -> views::open`).
            let _gp = p1.lock_with_tlb_service(&b1);
            let _gv = v1.lock_with_tlb_service(&b1);
            a1.fetch_add(1, Ordering::Relaxed);
            // Always service any pending shootdown between acquisitions as well.
            drop(_gv);
            drop(_gp);
            b1.tlb_service();
        }
        // Drain any final shootdown before exit.
        b1.tlb_service();
    });

    for _ in 0..200 {
        let gp = pool.lock_with_tlb_service(&bus);
        {
            let _gv = views.lock_with_tlb_service(&bus);
        }
        // Mirrors `program_tenancy::claim_boot` calling `views::close` -> `flush_everywhere`
        // while holding `POOL`.
        bus.request_shootdown(Duration::from_secs(2))
            .expect("POOL holder shootdown must never deadlock");
        drop(gp);
    }

    done.store(true, Ordering::Release);
    t1.join().unwrap();
    assert_eq!(bus.serviced.load(Ordering::Relaxed), 200);
    assert!(core1_acquired.load(Ordering::Relaxed) > 0);
}

fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn kernel_source_has_zero_raw_views_or_pool_locks_and_pumps_tlb_only_pre_acquire() {
    let views_src = std::fs::read_to_string("kernel/src/views.rs").expect("read views.rs");
    let tenancy_src =
        std::fs::read_to_string("kernel/src/program_tenancy.rs").expect("read program_tenancy.rs");

    let views_code = strip_line_comments(&views_src);
    let tenancy_code = strip_line_comments(&tenancy_src);

    // Zero raw `.lock()` calls on VIEWS or POOL (or any other Mutex in either file).
    assert!(
        !views_code.contains(".lock("),
        "kernel/src/views.rs must contain zero raw .lock() calls"
    );
    assert!(
        !tenancy_code.contains(".lock("),
        "kernel/src/program_tenancy.rs must contain zero raw .lock() calls"
    );

    // Helper functions exist and use `try_lock()` + `crate::smp::tlb::service()`.
    let lock_views_body = views_code
        .split("fn lock_views()")
        .nth(1)
        .expect("fn lock_views() must exist in views.rs")
        .split("\n}")
        .next()
        .unwrap();
    assert!(lock_views_body.contains("VIEWS.try_lock()"));
    assert!(lock_views_body.contains("crate::smp::tlb::service()"));
    assert!(lock_views_body.contains("core::hint::spin_loop()"));

    let lock_pool_body = tenancy_code
        .split("fn lock_pool()")
        .nth(1)
        .expect("fn lock_pool() must exist in program_tenancy.rs")
        .split("\n}")
        .next()
        .unwrap();
    assert!(lock_pool_body.contains("POOL.try_lock()"));
    assert!(lock_pool_body.contains("crate::smp::tlb::service()"));
    assert!(lock_pool_body.contains("core::hint::spin_loop()"));

    // `tlb::service()` appears ONLY once in each file (strictly inside the pre-acquire helper).
    assert_eq!(
        views_code.matches("tlb::service()").count(),
        1,
        "views.rs must call tlb::service() only inside lock_views() pre-acquire loop"
    );
    assert_eq!(
        tenancy_code.matches("tlb::service()").count(),
        1,
        "program_tenancy.rs must call tlb::service() only inside lock_pool() pre-acquire loop"
    );

    // Verify all acquisition sites use the helpers (6 in views.rs, 3 in program_tenancy.rs).
    // +1 for the `fn lock_*()` definition itself.
    assert_eq!(
        views_code.matches("lock_views()").count(),
        7,
        "expected 1 def + 6 call sites of lock_views() in views.rs"
    );
    assert_eq!(
        tenancy_code.matches("lock_pool()").count(),
        4,
        "expected 1 def + 3 call sites of lock_pool() in program_tenancy.rs"
    );
}
