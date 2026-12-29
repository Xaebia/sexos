// SPDX-License-Identifier: GPL-3.0-only
//! Two-sided `SeqCst` Dekker `Status.awake` handshake for NVK v3 rings.
//!
//! Matches `crates/sex-gpu-nv/src/doorbell.rs`, `crates/sex-pdx/src/nvk_ring.rs`,
//! and `ports/mesa/winsys/sexos_nvk_ring.h`:
//! - Producer (`sexos_nvk3_publish`):
//!   `store(Ring.tail, SeqCst)` -> `load(Status.awake, SeqCst)` -> send PDX `Kick` iff `awake == 0`.
//! - Consumer (`sexgpu-nv`):
//!   - Active polling/draining: [`dekker_mark_awake`] publishes `Status.awake = 1` (`SeqCst`)
//!     for every alive (non-dead, non-lost) context and `0` for every dead/lost context.
//!   - Before any blocking sleep: [`dekker_prepare_sleep`] writes `Status.awake = 0` (`SeqCst`)
//!     for every context, executes `fence(Ordering::SeqCst)`, and re-reads `Ring.tail` (`SeqCst`)
//!     for every alive context against `expected_tail`. If any alive context has
//!     `tail != expected_tail`, sleep is aborted, `Status.awake = 1` is restored (`SeqCst`) with
//!     `fence(Ordering::SeqCst)`, and [`SleepDecision::HasWork`] is returned so the caller drains
//!     immediately without sleeping.
//!
//! Soundness: the total order of `SeqCst` operations on both sides guarantees that either the
//! consumer observes the producer's new `Ring.tail != expected_tail` (and aborts sleep) or the
//! producer observes `Status.awake == 0` (and sends `Kick`). A wakeup is never lost.

#![deny(warnings)]

use core::mem::{align_of, size_of};
use core::sync::atomic::{fence, AtomicU32, Ordering};

/// `Status.awake` value indicating the service is asleep (or arming sleep) or the context is dead.
pub const AWAKE_SLEEPING: u32 = 0;
/// `Status.awake` value indicating the service is actively polling and will execute the Dekker
/// sleep check before blocking.
pub const AWAKE_ACTIVE: u32 = 1;

const _: () = {
    assert!(size_of::<AtomicU32>() == size_of::<u32>());
    assert!(align_of::<AtomicU32>() == align_of::<u32>());
};

/// Result of [`dekker_prepare_sleep`] / [`dekker_finish_sleep_check`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepDecision {
    /// Every context has `Status.awake == 0` and every alive context had
    /// `Ring.tail == expected_tail` after `fence(Ordering::SeqCst)`. Safe to sleep.
    MaySleep,
    /// At least one alive context had `Ring.tail != expected_tail` after `fence(Ordering::SeqCst)`.
    /// Sleep was aborted and `Status.awake` was restored to `1` for every alive context
    /// (dead/lost contexts remained `0`). Drain immediately.
    HasWork,
}

/// Shared-memory endpoints and liveness state for one NVK v3 context participating in the
/// two-sided `SeqCst` Dekker `awake` handshake.
#[derive(Clone, Copy, Debug)]
pub struct DekkerSlot {
    /// Pointer to `Ring.tail` (`u32` at offset 0 of the 4 KiB ring page).
    pub ring_tail: *const u32,
    /// Pointer to `Status.awake` (`u32` at offset 28 of the 4 KiB status page).
    pub status_awake: *mut u32,
    /// Expected `Ring.tail` when no new records have arrived (`queues.head(slot)`, or the last
    /// unsealed/parked `tail` already observed on this pass).
    pub expected_tail: u32,
    /// `true` iff the lane is alive and this context is not lost.
    /// Dead / lost contexts ALWAYS keep `Status.awake == 0` and never abort sleep.
    pub alive: bool,
}

impl DekkerSlot {
    pub const EMPTY: Self = Self {
        ring_tail: core::ptr::null(),
        status_awake: core::ptr::null_mut(),
        expected_tail: 0,
        alive: false,
    };
}

/// Atomically store `Status.awake` with `SeqCst` ordering.
///
/// # Safety
/// `status_awake` must be non-null, 4-byte aligned, and valid for atomic `u32` writes.
#[inline]
pub unsafe fn store_awake(status_awake: *mut u32, val: u32) {
    // SAFETY: caller guarantees alignment and validity; AtomicU32 has identical layout to u32.
    unsafe { AtomicU32::from_ptr(status_awake).store(val, Ordering::SeqCst) };
}

/// Atomically load `Ring.tail` with `SeqCst` ordering.
///
/// # Safety
/// `ring_tail` must be non-null, 4-byte aligned, and valid for atomic `u32` reads.
#[inline]
pub unsafe fn load_tail(ring_tail: *const u32) -> u32 {
    // SAFETY: caller guarantees alignment and validity; read-only atomic load via AtomicU32.
    unsafe { (*(ring_tail as *const AtomicU32)).load(Ordering::SeqCst) }
}

/// Publish `Status.awake = 1` (`SeqCst`) on every alive context and `0` on every dead/lost
/// context, followed by `fence(Ordering::SeqCst)`.
///
/// # Safety
/// Every non-null `status_awake` pointer in `slots` must be 4-byte aligned and valid for atomic
/// `u32` writes.
pub unsafe fn dekker_mark_awake(slots: &[DekkerSlot]) {
    for slot in slots {
        if !slot.status_awake.is_null() {
            let val = if slot.alive { AWAKE_ACTIVE } else { AWAKE_SLEEPING };
            // SAFETY: caller guarantees valid aligned status_awake pointer.
            unsafe { store_awake(slot.status_awake, val) };
        }
    }
    fence(Ordering::SeqCst);
}

/// First half of the consumer Dekker sleep handshake: write `Status.awake = 0` (`SeqCst`) on
/// every context and issue `fence(Ordering::SeqCst)`.
///
/// Exposed separately for deterministic interleaving tests and internal control-plane waits.
///
/// # Safety
/// Every non-null `status_awake` pointer in `slots` must be 4-byte aligned and valid for atomic
/// `u32` writes.
pub unsafe fn dekker_arm_sleep(slots: &[DekkerSlot]) {
    for slot in slots {
        if !slot.status_awake.is_null() {
            // SAFETY: caller guarantees valid aligned status_awake pointer.
            unsafe { store_awake(slot.status_awake, AWAKE_SLEEPING) };
        }
    }
    fence(Ordering::SeqCst);
}

/// Second half of the consumer Dekker sleep handshake: re-read `Ring.tail` (`SeqCst`) on every
/// alive context and compare against `expected_tail`.
///
/// If ANY alive context has `tail != expected_tail`, restores `Status.awake = 1` (`SeqCst`) on
/// every alive context (leaving dead/lost contexts at `0`), fences `SeqCst`, and returns
/// [`SleepDecision::HasWork`]. Otherwise returns [`SleepDecision::MaySleep`].
///
/// Must only be called after [`dekker_arm_sleep`].
///
/// # Safety
/// Every non-null `ring_tail` / `status_awake` pointer in `slots` must be 4-byte aligned and
/// valid for atomic `u32` reads / writes respectively.
pub unsafe fn dekker_finish_sleep_check(slots: &[DekkerSlot]) -> SleepDecision {
    let mut has_work = false;
    for slot in slots {
        if !slot.alive || slot.ring_tail.is_null() {
            continue;
        }
        // SAFETY: caller guarantees valid aligned ring_tail pointer.
        let tail = unsafe { load_tail(slot.ring_tail) };
        if tail != slot.expected_tail {
            has_work = true;
            break;
        }
    }
    if has_work {
        // SAFETY: same precondition as this function.
        unsafe { dekker_mark_awake(slots) };
        SleepDecision::HasWork
    } else {
        SleepDecision::MaySleep
    }
}

/// Full consumer-side `SeqCst` Dekker sleep handshake across all active contexts:
/// 1. Set `Status.awake = 0` (`SeqCst`) on every context.
/// 2. Execute `fence(Ordering::SeqCst)`.
/// 3. Re-read `Ring.tail` (`SeqCst`) on every alive context vs `expected_tail`.
/// 4. If any alive context has `tail != expected_tail`, abort sleep, restore `Status.awake = 1`
///    on every alive context (keeping dead/lost contexts at `0`), `fence(SeqCst)`, and return
///    [`SleepDecision::HasWork`]. Otherwise return [`SleepDecision::MaySleep`].
///
/// # Safety
/// Every non-null `ring_tail` / `status_awake` pointer in `slots` must be 4-byte aligned and
/// valid for atomic `u32` reads / writes respectively.
pub unsafe fn dekker_prepare_sleep(slots: &[DekkerSlot]) -> SleepDecision {
    // SAFETY: forwarded from caller.
    unsafe {
        dekker_arm_sleep(slots);
        dekker_finish_sleep_check(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;
    use core::ptr::{addr_of, addr_of_mut};

    /// Exact ABI mirror of `sex_pdx::nvk_ring::Ring` / `struct sexos_nvk3_ring`.
    #[repr(C, align(4096))]
    struct TestRing {
        tail: u32,
        reserved: [u32; 15],
        records: [[u64; 8]; 63],
    }

    /// Exact ABI mirror of `sex_pdx::nvk_ring::Status` / `struct sexos_nvk3_status`.
    #[repr(C, align(4096))]
    struct TestStatus {
        magic: u32,
        version: u32,
        epoch: u64,
        context: u64,
        head: u32,
        awake: u32,
        completed: u64,
        lost: u32,
        reserved: u32,
        release_va: u64,
    }

    const _: () = {
        assert!(size_of::<TestRing>() == 4096);
        assert!(offset_of!(TestRing, tail) == 0);
        assert!(offset_of!(TestStatus, head) == 24);
        assert!(offset_of!(TestStatus, awake) == 28);
        assert!(offset_of!(TestStatus, lost) == 40);
    };

    impl TestRing {
        fn new(tail: u32) -> Self {
            Self {
                tail,
                reserved: [0; 15],
                records: [[0; 8]; 63],
            }
        }
    }

    impl TestStatus {
        fn new(head: u32, awake: u32, lost: u32) -> Self {
            Self {
                magic: 0x334b_564e,
                version: 3,
                epoch: 1,
                context: 1,
                head,
                awake,
                completed: 0,
                lost,
                reserved: 0,
                release_va: 0,
            }
        }
    }

    /// Exact Mesa C `sexos_nvk3_publish` producer sequence:
    /// `__atomic_store_n(&ring->tail, new_tail, __ATOMIC_SEQ_CST);`
    /// `return __atomic_load_n(&status->awake, __ATOMIC_SEQ_CST) == 0;`
    unsafe fn mesa_publish(ring: *mut TestRing, status: *const TestStatus, new_tail: u32) -> bool {
        unsafe {
            AtomicU32::from_ptr(addr_of_mut!((*ring).tail)).store(new_tail, Ordering::SeqCst);
            (*(addr_of!((*status).awake) as *const AtomicU32)).load(Ordering::SeqCst)
                == AWAKE_SLEEPING
        }
    }

    unsafe fn read_awake(status: *const TestStatus) -> u32 {
        unsafe { (*(addr_of!((*status).awake) as *const AtomicU32)).load(Ordering::SeqCst) }
    }

    fn slot_for(ring: &TestRing, status: &mut TestStatus, expected_tail: u32, alive: bool) -> DekkerSlot {
        DekkerSlot {
            ring_tail: addr_of!(ring.tail),
            status_awake: addr_of_mut!(status.awake),
            expected_tail,
            alive,
        }
    }

    #[test]
    fn active_state_publishes_awake_one() {
        let ring = TestRing::new(0);
        let mut status = TestStatus::new(0, AWAKE_SLEEPING, 0);
        let slots = [slot_for(&ring, &mut status, 0, true)];

        unsafe { dekker_mark_awake(&slots) };
        assert_eq!(unsafe { read_awake(&status) }, AWAKE_ACTIVE);
    }

    #[test]
    fn idle_check_transitions_awake_to_zero_and_returns_may_sleep() {
        let ring = TestRing::new(7);
        let mut status = TestStatus::new(7, AWAKE_ACTIVE, 0);
        let slots = [slot_for(&ring, &mut status, 7, true)];

        let decision = unsafe { dekker_prepare_sleep(&slots) };
        assert_eq!(decision, SleepDecision::MaySleep);
        assert_eq!(unsafe { read_awake(&status) }, AWAKE_SLEEPING);
    }

    #[test]
    fn race_in_dekker_window_aborts_sleep_and_restores_awake() {
        // Case A: Producer publishes while consumer is awake (skips kick!), then consumer
        // enters dekker_prepare_sleep -> MUST observe tail != head, abort sleep, restore awake=1.
        let mut ring_a = TestRing::new(4);
        let mut status_a = TestStatus::new(4, AWAKE_SLEEPING, 0);
        let slot_a = [DekkerSlot {
            ring_tail: addr_of!(ring_a.tail),
            status_awake: addr_of_mut!(status_a.awake),
            expected_tail: 4,
            alive: true,
        }];
        unsafe { dekker_mark_awake(&slot_a) };
        let need_kick = unsafe { mesa_publish(&mut ring_a, &status_a, 5) };
        assert!(!need_kick, "producer saw awake==1 and skipped Kick (0-Kick path)");

        let decision = unsafe { dekker_prepare_sleep(&slot_a) };
        assert_eq!(decision, SleepDecision::HasWork, "consumer must abort sleep and drain");
        assert_eq!(unsafe { read_awake(&status_a) }, AWAKE_ACTIVE);

        // Case B: Interleaving right inside the Dekker window — consumer arms sleep (awake=0 +
        // SeqCst fence), producer publishes tail before consumer's recheck. Producer sees
        // awake==0 (would kick) AND consumer ALSO sees tail!=head, aborts sleep, restores awake=1.
        let mut ring_b = TestRing::new(10);
        let mut status_b = TestStatus::new(10, AWAKE_ACTIVE, 0);
        let slot_b = [DekkerSlot {
            ring_tail: addr_of!(ring_b.tail),
            status_awake: addr_of_mut!(status_b.awake),
            expected_tail: 10,
            alive: true,
        }];
        unsafe { dekker_arm_sleep(&slot_b) };
        assert_eq!(unsafe { read_awake(&status_b) }, AWAKE_SLEEPING);
        let need_kick_b = unsafe { mesa_publish(&mut ring_b, &status_b, 11) };
        assert!(need_kick_b, "producer saw awake==0 after consumer armed sleep");

        let decision_b = unsafe { dekker_finish_sleep_check(&slot_b) };
        assert_eq!(decision_b, SleepDecision::HasWork);
        assert_eq!(unsafe { read_awake(&status_b) }, AWAKE_ACTIVE);
    }

    #[test]
    fn dead_context_always_stays_awake_zero() {
        let mut ring_live = TestRing::new(3);
        let mut status_live = TestStatus::new(3, AWAKE_ACTIVE, 0);
        // Dead context has stale pending tail (9 != 2) and stale awake==1 to prove overwrite.
        let ring_dead = TestRing::new(9);
        let mut status_dead = TestStatus::new(2, AWAKE_ACTIVE, 2);

        let slots = [
            DekkerSlot {
                ring_tail: addr_of!(ring_live.tail),
                status_awake: addr_of_mut!(status_live.awake),
                expected_tail: 3,
                alive: true,
            },
            DekkerSlot {
                ring_tail: addr_of!(ring_dead.tail),
                status_awake: addr_of_mut!(status_dead.awake),
                expected_tail: 2,
                alive: false,
            },
        ];

        // Mark awake: live -> 1, dead -> 0.
        unsafe { dekker_mark_awake(&slots) };
        assert_eq!(unsafe { read_awake(&status_live) }, AWAKE_ACTIVE);
        assert_eq!(unsafe { read_awake(&status_dead) }, AWAKE_SLEEPING);

        // Live context is idle; dead context's tail != expected_tail MUST NOT abort sleep.
        let decision = unsafe { dekker_prepare_sleep(&slots) };
        assert_eq!(decision, SleepDecision::MaySleep);
        assert_eq!(unsafe { read_awake(&status_live) }, AWAKE_SLEEPING);
        assert_eq!(unsafe { read_awake(&status_dead) }, AWAKE_SLEEPING);

        // Live context receives work -> aborts sleep and restores awake=1 ONLY on live context;
        // dead context MUST remain awake==0.
        unsafe {
            AtomicU32::from_ptr(addr_of_mut!(ring_live.tail)).store(4, Ordering::SeqCst);
        }
        let decision2 = unsafe { dekker_prepare_sleep(&slots) };
        assert_eq!(decision2, SleepDecision::HasWork);
        assert_eq!(unsafe { read_awake(&status_live) }, AWAKE_ACTIVE);
        assert_eq!(unsafe { read_awake(&status_dead) }, AWAKE_SLEEPING);
    }

    #[test]
    fn disarm_awake_clears_all_active_slots_and_forces_producer_kick() {
        let mut ring0 = TestRing::new(1);
        let mut status0 = TestStatus::new(1, AWAKE_SLEEPING, 0);
        let mut ring1 = TestRing::new(2);
        let mut status1 = TestStatus::new(2, AWAKE_SLEEPING, 0);
        let ring_dead = TestRing::new(9);
        let mut status_dead = TestStatus::new(0, AWAKE_ACTIVE, 2);

        let slots = [
            DekkerSlot {
                ring_tail: addr_of!(ring0.tail),
                status_awake: addr_of_mut!(status0.awake),
                expected_tail: 1,
                alive: true,
            },
            DekkerSlot {
                ring_tail: addr_of!(ring1.tail),
                status_awake: addr_of_mut!(status1.awake),
                expected_tail: 2,
                alive: true,
            },
            DekkerSlot {
                ring_tail: addr_of!(ring_dead.tail),
                status_awake: addr_of_mut!(status_dead.awake),
                expected_tail: 0,
                alive: false,
            },
        ];

        unsafe { dekker_mark_awake(&slots) };
        assert_eq!(unsafe { read_awake(&status0) }, AWAKE_ACTIVE);
        assert_eq!(unsafe { read_awake(&status1) }, AWAKE_ACTIVE);
        assert_eq!(unsafe { read_awake(&status_dead) }, AWAKE_SLEEPING);

        // Disarm before a blocking control call, Organza frame wait, empty_l2, or park():
        // every slot MUST drop to 0 so producers fall back to sending PDX Kick.
        unsafe { dekker_arm_sleep(&slots) };
        assert_eq!(unsafe { read_awake(&status0) }, AWAKE_SLEEPING);
        assert_eq!(unsafe { read_awake(&status1) }, AWAKE_SLEEPING);
        assert_eq!(unsafe { read_awake(&status_dead) }, AWAKE_SLEEPING);

        assert!(unsafe { mesa_publish(&mut ring0, &status0, 2) });
        assert!(unsafe { mesa_publish(&mut ring1, &status1, 3) });
    }

    #[test]
    fn wrapping_u32_tail_detects_wraparound_work() {
        let ring = TestRing::new(0);
        let mut status = TestStatus::new(u32::MAX, AWAKE_ACTIVE, 0);
        let slots = [slot_for(&ring, &mut status, u32::MAX, true)];

        let decision = unsafe { dekker_prepare_sleep(&slots) };
        assert_eq!(decision, SleepDecision::HasWork);
        assert_eq!(unsafe { read_awake(&status) }, AWAKE_ACTIVE);
    }

    #[test]
    fn multithreaded_dekker_stress_never_loses_wakeup_and_coalesces_kicks() {
        extern crate std;
        use std::sync::{Arc, Barrier, Condvar, Mutex};
        use std::thread;

        struct Shared {
            rings: [TestRing; 2],
            statuses: [TestStatus; 2],
            kick_lock: Mutex<bool>,
            kick_cv: Condvar,
            ready: Barrier,
        }
        // SAFETY: accesses to rings/statuses inside Shared use SeqCst atomics matching the
        // SPSC NVK v3 ring/status contract (producer writes Ring.tail, consumer writes Status.awake).
        unsafe impl Sync for Shared {}

        let shared = Arc::new(Shared {
            rings: [TestRing::new(0), TestRing::new(0)],
            statuses: [TestStatus::new(0, 0, 0), TestStatus::new(0, 0, 0)],
            kick_lock: Mutex::new(false),
            kick_cv: Condvar::new(),
            ready: Barrier::new(2),
        });

        const TOTAL_PER_CTX: u32 = 25_000;
        let producer_shared = Arc::clone(&shared);
        let producer = thread::spawn(move || -> u64 {
            producer_shared.ready.wait();
            let mut kicks = 0u64;
            for step in 1..=TOTAL_PER_CTX {
                for ctx in 0..2 {
                    let ring_ptr = addr_of!(producer_shared.rings[ctx]) as *mut TestRing;
                    let status_ptr = addr_of!(producer_shared.statuses[ctx]);
                    let need_kick = unsafe { mesa_publish(ring_ptr, status_ptr, step) };
                    if need_kick {
                        kicks += 1;
                        let mut guard = producer_shared.kick_lock.lock().unwrap();
                        *guard = true;
                        producer_shared.kick_cv.notify_one();
                    }
                }
            }
            kicks
        });

        let mut heads = [0u32; 2];
        let init_slots = [
            DekkerSlot {
                ring_tail: addr_of!(shared.rings[0].tail),
                status_awake: addr_of!(shared.statuses[0].awake) as *mut u32,
                expected_tail: 0,
                alive: true,
            },
            DekkerSlot {
                ring_tail: addr_of!(shared.rings[1].tail),
                status_awake: addr_of!(shared.statuses[1].awake) as *mut u32,
                expected_tail: 0,
                alive: true,
            },
        ];
        unsafe { dekker_mark_awake(&init_slots) };
        shared.ready.wait();

        loop {
            let slots = [
                DekkerSlot {
                    ring_tail: addr_of!(shared.rings[0].tail),
                    status_awake: addr_of!(shared.statuses[0].awake) as *mut u32,
                    expected_tail: heads[0],
                    alive: true,
                },
                DekkerSlot {
                    ring_tail: addr_of!(shared.rings[1].tail),
                    status_awake: addr_of!(shared.statuses[1].awake) as *mut u32,
                    expected_tail: heads[1],
                    alive: true,
                },
            ];
            unsafe { dekker_mark_awake(&slots) };

            let mut progressed = false;
            for ctx in 0..2 {
                let tail = unsafe { load_tail(slots[ctx].ring_tail) };
                if tail != heads[ctx] {
                    heads[ctx] = tail;
                    progressed = true;
                }
            }
            if heads[0] == TOTAL_PER_CTX && heads[1] == TOTAL_PER_CTX {
                break;
            }
            if progressed {
                continue;
            }

            let sleep_slots = [
                DekkerSlot { expected_tail: heads[0], ..slots[0] },
                DekkerSlot { expected_tail: heads[1], ..slots[1] },
            ];
            if unsafe { dekker_prepare_sleep(&sleep_slots) } == SleepDecision::HasWork {
                continue;
            }
            let mut guard = shared.kick_lock.lock().unwrap();
            while !*guard {
                guard = shared.kick_cv.wait(guard).unwrap();
            }
            *guard = false;
        }

        let kicks = producer.join().unwrap();
        let total_submits = u64::from(TOTAL_PER_CTX) * 2;
        assert_eq!(heads, [TOTAL_PER_CTX, TOTAL_PER_CTX]);
        assert!(
            kicks < total_submits,
            "expected 0-Kick coalescing while consumer was awake (kicks={kicks}, submits={total_submits})"
        );
    }
}
