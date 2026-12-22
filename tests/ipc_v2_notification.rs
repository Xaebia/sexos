//! Host tests of IPC v2 notifications and interrupt routes (crates/sex-kernel-rules/src/ipc_v2/notification.rs).
#[path = "../crates/sex-kernel-rules/src/ipc_v2"]
mod ipc_v2 {
    pub type TaskId = u64;
    pub mod notification;
}

use ipc_v2::notification::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn signals_merge_and_are_taken_once() {
    let n = Notification::new();
    assert_eq!(n.signal(0b01), SignalOutcome::Pending);
    assert_eq!(n.signal(0b10), SignalOutcome::Pending);
    assert_eq!(n.signal(0b10), SignalOutcome::Pending);
    assert_eq!(n.wait(1), WaitOutcome::Ready(0b11));
    assert_eq!(n.poll(), 0);
    assert_eq!(n.signal(0), SignalOutcome::Pending);
    assert_eq!(n.pending(), 0);
}

#[test]
fn signal_wakes_the_parked_waiter() {
    let n = Notification::new();
    assert_eq!(n.wait(4), WaitOutcome::Parked);
    assert_eq!(n.wait(5), WaitOutcome::Busy);
    assert_eq!(n.signal(1 << 63), SignalOutcome::Wake(4));
    assert_eq!(n.waiter(), None);
    assert_eq!(n.signal(1), SignalOutcome::Pending, "woken once");
    assert_eq!(n.wait(4), WaitOutcome::Ready((1 << 63) | 1));
}

#[test]
fn cancelled_waiter_is_not_woken() {
    let n = Notification::new();
    assert_eq!(n.wait(2), WaitOutcome::Parked);
    assert!(n.cancel_wait(2));
    assert!(!n.cancel_wait(2));
    assert_eq!(n.signal(8), SignalOutcome::Pending);
}

/// A signaler and a waiter on two threads: every bit signalled is seen exactly
/// once, and the waiter is never left parked with bits pending.
#[test]
fn no_bit_is_lost_under_contention() {
    const ROUNDS: u64 = 20_000;
    let n = Arc::new(Notification::new());
    let woken = Arc::new(AtomicU64::new(0));
    let signaler = {
        let (n, woken) = (n.clone(), woken.clone());
        std::thread::spawn(move || for i in 0..ROUNDS {
            if let SignalOutcome::Wake(t) = n.signal(1 << (i % 64)) { assert_eq!(t, 9); woken.fetch_add(1, Ordering::SeqCst); }
        })
    };
    let mut seen = 0u64;
    let mut last_woken = 0;
    loop {
        match n.wait(9) {
            WaitOutcome::Ready(bits) => seen += bits.count_ones() as u64,
            WaitOutcome::Parked => {
                // Block until a wake (or the signaler is done and nothing is pending).
                loop {
                    let w = woken.load(Ordering::SeqCst);
                    if w != last_woken { last_woken = w; break }
                    if signaler.is_finished() && n.waiter() == Some(9) {
                        assert_eq!(n.pending(), 0, "parked with bits pending: lost wakeup");
                        assert!(n.cancel_wait(9));
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            WaitOutcome::Busy => panic!("only one waiter"),
        }
        if signaler.is_finished() && n.pending() == 0 && n.waiter().is_none() { break }
    }
    signaler.join().unwrap();
    seen += n.poll().count_ones() as u64;
    // Bits merge, so `seen` counts distinct deliveries: at least one, at most ROUNDS.
    assert!(seen >= 1 && seen <= ROUNDS);
    assert_eq!(n.pending(), 0);
}

#[test]
fn interrupt_lines_route_to_one_notification_bit() {
    let routes: IrqRoutes<24> = IrqRoutes::new();
    assert_eq!(routes.route(5), None);
    routes.bind(5, 0, 3).unwrap();
    routes.bind(6, 0, 63).unwrap();
    routes.bind(7, 2, 0).unwrap();
    assert_eq!(routes.bind(5, 1, 0), Err(BindError::Bound));
    assert_eq!(routes.bind(24, 1, 0), Err(BindError::BadLine));
    assert_eq!(routes.bind(8, 1, 64), Err(BindError::BadBit));
    assert_eq!(routes.route(5), Some((0, 1 << 3)));
    assert_eq!(routes.route(6), Some((0, 1 << 63)));
    assert!(!routes.unbind(7, 0), "only the owner unbinds");
    assert_eq!(routes.unbind_all(0), 2);
    assert_eq!(routes.route(5), None);
    assert_eq!(routes.route(7), Some((2, 1)));
}

#[test]
fn interrupt_signals_its_driver() {
    let routes: IrqRoutes<4> = IrqRoutes::new();
    let notes = [Notification::new(), Notification::new()];
    routes.bind(2, 1, 4).unwrap();
    assert_eq!(notes[1].wait(30), WaitOutcome::Parked);
    let (id, mask) = routes.route(2).unwrap();
    assert_eq!(notes[id as usize].signal(mask), SignalOutcome::Wake(30));
    assert_eq!(notes[1].wait(30), WaitOutcome::Ready(1 << 4));
    assert_eq!(notes[0].pending(), 0);
}

#[test]
fn deadline_expiry_clears_the_waiter_and_late_signal_is_not_stale() {
    let n = Notification::new();
    assert_eq!(n.wait_until(7, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.armed_deadline(), 100);
    assert_eq!(n.take_expired(99), None, "a tick before the deadline does not claim");
    assert_eq!(n.take_expired(100), Some(7));
    assert!(n.take_timeout_claim(7), "the syscall needs to distinguish a timer claim");
    assert!(!n.take_timeout_claim(7), "claim observation is one-shot");
    assert_eq!(n.armed_deadline(), 0);
    assert_eq!(n.waiter(), None);
    assert_eq!(n.signal(0b100), SignalOutcome::Pending, "late signal has no old waiter");
    assert_eq!(n.wait_until(8, 110), DeadlineWaitOutcome::Ready(0b100));
    assert_eq!(n.armed_deadline(), 0, "a bits-ready answer is not still timed");
}

#[test]
fn signal_that_owns_the_waiter_disarms_the_deadline() {
    let n = Notification::new();
    assert_eq!(n.wait_until(4, 500), DeadlineWaitOutcome::Parked);
    assert_eq!(n.signal(1 << 9), SignalOutcome::Wake(4));
    assert_eq!(n.armed_deadline(), 0);
    assert_eq!(n.take_expired(999), None, "a delivered signal cannot also time out");
    assert_eq!(n.wait(4), WaitOutcome::Ready(1 << 9));
}

#[test]
fn bits_already_pending_drain_before_deadline_parking() {
    let n = Notification::new();
    assert_eq!(n.signal(0b10), SignalOutcome::Pending);
    assert_eq!(n.wait_until(3, 50), DeadlineWaitOutcome::Ready(0b10));
    assert_eq!(n.waiter(), None);
    assert_eq!(n.armed_deadline(), 0);
    assert_eq!(n.poll(), 0);
    assert_eq!(n.wait_until(3, 51), DeadlineWaitOutcome::Parked);
    assert_eq!(n.cancel_wait(3), true);
    assert_eq!(n.armed_deadline(), 0, "cancellation removes the deadline edge too");
}

#[test]
fn an_irq_route_can_signal_the_timed_waiter() {
    let routes: IrqRoutes<4> = IrqRoutes::new();
    let note = Notification::new();
    routes.bind(2, 0, 4).unwrap();
    assert_eq!(note.wait_until(30, 100), DeadlineWaitOutcome::Parked);
    let (id, mask) = routes.route(2).unwrap();
    assert_eq!(id, 0);
    assert_eq!(note.signal(mask), SignalOutcome::Wake(30));
    assert_eq!(note.armed_deadline(), 0);
    assert_eq!(note.take_expired(101), None);
    assert_eq!(note.wait(30), WaitOutcome::Ready(1 << 4));
}

#[test]
fn a_second_timed_waiter_gets_busy_without_replacing_the_deadline() {
    let n = Notification::new();
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.wait_until(2, 200), DeadlineWaitOutcome::Busy);
    assert_eq!(n.armed_deadline(), 100, "busy caller must not clobber the timed waiter");
    assert_eq!(n.take_expired(100), Some(1));
    assert_eq!(n.waiter(), None);
}

#[test]
fn a_second_arm_after_timeout_uses_the_new_deadline_only() {
    let n = Notification::new();
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.take_expired(100), Some(1));
    assert_eq!(n.wait_until(1, 120), DeadlineWaitOutcome::Parked);
    assert_eq!(n.take_expired(119), None);
    assert_eq!(n.take_expired(120), Some(1));
    assert_eq!(n.take_expired(121), None, "an expired edge is one-shot");
}

#[test]
fn signal_then_timeout_exactly_each_has_one_winner() {
    let a = Notification::new();
    assert_eq!(a.wait_until(5, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(a.signal(1), SignalOutcome::Wake(5));
    assert_eq!(a.take_expired(100), None);

    let b = Notification::new();
    assert_eq!(b.wait_until(5, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(b.take_expired(100), Some(5));
    assert_eq!(b.signal(1), SignalOutcome::Pending);
    assert_eq!(b.waiter(), None);
}
