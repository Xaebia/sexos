//! Host model for the declared-wait ledger around Notification's single timed waiter.
//! The kernel primitive deliberately has no wait-graph link; this model names the
//! producer/consumer edges a future registration API must validate before arming.
#[path = "../crates/sex-kernel-rules/src/ipc_v2"]
mod ipc_v2 {
    pub type TaskId = u64;
    pub mod notification;
}
use ipc_v2::notification::*;

/// `waiter -> source` edges. A producer may itself wait; a cycle is rejected before
/// the second edge is published. A deadline is not an acyclic trick: it bounds the
/// stall, but the model still reports the edge as timed_out.
#[derive(Default)]
struct WaitLedger { edges: Vec<(u64, u64)> }
impl WaitLedger {
    fn reaches(&self, from: u64, to: u64) -> bool {
        let mut todo = vec![from];
        while let Some(t) = todo.pop() {
            if t == to { return true; }
            for &(w, s) in &self.edges { if w == t { todo.push(s); } }
        }
        false
    }
    fn add(&mut self, waiter: u64, source: u64) -> Result<(), &'static str> {
        if self.reaches(source, waiter) { Err("wait-cycle") } else { self.edges.push((waiter, source)); Ok(()) }
    }
    fn resolve(&mut self, waiter: u64) -> Option<u64> {
        let i = self.edges.iter().position(|&(w, _)| w == waiter)?;
        Some(self.edges.remove(i).1)
    }
}

#[test]
fn cycle_is_rejected_before_the_second_edge_is_published() {
    let mut g = WaitLedger::default();
    assert_eq!(g.add(1, 2), Ok(()));
    assert_eq!(g.add(2, 1), Err("wait-cycle"));
    assert_eq!(g.edges, vec![(1, 2)]);
}

#[test]
fn a_deadline_ends_a_declared_wait_and_missing_wake_is_explicit() {
    let n = Notification::new();
    let mut g = WaitLedger::default();
    g.add(1, 2).unwrap();
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.take_expired(100), Some(1));
    assert_eq!(g.resolve(1), Some(2));
    assert_eq!(n.signal(0b1), SignalOutcome::Pending, "a timeout is not a wake from source 2");
    assert_eq!(n.waiter(), None);
    assert_eq!(n.armed_deadline(), 0);
}

#[test]
fn a_source_signal_claims_the_waiter_and_resolves_the_edge_once() {
    let n = Notification::new();
    let mut g = WaitLedger::default();
    g.add(1, 2).unwrap();
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.signal(1 << 5), SignalOutcome::Wake(1));
    assert_eq!(g.resolve(1), Some(2));
    assert_eq!(g.resolve(1), None);
    assert_eq!(n.armed_deadline(), 0);
    assert_eq!(n.take_expired(101), None);
    assert_eq!(n.wait(1), WaitOutcome::Ready(1 << 5));
}

#[test]
fn cancellation_breaks_the_edge_and_a_stale_signal_does_not_wake_it() {
    let n = Notification::new();
    let mut g = WaitLedger::default();
    g.add(1, 2).unwrap();
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert!(n.cancel_wait(1));
    assert_eq!(g.resolve(1), Some(2));
    assert_eq!(n.armed_deadline(), 0);
    assert_eq!(n.signal(0b1), SignalOutcome::Pending);
    assert_eq!(n.waiter(), None);
}

#[test]
fn a_timeout_bounds_but_does_not_hide_a_cycle() {
    let n = Notification::new();
    let mut g = WaitLedger::default();
    g.add(1, 2).unwrap();
    g.add(2, 1).unwrap_err();
    // The model has only the legitimate edge; the second cannot be registered.
    assert_eq!(n.wait_until(1, 100), DeadlineWaitOutcome::Parked);
    assert_eq!(n.take_expired(100), Some(1));
    assert_eq!(g.edges.len(), 1);
}
