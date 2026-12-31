// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unit tests for the adaptive GSP-RM reply wait and stall-diagnosis state machine.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use sex_gpu_nv::gsp_poll::{
    check_submit, elapsed_ns, wait_for_reply, GspPollPolicy, PollAction, PollEnv, PollError,
    PolicyError, QueueSnapshot, StallDiagnosis, TransportHealth, CONTENDED_SPIN_NS,
    DEFAULT_TIMEOUT_NS, SLEEP_STEP_US, UNCONTENDED_SPIN_NS,
};

struct FakeEnv {
    now_ns: Rc<Cell<u64>>,
    spin_tick_ns: u64,
    spins: u64,
    sleeps: Vec<u32>,
    health: Rc<Cell<TransportHealth>>,
    health_schedule: Vec<(u64, TransportHealth)>,
    backward_once: Option<(u64, u64)>,
}

impl FakeEnv {
    fn new(start_ns: u64, spin_tick_ns: u64) -> Self {
        Self {
            now_ns: Rc::new(Cell::new(start_ns)),
            spin_tick_ns,
            spins: 0,
            sleeps: Vec::new(),
            health: Rc::new(Cell::new(TransportHealth::Healthy)),
            health_schedule: Vec::new(),
            backward_once: None,
        }
    }

    fn clock(&self) -> Rc<Cell<u64>> {
        Rc::clone(&self.now_ns)
    }

    fn health_handle(&self) -> Rc<Cell<TransportHealth>> {
        Rc::clone(&self.health)
    }

    fn apply_schedule(&mut self) {
        let now = self.now_ns.get();
        for (at, h) in &self.health_schedule {
            if now >= *at {
                self.health.set(*h);
            }
        }
    }
}

impl PollEnv for FakeEnv {
    fn now_ns(&mut self) -> u64 {
        let now = self.now_ns.get();
        if let Some((trigger, back_to)) = self.backward_once {
            if now >= trigger {
                self.backward_once = None;
                self.now_ns.set(back_to);
                return back_to;
            }
        }
        now
    }

    fn sleep_us(&mut self, us: u32) {
        self.sleeps.push(us);
        let next = self.now_ns.get().saturating_add(us as u64 * 1_000);
        self.now_ns.set(next);
        self.apply_schedule();
    }

    fn health(&mut self) -> TransportHealth {
        self.apply_schedule();
        self.health.get()
    }

    fn spin_hint(&mut self) {
        self.spins += 1;
        let next = self.now_ns.get().saturating_add(self.spin_tick_ns);
        self.now_ns.set(next);
    }
}

const EMPTY_Q: QueueSnapshot = QueueSnapshot::new(0, 0, 0, 0, 63);
const STALLED_Q: QueueSnapshot = QueueSnapshot::new(2, 5, 1, 1, 63);

#[test]
fn default_policy_matches_sd202_constants() {
    assert_eq!(UNCONTENDED_SPIN_NS, 1_000_000);
    assert_eq!(CONTENDED_SPIN_NS, 50_000);
    assert_eq!(SLEEP_STEP_US, 20);
    assert_eq!(DEFAULT_TIMEOUT_NS, 10_000_000_000);

    const POLICY: GspPollPolicy = match GspPollPolicy::with_timeout_ns(5_000_000) {
        Ok(p) => p,
        Err(_) => panic!("valid"),
    };
    const T: u64 = POLICY.timeout_ns();
    const U: u64 = POLICY.uncontended_spin_ns();
    const C: u64 = POLICY.contended_spin_ns();
    const S: u32 = POLICY.sleep_step_us();
    assert_eq!((T, U, C, S), (5_000_000, 1_000_000, 50_000, 20));

    let d = GspPollPolicy::default();
    assert_eq!(d.timeout_ns(), DEFAULT_TIMEOUT_NS);
    assert_eq!(d.uncontended_spin_ns(), UNCONTENDED_SPIN_NS);
    assert_eq!(d.contended_spin_ns(), CONTENDED_SPIN_NS);
    assert_eq!(d.sleep_step_us(), SLEEP_STEP_US);
}

#[test]
fn policy_new_rejects_zero_timeout() {
    assert_eq!(
        GspPollPolicy::new(0, UNCONTENDED_SPIN_NS, CONTENDED_SPIN_NS, SLEEP_STEP_US),
        Err(PolicyError::ZeroTimeout)
    );
    assert_eq!(GspPollPolicy::with_timeout_ns(0), Err(PolicyError::ZeroTimeout));
}

#[test]
fn policy_new_rejects_contended_exceeding_uncontended() {
    assert_eq!(
        GspPollPolicy::new(1_000_000, 50_000, 50_001, 20),
        Err(PolicyError::ContendedExceedsUncontended)
    );
}

#[test]
fn policy_new_rejects_zero_sleep_step() {
    assert_eq!(
        GspPollPolicy::new(1_000_000, 50_000, 10_000, 0),
        Err(PolicyError::ZeroSleepStep)
    );
}

#[test]
fn policy_new_accepts_zero_spin_and_equal_ceilings() {
    let no_spin = GspPollPolicy::new(1, 0, 0, 1).unwrap();
    assert_eq!(no_spin.spin_limit_ns(false), 0);
    assert_eq!(no_spin.spin_limit_ns(true), 0);

    let equal = GspPollPolicy::new(100_000, 50_000, 50_000, 20).unwrap();
    assert_eq!(equal.spin_limit_ns(false), 50_000);
    assert_eq!(equal.spin_limit_ns(true), 50_000);
}

#[test]
fn uncontended_spins_until_1ms_then_sleeps_20us() {
    let p = GspPollPolicy::with_timeout_ns(2_000_000).unwrap();
    assert_eq!(p.decide(TransportHealth::Healthy, 0, false, EMPTY_Q), PollAction::Spin);
    assert_eq!(p.decide(TransportHealth::Healthy, 999_999, false, EMPTY_Q), PollAction::Spin);
    assert_eq!(
        p.decide(TransportHealth::Healthy, 1_000_000, false, EMPTY_Q),
        PollAction::SleepUs(20)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, 1_993_000, false, EMPTY_Q),
        PollAction::SleepUs(7)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, 2_000_000, false, STALLED_Q),
        PollAction::Timeout(StallDiagnosis::GspNotConsuming)
    );
}

#[test]
fn contended_spins_until_50us_then_sleeps_20us() {
    let p = GspPollPolicy::with_timeout_ns(200_000).unwrap();
    assert_eq!(p.decide(TransportHealth::Healthy, 0, true, EMPTY_Q), PollAction::Spin);
    assert_eq!(p.decide(TransportHealth::Healthy, 49_999, true, EMPTY_Q), PollAction::Spin);
    assert_eq!(
        p.decide(TransportHealth::Healthy, 50_000, true, EMPTY_Q),
        PollAction::SleepUs(20)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, 199_999, true, EMPTY_Q),
        PollAction::SleepUs(1)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, 200_000, true, EMPTY_Q),
        PollAction::Timeout(StallDiagnosis::NoReplyYet)
    );
}

#[test]
fn sleep_step_capped_by_remaining_deadline_with_div_ceil() {
    let p = GspPollPolicy::new(100_000, 0, 0, 20).unwrap();
    let cases = [
        (75_000, PollAction::SleepUs(20)),
        (80_000, PollAction::SleepUs(20)),
        (80_999, PollAction::SleepUs(20)),
        (81_000, PollAction::SleepUs(19)),
        (98_999, PollAction::SleepUs(2)),
        (99_000, PollAction::SleepUs(1)),
        (99_001, PollAction::SleepUs(1)),
        (99_999, PollAction::SleepUs(1)),
        (100_000, PollAction::Timeout(StallDiagnosis::NoReplyYet)),
    ];
    for (elapsed, expected) in cases {
        assert_eq!(
            p.decide(TransportHealth::Healthy, elapsed, false, EMPTY_Q),
            expected,
            "elapsed={elapsed}"
        );
    }
}

#[test]
fn check_submit_refuses_unhealthy_transports_immediately() {
    assert!(TransportHealth::Healthy.can_submit());
    assert!(!TransportHealth::GspFatal.can_submit());
    assert!(!TransportHealth::GpuGone.can_submit());

    assert_eq!(check_submit(TransportHealth::Healthy), Ok(()));
    assert_eq!(check_submit(TransportHealth::GspFatal), Err(PollError::GspFatal));
    assert_eq!(check_submit(TransportHealth::GpuGone), Err(PollError::GpuGone));
}

#[test]
fn gpu_gone_decide_fails_immediately_without_sleeping() {
    let p = GspPollPolicy::default();
    let reply_ready = QueueSnapshot::new(0, 0, 1, 2, 63);
    assert_eq!(p.decide(TransportHealth::GpuGone, 0, false, reply_ready), PollAction::FailGone);
    assert_eq!(
        p.decide(TransportHealth::GpuGone, DEFAULT_TIMEOUT_NS, true, EMPTY_Q),
        PollAction::FailGone
    );
}

#[test]
fn gsp_fatal_bounded_drain_rounds_remaining_us_up_and_stops_at_deadline() {
    let p = GspPollPolicy::with_timeout_ns(50_000).unwrap();
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 0, false, EMPTY_Q),
        PollAction::DrainFatal { remaining_us: 50 }
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 48_999, false, EMPTY_Q),
        PollAction::DrainFatal { remaining_us: 2 }
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 49_000, false, EMPTY_Q),
        PollAction::DrainFatal { remaining_us: 1 }
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 49_999, false, EMPTY_Q),
        PollAction::DrainFatal { remaining_us: 1 }
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 50_000, false, EMPTY_Q),
        PollAction::FailFatal
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 99_999, true, EMPTY_Q),
        PollAction::FailFatal
    );
}

#[test]
fn elapsed_ns_handles_backward_clock_and_u64_max_saturation() {
    assert_eq!(elapsed_ns(5_000, 4_999), 0);
    assert_eq!(elapsed_ns(u64::MAX, 0), 0);
    assert_eq!(elapsed_ns(1_000, 1_000), 0);
    assert_eq!(elapsed_ns(1_000, 2_500), 1_500);
    assert_eq!(elapsed_ns(0, u64::MAX), u64::MAX);
}

#[test]
fn decide_with_u64_max_timeout_and_elapsed_never_overflows() {
    let p = GspPollPolicy::with_timeout_ns(u64::MAX).unwrap();
    assert_eq!(p.decide(TransportHealth::Healthy, 0, false, EMPTY_Q), PollAction::Spin);
    assert_eq!(
        p.decide(TransportHealth::Healthy, 1_000_000, false, EMPTY_Q),
        PollAction::SleepUs(20)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, u64::MAX - 1, false, EMPTY_Q),
        PollAction::SleepUs(1)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, u64::MAX - 1_000, false, EMPTY_Q),
        PollAction::SleepUs(1)
    );
    assert_eq!(
        p.decide(TransportHealth::Healthy, u64::MAX, false, EMPTY_Q),
        PollAction::Timeout(StallDiagnosis::NoReplyYet)
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, 0, false, EMPTY_Q),
        PollAction::DrainFatal {
            remaining_us: u64::MAX.div_ceil(1_000)
        }
    );
    assert_eq!(
        p.decide(TransportHealth::GspFatal, u64::MAX, false, EMPTY_Q),
        PollAction::FailFatal
    );
}

#[test]
fn stall_diagnosis_all_five_variants() {
    assert_eq!(QueueSnapshot::new(4, 4, 2, 2, 63).diagnose(), StallDiagnosis::NoReplyYet);
    assert_eq!(QueueSnapshot::new(4, 5, 2, 2, 63).diagnose(), StallDiagnosis::GspNotConsuming);
    assert_eq!(QueueSnapshot::new(4, 4, 2, 3, 63).diagnose(), StallDiagnosis::ReplyPending);
    assert_eq!(QueueSnapshot::new(4, 5, 2, 3, 63).diagnose(), StallDiagnosis::BothStalled);
    assert_eq!(QueueSnapshot::new(0, 0, 0, 0, 0).diagnose(), StallDiagnosis::CorruptIndices);
}

#[test]
fn stall_diagnosis_wraparound_and_large_entries_no_overflow() {
    let q_cmd = QueueSnapshot::new(62, 1, 10, 10, 63);
    assert_eq!(q_cmd.cmdq_pending(), Some(2));
    assert_eq!(q_cmd.msgq_pending(), Some(0));
    assert_eq!(q_cmd.diagnose(), StallDiagnosis::GspNotConsuming);

    let q_msg = QueueSnapshot::new(10, 10, 61, 2, 63);
    assert_eq!(q_msg.cmdq_pending(), Some(0));
    assert_eq!(q_msg.msgq_pending(), Some(4));
    assert_eq!(q_msg.diagnose(), StallDiagnosis::ReplyPending);

    let q_both = QueueSnapshot::new(62, 0, 62, 0, 63);
    assert_eq!(q_both.cmdq_pending(), Some(1));
    assert_eq!(q_both.msgq_pending(), Some(1));
    assert_eq!(q_both.diagnose(), StallDiagnosis::BothStalled);

    let q_huge = QueueSnapshot::new(u32::MAX - 2, 1, 5, 5, u32::MAX);
    assert_eq!(q_huge.cmdq_pending(), Some(3));
    assert_eq!(q_huge.msgq_pending(), Some(0));
    assert_eq!(q_huge.diagnose(), StallDiagnosis::GspNotConsuming);
}

#[test]
fn stall_diagnosis_rejects_zero_entries_and_every_oob_pointer() {
    let bad = [
        QueueSnapshot::new(0, 0, 0, 0, 0),
        QueueSnapshot::new(63, 0, 0, 0, 63),
        QueueSnapshot::new(0, 63, 0, 0, 63),
        QueueSnapshot::new(0, 0, 63, 0, 63),
        QueueSnapshot::new(0, 0, 0, 63, 63),
        QueueSnapshot::new(u32::MAX, 0, 0, 0, 63),
        QueueSnapshot::new(0, u32::MAX, 0, 0, 63),
        QueueSnapshot::new(0, 0, u32::MAX, 0, 63),
        QueueSnapshot::new(0, 0, 0, u32::MAX, 63),
    ];
    for q in bad {
        assert!(!q.is_valid());
        assert_eq!(q.cmdq_pending(), None);
        assert_eq!(q.msgq_pending(), None);
        assert_eq!(q.diagnose(), StallDiagnosis::CorruptIndices);
    }
}

#[test]
fn wait_for_reply_uncontended_spins_then_sleeps_then_returns_reply() {
    let policy = GspPollPolicy::with_timeout_ns(2_000_000).unwrap();
    let mut env = FakeEnv::new(100, 100_000);
    let clock = env.clock();
    let reply_at = 100 + 1_040_000;
    let res = wait_for_reply(
        policy,
        false,
        &mut env,
        || (clock.get() >= reply_at).then_some(42u32),
        || EMPTY_Q,
    );
    assert_eq!(res, Ok(42));
    assert_eq!(env.spins, 10);
    assert_eq!(env.sleeps, vec![20, 20]);
}

#[test]
fn wait_for_reply_contended_switches_to_sleep_at_50us() {
    let policy = GspPollPolicy::with_timeout_ns(500_000).unwrap();
    let mut env = FakeEnv::new(0, 10_000);
    let clock = env.clock();
    let res = wait_for_reply(
        policy,
        true,
        &mut env,
        || (clock.get() >= 90_000).then_some(7u32),
        || EMPTY_Q,
    );
    assert_eq!(res, Ok(7));
    assert_eq!(env.spins, 5);
    assert_eq!(env.sleeps, vec![20, 20]);
}

#[test]
fn wait_for_reply_gpu_gone_drains_existing_queue_without_sleeping() {
    let policy = GspPollPolicy::default();

    // Case 1: non-matching event followed by matching reply in the existing queue.
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GpuGone);
    let msgq_r = Rc::new(Cell::new(0u32));
    let msgq_r_snap = Rc::clone(&msgq_r);
    let res = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            if msgq_r.get() == 0 {
                // Consume unrelated event.
                msgq_r.set(1);
                None
            } else {
                // Drain target reply.
                msgq_r.set(2);
                Some(99u32)
            }
        },
        || QueueSnapshot::new(0, 0, msgq_r_snap.get(), 2, 63),
    );
    assert_eq!(res, Ok(99));
    assert!(env.sleeps.is_empty());
    assert_eq!(env.spins, 0);

    // Case 2: empty queue fails immediately without sleeping or spinning.
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GpuGone);
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || None,
        || EMPTY_Q,
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert!(env.sleeps.is_empty());
    assert_eq!(env.spins, 0);
}

#[test]
fn wait_for_reply_gsp_fatal_drains_until_deadline_never_reads_past() {
    let policy = GspPollPolicy::with_timeout_ns(45_000).unwrap();

    // Case 1: reply arrives before deadline.
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GspFatal);
    let clock = env.clock();
    let res = wait_for_reply(
        policy,
        false,
        &mut env,
        || (clock.get() >= 20_000).then_some(55u32),
        || EMPTY_Q,
    );
    assert_eq!(res, Ok(55));
    assert_eq!(env.sleeps, vec![20]);

    // Case 2: no reply arrives; stops at deadline and never calls try_recv past deadline.
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GspFatal);
    let clock = env.clock();
    let read_times = Rc::new(RefCell::new(Vec::new()));
    let read_times_cb = Rc::clone(&read_times);
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            read_times_cb.borrow_mut().push(clock.get());
            None
        },
        || EMPTY_Q,
    );
    assert_eq!(res, Err(PollError::GspFatal));
    assert_eq!(env.sleeps, vec![20, 20, 5]);
    let times = read_times.borrow();
    assert!(times.iter().all(|&t| t < 45_000), "read past deadline: {times:?}");
}

#[test]
fn wait_for_reply_timeout_reports_exact_stall_diagnosis() {
    let policy = GspPollPolicy::new(70_000, 20_000, 10_000, 20).unwrap();
    let mut env = FakeEnv::new(1_000, 10_000);
    let mut reads = 0u32;
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            reads += 1;
            None
        },
        || STALLED_Q,
    );
    assert_eq!(res, Err(PollError::Timeout(StallDiagnosis::GspNotConsuming)));
    assert_eq!(env.spins, 2);
    assert_eq!(env.sleeps, vec![20, 20, 10]);
    assert_eq!(reads, 5);
}

#[test]
fn wait_for_reply_handles_mid_wait_health_transition() {
    // Transition Healthy -> GspFatal mid-wait: finishes drain up to deadline.
    let policy = GspPollPolicy::new(60_000, 0, 0, 20).unwrap();
    let mut env = FakeEnv::new(0, 10_000);
    env.health_schedule.push((20_000, TransportHealth::GspFatal));
    let res: Result<u32, PollError> = wait_for_reply(policy, false, &mut env, || None, || EMPTY_Q);
    assert_eq!(res, Err(PollError::GspFatal));
    assert_eq!(env.sleeps, vec![20, 20, 20]);

    // Transition Healthy -> GpuGone mid-wait: stops immediately without extra sleeps.
    let mut env = FakeEnv::new(0, 10_000);
    env.health_schedule.push((20_000, TransportHealth::GpuGone));
    let res: Result<u32, PollError> = wait_for_reply(policy, false, &mut env, || None, || EMPTY_Q);
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(env.sleeps, vec![20]);
}

#[test]
fn wait_for_reply_handles_backward_clock_tick_safely() {
    let policy = GspPollPolicy::new(50_000, 0, 0, 20).unwrap();
    let mut env = FakeEnv::new(100_000, 0);
    let clock = env.clock();
    // Simulate a persistent backward jump when clock first hits 120_000.
    // Clock moves back to 50_000 and advances forward from there.
    env.backward_once = Some((120_000, 50_000));
    let res = wait_for_reply(
        policy,
        false,
        &mut env,
        || (clock.get() >= 110_000).then_some(123u32),
        || EMPTY_Q,
    );
    assert_eq!(res, Ok(123));
    assert_eq!(env.sleeps, vec![20, 20, 20, 20]);
    assert_eq!(clock.get(), 110_000);
}

#[test]
fn wait_for_reply_mid_recv_transition_to_gpu_gone_in_spin_window() {
    let policy = GspPollPolicy::with_timeout_ns(2_000_000).unwrap();
    let mut env = FakeEnv::new(0, 10_000);
    let health = env.health_handle();
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            health.set(TransportHealth::GpuGone);
            None
        },
        || EMPTY_Q,
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(env.spins, 0);
    assert!(env.sleeps.is_empty());
}

#[test]
fn wait_for_reply_mid_recv_transition_to_gpu_gone_at_timeout() {
    let policy = GspPollPolicy::with_timeout_ns(50_000).unwrap();
    let mut env = FakeEnv::new(0, 10_000);
    let clock = env.clock();
    let health = env.health_handle();
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            clock.set(60_000);
            health.set(TransportHealth::GpuGone);
            None
        },
        || STALLED_Q,
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(env.spins, 0);
    assert!(env.sleeps.is_empty());
}

#[test]
fn wait_for_reply_mid_recv_transition_to_gsp_fatal_in_spin_window() {
    // Uncontended spin ceiling is 1 ms, timeout is 45 µs:
    // flipping to GspFatal inside try_recv() must switch straight to DrainFatal sleep (no spin).
    let policy = GspPollPolicy::with_timeout_ns(45_000).unwrap();
    let mut env = FakeEnv::new(0, 1_000);
    let health = env.health_handle();
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            health.set(TransportHealth::GspFatal);
            None
        },
        || EMPTY_Q,
    );
    assert_eq!(res, Err(PollError::GspFatal));
    assert_eq!(env.spins, 0);
    assert_eq!(env.sleeps, vec![20, 20, 5]);
}

#[test]
fn wait_for_reply_gpu_gone_bounded_when_msgq_r_wraps_continuously() {
    let policy = GspPollPolicy::default();
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GpuGone);
    let msgq_r = Rc::new(Cell::new(0u32));
    let msgq_r_snap = Rc::clone(&msgq_r);
    let drains = Cell::new(0u32);
    let entries = 4u32;
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            drains.set(drains.get() + 1);
            // Advance msgq_r to meet msgq_w (queue becomes empty after 1 drain).
            msgq_r.set((msgq_r.get() + 1) % entries);
            None
        },
        || QueueSnapshot::new(0, 0, msgq_r_snap.get(), 1, entries),
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(drains.get(), 1);
    assert!(env.sleeps.is_empty());
    assert_eq!(env.spins, 0);

    // Even when msgq_w stays unequal to msgq_r on every wrap, drain stops at `entries`.
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GpuGone);
    let msgq_r = Rc::new(Cell::new(0u32));
    let msgq_r_snap = Rc::clone(&msgq_r);
    let drains = Cell::new(0u32);
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            drains.set(drains.get() + 1);
            msgq_r.set((msgq_r.get() + 1) % entries);
            None
        },
        || {
            let r = msgq_r_snap.get();
            QueueSnapshot::new(0, 0, r, (r + 1) % entries, entries)
        },
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(drains.get(), entries);
    assert!(env.sleeps.is_empty());
    assert_eq!(env.spins, 0);
}

#[test]
fn wait_for_reply_gpu_gone_stops_on_corrupt_snapshot_after_unrelated_event() {
    let policy = GspPollPolicy::default();
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GpuGone);
    let corrupt = Cell::new(false);
    let drains = Cell::new(0u32);
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            drains.set(drains.get() + 1);
            corrupt.set(true);
            None
        },
        || {
            if corrupt.get() {
                QueueSnapshot::new(0, 0, 0, 0, 0)
            } else {
                QueueSnapshot::new(0, 0, 0, 3, 63)
            }
        },
    );
    assert_eq!(res, Err(PollError::GpuGone));
    assert_eq!(drains.get(), 1);
    assert!(env.sleeps.is_empty());
    assert_eq!(env.spins, 0);
}

#[test]
fn wait_for_reply_gsp_fatal_fractional_us_deadline_rounds_up() {
    let policy = GspPollPolicy::with_timeout_ns(45_500).unwrap();
    let mut env = FakeEnv::new(0, 10_000);
    env.health.set(TransportHealth::GspFatal);
    let clock = env.clock();
    let read_times = Rc::new(RefCell::new(Vec::new()));
    let read_times_cb = Rc::clone(&read_times);
    let res: Result<u32, PollError> = wait_for_reply(
        policy,
        false,
        &mut env,
        || {
            read_times_cb.borrow_mut().push(clock.get());
            None
        },
        || EMPTY_Q,
    );
    assert_eq!(res, Err(PollError::GspFatal));
    // Remaining at 40_000 ns is 5_500 ns -> div_ceil(1000) == 6 us.
    assert_eq!(env.sleeps, vec![20, 20, 6]);
    let times = read_times.borrow();
    assert!(times.iter().all(|&t| t < 45_500), "read past deadline: {times:?}");
}
