//! Pair affinity (kernel pass 2, K3c): a program that keeps calling one partner on
//! another core moves to that core, so each round trip is a same-core handoff and
//! not two cross-core interrupts.
//!
//! Every answer to a call (`ipc::reply`, IPC v2 replies) is noted here
//! for the task it wakes, with the core the answer came from. After
//! `MOVE_STREAK` answers in a row from one other core the task's home becomes that
//! core; it takes effect at the task's next admission (`Scheduler::admit` reads the
//! home each time). A task that talks to partners on two cores never builds a
//! streak, so it stays where it is.
//!
//! Only programs and apps move, only between the cores programs use (2 and up), never
//! a row that shares its key (those stay on one core), never records or services, and
//! only off a core busier than the average program core onto a less busy one. A
//! program's start-up chatter with Files, on quiet cores, moves nothing.
use core::sync::atomic::Ordering;
use super::{sched_policy, Task, SCHEDULERS};

/// Answers in a row from one other core before a task moves there.
pub const MOVE_STREAK: u32 = sched_policy::PAIR_MOVE_STREAK;
const LOGGED_MOVES: u64 = 32;

/// Per domain: the core its last answer came from (high byte, +1; 0 = none) and how
/// many answers in a row came from it (low 24 bits).
static AFFINITY: sched_policy::PairAffinityTracker<{ crate::ipc::MAX_DOMAINS }> =
    sched_policy::PairAffinityTracker::new();

fn home_of(task: &Task) -> u32 {
    sched_policy::resolve_home_core(task.home.load(Ordering::Acquire), crate::smp::home_core(task.context.pd_id))
}

/// Whether domain `pd` may run on program core `core`.
pub fn movable(pd: u64, core: u32) -> bool {
    // Apps and program rows only: services keep the cores they were proven on.
    sched_policy::PairAffinityTracker::<1>::is_program_core(core, crate::smp::program_cores())
        && !crate::program_records::is_record(pd)
        && sex_pdx::app_catalog::app_of(pd as u32).is_some()
        && !crate::program_tenancy::shared(pd as u32)
}

/// Next streak word after an answer from `core` (`MOVE_STREAK` reached: due).
pub fn advance(word: u32, core: u32) -> (u32, bool) {
    sched_policy::PairAffinityTracker::<1>::advance(word, core)
}

/// `task` is woken by an answer from the task running on this core.
pub fn note_answer(task: *mut Task) {
    if task.is_null() { return; }
    let task = unsafe { &*task };
    let pd = task.context.pd_id;
    let here = crate::core_local::CoreLocal::get().core_id;
    let home = home_of(task);
    let spare = crate::smp::program_cores();
    if let Some(n) = AFFINITY.record_answer(
        pd as usize,
        home,
        here,
        || movable(pd, here),
        || sched_policy::PairAffinityTracker::<1>::is_crowded(home, here, spare, |c| SCHEDULERS[c as usize].load()),
    ) {
        task.home.store(here, Ordering::Release);
        if n <= LOGGED_MOVES { crate::serial_println!("[sched.pair.move] pd={} from={} to={} moves={}", pd, home, here, n); }
    }
}

/// Wakes `task` with an answer to its call: its home core runs it next, this core or
/// another (the handoff slot, with a preempt), and the answer counts toward a move.
pub fn wake_answer(task: *mut Task) {
    note_answer(task);
    let sched = &SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize];
    sched.arm_handoff(true);
    super::unpark_thread(task);
    sched.arm_handoff(false);
}
