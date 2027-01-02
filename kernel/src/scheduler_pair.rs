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
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use super::{Task, SCHEDULERS};

/// Answers in a row from one other core before a task moves there.
pub const MOVE_STREAK: u32 = 64;
/// Moves made, and the first few are logged (`[sched.pair.move]`).
pub static MOVES: AtomicU64 = AtomicU64::new(0);
const LOGGED_MOVES: u64 = 32;

/// Per domain: the core its last answer came from (high byte, +1; 0 = none) and how
/// many answers in a row came from it (low 24 bits).
static STREAKS: [AtomicU32; crate::ipc::MAX_DOMAINS] = [const { AtomicU32::new(0) }; crate::ipc::MAX_DOMAINS];

/// Per core: 0 = not looked up, 1 = alone, else 2 + the other thread of its physical core.
static TWINS: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];

/// The core that is the other thread of `core`'s physical core. Asked once per core, when
/// all are online: the APIC ids of two threads differ only below CPUID 0xB's first shift.
pub fn twin(core: u32) -> Option<u32> {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let slot = TWINS.get(core as usize)?;
    if slot.load(Ordering::Relaxed) == 0 {
        let level = __cpuid_count(0xB, 0);
        let shift = if __cpuid(0).eax >= 0xB && level.ebx & 0xFFFF > 1 { level.eax & 31 } else { 0 };
        let physical = |c: u32| crate::smp::local_apic_of(c).map(|id| id >> shift);
        let other = (0..crate::smp::ONLINE.load(Ordering::Acquire)).find(|&c| c != core && shift != 0 && physical(c) == physical(core));
        slot.store(other.map_or(1, |c| c + 2), Ordering::Relaxed);
    }
    slot.load(Ordering::Relaxed).checked_sub(2)
}

fn home_of(task: &Task) -> u32 {
    match task.home.load(Ordering::Acquire) { u32::MAX => crate::smp::home_core(task.context.pd_id), core => core }
}

/// Whether domain `pd` may run on program core `core`.
pub fn movable(pd: u64, core: u32) -> bool {
    let spare = crate::smp::program_cores();
    if spare < 2 || core < 2 || core >= 2 + spare { return false; }
    if crate::program_records::is_record(pd) { return false; }
    // Apps and program rows only: services keep the cores they were proven on.
    if sex_pdx::app_catalog::app_of(pd as u32).is_none() { return false; }
    !crate::program_tenancy::shared(pd as u32)
}

/// Next streak word after an answer from `core` (`MOVE_STREAK` reached: due).
pub fn advance(word: u32, core: u32) -> (u32, bool) {
    let tag = (core + 1) << 24;
    if word & 0xFF00_0000 != tag { return (tag | 1, MOVE_STREAK <= 1); }
    let n = (word & 0x00FF_FFFF) + 1;
    if n >= MOVE_STREAK { (tag, true) } else { (tag | n, false) }
}

/// `home` is busier than the average program core and `to` is less busy than `home`.
fn crowded(home: u32, to: u32) -> bool {
    let spare = crate::smp::program_cores();
    if home < 2 || home >= 2 + spare { return false; }
    let load = |core: u32| SCHEDULERS[core as usize].load();
    let total: usize = (2..2 + spare).map(load).sum();
    let mine = load(home);
    mine * spare as usize > total && load(to) < mine
}

/// Per core: how much oftener a thread woke there beside a running twin than beside an
/// idle one. At `PART_AT` the thread that wakes gets a physical core of its own.
static BESIDE: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
pub const PART_AT: u32 = 32;

/// Next `BESIDE` count after a wake, and whether the thread should part from the twin.
pub fn beside(count: u32, twin_runs: bool) -> (u32, bool) {
    if !twin_runs { return (count.saturating_sub(1), false); }
    if count + 1 >= PART_AT { (0, true) } else { (count + 1, false) }
}

/// A program core whose physical core is idle as a whole, looked for from `from` on.
pub fn whole_idle(from: u32) -> Option<u32> {
    let spare = crate::smp::program_cores().min((SCHEDULERS.len() - 2) as u32);
    (0..spare).map(|i| 2 + (from + i) % spare).find(|&c| {
        let s = &SCHEDULERS[c as usize];
        !s.runs_ready() && !s.twin_runs()
    })
}

/// The home for `task`, which wakes and has `home`. A thread that sleeps and wakes beside a
/// busy twin again and again slows both, and no idle core ever takes it: it never waits.
pub fn home_for_wake(task: &Task, home: u32) -> u32 {
    if home < 2 { return home; }
    let Some(count) = BESIDE.get(home as usize) else { return home };
    let (now, busy, pd) = (count.load(Ordering::Relaxed), SCHEDULERS[home as usize].twin_runs(), task.context.pd_id);
    if (now == 0 && !busy) || !movable(pd, home) { return home; }
    let (next, due) = beside(now, busy);
    count.store(next, Ordering::Relaxed);
    let Some(to) = due.then(|| whole_idle(home - 1)).flatten() else { return home };
    task.home.store(to, Ordering::Release);
    let n = MOVES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= LOGGED_MOVES { crate::serial_println!("[sched.pair.part] pd={} from={} to={} moves={}", pd, home, to, n); }
    to
}

/// `task` is woken by an answer from the task running on this core.
pub fn note_answer(task: *mut Task) {
    if task.is_null() { return; }
    let task = unsafe { &*task };
    let pd = task.context.pd_id;
    let Some(slot) = STREAKS.get(pd as usize) else { return };
    let here = crate::core_local::CoreLocal::get().core_id;
    let home = home_of(task);
    if home == here { slot.store(0, Ordering::Relaxed); return; }
    let (word, due) = advance(slot.load(Ordering::Relaxed), here);
    slot.store(word, Ordering::Relaxed);
    if !due || !movable(pd, here) { return; }
    if !crowded(home, here) { return; }
    task.home.store(here, Ordering::Release);
    let n = MOVES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= LOGGED_MOVES { crate::serial_println!("[sched.pair.move] pd={} from={} to={} moves={}", pd, home, here, n); }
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
