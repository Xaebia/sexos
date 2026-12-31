use crate::capability::ProtectionDomain;
use crate::serial_println;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::{self, AcqRel as AR, Acquire as A, Relaxed as R, Release as L}};

/// The execution state of a vThread (Task).
#[repr(C)]
pub struct TaskContext {
    pub r15: u64, pub r14: u64, pub r13: u64, pub r12: u64,
    pub r11: u64, pub r10: u64, pub r9: u64, pub r8: u64,
    pub rdi: u64, pub rsi: u64, pub rbp: u64, pub rdx: u64,
    pub rcx: u64, pub rbx: u64, pub rax: u64,
    pub dummy_error_code: u64,
    pub pkru: u64,
    pub pd_id: u64,
    pub rip: u64, pub cs: u64, pub rflags: u64, pub rsp: u64, pub ss: u64,
    pub pd_ptr: *const ProtectionDomain,
    pub kstack_top: u64,
    /// The task's thread pointer (FS base), loaded on every switch to it. Programs
    /// set it with `program_threads::TLS`; user code cannot change it otherwise.
    pub fs_base: u64,
    /// The task's gate-area index, loaded into IA32_TSC_AUX while gates are on
    /// (crate::gate). 0 = no area.
    pub gate_aux: u64,
}

const _: () = assert!(core::mem::offset_of!(TaskContext, kstack_top) == 0xC0);
const _: () = assert!(core::mem::offset_of!(TaskContext, fs_base) == 0xC8);
const _: () = assert!(core::mem::offset_of!(TaskContext, gate_aux) == 0xD0);



pub use sex_kernel_rules::task_ownership;
pub use sex_kernel_rules::fault_transaction;
#[path = "task_exit.rs"]
pub mod task_exit;
pub use sex_kernel_rules::self_wait;
pub use sex_kernel_rules::scheduler_deadline as deadline;
#[path = "scheduler_pair.rs"]
pub mod pair;
pub use pair::wake_answer;
// Main-task addresses are registered once by BOOT, never from a syscall.
static SELF_WAIT_TASKS:self_wait::BootInventory<Task,{self_wait::BOOT_MAIN_CAPACITY}>=self_wait::BootInventory::new();
static TIMED_PARKS:AtomicU64=AtomicU64::new(0);
static TIMER_WAKES:AtomicU64=AtomicU64::new(0);
// Per-task sampling: each BOOT task (id < 64) logs its first SELF_WAIT_TASK_FIRST
// parks and expiries, then its powers of two, besides the global samples. A busy
// neighbour can no longer crowd one task's records out of the log.
const SELF_WAIT_TASK_FIRST:u32=32;
static TASK_PARKS:[AtomicU32;64]=[const{AtomicU32::new(0)};64];
static TASK_WAKES:[AtomicU32;64]=[const{AtomicU32::new(0)};64];
fn self_wait_sample(g: u64, per_task: &[AtomicU32; 64], task: u32) -> (bool, u32) {
    let own = per_task.get(task as usize).map_or(0, |s| s.fetch_add(1, R).saturating_add(1));
    (g <= 4 || g.is_power_of_two() || (own != 0 && (own <= SELF_WAIT_TASK_FIRST || own.is_power_of_two())), own)
}
pub use task_exit::{register_paging_exit_watch, validate_dead_target, acknowledge_dead_cleanup, poll_paging_exit_notifications};
use task_ownership::{Admission, ParkResult, TaskOwnership, WakeResult};

/// Phase 1 scheduler ownership decision.
/// NoRunnable explicitly preserves current_task/current_pd; it must not be
/// treated as a switch.
pub enum ScheduleDecision {
    Switch {
        old: *mut TaskContext,
        next: *const TaskContext,
    },
    NoRunnable,
}

pub struct InitArg {
    pub display_lease: crate::capability::DisplayHardwareLease,
}

/// A vThread (Task) in the SASOS model.
pub struct Task {
    pub id: u32,
    pub context: TaskContext,
    pub state: TaskOwnership,
    pub fault: fault_transaction::FaultSlot,
    pub kstack_top: u64,
    pub kstack_bytes: u64,
    pub(crate) ext_init: Option<InitArg>,
    resume_observation_pending: AtomicBool,
    pub(crate) wait_deadline: self_wait::Deadline,
    /// x87/SSE registers while the task is off-core (see crate::fpu). Its own heap
    /// block, so a Task stays small wherever it is built or copied (#427).
    fpu: &'static mut crate::fpu::FpuState,
    /// The core this task runs on, when not its domain's (a program's workers);
    /// u32::MAX means `smp::home_core` of its domain.
    pub home: AtomicU32,
    /// When the task was last made runnable (TSC), for wake-to-run latency.
    woken_at: AtomicU64,
    /// It sleeps in syscall 102/103: its first inbox event goes into its registers
    /// when it next runs (`ipc::recv::deliver`).
    pub(crate) deliver: AtomicBool,
    /// Deadline class (`deadline`): each wake is due within this many microseconds; 0: none.
    pub deadline_us: AtomicU64,
    /// IPC v2 endpoint/notification state (`ipc_v2::syscall`).
    pub(crate) ipc_v2: crate::ipc_v2::syscall::TaskIpc,
}

static FPU_INIT: crate::fpu::FpuState = crate::fpu::FpuState::INIT;
/// A reset save area, copied straight into the heap: never a temporary on the stack.
/// Memory a task keeps for good (its kernel stack, its register area), carved from
/// 2 MiB blocks. A heap allocation with an alignment for each left a hole in the heap's
/// free list every time, and every later allocation walked them all: 858 ms of BOOT for
/// the x17's 4,096 program records (image v532), 264 ms with only the stacks carved (v536).
fn carve(bytes: u64, align: u64) -> u64 {
    static BLOCK: spin::Mutex<(u64, u64)> = spin::Mutex::new((0, 0));
    let mut block = BLOCK.lock();
    let mut base = block.0.next_multiple_of(align);
    if block.1 < base + bytes {
        let size = bytes.max(2 << 20) as usize;
        base = unsafe { alloc::alloc::alloc_zeroed(core::alloc::Layout::from_size_align(size, 4096).expect("KSTACK_LAYOUT")) } as u64;
        assert!(base != 0, "KSTACK_OUT_OF_MEMORY");
        block.1 = base + size as u64;
    }
    block.0 = base + bytes;
    base
}
fn fresh_fpu() -> &'static mut crate::fpu::FpuState {
    let area = carve(core::mem::size_of::<crate::fpu::FpuState>() as u64, 64) as *mut crate::fpu::FpuState;
    unsafe { ptr::copy_nonoverlapping(&FPU_INIT, area, 1); &mut *area }
}
static GUARDED_STACKS: AtomicU32 = AtomicU32::new(0);
fn guarded_kernel_stack(bytes: usize) -> u64 {
    let base = carve(bytes as u64 + 4096, 4096);
    if let Some(leaf) = crate::boot_memory::existing_leaf_address(base) {
        unsafe { ptr::write_volatile(leaf as *mut u64, ptr::read_volatile(leaf as *const u64) & !1); }
        x86_64::instructions::tlb::flush(x86_64::VirtAddr::new(base));
        if GUARDED_STACKS.fetch_add(1, R) == 0 { serial_println!("[kstack.guard] first={:#x} bytes={}", base, bytes); }
    }
    base + 4096 + bytes as u64
}

impl Task {
    pub fn new(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, is_user: bool) -> Self {
        Self::with_kernel_stack(id, entry_point, stack_top, pd, is_user, 65536)
    }

    pub fn with_kernel_stack(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, is_user: bool, kstack_bytes: usize) -> Self {
        let sel = crate::gdt::get_selectors();
        let segs = if is_user { (0x2B, 0x23) } else { (sel.kernel_cs.0 as u64, sel.kernel_ss.0 as u64) };
        Self::on_stack(id, entry_point, stack_top, pd, segs, guarded_kernel_stack(kstack_bytes), kstack_bytes, fresh_fpu())
    }

    /// The one place a task's state is made: a new task, and every new run of a dead one
    /// (`rearm`), which keeps only its kernel stack and FPU block. A field added to `Task`
    /// is therefore reset on a restart without anyone remembering to (K2d).
    fn on_stack(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, (cs, ss): (u64, u64),
                kstack_alloc_top: u64, kstack_bytes: usize, fpu: &'static mut crate::fpu::FpuState) -> Self {
        let forged_ksp = kstack_alloc_top - 21 * 8;
        let mut frame = [0u64; 21];
        frame[16..].copy_from_slice(&[entry_point, cs, 0x202, stack_top, ss]);
        unsafe { *(forged_ksp as *mut [u64; 21]) = frame; }
        let mut context: TaskContext = unsafe { core::mem::zeroed() };
        context.pkru = pd.current_pkru_mask.load(Ordering::SeqCst) as u64;
        context.pd_id = pd.id as u64;
        context.rip = entry_point;
        context.cs = cs;
        context.rflags = 0x202;
        context.rsp = stack_top;
        context.ss = ss;
        context.pd_ptr = pd as *const _;
        context.kstack_top = forged_ksp;
        Self {
            id, context, state: TaskOwnership::new(), fault: fault_transaction::FaultSlot::new(),
            kstack_top: kstack_alloc_top, kstack_bytes: kstack_bytes as u64, ext_init: None,
            resume_observation_pending: AtomicBool::new(false), wait_deadline: self_wait::Deadline::new(),
            fpu, home: AtomicU32::new(u32::MAX), woken_at: AtomicU64::new(0), deliver: AtomicBool::new(false),
            ipc_v2: crate::ipc_v2::syscall::TaskIpc::new(),
            deadline_us: AtomicU64::new(deadline::default_period_us(pd.id as u64)),
        }
    }
}

impl Task {
    /// A dead task's control block and kernel stack start one new run. Only for a
    /// task proven Dead with no owning core: nothing else can hold it running.
    pub fn rearm(&mut self, id: u32, entry: u64, stack_top: u64, pd: &ProtectionDomain) {
        let (stack_top, pd_ptr, me) = (((stack_top - 8) & !0xF) + 8, self.context.pd_ptr, self as *mut Task);
        crate::ipc_v2::syscall::teardown_task(me, sex_pdx::endpoint::E_RESTARTED);
        unsafe {
            let Task { kstack_top, kstack_bytes, fpu, ext_init, .. } = ptr::read(self);
            let mut fresh = Task::on_stack(id, entry, stack_top, pd, (0x2B, 0x23), kstack_top, kstack_bytes as usize, fpu);
            fresh.context.pd_ptr = pd_ptr;
            fresh.ext_init = ext_init;
            ptr::write(self, fresh);
            ptr::copy_nonoverlapping(&FPU_INIT, &mut *self.fpu, 1);
        }
        for s in online_schedulers() {
            if s.fpu_loaded.load(A) == me {
                let _ = s.fpu_loaded.compare_exchange(me, ptr::null_mut(), AR, A);
            }
        }
        let purged = purge_handoff_for_task(me);
        if purged != 0 { serial_println!("[task.rearm.purged] task={} handoffs={}", id, purged); }
    }
}

fn online_schedulers() -> &'static [Scheduler] {
    &SCHEDULERS[..(crate::smp::ONLINE.load(A) as usize).clamp(1, SCHEDULERS.len())]
}

fn in_heap(p: *mut Task) -> bool { (crate::HEAP_START..crate::HEAP_START + crate::HEAP_SIZE).contains(&(p as usize)) }

fn take_flag(f: &AtomicBool) -> bool { f.load(R).then(|| f.store(false, R)).is_some() }

fn inc_local(c: &AtomicU32) -> u32 {
    let v = c.load(R);
    c.store(v.wrapping_add(1), R);
    v
}

fn purge_handoff(task: *mut Task, pd: u32, mut retire: impl FnMut(*mut Task, u32) -> bool) -> usize {
    if task.is_null() && pd == 0 { return 0; }
    let mut purged = 0;
    for s in online_schedulers() {
        let t = s.handoff.load(A);
        let hit = if pd == 0 { t == task } else { in_heap(t) && unsafe { (*t).context.pd_id } == pd as u64 };
        if hit && s.handoff.compare_exchange(t, ptr::null_mut(), AR, A).is_ok() {
            purged += 1;
            let st = unsafe { (*t).state.snapshot() };
            if st.exited && st.phase == task_ownership::Phase::Queued { retire(t, s.core_id); }
        }
    }
    purged
}

/// Removes any stale handoff slot across online cores pointing to `task`.
/// If `task` was still `Queued` with `EXITED`, retires its token to `Dead`
/// so custody never wedges. Returns how many handoff slots were cleared.
pub fn purge_handoff_for_task(task: *mut Task) -> usize {
    purge_handoff(task, 0, |t, c| unsafe { (*t).state.begin_dispatch(c) })
}

pub fn purge_handoff_for_pd(pd_id: u32) -> usize {
    purge_handoff(ptr::null_mut(), pd_id, |t, c| unsafe { (*t).state.begin_dispatch(c) })
}

/// For a kernel fault report: this core's current task (id, custody snapshot) and the
/// outgoing task a switch has not yet finished with.
pub fn fault_report(core: usize) -> (u32, Option<task_ownership::Snapshot>, *mut Task, *mut Task) {
    let s = &SCHEDULERS[core];
    let (cur, out) = (s.current_task.load(A), s.pending_outgoing.load(A));
    if cur.is_null() { (0, None, cur, out) } else { unsafe { ((*cur).id, Some((*cur).state.snapshot()), cur, out) } }
}
/// Per core, the last 16 switches: task, saved frame, and that frame's rip and cs<<32|rflags.
static SWITCHES: [[[AtomicU64; 4]; 16]; 128] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 16] }; 128];
unsafe fn note_switch(sched: &Scheduler, next: &Task) {
    let f = next.context.kstack_top as *const u64;
    if f.is_null() { return; }
    let [rip, cs, fl] = [*f.add(16), *f.add(17), *f.add(18)];
    let n = sched.switch_at.load(R);
    sched.switch_at.store(n.wrapping_add(1), R);
    let core = sched.core_id as usize;
    let vals = [next.id as u64, f as u64, rip, cs << 32 | fl & 0xFFFF_FFFF];
    for (s, v) in SWITCHES[core][(n as usize) % 16].iter().zip(vals) { s.store(v, R); }
    if rip == 0 { print_switches(core); panic!("SWITCH_TO_NULL_RIP task={} frame={:p}", next.id, f); }
}
pub fn print_switches(core: usize) {
    let end = SCHEDULERS[core].switch_at.load(R) as usize;
    for i in end.saturating_sub(16)..end {
        let w = SWITCHES[core][i % 16].each_ref().map(|a| a.load(R));
        serial_println!("KERNEL SWITCH: core={} n={} task={} frame={:#x} rip={:#x} cs={:#x} rflags={:#x}", core, i, w[0], w[1], w[2], w[3] >> 32, w[3] & 0xFFFF_FFFF);
    }
}

pub const QUEUE_SIZE: usize = 512;
// Host-tested independently of the privileged context-switch assembly.
pub use sex_kernel_rules::scheduler_queue;
pub type WorkStealingQueue = scheduler_queue::BoundedQueue<Task, QUEUE_SIZE>;
/// Latency classes. Interactive tasks (input, display, the desktop) run ahead of
/// everything else queued on their core, so a key press or a frame never waits behind
/// disk work or a busy program. A streak limit keeps them from starving the rest.
pub const CLASS_INTERACTIVE: usize = 0;
pub const CLASS_NORMAL: usize = 1;
/// sexdisplay, silk-shell, sexinput, sexusb, silkbar. Sound (sexbell) stays normal:
/// its device ring covers a scheduling delay, and it needs a deadline class instead.
const INTERACTIVE_DOMAINS: [u64; 5] = [1, 3, 4, 5, 6];
/// Mechanism-only priority hint: one domain nominated by an interactive domain (e.g.
/// silk-shell's focused window) receives interactive class, bounded by URGENT_STREAK.
static PRIORITY_HINT_DOMAIN: AtomicU64 = AtomicU64::new(0);
pub fn class_of(pd: u64) -> usize {
    if INTERACTIVE_DOMAINS.contains(&pd) || (pd != 0 && pd == PRIORITY_HINT_DOMAIN.load(R)) { CLASS_INTERACTIVE } else { CLASS_NORMAL }
}
/// Interactive tasks may run this many times in a row ahead of a waiting normal one.
const URGENT_STREAK: u32 = 16;
pub use sex_kernel_rules::advisory;
const _: () = assert!(advisory::MAX_ADVISORY_STREAK == URGENT_STREAK);
/// Default-`Off` runtime kill-switch for optional Soma advisory scheduling hints.
/// Strictly zero-AI, zero-float, zero-alloc, zero-SSE; when `Off`, `tick()` and
/// `take_queued()` execute the unchanged baseline path after one `Acquire` load.
static SCHED_ADVISORY_SWITCH: advisory::AdvisorySwitch = advisory::AdvisorySwitch::off();
struct SchedAdvisoryGlobal {
    slot: advisory::AdvisorySlot,
    consecutive_regressions: u32,
    kill_tripped: bool,
}
static SCHED_ADVISORY_GLOBAL: spin::Mutex<SchedAdvisoryGlobal> = spin::Mutex::new(SchedAdvisoryGlobal {
    slot: advisory::AdvisorySlot::disabled(),
    consecutive_regressions: 0,
    kill_tripped: false,
});

/// Read the current tri-state advisory mode.
pub fn advisory_mode() -> advisory::AdvisoryMode { SCHED_ADVISORY_SWITCH.mode() }

/// Update the advisory mode; refuses `On` while `kill_tripped` is latched.
pub fn set_advisory_mode(mode: advisory::AdvisoryMode) -> bool {
    let mut st = SCHED_ADVISORY_GLOBAL.lock();
    if mode == advisory::AdvisoryMode::On && st.kill_tripped { return false; }
    SCHED_ADVISORY_SWITCH.set_mode(mode);
    true
}

/// Clear a latched advisory kill flag and regression counter (mode stays unchanged).
pub fn reset_advisory_kill() {
    let mut st = SCHED_ADVISORY_GLOBAL.lock();
    st.consecutive_regressions = 0;
    st.kill_tripped = false;
}

/// Update the shared advisory policy slot consumed by `Shadow`/`On` scheduler hooks.
pub fn set_advisory_slot(slot: advisory::AdvisorySlot) {
    SCHED_ADVISORY_GLOBAL.lock().slot = slot;
}

/// Record a paired advisory outcome (`stock_ns`, `soma_ns`, `violation`).
/// Strictly gated on `On` mode so `Shadow` cannot poison `kill_tripped`.
pub fn record_advisory_outcome(stock_ns: i64, soma_ns: i64, violation: bool) {
    let mut st = SCHED_ADVISORY_GLOBAL.lock();
    if !SCHED_ADVISORY_SWITCH.is_on() { return; }
    let mut kill = violation || st.kill_tripped;
    if soma_ns > stock_ns {
        st.consecutive_regressions = st.consecutive_regressions.saturating_add(1);
        if st.consecutive_regressions >= advisory::MAX_CONSECUTIVE_REGRESSIONS { kill = true; }
    } else if !violation {
        st.consecutive_regressions = 0;
    }
    if kill {
        st.kill_tripped = true;
        SCHED_ADVISORY_SWITCH.kill();
    }
}
/// An interactive task whose time ran out keeps its class this many turns in a row,
/// then waits behind the normal queue once: a long repaint gets most of its core, and
/// services still get a fair share while the desktop draws (boot, busy screens).
const SLICED_KEEP: u32 = 4;
pub type UrgentQueue = scheduler_queue::BoundedQueue<Task, 64>;
pub type StealQueue = scheduler_queue::BoundedQueue<Task, 64>;
fn qdepth<const N: usize>(q: &scheduler_queue::BoundedQueue<Task, N>) -> usize {
    let top = q.top.load(A);
    (q.bottom.load(A).wrapping_sub(top) as isize).max(0) as usize
}
fn take_budget(b: &AtomicU64) -> bool { b.load(R) != 0 && b.try_update(AR, A, |v| v.checked_sub(1)).is_ok() }
/// The focused program (`PRIORITY_HINT_DOMAIN`) counts too: a game has many threads, and
/// two busy ones that began on one core would otherwise stay there for good.
fn stealable_pd(pd: u64, period: u64, core: u32) -> bool {
    let prog = u32::try_from(pd).ok().and_then(sex_pdx::app_catalog::app_of) == Some(sex_pdx::app_catalog::App::Program);
    period == 0 && core >= 2 && !INTERACTIVE_DOMAINS.contains(&pd) && !crate::program_records::is_record(pd) && prog
}
/// Wait-to-run latency per class, and in the third row of tasks switched out while still
/// ready: waits, total and worst TSC cycles, and a histogram by powers of two from 1024
/// cycles (bucket i holds waits below 1024 << i).
const REQUEUED: usize = 2;
static LATENCY: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
const BUCKETS: usize = 24;
static HISTOGRAM: [[AtomicU64; BUCKETS]; 3] = [const { [const { AtomicU64::new(0) }; BUCKETS] }; 3];
fn note_latency(task: &Task) {
    let woken = task.woken_at.swap(0, R);
    if woken == 0 { return; }
    let cyc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(woken);
    if cyc > 1 << 40 { return; }
    // Bit 0 marks a task that never slept (`admit`).
    let cls = if woken & 1 != 0 { REQUEUED } else { class_of(task.context.pd_id) };
    let [cnt, tot, max] = &LATENCY[cls];
    HISTOGRAM[cls][((64 - (cyc >> 10).leading_zeros()) as usize).min(BUCKETS - 1)].fetch_add(1, R);
    cnt.fetch_add(1, R);
    tot.fetch_add(cyc, R);
    max.fetch_max(cyc, R);
}
pub fn report_latency() {
    let d = DONATIONS.load(R);
    if d != 0 { serial_println!("[sched.donation] wakes={}", d); }
    for cls in [CLASS_INTERACTIVE, CLASS_NORMAL, REQUEUED] {
        let [cnt, tot, max] = &LATENCY[cls];
        let n = cnt.load(R);
        if n == 0 { continue; }
        let hist = core::array::from_fn::<u64, BUCKETS, _>(|i| HISTOGRAM[cls][i].load(R));
        let name = ["interactive", "normal", "requeued"][cls];
        serial_println!("[sched.latency] class={} wakes={} avg_cycles={} max_cycles={} preemptions={} hist={:?}", name, n, tot.load(R) / n, max.load(R), PREEMPTIONS.load(R), hist);
    }
}

#[repr(align(64))]
pub struct Scheduler {
    pub runqueue: WorkStealingQueue,
    /// Interactive tasks, taken ahead of `runqueue` (see `class_of`).
    pub urgent: UrgentQueue,
    /// Normal `App::Program` tasks eligible for view-aware cross-core work stealing.
    pub stealable: StealQueue,
    /// Whether `stealable` goes before `runqueue` at the next turn (`take_queued`).
    program_turn: AtomicBool,
    steal_view: AtomicU32,
    steal_cursor: AtomicU32,
    urgent_streak: AtomicU32,
    /// Bound strictly to `urgent_streak`; incremented only when an urgent task is dispatched.
    advisory_streak: AtomicU32,
    advisory: spin::Mutex<advisory::CoreAdvisoryState>,
    pub current_task: AtomicPtr<Task>,
    pending_outgoing: AtomicPtr<Task>,
    /// Task whose x87/SSE registers are loaded in this core right now, if any.
    fpu_loaded: AtomicPtr<Task>,
    /// Last domain executed on this core (for IBPB on leaving an untrusted domain).
    last_domain: AtomicU64,
    /// Monotonic switch count on this core (indexes `SWITCHES` and 1s active-switch delta).
    switch_at: AtomicU64,
    /// True while this core spins in `wait_for_local_resume_or_switch` (Dekker SeqCst with `kick`).
    polling: AtomicBool,
    ran_task: AtomicBool,
    /// The partner of a call or reply made by a task that waits right after: it runs
    /// next, ahead of the queue, so a round trip is two switches and no queue wait.
    handoff: AtomicPtr<Task>,
    handoff_streak: AtomicU32,
    /// Set by a call-and-wait or reply-and-wait for the wake it causes.
    handoff_armed: AtomicBool,
    /// The wake being admitted answers a call from an interactive task (`unpark_for_call`).
    donating: AtomicBool,
    /// This switch is a handoff, so it skips housekeeping (see `tick`).
    lean: AtomicBool,
    /// The next `tick` skips housekeeping: a task waits on its partner (102/103).
    lean_next: AtomicBool,
    /// The outgoing task's time ran out (timer or preemption), as opposed to a yield.
    sliced: AtomicBool,
    /// Turns an interactive task kept its class after its time ran out since a normal
    /// task last ran here (see `SLICED_KEEP`).
    kept: AtomicU32,
    /// Deadline tasks waiting here, earliest first, and their share of this core.
    deadline: deadline::DeadlineSet<Task>,
    budget: deadline::Budget,
    pub core_id: u32,
}
/// Remaining domain-registry slots to scan after a deferred (`QueueFull`) admission;
/// 0 skips the 32-slot `DOMAIN_REGISTRY` scan on every normal switch.
static ADMISSION_BACKLOG: AtomicU32 = AtomicU32::new(0);
/// Global round-robin cursor across `DOMAIN_REGISTRY` so a persistently full core
/// at high domain IDs cannot starve lower IDs when `ADMISSION_BACKLOG` re-arms.
static RETRY_CURSOR: AtomicU64 = AtomicU64::new(0);
const RETRY_BATCH: u32 = 32;
/// Partners may take turns ahead of the queue this many times in a row; then
/// everything queued gets its turn first.
const HANDOFF_STREAK: u32 = 8;
pub static HANDOFFS: AtomicU64 = AtomicU64::new(0);
/// Normal tasks that gave way early to a woken interactive one.
pub static PREEMPTIONS: AtomicU64 = AtomicU64::new(0);
/// Wakes that had to reach a parked task's own core.
pub static REMOTE_RESUMES: AtomicU64 = AtomicU64::new(0);

static SCHED_NO_RUNNABLE_LOG_BUDGET: AtomicU64 = AtomicU64::new(16);
static FIRST_SCHEDULE_LOGGED: AtomicU64 = AtomicU64::new(0);
static SCHED_TICK_ENTER_LOG_BUDGET: AtomicU64 = AtomicU64::new(32);
static SCHED_PICK_NEXT_LOG_BUDGET: AtomicU64 = AtomicU64::new(32);
static TASK_LIFECYCLE_LOG_BUDGET: AtomicU64 = AtomicU64::new(128);
// PERF_LOG_NOISE_ABLATION_V1: first 4 per-event lines, then power-of-two summaries.
static SCHED_YIELD_SAVED_COUNT: AtomicU64 = AtomicU64::new(0);

impl Scheduler {
    pub const fn new(core_id: u32) -> Self {
        Self {
            runqueue: WorkStealingQueue::new(),
            urgent: UrgentQueue::new(),
            stealable: StealQueue::new(),
            program_turn: AtomicBool::new(false),
            steal_view: AtomicU32::new(0),
            steal_cursor: AtomicU32::new(0),
            urgent_streak: AtomicU32::new(0),
            advisory_streak: AtomicU32::new(0),
            advisory: spin::Mutex::new(advisory::CoreAdvisoryState::new()),
            current_task: AtomicPtr::new(ptr::null_mut()),
            pending_outgoing: AtomicPtr::new(ptr::null_mut()),
            fpu_loaded: AtomicPtr::new(ptr::null_mut()),
            last_domain: AtomicU64::new(0),
            switch_at: AtomicU64::new(0),
            polling: AtomicBool::new(false),
            ran_task: AtomicBool::new(false),
            handoff: AtomicPtr::new(ptr::null_mut()),
            handoff_streak: AtomicU32::new(0),
            handoff_armed: AtomicBool::new(false),
            donating: AtomicBool::new(false),
            lean: AtomicBool::new(false),
            lean_next: AtomicBool::new(false),
            sliced: AtomicBool::new(false),
            kept: AtomicU32::new(0),
            deadline: deadline::DeadlineSet::new(),
            budget: deadline::Budget::new(),
            core_id,
        }
    }

    #[cold]
    fn advisory_urgent_limit_on(&self) -> u32 {
        if self.advisory_streak.load(R) >= advisory::MAX_ADVISORY_STREAK { return 0; }
        let (slot, killed) = match SCHED_ADVISORY_GLOBAL.try_lock() {
            Some(st) => (st.slot, st.kill_tripped),
            None => return URGENT_STREAK,
        };
        if killed { SCHED_ADVISORY_SWITCH.kill(); return URGENT_STREAK; }
        let now_tick = crate::interrupts::TICKS.load(R);
        match slot.validate_defaults(now_tick, task_ownership::MAX_CORES as u16) {
            Ok(_) => advisory::MAX_ADVISORY_STREAK,
            Err(_) => URGENT_STREAK,
        }
    }

    #[cold]
    fn record_advisory_tick(&self, mode: advisory::AdvisoryMode, next_task: &Task) {
        let slot = (mode == advisory::AdvisoryMode::Shadow)
            .then(|| SCHED_ADVISORY_GLOBAL.try_lock().map(|st| st.slot))
            .flatten();
        let Some(mut core_adv) = self.advisory.try_lock() else { return; };
        let now_tick = crate::interrupts::TICKS.load(R);
        let _ = core_adv.record_tick(now_tick, next_task.id as u64);
        if let Some(slot) = slot {
            let _ = core_adv.evaluate_slot(&slot, now_tick, task_ownership::MAX_CORES as u16);
        }
    }

    pub fn tick(&self) -> ScheduleDecision {
        // A call's partner runs at once: housekeeping waits for an ordinary turn, at most
        // HANDOFF_STREAK switches away (and core 0's timer polls every tick anyway).
        let lean = take_flag(&self.lean_next)
            || (!self.handoff.load(A).is_null() && self.handoff_streak.load(R) < HANDOFF_STREAK);
        self.lean.store(lean, R);
        if !lean { poll_paging_exit_notifications(); }
        let phase = unsafe { crate::ipc::BOOT_CONTROLLER.phase() as u8 };
        if take_budget(&SCHED_TICK_ENTER_LOG_BUDGET) {
            serial_println!("scheduler.tick.enter core={} phase={} rq_depth={}", self.core_id, phase, qdepth(&self.runqueue));
        }
        assert!(phase >= crate::ipc::BootPhase::SchedulerRunning as u8, "SCHEDULER_RUNNING_VIOLATION");
        assert!(crate::core_local::INITIALIZED.load(A), "SCHEDULER_BOOTSTRAP_VIOLATION");
        if !lean { self.retry_admission(); }
        if !lean && qdepth(&FROZEN) != 0 && !crate::hal::acpi::sleeping() { thaw(); }
        let early = !self.budget.exhausted();
        let mut next_task = early.then(|| self.deadline.take()).unwrap_or(ptr::null_mut());
        let (mut took_from_queue, mut took_urgent) = (false, false);
        if next_task.is_null() { next_task = self.take_handoff(); }
        if next_task.is_null() { (next_task, took_from_queue, took_urgent) = self.take_or_steal(!early); }
        let mut reject_guard = 0usize;
        while !next_task.is_null() {
            let corrupt = if !in_heap(next_task) {
                serial_println!("[sched.steal.reject] ptr={:#x} reason=out_of_heap", next_task as usize as u64);
                true
            } else if !unsafe { (*next_task).state.begin_dispatch(self.core_id) } {
                true
            } else {
                let (pd_ptr, pd_id) = unsafe { ((*next_task).context.pd_ptr, (*next_task).context.pd_id) };
                if pd_ptr.is_null() || pd_id as usize >= crate::ipc::MAX_DOMAINS {
                    serial_println!("[sched.steal.reject] ptr={:#x} pd_ptr={:#x} pd_id={} reason=corrupt_task", next_task as usize as u64, pd_ptr as u64, pd_id);
                    unsafe { (*next_task).state.exit(); (*next_task).state.cancel_dispatch(self.core_id); }
                    true
                } else { !unsafe { (*next_task).state.attach(self.core_id) } }
            };
            if !corrupt { break; }
            reject_guard += 1;
            if reject_guard >= QUEUE_SIZE {
                serial_println!("[sched.steal.reject.exhausted] rejects={}", reject_guard);
                next_task = ptr::null_mut();
                break;
            }
            (next_task, took_from_queue, took_urgent) = self.take_or_steal(false);
        }
        if took_from_queue {
            let streak = if !next_task.is_null() && took_urgent { inc_local(&self.urgent_streak).saturating_add(1) }
                else { self.urgent_streak.store(0, R); 0 };
            self.advisory_streak.store(streak, R);
        }
        let old_task = self.current_task.load(A);
        if next_task.is_null() {
            if take_budget(&SCHED_NO_RUNNABLE_LOG_BUDGET) {
                if old_task.is_null() { serial_println!("sched.no_runnable.idle core={} phase={} runqueue_empty=true", self.core_id, phase); }
                else { serial_println!("sched.no_runnable.preserve core={} phase={} runqueue_empty=true task={:#x}", self.core_id, phase, old_task as u64); }
            }
            return ScheduleDecision::NoRunnable;
        }
        let adv_mode = SCHED_ADVISORY_SWITCH.mode();
        if adv_mode != advisory::AdvisoryMode::Off {
            self.record_advisory_tick(adv_mode, unsafe { &*next_task });
        }
        note_latency(unsafe { &*next_task });
        let pd = unsafe { (*next_task).context.pd_id };
        self.account_switch(Some(pd as u32), unsafe { (*next_task).deadline_us.load(R) != 0 });
        if !old_task.is_null() {
            assert!(unsafe { (*old_task).state.begin_switch_out(self.core_id) });
            assert!(self.pending_outgoing.swap(old_task, AR).is_null());
        }
        assert_eq!(self.current_task.swap(next_task, AR), old_task);
        unsafe {
            if take_budget(&TASK_LIFECYCLE_LOG_BUDGET) {
                let (id, rip, rsp) = ((*next_task).id, (*next_task).context.rip, (*next_task).context.rsp);
                serial_println!("task.running id={} pd_id={} rip={:#x} rsp={:#x}", id, pd, rip, rsp);
            }
            crate::program_records::before_dispatch(pd);
            crate::program_tenancy::before_dispatch(pd);
            if !self.ran_task.load(R) {
                self.ran_task.store(true, R);
                serial_println!("[smp.core.first_task] core={} pd={} tsc={}", self.core_id, pd, core::arch::x86_64::_rdtsc());
            }
            let core = crate::core_local::CoreLocal::get();
            core.set_pd((*next_task).context.pd_ptr as *mut ProtectionDomain);
            note_dispatch(pd);
            crate::ipc::recv::deliver(next_task);
        }
        if take_budget(&SCHED_PICK_NEXT_LOG_BUDGET) { serial_println!("scheduler.pick_next pd_id={}", pd); }
        let old = (!old_task.is_null()).then(|| unsafe { ptr::addr_of_mut!((*old_task).context) }).unwrap_or(ptr::null_mut());
        ScheduleDecision::Switch { old, next: unsafe { &(*next_task).context } }
    }

    fn account_switch(&self, pd: Option<u32>, due: bool) {
        crate::cpu_account::switch(self.core_id, pd);
        let (t, tsc) = (crate::interrupts::TICKS.load(R), unsafe { core::arch::x86_64::_rdtsc() });
        self.budget.switched(t, tsc, due);
    }

    fn take_or_steal(&self, late_deadline: bool) -> (*mut Task, bool, bool) {
        let (t, u) = self.take_queued();
        if !t.is_null() { return (t, true, u); }
        let d = late_deadline.then(|| self.deadline.take()).filter(|&p| !p.is_null());
        (d.unwrap_or_else(|| self.attempt_steal()), false, false)
    }

    /// Returns `(task, counted_as_urgent)`. Streaks are updated by `tick()` only after
    /// the returned task passes validation, never when `urgent` is empty or rejected.
    fn take_queued(&self) -> (*mut Task, bool) {
        let urgent_limit = match SCHED_ADVISORY_SWITCH.mode() {
            advisory::AdvisoryMode::On => self.advisory_urgent_limit_on(),
            advisory::AdvisoryMode::Off | advisory::AdvisoryMode::Shadow => URGENT_STREAK,
        };
        if self.urgent_streak.load(R) < urgent_limit {
            let t = self.urgent.steal();
            if !t.is_null() { return (t, true); }
        }
        // Programs and everything else take turns. A service that computes for seconds goes
        // back to `runqueue` at every tick, so a fixed order kept the programs here waiting
        // as long (x17 v653: a game stood still for 1 to 4 s at a time).
        let prog = self.program_turn.fetch_xor(true, R);
        let mut t = if prog { self.stealable.steal() } else { self.runqueue.steal() };
        if t.is_null() { t = if prog { self.runqueue.steal() } else { self.stealable.steal() }; }
        if t.is_null() {
            (self.urgent.steal(), false)
        } else {
            self.kept.store(0, R);
            self.urgent_streak.store(0, R);
            self.advisory_streak.store(0, R);
            (t, false)
        }
    }

    fn take_handoff(&self) -> *mut Task {
        let task = (!self.handoff.load(A).is_null()).then(|| self.handoff.swap(ptr::null_mut(), AR)).unwrap_or(ptr::null_mut());
        if !task.is_null() {
            if !in_heap(task) {
                serial_println!("[sched.handoff.reject] ptr={:#x} reason=out_of_heap", task as usize as u64);
            } else {
                let (st, pd_id) = unsafe { ((*task).state.snapshot(), (*task).context.pd_id as u32) };
                if st.exited || matches!(st.phase, task_ownership::Phase::Dead | task_ownership::Phase::Constructed) {
                    if st.exited && st.phase == task_ownership::Phase::Queued { let _ = unsafe { (*task).state.begin_dispatch(self.core_id) }; }
                } else if !crate::service_restart::down(pd_id) && inc_local(&self.handoff_streak) < HANDOFF_STREAK {
                    HANDOFFS.fetch_add(1, R);
                    return task;
                } else {
                    self.handoff_streak.store(0, R);
                    return if self.runqueue.try_push(task).is_ok() { ptr::null_mut() } else { task };
                }
            }
        }
        if self.handoff_streak.load(R) != 0 { self.handoff_streak.store(0, R); }
        ptr::null_mut()
    }

    pub fn arm_handoff(&self, on: bool) { self.handoff_armed.store(on, R); }
    pub fn admit_task(&self, task: *mut Task) -> Admission { self.admit(task, true, false) }
    pub fn tick_sliced(&self) -> ScheduleDecision {
        self.sliced.store(true, R);
        let d = self.tick();
        if matches!(d, ScheduleDecision::NoRunnable) { self.sliced.store(false, R); }
        d
    }

    /// `woken` is false for a task that was switched out still runnable. One that
    /// yielded waits in the normal queue whatever its class, so an interactive task that
    /// polls cannot keep the rest of its core from running. One whose time ran out
    /// (`sliced`) keeps its class for `SLICED_KEEP` turns.
    fn admit(&self, task: *mut Task, woken: bool, sliced: bool) -> Admission {
        if task.is_null() { return Admission::NotRunnable; }
        let home_core = match unsafe { (*task).home.load(A) } {
            u32::MAX => crate::smp::home_core(unsafe { (*task).context.pd_id }),
            core => core,
        };
        let home_core = if woken { pair::home_for_wake(unsafe { &*task }, home_core) } else { home_core };
        let home = &SCHEDULERS[home_core as usize];
        let handoff = self.handoff_armed.load(R) && self.handoff_armed.swap(false, R);
        let (mut urgent, mut due, mut partner, mut deferred) = (false, false, false, false);
        let (period, pd_id) = unsafe { ((*task).deadline_us.load(R), (*task).context.pd_id as u32) };
        let admitted = unsafe { (*task).state.try_admit(|| {
            if asleep(pd_id as u64) { return FROZEN.try_push(task); }
            let now = core::arch::x86_64::_rdtsc();
            (*task).woken_at.store((now & !1) | !woken as u64, R);
            if woken && period != 0 && !home.budget.exhausted() {
                if home.deadline.try_push(task, now + home.budget.cycles(period)).is_ok() { due = true; return Ok(()); }
            }
            if handoff && !crate::service_restart::down(pd_id) {
                if home.handoff.compare_exchange(ptr::null_mut(), task, AR, A).is_ok() { partner = true; return Ok(()); }
            }
            let interactive = class_of(pd_id as u64) == CLASS_INTERACTIVE || (woken && self.donating.load(R));
            let keep = sliced && interactive && home.kept.fetch_add(1, R) < SLICED_KEEP;
            if (woken || keep) && interactive && home.urgent.try_push(task).is_ok() { urgent = true; return Ok(()); }
            if stealable_pd(pd_id as u64, period, home_core) {
                home.steal_view.store(crate::program_tenancy::view_of(pd_id).unwrap_or(0) as u32, R);
                if home.stealable.try_push(task).is_ok() { return Ok(()); }
            }
            home.runqueue.try_push(task).inspect_err(|_| deferred = true)
        }) };
        if deferred {
            let total = crate::program_records::BASE + crate::program_records::count();
            ADMISSION_BACKLOG.fetch_max(total.saturating_add(RETRY_BATCH), AR);
        }
        if admitted == Admission::Published && ((urgent && woken && home.running_normal()) || (due && !home.budget.running())) {
            crate::apic::send_to_core(home_core, crate::smp::PREEMPT_VECTOR);
        } else if admitted == Admission::Published && partner && home_core != self.core_id { kick(home_core, crate::smp::PREEMPT_VECTOR); }
        else if admitted == Admission::Published && home_core != self.core_id { kick(home_core, crate::smp::WAKE_VECTOR); }
        admitted
    }

    fn has_queued(&self) -> bool {
        !self.handoff.load(R).is_null() || !self.deadline.is_empty()
            || self.urgent.bottom.load(A) != self.urgent.top.load(A)
            || self.runqueue.bottom.load(A) != self.runqueue.top.load(A)
            || self.stealable.bottom.load(A) != self.stealable.top.load(A)
    }
    /// Tasks running or waiting to run here, for pair affinity's load check.
    fn load(&self) -> usize {
        qdepth(&self.runqueue) + qdepth(&self.urgent) + qdepth(&self.stealable)
            + !self.handoff.load(R).is_null() as usize + !self.current_task.load(R).is_null() as usize
    }
    fn running_normal(&self) -> bool {
        let cur = self.current_task.load(A);
        !cur.is_null() && class_of(unsafe { (*cur).context.pd_id }) == CLASS_NORMAL
    }
    /// The task attached here is ready, so a queued one waits for its slice to end.
    fn runs_ready(&self) -> bool {
        let cur = self.current_task.load(A);
        !cur.is_null() && { let st = unsafe { (*cur).state.snapshot() }; !st.blocked && !st.exited }
    }
    /// The other thread of this physical core runs a ready task, so one here gets little more
    /// than half of the core's speed.
    fn twin_runs(&self) -> bool { pair::twin(self.core_id).is_some_and(|c| SCHEDULERS[c as usize].runs_ready()) }
    /// An interactive task waits while a normal one runs.
    pub fn should_preempt(&self) -> bool {
        (!self.deadline.is_empty() && !self.budget.running() && !self.budget.exhausted())
            || (self.running_normal() && self.urgent.bottom.load(A) != self.urgent.top.load(A))
            || !self.handoff.load(A).is_null()
    }

    /// First admission is explicit; wake cannot activate unfinished trampolines.
    pub fn activate_task(&self, task: *mut Task) -> bool {
        if task.is_null() || unsafe { (*task).context.rip == 0 } { return false; }
        if !crate::app_resources::activation_permitted(unsafe{(*task).context.pd_id as u32}) {return false;}
        if !unsafe { (*task).state.activate() } { return false; }
        self.admit_task(task);
        true
    }

    fn retry_admission(&self) {
        if ADMISSION_BACKLOG.load(A) == 0 { return; }
        if ADMISSION_BACKLOG.try_update(AR, A, |v| (v > 0).then(|| v.saturating_sub(RETRY_BATCH))).is_err() { return; }
        let total = crate::program_records::BASE + crate::program_records::count();
        if total == 0 { return; }
        let start = RETRY_CURSOR.fetch_add(RETRY_BATCH as u64, R);
        for off in 0..RETRY_BATCH {
            let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get((start.wrapping_add(off as u64) % total as u64) as u32) else { continue };
            for t in [pd.main_task.load(A), pd.trampoline_task.load(A)] {
                if !t.is_null() && unsafe { (*t).state.needs_admission() } { self.admit_task(t); }
            }
        }
    }

    /// View-aware bounded work stealing strictly for `App::Program` tasks across program
    /// cores `2..2+spare`, preserving pinned services and avoiding priority inversion when
    /// this core runs an interactive or deadline task. A core with work of its own takes only
    /// from a queue of two or more (cache affinity). An idle one also takes a last task that
    /// waits behind a ready one, and becomes its home, so two busy threads part for good. It
    /// leaves that to a core whose physical core is idle as a whole, while there is one.
    fn attempt_steal(&self) -> *mut Task {
        let spare = crate::smp::program_cores().min((SCHEDULERS.len() - 2) as u32);
        if spare < 2 || self.core_id < 2 || self.core_id >= 2 + spare { return ptr::null_mut(); }
        let idle = !self.runs_ready();
        if !idle {
            let cur = self.current_task.load(A);
            if class_of(unsafe { (*cur).context.pd_id }) != CLASS_NORMAL || unsafe { (*cur).deadline_us.load(R) } != 0 { return ptr::null_mut(); }
        } else if self.twin_runs() && pair::whole_idle(self.core_id).is_some() {
            return ptr::null_mut();
        }
        let take = |v: &Scheduler| {
            let t = v.stealable.steal();
            if idle && !t.is_null() && pair::movable(unsafe { (*t).context.pd_id }, self.core_id) { unsafe { (*t).home.store(self.core_id, Ordering::Release) }; }
            t
        };
        let (my_view, start) = (crate::views::active_view(), inc_local(&self.steal_cursor) % spare);
        let mut best: Option<(usize, usize)> = None;
        for i in 0..spare.min(8) {
            let c = (2 + (start + i) % spare) as usize;
            let v = &SCHEDULERS[c];
            let d = if c == self.core_id as usize { 0 } else { qdepth(&v.stealable) };
            if d == 0 || (d == 1 && !(idle && v.runs_ready())) { continue; }
            if v.steal_view.load(R) == my_view {
                let t = take(v);
                if !t.is_null() { return t; }
            } else if best.is_none_or(|(_, bd)| d > bd) { best = Some((c, d)); }
        }
        best.map_or(ptr::null_mut(), |(c, _)| take(&SCHEDULERS[c]))
    }

    #[unsafe(naked)]
    pub unsafe extern "C" fn switch_to(_old_context: *mut TaskContext, next_context: *const TaskContext) -> ! {
        core::arch::naked_asm!(
            // rdi = old_ctx (*mut TaskContext) — kstack_top already set by timer_interrupt_handler
            // rsi = next_ctx (*const TaskContext)

            // old_ctx.kstack_top is set before this call in timer_interrupt_handler.
            // Do NOT save RSP here — that would overwrite the correct stub-frame base
            // with the kernel call-stack depth at time of switch_to entry.

            // Never publish the outgoing task until both context writes and
            // old-stack execution have ended. Scratch grows BELOW next's saved
            // frame, preserving every existing GPR/IRET offset. R12 is SysV
            // callee-saved and its user value remains in that untouched frame.
            "cli",
            "mov r12, rsi",
            "mov rsp, [r12 + 0xC0]",
            "and rsp, -16",
            "call {finish_switch}",
            "mov rsi, r12",
            "mov rsp, [rsi + 0xC0]",
            // The next task's thread pointer (TaskContext.fs_base at 0xC8):
            // skip WRMSR when unchanged on this core (cached in CoreLocal::last_fs_base at gs:[40]).
            "mov rax, [rsi + 0xC8]",
            "cmp rax, gs:[40]",
            "je 5f",
            "mov gs:[40], rax",
            "mov rdx, rax",
            "shr rdx, 32",
            "mov ecx, 0xC0000100",
            "wrmsr",
            "5:",
            // The next task's gate identity for RDPID (TaskContext.gate_aux at 0xD0):
            // skip WRMSR when unchanged on this core (cached in CoreLocal::last_gate_aux at gs:[48]).
            "cmp byte ptr [rip + {gates_on}], 0",
            "je 4f",
            "mov eax, [rsi + 0xD0]",
            "cmp rax, gs:[48]",
            "je 4f",
            "mov gs:[48], rax",
            "xor edx, edx",
            "mov ecx, 0xC0000103",
            "wrmsr",
            "4:",
            // Only now narrow PKRU; the Rust callback ran with kernel access.
            "cmp byte ptr [rip + {pku_enabled}], 0",
            "je 2f",
            "mov eax, [rsi + 0x80]", // TaskContext.pkru at offset 0x80
            "xor ecx, ecx",
            "xor edx, edx",
            "wrpkru",

            "2:",
            // 3. Per-core IRET frame snapshot for GP fault logger (gs:[64..112], zero SMP bouncing).
            //    IRET frame is at RSP+128 (16 qwords of GPRs+dummy above RIP).
            "lea r11, [rsp + 128]",
            "mov gs:[64], r11",
            "mov r11, [rsp + 128]", "mov gs:[72], r11",
            "mov r11, [rsp + 136]", "mov gs:[80], r11",
            "mov r11, [rsp + 144]", "mov gs:[88], r11",
            "mov r11, [rsp + 152]", "mov gs:[96], r11",
            "mov r11, [rsp + 160]", "mov gs:[104], r11",

            // 4. Check CS.RPL for userspace (swapgs needed before iretq).
            "mov r11, [rsp + 136]",
            "test r11, 3",
            "jz 3f",
            "swapgs",
            "3:",

            // 5. Pop GPRs in saved-stack order: [rax] at lowest address (kstack_top).
            //    Saved (preempted) tasks have correct register values here;
            //    forged (first-run) tasks have all zeros, so any pop order works.
            "pop rax", "pop rbx", "pop rcx", "pop rdx",
            "pop rbp", "pop rsi", "pop rdi",
            "pop r8", "pop r9", "pop r10", "pop r11",
            "pop r12", "pop r13", "pop r14", "pop r15",
            "add rsp, 8",  // skip dummy error code
            "iretq",

            finish_switch = sym scheduler_finish_switch,
            pku_enabled = sym crate::pku::PKU_ENABLED,
            gates_on = sym crate::gate::ON,
        );
    }
}

const fn make_schedulers() -> [Scheduler; 128] {
    let mut arr = [const { Scheduler::new(0) }; 128];
    let mut i = 0;
    while i < 128 { arr[i].core_id = i as u32; i += 1; }
    arr
}
pub static SCHEDULERS: [Scheduler; 128] = make_schedulers();

const WAKE_EVENTS: [&str; 5] = ["park", "detached_wake", "post_stack_release", "local_resume", "user_resumed"];
static WAKE_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn log_wake_event(event: usize, task: *mut Task) {
    if task.is_null() { return; }
    let n = WAKE_COUNTS[event].fetch_add(1, R) + 1;
    if n <= 4 || n.is_power_of_two() {
        serial_println!("[scheduler.ownership] event={} task={} count={}", WAKE_EVENTS[event], unsafe { (*task).id }, n);
    }
}

/// A fresh syscall or user timer frame proves the parked task actually crossed
/// the restore/IRET boundary; a merely selected task is not reported resumed.
#[inline]
pub fn observe_user_entry() {
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let t = SCHEDULERS[core].current_task.load(A);
    if !t.is_null() && unsafe { (*t).resume_observation_pending.load(R) && (*t).resume_observation_pending.swap(false, AR) } {
        log_wake_event(4, t);
    }
}

/// Whether a domain runs code the system does not vouch for: a program row, a
/// program record or the browser (web content, JIT).
fn untrusted(pd: u64) -> bool {
    use sex_pdx::app_catalog::{by_target, App};
    let app = u32::try_from(pd).ok().and_then(by_target);
    crate::program_records::is_record(pd) || app.is_some_and(|r| matches!(r.app, App::Program | App::Browser))
}
/// Programs that became runnable while the desktop sleeps (`power::CTL_SLEEP`). They get
/// no processor time until it wakes: one that is running leaves its core at the next
/// timer tick or wait and is held here, and one that is woken is held here in place of a
/// run queue. Services run on, so the lid, the power button and a flush to disk still
/// work. A full queue refuses the task, which is admitted again later like any other
/// refused admission.
static FROZEN: scheduler_queue::BoundedQueue<Task, 1024> = scheduler_queue::BoundedQueue::new();
pub fn asleep(pd: u64) -> bool { crate::hal::acpi::sleeping() && untrusted(pd) }
/// The desktop goes to sleep: every other core takes a preempt, so a program that runs
/// alone on its core leaves it now and not at its next timer tick.
pub fn freeze() {
    let here = crate::core_local::CoreLocal::get().core_id;
    for core in (0..crate::smp::ONLINE.load(A)).filter(|c| *c != here) {
        crate::apic::send_to_core(core, crate::smp::PREEMPT_VECTOR);
    }
}
/// The desktop woke: every held program goes to its home core's queue, and the count is
/// returned. One that does not fit stays held, and the next turn of any core tries again.
pub fn thaw() -> u32 {
    let mut moved = 0;
    loop {
        let task = FROZEN.steal();
        if task.is_null() { return moved; }
        let home = match unsafe { (*task).home.load(A) } {
            u32::MAX => crate::smp::home_core(unsafe { (*task).context.pd_id }),
            core => core,
        };
        let queue = &SCHEDULERS[home as usize].runqueue;
        if queue.try_push(task).is_err() {
            while FROZEN.try_push(task).is_err() && queue.try_push(task).is_err() { core::hint::spin_loop(); }
            return moved;
        }
        kick(home, crate::smp::WAKE_VECTOR);
        moved += 1;
    }
}
fn branch_barrier(sched: &Scheduler, next: u64) {
    let last = sched.last_domain.load(R);
    if last != next {
        sched.last_domain.store(next, R);
        if last != 0 && untrusted(last) { crate::hal::x86_64::ibpb(); }
    }
}

/// Called only by switch_to after its RSP pivot, before user PKRU restoration.
/// No context-to-Task cast is valid: Task's Rust layout is intentionally opaque.
#[no_mangle]
pub extern "C" fn scheduler_finish_switch() {
    let core = crate::core_local::CoreLocal::get().core_id;
    let sched = &SCHEDULERS[core as usize];
    let old = sched.pending_outgoing.swap(ptr::null_mut(), AR);
    let next = sched.current_task.load(A);
    unsafe {
        if !old.is_null() { crate::fpu::save(&mut *(*old).fpu); sched.fpu_loaded.store(ptr::null_mut(), L); }
        if !next.is_null() && sched.fpu_loaded.load(A) != next { crate::fpu::restore(&*(*next).fpu); sched.fpu_loaded.store(next, L); }
        if !next.is_null() { branch_barrier(sched, (*next).context.pd_id); note_switch(sched, &*next); }
        if old.is_null() { return; }
        let rsp: u64;
        core::arch::asm!("mov {}, rsp", out(reg) rsp, options(nostack, preserves_flags));
        let (top, frame) = ((*old).kstack_top, (*old).context.kstack_top);
        let bottom = top - (*old).kstack_bytes;
        assert!(rsp < bottom || rsp >= top, "OUTGOING_STACK_NOT_RELEASED");
        assert!(frame >= bottom && frame <= top - 168, "OUTGOING_FRAME_OUTSIDE_STACK");
        log_wake_event(2, old);
        assert!((*old).state.release_after_stack_switch(core), "OUTGOING_CUSTODY_MISMATCH");
        sched.admit(old, false, take_flag(&sched.sliced));
        if !take_flag(&sched.lean) { poll_paging_exit_notifications(); }
    }
}

/// Takes `current` off its core, whose saved frame is complete. An ended task is dropped
/// by the admission that follows; a program held for sleep goes to `FROZEN` there.
unsafe fn leave_dead_task(sched: &Scheduler, current: *mut Task) -> ! {
    assert!((*current).state.begin_switch_out(sched.core_id));
    assert!(sched.pending_outgoing.swap(current, AR).is_null());
    assert!(sched.current_task.compare_exchange(current, ptr::null_mut(), AR, A).is_ok());
    let stack = crate::core_local::CoreLocal::get().idle_stack;
    core::arch::asm!("mov rsp, {s}", "and rsp, -16", "call {i}", "ud2", s = in(reg) stack, i = sym idle_core, options(noreturn));
}

/// A core with no task: on its own stack, waiting for work.
pub extern "C" fn idle_core() -> ! {
    scheduler_finish_switch();
    crate::views::enter(0);
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    unsafe {
        let next = wait_for_local_resume_or_switch(&SCHEDULERS[core]);
        crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new((*next).kstack_top + 168));
        Scheduler::switch_to(ptr::null_mut(), next);
    }
    unreachable!("IDLE_CORE_RETURNED")
}

/// Preserves the attached owner until a real replacement exists or its pending
/// event can resume it locally. The caller has already saved the user frame.
/// IRQs are enabled only around HLT; every state/selection check runs with IF=0.
pub unsafe fn wait_for_local_resume_or_switch(sched: &Scheduler) -> *const TaskContext {
    let (mut polled, mut rechecks) = (false, 0u32);
    let polling = &sched.polling;
    loop {
        x86_64::instructions::interrupts::disable();
        polling.store(true, Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);
        let current = sched.current_task.load(A);
        if !current.is_null() && asleep((*current).context.pd_id) { polling.store(false, Ordering::SeqCst); leave_dead_task(sched, current); }
        if !current.is_null() && (*current).state.resume_attached(sched.core_id) {
            polling.store(false, Ordering::SeqCst);
            log_wake_event(3, current);
            crate::ipc::recv::deliver(current);
            sched.account_switch(Some((*current).context.pd_id as u32), (*current).deadline_us.load(R) != 0);
            return &(*current).context;
        }
        let waiting = !current.is_null() && ((*current).deliver.load(R) || (*current).ipc_v2.waiting());
        if !polled && waiting { sched.lean_next.store(true, R); }
        if let ScheduleDecision::Switch { next, .. } = sched.tick() { polling.store(false, Ordering::SeqCst); return next; }
        if !current.is_null() && (*current).state.snapshot().exited { polling.store(false, Ordering::SeqCst); leave_dead_task(sched, current); }
        sched.account_switch(None, false);
        if !polled && waiting { polled = true; poll_for_partner(sched, current); continue; }
        polling.store(false, Ordering::SeqCst);
        core::sync::atomic::fence(Ordering::SeqCst);
        if rechecks < 64 && ((!current.is_null() && (*current).state.snapshot().pending) || sched.has_queued()) { rechecks += 1; continue; }
        rechecks = 0;
        crate::hal::acpi::idle();
    }
}

/// Syscall 104 (`sex_pdx::sched`):
/// - op 1: puts the calling task in the deadline class with a period in microseconds
///   (`arg`, clamped), or takes it out with 0. Self-only.
/// - op 2: sets `PRIORITY_HINT_DOMAIN` to `arg` (or 0 to clear). Mechanism-only hint;
///   only interactive-class domains may set it.
pub fn sched_syscall(op: u64, arg: u64) -> u64 {
    let task = SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize].current_task.load(A);
    if task.is_null() { return u64::MAX; }
    match op {
        1 => { unsafe { (*task).deadline_us.store(deadline::clamp_period_us(arg), R) }; 0 }
        2 if INTERACTIVE_DOMAINS.contains(&unsafe { (*task).context.pd_id }) => { PRIORITY_HINT_DOMAIN.store(arg, R); 0 }
        _ => u64::MAX,
    }
}

/// How long a core waits for an answer before it halts: a halted core takes an
/// interrupt and a wake-up per call, which costs more than a service's answer.
const POLL_CYCLES: u64 = 100_000;
/// The task here waits in a call or reply (syscall 102/103) and this core has nothing
/// else: its partner usually answers within microseconds, so look for that first.
unsafe fn poll_for_partner(sched: &Scheduler, current: *mut Task) {
    let until = core::arch::x86_64::_rdtsc() + POLL_CYCLES;
    // Device and timer interrupts still arrive: they never switch a kernel frame.
    x86_64::instructions::interrupts::enable();
    while core::arch::x86_64::_rdtsc() < until && !(*current).state.snapshot().pending && !sched.has_queued() { core::hint::spin_loop(); }
    x86_64::instructions::interrupts::disable();
}
/// A call's partner waits in another core's handoff slot: a core looking for work
/// finds it without an interrupt; one running a task is asked to switch now
/// (`should_preempt`), not at its next tick or yield. A halted core wakes on it too.
fn kick(core: u32, vec: u8) {
    core::sync::atomic::fence(Ordering::SeqCst);
    if !SCHEDULERS[core as usize].polling.load(Ordering::SeqCst) { crate::apic::send_to_core(core, vec); }
}

/// Self-only inbox wait used by syscall 53. Publication performs a pending wake,
/// closing the empty-observation/park race without dequeuing the caller's data.
pub unsafe fn wait_for_message(regs_ptr: *const crate::interrupts::SyscallRegs) {
    x86_64::instructions::interrupts::disable();
    let core = crate::core_local::CoreLocal::get();
    let sched = &SCHEDULERS[core.core_id as usize];
    let cur = sched.current_task.load(A);
    if cur.is_null() || core.current_pd_ref().inbox.waiting() != 0 { return; }
    match (*cur).state.park(core.core_id) {
        ParkResult::WakeConsumed => return,
        ParkResult::Blocked => {
            (*cur).resume_observation_pending.store(true, L);
            log_wake_event(0, cur);
            if (*cur).deliver.load(R) { sched.lean_next.store(true, R); }
            yield_and_switch(regs_ptr);
        }
        ParkResult::Exited => yield_and_switch(regs_ptr),
        ParkResult::NotOwner => panic!("WAIT_WITHOUT_ATTACHED_OWNER"),
    }
}

pub unsafe fn park_current_unless(regs_ptr: *const crate::interrupts::SyscallRegs, ready: impl Fn() -> bool) {
    x86_64::instructions::interrupts::disable();
    let core = crate::core_local::CoreLocal::get();
    let sched = &SCHEDULERS[core.core_id as usize];
    let cur = sched.current_task.load(A);
    if cur.is_null() || ready() { return; }
    match (*cur).state.park(core.core_id) {
        ParkResult::WakeConsumed => {}
        ParkResult::Blocked => { (*cur).resume_observation_pending.store(true, L); sched.lean_next.store(true, R); yield_and_switch(regs_ptr); }
        ParkResult::Exited => yield_and_switch(regs_ptr),
        ParkResult::NotOwner => panic!("WAIT_WITHOUT_ATTACHED_OWNER"),
    }
}

/// Self-only, bounded timer wait on an existing BOOT-created main task. No
/// target argument or timer capability is created. Generic wake retains sole
/// task/stack custody, including when the deadline fires in kernel-mode HLT.
pub unsafe fn wait_for_message_ticks(regs_ptr:*const crate::interrupts::SyscallRegs,ticks:u64)->bool{
    x86_64::instructions::interrupts::disable();
    let core=crate::core_local::CoreLocal::get();
    let sched=&SCHEDULERS[core.core_id as usize];
    let task=sched.current_task.load(Ordering::Acquire);
    let record=crate::program_records::is_record((*task).context.pd_id);
    if record{if ticks==0||ticks>self_wait::MAX_TICKS{return false;}}
    else{if !SELF_WAIT_TASKS.contains(task)||ticks==0||ticks>self_wait::MAX_TICKS{return false;}}
    let pd=core.current_pd_ref();
    if pd.main_task.load(Ordering::Acquire)!=task{return false;}
    // Device interrupt bits end only this timed wait, which a driver uses while it has
    // a command outstanding; the untimed inbox wait (53) ignores them, so a bit nobody
    // takes can never turn an idle service into a spin.
    if pd.inbox.waiting()!=0||crate::device_irq::pending(pd.id){return true;}
    let now=crate::apic::sync_ticks();
    // A waker on another core may have cancelled just before this task armed its last
    // wait, then woken it. That deadline can only be stale: its owner is running here.
    (*task).wait_deadline.cancel();
    let Some(deadline)=(*task).wait_deadline.arm(now,ticks)else{return false;};
    EARLIEST_SELF_WAIT.fetch_min(deadline,Ordering::AcqRel);
    if record{crate::program_records::armed((*task).context.pd_id,deadline);}
    match (*task).state.park(core.core_id){
        ParkResult::WakeConsumed=>{(*task).wait_deadline.cancel();true},
        ParkResult::Blocked=>{
            (*task).resume_observation_pending.store(true,Ordering::Release);
            let n=TIMED_PARKS.fetch_add(1,Ordering::Relaxed)+1;
            let (log,own)=self_wait_sample(n,&TASK_PARKS,(*task).id);
            if log{serial_println!("[scheduler.self_wait.park] task={} ticks={} deadline={} count={} task_count={}",(*task).id,ticks,deadline,n,own);}
            yield_and_switch(regs_ptr)
        },
        ParkResult::Exited=>{(*task).wait_deadline.cancel();yield_and_switch(regs_ptr)},
        ParkResult::NotOwner=>{(*task).wait_deadline.cancel();panic!("TIMED_WAIT_WITHOUT_ATTACHED_OWNER")},
    }
}

/// Called for both user and kernel timer frames. BOOT inventory reads and
/// atomic wake/admission only: no domain registry lock or context-frame edit.
static EARLIEST_SELF_WAIT: AtomicU64 = AtomicU64::new(u64::MAX);
pub fn earliest_self_wait_deadline() -> u64 { EARLIEST_SELF_WAIT.load(Ordering::Acquire) }

pub fn poll_self_wait_deadlines(now:u64){
    if now < EARLIEST_SELF_WAIT.load(Ordering::Acquire) { return; }
    EARLIEST_SELF_WAIT.store(u64::MAX, Ordering::Release);
    let mut next_earliest = u64::MAX;
    SELF_WAIT_TASKS.visit(|task|unsafe{
        if let Some(deadline)=(*task).wait_deadline.take_due(now){
            let n=TIMER_WAKES.fetch_add(1,Ordering::Relaxed)+1;
            let (log,own)=self_wait_sample(n,&TASK_WAKES,(*task).id);
            if log{serial_println!("[scheduler.self_wait.expired] task={} deadline={} now={} count={} task_count={}",(*task).id,deadline,now,n,own);}
            // take_due already retired this deadline. Do not cancel a later
            // arm if another lane has meanwhile resumed and waited again.
            wake_owned_thread(task);
        } else if let Some(d) = (*task).wait_deadline.peek() {
            if d < next_earliest { next_earliest = d; }
        }
    });
    if next_earliest != u64::MAX { EARLIEST_SELF_WAIT.fetch_min(next_earliest, Ordering::AcqRel); }
}

/// A record's sleep ended or it was stopped. Waking a task that is not parked is
/// a no-op by the ownership rules, like any coalesced wake.
pub unsafe fn wake_record(task:*mut Task){(*task).wait_deadline.cancel();wake_owned_thread(task);}
pub unsafe fn wake_record_if_due(task:*mut Task,now:u64){if (*task).wait_deadline.take_due(now).is_some(){wake_owned_thread(task);}}

pub fn park_current_thread() {
    let cid = crate::core_local::CoreLocal::get().core_id;
    let cur = SCHEDULERS[cid as usize].current_task.load(A);
    if !cur.is_null() { unsafe { (*cur).state.park(cid); } }
}

/// `unpark_thread` for the server of a call just published. When the caller is
/// interactive and the server is a service (not an app or a record), the server is
/// admitted with the interactive class for this wake.
pub fn unpark_for_call(task_ptr: *mut Task) {
    if task_ptr.is_null() { return; }
    let sched = &SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize];
    let (caller, server) = (sched.current_task.load(A), unsafe { (*task_ptr).context.pd_id });
    let donate = !caller.is_null() && class_of(unsafe { (*caller).context.pd_id }) == CLASS_INTERACTIVE
        && class_of(server) != CLASS_INTERACTIVE && !crate::program_records::is_record(server)
        && sex_pdx::app_catalog::by_target(server as u32).is_none();
    if donate { sched.donating.store(true, R); DONATIONS.fetch_add(1, R); }
    unpark_thread(task_ptr);
    if donate { sched.donating.store(false, R); }
}
pub static DONATIONS: AtomicU64 = AtomicU64::new(0);
pub fn unpark_thread(task_ptr: *mut Task) {
    if task_ptr.is_null() { return; }
    unsafe { (*task_ptr).wait_deadline.cancel(); }
    wake_owned_thread(task_ptr);
}
fn wake_owned_thread(task_ptr:*mut Task){
    let woke = unsafe { (*task_ptr).state.wake() };
    let here = crate::core_local::CoreLocal::get().core_id;
    if woke == WakeResult::Recorded {
        let seen = unsafe { (*task_ptr).state.snapshot() };
        if let (true, Some(owner)) = (seen.blocked, seen.owner_core) {
            if owner != here { kick(owner, crate::smp::WAKE_VECTOR); REMOTE_RESUMES.fetch_add(1, R); }
        }
    }
    if woke == WakeResult::NeedsAdmission {
        if SCHEDULERS[here as usize].admit_task(task_ptr) == Admission::Published {
            log_wake_event(1, task_ptr);
        }
    }
}

/// # Safety
/// A capability-authorized pager has committed the exact pending mapping and
/// retired its unique fault token. This operation never edits the saved frame.
pub unsafe fn resume_resolved_fault(task: *mut Task) -> bool {
    if task.is_null() { return false; }
    (*task).resume_observation_pending.store(true, L);
    if !(*task).state.complete_fault() { return false; }
    SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize].admit_task(task);
    true
}

/// Called once from the actual BOOT capability-construction path, including
/// reserved/dormant main tasks. No runtime registration or lookup from callers.
pub fn seal_self_wait_inventory(){
    assert_eq!(crate::ipc::BOOT_PHASE.load(Ordering::Acquire),crate::ipc::BootPhase::RegistryBuild as u8,"SELF_WAIT_REGISTRATION_AFTER_BOOT");
    let mut count=0;
    for id in 1..crate::ipc::MAX_DOMAINS as u32{
        if let Some(pd)=crate::ipc::DOMAIN_REGISTRY.get(id){
            if id>=crate::program_records::BASE{continue;}
            let task=pd.main_task.load(Ordering::Acquire);if task.is_null(){continue;}
            assert!(SELF_WAIT_TASKS.register(count,task),"BOOT_SELF_WAIT_INVENTORY");count+=1;
        }
    }
    assert!(SELF_WAIT_TASKS.seal(),"BOOT_SELF_WAIT_SEAL");
    serial_println!("[boot.self_wait.sealed] tasks={} capacity={} max_ticks={} runtime_registration=0",count,self_wait::BOOT_MAIN_CAPACITY,self_wait::MAX_TICKS);
}

pub fn bootstrap_enqueue_all_domains() -> usize {
    serial_println!("scheduler.bootstrap_enqueue.begin");
    let (sched, mut count) = (&SCHEDULERS[0], 0usize);
    for pd_id in 0..crate::program_records::BASE {
        let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(pd_id) else { continue };
        let t = pd.main_task.load(A);
        if t.is_null() || !sched.activate_task(t) { continue; }
        count += 1;
        unsafe {
            let (id, rip, rsp) = ((*t).id, (*t).context.rip, (*t).context.rsp);
            serial_println!("scheduler.enqueue pd_id={} task={:#x}", pd.id, t as u64);
            serial_println!("task.created id={} pd_id={} rip={:#x} rsp={:#x}", id, pd_id, rip, rsp);
        }
    }
    serial_println!("scheduler.bootstrap_enqueue.done count={}", count);
    count
}

pub fn log_first_scheduled_pd(pd_id: u64) {
    if FIRST_SCHEDULE_LOGGED.compare_exchange(0, 1, AR, A).is_ok() { serial_println!("first scheduled pd_id={}", pd_id); }
}

/// Cooperative yield + context switch for runtime reachability proof.
/// Saves current PD context from syscall stack, picks next runnable PD,
/// and switches to it. Never returns to caller.
/// Terminate only the currently attached task; no target ID or foreign authority.
/// The existing yield path saves its complete frame and releases stack custody.
pub unsafe fn finish_current_task(regs_ptr: *const crate::interrupts::SyscallRegs) -> ! {
    x86_64::instructions::interrupts::disable();
    let core = crate::core_local::CoreLocal::get();
    let task = SCHEDULERS[core.core_id as usize].current_task.load(A);
    assert!(!task.is_null(), "TASK_FINISH_WITHOUT_TASK");
    (*task).wait_deadline.cancel();
    (*task).state.exit();
    purge_handoff_for_task(task);
    crate::ipc_v2::syscall::teardown_task(task, sex_pdx::endpoint::E_CLOSED);
    if (*regs_ptr).rdi != 0 { crate::program_workers::faulted(task); }
    if !crate::program_records::is_record((*task).context.pd_id) {
        serial_println!("[task.finish] pd={} task={} reason={} terminal=1", core.current_pd(), (*task).id, (*regs_ptr).rdi);
    }
    poll_paging_exit_notifications();
    yield_and_switch(regs_ptr)
}

/// How many domains actually run close together, which is how many hardware
/// keys they would want at once. Measurement only: decides nothing.
static ACTIVE_WINDOW_MASK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SECOND_MASK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WINDOW_START: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SECOND_START: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WINDOW_PEAK: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SWITCHES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LOG_BUDGET: AtomicU64 = AtomicU64::new(600);
fn tick_elapsed(start: &AtomicU64, now: u64, period: u64) -> bool {
    let s = start.load(R);
    now.saturating_sub(s) >= period && start.compare_exchange(s, now, R, R).is_ok()
}
fn note_dispatch(pd: u64) {
    if ACTIVE_LOG_BUDGET.load(R) == 0 { return; }
    let bit = 1u64 << (pd & 63);
    for m in [&ACTIVE_WINDOW_MASK, &ACTIVE_SECOND_MASK] {
        if m.load(R) & bit == 0 { m.fetch_or(bit, R); }
    }
    let now = crate::interrupts::TICKS.load(R);
    if tick_elapsed(&ACTIVE_WINDOW_START, now, 10) {
        ACTIVE_WINDOW_PEAK.fetch_max(ACTIVE_WINDOW_MASK.swap(0, R).count_ones() as u64, R);
    }
    if tick_elapsed(&ACTIVE_SECOND_START, now, 1000) && take_budget(&ACTIVE_LOG_BUDGET) {
        let (mask, peak) = (ACTIVE_SECOND_MASK.swap(0, R), ACTIVE_WINDOW_PEAK.swap(0, R));
        let tot: u64 = online_schedulers().iter().map(|s| s.switch_at.load(R)).sum();
        let sw = tot.saturating_sub(ACTIVE_SWITCHES.swap(tot, R));
        serial_println!("[sched.active] tick={} second_distinct={} window_peak={} switches={} domains={:#x}", now, mask.count_ones(), peak, sw, mask);
    }
}

pub unsafe fn yield_and_switch(regs_ptr: *const crate::interrupts::SyscallRegs) -> ! {
    x86_64::instructions::interrupts::disable();
    let core_id = crate::core_local::CoreLocal::get().core_id as usize;
    let sched = &SCHEDULERS[core_id];
    let current = sched.current_task.load(Ordering::Acquire);
    if !current.is_null() {
        let ctx = &mut (*current).context;
        // LAYOUT DEPENDENCY: base = regs_ptr - 56 = rbp in syscall_entry's frame.
        // f[0..6] = r15..rbp, f[6] = pkru, f[7..16] = SyscallRegs (rax,rdi,rsi,rdx,r10,r8,r9,rcx,r11),
        // f[16] = user RSP (base+128). SS is 0x23, CS is 0x2B.
        let f = *((regs_ptr as u64).wrapping_sub(56u64) as *const [u64; 17]);
        let (rax, rip, rfl, rsp) = (f[7], f[14], f[15], f[16]);
        // (*current).kstack_top = fixed alloc top (not ctx.kstack_top which drifts).
        let ksp_base = (*current).kstack_top.wrapping_sub(168);
        let p = ksp_base as *mut u64;
        *(p as *mut [u64; 8]) = [rax, f[4], rip, f[10], f[5], f[9], f[8], f[12]];
        *(p.add(8) as *mut [u64; 8]) = [f[13], f[11], rfl, f[3], f[2], f[1], f[0], 0];
        *(p.add(16) as *mut [u64; 5]) = [rip, 0x2B, rfl, rsp, 0x23];
        let c = ctx as *mut TaskContext as *mut u64;
        *(c as *mut [u64; 8]) = [f[0], f[1], f[2], f[3], rfl, f[11], f[13], f[12]];
        *(c.add(8) as *mut [u64; 9]) = [f[8], f[9], f[5], f[10], rip, f[4], rax, 0, f[6]];
        *(c.add(18) as *mut [u64; 5]) = [rip, 0x2B, rfl, rsp, 0x23];
        ctx.kstack_top = ksp_base;
        let yield_n = SCHED_YIELD_SAVED_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if yield_n <= 4 {
            serial_println!("scheduler.yield_and_switch.saved pd_id={}", ctx.pd_id);
        } else if yield_n & (yield_n - 1) == 0 {
            serial_println!("[perf.noise.summary] name=scheduler.yield count={} suppressed={}", yield_n, yield_n - 4);
        }
    }
    let next = match sched.tick() {
        ScheduleDecision::Switch { next, .. } => next,
        ScheduleDecision::NoRunnable => wait_for_local_resume_or_switch(sched),
    };
    let kstack_top = (*next).kstack_top;
    // SCHEDULER_TICK_PD8_PF_FLAKE_V1: `next` is *const TaskContext, so kstack_top
    // is the saved-frame BASE (rax slot). RSP0 must be the frame TOP (+168).
    crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new(kstack_top + 168));
    static FIX_MARKER: AtomicBool = AtomicBool::new(false);
    if !FIX_MARKER.load(R) && !FIX_MARKER.swap(true, R) { serial_println!("[scheduler.pd8.flake.fix.ok] reason=yield_rsp0_frame_base_ratchet"); }
    Scheduler::switch_to(ptr::null_mut(), next);
}
