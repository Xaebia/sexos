use core::sync::atomic::{AtomicBool, AtomicU32, Ordering, AtomicPtr, AtomicU64};
use crate::capability::ProtectionDomain;
use crate::serial_println;
use core::ptr;

/// The execution state of a vThread (Task).
pub type TaskContext = sched_policy::TaskContext<ProtectionDomain>;

const _: () = assert!(core::mem::offset_of!(TaskContext, kstack_top) == 0xC0);
const _: () = assert!(core::mem::offset_of!(TaskContext, fs_base) == 0xC8);
const _: () = assert!(core::mem::offset_of!(TaskContext, gate_aux) == 0xD0);



pub use sex_kernel_rules::task_ownership;
pub use sex_kernel_rules::fault_transaction;
#[path = "task_exit.rs"]
pub mod task_exit;
pub use sex_kernel_rules::self_wait;
pub use sex_kernel_rules::scheduler_deadline as deadline;
pub use sex_kernel_rules::sched_policy;
#[path = "scheduler_pair.rs"]
pub mod pair;
pub use pair::wake_answer;
// Main-task addresses are registered once by BOOT, never from a syscall.
static SELF_WAIT_TASKS:self_wait::BootInventory<Task,{self_wait::BOOT_MAIN_CAPACITY}>=self_wait::BootInventory::new();
// Per-task sampling: each BOOT task (id < 64) logs its first PER_TASK_LOG_FIRST
// parks and expiries, then its powers of two, besides the global samples. A busy
// neighbour can no longer crowd one task's records out of the log.
static TIMED_PARK_SAMPLER: sched_policy::TaskEventSampler<64> = sched_policy::TaskEventSampler::new();
static TIMER_WAKE_SAMPLER: sched_policy::TaskEventSampler<64> = sched_policy::TaskEventSampler::new();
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
    fpu: alloc::boxed::Box<crate::fpu::FpuState>,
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
fn fresh_fpu() -> alloc::boxed::Box<crate::fpu::FpuState> {
    let mut b = alloc::boxed::Box::<crate::fpu::FpuState>::new_uninit();
    unsafe { ptr::copy_nonoverlapping(&FPU_INIT, b.as_mut_ptr(), 1); b.assume_init() }
}
static GUARDED_STACKS: AtomicU32 = AtomicU32::new(0);
/// A zeroed kernel stack (never freed) with an unmapped page below it: an overflow
/// faults into the double-fault IST instead of writing over its heap neighbour.
/// Returns the top. The guard is skipped where the heap is not mapped by 4 KiB leaves.
fn guarded_kernel_stack(bytes: usize) -> u64 {
    let layout = core::alloc::Layout::from_size_align(bytes + 4096, 4096).expect("KSTACK_LAYOUT");
    let base = unsafe { alloc::alloc::alloc_zeroed(layout) } as u64;
    assert!(base != 0, "KSTACK_OUT_OF_MEMORY");
    if let Some(leaf) = crate::boot_memory::existing_leaf_address(base) {
        unsafe { ptr::write_volatile(leaf as *mut u64, ptr::read_volatile(leaf as *const u64) & !1); }
        x86_64::instructions::tlb::flush(x86_64::VirtAddr::new(base));
        if GUARDED_STACKS.fetch_add(1, Ordering::Relaxed) == 0 { serial_println!("[kstack.guard] first={:#x} bytes={}", base, bytes); }
    }
    base + 4096 + bytes as u64
}

impl Task {
    pub fn new(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, is_user: bool) -> Self {
        Self::with_kernel_stack(id, entry_point, stack_top, pd, is_user, 65536)
    }

    pub fn with_kernel_stack(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, is_user: bool, kstack_bytes: usize) -> Self {
        let selectors = crate::gdt::get_selectors();
        let segs = sched_policy::initial_selectors(is_user, selectors.kernel_cs.0 as u64, selectors.kernel_ss.0 as u64);
        Self::on_stack(id, entry_point, stack_top, pd, segs, guarded_kernel_stack(kstack_bytes), kstack_bytes, fresh_fpu())
    }

    /// The one place a task's state is made: a new task, and every new run of a dead one
    /// (`rearm`), which keeps only its kernel stack and FPU block. A field added to `Task`
    /// is therefore reset on a restart without anyone remembering to (K2d).
    fn on_stack(id: u32, entry_point: u64, stack_top: u64, pd: &ProtectionDomain, (cs, ss, rflags): (u64, u64, u64),
                kstack_alloc_top: u64, kstack_bytes: usize, fpu: alloc::boxed::Box<crate::fpu::FpuState>) -> Self {
        let pkru = pd.current_pkru_mask.load(Ordering::SeqCst);
        // Pre-seed kstack with IRETQ frame + Dummy Error + GPR zeros.
        // Layout low→high: [r15=0..rax=0][dummy=0][RIP][CS][RFLAGS][RSP][SS]
        let frame = sched_policy::forge_initial_frame(entry_point, stack_top, cs, ss, rflags);
        let forged_ksp = kstack_alloc_top - sched_policy::SAVED_FRAME_BYTES;
        unsafe { ptr::copy_nonoverlapping(frame.as_ptr(), forged_ksp as *mut u64, frame.len()); }

        let context = TaskContext::new_initial(
            entry_point, stack_top, (cs, ss, rflags), pkru as u64, pd.id as u64, pd as *const _, forged_ksp,
        );

        Self {
            id,
            context,
            state: TaskOwnership::new(),
            fault: fault_transaction::FaultSlot::new(),
            kstack_top: kstack_alloc_top,  // initial alloc top (for TSS RSP0)
            kstack_bytes: kstack_bytes as u64,
            ext_init: None,
            resume_observation_pending: AtomicBool::new(false),
            wait_deadline:self_wait::Deadline::new(),
            fpu,
            home: AtomicU32::new(u32::MAX),
            woken_at: AtomicU64::new(0),
            deliver: AtomicBool::new(false),
            ipc_v2: crate::ipc_v2::syscall::TaskIpc::new(),
            deadline_us: AtomicU64::new(deadline::default_period_us(pd.id as u64)),
        }
    }
}

impl Task {
    /// A dead task's control block and kernel stack start one new run. Only for a
    /// task proven Dead with no owning core: nothing else can hold it running.
    pub fn rearm(&mut self, id: u32, entry: u64, stack_top: u64, pd: &ProtectionDomain) {
        // Enter as if called: RSP = 8 mod 16, which code built with SSE assumes when it
        // keeps 16-byte values on the stack. Idempotent, so a top read back from a
        // context gives the same entry RSP.
        let stack_top = sched_policy::align_entry_stack(stack_top);
        let pd_ptr = self.context.pd_ptr;
        // Detach any IPC v2 wait queues or unanswered reply cap held by the dead run
        // before resetting Task fields so no client hangs and no stale pointer remains.
        crate::ipc_v2::syscall::teardown_task(self as *mut Task, sex_pdx::endpoint::E_RESTARTED);
        // Every field comes from the constructor; only the kernel stack, the FPU block
        // (reset below) and the first-run argument carry over.
        unsafe {
            let old = ptr::read(self);
            let Task { kstack_top, kstack_bytes, fpu, ext_init, .. } = old;
            let mut fresh = Task::on_stack(id, entry, stack_top, pd, (0x2B, 0x23, 0x202), kstack_top, kstack_bytes as usize, fpu);
            fresh.context.pd_ptr = pd_ptr;
            fresh.ext_init = ext_init;
            ptr::write(self, fresh);
        }
        // A new run starts with fresh registers, never the last run's.
        unsafe { ptr::copy_nonoverlapping(&FPU_INIT, &mut *self.fpu, 1); }
        let me = self as *mut Task;
        FPU_LOADED.clear_task(me);
        // A core's handoff slot still naming the last run lives outside the task: with
        // custody reset, a stale slot would run this task's kernel stack a second time
        // (the soak's ret-to-0 after a service restart).
        let purged = purge_handoff_for_task(me);
        if purged != 0 { serial_println!("[task.rearm.purged] task={} handoffs={}", id, purged); }
    }
}

/// Removes any stale handoff slot across all cores pointing to `task`.
/// If `task` was still `Queued` with `EXITED`, retires its token to `Dead`
/// so custody never wedges. Returns how many handoff slots were cleared.
pub fn purge_handoff_for_task(task: *mut Task) -> usize {
    if task.is_null() { return 0; }
    let mut purged = 0;
    for sched in SCHEDULERS.iter() {
        if sched.queues.clear_handoff_if_eq(task) {
            purged += 1;
            if sched_policy::needs_exited_token_retire(unsafe { (*task).state.snapshot() }) {
                let _ = unsafe { (*task).state.begin_dispatch(sched.core_id) };
            }
        }
    }
    purged
}

/// Removes any stale handoff slot across all cores pointing to any task belonging
/// to protection domain `pd_id`. Returns how many handoff slots were cleared.
pub fn purge_handoff_for_pd(pd_id: u32) -> usize {
    if pd_id == 0 { return 0; }
    let mut purged = 0;
    for sched in SCHEDULERS.iter() {
        if let Some(task) = sched.queues.clear_handoff_if(|t| {
            sched_policy::is_in_heap(t as usize, crate::HEAP_START, crate::HEAP_SIZE)
                && unsafe { (*t).context.pd_id } == pd_id as u64
        }) {
            purged += 1;
            if sched_policy::needs_exited_token_retire(unsafe { (*task).state.snapshot() }) {
                let _ = unsafe { (*task).state.begin_dispatch(sched.core_id) };
            }
        }
    }
    purged
}

/// For a kernel fault report: this core's current task (id, custody snapshot) and the
/// outgoing task a switch has not yet finished with.
pub fn fault_report(core: usize) -> (u32, Option<task_ownership::Snapshot>, *mut Task, *mut Task) {
    let sched = &SCHEDULERS[core];
    let (cur, out) = (sched.current_task.load(Ordering::Acquire), sched.pending_outgoing.load(Ordering::Acquire));
    if cur.is_null() { return (0, None, cur, out); }
    unsafe { ((*cur).id, Some((*cur).state.snapshot()), cur, out) }
}
/// Per core, the last 16 switches: task, saved frame, and that frame's rip and cs<<32|rflags.
static SWITCH_HISTORY: sched_policy::SwitchHistory<128, 16> = sched_policy::SwitchHistory::new();
unsafe fn note_switch(core: usize, next: &Task) {
    let f = next.context.kstack_top as *const u64;
    if f.is_null() { return; }
    let [rip, cs, flags] = [*f.add(16), *f.add(17), *f.add(18)];
    if !SWITCH_HISTORY.record(core, next.id as u64, f as u64, rip, cs, flags) {
        print_switches(core);
        panic!("SWITCH_TO_NULL_RIP task={} frame={:p}", next.id, f);
    }
}
/// The core's recent switches, oldest first, for a kernel fault report.
pub fn print_switches(core: usize) {
    SWITCH_HISTORY.for_each_recent(core, |r| { serial_println!("KERNEL SWITCH: core={} {}", core, r); });
}

/// Per core: the task whose x87/SSE registers are in the core right now, if any.
/// Saving the outgoing task clears it; loading the incoming one sets it.
static FPU_LOADED: sched_policy::FpuLoadedTracker<Task, 128> = sched_policy::FpuLoadedTracker::new();

pub const QUEUE_SIZE: usize = sched_policy::QUEUE_SIZE;
// Host-tested independently of the privileged context-switch assembly.
pub use sex_kernel_rules::scheduler_queue;
pub type WorkStealingQueue = scheduler_queue::BoundedQueue<Task, QUEUE_SIZE>;
/// Latency classes. Interactive tasks (input, display, the desktop) run ahead of
/// everything else queued on their core, so a key press or a frame never waits behind
/// disk work or a busy program. A streak limit keeps them from starving the rest.
pub use sched_policy::{CLASS_INTERACTIVE, CLASS_NORMAL};
/// Mechanism-only priority hint: one domain nominated by an interactive domain (e.g.
/// silk-shell's focused window) receives interactive class, bounded by URGENT_STREAK.
static PRIORITY_POLICY: sched_policy::PriorityClassPolicy = sched_policy::PriorityClassPolicy::new();
pub fn class_of(pd: u64) -> usize { PRIORITY_POLICY.class_of(pd) }
pub type UrgentQueue = scheduler_queue::BoundedQueue<Task, { sched_policy::URGENT_QUEUE_SIZE }>;
/// Wake-to-run latency per class: wakes, total and worst TSC cycles, and a histogram
/// by powers of two from 1024 cycles (bucket i holds waits below 1024 << i).
static LATENCY_TRACKER: sched_policy::LatencyTracker<{ sched_policy::LATENCY_BUCKETS }> =
    sched_policy::LatencyTracker::new();
fn note_latency(task: &Task) {
    let woken = task.woken_at.swap(0, Ordering::Relaxed);
    if woken == 0 { return; }
    let cycles = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(woken);
    LATENCY_TRACKER.record(class_of(task.context.pd_id), cycles);
}
/// Logs the latency counters; the timekeeper calls it every couple of seconds.
pub fn report_latency() {
    let donated = DONATIONS.load(Ordering::Relaxed);
    if donated != 0 { serial_println!("[sched.donation] wakes={}", donated); }
    for class in [CLASS_INTERACTIVE, CLASS_NORMAL] {
        let Some(s) = LATENCY_TRACKER.snapshot(class) else { continue };
        serial_println!("[sched.latency] class={} wakes={} avg_cycles={} max_cycles={} preemptions={} hist={:?}",
            ["interactive", "normal"][class], s.wakes, s.avg_cycles, s.max_cycles, PREEMPTIONS.load(Ordering::Relaxed), s.hist);
    }
}

pub struct Scheduler {
    /// Per-core runqueue, urgent queue, partner handoff slot, deadline set, and streak state.
    pub queues: sched_policy::CoreQueues<Task, QUEUE_SIZE, { sched_policy::URGENT_QUEUE_SIZE }>,
    pub current_task: AtomicPtr<Task>,
    pending_outgoing: AtomicPtr<Task>,
    ran_task: sched_policy::OnceFlag,
    pub core_id: u32,
}
pub static HANDOFFS: AtomicU64 = AtomicU64::new(0);
/// Normal tasks that gave way early to a woken interactive one.
pub static PREEMPTIONS: AtomicU64 = AtomicU64::new(0);
/// Wakes that had to reach a parked task's own core.
pub static REMOTE_RESUMES: AtomicU64 = AtomicU64::new(0);

// PERF_LOG_NOISE_ABLATION_V1: first 4 per-event lines, then power-of-two summaries.
static LOG_BUDGETS: sched_policy::SchedulerLogBudgets = sched_policy::SchedulerLogBudgets::new();

impl Scheduler {
    pub const fn new(core_id: u32) -> Self {
        Self {
            queues: sched_policy::CoreQueues::new(),
            current_task: AtomicPtr::new(ptr::null_mut()),
            pending_outgoing: AtomicPtr::new(ptr::null_mut()),
            ran_task: sched_policy::OnceFlag::new(),
            core_id,
        }
    }

    pub fn tick(&self) -> ScheduleDecision {
        // A call's partner runs at once: housekeeping waits for an ordinary turn, at most
        // HANDOFF_STREAK switches away (and core 0's timer polls every tick anyway).
        let lean = self.queues.begin_tick_lean();
        if !lean { poll_paging_exit_notifications(); }
        if LOG_BUDGETS.tick_enter.try_consume() {
            serial_println!(
                "scheduler.tick.enter core={} phase={} rq_depth={}",
                self.core_id,
                unsafe { crate::ipc::BOOT_CONTROLLER.phase() as u8 },
                self.queues.runqueue_depth()
            );
        }
        // Enforce hard execution gate
        assert!(
            unsafe { crate::ipc::BOOT_CONTROLLER.phase() as u8 } >= crate::ipc::BootPhase::SchedulerRunning as u8,
            "SCHEDULER_RUNNING_VIOLATION"
        );

        // Boot Strap Gate
        assert!(
            crate::core_local::INITIALIZED.load(Ordering::Acquire) == true,
            "SCHEDULER_BOOTSTRAP_VIOLATION"
        );

        // Retained Detached custody survives Full/Contended admission. Scan a
        // bounded slice of the existing task inventory; Constructed never enters.
        if !lean { self.retry_admission(); }
        // Deadline work first while it is within its share of this core, else last.
        let first = self.queues.pick_candidate(|| self.take_handoff());
        let first = if first.is_null() { self.attempt_steal() } else { first };
        // SCHEDULER_TICK_PD8_PF_FLAKE_V1: reject corrupt steal results before
        // they reach set_pd/switch_to. A clobbered Task (heap overwrite of a
        // live Task struct) or a stale/garbage queue slot shows up as an
        // out-of-heap pointer, a NULL context.pd_ptr, or an absurd pd_id.
        // Drain-and-retry rather than give up: a corrupt entry can sit AHEAD
        // of runnable tasks in the queue, and callers like yield_and_switch
        // park permanently on a None result (timer ticks skip kernel mode),
        // so returning None with runnable tasks still queued deadlocks
        // userland. Bounded by QUEUE_SIZE so a fully-corrupt queue cannot
        // spin forever. The marker payload identifies the injection path
        // (out_of_heap = queue slot corruption; corrupt_task = overwrite of
        // Task memory itself).
        let (next_task, exhausted) = sched_policy::select_candidate_bounded(
            first,
            QUEUE_SIZE,
            || {
                let t = self.queues.take_queued();
                if t.is_null() { self.attempt_steal() } else { t }
            },
            |cand| {
                let addr = cand as usize;
                if !sched_policy::is_in_heap(addr, crate::HEAP_START, crate::HEAP_SIZE) {
                    serial_println!("[sched.steal.reject] ptr={:#x} reason=out_of_heap", addr as u64);
                    return sched_policy::CandidateVerdict::Reject;
                }
                // Stale/duplicate or exited token cannot grant execution custody.
                if !unsafe { (*cand).state.begin_dispatch(self.core_id) } {
                    return sched_policy::CandidateVerdict::Reject;
                }
                let pd_ptr = unsafe { (*cand).context.pd_ptr };
                let pd_id = unsafe { (*cand).context.pd_id };
                if !sched_policy::is_valid_pd_ref(pd_ptr.is_null(), pd_id, crate::ipc::MAX_DOMAINS) {
                    serial_println!("[sched.steal.reject] ptr={:#x} pd_ptr={:#x} pd_id={} reason=corrupt_task", addr as u64, pd_ptr as u64, pd_id);
                    unsafe { (*cand).state.exit(); (*cand).state.cancel_dispatch(self.core_id); }
                    return sched_policy::CandidateVerdict::Reject;
                }
                // An exit before attachment consumes this token to Dead.
                if unsafe { (*cand).state.attach(self.core_id) } {
                    sched_policy::CandidateVerdict::Accept
                } else {
                    sched_policy::CandidateVerdict::Reject
                }
            },
        );
        if let Some(rejects) = exhausted {
            serial_println!("[sched.steal.reject.exhausted] rejects={}", rejects);
        }
        // Phase 1: explicit NoRunnable.
        // Do not touch current_task/current_pd until a real next task exists.
        if next_task.is_null() {
            if LOG_BUDGETS.no_runnable.try_consume() {
                let current = self.current_task.load(Ordering::Acquire);
                let phase = unsafe { crate::ipc::BOOT_CONTROLLER.phase() as u8 };
                if current.is_null() {
                    serial_println!("sched.no_runnable.idle core={} phase={} runqueue_empty=true", self.core_id, phase);
                } else {
                    serial_println!("sched.no_runnable.preserve core={} phase={} runqueue_empty=true task={:#x}", self.core_id, phase, current as u64);
                }
            }
            return ScheduleDecision::NoRunnable;
        }

        note_latency(unsafe { &*next_task });
        crate::cpu_account::switch(self.core_id, Some(unsafe { (*next_task).context.pd_id as u32 }));
        self.queues.budget.switched(crate::interrupts::TICKS.load(Ordering::Relaxed), unsafe { core::arch::x86_64::_rdtsc() },
            unsafe { (*next_task).deadline_us.load(Ordering::Relaxed) } != 0);
        // A concrete next task has exclusive dispatch custody. Outgoing custody
        // remains SwitchingOut until the assembly's post-stack-release callback.
        let old_task = self.current_task.load(Ordering::Acquire);
        if !old_task.is_null() {
            assert!(unsafe { (*old_task).state.begin_switch_out(self.core_id) });
            assert!(self.pending_outgoing.swap(old_task, Ordering::AcqRel).is_null());
        }
        let replaced = self.current_task.swap(next_task, Ordering::AcqRel);
        assert_eq!(replaced, old_task);

        unsafe {
            if LOG_BUDGETS.task_lifecycle.try_consume() {
                serial_println!(
                    "task.running id={} pd_id={} rip={:#x} rsp={:#x}",
                    (*next_task).id, (*next_task).context.pd_id, (*next_task).context.rip, (*next_task).context.rsp
                );
            }
            let core = crate::core_local::CoreLocal::get();
            let next_pd_ptr = (*next_task).context.pd_ptr as *mut crate::capability::ProtectionDomain;

            // Enforce strict atomic ordering: bind -> wrpkru -> switch_to
            crate::program_records::before_dispatch((*next_task).context.pd_id);
            crate::program_tenancy::before_dispatch((*next_task).context.pd_id);
            if self.ran_task.trigger() {
                serial_println!("[smp.core.first_task] core={} pd={} tsc={}", self.core_id, (*next_task).context.pd_id, core::arch::x86_64::_rdtsc());
            }
            core.set_pd(next_pd_ptr);
            note_dispatch((*next_task).context.pd_id);
            crate::ipc::recv::deliver(next_task);
        }

        if LOG_BUDGETS.pick_next.try_consume() {
            serial_println!("scheduler.pick_next pd_id={}", unsafe { (*next_task).context.pd_id });
        }

        // No outgoing pointer is published here: handlers still need to save
        // its context, and this core is still executing on its kernel stack.

        let old_ctx = if old_task.is_null() { ptr::null_mut() } else { unsafe { &mut (*old_task).context as *mut _ } };
        ScheduleDecision::Switch { old: old_ctx, next: unsafe { &(*next_task).context } }
    }

    /// The waiting partner's turn, unless partners have had too many in a row: then it
    /// joins the back of the queue like any wake. Dead, exited, unactivated, or
    /// restarting tasks are dropped here so a stale handoff pointer can never run.
    fn take_handoff(&self) -> *mut Task {
        let (task, counted) = self.queues.take_handoff_with(|task| {
            if !sched_policy::is_in_heap(task as usize, crate::HEAP_START, crate::HEAP_SIZE) {
                serial_println!("[sched.handoff.reject] ptr={:#x} reason=out_of_heap", task as u64);
                return sched_policy::HandoffCheck::Drop;
            }
            let state = unsafe { (*task).state.snapshot() };
            if sched_policy::handoff_is_stale(state) {
                if sched_policy::needs_exited_token_retire(state) {
                    let _ = unsafe { (*task).state.begin_dispatch(self.core_id) };
                }
                return sched_policy::HandoffCheck::Drop;
            }
            // A live task of a service being restarted holds a real run token: it waits in
            // the queue like any wake rather than skipping ahead, and is never dropped.
            if crate::service_restart::down(unsafe { (*task).context.pd_id as u32 }) {
                return sched_policy::HandoffCheck::ServiceDown;
            }
            sched_policy::HandoffCheck::Ready
        });
        if counted { HANDOFFS.fetch_add(1, Ordering::Relaxed); }
        task
    }

    /// The next wake this core causes is a handoff: see `handoff`.
    pub fn arm_handoff(&self, on: bool) { self.queues.arm_handoff(on); }

    pub fn admit_task(&self, task: *mut Task) -> Admission { self.admit(task, true, false) }

    /// `tick` for a task whose time ran out: an interactive one in the middle of real
    /// work (a repaint) keeps its class, so busy programs cannot stretch a frame.
    pub fn tick_sliced(&self) -> ScheduleDecision {
        self.queues.sliced.store(true, Ordering::Relaxed);
        let decision = self.tick();
        if matches!(decision, ScheduleDecision::NoRunnable) { self.queues.sliced.store(false, Ordering::Relaxed); }
        decision
    }

    /// `woken` is false for a task that was switched out still runnable. One that
    /// yielded waits in the normal queue whatever its class, so an interactive task that
    /// polls cannot keep the rest of its core from running. One whose time ran out
    /// (`sliced`) keeps its class for `SLICED_KEEP` turns.
    fn admit(&self, task: *mut Task, woken: bool, sliced: bool) -> Admission {
        if task.is_null() { return Admission::NotRunnable; }
        // A task's queue is decided by the task, not by the core that woke it.
        let pd_id = unsafe { (*task).context.pd_id };
        let home_core = sched_policy::resolve_home_core(
            unsafe { (*task).home.load(Ordering::Acquire) },
            crate::smp::home_core(pd_id),
        );
        let home = &SCHEDULERS[home_core as usize];
        // A call's partner runs next on its own core, this one or another: on another,
        // it takes that core's handoff slot and the core is asked to switch now.
        let handoff = self.queues.take_handoff_armed();
        let mut placement = sched_policy::AdmitPlacement::Normal;
        let period = unsafe { (*task).deadline_us.load(Ordering::Relaxed) };
        let service_down = crate::service_restart::down(pd_id as u32);
        let admitted = unsafe { (*task).state.try_admit(|| {
            let now = core::arch::x86_64::_rdtsc();
            // Wake latency counts real wakes, not a turn given up by yielding.
            if woken { (*task).woken_at.store(now, Ordering::Relaxed); }
            // A service woken by an interactive caller's request runs with the caller's
            // class for that wake (K3b donation): Shell's call to Files does not queue
            // behind a busy program on Files' core.
            let interactive = class_of(pd_id) == CLASS_INTERACTIVE
                || (woken && self.queues.donating.load(Ordering::Relaxed));
            home.queues.place_admitted(task, now, woken, sliced, period, handoff, service_down, interactive)
                .map(|p| { placement = p; })
        }) };
        // That core may be halted, and its next tick is up to a millisecond away.
        // An interactive wake asks a core running a normal task to switch now, this
        // core included: the interrupt arrives once it is back in user code.
        if admitted == Admission::Published && placement.needs_preempt(woken, home.running_normal(), home.queues.budget.running()) { crate::apic::send_to_core(home_core, crate::smp::PREEMPT_VECTOR); }
        else if admitted == Admission::Published && placement.is_partner() && home_core != self.core_id { preempt_for_partner(home_core); }
        else if admitted == Admission::Published && home_core != self.core_id { kick(home_core); }
        admitted
    }

    fn has_queued(&self) -> bool { self.queues.has_queued() }
    /// Tasks running or waiting to run here, for pair affinity's load check.
    fn load(&self) -> usize { self.queues.load(!self.current_task.load(Ordering::Relaxed).is_null()) }
    fn running_normal(&self) -> bool {
        let current = self.current_task.load(Ordering::Acquire);
        !current.is_null() && class_of(unsafe { (*current).context.pd_id }) == CLASS_NORMAL
    }
    /// An interactive task waits while a normal one runs.
    pub fn should_preempt(&self) -> bool { self.queues.should_preempt(self.running_normal()) }

    /// First admission is explicit; wake cannot activate unfinished trampolines.
    pub fn activate_task(&self, task: *mut Task) -> bool {
        if task.is_null() || unsafe { (*task).context.rip == 0 } { return false; }
        if !crate::app_resources::activation_permitted(unsafe{(*task).context.pd_id as u32}) {return false;}
        if !unsafe { (*task).state.activate() } { return false; }
        self.admit_task(task);
        true
    }

    fn retry_admission(&self) {
        // Runnable records can pass the queue's size, so they share the sweep.
        let limit = crate::program_records::BASE + crate::program_records::count();
        self.queues.for_each_retry_domain(limit, |id| {
            if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(id) {
                for task in [pd.main_task.load(Ordering::Acquire), pd.trampoline_task.load(Ordering::Acquire)] {
                    if !task.is_null() && unsafe { (*task).state.needs_admission() } { self.admit_task(task); }
                }
            }
        });
    }

    /// Tasks stay on their home core. Only one core may run records on their shared
    /// key, and a service moves only once it has been proven away from core 0.
    fn attempt_steal(&self) -> *mut Task { ptr::null_mut() }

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

pub static SCHEDULERS: [Scheduler; 128] = {
    let mut arr = [const { Scheduler::new(0) }; 128];
    let mut i = 0;
    while i < 128 { arr[i].core_id = i as u32; i += 1; }
    arr
};

static WAKE_EVENTS: sched_policy::WakeEventCounters = sched_policy::WakeEventCounters::new();

fn log_wake_event(kind: sched_policy::WakeEventKind, task: *mut Task) {
    if task.is_null() { return; }
    if let Some(n) = WAKE_EVENTS.record(kind) {
        serial_println!("[scheduler.ownership] event={} task={} count={}", kind.as_str(), unsafe { (*task).id }, n);
    }
}

/// A fresh syscall or user timer frame proves the parked task actually crossed
/// the restore/IRET boundary; a merely selected task is not reported resumed.
#[inline]
pub fn observe_user_entry() {
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    let task = SCHEDULERS[core].current_task.load(Ordering::Acquire);
    if !task.is_null() && sched_policy::take_if_set(unsafe { &(*task).resume_observation_pending }) {
        log_wake_event(sched_policy::WakeEventKind::UserResumed, task);
    }
}

// Opt-in QEMU branch exercise. The sealed build spec supplies this cfg; normal
// images contain no queue-retention or synthetic wake behavior. Only BSP is an
// active scheduling lane today. Queued tokens retained here remain exclusively
// held by this proof until restored, with their ownership phase unchanged.
#[cfg(scheduler_wake_proof)]
static WAKE_PROOF: sched_policy::WakeProofState<Task, QUEUE_SIZE> = sched_policy::WakeProofState::new();

#[cfg(scheduler_wake_proof)]
fn begin_last_runnable_proof(sched: &Scheduler, current: *mut Task) {
    let mut core_idx = 0usize;
    let drain_next = || loop {
        if core_idx >= SCHEDULERS.len() { return ptr::null_mut(); }
        let src = &SCHEDULERS[core_idx];
        let tok = src.queues.urgent.steal();
        let tok = if tok.is_null() { src.queues.runqueue.steal() } else { tok };
        if !tok.is_null() { return tok; }
        core_idx += 1;
    };
    if let Some(count) = WAKE_PROOF.begin(sched.core_id, current, drain_next, |token| {
        assert_eq!(unsafe { (*token).state.snapshot().phase }, task_ownership::Phase::Queued);
    }) {
        serial_println!("[scheduler.proof.last_runnable.begin] task={} held={} lane=bsp", unsafe { (*current).id }, count);
    }
}

#[cfg(not(scheduler_wake_proof))]
fn begin_last_runnable_proof(_sched: &Scheduler, _current: *mut Task) {}

/// Called only for a kernel timer frame. This supplies the real asynchronous
/// wake while the last runnable task sleeps on its retained kernel stack.
#[cfg(scheduler_wake_proof)]
pub fn proof_kernel_timer_wake() {
    let Some(task) = WAKE_PROOF.pending_wake_task() else { return };
    assert_eq!(crate::core_local::CoreLocal::get().core_id, 0, "PROOF_REQUIRES_BSP_LANE");
    assert_eq!(SCHEDULERS[0].current_task.load(Ordering::Acquire), task);
    let before = unsafe { (*task).state.snapshot() };
    assert!(before.phase == task_ownership::Phase::Attached && before.blocked && !before.fault_blocked);
    unpark_thread(task);
    assert_eq!(unsafe { (*task).state.snapshot().phase }, task_ownership::Phase::Attached);
    WAKE_PROOF.mark_woken();
    serial_println!("[scheduler.proof.last_runnable.timer_wake] task={}", unsafe { (*task).id });
}

#[cfg(not(scheduler_wake_proof))]
pub fn proof_kernel_timer_wake() {}

#[cfg(scheduler_wake_proof)]
fn finish_last_runnable_proof(current: *mut Task) {
    let Some(count) = WAKE_PROOF.finish(current, |token| {
        // Return the already-owned token; a second admission would be a bug.
        SCHEDULERS.iter().any(|sched| sched.queues.runqueue.try_push(token).is_ok())
    }) else { return };
    assert_eq!(SCHEDULERS[0].current_task.load(Ordering::Acquire), current);
    assert!(SCHEDULERS[0].pending_outgoing.load(Ordering::Acquire).is_null());
    let state = unsafe { (*current).state.snapshot() };
    assert!(state.phase == task_ownership::Phase::Attached && !state.blocked && !state.pending);
    serial_println!("[scheduler.proof.last_runnable.pass] task={} restored={} ownership=preserved", unsafe { (*current).id }, count);
}

#[cfg(not(scheduler_wake_proof))]
fn finish_last_runnable_proof(_current: *mut Task) {}

static BRANCH_BARRIER: sched_policy::BranchBarrierTracker<{ task_ownership::MAX_CORES as usize }> =
    sched_policy::BranchBarrierTracker::new();
/// Whether a domain runs code the system does not vouch for: a program row, a
/// program record or the browser (web content, JIT).
fn untrusted(pd: u64) -> bool {
    use sex_pdx::app_catalog::{by_target, App};
    crate::program_records::is_record(pd)
        || u32::try_from(pd).ok().and_then(by_target).is_some_and(|row| matches!(row.app, App::Program | App::Browser))
}
/// Spectre v2 between domains (audit S14): eIBRS/AutoIBRS keep user branch training
/// out of the kernel, not out of the next user domain. When a core leaves an
/// untrusted domain for a different one, flush branch predictions first.
fn branch_barrier(core: u32, next: u64) {
    if BRANCH_BARRIER.should_flush(core, next, untrusted) { crate::hal::x86_64::ibpb(); }
}

/// Called only by switch_to after its RSP pivot, before user PKRU restoration.
/// No context-to-Task cast is valid: Task's Rust layout is intentionally opaque.
#[no_mangle]
pub extern "C" fn scheduler_finish_switch() {
    let core = crate::core_local::CoreLocal::get().core_id;
    let sched = &SCHEDULERS[core as usize];
    let old = sched.pending_outgoing.swap(ptr::null_mut(), Ordering::AcqRel);
    unsafe {
        // The outgoing task's registers are still in the core (the kernel never uses
        // them): keep them in its own block before any other core may resume it.
        if !old.is_null() {
            crate::fpu::save(&mut *(*old).fpu);
            FPU_LOADED.clear_core(core as usize);
        }
        let next = sched.current_task.load(Ordering::Acquire);
        if FPU_LOADED.needs_restore(core as usize, next) {
            crate::fpu::restore(&*(*next).fpu);
            FPU_LOADED.set_core(core as usize, next);
        }
    }
    let next = sched.current_task.load(Ordering::Acquire);
    if !next.is_null() { branch_barrier(core, unsafe { (*next).context.pd_id }); unsafe { note_switch(core as usize, &*next) } }
    if old.is_null() { return; }
    unsafe {
        let rsp: u64;
        core::arch::asm!("mov {}, rsp", out(reg) rsp, options(nostack, preserves_flags));
        match sched_policy::validate_stack_release(rsp, (*old).kstack_top, (*old).kstack_bytes, (*old).context.kstack_top) {
            Ok(()) => {}
            Err(sched_policy::StackReleaseError::StackNotReleased) => panic!("OUTGOING_STACK_NOT_RELEASED"),
            Err(sched_policy::StackReleaseError::FrameOutsideStack) => panic!("OUTGOING_FRAME_OUTSIDE_STACK"),
        }
        log_wake_event(sched_policy::WakeEventKind::PostStackRelease, old);
        assert!((*old).state.release_after_stack_switch(core), "OUTGOING_CUSTODY_MISMATCH");
        // After release, access only immutable fields or the atomic protocol.
        // Another lane may immediately acquire and rewrite the saved context.
        sched.admit(old, false, sched.queues.sliced.swap(false, Ordering::Relaxed));
        if !sched.queues.lean.swap(false, Ordering::Relaxed) { poll_paging_exit_notifications(); }
    }
}

unsafe fn leave_dead_task(sched: &Scheduler, current: *mut Task) -> ! {
    assert!((*current).state.begin_switch_out(sched.core_id));
    assert!(sched.pending_outgoing.swap(current, Ordering::AcqRel).is_null());
    assert!(sched.current_task.compare_exchange(current, ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire).is_ok());
    let stack = crate::core_local::CoreLocal::get().idle_stack;
    core::arch::asm!("mov rsp, {stack}", "and rsp, -16", "call {idle}", "ud2",
        stack = in(reg) stack, idle = sym idle_core, options(noreturn));
}

/// A core with no task: on its own stack, waiting for work.
pub extern "C" fn idle_core() -> ! {
    scheduler_finish_switch();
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
    // Looks again after a re-check found work, at most IDLE_RECHECK_LIMIT times in a row:
    // work that tick never takes cannot spin this core with interrupts off for good.
    let mut idle = sched_policy::IdleWaitState::new();
    // While this core looks for work it will see a wake without an interrupt: wakers
    // skip the IPI (`kick`). Cleared, and everything looked at again, before a halt.
    loop {
        x86_64::instructions::interrupts::disable();
        POLLING.set(sched.core_id, true);
        core::sync::atomic::fence(Ordering::SeqCst);
        let current = sched.current_task.load(Ordering::Acquire);
        if !current.is_null() && (*current).state.resume_attached(sched.core_id) {
            POLLING.set(sched.core_id, false);
            log_wake_event(sched_policy::WakeEventKind::LocalResume, current);
            crate::ipc::recv::deliver(current);
            crate::cpu_account::switch(sched.core_id, Some((*current).context.pd_id as u32));
            sched.queues.budget.switched(crate::interrupts::TICKS.load(Ordering::Relaxed), core::arch::x86_64::_rdtsc(), (*current).deadline_us.load(Ordering::Relaxed) != 0);
            finish_last_runnable_proof(current);
            return &(*current).context;
        }
        let waiting_partner = !current.is_null() && ((*current).deliver.load(Ordering::Relaxed) || (*current).ipc_v2.waiting());
        // The first look for a task waiting on its partner skips housekeeping, as a
        // handoff does: the answer usually comes within microseconds.
        if idle.should_lean_first_look(waiting_partner) { sched.queues.lean_next.store(true, Ordering::Relaxed); }
        match sched.tick() {
            ScheduleDecision::Switch { next, .. } => { POLLING.set(sched.core_id, false); return next }
            ScheduleDecision::NoRunnable => {}
        }
        // A dead task with nothing to replace it would hold this core and its own
        // memory for good. Leave its stack so it can finish dying.
        if !current.is_null() && (*current).state.snapshot().exited {
            POLLING.set(sched.core_id, false);
            leave_dead_task(sched, current);
        }
        crate::cpu_account::switch(sched.core_id, None);
        // Idle time is no one's deadline work.
        sched.queues.budget.switched(crate::interrupts::TICKS.load(Ordering::Relaxed), core::arch::x86_64::_rdtsc(), false);
        if idle.take_partner_poll(waiting_partner) {
            poll_for_partner(sched, current);
            continue;
        }
        // A wake that saw this core polling sent no interrupt: look once more after
        // clearing the flag, or the halt could sleep through it.
        POLLING.set(sched.core_id, false);
        core::sync::atomic::fence(Ordering::SeqCst);
        let work_visible = (!current.is_null() && (*current).state.snapshot().pending) || sched.has_queued();
        if idle.should_recheck(work_visible) { continue; }
        // Timer interrupts deliberately do not schedule kernel frames. They
        // return here, where pending wakes and retained admissions are retried.
        crate::hal::acpi::idle();
    }
}

/// Syscall 104 (`sex_pdx::sched`):
/// - op 1: puts the calling task in the deadline class with a period in microseconds
///   (`arg`, clamped), or takes it out with 0. Self-only.
/// - op 2: sets `PRIORITY_HINT_DOMAIN` to `arg` (or 0 to clear). Mechanism-only hint;
///   only interactive-class domains may set it.
pub fn sched_syscall(op: u64, arg: u64) -> u64 {
    let task = SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize].current_task.load(Ordering::Acquire);
    if task.is_null() { return u64::MAX; }
    match sched_policy::SchedSyscallOp::decode(op, arg) {
        Some(sched_policy::SchedSyscallOp::SetDeadlineUs(us)) => { unsafe { (*task).deadline_us.store(us, Ordering::Relaxed) }; 0 }
        Some(sched_policy::SchedSyscallOp::SetPriorityHint(target)) => {
            if PRIORITY_POLICY.set_hint(unsafe { (*task).context.pd_id }, target) { 0 } else { u64::MAX }
        }
        None => u64::MAX,
    }
}

/// Cores spinning for a partner's answer (`poll_for_partner`): a wake needs no interrupt.
static POLLING: sched_policy::CorePollingState<128> = sched_policy::CorePollingState::new();
/// The task here waits in a call or reply (syscall 102/103) and this core has nothing
/// else: its partner usually answers within microseconds, so look for that first.
unsafe fn poll_for_partner(sched: &Scheduler, current: *mut Task) {
    let until = core::arch::x86_64::_rdtsc() + sched_policy::POLL_CYCLES;
    // Device and timer interrupts still arrive: they never switch a kernel frame.
    x86_64::instructions::interrupts::enable();
    while core::arch::x86_64::_rdtsc() < until && !(*current).state.snapshot().pending && !sched.has_queued() { core::hint::spin_loop(); }
    x86_64::instructions::interrupts::disable();
}
/// A call's partner waits in another core's handoff slot: a core looking for work
/// finds it without an interrupt; one running a task is asked to switch now
/// (`should_preempt`), not at its next tick or yield. A halted core wakes on it too.
fn preempt_for_partner(core: u32) {
    if POLLING.needs_ipi(core) { crate::apic::send_to_core(core, crate::smp::PREEMPT_VECTOR); }
}
/// Wakes another core for new work, unless it is polling for it anyway.
fn kick(core: u32) {
    if crate::jitter::hit(crate::jitter::Site::Kick) { return; } // a late IPI: the next tick looks
    if POLLING.needs_ipi(core) { crate::apic::send_to_core(core, crate::smp::WAKE_VECTOR); }
}

/// Self-only inbox wait used by syscall 53. Publication performs a pending wake,
/// closing the empty-observation/park race without dequeuing the caller's data.
pub unsafe fn wait_for_message(regs_ptr: *const crate::interrupts::SyscallRegs) {
    x86_64::instructions::interrupts::disable();
    let core = crate::core_local::CoreLocal::get();
    let sched = &SCHEDULERS[core.core_id as usize];
    let current = sched.current_task.load(Ordering::Acquire);
    if current.is_null() { return; }
    let pd = core.current_pd_ref();
    if pd.inbox.waiting() != 0 { return; }
    match (*current).state.park(core.core_id) {
        ParkResult::WakeConsumed => return,
        ParkResult::Blocked => {
            (*current).resume_observation_pending.store(true, Ordering::Release);
            log_wake_event(sched_policy::WakeEventKind::Park, current);
            if (*current).deliver.load(Ordering::Relaxed) { sched.queues.lean_next.store(true, Ordering::Relaxed); }
            begin_last_runnable_proof(sched, current);
            yield_and_switch(regs_ptr);
        }
        ParkResult::Exited => yield_and_switch(regs_ptr),
        ParkResult::NotOwner => panic!("WAIT_WITHOUT_ATTACHED_OWNER"),
    }
}

/// IPC v2: `wait_for_message` with the caller's own ready check instead of the inbox.
pub unsafe fn park_current_unless(regs_ptr: *const crate::interrupts::SyscallRegs, ready: impl Fn() -> bool) {
    x86_64::instructions::interrupts::disable();
    let core = crate::core_local::CoreLocal::get();
    let sched = &SCHEDULERS[core.core_id as usize];
    let current = sched.current_task.load(Ordering::Acquire);
    if current.is_null() || ready() { return; }
    match (*current).state.park(core.core_id) {
        ParkResult::WakeConsumed => {}
        ParkResult::Blocked => { (*current).resume_observation_pending.store(true, Ordering::Release); sched.queues.lean_next.store(true, Ordering::Relaxed); begin_last_runnable_proof(sched, current); yield_and_switch(regs_ptr); }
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
    let now=crate::interrupts::TICKS.load(Ordering::Relaxed);
    // A waker on another core may have cancelled just before this task armed its last
    // wait, then woken it. That deadline can only be stale: its owner is running here.
    (*task).wait_deadline.cancel();
    let Some(deadline)=(*task).wait_deadline.arm(now,ticks)else{return false;};
    if record{crate::program_records::armed((*task).context.pd_id,deadline);}
    match (*task).state.park(core.core_id){
        ParkResult::WakeConsumed=>{(*task).wait_deadline.cancel();true},
        ParkResult::Blocked=>{
            (*task).resume_observation_pending.store(true,Ordering::Release);
            let (log,n,own)=TIMED_PARK_SAMPLER.record((*task).id);
            if log{serial_println!("[scheduler.self_wait.park] task={} ticks={} deadline={} count={} task_count={}",(*task).id,ticks,deadline,n,own);}
            yield_and_switch(regs_ptr)
        },
        ParkResult::Exited=>{(*task).wait_deadline.cancel();yield_and_switch(regs_ptr)},
        ParkResult::NotOwner=>{(*task).wait_deadline.cancel();panic!("TIMED_WAIT_WITHOUT_ATTACHED_OWNER")},
    }
}

/// Called for both user and kernel timer frames. BOOT inventory reads and
/// atomic wake/admission only: no domain registry lock or context-frame edit.
pub fn poll_self_wait_deadlines(now:u64){
    SELF_WAIT_TASKS.visit(|task|unsafe{
        if let Some(deadline)=(*task).wait_deadline.take_due(now){
            let (log,n,own)=TIMER_WAKE_SAMPLER.record((*task).id);
            if log{serial_println!("[scheduler.self_wait.expired] task={} deadline={} now={} count={} task_count={}",(*task).id,deadline,now,n,own);}
            // take_due already retired this deadline. Do not cancel a later
            // arm if another lane has meanwhile resumed and waited again.
            wake_owned_thread(task);
        }
    });
}

/// A record's sleep ended or it was stopped. Waking a task that is not parked is
/// a no-op by the ownership rules, like any coalesced wake.
pub unsafe fn wake_record(task:*mut Task){(*task).wait_deadline.cancel();wake_owned_thread(task);}
pub unsafe fn wake_record_if_due(task:*mut Task,now:u64){if (*task).wait_deadline.take_due(now).is_some(){wake_owned_thread(task);}}

pub fn park_current_thread() {
    let core_id = crate::core_local::CoreLocal::get().core_id;
    let sched = &SCHEDULERS[core_id as usize];
    let current = sched.current_task.load(Ordering::Acquire);
    if !current.is_null() {
        unsafe { (*current).state.park(core_id); }
    }
}

/// `unpark_thread` for the server of a call just published. When the caller is
/// interactive and the server is a service (not an app or a record), the server is
/// admitted with the interactive class for this wake.
pub fn unpark_for_call(task_ptr: *mut Task) {
    if task_ptr.is_null() { return; }
    let sched = &SCHEDULERS[crate::core_local::CoreLocal::get().core_id as usize];
    let caller = sched.current_task.load(Ordering::Acquire);
    let server = unsafe { (*task_ptr).context.pd_id };
    let donate = !caller.is_null()
        && PRIORITY_POLICY.should_donate(
            unsafe { (*caller).context.pd_id },
            server,
            crate::program_records::is_record(server),
            sex_pdx::app_catalog::by_target(server as u32).is_some(),
        );
    if donate { sched.queues.donating.store(true, Ordering::Relaxed); DONATIONS.fetch_add(1, Ordering::Relaxed); }
    unpark_thread(task_ptr);
    if donate { sched.queues.donating.store(false, Ordering::Relaxed); }
}
/// Wakes admitted with a caller's interactive class (`unpark_for_call`).
pub static DONATIONS: AtomicU64 = AtomicU64::new(0);

pub fn unpark_thread(task_ptr: *mut Task) {
    if task_ptr.is_null() { return; }
    unsafe { (*task_ptr).wait_deadline.cancel(); }
    wake_owned_thread(task_ptr);
}

fn wake_owned_thread(task_ptr:*mut Task){
    crate::jitter::delay(crate::jitter::Site::Wake);
    let woke = unsafe { (*task_ptr).state.wake() };
    if woke == WakeResult::Recorded {
        // A task parked on its own core stays attached there, and that core may be
        // halted: it only looks again on its next interrupt, up to a whole tick away.
        let here = crate::core_local::CoreLocal::get().core_id;
        if let Some(owner) = sched_policy::remote_wake_target(unsafe { (*task_ptr).state.snapshot() }, here) {
            kick(owner);
            REMOTE_RESUMES.fetch_add(1, Ordering::Relaxed);
        }
    }
    if woke == WakeResult::NeedsAdmission {
        // Only Detached can claim admission. Attached/SwitchingOut wakes stay
        // pending for their owner and cannot duplicate execution custody.
        let core = crate::core_local::CoreLocal::get().core_id as usize;
        let result = SCHEDULERS[core].admit_task(task_ptr);
        if result == Admission::Published {
            log_wake_event(sched_policy::WakeEventKind::DetachedWake, task_ptr);
        }
    }
}

/// # Safety
/// A capability-authorized pager has committed the exact pending mapping and
/// retired its unique fault token. This operation never edits the saved frame.
pub unsafe fn resume_resolved_fault(task: *mut Task) -> bool {
    if task.is_null() { return false; }
    (*task).resume_observation_pending.store(true, Ordering::Release);
    if !(*task).state.complete_fault() { return false; }
    let core = crate::core_local::CoreLocal::get().core_id as usize;
    // Admission itself rejects Attached/SwitchingOut; final stack release or
    // the attached wait loop remains responsible for those exact owners.
    SCHEDULERS[core].admit_task(task);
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
    let sched = &SCHEDULERS[0];
    let mut count = 0usize;

    for pd_id in 0..crate::program_records::BASE {
        if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(pd_id) {
            let task_ptr = pd.main_task.load(Ordering::Acquire);
            if task_ptr.is_null() {
                continue;
            }
            if !sched.activate_task(task_ptr) { continue; }
            count += 1;
            unsafe {
                serial_println!("scheduler.enqueue pd_id={} task={:#x}", pd.id, task_ptr as u64);
                serial_println!(
                    "task.created id={} pd_id={} rip={:#x} rsp={:#x}",
                    (*task_ptr).id,
                    (*task_ptr).context.pd_id,
                    (*task_ptr).context.rip,
                    (*task_ptr).context.rsp
                );
            }
        }
    }

    serial_println!("scheduler.bootstrap_enqueue.done count={}", count);
    count
}

pub fn log_first_scheduled_pd(pd_id: u64) {
    if LOG_BUDGETS.first_schedule.trigger() {
        serial_println!("first scheduled pd_id={}", pd_id);
    }
}

pub unsafe fn debug_dump_iret_frame(next_ctx: *const TaskContext) {
    // switch_to pops 15 GPR qwords + 1 dummy error, then iretq reads RIP/CS/RFLAGS/RSP/SS.
    let iret_rsp = ((*next_ctx).kstack_top + (16 * 8)) as *const [u64; 5];
    let info = sched_policy::IretFrameInfo::from_qwords(*iret_rsp);
    serial_println!("iret.frame.qwords rsp={:#x} [0]={:#x} [1]={:#x} [2]={:#x} [3]={:#x} [4]={:#x}",
        iret_rsp as u64, info.rip, info.cs, info.rflags, info.rsp, info.ss);
    serial_println!("iret.frame.check {}", info);
}

pub unsafe fn debug_dump_user_entry_bytes(next_ctx: *const TaskContext) {
    let rip = (*next_ctx).rip as *const u8;
    let mut bytes = [0u8; 32];
    core::ptr::copy_nonoverlapping(rip, bytes.as_mut_ptr(), bytes.len());
    serial_println!("user.entry.bytes rip={:#x} {}", rip as u64, sched_policy::HexBytes32(bytes));
}

/// Legacy hint only. Actual yield requires a saved user frame and the unified
/// switch boundary; it must never publish a still-attached current task.
pub fn yield_now() { core::hint::spin_loop(); }

/// Cooperative yield + context switch for runtime reachability proof.
/// Saves current PD context from syscall stack, picks next runnable PD,
/// and switches to it. Never returns to caller.
/// Terminate only the currently attached task; no target ID or foreign authority.
/// The existing yield path saves its complete frame and releases stack custody.
pub unsafe fn finish_current_task(regs_ptr: *const crate::interrupts::SyscallRegs) -> ! {
    x86_64::instructions::interrupts::disable();
    let core=crate::core_local::CoreLocal::get();
    let task=SCHEDULERS[core.core_id as usize].current_task.load(Ordering::Acquire);
    assert!(!task.is_null(), "TASK_FINISH_WITHOUT_TASK");
    (*task).wait_deadline.cancel();
    (*task).state.exit();
    purge_handoff_for_task(task);
    crate::ipc_v2::syscall::teardown_task(task, sex_pdx::endpoint::E_CLOSED);
    // A worker that ends with an error (a panic) ends its program's run.
    if (*regs_ptr).rdi != 0 { crate::program_workers::faulted(task); }
    if !crate::program_records::is_record((*task).context.pd_id){serial_println!("[task.finish] pd={} task={} reason={} terminal=1",core.current_pd(),(*task).id,(*regs_ptr).rdi);}
    poll_paging_exit_notifications();
    yield_and_switch(regs_ptr)
}

/// How many domains actually run close together, which is how many hardware
/// keys they would want at once. Measurement only: decides nothing.
static ACTIVE_DOMAINS: sched_policy::ActiveDomainTracker = sched_policy::ActiveDomainTracker::new(600);
fn note_dispatch(pd: u64) {
    if let Some(r) = ACTIVE_DOMAINS.note_dispatch(pd, crate::interrupts::TICKS.load(Ordering::Relaxed)) {
        serial_println!("[sched.active] {}", r);
    }
}

pub unsafe fn yield_and_switch(regs_ptr: *const crate::interrupts::SyscallRegs) -> ! {
    x86_64::instructions::interrupts::disable();
    let core_id = crate::core_local::CoreLocal::get().core_id as usize;
    let sched = &SCHEDULERS[core_id];
    let current = sched.current_task.load(Ordering::Acquire);
    if !current.is_null() {
        let ctx = &mut (*current).context;
        // User RSP is at base+128: pushed onto the per-task kernel stack at syscall_entry
        // before any other registers, so it survives timer-triggered context switches
        // that would clobber the shared gs:[24] scratch slot.
        // User SS is always 0x23 (GDT index 4, RPL 3: user data segment).
        // (*current).kstack_top = kstack_alloc_top (Task struct field, fixed at alloc).
        // ctx.kstack_top = last saved ksp (changes each yield — NOT the stable top).
        // Using ctx.kstack_top here would drift ksp_base by -168 per yield → overflow ~97s.
        // LAYOUT DEPENDENCY: base = regs_ptr + 72 = rbp in syscall_entry's frame.
        // If syscall_entry push order changes, all base+N offsets in pack_yield_frame must be reaudited.
        let raw = &*((regs_ptr as u64 + 72u64) as *const [u64; 17]);
        let ksp_base = (*current).kstack_top.wrapping_sub(sched_policy::SAVED_FRAME_BYTES);
        let frame = ctx.apply_yield_frame(raw, (*regs_ptr).rax, ksp_base);
        ptr::copy_nonoverlapping(frame.as_ptr(), ksp_base as *mut u64, frame.len());
        match LOG_BUDGETS.sample_yield() {
            sched_policy::YieldLogAction::Detail => { serial_println!("scheduler.yield_and_switch.saved pd_id={}", ctx.pd_id); }
            sched_policy::YieldLogAction::Summary { count, suppressed } => {
                serial_println!("[perf.noise.summary] name=scheduler.yield count={} suppressed={}", count, suppressed);
            }
            sched_policy::YieldLogAction::Suppress => {}
        }
    }
    let next = match sched.tick() {
        ScheduleDecision::Switch { next, .. } => next,
        ScheduleDecision::NoRunnable => wait_for_local_resume_or_switch(sched),
    };
    {
        let kstack_top = (*next).kstack_top;
        // SCHEDULER_TICK_PD8_PF_FLAKE_V1 root cause: `next` is *const TaskContext,
        // so kstack_top here is ctx.kstack_top = saved-frame BASE (rax slot), the
        // same field the timer/page-fault paths take +168 on. (The previous
        // comment believed this was Task.kstack_top/alloc-top — type confusion;
        // TaskContext sits at Task offset 0, so the pointers alias numerically.)
        // Without +168, RSP0 lands at the frame base: the next ring3 interrupt
        // pushes from there and re-saves the frame 168 bytes lower, permanently.
        // Each yield-path dispatch of a preempted task ratcheted its kstack down
        // ~168 bytes until pushes ran off the 64 KiB allocation into the heap
        // neighbor below (adjacent Task structs — the pd_ptr=0/pointer-spray
        // corruption captured by hardware watchpoint on quil's Task).
        // RSP0 must be the frame TOP, identical to the timer path.
        crate::gdt::update_tss_rsp0(x86_64::VirtAddr::new(kstack_top + 168));
        static FIX_MARKER: sched_policy::OnceFlag = sched_policy::OnceFlag::new();
        if FIX_MARKER.trigger() {
            serial_println!("[scheduler.pd8.flake.fix.ok] reason=yield_rsp0_frame_base_ratchet");
        }
        unsafe {
            Scheduler::switch_to(core::ptr::null_mut(), next);
        }
    }
}
