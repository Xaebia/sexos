// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free scheduler policy, queue selection, priority/EDF placement,
//! frame packing, and observability bookkeeping.
//!
//! Nothing here touches hardware, inline assembly, CR3/PKRU/FPU, APIC IPIs, or
//! kernel locks. `kernel/src/scheduler.rs` delegates policy decisions here and keeps
//! only Ring-0 mechanism and static per-core state.

use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::scheduler_deadline as deadline;
use crate::scheduler_queue::{BoundedQueue, PushError};
use crate::task_ownership;

/// Default normal runqueue capacity per core.
pub const QUEUE_SIZE: usize = 512;
/// Urgent (interactive) runqueue capacity per core.
pub const URGENT_QUEUE_SIZE: usize = 64;

/// Latency classes. Interactive tasks (input, display, the desktop) run ahead of
/// everything else queued on their core, so a key press or a frame never waits behind
/// disk work or a busy program. A streak limit keeps them from starving the rest.
pub const CLASS_INTERACTIVE: usize = 0;
pub const CLASS_NORMAL: usize = 1;

/// sexdisplay, silk-shell, sexinput, sexusb, silkbar. Sound (sexbell) stays normal:
/// its device ring covers a scheduling delay, and it needs a deadline class instead.
pub const INTERACTIVE_DOMAINS: [u64; 5] = [1, 3, 4, 5, 6];

/// Interactive tasks may run this many times in a row ahead of a waiting normal one.
pub const URGENT_STREAK: u32 = 16;

/// An interactive task whose time ran out keeps its class this many turns in a row,
/// then waits behind the normal queue once: a long repaint gets most of its core, and
/// services still get a fair share while the desktop draws (boot, busy screens).
pub const SLICED_KEEP: u32 = 4;

/// Partners may take turns ahead of the queue this many times in a row; then
/// everything queued gets its turn first.
pub const HANDOFF_STREAK: u32 = 8;

/// How long a core waits for an answer before it halts: a halted core takes an
/// interrupt and a wake-up per call, which costs more than a service's answer.
pub const POLL_CYCLES: u64 = 100_000;

/// Per-task sampling threshold for timed-wait logs before switching to powers of two.
pub const PER_TASK_LOG_FIRST: u32 = 32;

/// Latency histogram bucket count (powers of two from 1024 cycles).
pub const LATENCY_BUCKETS: usize = 24;

/// Maximum TSC delta recorded in the wake-to-run latency tracker.
pub const MAX_LATENCY_CYCLES: u64 = 1 << 40;

/// Number of domains swept per `retry_admission` pass.
pub const RETRY_ADMISSION_BATCH: u32 = 32;

/// Active-domain measurement window lengths in timer ticks.
pub const ACTIVE_WINDOW_TICKS: u64 = 10;
pub const ACTIVE_SECOND_TICKS: u64 = 1000;

/// Bounded re-check count before halting in idle loop.
pub const IDLE_RECHECK_LIMIT: u32 = 64;

/// Fixed size of a saved Ring-3 register + IRETQ frame on a task's kernel stack (21 qwords).
pub const SAVED_FRAME_BYTES: u64 = 168;

/// User-mode segment selectors and initial RFLAGS (IF=1, reserved bit 1=1).
pub const USER_CS: u64 = 0x2B;
pub const USER_SS: u64 = 0x23;
pub const INITIAL_RFLAGS: u64 = 0x202;

/// The execution state of a vThread (Task). Layout is ABI-pinned to `switch_to`.
#[repr(C)]
pub struct TaskContext<Pd> {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub dummy_error_code: u64,
    pub pkru: u64,
    pub pd_id: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
    pub pd_ptr: *const Pd,
    pub kstack_top: u64,
    /// The task's thread pointer (FS base), loaded on every switch to it. Programs
    /// set it with `program_threads::TLS`; user code cannot change it otherwise.
    pub fs_base: u64,
    /// The task's gate-area index, loaded into IA32_TSC_AUX while gates are on
    /// (crate::gate). 0 = no area.
    pub gate_aux: u64,
}

const _: () = assert!(core::mem::offset_of!(TaskContext<()>, kstack_top) == 0xC0);
const _: () = assert!(core::mem::offset_of!(TaskContext<()>, fs_base) == 0xC8);
const _: () = assert!(core::mem::offset_of!(TaskContext<()>, gate_aux) == 0xD0);

impl<Pd> TaskContext<Pd> {
    /// Constructs a zeroed initial `TaskContext` for a newly created or rearmed task.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_initial(
        entry_point: u64,
        stack_top: u64,
        (cs, ss, rflags): (u64, u64, u64),
        pkru: u64,
        pd_id: u64,
        pd_ptr: *const Pd,
        forged_ksp: u64,
    ) -> Self {
        Self {
            r15: 0,
            r14: 0,
            r13: 0,
            r12: 0,
            r11: 0,
            r10: 0,
            r9: 0,
            r8: 0,
            rdi: 0,
            rsi: 0,
            rbp: 0,
            rdx: 0,
            rcx: 0,
            rbx: 0,
            rax: 0,
            dummy_error_code: 0,
            pkru,
            pd_id,
            rip: entry_point,
            cs,
            rflags,
            rsp: stack_top,
            ss,
            pd_ptr,
            kstack_top: forged_ksp,
            fs_base: 0,
            gate_aux: 0,
        }
    }

    /// Applies a packed syscall yield frame to `self` and returns the 21-qword
    /// stack frame to write at `ksp_base`.
    pub fn apply_yield_frame(
        &mut self,
        raw: &[u64; 17],
        saved_rax: u64,
        ksp_base: u64,
    ) -> [u64; 21] {
        let (frame, saved) = pack_yield_frame(raw, saved_rax);
        self.r15 = saved.r15;
        self.r14 = saved.r14;
        self.r13 = saved.r13;
        self.r12 = saved.r12;
        self.r11 = saved.r11;
        self.r10 = saved.r10;
        self.r9 = saved.r9;
        self.r8 = saved.r8;
        self.rdi = saved.rdi;
        self.rsi = saved.rsi;
        self.rbp = saved.rbp;
        self.rdx = saved.rdx;
        self.rcx = saved.rcx;
        self.rbx = saved.rbx;
        self.rax = saved.rax;
        self.rip = saved.rip;
        self.cs = saved.cs;
        self.rflags = saved.rflags;
        self.rsp = saved.rsp;
        self.ss = saved.ss;
        self.pkru = saved.pkru;
        self.kstack_top = ksp_base;
        frame
    }
}

/// Computes `(cs, ss, rflags)` for a new user or kernel task.
#[inline]
pub const fn initial_selectors(is_user: bool, kernel_cs: u64, kernel_ss: u64) -> (u64, u64, u64) {
    if is_user {
        (USER_CS, USER_SS, INITIAL_RFLAGS)
    } else {
        (kernel_cs, kernel_ss, INITIAL_RFLAGS)
    }
}

/// Returns whether `count` should be logged under the first-4 + power-of-two policy.
#[inline]
pub const fn sample_pow2(count: u64) -> bool {
    count <= 4 || count.is_power_of_two()
}

/// Per-task + global sampler for bounded wait logging.
pub struct TaskEventSampler<const N: usize> {
    global: AtomicU64,
    per_task: [AtomicU32; N],
}

impl<const N: usize> TaskEventSampler<N> {
    pub const fn new() -> Self {
        Self {
            global: AtomicU64::new(0),
            per_task: [const { AtomicU32::new(0) }; N],
        }
    }

    /// Records one event for `task` and returns `(should_log, global_count, task_count)`.
    pub fn record(&self, task: u32) -> (bool, u64, u32) {
        let global = self.global.fetch_add(1, Ordering::Relaxed) + 1;
        let own = match self.per_task.get(task as usize) {
            Some(slot) => slot.fetch_add(1, Ordering::Relaxed).saturating_add(1),
            None => 0,
        };
        let log = sample_pow2(global)
            || (own != 0 && (own <= PER_TASK_LOG_FIRST || own.is_power_of_two()));
        (log, global, own)
    }
}

/// Atomic one-shot trigger flag (returns `true` at most once).
pub struct OnceFlag {
    done: AtomicBool,
}

impl OnceFlag {
    pub const fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn trigger(&self) -> bool {
        !self.done.load(Ordering::Relaxed) && !self.done.swap(true, Ordering::Relaxed)
    }
}

/// Grouped rate-limited log budgets for scheduler diagnostics.
pub struct SchedulerLogBudgets {
    pub no_runnable: LogBudget,
    pub tick_enter: LogBudget,
    pub pick_next: LogBudget,
    pub task_lifecycle: LogBudget,
    pub first_schedule: OnceFlag,
    pub yield_saved: AtomicU64,
}

impl SchedulerLogBudgets {
    pub const fn new() -> Self {
        Self {
            no_runnable: LogBudget::new(16),
            tick_enter: LogBudget::new(32),
            pick_next: LogBudget::new(32),
            task_lifecycle: LogBudget::new(128),
            first_schedule: OnceFlag::new(),
            yield_saved: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn sample_yield(&self) -> YieldLogAction {
        sample_yield_log(&self.yield_saved)
    }
}

/// Per-core tracker of which task's FPU registers are currently loaded in hardware.
pub struct FpuLoadedTracker<T, const CORES: usize> {
    slots: [AtomicPtr<T>; CORES],
}

impl<T, const CORES: usize> FpuLoadedTracker<T, CORES> {
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicPtr::new(ptr::null_mut()) }; CORES],
        }
    }

    /// Clears `task` from every core slot (used when rearming a dead task).
    pub fn clear_task(&self, task: *mut T) {
        for slot in self.slots.iter() {
            let _ = slot.compare_exchange(task, ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire);
        }
    }

    #[inline]
    pub fn clear_core(&self, core: usize) {
        self.slots[core].store(ptr::null_mut(), Ordering::Release);
    }

    #[inline]
    pub fn needs_restore(&self, core: usize, next: *mut T) -> bool {
        !next.is_null() && self.slots[core].load(Ordering::Acquire) != next
    }

    #[inline]
    pub fn set_core(&self, core: usize, next: *mut T) {
        self.slots[core].store(next, Ordering::Release);
    }
}

/// Validation result for one candidate dequeued during `tick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateVerdict {
    Accept,
    Reject,
}

/// Drains candidates up to `max_rejects` times until `validate` accepts one or queues empty.
/// Returns `(accepted_task, exhausted_reject_count)`.
pub fn select_candidate_bounded<T>(
    mut candidate: *mut T,
    max_rejects: usize,
    mut next_fallback: impl FnMut() -> *mut T,
    mut validate: impl FnMut(*mut T) -> CandidateVerdict,
) -> (*mut T, Option<usize>) {
    let mut rejects = 0usize;
    while !candidate.is_null() {
        if matches!(validate(candidate), CandidateVerdict::Accept) {
            return (candidate, None);
        }
        rejects += 1;
        if rejects >= max_rejects {
            return (ptr::null_mut(), Some(rejects));
        }
        candidate = next_fallback();
    }
    (ptr::null_mut(), None)
}

/// Classification of a non-null task popped from a core's handoff slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffCheck {
    Drop,
    ServiceDown,
    Ready,
}
/// Atomic decrementing log budget.
pub struct LogBudget {
    remaining: AtomicU64,
}

impl LogBudget {
    pub const fn new(initial: u64) -> Self {
        Self {
            remaining: AtomicU64::new(initial),
        }
    }

    /// Attempts to consume one log slot. Fast-paths zero without RMW.
    #[inline]
    pub fn try_consume(&self) -> bool {
        self.remaining.load(Ordering::Relaxed) != 0
            && self
                .remaining
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_sub(1))
                .is_ok()
    }
}

/// Wake-event kinds tracked by ownership diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WakeEventKind {
    Park = 0,
    DetachedWake = 1,
    PostStackRelease = 2,
    LocalResume = 3,
    UserResumed = 4,
}

impl WakeEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Park => "park",
            Self::DetachedWake => "detached_wake",
            Self::PostStackRelease => "post_stack_release",
            Self::LocalResume => "local_resume",
            Self::UserResumed => "user_resumed",
        }
    }
}

/// Atomic counters for ownership wake events with power-of-two sampling.
pub struct WakeEventCounters {
    counts: [AtomicU64; 5],
}

impl WakeEventCounters {
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; 5],
        }
    }

    /// Increments the counter for `kind`, returning `Some(new_count)` when sampled.
    pub fn record(&self, kind: WakeEventKind) -> Option<u64> {
        let n = self.counts[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
        sample_pow2(n).then_some(n)
    }
}

/// Outcome of yield-saved noise ablation sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldLogAction {
    Detail,
    Summary { count: u64, suppressed: u64 },
    Suppress,
}

/// Decides whether to emit a detail line, a power-of-two summary, or nothing.
pub fn sample_yield_log(counter: &AtomicU64) -> YieldLogAction {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 {
        YieldLogAction::Detail
    } else if n & (n - 1) == 0 {
        YieldLogAction::Summary {
            count: n,
            suppressed: n - 4,
        }
    } else {
        YieldLogAction::Suppress
    }
}

/// Mechanism-only priority class policy with a single nominated interactive hint domain.
pub struct PriorityClassPolicy {
    hint_domain: AtomicU64,
}

impl PriorityClassPolicy {
    pub const fn new() -> Self {
        Self {
            hint_domain: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_builtin_interactive(pd: u64) -> bool {
        INTERACTIVE_DOMAINS.contains(&pd)
    }

    #[inline]
    pub fn class_of(&self, pd: u64) -> usize {
        if Self::is_builtin_interactive(pd)
            || (pd != 0 && pd == self.hint_domain.load(Ordering::Relaxed))
        {
            CLASS_INTERACTIVE
        } else {
            CLASS_NORMAL
        }
    }

    /// Sets the priority hint domain if `caller_pd` is a built-in interactive domain.
    pub fn set_hint(&self, caller_pd: u64, target_pd: u64) -> bool {
        if !Self::is_builtin_interactive(caller_pd) {
            return false;
        }
        self.hint_domain.store(target_pd, Ordering::Relaxed);
        true
    }

    /// Returns whether an interactive caller should donate its class to `server_pd`
    /// for a synchronous call wake (K3b donation).
    #[inline]
    pub fn should_donate(
        &self,
        caller_pd: u64,
        server_pd: u64,
        server_is_record: bool,
        server_is_app: bool,
    ) -> bool {
        self.class_of(caller_pd) == CLASS_INTERACTIVE
            && self.class_of(server_pd) != CLASS_INTERACTIVE
            && !server_is_record
            && !server_is_app
    }
}

/// Snapshot of wake-to-run latency metrics for one class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencySnapshot<const B: usize> {
    pub wakes: u64,
    pub avg_cycles: u64,
    pub max_cycles: u64,
    pub hist: [u64; B],
}

/// Wake-to-run latency counters and power-of-two cycle histogram per scheduling class.
pub struct LatencyTracker<const B: usize> {
    stats: [[AtomicU64; 3]; 2],
    histogram: [[AtomicU64; B]; 2],
}

impl<const B: usize> LatencyTracker<B> {
    pub const fn new() -> Self {
        Self {
            stats: [const { [const { AtomicU64::new(0) }; 3] }; 2],
            histogram: [const { [const { AtomicU64::new(0) }; B] }; 2],
        }
    }

    /// Computes the histogram bucket for `cycles` (bucket i holds waits below 1024 << i).
    #[inline]
    pub const fn bucket_for(cycles: u64) -> usize {
        let idx = (64 - (cycles >> 10).leading_zeros()) as usize;
        if idx >= B {
            B - 1
        } else {
            idx
        }
    }

    /// Records a wake-to-run delay in TSC cycles for `class`.
    pub fn record(&self, class: usize, cycles: u64) {
        if class >= 2 || cycles > MAX_LATENCY_CYCLES {
            return;
        }
        let [count, total, worst] = &self.stats[class];
        let bucket = Self::bucket_for(cycles);
        self.histogram[class][bucket].fetch_add(1, Ordering::Relaxed);
        count.fetch_add(1, Ordering::Relaxed);
        total.fetch_add(cycles, Ordering::Relaxed);
        worst.fetch_max(cycles, Ordering::Relaxed);
    }

    /// Returns a snapshot for `class`, or `None` if no wakes were recorded.
    pub fn snapshot(&self, class: usize) -> Option<LatencySnapshot<B>> {
        if class >= 2 {
            return None;
        }
        let [count, total, worst] = &self.stats[class];
        let wakes = count.load(Ordering::Relaxed);
        if wakes == 0 {
            return None;
        }
        let mut hist = [0u64; B];
        for (i, b) in self.histogram[class].iter().enumerate() {
            hist[i] = b.load(Ordering::Relaxed);
        }
        Some(LatencySnapshot {
            wakes,
            avg_cycles: total.load(Ordering::Relaxed) / wakes,
            max_cycles: worst.load(Ordering::Relaxed),
            hist,
        })
    }
}

/// One recorded context switch entry for fault diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwitchRecord {
    pub seq: usize,
    pub task_id: u64,
    pub frame: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
}

impl core::fmt::Display for SwitchRecord {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "n={} task={} frame={:#x} rip={:#x} cs={:#x} rflags={:#x}",
            self.seq, self.task_id, self.frame, self.rip, self.cs, self.rflags
        )
    }
}

/// Per-core ring buffer of the last `DEPTH` context switches.
pub struct SwitchHistory<const CORES: usize, const DEPTH: usize> {
    entries: [[[AtomicU64; 4]; DEPTH]; CORES],
    cursors: [AtomicU32; CORES],
}

impl<const CORES: usize, const DEPTH: usize> SwitchHistory<CORES, DEPTH> {
    pub const fn new() -> Self {
        Self {
            entries: [const { [const { [const { AtomicU64::new(0) }; 4] }; DEPTH] }; CORES],
            cursors: [const { AtomicU32::new(0) }; CORES],
        }
    }

    /// Records a switch on `core`. Returns `false` if `rip == 0` (invalid target).
    pub fn record(
        &self,
        core: usize,
        task_id: u64,
        frame: u64,
        rip: u64,
        cs: u64,
        rflags: u64,
    ) -> bool {
        let slot_idx = self.cursors[core].fetch_add(1, Ordering::Relaxed) as usize % DEPTH;
        let packed = (cs << 32) | (rflags & 0xFFFF_FFFF);
        let vals = [task_id, frame, rip, packed];
        for (slot, val) in self.entries[core][slot_idx].iter().zip(vals) {
            slot.store(val, Ordering::Relaxed);
        }
        rip != 0
    }

    /// Visits the core's recent switches in chronological (oldest-first) order.
    pub fn for_each_recent(&self, core: usize, mut f: impl FnMut(SwitchRecord)) {
        let end = self.cursors[core].load(Ordering::Relaxed) as usize;
        for i in end.saturating_sub(DEPTH)..end {
            let w = self.entries[core][i % DEPTH]
                .each_ref()
                .map(|a| a.load(Ordering::Relaxed));
            f(SwitchRecord {
                seq: i,
                task_id: w[0],
                frame: w[1],
                rip: w[2],
                cs: w[3] >> 32,
                rflags: w[3] & 0xFFFF_FFFF,
            });
        }
    }
}

/// Per-second active domain summary emitted by `ActiveDomainTracker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveDomainReport {
    pub tick: u64,
    pub second_distinct: u32,
    pub window_peak: u64,
    pub switches: u64,
    pub domain_mask: u64,
}

impl core::fmt::Display for ActiveDomainReport {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "tick={} second_distinct={} window_peak={} switches={} domains={:#x}",
            self.tick, self.second_distinct, self.window_peak, self.switches, self.domain_mask
        )
    }
}

/// Measures how many domains run close together in sliding 10-tick / 1000-tick windows.
pub struct ActiveDomainTracker {
    window_mask: AtomicU64,
    second_mask: AtomicU64,
    window_start: AtomicU64,
    second_start: AtomicU64,
    window_peak: AtomicU64,
    switches: AtomicU64,
    log_budget: AtomicU32,
}

impl ActiveDomainTracker {
    pub const fn new(log_budget: u32) -> Self {
        Self {
            window_mask: AtomicU64::new(0),
            second_mask: AtomicU64::new(0),
            window_start: AtomicU64::new(0),
            second_start: AtomicU64::new(0),
            window_peak: AtomicU64::new(0),
            switches: AtomicU64::new(0),
            log_budget: AtomicU32::new(log_budget),
        }
    }

    /// Records a dispatch of domain `pd` at tick `now`. Returns a report once per second
    /// while the log budget lasts.
    pub fn note_dispatch(&self, pd: u64, now: u64) -> Option<ActiveDomainReport> {
        let bit = 1u64 << (pd & 63);
        self.window_mask.fetch_or(bit, Ordering::Relaxed);
        self.second_mask.fetch_or(bit, Ordering::Relaxed);
        self.switches.fetch_add(1, Ordering::Relaxed);
        if now.wrapping_sub(self.window_start.load(Ordering::Relaxed)) >= ACTIVE_WINDOW_TICKS {
            self.window_start.store(now, Ordering::Relaxed);
            let distinct = self.window_mask.swap(0, Ordering::Relaxed).count_ones() as u64;
            self.window_peak.fetch_max(distinct, Ordering::Relaxed);
        }
        if now.wrapping_sub(self.second_start.load(Ordering::Relaxed)) >= ACTIVE_SECOND_TICKS {
            self.second_start.store(now, Ordering::Relaxed);
            if self
                .log_budget
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1))
                .is_ok()
            {
                let mask = self.second_mask.swap(0, Ordering::Relaxed);
                return Some(ActiveDomainReport {
                    tick: now,
                    second_distinct: mask.count_ones(),
                    window_peak: self.window_peak.swap(0, Ordering::Relaxed),
                    switches: self.switches.swap(0, Ordering::Relaxed),
                    domain_mask: mask,
                });
            }
        }
        None
    }
}

/// Tracks the last domain run on each core to decide when an IBPB branch barrier is needed.
pub struct BranchBarrierTracker<const CORES: usize> {
    last_domain: [AtomicU64; CORES],
}

impl<const CORES: usize> BranchBarrierTracker<CORES> {
    pub const fn new() -> Self {
        Self {
            last_domain: [const { AtomicU64::new(0) }; CORES],
        }
    }

    /// Records `next` on `core` and returns `true` when leaving an untrusted domain
    /// for a different domain.
    pub fn should_flush(&self, core: u32, next: u64, is_untrusted: impl FnOnce(u64) -> bool) -> bool {
        let last = self.last_domain[core as usize].swap(next, Ordering::Relaxed);
        last != next && last != 0 && is_untrusted(last)
    }
}

/// Tracks which cores are actively polling for work so wakers can skip redundant IPIs.
pub struct CorePollingState<const CORES: usize> {
    polling: [AtomicBool; CORES],
}

impl<const CORES: usize> CorePollingState<CORES> {
    pub const fn new() -> Self {
        Self {
            polling: [const { AtomicBool::new(false) }; CORES],
        }
    }

    #[inline]
    pub fn set(&self, core: u32, active: bool) {
        self.polling[core as usize].store(active, Ordering::SeqCst);
    }

    /// Returns `true` if `core` is not currently polling and needs an IPI.
    #[inline]
    pub fn needs_ipi(&self, core: u32) -> bool {
        core::sync::atomic::fence(Ordering::SeqCst);
        !self.polling[core as usize].load(Ordering::SeqCst)
    }
}

/// Resolves a task's target home core: an explicit worker override or its domain's home.
#[inline]
pub const fn resolve_home_core(explicit_home: u32, domain_home: u32) -> u32 {
    if explicit_home == u32::MAX {
        domain_home
    } else {
        explicit_home
    }
}

/// Which queue tier accepted an admitted task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitPlacement {
    Deadline,
    Partner,
    Urgent,
    Normal,
}

impl AdmitPlacement {
    /// Returns whether admitting into this tier requires an immediate preemption IPI.
    #[inline]
    pub const fn needs_preempt(self, woken: bool, running_normal: bool, budget_running: bool) -> bool {
        matches!(self, Self::Urgent) && woken && running_normal
            || matches!(self, Self::Deadline) && !budget_running
    }

    #[inline]
    pub const fn is_partner(self) -> bool {
        matches!(self, Self::Partner)
    }
}

/// Outcome of evaluating a popped handoff slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffAction {
    RunNow,
    Requeue,
}

/// Per-core pure scheduling queues, EDF budget, handoff slot, and streak accounting.
pub struct CoreQueues<T, const RQ_SIZE: usize, const URGENT_SIZE: usize> {
    pub runqueue: BoundedQueue<T, RQ_SIZE>,
    pub urgent: BoundedQueue<T, URGENT_SIZE>,
    urgent_streak: AtomicU32,
    pub handoff: AtomicPtr<T>,
    handoff_streak: AtomicU32,
    handoff_armed: AtomicBool,
    pub donating: AtomicBool,
    pub lean: AtomicBool,
    pub lean_next: AtomicBool,
    pub sliced: AtomicBool,
    kept: AtomicU32,
    pub deadline: deadline::DeadlineSet<T>,
    pub budget: deadline::Budget,
    retry_cursor: AtomicU32,
}

impl<T, const RQ_SIZE: usize, const URGENT_SIZE: usize> CoreQueues<T, RQ_SIZE, URGENT_SIZE> {
    pub const fn new() -> Self {
        Self {
            runqueue: BoundedQueue::new(),
            urgent: BoundedQueue::new(),
            urgent_streak: AtomicU32::new(0),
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
            retry_cursor: AtomicU32::new(0),
        }
    }

    /// Computes and latches whether the current tick runs in lean mode (skipping housekeeping).
    pub fn begin_tick_lean(&self) -> bool {
        let lean = self.lean_next.swap(false, Ordering::Relaxed)
            || (!self.handoff.load(Ordering::Acquire).is_null()
                && self.handoff_streak.load(Ordering::Relaxed) < HANDOFF_STREAK);
        self.lean.store(lean, Ordering::Relaxed);
        lean
    }

    /// Approximate depth of the normal runqueue.
    #[inline]
    pub fn runqueue_depth(&self) -> usize {
        let b = self.runqueue.bottom.load(Ordering::Acquire);
        let t = self.runqueue.top.load(Ordering::Acquire);
        b.wrapping_sub(t)
    }

    /// Interactive first, unless they've had `URGENT_STREAK` turns in a row while a
    /// normal task waited.
    pub fn take_queued(&self) -> *mut T {
        if self.urgent_streak.load(Ordering::Relaxed) < URGENT_STREAK {
            let task = self.urgent.steal();
            if !task.is_null() {
                self.urgent_streak.fetch_add(1, Ordering::Relaxed);
                return task;
            }
        }
        self.urgent_streak.store(0, Ordering::Relaxed);
        let task = self.runqueue.steal();
        if task.is_null() {
            self.urgent.steal()
        } else {
            self.kept.store(0, Ordering::Relaxed);
            task
        }
    }

    /// Selects the next candidate task according to EDF budget, partner handoff,
    /// urgent/normal queues, and exhausted-budget deadline fallback.
    pub fn pick_candidate(&self, take_handoff: impl FnOnce() -> *mut T) -> *mut T {
        let early = !self.budget.exhausted();
        let next = if early { self.deadline.take() } else { ptr::null_mut() };
        let next = if next.is_null() { take_handoff() } else { next };
        let next = if next.is_null() { self.take_queued() } else { next };
        if next.is_null() && !early {
            self.deadline.take()
        } else {
            next
        }
    }

    /// Resets the partner handoff streak counter.
    #[inline]
    pub fn reset_handoff_streak(&self) {
        self.handoff_streak.store(0, Ordering::Relaxed);
    }

    /// Applies the handoff streak limit for a live, non-restarting partner task.
    /// Returns `RunNow` if it may run ahead of the queue, or `Requeue` if it must join `runqueue`.
    pub fn consume_handoff_streak(&self) -> HandoffAction {
        if self.handoff_streak.fetch_add(1, Ordering::Relaxed) < HANDOFF_STREAK {
            HandoffAction::RunNow
        } else {
            self.handoff_streak.store(0, Ordering::Relaxed);
            HandoffAction::Requeue
        }
    }

    /// Pushes `task` back to `runqueue`, returning null on success or `task` if the queue is full.
    #[inline]
    pub fn requeue_or_keep(&self, task: *mut T) -> *mut T {
        if self.runqueue.try_push(task).is_ok() {
            ptr::null_mut()
        } else {
            task
        }
    }

    #[inline]
    pub fn arm_handoff(&self, on: bool) {
        self.handoff_armed.store(on, Ordering::Relaxed);
    }

    #[inline]
    pub fn take_handoff_armed(&self) -> bool {
        self.handoff_armed.swap(false, Ordering::Relaxed)
    }

    /// Places `task` into the highest-priority eligible tier on this core.
    #[allow(clippy::too_many_arguments)]
    pub fn place_admitted(
        &self,
        task: *mut T,
        now: u64,
        woken: bool,
        sliced: bool,
        period_us: u64,
        handoff: bool,
        service_down: bool,
        interactive: bool,
    ) -> Result<AdmitPlacement, PushError> {
        if woken
            && period_us != 0
            && !self.budget.exhausted()
            && self
                .deadline
                .try_push(task, now + self.budget.cycles(period_us))
                .is_ok()
        {
            return Ok(AdmitPlacement::Deadline);
        }
        if handoff
            && !service_down
            && self
                .handoff
                .compare_exchange(ptr::null_mut(), task, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return Ok(AdmitPlacement::Partner);
        }
        let keep =
            sliced && interactive && self.kept.fetch_add(1, Ordering::Relaxed) < SLICED_KEEP;
        if (woken || keep) && interactive && self.urgent.try_push(task).is_ok() {
            return Ok(AdmitPlacement::Urgent);
        }
        self.runqueue.try_push(task).map(|()| AdmitPlacement::Normal)
    }

    /// Returns whether any task is waiting in handoff, deadline, urgent, or normal queues.
    pub fn has_queued(&self) -> bool {
        !self.handoff.load(Ordering::Relaxed).is_null()
            || !self.deadline.is_empty()
            || self.urgent.bottom.load(Ordering::Acquire) != self.urgent.top.load(Ordering::Acquire)
            || self.runqueue.bottom.load(Ordering::Acquire)
                != self.runqueue.top.load(Ordering::Acquire)
    }

    /// Tasks running or waiting to run on this core, for pair affinity's load check.
    pub fn load(&self, has_current: bool) -> usize {
        let depth = |bottom: &AtomicUsize, top: &AtomicUsize| {
            bottom.load(Ordering::Acquire).wrapping_sub(top.load(Ordering::Acquire))
        };
        depth(&self.runqueue.bottom, &self.runqueue.top)
            + depth(&self.urgent.bottom, &self.urgent.top)
            + !self.handoff.load(Ordering::Relaxed).is_null() as usize
            + has_current as usize
    }

    /// Returns whether a waiting deadline, urgent, or partner task should preempt the core.
    pub fn should_preempt(&self, running_normal: bool) -> bool {
        (!self.deadline.is_empty() && !self.budget.running() && !self.budget.exhausted())
            || (running_normal
                && self.urgent.bottom.load(Ordering::Acquire)
                    != self.urgent.top.load(Ordering::Acquire))
            || !self.handoff.load(Ordering::Acquire).is_null()
    }

    /// Advances the retry-admission sweep cursor by `RETRY_ADMISSION_BATCH`.
    #[inline]
    pub fn next_retry_start(&self) -> u32 {
        self.retry_cursor
            .fetch_add(RETRY_ADMISSION_BATCH, Ordering::Relaxed)
    }

    /// Advances the retry-admission sweep cursor by `RETRY_ADMISSION_BATCH` and
    /// invokes `f(domain_id)` for each domain index modulo `domain_limit`.
    pub fn for_each_retry_domain(&self, domain_limit: u32, mut f: impl FnMut(u32)) {
        if domain_limit == 0 {
            return;
        }
        let start = self.next_retry_start();
        for offset in 0..RETRY_ADMISSION_BATCH {
            f(start.wrapping_add(offset) % domain_limit);
        }
    }

    /// Pops the handoff slot, classifies it via `inspect`, applies streak/requeue policy,
    /// and returns `(task_to_run, counted_as_handoff)`.
    pub fn take_handoff_with(&self, inspect: impl FnOnce(*mut T) -> HandoffCheck) -> (*mut T, bool) {
        let task = self.handoff.swap(ptr::null_mut(), Ordering::AcqRel);
        if task.is_null() {
            self.reset_handoff_streak();
            return (ptr::null_mut(), false);
        }
        match inspect(task) {
            HandoffCheck::Drop => {
                self.reset_handoff_streak();
                (ptr::null_mut(), false)
            }
            HandoffCheck::ServiceDown => {
                self.reset_handoff_streak();
                (self.requeue_or_keep(task), false)
            }
            HandoffCheck::Ready => match self.consume_handoff_streak() {
                HandoffAction::RunNow => (task, true),
                HandoffAction::Requeue => (self.requeue_or_keep(task), false),
            },
        }
    }

    /// Clears the handoff slot if it currently equals `task`.
    #[inline]
    pub fn clear_handoff_if_eq(&self, task: *mut T) -> bool {
        self.handoff
            .compare_exchange(task, ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Clears the handoff slot if non-null and `predicate` returns true for the pointer.
    /// Returns the cleared pointer if cleared.
    pub fn clear_handoff_if(&self, predicate: impl FnOnce(*mut T) -> bool) -> Option<*mut T> {
        let task = self.handoff.load(Ordering::Acquire);
        if task.is_null() || !predicate(task) {
            return None;
        }
        self.clear_handoff_if_eq(task).then_some(task)
    }
}

/// Pure state machine for the opt-in last-runnable wake proof (`scheduler_wake_proof`).
pub struct WakeProofState<T, const N: usize> {
    stage: AtomicU32,
    task: AtomicPtr<T>,
    held_count: AtomicU32,
    held: [AtomicPtr<T>; N],
}

impl<T, const N: usize> WakeProofState<T, N> {
    pub const fn new() -> Self {
        Self {
            stage: AtomicU32::new(0),
            task: AtomicPtr::new(ptr::null_mut()),
            held_count: AtomicU32::new(0),
            held: [const { AtomicPtr::new(ptr::null_mut()) }; N],
        }
    }

    /// Enters stage 1 on BSP, draining queued tokens via `drain_next` and checking each
    /// with `verify_queued`. Returns `Some(held_count)` on transition, `None` if skipped.
    pub fn begin(
        &self,
        core_id: u32,
        current: *mut T,
        mut drain_next: impl FnMut() -> *mut T,
        mut verify_queued: impl FnMut(*mut T),
    ) -> Option<usize> {
        if core_id != 0
            || self
                .stage
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return None;
        }
        self.task.store(current, Ordering::Release);
        let mut count = 0usize;
        loop {
            let token = drain_next();
            if token.is_null() {
                break;
            }
            assert!(count < N, "PROOF_QUEUE_CUSTODY_OVERFLOW");
            verify_queued(token);
            self.held[count].store(token, Ordering::Release);
            count += 1;
        }
        self.held_count.store(count as u32, Ordering::Release);
        Some(count)
    }

    /// Returns the held proof task if currently in stage 1 (awaiting timer wake).
    pub fn pending_wake_task(&self) -> Option<*mut T> {
        if self.stage.load(Ordering::Acquire) != 1 {
            return None;
        }
        Some(self.task.load(Ordering::Acquire))
    }

    /// Marks the timer wake complete (stage 1 -> 2).
    pub fn mark_woken(&self) {
        self.stage.store(2, Ordering::Release);
    }

    /// Finishes stage 2 -> 3, restoring every held token via `restore_token`.
    /// Returns `Some(restored_count)` if stage 2 was active.
    pub fn finish(
        &self,
        current: *mut T,
        mut restore_token: impl FnMut(*mut T) -> bool,
    ) -> Option<usize> {
        if self.stage.load(Ordering::Acquire) != 2 {
            return None;
        }
        assert_eq!(self.task.load(Ordering::Acquire), current);
        let count = self.held_count.load(Ordering::Acquire) as usize;
        for slot in &self.held[..count] {
            let token = slot.swap(ptr::null_mut(), Ordering::AcqRel);
            assert!(!token.is_null());
            assert!(restore_token(token), "PROOF_TOKEN_RESTORE_FAILED");
        }
        self.stage.store(3, Ordering::Release);
        Some(count)
    }
}

/// Pure loop-control state for `wait_for_local_resume_or_switch`.
pub struct IdleWaitState {
    polled: bool,
    rechecks: u32,
}

impl IdleWaitState {
    pub const fn new() -> Self {
        Self {
            polled: false,
            rechecks: 0,
        }
    }

    /// First look for a task waiting on its partner skips housekeeping.
    #[inline]
    pub const fn should_lean_first_look(&self, waiting_partner: bool) -> bool {
        !self.polled && waiting_partner
    }

    /// Marks partner-poll active once per idle entry.
    #[inline]
    pub fn take_partner_poll(&mut self, waiting_partner: bool) -> bool {
        if !self.polled && waiting_partner {
            self.polled = true;
            true
        } else {
            false
        }
    }

    /// Bounded re-check before halting: returns `true` to loop again, `false` to halt.
    #[inline]
    pub fn should_recheck(&mut self, work_visible: bool) -> bool {
        if self.rechecks < IDLE_RECHECK_LIMIT && work_visible {
            self.rechecks += 1;
            true
        } else {
            self.rechecks = 0;
            false
        }
    }
}

/// Returns whether `addr` lies within `[heap_start, heap_start + heap_size)`.
#[inline]
pub const fn is_in_heap(addr: usize, heap_start: usize, heap_size: usize) -> bool {
    addr >= heap_start && addr < heap_start.saturating_add(heap_size)
}

/// Returns whether a candidate task's protection domain pointer and ID are in bounds.
#[inline]
pub const fn is_valid_pd_ref(pd_ptr_is_null: bool, pd_id: u64, max_domains: usize) -> bool {
    !pd_ptr_is_null && (pd_id as usize) < max_domains
}

/// Returns the remote core to kick when a wake was recorded on a parked task attached
/// to another core, or `None` if local or not blocked.
#[inline]
pub const fn remote_wake_target(seen: task_ownership::Snapshot, here: u32) -> Option<u32> {
    if let (true, Some(owner)) = (seen.blocked, seen.owner_core) {
        if owner != here {
            return Some(owner);
        }
    }
    None
}

/// Atomically consumes a pending boolean flag without an RMW on the common false path.
#[inline]
pub fn take_if_set(flag: &AtomicBool) -> bool {
    flag.load(Ordering::Relaxed) && flag.swap(false, Ordering::AcqRel)
}

/// Decoded `SYS_SCHED` (syscall 104) request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedSyscallOp {
    SetDeadlineUs(u64),
    SetPriorityHint(u64),
}

impl SchedSyscallOp {
    #[inline]
    pub fn decode(op: u64, arg: u64) -> Option<Self> {
        match op {
            1 => Some(Self::SetDeadlineUs(deadline::clamp_period_us(arg))),
            2 => Some(Self::SetPriorityHint(arg)),
            _ => None,
        }
    }
}

/// Formats 32 instruction bytes as space-separated lowercase hex for fault/entry dumps.
pub struct HexBytes32(pub [u8; 32]);

impl core::fmt::Display for HexBytes32 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (i, b) in self.0.iter().enumerate() {
            if i != 0 {
                f.write_str(" ")?;
            }
            write!(f, "{:02x}", b)?;
        }
        Ok(())
    }
}

/// Returns whether a handoff task's ownership snapshot indicates it must be dropped.
#[inline]
pub const fn handoff_is_stale(state: task_ownership::Snapshot) -> bool {
    state.exited
        || matches!(
            state.phase,
            task_ownership::Phase::Dead | task_ownership::Phase::Constructed
        )
}

/// Returns whether a retired/exited task still holds a `Queued` token that must be retired.
#[inline]
pub const fn needs_exited_token_retire(state: task_ownership::Snapshot) -> bool {
    state.exited && matches!(state.phase, task_ownership::Phase::Queued)
}

/// Aligns a user entry stack pointer to `8 mod 16` (SysV ABI entry as if called).
#[inline]
pub const fn align_entry_stack(stack_top: u64) -> u64 {
    ((stack_top.wrapping_sub(8)) & !0xF).wrapping_add(8)
}

/// Builds the 21-qword initial kernel-stack frame (`[r15=0..rax=0][dummy=0][RIP][CS][RFLAGS][RSP][SS]`).
#[inline]
pub const fn forge_initial_frame(
    entry_point: u64,
    stack_top: u64,
    cs: u64,
    ss: u64,
    rflags: u64,
) -> [u64; 21] {
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 15 zeroed GPRs
        0, // dummy error code
        entry_point,
        cs,
        rflags,
        stack_top,
        ss,
    ]
}

/// Extracted context fields produced when packing a syscall frame for `yield_and_switch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YieldContextFields {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub pkru: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

/// Packs the 17 qwords at `syscall_entry`'s frame base (`regs_ptr + 72`) plus `saved_rax`
/// into the 21-qword switch_to/IRETQ stack frame and `TaskContext` register fields.
pub const fn pack_yield_frame(
    raw: &[u64; 17],
    saved_rax: u64,
) -> ([u64; 21], YieldContextFields) {
    let saved_r15 = raw[0];
    let saved_r14 = raw[1];
    let saved_r13 = raw[2];
    let saved_r12 = raw[3];
    let saved_rbx = raw[4];
    let saved_rbp = raw[5];
    let saved_pkru = raw[6];
    let saved_r9 = raw[7];
    let saved_r8 = raw[8];
    let saved_r10 = raw[9];
    let saved_rdx = raw[10];
    let saved_rsi = raw[11];
    let saved_rdi = raw[12];
    let user_rip = raw[14];
    let user_rflags = raw[15];
    let user_rsp = raw[16];

    let frame = [
        saved_rax,
        saved_rbx,
        user_rip,
        saved_rdx,
        saved_rbp,
        saved_rsi,
        saved_rdi,
        saved_r8,
        saved_r9,
        saved_r10,
        user_rflags,
        saved_r12,
        saved_r13,
        saved_r14,
        saved_r15,
        0,
        user_rip,
        USER_CS,
        user_rflags,
        user_rsp,
        USER_SS,
    ];

    let ctx = YieldContextFields {
        r15: saved_r15,
        r14: saved_r14,
        r13: saved_r13,
        r12: saved_r12,
        r11: user_rflags,
        r10: saved_r10,
        r9: saved_r9,
        r8: saved_r8,
        rdi: saved_rdi,
        rsi: saved_rsi,
        rbp: saved_rbp,
        rdx: saved_rdx,
        rcx: user_rip,
        rbx: saved_rbx,
        rax: saved_rax,
        pkru: saved_pkru,
        rip: user_rip,
        cs: USER_CS,
        rflags: user_rflags,
        rsp: user_rsp,
        ss: USER_SS,
    };

    (frame, ctx)
}

/// Checks whether `addr` is a canonical x86-64 virtual address (48-bit sign-extended).
#[inline]
pub const fn is_canonical(addr: u64) -> bool {
    let sign = (addr >> 47) & 1;
    let high = addr >> 48;
    (sign == 0 && high == 0) || (sign == 1 && high == 0xFFFF)
}

/// Decoded diagnostics for a 5-qword IRETQ frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IretFrameInfo {
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
    pub rip_canon: bool,
    pub rsp_canon: bool,
    pub rflags_bit1: bool,
    pub rflags_if: bool,
}

impl IretFrameInfo {
    #[inline]
    pub const fn from_qwords(q: [u64; 5]) -> Self {
        Self {
            rip: q[0],
            cs: q[1],
            rflags: q[2],
            rsp: q[3],
            ss: q[4],
            rip_canon: is_canonical(q[0]),
            rsp_canon: is_canonical(q[3]),
            rflags_bit1: (q[2] & 0x2) != 0,
            rflags_if: (q[2] & 0x200) != 0,
        }
    }
}

impl core::fmt::Display for IretFrameInfo {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "rip_canon={} rsp_canon={} rflags.bit1={} rflags.if={} cs={:#x} ss={:#x}",
            self.rip_canon, self.rsp_canon, self.rflags_bit1, self.rflags_if, self.cs, self.ss
        )
    }
}

/// Answers in a row from one other core before pair affinity moves a task there.
pub const PAIR_MOVE_STREAK: u32 = 64;

/// Pure pair-affinity streak and load-crowding policy (K3c).
pub struct PairAffinityTracker<const MAX_DOMAINS: usize> {
    streaks: [AtomicU32; MAX_DOMAINS],
    moves: AtomicU64,
}

impl<const MAX_DOMAINS: usize> PairAffinityTracker<MAX_DOMAINS> {
    pub const fn new() -> Self {
        Self {
            streaks: [const { AtomicU32::new(0) }; MAX_DOMAINS],
            moves: AtomicU64::new(0),
        }
    }

    /// Next streak word after an answer from `core` (`PAIR_MOVE_STREAK` reached: due).
    #[inline]
    pub const fn advance(word: u32, core: u32) -> (u32, bool) {
        let tag = (core + 1) << 24;
        if word & 0xFF00_0000 != tag {
            return (tag | 1, PAIR_MOVE_STREAK <= 1);
        }
        let n = (word & 0x00FF_FFFF) + 1;
        if n >= PAIR_MOVE_STREAK {
            (tag, true)
        } else {
            (tag | n, false)
        }
    }

    /// Returns whether `core` is a valid program core when `spare` program cores exist (2..2+spare).
    #[inline]
    pub const fn is_program_core(core: u32, spare: u32) -> bool {
        spare >= 2 && core >= 2 && core < 2 + spare
    }

    /// Returns whether `home` is busier than the average program core and `to` is less busy.
    pub fn is_crowded(home: u32, to: u32, spare: u32, mut load: impl FnMut(u32) -> usize) -> bool {
        if home < 2 || home >= 2 + spare {
            return false;
        }
        let mut total = 0usize;
        for c in 2..2 + spare {
            total += load(c);
        }
        let mine = load(home);
        mine * spare as usize > total && load(to) < mine
    }

    /// Records an answer for `pd` (home core `home`) arriving from core `here`.
    /// Returns `Some(move_count)` when the task should move to `here`.
    pub fn record_answer(
        &self,
        pd: usize,
        home: u32,
        here: u32,
        movable: impl FnOnce() -> bool,
        crowded: impl FnOnce() -> bool,
    ) -> Option<u64> {
        let slot = self.streaks.get(pd)?;
        if home == here {
            slot.store(0, Ordering::Relaxed);
            return None;
        }
        let (word, due) = Self::advance(slot.load(Ordering::Relaxed), here);
        slot.store(word, Ordering::Relaxed);
        if !due || !movable() || !crowded() {
            return None;
        }
        Some(self.moves.fetch_add(1, Ordering::Relaxed) + 1)
    }

    #[inline]
    pub fn total_moves(&self) -> u64 {
        self.moves.load(Ordering::Relaxed)
    }
}

/// Validation failure when checking that an outgoing task's stack has been released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackReleaseError {
    StackNotReleased,
    FrameOutsideStack,
}

/// Verifies that the current `rsp` is outside `[kstack_top - kstack_bytes, kstack_top)`
/// and that the outgoing task's saved `frame` lies within `[bottom, top - SAVED_FRAME_BYTES]`.
#[inline]
pub const fn validate_stack_release(
    rsp: u64,
    kstack_top: u64,
    kstack_bytes: u64,
    frame: u64,
) -> Result<(), StackReleaseError> {
    let bottom = kstack_top.wrapping_sub(kstack_bytes);
    if rsp >= bottom && rsp < kstack_top {
        return Err(StackReleaseError::StackNotReleased);
    }
    if frame < bottom || frame > kstack_top.wrapping_sub(SAVED_FRAME_BYTES) {
        return Err(StackReleaseError::FrameOutsideStack);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_class_builtin_and_hint() {
        let policy = PriorityClassPolicy::new();
        for pd in INTERACTIVE_DOMAINS {
            assert_eq!(policy.class_of(pd), CLASS_INTERACTIVE);
        }
        assert_eq!(policy.class_of(0), CLASS_NORMAL);
        assert_eq!(policy.class_of(10), CLASS_NORMAL);
        assert_eq!(policy.class_of(42), CLASS_NORMAL);

        // Non-interactive caller cannot set priority hint.
        assert!(!policy.set_hint(10, 42));
        assert_eq!(policy.class_of(42), CLASS_NORMAL);

        // Interactive caller can nominate domain 42, and clear it with 0.
        assert!(policy.set_hint(3, 42));
        assert_eq!(policy.class_of(42), CLASS_INTERACTIVE);
        assert!(policy.set_hint(3, 0));
        assert_eq!(policy.class_of(42), CLASS_NORMAL);
    }

    #[test]
    fn priority_donation_only_interactive_to_normal_service() {
        let policy = PriorityClassPolicy::new();
        assert!(policy.should_donate(3, 12, false, false));
        assert!(!policy.should_donate(10, 12, false, false));
        assert!(!policy.should_donate(3, 1, false, false));
        assert!(!policy.should_donate(3, 12, true, false));
        assert!(!policy.should_donate(3, 12, false, true));
    }

    #[test]
    fn urgent_streak_yields_to_normal_after_limit() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut items = [0u64; 20];
        let mut normal = 99u64;
        for item in items.iter_mut() {
            q.urgent.try_push(item as *mut u64).unwrap();
        }
        q.runqueue.try_push(&mut normal as *mut u64).unwrap();

        for i in 0..URGENT_STREAK as usize {
            assert_eq!(q.take_queued(), &mut items[i] as *mut u64);
        }
        // After URGENT_STREAK interactive turns, the waiting normal task runs.
        assert_eq!(q.take_queued(), &mut normal as *mut u64);
        // Subsequent turns return to remaining interactive tasks.
        assert_eq!(q.take_queued(), &mut items[URGENT_STREAK as usize] as *mut u64);
    }

    #[test]
    fn sliced_keep_bounds_interactive_requeue_to_urgent() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut tasks = [0u64; 6];
        for i in 0..SLICED_KEEP as usize {
            let p = q
                .place_admitted(&mut tasks[i], 1000, false, true, 0, false, false, true)
                .unwrap();
            assert_eq!(p, AdmitPlacement::Urgent);
        }
        // Next sliced interactive task falls back to normal runqueue.
        let p = q
            .place_admitted(
                &mut tasks[SLICED_KEEP as usize],
                1000,
                false,
                true,
                0,
                false,
                false,
                true,
            )
            .unwrap();
        assert_eq!(p, AdmitPlacement::Normal);
    }

    #[test]
    fn place_admitted_tier_precedence_deadline_partner_urgent_normal() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut t1 = 1u64;
        let mut t2 = 2u64;
        let mut t3 = 3u64;
        let mut t4 = 4u64;

        assert_eq!(
            q.place_admitted(&mut t1, 500, true, false, 5_000, true, false, true),
            Ok(AdmitPlacement::Deadline)
        );
        assert_eq!(
            q.place_admitted(&mut t2, 500, true, false, 0, true, false, true),
            Ok(AdmitPlacement::Partner)
        );
        // Service down skips handoff slot and falls into urgent/normal.
        assert_eq!(
            q.place_admitted(&mut t3, 500, true, false, 0, true, true, true),
            Ok(AdmitPlacement::Urgent)
        );
        assert_eq!(
            q.place_admitted(&mut t4, 500, true, false, 0, false, false, false),
            Ok(AdmitPlacement::Normal)
        );
        assert!(q.has_queued());
        assert_eq!(q.load(true), 4);
    }

    #[test]
    fn pick_candidate_honors_edf_budget_and_exhaustion() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut dl = 1u64;
        let mut norm = 2u64;
        q.deadline.try_push(&mut dl, 1000).unwrap();
        q.runqueue.try_push(&mut norm).unwrap();

        // Budget not exhausted -> deadline runs before normal.
        assert_eq!(q.pick_candidate(ptr::null_mut), &mut dl as *mut u64);

        // Exhaust budget (>50% of 20_000_000 window).
        q.budget.switched(0, 1000, true);
        q.budget.switched(1, 15_000_000, false);
        assert!(q.budget.exhausted());

        q.deadline.try_push(&mut dl, 2000).unwrap();
        // Normal runs ahead of exhausted deadline; then deadline runs as fallback.
        assert_eq!(q.pick_candidate(ptr::null_mut), &mut norm as *mut u64);
        assert_eq!(q.pick_candidate(ptr::null_mut), &mut dl as *mut u64);
    }

    #[test]
    fn handoff_streak_and_lean_mode_cap() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut t = 1u64;
        q.handoff.store(&mut t, Ordering::Release);

        assert!(q.begin_tick_lean());
        for _ in 0..HANDOFF_STREAK {
            assert_eq!(q.consume_handoff_streak(), HandoffAction::RunNow);
        }
        // At streak == HANDOFF_STREAK, lean mode turns off and next handoff requeues.
        assert!(!q.begin_tick_lean());
        assert_eq!(q.consume_handoff_streak(), HandoffAction::Requeue);
        assert_eq!(q.consume_handoff_streak(), HandoffAction::RunNow);
    }

    #[test]
    fn should_preempt_checks_deadline_urgent_and_handoff() {
        let q: CoreQueues<u64, 64, 32> = CoreQueues::new();
        let mut t = 1u64;
        assert!(!q.should_preempt(true));

        q.urgent.try_push(&mut t).unwrap();
        assert!(q.should_preempt(true));
        assert!(!q.should_preempt(false));
        let _ = q.urgent.steal();

        q.handoff.store(&mut t, Ordering::Release);
        assert!(q.should_preempt(false));
        q.handoff.store(ptr::null_mut(), Ordering::Release);

        q.deadline.try_push(&mut t, 500).unwrap();
        assert!(q.should_preempt(false));
    }

    #[test]
    fn latency_tracker_records_and_snapshots() {
        let tracker: LatencyTracker<LATENCY_BUCKETS> = LatencyTracker::new();
        assert!(tracker.snapshot(CLASS_INTERACTIVE).is_none());

        tracker.record(CLASS_INTERACTIVE, 500);
        tracker.record(CLASS_INTERACTIVE, 2500);
        // Bogus huge TSC delta is ignored.
        tracker.record(CLASS_INTERACTIVE, MAX_LATENCY_CYCLES + 1);

        let snap = tracker.snapshot(CLASS_INTERACTIVE).unwrap();
        assert_eq!(snap.wakes, 2);
        assert_eq!(snap.avg_cycles, 1500);
        assert_eq!(snap.max_cycles, 2500);
        assert_eq!(snap.hist[0], 1);
        assert_eq!(snap.hist[2], 1);
    }

    #[test]
    fn switch_history_wraps_oldest_first_and_detects_null_rip() {
        let hist: SwitchHistory<2, 4> = SwitchHistory::new();
        for i in 1u64..=6 {
            assert!(hist.record(0, i, 0x1000 + i, 0x4000 + i, 0x2B, 0x202));
        }
        let mut seen = [0u64; 4];
        let mut idx = 0;
        hist.for_each_recent(0, |r| {
            seen[idx] = r.task_id;
            assert_eq!(r.cs, 0x2B);
            assert_eq!(r.rflags, 0x202);
            idx += 1;
        });
        assert_eq!(idx, 4);
        assert_eq!(seen, [3, 4, 5, 6]);
        assert!(!hist.record(1, 9, 0x2000, 0, 0x2B, 0x202));
    }

    #[test]
    fn active_domain_tracker_reports_second_summary() {
        let tracker = ActiveDomainTracker::new(2);
        assert!(tracker.note_dispatch(1, 0).is_none());
        assert!(tracker.note_dispatch(2, 5).is_none());
        assert!(tracker.note_dispatch(3, 10).is_none());
        let report = tracker.note_dispatch(4, 1000).unwrap();
        assert_eq!(report.tick, 1000);
        assert_eq!(report.second_distinct, 4);
        assert_eq!(report.switches, 4);
        assert!(report.window_peak >= 3);
        assert_eq!(report.domain_mask, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4));
    }

    #[test]
    fn align_entry_stack_and_forge_initial_frame() {
        assert_eq!(align_entry_stack(0x10000) % 16, 8);
        assert_eq!(align_entry_stack(0x10008), 0x10008);
        assert_eq!(align_entry_stack(align_entry_stack(0x10000)), align_entry_stack(0x10000));

        let frame = forge_initial_frame(0x401000, 0x7FFF_0008, USER_CS, USER_SS, INITIAL_RFLAGS);
        for i in 0..16 {
            assert_eq!(frame[i], 0);
        }
        assert_eq!(frame[16], 0x401000);
        assert_eq!(frame[17], USER_CS);
        assert_eq!(frame[18], INITIAL_RFLAGS);
        assert_eq!(frame[19], 0x7FFF_0008);
        assert_eq!(frame[20], USER_SS);
    }

    #[test]
    fn pack_yield_frame_maps_registers_and_iret() {
        let raw = [
            15, 14, 13, 12, // r15..r12
            3, 5, 0x5555,   // rbx, rbp, pkru
            9, 8, 10,       // r9, r8, r10
            2, 6, 7,        // rdx, rsi, rdi
            0xDEAD,         // slot 13 unused
            0x402000,       // user_rip
            0x202,          // user_rflags
            0x7FFF_1238,    // user_rsp
        ];
        let (frame, ctx) = pack_yield_frame(&raw, 42);
        assert_eq!(frame[0], 42); // rax
        assert_eq!(frame[2], 0x402000); // rcx = user_rip
        assert_eq!(frame[10], 0x202); // r11 = user_rflags
        assert_eq!(frame[15], 0); // dummy
        assert_eq!(frame[16], 0x402000); // iret rip
        assert_eq!(frame[17], USER_CS);
        assert_eq!(frame[18], 0x202);
        assert_eq!(frame[19], 0x7FFF_1238);
        assert_eq!(frame[20], USER_SS);
        assert_eq!(ctx.pkru, 0x5555);
        assert_eq!(ctx.rax, 42);
        assert_eq!(ctx.r15, 15);
    }

    #[test]
    fn canonical_address_and_iret_frame_check() {
        assert!(is_canonical(0x0000_7FFF_FFFF_FFFF));
        assert!(is_canonical(0xFFFF_8000_0000_0000));
        assert!(!is_canonical(0x0000_8000_0000_0000));
        assert!(!is_canonical(0xFFFF_7FFF_FFFF_FFFF));

        let info = IretFrameInfo::from_qwords([0x400000, USER_CS, 0x202, 0x7FFF_0008, USER_SS]);
        assert!(info.rip_canon && info.rsp_canon && info.rflags_bit1 && info.rflags_if);
    }

    #[test]
    fn validate_stack_release_enforces_bounds() {
        let top = 0x20000u64;
        let bytes = 0x10000u64;
        assert_eq!(validate_stack_release(0x30000, top, bytes, top - SAVED_FRAME_BYTES), Ok(()));
        assert_eq!(
            validate_stack_release(0x18000, top, bytes, top - SAVED_FRAME_BYTES),
            Err(StackReleaseError::StackNotReleased)
        );
        assert_eq!(
            validate_stack_release(0x30000, top, bytes, top - 8),
            Err(StackReleaseError::FrameOutsideStack)
        );
    }

    #[test]
    fn branch_barrier_and_polling_and_samplers() {
        let bb: BranchBarrierTracker<4> = BranchBarrierTracker::new();
        assert!(!bb.should_flush(0, 10, |pd| pd >= 10));
        assert!(bb.should_flush(0, 1, |pd| pd >= 10));
        assert!(!bb.should_flush(0, 2, |pd| pd >= 10));

        let poll: CorePollingState<4> = CorePollingState::new();
        assert!(poll.needs_ipi(1));
        poll.set(1, true);
        assert!(!poll.needs_ipi(1));
        poll.set(1, false);
        assert!(poll.needs_ipi(1));

        let sampler: TaskEventSampler<4> = TaskEventSampler::new();
        let (log, g, own) = sampler.record(2);
        assert!(log && g == 1 && own == 1);

        let budget = LogBudget::new(2);
        assert!(budget.try_consume());
        assert!(budget.try_consume());
        assert!(!budget.try_consume());

        let yield_cnt = AtomicU64::new(0);
        for _ in 0..4 {
            assert_eq!(sample_yield_log(&yield_cnt), YieldLogAction::Detail);
        }
        assert_eq!(sample_yield_log(&yield_cnt), YieldLogAction::Suppress);
        assert_eq!(sample_yield_log(&yield_cnt), YieldLogAction::Suppress);
        assert_eq!(sample_yield_log(&yield_cnt), YieldLogAction::Suppress);
        assert_eq!(
            sample_yield_log(&yield_cnt),
            YieldLogAction::Summary {
                count: 8,
                suppressed: 4
            }
        );
    }

    #[test]
    fn task_context_initial_and_apply_yield_frame() {
        let mut ctx: TaskContext<()> = TaskContext::new_initial(
            0x401000,
            0x7FFF_0008,
            initial_selectors(true, 0x08, 0x10),
            0xAAAA,
            7,
            ptr::null(),
            0x9000,
        );
        assert_eq!(ctx.rip, 0x401000);
        assert_eq!(ctx.cs, USER_CS);
        assert_eq!(ctx.ss, USER_SS);
        assert_eq!(ctx.pd_id, 7);
        assert_eq!(ctx.kstack_top, 0x9000);

        let raw = [15, 14, 13, 12, 3, 5, 0x5555, 9, 8, 10, 2, 6, 7, 0, 0x402000, 0x202, 0x7FFF_1238];
        let frame = ctx.apply_yield_frame(&raw, 99, 0x8F00);
        assert_eq!(frame[0], 99);
        assert_eq!(ctx.rax, 99);
        assert_eq!(ctx.rip, 0x402000);
        assert_eq!(ctx.kstack_top, 0x8F00);
        assert_eq!(ctx.pkru, 0x5555);
    }

    #[test]
    fn wake_proof_state_lifecycle_and_idle_wait_state() {
        let proof: WakeProofState<u64, 8> = WakeProofState::new();
        let mut cur = 1u64;
        let mut t1 = 2u64;
        let mut t2 = 3u64;
        let drained = [&mut t1 as *mut u64, &mut t2 as *mut u64];
        let mut di = 0usize;

        // Non-BSP is ignored.
        assert!(proof.begin(1, &mut cur, || ptr::null_mut(), |_| {}).is_none());
        // BSP transitions 0 -> 1 and holds 2 tokens.
        let held = proof
            .begin(
                0,
                &mut cur,
                || {
                    if di < drained.len() {
                        let p = drained[di];
                        di += 1;
                        p
                    } else {
                        ptr::null_mut()
                    }
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(held, 2);
        assert_eq!(proof.pending_wake_task(), Some(&mut cur as *mut u64));
        proof.mark_woken();
        assert!(proof.pending_wake_task().is_none());

        let mut restored = 0usize;
        assert_eq!(
            proof.finish(&mut cur, |_| {
                restored += 1;
                true
            }),
            Some(2)
        );
        assert_eq!(restored, 2);
        assert!(proof.finish(&mut cur, |_| true).is_none());

        // IdleWaitState bounds rechecks and polls partner once.
        let mut idle = IdleWaitState::new();
        assert!(idle.should_lean_first_look(true));
        assert!(idle.take_partner_poll(true));
        assert!(!idle.take_partner_poll(true));
        for _ in 0..IDLE_RECHECK_LIMIT {
            assert!(idle.should_recheck(true));
        }
        assert!(!idle.should_recheck(true));
    }

    #[test]
    fn select_candidate_bounded_and_handoff_with_and_fpu_tracker() {
        let mut a = 1u64;
        let mut b = 2u64;
        let mut c = 3u64;
        let queue = [&mut b as *mut u64, &mut c as *mut u64];
        let mut qi = 0usize;
        let (picked, exhausted) = select_candidate_bounded(
            &mut a as *mut u64,
            4,
            || {
                if qi < queue.len() {
                    let p = queue[qi];
                    qi += 1;
                    p
                } else {
                    ptr::null_mut()
                }
            },
            |p| {
                if p == &mut c as *mut u64 {
                    CandidateVerdict::Accept
                } else {
                    CandidateVerdict::Reject
                }
            },
        );
        assert_eq!(picked, &mut c as *mut u64);
        assert_eq!(exhausted, None);

        // Exhaustion cap returns null and reject count.
        let (picked, exhausted) = select_candidate_bounded(
            &mut a as *mut u64,
            3,
            || &mut a as *mut u64,
            |_| CandidateVerdict::Reject,
        );
        assert!(picked.is_null());
        assert_eq!(exhausted, Some(3));

        // take_handoff_with handles Ready, ServiceDown, and Drop.
        let cq: CoreQueues<u64, 16, 8> = CoreQueues::new();
        cq.handoff.store(&mut a, Ordering::Release);
        assert_eq!(cq.take_handoff_with(|_| HandoffCheck::Ready), (&mut a as *mut u64, true));
        cq.handoff.store(&mut b, Ordering::Release);
        assert_eq!(cq.take_handoff_with(|_| HandoffCheck::ServiceDown), (ptr::null_mut(), false));
        assert_eq!(cq.runqueue.steal(), &mut b as *mut u64);
        cq.handoff.store(&mut c, Ordering::Release);
        assert_eq!(cq.take_handoff_with(|_| HandoffCheck::Drop), (ptr::null_mut(), false));

        // FpuLoadedTracker + OnceFlag.
        let fpu: FpuLoadedTracker<u64, 4> = FpuLoadedTracker::new();
        assert!(fpu.needs_restore(0, &mut a));
        fpu.set_core(0, &mut a);
        assert!(!fpu.needs_restore(0, &mut a));
        fpu.clear_task(&mut a);
        assert!(fpu.needs_restore(0, &mut a));

        let once = OnceFlag::new();
        assert!(once.trigger());
        assert!(!once.trigger());

        // SchedSyscallOp, remote_wake_target, take_if_set, and HexBytes32.
        assert_eq!(SchedSyscallOp::decode(1, 0), Some(SchedSyscallOp::SetDeadlineUs(0)));
        assert_eq!(SchedSyscallOp::decode(1, 10), Some(SchedSyscallOp::SetDeadlineUs(deadline::PERIOD_MIN_US)));
        assert_eq!(SchedSyscallOp::decode(2, 42), Some(SchedSyscallOp::SetPriorityHint(42)));
        assert_eq!(SchedSyscallOp::decode(99, 0), None);

        let flag = AtomicBool::new(true);
        assert!(take_if_set(&flag));
        assert!(!take_if_set(&flag));

        let blocked_remote = task_ownership::Snapshot {
            phase: task_ownership::Phase::Attached,
            owner_core: Some(2),
            blocked: true,
            pending: false,
            fault_blocked: false,
            exited: false,
        };
        assert_eq!(remote_wake_target(blocked_remote, 0), Some(2));
        assert_eq!(remote_wake_target(blocked_remote, 2), None);
        assert!(is_valid_pd_ref(false, 5, 64));
        assert!(!is_valid_pd_ref(true, 5, 64));
        assert!(!is_valid_pd_ref(false, 64, 64));
    }

    #[test]
    fn pair_affinity_streak_and_crowding_policy() {
        let tracker: PairAffinityTracker<16> = PairAffinityTracker::new();
        assert!(!PairAffinityTracker::<16>::is_program_core(2, 1));
        assert!(PairAffinityTracker::<16>::is_program_core(2, 2));
        assert!(PairAffinityTracker::<16>::is_program_core(3, 2));
        assert!(!PairAffinityTracker::<16>::is_program_core(4, 2));

        // Crowding: core 2 has load 5, core 3 has load 1 -> average 3, core 2 crowded & core 3 quieter.
        assert!(PairAffinityTracker::<16>::is_crowded(2, 3, 2, |c| if c == 2 { 5 } else { 1 }));
        assert!(!PairAffinityTracker::<16>::is_crowded(3, 2, 2, |c| if c == 2 { 5 } else { 1 }));

        // Alternating cores never trigger a move.
        for i in 0..PAIR_MOVE_STREAK * 2 {
            let core = if i % 2 == 0 { 3 } else { 4 };
            assert!(tracker.record_answer(5, 2, core, || true, || true).is_none());
        }

        // PAIR_MOVE_STREAK consecutive answers from core 3 trigger move #1.
        for _ in 0..(PAIR_MOVE_STREAK - 1) {
            assert!(tracker.record_answer(5, 2, 3, || true, || true).is_none());
        }
        assert_eq!(tracker.record_answer(5, 2, 3, || true, || true), Some(1));
        assert_eq!(tracker.total_moves(), 1);
    }
}
