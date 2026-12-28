// SPDX-License-Identifier: GPL-3.0-only
//! Threads of a Windows process in one cell (what DXVK and every game need).
//!
//! The cell has one vCPU. Each Windows thread is a saved register file, an FXSAVE area
//! and a TEB; the host switches between them when the running thread blocks in a system
//! call (a wait, a sleep, its end), when it yields, and at the vCPU's time slices. A wait
//! that nothing can end before its timeout sleeps in the host. One thread runs at a time,
//! so the guest's own atomics and locks see a single processor (the PEB says so).
//!
//! NT side (`nt::syscall`): NtCreateThreadEx, NtTerminateThread, NtResumeThread,
//! NtSuspendThread, events, semaphores, mutants, NtWaitForSingleObject,
//! NtWaitForMultipleObjects, NtDelayExecution, NtYieldExecution and the thread alerts
//! behind Wine's RtlWaitOnAddress (critical sections, SRW locks, condition variables).
use crate::cell::{self, Access, PAGE};
use crate::nt::{self, Object, STATUS_ACCESS_VIOLATION, STATUS_INVALID_HANDLE, STATUS_SUCCESS};
use crate::process::{self, Host, Stop, WinProcess, PROCESS_ID, TEB_PAGES};
use crate::win32::{self, Outcome};
use alloc::boxed::Box;
use alloc::vec::Vec;
use drag_vmm::vmm::Vcpu;
use sex_pdx::vm::Regs;

pub const STATUS_TIMEOUT: u64 = 0x102;
pub const STATUS_ALERTED: u64 = 0x101;
pub const STATUS_USER_APC: u64 = 0xC0;
pub const STATUS_ABANDONED: u64 = 0x80;
pub const STATUS_INVALID_PARAMETER: u64 = 0xC000_000D;
pub const STATUS_NO_MEMORY: u64 = 0xC000_0017;
pub const STATUS_SEMAPHORE_LIMIT_EXCEEDED: u64 = 0xC000_0047;
pub const STATUS_MUTANT_NOT_OWNED: u64 = 0xC000_0046;
pub const STATUS_OBJECT_TYPE_MISMATCH: u64 = 0xC000_0024;
pub const STATUS_INVALID_CID: u64 = 0xC000_000B;
/// The pseudo handle of the calling thread.
pub const CURRENT_THREAD: u64 = u64::MAX - 1;
/// Stacks and TEBs of threads the program starts are placed from here up.
pub const THREAD_AREA: u64 = 0x0000_7FF6_0000_0000;
const DEFAULT_STACK: u64 = 1 << 20;
const MAX_STACK: u64 = 64 << 20;
pub const MAX_THREADS: usize = 256;
const MAX_WAIT_OBJECTS: usize = 64;

/// What a waiting thread waits for. `deadline` is in the host's milliseconds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Sync objects (indices into `NtState::sync`); `all`: every one, else any one.
    Objects { objects: Vec<usize>, all: bool, deadline: Option<u64> },
    Delay { deadline: u64 },
    /// NtWaitForAlertByThreadId.
    Alert { deadline: Option<u64> },
    /// Only the host can end it (`Host::callback_again`): the thread asks again at
    /// `deadline`, or at once when no other thread can run.
    Host { deadline: u64 },
}

/// How long a thread keeps asking the host without sleeping in between.
const ASK_AT_ONCE_MS: u64 = 8;

/// A wait that took `LONG_WAIT_MS` or longer: which thread, what kind (0 a delay, 1 an
/// alert, 2 objects; `object` is the first one's index), the time limit asked for, how
/// long it took, and how it ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongWait { pub thread: u32, pub kind: u8, pub object: usize, pub asked: Option<u64>, pub ms: u64, pub status: u64 }
pub const LONG_WAIT_MS: u64 = 100;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Run { Running, Ready, Waiting(Wait), Done }

pub struct Thread {
    pub id: u32,
    pub teb: u64,
    /// The registers to continue with (not kept current while the thread runs).
    pub regs: Regs,
    pub fx: Box<[u8; 512]>,
    pub run: Run,
    pub exit_code: u32,
    pub suspended: u32,
    /// An alert (NtAlertThreadByThreadId) that arrived before the wait.
    pub alerted: bool,
    /// When the thread's wait began, in the host's milliseconds.
    pub wait_since: u64,
    /// Since when the thread asks the host for the end of the same call.
    pub asking_since: Option<u64>,
    /// The sync object that says "this thread has ended".
    pub object: usize,
}

/// What handles of events, semaphores, mutants and threads name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sync {
    Event { manual: bool, signaled: bool },
    Semaphore { count: u32, max: u32 },
    /// A waitable timer: signaled from `due` (host milliseconds) on; `period` in ms repeats it.
    Timer { manual: bool, signaled: bool, due: Option<u64>, period: u32 },
    Mutant { owner: Option<u32>, depth: u32, abandoned: bool },
    Thread { id: u32, done: bool },
}

fn fresh_fx() -> Box<[u8; 512]> {
    let mut fx = Box::new([0u8; 512]);
    fx[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
    fx[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
    fx[28..32].copy_from_slice(&0xFFFFu32.to_le_bytes());
    fx
}

/// The first thread: the one the process was loaded with.
pub fn main_thread(nt: &mut nt::NtState) -> Thread {
    nt.sync.push(Sync::Thread { id: process::THREAD_ID, done: false });
    Thread { id: process::THREAD_ID, teb: process::TEB_VA, regs: Regs::default(), fx: fresh_fx(), run: Run::Running, exit_code: 0, suspended: 0, alerted: false, wait_since: 0, asking_since: None, object: nt.sync.len() - 1 }
}

/// Fills a fresh TEB: the fields Windows code reads directly and those Wine's Unix half
/// sets (virtual.c `init_teb`).
pub fn init_teb(cell: &mut cell::Cell, teb: u64, stack_top: u64, stack_base: u64, tid: u32) -> Option<()> {
    for (offset, value) in [
        (win32::TEB_EXCEPTION_LIST, u64::MAX),
        (win32::TEB_STACK_BASE, stack_top),
        (win32::TEB_STACK_LIMIT, stack_base),
        (win32::TEB_SELF, teb),
        (win32::TEB_PROCESS_ID, PROCESS_ID as u64),
        (win32::TEB_THREAD_ID, tid as u64),
        (win32::TEB_PEB, process::PEB_VA),
        (0x1478, stack_base),       // DeallocationStack
        (0x2C8, teb + 0x290),       // ActivationContextStackPointer
        (0x298, teb + 0x298),       // ActivationContextStack.FrameListCache.Flink
        (0x2A0, teb + 0x298),       // ...Blink
        (0x1260, teb + 0x1268),     // StaticUnicodeString.Buffer
        (0x7D8, PROCESS_ID as u64), // RealClientId
        (0x7E0, tid as u64),
    ] { cell.write_u64(teb + offset, value)?; }
    cell.write_u32(teb + 0x1258, 522 << 16) // StaticUnicodeString.MaximumLength
}

/// A relative (negative, 100 ns units) or absolute (FILETIME) NT timeout as a deadline
/// in the host's milliseconds. `va` 0 is "for ever".
fn deadline(p: &WinProcess, va: u64, now: u64) -> Result<Option<u64>, u64> {
    if va == 0 { return Ok(None); }
    let mut b = [0u8; 8];
    p.cell.read_user(va, &mut b).ok_or(STATUS_ACCESS_VIOLATION)?;
    let t = i64::from_le_bytes(b);
    if t == i64::MIN { return Ok(None); }
    Ok(Some(if t < 0 { now + (t.unsigned_abs()).div_ceil(10_000) } else { (t as u64).saturating_sub(nt::EPOCH_FILETIME) / 10_000 }))
}

impl WinProcess {
    pub fn thread(&self) -> &Thread { &self.threads[self.current] }
    /// The running thread's TEB.
    pub fn teb(&self) -> u64 { self.threads[self.current].teb }
    pub fn live_threads(&self) -> usize { self.threads.iter().filter(|t| t.run != Run::Done).count() }

    fn sync_of(&self, handle: u64) -> Result<usize, u64> {
        if handle == CURRENT_THREAD { return Ok(self.thread().object); }
        match self.nt.handles.get(&handle) { Some(Object::Sync(i)) => Ok(*i), Some(_) => Err(STATUS_OBJECT_TYPE_MISMATCH), None => Err(STATUS_INVALID_HANDLE) }
    }
    fn thread_of(&self, handle: u64) -> Result<usize, u64> {
        let s = self.sync_of(handle)?;
        match self.nt.sync[s] { Sync::Thread { id, .. } => self.threads.iter().position(|t| t.id == id).ok_or(STATUS_INVALID_HANDLE), _ => Err(STATUS_OBJECT_TYPE_MISMATCH) }
    }

    /// Can thread `tid` take `object` now?
    fn ready(&self, object: usize, tid: u32) -> bool {
        match &self.nt.sync[object] {
            Sync::Event { signaled, .. } => *signaled,
            Sync::Semaphore { count, .. } => *count > 0,
            Sync::Timer { signaled, .. } => *signaled,
            Sync::Mutant { owner, .. } => owner.is_none() || *owner == Some(tid),
            Sync::Thread { done, .. } => *done,
        }
    }
    /// Takes `object` for `tid` (after `ready`). True when the mutant was abandoned.
    fn take(&mut self, object: usize, tid: u32) -> bool {
        match &mut self.nt.sync[object] {
            Sync::Event { manual, signaled } => { if !*manual { *signaled = false; } false }
            Sync::Semaphore { count, .. } => { *count -= 1; false }
            Sync::Timer { manual, signaled, .. } => { if !*manual { *signaled = false; } false }
            Sync::Mutant { owner, depth, abandoned } => { *owner = Some(tid); *depth += 1; core::mem::take(abandoned) }
            Sync::Thread { .. } => false,
        }
    }

    /// Signals the timers that are due at `now`; a periodic one is set again.
    fn fire_timers(&mut self, now: u64) {
        for i in 0..self.nt.timers.len() {
            if let Sync::Timer { signaled, due, period, .. } = &mut self.nt.sync[self.nt.timers[i]] {
                if let Some(d) = *due { if now >= d { *signaled = true; *due = (*period > 0).then(|| d.max(now.saturating_sub(*period as u64)) + *period as u64); } }
            }
        }
    }
    /// The soonest time a set timer is due.
    fn next_timer(&self) -> Option<u64> {
        self.nt.timers.iter().filter_map(|&i| match &self.nt.sync[i] { Sync::Timer { due, .. } => *due, _ => None }).min()
    }

    /// The status thread `t`'s wait ends with at time `now`, if it ends.
    fn poll(&mut self, t: usize, now: u64) -> Option<u64> {
        let tid = self.threads[t].id;
        let Run::Waiting(wait) = self.threads[t].run.clone() else { return None };
        match wait {
            Wait::Delay { deadline } | Wait::Host { deadline } => (now >= deadline).then_some(STATUS_SUCCESS),
            Wait::Alert { deadline } => {
                if core::mem::take(&mut self.threads[t].alerted) { return Some(STATUS_ALERTED); }
                deadline.is_some_and(|d| now >= d).then_some(STATUS_TIMEOUT)
            }
            Wait::Objects { objects, all, deadline } => {
                if all {
                    if objects.iter().all(|&o| self.ready(o, tid)) {
                        let mut abandoned = false;
                        for &o in &objects { abandoned |= self.take(o, tid); }
                        return Some(if abandoned { STATUS_ABANDONED } else { STATUS_SUCCESS });
                    }
                } else if let Some(i) = objects.iter().position(|&o| self.ready(o, tid)) {
                    let abandoned = self.take(objects[i], tid);
                    return Some(if abandoned { STATUS_ABANDONED } else { STATUS_SUCCESS } + i as u64);
                }
                deadline.is_some_and(|d| now >= d).then_some(STATUS_TIMEOUT)
            }
        }
    }

    /// Starts the running thread's wait: its status at once, or a switch away from it.
    fn wait(&mut self, wait: Wait, host: &mut impl Host) -> Outcome {
        let t = self.current;
        self.threads[t].run = Run::Waiting(wait);
        let now = host.now_ms();
        self.threads[t].wait_since = now;
        match self.poll(t, now) {
            Some(status) => { self.threads[t].run = Run::Running; Outcome::Return(status) }
            // The status goes into RAX when the wait ends (`schedule`).
            None => Outcome::Switch(0),
        }
    }

    /// Ends thread `t`: whoever waits for it can go on, its mutants are abandoned.
    fn end_thread(&mut self, t: usize, code: u32) {
        let (tid, object) = (self.threads[t].id, self.threads[t].object);
        self.threads[t].run = Run::Done;
        self.threads[t].exit_code = code;
        self.nt.sync[object] = Sync::Thread { id: tid, done: true };
        for s in self.nt.sync.iter_mut() {
            if let Sync::Mutant { owner, depth, abandoned } = s { if *owner == Some(tid) { *owner = None; *depth = 0; *abandoned = true; } }
        }
    }

    /// The running thread stopped running (`Run` says why) or its time slice ended:
    /// saves it, picks the next thread that can run and loads it. Sleeps in the host
    /// while every thread waits. `regs` are the running thread's, then the next one's.
    pub(crate) fn schedule(&mut self, cpu: &mut impl Vcpu, host: &mut impl Host, regs: &mut Regs) -> Result<(), Stop> {
        let from = self.current;
        self.threads[from].regs = *regs;
        if self.threads[from].run == Run::Running { self.threads[from].run = Run::Ready; }
        let n = self.threads.len();
        let next = loop {
            let now = host.now_ms();
            self.fire_timers(now);
            for t in 0..n {
                if self.threads[t].suspended == 0 {
                    let waiting = match &self.threads[t].run {
                        Run::Waiting(Wait::Delay { deadline }) => Some((0u8, 0usize, Some(*deadline))),
                        Run::Waiting(Wait::Alert { deadline }) => Some((1, 0, *deadline)),
                        Run::Waiting(Wait::Objects { objects, deadline, .. }) => Some((2, objects.first().copied().unwrap_or(0), *deadline)),
                        _ => None,
                    };
                    if let Some(status) = self.poll(t, now) {
                        // A wait that took long is told to the host, for its log.
                        let ms = now.saturating_sub(self.threads[t].wait_since);
                        if let (Some((kind, object, deadline)), true) = (waiting, ms >= LONG_WAIT_MS) {
                            let asked = deadline.map(|d| d.saturating_sub(self.threads[t].wait_since));
                            host.long_wait(LongWait { thread: self.threads[t].id, kind, object, asked, ms, status });
                        }
                        self.threads[t].regs.rax = status;
                        self.threads[t].run = Run::Ready;
                    }
                }
            }
            // Round robin, starting after the thread that ran.
            if let Some(t) = (1..=n).map(|i| (from + i) % n).find(|&t| self.threads[t].run == Run::Ready && self.threads[t].suspended == 0) { break t; }
            if self.live_threads() == 0 { return Err(Stop::Exited(self.threads[from].exit_code)); }
            // The next thread that waits for the host asks again now: a sleep would round
            // its wait up to a whole millisecond.
            if let Some(t) = (1..=n).map(|i| (from + i) % n).find(|&t| self.asks_at_once(t, now)) {
                if !host.keep_going() { return Err(Stop::Host); }
                self.threads[t].regs.rax = STATUS_SUCCESS;
                break t;
            }
            // Every thread waits. Without a timeout among them nothing can end the wait.
            let soonest = self.threads.iter().filter(|t| t.suspended == 0).filter_map(|t| match &t.run {
                Run::Waiting(Wait::Delay { deadline } | Wait::Host { deadline }) => Some(*deadline),
                Run::Waiting(Wait::Alert { deadline }) | Run::Waiting(Wait::Objects { deadline, .. }) => *deadline,
                _ => None,
            }).chain(self.next_timer()).min();
            let Some(soonest) = soonest else { return Err(Stop::Deadlock) };
            host.sleep(soonest.saturating_sub(now).clamp(1, 50) as u32);
            if !host.keep_going() { return Err(Stop::Host); }
        };
        self.threads[next].run = Run::Running;
        if next != from {
            self.counters.switches += 1;
            if let Some(fx) = cpu.fx_state() {
                *self.threads[from].fx = *fx;
                *fx = *self.threads[next].fx;
            }
            self.current = next;
        }
        let r = self.threads[next].regs;
        let mut st = self.cell.user_state(r.rip, r.rsp, self.threads[next].teb);
        st.regs = r;
        cpu.set_state(&st).map_err(Stop::Hypervisor)?;
        *regs = st.regs;
        Ok(())
    }

    fn asks_at_once(&self, t: usize, now: u64) -> bool {
        let t = &self.threads[t];
        t.suspended == 0 && matches!(t.run, Run::Waiting(Wait::Host { .. }))
            && t.asking_since.is_some_and(|since| now.saturating_sub(since) < ASK_AT_ONCE_MS)
    }

    /// Whether another thread could run now, or waits for the host too: then a host call
    /// of the running thread must not wait.
    pub(crate) fn others_want_to_run(&self, now: u64) -> bool {
        self.threads.iter().enumerate().any(|(i, t)| i != self.current && t.suspended == 0 && match &t.run {
            Run::Ready | Run::Waiting(Wait::Host { .. }) => true,
            Run::Waiting(Wait::Delay { deadline }) => now >= *deadline,
            Run::Waiting(Wait::Alert { deadline }) => t.alerted || deadline.is_some_and(|d| now >= d),
            Run::Waiting(Wait::Objects { objects, all, deadline }) => deadline.is_some_and(|d| now >= d)
                || if *all { objects.iter().all(|&o| self.ready(o, t.id)) } else { objects.iter().any(|&o| self.ready(o, t.id)) },
            Run::Running | Run::Done => false,
        })
    }

    /// The running thread asks the host again after `ms`, or sooner when no other thread
    /// can run (its registers stay as they are, but for RAX).
    pub(crate) fn pause(&mut self, ms: u32, cpu: &mut impl Vcpu, host: &mut impl Host, regs: &mut Regs) -> Result<(), Stop> {
        let t = self.current;
        let now = host.now_ms();
        self.threads[t].wait_since = now;
        self.threads[t].asking_since.get_or_insert(now);
        self.threads[t].run = Run::Waiting(Wait::Host { deadline: now + ms as u64 });
        self.schedule(cpu, host, regs)
    }

    /// The vCPU's time slice ended: another thread that can run gets the next one.
    pub(crate) fn time_slice(&mut self, cpu: &mut impl Vcpu, host: &mut impl Host, regs: &mut Regs) -> Result<bool, Stop> {
        if self.threads.len() < 2 { return Ok(false); }
        let now = host.now_ms();
        let cur = self.current;
        let other = (0..self.threads.len()).any(|t| t != cur && self.threads[t].suspended == 0 && match &self.threads[t].run {
            Run::Ready => true,
            Run::Waiting(Wait::Delay { deadline } | Wait::Host { deadline }) => now >= *deadline,
            Run::Waiting(Wait::Alert { deadline }) | Run::Waiting(Wait::Objects { deadline, .. }) => deadline.is_some_and(|d| now >= d),
            _ => false,
        });
        if !other { return Ok(false); }
        self.schedule(cpu, host, regs)?;
        Ok(true)
    }

    fn new_handle(&mut self, object: usize) -> u64 { self.nt.handle(Object::Sync(object)) }
    fn new_sync(&mut self, out: u64, s: Sync) -> u64 {
        self.nt.sync.push(s);
        let h = self.new_handle(self.nt.sync.len() - 1);
        if self.cell.write_user(out, &h.to_le_bytes()).is_some() { STATUS_SUCCESS } else { self.nt.handles.remove(&h); STATUS_ACCESS_VIOLATION }
    }
    fn put32(&mut self, va: u64, v: u32) { if va != 0 { let _ = self.cell.write_user(va, &v.to_le_bytes()); } }

    /// NtCreateThreadEx: a stack, a TEB and a register file that starts in Wine's
    /// `LdrInitializeThunk` and continues at `RtlUserThreadStart(start, param)`, as
    /// Wine's Unix half starts a thread. Outside Wine (no ntdll in the cell) the thread
    /// starts at `start(param)` and ends when that returns.
    fn create_thread(&mut self, out: u64, start: u64, param: u64, flags: u64, reserve: u64, attrs: u64) -> u64 {
        if self.threads.len() >= MAX_THREADS { return STATUS_NO_MEMORY; }
        // Never under 1 MiB: Wine's thread start clears the 0xF0000 bytes below its first
        // frame whatever size was asked for (its own Unix half has the same minimum).
        let stack = reserve.checked_next_multiple_of(0x1_0000).unwrap_or(MAX_STACK).clamp(DEFAULT_STACK, MAX_STACK);
        let bytes = stack + TEB_PAGES * PAGE + 0x1_0000;
        let mut base = THREAD_AREA;
        while self.cell.is_taken(base, bytes) { base += 0x10_0000; if base >= process::STACK_TOP - (256 << 20) { return STATUS_NO_MEMORY; } }
        // [stack][guard gap, unmapped][TEB]
        let (stack_top, teb) = (base + stack, base + stack + 0x1_0000);
        if self.cell.map(base, stack / PAGE, Access::USER_RW).is_err() || self.cell.map(teb, TEB_PAGES, Access::USER_RW).is_err() { return STATUS_NO_MEMORY; }
        let tid = self.next_thread_id;
        self.next_thread_id += 4;
        if init_teb(&mut self.cell, teb, stack_top, base, tid).is_none() { return STATUS_NO_MEMORY; }
        let mut regs = Regs { rflags: cell::USER_RFLAGS, ..Regs::default() };
        match (self.export("LdrInitializeThunk"), self.export("RtlUserThreadStart")) {
            (Some(init), Some(thread_start)) => {
                let ctx_va = (stack_top - 0x1000 - win32::CONTEXT_SIZE) & !0xF;
                let mut first = Regs { rip: thread_start, rsp: ((stack_top - 0x2000) & !0xF) - 8, rflags: cell::USER_RFLAGS, ..Regs::default() };
                { let g = &mut first; g.rcx = start; g.rdx = param; }
                let mut c = [0u8; win32::CONTEXT_SIZE as usize];
                win32::write_context(&mut c, &first);
                if self.cell.write_user(ctx_va, &c).is_none() { return STATUS_NO_MEMORY; }
                regs.rip = init;
                regs.rsp = ((ctx_va - 0x100 - 0x20) & !0xF) - 8;
                { let g = &mut regs; g.rcx = ctx_va; }
            }
            // Threads start in Wine's ntdll; a process without it has one thread.
            _ => return 0xC000_00BB, // STATUS_NOT_SUPPORTED
        }
        self.nt.sync.push(Sync::Thread { id: tid, done: false });
        let object = self.nt.sync.len() - 1;
        let handle = self.new_handle(object);
        if self.cell.write_user(out, &handle.to_le_bytes()).is_none() { return STATUS_ACCESS_VIOLATION; }
        // PS_ATTRIBUTE_LIST: where the caller wants the client id and the TEB address.
        if attrs != 0 {
            let mut len = [0u8; 8];
            if self.cell.read_user(attrs, &mut len).is_some() {
                let count = (u64::from_le_bytes(len).saturating_sub(8) / 32).min(8);
                for i in 0..count {
                    let mut a = [0u8; 32];
                    if self.cell.read_user(attrs + 8 + 32 * i, &mut a).is_none() { break; }
                    let (kind, to) = (u64::from_le_bytes(a[0..8].try_into().unwrap()), u64::from_le_bytes(a[16..24].try_into().unwrap()));
                    match kind & 0xFFFF {
                        3 => { let _ = self.cell.write_user(to, &(PROCESS_ID as u64).to_le_bytes()); let _ = self.cell.write_user(to + 8, &(tid as u64).to_le_bytes()); }
                        4 => { let _ = self.cell.write_user(to, &teb.to_le_bytes()); }
                        _ => {}
                    }
                }
            }
        }
        const THREAD_CREATE_FLAGS_CREATE_SUSPENDED: u64 = 1;
        self.threads.push(Thread { id: tid, teb, regs, fx: fresh_fx(), run: Run::Ready, exit_code: 0x103, suspended: (flags & THREAD_CREATE_FLAGS_CREATE_SUSPENDED != 0) as u32, alerted: false, wait_since: 0, asking_since: None, object });
        STATUS_SUCCESS
    }

    /// The thread and synchronisation system calls. None: `name` is not one of them.
    pub(crate) fn thread_syscall(&mut self, name: &str, a: &[u64; 12], host: &mut impl Host) -> Option<Outcome> {
        let now = host.now_ms();
        let status = |r: Result<u64, u64>| Outcome::Return(r.unwrap_or_else(|e| e));
        Some(match name {
            "NtCreateThreadEx" => Outcome::Return(self.create_thread(a[0], a[4], a[5], a[6], a[9], a[10])),
            "NtTerminateThread" => {
                let t = if a[0] == 0 { Ok(self.current) } else { self.thread_of(a[0]) };
                match t {
                    Err(e) => Outcome::Return(e),
                    Ok(t) => {
                        self.end_thread(t, a[1] as u32);
                        if self.live_threads() == 0 { Outcome::Stop(Stop::Exited(a[1] as u32)) } else if t == self.current { Outcome::Switch(0) } else { Outcome::Return(STATUS_SUCCESS) }
                    }
                }
            }
            "NtResumeThread" | "NtSuspendThread" => status(self.thread_of(a[0]).map(|t| {
                let before = self.threads[t].suspended;
                self.threads[t].suspended = if name == "NtResumeThread" { before.saturating_sub(1) } else { before + 1 };
                self.put32(a[1], before);
                STATUS_SUCCESS
            })),
            "NtYieldExecution" => if self.threads.len() > 1 { Outcome::Switch(STATUS_SUCCESS) } else { Outcome::Return(0x4000_0024) /* STATUS_NO_YIELD_PERFORMED */ },
            "NtDelayExecution" => match deadline(self, a[1], now) {
                Err(e) => Outcome::Return(e),
                Ok(None) => Outcome::Return(STATUS_INVALID_PARAMETER),
                // A zero sleep is a yield; alone it returns at once.
                Ok(Some(d)) if d <= now => if self.threads.len() > 1 { Outcome::Switch(STATUS_SUCCESS) } else { Outcome::Return(STATUS_SUCCESS) },
                Ok(Some(d)) if self.threads.len() == 1 => { host.sleep((d - now).min(u32::MAX as u64) as u32); Outcome::Return(STATUS_SUCCESS) }
                Ok(Some(d)) => self.wait(Wait::Delay { deadline: d }, host),
            },
            "NtCreateEvent" => Outcome::Return(self.new_sync(a[0], Sync::Event { manual: a[3] as u32 == 0, signaled: a[4] as u8 != 0 })),
            "NtCreateSemaphore" => Outcome::Return(if a[4] as u32 == 0 || a[3] as u32 > a[4] as u32 { STATUS_INVALID_PARAMETER } else { self.new_sync(a[0], Sync::Semaphore { count: a[3] as u32, max: a[4] as u32 }) }),
            "NtCreateMutant" => { let me = self.thread().id; Outcome::Return(self.new_sync(a[0], if a[3] as u8 != 0 { Sync::Mutant { owner: Some(me), depth: 1, abandoned: false } } else { Sync::Mutant { owner: None, depth: 0, abandoned: false } })) }
            // Waitable timers (SDL's precise sleep). Type 0 stays signaled until it is set again.
            "NtCreateTimer" => {
                let r = self.new_sync(a[0], Sync::Timer { manual: a[3] as u32 == 0, signaled: false, due: None, period: 0 });
                if r == STATUS_SUCCESS { let i = self.nt.sync.len() - 1; self.nt.timers.push(i); }
                Outcome::Return(r)
            }
            "NtSetTimer" => Outcome::Return(match (self.sync_of(a[0]), deadline(self, a[1], now)) {
                (Err(e), _) | (_, Err(e)) => e,
                (Ok(s), Ok(d)) => {
                    let period = a[5] as u32;
                    let state = a[6];
                    match &mut self.nt.sync[s] {
                        Sync::Timer { signaled, due, period: p, .. } => {
                            let was = *signaled;
                            (*signaled, *due, *p) = (false, d, period);
                            if state != 0 { let _ = self.cell.write_user(state, &[was as u8]); }
                            STATUS_SUCCESS
                        }
                        _ => STATUS_OBJECT_TYPE_MISMATCH,
                    }
                }
            }),
            "NtCancelTimer" => Outcome::Return(match self.sync_of(a[0]) {
                Err(e) => e,
                Ok(s) => match &mut self.nt.sync[s] {
                    Sync::Timer { signaled, due, .. } => { let was = *signaled; *due = None; if a[1] != 0 { let _ = self.cell.write_user(a[1], &[was as u8]); } STATUS_SUCCESS }
                    _ => STATUS_OBJECT_TYPE_MISMATCH,
                },
            }),
            "NtSetEvent" | "NtResetEvent" | "NtClearEvent" | "NtPulseEvent" => status(self.sync_of(a[0]).and_then(|s| match &mut self.nt.sync[s] {
                Sync::Event { signaled, .. } => {
                    let before = *signaled;
                    // A pulse with no waiter leaves the event clear; with one thread at a
                    // time a waiter is only served at the next switch, so a pulse sets it
                    // for that switch (named gap: a manual pulse stays set).
                    *signaled = matches!(name, "NtSetEvent" | "NtPulseEvent");
                    if a[1] != 0 { let _ = self.cell.write_user(a[1], &(before as u32).to_le_bytes()); }
                    Ok(STATUS_SUCCESS)
                }
                _ => Err(STATUS_OBJECT_TYPE_MISMATCH),
            })),
            "NtReleaseSemaphore" => status(self.sync_of(a[0]).and_then(|s| match &mut self.nt.sync[s] {
                Sync::Semaphore { count, max } => {
                    let before = *count;
                    if a[1] as u32 == 0 || before.checked_add(a[1] as u32).map_or(true, |n| n > *max) { return Err(STATUS_SEMAPHORE_LIMIT_EXCEEDED); }
                    *count += a[1] as u32;
                    if a[2] != 0 { let _ = self.cell.write_user(a[2], &before.to_le_bytes()); }
                    Ok(STATUS_SUCCESS)
                }
                _ => Err(STATUS_OBJECT_TYPE_MISMATCH),
            })),
            "NtReleaseMutant" => { let me = self.thread().id; status(self.sync_of(a[0]).and_then(|s| match &mut self.nt.sync[s] {
                Sync::Mutant { owner, depth, .. } if *owner == Some(me) => {
                    *depth -= 1;
                    if *depth == 0 { *owner = None; }
                    let left = *depth;
                    if a[1] != 0 { let _ = self.cell.write_user(a[1], &left.to_le_bytes()); }
                    Ok(STATUS_SUCCESS)
                }
                Sync::Mutant { .. } => Err(STATUS_MUTANT_NOT_OWNED),
                _ => Err(STATUS_OBJECT_TYPE_MISMATCH),
            })) }
            "NtWaitForSingleObject" => match (self.sync_of(a[0]), deadline(self, a[2], now)) {
                (Err(e), _) | (_, Err(e)) => Outcome::Return(e),
                (Ok(s), Ok(d)) => self.wait(Wait::Objects { objects: alloc::vec![s], all: false, deadline: d }, host),
            },
            "NtWaitForMultipleObjects" => {
                let count = a[0] as u32 as usize;
                if count == 0 || count > MAX_WAIT_OBJECTS { return Some(Outcome::Return(STATUS_INVALID_PARAMETER)); }
                let mut objects = Vec::with_capacity(count);
                for i in 0..count {
                    let mut h = [0u8; 8];
                    if self.cell.read_user(a[1] + 8 * i as u64, &mut h).is_none() { return Some(Outcome::Return(STATUS_ACCESS_VIOLATION)); }
                    match self.sync_of(u64::from_le_bytes(h)) { Ok(s) => objects.push(s), Err(e) => return Some(Outcome::Return(e)) }
                }
                match deadline(self, a[4], now) {
                    Err(e) => Outcome::Return(e),
                    // WAIT_TYPE: WaitAll = 0, WaitAny = 1.
                    Ok(d) => self.wait(Wait::Objects { objects, all: a[2] as u32 == 0, deadline: d }, host),
                }
            }
            "NtWaitForAlertByThreadId" => match deadline(self, a[1], now) {
                Err(e) => Outcome::Return(e),
                Ok(d) => self.wait(Wait::Alert { deadline: d }, host),
            },
            "NtAlertThreadByThreadId" => match self.threads.iter_mut().find(|t| t.id == a[0] as u32 && t.run != Run::Done) {
                Some(t) => { t.alerted = true; Outcome::Return(STATUS_SUCCESS) }
                None => Outcome::Return(STATUS_INVALID_CID),
            },
            "NtQueryInformationThread" => status(self.thread_of(a[0]).and_then(|t| {
                let th = &self.threads[t];
                match a[1] as u32 {
                    // ThreadBasicInformation
                    0 => {
                        if (a[3] as u32) < 48 { return Err(nt::STATUS_INFO_LENGTH_MISMATCH); }
                        let mut b = [0u8; 48];
                        b[0..4].copy_from_slice(&th.exit_code.to_le_bytes());
                        b[8..16].copy_from_slice(&th.teb.to_le_bytes());
                        b[16..24].copy_from_slice(&(PROCESS_ID as u64).to_le_bytes());
                        b[24..32].copy_from_slice(&(th.id as u64).to_le_bytes());
                        b[32..40].copy_from_slice(&1u64.to_le_bytes());
                        self.cell.write_user(a[2], &b).ok_or(STATUS_ACCESS_VIOLATION)?;
                        self.put32(a[4], 48);
                        Ok(STATUS_SUCCESS)
                    }
                    // ThreadAmILastThread: RtlExitUserThread ends the process on the last one.
                    12 => {
                        let last = (self.live_threads() == 1) as u32;
                        self.cell.write_user(a[2], &last.to_le_bytes()).ok_or(STATUS_ACCESS_VIOLATION)?;
                        self.put32(a[4], 4);
                        Ok(STATUS_SUCCESS)
                    }
                    _ => Err(STATUS_INVALID_PARAMETER),
                }
            })),
            _ => return None,
        })
    }

    /// NtTerminateProcess(0): every thread but the caller ends.
    pub(crate) fn end_other_threads(&mut self, code: u32) {
        for t in 0..self.threads.len() {
            if t != self.current && self.threads[t].run != Run::Done { self.end_thread(t, code); }
        }
    }
}
