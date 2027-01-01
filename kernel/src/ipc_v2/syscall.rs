//! IPC v2 system calls (kernel plan phase 2): 105 SYS_ENDPOINT and 106 SYS_NOTIFY,
//! over endpoint and notification capabilities (authority v2 object kinds).
//!
//! Registers in: rdi = op | slot << 8, rsi = message info, rdx r10 r8 = payload.
//! Registers out: rax status, rdi badge, rsi info (or bits, or a new slot), rdx r10 r8.
//! A task that waits gets its result written into its saved frame by `deliver` when
//! it next runs, in the slots `ipc::recv::deliver` uses. A call that finds its server
//! parked wakes it as a #402 handoff, so the server runs next on this core.
use core::sync::atomic::{fence, AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use crate::capability::CapabilityData;
use crate::capability_table::{rights, CapabilityTable, Generations, ObjectCap, MAX_OBJECTS, OBJECTS};
use crate::core_local::CoreLocal;
use crate::interrupts::SyscallRegs;
use crate::ipc::DOMAIN_REGISTRY;
use crate::scheduler::{self, Task, SCHEDULERS};
use sex_pdx::{endpoint::*, ERR_CAP_INVALID};
use super::endpoint::{CallKind, Endpoint, RecvOutcome, Released, SendOutcome, Sender};
use super::notification::{Notification, SignalOutcome, WaitOutcome};
use super::reply::{Incarnations, ReplyCap, ReplySlot};
use super::TaskId;

const POOL: usize = 128;
const fn wait_tag(kind: u16, entry: usize) -> u16 { kind * POOL as u16 + entry as u16 + 1 }
const REPLY_WAIT: u16 = wait_tag(3, 0);
static ENDPOINTS: [Endpoint; POOL] = [const { Endpoint::new() }; POOL];
static NOTIFICATIONS: [Notification; POOL] = [const { Notification::new() }; POOL];
/// Object id + 1 using each pool entry (0: free), indexed by `ep as usize` (0: notify, 1: endpoint).
static POOL_OBJECT: [[AtomicU32; POOL]; 2] = [const { [const { AtomicU32::new(0) }; POOL] }; 2];
/// Pool entry + 1 for each object id (0: none).
static POOL_OF: [AtomicU16; MAX_OBJECTS] = [const { AtomicU16::new(0) }; MAX_OBJECTS];

/// Counters for `OP_STATS`: rendezvous, queued, waits that slept, E_AGAIN returns.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
fn count(i: usize) { COUNTS[i].fetch_add(1, Relaxed); }

/// Per-task IPC v2 state, in `Task`.
pub struct TaskIpc {
    /// The result its wait returns: status, badge, info, three payload words.
    result: [AtomicU64; 6],
    ready: AtomicBool,
    /// It slept in a wait: `deliver` writes `result` into its frame.
    parked: AtomicBool,
    /// Tracked wait-queue membership (0: none, 1..=POOL: ep recv, +POOL: ep send,
    /// +2*POOL: notify, REPLY_WAIT: reply cap held). Fits in padding (zero Task growth).
    blocked_on: AtomicU16,
    /// Its own message while it is queued on an endpoint: info, payload.
    outbox: [AtomicU64; 4],
    reply: ReplySlot,
}

impl TaskIpc {
    pub const fn new() -> Self {
        Self { result: [const { AtomicU64::new(0) }; 6], ready: AtomicBool::new(false), parked: AtomicBool::new(false),
               blocked_on: AtomicU16::new(0), outbox: [const { AtomicU64::new(0) }; 4], reply: ReplySlot::new() }
    }
    /// It sleeps in an IPC v2 wait: an idle core spins briefly for its answer.
    pub fn waiting(&self) -> bool { self.parked.load(Relaxed) && !self.ready.load(Relaxed) }
}

impl Incarnations for Generations {
    fn is_current(&self, task: TaskId, generation: u32) -> bool { self.caller_live(pd_of(task), generation) }
}

fn ipc(task: TaskId) -> &'static TaskIpc { unsafe { &(*(task as *mut Task)).ipc_v2 } }
fn pd_of(task: TaskId) -> u32 { unsafe { (*(task as *mut Task)).context.pd_id as u32 } }
fn current() -> TaskId { SCHEDULERS[CoreLocal::get().core_id as usize].current_task.load(Acquire) as TaskId }
fn table() -> &'static CapabilityTable { unsafe { &*CoreLocal::get().current_pd_ref().cap_table } }

fn clear_tag(tid: TaskId, tag: u16) { let _ = ipc(tid).blocked_on.compare_exchange(tag, 0, AcqRel, Relaxed); }

fn detach_tag(tid: TaskId, tag: u16) -> bool {
    let i = tag.wrapping_sub(1) as usize;
    match i / POOL {
        0 => ENDPOINTS[i].cancel_recv(tid),
        1 => ENDPOINTS[i - POOL].cancel_send(tid).is_some(),
        2 => NOTIFICATIONS[i - 2 * POOL].cancel_wait(tid),
        _ => false,
    }
}

/// Publishes `tag` before enqueueing `me` so a concurrent `teardown_task(me)` never
/// misses an in-flight block. If `me` held a prior wait `old`, cancels it before
/// touching `blocked_on`; returns `false` (leaving `old` intact) when a peer already
/// claimed `me`, so subsequent retries keep blocking enqueue until completion drains.
fn arm_wait(me: TaskId, tag: u16) -> bool {
    let slot = &ipc(me).blocked_on;
    let old = slot.load(Acquire);
    if old == 0 { slot.store(tag, Release); return true; }
    if !detach_tag(me, old) { return false; }
    slot.compare_exchange(old, tag, SeqCst, Acquire).is_ok()
}

/// Dekker post-check paired with `teardown_task` and `close_entry`: `fence(SeqCst)`
/// orders the enqueue store before re-reading `blocked_on` (and notification liveness),
/// self-detaching if teardown or close raced in between.
unsafe fn park_or_abort(r: &mut SyscallRegs, me: TaskId, tag: u16, cap: Option<&ObjectCap>) -> u64 {
    fence(SeqCst);
    let cur = ipc(me).blocked_on.load(Acquire);
    if cur != tag && cur != REPLY_WAIT {
        detach_tag(me, tag);
        return take_ready(r, me).unwrap_or(E_AGAIN);
    }
    if cur == tag && cap.is_some_and(|c| !OBJECTS.live(c)) && detach_tag(me, tag) {
        clear_tag(me, tag);
        return E_CLOSED;
    }
    wait(r, me)
}

/// Hands `task` its result and wakes it; `handoff` makes it run next on this core.
fn complete(task: TaskId, words: [u64; 6], handoff: bool) {
    let state = ipc(task);
    for (slot, word) in state.result.iter().zip(words) { slot.store(word, Relaxed); }
    state.ready.store(true, Release);
    let sched = &SCHEDULERS[CoreLocal::get().core_id as usize];
    if handoff {
        sched.arm_handoff(true);
        scheduler::unpark_for_call(task as *mut Task);
        sched.arm_handoff(false);
    } else {
        scheduler::unpark_thread(task as *mut Task);
    }
}

fn set_regs(regs: &mut SyscallRegs, r: [u64; 5]) {
    (regs.rdi, regs.rsi, regs.rdx, regs.r10, regs.r8) = (r[0], r[1], r[2], r[3], r[4]);
}

fn take_result(tid: TaskId) -> Option<[u64; 6]> {
    let state = ipc(tid);
    if !state.ready.swap(false, AcqRel) { return None; }
    let r = state.result.each_ref().map(|w| w.load(Relaxed));
    let old = state.blocked_on.load(Acquire);
    if old != 0 {
        if old != REPLY_WAIT { detach_tag(tid, old); }
        clear_tag(tid, old);
    }
    Some(r)
}

fn take_ready(regs: &mut SyscallRegs, me: TaskId) -> Option<u64> {
    take_result(me).map(|r| { set_regs(regs, [r[1], r[2], r[3], r[4], r[5]]); r[0] })
}

/// Waits for this task's result. A wake with no result returns E_AGAIN; the caller
/// then asks again with OP_WAIT (or RECV), never by resending.
unsafe fn wait(regs: &mut SyscallRegs, me: TaskId) -> u64 {
    let state = ipc(me);
    regs.rax = E_AGAIN;
    state.parked.store(true, Release);
    scheduler::park_current_unless(regs as *const _, || state.ready.load(Acquire));
    state.parked.store(false, Relaxed);
    take_ready(regs, me).unwrap_or_else(|| { count(3); E_AGAIN })
}

/// Called as `task` is about to run (from `ipc::recv::deliver`): a task that slept in
/// `wait` finds its result in its saved frame (rax rbx rcx rdx rbp rsi rdi r8 r9 r10).
pub unsafe fn deliver(task: *mut Task) {
    let state = &(*task).ipc_v2;
    // Only a task that really slept in `wait` reaches here parked (a wait that never
    // blocked clears `parked` itself), so this is where slept and spurious wakes count.
    if !state.parked.swap(false, AcqRel) { return; }
    count(2);
    let Some(r) = take_result(task as TaskId) else { count(3); return; };
    let frame = (*task).context.kstack_top as *mut u64;
    for (o, w) in [0, 6, 5, 3, 9, 7].into_iter().zip(r) { *frame.add(o) = w; }
}

/// The live object capability of `kind` in `slot` with `needed` rights, and its pool entry.
fn object(slot: u32, needed: u32, ep: bool) -> Result<(ObjectCap, usize), u64> {
    let cap = match table().find(slot).map(|c| c.data) {
        Some(CapabilityData::Endpoint(cap)) if ep => cap,
        Some(CapabilityData::Notification(cap)) if !ep => cap,
        _ => return Err(ERR_CAP_INVALID),
    };
    if !OBJECTS.live(&cap) { return Err(E_CLOSED); }
    if !cap.allows(needed) { return Err(E_RIGHTS); }
    let e = POOL_OF[cap.object as usize % MAX_OBJECTS].load(Acquire).checked_sub(1).ok_or(E_CLOSED)?;
    Ok((cap, e as usize))
}

/// Closes pool slot `entry`, wakes every released task (other than `skip_pd`) with
/// `status`, then clears its wait tag so `park_or_abort`'s Acquire load synchronizes
/// with `complete()`'s `ready.store(true, Release)`. Returns woken count.
fn close_entry(entry: usize, object: u32, ep: bool, skip_pd: Option<u32>, status: u64) -> usize {
    POOL_OF[object as usize % MAX_OBJECTS].store(0, Release);
    let mut woken = 0;
    let mut wake = |task: TaskId, tag: u16| {
        if task == 0 { return; }
        if skip_pd != Some(pd_of(task)) {
            complete(task, [status, 0, 0, 0, 0, 0], false);
            woken += 1;
        }
        clear_tag(task, tag);
    };
    if ep {
        ENDPOINTS[entry].close(|r| match r {
            Released::Receiver(t) => wake(t, wait_tag(0, entry)),
            Released::Caller(s) => wake(s.task, wait_tag(1, entry)),
        });
    } else {
        fence(SeqCst);
        let n = &NOTIFICATIONS[entry];
        if let Some(t) = n.waiter().filter(|&t| n.cancel_wait(t)) { wake(t, wait_tag(2, entry)); }
        n.poll();
    }
    POOL_OBJECT[ep as usize][entry].store(0, Release);
    woken
}

/// Frees pool entries whose object died (revoked root destroyed, or its owner's
/// incarnation ended), waking everyone waiting on them with E_CLOSED.
pub fn release_dead() {
    for ep in [true, false] {
        for (entry, slot) in POOL_OBJECT[ep as usize].iter().enumerate() {
            let obj = slot.load(Acquire);
            if obj != 0 && OBJECTS.owner(obj - 1).is_none() { close_entry(entry, obj - 1, ep, None, E_CLOSED); }
        }
    }
}

/// Detaches a single crashed, exiting, or rearmed task from its tracked IPC v2 wait
/// queue in O(1) and wakes any client waiting on an unanswered reply capability it
/// held with `status` (e.g. `E_RESTARTED` or `E_CLOSED`). Returns clients woken.
pub fn teardown_task(task: *mut Task, status: u64) -> usize {
    if task.is_null() { return 0; }
    let (tid, state) = (task as TaskId, ipc(task as TaskId));
    let mut woken = 0;
    if let Ok(cap) = state.reply.take(&OBJECTS) {
        if cap.caller != 0 && cap.caller != tid {
            complete(cap.caller, [status, 0, 0, 0, 0, 0], false);
            woken += 1;
        }
    }
    if state.blocked_on.load(SeqCst) != 0 {
        let tag = state.blocked_on.swap(0, SeqCst);
        fence(SeqCst);
        detach_tag(tid, tag);
    }
    state.parked.store(false, Release);
    state.ready.store(false, Release);
    woken
}

/// Tears down all IPC v2 state for protection domain `pd` on server restart or
/// PD retirement: detaches its tasks from all endpoint/notification wait queues,
/// closes every endpoint/notification owned by `pd`, wakes every foreign client
/// blocked on them (or awaiting an unanswered reply from `pd`) with `status`,
/// and ends `pd`'s object incarnation. Returns total clients woken.
pub fn teardown_pd(pd: u32, status: u64) -> usize {
    if pd == 0 { return 0; }
    let mut woken = DOMAIN_REGISTRY.get(pd).map_or(0, |d| teardown_task(d.main_task.load(Acquire), status));
    for ep in [true, false] {
        for (entry, slot) in POOL_OBJECT[ep as usize].iter().enumerate() {
            let obj = slot.load(Acquire);
            if obj == 0 { continue; }
            if OBJECTS.owner(obj - 1) == Some(pd) && OBJECTS.destroy(obj - 1, pd) {
                woken += close_entry(entry, obj - 1, ep, Some(pd), status);
                continue;
            }
            let waiter = if ep { ENDPOINTS[entry].waiter() } else { NOTIFICATIONS[entry].waiter() };
            if let Some(w) = waiter.filter(|&w| w != 0 && pd_of(w) == pd) {
                let tag = wait_tag(if ep { 0 } else { 2 }, entry);
                detach_tag(w, tag);
                clear_tag(w, tag);
            }
            if ep {
                let _ = ENDPOINTS[entry].cancel_send_if(|s| {
                    s.task != 0 && pd_of(s.task) == pd && { clear_tag(s.task, wait_tag(1, entry)); true }
                });
            }
        }
    }
    OBJECTS.end_incarnation(pd);
    crate::gate::revoke_pd(pd);
    woken
}

/// OP_CREATE: a new object owned by the caller's domain; its root capability goes in
/// the caller's table (slot in rsi).
fn create(regs: &mut SyscallRegs, me: TaskId, ep: bool) -> Result<u64, u64> {
    let pd = pd_of(me);
    let cap = OBJECTS.create(pd).ok_or(E_FULL)?;
    let (pool, id) = (&POOL_OBJECT[ep as usize], cap.object + 1);
    let claim = || pool.iter().position(|o| o.compare_exchange(0, id, AcqRel, Relaxed).is_ok());
    let Some(entry) = claim().or_else(|| { release_dead(); claim() }) else {
        OBJECTS.destroy(cap.object, pd);
        return Err(E_FULL);
    };
    if ep { ENDPOINTS[entry].reopen(); }
    POOL_OF[cap.object as usize % MAX_OBJECTS].store(entry as u16 + 1, Release);
    let data = [CapabilityData::Notification(cap), CapabilityData::Endpoint(cap)][ep as usize];
    let Ok(slot) = table().install(data) else {
        close_entry(entry, cap.object, ep, None, E_CLOSED);
        OBJECTS.destroy(cap.object, pd);
        return Err(E_FULL);
    };
    regs.rsi = slot as u64;
    Ok(0)
}

/// OP_GRANT / OP_DERIVE: derive from `slot` (rights rdx, badge r10) into the domain
/// named by the Domain capability in rsi, or into the caller's own table; the new
/// slot comes back in rsi.
fn grant(regs: &mut SyscallRegs, slot: u32, own: bool) -> Result<u64, u64> {
    let target = if own { table() } else {
        let Some(CapabilityData::Domain(id)) = table().find(regs.rsi as u32).map(|c| c.data) else {
            return Err(ERR_CAP_INVALID);
        };
        let dom = DOMAIN_REGISTRY.get(id).ok_or(ERR_CAP_INVALID)?;
        unsafe { &*dom.cap_table }
    };
    let data = table().derive(slot, regs.rdx as u32, regs.r10, &OBJECTS).map_err(|_| E_RIGHTS)?;
    regs.rsi = target.install(data).map_err(|_| E_FULL)? as u64;
    Ok(0)
}

/// OP_DESTROY: the owner ends the object; every capability to it dies.
fn destroy(slot: u32, me: TaskId, ep: bool) -> Result<u64, u64> {
    let (cap, entry) = object(slot, rights::ALL, ep)?;
    let pd = pd_of(me);
    if OBJECTS.owner(cap.object) != Some(pd) || !OBJECTS.destroy(cap.object, pd) { return Err(E_RIGHTS); }
    close_entry(entry, cap.object, ep, None, E_CLOSED);
    table().revoke(slot);
    Ok(0)
}

fn message(regs: &SyscallRegs) -> Result<[u64; 4], u64> {
    match MessageInfo::from_raw(regs.rsi) {
        Ok(info) if info.registers() <= REGISTER_PAYLOAD && info.buffer_len() == 0 => Ok([regs.rsi, regs.rdx, regs.r10, regs.r8]),
        _ => Err(E_BADMSG),
    }
}

unsafe fn send(regs: &mut SyscallRegs, slot: u32, me: TaskId, call: bool) -> Result<u64, u64> {
    let (cap, entry) = object(slot, rights::CALL, true)?;
    let words @ [w0, w1, w2, w3] = message(regs)?;
    let (state, tag) = (ipc(me), wait_tag(1, entry));
    if state.ready.load(Acquire) || !arm_wait(me, tag) { return Err(E_BUSY); }
    for (slot, word) in state.outbox.iter().zip(words) { slot.store(word, Relaxed); }
    let kind = [CallKind::Send, CallKind::Call][call as usize];
    let sender = Sender { task: me, badge: cap.badge, generation: OBJECTS.incarnation(pd_of(me)), kind };
    let out = ENDPOINTS[entry].send(sender);
    if out == SendOutcome::Queued { count(1); return Ok(park_or_abort(regs, me, tag, None)); }
    let SendOutcome::Rendezvous { receiver } = out else {
        state.blocked_on.store(0, Release);
        return Err(if out == SendOutcome::Full { E_FULL } else { E_CLOSED });
    };
    state.blocked_on.store(if call { REPLY_WAIT } else { 0 }, Release);
    if call { count(0); }
    if let Some(cap) = ReplyCap::for_sender(&sender) { let _ = ipc(receiver).reply.install(cap); }
    complete(receiver, [0, sender.badge, w0, w1, w2, w3], call);
    Ok(if call { wait(regs, me) } else { 0 })
}

/// Answers the call this task holds, if any (OP_REPLY, and the first half of REPLY_RECV).
fn reply(regs: &SyscallRegs, me: TaskId) -> Result<u64, u64> {
    let [w0, w1, w2, w3] = message(regs)?;
    let cap = ipc(me).reply.take(&OBJECTS).map_err(|_| E_GONE)?;
    scheduler::pair::note_answer(cap.caller as *mut Task);
    complete(cap.caller, [0, 0, w0, w1, w2, w3], true);
    Ok(0)
}

type PoolRef = (ObjectCap, usize);

unsafe fn begin_wait(r: &mut SyscallRegs, slot: u32, ep: bool, me: TaskId) -> Result<PoolRef, u64> {
    let res = object(slot, if ep { rights::RECEIVE } else { rights::READ }, ep);
    if res.is_ok() || res == Err(E_CLOSED) {
        if let Some(st) = take_ready(r, me) { return Err(st); }
    }
    let (cap, entry) = res?;
    let tag = wait_tag((!ep as u16) * 2, entry);
    if ipc(me).blocked_on.load(Acquire) == tag { return Err(wait(r, me)); }
    if !arm_wait(me, tag) { return Err(take_ready(r, me).unwrap_or(E_AGAIN)); }
    Ok((cap, entry))
}

unsafe fn recv(regs: &mut SyscallRegs, slot: u32, me: TaskId) -> Result<u64, u64> {
    let (_, entry) = begin_wait(regs, slot, true, me)?;
    let state = ipc(me);
    // A held call nobody answered: its caller hears E_GONE rather than waiting forever.
    if let Ok(cap) = state.reply.take(&OBJECTS) { complete(cap.caller, [E_GONE, 0, 0, 0, 0, 0], false); }
    let out = loop {
        match ENDPOINTS[entry].recv(me) {
            RecvOutcome::Message(s) if !OBJECTS.caller_live(pd_of(s.task), s.generation) => continue,
            out => break out,
        }
    };
    if out == RecvOutcome::Parked { return Ok(park_or_abort(regs, me, wait_tag(0, entry), None)); }
    state.blocked_on.store(0, Release);
    let RecvOutcome::Message(s) = out else { return Err([E_CLOSED, E_BUSY][(out == RecvOutcome::Busy) as usize]); };
    let w = ipc(s.task).outbox.each_ref().map(|w| w.load(Relaxed));
    if let Some(cap) = ReplyCap::for_sender(&s) {
        let _ = ipc(s.task).blocked_on.compare_exchange(wait_tag(1, entry), REPLY_WAIT, AcqRel, Relaxed);
        let _ = state.reply.install(cap);
    } else {
        complete(s.task, [0; 6], false);
    }
    set_regs(regs, [s.badge, w[0], w[1], w[2], w[3]]);
    Ok(0)
}

unsafe fn notify_wait(regs: &mut SyscallRegs, slot: u32, me: TaskId) -> Result<u64, u64> {
    let (cap, entry) = begin_wait(regs, slot, false, me)?;
    let out = NOTIFICATIONS[entry].wait(me);
    if out == WaitOutcome::Parked { return Ok(park_or_abort(regs, me, wait_tag(2, entry), Some(&cap))); }
    ipc(me).blocked_on.store(0, Release);
    let WaitOutcome::Ready(bits) = out else { return Err(E_BUSY); };
    regs.rsi = bits;
    Ok(0)
}

fn signal_entry(entry: usize, bits: u64) {
    let n = &NOTIFICATIONS[entry];
    if let SignalOutcome::Wake(t) = n.signal(bits) { complete(t, [0, 0, n.poll(), 0, 0, 0], false); }
}

/// A notification the caller may signal, for a device vector to signal from now on
/// (`device_irq` OP_BIND): its pool entry, object id and generation.
pub fn signal_target(slot: u32) -> Result<(usize, u32, u32), u64> {
    object(slot, rights::WRITE, false).map(|(cap, entry)| (entry, cap.object, cap.generation))
}

/// An interrupt signals a bound notification. False when that object is gone,
/// revoked, or its id now names a newer object (the generation moved on), so a
/// recycled id never inherits the binding.
pub fn signal_bound(entry: usize, object: u32, generation: u32, bits: u64) -> bool {
    let cap = ObjectCap { object, generation, rights: 0, badge: 0 };
    if entry >= POOL || POOL_OBJECT[0][entry].load(Acquire) != object + 1 || !OBJECTS.live(&cap) { return false; }
    signal_entry(entry, bits);
    true
}

unsafe fn dispatch(regs: &mut SyscallRegs, ep: bool) -> u64 {
    let (op, slot, me) = (regs.rdi & 0xFF, (regs.rdi >> 8) as u32, current());
    match (ep, op) {
        (_, OP_CREATE) => create(regs, me, ep),
        (_, OP_GRANT | OP_DERIVE) => grant(regs, slot, op == OP_DERIVE),
        (_, OP_DESTROY) => destroy(slot, me, ep),
        (true, OP_SEND | OP_CALL) => send(regs, slot, me, op == OP_CALL),
        (true, OP_RECV) => recv(regs, slot, me),
        (true, OP_REPLY) => reply(regs, me),
        (true, OP_REPLY_RECV) => { let _ = reply(regs, me); recv(regs, slot, me) }
        (true, OP_WAIT) => Ok(take_ready(regs, me).unwrap_or_else(|| wait(regs, me))),
        (true, OP_STATS) => {
            let c = COUNTS.each_ref().map(|c| c.load(Relaxed));
            set_regs(regs, [scheduler::HANDOFFS.load(Relaxed), c[0], c[1], c[2], c[3]]);
            Ok(0)
        }
        (false, OP_SIGNAL) => object(slot, rights::WRITE, false).map(|(_, e)| { signal_entry(e, regs.rsi); 0 }),
        (false, OP_NOTIFY_WAIT) => notify_wait(regs, slot, me),
        (false, OP_POLL) => object(slot, rights::READ, false).map(|(_, e)| { regs.rsi = NOTIFICATIONS[e].poll(); 0 }),
        _ => Err(E_BADMSG),
    }.unwrap_or_else(|e| e)
}

/// Syscall 105, SYS_ENDPOINT.
pub unsafe fn endpoint_syscall(regs: &mut SyscallRegs) -> u64 { dispatch(regs, true) }

/// Syscall 106, SYS_NOTIFY.
pub unsafe fn notify_syscall(regs: &mut SyscallRegs) -> u64 { dispatch(regs, false) }
