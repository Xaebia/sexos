//! Inbox: every domain's own mailbox, and the answers it owes.
//!
//! A call through a Domain capability leaves one event here and returns; the receiver
//! takes events in order when it next looks, answers ahead of requests. Each accepted
//! call lets the receiver answer that caller exactly once: the count of answers owed
//! per caller lives beside the queue, under the same lock, so a call is never visible
//! without its answer being owed, and an id alone answers nothing. Answers have room
//! of their own, so a queue full of requests never keeps a domain's own answers out.
//!
//! Like the endpoint this is a pure state machine: it decides what is queued and
//! what is owed, and leaves waking to its caller (tests/ipc_v2_inbox.rs).

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Requests one inbox holds; a call that finds it full is refused, never dropped.
pub const MESSAGES: usize = 256;
/// Answers one inbox holds.
pub const REPLIES: usize = 16;
/// Distinct callers one domain can owe answers at once.
pub const CALLERS: usize = 128;

const _: () = assert!(CALLERS.is_power_of_two());

/// One event as its receiver takes it: kind (never 0), sender domain, three words,
/// sender task. An answer has kind 1 and its value in the first word.
pub type Event = [u64; 6];

/// Outcome of a single-pass atomic reply (`Inbox::reply_to`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyOutcome {
    /// One owed answer was settled and enqueued into the target's reply ring.
    Delivered,
    /// This domain does not owe `target` an answer.
    NotOwed,
    /// The target's reply ring is full; the obligation remains intact for retry.
    Full,
}

struct Ring<const N: usize> { items: [Event; N], head: usize, len: usize }

impl<const N: usize> Ring<N> {
    const fn new() -> Self { Self { items: [[0; 6]; N], head: 0, len: 0 } }
    #[inline]
    fn push(&mut self, event: Event) -> bool {
        if self.len == N { return false; }
        self.items[(self.head + self.len) % N] = event;
        self.len += 1;
        true
    }
    /// The slot is zeroed as its event leaves, so no taken payload outlives its take.
    #[inline]
    fn pop(&mut self) -> Option<Event> {
        if self.len == 0 { return None; }
        let event = core::mem::replace(&mut self.items[self.head], [0; 6]);
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(event)
    }
}

struct State {
    replies: Ring<REPLIES>,
    messages: Ring<MESSAGES>,
    /// (caller, answers owed, answers being sent). An entry that owes nothing and has
    /// no answer on its way has caller = 0 and is anyone's to take.
    owed: [(u32, u32, u32); CALLERS],
    /// Number of active entries (`owed > 0 || sending > 0`) for O(active) early-exit probes.
    active_callers: u16,
}

impl State {
    /// Returns the index of `caller`'s active entry, or else the first free slot where it
    /// would go. Fast-paths O(1) direct-mapped home slot and stops scanning as soon as all
    /// `active_callers` live slots have been inspected (typically 1-2 probes instead of 128).
    #[inline]
    fn owed_index(&self, caller: u32) -> Option<usize> {
        let mask = CALLERS - 1;
        let home = (caller as usize) & mask;
        if self.active_callers == 0 {
            return Some(home);
        }
        let h = self.owed[home];
        if h.0 == caller && (h.1 != 0 || h.2 != 0) {
            return Some(home);
        }
        let mut first_free = if h.1 == 0 && h.2 == 0 { Some(home) } else { None };
        let mut seen_active: u16 = if first_free.is_none() { 1 } else { 0 };
        if seen_active == self.active_callers {
            if let Some(free) = first_free { return Some(free); }
        }
        let mut step = 1usize;
        while step < CALLERS {
            let idx = (home + step) & mask;
            let e = self.owed[idx];
            if e.1 == 0 && e.2 == 0 {
                if seen_active == self.active_callers { return Some(idx); }
                if first_free.is_none() { first_free = Some(idx); }
            } else {
                if e.0 == caller { return Some(idx); }
                seen_active += 1;
                if seen_active == self.active_callers {
                    if let Some(free) = first_free { return Some(free); }
                }
            }
            step += 1;
        }
        first_free
    }

    /// Finds an active entry for `caller` without scanning past `active_callers`.
    #[inline]
    fn find_active(&self, caller: u32) -> Option<usize> {
        if caller == 0 || self.active_callers == 0 { return None; }
        let mask = CALLERS - 1;
        let home = (caller as usize) & mask;
        let h = self.owed[home];
        if h.0 == caller && (h.1 != 0 || h.2 != 0) {
            return Some(home);
        }
        let mut seen_active: u16 = if h.1 != 0 || h.2 != 0 { 1 } else { 0 };
        let mut step = 1usize;
        while seen_active < self.active_callers && step < CALLERS {
            let idx = (home + step) & mask;
            let e = self.owed[idx];
            if e.1 != 0 || e.2 != 0 {
                if e.0 == caller { return Some(idx); }
                seen_active += 1;
            }
            step += 1;
        }
        None
    }

    #[inline]
    fn release_if_idle(&mut self, idx: usize) {
        let e = &mut self.owed[idx];
        if e.1 == 0 && e.2 == 0 && e.0 != 0 {
            e.0 = 0;
            self.active_callers = self.active_callers.saturating_sub(1);
        }
    }
}

/// Single hot cache line holding the TTAS spinlock and lock-free waiting counters.
/// Keeping lock + counters co-located avoids a second cross-core cache-line miss on
/// uncontended ping-pong (`post` + `take` + `reply_to`) while TTAS keeps contention quiet.
#[repr(C, align(64))]
pub struct Inbox {
    lock: AtomicBool,
    requests: AtomicU32,
    answers: AtomicU32,
    state: UnsafeCell<State>,
}

// `state` is only touched with `lock` held; the counts are atomic.
unsafe impl Sync for Inbox {}

pub struct Guard<'a>(&'a Inbox);

impl Drop for Guard<'_> {
    #[inline]
    fn drop(&mut self) { self.0.lock.store(false, Ordering::Release); }
}

impl Guard<'_> {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    fn state(&self) -> &mut State { unsafe { &mut *self.0.state.get() } }
}

impl Default for Inbox {
    fn default() -> Self { Self::new() }
}

impl Inbox {
    pub const fn new() -> Self {
        Self {
            lock: AtomicBool::new(false),
            requests: AtomicU32::new(0),
            answers: AtomicU32::new(0),
            state: UnsafeCell::new(State {
                replies: Ring::new(),
                messages: Ring::new(),
                owed: [(0, 0, 0); CALLERS],
                active_callers: 0,
            }),
        }
    }

    /// The lock, unless another core holds it (a timer path never waits for it).
    #[inline]
    pub fn try_lock(&self) -> Option<Guard<'_>> {
        self.lock
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Guard(self))
    }

    /// Test-and-Test-And-Set (TTAS) spinlock: reads in shared cache state while contended
    /// to avoid MESI RFO invalidation storms across cores.
    #[inline]
    fn lock(&self) -> Guard<'_> {
        loop {
            if self.lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Guard(self);
            }
            while self.lock.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }

    /// A request arrives. `caller` (0: the kernel, owed nothing) is owed one answer
    /// from the moment the request is visible. `open` is asked under the lock, so a
    /// receiver that closes and then takes the lock has seen every accepted call.
    /// False: refused, nothing queued, nothing owed.
    pub fn post(&self, event: Event, caller: u32, open: impl FnOnce() -> bool) -> bool {
        let guard = self.lock();
        let state = guard.state();
        if !open() || state.messages.len == MESSAGES { return false; }
        if caller != 0 {
            let Some(idx) = state.owed_index(caller) else { return false };
            let entry = &mut state.owed[idx];
            let was_idle = entry.1 == 0 && entry.2 == 0;
            let Some(count) = entry.1.checked_add(1) else { return false };
            *entry = (caller, count, entry.2);
            if was_idle { state.active_callers += 1; }
        }
        state.messages.push(event);
        self.requests.fetch_add(1, Ordering::Release);
        true
    }

    /// Whether an accepted call from `caller` still waits for its answer.
    pub fn owes(&self, caller: u32) -> bool {
        let guard = self.lock();
        let state = guard.state();
        state.find_active(caller).is_some_and(|i| state.owed[i].1 != 0)
    }

    /// Spends one answer owed to `caller`, before it is sent. False: none is owed.
    /// The entry stays this caller's until `sent` or `refund`, so a refund always has
    /// its place even when every other entry is taken meanwhile.
    pub fn settle(&self, caller: u32) -> bool {
        let guard = self.lock();
        let state = guard.state();
        match state.find_active(caller) {
            Some(idx) if state.owed[idx].1 != 0 => {
                state.owed[idx].1 -= 1;
                state.owed[idx].2 += 1;
                true
            }
            _ => false,
        }
    }

    /// The answer `settle` spent was delivered.
    pub fn sent(&self, caller: u32) {
        let guard = self.lock();
        let state = guard.state();
        if let Some(idx) = state.find_active(caller) {
            if state.owed[idx].2 != 0 {
                state.owed[idx].2 -= 1;
                state.release_if_idle(idx);
            }
        }
    }

    /// The answer `settle` spent could not be delivered: it is owed again. (Nothing
    /// is owed again once the owner's run ended in between: `clear`.)
    pub fn refund(&self, caller: u32) {
        let guard = self.lock();
        let state = guard.state();
        if let Some(idx) = state.find_active(caller) {
            if state.owed[idx].2 != 0 {
                state.owed[idx].2 -= 1;
                state.owed[idx].1 = state.owed[idx].1.saturating_add(1);
            }
        }
    }

    /// Single-pass atomic reply: settles one owed answer to `target` in `self` and
    /// enqueues `event` into `target_inbox`'s reply ring without re-locking `self` for
    /// `sent()` or `refund()`. Uses strict pointer-address lock ordering to guarantee
    /// deadlock freedom when two domains reply to each other simultaneously.
    pub fn reply_to(&self, target: u32, target_inbox: &Inbox, event: Event) -> ReplyOutcome {
        if target == 0 { return ReplyOutcome::NotOwed; }
        let self_addr = self as *const Inbox as usize;
        let target_addr = target_inbox as *const Inbox as usize;
        if self_addr == target_addr {
            let guard = self.lock();
            let state = guard.state();
            let Some(idx) = state.find_active(target).filter(|&i| state.owed[i].1 != 0) else {
                return ReplyOutcome::NotOwed;
            };
            if !state.replies.push(event) { return ReplyOutcome::Full; }
            state.owed[idx].1 -= 1;
            state.release_if_idle(idx);
            self.answers.fetch_add(1, Ordering::Release);
            return ReplyOutcome::Delivered;
        }
        let (_g1, _g2) = if self_addr < target_addr {
            (self.lock(), target_inbox.lock())
        } else {
            (target_inbox.lock(), self.lock())
        };
        let me_state = unsafe { &mut *self.state.get() };
        let Some(idx) = me_state.find_active(target).filter(|&i| me_state.owed[i].1 != 0) else {
            return ReplyOutcome::NotOwed;
        };
        let target_state = unsafe { &mut *target_inbox.state.get() };
        if !target_state.replies.push(event) {
            return ReplyOutcome::Full;
        }
        me_state.owed[idx].1 -= 1;
        me_state.release_if_idle(idx);
        target_inbox.answers.fetch_add(1, Ordering::Release);
        ReplyOutcome::Delivered
    }

    /// An answer arrives for this inbox's owner. False: no room, nothing queued.
    pub fn answer(&self, event: Event) -> bool { Self::answer_in(&self.lock(), event) }

    #[inline]
    fn answer_in(guard: &Guard<'_>, event: Event) -> bool {
        let pushed = guard.state().replies.push(event);
        if pushed { guard.0.answers.fetch_add(1, Ordering::Release); }
        pushed
    }

    /// `answer` from a timer path: `None` when another core holds the lock.
    pub fn try_answer(&self, event: Event) -> Option<bool> { self.try_lock().map(|guard| Self::answer_in(&guard, event)) }

    fn pop(&self, replies: bool) -> Option<Event> {
        let guard = self.lock();
        let state = guard.state();
        if let Some(event) = if replies { state.replies.pop() } else { None } {
            self.answers.fetch_sub(1, Ordering::Release);
            return Some(event);
        }
        let event = state.messages.pop()?;
        self.requests.fetch_sub(1, Ordering::Release);
        Some(event)
    }

    /// The owner's next event: an answer ahead of any request.
    #[inline]
    pub fn take(&self) -> Option<Event> { self.pop(true) }

    /// The owner's next request, leaving answers where they are.
    #[inline]
    pub fn take_message(&self) -> Option<Event> { self.pop(false) }

    /// Events waiting now. A post or answer made before this read is counted.
    #[inline]
    pub fn waiting(&self) -> usize { self.queued() + self.answers.load(Ordering::Acquire) as usize }

    /// Requests waiting now.
    #[inline]
    pub fn queued(&self) -> usize { self.requests.load(Ordering::Acquire) as usize }

    /// Callers still owed an answer, each handed to `told` once; a caller `told`
    /// accepts is owed nothing more. `None`: the lock was held or `told` refused one,
    /// so ask again later (accepted callers are not asked twice).
    pub fn try_tell(&self, mut told: impl FnMut(u32) -> bool) -> Option<()> {
        let guard = self.try_lock()?;
        let state = guard.state();
        for idx in 0..CALLERS {
            if state.owed[idx].1 != 0 {
                let caller = state.owed[idx].0;
                if !told(caller) { return None; }
                state.owed[idx].1 = 0;
                state.release_if_idle(idx);
            }
        }
        Some(())
    }

    /// The owner's run ended: its requests, its answers and what it owed go with it.
    /// Returns (requests dropped, answers dropped).
    pub fn clear(&self) -> (usize, usize) {
        let guard = self.lock();
        let state = guard.state();
        let dropped = (state.messages.len, state.replies.len);
        while state.messages.pop().is_some() {}
        while state.replies.pop().is_some() {}
        state.owed = [(0, 0, 0); CALLERS];
        state.active_callers = 0;
        self.requests.store(0, Ordering::Release);
        self.answers.store(0, Ordering::Release);
        dropped
    }
}
