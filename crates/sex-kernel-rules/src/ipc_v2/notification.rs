//! Notification: a 64-bit word that signalers OR bits into and one thread waits on.
//!
//! Signals never block and never queue: repeated signals of the same bit merge.
//! Device interrupts are bound to a notification bit through [`IrqRoutes`], so a
//! driver waits on its notification instead of polling an input ring.
//!
//! A wake may be spurious: if a signal lands while the waiter is parking, the
//! waiter returns the bits itself and the signaler's wake finds it running. The
//! scheduler treats waking a runnable task as a no-op.

use core::sync::atomic::{AtomicU64, Ordering};

use super::TaskId;

const NO_WAITER: u64 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalOutcome {
    /// Bits recorded; nobody was waiting.
    Pending,
    /// Bits recorded and this waiter must be woken.
    Wake(TaskId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    /// These bits were pending and are now cleared.
    Ready(u64),
    /// Nothing pending: the task is the waiter and should block.
    Parked,
    /// Another thread already waits on this notification.
    Busy,
}

/// A bounded notification wait. `Expired` is returned only when the timer
/// claimed the deadline before the waiter could block; a timer that wakes a
/// parked task is observed by the syscall layer as `E_TIMEOUT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeadlineWaitOutcome {
    /// These bits were pending and are now cleared.
    Ready(u64),
    /// The waiter is installed with its deadline and should block.
    Parked,
    /// Another thread already waits on this notification, or its deadline is armed.
    Busy,
    /// The deadline was claimed before the waiter became parked.
    Expired,
}

pub struct Notification {
    word: AtomicU64,
    waiter: AtomicU64,
    /// Absolute tick deadline, set only while this object's single waiter is a
    /// timed waiter. Cleared by the winning signal, timer, or waiter cleanup.
    deadline: AtomicU64,
    /// task+1 whose timer claimed `deadline` but the task had not yet parked.
    /// Lets the syscall tell a timer claim from a signal claim without sleeping.
    timeout_claim: AtomicU64,
}

impl Default for Notification {
    fn default() -> Self { Self::new() }
}

impl Notification {
    pub const fn new() -> Self { Self { word: AtomicU64::new(0), waiter: AtomicU64::new(NO_WAITER), deadline: AtomicU64::new(0), timeout_claim: AtomicU64::new(0) } }

    pub fn signal(&self, bits: u64) -> SignalOutcome {
        if bits == 0 {
            return SignalOutcome::Pending;
        }
        self.word.fetch_or(bits, Ordering::AcqRel);
        let waiter = self.waiter.swap(NO_WAITER, Ordering::AcqRel);
        // A signal owns the waiter once the swap sees it. Disarm any deadline
        // before the waiter can resume and reuse its tick slot.
        self.deadline.store(0, Ordering::Release);
        match waiter {
            NO_WAITER => SignalOutcome::Pending,
            w => SignalOutcome::Wake(w - 1),
        }
    }

    /// Takes the pending bits, or parks `task` as the waiter when there are none.
    pub fn wait(&self, task: TaskId) -> WaitOutcome {
        debug_assert!(task < u64::MAX);
        let bits = self.word.swap(0, Ordering::AcqRel);
        if bits != 0 {
            return WaitOutcome::Ready(bits);
        }
        match self.waiter.compare_exchange(NO_WAITER, task + 1, Ordering::AcqRel, Ordering::Acquire) {
            // Already the waiter (woken spuriously, waiting again): stay parked.
            Ok(_) => {}
            Err(w) if w == task + 1 => {}
            Err(_) => return WaitOutcome::Busy,
        }
        // A signal between the swap and the park saw no waiter: take its bits now.
        let late = self.word.swap(0, Ordering::AcqRel);
        if late == 0 {
            return WaitOutcome::Parked;
        }
        // Either we unpark ourselves, or the signaler already took us and its wake
        // will be spurious. The bits are ours in both cases.
        let _ = self.waiter.compare_exchange(task + 1, NO_WAITER, Ordering::AcqRel, Ordering::Acquire);
        WaitOutcome::Ready(late)
    }

    /// Wait for bits or until absolute tick `deadline`.
    ///
    /// The deadline is armed before the waiter is published. A timer poll that
    /// beats that publication clears the deadline; the post-publish recheck
    /// makes that case explicit (`Expired`) instead of parking forever. Signal
    /// owns a waiter only when its swap sees it, and disarms the deadline then.
    pub fn wait_until(&self, task: TaskId, deadline: u64) -> DeadlineWaitOutcome {
        debug_assert!(task < u64::MAX);
        self.timeout_claim.store(0, Ordering::Release);
        let bits = self.word.swap(0, Ordering::AcqRel);
        if bits != 0 {
            self.deadline.store(0, Ordering::Release);
            return DeadlineWaitOutcome::Ready(bits);
        }
        if self.deadline.compare_exchange(0, deadline, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return DeadlineWaitOutcome::Busy;
        }
        match self.waiter.compare_exchange(NO_WAITER, task + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {}
            Err(w) if w == task + 1 => {}
            Err(_) => {
                self.deadline.store(0, Ordering::Release);
                return DeadlineWaitOutcome::Busy;
            }
        }
        let late = self.word.swap(0, Ordering::AcqRel);
        if late != 0 {
            let _ = self.waiter.compare_exchange(task + 1, NO_WAITER, Ordering::AcqRel, Ordering::Acquire);
            self.deadline.store(0, Ordering::Release);
            return DeadlineWaitOutcome::Ready(late);
        }
        if self.deadline.load(Ordering::Acquire) == 0 {
            // A timer poll saw the armed deadline before the waiter became
            // visible. It did not wake us, so undo the unreachable waiter.
            let _ = self.waiter.compare_exchange(task + 1, NO_WAITER, Ordering::AcqRel, Ordering::Acquire);
            return DeadlineWaitOutcome::Expired;
        }
        DeadlineWaitOutcome::Parked
    }

    /// Timer path. Claim the deadline first, then the waiter it belongs to; a
    /// competing signal either loses cleanly or already owns the wake.
    pub fn take_expired(&self, now: u64) -> Option<TaskId> {
        let at = self.deadline.load(Ordering::Acquire);
        if at == 0 || now < at {
            return None;
        }
        if self.deadline.compare_exchange(at, 0, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return None;
        }
        let w = self.waiter.load(Ordering::Acquire);
        if w == NO_WAITER {
            return None;
        }
        if self.waiter.compare_exchange(w, NO_WAITER, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return None;
        }
        self.timeout_claim.store(w, Ordering::Release);
        Some(w - 1)
    }

    /// Did the timer claim this task's notification waiter before it could park?
    /// The observation is one-shot; the next timed wait clears any stale claim.
    pub fn take_timeout_claim(&self, task: TaskId) -> bool {
        self.timeout_claim.compare_exchange(task + 1, 0, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    /// Takes the pending bits without waiting (zero when none).
    pub fn poll(&self) -> u64 { self.word.swap(0, Ordering::AcqRel) }

    /// The waiter stops waiting. False means a signal already claimed it.
    pub fn cancel_wait(&self, task: TaskId) -> bool {
        let cancelled = self.waiter.compare_exchange(task + 1, NO_WAITER, Ordering::AcqRel, Ordering::Acquire).is_ok();
        if cancelled { self.deadline.store(0, Ordering::Release); }
        cancelled
    }

    pub fn waiter(&self) -> Option<TaskId> {
        match self.waiter.load(Ordering::Acquire) {
            NO_WAITER => None,
            w => Some(w - 1),
        }
    }

    pub fn pending(&self) -> u64 { self.word.load(Ordering::Acquire) }

    pub fn armed_deadline(&self) -> u64 { self.deadline.load(Ordering::Acquire) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    BadLine,
    BadBit,
    /// The line already signals some notification.
    Bound,
}

/// Device interrupt line -> (notification id, bit). One word per line, so the
/// interrupt handler finds its target with one load.
pub struct IrqRoutes<const LINES: usize> {
    routes: [AtomicU64; LINES],
}

impl<const LINES: usize> Default for IrqRoutes<LINES> {
    fn default() -> Self { Self::new() }
}

impl<const LINES: usize> IrqRoutes<LINES> {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: AtomicU64 = AtomicU64::new(0);

    pub const fn new() -> Self { Self { routes: [Self::EMPTY; LINES] } }

    const fn pack(notification: u32, bit: u32) -> u64 { ((notification as u64 + 1) << 8) | bit as u64 }

    pub fn bind(&self, line: usize, notification: u32, bit: u32) -> Result<(), BindError> {
        let slot = self.routes.get(line).ok_or(BindError::BadLine)?;
        if bit >= 64 || notification == u32::MAX {
            return Err(BindError::BadBit);
        }
        slot.compare_exchange(0, Self::pack(notification, bit), Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| BindError::Bound)
    }

    /// Unbinds `line` only if it still routes to `notification`.
    pub fn unbind(&self, line: usize, notification: u32) -> bool {
        let Some(slot) = self.routes.get(line) else { return false };
        let current = slot.load(Ordering::Acquire);
        current != 0
            && (current >> 8) == notification as u64 + 1
            && slot.compare_exchange(current, 0, Ordering::AcqRel, Ordering::Acquire).is_ok()
    }

    /// The notification is going away: drops every line bound to it.
    pub fn unbind_all(&self, notification: u32) -> usize {
        (0..LINES).filter(|&line| self.unbind(line, notification)).count()
    }

    /// Where an interrupt on `line` goes: (notification id, bit mask to signal).
    pub fn route(&self, line: usize) -> Option<(u32, u64)> {
        match self.routes.get(line)?.load(Ordering::Acquire) {
            0 => None,
            w => Some((((w >> 8) - 1) as u32, 1u64 << (w & 0x3F))),
        }
    }
}
