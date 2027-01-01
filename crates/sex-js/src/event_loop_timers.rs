// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` WHATWG HTML Event Loop, Spec-Compliant Timers,
//! `AbortController`/`AbortSignal`, and Unhandled Promise Rejection Tracker.
//!
//! Implements:
//! - **Priority Task Queues** ([`TaskSource`]: `UserInteraction`, `DomManipulation`,
//!   `Networking`, `Timer`, `Idle`) with a deterministic fair scheduler and
//!   bounded-wait starvation prevention.
//! - **Microtask Checkpoint Draining** ([`EventLoop::queue_microtask`],
//!   [`EventLoop::perform_microtask_checkpoint`]) with FIFO re-entrant draining
//!   after every macrotask turn and a runaway guard ([`MAX_MICROTASKS_PER_CHECKPOINT`]).
//! - **WHATWG HTML Living Standard Timers** ([`EventLoop::set_timeout`],
//!   [`EventLoop::set_interval`], [`EventLoop::clear_timeout`],
//!   [`EventLoop::clear_interval`]) with exact nested-timer clamping
//!   (`nesting_level > 5` -> minimum delay `>= 4 ms`), monotonic virtual clock
//!   ([`EventLoop::advance_time_ms`]), deterministic `(fire_at_ms, timer_id)` ordering,
//!   and drift-free interval rescheduling.
//! - **`AbortController` / `AbortSignal`** ([`AbortController`], [`AbortSignal`],
//!   [`AbortSignal::timeout`], [`AbortSignal::any`]) with instant propagation,
//!   reason preservation, and timer-backed automatic timeout aborts.
//! - **Unhandled Promise Rejection Tracker** ([`RejectionTracker`]) implementing
//!   the `unhandledrejection` -> `rejectionhandled` lifecycle across microtask checkpoints.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;

// ---------------------------------------------------------------------------
// Constants (WHATWG HTML Living Standard)
// ---------------------------------------------------------------------------

/// Default maximum microtasks drained in a single microtask checkpoint before
/// yielding to prevent infinite `Promise.resolve().then(loop)` browser lockups.
pub const MAX_MICROTASKS_PER_CHECKPOINT: usize = 10_000;

/// HTML Living Standard §8.6 nesting level threshold above which timer delays
/// are clamped to [`HTML_TIMER_MIN_NESTED_DELAY_MS`].
pub const HTML_TIMER_NESTING_THRESHOLD: u32 = 5;

/// HTML Living Standard §8.6 minimum delay in milliseconds when timer nesting
/// level exceeds [`HTML_TIMER_NESTING_THRESHOLD`].
pub const HTML_TIMER_MIN_NESTED_DELAY_MS: u64 = 4;

/// Default maximum number of turns a non-empty task queue may wait while other
/// queues are dispatched before starvation prevention promotes it.
pub const DEFAULT_STARVATION_LIMIT: u32 = 4;

/// Default safety cap on timer firings within a single `advance_time_ms` call.
pub const DEFAULT_MAX_TIMER_FIRINGS_PER_ADVANCE: usize = 10_000;

// ---------------------------------------------------------------------------
// Identifiers
// ---------------------------------------------------------------------------

/// Unique identifier for a scheduled macrotask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

/// Unique identifier for a timer created by `set_timeout` or `set_interval`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimerId(pub u64);

/// Unique identifier for an [`AbortController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbortControllerId(pub u64);

/// Unique identifier for an [`AbortSignal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbortSignalId(pub u64);

/// Lightweight Promise identifier for [`RejectionTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PromiseId(pub u64);

// ---------------------------------------------------------------------------
// Task Sources & Fair Priority Scheduler
// ---------------------------------------------------------------------------

/// WHATWG HTML task source categories ordered from highest to lowest base priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(usize)]
pub enum TaskSource {
    /// Pointer, keyboard, and direct user input events.
    UserInteraction = 0,
    /// DOM mutation, layout, and rendering lifecycle tasks.
    DomManipulation = 1,
    /// Fetch, XHR, WebSocket, and network completion tasks.
    Networking = 2,
    /// `setTimeout` / `setInterval` timer callbacks.
    Timer = 3,
    /// Low-priority background / `requestIdleCallback` work.
    Idle = 4,
}

impl TaskSource {
    /// All task sources in descending base priority order.
    pub const ALL: [TaskSource; 5] = [
        TaskSource::UserInteraction,
        TaskSource::DomManipulation,
        TaskSource::Networking,
        TaskSource::Timer,
        TaskSource::Idle,
    ];

    /// Total number of task source queues.
    pub const COUNT: usize = 5;

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }

    /// Consecutive dispatch burst quantum before yielding to other ready queues.
    #[inline]
    const fn burst_quantum(self) -> u32 {
        match self {
            TaskSource::UserInteraction => 3,
            TaskSource::DomManipulation => 2,
            TaskSource::Networking => 2,
            TaskSource::Timer => 2,
            TaskSource::Idle => 1,
        }
    }
}

/// Callback signature for macrotasks and microtasks.
pub type LoopCallback = Box<dyn FnOnce(&mut EventLoop)>;

/// Callback signature for repeating `setInterval` timers.
pub type IntervalCallback = Box<dyn FnMut(&mut EventLoop)>;

struct Macrotask {
    id: TaskId,
    source: TaskSource,
    nesting_level: u32,
    callback: LoopCallback,
}

/// Summary of a single microtask checkpoint execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MicrotaskCheckpointReport {
    /// Number of microtasks executed during this checkpoint.
    pub drained: usize,
    /// `true` if draining stopped early because `max_microtasks_per_checkpoint` was reached.
    pub hit_limit: bool,
    /// Number of microtasks still queued after the checkpoint ended.
    pub remaining: usize,
    /// Number of newly reported `UnhandledRejection` events flushed at checkpoint end.
    pub unhandled_rejections_reported: usize,
}

/// Summary of a single macrotask turn (one macrotask + its trailing microtask checkpoint).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnSummary {
    /// ID of the executed macrotask.
    pub task_id: TaskId,
    /// Source queue from which the macrotask was selected.
    pub source: TaskSource,
    /// Report from the mandatory post-macrotask microtask checkpoint.
    pub microtasks: MicrotaskCheckpointReport,
}

/// Summary of an [`EventLoop::advance_time_ms`] virtual clock step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdvanceReport {
    /// Number of timer firings executed during the advance.
    pub timers_fired: usize,
    /// Total microtasks drained across all checkpoints during the advance.
    pub microtasks_drained: usize,
    /// `true` if any microtask checkpoint hit its safety cap.
    pub hit_microtask_limit: bool,
    /// `true` if timer firings hit the per-advance safety cap.
    pub hit_timer_firing_limit: bool,
    /// Virtual clock timestamp in milliseconds after the advance completed.
    pub now_ms: u64,
}

/// Cumulative runtime telemetry for [`EventLoop`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventLoopStats {
    pub macrotasks_executed: u64,
    pub microtasks_executed: u64,
    pub microtask_checkpoints: u64,
    pub microtask_limit_hits: u64,
    pub timers_fired: u64,
    pub starvation_promotions: u64,
}

// ---------------------------------------------------------------------------
// Compact Zero-Tombstone Open-Addressing Hash Tables (no_std, safe Rust)
// ---------------------------------------------------------------------------

const FLAT_HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
fn flat_bucket_index(key: u64, shift: u32) -> usize {
    (key.wrapping_mul(FLAT_HASH_MULT) >> shift) as usize
}

/// Open-addressing `u64 -> V` map with backward-shift deletion (zero tombstones)
/// and niche-optimized `Option<(NonZeroU64, V)>` buckets. Supports the full `u64`
/// domain including `0`.
struct FlatU64Map<V> {
    zero: Option<V>,
    buckets: Vec<Option<(NonZeroU64, V)>>,
    len_nonzero: usize,
    shift: u32,
}

impl<V> Default for FlatU64Map<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> FlatU64Map<V> {
    #[inline]
    const fn new() -> Self {
        Self {
            zero: None,
            buckets: Vec::new(),
            len_nonzero: 0,
            shift: 0,
        }
    }

    #[inline]
    fn contains_key(&self, key: u64) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    fn get(&self, key: u64) -> Option<&V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.as_ref();
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match &self.buckets[idx] {
                Some((k, v)) if *k == nz => return Some(v),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn insert(&mut self, key: u64, value: V) -> Option<V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.replace(value);
        };
        if (self.len_nonzero + 1) * 10 > self.buckets.len() * 7 {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match &mut self.buckets[idx] {
                Some((k, v)) if *k == nz => {
                    return Some(core::mem::replace(v, value));
                }
                Some(_) => idx = (idx + 1) & mask,
                slot @ None => {
                    *slot = Some((nz, value));
                    self.len_nonzero += 1;
                    return None;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) -> Option<V> {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.zero.take();
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match &self.buckets[idx] {
                Some((k, _)) if *k == nz => {
                    let (_, val) = self.buckets[idx].take().unwrap();
                    self.len_nonzero -= 1;
                    // Backward-shift deletion: restore contiguous probe chains.
                    let mut hole = idx;
                    let mut cur = (hole + 1) & mask;
                    while let Some((ck, _)) = &self.buckets[cur] {
                        let ideal = flat_bucket_index(ck.get(), self.shift);
                        if hole.wrapping_sub(ideal) & mask < cur.wrapping_sub(ideal) & mask {
                            self.buckets[hole] = self.buckets[cur].take();
                            hole = cur;
                        }
                        cur = (cur + 1) & mask;
                    }
                    return Some(val);
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let new_shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        let mut new_buckets: Vec<Option<(NonZeroU64, V)>> = Vec::with_capacity(new_cap);
        new_buckets.resize_with(new_cap, || None);

        for entry in self.buckets.drain(..) {
            if let Some((k, v)) = entry {
                let mut idx = flat_bucket_index(k.get(), new_shift);
                while new_buckets[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = Some((k, v));
            }
        }
        self.buckets = new_buckets;
        self.shift = new_shift;
    }
}

/// Open-addressing `u64` set with backward-shift deletion and full `u64` domain support.
#[derive(Default)]
struct FlatU64Set {
    has_zero: bool,
    buckets: Vec<Option<NonZeroU64>>,
    len_nonzero: usize,
    shift: u32,
}

impl FlatU64Set {
    #[inline]
    fn len(&self) -> usize {
        self.len_nonzero + usize::from(self.has_zero)
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        let Some(nz) = NonZeroU64::new(key) else {
            return self.has_zero;
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match self.buckets[idx] {
                Some(k) if k == nz => return true,
                Some(_) => idx = (idx + 1) & mask,
                None => return false,
            }
        }
    }

    #[inline]
    fn insert(&mut self, key: u64) -> bool {
        let Some(nz) = NonZeroU64::new(key) else {
            let was = self.has_zero;
            self.has_zero = true;
            return !was;
        };
        if (self.len_nonzero + 1) * 10 > self.buckets.len() * 7 {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match self.buckets[idx] {
                Some(k) if k == nz => return false,
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.buckets[idx] = Some(nz);
                    self.len_nonzero += 1;
                    return true;
                }
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) -> bool {
        let Some(nz) = NonZeroU64::new(key) else {
            let was = self.has_zero;
            self.has_zero = false;
            return was;
        };
        let cap = self.buckets.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut idx = flat_bucket_index(key, self.shift);
        loop {
            match self.buckets[idx] {
                Some(k) if k == nz => {
                    self.buckets[idx] = None;
                    self.len_nonzero -= 1;
                    let mut hole = idx;
                    let mut cur = (hole + 1) & mask;
                    while let Some(ck) = self.buckets[cur] {
                        let ideal = flat_bucket_index(ck.get(), self.shift);
                        if hole.wrapping_sub(ideal) & mask < cur.wrapping_sub(ideal) & mask {
                            self.buckets[hole] = self.buckets[cur].take();
                            hole = cur;
                        }
                        cur = (cur + 1) & mask;
                    }
                    return true;
                }
                Some(_) => idx = (idx + 1) & mask,
                None => return false,
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = if self.buckets.is_empty() {
            16
        } else {
            self.buckets.len() * 2
        };
        let new_shift = 64 - new_cap.trailing_zeros();
        let mask = new_cap - 1;
        let mut new_buckets = vec![None; new_cap];
        for entry in self.buckets.drain(..) {
            if let Some(k) = entry {
                let mut idx = flat_bucket_index(k.get(), new_shift);
                while new_buckets[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                new_buckets[idx] = Some(k);
            }
        }
        self.buckets = new_buckets;
        self.shift = new_shift;
    }
}

// ---------------------------------------------------------------------------
// Timers (4-ary Indexed Min-Heap + Slab)
// ---------------------------------------------------------------------------

const HEAP_NONE: u32 = u32::MAX;

enum TimerAction {
    Empty,
    Once(LoopCallback),
    Repeat(IntervalCallback),
    AbortTimeout(AbortSignalId),
}

struct TimerSlot {
    interval_ms: Option<u64>,
    nesting_level: u32,
    /// Current position in `timer_heap`, or `HEAP_NONE` if freed or currently executing.
    heap_pos: u32,
    action: TimerAction,
}

#[derive(Clone, Copy)]
struct TimerHeapNode {
    fire_at_ms: u64,
    timer_id: u64,
    slot: u32,
}

impl TimerHeapNode {
    #[inline(always)]
    fn is_earlier_than(self, other: Self) -> bool {
        self.fire_at_ms < other.fire_at_ms
            || (self.fire_at_ms == other.fire_at_ms && self.timer_id < other.timer_id)
    }
}

// ---------------------------------------------------------------------------
// AbortController & AbortSignal (WHATWG DOM §3.1)
// ---------------------------------------------------------------------------

/// Reason attached to an aborted [`AbortSignal`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbortReason {
    /// Default DOMException `"AbortError"` when aborted without an explicit reason.
    AbortError(String),
    /// DOMException `"TimeoutError"` produced by `AbortSignal.timeout(ms)`.
    TimeoutError(String),
    /// User-supplied custom abort reason.
    Custom(String),
}

impl AbortReason {
    /// Default `"AbortError"` reason.
    pub fn default_abort() -> Self {
        Self::AbortError("The operation was aborted.".to_string())
    }

    /// Default `"TimeoutError"` reason for `AbortSignal.timeout(ms)`.
    pub fn timeout(delay_ms: u64) -> Self {
        let mut msg = String::from("signal timed out after ");
        push_u64_decimal(&mut msg, delay_ms);
        msg.push_str(" ms");
        Self::TimeoutError(msg)
    }

    /// Custom string reason.
    pub fn custom(reason: impl Into<String>) -> Self {
        Self::Custom(reason.into())
    }

    /// Human-readable message for this abort reason.
    pub fn message(&self) -> &str {
        match self {
            Self::AbortError(m) | Self::TimeoutError(m) | Self::Custom(m) => m.as_str(),
        }
    }
}

impl fmt::Display for AbortReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbortError(m) => write!(f, "AbortError: {}", m),
            Self::TimeoutError(m) => write!(f, "TimeoutError: {}", m),
            Self::Custom(m) => write!(f, "{}", m),
        }
    }
}

/// Callback invoked synchronously when an [`AbortSignal`] transitions to aborted.
pub type AbortListener = Box<dyn FnOnce(&AbortReason)>;

struct AbortSignalState {
    aborted: bool,
    reason: Option<AbortReason>,
    listeners: Vec<AbortListener>,
    /// Composite signals created via `AbortSignal::any` that depend on this signal.
    dependents: Vec<AbortSignalId>,
    /// Optional backing timer for `AbortSignal::timeout`.
    timeout_timer: Option<TimerId>,
}

impl AbortSignalState {
    fn new() -> Self {
        Self {
            aborted: false,
            reason: None,
            listeners: Vec::new(),
            dependents: Vec::new(),
            timeout_timer: None,
        }
    }

    fn new_aborted(reason: AbortReason) -> Self {
        Self {
            aborted: true,
            reason: Some(reason),
            listeners: Vec::new(),
            dependents: Vec::new(),
            timeout_timer: None,
        }
    }
}

/// Ergonomic handle to an `AbortController` managed by an [`EventLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbortController {
    controller_id: AbortControllerId,
    signal_id: AbortSignalId,
}

impl AbortController {
    /// Creates a new `AbortController` and its paired [`AbortSignal`] on `el`.
    pub fn new(el: &mut EventLoop) -> Self {
        let (controller_id, signal_id) = el.create_abort_controller();
        Self {
            controller_id,
            signal_id,
        }
    }

    /// Returns the controller's unique ID.
    #[inline]
    pub fn id(self) -> AbortControllerId {
        self.controller_id
    }

    /// Returns the paired [`AbortSignal`] handle.
    #[inline]
    pub fn signal(self) -> AbortSignal {
        AbortSignal { id: self.signal_id }
    }

    /// Aborts the controller's signal with an optional `reason`, propagating
    /// synchronously to all listeners and dependent composite signals.
    /// Returns `true` if this call triggered the abort, or `false` if already aborted.
    pub fn abort(self, el: &mut EventLoop, reason: Option<AbortReason>) -> bool {
        el.abort_controller(self.controller_id, reason)
    }
}

/// Ergonomic handle to an `AbortSignal` managed by an [`EventLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbortSignal {
    id: AbortSignalId,
}

impl AbortSignal {
    /// Wraps an existing [`AbortSignalId`].
    #[inline]
    pub const fn from_id(id: AbortSignalId) -> Self {
        Self { id }
    }

    /// Returns the underlying [`AbortSignalId`].
    #[inline]
    pub const fn id(self) -> AbortSignalId {
        self.id
    }

    /// `AbortSignal.abort(reason)`: returns a signal that is already aborted.
    pub fn abort(el: &mut EventLoop, reason: Option<AbortReason>) -> Self {
        Self {
            id: el.abort_signal_abort(reason),
        }
    }

    /// `AbortSignal.timeout(ms)`: returns a signal that automatically aborts
    /// with [`AbortReason::TimeoutError`] after `delay_ms` milliseconds.
    pub fn timeout(el: &mut EventLoop, delay_ms: u64) -> Self {
        Self {
            id: el.abort_signal_timeout(delay_ms),
        }
    }

    /// `AbortSignal.any(signals)`: returns a composite signal that aborts as soon
    /// as any of the input `signals` aborts, preserving the first aborting signal's reason.
    pub fn any(el: &mut EventLoop, signals: &[AbortSignal]) -> Self {
        Self {
            id: el.abort_signal_any_handles(signals),
        }
    }

    /// Returns `true` if this signal has been aborted.
    #[inline]
    pub fn aborted(self, el: &EventLoop) -> bool {
        el.signal_aborted(self.id)
    }

    /// Returns the abort reason if this signal has been aborted.
    #[inline]
    pub fn reason(self, el: &EventLoop) -> Option<&AbortReason> {
        el.signal_reason(self.id)
    }

    /// Returns `Err(reason)` if aborted, or `Ok(())` if still active.
    #[inline]
    pub fn throw_if_aborted(self, el: &EventLoop) -> Result<(), AbortReason> {
        el.signal_throw_if_aborted(self.id)
    }

    /// Registers a one-shot listener invoked synchronously when this signal aborts.
    pub fn on_abort<F>(self, el: &mut EventLoop, listener: F)
    where
        F: FnOnce(&AbortReason) + 'static,
    {
        el.on_abort(self.id, listener);
    }
}

// ---------------------------------------------------------------------------
// Unhandled Promise Rejection Tracker (WHATWG HTML §8.1.7.3.1)
// ---------------------------------------------------------------------------

/// Lifecycle event emitted by [`RejectionTracker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectionEvent {
    /// Emitted at microtask checkpoint when a rejected promise has no rejection handler.
    UnhandledRejection {
        promise_id: PromiseId,
        reason: String,
    },
    /// Emitted when a rejection handler attaches to a previously reported unhandled rejection.
    RejectionHandled {
        promise_id: PromiseId,
    },
}

/// Tracks rejected promises across microtask checkpoints per WHATWG HTML §8.1.7.3.1.
#[derive(Default)]
pub struct RejectionTracker {
    /// Rejections created during the current turn that haven't hit a checkpoint yet.
    pending_unhandled: FlatU64Map<String>,
    /// Insertion order for deterministic `UnhandledRejection` emission.
    pending_order: VecDeque<PromiseId>,
    /// Promises that already emitted `UnhandledRejection` and remain unhandled.
    reported_unhandled: FlatU64Set,
    /// Emitted events log.
    events: Vec<RejectionEvent>,
}

impl RejectionTracker {
    /// Creates an empty [`RejectionTracker`].
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn has_pending(&self) -> bool {
        !self.pending_order.is_empty()
    }

    /// HostPromiseRejectionTracker(`promise`, `"reject"`):
    /// records a rejected promise that currently has no rejection handler.
    pub fn on_reject(&mut self, promise_id: PromiseId, reason: impl Into<String>) {
        if self.reported_unhandled.contains(promise_id.0) {
            return;
        }
        if self
            .pending_unhandled
            .insert(promise_id.0, reason.into())
            .is_none()
        {
            self.pending_order.push_back(promise_id);
        }
    }

    /// HostPromiseRejectionTracker(`promise`, `"handle"`):
    /// records that a rejection handler was attached to `promise_id`.
    ///
    /// - If caught *before* the microtask checkpoint, cancels the pending report
    ///   without emitting any event.
    /// - If caught *after* `UnhandledRejection` was already emitted, emits
    ///   [`RejectionEvent::RejectionHandled`].
    pub fn on_handle(&mut self, promise_id: PromiseId) {
        if self.pending_unhandled.remove(promise_id.0).is_some() {
            // Handled before checkpoint — suppress UnhandledRejection completely.
            return;
        }
        if self.reported_unhandled.remove(promise_id.0) {
            self.events
                .push(RejectionEvent::RejectionHandled { promise_id });
        }
    }

    /// Flushes all still-unhandled rejections into [`RejectionEvent::UnhandledRejection`]
    /// events. Called automatically at the end of every microtask checkpoint.
    /// Returns the number of newly emitted `UnhandledRejection` events.
    pub fn notify_about_rejected_promises(&mut self) -> usize {
        if self.pending_order.is_empty() {
            return 0;
        }
        let mut emitted = 0usize;
        while let Some(promise_id) = self.pending_order.pop_front() {
            if let Some(reason) = self.pending_unhandled.remove(promise_id.0) {
                self.reported_unhandled.insert(promise_id.0);
                self.events
                    .push(RejectionEvent::UnhandledRejection { promise_id, reason });
                emitted += 1;
            }
        }
        emitted
    }

    /// Returns a slice of all emitted rejection events so far.
    #[inline]
    pub fn events(&self) -> &[RejectionEvent] {
        &self.events
    }

    /// Drains and returns all emitted rejection events.
    pub fn drain_events(&mut self) -> Vec<RejectionEvent> {
        core::mem::take(&mut self.events)
    }

    /// Returns `true` if `promise_id` has been reported as unhandled and is still unhandled.
    #[inline]
    pub fn is_reported_unhandled(&self, promise_id: PromiseId) -> bool {
        self.reported_unhandled.contains(promise_id.0)
    }

    /// Returns `true` if `promise_id` is pending notification at the next microtask checkpoint.
    #[inline]
    pub fn is_pending_unhandled(&self, promise_id: PromiseId) -> bool {
        self.pending_unhandled.contains_key(promise_id.0)
    }

    /// Number of currently reported unhandled rejections that have not yet been handled.
    #[inline]
    pub fn reported_unhandled_count(&self) -> usize {
        self.reported_unhandled.len()
    }
}

// ---------------------------------------------------------------------------
// EventLoop
// ---------------------------------------------------------------------------

/// WHATWG HTML Event Loop with fair priority task queues, bounded microtask
/// checkpoints, spec-compliant nested-clamped timers, `AbortController`/`AbortSignal`,
/// and unhandled promise rejection tracking.
pub struct EventLoop {
    // Priority task queues indexed by TaskSource::index()
    task_queues: [VecDeque<Macrotask>; TaskSource::COUNT],
    // Bitmask of non-empty task queues (bit i set iff !task_queues[i].is_empty())
    ready_mask: u8,
    total_pending_tasks: usize,
    // Consecutive turns each queue has waited while ready
    turns_waiting: [u32; TaskSource::COUNT],
    // Burst tracking for fair priority scheduling
    last_dispatched_source: Option<TaskSource>,
    consecutive_from_source: u32,
    starvation_limit: u32,

    // Microtask queue & checkpoint state
    microtask_queue: VecDeque<LoopCallback>,
    performing_microtask_checkpoint: bool,
    max_microtasks_per_checkpoint: usize,

    // Virtual monotonic clock & 4-ary indexed min-heap timer engine
    now_ms: u64,
    timer_nesting_level: u32,
    timer_slots: Vec<TimerSlot>,
    free_timer_slots: Vec<u32>,
    timer_heap: Vec<TimerHeapNode>,
    timer_index: FlatU64Map<u32>,
    active_timers: usize,
    running_timer_id: Option<TimerId>,
    running_timer_cancelled: bool,
    max_timer_firings_per_advance: usize,

    // O(1) direct-indexed AbortController / AbortSignal registry (ID 1 -> index 0)
    controllers: Vec<AbortSignalId>,
    signals: Vec<AbortSignalState>,

    // Unhandled promise rejection tracker
    rejection_tracker: RejectionTracker,

    // Monotonic ID generators
    next_task_id: u64,
    next_timer_id: u64,

    // Telemetry
    stats: EventLoopStats,
}

impl Default for EventLoop {
    fn default() -> Self {
        Self::new()
    }
}

impl EventLoop {
    /// Creates a new [`EventLoop`] with WHATWG HTML defaults.
    pub fn new() -> Self {
        Self {
            task_queues: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
            ready_mask: 0,
            total_pending_tasks: 0,
            turns_waiting: [0; TaskSource::COUNT],
            last_dispatched_source: None,
            consecutive_from_source: 0,
            starvation_limit: DEFAULT_STARVATION_LIMIT,
            microtask_queue: VecDeque::new(),
            performing_microtask_checkpoint: false,
            max_microtasks_per_checkpoint: MAX_MICROTASKS_PER_CHECKPOINT,
            now_ms: 0,
            timer_nesting_level: 0,
            timer_slots: Vec::new(),
            free_timer_slots: Vec::new(),
            timer_heap: Vec::new(),
            timer_index: FlatU64Map::new(),
            active_timers: 0,
            running_timer_id: None,
            running_timer_cancelled: false,
            max_timer_firings_per_advance: DEFAULT_MAX_TIMER_FIRINGS_PER_ADVANCE,
            controllers: Vec::new(),
            signals: Vec::new(),
            rejection_tracker: RejectionTracker::new(),
            next_task_id: 1,
            next_timer_id: 1,
            stats: EventLoopStats::default(),
        }
    }

    /// Overrides the maximum microtasks drained per checkpoint (clamped to `>= 1`).
    pub fn with_max_microtasks_per_checkpoint(mut self, limit: usize) -> Self {
        self.max_microtasks_per_checkpoint = limit.max(1);
        self
    }

    /// Overrides the starvation prevention threshold (clamped to `>= 1`).
    pub fn with_starvation_limit(mut self, limit: u32) -> Self {
        self.starvation_limit = limit.max(1);
        self
    }

    /// Overrides the safety cap on timer firings per `advance_time_ms` call (clamped to `>= 1`).
    pub fn with_max_timer_firings_per_advance(mut self, limit: usize) -> Self {
        self.max_timer_firings_per_advance = limit.max(1);
        self
    }

    // -----------------------------------------------------------------------
    // Inspection
    // -----------------------------------------------------------------------

    /// Current monotonic virtual clock time in milliseconds.
    #[inline]
    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// Current HTML timer nesting depth (0 outside timer callbacks).
    #[inline]
    pub fn timer_nesting_level(&self) -> u32 {
        self.timer_nesting_level
    }

    /// Total queued macrotasks across all [`TaskSource`] queues.
    #[inline]
    pub fn pending_task_count(&self) -> usize {
        self.total_pending_tasks
    }

    /// Queued macrotasks in a specific [`TaskSource`] queue.
    #[inline]
    pub fn pending_task_count_for(&self, source: TaskSource) -> usize {
        self.task_queues[source.index()].len()
    }

    /// Number of queued microtasks awaiting the next checkpoint.
    #[inline]
    pub fn pending_microtask_count(&self) -> usize {
        self.microtask_queue.len()
    }

    /// Number of currently active (scheduled, uncancelled) timers.
    #[inline]
    pub fn active_timer_count(&self) -> usize {
        self.active_timers
    }

    /// Cumulative event loop telemetry.
    #[inline]
    pub fn stats(&self) -> EventLoopStats {
        self.stats
    }

    /// Read-only access to the [`RejectionTracker`].
    #[inline]
    pub fn rejection_tracker(&self) -> &RejectionTracker {
        &self.rejection_tracker
    }

    /// Mutable access to the [`RejectionTracker`].
    #[inline]
    pub fn rejection_tracker_mut(&mut self) -> &mut RejectionTracker {
        &mut self.rejection_tracker
    }

    // -----------------------------------------------------------------------
    // Macrotask Queues & Fair Priority Scheduling
    // -----------------------------------------------------------------------

    /// Enqueues a macrotask into the specified [`TaskSource`] FIFO queue.
    pub fn queue_task<F>(&mut self, source: TaskSource, callback: F) -> TaskId
    where
        F: FnOnce(&mut EventLoop) + 'static,
    {
        let id = TaskId(self.next_task_id);
        self.next_task_id += 1;
        let idx = source.index();
        self.task_queues[idx].push_back(Macrotask {
            id,
            source,
            nesting_level: 0,
            callback: Box::new(callback),
        });
        self.ready_mask |= 1u8 << idx;
        self.total_pending_tasks += 1;
        id
    }

    /// Selects the next non-empty [`TaskSource`] using deterministic fair priority
    /// scheduling with starvation prevention.
    #[inline]
    fn select_next_source(&mut self) -> Option<TaskSource> {
        let mask = self.ready_mask;
        if mask == 0 {
            return None;
        }

        // 1. Starvation prevention: iterate only non-empty queues in base-priority
        //    order so ties naturally prefer higher base priority.
        let mut starved_idx: Option<usize> = None;
        let mut best_age: u32 = 0;
        let mut bits = mask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let age = self.turns_waiting[idx];
            if age >= self.starvation_limit && (starved_idx.is_none() || age > best_age) {
                starved_idx = Some(idx);
                best_age = age;
            }
        }
        if let Some(idx) = starved_idx {
            self.stats.starvation_promotions += 1;
            return Some(TaskSource::ALL[idx]);
        }

        // 2. Priority order with burst quantum: exclude the last dispatched source
        //    when it has exhausted its consecutive quantum and another queue is ready.
        let mut candidate_mask = mask;
        if mask.count_ones() > 1 {
            if let Some(last) = self.last_dispatched_source {
                if self.consecutive_from_source >= last.burst_quantum() {
                    candidate_mask &= !(1u8 << last.index());
                }
            }
        }
        Some(TaskSource::ALL[candidate_mask.trailing_zeros() as usize])
    }

    /// Pops the next macrotask according to fair priority scheduling and updates
    /// wait/burst counters.
    fn pop_next_task(&mut self) -> Option<Macrotask> {
        let chosen = self.select_next_source()?;
        let chosen_idx = chosen.index();
        let task = self.task_queues[chosen_idx].pop_front()?;
        self.total_pending_tasks -= 1;
        if self.task_queues[chosen_idx].is_empty() {
            self.ready_mask &= !(1u8 << chosen_idx);
        }

        // Update burst tracking
        if self.last_dispatched_source == Some(chosen) {
            self.consecutive_from_source += 1;
        } else {
            self.last_dispatched_source = Some(chosen);
            self.consecutive_from_source = 1;
        }

        // Update starvation ages: reset chosen & empty queues, age other ready queues.
        let ready = self.ready_mask;
        for idx in 0..TaskSource::COUNT {
            if idx == chosen_idx || (ready & (1u8 << idx)) == 0 {
                self.turns_waiting[idx] = 0;
            } else {
                self.turns_waiting[idx] = self.turns_waiting[idx].saturating_add(1);
            }
        }

        Some(task)
    }

    /// Executes a single macrotask turn followed immediately by a full microtask
    /// checkpoint. Returns `None` if all macrotask queues are empty.
    pub fn run_next_task(&mut self) -> Option<TurnSummary> {
        let task = self.pop_next_task()?;
        let prev_nesting = self.timer_nesting_level;
        self.timer_nesting_level = task.nesting_level;
        (task.callback)(self);
        self.timer_nesting_level = prev_nesting;
        self.stats.macrotasks_executed += 1;

        let microtasks = self.perform_microtask_checkpoint();
        Some(TurnSummary {
            task_id: task.id,
            source: task.source,
            microtasks,
        })
    }

    /// Drains all currently queued microtasks (if any) and then runs macrotasks
    /// (each followed by its microtask checkpoint) until all queues are empty or
    /// `max_turns` macrotasks have executed.
    pub fn run_until_idle(&mut self, max_turns: usize) -> usize {
        if !self.microtask_queue.is_empty() {
            let _ = self.perform_microtask_checkpoint();
        }
        let mut executed = 0usize;
        while executed < max_turns {
            if self.run_next_task().is_none() {
                break;
            }
            executed += 1;
        }
        executed
    }

    // -----------------------------------------------------------------------
    // Microtask Queue & Checkpoint Draining
    // -----------------------------------------------------------------------

    /// Enqueues a microtask onto the FIFO microtask queue.
    pub fn queue_microtask<F>(&mut self, callback: F)
    where
        F: FnOnce(&mut EventLoop) + 'static,
    {
        self.microtask_queue.push_back(Box::new(callback));
    }

    /// Performs a WHATWG HTML §8.1.7.3 microtask checkpoint:
    /// - Re-entrancy guarded (nested calls return immediately).
    /// - Drains all microtasks in FIFO order, including microtasks queued while
    ///   draining, up to `max_microtasks_per_checkpoint`.
    /// - Flushes pending unhandled promise rejections at the end of the checkpoint.
    pub fn perform_microtask_checkpoint(&mut self) -> MicrotaskCheckpointReport {
        if self.performing_microtask_checkpoint {
            return MicrotaskCheckpointReport {
                drained: 0,
                hit_limit: false,
                remaining: self.microtask_queue.len(),
                unhandled_rejections_reported: 0,
            };
        }

        self.stats.microtask_checkpoints += 1;

        if self.microtask_queue.is_empty() {
            let unhandled_rejections_reported = if self.rejection_tracker.has_pending() {
                self.rejection_tracker.notify_about_rejected_promises()
            } else {
                0
            };
            return MicrotaskCheckpointReport {
                drained: 0,
                hit_limit: false,
                remaining: 0,
                unhandled_rejections_reported,
            };
        }

        self.performing_microtask_checkpoint = true;

        let mut drained = 0usize;
        let mut hit_limit = false;
        let limit = self.max_microtasks_per_checkpoint;

        while !self.microtask_queue.is_empty() {
            if drained >= limit {
                hit_limit = true;
                self.stats.microtask_limit_hits += 1;
                break;
            }
            if let Some(cb) = self.microtask_queue.pop_front() {
                cb(self);
                drained += 1;
                self.stats.microtasks_executed += 1;
            }
        }

        let unhandled_rejections_reported = if self.rejection_tracker.has_pending() {
            self.rejection_tracker.notify_about_rejected_promises()
        } else {
            0
        };

        self.performing_microtask_checkpoint = false;

        MicrotaskCheckpointReport {
            drained,
            hit_limit,
            remaining: self.microtask_queue.len(),
            unhandled_rejections_reported,
        }
    }

    // -----------------------------------------------------------------------
    // 4-ary Indexed Min-Heap Primitives (O(log_4 N) insert / pop / cancel)
    // -----------------------------------------------------------------------

    #[inline]
    fn heap_sift_up(&mut self, mut pos: usize) {
        let node = self.timer_heap[pos];
        while pos > 0 {
            let parent = (pos - 1) >> 2;
            let parent_node = self.timer_heap[parent];
            if node.is_earlier_than(parent_node) {
                self.timer_heap[pos] = parent_node;
                self.timer_slots[parent_node.slot as usize].heap_pos = pos as u32;
                pos = parent;
            } else {
                break;
            }
        }
        self.timer_heap[pos] = node;
        self.timer_slots[node.slot as usize].heap_pos = pos as u32;
    }

    #[inline]
    fn heap_sift_down(&mut self, mut pos: usize) {
        let len = self.timer_heap.len();
        let node = self.timer_heap[pos];
        loop {
            let first = (pos << 2) + 1;
            if first >= len {
                break;
            }
            let mut best = first;
            let mut best_node = self.timer_heap[first];
            let end = (first + 4).min(len);
            let mut c = first + 1;
            while c < end {
                let cand = self.timer_heap[c];
                if cand.is_earlier_than(best_node) {
                    best = c;
                    best_node = cand;
                }
                c += 1;
            }
            if best_node.is_earlier_than(node) {
                self.timer_heap[pos] = best_node;
                self.timer_slots[best_node.slot as usize].heap_pos = pos as u32;
                pos = best;
            } else {
                break;
            }
        }
        self.timer_heap[pos] = node;
        self.timer_slots[node.slot as usize].heap_pos = pos as u32;
    }

    #[inline]
    fn heap_push(&mut self, node: TimerHeapNode) {
        let pos = self.timer_heap.len();
        self.timer_heap.push(node);
        self.heap_sift_up(pos);
    }

    #[inline]
    fn heap_pop(&mut self) -> Option<TimerHeapNode> {
        if self.timer_heap.is_empty() {
            return None;
        }
        let top = self.timer_heap[0];
        self.timer_slots[top.slot as usize].heap_pos = HEAP_NONE;
        let last = self.timer_heap.pop().unwrap();
        if !self.timer_heap.is_empty() {
            self.timer_heap[0] = last;
            self.heap_sift_down(0);
        }
        Some(top)
    }

    #[inline]
    fn heap_remove_at(&mut self, pos: usize) {
        let removed = self.timer_heap[pos];
        self.timer_slots[removed.slot as usize].heap_pos = HEAP_NONE;
        let last = self.timer_heap.pop().unwrap();
        if pos < self.timer_heap.len() {
            self.timer_heap[pos] = last;
            if pos > 0 && last.is_earlier_than(self.timer_heap[(pos - 1) >> 2]) {
                self.heap_sift_up(pos);
            } else {
                self.heap_sift_down(pos);
            }
        }
    }

    #[inline]
    fn alloc_timer_slot(&mut self, slot_data: TimerSlot) -> u32 {
        if let Some(idx) = self.free_timer_slots.pop() {
            self.timer_slots[idx as usize] = slot_data;
            idx
        } else {
            let idx = self.timer_slots.len() as u32;
            self.timer_slots.push(slot_data);
            idx
        }
    }

    #[inline]
    fn schedule_timer_entry(
        &mut self,
        fire_at_ms: u64,
        interval_ms: Option<u64>,
        nesting_level: u32,
        action: TimerAction,
    ) -> TimerId {
        let id = TimerId(self.next_timer_id);
        self.next_timer_id += 1;

        let slot = self.alloc_timer_slot(TimerSlot {
            interval_ms,
            nesting_level,
            heap_pos: HEAP_NONE,
            action,
        });
        self.timer_index.insert(id.0, slot);
        self.heap_push(TimerHeapNode {
            fire_at_ms,
            timer_id: id.0,
            slot,
        });
        self.active_timers += 1;
        id
    }

    // -----------------------------------------------------------------------
    // HTML Spec Timers (setTimeout / setInterval / clearTimeout / clearInterval)
    // -----------------------------------------------------------------------

    /// Computes the effective HTML delay and child nesting level per HTML §8.6:
    /// nesting level > 5 forces delay >= 4 ms.
    #[inline]
    fn compute_timer_schedule(&self, requested_delay_ms: u64) -> (u32, u64) {
        let child_nesting = self.timer_nesting_level.saturating_add(1);
        let effective_delay = if child_nesting > HTML_TIMER_NESTING_THRESHOLD
            && requested_delay_ms < HTML_TIMER_MIN_NESTED_DELAY_MS
        {
            HTML_TIMER_MIN_NESTED_DELAY_MS
        } else {
            requested_delay_ms
        };
        (child_nesting, effective_delay)
    }

    /// Schedules a one-shot timer (`setTimeout`).
    ///
    /// Applies HTML Living Standard nested-timer clamping: if the resulting
    /// nesting level exceeds 5, delays under `4 ms` are clamped to `4 ms`.
    pub fn set_timeout<F>(&mut self, delay_ms: u64, callback: F) -> TimerId
    where
        F: FnOnce(&mut EventLoop) + 'static,
    {
        let (nesting_level, effective_delay) = self.compute_timer_schedule(delay_ms);
        let fire_at_ms = self.now_ms.saturating_add(effective_delay);
        self.schedule_timer_entry(
            fire_at_ms,
            None,
            nesting_level,
            TimerAction::Once(Box::new(callback)),
        )
    }

    /// Schedules a repeating timer (`setInterval`).
    ///
    /// Applies HTML Living Standard nested-timer clamping (`nesting_level > 5` -> `>= 4 ms`)
    /// on both initial scheduling and subsequent interval reschedules.
    pub fn set_interval<F>(&mut self, interval_ms: u64, callback: F) -> TimerId
    where
        F: FnMut(&mut EventLoop) + 'static,
    {
        let (nesting_level, effective_delay) = self.compute_timer_schedule(interval_ms);
        let fire_at_ms = self.now_ms.saturating_add(effective_delay);
        self.schedule_timer_entry(
            fire_at_ms,
            Some(interval_ms),
            nesting_level,
            TimerAction::Repeat(Box::new(callback)),
        )
    }

    /// Cancels a timer scheduled by `set_timeout` or `set_interval`.
    /// Returns `true` if the timer existed and was cancelled.
    pub fn clear_timeout(&mut self, id: TimerId) -> bool {
        if self.running_timer_id == Some(id) {
            if !self.running_timer_cancelled {
                self.running_timer_cancelled = true;
                return true;
            }
            return false;
        }
        let Some(&slot_idx) = self.timer_index.get(id.0) else {
            return false;
        };
        let heap_pos = self.timer_slots[slot_idx as usize].heap_pos;
        if heap_pos == HEAP_NONE {
            // Currently executing in an outer frame; matches baseline where it was removed.
            return false;
        }
        self.timer_index.remove(id.0);
        self.heap_remove_at(heap_pos as usize);
        self.timer_slots[slot_idx as usize].action = TimerAction::Empty;
        self.free_timer_slots.push(slot_idx);
        self.active_timers -= 1;
        true
    }

    /// Cancels a repeating timer (shares the same ID space as [`Self::clear_timeout`]).
    #[inline]
    pub fn clear_interval(&mut self, id: TimerId) -> bool {
        self.clear_timeout(id)
    }

    /// Advances the monotonic virtual clock by `delta_ms`, firing all due timers
    /// in deterministic `(fire_at_ms, timer_id)` order.
    ///
    /// - Each due timer advances `now_ms` to its scheduled `fire_at_ms` before executing
    ///   so any child timers scheduled inside its callback are anchored accurately.
    /// - A full microtask checkpoint runs after every timer callback.
    /// - Repeating `setInterval` timers reschedule at `fire_at_ms + effective_interval`
    ///   (without cumulative drift) unless cancelled inside their own callback.
    pub fn advance_time_ms(&mut self, delta_ms: u64) -> AdvanceReport {
        let target_ms = self.now_ms.saturating_add(delta_ms);
        let mut report = AdvanceReport::default();

        loop {
            let Some(&top) = self.timer_heap.first() else {
                break;
            };
            if top.fire_at_ms > target_ms {
                break;
            }

            if report.timers_fired >= self.max_timer_firings_per_advance {
                report.hit_timer_firing_limit = true;
                break;
            }

            let popped = self.heap_pop().unwrap();
            let fire_at = popped.fire_at_ms;
            let id = TimerId(popped.timer_id);
            let slot_idx = popped.slot;

            self.active_timers -= 1;
            let slot_ref = &mut self.timer_slots[slot_idx as usize];
            let entry_nesting = slot_ref.nesting_level;
            let entry_interval = slot_ref.interval_ms;
            let action = core::mem::replace(&mut slot_ref.action, TimerAction::Empty);

            // Advance monotonic clock to the exact scheduled firing timestamp.
            if fire_at > self.now_ms {
                self.now_ms = fire_at;
            }

            let prev_nesting = self.timer_nesting_level;
            let prev_running_id = self.running_timer_id;
            let prev_running_cancelled = self.running_timer_cancelled;

            self.timer_nesting_level = entry_nesting;
            self.running_timer_id = Some(id);
            self.running_timer_cancelled = false;

            match action {
                TimerAction::Once(cb) => {
                    // Free slot and ID mapping immediately so child timers can reuse it.
                    self.timer_index.remove(id.0);
                    self.free_timer_slots.push(slot_idx);
                    cb(self);
                }
                TimerAction::Repeat(mut cb) => {
                    cb(self);
                    if !self.running_timer_cancelled {
                        let next_nesting = entry_nesting.saturating_add(1);
                        let base_interval = entry_interval.unwrap_or(0);
                        let effective_interval = if next_nesting > HTML_TIMER_NESTING_THRESHOLD
                            && base_interval < HTML_TIMER_MIN_NESTED_DELAY_MS
                        {
                            HTML_TIMER_MIN_NESTED_DELAY_MS
                        } else {
                            base_interval
                        };
                        // Anchor to `fire_at` to prevent drift accumulation across steps.
                        let next_fire_at =
                            fire_at.saturating_add(effective_interval).max(self.now_ms);
                        // Reuse the existing slot and ID mapping in-place.
                        let slot_ref = &mut self.timer_slots[slot_idx as usize];
                        slot_ref.nesting_level = next_nesting;
                        slot_ref.action = TimerAction::Repeat(cb);
                        self.heap_push(TimerHeapNode {
                            fire_at_ms: next_fire_at,
                            timer_id: id.0,
                            slot: slot_idx,
                        });
                        self.active_timers += 1;
                    } else {
                        self.timer_index.remove(id.0);
                        self.free_timer_slots.push(slot_idx);
                    }
                }
                TimerAction::AbortTimeout(signal_id) => {
                    self.timer_index.remove(id.0);
                    self.free_timer_slots.push(slot_idx);
                    let delay = entry_interval.unwrap_or(0);
                    self.abort_signal_internal(signal_id, AbortReason::timeout(delay));
                }
                TimerAction::Empty => {}
            }

            self.timer_nesting_level = prev_nesting;
            self.running_timer_id = prev_running_id;
            self.running_timer_cancelled = prev_running_cancelled;

            report.timers_fired += 1;
            self.stats.timers_fired += 1;

            if self.microtask_queue.is_empty()
                && !self.performing_microtask_checkpoint
                && !self.rejection_tracker.has_pending()
            {
                self.stats.microtask_checkpoints += 1;
            } else {
                let cp = self.perform_microtask_checkpoint();
                report.microtasks_drained += cp.drained;
                if cp.hit_limit {
                    report.hit_microtask_limit = true;
                }
            }
        }

        if target_ms > self.now_ms {
            self.now_ms = target_ms;
        }
        report.now_ms = self.now_ms;
        report
    }

    // -----------------------------------------------------------------------
    // AbortController & AbortSignal Registry (O(1) Direct-Indexed Storage)
    // -----------------------------------------------------------------------

    #[inline]
    fn signal_index(signal_id: AbortSignalId) -> Option<usize> {
        signal_id
            .0
            .checked_sub(1)
            .and_then(|i| usize::try_from(i).ok())
    }

    #[inline]
    fn controller_index(controller_id: AbortControllerId) -> Option<usize> {
        controller_id
            .0
            .checked_sub(1)
            .and_then(|i| usize::try_from(i).ok())
    }

    /// Creates a new `AbortController` and its paired `AbortSignal`.
    pub fn create_abort_controller(&mut self) -> (AbortControllerId, AbortSignalId) {
        let signal_id = self.alloc_signal(AbortSignalState::new());
        let controller_id = AbortControllerId((self.controllers.len() as u64) + 1);
        self.controllers.push(signal_id);
        (controller_id, signal_id)
    }

    #[inline]
    fn alloc_signal(&mut self, state: AbortSignalState) -> AbortSignalId {
        let id = AbortSignalId((self.signals.len() as u64) + 1);
        self.signals.push(state);
        id
    }

    /// Aborts the signal controlled by `controller_id` with an optional `reason`.
    /// Returns `true` if this call caused the abort transition.
    pub fn abort_controller(
        &mut self,
        controller_id: AbortControllerId,
        reason: Option<AbortReason>,
    ) -> bool {
        let Some(&signal_id) = Self::controller_index(controller_id)
            .and_then(|idx| self.controllers.get(idx))
        else {
            return false;
        };
        self.abort_signal_internal(signal_id, reason.unwrap_or_else(AbortReason::default_abort))
    }

    /// `AbortSignal.abort(reason)`: creates an already-aborted signal.
    pub fn abort_signal_abort(&mut self, reason: Option<AbortReason>) -> AbortSignalId {
        let r = reason.unwrap_or_else(AbortReason::default_abort);
        self.alloc_signal(AbortSignalState::new_aborted(r))
    }

    /// `AbortSignal.timeout(ms)`: creates a signal that automatically aborts with
    /// [`AbortReason::TimeoutError`] after `delay_ms` milliseconds on the virtual clock.
    pub fn abort_signal_timeout(&mut self, delay_ms: u64) -> AbortSignalId {
        let signal_id = self.alloc_signal(AbortSignalState::new());
        let fire_at_ms = self.now_ms.saturating_add(delay_ms);
        let timer_id = self.schedule_timer_entry(
            fire_at_ms,
            // Store requested delay for informative TimeoutError message.
            Some(delay_ms),
            1,
            TimerAction::AbortTimeout(signal_id),
        );
        if let Some(idx) = Self::signal_index(signal_id) {
            self.signals[idx].timeout_timer = Some(timer_id);
        }
        signal_id
    }

    fn abort_signal_any_handles(&mut self, signals: &[AbortSignal]) -> AbortSignalId {
        for s in signals {
            if let Some(state) = Self::signal_index(s.id).and_then(|i| self.signals.get(i)) {
                if state.aborted {
                    let reason = state
                        .reason
                        .clone()
                        .unwrap_or_else(AbortReason::default_abort);
                    return self.alloc_signal(AbortSignalState::new_aborted(reason));
                }
            }
        }

        let composite_id = self.alloc_signal(AbortSignalState::new());
        for s in signals {
            if let Some(state) = Self::signal_index(s.id).and_then(|i| self.signals.get_mut(i)) {
                // `composite_id` is freshly allocated and strictly greater than all previous IDs,
                // so a duplicate in `signals` can only appear as the last element.
                if state.dependents.last() != Some(&composite_id) {
                    state.dependents.push(composite_id);
                }
            }
        }
        composite_id
    }

    /// `AbortSignal.any(signals)`: creates a composite signal that aborts as soon
    /// as any input signal aborts. If an input signal is already aborted, the returned
    /// signal is immediately aborted with the first already-aborted input's reason.
    pub fn abort_signal_any(&mut self, signals: &[AbortSignalId]) -> AbortSignalId {
        for &sid in signals {
            if let Some(state) = Self::signal_index(sid).and_then(|i| self.signals.get(i)) {
                if state.aborted {
                    let reason = state
                        .reason
                        .clone()
                        .unwrap_or_else(AbortReason::default_abort);
                    return self.alloc_signal(AbortSignalState::new_aborted(reason));
                }
            }
        }

        let composite_id = self.alloc_signal(AbortSignalState::new());
        for &sid in signals {
            if let Some(state) = Self::signal_index(sid).and_then(|i| self.signals.get_mut(i)) {
                if state.dependents.last() != Some(&composite_id) {
                    state.dependents.push(composite_id);
                }
            }
        }
        composite_id
    }

    /// Returns `true` if `signal_id` is aborted.
    #[inline]
    pub fn signal_aborted(&self, signal_id: AbortSignalId) -> bool {
        Self::signal_index(signal_id)
            .and_then(|i| self.signals.get(i))
            .is_some_and(|s| s.aborted)
    }

    /// Returns the abort reason for `signal_id`, if aborted.
    #[inline]
    pub fn signal_reason(&self, signal_id: AbortSignalId) -> Option<&AbortReason> {
        Self::signal_index(signal_id)
            .and_then(|i| self.signals.get(i))
            .and_then(|s| s.reason.as_ref())
    }

    /// Returns `Err(reason)` if `signal_id` is aborted, or `Ok(())` otherwise.
    #[inline]
    pub fn signal_throw_if_aborted(&self, signal_id: AbortSignalId) -> Result<(), AbortReason> {
        if let Some(state) = Self::signal_index(signal_id).and_then(|i| self.signals.get(i)) {
            if state.aborted {
                return Err(state
                    .reason
                    .clone()
                    .unwrap_or_else(AbortReason::default_abort));
            }
        }
        Ok(())
    }

    /// Registers a listener invoked synchronously if/when `signal_id` transitions to aborted.
    pub fn on_abort<F>(&mut self, signal_id: AbortSignalId, listener: F)
    where
        F: FnOnce(&AbortReason) + 'static,
    {
        if let Some(state) = Self::signal_index(signal_id).and_then(|i| self.signals.get_mut(i)) {
            if !state.aborted {
                state.listeners.push(Box::new(listener));
            }
        }
    }

    /// Synchronously transitions `signal_id` to aborted, fires its listeners in
    /// registration order, and propagates iteratively (preorder DFS, O(1) Rust stack)
    /// to all dependent composite signals.
    fn abort_signal_internal(&mut self, signal_id: AbortSignalId, reason: AbortReason) -> bool {
        let (listeners, dependents, timeout_timer) = {
            let Some(state) =
                Self::signal_index(signal_id).and_then(|i| self.signals.get_mut(i))
            else {
                return false;
            };
            if state.aborted {
                return false;
            }
            state.aborted = true;
            state.reason = Some(reason.clone());
            let listeners = core::mem::take(&mut state.listeners);
            let dependents = core::mem::take(&mut state.dependents);
            let timeout_timer = state.timeout_timer.take();
            (listeners, dependents, timeout_timer)
        };

        if let Some(tid) = timeout_timer {
            let _ = self.clear_timeout(tid);
        }

        for listener in listeners {
            listener(&reason);
        }

        if dependents.is_empty() {
            return true;
        }

        // Iterative preorder DFS avoids Rust stack overflow on deep AbortSignal::any chains
        // while preserving exact listener invocation order.
        let mut stack = dependents;
        stack.reverse();
        while let Some(dep_id) = stack.pop() {
            let (dep_listeners, dep_dependents, dep_timer) = {
                let Some(state) =
                    Self::signal_index(dep_id).and_then(|i| self.signals.get_mut(i))
                else {
                    continue;
                };
                if state.aborted {
                    continue;
                }
                state.aborted = true;
                state.reason = Some(reason.clone());
                let listeners = core::mem::take(&mut state.listeners);
                let dependents = core::mem::take(&mut state.dependents);
                let timeout_timer = state.timeout_timer.take();
                (listeners, dependents, timeout_timer)
            };

            if let Some(tid) = dep_timer {
                let _ = self.clear_timeout(tid);
            }

            for listener in dep_listeners {
                listener(&reason);
            }

            if !dep_dependents.is_empty() {
                stack.extend(dep_dependents.into_iter().rev());
            }
        }

        true
    }

    // -----------------------------------------------------------------------
    // Unhandled Promise Rejection Convenience Methods
    // -----------------------------------------------------------------------

    /// Records a rejected promise with no current handler.
    #[inline]
    pub fn track_promise_rejection(&mut self, promise_id: PromiseId, reason: impl Into<String>) {
        self.rejection_tracker.on_reject(promise_id, reason);
    }

    /// Records that a rejection handler was attached to `promise_id`.
    #[inline]
    pub fn mark_promise_rejection_handled(&mut self, promise_id: PromiseId) {
        self.rejection_tracker.on_handle(promise_id);
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn push_u64_decimal(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    while value > 0 {
        pos -= 1;
        buf[pos] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::rc::Rc;
    use alloc::vec;
    use core::cell::RefCell;

    #[test]
    fn test_macrotask_to_microtask_checkpoint_ordering() {
        let mut el = EventLoop::new();
        let log: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));

        let l1 = Rc::clone(&log);
        el.queue_task(TaskSource::DomManipulation, move |el| {
            l1.borrow_mut().push("macro1");
            let l1a = Rc::clone(&l1);
            el.queue_microtask(move |_| l1a.borrow_mut().push("micro1a"));
            let l1b = Rc::clone(&l1);
            el.queue_microtask(move |_| l1b.borrow_mut().push("micro1b"));
        });

        let l2 = Rc::clone(&log);
        el.queue_task(TaskSource::DomManipulation, move |el| {
            l2.borrow_mut().push("macro2");
            let l2a = Rc::clone(&l2);
            el.queue_microtask(move |_| l2a.borrow_mut().push("micro2a"));
        });

        let executed = el.run_until_idle(10);
        assert_eq!(executed, 2);
        assert_eq!(
            *log.borrow(),
            vec!["macro1", "micro1a", "micro1b", "macro2", "micro2a"]
        );
        assert_eq!(el.stats().macrotasks_executed, 2);
        assert_eq!(el.stats().microtasks_executed, 3);
    }

    #[test]
    fn test_reentrant_microtasks_drained_in_same_checkpoint() {
        let mut el = EventLoop::new();
        let log: Rc<RefCell<Vec<u32>>> = Rc::new(RefCell::new(Vec::new()));

        let l1 = Rc::clone(&log);
        el.queue_task(TaskSource::Networking, move |el| {
            l1.borrow_mut().push(1);
            let l2 = Rc::clone(&l1);
            el.queue_microtask(move |el| {
                l2.borrow_mut().push(2);
                let l3 = Rc::clone(&l2);
                el.queue_microtask(move |el| {
                    l3.borrow_mut().push(3);
                    let l4 = Rc::clone(&l3);
                    el.queue_microtask(move |_| {
                        l4.borrow_mut().push(4);
                    });
                });
            });
        });

        let l_next = Rc::clone(&log);
        el.queue_task(TaskSource::Networking, move |_| {
            l_next.borrow_mut().push(99);
        });

        let turn1 = el.run_next_task().expect("first turn");
        assert_eq!(turn1.microtasks.drained, 3);
        assert!(!turn1.microtasks.hit_limit);
        assert_eq!(*log.borrow(), vec![1, 2, 3, 4]);

        let turn2 = el.run_next_task().expect("second turn");
        assert_eq!(turn2.microtasks.drained, 0);
        assert_eq!(*log.borrow(), vec![1, 2, 3, 4, 99]);
    }

    #[test]
    fn test_runaway_microtask_cap_prevents_lockup() {
        fn enqueue_forever(el: &mut EventLoop, counter: Rc<RefCell<usize>>) {
            el.queue_microtask(move |el| {
                *counter.borrow_mut() += 1;
                enqueue_forever(el, counter);
            });
        }

        let mut el = EventLoop::new().with_max_microtasks_per_checkpoint(64);
        let counter = Rc::new(RefCell::new(0usize));
        enqueue_forever(&mut el, Rc::clone(&counter));

        let report = el.perform_microtask_checkpoint();
        assert_eq!(report.drained, 64);
        assert!(report.hit_limit);
        assert_eq!(report.remaining, 1);
        assert_eq!(*counter.borrow(), 64);
        assert_eq!(el.stats().microtask_limit_hits, 1);

        // Default constant is also verified to be > 0 and enforced.
        assert_eq!(MAX_MICROTASKS_PER_CHECKPOINT, 10_000);
    }

    #[test]
    fn test_priority_task_queues_and_starvation_prevention() {
        let mut el = EventLoop::new().with_starvation_limit(4);
        let order: Rc<RefCell<Vec<TaskSource>>> = Rc::new(RefCell::new(Vec::new()));

        // Flood UserInteraction with 10 tasks while Networking, Timer, and Idle wait.
        for _ in 0..10 {
            let o = Rc::clone(&order);
            el.queue_task(TaskSource::UserInteraction, move |_| {
                o.borrow_mut().push(TaskSource::UserInteraction);
            });
        }
        for src in [
            TaskSource::Idle,
            TaskSource::Timer,
            TaskSource::Networking,
            TaskSource::DomManipulation,
        ] {
            let o = Rc::clone(&order);
            el.queue_task(src, move |_| {
                o.borrow_mut().push(src);
            });
        }

        let ran = el.run_until_idle(32);
        assert_eq!(ran, 14);

        let seq = order.borrow();
        // UserInteraction runs first (highest base priority)
        assert_eq!(seq[0], TaskSource::UserInteraction);
        // None of DomManipulation, Networking, Timer, or Idle are starved until the end
        let dom_pos = seq.iter().position(|&s| s == TaskSource::DomManipulation).unwrap();
        let net_pos = seq.iter().position(|&s| s == TaskSource::Networking).unwrap();
        let timer_pos = seq.iter().position(|&s| s == TaskSource::Timer).unwrap();
        let idle_pos = seq.iter().position(|&s| s == TaskSource::Idle).unwrap();

        assert!(dom_pos < 10, "DomManipulation was starved: pos={}", dom_pos);
        assert!(net_pos < 10, "Networking was starved: pos={}", net_pos);
        assert!(timer_pos < 10, "Timer was starved: pos={}", timer_pos);
        assert!(idle_pos < 12, "Idle was starved: pos={}", idle_pos);
        assert!(el.stats().starvation_promotions > 0);
    }

    #[test]
    fn test_html_nested_timer_clamping_at_depth_gt_5() {
        fn schedule_chain(
            el: &mut EventLoop,
            remaining: u32,
            records: Rc<RefCell<Vec<(u32, u64)>>>,
        ) {
            if remaining == 0 {
                return;
            }
            el.set_timeout(0, move |el| {
                records.borrow_mut().push((el.timer_nesting_level(), el.now_ms()));
                schedule_chain(el, remaining - 1, records);
            });
        }

        let mut el = EventLoop::new();
        let records: Rc<RefCell<Vec<(u32, u64)>>> = Rc::new(RefCell::new(Vec::new()));
        schedule_chain(&mut el, 8, Rc::clone(&records));

        // Advance 20ms: depths 1..=5 fire at t=0ms; depth 6 clamps to +4ms (t=4),
        // depth 7 to +4ms (t=8), depth 8 to +4ms (t=12).
        let report = el.advance_time_ms(20);
        assert_eq!(report.timers_fired, 8);
        assert_eq!(
            *records.borrow(),
            vec![
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (6, 4),
                (7, 8),
                (8, 12),
            ]
        );
        assert_eq!(el.timer_nesting_level(), 0);
    }

    #[test]
    fn test_timer_deterministic_fire_order_and_clear_timeout() {
        let mut el = EventLoop::new();
        let log: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));

        let l1 = Rc::clone(&log);
        el.set_timeout(10, move |_| l1.borrow_mut().push("t10_first"));
        let l2 = Rc::clone(&log);
        let cancelled = el.set_timeout(10, move |_| l2.borrow_mut().push("t10_cancelled"));
        let l3 = Rc::clone(&log);
        el.set_timeout(10, move |_| l3.borrow_mut().push("t10_third"));
        let l4 = Rc::clone(&log);
        el.set_timeout(5, move |_| l4.borrow_mut().push("t5_earliest"));

        assert!(el.clear_timeout(cancelled));
        assert!(!el.clear_timeout(cancelled)); // idempotent

        let report = el.advance_time_ms(10);
        assert_eq!(report.timers_fired, 3);
        assert_eq!(*log.borrow(), vec!["t5_earliest", "t10_first", "t10_third"]);
    }

    #[test]
    fn test_set_interval_repeat_no_drift_and_clear_interval() {
        let mut el = EventLoop::new();
        let timestamps: Rc<RefCell<Vec<u64>>> = Rc::new(RefCell::new(Vec::new()));
        let interval_id_slot: Rc<RefCell<Option<TimerId>>> = Rc::new(RefCell::new(None));

        let ts = Rc::clone(&timestamps);
        let id_slot = Rc::clone(&interval_id_slot);
        let id = el.set_interval(10, move |el| {
            let mut list = ts.borrow_mut();
            list.push(el.now_ms());
            if list.len() == 3 {
                if let Some(tid) = *id_slot.borrow() {
                    assert!(el.clear_interval(tid));
                }
            }
        });
        *interval_id_slot.borrow_mut() = Some(id);

        // Advance in uneven chunks to verify zero drift: 12 + 13 + 25 = 50ms.
        let r1 = el.advance_time_ms(12);
        assert_eq!(r1.timers_fired, 1);
        let r2 = el.advance_time_ms(13);
        assert_eq!(r2.timers_fired, 1);
        let r3 = el.advance_time_ms(25);
        assert_eq!(r3.timers_fired, 1); // fires at 30ms and self-clears

        assert_eq!(*timestamps.borrow(), vec![10, 20, 30]);
        assert_eq!(el.active_timer_count(), 0);

        // Further time advance fires nothing.
        let r4 = el.advance_time_ms(100);
        assert_eq!(r4.timers_fired, 0);
    }

    #[test]
    fn test_zero_ms_set_interval_clamps_after_nesting_5() {
        let mut el = EventLoop::new();
        let times: Rc<RefCell<Vec<u64>>> = Rc::new(RefCell::new(Vec::new()));

        let t = Rc::clone(&times);
        let id = el.set_interval(0, move |el| {
            t.borrow_mut().push(el.now_ms());
        });

        let report = el.advance_time_ms(10);
        assert!(!report.hit_timer_firing_limit);
        // Nesting 1..=5 fire at 0ms; nesting 6 clamps to 4ms, nesting 7 clamps to 8ms.
        assert_eq!(*times.borrow(), vec![0, 0, 0, 0, 0, 4, 8]);
        assert!(el.clear_interval(id));
    }

    #[test]
    fn test_abort_controller_signal_propagation_and_idempotence() {
        let mut el = EventLoop::new();
        let controller = AbortController::new(&mut el);
        let signal = controller.signal();

        assert!(!signal.aborted(&el));
        assert!(signal.throw_if_aborted(&el).is_ok());

        let observed: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let o1 = Rc::clone(&observed);
        signal.on_abort(&mut el, move |reason| {
            o1.borrow_mut().push(alloc::format!("L1:{}", reason.message()));
        });
        let o2 = Rc::clone(&observed);
        signal.on_abort(&mut el, move |reason| {
            o2.borrow_mut().push(alloc::format!("L2:{}", reason.message()));
        });

        assert!(controller.abort(&mut el, Some(AbortReason::custom("user cancelled"))));
        // Second abort is a no-op and preserves the original reason.
        assert!(!controller.abort(&mut el, Some(AbortReason::custom("ignored"))));

        assert!(signal.aborted(&el));
        assert_eq!(
            signal.reason(&el),
            Some(&AbortReason::Custom("user cancelled".to_string()))
        );
        assert_eq!(
            signal.throw_if_aborted(&el),
            Err(AbortReason::Custom("user cancelled".to_string()))
        );
        assert_eq!(
            *observed.borrow(),
            vec!["L1:user cancelled", "L2:user cancelled"]
        );
    }

    #[test]
    fn test_abort_signal_timeout_fires_on_clock_advance() {
        let mut el = EventLoop::new();
        let timeout_sig = AbortSignal::timeout(&mut el, 50);

        let fired: Rc<RefCell<Option<AbortReason>>> = Rc::new(RefCell::new(None));
        let f = Rc::clone(&fired);
        timeout_sig.on_abort(&mut el, move |reason| {
            *f.borrow_mut() = Some(reason.clone());
        });

        el.advance_time_ms(49);
        assert!(!timeout_sig.aborted(&el));
        assert!(fired.borrow().is_none());

        el.advance_time_ms(1);
        assert!(timeout_sig.aborted(&el));
        assert_eq!(
            timeout_sig.reason(&el),
            Some(&AbortReason::TimeoutError(
                "signal timed out after 50 ms".to_string()
            ))
        );
        assert_eq!(
            *fired.borrow(),
            Some(AbortReason::TimeoutError(
                "signal timed out after 50 ms".to_string()
            ))
        );
    }

    #[test]
    fn test_abort_signal_any_composes_live_and_preaborted_signals() {
        let mut el = EventLoop::new();
        let c1 = AbortController::new(&mut el);
        let c2 = AbortController::new(&mut el);
        let timeout_sig = AbortSignal::timeout(&mut el, 100);

        let combined = AbortSignal::any(&mut el, &[c1.signal(), c2.signal(), timeout_sig]);
        assert!(!combined.aborted(&el));

        let listener_hits = Rc::new(RefCell::new(0u32));
        let hits = Rc::clone(&listener_hits);
        combined.on_abort(&mut el, move |_| {
            *hits.borrow_mut() += 1;
        });

        // Aborting c2 immediately propagates to combined.
        assert!(c2.abort(&mut el, Some(AbortReason::custom("c2 failed"))));
        assert!(combined.aborted(&el));
        assert_eq!(
            combined.reason(&el),
            Some(&AbortReason::Custom("c2 failed".to_string()))
        );
        assert_eq!(*listener_hits.borrow(), 1);

        // Subsequent abort of c1 or timeout does NOT re-fire or overwrite reason.
        assert!(c1.abort(&mut el, Some(AbortReason::custom("c1 later"))));
        el.advance_time_ms(200);
        assert_eq!(
            combined.reason(&el),
            Some(&AbortReason::Custom("c2 failed".to_string()))
        );
        assert_eq!(*listener_hits.borrow(), 1);

        // Pre-aborted input signal: AbortSignal::any returns immediately aborted
        // with the first already-aborted signal's reason.
        let pre1 = AbortSignal::abort(&mut el, Some(AbortReason::custom("first pre")));
        let pre2 = AbortSignal::abort(&mut el, Some(AbortReason::custom("second pre")));
        let immediate = AbortSignal::any(&mut el, &[pre1, pre2]);
        assert!(immediate.aborted(&el));
        assert_eq!(
            immediate.reason(&el),
            Some(&AbortReason::Custom("first pre".to_string()))
        );
    }

    #[test]
    fn test_rejection_tracker_unhandled_then_late_handled_lifecycle() {
        let mut el = EventLoop::new();
        let p_unhandled = PromiseId(1);
        let p_caught_early = PromiseId(2);

        el.queue_task(TaskSource::Networking, move |el| {
            // p_unhandled is rejected and NOT caught before the checkpoint.
            el.track_promise_rejection(p_unhandled, "NetworkError: 503");

            // p_caught_early is rejected, then caught in a microtask before checkpoint ends.
            el.track_promise_rejection(p_caught_early, "TransientError");
            el.queue_microtask(move |el| {
                el.mark_promise_rejection_handled(p_caught_early);
            });
        });

        let turn = el.run_next_task().expect("task ran");
        assert_eq!(turn.microtasks.unhandled_rejections_reported, 1);
        assert!(el.rejection_tracker().is_reported_unhandled(p_unhandled));
        assert!(!el.rejection_tracker().is_reported_unhandled(p_caught_early));
        assert_eq!(
            el.rejection_tracker().events(),
            &[RejectionEvent::UnhandledRejection {
                promise_id: p_unhandled,
                reason: "NetworkError: 503".to_string(),
            }]
        );

        // Later turn attaches a .catch() handler -> emits RejectionHandled.
        el.mark_promise_rejection_handled(p_unhandled);
        assert!(!el.rejection_tracker().is_reported_unhandled(p_unhandled));
        assert_eq!(el.rejection_tracker().reported_unhandled_count(), 0);
        assert_eq!(
            el.rejection_tracker_mut().drain_events(),
            vec![
                RejectionEvent::UnhandledRejection {
                    promise_id: p_unhandled,
                    reason: "NetworkError: 503".to_string(),
                },
                RejectionEvent::RejectionHandled {
                    promise_id: p_unhandled,
                },
            ]
        );
    }

    #[test]
    fn test_rejection_tracker_multiple_promises_fifo_order() {
        let mut el = EventLoop::new();
        el.track_promise_rejection(PromiseId(10), "err-10");
        el.track_promise_rejection(PromiseId(20), "err-20");
        el.track_promise_rejection(PromiseId(30), "err-30");

        let report = el.perform_microtask_checkpoint();
        assert_eq!(report.unhandled_rejections_reported, 3);
        assert_eq!(
            el.rejection_tracker_mut().drain_events(),
            vec![
                RejectionEvent::UnhandledRejection {
                    promise_id: PromiseId(10),
                    reason: "err-10".to_string(),
                },
                RejectionEvent::UnhandledRejection {
                    promise_id: PromiseId(20),
                    reason: "err-20".to_string(),
                },
                RejectionEvent::UnhandledRejection {
                    promise_id: PromiseId(30),
                    reason: "err-30".to_string(),
                },
            ]
        );
        assert!(el.rejection_tracker().events().is_empty());
    }
}
