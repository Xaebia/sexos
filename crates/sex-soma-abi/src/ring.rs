// SPDX-License-Identifier: Apache-2.0 OR MIT
//! 100% `#![forbid(unsafe_code)]` lock-free wait-free SPSC rings & seqlock atomic slot.
//!
//! By storing `TelepathyPacket` (2 x `AtomicU64`) and `SurpriseEvent` / `AdvisoryPolicySlot`
//! (8 x `AtomicU64`) directly in atomic word slots with cache-line-aligned head/tail counters,
//! these rings compile cleanly under `#![no_std]` and `#![forbid(unsafe_code)]` with zero UB.

use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::{AdvisoryPolicySlot, SurpriseEvent, TelepathyPacket};

/// `DekkerDoorbell` awake state indicating the consumer is asleep (or arming sleep) and no wake
/// notification has been claimed yet.
pub const AWAKE_SLEEPING: u32 = 0;
/// `DekkerDoorbell` awake state indicating the consumer is actively draining and will execute
/// the two-sided `SeqCst` Dekker sleep handshake before parking.
pub const AWAKE_ACTIVE: u32 = 1;
/// `DekkerDoorbell` state indicating the consumer was sleeping and a producer has already
/// claimed the single wake notification (`0 -> 2`) for the current sleep cycle. Subsequent pushes
/// skip duplicate wakes until the consumer wakes and calls [`DekkerDoorbell::mark_awake`].
pub const AWAKE_NOTIFIED: u32 = 2;

/// Outcome of a producer's [`TelepathyRing::try_push_notify`] / [`SurpriseRing::try_push_notify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushNotify {
    /// Ring was full; nothing was enqueued and no wake is needed.
    Full,
    /// Item was enqueued while `awake != 0` (`AWAKE_ACTIVE` or `AWAKE_NOTIFIED`); producer MUST
    /// skip wake notification (0-Kick path).
    PushedNoWake,
    /// Item was enqueued and this producer transitioned `awake` from `AWAKE_SLEEPING (0)` to
    /// `AWAKE_NOTIFIED (2)`; producer MUST deliver one wake notification.
    PushedWake,
}

impl PushNotify {
    #[inline]
    pub const fn is_pushed(self) -> bool {
        !matches!(self, Self::Full)
    }

    #[inline]
    pub const fn needs_wake(self) -> bool {
        matches!(self, Self::PushedWake)
    }
}

/// Outcome of the consumer's two-sided `SeqCst` Dekker sleep handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepDecision {
    /// `awake == 0` is published and the ring was observed empty after `fence(Ordering::SeqCst)`.
    /// Safe to park.
    MaySleep,
    /// Pending work was observed after `fence(Ordering::SeqCst)`. `awake` has been restored to
    /// `1` (`SeqCst`); drain immediately without parking.
    HasWork,
}

/// Snapshot of [`DekkerDoorbell`] telemetry counters (relaxed, best-effort).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DekkerStats {
    /// Number of pushes that transitioned `0 -> 2` and had to deliver a wake notification.
    pub wakes_needed: u64,
    /// Number of pushes that observed `AWAKE_ACTIVE (1)` and suppressed a wake (0-Kick).
    pub wakes_suppressed: u64,
    /// Number of pushes that observed `AWAKE_NOTIFIED (2)` and coalesced into an in-flight wake.
    pub wakes_coalesced: u64,
    /// Number of `prepare_sleep` calls aborted because pending work arrived in the window.
    pub sleep_aborts: u64,
}

impl DekkerStats {
    /// Total pushes that skipped sending a wake notification (active 0-Kick + wake coalescing).
    #[inline]
    pub const fn total_skipped(&self) -> u64 {
        self.wakes_suppressed + self.wakes_coalesced
    }
}

#[repr(C, align(64))]
struct AwakeLine {
    /// `0` = sleeping (unnotified), `1` = actively draining, `2` = sleeping (wake in flight).
    /// Read on every push (`SeqCst`); written only on sleep/wake transitions so it stays in
    /// Shared L1 cache during bursts with zero false sharing.
    awake: AtomicU32,
}

#[repr(C, align(64))]
struct ProducerStatsLine {
    wakes_needed: AtomicU64,
    wakes_suppressed: AtomicU64,
    wakes_coalesced: AtomicU64,
}

#[repr(C, align(64))]
struct ConsumerStatsLine {
    sleep_aborts: AtomicU64,
}

/// Cache-line-isolated SPSC two-sided `SeqCst` Dekker awake-handshake doorbell with
/// 3-state (`SLEEPING / ACTIVE / NOTIFIED`) wake coalescing.
///
/// Paired alongside [`TelepathyRing`] or [`SurpriseRing`] so existing ring struct layouts stay
/// untouched while enabling 0-Kick wakeup suppression:
/// - **Producer:** publish entry (`SeqCst` or `Release` + `fence(SeqCst)`) -> load `awake
///   (SeqCst)` -> if `0`, CAS `0 -> 2 (SeqCst)` and wake iff it succeeds; if `1` (active) or `2`
///   (wake already in flight), skip waking.
/// - **Consumer:** store `awake = 0 (SeqCst)` -> `fence(SeqCst)` -> re-check `!is_empty()`
///   (`SeqCst` load of ring head) -> if non-empty, restore `awake = 1 (SeqCst)` and keep draining;
///   else park on a persistent latch/token (e.g., `Mutex<bool>`+`Condvar`, `thread::park`, or
///   futex) set by the producer's wake callback.
///
/// Because both sides execute a `SeqCst` barrier between publishing their own write and observing
/// the peer's state, total ordering of `SeqCst` operations guarantees either the producer wins
/// `0 -> 2` (or observes a prior wake already in flight) or the consumer observes the newly
/// published entry. Wakeups cannot be lost.
#[repr(C, align(64))]
pub struct DekkerDoorbell {
    awake: AwakeLine,
    producer: ProducerStatsLine,
    consumer: ConsumerStatsLine,
}

const _: () = {
    assert!(size_of::<AwakeLine>() == 64);
    assert!(align_of::<AwakeLine>() == 64);
    assert!(size_of::<ProducerStatsLine>() == 64);
    assert!(align_of::<ProducerStatsLine>() == 64);
    assert!(size_of::<ConsumerStatsLine>() == 64);
    assert!(align_of::<ConsumerStatsLine>() == 64);
    assert!(size_of::<DekkerDoorbell>() == 192);
    assert!(align_of::<DekkerDoorbell>() == 64);
    assert!(offset_of!(DekkerDoorbell, awake) == 0);
    assert!(offset_of!(DekkerDoorbell, producer) == 64);
    assert!(offset_of!(DekkerDoorbell, consumer) == 128);
};

impl DekkerDoorbell {
    /// Create a doorbell with the consumer initially asleep (`awake = 0`), safe before the
    /// consumer enters its serve loop.
    #[inline]
    pub const fn new() -> Self {
        Self::with_awake(AWAKE_SLEEPING)
    }

    /// Create a doorbell with the consumer initially awake (`awake = 1`).
    /// Only use when the consumer is guaranteed to drain or call [`Self::prepare_sleep`] before
    /// blocking.
    #[inline]
    pub const fn new_awake() -> Self {
        Self::with_awake(AWAKE_ACTIVE)
    }

    const fn with_awake(initial_awake: u32) -> Self {
        Self {
            awake: AwakeLine {
                awake: AtomicU32::new(initial_awake),
            },
            producer: ProducerStatsLine {
                wakes_needed: AtomicU64::new(0),
                wakes_suppressed: AtomicU64::new(0),
                wakes_coalesced: AtomicU64::new(0),
            },
            consumer: ConsumerStatsLine {
                sleep_aborts: AtomicU64::new(0),
            },
        }
    }

    /// Returns `true` iff the consumer is actively draining (`AWAKE_ACTIVE`).
    #[inline]
    pub fn is_awake(&self) -> bool {
        self.awake.awake.load(Ordering::SeqCst) == AWAKE_ACTIVE
    }

    /// Raw doorbell state (`AWAKE_SLEEPING`, `AWAKE_ACTIVE`, or `AWAKE_NOTIFIED`).
    #[inline]
    pub fn state(&self) -> u32 {
        self.awake.awake.load(Ordering::SeqCst)
    }

    /// Publish `awake = 1` (`SeqCst`) followed by `fence(Ordering::SeqCst)`.
    #[inline]
    pub fn mark_awake(&self) {
        self.awake.awake.store(AWAKE_ACTIVE, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    /// Disarm the doorbell (`awake = 0`, `SeqCst`) before blocking control paths or teardown so
    /// producers always fall back to delivering a wake notification.
    #[inline]
    pub fn disarm(&self) {
        self.awake.awake.store(AWAKE_SLEEPING, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    /// Producer half after publishing an entry with `Ordering::Release`:
    /// issues `fence(Ordering::SeqCst)` and loads `awake (SeqCst)`. Returns `true` iff this
    /// caller won the `AWAKE_SLEEPING -> AWAKE_NOTIFIED` transition and must deliver a wake.
    ///
    /// Strictly single-producer for telemetry counter updates.
    #[inline]
    pub fn needs_wake_after_release(&self) -> bool {
        fence(Ordering::SeqCst);
        self.record_awake_check()
    }

    /// Producer half after publishing an entry directly with `Ordering::SeqCst` (avoids an
    /// extra `dmb ish` on ARMv8 RCsc while preserving total `SeqCst` Dekker ordering).
    ///
    /// Strictly single-producer for telemetry counter updates.
    #[inline]
    pub(crate) fn needs_wake_after_seqcst(&self) -> bool {
        self.record_awake_check()
    }

    #[inline]
    fn record_awake_check(&self) -> bool {
        match self.awake.awake.load(Ordering::SeqCst) {
            AWAKE_ACTIVE => {
                let n = self.producer.wakes_suppressed.load(Ordering::Relaxed);
                self.producer
                    .wakes_suppressed
                    .store(n.wrapping_add(1), Ordering::Relaxed);
                false
            }
            AWAKE_NOTIFIED => {
                let n = self.producer.wakes_coalesced.load(Ordering::Relaxed);
                self.producer
                    .wakes_coalesced
                    .store(n.wrapping_add(1), Ordering::Relaxed);
                false
            }
            AWAKE_SLEEPING => match self.awake.awake.compare_exchange(
                AWAKE_SLEEPING,
                AWAKE_NOTIFIED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    let n = self.producer.wakes_needed.load(Ordering::Relaxed);
                    self.producer
                        .wakes_needed
                        .store(n.wrapping_add(1), Ordering::Relaxed);
                    true
                }
                Err(AWAKE_ACTIVE) => {
                    let n = self.producer.wakes_suppressed.load(Ordering::Relaxed);
                    self.producer
                        .wakes_suppressed
                        .store(n.wrapping_add(1), Ordering::Relaxed);
                    false
                }
                Err(AWAKE_NOTIFIED) => {
                    let n = self.producer.wakes_coalesced.load(Ordering::Relaxed);
                    self.producer
                        .wakes_coalesced
                        .store(n.wrapping_add(1), Ordering::Relaxed);
                    false
                }
                Err(_) => {
                    let n = self.producer.wakes_needed.load(Ordering::Relaxed);
                    self.producer
                        .wakes_needed
                        .store(n.wrapping_add(1), Ordering::Relaxed);
                    true
                }
            },
            _ => {
                // Fail open on unexpected/corrupted shared-memory state values (>= 3):
                // never suppress a wake.
                let n = self.producer.wakes_needed.load(Ordering::Relaxed);
                self.producer
                    .wakes_needed
                    .store(n.wrapping_add(1), Ordering::Relaxed);
                true
            }
        }
    }

    /// First half of consumer sleep check: store `awake = 0 (SeqCst)` + `fence(Ordering::SeqCst)`.
    /// Exposed for deterministic interleaving tests.
    #[inline]
    pub fn arm_sleep(&self) {
        self.disarm();
    }

    /// Second half of consumer sleep check: invoke `has_work()`; if `true`, restore `awake = 1`
    /// (`SeqCst`) + `fence(Ordering::SeqCst)`, increment `sleep_aborts`, and return
    /// [`SleepDecision::HasWork`]. Must only be called after [`Self::arm_sleep`].
    ///
    /// Strictly single-consumer for telemetry counter updates.
    #[inline]
    pub fn finish_sleep_check<F: FnOnce() -> bool>(&self, has_work: F) -> SleepDecision {
        if has_work() {
            self.mark_awake();
            let n = self.consumer.sleep_aborts.load(Ordering::Relaxed);
            self.consumer
                .sleep_aborts
                .store(n.wrapping_add(1), Ordering::Relaxed);
            SleepDecision::HasWork
        } else {
            SleepDecision::MaySleep
        }
    }

    /// Full consumer two-sided `SeqCst` Dekker sleep handshake:
    /// 1. Store `awake = 0 (SeqCst)` + `fence(Ordering::SeqCst)`.
    /// 2. Re-check `has_work()` (caller should load the ring head with `SeqCst` or `Acquire`).
    /// 3. If non-empty, restore `awake = 1 (SeqCst)` + `fence(Ordering::SeqCst)` and return
    ///    [`SleepDecision::HasWork`]; otherwise return [`SleepDecision::MaySleep`].
    #[inline]
    pub fn prepare_sleep<F: FnOnce() -> bool>(&self, has_work: F) -> SleepDecision {
        self.arm_sleep();
        self.finish_sleep_check(has_work)
    }

    /// Read a relaxed best-effort snapshot of telemetry counters.
    #[inline]
    pub fn stats(&self) -> DekkerStats {
        DekkerStats {
            wakes_needed: self.producer.wakes_needed.load(Ordering::Relaxed),
            wakes_suppressed: self.producer.wakes_suppressed.load(Ordering::Relaxed),
            wakes_coalesced: self.producer.wakes_coalesced.load(Ordering::Relaxed),
            sleep_aborts: self.consumer.sleep_aborts.load(Ordering::Relaxed),
        }
    }
}

impl Default for DekkerDoorbell {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(align(64))]
struct CacheAlignedUsize(AtomicUsize);

impl CacheAlignedUsize {
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

/// Lock-free wait-free SPSC ring for 16-byte [`TelepathyPacket`]s (`N` must be a power of 2 >= 2).
pub struct TelepathyRing<const N: usize> {
    slots: [[AtomicU64; 2]; N],
    head: CacheAlignedUsize, // written by producer, read by consumer
    tail: CacheAlignedUsize, // written by consumer, read by producer
}

impl<const N: usize> TelepathyRing<N> {
    const _ASSERT_POW2: () = assert!(N >= 2 && N.is_power_of_two());

    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY_SLOT: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

    /// Construct an empty ring (`const`-initializable for static shared memory / `no_std`).
    pub const fn new() -> Self {
        let () = Self::_ASSERT_POW2;
        Self {
            slots: [Self::EMPTY_SLOT; N],
            head: CacheAlignedUsize::new(0),
            tail: CacheAlignedUsize::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        let h = self.head.0.load(Ordering::Acquire);
        let t = self.tail.0.load(Ordering::Acquire);
        h.wrapping_sub(t)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Enqueue one 16-byte packet. Returns `false` if the ring is full (never blocks).
    #[inline]
    pub fn try_push(&self, pkt: TelepathyPacket) -> bool {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return false;
        }
        let idx = h & (N - 1);
        let [w0, w1] = pkt.to_words();
        self.slots[idx][0].store(w0, Ordering::Relaxed);
        self.slots[idx][1].store(w1, Ordering::Relaxed);
        self.head.0.store(h.wrapping_add(1), Ordering::Release);
        true
    }

    /// Dequeue one 16-byte packet. Returns `None` if empty (never blocks).
    #[inline]
    pub fn try_pop(&self) -> Option<TelepathyPacket> {
        let t = self.tail.0.load(Ordering::Relaxed);
        let h = self.head.0.load(Ordering::Acquire);
        if t == h {
            return None;
        }
        let idx = t & (N - 1);
        let w0 = self.slots[idx][0].load(Ordering::Relaxed);
        let w1 = self.slots[idx][1].load(Ordering::Relaxed);
        self.tail.0.store(t.wrapping_add(1), Ordering::Release);
        Some(TelepathyPacket::from_words([w0, w1]))
    }

    /// Enqueue one 16-byte packet and run the producer half of the two-sided `SeqCst` Dekker
    /// handshake against `doorbell`.
    ///
    /// Publishes `head` with `Ordering::SeqCst` (which acts as both the `Release` publish for
    /// payload words and the `SeqCst` barrier before loading `awake`), then loads `awake` with
    /// `Ordering::SeqCst`. Returns [`PushNotify::PushedWake`] iff the consumer is asleep
    /// (`awake == 0`) and must be notified.
    #[inline]
    pub fn try_push_notify(
        &self,
        pkt: TelepathyPacket,
        doorbell: &DekkerDoorbell,
    ) -> PushNotify {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return PushNotify::Full;
        }
        let idx = h & (N - 1);
        let [w0, w1] = pkt.to_words();
        self.slots[idx][0].store(w0, Ordering::Relaxed);
        self.slots[idx][1].store(w1, Ordering::Relaxed);
        self.head.0.store(h.wrapping_add(1), Ordering::SeqCst);
        if doorbell.needs_wake_after_seqcst() {
            PushNotify::PushedWake
        } else {
            PushNotify::PushedNoWake
        }
    }

    /// Check for pending entries with `head.load(SeqCst)` against consumer-owned `tail`.
    #[inline]
    fn has_pending_seqcst(&self) -> bool {
        let h = self.head.0.load(Ordering::SeqCst);
        let t = self.tail.0.load(Ordering::Relaxed);
        h != t
    }

    /// Consumer half of the two-sided `SeqCst` Dekker sleep handshake for this ring.
    #[inline]
    pub fn prepare_sleep(&self, doorbell: &DekkerDoorbell) -> SleepDecision {
        doorbell.prepare_sleep(|| self.has_pending_seqcst())
    }

    /// Drain all queued packets while keeping `doorbell` awake (`awake == 1`). When empty,
    /// executes the two-sided `SeqCst` Dekker sleep check; if new work arrived in the window,
    /// restores `awake = 1` and continues draining, otherwise calls `park()` once with
    /// `awake == 0` and returns.
    #[inline]
    pub fn drain_or_park<F, P>(&self, doorbell: &DekkerDoorbell, mut on_item: F, mut park: P)
    where
        F: FnMut(TelepathyPacket),
        P: FnMut(),
    {
        doorbell.mark_awake();
        loop {
            while let Some(pkt) = self.try_pop() {
                on_item(pkt);
            }
            match self.prepare_sleep(doorbell) {
                SleepDecision::HasWork => continue,
                SleepDecision::MaySleep => {
                    park();
                    return;
                }
            }
        }
    }
}

impl<const N: usize> Default for TelepathyRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free wait-free SPSC ring for 64-byte [`SurpriseEvent`]s (`N` must be a power of 2 >= 2).
pub struct SurpriseRing<const N: usize> {
    slots: [[AtomicU64; 8]; N],
    head: CacheAlignedUsize,
    tail: CacheAlignedUsize,
}

impl<const N: usize> SurpriseRing<N> {
    const _ASSERT_POW2: () = assert!(N >= 2 && N.is_power_of_two());

    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY_SLOT: [AtomicU64; 8] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];

    pub const fn new() -> Self {
        let () = Self::_ASSERT_POW2;
        Self {
            slots: [Self::EMPTY_SLOT; N],
            head: CacheAlignedUsize::new(0),
            tail: CacheAlignedUsize::new(0),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        let h = self.head.0.load(Ordering::Acquire);
        let t = self.tail.0.load(Ordering::Acquire);
        h.wrapping_sub(t)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn try_push(&self, ev: &SurpriseEvent) -> bool {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return false;
        }
        let idx = h & (N - 1);
        let words = ev.to_words();
        let mut i = 0;
        while i < 8 {
            self.slots[idx][i].store(words[i], Ordering::Relaxed);
            i += 1;
        }
        self.head.0.store(h.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop(&self) -> Option<SurpriseEvent> {
        let t = self.tail.0.load(Ordering::Relaxed);
        let h = self.head.0.load(Ordering::Acquire);
        if t == h {
            return None;
        }
        let idx = t & (N - 1);
        let mut words = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            words[i] = self.slots[idx][i].load(Ordering::Relaxed);
            i += 1;
        }
        self.tail.0.store(t.wrapping_add(1), Ordering::Release);
        Some(SurpriseEvent::from_words(words))
    }

    /// Enqueue one 64-byte event and run the producer half of the two-sided `SeqCst` Dekker
    /// handshake against `doorbell`.
    #[inline]
    pub fn try_push_notify(
        &self,
        ev: &SurpriseEvent,
        doorbell: &DekkerDoorbell,
    ) -> PushNotify {
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Acquire);
        if h.wrapping_sub(t) >= N {
            return PushNotify::Full;
        }
        let idx = h & (N - 1);
        let words = ev.to_words();
        let mut i = 0;
        while i < 8 {
            self.slots[idx][i].store(words[i], Ordering::Relaxed);
            i += 1;
        }
        self.head.0.store(h.wrapping_add(1), Ordering::SeqCst);
        if doorbell.needs_wake_after_seqcst() {
            PushNotify::PushedWake
        } else {
            PushNotify::PushedNoWake
        }
    }

    #[inline]
    fn has_pending_seqcst(&self) -> bool {
        let h = self.head.0.load(Ordering::SeqCst);
        let t = self.tail.0.load(Ordering::Relaxed);
        h != t
    }

    /// Consumer half of the two-sided `SeqCst` Dekker sleep handshake for this ring.
    #[inline]
    pub fn prepare_sleep(&self, doorbell: &DekkerDoorbell) -> SleepDecision {
        doorbell.prepare_sleep(|| self.has_pending_seqcst())
    }

    /// Drain all queued events while keeping `doorbell` awake (`awake == 1`). When empty,
    /// executes the two-sided `SeqCst` Dekker sleep check; if new work arrived in the window,
    /// restores `awake = 1` and continues draining, otherwise calls `park()` once with
    /// `awake == 0` and returns.
    #[inline]
    pub fn drain_or_park<F, P>(&self, doorbell: &DekkerDoorbell, mut on_item: F, mut park: P)
    where
        F: FnMut(SurpriseEvent),
        P: FnMut(),
    {
        doorbell.mark_awake();
        loop {
            while let Some(ev) = self.try_pop() {
                on_item(ev);
            }
            match self.prepare_sleep(doorbell) {
                SleepDecision::HasWork => continue,
                SleepDecision::MaySleep => {
                    park();
                    return;
                }
            }
        }
    }
}

impl<const N: usize> Default for SurpriseRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Seqlock-protected lock-free [`AdvisoryPolicySlot`] shared between `servers/soma` (1 writer)
/// and Ring 0 / any service (N non-blocking readers). Readers never spin — torn reads return
/// `None` immediately for 0-cycle deterministic fallback.
pub struct AtomicPolicySlot {
    seq: AtomicU64, // even = stable, odd = write in progress
    words: [AtomicU64; 8],
}

impl AtomicPolicySlot {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Strictly single-producer publish (concurrent writers will race on `seq` and break the
    /// seqlock protocol). Never blocks readers longer than one cache-line write burst.
    ///
    /// Ordering: store odd `seq` (`Relaxed`) followed by `fence(Release)` so payload writes cannot
    /// hoist above the odd marker, write payload words (`Relaxed`), then store even `seq`
    /// (`Release`) to publish the completed snapshot.
    #[inline]
    pub fn publish(&self, slot: &AdvisoryPolicySlot) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Release);
        let w = slot.to_words();
        let mut i = 0;
        while i < 8 {
            self.words[i].store(w[i], Ordering::Relaxed);
            i += 1;
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Non-blocking single-shot reader. Returns `None` if a concurrent write is in flight.
    #[inline]
    pub fn try_load(&self) -> Option<AdvisoryPolicySlot> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 || s1 == 0 {
            return None;
        }
        let mut w = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            w[i] = self.words[i].load(Ordering::Relaxed);
            i += 1;
        }
        core::sync::atomic::fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Acquire);
        if s1 != s2 {
            return None;
        }
        Some(AdvisoryPolicySlot::from_words(w))
    }
}

impl Default for AtomicPolicySlot {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unexpected_awake_state_fails_open() {
        for bad_state in [3u32, 42, u32::MAX] {
            let db = DekkerDoorbell::new();
            db.awake.awake.store(bad_state, Ordering::SeqCst);
            assert!(!db.is_awake());
            assert_eq!(db.state(), bad_state);

            assert!(db.needs_wake_after_release());
            assert!(db.needs_wake_after_seqcst());

            let ring = TelepathyRing::<4>::new();
            assert_eq!(
                ring.try_push_notify(TelepathyPacket([0u8; 16]), &db),
                PushNotify::PushedWake
            );
            assert_eq!(db.state(), bad_state);

            let st = db.stats();
            assert_eq!(st.wakes_needed, 3);
            assert_eq!(st.wakes_suppressed, 0);
            assert_eq!(st.wakes_coalesced, 0);
        }
    }
}
