// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `#![no_std]` SeqCst Dekker ring doorbell for NVK v3 request rings.
//!
//! Matches the `Ring.tail` (`put`), `Status.head` (`seen`), and `Status.awake`
//! contract in `crates/sex-pdx/src/nvk_ring.rs` and
//! `ports/mesa/winsys/sexos_nvk_ring.h`:
//! - `awake == 0` ([`AWAKE_SLEEPING`]): the consumer is asleep (or arming
//!   sleep) and the producer must deliver a kick.
//! - `awake != 0` ([`AWAKE_ACTIVE`]): the consumer is awake and promises to
//!   execute the Dekker sleep check (`awake = 0; fence(SeqCst); load(put)`)
//!   before going to sleep.
//!
//! Replaces the unsafe one-line `Status.awake = 1` flip recorded in
//! `docs/moonshots/instant-sexos/GRAVEYARD.md` with the full two-sided
//! `SeqCst` Dekker handshake:
//! - Producer (`submit`): `put.store(seq, Release)` -> `fence(SeqCst)` ->
//!   `awake.load(SeqCst)` (+ `kick_requested.load(SeqCst)`). Returns
//!   [`NeedKick::Yes`] iff `awake == 0` or the consumer requested a kick.
//! - Consumer (`sleep_if_idle`): `awake.store(0, SeqCst)` -> `fence(SeqCst)` ->
//!   `put.load(SeqCst)`. If `put != seen`, restores `awake = 1` (`SeqCst`),
//!   increments `spurious_rechecks`, and returns [`SleepState::StayAwake`].
//!
//! Soundness (single-producer, single-consumer):
//! Because both sides execute a `SeqCst` fence between writing their own
//! variable and reading the peer's variable, total ordering of the two
//! `SeqCst` fences guarantees at least one side observes the other's write:
//! - If Producer's fence precedes Consumer's fence, Consumer observes the new
//!   `put != seen` and stays awake.
//! - If Consumer's fence precedes Producer's fence, Producer observes
//!   `awake == 0` and returns [`NeedKick::Yes`].
//!
//! Sequence numbers are monotonic `u32` counters wrapping modulo `2^32`
//! (matching `Ring.tail` and `Status.head`). Pending items are non-empty iff
//! `put != seen`, assuming fewer than `2^31` unconsumed items in flight.
//!
//! Cache-line layout separates producer writes, consumer wake-state writes,
//! and consumer progress writes onto distinct 64-byte lines so hot-path
//! draining and submitting never bounce `awake` via false sharing.

use core::mem::{align_of, offset_of};
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

/// `Status.awake` value indicating the consumer is asleep (or arming sleep).
pub const AWAKE_SLEEPING: u32 = 0;
/// `Status.awake` value indicating the consumer is awake and will poll again.
pub const AWAKE_ACTIVE: u32 = 1;

/// Whether the producer must send a wake/kick after publishing `put`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedKick {
    /// Consumer is awake and guaranteed to observe `put` before sleeping.
    No,
    /// Consumer is asleep (`awake == 0`) or explicitly requested a kick.
    Yes,
}

impl NeedKick {
    #[inline]
    pub const fn is_yes(self) -> bool {
        matches!(self, Self::Yes)
    }
}

/// Consumer decision returned by [`Doorbell::sleep_if_idle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepState {
    /// Consumer has published `awake = 0`, re-checked `put`, and may sleep.
    Sleep,
    /// New work (`put != seen`) arrived during the Dekker window; `awake` was
    /// restored to `1` and the consumer must stay awake to drain up to `put`.
    StayAwake { put: u32 },
}

/// Snapshot of doorbell telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoorbellStats {
    /// Number of `submit` calls that returned [`NeedKick::Yes`].
    pub kicks_sent: u64,
    /// Number of `submit` calls that skipped a kick ([`NeedKick::No`]).
    pub kicks_skipped: u64,
    /// Number of `sleep_if_idle` calls aborted because `put != seen` after
    /// the `SeqCst` fence.
    pub spurious_rechecks: u64,
}

/// Cache line written exclusively by the single producer.
#[repr(C, align(64))]
struct ProducerLine {
    /// Monotonic records-written index modulo `2^32` (mirrors `Ring.tail`).
    put: AtomicU32,
    _pad0: u32,
    /// Producer-only counter (single writer, relaxed telemetry readers).
    kicks_sent: AtomicU64,
    /// Producer-only counter (single writer, relaxed telemetry readers).
    kicks_skipped: AtomicU64,
}

/// Cache line holding consumer wake-handshake flags.
/// Changes only on sleep/wake transitions so it stays shared-read in the
/// producer's cache during bursts while the consumer advances `seen`.
#[repr(C, align(64))]
struct ConsumerWakeLine {
    /// `0` = asleep / arming sleep; `1` = awake (mirrors `Status.awake`).
    awake: AtomicU32,
    /// Nonzero if the consumer explicitly asked the next `submit` to kick
    /// even while `awake == 1` (cleared on [`Doorbell::wake_ack`]).
    kick_requested: AtomicU32,
}

/// Cache line written by the consumer while draining work.
#[repr(C, align(64))]
struct ConsumerProgressLine {
    /// Monotonic records-consumed index modulo `2^32` (mirrors `Status.head`).
    seen: AtomicU32,
    _pad0: u32,
    /// Consumer-only counter (single writer, relaxed telemetry readers).
    spurious_rechecks: AtomicU64,
}

/// Cache-line-isolated SPSC SeqCst Dekker doorbell.
#[repr(C, align(64))]
pub struct Doorbell {
    producer: ProducerLine,
    wake: ConsumerWakeLine,
    progress: ConsumerProgressLine,
}

const _: () = {
    assert!(align_of::<ProducerLine>() == 64);
    assert!(align_of::<ConsumerWakeLine>() == 64);
    assert!(align_of::<ConsumerProgressLine>() == 64);
    assert!(align_of::<Doorbell>() == 64);
    assert!(offset_of!(Doorbell, producer) == 0);
    assert!(offset_of!(Doorbell, wake) == 64);
    assert!(offset_of!(Doorbell, progress) == 128);
};

impl Doorbell {
    /// Create a doorbell with the consumer initially asleep (`awake = 0`),
    /// matching the NVK v3 context creation state before the first poll.
    #[inline]
    pub const fn new(initial_seq: u32) -> Self {
        Self::with_state(initial_seq, AWAKE_SLEEPING)
    }

    /// Create a doorbell with the consumer initially awake (`awake = 1`).
    /// Only use when the consumer is guaranteed to poll or call
    /// [`Self::sleep_if_idle`] without waiting for a kick first.
    #[inline]
    pub const fn new_awake(initial_seq: u32) -> Self {
        Self::with_state(initial_seq, AWAKE_ACTIVE)
    }

    const fn with_state(initial_seq: u32, awake: u32) -> Self {
        Self {
            producer: ProducerLine {
                put: AtomicU32::new(initial_seq),
                _pad0: 0,
                kicks_sent: AtomicU64::new(0),
                kicks_skipped: AtomicU64::new(0),
            },
            wake: ConsumerWakeLine {
                awake: AtomicU32::new(awake),
                kick_requested: AtomicU32::new(0),
            },
            progress: ConsumerProgressLine {
                seen: AtomicU32::new(initial_seq),
                _pad0: 0,
                spurious_rechecks: AtomicU64::new(0),
            },
        }
    }

    /// Producer full Dekker handshake: publish `seq` and return whether the
    /// consumer must be kicked.
    ///
    /// Prior ring-slot writes are ordered before `put` by the `Release` store
    /// and subsequent `SeqCst` fence. Single-producer only.
    #[inline]
    pub fn submit(&self, seq: u32) -> NeedKick {
        self.producer_publish(seq);
        self.producer_check_awake()
    }

    /// First half of the producer Dekker handshake: publish `put = seq` with
    /// `Release` ordering followed by `fence(SeqCst)`.
    ///
    /// Low-level split primitive exposed for deterministic interleaving tests
    /// and custom ring drivers; must always be followed by
    /// [`Self::producer_check_awake`].
    #[inline]
    pub fn producer_publish(&self, seq: u32) {
        self.producer.put.store(seq, Ordering::Release);
        fence(Ordering::SeqCst);
    }

    /// Second half of the producer Dekker handshake: read `awake` (and
    /// `kick_requested`) with `SeqCst` ordering and update kick telemetry.
    ///
    /// Must only be called after [`Self::producer_publish`]. Single-producer
    /// only (counters use non-RMW load+store to avoid `lock xadd` overhead).
    #[inline]
    pub fn producer_check_awake(&self) -> NeedKick {
        let awake = self.wake.awake.load(Ordering::SeqCst);
        let kick_req = if awake == AWAKE_SLEEPING {
            1
        } else {
            self.wake.kick_requested.load(Ordering::SeqCst)
        };
        if kick_req != 0 {
            let n = self.producer.kicks_sent.load(Ordering::Relaxed);
            self.producer.kicks_sent.store(n.wrapping_add(1), Ordering::Relaxed);
            NeedKick::Yes
        } else {
            let n = self.producer.kicks_skipped.load(Ordering::Relaxed);
            self.producer.kicks_skipped.store(n.wrapping_add(1), Ordering::Relaxed);
            NeedKick::No
        }
    }

    /// Consumer non-mutating poll. Returns `Some(put)` (with `Acquire`
    /// ordering matching the producer's `Release` store) when `put != seen`.
    #[inline]
    pub fn poll(&self) -> Option<u32> {
        let put = self.producer.put.load(Ordering::Acquire);
        let seen = self.progress.seen.load(Ordering::Relaxed);
        if put != seen {
            Some(put)
        } else {
            None
        }
    }

    /// Advance the consumer's `seen` index (mirrors `Status.head`).
    /// Uses `Release` so a producer polling [`Self::head`] for ring room
    /// observes consumed slots in order. Single-consumer only.
    #[inline]
    pub fn mark_seen(&self, seq: u32) {
        self.progress.seen.store(seq, Ordering::Release);
    }

    /// Consumer full Dekker sleep transition.
    ///
    /// Stores `awake = 0` (`SeqCst`), issues `fence(SeqCst)`, and re-reads
    /// `put` (`SeqCst`). If `put != seen`, restores `awake = 1` (`SeqCst`),
    /// increments `spurious_rechecks`, and returns [`SleepState::StayAwake`].
    /// Single-consumer only.
    #[inline]
    pub fn sleep_if_idle(&self) -> SleepState {
        self.consumer_arm_sleep();
        self.consumer_finish_sleep_check()
    }

    /// First half of the consumer Dekker handshake: store `awake = 0` with
    /// `SeqCst` ordering and issue `fence(SeqCst)`.
    ///
    /// Low-level split primitive for deterministic interleaving tests; must
    /// always be followed by [`Self::consumer_finish_sleep_check`].
    #[inline]
    pub fn consumer_arm_sleep(&self) {
        self.wake.awake.store(AWAKE_SLEEPING, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    /// Second half of the consumer Dekker handshake: re-read `put` with
    /// `SeqCst` ordering; abort sleep and restore `awake = 1` if `put != seen`.
    ///
    /// Must only be called after [`Self::consumer_arm_sleep`]. Single-consumer
    /// only.
    #[inline]
    pub fn consumer_finish_sleep_check(&self) -> SleepState {
        let put = self.producer.put.load(Ordering::SeqCst);
        let seen = self.progress.seen.load(Ordering::Relaxed);
        if put != seen {
            self.wake.awake.store(AWAKE_ACTIVE, Ordering::SeqCst);
            let n = self.progress.spurious_rechecks.load(Ordering::Relaxed);
            self.progress
                .spurious_rechecks
                .store(n.wrapping_add(1), Ordering::Relaxed);
            SleepState::StayAwake { put }
        } else {
            SleepState::Sleep
        }
    }

    /// Consumer wake acknowledgment: clears any explicit kick request, sets
    /// `awake = 1` (`SeqCst`), fences, and returns the current `put` (`SeqCst`).
    ///
    /// Call after waking from sleep (real or spurious) and before re-entering
    /// the poll loop.
    #[inline]
    pub fn wake_ack(&self) -> u32 {
        self.wake.kick_requested.store(0, Ordering::SeqCst);
        self.wake.awake.store(AWAKE_ACTIVE, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.producer.put.load(Ordering::SeqCst)
    }

    /// Explicitly request that the next producer `submit` return
    /// [`NeedKick::Yes`] even while `awake == 1` (cleared by [`Self::wake_ack`]).
    ///
    /// Returns `Some(put)` if work is already pending after the `SeqCst` fence.
    #[inline]
    pub fn request_kick(&self) -> Option<u32> {
        self.wake.kick_requested.store(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let put = self.producer.put.load(Ordering::SeqCst);
        let seen = self.progress.seen.load(Ordering::Relaxed);
        if put != seen {
            Some(put)
        } else {
            None
        }
    }

    /// Latest observed `put` (`Acquire`), mirroring `Ring.tail`.
    #[inline]
    pub fn put(&self) -> u32 {
        self.producer.put.load(Ordering::Acquire)
    }

    /// Latest observed `seen` (`Acquire`), mirroring `Status.head`.
    #[inline]
    pub fn head(&self) -> u32 {
        self.progress.seen.load(Ordering::Acquire)
    }

    /// Alias for [`Self::head`].
    #[inline]
    pub fn seen(&self) -> u32 {
        self.head()
    }

    /// Wrapping number of pending items (`put - seen` modulo `2^32`).
    #[inline]
    pub fn pending(&self) -> u32 {
        self.put().wrapping_sub(self.head())
    }

    /// Current `awake` flag (`0` = asleep, `1` = awake).
    #[inline]
    pub fn awake(&self) -> u32 {
        self.wake.awake.load(Ordering::Acquire)
    }

    /// Returns `true` when `awake != 0`.
    #[inline]
    pub fn is_awake(&self) -> bool {
        self.awake() != AWAKE_SLEEPING
    }

    /// Returns `true` when an explicit kick request is pending.
    #[inline]
    pub fn kick_requested(&self) -> bool {
        self.wake.kick_requested.load(Ordering::Acquire) != 0
    }

    /// Read a relaxed snapshot of telemetry counters.
    #[inline]
    pub fn stats(&self) -> DoorbellStats {
        DoorbellStats {
            kicks_sent: self.producer.kicks_sent.load(Ordering::Relaxed),
            kicks_skipped: self.producer.kicks_skipped.load(Ordering::Relaxed),
            spurious_rechecks: self.progress.spurious_rechecks.load(Ordering::Relaxed),
        }
    }
}
