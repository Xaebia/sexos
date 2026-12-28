// SPDX-License-Identifier: Apache-2.0 OR MIT
//! 100% `#![forbid(unsafe_code)]` lock-free wait-free SPSC rings & seqlock atomic slot.
//!
//! By storing `TelepathyPacket` (2 x `AtomicU64`) and `SurpriseEvent` / `AdvisoryPolicySlot`
//! (8 x `AtomicU64`) directly in atomic word slots with cache-line-aligned head/tail counters,
//! these rings compile cleanly under `#![no_std]` and `#![forbid(unsafe_code)]` with zero UB.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::{AdvisoryPolicySlot, SurpriseEvent, TelepathyPacket};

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
