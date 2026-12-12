use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU64, Ordering};

/// Fixed-capacity, lock-free MPMC ring buffer using per-slot sequence numbers
/// (Vyukov bounded queue).
pub struct AtomicRing<T, const N: usize = 1024> {
    buffer: [Slot<T>; N],
    head: AtomicU64,
    tail: AtomicU64,
}

struct Slot<T> {
    item: UnsafeCell<MaybeUninit<T>>,
    sequence: AtomicU64,
}

// SAFETY: `AtomicRing` moves `T` values between threads. Per-slot `sequence`
// Acquire/Release synchronization guarantees at most one producer writes a slot
// and at most one consumer reads it, with no overlapping access.
unsafe impl<T: Send, const N: usize> Send for AtomicRing<T, N> {}
unsafe impl<T: Send, const N: usize> Sync for AtomicRing<T, N> {}

fn cas_step(counter: &AtomicU64, expected: u64) -> bool {
    counter
        .compare_exchange_weak(
            expected,
            expected.wrapping_add(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        )
        .is_ok()
}

impl<T, const N: usize> AtomicRing<T, N> {
    pub const fn new() -> Self {
        assert!(N > 0, "AtomicRing capacity must be non-zero");
        let mut buffer = [const {
            Slot {
                item: UnsafeCell::new(MaybeUninit::uninit()),
                sequence: AtomicU64::new(0),
            }
        }; N];
        let mut i = 0;
        while i < N {
            buffer[i].sequence = AtomicU64::new(i as u64);
            i += 1;
        }
        Self {
            buffer,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
        }
    }

    pub fn pop_front(&self) -> Option<T> {
        if N == 0 {
            return None;
        }
        loop {
            let h = self.head.load(Ordering::Relaxed);
            let slot = &self.buffer[(h as usize) % N];
            let diff = slot
                .sequence
                .load(Ordering::Acquire)
                .wrapping_sub(h.wrapping_add(1)) as i64;
            if diff == 0 && cas_step(&self.head, h) {
                // SAFETY: `diff == 0` with Acquire guarantees the producer's
                // write is visible and no other thread owns this slot until
                // we release `sequence`.
                let item = unsafe { (*slot.item.get()).assume_init_read() };
                slot.sequence
                    .store(h.wrapping_add(N as u64), Ordering::Release);
                return Some(item);
            }
            if diff < 0 {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    /// Non-blocking enqueue. Returns `Err(item)` immediately when the ring is full.
    pub fn try_push_back(&self, item: T) -> Result<(), T> {
        if N == 0 {
            return Err(item);
        }
        loop {
            let t = self.tail.load(Ordering::Relaxed);
            let slot = &self.buffer[(t as usize) % N];
            let diff = slot.sequence.load(Ordering::Acquire).wrapping_sub(t) as i64;
            if diff == 0 && cas_step(&self.tail, t) {
                // SAFETY: `diff == 0` with Acquire guarantees any previous
                // consumer finished reading and we exclusively own this slot
                // until we release `sequence`.
                unsafe {
                    (*slot.item.get()).write(item);
                }
                slot.sequence.store(t.wrapping_add(1), Ordering::Release);
                return Ok(());
            }
            if diff < 0 {
                return Err(item);
            }
            core::hint::spin_loop();
        }
    }

    /// Blocking spin-enqueue wrapper around [`Self::try_push_back`].
    pub fn push_back(&self, mut item: T) {
        while let Err(returned) = self.try_push_back(item) {
            item = returned;
            core::hint::spin_loop();
        }
    }
}

impl<T, const N: usize> Drop for AtomicRing<T, N> {
    fn drop(&mut self) {
        while self.pop_front().is_some() {}
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct PdxReply {
    pub status: i64,
    pub size: u64,
}

#[cfg(test)]
mod tests {
    use super::AtomicRing;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn fifo_order_full_and_wraparound() {
        let ring: AtomicRing<u32, 4> = AtomicRing::new();
        assert_eq!(ring.pop_front(), None);
        for i in 0..4 {
            assert_eq!(ring.try_push_back(i), Ok(()));
        }
        assert_eq!(ring.try_push_back(99), Err(99));
        assert_eq!(ring.pop_front(), Some(0));
        assert_eq!(ring.pop_front(), Some(1));
        assert_eq!(ring.try_push_back(4), Ok(()));
        assert_eq!(ring.try_push_back(5), Ok(()));
        assert_eq!(ring.try_push_back(6), Err(6));
        assert_eq!(ring.pop_front(), Some(2));
        assert_eq!(ring.pop_front(), Some(3));
        assert_eq!(ring.pop_front(), Some(4));
        assert_eq!(ring.pop_front(), Some(5));
        assert_eq!(ring.pop_front(), None);
    }

    #[test]
    fn drop_drains_remaining_elements() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        struct Counted;
        impl Drop for Counted {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        DROPS.store(0, Ordering::Relaxed);
        {
            let ring: AtomicRing<Counted, 4> = AtomicRing::new();
            assert!(ring.try_push_back(Counted).is_ok());
            assert!(ring.try_push_back(Counted).is_ok());
            assert!(ring.try_push_back(Counted).is_ok());
            assert!(ring.pop_front().is_some());
            assert_eq!(DROPS.load(Ordering::Relaxed), 1);
        }
        assert_eq!(DROPS.load(Ordering::Relaxed), 3);
    }
}
