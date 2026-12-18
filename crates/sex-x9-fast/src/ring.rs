// SPDX-License-Identifier: GPL-3.0-only
//! Lock-free, cache-line-isolated SPSC shared-memory ring (`Sxp9Ring`) for
//! batched zero-copy `SXP9` descriptor transport.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Fixed slot count of an [`Sxp9Ring`] (power of two).
pub const RING_SLOTS: usize = 256;

/// Maximum number of descriptors accepted in a single batched push.
pub const MAX_BATCH: usize = 32;

const RING_MASK: usize = RING_SLOTS - 1;

const _: () = assert!(RING_SLOTS.is_power_of_two());

/// 32-byte shared-memory slot descriptor describing an `SXP9` frame in an arena.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmSlotDesc {
    pub seq: u64,
    pub epoch: u64,
    pub offset: u32,
    pub len: u32,
    pub pku_domain: u32,
    pub flags: u32,
}

const _: () = assert!(core::mem::size_of::<ShmSlotDesc>() == 32);

/// Errors returned by [`Sxp9Ring`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingErr {
    Full,
    Empty,
    InvalidSlice,
    EpochRegressed,
    BatchTooLarge,
}

#[repr(align(64))]
struct ProducerState {
    tail: AtomicUsize,
    epoch: AtomicU64,
    last_seq: AtomicU64,
    has_pushed: AtomicBool,
}

#[repr(align(64))]
struct ConsumerState {
    head: AtomicUsize,
}

struct AtomicSlot {
    seq: AtomicU64,
    epoch: AtomicU64,
    offset: AtomicU32,
    len: AtomicU32,
    pku_domain: AtomicU32,
    flags: AtomicU32,
}

impl AtomicSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            offset: AtomicU32::new(0),
            len: AtomicU32::new(0),
            pku_domain: AtomicU32::new(0),
            flags: AtomicU32::new(0),
        }
    }

    #[inline]
    fn write(&self, desc: ShmSlotDesc) {
        self.seq.store(desc.seq, Ordering::Relaxed);
        self.epoch.store(desc.epoch, Ordering::Relaxed);
        self.offset.store(desc.offset, Ordering::Relaxed);
        self.len.store(desc.len, Ordering::Relaxed);
        self.pku_domain.store(desc.pku_domain, Ordering::Relaxed);
        self.flags.store(desc.flags, Ordering::Relaxed);
    }

    #[inline]
    fn read(&self) -> ShmSlotDesc {
        ShmSlotDesc {
            seq: self.seq.load(Ordering::Relaxed),
            epoch: self.epoch.load(Ordering::Relaxed),
            offset: self.offset.load(Ordering::Relaxed),
            len: self.len.load(Ordering::Relaxed),
            pku_domain: self.pku_domain.load(Ordering::Relaxed),
            flags: self.flags.load(Ordering::Relaxed),
        }
    }
}

/// Lock-free single-producer/single-consumer (SPSC) shared-memory ring over an arena slice.
///
/// Strict single-producer-thread, single-consumer-thread affinity is assumed;
/// concurrent multi-worker scaling uses one `Sxp9Ring` pair per worker core/thread.
pub struct Sxp9Ring {
    producer: ProducerState,
    consumer: ConsumerState,
    arena_capacity: usize,
    slots: [AtomicSlot; RING_SLOTS],
}

impl Sxp9Ring {
    /// Create an empty [`Sxp9Ring`] bound to an arena of `arena_capacity` bytes.
    pub fn new(arena_capacity: usize) -> Self {
        Self {
            producer: ProducerState {
                tail: AtomicUsize::new(0),
                epoch: AtomicU64::new(0),
                last_seq: AtomicU64::new(0),
                has_pushed: AtomicBool::new(false),
            },
            consumer: ConsumerState {
                head: AtomicUsize::new(0),
            },
            arena_capacity,
            slots: [const { AtomicSlot::new() }; RING_SLOTS],
        }
    }

    /// Return the byte capacity of the backing arena.
    #[inline]
    pub fn arena_capacity(&self) -> usize {
        self.arena_capacity
    }

    #[inline]
    fn validate_slice(&self, desc: &ShmSlotDesc) -> Result<(), RingErr> {
        let end = desc
            .offset
            .checked_add(desc.len)
            .ok_or(RingErr::InvalidSlice)?;
        if (end as usize) > self.arena_capacity {
            return Err(RingErr::InvalidSlice);
        }
        Ok(())
    }

    #[inline]
    fn check_monotonic(
        has_pushed: bool,
        prev_epoch: u64,
        prev_seq: u64,
        desc: &ShmSlotDesc,
    ) -> Result<(), RingErr> {
        if has_pushed {
            if desc.epoch < prev_epoch || (desc.epoch == prev_epoch && desc.seq <= prev_seq) {
                return Err(RingErr::EpochRegressed);
            }
        }
        Ok(())
    }

    /// Push one [`ShmSlotDesc`] onto the ring after validating slice bounds and monotonic `(epoch, seq)`.
    pub fn push(&self, desc: ShmSlotDesc) -> Result<(), RingErr> {
        self.validate_slice(&desc)?;

        let has_pushed = self.producer.has_pushed.load(Ordering::Relaxed);
        let prev_epoch = self.producer.epoch.load(Ordering::Relaxed);
        let prev_seq = self.producer.last_seq.load(Ordering::Relaxed);
        Self::check_monotonic(has_pushed, prev_epoch, prev_seq, &desc)?;

        let tail = self.producer.tail.load(Ordering::Relaxed);
        let head = self.consumer.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= RING_SLOTS {
            return Err(RingErr::Full);
        }

        self.slots[tail & RING_MASK].write(desc);
        self.producer.epoch.store(desc.epoch, Ordering::Relaxed);
        self.producer.last_seq.store(desc.seq, Ordering::Relaxed);
        self.producer.has_pushed.store(true, Ordering::Relaxed);
        self.producer
            .tail
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop the next [`ShmSlotDesc`] from the ring, or return [`RingErr::Empty`].
    pub fn pop(&self) -> Result<ShmSlotDesc, RingErr> {
        let head = self.consumer.head.load(Ordering::Relaxed);
        let tail = self.producer.tail.load(Ordering::Acquire);
        if head == tail {
            return Err(RingErr::Empty);
        }

        let desc = self.slots[head & RING_MASK].read();
        self.consumer
            .head
            .store(head.wrapping_add(1), Ordering::Release);
        Ok(desc)
    }

    /// Push up to `MAX_BATCH` validated descriptors with a single release barrier.
    pub fn push_batch(&self, descs: &[ShmSlotDesc]) -> Result<usize, RingErr> {
        if descs.len() > MAX_BATCH {
            return Err(RingErr::BatchTooLarge);
        }
        if descs.is_empty() {
            return Ok(0);
        }

        let mut sim_has_pushed = self.producer.has_pushed.load(Ordering::Relaxed);
        let mut sim_epoch = self.producer.epoch.load(Ordering::Relaxed);
        let mut sim_seq = self.producer.last_seq.load(Ordering::Relaxed);
        for desc in descs {
            self.validate_slice(desc)?;
            Self::check_monotonic(sim_has_pushed, sim_epoch, sim_seq, desc)?;
            sim_has_pushed = true;
            sim_epoch = desc.epoch;
            sim_seq = desc.seq;
        }

        let tail = self.producer.tail.load(Ordering::Relaxed);
        let head = self.consumer.head.load(Ordering::Acquire);
        let free = RING_SLOTS.saturating_sub(tail.wrapping_sub(head));
        if free == 0 {
            return Err(RingErr::Full);
        }

        let count = descs.len().min(free);
        for (i, desc) in descs[..count].iter().enumerate() {
            self.slots[tail.wrapping_add(i) & RING_MASK].write(*desc);
        }

        let last = descs[count - 1];
        self.producer.epoch.store(last.epoch, Ordering::Relaxed);
        self.producer.last_seq.store(last.seq, Ordering::Relaxed);
        self.producer.has_pushed.store(true, Ordering::Relaxed);
        self.producer
            .tail
            .store(tail.wrapping_add(count), Ordering::Release);
        Ok(count)
    }

    /// Pop up to `out.len()` descriptors with a single acquire/release pair.
    pub fn pop_batch(&self, out: &mut [ShmSlotDesc]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let head = self.consumer.head.load(Ordering::Relaxed);
        let tail = self.producer.tail.load(Ordering::Acquire);
        let avail = tail.wrapping_sub(head).min(RING_SLOTS);
        let count = avail.min(out.len());
        if count == 0 {
            return 0;
        }

        for (i, slot) in out[..count].iter_mut().enumerate() {
            *slot = self.slots[head.wrapping_add(i) & RING_MASK].read();
        }
        self.consumer
            .head
            .store(head.wrapping_add(count), Ordering::Release);
        count
    }

    /// Number of queued descriptors currently in the ring.
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.producer.tail.load(Ordering::Acquire);
        let head = self.consumer.head.load(Ordering::Acquire);
        tail.wrapping_sub(head).min(RING_SLOTS)
    }

    /// Total slot capacity of the ring (`RING_SLOTS`).
    #[inline]
    pub fn capacity(&self) -> usize {
        RING_SLOTS
    }

    /// Remaining free slots available before [`RingErr::Full`].
    #[inline]
    pub fn free_slots(&self) -> usize {
        RING_SLOTS.saturating_sub(self.len())
    }

    /// Returns `true` if the ring contains no descriptors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(seq: u64, epoch: u64, offset: u32, len: u32) -> ShmSlotDesc {
        ShmSlotDesc {
            seq,
            epoch,
            offset,
            len,
            pku_domain: 3,
            flags: 0,
        }
    }

    #[test]
    fn ring_push_pop_wraparound_and_capacity_invariants() {
        let ring = Sxp9Ring::new(4096);
        assert_eq!(ring.capacity(), RING_SLOTS);
        assert_eq!(ring.free_slots(), RING_SLOTS);
        assert_eq!(ring.len(), 0);
        assert!(ring.is_empty());
        assert_eq!(ring.pop(), Err(RingErr::Empty));

        // Fill completely across multiple wraparound cycles.
        let mut seq = 0u64;
        for cycle in 0..3 {
            for i in 0..RING_SLOTS {
                let d = desc(seq, 1, ((i * 16) % 4000) as u32, 32);
                ring.push(d).unwrap();
                seq += 1;
            }
            assert_eq!(ring.len(), RING_SLOTS);
            assert_eq!(ring.free_slots(), 0);
            assert!(!ring.is_empty());
            assert_eq!(ring.push(desc(seq, 1, 0, 32)), Err(RingErr::Full));

            for i in 0..RING_SLOTS {
                let expected_seq = (cycle * RING_SLOTS + i) as u64;
                let popped = ring.pop().unwrap();
                assert_eq!(popped.seq, expected_seq);
                assert_eq!(popped.epoch, 1);
            }
            assert!(ring.is_empty());
            assert_eq!(ring.free_slots(), RING_SLOTS);
            assert_eq!(ring.pop(), Err(RingErr::Empty));
        }
    }

    #[test]
    fn ring_rejects_invalid_slices_and_epoch_or_seq_regression() {
        let ring = Sxp9Ring::new(1024);

        // Slice exceeding arena capacity.
        assert_eq!(ring.push(desc(0, 1, 1000, 25)), Err(RingErr::InvalidSlice));
        // u32 overflow on offset + len.
        assert_eq!(
            ring.push(desc(0, 1, u32::MAX - 8, 16)),
            Err(RingErr::InvalidSlice)
        );
        assert!(ring.is_empty());

        // Push initial valid descriptor at epoch 2, seq 10.
        ring.push(desc(10, 2, 0, 64)).unwrap();

        // Duplicate seq in same epoch -> EpochRegressed.
        assert_eq!(ring.push(desc(10, 2, 0, 64)), Err(RingErr::EpochRegressed));
        // Regressed seq in same epoch -> EpochRegressed.
        assert_eq!(ring.push(desc(9, 2, 0, 64)), Err(RingErr::EpochRegressed));
        // Regressed epoch -> EpochRegressed.
        assert_eq!(ring.push(desc(99, 1, 0, 64)), Err(RingErr::EpochRegressed));

        // Bumping epoch allows seq to reset (e.g. 0).
        ring.push(desc(0, 3, 64, 64)).unwrap();
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.pop().unwrap().seq, 10);
        assert_eq!(ring.pop().unwrap().epoch, 3);
    }

    #[test]
    fn ring_batch_push_pop_and_partial_fill() {
        let ring = Sxp9Ring::new(4096);

        // Batch exceeding MAX_BATCH is rejected.
        let too_many = [desc(0, 0, 0, 8); MAX_BATCH + 1];
        assert_eq!(ring.push_batch(&too_many), Err(RingErr::BatchTooLarge));

        // Batch containing an EpochRegressed entry is rejected atomically.
        let bad_batch = [desc(1, 1, 0, 32), desc(1, 1, 32, 32)];
        assert_eq!(ring.push_batch(&bad_batch), Err(RingErr::EpochRegressed));
        assert!(ring.is_empty());

        // Fill 250 slots, leaving 6 free slots.
        let mut seq = 1u64;
        for _ in 0..250 {
            ring.push(desc(seq, 1, 0, 32)).unwrap();
            seq += 1;
        }
        assert_eq!(ring.free_slots(), 6);

        // Pushing a batch of 10 only pushes 6 and returns Ok(6).
        let mut batch = [desc(0, 1, 0, 32); 10];
        for (i, slot) in batch.iter_mut().enumerate() {
            slot.seq = seq + i as u64;
        }
        assert_eq!(ring.push_batch(&batch), Ok(6));
        assert_eq!(ring.free_slots(), 0);
        assert_eq!(ring.push_batch(&batch[6..]), Err(RingErr::Full));

        // Pop in batches and verify exact ordering.
        let mut out = [desc(0, 0, 0, 0); MAX_BATCH];
        let mut total_popped = 0usize;
        let mut expected_seq = 1u64;
        loop {
            let n = ring.pop_batch(&mut out);
            if n == 0 {
                break;
            }
            for item in &out[..n] {
                assert_eq!(item.seq, expected_seq);
                expected_seq += 1;
            }
            total_popped += n;
        }
        assert_eq!(total_popped, RING_SLOTS);
        assert!(ring.is_empty());
    }

    #[cfg(feature = "std")]
    #[test]
    fn ring_spsc_concurrent_threads_preserve_order_without_loss() {
        extern crate std;
        let ring = Sxp9Ring::new(8192);
        const TOTAL: u64 = 10_000;

        std::thread::scope(|s| {
            let producer = s.spawn(|| {
                let mut sent = 0u64;
                while sent < TOTAL {
                    let d = desc(sent, 1, ((sent * 64) % 4096) as u32, 64);
                    match ring.push(d) {
                        Ok(()) => sent += 1,
                        Err(RingErr::Full) => core::hint::spin_loop(),
                        Err(e) => panic!("unexpected push error: {:?}", e),
                    }
                }
            });

            let consumer = s.spawn(|| {
                let mut expected = 0u64;
                while expected < TOTAL {
                    match ring.pop() {
                        Ok(d) => {
                            assert_eq!(d.seq, expected);
                            assert_eq!(d.epoch, 1);
                            expected += 1;
                        }
                        Err(RingErr::Empty) => core::hint::spin_loop(),
                        Err(e) => panic!("unexpected pop error: {:?}", e),
                    }
                }
            });

            producer.join().unwrap();
            consumer.join().unwrap();
        });

        assert!(ring.is_empty());
    }
}
