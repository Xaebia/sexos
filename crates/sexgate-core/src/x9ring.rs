// SPDX-License-Identifier: GPL-3.0-only
//! Reusable slab/arena buffers, lock-free [`Sxp9Ring`] descriptor ring,
//! and same-host [`PkuArena`] zero-copy PKU handoff for `sexgate-core`.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use sxp_wire::{FrameHeader, FrameView, WireError, FRAME_HEADER_LEN};

/// Fixed slot count of an [`Sxp9Ring`] (power of two).
pub const RING_SLOTS: usize = 256;

/// Maximum number of descriptors accepted in a single batched push.
pub const MAX_BATCH: usize = 32;

const RING_MASK: usize = RING_SLOTS - 1;

const _: () = assert!(RING_SLOTS.is_power_of_two());

/// PKRU Access-Disable bit (bit 0 of each 2-bit protection key field).
pub const PKU_AD_BIT: u32 = 0b01;

/// PKRU Write-Disable bit (bit 1 of each 2-bit protection key field).
pub const PKU_WD_BIT: u32 = 0b10;

/// Default slab byte capacity (1 MiB, matching `MAX_RESPONSE`).
pub const DEFAULT_SLAB_BYTES: usize = 1 << 20;

/// Default maximum pooled slabs retained per [`X9SlabPool`].
pub const DEFAULT_MAX_SLABS: usize = 8;

/// Heap-allocated, 64-byte cache-line-aligned buffer with zero stack usage
/// and zero `unsafe` code.
pub struct AlignedBuf {
    backing: Vec<u8>,
    pad: usize,
    len: usize,
}

impl AlignedBuf {
    /// Allocate a zeroed `len`-byte buffer aligned to at least 64 bytes.
    pub fn new(len: usize) -> Self {
        let mut backing = vec![0u8; len.saturating_add(63)];
        let addr = backing.as_ptr() as usize;
        let pad = (64 - (addr & 63)) & 63;
        if len > 0 {
            debug_assert_eq!((backing[pad..pad + len].as_ptr() as usize) & 63, 0);
        }
        // Keep backing exact if len == 0.
        if len == 0 {
            backing.clear();
            return Self {
                backing,
                pad: 0,
                len: 0,
            };
        }
        Self { backing, pad, len }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.backing[self.pad..self.pad + self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.backing[self.pad..self.pad + self.len]
    }
}

/// Reusable pool of 64-byte-aligned response slabs eliminating per-stream and
/// per-request `vec![0u8; MAX_RESPONSE]` heap allocations.
pub struct X9SlabPool {
    free: Vec<AlignedBuf>,
    slot_bytes: usize,
    max_slabs: usize,
    allocations: u64,
    reuses: u64,
    active: usize,
}

impl X9SlabPool {
    /// Create a new slab pool for buffers of `slot_bytes` capped at `max_slabs`
    /// retained idle buffers.
    pub fn new(slot_bytes: usize, max_slabs: usize) -> Self {
        Self {
            free: Vec::new(),
            slot_bytes,
            max_slabs,
            allocations: 0,
            reuses: 0,
            active: 0,
        }
    }

    /// Acquire a slab buffer from the pool, reusing an idle slab when available.
    pub fn acquire(&mut self) -> AlignedBuf {
        self.active = self.active.saturating_add(1);
        if let Some(buf) = self.free.pop() {
            self.reuses = self.reuses.saturating_add(1);
            buf
        } else {
            self.allocations = self.allocations.saturating_add(1);
            AlignedBuf::new(self.slot_bytes)
        }
    }

    /// Return a slab buffer to the pool for subsequent reuse.
    pub fn release(&mut self, buf: AlignedBuf) {
        self.active = self.active.saturating_sub(1);
        if buf.len() == self.slot_bytes && self.free.len() < self.max_slabs {
            self.free.push(buf);
        }
    }

    /// Borrow an RAII [`SlabLease`] that automatically returns the slab on drop.
    pub fn lease(pool: &Rc<RefCell<Self>>) -> SlabLease {
        let buf = pool.borrow_mut().acquire();
        SlabLease {
            pool: Rc::clone(pool),
            buf: Some(buf),
        }
    }

    #[inline]
    pub fn allocations(&self) -> u64 {
        self.allocations
    }

    #[inline]
    pub fn reuses(&self) -> u64 {
        self.reuses
    }

    #[inline]
    pub fn free_slabs(&self) -> usize {
        self.free.len()
    }

    #[inline]
    pub fn active_slabs(&self) -> usize {
        self.active
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
}

/// RAII lease of an [`AlignedBuf`] from an [`X9SlabPool`].
pub struct SlabLease {
    pool: Rc<RefCell<X9SlabPool>>,
    buf: Option<AlignedBuf>,
}

impl Deref for SlabLease {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("slab present until drop").as_slice()
    }
}

impl DerefMut for SlabLease {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("slab present until drop").as_mut_slice()
    }
}

impl Drop for SlabLease {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.borrow_mut().release(buf);
        }
    }
}

thread_local! {
    static THREAD_SLAB_POOL: Rc<RefCell<X9SlabPool>> =
        Rc::new(RefCell::new(X9SlabPool::new(DEFAULT_SLAB_BYTES, DEFAULT_MAX_SLABS)));
}

/// Return the current thread's shared reusable [`X9SlabPool`].
pub fn default_slab_pool() -> Rc<RefCell<X9SlabPool>> {
    THREAD_SLAB_POOL.with(Rc::clone)
}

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

/// Lock-free single-producer/single-consumer (SPSC) shared-memory ring over a [`PkuArena`].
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
        if has_pushed
            && (desc.epoch < prev_epoch || (desc.epoch == prev_epoch && desc.seq <= prev_seq))
        {
            return Err(RingErr::EpochRegressed);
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

    /// Push up to [`MAX_BATCH`] validated descriptors with a single release barrier.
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

    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.producer.tail.load(Ordering::Acquire);
        let head = self.consumer.head.load(Ordering::Acquire);
        tail.wrapping_sub(head).min(RING_SLOTS)
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        RING_SLOTS
    }

    #[inline]
    pub fn free_slots(&self) -> usize {
        RING_SLOTS.saturating_sub(self.len())
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Errors returned by [`PkuArena`] and in-place PKU frame handoff validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkuArenaErr {
    UnalignedFrame,
    Wire(WireError),
    PkuMismatch { expected: u32, got: u32 },
    ReservedKeyZero,
    KeyOutOfRange,
    GenerationRevoked,
    OutOfBounds,
    Ring(RingErr),
    InvalidStride,
    ReadOnlyArena,
    OversizedFrame { len: usize, max: usize },
    UnsupportedOpcode,
    DispatchFailed,
    FsPermissionDenied,
    FsNotFound,
    FsFailed,
}

impl From<WireError> for PkuArenaErr {
    #[inline]
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<RingErr> for PkuArenaErr {
    #[inline]
    fn from(err: RingErr) -> Self {
        Self::Ring(err)
    }
}

/// Compute the 32-bit x86_64 `PKRU` register value for `owned_key` (`1..=15`)
/// plus optional read-only shared keys given by `shared_ro_mask`, enforcing `WD0 == 1`.
#[inline]
pub fn compute_pkru_for_domain(owned_key: u8, shared_ro_mask: u16) -> Result<u32, PkuArenaErr> {
    if owned_key == 0 {
        return Err(PkuArenaErr::ReservedKeyZero);
    }
    if owned_key > 15 {
        return Err(PkuArenaErr::KeyOutOfRange);
    }

    // Branchless Morton-code scatter of `shared_ro_mask` into even (AD) bit positions:
    // default is 0b11 (AD|WD) per key; shared RO clears AD -> 0b10 (WD);
    // owned_key clears both AD and WD -> 0b00.
    let mut ro_ad_clear = u32::from(shared_ro_mask);
    ro_ad_clear = (ro_ad_clear | (ro_ad_clear << 8)) & 0x00FF_00FF;
    ro_ad_clear = (ro_ad_clear | (ro_ad_clear << 4)) & 0x0F0F_0F0F;
    ro_ad_clear = (ro_ad_clear | (ro_ad_clear << 2)) & 0x3333_3333;
    ro_ad_clear = (ro_ad_clear | (ro_ad_clear << 1)) & 0x5555_5555;
    let pkru = (0xFFFF_FFFFu32 & !ro_ad_clear) & !(0b11u32 << (u32::from(owned_key) * 2));

    debug_assert!((pkru & PKU_WD_BIT) != 0, "WD0 must always be 1");
    Ok(pkru)
}

/// Hardware PKU domain handoff grant produced by [`validate_frame_for_pku`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PkuArenaGrant {
    pub target_domain: u32,
    pub pkru_value: u32,
    pub session_id: u64,
    pub seq: u64,
    pub op_count: u16,
    pub frame_offset: usize,
    pub frame_len: usize,
    pub payload_ptr_addr: usize,
}

/// Zero-copy handle into a [`PkuArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyArenaHandle {
    pub offset: u32,
    pub len: u32,
    pub pku_domain: u32,
    pub generation: u64,
}

/// Validate an incoming `SXP9` frame at `buf[frame_offset..]` in-place with zero copies
/// and authorize a PKU domain handoff grant.
pub fn validate_frame_for_pku<'a>(
    buf: &'a [u8],
    frame_offset: usize,
    target_pku: u32,
) -> Result<(FrameView<'a>, PkuArenaGrant), PkuArenaErr> {
    if frame_offset > buf.len() {
        return Err(PkuArenaErr::OutOfBounds);
    }
    let align = core::mem::align_of::<FrameHeader>();
    if !frame_offset.is_multiple_of(align) {
        return Err(PkuArenaErr::UnalignedFrame);
    }

    let slice = &buf[frame_offset..];
    let slice_addr = slice.as_ptr() as usize;
    if !slice_addr.is_multiple_of(align) {
        return Err(PkuArenaErr::UnalignedFrame);
    }

    let view = FrameView::parse_and_validate(slice)?;
    if view.header.pku_domain != target_pku {
        return Err(PkuArenaErr::PkuMismatch {
            expected: target_pku,
            got: view.header.pku_domain,
        });
    }

    let owned_key = if target_pku == 0 {
        return Err(PkuArenaErr::ReservedKeyZero);
    } else {
        u8::try_from(target_pku).map_err(|_| PkuArenaErr::KeyOutOfRange)?
    };
    let pkru_value = compute_pkru_for_domain(owned_key, 0b1)?;

    let frame_len = FRAME_HEADER_LEN
        .checked_add(view.header.payload_len as usize)
        .ok_or(PkuArenaErr::OutOfBounds)?;
    if frame_len > slice.len() {
        return Err(PkuArenaErr::OutOfBounds);
    }

    // Prove zero-copy provenance: every op body slice resides directly inside `slice`.
    let frame_start = slice_addr;
    let frame_end = frame_start
        .checked_add(frame_len)
        .ok_or(PkuArenaErr::OutOfBounds)?;
    for op in view.ops() {
        let body_start = op.body.as_ptr() as usize;
        let body_end = body_start
            .checked_add(op.body.len())
            .ok_or(PkuArenaErr::OutOfBounds)?;
        if body_start < frame_start || body_end > frame_end {
            return Err(PkuArenaErr::OutOfBounds);
        }
    }

    let payload_ptr_addr = slice_addr
        .checked_add(FRAME_HEADER_LEN)
        .ok_or(PkuArenaErr::OutOfBounds)?;
    let grant = PkuArenaGrant {
        target_domain: target_pku,
        pkru_value,
        session_id: view.header.session_id,
        seq: view.header.seq,
        op_count: view.header.op_count,
        frame_offset,
        frame_len,
        payload_ptr_addr,
    };

    Ok((view, grant))
}

/// Same-host 64-byte-aligned shared arena backing [`Sxp9Ring`] descriptors and
/// zero-copy PKU-sealed read slices.
pub struct PkuArena {
    buf: AlignedBuf,
    pku_domain: u32,
    pkru_mask: u32,
    generation: u64,
    sealed: bool,
}

impl PkuArena {
    /// Allocate a shared arena of `capacity` bytes owned by `pku_domain` (`1..=15`).
    pub fn new(capacity: usize, pku_domain: u32) -> Result<Self, PkuArenaErr> {
        if capacity.checked_add(63).is_none() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        let key = if pku_domain == 0 {
            return Err(PkuArenaErr::ReservedKeyZero);
        } else {
            u8::try_from(pku_domain).map_err(|_| PkuArenaErr::KeyOutOfRange)?
        };
        let pkru_mask = compute_pkru_for_domain(key, 0b1)?;
        Ok(Self {
            buf: AlignedBuf::new(capacity),
            pku_domain,
            pkru_mask,
            generation: 1,
            sealed: false,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn pku_domain(&self) -> u32 {
        self.pku_domain
    }

    #[inline]
    pub fn pkru_mask(&self) -> u32 {
        self.pkru_mask
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8], PkuArenaErr> {
        if self.sealed {
            return Err(PkuArenaErr::ReadOnlyArena);
        }
        Ok(self.buf.as_mut_slice())
    }

    /// Seal the arena read-only (`WD=1, AD=0` for its domain key, `WD0=1`).
    pub fn seal_read_only(&mut self) {
        self.sealed = true;
        // Mark owned key write-disabled while keeping WD0=1.
        let shift = self.pku_domain * 2;
        self.pkru_mask |= PKU_WD_BIT << shift;
        self.pkru_mask &= !(PKU_AD_BIT << shift);
    }

    /// O(1) generation revocation: invalidates all prior [`ZeroCopyArenaHandle`]s
    /// and unseals the arena for fresh writes.
    pub fn revoke_generation(&mut self) {
        self.generation = self.generation.saturating_add(1);
        self.sealed = false;
        let key = self.pku_domain as u8;
        self.pkru_mask = compute_pkru_for_domain(key, 0b1).unwrap_or(self.pkru_mask);
    }

    /// Write `data` at `offset` into an unsealed arena and return a [`ZeroCopyArenaHandle`].
    pub fn publish_at(
        &mut self,
        offset: usize,
        data: &[u8],
    ) -> Result<ZeroCopyArenaHandle, PkuArenaErr> {
        if self.sealed {
            return Err(PkuArenaErr::ReadOnlyArena);
        }
        let end = offset
            .checked_add(data.len())
            .ok_or(PkuArenaErr::OutOfBounds)?;
        if end > self.buf.len() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        self.buf.as_mut_slice()[offset..end].copy_from_slice(data);
        self.handle_for_region(offset, data.len())
    }

    /// Create a [`ZeroCopyArenaHandle`] for bytes already written in-place in the arena.
    pub fn handle_for_region(
        &self,
        offset: usize,
        len: usize,
    ) -> Result<ZeroCopyArenaHandle, PkuArenaErr> {
        let end = offset.checked_add(len).ok_or(PkuArenaErr::OutOfBounds)?;
        if end > self.buf.len() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        let offset_u32 = u32::try_from(offset).map_err(|_| PkuArenaErr::OutOfBounds)?;
        let len_u32 = u32::try_from(len).map_err(|_| PkuArenaErr::OutOfBounds)?;
        Ok(ZeroCopyArenaHandle {
            offset: offset_u32,
            len: len_u32,
            pku_domain: self.pku_domain,
            generation: self.generation,
        })
    }

    /// Resolve a [`ZeroCopyArenaHandle`] to a borrowed `&[u8]` directly inside this
    /// arena with 0 payload copies and 0 heap allocations.
    #[inline]
    pub fn resolve_slice(
        &self,
        handle: &ZeroCopyArenaHandle,
        caller_pku: u32,
    ) -> Result<&[u8], PkuArenaErr> {
        if handle.generation != self.generation {
            return Err(PkuArenaErr::GenerationRevoked);
        }
        if handle.pku_domain != self.pku_domain {
            return Err(PkuArenaErr::PkuMismatch {
                expected: self.pku_domain,
                got: handle.pku_domain,
            });
        }
        if caller_pku != self.pku_domain {
            return Err(PkuArenaErr::PkuMismatch {
                expected: self.pku_domain,
                got: caller_pku,
            });
        }
        let start = handle.offset as usize;
        let len = handle.len as usize;
        let end = start.checked_add(len).ok_or(PkuArenaErr::OutOfBounds)?;
        if end > self.buf.len() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        Ok(&self.buf.as_slice()[start..end])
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
    fn aligned_buf_is_64_byte_aligned() {
        for sz in [1usize, 64, 4096, 1 << 20] {
            let b = AlignedBuf::new(sz);
            assert_eq!(b.len(), sz);
            assert_eq!((b.as_slice().as_ptr() as usize) % 64, 0);
        }
    }

    #[test]
    fn pkru_enforces_wd0_and_domain_bounds() {
        assert_eq!(compute_pkru_for_domain(0, 0), Err(PkuArenaErr::ReservedKeyZero));
        assert_eq!(compute_pkru_for_domain(16, 0), Err(PkuArenaErr::KeyOutOfRange));
        for key in 1..=15u8 {
            let pkru = compute_pkru_for_domain(key, 0b1).unwrap();
            assert_ne!(pkru & PKU_WD_BIT, 0, "WD0 must stay 1 for key {key}");
            assert_eq!(pkru & PKU_AD_BIT, 0, "AD0 must stay 0 when key 0 is shared RO");
            assert_eq!((pkru >> (u32::from(key) * 2)) & 0b11, 0b00);
        }
    }

    #[test]
    fn ring_wraparound_and_monotonic_epoch_checks() {
        let ring = Sxp9Ring::new(4096);
        let mut seq = 0u64;
        for cycle in 0..3 {
            for i in 0..RING_SLOTS {
                ring.push(desc(seq, 1, ((i * 16) % 4000) as u32, 32))
                    .unwrap();
                seq += 1;
            }
            assert_eq!(ring.push(desc(seq, 1, 0, 32)), Err(RingErr::Full));
            for i in 0..RING_SLOTS {
                assert_eq!(ring.pop().unwrap().seq, (cycle * RING_SLOTS + i) as u64);
            }
            assert_eq!(ring.pop(), Err(RingErr::Empty));
        }

        assert_eq!(ring.push(desc(seq, 1, 4080, 32)), Err(RingErr::InvalidSlice));
        ring.push(desc(10, 2, 0, 32)).unwrap();
        assert_eq!(ring.push(desc(10, 2, 0, 32)), Err(RingErr::EpochRegressed));
        assert_eq!(ring.push(desc(99, 1, 0, 32)), Err(RingErr::EpochRegressed));
        ring.push(desc(0, 3, 64, 32)).unwrap();
        assert_eq!(ring.len(), 2);
    }

    #[test]
    fn ring_batch_and_concurrent_spsc_order() {
        let ring = Sxp9Ring::new(8192);
        let too_many = [desc(0, 0, 0, 8); MAX_BATCH + 1];
        assert_eq!(ring.push_batch(&too_many), Err(RingErr::BatchTooLarge));

        const TOTAL: u64 = 5_000;
        std::thread::scope(|s| {
            let p = s.spawn(|| {
                let mut sent = 0u64;
                while sent < TOTAL {
                    let d = desc(sent, 1, ((sent * 64) % 4096) as u32, 64);
                    match ring.push(d) {
                        Ok(()) => sent += 1,
                        Err(RingErr::Full) => core::hint::spin_loop(),
                        Err(e) => panic!("push error: {e:?}"),
                    }
                }
            });
            let c = s.spawn(|| {
                let mut expected = 0u64;
                while expected < TOTAL {
                    match ring.pop() {
                        Ok(d) => {
                            assert_eq!(d.seq, expected);
                            expected += 1;
                        }
                        Err(RingErr::Empty) => core::hint::spin_loop(),
                        Err(e) => panic!("pop error: {e:?}"),
                    }
                }
            });
            p.join().unwrap();
            c.join().unwrap();
        });
        assert!(ring.is_empty());
    }
}
