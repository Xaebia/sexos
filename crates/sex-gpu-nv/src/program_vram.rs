// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Per-program local VRAM. One pool is carved from the service's shared VRAM
//! allocator; programs get it in 64 KiB chunks (the GA10x big-page size),
//! and a chunk is zeroed before any program can map it, so no program ever
//! sees another's old data.
//!
//! Two clearing backends preserve the `Dirty -> VramAlloc` type state:
//! - [`Dirty::clear`]: windowed 64-bit PRAMIN writes with readback verification
//!   (used for small allocations `<= CE2_MIN_CLEAR_BYTES` or when no CE2 ring
//!   is attached).
//! - [`Dirty::clear_with_ce2`]: hardware `AMPERE_DMA_COPY_B` (`0xC7B5`) inline-
//!   constant VRAM zeroing planned in `<= 4 MiB` chunks via [`ce2_zero_plan`]
//!   with exact monotonic completion-fence verification.
//!
//! Type state: `alloc` gives `Dirty`; only [`Dirty::clear`] or
//! [`Dirty::clear_with_ce2`] gives a `VramAlloc`, and only a `VramAlloc` yields
//! page-table leaves.

use crate::{copy_dma, pramin, program_slot::ProgramSlot, pte, Error, Mmio};
use core::ops::Range;

pub const CHUNK: u64 = 0x1_0000;
/// The largest page of the RTX.
const HUGE: u64 = 2 << 20;
/// Maximum 64 KiB chunks tracked by one [`ProgramVram`] pool: 98,304 × 64 KiB = 6 GiB.
pub const MAX_CHUNKS: usize = 98304;
/// Maximum bytes zeroed by one hardware `0xC7B5` CE2 `LAUNCH_DMA` fill packet (4 MiB).
pub const CE2_MAX_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Allocations at or below 256 KiB stay on windowed 64-bit PRAMIN [`Dirty::clear`];
/// larger allocations prefer hardware CE2 async zeroing when a CE2 ring is attached.
pub const CE2_MIN_CLEAR_BYTES: u64 = 256 * 1024;
const CE2_VA_LIMIT: u64 = 1 << 49;
const OWNER_BYTES: usize = MAX_CHUNKS / 2;
const PAGE: u64 = 4096;
/// Free and known to be zero.
const FREE: u8 = 0;
/// Free, handed to the copy engine for clearing, its fence not seen yet.
const WASHING: u8 = 14;
/// Free, contents unknown: a former owner's data, or whatever the boot left.
const DIRTY: u8 = 15;

pub struct ProgramVram {
    base: u64,
    chunks: usize,
    /// 4-bit nibble per chunk: `FREE`, `WASHING`, `DIRTY`, or `slot.index() + 1` (1..=8).
    /// Packing two chunks per byte tracks up to 6 GiB in 48 KiB.
    owner: [u8; OWNER_BYTES],
    dirty: usize,
    /// Rolling hint where [`Self::take_dirty`] resumes scanning so washing a
    /// fragmented multi-GiB pool stays `O(chunks)` instead of `O(chunks^2)`.
    dirty_cursor: usize,
}

/// Chunks taken for a program, not yet cleared: cannot be mapped.
#[derive(Debug, PartialEq, Eq)]
pub struct Dirty { addr: u64, bytes: u64, slot: ProgramSlot }

/// Cleared chunks owned by one program slot.
#[derive(Debug, PartialEq, Eq)]
pub struct VramAlloc { addr: u64, bytes: u64, slot: ProgramSlot }

impl ProgramVram {
    /// `pool` must come from the service's exclusive VRAM allocator and stay
    /// reserved for this GPU epoch.
    pub fn new(pool: Range<u64>) -> Result<Self, Error> {
        let mut uninit = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `uninit` points to valid, aligned storage for `Self`.
        unsafe { Self::init_in_place(uninit.as_mut_ptr(), pool)? };
        // SAFETY: `init_in_place` initialized every field.
        Ok(unsafe { uninit.assume_init() })
    }

    /// Allocate and initialize [`ProgramVram`] directly on the heap, avoiding any
    /// 48 KiB stack allocation.
    pub fn boxed(pool: Range<u64>) -> Result<alloc::boxed::Box<Self>, Error> {
        let layout = core::alloc::Layout::new::<Self>();
        // SAFETY: `Self` is non-zero-sized.
        let raw = unsafe { alloc::alloc::alloc(layout) as *mut Self };
        if raw.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `raw` points to valid, aligned, writable memory for `Self`.
        if let Err(e) = unsafe { Self::init_in_place(raw, pool) } {
            unsafe { alloc::alloc::dealloc(raw as *mut u8, layout) };
            return Err(e);
        }
        // SAFETY: `init_in_place` initialized all fields of `Self`.
        Ok(unsafe { alloc::boxed::Box::from_raw(raw) })
    }

    /// Initialize [`ProgramVram`] directly into `dst` (e.g. static BSS or heap `Box`),
    /// avoiding a 48 KiB stack temporary on no_std service threads.
    ///
    /// # Safety
    /// `dst` must be valid, writable, and properly aligned for `ProgramVram`.
    pub unsafe fn init_in_place(dst: *mut Self, pool: Range<u64>) -> Result<(), Error> {
        let bytes = pool.end.checked_sub(pool.start).ok_or(Error::Gsp("invalid program VRAM pool"))?;
        if pool.start % CHUNK != 0 || bytes % CHUNK != 0 || bytes == 0
            || bytes / CHUNK > MAX_CHUNKS as u64 || pool.end > 1 << 37 {
            return Err(Error::Gsp("invalid program VRAM pool"));
        }
        unsafe {
            core::ptr::addr_of_mut!((*dst).base).write(pool.start);
            core::ptr::addr_of_mut!((*dst).chunks).write((bytes / CHUNK) as usize);
            core::ptr::write_bytes(core::ptr::addr_of_mut!((*dst).owner) as *mut u8, DIRTY << 4 | DIRTY, OWNER_BYTES);
            core::ptr::addr_of_mut!((*dst).dirty).write((bytes / CHUNK) as usize);
            core::ptr::addr_of_mut!((*dst).dirty_cursor).write(0);
        }
        Ok(())
    }

    #[inline]
    fn owner_at(&self, index: usize) -> u8 {
        let byte = self.owner[index >> 1];
        if index & 1 == 0 { byte & 0x0f } else { byte >> 4 }
    }

    #[inline]
    fn set_owner(&mut self, index: usize, tag: u8) {
        debug_assert!(tag <= 0x0f);
        self.dirty -= (self.owner_at(index) == DIRTY) as usize;
        self.dirty += (tag == DIRTY) as usize;
        let byte = &mut self.owner[index >> 1];
        if index & 1 == 0 {
            *byte = (*byte & 0xf0) | (tag & 0x0f);
        } else {
            *byte = (*byte & 0x0f) | ((tag & 0x0f) << 4);
        }
    }

    pub fn pool(&self) -> Range<u64> { self.base..self.base + self.chunks as u64 * CHUNK }

    pub fn free_chunks(&self) -> usize {
        (0..self.chunks).filter(|&i| matches!(self.owner_at(i), FREE | WASHING | DIRTY)).count()
    }

    pub fn total_bytes(&self) -> u64 { self.chunks as u64 * CHUNK }

    pub fn used_bytes(&self) -> u64 { (self.chunks - self.free_chunks()) as u64 * CHUNK }

    /// Free one previously allocated extent `[addr, addr + bytes)` owned by `slot`.
    pub fn free_extent(&mut self, slot: ProgramSlot, addr: u64, bytes: u64) -> usize {
        if addr < self.base || bytes == 0 || (addr - self.base) % CHUNK != 0 || bytes % CHUNK != 0 {
            return 0;
        }
        let first = ((addr - self.base) / CHUNK) as usize;
        let count = (bytes / CHUNK) as usize;
        let Some(end) = first.checked_add(count) else { return 0 };
        if end > self.chunks { return 0; }
        let tag = slot.index() + 1;
        let mut freed = 0;
        for index in first..end {
            if self.owner_at(index) == tag {
                self.set_owner(index, DIRTY);
                if index < self.dirty_cursor {
                    self.dirty_cursor = index;
                }
                freed += 1;
            }
        }
        freed
    }

    /// Free chunks nobody has cleared yet.
    pub fn dirty_chunks(&self) -> usize { self.dirty }

    /// Hands the first run of dirty chunks, at most `max_bytes`, to the caller for
    /// clearing. Nobody can allocate them until [`Self::washed`].
    pub fn take_dirty(&mut self, max_bytes: u64) -> Option<Range<u64>> {
        if self.dirty == 0 || max_bytes < CHUNK {
            return None;
        }
        let start_hint = self.dirty_cursor.min(self.chunks);
        let first = (start_hint..self.chunks)
            .find(|&i| self.owner_at(i) == DIRTY)
            .or_else(|| (0..start_hint).find(|&i| self.owner_at(i) == DIRTY))?;
        let most = (first + (max_bytes / CHUNK) as usize).min(self.chunks);
        let end = (first..most).find(|&i| self.owner_at(i) != DIRTY).unwrap_or(most);
        for index in first..end {
            self.set_owner(index, WASHING);
        }
        self.dirty_cursor = if end >= self.chunks { 0 } else { end };
        Some(self.base + first as u64 * CHUNK..self.base + end as u64 * CHUNK)
    }

    /// The clear of a range from [`Self::take_dirty`] is finished, its fence seen.
    pub fn washed(&mut self, range: Range<u64>) {
        let pool_end = self.base + self.chunks as u64 * CHUNK;
        if range.start < self.base || range.end > pool_end || range.start >= range.end {
            return;
        }
        if (range.start - self.base) % CHUNK != 0 || (range.end - self.base) % CHUNK != 0 {
            return;
        }
        for index in ((range.start - self.base) / CHUNK) as usize..((range.end - self.base) / CHUNK) as usize {
            if self.owner_at(index) == WASHING {
                self.set_owner(index, FREE);
            }
        }
    }

    /// First fit among chunks that are already zero: nothing left to clear.
    pub fn alloc_clean(&mut self, slot: ProgramSlot, bytes: u64) -> Option<VramAlloc> {
        let Range { start, end } = self.take_run(slot, bytes, |owner| owner == FREE).ok()?;
        Some(VramAlloc { addr: start, bytes: end - start, slot })
    }

    /// Whether [`Self::alloc_clean`] would find room.
    pub fn has_clean(&self, bytes: u64) -> bool {
        self.find_run(bytes, |owner| owner == FREE).is_ok()
    }

    /// First fit, contiguous, rounded up to whole chunks; from 2 MiB on at a 2 MiB boundary
    /// if one is free.
    pub fn alloc(&mut self, slot: ProgramSlot, bytes: u64) -> Result<Dirty, Error> {
        let Range { start, end } = self.take_run(slot, bytes, |owner| matches!(owner, FREE | DIRTY))?;
        Ok(Dirty { addr: start, bytes: end - start, slot })
    }

    fn take_run(&mut self, slot: ProgramSlot, bytes: u64, usable: impl Fn(u8) -> bool) -> Result<Range<u64>, Error> {
        let run = self.find_run(bytes, usable)?;
        for index in run.clone() {
            self.set_owner(index, slot.index() + 1);
        }
        Ok(self.base + run.start as u64 * CHUNK..self.base + run.end as u64 * CHUNK)
    }

    fn find_run(&self, bytes: u64, usable: impl Fn(u8) -> bool) -> Result<Range<usize>, Error> {
        if bytes == 0 || bytes > self.chunks as u64 * CHUNK {
            return Err(Error::Gsp("invalid program VRAM size"));
        }
        let need = bytes.div_ceil(CHUNK) as usize;
        // Memory that can hold a 2 MiB page starts at one while there is room for that.
        let whole = (HUGE / CHUNK) as usize;
        if need >= whole {
            let mut start = (self.base.next_multiple_of(HUGE) - self.base) as usize / CHUNK as usize;
            while start + need <= self.chunks {
                match (start..start + need).rev().find(|&i| !usable(self.owner_at(i))) {
                    None => return Ok(start..start + need),
                    Some(taken) => start += (taken + 1 - start).next_multiple_of(whole),
                }
            }
        }
        let mut run = 0;
        for index in 0..self.chunks {
            run = if usable(self.owner_at(index)) { run + 1 } else { 0 };
            if run == need {
                return Ok(index + 1 - need..index + 1);
            }
        }
        Err(Error::Gsp("program VRAM pool exhausted"))
    }

    /// Return every chunk of a program whose channel is verified stopped and
    /// whose mappings are gone. Contents stay until the next owner's clear.
    pub fn free_program(&mut self, slot: ProgramSlot) -> usize {
        let tag = slot.index() + 1;
        let mut freed = 0;
        for index in 0..self.chunks {
            if self.owner_at(index) == tag {
                self.set_owner(index, DIRTY);
                freed += 1;
            }
        }
        freed
    }
}

/// One hardware `AMPERE_DMA_COPY_B` (`0xC7B5`) CE2 inline-zero fill packet in
/// a [`Ce2ZeroPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ce2ZeroPacket {
    /// Destination GPU virtual address (64 KiB aligned).
    pub dst_va: u64,
    /// Number of bytes zeroed by this packet (64 KiB aligned, `<= CE2_MAX_CHUNK_BYTES`).
    pub bytes: u32,
    /// Completion semaphore GPU virtual address (4-byte aligned, disjoint from `[dst_va, dst_va + bytes)`).
    pub fence_va: u64,
    /// Strictly monotonic nonzero 32-bit fence payload released when this chunk completes.
    pub fence_payload: u32,
    /// Encoded 15-word `0xC7B5` push-buffer descriptor produced by [`copy_dma::ce2_inline_zero`].
    pub words: [u32; 15],
}

/// Chunked CE2 (`0xC7B5`) inline-zero batch plan for a 64 KiB-aligned GDDR6 extent.
///
/// Splits `[dst_va, dst_va + total_bytes)` into contiguous `<= 4 MiB` hardware
/// `LAUNCH_DMA` inline-constant zero packets with strictly monotonic nonzero
/// completion fence payloads, requiring zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ce2ZeroPlan {
    dst_va: u64,
    total_bytes: u64,
    fence_va: u64,
    base_payload: u32,
    chunk_count: u32,
    next_index: u32,
}

/// Build a chunked hardware CE2 (`0xC7B5`) inline-zero batch plan covering
/// `[dst_va, dst_va + bytes)` in contiguous `<= 4 MiB` chunks.
///
/// Rejects empty or non-64 KiB-aligned extents, unaligned or out-of-range VAs,
/// destinations overlapping the 4-byte completion fence, and zero or wrapping
/// fence payload sequences.
pub fn ce2_zero_plan(
    dst_va: u64,
    bytes: u64,
    fence_va: u64,
    base_payload: u32,
) -> Result<Ce2ZeroPlan, Error> {
    if bytes == 0 || bytes % CHUNK != 0 || dst_va % CHUNK != 0 {
        return Err(Error::Gsp("CE2 zero range must be nonzero and 64 KiB aligned"));
    }
    if fence_va % 4 != 0 || fence_va > CE2_VA_LIMIT - 4 {
        return Err(Error::Gsp("CE2 zero fence VA invalid"));
    }
    let Some(end_va) = dst_va.checked_add(bytes) else {
        return Err(Error::Gsp("CE2 zero destination VA overflow"));
    };
    if end_va > CE2_VA_LIMIT {
        return Err(Error::Gsp("CE2 zero destination VA out of range"));
    }
    if dst_va < fence_va + 4 && fence_va < end_va {
        return Err(Error::Gsp("CE2 zero destination overlaps completion fence"));
    }
    let chunks_u64 = bytes.div_ceil(CE2_MAX_CHUNK_BYTES);
    let chunk_count = u32::try_from(chunks_u64)
        .map_err(|_| Error::Gsp("CE2 zero plan chunk count overflow"))?;
    if base_payload == 0 || base_payload.checked_add(chunk_count - 1).is_none() {
        return Err(Error::Gsp("CE2 zero fence payload must be nonzero and non-wrapping"));
    }
    Ok(Ce2ZeroPlan {
        dst_va,
        total_bytes: bytes,
        fence_va,
        base_payload,
        chunk_count,
        next_index: 0,
    })
}

impl Ce2ZeroPlan {
    /// Total number of `<= 4 MiB` packets in this plan.
    pub const fn total_packets(&self) -> usize { self.chunk_count as usize }

    /// Remaining packets to be yielded by iteration.
    pub const fn len(&self) -> usize { (self.chunk_count - self.next_index) as usize }

    pub const fn is_empty(&self) -> bool { self.next_index >= self.chunk_count }

    pub const fn dst_va(&self) -> u64 { self.dst_va }

    pub const fn total_bytes(&self) -> u64 { self.total_bytes }

    pub const fn fence_va(&self) -> u64 { self.fence_va }

    pub const fn base_payload(&self) -> u32 { self.base_payload }

    /// Fence payload released by the final chunk in this plan.
    pub const fn final_payload(&self) -> u32 { self.base_payload + (self.chunk_count - 1) }

    /// Encode chunk `index` (`0..self.total_packets()`) as a 15-word `0xC7B5` descriptor.
    pub fn packet(&self, index: usize) -> Option<Ce2ZeroPacket> {
        let idx = u32::try_from(index).ok()?;
        if idx >= self.chunk_count {
            return None;
        }
        let offset = u64::from(idx) * CE2_MAX_CHUNK_BYTES;
        let rem = self.total_bytes - offset;
        let chunk_bytes = rem.min(CE2_MAX_CHUNK_BYTES) as u32;
        let dst_va = self.dst_va + offset;
        let fence_payload = self.base_payload + idx;
        let words = copy_dma::ce2_inline_zero(dst_va, chunk_bytes, self.fence_va, fence_payload)?;
        Some(Ce2ZeroPacket {
            dst_va,
            bytes: chunk_bytes,
            fence_va: self.fence_va,
            fence_payload,
            words,
        })
    }
}

impl Iterator for Ce2ZeroPlan {
    type Item = Ce2ZeroPacket;

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.next_index as usize;
        let pkt = self.packet(idx)?;
        self.next_index += 1;
        Some(pkt)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for Ce2ZeroPlan {
    fn len(&self) -> usize {
        Ce2ZeroPlan::len(self)
    }
}

impl core::iter::FusedIterator for Ce2ZeroPlan {}

impl Dirty {
    pub fn extent(&self) -> Range<u64> { self.addr..self.addr + self.bytes }

    /// Returns `true` when this allocation exceeds [`CE2_MIN_CLEAR_BYTES`]
    /// (256 KiB) and should prefer hardware CE2 async VRAM zeroing over PRAMIN.
    pub const fn prefers_ce2(&self) -> bool { self.bytes > CE2_MIN_CLEAR_BYTES }

    /// Build the chunked CE2 (`0xC7B5`) inline-zero plan for this dirty extent
    /// mapped at GPU virtual address `dst_va`.
    pub fn ce2_plan(&self, dst_va: u64, fence_va: u64, base_payload: u32) -> Result<Ce2ZeroPlan, Error> {
        ce2_zero_plan(dst_va, self.bytes, fence_va, base_payload)
    }

    /// Zero every page through PRAMIN in 1 MiB 64-bit posted-write bursts,
    /// flushing and verifying each window slice before returning.
    ///
    /// # Safety
    /// Exclusive PRAMIN selector; no engine maps these chunks (they were just
    /// allocated and every earlier owner's mappings were removed and its TLB
    /// invalidated before `free_program`).
    pub unsafe fn clear(self, mmio: &mut impl Mmio) -> Result<VramAlloc, Error> {
        unsafe { pramin::zero_range(mmio, self.extent(), self.extent())? };
        Ok(VramAlloc { addr: self.addr, bytes: self.bytes, slot: self.slot })
    }

    /// Zero this dirty extent via hardware CE2 (`0xC7B5`) inline-constant
    /// `LAUNCH_DMA` packets and promote to [`VramAlloc`] only after the final
    /// completion fence payload is verified.
    ///
    /// `execute` receives the validated [`Ce2ZeroPlan`] covering the full
    /// allocation in `<= 4 MiB` chunks with strictly monotonic fence payloads,
    /// submits all packets to the CE2 ring, and returns the observed 32-bit
    /// completion fence word. If `execute` returns an error or an observed
    /// fence word that does not exactly match `plan.final_payload()`, this
    /// method refuses promotion and returns `Err`.
    ///
    /// # Safety
    /// `dst_va..dst_va + self.bytes` must be mapped in the CE2 channel's VAS
    /// directly to `self.extent()` in local VRAM, `fence_va` must address a
    /// coherent completion semaphore currently below `base_payload`, no other
    /// writer may touch `fence_va`, and no program may map `self.extent()`
    /// until this function returns `Ok(VramAlloc)`.
    pub unsafe fn clear_with_ce2<F>(
        self,
        dst_va: u64,
        fence_va: u64,
        base_payload: u32,
        execute: F,
    ) -> Result<VramAlloc, Error>
    where
        F: FnOnce(Ce2ZeroPlan) -> Result<u32, Error>,
    {
        let plan = self.ce2_plan(dst_va, fence_va, base_payload)?;
        let expected = plan.final_payload();
        let observed = execute(plan)?;
        if observed != expected {
            return Err(Error::Gsp("CE2 VRAM zero fence verification mismatch"));
        }
        Ok(VramAlloc { addr: self.addr, bytes: self.bytes, slot: self.slot })
    }
}

impl VramAlloc {
    pub fn extent(&self) -> Range<u64> { self.addr..self.addr + self.bytes }
    pub fn slot(&self) -> ProgramSlot { self.slot }
    pub fn pages(&self) -> u64 { self.bytes / PAGE }

    /// The 4 KiB leaf for page `index` (local VRAM, read/write, uncompressed).
    pub fn leaf(&self, index: u64) -> Option<u64> {
        if index >= self.pages() { return None; }
        pte::copy_leaf(pte::Aperture::LocalVideo, self.extent(), self.addr + index * PAGE, pte::Access::ReadWrite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(i: u8) -> ProgramSlot { ProgramSlot::new(i).unwrap() }

    #[test]
    fn chunks_are_contiguous_first_fit_and_return_per_program() {
        let mut vram = ProgramVram::new(0x100_0000..0x100_0000 + 8 * CHUNK).unwrap();
        let a = vram.alloc(slot(0), 1).unwrap();
        assert_eq!(a.extent(), 0x100_0000..0x101_0000);
        let b = vram.alloc(slot(1), 3 * CHUNK).unwrap();
        assert_eq!(b.extent(), 0x101_0000..0x104_0000);
        assert_eq!(vram.free_chunks(), 4);
        assert!(vram.alloc(slot(2), 5 * CHUNK).is_err());
        assert_eq!(vram.free_program(slot(1)), 3);
        // The freed run is reused first, for a different program.
        let c = vram.alloc(slot(2), 2 * CHUNK).unwrap();
        assert_eq!(c.extent().start, 0x101_0000);
        assert_eq!(vram.free_program(slot(0)), 1);
        assert_eq!(vram.free_chunks(), 6);
        drop((a, b));
    }

    #[test]
    fn freed_memory_is_washed_before_it_counts_as_clean() {
        let mut vram = ProgramVram::new(0x100_0000..0x100_0000 + 8 * CHUNK).unwrap();
        // What the boot left behind is not clean.
        assert_eq!((vram.dirty_chunks(), vram.has_clean(1)), (8, false));
        assert!(vram.alloc_clean(slot(1), CHUNK).is_none());
        let first = vram.take_dirty(6 * CHUNK).unwrap();
        assert_eq!(first, 0x100_0000..0x106_0000);
        // In the wash nobody can have it, clean or not; the rest is still there.
        assert_eq!(vram.alloc(slot(1), 2 * CHUNK).unwrap().extent().start, 0x106_0000);
        assert!(vram.alloc(slot(1), CHUNK).is_err());
        assert_eq!((vram.dirty_chunks(), vram.used_bytes()), (0, 2 * CHUNK));
        vram.washed(first);
        let clean = vram.alloc_clean(slot(2), 3 * CHUNK).unwrap();
        assert_eq!((clean.extent().start, clean.pages()), (0x100_0000, 48));
        // Freed: dirty again, and the next wash stops at the neighbour still in use.
        assert_eq!(vram.free_extent(slot(2), 0x100_0000, 2 * CHUNK), 2);
        assert_eq!(vram.dirty_chunks(), 2);
        assert_eq!(vram.alloc_clean(slot(3), CHUNK).unwrap().extent().start, 0x103_0000);
        assert_eq!(vram.take_dirty(u64::MAX), Some(0x100_0000..0x102_0000));
        assert_eq!(vram.take_dirty(u64::MAX), None);
    }

    #[test]
    fn pool_must_be_chunk_aligned_and_bounded() {
        assert!(ProgramVram::new(0x100_1000..0x101_1000).is_err());
        assert!(ProgramVram::new(0x100_0000..0x100_0000).is_err());
        assert!(ProgramVram::new(0..(MAX_CHUNKS as u64 + 1) * CHUNK).is_err());
        assert!(ProgramVram::new(0..MAX_CHUNKS as u64 * CHUNK).is_ok());
    }

    #[test]
    fn leaves_cover_only_the_allocation() {
        let alloc = VramAlloc { addr: 0x200_0000, bytes: CHUNK, slot: slot(3) };
        assert_eq!(alloc.pages(), 16);
        let first = alloc.leaf(0).unwrap();
        assert_eq!(alloc.leaf(1).unwrap() - first, 1 << 8, "ADDRESS_VID holds PA[36:12] at bit 8");
        assert_eq!(first & 1, 1);
        assert!(alloc.leaf(16).is_none());
    }

    #[test]
    fn supports_2gib_and_4gib_pools_with_nibble_packed_slots() {
        const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;
        const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;
        assert!(ProgramVram::new(0x1000_0000..0x1000_0000 + MAX_CHUNKS as u64 * CHUNK).is_ok());

        // 2 GiB pool test.
        let base = 0x1000_0000u64;
        let mut vram2 = ProgramVram::new(base..base + TWO_GIB).unwrap();
        assert_eq!(vram2.total_bytes(), TWO_GIB);
        let big = vram2.alloc(slot(7), TWO_GIB - CHUNK).unwrap();
        let tail = vram2.alloc(slot(0), CHUNK).unwrap();
        assert_eq!(tail.extent().start, base + TWO_GIB - CHUNK);
        assert_eq!(vram2.free_chunks(), 0);
        // Freeing slot(0) does not disturb slot(7) in the adjacent nibble.
        assert_eq!(vram2.free_program(slot(0)), 1);
        assert_eq!(vram2.used_bytes(), TWO_GIB - CHUNK);
        drop((big, tail));

        // 4 GiB pool test.
        let mut vram4 = ProgramVram::new(base..base + FOUR_GIB).unwrap();
        assert_eq!(vram4.total_bytes(), FOUR_GIB);
        let a = vram4.alloc(slot(1), TWO_GIB).unwrap();
        let b = vram4.alloc(slot(6), TWO_GIB).unwrap();
        assert_eq!(a.extent(), base..base + TWO_GIB);
        assert_eq!(b.extent(), base + TWO_GIB..base + FOUR_GIB);
        assert_eq!(vram4.free_chunks(), 0);
        assert_eq!(vram4.free_extent(slot(6), base + TWO_GIB, TWO_GIB), 32768);
        assert_eq!(vram4.free_chunks(), 32768);
        drop((a, b));
    }

    #[test]
    fn ce2_zero_plan_splits_1mib_8mib_and_64mib_into_exact_c7b5_descriptors() {
        const MIB: u64 = 1024 * 1024;
        let base_va = 0x1_2000_0000u64;
        let fence_va = 0x0070_0000u64;

        for (bytes, expected_chunks, base_payload) in [
            (MIB, 1usize, 1u32),
            (8 * MIB, 2usize, 100u32),
            (64 * MIB, 16usize, 0x1000u32),
            (5 * MIB + CHUNK, 2usize, 42u32),
        ] {
            let plan = ce2_zero_plan(base_va, bytes, fence_va, base_payload).unwrap();
            assert_eq!(plan.total_packets(), expected_chunks);
            assert_eq!(plan.len(), expected_chunks);
            assert_eq!(plan.total_bytes(), bytes);
            assert_eq!(plan.dst_va(), base_va);
            assert_eq!(plan.fence_va(), fence_va);
            assert_eq!(plan.base_payload(), base_payload);
            assert_eq!(plan.final_payload(), base_payload + expected_chunks as u32 - 1);
            assert!(plan.packet(expected_chunks).is_none());

            let mut cursor = base_va;
            let mut prev_payload = base_payload - 1;
            let mut yielded = 0usize;
            for pkt in plan {
                assert_eq!(pkt.dst_va, cursor);
                assert!(pkt.bytes > 0 && u64::from(pkt.bytes) <= CE2_MAX_CHUNK_BYTES);
                assert_eq!(u64::from(pkt.bytes) % CHUNK, 0);
                assert_eq!(pkt.fence_va, fence_va);
                assert_eq!(pkt.fence_payload, prev_payload + 1);
                // Every descriptor must match copy_dma::ce2_inline_zero word-for-word.
                let expected_words =
                    copy_dma::ce2_inline_zero(pkt.dst_va, pkt.bytes, fence_va, pkt.fence_payload)
                        .unwrap();
                assert_eq!(pkt.words, expected_words);
                cursor += u64::from(pkt.bytes);
                prev_payload = pkt.fence_payload;
                yielded += 1;
            }
            assert_eq!(yielded, expected_chunks);
            assert_eq!(cursor, base_va + bytes);
            assert_eq!(prev_payload, plan.final_payload());
        }
    }

    #[test]
    fn ce2_zero_plan_rejects_unaligned_overlapping_or_wrapping_inputs() {
        let base_va = 0x1_2000_0000u64;
        let fence_va = 0x0070_0000u64;
        // Zero length or non-64 KiB alignment.
        assert!(ce2_zero_plan(base_va, 0, fence_va, 1).is_err());
        assert!(ce2_zero_plan(base_va, PAGE, fence_va, 1).is_err());
        assert!(ce2_zero_plan(base_va + PAGE, CHUNK, fence_va, 1).is_err());
        // Invalid fence VA or fence overlap.
        assert!(ce2_zero_plan(base_va, CHUNK, fence_va + 2, 1).is_err());
        assert!(ce2_zero_plan(base_va, CHUNK, base_va + 16, 1).is_err());
        assert!(ce2_zero_plan(base_va, CHUNK, CE2_VA_LIMIT, 1).is_err());
        // Destination VA exceeds 49-bit CE VA limit.
        assert!(ce2_zero_plan(CE2_VA_LIMIT - CHUNK, 2 * CHUNK, fence_va, 1).is_err());
        // Zero or wrapping fence payload sequence.
        assert!(ce2_zero_plan(base_va, CHUNK, fence_va, 0).is_err());
        assert!(ce2_zero_plan(base_va, 2 * CE2_MAX_CHUNK_BYTES, fence_va, u32::MAX).is_err());
        // Single chunk at u32::MAX does not wrap.
        assert_eq!(
            ce2_zero_plan(base_va, CHUNK, fence_va, u32::MAX).unwrap().final_payload(),
            u32::MAX
        );
    }

    #[test]
    fn dirty_prefers_ce2_above_256kib_and_requires_verified_fence_payload() {
        let base = 0x2000_0000u64;
        let dst_va = 0x2_0000_0000u64;
        let fence_va = 0x0070_0040u64;
        let mut vram = ProgramVram::new(base..base + 128 * 1024 * 1024).unwrap();

        // Small allocations (<= 256 KiB) stay on PRAMIN fallback.
        let small = vram.alloc(slot(0), CE2_MIN_CLEAR_BYTES).unwrap();
        assert!(!small.prefers_ce2());
        drop(small);
        assert_eq!(vram.free_program(slot(0)), (CE2_MIN_CLEAR_BYTES / CHUNK) as usize);

        // Allocations > 256 KiB prefer CE2 async clear.
        let medium = vram.alloc(slot(0), CE2_MIN_CLEAR_BYTES + CHUNK).unwrap();
        assert!(medium.prefers_ce2());
        drop(medium);
        assert_eq!(vram.free_program(slot(0)), (CE2_MIN_CLEAR_BYTES / CHUNK) as usize + 1);

        // Unverified (0), partial (first chunk only), and mismatched fence payloads are refused.
        for bad_fence in [0u32, 9u32, 10u32, 11u32, 13u32, u32::MAX] {
            let dirty = vram.alloc(slot(1), 8 * 1024 * 1024).unwrap(); // 2 chunks -> payloads 10, 11
            let expected_final = dirty.ce2_plan(dst_va, fence_va, 10).unwrap().final_payload();
            assert_eq!(expected_final, 11);
            if bad_fence == expected_final {
                drop(dirty);
                vram.free_program(slot(1));
                continue;
            }
            let res = unsafe { dirty.clear_with_ce2(dst_va, fence_va, 10, |_plan| Ok(bad_fence)) };
            assert_eq!(res, Err(Error::Gsp("CE2 VRAM zero fence verification mismatch")));
            vram.free_program(slot(1));
        }

        // Execution error propagates without promoting Dirty -> VramAlloc.
        let dirty = vram.alloc(slot(2), 8 * 1024 * 1024).unwrap();
        let res = unsafe {
            dirty.clear_with_ce2(dst_va, fence_va, 10, |_plan| {
                Err(Error::Timeout { reg: 0, last: 10 })
            })
        };
        assert_eq!(res, Err(Error::Timeout { reg: 0, last: 10 }));
        vram.free_program(slot(2));

        // Verified final fence payload promotes Dirty -> VramAlloc covering the full 16 MiB extent.
        let dirty = vram.alloc(slot(3), 16 * 1024 * 1024).unwrap();
        let expected_extent = dirty.extent();
        let mut submitted_packets = 0usize;
        let alloc = unsafe {
            dirty
                .clear_with_ce2(dst_va, fence_va, 0x200, |plan| {
                    let mut last_payload = 0;
                    for pkt in plan {
                        assert_eq!(pkt.words[14], copy_dma::CE2_LAUNCH_DMA_INLINE_ZERO);
                        last_payload = pkt.fence_payload;
                        submitted_packets += 1;
                    }
                    Ok(last_payload)
                })
                .unwrap()
        };
        assert_eq!(submitted_packets, 4);
        assert_eq!(alloc.extent(), expected_extent);
        assert_eq!(alloc.slot(), slot(3));
        assert_eq!(alloc.pages(), (16 * 1024 * 1024) / PAGE);
        assert!(alloc.leaf(0).is_some());
    }

    #[test]
    fn dirty_cursor_washes_fragmented_pool_and_washed_rejects_bad_ranges() {
        const POOL_BYTES: u64 = 64 * 1024 * 1024;
        let base = 0x1_0000_0000u64;
        let mut vram = ProgramVram::boxed(base..base + POOL_BYTES).unwrap();
        // Wash out-of-bounds / misaligned / inverted ranges safely without panicking.
        vram.washed(0..CHUNK);
        vram.washed(base + POOL_BYTES..base + POOL_BYTES + CHUNK);
        vram.washed(base + 1..base + CHUNK);
        vram.washed(base + 2 * CHUNK..base + CHUNK);
        assert_eq!(vram.dirty_chunks(), (POOL_BYTES / CHUNK) as usize);

        // Drain every batch using rolling cursor, then allocate/free early chunks and confirm rewind.
        let mut batches = 0usize;
        while let Some(range) = vram.take_dirty(2 * 1024 * 1024) {
            vram.washed(range);
            batches += 1;
        }
        assert_eq!(batches, 32);
        assert_eq!(vram.dirty_chunks(), 0);
        let early = vram.alloc_clean(slot(1), 2 * CHUNK).unwrap();
        let late_addr = base + 30 * 1024 * 1024;
        assert_eq!(vram.free_extent(slot(1), early.extent().start, early.extent().end - early.extent().start), 2);
        assert_eq!(vram.dirty_chunks(), 2);
        let got = vram.take_dirty(4 * CHUNK).unwrap();
        assert_eq!(got, early.extent());
        assert_ne!(got.start, late_addr);
        vram.washed(got);
        assert_eq!(vram.dirty_chunks(), 0);
    }
}
