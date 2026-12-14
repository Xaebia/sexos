// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Per-program local VRAM. One pool is carved from the service's shared VRAM
//! allocator; programs get it in 64 KiB chunks (the GA10x big-page size),
//! and a chunk is zeroed before any program can map it, so no program ever
//! sees another's old data. The zeroing is PRAMIN writes with read-back for
//! now; a copy-engine clear replaces it once that is proven on the x17.
//!
//! Type state: `alloc` gives `Dirty`; only `Dirty::clear` gives a
//! `VramAlloc`, and only a `VramAlloc` yields page-table leaves.

use crate::{pramin, program_slot::ProgramSlot, pte, Error, Mmio};
use core::ops::Range;

pub const CHUNK: u64 = 0x1_0000;
/// Maximum 64 KiB chunks tracked by one [`ProgramVram`] pool: 65,536 × 64 KiB = 4 GiB.
pub const MAX_CHUNKS: usize = 65536;
const OWNER_BYTES: usize = MAX_CHUNKS / 2;
const PAGE: u64 = 4096;
const FREE: u8 = 0;

pub struct ProgramVram {
    base: u64,
    chunks: usize,
    /// 4-bit nibble per chunk: 0 = free, otherwise `slot.index() + 1` (1..=8).
    /// Packing two chunks per byte tracks up to 4 GiB in 32 KiB with no heap.
    owner: [u8; OWNER_BYTES],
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
        let bytes = pool.end.checked_sub(pool.start).ok_or(Error::Gsp("invalid program VRAM pool"))?;
        if pool.start % CHUNK != 0 || bytes % CHUNK != 0 || bytes == 0
            || bytes / CHUNK > MAX_CHUNKS as u64 || pool.end > 1 << 37 {
            return Err(Error::Gsp("invalid program VRAM pool"));
        }
        Ok(Self { base: pool.start, chunks: (bytes / CHUNK) as usize, owner: [FREE; OWNER_BYTES] })
    }

    #[inline]
    fn owner_at(&self, index: usize) -> u8 {
        let byte = self.owner[index >> 1];
        if index & 1 == 0 { byte & 0x0f } else { byte >> 4 }
    }

    #[inline]
    fn set_owner(&mut self, index: usize, tag: u8) {
        debug_assert!(tag <= 0x0f);
        let byte = &mut self.owner[index >> 1];
        if index & 1 == 0 {
            *byte = (*byte & 0xf0) | (tag & 0x0f);
        } else {
            *byte = (*byte & 0x0f) | ((tag & 0x0f) << 4);
        }
    }

    pub fn pool(&self) -> Range<u64> { self.base..self.base + self.chunks as u64 * CHUNK }

    pub fn free_chunks(&self) -> usize {
        (0..self.chunks).filter(|&i| self.owner_at(i) == FREE).count()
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
                self.set_owner(index, FREE);
                freed += 1;
            }
        }
        freed
    }

    /// First fit, contiguous, rounded up to whole chunks.
    pub fn alloc(&mut self, slot: ProgramSlot, bytes: u64) -> Result<Dirty, Error> {
        if bytes == 0 || bytes > self.chunks as u64 * CHUNK {
            return Err(Error::Gsp("invalid program VRAM size"));
        }
        let need = bytes.div_ceil(CHUNK) as usize;
        let mut run = 0;
        for index in 0..self.chunks {
            run = if self.owner_at(index) == FREE { run + 1 } else { 0 };
            if run == need {
                let first = index + 1 - need;
                let tag = slot.index() + 1;
                for i in first..=index {
                    self.set_owner(i, tag);
                }
                return Ok(Dirty { addr: self.base + first as u64 * CHUNK, bytes: need as u64 * CHUNK, slot });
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
                self.set_owner(index, FREE);
                freed += 1;
            }
        }
        freed
    }
}

impl Dirty {
    pub fn extent(&self) -> Range<u64> { self.addr..self.addr + self.bytes }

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
        assert_eq!(MAX_CHUNKS as u64 * CHUNK, FOUR_GIB);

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
}
