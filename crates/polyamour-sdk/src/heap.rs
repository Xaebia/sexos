// SPDX-License-Identifier: GPL-3.0-only
//! The allocator behind [`crate::transport::wasm_guest::WasmBumpAlloc`], kept apart from
//! the WebAssembly calls so it is tested on the host.
//!
//! Every block is a power of two in size. New blocks come off the end of the heap; a
//! freed one goes on its size's list and is handed out again, so a guest that
//! allocates and frees in a loop stays the size of what it holds.

/// Smallest block: room for the free list's link.
const MIN_BLOCK: usize = 16;
/// Blocks are aligned to their size up to here; no larger alignment is offered.
const MAX_ALIGN: usize = 4096;
const PAGE: usize = 65_536;

pub struct Heap {
    cur: usize,
    end: usize,
    /// The first free block of each size, by its power of two; 0 is none.
    free: [usize; usize::BITS as usize],
}

impl Heap {
    pub const fn new() -> Self {
        Self { cur: 0, end: 0, free: [0; usize::BITS as usize] }
    }

    fn block(size: usize, align: usize) -> Option<usize> {
        if align > MAX_ALIGN { return None; }
        size.max(align).max(MIN_BLOCK).checked_next_power_of_two()
    }

    /// The address of a block for `size` bytes, or 0 when there is no memory. `grow` adds
    /// that many 64 KiB pages and returns the address they start at.
    ///
    /// # Safety
    /// The addresses `grow` returns are writable memory that only this heap uses.
    pub unsafe fn alloc(&mut self, size: usize, align: usize, grow: impl FnOnce(usize) -> Option<usize>) -> usize {
        let Some(block) = Self::block(size, align) else { return 0 };
        let list = &mut self.free[block.trailing_zeros() as usize];
        if *list != 0 {
            let at = *list;
            *list = unsafe { *(at as *const usize) };
            return at;
        }
        let step = block.min(MAX_ALIGN);
        let place = |cur: usize| {
            let at = cur.checked_next_multiple_of(step)?;
            Some((at, at.checked_add(block)?))
        };
        let Some((mut at, mut next)) = place(self.cur) else { return 0 };
        if self.end == 0 || next > self.end {
            // Pages are aligned past MAX_ALIGN, so this is enough wherever they land.
            let short = if self.end == 0 { block } else { next - self.end };
            let mut pages = short.div_ceil(PAGE);
            // Something else may have grown the memory: then the new pages do not follow
            // ours and the block must fit in them alone.
            pages = pages.max(block.div_ceil(PAGE));
            let Some(start) = grow(pages) else { return 0 };
            if start != self.end { self.cur = start; }
            self.end = start + pages * PAGE;
            let Some(p) = place(self.cur) else { return 0 };
            (at, next) = p;
            if next > self.end { return 0; }
        }
        self.cur = next;
        at
    }

    /// Takes back a block.
    ///
    /// # Safety
    /// `at` came from [`Heap::alloc`] with this `size` and `align`, and is no longer used.
    pub unsafe fn free(&mut self, at: usize, size: usize, align: usize) {
        let Some(block) = Self::block(size, align) else { return };
        let list = &mut self.free[block.trailing_zeros() as usize];
        unsafe { *(at as *mut usize) = *list };
        *list = at;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    /// Page-aligned host memory that `grow` hands out in order.
    struct Memory { _raw: Vec<u8>, next: usize, end: usize, grown: usize }
    impl Memory {
        fn new(pages: usize) -> Self {
            let raw = vec![0u8; (pages + 1) * PAGE];
            let next = (raw.as_ptr() as usize).next_multiple_of(PAGE);
            Memory { _raw: raw, next, end: next + pages * PAGE, grown: 0 }
        }
        fn grow(&mut self, pages: usize) -> Option<usize> {
            let at = self.next;
            if at + pages * PAGE > self.end { return None; }
            self.next += pages * PAGE;
            self.grown += pages;
            Some(at)
        }
    }

    #[test]
    fn freed_memory_is_used_again() {
        let (mut m, mut h) = (Memory::new(4), Heap::new());
        for i in 0..10_000usize {
            let sizes = [i % 700 + 1, 4096, 24];
            let at = sizes.map(|s| unsafe { h.alloc(s, 8, |p| m.grow(p)) });
            assert!(at.iter().all(|a| *a != 0), "out of memory in round {i}");
            // Not in reverse order: a heap that only takes back its last block would leak.
            for (a, s) in at.into_iter().zip(sizes) { unsafe { h.free(a, s, 8) }; }
        }
        assert_eq!(m.grown, 1);
    }

    #[test]
    fn blocks_are_aligned_and_never_overlap() {
        let (mut m, mut h) = (Memory::new(64), Heap::new());
        let mut live: Vec<(usize, usize, usize)> = Vec::new();
        let mut n = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..5_000 {
            n ^= n << 13; n ^= n >> 7; n ^= n << 17;
            if n % 5 < 2 && !live.is_empty() {
                let (a, s, al) = live.swap_remove(n as usize % live.len());
                unsafe { h.free(a, s, al) };
                continue;
            }
            let (size, align) = ((n >> 8) as usize % 3000, 1usize << ((n >> 40) % 13));
            let at = unsafe { h.alloc(size, align, |p| m.grow(p)) };
            if at == 0 { continue; }
            assert_eq!(at % align, 0);
            for (b, s, _) in &live { assert!(at + size <= *b || b + s <= at); }
            // Scribble over it: a free list link kept in live memory would break.
            unsafe { core::ptr::write_bytes(at as *mut u8, 0xA5, size) };
            live.push((at, size, align));
        }
        assert!(live.len() > 100);
    }

    #[test]
    fn pages_that_do_not_follow_are_not_run_across() {
        let (mut m, mut h) = (Memory::new(8), Heap::new());
        let a = unsafe { h.alloc(40_000, 8, |p| m.grow(p)) };
        let theirs = m.grow(1).unwrap();
        let b = unsafe { h.alloc(40_000, 8, |p| m.grow(p)) };
        assert!(a != 0 && b >= theirs + PAGE);
    }

    #[test]
    fn impossible_requests_fail() {
        let (mut m, mut h) = (Memory::new(1), Heap::new());
        for (size, align) in [(usize::MAX, 8), (usize::MAX / 2, 8), (8, 8192), (3 * PAGE, 8)] {
            assert_eq!(unsafe { h.alloc(size, align, |p| m.grow(p)) }, 0);
        }
        assert_ne!(unsafe { h.alloc(100, 8, |p| m.grow(p)) }, 0);
    }
}
