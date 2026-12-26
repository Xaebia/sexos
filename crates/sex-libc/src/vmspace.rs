// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Address space for anonymous `mmap`: first-touch memory from the kernel's RESERVE call
//! (sex_pdx::program_memory), handed out by this allocator.
//!
//! The kernel reserves downward from under the stack's guard page, each call ending where
//! the one before began, and gives a page a zeroed frame on first touch. It never takes a
//! reservation back during a run; DECOMMIT returns a range's frames and leaves it reading
//! zero. So this space only ever grows down, and `munmap` (or `madvise(DONTNEED)`) is
//! DECOMMIT plus putting the range back on the free list here. A mapping costs address
//! space, not memory, until it is touched.
//!
//! Pure bookkeeping: the kernel calls come in as closures, so host tests drive it.

use alloc::vec::Vec;

pub const PAGE: usize = 4096;
/// Address space asked of the kernel at a time (more when one mapping needs more).
pub const CHUNK: usize = 64 << 20;

#[derive(Default)]
pub struct Space {
    /// Lowest reserved address; `hi` is one past the highest. Empty while `lo == hi`.
    pub lo: usize,
    pub hi: usize,
    /// Free ranges `(start, len)`, sorted by start, never touching each other.
    pub free: Vec<(usize, usize)>,
}

impl Space {
    pub const fn new() -> Space { Space { lo: 0, hi: 0, free: Vec::new() } }

    pub fn contains(&self, at: usize, len: usize) -> bool {
        self.lo < self.hi && at >= self.lo && at.checked_add(len).is_some_and(|e| e <= self.hi)
    }

    /// Puts `[at, at + len)` on the free list, joining its neighbours.
    fn release(&mut self, at: usize, len: usize) {
        if len == 0 { return; }
        let i = self.free.partition_point(|&(s, _)| s < at);
        let mut start = at;
        let mut end = at + len;
        let mut from = i;
        let mut to = i;
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 >= at {
            from = i - 1;
            start = self.free[i - 1].0;
            end = end.max(self.free[i - 1].0 + self.free[i - 1].1);
        }
        while to < self.free.len() && self.free[to].0 <= end {
            end = end.max(self.free[to].0 + self.free[to].1);
            to += 1;
        }
        self.free.splice(from..to, [(start, end - start)]);
    }

    /// Takes `[at, at + len)` off the free list, whatever part of it is there.
    fn take(&mut self, at: usize, len: usize) {
        let end = at + len;
        let mut out = Vec::with_capacity(self.free.len() + 1);
        for &(s, l) in &self.free {
            let e = s + l;
            if e <= at || s >= end { out.push((s, l)); continue; }
            if s < at { out.push((s, at - s)); }
            if e > end { out.push((end, e - end)); }
        }
        self.free = out;
    }

    /// Is all of `[at, at + len)` free?
    fn is_free(&self, at: usize, len: usize) -> bool {
        self.free.iter().any(|&(s, l)| s <= at && at + len <= s + l)
    }

    /// Asks the kernel for `bytes` more below `lo`. Ok when the space grew.
    fn grow(&mut self, bytes: usize, reserve: &mut dyn FnMut(usize) -> Result<usize, u64>) -> Result<(), u64> {
        let base = reserve(bytes / PAGE)?;
        if self.lo == self.hi {
            self.hi = base + bytes;
        } else if base + bytes != self.lo {
            // Not joined to what we hold (it always is today): keep the old part out of reach.
            self.free.clear();
            self.hi = base + bytes;
        }
        self.lo = base;
        self.release(base, bytes);
        Ok(())
    }

    /// Hands out `len` bytes (whole pages). A free `hint` range is used as asked, else
    /// the highest free range that fits (first-touch pages are zero only while untouched,
    /// so a reused range must have been decommitted, which `unmap` does).
    pub fn map(&mut self, hint: usize, len: usize, reserve: &mut dyn FnMut(usize) -> Result<usize, u64>) -> Result<usize, u64> {
        debug_assert!(len % PAGE == 0 && len > 0);
        if hint % PAGE == 0 && hint != 0 && self.contains(hint, len) && self.is_free(hint, len) {
            self.take(hint, len);
            return Ok(hint);
        }
        for _ in 0..2 {
            if let Some(&(s, l)) = self.free.iter().rev().find(|&&(_, l)| l >= len) {
                let at = s + l - len;
                self.take(at, len);
                return Ok(at);
            }
            // Ask for enough that the lowest free range (it may touch `lo`) plus the new part fits.
            let low_free = self.free.first().filter(|&&(s, _)| s == self.lo).map_or(0, |&(_, l)| l);
            let want = (len - low_free.min(len)).max(CHUNK);
            let want = want.div_ceil(PAGE) * PAGE;
            self.grow(want, reserve)?;
        }
        Err(6) // FULL
    }

    /// `MAP_FIXED`: the range must lie inside the space. Whatever was there goes (its
    /// frames are given back, so it reads zero) and the range becomes a mapping.
    pub fn map_fixed(&mut self, at: usize, len: usize, decommit: &mut dyn FnMut(usize, usize) -> Result<(), u64>) -> Result<usize, u64> {
        if at % PAGE != 0 || !self.contains(at, len) { return Err(1); }
        decommit(at, len / PAGE)?;
        self.take(at, len);
        Ok(at)
    }

    /// `munmap` of any part of the space: frames back, range free again.
    pub fn unmap(&mut self, at: usize, len: usize, decommit: &mut dyn FnMut(usize, usize) -> Result<(), u64>) -> Result<(), u64> {
        if at % PAGE != 0 || !self.contains(at, len) { return Err(1); }
        decommit(at, len / PAGE)?;
        self.take(at, len); // a range already free stays counted once
        self.release(at, len);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake kernel: reserves downward from `top`, records decommits.
    struct Kernel { next: usize, floor: usize, decommits: Vec<(usize, usize)> }
    impl Kernel {
        fn new() -> Kernel { Kernel { next: 0x7000_0000_0000, floor: 0x6000_0000_0000, decommits: Vec::new() } }
        fn reserve(&mut self, pages: usize) -> Result<usize, u64> {
            let b = self.next - pages * PAGE;
            if b < self.floor { return Err(6); }
            self.next = b;
            Ok(b)
        }
    }

    #[test]
    fn maps_reuse_and_join() {
        let mut k = Kernel::new();
        let mut s = Space::new();
        let a = s.map(0, 3 * PAGE, &mut |p| k.reserve(p)).unwrap();
        assert_eq!(s.hi - s.lo, CHUNK);
        assert_eq!(a + 3 * PAGE, s.hi, "highest first");
        let b = s.map(0, PAGE, &mut |p| k.reserve(p)).unwrap();
        assert_eq!(b + PAGE, a);
        // Partial unmap of the middle page of `a`.
        let mut dec = Vec::new();
        s.unmap(a + PAGE, PAGE, &mut |v, n| { dec.push((v, n)); Ok(()) }).unwrap();
        assert_eq!(dec, [(a + PAGE, 1)]);
        let c = s.map(0, PAGE, &mut |p| k.reserve(p)).unwrap();
        assert_eq!(c, a + PAGE, "the hole is the highest fit");
        // Unmap everything: one free range, the whole space.
        s.unmap(b, 4 * PAGE, &mut |_, _| Ok(())).unwrap();
        assert_eq!(s.free, [(s.lo, s.hi - s.lo)]);
        k.decommits.clear();
    }

    #[test]
    fn big_mapping_grows_space_joined() {
        let mut k = Kernel::new();
        let mut s = Space::new();
        let small = s.map(0, PAGE, &mut |p| k.reserve(p)).unwrap();
        let big = s.map(0, CHUNK * 3, &mut |p| k.reserve(p)).unwrap();
        assert!(big + CHUNK * 3 <= small);
        assert_eq!(s.lo, big, "the new reservation joined the old free range");
        assert!(s.hi - s.lo <= CHUNK * 4 + PAGE);
    }

    #[test]
    fn hint_and_fixed() {
        let mut k = Kernel::new();
        let mut s = Space::new();
        let a = s.map(0, 8 * PAGE, &mut |p| k.reserve(p)).unwrap();
        s.unmap(a, 8 * PAGE, &mut |_, _| Ok(())).unwrap();
        let h = s.map(a + 2 * PAGE, 2 * PAGE, &mut |p| k.reserve(p)).unwrap();
        assert_eq!(h, a + 2 * PAGE);
        // MAP_FIXED over a mapped and a free page.
        let mut dec = Vec::new();
        let f = s.map_fixed(a + 3 * PAGE, 2 * PAGE, &mut |v, n| { dec.push((v, n)); Ok(()) }).unwrap();
        assert_eq!(f, a + 3 * PAGE);
        assert_eq!(dec, [(a + 3 * PAGE, 2)]);
        assert!(!s.is_free(a + 4 * PAGE, PAGE));
        assert!(s.map_fixed(s.lo - PAGE, PAGE, &mut |_, _| Ok(())).is_err(), "outside the space");
        assert!(s.unmap(a + 1, PAGE, &mut |_, _| Ok(())).is_err(), "unaligned");
    }

    #[test]
    fn full_is_reported() {
        let mut k = Kernel::new();
        k.floor = k.next - CHUNK;
        let mut s = Space::new();
        assert!(s.map(0, PAGE, &mut |p| k.reserve(p)).is_ok());
        assert_eq!(s.map(0, CHUNK, &mut |p| k.reserve(p)), Err(6));
    }
}
