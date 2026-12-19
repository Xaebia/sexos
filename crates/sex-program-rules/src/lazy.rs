// SPDX-License-Identifier: GPL-3.0-only
//! Where a program run's first-touch memory may be, as pure arithmetic. A run's window
//! holds, from the bottom, its image and the heap `grow` gave it, and from the top its
//! stack, the stack's guard page, and under that the pages it reserved
//! (`sex_pdx::program_memory::reserve`). Reserved pages get a frame on first touch and
//! may give it back (`decommit`). The kernel keeps the page tables and frames and asks
//! here for every number. Host test: `tests/program_lazy_rules.rs`.

pub const INVALID: u64 = 1;
pub const FULL: u64 = 6;
/// The calls, in the top byte of the first argument (`sex_pdx::program_memory`).
pub const RESERVE: u64 = 1;
pub const DECOMMIT: u64 = 2;
const PAGE: u64 = 4096;

/// One run's window, in pages except `top` (the address just past it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    pub top: u64,
    /// Pages in the whole window.
    pub window: usize,
    /// Image and heap pages at the bottom.
    pub used: usize,
    /// The stack's pages at the top; one guard page lies under them.
    pub stack: usize,
    /// Pages reserved so far, under the guard page.
    pub lazy: usize,
}
impl Room {
    pub const fn of(top: u64, window: usize, used: usize, stack: usize, lazy: usize) -> Self {
        Self { top, window, used, stack, lazy }
    }
    /// The lowest reserved address when `lazy` pages are reserved.
    pub const fn base(&self, lazy: usize) -> u64 {
        self.top - (self.stack + 1 + lazy) as u64 * PAGE
    }
    /// RESERVE: the new count of reserved pages. The heap and the reserved pages never
    /// meet: what is left between them is the room both grow into.
    pub fn reserve(&self, pages: u64) -> Result<usize, u64> {
        let pages = usize::try_from(pages).map_err(|_| INVALID)?;
        if pages == 0 { return Err(INVALID); }
        let lazy = self.lazy.checked_add(pages).ok_or(FULL)?;
        let all = self.used.checked_add(self.stack + 1).and_then(|n| n.checked_add(lazy)).ok_or(FULL)?;
        if all > self.window { return Err(FULL); }
        Ok(lazy)
    }
    /// DECOMMIT: `[low, high)` when the whole range is reserved pages.
    pub fn span(&self, va: u64, pages: u64) -> Result<(u64, u64), u64> {
        let high = pages.checked_mul(PAGE).and_then(|bytes| va.checked_add(bytes)).ok_or(INVALID)?;
        if va % PAGE != 0 || pages == 0 || va < self.base(self.lazy) || high > self.base(0) { return Err(INVALID); }
        Ok((va, high))
    }
    /// A touch at `va`: `Some(true)` a stack or reserved page that may get a frame,
    /// `Some(false)` the stack's guard page (an overflow), `None` neither.
    pub fn touch(&self, va: u64) -> Option<bool> {
        let va = va & !(PAGE - 1);
        if va == self.base(0) { return Some(false); }
        (va >= self.base(self.lazy) && va < self.top).then_some(true)
    }
}

/// DECOMMIT's order over the run's touched pages: every leaf in `[low, high)` is cleared,
/// then `flush` runs once (if any was), and only then is each page's leaf value handed to
/// `give` and the page forgotten. No frame is reusable while a core could still reach it.
pub fn decommit(pages: &mut alloc::vec::Vec<crate::app_resource_state::PrivatePage>, (low, high): (u64, u64),
    mut clear: impl FnMut(u64), flush: impl FnOnce(), mut give: impl FnMut(u64)) -> usize {
    let hit = |va: u64| va >= low && va < high;
    let before = pages.len();
    for page in pages.iter().filter(|p| hit(p.va)) { clear(page.leaf); }
    if pages.iter().any(|p| hit(p.va)) { flush(); }
    pages.retain(|p| !hit(p.va) || { give(p.expected); false });
    before - pages.len()
}
