// SPDX-License-Identifier: GPL-3.0-only
//! The bridge on a Crossdress cell: guest memory is the cell's, and memory the driver
//! maps for the program (vkMapMemory) is lent into the cell (`Cell::lend`).
//!
//! In a program that runs a Windows process, `Host::callback` hands callback
//! `process::VULKAN_CALLBACK` to the bridge:
//!
//! ```ignore
//! fn callback(&mut self, n: u32, args: [u64; 4], cell: &mut Cell) -> u64 {
//!     if n == VULKAN_CALLBACK { return self.bridge.call(&mut CellMem(cell), &mut self.vulkan, args[0], args[1]); }
//!     0
//! }
//! ```
//!
//! After such a call the program must give the VM every new entry of `cell.lent()`
//! before the guest runs again (on SexOS `sex_pdx::vm::lend` at `Lent::gpa`).
use crate::GuestMem;
use sex_crossdress::cell::{Cell, PAGE};

pub struct CellMem<'a>(pub &'a mut Cell);

impl CellMem<'_> {
    /// The host address of guest address `va` when all of `va..va+len` is lent memory.
    fn lent(&self, va: u64, len: u64, write: bool) -> Option<u64> {
        self.0.lent().iter().find(|l| va >= l.va && va.checked_add(len).is_some_and(|e| e <= l.va + l.pages * PAGE) && (l.write || !write)).map(|l| l.host + (va - l.va))
    }
}

impl GuestMem for CellMem<'_> {
    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        if self.0.read_user(va, out).is_some() { return true; }
        // A pointer into memory the driver mapped for the program (data for a buffer
        // update read out of another mapped buffer): the host has that memory itself.
        match self.lent(va, out.len() as u64, false) {
            Some(host) => { unsafe { core::ptr::copy_nonoverlapping(host as *const u8, out.as_mut_ptr(), out.len()); } true }
            None => false,
        }
    }
    fn write(&mut self, va: u64, data: &[u8]) -> bool {
        if self.0.write_user(va, data).is_some() { return true; }
        match self.lent(va, data.len() as u64, true) {
            Some(host) => { unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), host as *mut u8, data.len()); } true }
            None => false,
        }
    }
    fn expose(&mut self, host: *mut u8, len: u64) -> Option<u64> {
        // Whole pages are lent: what shares the first and last page with the mapping
        // (the driver's own memory of the same allocation) becomes visible to the program.
        let base = host as u64 & !(PAGE - 1);
        let pages = (host as u64 + len).checked_sub(base)?.div_ceil(PAGE);
        self.0.lend(base, pages, true).ok().map(|va| va + (host as u64 - base))
    }
    fn conceal(&mut self, va: u64) { self.0.unlend(va & !(PAGE - 1)); }
}
