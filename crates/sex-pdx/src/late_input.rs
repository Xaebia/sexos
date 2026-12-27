// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The late-input page: the newest mouse state of the program under the pointer, in
//! memory, so a frame can take it after it was queued.
//!
//! One BOOT page per program row. Shell writes it, the row's program only reads it.
//! Shell puts nothing there that it does not also tell the same program with pointer
//! messages, except the unscaled motion counts, which go on at the screen's edge.
//!
//! A sample is 32 bytes in a ring of [`SAMPLES`]; `head` counts the samples written.
//! Shell writes a sample and then `head`, so the newest is always whole. A reader (CPU or
//! GPU) takes `head`, copies the sample, and checks that its `seq` is that head and that
//! `head` has not gone nearly round the ring meanwhile. Counts are running sums that wrap:
//! a reader subtracts the sums it started from. They last as long as the program's run, also
//! when Shell starts again. C twin: ports/mesa/winsys/sexos_nvk_late.h.
use core::sync::atomic::{fence, AtomicU32, Ordering};

pub const MAGIC: u32 = 0x4554_414C; // "LATE"
pub const VERSION: u32 = 1;
pub const PAGE: u64 = 4096;
pub const SAMPLES: usize = 64;
/// First sample's offset in the page; the header is one cache line.
pub const SAMPLES_AT: usize = 64;
/// The program's read-only page.
pub const CLIENT_SLOT: u64 = 268;
/// Shell's writable view of every row's page, one after the other.
pub const SHELL_SLOT: u64 = 898;
pub const REGION_ID: u32 = 0x4900;
/// Program rows, so pages, in Shell's region.
pub const ROWS: usize = crate::program_pool::ROWS;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    /// `head` once this sample is the newest (1 for the first ever).
    pub seq: u32,
    /// Buttons held: bit 0 left, 1 right, 2 middle, as `app_pointer`.
    pub buttons: u32,
    /// Mouse counts, summed: right and down are positive.
    pub dx: i32,
    pub dy: i32,
    /// Wheel steps, summed; positive is up.
    pub wheel: i32,
    /// Pointer in the window's pixel area: x in the low half, y in the high half.
    pub at: u32,
    /// Time stamp counter when Shell took the event.
    pub tsc: u64,
}

/// Aligned, so also sized, to the page it fills: Shell's pages lie one after the other.
#[repr(C, align(4096))]
pub struct Page {
    pub magic: u32,
    pub version: u32,
    pub head: AtomicU32,
    pub reserved: u32,
    /// The program run (task) the samples belong to.
    pub run: u64,
    pub reserved2: [u64; 5],
    pub samples: [Sample; SAMPLES],
}
const _: () = assert!(core::mem::size_of::<Sample>() == 32 && core::mem::offset_of!(Page, samples) == SAMPLES_AT
    && core::mem::size_of::<Page>() == PAGE as usize);

pub const fn at(x: i16, y: i16) -> u32 { x as u16 as u32 | (y as u16 as u32) << 16 }

/// The newest whole sample, or None when nothing was written yet.
///
/// # Safety
/// `page` is a live view of a late-input page.
pub unsafe fn newest(page: *const Page) -> Option<Sample> {
    for _ in 0..4 {
        let head = (*page).head.load(Ordering::Acquire);
        if head == 0 { return None; }
        let sample = core::ptr::read_volatile(core::ptr::addr_of!((*page).samples[slot(head)]));
        fence(Ordering::Acquire);
        // Whole unless the writer went nearly round the ring meanwhile.
        let passed = (*page).head.load(Ordering::Relaxed).wrapping_sub(head);
        if sample.seq == head && passed < SAMPLES as u32 - 1 { return Some(sample); }
    }
    None
}
/// Where the sample with sequence number `seq` lives.
pub const fn slot(seq: u32) -> usize { seq.wrapping_sub(1) as usize % SAMPLES }

/// Shell's side: makes the page `run`'s, empty if it was another run's, so a program
/// never reads what its row's last program was told. Run 0 only empties it.
///
/// # Safety
/// `page` is a live writable view, and only this caller writes it.
pub unsafe fn own(page: *mut Page, run: u64) {
    if (*page).magic == MAGIC && (*page).run == run { return; }
    (*page).head.store(0, Ordering::Release);
    for i in 0..SAMPLES { core::ptr::write_volatile(core::ptr::addr_of_mut!((*page).samples[i]), Sample::default()); }
    (*page).version = VERSION;
    (*page).run = run;
    (*page).magic = MAGIC;
}

/// Shell's side: adds one event to a row's page. `sums` is what to add to the running
/// counts (dx, dy, wheel).
///
/// # Safety
/// As [`own`], which the caller has called for this run.
pub unsafe fn write(page: *mut Page, sums: (i32, i32, i32), buttons: u32, at: u32, tsc: u64) {
    let head = (*page).head.load(Ordering::Relaxed);
    let old = if head == 0 { Sample::default() } else { (*page).samples[slot(head)] };
    // 0 means "nothing yet", so the count steps over it when it wraps.
    let seq = match head.wrapping_add(1) { 0 => 1, n => n };
    let new = Sample { seq, buttons, dx: old.dx.wrapping_add(sums.0), dy: old.dy.wrapping_add(sums.1),
        wheel: old.wheel.wrapping_add(sums.2), at, tsc };
    core::ptr::write_volatile(core::ptr::addr_of_mut!((*page).samples[slot(seq)]), new);
    (*page).head.store(seq, Ordering::Release);
}

/// The caller's own page, for a program row.
#[cfg(target_arch = "x86_64")]
pub fn client() -> Result<*const Page, u64> {
    use crate::memory_region::{QUERY_VIEW, READ};
    Ok(crate::memory_region_view(CLIENT_SLOT, 0, PAGE, QUERY_VIEW | READ)?.virtual_address as *const Page)
}
/// Shell's view: the pages of all [`ROWS`] program rows, in `program_pool` order.
#[cfg(target_arch = "x86_64")]
pub fn shell() -> Result<*mut Page, u64> {
    use crate::memory_region::{QUERY_VIEW, READ, WRITE};
    Ok(crate::memory_region_view(SHELL_SLOT, 0, PAGE * ROWS as u64, QUERY_VIEW | READ | WRITE)?.virtual_address as *mut Page)
}
