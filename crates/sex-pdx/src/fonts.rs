// SPDX-License-Identifier: GPL-3.0-only
//! The system font pack: every face of the UI (Geist and the Noto faces of every
//! script SexOS speaks) in one `SXFP` file (`sex_font::shared_pool`), loaded beside
//! the kernel at boot and mapped read-only into Display, the Shell and every program
//! row. One copy in memory serves the whole system; a program parses a face only when
//! it first draws a character of that script (`sex_font::stack`).
//!
//! The kernel never looks inside the pack: `sex_font` checks its header and directory.

/// The boot module's file name (`MODULE_PATH=boot:///fonts.pack` in limine.cfg).
pub const MODULE: &str = "fonts.pack";
/// The capability slot that holds the read-only view, in every domain that has one.
/// Capability slots run 1..=1024 (the kernel drops a grant to any other number).
pub const SLOT: u64 = 1019;
const _: () = assert!(SLOT >= 1 && SLOT <= 1024, "capability slots are 1..=1024");
/// Region id of the view.
pub const REGION_ID: u32 = 0x6200;

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Process-local cached VA and byte length of the boot-mapped font pack (`SLOT 1019`),
/// eliminating repeated `memory_region_info` + `memory_region_view` syscalls after first map.
static PACK_VA: AtomicUsize = AtomicUsize::new(0);
static PACK_LEN: AtomicU64 = AtomicU64::new(0);

/// The pack's bytes, if this domain was given the pack.
pub fn pack() -> Option<&'static [u8]> {
    let cached_va = PACK_VA.load(Ordering::Acquire);
    let cached_len = PACK_LEN.load(Ordering::Acquire) as usize;
    if cached_va != 0 && cached_len != 0 {
        return Some(unsafe { core::slice::from_raw_parts(cached_va as *const u8, cached_len) });
    }
    use crate::memory_region::{QUERY_VIEW, READ};
    let info = crate::memory_region_info(SLOT).ok()?;
    let view = crate::memory_region_view(SLOT, 0, info.length, QUERY_VIEW | READ).ok()?;
    if view.virtual_address == 0 || view.length == 0 { return None; }
    // The view is read-only and lives as long as the domain: it is granted at boot and
    // never taken back.
    let va = view.virtual_address as usize;
    let len = view.length;
    PACK_LEN.store(len, Ordering::Release);
    PACK_VA.store(va, Ordering::Release);
    Some(unsafe { core::slice::from_raw_parts(va as *const u8, len as usize) })
}
