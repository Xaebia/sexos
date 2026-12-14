// SPDX-License-Identifier: GPL-3.0-only
//! Which of the launcher's programs this machine has (`sex_pdx::config::PRESENT`).
//!
//! The answer is worked out once after each program start, from the store's directory
//! as that start read it (kept in memory), and then kept. The disk is touched only for
//! names the directory lacks, so a machine with every program pays nothing, and never
//! before a first program start: Files keeps one unsent reply per caller, and a slow
//! answer at start-up could push out the answer to a program start.
use sex_pdx::{program_store as store, spotlight as launcher};

/// Launcher entries whose program is nowhere, a bit each; None until a program start.
static mut ABSENT: Option<u64> = None;

/// `program_store::starts()` when the answer was last worked out.
static mut SEEN: u32 = 0;

/// A program counts as here when the store's directory (as the last start read it),
/// `/bin` or mounted media has it, the places a start looks. When not one launcher
/// program is anywhere, nothing is called absent.
fn refresh() {
    let directory = crate::program_store::held_directory();
    let (mut mask, mut any) = (0u64, false);
    for index in 0..launcher::CATALOG_LEN {
        let Some(name) = launcher::needed_program(index) else { continue };
        let here = store::pack_name(name.as_bytes()).is_some_and(|packed| directory.is_some_and(|d| store::find(d, packed).is_some()))
            || crate::fs_service::has_program(name.as_bytes());
        if here { any = true; } else { mask |= 1 << index; }
    }
    let mask = if any { mask } else { 0 };
    if unsafe { core::ptr::replace(core::ptr::addr_of_mut!(ABSENT), Some(mask)) } != Some(mask) {
        sex_pdx::serial_record!("[files.launcher.present] absent={:#x}", mask);
    }
}

/// Which of 32 launcher entries (`chunk` 0: the first 32, 1: the next) are programs this
/// machine cannot start; nothing before the first program start.
pub fn absent(chunk: usize) -> u32 {
    let starts = crate::program_store::starts();
    if unsafe { core::ptr::replace(core::ptr::addr_of_mut!(SEEN), starts) } != starts { refresh(); }
    (unsafe { ABSENT }.unwrap_or(0) >> (chunk * launcher::PRESENT_CHUNK)) as u32
}
