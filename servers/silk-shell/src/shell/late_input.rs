// SPDX-License-Identifier: GPL-3.0-only
//! Shell's side of `sex_pdx::late_input`: the newest mouse state of a program, in a page
//! its frames can read after they were queued.
use crate::*;
use sex_pdx::late_input as late;

/// The last event's mouse counts before Shell's scaling, until the motion is told.
static mut RAW: (i32, i32) = (0, 0);
static mut PAGES: Option<Result<*mut late::Page, u64>> = None;

pub(crate) unsafe fn late_raw(dx: i32, dy: i32) { RAW = (dx, dy); }
pub(crate) unsafe fn late_take_raw() -> (i32, i32) { core::mem::replace(&mut *core::ptr::addr_of_mut!(RAW), (0, 0)) }

unsafe fn page_of(target: u32) -> Option<*mut late::Page> {
    let pages = *(*core::ptr::addr_of_mut!(PAGES)).get_or_insert_with(|| {
        let view = late::shell();
        sex_pdx::serial_record!("[shell.late_input] rows={} status={:#x}", late::ROWS, view.err().unwrap_or(0));
        view
    });
    let row = sex_pdx::program_pool::TARGETS.iter().position(|t| *t == target)?;
    Some(pages.ok()?.add(row))
}
/// Beside every pointer message to a program, and before it is queued: the same news.
pub(crate) unsafe fn late_note(p: &sex_pdx::clipboard::Participant, x: i16, y: i16, sums: (i32, i32, i32)) {
    let Some(page) = page_of(p.subject.pd) else { return };
    late::own(page, p.subject.task as u64);
    late::write(page, sums, (POINTER_BUTTONS & 7) as u32, late::at(x, y), core::arch::x86_64::_rdtsc());
}
/// A program's run ended: the next one in its row reads nothing of it.
pub(crate) unsafe fn late_retire(target: u32) {
    if let Some(page) = page_of(target) { late::own(page, 0); }
}
