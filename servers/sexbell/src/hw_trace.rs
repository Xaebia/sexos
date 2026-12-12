// SPDX-License-Identifier: GPL-3.0-only
//! Hardware trace of the Intel HDA bring-up (docs/sdk/HARDWARE_REPLAY.md): every
//! controller register access and every codec answer read from the RIRB, from
//! `Hda::open` to its result, goes out as `[trace.hda]` record lines once per
//! boot, so `fuzz/drivers/tests/hw_replay_hda.rs` can play what the x17's
//! controller and Realtek codec answered back to hda.rs on every PR.
use core::cell::RefCell;
use harness::trace::{Event, LineBatcher, Tap, TraceSink};

const BUDGET: u32 = 20_000;

pub struct Serial;
impl harness::record::Sink for Serial {
    fn line(&mut self, line: &str) { sex_pdx::serial_record!("{}", line); }
}

pub struct Wire(Option<LineBatcher<'static, Serial>>);
impl TraceSink for Wire {
    fn event(&mut self, e: &Event) { if let Some(b) = self.0.as_mut() { b.event(e) } }
}

static mut HDA: RefCell<Wire> = RefCell::new(Wire(None));
static mut DONE: bool = false;

fn cell() -> &'static RefCell<Wire> {
    // SAFETY: Bell opens the controller on its main thread only.
    unsafe { &*core::ptr::addr_of!(HDA) }
}

pub fn on() -> bool { cell().try_borrow().is_ok_and(|w| w.0.is_some()) }
pub fn tap() -> Tap<'static, Wire> { Tap::new(cell()) }
/// Starts the boot's one recording (a later open, after a restart, is not recorded).
pub fn start() {
    // SAFETY: as in `cell`.
    let done = unsafe { &mut *core::ptr::addr_of_mut!(DONE) };
    if *done { return; }
    *done = true;
    if let Ok(mut w) = cell().try_borrow_mut() { w.0 = Some(LineBatcher::new(Serial, "trace.hda", BUDGET)); }
}
pub fn finish() {
    if let Ok(mut w) = cell().try_borrow_mut() { if let Some(mut b) = w.0.take() { b.finish(); } }
}
#[inline]
pub fn read(off: u32, val: u32) -> u32 { if on() { tap().read(off, val) } else { val } }
#[inline]
pub fn write(off: u32, val: u32) { if on() { tap().write(off, val) } }
#[inline]
pub fn dma(off: u64, bytes: &[u8]) { if on() { tap().dma(off, bytes) } }
