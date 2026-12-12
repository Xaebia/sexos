// SPDX-License-Identifier: GPL-3.0-only
//! Hardware trace of the Intel display readout at boot
//! (docs/sdk/HARDWARE_REPLAY.md): every register access from the first pipe
//! readout to the panel's EDID goes out as `[trace.intel_display]` record
//! lines, so `crates/sex-gpu-intel/tests/hw_replay.rs` can play what the GPU
//! answered back to the readout code on every PR. A few hundred reads, once per
//! boot; the refresh measurement (a spin on the frame counter) is left out.
use core::cell::RefCell;
use harness::trace::{Event, LineBatcher, Tap, TraceSink};

const BUDGET: u32 = 8_000;

pub struct Serial;
impl harness::record::Sink for Serial {
    fn line(&mut self, line: &str) { sex_pdx::serial_record!("{}", line); }
}

pub struct Wire { b: Option<LineBatcher<'static, Serial>>, paused: bool }
impl TraceSink for Wire {
    fn event(&mut self, e: &Event) { if !self.paused { if let Some(b) = self.b.as_mut() { b.event(e) } } }
}

static mut INTEL: RefCell<Wire> = RefCell::new(Wire { b: None, paused: false });

fn cell() -> &'static RefCell<Wire> {
    // SAFETY: the boot readout runs on Display's main thread only.
    unsafe { &*core::ptr::addr_of!(INTEL) }
}

pub fn on() -> bool { cell().try_borrow().is_ok_and(|w| w.b.is_some() && !w.paused) }
pub fn tap() -> Tap<'static, Wire> { Tap::new(cell()) }
pub fn start() {
    if let Ok(mut w) = cell().try_borrow_mut() { w.b = Some(LineBatcher::new(Serial, "trace.intel_display", BUDGET)); w.paused = false; }
}
pub fn pause(p: bool) { if let Ok(mut w) = cell().try_borrow_mut() { w.paused = p; } }
pub fn finish() {
    if let Ok(mut w) = cell().try_borrow_mut() { if let Some(mut b) = w.b.take() { b.finish(); } }
}
#[inline]
pub fn read(off: u32, val: u32) -> u32 { if on() { tap().read(off, val) } else { val } }
#[inline]
pub fn write(off: u32, val: u32) { if on() { tap().write(off, val) } }
