// SPDX-License-Identifier: GPL-3.0-only
//! Hardware trace of one Wi-Fi bring-up (docs/sdk/HARDWARE_REPLAY.md).
//!
//! Spindle `wifi trace on` restarts the chip with this armed: every register
//! access, every DMA read and each step of the bring-up, from the restart to
//! ALIVE (or the failure), go out as `[trace.wifi]` record lines. Tether carries
//! them to the Mac, `scripts/replay/extract.py` files them, and
//! `crates/sex-wifi/tests/hw_replay.rs` plays them back on every PR. One
//! bring-up per arming, at most `BUDGET` events, then it switches itself off.
use core::cell::RefCell;
use harness::trace::{Event, LineBatcher, Tap, TraceSink};

/// Events in one recording: a bring-up to ALIVE is a few thousand.
const BUDGET: u32 = 12_000;

pub struct Serial;
impl harness::record::Sink for Serial {
    fn line(&mut self, line: &str) { sex_pdx::serial_record!("{}", line); }
}

pub struct Wire(Option<LineBatcher<'static, Serial>>);
impl TraceSink for Wire {
    fn event(&mut self, e: &Event) { if let Some(b) = self.0.as_mut() { b.event(e) } }
}

static mut WIFI: RefCell<Wire> = RefCell::new(Wire(None));

fn cell() -> &'static RefCell<Wire> {
    // SAFETY: sexnet runs its Wi-Fi on one thread; the cell is only reached here.
    unsafe { &*core::ptr::addr_of!(WIFI) }
}

/// Whether a recording is running.
pub fn on() -> bool { cell().try_borrow().map_or(true, |w| w.0.is_some()) }

/// The recording end, for the Wi-Fi glue.
pub fn tap() -> Tap<'static, Wire> { Tap::new(cell()) }

/// Starts a recording (ends one still running first).
pub fn start() {
    finish();
    if let Ok(mut w) = cell().try_borrow_mut() { w.0 = Some(LineBatcher::new(Serial, "trace.wifi", BUDGET)); }
}

/// Sends what is left and the closing line.
pub fn finish() {
    if let Ok(mut w) = cell().try_borrow_mut() {
        if let Some(mut b) = w.0.take() { b.finish(); }
    }
}

/// A register read, passed through.
#[inline]
pub fn read(off: u32, val: u32) -> u32 { if on() { tap().read(off, val) } else { val } }
#[inline]
pub fn write(off: u32, val: u32) { if on() { tap().write(off, val) } }
#[inline]
pub fn dma(off: u64, bytes: &[u8]) { if on() { tap().dma(off, bytes) } }
