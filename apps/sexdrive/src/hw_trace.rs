// SPDX-License-Identifier: GPL-3.0-only
//! Hardware trace of the NVMe bring-up (docs/sdk/HARDWARE_REPLAY.md).
//!
//! Recorded once per boot, from the BAR mapping to the I/O queues: every
//! controller register access (64-bit registers as two 32-bit halves, low
//! first), CSTS poll loops as one `R` event, and the parts of Identify
//! Controller / Identify Namespace this driver reads, as `d` events at the
//! page's bus address. The drive's serial number and namespace ids are zeroed
//! before they are sent. Tether carries the `[trace.nvme]` lines to the Mac,
//! `scripts/replay/extract.py` files them, and
//! `fuzz/drivers/tests/hw_replay_nvme.rs` plays them back on every PR.
use core::cell::RefCell;
use harness::trace::{Event, LineBatcher, Tap, TraceSink};

/// Events in one recording: a bring-up is a few hundred.
const BUDGET: u32 = 4_000;

pub struct Serial;
impl harness::record::Sink for Serial {
    fn line(&mut self, line: &str) { sex_pdx::serial_record!("{}", line); }
}

pub struct Wire(Option<LineBatcher<'static, Serial>>);
impl TraceSink for Wire {
    fn event(&mut self, e: &Event) { if let Some(b) = self.0.as_mut() { b.event(e) } }
}

static mut NVME: RefCell<Wire> = RefCell::new(Wire(None));

fn cell() -> &'static RefCell<Wire> {
    // SAFETY: sexdrive brings the controller up on one thread; the cell is only reached here.
    unsafe { &*core::ptr::addr_of!(NVME) }
}

fn on() -> bool { cell().try_borrow().map_or(false, |w| w.0.is_some()) }
fn tap() -> Tap<'static, Wire> { Tap::new(cell()) }

/// One recording; dropping it sends what is left and the closing line, so
/// every early return of the bring-up still ends the trace.
pub struct Session;
impl Session {
    pub fn start(bar_bytes: u64) -> Session {
        if let Ok(mut w) = cell().try_borrow_mut() { w.0 = Some(LineBatcher::new(Serial, "trace.nvme", BUDGET)); }
        if let Some(l) = sex_pdx::device::at_slot(crate::SLOT_NVME_HOST) {
            tap().meta_hex("dev", ((l.vendor as u64) << 16) | l.device as u64);
        }
        tap().meta_hex("bar", bar_bytes);
        Session
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Ok(mut w) = cell().try_borrow_mut() {
            if let Some(mut b) = w.0.take() { b.finish(); }
        }
    }
}

#[inline]
pub fn rd32(base: u64, off: u64) -> u32 {
    let v = unsafe { core::ptr::read_volatile((base + off) as *const u32) };
    if on() { tap().read(off as u32, v) } else { v }
}
#[inline]
pub fn rd64(base: u64, off: u64) -> u64 {
    let v = unsafe { core::ptr::read_volatile((base + off) as *const u64) };
    if on() { tap().read(off as u32, v as u32); tap().read(off as u32 + 4, (v >> 32) as u32); }
    v
}
#[inline]
pub fn wr32(base: u64, off: u64, v: u32) {
    unsafe { core::ptr::write_volatile((base + off) as *mut u32, v) };
    if on() { tap().write(off as u32, v) }
}
#[inline]
pub fn wr64(base: u64, off: u64, v: u64) {
    unsafe { core::ptr::write_volatile((base + off) as *mut u64, v) };
    if on() { tap().write(off as u32, v as u32); tap().write(off as u32 + 4, (v >> 32) as u32); }
}

/// What the driver concluded, for the replay test to reach again.
pub fn fact(key: &str, value: &str) { if on() { tap().meta(key, value) } }
pub fn fact_hex(key: &str, value: u64) { if on() { tap().meta_hex(key, value) } }

/// A step of the bring-up.
pub fn mark(step: &str) { if on() { tap().mark(step) } }

/// A completion queue entry the driver took, at its bus address.
pub fn cqe(bus: u64, dw: [u32; 4]) {
    if !on() { return; }
    let mut b = [0u8; 16];
    for (i, d) in dw.iter().enumerate() { b[4 * i..4 * i + 4].copy_from_slice(&d.to_le_bytes()); }
    tap().dma(bus, &b);
}

/// Identify Controller bytes the driver reads: the head (ids, MDTS, NN,
/// RTD3E, NPSS, APSTA) and the power state table; serial number zeroed.
pub fn identify_controller(bus: u64, page: &[u8]) {
    if !on() || page.len() < 4096 { return; }
    let mut head = [0u8; 528];
    head.copy_from_slice(&page[..528]);
    head[4..24].fill(0);
    tap().dma(bus, &head);
    let npss = page[263] as usize;
    let psd = 2048 + 32 * (npss.min(31) + 1);
    tap().dma(bus + 2048, &page[2048..psd]);
}

/// Identify Namespace bytes the driver reads (size, format, all 64 LBA
/// formats); NGUID / EUI64 zeroed.
pub fn identify_namespace(bus: u64, page: &[u8]) {
    if !on() || page.len() < 384 { return; }
    let mut head = [0u8; 384];
    head.copy_from_slice(&page[..384]);
    head[104..128].fill(0);
    tap().dma(bus, &head);
}
