// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! A link that never came up. Some drives fail link training at their full speed and
//! the port keeps trying: the slot looks empty, and firmware gave what is in it no
//! addresses. The port says so by itself: it has seen link training (Link Bandwidth
//! Management Status) and still has no active link.
//!
//! [`start`] holds such a port at 2.5 GT/s and trains again, without waiting, so BOOT does
//! other work meanwhile; [`finish`] waits for the link, then tries higher speeds one at a
//! time and goes back when one fails. [`place`] opens the port's memory window
//! and puts the device's memory BARs into it. The rule for spotting and restarting the
//! link is Linux's (drivers/pci/quirks.c `pcie_failed_link_retrain`, read only); trying
//! higher speeds again is ours.
use crate::{exists, pcie, pcie_has_v2, reg, update16, Bdf, Config};
use sex_hotplug::plan::{self, Bar, Node, Placed, Window};

const LNKCAP_REPORTS_ACTIVE: u32 = 1 << 20;
const LINK_OFF: u32 = 1 << 4;
const RETRAIN: u32 = 1 << 5;
// Link Status, as the upper half of the Link Control dword.
const TRAINING: u32 = 1 << 27;
const ACTIVE: u32 = 1 << 29;
const TRAINED_BEFORE: u32 = 1 << 30;
/// Milliseconds a dead link may take to come up at 2.5 GT/s (the x17's needs under 100 on
/// Linux), and one that worked a moment ago at another speed. BOOT waits for them.
const FIRST_MS: u32 = 500;
const NEXT_MS: u32 = 200;
/// A training already going on, before ours starts.
const BUSY_MS: u32 = 50;
/// How long a device behind a link that is up may take to answer (Linux's 1 s).
const ANSWER_MS: u32 = 1000;
/// Fastest speed tried again. The x17's drive comes back at 8 GT/s; 16 GT/s fails again
/// after 200 ms, and BOOT waits for it.
const FASTEST: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Revived {
    /// What now answers behind the port.
    pub child: Bdf,
    /// Speed generation and lanes of the link, and the first speed that failed (0: none).
    pub gen: u32,
    pub width: u32,
    pub failed_gen: u32,
}

fn wait<C: Config + ?Sized>(c: &mut C, port: Bdf, at: u16, mask: u32, want: u32, ms: u32) -> bool {
    for _ in 0..ms {
        let v = c.read(port, at + reg::EXP_LNKCTL);
        if v == u32::MAX { return false; }
        if v & mask == want { return true; }
        c.delay_us(1000);
    }
    false
}

/// Trains the link again with `gen` as its target speed; true when it is up after it.
fn train<C: Config + ?Sized>(c: &mut C, port: Bdf, at: u16, gen: u32, ms: u32) -> bool {
    if update16(c, port, at + reg::EXP_LNKCTL2, 0xF, gen).is_none() { return false; }
    wait(c, port, at, TRAINING, 0, BUSY_MS);
    let raw = c.read(port, at + reg::EXP_LNKCTL);
    if raw == u32::MAX { return false; }
    let control = raw & 0xFFFF;
    // The status half's 1 forgets the training seen so far.
    c.write(port, at + reg::EXP_LNKCTL, control | RETRAIN | TRAINED_BEFORE);
    // A link that is already up shows the training a little later.
    c.delay_us(10_000);
    wait(c, port, at, TRAINING | ACTIVE, ACTIVE, ms)
}

/// The device's id once it answers. It left reset at power-on, seconds ago, so the 100 ms
/// PCIe 6.6.1 asks for after a reset have passed; Linux asks at once here too.
fn answer<C: Config + ?Sized>(c: &mut C, child: Bdf) -> Option<u32> {
    for _ in 0..ANSWER_MS {
        let id = c.read(child, 0);
        // All ones: not there yet. 0xffff0001: there and still busy (Request Retry).
        if !matches!(id & 0xFFFF, 0 | 1 | 0xFFFF) { return Some(id); }
        c.delay_us(1000);
    }
    None
}

/// A port [`start`] trains again, and the target speed it had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Started { pub port: Bdf, before: u32 }

/// Trains the link below `port` again if it failed to train. None: nothing to do.
pub fn start<C: Config + ?Sized>(c: &mut C, port: Bdf) -> Option<Started> {
    let (at, kind) = pcie(c, port)?;
    if kind != reg::TYPE_ROOT_PORT && kind != reg::TYPE_DOWNSTREAM { return None; }
    if !pcie_has_v2(c, port, at) { return None; }
    let status = c.read(port, at + reg::EXP_LNKCTL);
    let cap = c.read(port, at + reg::EXP_LNKCAP);
    let sec = c.read(port, reg::SECONDARY_BUS);
    let lnkctl2 = c.read(port, at + reg::EXP_LNKCTL2);
    if status == u32::MAX || cap == u32::MAX || sec == u32::MAX || lnkctl2 == u32::MAX { return None; }
    if cap & LNKCAP_REPORTS_ACTIVE == 0 || status & (TRAINED_BEFORE | ACTIVE) != TRAINED_BEFORE { return None; }
    if (sec >> 8) as u8 <= port.bus { return None; }
    let before = lnkctl2 & 0xF;
    update16(c, port, at + reg::EXP_LNKCTL2, 0xF, 1)?;
    // A port busy training may miss this: `finish` then asks again.
    c.write(port, at + reg::EXP_LNKCTL, status & 0xFFFF | RETRAIN | TRAINED_BEFORE);
    Some(Started { port, before })
}

/// Waits for the link [`start`] trains and makes it as fast as it can be. None: it stays
/// down (its speed setting is then as it was).
pub fn finish<C: Config + ?Sized>(c: &mut C, Started { port, before }: Started) -> Option<Revived> {
    let (at, _) = pcie(c, port)?;
    if !pcie_has_v2(c, port, at) { return None; }
    let cap = c.read(port, at + reg::EXP_LNKCAP);
    let sec = c.read(port, reg::SECONDARY_BUS);
    if cap == u32::MAX || sec == u32::MAX { return None; }
    let child = Bdf::new((sec >> 8) as u8, 0, 0);
    if !wait(c, port, at, TRAINING | ACTIVE, ACTIVE, BUSY_MS) && !train(c, port, at, 1, FIRST_MS) {
        train(c, port, at, before, 0);
        return None;
    }
    let id = answer(c, child)?;
    let (mut good, mut failed_gen) = (1, 0);
    for gen in 3..=(cap & 0xF).min(FASTEST) {
        let up = train(c, port, at, gen, NEXT_MS);
        let raw = c.read(port, at + reg::EXP_LNKCTL);
        let got = if raw == u32::MAX { 0 } else { raw >> 16 & 0xF };
        if up && got == gen && answer(c, child) == Some(id) { good = gen; continue; }
        failed_gen = gen;
        // The link may have gone down, and the device with it: both start again.
        if !train(c, port, at, good, NEXT_MS) && !train(c, port, at, 1, FIRST_MS) { return None; }
        answer(c, child)?;
        break;
    }
    let raw = c.read(port, at + reg::EXP_LNKCTL);
    if raw == u32::MAX { return None; }
    let status = raw >> 16;
    Some(Revived { child, gen: status & 0xF, width: status >> 4 & 0x3F, failed_gen })
}

/// Below 4 GiB: `size` free bytes (a power of two) next to the memory windows of the
/// other bridges on `bus`, going down from the lowest. `claimed` says whether the
/// firmware's memory map names a range. An endpoint's BAR counts as large as its address allows,
/// so none has to be probed.
/// The host bridge's own range (`_CRS`) is not known this early: the place is a guess.
pub fn free_window<C: Config + ?Sized>(c: &mut C, bus: u8, size: u64, claimed: impl Fn(u64, u64) -> bool) -> Option<Window> {
    if size == 0 || !size.is_power_of_two() || size >= (1u64 << 32) { return None; }
    let mut taken = [Window::default(); 64];
    let (mut n, mut lowest) = (0, u64::MAX);
    let mut take = |w: Window| {
        if w.is_open() && w.base < 1 << 32 { *taken.get_mut(n)? = w; n += 1; }
        Some(())
    };
    for i in 0..=255u8 {
        let f = Bdf::new(bus, i >> 3, i & 7);
        if !exists(c, f) { continue; }
        let hdr = c.read(f, reg::HEADER);
        if hdr == u32::MAX { continue; }
        if hdr >> 16 & 0x7F == 1 {
            let (mem, pref) = plan::windows(c.read(f, 0x20), c.read(f, 0x24), c.read(f, 0x28), c.read(f, 0x2C));
            if mem.is_open() { lowest = lowest.min(mem.base); }
            take(mem)?;
            take(pref)?;
        } else {
            let mut wide = false;
            for at in (0x10..0x28).step_by(4) {
                let low = c.read(f, at);
                let upper = wide;
                wide = low != u32::MAX && low & 7 == 4 && !upper && at < 0x24;
                if upper || low == u32::MAX || low & 1 != 0 || low & !15 == 0 || (wide && c.read(f, at + 4) != 0) { continue; }
                let base = (low & !15) as u64;
                take(Window { base, size: 1 << base.trailing_zeros() })?;
            }
        }
    }
    let mut base = lowest.checked_sub(size).filter(|_| lowest < 1 << 32)? & !(size - 1);
    for _ in 0..256 {
        let end = base.checked_add(size)?;
        if claimed(base, size) { return None; }
        if !taken[..n].iter().any(|t| t.base < end && base < t.base.saturating_add(t.size)) { return Some(Window { base, size }); }
        base = base.checked_sub(size)?;
    }
    None
}

/// Opens `window` in the port and gives `child` (one function, not a bridge) its memory
/// addresses there. The device's own decoding stays off for its driver to turn on. A
/// device that can't have addresses is let go of: its link goes off, the slot is empty.
pub fn place<C: Config + ?Sized>(c: &mut C, port: Bdf, child: Bdf, window: Option<Window>) -> bool {
    let placed = window.is_some_and(|w| assign(c, port, child, w));
    if !placed {
        if let Some((at, _)) = pcie(c, port) { update16(c, port, at + reg::EXP_LNKCTL, 0, LINK_OFF); }
    }
    placed
}

fn assign<C: Config + ?Sized>(c: &mut C, port: Bdf, child: Bdf, window: Window) -> bool {
    if !exists(c, child) { return false; }
    let hdr = c.read(child, reg::HEADER);
    if hdr == u32::MAX || hdr >> 16 & 0x7F != 0 { return false; }
    c.write(child, reg::COMMAND, 0);
    let mut bars = [Bar::default(); 6];
    let mut i = 0;
    while i < 6 {
        let at = 0x10 + i as u16 * 4;
        let low = c.read(child, at);
        if low == u32::MAX { return false; }
        let wide = low & 7 == 4 && i < 5;
        c.write(child, at, u32::MAX);
        if wide { c.write(child, at + 4, u32::MAX); }
        let probe_low = c.read(child, at);
        if probe_low == u32::MAX { return false; }
        let high = if wide { c.read(child, at + 4) } else { 0 };
        bars[i] = plan::bar_size(low, probe_low, high).unwrap_or_default();
        c.write(child, at, 0);
        if wide { c.write(child, at + 4, 0); }
        i += if wide { 2 } else { 1 };
    }
    let mut placed = [Placed::default()];
    if plan::plan(&[Node { parent: None, bridge: false, bars }], window, Window::default(), &mut placed).is_err() { return false; }
    for (i, base) in placed[0].bars.into_iter().enumerate().filter(|b| b.1 != 0) { c.write(child, 0x10 + i as u16 * 4, base as u32); }
    // I/O and prefetchable windows closed: all zeros would open them at address 0.
    c.write(port, 0x1C, 0x00F0);
    let (low, base_high, limit_high) = plan::pref_registers(Window::default());
    c.write(port, 0x24, low);
    c.write(port, 0x28, base_high);
    c.write(port, 0x2C, limit_high);
    c.write(port, 0x20, plan::mem_register(window));
    update16(c, port, reg::COMMAND, 0, 0x0006);
    placed[0].bars.iter().any(|b| *b != 0)
}
