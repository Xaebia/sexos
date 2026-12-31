// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Device power states (PCI Bus Power Management 1.2, PCIe 5.3.1).
//!
//! D3hot is the state every PCI function must accept: its link drops to L1 (L1.2
//! with substates) and the device stops nearly everything. Coming back to D0 a
//! function that does not set No_Soft_Reset is reset internally and forgets its
//! configuration, so [`save`] keeps what Linux's pci_save_state keeps (the header,
//! PCIe control registers, MSI, MSI-X control, L1 substates and LTR) and
//! [`set_state`] puts it back. Transition times: 10 ms after D3hot entry and exit.
use crate::{exists, find_cap, find_ext_cap, pcie, pcie_has_v2, read_ok, reg, Bdf, Config};

pub const D0: u8 = 0;
pub const D3HOT: u8 = 3;

const PMCSR: u16 = 4;
const PMCSR_STATE: u32 = 3;
const PMCSR_NO_SOFT_RESET: u32 = 1 << 3;
const PMCSR_PME_EN: u32 = 1 << 8;
const PMCSR_PME_STATUS: u32 = 1 << 15;
const PMC_PME_D3HOT: u32 = 1 << 30;
/// D0 <-> D3hot recovery time (PCI PM 1.2, table 18).
pub const D3HOT_DELAY_US: u32 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The function is absent or reads all ones.
    Absent,
    /// It has no power management capability (it can only be in D0).
    NoPm,
    /// Only D0 and D3hot are asked for.
    BadState,
    /// The state read back is not the one written.
    Stuck(u8),
}

/// Configuration a function may lose in D3hot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Saved {
    pub header: [u32; 16],
    exp_at: u16,
    exp: [u32; 4],
    exp_v2: bool,
    msi_at: u16,
    msi: [u32; 6],
    msi_len: u8,
    msix_at: u16,
    msix: u32,
    l1ss_at: u16,
    l1ss: [u32; 2],
    ltr_at: u16,
    ltr: u32,
}

const EXP_SAVED: [u16; 4] = [reg::EXP_DEVCTL, reg::EXP_LNKCTL, reg::EXP_DEVCTL2, reg::EXP_LNKCTL2];

pub fn save<C: Config + ?Sized>(c: &mut C, f: Bdf) -> Saved {
    let mut s = Saved::default();
    if !exists(c, f) { return s; }
    for (i, w) in s.header.iter_mut().enumerate() { *w = c.read(f, i as u16 * 4); }
    if let Some((at, _)) = pcie(c, f) {
        let v2 = pcie_has_v2(c, f, at);
        let n = if v2 { 4 } else { 2 };
        if at as usize + EXP_SAVED[n - 1] as usize <= 0xFC {
            (s.exp_at, s.exp_v2) = (at, v2);
            for (i, off) in EXP_SAVED[..n].iter().enumerate() { s.exp[i] = c.read(f, at + off) & 0xFFFF; }
        }
    }
    if let Some(at) = find_cap(c, f, reg::CAP_MSI) {
        if let Some(hdr) = read_ok(c, f, at) {
            let ctl = hdr >> 16;
            let len = 3 + (ctl >> 7 & 1) as u8 + (ctl >> 8 & 1 != 0) as u8 * 2;
            if len <= 6 && at as usize + len as usize * 4 <= 256 {
                (s.msi_at, s.msi_len) = (at, len);
                for i in 0..len as usize { s.msi[i] = c.read(f, at + i as u16 * 4); }
            }
        }
    }
    if let Some(at) = find_cap(c, f, reg::CAP_MSIX) {
        if let Some(v) = read_ok(c, f, at) { (s.msix_at, s.msix) = (at, v); }
    }
    if let Some(at) = find_ext_cap(c, f, reg::EXT_L1SS).filter(|&a| a <= 0xFF0) {
        if let (Some(c1), Some(c2)) = (read_ok(c, f, at + reg::L1SS_CTL1), read_ok(c, f, at + reg::L1SS_CTL2)) { (s.l1ss_at, s.l1ss) = (at, [c1, c2]); }
    }
    if let Some(at) = find_ext_cap(c, f, reg::EXT_LTR).filter(|&a| a <= 0xFF8) {
        if let Some(v) = read_ok(c, f, at + 4) { (s.ltr_at, s.ltr) = (at, v); }
    }
    s
}

/// Writes back what `save` read, in Linux's order: header from the top down with the
/// command register last, then PCIe controls, LTR, L1 substates (enables last), MSI
/// (enable last), MSI-X control.
pub fn restore<C: Config + ?Sized>(c: &mut C, f: Bdf, s: &Saved) {
    if !exists(c, f) { return; }
    for i in (2..16).rev() {
        let at = i as u16 * 4;
        if c.read(f, at) != s.header[i] { c.write(f, at, s.header[i]); }
    }
    // Command only: the status half is write-one-to-clear.
    c.write(f, reg::COMMAND, s.header[1] & 0xFFFF);
    // Link states stay off until the L1 substate timing is back (PCIe 5.5.4): the link
    // control goes in without its ASPM bits first and whole after the substates.
    const LNKCTL: usize = 1;
    let exp_n = if s.exp_v2 { 4 } else { 2 };
    let exp_ok = s.exp_at >= 0x40 && s.exp_at as usize + EXP_SAVED[exp_n - 1] as usize <= 0xFC;
    if exp_ok {
        for (i, off) in EXP_SAVED[..exp_n].iter().enumerate() {
            let v = if i == LNKCTL { s.exp[i] & !(reg::LNKCTL_ASPM_L0S | reg::LNKCTL_ASPM_L1) } else { s.exp[i] };
            c.write(f, s.exp_at + off, v);
        }
    }
    if (0x100..=0xFF8).contains(&s.ltr_at) { c.write(f, s.ltr_at + 4, s.ltr); }
    if (0x100..=0xFF0).contains(&s.l1ss_at) {
        c.write(f, s.l1ss_at + reg::L1SS_CTL2, s.l1ss[1]);
        c.write(f, s.l1ss_at + reg::L1SS_CTL1, s.l1ss[0] & !reg::L1SS_ENABLES);
        c.write(f, s.l1ss_at + reg::L1SS_CTL1, s.l1ss[0]);
    }
    if exp_ok { c.write(f, s.exp_at + reg::EXP_LNKCTL, s.exp[LNKCTL]); }
    let msi_len = (s.msi_len as usize).min(s.msi.len());
    if s.msi_at >= 0x40 && msi_len >= 3 && s.msi_at as usize + msi_len * 4 <= 256 {
        let control = s.msi[0] & 0xFFFF_0000;
        c.write(f, s.msi_at, control & !(1 << 16));
        for i in 1..msi_len { c.write(f, s.msi_at + i as u16 * 4, s.msi[i]); }
        c.write(f, s.msi_at, control);
    }
    if (0x40..=0xFC).contains(&s.msix_at) { c.write(f, s.msix_at, s.msix & 0xFFFF_0000); }
}

/// The current D-state (0..3), or None without a PM capability.
pub fn state<C: Config + ?Sized>(c: &mut C, f: Bdf) -> Option<u8> {
    let at = find_cap(c, f, reg::CAP_PM).filter(|&a| a <= 0xF8)?;
    Some((read_ok(c, f, at + PMCSR)? & PMCSR_STATE) as u8)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub from: u8,
    pub to: u8,
    /// The function keeps its configuration in D3hot (No_Soft_Reset).
    pub no_soft_reset: bool,
    /// Saved configuration was written back on the way to D0.
    pub restored: bool,
}

/// Moves `f` to D0 or D3hot. Going down saves into `saved`; coming up restores from it
/// when the function was reset.
pub fn set_state<C: Config + ?Sized>(c: &mut C, f: Bdf, to: u8, saved: &mut Option<Saved>) -> Result<Transition, Error> {
    if to != D0 && to != D3HOT { return Err(Error::BadState); }
    if !exists(c, f) { return Err(Error::Absent); }
    let at = find_cap(c, f, reg::CAP_PM).filter(|&a| a <= 0xF8).ok_or(Error::NoPm)?;
    let csr = read_ok(c, f, at + PMCSR).ok_or(Error::Absent)?;
    let (from, no_soft_reset) = ((csr & PMCSR_STATE) as u8, csr & PMCSR_NO_SOFT_RESET != 0);
    let mut t = Transition { from, to, no_soft_reset, restored: false };
    if from == to { return Ok(t); }
    if to == D3HOT && from != D3HOT { *saved = Some(save(c, f)); }
    // PME status is write-one-to-clear: never write it back.
    c.write(f, at + PMCSR, (csr & !(PMCSR_STATE | PMCSR_PME_STATUS)) | to as u32);
    c.delay_us(D3HOT_DELAY_US);
    let now = (read_ok(c, f, at + PMCSR).ok_or(Error::Absent)? & PMCSR_STATE) as u8;
    if now != to { return Err(Error::Stuck(now)); }
    if to == D0 && !no_soft_reset {
        if let Some(s) = saved.as_ref() { restore(c, f, s); t.restored = true; }
    }
    Ok(t)
}

/// True when the function's PMC capability advertises `PME#` generation from D3hot.
pub fn supports_pme_d3hot<C: Config + ?Sized>(c: &mut C, f: Bdf) -> bool {
    let Some(at) = find_cap(c, f, reg::CAP_PM) else { return false };
    c.read(f, at) & PMC_PME_D3HOT != 0
}

/// Arms or clears `PMCSR.PME_EN` (also clearing any sticky `PME_Status` W1C bit).
pub fn set_pme<C: Config + ?Sized>(c: &mut C, f: Bdf, enable: bool) -> bool {
    let Some(at) = find_cap(c, f, reg::CAP_PM) else { return false };
    let csr = c.read(f, at + PMCSR);
    let next = if enable { csr | PMCSR_PME_EN } else { csr & !PMCSR_PME_EN } | PMCSR_PME_STATUS;
    c.write(f, at + PMCSR, next);
    true
}

/// Runtime D3hot helper for idle devices: configures `PME_EN` when `pme_wake` is
/// requested and supported, then moves `f` between D0 and D3hot cleanly.
pub fn runtime_d3hot<C: Config + ?Sized>(
    c: &mut C,
    f: Bdf,
    enter: bool,
    pme_wake: bool,
    saved: &mut Option<Saved>,
) -> Result<Transition, Error> {
    if enter {
        let want_pme = pme_wake && supports_pme_d3hot(c, f);
        if want_pme {
            let _ = set_pme(c, f, true);
        }
        set_state(c, f, D3HOT, saved)
    } else {
        let t = set_state(c, f, D0, saved)?;
        let _ = set_pme(c, f, false);
        Ok(t)
    }
}

/// Unconditionally transitions `f` to D0, clears `PME_EN` and any sticky
/// `PME_Status` (W1C), and restores all saved PCI config/PCIe/MSI/MSI-X/L1SS/LTR
/// state. Required after ACPI S3 / D3cold where hardware loses BARs and control
/// registers even when `PMCSR` reads `D0` or `No_Soft_Reset` is set (Linux
/// `pci_pm_resume_noirq` / `pci_restore_state`).
pub fn restore_after_reset<C: Config + ?Sized>(
    c: &mut C,
    f: Bdf,
    saved: &Saved,
) -> Result<Transition, Error> {
    if c.read(f, 0) & 0xFFFF == 0xFFFF { return Err(Error::Absent); }
    let at = find_cap(c, f, reg::CAP_PM).ok_or(Error::NoPm)?;
    let csr = c.read(f, at + PMCSR);
    let from = (csr & PMCSR_STATE) as u8;
    let no_soft_reset = csr & PMCSR_NO_SOFT_RESET != 0;
    // Force D0, clear PME_EN, and W1C any sticky PME_Status before touching BARs/config.
    c.write(f, at + PMCSR, (csr & !(PMCSR_STATE | PMCSR_PME_EN)) | PMCSR_PME_STATUS);
    if from != D0 {
        c.delay_us(D3HOT_DELAY_US);
    }
    let now = (c.read(f, at + PMCSR) & PMCSR_STATE) as u8;
    if now != D0 { return Err(Error::Stuck(now)); }
    restore(c, f, saved);
    Ok(Transition { from, to: D0, no_soft_reset, restored: true })
}
