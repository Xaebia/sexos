// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! PMC: suspend to idle (s2idle) and S0i3 on AMD laptops, as Linux's `amd-pmc` driver does it
//! (`drivers/platform/x86/amd/pmc/pmc.c`, `pmc.h`, `mp1_stb.c` at 007722b8211f).
//!
//! Which mailbox, OS-hint message, idle-mask register and IP-block map a machine uses depends
//! on the root complex's PCI device id, and behind roots 0x1507/0x1122 on the CPU model
//! (model 70h has its own map). The s2idle callbacks, in Linux's order:
//!
//! - [`Pmc::prepare`] (after the LPS0 `_DSM` entry calls): start SMU statistics (supported
//!   constraints once, the metrics table address once, clear the table, LOG_RESET, LOG_START),
//!   send the OS hint with 1, mark the STB with "prepare".
//! - [`Pmc::check`] (after a wake, before deciding to resume): read the idle mask, mark the
//!   STB with "check".
//! - [`Pmc::restore`] (before the LPS0 `_DSM` exit calls): OS hint with 0, LOG_DUMP, mark the
//!   STB with "restore", then read the metrics table to see whether the last attempt reached
//!   S0i3 and how long it stayed (`amd_pmc_validate_deepest`).
//!
//! Not done here, all named in the ledger: the Cezanne RTC wake workaround (CZN only), the
//! DMI quirk list (no TUF A14 entry), the 2.5 s delay for quirked or repeated checks, the
//! S2D/MP2 STB readers (debug only).

use crate::mailbox::{self, Error, Layout, Regs};
use crate::smn;

pub const MSG_TEST: u8 = 0x01;
/// `MSG_OS_HINT_PCO`.
pub const MSG_OS_HINT_PICASSO: u8 = 0x02;
/// `MSG_OS_HINT_RN`.
pub const MSG_OS_HINT: u8 = 0x03;
pub const MSG_GET_VERSION: u8 = 0x02;
pub const MSG_LOG_DRAM_ADDR_HI: u8 = 0x04;
pub const MSG_LOG_DRAM_ADDR_LO: u8 = 0x05;
pub const MSG_LOG_START: u8 = 0x06;
pub const MSG_LOG_RESET: u8 = 0x07;
pub const MSG_LOG_DUMP: u8 = 0x08;
pub const MSG_GET_CONSTRAINTS: u8 = 0x09;

/// FCH block with the S0i3 entry/exit timestamps (`FCH_BASE_PHY_ADDR_LOW`). Linux reads them
/// only for debugfs `s0ix_stats`.
pub const FCH_BASE: u64 = 0xFED8_1100;
pub const FCH_ENTRY_LO: u64 = 0x30;
pub const FCH_ENTRY_HI: u64 = 0x34;
pub const FCH_EXIT_LO: u64 = 0x38;
pub const FCH_EXIT_HI: u64 = 0x3C;
/// "It's in 48MHz".
pub const FCH_TICKS_PER_US: u64 = 48;

/// The SMU trace buffer's input register (SMN, `AMD_STB_PMI_0`) and the marks Linux writes
/// into it on every s2idle step.
pub const STB_PMI_0: u32 = 0x03E3_0600;
pub const STB_PREPARE: u32 = 0xC600_0001;
pub const STB_RESTORE: u32 = 0xC600_0002;
pub const STB_CHECK: u32 = 0xC600_0003;

/// Idle-mask bits, `soc15_ip_blk`.
pub const IP_SOC15: [&str; 22] = ["DISPLAY", "CPU", "GFX", "VDD", "ACP", "VCN", "ISP", "NBIO", "DF", "USB3_0", "USB3_1",
    "LAPIC", "USB3_2", "USB3_3", "USB3_4", "USB4_0", "USB4_1", "MPM", "JPEG", "IPU", "UMSCH", "VPE"];
/// `soc15_ip_blk_v2`: roots 0x1507/0x1122 with CPU model 70h. Linux does not name the chip;
/// we expect it to be Strix Halo (the TUF A14's Ryzen AI Max+), which the A14's first boot
/// confirms from `[sexacpi.amd] model=0x70 root=`.
pub const IP_SOC15_V2: [&str; 25] = ["DISPLAY", "CPU", "GFX", "VDD", "VDD_CCX", "ACP", "VCN_0", "VCN_1", "ISP", "NBIO", "DF",
    "USB3_0", "USB3_1", "LAPIC", "USB3_2", "USB4_RT0", "USB4_RT1", "USB4_0", "USB4_1", "MPM", "JPEG_0", "JPEG_1", "IPU",
    "UMSCH", "VPE"];
/// `soc15_ip_blk_v3`: roots 0x115B/0x1B20.
pub const IP_SOC15_V3: [&str; 19] = ["VDDCR", "VDDCR_LP", "LSOCV", "DISPLAY", "VCN", "JPEG", "UMSCH", "VPE", "MPM", "NPU",
    "USB_HC0", "eUSB_HC0", "RT0_ADP_HC1", "RT1_ADP_HC1", "RT2_ADP_HC2", "USB4_RT0", "USB4_RT1", "USB4-RT2", "LAPIC"];

/// The `amd_pmc_cpu_info` a root complex selects. Names are Linux's (`AMD_CPU_ID_*`,
/// `PCI_DEVICE_ID_AMD_1AH_*`); `Fam1ahM70` is the model-70h entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Soc { Pco, Czn, Vg, Yc, Cb, Ps, Fam1ah, Fam1ahM70, Fam1ahM80 }

impl Soc {
    pub fn name(self) -> &'static str {
        match self {
            Soc::Pco => "pco", Soc::Czn => "czn", Soc::Vg => "vg", Soc::Yc => "yc", Soc::Cb => "cb", Soc::Ps => "ps",
            Soc::Fam1ah => "1ah", Soc::Fam1ahM70 => "1ah_m70", Soc::Fam1ahM80 => "1ah_m80",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub soc: Soc,
    pub root: u16,
    pub mailbox: Layout,
    pub os_hint: u8,
    /// Idle mask register in the mailbox page (`scratch_reg`).
    pub scratch: Option<u32>,
    /// The IP-block map, cut to `num_ips`.
    pub ips: &'static [&'static str],
}

/// Why a machine has no S0i3 path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// Roots 0x14A4 and 0x153A: "S0i3 is not supported on this hardware".
    NoS0i3,
    UnknownRootComplex,
}

/// `amd_pmc_set_cpu_info`: the SoC from the root complex device id (00:00.0) and, behind
/// 0x1507/0x1122 only, the CPU model (`boot_cpu_data.x86_model == 0x70`).
pub fn identify(root: u16, model: u8) -> Result<Info, Unsupported> {
    let v1 = |soc, os_hint, scratch, n: usize| Info { soc, root, mailbox: mailbox::PMC_V1, os_hint, scratch, ips: &IP_SOC15[..n] };
    Ok(match root {
        0x15D0 => v1(Soc::Pco, MSG_OS_HINT_PICASSO, None, 12),
        0x1630 => v1(Soc::Czn, MSG_OS_HINT, Some(0x94), 12),
        0x1645 => v1(Soc::Vg, MSG_OS_HINT, None, 12),
        0x14B5 => v1(Soc::Yc, MSG_OS_HINT, Some(0xD14), 12),
        0x14D8 => v1(Soc::Cb, MSG_OS_HINT, Some(0xD14), 12),
        0x14E8 => v1(Soc::Ps, MSG_OS_HINT, Some(0xD14), 21),
        0x1507 | 0x1122 => {
            let m70 = matches!(model, 0x70..=0x7f);
            Info { soc: if m70 { Soc::Fam1ahM70 } else { Soc::Fam1ah }, root, mailbox: mailbox::PMC_1AH, os_hint: MSG_OS_HINT,
                scratch: Some(0xF14), ips: if m70 { &IP_SOC15_V2 } else { &IP_SOC15 } }
        }
        0x115B | 0x1B20 => Info { soc: Soc::Fam1ahM80, root, mailbox: mailbox::PMC_1AH_M80, os_hint: MSG_OS_HINT, scratch: None, ips: &IP_SOC15_V3 },
        0x14A4 | 0x153A => return Err(Unsupported::NoS0i3),
        _ => return Err(Unsupported::UnknownRootComplex),
    })
}

/// ACPI ids the PMC driver binds to (`amd_pmc_acpi_ids`); without one of these devices Linux
/// sends no OS hint.
pub const ACPI_IDS: [&str; 10] = ["AMDI0005", "AMDI0006", "AMDI0007", "AMDI0008", "AMDI0009", "AMDI000A", "AMDI000B", "AMDI000C",
    "AMD0004", "AMD0005"];

/// The SMU firmware version word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Version { pub program: u8, pub major: u8, pub minor: u8, pub rev: u8 }

impl Version {
    pub fn from_word(v: u32) -> Self { Self { program: (v >> 24) as u8, major: (v >> 16) as u8, minor: (v >> 8) as u8, rev: v as u8 } }
}

/// Physical memory outside the mailbox (the SMU metrics table in DRAM).
pub trait Dram {
    fn read32(&mut self, address: u64) -> Option<u32>;
    fn write32(&mut self, address: u64, value: u32) -> bool;
}

/// Why an s2idle step left something out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Picasso: no version, statistics or metrics messages.
    NotOnPco,
    /// Cezanne SMU older than 55.37: no idle mask.
    OldSmu,
    /// This SoC has no idle-mask register.
    NoScratch,
    /// The metrics table could not be reached (address 0, or memory the kernel refuses).
    TableUnreachable,
    Mailbox(Error),
}

impl Skip {
    pub fn name(self) -> &'static str {
        match self {
            Skip::NotOnPco => "not_on_pco", Skip::OldSmu => "old_smu", Skip::NoScratch => "no_scratch",
            Skip::TableUnreachable => "table_unreachable", Skip::Mailbox(e) => e.name(),
        }
    }
}

/// `struct smu_metrics` is this long.
pub const METRICS_SIZE: u64 = 592;
/// The part read after a wake (the fields before the per-IP arrays).
pub const METRICS_HEAD: usize = 64;

/// The start of the SMU metrics table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub table_version: u32,
    pub hint_count: u32,
    /// Non-zero: the last attempt reached S0i3.
    pub last_entry_ok: bool,
    pub s0i2_time: u32,
    pub entering_last: u64,
    pub entering_total: u64,
    pub resume_last: u64,
    pub resume_total: u64,
    pub s0i3_last: u64,
    pub s0i3_total: u64,
}

impl Metrics {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < METRICS_HEAD { return None; }
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u64_at = |o: usize| u32_at(o) as u64 | (u32_at(o + 4) as u64) << 32;
        Some(Self {
            table_version: u32_at(0), hint_count: u32_at(4), last_entry_ok: u32_at(8) != 0, s0i2_time: u32_at(12),
            entering_last: u64_at(16), entering_total: u64_at(24), resume_last: u64_at(32), resume_total: u64_at(40),
            s0i3_last: u64_at(48), s0i3_total: u64_at(56),
        })
    }
    /// What Linux reports as hardware sleep time: the last S0i3 stay, or 0 when it failed.
    pub fn hw_sleep_us(&self) -> u64 { if self.last_entry_ok { self.s0i3_last } else { 0 } }
}

/// What going down did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub logging: Result<(), Skip>,
    pub hint: Result<(), Error>,
    /// The STB mark was written (only after a hint the SMU took).
    pub stb: bool,
}

/// What a wake check found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked { pub idle_mask: Result<u32, Skip>, pub stb: bool }

/// What coming back did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Restored {
    pub hint: Result<(), Error>,
    pub dump: Result<(), Skip>,
    pub stb: bool,
    pub deepest: Result<Metrics, Skip>,
}

/// One PMC device and what it learned so far (Linux's `struct amd_pmc_dev`).
#[derive(Clone, Copy, Debug)]
pub struct Pmc {
    pub info: Info,
    /// `active_ips`: the supported-constraints mask, asked once (0 = not yet).
    pub active_ips: u32,
    /// The metrics table's physical address, asked once.
    pub table: Option<u64>,
    /// Whether the table answered a read (Linux: `devm_ioremap` succeeded).
    pub table_mapped: bool,
    pub version: Option<Version>,
}

impl Pmc {
    pub fn new(info: Info) -> Self { Self { info, active_ips: 0, table: None, table_mapped: false, version: None } }

    fn send(&self, r: &mut impl Regs, msg: u8, arg: u32, get: bool) -> Result<Option<u32>, Error> {
        mailbox::send(r, &self.info.mailbox, msg, arg, get)
    }

    /// `amd_pmc_get_smu_version` (none on Picasso).
    pub fn get_version(&mut self, r: &mut impl Regs) -> Result<Version, Skip> {
        if self.info.soc == Soc::Pco { return Err(Skip::NotOnPco); }
        let v = Version::from_word(self.send(r, MSG_GET_VERSION, 0, true).map_err(Skip::Mailbox)?.unwrap_or(0));
        self.version = Some(v);
        Ok(v)
    }

    /// `amd_pmc_setup_smu_logging`.
    pub fn setup_logging(&mut self, r: &mut impl Regs, d: &mut impl Dram) -> Result<(), Skip> {
        if self.info.soc == Soc::Pco { return Err(Skip::NotOnPco); }
        if self.active_ips == 0 {
            if let Ok(Some(v)) = self.send(r, MSG_GET_CONSTRAINTS, 0, true) { self.active_ips = v; }
        }
        if !self.table_mapped {
            let lo = self.send(r, MSG_LOG_DRAM_ADDR_LO, 0, true).ok().flatten().unwrap_or(0);
            let hi = self.send(r, MSG_LOG_DRAM_ADDR_HI, 0, true).ok().flatten().unwrap_or(0);
            let at = (hi as u64) << 32 | lo as u64;
            self.table = Some(at);
            self.table_mapped = at != 0 && d.read32(at).is_some();
        }
        // Deviation: Linux stops here when it cannot map the table; the SMU logs whether we
        // can read its table or not, so RESET/START are still sent.
        let cleared = self.table_mapped && match self.table {
            Some(at) => (0..METRICS_SIZE / 4).all(|i| d.write32(at + i * 4, 0)),
            None => false,
        };
        let _ = self.send(r, MSG_LOG_RESET, 0, false);
        let _ = self.send(r, MSG_LOG_START, 0, false);
        if cleared { Ok(()) } else { Err(Skip::TableUnreachable) }
    }

    /// `amd_pmc_s2idle_prepare`.
    pub fn prepare(&mut self, r: &mut impl Regs, smn: &mut impl smn::Config, d: &mut impl Dram) -> Prepared {
        let logging = self.setup_logging(r, d);
        let hint = self.send(r, self.info.os_hint, 1, false).map(|_| ());
        let stb = hint.is_ok() && smn::write(smn, STB_PMI_0, STB_PREPARE);
        Prepared { logging, hint, stb }
    }

    /// `amd_pmc_idlemask_read`.
    pub fn idle_mask(&mut self, r: &mut impl Regs) -> Result<u32, Skip> {
        if self.info.soc == Soc::Czn {
            let v = match self.version { Some(v) if v.major != 0 => v, _ => self.get_version(r)? };
            if !(v.major > 56 || (v.major >= 55 && v.minor >= 37)) { return Err(Skip::OldSmu); }
        }
        let at = self.info.scratch.ok_or(Skip::NoScratch)?;
        Ok(r.read32(at))
    }

    /// `amd_pmc_s2idle_check`.
    pub fn check(&mut self, r: &mut impl Regs, smn: &mut impl smn::Config) -> Checked {
        let idle_mask = self.idle_mask(r);
        let stb = smn::write(smn, STB_PMI_0, STB_CHECK);
        Checked { idle_mask, stb }
    }

    /// `get_metrics_table`.
    pub fn metrics(&mut self, r: &mut impl Regs, d: &mut impl Dram) -> Result<Metrics, Skip> {
        if !self.table_mapped { self.setup_logging(r, d)?; }
        if self.info.soc == Soc::Pco { return Err(Skip::NotOnPco); }
        let at = self.table.filter(|_| self.table_mapped).ok_or(Skip::TableUnreachable)?;
        let mut b = [0u8; METRICS_HEAD];
        for (i, chunk) in b.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&d.read32(at + i as u64 * 4).ok_or(Skip::TableUnreachable)?.to_le_bytes());
        }
        Metrics::parse(&b).ok_or(Skip::TableUnreachable)
    }

    /// `amd_pmc_s2idle_restore`.
    pub fn restore(&mut self, r: &mut impl Regs, smn: &mut impl smn::Config, d: &mut impl Dram) -> Restored {
        let hint = self.send(r, self.info.os_hint, 0, false).map(|_| ());
        let dump = if self.info.soc == Soc::Pco { Err(Skip::NotOnPco) } else { self.send(r, MSG_LOG_DUMP, 0, false).map(|_| ()).map_err(Skip::Mailbox) };
        let stb = smn::write(smn, STB_PMI_0, STB_RESTORE);
        let deepest = self.metrics(r, d);
        Restored { hint, dump, stb, deepest }
    }
}

/// Names of the blocks set in `mask`, for logs.
pub fn ip_names(info: &Info, mask: u32) -> impl Iterator<Item = &'static str> + '_ {
    info.ips.iter().enumerate().filter(move |(i, _)| *i < 32 && mask & (1 << i) != 0).map(|(_, n)| *n)
}

/// S0i3 residency in microseconds from the FCH timestamps (48 MHz ticks).
pub fn residency_us(entry: u64, exit: u64) -> u64 { exit.saturating_sub(entry) / FCH_TICKS_PER_US }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Memory, RootComplex, Smu};

    #[test]
    fn identify_socs() {
        let m70 = identify(0x1507, 0x70).unwrap();
        assert_eq!(m70.soc, Soc::Fam1ahM70);
        assert_eq!(m70.mailbox.message, 0x938);
        assert_eq!((m70.mailbox.argument, m70.mailbox.response), (0x9BC, 0x980));
        assert_eq!(m70.os_hint, 0x03);
        assert_eq!(m70.scratch, Some(0xF14));
        assert_eq!(m70.ips.len(), 25);
        assert_eq!(identify(0x1122, 0x70).unwrap().soc, Soc::Fam1ahM70);
        assert_eq!(identify(0x1507, 0x72).unwrap().soc, Soc::Fam1ahM70);
        let other = identify(0x1507, 0x24).unwrap();
        assert_eq!((other.soc, other.ips.len()), (Soc::Fam1ah, 22));
        let ps = identify(0x14E8, 0x74).unwrap();
        assert_eq!((ps.mailbox, ps.ips.len(), ps.scratch), (mailbox::PMC_V1, 21, Some(0xD14)));
        assert_eq!(identify(0x1630, 0x50).unwrap().ips.len(), 12);
        assert_eq!(identify(0x1645, 0x90).unwrap().scratch, None);
        assert_eq!(identify(0x15D0, 0x18).unwrap().os_hint, MSG_OS_HINT_PICASSO);
        let m80 = identify(0x115B, 0x80).unwrap();
        assert_eq!((m80.mailbox, m80.scratch, m80.ips.len()), (mailbox::PMC_1AH_M80, None, 19));
        assert_eq!(identify(0x1B20, 0x00).unwrap().soc, Soc::Fam1ahM80);
        assert_eq!(identify(0x153A, 0x44), Err(Unsupported::NoS0i3));
        assert_eq!(identify(0x14A4, 0x44), Err(Unsupported::NoS0i3));
        assert_eq!(identify(0x29C0, 0x70), Err(Unsupported::UnknownRootComplex));
    }

    #[test]
    fn strix_halo_sleep_round_trip() {
        let info = identify(0x1507, 0x70).unwrap();
        let mut pmc = Pmc::new(info);
        let (mut s, mut rc, mut mem) = (Smu::new(info.mailbox), RootComplex::new(0, 0), Memory::default());
        s.answers.extend([(MSG_GET_CONSTRAINTS, 0x00FF_FFFF), (MSG_LOG_DRAM_ADDR_LO, 0x9000_0000), (MSG_LOG_DRAM_ADDR_HI, 0)]);
        mem.words.insert(0x9000_0000 + 8, 7);
        let p = pmc.prepare(&mut s, &mut rc, &mut mem);
        assert_eq!(p, Prepared { logging: Ok(()), hint: Ok(()), stb: true });
        // The table is cleared before logging starts.
        assert_eq!(mem.words.get(&(0x9000_0000 + 8)), Some(&0));
        assert_eq!(mem.writes, (METRICS_SIZE / 4) as usize);
        assert_eq!(pmc.active_ips, 0x00FF_FFFF);

        s.regs.insert(0xF14, 0b11);
        let c = pmc.check(&mut s, &mut rc);
        assert_eq!(c, Checked { idle_mask: Ok(0b11), stb: true });
        assert_eq!(ip_names(&info, 0b11).collect::<Vec<_>>(), ["DISPLAY", "CPU"]);

        // The SMU wrote its table: reached S0i3, 1.5 s in it.
        mem.words.insert(0x9000_0000 + 8, 1);
        mem.words.insert(0x9000_0000 + 48, 1_500_000);
        let r = pmc.restore(&mut s, &mut rc, &mut mem);
        assert_eq!((r.hint, r.dump, r.stb), (Ok(()), Ok(()), true));
        let m = r.deepest.unwrap();
        assert_eq!((m.last_entry_ok, m.hw_sleep_us()), (true, 1_500_000));

        let sent: Vec<_> = s.messages.iter().map(|(m, a)| (*m, *a)).collect();
        assert_eq!(sent, [(MSG_GET_CONSTRAINTS, 0), (MSG_LOG_DRAM_ADDR_LO, 0), (MSG_LOG_DRAM_ADDR_HI, 0), (MSG_LOG_RESET, 0),
            (MSG_LOG_START, 0), (MSG_OS_HINT, 1), (MSG_OS_HINT, 0), (MSG_LOG_DUMP, 0)]);
        assert_eq!(rc.smn_writes, [(STB_PMI_0, STB_PREPARE), (STB_PMI_0, STB_CHECK), (STB_PMI_0, STB_RESTORE)]);

        // The next sleep asks for neither the constraints nor the address again.
        s.messages.clear();
        pmc.prepare(&mut s, &mut rc, &mut mem);
        assert_eq!(s.messages, [(MSG_LOG_RESET, 0), (MSG_LOG_START, 0), (MSG_OS_HINT, 1)]);
    }

    #[test]
    fn failed_entry_reports_zero() {
        let mut b = [0u8; 64];
        b[48..56].copy_from_slice(&123_456u64.to_le_bytes());
        let m = Metrics::parse(&b).unwrap();
        assert!(!m.last_entry_ok);
        assert_eq!(m.hw_sleep_us(), 0);
        b[0] = 4; b[4] = 7; b[8] = 1;
        let m = Metrics::parse(&b).unwrap();
        assert_eq!((m.table_version, m.hint_count, m.hw_sleep_us()), (4, 7, 123_456));
        assert_eq!(Metrics::parse(&b[..63]), None);
    }

    #[test]
    fn refused_hint_writes_no_stb_mark() {
        let info = identify(0x14E8, 0x74).unwrap();
        let mut pmc = Pmc::new(info);
        let (mut s, mut rc, mut mem) = (Smu::new(info.mailbox), RootComplex::new(0, 0), Memory::default());
        s.refuse.push((MSG_OS_HINT, mailbox::PREREQ));
        let p = pmc.prepare(&mut s, &mut rc, &mut mem);
        assert_eq!(p.hint, Err(Error::Prerequisite));
        assert!(!p.stb);
        assert!(rc.smn_writes.is_empty());
        // The table address came back 0: never written, logging still started.
        assert_eq!(p.logging, Err(Skip::TableUnreachable));
        assert_eq!(mem.writes, 0);
        assert!(s.messages.contains(&(MSG_LOG_START, 0)));
        // Coming back still clears the hint and asks for the dump.
        let r = pmc.restore(&mut s, &mut rc, &mut mem);
        assert_eq!((r.hint, r.dump, r.deepest), (Ok(()), Ok(()), Err(Skip::TableUnreachable)));
    }

    #[test]
    fn picasso_has_hint_only() {
        let pco = identify(0x15D0, 0x18).unwrap();
        let mut pmc = Pmc::new(pco);
        let (mut s, mut rc, mut mem) = (Smu::new(pco.mailbox), RootComplex::new(0, 0), Memory::default());
        assert_eq!(pmc.prepare(&mut s, &mut rc, &mut mem).logging, Err(Skip::NotOnPco));
        assert_eq!(pmc.check(&mut s, &mut rc).idle_mask, Err(Skip::NoScratch));
        let r = pmc.restore(&mut s, &mut rc, &mut mem);
        assert_eq!((r.dump, r.deepest), (Err(Skip::NotOnPco), Err(Skip::NotOnPco)));
        assert_eq!(s.messages, [(MSG_OS_HINT_PICASSO, 1), (MSG_OS_HINT_PICASSO, 0)]);
        assert_eq!(pmc.get_version(&mut s), Err(Skip::NotOnPco));
    }

    #[test]
    fn cezanne_idle_mask_needs_smu_55_37() {
        let czn = identify(0x1630, 0x50).unwrap();
        let mut pmc = Pmc::new(czn);
        let mut s = Smu::new(czn.mailbox);
        s.regs.insert(0x94, 0x40);
        s.answers.push((MSG_GET_VERSION, 0x0037_2400)); // 55.36
        assert_eq!(pmc.idle_mask(&mut s), Err(Skip::OldSmu));
        pmc.version = None;
        s.answers.push((MSG_GET_VERSION, 0x0037_2500)); // 55.37
        assert_eq!(pmc.idle_mask(&mut s), Ok(0x40));
        assert_eq!(pmc.version.map(|v| (v.major, v.minor)), Some((55, 37)));
    }

    #[test]
    fn version_word() {
        let info = identify(0x1507, 0x70).unwrap();
        let mut pmc = Pmc::new(info);
        let mut s = Smu::new(info.mailbox);
        s.answers.push((MSG_GET_VERSION, 0x045D_4A01));
        assert_eq!(pmc.get_version(&mut s), Ok(Version { program: 4, major: 0x5D, minor: 0x4A, rev: 1 }));
        s.reply = mailbox::BUSY;
        assert_eq!(pmc.get_version(&mut s), Err(Skip::Mailbox(Error::Busy)));
    }

    #[test]
    fn residency() {
        assert_eq!(residency_us(48_000, 48_000 + 48 * 1_500_000), 1_500_000);
        assert_eq!(residency_us(10, 5), 0);
    }
}
