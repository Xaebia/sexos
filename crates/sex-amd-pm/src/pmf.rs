// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! PMF: the Platform Management Framework's static power slider, as Linux's `amd-pmf` does it
//! (`drivers/platform/x86/amd/pmf/{core,acpi,sps}.c`, `pmf.h` at 007722b8211f).
//!
//! The PMF ACPI device (`AMDI0102` and later) has one method, `APMF(function, argument)`.
//! Function 0 answers which functions exist; function 9 answers the static slider table:
//! power limits for each power source (AC, battery) and slider position (performance,
//! balanced, power saver). When the profile or power source changes, the OS writes that
//! row to the SMU through the PMF mailbox, and tells firmware with function 8 so it can
//! adjust its own side (fans, EC). Values are milliwatts; skin temperatures are whole
//! degrees, sent in Q8.8.
//!
//! Order, as Linux: a profile change tells firmware (`APMF(8)`) first, then writes the row; a
//! power-source change writes the row first, then tells firmware. At start Linux takes
//! "balanced" and writes that row (without `APMF(8)`). Interface version 2 firmware uses
//! another table (`APTS`), not done here.

use crate::mailbox::{self, Error, Layout, Regs};

pub const FN_VERIFY_INTERFACE: u32 = 0;
pub const FN_GET_SYS_PARAMS: u32 = 1;
pub const FN_SBIOS_REQUESTS: u32 = 2;
pub const FN_SET_FAN_IDX: u32 = 7;
pub const FN_OS_POWER_SLIDER_UPDATE: u32 = 8;
pub const FN_STATIC_SLIDER_GRANULAR: u32 = 9;

pub const SET_SPL: u8 = 0x03;
pub const SET_SPPT: u8 = 0x05;
pub const SET_FPPT: u8 = 0x07;
pub const GET_SPL: u8 = 0x0B;
pub const GET_SPPT: u8 = 0x0D;
pub const GET_FPPT: u8 = 0x0F;
pub const SET_STT_MIN_LIMIT: u8 = 0x18;
pub const SET_STT_LIMIT_APU: u8 = 0x19;
pub const SET_STT_LIMIT_HS2: u8 = 0x1A;
pub const SET_SPPT_APU_ONLY: u8 = 0x1D;

/// ACPI ids of the PMF device (`amd_pmf_acpi_ids`). `AMDI0100` is in Linux's table too but
/// only bound with `force_load`, so it is left out.
pub const IDS: [&str; 7] = ["AMDI0102", "AMDI0103", "AMDI0105", "AMDI0107", "AMDI0108", "AMDI0109", "AMDI0112"];

/// `PMF_IF_V2`: firmware whose slider goes through `APTS` instead of the table here.
pub const IF_V2: u16 = 2;

/// The PMF mailbox for a root complex (00:00.0) device id (`pmf_pci_ids`); `None`: Linux's
/// PMF driver does not load at all.
pub fn mailbox_for(root_device: u16) -> Option<Layout> {
    match root_device {
        0x14B5 | 0x14E8 | 0x1507 | 0x1122 => Some(mailbox::PMF_V1),
        0x115B => Some(mailbox::PMF_V2),
        _ => None,
    }
}

/// `APMF(0)`: interface version and the functions firmware has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Interface { pub version: u16, pub notifications: u32, pub functions: u32 }

impl Interface {
    /// `apmf_if_call_store_buffer`: the size word must fit the buffer and cover the struct.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if !sized(b, 12) { return None; }
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        Some(Self { version: u16::from_le_bytes([b[2], b[3]]), notifications: u32_at(4), functions: u32_at(8) })
    }
    /// Bit n says function n+1 exists (function 0 always does).
    pub fn has(&self, function: u32) -> bool { function == 0 || (1..=32).contains(&function) && self.functions & 1 << (function - 1) != 0 }
}

/// The size checks of `apmf_if_call_store_buffer`.
fn sized(b: &[u8], need: usize) -> bool {
    if b.len() < 2 { return false; }
    let size = u16::from_le_bytes([b[0], b[1]]) as usize;
    b.len() >= size && size >= need
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source { Ac, Battery }

impl Source {
    /// `amd_pmf_get_power_source`: AC only when the system is known to be supplied.
    pub fn from_on_ac(on_ac: Option<bool>) -> Self { if on_ac == Some(true) { Source::Ac } else { Source::Battery } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slider { Performance, Balanced, PowerSaver }

impl Slider {
    pub fn name(self) -> &'static str {
        match self { Slider::Performance => "performance", Slider::Balanced => "balanced", Slider::PowerSaver => "power_saver" }
    }
}

/// One row of the static slider table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// Fast package power tracking (short bursts), mW.
    pub fppt: u32,
    /// Slow package power tracking, mW.
    pub sppt: u32,
    pub sppt_apu_only: u32,
    /// Sustained power limit, mW.
    pub spl: u32,
    /// Skin temperature tracking minimum limit, mW.
    pub stt_min: u32,
    /// Skin temperature limits, °C: APU and the second hot spot.
    pub skin_apu: u8,
    pub skin_hs2: u8,
    pub fan_id: u32,
}

pub const ROW: usize = 26;

/// The static slider table: `[source][slider]`, AC first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table { pub rows: [[Limits; 3]; 2] }

impl Table {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if !sized(b, 2 + 6 * ROW) { return None; }
        let mut t = Self::default();
        for i in 0..6 {
            let r = &b[2 + i * ROW..2 + (i + 1) * ROW];
            let u32_at = |o: usize| u32::from_le_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]);
            t.rows[i / 3][i % 3] = Limits { fppt: u32_at(0), sppt: u32_at(4), sppt_apu_only: u32_at(8), spl: u32_at(12),
                stt_min: u32_at(16), skin_apu: r[20], skin_hs2: r[21], fan_id: u32_at(22) };
        }
        Some(t)
    }
    pub fn get(&self, s: Source, m: Slider) -> &Limits {
        &self.rows[match s { Source::Ac => 0, Source::Battery => 1 }][match m { Slider::Performance => 0, Slider::Balanced => 1, Slider::PowerSaver => 2 }]
    }
    /// The rows look like limits (non-zero, fast >= slow >= sustained, at most 200 W). Linux
    /// writes whatever firmware gives; this check is ours, so that a table we misread is
    /// never written to the SMU.
    pub fn plausible(&self) -> bool {
        self.rows.iter().flatten().all(|l| l.spl > 0 && l.sppt >= l.spl && l.fppt >= l.sppt && l.spl <= 200_000)
    }
}

pub const fn q88(degrees: u8) -> u32 { (degrees as u32) << 8 }

/// Writes one row to the SMU (`amd_pmf_update_slider`, `SLIDER_OP_SET`): all seven messages,
/// as Linux, whatever each answers; the first refusal is returned for the log.
pub fn apply(r: &mut impl Regs, l: &Layout, row: &Limits) -> Result<(), Error> {
    let mut first = Ok(());
    for (msg, arg) in [(SET_SPL, row.spl), (SET_FPPT, row.fppt), (SET_SPPT, row.sppt), (SET_SPPT_APU_ONLY, row.sppt_apu_only),
                       (SET_STT_MIN_LIMIT, row.stt_min), (SET_STT_LIMIT_APU, q88(row.skin_apu)), (SET_STT_LIMIT_HS2, q88(row.skin_hs2))] {
        if let Err(e) = mailbox::send(r, l, msg, arg, false) { if first.is_ok() { first = Err(e); } }
    }
    first
}

/// Reads the SMU's current sustained, slow and fast limits (mW), asked in Linux's
/// `SLIDER_OP_GET` order (SPL, FPPT, SPPT).
pub fn current(r: &mut impl Regs, l: &Layout) -> Result<(u32, u32, u32), Error> {
    let mut get = |m| mailbox::send(r, l, m, 0, true).map(|v| v.unwrap_or(0));
    let (spl, fppt) = (get(GET_SPL)?, get(GET_FPPT)?);
    Ok((spl, get(GET_SPPT)?, fppt))
}

/// The `APMF(8)` event bit for a source and slider.
pub fn slider_event(s: Source, m: Slider) -> u8 {
    let bit = match (s, m) {
        (Source::Battery, Slider::Performance) => 0,
        (Source::Battery, Slider::Balanced) => 1,
        (Source::Battery, Slider::PowerSaver) => 3,
        (Source::Ac, Slider::Performance) => 4,
        (Source::Ac, Slider::Balanced) => 5,
        (Source::Ac, Slider::PowerSaver) => 6,
    };
    1 << bit
}

/// The `APMF(8)` argument buffer: size (3) and the event.
pub fn slider_update_arg(s: Source, m: Slider) -> [u8; 3] { [3, 0, slider_event(s, m)] }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{self, Smu};

    #[test]
    fn interface() {
        let i = Interface::parse(&[12, 0, 1, 0, 0, 0, 0, 0, 0b1000_1000, 0x01, 0, 0]).unwrap();
        assert_eq!(i.version, 1);
        assert!(i.has(FN_OS_POWER_SLIDER_UPDATE));
        assert!(i.has(FN_STATIC_SLIDER_GRANULAR));
        assert!(i.has(4));
        assert!(!i.has(FN_SBIOS_REQUESTS));
        assert!(!i.has(40));
        assert_eq!(Interface::parse(&[4, 0, 1, 0]), None);
        // The size word may not claim more than the buffer holds.
        assert_eq!(Interface::parse(&[13, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]), None);
        assert_eq!(Interface::parse(&[11, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn table_and_apply() {
        let raw = sim::slider_table();
        let t = Table::parse(&raw).unwrap();
        assert!(t.plausible());
        let perf_ac = t.get(Source::Ac, Slider::Performance);
        assert_eq!((perf_ac.spl, perf_ac.sppt, perf_ac.fppt, perf_ac.skin_apu), (70_000, 80_000, 90_000, 50));
        let saver_dc = t.get(Source::Battery, Slider::PowerSaver);
        assert_eq!(saver_dc.spl, 25_000);
        assert_eq!(Table::parse(&raw[..100]), None);
        let mut short = raw.clone();
        short[0] = 157;
        assert_eq!(Table::parse(&short), None);
        let mut longer = raw.clone();
        longer.extend_from_slice(&[0; 4]);
        longer[0] = 162;
        assert_eq!(Table::parse(&longer), Some(t));

        let mut s = Smu::new(mailbox::PMF_V1);
        apply(&mut s, &mailbox::PMF_V1, saver_dc).unwrap();
        assert_eq!(s.messages, [(SET_SPL, 25_000), (SET_FPPT, 35_000), (SET_SPPT, 30_000), (SET_SPPT_APU_ONLY, 22_000),
            (SET_STT_MIN_LIMIT, 20_000), (SET_STT_LIMIT_APU, 42 << 8), (SET_STT_LIMIT_HS2, 40 << 8)]);
        assert_eq!(current(&mut s, &mailbox::PMF_V1), Ok((25_000, 30_000, 35_000)));

        // A refusal does not stop the row: Linux sends all seven.
        s.messages.clear();
        s.refuse.push((SET_FPPT, mailbox::BUSY));
        s.refuse.push((SET_STT_MIN_LIMIT, mailbox::FAILED));
        assert_eq!(apply(&mut s, &mailbox::PMF_V1, perf_ac), Err(Error::Busy));
        assert_eq!(s.messages.len(), 7);
        assert_eq!(s.messages[6], (SET_STT_LIMIT_HS2, 48 << 8));
    }

    #[test]
    fn slider_events() {
        assert_eq!(slider_update_arg(Source::Ac, Slider::Performance), [3, 0, 0x10]);
        assert_eq!(slider_event(Source::Battery, Slider::PowerSaver), 0x08);
        assert_eq!(mailbox_for(0x1507), Some(mailbox::PMF_V1));
        assert_eq!(mailbox_for(0x115B), Some(mailbox::PMF_V2));
        assert_eq!(mailbox_for(0x1122), Some(mailbox::PMF_V1));
        assert_eq!(mailbox_for(0x15D0), None);
        assert_eq!(mailbox_for(0x1B20), None);
        assert_eq!(slider_event(Source::Ac, Slider::Balanced), 0x20);
        assert_eq!(slider_event(Source::Ac, Slider::PowerSaver), 0x40);
        assert_eq!(slider_event(Source::Battery, Slider::Performance), 0x01);
        assert_eq!(slider_event(Source::Battery, Slider::Balanced), 0x02);
        assert_eq!(Source::from_on_ac(Some(true)), Source::Ac);
        assert_eq!(Source::from_on_ac(None), Source::Battery);
        assert!(!IDS.contains(&"AMDI0100"));
    }
}
