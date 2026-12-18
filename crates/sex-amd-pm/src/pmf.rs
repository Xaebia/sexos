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
//! [`SliderV2Map`] (`APMF(9)`) + `APTS(index)` ([`AptsOutput`], [`AptsTable`]).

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

/// `PMF_IF_V2`: firmware whose slider maps through `APMF(9)` -> `APTS(index)`.
pub const IF_V2: u16 = 2;
pub const APTS_MAX_STATES: usize = 16;
pub const POWER_SOURCE_MAX: usize = 2;
pub const POWER_MODE_V2_MAX: usize = 4;
pub const APTS_ROW: usize = 20;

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

/// The `APMF(7)` (`FN_SET_FAN_IDX`) argument buffer: size (6) and `fan_table_idx`.
pub fn fan_idx_arg(fan_idx: u32) -> [u8; 6] {
    let f = fan_idx.to_le_bytes();
    [6, 0, f[0], f[1], f[2], f[3]]
}

/// `APMF(9)` answer on `PMF_IF_V2` (`struct apmf_static_slider_granular_output_v2`):
/// maps `[power_source][power_mode_v2]` to an `APTS` state index (`< APTS_MAX_STATES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliderV2Map {
    pub states: [[u8; POWER_MODE_V2_MAX]; POWER_SOURCE_MAX],
}

impl SliderV2Map {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if !sized(b, 2 + POWER_SOURCE_MAX * POWER_MODE_V2_MAX) {
            return None;
        }
        let mut states = [[0u8; POWER_MODE_V2_MAX]; POWER_SOURCE_MAX];
        for src in 0..POWER_SOURCE_MAX {
            let base = 2 + src * POWER_MODE_V2_MAX;
            states[src].copy_from_slice(&b[base..base + POWER_MODE_V2_MAX]);
        }
        Some(Self { states })
    }

    /// Resolves the `APTS` state index (`< APTS_MAX_STATES`) for `(source, slider)`.
    /// Mode order in Linux `enum power_modes_v2`:
    /// 0 = BestPerformance, 1 = Balanced, 2 = BestPowerEfficiency, 3 = EnergySave.
    pub fn state_index(&self, s: Source, m: Slider) -> Option<u8> {
        let row = &self.states[match s { Source::Ac => 0, Source::Battery => 1 }];
        let idx = match m {
            Slider::Performance => row[0],
            Slider::Balanced => row[1],
            Slider::PowerSaver => if (row[3] as usize) < APTS_MAX_STATES { row[3] } else { row[2] },
        };
        ((idx as usize) < APTS_MAX_STATES).then_some(idx)
    }
}

/// One `APTS(index)` answer (`struct amd_pmf_apts_granular_output`: `size: u16` + 20-byte `amd_pmf_apts_output`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AptsOutput {
    pub table_version: u16,
    pub fan_table_idx: u32,
    pub limits: Limits,
}

impl AptsOutput {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if !sized(b, 2 + APTS_ROW) {
            return None;
        }
        let r = &b[2..2 + APTS_ROW];
        let u32_at = |o: usize| u32::from_le_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]);
        let table_version = u16::from_le_bytes([r[0], r[1]]);
        let fan_table_idx = u32_at(2);
        let spl = u32_at(6);
        let sppt_apu_only = u32_at(10);
        let stt_min = u32_at(14);
        let skin_apu = r[18];
        let skin_hs2 = r[19];
        Some(Self {
            table_version,
            fan_table_idx,
            limits: Limits {
                fppt: 0,
                sppt: 0,
                sppt_apu_only,
                spl,
                stt_min,
                skin_apu,
                skin_hs2,
                fan_id: fan_table_idx,
            },
        })
    }

    pub fn plausible(&self) -> bool {
        self.limits.spl > 0 && self.limits.spl <= 200_000
    }
}

/// Resolved `PMF_IF_V2` static slider mapping and per-state `APTS` rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AptsTable {
    pub map: SliderV2Map,
    pub states: [Option<AptsOutput>; APTS_MAX_STATES],
}

impl AptsTable {
    pub fn get(&self, s: Source, m: Slider) -> Option<&AptsOutput> {
        let idx = self.map.state_index(s, m)? as usize;
        self.states.get(idx)?.as_ref()
    }

    pub fn plausible(&self) -> bool {
        [Source::Ac, Source::Battery].into_iter().all(|s| {
            [Slider::Performance, Slider::Balanced, Slider::PowerSaver]
                .into_iter()
                .all(|m| self.get(s, m).is_some_and(AptsOutput::plausible))
        })
    }
}

/// Writes one `PMF_IF_V2` `APTS` state to the SMU (SPL, SPPT_APU_ONLY, STT_MIN, STT_LIMIT_APU, STT_LIMIT_HS2).
pub fn apply_v2(r: &mut impl Regs, l: &Layout, out: &AptsOutput) -> Result<(), Error> {
    let mut first = Ok(());
    let row = &out.limits;
    for (msg, arg) in [
        (SET_SPL, row.spl),
        (SET_SPPT_APU_ONLY, row.sppt_apu_only),
        (SET_STT_MIN_LIMIT, row.stt_min),
        (SET_STT_LIMIT_APU, q88(row.skin_apu)),
        (SET_STT_LIMIT_HS2, q88(row.skin_hs2)),
    ] {
        if let Err(e) = mailbox::send(r, l, msg, arg, false) {
            if first.is_ok() {
                first = Err(e);
            }
        }
    }
    first
}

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

    #[test]
    fn pmf_if_v2_apts_map_parse_bounds_and_apply() {
        let map_buf = [
            10, 0, // size
            2, 1, 0, 0, // AC: Perf=2, Bal=1, Eff=0, Sav=0
            5, 4, 3, 16, // Battery: Perf=5, Bal=4, Eff=3, Sav=16 (out of bounds -> falls back to Eff=3)
        ];
        let map = SliderV2Map::parse(&map_buf).unwrap();
        assert_eq!(map.state_index(Source::Ac, Slider::Performance), Some(2));
        assert_eq!(map.state_index(Source::Ac, Slider::Balanced), Some(1));
        assert_eq!(map.state_index(Source::Ac, Slider::PowerSaver), Some(0));
        assert_eq!(map.state_index(Source::Battery, Slider::Performance), Some(5));
        assert_eq!(map.state_index(Source::Battery, Slider::PowerSaver), Some(3));

        // Reject out-of-range states cleanly (CVE-2026-143411 style guard).
        let bad_map = SliderV2Map::parse(&[10, 0, 16, 17, 18, 19, 20, 21, 22, 23]).unwrap();
        assert_eq!(bad_map.state_index(Source::Ac, Slider::Performance), None);
        assert_eq!(bad_map.state_index(Source::Battery, Slider::PowerSaver), None);
        assert_eq!(SliderV2Map::parse(&map_buf[..9]), None);

        let make_apts = |fan: u32, spl: u32, apu_only: u32, stt_min: u32, t_apu: u8, t_hs2: u8| {
            let mut b = [0u8; 2 + APTS_ROW];
            b[0..2].copy_from_slice(&((2 + APTS_ROW) as u16).to_le_bytes());
            b[2..4].copy_from_slice(&1u16.to_le_bytes()); // table_version
            b[4..8].copy_from_slice(&fan.to_le_bytes());
            b[8..12].copy_from_slice(&spl.to_le_bytes());
            b[12..16].copy_from_slice(&apu_only.to_le_bytes());
            b[16..20].copy_from_slice(&stt_min.to_le_bytes());
            b[20] = t_apu;
            b[21] = t_hs2;
            b
        };

        let mut table = AptsTable { map, states: [None; APTS_MAX_STATES] };
        table.states[0] = AptsOutput::parse(&make_apts(1, 35_000, 30_000, 25_000, 44, 42));
        table.states[1] = AptsOutput::parse(&make_apts(2, 55_000, 45_000, 35_000, 47, 45));
        table.states[2] = AptsOutput::parse(&make_apts(3, 80_000, 65_000, 45_000, 50, 48));
        table.states[3] = AptsOutput::parse(&make_apts(0, 20_000, 18_000, 15_000, 41, 39));
        table.states[4] = AptsOutput::parse(&make_apts(1, 30_000, 25_000, 20_000, 43, 41));
        table.states[5] = AptsOutput::parse(&make_apts(2, 45_000, 35_000, 28_000, 46, 44));
        assert!(table.plausible());
        assert_eq!(AptsOutput::parse(&[10, 0, 0]), None);

        let ac_perf = table.get(Source::Ac, Slider::Performance).unwrap();
        assert_eq!((ac_perf.table_version, ac_perf.fan_table_idx, ac_perf.limits.spl), (1, 3, 80_000));
        assert_eq!(fan_idx_arg(ac_perf.fan_table_idx), [6, 0, 3, 0, 0, 0]);

        let mut s = Smu::new(mailbox::PMF_V1);
        apply_v2(&mut s, &mailbox::PMF_V1, ac_perf).unwrap();
        assert_eq!(s.messages, [
            (SET_SPL, 80_000),
            (SET_SPPT_APU_ONLY, 65_000),
            (SET_STT_MIN_LIMIT, 45_000),
            (SET_STT_LIMIT_APU, 50 << 8),
            (SET_STT_LIMIT_HS2, 48 << 8),
        ]);
    }
}
