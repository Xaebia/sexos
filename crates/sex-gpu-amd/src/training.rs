// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DisplayPort 8b/10b link training over DPCD AUX (slice A5c), the way amdgpu's
//! DC does it (`link_dp_training.c`, `link_dp_training_8b_10b.c`,
//! `link_dp_capability.c`, `link_dp_phy.c`): receiver caps, the eDP 1.4
//! intermediate link rate table (ILR) and the smallest link that carries the
//! stream (`edp_decide_link_settings`), then clock recovery and channel
//! equalization with the sink's voltage-swing / pre-emphasis requests, DC's
//! retry counts and waits, and the switch to the idle pattern.
//!
//! The source side (PHY drive levels, the DIG's training pattern) and the
//! waits go through [`Hw`], so the same code drives the DCN link encoder and
//! the command tables in the modeset and a simulated sink in the host tests.
//! LTTPR non-transparent mode, 128b/132b, FEC and DPIA are not implemented
//! (eDP panels have none of them; DC itself only uses FEC on eDP with DSC).

use crate::Error;

/// DPCD addresses (drm_dp.h).
pub mod dpcd {
    pub const REV: u32 = 0x000;
    pub const MAX_LINK_RATE: u32 = 0x001;
    pub const MAX_LANE_COUNT: u32 = 0x002;
    pub const MAX_DOWNSPREAD: u32 = 0x003;
    pub const EDP_CONFIGURATION_CAP: u32 = 0x00D;
    pub const TRAINING_AUX_RD_INTERVAL: u32 = 0x00E;
    pub const SUPPORTED_LINK_RATES: u32 = 0x010;
    pub const LINK_BW_SET: u32 = 0x100;
    pub const LANE_COUNT_SET: u32 = 0x101;
    pub const TRAINING_PATTERN_SET: u32 = 0x102;
    pub const TRAINING_LANE0_SET: u32 = 0x103;
    pub const DOWNSPREAD_CTRL: u32 = 0x107;
    pub const MAIN_LINK_CHANNEL_CODING_SET: u32 = 0x108;
    pub const EDP_CONFIGURATION_SET: u32 = 0x10A;
    pub const LINK_RATE_SET: u32 = 0x115;
    pub const SINK_COUNT: u32 = 0x200;
    pub const LANE0_1_STATUS: u32 = 0x202;
    pub const SINK_STATUS: u32 = 0x205;
    pub const SET_POWER: u32 = 0x600;
    pub const EDP_DPCD_REV: u32 = 0x700;
    pub const SET_POWER_D0: u8 = 1;
    pub const SET_POWER_D3: u8 = 2;
    pub const RECEIVE_PORT_0_STATUS: u8 = 1 << 0;
}

/// DC's `enum dc_link_rate` (multiples of 0.27 Gbps per lane).
pub mod rate {
    pub const RBR: u8 = 0x06;
    pub const RATE_2: u8 = 0x08;
    pub const RATE_3: u8 = 0x09;
    pub const HBR: u8 = 0x0A;
    pub const RBR2: u8 = 0x0C;
    pub const RATE_6: u8 = 0x10;
    pub const HBR2: u8 = 0x14;
    pub const RATE_8: u8 = 0x19;
    pub const HBR3: u8 = 0x1E;
}
/// LINK_RATE_REF_FREQ_IN_KHZ.
pub const LINK_RATE_REF_KHZ: u32 = 27_000;
/// LINK_TRAINING_MAX_RETRY_COUNT, LINK_TRAINING_MAX_CR_RETRY.
pub const MAX_RETRY_COUNT: u32 = 5;
pub const MAX_CR_RETRY: u32 = 100;
/// LINK_TRAINING_ATTEMPTS (link_dpms.c) and LINK_TRAINING_RETRY_DELAY (ms).
pub const ATTEMPTS: u32 = 4;
pub const RETRY_DELAY_MS: u32 = 50;
/// POST_LT_ADJ_REQ_LIMIT, POST_LT_ADJ_REQ_TIMEOUT (1 ms polls).
pub const POST_LT_ADJ_REQ_LIMIT: u32 = 6;
pub const POST_LT_ADJ_REQ_TIMEOUT: u32 = 200;
/// LINK_SPREAD_05_DOWNSPREAD_30KHZ: DC trains with it unless `dp_ss_off`,
/// which amdgpu never sets.
pub const SPREAD_05_30KHZ: u8 = 0x10;
const VOLTAGE_SWING_MAX: u8 = 3;
const PRE_EMPHASIS_MAX: u8 = 3;
/// `voltage_swing_to_pre_emphasis`: the most pre-emphasis each swing allows.
const MAX_PE_FOR_VS: [u8; 4] = [3, 2, 1, 0];

/// What DC's `link_rate_in_khz` multiplier table knows (linkRateInKHzToLinkRateMultiplier),
/// 8b/10b only.
pub fn rate_from_khz(khz: u32) -> Option<u8> {
    Some(match khz {
        1_620_000 => rate::RBR, 2_160_000 => rate::RATE_2, 2_430_000 => rate::RATE_3, 2_700_000 => rate::HBR,
        3_240_000 => rate::RBR2, 4_320_000 => rate::RATE_6, 5_400_000 => rate::HBR2, 6_750_000 => rate::RATE_8,
        8_100_000 => rate::HBR3, _ => return None,
    })
}

/// `get_link_rate_from_max_link_bw`: DPCD 0x001 rounded down to RBR/HBR/HBR2/HBR3.
pub fn rate_from_max_link_bw(bw: u8) -> u8 {
    if bw >= rate::HBR3 { rate::HBR3 } else if bw >= rate::HBR2 { rate::HBR2 } else if bw >= rate::HBR { rate::HBR }
    else if bw >= rate::RBR { rate::RBR } else { 0 }
}

/// The receiver's capabilities DC's `retrieve_link_cap` / `detect_edp_sink_caps` keep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinkCaps {
    pub rev: u8,
    /// Reported (= verified, for eDP) link rate and lane count.
    pub max_rate: u8,
    pub max_lanes: u8,
    pub tps3: bool,
    pub tps4: bool,
    pub post_lt_adj: bool,
    /// DPCD 0x00E (only read when rev >= 1.2).
    pub aux_rd_interval: u8,
    /// DPCD 0x00D bit 0: alternate scrambler reset (DC's `panel_mode_edp`).
    pub panel_mode_edp: bool,
    pub edp_rev: u8,
    /// eDP 1.4 intermediate link rates in DPCD order (`edp_supported_link_rates`).
    pub ilr: [u8; 8],
    pub ilr_count: u8,
}

/// Read the caps the way DC does for eDP: 16 bytes from 0x000, the ILR table
/// when DPCD rev >= 1.3, then the eDP revision.
pub fn read_caps(hw: &mut impl Hw, edp: bool) -> Result<SinkCaps, Error> {
    let mut d = [0u8; 16];
    hw.dpcd_read(dpcd::REV, &mut d)?;
    let mut c = SinkCaps { rev: d[0], max_rate: rate_from_max_link_bw(d[1]), max_lanes: d[2] & 0x1F,
        post_lt_adj: d[2] & (1 << 5) != 0, tps3: d[2] & (1 << 6) != 0, tps4: d[3] & (1 << 7) != 0,
        panel_mode_edp: d[0x0D] & 1 != 0, aux_rd_interval: if d[0] >= 0x12 { d[0x0E] } else { 0 }, ..SinkCaps::default() };
    if edp && c.rev >= 0x13 {
        let mut t = [0u8; 16];
        // DC ignores a failed read here (the table stays zero).
        let _ = hw.dpcd_read(dpcd::SUPPORTED_LINK_RATES, &mut t);
        for e in t.chunks(2) {
            let khz = (e[1] as u32 * 0x100 + e[0] as u32) * 200;
            if khz != 0 {
                c.ilr[c.ilr_count as usize] = rate_from_khz(khz).unwrap_or(0);
                c.ilr_count += 1;
            }
        }
    }
    if edp {
        let mut r = [0u8; 1];
        if hw.dpcd_read(dpcd::EDP_DPCD_REV, &mut r).is_ok() { c.edp_rev = r[0]; }
    }
    Ok(c)
}

/// Link rate, lane count, spread, and the ILR index when the rate came from the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkSettings { pub rate: u8, pub lanes: u8, pub spread: u8, pub rate_set: Option<u8> }
impl LinkSettings {
    /// `dp_link_bandwidth_kbps` for 8b/10b without FEC: rate x 27 MHz x 10 bits
    /// per lane, 80 % payload.
    pub fn bandwidth_kbps(&self) -> u32 {
        let per_lane = self.rate as u64 * LINK_RATE_REF_KHZ as u64 * 10;
        (per_lane * self.lanes as u64 / 10_000 * 8_000) as u32
    }
    pub fn symbol_khz(&self) -> u32 { self.rate as u32 * LINK_RATE_REF_KHZ }
}

/// `dc_bandwidth_in_kbps_from_timing` for RGB 4:4:4.
pub fn stream_kbps(pixel_khz: u32, bpc: u32) -> u32 { pixel_khz * bpc * 3 }

/// `edp_decide_link_settings`: with the ILR table (and DC's ILR optimization,
/// on for DCN 3.5), the smallest table rate and lane count carrying the
/// stream, lanes first; otherwise the verified caps.
pub fn decide_edp(c: &SinkCaps, req_kbps: u32) -> Option<LinkSettings> {
    let max = LinkSettings { rate: c.max_rate, lanes: c.max_lanes.min(4), spread: SPREAD_05_30KHZ, rate_set: None };
    if c.ilr_count == 0 { return (max.rate != 0 && max.lanes != 0).then_some(max); }
    let mut cur = LinkSettings { rate: c.ilr[0], lanes: 1, spread: SPREAD_05_30KHZ, rate_set: Some(0) };
    // UHBR10 in DC's enum: past every 8b/10b rate, so it ends the search.
    const PAST_8B10B: u8 = 0xFF;
    while cur.rate <= max.rate {
        if req_kbps <= cur.bandwidth_kbps() { return Some(cur); }
        if cur.lanes < max.lanes { cur.lanes = if cur.lanes == 1 { 2 } else { 4 }; }
        else {
            // increase_edp_link_rate, including its step to the entry past the
            // table (rate 0), which only grows the lane count again.
            match cur.rate_set {
                Some(i) if (i as usize) < c.ilr_count as usize => {
                    let n = i + 1;
                    cur.rate_set = Some(n);
                    cur.rate = if (n as usize) < c.ilr.len() { c.ilr[n as usize] } else { 0 };
                }
                _ => { cur.rate_set = None; cur.rate = PAST_8B10B; }
            }
        }
    }
    None
}

/// Drive levels (`dc_lane_settings`, 8b/10b part).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lane { pub swing: u8, pub pre_emphasis: u8, pub post_cursor2: u8 }
impl Lane {
    /// The `dplaneset` byte `dcn10_link_encoder_dp_set_lane_settings` hands the
    /// transmitter table (`dpcd_training_lane_set` with only the swing,
    /// pre-emphasis and, at HBR2, post-cursor2 fields filled).
    pub fn table(&self, rate: u8) -> u8 {
        self.swing | self.pre_emphasis << 3 | if rate == rate::HBR2 { self.post_cursor2 << 6 } else { 0 }
    }
    /// `dp_hw_to_dpcd_lane_settings`: TRAINING_LANEx_SET with the max-reached bits.
    pub fn dpcd(&self) -> u8 {
        self.swing | (((self.swing == VOLTAGE_SWING_MAX) as u8) << 2) | (self.pre_emphasis << 3)
            | (((self.pre_emphasis == PRE_EMPHASIS_MAX) as u8) << 5)
    }
}

/// Training patterns (`dc_dp_training_pattern`, 8b/10b).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pattern { Tps1, Tps2, Tps3, Tps4 }
impl Pattern {
    /// DP_DPHY_TRAINING_PATTERN_SEL index (dcn10_link_encoder_dp_set_phy_pattern).
    pub fn hw_index(self) -> u32 { self as u32 }
    /// `dp_training_pattern_to_dpcd_training_pattern` with
    /// `dp_initialize_scrambling_data_symbols` (bit 5, TPS1..3).
    pub fn dpcd(self) -> u8 { match self { Pattern::Tps1 => 1 | 0x20, Pattern::Tps2 => 2 | 0x20, Pattern::Tps3 => 3 | 0x20, Pattern::Tps4 => 7 } }
}

/// Why training stopped (`enum link_training_result`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome { Success, CrFailLane0, CrFailLane1, CrFailLane23, EqFailCr, EqFailCrPartial, EqFailEq, LqaFail, LinkLoss, Hw }
impl Outcome {
    pub fn name(&self) -> &'static str {
        match self {
            Outcome::Success => "success", Outcome::CrFailLane0 => "clock_recovery_lane0", Outcome::CrFailLane1 => "clock_recovery_lane1",
            Outcome::CrFailLane23 => "clock_recovery_lane23", Outcome::EqFailCr => "equalization_lost_clock_recovery",
            Outcome::EqFailCrPartial => "equalization_lost_clock_recovery_partial", Outcome::EqFailEq => "equalization",
            Outcome::LqaFail => "post_training_adjust", Outcome::LinkLoss => "link_loss_after_training", Outcome::Hw => "source_hardware",
        }
    }
}

/// The source side of a link and the AUX channel.
pub trait Hw {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), Error>;
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), Error>;
    fn delay_us(&mut self, us: u32);
    /// The DIG outputs a training pattern (`dp_set_hw_training_pattern`).
    fn set_pattern(&mut self, p: Pattern) -> Result<(), Error>;
    /// The PHY drive levels for every trained lane (`dp_set_hw_lane_settings`).
    fn set_lanes(&mut self, link: &LinkSettings, lanes: &[Lane; 4]) -> Result<(), Error>;
    /// Back to video: training complete, panel mode, scrambler (`DP_TEST_PATTERN_VIDEO_MODE`).
    fn set_video(&mut self) -> Result<(), Error>;
}

/// One training's settings (`link_training_settings`, 8b/10b, no LTTPR).
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub link: LinkSettings,
    pub cr_pattern_us: u32,
    pub eq_pattern_us: u32,
    pub eq_pattern: Pattern,
    pub hw: [Lane; 4],
    pub dpcd: [u8; 4],
}

/// `decide_8b_10b_training_settings` for a sink without LTTPR. The DCN 3.5 link
/// encoder can send TPS3 and TPS4 (`link_enc_feature`).
pub fn decide(link: LinkSettings, c: &SinkCaps) -> Settings {
    let code = c.aux_rd_interval & 0x7F;
    let eq_pattern_us = match code { 0 => 400, 1 => 4000, 2 => 8000, 3 => 12000, 4 => 16000, 5 => 32000, 6 => 64000, _ => 400 };
    // get_cr_training_aux_rd_interval: 100 us, or 400 us (not non-transparent) when
    // the register is non-zero, or its value x 4 ms when that is non-zero.
    let mut cr_pattern_us = 100;
    if c.aux_rd_interval != 0 { cr_pattern_us = 400; if code != 0 { cr_pattern_us = code as u32 * 4000; } }
    let eq_pattern = if c.tps4 { Pattern::Tps4 } else if c.tps3 { Pattern::Tps3 } else { Pattern::Tps2 };
    let hw = [Lane::default(); 4];
    Settings { link, cr_pattern_us, eq_pattern_us, eq_pattern, hw, dpcd: hw.map(|l| l.dpcd()) }
}

/// Lane status and adjust requests (`dp_get_lane_status_and_lane_adjust`).
#[derive(Clone, Copy, Debug, Default)]
struct Status { lane: [u8; 4], adjust: [u8; 4], align: u8 }
impl Status {
    fn cr_done(&self, n: u8) -> bool { (0..n as usize).all(|l| self.lane[l] & 1 != 0) }
    fn eq_done(&self, n: u8) -> bool { (0..n as usize).all(|l| self.lane[l] & 2 != 0) }
    fn locked(&self, n: u8) -> bool { (0..n as usize).all(|l| self.lane[l] & 4 != 0) }
    fn aligned(&self) -> bool { self.align & 1 != 0 }
}
fn read_status(hw: &mut impl Hw, lanes: u8, st: &mut Status) {
    let mut b = [0u8; 6];
    // A failed read keeps the last status (DC only aborts on it for DPIA).
    if hw.dpcd_read(dpcd::LANE0_1_STATUS, &mut b).is_err() { return; }
    for l in 0..lanes as usize {
        st.lane[l] = (b[l / 2] >> (4 * (l % 2))) & 0xF;
        st.adjust[l] = (b[4 + l / 2] >> (4 * (l % 2))) & 0xF;
    }
    st.align = b[2];
}

/// `dp_decide_lane_settings` with `disallow_per_lane_settings` and
/// `always_match_dpcd_with_hw_lane_settings`: every lane gets the highest
/// request, clamped to the pre-emphasis its swing allows.
fn adopt(s: &mut Settings, st: &Status) {
    let n = s.link.lanes as usize;
    let mut vs = st.adjust[0] & 3;
    let mut pe = (st.adjust[0] >> 2) & 3;
    for l in 1..n { vs = vs.max(st.adjust[l] & 3); pe = pe.max((st.adjust[l] >> 2) & 3); }
    vs = vs.min(VOLTAGE_SWING_MAX);
    pe = pe.min(PRE_EMPHASIS_MAX).min(MAX_PE_FOR_VS[vs as usize]);
    for l in 0..4 { s.hw[l].swing = vs; s.hw[l].pre_emphasis = pe; s.dpcd[l] = s.hw[l].dpcd(); }
}

fn set_hw_lanes(hw: &mut impl Hw, s: &Settings) -> Result<(), Outcome> { hw.set_lanes(&s.link, &s.hw).map_err(|_| Outcome::Hw) }

/// `dpcd_set_lt_pattern_and_lane_settings`: pattern and lane sets in one burst.
fn write_pattern_and_lanes(hw: &mut impl Hw, s: &Settings, p: Pattern) {
    let mut b = [0u8; 5];
    b[0] = p.dpcd();
    b[1..1 + s.link.lanes as usize].copy_from_slice(&s.dpcd[..s.link.lanes as usize]);
    let _ = hw.dpcd_write(dpcd::TRAINING_PATTERN_SET, &b[..1 + s.link.lanes as usize]);
}
fn write_lanes(hw: &mut impl Hw, s: &Settings) { let _ = hw.dpcd_write(dpcd::TRAINING_LANE0_SET, &s.dpcd[..s.link.lanes as usize]); }

/// `perform_8b_10b_clock_recovery_sequence` (DPRX).
pub fn clock_recovery(hw: &mut impl Hw, s: &mut Settings) -> Outcome {
    let n = s.link.lanes;
    let mut st = Status::default();
    if hw.set_pattern(Pattern::Tps1).is_err() { return Outcome::Hw; }
    let (mut retries_cr, mut retry_count) = (0, 0);
    while retries_cr < MAX_RETRY_COUNT && retry_count < MAX_CR_RETRY {
        if let Err(o) = set_hw_lanes(hw, s) { return o; }
        if retry_count == 0 { write_pattern_and_lanes(hw, s, Pattern::Tps1); } else { write_lanes(hw, s); }
        hw.delay_us(s.cr_pattern_us);
        read_status(hw, n, &mut st);
        if st.cr_done(n) { return Outcome::Success; }
        if (0..n as usize).any(|l| s.dpcd[l] & 3 == VOLTAGE_SWING_MAX) { break; }
        if s.dpcd[0] & 3 == st.adjust[0] & 3 { retries_cr += 1; } else { retries_cr = 0; }
        adopt(s, &st);
        retry_count += 1;
    }
    // dp_get_cr_failure
    if n >= 1 && st.lane[0] & 1 == 0 { Outcome::CrFailLane0 }
    else if n >= 2 && st.lane[1] & 1 == 0 { Outcome::CrFailLane1 }
    else if n >= 4 && (st.lane[2] & 1 == 0 || st.lane[3] & 1 == 0) { Outcome::CrFailLane23 }
    else { Outcome::Success }
}

/// `perform_8b_10b_channel_equalization_sequence` (DPRX).
pub fn channel_equalization(hw: &mut impl Hw, s: &mut Settings) -> Outcome {
    let n = s.link.lanes;
    let p = s.eq_pattern;
    let mut st = Status::default();
    if hw.set_pattern(p).is_err() { return Outcome::Hw; }
    for retries in 0..=MAX_RETRY_COUNT {
        if let Err(o) = set_hw_lanes(hw, s) { return o; }
        if retries == 0 { write_pattern_and_lanes(hw, s, p); } else { write_lanes(hw, s); }
        hw.delay_us(s.eq_pattern_us);
        read_status(hw, n, &mut st);
        if !st.cr_done(n) { return if st.lane[0] & 1 != 0 { Outcome::EqFailCrPartial } else { Outcome::EqFailCr }; }
        if st.eq_done(n) && st.locked(n) && st.aligned() { return Outcome::Success; }
        adopt(s, &st);
    }
    Outcome::EqFailEq
}

/// `dpcd_set_link_settings`.
fn set_link_settings(hw: &mut impl Hw, s: &Settings, c: &SinkCaps, edp: bool) {
    let _ = hw.dpcd_write(dpcd::DOWNSPREAD_CTRL, &[s.link.spread]);
    let granted = (s.eq_pattern < Pattern::Tps4 && c.post_lt_adj) as u8;
    let _ = hw.dpcd_write(dpcd::LANE_COUNT_SET, &[s.link.lanes | granted << 5 | 1 << 7]);
    match s.link.rate_set {
        Some(i) if c.rev >= 0x13 => {
            if edp { let mut t = [0u8; 16]; let _ = hw.dpcd_read(dpcd::SUPPORTED_LINK_RATES, &mut t); }
            // eDP 1.4b and older need 0x100 cleared first (DP_EDP_14b = 5).
            if c.edp_rev <= 5 { let _ = hw.dpcd_write(dpcd::LINK_BW_SET, &[0]); }
            let _ = hw.dpcd_write(dpcd::LINK_RATE_SET, &[i]);
        }
        _ => { let _ = hw.dpcd_write(dpcd::LINK_BW_SET, &[s.link.rate]); }
    }
}

/// `dp_perform_link_training` for 8b/10b on a sink without LTTPR: exit any
/// training, channel coding 8b/10b, link settings, CR, EQ, exit training,
/// then `dp_transition_to_video_idle`.
pub fn train(hw: &mut impl Hw, c: &SinkCaps, link: LinkSettings, edp: bool) -> Outcome {
    let mut s = decide(link, c);
    let _ = hw.dpcd_write(dpcd::TRAINING_PATTERN_SET, &[0]);
    // dpcd_configure_lttpr_mode writes nothing without an LTTPR; FEC stays not
    // ready (dp_should_enable_fec is false on eDP without DSC).
    let _ = hw.dpcd_write(dpcd::MAIN_LINK_CHANNEL_CODING_SET, &[1]);
    set_link_settings(hw, &s, c, edp);
    let mut status = clock_recovery(hw, &mut s);
    if status == Outcome::Success { status = channel_equalization(hw, &mut s); }
    let _ = hw.dpcd_write(dpcd::TRAINING_PATTERN_SET, &[0]);
    // skip_video_pattern is false only at RBR; either way a success goes to video idle.
    if status == Outcome::Success || link.rate == rate::RBR { status = video_idle(hw, c, &mut s, status, edp); }
    status
}

/// `dp_transition_to_video_idle`.
fn video_idle(hw: &mut impl Hw, c: &SinkCaps, s: &mut Settings, mut status: Outcome, edp: bool) -> Outcome {
    if hw.set_video().is_err() { return Outcome::Hw; }
    if !c.post_lt_adj || s.eq_pattern >= Pattern::Tps4 {
        if !edp && status == Outcome::Success {
            hw.delay_us(5000);
            // dp_check_link_loss_status: six bytes from SINK_COUNT (0x200); every
            // lane still has CR, EQ and symbol lock, and the lanes are aligned.
            let mut b = [0u8; 6];
            let _ = hw.dpcd_read(dpcd::SINK_COUNT, &mut b);
            let lost = (0..s.link.lanes as usize).any(|l| {
                let ln = (b[2 + l / 2] >> (4 * (l % 2))) & 0xF;
                ln & 7 != 7 || b[4] & 1 == 0
            });
            if lost { status = Outcome::LinkLoss; }
        }
        return status;
    }
    if status == Outcome::Success && !post_lt_adjust(hw, s) { status = Outcome::LqaFail; }
    let _ = hw.dpcd_write(dpcd::LANE_COUNT_SET, &[s.link.lanes | 1 << 7]);
    status
}

/// `perform_post_lt_adj_req_sequence`.
fn post_lt_adjust(hw: &mut impl Hw, s: &mut Settings) -> bool {
    let n = s.link.lanes;
    let mut st = Status::default();
    for _ in 0..POST_LT_ADJ_REQ_LIMIT {
        let mut changed = false;
        for _ in 0..POST_LT_ADJ_REQ_TIMEOUT {
            read_status(hw, n, &mut st);
            if st.align & 2 == 0 { return true; }
            if !st.cr_done(n) { return false; }
            if !st.eq_done(n) || !st.locked(n) || !st.aligned() { return false; }
            if (0..n as usize).any(|l| s.dpcd[l] & 3 != st.adjust[l] & 3 || (s.dpcd[l] >> 3) & 3 != (st.adjust[l] >> 2) & 3) {
                adopt(s, &st);
                // dp_set_drive_settings
                if hw.set_lanes(&s.link, &s.hw).is_err() { return false; }
                write_lanes(hw, s);
                changed = true;
                break;
            }
            hw.delay_us(1000);
        }
        if !changed { return true; }
    }
    true
}
