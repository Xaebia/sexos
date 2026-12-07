// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The periodic DM tracking: what Linux rtw89's `rtw89_track_work` (core.c,
//! every `RTW89_TRACK_WORK_PERIOD`, 2 s) does on an RTL8852C with one
//! station interface, in its order, plus the 100 ms `rtw89_track_ps_work`
//! and the 250 ms CFO work (`rtw89_phy_cfo_track_work`).
//!
//! `Track::track` starts one run with the inputs the rest of the driver
//! has (`Inputs`); `Track::advance` runs it one bounded step at a time:
//!
//! 1. `rtw89_traffic_stats_track`: the 2 s throughput of the device and of
//!    the interface (bytes counted by `on_tx_data` / `on_rx_data`), and the
//!    throughput offload command for an infrastructure interface.
//! 2. Scanning: nothing more.
//! 3. `rtw89_leave_lps`: `Step::Request(Request::LeaveLps)`.
//! 4. `rtw89_phy_stat_track`: the thermal meter of both paths into their
//!    averages; the lowest station RSSI (`rssi_min`).
//! 5. `rtw89_phy_env_monitor_track`: the IFS-CLM / EDCCA-CLM results, the
//!    next 1900 ms IFS-CLM measurement.
//! 6. `rtw89_phy_dig`: the packet-detect thresholds from the RSSI and the
//!    false-alarm ratio (the 8852C has no IGI control, but CCK PD).
//! 7. `rtw8852c_rfk_track`: DPK power scaling against the thermal drift,
//!    LCK on a thermal change of 8, and the RX DCK decision on a change of
//!    12 (`Request::RxDck`, run by the caller).
//! 8. `rtw89_phy_ra_update`: `Request::RaUpdate` (the caller runs
//!    `join::Join::ra_update(ra::RC_SUPP_RATES_CHANGED)`).
//! 9. `rtw89_phy_cfo_track`: crystal capacitance and digital CFO
//!    compensation from the preamble CFOs of frames to us (`on_ppdu`).
//! 10. `rtw89_phy_edcca_track`: the EDCCA level from the RSSI.
//! 11. `rtw89_enter_lps_track`: `Request::EnterLps` when allowed.
//!
//! Calls of the track work that do nothing on this chip, or for this
//! driver's one station interface: `rtw89_hci_recalc_int_mit` (PCIe
//! interrupt mitigation, not done by this crate), `rtw89_mac_bf_monitor_track`
//! (only with more than one beamformee), `rtw89_core_bcn_track` (beacon
//! statistics, given as `Lps::bcn_track_can_lps`), the thermal protections
//! (`thermal_prot_th` is 0 without a DMI quirk, `thermal_prot_vmax` 0 on
//! 802.11ax), `rtw89_phy_stat_update` (debugfs only),
//! `rtw89_phy_tx_path_div_track` (`tx_path_diversity` is only set for
//! 1T2R firmware), `rtw89_phy_antdiv_track` (no antenna diversity),
//! `rtw89_phy_ul_tb_ctrl_track` (`ul_tb_waveform_ctrl` false), the EDCCA
//! log (debug only), `rtw89_sar_track`, `rtw89_chanctx_track` (MCC),
//! `rtw89_core_rfkill_poll`, `rtw89_core_mlo_track`.

use crate::chan::Band;
use crate::dm::{self, Cfo, Dig, RfStep, ThermalAvg, THERMAL_READ};
use crate::dm_regs as d;
use crate::h2c::{self, Header};
use crate::hostif_regs as h;
use crate::link::{Link, LinkError, RING_POLL_US};
use crate::pcie::Dma;
use crate::phy::{RfPath, CR_BASE};
use crate::ppdu::PhyPpdu;
use crate::ra_regs as rr;
use crate::regs as r;
use crate::rf::{RfIo, RfOp, RfPoll};
use crate::rfk;
use crate::scan::ChipState;
use crate::scan_regs as s;
use crate::seq::{xtal_read, xtal_write};
use crate::track_regs as t;
use crate::tssi_dpk_regs as k;
use crate::channel_regs as c;
use crate::Mmio;

const fn get(word: u32, mask: u32) -> u32 { (word & mask) >> mask.trailing_zeros() }
const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

fn bb_read(m: &mut impl Mmio, reg: u32, mask: u32) -> u32 { get(m.read32(CR_BASE + reg), mask) }
fn bb_write(m: &mut impl Mmio, reg: u32, mask: u32, v: u32) {
    let x = m.read32(CR_BASE + reg);
    m.write32(CR_BASE + reg, (x & !mask) | put(v, mask));
}

/// RTW89_TRACK_WORK_PERIOD (2 s, rounded by Linux to a whole second).
pub const TRACK_PERIOD_MS: u64 = 2000;
/// RTW89_TRACK_PS_WORK_PERIOD.
pub const TRACK_PS_PERIOD_MS: u64 = 100;

// phy.c / rtw8852c_rfk.c local values.
/// `rssi_nolink`.
const RSSI_NOLINK: u8 = dm::DIG_RSSI_NOLINK;
const FA_TH_2G: [u16; 4] = [22, 44, 66, 88];
const FA_TH_5G: [u16; 4] = [4, 8, 12, 16];
const FA_TH_NOLINK: [u16; 4] = [196, 352, 440, 528];
/// `igi_max_performance_mode`.
const IGI_MAX_PERFORMANCE: u8 = 0x5a;
const IGI_OFFSET_MAX: u8 = 25;
const IGI_OFFSET_MUL: i32 = 2;
const IGI_RSSI_MIN: i32 = 10;
const ABS_IGI_MIN: u8 = 0xc;
/// RTW89_DIAG_BB_PD_MAX_PERIOD.
const DIAG_BB_PD_MAX_PERIOD: u8 = 5;
/// The IFS-CLM measurement `__rtw89_phy_env_monitor_track` asks for.
const ENV_MNTR_TIME_MS: u16 = 1900;
/// RTW8852C_LCK_TH, RTW8852C_RX_DCK_TH.
const LCK_TH: i32 = 8;
const RX_DCK_TH: i32 = 12;
/// rtw8852c_chip_info.dcfo_comp_sft.
const DCFO_COMP_SFT: u32 = 12;
/// `cfo_timer_ms` as rtw89_phy_cfo_init leaves it.
const CFO_TIMER_INIT_MS: u16 = 2000;
/// The XTAL SI poll (as `dm`): every 50 us up to `power::XTAL_WAIT_US`.
const XTAL_POLL_US: u32 = 50;

/// enum rtw89_tfc_lv (implicitly numbered in core.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum TfcLv {
    #[default]
    Idle,
    UltraLow,
    Low,
    Mid,
    High,
}

/// enum rtw89_tfc_interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interval {
    Ms100,
    Sec2,
}

/// rtw89_bytes_to_mbps.
pub const fn bytes_to_mbps(bytes: u64, interval: Interval) -> u32 {
    match interval {
        Interval::Sec2 => (bytes >> 18) as u32,
        Interval::Ms100 => (bytes.wrapping_mul(10) >> 17) as u32,
    }
}

/// rtw89_get_traffic_level.
pub const fn traffic_level(throughput: u32, cnt: u64, interval: Interval) -> TfcLv {
    let cnt_level = match interval { Interval::Ms100 => 5, Interval::Sec2 => 100 };
    if cnt < cnt_level { return TfcLv::Idle; }
    if throughput > 50 { return TfcLv::High; }
    if throughput > 10 { return TfcLv::Mid; }
    if throughput > 2 { return TfcLv::Low; }
    TfcLv::UltraLow
}

/// Linux's `ewma_tp` (10 fraction bits, weight 1/2): the first nonzero
/// sample is taken as is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EwmaTp(u64);

impl EwmaTp {
    pub fn add(&mut self, v: u32) {
        let x = (v as u64) << 10;
        self.0 = if self.0 == 0 { x } else { ((self.0 << 1) - self.0 + x) >> 1 };
    }
    pub fn read(&self) -> u32 { (self.0 >> 10) as u32 }
}

/// `struct rtw89_traffic_stats`, the parts the 8852C uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrafficStats {
    pub tx_unicast: u64,
    pub rx_unicast: u64,
    pub tx_cnt: u64,
    pub rx_cnt: u64,
    /// Mbps.
    pub tx_throughput: u32,
    pub rx_throughput: u32,
    pub tx_throughput_raw: u32,
    pub rx_throughput_raw: u32,
    pub rx_tf_acc: u32,
    pub rx_tf_periodic: u32,
    pub tx_tfc_lv: TfcLv,
    pub rx_tfc_lv: TfcLv,
    pub tx_avg_len: u32,
    pub rx_avg_len: u32,
    tx_ewma: EwmaTp,
    rx_ewma: EwmaTp,
}

impl TrafficStats {
    fn accu(&mut self, len: u32, tx: bool) {
        if tx {
            self.tx_cnt += 1;
            self.tx_unicast += len as u64;
        } else {
            self.rx_cnt += 1;
            self.rx_unicast += len as u64;
        }
    }

    /// rtw89_traffic_stats_calc (without the per-interface protocol
    /// histogram, which only the 8852A reads). True when a level changed.
    pub fn calc(&mut self, interval: Interval) -> bool {
        let (tx_lv, rx_lv) = (self.tx_tfc_lv, self.rx_tfc_lv);
        self.tx_throughput_raw = bytes_to_mbps(self.tx_unicast, interval);
        self.rx_throughput_raw = bytes_to_mbps(self.rx_unicast, interval);
        self.tx_ewma.add(self.tx_throughput_raw);
        self.rx_ewma.add(self.rx_throughput_raw);
        self.tx_throughput = self.tx_ewma.read();
        self.rx_throughput = self.rx_ewma.read();
        self.tx_tfc_lv = traffic_level(self.tx_throughput, self.tx_cnt, interval);
        self.rx_tfc_lv = traffic_level(self.rx_throughput, self.rx_cnt, interval);
        self.tx_avg_len = self.tx_unicast.checked_div(self.tx_cnt).unwrap_or(0) as u32;
        self.rx_avg_len = self.rx_unicast.checked_div(self.rx_cnt).unwrap_or(0) as u32;
        self.tx_unicast = 0;
        self.rx_unicast = 0;
        self.tx_cnt = 0;
        self.rx_cnt = 0;
        self.rx_tf_periodic = self.rx_tf_acc;
        self.rx_tf_acc = 0;
        tx_lv != self.tx_tfc_lv || rx_lv != self.rx_tfc_lv
    }
}

/// The throughput offload command (`rtw89_fw_h2c_tp_offload`): H2C_CAT_MAC,
/// H2C_CL_MAC_FW_OFLD, H2C_FUNC_OFLD_TP, done ack requested.
pub fn tp_offload_payload(mac_id: u8, tx_tp: u32, rx_tp: u32) -> [u8; 4] {
    (put(mac_id as u32, t::RTW89_H2C_OFLD_W0_MAC_ID) | put(tx_tp, t::RTW89_H2C_OFLD_W0_TX_TP)
        | put(rx_tp, t::RTW89_H2C_OFLD_W0_RX_TP)).to_le_bytes()
}

pub fn tp_offload_packet(mac_id: u8, tx_tp: u32, rx_tp: u32, seq: u8) -> [u8; h2c::HEADER_BYTES + 4] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, h::H2C_CL_MAC_FW_OFLD as u8, t::H2C_FUNC_OFLD_TP as u8, seq, false, true),
        tp_offload_payload(mac_id, tx_tp, rx_tp))
}

/// The one station interface, as the track work sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VifInfo {
    pub mac_id: u8,
    /// `net_type == RTW89_NET_TYPE_INFRA` (associated).
    pub infra: bool,
    /// `rtwvif->offchan` (a remain-on-channel is running).
    pub offchan: bool,
}

/// What `rtw89_enter_lps_track` checks besides the traffic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lps {
    /// `rtwdev->lps_enabled` (mac80211 asked for power save, `rtw89_recalc_lps`).
    pub enabled: bool,
    /// `rtwdev->btc.btc_ctrl_lps` (coex holds LPS; false without coex).
    pub btc_ctrl_lps: bool,
    /// rtw89_core_bcn_track_can_lps: true without the BEACON_TRACKING
    /// firmware feature, else whether the beacon statistics are ready.
    pub bcn_track_can_lps: bool,
}

/// What DPK tracking reads of the last DPK (`dpk::DpkState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpkTrack {
    /// `dpk->cur_idx[path]`.
    pub kidx: [u8; 2],
    /// `dpk->bp[path][kidx].ch` and `.ther_dpk`.
    pub ch: [u8; 2],
    pub ther_dpk: [u8; 2],
}

impl DpkTrack {
    pub fn from_state(st: &crate::dpk::DpkState) -> Self {
        let mut v = Self::default();
        for p in 0..2 {
            let ki = st.cur_idx[p] as usize & 1;
            v.kidx[p] = st.cur_idx[p];
            v.ch[p] = st.bp[p][ki].ch;
            v.ther_dpk[p] = st.bp[p][ki].ther_dpk;
        }
        v
    }
}

/// What one track run reads from the rest of the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    /// `rtwdev->scanning`.
    pub scanning: bool,
    /// The operating channel (`rtw89_chan_get(RTW89_CHANCTX_0)`): band,
    /// primary channel, width (RTW89_CHANNEL_WIDTH_*).
    pub band: Band,
    pub channel: u8,
    pub chan_width: u8,
    /// `rtwdev->total_sta_assoc` (`join::Join::total_sta_assoc`).
    pub total_sta_assoc: u8,
    /// The AP station's `avg_rssi` (`join::Join::avg_rssi.read()`), `None`
    /// when no station is added.
    pub sta_rssi: Option<u8>,
    pub vif: Option<VifInfo>,
    /// `hal->cv == CHIP_CAV`.
    pub cv_cav: bool,
    pub dpk: DpkTrack,
    /// Thermal trim bytes (`dm::Inputs::thermal_trim`).
    pub thermal_trim: Option<[u8; 2]>,
    pub lps: Lps,
}

/// Something the caller runs for the tracker, then calls `Track::pass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// rtw89_leave_lps (nothing when not in LPS).
    LeaveLps,
    /// rtw89_leave_ps_mode (the CFO work: only the power mode back to active).
    LeavePsMode,
    /// rtw89_phy_ra_update: `Join::ra_update(ra::RC_SUPP_RATES_CHANGED)`.
    RaUpdate,
    /// rtw8852c_rx_dck_track's re-run: TX stopped, the RF channel set to
    /// `channel`, _rx_dck with 20 tries on both paths, the RF channel back,
    /// TX resumed. Linux notifies coex (BTC_WRFKT_RXDCK start / stop) around it.
    RxDck { channel: u8 },
    /// rtw89_enter_lps for the interface.
    EnterLps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Call again after `wait_us`.
    More { wait_us: u32 },
    Request(Request),
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A run is in progress.
    Busy,
    Link(LinkError),
}

/// `struct rtw89_dig_info` beyond what the dm init leaves (`dm::Dig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DigState {
    pub dig: Dig,
    pub igi_fa_rssi: u8,
    pub fa_rssi_ofst: u8,
    pub noisy_lv: i32,
    pub is_linked_pre: bool,
    pub dyn_pd_max_cnt: u8,
    /// RTW89_DIAG_BB_PD hits (`diag_bb_cnt`).
    pub diag_pd_cnt: u32,
}

/// `struct rtw89_env_monitor_info`, the IFS-CLM / EDCCA-CLM parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnvState {
    pub ccx_ongoing: bool,
    pub ccx_rac_lv: u32,
    pub ccx_period: u16,
    pub ccx_unit_idx: u8,
    pub ifs_clm_app: u32,
    pub ifs_clm_mntr_time: u16,
    pub ccx_watchdog_result: u32,
    pub ifs_clm_tx: u16,
    pub ifs_clm_edcca_excl_cca: u16,
    pub ifs_clm_cckcca_excl_fa: u16,
    pub ifs_clm_ofdmcca_excl_fa: u16,
    pub ifs_clm_cckfa: u16,
    pub ifs_clm_ofdmfa: u16,
    pub ifs_clm_his: [u16; 4],
    pub ifs_clm_avg: [u16; 4],
    pub ifs_clm_cca: [u16; 4],
    pub ifs_clm_total_ifs: u16,
    pub ifs_clm_tx_ratio: u16,
    pub ifs_clm_edcca_excl_cca_ratio: u16,
    pub ifs_clm_cck_fa_ratio: u16,
    pub ifs_clm_ofdm_fa_ratio: u16,
    pub ifs_clm_cck_cca_excl_fa_ratio: u16,
    pub ifs_clm_ofdm_cca_excl_fa_ratio: u16,
    pub ifs_clm_cck_fa_permil: u16,
    pub ifs_clm_ofdm_fa_permil: u16,
    pub ifs_clm_ifs_avg: [u32; 4],
    pub ifs_clm_cca_avg: [u32; 4],
    pub edcca_clm_ratio: u16,
}

impl EnvState {
    /// As rtw89_phy_env_monitor_init leaves it (also after
    /// rtw89_phy_dm_reinit).
    pub const fn init() -> Self {
        Self {
            ccx_ongoing: false, ccx_rac_lv: t::RTW89_RAC_RELEASE, ccx_period: 0, ccx_unit_idx: t::RTW89_CCX_32_US as u8,
            ifs_clm_app: t::RTW89_IFS_CLM_BACKGROUND, ifs_clm_mntr_time: 0, ccx_watchdog_result: 0, ifs_clm_tx: 0,
            ifs_clm_edcca_excl_cca: 0, ifs_clm_cckcca_excl_fa: 0, ifs_clm_ofdmcca_excl_fa: 0, ifs_clm_cckfa: 0,
            ifs_clm_ofdmfa: 0, ifs_clm_his: [0; 4], ifs_clm_avg: [0; 4], ifs_clm_cca: [0; 4], ifs_clm_total_ifs: 0,
            ifs_clm_tx_ratio: 0, ifs_clm_edcca_excl_cca_ratio: 0, ifs_clm_cck_fa_ratio: 0, ifs_clm_ofdm_fa_ratio: 0,
            ifs_clm_cck_cca_excl_fa_ratio: 0, ifs_clm_ofdm_cca_excl_fa_ratio: 0, ifs_clm_cck_fa_permil: 0,
            ifs_clm_ofdm_fa_permil: 0, ifs_clm_ifs_avg: [0; 4], ifs_clm_cca_avg: [0; 4], edcca_clm_ratio: 0,
        }
    }

    /// rtw89_phy_ccx_get_report.
    pub fn report(&self, report: u16, score: u16) -> u16 {
        let numer = report as u32 * score as u32 + (self.ccx_period as u32 >> 1);
        let ret = if self.ccx_period != 0 { (numer / self.ccx_period as u32) as u16 } else { 0 };
        if ret >= score { score - 1 } else { ret }
    }

    fn idx_to_us(&self, idx: u16) -> u32 { (idx as u32) << (d::CCX_US_BASE_RATIO.trailing_zeros() + self.ccx_unit_idx as u32) }

    /// rtw89_phy_ifs_clm_get_utility.
    fn utility(&mut self) {
        self.ifs_clm_tx_ratio = self.report(self.ifs_clm_tx, t::PERCENT as u16);
        self.ifs_clm_edcca_excl_cca_ratio = self.report(self.ifs_clm_edcca_excl_cca, t::PERCENT as u16);
        self.ifs_clm_cck_fa_ratio = self.report(self.ifs_clm_cckfa, t::PERCENT as u16);
        self.ifs_clm_ofdm_fa_ratio = self.report(self.ifs_clm_ofdmfa, t::PERCENT as u16);
        self.ifs_clm_cck_cca_excl_fa_ratio = self.report(self.ifs_clm_cckcca_excl_fa, t::PERCENT as u16);
        self.ifs_clm_ofdm_cca_excl_fa_ratio = self.report(self.ifs_clm_ofdmcca_excl_fa, t::PERCENT as u16);
        self.ifs_clm_cck_fa_permil = self.report(self.ifs_clm_cckfa, t::PERMIL as u16);
        self.ifs_clm_ofdm_fa_permil = self.report(self.ifs_clm_ofdmfa, t::PERMIL as u16);
        for i in 0..4 {
            let his = self.ifs_clm_his[i] as u32;
            self.ifs_clm_ifs_avg[i] =
                if his > t::ENV_MNTR_IFSCLM_HIS_MAX { t::ENV_MNTR_FAIL_DWORD } else { self.idx_to_us(self.ifs_clm_avg[i]) };
            let res = self.idx_to_us(self.ifs_clm_cca[i]) + (his >> 1);
            self.ifs_clm_cca_avg[i] = res.checked_div(his).unwrap_or(0);
        }
    }
}

/// rtw89_phy_ccx_ms_to_period_unit: (period, unit index).
pub const fn ccx_ms_to_period_unit(time_ms: u16) -> (u32, u32) {
    let ms = if time_ms as u32 >= t::CCX_MAX_PERIOD { t::CCX_MAX_PERIOD } else { time_ms as u32 };
    let quotient = (t::CCX_MAX_PERIOD_UNIT * ms / t::CCX_MAX_PERIOD) as u8;
    let idx = if quotient < 4 { t::RTW89_CCX_4_US } else if quotient < 8 { t::RTW89_CCX_8_US }
        else if quotient < 16 { t::RTW89_CCX_16_US } else { t::RTW89_CCX_32_US };
    ((ms * t::MS_TO_4US_RATIO) >> idx, idx)
}

/// rtw89_phy_edcca_get_thre_by_rssi (`rssi_min` raw, before the >> 1).
pub const fn edcca_threshold(linked: bool, rssi_min: u8) -> u8 {
    if !linked { return t::EDCCA_MAX as u8; }
    let th = ((rssi_min >> 1) as u32).wrapping_sub(t::RSSI_UNIT_CONVER).wrapping_add(t::EDCCA_UNIT_CONVER)
        .wrapping_sub(t::EDCCA_TH_REF) as u8;
    if th > t::EDCCA_TH_L2H_LB as u8 { th } else { t::EDCCA_TH_L2H_LB as u8 }
}

/// _rx_dck_channel_calc: the channel the RX DCK re-run tunes to.
pub const fn rx_dck_channel(band: Band, ch: u8) -> u8 {
    match band {
        Band::G5 => {
            if ch >= 36 && ch <= 64 { 100 }
            else if ch >= 100 && ch <= 144 { if ch + 32 > 144 { ch + 33 } else { ch + 32 } }
            else if ch >= 149 && ch <= 177 { ch - 33 }
            else { 0 }
        }
        Band::G6 => if ch > 125 { ch - 32 } else { ch + 32 },
        Band::G2 => ch,
    }
}

/// enum rtw89_phy_cfo_status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfoStatus {
    Normal,
    Enhance,
    Hold,
}

/// `struct rtw89_cfo_tracking_info`, the parts used with one station.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CfoState {
    pub xtal: Cfo,
    pub is_adjust: bool,
    pub divergence_lock_en: bool,
    pub lock_cnt: u8,
    pub cfo_tail: [i32; t::CFO_TRACK_MAX_USER as usize],
    pub cfo_cnt: [u16; t::CFO_TRACK_MAX_USER as usize],
    pub cfo_avg_pre: i32,
    pub dcfo_avg: i32,
    pub dcfo_avg_pre: i32,
    pub packet_count: u32,
    pub packet_count_pre: u32,
    pub status: CfoStatus,
    pub trk_cnt: u8,
    pub timer_en: bool,
    pub timer_ms: u16,
}

impl CfoState {
    pub const fn new(xtal: Cfo) -> Self {
        Self {
            xtal, is_adjust: false, divergence_lock_en: false, lock_cnt: 0, cfo_tail: [0; 64], cfo_cnt: [0; 64],
            cfo_avg_pre: 0, dcfo_avg: 0, dcfo_avg_pre: 0, packet_count: 0, packet_count_pre: 0, status: CfoStatus::Normal,
            trk_cnt: 0, timer_en: false, timer_ms: CFO_TIMER_INIT_MS,
        }
    }

    fn statistics_reset(&mut self) {
        self.cfo_tail = [0; 64];
        self.cfo_cnt = [0; 64];
        self.packet_count = 0;
        self.packet_count_pre = 0;
        self.cfo_avg_pre = 0;
    }

    /// rtw89_phy_cfo_reset: the capacitance one step toward its default
    /// (`Some(cap)` to set), or nothing.
    fn reset(&mut self) -> Option<u8> {
        self.xtal.def_x_cap = self.xtal.crystal_cap_default & d::B_AX_XTAL_SC_MASK;
        self.is_adjust = false;
        let cap = self.xtal.crystal_cap;
        if cap == self.xtal.def_x_cap { return None; }
        Some(if cap > self.xtal.def_x_cap { cap - 1 } else { cap + 1 })
    }

    /// rtw89_phy_average_cfo_calc with one station: (average CFO, and
    /// `dcfo_avg` set).
    fn average(&mut self) -> i32 {
        let (mut khz, mut cnt, mut avg) = (0i32, 0i32, 0i32);
        for i in 0..self.cfo_cnt.len() {
            if self.cfo_cnt[i] == 0 { continue; }
            khz = khz.wrapping_add(self.cfo_tail[i]);
            cnt += self.cfo_cnt[i] as i32;
            avg = khz / cnt;
            self.dcfo_avg = khz.wrapping_shl(DCFO_COMP_SFT) / cnt;
        }
        avg
    }

    /// rtw89_phy_cfo_crystal_cap_adjust: the capacitance to set, if any.
    fn adjust(&mut self, curr: i32) -> Option<u8> {
        if curr == 0 { return None; }
        let abs = curr.unsigned_abs();
        if !self.is_adjust {
            if abs > t::CFO_TRK_ENABLE_TH { self.is_adjust = true; }
        } else if abs <= t::CFO_TRK_STOP_TH {
            self.is_adjust = false;
        }
        if !self.is_adjust { return None; }
        let sign = if curr > 0 { 1 } else { -1 };
        let step = if abs > t::CFO_TRK_STOP_TH_4 || abs > t::CFO_TRK_STOP_TH_3 { 3 }
            else if abs > t::CFO_TRK_STOP_TH_2 || abs > t::CFO_TRK_STOP_TH_1 { 1 } else { return None };
        let cap = (self.xtal.crystal_cap as i32 + step * sign).clamp(0, 127) as u8;
        // rtw89_phy_cfo_set_crystal_cap without force: nothing when equal.
        (cap != self.xtal.crystal_cap).then_some(cap)
    }
}

/// What `rtw89_phy_cfo_dm` does before and after a capacitance write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CfoPlan {
    /// Set the capacitance (if any), then stop.
    Stop(Option<u8>),
    /// Set the capacitance (if any), then the DCFO compensation and the
    /// statistics reset (`new_cfo`, the capacitance before).
    Adjust(Option<u8>, i32, u8),
}

/// Counters for the log, and the coex notifications Linux would make.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub runs: u32,
    pub tp_offload_sent: u32,
    /// rtw89_btc_ntfy_wl_sta calls: traffic level changed, or the station
    /// RSSI moved by more than 3 dB.
    pub btc_wl_sta: u32,
    pub rf_busy_timeouts: u32,
    pub xtal_timeouts: u32,
    pub lck_runs: u32,
    pub rx_dck_requests: u32,
    pub dpk_pwsf_writes: u32,
    pub crystal_writes: u32,
    pub cfo_works: u32,
    pub env_ifs_clm_fail: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    TpOffload,
    LeaveLps,
    Thermal,
    StatEnvDig,
    Dpk,
    Lck,
    RxDck,
    RaUpdate,
    CfoTrack,
    Cfo,
    Edcca,
    EnterLps,
    /// The CFO work: leave PS mode, then `Cfo`.
    CfoWorkLeave,
}

/// The tracker: the DM state the track work keeps between runs, and the
/// run in progress.
pub struct Track {
    pub avg_thermal: [ThermalAvg; 2],
    pub last_thermal_max: u8,
    pub dig: DigState,
    pub env: EnvState,
    pub cfo: CfoState,
    /// `edcca_bak.th_old`.
    pub edcca_th_old: u8,
    /// `lck->thermal`, `rx_dck->thermal`.
    pub lck_thermal: [u8; 2],
    pub rx_dck_thermal: [u8; 2],
    /// Device, interface and interface power-save traffic statistics.
    pub stats: TrafficStats,
    pub vif_stats: TrafficStats,
    pub vif_stats_ps: TrafficStats,
    /// `bb->ch_info.rssi_min` and the station's `prev_rssi`.
    pub rssi_min: u8,
    prev_rssi: u8,
    /// When the CFO work is due (ms), while it is queued.
    pub cfo_work_at: Option<u64>,
    pub report: Report,
    phase: Phase,
    in_: Inputs,
    tfc_changed: bool,
    now_ms: u64,
    sub: u8,
    path: u8,
    rf: RfIo,
    sleep_until: Option<u64>,
    xtal_deadline: Option<u64>,
    lck_cfgch: [u32; 2],
    plan: Option<CfoPlan>,
    rf_val: u32,
    /// The run is the CFO work.
    work: bool,
}

impl Track {
    /// From what the dm init left (`dm::State`) and the RF calibrations at
    /// init (`rfk::State`: LCK and RX DCK thermal values).
    pub fn new(dm: &dm::State, rfk: &rfk::State, inputs: Inputs) -> Self {
        Self {
            avg_thermal: dm.avg_thermal, last_thermal_max: dm.last_thermal_max,
            dig: DigState { dig: dm.dig, igi_fa_rssi: 0, fa_rssi_ofst: 0, noisy_lv: 0, is_linked_pre: false, dyn_pd_max_cnt: 0,
                diag_pd_cnt: 0 },
            env: EnvState::init(), cfo: CfoState::new(dm.cfo), edcca_th_old: 0,
            lck_thermal: rfk.lck_thermal, rx_dck_thermal: rfk.rx_dck_thermal,
            stats: TrafficStats::default(), vif_stats: TrafficStats::default(), vif_stats_ps: TrafficStats::default(),
            rssi_min: u8::MAX, prev_rssi: 0, cfo_work_at: None, report: Report::default(), phase: Phase::Idle, in_: inputs,
            tfc_changed: false, now_ms: 0, sub: 0, path: 0, rf: RfIo::new(), sleep_until: None, xtal_deadline: None,
            lck_cfgch: [0; 2], plan: None, rf_val: 0, work: false,
        }
    }

    pub fn busy(&self) -> bool { self.phase != Phase::Idle }

    /// rtw89_phy_dm_reinit's software part (after leaving LPS): the
    /// environment monitor as its init leaves it.
    pub fn dm_reinit(&mut self) { self.env = EnvState::init(); }

    /// A unicast data frame sent (rtw89_traffic_stats_accu, TX: device,
    /// interface and interface power-save statistics).
    pub fn on_tx_data(&mut self, len: u32) {
        self.stats.accu(len, true);
        self.vif_stats.accu(len, true);
        self.vif_stats_ps.accu(len, true);
    }

    /// A unicast data frame received: the device statistics, and the
    /// interface's when it is from the interface's BSS (`for_vif`).
    pub fn on_rx_data(&mut self, len: u32, for_vif: bool) {
        self.stats.accu(len, false);
        if for_vif {
            self.vif_stats.accu(len, false);
            self.vif_stats_ps.accu(len, false);
        }
    }

    /// A basic / MU-BAR trigger frame from the AP naming our AID
    /// (rtw89_stats_trigger_frame).
    pub fn on_trigger_frame(&mut self) {
        self.vif_stats.rx_tf_acc += 1;
        self.stats.rx_tf_acc += 1;
    }

    /// One parsed PPDU status (`ppdu::parse`): its IE01 CFOs into CFO
    /// tracking (rtw89_phy_cfo_parse).
    pub fn on_ppdu(&mut self, p: &PhyPpdu) {
        if p.cfo_cnt == 0 || p.mac_id as u32 >= t::CFO_TRACK_MAX_USER { return; }
        let i = p.mac_id as usize;
        self.cfo.cfo_tail[i] = self.cfo.cfo_tail[i].wrapping_add(p.cfo_sum);
        self.cfo.cfo_cnt[i] = self.cfo.cfo_cnt[i].wrapping_add(p.cfo_cnt);
        self.cfo.packet_count = self.cfo.packet_count.wrapping_add(p.cfo_cnt as u32);
    }

    /// Starts one run of the 2 s track work.
    pub fn track(&mut self, now_ms: u64, inputs: Inputs) -> Result<(), Error> {
        if self.busy() { return Err(Error::Busy); }
        self.in_ = inputs;
        self.now_ms = now_ms;
        self.report.runs += 1;
        self.tfc_changed = self.stats.calc(Interval::Sec2);
        if inputs.vif.is_some() { self.vif_stats.calc(Interval::Sec2); }
        self.enter(Phase::TpOffload);
        Ok(())
    }

    /// The 100 ms power-save track work (rtw89_track_ps_work): the
    /// interface's 100 ms statistics, then `Request::EnterLps` when the
    /// interface may enter LPS. No register access.
    pub fn ps_track(&mut self, inputs: &Inputs) -> Option<Request> {
        inputs.vif?;
        self.vif_stats_ps.calc(Interval::Ms100);
        if inputs.scanning { return None; }
        self.lps_allowed(inputs).then_some(Request::EnterLps)
    }

    /// Whether the CFO work is due.
    pub fn cfo_work_due(&self, now_ms: u64) -> bool { matches!(self.cfo_work_at, Some(t) if now_ms >= t) }

    /// Starts the CFO work (rtw89_phy_cfo_track_work) once due. False when
    /// it is not due, a run is in progress, or it stopped itself.
    pub fn cfo_work(&mut self, now_ms: u64, inputs: Inputs) -> bool {
        if !self.cfo_work_due(now_ms) || self.busy() { return false; }
        if !self.cfo.timer_en {
            self.cfo_work_at = None;
            return false;
        }
        self.in_ = inputs;
        self.now_ms = now_ms;
        self.report.cfo_works += 1;
        self.work = true;
        self.enter(Phase::CfoWorkLeave);
        true
    }

    /// The caller did what the last `Step::Request` asked.
    pub fn pass(&mut self) {
        match self.phase {
            Phase::LeaveLps => {
                // A traffic level changed: rtw89_hci_recalc_int_mit (not
                // done here) and rtw89_btc_ntfy_wl_sta.
                if self.tfc_changed { self.report.btc_wl_sta += 1; }
                self.enter(Phase::Thermal);
            }
            Phase::RxDck => {
                // _rx_dck keeps the thermal value of each path it ran on.
                for p in 0..2 { self.rx_dck_thermal[p] = self.avg_thermal[p].read(); }
                self.enter(Phase::RaUpdate);
            }
            Phase::RaUpdate => self.enter(Phase::CfoTrack),
            Phase::EnterLps => self.enter(Phase::Idle),
            Phase::CfoWorkLeave => self.enter(Phase::Cfo),
            _ => {}
        }
    }

    fn enter(&mut self, phase: Phase) {
        self.phase = phase;
        self.sub = 0;
        self.path = 0;
        self.plan = None;
    }

    fn linked(&self) -> bool { self.in_.total_sta_assoc > 0 }

    /// rtw89_enter_lps_track's checks for the one interface.
    fn lps_allowed(&self, i: &Inputs) -> bool {
        let Some(v) = i.vif else { return false };
        i.lps.enabled && !i.lps.btc_ctrl_lps && !v.offchan
            && self.vif_stats_ps.tx_tfc_lv < TfcLv::Mid && self.vif_stats_ps.rx_tfc_lv < TfcLv::Mid
            && i.lps.bcn_track_can_lps
    }

    /// One RF operation: `Err(wait_us)` while SWSI is busy; `Ok(None)` when
    /// it stayed busy (as `dm`).
    fn rf(&mut self, m: &mut impl Mmio, now_us: u64, op: RfOp) -> Result<Option<u32>, u32> {
        match self.rf.run(m, op, now_us) {
            RfPoll::More { wait_us } => Err(wait_us),
            RfPoll::Done(v) => {
                if v.is_none() { self.report.rf_busy_timeouts += 1; }
                Ok(v)
            }
        }
    }

    /// One XTAL SI request (as `dm::Dm`): `None` while polling; a read
    /// nobody answered gives 0, as Linux leaves its value.
    fn xtal(&mut self, m: &mut impl Mmio, now_us: u64, word: u32) -> Option<u8> {
        let deadline = match self.xtal_deadline {
            Some(t) => t,
            None => {
                m.write32(r::WLAN_XTAL_SI_CTRL, word);
                *self.xtal_deadline.insert(now_us + crate::power::XTAL_WAIT_US as u64)
            }
        };
        let v = m.read32(r::WLAN_XTAL_SI_CTRL);
        if v & r::XTAL_SI_CMD_POLL != 0 {
            if now_us < deadline { return None; }
            self.xtal_deadline = None;
            self.report.xtal_timeouts += 1;
            return Some(0);
        }
        self.xtal_deadline = None;
        Some(((v >> r::XTAL_SI_DATA_SHIFT) & 0xff) as u8)
    }

    pub fn advance(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, link: &mut Link, chip: &mut ChipState, now_us: u64)
        -> Result<Step, Error>
    {
        loop {
            match self.phase {
                Phase::Idle => return Ok(Step::Done),
                Phase::TpOffload => {
                    if let Some(v) = self.in_.vif {
                        if v.infra {
                            let p = tp_offload_packet(v.mac_id, self.vif_stats.tx_throughput, self.vif_stats.rx_throughput, link.seq);
                            if !link.send(m, dma, now_us, &p).map_err(Error::Link)? {
                                return Ok(Step::More { wait_us: RING_POLL_US });
                            }
                            self.report.tp_offload_sent += 1;
                        }
                    }
                    if self.in_.scanning { self.enter(Phase::Idle); continue; }
                    self.enter(Phase::LeaveLps);
                    return Ok(Step::Request(Request::LeaveLps));
                }
                Phase::LeaveLps => return Ok(Step::Request(Request::LeaveLps)),
                Phase::Thermal => {
                    let p = self.path as usize;
                    let path = if p == 0 { RfPath::A } else { RfPath::B };
                    let step = THERMAL_READ[self.sub as usize];
                    let v = match step {
                        RfStep::Sleep(us) => {
                            let until = *self.sleep_until.get_or_insert(now_us + us as u64);
                            if now_us < until { return Ok(Step::More { wait_us: (until - now_us) as u32 }); }
                            self.sleep_until = None;
                            Some(0)
                        }
                        RfStep::Write(addr, mask, data) => match self.rf(m, now_us, RfOp::Write { path, addr, mask, data }) {
                            Err(wait_us) => return Ok(Step::More { wait_us }),
                            Ok(v) => v,
                        },
                        RfStep::Read(addr, mask) => match self.rf(m, now_us, RfOp::Read { path, addr, mask }) {
                            Err(wait_us) => return Ok(Step::More { wait_us }),
                            Ok(v) => v,
                        },
                    };
                    self.sub += 1;
                    if (self.sub as usize) < THERMAL_READ.len() { continue; }
                    let th = dm::thermal_value(v.unwrap_or(d::INV_RF_DATA) as u8, self.in_.thermal_trim.map(|t| t[p]));
                    if th != 0 { self.avg_thermal[p].add(th); }
                    self.rf_val = if p == 0 { th as u32 } else { (self.rf_val).max(th as u32) };
                    self.sub = 0;
                    self.path += 1;
                    if self.path < 2 { continue; }
                    self.last_thermal_max = self.rf_val as u8;
                    self.enter(Phase::StatEnvDig);
                }
                Phase::StatEnvDig => {
                    self.rssi_update();
                    self.env_monitor(m);
                    self.dig_track(m, chip);
                    self.enter(Phase::Dpk);
                }
                Phase::Dpk => {
                    self.dpk_track(m);
                    self.enter(Phase::Lck);
                }
                Phase::Lck => {
                    // `path` marks the check done (the RF operations may poll).
                    if self.path == 0 {
                        let hit = (0..2).any(|p| (self.avg_thermal[p].read() as i32 - self.lck_thermal[p] as i32).abs() >= LCK_TH);
                        if !hit { self.enter(Phase::RxDck); continue; }
                        self.report.lck_runs += 1;
                        self.path = 1;
                    }
                    // _lck: read RR_CFGCH of A and B, then on path A (no DBCC):
                    // trigger select on, RR_CFGCH back, trigger select off.
                    let op = match self.sub {
                        0 => RfOp::Read { path: RfPath::A, addr: c::RR_CFGCH, mask: c::RFREG_MASK },
                        1 => RfOp::Read { path: RfPath::B, addr: c::RR_CFGCH, mask: c::RFREG_MASK },
                        2 => RfOp::Write { path: RfPath::A, addr: t::RR_LCK_TRG, mask: t::RR_LCK_TRGSEL, data: 1 },
                        3 => RfOp::Write { path: RfPath::A, addr: c::RR_CFGCH, mask: c::RFREG_MASK, data: self.lck_cfgch[0] },
                        _ => RfOp::Write { path: RfPath::A, addr: t::RR_LCK_TRG, mask: t::RR_LCK_TRGSEL, data: 0 },
                    };
                    let v = match self.rf(m, now_us, op) { Ok(v) => v, Err(wait_us) => return Ok(Step::More { wait_us }) };
                    if self.sub < 2 { self.lck_cfgch[self.sub as usize] = v.unwrap_or(d::INV_RF_DATA); }
                    self.sub += 1;
                    if self.sub < 5 { continue; }
                    for p in 0..2 { self.lck_thermal[p] = self.avg_thermal[p].read(); }
                    self.enter(Phase::RxDck);
                }
                Phase::RxDck => {
                    let i = self.in_;
                    if self.path == 0 {
                        let hit = (0..2).any(|p| (self.avg_thermal[p].read() as i32 - self.rx_dck_thermal[p] as i32).abs() >= RX_DCK_TH);
                        if i.band == Band::G2 || i.scanning || !hit { self.enter(Phase::RaUpdate); continue; }
                        self.report.rx_dck_requests += 1;
                        self.path = 1;
                    }
                    return Ok(Step::Request(Request::RxDck { channel: rx_dck_channel(i.band, i.channel) }));
                }
                Phase::RaUpdate => {
                    if self.in_.sta_rssi.is_none() { self.enter(Phase::CfoTrack); continue; }
                    return Ok(Step::Request(Request::RaUpdate));
                }
                Phase::CfoTrack => {
                    self.cfo_track();
                    if self.cfo.timer_en { self.enter(Phase::Edcca); continue; }
                    self.enter(Phase::Cfo);
                }
                Phase::Cfo => {
                    let plan = *self.plan.get_or_insert_with(|| self.cfo.plan(self.in_.total_sta_assoc));
                    let cap = match plan { CfoPlan::Stop(c) | CfoPlan::Adjust(c, _, _) => c };
                    if let Some(cap) = cap {
                        while self.sub < 4 {
                            let word = match self.sub {
                                0 => xtal_write(d::XTAL_SI_XTAL_SC_XO, cap, d::XTAL_SC_XO_MASK),
                                1 => xtal_write(d::XTAL_SI_XTAL_SC_XI, cap, d::XTAL_SC_XI_MASK),
                                2 => xtal_read(d::XTAL_SI_XTAL_SC_XO),
                                _ => xtal_read(d::XTAL_SI_XTAL_SC_XI),
                            };
                            let Some(v) = self.xtal(m, now_us, word) else { return Ok(Step::More { wait_us: XTAL_POLL_US }) };
                            if self.sub == 3 {
                                self.cfo.xtal.crystal_cap = v;
                                self.cfo.xtal.x_cap_ofst = (v as i32 - self.cfo.xtal.def_x_cap as i32) as i8;
                                self.report.crystal_writes += 1;
                            }
                            self.sub += 1;
                        }
                    }
                    if let CfoPlan::Adjust(_, new_cfo, pre_x_cap) = plan { self.cfo_finish(m, new_cfo, pre_x_cap); }
                    if self.work {
                        // rtw89_phy_cfo_track_work queues itself again.
                        self.work = false;
                        self.cfo_work_at = Some(self.now_ms + self.cfo.timer_ms as u64);
                        self.enter(Phase::Idle);
                    } else {
                        self.enter(Phase::Edcca);
                    }
                }
                Phase::Edcca => {
                    let th = edcca_threshold(self.linked(), self.rssi_min);
                    if th != self.edcca_th_old {
                        self.edcca_th_old = th;
                        bb_write(m, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK0, th as u32);
                        bb_write(m, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK1, th as u32);
                        bb_write(m, s::R_SEG0R_EDCCA_LVL, s::B_EDCCA_LVL_MSK3, th as u32);
                    }
                    let i = self.in_;
                    if self.lps_allowed(&i) {
                        self.enter(Phase::EnterLps);
                        return Ok(Step::Request(Request::EnterLps));
                    }
                    self.enter(Phase::Idle);
                }
                Phase::EnterLps => return Ok(Step::Request(Request::EnterLps)),
                Phase::CfoWorkLeave => return Ok(Step::Request(Request::LeavePsMode)),
            }
        }
    }
}

impl CfoState {
    /// rtw89_phy_cfo_dm up to the capacitance write (`dcfo_avg` cleared
    /// first). With more than one station Linux averages per station
    /// (rtw89_phy_multi_sta_cfo_calc); this driver has one, and uses the
    /// one-station average.
    fn plan(&mut self, total_sta_assoc: u8) -> CfoPlan {
        self.dcfo_avg = 0;
        if total_sta_assoc == 0 { return CfoPlan::Stop(self.reset()); }
        if self.packet_count == 0 || self.packet_count == self.packet_count_pre { return CfoPlan::Stop(None); }
        let new_cfo = self.average();
        if self.divergence_lock_en {
            self.lock_cnt = self.lock_cnt.wrapping_add(1);
            if self.lock_cnt as u32 > t::CFO_PERIOD_CNT {
                self.divergence_lock_en = false;
                self.lock_cnt = 0;
                return CfoPlan::Stop(None);
            }
            return CfoPlan::Stop(self.reset());
        }
        if self.xtal.crystal_cap >= self.xtal.x_cap_ub || self.xtal.crystal_cap <= self.xtal.x_cap_lb {
            self.divergence_lock_en = true;
            return CfoPlan::Stop(self.reset());
        }
        let pre = self.xtal.crystal_cap;
        CfoPlan::Adjust(self.adjust(new_cfo), new_cfo, pre)
    }
}

/// The channel width's packet-detect compensation (rtw89_phy_dig_cal_under_region).
const fn bw_cmp(chan_width: u8) -> u8 {
    match chan_width as u32 {
        rr::RTW89_CHANNEL_WIDTH_40 => d::PD_TH_BW40_CMP_VAL,
        rr::RTW89_CHANNEL_WIDTH_80 => d::PD_TH_BW80_CMP_VAL,
        rr::RTW89_CHANNEL_WIDTH_160 => d::PD_TH_BW160_CMP_VAL,
        _ => d::PD_TH_BW20_CMP_VAL,
    }
}

/// __rtw89_phy_dig_dyn_pd_th: the OFDM packet-detect lower bound.
pub fn dig_ofdm_pd_low(rssi: u8, igi_rssi: u8, under_region: u8, enable: bool) -> u8 {
    let final_rssi = rssi.min(igi_rssi);
    let lo = t::PD_TH_MIN_RSSI as u8 + under_region;
    let hi = t::PD_TH_MAX_RSSI as u8 + under_region;
    let cca = final_rssi.clamp(lo, hi);
    if enable { (cca - under_region - t::PD_TH_MIN_RSSI as u8) >> 1 } else { 0 }
}

/// rtw89_phy_dig_igi_offset_by_env: (noise level, new offset) for a
/// false-alarm ratio (permil) and the last offset.
pub fn dig_igi_offset(fa_ratio: u16, fa_th: &[u16; 4], offset: u8) -> (i32, u8) {
    let lv = if fa_ratio < fa_th[0] { t::RTW89_DIG_NOISY_LEVEL0 } else if fa_ratio < fa_th[1] { t::RTW89_DIG_NOISY_LEVEL1 }
        else if fa_ratio < fa_th[2] { t::RTW89_DIG_NOISY_LEVEL2 } else if fa_ratio < fa_th[3] { t::RTW89_DIG_NOISY_LEVEL3 }
        else { t::RTW89_DIG_NOISY_LEVEL_MAX };
    let ofst = if lv == t::RTW89_DIG_NOISY_LEVEL0 && offset < 2 { 0 } else { (offset as i32 + lv * IGI_OFFSET_MUL) as u8 };
    (lv, ofst.min(IGI_OFFSET_MAX))
}

impl Track {
    /// rtw89_phy_stat_rssi_update for the one station.
    fn rssi_update(&mut self) {
        self.rssi_min = u8::MAX;
        match self.in_.sta_rssi {
            Some(cur) => {
                self.rssi_min = self.rssi_min.min(cur);
                if self.prev_rssi == 0 {
                    self.prev_rssi = cur;
                } else if (self.prev_rssi as i32 - cur as i32).abs() > (3 << s::RSSI_FACTOR) {
                    self.prev_rssi = cur;
                    self.report.btc_wl_sta += 1;
                }
            }
            // A station added later starts with prev_rssi 0.
            None => self.prev_rssi = 0,
        }
    }

    /// __rtw89_phy_env_monitor_track for PHY 0.
    fn env_monitor(&mut self, m: &mut impl Mmio) {
        let e = &mut self.env;
        e.ccx_watchdog_result = 0;
        // rtw89_phy_ifs_clm_get_result.
        if bb_read(m, t::R_IFSCNT, t::B_IFSCNT_DONE_MSK) != 0 {
            e.ifs_clm_tx = bb_read(m, t::R_IFS_CLM_TX_CNT, t::B_IFS_CLM_TX_CNT_MSK) as u16;
            e.ifs_clm_edcca_excl_cca = bb_read(m, t::R_IFS_CLM_TX_CNT, t::B_IFS_CLM_EDCCA_EXCLUDE_CCA_FA_MSK) as u16;
            e.ifs_clm_cckcca_excl_fa = bb_read(m, t::R_IFS_CLM_CCA, t::B_IFS_CLM_CCKCCA_EXCLUDE_FA_MSK) as u16;
            e.ifs_clm_ofdmcca_excl_fa = bb_read(m, t::R_IFS_CLM_CCA, t::B_IFS_CLM_OFDMCCA_EXCLUDE_FA_MSK) as u16;
            e.ifs_clm_cckfa = bb_read(m, t::R_IFS_CLM_FA, t::B_IFS_CLM_CCK_FA_MSK) as u16;
            e.ifs_clm_ofdmfa = bb_read(m, t::R_IFS_CLM_FA, t::B_IFS_CLM_OFDM_FA_MSK) as u16;
            e.ifs_clm_his[0] = bb_read(m, t::R_IFS_HIS, t::B_IFS_T1_HIS_MSK) as u16;
            e.ifs_clm_his[1] = bb_read(m, t::R_IFS_HIS, t::B_IFS_T2_HIS_MSK) as u16;
            e.ifs_clm_his[2] = bb_read(m, t::R_IFS_HIS, t::B_IFS_T3_HIS_MSK) as u16;
            e.ifs_clm_his[3] = bb_read(m, t::R_IFS_HIS, t::B_IFS_T4_HIS_MSK) as u16;
            e.ifs_clm_avg[0] = bb_read(m, t::R_IFS_AVG_L, t::B_IFS_T1_AVG_MSK) as u16;
            e.ifs_clm_avg[1] = bb_read(m, t::R_IFS_AVG_L, t::B_IFS_T2_AVG_MSK) as u16;
            e.ifs_clm_avg[2] = bb_read(m, t::R_IFS_AVG_H, t::B_IFS_T3_AVG_MSK) as u16;
            e.ifs_clm_avg[3] = bb_read(m, t::R_IFS_AVG_H, t::B_IFS_T4_AVG_MSK) as u16;
            e.ifs_clm_cca[0] = bb_read(m, t::R_IFS_CCA_L, t::B_IFS_T1_CCA_MSK) as u16;
            e.ifs_clm_cca[1] = bb_read(m, t::R_IFS_CCA_L, t::B_IFS_T2_CCA_MSK) as u16;
            e.ifs_clm_cca[2] = bb_read(m, t::R_IFS_CCA_H, t::B_IFS_T3_CCA_MSK) as u16;
            e.ifs_clm_cca[3] = bb_read(m, t::R_IFS_CCA_H, t::B_IFS_T4_CCA_MSK) as u16;
            e.ifs_clm_total_ifs = bb_read(m, t::R_IFSCNT, t::B_IFSCNT_TOTAL_CNT_MSK) as u16;
            e.utility();
            e.ccx_watchdog_result |= t::RTW89_PHY_ENV_MON_IFS_CLM;
        } else {
            self.report.env_ifs_clm_fail += 1;
        }
        // rtw89_phy_edcca_clm_get_result.
        if bb_read(m, t::R_CLM_EDCCA_RDY, t::B_CLM_EDCCA_RDY) != 0 {
            let v = bb_read(m, t::R_CLM_EDCCA_RESULT, t::B_CLM_EDCCA_RESULT) as u16;
            e.edcca_clm_ratio = e.report(v, t::PERCENT as u16);
            e.ccx_watchdog_result |= t::RTW89_PHY_ENV_MON_EDCCA_CLM;
        }
        // rtw89_phy_ccx_racing_release.
        e.ccx_ongoing = false;
        e.ccx_rac_lv = t::RTW89_RAC_RELEASE;
        e.ifs_clm_app = t::RTW89_IFS_CLM_BACKGROUND;
        // rtw89_phy_ifs_clm_set(1900 ms, RTW89_RAC_LV_1, BACKGROUND): the
        // race is free after the release; the thresholds stay (same app).
        e.ccx_rac_lv = t::RTW89_RAC_LV_1;
        if ENV_MNTR_TIME_MS != e.ifs_clm_mntr_time {
            let (period, unit) = ccx_ms_to_period_unit(ENV_MNTR_TIME_MS);
            bb_write(m, d::R_IFS_COUNTER, t::B_IFS_CLM_PERIOD_MSK, period);
            bb_write(m, d::R_IFS_COUNTER, t::B_IFS_CLM_COUNTER_UNIT_MSK, unit);
            e.ifs_clm_mntr_time = ENV_MNTR_TIME_MS;
            e.ccx_period = period as u16;
            e.ccx_unit_idx = unit as u8;
        }
        // rtw89_phy_ccx_trigger (no NHM).
        bb_write(m, d::R_IFS_COUNTER, t::B_IFS_COUNTER_CLR_MSK, 0);
        bb_write(m, d::R_CCX, d::B_MEASUREMENT_TRIG_MSK, 0);
        bb_write(m, d::R_IFS_COUNTER, t::B_IFS_COUNTER_CLR_MSK, 1);
        bb_write(m, d::R_CCX, d::B_MEASUREMENT_TRIG_MSK, 1);
        e.ccx_ongoing = true;
    }

    /// rtw89_phy_dig_update_para for the band.
    fn dig_update_para(&mut self, linked: bool) {
        let g = &mut self.dig.dig;
        let (fa, force) = match self.in_.band {
            Band::G2 => (if linked { FA_TH_2G } else { FA_TH_NOLINK }, false),
            _ => (if linked { FA_TH_5G } else { FA_TH_NOLINK }, true),
        };
        g.fa_th = fa;
        g.force_gaincode_idx_en = force;
        g.dyn_pd_th_en = true;
    }

    /// __rtw89_phy_dig for PHY 0 (no MCC).
    fn dig_track(&mut self, m: &mut impl Mmio, chip: &mut ChipState) {
        let linked = self.linked();
        self.dig.dig.igi_rssi = if linked { self.rssi_min >> 1 } else { RSSI_NOLINK };
        if chip.dig_paused { return; }
        if self.dig.is_linked_pre != linked {
            self.dig_update_para(linked);
            self.dig.igi_fa_rssi = self.dig.dig.igi_rssi;
        }
        self.dig.is_linked_pre = linked;

        // rtw89_phy_cal_igi_fa_rssi.
        let fa_ratio = self.env.ifs_clm_cck_fa_permil + self.env.ifs_clm_ofdm_fa_permil;
        let (lv, ofst) = dig_igi_offset(fa_ratio, &self.dig.dig.fa_th, self.dig.fa_rssi_ofst);
        self.dig.noisy_lv = lv;
        self.dig.fa_rssi_ofst = ofst;
        let g = &mut self.dig;
        let igi_min = (g.dig.igi_rssi as i32 - IGI_RSSI_MIN).max(0) as u8;
        g.dig.dyn_igi_max = (igi_min as u32 + IGI_OFFSET_MAX as u32).min(IGI_MAX_PERFORMANCE as u32) as u8;
        g.dig.dyn_igi_min = igi_min.max(ABS_IGI_MIN);
        if g.dig.dyn_igi_max >= g.dig.dyn_igi_min {
            g.igi_fa_rssi = g.igi_fa_rssi.wrapping_add(g.fa_rssi_ofst).clamp(g.dig.dyn_igi_min, g.dig.dyn_igi_max);
        } else {
            g.igi_fa_rssi = g.dig.dyn_igi_max;
        }
        // rtw89_phy_dig_diag.
        if g.dig.dyn_igi_max != g.igi_fa_rssi || g.noisy_lv < t::RTW89_DIG_NOISY_LEVEL_MAX {
            g.dyn_pd_max_cnt = 0;
        } else {
            g.dyn_pd_max_cnt = g.dyn_pd_max_cnt.wrapping_add(1);
            if g.dyn_pd_max_cnt >= DIAG_BB_PD_MAX_PERIOD && linked { g.diag_pd_cnt += 1; }
        }

        // rtw89_phy_dig_config_igi: no IGI control on the 8852C.
        let (rssi, en) = (self.dig.igi_fa_rssi, self.dig.dig.dyn_pd_th_en);
        self.dig_dyn_pd_th(m, chip, rssi, en);
        let follow = en && self.dig.igi_fa_rssi > self.dig.dig.dyn_pd_th_max;
        // rtw89_phy_dig_sdagc_follow_pagc_config.
        let f = follow as u32;
        bb_write(m, d::R_PATH0_P20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH0_P20_FOLLOW_BY_PAGCUGC_EN_MSK, f);
        bb_write(m, d::R_PATH0_S20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH0_S20_FOLLOW_BY_PAGCUGC_EN_MSK, f);
        bb_write(m, d::R_PATH1_P20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH1_P20_FOLLOW_BY_PAGCUGC_EN_MSK, f);
        bb_write(m, d::R_PATH1_S20_FOLLOW_BY_PAGCUGC_V1, d::B_PATH1_S20_FOLLOW_BY_PAGCUGC_EN_MSK, f);
    }

    /// rtw89_phy_dig_dyn_pd_th (no fixed PD threshold; CCK PD supported).
    fn dig_dyn_pd_th(&mut self, m: &mut impl Mmio, chip: &mut ChipState, rssi: u8, enable: bool) {
        let g = &mut self.dig.dig;
        let ur = dm::dig_under_region(g.pd_low_th_ofst, bw_cmp(self.in_.chan_width));
        g.dyn_pd_th_max = g.igi_rssi;
        let pd = dig_ofdm_pd_low(rssi, g.igi_rssi, ur, enable);
        g.pd_low = pd;
        chip.bak_dig = pd;
        bb_write(m, d::R_SEG0R_PD, d::B_SEG0R_PD_LOWER_BOUND_MSK, pd as u32);
        bb_write(m, d::R_SEG0R_PD, d::B_SEG0R_PD_SPATIAL_REUSE_EN_MSK, enable as u32);
        let cck = dm::dig_cck_pd_low(rssi, g.igi_rssi, ur);
        g.cck_pd_low = cck;
        bb_write(m, d::R_BMODE_PDTH_EN_V1, d::B_BMODE_PDTH_LIMIT_EN_MSK_V1, enable as u32);
        bb_write(m, d::R_BMODE_PDTH_V1, d::B_BMODE_PDTH_LOWER_BOUND_MSK_V1, cck as u32);
    }

    /// _dpk_track for both paths.
    fn dpk_track(&mut self, m: &mut impl Mmio) {
        const MASKBYTE2: u32 = 0x00ff_0000;
        const PWSF_MASK: u32 = 0x07FC_0000;
        const PWSF_BASE: i32 = 0x78;
        for p in 0..2u32 {
            let i = p as usize;
            let kidx = self.in_.dpk.kidx[i] as u32;
            let txagc_rf = bb_read(m, s::R_TXAGC_BB + (p << 13), 0x0000_003f);
            let _txagc_bb = bb_read(m, s::R_TXAGC_BB + (p << 13), MASKBYTE2);
            let _txagc_bb_tp = bb_read(m, t::R_TXAGC_BTP + (p << 13), t::B_TXAGC_BTP);
            bb_write(m, k::R_KIP_RPT + (p << 8), k::B_KIP_RPT_SEL, 0xf);
            let _ther = bb_read(m, k::R_RPT_PER + (p << 8), t::B_RPT_PER_TH);
            let _ofst = bb_read(m, k::R_RPT_PER + (p << 8), t::B_RPT_PER_OF);
            let _tssi = bb_read(m, k::R_RPT_PER + (p << 8), t::B_RPT_PER_TSSI);
            let cur = self.avg_thermal[i].read();
            let mut delta: i8 = 0;
            if self.in_.dpk.ch[i] != 0 && cur != 0 { delta = (self.in_.dpk.ther_dpk[i] as i32 - cur as i32) as i8; }
            delta /= 2;
            if bb_read(m, t::R_DPK_WR, t::B_DPK_WR_ST) == 0 && txagc_rf != 0 && self.in_.cv_cav {
                bb_write(m, t::R_DPD_BND + (p << 8) + (kidx << 2), PWSF_MASK, (PWSF_BASE - delta as i32) as u32);
                self.report.dpk_pwsf_writes += 1;
            }
        }
    }

    /// rtw89_phy_cfo_track's state machine (the CFO work's timer included).
    fn cfo_track(&mut self) {
        let ofdma_acc = self.stats.rx_tf_periodic > t::CFO_TF_CNT_TH;
        let tp = self.stats.tx_throughput;
        let c = &mut self.cfo;
        match c.status {
            CfoStatus::Normal => {
                if tp >= t::CFO_TP_UPPER {
                    c.status = CfoStatus::Enhance;
                    c.timer_en = true;
                    c.timer_ms = t::CFO_COMP_PERIOD as u16;
                    self.cfo_work_at = Some(self.now_ms + c.timer_ms as u64);
                }
            }
            CfoStatus::Enhance => {
                if tp <= t::CFO_TP_LOWER {
                    c.status = CfoStatus::Normal;
                } else if ofdma_acc && c.trk_cnt as u32 >= t::CFO_PERIOD_CNT {
                    c.status = CfoStatus::Hold;
                } else {
                    c.trk_cnt = c.trk_cnt.wrapping_add(1);
                }
                if c.status == CfoStatus::Normal {
                    c.trk_cnt = 0;
                    c.timer_en = false;
                }
            }
            CfoStatus::Hold => {
                if tp <= t::CFO_TP_LOWER {
                    c.status = CfoStatus::Normal;
                    c.trk_cnt = 0;
                    c.timer_en = false;
                } else {
                    c.trk_cnt = c.trk_cnt.wrapping_add(1);
                }
            }
        }
    }

    /// rtw89_phy_cfo_dm after the capacitance write: the fine tune when the
    /// capacitance moved, the digital compensation, the statistics reset.
    fn cfo_finish(&mut self, m: &mut impl Mmio, new_cfo: i32, pre_x_cap: u8) {
        let linked = self.linked();
        let c = &mut self.cfo;
        c.cfo_avg_pre = new_cfo;
        c.dcfo_avg_pre = c.dcfo_avg;
        if c.xtal.crystal_cap != pre_x_cap {
            let fine = (t::CFO_SW_COMP_FINE_TUNE << DCFO_COMP_SFT) as i32;
            c.dcfo_avg = if c.dcfo_avg > 0 { c.dcfo_avg - fine } else { c.dcfo_avg + fine };
        }
        // rtw89_dcfo_comp.
        let curr = c.dcfo_avg;
        if linked && curr != 0 {
            let comp = bb_read(m, d::R_DCFO, d::B_DCFO) as i32;
            let sign = if curr > 0 { 1 } else { -1 };
            let v = curr / 625 + sign * comp;
            bb_write(m, t::R_DCFO_COMP_S0_V1, t::B_DCFO_COMP_S0_V1_MSK, v as u32);
        }
        c.statistics_reset();
    }
}
