// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! BT coexistence (Linux rtw89 coex.c, the host side) for the 8852C: the
//! notifications the core makes (init, power on / off, radio state, scan,
//! band switch, role changes, RF calibrations), the decision run Linux
//! calls `_run_coex`, and the firmware events coex reads (reports, BT info,
//! BT scoreboard).
//!
//! What it drives:
//! - the PTA and grant registers (`_set_ant`: the grant word, the control
//!   owner, the polluted-packet table), the PTA setup at init and WL_ON
//!   (`rtw8852c_btc_init_cfg`), the BB writes for BT co-RX (`ctrl_btg_bt_rx`,
//!   `ctrl_nbtg_bt_tx`), the RF LUT writes of the WL RX gain and the S1
//!   standby;
//! - the scoreboard word to BT (`rtw89_mac_cfg_sb`, 1 ms after each write);
//! - the coex host commands of the version the firmware reports (version
//!   rows 0.27.97.0 and 0.27.130.1 of `rtw89_btc_ver_defs`): driver info
//!   (INIT, CTRL, ROLE v101, TXPWR v7), the slot table, the monitored
//!   registers, the report switch, the TDMA / slot policy, the WL channel
//!   for BT AFH, the BT LNA constraint.
//!
//! The decisions cover WL only, WL off / RF off / LPS, WL init, BT off,
//! WHQL, RF calibration, scan, no link, 5 GHz, and a 2.4 GHz station next to
//! a BT with no profile ("BT idle"), with Linux's binding of WL and BT
//! bands. A BT running a profile (HFP, HID, A2DP, PAN, LE audio) keeps the
//! last antenna and policy and is counted (`Report::bt_profile_unhandled`);
//! that machine is a later slice.
//!
//! The state is kept the way Linux keeps it, including what Linux never
//! updates (a field only read stays at its reset value).
//!
//! `Coex` is one bounded stepper. A notification changes the state and
//! queues what Linux does at that point (register writes, scoreboard
//! writes, host commands, the decision run itself); `advance` drains that
//! queue in order. The decision run happens when the queue reaches it, so
//! the scoreboard it reads sees every write queued before. When the
//! policy wants LPS left (`rtw89_set_coex_ctrl_lps`), `advance` hands the
//! caller `Step::LeaveLps`; the caller runs `ps::Op::LeaveLps` and calls
//! `pass`. A notification made while that request is open (the WL_ON radio
//! state the leave makes) is queued right after it, as Linux runs it inside
//! the leave.

use crate::channel_regs as c;
use crate::chan::{Band, Bw};
use crate::coex_regs as x;
use crate::h2c::{Header, HEADER_BYTES};
use crate::link::{Link, LinkError, RING_POLL_US};
use crate::pcie::Dma;
use crate::phy::RfPath;
use crate::prog::{self, Act, Prog, Run};
use crate::ps_regs::R_AX_SCOREBOARD;
use crate::rfk_regs as k;
use crate::Mmio;

// ---- the firmware's coex version ----

/// The coex interface version rows of `rtw89_btc_ver_defs` for the 8852C
/// that this driver speaks. Every member equal in both rows except the
/// report-switch format (`fcxbtcrpt`): fcxtdma 4, fcxslots 2, fcxmreg 2,
/// fwlrole 101, frptmap 3, fcxctrl 1, fcxinit 0, fwc2hfunc 1, drvinfo_ver 0,
/// fcxtrx 107, fcxtxpwr 0, fcxosi 0, info_buf 1280, max_role_num 5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// 0.27.97.0 .. 0.27.130.0: fcxbtcrpt 4 (one command per report).
    Rpt4,
    /// From 0.27.130.1: fcxbtcrpt 205 (one command with the bitmap).
    Rpt205,
}

impl Version {
    /// The row Linux picks for this firmware (the first row whose version
    /// is not above it). Older rows (fcxtdma 3, fcxslots 1, fcxtrx 0) are not
    /// implemented: `None`.
    pub const fn rtl8852c(major: u8, minor: u8, sub: u8, idx: u8) -> Option<Self> {
        let v = (major as u32) << 24 | (minor as u32) << 16 | (sub as u32) << 8 | idx as u32;
        if v >= (27 << 16 | 130 << 8 | 1) {
            Some(Version::Rpt205)
        } else if v >= (27 << 16 | 97 << 8) {
            Some(Version::Rpt4)
        } else {
            None
        }
    }
}

/// rtw89_btc_ver::info_buf.
pub const INFO_BUF: usize = 1280;
/// rtw89_btc_ver::max_role_num (and RTW89_PORT_NUM).
pub const MAX_ROLE_NUM: usize = 5;
/// rtw8852c_chip_info::afh_guard_ch.
pub const AFH_GUARD_CH: u8 = 6;
/// RTW89_COEX_ACT1_WORK_PERIOD (round_jiffies_relative(HZ)).
pub const ACT1_WORK_PERIOD_US: u64 = 1_000_000;
/// rtw89_mac_cfg_sb: fsleep(1000) after the scoreboard write.
pub const SB_SLEEP_US: u32 = 1000;

// ---- names Linux numbers implicitly ----

/// enum btc_mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Wl,
    Bt,
    WlOff,
}

/// enum btc_rfctrl.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Radio {
    WlOff,
    FwCtrl,
    LpsWlOn,
    WlOn,
}

/// A coex notification another stepper hands its caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    /// rtw89_btc_ntfy_radio_state.
    Radio(Radio),
    /// rtw89_btc_ntfy_poweroff.
    PowerOff,
    /// rtw89_btc_ntfy_init(BTC_MODE_NORMAL).
    Init,
    /// rtw89_btc_ntfy_scan_start / _finish.
    ScanStart(Band),
    ScanFinish,
    /// rtw89_btc_ntfy_role_info for the station being joined.
    Role(RoleState),
}

/// enum btc_role_state (the station ones and the role start / stop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleState {
    Start,
    Stop,
    ConnStart,
    ConnEnd,
    DisConn,
}

/// enum btc_reason_and_action: the reasons of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    NtfyInit,
    NtfySwband,
    NtfyWlRfk,
    UpdateBtInfo,
    NtfyScanStart,
    NtfyScanFinish,
    NtfyRoleInfo,
    NtfyRadioState,
    NtfyPoweroff,
    UpdateBtScbd,
    Act1Work,
}

/// The action a run took (enum btc_reason_and_action, actions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    WlOnly,
    WlInit,
    WlOff,
    Freerun,
    BtWhql,
    BtOff,
    BtIdle,
    WlRfk,
    WlNc,
    Wl5g,
    WlOther,
    Wl25gMcc,
    /// A BT profile this slice does not implement; nothing was set.
    BtProfile,
}

// enum btc_cx_poicy_main_type / btc_cx_poicy_type: main << 8 | sub.
pub const BTC_CXP_OFF: u8 = 0;
pub const BTC_CXP_OFFB: u8 = 1;
pub const BTC_CXP_OFFE: u8 = 2;
pub const BTC_CXP_FIX: u8 = 3;
pub const BTC_CXP_PFIX: u8 = 4;
pub const BTC_CXP_OFF_BT: u16 = 0x0000;
pub const BTC_CXP_OFF_WL: u16 = 0x0001;
pub const BTC_CXP_OFF_EQ0: u16 = 0x0002;
pub const BTC_CXP_OFF_EQ1: u16 = 0x0003;
pub const BTC_CXP_OFF_EQ2: u16 = 0x0004;
pub const BTC_CXP_OFF_EQ3: u16 = 0x0005;
pub const BTC_CXP_OFF_EQ4: u16 = 0x0006;
pub const BTC_CXP_OFF_EQ5: u16 = 0x0007;
pub const BTC_CXP_OFF_BWB0: u16 = 0x0008;
pub const BTC_CXP_OFF_BWB1: u16 = 0x0009;
pub const BTC_CXP_OFF_BWB2: u16 = 0x000a;
pub const BTC_CXP_OFF_BWB3: u16 = 0x000b;
pub const BTC_CXP_OFF_WL2: u16 = 0x000c;
pub const BTC_CXP_OFFB_BWB0: u16 = 0x0100;
pub const BTC_CXP_OFFB_BWB1: u16 = 0x0101;
pub const BTC_CXP_OFFB_BWB2: u16 = 0x0102;
pub const BTC_CXP_OFFB_BWB3: u16 = 0x0103;
pub const BTC_CXP_OFFB_BWB4: u16 = 0x0104;
pub const BTC_CXP_OFFE_DEF: u16 = 0x0200;
pub const BTC_CXP_OFFE_DEF2: u16 = 0x0201;
pub const BTC_CXP_OFFE_2GBWISOB: u16 = 0x0202;
pub const BTC_CXP_OFFE_2GISOB: u16 = 0x0203;
pub const BTC_CXP_OFFE_2GBWMIXB: u16 = 0x0204;
pub const BTC_CXP_OFFE_WL: u16 = 0x0205;
pub const BTC_CXP_FIX_TD3030: u16 = 0x0300;
pub const BTC_CXP_FIX_TD5050: u16 = 0x0301;
pub const BTC_CXP_FIX_TD2030: u16 = 0x0302;
pub const BTC_CXP_FIX_TD4010: u16 = 0x0303;
pub const BTC_CXP_FIX_TD7010: u16 = 0x0304;
pub const BTC_CXP_FIX_TD2060: u16 = 0x0305;
pub const BTC_CXP_FIX_TD3060: u16 = 0x0306;
pub const BTC_CXP_FIX_TD2080: u16 = 0x0307;
pub const BTC_CXP_FIX_TDW1B1: u16 = 0x0308;
pub const BTC_CXP_FIX_TD4010ISO: u16 = 0x0309;
pub const BTC_CXP_FIX_TD4010ISO_DL: u16 = 0x030a;
pub const BTC_CXP_FIX_TD4010ISO_UL: u16 = 0x030b;
pub const BTC_CXP_PFIX_TD3030: u16 = 0x0400;
pub const BTC_CXP_PFIX_TD5050: u16 = 0x0401;

// enum btc_ant (the antenna setups of `_set_ant`).
const BTC_ANT_WINIT: u8 = 1;
const BTC_ANT_WONLY: u8 = 2;
const BTC_ANT_WOFF: u8 = 3;
const BTC_ANT_W2G: u8 = 4;
const BTC_ANT_FDD: u8 = 5;
const BTC_ANT_W25G: u8 = 6;
const BTC_ANT_FREERUN: u8 = 7;
const BTC_ANT_WRFK: u8 = 8;
const BTC_ANT_WRFK2: u8 = 9;
const BTC_ANT_PTA: u8 = 10;

// enum btc_gnt_state.
const GNT_HW: u8 = 0;
const GNT_SW_LO: u8 = 1;
const GNT_SW_HI: u8 = 2;

// enum btc_wl_link_mode.
pub const BTC_WLINK_NOLINK: u8 = 0;
pub const BTC_WLINK_STA: u8 = 1;
pub const BTC_WLINK_AP: u8 = 2;
pub const BTC_WLINK_GO: u8 = 3;
pub const BTC_WLINK_GC: u8 = 4;
pub const BTC_WLINK_SCC: u8 = 5;
pub const BTC_WLINK_SB_MCC: u8 = 6;
pub const BTC_WLINK_DB_MCC: u8 = 7;

// enum rtw89_wifi_role.
pub const RTW89_WIFI_ROLE_STATION: u8 = 1;
pub const RTW89_WIFI_ROLE_AP: u8 = 2;
pub const RTW89_WIFI_ROLE_P2P_CLIENT: u8 = 8;
pub const RTW89_WIFI_ROLE_P2P_GO: u8 = 9;

// enum btc_cx_state_map.
pub const BTC_WIDLE: u8 = 0;
pub const BTC_WBUSY_BNOSCAN: u8 = 1;
pub const BTC_WBUSY_BSCAN: u8 = 2;
pub const BTC_WSCAN_BNOSCAN: u8 = 3;
pub const BTC_WSCAN_BSCAN: u8 = 4;
pub const BTC_WLINKING: u8 = 5;

// enum btc_wl_mode bits of the role's mode.
pub const BTC_WL_MODE_HT: u8 = 0;
pub const BTC_WL_MODE_VHT: u8 = 1;
pub const BTC_WL_MODE_HE: u8 = 2;
pub const BTC_WL_MODE_11B: u8 = 3;
pub const BTC_WL_MODE_11G: u8 = 4;

// enum btc_bt_sts_counter / the BT bands of link weights.
const BTC_BT_B2G: usize = 0;
const BTC_BT_B5G: usize = 1;

// enum btf_set (fw.h): coex host-command functions.
pub const SET_REPORT_EN: u8 = 0;
pub const SET_SLOT_TABLE: u8 = 1;
pub const SET_MREG_TABLE: u8 = 2;
pub const SET_CX_POLICY: u8 = 3;
pub const SET_DRV_INFO: u8 = 5;
pub const SET_BT_WL_CH_INFO: u8 = 10;
pub const SET_BT_TX_PWR: u8 = 13;
pub const SET_BT_LNA_CONSTRAIN: u8 = 14;

// enum btc_cxdrvinfo (drvinfo_ver 0: the index is the type byte).
pub const CXDRVINFO_INIT: u8 = 0;
pub const CXDRVINFO_ROLE: u8 = 1;
pub const CXDRVINFO_CTRL: u8 = 6;
pub const CXDRVINFO_TXPWR: u8 = 9;

// enum btc_btf_set_report_en.
const RPT_EN_MONITER: u32 = 14;

// enum btf_reg_type of the monitored registers.
const REG_MAC: u16 = 0x0;
const REG_BB: u16 = 0x1;

// CXST_* slot indexes and the slot types.
pub const CXST_OFF: usize = 0;
pub const CXST_B2W: usize = 1;
pub const CXST_W1: usize = 2;
pub const CXST_W2: usize = 3;
pub const CXST_W2B: usize = 4;
pub const CXST_B1: usize = 5;
pub const CXST_B2: usize = 6;
pub const CXST_B3: usize = 7;
pub const CXST_B4: usize = 8;
pub const CXST_LK: usize = 9;
pub const CXST_BLK: usize = 10;
pub const CXST_E2G: usize = 11;
pub const CXST_E5G: usize = 12;
pub const CXST_EBT: usize = 13;
pub const CXST_ENULL: usize = 14;
pub const CXST_WLK: usize = 15;
pub const CXST_W1FDD: usize = 16;
pub const CXST_B1FDD: usize = 17;
pub const CXST_MAX: usize = 18;
pub const SLOT_MIX: u16 = 0;
pub const SLOT_ISO: u16 = 1;

const BTC_E2G_LIMIT_DEF: u16 = x::BTC_E2G_LIMIT_DEF as u16;
const BTC_BT_RX_NORMAL_LVL: u8 = x::BTC_BT_RX_NORMAL_LVL as u8;

/// struct rtw89_btc_fbtc_tdma: type, rxflctrl, txflctrl, bind, leak_n,
/// ext_ctrl, rxflctrl_role, option_ctrl.
pub type Tdma = [u8; 8];

/// enum btc_cxtd (t_def).
const TD_OFF: Tdma = [0, 0, 0, 0, 0, 0, 0, 0];
const TD_OFF_B2: Tdma = [0, 0, 0, 0, 0, 1, 0, 0];
const TD_OFF_EXT: Tdma = [0, 0, 0, 0, 0, 2, 0, 0];
const TD_FIX: Tdma = [1, 0, 0, 0, 0, 0, 0, 0];
const TD_PFIX: Tdma = [1, 1, 1, 0, 5, 0, 0, 0];

/// struct rtw89_btc_fbtc_slot_v7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub dur: u16,
    pub cxtype: u16,
    pub cxtbl: u32,
}

const fn sl(dur: u16, cxtbl: u32, cxtype: u16) -> Slot { Slot { dur, cxtype, cxtbl } }

/// s_def.
pub const S_DEF: [Slot; CXST_MAX] = [
    sl(100, 0x55555555, SLOT_MIX),
    sl(5, 0xea5a5a5a, SLOT_ISO),
    sl(70, 0xea5a5a5a, SLOT_ISO),
    sl(15, 0xea5a5a5a, SLOT_ISO),
    sl(15, 0xea5a5a5a, SLOT_ISO),
    sl(250, 0xe5555555, SLOT_MIX),
    sl(7, 0xea5a5a5a, SLOT_MIX),
    sl(5, 0xe5555555, SLOT_MIX),
    sl(50, 0xe5555555, SLOT_MIX),
    sl(20, 0xea5a5a5a, SLOT_ISO),
    sl(500, 0x55555555, SLOT_MIX),
    sl(5, 0xea5a5a5a, SLOT_MIX),
    sl(5, 0xffffffff, SLOT_ISO),
    sl(5, 0xe5555555, SLOT_MIX),
    sl(5, 0x55555555, SLOT_MIX),
    sl(250, 0xea5a5a5a, SLOT_MIX),
    sl(50, 0xffffffff, SLOT_ISO),
    sl(50, 0xffffdfff, SLOT_ISO),
];

/// cxtbl.
pub const CXTBL: [u32; 29] = [
    0xffffffff, 0xaaaaaaaa, 0xe5555555, 0xee555555, 0xd5555555, 0x5a5a5a5a, 0xfa5a5a5a, 0xda5a5a5a,
    0xea5a5a5a, 0x6a5a5aaa, 0x6a5a6a5a, 0x6a5a6aaa, 0x6afa5afa, 0xaaaa5aaa, 0xaaffffaa, 0xaa5555aa,
    0xfafafafa, 0xffffddff, 0xdaffdaff, 0xfafadafa, 0xea6a6a6a, 0xea55556a, 0xaafafafa, 0xfafaaafa,
    0xfafffaff, 0xea6a5a5a, 0xfaff5aff, 0xffffdfff, 0xe6555555,
];

/// rtw8852c mon_reg: (type, bytes, offset).
pub const MON_REG: [(u16, u16, u32); 15] = [
    (REG_MAC, 4, 0xda00), (REG_MAC, 4, 0xda04), (REG_MAC, 4, 0xda24), (REG_MAC, 4, 0xda30),
    (REG_MAC, 4, 0xda34), (REG_MAC, 4, 0xda38), (REG_MAC, 4, 0xda44), (REG_MAC, 4, 0xda48),
    (REG_MAC, 4, 0xda4c), (REG_MAC, 4, 0xd200), (REG_MAC, 4, 0xd220), (REG_BB, 4, 0x980),
    (REG_BB, 4, 0x4aa4), (REG_BB, 4, 0x4778), (REG_BB, 4, 0x476c),
];

/// rtw89_btc_rf_trx_para: (wl_tx_power, wl_rx_gain, bt_tx_power, bt_rx_gain).
const RF_PARA_ULINK: [(u32, u32, u8, u8); 9] = [
    (255, 0, 0, 7), (255, 2, 0, 7), (255, 0, 0, 7), (255, 0, 0, 7), (255, 0, 0, 7), (255, 1, 0, 7),
    (6, 1, 0, 7), (13, 1, 0, 7), (13, 1, 0, 7),
];
const RF_PARA_DLINK: [(u32, u32, u8, u8); 9] = [
    (255, 0, 0, 7), (255, 2, 0, 7), (255, 0, 0, 7), (255, 0, 0, 7), (255, 0, 0, 7), (255, 1, 0, 7),
    (255, 1, 0, 7), (255, 1, 0, 7), (255, 1, 0, 7),
];

// ---- inputs ----

/// What the core knows of the chip at init (`btc_set_rfe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub version: Version,
    /// `efuse.rfe_type`.
    pub rfe_type: u8,
    /// `hal.cv`.
    pub cv: u8,
    /// The firmware has SCAN_OFFLOAD (from 0.27.36.0 on the 8852C).
    pub scan_offload: bool,
}

/// One role's link as `rtw89_btc_ntfy_role_info` fills it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinkInfo {
    /// `rtwvif_link->wifi_role` (RTW89_WIFI_ROLE_*).
    pub role: u8,
    /// `rtwvif_link->port`: the role id.
    pub port: u8,
    pub phy: u8,
    pub mac_id: u8,
    /// BIT(BTC_WL_MODE_HE / VHT / HT) of the peer.
    pub mode: u8,
    /// `chan->band_type` (RTW89_BAND_*).
    pub band: u8,
    /// `chan->channel`.
    pub ch: u8,
    /// `chan->band_width` (RTW89_CHANNEL_WIDTH_*).
    pub bw: u8,
    pub noa: bool,
    pub noa_duration: u32,
    pub client_cnt: u8,
}

impl LinkInfo {
    /// A station link on `band` / `ch` / `bw` (port 0, PHY 0).
    pub fn station(mac_id: u8, band: Band, ch: u8, bw: Bw, mode: u8) -> Self {
        Self { role: RTW89_WIFI_ROLE_STATION, port: 0, phy: 0, mac_id, mode, band: band as u8, ch, bw: bw as u8,
            noa: false, noa_duration: 0, client_cnt: 0 }
    }
}

/// `rtw89_btc_phymap`: the path / PHY / band byte of a calibration notice.
pub const fn rfk_phy_map(paths: u8, phy: u8, band: Band) -> u8 {
    (paths & 0xf) | ((1 << phy) & 0x3) << 4 | (band as u8 & 0x3) << 6
}

// ---- state ----

#[derive(Clone, Copy, Debug, Default)]
struct Rlink {
    role: u8,
    active: bool,
    connected: bool,
    pid: u8,
    phy: u8,
    mac_id: u8,
    rf_band: u8,
    ch: u8,
    bw: u8,
    noa: bool,
    noa_dur: u32,
    client_cnt: u8,
    mode: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct Bind {
    rf_band: u8,
    wl_hwb_sel: u8,
    bt_sel: u8,
    wl_link_mode: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Gnt {
    wl_sw_en: bool,
    wl: bool,
    bt_sw_en: bool,
    bt: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Afh {
    en: u8,
    ch: u8,
    bw: u8,
    band: u8,
}

/// The BT side (`rtw89_btc_bt_info`, BT 1).
#[derive(Clone, Copy, Debug, Default)]
pub struct Bt {
    pub enable: bool,
    enable_last: bool,
    pub run_patch_code: bool,
    pub whql_test: bool,
    pub mbx_avl: bool,
    pub scbd: u32,
    pub scbd_c2h: u32,
    pub connect: bool,
    pub inq_pag: bool,
    pub hfp: bool,
    pub hid: bool,
    pub a2dp: bool,
    pub pan: bool,
    pub hi_lna_rx: bool,
    pub lna_constrain: u8,
    pub rf_band_map: u8,
    link_weight: [u8; 2],
    pub link_cnt: u8,
    link_cnt_last: u8,
    link_cnt_chg: bool,
    /// bcnt[BTC_BCNT_INFOUPDATE] / [BTC_BCNT_SCBDUPDATE] / [BTC_BCNT_REENABLE].
    pub info_update: u32,
    pub scbd_update: u32,
    pub reenable: u32,
    raw_info: [u8; 8],
}

/// Counts for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// fwinfo.cnt_h2c / cnt_h2c_fail.
    pub h2c: u32,
    pub h2c_fail: u32,
    /// cnt_notify of the notifications made.
    pub notify: u32,
    /// cnt_dm[BTC_DCNT_RUN].
    pub runs: u32,
    pub c2h: u32,
    /// Report TLVs walked, and the reports cut short by a bad length.
    pub reports: u32,
    pub report_errors: u32,
    pub bt_info: u32,
    pub bt_scbd: u32,
    pub scbd_writes: u32,
    pub leave_lps: u32,
    pub bt_profile_unhandled: u32,
    /// A policy outside this slice's table (counted, nothing set).
    pub policy_unhandled: u32,
    /// Work dropped because the queue was full.
    pub dropped: u32,
    pub last_policy: Option<u16>,
    pub last_action: Option<Action>,
}

/// What `advance` wants next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    More { wait_us: u32 },
    /// rtw89_set_coex_ctrl_lps(true): run `ps::Op::LeaveLps`, then `pass`.
    LeaveLps,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The queue is full; the notification was dropped.
    Full,
    Link(LinkError),
}

/// One queued piece of work.
#[derive(Clone, Copy, Debug)]
enum Item {
    Act(Act),
    /// rtw89_mac_cfg_sb with this scoreboard value (the 1 ms sleep follows
    /// as its own item).
    Sb(u32),
    /// A coex host command: function, ack when done, payload in the arena.
    H2c { func: u8, dack: bool, off: u16, len: u16 },
    LeaveLps,
    Run(Reason),
    After(After),
}

/// What a notification does after its run.
#[derive(Clone, Copy, Debug)]
enum After {
    /// rf_off_pre = rf_off (and lps_pre = lps when true).
    Pre(bool),
}

const PLAN: usize = 256;
const ARENA: usize = 4096;

pub struct Coex {
    pub cfg: Config,
    /// RTW89_FLAG_POWERON (for the scoreboard word); the caller keeps it.
    pub power_on: bool,
    // wl
    init_ok: bool,
    coex_mode: Mode,
    rf_off: bool,
    rf_off_pre: bool,
    lps: u32,
    lps_pre: u32,
    busy: bool,
    scan: bool,
    transacting: bool,
    traffic_ul: bool,
    traffic_dl: bool,
    scan_band: u8,
    scan_phy_map: u8,
    rfk_state: u32,
    rfk_band: u8,
    rlink_info: [LinkInfo; MAX_ROLE_NUM],
    rlink: [Rlink; MAX_ROLE_NUM],
    rf_band_map: u8,
    link_mode: u8,
    role_map: u32,
    link_mode_chg: bool,
    wl_link_mode_chg: bool,
    bg_mode: bool,
    mrole_type: u32,
    wl_scbd: u32,
    wl_scbd_chg: bool,
    afh_last: Afh,
    fw_scan_ctrl: bool,
    // bt
    pub bt: Bt,
    // dm
    wl_only: bool,
    bt_only: bool,
    run_reason: Option<Reason>,
    pub tdma: Tdma,
    pub tdma_now: Tdma,
    pub slot: [Slot; CXST_MAX],
    pub slot_now: [Slot; CXST_MAX],
    policy_force: bool,
    tdma_instant_excute: bool,
    lps_ctrl_change: bool,
    lps_ctrl_scbd: bool,
    out_of_band: bool,
    tdd_en: bool,
    fdd_en: bool,
    tdd_bind: Bind,
    fdd_bind: Bind,
    set_ant_path: u32,
    gnt: [Gnt; 2],
    wl_btg_rx: u8,
    wl_pre_agc: u8,
    trx_para_level: u8,
    wl_tx_power: u32,
    wl_rx_gain: u32,
    wl_stb_chg: bool,
    e2g_slot_limit: u16,
    freerun: bool,
    freerun_chk: bool,
    pub state_map: u8,
    scan_rx_low_pri: bool,
    rpt_en_map: u32,
    btc_ctrl_lps: bool,
    // module (btc_set_rfe)
    ant_type: u32,
    ant_num: u8,
    ant_iso: u8,
    bt0_pos: u8,
    /// The act1 work is queued (`ACT1_WORK_PERIOD_US` from the role notice).
    pub act1_pending: bool,
    // the queue
    plan: [Option<Item>; PLAN],
    len: usize,
    at: usize,
    ins: Option<usize>,
    arena: [u8; ARENA],
    arena_len: usize,
    prog: Prog,
    prog_n: usize,
    waiting: bool,
    pub report: Report,
}

const fn put(mask: u32, value: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

impl Coex {
    /// rtw89_btc_init: every part reset, WL init OK.
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg, power_on: true, init_ok: true, coex_mode: Mode::Normal, rf_off: false, rf_off_pre: false, lps: 0,
            lps_pre: 0, busy: false, scan: false, transacting: false, traffic_ul: false, traffic_dl: false,
            scan_band: 0, scan_phy_map: 0, rfk_state: x::BTC_WRFK_STOP, rfk_band: 0,
            rlink_info: [LinkInfo::default(); MAX_ROLE_NUM], rlink: [Rlink::default(); MAX_ROLE_NUM], rf_band_map: 0,
            link_mode: BTC_WLINK_NOLINK, role_map: 0, link_mode_chg: false, wl_link_mode_chg: false, bg_mode: false,
            mrole_type: 0, wl_scbd: 0, wl_scbd_chg: false, afh_last: Afh::default(), fw_scan_ctrl: false,
            bt: Bt::default(), wl_only: false, bt_only: false, run_reason: None, tdma: TD_OFF, tdma_now: TD_OFF,
            slot: S_DEF, slot_now: S_DEF, policy_force: false, tdma_instant_excute: false, lps_ctrl_change: false,
            lps_ctrl_scbd: false, out_of_band: false, tdd_en: false, fdd_en: false, tdd_bind: Bind::default(),
            fdd_bind: Bind::default(), set_ant_path: 0, gnt: [Gnt::default(); 2], wl_btg_rx: 0, wl_pre_agc: 0,
            trx_para_level: 0, wl_tx_power: 0, wl_rx_gain: 0, wl_stb_chg: false, e2g_slot_limit: 0, freerun: false,
            freerun_chk: false, state_map: BTC_WIDLE, scan_rx_low_pri: false, rpt_en_map: 0, btc_ctrl_lps: false,
            ant_type: x::BTC_ANT_SHARED, ant_num: 0, ant_iso: 10, bt0_pos: 0, act1_pending: false,
            plan: [None; PLAN], len: 0, at: 0, ins: None, arena: [0; ARENA], arena_len: 0, prog: Prog::new(),
            prog_n: 0, waiting: false, report: Report::default(),
        }
    }

    pub fn busy(&self) -> bool { self.at < self.len }
    pub fn shared_antenna(&self) -> bool { self.ant_type == x::BTC_ANT_SHARED }
    pub fn ant_num(&self) -> u8 { self.ant_num }
    pub fn rf_off(&self) -> bool { self.rf_off }
    pub fn lps(&self) -> u32 { self.lps }
    pub fn scbd(&self) -> u32 { self.wl_scbd }
    pub fn link_mode(&self) -> u8 { self.link_mode }
    pub fn out_of_band(&self) -> bool { self.out_of_band }
    pub fn tdd_band(&self) -> u8 { self.tdd_bind.rf_band }
    pub fn rpt_en_map(&self) -> u32 { self.rpt_en_map }
    /// `btc.btc_ctrl_lps`: coex holds LPS off (`track::Lps::btc_ctrl_lps`).
    pub fn ctrl_lps(&self) -> bool { self.btc_ctrl_lps }
    pub fn rfk_running(&self) -> bool { self.rfk_state != x::BTC_WRFK_STOP }

    // ---- the queue ----

    fn push(&mut self, item: Item) {
        if self.len >= PLAN {
            self.report.dropped += 1;
            return;
        }
        match self.ins {
            Some(i) => {
                let mut j = self.len;
                while j > i { self.plan[j] = self.plan[j - 1]; j -= 1; }
                self.plan[i] = Some(item);
                self.ins = Some(i + 1);
            }
            None => self.plan[self.len] = Some(item),
        }
        self.len += 1;
    }

    fn act(&mut self, a: Act) { self.push(Item::Act(a)); }
    fn bb(&mut self, reg: u32, mask: u32, v: u32) { self.act(Act::Bb(reg, mask, v)); }
    /// rtw89_write32_set.
    fn set32(&mut self, reg: u32, bits: u32) { self.act(Act::Mac(reg, bits, bits >> bits.trailing_zeros())); }
    fn rf(&mut self, path: RfPath, addr: u32, v: u32) { self.act(Act::Rf(path, addr, crate::phy::RFREG_MASK, v)); }

    fn stage(&mut self, payload: &[u8]) -> Option<(u16, u16)> {
        if self.arena_len + payload.len() > ARENA {
            self.report.dropped += 1;
            return None;
        }
        let off = self.arena_len;
        self.arena[off..off + payload.len()].copy_from_slice(payload);
        self.arena_len += payload.len();
        Some((off as u16, payload.len() as u16))
    }

    /// _send_fw_cmd (no H2C macro on this chip): the checks, then the
    /// command with "ack when done". `false` when a check failed (Linux's
    /// -EINVAL); a send that fails later counts and is treated as sent, as
    /// Linux returns 0 then.
    fn fw_cmd(&mut self, func: u8, payload: &[u8]) -> bool {
        if payload.is_empty() || payload.len() > x::BTC_H2C_MAXLEN as usize || !self.init_ok
            || (self.rf_off_pre && self.rf_off)
            || (self.lps_pre == x::BTC_LPS_RF_OFF && self.lps == x::BTC_LPS_RF_OFF)
        {
            self.report.h2c_fail += 1;
            return false;
        }
        if let Some((off, len)) = self.stage(payload) { self.push(Item::H2c { func, dack: true, off, len }); }
        true
    }

    /// The driver-info commands (rtw89_fw_h2c_cxdrv_*): no checks, no acks.
    fn drv_info(&mut self, payload: &[u8]) {
        if let Some((off, len)) = self.stage(payload) { self.push(Item::H2c { func: SET_DRV_INFO, dack: false, off, len }); }
    }

    /// The caller did what `Step::LeaveLps` asked.
    pub fn pass(&mut self) {
        if self.waiting {
            self.waiting = false;
            self.ins = None;
            self.at += 1;
        }
    }

    /// Runs the queue until it waits, asks, or is empty.
    pub fn advance(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, link: &mut Link, now_us: u64) -> Result<Step, Error> {
        loop {
            if self.at >= self.len {
                self.len = 0;
                self.at = 0;
                self.arena_len = 0;
                self.plan = [None; PLAN];
                return Ok(Step::Done);
            }
            let item = self.plan[self.at].expect("queued");
            match item {
                Item::Act(_) => {
                    if self.prog_n == 0 {
                        self.prog.clear();
                        let mut i = self.at;
                        while i < self.len && self.prog_n < prog::QUEUE {
                            let Some(Item::Act(a)) = self.plan[i] else { break };
                            self.prog.push(a);
                            self.prog_n += 1;
                            i += 1;
                        }
                    }
                    match self.prog.run(m, now_us) {
                        Run::Wait(w) => return Ok(Step::More { wait_us: w }),
                        Run::Empty => {
                            self.at += self.prog_n;
                            self.prog_n = 0;
                        }
                    }
                }
                Item::Sb(val) => {
                    // rtw89_mac_cfg_sb.
                    let fw = (m.read32(R_AX_SCOREBOARD) & x::B_MAC_AX_SB_FW_MASK) >> 24;
                    let fw = (fw & !x::B_MAC_AX_BTGS1_NOTIFY)
                        | if self.power_on { crate::ps_regs::MAC_AX_NOTIFY_TP_MAJOR } else { crate::ps_regs::MAC_AX_NOTIFY_PWR_MAJOR };
                    let v = x::B_AX_TOGGLE | (val & x::B_MAC_AX_SB_DRV_MASK) | put(x::B_MAC_AX_SB_FW_MASK, fw);
                    m.write32(R_AX_SCOREBOARD, v);
                    self.report.scbd_writes += 1;
                    self.at += 1;
                }
                Item::H2c { func, dack, off, len } => {
                    let (off, len) = (off as usize, len as usize);
                    let mut pk = [0u8; HEADER_BYTES + 512];
                    let h = Header::command(x::H2C_CAT_OUTSRC as u8, x::BTFC_SET as u8, func, link.seq, false, dack);
                    pk[..HEADER_BYTES].copy_from_slice(&h.encode(len));
                    pk[HEADER_BYTES..HEADER_BYTES + len].copy_from_slice(&self.arena[off..off + len]);
                    match link.send(m, dma, now_us, &pk[..HEADER_BYTES + len]) {
                        Ok(false) => return Ok(Step::More { wait_us: RING_POLL_US }),
                        Ok(true) => self.report.h2c += 1,
                        Err(_) => self.report.h2c_fail += 1,
                    }
                    self.at += 1;
                }
                Item::LeaveLps => {
                    self.waiting = true;
                    self.ins = Some(self.at + 1);
                    return Ok(Step::LeaveLps);
                }
                Item::Run(reason) => {
                    self.ins = Some(self.at + 1);
                    self.run_coex(m, reason);
                    self.ins = None;
                    self.at += 1;
                }
                Item::After(After::Pre(lps)) => {
                    self.rf_off_pre = self.rf_off;
                    if lps { self.lps_pre = self.lps; }
                    self.at += 1;
                }
            }
        }
    }

    fn room(&self) -> Result<(), Error> { if self.len + 64 > PLAN { Err(Error::Full) } else { Ok(()) } }

    // ---- notifications ----

    /// rtw89_btc_ntfy_poweron: a count.
    pub fn power_on(&mut self) { self.report.notify += 1; }

    /// rtw89_btc_ntfy_init.
    pub fn init(&mut self, mode: Mode) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        self.coex_mode = mode;
        self.wl_only = mode == Mode::Wl;
        self.bt_only = mode == Mode::Bt;
        self.rf_off = mode == Mode::WlOff;
        if !self.init_ok { return Ok(()); }
        self.bt.enable = true;
        self.bt.run_patch_code = true;
        self.set_rfe();
        self.init_cfg();
        self.write_scbd(x::BTC_WSCB_ACTIVE | x::BTC_WSCB_ON | x::BTC_WSCB_BTLOG, true);
        // rtw89_mac_get_ctrl_path: false on the 8852C.
        // _set_init_info.
        self.drv_init();
        self.drv_ctrl();
        self.fw_set_slots();
        self.fw_set_monreg();
        self.set_wl_tx_power(x::RTW89_BTC_WL_DEF_TX_PWR);
        // _update_sdm_map: every RF path / BT pair ends up "interacting"
        // (ant_xmap, or the SIR state that stays LOW); `bind` uses that.
        self.set_wl_tx_power(x::RTW89_BTC_WL_DEF_TX_PWR);
        self.fw_set_monreg();
        self.fw_set_slots();
        self.drv_init();
        self.drv_ctrl();
        self.push(Item::Run(Reason::NtfyInit));
        Ok(())
    }

    /// rtw89_btc_ntfy_poweroff.
    pub fn power_off(&mut self) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        self.rf_off = true;
        self.busy = false;
        self.lps = x::BTC_LPS_OFF;
        self.write_scbd(x::BTC_WSCB_ALL, false);
        self.push(Item::Run(Reason::NtfyPoweroff));
        self.push(Item::After(After::Pre(false)));
        Ok(())
    }

    /// rtw89_btc_ntfy_radio_state.
    pub fn radio_state(&mut self, r: Radio) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        match r {
            Radio::WlOff => { self.rf_off = true; self.lps = x::BTC_LPS_OFF; self.busy = false; }
            Radio::FwCtrl => { self.rf_off = false; self.lps = x::BTC_LPS_RF_OFF; self.busy = false; }
            Radio::LpsWlOn => { self.rf_off = false; self.lps = x::BTC_LPS_RF_ON; self.busy = false; }
            Radio::WlOn => { self.rf_off = false; self.lps = x::BTC_LPS_OFF; }
        }
        match r {
            Radio::WlOn => {
                self.write_scbd(x::BTC_WSCB_ACTIVE | x::BTC_WSCB_ON | x::BTC_WSCB_BTLOG, true);
                self.init_cfg();
            }
            Radio::WlOff => self.write_scbd(x::BTC_WSCB_ALL, false),
            _ => self.write_scbd(x::BTC_WSCB_ACTIVE, false),
        }
        self.tdma_instant_excute = true;
        self.push(Item::Run(Reason::NtfyRadioState));
        self.push(Item::After(After::Pre(true)));
        Ok(())
    }

    /// rtw89_btc_ntfy_scan_start (PHY 0).
    pub fn scan_start(&mut self, band: Band) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        self.scan = true;
        self.scan_band = band as u8;
        self.scan_phy_map |= 1;
        // _fw_set_drv_info(CXDRVINFO_SCAN): no builder for it.
        if self.cfg.scan_offload { self.fw_scan_ctrl = true; }
        self.push(Item::Run(Reason::NtfyScanStart));
        Ok(())
    }

    /// rtw89_btc_ntfy_scan_finish (PHY 0).
    pub fn scan_finish(&mut self) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        self.scan = false;
        self.scan_phy_map &= !1;
        self.tdma_instant_excute = true;
        self.push(Item::Run(Reason::NtfyScanFinish));
        Ok(())
    }

    /// rtw89_btc_ntfy_switch_band (no DBCC: only the run).
    pub fn switch_band(&mut self) -> Result<(), Error> {
        self.room()?;
        self.report.notify += 1;
        self.push(Item::Run(Reason::NtfySwband));
        Ok(())
    }

    /// rtw89_btc_ntfy_role_info / _ntfy_role_info for a station role.
    pub fn role_info(&mut self, link: LinkInfo, state: RoleState) -> Result<(), Error> {
        self.room()?;
        let rid = link.port as usize;
        if rid >= MAX_ROLE_NUM || link.phy >= 2 || link.phy != 0 { return Ok(()); }
        self.report.notify += 1;
        self.rlink_info[rid] = link;
        let connected = state == RoleState::ConnEnd;
        let refresh = match state {
            RoleState::Start | RoleState::Stop => return Ok(()),
            RoleState::ConnStart => { self.transacting = true; self.act1_pending = true; false }
            RoleState::ConnEnd => { self.transacting = false; true }
            RoleState::DisConn => { self.transacting = true; self.act1_pending = true; false }
        };
        if refresh {
            self.update_wl_info(&link, connected);
            self.drv_role();
        }
        self.push(Item::Run(Reason::NtfyRoleInfo));
        Ok(())
    }

    /// rtw89_coex_act1_work (`act1_pending`, one period after the notice).
    pub fn act1_work(&mut self) -> Result<(), Error> {
        self.room()?;
        self.act1_pending = false;
        self.push(Item::Run(Reason::Act1Work));
        Ok(())
    }

    /// rtw89_btc_ntfy_wl_rfk (`phy_map` from `rfk_phy_map`); `start` is
    /// BTC_WRFK_START, else BTC_WRFK_STOP. The start's poll in Linux stops
    /// at the first answer, which is "allow".
    pub fn wl_rfk(&mut self, phy_map: u8, start: bool) -> Result<(), Error> {
        self.room()?;
        self.rfk_band = (phy_map as u32 & x::BTC_RFK_BAND_MAP) as u8 >> 6;
        if start {
            self.rfk_state = x::BTC_WRFK_START;
            self.report.notify += 1;
            self.write_scbd(x::BTC_WSCB_WLRFK, true);
        } else {
            self.rfk_state = x::BTC_WRFK_STOP;
            self.write_scbd(x::BTC_WSCB_WLRFK, false);
        }
        self.push(Item::Run(Reason::NtfyWlRfk));
        Ok(())
    }

    /// rtw89_btc_c2h_handle: a C2H of category OUTSRC with this class,
    /// function and body (after the 8-byte header).
    pub fn c2h(&mut self, class: u8, func: u8, body: &[u8]) -> Result<(), Error> {
        if class as u32 != x::BTFC_FW_EVENT { return Ok(()); }
        self.report.c2h += 1;
        // The second BT's events update `bt1`, which the 8852C (one BT)
        // never reads; this slice keeps no state for it.
        if func as u32 & x::BT_C2H_FUNC_BT2ND != 0 { return Ok(()); }
        match func as u32 {
            x::BTF_EVNT_RPT => self.parse_report(body),
            x::BTF_EVNT_BT_INFO => {
                self.room()?;
                self.bt.info_update += 1;
                self.report.bt_info += 1;
                self.update_bt_info(body);
            }
            x::BTF_EVNT_BT_SCBD => {
                self.room()?;
                if body.len() < 4 { return Ok(()); }
                self.bt.scbd_update += 1;
                self.report.bt_scbd += 1;
                self.bt.scbd_c2h = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                self.update_bt_scbd(self.bt.scbd_c2h);
                self.push(Item::Run(Reason::UpdateBtScbd));
            }
            // BT_REG, RUNINFO, PSD, DEV_INFO, and (fwc2hfunc 1) the
            // overflow / loopback events: counted only.
            _ => {}
        }
        Ok(())
    }

    /// _parse_btc_report: the TLVs walked (type u8, length le16, value),
    /// bounded by `INFO_BUF`; the contents are not kept by this slice.
    fn parse_report(&mut self, body: &[u8]) {
        let body = &body[..body.len().min(INFO_BUF)];
        let mut i = 0;
        while i + 3 <= body.len() {
            let len = u16::from_le_bytes([body[i + 1], body[i + 2]]) as usize;
            if i + 3 + len > body.len() { self.report.report_errors += 1; return; }
            self.report.reports += 1;
            i += 3 + len;
        }
    }

    /// _update_bt_info for BT 1 on 2.4 GHz: the low bytes 1 and 2.
    fn update_bt_info(&mut self, buf: &[u8]) {
        if buf.len() < 3 || buf[1] & 0x7f != 6 { return; }
        self.bt.rf_band_map |= 1 << Band::G2 as u8;
        let mut raw = [0u8; 8];
        let n = buf.len().min(8);
        raw[..n].copy_from_slice(&buf[..n]);
        if raw == self.bt.raw_info { return; }
        self.bt.raw_info = raw;
        let b = raw[2];
        self.bt.connect = b & 1 != 0;
        self.bt.inq_pag = b & 4 != 0;
        self.bt.hfp = b & 0x10 != 0;
        self.bt.hid = b & 0x20 != 0;
        self.bt.a2dp = b & 0x40 != 0;
        self.bt.pan = b & 0x80 != 0;
        self.update_bt_link_cnt();
        self.update_bt_ctrl_lps();
        self.push(Item::Run(Reason::UpdateBtInfo));
    }

    /// _update_bt_link_cnt (2.4 GHz, no LE audio, no A2DP vendor / sink).
    fn update_bt_link_cnt(&mut self) {
        let b = &mut self.bt;
        b.link_cnt_last = b.link_cnt;
        b.link_cnt = b.hfp as u8 + b.hid as u8 + b.a2dp as u8 + b.pan as u8;
        let w = if b.a2dp {
            40 + if b.hid { 10 } else { 0 }
        } else if b.pan || b.inq_pag {
            30
        } else if b.link_cnt == 0 {
            5
        } else {
            9
        };
        b.link_weight[BTC_BT_B2G] = w;
        b.link_cnt_chg = b.link_cnt_last != b.link_cnt;
    }

    /// _update_bt_scbd for BT 1 with this value.
    fn update_bt_scbd(&mut self, val: u32) {
        self.lps_ctrl_change = false;
        if val == 0xffff_ffff { return; }
        let b = &mut self.bt;
        b.enable = val & x::BTC_BSCB_ON != 0;
        if b.enable && !b.enable_last {
            // _reset_btc_var(BTC_RESET_BTINFO).
            let (scbd_c2h, info_update, scbd_update, reenable) = (b.scbd_c2h, b.info_update, b.scbd_update, b.reenable);
            *b = Bt::default();
            b.scbd_c2h = scbd_c2h;
            b.info_update = info_update;
            b.scbd_update = scbd_update;
            b.reenable = reenable + 1;
            b.enable = true;
            b.rf_band_map = 1 << Band::G2 as u8;
            b.link_weight[BTC_BT_B2G] = 5;
        }
        b.enable_last = b.enable;
        b.mbx_avl = val & x::BTC_BSCB_ACT != 0;
        b.whql_test = val & x::BTC_BSCB_WHQL != 0;
        b.a2dp = val & x::BTC_BSCB_A2DP_ACT != 0;
        b.pan = val & x::BTC_BSCB_PAN_ACT != 0;
        b.hfp = val & x::BTC_BSCB_HFP_ACT != 0;
        b.hid = val & x::BTC_BSCB_HID_ACT != 0;
        b.lna_constrain = 4 + (val & x::BTC_BSCB_BT_LNAB0 != 0) as u8 + (val & x::BTC_BSCB_BT_LNAB1 != 0) as u8 * 2;
        b.hi_lna_rx = val & x::BTC_BSCB_BT_HILNA != 0;
        b.connect = val & x::BTC_BSCB_BT_CONNECT != 0;
        b.run_patch_code = val & x::BTC_BSCB_PATCH_CODE != 0;
        b.scbd = val;
        self.update_bt_ctrl_lps();
    }

    /// _update_bt_ctrl_lps.
    fn update_bt_ctrl_lps(&mut self) {
        let ctrl = if self.out_of_band || self.freerun {
            false
        } else {
            self.bt.whql_test || self.bt.a2dp || self.bt.hfp || self.bt.pan
        };
        self.lps_ctrl_change = self.lps_ctrl_scbd != ctrl;
        self.lps_ctrl_scbd = ctrl;
    }

    // ---- chip ops (rtw8852c) ----

    /// rtw8852c_btc_set_rfe.
    fn set_rfe(&mut self) {
        let rfe = self.cfg.rfe_type;
        self.ant_num = if rfe > 0 { if rfe % 2 == 1 { 2 } else { 3 } } else { 2 };
        self.ant_iso = 10;
        if self.ant_num == 3 {
            self.ant_type = 1;
            self.bt0_pos = 0;
        } else {
            self.ant_type = x::BTC_ANT_SHARED;
            self.bt0_pos = 1;
        }
    }

    /// rtw8852c_btc_init_cfg.
    fn init_cfg(&mut self) {
        // rtw89_mac_coex_init_v1 (RTK mode).
        self.set32(x::R_AX_BTC_CFG, x::B_AX_BTC_EN | x::B_AX_BTG_LNA1_GAIN_SEL);
        self.set32(x::R_AX_BT_CNT_CFG, x::B_AX_BT_CNT_EN);
        self.act(Act::Mac16(x::R_AX_CCA_CFG_0, 0, x::B_AX_BTCCA_EN as u16));
        self.act(Act::Mac16(x::R_AX_CCA_CFG_0, x::B_AX_BTCCA_BRK_TXOP_EN as u16, 0));
        self.act(Act::Mac(x::R_AX_BTC_CFG, x::B_AX_BTC_MODE_MASK, x::MAC_AX_RTK_MODE));
        self.act(Act::Mac(x::R_AX_RTK_MODE_CFG_V1, x::B_AX_SAMPLE_CLK_MASK, x::MAC_AX_RTK_RATE));
        // btc_set_wl_pri: TX response, then beacon, high priority.
        self.set32(x::R_BTC_COEX_WL_REQ, x::B_BTC_RSP_ACK_HI);
        self.set32(x::R_BTC_COEX_WL_REQ, x::B_BTC_TX_BCN_HI);
        self.rf(RfPath::A, x::RR_WLSEL, 0);
        self.rf(RfPath::B, x::RR_WLSEL, 0);
        if self.shared_antenna() {
            self.trx_mask(RfPath::A, x::BTC_BT_SS_GROUP, 0x5ff);
            self.trx_mask(RfPath::B, x::BTC_BT_SS_GROUP, 0x5ff);
            self.trx_mask(RfPath::A, x::BTC_BT_TX_GROUP, 0x5ff);
        } else {
            self.trx_mask(RfPath::A, x::BTC_BT_SS_GROUP, 0x5df);
            self.trx_mask(RfPath::B, x::BTC_BT_SS_GROUP, 0x5df);
        }
        self.act(Act::MacWrite(x::R_AX_BT_BREAK_TABLE, x::BTC_BREAK_PARAM));
        self.set32(x::R_AX_BT_CNT_CFG, x::B_AX_BT_CNT_EN | x::B_AX_BT_CNT_RST_V1);
    }

    /// rtw8852c_set_trx_mask.
    fn trx_mask(&mut self, path: RfPath, group: u32, val: u32) {
        self.rf(path, c::RR_LUTWE, 0x20000);
        self.rf(path, k::RR_LUTWA, group);
        self.rf(path, k::RR_LUTWD0, val);
        self.rf(path, c::RR_LUTWE, 0x0);
    }

    /// rtw8852c_ctrl_btg_bt_rx.
    fn ctrl_btg_bt_rx(&mut self, en: bool) {
        let v = |on: u32, off: u32| if en { on } else { off };
        self.bb(c::R_PATH0_BT_SHARE_V1, c::B_PATH0_BT_SHARE_V1, v(1, 0));
        self.bb(c::R_PATH0_BTG_PATH_V1, c::B_PATH0_BTG_PATH_V1, 0);
        self.bb(c::R_PATH1_G_LNA6_OP1DB_V1, c::B_PATH1_G_LNA6_OP1DB_V1, v(0x20, 0x1a));
        self.bb(c::R_PATH1_G_TIA0_LNA6_OP1DB_V1, c::B_PATH1_G_TIA0_LNA6_OP1DB_V1, v(0x30, 0x2a));
        self.bb(c::R_PATH1_BT_SHARE_V1, c::B_PATH1_BT_SHARE_V1, v(1, 0));
        self.bb(c::R_PATH1_BTG_PATH_V1, c::B_PATH1_BTG_PATH_V1, v(1, 0));
        self.bb(c::R_PMAC_GNT, c::B_PMAC_GNT_P1, v(0, 0xf));
        if !en { self.bb(c::R_PMAC_GNT, c::B_PMAC_GNT_P2, 0x4); }
        self.bb(c::R_CHBW_MOD, c::B_BT_SHARE, v(1, 0));
        self.bb(c::R_FC0_BW, c::B_ANT_RX_BT_SEG0, v(2, 0));
        self.bb(c::R_BT_DYN_DC_EST_EN, c::B_BT_DYN_DC_EST_EN_MSK, v(1, 0));
        self.bb(c::R_GNT_BT_WGT_EN, c::B_GNT_BT_WGT_EN, v(1, 0));
    }

    /// rtw8852c_ctrl_nbtg_bt_tx.
    fn ctrl_nbtg_bt_tx(&mut self, en: bool) {
        let v = |on: u32, off: u32| if en { on } else { off };
        self.bb(x::R_PATH0_FRC_FIR_TYPE_V1, x::B_PATH0_FRC_FIR_TYPE_MSK_V1, v(3, 0));
        self.bb(x::R_PATH1_FRC_FIR_TYPE_V1, x::B_PATH1_FRC_FIR_TYPE_MSK_V1, v(3, 0));
        self.bb(x::R_PATH0_RXBB_V1, x::B_PATH0_RXBB_MSK_V1, v(0xf, 0x60));
        self.bb(x::R_PATH1_RXBB_V1, x::B_PATH1_RXBB_MSK_V1, v(0xf, 0x60));
        self.bb(x::R_PATH0_G_LNA6_OP1DB_V1, x::B_PATH0_G_LNA6_OP1DB_V1, v(0x80, 0x1a));
        self.bb(c::R_PATH1_G_LNA6_OP1DB_V1, c::B_PATH1_G_LNA6_OP1DB_V1, v(0x80, 0x1a));
        self.bb(c::R_PATH0_G_TIA0_LNA6_OP1DB_V1, x::B_PATH0_G_TIA0_LNA6_OP1DB_V1, v(0x80, 0x2a));
        self.bb(x::R_PATH0_G_TIA1_LNA6_OP1DB_V1, x::B_PATH0_G_TIA1_LNA6_OP1DB_V1, v(0x80, 0x2a));
        self.bb(c::R_PATH1_G_TIA0_LNA6_OP1DB_V1, c::B_PATH1_G_TIA0_LNA6_OP1DB_V1, v(0x80, 0x2a));
        self.bb(x::R_PATH1_G_TIA1_LNA6_OP1DB_V1, x::B_PATH1_G_TIA1_LNA6_OP1DB_V1, v(0x80, 0x2a));
        self.bb(x::R_PATH0_BT_BACKOFF_V1, x::B_PATH0_BT_BACKOFF_V1, v(0x780D1E, 0x79E99E));
        self.bb(x::R_PATH1_BT_BACKOFF_V1, x::B_PATH1_BT_BACKOFF_V1, v(0x780D1E, 0x79E99E));
        self.bb(x::R_P0_BACKOFF_IBADC_V1, x::B_P0_BACKOFF_IBADC_V1, v(0x34, 0x26));
        self.bb(x::R_P1_BACKOFF_IBADC_V1, x::B_P1_BACKOFF_IBADC_V1, v(0x34, 0x26));
    }

    /// rtw8852c_btc_set_wl_rx_gain (with rtw8852c_set_wl_lna2).
    fn chip_wl_rx_gain(&mut self, level: u32) {
        let lna2 = match level {
            1 => { self.ctrl_nbtg_bt_tx(true); 0 }
            2 => { self.ctrl_nbtg_bt_tx(false); 1 }
            _ => { self.ctrl_nbtg_bt_tx(false); 0 }
        };
        let odd = if lna2 == 1 { 0x5 } else { 0x17 };
        self.rf(RfPath::B, c::RR_LUTWE, 0x1000);
        for (a, d) in [(0, 0x15), (1, odd), (2, 0x15), (3, odd)] {
            self.rf(RfPath::B, k::RR_LUTWA, a);
            self.rf(RfPath::B, k::RR_LUTWD0, d);
        }
        self.rf(RfPath::B, c::RR_LUTWE, 0x0);
    }

    /// rtw8852c_btc_wl_s1_standby.
    fn wl_s1_standby(&mut self, state: bool) {
        self.rf(RfPath::B, c::RR_LUTWE, 0x80000);
        self.rf(RfPath::B, k::RR_LUTWA, 0x1);
        self.rf(RfPath::B, x::RR_LUTWD1, 0x620);
        self.rf(RfPath::B, k::RR_LUTWD0, if state { 0x179c } else { 0x208 });
        self.rf(RfPath::B, c::RR_LUTWE, 0x0);
    }

    // ---- scoreboard ----

    /// _write_scbd for BT 1.
    fn write_scbd(&mut self, val: u32, state: bool) {
        let scbd = if state { self.wl_scbd | val } else { self.wl_scbd & !val };
        if val & (x::BTC_WSCB_CTCODE | x::BTC_WSCB_RXGAIN | x::BTC_WSCB_RXGAIN_56G) != 0 {
            self.wl_scbd = scbd;
            self.push(Item::Sb(scbd));
            self.act(Act::Sleep(SB_SLEEP_US));
        } else if val & (x::BTC_WSCB_ACTIVE | x::BTC_WSCB_ON | x::BTC_WSCB_WLRFK) != 0 || scbd != self.wl_scbd {
            self.wl_scbd = scbd;
            self.wl_scbd_chg = true;
        }
    }

    // ---- host commands ----

    /// rtw89_fw_h2c_cxdrv_init (fcxinit 0), from `_set_init_info`.
    fn drv_init(&mut self) {
        let ant_info = 0u8; // single_pos, diversity, btg_pos, stream_cnt: 0 on the 8852C
        let mod_info = (self.bt0_pos & 1) << 1; // bt_solo 0, sw_type INTERNAL (0), wa_type 0
        let info = self.wl_only as u8 | (self.init_ok as u8) << 1 | (self.bt_only as u8) << 4;
        let p = [CXDRVINFO_INIT, 12, self.ant_type as u8, self.ant_num, self.ant_iso, ant_info, self.cfg.rfe_type,
            self.cfg.cv, mod_info, 0, AFH_GUARD_CH, info, 0, 0];
        self.drv_info(&p);
    }

    /// rtw89_fw_h2c_cxdrv_ctrl (fcxctrl 1: no trace step).
    fn drv_ctrl(&mut self) {
        // manual, igno_bt, always_freerun (BTC_MODE_COTX): all 0 here.
        let p = [CXDRVINFO_CTRL, 4, 0, 0, 0, 0];
        self.drv_info(&p);
    }

    /// rtw89_fw_h2c_cxtxpwr_v7.
    fn drv_txpwr(&mut self) {
        let p = [CXDRVINFO_TXPWR, 7, 1, (self.wl_tx_power & 0xff) as u8];
        self.drv_info(&p);
    }

    /// The ROLE v101 payload.
    pub fn role_payload(&self) -> [u8; 58] {
        let mut p = [0u8; 58];
        p[0] = CXDRVINFO_ROLE;
        p[1] = 56;
        p[2] = 0; // connect_cnt: never set
        p[3] = self.link_mode;
        p[4..6].copy_from_slice(&(self.role_map as u16).to_le_bytes());
        for (i, r) in self.rlink.iter().enumerate() {
            let o = 6 + 8 * i;
            p[o] = r.connected as u8 | (r.pid & 7) << 1 | (r.phy & 1) << 4 | (r.noa as u8) << 5 | (r.rf_band & 3) << 6;
            p[o + 1] = (r.bw & 0x7f) << 1; // client_ps 0
            p[o + 2] = r.role;
            p[o + 3] = r.ch;
            p[o + 4..o + 8].copy_from_slice(&r.noa_dur.to_le_bytes());
        }
        p[46..50].copy_from_slice(&self.mrole_type.to_le_bytes());
        // mrole_noa_duration 0; dbcc_en 0, dbcc_chg 0, 2g_phy 0, link_mode_chg.
        p[54..58].copy_from_slice(&((self.link_mode_chg as u32) << 4).to_le_bytes());
        p
    }

    fn drv_role(&mut self) {
        let p = self.role_payload();
        self.drv_info(&p);
    }

    /// rtw89_btc_fw_set_slots (fcxslots 2).
    fn fw_set_slots(&mut self) {
        let mut p = [0u8; 3 + 8 * CXST_MAX];
        p[0] = SET_SLOT_TABLE;
        p[1] = 2;
        p[2] = CXST_MAX as u8;
        for (i, s) in self.slot.iter().enumerate() {
            p[3 + 8 * i..3 + 8 * i + 8].copy_from_slice(&slot_bytes(s));
        }
        self.fw_cmd(SET_SLOT_TABLE, &p);
    }

    /// btc_fw_set_monreg (fcxmreg 2: the v1 layout).
    fn fw_set_monreg(&mut self) {
        let mut p = [0u8; 2 + 8 * 15];
        p[0] = 2;
        p[1] = MON_REG.len() as u8;
        for (i, (t, b, o)) in MON_REG.iter().enumerate() {
            let q = 2 + 8 * i;
            p[q..q + 2].copy_from_slice(&t.to_le_bytes());
            p[q + 2..q + 4].copy_from_slice(&b.to_le_bytes());
            p[q + 4..q + 8].copy_from_slice(&o.to_le_bytes());
        }
        self.fw_cmd(SET_MREG_TABLE, &p);
    }

    /// rtw89_btc_fw_en_rpt.
    fn fw_en_rpt(&mut self, map: u32) {
        if map == self.rpt_en_map { return; }
        let ok = match self.cfg.version {
            Version::Rpt205 => {
                let mut p = [0u8; 7];
                p[0] = SET_REPORT_EN;
                p[1] = 5;
                p[2] = 4;
                p[3..7].copy_from_slice(&map.to_le_bytes());
                self.fw_cmd(SET_REPORT_EN, &p)
            }
            Version::Rpt4 => {
                let mut ok = false;
                for i in 0..RPT_EN_MONITER {
                    let mut p = [0u8; 9];
                    p[0] = 4;
                    p[1..5].copy_from_slice(&i.to_le_bytes());
                    p[5..9].copy_from_slice(&((map >> i) & 1).to_le_bytes());
                    ok = self.fw_cmd(SET_REPORT_EN, &p);
                }
                ok
            }
        };
        if ok { self.rpt_en_map = map; }
    }

    // ---- the run ----

    fn run_coex(&mut self, m: &mut impl Mmio, reason: Reason) {
        self.run_reason = Some(reason);
        let mode = self.tdd_bind.wl_link_mode;
        if !self.init_ok { return; }
        if self.rf_off_pre == self.rf_off && self.lps_pre == self.lps && !self.lps_ctrl_change && !self.lps_ctrl_scbd {
            if matches!(reason, Reason::NtfyPoweroff | Reason::NtfyRadioState) { return; }
            if self.rf_off || self.lps == x::BTC_LPS_RF_OFF { return; }
        }
        // _update_run_ctrl_info: the control copy takes `scan_info.fw_scan`,
        // which nothing sets, over what the scan notice set.
        self.fw_scan_ctrl = false;
        if reason == Reason::NtfyRadioState {
            let v = m.read32(R_AX_SCOREBOARD);
            self.update_bt_scbd(v);
        }
        self.freerun = false;
        self.report.runs += 1;
        self.scan_rx_low_pri = false;
        self.set_coex_binding();
        self.update_state_map();
        self.freerun_chk = self.check_freerun();

        let scanning = self.scan || self.transacting;
        if self.wl_only {
            self.action(Action::WlOnly, true, BTC_ANT_WONLY, BTC_CXP_OFF_BT);
        } else if self.rf_off || self.bt_only || self.lps != x::BTC_LPS_OFF {
            self.action_wl_off();
        } else if reason == Reason::NtfyInit {
            self.action(Action::WlInit, true, BTC_ANT_WINIT, BTC_CXP_OFF_BT);
        } else if !self.bt.enable {
            self.action(Action::BtOff, true, BTC_ANT_WONLY, BTC_CXP_OFF_BT);
        } else if self.bt.whql_test {
            self.action(Action::BtWhql, true, BTC_ANT_W2G, BTC_CXP_OFF_BT);
        } else if self.rfk_state != x::BTC_WRFK_STOP {
            self.action_wl_rfk();
        } else if scanning {
            self.action_wl_scan();
            self.scan_rx_low_pri = true;
        } else {
            let band = self.tdd_bind.rf_band;
            let v0 = if mode == BTC_WLINK_NOLINK {
                0
            } else if band == 1 << BTC_BT_B5G {
                5
            } else if band & (1 << BTC_BT_B5G) != 0 && band & (1 << BTC_BT_B2G) != 0 {
                4
            } else if band == 1 << BTC_BT_B2G || self.rf_band_map & 1 != 0 {
                if mode == BTC_WLINK_STA { 1 } else if mode == BTC_WLINK_DB_MCC && band != 1 { 4 } else { 9 }
            } else {
                5
            };
            match v0 {
                0 => self.action(Action::WlNc, false, BTC_ANT_W2G, BTC_CXP_OFF_BT),
                1 => {
                    if self.traffic_dl { self.scan_rx_low_pri = true; }
                    self.action_by_bt();
                }
                4 => { self.scan_rx_low_pri = true; self.action_wl_25g_mcc(); }
                5 => self.action(Action::Wl5g, false, BTC_ANT_FDD, BTC_CXP_OFF_EQ0),
                _ => {
                    let p = if self.shared_antenna() { BTC_CXP_OFFB_BWB0 } else { BTC_CXP_OFF_EQ0 };
                    self.action(Action::WlOther, false, BTC_ANT_W2G, p);
                }
            }
        }
        self.action_common();
    }

    /// An action that sets an antenna and a policy.
    fn action(&mut self, a: Action, force: bool, ant: u8, policy: u16) {
        self.report.last_action = Some(a);
        self.set_ant(force, ant);
        self.set_policy(policy);
        if a == Action::Freerun { self.freerun = true; }
    }

    fn action_wl_off(&mut self) {
        self.report.last_action = Some(Action::WlOff);
        if self.rf_off || self.bt_only {
            self.set_ant(false, BTC_ANT_WOFF);
        } else if self.lps == x::BTC_LPS_RF_ON || self.bt.whql_test {
            self.set_ant(true, BTC_ANT_PTA);
        }
        let p = if self.out_of_band { BTC_CXP_OFF_EQ0 } else if self.bt.whql_test { BTC_CXP_OFFB_BWB4 } else { BTC_CXP_OFF_BT };
        self.set_policy(p);
    }

    fn action_wl_rfk(&mut self) {
        if self.rfk_state != x::BTC_WRFK_START { return; }
        self.report.last_action = Some(Action::WlRfk);
        self.tdma_instant_excute = true;
        if self.shared_antenna() {
            self.set_ant(true, BTC_ANT_WRFK2);
            self.set_policy(BTC_CXP_OFF_WL2);
        } else {
            self.set_ant(true, BTC_ANT_WRFK);
            self.set_policy(BTC_CXP_OFF_WL);
        }
    }

    fn action_wl_scan(&mut self) {
        if self.state_map != BTC_WLINKING && self.fw_scan_ctrl {
            self.action_wl_25g_mcc();
        } else if self.scan_band != Band::G2 as u8 {
            self.action(Action::Wl5g, false, BTC_ANT_FDD, BTC_CXP_OFF_EQ0);
        } else {
            self.action_by_bt();
        }
    }

    fn action_wl_25g_mcc(&mut self) {
        let p = if self.shared_antenna() {
            if self.scan || self.transacting {
                BTC_CXP_OFFE_2GBWMIXB
            } else if !self.bt.connect {
                BTC_CXP_OFFE_2GISOB
            } else {
                BTC_CXP_OFFE_2GBWISOB
            }
        } else {
            BTC_CXP_OFF_EQ0
        };
        self.e2g_slot_limit = BTC_E2G_LIMIT_DEF;
        self.action(Action::Wl25gMcc, false, BTC_ANT_W25G, p);
    }

    fn action_by_bt(&mut self) {
        if self.freerun_chk {
            self.action(Action::Freerun, true, BTC_ANT_FREERUN, BTC_CXP_OFF_BT);
            return;
        }
        if self.bt.hfp || self.bt.hid || self.bt.a2dp || self.bt.pan {
            self.report.bt_profile_unhandled += 1;
            self.report.last_action = Some(Action::BtProfile);
            return;
        }
        // _action_bt_idle.
        let p = if self.shared_antenna() {
            match self.state_map {
                BTC_WBUSY_BNOSCAN | BTC_WSCAN_BNOSCAN => {
                    if self.bt.connect { BTC_CXP_FIX_TD4010 }
                    else if self.traffic_dl { BTC_CXP_FIX_TD4010ISO_DL }
                    else { BTC_CXP_FIX_TD4010ISO_UL }
                }
                BTC_WBUSY_BSCAN => BTC_CXP_PFIX_TD5050,
                BTC_WSCAN_BSCAN => BTC_CXP_FIX_TD5050,
                BTC_WLINKING => BTC_CXP_FIX_TD7010,
                _ => BTC_CXP_OFF_BWB1,
            }
        } else {
            BTC_CXP_OFF_EQ0
        };
        self.action(Action::BtIdle, false, BTC_ANT_W2G, p);
    }

    /// _check_freerun.
    fn check_freerun(&mut self) -> bool {
        if self.shared_antenna() {
            self.trx_para_level = 0;
            return false;
        }
        // role_info.connect_cnt and the HID pair count stay 0 (never set,
        // no HID descriptor here), so they never reach their limits
        // (BTC_TDMA_WLROLE_MAX, BTC_TDMA_BTHID_MAX).
        if self.bt.link_cnt == 0 || self.ant_iso as u32 >= x::BTC_FREERUN_ANTISO_MIN || !self.busy {
            self.trx_para_level = 5;
            return true;
        }
        // WL busy next to a BT link: the WL RSSI level and the BT RSSI stay
        // 0 in this slice, so every branch left ends at level 0.
        self.trx_para_level = 0;
        false
    }

    /// _update_btc_state_map.
    fn update_state_map(&mut self) {
        self.state_map = if self.transacting {
            BTC_WLINKING
        } else if self.scan {
            if self.bt.inq_pag { BTC_WSCAN_BSCAN } else { BTC_WSCAN_BNOSCAN }
        } else if self.busy {
            if self.bt.inq_pag { BTC_WBUSY_BSCAN } else { BTC_WBUSY_BNOSCAN }
        } else {
            BTC_WIDLE
        };
    }

    /// _set_coex_binding with _set_bind_info, for one PHY and BT 1: every
    /// RF path / BT pair interacts (`init`), so the TDD map is the band
    /// overlap and the FDD map is empty.
    fn set_coex_binding(&mut self) {
        let mut wl_band = 0u8;
        if self.rf_band_map & 1 << Band::G2 as u8 != 0 { wl_band |= 1 << BTC_BT_B2G; }
        if self.rf_band_map & (1 << Band::G5 as u8 | 1 << Band::G6 as u8) != 0 { wl_band |= 1 << BTC_BT_B5G; }
        if !self.bt.enable { self.bt.link_weight = [0; 2]; }
        let fit = wl_band & self.bt.rf_band_map;
        self.tdd_bind = self.bind(fit, 30);
        self.fdd_bind = self.bind(0, 5);
        self.out_of_band = self.tdd_bind.rf_band == 0 && self.fdd_bind.rf_band == 0;
        self.fdd_en = self.fdd_bind.rf_band != 0;
        self.tdd_en = self.tdd_bind.rf_band != 0;
        // _set_bttrx_en: nothing on this chip.
    }

    fn bind(&self, map: u8, thres: u8) -> Bind {
        let mut b2g = 0u8;
        let mut b5g = 0u8;
        if map & 1 << BTC_BT_B2G != 0 { b2g += self.bt.link_weight[BTC_BT_B2G]; }
        if map & 1 << BTC_BT_B5G != 0 { b5g += self.bt.link_weight[BTC_BT_B5G]; }
        if self.rfk_state != x::BTC_WRFK_STOP {
            if self.rfk_band == Band::G2 as u8 {
                if self.bt.rf_band_map & 1 << Band::G2 as u8 != 0 { b2g = thres; }
            } else if self.bt.rf_band_map & 1 << Band::G5 as u8 != 0 {
                b5g = thres;
            }
        }
        let rf_band = if b2g == 0 && b5g == 0 { 0 } else if b5g > b2g { 1 << BTC_BT_B5G } else { 1 << BTC_BT_B2G };
        let mut bd = Bind { rf_band, ..Bind::default() };
        if map & rf_band != 0 {
            bd.wl_hwb_sel |= 1;
            bd.bt_sel |= 1;
        }
        bd.wl_hwb_sel = 1;
        bd.wl_link_mode = self.link_mode;
        bd
    }

    /// _update_wl_info (no MLO) for this role's link.
    fn update_wl_info(&mut self, l: &LinkInfo, connected: bool) {
        let rid = l.port as usize;
        let r = &mut self.rlink[rid];
        r.role = l.role;
        r.active = true;
        r.pid = l.port;
        r.mac_id = l.mac_id;
        r.phy = l.phy;
        r.rf_band = l.band;
        r.ch = l.ch;
        r.bw = l.bw;
        r.noa = l.noa;
        r.noa_dur = l.noa_duration / 1000;
        r.client_cnt = l.client_cnt;
        r.mode = l.mode;
        r.connected = connected;
        let mut role_map = 0u32;
        let mut bg = false;
        for r in self.rlink.iter().filter(|r| r.active && r.connected) {
            role_map |= 1 << r.role;
            if r.mode & (1 << BTC_WL_MODE_11B | 1 << BTC_WL_MODE_11G) != 0 { bg = true; }
        }
        let ori = self.link_mode;
        self.bg_mode = bg;
        self.role_map = role_map;
        // _update_wl_non_mlo_info.
        self.rf_band_map = 0;
        let (mut cnt, mut b2g, mut b5g, mut first_role) = (0, false, false, 0u8);
        let mut chs = [(0u8, 0u8); 2];
        for r in self.rlink.iter().filter(|r| r.active && r.connected) {
            if cnt < 2 { chs[cnt] = (r.rf_band, r.ch); }
            if cnt == 0 { first_role = r.role; }
            cnt += 1;
            if r.rf_band != Band::G2 as u8 { b5g = true; } else { b2g = true; }
            self.rf_band_map |= 1 << r.rf_band;
        }
        let role_mode = |role: u8| match role {
            RTW89_WIFI_ROLE_P2P_GO => BTC_WLINK_GO,
            RTW89_WIFI_ROLE_P2P_CLIENT => BTC_WLINK_GC,
            RTW89_WIFI_ROLE_AP => BTC_WLINK_AP,
            _ => BTC_WLINK_STA,
        };
        self.link_mode = if cnt == 0 {
            BTC_WLINK_NOLINK
        } else if !b2g && b5g {
            role_mode(first_role)
        } else if b2g && b5g {
            BTC_WLINK_DB_MCC
        } else if cnt >= 2 {
            if chs[0] == chs[1] { BTC_WLINK_SCC } else { BTC_WLINK_SB_MCC }
        } else {
            role_mode(first_role)
        };
        // _modify_role_link_mode: a station alone keeps its mode; mrole for
        // SCC / MCC.
        self.mrole_type = if matches!(self.link_mode, BTC_WLINK_SCC | BTC_WLINK_SB_MCC | BTC_WLINK_DB_MCC) {
            if self.role_map & (1 << RTW89_WIFI_ROLE_P2P_GO | 1 << RTW89_WIFI_ROLE_AP) != 0 { 2 }
            else if self.role_map & 1 << RTW89_WIFI_ROLE_P2P_CLIENT != 0 { 4 }
            else { 1 }
        } else {
            0
        };
        if self.link_mode != ori {
            self.link_mode_chg = true;
            self.wl_link_mode_chg = true;
        }
    }

    // ---- antenna ----

    /// _set_ant for both PHYs.
    fn set_ant(&mut self, mut force: bool, ty: u8) {
        if matches!(self.run_reason, Some(Reason::NtfyPoweroff | Reason::NtfyRadioState)) { force = true; }
        if self.link_mode != BTC_WLINK_DB_MCC && self.wl_btg_rx == 2 { force = true; }
        let path = (x::BTC_PHY_ALL << 8) + ty as u32;
        if !force && path == self.set_ant_path { return; }
        if self.run_reason != Some(Reason::NtfyWlRfk) && self.rfk_state != x::BTC_WRFK_STOP { return; }
        self.set_ant_path = path;
        let by_wl = match ty {
            BTC_ANT_WINIT => {
                if self.bt.enable && self.bt.run_patch_code { self.set_gnt(GNT_SW_LO, GNT_SW_HI); }
                else { self.set_gnt(GNT_SW_HI, GNT_SW_LO); }
                true
            }
            BTC_ANT_WONLY => { self.set_gnt(GNT_SW_HI, GNT_SW_LO); true }
            BTC_ANT_WOFF => { self.set_gnt(GNT_SW_LO, GNT_SW_HI); false }
            BTC_ANT_FDD => { self.set_gnt(GNT_SW_HI, GNT_HW); true }
            BTC_ANT_FREERUN => { self.set_gnt(GNT_SW_HI, GNT_SW_HI); true }
            BTC_ANT_WRFK | BTC_ANT_WRFK2 => { self.set_gnt(GNT_SW_HI, GNT_SW_LO); true }
            // PTA and the rest (W2G, W25G): hardware for both.
            _ => { self.set_gnt(GNT_HW, GNT_HW); true }
        };
        // rtw8852c cfg_ctrl_path (rtw89_mac_cfg_ctrl_path_v1).
        if !by_wl {
            let g = Gnt { wl_sw_en: true, wl: false, bt_sw_en: true, bt: true };
            self.act(Act::MacWrite(x::R_AX_GNT_SW_CTRL, gnt_word(&[g, g])));
        }
        // _set_bt_plut(BTC_PHY_ALL, GNT_WL, GNT_WL): band 0 only (no DBCC).
        let plt = x::B_AX_TX_PLT_GNT_WL | x::B_AX_RX_PLT_GNT_WL | x::B_AX_PLT_EN;
        self.act(Act::CmacGuard(1));
        self.act(Act::Mac16(x::R_AX_BT_PLT, u16::MAX, plt as u16));
    }

    /// _set_gnt(BTC_PHY_ALL, wl, bt, ..) and rtw89_mac_cfg_gnt_v1 (the
    /// WLAN_ACT part stays off: no WLAN_ACT_MUX on this chip).
    fn set_gnt(&mut self, wl: u8, bt: u8) {
        for g in self.gnt.iter_mut() {
            g.wl_sw_en = wl != GNT_HW;
            g.wl = wl == GNT_SW_HI;
            g.bt_sw_en = bt != GNT_HW;
            g.bt = bt == GNT_SW_HI;
        }
        let w = gnt_word(&self.gnt);
        self.act(Act::MacWrite(x::R_AX_GNT_SW_CTRL, w));
    }

    // ---- policy ----

    /// _set_policy: rtw89_btc_set_policy_v1, then _fw_set_policy.
    fn set_policy(&mut self, policy: u16) {
        self.report.last_policy = Some(policy);
        if !self.policy_v1(policy) {
            self.report.policy_unhandled += 1;
            return;
        }
        self.fw_set_policy();
    }

    fn slot_set(&mut self, sid: usize, dur: u16, tbl: u32, ty: u16) { self.slot[sid] = Slot { dur, cxtype: ty, cxtbl: tbl }; }
    fn slot_def(&mut self, sid: usize) { self.slot[sid] = S_DEF[sid]; }

    /// rtw89_btc_set_policy_v1 for the policies of this slice; false for
    /// another one.
    fn policy_v1(&mut self, policy: u16) -> bool {
        if self.lps != x::BTC_LPS_OFF {
            self.slot_def(CXST_E2G);
            self.slot_def(CXST_E5G);
            self.slot_def(CXST_EBT);
        }
        let ty = (policy >> 8) as u8;
        // No HID / A2DP / HFP descriptors in this slice (no 218 HID, no
        // leak AP: dm->leak_ap stays 0).
        // The 4-way flag is never set either: cxtbl[8] for WL.
        let (mut tbl_w1, tbl_b1) = if self.shared_antenna() {
            (CXTBL[8], CXTBL[2])
        } else {
            let w1 = if self.bg_mode { CXTBL[8] } else if self.traffic_ul && self.bt.hid { CXTBL[19] } else { CXTBL[16] };
            (w1, CXTBL[17])
        };
        let tdma_on;
        match ty {
            BTC_CXP_OFF => {
                tdma_on = false;
                self.tdma = TD_OFF;
                self.slot_def(CXST_OFF);
                match policy {
                    BTC_CXP_OFF_BT => self.slot[CXST_OFF].cxtbl = CXTBL[2],
                    BTC_CXP_OFF_WL => self.slot[CXST_OFF].cxtbl = CXTBL[1],
                    BTC_CXP_OFF_WL2 => { self.slot[CXST_OFF].cxtbl = CXTBL[1]; self.slot[CXST_OFF].cxtype = SLOT_ISO; }
                    BTC_CXP_OFF_EQ0 => { self.slot[CXST_OFF].cxtbl = CXTBL[0]; self.slot[CXST_OFF].cxtype = SLOT_ISO; }
                    BTC_CXP_OFF_EQ1 => self.slot[CXST_OFF].cxtbl = CXTBL[16],
                    BTC_CXP_OFF_EQ2 => self.slot[CXST_OFF].cxtbl = CXTBL[0],
                    BTC_CXP_OFF_EQ3 => self.slot[CXST_OFF].cxtbl = CXTBL[24],
                    BTC_CXP_OFF_EQ4 => self.slot[CXST_OFF].cxtbl = CXTBL[26],
                    BTC_CXP_OFF_EQ5 => self.slot[CXST_OFF].cxtbl = CXTBL[27],
                    BTC_CXP_OFF_BWB0 => self.slot[CXST_OFF].cxtbl = CXTBL[5],
                    BTC_CXP_OFF_BWB1 => self.slot[CXST_OFF].cxtbl = CXTBL[8],
                    BTC_CXP_OFF_BWB2 => self.slot[CXST_OFF].cxtbl = CXTBL[7],
                    BTC_CXP_OFF_BWB3 => self.slot[CXST_OFF].cxtbl = CXTBL[6],
                    _ => {}
                }
            }
            BTC_CXP_OFFB => {
                tdma_on = false;
                self.tdma = TD_OFF_B2;
                self.slot_def(CXST_OFF);
                self.slot_set(CXST_B2, 10, CXTBL[1], SLOT_ISO);
                match policy {
                    BTC_CXP_OFFB_BWB0 => self.slot[CXST_OFF].cxtbl = CXTBL[5],
                    BTC_CXP_OFFB_BWB1 => self.slot[CXST_OFF].cxtbl = CXTBL[8],
                    BTC_CXP_OFFB_BWB2 => self.slot[CXST_OFF].cxtbl = CXTBL[7],
                    BTC_CXP_OFFB_BWB3 => self.slot[CXST_OFF].cxtbl = CXTBL[6],
                    BTC_CXP_OFFB_BWB4 => self.slot[CXST_OFF].cxtbl = CXTBL[2],
                    _ => {}
                }
            }
            BTC_CXP_OFFE => {
                tdma_on = true;
                self.tdma = TD_OFF_EXT;
                if self.bt.hid || self.bt.hfp { tbl_w1 = CXTBL[16]; }
                // eslot_ctrl.en stays 0: dur_1 = 0.
                let dur_1 = 0;
                let dur_2 = self.e2g_slot_limit;
                match policy {
                    BTC_CXP_OFFE_2GBWISOB => {
                        self.slot_set(CXST_E2G, dur_1, tbl_w1, SLOT_ISO);
                        self.slot_def(CXST_EBT);
                        self.slot[CXST_EBT].dur = dur_2;
                    }
                    BTC_CXP_OFFE_2GISOB => {
                        self.slot_set(CXST_E2G, dur_1, CXTBL[1], SLOT_ISO);
                        self.slot_def(CXST_EBT);
                        self.slot[CXST_EBT].dur = dur_2;
                    }
                    BTC_CXP_OFFE_DEF => {
                        self.slot_def(CXST_E2G);
                        self.slot_def(CXST_E5G);
                        self.slot_def(CXST_EBT);
                        self.slot_def(CXST_ENULL);
                        self.slot[CXST_EBT].dur = dur_2;
                    }
                    BTC_CXP_OFFE_DEF2 => {
                        self.slot_set(CXST_E2G, 20, CXTBL[1], SLOT_ISO);
                        self.slot_def(CXST_E5G);
                        self.slot_def(CXST_EBT);
                        self.slot_def(CXST_ENULL);
                        self.slot[CXST_EBT].dur = dur_2;
                    }
                    BTC_CXP_OFFE_2GBWMIXB => {
                        let t = if self.bt.a2dp { CXTBL[2] } else { tbl_w1 };
                        self.slot_set(CXST_E2G, dur_1, t, SLOT_MIX);
                        self.slot[CXST_EBT] = Slot { dur: 40, ..S_DEF[CXST_EBT] };
                        self.slot[CXST_EBT].dur = dur_2;
                    }
                    BTC_CXP_OFFE_WL => {
                        self.slot_set(CXST_E2G, dur_1, CXTBL[1], SLOT_MIX);
                        self.slot_set(CXST_EBT, dur_1, CXTBL[1], SLOT_MIX);
                    }
                    _ => {}
                }
                self.slot_def(CXST_E5G);
                self.slot_def(CXST_OFF);
            }
            BTC_CXP_FIX => {
                tdma_on = true;
                self.tdma = TD_FIX;
                let (w, b) = match policy {
                    BTC_CXP_FIX_TD3030 => ((30, tbl_w1, SLOT_ISO), (30, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD5050 => ((50, tbl_w1, SLOT_ISO), (50, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD2030 => ((20, tbl_w1, SLOT_ISO), (30, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD4010 => ((40, tbl_w1, SLOT_ISO), (10, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD4010ISO => ((40, CXTBL[1], SLOT_ISO), (10, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD4010ISO_DL => ((40, CXTBL[25], SLOT_ISO), (10, CXTBL[25], SLOT_ISO)),
                    BTC_CXP_FIX_TD4010ISO_UL => ((40, CXTBL[20], SLOT_ISO), (10, CXTBL[25], SLOT_MIX)),
                    BTC_CXP_FIX_TD7010 => ((70, tbl_w1, SLOT_ISO), (10, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD2060 => ((20, tbl_w1, SLOT_ISO), (60, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD3060 => ((30, tbl_w1, SLOT_ISO), (60, tbl_b1, SLOT_MIX)),
                    BTC_CXP_FIX_TD2080 => ((20, tbl_w1, SLOT_ISO), (80, tbl_b1, SLOT_MIX)),
                    // dm->slot_dur[] is never set: 0.
                    BTC_CXP_FIX_TDW1B1 => ((0, tbl_w1, SLOT_ISO), (0, tbl_b1, SLOT_MIX)),
                    _ => return false,
                };
                self.slot_set(CXST_W1, w.0, w.1, w.2);
                self.slot_set(CXST_B1, b.0, b.1, b.2);
            }
            BTC_CXP_PFIX => {
                tdma_on = true;
                self.tdma = TD_PFIX;
                let d = match policy {
                    BTC_CXP_PFIX_TD3030 => 30,
                    BTC_CXP_PFIX_TD5050 => 50,
                    _ => return false,
                };
                self.slot_set(CXST_W1, d, tbl_w1, SLOT_ISO);
                self.slot_set(CXST_B1, d, tbl_b1, SLOT_MIX);
            }
            _ => return false,
        }
        if self.tdma_instant_excute || self.lps_ctrl_change {
            self.tdma[7] |= 1;
            self.policy_force = true;
        }
        self.set_tdma_bind(tdma_on);
        true
    }

    /// _set_tdma_bind.
    fn set_tdma_bind(&mut self, tdma_on: bool) {
        let bind = if self.tdd_en { self.tdd_bind } else { self.fdd_bind };
        self.write_scbd(x::BTC_WSCB_TDMA, tdma_on);
        let mut b = ((bind.bt_sel & 0xf) << 4) + (bind.wl_hwb_sel & 0x3);
        if self.tdd_en { b |= 1 << 2; }
        if self.fdd_en { b |= 1 << 3; }
        self.tdma[3] = b;
    }

    /// The policy payload _append_tdma and _append_slot_v7 build.
    pub fn policy_payload(&self, out: &mut [u8; 3 + 8 + 3 + 9 * CXST_MAX]) -> usize {
        let mut n = 0;
        if self.policy_force || self.tdma != self.tdma_now {
            out[..3].copy_from_slice(&[0, 4, 8]);
            out[3..11].copy_from_slice(&self.tdma);
            n = 11;
        }
        let mut first = true;
        for i in 0..CXST_MAX {
            if !self.policy_force && self.slot[i] == self.slot_now[i] { continue; }
            if first {
                out[n..n + 3].copy_from_slice(&[1, 2, 9]);
                n += 3;
                first = false;
            }
            out[n] = i as u8;
            out[n + 1..n + 9].copy_from_slice(&slot_bytes(&self.slot[i]));
            n += 9;
        }
        n
    }

    /// _fw_set_policy.
    fn fw_set_policy(&mut self) {
        let mut buf = [0u8; 3 + 8 + 3 + 9 * CXST_MAX];
        let n = self.policy_payload(&mut buf);
        if n == 0 { return; }
        let rx = self.tdma[1] as u32;
        self.btc_ctrl_lps = if rx == x::CXFLC_NULLP || rx == x::CXFLC_QOSNULL { true } else { self.lps_ctrl_scbd };
        if self.btc_ctrl_lps {
            self.report.leave_lps += 1;
            self.push(Item::LeaveLps);
        }
        if self.fw_cmd(SET_CX_POLICY, &buf[..n]) {
            self.tdma_now = self.tdma;
            self.slot_now = self.slot;
        }
        self.policy_force = false;
    }

    // ---- the common part ----

    fn action_common(&mut self) {
        self.set_btg_ctrl();
        self.set_wl_preagc_ctrl();
        self.set_bt_afh_info();
        self.set_bt_rx_agc();
        self.set_rf_trx_para();
        // _set_bt_rx_scan_pri.
        self.write_scbd(x::BTC_WSCB_RXSCAN_PRI, self.scan_rx_low_pri);
        self.set_fw_report_map();
        if matches!(self.run_reason, Some(Reason::NtfyInit | Reason::NtfyRadioState | Reason::NtfyPoweroff)) {
            self.drv_role();
        }
        // _sned_h2c_w2bscbd(BT 1); BT 2 does not exist on this chip.
        if self.wl_scbd_chg {
            let v = self.wl_scbd;
            self.push(Item::Sb(v));
            self.act(Act::Sleep(SB_SLEEP_US));
            self.wl_scbd_chg = false;
        }
        self.tdma_instant_excute = false;
        self.lps_ctrl_change = false;
        self.link_mode_chg = false;
    }

    /// _set_btg_ctrl.
    fn set_btg_ctrl(&mut self) {
        let is_btg = if self.shared_antenna() && self.bt.run_patch_code && self.bt.enable && self.rf_band_map & 1 != 0 {
            1
        } else {
            0
        };
        // link_mode DB_MCC asks the firmware to do it (2): not reachable
        // with one station.
        let is_btg = if self.shared_antenna() && self.link_mode == BTC_WLINK_DB_MCC { 2 } else { is_btg };
        if is_btg == self.wl_btg_rx { return; }
        self.wl_btg_rx = is_btg;
        if is_btg > 1 { return; }
        self.ctrl_btg_bt_rx(is_btg == 1);
    }

    /// _set_wl_preagc_ctrl: `wl_pre_agc_rb` stays BTC_PREAGC_NOTFOUND (the
    /// S0 register is not monitored), so in the normal mode the write runs
    /// on every pass.
    fn set_wl_preagc_ctrl(&mut self) {
        let is_preagc = if !(self.bt.run_patch_code && self.bt.enable) || self.out_of_band
            || self.tdd_bind.rf_band == 1 << BTC_BT_B5G || self.link_mode == BTC_WLINK_NOLINK || self.bt.link_cnt == 0
            || (self.tdma_now[0] != x::CXTDMA_OFF as u8 && !self.bt.hfp && !self.bt.hid)
            || self.shared_antenna()
        {
            0
        } else {
            1
        };
        let is_preagc = if self.link_mode == BTC_WLINK_DB_MCC { 2 } else { is_preagc };
        if self.coex_mode == Mode::Normal || is_preagc != self.wl_pre_agc {
            self.wl_pre_agc = is_preagc;
            if is_preagc > 1 { return; }
            self.ctrl_nbtg_bt_tx(is_preagc == 1);
        }
    }

    /// _set_bt_afh_info (2.4 GHz only: no BT 6 GHz on this chip).
    fn set_bt_afh_info(&mut self) {
        if self.rf_off || self.scan || self.transacting { return; }
        let mut afh = [Afh::default(); 3];
        if self.tdd_bind.wl_hwb_sel & 1 != 0 || self.fdd_bind.wl_hwb_sel & 1 != 0 {
            for r in self.rlink.iter() {
                if !r.connected || !r.active || r.rf_band >= 3 { continue; }
                let a = &mut afh[r.rf_band as usize];
                if a.en != 0 && !matches!(r.role, RTW89_WIFI_ROLE_AP | RTW89_WIFI_ROLE_P2P_GO | RTW89_WIFI_ROLE_P2P_CLIENT) {
                    continue;
                }
                *a = Afh { en: 1, ch: r.ch, bw: self.guard_bw(r.bw), band: r.rf_band };
            }
        }
        let a = afh[0];
        if a == self.afh_last && !self.bt.link_cnt_chg && !self.wl_link_mode_chg { return; }
        self.afh_last = a;
        if self.bt.enable { self.fw_cmd(SET_BT_WL_CH_INFO, &[a.en, a.ch, a.bw]); }
    }

    /// _get_wl_guard_bw.
    fn guard_bw(&self, bw: u8) -> u8 {
        let g = AFH_GUARD_CH * 2;
        match bw {
            0 => if self.freerun { 48 } else { 20 + g },
            1 => 40 + g,
            2 => 80 + g,
            3 | 5 => 160 + g,
            // u8 in Linux too: 320 wraps.
            4 => (320u16 + g as u16) as u8,
            _ => 0,
        }
    }

    /// _set_bt_rx_agc.
    fn set_bt_rx_agc(&mut self) {
        let hi = self.link_mode != BTC_WLINK_NOLINK && self.wl_btg_rx != 0;
        if hi == self.bt.hi_lna_rx { return; }
        self.write_scbd(x::BTC_WSCB_BT_HILNA, hi);
    }

    /// _set_rf_trx_para (fcxtrx 107, the v0 tables).
    fn set_rf_trx_para(&mut self) {
        let bmode = self.tdd_bind.wl_link_mode;
        let rf_band = self.tdd_bind.rf_band;
        if bmode == BTC_WLINK_NOLINK { return; }
        let mode_5g = rf_band == 1 << BTC_BT_B5G;
        let mode_2g_sta = rf_band == 1 << BTC_BT_B2G && bmode == BTC_WLINK_STA;
        if self.shared_antenna() {
            self.trx_para_level = if (self.wl_btg_rx != 0 && self.bt.link_cnt != 0) || self.bt_only { 1 } else { 0 };
        } else {
            // The 6 / 7 levels need RSSI levels this slice does not track.
            self.trx_para_level = 5;
            let _ = mode_2g_sta;
        }
        let lv = self.trx_para_level as usize;
        let para = if self.traffic_ul { RF_PARA_ULINK[lv] } else { RF_PARA_DLINK[lv] };
        self.set_wl_tx_power(para.0);
        self.set_wl_rx_gain(para.1);
        self.set_bt_tx_power(para.2);
        self.set_bt_rx_gain(rf_band, para.3);
        let stb = !(!self.bt.enable || self.wl_only || self.rf_off || self.lps == x::BTC_LPS_RF_OFF || mode_5g);
        if stb != self.wl_stb_chg {
            self.wl_stb_chg = stb;
            self.wl_s1_standby(stb);
        }
    }

    /// _set_wl_tx_power (PHY 0; fcxtrx 107: the TXPWR driver info).
    fn set_wl_tx_power(&mut self, level: u32) {
        if self.wl_tx_power == level { return; }
        self.wl_tx_power = level;
        self.drv_txpwr();
    }

    /// _set_wl_rx_gain (PHY 0).
    fn set_wl_rx_gain(&mut self, level: u32) {
        if self.wl_rx_gain == level { return; }
        self.wl_rx_gain = level;
        self.chip_wl_rx_gain(level);
    }

    /// _set_bt_tx_power: `rf_para.tx_pwr_freerun` is never set (0), and
    /// every table level is 0, so nothing is ever sent.
    fn set_bt_tx_power(&mut self, level: u8) {
        if self.bt.info_update == 0 || level == 0 { return; }
        let _ = x::SET_RF_PARA_AX_LEN;
    }

    /// _set_bt_rx_gain (forced).
    fn set_bt_rx_gain(&mut self, rf_band: u8, level: u8) {
        if self.bt.info_update == 0 || rf_band == 0 { return; }
        // rf_para.rx_gain_freerun is never set (0).
        if level == 0 || level > BTC_BT_RX_NORMAL_LVL { return; }
        let bit = if rf_band == 1 << Band::G2 as u8 { x::BTC_WSCB_RXGAIN } else { x::BTC_WSCB_RXGAIN_56G };
        // buf[0] = level, buf[1] = rf_band; SET_RF_PARA_AX_LEN bytes go out.
        self.fw_cmd(SET_BT_LNA_CONSTRAIN, &[level][..x::SET_RF_PARA_AX_LEN as usize]);
        self.write_scbd(bit, level != BTC_BT_RX_NORMAL_LVL);
    }

    /// _set_fw_report_map (frptmap 3).
    fn set_fw_report_map(&mut self) {
        if self.rf_off || self.lps != x::BTC_LPS_OFF {
            self.fw_en_rpt(0);
            return;
        }
        let mut map = self.rpt_en_map | 0x7;
        if self.bt.run_patch_code && self.bt.enable { map |= 1 << 4; } else { map &= !(1 << 4); }
        // The BT firmware version comes from a report this slice does not
        // parse: it stays unknown.
        if self.bt.enable { map |= 1 << 3; } else { map &= !(1 << 3); }
        if self.bt.link_cnt != 0 { map |= 1 << 6 | 1 << 7; } else { map &= !(1 << 6 | 1 << 7); }
        // A2DP play latency is only set by BT device-info tracking: clear.
        map &= !(1 << 5);
        self.fw_en_rpt(map);
    }
}

/// rtw89_mac_cfg_gnt_v1's word for bands 0 and 1.
fn gnt_word(g: &[Gnt; 2]) -> u32 {
    let mut v = 0;
    let bt_val = x::B_AX_GNT_BT_RX_VAL | x::B_AX_GNT_BT_TX_VAL;
    let bt_sw = x::B_AX_GNT_BT_RX_SWCTRL | x::B_AX_GNT_BT_TX_SWCTRL | x::B_AX_WL_ACT_SWCTRL;
    let wl_val = x::B_AX_GNT_WL_RX_VAL | x::B_AX_GNT_WL_TX_VAL | x::B_AX_GNT_WL_BB_VAL;
    let wl_sw = x::B_AX_GNT_WL_RX_SWCTRL | x::B_AX_GNT_WL_TX_SWCTRL | x::B_AX_GNT_WL_BB_SWCTRL;
    let rfc = [
        (x::B_AX_GNT_BT_RFC_S0_VAL, x::B_AX_GNT_BT_RFC_S0_SWCTRL, x::B_AX_GNT_WL_RFC_S0_VAL, x::B_AX_GNT_WL_RFC_S0_SWCTRL),
        (x::B_AX_GNT_BT_RFC_S1_VAL, x::B_AX_GNT_BT_RFC_S1_SWCTRL, x::B_AX_GNT_WL_RFC_S1_VAL, x::B_AX_GNT_WL_RFC_S1_SWCTRL),
    ];
    for (b, r) in g.iter().zip(rfc) {
        if b.bt { v |= r.0 | bt_val; }
        if b.bt_sw_en { v |= r.1 | bt_sw; }
        if b.wl { v |= r.2 | wl_val; }
        if b.wl_sw_en { v |= r.3 | wl_sw; }
    }
    v
}

/// The bytes of one v7 slot: dur le16, cxtype le16, cxtbl le32.
fn slot_bytes(s: &Slot) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..2].copy_from_slice(&s.dur.to_le_bytes());
    b[2..4].copy_from_slice(&s.cxtype.to_le_bytes());
    b[4..].copy_from_slice(&s.cxtbl.to_le_bytes());
    b
}
