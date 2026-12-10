// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of BT coexistence (`coex`): the PTA / grant registers of the
//! MAC, the BB and RF registers the 8852C coex ops write, the scoreboard
//! word, and the coex host-command and event numbers that Linux gives an
//! explicit value. Every name is the exact Linux rtw89 name (reg.h, core.h,
//! fw.h, coex.h, coex.c at 007722b8211f), so `scripts/check_rtw_dm_regs.py`
//! compares each value with the pinned sources. Enum members Linux numbers
//! implicitly (policy, slot and TDMA indexes, reasons) are in `coex` with
//! their Linux names in the doc comments.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }

// reg.h: PTA setup (rtw89_mac_coex_init_v1, rtw8852c_btc_init_cfg).
pub const R_AX_BTC_CFG: u32 = 0xDA00;
pub const B_AX_BTC_EN: u32 = bit(31);
pub const B_AX_BTG_LNA1_GAIN_SEL: u32 = bit(16);
pub const B_AX_BTC_MODE_MASK: u32 = genmask(25, 24);
pub const R_AX_RTK_MODE_CFG_V1: u32 = 0xDA04;
pub const B_AX_SAMPLE_CLK_MASK: u32 = genmask(7, 0);
pub const R_AX_BT_CNT_CFG: u32 = 0xDA10;
pub const B_AX_BT_CNT_EN: u32 = bit(0);
pub const B_AX_BT_CNT_RST_V1: u32 = bit(1);
pub const R_BTC_COEX_WL_REQ: u32 = 0xDA24;
pub const B_BTC_RSP_ACK_HI: u32 = bit(10);
pub const B_BTC_TX_BCN_HI: u32 = bit(22);
pub const R_AX_BT_BREAK_TABLE: u32 = 0xDA44;
pub const R_AX_CCA_CFG_0: u32 = 0xC340;
pub const B_AX_BTCCA_EN: u32 = bit(5);
pub const B_AX_BTCCA_BRK_TXOP_EN: u32 = bit(9);
pub const MAC_AX_RTK_MODE: u32 = 0;
pub const MAC_AX_RTK_RATE: u32 = 5;
// coex.c: the PTA break table rtw8852c_btc_init_cfg writes.
pub const BTC_BREAK_PARAM: u32 = 0xf0ffffff;
// coex.c: limits of the decisions.
pub const BTC_E2G_LIMIT_DEF: u32 = 80;
pub const BTC_FREERUN_ANTISO_MIN: u32 = 30;
pub const BTC_TDMA_BTHID_MAX: u32 = 2;
pub const BTC_TDMA_WLROLE_MAX: u32 = 3;
pub const BTC_BT_RX_NORMAL_LVL: u32 = 7;
pub const RTW89_BTC_DEFAULT_ANISO: u32 = 10;

// reg.h: the grant word (rtw89_mac_cfg_gnt_v1).
pub const R_AX_GNT_SW_CTRL: u32 = 0xDA48;
pub const B_AX_WL_ACT_SWCTRL: u32 = bit(18);
pub const B_AX_GNT_BT_RX_VAL: u32 = bit(17);
pub const B_AX_GNT_BT_RX_SWCTRL: u32 = bit(16);
pub const B_AX_GNT_BT_TX_VAL: u32 = bit(15);
pub const B_AX_GNT_BT_TX_SWCTRL: u32 = bit(14);
pub const B_AX_GNT_WL_RX_VAL: u32 = bit(13);
pub const B_AX_GNT_WL_RX_SWCTRL: u32 = bit(12);
pub const B_AX_GNT_WL_TX_VAL: u32 = bit(11);
pub const B_AX_GNT_WL_TX_SWCTRL: u32 = bit(10);
pub const B_AX_GNT_BT_RFC_S1_VAL: u32 = bit(9);
pub const B_AX_GNT_BT_RFC_S1_SWCTRL: u32 = bit(8);
pub const B_AX_GNT_WL_RFC_S1_VAL: u32 = bit(7);
pub const B_AX_GNT_WL_RFC_S1_SWCTRL: u32 = bit(6);
pub const B_AX_GNT_BT_RFC_S0_VAL: u32 = bit(5);
pub const B_AX_GNT_BT_RFC_S0_SWCTRL: u32 = bit(4);
pub const B_AX_GNT_WL_RFC_S0_VAL: u32 = bit(3);
pub const B_AX_GNT_WL_RFC_S0_SWCTRL: u32 = bit(2);
pub const B_AX_GNT_WL_BB_VAL: u32 = bit(1);
pub const B_AX_GNT_WL_BB_SWCTRL: u32 = bit(0);

// reg.h: the BT polluted-packet table (rtw89_mac_cfg_plt_ax).
pub const R_AX_BT_PLT: u32 = 0xC67C;
pub const B_AX_PLT_EN: u32 = bit(8);
pub const B_AX_RX_PLT_GNT_WL: u32 = bit(4);
pub const B_AX_TX_PLT_GNT_WL: u32 = bit(0);

// reg.h: the WL -> BT half of the scoreboard (rtw89_mac_cfg_sb).
pub const B_AX_TOGGLE: u32 = bit(31);
pub const B_MAC_AX_SB_FW_MASK: u32 = genmask(30, 24);
pub const B_MAC_AX_SB_DRV_MASK: u32 = genmask(23, 0);
pub const B_MAC_AX_BTGS1_NOTIFY: u32 = bit(0);

// reg.h: what rtw8852c_ctrl_nbtg_bt_tx writes (the others it shares with
// rtw8852c_ctrl_btg_bt_rx are in `channel_regs` / `rfk_regs`).
pub const R_PATH0_FRC_FIR_TYPE_V1: u32 = 0x4C00;
pub const B_PATH0_FRC_FIR_TYPE_MSK_V1: u32 = genmask(1, 0);
pub const R_PATH1_FRC_FIR_TYPE_V1: u32 = 0x4CC4;
pub const B_PATH1_FRC_FIR_TYPE_MSK_V1: u32 = genmask(1, 0);
pub const R_PATH0_RXBB_V1: u32 = 0x4AD4;
pub const B_PATH0_RXBB_MSK_V1: u32 = genmask(31, 0);
pub const R_PATH1_RXBB_V1: u32 = 0x4AE0;
pub const B_PATH1_RXBB_MSK_V1: u32 = genmask(31, 0);
pub const R_PATH0_G_LNA6_OP1DB_V1: u32 = 0x4688;
pub const B_PATH0_G_LNA6_OP1DB_V1: u32 = genmask(31, 24);
pub const B_PATH0_G_TIA0_LNA6_OP1DB_V1: u32 = genmask(7, 0);
pub const R_PATH0_G_TIA1_LNA6_OP1DB_V1: u32 = 0x4694;
pub const B_PATH0_G_TIA1_LNA6_OP1DB_V1: u32 = genmask(15, 8);
pub const R_PATH1_G_TIA1_LNA6_OP1DB_V1: u32 = 0x4778;
pub const B_PATH1_G_TIA1_LNA6_OP1DB_V1: u32 = genmask(15, 8);
pub const R_PATH0_BT_BACKOFF_V1: u32 = 0x4AE4;
pub const B_PATH0_BT_BACKOFF_V1: u32 = genmask(23, 0);
pub const R_PATH1_BT_BACKOFF_V1: u32 = 0x4AEC;
pub const B_PATH1_BT_BACKOFF_V1: u32 = genmask(23, 0);
pub const R_P0_BACKOFF_IBADC_V1: u32 = 0x469C;
pub const B_P0_BACKOFF_IBADC_V1: u32 = genmask(31, 26);
pub const R_P1_BACKOFF_IBADC_V1: u32 = 0x49F0;
pub const B_P1_BACKOFF_IBADC_V1: u32 = genmask(31, 26);

// reg.h: RF registers of the coex ops (RR_LUTWE / RR_LUTWA / RR_LUTWD0 are
// in `channel_regs` / `rfk_regs`).
pub const RR_WLSEL: u32 = 0x02;
pub const RR_LUTWD1: u32 = 0x3e;

// core.h / coex.h / coex.c: values with an explicit number.
pub const RTW89_BTC_WL_DEF_TX_PWR: u32 = genmask(7, 0);
pub const BTC_H2C_MAXLEN: u32 = 2020;
pub const BTC_BT_SS_GROUP: u32 = 0x0;
pub const BTC_BT_TX_GROUP: u32 = 0x2;
pub const BTC_CXP_MASK: u32 = genmask(15, 8);
pub const BTC_RFK_PATH_MAP: u32 = genmask(3, 0);
pub const BTC_RFK_PHY_MAP: u32 = genmask(5, 4);
pub const BTC_RFK_BAND_MAP: u32 = genmask(7, 6);
pub const SET_RF_PARA_AX_LEN: u32 = 1;
pub const H2C_CAT_OUTSRC: u32 = 0x2;
pub const BTFC_SET: u32 = 0x10;
pub const BTFC_FW_EVENT: u32 = 0x12;
pub const SET_REPORT_EN: u32 = 0x0;
pub const BT_H2C_FUNC_BT2ND: u32 = 0x80;
pub const BT_C2H_FUNC_BT2ND: u32 = 0x80;
pub const BTF_EVNT_RPT: u32 = 0;
pub const BTF_EVNT_BT_INFO: u32 = 1;
pub const BTF_EVNT_BT_SCBD: u32 = 2;
pub const BTF_EVNT_BT_REG: u32 = 3;
pub const BTF_EVNT_CX_RUNINFO: u32 = 4;
pub const BTF_EVNT_BT_PSD: u32 = 5;
pub const BTF_EVNT_BT_DEV_INFO: u32 = 6;
pub const BTF_EVNT_BT_LEAUDIO_INFO: u32 = 7;
pub const BTC_LPS_OFF: u32 = 0;
pub const BTC_LPS_RF_OFF: u32 = 1;
pub const BTC_LPS_RF_ON: u32 = 2;
pub const BTC_WRFK_STOP: u32 = 0;
pub const BTC_WRFK_START: u32 = 1;
pub const BTC_WRFK_ONESHOT_START: u32 = 2;
pub const BTC_WRFKT_RXDCK: u32 = 5;
pub const BTC_ANT_SHARED: u32 = 0;
pub const BTC_PHY_0: u32 = bit(0);
pub const BTC_PHY_ALL: u32 = bit(0) | bit(1);
pub const BTC_PLT_GNT_WL: u32 = bit(3);
pub const RTW89_MAC_AX_PLT_GNT_WL: u32 = bit(3);

// coex.c: the WL -> BT scoreboard bits (enum btc_wl2bt_scoreboard).
pub const BTC_WSCB_ACTIVE: u32 = bit(0);
pub const BTC_WSCB_ON: u32 = bit(1);
pub const BTC_WSCB_SCAN: u32 = bit(2);
pub const BTC_WSCB_RXGAIN: u32 = bit(4);
pub const BTC_WSCB_WLBUSY: u32 = bit(7);
pub const BTC_WSCB_TDMA: u32 = bit(9);
pub const BTC_WSCB_WLRFK: u32 = bit(11);
pub const BTC_WSCB_RXSCAN_PRI: u32 = bit(12);
pub const BTC_WSCB_BT_HILNA: u32 = bit(13);
pub const BTC_WSCB_BTLOG: u32 = bit(14);
pub const BTC_WSCB_CTCODE: u32 = bit(15);
pub const BTC_WSCB_RXGAIN_56G: u32 = bit(16);
pub const BTC_WSCB_ALL: u32 = genmask(23, 0);

// coex.c: the BT -> WL scoreboard bits (enum btc_bt2wl_scoreboard).
pub const BTC_BSCB_ACT: u32 = bit(0);
pub const BTC_BSCB_ON: u32 = bit(1);
pub const BTC_BSCB_WHQL: u32 = bit(2);
pub const BTC_BSCB_BT_S1: u32 = bit(3);
pub const BTC_BSCB_A2DP_ACT: u32 = bit(4);
pub const BTC_BSCB_BT_LNAB0: u32 = bit(8);
pub const BTC_BSCB_BT_LNAB1: u32 = bit(10);
pub const BTC_BSCB_BT_HILNA: u32 = bit(13);
pub const BTC_BSCB_BT_CONNECT: u32 = bit(16);
pub const BTC_BSCB_HID_ACT: u32 = bit(23);
pub const BTC_BSCB_PAN_ACT: u32 = bit(28);
pub const BTC_BSCB_HFP_ACT: u32 = bit(29);
pub const BTC_BSCB_PATCH_CODE: u32 = bit(30);

// coex.c: TDMA types and flow control (enum btc_cxtdma, btc_cxflctrl).
pub const CXTDMA_OFF: u32 = 0x0;
pub const CXFLC_NULLP: u32 = 0x1;
pub const CXFLC_QOSNULL: u32 = 0x2;
