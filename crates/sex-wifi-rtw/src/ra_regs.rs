// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of rate adaptation (`ra`): the RA host command's fields, the
//! RA report event's fields, the rate masks and modes. Every name is the
//! exact Linux rtw89 name (fw.h, phy.h, core.h at 007722b8211f), so
//! `scripts/check_rtw_dm_regs.py` compares each value with the pinned
//! headers. Implicitly numbered enum members and the values of
//! include/linux/ieee80211*.h are in `ra` with a note instead.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }
const fn genmask_ull(h: u32, l: u32) -> u64 { (u64::MAX >> (63 - h)) & (u64::MAX << l) }

// fw.h: the command (H2C_CAT_OUTSRC / H2C_CL_OUTSRC_RA / MACIDCFG).
pub const H2C_CAT_OUTSRC: u32 = 0x2;
pub const H2C_CL_OUTSRC_RA: u32 = 0x1;
pub const H2C_FUNC_OUTSRC_RA_MACIDCFG: u32 = 0x0;

// fw.h: struct rtw89_h2c_ra (the 802.11ax format, version 0).
pub const RTW89_H2C_RA_W0_IS_DIS: u32 = bit(0);
pub const RTW89_H2C_RA_W0_MODE: u32 = genmask(5, 1);
pub const RTW89_H2C_RA_W0_BW_CAP: u32 = genmask(7, 6);
pub const RTW89_H2C_RA_W0_MACID: u32 = genmask(15, 8);
pub const RTW89_H2C_RA_W0_DCM: u32 = bit(16);
pub const RTW89_H2C_RA_W0_ER: u32 = bit(17);
pub const RTW89_H2C_RA_W0_INIT_RATE_LV: u32 = genmask(19, 18);
pub const RTW89_H2C_RA_W0_UPD_ALL: u32 = bit(20);
pub const RTW89_H2C_RA_W0_SGI: u32 = bit(21);
pub const RTW89_H2C_RA_W0_LDPC: u32 = bit(22);
pub const RTW89_H2C_RA_W0_STBC: u32 = bit(23);
pub const RTW89_H2C_RA_W0_SS_NUM: u32 = genmask(26, 24);
pub const RTW89_H2C_RA_W0_GILTF: u32 = genmask(29, 27);
pub const RTW89_H2C_RA_W0_UPD_BW_NSS_MASK: u32 = bit(30);
pub const RTW89_H2C_RA_W0_UPD_MASK: u32 = bit(31);
pub const RTW89_H2C_RA_W1_RAMASK_LO32: u32 = genmask(31, 0);
pub const RTW89_H2C_RA_W2_RAMASK_HI32: u32 = genmask(30, 0);
pub const RTW89_H2C_RA_W2_BFEE_CSI_CTL: u32 = bit(31);
pub const RTW89_H2C_RA_W3_BAND_NUM: u32 = genmask(7, 0);
pub const RTW89_H2C_RA_W3_RA_CSI_RATE_EN: u32 = bit(8);
pub const RTW89_H2C_RA_W3_FIXED_CSI_RATE_EN: u32 = bit(9);
pub const RTW89_H2C_RA_W3_CR_TBL_SEL: u32 = bit(10);
pub const RTW89_H2C_RA_W3_FIX_GILTF_EN: u32 = bit(11);
pub const RTW89_H2C_RA_W3_FIX_GILTF: u32 = genmask(14, 12);
pub const RTW89_H2C_RA_W3_FIXED_CSI_MCS_SS_IDX: u32 = genmask(23, 16);
pub const RTW89_H2C_RA_W3_FIXED_CSI_MODE: u32 = genmask(25, 24);
pub const RTW89_H2C_RA_W3_FIXED_CSI_GI_LTF: u32 = genmask(28, 26);
pub const RTW89_H2C_RA_W3_FIXED_CSI_BW: u32 = genmask(31, 29);

// fw.h: struct rtw89_c2h_ra_rpt.
pub const RTW89_C2H_RA_RPT_W2_MACID: u32 = genmask(15, 0);
pub const RTW89_C2H_RA_RPT_W2_RETRY_RATIO: u32 = genmask(23, 16);
pub const RTW89_C2H_RA_RPT_W2_MCSNSS_B7: u32 = bit(31);
pub const RTW89_C2H_RA_RPT_W3_MCSNSS: u32 = genmask(6, 0);
pub const RTW89_C2H_RA_RPT_W3_MD_SEL: u32 = genmask(9, 8);
pub const RTW89_C2H_RA_RPT_W3_GILTF: u32 = genmask(12, 10);
pub const RTW89_C2H_RA_RPT_W3_BW: u32 = genmask(14, 13);
pub const RTW89_RA_RATE_MASK_NSS: u32 = genmask(6, 4);
pub const RTW89_RA_RATE_MASK_MCS: u32 = genmask(3, 0);
pub const RTW89_RA_RATE_MASK_HT_MCS: u32 = genmask(4, 0);

// core.h: enum rtw89_hw_rate's field masks.
pub const RTW89_HW_RATE_MASK_MOD: u32 = genmask(8, 7);
pub const RTW89_HW_RATE_MASK_VAL: u32 = genmask(6, 0);

// core.h: enum rtw89_ra_mode, enum rtw89_gi_ltf.
pub const RTW89_RA_MODE_CCK: u32 = bit(0);
pub const RTW89_RA_MODE_OFDM: u32 = bit(1);
pub const RTW89_RA_MODE_HT: u32 = bit(2);
pub const RTW89_RA_MODE_VHT: u32 = bit(3);
pub const RTW89_RA_MODE_HE: u32 = bit(4);
pub const RTW89_GILTF_LGI_4XHE32: u32 = 0;
pub const RTW89_GILTF_SGI_4XHE08: u32 = 1;
pub const RTW89_GILTF_2XHE16: u32 = 2;
pub const RTW89_GILTF_2XHE08: u32 = 3;
pub const RTW89_GILTF_1XHE16: u32 = 4;
pub const RTW89_GILTF_1XHE08: u32 = 5;
pub const RTW89_CHANNEL_WIDTH_20: u32 = 0;
pub const RTW89_CHANNEL_WIDTH_40: u32 = 1;
pub const RTW89_CHANNEL_WIDTH_80: u32 = 2;
pub const RTW89_CHANNEL_WIDTH_160: u32 = 3;
pub const RSSI_FACTOR: u32 = 1;

// phy.h: the rate mask (bit = rate index of the firmware's table).
pub const RA_MASK_CCK_RATES: u64 = genmask_ull(3, 0);
pub const RA_MASK_OFDM_RATES: u64 = genmask_ull(11, 4);
pub const RA_MASK_SUBCCK_RATES: u64 = 0x5;
pub const RA_MASK_SUBOFDM_RATES: u64 = 0x10;
pub const RA_MASK_HT_1SS_RATES: u64 = genmask_ull(19, 12);
pub const RA_MASK_HT_2SS_RATES: u64 = genmask_ull(31, 24);
pub const RA_MASK_HT_3SS_RATES: u64 = genmask_ull(43, 36);
pub const RA_MASK_HT_4SS_RATES: u64 = genmask_ull(55, 48);
pub const RA_MASK_VHT_1SS_RATES: u64 = genmask_ull(21, 12);
pub const RA_MASK_VHT_2SS_RATES: u64 = genmask_ull(33, 24);
pub const RA_MASK_VHT_3SS_RATES: u64 = genmask_ull(45, 36);
pub const RA_MASK_VHT_4SS_RATES: u64 = genmask_ull(57, 48);
pub const RA_MASK_HE_1SS_RATES: u64 = genmask_ull(23, 12);
pub const RA_MASK_HE_2SS_RATES: u64 = genmask_ull(35, 24);
pub const RA_MASK_HE_3SS_RATES: u64 = genmask_ull(47, 36);
pub const RA_MASK_HE_4SS_RATES: u64 = genmask_ull(59, 48);

// phy.h: enum rtw89_phy_c2h_class / rtw89_phy_c2h_ra_func members with a value.
pub const RTW89_PHY_C2H_FUNC_TX_HISTORY: u32 = 0x4;
pub const RTW89_PHY_C2H_CLASS_BTC_MIN: u32 = 0x10;
pub const RTW89_PHY_C2H_CLASS_BTC_MAX: u32 = 0x17;
