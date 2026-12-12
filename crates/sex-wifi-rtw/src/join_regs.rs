// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of joining a BSS (`join`): the security CAM, the DMAC control
//! table's key fields, the address CAM's key fields, the CMAC table fields
//! an association sets, the general packet and beacon filter commands.
//! Every name is the exact Linux rtw89 name (fw.h, cam.h, core.h at
//! 007722b8211f), so `scripts/check_rtw_dm_regs.py` compares each value
//! with the pinned headers. Values Linux keeps in a .c file, or that come
//! from include/linux/ieee80211*.h, are in `join` with a note instead.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }

// fw.h: command classes and functions.
pub const H2C_CL_MAC_SEC_CAM: u32 = 0xa;
pub const H2C_FUNC_MAC_SEC_UPD: u32 = 0x1;
pub const H2C_SEC_CAM_LEN: u32 = 24;
pub const H2C_CL_MAC_FR_EXCHG: u32 = 0x5;
pub const H2C_FUNC_MAC_DCTLINFO_UD_V1: u32 = 0x9;
pub const H2C_FUNC_MAC_CCTLINFO_UD_V1: u32 = 0xa;
pub const H2C_CL_FW_INFO: u32 = 0x0;
pub const H2C_FUNC_MAC_GENERAL_PKT: u32 = 0x1;
pub const H2C_CL_MAC_FW_OFLD: u32 = 0x9;
pub const H2C_FUNC_CFG_BCNFLTR: u32 = 0x1e;

// cam.h: the security CAM entry and the BSSID match.
pub const RTW89_SEC_CAM_LEN: u32 = 20;
pub const RTW89_BSSID_MATCH_ALL: u32 = genmask(5, 0);
pub const RTW89_BSSID_MATCH_5_BYTES: u32 = genmask(4, 0);

// cam.h: the address CAM's key fields.
pub const ADDR_CAM_W9_AID12: u32 = genmask(11, 0);
pub const ADDR_CAM_W9_SEC_ENT_MODE: u32 = genmask(17, 16);
pub const ADDR_CAM_W9_SEC_ENT0_KEYID: u32 = genmask(19, 18);
pub const ADDR_CAM_W9_SEC_ENT1_KEYID: u32 = genmask(21, 20);
pub const ADDR_CAM_W9_SEC_ENT2_KEYID: u32 = genmask(23, 22);
pub const ADDR_CAM_W9_SEC_ENT3_KEYID: u32 = genmask(25, 24);
pub const ADDR_CAM_W9_SEC_ENT4_KEYID: u32 = genmask(27, 26);
pub const ADDR_CAM_W9_SEC_ENT5_KEYID: u32 = genmask(29, 28);
pub const ADDR_CAM_W9_SEC_ENT6_KEYID: u32 = genmask(31, 30);
pub const ADDR_CAM_W10_SEC_ENT_VALID: u32 = genmask(7, 0);
pub const ADDR_CAM_W10_SEC_ENT0: u32 = genmask(15, 8);
pub const ADDR_CAM_W10_SEC_ENT1: u32 = genmask(23, 16);
pub const ADDR_CAM_W10_SEC_ENT2: u32 = genmask(31, 24);
pub const ADDR_CAM_W11_SEC_ENT3: u32 = genmask(7, 0);
pub const ADDR_CAM_W11_SEC_ENT4: u32 = genmask(15, 8);
pub const ADDR_CAM_W11_SEC_ENT5: u32 = genmask(23, 16);
pub const ADDR_CAM_W11_SEC_ENT6: u32 = genmask(31, 24);

// cam.h: struct rtw89_h2c_dctlinfo_ud_v1, the key fields.
pub const DCTLINFO_V1_C0_MACID: u32 = genmask(6, 0);
pub const DCTLINFO_V1_C0_OP: u32 = bit(7);
pub const DCTLINFO_V1_W4_SEC_ENT0_KEYID: u32 = genmask(19, 18);
pub const DCTLINFO_V1_W4_SEC_ENT1_KEYID: u32 = genmask(21, 20);
pub const DCTLINFO_V1_W4_SEC_ENT2_KEYID: u32 = genmask(23, 22);
pub const DCTLINFO_V1_W4_SEC_ENT3_KEYID: u32 = genmask(25, 24);
pub const DCTLINFO_V1_W4_SEC_ENT4_KEYID: u32 = genmask(27, 26);
pub const DCTLINFO_V1_W4_SEC_ENT5_KEYID: u32 = genmask(29, 28);
pub const DCTLINFO_V1_W4_SEC_ENT6_KEYID: u32 = genmask(31, 30);
pub const DCTLINFO_V1_W5_SEC_ENT_VALID: u32 = genmask(7, 0);
pub const DCTLINFO_V1_W5_SEC_ENT0: u32 = genmask(15, 8);
pub const DCTLINFO_V1_W5_SEC_ENT1: u32 = genmask(23, 16);
pub const DCTLINFO_V1_W5_SEC_ENT2: u32 = genmask(31, 24);
pub const DCTLINFO_V1_W6_SEC_ENT3: u32 = genmask(7, 0);
pub const DCTLINFO_V1_W6_SEC_ENT4: u32 = genmask(15, 8);
pub const DCTLINFO_V1_W6_SEC_ENT5: u32 = genmask(23, 16);
pub const DCTLINFO_V1_W6_SEC_ENT6: u32 = genmask(31, 24);

// core.h: address CAM security modes, slots, HE padding, widths.
pub const RTW89_ADDR_CAM_SEC_NONE: u32 = 0;
pub const RTW89_ADDR_CAM_SEC_ALL_UNI: u32 = 1;
pub const RTW89_ADDR_CAM_SEC_NORMAL: u32 = 2;
pub const RTW89_ADDR_CAM_SEC_4GROUP: u32 = 3;
pub const RTW89_SEC_CAM_IN_ADDR_CAM: u32 = 7;
pub const RTW89_PE_DURATION_0: u32 = 0;
pub const RTW89_PE_DURATION_8: u32 = 1;
pub const RTW89_PE_DURATION_16: u32 = 2;
pub const RTW89_CHANNEL_WIDTH_20: u32 = 0;
pub const RTW89_CHANNEL_WIDTH_40: u32 = 1;
pub const RTW89_CHANNEL_WIDTH_80: u32 = 2;
pub const RTW89_CHANNEL_WIDTH_160: u32 = 3;
pub const RTW89_CHANNEL_WIDTH_320: u32 = 4;
pub const RTW89_NET_TYPE_NO_LINK: u32 = 0;
pub const RTW89_NET_TYPE_INFRA: u32 = 2;
pub const RTW89_PKT_OFLD_TYPE_PS_POLL: u32 = 1;
pub const RTW89_PKT_OFLD_TYPE_NULL_DATA: u32 = 2;
pub const RTW89_PKT_OFLD_TYPE_QOS_NULL: u32 = 3;
pub const MAX_RSSI: u32 = 110;

// fw.h: the CMAC table mask values an association writes.
pub const SET_CMC_TBL_MASK_DISRTSFB: u32 = bit(0);
pub const SET_CMC_TBL_MASK_DISDATAFB: u32 = bit(0);
pub const SET_CMC_TBL_MASK_RTS_TXCNT_LMT_SEL: u32 = bit(0);
pub const SET_CMC_TBL_MASK_RTS_RTY_LOWEST_RATE: u32 = genmask(3, 0);
pub const SET_CMC_TBL_MASK_DATA_TXCNT_LMT_SEL: u32 = bit(0);
pub const SET_CMC_TBL_MASK_MULTI_PORT_ID: u32 = genmask(2, 0);
pub const SET_CMC_TBL_MASK_BSR_QUEUE_SIZE_FORMAT: u32 = bit(0);
pub const SET_CMC_TBL_MASK_NOMINAL_PKT_PADDING: u32 = genmask(1, 0);
pub const SET_CMC_TBL_MASK_ULDL: u32 = bit(0);

// fw.h: the beacon filter command.
pub const RTW89_H2C_BCNFLTR_W0_MON_RSSI: u32 = bit(0);
pub const RTW89_H2C_BCNFLTR_W0_MON_BCN: u32 = bit(1);
pub const RTW89_H2C_BCNFLTR_W0_MON_EN: u32 = bit(2);
pub const RTW89_H2C_BCNFLTR_W0_MODE: u32 = genmask(4, 3);
pub const RTW89_H2C_BCNFLTR_W0_BCN_LOSS_CNT_H3: u32 = genmask(7, 5);
pub const RTW89_H2C_BCNFLTR_W0_BCN_LOSS_CNT_L4: u32 = genmask(11, 8);
pub const RTW89_H2C_BCNFLTR_W0_RSSI_HYST: u32 = genmask(15, 12);
pub const RTW89_H2C_BCNFLTR_W0_RSSI_THRESHOLD: u32 = genmask(23, 16);
pub const RTW89_H2C_BCNFLTR_W0_MAC_ID: u32 = genmask(31, 24);
pub const RTW89_DEFAULT_CQM_HYST: u32 = 4;
pub const RTW89_DEFAULT_CQM_THOLD: i32 = -70;
pub const RTW89_BCN_LOSS_CNT: u32 = 60;
pub const RTW89_BCN_FLTR_OFFLOAD_MODE_0: u32 = 0;

// fw.h / fw.c: the EDCA command (`rtw89_fw_h2c_set_edca`); H2C_EDCA_LEN
// lives in fw.c and is `qos::EDCA_LEN`.
pub const H2C_FUNC_USR_EDCA: u32 = 0xF;
pub const FW_EDCA_PARAM_TXOPLMT_MSK: u32 = genmask(26, 16);
pub const FW_EDCA_PARAM_CWMAX_MSK: u32 = genmask(15, 12);
pub const FW_EDCA_PARAM_CWMIN_MSK: u32 = genmask(11, 8);
pub const FW_EDCA_PARAM_AIFS_MSK: u32 = genmask(7, 0);

// reg.h: the MU EDCA parameters and switch (`____rtw89_conf_tx_mu_edca`,
// `rtw89_mac_set_hw_muedca_ctrl`, `muedca_ctrl` of the AX MAC).
pub const R_AX_MUEDCA_BE_PARAM_0: u32 = 0xC350;
pub const R_AX_MUEDCA_BK_PARAM_0: u32 = 0xC354;
pub const R_AX_MUEDCA_VI_PARAM_0: u32 = 0xC358;
pub const R_AX_MUEDCA_VO_PARAM_0: u32 = 0xC35C;
pub const B_AX_MUEDCA_BE_PARAM_0_TIMER_MASK: u32 = genmask(31, 16);
pub const B_AX_MUEDCA_BE_PARAM_0_CW_MASK: u32 = genmask(15, 8);
pub const B_AX_MUEDCA_BE_PARAM_0_AIFS_MASK: u32 = genmask(7, 0);
pub const R_AX_MUEDCA_EN: u32 = 0xC370;
pub const B_AX_SET_MUEDCATIMER_TF_0: u32 = bit(4);
pub const B_AX_MUEDCA_EN_0: u32 = bit(0);

// reg.h: the A-MPDU limit of rate adaptation (`ra_agg_limit` of the AX MAC,
// `rtw89_phy_ra_recalc_agg_limit`).
pub const R_AX_AMPDU_AGG_LIMIT: u32 = 0xC610;
pub const B_AX_RA_TRY_RATE_AGG_LMT_MASK: u32 = genmask(23, 16);

// fw.h: struct rtw89_h2c_ba_cam (`rtw89_fw_h2c_ba_cam`, the 8852C's
// RTW89_BACAM_V0_EXT layout).
pub const RTW89_H2C_BA_CAM_W0_VALID: u32 = bit(0);
pub const RTW89_H2C_BA_CAM_W0_INIT_REQ: u32 = bit(1);
pub const RTW89_H2C_BA_CAM_W0_TID: u32 = genmask(7, 4);
pub const RTW89_H2C_BA_CAM_W0_MACID: u32 = genmask(15, 8);
pub const RTW89_H2C_BA_CAM_W0_BMAP_SIZE: u32 = genmask(19, 16);
pub const RTW89_H2C_BA_CAM_W0_SSN: u32 = genmask(31, 20);
pub const RTW89_H2C_BA_CAM_W1_STD_EN: u32 = bit(8);
pub const RTW89_H2C_BA_CAM_W1_BAND: u32 = bit(9);
pub const RTW89_H2C_BA_CAM_W1_ENTRY_IDX_V1: u32 = genmask(31, 28);
