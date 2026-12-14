// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of the TX path (`tx`): the TX descriptor ("WD") body and info
//! words, the PCIe WD page parts (WP info, address info v1), the DMA
//! channels and queue selectors, the release report status codes, the
//! security key types and the hardware rate codes the descriptor carries.
//! Every name is the exact Linux rtw89 name (txrx.h, pci.h, core.h at
//! 007722b8211f), so `scripts/check_rtw_dm_regs.py` compares each value with
//! the pinned headers. Values Linux keeps in a .c file or computes with a
//! macro the script does not evaluate are in `tx` with a note instead.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }

// ---- txrx.h: WD body (rtw89_build_txwd_body*_v1) ----
pub const RTW89_TXWD_BODY0_WP_OFFSET_V1: u32 = genmask(28, 24);
pub const RTW89_TXWD_BODY0_MORE_DATA: u32 = bit(23);
pub const RTW89_TXWD_BODY0_WD_INFO_EN: u32 = bit(22);
pub const RTW89_TXWD_BODY0_FW_DL: u32 = bit(20);
pub const RTW89_TXWD_BODY0_CHANNEL_DMA: u32 = genmask(19, 16);
pub const RTW89_TXWD_BODY0_HDR_LLC_LEN: u32 = genmask(15, 11);
pub const RTW89_TXWD_BODY0_STF_MODE: u32 = bit(10);
pub const RTW89_TXWD_BODY0_WD_PAGE: u32 = bit(7);
pub const RTW89_TXWD_BODY0_HW_AMSDU: u32 = bit(5);
pub const RTW89_TXWD_BODY0_HW_SSN_SEL: u32 = genmask(3, 2);
pub const RTW89_TXWD_BODY0_HW_SSN_MODE: u32 = genmask(1, 0);
pub const RTW89_TXWD_BODY1_ADDR_INFO_NUM: u32 = genmask(31, 26);
pub const RTW89_TXWD_BODY1_SEC_KEYID: u32 = genmask(5, 4);
pub const RTW89_TXWD_BODY1_SEC_TYPE: u32 = genmask(3, 0);
pub const RTW89_TXWD_BODY2_MACID: u32 = genmask(30, 24);
pub const RTW89_TXWD_BODY2_TID_INDICATE: u32 = bit(23);
pub const RTW89_TXWD_BODY2_QSEL: u32 = genmask(22, 17);
pub const RTW89_TXWD_BODY2_TXPKT_SIZE: u32 = genmask(13, 0);
pub const RTW89_TXWD_BODY3_BK: u32 = bit(13);
pub const RTW89_TXWD_BODY3_AGG_EN: u32 = bit(12);
pub const RTW89_TXWD_BODY3_SW_SEQ: u32 = genmask(11, 0);
pub const RTW89_TXWD_BODY4_SEC_IV_L1: u32 = genmask(31, 24);
pub const RTW89_TXWD_BODY4_SEC_IV_L0: u32 = genmask(23, 16);
pub const RTW89_TXWD_BODY5_SEC_IV_H5: u32 = genmask(31, 24);
pub const RTW89_TXWD_BODY5_SEC_IV_H4: u32 = genmask(23, 16);
pub const RTW89_TXWD_BODY5_SEC_IV_H3: u32 = genmask(15, 8);
pub const RTW89_TXWD_BODY5_SEC_IV_H2: u32 = genmask(7, 0);
pub const RTW89_TXWD_BODY7_USE_RATE_V1: u32 = bit(31);
pub const RTW89_TXWD_BODY7_DATA_BW: u32 = genmask(29, 28);
pub const RTW89_TXWD_BODY7_GI_LTF: u32 = genmask(27, 25);
pub const RTW89_TXWD_BODY7_DATA_RATE: u32 = genmask(24, 16);

// ---- txrx.h: WD info (rtw89_build_txwd_info*, the _v1 forms where they exist) ----
pub const RTW89_TXWD_INFO0_DATA_ER: u32 = bit(15);
pub const RTW89_TXWD_INFO0_DATA_STBC: u32 = bit(12);
pub const RTW89_TXWD_INFO0_DATA_LDPC: u32 = bit(11);
pub const RTW89_TXWD_INFO0_DISDATAFB: u32 = bit(10);
pub const RTW89_TXWD_INFO0_DATA_BW_ER: u32 = bit(8);
pub const RTW89_TXWD_INFO0_MULTIPORT_ID: u32 = genmask(6, 4);
pub const RTW89_TXWD_INFO1_DATA_TXCNT_LMT_SEL: u32 = bit(31);
pub const RTW89_TXWD_INFO1_DATA_TXCNT_LMT: u32 = genmask(30, 25);
pub const RTW89_TXWD_INFO1_DATA_RTY_LOWEST_RATE: u32 = genmask(24, 16);
pub const RTW89_TXWD_INFO1_A_CTRL_BSR: u32 = bit(14);
pub const RTW89_TXWD_INFO1_MAX_AGGNUM: u32 = genmask(7, 0);
pub const RTW89_TXWD_INFO2_AMPDU_DENSITY: u32 = genmask(20, 18);
pub const RTW89_TXWD_INFO2_FORCE_KEY_EN: u32 = bit(8);
pub const RTW89_TXWD_INFO2_SEC_CAM_IDX: u32 = genmask(7, 0);
pub const RTW89_TXWD_INFO3_SPE_RPT: u32 = bit(10);
pub const RTW89_TXWD_INFO4_HW_RTS_EN: u32 = bit(31);
pub const RTW89_TXWD_INFO4_RTS_EN: u32 = bit(27);
pub const RTW89_TXWD_INFO4_SW_DEFINE: u32 = genmask(3, 0);

// ---- txrx.h: DMA channels and queue selectors ----
pub const RTW89_TXCH_ACH0: u32 = 0;
pub const RTW89_TXCH_ACH1: u32 = 1;
pub const RTW89_TXCH_ACH2: u32 = 2;
pub const RTW89_TXCH_ACH3: u32 = 3;
pub const RTW89_TXCH_ACH4: u32 = 4;
pub const RTW89_TXCH_ACH5: u32 = 5;
pub const RTW89_TXCH_ACH6: u32 = 6;
pub const RTW89_TXCH_ACH7: u32 = 7;
pub const RTW89_TXCH_CH8: u32 = 8;
pub const RTW89_TXCH_CH9: u32 = 9;
pub const RTW89_TXCH_CH10: u32 = 10;
pub const RTW89_TXCH_CH11: u32 = 11;
pub const RTW89_TXCH_CH12: u32 = 12;
pub const RTW89_TX_QSEL_BE_0: u32 = 0x00;
pub const RTW89_TX_QSEL_BK_0: u32 = 0x01;
pub const RTW89_TX_QSEL_VI_0: u32 = 0x02;
pub const RTW89_TX_QSEL_VO_0: u32 = 0x03;
pub const RTW89_TX_QSEL_BE_1: u32 = 0x04;
pub const RTW89_TX_QSEL_BK_1: u32 = 0x05;
pub const RTW89_TX_QSEL_VI_1: u32 = 0x06;
pub const RTW89_TX_QSEL_VO_1: u32 = 0x07;
pub const RTW89_TX_QSEL_BE_2: u32 = 0x08;
pub const RTW89_TX_QSEL_BK_2: u32 = 0x09;
pub const RTW89_TX_QSEL_VI_2: u32 = 0x0a;
pub const RTW89_TX_QSEL_VO_2: u32 = 0x0b;
pub const RTW89_TX_QSEL_BE_3: u32 = 0x0c;
pub const RTW89_TX_QSEL_BK_3: u32 = 0x0d;
pub const RTW89_TX_QSEL_VI_3: u32 = 0x0e;
pub const RTW89_TX_QSEL_VO_3: u32 = 0x0f;
pub const RTW89_TX_QSEL_B0_BCN: u32 = 0x10;
pub const RTW89_TX_QSEL_B0_HI: u32 = 0x11;
pub const RTW89_TX_QSEL_B0_MGMT: u32 = 0x12;
pub const RTW89_TX_QSEL_B0_NOPS: u32 = 0x13;
pub const RTW89_TX_QSEL_B0_MGMT_FAST: u32 = 0x14;
pub const RTW89_TX_QSEL_B1_BCN: u32 = 0x18;
pub const RTW89_TX_QSEL_B1_HI: u32 = 0x19;
pub const RTW89_TX_QSEL_B1_MGMT: u32 = 0x1a;
pub const RTW89_TX_QSEL_B1_NOPS: u32 = 0x1b;
pub const RTW89_TX_QSEL_B1_MGMT_FAST: u32 = 0x1c;

// ---- pci.h: WD pages, BDs, WP info, address info v1 ----
pub const RTW89_PCI_TXBD_NUM_MAX: u32 = 256;
pub const RTW89_PCI_TXWD_NUM_MAX: u32 = 512;
pub const RTW89_PCI_TXWD_PAGE_SIZE: u32 = 128;
pub const RTW89_PCI_TXBD_OPT_LS: u32 = bit(14);
pub const RTW89_PCI_TXBD_OPT_DMA_HI: u32 = genmask(13, 6);
pub const TXBD_HW_IDX_MASK: u32 = genmask(27, 16);
pub const RTW89_PCI_TXWP_VALID: u32 = bit(15);
pub const RTW89_TXADDR_INFO_NR_V1: u32 = 10;
pub const B_PCIADDR_LEN_V1_MASK: u32 = genmask(10, 0);
pub const B_PCIADDR_HIGH_SEL_V1_MASK: u32 = genmask(14, 11);
pub const B_PCIADDR_LS_V1_MASK: u32 = bit(15);
pub const B_AX_STOP_ACH0: u32 = bit(8);
pub const B_AX_STOP_CH8: u32 = bit(16);
pub const B_AX_STOP_CH9: u32 = bit(17);
pub const B_AX_STOP_CH10: u32 = bit(0);
pub const B_AX_STOP_CH11: u32 = bit(1);

// ---- core.h: release status, mgmt sequence, rates, key types ----
pub const RTW89_TX_DONE: u32 = 0x0;
pub const RTW89_TX_RETRY_LIMIT: u32 = 0x1;
pub const RTW89_TX_LIFE_TIME: u32 = 0x2;
pub const RTW89_TX_MACID_DROP: u32 = 0x3;
pub const RTW89_MGMT_HW_SSN_SEL: u32 = 1;
pub const RTW89_MGMT_HW_SEQ_MODE: u32 = 1;
pub const RTW89_HW_RATE_CCK1: u32 = 0x0;
pub const RTW89_HW_RATE_OFDM6: u32 = 0x4;
pub const RTW89_SEC_KEY_TYPE_NONE: u32 = 0;
pub const RTW89_SEC_KEY_TYPE_WEP40: u32 = 1;
pub const RTW89_SEC_KEY_TYPE_WEP104: u32 = 2;
pub const RTW89_SEC_KEY_TYPE_TKIP: u32 = 3;
pub const RTW89_SEC_KEY_TYPE_WAPI: u32 = 4;
pub const RTW89_SEC_KEY_TYPE_GCMSMS4: u32 = 5;
pub const RTW89_SEC_KEY_TYPE_CCMP128: u32 = 6;
pub const RTW89_SEC_KEY_TYPE_CCMP256: u32 = 7;
pub const RTW89_SEC_KEY_TYPE_GCMP128: u32 = 8;
pub const RTW89_SEC_KEY_TYPE_GCMP256: u32 = 9;
pub const RTW89_SEC_KEY_TYPE_BIP_CCMP128: u32 = 10;
