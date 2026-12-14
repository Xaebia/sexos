// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of the periodic DM tracking (`track`): environment monitor
//! (IFS-CLM, EDCCA-CLM) registers, DIG and EDCCA thresholds, CFO tracking
//! thresholds, the RF calibration tracking registers, the PHY status IE
//! walk, and the throughput offload command. Every name is the exact Linux
//! rtw89 name (reg.h, phy.h, core.h, txrx.h, fw.h at 007722b8211f), so
//! `scripts/check_rtw_dm_regs.py` compares each value with the pinned
//! headers. Constants local to phy.c / core.c / rtw8852c_rfk.c and
//! implicitly numbered enum members are in `track` with a note instead.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }

// reg.h: IFS-CLM counter control (R_IFS_COUNTER is in dm_regs).
pub const B_IFS_CLM_PERIOD_MSK: u32 = genmask(31, 16);
pub const B_IFS_CLM_COUNTER_UNIT_MSK: u32 = genmask(15, 14);
pub const B_IFS_COUNTER_CLR_MSK: u32 = bit(13);

// reg.h: IFS-CLM and EDCCA-CLM results.
pub const R_CLM_EDCCA_RDY: u32 = 0x1AC8;
pub const B_CLM_EDCCA_RDY: u32 = bit(16);
pub const R_CLM_EDCCA_RESULT: u32 = 0x1AC8;
pub const B_CLM_EDCCA_RESULT: u32 = genmask(15, 0);
pub const R_IFS_CLM_TX_CNT: u32 = 0x1ACC;
pub const B_IFS_CLM_EDCCA_EXCLUDE_CCA_FA_MSK: u32 = genmask(31, 16);
pub const B_IFS_CLM_TX_CNT_MSK: u32 = genmask(15, 0);
pub const R_IFS_CLM_CCA: u32 = 0x1AD0;
pub const B_IFS_CLM_OFDMCCA_EXCLUDE_FA_MSK: u32 = genmask(31, 16);
pub const B_IFS_CLM_CCKCCA_EXCLUDE_FA_MSK: u32 = genmask(15, 0);
pub const R_IFS_CLM_FA: u32 = 0x1AD4;
pub const B_IFS_CLM_OFDM_FA_MSK: u32 = genmask(31, 16);
pub const B_IFS_CLM_CCK_FA_MSK: u32 = genmask(15, 0);
pub const R_IFS_HIS: u32 = 0x1AD8;
pub const B_IFS_T4_HIS_MSK: u32 = genmask(31, 24);
pub const B_IFS_T3_HIS_MSK: u32 = genmask(23, 16);
pub const B_IFS_T2_HIS_MSK: u32 = genmask(15, 8);
pub const B_IFS_T1_HIS_MSK: u32 = genmask(7, 0);
pub const R_IFS_AVG_L: u32 = 0x1ADC;
pub const B_IFS_T2_AVG_MSK: u32 = genmask(31, 16);
pub const B_IFS_T1_AVG_MSK: u32 = genmask(15, 0);
pub const R_IFS_AVG_H: u32 = 0x1AE0;
pub const B_IFS_T4_AVG_MSK: u32 = genmask(31, 16);
pub const B_IFS_T3_AVG_MSK: u32 = genmask(15, 0);
pub const R_IFS_CCA_L: u32 = 0x1AE4;
pub const B_IFS_T2_CCA_MSK: u32 = genmask(31, 16);
pub const B_IFS_T1_CCA_MSK: u32 = genmask(15, 0);
pub const R_IFS_CCA_H: u32 = 0x1AE8;
pub const B_IFS_T4_CCA_MSK: u32 = genmask(31, 16);
pub const B_IFS_T3_CCA_MSK: u32 = genmask(15, 0);
pub const R_IFSCNT: u32 = 0x1AEC;
pub const B_IFSCNT_DONE_MSK: u32 = bit(16);
pub const B_IFSCNT_TOTAL_CNT_MSK: u32 = genmask(15, 0);

// phy.h: CCX timing and report scaling.
pub const CCX_MAX_PERIOD: u32 = 2097;
pub const CCX_MAX_PERIOD_UNIT: u32 = 32;
pub const MS_TO_4US_RATIO: u32 = 250;
pub const ENV_MNTR_FAIL_DWORD: u32 = 0xffffffff;
pub const ENV_MNTR_IFSCLM_HIS_MAX: u32 = 127;
pub const PERMIL: u32 = 1000;
pub const PERCENT: u32 = 100;
pub const RTW89_CCX_4_US: u32 = 0;
pub const RTW89_CCX_8_US: u32 = 1;
pub const RTW89_CCX_16_US: u32 = 2;
pub const RTW89_CCX_32_US: u32 = 3;
pub const RTW89_PHY_ENV_MON_IFS_CLM: u32 = bit(3);
pub const RTW89_PHY_ENV_MON_EDCCA_CLM: u32 = bit(4);

// core.h: environment monitor enums.
pub const RTW89_IFS_CLM_INIT: u32 = 0;
pub const RTW89_IFS_CLM_BACKGROUND: u32 = 1;
pub const RTW89_RAC_RELEASE: u32 = 0;
pub const RTW89_RAC_LV_1: u32 = 1;
pub const RTW89_RAC_MAX_NUM: u32 = 5;
pub const RTW89_IFS_CLM_NUM: u32 = 4;

// phy.h: DIG packet-detect thresholds (the rest are in dm_regs).
pub const PD_TH_MAX_RSSI: u32 = 70;
pub const PD_TH_MIN_RSSI: u32 = 8;

// core.h: DIG noise levels.
pub const RTW89_DIG_NOISY_LEVEL0: i32 = -1;
pub const RTW89_DIG_NOISY_LEVEL1: i32 = 0;
pub const RTW89_DIG_NOISY_LEVEL2: i32 = 1;
pub const RTW89_DIG_NOISY_LEVEL3: i32 = 2;
pub const RTW89_DIG_NOISY_LEVEL_MAX: i32 = 3;

// phy.h: EDCCA.
pub const EDCCA_MAX: u32 = 249;
pub const EDCCA_TH_L2H_LB: u32 = 66;
pub const EDCCA_TH_REF: u32 = 3;
pub const RSSI_UNIT_CONVER: u32 = 110;
pub const EDCCA_UNIT_CONVER: u32 = 128;

// phy.h / core.h: CFO tracking.
pub const CFO_TRK_ENABLE_TH: u32 = 2 << 2;
pub const CFO_TRK_STOP_TH_4: u32 = 30 << 2;
pub const CFO_TRK_STOP_TH_3: u32 = 20 << 2;
pub const CFO_TRK_STOP_TH_2: u32 = 10 << 2;
pub const CFO_TRK_STOP_TH_1: u32 = 3 << 2;
pub const CFO_TRK_STOP_TH: u32 = 2 << 2;
pub const CFO_SW_COMP_FINE_TUNE: u32 = 2 << 2;
pub const CFO_PERIOD_CNT: u32 = 15;
pub const CFO_TP_UPPER: u32 = 100;
pub const CFO_TP_LOWER: u32 = 50;
pub const CFO_COMP_PERIOD: u32 = 250;
pub const CFO_TF_CNT_TH: u32 = 300;
pub const CFO_TRACK_MAX_USER: u32 = 64;
pub const RTW89_PHY_DCFO_STATE_NORMAL: u32 = 0;
pub const RTW89_PHY_DCFO_STATE_ENHANCE: u32 = 1;
pub const RTW89_PHY_DCFO_STATE_HOLD: u32 = 2;
pub const RTW89_CFO_UL_OFDMA_ACC_ENABLE: u32 = 1;
/// rtw8852c_dcfo_comp: the digital CFO compensation field.
pub const R_DCFO_COMP_S0_V1: u32 = 0x4A40;
pub const B_DCFO_COMP_S0_V1_MSK: u32 = genmask(13, 0);

// reg.h: DPK tracking (R_TXAGC_BB is in scan_regs, R_KIP_RPT / R_RPT_PER
// in tssi_dpk_regs).
pub const R_TXAGC_BTP: u32 = 0x1CA0;
pub const B_TXAGC_BTP: u32 = genmask(31, 24);
pub const B_RPT_PER_TSSI: u32 = genmask(28, 16);
pub const B_RPT_PER_OF: u32 = genmask(15, 8);
pub const B_RPT_PER_TH: u32 = genmask(5, 0);
pub const R_DPK_WR: u32 = 0x80F4;
pub const B_DPK_WR_ST: u32 = bit(29);
pub const R_DPD_BND: u32 = 0x81B4;

// reg.h: LCK tracking (RR_CFGCH is in channel_regs).
pub const RR_LCK_TRG: u32 = 0xd3;
pub const RR_LCK_TRGSEL: u32 = bit(8);

// core.h / phy.h / txrx.h: the PHY status IE walk and IE01.
pub const PHY_STS_HDR_LEN: u32 = 8;
pub const VAR_LEN: u32 = 0xff;
pub const VAR_LEN_UNIT: u32 = 8;
pub const RTW89_CCK_PKT: u32 = 11;
pub const RTW89_PHYSTS_IE01_CMN_OFDM: u32 = 1;
pub const RTW89_PHYSTS_IE09_FTR_0: u32 = 9;
pub const RTW89_PHY_STS_IEHDR_TYPE: u32 = genmask(4, 0);
pub const RTW89_PHY_STS_IEHDR_LEN: u32 = genmask(11, 5);
pub const RTW89_PHY_STS_IE01_W1_PREMB_CFO: u32 = genmask(31, 20);
pub const RTW89_HW_RATE_OFDM6: u32 = 0x4;

// fw.h: the throughput offload command (H2C_CAT_MAC / H2C_CL_MAC_FW_OFLD
// are in hostif_regs).
pub const H2C_FUNC_OFLD_TP: u32 = 0x20;
pub const RTW89_H2C_OFLD_W0_MAC_ID: u32 = genmask(7, 0);
pub const RTW89_H2C_OFLD_W0_TX_TP: u32 = genmask(17, 8);
pub const RTW89_H2C_OFLD_W0_RX_TP: u32 = genmask(27, 18);
