// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Constants of power save (`ps`): the PCIe index registers of low-power
//! mode, the RPWM / CPWM handshake, the LPS host commands and their reply
//! register, the firmware's power-state report, and what the IPS power-off
//! path writes (power-off function, PCIe deinit). Every name is the exact
//! Linux rtw89 name (reg.h, pci.h, mac.h, core.h, fw.h at 007722b8211f), so
//! `scripts/check_rtw_dm_regs.py` compares each value with the pinned
//! headers. Constants local to fw.c / ps.c are in `ps` with a note instead.

const fn bit(n: u32) -> u32 { 1 << n }
const fn genmask(h: u32, l: u32) -> u32 { (u32::MAX >> (31 - h)) & (u32::MAX << l) }

// pci.h: the BD index registers while the HCI is in low-power mode
// (rtw8852c_bd_idx_addr_low_power).
pub const R_AX_DRV_FW_HSK_0: u32 = 0x01B0;
pub const R_AX_DRV_FW_HSK_1: u32 = 0x01B4;
pub const R_AX_DRV_FW_HSK_2: u32 = 0x01B8;
pub const R_AX_DRV_FW_HSK_3: u32 = 0x01BC;
pub const R_AX_DRV_FW_HSK_4: u32 = 0x01C0;
pub const R_AX_DRV_FW_HSK_5: u32 = 0x01C4;
pub const R_AX_DRV_FW_HSK_6: u32 = 0x01C8;
pub const R_AX_DRV_FW_HSK_7: u32 = 0x01CC;

// reg.h: the RPWM request and the CPWM answer.
pub const R_AX_RPWM: u32 = 0x01E4;
pub const PS_RPWM_TOGGLE: u32 = bit(15);
pub const PS_RPWM_ACK: u32 = bit(14);
pub const PS_RPWM_SEQ_NUM: u32 = genmask(13, 12);
pub const PS_RPWM_NOTIFY_WAKE: u32 = bit(8);
pub const PS_RPWM_STATE: u32 = 0x7;
pub const RPWM_SEQ_NUM_MAX: u32 = 3;
pub const PS_CPWM_SEQ_NUM: u32 = genmask(13, 12);
pub const PS_CPWM_RSP_SEQ_NUM: u32 = genmask(9, 8);
pub const PS_CPWM_STATE: u32 = genmask(2, 0);
pub const CPWM_SEQ_NUM_MAX: u32 = 3;
pub const R_AX_LDM: u32 = 0x01E8;
pub const B_AX_EN_32K: u32 = bit(31);
// pci.h: `hci.rpwm_addr` / `hci.cpwm_addr` of the 8852CE.
pub const R_AX_PCIE_HRPWM_V1: u32 = 0x30C0;
pub const R_AX_PCIE_CRPWM: u32 = 0x30C4;

// mac.h.
pub const RPWM_TRY_CNT: u32 = 3;
pub const RTW89_MAC_RPWM_REQ_PWR_STATE_ACTIVE: u32 = 0;
pub const RTW89_MAC_RPWM_REQ_PWR_STATE_BAND0_RFOFF: u32 = 3;
pub const RTW89_MAC_RPWM_REQ_PWR_STATE_CLK_GATED: u32 = 5;
pub const RTW89_MAC_RPWM_REQ_PWR_STATE_PWR_GATED: u32 = 6;
pub const MAC_AX_NOTIFY_TP_MAJOR: u32 = 0x81;
pub const MAC_AX_NOTIFY_PWR_MAJOR: u32 = 0x80;

// reg.h: the firmware's per-MAC-ID power bits (`mac_def->ps_status`).
pub const R_AX_PPWRBIT_SETTING: u32 = 0xCA0C;

// core.h.
pub const RTW89_PS_MODE_NONE: u32 = 0;
pub const RTW89_PS_MODE_RFOFF: u32 = 1;
pub const RTW89_PS_MODE_CLK_GATED: u32 = 2;
pub const RTW89_PS_MODE_PWR_GATED: u32 = 3;
pub const RTW89_MAC_AX_PS_MODE_ACTIVE: u32 = 0;
pub const RTW89_MAC_AX_PS_MODE_LEGACY: u32 = 1;
pub const RTW89_LAST_RPWM_PS: u32 = 0x0;
pub const RTW89_LAST_RPWM_ACTIVE: u32 = 0x6;
pub const RTW89_PS_HANG_MAX_CNT: u32 = 3;

// fw.h: the PS host commands.
pub const H2C_CL_MAC_PS: u32 = 0x2;
pub const H2C_FUNC_MAC_LPS_PARM: u32 = 0x0;
pub const H2C_FUNC_PS_POWER_LEVEL: u32 = 0x7;
pub const RTW89_H2C_PWR_LVL_W0_MACID: u32 = genmask(7, 0);
pub const RTW89_H2C_PWR_LVL_W0_BCN_TO_VAL: u32 = genmask(15, 8);
pub const RTW89_H2C_PWR_LVL_W0_PS_LVL: u32 = genmask(19, 16);
pub const RTW89_H2C_PWR_LVL_W0_TRX_LVL: u32 = genmask(23, 20);
pub const RTW89_H2C_PWR_LVL_W0_BCN_TO_LVL: u32 = genmask(27, 24);
pub const RTW89_H2C_PWR_LVL_W0_DTIM_TO_VAL: u32 = genmask(31, 28);
// fw.h: the leave-LPS answer in the C2H registers.
pub const RTW89_FWCMD_C2HREG_FUNC_PS_LEAVE_ACK: u32 = 0xD;
pub const RTW89_C2HREG_PS_LEAVE_ACK_RET: u32 = genmask(7, 0);
pub const RTW89_C2HREG_PS_LEAVE_ACK_MACID: u32 = genmask(31, 16);

// reg.h: what rtw8852c_pwr_off_func writes.
pub const R_AX_SYS_FUNC_EN: u32 = 0x0002;
pub const B_AX_FEN_BB_GLB_RSTN: u32 = bit(1);
pub const B_AX_FEN_BBRSTB: u32 = bit(0);
pub const R_AX_SYS_PW_CTRL: u32 = 0x0004;
pub const B_AX_XTAL_OFF_A_DIE: u32 = bit(22);
pub const B_AX_EN_WLON: u32 = bit(16);
pub const B_AX_APFM_SWLPS: u32 = bit(10);
pub const B_AX_APFM_OFFMAC: u32 = bit(9);
pub const R_AX_SYS_SWR_CTRL1: u32 = 0x0010;
pub const B_AX_SYM_CTRL_SPS_PWMFREQ: u32 = bit(10);
pub const R_AX_SYS_ADIE_PAD_PWR_CTRL: u32 = 0x0018;
pub const B_AX_SYM_PADPDN_WL_PTA_1P3: u32 = bit(6);
pub const B_AX_SYM_PADPDN_WL_RFC_1P3: u32 = bit(5);
pub const R_AX_SYS_ISO_CTRL_EXTEND: u32 = 0x0080;
pub const B_AX_R_SYM_FEN_WLBBGLB_1: u32 = bit(17);
pub const B_AX_R_SYM_FEN_WLBBFUN_1: u32 = bit(16);
pub const R_AX_WLLPS_CTRL: u32 = 0x0090;
pub const SW_LPS_OPTION: u32 = 0x0001A0B2;
pub const R_AX_SCOREBOARD: u32 = 0x00AC;
pub const R_AX_SPS_DIG_ON_CTRL0: u32 = 0x0200;
pub const B_AX_REG_ZCDC_H_MASK: u32 = genmask(18, 17);
pub const R_AX_WLRF_CTRL: u32 = 0x02F0;
pub const B_AX_AFC_AFEDIG: u32 = bit(17);
pub const XTAL_SI_WL_RFC_S0: u32 = 0x80;
pub const XTAL_SI_RF00: u32 = bit(0);
pub const XTAL_SI_WL_RFC_S1: u32 = 0x81;
pub const XTAL_SI_RF10: u32 = bit(0);
pub const XTAL_SI_ANAPAR_WL: u32 = 0x90;
pub const XTAL_SI_SRAM2RFC: u32 = bit(7);
pub const XTAL_SI_GND_SHDN_WL: u32 = bit(6);
pub const XTAL_SI_SHDN_WL: u32 = bit(5);
pub const XTAL_SI_RFC2RF: u32 = bit(4);
pub const XTAL_SI_OFF_EI: u32 = bit(3);
pub const XTAL_SI_OFF_WEI: u32 = bit(2);
pub const XTAL_SI_PON_EI: u32 = bit(1);
pub const XTAL_SI_PON_WEI: u32 = bit(0);

// reg.h / pci.h: what rtw89_pci_ops_deinit writes on the 8852CE.
pub const R_AX_HCI_OPT_CTRL: u32 = 0x0074;
pub const BIT_WAKE_CTRL: u32 = bit(5);
pub const R_AX_HAXI_INIT_CFG1: u32 = 0x1000;
pub const B_AX_STOP_AXI_MST: u32 = bit(17);
pub const B_AX_RXHCI_EN_V1: u32 = bit(15);
pub const B_AX_TXHCI_EN_V1: u32 = bit(7);
pub const R_AX_TXBD_RWPTR_CLR1: u32 = 0x1014;
pub const B_AX_CLR_CH12_IDX: u32 = bit(10);
pub const B_AX_CLR_CH9_IDX: u32 = bit(9);
pub const B_AX_CLR_CH8_IDX: u32 = bit(8);
pub const B_AX_CLR_ACH7_IDX: u32 = bit(7);
pub const B_AX_CLR_ACH6_IDX: u32 = bit(6);
pub const B_AX_CLR_ACH5_IDX: u32 = bit(5);
pub const B_AX_CLR_ACH4_IDX: u32 = bit(4);
pub const B_AX_CLR_ACH3_IDX: u32 = bit(3);
pub const B_AX_CLR_ACH2_IDX: u32 = bit(2);
pub const B_AX_CLR_ACH1_IDX: u32 = bit(1);
pub const B_AX_CLR_ACH0_IDX: u32 = bit(0);
pub const R_AX_TXBD_RWPTR_CLR2_V1: u32 = 0x11C4;
pub const B_AX_CLR_CH11_IDX: u32 = bit(1);
pub const B_AX_CLR_CH10_IDX: u32 = bit(0);
pub const R_AX_RXBD_RWPTR_CLR_V1: u32 = 0x1200;
pub const B_AX_CLR_RPQ_IDX: u32 = bit(1);
pub const B_AX_CLR_RXQ_IDX: u32 = bit(0);
// pci.h: rtw89_pci_ltr_set_v1(false).
pub const R_AX_LTR_DEC_CTRL: u32 = 0x1600;
pub const B_AX_LTR_REQ_DRV: u32 = bit(7);
pub const B_AX_LTR_IDX_DRV_MASK: u32 = genmask(6, 5);
pub const PCIE_LTR_IDX_IDLE: u32 = 3;
pub const B_AX_LTR_DRV_DEC_EN: u32 = bit(4);
pub const B_AX_LTR_FW_DEC_EN: u32 = bit(3);
pub const B_AX_LTR_HW_DEC_EN: u32 = bit(2);
pub const LTR_EN_BITS: u32 = bit(2) | bit(3) | bit(4);
pub const B_AX_LTR_SPACE_IDX_V1_MASK: u32 = genmask(1, 0);
pub const PCI_LTR_SPC_500US: u32 = 2;
pub const R_AX_LTR_CTRL_0: u32 = 0x8410;
pub const B_AX_LTR_IDLE_TIMER_IDX_MASK: u32 = genmask(10, 8);
pub const PCI_LTR_IDLE_TIMER_3_2MS: u32 = 7;
pub const R_AX_LTR_CTRL_1: u32 = 0x8414;
pub const B_AX_LTR_RX1_TH_MASK: u32 = genmask(27, 16);
pub const B_AX_LTR_RX0_TH_MASK: u32 = genmask(11, 0);
pub const R_AX_LTR_LATENCY_IDX0: u32 = 0x1604;
pub const R_AX_LTR_LATENCY_IDX3: u32 = 0x1610;
