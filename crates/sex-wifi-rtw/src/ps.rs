// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Power save: leisure power save (LPS) for a connected station and
//! inactive power save (IPS) while idle, in the order of Linux rtw89 ps.c.
//!
//! LPS (`rtw89_enter_lps` / `rtw89_leave_lps`): the LPS parameters to the
//! firmware (`rtw89_fw_h2c_lps_parm`), the power level when the firmware
//! tracks beacons (`rtw89_fw_h2c_pwr_lvl`), then the power mode change: the
//! PCIe interface paused, the RPWM request and the CPWM answer polled
//! (`rtw89_mac_power_mode_change`), the interrupt masks and the BD index
//! registers switched to their low-power set, the interface resumed. On
//! leave the same backwards, the DM re-init, the "active" LPS parameters,
//! the firmware's leave acknowledgement in the C2H registers, and the poll
//! until the firmware has powered the station's MAC ID back up. The LPS
//! channel info and the RF PS info commands are 802.11be-only and the
//! 8852C has no digital power compensation, so none is sent.
//!
//! IPS (`rtw89_enter_ips` / `rtw89_leave_ips`): the interface removed, then
//! `rtw89_core_stop` (interrupts off, the PCIe deinit, the power-off
//! function of the 8852C, the rings reset); leaving runs the whole start
//! again, the channel, the interface.
//!
//! `Ps` is one bounded stepper over a `Link`: `begin(Op)`, then `advance`
//! until `Done`. `Step::Request` hands the caller what lives elsewhere (TX
//! queues and rings, the DM tracker, the bring-up chain, SER); it calls
//! `pass()` once done. The BT coexistence notifications Linux makes on these
//! paths are requests too (`Request::Btc`): the caller hands them to
//! `coex::Coex` and drains it before `pass()`, as Linux runs coex inside
//! them; `Report` counts them.

use crate::coex::{Notice, Radio};
use crate::h2c::{self, Header};
use crate::hostif_regs as h;
use crate::link::{Link, LinkError, RING_POLL_US};
use crate::pcie::Dma;
use crate::phycap::{C2H_COUNTER_MASK, C2H_POLL_US, C2H_REGS, COUNTER_REG};
use crate::ps_regs as p;
use crate::rfk::poll_tries;
use crate::seq::{s, Op as SeqOp, Progress, Sequence, Step as SeqStep};
use crate::start::{DMA_INTRS, HALT_C2H_INTRS, HIMR1_INTRS, IND_INTRS};
use crate::start_regs as sr;
use crate::Mmio;

const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }
const fn get(word: u32, mask: u32) -> u32 { (word & mask) >> mask.trailing_zeros() }

/// H2C_LPS_PARM_LEN (fw.c).
pub const LPS_PARM_LEN: usize = 8;
/// sizeof(struct rtw89_h2c_pwr_lvl): w0, w1.
pub const PWR_LVL_LEN: usize = 8;
/// RTW89_BCN_TO_VAL_MIN / _MAX and RTW89_DTIM_TO_VAL_MIN (defined inside
/// rtw89_fw_h2c_pwr_lvl).
pub const BCN_TO_VAL_MIN: u8 = 4;
pub const BCN_TO_VAL_MAX: u8 = 64;
pub const DTIM_TO_VAL_MIN: u32 = 7;
/// rtw89_mac_power_mode_change: the CPWM poll delay entering / leaving and
/// the timeout of one try.
pub const CPWM_ENTER_DELAY_US: u32 = 10;
pub const CPWM_LEAVE_DELAY_US: u32 = 150;
pub const CPWM_TIMEOUT_US: u32 = 15000;
/// rtw89_fw_receive_lps_h2c_check: `c2h_info.timeout`.
pub const LEAVE_ACK_TIMEOUT_US: u32 = 5000;
/// rtw89_fw_leave_lps_check: the per-MAC-ID power bits, the poll delay and
/// timeout.
pub const PWR_EN_BIT: u32 = 0xE;
pub const LEAVE_CHECK_POLL_US: u32 = 1000;
pub const LEAVE_CHECK_TIMEOUT_US: u32 = 50000;
/// rtw8852c_pwr_off_func: read_poll_timeout(.., 1000, 20000, ..) on OFFMAC.
pub const OFFMAC_TIMEOUT_US: u32 = 20000;

/// enum rtw89_ps_mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsMode {
    None,
    RfOff,
    ClkGated,
    PwrGated,
}

impl PsMode {
    pub const fn value(self) -> u32 {
        match self {
            PsMode::None => p::RTW89_PS_MODE_NONE,
            PsMode::RfOff => p::RTW89_PS_MODE_RFOFF,
            PsMode::ClkGated => p::RTW89_PS_MODE_CLK_GATED,
            PsMode::PwrGated => p::RTW89_PS_MODE_PWR_GATED,
        }
    }

    /// rtw89_mac_get_req_pwr_state.
    pub const fn req_pwr_state(self) -> u32 {
        match self {
            PsMode::RfOff => p::RTW89_MAC_RPWM_REQ_PWR_STATE_BAND0_RFOFF,
            PsMode::ClkGated => p::RTW89_MAC_RPWM_REQ_PWR_STATE_CLK_GATED,
            PsMode::PwrGated => p::RTW89_MAC_RPWM_REQ_PWR_STATE_PWR_GATED,
            PsMode::None => p::RTW89_MAC_RPWM_REQ_PWR_STATE_ACTIVE,
        }
    }

    /// `chip->low_power_hci_modes & BIT(ps_mode)` of the 8852C (CLK_GATED,
    /// PWR_GATED): the change goes through the HCI pause and mode switch.
    pub const fn with_hci(self) -> bool { matches!(self, PsMode::ClkGated | PsMode::PwrGated) }
}

/// The firmware features power save depends on (`fw_feat_tbl`, 8852C).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    /// NO_DEEP_PS: up to 0.27.33.0.
    pub no_deep_ps: bool,
    /// LPS_DACK_BY_C2H_REG: from 0.27.128.0.
    pub lps_dack_by_c2h_reg: bool,
    /// BEACON_TRACKING: from 0.27.129.1.
    pub beacon_tracking: bool,
}

impl Features {
    pub const fn rtl8852c(major: u8, minor: u8, sub: u8, idx: u8) -> Self {
        let v = (major as u32) << 24 | (minor as u32) << 16 | (sub as u32) << 8 | idx as u32;
        Self {
            no_deep_ps: v <= (27 << 16 | 33 << 8),
            lps_dack_by_c2h_reg: v >= (27 << 16 | 128 << 8),
            beacon_tracking: v >= (27 << 16 | 129 << 8 | 1),
        }
    }

    /// rtw89_update_ps_mode on a PCIe 8852C (`ps_mode_supported` RFOFF,
    /// CLK_GATED, PWR_GATED; no NO_LPS_PG entry for it): power gated,
    /// unless the firmware has no deep PS.
    pub const fn ps_mode(&self) -> PsMode { if self.no_deep_ps { PsMode::None } else { PsMode::PwrGated } }
}

// ---- host commands ----

/// rtw89_fw_h2c_lps_parm's payload: MAC ID 7:0, PS mode 15:8, RLBM 19:16 = 1,
/// smart PS 23:20 = 1, awake interval 31:24 = 1; word 1: the four U-APSD
/// bits 0, last RPWM 15:8.
pub fn lps_parm_payload(mac_id: u8, psmode: u32, lastrpwm: u32) -> [u8; LPS_PARM_LEN] {
    let w0 = mac_id as u32 | (psmode & 0xff) << 8 | 1 << 16 | 1 << 20 | 1 << 24;
    let w1 = (lastrpwm & 0xff) << 8;
    let mut b = [0u8; LPS_PARM_LEN];
    b[..4].copy_from_slice(&w0.to_le_bytes());
    b[4..].copy_from_slice(&w1.to_le_bytes());
    b
}

/// MAC / H2C_CL_MAC_PS / H2C_FUNC_MAC_LPS_PARM. The done ack: none when the
/// firmware answers in the C2H registers, else for "active" only.
pub fn lps_parm_packet(mac_id: u8, psmode: u32, lastrpwm: u32, dack_by_c2h_reg: bool, seq: u8)
    -> [u8; h2c::HEADER_BYTES + LPS_PARM_LEN]
{
    let done_ack = if dack_by_c2h_reg { false } else { psmode == p::RTW89_MAC_AX_PS_MODE_ACTIVE };
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, p::H2C_CL_MAC_PS as u8, p::H2C_FUNC_MAC_LPS_PARM as u8, seq, false, done_ack),
        lps_parm_payload(mac_id, psmode, lastrpwm))
}

/// clamp_t(u8, bcn_timeout, 4, 64): the timeout is cut to a byte first.
pub const fn bcn_to_val(bcn_timeout: u16) -> u8 {
    let v = bcn_timeout as u8;
    if v < BCN_TO_VAL_MIN { BCN_TO_VAL_MIN } else if v > BCN_TO_VAL_MAX { BCN_TO_VAL_MAX } else { v }
}

/// rtw89_fw_h2c_pwr_lvl's payload: MAC ID, beacon timeout value, PS and TRX
/// level 0, DTIM timeout RTW89_DTIM_TO_VAL_MIN; word 1 zero.
pub fn pwr_lvl_payload(mac_id: u8, bcn_timeout: u16) -> [u8; PWR_LVL_LEN] {
    let w0 = put(mac_id as u32, p::RTW89_H2C_PWR_LVL_W0_MACID) | put(bcn_to_val(bcn_timeout) as u32, p::RTW89_H2C_PWR_LVL_W0_BCN_TO_VAL)
        | put(0, p::RTW89_H2C_PWR_LVL_W0_PS_LVL) | put(0, p::RTW89_H2C_PWR_LVL_W0_TRX_LVL)
        | put(DTIM_TO_VAL_MIN, p::RTW89_H2C_PWR_LVL_W0_DTIM_TO_VAL);
    let mut b = [0u8; PWR_LVL_LEN];
    b[..4].copy_from_slice(&w0.to_le_bytes());
    b
}

/// MAC / H2C_CL_MAC_PS / H2C_FUNC_PS_POWER_LEVEL, no acks asked.
pub fn pwr_lvl_packet(mac_id: u8, bcn_timeout: u16, seq: u8) -> [u8; h2c::HEADER_BYTES + PWR_LVL_LEN] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, p::H2C_CL_MAC_PS as u8, p::H2C_FUNC_PS_POWER_LEVEL as u8, seq, false, false),
        pwr_lvl_payload(mac_id, bcn_timeout))
}

// ---- the RPWM / CPWM handshake ----

/// rtw89_mac_send_rpwm's request word from the last R_AX_RPWM value: the
/// toggle bit flipped (every other bit dropped), the state, then either the
/// wake notification or the sequence number (and the ack request below
/// CLK_GATED).
pub const fn rpwm_request(last: u16, state: u32, seq: u8, notify_wake: bool) -> u16 {
    let mut v = (p::PS_RPWM_TOGGLE & !(last as u32)) | (state & p::PS_RPWM_STATE);
    if notify_wake {
        v |= p::PS_RPWM_NOTIFY_WAKE;
    } else {
        v |= put(seq as u32, p::PS_RPWM_SEQ_NUM);
        if state < p::RTW89_MAC_RPWM_REQ_PWR_STATE_CLK_GATED { v |= p::PS_RPWM_ACK; }
    }
    v as u16
}

/// rtw89_mac_check_cpwm_state, with its side effect: the CPWM sequence
/// number moves on whenever the answer's response number matches.
pub fn check_cpwm(m: &mut impl Mmio, state: u32, rpwm_seq: u8, cpwm_seq: &mut u8) -> bool {
    let request_deep = state >= p::RTW89_MAC_RPWM_REQ_PWR_STATE_CLK_GATED;
    let in_deep = m.read32(p::R_AX_LDM) & p::B_AX_EN_32K != 0;
    if request_deep != in_deep { return false; }
    if request_deep { return true; }
    let rsp = get(m.read16(p::R_AX_PCIE_CRPWM) as u32, p::PS_CPWM_RSP_SEQ_NUM) as u8;
    if rsp != rpwm_seq { return false; }
    *cpwm_seq = (*cpwm_seq + 1) & p::CPWM_SEQ_NUM_MAX as u8;
    if get(m.read16(p::R_AX_PCIE_CRPWM) as u32, p::PS_CPWM_SEQ_NUM) as u8 != *cpwm_seq { return false; }
    get(m.read16(p::R_AX_PCIE_CRPWM) as u32, p::PS_CPWM_STATE) == state
}

/// The PCIe interrupt masks (`ind_intrs`, `halt_c2h_intrs`, `intrs[0]`,
/// `intrs[1]`): rtw89_pci_default_intr_mask_v1 or, in low-power mode,
/// rtw89_pci_low_power_intr_mask_v1.
pub const fn intr_masks(low_power: bool) -> [u32; 4] {
    if low_power {
        [sr::HS1ISR_IND_INT_EN | sr::HS0ISR_IND_INT_EN, sr::HALT_C2H_INT_EN | sr::WDT_TIMEOUT_INT_EN, 0, sr::GPIO18_INT_EN]
    } else {
        [IND_INTRS, HALT_C2H_INTRS, DMA_INTRS, HIMR1_INTRS]
    }
}

/// rtw89_pci_enable_intr_v1's registers, in its order.
pub const INTR_REGS: [u32; 4] = [sr::PCIE_HIMR00_V1, sr::HIMR0, sr::HAXI_HIMR00, sr::HIMR1];

// ---- the IPS power-off path ----

const XS: u8 = p::XTAL_SI_ANAPAR_WL as u8;

/// rtw8852c_pwr_off_func on PCIe, then rtw89_mac_power_switch(false)'s
/// scoreboard notification (MAC_AX_NOTIFY_PWR_MAJOR to `btc_sb` + 3).
pub const POWER_OFF: &[SeqStep] = &[
    s("xtal rfc2rf", SeqOp::Xtal(XS, p::XTAL_SI_RFC2RF as u8, p::XTAL_SI_RFC2RF as u8)),
    s("xtal off ei", SeqOp::Xtal(XS, 0, p::XTAL_SI_OFF_EI as u8)),
    s("xtal off wei", SeqOp::Xtal(XS, 0, p::XTAL_SI_OFF_WEI as u8)),
    s("xtal rf00", SeqOp::Xtal(p::XTAL_SI_WL_RFC_S0 as u8, 0, p::XTAL_SI_RF00 as u8)),
    s("xtal rf10", SeqOp::Xtal(p::XTAL_SI_WL_RFC_S1 as u8, 0, p::XTAL_SI_RF10 as u8)),
    s("xtal sram2rfc", SeqOp::Xtal(XS, p::XTAL_SI_SRAM2RFC as u8, p::XTAL_SI_SRAM2RFC as u8)),
    s("xtal pon ei", SeqOp::Xtal(XS, 0, p::XTAL_SI_PON_EI as u8)),
    s("xtal pon wei", SeqOp::Xtal(XS, 0, p::XTAL_SI_PON_WEI as u8)),
    s("wlan on", SeqOp::Set(p::R_AX_SYS_PW_CTRL, p::B_AX_EN_WLON)),
    s("afe dig off", SeqOp::Clear(p::R_AX_WLRF_CTRL, p::B_AX_AFC_AFEDIG)),
    s("bb reset", SeqOp::Clear8(p::R_AX_SYS_FUNC_EN, (p::B_AX_FEN_BB_GLB_RSTN | p::B_AX_FEN_BBRSTB) as u8)),
    s("bb1 off", SeqOp::Clear(p::R_AX_SYS_ISO_CTRL_EXTEND, p::B_AX_R_SYM_FEN_WLBBGLB_1 | p::B_AX_R_SYM_FEN_WLBBFUN_1)),
    s("rfc pad off", SeqOp::Clear(p::R_AX_SYS_ADIE_PAD_PWR_CTRL, p::B_AX_SYM_PADPDN_WL_RFC_1P3)),
    s("xtal shdn", SeqOp::Xtal(XS, 0, p::XTAL_SI_SHDN_WL as u8)),
    s("pta pad off", SeqOp::Clear(p::R_AX_SYS_ADIE_PAD_PWR_CTRL, p::B_AX_SYM_PADPDN_WL_PTA_1P3)),
    s("xtal gnd shdn", SeqOp::Xtal(XS, 0, p::XTAL_SI_GND_SHDN_WL as u8)),
    s("mac off", SeqOp::Set(p::R_AX_SYS_PW_CTRL, p::B_AX_APFM_OFFMAC)),
    s("wait mac off", SeqOp::WaitClear(p::R_AX_SYS_PW_CTRL, p::B_AX_APFM_OFFMAC, OFFMAC_TIMEOUT_US)),
    s("sw lps option", SeqOp::Write(p::R_AX_WLLPS_CTRL, p::SW_LPS_OPTION)),
    s("a-die xtal on", SeqOp::Clear(p::R_AX_SYS_PW_CTRL, p::B_AX_XTAL_OFF_A_DIE)),
    s("sps pwm freq", SeqOp::Set(p::R_AX_SYS_SWR_CTRL1, p::B_AX_SYM_CTRL_SPS_PWMFREQ)),
    s("zcdc h", SeqOp::Field(p::R_AX_SPS_DIG_ON_CTRL0, p::B_AX_REG_ZCDC_H_MASK, 0x3 << 17)),
    s("sw lps", SeqOp::Set(p::R_AX_SYS_PW_CTRL, p::B_AX_APFM_SWLPS)),
    s("tell bt", SeqOp::Write8(p::R_AX_SCOREBOARD + 3, p::MAC_AX_NOTIFY_PWR_MAJOR as u8)),
];

/// rtw89_pci_ops_deinit after the LTR: rtw89_pci_ctrl_dma_all(false) (I/O
/// stop, then TX/RX HCI off) and rtw89_pci_clr_idx_all_ax for the 8852C.
pub const HCI_DEINIT_DMA: &[SeqStep] = &[
    s("stop axi", SeqOp::Set(p::R_AX_HAXI_INIT_CFG1, p::B_AX_STOP_AXI_MST)),
    s("hci dma off", SeqOp::Clear(p::R_AX_HAXI_INIT_CFG1, p::B_AX_RXHCI_EN_V1 | p::B_AX_TXHCI_EN_V1)),
    s("clear tx indexes", SeqOp::Set(p::R_AX_TXBD_RWPTR_CLR1, p::B_AX_CLR_ACH0_IDX | p::B_AX_CLR_ACH1_IDX | p::B_AX_CLR_ACH2_IDX
        | p::B_AX_CLR_ACH3_IDX | p::B_AX_CLR_CH8_IDX | p::B_AX_CLR_CH9_IDX | p::B_AX_CLR_CH12_IDX | p::B_AX_CLR_ACH4_IDX
        | p::B_AX_CLR_ACH5_IDX | p::B_AX_CLR_ACH6_IDX | p::B_AX_CLR_ACH7_IDX)),
    s("clear ch10/11 indexes", SeqOp::Set(p::R_AX_TXBD_RWPTR_CLR2_V1, p::B_AX_CLR_CH10_IDX | p::B_AX_CLR_CH11_IDX)),
    s("clear rx indexes", SeqOp::Set(p::R_AX_RXBD_RWPTR_CLR_V1, p::B_AX_CLR_RXQ_IDX | p::B_AX_CLR_RPQ_IDX)),
];

/// rtw89_pci_ltr_set_v1(false) on a device whose LTR is enabled (the
/// caller checks): `Err` with the value read when a register is dead
/// (Linux returns -EINVAL there, which the deinit ignores).
pub fn ltr_off(m: &mut impl Mmio) -> Result<(), u32> {
    let dead = |v: u32| v == 0xffff_ffff || v == 0xeaea_eaea;
    let mut dec_ctrl = 0;
    for reg in [p::R_AX_LTR_CTRL_0, p::R_AX_LTR_CTRL_1, p::R_AX_LTR_DEC_CTRL, p::R_AX_LTR_LATENCY_IDX3, p::R_AX_LTR_LATENCY_IDX0] {
        let v = m.read32(reg);
        if dead(v) { return Err(v); }
        if reg == p::R_AX_LTR_DEC_CTRL { dec_ctrl = v; }
    }
    dec_ctrl &= !(p::LTR_EN_BITS | p::B_AX_LTR_IDX_DRV_MASK | p::B_AX_LTR_HW_DEC_EN);
    dec_ctrl |= put(p::PCIE_LTR_IDX_IDLE, p::B_AX_LTR_IDX_DRV_MASK) | p::B_AX_LTR_REQ_DRV;
    dec_ctrl = (dec_ctrl & !p::B_AX_LTR_SPACE_IDX_V1_MASK) | put(p::PCI_LTR_SPC_500US, p::B_AX_LTR_SPACE_IDX_V1_MASK);
    let v = m.read32(p::R_AX_LTR_CTRL_0);
    m.write32(p::R_AX_LTR_CTRL_0, (v & !p::B_AX_LTR_IDLE_TIMER_IDX_MASK) | put(p::PCI_LTR_IDLE_TIMER_3_2MS, p::B_AX_LTR_IDLE_TIMER_IDX_MASK));
    let v = m.read32(p::R_AX_LTR_CTRL_1);
    m.write32(p::R_AX_LTR_CTRL_1, (v & !p::B_AX_LTR_RX0_TH_MASK) | put(sr::LTR_RX_TH, p::B_AX_LTR_RX0_TH_MASK));
    let v = m.read32(p::R_AX_LTR_CTRL_1);
    m.write32(p::R_AX_LTR_CTRL_1, (v & !p::B_AX_LTR_RX1_TH_MASK) | put(sr::LTR_RX_TH, p::B_AX_LTR_RX1_TH_MASK));
    m.write32(p::R_AX_LTR_DEC_CTRL, dec_ctrl);
    m.write32(p::R_AX_LTR_LATENCY_IDX3, sr::LTR_LATENCY_IDX3_VAL);
    m.write32(p::R_AX_LTR_LATENCY_IDX0, sr::LTR_LATENCY_IDX0_VAL);
    Ok(())
}

// ---- the stepper ----

/// What to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// rtw89_enter_lps for the station interface. `bcn_timeout` is
    /// `bcn_track->bcn_timeout` (for the power level command);
    /// `p2p_client` keeps the power mode as it is.
    EnterLps { mac_id: u8, bcn_timeout: u16, p2p_client: bool },
    /// rtw89_leave_lps; `station` is false for an interface that is neither
    /// a station nor a P2P client (no LPS commands then).
    LeaveLps { mac_id: u8, station: bool },
    /// rtw89_leave_ps_mode: only the power mode back to active (before a
    /// register access from mac80211 ops, the CFO work, coex).
    LeavePsMode,
    /// rtw89_enter_ips, for an interface added (`vif`) or none.
    EnterIps { vif: bool },
    /// rtw89_leave_ips.
    LeaveIps { vif: bool },
}

/// Something the caller runs for `Ps`, then calls `Ps::pass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// `hci.paused = true` around the power mode change: stop queueing TX
    /// (ieee80211_stop_queues, flush the TXQ work, wake the queues); frames
    /// written meanwhile are kicked on `ResumeTx`.
    PauseTx,
    /// rtw89_pci_switch_bd_idx_addr for the data rings:
    /// `tx::Tx::set_low_power(low_power)` (the firmware-command and RX rings
    /// of the `Link` are switched by `Ps`).
    SwitchTxRings { low_power: bool },
    /// rtw89_pci_tx_kick_off_pending and `hci.paused = false`; `poll_rx`:
    /// leaving, napi_schedule (read the RX rings now).
    ResumeTx { poll_rx: bool },
    /// rtw89_phy_dm_reinit: `track::Track::dm_reinit`.
    DmReinit,
    /// rtw89_ser_notify(MAC_AX_ERR_ASSERTION).
    SerAssert,
    /// rtw89_mac_vif_deinit: role maintain "remove", the CAM deinit and the
    /// CAM command "remove".
    VifDeinit,
    /// rtw89_core_stop up to the flush: RUNNING cleared, the works (track,
    /// track PS, CFO, ...) cancelled.
    StopCore,
    /// rtw89_hci_flush_queues and rtw89_mac_flush_txq, dropping.
    FlushTx,
    /// rtw89_hci_reset: the rings' software state reset, everything queued
    /// released (`Link` and `tx::Tx` are built again on leave).
    ResetRings,
    /// rtw89_core_start: power on, firmware download, MAC init, start
    /// (`power`, `boot`, `start`).
    CoreStart,
    /// rtw89_set_channel (`channel`).
    SetChannel,
    /// rtw89_mac_vif_init (`vif::AddInterface`).
    VifInit,
    /// A coex notification (`coex::Coex::radio_state` / `power_off`).
    Btc(crate::coex::Notice),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    More { wait_us: u32 },
    Request(Request),
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// An operation is in progress.
    Busy,
    Link(LinkError),
}

/// Counts for the log, and the coex notifications Linux makes here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub lps_parm_sent: u32,
    pub pwr_lvl_sent: u32,
    pub rpwm_sent: u32,
    pub cpwm_checks: u32,
    /// Tries of the RPWM request that got no matching CPWM answer.
    pub cpwm_try_failures: u32,
    pub ser_asserts: u32,
    pub leave_ack_timeouts: u32,
    pub leave_ack_mismatches: u32,
    pub leave_check_timeouts: u32,
    pub ltr_dead: u32,
    /// The power-off step that failed (an XTAL SI write or the OFFMAC wait).
    pub power_off_failed: Option<crate::seq::Error>,
    /// rtw89_btc_ntfy_radio_state(BTC_RFCTRL_FW_CTRL / WL_ON / WL_OFF).
    pub btc_radio_fw_ctrl: u32,
    pub btc_radio_wl_on: u32,
    pub btc_radio_wl_off: u32,
    /// rtw89_btc_ntfy_poweroff.
    pub btc_poweroff: u32,
}

/// One action of an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    LpsParm { mac_id: u8, active: bool },
    PwrLvl { mac_id: u8, bcn_timeout: u16 },
    /// rtw89_ps_power_mode_change (with the HCI part when the mode wants it).
    PowerChange { enter: bool },
    DmReinit,
    LeaveAck { mac_id: u8 },
    LeaveCheck { mac_id: u8 },
    Ask(Request),
    IntrOff,
    HciWakeOff,
    LtrOff,
    HciDeinitDma,
    PowerOff,
    /// The flags and counters `rtw89_mac_power_switch(false)` and the
    /// firmware download leave.
    PoweredOff,
    PoweredOn,
    ClearInactive,
}

/// The parts of a power mode change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pc {
    Pause,
    IntrOff,
    Rpwm,
    Switch,
    SwitchTx,
    IntrOn,
    Resume,
}

const PLAN: usize = 16;

pub struct Ps {
    pub features: Features,
    pub mode: PsMode,
    /// The device's LTR is enabled (as `start::Config::ltr_enabled`).
    pub ltr_enabled: bool,
    /// RTW89_FLAG_LEISURE_PS.
    leisure: bool,
    /// RTW89_FLAG_LOW_POWER_MODE.
    low_power: bool,
    /// RTW89_FLAG_INACTIVE_PS.
    inactive: bool,
    /// RTW89_FLAG_POWERON.
    power_on: bool,
    rpwm_seq: u8,
    cpwm_seq: u8,
    /// `fw_info->c2h_counter`, shared with the other register messages.
    c2h_counter: u8,
    hang_cnt: u32,
    plan: [Option<Act>; PLAN],
    at: usize,
    /// The power mode change in progress.
    pc: Option<(bool, Pc)>,
    tries: u32,
    polls_left: u32,
    seq: Option<Sequence>,
    waiting: bool,
    pub report: Report,
}

impl Ps {
    /// For a chip that has just been started: firmware running, ACTIVE,
    /// the RPWM / CPWM numbers as the download leaves them, the C2H counter
    /// where the register messages so far left it (`phycap::Phycap::c2h_counter`).
    pub fn new(features: Features, ltr_enabled: bool, c2h_counter: u8) -> Self {
        Self { features, mode: features.ps_mode(), ltr_enabled, leisure: false, low_power: false, inactive: false,
            power_on: true, rpwm_seq: p::RPWM_SEQ_NUM_MAX as u8, cpwm_seq: p::CPWM_SEQ_NUM_MAX as u8, c2h_counter,
            hang_cnt: 0, plan: [None; PLAN], at: 0, pc: None, tries: 0, polls_left: 0, seq: None, waiting: false,
            report: Report::default() }
    }

    pub fn leisure(&self) -> bool { self.leisure }
    pub fn low_power(&self) -> bool { self.low_power }
    pub fn inactive(&self) -> bool { self.inactive }
    pub fn power_on(&self) -> bool { self.power_on }
    pub fn rpwm_seq(&self) -> u8 { self.rpwm_seq }
    pub fn cpwm_seq(&self) -> u8 { self.cpwm_seq }
    pub fn c2h_counter(&self) -> u8 { self.c2h_counter }
    pub fn hang_cnt(&self) -> u32 { self.hang_cnt }
    pub fn busy(&self) -> bool { self.at < PLAN && self.plan[self.at].is_some() }

    /// Starts an operation. The flag tests Linux makes first are made here:
    /// an operation with nothing to do plans nothing (`advance` is `Done`).
    pub fn begin(&mut self, op: Op) -> Result<(), Error> {
        if self.busy() { return Err(Error::Busy); }
        let mut plan: [Option<Act>; PLAN] = [None; PLAN];
        let mut n = 0;
        let mut add = |a: Act| { plan[n] = Some(a); n += 1; };
        match op {
            Op::EnterLps { mac_id, bcn_timeout, p2p_client } => {
                if !self.leisure {
                    self.leisure = true;
                    // __rtw89_enter_lps_link.
                    self.report.btc_radio_fw_ctrl += 1;
                    add(Act::Ask(Request::Btc(Notice::Radio(Radio::FwCtrl))));
                    add(Act::LpsParm { mac_id, active: false });
                    if self.features.beacon_tracking { add(Act::PwrLvl { mac_id, bcn_timeout }); }
                    // rtw89_fw_h2c_rf_ps_info, rtw89_fw_h2c_lps_ch_ml_info_routing:
                    // 802.11be only. __rtw89_enter_ps_mode:
                    if !p2p_client && self.mode != PsMode::None && !self.low_power {
                        self.low_power = true;
                        add(Act::PowerChange { enter: true });
                    }
                }
            }
            Op::LeaveLps { mac_id, station } => {
                if self.leisure {
                    self.leisure = false;
                    if self.mode != PsMode::None && self.low_power {
                        self.low_power = false;
                        add(Act::PowerChange { enter: false });
                    }
                    add(Act::DmReinit);
                    if station {
                        add(Act::LpsParm { mac_id, active: true });
                        if self.features.lps_dack_by_c2h_reg { add(Act::LeaveAck { mac_id }); }
                        add(Act::LeaveCheck { mac_id });
                        self.report.btc_radio_wl_on += 1;
                        add(Act::Ask(Request::Btc(Notice::Radio(Radio::WlOn))));
                        // rtw89_chip_digital_pwr_comp: none on the 8852C.
                    }
                    // rtw89_fw_h2c_init_trx_protect: 802.11be only.
                }
            }
            Op::LeavePsMode => {
                if self.mode != PsMode::None && self.low_power {
                    self.low_power = false;
                    add(Act::PowerChange { enter: false });
                }
            }
            Op::EnterIps { vif } => {
                // hal->disabled_dm_bitmap has no INACTIVE_PS bit here.
                self.inactive = true;
                if self.power_on {
                    if vif { add(Act::Ask(Request::VifDeinit)); }
                    // rtw89_core_stop (rtw89_tas_fw_timer_enable(false): TAS
                    // is not enabled by this driver).
                    self.report.btc_radio_wl_off += 1;
                    add(Act::Ask(Request::Btc(Notice::Radio(Radio::WlOff))));
                    add(Act::Ask(Request::StopCore));
                    self.report.btc_poweroff += 1;
                    add(Act::Ask(Request::Btc(Notice::PowerOff)));
                    add(Act::Ask(Request::FlushTx));
                    add(Act::IntrOff);
                    add(Act::HciWakeOff);
                    add(Act::LtrOff);
                    add(Act::HciDeinitDma);
                    // rtw89_mac_pwr_off: rtw89_mac_set_vcore_reset does
                    // nothing (thermal_prot_vlv stays 0 here); the power
                    // switch leaves the low-power mode first.
                    if self.mode != PsMode::None && self.low_power {
                        self.low_power = false;
                        add(Act::PowerChange { enter: false });
                    }
                    add(Act::PowerOff);
                    add(Act::PoweredOff);
                    add(Act::Ask(Request::ResetRings));
                }
            }
            Op::LeaveIps { vif } => {
                if !self.power_on {
                    add(Act::Ask(Request::CoreStart));
                    add(Act::PoweredOn);
                    add(Act::Ask(Request::SetChannel));
                    if vif { add(Act::Ask(Request::VifInit)); }
                    add(Act::ClearInactive);
                }
            }
        }
        self.plan = plan;
        self.at = 0;
        self.pc = None;
        self.waiting = false;
        Ok(())
    }
}

impl Ps {
    fn act(&self) -> Option<Act> { if self.at < PLAN { self.plan[self.at] } else { None } }

    fn next(&mut self) {
        self.at += 1;
        self.pc = None;
        self.waiting = false;
        self.seq = None;
    }

    /// A hang of the firmware's PS handling: rtw89_ser_notify once
    /// RTW89_PS_HANG_MAX_CNT is reached.
    fn hang(&mut self) -> bool {
        self.hang_cnt += 1;
        self.hang_cnt >= p::RTW89_PS_HANG_MAX_CNT
    }

    /// The caller did what the last `Step::Request` asked.
    pub fn pass(&mut self) {
        match (self.act(), self.pc) {
            (Some(Act::PowerChange { enter }), Some((_, Pc::Pause))) => self.pc = Some((enter, Pc::IntrOff)),
            // The SER request after the last try (with the HCI part).
            (Some(Act::PowerChange { enter }), Some((_, Pc::Rpwm))) => self.pc = Some((enter, Pc::Switch)),
            (Some(Act::PowerChange { enter }), Some((_, Pc::SwitchTx))) => self.pc = Some((enter, Pc::IntrOn)),
            (Some(Act::PowerChange { .. }), Some((_, Pc::Resume))) => self.next(),
            (Some(Act::PowerChange { .. }), _) => {}
            // The SER request after a failed acknowledgement or leave check.
            (Some(Act::LeaveAck { .. } | Act::LeaveCheck { .. }), _) if self.waiting => self.next(),
            (Some(Act::Ask(_) | Act::DmReinit), _) => self.next(),
            _ => {}
        }
    }

    /// Runs the operation until it waits, asks, or is done.
    pub fn advance(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, link: &mut Link, now_us: u64) -> Result<Step, Error> {
        loop {
            let Some(act) = self.act() else {
                self.plan = [None; PLAN];
                self.at = 0;
                return Ok(Step::Done);
            };
            match act {
                Act::LpsParm { mac_id, active } => {
                    let (mode, last) = if active { (p::RTW89_MAC_AX_PS_MODE_ACTIVE, p::RTW89_LAST_RPWM_ACTIVE) }
                        else { (p::RTW89_MAC_AX_PS_MODE_LEGACY, p::RTW89_LAST_RPWM_PS) };
                    let pk = lps_parm_packet(mac_id, mode, last, self.features.lps_dack_by_c2h_reg, link.seq);
                    if !link.send(m, dma, now_us, &pk).map_err(Error::Link)? { return Ok(Step::More { wait_us: RING_POLL_US }); }
                    self.report.lps_parm_sent += 1;
                    self.next();
                }
                Act::PwrLvl { mac_id, bcn_timeout } => {
                    let pk = pwr_lvl_packet(mac_id, bcn_timeout, link.seq);
                    if !link.send(m, dma, now_us, &pk).map_err(Error::Link)? { return Ok(Step::More { wait_us: RING_POLL_US }); }
                    self.report.pwr_lvl_sent += 1;
                    self.next();
                }
                Act::PowerChange { enter } => {
                    if let Some(step) = self.power_change(m, link, enter)? { return Ok(step); }
                }
                Act::DmReinit => return Ok(Step::Request(Request::DmReinit)),
                Act::LeaveAck { mac_id } => {
                    if self.waiting { return Ok(Step::Request(Request::SerAssert)); }
                    if self.polls_left == 0 { self.polls_left = poll_tries(C2H_POLL_US, LEAVE_ACK_TIMEOUT_US); }
                    self.polls_left -= 1;
                    let ok = if m.read8(h::R_AX_C2HREG_CTRL_V1) == 0 {
                        if self.polls_left > 0 { return Ok(Step::More { wait_us: C2H_POLL_US }); }
                        self.report.leave_ack_timeouts += 1;
                        false
                    } else {
                        // rtw89_fw_read_c2h_reg.
                        let mut w = [0u32; 4];
                        for (reg, w) in C2H_REGS.iter().zip(w.iter_mut()) { *w = m.read32(*reg); }
                        m.write8(h::R_AX_C2HREG_CTRL_V1, 0);
                        self.c2h_counter = self.c2h_counter.wrapping_add(1);
                        let v = m.read8(COUNTER_REG);
                        m.write8(COUNTER_REG, (v & !C2H_COUNTER_MASK) | ((self.c2h_counter << C2H_COUNTER_MASK.trailing_zeros()) & C2H_COUNTER_MASK));
                        let good = get(w[0], p::RTW89_C2HREG_PS_LEAVE_ACK_MACID) == mac_id as u32
                            && get(w[1], p::RTW89_C2HREG_PS_LEAVE_ACK_RET) == 0;
                        if !good { self.report.leave_ack_mismatches += 1; }
                        good
                    };
                    self.polls_left = 0;
                    if ok {
                        self.hang_cnt = 0;
                        self.next();
                    } else if self.hang() {
                        self.report.ser_asserts += 1;
                        self.waiting = true;
                        return Ok(Step::Request(Request::SerAssert));
                    } else {
                        self.next();
                    }
                }
                Act::LeaveCheck { mac_id } => {
                    if self.waiting { return Ok(Step::Request(Request::SerAssert)); }
                    if self.polls_left == 0 { self.polls_left = poll_tries(LEAVE_CHECK_POLL_US, LEAVE_CHECK_TIMEOUT_US); }
                    self.polls_left -= 1;
                    let mask = PWR_EN_BIT.checked_shl(4 * mac_id as u32).unwrap_or(0);
                    if m.read32(p::R_AX_PPWRBIT_SETTING) & mask == 0 {
                        self.polls_left = 0;
                        self.hang_cnt = 0;
                        self.next();
                        continue;
                    }
                    if self.polls_left > 0 { return Ok(Step::More { wait_us: LEAVE_CHECK_POLL_US }); }
                    self.report.leave_check_timeouts += 1;
                    if self.hang() {
                        self.report.ser_asserts += 1;
                        self.waiting = true;
                        return Ok(Step::Request(Request::SerAssert));
                    }
                    self.next();
                }
                Act::Ask(r) => return Ok(Step::Request(r)),
                Act::IntrOff => {
                    // rtw89_pci_ops_stop: rtw89_pci_disable_intr_v1.
                    m.write32(sr::PCIE_HIMR00_V1, 0);
                    self.next();
                }
                Act::HciWakeOff => {
                    // rtw89_pci_power_wake_ax(false).
                    let v = m.read32(p::R_AX_HCI_OPT_CTRL);
                    m.write32(p::R_AX_HCI_OPT_CTRL, v & !p::BIT_WAKE_CTRL);
                    self.next();
                }
                Act::LtrOff => {
                    if self.ltr_enabled && ltr_off(m).is_err() { self.report.ltr_dead += 1; }
                    self.next();
                }
                Act::HciDeinitDma | Act::PowerOff => {
                    let steps = if act == Act::PowerOff { POWER_OFF } else { HCI_DEINIT_DMA };
                    let seq = self.seq.get_or_insert_with(|| Sequence::new(steps));
                    match seq.advance(m, now_us) {
                        Ok(Progress::More { wait_us }) => return Ok(Step::More { wait_us }),
                        Ok(Progress::Done) => self.next(),
                        Err(e) => {
                            // rtw89_mac_power_switch returns at the failing
                            // step with the flags as they were; rtw89_core_stop
                            // ignores it and resets the rings.
                            self.report.power_off_failed = Some(e);
                            self.next();
                            if self.act() == Some(Act::PoweredOff) { self.next(); }
                        }
                    }
                }
                Act::PoweredOff => {
                    self.power_on = false;
                    self.next();
                }
                Act::PoweredOn => {
                    // rtw89_fw_download's resets; the core start has run.
                    self.power_on = true;
                    self.rpwm_seq = p::RPWM_SEQ_NUM_MAX as u8;
                    self.cpwm_seq = p::CPWM_SEQ_NUM_MAX as u8;
                    self.c2h_counter = 0;
                    self.next();
                }
                Act::ClearInactive => {
                    self.inactive = false;
                    self.next();
                }
            }
        }
    }

    /// rtw89_ps_power_mode_change: `Ok(Some(step))` to return, `Ok(None)`
    /// once the change is over (the plan has moved on).
    fn power_change(&mut self, m: &mut impl Mmio, link: &mut Link, enter: bool) -> Result<Option<Step>, Error> {
        let hci = self.mode.with_hci();
        let pc = match self.pc {
            Some((_, pc)) => pc,
            None => {
                let first = if hci { Pc::Pause } else { Pc::Rpwm };
                self.pc = Some((enter, first));
                self.tries = 0;
                self.polls_left = 0;
                first
            }
        };
        match pc {
            Pc::Pause => Ok(Some(Step::Request(Request::PauseTx))),
            Pc::IntrOff => {
                // rtw89_hci_pause(true): rtw89_pci_disable_intr_v1.
                m.write32(sr::PCIE_HIMR00_V1, 0);
                self.pc = Some((enter, Pc::Rpwm));
                Ok(None)
            }
            Pc::Rpwm => {
                let state = if enter { self.mode.req_pwr_state() } else { p::RTW89_MAC_RPWM_REQ_PWR_STATE_ACTIVE };
                let delay = if enter { CPWM_ENTER_DELAY_US } else { CPWM_LEAVE_DELAY_US };
                if self.polls_left == 0 {
                    // rtw89_mac_send_rpwm.
                    let last = m.read16(p::R_AX_RPWM);
                    self.rpwm_seq = (self.rpwm_seq + 1) & p::RPWM_SEQ_NUM_MAX as u8;
                    m.write16(p::R_AX_PCIE_HRPWM_V1, rpwm_request(last, state, self.rpwm_seq, false));
                    self.report.rpwm_sent += 1;
                    self.polls_left = poll_tries(delay, CPWM_TIMEOUT_US);
                }
                self.polls_left -= 1;
                self.report.cpwm_checks += 1;
                let after = if hci { Pc::Switch } else { Pc::Resume };
                if check_cpwm(m, state, self.rpwm_seq, &mut self.cpwm_seq) {
                    self.polls_left = 0;
                    self.pc = Some((enter, after));
                    return Ok(None);
                }
                if self.polls_left > 0 { return Ok(Some(Step::More { wait_us: delay })); }
                self.report.cpwm_try_failures += 1;
                self.tries += 1;
                if self.tries < p::RPWM_TRY_CNT { return Ok(None); }
                // The last try: rtw89_ser_notify, and the change goes on.
                self.report.ser_asserts += 1;
                if !hci { self.pc = Some((enter, Pc::Resume)); }
                Ok(Some(Step::Request(Request::SerAssert)))
            }
            Pc::Switch => {
                // rtw89_hci_switch_mode: the masks follow `low_power` (set
                // in IntrOn); the BD index registers move.
                link.ring.low_power = enter;
                link.rxq.ring.low_power = enter;
                self.pc = Some((enter, Pc::SwitchTx));
                Ok(Some(Step::Request(Request::SwitchTxRings { low_power: enter })))
            }
            Pc::SwitchTx => Ok(Some(Step::Request(Request::SwitchTxRings { low_power: enter }))),
            Pc::IntrOn => {
                // rtw89_hci_pause(false): rtw89_pci_enable_intr_v1.
                for (reg, v) in INTR_REGS.iter().zip(intr_masks(enter)) { m.write32(*reg, v); }
                self.pc = Some((enter, Pc::Resume));
                Ok(None)
            }
            Pc::Resume => {
                if !hci {
                    // Without the HCI part nothing is paused.
                    self.next();
                    return Ok(None);
                }
                Ok(Some(Step::Request(Request::ResumeTx { poll_rx: !enter })))
            }
        }
    }
}
