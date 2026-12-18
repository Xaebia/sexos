// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! QoS and aggregation on the chip side, as rtw89 does it for mac80211's
//! calls on an 802.11ax chip:
//!
//! - `conf_tx` (`rtw89_ops_conf_tx` -> `__rtw89_conf_tx`): the EDCA
//!   parameters of one access category as a firmware command
//!   (`____rtw89_conf_tx_edca`, `rtw89_fw_h2c_set_edca`), then, when the AP
//!   sent MU EDCA parameters, the MU EDCA register of that category and the
//!   MU EDCA switch (`____rtw89_conf_tx_mu_edca`,
//!   `rtw89_mac_set_hw_muedca_ctrl`).
//! - `ampdu_action` (`rtw89_ops_ampdu_action`): RX start / stop as a BA CAM
//!   command (`rtw89_fw_h2c_ba_cam`, the 8852C's `RTW89_BACAM_V0_EXT`
//!   layout) with the static entry allocator
//!   (`rtw89_core_acquire_sta_ba_entry` / `_release_`); TX operational /
//!   stop as the rate adaptation's A-MPDU limit
//!   (`rtw89_phy_ra_recalc_agg_limit`). The 8852C has no
//!   `h2c_ampdu_cmac_tbl`, so TX needs no command.
//!
//! mac80211's access categories are numbered VO 0, VI 1, BE 2, BK 3
//! (`enum ieee80211_ac_numbers`).

use crate::h2c::{self, Header, BACAM_NUM, BA_CAM_LEN, CAT_MAC, CLASS_BA_CAM, FUNC_MAC_BA_CAM, HEADER_BYTES};
use crate::hostif_regs as h;
use crate::join_regs as j;
use crate::seq::Op;
use crate::Mmio;

const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

/// fw.c: H2C_EDCA_LEN.
pub const EDCA_LEN: usize = 12;
/// IEEE80211_NUM_ACS, IEEE80211_NUM_TIDS.
pub const NUM_ACS: usize = 4;
pub const NUM_TIDS: usize = 16;
/// enum ieee80211_ac_numbers.
pub const AC_VO: usize = 0;
pub const AC_VI: usize = 1;
pub const AC_BE: usize = 2;
pub const AC_BK: usize = 3;

/// mac80211.c `ac_to_fw_idx`: the firmware's AC numbers.
pub const AC_TO_FW_IDX: [u8; NUM_ACS] = [3, 2, 0, 1];
/// mac80211.c `ac_to_mu_edca_param` for the AX generation.
pub const AC_TO_MU_EDCA_PARAM: [u32; NUM_ACS] =
    [j::R_AX_MUEDCA_VO_PARAM_0, j::R_AX_MUEDCA_VI_PARAM_0, j::R_AX_MUEDCA_BE_PARAM_0, j::R_AX_MUEDCA_BK_PARAM_0];

/// `struct ieee80211_he_mu_edca_param_ac_rec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MuEdcaRec {
    pub aifsn: u8,
    pub ecw_min_max: u8,
    pub mu_edca_timer: u8,
}

/// `struct ieee80211_tx_queue_params` (the fields rtw89 reads).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TxQueueParams {
    /// In units of 32 us.
    pub txop: u16,
    pub cw_min: u16,
    pub cw_max: u16,
    pub aifs: u8,
    pub acm: bool,
    pub uapsd: bool,
    /// `mu_edca` with `mu_edca_param_rec`.
    pub mu_edca: Option<MuEdcaRec>,
}

fn ilog2(v: u32) -> u32 { 31 - v.max(1).leading_zeros() }

/// rtw89_aifsn_to_aifs: `use_short_slot` from `bss_conf`, SIFS 10 us on
/// 2.4 GHz and 16 us otherwise.
pub fn aifsn_to_aifs(aifsn: u8, use_short_slot: bool, two_ghz: bool) -> u8 {
    let slot = if use_short_slot { 9 } else { 20 };
    let sifs = if two_ghz { 10 } else { 16 };
    (aifsn as u32 * slot + sifs) as u8
}

/// ____rtw89_conf_tx_edca's parameter word.
pub fn edca_param(p: &TxQueueParams, use_short_slot: bool, two_ghz: bool) -> u32 {
    let ecw_max = ilog2(p.cw_max as u32 + 1);
    let ecw_min = ilog2(p.cw_min as u32 + 1);
    let aifs = aifsn_to_aifs(p.aifs, use_short_slot, two_ghz);
    put(p.txop as u32, j::FW_EDCA_PARAM_TXOPLMT_MSK) | put(ecw_max, j::FW_EDCA_PARAM_CWMAX_MSK)
        | put(ecw_min, j::FW_EDCA_PARAM_CWMIN_MSK) | put(aifs as u32, j::FW_EDCA_PARAM_AIFS_MSK)
}

/// rtw89_fw_h2c_set_edca's payload: word 0 SEL 0, BAND = `mac_idx`, WMM 0,
/// AC = the firmware's AC; word 1 the parameter word; word 2 zero.
pub fn edca_payload(mac_idx: u8, fw_ac: u8, param: u32) -> [u8; EDCA_LEN] {
    let mut b = [0u8; EDCA_LEN];
    let w0 = put(0, 0b11) | put(mac_idx as u32, 1 << 3) | put(0, 1 << 4) | put(fw_ac as u32, 0b11 << 5);
    b[..4].copy_from_slice(&w0.to_le_bytes());
    b[4..8].copy_from_slice(&param.to_le_bytes());
    b
}

/// MAC / FW_OFLD / USR_EDCA, done ack.
pub fn edca_packet(mac_idx: u8, fw_ac: u8, param: u32, seq: u8) -> [u8; HEADER_BYTES + EDCA_LEN] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_MAC_FW_OFLD as u8, j::H2C_FUNC_USR_EDCA as u8, seq, false, true),
        edca_payload(mac_idx, fw_ac, param))
}

/// ____rtw89_conf_tx_mu_edca's register write for `ac`, None without MU
/// EDCA parameters.
pub fn mu_edca_write(ac: usize, p: &TxQueueParams, use_short_slot: bool, two_ghz: bool) -> Option<Op> {
    let rec = p.mu_edca?;
    let aifsn = rec.aifsn & 0x0f;
    let aifs = if aifsn != 0 { aifsn_to_aifs(aifsn, use_short_slot, two_ghz) } else { 0 };
    let timer_32us = (rec.mu_edca_timer as u32) << 8;
    let val = put(timer_32us, j::B_AX_MUEDCA_BE_PARAM_0_TIMER_MASK) | put(rec.ecw_min_max as u32, j::B_AX_MUEDCA_BE_PARAM_0_CW_MASK)
        | put(aifs as u32, j::B_AX_MUEDCA_BE_PARAM_0_AIFS_MASK);
    Some(Op::Write(AC_TO_MU_EDCA_PARAM[ac], val))
}

/// rtw89_mac_set_hw_muedca_ctrl(en = true) on MAC 0: nothing unless CMAC 0
/// is enabled (rtw89_mac_check_mac_en), then a 16-bit set of the switch bits.
pub fn muedca_ctrl_on(m: &mut impl Mmio) -> bool {
    let r = m.read32(h::R_AX_CMAC_FUNC_EN);
    if r == h::RTW89_R32_EA || r == h::RTW89_R32_DEAD || r & h::B_AX_CMAC_EN != h::B_AX_CMAC_EN { return false; }
    let set = (j::B_AX_MUEDCA_EN_0 | j::B_AX_SET_MUEDCATIMER_TF_0) as u16;
    let v = m.read16(j::R_AX_MUEDCA_EN);
    m.write16(j::R_AX_MUEDCA_EN, v | set);
    true
}

// ---- the BA CAM ----

/// `cam_info->ba_cam_map` / `ba_cam_entry[].tid` for the one station.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaCam {
    /// Entry i holds TID `tid[i]` when bit i is set.
    pub map: u8,
    pub tid: [u8; BACAM_NUM as usize],
    /// The station's entries in the order they were taken (`ba_cam_list`).
    order: [u8; BACAM_NUM as usize],
    n: usize,
}

impl BaCam {
    /// rtw89_core_acquire_sta_ba_entry: the first free entry; when all are
    /// taken, TID 0 and 5 take over the first entry not holding TID 0 or 5.
    /// None is -ENOSPC.
    pub fn acquire(&mut self, tid: u8) -> Option<u8> {
        let idx = match (0..BACAM_NUM).find(|&i| self.map & (1 << i) == 0) {
            Some(i) => { self.map |= 1 << i; i }
            None => {
                if tid != 0 && tid != 5 { return None; }
                let i = (0..BACAM_NUM).find(|&i| self.map & (1 << i) != 0 && self.tid[i as usize] != 0 && self.tid[i as usize] != 5)?;
                self.unlist(i);
                i
            }
        };
        self.tid[idx as usize] = tid;
        self.order[self.n] = idx;
        self.n += 1;
        Some(idx)
    }

    fn unlist(&mut self, idx: u8) {
        if let Some(p) = self.order[..self.n].iter().position(|&e| e == idx) {
            self.order.copy_within(p + 1..self.n, p);
            self.n -= 1;
        }
    }

    /// rtw89_core_release_sta_ba_entry: the station's first entry with
    /// `tid`; None is -ENOENT.
    pub fn release(&mut self, tid: u8) -> Option<u8> {
        let idx = *self.order[..self.n].iter().find(|&&e| self.tid[e as usize] == tid)?;
        self.unlist(idx);
        self.map &= !(1 << idx);
        Some(idx)
    }

    /// The TIDs of the station's entries (`ba_cam_list`).
    pub fn tids(&self) -> impl Iterator<Item = u8> + '_ { self.order[..self.n].iter().map(|&e| self.tid[e as usize]) }
}

/// rtw89_fw_h2c_ba_cam's payload (RTW89_BACAM_V0_EXT): MAC id, entry index
/// in word 1; when valid also TID, bitmap size (4 above 64 frames), INIT_REQ
/// (the hardware takes the SSN), the SSN, STD_EN and the band.
pub fn ba_cam_payload(mac_id: u8, entry: u8, valid: bool, tid: u8, ssn: u16, buf_size: u16, mac_idx: u8) -> [u8; BA_CAM_LEN] {
    let mut w0 = put(mac_id as u32, j::RTW89_H2C_BA_CAM_W0_MACID);
    let mut w1 = put(entry as u32, j::RTW89_H2C_BA_CAM_W1_ENTRY_IDX_V1);
    if valid {
        w0 |= put(1, j::RTW89_H2C_BA_CAM_W0_VALID) | put(tid as u32, j::RTW89_H2C_BA_CAM_W0_TID);
        w0 |= put(if buf_size > 64 { 4 } else { 0 }, j::RTW89_H2C_BA_CAM_W0_BMAP_SIZE);
        w0 |= put(1, j::RTW89_H2C_BA_CAM_W0_INIT_REQ) | put(ssn as u32, j::RTW89_H2C_BA_CAM_W0_SSN);
        w1 |= put(1, j::RTW89_H2C_BA_CAM_W1_STD_EN) | put(mac_idx as u32, j::RTW89_H2C_BA_CAM_W1_BAND);
    }
    let mut b = [0u8; BA_CAM_LEN];
    b[..4].copy_from_slice(&w0.to_le_bytes());
    b[4..].copy_from_slice(&w1.to_le_bytes());
    b
}

/// MAC / BA_CAM / MAC_BA_CAM, done ack.
pub fn ba_cam_packet(payload: [u8; BA_CAM_LEN], seq: u8) -> [u8; HEADER_BYTES + BA_CAM_LEN] {
    h2c::packet(Header::command(CAT_MAC, CLASS_BA_CAM, FUNC_MAC_BA_CAM, seq, false, true), payload)
}

/// rtw89_phy_ra_recalc_agg_limit for one station: the smallest `agg_num`
/// of the TIDs in `ampdu_map`, clamped to 1..256, minus one; 0x3F with no
/// session. Written into R_AX_AMPDU_AGG_LIMIT's limit field (MAC 0; no DBCC).
pub fn agg_limit(ampdu_map: u16, agg_num: &[u16; NUM_TIDS]) -> u32 {
    let min = (0..NUM_TIDS).filter(|&t| ampdu_map & (1 << t) != 0).map(|t| agg_num[t]).min();
    match min { None => 0x3f, Some(n) => n.clamp(1, 256) as u32 - 1 }
}

pub fn agg_limit_write(ampdu_map: u16, agg_num: &[u16; NUM_TIDS]) -> Op {
    Op::Field(j::R_AX_AMPDU_AGG_LIMIT, j::B_AX_RA_TRY_RATE_AGG_LMT_MASK, put(agg_limit(ampdu_map, agg_num), j::B_AX_RA_TRY_RATE_AGG_LMT_MASK))
}

/// The A-MPDU calls of `rtw89_ops_ampdu_action` this driver makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ampdu {
    /// IEEE80211_AMPDU_TX_OPERATIONAL with the agreed buffer size.
    TxOperational { tid: u8, buf_size: u16 },
    /// IEEE80211_AMPDU_TX_STOP_*.
    TxStop { tid: u8 },
    /// IEEE80211_AMPDU_RX_START.
    RxStart { tid: u8, ssn: u16, buf_size: u16 },
    /// IEEE80211_AMPDU_RX_STOP.
    RxStop { tid: u8 },
}
