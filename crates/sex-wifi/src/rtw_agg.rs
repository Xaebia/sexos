// SPDX-License-Identifier: GPL-3.0-only
//! QoS and block acknowledgement for the Realtek station (`rtw_sta`), the way
//! mac80211 does them above a driver that reports TX status and leaves RX
//! reordering to mac80211 (rtw89 sets REPORTS_TX_ACK_STATUS,
//! AMPDU_AGGREGATION and SUPPORTS_AMSDU_IN_AMPDU, not
//! SUPPORTS_REORDERING_BUFFER):
//!
//! - WMM: the AP's parameter element as `_ieee80211_sta_wmm_params` reads
//!   it (with the HE MU EDCA set), or `ieee80211_set_wmm_default`.
//! - Which TID a frame goes out on: `cfg80211_classify8021d` (RFC 8325's
//!   mapping, no QoS map), the control port at priority 7, and
//!   `ieee80211_downgrade_queue` for ACs the AP put under admission control.
//! - The block-ack action frames (`ieee80211_send_addba_request`,
//!   `ieee80211_send_addba_resp` with `ieee80211_add_addbaext`,
//!   `ieee80211_send_delba`) and their parsing.
//! - The originator's per-TID state (agg-tx.c: retry limits, the dialog
//!   token, the 1 s response timer, the session timer) and rtw89's trigger
//!   (`rtw89_core_txq_check_agg`: start on data, stop and forbid for 4 s on
//!   EAPOL).
//! - The recipient's reorder buffer (rx.c `ieee80211_sta_manage_reorder_buf`,
//!   `ieee80211_sta_reorder_release`, the 100 ms release timeout), kept in a
//!   bounded store the caller owns: `REORDER_SESSIONS` sessions of up to
//!   `REORDER_BUF` frames of up to `REORDER_FRAME` bytes.
//!
//! Times are microseconds of the caller's clock (mac80211's jiffies).

use sex_wifi_rtw::qos::{MuEdcaRec, TxQueueParams, AC_BE, AC_BK, AC_VI, AC_VO, NUM_ACS};

// ---- include/linux/ieee80211.h ----

pub const WLAN_CATEGORY_BACK: u8 = 3;
pub const WLAN_ACTION_ADDBA_REQ: u8 = 0;
pub const WLAN_ACTION_ADDBA_RESP: u8 = 1;
pub const WLAN_ACTION_DELBA: u8 = 2;
pub const WLAN_BACK_RECIPIENT: u16 = 0;
pub const WLAN_BACK_INITIATOR: u16 = 1;
pub const ADDBA_PARAM_AMSDU_MASK: u16 = 0x0001;
pub const ADDBA_PARAM_POLICY_MASK: u16 = 0x0002;
pub const ADDBA_PARAM_TID_MASK: u16 = 0x003c;
pub const ADDBA_PARAM_BUF_SIZE_MASK: u16 = 0xffc0;
pub const DELBA_PARAM_TID_MASK: u16 = 0xf000;
pub const DELBA_PARAM_INITIATOR_MASK: u16 = 0x0800;
pub const WLAN_EID_ADDBA_EXT: u8 = 159;
pub const ADDBA_EXT_NO_FRAG: u8 = 1 << 0;
pub const ADDBA_EXT_BUF_SIZE_MASK: u8 = 0xe0;
pub const ADDBA_EXT_BUF_SIZE_SHIFT: u16 = 10;
pub const MAX_AMPDU_BUF_HT: u16 = 0x40;
pub const MAX_AMPDU_BUF_HE: u16 = 0x100;
pub const WLAN_STATUS_SUCCESS: u16 = 0;
pub const WLAN_STATUS_REQUEST_DECLINED: u16 = 37;
pub const WLAN_STATUS_INVALID_QOS_PARAM: u16 = 38;
pub const WLAN_STATUS_UNSPECIFIED_QOS: u16 = 32;
pub const WLAN_REASON_QSTA_NOT_USE: u16 = 37;
pub const WLAN_REASON_QSTA_REQUIRE_SETUP: u16 = 38;
pub const WLAN_REASON_QSTA_TIMEOUT: u16 = 39;
pub const QOS_CTL_TID_MASK: u8 = 0x0f;
pub const QOS_CTL_ACK_POLICY_MASK: u8 = 0x60;
pub const QOS_CTL_ACK_POLICY_NOACK: u8 = 0x20;
pub const QOS_CTL_ACK_POLICY_BLOCKACK: u8 = 0x60;
pub const QOS_CTL_A_MSDU_PRESENT: u8 = 0x80;
/// IEEE80211_FIRST_TSPEC_TSID.
pub const FIRST_TSPEC_TSID: u8 = 8;
pub const SN_MASK: u16 = 0x0fff;
pub const SN_MODULO: u16 = 0x1000;
const FC_ACTION: u16 = 0x00d0;

// ---- mac80211 (sta_info.h, rx.c) and rtw89 (core.h) timing ----

/// ADDBA_RESP_INTERVAL (HZ), HT_AGG_MAX_RETRIES, HT_AGG_BURST_RETRIES,
/// HT_AGG_RETRIES_PERIOD (15 * HZ).
pub const ADDBA_RESP_INTERVAL_US: u64 = 1_000_000;
pub const HT_AGG_MAX_RETRIES: u8 = 15;
pub const HT_AGG_BURST_RETRIES: u8 = 3;
pub const HT_AGG_RETRIES_PERIOD_US: u64 = 15_000_000;
/// HT_RX_REORDER_BUF_TIMEOUT (HZ / 10).
pub const HT_RX_REORDER_BUF_TIMEOUT_US: u64 = 100_000;
/// RTW89_FORBID_BA_TIMER (round_jiffies_relative(HZ * 4); the rounding to
/// a whole second is not done here).
pub const FORBID_BA_TIMER_US: u64 = 4_000_000;
/// rtw89's `hw->max_tx_aggregation_subframes` / `max_rx_aggregation_subframes`
/// (the 8852C's `max_tx_agg_num` / `max_rx_agg_num`).
pub const MAX_TX_AGG: u16 = sex_wifi_rtw::caps::MAX_TX_AGG_NUM;
pub const MAX_RX_AGG: u16 = sex_wifi_rtw::caps::MAX_RX_AGG_NUM;
/// One TU in microseconds.
pub const TU_US: u64 = 1024;

// ---- WMM ----

/// ecw2cw.
pub const fn ecw2cw(ecw: u8) -> u16 { (1u16 << ecw) - 1 }

/// ieee80211_set_wmm_default for a station (not OCB), mac80211's AC order.
/// `use_11b`: a 2.4 GHz channel without `operating_11g_mode`.
pub fn wmm_default(use_11b: bool, enable_qos: bool) -> [TxQueueParams; NUM_ACS] {
    let cw_max = 1023;
    let cw_min = if use_11b { 31 } else { 15 };
    let legacy = TxQueueParams { cw_max, cw_min, txop: 0, aifs: 2, ..TxQueueParams::default() };
    let mut out = [legacy; NUM_ACS];
    if !enable_qos { return out; }
    out[AC_BK] = TxQueueParams { cw_max, cw_min, txop: 0, aifs: 7, ..legacy };
    out[AC_BE] = TxQueueParams { cw_max, cw_min, txop: 0, aifs: 3, ..legacy };
    out[AC_VI] = TxQueueParams { cw_max: cw_min, cw_min: (cw_min + 1) / 2 - 1, txop: if use_11b { 6016 / 32 } else { 3008 / 32 },
        aifs: 2, ..legacy };
    out[AC_VO] = TxQueueParams { cw_max: (cw_min + 1) / 2 - 1, cw_min: (cw_min + 1) / 4 - 1,
        txop: if use_11b { 3264 / 32 } else { 1504 / 32 }, aifs: 2, ..legacy };
    out
}

/// The AP's WMM parameters (`_ieee80211_sta_wmm_params`, no U-APSD):
/// `wmm` from the OUI on, `mu_edca` the HE MU EDCA parameter set when the
/// connection is HE. Returns the four ACs and `sdata->wmm_acm`, or None
/// where mac80211 falls back to the defaults.
pub fn wmm_params(wmm: &[u8], mu_edca: Option<&[u8; 13]>) -> Option<([TxQueueParams; NUM_ACS], u8)> {
    if wmm.len() < 8 || wmm[5] != 1 { return None; }
    let rec = |i: usize| mu_edca.map(|m| MuEdcaRec { aifsn: m[1 + 3 * i], ecw_min_max: m[2 + 3 * i], mu_edca_timer: m[3 + 3 * i] });
    let mut params = [TxQueueParams::default(); NUM_ACS];
    let mut acm_bits = 0u8;
    for r in wmm[8..].chunks_exact(4) {
        let aci = (r[0] >> 5) & 3;
        let acm = (r[0] >> 4) & 1 != 0;
        // ieee80211_mu_edca_param_set: BE, BK, VI, VO.
        let (ac, bits, mu) = match aci { 1 => (AC_BK, 0b0000_0110, rec(1)), 2 => (AC_VI, 0b0011_0000, rec(2)),
            3 => (AC_VO, 0b1100_0000, rec(3)), _ => (AC_BE, 0b0000_1001, rec(0)) };
        if acm { acm_bits |= bits; }
        let p = &mut params[ac];
        p.mu_edca = mu;
        p.aifs = (r[0] & 0x0f).max(2);
        p.cw_max = ecw2cw((r[1] & 0xf0) >> 4);
        p.cw_min = ecw2cw(r[1] & 0x0f);
        p.txop = u16::from_le_bytes([r[2], r[3]]);
        p.acm = acm;
        p.uapsd = false;
        if p.cw_min == 0 || p.cw_min > p.cw_max { return None; }
    }
    if params.iter().any(|p| p.cw_min == 0) { return None; }
    Some((params, acm_bits))
}

// ---- the TID of a frame ----

/// ieee802_1d_to_ac.
pub const IEEE802_1D_TO_AC: [usize; 8] = [AC_BE, AC_BK, AC_BK, AC_BE, AC_VI, AC_VI, AC_VO, AC_VO];

/// cfg80211_classify8021d without a QoS map, VLAN tag or socket priority:
/// the DSCP's top three bits, with RFC 8325's exceptions; 802.21 is 7,
/// MPLS its traffic class, anything else 0.
pub fn classify8021d(eth: &[u8]) -> u8 {
    let Some(proto) = eth.get(12..14) else { return 0 };
    let dscp = match proto {
        [0x08, 0x00] => match eth.get(15) { Some(&tos) => tos & 0xfc, None => return 0 },
        [0x86, 0xdd] => match (eth.get(14), eth.get(15)) {
            (Some(&a), Some(&b)) => (((a & 0x0f) << 4) | (b >> 4)) & 0xfc,
            _ => return 0,
        },
        [0x88, 0x47] | [0x88, 0x48] => return match eth.get(16) { Some(&b) => (b >> 1) & 7, None => 0 },
        [0x89, 0x17] => return 7,
        _ => return 0,
    };
    match dscp >> 2 {
        10 | 12 | 14 | 16 => 0,
        18 | 20 | 22 => 3,
        24 | 26 | 28 | 30 => 4,
        44 | 46 => 6,
        48 => 7,
        _ => dscp >> 5,
    }
}

/// ieee80211_select_queue + ieee80211_downgrade_queue for the station
/// (no TSPEC, no reserved TID): the frame's 802.1D priority, which is its TID.
pub fn select_tid(wme: bool, control_port: bool, eth: &[u8], wmm_acm: u8) -> u8 {
    if !wme { return 0; }
    let mut prio = if control_port { 7 } else { classify8021d(eth) };
    while wmm_acm & (1 << prio) != 0 {
        prio = match prio { 6 | 7 => 5, 4 | 5 => 3, 0 | 3 => 2, _ => break };
    }
    prio
}

// ---- the block-ack action frames ----

fn action_header(out: &mut [u8], da: &[u8; 6], sa: &[u8; 6], bssid: &[u8; 6], seq: u16) {
    out[..2].copy_from_slice(&FC_ACTION.to_le_bytes());
    out[2..4].fill(0);
    out[4..10].copy_from_slice(da);
    out[10..16].copy_from_slice(sa);
    out[16..22].copy_from_slice(bssid);
    out[22..24].copy_from_slice(&(seq << 4).to_le_bytes());
    out[24] = WLAN_CATEGORY_BACK;
}

/// ieee80211_add_addbaext: NO_FRAG (cut by what the request asked), the
/// buffer size above 1023 in 7:5.
pub fn addba_ext(out: &mut [u8], req_data: u8, buf_size: u16) -> usize {
    let mut data = ADDBA_EXT_NO_FRAG;
    if req_data != 0 { data &= req_data; }
    data |= (((buf_size >> ADDBA_EXT_BUF_SIZE_SHIFT) as u8) << ADDBA_EXT_BUF_SIZE_MASK.trailing_zeros()) & ADDBA_EXT_BUF_SIZE_MASK;
    out[..3].copy_from_slice(&[WLAN_EID_ADDBA_EXT, 1, data]);
    3
}

/// ieee80211_send_addba_request (`ieee80211_mgmt_ba`: DA the AP, A3 the
/// BSSID): A-MSDU and immediate policy, the TID, the buffer size; the ADDBA
/// extension when the AP is HE. Returns the length.
#[allow(clippy::too_many_arguments)]
pub fn addba_request(out: &mut [u8], da: &[u8; 6], sa: &[u8; 6], bssid: &[u8; 6], seq: u16, token: u8, tid: u8, ssn: u16,
    buf_size: u16, timeout: u16, he: bool) -> usize
{
    action_header(out, da, sa, bssid, seq);
    out[25] = WLAN_ACTION_ADDBA_REQ;
    out[26] = token;
    let capab = ADDBA_PARAM_AMSDU_MASK | ADDBA_PARAM_POLICY_MASK | ((tid as u16) << 2 & ADDBA_PARAM_TID_MASK)
        | (buf_size << 6 & ADDBA_PARAM_BUF_SIZE_MASK);
    out[27..29].copy_from_slice(&capab.to_le_bytes());
    out[29..31].copy_from_slice(&timeout.to_le_bytes());
    out[31..33].copy_from_slice(&(ssn << 4).to_le_bytes());
    let mut n = 33;
    if he { n += addba_ext(&mut out[n..], 0, buf_size); }
    n
}

/// ieee80211_send_addba_resp (SUPPORTS_AMSDU_IN_AMPDU: the A-MSDU bit set).
#[allow(clippy::too_many_arguments)]
pub fn addba_response(out: &mut [u8], da: &[u8; 6], sa: &[u8; 6], bssid: &[u8; 6], seq: u16, token: u8, status: u16, tid: u8,
    buf_size: u16, timeout: u16, he: bool, req_ext: u8) -> usize
{
    action_header(out, da, sa, bssid, seq);
    out[25] = WLAN_ACTION_ADDBA_RESP;
    out[26] = token;
    out[27..29].copy_from_slice(&status.to_le_bytes());
    let capab = ADDBA_PARAM_AMSDU_MASK | (1 << 1 & ADDBA_PARAM_POLICY_MASK) | ((tid as u16) << 2 & ADDBA_PARAM_TID_MASK)
        | (buf_size << 6 & ADDBA_PARAM_BUF_SIZE_MASK);
    out[29..31].copy_from_slice(&capab.to_le_bytes());
    out[31..33].copy_from_slice(&timeout.to_le_bytes());
    let mut n = 33;
    if he { n += addba_ext(&mut out[n..], req_ext, buf_size); }
    n
}

/// ieee80211_send_delba.
#[allow(clippy::too_many_arguments)]
pub fn delba(out: &mut [u8], da: &[u8; 6], sa: &[u8; 6], bssid: &[u8; 6], seq: u16, tid: u8, initiator: u16, reason: u16) -> usize {
    action_header(out, da, sa, bssid, seq);
    out[25] = WLAN_ACTION_DELBA;
    let params = (initiator << 11) | ((tid as u16) << 12);
    out[26..28].copy_from_slice(&params.to_le_bytes());
    out[28..30].copy_from_slice(&reason.to_le_bytes());
    30
}

/// A block-ack action frame from the AP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Back {
    AddbaReq { token: u8, policy: u8, tid: u8, buf_size: u16, timeout: u16, ssn: u16, ext: u8 },
    AddbaResp { token: u8, status: u16, amsdu: bool, tid: u8, buf_size: u16, timeout: u16 },
    Delba { tid: u8, initiator: u16, reason: u16 },
}

/// The ADDBA extension's data byte from the elements after the fixed part
/// (`ieee80211_retrieve_addba_ext_data`: only for an HE peer; the 1K buffer
/// bits only count for EHT, which is not done here).
fn ext_data(mut ies: &[u8], he: bool) -> u8 {
    if !he { return 0; }
    while ies.len() >= 2 {
        let (id, len) = (ies[0], ies[1] as usize);
        if 2 + len > ies.len() { return 0; }
        if id == WLAN_EID_ADDBA_EXT && len >= 1 { return ies[2]; }
        ies = &ies[2 + len..];
    }
    0
}

/// Parses a block-ack action frame (no FCS). `he`: the AP is HE.
pub fn parse_back(f: &[u8], he: bool) -> Option<Back> {
    if f.len() < 26 || u16::from_le_bytes([f[0], f[1]]) & 0x00fc != FC_ACTION || f[24] != WLAN_CATEGORY_BACK { return None; }
    match f[25] {
        WLAN_ACTION_ADDBA_REQ if f.len() >= 33 => {
            let capab = u16::from_le_bytes([f[27], f[28]]);
            Some(Back::AddbaReq { token: f[26], policy: ((capab & ADDBA_PARAM_POLICY_MASK) >> 1) as u8,
                tid: ((capab & ADDBA_PARAM_TID_MASK) >> 2) as u8, buf_size: (capab & ADDBA_PARAM_BUF_SIZE_MASK) >> 6,
                timeout: u16::from_le_bytes([f[29], f[30]]), ssn: u16::from_le_bytes([f[31], f[32]]) >> 4, ext: ext_data(&f[33..], he) })
        }
        WLAN_ACTION_ADDBA_RESP if f.len() >= 33 => {
            let capab = u16::from_le_bytes([f[29], f[30]]);
            Some(Back::AddbaResp { token: f[26], status: u16::from_le_bytes([f[27], f[28]]), amsdu: capab & ADDBA_PARAM_AMSDU_MASK != 0,
                tid: ((capab & ADDBA_PARAM_TID_MASK) >> 2) as u8, buf_size: (capab & ADDBA_PARAM_BUF_SIZE_MASK) >> 6,
                timeout: u16::from_le_bytes([f[31], f[32]]) })
        }
        WLAN_ACTION_DELBA if f.len() >= 30 => {
            let params = u16::from_le_bytes([f[26], f[27]]);
            Some(Back::Delba { tid: ((params & DELBA_PARAM_TID_MASK) >> 12) as u8, initiator: (params & DELBA_PARAM_INITIATOR_MASK) >> 11,
                reason: u16::from_le_bytes([f[28], f[29]]) })
        }
        _ => None,
    }
}

// ---- the originator (agg-tx.c, rtw89's trigger) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxState {
    Idle,
    /// ADDBA request sent, waiting for the response until `deadline`.
    WaitResp { token: u8, deadline: u64 },
    /// IEEE80211_AMPDU_TX_OPERATIONAL done.
    Operational { buf_size: u16, timeout_tu: u16, last_tx: u64 },
}

/// One TID's originator state, with rtw89's txq flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxAgg {
    pub state: TxState,
    /// `ampdu_mlme.addba_req_num[tid]`, `last_addba_req_time[tid]`.
    pub addba_req_num: u8,
    pub last_req: u64,
    /// RTW89_TXQ_F_FORBID_BA until this time; RTW89_TXQ_F_BLOCK_BA.
    pub forbid_until: Option<u64>,
    pub block: bool,
}

impl TxAgg {
    pub const NEW: Self = Self { state: TxState::Idle, addba_req_num: 0, last_req: 0, forbid_until: None, block: false };
}

/// Why `ieee80211_start_tx_ba_session` refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartError { Inval, Busy, Again }

/// ieee80211_start_tx_ba_session's checks for a station; on success the
/// caller sends the request (`ieee80211_send_addba_with_timeout`).
pub fn may_start(a: &TxAgg, tid: u8, ht_or_he: bool, now: u64) -> Result<(), StartError> {
    if !ht_or_he || tid >= FIRST_TSPEC_TSID { return Err(StartError::Inval); }
    if a.addba_req_num > HT_AGG_MAX_RETRIES { return Err(StartError::Busy); }
    if a.addba_req_num > HT_AGG_BURST_RETRIES && now < a.last_req + HT_AGG_RETRIES_PERIOD_US { return Err(StartError::Busy); }
    if a.state != TxState::Idle { return Err(StartError::Again); }
    Ok(())
}

/// The buffer size an ADDBA request offers (`ieee80211_send_addba_with_timeout`
/// for a non-EHT peer, not STRICT).
pub fn request_buf_size(he: bool) -> u16 { if he { MAX_TX_AGG.min(MAX_AMPDU_BUF_HE) } else { MAX_AMPDU_BUF_HT } }

// ---- the recipient (agg-rx.c, rx.c) ----

/// Sessions the reorder store holds at once, frames per session (the
/// chip's `max_rx_agg_num`), and the largest frame one slot keeps.
pub const REORDER_SESSIONS: usize = 2;
pub const REORDER_BUF: usize = MAX_RX_AGG as usize;
pub const REORDER_FRAME: usize = 1600;
const SLOTS: usize = REORDER_SESSIONS * REORDER_BUF;

/// The frames of the reorder buffers (`tid_agg_rx->reorder[]`), kept by the
/// caller (a static in the service).
pub struct ReorderStore {
    frame: [[u8; REORDER_FRAME]; SLOTS],
    len: [u16; SLOTS],
    decrypted: [bool; SLOTS],
    time: [u64; SLOTS],
    /// Slot holds a frame; slot was filled by a frame too long to keep
    /// (released as a gap: `reorder_buf_filtered`).
    full: [bool; SLOTS],
    dropped: [bool; SLOTS],
    used: [bool; REORDER_SESSIONS],
}

impl ReorderStore {
    pub const fn new() -> Self {
        Self { frame: [[0; REORDER_FRAME]; SLOTS], len: [0; SLOTS], decrypted: [false; SLOTS], time: [0; SLOTS], full: [false; SLOTS],
            dropped: [false; SLOTS], used: [false; REORDER_SESSIONS] }
    }

    /// A session's slots (kzalloc of `tid_agg_rx`); None when all are taken.
    pub fn alloc(&mut self) -> Option<u8> {
        let i = self.used.iter().position(|u| !u)?;
        self.used[i] = true;
        for s in i * REORDER_BUF..(i + 1) * REORDER_BUF { self.full[s] = false; self.dropped[s] = false; }
        Some(i as u8)
    }

    /// The buffered frames are dropped with the session (`ieee80211_free_tid_rx`).
    pub fn free(&mut self, i: u8) { if (i as usize) < REORDER_SESSIONS { self.used[i as usize] = false; } }
}

impl Default for ReorderStore {
    fn default() -> Self { Self::new() }
}

pub const fn sn_less(a: u16, b: u16) -> bool { (a.wrapping_sub(b) & SN_MASK) > (SN_MODULO >> 1) }
pub const fn sn_inc(a: u16) -> u16 { a.wrapping_add(1) & SN_MASK }
pub const fn sn_sub(a: u16, b: u16) -> u16 { a.wrapping_sub(b) & SN_MASK }

/// `struct tid_ampdu_rx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RxAgg {
    pub tid: u8,
    pub token: u8,
    pub timeout_tu: u16,
    pub ssn: u16,
    pub head: u16,
    pub buf_size: u16,
    pub stored: u16,
    pub started: bool,
    pub last_rx: u64,
    /// The store's session index.
    pub store: u8,
    /// When the reorder timer fires (`reorder_timer`), if armed.
    pub release_at: Option<u64>,
}

/// What `RxAgg::manage` did with a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reorder {
    /// Process it now (in order, or not to be reordered).
    Now,
    /// Buffered (or dropped as old / duplicate): nothing to process now.
    Held,
}

impl RxAgg {
    pub fn new(tid: u8, token: u8, timeout_tu: u16, ssn: u16, buf_size: u16, store: u8, now: u64) -> Self {
        Self { tid, token, timeout_tu, ssn, head: ssn, buf_size, stored: 0, started: false, last_rx: now, store, release_at: None }
    }

    fn slot(&self, index: usize) -> usize { self.store as usize * REORDER_BUF + index }
    fn ready(&self, s: &ReorderStore, index: usize) -> bool { let i = self.slot(index); s.full[i] || s.dropped[i] }

    /// ieee80211_release_reorder_frame: slot `index` out (to `out`), the head on.
    fn release_one(&mut self, s: &mut ReorderStore, index: usize, out: &mut impl FnMut(bool, &[u8])) {
        let i = self.slot(index);
        if s.full[i] {
            self.stored -= 1;
            s.full[i] = false;
            out(s.decrypted[i], &s.frame[i][..s.len[i] as usize]);
        } else if s.dropped[i] {
            self.stored -= 1;
        }
        s.dropped[i] = false;
        self.head = sn_inc(self.head);
    }

    /// ieee80211_release_reorder_frames up to `head`.
    fn release_to(&mut self, s: &mut ReorderStore, head: u16, out: &mut impl FnMut(bool, &[u8])) {
        while sn_less(self.head, head) {
            let index = (self.head % self.buf_size) as usize;
            self.release_one(s, index, out);
        }
    }

    /// ieee80211_sta_reorder_release at `now`.
    pub fn release(&mut self, s: &mut ReorderStore, now: u64, out: &mut impl FnMut(bool, &[u8])) {
        let bs = self.buf_size as usize;
        let mut index = self.head as usize % bs;
        let mut j;
        if !self.ready(s, index) && self.stored > 0 {
            let mut skipped = 1u16;
            j = (index + 1) % bs;
            while j != index {
                if !self.ready(s, j) { skipped += 1; j = (j + 1) % bs; continue; }
                if skipped > 0 && now <= s.time[self.slot(j)] + HT_RX_REORDER_BUF_TIMEOUT_US {
                    self.release_at = Some(s.time[self.slot(j)] + HT_RX_REORDER_BUF_TIMEOUT_US + 1);
                    return;
                }
                self.release_one(s, j, out);
                // The head moves past the skipped slots too.
                self.head = self.head.wrapping_add(skipped) & SN_MASK;
                skipped = 0;
                j = (j + 1) % bs;
            }
        } else {
            while self.ready(s, index) {
                self.release_one(s, index, out);
                index = self.head as usize % bs;
            }
        }
        if self.stored > 0 {
            index = self.head as usize % bs;
            j = index;
            let stop = (index + bs - 1) % bs;
            while j != stop {
                if self.ready(s, j) { break; }
                j = (j + 1) % bs;
            }
            self.release_at = Some(s.time[self.slot(j)] + HT_RX_REORDER_BUF_TIMEOUT_US + 1);
        } else {
            self.release_at = None;
        }
    }

    /// ieee80211_sta_manage_reorder_buf for a frame of this session with
    /// sequence number `sn` (no offload, no A-MSDU splitting by the chip).
    pub fn manage(&mut self, s: &mut ReorderStore, sn: u16, decrypted: bool, frame: &[u8], now: u64,
        out: &mut impl FnMut(bool, &[u8])) -> Reorder
    {
        if !self.started {
            if sn_less(sn, self.head) { return Reorder::Now; }
            self.started = true;
        }
        if sn_less(sn, self.head) { return Reorder::Held; }
        if !sn_less(sn, self.head.wrapping_add(self.buf_size) & SN_MASK) {
            let head = sn_inc(sn_sub(sn, self.buf_size));
            self.release_to(s, head, out);
        }
        let index = (sn % self.buf_size) as usize;
        if self.ready(s, index) { return Reorder::Held; }
        if sn == self.head && self.stored == 0 {
            self.head = sn_inc(self.head);
            return Reorder::Now;
        }
        let i = self.slot(index);
        if frame.len() <= REORDER_FRAME {
            s.frame[i][..frame.len()].copy_from_slice(frame);
            s.len[i] = frame.len() as u16;
            s.decrypted[i] = decrypted;
            s.full[i] = true;
        } else {
            s.dropped[i] = true;
        }
        s.time[i] = now;
        self.stored += 1;
        self.release(s, now, out);
        Reorder::Held
    }
}

/// What `__ieee80211_start_rx_ba_session` answers an ADDBA request with,
/// before the session itself is set up: the status and the buffer size.
/// `ht_or_he`: the AP has HT or HE; `he` that it has HE.
pub fn rx_admit(tid: u8, policy: u8, buf_size: u16, ht_or_he: bool, he: bool) -> (u16, u16) {
    if tid >= FIRST_TSPEC_TSID || !ht_or_he { return (WLAN_STATUS_REQUEST_DECLINED, buf_size); }
    let max = if he { MAX_AMPDU_BUF_HE } else { MAX_AMPDU_BUF_HT };
    // Delayed block ack (policy 0) needs HT_CAP_DELAY_BA and the S1G bit
    // together, which no 2.4 / 5 GHz station has.
    if policy != 1 || buf_size > max { return (WLAN_STATUS_INVALID_QOS_PARAM, buf_size); }
    let b = if buf_size == 0 { max } else { buf_size };
    (WLAN_STATUS_SUCCESS, b.min(MAX_RX_AGG))
}

// ---- A-MSDU (ieee80211_amsdu_to_8023s for a station) ----

const RFC1042: [u8; 6] = [0xaa, 0xaa, 0x03, 0, 0, 0];
const BRIDGE_TUNNEL: [u8; 6] = [0xaa, 0xaa, 0x03, 0, 0, 0xf8];

/// The subframes of an A-MSDU body as Ethernet II frames (the RFC 1042 /
/// bridge-tunnel header taken off; other subframes kept as 802.3 with
/// their length). Returns the subframes handed to `out`; malformed tails stop.
pub fn amsdu_to_ethernet(mut body: &[u8], out: &mut impl FnMut(&[u8])) -> usize {
    let mut n = 0;
    let mut eth = [0u8; 1514 + 8];
    while body.len() >= 14 {
        let len = u16::from_be_bytes([body[12], body[13]]) as usize;
        if 14 + len > body.len() { break; }
        let payload = &body[14..14 + len];
        let total = if payload.len() >= 8 && (payload[..6] == RFC1042 || payload[..6] == BRIDGE_TUNNEL) {
            let t = 12 + payload.len() - 6;
            if t > eth.len() { break; }
            eth[..12].copy_from_slice(&body[..12]);
            eth[12..t].copy_from_slice(&payload[6..]);
            t
        } else {
            let t = 14 + len;
            if t > eth.len() { break; }
            eth[..t].copy_from_slice(&body[..t]);
            t
        };
        out(&eth[..total]);
        n += 1;
        let padded = (14 + len + 3) & !3;
        if padded >= body.len() { break; }
        body = &body[padded..];
    }
    n
}
