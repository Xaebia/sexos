// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Signal strength of received frames, from the PPDU status reports the
//! chip sends after the frames of a PPDU (`rx::PktType::PpduStatus`), as
//! Linux rtw89 attaches it on the 8852C (core.c
//! `rtw89_core_rx_process_ppdu_sts`, `rtw89_core_rx_process_mac_ppdu`,
//! `rtw89_core_rx_process_phy_ppdu`, `rtw89_core_update_phy_ppdu`,
//! `rtw89_core_rx_ppdu_match`, `rtw89_core_rx_pending_skb`; rtw8852c.c
//! `rtw8852c_query_ppdu`):
//!
//! - A report starts with the MAC info when its descriptor says so (8
//!   bytes, then 4 per user, padded to 8, then 96 bytes of RX counters if
//!   valid, then the PLCP), then the PHY status: header word 0 (IE map 4:0,
//!   valid 7, length in 8-byte units 15:8, average RSSI 31:24), word 1 (RSSI
//!   of path A 7:0, B 15:8).
//! - A report that does not parse leaves all RSSI values 0; Linux still
//!   applies it to the frames it matches (signal -110 dBm).
//! - A frame matches the report when the PPDU counter is the current one
//!   and its rate index, guard interval and bandwidth equal the report's.
//! - Signal (dBm) = (max(RSSI A, RSSI B) >> 1) - 110; the chain signals the
//!   same per path.
//! - After the header the PHY status IEs follow (`rtw89_core_rx_parse_phy_sts`,
//!   `rtw89_core_process_phy_status_ie`, `rtw89_core_parse_phy_status_ie01`):
//!   only for a report of a CCK packet page or higher, behind the header (and
//!   a second header when HDR_2_EN is set). Each IE's length comes from the
//!   802.11ax length table, or from its own length field (8-byte units) for a
//!   variable one; a length of 0 or one past the end fails the walk. IEs
//!   are read only for a frame to us (A1 matched) or when the IE is IE01.
//!   IE01 of an OFDM-or-faster frame to us gives the preamble CFO (12-bit
//!   two's complement), which CFO tracking accumulates per MAC id
//!   (`rtw89_phy_cfo_parse`; `track::Track::on_ppdu`).

use crate::rx::RxDesc;
use crate::scan_regs as s;
use crate::track_regs as t;

const fn get(word: u32, mask: u32) -> u32 { (word & mask) >> mask.trailing_zeros() }

fn word(b: &[u8], i: usize) -> Option<u32> {
    b.get(i * 4..i * 4 + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

/// The 8852C's `ppdu_max_usr`.
pub const PPDU_MAX_USR: u32 = 8;

/// What a PPDU status report gives (`struct rtw89_rx_phy_ppdu`, the parts
/// read on the 8852C).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhyPpdu {
    /// The PHY status header parsed (valid bit, length match).
    pub valid: bool,
    /// Raw RSSI values (dBm = (raw >> 1) - 110).
    pub rssi_avg: u8,
    pub rssi: [u8; 2],
    /// PHY status IE map.
    pub ie: u8,
    /// From the MAC info's first user with a valid MAC id.
    pub has_data: bool,
    pub has_bcn: bool,
    /// From the report's descriptor: A1 matched (`to_self`), MAC id, rate.
    pub to_self: bool,
    pub mac_id: u8,
    pub rate: u16,
    /// PHY status header word 0's HDR_2_EN.
    pub hdr_2_en: bool,
    /// The IE walk went through (Linux's `phy_ppdu->valid`).
    pub sts_valid: bool,
    /// The preamble CFOs of the IE01s read (sum, count): what Linux hands
    /// `rtw89_phy_cfo_parse`, also when a later IE fails the walk.
    pub cfo_sum: i32,
    pub cfo_cnt: u16,
}

/// The 802.11ax PHY status IE lengths (`rtw89_phy_gen_ax.physt_ie_len`),
/// `VAR_LEN` for an IE that carries its own.
const IE_LEN_AX: [u8; 32] = {
    const V: u8 = t::VAR_LEN as u8;
    [16, 32, 24, 24, 8, 8, 8, 8, V, 8, V, 176, V, V, V, V, V, V, 16, 24, V, V, V, 0, 24, 24, 24, 24, 32, 32, 32, 32]
};

/// rtw89_core_get_phy_status_ie_len.
pub fn ie_len(w0: u32) -> usize {
    let ie = get(w0, t::RTW89_PHY_STS_IEHDR_TYPE) as usize;
    match IE_LEN_AX[ie] {
        l if l as u32 == t::VAR_LEN => (get(w0, t::RTW89_PHY_STS_IEHDR_LEN) * t::VAR_LEN_UNIT) as usize,
        l => l as usize,
    }
}

/// rtw89_core_rx_parse_phy_sts over a PHY status `phy` whose header parsed
/// (not in monitor mode): walks the IEs, collects the IE01 CFOs, and says
/// whether the walk went through.
fn parse_ies(p: &mut PhyPpdu, phy: &[u8]) -> bool {
    if (p.ie as u32) < t::RTW89_CCK_PKT { return false; }
    let mut pos = t::PHY_STS_HDR_LEN as usize;
    if p.hdr_2_en { pos += t::PHY_STS_HDR_LEN as usize; }
    let end = phy.len();
    let mut ie09 = false;
    while pos < end {
        let w0 = match phy.get(pos..pos + 4) {
            Some(x) => u32::from_le_bytes([x[0], x[1], x[2], x[3]]),
            // Fewer than 4 bytes left: every IE length is 0 or at least 8,
            // so Linux's walk fails here whatever it reads.
            None => return false,
        };
        if ie09 && end - pos == 8 && w0 == 0 { break; }
        let len = ie_len(w0);
        let ie_pos = pos;
        pos += len;
        if pos > end || len == 0 { return false; }
        let ie = get(w0, t::RTW89_PHY_STS_IEHDR_TYPE);
        if !(p.to_self || ie == t::RTW89_PHYSTS_IE01_CMN_OFDM) { continue; }
        match ie {
            t::RTW89_PHYSTS_IE01_CMN_OFDM => {
                if (p.rate as u32) < t::RTW89_HW_RATE_OFDM6 || !p.to_self { continue; }
                let Some(w1) = word(&phy[ie_pos..], 1) else { continue };
                let raw = get(w1, t::RTW89_PHY_STS_IE01_W1_PREMB_CFO);
                // sign_extend32(raw, 11)
                p.cfo_sum += ((raw << 20) as i32) >> 20;
                p.cfo_cnt += 1;
            }
            t::RTW89_PHYSTS_IE09_FTR_0 => ie09 = true,
            _ => {}
        }
    }
    true
}

/// Parses one PPDU status report (the bytes behind its RX descriptor).
/// Returns what Linux has after `rtw89_core_rx_process_ppdu_sts`'s parse
/// steps: on any failure the RSSI values stay 0 and `valid` is false.
pub fn parse(desc: &RxDesc, b: &[u8]) -> PhyPpdu {
    let mut p = PhyPpdu { to_self: desc.addr1_match, mac_id: desc.mac_id, rate: desc.data_rate, ..PhyPpdu::default() };
    let mut off = 0usize;
    if desc.mac_info_valid {
        let (Some(w0), Some(w1)) = (word(b, 0), word(b, 1)) else { return p };
        let rx_cnt_valid = w0 & s::RTW89_RXINFO_W0_RX_CNT_VLD != 0;
        let plcp = (get(w1, s::RTW89_RXINFO_W1_PLCP_LEN) << 3) as usize;
        let usr_num = get(w0, s::RTW89_RXINFO_W0_USR_NUM);
        if usr_num > PPDU_MAX_USR { return p; }
        for i in 0..usr_num as usize {
            let Some(u) = word(b, 2 + i) else { return p };
            if u & s::RTW89_RXINFO_USER_MAC_ID_VALID == 0 { continue; }
            p.has_data = u & s::RTW89_RXINFO_USER_DATA != 0;
            p.has_bcn = u & s::RTW89_RXINFO_USER_BCN != 0;
            break;
        }
        off = s::RTW89_PPDU_MAC_INFO_SIZE as usize + usr_num as usize * s::RTW89_PPDU_MAC_INFO_USR_SIZE as usize;
        if usr_num & 1 != 0 { off += s::RTW89_PPDU_MAC_INFO_USR_SIZE as usize; }
        if rx_cnt_valid { off += s::RTW89_PPDU_MAC_RX_CNT_SIZE as usize; }
        off += plcp;
        if off > b.len() { return p; }
    }
    let phy = &b[off..];
    let (Some(w0), Some(w1)) = (word(phy, 0), word(phy, 1)) else { return p };
    if w0 & s::RTW89_PHY_STS_HDR_W0_VALID == 0 { return p; }
    if (get(w0, s::RTW89_PHY_STS_HDR_W0_LEN) << 3) as usize != phy.len() { return p; }
    p.valid = true;
    p.ie = get(w0, s::RTW89_PHY_STS_HDR_W0_IE_MAP) as u8;
    p.rssi_avg = get(w0, s::RTW89_PHY_STS_HDR_W0_RSSI_AVG) as u8;
    p.rssi = [get(w1, s::RTW89_PHY_STS_HDR_W1_RSSI_A) as u8, get(w1, s::RTW89_PHY_STS_HDR_W1_RSSI_B) as u8];
    p.hdr_2_en = w0 & s::RTW89_PHY_STS_HDR_W0_HDR_2_EN != 0;
    p.sts_valid = parse_ies(&mut p, phy);
    p
}

/// RTW89_RSSI_RAW_TO_DBM.
pub const fn raw_to_dbm(raw: u8) -> i8 { ((raw >> s::RSSI_FACTOR) as i8).wrapping_sub(s::MAX_RSSI as i8) }

/// What `rtw8852c_query_ppdu` puts in the RX status of a matched frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signal {
    /// dBm, from the stronger path.
    pub signal: i8,
    pub chain: [i8; 2],
    /// The report parsed (false: Linux applied all-zero RSSI values).
    pub report_valid: bool,
}

impl Signal {
    pub fn of(p: &PhyPpdu) -> Self {
        Self { signal: raw_to_dbm(p.rssi[0].max(p.rssi[1])), chain: [raw_to_dbm(p.rssi[0]), raw_to_dbm(p.rssi[1])],
            report_valid: p.valid }
    }
}

/// The rate index Linux compares (`rx_status->rate_idx` before the band
/// conversion): legacy index, HT MCS, or VHT/HE MCS by the rate's mode.
pub const fn rate_idx(data_rate: u16) -> u8 {
    let r = data_rate as u32;
    match get(r, s::DATA_RATE_MODE_CTRL_MASK) {
        s::DATA_RATE_MODE_NON_HT => get(r, s::DATA_RATE_NOT_HT_IDX_MASK) as u8,
        s::DATA_RATE_MODE_HT => get(r, s::DATA_RATE_HT_IDX_MASK) as u8,
        _ => get(r, s::DATA_RATE_VHT_HE_IDX_MASK) as u8,
    }
}

/// rtw89_rxdesc_to_nl_he_gi: NL80211_RATE_INFO_HE_GI_0_8 = 0, _1_6 = 1,
/// _3_2 = 2. An unknown value gives 3.2 for a frame (`rx_status` true) and
/// 0xff for a report, so the two never match on it.
pub const fn he_gi(gi_ltf: u8, rx_status: bool) -> u8 {
    match gi_ltf as u32 {
        s::RTW89_GILTF_SGI_4XHE08 | s::RTW89_GILTF_2XHE08 | s::RTW89_GILTF_1XHE08 => 0,
        s::RTW89_GILTF_2XHE16 | s::RTW89_GILTF_1XHE16 => 1,
        s::RTW89_GILTF_LGI_4XHE32 => 2,
        _ => if rx_status { 2 } else { 0xff },
    }
}

/// rtw89_hw_to_rate_info_bw (as a width code: 20, 40, 80, 160 MHz = 0..3).
pub const fn rate_info_bw(hw_bw: u8) -> u8 {
    match hw_bw { 3 => 3, 2 => 2, 1 => 1, _ => 0 }
}

/// rtw89_core_rx_ppdu_match, with `curr` the current PPDU counter.
pub fn matches(curr: u8, report: &RxDesc, frame: &RxDesc) -> bool {
    curr == report.ppdu_cnt
        && rate_idx(frame.data_rate) == rate_idx(report.data_rate)
        && he_gi(frame.gi_ltf, true) == he_gi(report.gi_ltf, false)
        && rate_info_bw(frame.bw) == rate_info_bw(report.bw)
}

/// Linux holds a frame for its PPDU status report when it has a long
/// descriptor and is a management or data frame (`PPDU_FILTER_BITMAP`).
pub const fn waits_for_report(d: &RxDesc) -> bool {
    d.long_rxdesc && (1u32 << (d.frame_type & 0x1f)) & s::PPDU_FILTER_BITMAP != 0
}
