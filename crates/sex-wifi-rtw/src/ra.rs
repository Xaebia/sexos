// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Rate adaptation: what Linux rtw89 tells the 8852C's firmware about a
//! peer so the firmware picks its TX rates, and the firmware's report of
//! the rate it picked.
//!
//! - `sta_update` is `rtw89_phy_ra_sta_update`: the rate mask from the
//!   peer's capabilities (HE MCS map for the peer's width, VHT MCS map,
//!   HT RX mask, the legacy rates of the band), cut to our TX streams and
//!   by the peer's RSSI (`rtw89_phy_ra_mask_rssi`, then
//!   `rtw89_phy_ra_mask_recover`), the width, short GI, STBC / LDPC, DCM,
//!   ER-SU, the 8852C's fixed GI/LTF, and the beamformee CSI fields.
//! - `RaInfo::assoc` adds what `rtw89_phy_ra_assoc` sets (initial rate
//!   level from the RSSI, "update all"); `RaInfo::update` what
//!   `rtw89_phy_ra_update_sta_link` sets from mac80211's change flags.
//! - `payload` / `packet` is `rtw89_fw_h2c_ra` in the 802.11ax layout
//!   (version 0, 16 bytes; CSI fields only with `csi`).
//! - `parse_report` is `__rtw89_phy_c2h_ra_rpt_iter`: mode, MCS / NSS, GI,
//!   width into a `RateInfo`, its bit rate as cfg80211 computes it
//!   (`cfg80211_calculate_bitrate`), the hardware rate code, the A-MSDU
//!   length rtw89 then allows (`get_max_amsdu_len`, `get_max_agg_wait`).
//!
//! No user rate mask (`rtwsta_link->use_cfg_mask`) and no rate pattern
//! (`rtwvif_link->rate_pattern`): those come from `set_bitrate_mask`,
//! which is not implemented; Linux's defaults (all rates) apply. The
//! 8852C is an 802.11ax chip: no EHT (`link_sta->eht_cap.has_eht` is never
//! set by mac80211 for it).

use crate::chan::Band;
use crate::h2c::{self, Header, HEADER_BYTES};
use crate::ra_regs as r;

const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }
const fn get(word: u32, mask: u32) -> u32 { (word & mask) >> mask.trailing_zeros() }
const fn mask64(h: u32) -> u64 { u64::MAX >> (63 - h) }

// ---- include/linux/ieee80211-{ht,vht,he}.h, net/mac80211.h ----

/// IEEE80211_HT_CAP_LDPC_CODING, _SGI_20, _SGI_40, _RX_STBC.
pub const HT_CAP_LDPC_CODING: u16 = 0x0001;
pub const HT_CAP_SGI_20: u16 = 0x0020;
pub const HT_CAP_SGI_40: u16 = 0x0040;
pub const HT_CAP_RX_STBC: u16 = 0x0300;
/// IEEE80211_VHT_CAP_RXLDPC, _SHORT_GI_80, _SHORT_GI_160, _RXSTBC_MASK,
/// _SU_BEAMFORMER_CAPABLE, _MU_BEAMFORMER_CAPABLE.
pub const VHT_CAP_RXLDPC: u32 = 0x0000_0010;
pub const VHT_CAP_SHORT_GI_80: u32 = 0x0000_0020;
pub const VHT_CAP_SHORT_GI_160: u32 = 0x0000_0040;
pub const VHT_CAP_RXSTBC_MASK: u32 = 0x0000_0700;
pub const VHT_CAP_SU_BEAMFORMER_CAPABLE: u32 = 0x0000_0800;
pub const VHT_CAP_MU_BEAMFORMER_CAPABLE: u32 = 0x0008_0000;
/// IEEE80211_HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G (byte 0),
/// CAP1_LDPC_CODING_IN_PAYLOAD, CAP2_STBC_RX_UNDER_80MHZ,
/// CAP3_DCM_MAX_CONST_RX_16_QAM, CAP3_SU_BEAMFORMER, CAP4_MU_BEAMFORMER,
/// CAP6_PARTIAL_BW_EXT_RANGE, CAP7_HE_SU_MU_PPDU_4XLTF_AND_08_US_GI,
/// CAP8_HE_ER_SU_PPDU_4XLTF_AND_08_US_GI.
pub const HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G: u8 = 0x10;
pub const HE_PHY_CAP1_LDPC_CODING_IN_PAYLOAD: u8 = 0x20;
pub const HE_PHY_CAP2_STBC_RX_UNDER_80MHZ: u8 = 0x08;
pub const HE_PHY_CAP3_DCM_MAX_CONST_RX_16_QAM: u8 = 0x18;
pub const HE_PHY_CAP3_SU_BEAMFORMER: u8 = 0x80;
pub const HE_PHY_CAP4_MU_BEAMFORMER: u8 = 0x02;
pub const HE_PHY_CAP6_PARTIAL_BW_EXT_RANGE: u8 = 0x20;
pub const HE_PHY_CAP7_HE_SU_MU_PPDU_4XLTF_AND_08_US_GI: u8 = 0x04;
pub const HE_PHY_CAP8_HE_ER_SU_PPDU_4XLTF_AND_08_US_GI: u8 = 0x01;
/// IEEE80211_RC_BW_CHANGED, _SUPP_RATES_CHANGED, _NSS_CHANGED.
pub const RC_BW_CHANGED: u32 = 1 << 0;
pub const RC_SUPP_RATES_CHANGED: u32 = 1 << 2;
pub const RC_NSS_CHANGED: u32 = 1 << 3;
/// enum rtw89_ra_report_mode (implicit in core.h): LEGACY 0, HT 1, VHT 2, HE 3.
pub const RA_RPT_MODE_LEGACY: u8 = 0;
pub const RA_RPT_MODE_HT: u8 = 1;
pub const RA_RPT_MODE_VHT: u8 = 2;
pub const RA_RPT_MODE_HE: u8 = 3;
/// enum rtw89_phy_c2h_class RTW89_PHY_C2H_CLASS_RA (1) and
/// RTW89_PHY_C2H_FUNC_STS_RPT (0), both implicit in phy.h.
pub const PHY_C2H_CLASS_RA: u8 = 1;
pub const PHY_C2H_FUNC_STS_RPT: u8 = 0;
/// rtw8852c_chip_info.max_amsdu_limit.
pub const MAX_AMSDU_LIMIT: u16 = 8000;
/// sizeof(struct rtw89_h2c_ra).
pub const RA_LEN: usize = 16;

// ---- the peer as mac80211 describes it ----

/// `link_sta->bandwidth` (enum ieee80211_sta_rx_bandwidth).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StaBw {
    #[default]
    Bw20 = 0,
    Bw40 = 1,
    Bw80 = 2,
    Bw160 = 3,
}

/// `link_sta->ht_cap` when `ht_supported`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtCap {
    pub cap: u16,
    /// `mcs.rx_mask[0..4]`.
    pub rx_mask: [u8; 4],
}

/// `link_sta->vht_cap` when `vht_supported`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VhtCap {
    pub cap: u32,
    /// `vht_mcs.rx_mcs_map`.
    pub rx_mcs_map: u16,
}

/// `link_sta->he_cap.he_mcs_nss_supp` RX maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeMcs {
    pub rx_mcs_80: u16,
    pub rx_mcs_160: u16,
    pub rx_mcs_80p80: u16,
}

impl Default for HeMcs {
    /// All "not supported" (3 per stream).
    fn default() -> Self { Self { rx_mcs_80: 0xffff, rx_mcs_160: 0xffff, rx_mcs_80p80: 0xffff } }
}

/// What `rtw89_phy_ra_sta_update` reads of the peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peer {
    /// `link_sta->supp_rates[band]`: bit i = rate i of mac80211's band
    /// (2.4 GHz: rtw89's 12 rates CCK 1/2/5.5/11, OFDM 6..54; 5/6 GHz: the
    /// 8 OFDM rates).
    pub supp_rates: u32,
    pub ht: Option<HtCap>,
    pub vht: Option<VhtCap>,
    /// `he_cap.has_he` with its PHY capabilities and MCS maps.
    pub has_he: bool,
    pub he_phy_cap: [u8; 11],
    pub he_mcs: HeMcs,
    pub bandwidth: StaBw,
    /// `link_sta->rx_nss`.
    pub rx_nss: u8,
}

impl Default for Peer {
    fn default() -> Self {
        Self { supp_rates: 0, ht: None, vht: None, has_he: false, he_phy_cap: [0; 11], he_mcs: HeMcs::default(),
            bandwidth: StaBw::Bw20, rx_nss: 1 }
    }
}

impl Peer {
    /// rtw89_sta_has_beamformer_cap.
    pub fn has_beamformer_cap(&self) -> bool {
        let vht = self.vht.map(|v| v.cap).unwrap_or(0);
        // Linux reads he_cap regardless of has_he (zero when absent).
        let he = if self.has_he { self.he_phy_cap } else { [0; 11] };
        vht & VHT_CAP_MU_BEAMFORMER_CAPABLE != 0 || vht & VHT_CAP_SU_BEAMFORMER_CAPABLE != 0
            || he[3] & HE_PHY_CAP3_SU_BEAMFORMER != 0 || he[4] & HE_PHY_CAP4_MU_BEAMFORMER != 0
    }

    fn he(&self) -> [u8; 11] { if self.has_he { self.he_phy_cap } else { [0; 11] } }

    /// rtw89_sta_link_has_su_mu_4xhe08.
    pub fn has_su_mu_4xhe08(&self) -> bool { self.he()[7] & HE_PHY_CAP7_HE_SU_MU_PPDU_4XLTF_AND_08_US_GI != 0 }

    /// rtw89_sta_link_has_er_su_4xhe08.
    pub fn has_er_su_4xhe08(&self) -> bool { self.he()[8] & HE_PHY_CAP8_HE_ER_SU_PPDU_4XLTF_AND_08_US_GI != 0 }

    /// rtw89_sta_link_can_er on the 8852C: the BSS does HE and allows
    /// ER-SU, and a peer with SU/MU 4x LTF + 0.8 µs also has it for ER-SU.
    pub fn can_er(&self, bss_he_support: bool, bss_er_su_disable: bool) -> bool {
        if !bss_he_support || bss_er_su_disable { return false; }
        !(self.has_su_mu_4xhe08() && !self.has_er_su_4xhe08())
    }
}

// ---- the RA info (struct rtw89_ra_info) ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RaInfo {
    pub mode_ctrl: u8,
    pub bw_cap: u8,
    pub macid: u8,
    pub dcm_cap: bool,
    pub er_cap: bool,
    pub init_rate_lv: u8,
    pub upd_all: bool,
    pub en_sgi: bool,
    pub ldpc_cap: bool,
    pub stbc_cap: bool,
    pub ss_num: u8,
    /// Never set by Linux (zero after the memset).
    pub giltf: u8,
    pub upd_bw_nss_mask: bool,
    pub upd_mask: bool,
    pub ra_mask: u64,
    pub band_num: u8,
    pub ra_csi_rate_en: bool,
    pub fixed_csi_rate_en: bool,
    pub cr_tbl_sel: bool,
    pub fix_giltf_en: bool,
    pub fix_giltf: u8,
    pub partial_bw_er: bool,
    pub csi_mcs_ss_idx: u8,
    pub csi_mode: u8,
    pub csi_gi_ltf: u8,
    pub csi_bw: u8,
    pub band: u8,
}

/// get_mcs_ra_mask: per stream (2 bits of the map, 12 rate bits apart,
/// from bit 12) the MCS range of the map value.
pub const fn mcs_ra_mask(mut mcs_map: u16, highest_mcs: u8, gap: u8) -> u64 {
    let mut m = 0u64;
    let mut i = 0;
    let mut nss = 12;
    while i < 4 {
        match mcs_map & 3 {
            2 => m |= mask64(highest_mcs as u32) << nss,
            1 => m |= mask64((highest_mcs - gap) as u32) << nss,
            0 => m |= mask64((highest_mcs - gap * 2) as u32) << nss,
            _ => {}
        }
        i += 1;
        mcs_map >>= 2;
        nss += 12;
    }
    m
}

/// get_he_ra_mask: the map of the peer's width (160: 80+80 when the peer
/// says so, else 160), MCS 11 / 9 / 7.
pub fn he_ra_mask(p: &Peer) -> u64 {
    let map = match p.bandwidth {
        StaBw::Bw160 => if p.he_phy_cap[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G != 0 {
            p.he_mcs.rx_mcs_80p80
        } else {
            p.he_mcs.rx_mcs_160
        },
        _ => p.he_mcs.rx_mcs_80,
    };
    mcs_ra_mask(map, 11, 2)
}

/// RA_FLOOR_TABLE_SIZE, RA_FLOOR_UP_GAP.
const RA_FLOOR: [u8; 7] = [30, 44, 48, 52, 56, 60, 100];
const RA_FLOOR_UP_GAP: u8 = 3;

/// rtw89_phy_ra_mask_rssi: the rates allowed at a raw RSSI (`ratr_state`
/// as Linux passes it, 0: every level gets the up gap).
pub fn ra_mask_rssi(rssi: u8, ratr_state: u8) -> u64 {
    let rssi = rssi >> 1;
    let mut lv = 0usize;
    for (i, &t) in RA_FLOOR.iter().enumerate() {
        let t = if i >= ratr_state as usize { t + RA_FLOOR_UP_GAP } else { t };
        if rssi < t { lv = i; break; }
    }
    match lv {
        0 => 0xffff_ffff_ffff_ffff,
        1 => 0xffff_ffff_ffff_fff0,
        2 => 0xffff_ffff_ffff_efe0,
        3 => 0xffff_ffff_ffff_cfc0,
        4 => 0xffff_ffff_ffff_8f80,
        _ => 0xffff_ffff_ffff_0f00,
    }
}

/// rtw89_phy_ra_mask_recover.
pub const fn ra_mask_recover(mut m: u64, bak: u64) -> u64 {
    let legacy = r::RA_MASK_CCK_RATES | r::RA_MASK_OFDM_RATES;
    if m & !legacy == 0 { m |= bak & !legacy; }
    if m == 0 { m |= bak & legacy; }
    m
}

const HT_RATES: [u64; 4] = [r::RA_MASK_HT_1SS_RATES, r::RA_MASK_HT_2SS_RATES, r::RA_MASK_HT_3SS_RATES, r::RA_MASK_HT_4SS_RATES];
const VHT_RATES: [u64; 4] = [r::RA_MASK_VHT_1SS_RATES, r::RA_MASK_VHT_2SS_RATES, r::RA_MASK_VHT_3SS_RATES, r::RA_MASK_VHT_4SS_RATES];
const HE_RATES: [u64; 4] = [r::RA_MASK_HE_1SS_RATES, r::RA_MASK_HE_2SS_RATES, r::RA_MASK_HE_3SS_RATES, r::RA_MASK_HE_4SS_RATES];

/// What `rtw89_phy_ra_sta_update` reads besides the peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ctx {
    /// The channel's band and width (`chan->band_type`, `chan->band_width`).
    pub band: Band,
    pub chan_width: u8,
    /// `hal->tx_nss`.
    pub tx_nss: u8,
    /// The peer's MAC id.
    pub macid: u8,
    /// `rtwsta_link->er_cap` (set after the first RA command of an
    /// association, so false there).
    pub er_cap: bool,
    /// `ewma_rssi_read(&rtwsta_link->avg_rssi)` (raw, 2 units per dB).
    pub rssi: u8,
    /// `rtwvif_link->phy_idx`.
    pub phy_idx: u8,
}

/// rtw89_phy_ra_sta_update with no user mask and no rate pattern.
pub fn sta_update(p: &Peer, c: &Ctx, csi: bool) -> RaInfo {
    let mut ra = RaInfo::default();
    let mut mode = 0u32;
    let mut m = 0u64;
    let mut high: &[u64; 4] = &HT_RATES;
    let mut csi_mode = RA_RPT_MODE_LEGACY;
    let (mut stbc, mut ldpc) = (false, false);
    let (mut fix_giltf_en, mut fix_giltf) = (false, 0u8);
    if p.has_he {
        mode |= r::RTW89_RA_MODE_HE;
        csi_mode = RA_RPT_MODE_HE;
        m |= he_ra_mask(p);
        high = &HE_RATES;
        stbc = p.he_phy_cap[2] & HE_PHY_CAP2_STBC_RX_UNDER_80MHZ != 0;
        ldpc = p.he_phy_cap[1] & HE_PHY_CAP1_LDPC_CODING_IN_PAYLOAD != 0;
        // rtw89_phy_ra_gi_ltf without a user mask.
        fix_giltf_en = true;
        fix_giltf = if c.chan_width == r::RTW89_CHANNEL_WIDTH_160 as u8 && p.has_su_mu_4xhe08() {
            r::RTW89_GILTF_SGI_4XHE08 as u8
        } else {
            r::RTW89_GILTF_2XHE08 as u8
        };
    } else if let Some(v) = p.vht {
        mode |= r::RTW89_RA_MODE_VHT;
        csi_mode = RA_RPT_MODE_VHT;
        m |= if p.bandwidth == StaBw::Bw20 { mcs_ra_mask(v.rx_mcs_map, 8, 1) } else { mcs_ra_mask(v.rx_mcs_map, 9, 1) };
        high = &VHT_RATES;
        stbc = v.cap & VHT_CAP_RXSTBC_MASK != 0;
        ldpc = v.cap & VHT_CAP_RXLDPC != 0;
    } else if let Some(h) = p.ht {
        mode |= r::RTW89_RA_MODE_HT;
        csi_mode = RA_RPT_MODE_HT;
        m |= (h.rx_mask[3] as u64) << 48 | (h.rx_mask[2] as u64) << 36 | (h.rx_mask[1] as u64) << 24
            | (h.rx_mask[0] as u64) << 12;
        stbc = h.cap & HT_CAP_RX_STBC != 0;
        ldpc = h.cap & HT_CAP_LDPC_CODING != 0;
    }
    match c.band {
        Band::G2 => {
            m |= p.supp_rates as u64;
            if p.supp_rates & 0xf != 0 { mode |= r::RTW89_RA_MODE_CCK; }
            if p.supp_rates & 0xff0 != 0 { mode |= r::RTW89_RA_MODE_OFDM; }
        }
        Band::G5 | Band::G6 => {
            m |= (p.supp_rates as u64) << 4;
            mode |= r::RTW89_RA_MODE_OFDM;
        }
    }
    let bak = m;
    if mode >= r::RTW89_RA_MODE_HT {
        let mut keep = 0u64;
        for h in high.iter().take(c.tx_nss.min(4) as usize) { keep |= h; }
        if mode & r::RTW89_RA_MODE_OFDM != 0 { keep |= r::RA_MASK_SUBOFDM_RATES; }
        if mode & r::RTW89_RA_MODE_CCK != 0 { keep |= r::RA_MASK_SUBCCK_RATES; }
        m &= keep;
    } else if mode & r::RTW89_RA_MODE_OFDM != 0 {
        m &= r::RA_MASK_OFDM_RATES | r::RA_MASK_SUBCCK_RATES;
    }
    if mode != r::RTW89_RA_MODE_CCK { m &= ra_mask_rssi(c.rssi, 0); }
    m = ra_mask_recover(m, bak);
    // rtw89_phy_ra_mask_cfg without a user mask: all ones.
    let ht_cap = p.ht.map(|h| h.cap).unwrap_or(0);
    let vht_cap = p.vht.map(|v| v.cap);
    let (bw, sgi) = match p.bandwidth {
        StaBw::Bw160 => (r::RTW89_CHANNEL_WIDTH_160, vht_cap.is_some_and(|v| v & VHT_CAP_SHORT_GI_160 != 0)),
        StaBw::Bw80 => (r::RTW89_CHANNEL_WIDTH_80, vht_cap.is_some_and(|v| v & VHT_CAP_SHORT_GI_80 != 0)),
        StaBw::Bw40 => (r::RTW89_CHANNEL_WIDTH_40, p.ht.is_some() && ht_cap & HT_CAP_SGI_40 != 0),
        StaBw::Bw20 => (r::RTW89_CHANNEL_WIDTH_20, p.ht.is_some() && ht_cap & HT_CAP_SGI_20 != 0),
    };
    ra.dcm_cap = p.he()[3] & HE_PHY_CAP3_DCM_MAX_CONST_RX_16_QAM != 0;
    ra.bw_cap = bw as u8;
    ra.er_cap = c.er_cap;
    ra.mode_ctrl = mode as u8;
    ra.macid = c.macid;
    ra.stbc_cap = stbc;
    ra.ldpc_cap = ldpc;
    ra.ss_num = p.rx_nss.min(c.tx_nss).wrapping_sub(1) & 7;
    ra.en_sgi = sgi;
    ra.ra_mask = m;
    ra.fix_giltf_en = fix_giltf_en;
    ra.fix_giltf = fix_giltf;
    ra.partial_bw_er = p.has_he && p.he_phy_cap[6] & HE_PHY_CAP6_PARTIAL_BW_EXT_RANGE != 0;
    ra.band = c.band as u8;
    if csi {
        ra.fixed_csi_rate_en = false;
        ra.ra_csi_rate_en = true;
        ra.cr_tbl_sel = false;
        ra.band_num = c.phy_idx;
        ra.csi_bw = bw as u8;
        ra.csi_gi_ltf = r::RTW89_GILTF_LGI_4XHE32 as u8;
        ra.csi_mcs_ss_idx = 5;
        ra.csi_mode = csi_mode;
    }
    ra
}

impl RaInfo {
    /// rtw89_phy_ra_assoc: the initial rate level from the RSSI in dB above
    /// -110 (`avg_rssi >> RSSI_FACTOR`), and "update all".
    pub fn assoc(mut self, rssi_raw: u8) -> Self {
        let rssi = rssi_raw >> r::RSSI_FACTOR;
        self.init_rate_lv = if rssi > 40 { 1 } else if rssi > 20 { 2 } else if rssi > 1 { 3 } else { 0 };
        self.upd_all = true;
        self
    }

    /// rtw89_phy_ra_update_sta_link: mac80211's change flags.
    pub fn update(mut self, changed: u32) -> Self {
        if changed & RC_SUPP_RATES_CHANGED != 0 { self.upd_mask = true; }
        if changed & (RC_BW_CHANGED | RC_NSS_CHANGED) != 0 { self.upd_bw_nss_mask = true; }
        self
    }
}

/// rtw89_fw_h2c_ra on an 802.11ax chip (`struct rtw89_h2c_ra`).
pub fn payload(ra: &RaInfo, csi: bool) -> [u8; RA_LEN] {
    let b = |v: bool| v as u32;
    let w0 = put(ra.mode_ctrl as u32, r::RTW89_H2C_RA_W0_MODE) | put(ra.bw_cap as u32, r::RTW89_H2C_RA_W0_BW_CAP)
        | put(ra.macid as u32, r::RTW89_H2C_RA_W0_MACID) | put(b(ra.dcm_cap), r::RTW89_H2C_RA_W0_DCM)
        | put(b(ra.er_cap), r::RTW89_H2C_RA_W0_ER) | put(ra.init_rate_lv as u32, r::RTW89_H2C_RA_W0_INIT_RATE_LV)
        | put(b(ra.upd_all), r::RTW89_H2C_RA_W0_UPD_ALL) | put(b(ra.en_sgi), r::RTW89_H2C_RA_W0_SGI)
        | put(b(ra.ldpc_cap), r::RTW89_H2C_RA_W0_LDPC) | put(b(ra.stbc_cap), r::RTW89_H2C_RA_W0_STBC)
        | put(ra.ss_num as u32, r::RTW89_H2C_RA_W0_SS_NUM) | put(ra.giltf as u32, r::RTW89_H2C_RA_W0_GILTF)
        | put(b(ra.upd_bw_nss_mask), r::RTW89_H2C_RA_W0_UPD_BW_NSS_MASK) | put(b(ra.upd_mask), r::RTW89_H2C_RA_W0_UPD_MASK);
    let w1 = put(ra.ra_mask as u32, r::RTW89_H2C_RA_W1_RAMASK_LO32);
    let mut w2 = put((ra.ra_mask >> 32) as u32, r::RTW89_H2C_RA_W2_RAMASK_HI32);
    let mut w3 = put(b(ra.fix_giltf_en), r::RTW89_H2C_RA_W3_FIX_GILTF_EN) | put(ra.fix_giltf as u32, r::RTW89_H2C_RA_W3_FIX_GILTF);
    if csi {
        w2 |= put(1, r::RTW89_H2C_RA_W2_BFEE_CSI_CTL);
        w3 |= put(ra.band_num as u32, r::RTW89_H2C_RA_W3_BAND_NUM) | put(b(ra.cr_tbl_sel), r::RTW89_H2C_RA_W3_CR_TBL_SEL)
            | put(b(ra.fixed_csi_rate_en), r::RTW89_H2C_RA_W3_FIXED_CSI_RATE_EN)
            | put(b(ra.ra_csi_rate_en), r::RTW89_H2C_RA_W3_RA_CSI_RATE_EN)
            | put(ra.csi_mcs_ss_idx as u32, r::RTW89_H2C_RA_W3_FIXED_CSI_MCS_SS_IDX)
            | put(ra.csi_mode as u32, r::RTW89_H2C_RA_W3_FIXED_CSI_MODE)
            | put(ra.csi_gi_ltf as u32, r::RTW89_H2C_RA_W3_FIXED_CSI_GI_LTF)
            | put(ra.csi_bw as u32, r::RTW89_H2C_RA_W3_FIXED_CSI_BW);
    }
    let mut p = [0u8; RA_LEN];
    for (i, w) in [w0, w1, w2, w3].iter().enumerate() { p[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes()); }
    p
}

/// The RA command: OUTSRC / RA / MACIDCFG, no acks asked for.
pub fn packet(ra: &RaInfo, csi: bool, seq: u8) -> [u8; HEADER_BYTES + RA_LEN] {
    h2c::packet(Header::command(r::H2C_CAT_OUTSRC as u8, r::H2C_CL_OUTSRC_RA as u8, r::H2C_FUNC_OUTSRC_RA_MACIDCFG as u8, seq,
        false, false), payload(ra, csi))
}

// ---- the RA report ----

/// rtw89_bitrates (100 kbps): CCK 1, 2, 5.5, 11, OFDM 6..54.
pub const LEGACY_BITRATES: [u16; 12] = [10, 20, 55, 110, 60, 90, 120, 180, 240, 360, 480, 540];

/// enum rate_info_bw of the four widths rtw89 reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RateBw {
    #[default]
    Bw20,
    Bw40,
    Bw80,
    Bw160,
}

/// rtw89_hw_to_rate_info_bw.
pub const fn rate_info_bw(hw_bw: u8) -> RateBw {
    match hw_bw { 3 => RateBw::Bw160, 2 => RateBw::Bw80, 1 => RateBw::Bw40, _ => RateBw::Bw20 }
}

/// What mac80211's `struct rate_info` gets from the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rate {
    /// 100 kbps.
    #[default]
    None,
    Legacy(u16),
    Ht { mcs: u8, sgi: bool },
    Vht { mcs: u8, nss: u8, sgi: bool },
    /// he_gi: NL80211_RATE_INFO_HE_GI_0_8 = 0, _1_6 = 1, _3_2 = 2.
    He { mcs: u8, nss: u8, he_gi: u8 },
}

/// The firmware's report for one peer (`struct rtw89_ra_report`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RaReport {
    pub macid: u16,
    pub rate: Rate,
    pub bw: RateBw,
    /// cfg80211_calculate_bitrate, 100 kbps.
    pub bit_rate: u32,
    /// The hardware rate code (mode 8:7, rate 6:0).
    pub hw_rate: u16,
    pub might_fallback_legacy: bool,
    /// get_max_amsdu_len: what rtw89 sets as `agg.max_rc_amsdu_len`.
    pub amsdu_len: u16,
}

impl RaReport {
    /// get_max_agg_wait with the peer's `max_amsdu_subframes` (0: none).
    pub fn max_agg_wait(&self, max_amsdu_subframes: u8) -> i32 {
        let w = self.amsdu_len as i32 / 1500 - 1;
        if max_amsdu_subframes != 0 { w.min(max_amsdu_subframes as i32 - 1) } else { w }
    }
}

/// cfg80211_calculate_bitrate_ht (bw 40 or not), 100 kbps.
pub fn bitrate_ht(mcs: u8, bw: RateBw, sgi: bool) -> u32 {
    if mcs >= 32 { return 0; }
    let modulation = (mcs & 7) as u32;
    let streams = (mcs >> 3) as u32 + 1;
    let mut b: u32 = if bw == RateBw::Bw40 { 13_500_000 } else { 6_500_000 };
    b *= if modulation < 4 { modulation + 1 } else if modulation == 4 { modulation + 2 } else { modulation + 3 };
    b *= streams;
    if sgi { b = (b / 9) * 10; }
    (b + 50_000) / 100_000
}

const VHT_BASE: [[u32; 12]; 4] = [
    [6_500_000, 13_000_000, 19_500_000, 26_000_000, 39_000_000, 52_000_000, 58_500_000, 65_000_000, 78_000_000, 86_700_000,
        97_500_000, 108_300_000],
    [13_500_000, 27_000_000, 40_500_000, 54_000_000, 81_000_000, 108_000_000, 121_500_000, 135_000_000, 162_000_000,
        180_000_000, 202_500_000, 225_000_000],
    [29_300_000, 58_500_000, 87_800_000, 117_000_000, 175_500_000, 234_000_000, 263_300_000, 292_500_000, 351_000_000,
        390_000_000, 438_800_000, 487_500_000],
    [58_500_000, 117_000_000, 175_500_000, 234_000_000, 351_000_000, 468_000_000, 526_500_000, 585_000_000, 702_000_000,
        780_000_000, 877_500_000, 975_000_000],
];

/// cfg80211_calculate_bitrate_vht, 100 kbps.
pub fn bitrate_vht(mcs: u8, nss: u8, bw: RateBw, sgi: bool) -> u32 {
    if mcs > 11 { return 0; }
    let mut b = VHT_BASE[bw as usize][mcs as usize].wrapping_mul(nss as u32);
    if sgi { b = (b / 9) * 10; }
    (b + 50_000) / 100_000
}

/// cfg80211_calculate_bitrate_he for a full-width PPDU (no RU, no DCM),
/// 100 kbps.
pub fn bitrate_he(mcs: u8, nss: u8, bw: RateBw, he_gi: u8) -> u32 {
    const SCALE: u64 = 6144;
    const DIV: [u64; 14] = [102399, 51201, 34134, 25599, 17067, 12801, 11377, 10239, 8532, 7680, 6828, 6144, 5690, 5120];
    const R160: [u64; 3] = [960_777_777, 907_400_000, 816_666_666];
    const R996: [u64; 3] = [480_388_888, 453_700_000, 408_333_333];
    const R484: [u64; 3] = [229_411_111, 216_666_666, 195_000_000];
    const R242: [u64; 3] = [114_711_111, 108_333_333, 97_500_000];
    if mcs > 13 || he_gi > 2 || !(1..=8).contains(&nss) { return 0; }
    let base = match bw { RateBw::Bw160 => R160, RateBw::Bw80 => R996, RateBw::Bw40 => R484, RateBw::Bw20 => R242 }[he_gi as usize];
    let mut t = base * SCALE / DIV[mcs as usize];
    t = t * nss as u64 / 8;
    (t as u32) / 10_000
}

/// get_max_amsdu_len.
pub const fn max_amsdu_len(bit_rate: u32, might_fallback_legacy: bool) -> u16 {
    if bit_rate < 550 { return 1; }
    if might_fallback_legacy { return 1; }
    if bit_rate < 1800 { return 1200; }
    if bit_rate < 4000 { return 2600; }
    if bit_rate < 7000 { return 3500; }
    MAX_AMSDU_LIMIT
}

/// Whether a C2H is the RA report (category OUTSRC, class RA, STS_RPT).
pub fn is_report(hdr: &crate::c2h::Header) -> bool {
    hdr.category == crate::c2h::CAT_OUTSRC && hdr.class == PHY_C2H_CLASS_RA && hdr.func == PHY_C2H_FUNC_STS_RPT
}

/// __rtw89_phy_c2h_ra_rpt_iter for the 802.11ax format: `body` is the event
/// after its 8-byte header (w2, w3). None when it is shorter than the
/// struct, or a legacy rate index outside rtw89's table (Linux returns
/// without touching the report).
pub fn parse_report(body: &[u8]) -> Option<RaReport> {
    let w = |i: usize| body.get(i * 4..i * 4 + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]));
    let (w2, w3) = (w(0)?, w(1)?);
    let macid = get(w2, r::RTW89_C2H_RA_RPT_W2_MACID) as u16;
    let mut rate = get(w3, r::RTW89_C2H_RA_RPT_W3_MCSNSS) as u8;
    let bw = get(w3, r::RTW89_C2H_RA_RPT_W3_BW) as u8;
    let giltf = get(w3, r::RTW89_C2H_RA_RPT_W3_GILTF) as u8;
    let mode = get(w3, r::RTW89_C2H_RA_RPT_W3_MD_SEL) as u8;
    let rbw = rate_info_bw(bw);
    let nss_mcs = |rate: u8| (get(rate as u32, r::RTW89_RA_RATE_MASK_MCS) as u8, get(rate as u32, r::RTW89_RA_RATE_MASK_NSS) as u8 + 1);
    let (info, bit_rate, mcs) = match mode {
        RA_RPT_MODE_LEGACY => {
            let br = *LEGACY_BITRATES.get(rate as usize)?;
            (Rate::Legacy(br), br as u32, 0)
        }
        RA_RPT_MODE_HT => {
            // 8852C firmware is past OLD_HT_RA_FORMAT (RTL8852A only).
            rate = get(rate as u32, r::RTW89_RA_RATE_MASK_HT_MCS) as u8;
            let sgi = giltf != 0;
            (Rate::Ht { mcs: rate, sgi }, bitrate_ht(rate, rbw, sgi), rate & 7)
        }
        RA_RPT_MODE_VHT => {
            let (mcs, nss) = nss_mcs(rate);
            let sgi = giltf != 0;
            (Rate::Vht { mcs, nss, sgi }, bitrate_vht(mcs, nss, rbw, sgi), mcs)
        }
        _ => {
            // RTW89_RA_RPT_MODE_HE (the 2-bit field has no EHT on this format).
            let (mcs, nss) = nss_mcs(rate);
            let he_gi = match giltf as u32 {
                r::RTW89_GILTF_2XHE08 | r::RTW89_GILTF_1XHE08 => 0,
                r::RTW89_GILTF_2XHE16 | r::RTW89_GILTF_1XHE16 => 1,
                _ => 2,
            };
            (Rate::He { mcs, nss, he_gi }, bitrate_he(mcs, nss, rbw, he_gi), mcs)
        }
    };
    let hw_rate = (put(mode as u32, r::RTW89_HW_RATE_MASK_MOD) | put(rate as u32, r::RTW89_HW_RATE_MASK_VAL)) as u16;
    let might_fallback_legacy = mcs <= 2;
    Some(RaReport { macid, rate: info, bw: rbw, bit_rate, hw_rate, might_fallback_legacy,
        amsdu_len: max_amsdu_len(bit_rate, might_fallback_legacy) })
}

/// The report bytes as the firmware sends them (header and w2/w3), for
/// the simulated chip.
pub fn report_packet(macid: u16, mode: u8, rate: u8, giltf: u8, bw: u8) -> [u8; crate::c2h::HEADER_BYTES + 8] {
    let mut b = [0u8; crate::c2h::HEADER_BYTES + 8];
    let hdr = crate::c2h::Header { category: crate::c2h::CAT_OUTSRC, class: PHY_C2H_CLASS_RA, func: PHY_C2H_FUNC_STS_RPT,
        len: (crate::c2h::HEADER_BYTES + 8) as u16 };
    b[..crate::c2h::HEADER_BYTES].copy_from_slice(&hdr.encode());
    let w2 = put(macid as u32, r::RTW89_C2H_RA_RPT_W2_MACID);
    let w3 = put(rate as u32, r::RTW89_C2H_RA_RPT_W3_MCSNSS) | put(mode as u32, r::RTW89_C2H_RA_RPT_W3_MD_SEL)
        | put(giltf as u32, r::RTW89_C2H_RA_RPT_W3_GILTF) | put(bw as u32, r::RTW89_C2H_RA_RPT_W3_BW);
    b[8..12].copy_from_slice(&w2.to_le_bytes());
    b[12..16].copy_from_slice(&w3.to_le_bytes());
    b
}

// ---- the peer's signal average ----

/// Linux's `DECLARE_EWMA(rssi, 10, 16)` (also `evm`, `snr`): 10 fraction
/// bits, weight 1/16; the first sample is taken as is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ewma16(u32);

impl Ewma16 {
    pub fn add(&mut self, v: u8) {
        let x = (v as u32) << 10;
        self.0 = if self.0 == 0 { x } else { ((self.0 << 4) - self.0 + x) >> 4 };
    }
    pub fn read(&self) -> u8 { (self.0 >> 10) as u8 }
}
