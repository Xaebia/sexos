// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! HT / VHT / HE for a station on the 8852C: what the chip says it can do,
//! what goes into the association request, what is agreed with the AP, and
//! the channel the connection uses.
//!
//! - Our capabilities are rtw89's (`rtw89_init_ht_cap`, `rtw89_init_vht_cap`,
//!   `rtw89_init_he_cap` for a station; no EHT on the 8852C, whose
//!   `support_bandwidths` are 20/40/80/160 MHz and `max_vht_mpdu_cap` is
//!   11454). `SUPPORTS_VHT_EXT_NSS_BW` is set because the chip does 160 MHz.
//! - The connection mode and channel are mac80211's
//!   (`ieee80211_determine_our_sta_mode`, `ieee80211_determine_ap_chan`,
//!   `ieee80211_chandef_ht_oper`, `ieee80211_chandef_vht_oper`, the MCS
//!   checks of `ieee80211_determine_chan_mode`), without a regulatory
//!   database: every channel of the scan list counts as usable for every
//!   width the AP names.
//! - The elements of the association request are mac80211's
//!   (`ieee80211_add_link_elems`: rates, HT with the SM power save bits,
//!   VHT restricted to the AP's beamformer abilities, HE adjusted to the
//!   bandwidth limit; `ieee80211_add_wmm_info_ie`).
//! - What is agreed is mac80211's `link_sta` (`ieee80211_ht_cap_ie_to_sta_ht_cap`,
//!   `ieee80211_vht_cap_ie_to_sta_vht_cap`, `_ieee80211_he_cap_ie_to_sta_he_cap`,
//!   `ieee80211_sta_init_nss_bw_capa`) in the form `join::StaInfo` carries.
//!
//! 6 GHz is not handled (a 6 GHz BSS needs the HE 6 GHz capability and
//! operation and the regulatory connectivity element): `determine` refuses it.

use crate::chan::{Band, Bw, Chan};
use crate::join::{StaInfo, HE_PPE_THRES_MAX_LEN};
use crate::ra::{HeMcs, HtCap, StaBw, VhtCap};

// ---- include/linux/ieee80211-ht.h ----

pub const HT_CAP_LDPC_CODING: u16 = 0x0001;
pub const HT_CAP_SUP_WIDTH_20_40: u16 = 0x0002;
pub const HT_CAP_SM_PS: u16 = 0x000c;
pub const HT_CAP_SM_PS_SHIFT: u16 = 2;
pub const HT_CAP_GRN_FLD: u16 = 0x0010;
pub const HT_CAP_SGI_20: u16 = 0x0020;
pub const HT_CAP_SGI_40: u16 = 0x0040;
pub const HT_CAP_TX_STBC: u16 = 0x0080;
pub const HT_CAP_RX_STBC: u16 = 0x0300;
pub const HT_CAP_RX_STBC_SHIFT: u16 = 8;
pub const HT_CAP_MAX_AMSDU: u16 = 0x0800;
pub const HT_CAP_DSSSCCK40: u16 = 0x1000;
pub const WLAN_HT_CAP_SM_PS_DISABLED: u16 = 3;
pub const HT_MCS_MASK_LEN: usize = 10;
pub const HT_MCS_TX_DEFINED: u8 = 0x01;
pub const HT_MCS_TX_RX_DIFF: u8 = 0x02;
pub const HT_MCS_TX_MAX_STREAMS_MASK: u8 = 0x0c;
pub const HT_MCS_TX_MAX_STREAMS_SHIFT: u8 = 2;
pub const HT_MCS_TX_MAX_STREAMS: usize = 4;
pub const HT_MCS_TX_UNEQUAL_MODULATION: u8 = 0x10;
/// IEEE80211_HT_MCS_UNEQUAL_MODULATION_START (33) / 8.
pub const HT_MCS_UNEQUAL_MODULATION_START_BYTE: usize = 4;
pub const HT_AMPDU_PARM_FACTOR: u8 = 0x03;
pub const HT_AMPDU_PARM_DENSITY: u8 = 0x1c;
pub const HT_AMPDU_PARM_DENSITY_SHIFT: u8 = 2;
pub const HT_MAX_AMPDU_64K: u8 = 3;
pub const HT_MPDU_DENSITY_NONE: u8 = 0;
pub const HT_PARAM_CHA_SEC_OFFSET: u8 = 0x03;
pub const HT_PARAM_CHA_SEC_NONE: u8 = 0x00;
pub const HT_PARAM_CHA_SEC_ABOVE: u8 = 0x01;
pub const HT_PARAM_CHA_SEC_BELOW: u8 = 0x03;
pub const HT_OP_MODE_CCFS2_SHIFT: u16 = 5;
pub const HT_OP_MODE_CCFS2_MASK: u16 = 0x1fe0;
/// sizeof(struct ieee80211_ht_cap), sizeof(struct ieee80211_ht_operation).
pub const HT_CAP_LEN: usize = 26;
pub const HT_OPER_LEN: usize = 22;

// ---- include/linux/ieee80211-vht.h ----

pub const VHT_CAP_MAX_MPDU_LENGTH_11454: u32 = 0x0000_0002;
pub const VHT_CAP_MAX_MPDU_MASK: u32 = 0x0000_0003;
pub const VHT_CAP_SUPP_CHAN_WIDTH_160MHZ: u32 = 0x0000_0004;
pub const VHT_CAP_SUPP_CHAN_WIDTH_160_80PLUS80MHZ: u32 = 0x0000_0008;
pub const VHT_CAP_SUPP_CHAN_WIDTH_MASK: u32 = 0x0000_000c;
pub const VHT_CAP_SUPP_CHAN_WIDTH_SHIFT: u32 = 2;
pub const VHT_CAP_RXLDPC: u32 = 0x0000_0010;
pub const VHT_CAP_SHORT_GI_80: u32 = 0x0000_0020;
pub const VHT_CAP_SHORT_GI_160: u32 = 0x0000_0040;
pub const VHT_CAP_TXSTBC: u32 = 0x0000_0080;
pub const VHT_CAP_RXSTBC_1: u32 = 0x0000_0100;
pub const VHT_CAP_RXSTBC_MASK: u32 = 0x0000_0700;
pub const VHT_CAP_SU_BEAMFORMER_CAPABLE: u32 = 0x0000_0800;
pub const VHT_CAP_SU_BEAMFORMEE_CAPABLE: u32 = 0x0000_1000;
pub const VHT_CAP_BEAMFORMEE_STS_SHIFT: u32 = 13;
pub const VHT_CAP_BEAMFORMEE_STS_MASK: u32 = 7 << VHT_CAP_BEAMFORMEE_STS_SHIFT;
pub const VHT_CAP_SOUNDING_DIMENSIONS_MASK: u32 = 7 << 16;
pub const VHT_CAP_MU_BEAMFORMER_CAPABLE: u32 = 0x0008_0000;
pub const VHT_CAP_MU_BEAMFORMEE_CAPABLE: u32 = 0x0010_0000;
pub const VHT_CAP_VHT_TXOP_PS: u32 = 0x0020_0000;
pub const VHT_CAP_HTC_VHT: u32 = 0x0040_0000;
pub const VHT_CAP_MAX_A_MPDU_LENGTH_EXPONENT_MASK: u32 = 7 << 23;
pub const VHT_CAP_VHT_LINK_ADAPTATION_VHT_MRQ_MFB: u32 = 0x0c00_0000;
pub const VHT_CAP_VHT_LINK_ADAPTATION_VHT_UNSOL_MFB: u32 = 0x0800_0000;
pub const VHT_CAP_RX_ANTENNA_PATTERN: u32 = 0x1000_0000;
pub const VHT_CAP_TX_ANTENNA_PATTERN: u32 = 0x2000_0000;
pub const VHT_CAP_EXT_NSS_BW_SHIFT: u32 = 30;
pub const VHT_CAP_EXT_NSS_BW_MASK: u32 = 0xc000_0000;
pub const VHT_EXT_NSS_BW_CAPABLE: u16 = 1 << 13;
pub const VHT_MCS_SUPPORT_0_9: u16 = 2;
pub const VHT_MCS_NOT_SUPPORTED: u16 = 3;
pub const VHT_CHANWIDTH_USE_HT: u8 = 0;
pub const VHT_CHANWIDTH_80MHZ: u8 = 1;
pub const VHT_CHANWIDTH_160MHZ: u8 = 2;
pub const VHT_CHANWIDTH_80P80MHZ: u8 = 3;
/// sizeof(struct ieee80211_vht_cap), sizeof(struct ieee80211_vht_operation).
pub const VHT_CAP_LEN: usize = 12;
pub const VHT_OPER_LEN: usize = 5;

// ---- include/linux/ieee80211-he.h ----

pub const HE_MAC_CAP0_HTC_HE: u8 = 0x01;
pub const HE_MAC_CAP1_TF_MAC_PAD_DUR_16US: u8 = 0x08;
pub const HE_MAC_CAP2_ALL_ACK: u8 = 0x02;
pub const HE_MAC_CAP2_BSR: u8 = 0x08;
pub const HE_MAC_CAP3_MAX_AMPDU_LEN_EXP_EXT_2: u8 = 0x10;
pub const HE_MAC_CAP4_OPS: u8 = 0x20;
pub const HE_MAC_CAP4_AMSDU_IN_AMPDU: u8 = 0x40;
pub const HE_MAC_CAP5_HT_VHT_TRIG_FRAME_RX: u8 = 0x80;
pub const HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_IN_2G: u8 = 0x02;
pub const HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_80MHZ_IN_5G: u8 = 0x04;
pub const HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G: u8 = 0x08;
pub const HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G: u8 = 0x10;
pub const HE_PHY_CAP1_DEVICE_CLASS_A: u8 = 0x10;
pub const HE_PHY_CAP1_LDPC_CODING_IN_PAYLOAD: u8 = 0x20;
pub const HE_PHY_CAP1_HE_LTF_AND_GI_FOR_HE_PPDUS_0_8US: u8 = 0x40;
pub const HE_PHY_CAP2_NDP_4X_LTF_AND_3_2US: u8 = 0x02;
pub const HE_PHY_CAP2_STBC_TX_UNDER_80MHZ: u8 = 0x04;
pub const HE_PHY_CAP2_STBC_RX_UNDER_80MHZ: u8 = 0x08;
pub const HE_PHY_CAP2_DOPPLER_TX: u8 = 0x10;
pub const HE_PHY_CAP3_DCM_MAX_CONST_TX_16_QAM: u8 = 0x03;
pub const HE_PHY_CAP3_DCM_MAX_TX_NSS_2: u8 = 0x04;
pub const HE_PHY_CAP3_DCM_MAX_CONST_RX_16_QAM: u8 = 0x18;
pub const HE_PHY_CAP4_SU_BEAMFORMEE: u8 = 0x01;
pub const HE_PHY_CAP4_BEAMFORMEE_MAX_STS_UNDER_80MHZ_4: u8 = 0x0c;
pub const HE_PHY_CAP4_BEAMFORMEE_MAX_STS_ABOVE_80MHZ_4: u8 = 0x60;
pub const HE_PHY_CAP5_BEAMFORMEE_NUM_SND_DIM_ABOVE_80MHZ_MASK: u8 = 0x38;
pub const HE_PHY_CAP5_NG16_SU_FEEDBACK: u8 = 0x40;
pub const HE_PHY_CAP5_NG16_MU_FEEDBACK: u8 = 0x80;
pub const HE_PHY_CAP6_CODEBOOK_SIZE_42_SU: u8 = 0x01;
pub const HE_PHY_CAP6_CODEBOOK_SIZE_75_MU: u8 = 0x02;
pub const HE_PHY_CAP6_TRIG_SU_BEAMFORMING_FB: u8 = 0x04;
pub const HE_PHY_CAP6_PARTIAL_BW_EXT_RANGE: u8 = 0x20;
pub const HE_PHY_CAP6_PPE_THRESHOLD_PRESENT: u8 = 0x80;
pub const HE_PHY_CAP7_POWER_BOOST_FACTOR_SUPP: u8 = 0x02;
pub const HE_PHY_CAP7_HE_SU_MU_PPDU_4XLTF_AND_08_US_GI: u8 = 0x04;
pub const HE_PHY_CAP7_MAX_NC_1: u8 = 0x08;
pub const HE_PHY_CAP7_STBC_TX_ABOVE_80MHZ: u8 = 0x40;
pub const HE_PHY_CAP7_STBC_RX_ABOVE_80MHZ: u8 = 0x80;
pub const HE_PHY_CAP8_HE_ER_SU_PPDU_4XLTF_AND_08_US_GI: u8 = 0x01;
pub const HE_PHY_CAP8_20MHZ_IN_160MHZ_HE_PPDU: u8 = 0x04;
pub const HE_PHY_CAP8_80MHZ_IN_160MHZ_HE_PPDU: u8 = 0x08;
pub const HE_PHY_CAP8_HE_ER_SU_1XLTF_AND_08_US_GI: u8 = 0x10;
pub const HE_PHY_CAP8_DCM_MAX_RU_242: u8 = 0x00;
pub const HE_PHY_CAP8_DCM_MAX_RU_484: u8 = 0x40;
pub const HE_PHY_CAP8_DCM_MAX_RU_996: u8 = 0x80;
pub const HE_PHY_CAP8_DCM_MAX_RU_2X996: u8 = 0xc0;
pub const HE_PHY_CAP8_DCM_MAX_RU_MASK: u8 = 0xc0;
pub const HE_PHY_CAP9_LONGER_THAN_16_SIGB_OFDM_SYM: u8 = 0x01;
pub const HE_PHY_CAP9_TX_1024_QAM_LESS_THAN_242_TONE_RU: u8 = 0x04;
pub const HE_PHY_CAP9_RX_1024_QAM_LESS_THAN_242_TONE_RU: u8 = 0x08;
pub const HE_PHY_CAP9_RX_FULL_BW_SU_USING_MU_WITH_COMP_SIGB: u8 = 0x10;
pub const HE_PHY_CAP9_RX_FULL_BW_SU_USING_MU_WITH_NON_COMP_SIGB: u8 = 0x20;
pub const HE_PHY_CAP9_NOMINAL_PKT_PADDING_16US: u8 = 0x2;
pub const HE_PHY_CAP9_NOMINAL_PKT_PADDING_MASK: u8 = 0xc0;
pub const HE_MCS_SUPPORT_0_11: u16 = 2;
pub const HE_MCS_NOT_SUPPORTED: u16 = 3;
pub const HE_OPERATION_VHT_OPER_INFO: u32 = 0x0000_4000;
pub const HE_OPERATION_CO_HOSTED_BSS: u32 = 0x0000_8000;
pub const HE_OPERATION_ER_SU_DISABLE: u32 = 0x0001_0000;
pub const HE_OPERATION_6GHZ_OP_INFO: u32 = 0x0002_0000;
pub const HE_OPERATION_BSS_COLOR_MASK: u32 = 0x3f00_0000;
pub const HE_OPERATION_BSS_COLOR_DISABLED: u32 = 0x8000_0000;
pub const PPE_THRES_RU_INDEX_BITMASK_MASK: u8 = 0x78;
pub const PPE_THRES_NSS_MASK: u8 = 0x07;
pub const PPE_THRES_INFO_PPET_SIZE: u32 = 3;

// ---- include/linux/ieee80211.h ----

pub const WLAN_EID_SSID: u8 = 0;
pub const WLAN_EID_SUPP_RATES: u8 = 1;
pub const WLAN_EID_HT_CAPABILITY: u8 = 45;
pub const WLAN_EID_RSN: u8 = 48;
pub const WLAN_EID_EXT_SUPP_RATES: u8 = 50;
pub const WLAN_EID_HT_OPERATION: u8 = 61;
pub const WLAN_EID_VHT_CAPABILITY: u8 = 191;
pub const WLAN_EID_VHT_OPERATION: u8 = 192;
pub const WLAN_EID_VENDOR_SPECIFIC: u8 = 221;
pub const WLAN_EID_EXTENSION: u8 = 255;
pub const WLAN_EID_EXT_HE_CAPABILITY: u8 = 35;
pub const WLAN_EID_EXT_HE_OPERATION: u8 = 36;
pub const WLAN_EID_EXT_HE_MU_EDCA: u8 = 38;
/// WLAN_OUI_MICROSOFT, WLAN_OUI_TYPE_MICROSOFT_WMM, the WMM info / param
/// subtypes (ieee802_11_parse_vendor_specific).
pub const WLAN_OUI_MICROSOFT: [u8; 3] = [0x00, 0x50, 0xf2];
pub const WLAN_OUI_TYPE_MICROSOFT_WMM: u8 = 2;
pub const WMM_INFO_SUBTYPE: u8 = 0;
pub const WMM_PARAM_SUBTYPE: u8 = 1;
/// IEEE80211_HE_MCS_NSS / PPE / operation byte offsets of the fixed parts.
pub const HE_CAP_FIXED_LEN: usize = 6 + 11;
/// The most this keeps of an AP's HE capabilities element (fixed part, three
/// MCS/NSS pairs, the largest PPE thresholds field).
pub const HE_CAP_MAX: usize = HE_CAP_FIXED_LEN + 12 + HE_PPE_THRES_MAX_LEN;
pub const HE_OPER_MAX: usize = 6 + 3 + 1 + 5;
/// The WMM parameter element body after the OUI / type / subtype / version
/// (`elems->wmm_param` starts at the OUI: 8 bytes before the AC records).
pub const WMM_PARAM_LEN: usize = 24;
/// struct ieee80211_mu_edca_param_set: QoS info + 4 records of 3 bytes.
pub const MU_EDCA_LEN: usize = 13;
/// Supported rates and extended supported rates, together.
pub const RATES_MAX: usize = 16;

// ---- the 8852C (rtw8852c_chip_info) ----

/// `max_vht_mpdu_cap`, `max_tx_agg_num`, `max_rx_agg_num`.
pub const MAX_VHT_MPDU_CAP: u32 = VHT_CAP_MAX_MPDU_LENGTH_11454;
pub const MAX_TX_AGG_NUM: u16 = 128;
pub const MAX_RX_AGG_NUM: u16 = 64;

/// rtw89's bitrates in 100 kbit/s, the 2.4 GHz band's 12 then the 5 GHz
/// band's 8 (`rtw89_bitrates`, `rtw89_sband_5ghz.bitrates` = +4).
pub const BITRATES: [u16; 12] = [10, 20, 55, 110, 60, 90, 120, 180, 240, 360, 480, 540];

fn band_rates(band: Band) -> &'static [u16] { if band == Band::G2 { &BITRATES } else { &BITRATES[4..] } }

// ---- our capabilities ----

/// `struct ieee80211_sta_ht_cap` of the band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HtSta {
    pub supported: bool,
    pub cap: u16,
    pub ampdu_factor: u8,
    pub ampdu_density: u8,
    pub rx_mask: [u8; HT_MCS_MASK_LEN],
    pub rx_highest: u16,
    pub tx_params: u8,
}

impl HtSta {
    pub const NONE: Self = Self { supported: false, cap: 0, ampdu_factor: 0, ampdu_density: 0, rx_mask: [0; HT_MCS_MASK_LEN],
        rx_highest: 0, tx_params: 0 };
}

/// `struct ieee80211_sta_vht_cap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VhtSta {
    pub supported: bool,
    pub cap: u32,
    pub rx_mcs_map: u16,
    pub rx_highest: u16,
    pub tx_mcs_map: u16,
    pub tx_highest: u16,
}

impl VhtSta {
    pub const NONE: Self = Self { supported: false, cap: 0, rx_mcs_map: 0, rx_highest: 0, tx_mcs_map: 0, tx_highest: 0 };
}

/// `struct ieee80211_sta_he_cap` (MCS maps 80, 160, 80+80; PPE thresholds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeSta {
    pub has_he: bool,
    pub mac: [u8; 6],
    pub phy: [u8; 11],
    /// rx_mcs_80, tx_mcs_80, rx_mcs_160, tx_mcs_160, rx_mcs_80p80, tx_mcs_80p80.
    pub mcs: [u16; 6],
    pub ppe: [u8; HE_PPE_THRES_MAX_LEN],
}

impl HeSta {
    pub const NONE: Self = Self { has_he: false, mac: [0; 6], phy: [0; 11], mcs: [0; 6], ppe: [0; HE_PPE_THRES_MAX_LEN] };
}

/// `chip->support_bandwidths & BIT(NL80211_CHAN_WIDTH_160)`: the 8852C does.
const SUPPORT_160: bool = true;

/// rtw89_init_ht_cap (2.4 and 5 GHz bands) for `hal->rx_nss` streams.
pub fn own_ht(rx_nss: u8) -> HtSta {
    const HIGHEST: [u16; 4] = [150, 300, 450, 600];
    let nss = rx_nss.clamp(1, 4) as usize;
    let mut rx_mask = [0u8; HT_MCS_MASK_LEN];
    for m in rx_mask.iter_mut().take(nss) { *m = 0xff; }
    rx_mask[4] = 0x01;
    HtSta {
        supported: true,
        cap: HT_CAP_SGI_20 | HT_CAP_MAX_AMSDU | HT_CAP_TX_STBC | 1 << HT_CAP_RX_STBC_SHIFT | HT_CAP_LDPC_CODING
            | HT_CAP_SUP_WIDTH_20_40 | HT_CAP_DSSSCCK40 | HT_CAP_SGI_40,
        ampdu_factor: HT_MAX_AMPDU_64K,
        ampdu_density: HT_MPDU_DENSITY_NONE,
        rx_mask,
        rx_highest: HIGHEST[nss - 1],
        tx_params: HT_MCS_TX_DEFINED,
    }
}

/// rtw89_init_vht_cap (5 GHz band only) with SUPPORTS_VHT_EXT_NSS_BW.
pub fn own_vht(tx_nss: u8, rx_nss: u8) -> VhtSta {
    const HIGHEST_BW160: [u16; 4] = [867, 1733, 2600, 3467];
    let (tx, rx) = (tx_nss.clamp(1, 4), rx_nss.clamp(1, 4));
    let map = |n: u8| (0..8).fold(0u16, |m, i| m | if i < n { VHT_MCS_SUPPORT_0_9 } else { VHT_MCS_NOT_SUPPORTED } << (i * 2));
    let sts_cap = 3u32;
    let mut cap = MAX_VHT_MPDU_CAP | VHT_CAP_SHORT_GI_80 | VHT_CAP_RXSTBC_1 | VHT_CAP_HTC_VHT
        | VHT_CAP_MAX_A_MPDU_LENGTH_EXPONENT_MASK | VHT_CAP_TXSTBC | VHT_CAP_RXLDPC | VHT_CAP_MU_BEAMFORMEE_CAPABLE
        | VHT_CAP_SU_BEAMFORMEE_CAPABLE | sts_cap << VHT_CAP_BEAMFORMEE_STS_SHIFT;
    if SUPPORT_160 { cap |= VHT_CAP_SUPP_CHAN_WIDTH_160MHZ | VHT_CAP_SHORT_GI_160; }
    VhtSta {
        supported: true, cap, rx_mcs_map: map(rx), tx_mcs_map: map(tx), rx_highest: HIGHEST_BW160[rx as usize - 1],
        tx_highest: HIGHEST_BW160[tx as usize - 1] | VHT_EXT_NSS_BW_CAPABLE,
    }
}

/// rtw89_init_he_cap for a station on `band` (the 8852C: no NG16 limit).
pub fn own_he(band: Band, rx_nss: u8) -> HeSta {
    let nss = rx_nss.clamp(1, 8);
    let map = (0..8).fold(0u16, |m, i| m | if i < nss { HE_MCS_SUPPORT_0_11 } else { HE_MCS_NOT_SUPPORTED } << (i * 2));
    let mut mac = [0u8; 6];
    mac[0] = HE_MAC_CAP0_HTC_HE;
    mac[1] = HE_MAC_CAP1_TF_MAC_PAD_DUR_16US;
    mac[2] = HE_MAC_CAP2_ALL_ACK | HE_MAC_CAP2_BSR;
    mac[3] = HE_MAC_CAP3_MAX_AMPDU_LEN_EXP_EXT_2;
    mac[4] = HE_MAC_CAP4_OPS | HE_MAC_CAP4_AMSDU_IN_AMPDU;
    mac[5] = HE_MAC_CAP5_HT_VHT_TRIG_FRAME_RX;
    let mut phy = [0u8; 11];
    phy[0] = if band == Band::G2 {
        HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_IN_2G
    } else {
        HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_80MHZ_IN_5G | if SUPPORT_160 { HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G } else { 0 }
    };
    phy[1] = HE_PHY_CAP1_DEVICE_CLASS_A | HE_PHY_CAP1_LDPC_CODING_IN_PAYLOAD | HE_PHY_CAP1_HE_LTF_AND_GI_FOR_HE_PPDUS_0_8US;
    phy[2] = HE_PHY_CAP2_NDP_4X_LTF_AND_3_2US | HE_PHY_CAP2_STBC_TX_UNDER_80MHZ | HE_PHY_CAP2_STBC_RX_UNDER_80MHZ
        | HE_PHY_CAP2_DOPPLER_TX;
    phy[3] = HE_PHY_CAP3_DCM_MAX_CONST_RX_16_QAM | HE_PHY_CAP3_DCM_MAX_CONST_TX_16_QAM | HE_PHY_CAP3_DCM_MAX_TX_NSS_2;
    phy[4] = HE_PHY_CAP4_SU_BEAMFORMEE | HE_PHY_CAP4_BEAMFORMEE_MAX_STS_UNDER_80MHZ_4
        | if SUPPORT_160 { HE_PHY_CAP4_BEAMFORMEE_MAX_STS_ABOVE_80MHZ_4 } else { 0 };
    phy[5] = HE_PHY_CAP5_NG16_SU_FEEDBACK | HE_PHY_CAP5_NG16_MU_FEEDBACK;
    phy[6] = HE_PHY_CAP6_CODEBOOK_SIZE_42_SU | HE_PHY_CAP6_CODEBOOK_SIZE_75_MU | HE_PHY_CAP6_TRIG_SU_BEAMFORMING_FB
        | HE_PHY_CAP6_PARTIAL_BW_EXT_RANGE;
    phy[7] = HE_PHY_CAP7_POWER_BOOST_FACTOR_SUPP | HE_PHY_CAP7_HE_SU_MU_PPDU_4XLTF_AND_08_US_GI | HE_PHY_CAP7_MAX_NC_1;
    phy[8] = HE_PHY_CAP8_HE_ER_SU_PPDU_4XLTF_AND_08_US_GI | HE_PHY_CAP8_HE_ER_SU_1XLTF_AND_08_US_GI | HE_PHY_CAP8_DCM_MAX_RU_996
        | if SUPPORT_160 { HE_PHY_CAP8_20MHZ_IN_160MHZ_HE_PPDU | HE_PHY_CAP8_80MHZ_IN_160MHZ_HE_PPDU } else { 0 };
    phy[9] = HE_PHY_CAP9_LONGER_THAN_16_SIGB_OFDM_SYM | HE_PHY_CAP9_RX_1024_QAM_LESS_THAN_242_TONE_RU
        | HE_PHY_CAP9_RX_FULL_BW_SU_USING_MU_WITH_COMP_SIGB | HE_PHY_CAP9_RX_FULL_BW_SU_USING_MU_WITH_NON_COMP_SIGB
        | (HE_PHY_CAP9_NOMINAL_PKT_PADDING_16US << HE_PHY_CAP9_NOMINAL_PKT_PADDING_MASK.trailing_zeros())
        | HE_PHY_CAP9_TX_1024_QAM_LESS_THAN_242_TONE_RU;
    let mut mcs = [0u16; 6];
    mcs[0] = map;
    mcs[1] = map;
    if SUPPORT_160 { mcs[2] = map; mcs[3] = map; }
    HeSta { has_he: true, mac, phy, mcs, ppe: [0; HE_PPE_THRES_MAX_LEN] }
}

/// What this station offers on a band (`sband` and its station iftype data).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Own {
    pub band: Band,
    pub ht: HtSta,
    pub vht: VhtSta,
    pub he: HeSta,
}

impl Own {
    /// rtw89_core_set_supported_band: HT on 2.4 and 5 GHz, VHT on 5 GHz,
    /// HE on all bands.
    pub fn rtl8852c(band: Band, tx_nss: u8, rx_nss: u8) -> Self {
        Self {
            band,
            ht: if band == Band::G6 { HtSta::NONE } else { own_ht(rx_nss) },
            vht: if band == Band::G5 { own_vht(tx_nss, rx_nss) } else { VhtSta::NONE },
            he: own_he(band, rx_nss),
        }
    }
}

// ---- the AP's elements ----

/// The elements of a beacon, probe response or association response that
/// these steps read, kept as their bytes (bounded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApElems {
    /// Supported rates then extended supported rates (500 kbit/s units,
    /// basic bit included).
    pub rates: [u8; RATES_MAX],
    pub rates_len: u8,
    pub ht_cap: Option<[u8; HT_CAP_LEN]>,
    pub ht_oper: Option<[u8; HT_OPER_LEN]>,
    pub vht_cap: Option<[u8; VHT_CAP_LEN]>,
    pub vht_oper: Option<[u8; VHT_OPER_LEN]>,
    pub he_cap: [u8; HE_CAP_MAX],
    pub he_cap_len: u8,
    pub he_oper: [u8; HE_OPER_MAX],
    pub he_oper_len: u8,
    /// The WMM parameter element from its OUI on (`elems->wmm_param`).
    pub wmm_param: Option<[u8; WMM_PARAM_LEN]>,
    /// A WMM information or parameter element was there (`bss->wmm_used`).
    pub wmm_used: bool,
    pub mu_edca: Option<[u8; MU_EDCA_LEN]>,
}

impl Default for ApElems {
    fn default() -> Self {
        Self { rates: [0; RATES_MAX], rates_len: 0, ht_cap: None, ht_oper: None, vht_cap: None, vht_oper: None,
            he_cap: [0; HE_CAP_MAX], he_cap_len: 0, he_oper: [0; HE_OPER_MAX], he_oper_len: 0, wmm_param: None,
            wmm_used: false, mu_edca: None }
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 { u16::from_le_bytes([b[i], b[i + 1]]) }
fn u32_at(b: &[u8], i: usize) -> u32 { u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }

/// ieee80211_he_mcs_nss_size.
pub fn he_mcs_nss_size(phy0: u8) -> usize {
    4 + if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G != 0 { 4 } else { 0 }
        + if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G != 0 { 4 } else { 0 }
}

/// ieee80211_he_ppe_size.
pub fn he_ppe_size(ppe_thres_hdr: u8, phy: &[u8; 11]) -> usize {
    if phy[6] & HE_PHY_CAP6_PPE_THRESHOLD_PRESENT == 0 { return 0; }
    let n = (ppe_thres_hdr & PPE_THRES_RU_INDEX_BITMASK_MASK).count_ones() * (1 + (ppe_thres_hdr & PPE_THRES_NSS_MASK) as u32);
    ((n * PPE_THRES_INFO_PPET_SIZE * 2 + 7) as usize).div_ceil(8)
}

impl ApElems {
    /// Walks `ies` (element id, length, body ...); malformed tails stop
    /// the walk. The first of each element counts, as in mac80211.
    pub fn parse(ies: &[u8]) -> Self {
        let mut e = Self::default();
        let mut rest = ies;
        while rest.len() >= 2 {
            let (id, len) = (rest[0], rest[1] as usize);
            if 2 + len > rest.len() { break; }
            let b = &rest[2..2 + len];
            rest = &rest[2 + len..];
            match id {
                WLAN_EID_SUPP_RATES | WLAN_EID_EXT_SUPP_RATES => for &r in b {
                    if (e.rates_len as usize) < RATES_MAX { e.rates[e.rates_len as usize] = r; e.rates_len += 1; }
                },
                WLAN_EID_HT_CAPABILITY if len >= HT_CAP_LEN && e.ht_cap.is_none() => e.ht_cap = b[..HT_CAP_LEN].try_into().ok(),
                WLAN_EID_HT_OPERATION if len >= HT_OPER_LEN && e.ht_oper.is_none() => e.ht_oper = b[..HT_OPER_LEN].try_into().ok(),
                WLAN_EID_VHT_CAPABILITY if len >= VHT_CAP_LEN && e.vht_cap.is_none() => e.vht_cap = b[..VHT_CAP_LEN].try_into().ok(),
                WLAN_EID_VHT_OPERATION if len >= VHT_OPER_LEN && e.vht_oper.is_none() => e.vht_oper = b[..VHT_OPER_LEN].try_into().ok(),
                WLAN_EID_VENDOR_SPECIFIC if len >= 5 && b[..3] == WLAN_OUI_MICROSOFT && b[3] == WLAN_OUI_TYPE_MICROSOFT_WMM => {
                    match b[4] {
                        WMM_INFO_SUBTYPE if len == 7 => e.wmm_used = true,
                        WMM_PARAM_SUBTYPE if len == WMM_PARAM_LEN => {
                            e.wmm_used = true;
                            if e.wmm_param.is_none() { e.wmm_param = b.try_into().ok(); }
                        }
                        _ => {}
                    }
                }
                WLAN_EID_EXTENSION if len >= 1 => {
                    let x = &b[1..];
                    match b[0] {
                        WLAN_EID_EXT_HE_CAPABILITY if e.he_cap_len == 0 && x.len() >= HE_CAP_FIXED_LEN => {
                            let n = x.len().min(HE_CAP_MAX);
                            e.he_cap[..n].copy_from_slice(&x[..n]);
                            e.he_cap_len = n as u8;
                        }
                        WLAN_EID_EXT_HE_OPERATION if e.he_oper_len == 0 && x.len() >= 6 && x.len() >= he_oper_size(x) => {
                            let n = x.len().min(HE_OPER_MAX);
                            e.he_oper[..n].copy_from_slice(&x[..n]);
                            e.he_oper_len = n as u8;
                        }
                        WLAN_EID_EXT_HE_MU_EDCA if x.len() >= MU_EDCA_LEN && e.mu_edca.is_none() => {
                            e.mu_edca = x[..MU_EDCA_LEN].try_into().ok();
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        e
    }

    pub fn he_cap(&self) -> Option<&[u8]> { (self.he_cap_len > 0).then(|| &self.he_cap[..self.he_cap_len as usize]) }
    pub fn he_oper(&self) -> Option<&[u8]> { (self.he_oper_len > 0).then(|| &self.he_oper[..self.he_oper_len as usize]) }
    /// `he_oper_params` (the HE operation's first word).
    pub fn he_oper_params(&self) -> Option<u32> { self.he_oper().map(|o| u32_at(o, 0)) }
    pub fn ht_param(&self) -> u8 { self.ht_oper.map_or(0, |o| o[1]) }
    pub fn vht_cap_info(&self) -> u32 { self.vht_cap.map_or(0, |c| u32_at(&c, 0)) }
}

/// ieee80211_he_oper_size.
fn he_oper_size(x: &[u8]) -> usize {
    let p = u32_at(x, 0);
    6 + if p & HE_OPERATION_VHT_OPER_INFO != 0 { 3 } else { 0 } + if p & HE_OPERATION_CO_HOSTED_BSS != 0 { 1 } else { 0 }
        + if p & HE_OPERATION_6GHZ_OP_INFO != 0 { 5 } else { 0 }
}

// ---- the connection mode and channel (mac80211 mlme.c) ----

/// enum ieee80211_conn_mode (up to HE here).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode { Legacy, Ht, Vht, He }

/// enum ieee80211_conn_bw_limit (20 << value MHz).
pub type BwLimit = Bw;

/// `struct ieee80211_conn_settings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conn { pub mode: Mode, pub bw_limit: BwLimit }

/// A channel definition: the width, the primary 20 MHz channel and the
/// centre channel of the whole width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chandef { pub band: Band, pub primary: u8, pub width: Bw, pub center: u8 }

impl Chandef {
    pub fn chan(&self) -> Option<Chan> { Chan::new(self.band, self.primary, self.width, self.center).ok() }
    /// ieee80211_chandef_downgrade, without 80+80 or 320 (never made here).
    pub fn downgrade(&mut self) {
        let span = |w: Bw| (w.mhz() / 5) as i16;
        let (new_w, half) = match self.width { Bw::B160 => (Bw::B80, span(Bw::B80) / 2), Bw::B80 => (Bw::B40, span(Bw::B40) / 2),
            Bw::B40 => (Bw::B20, 0), Bw::B20 => return };
        let start = self.center as i16 - span(self.width) / 2 + 2;
        let block = (self.primary as i16 - start) / span(new_w);
        self.center = if new_w == Bw::B20 { self.primary } else { (start - 2 + block * span(new_w) + half) as u8 };
        self.width = new_w;
    }
}

/// ieee80211_determine_our_sta_mode for this chip (no user overrides,
/// no WEP / TKIP). `wmm_used`: the AP has WMM.
pub fn our_sta_mode(own: &Own, wmm_used: bool) -> Conn {
    let mut c = Conn { mode: Mode::Legacy, bw_limit: Bw::B20 };
    if !wmm_used { return c; }
    if !own.ht.supported && own.band != Band::G6 { return c; }
    c.mode = Mode::Ht;
    c.bw_limit = if own.ht.cap & HT_CAP_SUP_WIDTH_20_40 != 0 { Bw::B40 } else { Bw::B20 };
    let is_5ghz = own.band == Band::G5;
    let he = own.he.has_he;
    if is_5ghz && !own.vht.supported { return c; }
    if is_5ghz && own.vht.supported && !he && c.bw_limit == Bw::B20 { return c; }
    if own.band != Band::G2 { c.mode = Mode::Vht; c.bw_limit = Bw::B160; }
    if is_5ghz && own.vht.cap & (VHT_CAP_SUPP_CHAN_WIDTH_160MHZ | VHT_CAP_SUPP_CHAN_WIDTH_160_80PLUS80MHZ | VHT_CAP_EXT_NSS_BW_MASK) == 0 {
        c.bw_limit = Bw::B80;
    }
    if !he { return c; }
    c.mode = Mode::He;
    let phy0 = own.he.phy[0];
    match own.band {
        Band::G2 => if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_IN_2G == 0 { c.bw_limit = Bw::B20 },
        Band::G5 => {
            if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_80MHZ_IN_5G == 0 {
                c.bw_limit = Bw::B20;
            } else if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G == 0 {
                c.bw_limit = c.bw_limit.min(Bw::B80);
            }
        }
        Band::G6 => if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G == 0 { c.bw_limit = c.bw_limit.min(Bw::B80) },
    }
    c
}

/// cfg80211_chandef_create for an HT channel type on `primary`.
fn ht_chandef(band: Band, primary: u8, sec: u8) -> Option<Chandef> {
    match sec {
        HT_PARAM_CHA_SEC_NONE => Some(Chandef { band, primary, width: Bw::B20, center: primary }),
        HT_PARAM_CHA_SEC_ABOVE => Some(Chandef { band, primary, width: Bw::B40, center: primary + 2 }),
        HT_PARAM_CHA_SEC_BELOW => Some(Chandef { band, primary, width: Bw::B40, center: primary.checked_sub(2)? }),
        _ => None,
    }
}

/// cfg80211_chandef_valid for the widths made here: the primary channel
/// lies inside the width around the centre, and `Chan::new` takes it.
fn chandef_valid(c: &Chandef) -> bool { c.chan().is_some() }

/// ieee80211_chandef_vht_oper: `oper` = (chan_width, ccfs0, ccfs1),
/// `vht_cap_info` the AP's, `own_vht_cap` ours.
fn vht_chandef(own_vht_cap: u32, vht_cap_info: u32, oper: [u8; 3], ht_oper: &[u8; HT_OPER_LEN], base: Chandef) -> Option<Chandef> {
    let mut support_160 = own_vht_cap & (VHT_CAP_SUPP_CHAN_WIDTH_MASK | VHT_CAP_EXT_NSS_BW_MASK) != 0;
    let mut support_80_80 = own_vht_cap & VHT_CAP_SUPP_CHAN_WIDTH_160_80PLUS80MHZ != 0
        || (own_vht_cap & VHT_CAP_SUPP_CHAN_WIDTH_160MHZ != 0 && own_vht_cap & VHT_CAP_EXT_NSS_BW_MASK != 0)
        || (own_vht_cap & VHT_CAP_EXT_NSS_BW_MASK) >> VHT_CAP_EXT_NSS_BW_SHIFT > 1;
    let ext_nss_bw_supp = (vht_cap_info & VHT_CAP_EXT_NSS_BW_MASK) >> VHT_CAP_EXT_NSS_BW_SHIFT;
    let supp_chwidth = (vht_cap_info & VHT_CAP_SUPP_CHAN_WIDTH_MASK) >> VHT_CAP_SUPP_CHAN_WIDTH_SHIFT;
    let (ccfs0, ccfs1) = (oper[1], oper[2]);
    let ccfs2 = ((u16_at(ht_oper, 2) & HT_OP_MODE_CCFS2_MASK) >> HT_OP_MODE_CCFS2_SHIFT) as u8;
    let ccf1 = match supp_chwidth << 4 | ext_nss_bw_supp {
        0x01 => { support_80_80 = false; ccfs2 }
        0x02 | 0x03 => ccfs2,
        0x10 => ccfs1,
        0x11 | 0x12 => if ccfs1 == 0 { ccfs2 } else { ccfs1 },
        0x13 | 0x20 | 0x23 => ccfs1,
        _ => { support_160 = false; support_80_80 = false; 0 }
    };
    let ccf0 = ccfs0;
    let mut new = base;
    match oper[0] {
        VHT_CHANWIDTH_USE_HT => {}
        VHT_CHANWIDTH_80MHZ => {
            new.width = Bw::B80;
            new.center = ccf0;
            if ccf1 != 0 {
                let diff = (ccf1 as i16 - ccf0 as i16).unsigned_abs();
                if diff == 8 && support_160 {
                    new.width = Bw::B160;
                    new.center = ccf1;
                } else if diff > 8 && support_80_80 {
                    // 80+80: not made by this chip's capabilities.
                    return None;
                }
            }
        }
        VHT_CHANWIDTH_160MHZ => { new.width = Bw::B160; new.center = ccf0; }
        _ => return None,
    }
    chandef_valid(&new).then_some(new)
}

/// cfg80211_chandef_compatible for the widths made here: one contains the other.
fn compatible(a: &Chandef, b: &Chandef) -> bool {
    let (wide, narrow) = if a.width >= b.width { (a, b) } else { (b, a) };
    let mut n = *wide;
    while n.width > narrow.width { n.downgrade(); }
    n == *narrow && a.primary == b.primary
}

/// ieee80211_determine_ap_chan for 2.4 / 5 GHz: the AP's mode and channel.
pub fn determine_ap_chan(conn: &Conn, own: &Own, primary: u8, e: &ApElems) -> (Mode, Chandef) {
    let mut chandef = Chandef { band: own.band, primary, width: Bw::B20, center: primary };
    if conn.mode < Mode::Ht { return (Mode::Legacy, chandef); }
    let (Some(ht_oper), Some(_)) = (e.ht_oper, e.ht_cap) else { return (Mode::Legacy, chandef) };
    if ht_oper[0] != primary { return (Mode::Legacy, chandef); }
    match ht_chandef(own.band, primary, ht_oper[1] & HT_PARAM_CHA_SEC_OFFSET) {
        Some(c) if chandef_valid(&c) => chandef = c,
        _ => {}
    }
    if conn.mode < Mode::Vht { return (Mode::Ht, chandef); }
    let mut vht = chandef;
    let mut no_vht = false;
    let he_params = e.he_oper_params();
    if let (Some(_), Some(p)) = (e.he_cap(), he_params) {
        if p & HE_OPERATION_VHT_OPER_INFO != 0 {
            let o = e.he_oper().unwrap();
            match vht_chandef(own.vht.cap, e.vht_cap_info(), [o[6], o[7], o[8]], &ht_oper, chandef) {
                Some(c) => vht = c,
                None => return (Mode::Vht, chandef),
            }
        } else if e.vht_oper.is_none() || e.vht_cap.is_none() {
            if own.band == Band::G5 { return (Mode::Ht, chandef); }
            no_vht = true;
        } else if own.band == Band::G2 {
            no_vht = true;
        } else {
            let v = e.vht_oper.unwrap();
            match vht_chandef(own.vht.cap, e.vht_cap_info(), [v[0], v[1], v[2]], &ht_oper, chandef) {
                Some(c) => vht = c,
                None => return (Mode::Ht, chandef),
            }
        }
    } else if e.vht_oper.is_none() || e.vht_cap.is_none() {
        if own.band == Band::G5 { return (Mode::Ht, chandef); }
        no_vht = true;
    } else if own.band == Band::G2 {
        no_vht = true;
    } else if let Some(v) = e.vht_oper {
        match vht_chandef(own.vht.cap, e.vht_cap_info(), [v[0], v[1], v[2]], &ht_oper, chandef) {
            Some(c) => vht = c,
            None => return (Mode::Ht, chandef),
        }
    }
    if !compatible(&chandef, &vht) { return (Mode::Ht, chandef); }
    chandef = vht;
    if conn.mode < Mode::He || e.he_oper().is_none() || e.he_cap().is_none() {
        return (if no_vht { Mode::Ht } else { Mode::Vht }, chandef);
    }
    (Mode::He, chandef)
}

/// ieee80211_verify_peer_he_mcs_support.
fn verify_peer_he_mcs(e: &ApElems) -> bool {
    let Some(cap) = e.he_cap() else { return false };
    let (rx80, tx80) = (u16_at(cap, HE_CAP_FIXED_LEN), u16_at(cap, HE_CAP_FIXED_LEN + 2));
    if tx80 & 3 == HE_MCS_NOT_SUPPORTED || rx80 & 3 == HE_MCS_NOT_SUPPORTED { return false; }
    let Some(o) = e.he_oper() else { return true };
    let req = u16_at(o, 4);
    if req == 0 { return true; }
    (1..=8).rev().all(|nss| {
        let op = (req >> (2 * (nss - 1))) & 3;
        if op == HE_MCS_NOT_SUPPORTED { return true; }
        let (r, t) = ((rx80 >> (2 * (nss - 1))) & 3, (tx80 >> (2 * (nss - 1))) & 3);
        !(r == HE_MCS_NOT_SUPPORTED || t == HE_MCS_NOT_SUPPORTED || r < op || t < op)
    })
}

/// ieee80211_verify_sta_he_mcs_support.
fn verify_sta_he_mcs(own: &HeSta, e: &ApElems) -> bool {
    let Some(o) = e.he_oper() else { return false };
    if !own.has_he { return false; }
    let req = u16_at(o, 4);
    if req == 0 { return true; }
    (0..3).any(|i| {
        let (rx, tx) = (own.mcs[2 * i], own.mcs[2 * i + 1]);
        (1..=8).rev().all(|nss| {
            let (r, t, ap) = ((rx >> (2 * (nss - 1))) & 3, (tx >> (2 * (nss - 1))) & 3, (req >> (2 * (nss - 1))) & 3);
            ap == HE_MCS_NOT_SUPPORTED || !(r == HE_MCS_NOT_SUPPORTED || t == HE_MCS_NOT_SUPPORTED || ap > r || ap > t)
        })
    })
}

/// Why `determine` refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapError {
    /// A 6 GHz BSS (not handled here).
    SixGhz,
    /// The channel cannot be made (`Chan::new` refused it).
    Channel,
}

/// ieee80211_determine_chan_mode (2.4 / 5 GHz, non-strict): the mode is
/// lowered to the AP's and the steps redone until they agree; the AP's
/// channel is narrowed until this chip can use it (`cfg80211_chandef_usable`:
/// no wider than the bandwidth limit, `Chan::new` accepts it).
pub fn determine(own: &Own, primary: u8, e: &ApElems) -> Result<(Conn, Chandef), CapError> {
    if own.band == Band::G6 { return Err(CapError::SixGhz); }
    let mut conn = our_sta_mode(own, e.wmm_used);
    loop {
        let (ap_mode, ap_chandef) = determine_ap_chan(&conn, own, primary, e);
        if ap_mode != conn.mode {
            conn.mode = ap_mode;
            continue;
        }
        conn.bw_limit = match ap_mode {
            Mode::Legacy => Bw::B20,
            Mode::Ht => conn.bw_limit.min(Bw::B40),
            Mode::Vht | Mode::He => conn.bw_limit.min(Bw::B160),
        };
        let mut chandef = ap_chandef;
        while chandef.width > conn.bw_limit || !chandef_valid(&chandef) {
            if chandef.width == Bw::B20 { return Err(CapError::Channel); }
            chandef.downgrade();
        }
        // ieee80211_verify_sta_ht_mcs_support / _vht_: true unless STRICT.
        if conn.mode >= Mode::He && (!verify_peer_he_mcs(e) || !verify_sta_he_mcs(&own.he, e)) {
            conn.mode = Mode::Vht;
        }
        // The mode only decreases, so this ends.
        if ap_mode != conn.mode { continue; }
        return Ok((conn, chandef));
    }
}

// ---- the association request's elements ----

/// ieee80211_assoc_add_rates (non-strict): every rate of the band the AP
/// also named, no basic bits (`ieee80211_put_srates_elem` with basic 0),
/// supported rates then extended. Returns the length written.
pub fn put_rates(out: &mut [u8], band: Band, e: &ApElems) -> usize {
    let br = band_rates(band);
    let rates: u32 = if e.rates_len > 0 {
        br.iter().enumerate().filter(|(_, &r)| e.rates[..e.rates_len as usize].iter().any(|&a| (a & 0x7f) as u16 * 5 == r))
            .fold(0, |m, (i, _)| m | 1 << i)
    } else { u32::MAX };
    let all: [u8; 12] = core::array::from_fn(|i| if i < br.len() { br[i].div_ceil(5) as u8 } else { 0 });
    let chosen = (0..br.len()).filter(|&i| rates & (1 << i) != 0);
    let total = chosen.clone().count();
    let mut n = 0;
    let first = total.min(8);
    out[n] = WLAN_EID_SUPP_RATES;
    out[n + 1] = first as u8;
    n += 2;
    for i in chosen.clone().take(first) { out[n] = all[i]; n += 1; }
    if total > 8 {
        out[n] = WLAN_EID_EXT_SUPP_RATES;
        out[n + 1] = (total - 8) as u8;
        n += 2;
        for i in chosen.skip(8) { out[n] = all[i]; n += 1; }
    }
    n
}

/// ieee80211_add_ht_ie + ieee80211_ie_build_ht_cap (SM power save off:
/// `sdata->u.mgd.powersave` is off until the AP is joined).
pub fn put_ht_cap(out: &mut [u8], own: &HtSta, conn: &Conn) -> usize {
    let mut cap = own.cap;
    if conn.bw_limit <= Bw::B20 { cap &= !(HT_CAP_SUP_WIDTH_20_40 | HT_CAP_SGI_40); }
    cap &= !HT_CAP_SM_PS;
    cap |= WLAN_HT_CAP_SM_PS_DISABLED << HT_CAP_SM_PS_SHIFT;
    out[0] = WLAN_EID_HT_CAPABILITY;
    out[1] = HT_CAP_LEN as u8;
    let b = &mut out[2..2 + HT_CAP_LEN];
    b.fill(0);
    b[..2].copy_from_slice(&cap.to_le_bytes());
    b[2] = own.ampdu_factor | own.ampdu_density << HT_AMPDU_PARM_DENSITY_SHIFT;
    b[3..13].copy_from_slice(&own.rx_mask);
    b[13..15].copy_from_slice(&own.rx_highest.to_le_bytes());
    b[15] = own.tx_params;
    2 + HT_CAP_LEN
}

/// ieee80211_add_vht_ie + ieee80211_ie_build_vht_cap (not STRICT, no
/// other interface owning MU-MIMO).
pub fn put_vht_cap(out: &mut [u8], own: &VhtSta, conn: &Conn, ap_vht_cap_info: u32) -> usize {
    let mut cap = own.cap;
    if conn.bw_limit <= Bw::B80 { cap &= !(VHT_CAP_SHORT_GI_160 | VHT_CAP_SUPP_CHAN_WIDTH_MASK); }
    if ap_vht_cap_info & VHT_CAP_SU_BEAMFORMER_CAPABLE == 0 {
        cap &= !(VHT_CAP_SU_BEAMFORMEE_CAPABLE | VHT_CAP_MU_BEAMFORMEE_CAPABLE);
    } else if ap_vht_cap_info & VHT_CAP_MU_BEAMFORMER_CAPABLE == 0 {
        cap &= !VHT_CAP_MU_BEAMFORMEE_CAPABLE;
    }
    let ap_bf_sts = ap_vht_cap_info & VHT_CAP_BEAMFORMEE_STS_MASK;
    if ap_bf_sts < cap & VHT_CAP_BEAMFORMEE_STS_MASK { cap = (cap & !VHT_CAP_BEAMFORMEE_STS_MASK) | ap_bf_sts; }
    out[0] = WLAN_EID_VHT_CAPABILITY;
    out[1] = VHT_CAP_LEN as u8;
    out[2..6].copy_from_slice(&cap.to_le_bytes());
    out[6..8].copy_from_slice(&own.rx_mcs_map.to_le_bytes());
    out[8..10].copy_from_slice(&own.rx_highest.to_le_bytes());
    out[10..12].copy_from_slice(&own.tx_mcs_map.to_le_bytes());
    out[12..14].copy_from_slice(&own.tx_highest.to_le_bytes());
    2 + VHT_CAP_LEN
}

/// ieee80211_get_adjusted_he_cap: the fixed part cut to the bandwidth limit.
pub fn adjusted_he(own: &HeSta, conn: &Conn) -> ([u8; 6], [u8; 11]) {
    let mut phy = own.phy;
    let ru_limit = match conn.bw_limit { Bw::B20 => HE_PHY_CAP8_DCM_MAX_RU_242, Bw::B40 => HE_PHY_CAP8_DCM_MAX_RU_484,
        Bw::B80 => HE_PHY_CAP8_DCM_MAX_RU_996, Bw::B160 => HE_PHY_CAP8_DCM_MAX_RU_2X996 };
    let max_ru = (phy[8] & HE_PHY_CAP8_DCM_MAX_RU_MASK).min(ru_limit);
    phy[8] = (phy[8] & !HE_PHY_CAP8_DCM_MAX_RU_MASK) | max_ru;
    if conn.bw_limit < Bw::B40 {
        phy[0] &= !(HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_80MHZ_IN_5G | HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_IN_2G);
        phy[9] &= !HE_PHY_CAP9_LONGER_THAN_16_SIGB_OFDM_SYM;
    }
    if conn.bw_limit < Bw::B160 {
        phy[0] &= !(HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G | HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G);
        phy[5] &= !HE_PHY_CAP5_BEAMFORMEE_NUM_SND_DIM_ABOVE_80MHZ_MASK;
        phy[7] &= !(HE_PHY_CAP7_STBC_TX_ABOVE_80MHZ | HE_PHY_CAP7_STBC_RX_ABOVE_80MHZ);
    }
    (own.mac, phy)
}

/// ieee80211_put_he_cap.
pub fn put_he_cap(out: &mut [u8], own: &HeSta, conn: &Conn) -> usize {
    let (mac, phy) = adjusted_he(own, conn);
    let n = he_mcs_nss_size(phy[0]);
    out[0] = WLAN_EID_EXTENSION;
    out[2] = WLAN_EID_EXT_HE_CAPABILITY;
    let mut at = 3;
    out[at..at + 6].copy_from_slice(&mac);
    out[at + 6..at + 17].copy_from_slice(&phy);
    at += 17;
    for (i, m) in own.mcs.iter().enumerate().take(n / 2) { out[at + 2 * i..at + 2 * i + 2].copy_from_slice(&m.to_le_bytes()); }
    at += n;
    if own.phy[6] & HE_PHY_CAP6_PPE_THRESHOLD_PRESENT != 0 {
        let p = he_ppe_size(own.ppe[0], &own.phy);
        out[at..at + p].copy_from_slice(&own.ppe[..p]);
        at += p;
    }
    out[1] = (at - 2) as u8;
    at
}

/// ieee80211_add_wmm_info_ie (U-APSD off: rtw89 does not set
/// IEEE80211_VIF_SUPPORTS_UAPSD).
pub fn put_wmm_info(out: &mut [u8], qos_info: u8) -> usize {
    out[..9].copy_from_slice(&[WLAN_EID_VENDOR_SPECIFIC, 7, 0x00, 0x50, 0xf2, WLAN_OUI_TYPE_MICROSOFT_WMM, WMM_INFO_SUBTYPE, 1, qos_info]);
    9
}

/// The elements mac80211 puts after the SSID of an association request
/// (`ieee80211_add_link_elems`, then the WMM element; the caller's RSN
/// element goes before HT, the first of `before_ht`'s). Returns the length.
pub fn assoc_elems(out: &mut [u8], own: &Own, conn: &Conn, e: &ApElems, rsn: &[u8]) -> usize {
    let mut n = put_rates(out, own.band, e);
    out[n..n + rsn.len()].copy_from_slice(rsn);
    n += rsn.len();
    if own.band != Band::G6 && conn.mode >= Mode::Ht { n += put_ht_cap(&mut out[n..], &own.ht, conn); }
    if own.band != Band::G6 && conn.mode >= Mode::Vht && own.vht.supported {
        n += put_vht_cap(&mut out[n..], &own.vht, conn, e.vht_cap_info());
    }
    if conn.mode >= Mode::He { n += put_he_cap(&mut out[n..], &own.he, conn); }
    if e.wmm_used { n += put_wmm_info(&mut out[n..], 0); }
    n
}

// ---- what is agreed (mac80211 ht.c, vht.c, he.c, sta_info.c) ----

/// ieee80211_ht_cap_ie_to_sta_ht_cap (station: SMPS off).
pub fn sta_ht(own: &HtSta, ie: Option<&[u8; HT_CAP_LEN]>) -> HtSta {
    let mut h = HtSta::NONE;
    let Some(ie) = ie else { return h };
    if !own.supported { return h; }
    h.supported = true;
    h.cap = u16_at(ie, 0) & (own.cap | !(HT_CAP_LDPC_CODING | HT_CAP_SUP_WIDTH_20_40 | HT_CAP_GRN_FLD | HT_CAP_SGI_20
        | HT_CAP_SGI_40 | HT_CAP_DSSSCCK40));
    if own.cap & HT_CAP_TX_STBC == 0 { h.cap &= !HT_CAP_RX_STBC; }
    if own.cap & HT_CAP_RX_STBC == 0 { h.cap &= !HT_CAP_TX_STBC; }
    h.ampdu_factor = ie[2] & HT_AMPDU_PARM_FACTOR;
    h.ampdu_density = (ie[2] & HT_AMPDU_PARM_DENSITY) >> HT_AMPDU_PARM_DENSITY_SHIFT;
    let tx = own.tx_params;
    h.tx_params = ie[15];
    if tx & HT_MCS_TX_DEFINED == 0 { return h; }
    let max_tx_streams = if tx & HT_MCS_TX_RX_DIFF != 0 {
        (((tx & HT_MCS_TX_MAX_STREAMS_MASK) >> HT_MCS_TX_MAX_STREAMS_SHIFT) + 1) as usize
    } else { HT_MCS_TX_MAX_STREAMS };
    let peer_mask = &ie[3..13];
    for i in 0..max_tx_streams { h.rx_mask[i] = own.rx_mask[i] & peer_mask[i]; }
    if tx & HT_MCS_TX_UNEQUAL_MODULATION != 0 {
        for i in HT_MCS_UNEQUAL_MODULATION_START_BYTE..HT_MCS_MASK_LEN { h.rx_mask[i] = own.rx_mask[i] & peer_mask[i]; }
    }
    if own.rx_mask[4] & peer_mask[4] & 1 != 0 { h.rx_mask[4] |= 1; }
    h.rx_highest = u16_at(ie, 13);
    h
}

/// ieee80211_vht_cap_ie_to_sta_vht_cap (every 5 GHz channel can do 80 MHz
/// here; SUPPORTS_VHT_EXT_NSS_BW set). `ie2` is the beacon's VHT element.
pub fn sta_vht(own: &VhtSta, ht_supported: bool, ie: Option<&[u8; VHT_CAP_LEN]>, ie2: Option<&[u8; VHT_CAP_LEN]>) -> VhtSta {
    let mut v = VhtSta::NONE;
    if !ht_supported { return v; }
    let Some(ie) = ie else { return v };
    if !own.supported { return v; }
    v.supported = true;
    let info = u32_at(ie, 0);
    v.cap = info & (VHT_CAP_RXLDPC | VHT_CAP_VHT_TXOP_PS | VHT_CAP_HTC_VHT | VHT_CAP_MAX_A_MPDU_LENGTH_EXPONENT_MASK
        | VHT_CAP_VHT_LINK_ADAPTATION_VHT_UNSOL_MFB | VHT_CAP_VHT_LINK_ADAPTATION_VHT_MRQ_MFB | VHT_CAP_RX_ANTENNA_PATTERN
        | VHT_CAP_TX_ANTENNA_PATTERN);
    v.cap |= (info & VHT_CAP_MAX_MPDU_MASK).min(own.cap & VHT_CAP_MAX_MPDU_MASK);
    match own.cap & VHT_CAP_SUPP_CHAN_WIDTH_MASK {
        VHT_CAP_SUPP_CHAN_WIDTH_160MHZ => v.cap |= info & VHT_CAP_SUPP_CHAN_WIDTH_160MHZ,
        VHT_CAP_SUPP_CHAN_WIDTH_160_80PLUS80MHZ => v.cap |= info & VHT_CAP_SUPP_CHAN_WIDTH_MASK,
        _ => {}
    }
    v.cap |= info & own.cap & (VHT_CAP_SHORT_GI_80 | VHT_CAP_SHORT_GI_160);
    if own.cap & VHT_CAP_SU_BEAMFORMEE_CAPABLE != 0 { v.cap |= info & (VHT_CAP_SU_BEAMFORMER_CAPABLE | VHT_CAP_SOUNDING_DIMENSIONS_MASK); }
    if own.cap & VHT_CAP_SU_BEAMFORMER_CAPABLE != 0 { v.cap |= info & (VHT_CAP_SU_BEAMFORMEE_CAPABLE | VHT_CAP_BEAMFORMEE_STS_MASK); }
    if own.cap & VHT_CAP_MU_BEAMFORMER_CAPABLE != 0 { v.cap |= info & VHT_CAP_MU_BEAMFORMEE_CAPABLE; }
    if own.cap & VHT_CAP_MU_BEAMFORMEE_CAPABLE != 0 { v.cap |= info & VHT_CAP_MU_BEAMFORMER_CAPABLE; }
    if own.cap & VHT_CAP_TXSTBC != 0 { v.cap |= info & VHT_CAP_RXSTBC_MASK; }
    if own.cap & VHT_CAP_RXSTBC_MASK != 0 { v.cap |= info & VHT_CAP_TXSTBC; }
    v.rx_mcs_map = u16_at(ie, 4);
    v.rx_highest = u16_at(ie, 6);
    v.tx_mcs_map = u16_at(ie, 8);
    v.tx_highest = u16_at(ie, 10);
    v.cap |= info & VHT_CAP_EXT_NSS_BW_MASK;
    for i in 0..8 {
        let f = |m: u16| (m >> (i * 2)) & VHT_MCS_NOT_SUPPORTED;
        let (own_rx, own_tx) = (f(own.rx_mcs_map), f(own.tx_mcs_map));
        let (mut peer_rx, mut peer_tx) = (f(v.rx_mcs_map), f(v.tx_mcs_map));
        if peer_tx != VHT_MCS_NOT_SUPPORTED {
            if own_rx == VHT_MCS_NOT_SUPPORTED { peer_tx = VHT_MCS_NOT_SUPPORTED; } else if own_rx < peer_tx { peer_tx = own_rx; }
        }
        if peer_rx != VHT_MCS_NOT_SUPPORTED {
            if own_tx == VHT_MCS_NOT_SUPPORTED { peer_rx = VHT_MCS_NOT_SUPPORTED; } else if own_tx < peer_rx { peer_rx = own_tx; }
        }
        v.rx_mcs_map = (v.rx_mcs_map & !(VHT_MCS_NOT_SUPPORTED << (i * 2))) | peer_rx << (i * 2);
        v.tx_mcs_map = (v.tx_mcs_map & !(VHT_MCS_NOT_SUPPORTED << (i * 2))) | peer_tx << (i * 2);
    }
    if v.rx_mcs_map == 0xffff { return VhtSta { supported: false, ..v }; }
    let _ = ie2; // only the A-MSDU length (min of both), which nothing here applies
    v
}

/// ieee80211_he_mcs_intersection.
fn he_mcs_intersection(own_rx: u16, peer_rx: &mut u16, own_tx: u16, peer_tx: &mut u16) {
    for i in 0..8 {
        let f = |m: u16| (m >> (i * 2)) & HE_MCS_NOT_SUPPORTED;
        let (orx, otx) = (f(own_rx), f(own_tx));
        let (mut prx, mut ptx) = (f(*peer_rx), f(*peer_tx));
        if ptx != HE_MCS_NOT_SUPPORTED {
            if orx == HE_MCS_NOT_SUPPORTED { ptx = HE_MCS_NOT_SUPPORTED; } else if orx < ptx { ptx = orx; }
        }
        if prx != HE_MCS_NOT_SUPPORTED {
            if otx == HE_MCS_NOT_SUPPORTED { prx = HE_MCS_NOT_SUPPORTED; } else if otx < prx { prx = otx; }
        }
        *peer_rx = (*peer_rx & !(HE_MCS_NOT_SUPPORTED << (i * 2))) | prx << (i * 2);
        *peer_tx = (*peer_tx & !(HE_MCS_NOT_SUPPORTED << (i * 2))) | ptx << (i * 2);
    }
}

/// _ieee80211_he_cap_ie_to_sta_he_cap (2.4 / 5 GHz).
pub fn sta_he(own: &HeSta, ie: Option<&[u8]>) -> HeSta {
    let mut h = HeSta::NONE;
    let Some(ie) = ie else { return h };
    if !own.has_he || ie.len() < HE_CAP_FIXED_LEN { return h; }
    let phy0 = ie[6];
    let mcs_nss = he_mcs_nss_size(phy0);
    let mut phy = [0u8; 11];
    phy.copy_from_slice(&ie[6..17]);
    let ppe_hdr = ie.get(HE_CAP_FIXED_LEN + mcs_nss).copied().unwrap_or(0);
    let ppe_size = he_ppe_size(ppe_hdr, &phy);
    if ie.len() < HE_CAP_FIXED_LEN + mcs_nss + ppe_size || ppe_size > HE_PPE_THRES_MAX_LEN { return h; }
    h.mac.copy_from_slice(&ie[..6]);
    h.phy = phy;
    h.mcs = [0xffff, 0xffff, 0, 0, 0, 0];
    for i in 0..mcs_nss / 2 { h.mcs[i] = u16_at(ie, HE_CAP_FIXED_LEN + 2 * i); }
    // Fields beyond what the AP sent stay as memset left them (0).
    if phy0 & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G == 0 { h.mcs[2] = 0; h.mcs[3] = 0; }
    if phy[6] & HE_PHY_CAP6_PPE_THRESHOLD_PRESENT != 0 {
        h.ppe[..ppe_size].copy_from_slice(&ie[HE_CAP_FIXED_LEN + mcs_nss..HE_CAP_FIXED_LEN + mcs_nss + ppe_size]);
    }
    h.has_he = true;
    let [mut r80, mut t80, mut r160, mut t160, mut r8080, mut t8080] = h.mcs;
    he_mcs_intersection(own.mcs[0], &mut r80, own.mcs[1], &mut t80);
    let own_160 = own.phy[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G != 0;
    let peer_160 = h.phy[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G != 0;
    if peer_160 && own_160 {
        he_mcs_intersection(own.mcs[2], &mut r160, own.mcs[3], &mut t160);
    } else if peer_160 {
        r160 = 0xffff; t160 = 0xffff;
        h.phy[0] &= !HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G;
    }
    let own_8080 = own.phy[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G != 0;
    let peer_8080 = h.phy[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G != 0;
    if peer_8080 && own_8080 {
        he_mcs_intersection(own.mcs[4], &mut r8080, own.mcs[5], &mut t8080);
    } else if peer_8080 {
        r8080 = 0xffff; t8080 = 0xffff;
        h.phy[0] &= !HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G;
    }
    h.mcs = [r80, t80, r160, t160, r8080, t8080];
    h
}

/// ieee80211_sta_nss_capability (no EHT).
pub fn nss_capability(ht: &HtSta, vht: &VhtSta, he: &HeSta) -> u8 {
    let last = |m: u16, none: u16| (0..8).rev().find(|&i| (m >> (2 * i)) & 3 != none).map_or(0, |i| i as u8 + 1);
    let he_nss = if he.has_he {
        let (r80, r160) = (last(he.mcs[0], HE_MCS_NOT_SUPPORTED), last(he.mcs[2], HE_MCS_NOT_SUPPORTED));
        if he.phy[0] & HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G != 0 { r80.min(r160) } else { r80 }
    } else { 0 };
    let ht_nss = if ht.supported { ht.rx_mask[..4].iter().filter(|&&m| m != 0).count() as u8 } else { 0 };
    let vht_nss = if vht.supported { last(vht.rx_mcs_map, VHT_MCS_NOT_SUPPORTED) } else { 0 };
    vht_nss.max(ht_nss).max(he_nss).max(1)
}

/// ieee80211_sta_bw_capability (no EHT).
pub fn bw_capability(ht: &HtSta, vht: &VhtSta, he: &HeSta, band: Band) -> StaBw {
    if he.has_he {
        let i = he.phy[0];
        if band == Band::G2 {
            return if i & HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_IN_2G != 0 { StaBw::Bw40 } else { StaBw::Bw20 };
        }
        if i & (HE_PHY_CAP0_CHANNEL_WIDTH_SET_160MHZ_IN_5G | HE_PHY_CAP0_CHANNEL_WIDTH_SET_80PLUS80_MHZ_IN_5G) != 0 {
            return StaBw::Bw160;
        }
        if i & HE_PHY_CAP0_CHANNEL_WIDTH_SET_40MHZ_80MHZ_IN_5G != 0 { return StaBw::Bw80; }
        return StaBw::Bw20;
    }
    if !vht.supported { return if ht.cap & HT_CAP_SUP_WIDTH_20_40 != 0 { StaBw::Bw40 } else { StaBw::Bw20 }; }
    let w = vht.cap & VHT_CAP_SUPP_CHAN_WIDTH_MASK;
    if w == VHT_CAP_SUPP_CHAN_WIDTH_160MHZ || w == VHT_CAP_SUPP_CHAN_WIDTH_160_80PLUS80MHZ { return StaBw::Bw160; }
    if vht.cap & VHT_CAP_EXT_NSS_BW_MASK != 0 { return StaBw::Bw160; }
    StaBw::Bw80
}

const fn width_to_rx_bw(w: Bw) -> StaBw {
    match w { Bw::B20 => StaBw::Bw20, Bw::B40 => StaBw::Bw40, Bw::B80 => StaBw::Bw80, Bw::B160 => StaBw::Bw160 }
}

fn bw_min(a: StaBw, b: StaBw) -> StaBw { if (a as u8) <= (b as u8) { a } else { b } }

/// What the AP agreed to: `link_sta` after `ieee80211_assoc_config_link`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Agreed {
    pub ht: HtSta,
    pub vht: VhtSta,
    pub he: HeSta,
    pub rx_nss: u8,
    pub bandwidth: StaBw,
    /// `sta->wme` (the AP has WMM and we use it).
    pub wme: bool,
}

/// ieee80211_assoc_config_link's capability part: `resp` the association
/// response's elements, `bss` the beacon's (mac80211's "AP bug" fallbacks).
pub fn agree(own: &Own, conn: &Conn, chandef: &Chandef, resp: &ApElems, bss: &ApElems) -> Agreed {
    let ht_cap = resp.ht_cap.or(if conn.mode >= Mode::Ht { bss.ht_cap } else { None });
    let vht_cap = resp.vht_cap.or(if own.band == Band::G5 && conn.mode >= Mode::Vht { bss.vht_cap } else { None });
    let ht = if conn.mode >= Mode::Ht { sta_ht(&own.ht, ht_cap.as_ref()) } else { HtSta::NONE };
    let vht = if conn.mode >= Mode::Vht { sta_vht(&own.vht, ht.supported, vht_cap.as_ref(), bss.vht_cap.as_ref()) } else { VhtSta::NONE };
    let he = if resp.he_oper().is_some() && conn.mode >= Mode::He { sta_he(&own.he, resp.he_cap()) } else { HeSta::NONE };
    let rx_nss = nss_capability(&ht, &vht, &he);
    // ieee80211_sta_current_bw_tx_to_sta: usable bandwidth cut to the BSS's.
    let bandwidth = bw_min(bw_capability(&ht, &vht, &he, own.band), width_to_rx_bw(chandef.width));
    let wme = resp.wmm_param.is_some() || bss.wmm_used;
    Agreed { ht, vht, he, rx_nss, bandwidth, wme }
}

impl Agreed {
    /// `link_sta` the way rtw89 reads it (`join::StaInfo`), with the AP's
    /// address and its legacy rates (`supp_rates[band]`).
    pub fn sta_info(&self, addr: [u8; 6], supp_rates: u32) -> StaInfo {
        let mut s = StaInfo::new(addr);
        s.wme = self.wme;
        s.supp_rates = supp_rates;
        s.rx_nss = self.rx_nss;
        s.bandwidth = self.bandwidth;
        if self.ht.supported {
            let mut rx_mask = [0u8; 4];
            rx_mask.copy_from_slice(&self.ht.rx_mask[..4]);
            s.ht = Some(HtCap { cap: self.ht.cap, rx_mask });
            s.ampdu_factor = self.ht.ampdu_factor;
            s.ampdu_density = self.ht.ampdu_density;
        }
        if self.vht.supported { s.vht = Some(VhtCap { cap: self.vht.cap, rx_mcs_map: self.vht.rx_mcs_map }); }
        if self.he.has_he {
            s.has_he = true;
            s.he_phy_cap = self.he.phy;
            s.ppe_thres = self.he.ppe;
            s.he_mcs = HeMcs { rx_mcs_80: self.he.mcs[0], rx_mcs_160: self.he.mcs[2], rx_mcs_80p80: self.he.mcs[4] };
        }
        s
    }
}

/// `bss_conf` fields an HE association sets (`he_support`, BSS colour,
/// ER-SU disable): None without HE.
pub fn he_bss(agreed: &Agreed, resp: &ApElems) -> Option<(u8, bool)> {
    if !agreed.he.has_he { return None; }
    let p = resp.he_oper_params()?;
    Some((((p & HE_OPERATION_BSS_COLOR_MASK) >> 24) as u8, p & HE_OPERATION_ER_SU_DISABLE != 0))
}

/// `link_sta->supp_rates[band]` from the AP's rates (`ieee80211_get_rates`):
/// bit i = rtw89's rate i of the band.
pub fn supp_rates(band: Band, e: &ApElems) -> u32 {
    let br = band_rates(band);
    br.iter().enumerate().filter(|(_, &r)| e.rates[..e.rates_len as usize].iter().any(|&a| (a & 0x7f) as u16 * 5 == r))
        .fold(0, |m, (i, _)| m | 1 << i)
}

/// The RA width of a channel (`RTW89_CHANNEL_WIDTH_*` = `Bw`).
pub const fn chan_width(bw: Bw) -> u8 { bw as u8 }
