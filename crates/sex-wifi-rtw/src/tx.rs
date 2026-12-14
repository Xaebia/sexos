// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The TX path of the 8852C on PCIe, as Linux rtw89 runs it for one frame:
//!
//! 1. `rtw89_core_tx_update_desc_info`: the frame's descriptor fields from
//!    its 802.11 header, the interface / peer it goes to and mac80211's TX
//!    flags (`desc_info`): management frames and null frames on the
//!    management queue at a fixed rate (`rtw89_core_tx_update_mgmt_info`,
//!    `rtw89_core_get_mgmt_rate`), data on the access-category queue of its
//!    TID with the lowest retry rate (`rtw89_core_tx_update_data_info`,
//!    `rtw89_core_get_qsel`, `rtw89_core_get_data_rate`), the hardware key
//!    (`rtw89_core_tx_update_sec_key`: the 8852C writes the PN into the
//!    descriptor and inserts the security header itself), A-MPDU and EAPOL.
//! 2. `rtw89_pci_tx_write` -> `rtw89_pci_txbd_submit` ->
//!    `rtw89_pci_txwd_submit`: a free TX descriptor page ("WD page") of the
//!    channel's ring is filled with the WD body and info
//!    (`rtw89_core_fill_txdesc_v1`), the WP info (the page's sequence) and
//!    the address info v1 pointing at the frame
//!    (`rtw89_pci_fill_txaddr_info_v1`); one TX BD points at the page.
//! 3. `rtw89_pci_ops_tx_kick_off`: the ring's host index.
//! 4. The chip's release report (RPQ, `rtw89_pci_release_tx` ->
//!    `rtw89_pci_release_rpp`) names the page: the frame is complete
//!    (`Completion`), and the page goes back to the free list once the chip
//!    has also moved past its BD (`rtw89_pci_reclaim_txbd`), in whichever
//!    order the two come (`rtw89_pci_release_txwd_skb`).
//!
//! No allocation: the caller owns the frame buffers (in the leased DMA
//! region) and gets each one back by the `cookie` it gave with it. The WD
//! pages live in the same region (`WdLayout`).

use crate::chan::Band;
use crate::pcie::{self, Dma, Layout, LayoutError, BD_BYTES};
use crate::rx::{ReleaseQueue, ReleaseReport};
use crate::tx_regs as t;
use crate::Mmio;

const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

/// sizeof(struct rtw89_txwd_body_v1) (`chip->txwd_body_size`), sizeof(struct
/// rtw89_txwd_info) (`txwd_info_size`), sizeof(struct rtw89_pci_tx_wp_info),
/// sizeof(struct rtw89_pci_tx_addr_info_32_v1).
pub const WD_BODY_LEN: usize = 32;
pub const WD_INFO_LEN: usize = 24;
pub const WP_INFO_LEN: usize = 8;
pub const ADDR_INFO_V1_LEN: usize = 6;
/// TXADDR_INFO_LENTHG_V1_MAX: ALIGN_DOWN(BIT(11) - 1, 4).
pub const TXADDR_INFO_LENGTH_V1_MAX: u32 = 2044;
/// The longest frame ten address infos carry.
pub const MAX_FRAME: usize = t::RTW89_TXADDR_INFO_NR_V1 as usize * TXADDR_INFO_LENGTH_V1_MAX as usize;
/// Every TX channel but the firmware command channel CH12 has a WD ring
/// (`rtw89_pci_alloc_tx_wd_ring`; the 8852C masks no channel,
/// `tx_dma_ch_mask` = 0): ACH0-7, CH8-11.
pub const WD_RINGS: usize = 12;
pub const WD_PAGES_MAX: usize = t::RTW89_PCI_TXWD_NUM_MAX as usize;
pub const WD_PAGE_BYTES: u64 = t::RTW89_PCI_TXWD_PAGE_SIZE as u64;
/// The largest WD page content: body, info, WP info, ten address infos.
pub const WD_MAX_LEN: usize = WD_BODY_LEN + WD_INFO_LEN + WP_INFO_LEN + t::RTW89_TXADDR_INFO_NR_V1 as usize * ADDR_INFO_V1_LEN;
/// The 802.11 header bytes the descriptor is built from (the longest
/// header: four addresses, QoS and HT control).
pub const HDR_PEEK: usize = 36;

/// The descriptor fields of `struct rtw89_tx_desc_info` the 8852C's
/// descriptor carries (`rtw89_core_fill_txdesc_v1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescInfo {
    pub pkt_size: u16,
    pub wp_offset: u8,
    pub en_wd_info: bool,
    pub ch_dma: u8,
    pub hdr_llc_len: u8,
    pub wd_page: bool,
    pub fw_dl: bool,
    pub addr_info_nr: u8,
    pub sec_keyid: u8,
    pub sec_type: u8,
    pub tid_indicate: bool,
    pub qsel: u8,
    pub mac_id: u8,
    pub seq: u16,
    pub agg_en: bool,
    pub bk: bool,
    pub sec_en: bool,
    pub sec_seq: [u8; 6],
    pub use_rate: bool,
    pub data_bw: u8,
    pub gi_ltf: u8,
    pub data_rate: u16,
    pub stbc: bool,
    pub ldpc: bool,
    pub dis_data_fb: bool,
    pub port: u8,
    pub er_cap: bool,
    pub ampdu_num: u8,
    pub a_ctrl_bsr: bool,
    pub data_retry_lowest_rate: u16,
    pub tx_cnt_lmt_en: bool,
    pub tx_cnt_lmt: u8,
    pub ampdu_density: u8,
    pub sec_cam_idx: u8,
    pub report: bool,
    pub is_bmc: bool,
    pub sn: u8,
    /// Not in the 8852C's descriptor, kept as Linux sets them.
    pub hiq: bool,
    pub hw_ssn_sel: u8,
    pub hw_seq_mode: u8,
}

fn w(out: &mut [u8], word: usize, v: u32) { out[word * 4..word * 4 + 4].copy_from_slice(&v.to_le_bytes()); }

/// `rtw89_core_fill_txdesc_v1`: the WD body (eight words; words 4/5 only
/// with a hardware key, word 6 never) and, with `en_wd_info`, the WD info
/// (six words, the sixth never written). Returns the bytes and how many
/// of them the descriptor is (`txwd_body_size` [+ `txwd_info_size`]).
pub fn fill_txdesc_v1(d: &DescInfo) -> ([u8; WD_BODY_LEN + WD_INFO_LEN], usize) {
    let mut o = [0u8; WD_BODY_LEN + WD_INFO_LEN];
    w(&mut o, 0, put(d.wp_offset as u32, t::RTW89_TXWD_BODY0_WP_OFFSET_V1) | put(d.en_wd_info as u32, t::RTW89_TXWD_BODY0_WD_INFO_EN)
        | put(d.ch_dma as u32, t::RTW89_TXWD_BODY0_CHANNEL_DMA) | put(d.hdr_llc_len as u32, t::RTW89_TXWD_BODY0_HDR_LLC_LEN)
        | put(d.wd_page as u32, t::RTW89_TXWD_BODY0_WD_PAGE) | put(d.fw_dl as u32, t::RTW89_TXWD_BODY0_FW_DL));
    w(&mut o, 1, put(d.addr_info_nr as u32, t::RTW89_TXWD_BODY1_ADDR_INFO_NUM) | put(d.sec_keyid as u32, t::RTW89_TXWD_BODY1_SEC_KEYID)
        | put(d.sec_type as u32, t::RTW89_TXWD_BODY1_SEC_TYPE));
    w(&mut o, 2, put(d.tid_indicate as u32, t::RTW89_TXWD_BODY2_TID_INDICATE) | put(d.qsel as u32, t::RTW89_TXWD_BODY2_QSEL)
        | put(d.pkt_size as u32, t::RTW89_TXWD_BODY2_TXPKT_SIZE) | put(d.mac_id as u32, t::RTW89_TXWD_BODY2_MACID));
    w(&mut o, 3, put(d.seq as u32, t::RTW89_TXWD_BODY3_SW_SEQ) | put(d.agg_en as u32, t::RTW89_TXWD_BODY3_AGG_EN)
        | put(d.bk as u32, t::RTW89_TXWD_BODY3_BK));
    if d.sec_en {
        let s = d.sec_seq;
        w(&mut o, 4, put(s[0] as u32, t::RTW89_TXWD_BODY4_SEC_IV_L0) | put(s[1] as u32, t::RTW89_TXWD_BODY4_SEC_IV_L1));
        w(&mut o, 5, put(s[2] as u32, t::RTW89_TXWD_BODY5_SEC_IV_H2) | put(s[3] as u32, t::RTW89_TXWD_BODY5_SEC_IV_H3)
            | put(s[4] as u32, t::RTW89_TXWD_BODY5_SEC_IV_H4) | put(s[5] as u32, t::RTW89_TXWD_BODY5_SEC_IV_H5));
    }
    w(&mut o, 7, put(d.use_rate as u32, t::RTW89_TXWD_BODY7_USE_RATE_V1) | put(d.data_bw as u32, t::RTW89_TXWD_BODY7_DATA_BW)
        | put(d.gi_ltf as u32, t::RTW89_TXWD_BODY7_GI_LTF) | put(d.data_rate as u32, t::RTW89_TXWD_BODY7_DATA_RATE));
    if !d.en_wd_info { return (o, WD_BODY_LEN); }
    w(&mut o, 8, put(d.stbc as u32, t::RTW89_TXWD_INFO0_DATA_STBC) | put(d.ldpc as u32, t::RTW89_TXWD_INFO0_DATA_LDPC)
        | put(d.dis_data_fb as u32, t::RTW89_TXWD_INFO0_DISDATAFB) | put(d.port as u32, t::RTW89_TXWD_INFO0_MULTIPORT_ID)
        | put(d.er_cap as u32, t::RTW89_TXWD_INFO0_DATA_ER) | put(0, t::RTW89_TXWD_INFO0_DATA_BW_ER));
    w(&mut o, 9, put(d.ampdu_num as u32, t::RTW89_TXWD_INFO1_MAX_AGGNUM) | put(d.a_ctrl_bsr as u32, t::RTW89_TXWD_INFO1_A_CTRL_BSR)
        | put(d.data_retry_lowest_rate as u32, t::RTW89_TXWD_INFO1_DATA_RTY_LOWEST_RATE)
        | put(d.tx_cnt_lmt_en as u32, t::RTW89_TXWD_INFO1_DATA_TXCNT_LMT_SEL) | put(d.tx_cnt_lmt as u32, t::RTW89_TXWD_INFO1_DATA_TXCNT_LMT));
    w(&mut o, 10, put(d.ampdu_density as u32, t::RTW89_TXWD_INFO2_AMPDU_DENSITY) | put(d.sec_en as u32, t::RTW89_TXWD_INFO2_FORCE_KEY_EN)
        | put(d.sec_cam_idx as u32, t::RTW89_TXWD_INFO2_SEC_CAM_IDX));
    w(&mut o, 11, put(d.report as u32, t::RTW89_TXWD_INFO3_SPE_RPT));
    w(&mut o, 12, put(!d.is_bmc as u32, t::RTW89_TXWD_INFO4_RTS_EN) | put(1, t::RTW89_TXWD_INFO4_HW_RTS_EN)
        | put(d.sn as u32, t::RTW89_TXWD_INFO4_SW_DEFINE));
    (o, WD_BODY_LEN + WD_INFO_LEN)
}

/// `rtw89_pci_fill_txaddr_info_v1`: the frame at bus address `dma`, cut in
/// pieces of at most 2044 bytes, one 6-byte entry each (length 10:0, the
/// address bits 35:32 as high-address selector 14:11, "last" 15; address
/// bits 15:0, 31:16). Returns the bytes written and the entry count; a
/// frame longer than ten entries carry is cut short (Linux warns).
pub fn fill_txaddr_info_v1(total_len: u32, mut dma: u64, out: &mut [u8]) -> (usize, u8) {
    let mut remain = total_len;
    let mut n = 0usize;
    while n < t::RTW89_TXADDR_INFO_NR_V1 as usize && remain != 0 {
        let len = remain.min(TXADDR_INFO_LENGTH_V1_MAX);
        remain -= len;
        let opt = put(len, t::B_PCIADDR_LEN_V1_MASK) | put((remain == 0) as u32, t::B_PCIADDR_LS_V1_MASK)
            | put((dma >> 32) as u32, t::B_PCIADDR_HIGH_SEL_V1_MASK);
        let e = &mut out[n * ADDR_INFO_V1_LEN..(n + 1) * ADDR_INFO_V1_LEN];
        e[0..2].copy_from_slice(&(opt as u16).to_le_bytes());
        e[2..4].copy_from_slice(&(dma as u16).to_le_bytes());
        e[4..6].copy_from_slice(&((dma >> 16) as u16).to_le_bytes());
        dma += len as u64;
        n += 1;
    }
    (n * ADDR_INFO_V1_LEN, n as u8)
}

// ---- the 802.11 header ----

/// ieee80211_hdrlen (net/wireless/util.c) on a frame control field.
pub const fn hdrlen(fc: u16) -> usize {
    let ftype = fc & 0x000c;
    if ftype == 0x000c { return 4; } // extension frame
    if ftype == 0x0008 {
        let mut n = if fc & 0x0300 == 0x0300 { 30 } else { 24 };
        if fc & 0x0080 != 0 {
            n += 2;
            if fc & 0x8000 != 0 { n += 4; }
        }
        return n;
    }
    if ftype == 0x0000 { return if fc & 0x8000 != 0 { 28 } else { 24 }; }
    // Control: ACK and CTS are 10 bytes, everything else 16.
    if fc & 0x00e0 == 0x00c0 { 10 } else { 16 }
}

/// ieee80211_is_mgmt.
pub const fn is_mgmt(fc: u16) -> bool { fc & 0x000c == 0x0000 }
/// ieee80211_is_any_nullfunc: a data frame of subtype "null" or "QoS null".
pub const fn is_any_nullfunc(fc: u16) -> bool { matches!(fc & 0x00fc, 0x0048 | 0x00c8) }

// ---- queue and rate selection ----

/// rtw89_core_get_qsel (txrx.h): the access-category queue of a TID (a
/// TID above 7 is warned about and goes to BE).
pub const fn qsel_of_tid(tid: u8) -> u8 {
    (match tid {
        1 | 2 => t::RTW89_TX_QSEL_BK_0,
        4 | 5 => t::RTW89_TX_QSEL_VI_0,
        6 | 7 => t::RTW89_TX_QSEL_VO_0,
        _ => t::RTW89_TX_QSEL_BE_0,
    }) as u8
}

/// rtw89_core_get_tid_indicate: 1 for the second TID of each AC.
pub const fn tid_indicate(tid: u8) -> bool { matches!(tid, 2 | 3 | 5 | 7) }

/// rtw89_core_get_qsel_mgmt.
pub const fn qsel_mgmt(hiq: bool, mac_idx: u8) -> u8 {
    (match (hiq, mac_idx == 1) {
        (true, true) => t::RTW89_TX_QSEL_B1_HI,
        (true, false) => t::RTW89_TX_QSEL_B0_HI,
        (false, true) => t::RTW89_TX_QSEL_B1_MGMT,
        (false, false) => t::RTW89_TX_QSEL_B0_MGMT,
    }) as u8
}

/// rtw89_core_get_ch_dma, the 8852C's PCIe mapping (`get_ch_dma[PCIE]`):
/// a queue selector the chip does not know is warned about and goes to ACH0.
pub const fn ch_dma(qsel: u8) -> u8 {
    (match qsel as u32 {
        t::RTW89_TX_QSEL_BK_0 | t::RTW89_TX_QSEL_BK_1 | t::RTW89_TX_QSEL_BK_2 | t::RTW89_TX_QSEL_BK_3 => t::RTW89_TXCH_ACH1,
        t::RTW89_TX_QSEL_VI_0 | t::RTW89_TX_QSEL_VI_1 | t::RTW89_TX_QSEL_VI_2 | t::RTW89_TX_QSEL_VI_3 => t::RTW89_TXCH_ACH2,
        t::RTW89_TX_QSEL_VO_0 | t::RTW89_TX_QSEL_VO_1 | t::RTW89_TX_QSEL_VO_2 | t::RTW89_TX_QSEL_VO_3 => t::RTW89_TXCH_ACH3,
        t::RTW89_TX_QSEL_B0_MGMT => t::RTW89_TXCH_CH8,
        t::RTW89_TX_QSEL_B0_HI => t::RTW89_TXCH_CH9,
        t::RTW89_TX_QSEL_B1_MGMT => t::RTW89_TXCH_CH10,
        t::RTW89_TX_QSEL_B1_HI => t::RTW89_TXCH_CH11,
        _ => t::RTW89_TXCH_ACH0,
    }) as u8
}

/// The lowest rate of the band (`rtw89_core_get_mgmt_rate` /
/// `_get_data_rate`): OFDM 6M on 5 and 6 GHz, for P2P, or when CCK is not
/// allowed; CCK 1M on 2.4 GHz.
pub const fn lowest_rate(band: Band, no_cck: bool) -> u16 {
    if no_cck || !matches!(band, Band::G2) { t::RTW89_HW_RATE_OFDM6 as u16 } else { t::RTW89_HW_RATE_CCK1 as u16 }
}

/// `lowest + __ffs(rates)`, or `lowest` for an empty bitmap (bit i is the
/// i-th rate of the band's table: 2.4 GHz starts at CCK 1M, 5/6 GHz at
/// OFDM 6M).
pub const fn first_rate(rates: u32, lowest: u16) -> u16 {
    if rates == 0 { lowest } else { lowest + rates.trailing_zeros() as u16 }
}

/// mac80211's cipher suites as the driver tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cipher {
    Wep40,
    Wep104,
    Tkip,
    Ccmp,
    Ccmp256,
    Gcmp,
    Gcmp256,
    AesCmac,
    BipGmac128,
    BipGmac256,
    BipCmac256,
    Other(u32),
}

impl Cipher {
    /// WLAN_CIPHER_SUITE_* (include/linux/ieee80211.h: OUI 00-0F-AC and
    /// the suite type).
    pub const fn from_suite(suite: u32) -> Self {
        match suite {
            0x000f_ac01 => Self::Wep40,
            0x000f_ac02 => Self::Tkip,
            0x000f_ac04 => Self::Ccmp,
            0x000f_ac05 => Self::Wep104,
            0x000f_ac06 => Self::AesCmac,
            0x000f_ac08 => Self::Gcmp,
            0x000f_ac09 => Self::Gcmp256,
            0x000f_ac0a => Self::Ccmp256,
            0x000f_ac0b => Self::BipGmac128,
            0x000f_ac0c => Self::BipGmac256,
            0x000f_ac0d => Self::BipCmac256,
            x => Self::Other(x),
        }
    }

    /// The descriptor's key type (`rtw89_core_tx_update_sec_key`); `None`
    /// for a cipher the TX path does not encrypt (Linux warns and sends
    /// the frame without a key).
    pub const fn tx_sec_type(self) -> Option<u8> {
        Some(match self {
            Self::Wep40 => t::RTW89_SEC_KEY_TYPE_WEP40,
            Self::Wep104 => t::RTW89_SEC_KEY_TYPE_WEP104,
            Self::Tkip => t::RTW89_SEC_KEY_TYPE_TKIP,
            Self::Ccmp => t::RTW89_SEC_KEY_TYPE_CCMP128,
            Self::Ccmp256 => t::RTW89_SEC_KEY_TYPE_CCMP256,
            Self::Gcmp => t::RTW89_SEC_KEY_TYPE_GCMP128,
            Self::Gcmp256 => t::RTW89_SEC_KEY_TYPE_GCMP256,
            _ => return None,
        } as u8)
    }
}

/// What the TX path reads from the interface (`rtw89_vif_link`,
/// `bss_conf`) and, once mac80211 has a station for the peer, from it
/// (`rtw89_sta_link`, `link_sta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxPeer {
    pub mac_id: u8,
    pub port: u8,
    pub mac_idx: u8,
    /// The band of the interface's channel.
    pub band: Band,
    /// `vif->p2p`.
    pub p2p: bool,
    /// `bss_conf->basic_rates` (bitmap over the band's rate table).
    pub basic_rates: u32,
    pub sta: Option<TxSta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxSta {
    pub mac_id: u8,
    /// `link_sta->supp_rates[band]`.
    pub supp_rates: u32,
    /// `rtwsta_link->er_cap`, `ra.stbc_cap`, `ra.ldpc_cap`.
    pub er_cap: bool,
    pub stbc: bool,
    pub ldpc: bool,
    /// `link_sta->ht_cap.ampdu_factor`, `ampdu_density`.
    pub ampdu_factor: u8,
    pub ampdu_density: u8,
}

/// A hardware key the frame is to be encrypted with
/// (`info->control.hw_key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxKey {
    pub cipher: Cipher,
    /// `key->keyidx` (0..3).
    pub keyidx: u8,
    /// `key->hw_key_idx`: the security CAM entry the key was installed in.
    pub hw_key_idx: u8,
    /// The packet number for this frame: Linux takes
    /// `atomic64_inc_return(&key->tx_pn)`, so the caller increments the
    /// key's counter and passes the new value.
    pub pn: u64,
}

/// mac80211's TX flags and the skb fields the descriptor reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TxMeta {
    /// `skb->priority & IEEE80211_QOS_CTL_TAG1D_MASK` (data frames).
    pub tid: u8,
    /// IEEE80211_TX_CTL_NO_CCK_RATE.
    pub no_cck: bool,
    /// IEEE80211_TX_CTL_SEND_AFTER_DTIM (the high queue).
    pub after_dtim: bool,
    /// IEEE80211_TX_CTRL_PORT_CTRL_PROTO (an EAPOL frame).
    pub port_ctrl: bool,
    /// IEEE80211_TX_CTL_AMPDU, with the BA session's buffer size
    /// (`ampdu_params[tid].agg_num`, 0 when not known).
    pub ampdu: Option<u16>,
    pub key: Option<TxKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxError {
    /// Shorter than an 802.11 header the descriptor needs (24 bytes), or
    /// longer than ten address infos carry.
    Length(usize),
    /// Not a TX channel with a WD ring (only firmware commands use CH12).
    Channel(u8),
    /// No free TX BD on the ring (Linux "no available TXBD").
    NoBd,
    /// No free WD page on the ring (Linux "no available TXWD").
    NoWd,
}

/// `rtw89_core_tx_update_desc_info` for an ordinary frame (not injected,
/// not MLO): `hdr` is the start of the frame (at least 24 bytes), `len` its
/// length. The HE HT-control field is never inserted: Linux only inserts
/// it with 4 bytes of headroom in front of the frame, and the frames here
/// have none (`skb_headroom` < IEEE80211_HT_CTL_LEN), so `a_ctrl_bsr` stays
/// off and so does the `bk` toggle that follows it.
pub fn desc_info(hdr: &[u8], len: usize, peer: &TxPeer, meta: &TxMeta) -> Result<DescInfo, TxError> {
    if hdr.len() < 24 || len < 24 { return Err(TxError::Length(len)); }
    if len > MAX_FRAME { return Err(TxError::Length(len)); }
    let fc = u16::from_le_bytes([hdr[0], hdr[1]]);
    let seq_ctrl = u16::from_le_bytes([hdr[22], hdr[23]]);
    let mut d = DescInfo {
        pkt_size: len as u16,
        seq: (seq_ctrl & 0xfff0) >> 4,
        is_bmc: hdr[4] & 1 != 0,
        wd_page: true,
        hiq: meta.after_dtim,
        ..DescInfo::default()
    };
    let mac_id = peer.sta.map(|s| s.mac_id).unwrap_or(peer.mac_id);
    if is_mgmt(fc) || is_any_nullfunc(fc) {
        // rtw89_core_tx_update_mgmt_info
        d.qsel = qsel_mgmt(d.hiq, peer.mac_idx);
        d.ch_dma = ch_dma(d.qsel);
        d.port = if d.hiq { peer.port } else { 0 };
        d.mac_id = mac_id;
        d.hw_ssn_sel = t::RTW89_MGMT_HW_SSN_SEL as u8;
        d.hw_seq_mode = t::RTW89_MGMT_HW_SEQ_MODE as u8;
        d.en_wd_info = true;
        d.use_rate = true;
        d.dis_data_fb = true;
        let lowest = lowest_rate(peer.band, meta.no_cck || peer.p2p);
        d.data_rate = if peer.sta.is_some() { first_rate(peer.basic_rates, lowest) } else { lowest };
        // hw_mgmt_tx_encrypt: protected management frames are encrypted too.
        if let Some(k) = meta.key {
            sec_key(&mut d, &k);
            d.hdr_llc_len = (hdrlen(fc) >> 1) as u8;
        }
    } else {
        // rtw89_core_tx_update_data_info
        let tid = meta.tid;
        d.tid_indicate = tid_indicate(tid);
        d.qsel = if d.hiq { t::RTW89_TX_QSEL_B0_HI as u8 } else { qsel_of_tid(tid) };
        d.ch_dma = ch_dma(d.qsel);
        d.mac_id = mac_id;
        d.port = if d.hiq { peer.port } else { 0 };
        if let Some(s) = peer.sta { d.er_cap = s.er_cap; d.stbc = s.stbc; d.ldpc = s.ldpc; }
        d.en_wd_info = true;
        if let Some(k) = meta.key { sec_key(&mut d, &k); }
        let lowest = lowest_rate(peer.band, peer.p2p);
        d.data_retry_lowest_rate = match peer.sta { Some(s) => first_rate(s.supp_rates, lowest), None => lowest };
        // rtw89_core_tx_update_ampdu_info
        if meta.port_ctrl {
            d.bk = true;
        } else if let (Some(agg), Some(s)) = (meta.ampdu, peer.sta) {
            let num = if agg != 0 { agg as u32 } else { 4u32 << s.ampdu_factor };
            d.agg_en = true;
            d.ampdu_density = s.ampdu_density;
            d.ampdu_num = num.wrapping_sub(1) as u8;
        }
        d.hdr_llc_len = (hdrlen(fc) >> 1) as u8;
    }
    Ok(d)
}

/// rtw89_core_tx_update_sec_key on the 8852C (`hw_sec_hdr`: the PN goes
/// into the descriptor, the security header is 8 bytes from the chip).
fn sec_key(d: &mut DescInfo, k: &TxKey) {
    let Some(ty) = k.cipher.tx_sec_type() else { return };
    d.sec_en = true;
    d.sec_keyid = k.keyidx;
    d.sec_type = ty;
    d.sec_cam_idx = k.hw_key_idx;
    let pn = k.pn.to_le_bytes();
    d.sec_seq.copy_from_slice(&pn[..6]);
    d.wp_offset = 1;
}

// ---- WD pages and the rings ----

/// Where the WD pages of each ring live in the leased region: `pages`
/// pages of 128 bytes per ring, ring after ring from `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WdLayout {
    pub at: u64,
    pub pages: u16,
    /// End of the WD pages (offset).
    pub end: u64,
}

impl WdLayout {
    /// Linux's size: 512 pages per ring (768 KiB), after `after` (e.g.
    /// `Layout::bytes`).
    pub fn standard(after: u64, region_bytes: u64) -> Result<Self, LayoutError> {
        Self::plan(after, WD_PAGES_MAX as u16, region_bytes)
    }

    pub fn plan(after: u64, pages: u16, region_bytes: u64) -> Result<Self, LayoutError> {
        if pages == 0 || pages as usize > WD_PAGES_MAX { return Err(LayoutError::RingLength); }
        let at = (after + 4095) & !4095;
        let end = at + WD_RINGS as u64 * pages as u64 * WD_PAGE_BYTES;
        if end > region_bytes { return Err(LayoutError::TooSmall { need: end, have: region_bytes }); }
        Ok(Self { at, pages, end })
    }

    /// Offset of page `seq` of channel `ch`.
    pub fn page(&self, ch: u8, seq: u16) -> u64 { self.at + (ch as u64 * self.pages as u64 + seq as u64) * WD_PAGE_BYTES }
}

/// A frame buffer in the leased region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxBuf {
    pub offset: u64,
    pub len: usize,
}

/// A frame the chip is done with (`rtw89_pci_tx_status`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub ch: u8,
    pub seq: u16,
    pub cookie: u32,
    /// RTW89_TX_DONE (acknowledged), _RETRY_LIMIT, _LIFE_TIME, _MACID_DROP.
    pub status: u8,
}

impl Completion {
    /// IEEE80211_TX_STAT_ACK.
    pub const fn acked(&self) -> bool { self.status as u32 == t::RTW89_TX_DONE }
}

/// Where a submitted frame went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Submitted {
    pub qsel: u8,
    pub ch: u8,
    /// The WD page (`txwd->seq`).
    pub seq: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TxStats {
    /// Frames written (`tx_ring->tx_cnt`), and by outcome.
    pub tx_cnt: u32,
    pub acked: u32,
    pub retry_lmt: u32,
    pub life_time: u32,
    pub macid_drop: u32,
    /// Status codes Linux calls invalid.
    pub bad_status: u32,
    /// Reports for a channel without a WD ring or a page out of range.
    pub bad_report: u32,
    /// Reports naming a page with no frame pending (a repeat).
    pub stale_report: u32,
    /// "txwd is not idle": the report came before the chip moved past
    /// the page's BD.
    pub not_idle: u32,
    /// The ring index moved past more BDs than are busy ("No busy txwd pages").
    pub no_busy: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    /// On the free list.
    Free,
    /// On the busy list (its BD not yet passed); `pending` while the
    /// frame has no release report.
    Busy { pending: bool },
    /// Off both lists: the BD is passed, the release report not yet in.
    Detached,
}

/// A bounded FIFO of page numbers (Linux's list heads).
struct Fifo {
    buf: [u16; WD_PAGES_MAX],
    head: usize,
    n: usize,
}

impl Fifo {
    const fn new() -> Self { Self { buf: [0; WD_PAGES_MAX], head: 0, n: 0 } }
    fn push(&mut self, v: u16) { self.buf[(self.head + self.n) % WD_PAGES_MAX] = v; self.n += 1; }
    fn pop(&mut self) -> Option<u16> {
        if self.n == 0 { return None; }
        let v = self.buf[self.head];
        self.head = (self.head + 1) % WD_PAGES_MAX;
        self.n -= 1;
        Some(v)
    }
}

struct Ring {
    page: [Page; WD_PAGES_MAX],
    cookie: [u32; WD_PAGES_MAX],
    free: Fifo,
    busy: Fifo,
    /// The BD ring: length, host index (`wp`), last hardware index (`rp`).
    len: u16,
    wp: u16,
    rp: u16,
}

impl Ring {
    fn new(len: u16, pages: u16) -> Self {
        let mut r = Self { page: [Page::Free; WD_PAGES_MAX], cookie: [0; WD_PAGES_MAX], free: Fifo::new(), busy: Fifo::new(),
            len, wp: 0, rp: 0 };
        for i in 0..pages { r.free.push(i); }
        r
    }

    /// rtw89_pci_get_avail_txbd_num: one BD always stays empty.
    fn avail_bd(&self) -> u16 {
        if self.rp > self.wp { self.rp - self.wp - 1 } else { self.len - (self.wp - self.rp) - 1 }
    }
}

/// The data / management TX rings and their release reports.
pub struct Tx {
    rings: [Ring; WD_RINGS],
    pub wd: WdLayout,
    pub rpq: ReleaseQueue,
    pub stats: TxStats,
    /// The PCIe interface is in low-power mode (`pcie::tx_idx_reg`); the
    /// release queue's ring has its own flag.
    pub low_power: bool,
}

impl Tx {
    /// Over the rings `pcie::program_rings` set up (all indexes 0, every
    /// page free).
    pub fn new(l: &Layout, wd: WdLayout) -> Self {
        Self { rings: core::array::from_fn(|ch| Ring::new(l.tx_len[ch], wd.pages)), wd, rpq: ReleaseQueue::new(l),
            stats: TxStats::default(), low_power: false }
    }

    /// rtw89_pci_switch_bd_idx_addr for the TX channels and the release
    /// queue (`ps::Request::SwitchTxRings`).
    pub fn set_low_power(&mut self, low_power: bool) {
        self.low_power = low_power;
        self.rpq.ring.low_power = low_power;
    }

    /// Free WD pages of a channel (`wd_ring->curr_num`).
    pub fn free_pages(&self, ch: u8) -> u16 { self.rings[ch as usize].free.n as u16 }
    /// Free BDs of a channel.
    pub fn free_bds(&self, ch: u8) -> u16 { self.rings[ch as usize].avail_bd() }
    /// Frames written and not yet released, over all rings.
    pub fn pending(&self) -> usize {
        self.rings.iter().map(|r| r.page.iter().filter(|p| matches!(p, Page::Busy { pending: true } | Page::Detached)).count()).sum()
    }
    /// The host index of a channel's BD ring.
    pub fn host_index(&self, ch: u8) -> u16 { self.rings[ch as usize].wp }

    /// rtw89_pci_reclaim_txbd: every BD the chip moved past gives back its
    /// page's place on the busy list; a page whose frame was already
    /// released is free again.
    fn reclaim_txbd(&mut self, m: &mut impl Mmio, ch: usize) {
        let r = &mut self.rings[ch];
        let cur = pcie::hw_index(m.read32(pcie::tx_idx_reg(ch, self.low_power)));
        let cnt = if cur >= r.rp { cur - r.rp } else { r.len - (r.rp - cur) };
        r.rp = cur;
        for _ in 0..cnt {
            let Some(p) = r.busy.pop() else { self.stats.no_busy += 1; break };
            match r.page[p as usize] {
                Page::Busy { pending: false } => { r.page[p as usize] = Page::Free; r.free.push(p); }
                _ => r.page[p as usize] = Page::Detached,
            }
        }
    }

    /// rtw89_pci_release_rpp -> rtw89_pci_release_txwd_skb for one report.
    fn release_rpp(&mut self, m: &mut impl Mmio, rep: ReleaseReport, on: &mut impl FnMut(Completion)) {
        let ch = ch_dma(rep.qsel) as usize;
        if ch >= WD_RINGS || rep.seq as usize >= WD_PAGES_MAX || rep.seq >= self.wd.pages {
            self.stats.bad_report += 1;
            return;
        }
        let seq = rep.seq as usize;
        if matches!(self.rings[ch].page[seq], Page::Free | Page::Busy { .. }) {
            self.reclaim_txbd(m, ch);
            if matches!(self.rings[ch].page[seq], Page::Free | Page::Busy { .. }) { self.stats.not_idle += 1; }
        }
        let r = &mut self.rings[ch];
        let pending = matches!(r.page[seq], Page::Busy { pending: true } | Page::Detached);
        if pending {
            match rep.tx_status as u32 {
                t::RTW89_TX_DONE => self.stats.acked += 1,
                t::RTW89_TX_RETRY_LIMIT => self.stats.retry_lmt += 1,
                t::RTW89_TX_LIFE_TIME => self.stats.life_time += 1,
                t::RTW89_TX_MACID_DROP => self.stats.macid_drop += 1,
                _ => self.stats.bad_status += 1,
            }
            on(Completion { ch: ch as u8, seq: seq as u16, cookie: r.cookie[seq], status: rep.tx_status });
        } else {
            self.stats.stale_report += 1;
        }
        match r.page[seq] {
            Page::Detached => { r.page[seq] = Page::Free; r.free.push(seq as u16); }
            Page::Busy { .. } => r.page[seq] = Page::Busy { pending: false },
            Page::Free => {}
        }
    }

    /// rtw89_pci_poll_rpq_dma: reads every release report pending on RPQ.
    /// Returns the RPQ buffers handed back.
    pub fn poll_release(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, l: &Layout, mut on: impl FnMut(Completion)) -> u16 {
        let mut rpq = core::mem::replace(&mut self.rpq, ReleaseQueue::new(l));
        let n = rpq.poll_with(m, dma, l, |m, rep| self.release_rpp(m, rep, &mut on));
        self.rpq = rpq;
        n
    }

    /// __rtw89_pci_check_and_reclaim_tx_resource: how many frames channel
    /// `ch` takes now; with no BD or no page left, the release reports are
    /// read first and the BD ring reclaimed.
    pub fn resources(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, l: &Layout, ch: u8, on: impl FnMut(Completion)) -> u16 {
        let c = ch as usize;
        if c >= WD_RINGS { return 0; }
        let (bd, wd) = (self.rings[c].avail_bd(), self.rings[c].free.n);
        if wd == 0 || bd == 0 {
            let n = self.poll_release(m, dma, l, on);
            if n == 0 && wd == 0 { return 0; }
            if self.rings[c].avail_bd() == 0 { self.reclaim_txbd(m, c); }
        }
        self.rings[c].avail_bd().min(self.rings[c].free.n as u16)
    }

    /// rtw89_pci_tx_write for channel `d.ch_dma`: takes a free page, fills
    /// it (`rtw89_pci_txwd_submit`: descriptor, WP info with the page's
    /// sequence and the valid bit, address info of `frame` at bus address
    /// `base + frame.offset`), points the next BD at it. The chip sees it
    /// after `kick_off`. `cookie` comes back in the frame's `Completion`.
    pub fn write(&mut self, dma: &mut impl Dma, base: u64, l: &Layout, d: &mut DescInfo, frame: TxBuf, cookie: u32)
        -> Result<u16, TxError>
    {
        let ch = d.ch_dma as usize;
        if ch >= WD_RINGS { return Err(TxError::Channel(d.ch_dma)); }
        if frame.len > MAX_FRAME { return Err(TxError::Length(frame.len)); }
        if self.rings[ch].avail_bd() == 0 { return Err(TxError::NoBd); }
        let Some(seq) = self.rings[ch].free.pop() else { return Err(TxError::NoWd) };
        // rtw89_pci_txwd_submit
        let mut page = [0u8; WD_MAX_LEN];
        let txwd_len = if d.en_wd_info { WD_BODY_LEN + WD_INFO_LEN } else { WD_BODY_LEN };
        page[txwd_len..txwd_len + 2].copy_from_slice(&((seq as u32 | t::RTW89_PCI_TXWP_VALID) as u16).to_le_bytes());
        self.stats.tx_cnt += 1;
        let (alen, nr) = fill_txaddr_info_v1(frame.len as u32, base + frame.offset, &mut page[txwd_len + WP_INFO_LEN..]);
        d.addr_info_nr = nr;
        let len = txwd_len + WP_INFO_LEN + alen;
        let (desc, n) = fill_txdesc_v1(d);
        page[..n].copy_from_slice(&desc[..n]);
        let at = self.wd.page(ch as u8, seq);
        dma.write(at, &page[..len]);
        let r = &mut self.rings[ch];
        r.page[seq as usize] = Page::Busy { pending: true };
        r.cookie[seq as usize] = cookie;
        r.busy.push(seq);
        let bus = base + at;
        dma.write(l.tx_ring[ch] + r.wp as u64 * BD_BYTES, &pcie::bd(len as u16, bus, true));
        r.wp = if r.wp + 1 < r.len { r.wp + 1 } else { 0 };
        Ok(seq)
    }

    /// rtw89_pci_ops_tx_kick_off: the channel's host index.
    pub fn kick_off(&mut self, m: &mut impl Mmio, ch: u8) {
        if (ch as usize) < WD_RINGS { m.write16(pcie::tx_idx_reg(ch as usize, self.low_power), self.rings[ch as usize].wp); }
    }

    /// rtw89_core_tx_write (through `rtw89_core_tx_update_desc_info`) and
    /// the kick `rtw89_ops_tx` follows it with: the frame's header is read
    /// back from the region, the descriptor built, the page written and
    /// the ring kicked.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, base: u64, l: &Layout, peer: &TxPeer, meta: &TxMeta,
        frame: TxBuf, cookie: u32) -> Result<Submitted, TxError>
    {
        let mut hdr = [0u8; HDR_PEEK];
        let n = frame.len.min(HDR_PEEK);
        dma.read(frame.offset, &mut hdr[..n]);
        let mut d = desc_info(&hdr[..n], frame.len, peer, meta)?;
        let seq = self.write(dma, base, l, &mut d, frame, cookie)?;
        self.kick_off(m, d.ch_dma);
        Ok(Submitted { qsel: d.qsel, ch: d.ch_dma, seq })
    }
}
