// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Joining a BSS as a station: what Linux rtw89 does on an 802.11ax chip
//! for the mac80211 calls of a connection, in mac80211's order.
//!
//! 1. `BSS_CHANGED_BSSID` (`rtw89_ops_link_info_changed`): the BSSID goes
//!    into the interface's BSSID CAM entry, then the address CAM command
//!    (`rtw89_fw_h2c_cam`, no station yet).
//! 2. Station NOTEXIST -> NONE (`rtw89_core_sta_link_add`, station mode):
//!    the RF calibrations of the channel (`rtw89_chip_rfk_channel`, which
//!    the caller runs: `Step::RfkChannel`), DIG paused
//!    (`rtw89_phy_dig_suspend`). No host command.
//! 3. `BSS_CHANGED_ASSOC` (`rtw89_station_mode_sta_assoc` ->
//!    `__rtw89_ops_sta_assoc`, then `__rtw89_ops_bss_assoc`): the
//!    interface becomes "infrastructure" (`rtw89_vif_type_mapping`), the
//!    CMAC table of the AP's MAC id (`rtw89_fw_h2c_assoc_cmac_tbl`), join
//!    info "connected", the address CAM with the AP and the AID, the
//!    rate adaptation command (`rtw89_phy_ra_assoc`, `ra`), the
//!    PS-Poll / null / QoS-null templates offloaded and named to the
//!    firmware (`rtw89_fw_h2c_general_pkt`), the beacon filter on
//!    (`rtw89_fw_h2c_set_bcn_fltr_cfg`), DIG resumed, then the port's
//!    registers for the BSS (`rtw89_mac_port_update`: beacon interval,
//!    DTIM, BSS colour, BSSID filter, TSF sync).
//! 4. Teardown, station ASSOC -> AUTH (`rtw89_core_sta_link_disassoc`: the
//!    beacon filter off), AUTH -> NONE (`rtw89_core_sta_link_disconnect`:
//!    "no link", the templates deleted, CMAC table, join info
//!    "disconnected", address CAM), NONE -> NOTEXIST
//!    (`rtw89_core_sta_link_remove`: nothing to send for a station), then
//!    `BSS_CHANGED_BSSID` with the zero address again.
//! 5. Keys (`rtw89_ops_set_key` -> `rtw89_cam_sec_key_add` / `_del`): a
//!    security CAM entry (two for 256-bit keys) written by host command,
//!    attached to a slot of the address CAM entry, then the DMAC table's
//!    key fields (`rtw89_fw_h2c_dctl_sec_cam_v1`) and the address CAM.
//!
//! The payloads are built byte for byte as the Linux structs lay them out;
//! `Join` runs one of these operations at a time over a `link::Link`, one
//! bounded step per call, reading RXQ itself for the packet offload
//! answers it waits for and handing everything else on.

use crate::coex::RoleState;
use crate::chan::Band;
use crate::h2c::{self, Header, HEADER_BYTES};
use crate::hostif_regs as h;
use crate::join_regs as j;
use crate::link::{Link, LinkError, Rx, RING_POLL_US};
use crate::pcie::{Dma, FWCMD_BUF_BYTES, FWCMD_DESC_BYTES};
use crate::qos::{self, Ampdu, BaCam, TxQueueParams, NUM_ACS, NUM_TIDS};
use crate::ra::{self, RaInfo, RaReport};
use crate::scan::{self, ChipState, CmdFail, Ofld, PKT_OFLD_OP_ADD, PKT_OFLD_OP_DEL, POLL_US, RX_BUDGET, WAIT_COND_TIMEOUT_US};
use crate::seq::Op;
use crate::tx::{self, Cipher};
use crate::tx_regs as t;
use crate::vif::{self, Vif, BCN_ERLY_DEF, BCN_ERLY_SET_DLY, BCN_HOLD_DEF, BCN_INTERVAL, BCN_MASK_DEF, BCN_SETUP_DEF, TBTT_AGG_DEF,
    TBTT_ERLY_DEF};
use crate::Mmio;

const fn put(value: u32, mask: u32) -> u32 { (value << mask.trailing_zeros()) & mask }

fn words<const W: usize, const N: usize>(w: [u32; W]) -> [u8; N] {
    let mut b = [0u8; N];
    for (i, x) in w.iter().enumerate() { b[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes()); }
    b
}

/// fw.c: H2C_GENERAL_PKT_LEN, H2C_GENERAL_PKT_ID_UND.
pub const GENERAL_PKT_LEN: usize = 6;
pub const GENERAL_PKT_ID_UND: u8 = 0xff;
/// sizeof(struct rtw89_h2c_dctlinfo_ud_v1): c0, w0..w7, m0..m7.
pub const DCTL_LEN: usize = 68;
/// sizeof(struct rtw89_h2c_bcnfltr).
pub const BCNFLTR_LEN: usize = 4;
pub const SEC_CAM_CMD_LEN: usize = j::H2C_SEC_CAM_LEN as usize;
/// rtw8852c_chip_info.scam_num.
pub const SEC_CAM_NUM: usize = 128;
/// The longest key Linux takes ("maximum key length 256-bit").
pub const MAX_KEY_LEN: usize = 32;
/// Slots of an address CAM entry (RTW89_SEC_CAM_IN_ADDR_CAM).
pub const SLOTS: usize = j::RTW89_SEC_CAM_IN_ADDR_CAM as usize;
/// include/linux/ieee80211-he.h: IEEE80211_HE_PHY_CAP6_PPE_THRESHOLD_PRESENT,
/// IEEE80211_HE_PHY_CAP9_NOMINAL_PKT_PADDING_MASK,
/// IEEE80211_PPE_THRES_RU_INDEX_BITMASK_MASK, IEEE80211_PPE_THRES_NSS_MASK,
/// IEEE80211_PPE_THRES_INFO_PPET_SIZE; IEEE80211_HE_PPE_THRES_MAX_LEN.
pub const HE_PHY_CAP6_PPE_THRESHOLD_PRESENT: u8 = 0x80;
pub const HE_PHY_CAP9_NOMINAL_PKT_PADDING_MASK: u8 = 0xc0;
pub const PPE_THRES_RU_INDEX_BITMASK_MASK: u8 = 0x78;
pub const PPE_THRES_NSS_MASK: u16 = 7;
pub const PPE_THRES_INFO_PPET_SIZE: u32 = 3;
pub const HE_PPE_THRES_MAX_LEN: usize = 25;
/// RTW89_PPE_BW_NUM (RTW89_CHANNEL_WIDTH_320 + 1).
pub const PPE_BW_NUM: usize = j::RTW89_CHANNEL_WIDTH_320 as usize + 1;
/// The longest template (QoS null: 3-address header and QoS control).
pub const TEMPLATE_MAX: usize = 26;

// ---- what mac80211 knows about the BSS and the AP ----

/// `bss_conf` / `vif->cfg` fields the join reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bss {
    /// `bss_conf->bssid` (the BSSID CAM entry).
    pub bssid: [u8; 6],
    /// `vif->cfg.aid`.
    pub aid: u16,
    /// `bss_conf->beacon_int` (TU), `dtim_period`.
    pub beacon_int: u16,
    pub dtim_period: u8,
    /// `bss_conf->he_support` (the interface's HE trigger bit).
    pub he_support: bool,
    /// `bss_conf->he_bss_color.color`.
    pub bss_color: u8,
    /// `bss_conf->nontransmitted`, `bssid_index` (multiple BSSID).
    pub nontransmitted: bool,
    pub bssid_index: u8,
    /// `bss_conf->cqm_rssi_thold` / `cqm_rssi_hyst`; 0 = Linux's defaults.
    pub cqm_rssi_thold: i32,
    pub cqm_rssi_hyst: u32,
    /// `bss_conf->he_oper.params & IEEE80211_HE_OPERATION_ER_SU_DISABLE`.
    pub he_er_su_disable: bool,
}

/// The AP as a station (`ieee80211_link_sta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaInfo {
    /// `link_sta->addr`.
    pub addr: [u8; 6],
    /// `sta->wme`.
    pub wme: bool,
    /// `link_sta->he_cap.has_he`, `rx_nss`, the HE PHY capabilities and
    /// the PPE thresholds field (`he_cap.ppe_thres`).
    pub has_he: bool,
    pub rx_nss: u8,
    pub he_phy_cap: [u8; 11],
    pub ppe_thres: [u8; HE_PPE_THRES_MAX_LEN],
    /// What rate adaptation reads besides the above (`ra::Peer`):
    /// `supp_rates[band]`, the HT / VHT capabilities when supported, the HE
    /// RX MCS maps, `link_sta->bandwidth`.
    pub supp_rates: u32,
    pub ht: Option<ra::HtCap>,
    pub vht: Option<ra::VhtCap>,
    pub he_mcs: ra::HeMcs,
    pub bandwidth: ra::StaBw,
    /// `ht_cap.ampdu_factor` / `ht_cap.ampdu_density` (what the TX
    /// descriptor's A-MPDU fields read).
    pub ampdu_factor: u8,
    pub ampdu_density: u8,
}

impl StaInfo {
    pub const fn new(addr: [u8; 6]) -> Self {
        Self { addr, wme: false, has_he: false, rx_nss: 1, he_phy_cap: [0; 11], ppe_thres: [0; HE_PPE_THRES_MAX_LEN],
            supp_rates: 0, ht: None, vht: None,
            he_mcs: ra::HeMcs { rx_mcs_80: 0xffff, rx_mcs_160: 0xffff, rx_mcs_80p80: 0xffff }, bandwidth: ra::StaBw::Bw20,
            ampdu_factor: 0, ampdu_density: 0 }
    }

    /// The peer as rate adaptation reads it.
    pub fn peer(&self) -> ra::Peer {
        ra::Peer { supp_rates: self.supp_rates, ht: self.ht, vht: self.vht, has_he: self.has_he, he_phy_cap: self.he_phy_cap,
            he_mcs: self.he_mcs, bandwidth: self.bandwidth, rx_nss: self.rx_nss }
    }
}

/// The firmware features the join depends on (`fw_feat_tbl`, 8852C).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FwFeatures {
    pub beacon_filter: bool,
    pub beacon_loss_count_v1: bool,
}

impl FwFeatures {
    /// For an 8852C firmware of this version: BEACON_FILTER from
    /// 0.27.56.10, BEACON_LOSS_COUNT_V1 from 0.27.128.0.
    pub const fn rtl8852c(major: u8, minor: u8, sub: u8, idx: u8) -> Self {
        let v = (major as u32) << 24 | (minor as u32) << 16 | (sub as u32) << 8 | idx as u32;
        Self { beacon_filter: v >= (27 << 16 | 56 << 8 | 10), beacon_loss_count_v1: v >= (27 << 16 | 128 << 8) }
    }
}

// ---- the address CAM's keys and the security CAM ----

/// The key part of `struct rtw89_addr_cam_entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddrCamSec {
    pub sec_ent_mode: u8,
    /// `sec_cam_map[0]`: the slots in use.
    pub map: u8,
    pub keyid: [u8; SLOTS],
    pub ent: [u8; SLOTS],
}

impl AddrCamSec {
    /// `rtw89_cam_init_addr_cam`: mode "normal", no keys.
    pub const fn new() -> Self { Self { sec_ent_mode: j::RTW89_ADDR_CAM_SEC_NORMAL as u8, map: 0, keyid: [0; SLOTS], ent: [0; SLOTS] } }

    fn first_zero(&self, from: usize) -> usize { (from..SLOTS).find(|&i| self.map & (1 << i) == 0).unwrap_or(SLOTS) }

    /// rtw89_cam_get_addr_cam_key_idx.
    pub fn slot_for(&self, hw_type: u8, pairwise: bool) -> Option<usize> {
        let bip = hw_type as u32 == t::RTW89_SEC_KEY_TYPE_BIP_CCMP128;
        match self.sec_ent_mode as u32 {
            j::RTW89_ADDR_CAM_SEC_ALL_UNI => Some(self.first_zero(0)).filter(|&i| i < SLOTS),
            j::RTW89_ADDR_CAM_SEC_NORMAL => {
                let (from, last) = if bip { (5, 6) } else if pairwise { (0, 1) } else { (2, 4) };
                Some(self.first_zero(from)).filter(|&i| i <= last)
            }
            j::RTW89_ADDR_CAM_SEC_4GROUP => {
                if bip { return if self.map & (1 << 6) != 0 { None } else { Some(6) }; }
                let (from, last) = if pairwise { (0, 1) } else { (2, 5) };
                Some(self.first_zero(from)).filter(|&i| i <= last)
            }
            _ => None,
        }
    }
}

impl Default for AddrCamSec {
    fn default() -> Self { Self::new() }
}

/// The security CAM (`cam_info->sec_cam_map`, `sec_entries`): which
/// entries are taken, which start a 256-bit key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecCam {
    used: [u32; SEC_CAM_NUM / 32],
    head: [u32; SEC_CAM_NUM / 32],
    ext: [u32; SEC_CAM_NUM / 32],
}

impl SecCam {
    fn test(m: &[u32; 4], i: usize) -> bool { m[i / 32] & (1 << (i % 32)) != 0 }
    fn set(m: &mut [u32; 4], i: usize, v: bool) { if v { m[i / 32] |= 1 << (i % 32) } else { m[i / 32] &= !(1 << (i % 32)) } }

    /// Entry `i` holds part of a key.
    pub fn in_use(&self, i: usize) -> bool { i < SEC_CAM_NUM && Self::test(&self.used, i) }
    /// Entry `i` is a key's first entry (`sec_entries[i]`).
    pub fn is_key(&self, i: usize) -> bool { i < SEC_CAM_NUM && Self::test(&self.head, i) }

    /// rtw89_cam_get_avail_sec_cam.
    pub fn alloc(&mut self, ext: bool) -> Option<u8> {
        let free = |s: &Self, i: usize| !Self::test(&s.used, i);
        let idx = if !ext {
            (0..SEC_CAM_NUM).find(|&i| free(self, i))?
        } else {
            let mut i = 0;
            loop {
                while i < SEC_CAM_NUM && !free(self, i) { i += 1; }
                if i >= SEC_CAM_NUM - 1 { return None; }
                if free(self, i + 1) { break i; }
                i += 1;
            }
        };
        Self::set(&mut self.used, idx, true);
        if ext { Self::set(&mut self.used, idx + 1, true); }
        Self::set(&mut self.head, idx, true);
        Self::set(&mut self.ext, idx, ext);
        Some(idx as u8)
    }

    /// Gives back the entries of the key at `idx`.
    pub fn free(&mut self, idx: u8) {
        let i = idx as usize;
        Self::set(&mut self.used, i, false);
        if Self::test(&self.ext, i) && i + 1 < SEC_CAM_NUM { Self::set(&mut self.used, i + 1, false); }
        Self::set(&mut self.head, i, false);
        Self::set(&mut self.ext, i, false);
    }
}

/// Why a key was not installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyError {
    /// The cipher is not done in hardware (EOPNOTSUPP: mac80211 does it
    /// in software).
    NotSupported,
    /// Longer than 32 bytes (EINVAL).
    Length(usize),
    /// No free security CAM entry (EBUSY).
    NoSecCam,
    /// `key_del` for an index that holds no key (EINVAL).
    NotFound(u8),
}

/// rtw89_cam_sec_key_add: the hardware key type and whether it takes two
/// security CAM entries.
pub const fn hw_key_type(c: Cipher) -> Result<(u8, bool), KeyError> {
    Ok(match c {
        Cipher::Wep40 => (t::RTW89_SEC_KEY_TYPE_WEP40 as u8, false),
        Cipher::Wep104 => (t::RTW89_SEC_KEY_TYPE_WEP104 as u8, false),
        // hw_tkip_crypto: the 8852C does TKIP itself (mac80211 adds the MIC).
        Cipher::Tkip => (t::RTW89_SEC_KEY_TYPE_TKIP as u8, false),
        Cipher::Ccmp => (t::RTW89_SEC_KEY_TYPE_CCMP128 as u8, false),
        Cipher::Ccmp256 => (t::RTW89_SEC_KEY_TYPE_CCMP256 as u8, true),
        Cipher::Gcmp => (t::RTW89_SEC_KEY_TYPE_GCMP128 as u8, false),
        Cipher::Gcmp256 => (t::RTW89_SEC_KEY_TYPE_GCMP256 as u8, true),
        Cipher::AesCmac => (t::RTW89_SEC_KEY_TYPE_BIP_CCMP128 as u8, false),
        _ => return Err(KeyError::NotSupported),
    })
}

// ---- the host commands ----

/// rtw89_cam_get_sec_key_cmd: entry `idx` (+1 for the second half of a
/// 256-bit key), its length, key type, the ext-key bit (set on the second
/// half's command only) and 16 key bytes (bytes 16..31 for the second
/// half).
pub fn sec_cam_payload(idx: u8, hw_type: u8, second: bool, key: &[u8; MAX_KEY_LEN]) -> [u8; SEC_CAM_CMD_LEN] {
    let mut w = [0u32; 6];
    w[0] = put(idx as u32 + second as u32, 0xff) | put(0, 0xff00) | put(j::RTW89_SEC_CAM_LEN, 0xff_0000);
    w[1] = put(hw_type as u32, 0xf) | put(second as u32, 1 << 4) | put(0, 1 << 5);
    let k = if second { 16 } else { 0 };
    for i in 0..4 { w[2 + i] = u32::from_le_bytes(key[k + i * 4..k + i * 4 + 4].try_into().unwrap()); }
    words(w)
}

/// MAC / SEC_CAM / SEC_UPD, receive ack.
pub fn sec_cam_packet(idx: u8, hw_type: u8, second: bool, key: &[u8; MAX_KEY_LEN], seq: u8)
    -> [u8; HEADER_BYTES + SEC_CAM_CMD_LEN]
{
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_MAC_SEC_CAM as u8, j::H2C_FUNC_MAC_SEC_UPD as u8, seq, true, false),
        sec_cam_payload(idx, hw_type, second, key))
}

/// rtw89_cam_fill_dctl_sec_cam_info_v1 (no WoWLAN key): the key ids,
/// valid map and entries, each word with its mask word.
pub fn dctl_sec_cam_payload(mac_id: u8, s: &AddrCamSec) -> [u8; DCTL_LEN] {
    const KID: [u32; SLOTS] = [j::DCTLINFO_V1_W4_SEC_ENT0_KEYID, j::DCTLINFO_V1_W4_SEC_ENT1_KEYID, j::DCTLINFO_V1_W4_SEC_ENT2_KEYID,
        j::DCTLINFO_V1_W4_SEC_ENT3_KEYID, j::DCTLINFO_V1_W4_SEC_ENT4_KEYID, j::DCTLINFO_V1_W4_SEC_ENT5_KEYID,
        j::DCTLINFO_V1_W4_SEC_ENT6_KEYID];
    // c0, w0..w7 at 1..8, m0..m7 at 9..16.
    let mut w = [0u32; 17];
    w[0] = put(mac_id as u32, j::DCTLINFO_V1_C0_MACID) | put(1, j::DCTLINFO_V1_C0_OP);
    for (i, m) in KID.iter().enumerate() { w[1 + 4] |= put(s.keyid[i] as u32, *m); w[9 + 4] |= *m; }
    w[1 + 5] = put(s.map as u32, j::DCTLINFO_V1_W5_SEC_ENT_VALID) | put(s.ent[0] as u32, j::DCTLINFO_V1_W5_SEC_ENT0)
        | put(s.ent[1] as u32, j::DCTLINFO_V1_W5_SEC_ENT1) | put(s.ent[2] as u32, j::DCTLINFO_V1_W5_SEC_ENT2);
    w[9 + 5] = j::DCTLINFO_V1_W5_SEC_ENT_VALID | j::DCTLINFO_V1_W5_SEC_ENT0 | j::DCTLINFO_V1_W5_SEC_ENT1 | j::DCTLINFO_V1_W5_SEC_ENT2;
    w[1 + 6] = put(s.ent[3] as u32, j::DCTLINFO_V1_W6_SEC_ENT3) | put(s.ent[4] as u32, j::DCTLINFO_V1_W6_SEC_ENT4)
        | put(s.ent[5] as u32, j::DCTLINFO_V1_W6_SEC_ENT5) | put(s.ent[6] as u32, j::DCTLINFO_V1_W6_SEC_ENT6);
    w[9 + 6] = j::DCTLINFO_V1_W6_SEC_ENT3 | j::DCTLINFO_V1_W6_SEC_ENT4 | j::DCTLINFO_V1_W6_SEC_ENT5 | j::DCTLINFO_V1_W6_SEC_ENT6;
    words(w)
}

/// MAC / FR_EXCHG / DCTLINFO_UD_V1, no acks.
pub fn dctl_sec_cam_packet(mac_id: u8, s: &AddrCamSec, seq: u8) -> [u8; HEADER_BYTES + DCTL_LEN] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_MAC_FR_EXCHG as u8, j::H2C_FUNC_MAC_DCTLINFO_UD_V1 as u8, seq, false, false),
        dctl_sec_cam_payload(mac_id, s))
}

/// What the address CAM command says about the peer: with a station
/// (`rtwsta_link`) the peer address is the station's and the MAC id its
/// own; without, the BSSID and the interface's MAC id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CamPeer {
    pub tma: [u8; 6],
    pub mac_id: u8,
    /// `vif->cfg.aid` (written for an "infrastructure" interface only).
    pub aid: u16,
    pub sec: AddrCamSec,
    /// `bss_conf->nontransmitted`: the BSSID CAM matches 5 bytes.
    pub nontransmitted: bool,
}

/// struct rtw89_h2c_addr_cam_v0: `rtw89_cam_fill_addr_cam_info` and
/// `rtw89_cam_fill_bssid_cam_info` (no scan address, no address mask, no
/// WoWLAN or WAPI bits). The BSSID CAM part carries `v.bssid`.
pub fn addr_cam_payload(v: &Vif, p: &CamPeer) -> [u8; vif::ADDR_CAM_LEN] {
    let (sma, tma, bssid) = (&v.mac_addr, &p.tma, &v.bssid);
    let s = &p.sec;
    let mut w = [0u32; 15];
    w[1] = put(v.addr_cam_idx as u32, h::ADDR_CAM_W1_IDX) | put(0, h::ADDR_CAM_W1_OFFSET)
        | put(h::ADDR_CAM_ENT_SHORT_SIZE, h::ADDR_CAM_W1_LEN);
    w[2] = put(1, h::ADDR_CAM_W2_VALID) | put(v.net_type as u32, h::ADDR_CAM_W2_NET_TYPE)
        | put(v.phy_idx as u32, h::ADDR_CAM_W2_BB_SEL) | put(vif::addr_hash(sma) as u32, h::ADDR_CAM_W2_SMA_HASH)
        | put(vif::addr_hash(tma) as u32, h::ADDR_CAM_W2_TMA_HASH);
    w[3] = put(v.bssid_cam_idx as u32, h::ADDR_CAM_W3_BSSID_CAM_IDX);
    w[4] = u32::from_le_bytes([sma[0], sma[1], sma[2], sma[3]]);
    w[5] = u32::from_le_bytes([sma[4], sma[5], tma[0], tma[1]]);
    w[6] = u32::from_le_bytes([tma[2], tma[3], tma[4], tma[5]]);
    w[8] = put(v.port as u32, h::ADDR_CAM_W8_PORT_INT) | put(v.port as u32, h::ADDR_CAM_W8_TSF_SYNC)
        | put(v.trigger as u32, h::ADDR_CAM_W8_TF_TRS) | put(p.mac_id as u32, h::ADDR_CAM_W8_MACID);
    if v.net_type as u32 == j::RTW89_NET_TYPE_INFRA { w[9] = put(p.aid as u32 & 0xfff, j::ADDR_CAM_W9_AID12); }
    const KID: [u32; SLOTS] = [j::ADDR_CAM_W9_SEC_ENT0_KEYID, j::ADDR_CAM_W9_SEC_ENT1_KEYID, j::ADDR_CAM_W9_SEC_ENT2_KEYID,
        j::ADDR_CAM_W9_SEC_ENT3_KEYID, j::ADDR_CAM_W9_SEC_ENT4_KEYID, j::ADDR_CAM_W9_SEC_ENT5_KEYID, j::ADDR_CAM_W9_SEC_ENT6_KEYID];
    w[9] |= put(s.sec_ent_mode as u32, j::ADDR_CAM_W9_SEC_ENT_MODE);
    for (i, m) in KID.iter().enumerate() { w[9] |= put(s.keyid[i] as u32, *m); }
    w[10] = put(s.map as u32, j::ADDR_CAM_W10_SEC_ENT_VALID) | put(s.ent[0] as u32, j::ADDR_CAM_W10_SEC_ENT0)
        | put(s.ent[1] as u32, j::ADDR_CAM_W10_SEC_ENT1) | put(s.ent[2] as u32, j::ADDR_CAM_W10_SEC_ENT2);
    w[11] = put(s.ent[3] as u32, j::ADDR_CAM_W11_SEC_ENT3) | put(s.ent[4] as u32, j::ADDR_CAM_W11_SEC_ENT4)
        | put(s.ent[5] as u32, j::ADDR_CAM_W11_SEC_ENT5) | put(s.ent[6] as u32, j::ADDR_CAM_W11_SEC_ENT6);
    w[12] = put(v.bssid_cam_idx as u32, h::ADDR_CAM_W12_BSSID_IDX) | put(0, h::ADDR_CAM_W12_BSSID_OFFSET)
        | put(h::BSSID_CAM_ENT_SIZE, h::ADDR_CAM_W12_BSSID_LEN);
    let mask = if p.nontransmitted { j::RTW89_BSSID_MATCH_5_BYTES } else { j::RTW89_BSSID_MATCH_ALL };
    w[13] = put(1, h::ADDR_CAM_W13_BSSID_VALID) | put(mask, h::ADDR_CAM_W13_BSSID_MASK)
        | put(v.phy_idx as u32, h::ADDR_CAM_W13_BSSID_BB_SEL) | put(v.bss_color as u32, h::ADDR_CAM_W13_BSSID_BSS_COLOR)
        | put(bssid[0] as u32, h::ADDR_CAM_W13_BSSID_BSSID0) | put(bssid[1] as u32, h::ADDR_CAM_W13_BSSID_BSSID1);
    w[14] = u32::from_le_bytes([bssid[2], bssid[3], bssid[4], bssid[5]]);
    words(w)
}

/// MAC / ADDR_CAM_UPDATE / ADDR_CAM_UPD, done ack.
pub fn addr_cam_packet(v: &Vif, p: &CamPeer, seq: u8) -> [u8; HEADER_BYTES + vif::ADDR_CAM_LEN] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, h::H2C_CL_MAC_ADDR_CAM_UPDATE as u8, h::H2C_FUNC_MAC_ADDR_CAM_UPD as u8, seq, false, true),
        addr_cam_payload(v, p))
}

/// __get_sta_he_pkt_padding: the nominal packet padding per bandwidth
/// (20, 40, 80, 160, 320 MHz) from the AP's HE capabilities, for
/// `nss` = min(AP RX NSS, our TX NSS) - 1.
pub fn he_pkt_padding(he_phy_cap: &[u8; 11], ppe: &[u8; HE_PPE_THRES_MAX_LEN], nss: u8) -> [u8; PPE_BW_NUM] {
    let mut pads = [0u8; PPE_BW_NUM];
    if he_phy_cap[6] & HE_PHY_CAP6_PPE_THRESHOLD_PRESENT == 0 {
        let pad = (he_phy_cap[9] & HE_PHY_CAP9_NOMINAL_PKT_PADDING_MASK) >> 6;
        return [pad; PPE_BW_NUM];
    }
    let ru_bitmap = (ppe[0] & PPE_THRES_RU_INDEX_BITMASK_MASK) >> 3;
    let mut n = 7 + (ru_bitmap.count_ones() * PPE_THRES_INFO_PPET_SIZE * 2) * nss as u32;
    for (i, pad) in pads.iter_mut().enumerate() {
        if ru_bitmap & (1 << i) == 0 { *pad = 1; continue; }
        let (idx, mut sh) = ((n >> 3) as usize, n & 7);
        n += PPE_THRES_INFO_PPET_SIZE * 2;
        let ppe_w = u16::from_le_bytes([ppe.get(idx).copied().unwrap_or(0), ppe.get(idx + 1).copied().unwrap_or(0)]);
        let ppe16 = (ppe_w >> sh) & PPE_THRES_NSS_MASK;
        sh += PPE_THRES_INFO_PPET_SIZE;
        let ppe8 = (ppe_w >> sh) & PPE_THRES_NSS_MASK;
        *pad = if ppe16 != 7 && ppe8 == 7 {
            j::RTW89_PE_DURATION_16 as u8
        } else if ppe8 != 7 {
            j::RTW89_PE_DURATION_8 as u8
        } else {
            j::RTW89_PE_DURATION_0 as u8
        };
    }
    pads
}

/// rtw89_fw_h2c_assoc_cmac_tbl on the 8852C (CCTLINFO_UD_V1, a station
/// interface, a station peer): no RTS / data fallback, the RTS retry
/// floor, TX count limits off, uplink/downlink "station", the port, the
/// HE padding of 20/40/80/160 MHz, the BSR format of an HE AP. Each field
/// with its mask in the word eight further on.
pub fn assoc_cmac_tbl_payload(mac_id: u8, port: u8, lowest_rate: u16, pads: &[u8; PPE_BW_NUM], has_he: bool) -> [u8; vif::CMC_TBL_LEN] {
    let mut w = [0u32; 17];
    w[0] = (mac_id as u32 & 0x7f) | 1 << 7;
    w[1] |= 1 << 25 | 1 << 26;
    w[9] |= j::SET_CMC_TBL_MASK_DISRTSFB << 25 | j::SET_CMC_TBL_MASK_DISDATAFB << 26;
    w[2] |= (lowest_rate as u32 & 0xf) << 28;
    w[10] |= j::SET_CMC_TBL_MASK_RTS_RTY_LOWEST_RATE << 28 | j::SET_CMC_TBL_MASK_RTS_TXCNT_LMT_SEL << 11;
    w[11] |= j::SET_CMC_TBL_MASK_DATA_TXCNT_LMT_SEL << 6;
    w[7] |= 1 << 17;
    w[15] |= j::SET_CMC_TBL_MASK_ULDL << 17;
    w[5] |= port as u32 & 0x7;
    w[13] |= j::SET_CMC_TBL_MASK_MULTI_PORT_ID;
    for (bw, sh) in [(j::RTW89_CHANNEL_WIDTH_20, 0), (j::RTW89_CHANNEL_WIDTH_40, 2), (j::RTW89_CHANNEL_WIDTH_80, 4),
        (j::RTW89_CHANNEL_WIDTH_160, 6)]
    {
        w[7] |= (pads[bw as usize] as u32 & 3) << sh;
        w[15] |= j::SET_CMC_TBL_MASK_NOMINAL_PKT_PADDING << sh;
    }
    w[6] |= (has_he as u32) << 13;
    w[14] |= j::SET_CMC_TBL_MASK_BSR_QUEUE_SIZE_FORMAT << 13;
    words(w)
}

/// MAC / FR_EXCHG / CCTLINFO_UD_V1, done ack.
pub fn assoc_cmac_tbl_packet(mac_id: u8, port: u8, lowest_rate: u16, pads: &[u8; PPE_BW_NUM], has_he: bool, seq: u8)
    -> [u8; HEADER_BYTES + vif::CMC_TBL_LEN]
{
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_MAC_FR_EXCHG as u8, j::H2C_FUNC_MAC_CCTLINFO_UD_V1 as u8, seq, false, true),
        assoc_cmac_tbl_payload(mac_id, port, lowest_rate, pads, has_he))
}

/// rtw89_fw_h2c_general_pkt: the MAC id and the offload ids of the
/// PS-Poll, null and QoS-null templates (no probe response, no CTS).
pub fn general_pkt_payload(mac_id: u8, ps_poll: u8, null: u8, qos_null: u8) -> [u8; GENERAL_PKT_LEN] {
    [mac_id, GENERAL_PKT_ID_UND, ps_poll, null, qos_null, GENERAL_PKT_ID_UND]
}

/// MAC / FW_INFO / GENERAL_PKT, done ack.
pub fn general_pkt_packet(mac_id: u8, ids: [u8; 3], seq: u8) -> [u8; HEADER_BYTES + GENERAL_PKT_LEN] {
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_FW_INFO as u8, j::H2C_FUNC_MAC_GENERAL_PKT as u8, seq, false, true),
        general_pkt_payload(mac_id, ids[0], ids[1], ids[2]))
}

/// rtw89_fw_h2c_set_bcn_fltr_cfg: monitoring on or off, offload mode 0,
/// the beacon loss count (60, capped at 15 before BEACON_LOSS_COUNT_V1),
/// the RSSI hysteresis and threshold (mac80211's CQM values, else 4 and
/// -70 dBm; the threshold sent as dBm + 110).
pub fn bcn_fltr_payload(connect: bool, mac_id: u8, cqm_thold: i32, cqm_hyst: u32, loss_v1: bool) -> [u8; BCNFLTR_LEN] {
    let hyst = if cqm_hyst != 0 { cqm_hyst } else { j::RTW89_DEFAULT_CQM_HYST };
    let thold = if cqm_thold != 0 { cqm_thold } else { j::RTW89_DEFAULT_CQM_THOLD };
    let max_cnt = if loss_v1 { (1 << 7) - 1 } else { (1 << 4) - 1 };
    let cnt = j::RTW89_BCN_LOSS_CNT.min(max_cnt);
    (put(connect as u32, j::RTW89_H2C_BCNFLTR_W0_MON_RSSI) | put(connect as u32, j::RTW89_H2C_BCNFLTR_W0_MON_BCN)
        | put(connect as u32, j::RTW89_H2C_BCNFLTR_W0_MON_EN) | put(j::RTW89_BCN_FLTR_OFFLOAD_MODE_0, j::RTW89_H2C_BCNFLTR_W0_MODE)
        | put(cnt >> 4, j::RTW89_H2C_BCNFLTR_W0_BCN_LOSS_CNT_H3) | put(cnt & 0xf, j::RTW89_H2C_BCNFLTR_W0_BCN_LOSS_CNT_L4)
        | put(hyst, j::RTW89_H2C_BCNFLTR_W0_RSSI_HYST)
        | put(thold.wrapping_add(j::MAX_RSSI as i32) as u32, j::RTW89_H2C_BCNFLTR_W0_RSSI_THRESHOLD)
        | put(mac_id as u32, j::RTW89_H2C_BCNFLTR_W0_MAC_ID)).to_le_bytes()
}

/// MAC / FW_OFLD / CFG_BCNFLTR, done ack.
pub fn bcn_fltr_packet(connect: bool, mac_id: u8, cqm_thold: i32, cqm_hyst: u32, loss_v1: bool, seq: u8)
    -> [u8; HEADER_BYTES + BCNFLTR_LEN]
{
    h2c::packet(Header::command(h::H2C_CAT_MAC as u8, j::H2C_CL_MAC_FW_OFLD as u8, j::H2C_FUNC_CFG_BCNFLTR as u8, seq, false, true),
        bcn_fltr_payload(connect, mac_id, cqm_thold, cqm_hyst, loss_v1))
}

/// ieee80211_pspoll_get: PS-Poll with the AID (two top bits set), the
/// BSSID and our address.
pub fn pspoll_template(aid: u16, bssid: &[u8; 6], ta: &[u8; 6]) -> [u8; 16] {
    let mut f = [0u8; 16];
    f[0..2].copy_from_slice(&0x00a4u16.to_le_bytes());
    f[2..4].copy_from_slice(&(aid | 1 << 15 | 1 << 14).to_le_bytes());
    f[4..10].copy_from_slice(bssid);
    f[10..16].copy_from_slice(ta);
    f
}

/// ieee80211_nullfunc_get (not MLD): a null frame to the DS, or a QoS
/// null with TID 7 when the AP does QoS. Returns the frame and its length.
pub fn nullfunc_template(ap: &[u8; 6], me: &[u8; 6], qos: bool) -> ([u8; TEMPLATE_MAX], usize) {
    let mut f = [0u8; TEMPLATE_MAX];
    let fc: u16 = if qos { 0x01c8 } else { 0x0148 };
    f[0..2].copy_from_slice(&fc.to_le_bytes());
    f[4..10].copy_from_slice(ap);
    f[10..16].copy_from_slice(me);
    f[16..22].copy_from_slice(ap);
    if qos { f[24..26].copy_from_slice(&7u16.to_le_bytes()); (f, 26) } else { (f, 24) }
}

// ---- the port for the BSS ----

/// rtw89_mac_port_update after the function switch, for port 0 of MAC 0,
/// step `i`, with the interface's network type and the BSS's beacon
/// interval, DTIM period, colour and BSSID index.
pub fn port_update_op(i: usize, v: &Vif, b: &Bss) -> Option<(&'static str, Op)> {
    const PORT_CFG: u32 = h::R_AX_PORT_CFG_P0;
    let nt = v.net_type as u32;
    let linked = nt != h::RTW89_NET_TYPE_NO_LINK;
    let infra_or_adhoc = nt == h::RTW89_NET_TYPE_INFRA || nt == h::RTW89_NET_TYPE_AD_HOC;
    let tx_bcn = nt == h::RTW89_NET_TYPE_AP_MODE || nt == h::RTW89_NET_TYPE_AD_HOC;
    let on_off = |on: bool, reg: u32, bits: u32| if on { Op::Set(reg, bits) } else { Op::Clear(reg, bits) };
    let bcn_int = if b.beacon_int != 0 { b.beacon_int as u32 } else { BCN_INTERVAL };
    let aid = if b.nontransmitted { b.bssid_index as u32 } else { 0 };
    let win = if nt == h::RTW89_NET_TYPE_AP_MODE { 16 } else { 0 };
    Some(match i {
        0 => ("port: tx beacon report off", Op::Clear(PORT_CFG, h::B_AX_TXBCN_RPT_EN)),
        1 => ("port: rx beacon report off", Op::Clear(PORT_CFG, h::B_AX_RXBCN_RPT_EN)),
        2 => ("port: net type", Op::Field(PORT_CFG, h::B_AX_NET_TYPE_MASK, put(nt, h::B_AX_NET_TYPE_MASK))),
        3 => ("port: beacon protection", on_off(linked, PORT_CFG, h::B_AX_TBTT_PROHIB_EN | h::B_AX_BRK_SETUP)),
        4 => ("port: bssid filter", on_off(infra_or_adhoc, PORT_CFG, h::B_AX_RX_BSSID_FIT_EN)),
        5 => ("port: tsf update", on_off(infra_or_adhoc, PORT_CFG, h::B_AX_TSF_UDT_EN)),
        6 => ("port: beacon tx", on_off(tx_bcn, PORT_CFG, h::B_AX_BCNTX_EN)),
        7 => ("port: beacon interval", Op::Field(h::R_AX_BCN_SPACE_CFG_P0, h::B_AX_BCN_SPACE_MASK, put(bcn_int, h::B_AX_BCN_SPACE_MASK))),
        8 => ("port: hiq window", Op::Write8(h::R_AX_P0MB_HGQ_WINDOW_CFG_0, win)),
        9 => ("port: hiq dtim update", Op::Set8(h::R_AX_MD_TSFT_STMP_CTL, (h::B_AX_UPD_HGQMD | h::B_AX_UPD_TIMIE) as u8)),
        10 => ("port: dtim period", Op::Field16(h::R_AX_DTIM_CTRL_P0, h::B_AX_DTIM_NUM_MASK as u16,
            put(b.dtim_period as u32, h::B_AX_DTIM_NUM_MASK) as u16)),
        11 => ("port: hiq drop off", Op::Clear(h::R_AX_MBSSID_DROP_0, put(1, h::B_AX_PORT_DROP_4_0_MASK) | 1)),
        12 => ("port: beacon setup time", Op::Field(h::R_AX_TBTT_PROHIB_P0, h::B_AX_TBTT_SETUP_MASK, put(BCN_SETUP_DEF, h::B_AX_TBTT_SETUP_MASK))),
        13 => ("port: beacon hold time", Op::Field(h::R_AX_TBTT_PROHIB_P0, h::B_AX_TBTT_HOLD_MASK, put(BCN_HOLD_DEF, h::B_AX_TBTT_HOLD_MASK))),
        14 => ("port: beacon mask area", Op::Field(h::R_AX_BCN_AREA_P0, h::B_AX_BCN_MSK_AREA_MASK, put(BCN_MASK_DEF, h::B_AX_BCN_MSK_AREA_MASK))),
        15 => ("port: tbtt early", Op::Field16(h::R_AX_TBTTERLYINT_CFG_P0, h::B_AX_TBTTERLY_MASK as u16,
            put(TBTT_ERLY_DEF as u32, h::B_AX_TBTTERLY_MASK) as u16)),
        16 => ("port: tbtt aggregation", Op::Field16(h::R_AX_TBTT_AGG_P0, h::B_AX_TBTT_AGG_NUM_MASK as u16,
            put(TBTT_AGG_DEF as u32, h::B_AX_TBTT_AGG_NUM_MASK) as u16)),
        17 => ("port: bss color", Op::Field(h::R_AX_PTCL_BSS_COLOR_0, h::B_AX_BSS_COLOB_AX_PORT_0_MASK,
            put(b.bss_color as u32, h::B_AX_BSS_COLOB_AX_PORT_0_MASK))),
        18 => ("port: mbssid off", Op::Clear(h::R_AX_MBSSID_CTRL, h::B_AX_P0MB_ALL_MASK)),
        19 => ("port: function on", Op::Set(PORT_CFG, h::B_AX_PORT_FUNC_EN)),
        20 => ("port: settle", Op::Sleep(BCN_ERLY_SET_DLY)),
        21 => ("port: beacon early", Op::Field(h::R_AX_BCNERLYINT_CFG_P0, h::B_AX_BCNERLY_MASK, put(BCN_ERLY_DEF, h::B_AX_BCNERLY_MASK))),
        22 => ("port: beacon aid", Op::Field(h::R_AX_BCN_PSR_RPT_P0, h::B_AX_BCAID_P0_MASK, put(aid, h::B_AX_BCAID_P0_MASK))),
        _ => return None,
    })
}

/// The register operations `port_update_op` uses (no waits; sleeps are
/// the caller's).
fn apply(m: &mut impl Mmio, op: Op) {
    match op {
        Op::Set(r, b) => { let v = m.read32(r); m.write32(r, v | b); }
        Op::Clear(r, b) => { let v = m.read32(r); m.write32(r, v & !b); }
        Op::Field(r, mask, val) => { let v = m.read32(r); m.write32(r, (v & !mask) | (val & mask)); }
        Op::Write(r, val) => m.write32(r, val),
        Op::Write8(r, val) => m.write8(r, val),
        Op::Set8(r, b) => { let v = m.read8(r); m.write8(r, v | b); }
        Op::Field16(r, mask, val) => { let v = m.read16(r); m.write16(r, (v & !mask) | (val & mask)); }
        _ => {}
    }
}

// ---- the stepper ----

/// The chip-side steps of the operations, in Linux's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    /// `rtw89_chip_rfk_channel` (`Step::RfkChannel`).
    RfkChannel,
    /// rtw89_btc_ntfy_role_info (`Step::Btc`).
    Btc(RoleState),
    DigSuspend,
    DigResume,
    /// rtw89_vif_type_mapping(assoc).
    TypeMapping(bool),
    /// `rtwdev->total_sta_assoc` up / down.
    Count(bool),
    AssocCmacTbl,
    JoinInfo(bool),
    /// rtw89_phy_ra_assoc (the RA command with "update all").
    RaAssoc,
    /// `rtwsta_link->er_cap = rtw89_sta_link_can_er(...)`, after the RA
    /// command (so the first one has ER off).
    ErCap,
    /// rtw89_phy_ra_update_sta_link with `Join::ra_changed`.
    RaUpdate,
    AddrCam,
    /// Template 0 PS-Poll, 1 null, 2 QoS null (`rtw89_fw_h2c_add_general_pkt`).
    PktAdd(u8),
    GeneralPkt,
    BcnFltr(bool),
    /// rtw89_fw_release_general_pkt_list_vif(notify_fw).
    PktRelease,
    PortFuncSw,
    PortUpdate,
    /// The key's security CAM command (second half when true).
    SecCam(bool),
    /// __rtw89_cam_attach_sec_cam: the address CAM slot.
    Attach,
    Dctl,
    /// ____rtw89_conf_tx_edca for AC `n` (mac80211's numbering).
    Edca(u8),
    /// ____rtw89_conf_tx_mu_edca for AC `n`.
    MuEdca(u8),
    /// The BA CAM command of the pending `Ampdu` RX call.
    BaCam,
    /// rtw89_phy_ra_recalc_agg_limit after the pending `Ampdu` TX call.
    AggLimit,
}

use Action as A;
const BSSID: &[Action] = &[A::AddrCam];
const STA_ADD: &[Action] = &[A::Btc(RoleState::ConnStart), A::RfkChannel, A::DigSuspend];
const STA_ASSOC: &[Action] = &[A::TypeMapping(true), A::AssocCmacTbl, A::JoinInfo(false), A::AddrCam, A::RaAssoc, A::ErCap,
    A::Btc(RoleState::ConnEnd), A::PktAdd(0), A::PktAdd(1),
    A::PktAdd(2), A::GeneralPkt, A::BcnFltr(true), A::DigResume, A::Count(true), A::PortFuncSw, A::PortUpdate];
const STA_DISASSOC: &[Action] = &[A::BcnFltr(false), A::Count(false)];
const STA_REMOVE: &[Action] = &[A::Btc(RoleState::DisConn)];
const STA_DISCONNECT: &[Action] = &[A::TypeMapping(false), A::PktRelease, A::AssocCmacTbl, A::JoinInfo(true), A::AddrCam];
const KEY_ADD: &[Action] = &[A::SecCam(false), A::SecCam(true), A::Attach, A::Dctl, A::AddrCam];
const KEY_DEL: &[Action] = &[A::Dctl, A::AddrCam];
const RA_UPDATE: &[Action] = &[A::RaUpdate];
/// mac80211 calls `conf_tx` for AC 0..3 in turn (`ieee80211_mgd_set_link_qos_params`,
/// `ieee80211_set_wmm_default`, BSS_CHANGED_ERP_SLOT's `rtw89_conf_tx`).
const CONF_TX: &[Action] = &[A::Edca(0), A::MuEdca(0), A::Edca(1), A::MuEdca(1), A::Edca(2), A::MuEdca(2), A::Edca(3), A::MuEdca(3)];
const AMPDU_RX: &[Action] = &[A::BaCam];
const AMPDU_TX: &[Action] = &[A::AggLimit];

/// An operation, as mac80211 calls the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    BssidChanged,
    StaAdd,
    StaAssoc,
    StaDisassoc,
    StaDisconnect,
    StaRemove,
    KeyAdd,
    KeyDel,
    /// mac80211's `sta_rc_update`, or the track work's `rtw89_phy_ra_update`.
    RaUpdate,
    /// `conf_tx` for the four ACs.
    ConfTx,
    /// `ampdu_action`.
    Ampdu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// An operation is still running.
    Busy,
    /// Only port 0 / MAC 0 is implemented, and `sta_*` need `sta_add` first.
    Unsupported,
    Key(KeyError),
    /// A host command could not be sent (the ring stayed full).
    Link(LinkError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Call again after this long (or when RX has something).
    More { wait_us: u32 },
    /// Run `rtw89_chip_rfk_channel` for the current channel (the RX DCK /
    /// IQK / TSSI / DPK of `channel::SetChannel` with `calibrate`), then
    /// call `Join::rfk_done` and go on.
    RfkChannel,
    /// A coex role notification for this station: hand it to
    /// `coex::Coex::role_info` with the link's channel, drain that, then
    /// call `Join::btc_done`.
    Btc(crate::coex::Notice),
    Done(Outcome),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    /// The key got its security CAM entries but no address CAM slot
    /// (rtw89_cam_get_addr_cam_key_idx failed): the entries are given back
    /// and mac80211 is told the key failed.
    KeyNoSlot,
}

/// A key being added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingKey {
    idx: u8,
    hw_type: u8,
    ext: bool,
    keyidx: u8,
    pairwise: bool,
    key: [u8; MAX_KEY_LEN],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wait {
    id: u8,
    op: u8,
    deadline: u64,
    result: Option<Result<(), CmdFail>>,
}

/// Summary for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub h2c_sent: u32,
    pub templates: u32,
    pub template_retries: u32,
    /// Templates given up on (their id stays GENERAL_PKT_ID_UND).
    pub template_failures: u32,
    /// Template deletes whose wait failed (the id stays in use, as in Linux).
    pub del_failures: u32,
    /// Beacon filter commands not sent (no BEACON_FILTER feature, or not
    /// "infrastructure"), as Linux returns -EINVAL.
    pub bcn_fltr_skipped: u32,
    pub last_failure: Option<(&'static str, CmdFail)>,
}

/// One station interface's join state and the operation running on it.
pub struct Join {
    pub vif: Vif,
    pub bss: Bss,
    pub sta: Option<StaInfo>,
    /// The band of the channel (`rtw89_chan_get(...)->band_type`).
    pub band: Band,
    /// `hal->tx_nss`.
    pub tx_nss: u8,
    pub fw: FwFeatures,
    /// Shared with the scan: DIG state, offload ids, "a station is associated".
    pub chip: ChipState,
    pub cam: AddrCamSec,
    pub sec: SecCam,
    /// `rtwdev->total_sta_assoc`.
    pub total_sta_assoc: u8,
    /// The offload ids named to the firmware (PS-Poll, null, QoS null).
    pub general: [u8; 3],
    /// The channel's width (`chan->band_width`, RTW89_CHANNEL_WIDTH_*);
    /// the caller keeps it current. 20 MHz until set.
    pub chan_width: u8,
    /// `rtwsta_link->avg_rssi`: reset at `sta_add`, fed by the caller with
    /// the PPDU status of frames for us from the AP (`Join::rx_rssi`).
    pub avg_rssi: ra::Ewma16,
    /// `rtwsta_link->er_cap`.
    pub er_cap: bool,
    /// `rtwsta_link->ra`: the last RA info sent, and whether it carried
    /// the CSI fields.
    pub ra: RaInfo,
    pub ra_csi: bool,
    /// `rtwsta_link->ra_report`: the last RA report for the AP's MAC id.
    pub ra_report: Option<RaReport>,
    /// `bb->path_diff.link_mode`: 2 HE, 1 VHT, 0 otherwise.
    pub link_mode: u8,
    /// The change flags of the pending `RaUpdate`.
    ra_changed: u32,
    /// `rtwvif_link->tx_params[ac]` and `bss_conf->use_short_slot`.
    pub tx_params: [TxQueueParams; NUM_ACS],
    pub use_short_slot: bool,
    /// The station's static BA CAM entries (`cam_info->ba_cam_map`).
    pub ba_cam: BaCam,
    /// `rtwsta->ampdu_map` and `ampdu_params[tid].agg_num`.
    pub ampdu_map: u16,
    pub agg_num: [u16; NUM_TIDS],
    /// The pending `Ampdu` call.
    ampdu: Option<Ampdu>,
    /// The BA CAM command taken an entry for, until it is sent.
    pending_ba: Option<[u8; crate::h2c::BA_CAM_LEN]>,
    /// `general_pkt_list`.
    list: [u8; 3],
    list_len: usize,
    op: Option<Operation>,
    prog: &'static [Action],
    pc: usize,
    /// Whether the commands name the station (`rtwsta_link` non-NULL).
    with_sta: bool,
    key: Option<PendingKey>,
    // Sub-steps of the current action.
    i: usize,
    pkt: Option<u8>,
    attempt: u8,
    deleting: bool,
    sleep_until: Option<u64>,
    rfk_pending: bool,
    btc_pending: bool,
    wait: Option<Wait>,
    outcome: Outcome,
    pub report: Report,
}

const SEND_BUF: usize = FWCMD_BUF_BYTES as usize - FWCMD_DESC_BYTES;

impl Join {
    /// On the interface `vif::AddInterface` added; `chip` as the start or
    /// the last scan left it.
    pub fn new(vif: Vif, band: Band, tx_nss: u8, fw: FwFeatures, chip: ChipState) -> Result<Self, Error> {
        if vif.port != 0 || vif.mac_idx != 0 { return Err(Error::Unsupported); }
        Ok(Self { vif, bss: Bss::default(), sta: None, band, tx_nss, fw, chip, cam: AddrCamSec::new(), sec: SecCam::default(),
            total_sta_assoc: 0, general: [GENERAL_PKT_ID_UND; 3], chan_width: j::RTW89_CHANNEL_WIDTH_20 as u8,
            avg_rssi: ra::Ewma16::default(), er_cap: false, ra: RaInfo::default(), ra_csi: false, ra_report: None, link_mode: 0,
            ra_changed: 0, tx_params: [TxQueueParams::default(); NUM_ACS], use_short_slot: false, ba_cam: BaCam::default(),
            ampdu_map: 0, agg_num: [0; NUM_TIDS], ampdu: None, pending_ba: None, list: [0; 3], list_len: 0, op: None, prog: &[], pc: 0,
            with_sta: false, key: None, i: 0, pkt: None, attempt: 0, deleting: false, sleep_until: None, rfk_pending: false, btc_pending: false,
            wait: None, outcome: Outcome::Ok, report: Report::default() })
    }

    pub fn busy(&self) -> bool { self.op.is_some() }
    pub fn operation(&self) -> Option<Operation> { self.op }
    /// The offload ids still listed for the interface.
    pub fn general_pkt_list(&self) -> &[u8] { &self.list[..self.list_len] }

    fn begin(&mut self, op: Operation, prog: &'static [Action], with_sta: bool) -> Result<(), Error> {
        if self.op.is_some() { return Err(Error::Busy); }
        self.op = Some(op);
        self.prog = prog;
        self.pc = 0;
        self.with_sta = with_sta;
        self.outcome = Outcome::Ok;
        self.reset_sub();
        Ok(())
    }

    fn reset_sub(&mut self) {
        self.i = 0;
        self.pkt = None;
        self.attempt = 0;
        self.deleting = false;
        self.sleep_until = None;
        self.wait = None;
    }

    /// `bss_conf` / `vif->cfg` as mac80211 has them now (no command).
    pub fn set_bss(&mut self, bss: Bss) { self.bss = bss; }

    /// BSS_CHANGED_BSSID: `bss.bssid` into the BSSID CAM entry, then the
    /// address CAM command for the interface alone.
    pub fn bssid_changed(&mut self, bssid: [u8; 6]) -> Result<(), Error> {
        self.begin(Operation::BssidChanged, BSSID, false)?;
        self.bss.bssid = bssid;
        self.vif.bssid = bssid;
        Ok(())
    }

    /// Station NOTEXIST -> NONE for the AP.
    pub fn sta_add(&mut self, sta: StaInfo) -> Result<(), Error> {
        self.begin(Operation::StaAdd, STA_ADD, true)?;
        self.sta = Some(sta);
        self.avg_rssi = ra::Ewma16::default();
        self.er_cap = false;
        self.ra = RaInfo::default();
        self.ra_report = None;
        Ok(())
    }

    /// BSS_CHANGED_ASSOC with `vif->cfg.assoc` set.
    pub fn sta_assoc(&mut self) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        self.begin(Operation::StaAssoc, STA_ASSOC, true)
    }

    /// Station ASSOC -> AUTH.
    pub fn sta_disassoc(&mut self) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        self.begin(Operation::StaDisassoc, STA_DISASSOC, true)
    }

    /// Station AUTH -> NONE.
    pub fn sta_disconnect(&mut self) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        self.begin(Operation::StaDisconnect, STA_DISCONNECT, true)
    }

    /// Station NONE -> NOTEXIST: in station mode only the coex notice
    /// (rtw89_core_sta_link_remove).
    pub fn sta_remove(&mut self) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        self.begin(Operation::StaRemove, STA_REMOVE, true)?;
        self.sta = None;
        Ok(())
    }

    /// SET_KEY (`rtw89_cam_sec_key_add`): checks the cipher and length and
    /// takes the security CAM entries now; the commands follow in
    /// `advance`. Returns `key->hw_key_idx` (the TX path's `TxKey`).
    /// `pairwise`: IEEE80211_KEY_FLAG_PAIRWISE, which in station mode is
    /// also when mac80211 names the AP as the key's station.
    pub fn key_add(&mut self, cipher: Cipher, keyidx: u8, pairwise: bool, key: &[u8]) -> Result<u8, Error> {
        if self.op.is_some() { return Err(Error::Busy); }
        let (hw_type, ext) = hw_key_type(cipher).map_err(Error::Key)?;
        if key.len() > MAX_KEY_LEN { return Err(Error::Key(KeyError::Length(key.len()))); }
        let idx = self.sec.alloc(ext).ok_or(Error::Key(KeyError::NoSecCam))?;
        let mut k = [0u8; MAX_KEY_LEN];
        k[..key.len()].copy_from_slice(key);
        self.begin(Operation::KeyAdd, KEY_ADD, pairwise)?;
        self.key = Some(PendingKey { idx, hw_type, ext, keyidx, pairwise, key: k });
        Ok(idx)
    }

    /// DISABLE_KEY (`rtw89_cam_sec_key_del`): the slots that use the key
    /// are cleared, the DMAC table and address CAM sent, the entries given
    /// back. The caller flushes its TX first (`tx::Tx::pending`).
    pub fn key_del(&mut self, hw_key_idx: u8, pairwise: bool) -> Result<(), Error> {
        if self.op.is_some() { return Err(Error::Busy); }
        if !self.sec.is_key(hw_key_idx as usize) { return Err(Error::Key(KeyError::NotFound(hw_key_idx))); }
        self.begin(Operation::KeyDel, KEY_DEL, pairwise)?;
        for i in 0..SLOTS {
            if self.cam.map & (1 << i) != 0 && self.cam.ent[i] == hw_key_idx { self.cam.map &= !(1 << i); }
        }
        self.sec.free(hw_key_idx);
        Ok(())
    }

    /// `sta_rc_update` (`rtw89_phy_ra_update_sta_link`): the RA command
    /// again, from the AP's capabilities as they are now (`update_sta`
    /// first), with mac80211's change flags (`ra::RC_*`). The track work's
    /// `rtw89_phy_ra_update` is this with `ra::RC_SUPP_RATES_CHANGED`.
    pub fn ra_update(&mut self, changed: u32) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        self.begin(Operation::RaUpdate, RA_UPDATE, true)?;
        self.ra_changed = changed;
        Ok(())
    }

    /// `conf_tx` for AC 0..3 with these parameters (mac80211's AC numbers)
    /// and `bss_conf->use_short_slot` as it is now.
    pub fn conf_tx(&mut self, params: [TxQueueParams; NUM_ACS], use_short_slot: bool) -> Result<(), Error> {
        self.begin(Operation::ConfTx, CONF_TX, false)?;
        self.tx_params = params;
        self.use_short_slot = use_short_slot;
        Ok(())
    }

    /// `ampdu_action` for the AP.
    pub fn ampdu_action(&mut self, a: Ampdu) -> Result<(), Error> {
        if self.sta.is_none() { return Err(Error::Unsupported); }
        let prog = match a { Ampdu::RxStart { .. } | Ampdu::RxStop { .. } => AMPDU_RX, _ => AMPDU_TX };
        self.begin(Operation::Ampdu, prog, true)?;
        match a {
            Ampdu::TxOperational { tid, buf_size } if (tid as usize) < NUM_TIDS => {
                self.agg_num[tid as usize] = buf_size;
                self.ampdu_map |= 1 << tid;
            }
            Ampdu::TxStop { tid } if (tid as usize) < NUM_TIDS => self.ampdu_map &= !(1 << tid),
            _ => {}
        }
        self.ampdu = Some(a);
        Ok(())
    }

    /// IEEE80211_TX_CTL_AMPDU for a frame of `tid`: the session's
    /// `agg_num` when one is operational.
    pub fn tx_ampdu(&self, tid: u8) -> Option<u16> {
        ((tid as usize) < NUM_TIDS && self.ampdu_map & (1 << tid) != 0).then(|| self.agg_num[tid as usize])
    }

    /// The AP's capabilities changed (mac80211 updated `link_sta`).
    pub fn update_sta(&mut self, sta: StaInfo) { if self.sta.is_some() { self.sta = Some(sta); } }

    /// One PPDU status for us from the AP (`rtw89_core_rx_process_phy_ppdu_iter`:
    /// the descriptor's MAC id is the AP's and A1 matched): its average RSSI
    /// into `avg_rssi`.
    pub fn rx_rssi(&mut self, mac_id: u8, to_self: bool, rssi_avg: u8) {
        if self.sta.is_some() && mac_id == self.vif.mac_id && to_self { self.avg_rssi.add(rssi_avg); }
    }

    fn ra_ctx(&self) -> ra::Ctx {
        ra::Ctx { band: self.band, chan_width: self.chan_width, tx_nss: self.tx_nss, macid: self.vif.mac_id, er_cap: self.er_cap,
            rssi: self.avg_rssi.read(), phy_idx: self.vif.phy_idx }
    }

    /// The caller ran the channel calibrations of `Step::RfkChannel`.
    pub fn rfk_done(&mut self) { self.rfk_pending = false; }

    /// The caller ran the coex notification of `Step::Btc`.
    pub fn btc_done(&mut self) { self.btc_pending = false; }

    fn peer(&self) -> CamPeer {
        let tma = match (self.with_sta, self.sta) { (true, Some(s)) => s.addr, _ => self.vif.bssid };
        CamPeer { tma, mac_id: self.vif.mac_id, aid: self.bss.aid, sec: self.cam, nontransmitted: self.bss.nontransmitted }
    }

    fn send(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, link: &mut Link, now: u64, p: &[u8]) -> Result<bool, Error> {
        let ok = link.send(m, dma, now, p).map_err(Error::Link)?;
        if ok { self.report.h2c_sent += 1; }
        Ok(ok)
    }

    fn arm(&mut self, id: u8, op: u8, now: u64) {
        self.wait = Some(Wait { id, op, deadline: now + WAIT_COND_TIMEOUT_US, result: None });
    }

    fn waited(&mut self, now: u64, name: &'static str) -> Option<Result<(), CmdFail>> {
        let w = self.wait?;
        let r = match w.result {
            Some(r) => r,
            None if now >= w.deadline => Err(CmdFail::Timeout),
            None => return None,
        };
        self.wait = None;
        if let Err(e) = r { self.report.last_failure = Some((name, e)); }
        Some(r)
    }

    fn on_rx(&mut self, rx: &Rx<'_>) {
        if let Rx::C2h(crate::c2h::Event::Other(hdr, body)) = rx {
            if ra::is_report(hdr) && self.sta.is_some() {
                if let Some(rep) = ra::parse_report(body) {
                    if rep.macid == self.vif.mac_id as u16 { self.ra_report = Some(rep); }
                }
            }
        }
        if let Rx::C2h(ev) = rx {
            if let Some(Ofld::PktOfld(r)) = scan::parse_ofld(ev) {
                if let Some(w) = self.wait.as_mut() {
                    if w.id == r.id && w.op == r.op && w.result.is_none() {
                        w.result = Some(if r.len == 0 { Err(CmdFail::Rejected) } else { Ok(()) });
                    }
                }
            }
        }
    }

    fn next(&mut self) { self.pc += 1; self.reset_sub(); }

    /// Runs until the next wait. Reads RXQ itself (`buf` as for
    /// `Link::poll_rx`) and hands everything received to `on`.
    pub fn advance(&mut self, m: &mut impl Mmio, dma: &mut impl Dma, link: &mut Link, buf: &mut [u8], now: u64,
        mut on: impl FnMut(Rx<'_>)) -> Result<Step, Error>
    {
        link.poll_rx(m, dma, buf, RX_BUDGET, |rx| { self.on_rx(&rx); on(rx); });
        if self.op.is_none() { return Ok(Step::Done(self.outcome)); }
        let mut out = [0u8; SEND_BUF];
        macro_rules! send {
            ($p:expr) => {{
                let p = $p;
                if !self.send(m, dma, link, now, &p[..])? { return Ok(Step::More { wait_us: RING_POLL_US }); }
            }};
        }
        while let Some(&action) = self.prog.get(self.pc) {
            match action {
                A::Btc(st) => {
                    if self.i == 0 { self.i = 1; self.btc_pending = true; return Ok(Step::Btc(crate::coex::Notice::Role(st))); }
                    if self.btc_pending { return Ok(Step::Btc(crate::coex::Notice::Role(st))); }
                }
                A::RfkChannel => {
                    if self.i == 0 { self.i = 1; self.rfk_pending = true; return Ok(Step::RfkChannel); }
                    if self.rfk_pending { return Ok(Step::RfkChannel); }
                }
                A::DigSuspend => self.chip.dig_ctrl(m, true, false),
                A::DigResume => self.chip.dig_ctrl(m, false, false),
                A::TypeMapping(assoc) => {
                    self.vif.net_type = if assoc { h::RTW89_NET_TYPE_INFRA } else { h::RTW89_NET_TYPE_NO_LINK } as u8;
                    self.vif.trigger = assoc && self.bss.he_support;
                    self.vif.self_role = vif::SELF_ROLE_CLIENT;
                    self.cam.sec_ent_mode = j::RTW89_ADDR_CAM_SEC_NORMAL as u8;
                }
                A::Count(up) => {
                    self.total_sta_assoc = if up { self.total_sta_assoc.saturating_add(1) } else { self.total_sta_assoc.saturating_sub(1) };
                    self.chip.sta_assoc = self.total_sta_assoc > 0;
                }
                A::AssocCmacTbl => {
                    let sta = self.sta.unwrap_or(StaInfo::new([0; 6]));
                    let pads = if sta.has_he {
                        he_pkt_padding(&sta.he_phy_cap, &sta.ppe_thres, sta.rx_nss.min(self.tx_nss).saturating_sub(1))
                    } else {
                        [0; PPE_BW_NUM]
                    };
                    let lowest = tx::lowest_rate(self.band, false);
                    send!(assoc_cmac_tbl_packet(self.vif.mac_id, self.vif.port, lowest, &pads, sta.has_he, link.seq));
                }
                A::JoinInfo(dis_conn) => send!(vif::join_info_packet(&self.vif, dis_conn, link.seq)),
                A::RaAssoc => {
                    let peer = self.sta.expect("station").peer();
                    let csi = peer.has_beamformer_cap();
                    let info = ra::sta_update(&peer, &self.ra_ctx(), csi).assoc(self.avg_rssi.read());
                    send!(ra::packet(&info, csi, link.seq));
                    self.ra = info;
                    self.ra_csi = csi;
                }
                A::ErCap => {
                    let s = self.sta.expect("station");
                    self.er_cap = s.peer().can_er(self.bss.he_support, self.bss.he_er_su_disable);
                    self.link_mode = if s.has_he { 2 } else if s.vht.is_some() { 1 } else { 0 };
                }
                A::RaUpdate => {
                    let peer = self.sta.expect("station").peer();
                    let info = ra::sta_update(&peer, &self.ra_ctx(), false).update(self.ra_changed);
                    send!(ra::packet(&info, false, link.seq));
                    self.ra = info;
                    self.ra_csi = false;
                }
                A::AddrCam => {
                    self.vif.bss_color = self.bss.bss_color;
                    let p = self.peer();
                    send!(addr_cam_packet(&self.vif, &p, link.seq));
                }
                A::PktAdd(k) => {
                    if self.i == 0 { self.general[k as usize] = GENERAL_PKT_ID_UND; self.i = 1; }
                    match (self.pkt, self.deleting, self.wait.is_some()) {
                        (None, _, _) => match self.chip.acquire_id() {
                            Some(id) => { self.pkt = Some(id); continue; }
                            // -ENOSPC: the id stays undefined.
                            None => { self.report.template_failures += 1; }
                        },
                        (Some(id), false, false) => {
                            let mut tmpl = [0u8; TEMPLATE_MAX];
                            let n = self.template(k, &mut tmpl);
                            let len = scan::pkt_offload_add_packet(id, &tmpl[..n], link.seq, &mut out).expect("templates are short");
                            if !self.send(m, dma, link, now, &out[..len])? { return Ok(Step::More { wait_us: RING_POLL_US }); }
                            self.arm(id, PKT_OFLD_OP_ADD, now);
                            continue;
                        }
                        (Some(id), false, true) => match self.waited(now, "add general pkt") {
                            None => return Ok(Step::More { wait_us: POLL_US }),
                            Some(Ok(())) => {
                                self.list[self.list_len] = id;
                                self.list_len += 1;
                                self.general[k as usize] = id;
                                self.report.templates += 1;
                            }
                            Some(Err(_)) => { self.deleting = true; continue; }
                        },
                        (Some(id), true, false) => {
                            send!(scan::pkt_offload_del_packet(id, link.seq));
                            self.arm(id, PKT_OFLD_OP_DEL, now);
                            continue;
                        }
                        (Some(id), true, true) => match self.waited(now, "del general pkt") {
                            None => return Ok(Step::More { wait_us: POLL_US }),
                            Some(_) => {
                                self.chip.release_id(id);
                                self.pkt = None;
                                self.deleting = false;
                                if self.attempt == 0 {
                                    self.attempt = 1;
                                    self.report.template_retries += 1;
                                    continue;
                                }
                                self.report.template_failures += 1;
                            }
                        },
                    }
                }
                A::GeneralPkt => send!(general_pkt_packet(self.vif.mac_id, self.general, link.seq)),
                A::BcnFltr(connect) => {
                    if self.fw.beacon_filter && self.vif.net_type as u32 == j::RTW89_NET_TYPE_INFRA {
                        send!(bcn_fltr_packet(connect, self.vif.mac_id, self.bss.cqm_rssi_thold, self.bss.cqm_rssi_hyst,
                            self.fw.beacon_loss_count_v1, link.seq));
                    } else {
                        self.report.bcn_fltr_skipped += 1;
                    }
                }
                A::PktRelease => {
                    if self.i < self.list_len {
                        let id = self.list[self.i];
                        if self.wait.is_none() {
                            send!(scan::pkt_offload_del_packet(id, link.seq));
                            self.arm(id, PKT_OFLD_OP_DEL, now);
                        }
                        match self.waited(now, "del general pkt") {
                            None => return Ok(Step::More { wait_us: POLL_US }),
                            Some(Ok(())) => self.chip.release_id(id),
                            Some(Err(_)) => self.report.del_failures += 1,
                        }
                        self.i += 1;
                        continue;
                    }
                    self.list_len = 0;
                    self.general = [GENERAL_PKT_ID_UND; 3];
                }
                A::PortFuncSw => {
                    // rtw89_mac_port_cfg_func_sw: only for a running port.
                    if self.i == 0 {
                        if m.read32(h::R_AX_PORT_CFG_P0) & h::B_AX_PORT_FUNC_EN == 0 { self.next(); continue; }
                        self.i = 1;
                        self.sleep_until = Some(now + (self.bss.beacon_int as u64 + 1) * 1000);
                    }
                    if let Some(t) = self.sleep_until { if now < t { return Ok(Step::More { wait_us: (t - now) as u32 }); } }
                    apply(m, Op::Clear(h::R_AX_PORT_CFG_P0, h::B_AX_PORT_FUNC_EN | h::B_AX_BRK_SETUP));
                    apply(m, Op::Set(h::R_AX_PORT_CFG_P0, h::B_AX_TSFTR_RST));
                    apply(m, Op::Write(h::R_AX_BCN_CNT_TMR_P0, 0));
                }
                A::PortUpdate => {
                    while let Some((_, o)) = port_update_op(self.i, &self.vif, &self.bss) {
                        if let Op::Sleep(us) = o {
                            let t = *self.sleep_until.get_or_insert(now + us as u64);
                            if now < t { return Ok(Step::More { wait_us: (t - now) as u32 }); }
                            self.sleep_until = None;
                        } else {
                            apply(m, o);
                        }
                        self.i += 1;
                    }
                }
                A::SecCam(second) => {
                    let k = self.key.expect("key op");
                    if !second || k.ext { send!(sec_cam_packet(k.idx, k.hw_type, second, &k.key, link.seq)); }
                }
                A::Attach => {
                    let k = self.key.expect("key op");
                    if matches!(k.hw_type as u32, t::RTW89_SEC_KEY_TYPE_WEP40 | t::RTW89_SEC_KEY_TYPE_WEP104) {
                        self.cam.sec_ent_mode = j::RTW89_ADDR_CAM_SEC_ALL_UNI as u8;
                    }
                    match self.cam.slot_for(k.hw_type, k.pairwise) {
                        Some(slot) => {
                            self.cam.keyid[slot] = k.keyidx;
                            self.cam.ent[slot] = k.idx;
                            self.cam.map |= 1 << slot;
                        }
                        None => {
                            // err_release_cam: the entries go back, nothing more is sent.
                            self.sec.free(k.idx);
                            self.outcome = Outcome::KeyNoSlot;
                            self.pc = self.prog.len();
                            break;
                        }
                    }
                }
                A::Dctl => send!(dctl_sec_cam_packet(self.vif.mac_id, &self.cam, link.seq)),
                A::Edca(ac) => {
                    let p = self.tx_params[ac as usize];
                    let param = qos::edca_param(&p, self.use_short_slot, self.band == Band::G2);
                    send!(qos::edca_packet(self.vif.mac_idx, qos::AC_TO_FW_IDX[ac as usize], param, link.seq));
                }
                A::MuEdca(ac) => {
                    if let Some(op) = qos::mu_edca_write(ac as usize, &self.tx_params[ac as usize], self.use_short_slot, self.band == Band::G2) {
                        apply(m, op);
                        qos::muedca_ctrl_on(m);
                    }
                }
                A::BaCam => {
                    // Without a static entry the hardware makes a dynamic one: no command.
                    let mac_id = self.vif.mac_id;
                    let p = match self.ampdu {
                        Some(Ampdu::RxStart { tid, ssn, buf_size }) if self.i == 0 => self.ba_cam.acquire(tid)
                            .map(|e| qos::ba_cam_payload(mac_id, e, true, tid, ssn, buf_size, self.vif.mac_idx)),
                        Some(Ampdu::RxStop { tid }) if self.i == 0 => self.ba_cam.release(tid)
                            .map(|e| qos::ba_cam_payload(mac_id, e, false, tid, 0, 0, self.vif.mac_idx)),
                        _ => None,
                    };
                    if let Some(p) = p {
                        self.pending_ba = Some(p);
                        self.i = 1;
                    }
                    if let Some(p) = self.pending_ba { send!(qos::ba_cam_packet(p, link.seq)); }
                    self.pending_ba = None;
                }
                A::AggLimit => apply(m, qos::agg_limit_write(self.ampdu_map, &self.agg_num)),
            }
            self.next();
        }
        self.op = None;
        self.key = None;
        self.ampdu = None;
        Ok(Step::Done(self.outcome))
    }

    /// Template `k` (0 PS-Poll, 1 null, 2 QoS null) into `out`; its length.
    fn template(&self, k: u8, out: &mut [u8; TEMPLATE_MAX]) -> usize {
        let ap = self.sta.map(|s| s.addr).unwrap_or(self.vif.bssid);
        match k {
            0 => { out[..16].copy_from_slice(&pspoll_template(self.bss.aid, &self.vif.bssid, &self.vif.mac_addr)); 16 }
            _ => {
                let qos = k == 2 && self.sta.map(|s| s.wme).unwrap_or(false);
                let (f, n) = nullfunc_template(&ap, &self.vif.mac_addr, qos);
                out[..n].copy_from_slice(&f[..n]);
                n
            }
        }
    }
}
