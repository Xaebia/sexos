// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Scan, association, and data-path seam for MT7921/MT7922 (`connac2`) and
//! MT7925 (`connac3`).
//!
//! Covers the chip-facing command builders (`MCU_UNI_CMD_SCAN_REQ`,
//! `MCU_UNI_CMD_BSS_INFO_UPDATE`, `MCU_UNI_CMD_STA_REC_UPDATE`), hardware
//! TX/RX descriptor framing (`MT_TXD` 802.11/802.3 and `MT_RXD` normal packet
//! decode), and a bounded station lifecycle state machine (`StationSeam`)
//! ready to plug into `sexnet` once an MT792x card is leased.

use crate::devices::Family;
use crate::mcu::{
    header as mcu_header, HW_TXD_BYTES, MCU_PKT_ID, PKT_TYPE_RX_EVENT, PKT_TYPE_TXRX_NOTIFY,
    RXD0_LENGTH, RXD0_PKT_TYPE_SHIFT, TXD0_PKT_FMT_SHIFT, TXD0_Q_IDX_SHIFT, TXD0_TX_BYTES,
    TXD1_HDR_FORMAT_SHIFT_CONNAC2, TXD1_HDR_FORMAT_SHIFT_CONNAC3, TXD1_LONG_FORMAT,
    TXD_BYTES, TX_MCU_PORT_RX_Q0, TX_PORT_IDX_MCU,
};

// Unified MCU command IDs (mt76_connac_mcu.h).
pub const MCU_UNI_CMD_DEV_INFO_UPDATE: u8 = 0x01;
pub const MCU_UNI_CMD_BSS_INFO_UPDATE: u8 = 0x02;
pub const MCU_UNI_CMD_STA_REC_UPDATE: u8 = 0x03;
pub const MCU_UNI_CMD_SCAN_REQ: u8 = 0x16;
pub const MCU_CE_CMD_START_HW_SCAN: u8 = 0x03;

/// Query/set option field (`MCU_Q_SET` / `MCU_Q_QUERY`) in unified MCU headers.
pub const MCU_Q_SET: u8 = 1;
pub const MCU_Q_QUERY: u8 = 2;
/// `MCU_S2D_H2N` (host to N9/WM CPU) and `MCU_CMD_UNI_EXT_ACK`.
pub const MCU_CMD_UNI_EXT_ACK: u8 = 1 << 7;

// Unified TLV tags.
pub const UNI_BSS_INFO_BASIC: u16 = 0x0000;
pub const UNI_BSS_INFO_RLM: u16 = 0x0007;
pub const UNI_STA_REC_BASIC: u16 = 0x0000;
pub const UNI_SCAN_REQ_CONFIG: u16 = 0x0000;

// Hardware TXD/RXD constants (mt76_connac2_mac.h / mt76_connac3_mac.h).
pub const TX_TYPE_CT: u32 = 0;
pub const TX_TYPE_SF: u32 = 1;
pub const HDR_FORMAT_802_3: u32 = 0;
pub const HDR_FORMAT_802_11: u32 = 2;
pub const PKT_TYPE_NORMAL: u32 = 2;

pub const TXD1_WLAN_IDX_MASK_CONNAC2: u32 = 0x3ff;
pub const TXD1_WLAN_IDX_MASK_CONNAC3: u32 = 0xfff;
pub const TXD1_HDR_INFO_SHIFT_CONNAC2: u32 = 11;
pub const TXD1_HDR_INFO_SHIFT_CONNAC3: u32 = 16;
pub const TXD1_TID_SHIFT_CONNAC2: u32 = 21;
pub const TXD1_TID_SHIFT_CONNAC3: u32 = 24;
pub const TXD3_NO_ACK: u32 = 1 << 11;
pub const TXD3_PROTECT_FRAME: u32 = 1 << 14;
pub const TXD6_FIXED_BW: u32 = 1 << 0;

/// RF band for scan channels and BSS RLM configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Band {
    G2 = 1,
    G5 = 2,
    G6 = 3,
}

/// A single channel in a hardware scan request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanChannel {
    pub band: Band,
    pub hw_value: u8,
    pub freq_mhz: u16,
    pub passive: bool,
}

/// Station link lifecycle phase on MT7921/MT7925.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StationPhase {
    Off,
    Idle,
    Scanning,
    Joining,
    Associated,
    Running,
}

/// BSS context parameters passed to `MCU_UNI_CMD_BSS_INFO_UPDATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BssConfig {
    pub bss_idx: u8,
    pub own_mac_idx: u8,
    pub own_mac: [u8; 6],
    pub bssid: [u8; 6],
    pub channel: u8,
    pub band: Band,
    pub beacon_interval: u16,
    pub dtim_period: u8,
    pub aid: u16,
    pub enable: bool,
}

/// Station record parameters passed to `MCU_UNI_CMD_STA_REC_UPDATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaConfig {
    pub bss_idx: u8,
    pub wlan_idx: u16,
    pub addr: [u8; 6],
    pub aid: u16,
    pub qos: bool,
    pub he: bool,
    pub is_new: bool,
    pub enable: bool,
}

/// Metadata for encoding one 32-byte hardware TX descriptor (`MT_TXD`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxFrameMeta {
    pub wlan_idx: u16,
    pub queue_idx: u8,
    pub tid: u8,
    pub hdr_len: u8,
    pub payload_len: u16,
    pub is_80211: bool,
    pub no_ack: bool,
    pub protect: bool,
    pub fixed_rate: bool,
}

/// Decoded hardware RX descriptor metadata from `RX_DATA` / `RX_MCU`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RxPacket<'a> {
    pub pkt_type: u32,
    pub wlan_idx: u16,
    pub tid: u8,
    pub is_80211: bool,
    pub amsdu: bool,
    pub decrypted: bool,
    pub payload: &'a [u8],
}

/// Writes a unified MCU command header (`MCU_UNI_CMD_*`) into `out[..TXD_BYTES]`.
pub fn uni_header(family: Family, cid: u8, seq: u8, payload_len: usize, set: bool, out: &mut [u8]) {
    mcu_header(family, cid, seq, payload_len, out);
    // Unified commands set PKT_ID = 0xa0, option = MCU_Q_SET | MCU_CMD_UNI_EXT_ACK (when set),
    // and place the unified command id in cid (offset 36) with s2d_index = 0.
    let total = TXD_BYTES + payload_len;
    let w0 = (total as u32 & TXD0_TX_BYTES)
        | (2u32 << TXD0_PKT_FMT_SHIFT)
        | (TX_MCU_PORT_RX_Q0 << TXD0_Q_IDX_SHIFT);
    let w1 = match family {
        Family::Mt7921 => TXD1_LONG_FORMAT | (1u32 << TXD1_HDR_FORMAT_SHIFT_CONNAC2),
        Family::Mt7925 => 1u32 << TXD1_HDR_FORMAT_SHIFT_CONNAC3,
    };
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[32..34].copy_from_slice(&((total - HW_TXD_BYTES) as u16).to_le_bytes());
    out[34..36].copy_from_slice(&crate::mcu::pq_id(TX_PORT_IDX_MCU, TX_MCU_PORT_RX_Q0).to_le_bytes());
    out[36] = cid;
    out[37] = MCU_PKT_ID;
    out[38] = (if set { MCU_Q_SET } else { MCU_Q_QUERY }) | MCU_CMD_UNI_EXT_ACK;
    out[39] = seq;
}

fn write_tlv(out: &mut [u8], tag: u16, body_len: usize) -> Option<usize> {
    let total = 4 + body_len;
    if out.len() < total { return None; }
    out[0..2].copy_from_slice(&tag.to_le_bytes());
    out[2..4].copy_from_slice(&(total as u16).to_le_bytes());
    out[4..total].fill(0);
    Some(total)
}

/// Encodes `MCU_UNI_CMD_SCAN_REQ` for up to 32 channels and an optional probe SSID.
/// Returns total command bytes written to `out`.
pub fn encode_scan_req(
    family: Family,
    seq: u8,
    scan_id: u8,
    own_mac: &[u8; 6],
    channels: &[ScanChannel],
    ssid: Option<&[u8]>,
    out: &mut [u8],
) -> Option<usize> {
    let ch_count = channels.len().min(32);
    // Unified scan config TLV: fixed 20-byte header + channel list (4 bytes each) + optional 36-byte SSID.
    let ssid_len = ssid.map_or(0, |s| s.len().min(32));
    let body_len = 20 + ch_count * 4 + if ssid.is_some() { 36 } else { 0 };
    let payload_len = 4 + body_len;
    if out.len() < TXD_BYTES + payload_len { return None; }
    uni_header(family, MCU_UNI_CMD_SCAN_REQ, seq, payload_len, true, out);
    let tlv = &mut out[TXD_BYTES..TXD_BYTES + payload_len];
    write_tlv(tlv, UNI_SCAN_REQ_CONFIG, body_len)?;
    let b = &mut tlv[4..];
    b[0] = scan_id;
    b[1] = if ssid.is_some() { 1 } else { 0 }; // active scan when SSID present
    b[2] = ch_count as u8;
    b[3] = if ssid.is_some() { 1 } else { 0 };
    b[4..10].copy_from_slice(own_mac);
    b[10..12].copy_from_slice(&60u16.to_le_bytes()); // active dwell ms
    b[12..14].copy_from_slice(&110u16.to_le_bytes()); // passive dwell ms
    for (i, ch) in channels.iter().take(ch_count).enumerate() {
        let off = 20 + i * 4;
        b[off] = ch.hw_value;
        b[off + 1] = ch.band as u8;
        b[off + 2] = ch.passive as u8;
        b[off + 3] = 0;
    }
    if let Some(s) = ssid {
        let off = 20 + ch_count * 4;
        b[off] = ssid_len as u8;
        b[off + 4..off + 4 + ssid_len].copy_from_slice(&s[..ssid_len]);
    }
    Some(TXD_BYTES + payload_len)
}

/// Encodes `MCU_UNI_CMD_BSS_INFO_UPDATE` (`UNI_BSS_INFO_BASIC` + `UNI_BSS_INFO_RLM`).
pub fn encode_bss_info_update(
    family: Family,
    seq: u8,
    cfg: &BssConfig,
    out: &mut [u8],
) -> Option<usize> {
    let basic_body = 32;
    let rlm_body = 16;
    let payload_len = 4 + basic_body + 4 + rlm_body;
    if out.len() < TXD_BYTES + payload_len { return None; }
    uni_header(family, MCU_UNI_CMD_BSS_INFO_UPDATE, seq, payload_len, true, out);
    let p = &mut out[TXD_BYTES..TXD_BYTES + payload_len];
    let n1 = write_tlv(p, UNI_BSS_INFO_BASIC, basic_body)?;
    p[4] = cfg.bss_idx;
    p[5] = cfg.own_mac_idx;
    p[6] = cfg.enable as u8;
    p[7] = 2; // CONNECTION_INFRA_STA
    p[8..14].copy_from_slice(&cfg.bssid);
    p[14..20].copy_from_slice(&cfg.own_mac);
    p[20..22].copy_from_slice(&cfg.beacon_interval.to_le_bytes());
    p[22] = cfg.dtim_period.max(1);
    p[24..26].copy_from_slice(&cfg.aid.to_le_bytes());

    let rlm = &mut p[n1..];
    write_tlv(rlm, UNI_BSS_INFO_RLM, rlm_body)?;
    rlm[4] = cfg.channel;
    rlm[5] = cfg.channel;
    rlm[6] = cfg.band as u8;
    Some(TXD_BYTES + payload_len)
}

/// Encodes `MCU_UNI_CMD_STA_REC_UPDATE` (`UNI_STA_REC_BASIC`).
pub fn encode_sta_rec_update(
    family: Family,
    seq: u8,
    cfg: &StaConfig,
    out: &mut [u8],
) -> Option<usize> {
    let body_len = 24;
    let payload_len = 4 + body_len;
    if out.len() < TXD_BYTES + payload_len { return None; }
    uni_header(family, MCU_UNI_CMD_STA_REC_UPDATE, seq, payload_len, true, out);
    let p = &mut out[TXD_BYTES..TXD_BYTES + payload_len];
    write_tlv(p, UNI_STA_REC_BASIC, body_len)?;
    p[4] = cfg.bss_idx;
    p[5] = if cfg.is_new { 1 } else { 2 }; // new vs update
    p[6..8].copy_from_slice(&cfg.wlan_idx.to_le_bytes());
    p[8..14].copy_from_slice(&cfg.addr);
    p[14..16].copy_from_slice(&cfg.aid.to_le_bytes());
    let mut flags = 0u32;
    if cfg.enable { flags |= 1 << 0; }
    if cfg.qos { flags |= 1 << 1; }
    if cfg.he { flags |= 1 << 2; }
    p[16..20].copy_from_slice(&flags.to_le_bytes());
    Some(TXD_BYTES + payload_len)
}

/// Encodes a 32-byte hardware TX descriptor (`MT_TXD`) for a data or management frame.
pub fn encode_txd(family: Family, meta: &TxFrameMeta, out: &mut [u8]) -> Option<usize> {
    if out.len() < HW_TXD_BYTES { return None; }
    out[..HW_TXD_BYTES].fill(0);
    let total = HW_TXD_BYTES + meta.payload_len as usize;
    let pkt_fmt = if meta.is_80211 { TX_TYPE_SF } else { TX_TYPE_CT };
    let w0 = (total as u32 & TXD0_TX_BYTES)
        | (pkt_fmt << TXD0_PKT_FMT_SHIFT)
        | ((meta.queue_idx as u32 & 0x7f) << TXD0_Q_IDX_SHIFT);
    let hdr_fmt = if meta.is_80211 { HDR_FORMAT_802_11 } else { HDR_FORMAT_802_3 };
    let hdr_words = (meta.hdr_len as u32 / 2) & 0x1f;
    let w1 = match family {
        Family::Mt7921 => {
            TXD1_LONG_FORMAT
                | (meta.wlan_idx as u32 & TXD1_WLAN_IDX_MASK_CONNAC2)
                | (hdr_words << TXD1_HDR_INFO_SHIFT_CONNAC2)
                | (hdr_fmt << TXD1_HDR_FORMAT_SHIFT_CONNAC2)
                | ((meta.tid as u32 & 0x7) << TXD1_TID_SHIFT_CONNAC2)
        }
        Family::Mt7925 => {
            (meta.wlan_idx as u32 & TXD1_WLAN_IDX_MASK_CONNAC3)
                | (hdr_fmt << TXD1_HDR_FORMAT_SHIFT_CONNAC3)
                | (hdr_words << TXD1_HDR_INFO_SHIFT_CONNAC3)
                | ((meta.tid as u32 & 0x7) << TXD1_TID_SHIFT_CONNAC3)
        }
    };
    let mut w3 = 0u32;
    if meta.no_ack { w3 |= TXD3_NO_ACK; }
    if meta.protect { w3 |= TXD3_PROTECT_FRAME; }
    let w6 = if meta.fixed_rate { TXD6_FIXED_BW } else { 0 };
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[12..16].copy_from_slice(&w3.to_le_bytes());
    out[24..28].copy_from_slice(&w6.to_le_bytes());
    Some(HW_TXD_BYTES)
}

/// Decodes a hardware RX descriptor (`MT_RXD`) from `RX_DATA` or `RX_MCU`.
pub fn parse_rxd(family: Family, buf: &[u8]) -> Option<RxPacket<'_>> {
    let min_hdr = match family { Family::Mt7921 => 24, Family::Mt7925 => 32 };
    if buf.len() < min_hdr { return None; }
    let w0 = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let w1 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let w2 = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let pkt_type = w0 >> RXD0_PKT_TYPE_SHIFT;
    if pkt_type == PKT_TYPE_RX_EVENT || pkt_type == PKT_TYPE_TXRX_NOTIFY {
        return None;
    }
    let len = ((w0 & RXD0_LENGTH) as usize).min(buf.len());
    if len < min_hdr { return None; }
    let wlan_idx = match family {
        Family::Mt7921 => (w1 & 0x3ff) as u16,
        Family::Mt7925 => (w1 & 0xfff) as u16,
    };
    let tid = ((w1 >> 16) & 0x7) as u8;
    let is_80211 = (w2 & (1 << 11)) != 0;
    let amsdu = (w2 & (1 << 12)) != 0;
    let decrypted = (w2 & (1 << 16)) != 0;
    Some(RxPacket {
        pkt_type,
        wlan_idx,
        tid,
        is_80211,
        amsdu,
        decrypted,
        payload: &buf[min_hdr..len],
    })
}

/// Station state machine seam tracking scan, join, association, and data TX eligibility.
#[derive(Clone, Copy, Debug)]
pub struct StationSeam {
    pub family: Family,
    pub phase: StationPhase,
    pub seq: crate::mcu::Seq,
    pub tx_seq: u16,
    pub scans: u32,
    pub bss: Option<BssConfig>,
    pub sta: Option<StaConfig>,
}

impl StationSeam {
    pub const fn new(family: Family) -> Self {
        Self {
            family,
            phase: StationPhase::Off,
            seq: crate::mcu::Seq::default_const(),
            tx_seq: 0,
            scans: 0,
            bss: None,
            sta: None,
        }
    }

    pub fn set_ready(&mut self) {
        if self.phase == StationPhase::Off { self.phase = StationPhase::Idle; }
    }

    pub fn begin_scan(&mut self) -> Result<u8, ()> {
        if !matches!(self.phase, StationPhase::Idle | StationPhase::Running) { return Err(()); }
        self.phase = StationPhase::Scanning;
        self.scans = self.scans.saturating_add(1);
        Ok(self.seq.next())
    }

    pub fn finish_scan(&mut self) {
        if self.phase == StationPhase::Scanning {
            self.phase = if self.bss.is_some() { StationPhase::Running } else { StationPhase::Idle };
        }
    }

    pub fn begin_join(&mut self, bss: BssConfig, sta: StaConfig) -> Result<u8, ()> {
        if !matches!(self.phase, StationPhase::Idle | StationPhase::Scanning) { return Err(()); }
        self.bss = Some(bss);
        self.sta = Some(sta);
        self.phase = StationPhase::Joining;
        Ok(self.seq.next())
    }

    pub fn complete_assoc(&mut self, aid: u16) -> Result<(), ()> {
        if self.phase != StationPhase::Joining { return Err(()); }
        if let Some(b) = &mut self.bss { b.aid = aid; b.enable = true; }
        if let Some(s) = &mut self.sta { s.aid = aid; s.enable = true; s.is_new = false; }
        self.phase = StationPhase::Associated;
        Ok(())
    }

    pub fn set_running(&mut self) -> Result<(), ()> {
        if self.phase != StationPhase::Associated { return Err(()); }
        self.phase = StationPhase::Running;
        Ok(())
    }

    pub fn disconnect(&mut self) {
        self.bss = None;
        self.sta = None;
        if self.phase != StationPhase::Off { self.phase = StationPhase::Idle; }
    }

    pub fn can_tx_data(&self) -> bool {
        self.phase == StationPhase::Running && self.sta.is_some_and(|s| s.enable)
    }

    pub fn next_tx_seq(&mut self) -> u16 {
        let s = self.tx_seq;
        self.tx_seq = (self.tx_seq + 1) & 0x0fff;
        s
    }
}
