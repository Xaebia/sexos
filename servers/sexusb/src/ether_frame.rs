// SPDX-License-Identifier: GPL-3.0-only
//! Pure USB Ethernet descriptor & framing codecs (`#![no_std]`, zero-heap):
//! CDC-ECM, CDC-NCM (NTB16), and RNDIS.
//! Kept free of xHCI MMIO so `tests/sexusb_ether.rs` runs this exact file on the host.

pub const MAX_FRAME: usize = 1514;
pub const BUFFER: u64 = 2048;
pub const MIN_MTU: usize = 576;
pub const MAX_BULK_MPS: u16 = 1024;
pub const NTB16_HDR_LEN: usize = 12;
pub const NTB16_NDP_LEN: usize = 16;
pub const NTB16_SIG: u32 = 0x484D_434E; // "NCMH"
pub const NDP16_SIG0: u32 = 0x304D_434E; // "NCM0"
pub const NDP16_SIG1: u32 = 0x314D_434E; // "NCM1"
pub const MAX_NDP_CHAIN: usize = 4;
pub const MAX_NCM_DATAGRAMS: usize = 32;

pub const RNDIS_MSG_PACKET: u32 = 0x0000_0001;
pub const RNDIS_MSG_INIT: u32 = 0x0000_0002;
pub const RNDIS_MSG_HALT: u32 = 0x0000_0003;
pub const RNDIS_MSG_QUERY: u32 = 0x0000_0004;
pub const RNDIS_MSG_SET: u32 = 0x0000_0005;
pub const RNDIS_MSG_INIT_C: u32 = 0x8000_0002;
pub const RNDIS_MSG_QUERY_C: u32 = 0x8000_0004;
pub const RNDIS_MSG_SET_C: u32 = 0x8000_0005;
pub const RNDIS_STATUS_SUCCESS: u32 = 0;
pub const OID_GEN_CURRENT_PACKET_FILTER: u32 = 0x0001_010E;
pub const OID_802_3_CURRENT_ADDRESS: u32 = 0x0101_0102;
pub const RNDIS_PACKET_HDR: usize = 44;

/// USB Ethernet class protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proto {
    Ecm,
    Ncm,
    Rndis,
}

/// What the configuration descriptors say about a USB network function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub proto: Proto,
    pub config: u8,
    pub comm: u8,
    pub data: u8,
    pub alt: u8,
    pub input: (u8, u16, u8),
    pub output: (u8, u16, u8),
    pub mac_string: u8,
    pub mtu: usize,
}

pub fn clamp_mps(raw: u16) -> u16 {
    if raw == 0 {
        512
    } else {
        let mps = raw & 0x7ff;
        if mps == 0 { MAX_BULK_MPS } else { mps.min(MAX_BULK_MPS) }
    }
}

pub fn clamp_mtu(raw: u16) -> usize {
    (raw as usize).clamp(MIN_MTU, MAX_FRAME)
}

/// Find a CDC-ECM, CDC-NCM, or RNDIS function in one configuration descriptor.
pub fn parse(cfg: &[u8]) -> Option<Found> {
    if cfg.len() < 9 { return None; }
    let config = cfg[5];
    let (mut comm, mut proto, mut mac_string) = (None, Proto::Ecm, 0u8);
    let mut mtu = MAX_FRAME;
    let (mut iface, mut alt, mut class) = (0u8, 0u8, 0u8);
    let (mut input, mut output) = ((0u8, 0u16, 0u8), (0u8, 0u16, 0u8));
    let mut data: Option<(u8, u8)> = None;
    let mut last_in: Option<bool> = None;
    let mut at = 0;
    while at + 2 <= cfg.len() {
        let len = cfg[at] as usize;
        if len < 2 || at + len > cfg.len() { break; }
        match cfg[at + 1] {
            4 if len >= 9 => {
                (iface, alt, class) = (cfg[at + 2], cfg[at + 3], cfg[at + 5]);
                let (sub, iproto) = (cfg[at + 6], cfg[at + 7]);
                if comm.is_none() {
                    if class == 2 && sub == 6 {
                        comm = Some(iface);
                        proto = Proto::Ecm;
                    } else if class == 2 && sub == 0x0D {
                        comm = Some(iface);
                        proto = Proto::Ncm;
                    } else if (class == 0xE0 && sub == 0x01 && iproto == 0x03)
                        || (class == 0x02 && sub == 0x02 && iproto == 0xFF)
                        || (class == 0xEF && sub == 0x04 && iproto == 0x01)
                    {
                        comm = Some(iface);
                        proto = Proto::Rndis;
                    }
                }
                last_in = None;
            }
            // CS_INTERFACE, Ethernet Networking functional descriptor: iMACAddress, wMaxSegmentSize.
            0x24 if len >= 13 && cfg[at + 2] == 0x0F && class == 2 => {
                mac_string = cfg[at + 3];
                let seg = u16::from_le_bytes([cfg[at + 8], cfg[at + 9]]);
                if seg != 0 { mtu = clamp_mtu(seg); }
            }
            5 if len >= 7 && (class == 0x0A || (proto == Proto::Rndis && comm.is_some())) && cfg[at + 3] & 3 == 2 && comm.is_some() => {
                if data.is_some_and(|d| d != (iface, alt)) { at += len; continue; }
                data = Some((iface, alt));
                let addr = cfg[at + 2];
                if addr & 0x0f == 0 {
                    at += len;
                    continue;
                }
                let mps = clamp_mps(u16::from_le_bytes([cfg[at + 4], cfg[at + 5]]));
                if addr & 0x80 != 0 {
                    input = (addr, mps, 0);
                    last_in = Some(true);
                } else {
                    output = (addr, mps, 0);
                    last_in = Some(false);
                }
            }
            0x30 if len >= 3 => match last_in {
                Some(true) => input.2 = cfg[at + 2],
                Some(false) => output.2 = cfg[at + 2],
                None => {}
            },
            _ => {}
        }
        at += len;
    }
    let (comm, (data, alt)) = (comm?, data?);
    if input.0 == 0 || output.0 == 0 { return None; }
    if proto != Proto::Rndis && mac_string == 0 { return None; }
    Some(Found { proto, config, comm, data, alt, input, output, mac_string, mtu })
}

/// "525400123456" (UTF-16LE in a string descriptor) to its six bytes.
pub fn mac_from_string(desc: &[u8]) -> Option<[u8; 6]> {
    if desc.len() < 2 + 24 { return None; }
    let mut mac = [0u8; 6];
    for (k, byte) in mac.iter_mut().enumerate() {
        let hex = |c: u8| (c as char).to_digit(16);
        let (hi, lo) = (hex(desc[2 + 4 * k])?, hex(desc[2 + 4 * k + 2])?);
        *byte = (hi * 16 + lo) as u8;
    }
    Some(mac)
}

/// Decodes a CDC-NCM NTB16 transfer buffer into bounded Ethernet frames (`14..=mtu`).
pub fn decode_ntb16(buf: &[u8], mtu: usize, mut on_frame: impl FnMut(&[u8])) -> Option<usize> {
    if buf.len() < NTB16_HDR_LEN { return None; }
    if u32::from_le_bytes(buf[0..4].try_into().ok()?) != NTB16_SIG { return None; }
    let hdr_len = u16::from_le_bytes([buf[4], buf[5]]) as usize;
    let block_len = (u16::from_le_bytes([buf[8], buf[9]]) as usize).min(buf.len());
    let mut ndp_at = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    if hdr_len < NTB16_HDR_LEN || block_len < NTB16_HDR_LEN { return None; }
    let max_frame = mtu.min(MAX_FRAME);
    let mut count = 0usize;
    let mut hops = 0usize;
    while ndp_at != 0 && hops < MAX_NDP_CHAIN {
        hops += 1;
        if ndp_at < hdr_len || ndp_at + 8 > block_len { break; }
        let sig = u32::from_le_bytes(buf[ndp_at..ndp_at + 4].try_into().ok()?);
        if sig != NDP16_SIG0 && sig != NDP16_SIG1 { break; }
        let ndp_len = u16::from_le_bytes([buf[ndp_at + 4], buf[ndp_at + 5]]) as usize;
        let next_ndp = u16::from_le_bytes([buf[ndp_at + 6], buf[ndp_at + 7]]) as usize;
        if ndp_len < 12 || ndp_at + ndp_len > block_len { break; }
        let mut entry = ndp_at + 8;
        while entry + 4 <= ndp_at + ndp_len && count < MAX_NCM_DATAGRAMS {
            let dg_idx = u16::from_le_bytes([buf[entry], buf[entry + 1]]) as usize;
            let dg_len = u16::from_le_bytes([buf[entry + 2], buf[entry + 3]]) as usize;
            entry += 4;
            if dg_idx == 0 && dg_len == 0 { break; }
            if dg_idx >= hdr_len && dg_len >= 14 && dg_len <= max_frame && dg_idx.saturating_add(dg_len) <= block_len {
                on_frame(&buf[dg_idx..dg_idx + dg_len]);
                count += 1;
            }
        }
        ndp_at = next_ndp;
    }
    Some(count)
}

/// Encodes one Ethernet frame into a single-datagram CDC-NCM NTB16 buffer.
pub fn encode_ntb16(seq: u16, frame: &[u8], out: &mut [u8]) -> Option<usize> {
    if frame.len() < 14 || frame.len() > MAX_FRAME { return None; }
    let ndp_at = NTB16_HDR_LEN;
    let data_at = (ndp_at + NTB16_NDP_LEN + 3) & !3;
    let total = data_at + frame.len();
    if total > out.len() || total > u16::MAX as usize { return None; }
    out[..total].fill(0);
    out[0..4].copy_from_slice(&NTB16_SIG.to_le_bytes());
    out[4..6].copy_from_slice(&(NTB16_HDR_LEN as u16).to_le_bytes());
    out[6..8].copy_from_slice(&seq.to_le_bytes());
    out[8..10].copy_from_slice(&(total as u16).to_le_bytes());
    out[10..12].copy_from_slice(&(ndp_at as u16).to_le_bytes());
    out[ndp_at..ndp_at + 4].copy_from_slice(&NDP16_SIG0.to_le_bytes());
    out[ndp_at + 4..ndp_at + 6].copy_from_slice(&(NTB16_NDP_LEN as u16).to_le_bytes());
    out[ndp_at + 8..ndp_at + 10].copy_from_slice(&(data_at as u16).to_le_bytes());
    out[ndp_at + 10..ndp_at + 12].copy_from_slice(&(frame.len() as u16).to_le_bytes());
    out[data_at..total].copy_from_slice(frame);
    Some(total)
}

/// Decodes one or more `RNDIS_MSG_PACKET` messages from a USB bulk IN transfer.
pub fn decode_rndis_packet(buf: &[u8], mtu: usize, mut on_frame: impl FnMut(&[u8])) -> Option<usize> {
    let max_frame = mtu.min(MAX_FRAME);
    let mut at = 0usize;
    let mut count = 0usize;
    while at + RNDIS_PACKET_HDR <= buf.len() && count < MAX_NCM_DATAGRAMS {
        let msg_type = u32::from_le_bytes(buf[at..at + 4].try_into().ok()?);
        let msg_len = u32::from_le_bytes(buf[at + 4..at + 8].try_into().ok()?) as usize;
        if msg_type != RNDIS_MSG_PACKET || msg_len < RNDIS_PACKET_HDR || at.saturating_add(msg_len) > buf.len() {
            break;
        }
        let data_off = u32::from_le_bytes(buf[at + 8..at + 12].try_into().ok()?) as usize;
        let data_len = u32::from_le_bytes(buf[at + 12..at + 16].try_into().ok()?) as usize;
        let start = at.saturating_add(8).saturating_add(data_off);
        if data_off >= 36 && data_len >= 14 && data_len <= max_frame && start.saturating_add(data_len) <= at + msg_len {
            on_frame(&buf[start..start + data_len]);
            count += 1;
        }
        at += msg_len;
    }
    (count > 0).then_some(count)
}

/// Wraps an Ethernet frame in a 44-byte `RNDIS_MSG_PACKET` header.
pub fn encode_rndis_packet(frame: &[u8], out: &mut [u8]) -> Option<usize> {
    if frame.len() < 14 || frame.len() > MAX_FRAME { return None; }
    let total = RNDIS_PACKET_HDR + frame.len();
    if total > out.len() { return None; }
    out[..RNDIS_PACKET_HDR].fill(0);
    out[0..4].copy_from_slice(&RNDIS_MSG_PACKET.to_le_bytes());
    out[4..8].copy_from_slice(&(total as u32).to_le_bytes());
    out[8..12].copy_from_slice(&36u32.to_le_bytes());
    out[12..16].copy_from_slice(&(frame.len() as u32).to_le_bytes());
    out[RNDIS_PACKET_HDR..total].copy_from_slice(frame);
    Some(total)
}

pub fn encode_rndis_init(req_id: u32, max_xfer: u32, out: &mut [u8; 24]) {
    out.fill(0);
    out[0..4].copy_from_slice(&RNDIS_MSG_INIT.to_le_bytes());
    out[4..8].copy_from_slice(&24u32.to_le_bytes());
    out[8..12].copy_from_slice(&req_id.to_le_bytes());
    out[12..16].copy_from_slice(&1u32.to_le_bytes());
    out[16..20].copy_from_slice(&0u32.to_le_bytes());
    out[20..24].copy_from_slice(&max_xfer.to_le_bytes());
}

pub fn parse_rndis_init_c(buf: &[u8], req_id: u32) -> Option<u32> {
    if buf.len() < 52 { return None; }
    let msg_type = u32::from_le_bytes(buf[0..4].try_into().ok()?);
    let rid = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    let status = u32::from_le_bytes(buf[12..16].try_into().ok()?);
    if msg_type != RNDIS_MSG_INIT_C || rid != req_id || status != RNDIS_STATUS_SUCCESS { return None; }
    let max_xfer = u32::from_le_bytes(buf[28..32].try_into().ok()?);
    Some(max_xfer.clamp(MIN_MTU as u32 + RNDIS_PACKET_HDR as u32, BUFFER as u32))
}

pub fn encode_rndis_query(req_id: u32, oid: u32, out: &mut [u8; 28]) {
    out.fill(0);
    out[0..4].copy_from_slice(&RNDIS_MSG_QUERY.to_le_bytes());
    out[4..8].copy_from_slice(&28u32.to_le_bytes());
    out[8..12].copy_from_slice(&req_id.to_le_bytes());
    out[12..16].copy_from_slice(&oid.to_le_bytes());
}

pub fn parse_rndis_mac_c(buf: &[u8], req_id: u32) -> Option<[u8; 6]> {
    if buf.len() < 24 { return None; }
    let msg_type = u32::from_le_bytes(buf[0..4].try_into().ok()?);
    let rid = u32::from_le_bytes(buf[8..12].try_into().ok()?);
    let status = u32::from_le_bytes(buf[12..16].try_into().ok()?);
    let len = u32::from_le_bytes(buf[16..20].try_into().ok()?) as usize;
    let off = u32::from_le_bytes(buf[20..24].try_into().ok()?) as usize;
    if msg_type != RNDIS_MSG_QUERY_C || rid != req_id || status != RNDIS_STATUS_SUCCESS || len != 6 {
        return None;
    }
    let start = 8usize.checked_add(off)?;
    let slice = buf.get(start..start + 6)?;
    let mut mac = [0u8; 6];
    mac.copy_from_slice(slice);
    (!mac.iter().all(|&b| b == 0)).then_some(mac)
}

pub fn encode_rndis_set_filter(req_id: u32, filter: u32, out: &mut [u8; 32]) {
    out.fill(0);
    out[0..4].copy_from_slice(&RNDIS_MSG_SET.to_le_bytes());
    out[4..8].copy_from_slice(&32u32.to_le_bytes());
    out[8..12].copy_from_slice(&req_id.to_le_bytes());
    out[12..16].copy_from_slice(&OID_GEN_CURRENT_PACKET_FILTER.to_le_bytes());
    out[16..20].copy_from_slice(&4u32.to_le_bytes());
    out[20..24].copy_from_slice(&20u32.to_le_bytes());
    out[28..32].copy_from_slice(&filter.to_le_bytes());
}
