// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DisplayPort 1.2/1.4/2.1 Multi-Stream Transport (MST) Hub, Sideband Messaging,
//! VCPI Slot Allocator & Hot-Plug State Machine for AMD DCN (`#![no_std]`, zero heap).
//!
//! Reference models (for hardware protocol & register verification):
//! - VESA DisplayPort 1.4 / 2.1 Section 2.6 (MST link & VC payload allocation) and
//!   Section 2.11 (Sideband Message Transaction protocol, CRC-4 / CRC-8).
//! - Linux `drivers/gpu/drm/display/drm_dp_mst_topology.c` (DPCD 0x0021..0x02C0,
//!   sideband mailboxes 0x1000..0x1630, LINK_ADDRESS / ENUM_PATH_RESOURCES /
//!   ALLOCATE_PAYLOAD / CLEAR_PAYLOAD_ID_TABLE / REMOTE_I2C_READ).
//! - Linux `drivers/gpu/drm/amd/display/amdgpu_dm/amdgpu_dm_mst_types.c` and
//!   `dc/link/protocols/link_dp_mst.c` (`DP_MSE_SAT0..2`, `DP_MSE_SAT_UPDATE`).
//!
//! Hardware register & DPCD assumptions:
//! - DPCD `0x0021` (`MSTM_CAP`): bit 0 = `MST_CAP`, bit 1 = `SINGLE_STREAM_SIDEBAND_MSG`.
//! - DPCD `0x0111` (`MSTM_CTRL`): bit 0 = `MST_EN`, bit 1 = `UP_REQ_EN`, bit 2 = `UPSTREAM_IS_SRC`.
//! - DPCD `0x01C0..0x01C2` (`PAYLOAD_ALLOCATE_SET`): `[vc_id, start_slot, slot_count]`.
//! - DPCD `0x0201` (`DEVICE_SERVICE_IRQ_VECTOR`): bit 4 = `DOWN_REP_MSG_RDY`,
//!   bit 5 = `UP_REQ_MSG_RDY` (W1C).
//! - DPCD `0x02C0` (`PAYLOAD_TABLE_UPDATE_STATUS`): bit 0 = `PAYLOAD_TABLE_UPDATED`.
//! - DCN 3.5 DIG MST Stream Allocation Table (`dcn_3_5_0_offset.h` dword offsets
//!   relative to DIG instance): `DP_MSE_SAT0 = 0x216C`, `DP_MSE_SAT1 = 0x216D`,
//!   `DP_MSE_SAT2 = 0x216E`, `DP_MSE_SAT_UPDATE = 0x216F` (`UPDATE` bit 0, `16_MTP_KEPT` bit 1).

use crate::aux;
use crate::dcn35;
use crate::{Error, Mmio};

/// Maximum simultaneous MST streams tracked per root DP AUX channel.
pub const MAX_MST_STREAMS: usize = 4;
/// Maximum downstream ports parsed from one `LINK_ADDRESS` reply.
pub const MAX_MST_PORTS: usize = 16;
/// Maximum Relative Address hops (7 bytes = 14 nibbles).
pub const MAX_RAD_HOPS: usize = 7;
/// Total MTP time slots (`0` = MTP header, `1..=63` = VC payload slots).
pub const TOTAL_VC_SLOTS: usize = 64;
/// Usable VC payload slots per MTP.
pub const USABLE_VC_SLOTS: u8 = 63;

/// DCN 3.5 DIG MST Stream Allocation Table dword offsets (instanced via `dcn35::dig::at`).
pub mod dcn_sat {
    pub const DP_MSE_SAT0: u32 = 0x216C;
    pub const DP_MSE_SAT1: u32 = 0x216D;
    pub const DP_MSE_SAT2: u32 = 0x216E;
    pub const DP_MSE_SAT_UPDATE: u32 = 0x216F;
    pub const SAT_UPDATE_BIT: u32 = 1 << 0;
    pub const SAT_16_MTP_KEPT: u32 = 1 << 1;
}

/// DPCD addresses for DisplayPort MST control, sideband mailboxes, and payload tables.
pub mod dpcd {
    pub const MSTM_CAP: u32 = 0x0021;
    pub const MST_CAP_BIT: u8 = 1 << 0;
    pub const SINGLE_STREAM_SIDEBAND_BIT: u8 = 1 << 1;

    pub const MSTM_CTRL: u32 = 0x0111;
    pub const MST_EN: u8 = 1 << 0;
    pub const UP_REQ_EN: u8 = 1 << 1;
    pub const UPSTREAM_IS_SRC: u8 = 1 << 2;

    pub const PAYLOAD_ALLOCATE_SET: u32 = 0x01C0;
    pub const DEVICE_SERVICE_IRQ_VECTOR: u32 = 0x0201;
    pub const DOWN_REP_MSG_RDY: u8 = 1 << 4;
    pub const UP_REQ_MSG_RDY: u8 = 1 << 5;

    pub const PAYLOAD_TABLE_UPDATE_STATUS: u32 = 0x02C0;
    pub const PAYLOAD_TABLE_UPDATED: u8 = 1 << 0;

    pub const DOWN_REQ: u32 = 0x1000;
    pub const UP_REP: u32 = 0x1200;
    pub const DOWN_REP: u32 = 0x1400;
    pub const UP_REQ: u32 = 0x1600;
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqId {
    LinkAddress = 0x01,
    ConnectionStatusNotify = 0x02,
    EnumPathResources = 0x10,
    AllocatePayload = 0x11,
    ClearPayloadIdTable = 0x14,
    RemoteI2cRead = 0x22,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerDeviceType {
    None,
    SourceOrUpstream,
    BranchDevice,
    SstSink,
    DpToLegacyConverter,
    DpToWireless,
    Other(u8),
}

impl PeerDeviceType {
    pub const fn from_raw(raw: u8) -> Self {
        match raw & 0x07 {
            0 => Self::None,
            1 => Self::SourceOrUpstream,
            2 => Self::BranchDevice,
            3 => Self::SstSink,
            4 => Self::DpToLegacyConverter,
            5 => Self::DpToWireless,
            v => Self::Other(v),
        }
    }

    pub const fn is_sink(self) -> bool {
        matches!(
            self,
            Self::SstSink | Self::DpToLegacyConverter | Self::DpToWireless
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MstCap {
    pub raw: u8,
    pub mst_capable: bool,
    pub single_stream_sideband: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MstRad {
    pub len: u8,
    pub hops: [u8; MAX_RAD_HOPS],
}

impl MstRad {
    pub const ROOT: Self = Self {
        len: 0,
        hops: [0; MAX_RAD_HOPS],
    };

    pub fn from_hops(slice: &[u8]) -> Option<Self> {
        if slice.len() > MAX_RAD_HOPS {
            return None;
        }
        let mut hops = [0u8; MAX_RAD_HOPS];
        hops[..slice.len()].copy_from_slice(slice);
        Some(Self {
            len: slice.len() as u8,
            hops,
        })
    }

    pub const fn lct(self) -> u8 {
        self.len + 1
    }

    pub const fn lcr(self) -> u8 {
        self.len
    }

    pub const fn rad_bytes(self) -> usize {
        (self.len as usize).div_ceil(2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MstPortDesc {
    pub port_number: u8,
    pub input_port: bool,
    pub peer_device_type: PeerDeviceType,
    pub mcs: bool,
    pub ddps: bool,
    pub legacy_plug_status: bool,
    pub dpcd_rev: u8,
    pub num_sdp_streams: u8,
}

impl MstPortDesc {
    pub const EMPTY: Self = Self {
        port_number: 0,
        input_port: false,
        peer_device_type: PeerDeviceType::None,
        mcs: false,
        ddps: false,
        legacy_plug_status: false,
        dpcd_rev: 0,
        num_sdp_streams: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkAddressReply {
    pub guid: [u8; 16],
    pub port_count: usize,
    pub ports: [MstPortDesc; MAX_MST_PORTS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathResources {
    pub port_number: u8,
    pub full_pbn: u16,
    pub avail_pbn: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConnStatusNotify {
    pub guid: [u8; 16],
    pub port_number: u8,
    pub legacy_plug_status: bool,
    pub ddps: bool,
    pub mcs: bool,
    pub peer_device_type: PeerDeviceType,
}

pub fn dp_msg_header_crc4(data: &[u8], num_nibbles: usize) -> u8 {
    let mut bitmask = 0x80u8;
    let mut bitshift = 7usize;
    let mut array_index = 0usize;
    let mut number_of_bits = num_nibbles * 4;
    let mut remainder = 0u8;

    while number_of_bits != 0 {
        number_of_bits -= 1;
        remainder <<= 1;
        remainder |= (data[array_index] & bitmask) >> bitshift;
        bitmask >>= 1;
        bitshift = bitshift.wrapping_sub(1);
        if bitmask == 0 {
            bitmask = 0x80;
            bitshift = 7;
            array_index += 1;
        }
        if (remainder & 0x10) == 0x10 {
            remainder ^= 0x13;
        }
    }

    for _ in 0..4 {
        remainder <<= 1;
        if (remainder & 0x10) != 0 {
            remainder ^= 0x13;
        }
    }
    remainder & 0x0F
}

pub fn dp_msg_data_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u16;
    for &b in data {
        for bit in (0..8).rev() {
            crc = (crc << 1) | (((b >> bit) & 1) as u16);
            if (crc & 0x100) != 0 {
                crc ^= 0x107;
            }
        }
    }
    for _ in 0..8 {
        crc <<= 1;
        if (crc & 0x100) != 0 {
            crc ^= 0x107;
        }
    }
    (crc & 0xFF) as u8
}

pub fn encode_sideband_packet(
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    body: &[u8],
    out: &mut [u8; 64],
) -> Result<usize, Error> {
    if body.is_empty() || body.len() > 48 {
        return Err(Error::BadArgument);
    }
    let rad_bytes = rad.rad_bytes();
    let hdr_fixed = 3 + rad_bytes;
    let total = hdr_fixed + body.len() + 1;
    if total > out.len() {
        return Err(Error::BadArgument);
    }
    out[0] = ((rad.lct() & 0x0F) << 4) | (rad.lcr() & 0x0F);
    for i in 0..rad_bytes {
        let hi = rad.hops[i * 2] & 0x0F;
        let lo = if i * 2 + 1 < rad.len as usize {
            rad.hops[i * 2 + 1] & 0x0F
        } else {
            0
        };
        out[1 + i] = (hi << 4) | lo;
    }
    let body_len_with_crc = (body.len() + 1) as u8;
    out[1 + rad_bytes] =
        ((broadcast as u8) << 7) | ((path_msg as u8) << 6) | (body_len_with_crc & 0x3F);
    let seq_byte = 0xC0 | ((seqno & 0x01) << 4);
    out[2 + rad_bytes] = seq_byte;
    let crc4 = dp_msg_header_crc4(&out[..hdr_fixed], hdr_fixed * 2 - 1);
    out[2 + rad_bytes] = seq_byte | (crc4 & 0x0F);
    out[hdr_fixed..hdr_fixed + body.len()].copy_from_slice(body);
    out[hdr_fixed + body.len()] = dp_msg_data_crc8(body);
    Ok(total)
}

pub fn decode_sideband_chunk(pkt: &[u8], payload_out: &mut [u8; 48]) -> Result<(bool, bool, usize), Error> {
    if pkt.len() < 5 {
        return Err(Error::Garbled);
    }
    let lct = (pkt[0] >> 4) & 0x0F;
    let rad_bytes = (lct.saturating_sub(1) as usize).div_ceil(2);
    let hdr_fixed = 3 + rad_bytes;
    if pkt.len() < hdr_fixed + 2 {
        return Err(Error::Garbled);
    }
    let expected_crc4 = dp_msg_header_crc4(&pkt[..hdr_fixed], hdr_fixed * 2 - 1);
    if (pkt[hdr_fixed - 1] & 0x0F) != expected_crc4 {
        return Err(Error::Garbled);
    }
    let sot = (pkt[hdr_fixed - 1] & 0x80) != 0;
    let eot = (pkt[hdr_fixed - 1] & 0x40) != 0;
    let body_len_with_crc = (pkt[1 + rad_bytes] & 0x3F) as usize;
    if body_len_with_crc < 2 || hdr_fixed + body_len_with_crc > pkt.len() {
        return Err(Error::Garbled);
    }
    let body_len = body_len_with_crc - 1;
    if body_len > payload_out.len() {
        return Err(Error::Garbled);
    }
    let body = &pkt[hdr_fixed..hdr_fixed + body_len];
    if dp_msg_data_crc8(body) != pkt[hdr_fixed + body_len] {
        return Err(Error::Garbled);
    }
    payload_out[..body_len].copy_from_slice(body);
    Ok((sot, eot, body_len))
}

pub fn decode_sideband_packet(pkt: &[u8], payload_out: &mut [u8; 48]) -> Result<(u8, usize), Error> {
    let (sot, eot, len) = decode_sideband_chunk(pkt, payload_out)?;
    if !sot || !eot || len == 0 {
        return Err(Error::Garbled);
    }
    Ok((payload_out[0], len))
}

pub fn read_mst_cap(m: &mut impl Mmio, ch: u32) -> Result<MstCap, Error> {
    let mut b = [0u8; 1];
    aux::dpcd_read(m, ch, dpcd::MSTM_CAP, &mut b)?;
    Ok(MstCap {
        raw: b[0],
        mst_capable: (b[0] & dpcd::MST_CAP_BIT) != 0,
        single_stream_sideband: (b[0] & dpcd::SINGLE_STREAM_SIDEBAND_BIT) != 0,
    })
}

pub fn set_mst_ctrl(m: &mut impl Mmio, ch: u32, enable: bool) -> Result<(), Error> {
    let val = if enable {
        dpcd::MST_EN | dpcd::UP_REQ_EN | dpcd::UPSTREAM_IS_SRC
    } else {
        0
    };
    aux::dpcd_write(m, ch, dpcd::MSTM_CTRL, &[val])
}

fn write_mailbox(m: &mut impl Mmio, ch: u32, base: u32, data: &[u8]) -> Result<(), Error> {
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + aux::MAX_PAYLOAD).min(data.len());
        aux::dpcd_write(m, ch, base + off as u32, &data[off..end])?;
        off = end;
    }
    Ok(())
}

fn read_mailbox(m: &mut impl Mmio, ch: u32, base: u32, buf: &mut [u8]) -> Result<(), Error> {
    let mut off = 0usize;
    while off < buf.len() {
        let end = (off + aux::MAX_PAYLOAD).min(buf.len());
        aux::dpcd_read(m, ch, base + off as u32, &mut buf[off..end])?;
        off = end;
    }
    Ok(())
}

pub fn send_sideband(
    m: &mut impl Mmio,
    ch: u32,
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    req_body: &[u8],
    reply_out: &mut [u8; 256],
) -> Result<usize, Error> {
    let mut pkt = [0u8; 64];
    let n = encode_sideband_packet(rad, broadcast, path_msg, seqno, req_body, &mut pkt)?;
    write_mailbox(m, ch, dpcd::DOWN_REQ, &pkt[..n])?;

    let mut assembled = 0usize;
    for chunk_idx in 0..8usize {
        let mut irq = [0u8; 1];
        let mut ready = false;
        for _ in 0..64 {
            aux::dpcd_read(m, ch, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
            if (irq[0] & dpcd::DOWN_REP_MSG_RDY) != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return Err(Error::Timeout(dpcd::DEVICE_SERVICE_IRQ_VECTOR));
        }

        let mut rep = [0u8; 64];
        read_mailbox(m, ch, dpcd::DOWN_REP, &mut rep[..16])?;
        let lct = (rep[0] >> 4) & 0x0F;
        let rad_bytes = (lct.saturating_sub(1) as usize).div_ceil(2);
        let hdr_fixed = 3 + rad_bytes;
        let body_len_with_crc = (rep[1 + rad_bytes] & 0x3F) as usize;
        let total = hdr_fixed + body_len_with_crc;
        if total > rep.len() || total < 5 {
            let _ = aux::dpcd_write(m, ch, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);
            return Err(Error::Garbled);
        }
        if total > 16 {
            read_mailbox(m, ch, dpcd::DOWN_REP + 16, &mut rep[16..total])?;
        }
        let _ = aux::dpcd_write(m, ch, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);

        let mut chunk_body = [0u8; 48];
        let (sot, eot, chunk_len) = decode_sideband_chunk(&rep[..total], &mut chunk_body)?;
        if (chunk_idx == 0 && !sot) || (chunk_idx > 0 && sot) {
            return Err(Error::Garbled);
        }
        if assembled + chunk_len > reply_out.len() {
            return Err(Error::Garbled);
        }
        reply_out[assembled..assembled + chunk_len].copy_from_slice(&chunk_body[..chunk_len]);
        assembled += chunk_len;
        if eot {
            break;
        }
        if chunk_idx == 7 {
            return Err(Error::Garbled);
        }
    }

    if assembled == 0 {
        return Err(Error::Garbled);
    }
    let hdr_byte = reply_out[0];
    if (hdr_byte & 0x80) != 0 {
        return Err(Error::Nak);
    }
    if (hdr_byte & 0x7F) != req_body[0] {
        return Err(Error::Garbled);
    }
    Ok(assembled)
}

/// Issues `LINK_ADDRESS` (0x01). Output ports include an inline 16-byte Peer GUID
/// if and only if `peer_device_type != None && ddps == true` (DP 1.4 Table 2-151).
pub fn link_address(
    m: &mut impl Mmio,
    ch: u32,
    rad: MstRad,
    seqno: u8,
) -> Result<LinkAddressReply, Error> {
    let mut rep = [0u8; 256];
    let len = send_sideband(m, ch, rad, false, false, seqno, &[ReqId::LinkAddress as u8], &mut rep)?;
    if len < 18 {
        return Err(Error::Garbled);
    }
    let mut guid = [0u8; 16];
    guid.copy_from_slice(&rep[1..17]);
    let port_count = (rep[17] & 0x0F) as usize;
    let mut ports = [MstPortDesc::EMPTY; MAX_MST_PORTS];
    let mut off = 18usize;
    let mut parsed = 0usize;
    while parsed < port_count && parsed < MAX_MST_PORTS && off + 2 <= len {
        let b0 = rep[off];
        let b1 = rep[off + 1];
        let input_port = (b0 & 0x80) != 0;
        let peer_device_type = PeerDeviceType::from_raw((b0 >> 4) & 0x07);
        let port_number = b0 & 0x0F;
        let mcs = (b1 & 0x80) != 0;
        let ddps = (b1 & 0x40) != 0;
        if input_port {
            ports[parsed] = MstPortDesc {
                port_number,
                input_port: true,
                peer_device_type,
                mcs,
                ddps,
                legacy_plug_status: false,
                dpcd_rev: 0,
                num_sdp_streams: 0,
            };
            off += 2;
        } else {
            if off + 4 > len {
                return Err(Error::Garbled);
            }
            ports[parsed] = MstPortDesc {
                port_number,
                input_port: false,
                peer_device_type,
                mcs,
                ddps,
                legacy_plug_status: (b1 & 0x20) != 0,
                dpcd_rev: rep[off + 2],
                num_sdp_streams: (rep[off + 3] >> 4) & 0x0F,
            };
            off += 4;
            if peer_device_type != PeerDeviceType::None && ddps {
                if off + 16 > len {
                    return Err(Error::Garbled);
                }
                off += 16;
            }
        }
        parsed += 1;
    }
    Ok(LinkAddressReply {
        guid,
        port_count: parsed,
        ports,
    })
}

pub fn enum_path_resources(
    m: &mut impl Mmio,
    ch: u32,
    rad: MstRad,
    port_number: u8,
    seqno: u8,
) -> Result<PathResources, Error> {
    let mut rep = [0u8; 256];
    let len = send_sideband(
        m,
        ch,
        rad,
        false,
        true,
        seqno,
        &[ReqId::EnumPathResources as u8, port_number & 0x0F],
        &mut rep,
    )?;
    if len < 6 {
        return Err(Error::Garbled);
    }
    Ok(PathResources {
        port_number: rep[1] & 0x0F,
        full_pbn: u16::from_be_bytes([rep[2], rep[3]]),
        avail_pbn: u16::from_be_bytes([rep[4], rep[5]]),
    })
}

pub fn allocate_payload(
    m: &mut impl Mmio,
    ch: u32,
    rad: MstRad,
    port_number: u8,
    vc_id: u8,
    pbn: u16,
    num_sdp_streams: u8,
    seqno: u8,
) -> Result<(), Error> {
    let pbn_be = pbn.to_be_bytes();
    let req = [
        ReqId::AllocatePayload as u8,
        ((port_number & 0x0F) << 4) | (num_sdp_streams & 0x0F),
        vc_id & 0x7F,
        pbn_be[0],
        pbn_be[1],
    ];
    let mut rep = [0u8; 256];
    let len = send_sideband(m, ch, rad, false, true, seqno, &req, &mut rep)?;
    if len < 2 {
        return Err(Error::Garbled);
    }
    Ok(())
}

pub fn clear_payload_id_table(m: &mut impl Mmio, ch: u32, seqno: u8) -> Result<(), Error> {
    let mut rep = [0u8; 256];
    let _ = send_sideband(
        m,
        ch,
        MstRad::ROOT,
        true,
        false,
        seqno,
        &[ReqId::ClearPayloadIdTable as u8],
        &mut rep,
    )?;
    Ok(())
}

pub fn remote_i2c_read_edid(
    m: &mut impl Mmio,
    ch: u32,
    rad: MstRad,
    port_number: u8,
    out: &mut [u8; 256],
    seqno: &mut u8,
) -> Result<usize, Error> {
    let mut total = 128usize;
    let mut off = 0usize;
    while off < total {
        let chunk = 16usize.min(total - off);
        let req = [
            ReqId::RemoteI2cRead as u8,
            ((port_number & 0x0F) << 4) | 1,
            0x50,
            1,
            off as u8,
            0x50,
            chunk as u8,
        ];
        let mut rep = [0u8; 256];
        let len = send_sideband(m, ch, rad, false, false, *seqno, &req, &mut rep)?;
        *seqno ^= 1;
        if len < 3 + chunk {
            return Err(Error::Garbled);
        }
        let n = (rep[2] as usize).min(chunk);
        out[off..off + n].copy_from_slice(&rep[3..3 + n]);
        off += chunk;
        if off == 128 && out[126] > 0 {
            total = 256;
        }
    }
    Ok(total)
}

pub fn poll_connection_status_notify(
    m: &mut impl Mmio,
    ch: u32,
) -> Result<Option<ConnStatusNotify>, Error> {
    let mut irq = [0u8; 1];
    aux::dpcd_read(m, ch, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
    if (irq[0] & dpcd::UP_REQ_MSG_RDY) == 0 {
        return Ok(None);
    }
    let mut raw = [0u8; 32];
    read_mailbox(m, ch, dpcd::UP_REQ, &mut raw[..32])?;
    let _ = aux::dpcd_write(m, ch, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::UP_REQ_MSG_RDY]);
    let mut body = [0u8; 48];
    let (hdr, len) = decode_sideband_packet(&raw, &mut body)?;
    if (hdr & 0x7F) != ReqId::ConnectionStatusNotify as u8 || len < 19 {
        return Err(Error::Garbled);
    }
    let mut ack = [0u8; 64];
    if let Ok(ack_len) = encode_sideband_packet(
        MstRad::ROOT,
        false,
        false,
        0,
        &[ReqId::ConnectionStatusNotify as u8],
        &mut ack,
    ) {
        let _ = write_mailbox(m, ch, dpcd::UP_REP, &ack[..ack_len]);
    }
    let mut guid = [0u8; 16];
    guid.copy_from_slice(&body[2..18]);
    let flags = body[18];
    Ok(Some(ConnStatusNotify {
        guid,
        port_number: (body[1] >> 4) & 0x0F,
        legacy_plug_status: (flags & 0x40) != 0,
        ddps: (flags & 0x20) != 0,
        mcs: (flags & 0x10) != 0,
        peer_device_type: PeerDeviceType::from_raw(flags & 0x07),
    }))
}

pub const fn pbn_for_mode(pixel_khz: u32, bpp: u32) -> u16 {
    let scaled = (pixel_khz as u64)
        .saturating_mul(bpp as u64)
        .saturating_mul(1006);
    let pbn = scaled.div_ceil(6_750_000);
    if pbn > u16::MAX as u64 {
        u16::MAX
    } else if pbn == 0 && pixel_khz > 0 {
        1
    } else {
        pbn as u16
    }
}

pub const fn required_vc_slots(pbn: u16, link_rate_khz: u32, lanes: u8) -> Option<u8> {
    if pbn == 0 || link_rate_khz == 0 || !matches!(lanes, 1 | 2 | 4) {
        return None;
    }
    let link_pbn = (link_rate_khz as u64 * lanes as u64 * 8) / 6_750;
    if link_pbn == 0 {
        return None;
    }
    let slots = (pbn as u64 * USABLE_VC_SLOTS as u64).div_ceil(link_pbn);
    if slots > USABLE_VC_SLOTS as u64 {
        None
    } else {
        Some(if slots == 0 { 1 } else { slots as u8 })
    }
}

/// Programs AMD DCN DIG MST Stream Allocation Table (`DP_MSE_SAT0..2` + `DP_MSE_SAT_UPDATE`).
/// Matches `dce110_stream_encoder_update_dp_info_packets` / `dcn10_stream_encoder_update_dp_info_packets`.
pub fn program_dcn_sat(
    m: &mut impl Mmio,
    dig: u32,
    vcpi_table: &VcpiTable,
    budget: u32,
) -> Result<(), Error> {
    let mut sat0 = 0u32;
    let mut sat1 = 0u32;
    let mut sat2 = 0u32;
    for (idx, entry) in vcpi_table.entries().enumerate() {
        let field = ((entry.vc_id as u32 & 0x3F) << 8) | (entry.slot_count as u32 & 0x3F);
        match idx {
            0 => sat0 |= field,
            1 => sat0 |= field << 16,
            2 => sat1 |= field,
            3 => sat1 |= field << 16,
            _ => sat2 |= field,
        }
    }
    m.write(dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT0), sat0);
    m.write(dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT1), sat1);
    m.write(dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT2), sat2);
    m.write(
        dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT_UPDATE),
        dcn_sat::SAT_UPDATE_BIT,
    );
    for _ in 0..budget.max(1) {
        let v = m.read(dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT_UPDATE));
        if (v & dcn_sat::SAT_UPDATE_BIT) == 0 {
            return Ok(());
        }
    }
    Err(Error::Timeout(dcn35::dig::at(dig, dcn_sat::DP_MSE_SAT_UPDATE)))
}

fn write_dpcd_payload(
    m: &mut impl Mmio,
    ch: u32,
    vc_id: u8,
    start_slot: u8,
    slot_count: u8,
) -> Result<(), Error> {
    aux::dpcd_write(
        m,
        ch,
        dpcd::PAYLOAD_ALLOCATE_SET,
        &[vc_id, start_slot, slot_count],
    )?;
    let mut st = [0u8; 1];
    for _ in 0..32 {
        aux::dpcd_read(m, ch, dpcd::PAYLOAD_TABLE_UPDATE_STATUS, &mut st)?;
        if (st[0] & dpcd::PAYLOAD_TABLE_UPDATED) != 0 {
            let _ = aux::dpcd_write(
                m,
                ch,
                dpcd::PAYLOAD_TABLE_UPDATE_STATUS,
                &[dpcd::PAYLOAD_TABLE_UPDATED],
            );
            return Ok(());
        }
    }
    Err(Error::Timeout(dpcd::PAYLOAD_TABLE_UPDATE_STATUS))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VcpiEntry {
    pub active: bool,
    pub vc_id: u8,
    pub port_number: u8,
    pub rad: MstRad,
    pub start_slot: u8,
    pub slot_count: u8,
    pub pbn: u16,
    pub pipe: Option<u32>,
}

impl VcpiEntry {
    pub const EMPTY: Self = Self {
        active: false,
        vc_id: 0,
        port_number: 0,
        rad: MstRad::ROOT,
        start_slot: 0,
        slot_count: 0,
        pbn: 0,
        pipe: None,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct VcpiTable {
    slots: [u8; TOTAL_VC_SLOTS],
    entries: [VcpiEntry; MAX_MST_STREAMS],
}

impl Default for VcpiTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VcpiTable {
    pub const fn new() -> Self {
        Self {
            slots: [0; TOTAL_VC_SLOTS],
            entries: [VcpiEntry::EMPTY; MAX_MST_STREAMS],
        }
    }

    pub fn used_slots(&self) -> u8 {
        self.entries
            .iter()
            .filter(|e| e.active)
            .map(|e| e.slot_count)
            .sum()
    }

    pub fn free_slots(&self) -> u8 {
        USABLE_VC_SLOTS.saturating_sub(self.used_slots())
    }

    pub fn active_count(&self) -> usize {
        self.entries.iter().filter(|e| e.active).count()
    }

    pub fn entries(&self) -> impl Iterator<Item = &VcpiEntry> {
        self.entries.iter().filter(|e| e.active)
    }

    fn next_vc_id(&self) -> Option<u8> {
        (1..=USABLE_VC_SLOTS).find(|&id| !self.entries.iter().any(|e| e.active && e.vc_id == id))
    }

    pub fn allocate(
        &mut self,
        m: &mut impl Mmio,
        ch: u32,
        rad: MstRad,
        port_number: u8,
        pbn: u16,
        slot_count: u8,
        pipe: Option<u32>,
    ) -> Result<VcpiEntry, Error> {
        if slot_count == 0 || self.used_slots().saturating_add(slot_count) > USABLE_VC_SLOTS {
            return Err(Error::BadArgument);
        }
        let slot_idx = self
            .entries
            .iter()
            .position(|e| !e.active)
            .ok_or(Error::NotSupported)?;
        let vc_id = self.next_vc_id().ok_or(Error::NotSupported)?;
        let start_slot = 1 + self.used_slots();

        write_dpcd_payload(m, ch, vc_id, start_slot, slot_count)?;
        for s in start_slot..(start_slot + slot_count) {
            self.slots[s as usize] = vc_id;
        }
        let entry = VcpiEntry {
            active: true,
            vc_id,
            port_number,
            rad,
            start_slot,
            slot_count,
            pbn,
            pipe,
        };
        self.entries[slot_idx] = entry;
        Ok(entry)
    }

    pub fn deallocate(&mut self, m: &mut impl Mmio, ch: u32, vc_id: u8) -> Result<VcpiEntry, Error> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.active && e.vc_id == vc_id)
            .ok_or(Error::BadArgument)?;
        let removed = self.entries[idx];
        write_dpcd_payload(m, ch, vc_id, removed.start_slot, 0)?;
        self.entries[idx] = VcpiEntry::EMPTY;
        self.compact(m, ch)?;
        Ok(removed)
    }

    fn compact(&mut self, m: &mut impl Mmio, ch: u32) -> Result<(), Error> {
        self.slots = [0; TOTAL_VC_SLOTS];
        let mut cursor = 1u8;
        for entry in &mut self.entries {
            if !entry.active {
                continue;
            }
            if entry.start_slot != cursor {
                write_dpcd_payload(m, ch, entry.vc_id, cursor, entry.slot_count)?;
                entry.start_slot = cursor;
            }
            for s in cursor..(cursor + entry.slot_count) {
                self.slots[s as usize] = entry.vc_id;
            }
            cursor += entry.slot_count;
        }
        Ok(())
    }

    pub fn clear_all(&mut self, m: &mut impl Mmio, ch: u32) -> Result<(), Error> {
        let res = write_dpcd_payload(m, ch, 0, 0, USABLE_VC_SLOTS);
        self.slots = [0; TOTAL_VC_SLOTS];
        self.entries = [VcpiEntry::EMPTY; MAX_MST_STREAMS];
        res
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortMode {
    Disconnected,
    Sst,
    Mst,
}

/// Per-connector AMD DP-MST hot-plug & VCPI state machine.
pub struct MstChannelStateMachine {
    pub ch: u32,
    pub dig: u32,
    pub mode: PortMode,
    pub link_rate_khz: u32,
    pub lanes: u8,
    pub vcpi: VcpiTable,
    pub allocated_pipes: [bool; 6],
    seqno: u8,
    pub hotplug_cycles: u32,
}

impl MstChannelStateMachine {
    pub const fn new(ch: u32, dig: u32) -> Self {
        Self {
            ch,
            dig,
            mode: PortMode::Disconnected,
            link_rate_khz: 540_000,
            lanes: 4,
            vcpi: VcpiTable::new(),
            allocated_pipes: [false; 6],
            seqno: 0,
            hotplug_cycles: 0,
        }
    }

    pub fn orphaned_pipes(&self) -> usize {
        let pipe_count = self.allocated_pipes.iter().filter(|&&used| used).count();
        if self.mode == PortMode::Disconnected {
            pipe_count
        } else {
            pipe_count.saturating_sub(self.vcpi.active_count())
        }
    }

    pub fn on_plug(
        &mut self,
        m: &mut impl Mmio,
        link_rate_khz: u32,
        lanes: u8,
        avail_pipes: &[u32],
        fallback_pixel_khz: u32,
    ) -> Result<usize, Error> {
        if self.mode != PortMode::Disconnected {
            self.on_unplug(m);
        }
        self.link_rate_khz = link_rate_khz;
        self.lanes = lanes;
        self.hotplug_cycles = self.hotplug_cycles.saturating_add(1);

        let cap = read_mst_cap(m, self.ch)?;
        if !cap.mst_capable {
            self.mode = PortMode::Sst;
            return Ok(0);
        }

        set_mst_ctrl(m, self.ch, true)?;
        let _ = clear_payload_id_table(m, self.ch, self.next_seq());
        let _ = self.vcpi.clear_all(m, self.ch);

        let reply = link_address(m, self.ch, MstRad::ROOT, self.next_seq())?;
        self.mode = PortMode::Mst;

        let mut lit = 0usize;
        for desc in reply.ports[..reply.port_count].iter() {
            if desc.input_port || !desc.ddps || !desc.peer_device_type.is_sink() {
                continue;
            }
            if lit >= avail_pipes.len() || lit >= MAX_MST_STREAMS {
                break;
            }
            let pipe = avail_pipes[lit];
            if (pipe as usize) >= self.allocated_pipes.len() || self.allocated_pipes[pipe as usize] {
                continue;
            }
            let rad = MstRad::from_hops(&[desc.port_number]).unwrap_or(MstRad::ROOT);
            let res = enum_path_resources(m, self.ch, MstRad::ROOT, desc.port_number, self.next_seq())?;
            let mut edid = [0u8; 256];
            let mut seq = self.next_seq();
            let sink_pixel_khz = match remote_i2c_read_edid(m, self.ch, MstRad::ROOT, desc.port_number, &mut edid, &mut seq) {
                Ok(len) => crate::wire::choose(&edid[..len], None)
                    .map(|mode| mode.timing.pixel_khz)
                    .filter(|&k| k > 0)
                    .unwrap_or(fallback_pixel_khz),
                Err(_) => fallback_pixel_khz,
            };
            let pbn = pbn_for_mode(sink_pixel_khz, 24).min(res.avail_pbn.max(1));
            let Some(slots) = required_vc_slots(pbn, link_rate_khz, lanes) else {
                continue;
            };
            if slots > self.vcpi.free_slots() {
                continue;
            }
            let entry = self
                .vcpi
                .allocate(m, self.ch, rad, desc.port_number, pbn, slots, Some(pipe))?;
            if let Err(e) = allocate_payload(
                m,
                self.ch,
                MstRad::ROOT,
                desc.port_number,
                entry.vc_id,
                pbn,
                1,
                self.next_seq(),
            ) {
                let _ = self.vcpi.deallocate(m, self.ch, entry.vc_id);
                return Err(e);
            }
            self.allocated_pipes[pipe as usize] = true;
            lit += 1;
        }
        if lit > 0 {
            let _ = program_dcn_sat(m, self.dig, &self.vcpi, 64);
        }
        Ok(lit)
    }

    pub fn on_sink_unplug(&mut self, m: &mut impl Mmio, port_number: u8) -> Result<Option<u32>, Error> {
        let target = self
            .vcpi
            .entries()
            .find(|e| e.port_number == port_number)
            .copied();
        let Some(entry) = target else {
            return Ok(None);
        };
        let _ = allocate_payload(
            m,
            self.ch,
            MstRad::ROOT,
            entry.port_number,
            entry.vc_id,
            0,
            0,
            self.next_seq(),
        );
        self.vcpi.deallocate(m, self.ch, entry.vc_id)?;
        let _ = program_dcn_sat(m, self.dig, &self.vcpi, 64);
        if let Some(p) = entry.pipe {
            if (p as usize) < self.allocated_pipes.len() {
                self.allocated_pipes[p as usize] = false;
            }
        }
        Ok(entry.pipe)
    }

    pub fn on_unplug(&mut self, m: &mut impl Mmio) {
        if self.mode == PortMode::Mst {
            for idx in 0..MAX_MST_STREAMS {
                let entry = self.vcpi.entries[idx];
                if entry.active {
                    let _ = allocate_payload(
                        m,
                        self.ch,
                        MstRad::ROOT,
                        entry.port_number,
                        entry.vc_id,
                        0,
                        0,
                        self.next_seq(),
                    );
                }
            }
            let _ = clear_payload_id_table(m, self.ch, self.next_seq());
            let _ = self.vcpi.clear_all(m, self.ch);
            let _ = program_dcn_sat(m, self.dig, &self.vcpi, 64);
            let _ = set_mst_ctrl(m, self.ch, false);
        } else {
            self.vcpi.slots = [0; TOTAL_VC_SLOTS];
            self.vcpi.entries = [VcpiEntry::EMPTY; MAX_MST_STREAMS];
        }
        self.allocated_pipes = [false; 6];
        self.mode = PortMode::Disconnected;
    }

    fn next_seq(&mut self) -> u8 {
        let s = self.seqno & 1;
        self.seqno ^= 1;
        s
    }
}
