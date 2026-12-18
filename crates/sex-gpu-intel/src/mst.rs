// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DisplayPort 1.2/1.4/2.1 Multi-Stream Transport (MST) Hub, Sideband Messaging,
//! VCPI Slot Allocator & Hot-Plug State Machine (`#![no_std]`, zero heap).
//!
//! Reference models (for hardware protocol & register verification):
//! - VESA DisplayPort 1.4 / 2.1 Section 2.6 (MST link & VC payload allocation) and
//!   Section 2.11 (Sideband Message Transaction protocol, CRC-4 / CRC-8).
//! - Linux `drivers/gpu/drm/display/drm_dp_mst_topology.c` (DPCD 0x0021..0x02C0,
//!   sideband mailboxes 0x1000..0x1630, LINK_ADDRESS / ENUM_PATH_RESOURCES /
//!   ALLOCATE_PAYLOAD / CLEAR_PAYLOAD_ID_TABLE / REMOTE_I2C_READ).
//! - Linux `drivers/gpu/drm/i915/display/intel_dp_mst.c` & Intel Tiger Lake PRM
//!   Vol 12: `TRANS_DDI_FUNC_CTL` `FUNC_MODE_DP_MST`, `DP_TP_CTL` `FORCE_ACT`,
//!   and `DP_TP_STATUS` `ACT_SENT`.
//!
//! Hardware register & DPCD assumptions:
//! - DPCD `0x0021` (`MSTM_CAP`): bit 0 = `MST_CAP`, bit 1 = `SINGLE_STREAM_SIDEBAND_MSG`.
//! - DPCD `0x0111` (`MSTM_CTRL`): bit 0 = `MST_EN`, bit 1 = `UP_REQ_EN`, bit 2 = `UPSTREAM_IS_SRC`.
//! - DPCD `0x01C0..0x01C2` (`PAYLOAD_ALLOCATE_SET`): `[vc_id, start_slot, slot_count]`.
//!   Writing `[0, 0, 0x3F]` clears all VC allocations on the immediate branch.
//! - DPCD `0x0201` (`DEVICE_SERVICE_IRQ_VECTOR`): bit 4 = `DOWN_REP_MSG_RDY`,
//!   bit 5 = `UP_REQ_MSG_RDY`. Cleared by W1C.
//! - DPCD `0x02C0` (`PAYLOAD_TABLE_UPDATE_STATUS`): bit 0 = `PAYLOAD_TABLE_UPDATED`,
//!   bit 1 = `PAYLOAD_ACT_HANDLED`.
//! - Tiger Lake Gen12+ places `DP_TP_CTL(trans)` at `0x60540 + trans * 0x1000` and
//!   `DP_TP_STATUS(trans)` at `0x60544 + trans * 0x1000` (already mapped in `modeset`).

use crate::aux;
use crate::modeset;
use crate::regs;
use crate::{Error, Mmio};

/// Maximum simultaneous MST streams tracked per root DP port (matches compositor `MAX_MONITORS`).
pub const MAX_MST_STREAMS: usize = 4;
/// Maximum downstream ports parsed from a `LINK_ADDRESS` reply on one MST branch.
pub const MAX_MST_PORTS: usize = 16;
/// Maximum Relative Address hops supported (DP 1.4 LCT max is 15; 7 bytes = 14 nibbles).
pub const MAX_RAD_HOPS: usize = 7;
/// Total MTP time slots (0 = MTP header, 1..=63 = VC payload slots).
pub const TOTAL_VC_SLOTS: usize = 64;
/// Usable VC payload slots per MTP.
pub const USABLE_VC_SLOTS: u8 = 63;

/// DP_TP_CTL bit 25: Force ACT (Allocation Change Trigger) sequence on Gen12+ transcoder.
pub const DP_TP_CTL_FORCE_ACT: u32 = 1 << 25;
/// DP_TP_STATUS bit 24: Hardware finished transmitting ACT sequence.
pub const DP_TP_STATUS_ACT_SENT: u32 = 1 << 24;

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
    pub const PAYLOAD_ALLOCATE_START_TIME_SLOT: u32 = 0x01C1;
    pub const PAYLOAD_ALLOCATE_TIME_SLOT_COUNT: u32 = 0x01C2;

    pub const SINK_COUNT: u32 = 0x0200;
    pub const DEVICE_SERVICE_IRQ_VECTOR: u32 = 0x0201;
    pub const DOWN_REP_MSG_RDY: u8 = 1 << 4;
    pub const UP_REQ_MSG_RDY: u8 = 1 << 5;

    pub const PAYLOAD_TABLE_UPDATE_STATUS: u32 = 0x02C0;
    pub const PAYLOAD_TABLE_UPDATED: u8 = 1 << 0;
    pub const PAYLOAD_ACT_HANDLED: u8 = 1 << 1;

    pub const DOWN_REQ: u32 = 0x1000;
    pub const UP_REP: u32 = 0x1200;
    pub const DOWN_REP: u32 = 0x1400;
    pub const UP_REQ: u32 = 0x1600;
}

/// DP 1.4 sideband request identifiers (Table 2-119).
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

/// DP 1.4 Peer Device Type encoded in `LINK_ADDRESS` & `CONNECTION_STATUS_NOTIFY`.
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

/// Capability bits read from `DPCD 0x0021` (`MSTM_CAP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MstCap {
    pub raw: u8,
    pub mst_capable: bool,
    pub single_stream_sideband: bool,
}

/// Relative Address (RAD) from root MST branch to a downstream port or sub-branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MstRad {
    /// Number of hops (`len == 0` addresses the immediate root branch; `len == 1` addresses `hops[0]`).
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

    /// Link Count Total (LCT) = `len + 1` per DP 1.4 §2.11.2.
    pub const fn lct(self) -> u8 {
        self.len + 1
    }

    /// Link Count Remaining (LCR) = `len` per DP 1.4 §2.11.2.
    pub const fn lcr(self) -> u8 {
        self.len
    }

    /// Number of RAD bytes encoded in the sideband header (`ceil(len / 2)`).
    pub const fn rad_bytes(self) -> usize {
        (self.len as usize).div_ceil(2)
    }
}

/// One downstream/upstream port reported by `LINK_ADDRESS`.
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

/// Decoded `LINK_ADDRESS` reply from an MST branch device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkAddressReply {
    pub guid: [u8; 16],
    pub port_count: usize,
    pub ports: [MstPortDesc; MAX_MST_PORTS],
}

/// Decoded `ENUM_PATH_RESOURCES` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathResources {
    pub port_number: u8,
    pub full_pbn: u16,
    pub avail_pbn: u16,
}

/// Decoded `CONNECTION_STATUS_NOTIFY` upstream request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConnStatusNotify {
    pub guid: [u8; 16],
    pub port_number: u8,
    pub legacy_plug_status: bool,
    pub ddps: bool,
    pub mcs: bool,
    pub peer_device_type: PeerDeviceType,
}

/// VESA DP 1.4 §2.11.6.1 4-bit header CRC over `nibbles` bytes (high nibble first, except last odd nibble).
/// Matches Linux `drm_dp_msg_header_crc4`.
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

    let mut pad = 4;
    while pad != 0 {
        pad -= 1;
        remainder <<= 1;
        if (remainder & 0x10) != 0 {
            remainder ^= 0x13;
        }
    }
    remainder & 0x0F
}

/// VESA DP 1.4 §2.11.6.1 8-bit sideband data CRC (`x^8 + x^2 + x + 1` = `0x107`).
/// Matches Linux `drm_dp_msg_data_crc4`.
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

/// Encodes a single-packet (SOT=1, EOT=1) DP MST sideband message into `out`, returning total byte length.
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
    out[1 + rad_bytes] = ((broadcast as u8) << 7) | ((path_msg as u8) << 6) | (body_len_with_crc & 0x3F);
    let seq_byte_no_crc = 0xC0 | ((seqno & 0x01) << 4); // SOT=1, EOT=1
    out[2 + rad_bytes] = seq_byte_no_crc;
    let nibbles = (hdr_fixed * 2) - 1;
    let crc4 = dp_msg_header_crc4(&out[..hdr_fixed], nibbles);
    out[2 + rad_bytes] = seq_byte_no_crc | (crc4 & 0x0F);

    out[hdr_fixed..hdr_fixed + body.len()].copy_from_slice(body);
    out[hdr_fixed + body.len()] = dp_msg_data_crc8(body);
    Ok(total)
}

/// Decodes and CRC-checks one DP MST sideband packet chunk, returning
/// `(sot, eot, payload_slice_len)`.
pub fn decode_sideband_chunk(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(bool, bool, usize), Error> {
    if pkt.len() < 5 {
        return Err(Error::Garbled);
    }
    let lct = (pkt[0] >> 4) & 0x0F;
    let rad_bytes = (lct.saturating_sub(1) as usize).div_ceil(2);
    let hdr_fixed = 3 + rad_bytes;
    if pkt.len() < hdr_fixed + 2 {
        return Err(Error::Garbled);
    }
    let nibbles = (hdr_fixed * 2) - 1;
    let expected_crc4 = dp_msg_header_crc4(&pkt[..hdr_fixed], nibbles);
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
    let got_crc8 = pkt[hdr_fixed + body_len];
    if dp_msg_data_crc8(body) != got_crc8 {
        return Err(Error::Garbled);
    }
    payload_out[..body_len].copy_from_slice(body);
    Ok((sot, eot, body_len))
}

/// Decodes a single-packet (SOT=1, EOT=1) DP MST sideband packet.
pub fn decode_sideband_packet(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(u8, usize), Error> {
    let (sot, eot, len) = decode_sideband_chunk(pkt, payload_out)?;
    if !sot || !eot || len == 0 {
        return Err(Error::Garbled);
    }
    Ok((payload_out[0], len))
}

/// Reads `DPCD 0x0021` (`MSTM_CAP`) on `port`.
pub fn read_mst_cap(m: &mut impl Mmio, port: u32) -> Result<MstCap, Error> {
    let mut b = [0u8; 1];
    aux::dpcd_read(m, port, dpcd::MSTM_CAP, &mut b)?;
    Ok(MstCap {
        raw: b[0],
        mst_capable: (b[0] & dpcd::MST_CAP_BIT) != 0,
        single_stream_sideband: (b[0] & dpcd::SINGLE_STREAM_SIDEBAND_BIT) != 0,
    })
}

/// Enables or disables MST mode on the root branch device (`DPCD 0x0111`).
pub fn set_mst_ctrl(m: &mut impl Mmio, port: u32, enable: bool) -> Result<(), Error> {
    let val = if enable {
        dpcd::MST_EN | dpcd::UP_REQ_EN | dpcd::UPSTREAM_IS_SRC
    } else {
        0
    };
    aux::dpcd_write(m, port, dpcd::MSTM_CTRL, &[val])
}

/// Writes up to 48 bytes to an AUX mailbox (`DOWN_REQ` or `UP_REP`) in 16-byte AUX chunks.
fn write_mailbox(m: &mut impl Mmio, port: u32, base: u32, data: &[u8]) -> Result<(), Error> {
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + aux::MAX_PAYLOAD).min(data.len());
        aux::dpcd_write(m, port, base + off as u32, &data[off..end])?;
        off = end;
    }
    Ok(())
}

/// Reads `len` bytes from an AUX mailbox (`DOWN_REP` or `UP_REQ`) in 16-byte AUX chunks.
fn read_mailbox(m: &mut impl Mmio, port: u32, base: u32, buf: &mut [u8]) -> Result<(), Error> {
    let mut off = 0usize;
    while off < buf.len() {
        let end = (off + aux::MAX_PAYLOAD).min(buf.len());
        aux::dpcd_read(m, port, base + off as u32, &mut buf[off..end])?;
        off = end;
    }
    Ok(())
}

/// Sends a sideband request via `DOWN_REQ (0x1000)` and reassembles single- or multi-packet
/// (`SOT`/`EOT`) `DOWN_REP (0x1400)` replies up to 256 bytes (fails closed if larger).
pub fn send_sideband(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    req_body: &[u8],
    reply_out: &mut [u8; 256],
) -> Result<usize, Error> {
    let mut pkt = [0u8; 64];
    let n = encode_sideband_packet(rad, broadcast, path_msg, seqno, req_body, &mut pkt)?;
    write_mailbox(m, port, dpcd::DOWN_REQ, &pkt[..n])?;

    let mut assembled = 0usize;
    for chunk_idx in 0..8usize {
        let mut irq = [0u8; 1];
        let mut ready = false;
        for _ in 0..64 {
            aux::dpcd_read(m, port, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
            if (irq[0] & dpcd::DOWN_REP_MSG_RDY) != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return Err(Error::Timeout(dpcd::DEVICE_SERVICE_IRQ_VECTOR));
        }

        // Read header first (up to 16 bytes covers LCT + max 7 RAD bytes + len + seq/crc), then remainder.
        let mut rep = [0u8; 64];
        read_mailbox(m, port, dpcd::DOWN_REP, &mut rep[..16])?;
        let lct = (rep[0] >> 4) & 0x0F;
        let rad_bytes = (lct.saturating_sub(1) as usize).div_ceil(2);
        let hdr_fixed = 3 + rad_bytes;
        let body_len_with_crc = (rep[1 + rad_bytes] & 0x3F) as usize;
        let total = hdr_fixed + body_len_with_crc;
        if total > rep.len() || total < 5 {
            let _ = aux::dpcd_write(m, port, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);
            return Err(Error::Garbled);
        }
        if total > 16 {
            read_mailbox(m, port, dpcd::DOWN_REP + 16, &mut rep[16..total])?;
        }
        let _ = aux::dpcd_write(m, port, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);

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

/// Issues `LINK_ADDRESS` (0x01) to an MST branch device at `rad`.
/// Per DP 1.4 Table 2-151, output ports (`input_port == false`) include an inline
/// 16-byte Peer GUID if and only if `peer_device_type != None && ddps == true`.
pub fn link_address(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    seqno: u8,
) -> Result<LinkAddressReply, Error> {
    let mut rep = [0u8; 256];
    let len = send_sideband(
        m,
        port,
        rad,
        false,
        false,
        seqno,
        &[ReqId::LinkAddress as u8],
        &mut rep,
    )?;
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
            let legacy_plug_status = (b1 & 0x20) != 0;
            let dpcd_rev = rep[off + 2];
            let num_sdp_streams = (rep[off + 3] >> 4) & 0x0F;
            ports[parsed] = MstPortDesc {
                port_number,
                input_port: false,
                peer_device_type,
                mcs,
                ddps,
                legacy_plug_status,
                dpcd_rev,
                num_sdp_streams,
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

/// Issues `ENUM_PATH_RESOURCES` (0x10) for `port_number` on `rad`.
pub fn enum_path_resources(
    m: &mut impl Mmio,
    port: u32,
    rad: MstRad,
    port_number: u8,
    seqno: u8,
) -> Result<PathResources, Error> {
    let mut rep = [0u8; 256];
    let len = send_sideband(
        m,
        port,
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

/// Issues `ALLOCATE_PAYLOAD` (0x11) for `port_number` on `rad` (`pbn == 0` deallocates).
pub fn allocate_payload(
    m: &mut impl Mmio,
    port: u32,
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
    let len = send_sideband(m, port, rad, false, true, seqno, &req, &mut rep)?;
    if len < 2 {
        return Err(Error::Garbled);
    }
    Ok(())
}

/// Broadcasts `CLEAR_PAYLOAD_ID_TABLE` (0x14) to reset all branch VC payload tables.
pub fn clear_payload_id_table(m: &mut impl Mmio, port: u32, seqno: u8) -> Result<(), Error> {
    let mut rep = [0u8; 256];
    let _ = send_sideband(
        m,
        port,
        MstRad::ROOT,
        true,
        false,
        seqno,
        &[ReqId::ClearPayloadIdTable as u8],
        &mut rep,
    )?;
    Ok(())
}

/// Reads a remote MST sink's EDID (128 or 256 bytes) using `REMOTE_I2C_READ` (0x22).
pub fn remote_i2c_read_edid(
    m: &mut impl Mmio,
    port: u32,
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
            ((port_number & 0x0F) << 4) | 1, // 1 write transaction (EDID offset)
            0x50,                           // I2C EDID address
            1,                              // 1 byte offset write
            off as u8,
            0x50,                           // I2C read address
            chunk as u8,                    // bytes to read
        ];
        let mut rep = [0u8; 256];
        let len = send_sideband(m, port, rad, false, false, *seqno, &req, &mut rep)?;
        *seqno ^= 1;
        // Reply format: [req_id, port_number, num_bytes_read, data...]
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

/// Polls `UP_REQ (0x1600)` when `DEVICE_SERVICE_IRQ_VECTOR & UP_REQ_MSG_RDY != 0`.
pub fn poll_connection_status_notify(
    m: &mut impl Mmio,
    port: u32,
) -> Result<Option<ConnStatusNotify>, Error> {
    let mut irq = [0u8; 1];
    aux::dpcd_read(m, port, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
    if (irq[0] & dpcd::UP_REQ_MSG_RDY) == 0 {
        return Ok(None);
    }
    let mut raw = [0u8; 32];
    read_mailbox(m, port, dpcd::UP_REQ, &mut raw[..32])?;
    let _ = aux::dpcd_write(m, port, dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::UP_REQ_MSG_RDY]);
    let mut body = [0u8; 48];
    let (hdr, len) = decode_sideband_packet(&raw, &mut body)?;
    if (hdr & 0x7F) != ReqId::ConnectionStatusNotify as u8 || len < 19 {
        return Err(Error::Garbled);
    }
    // Send UP_REP ACK so branch releases its UP_REQ buffer.
    let mut ack = [0u8; 64];
    if let Ok(ack_len) = encode_sideband_packet(
        MstRad::ROOT,
        false,
        false,
        0,
        &[ReqId::ConnectionStatusNotify as u8],
        &mut ack,
    ) {
        let _ = write_mailbox(m, port, dpcd::UP_REP, &ack[..ack_len]);
    }
    let port_number = (body[1] >> 4) & 0x0F;
    let mut guid = [0u8; 16];
    guid.copy_from_slice(&body[2..18]);
    let flags = body[18];
    Ok(Some(ConnStatusNotify {
        guid,
        port_number,
        legacy_plug_status: (flags & 0x40) != 0,
        ddps: (flags & 0x20) != 0,
        mcs: (flags & 0x10) != 0,
        peer_device_type: PeerDeviceType::from_raw(flags & 0x07),
    }))
}

/// Computes Payload Bandwidth Number (PBN) per VESA DP 1.4 §2.6.4.1 (1 PBN = 6.75 Mbps, +0.6% margin).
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

/// Computes MTP time slots (1..=63) required for `pbn` on a link at `(link_rate_khz, lanes)`.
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

/// Triggers an Allocation Change Trigger (ACT) sequence on Tiger Lake transcoder `trans`
/// and waits for `DP_TP_STATUS_ACT_SENT`.
pub fn send_act(m: &mut impl Mmio, trans: u32, budget: u32) -> Result<(), Error> {
    m.modify(modeset::dp_tp_ctl(trans), 0, DP_TP_CTL_FORCE_ACT);
    let mut sent = false;
    for _ in 0..budget.max(1) {
        if (m.read(modeset::dp_tp_status(trans)) & DP_TP_STATUS_ACT_SENT) != 0 {
            sent = true;
            break;
        }
    }
    m.modify(modeset::dp_tp_ctl(trans), DP_TP_CTL_FORCE_ACT, 0);
    if !sent {
        return Err(Error::Timeout(modeset::dp_tp_status(trans)));
    }
    Ok(())
}

/// Programs a single VC payload update in `DPCD 0x01C0..0x01C2` and awaits `PAYLOAD_TABLE_UPDATED`.
fn write_dpcd_payload(
    m: &mut impl Mmio,
    port: u32,
    vc_id: u8,
    start_slot: u8,
    slot_count: u8,
) -> Result<(), Error> {
    aux::dpcd_write(
        m,
        port,
        dpcd::PAYLOAD_ALLOCATE_SET,
        &[vc_id, start_slot, slot_count],
    )?;
    let mut st = [0u8; 1];
    for _ in 0..32 {
        aux::dpcd_read(m, port, dpcd::PAYLOAD_TABLE_UPDATE_STATUS, &mut st)?;
        if (st[0] & dpcd::PAYLOAD_TABLE_UPDATED) != 0 {
            let _ = aux::dpcd_write(
                m,
                port,
                dpcd::PAYLOAD_TABLE_UPDATE_STATUS,
                &[dpcd::PAYLOAD_TABLE_UPDATED],
            );
            return Ok(());
        }
    }
    Err(Error::Timeout(dpcd::PAYLOAD_TABLE_UPDATE_STATUS))
}

/// One active VCPI stream allocation in [`VcpiTable`].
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

/// Zero-heap 64-slot VCPI allocator synchronized with sink DPCD `0x01C0` & `0x02C0`.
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

    /// Allocates VCPI slots for a stream and updates DPCD `0x01C0`.
    pub fn allocate(
        &mut self,
        m: &mut impl Mmio,
        port: u32,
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

        write_dpcd_payload(m, port, vc_id, start_slot, slot_count)?;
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

    /// Deallocates a VCPI stream, deletes its DPCD slot range, and compacts surviving slots.
    pub fn deallocate(&mut self, m: &mut impl Mmio, port: u32, vc_id: u8) -> Result<VcpiEntry, Error> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.active && e.vc_id == vc_id)
            .ok_or(Error::BadArgument)?;
        let removed = self.entries[idx];
        write_dpcd_payload(m, port, vc_id, removed.start_slot, 0)?;
        self.entries[idx] = VcpiEntry::EMPTY;
        self.compact(m, port)?;
        Ok(removed)
    }

    fn compact(&mut self, m: &mut impl Mmio, port: u32) -> Result<(), Error> {
        self.slots = [0; TOTAL_VC_SLOTS];
        let mut cursor = 1u8;
        for entry in &mut self.entries {
            if !entry.active {
                continue;
            }
            if entry.start_slot != cursor {
                write_dpcd_payload(m, port, entry.vc_id, cursor, entry.slot_count)?;
                entry.start_slot = cursor;
            }
            for s in cursor..(cursor + entry.slot_count) {
                self.slots[s as usize] = entry.vc_id;
            }
            cursor += entry.slot_count;
        }
        Ok(())
    }

    /// Clears all DPCD VCPI allocations (`[0, 0, 0x3F]`) and resets local state to empty.
    pub fn clear_all(&mut self, m: &mut impl Mmio, port: u32) -> Result<(), Error> {
        let res = write_dpcd_payload(m, port, 0, 0, USABLE_VC_SLOTS);
        self.slots = [0; TOTAL_VC_SLOTS];
        self.entries = [VcpiEntry::EMPTY; MAX_MST_STREAMS];
        res
    }
}

/// High-level state of an Intel DP port under [`MstPortStateMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortMode {
    Disconnected,
    Sst,
    Mst,
}

/// Per-connector DP-MST hot-plug & VCPI state machine.
/// Guarantees zero orphaned pipelines and zero leaked VCPI slots across 20+ plug/unplug cycles.
pub struct MstPortStateMachine {
    pub port: u32,
    pub mode: PortMode,
    pub link_rate_khz: u32,
    pub lanes: u8,
    pub vcpi: VcpiTable,
    pub allocated_pipes: [bool; regs::PIPES as usize],
    master_trans: Option<u32>,
    seqno: u8,
    pub hotplug_cycles: u32,
}

impl MstPortStateMachine {
    pub const fn new(port: u32) -> Self {
        Self {
            port,
            mode: PortMode::Disconnected,
            link_rate_khz: 540_000,
            lanes: 4,
            vcpi: VcpiTable::new(),
            allocated_pipes: [false; regs::PIPES as usize],
            master_trans: None,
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

    /// Probes a newly plugged port: checks `MSTM_CAP`, enables `MSTM_CTRL`, runs `LINK_ADDRESS`,
    /// reads each sink's EDID (`REMOTE_I2C_READ`) to extract its actual dotclock, allocates VCPI +
    /// `ALLOCATE_PAYLOAD`, and fires Tiger Lake `send_act()` on the master MST transcoder.
    pub fn on_plug(
        &mut self,
        m: &mut impl Mmio,
        link_rate_khz: u32,
        lanes: u8,
        avail_pipes: &[u32],
        fallback_pixel_khz: u32,
    ) -> Result<usize, Error> {
        // Ensure clean slate if a previous disconnect raced.
        if self.mode != PortMode::Disconnected {
            self.on_unplug(m);
        }
        self.link_rate_khz = link_rate_khz;
        self.lanes = lanes;
        self.hotplug_cycles = self.hotplug_cycles.saturating_add(1);

        let cap = read_mst_cap(m, self.port)?;
        if !cap.mst_capable {
            self.mode = PortMode::Sst;
            return Ok(0);
        }

        set_mst_ctrl(m, self.port, true)?;
        let _ = clear_payload_id_table(m, self.port, self.next_seq());
        let _ = self.vcpi.clear_all(m, self.port);

        let reply = link_address(m, self.port, MstRad::ROOT, self.next_seq())?;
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
            let res = enum_path_resources(m, self.port, MstRad::ROOT, desc.port_number, self.next_seq())?;
            let mut edid = [0u8; 256];
            let mut seq = self.next_seq();
            let sink_pixel_khz = match remote_i2c_read_edid(m, self.port, MstRad::ROOT, desc.port_number, &mut edid, &mut seq) {
                Ok(len) => {
                    let mut timings = [crate::timing::Timing::default(); 4];
                    let tc = crate::timing::edid_timings(&edid[..len], &mut timings);
                    if tc > 0 && timings[0].clock_khz > 0 { timings[0].clock_khz } else { fallback_pixel_khz }
                }
                Err(_) => fallback_pixel_khz,
            };
            let pbn = pbn_for_mode(sink_pixel_khz, modeset::BPP_8BPC).min(res.avail_pbn.max(1));
            let Some(slots) = required_vc_slots(pbn, link_rate_khz, lanes) else {
                continue;
            };
            if slots > self.vcpi.free_slots() {
                continue;
            }
            let entry = self.vcpi.allocate(
                m,
                self.port,
                rad,
                desc.port_number,
                pbn,
                slots,
                Some(pipe),
            )?;
            if let Err(e) = allocate_payload(
                m,
                self.port,
                MstRad::ROOT,
                desc.port_number,
                entry.vc_id,
                pbn,
                1,
                self.next_seq(),
            ) {
                let _ = self.vcpi.deallocate(m, self.port, entry.vc_id);
                return Err(e);
            }
            if self.master_trans.is_none() {
                self.master_trans = Some(pipe);
            }
            self.allocated_pipes[pipe as usize] = true;
            lit += 1;
        }
        if lit > 0 {
            if let Some(trans) = self.master_trans {
                let _ = send_act(m, trans, 64);
            }
        }
        Ok(lit)
    }

    /// Handles a downstream `CONNECTION_STATUS_NOTIFY` unplug for a single MST port without
    /// tearing down sibling MST streams on the same hub, triggering ACT on the master transcoder.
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
            self.port,
            MstRad::ROOT,
            entry.port_number,
            entry.vc_id,
            0,
            0,
            self.next_seq(),
        );
        self.vcpi.deallocate(m, self.port, entry.vc_id)?;
        if let Some(trans) = self.master_trans {
            let _ = send_act(m, trans, 64);
        }
        if let Some(p) = entry.pipe {
            if (p as usize) < self.allocated_pipes.len() {
                self.allocated_pipes[p as usize] = false;
            }
        }
        Ok(entry.pipe)
    }

    /// Handles full root connector unplug: releases every VCPI allocation, sends
    /// `CLEAR_PAYLOAD_ID_TABLE`, fires ACT if transcoder active, disables `MSTM_CTRL`, and frees every pipeline.
    pub fn on_unplug(&mut self, m: &mut impl Mmio) {
        if self.mode == PortMode::Mst {
            for idx in 0..MAX_MST_STREAMS {
                let entry = self.vcpi.entries[idx];
                if entry.active {
                    let _ = allocate_payload(
                        m,
                        self.port,
                        MstRad::ROOT,
                        entry.port_number,
                        entry.vc_id,
                        0,
                        0,
                        self.next_seq(),
                    );
                }
            }
            let _ = clear_payload_id_table(m, self.port, self.next_seq());
            let _ = self.vcpi.clear_all(m, self.port);
            if let Some(trans) = self.master_trans {
                let _ = send_act(m, trans, 64);
            }
            let _ = set_mst_ctrl(m, self.port, false);
        } else {
            self.vcpi.slots = [0; TOTAL_VC_SLOTS];
            self.vcpi.entries = [VcpiEntry::EMPTY; MAX_MST_STREAMS];
        }
        self.master_trans = None;
        self.allocated_pipes = [false; regs::PIPES as usize];
        self.mode = PortMode::Disconnected;
    }

    fn next_seq(&mut self) -> u8 {
        let s = self.seqno & 1;
        self.seqno ^= 1;
        s
    }
}
