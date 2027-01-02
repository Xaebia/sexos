// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Vendor-neutral DisplayPort 1.2/1.4/2.1 Multi-Stream Transport (MST) sideband
//! messaging, topology discovery, PBN bandwidth/slot budgeting, and VCPI allocator
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, zero heap).
//!
//! Shared between `sex-gpu-intel` and `sex-gpu-amd` so sideband message parsing,
//! DPCD payload programming, and bandwidth fallback never drift across GPU drivers.
//!
//! Reference models (verified in host tests; no Linux driver code runs here):
//! - VESA DisplayPort 1.4 / 2.1 Section 2.6 (MST link & VC payload allocation) and
//!   Section 2.11 (Sideband Message Transaction protocol, CRC-4 / CRC-8).
//! - Linux `drivers/gpu/drm/display/drm_dp_mst_topology.c` (DPCD `0x0021..0x02C0`,
//!   sideband mailboxes `0x1000..0x1630`, `LINK_ADDRESS` Table 2-151 Peer GUID rules,
//!   `ENUM_PATH_RESOURCES`, `ALLOCATE_PAYLOAD`, `CLEAR_PAYLOAD_ID_TABLE`, `REMOTE_I2C_READ`).

#![no_std]
#![forbid(unsafe_code)]

pub const MAX_MST_STREAMS: usize = 4;
pub const MAX_MST_PORTS: usize = 16;
pub const MAX_RAD_HOPS: usize = 7;
pub const TOTAL_VC_SLOTS: usize = 64;
pub const USABLE_VC_SLOTS: u8 = 63;
pub const AUX_MAX_PAYLOAD: usize = 16;

/// Vendor-neutral MST/AUX error propagated through [`DpcdAux`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MstError {
    BadArgument,
    Timeout(u32),
    Garbled,
    Nak,
    Defer,
    NotSupported,
    Busy,
    /// Requested mode PBN / MTP slots exceed link capacity or downstream `avail_pbn`.
    BandwidthExceeded,
}

/// Minimal DisplayPort AUX DPCD transport implemented by Intel & AMD GPU crates.
pub trait DpcdAux {
    fn dpcd_read(&mut self, addr: u32, buf: &mut [u8]) -> Result<(), MstError>;
    fn dpcd_write(&mut self, addr: u32, data: &[u8]) -> Result<(), MstError>;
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
        self.len.saturating_add(1)
    }

    pub const fn lcr(self) -> u8 {
        self.len
    }

    pub const fn rad_bytes(self) -> usize {
        (self.len as usize).div_ceil(2)
    }

    /// Returns `true` iff `self.len <= MAX_RAD_HOPS`.
    pub const fn is_valid(self) -> bool {
        (self.len as usize) <= MAX_RAD_HOPS
    }

    /// Packs `(len, hops[0..len])` into a canonical `u64` key for O(1) RAD comparisons.
    ///
    /// Ignores unused trailing `hops[len..]` bytes and masks each hop to 4 bits.
    pub const fn to_packed_key(self) -> u64 {
        let len = if (self.len as usize) <= MAX_RAD_HOPS {
            self.len as usize
        } else {
            MAX_RAD_HOPS
        };
        let mut key = len as u64;
        let mut i = 0;
        while i < len {
            key |= ((self.hops[i] & 0x0F) as u64) << (8 + i * 4);
            i += 1;
        }
        key
    }

    /// Packs `(self, port_number)` into a single `u64` topology lookup key.
    pub const fn port_key(self, port_number: u8) -> u64 {
        self.to_packed_key() | (((port_number & 0x0F) as u64) << 40)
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

/// Negotiated display timing carried alongside each MST VCPI stream allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MstMode {
    pub width: u16,
    pub height: u16,
    pub refresh_mhz: u32,
    pub pixel_khz: u32,
}

impl MstMode {
    pub const EMPTY: Self = Self {
        width: 0,
        height: 0,
        refresh_mhz: 60_000,
        pixel_khz: 0,
    };

    pub const F2560X1440_60: Self = Self {
        width: 2560,
        height: 1440,
        refresh_mhz: 60_000,
        pixel_khz: 241_500,
    };

    pub const F1920X1080_60: Self = Self {
        width: 1920,
        height: 1080,
        refresh_mhz: 60_000,
        pixel_khz: 148_500,
    };

    pub const F1280X720_60: Self = Self {
        width: 1280,
        height: 720,
        refresh_mhz: 60_000,
        pixel_khz: 74_250,
    };
}

/// Standard conservative fallback modes tried in descending bandwidth order when a
/// sink's preferred EDID mode exceeds remaining MST link slots or branch `avail_pbn`.
pub const STANDARD_FALLBACK_MODES: [MstMode; 3] = [
    MstMode::F2560X1440_60,
    MstMode::F1920X1080_60,
    MstMode::F1280X720_60,
];

/// Compile-time 256-entry LUT for VESA DP 1.4 §2.11.6.1 4-bit header CRC (`x^4 + x + 1`).
///
/// Entry `v` holds `(v * x^4) mod (x^4 + x + 1)`.
/// Because `CRC4` is linear over GF(2) and `crc < 16`, feeding a full byte `b`
/// after state `crc` is `CRC4_LUT[(b ^ (crc << 4)) as usize]`, and feeding a
/// single trailing high nibble `hi` is `CRC4_LUT[(crc ^ hi) as usize]`.
const CRC4_LUT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut rem = 0u8;
        let b = v as u8;
        let mut bit = 7i32;
        while bit >= 0 {
            rem = (rem << 1) | ((b >> (bit as u32)) & 1);
            if (rem & 0x10) != 0 {
                rem ^= 0x13;
            }
            bit -= 1;
        }
        let mut pad = 0;
        while pad < 4 {
            rem <<= 1;
            if (rem & 0x10) != 0 {
                rem ^= 0x13;
            }
            pad += 1;
        }
        table[v] = rem & 0x0F;
        v += 1;
    }
    table
};

/// Compile-time 256-entry LUT for VESA DP 1.4 §2.11.6.1 8-bit sideband data CRC (`x^8 + x^2 + x + 1`).
const CRC8_LUT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut crc = v as u16;
        let mut bit = 0;
        while bit < 8 {
            crc <<= 1;
            if (crc & 0x100) != 0 {
                crc ^= 0x107;
            }
            bit += 1;
        }
        table[v] = (crc & 0xFF) as u8;
        v += 1;
    }
    table
};

/// VESA DP 1.4 §2.11.6.1 4-bit header CRC (`x^4 + x + 1`) via 256-entry LUT.
///
/// Safe on untrusted/truncated lengths: clamps `num_nibbles` to `data.len() * 2`.
#[inline]
pub const fn dp_msg_header_crc4(data: &[u8], num_nibbles: usize) -> u8 {
    let max_nibbles = data.len().saturating_mul(2);
    let nibbles = if num_nibbles < max_nibbles {
        num_nibbles
    } else {
        max_nibbles
    };
    let full_bytes = nibbles >> 1;
    let mut crc = 0u8;
    let mut i = 0;
    while i < full_bytes {
        crc = CRC4_LUT[(data[i] ^ (crc << 4)) as usize];
        i += 1;
    }
    if (nibbles & 1) != 0 {
        crc = CRC4_LUT[(crc ^ (data[full_bytes] >> 4)) as usize];
    }
    crc
}

/// VESA DP 1.4 §2.11.6.1 8-bit sideband data CRC (`x^8 + x^2 + x + 1`) via 256-entry LUT.
#[inline]
pub const fn dp_msg_data_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    let mut i = 0;
    while i < data.len() {
        crc = CRC8_LUT[(crc ^ data[i]) as usize];
        i += 1;
    }
    crc
}

/// Encodes a single-packet (`SOT=1, EOT=1`) DP MST sideband message into `out`.
pub fn encode_sideband_packet(
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    body: &[u8],
    out: &mut [u8; 64],
) -> Result<usize, MstError> {
    if body.is_empty() || body.len() > 48 || !rad.is_valid() {
        return Err(MstError::BadArgument);
    }
    let rad_bytes = rad.rad_bytes();
    let hdr_fixed = 3 + rad_bytes;
    let total = hdr_fixed + body.len() + 1;
    if total > out.len() {
        return Err(MstError::BadArgument);
    }

    out[0] = ((rad.lct() & 0x0F) << 4) | (rad.lcr() & 0x0F);
    let rad_len = rad.len as usize;
    for i in 0..rad_bytes {
        let hi = rad.hops[i * 2] & 0x0F;
        let lo = if i * 2 + 1 < rad_len {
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

/// Zero-copy decode and CRC validation of one DP MST sideband packet chunk,
/// returning `(sot, eot, body_slice)`.
///
/// Hardened against untrusted/truncated/oversized packets: rejects `LCT == 0`,
/// `LCR >= LCT`, truncated headers, invalid body lengths (`< 1` or `> 48`),
/// and CRC-4 / CRC-8 mismatches with [`MstError::Garbled`].
#[inline]
pub fn decode_sideband_chunk_ref(pkt: &[u8]) -> Result<(bool, bool, &[u8]), MstError> {
    if pkt.len() < 5 {
        return Err(MstError::Garbled);
    }
    let lct = (pkt[0] >> 4) & 0x0F;
    let lcr = pkt[0] & 0x0F;
    if lct == 0 || lcr >= lct {
        return Err(MstError::Garbled);
    }
    let rad_bytes = ((lct - 1) as usize).div_ceil(2);
    let hdr_fixed = 3 + rad_bytes;
    if pkt.len() < hdr_fixed + 2 {
        return Err(MstError::Garbled);
    }
    let body_len_with_crc = (pkt[1 + rad_bytes] & 0x3F) as usize;
    if !(2..=49).contains(&body_len_with_crc) || hdr_fixed + body_len_with_crc > pkt.len() {
        return Err(MstError::Garbled);
    }
    let expected_crc4 = dp_msg_header_crc4(&pkt[..hdr_fixed], hdr_fixed * 2 - 1);
    let ctrl = pkt[hdr_fixed - 1];
    if (ctrl & 0x0F) != expected_crc4 {
        return Err(MstError::Garbled);
    }
    let sot = (ctrl & 0x80) != 0;
    let eot = (ctrl & 0x40) != 0;
    let body_len = body_len_with_crc - 1;
    let body = &pkt[hdr_fixed..hdr_fixed + body_len];
    if dp_msg_data_crc8(body) != pkt[hdr_fixed + body_len] {
        return Err(MstError::Garbled);
    }
    Ok((sot, eot, body))
}

/// Decodes and CRC-checks one DP MST sideband packet chunk, returning `(sot, eot, body_len)`.
pub fn decode_sideband_chunk(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(bool, bool, usize), MstError> {
    let (sot, eot, body) = decode_sideband_chunk_ref(pkt)?;
    let body_len = body.len();
    payload_out[..body_len].copy_from_slice(body);
    Ok((sot, eot, body_len))
}

/// Decodes and CRC-checks a single-packet (`SOT=1, EOT=1`) sideband message.
pub fn decode_sideband_packet(
    pkt: &[u8],
    payload_out: &mut [u8; 48],
) -> Result<(u8, usize), MstError> {
    let (sot, eot, body) = decode_sideband_chunk_ref(pkt)?;
    if !sot || !eot || body.is_empty() {
        return Err(MstError::Garbled);
    }
    let len = body.len();
    payload_out[..len].copy_from_slice(body);
    Ok((body[0], len))
}

/// Reads `DPCD 0x0021` (`MSTM_CAP`).
pub fn read_mst_cap(aux: &mut impl DpcdAux) -> Result<MstCap, MstError> {
    let mut b = [0u8; 1];
    aux.dpcd_read(dpcd::MSTM_CAP, &mut b)?;
    Ok(MstCap {
        raw: b[0],
        mst_capable: (b[0] & dpcd::MST_CAP_BIT) != 0,
        single_stream_sideband: (b[0] & dpcd::SINGLE_STREAM_SIDEBAND_BIT) != 0,
    })
}

/// Writes `DPCD 0x0111` (`MSTM_CTRL`).
pub fn set_mst_ctrl(aux: &mut impl DpcdAux, enable: bool) -> Result<(), MstError> {
    let val = if enable {
        dpcd::MST_EN | dpcd::UP_REQ_EN | dpcd::UPSTREAM_IS_SRC
    } else {
        0
    };
    aux.dpcd_write(dpcd::MSTM_CTRL, &[val])
}

fn write_mailbox(aux: &mut impl DpcdAux, base: u32, data: &[u8]) -> Result<(), MstError> {
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + AUX_MAX_PAYLOAD).min(data.len());
        aux.dpcd_write(base + off as u32, &data[off..end])?;
        off = end;
    }
    Ok(())
}

fn read_mailbox(aux: &mut impl DpcdAux, base: u32, buf: &mut [u8]) -> Result<(), MstError> {
    let mut off = 0usize;
    while off < buf.len() {
        let end = (off + AUX_MAX_PAYLOAD).min(buf.len());
        aux.dpcd_read(base + off as u32, &mut buf[off..end])?;
        off = end;
    }
    Ok(())
}

/// Sends a sideband request via `DOWN_REQ (0x1000)` and reassembles single- or multi-packet
/// (`SOT`/`EOT`) `DOWN_REP (0x1400)` replies up to 256 bytes (fails closed if larger).
pub fn send_sideband(
    aux: &mut impl DpcdAux,
    rad: MstRad,
    broadcast: bool,
    path_msg: bool,
    seqno: u8,
    req_body: &[u8],
    reply_out: &mut [u8; 256],
) -> Result<usize, MstError> {
    let mut pkt = [0u8; 64];
    let n = encode_sideband_packet(rad, broadcast, path_msg, seqno, req_body, &mut pkt)?;
    write_mailbox(aux, dpcd::DOWN_REQ, &pkt[..n])?;

    let mut assembled = 0usize;
    for chunk_idx in 0..8usize {
        let mut irq = [0u8; 1];
        let mut ready = false;
        for _ in 0..64 {
            aux.dpcd_read(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
            if (irq[0] & dpcd::DOWN_REP_MSG_RDY) != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return Err(MstError::Timeout(dpcd::DEVICE_SERVICE_IRQ_VECTOR));
        }

        let mut rep = [0u8; 64];
        read_mailbox(aux, dpcd::DOWN_REP, &mut rep[..16])?;
        let lct = (rep[0] >> 4) & 0x0F;
        let lcr = rep[0] & 0x0F;
        if lct == 0 || lcr >= lct {
            let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);
            return Err(MstError::Garbled);
        }
        let rad_bytes = ((lct - 1) as usize).div_ceil(2);
        let hdr_fixed = 3 + rad_bytes;
        let body_len_with_crc = (rep[1 + rad_bytes] & 0x3F) as usize;
        let total = hdr_fixed + body_len_with_crc;
        if !(2..=49).contains(&body_len_with_crc) || total > rep.len() {
            let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);
            return Err(MstError::Garbled);
        }
        if total > 16 {
            read_mailbox(aux, dpcd::DOWN_REP + 16, &mut rep[16..total])?;
        }
        let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::DOWN_REP_MSG_RDY]);

        let (sot, eot, chunk_body) = decode_sideband_chunk_ref(&rep[..total])?;
        let chunk_len = chunk_body.len();
        if (chunk_idx == 0 && !sot) || (chunk_idx > 0 && sot) {
            return Err(MstError::Garbled);
        }
        let Some(next_assembled) = assembled.checked_add(chunk_len) else {
            return Err(MstError::Garbled);
        };
        if next_assembled > reply_out.len() {
            return Err(MstError::Garbled);
        }
        reply_out[assembled..next_assembled].copy_from_slice(chunk_body);
        assembled = next_assembled;
        if eot {
            break;
        }
        if chunk_idx == 7 {
            return Err(MstError::Garbled);
        }
    }

    if assembled == 0 {
        return Err(MstError::Garbled);
    }
    let hdr_byte = reply_out[0];
    if (hdr_byte & 0x80) != 0 {
        return Err(MstError::Nak);
    }
    if (hdr_byte & 0x7F) != req_body[0] {
        return Err(MstError::Garbled);
    }
    Ok(assembled)
}

/// Issues `LINK_ADDRESS` (0x01) on `rad`. Per VESA DP 1.4 Table 2-151, output ports
/// include an inline 16-byte Peer GUID iff `peer_device_type != None && ddps == true`.
pub fn link_address(
    aux: &mut impl DpcdAux,
    rad: MstRad,
    seqno: u8,
) -> Result<LinkAddressReply, MstError> {
    let mut rep = [0u8; 256];
    let len = send_sideband(aux, rad, false, false, seqno, &[ReqId::LinkAddress as u8], &mut rep)?;
    if len < 18 {
        return Err(MstError::Garbled);
    }
    let mut guid = [0u8; 16];
    guid.copy_from_slice(&rep[1..17]);
    let port_count = (rep[17] & 0x0F) as usize;
    let mut ports = [MstPortDesc::EMPTY; MAX_MST_PORTS];
    let mut off = 18usize;
    let mut parsed = 0usize;
    while parsed < port_count {
        if parsed >= MAX_MST_PORTS || off + 2 > len {
            return Err(MstError::Garbled);
        }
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
                return Err(MstError::Garbled);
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
                    return Err(MstError::Garbled);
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
    aux: &mut impl DpcdAux,
    rad: MstRad,
    port_number: u8,
    seqno: u8,
) -> Result<PathResources, MstError> {
    let mut rep = [0u8; 256];
    let len = send_sideband(
        aux,
        rad,
        false,
        true,
        seqno,
        &[ReqId::EnumPathResources as u8, port_number & 0x0F],
        &mut rep,
    )?;
    if len < 6 {
        return Err(MstError::Garbled);
    }
    Ok(PathResources {
        port_number: rep[1] & 0x0F,
        full_pbn: u16::from_be_bytes([rep[2], rep[3]]),
        avail_pbn: u16::from_be_bytes([rep[4], rep[5]]),
    })
}

/// Issues `ALLOCATE_PAYLOAD` (0x11) for `port_number` on `rad` (`pbn == 0` deallocates).
pub fn allocate_payload(
    aux: &mut impl DpcdAux,
    rad: MstRad,
    port_number: u8,
    vc_id: u8,
    pbn: u16,
    num_sdp_streams: u8,
    seqno: u8,
) -> Result<(), MstError> {
    let pbn_be = pbn.to_be_bytes();
    let req = [
        ReqId::AllocatePayload as u8,
        ((port_number & 0x0F) << 4) | (num_sdp_streams & 0x0F),
        vc_id & 0x7F,
        pbn_be[0],
        pbn_be[1],
    ];
    let mut rep = [0u8; 256];
    let len = send_sideband(aux, rad, false, true, seqno, &req, &mut rep)?;
    if len < 2 {
        return Err(MstError::Garbled);
    }
    Ok(())
}

/// Broadcasts `CLEAR_PAYLOAD_ID_TABLE` (0x14).
pub fn clear_payload_id_table(aux: &mut impl DpcdAux, seqno: u8) -> Result<(), MstError> {
    let mut rep = [0u8; 256];
    let _ = send_sideband(
        aux,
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
    aux: &mut impl DpcdAux,
    rad: MstRad,
    port_number: u8,
    out: &mut [u8; 256],
    seqno: &mut u8,
) -> Result<usize, MstError> {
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
        let len = send_sideband(aux, rad, false, false, *seqno, &req, &mut rep)?;
        *seqno ^= 1;
        if len < 3 + chunk {
            return Err(MstError::Garbled);
        }
        let n = rep[2] as usize;
        if n != chunk || 3 + n > len {
            return Err(MstError::Garbled);
        }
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
    aux: &mut impl DpcdAux,
) -> Result<Option<ConnStatusNotify>, MstError> {
    let mut irq = [0u8; 1];
    aux.dpcd_read(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &mut irq)?;
    if (irq[0] & dpcd::UP_REQ_MSG_RDY) == 0 {
        return Ok(None);
    }
    let mut raw = [0u8; 64];
    read_mailbox(aux, dpcd::UP_REQ, &mut raw[..16])?;
    let lct = (raw[0] >> 4) & 0x0F;
    let lcr = raw[0] & 0x0F;
    if lct == 0 || lcr >= lct {
        let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::UP_REQ_MSG_RDY]);
        return Err(MstError::Garbled);
    }
    let rad_bytes = ((lct - 1) as usize).div_ceil(2);
    let hdr_fixed = 3 + rad_bytes;
    let body_len_with_crc = (raw[1 + rad_bytes] & 0x3F) as usize;
    let total = hdr_fixed + body_len_with_crc;
    if !(2..=49).contains(&body_len_with_crc) || total > raw.len() {
        let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::UP_REQ_MSG_RDY]);
        return Err(MstError::Garbled);
    }
    if total > 16 {
        read_mailbox(aux, dpcd::UP_REQ + 16, &mut raw[16..total])?;
    }
    let _ = aux.dpcd_write(dpcd::DEVICE_SERVICE_IRQ_VECTOR, &[dpcd::UP_REQ_MSG_RDY]);
    let (sot, eot, body) = decode_sideband_chunk_ref(&raw[..total])?;
    if !sot || !eot || body.len() < 19 || (body[0] & 0x7F) != ReqId::ConnectionStatusNotify as u8 {
        return Err(MstError::Garbled);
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
        let _ = write_mailbox(aux, dpcd::UP_REP, &ack[..ack_len]);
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
    let scaled = (pixel_khz as u128) * (bpp as u128) * 1006u128;
    let pbn = scaled.div_ceil(6_750_000u128);
    if pbn > u16::MAX as u128 {
        u16::MAX
    } else if pbn == 0 && pixel_khz > 0 && bpp > 0 {
        1
    } else {
        pbn as u16
    }
}

/// Computes MTP time slots (`1..=63`) required for `pbn` on a link at `(link_rate_khz, lanes)`.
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

/// Verifies that a mode's full `pbn` fits within BOTH downstream `avail_pbn` and the
/// root link's `free_slots`. Never clamps `pbn` silently; refuses over-budget modes with
/// [`MstError::BandwidthExceeded`].
pub const fn check_mode_bandwidth(
    pixel_khz: u32,
    bpp: u32,
    avail_pbn: u16,
    free_slots: u8,
    link_rate_khz: u32,
    lanes: u8,
) -> Result<(u16, u8), MstError> {
    if pixel_khz == 0 || avail_pbn == 0 || free_slots == 0 {
        return Err(MstError::BandwidthExceeded);
    }
    let pbn = pbn_for_mode(pixel_khz, bpp);
    if pbn == 0 || pbn > avail_pbn {
        return Err(MstError::BandwidthExceeded);
    }
    let Some(slots) = required_vc_slots(pbn, link_rate_khz, lanes) else {
        return Err(MstError::BandwidthExceeded);
    };
    if slots > free_slots {
        return Err(MstError::BandwidthExceeded);
    }
    Ok((pbn, slots))
}

/// Selects the highest-bandwidth mode from `edid_modes` (falling back to
/// `fallback_mode` or `STANDARD_FALLBACK_MODES`) whose exact PBN and VC slot count fit
/// within `avail_pbn` and `free_slots`.
///
/// Returns `(chosen_mode, pbn, slots, fell_back)` or `Err(MstError::BandwidthExceeded)`
/// if no valid mode fits.
pub fn select_mode_with_fallback(
    edid_modes: &[MstMode],
    fallback_mode: MstMode,
    bpp: u32,
    avail_pbn: u16,
    free_slots: u8,
    link_rate_khz: u32,
    lanes: u8,
) -> Result<(MstMode, u16, u8, bool), MstError> {
    for (idx, mode) in edid_modes.iter().copied().enumerate() {
        if mode.pixel_khz == 0 {
            continue;
        }
        if let Ok((pbn, slots)) =
            check_mode_bandwidth(mode.pixel_khz, bpp, avail_pbn, free_slots, link_rate_khz, lanes)
        {
            return Ok((mode, pbn, slots, idx > 0));
        }
    }
    let preferred_px = edid_modes.first().map_or(0, |m| m.pixel_khz);
    if fallback_mode.pixel_khz > 0 && (preferred_px == 0 || fallback_mode.pixel_khz <= preferred_px) {
        if let Ok((pbn, slots)) = check_mode_bandwidth(
            fallback_mode.pixel_khz,
            bpp,
            avail_pbn,
            free_slots,
            link_rate_khz,
            lanes,
        ) {
            return Ok((fallback_mode, pbn, slots, preferred_px > 0));
        }
    }
    for mode in STANDARD_FALLBACK_MODES {
        if preferred_px > 0 && mode.pixel_khz >= preferred_px {
            continue;
        }
        if let Ok((pbn, slots)) =
            check_mode_bandwidth(mode.pixel_khz, bpp, avail_pbn, free_slots, link_rate_khz, lanes)
        {
            return Ok((mode, pbn, slots, preferred_px > 0));
        }
    }
    Err(MstError::BandwidthExceeded)
}

fn write_dpcd_payload(
    aux: &mut impl DpcdAux,
    vc_id: u8,
    start_slot: u8,
    slot_count: u8,
) -> Result<(), MstError> {
    aux.dpcd_write(dpcd::PAYLOAD_ALLOCATE_SET, &[vc_id, start_slot, slot_count])?;
    let mut st = [0u8; 1];
    for _ in 0..32 {
        aux.dpcd_read(dpcd::PAYLOAD_TABLE_UPDATE_STATUS, &mut st)?;
        if (st[0] & dpcd::PAYLOAD_TABLE_UPDATED) != 0 {
            let _ = aux.dpcd_write(
                dpcd::PAYLOAD_TABLE_UPDATE_STATUS,
                &[dpcd::PAYLOAD_TABLE_UPDATED],
            );
            return Ok(());
        }
    }
    Err(MstError::Timeout(dpcd::PAYLOAD_TABLE_UPDATE_STATUS))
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
    pub mode: MstMode,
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
        mode: MstMode::EMPTY,
    };
}

/// Zero-heap 64-slot VCPI allocator synchronized with sink DPCD `0x01C0` & `0x02C0`.
///
/// Maintains O(1) incremental slot counts, bitmask VC-ID allocation, direct
/// `vc_id -> entry` table lookups, and packed `u64` `(MstRad, port_number)` keys.
#[derive(Clone, Copy, Debug)]
pub struct VcpiTable {
    slots: [u8; TOTAL_VC_SLOTS],
    entries: [VcpiEntry; MAX_MST_STREAMS],
    vc_id_to_entry: [u8; TOTAL_VC_SLOTS],
    rad_port_keys: [u64; MAX_MST_STREAMS],
    vc_id_mask: u64,
    active_mask: u8,
    used_slots: u8,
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
            vc_id_to_entry: [u8::MAX; TOTAL_VC_SLOTS],
            rad_port_keys: [0; MAX_MST_STREAMS],
            vc_id_mask: 0,
            active_mask: 0,
            used_slots: 0,
        }
    }

    #[inline]
    pub const fn used_slots(&self) -> u8 {
        self.used_slots
    }

    #[inline]
    pub const fn free_slots(&self) -> u8 {
        USABLE_VC_SLOTS.saturating_sub(self.used_slots)
    }

    #[inline]
    pub const fn active_count(&self) -> usize {
        self.active_mask.count_ones() as usize
    }

    pub fn entries(&self) -> impl Iterator<Item = &VcpiEntry> {
        self.entries.iter().filter(|e| e.active)
    }

    /// O(1) lookup of an active VCPI allocation by `vc_id` (`1..=63`).
    #[inline]
    pub const fn get_by_vc_id(&self, vc_id: u8) -> Option<&VcpiEntry> {
        if vc_id == 0 || (vc_id as usize) >= TOTAL_VC_SLOTS {
            return None;
        }
        let idx = self.vc_id_to_entry[vc_id as usize] as usize;
        if idx < MAX_MST_STREAMS && self.entries[idx].active {
            Some(&self.entries[idx])
        } else {
            None
        }
    }

    /// O(1) lookup of the `vc_id` assigned to MTP time slot `slot` (`0` if unassigned/out-of-range).
    #[inline]
    pub const fn vc_id_at_slot(&self, slot: u8) -> u8 {
        if (slot as usize) < TOTAL_VC_SLOTS {
            self.slots[slot as usize]
        } else {
            0
        }
    }

    /// Direct read-only view of the 64-slot MTP payload map.
    #[inline]
    pub const fn slot_map(&self) -> &[u8; TOTAL_VC_SLOTS] {
        &self.slots
    }

    /// O(1) packed-key lookup of an active stream by `(rad, port_number)`.
    #[inline]
    pub fn find_by_rad_port(&self, rad: MstRad, port_number: u8) -> Option<&VcpiEntry> {
        let key = rad.port_key(port_number);
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.rad_port_keys[idx] == key {
                return Some(&self.entries[idx]);
            }
        }
        None
    }

    #[inline]
    const fn next_vc_id(&self) -> Option<u8> {
        let free = (!self.vc_id_mask) & !1u64;
        if free == 0 {
            None
        } else {
            Some(free.trailing_zeros() as u8)
        }
    }

    /// Allocates VCPI slots for a stream and updates DPCD `0x01C0`.
    pub fn allocate(
        &mut self,
        aux: &mut impl DpcdAux,
        rad: MstRad,
        port_number: u8,
        pbn: u16,
        slot_count: u8,
        pipe: Option<u32>,
    ) -> Result<VcpiEntry, MstError> {
        self.allocate_mode(
            aux,
            rad,
            port_number,
            pbn,
            slot_count,
            pipe,
            MstMode::EMPTY,
        )
    }

    /// Allocates VCPI slots with the negotiated [`MstMode`] attached to the entry.
    pub fn allocate_mode(
        &mut self,
        aux: &mut impl DpcdAux,
        rad: MstRad,
        port_number: u8,
        pbn: u16,
        slot_count: u8,
        pipe: Option<u32>,
        mode: MstMode,
    ) -> Result<VcpiEntry, MstError> {
        if slot_count == 0
            || slot_count > USABLE_VC_SLOTS
            || self.used_slots.saturating_add(slot_count) > USABLE_VC_SLOTS
        {
            return Err(MstError::BandwidthExceeded);
        }
        let all_entries_mask = ((1u16 << MAX_MST_STREAMS) - 1) as u8;
        let free_entries = (!self.active_mask) & all_entries_mask;
        if free_entries == 0 {
            return Err(MstError::NotSupported);
        }
        let slot_idx = free_entries.trailing_zeros() as usize;
        let vc_id = self.next_vc_id().ok_or(MstError::NotSupported)?;
        let start_slot = 1 + self.used_slots;

        write_dpcd_payload(aux, vc_id, start_slot, slot_count)?;
        self.slots[start_slot as usize..(start_slot + slot_count) as usize].fill(vc_id);
        let entry = VcpiEntry {
            active: true,
            vc_id,
            port_number,
            rad,
            start_slot,
            slot_count,
            pbn,
            pipe,
            mode,
        };
        self.entries[slot_idx] = entry;
        self.rad_port_keys[slot_idx] = rad.port_key(port_number);
        self.vc_id_to_entry[vc_id as usize] = slot_idx as u8;
        self.vc_id_mask |= 1u64 << vc_id;
        self.active_mask |= 1u8 << slot_idx;
        self.used_slots += slot_count;
        Ok(entry)
    }

    pub fn deallocate(&mut self, aux: &mut impl DpcdAux, vc_id: u8) -> Result<VcpiEntry, MstError> {
        if vc_id == 0 || (vc_id as usize) >= TOTAL_VC_SLOTS {
            return Err(MstError::BadArgument);
        }
        let idx = self.vc_id_to_entry[vc_id as usize] as usize;
        if idx >= MAX_MST_STREAMS || !self.entries[idx].active || self.entries[idx].vc_id != vc_id {
            return Err(MstError::BadArgument);
        }
        let removed = self.entries[idx];
        write_dpcd_payload(aux, vc_id, removed.start_slot, 0)?;
        self.entries[idx] = VcpiEntry::EMPTY;
        self.rad_port_keys[idx] = 0;
        self.vc_id_to_entry[vc_id as usize] = u8::MAX;
        self.vc_id_mask &= !(1u64 << vc_id);
        self.active_mask &= !(1u8 << idx);
        self.used_slots = self.used_slots.saturating_sub(removed.slot_count);
        self.compact(aux)?;
        Ok(removed)
    }

    fn compact(&mut self, aux: &mut impl DpcdAux) -> Result<(), MstError> {
        self.slots = [0; TOTAL_VC_SLOTS];
        let mut cursor = 1u8;
        let mut res = Ok(());
        for entry in &mut self.entries {
            if !entry.active {
                continue;
            }
            if res.is_ok() && entry.start_slot != cursor {
                match write_dpcd_payload(aux, entry.vc_id, cursor, entry.slot_count) {
                    Ok(()) => entry.start_slot = cursor,
                    Err(e) => res = Err(e),
                }
            }
            let start = entry.start_slot as usize;
            let end = (start + entry.slot_count as usize).min(TOTAL_VC_SLOTS);
            self.slots[start..end].fill(entry.vc_id);
            cursor = cursor.saturating_add(entry.slot_count);
        }
        res
    }

    pub fn clear_all(&mut self, aux: &mut impl DpcdAux) -> Result<(), MstError> {
        let res = write_dpcd_payload(aux, 0, 0, USABLE_VC_SLOTS);
        self.slots = [0; TOTAL_VC_SLOTS];
        self.entries = [VcpiEntry::EMPTY; MAX_MST_STREAMS];
        self.vc_id_to_entry = [u8::MAX; TOTAL_VC_SLOTS];
        self.rad_port_keys = [0; MAX_MST_STREAMS];
        self.vc_id_mask = 0;
        self.active_mask = 0;
        self.used_slots = 0;
        res
    }
}

/// High-level DP connector state under MST probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortMode {
    Disconnected,
    Sst,
    Mst,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_mode_bandwidth_refuses_over_budget_without_clamping() {
        // 4K60 CVT-RB = 533_250 kHz -> 1908 PBN -> 47 slots on HBR2 x4 (540_000 x 4).
        let pbn_4k60 = pbn_for_mode(533_250, 24);
        assert_eq!(required_vc_slots(pbn_4k60, 540_000, 4), Some(47));

        // Refuse when free_slots (16) < 47: must return Err(BandwidthExceeded).
        assert_eq!(
            check_mode_bandwidth(533_250, 24, 2500, 16, 540_000, 4),
            Err(MstError::BandwidthExceeded)
        );
        // Refuse when branch avail_pbn < mode PBN even if root slots exist.
        assert_eq!(
            check_mode_bandwidth(533_250, 24, 1000, 63, 540_000, 4),
            Err(MstError::BandwidthExceeded)
        );
    }

    #[test]
    fn two_4k60_monitors_on_hbr2_x4_falls_back_cleanly() {
        let m_4k60 = MstMode {
            width: 3840,
            height: 2160,
            refresh_mhz: 60_000,
            pixel_khz: 533_250,
        };
        let fallback_1080 = MstMode::F1920X1080_60;

        // First 4K60 monitor fits cleanly in 63 slots (47 slots used, 16 remaining).
        let (mode1, pbn1, slots1, fell1) =
            select_mode_with_fallback(&[m_4k60], fallback_1080, 24, 2560, 63, 540_000, 4).unwrap();
        assert_eq!(mode1, m_4k60);
        assert_eq!(slots1, 47);
        assert!(!fell1);
        assert!(pbn1 > 1800);

        let free_after_first = 63 - slots1; // 16 slots
        // Second 4K60 monitor needs 47 slots (> 16), 1440p60 needs 22 slots (> 16),
        // so it refuses 4K60/1440p60 and falls back cleanly to 1920x1080@60 (14 slots <= 16).
        let (mode2, _pbn2, slots2, fell2) = select_mode_with_fallback(
            &[m_4k60],
            fallback_1080,
            24,
            2560,
            free_after_first,
            540_000,
            4,
        )
        .unwrap();
        assert_eq!(mode2, MstMode::F1920X1080_60);
        assert_eq!(slots2, 14);
        assert!(fell2);
        assert!(slots1 + slots2 <= USABLE_VC_SLOTS);

        // With only 5 slots left (even 720p60 needs 7 slots on HBR2 x4), refuse cleanly.
        assert_eq!(
            select_mode_with_fallback(&[m_4k60], fallback_1080, 24, 2560, 5, 540_000, 4),
            Err(MstError::BandwidthExceeded)
        );
    }
}
