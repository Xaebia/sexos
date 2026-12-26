// SPDX-License-Identifier: GPL-3.0-only
//! RFC 9000 QUIC packet header and frame codec (sans-I/O, `no_std` + `alloc`).

use super::varint::{self, VarintError};
use alloc::vec::Vec;

/// QUIC version 1 (RFC 9000).
pub const QUIC_VERSION_1: u32 = 0x0000_0001;
/// Maximum QUIC connection ID length (RFC 9000 Section 17.2).
pub const MAX_CID_LEN: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuicError {
    Incomplete,
    Varint(VarintError),
    InvalidHeader,
    InvalidCidLength,
    UnknownFrame(u64),
    MalformedFrame,
}

impl From<VarintError> for QuicError {
    fn from(e: VarintError) -> Self {
        match e {
            VarintError::Incomplete => QuicError::Incomplete,
            other => QuicError::Varint(other),
        }
    }
}

#[inline]
fn decode_varint(input: &[u8], at: &mut usize) -> Result<u64, QuicError> {
    let rest = input.get(*at..).ok_or(QuicError::Incomplete)?;
    let (val, used) = varint::decode(rest)?;
    *at = at.checked_add(used).ok_or(QuicError::Incomplete)?;
    Ok(val)
}

#[inline]
fn take_u8(input: &[u8], at: &mut usize) -> Result<u8, QuicError> {
    let b = *input.get(*at).ok_or(QuicError::Incomplete)?;
    *at = at.checked_add(1).ok_or(QuicError::Incomplete)?;
    Ok(b)
}

#[inline]
fn take_slice<'a>(input: &'a [u8], at: &mut usize, len: usize) -> Result<&'a [u8], QuicError> {
    let end = at.checked_add(len).ok_or(QuicError::Incomplete)?;
    let slice = input.get(*at..end).ok_or(QuicError::Incomplete)?;
    *at = end;
    Ok(slice)
}

#[inline]
fn take_varint_slice<'a>(input: &'a [u8], at: &mut usize, len: u64) -> Result<&'a [u8], QuicError> {
    let remaining = input.len().saturating_sub(*at);
    if len > remaining as u64 {
        return Err(QuicError::Incomplete);
    }
    take_slice(input, at, len as usize)
}

#[inline]
fn decode_exact_varint(val: &[u8]) -> Result<u64, QuicError> {
    let (v, used) = varint::decode(val)?;
    if used != val.len() {
        return Err(QuicError::MalformedFrame);
    }
    Ok(v)
}

/// RFC 9000 Section 17.2 long packet types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongPacketType {
    Initial = 0,
    ZeroRtt = 1,
    Handshake = 2,
    Retry = 3,
}

impl LongPacketType {
    fn from_bits(bits: u8) -> Self {
        match bits & 0x03 {
            0 => Self::Initial,
            1 => Self::ZeroRtt,
            2 => Self::Handshake,
            _ => Self::Retry,
        }
    }
}

/// QUIC packet header (Long or Short, RFC 9000 Section 17).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PacketHeader {
    Long {
        packet_type: LongPacketType,
        version: u32,
        dcid: Vec<u8>,
        scid: Vec<u8>,
        /// Only present on Initial packets.
        token: Vec<u8>,
        /// Payload length (zero for Retry).
        payload_len: u64,
    },
    Short {
        spin: bool,
        key_phase: bool,
        dcid: Vec<u8>,
    },
}

impl PacketHeader {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), QuicError> {
        let start_len = out.len();
        let res = self.encode_inner(out);
        if res.is_err() {
            out.truncate(start_len);
        }
        res
    }

    fn encode_inner(&self, out: &mut Vec<u8>) -> Result<(), QuicError> {
        match self {
            PacketHeader::Long { packet_type, version, dcid, scid, token, payload_len } => {
                if dcid.len() > MAX_CID_LEN || scid.len() > MAX_CID_LEN {
                    return Err(QuicError::InvalidCidLength);
                }
                let first = 0x80 | 0x40 | ((*packet_type as u8) << 4);
                out.push(first);
                out.extend_from_slice(&version.to_be_bytes());
                out.push(dcid.len() as u8);
                out.extend_from_slice(dcid);
                out.push(scid.len() as u8);
                out.extend_from_slice(scid);
                if *packet_type == LongPacketType::Initial {
                    varint::encode(token.len() as u64, out)?;
                    out.extend_from_slice(token);
                }
                if *packet_type != LongPacketType::Retry {
                    varint::encode(*payload_len, out)?;
                }
                Ok(())
            }
            PacketHeader::Short { spin, key_phase, dcid } => {
                if dcid.len() > MAX_CID_LEN {
                    return Err(QuicError::InvalidCidLength);
                }
                let first = 0x40
                    | if *spin { 0x20 } else { 0 }
                    | if *key_phase { 0x04 } else { 0 };
                out.push(first);
                out.extend_from_slice(dcid);
                Ok(())
            }
        }
    }

    /// Decodes a QUIC packet header. `short_dcid_len` specifies the expected DCID length
    /// for 1-RTT short headers (RFC 9000 Section 17.3).
    pub fn decode(input: &[u8], short_dcid_len: usize) -> Result<(Self, usize), QuicError> {
        let mut at = 0usize;
        let first = take_u8(input, &mut at)?;
        // Fixed bit (0x40) must be set for QUIC v1 packets.
        if (first & 0x40) == 0 {
            return Err(QuicError::InvalidHeader);
        }
        if (first & 0x80) != 0 {
            if input.len() < 7 {
                return Err(QuicError::Incomplete);
            }
            let packet_type = LongPacketType::from_bits((first >> 4) & 0x03);
            let ver = take_slice(input, &mut at, 4)?;
            let version = u32::from_be_bytes([ver[0], ver[1], ver[2], ver[3]]);
            let dcid_len = take_u8(input, &mut at)? as usize;
            if dcid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let dcid = take_slice(input, &mut at, dcid_len)?.to_vec();
            let scid_len = take_u8(input, &mut at)? as usize;
            if scid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let scid = take_slice(input, &mut at, scid_len)?.to_vec();
            let mut token = Vec::new();
            if packet_type == LongPacketType::Initial {
                let tlen = decode_varint(input, &mut at)?;
                token = take_varint_slice(input, &mut at, tlen)?.to_vec();
            }
            let payload_len = if packet_type != LongPacketType::Retry {
                decode_varint(input, &mut at)?
            } else {
                0
            };
            Ok((PacketHeader::Long { packet_type, version, dcid, scid, token, payload_len }, at))
        } else {
            if short_dcid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let dcid = take_slice(input, &mut at, short_dcid_len)?.to_vec();
            Ok((
                PacketHeader::Short {
                    spin: (first & 0x20) != 0,
                    key_phase: (first & 0x04) != 0,
                    dcid,
                },
                at,
            ))
        }
    }
}

/// Core RFC 9000 QUIC transport frames needed for HTTP/3 over QUIC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuicFrame {
    Padding,
    Ping,
    Ack {
        largest_acked: u64,
        ack_delay: u64,
        first_ack_range: u64,
        /// Additional `(gap, ack_range_length)` pairs.
        ranges: Vec<(u64, u64)>,
    },
    Crypto {
        offset: u64,
        data: Vec<u8>,
    },
    Stream {
        stream_id: u64,
        offset: u64,
        fin: bool,
        data: Vec<u8>,
    },
    MaxData {
        max_data: u64,
    },
    MaxStreamData {
        stream_id: u64,
        max_stream_data: u64,
    },
    ConnectionClose {
        is_app: bool,
        error_code: u64,
        frame_type: Option<u64>,
        reason: Vec<u8>,
    },
    HandshakeDone,
    NewToken {
        token: Vec<u8>,
    },
    NewConnectionId {
        sequence: u64,
        retire_prior_to: u64,
        cid: Vec<u8>,
        stateless_reset_token: [u8; 16],
    },
    RetireConnectionId {
        sequence: u64,
    },
    PathChallenge {
        data: [u8; 8],
    },
    PathResponse {
        data: [u8; 8],
    },
    ResetStream {
        stream_id: u64,
        error_code: u64,
        final_size: u64,
    },
    StopSending {
        stream_id: u64,
        error_code: u64,
    },
    MaxStreams {
        bidi: bool,
        max_streams: u64,
    },
    Blocked {
        kind: u64,
        limit: u64,
    },
}

impl QuicFrame {
    pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), QuicError> {
        let start_len = out.len();
        let res = self.encode_inner(out);
        if res.is_err() {
            out.truncate(start_len);
        }
        res
    }

    fn encode_inner(&self, out: &mut Vec<u8>) -> Result<(), QuicError> {
        match self {
            QuicFrame::Padding => {
                out.push(0x00);
            }
            QuicFrame::Ping => {
                out.push(0x01);
            }
            QuicFrame::Ack { largest_acked, ack_delay, first_ack_range, ranges } => {
                out.push(0x02);
                varint::encode(*largest_acked, out)?;
                varint::encode(*ack_delay, out)?;
                varint::encode(ranges.len() as u64, out)?;
                varint::encode(*first_ack_range, out)?;
                for &(gap, len) in ranges {
                    varint::encode(gap, out)?;
                    varint::encode(len, out)?;
                }
            }
            QuicFrame::Crypto { offset, data } => {
                out.push(0x06);
                varint::encode(*offset, out)?;
                varint::encode(data.len() as u64, out)?;
                out.extend_from_slice(data);
            }
            QuicFrame::Stream { stream_id, offset, fin, data } => {
                let mut kind = 0x08u8 | 0x02; // Always include LEN bit so frames are self-delimiting.
                if *offset != 0 {
                    kind |= 0x04;
                }
                if *fin {
                    kind |= 0x01;
                }
                out.push(kind);
                varint::encode(*stream_id, out)?;
                if *offset != 0 {
                    varint::encode(*offset, out)?;
                }
                varint::encode(data.len() as u64, out)?;
                out.extend_from_slice(data);
            }
            QuicFrame::MaxData { max_data } => {
                out.push(0x10);
                varint::encode(*max_data, out)?;
            }
            QuicFrame::MaxStreamData { stream_id, max_stream_data } => {
                out.push(0x11);
                varint::encode(*stream_id, out)?;
                varint::encode(*max_stream_data, out)?;
            }
            QuicFrame::ConnectionClose { is_app, error_code, frame_type, reason } => {
                out.push(if *is_app { 0x1D } else { 0x1C });
                varint::encode(*error_code, out)?;
                if !*is_app {
                    varint::encode(frame_type.unwrap_or(0), out)?;
                }
                varint::encode(reason.len() as u64, out)?;
                out.extend_from_slice(reason);
            }
            QuicFrame::HandshakeDone => out.push(0x1E),
            QuicFrame::NewToken { token } => {
                out.push(0x07);
                varint::encode(token.len() as u64, out)?;
                out.extend_from_slice(token);
            }
            QuicFrame::NewConnectionId { sequence, retire_prior_to, cid, stateless_reset_token } => {
                if cid.is_empty() || cid.len() > MAX_CID_LEN {
                    return Err(QuicError::InvalidCidLength);
                }
                if *retire_prior_to > *sequence {
                    return Err(QuicError::MalformedFrame);
                }
                out.push(0x18);
                varint::encode(*sequence, out)?;
                varint::encode(*retire_prior_to, out)?;
                out.push(cid.len() as u8);
                out.extend_from_slice(cid);
                out.extend_from_slice(stateless_reset_token);
            }
            QuicFrame::RetireConnectionId { sequence } => {
                out.push(0x19);
                varint::encode(*sequence, out)?;
            }
            QuicFrame::PathChallenge { data } => {
                out.push(0x1A);
                out.extend_from_slice(data);
            }
            QuicFrame::PathResponse { data } => {
                out.push(0x1B);
                out.extend_from_slice(data);
            }
            QuicFrame::ResetStream { stream_id, error_code, final_size } => {
                out.push(0x04);
                varint::encode(*stream_id, out)?;
                varint::encode(*error_code, out)?;
                varint::encode(*final_size, out)?;
            }
            QuicFrame::StopSending { stream_id, error_code } => {
                out.push(0x05);
                varint::encode(*stream_id, out)?;
                varint::encode(*error_code, out)?;
            }
            QuicFrame::MaxStreams { bidi, max_streams } => {
                out.push(if *bidi { 0x12 } else { 0x13 });
                varint::encode(*max_streams, out)?;
            }
            QuicFrame::Blocked { kind, limit } => match *kind {
                0x14 | 0x16 | 0x17 => {
                    varint::encode(*kind, out)?;
                    varint::encode(*limit, out)?;
                }
                0x15 => {
                    varint::encode(*kind, out)?;
                    varint::encode(0, out)?;
                    varint::encode(*limit, out)?;
                }
                other => return Err(QuicError::UnknownFrame(other)),
            },
        }
        Ok(())
    }

    pub fn decode(input: &[u8]) -> Result<(Self, usize), QuicError> {
        let mut at = 0usize;
        let kind = decode_varint(input, &mut at)?;
        match kind {
            0x00 => Ok((QuicFrame::Padding, at)),
            0x01 => Ok((QuicFrame::Ping, at)),
            0x02 | 0x03 => {
                let largest_acked = decode_varint(input, &mut at)?;
                let ack_delay = decode_varint(input, &mut at)?;
                let range_count = decode_varint(input, &mut at)?;
                if range_count > 64 {
                    return Err(QuicError::MalformedFrame);
                }
                let first_ack_range = decode_varint(input, &mut at)?;
                let mut smallest = largest_acked
                    .checked_sub(first_ack_range)
                    .ok_or(QuicError::MalformedFrame)?;
                let cap = (range_count as usize).min(input.len().saturating_sub(at) / 2);
                let mut ranges = Vec::with_capacity(cap);
                for _ in 0..range_count {
                    let gap = decode_varint(input, &mut at)?;
                    let len = decode_varint(input, &mut at)?;
                    let range_largest = gap
                        .checked_add(2)
                        .and_then(|delta| smallest.checked_sub(delta))
                        .ok_or(QuicError::MalformedFrame)?;
                    smallest = range_largest
                        .checked_sub(len)
                        .ok_or(QuicError::MalformedFrame)?;
                    ranges.push((gap, len));
                }
                if kind == 0x03 {
                    // Skip 3 ECN count varints (ECT0, ECT1, ECN-CE).
                    for _ in 0..3 {
                        let _ = decode_varint(input, &mut at)?;
                    }
                }
                Ok((QuicFrame::Ack { largest_acked, ack_delay, first_ack_range, ranges }, at))
            }
            0x06 => {
                let offset = decode_varint(input, &mut at)?;
                let len = decode_varint(input, &mut at)?;
                let data = take_varint_slice(input, &mut at, len)?.to_vec();
                if offset.checked_add(len).map_or(true, |end| end > varint::MAX_VARINT) {
                    return Err(QuicError::MalformedFrame);
                }
                Ok((QuicFrame::Crypto { offset, data }, at))
            }
            0x08..=0x0F => {
                let has_off = (kind & 0x04) != 0;
                let has_len = (kind & 0x02) != 0;
                let fin = (kind & 0x01) != 0;
                let stream_id = decode_varint(input, &mut at)?;
                let offset = if has_off {
                    decode_varint(input, &mut at)?
                } else {
                    0
                };
                let data = if has_len {
                    let len = decode_varint(input, &mut at)?;
                    take_varint_slice(input, &mut at, len)?.to_vec()
                } else {
                    let slice = input.get(at..).ok_or(QuicError::Incomplete)?;
                    at = input.len();
                    slice.to_vec()
                };
                if offset
                    .checked_add(data.len() as u64)
                    .map_or(true, |end| end > varint::MAX_VARINT)
                {
                    return Err(QuicError::MalformedFrame);
                }
                Ok((QuicFrame::Stream { stream_id, offset, fin, data }, at))
            }
            0x10 => {
                let max_data = decode_varint(input, &mut at)?;
                Ok((QuicFrame::MaxData { max_data }, at))
            }
            0x11 => {
                let stream_id = decode_varint(input, &mut at)?;
                let max_stream_data = decode_varint(input, &mut at)?;
                Ok((QuicFrame::MaxStreamData { stream_id, max_stream_data }, at))
            }
            0x1C | 0x1D => {
                let is_app = kind == 0x1D;
                let error_code = decode_varint(input, &mut at)?;
                let frame_type = if !is_app {
                    Some(decode_varint(input, &mut at)?)
                } else {
                    None
                };
                let reason_len = decode_varint(input, &mut at)?;
                let reason = take_varint_slice(input, &mut at, reason_len)?.to_vec();
                Ok((QuicFrame::ConnectionClose { is_app, error_code, frame_type, reason }, at))
            }
            0x04 => {
                let stream_id = decode_varint(input, &mut at)?;
                let error_code = decode_varint(input, &mut at)?;
                let final_size = decode_varint(input, &mut at)?;
                Ok((QuicFrame::ResetStream { stream_id, error_code, final_size }, at))
            }
            0x05 => {
                let stream_id = decode_varint(input, &mut at)?;
                let error_code = decode_varint(input, &mut at)?;
                Ok((QuicFrame::StopSending { stream_id, error_code }, at))
            }
            0x07 => {
                let tlen = decode_varint(input, &mut at)?;
                let token = take_varint_slice(input, &mut at, tlen)?.to_vec();
                Ok((QuicFrame::NewToken { token }, at))
            }
            0x12 | 0x13 => {
                let max_streams = decode_varint(input, &mut at)?;
                Ok((QuicFrame::MaxStreams { bidi: kind == 0x12, max_streams }, at))
            }
            0x14 | 0x16 | 0x17 => {
                let limit = decode_varint(input, &mut at)?;
                Ok((QuicFrame::Blocked { kind, limit }, at))
            }
            0x15 => {
                let _stream_id = decode_varint(input, &mut at)?;
                let limit = decode_varint(input, &mut at)?;
                Ok((QuicFrame::Blocked { kind, limit }, at))
            }
            0x18 => {
                let sequence = decode_varint(input, &mut at)?;
                let retire_prior_to = decode_varint(input, &mut at)?;
                if retire_prior_to > sequence {
                    return Err(QuicError::MalformedFrame);
                }
                let cid_len = take_u8(input, &mut at)? as usize;
                if cid_len == 0 || cid_len > MAX_CID_LEN {
                    return Err(QuicError::InvalidCidLength);
                }
                let cid = take_slice(input, &mut at, cid_len)?.to_vec();
                let tok = take_slice(input, &mut at, 16)?;
                let mut stateless_reset_token = [0u8; 16];
                stateless_reset_token.copy_from_slice(tok);
                Ok((QuicFrame::NewConnectionId { sequence, retire_prior_to, cid, stateless_reset_token }, at))
            }
            0x19 => {
                let sequence = decode_varint(input, &mut at)?;
                Ok((QuicFrame::RetireConnectionId { sequence }, at))
            }
            0x1A | 0x1B => {
                let slice = take_slice(input, &mut at, 8)?;
                let mut data = [0u8; 8];
                data.copy_from_slice(slice);
                Ok((
                    if kind == 0x1A {
                        QuicFrame::PathChallenge { data }
                    } else {
                        QuicFrame::PathResponse { data }
                    },
                    at,
                ))
            }
            0x1E => Ok((QuicFrame::HandshakeDone, at)),
            other => Err(QuicError::UnknownFrame(other)),
        }
    }
}

/// RFC 9000 Section 18 QUIC Transport Parameters carried in TLS extension `0x0039`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportParams {
    pub initial_scid: Vec<u8>,
    pub original_dcid: Option<Vec<u8>>,
    pub max_idle_timeout_ms: u64,
    pub max_udp_payload_size: u64,
    pub initial_max_data: u64,
    pub initial_max_stream_data_bidi_local: u64,
    pub initial_max_stream_data_bidi_remote: u64,
    pub initial_max_stream_data_uni: u64,
    pub initial_max_streams_bidi: u64,
    pub initial_max_streams_uni: u64,
    pub disable_active_migration: bool,
}

impl Default for TransportParams {
    fn default() -> Self {
        Self {
            initial_scid: Vec::new(),
            original_dcid: None,
            max_idle_timeout_ms: 30_000,
            max_udp_payload_size: 1452,
            initial_max_data: 4 << 20,
            initial_max_stream_data_bidi_local: 1 << 20,
            initial_max_stream_data_bidi_remote: 1 << 20,
            initial_max_stream_data_uni: 512 << 10,
            initial_max_streams_bidi: 64,
            initial_max_streams_uni: 16,
            disable_active_migration: true,
        }
    }
}

impl TransportParams {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let push_varint_param = |id: u64, val: u64, buf: &mut Vec<u8>| {
            let mut vbuf = Vec::new();
            let _ = varint::encode(val.min(varint::MAX_VARINT), &mut vbuf);
            let _ = varint::encode(id, buf);
            let _ = varint::encode(vbuf.len() as u64, buf);
            buf.extend_from_slice(&vbuf);
        };
        if let Some(odcid) = &self.original_dcid {
            let _ = varint::encode(0x00, &mut out);
            let _ = varint::encode(odcid.len() as u64, &mut out);
            out.extend_from_slice(odcid);
        }
        push_varint_param(0x01, self.max_idle_timeout_ms, &mut out);
        push_varint_param(0x03, self.max_udp_payload_size, &mut out);
        push_varint_param(0x04, self.initial_max_data, &mut out);
        push_varint_param(0x05, self.initial_max_stream_data_bidi_local, &mut out);
        push_varint_param(0x06, self.initial_max_stream_data_bidi_remote, &mut out);
        push_varint_param(0x07, self.initial_max_stream_data_uni, &mut out);
        push_varint_param(0x08, self.initial_max_streams_bidi, &mut out);
        push_varint_param(0x09, self.initial_max_streams_uni, &mut out);
        if self.disable_active_migration {
            let _ = varint::encode(0x0C, &mut out);
            let _ = varint::encode(0, &mut out);
        }
        let _ = varint::encode(0x0F, &mut out);
        let _ = varint::encode(self.initial_scid.len() as u64, &mut out);
        out.extend_from_slice(&self.initial_scid);
        out
    }

    pub fn decode(input: &[u8]) -> Result<Self, QuicError> {
        let mut p = Self {
            max_idle_timeout_ms: 0,
            max_udp_payload_size: 65527,
            initial_max_data: 0,
            initial_max_stream_data_bidi_local: 0,
            initial_max_stream_data_bidi_remote: 0,
            initial_max_stream_data_uni: 0,
            initial_max_streams_bidi: 0,
            initial_max_streams_uni: 0,
            disable_active_migration: false,
            ..Self::default()
        };
        let mut at = 0usize;
        while at < input.len() {
            let id = decode_varint(input, &mut at)?;
            let len = decode_varint(input, &mut at)?;
            let val = take_varint_slice(input, &mut at, len)?;
            match id {
                0x00 => {
                    if val.len() > MAX_CID_LEN {
                        return Err(QuicError::InvalidCidLength);
                    }
                    p.original_dcid = Some(val.to_vec());
                }
                0x01 => p.max_idle_timeout_ms = decode_exact_varint(val)?,
                0x03 => p.max_udp_payload_size = decode_exact_varint(val)?,
                0x04 => p.initial_max_data = decode_exact_varint(val)?,
                0x05 => p.initial_max_stream_data_bidi_local = decode_exact_varint(val)?,
                0x06 => p.initial_max_stream_data_bidi_remote = decode_exact_varint(val)?,
                0x07 => p.initial_max_stream_data_uni = decode_exact_varint(val)?,
                0x08 => p.initial_max_streams_bidi = decode_exact_varint(val)?,
                0x09 => p.initial_max_streams_uni = decode_exact_varint(val)?,
                0x0C => {
                    if !val.is_empty() {
                        return Err(QuicError::MalformedFrame);
                    }
                    p.disable_active_migration = true;
                }
                0x0F => {
                    if val.len() > MAX_CID_LEN {
                        return Err(QuicError::InvalidCidLength);
                    }
                    p.initial_scid = val.to_vec();
                }
                _ => {}
            }
        }
        Ok(p)
    }
}

/// Decodes a truncated QUIC packet number relative to `largest_pn` (RFC 9000 Appendix A.3).
pub fn decode_packet_number(largest_pn: u64, truncated_pn: u64, pn_nbits: usize) -> u64 {
    let expected_pn = largest_pn.wrapping_add(1);
    if pn_nbits == 0 {
        return expected_pn;
    }
    if pn_nbits >= 62 {
        return truncated_pn & varint::MAX_VARINT;
    }
    let pn_win = 1u64 << pn_nbits;
    let pn_hwin = pn_win / 2;
    let pn_mask = pn_win - 1;
    let candidate_pn = (expected_pn & !pn_mask) | (truncated_pn & pn_mask);
    if expected_pn.checked_sub(pn_hwin).is_some_and(|bound| candidate_pn <= bound)
        && candidate_pn < (1u64 << 62) - pn_win
    {
        candidate_pn + pn_win
    } else if candidate_pn.checked_sub(pn_hwin).is_some_and(|v| v > expected_pn)
        && candidate_pn >= pn_win
    {
        candidate_pn - pn_win
    } else {
        candidate_pn
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn ack_range_count_boundary_64_accepted_and_65_rejected() {
        // 64 additional ranges: largest=200, first=0, 64x (gap=0, len=0) -> smallest=72.
        let ranges_64 = vec![(0u64, 0u64); 64];
        let ack64 = QuicFrame::Ack {
            largest_acked: 200,
            ack_delay: 5,
            first_ack_range: 0,
            ranges: ranges_64,
        };
        let mut wire = Vec::new();
        ack64.encode(&mut wire).unwrap();
        assert_eq!(QuicFrame::decode(&wire), Ok((ack64, wire.len())));

        // 65 additional ranges must be rejected with MalformedFrame.
        let ack65 = QuicFrame::Ack {
            largest_acked: 200,
            ack_delay: 5,
            first_ack_range: 0,
            ranges: vec![(0u64, 0u64); 65],
        };
        wire.clear();
        ack65.encode(&mut wire).unwrap();
        assert_eq!(QuicFrame::decode(&wire), Err(QuicError::MalformedFrame));

        // Truncated ACK claiming range_count = 64 with no range bytes must return Incomplete.
        let mut trunc = vec![0x02];
        varint::encode(200, &mut trunc).unwrap();
        varint::encode(0, &mut trunc).unwrap();
        varint::encode(64, &mut trunc).unwrap();
        varint::encode(0, &mut trunc).unwrap();
        assert_eq!(QuicFrame::decode(&trunc), Err(QuicError::Incomplete));

        // ACK_ECN (0x03) with 3 ECN counts succeeds; truncated ECN counts fail with Incomplete.
        let mut ecn = vec![0x03, 10, 0, 0, 2, 1, 2, 3];
        assert_eq!(
            QuicFrame::decode(&ecn),
            Ok((
                QuicFrame::Ack {
                    largest_acked: 10,
                    ack_delay: 0,
                    first_ack_range: 2,
                    ranges: Vec::new(),
                },
                ecn.len()
            ))
        );
        ecn.pop();
        assert_eq!(QuicFrame::decode(&ecn), Err(QuicError::Incomplete));
    }

    #[test]
    fn ack_range_underflow_rejected() {
        // first_ack_range > largest_acked -> MalformedFrame.
        let mut wire = Vec::new();
        QuicFrame::Ack {
            largest_acked: 5,
            ack_delay: 0,
            first_ack_range: 6,
            ranges: Vec::new(),
        }
        .encode(&mut wire)
        .unwrap();
        assert_eq!(QuicFrame::decode(&wire), Err(QuicError::MalformedFrame));

        // gap + 2 > smallest (largest=1, first=0 -> smallest=1; gap=0 needs 2) -> MalformedFrame.
        wire.clear();
        QuicFrame::Ack {
            largest_acked: 1,
            ack_delay: 0,
            first_ack_range: 0,
            ranges: vec![(0, 0)],
        }
        .encode(&mut wire)
        .unwrap();
        assert_eq!(QuicFrame::decode(&wire), Err(QuicError::MalformedFrame));

        // gap = MAX_VARINT (tests gap.checked_add(2) / subtraction) -> MalformedFrame.
        wire.clear();
        QuicFrame::Ack {
            largest_acked: 100,
            ack_delay: 0,
            first_ack_range: 0,
            ranges: vec![(varint::MAX_VARINT, 0)],
        }
        .encode(&mut wire)
        .unwrap();
        assert_eq!(QuicFrame::decode(&wire), Err(QuicError::MalformedFrame));

        // ack_range_len > range_largest (largest=10, first=5 -> smallest=5, gap=0 -> range_largest=3 < 4).
        wire.clear();
        QuicFrame::Ack {
            largest_acked: 10,
            ack_delay: 0,
            first_ack_range: 5,
            ranges: vec![(0, 4)],
        }
        .encode(&mut wire)
        .unwrap();
        assert_eq!(QuicFrame::decode(&wire), Err(QuicError::MalformedFrame));

        // Exact zero floor (largest=2, first=0 -> smallest=2; gap=0 -> range_largest=0, len=0 -> 0) is valid.
        wire.clear();
        let edge_ok = QuicFrame::Ack {
            largest_acked: 2,
            ack_delay: 0,
            first_ack_range: 0,
            ranges: vec![(0, 0)],
        };
        edge_ok.encode(&mut wire).unwrap();
        assert_eq!(QuicFrame::decode(&wire), Ok((edge_ok, wire.len())));
    }

    #[test]
    fn packet_header_decode_huge_lengths_and_bounds_never_panic() {
        // Initial packet with 62-bit max varint token length = (1 << 62) - 1.
        let mut init_huge_tok = vec![
            0xC0, // Long header, fixed bit set, Initial (type 0)
            0x00, 0x00, 0x00, 0x01, // QUIC v1
            0x00, // dcid_len = 0
            0x00, // scid_len = 0
        ];
        varint::encode(varint::MAX_VARINT, &mut init_huge_tok).unwrap();
        assert_eq!(PacketHeader::decode(&init_huge_tok, 0), Err(QuicError::Incomplete));

        // Truncated DCID and SCID slices.
        assert_eq!(
            PacketHeader::decode(&[0xC0, 0, 0, 0, 1, 8, 1, 2], 0),
            Err(QuicError::Incomplete)
        );
        assert_eq!(
            PacketHeader::decode(&[0xC0, 0, 0, 0, 1, 0, 8, 1, 2], 0),
            Err(QuicError::Incomplete)
        );

        // Short header with huge short_dcid_len (would overflow `1 + usize::MAX` if unchecked).
        assert_eq!(PacketHeader::decode(&[0x40, 1, 2], usize::MAX), Err(QuicError::InvalidCidLength));
        assert_eq!(PacketHeader::decode(&[0x40, 1, 2], MAX_CID_LEN + 1), Err(QuicError::InvalidCidLength));
        assert_eq!(PacketHeader::decode(&[0x40, 1, 2], MAX_CID_LEN), Err(QuicError::Incomplete));

        // Fixed bit unset -> InvalidHeader.
        assert_eq!(PacketHeader::decode(&[0x80, 0, 0, 0, 1, 0, 0], 0), Err(QuicError::InvalidHeader));
    }

    #[test]
    fn frame_decode_huge_varint_lengths_return_incomplete_without_panic() {
        let max_v = varint::MAX_VARINT;

        // CRYPTO (0x06) with len = (1 << 62) - 1.
        let mut crypto = vec![0x06];
        varint::encode(0, &mut crypto).unwrap();
        varint::encode(max_v, &mut crypto).unwrap();
        assert_eq!(QuicFrame::decode(&crypto), Err(QuicError::Incomplete));

        // STREAM with LEN bit (0x0A) and OFF+LEN bits (0x0E) with len = (1 << 62) - 1.
        let mut stream_len = vec![0x0A];
        varint::encode(4, &mut stream_len).unwrap();
        varint::encode(max_v, &mut stream_len).unwrap();
        assert_eq!(QuicFrame::decode(&stream_len), Err(QuicError::Incomplete));

        let mut stream_off_len = vec![0x0E];
        varint::encode(4, &mut stream_off_len).unwrap();
        varint::encode(16, &mut stream_off_len).unwrap();
        varint::encode(max_v, &mut stream_off_len).unwrap();
        assert_eq!(QuicFrame::decode(&stream_off_len), Err(QuicError::Incomplete));

        // CONNECTION_CLOSE transport (0x1C) and application (0x1D) with reason_len = (1 << 62) - 1.
        let mut cc_transport = vec![0x1C];
        varint::encode(0x0A, &mut cc_transport).unwrap();
        varint::encode(0x06, &mut cc_transport).unwrap();
        varint::encode(max_v, &mut cc_transport).unwrap();
        assert_eq!(QuicFrame::decode(&cc_transport), Err(QuicError::Incomplete));

        let mut cc_app = vec![0x1D];
        varint::encode(0x0100, &mut cc_app).unwrap();
        varint::encode(max_v, &mut cc_app).unwrap();
        assert_eq!(QuicFrame::decode(&cc_app), Err(QuicError::Incomplete));

        // NEW_TOKEN (0x07) with tlen = (1 << 62) - 1.
        let mut new_tok = vec![0x07];
        varint::encode(max_v, &mut new_tok).unwrap();
        assert_eq!(QuicFrame::decode(&new_tok), Err(QuicError::Incomplete));

        // CRYPTO and STREAM with offset = MAX_VARINT and 1 byte payload -> offset + len > MAX_VARINT.
        let mut crypto_ovf = vec![0x06];
        varint::encode(max_v, &mut crypto_ovf).unwrap();
        varint::encode(1, &mut crypto_ovf).unwrap();
        crypto_ovf.push(0xAA);
        assert_eq!(QuicFrame::decode(&crypto_ovf), Err(QuicError::MalformedFrame));

        let mut stream_ovf = vec![0x0E];
        varint::encode(0, &mut stream_ovf).unwrap();
        varint::encode(max_v, &mut stream_ovf).unwrap();
        varint::encode(1, &mut stream_ovf).unwrap();
        stream_ovf.push(0xBB);
        assert_eq!(QuicFrame::decode(&stream_ovf), Err(QuicError::MalformedFrame));
    }

    #[test]
    fn new_connection_id_and_path_frames_validation_and_bounds() {
        let valid_ncid = QuicFrame::NewConnectionId {
            sequence: 2,
            retire_prior_to: 1,
            cid: vec![1, 2, 3, 4],
            stateless_reset_token: [0x55; 16],
        };
        let mut wire = Vec::new();
        valid_ncid.encode(&mut wire).unwrap();
        assert_eq!(QuicFrame::decode(&wire), Ok((valid_ncid, wire.len())));

        // Empty CID and oversized CID (including 256, which would truncate via `as u8`) rejected.
        for bad_len in [0usize, MAX_CID_LEN + 1, 256] {
            let bad = QuicFrame::NewConnectionId {
                sequence: 1,
                retire_prior_to: 0,
                cid: vec![0xAA; bad_len],
                stateless_reset_token: [0; 16],
            };
            let mut out = vec![0x99];
            assert_eq!(bad.encode(&mut out), Err(QuicError::InvalidCidLength));
            assert_eq!(out, vec![0x99]);
        }

        // Decode rejects cid_len = 0 and cid_len = 21.
        let mut raw_zero_cid = vec![0x18, 1, 0, 0];
        raw_zero_cid.extend_from_slice(&[0u8; 16]);
        assert_eq!(QuicFrame::decode(&raw_zero_cid), Err(QuicError::InvalidCidLength));

        let mut raw_big_cid = vec![0x18, 1, 0, 21];
        raw_big_cid.extend_from_slice(&[0u8; 37]);
        assert_eq!(QuicFrame::decode(&raw_big_cid), Err(QuicError::InvalidCidLength));

        // retire_prior_to > sequence rejected on both encode and decode.
        let bad_retire = QuicFrame::NewConnectionId {
            sequence: 1,
            retire_prior_to: 2,
            cid: vec![1, 2],
            stateless_reset_token: [0; 16],
        };
        let mut out = Vec::new();
        assert_eq!(bad_retire.encode(&mut out), Err(QuicError::MalformedFrame));
        assert!(out.is_empty());

        let mut raw_bad_retire = vec![0x18, 1, 2, 2, 0xAA, 0xBB];
        raw_bad_retire.extend_from_slice(&[0u8; 16]);
        assert_eq!(QuicFrame::decode(&raw_bad_retire), Err(QuicError::MalformedFrame));

        // Truncated stateless reset token & PathChallenge/PathResponse.
        assert_eq!(QuicFrame::decode(&[0x18, 1, 0, 2, 1, 2, 0, 0]), Err(QuicError::Incomplete));
        assert_eq!(QuicFrame::decode(&[0x1A, 1, 2, 3]), Err(QuicError::Incomplete));
        assert_eq!(QuicFrame::decode(&[0x1B, 1, 2, 3, 4, 5, 6, 7]), Err(QuicError::Incomplete));
    }

    #[test]
    fn encode_is_transactional_and_blocked_roundtrips() {
        let mut out = vec![0xDE, 0xAD];
        let bad_hdr = PacketHeader::Long {
            packet_type: LongPacketType::Initial,
            version: QUIC_VERSION_1,
            dcid: vec![1, 2],
            scid: vec![3, 4],
            token: Vec::new(),
            payload_len: varint::MAX_VARINT + 1,
        };
        assert_eq!(bad_hdr.encode(&mut out), Err(QuicError::Varint(VarintError::Overflow)));
        assert_eq!(out, vec![0xDE, 0xAD]);

        let bad_frame = QuicFrame::MaxData { max_data: varint::MAX_VARINT + 1 };
        assert_eq!(bad_frame.encode(&mut out), Err(QuicError::Varint(VarintError::Overflow)));
        assert_eq!(out, vec![0xDE, 0xAD]);

        for kind in [0x14u64, 0x15, 0x16, 0x17] {
            let f = QuicFrame::Blocked { kind, limit: 4096 };
            let mut buf = Vec::new();
            f.encode(&mut buf).unwrap();
            assert_eq!(QuicFrame::decode(&buf), Ok((f, buf.len())));
        }
        let mut buf = Vec::new();
        assert_eq!(
            QuicFrame::Blocked { kind: 0x06, limit: 1 }.encode(&mut buf),
            Err(QuicError::UnknownFrame(0x06))
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn transport_params_decode_huge_len_and_validation() {
        let tp = TransportParams {
            initial_scid: vec![1, 2, 3, 4],
            original_dcid: Some(vec![5, 6, 7, 8]),
            ..TransportParams::default()
        };
        let wire = tp.encode();
        assert_eq!(TransportParams::decode(&wire), Ok(tp));

        // Huge 62-bit varint param length must return Incomplete with zero panic/OOM.
        let mut huge = Vec::new();
        varint::encode(0x01, &mut huge).unwrap();
        varint::encode(varint::MAX_VARINT, &mut huge).unwrap();
        assert_eq!(TransportParams::decode(&huge), Err(QuicError::Incomplete));

        // Trailing bytes inside an integer parameter must be rejected.
        assert_eq!(
            TransportParams::decode(&[0x01, 0x02, 0x05, 0x00]),
            Err(QuicError::MalformedFrame)
        );

        // Non-empty disable_active_migration (0x0C) must be rejected.
        assert_eq!(
            TransportParams::decode(&[0x0C, 0x01, 0x00]),
            Err(QuicError::MalformedFrame)
        );

        // Oversized CID (> 20 bytes) in 0x00 or 0x0F rejected.
        let mut bad_cid = vec![0x0F, 21];
        bad_cid.extend_from_slice(&[0xAB; 21]);
        assert_eq!(TransportParams::decode(&bad_cid), Err(QuicError::InvalidCidLength));

        // Encoding values > MAX_VARINT clamps cleanly so the output still decodes.
        let clamped = TransportParams {
            max_idle_timeout_ms: u64::MAX,
            ..TransportParams::default()
        };
        let dec = TransportParams::decode(&clamped.encode()).unwrap();
        assert_eq!(dec.max_idle_timeout_ms, varint::MAX_VARINT);
    }

    #[test]
    fn decode_packet_number_rfc9000_vectors_and_extreme_inputs() {
        // RFC 9000 Appendix A.3 example vector.
        assert_eq!(decode_packet_number(0xa82f_30ea, 0x9b32, 16), 0xa82f_9b32);
        // Forward and backward window wraps.
        assert_eq!(decode_packet_number(0xa82f_9000, 0x0010, 16), 0xa830_0010);
        assert_eq!(decode_packet_number(0xa82f_0010, 0xf000, 16), 0xa82e_f000);
        // First-packet sentinel (largest_pn = -1 modeled as u64::MAX -> expected_pn = 0).
        assert_eq!(decode_packet_number(u64::MAX, 0, 8), 0);

        // Extreme values that previously panicked with add/shift overflow.
        assert_eq!(decode_packet_number(u64::MAX - 1, 0xff, 8), u64::MAX);
        assert_eq!(decode_packet_number(u64::MAX - 2, u64::MAX, 8), u64::MAX);
        assert_eq!(decode_packet_number(10, 5, 0), 11);
        assert_eq!(decode_packet_number(10, 5, 62), 5);
        assert_eq!(decode_packet_number(10, 5, 64), 5);
        assert_eq!(decode_packet_number(10, u64::MAX, 128), varint::MAX_VARINT);
    }
}
