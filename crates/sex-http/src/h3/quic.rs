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
        let first = *input.first().ok_or(QuicError::Incomplete)?;
        // Fixed bit (0x40) must be set for QUIC v1 packets.
        if (first & 0x40) == 0 {
            return Err(QuicError::InvalidHeader);
        }
        if (first & 0x80) != 0 {
            if input.len() < 7 {
                return Err(QuicError::Incomplete);
            }
            let packet_type = LongPacketType::from_bits((first >> 4) & 0x03);
            let version = u32::from_be_bytes([input[1], input[2], input[3], input[4]]);
            let mut at = 5usize;
            let dcid_len = *input.get(at).ok_or(QuicError::Incomplete)? as usize;
            at += 1;
            if dcid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let dcid = input.get(at..at + dcid_len).ok_or(QuicError::Incomplete)?.to_vec();
            at += dcid_len;
            let scid_len = *input.get(at).ok_or(QuicError::Incomplete)? as usize;
            at += 1;
            if scid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let scid = input.get(at..at + scid_len).ok_or(QuicError::Incomplete)?.to_vec();
            at += scid_len;
            let mut token = Vec::new();
            if packet_type == LongPacketType::Initial {
                let (tlen, used) = varint::decode(&input[at..])?;
                at += used;
                let tlen = usize::try_from(tlen).map_err(|_| QuicError::InvalidHeader)?;
                token = input.get(at..at + tlen).ok_or(QuicError::Incomplete)?.to_vec();
                at += tlen;
            }
            let payload_len = if packet_type != LongPacketType::Retry {
                let (plen, used) = varint::decode(&input[at..])?;
                at += used;
                plen
            } else {
                0
            };
            Ok((PacketHeader::Long { packet_type, version, dcid, scid, token, payload_len }, at))
        } else {
            if short_dcid_len > MAX_CID_LEN {
                return Err(QuicError::InvalidCidLength);
            }
            let dcid = input.get(1..1 + short_dcid_len).ok_or(QuicError::Incomplete)?.to_vec();
            Ok((
                PacketHeader::Short {
                    spin: (first & 0x20) != 0,
                    key_phase: (first & 0x04) != 0,
                    dcid,
                },
                1 + short_dcid_len,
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
            QuicFrame::Blocked { kind, limit } => {
                varint::encode(*kind, out)?;
                varint::encode(*limit, out)?;
            }
        }
        Ok(())
    }

    pub fn decode(input: &[u8]) -> Result<(Self, usize), QuicError> {
        let (kind, mut at) = varint::decode(input)?;
        match kind {
            0x00 => Ok((QuicFrame::Padding, at)),
            0x01 => Ok((QuicFrame::Ping, at)),
            0x02 | 0x03 => {
                let (largest_acked, u) = varint::decode(&input[at..])?;
                at += u;
                let (ack_delay, u) = varint::decode(&input[at..])?;
                at += u;
                let (range_count, u) = varint::decode(&input[at..])?;
                at += u;
                if range_count > 64 {
                    return Err(QuicError::MalformedFrame);
                }
                let (first_ack_range, u) = varint::decode(&input[at..])?;
                at += u;
                let mut ranges = Vec::with_capacity(range_count as usize);
                for _ in 0..range_count {
                    let (gap, u1) = varint::decode(&input[at..])?;
                    at += u1;
                    let (len, u2) = varint::decode(&input[at..])?;
                    at += u2;
                    ranges.push((gap, len));
                }
                if kind == 0x03 {
                    // Skip 3 ECN count varints (ECT0, ECT1, ECN-CE).
                    for _ in 0..3 {
                        let (_, u) = varint::decode(&input[at..])?;
                        at += u;
                    }
                }
                Ok((QuicFrame::Ack { largest_acked, ack_delay, first_ack_range, ranges }, at))
            }
            0x06 => {
                let (offset, u) = varint::decode(&input[at..])?;
                at += u;
                let (len, u) = varint::decode(&input[at..])?;
                at += u;
                let len = usize::try_from(len).map_err(|_| QuicError::MalformedFrame)?;
                let data = input.get(at..at + len).ok_or(QuicError::Incomplete)?.to_vec();
                at += len;
                Ok((QuicFrame::Crypto { offset, data }, at))
            }
            0x08..=0x0F => {
                let has_off = (kind & 0x04) != 0;
                let has_len = (kind & 0x02) != 0;
                let fin = (kind & 0x01) != 0;
                let (stream_id, u) = varint::decode(&input[at..])?;
                at += u;
                let offset = if has_off {
                    let (o, u) = varint::decode(&input[at..])?;
                    at += u;
                    o
                } else {
                    0
                };
                let data = if has_len {
                    let (len, u) = varint::decode(&input[at..])?;
                    at += u;
                    let len = usize::try_from(len).map_err(|_| QuicError::MalformedFrame)?;
                    let slice = input.get(at..at + len).ok_or(QuicError::Incomplete)?;
                    at += len;
                    slice.to_vec()
                } else {
                    let slice = &input[at..];
                    at = input.len();
                    slice.to_vec()
                };
                Ok((QuicFrame::Stream { stream_id, offset, fin, data }, at))
            }
            0x10 => {
                let (max_data, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::MaxData { max_data }, at))
            }
            0x11 => {
                let (stream_id, u) = varint::decode(&input[at..])?;
                at += u;
                let (max_stream_data, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::MaxStreamData { stream_id, max_stream_data }, at))
            }
            0x1C | 0x1D => {
                let is_app = kind == 0x1D;
                let (error_code, u) = varint::decode(&input[at..])?;
                at += u;
                let frame_type = if !is_app {
                    let (ft, u) = varint::decode(&input[at..])?;
                    at += u;
                    Some(ft)
                } else {
                    None
                };
                let (reason_len, u) = varint::decode(&input[at..])?;
                at += u;
                let reason_len = usize::try_from(reason_len).map_err(|_| QuicError::MalformedFrame)?;
                let reason = input.get(at..at + reason_len).ok_or(QuicError::Incomplete)?.to_vec();
                at += reason_len;
                Ok((QuicFrame::ConnectionClose { is_app, error_code, frame_type, reason }, at))
            }
            0x04 => {
                let (stream_id, u) = varint::decode(&input[at..])?;
                at += u;
                let (error_code, u) = varint::decode(&input[at..])?;
                at += u;
                let (final_size, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::ResetStream { stream_id, error_code, final_size }, at))
            }
            0x05 => {
                let (stream_id, u) = varint::decode(&input[at..])?;
                at += u;
                let (error_code, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::StopSending { stream_id, error_code }, at))
            }
            0x07 => {
                let (tlen, u) = varint::decode(&input[at..])?;
                at += u;
                let tlen = usize::try_from(tlen).map_err(|_| QuicError::MalformedFrame)?;
                let token = input.get(at..at + tlen).ok_or(QuicError::Incomplete)?.to_vec();
                at += tlen;
                Ok((QuicFrame::NewToken { token }, at))
            }
            0x12 | 0x13 => {
                let (max_streams, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::MaxStreams { bidi: kind == 0x12, max_streams }, at))
            }
            0x14 | 0x16 | 0x17 => {
                let (limit, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::Blocked { kind, limit }, at))
            }
            0x15 => {
                let (_stream_id, u1) = varint::decode(&input[at..])?;
                at += u1;
                let (limit, u2) = varint::decode(&input[at..])?;
                at += u2;
                Ok((QuicFrame::Blocked { kind, limit }, at))
            }
            0x18 => {
                let (sequence, u) = varint::decode(&input[at..])?;
                at += u;
                let (retire_prior_to, u) = varint::decode(&input[at..])?;
                at += u;
                let cid_len = *input.get(at).ok_or(QuicError::Incomplete)? as usize;
                at += 1;
                if cid_len > MAX_CID_LEN {
                    return Err(QuicError::InvalidCidLength);
                }
                let cid = input.get(at..at + cid_len).ok_or(QuicError::Incomplete)?.to_vec();
                at += cid_len;
                let tok = input.get(at..at + 16).ok_or(QuicError::Incomplete)?;
                let mut stateless_reset_token = [0u8; 16];
                stateless_reset_token.copy_from_slice(tok);
                at += 16;
                Ok((QuicFrame::NewConnectionId { sequence, retire_prior_to, cid, stateless_reset_token }, at))
            }
            0x19 => {
                let (sequence, u) = varint::decode(&input[at..])?;
                at += u;
                Ok((QuicFrame::RetireConnectionId { sequence }, at))
            }
            0x1A | 0x1B => {
                let slice = input.get(at..at + 8).ok_or(QuicError::Incomplete)?;
                let mut data = [0u8; 8];
                data.copy_from_slice(slice);
                at += 8;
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
            let _ = varint::encode(val, &mut vbuf);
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
            let (id, u1) = varint::decode(&input[at..])?;
            at += u1;
            let (len, u2) = varint::decode(&input[at..])?;
            at += u2;
            let len = usize::try_from(len).map_err(|_| QuicError::MalformedFrame)?;
            let val = input.get(at..at + len).ok_or(QuicError::Incomplete)?;
            at += len;
            match id {
                0x00 => p.original_dcid = Some(val.to_vec()),
                0x01 => p.max_idle_timeout_ms = varint::decode(val)?.0,
                0x03 => p.max_udp_payload_size = varint::decode(val)?.0,
                0x04 => p.initial_max_data = varint::decode(val)?.0,
                0x05 => p.initial_max_stream_data_bidi_local = varint::decode(val)?.0,
                0x06 => p.initial_max_stream_data_bidi_remote = varint::decode(val)?.0,
                0x07 => p.initial_max_stream_data_uni = varint::decode(val)?.0,
                0x08 => p.initial_max_streams_bidi = varint::decode(val)?.0,
                0x09 => p.initial_max_streams_uni = varint::decode(val)?.0,
                0x0C => p.disable_active_migration = true,
                0x0F => p.initial_scid = val.to_vec(),
                _ => {}
            }
        }
        Ok(p)
    }
}

/// Decodes a truncated QUIC packet number relative to `largest_pn` (RFC 9000 Appendix A.3).
pub fn decode_packet_number(largest_pn: u64, truncated_pn: u64, pn_nbits: usize) -> u64 {
    let expected_pn = largest_pn.wrapping_add(1);
    let pn_win = 1u64 << pn_nbits;
    let pn_hwin = pn_win / 2;
    let pn_mask = pn_win - 1;
    let candidate_pn = (expected_pn & !pn_mask) | truncated_pn;
    if candidate_pn + pn_hwin <= expected_pn && candidate_pn < (1u64 << 62) - pn_win {
        candidate_pn + pn_win
    } else if candidate_pn > expected_pn + pn_hwin && candidate_pn >= pn_win {
        candidate_pn - pn_win
    } else {
        candidate_pn
    }
}
