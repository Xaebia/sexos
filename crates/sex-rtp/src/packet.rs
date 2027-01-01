// SPDX-License-Identifier: GPL-3.0-only
//! RTP packets (RFC 3550 5.1) and header extensions (RFC 8285 one- and two-byte forms).
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Malformed,
    TooLarge,
}

/// Header extension URIs WebRTC negotiates in SDP a=extmap.
pub mod uri {
    pub const ABS_SEND_TIME: &str = "http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time";
    pub const TRANSPORT_CC: &str = "http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01";
    pub const MID: &str = "urn:ietf:params:rtp-hdrext:sdes:mid";
    pub const RID: &str = "urn:ietf:params:rtp-hdrext:sdes:rtp-stream-id";
    pub const REPAIRED_RID: &str = "urn:ietf:params:rtp-hdrext:sdes:repaired-rtp-stream-id";
    pub const AUDIO_LEVEL: &str = "urn:ietf:params:rtp-hdrext:ssrc-audio-level";
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Packet {
    pub marker: bool,
    pub payload_type: u8,
    pub seq: u16,
    pub timestamp: u32,
    pub ssrc: u32,
    pub csrc: Vec<u32>,
    /// (id, data) pairs, ids 1..=14 for one-byte, 1..=255 for two-byte.
    pub extensions: Vec<(u8, Vec<u8>)>,
    pub payload: Vec<u8>,
    /// Padding bytes removed on parse; added on write when nonzero.
    pub padding: u8,
}

#[inline]
fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}
#[inline]
fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Zero-copy borrowed view of a validated RTP packet (no heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketRef<'a> {
    pub marker: bool,
    pub payload_type: u8,
    pub seq: u16,
    pub timestamp: u32,
    pub ssrc: u32,
    pub padding: u8,
    csrc_bytes: &'a [u8],
    ext_profile: u16,
    ext_bytes: &'a [u8],
    payload: &'a [u8],
    header_len: usize,
}

/// Zero-copy iterator over RFC 8285 header extensions in a validated `PacketRef`.
#[derive(Clone, Copy, Debug)]
pub struct ExtensionsIter<'a> {
    profile: u16,
    data: &'a [u8],
    pos: usize,
}

impl<'a> Iterator for ExtensionsIter<'a> {
    type Item = (u8, &'a [u8]);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let d = self.data;
        let mut i = self.pos;
        if self.profile == 0xbede {
            while i < d.len() {
                let b = d[i];
                if b == 0 {
                    i += 1;
                    continue;
                }
                let id = b >> 4;
                if id == 15 {
                    self.pos = d.len();
                    return None;
                }
                let len = (b & 15) as usize + 1;
                let data_start = i + 1;
                let data_end = data_start + len;
                if id == 0 || data_end > d.len() {
                    self.pos = d.len();
                    return None;
                }
                self.pos = data_end;
                return Some((id, &d[data_start..data_end]));
            }
        } else if self.profile & 0xfff0 == 0x1000 {
            while i < d.len() {
                if d[i] == 0 {
                    i += 1;
                    continue;
                }
                if i + 2 > d.len() {
                    self.pos = d.len();
                    return None;
                }
                let id = d[i];
                let len = d[i + 1] as usize;
                let data_start = i + 2;
                let data_end = data_start + len;
                if data_end > d.len() {
                    self.pos = d.len();
                    return None;
                }
                self.pos = data_end;
                return Some((id, &d[data_start..data_end]));
            }
        }
        self.pos = d.len();
        None
    }
}

/// Validate RFC 8285 extension bytes and return the number of parsed extensions without allocating.
#[inline]
fn validate_extensions(profile: u16, d: &[u8]) -> Result<usize, Error> {
    let mut count = 0usize;
    let mut i = 0usize;
    if profile == 0xbede {
        while i < d.len() {
            let b = d[i];
            if b == 0 {
                i += 1;
                continue;
            }
            let id = b >> 4;
            if id == 15 {
                break;
            }
            let len = (b & 15) as usize + 1;
            let data_start = i + 1;
            let data_end = data_start.checked_add(len).ok_or(Error::Malformed)?;
            if id == 0 || data_end > d.len() || count >= MAX_EXTENSIONS {
                return Err(Error::Malformed);
            }
            count += 1;
            i = data_end;
        }
    } else if profile & 0xfff0 == 0x1000 {
        while i < d.len() {
            if d[i] == 0 {
                i += 1;
                continue;
            }
            let data_start = i.checked_add(2).ok_or(Error::Malformed)?;
            if data_start > d.len() {
                return Err(Error::Malformed);
            }
            let len = d[i + 1] as usize;
            let data_end = data_start.checked_add(len).ok_or(Error::Malformed)?;
            if data_end > d.len() || count >= MAX_EXTENSIONS {
                return Err(Error::Malformed);
            }
            count += 1;
            i = data_end;
        }
    }
    Ok(count)
}

impl<'a> PacketRef<'a> {
    /// Parse and validate an RTP packet without any heap allocation.
    #[inline]
    pub fn parse(b: &'a [u8]) -> Result<PacketRef<'a>, Error> {
        if b.len() < 12 || b[0] >> 6 != 2 {
            return Err(Error::Malformed);
        }
        let b0 = b[0];
        let b1 = b[1];
        let cc = (b0 & 15) as usize;
        let mut off = 12 + cc * 4;
        if b.len() < off {
            return Err(Error::Malformed);
        }
        let csrc_bytes = &b[12..off];
        let mut ext_profile = 0u16;
        let mut ext_bytes: &'a [u8] = &[];
        if b0 & 0x10 != 0 {
            if b.len() < off + 4 {
                return Err(Error::Malformed);
            }
            ext_profile = be16(&b[off..]);
            let len = (be16(&b[off + 2..]) as usize) * 4;
            let start = off + 4;
            let ext_end = start.checked_add(len).ok_or(Error::Malformed)?;
            if b.len() < ext_end {
                return Err(Error::Malformed);
            }
            ext_bytes = &b[start..ext_end];
            validate_extensions(ext_profile, ext_bytes)?;
            off = ext_end;
        }
        let mut end = b.len();
        let mut padding = 0u8;
        if b0 & 0x20 != 0 {
            if end <= off {
                return Err(Error::Malformed);
            }
            padding = b[end - 1];
            if padding == 0 || end - off < padding as usize {
                return Err(Error::Malformed);
            }
            end -= padding as usize;
        }
        Ok(PacketRef {
            marker: b1 & 0x80 != 0,
            payload_type: b1 & 0x7f,
            seq: be16(&b[2..]),
            timestamp: be32(&b[4..]),
            ssrc: be32(&b[8..]),
            padding,
            csrc_bytes,
            ext_profile,
            ext_bytes,
            payload: &b[off..end],
            header_len: off,
        })
    }

    #[inline]
    pub fn csrc_count(&self) -> usize {
        self.csrc_bytes.len() >> 2
    }

    #[inline]
    pub fn csrc(&self, idx: usize) -> Option<u32> {
        let off = idx.checked_mul(4)?;
        if off + 4 <= self.csrc_bytes.len() {
            Some(be32(&self.csrc_bytes[off..]))
        } else {
            None
        }
    }

    #[inline]
    pub fn csrcs(&self) -> impl Iterator<Item = u32> + 'a {
        self.csrc_bytes.chunks_exact(4).map(be32)
    }

    #[inline]
    pub fn payload(&self) -> &'a [u8] {
        self.payload
    }

    #[inline]
    pub fn header_len(&self) -> usize {
        self.header_len
    }

    #[inline]
    pub fn extensions(&self) -> ExtensionsIter<'a> {
        ExtensionsIter { profile: self.ext_profile, data: self.ext_bytes, pos: 0 }
    }

    #[inline]
    pub fn extension(&self, id: u8) -> Option<&'a [u8]> {
        self.extensions().find(|&(eid, _)| eid == id).map(|(_, data)| data)
    }

    pub fn to_owned(&self) -> Packet {
        let mut p = Packet {
            marker: self.marker,
            payload_type: self.payload_type,
            seq: self.seq,
            timestamp: self.timestamp,
            ssrc: self.ssrc,
            csrc: Vec::new(),
            extensions: Vec::new(),
            payload: self.payload.to_vec(),
            padding: self.padding,
        };
        if !self.csrc_bytes.is_empty() {
            p.csrc = self.csrcs().collect();
        }
        if !self.ext_bytes.is_empty() {
            p.extensions = self.extensions().map(|(id, d)| (id, d.to_vec())).collect();
        }
        p
    }
}

/// Exact wire byte length of the RFC 8285 extension block (including 4-byte profile/len header and padding),
/// along with whether the one-byte form should be used.
#[inline]
fn extensions_wire_layout(exts: &[(u8, Vec<u8>)]) -> Result<(usize, bool), Error> {
    let mut one = true;
    for (id, d) in exts {
        if *id == 0 {
            return Err(Error::Malformed);
        }
        if *id > 14 || d.is_empty() || d.len() > 16 {
            one = false;
        }
    }
    let mut body_len = 0usize;
    if one {
        for (_, d) in exts {
            body_len = body_len.checked_add(1 + d.len()).ok_or(Error::TooLarge)?;
        }
    } else {
        for (_, d) in exts {
            if d.len() > u8::MAX as usize {
                return Err(Error::TooLarge);
            }
            body_len = body_len.checked_add(2 + d.len()).ok_or(Error::TooLarge)?;
        }
    }
    let padded_body = (body_len.checked_add(3).ok_or(Error::TooLarge)?) & !3;
    let words = padded_body >> 2;
    if words > u16::MAX as usize {
        return Err(Error::TooLarge);
    }
    Ok((4 + padded_body, one))
}

impl Packet {
    pub fn parse(b: &[u8]) -> Result<Packet, Error> {
        let r = PacketRef::parse(b)?;
        let csrc = if r.csrc_bytes.is_empty() { Vec::new() } else { r.csrcs().collect() };
        let extensions = if r.ext_bytes.is_empty() {
            Vec::new()
        } else {
            let mut v = Vec::with_capacity(4);
            for (id, d) in r.extensions() {
                v.push((id, d.to_vec()));
            }
            v
        };
        Ok(Packet {
            marker: r.marker,
            payload_type: r.payload_type,
            seq: r.seq,
            timestamp: r.timestamp,
            ssrc: r.ssrc,
            csrc,
            extensions,
            payload: r.payload.to_vec(),
            padding: r.padding,
        })
    }

    /// Parse into an existing `Packet`, reusing its heap buffers.
    pub fn parse_into(&mut self, b: &[u8]) -> Result<(), Error> {
        let r = PacketRef::parse(b)?;
        self.marker = r.marker;
        self.payload_type = r.payload_type;
        self.seq = r.seq;
        self.timestamp = r.timestamp;
        self.ssrc = r.ssrc;
        self.padding = r.padding;
        self.csrc.clear();
        if !r.csrc_bytes.is_empty() {
            self.csrc.extend(r.csrcs());
        }
        self.extensions.clear();
        if !r.ext_bytes.is_empty() {
            for (id, d) in r.extensions() {
                self.extensions.push((id, d.to_vec()));
            }
        }
        self.payload.clear();
        self.payload.extend_from_slice(r.payload);
        Ok(())
    }

    /// Exact serialized length in bytes, or an error if header fields violate RFC 3550 / RFC 8285 limits.
    pub fn wire_len(&self) -> Result<usize, Error> {
        if self.csrc.len() > 15 {
            return Err(Error::TooLarge);
        }
        if self.payload_type > 127 {
            return Err(Error::Malformed);
        }
        let ext_len = if self.extensions.is_empty() {
            0
        } else {
            extensions_wire_layout(&self.extensions)?.0
        };
        12usize
            .checked_add(self.csrc.len() * 4)
            .and_then(|n| n.checked_add(ext_len))
            .and_then(|n| n.checked_add(self.payload.len()))
            .and_then(|n| n.checked_add(self.padding as usize))
            .ok_or(Error::TooLarge)
    }

    /// Append this serialized packet into `dst` without extra allocations or partial writes on error.
    pub fn try_write_into(&self, dst: &mut Vec<u8>) -> Result<(), Error> {
        if self.csrc.len() > 15 {
            return Err(Error::TooLarge);
        }
        if self.payload_type > 127 {
            return Err(Error::Malformed);
        }
        let x = !self.extensions.is_empty();
        let (ext_len, one_byte) = if x { extensions_wire_layout(&self.extensions)? } else { (0, true) };
        let total = 12usize
            .checked_add(self.csrc.len() * 4)
            .and_then(|n| n.checked_add(ext_len))
            .and_then(|n| n.checked_add(self.payload.len()))
            .and_then(|n| n.checked_add(self.padding as usize))
            .ok_or(Error::TooLarge)?;
        dst.reserve(total);
        let mut hdr = [0u8; 12];
        hdr[0] = 0x80
            | if self.padding > 0 { 0x20 } else { 0 }
            | if x { 0x10 } else { 0 }
            | self.csrc.len() as u8;
        hdr[1] = if self.marker { 0x80 } else { 0 } | self.payload_type;
        hdr[2..4].copy_from_slice(&self.seq.to_be_bytes());
        hdr[4..8].copy_from_slice(&self.timestamp.to_be_bytes());
        hdr[8..12].copy_from_slice(&self.ssrc.to_be_bytes());
        dst.extend_from_slice(&hdr);
        for &c in &self.csrc {
            dst.extend_from_slice(&c.to_be_bytes());
        }
        if x {
            let words = ((ext_len - 4) >> 2) as u16;
            let profile: u16 = if one_byte { 0xbede } else { 0x1000 };
            let eh = [
                (profile >> 8) as u8,
                profile as u8,
                (words >> 8) as u8,
                words as u8,
            ];
            let ext_start = dst.len();
            dst.extend_from_slice(&eh);
            if one_byte {
                for (id, d) in &self.extensions {
                    dst.push((*id << 4) | (d.len() - 1) as u8);
                    dst.extend_from_slice(d);
                }
            } else {
                for (id, d) in &self.extensions {
                    dst.push(*id);
                    dst.push(d.len() as u8);
                    dst.extend_from_slice(d);
                }
            }
            dst.resize(ext_start + ext_len, 0);
        }
        dst.extend_from_slice(&self.payload);
        if self.padding > 0 {
            let pad_zeros = self.padding as usize - 1;
            if pad_zeros > 0 {
                dst.resize(dst.len() + pad_zeros, 0);
            }
            dst.push(self.padding);
        }
        Ok(())
    }

    /// Serialize this packet, rejecting headers that exceed RFC 3550 / RFC 8285 limits.
    pub fn try_write(&self) -> Result<Vec<u8>, Error> {
        let mut v = Vec::new();
        self.try_write_into(&mut v)?;
        Ok(v)
    }

    pub fn write(&self) -> Vec<u8> {
        self.try_write().expect("invalid RTP packet")
    }

    pub fn extension(&self, id: u8) -> Option<&[u8]> {
        self.extensions.iter().find(|e| e.0 == id).map(|e| e.1.as_slice())
    }

    pub fn set_extension(&mut self, id: u8, data: Vec<u8>) {
        match self.extensions.iter_mut().find(|e| e.0 == id) {
            Some(e) => e.1 = data,
            None => self.extensions.push((id, data)),
        }
    }
}

/// Maximum header extensions accepted per RTP packet to prevent allocation fanout.
pub const MAX_EXTENSIONS: usize = 64;

/// abs-send-time: 6.18 fixed-point seconds, 24 bits, from microseconds.
pub fn abs_send_time(now_us: u64) -> [u8; 3] {
    let v = (((now_us as u128) << 18) / 1_000_000) as u32 & 0xff_ffff;
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

/// abs-send-time back to microseconds within its 64-second wrap.
pub fn abs_send_time_us(b: &[u8]) -> Option<u64> {
    if b.len() != 3 {
        return None;
    }
    let v = (b[0] as u64) << 16 | (b[1] as u64) << 8 | b[2] as u64;
    Some(v * 1_000_000 >> 18)
}

/// transport-wide-cc extension: a 16-bit transport sequence number.
pub fn twcc_seq(b: &[u8]) -> Option<u16> {
    (b.len() == 2).then(|| be16(b))
}

/// Extends 16-bit sequence numbers to 64 bits across wraps, relative to the newest seen.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeqUnwrapper {
    last: Option<u64>,
}

impl SeqUnwrapper {
    pub fn unwrap(&mut self, seq: u16) -> u64 {
        let v = self.peek(seq);
        if self.last.map_or(true, |l| v > l) {
            self.last = Some(v);
        }
        v
    }
    pub fn peek(&self, seq: u16) -> u64 {
        match self.last {
            None => seq as u64 + 0x1_0000,
            Some(l) => {
                let d = seq.wrapping_sub(l as u16) as i16 as i64;
                l.saturating_add_signed(d)
            }
        }
    }
}
