// SPDX-License-Identifier: GPL-3.0-only
//! RTCP (RFC 3550 6) and the feedback WebRTC uses: generic NACK (RFC 4585), PLI, FIR
//! (RFC 5104), REMB (draft-alvestrand-rmcat-remb) and transport-wide congestion control
//! feedback (draft-holmer-rmcat-transport-wide-cc-extensions-01).
use crate::packet::Error;
use alloc::string::String;
use alloc::vec::Vec;

pub const PT_SR: u8 = 200;
pub const PT_RR: u8 = 201;
pub const PT_SDES: u8 = 202;
pub const PT_BYE: u8 = 203;
pub const PT_RTPFB: u8 = 205;
pub const PT_PSFB: u8 = 206;

/// Maximum RTCP packets allowed inside one compound datagram.
pub const MAX_COMPOUND_PACKETS: usize = 64;
/// Maximum packet-status symbols accepted in a single TWCC feedback packet.
pub const MAX_TWCC_PACKETS: usize = 16_384;
/// Maximum generic NACK FCI entries accepted in one RTCP NACK packet.
pub const MAX_NACK_PAIRS: usize = 4_096;
/// Maximum FIR entries accepted in one RTCP FIR packet.
pub const MAX_FIR_ENTRIES: usize = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReportBlock {
    pub ssrc: u32,
    pub fraction_lost: u8,
    /// 24-bit signed.
    pub cumulative_lost: i32,
    pub highest_seq: u32,
    pub jitter: u32,
    pub last_sr: u32,
    pub delay_since_last_sr: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportCc {
    pub sender_ssrc: u32,
    pub media_ssrc: u32,
    pub base_seq: u16,
    /// Multiples of 64 ms, 24-bit signed.
    pub reference_time: i32,
    pub fb_count: u8,
    /// Per packet from base_seq: arrival delta from the previous received packet (or the
    /// reference time) in 250 us units, None when not received.
    pub deltas: Vec<Option<i32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rtcp {
    SenderReport { ssrc: u32, ntp: u64, rtp_ts: u32, packets: u32, octets: u32, reports: Vec<ReportBlock> },
    ReceiverReport { ssrc: u32, reports: Vec<ReportBlock> },
    /// (ssrc, CNAME) chunks; other items are skipped.
    Sdes(Vec<(u32, String)>),
    Bye { ssrcs: Vec<u32>, reason: Option<String> },
    /// (pid, blp) pairs.
    Nack { sender_ssrc: u32, media_ssrc: u32, pairs: Vec<(u16, u16)> },
    Pli { sender_ssrc: u32, media_ssrc: u32 },
    /// (ssrc, command sequence number).
    Fir { sender_ssrc: u32, entries: Vec<(u32, u8)> },
    Remb { sender_ssrc: u32, bitrate: u64, ssrcs: Vec<u32> },
    TransportCc(TransportCc),
    Other { pt: u8, fmt: u8, body: Vec<u8> },
}

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}
fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn header(v: &mut Vec<u8>, count: u8, pt: u8) -> Result<usize, Error> {
    if count > 31 {
        return Err(Error::TooLarge);
    }
    let at = v.len();
    v.extend_from_slice(&[0x80 | count, pt, 0, 0]);
    Ok(at)
}
fn finish(v: &mut Vec<u8>, at: usize) -> Result<(), Error> {
    while (v.len() - at) % 4 != 0 {
        v.push(0);
    }
    let words = (v.len() - at) / 4 - 1;
    if words > u16::MAX as usize {
        v.truncate(at);
        return Err(Error::TooLarge);
    }
    v[at + 2..at + 4].copy_from_slice(&(words as u16).to_be_bytes());
    Ok(())
}
fn put32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

fn write_block(v: &mut Vec<u8>, r: &ReportBlock) {
    put32(v, r.ssrc);
    put32(v, (r.fraction_lost as u32) << 24 | (r.cumulative_lost as u32 & 0xff_ffff));
    put32(v, r.highest_seq);
    put32(v, r.jitter);
    put32(v, r.last_sr);
    put32(v, r.delay_since_last_sr);
}

fn read_block(b: &[u8]) -> ReportBlock {
    let w = be32(&b[4..]);
    ReportBlock {
        ssrc: be32(b),
        fraction_lost: (w >> 24) as u8,
        cumulative_lost: ((w << 8) as i32) >> 8,
        highest_seq: be32(&b[8..]),
        jitter: be32(&b[12..]),
        last_sr: be32(&b[16..]),
        delay_since_last_sr: be32(&b[20..]),
    }
}

impl Rtcp {
    /// Parse a compound packet.
    pub fn parse_compound(mut b: &[u8]) -> Result<Vec<Rtcp>, Error> {
        if b.is_empty() {
            return Err(Error::Malformed);
        }
        let mut out = Vec::new();
        while !b.is_empty() {
            if out.len() >= MAX_COMPOUND_PACKETS {
                return Err(Error::Malformed);
            }
            if b.len() < 4 || b[0] >> 6 != 2 {
                return Err(Error::Malformed);
            }
            let len = (be16(&b[2..]) as usize)
                .checked_add(1)
                .and_then(|w| w.checked_mul(4))
                .ok_or(Error::Malformed)?;
            if b.len() < len {
                return Err(Error::Malformed);
            }
            let mut end = len;
            if b[0] & 0x20 != 0 {
                let p = b[len - 1] as usize;
                if p == 0 || p > len - 4 {
                    return Err(Error::Malformed);
                }
                end -= p;
            }
            out.push(Self::parse_one(b[0] & 31, b[1], &b[4..end])?);
            b = &b[len..];
        }
        Ok(out)
    }

    fn parse_one(count: u8, pt: u8, d: &[u8]) -> Result<Rtcp, Error> {
        let need = |n: usize| if d.len() < n { Err(Error::Malformed) } else { Ok(()) };
        let blocks = |at: usize| -> Result<Vec<ReportBlock>, Error> {
            let need_len = (count as usize)
                .checked_mul(24)
                .and_then(|n| at.checked_add(n))
                .ok_or(Error::Malformed)?;
            if d.len() < need_len {
                return Err(Error::Malformed);
            }
            Ok((0..count as usize).map(|i| read_block(&d[at + 24 * i..])).collect())
        };
        Ok(match (pt, count) {
            (PT_SR, _) => {
                need(24)?;
                Rtcp::SenderReport {
                    ssrc: be32(d),
                    ntp: (be32(&d[4..]) as u64) << 32 | be32(&d[8..]) as u64,
                    rtp_ts: be32(&d[12..]),
                    packets: be32(&d[16..]),
                    octets: be32(&d[20..]),
                    reports: blocks(24)?,
                }
            }
            (PT_RR, _) => {
                need(4)?;
                Rtcp::ReceiverReport { ssrc: be32(d), reports: blocks(4)? }
            }
            (PT_SDES, _) => {
                let mut v = Vec::new();
                let mut i: usize = 0;
                for _ in 0..count {
                    let ssrc_end = i.checked_add(4).ok_or(Error::Malformed)?;
                    if d.len() < ssrc_end {
                        return Err(Error::Malformed);
                    }
                    let ssrc = be32(&d[i..]);
                    i = ssrc_end;
                    let mut cname = String::new();
                    while i < d.len() && d[i] != 0 {
                        let hdr_end = i.checked_add(2).ok_or(Error::Malformed)?;
                        if hdr_end > d.len() {
                            return Err(Error::Malformed);
                        }
                        let (t, l) = (d[i], d[i + 1] as usize);
                        let item_end = hdr_end.checked_add(l).ok_or(Error::Malformed)?;
                        if item_end > d.len() {
                            return Err(Error::Malformed);
                        }
                        if t == 1 {
                            cname = String::from_utf8_lossy(&d[hdr_end..item_end]).into();
                        }
                        i = item_end;
                    }
                    if i >= d.len() {
                        return Err(Error::Malformed);
                    }
                    let next = i.checked_add(4).ok_or(Error::Malformed)? & !3;
                    if next > d.len() {
                        return Err(Error::Malformed);
                    }
                    i = next;
                    v.push((ssrc, cname));
                }
                Rtcp::Sdes(v)
            }
            (PT_BYE, _) => {
                let at = 4 * count as usize;
                need(at)?;
                let ssrcs = (0..count as usize).map(|i| be32(&d[4 * i..])).collect();
                let reason = if d.len() > at {
                    let rlen = d[at] as usize;
                    let r_end = at.checked_add(1).and_then(|x| x.checked_add(rlen)).ok_or(Error::Malformed)?;
                    if d.len() < r_end {
                        return Err(Error::Malformed);
                    }
                    Some(String::from_utf8_lossy(&d[at + 1..r_end]).into())
                } else {
                    None
                };
                Rtcp::Bye { ssrcs, reason }
            }
            (PT_RTPFB, 1) => {
                need(8)?;
                let fci = d.len() - 8;
                if fci % 4 != 0 || fci / 4 > MAX_NACK_PAIRS {
                    return Err(Error::Malformed);
                }
                let pairs = d[8..].chunks_exact(4).map(|c| (be16(c), be16(&c[2..]))).collect();
                Rtcp::Nack { sender_ssrc: be32(d), media_ssrc: be32(&d[4..]), pairs }
            }
            (PT_RTPFB, 15) => Rtcp::TransportCc(parse_twcc(d)?),
            (PT_PSFB, 1) => {
                if d.len() != 8 {
                    return Err(Error::Malformed);
                }
                Rtcp::Pli { sender_ssrc: be32(d), media_ssrc: be32(&d[4..]) }
            }
            (PT_PSFB, 4) => {
                need(8)?;
                let fci = d.len() - 8;
                if fci % 8 != 0 || fci / 8 > MAX_FIR_ENTRIES {
                    return Err(Error::Malformed);
                }
                let entries = d[8..].chunks_exact(8).map(|c| (be32(c), c[4])).collect();
                Rtcp::Fir { sender_ssrc: be32(d), entries }
            }
            (PT_PSFB, 15) if d.len() >= 16 && &d[8..12] == b"REMB" => {
                let n = d[12] as usize;
                let exp = d[13] >> 2;
                let mant = ((d[13] & 3) as u64) << 16 | (d[14] as u64) << 8 | d[15] as u64;
                let exact_len = n.checked_mul(4).and_then(|x| x.checked_add(16)).ok_or(Error::Malformed)?;
                if d.len() != exact_len {
                    return Err(Error::Malformed);
                }
                let bitrate = (mant as u128)
                    .checked_shl(exp as u32)
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or(Error::Malformed)?;
                let ssrcs = (0..n).map(|i| be32(&d[16 + 4 * i..])).collect();
                Rtcp::Remb { sender_ssrc: be32(d), bitrate, ssrcs }
            }
            _ => Rtcp::Other { pt, fmt: count, body: d.into() },
        })
    }

    /// Append this packet to a compound packet, rejecting header fields out of RFC range.
    pub fn try_write(&self, v: &mut Vec<u8>) -> Result<(), Error> {
        match self {
            Rtcp::SenderReport { ssrc, ntp, rtp_ts, packets, octets, reports } => {
                if reports.len() > 31 {
                    return Err(Error::TooLarge);
                }
                let at = header(v, reports.len() as u8, PT_SR)?;
                put32(v, *ssrc);
                put32(v, (ntp >> 32) as u32);
                put32(v, *ntp as u32);
                put32(v, *rtp_ts);
                put32(v, *packets);
                put32(v, *octets);
                reports.iter().for_each(|r| write_block(v, r));
                finish(v, at)?;
            }
            Rtcp::ReceiverReport { ssrc, reports } => {
                if reports.len() > 31 {
                    return Err(Error::TooLarge);
                }
                let at = header(v, reports.len() as u8, PT_RR)?;
                put32(v, *ssrc);
                reports.iter().for_each(|r| write_block(v, r));
                finish(v, at)?;
            }
            Rtcp::Sdes(chunks) => {
                if chunks.len() > 31 || chunks.iter().any(|(_, cname)| cname.len() > 255) {
                    return Err(Error::TooLarge);
                }
                let at = header(v, chunks.len() as u8, PT_SDES)?;
                for (ssrc, cname) in chunks {
                    let c0 = v.len();
                    put32(v, *ssrc);
                    v.push(1);
                    v.push(cname.len() as u8);
                    v.extend_from_slice(cname.as_bytes());
                    v.push(0);
                    while (v.len() - c0) % 4 != 0 {
                        v.push(0);
                    }
                }
                finish(v, at)?;
            }
            Rtcp::Bye { ssrcs, reason } => {
                if ssrcs.len() > 31 || reason.as_ref().is_some_and(|r| r.len() > 255) {
                    return Err(Error::TooLarge);
                }
                let at = header(v, ssrcs.len() as u8, PT_BYE)?;
                ssrcs.iter().for_each(|s| put32(v, *s));
                if let Some(r) = reason {
                    v.push(r.len() as u8);
                    v.extend_from_slice(r.as_bytes());
                }
                finish(v, at)?;
            }
            Rtcp::Nack { sender_ssrc, media_ssrc, pairs } => {
                let at = header(v, 1, PT_RTPFB)?;
                put32(v, *sender_ssrc);
                put32(v, *media_ssrc);
                for (p, b) in pairs {
                    v.extend_from_slice(&p.to_be_bytes());
                    v.extend_from_slice(&b.to_be_bytes());
                }
                finish(v, at)?;
            }
            Rtcp::Pli { sender_ssrc, media_ssrc } => {
                let at = header(v, 1, PT_PSFB)?;
                put32(v, *sender_ssrc);
                put32(v, *media_ssrc);
                finish(v, at)?;
            }
            Rtcp::Fir { sender_ssrc, entries } => {
                let at = header(v, 4, PT_PSFB)?;
                put32(v, *sender_ssrc);
                put32(v, 0);
                for (s, n) in entries {
                    put32(v, *s);
                    v.extend_from_slice(&[*n, 0, 0, 0]);
                }
                finish(v, at)?;
            }
            Rtcp::Remb { sender_ssrc, bitrate, ssrcs } => {
                if ssrcs.len() > u8::MAX as usize {
                    return Err(Error::TooLarge);
                }
                let at = header(v, 15, PT_PSFB)?;
                put32(v, *sender_ssrc);
                put32(v, 0);
                v.extend_from_slice(b"REMB");
                let mut exp = 0u8;
                while bitrate >> exp > 0x3ffff {
                    exp += 1;
                }
                let m = (bitrate >> exp) as u32;
                v.extend_from_slice(&[ssrcs.len() as u8, exp << 2 | (m >> 16) as u8, (m >> 8) as u8, m as u8]);
                ssrcs.iter().for_each(|s| put32(v, *s));
                finish(v, at)?;
            }
            Rtcp::TransportCc(t) => {
                if t.deltas.len() > u16::MAX as usize {
                    return Err(Error::TooLarge);
                }
                if !(-0x80_0000..=0x7f_ffff).contains(&t.reference_time) {
                    return Err(Error::Malformed);
                }
                if t.deltas.iter().any(|d| d.is_some_and(|x| x < i16::MIN as i32 || x > i16::MAX as i32)) {
                    return Err(Error::Malformed);
                }
                let at = header(v, 15, PT_RTPFB)?;
                write_twcc(v, t);
                // Padding is signalled with P and a count byte.
                let pad = (4 - (v.len() - at) % 4) % 4;
                if pad > 0 {
                    v.extend(core::iter::repeat(0).take(pad - 1));
                    v.push(pad as u8);
                    v[at] |= 0x20;
                }
                finish(v, at)?;
            }
            Rtcp::Other { pt, fmt, body } => {
                let at = header(v, *fmt, *pt)?;
                v.extend_from_slice(body);
                finish(v, at)?;
            }
        }
        Ok(())
    }

    /// Append this packet to a compound packet.
    pub fn write(&self, v: &mut Vec<u8>) {
        self.try_write(v).expect("invalid RTCP packet");
    }

    pub fn try_compound(packets: &[Rtcp]) -> Result<Vec<u8>, Error> {
        let mut v = Vec::new();
        for p in packets {
            p.try_write(&mut v)?;
        }
        Ok(v)
    }

    pub fn compound(packets: &[Rtcp]) -> Vec<u8> {
        Self::try_compound(packets).expect("invalid RTCP compound packet")
    }
}

/// Compress a list of loss bits into NACK (pid, blp) pairs.
pub fn nack_pairs(seqs: &[u16]) -> Vec<(u16, u16)> {
    let mut out: Vec<(u16, u16)> = Vec::new();
    for &s in seqs {
        if let Some((pid, blp)) = out.last_mut() {
            let d = s.wrapping_sub(*pid);
            if (1..=16).contains(&d) {
                *blp |= 1 << (d - 1);
                continue;
            }
        }
        out.push((s, 0));
    }
    out
}

/// Expand NACK pairs to sequence numbers.
pub fn nack_seqs(pairs: &[(u16, u16)]) -> Vec<u16> {
    let mut v = Vec::with_capacity(pairs.len() * 2);
    for &(pid, mut blp) in pairs {
        v.push(pid);
        while blp != 0 {
            let bit = blp.trailing_zeros() as u16;
            v.push(pid.wrapping_add(bit + 1));
            blp &= blp - 1;
        }
    }
    v
}

#[inline]
fn decode_delta(d: &[u8], i: &mut usize, sym: u8) -> Result<Option<i32>, Error> {
    match sym {
        0 => Ok(None),
        1 => {
            let v = *d.get(*i).ok_or(Error::Malformed)? as i32;
            *i += 1;
            Ok(Some(v))
        }
        2 => {
            if *i + 2 > d.len() {
                return Err(Error::Malformed);
            }
            let v = be16(&d[*i..]) as i16 as i32;
            *i += 2;
            Ok(Some(v))
        }
        _ => Err(Error::Malformed),
    }
}

fn parse_twcc(d: &[u8]) -> Result<TransportCc, Error> {
    if d.len() < 16 {
        return Err(Error::Malformed);
    }
    let base_seq = be16(&d[8..]);
    let count = be16(&d[10..]) as usize;
    if count > MAX_TWCC_PACKETS {
        return Err(Error::Malformed);
    }
    let rt = (d[12] as u32) << 16 | (d[13] as u32) << 8 | d[14] as u32;
    let reference_time = ((rt << 8) as i32) >> 8;
    let fb_count = d[15];
    // Each 2-byte chunk encodes at most 8191 symbols (run-length chunk); reject impossible counts before allocating.
    let max_possible = ((d.len() - 16) / 2).saturating_mul(8191);
    if count > max_possible {
        return Err(Error::Malformed);
    }
    // Pass 1 (zero heap alloc): validate all status chunks and compute exact delta byte range.
    let mut i = 16usize;
    let mut seen = 0usize;
    let mut delta_bytes = 0usize;
    while seen < count {
        if i + 2 > d.len() {
            return Err(Error::Malformed);
        }
        let c = be16(&d[i..]);
        i += 2;
        if c & 0x8000 == 0 {
            let s = ((c >> 13) & 3) as u8;
            let n = (c & 0x1fff) as usize;
            if n == 0 || s > 2 {
                return Err(Error::Malformed);
            }
            let take = n.min(count - seen);
            delta_bytes = delta_bytes
                .checked_add(take.saturating_mul(s as usize))
                .ok_or(Error::Malformed)?;
            if i.checked_add(delta_bytes).map_or(true, |end| end > d.len()) {
                return Err(Error::Malformed);
            }
            seen += take;
        } else if c & 0x4000 == 0 {
            let take = 14.min(count - seen);
            // Only the top `take` bits of bits 13..0 count.
            let mask = ((1u16 << take) - 1) << (14 - take);
            delta_bytes = delta_bytes
                .checked_add((c & mask).count_ones() as usize)
                .ok_or(Error::Malformed)?;
            if i.checked_add(delta_bytes).map_or(true, |end| end > d.len()) {
                return Err(Error::Malformed);
            }
            seen += take;
        } else {
            let take = 7.min(count - seen);
            for k in (7 - take..7).rev() {
                let s = ((c >> (2 * k)) & 3) as u8;
                if s > 2 {
                    return Err(Error::Malformed);
                }
                delta_bytes = delta_bytes.checked_add(s as usize).ok_or(Error::Malformed)?;
            }
            if i.checked_add(delta_bytes).map_or(true, |end| end > d.len()) {
                return Err(Error::Malformed);
            }
            seen += take;
        }
    }
    let deltas_start = i;
    // Pass 2: decode deltas directly into the output Vec with zero intermediate symbol buffer.
    let mut deltas = Vec::with_capacity(count);
    let mut ci = 16usize;
    let mut di = deltas_start;
    while deltas.len() < count {
        let c = be16(&d[ci..]);
        ci += 2;
        if c & 0x8000 == 0 {
            let s = ((c >> 13) & 3) as u8;
            let take = ((c & 0x1fff) as usize).min(count - deltas.len());
            match s {
                0 => deltas.resize(deltas.len() + take, None),
                1 => {
                    for &b in &d[di..di + take] {
                        deltas.push(Some(b as i32));
                    }
                    di += take;
                }
                2 => {
                    for ch in d[di..di + take * 2].chunks_exact(2) {
                        deltas.push(Some(be16(ch) as i16 as i32));
                    }
                    di += take * 2;
                }
                _ => return Err(Error::Malformed),
            }
        } else if c & 0x4000 == 0 {
            let take = 14.min(count - deltas.len());
            for k in (14 - take..14).rev() {
                let s = ((c >> k) & 1) as u8;
                deltas.push(decode_delta(d, &mut di, s)?);
            }
        } else {
            let take = 7.min(count - deltas.len());
            for k in (7 - take..7).rev() {
                let s = ((c >> (2 * k)) & 3) as u8;
                deltas.push(decode_delta(d, &mut di, s)?);
            }
        }
    }
    Ok(TransportCc { sender_ssrc: be32(d), media_ssrc: be32(&d[4..]), base_seq, reference_time, fb_count, deltas })
}

#[inline]
fn symbol(d: &Option<i32>) -> u8 {
    match d {
        None => 0,
        Some(v) if (0..=255).contains(v) => 1,
        Some(_) => 2,
    }
}

fn write_twcc(v: &mut Vec<u8>, t: &TransportCc) {
    let n = t.deltas.len();
    // Reserve approximate output size up front (header + chunks + deltas + padding).
    v.reserve(20 + (n / 7 + 1) * 2 + n);
    put32(v, t.sender_ssrc);
    put32(v, t.media_ssrc);
    v.extend_from_slice(&t.base_seq.to_be_bytes());
    v.extend_from_slice(&(n as u16).to_be_bytes());
    let rt = t.reference_time as u32 & 0xff_ffff;
    v.extend_from_slice(&[(rt >> 16) as u8, (rt >> 8) as u8, rt as u8, t.fb_count]);
    let mut i = 0usize;
    while i < n {
        let first = symbol(&t.deltas[i]);
        let max_run = (n - i).min(0x1fff);
        let mut run = 1usize;
        while run < max_run && symbol(&t.deltas[i + run]) == first {
            run += 1;
        }
        if run >= 7 || i + run == n {
            v.extend_from_slice(&(((first as u16) << 13) | run as u16).to_be_bytes());
            i += run;
        } else {
            let mut c = 0xc000u16;
            let end = (i + 7).min(n);
            for (k, d) in t.deltas[i..end].iter().enumerate() {
                c |= (symbol(d) as u16) << (2 * (6 - k));
            }
            v.extend_from_slice(&c.to_be_bytes());
            i += 7;
        }
    }
    for d in &t.deltas {
        match d {
            Some(x) if (0..=255).contains(x) => v.push(*x as u8),
            Some(x) => v.extend_from_slice(&(*x as i16).to_be_bytes()),
            None => {}
        }
    }
}

const TWCC_MAX_ARRIVALS: usize = 8192;

/// Builds transport-cc feedback from arrival times on the receiving side.
#[derive(Default)]
pub struct TwccRecorder {
    unwrap: crate::packet::SeqUnwrapper,
    /// Power-of-2 ring for O(1) arrival recording in `[ring_base, ring_base + ring_cap)`.
    ring: Vec<Option<(u64, u64)>>,
    ring_base: u64,
    ring_count: usize,
    ring_max: u64,
    /// Sparse fallback for out-of-window sequence jumps (empty on normal streams).
    overflow: alloc::collections::BTreeMap<u64, u64>,
    next_base: Option<u64>,
    fb_count: u8,
}

impl TwccRecorder {
    fn grow_ring(&mut self, target_cap: usize) {
        let new_cap = target_cap.next_power_of_two().clamp(128, TWCC_MAX_ARRIVALS);
        if new_cap <= self.ring.len() {
            return;
        }
        let mut next = alloc::vec![None; new_cap];
        let mask = new_cap - 1;
        for entry in self.ring.iter().flatten() {
            next[(entry.0 as usize) & mask] = Some(*entry);
        }
        self.ring = next;
        if !self.overflow.is_empty() {
            self.promote_overflow();
        }
    }

    fn evict_one(&mut self) {
        if self.ring_count > 0 {
            let mask = self.ring.len() - 1;
            let old_base = self.ring_base;
            let mut steps = 0usize;
            while steps < self.ring.len() {
                if self.ring[(self.ring_base as usize) & mask].is_some() {
                    break;
                }
                self.ring_base = self.ring_base.saturating_add(1);
                steps += 1;
            }
            if self.overflow.keys().next().is_some_and(|&k| k < self.ring_base) {
                self.overflow.pop_first();
                if self.ring_base != old_base && !self.overflow.is_empty() {
                    self.promote_overflow();
                }
                return;
            }
            self.ring[(self.ring_base as usize) & mask] = None;
            self.ring_count -= 1;
            self.ring_base = self.ring_base.saturating_add(1);
            if !self.overflow.is_empty() {
                self.promote_overflow();
            }
        } else {
            self.overflow.pop_first();
            if !self.overflow.is_empty() {
                self.promote_overflow();
            }
        }
    }

    fn promote_overflow(&mut self) {
        if self.overflow.is_empty() || self.ring.is_empty() {
            return;
        }
        if self.ring_count == 0 {
            if let Some(&first) = self.overflow.keys().next() {
                self.ring_base = first;
                self.ring_max = first;
            }
        }
        let cap = self.ring.len();
        let mask = cap - 1;
        let cap_u64 = cap as u64;
        loop {
            let Some(&k) = self.overflow.range(self.ring_base..).next().map(|(k, _)| k) else {
                break;
            };
            if k - self.ring_base >= cap_u64 {
                break;
            }
            if let Some(t) = self.overflow.remove(&k) {
                let slot = &mut self.ring[(k as usize) & mask];
                if slot.is_none() {
                    *slot = Some((k, t));
                    if self.ring_count == 0 || k > self.ring_max {
                        self.ring_max = k;
                    }
                    self.ring_count += 1;
                }
            }
        }
    }

    pub fn record(&mut self, seq: u16, arrival_us: u64) {
        let s = self.unwrap.unwrap(seq);
        if !self.next_base.map_or(true, |b| s >= b) {
            return;
        }
        if self.ring.is_empty() {
            self.ring.resize(128, None);
        }
        if self.ring_count == 0 && self.overflow.is_empty() {
            let mask = self.ring.len() - 1;
            self.ring_base = s;
            self.ring_max = s;
            self.ring_count = 1;
            self.ring[(s as usize) & mask] = Some((s, arrival_us));
            return;
        }
        if s >= self.ring_base {
            let diff = s - self.ring_base;
            if diff >= self.ring.len() as u64 && self.ring.len() < TWCC_MAX_ARRIVALS && diff < TWCC_MAX_ARRIVALS as u64 {
                self.grow_ring((diff as usize) + 1);
            }
            if diff < self.ring.len() as u64 {
                let mask = self.ring.len() - 1;
                let slot = &mut self.ring[(s as usize) & mask];
                if slot.is_none() {
                    *slot = Some((s, arrival_us));
                    if self.ring_count == 0 || s > self.ring_max {
                        self.ring_max = s;
                    }
                    self.ring_count += 1;
                }
            } else {
                self.overflow.entry(s).or_insert(arrival_us);
            }
        } else {
            self.overflow.entry(s).or_insert(arrival_us);
        }
        while self.ring_count + self.overflow.len() > TWCC_MAX_ARRIVALS {
            self.evict_one();
        }
    }

    /// Feedback for everything recorded since the last call.
    pub fn feedback(&mut self, sender_ssrc: u32, media_ssrc: u32) -> Option<TransportCc> {
        if self.ring_count == 0 && self.overflow.is_empty() {
            return None;
        }
        let mask = self.ring.len().saturating_sub(1);
        if self.ring_count > 0 {
            let old_base = self.ring_base;
            let mut steps = 0usize;
            while steps < self.ring.len() {
                if self.ring[(self.ring_base as usize) & mask].is_some() {
                    break;
                }
                self.ring_base = self.ring_base.saturating_add(1);
                steps += 1;
            }
            if self.ring_base != old_base && !self.overflow.is_empty() {
                self.promote_overflow();
            }
        }
        let (first, first_t, last) = if self.overflow.is_empty() {
            let (_, t) = self.ring[(self.ring_base as usize) & mask]?;
            (self.ring_base, t, self.ring_max)
        } else {
            let ring_first = if self.ring_count > 0 {
                self.ring[(self.ring_base as usize) & mask]
            } else {
                None
            };
            let ov_first = self.overflow.iter().next().map(|(&k, &t)| (k, t));
            let (f, ft) = match (ring_first, ov_first) {
                (Some(a), Some(b)) => if a.0 <= b.0 { a } else { b },
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => return None,
            };
            let ov_last = self.overflow.keys().next_back().copied().unwrap_or(0);
            let l = if self.ring_count > 0 { self.ring_max.max(ov_last) } else { ov_last };
            (f, ft, l)
        };
        let base = self.next_base.map_or(first, |b| b.min(first)).max(last.saturating_sub(16383));
        let ref_ticks = first_t / 64_000;
        let reference_time = (((ref_ticks as u32) << 8) as i32) >> 8;
        let mut prev: i128 = (ref_ticks as i128) * 64_000;
        let len = (last - base + 1) as usize;
        let mut deltas = Vec::with_capacity(len);
        let ring_cap = self.ring.len() as u64;
        if self.overflow.is_empty() {
            for s in base..=last {
                let entry = if s >= self.ring_base && s - self.ring_base < ring_cap {
                    self.ring[(s as usize) & mask].take().filter(|e| e.0 == s).map(|e| e.1)
                } else {
                    None
                };
                match entry {
                    Some(t) => {
                        let q = ((t as i128 - prev) / 250).clamp(i16::MIN as i128, i16::MAX as i128) as i32;
                        prev += (q as i128) * 250;
                        deltas.push(Some(q));
                    }
                    None => deltas.push(None),
                }
            }
            // Clear any slots < base that were skipped by the 16383 clamp.
            if self.ring_base < base && self.ring_count > 0 {
                let clear_end = base.min(self.ring_base.saturating_add(ring_cap));
                for s in self.ring_base..clear_end {
                    self.ring[(s as usize) & mask] = None;
                }
            }
            self.ring_count = 0;
        } else {
            for s in base..=last {
                let entry = if self.ring_count > 0 && s >= self.ring_base && s - self.ring_base < ring_cap {
                    self.ring[(s as usize) & mask].filter(|e| e.0 == s).map(|e| e.1)
                } else {
                    self.overflow.get(&s).copied()
                };
                match entry {
                    Some(t) => {
                        let q = ((t as i128 - prev) / 250).clamp(i16::MIN as i128, i16::MAX as i128) as i32;
                        prev += (q as i128) * 250;
                        deltas.push(Some(q));
                    }
                    None => deltas.push(None),
                }
            }
            if self.ring_count > 0 {
                for slot in &mut self.ring {
                    *slot = None;
                }
                self.ring_count = 0;
            }
            self.overflow.clear();
        }
        self.next_base = Some(last.saturating_add(1));
        let fb = TransportCc {
            sender_ssrc,
            media_ssrc,
            base_seq: base as u16,
            reference_time,
            fb_count: self.fb_count,
            deltas,
        };
        self.fb_count = self.fb_count.wrapping_add(1);
        Some(fb)
    }
}

impl TransportCc {
    /// Zero-allocation iterator over `(transport seq, arrival in us relative to reference clock)`.
    #[inline]
    pub fn arrivals_iter(&self) -> impl Iterator<Item = (u16, Option<i64>)> + '_ {
        let mut t = self.reference_time as i64 * 64_000;
        let base = self.base_seq;
        self.deltas.iter().enumerate().map(move |(i, d)| {
            let s = base.wrapping_add(i as u16);
            match d {
                Some(d) => {
                    t = t.saturating_add(*d as i64 * 250);
                    (s, Some(t))
                }
                None => (s, None),
            }
        })
    }

    /// (transport seq, arrival in us relative to the reference clock or None).
    pub fn arrivals(&self) -> Vec<(u16, Option<i64>)> {
        self.arrivals_iter().collect()
    }
}

/// Receive statistics for one source (RFC 3550 A.3 and A.8): loss and interarrival jitter
/// for receiver reports.
#[derive(Clone, Debug, Default)]
pub struct ReceiveStats {
    unwrap: crate::packet::SeqUnwrapper,
    base: Option<u64>,
    max: u64,
    received: u64,
    expected_prior: u64,
    received_prior: u64,
    transit: Option<i64>,
    /// Interarrival jitter times 16 (RFC 3550 A.8).
    jitter16: u64,
    last_sr: u32,
    last_sr_at_ms: Option<u64>,
}

impl ReceiveStats {
    /// One packet: its sequence number, RTP timestamp and arrival in clock-rate units.
    pub fn packet(&mut self, seq: u16, rtp_ts: u32, arrival_ts: u32) {
        let s = self.unwrap.unwrap(seq);
        if self.base.is_none() {
            self.base = Some(s);
            self.max = s;
        }
        self.max = self.max.max(s);
        self.received = self.received.saturating_add(1);
        let transit = arrival_ts.wrapping_sub(rtp_ts) as i32 as i64;
        if let Some(t) = self.transit {
            let d = (transit - t).unsigned_abs();
            self.jitter16 = self
                .jitter16
                .saturating_add(d)
                .saturating_sub(self.jitter16.saturating_add(8) >> 4);
        }
        self.transit = Some(transit);
    }

    /// A sender report arrived: remember its middle NTP bits for LSR/DLSR.
    pub fn sender_report(&mut self, ntp: u64, now_ms: u64) {
        self.last_sr = (ntp >> 16) as u32;
        self.last_sr_at_ms = Some(now_ms);
    }

    pub fn report(&mut self, ssrc: u32, now_ms: u64) -> ReportBlock {
        let base = self.base.unwrap_or(0);
        let expected = if self.base.is_some() { self.max.saturating_sub(base).saturating_add(1) } else { 0 };
        let lost = expected as i128 - self.received as i128;
        let exp_int = expected.saturating_sub(self.expected_prior);
        let rec_int = self.received.saturating_sub(self.received_prior);
        self.expected_prior = expected;
        self.received_prior = self.received;
        let lost_int = exp_int as i128 - rec_int as i128;
        let fraction = if exp_int == 0 || lost_int <= 0 {
            0
        } else {
            ((lost_int << 8) / exp_int as i128).clamp(0, 255) as u8
        };
        let delay_since_last_sr = self.last_sr_at_ms.map_or(0, |t| {
            (now_ms.saturating_sub(t) as u128 * 65536 / 1000).min(u32::MAX as u128) as u32
        });
        ReportBlock {
            ssrc,
            fraction_lost: fraction,
            cumulative_lost: lost.clamp(-0x80_0000, 0x7f_ffff) as i32,
            highest_seq: (self.max.saturating_sub(0x1_0000)) as u32,
            jitter: (self.jitter16 >> 4) as u32,
            last_sr: self.last_sr,
            delay_since_last_sr,
        }
    }
}
