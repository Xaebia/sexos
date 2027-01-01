// SPDX-License-Identifier: GPL-3.0-only
//! RTP payload formats: Opus (RFC 7587), VP8 (RFC 7741), VP9 (RFC 9628, non-flexible mode
//! only) and H.264 (RFC 6184 packetization-mode 1: single NAL, STAP-A, FU-A).
//!
//! A packetizer turns one encoded frame into payloads no larger than `mtu`; the last one
//! gets the RTP marker. A depacketizer takes payloads in sequence order (the jitter buffer
//! does the ordering) and hands back whole frames.
use alloc::vec::Vec;

/// Hard cap on a single depacketized media frame (4 MiB) to bound memory against missing-marker / missing-E floods.
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

pub trait Packetizer {
    fn packetize(&mut self, frame: &[u8], mtu: usize) -> Vec<Vec<u8>>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub data: Vec<u8>,
    pub keyframe: bool,
}

pub trait Depacketizer {
    /// One payload, in sequence order, with its RTP marker.
    fn push(&mut self, payload: &[u8], marker: bool) -> Option<Frame>;

    /// Drop any partial frame buffered so far.
    fn reset(&mut self) {}

    /// Push a payload with its RTP timestamp; drops any incomplete prior frame on timestamp jump.
    fn push_timestamped(&mut self, payload: &[u8], timestamp: u32, marker: bool) -> Option<Frame> {
        let _ = timestamp;
        self.push(payload, marker)
    }
}

/// Opus: one frame per packet, no payload header.
#[derive(Default)]
pub struct Opus;

impl Packetizer for Opus {
    fn packetize(&mut self, frame: &[u8], _mtu: usize) -> Vec<Vec<u8>> {
        alloc::vec![frame.into()]
    }
}
impl Depacketizer for Opus {
    fn push(&mut self, p: &[u8], _marker: bool) -> Option<Frame> {
        (!p.is_empty() && p.len() <= MAX_FRAME_BYTES).then(|| Frame { data: p.into(), keyframe: true })
    }
}

/// VP8 with a 15-bit PictureID in every packet, as browsers send it.
#[derive(Default)]
pub struct Vp8 {
    pub picture_id: u16,
    buf: Vec<u8>,
    started: bool,
    keyframe: bool,
    last_ts: Option<u32>,
}

impl Packetizer for Vp8 {
    fn packetize(&mut self, frame: &[u8], mtu: usize) -> Vec<Vec<u8>> {
        let room = mtu.saturating_sub(4).max(1);
        let pid = self.picture_id & 0x7fff;
        self.picture_id = self.picture_id.wrapping_add(1) & 0x7fff;
        frame
            .chunks(room)
            .enumerate()
            .map(|(i, c)| {
                let mut p = Vec::with_capacity(4 + c.len());
                p.push(0x80 | if i == 0 { 0x10 } else { 0 });
                p.push(0x80);
                p.push(0x80 | (pid >> 8) as u8);
                p.push(pid as u8);
                p.extend_from_slice(c);
                p
            })
            .collect()
    }
}

/// Bytes of the VP8 payload descriptor and its S bit / partition index.
pub fn vp8_descriptor(p: &[u8]) -> Option<(usize, bool, u8)> {
    let b0 = *p.first()?;
    let mut n = 1;
    if b0 & 0x80 != 0 {
        let x = *p.get(1)?;
        n = 2;
        if x & 0x80 != 0 {
            n += if *p.get(n)? & 0x80 != 0 { 2 } else { 1 };
        }
        if x & 0x40 != 0 {
            n += 1;
        }
        if x & 0x30 != 0 {
            n += 1;
        }
    }
    (p.len() >= n).then_some((n, b0 & 0x10 != 0, b0 & 0x07))
}

impl Depacketizer for Vp8 {
    fn reset(&mut self) {
        self.buf = Vec::new();
        self.started = false;
        self.keyframe = false;
        self.last_ts = None;
    }

    fn push_timestamped(&mut self, p: &[u8], timestamp: u32, marker: bool) -> Option<Frame> {
        if self.last_ts.is_some_and(|prev| prev != timestamp) {
            self.reset();
        }
        self.last_ts = Some(timestamp);
        self.push(p, marker)
    }

    fn push(&mut self, p: &[u8], marker: bool) -> Option<Frame> {
        let (n, s, pid) = vp8_descriptor(p)?;
        let data = &p[n..];
        if s && pid == 0 {
            self.buf.clear();
            self.started = true;
            // Frame tag bit 0 (P) clear means a key frame (RFC 6386 9.1).
            self.keyframe = data.first().map_or(false, |b| b & 1 == 0);
        }
        if !self.started {
            return None;
        }
        if data.len() > MAX_FRAME_BYTES.saturating_sub(self.buf.len()) {
            self.reset();
            return None;
        }
        self.buf.extend_from_slice(data);
        if marker {
            self.started = false;
            self.last_ts = None;
            return Some(Frame { data: core::mem::take(&mut self.buf), keyframe: self.keyframe });
        }
        None
    }
}

/// VP9 non-flexible mode: 15-bit PictureID, one spatial layer, scalability structure with
/// the resolution on key frames.
#[derive(Default)]
pub struct Vp9 {
    pub picture_id: u16,
    pub width: u16,
    pub height: u16,
    /// Set before `packetize` when the frame is a key frame.
    pub keyframe: bool,
    buf: Vec<u8>,
    started: bool,
    rx_key: bool,
    last_ts: Option<u32>,
}

impl Packetizer for Vp9 {
    fn packetize(&mut self, frame: &[u8], mtu: usize) -> Vec<Vec<u8>> {
        let pid = self.picture_id & 0x7fff;
        self.picture_id = self.picture_id.wrapping_add(1) & 0x7fff;
        let est_room = mtu.saturating_sub(3).max(1);
        let mut out = Vec::with_capacity(frame.len().div_ceil(est_room).max(1));
        let mut off = 0;
        while off < frame.len() || out.is_empty() {
            let first = off == 0;
            let ss = first && self.keyframe;
            let hl = 3 + if ss { 1 + 4 } else { 0 };
            let n = (frame.len() - off).min(mtu.saturating_sub(hl).max(1));
            let last = off + n >= frame.len();
            let mut p = Vec::with_capacity(hl + n);
            // I P L F B E V Z
            p.push(0x80 | if self.keyframe { 0 } else { 0x40 } | if first { 0x08 } else { 0 } | if last { 0x04 } else { 0 } | if ss { 0x02 } else { 0 });
            p.push(0x80 | (pid >> 8) as u8);
            p.push(pid as u8);
            if ss {
                // N_S=0 (one layer), Y=1, G=0.
                p.push(0x10);
                p.extend_from_slice(&self.width.to_be_bytes());
                p.extend_from_slice(&self.height.to_be_bytes());
            }
            p.extend_from_slice(&frame[off..off + n]);
            out.push(p);
            off += n;
        }
        out
    }
}

/// VP9 payload descriptor: (header bytes, B, E, inter-predicted).
pub fn vp9_descriptor(p: &[u8]) -> Option<(usize, bool, bool, bool)> {
    let b0 = *p.first()?;
    let (i, pb, l, f, b, e, v) =
        (b0 & 0x80 != 0, b0 & 0x40 != 0, b0 & 0x20 != 0, b0 & 0x10 != 0, b0 & 0x08 != 0, b0 & 0x04 != 0, b0 & 0x02 != 0);
    let mut n = 1;
    if i {
        n += if *p.get(n)? & 0x80 != 0 { 2 } else { 1 };
    }
    if l {
        n += if f { 1 } else { 2 };
    }
    if f && pb {
        // Flexible mode reference indices (RFC 9628 4.2: at most 3 P_DIFF octets).
        let mut refs = 0usize;
        loop {
            let r = *p.get(n)?;
            n += 1;
            refs += 1;
            if r & 1 == 0 {
                break;
            }
            if refs >= 3 {
                return None;
            }
        }
    }
    if v {
        let ss = *p.get(n)?;
        n += 1;
        let layers = (ss >> 5) as usize + 1;
        if ss & 0x10 != 0 {
            n += 4 * layers;
        }
        if ss & 0x08 != 0 {
            let groups = *p.get(n)? as usize;
            n += 1;
            for _ in 0..groups {
                let r = (*p.get(n)? >> 2) & 3;
                n += 1 + r as usize;
            }
        }
    }
    (p.len() >= n).then_some((n, b, e, pb))
}

impl Depacketizer for Vp9 {
    fn reset(&mut self) {
        self.buf = Vec::new();
        self.started = false;
        self.rx_key = false;
        self.last_ts = None;
    }

    fn push_timestamped(&mut self, p: &[u8], timestamp: u32, marker: bool) -> Option<Frame> {
        if self.last_ts.is_some_and(|prev| prev != timestamp) {
            self.reset();
        }
        self.last_ts = Some(timestamp);
        self.push(p, marker)
    }

    fn push(&mut self, p: &[u8], marker: bool) -> Option<Frame> {
        let (n, b, e, inter) = vp9_descriptor(p)?;
        if b {
            self.buf.clear();
            self.started = true;
            self.rx_key = !inter;
        }
        if !self.started {
            return None;
        }
        let data = &p[n..];
        if data.len() > MAX_FRAME_BYTES.saturating_sub(self.buf.len()) {
            self.reset();
            return None;
        }
        self.buf.extend_from_slice(data);
        if e || marker {
            self.started = false;
            self.last_ts = None;
            return Some(Frame { data: core::mem::take(&mut self.buf), keyframe: self.rx_key });
        }
        None
    }
}

/// H.264 packetization-mode 1. Frames are Annex B byte streams both ways.
#[derive(Default)]
pub struct H264 {
    buf: Vec<u8>,
    /// Active FU-A start offset in `buf` (including `[0, 0, 0, 1, nal_hdr]`) and 5-bit NAL type.
    fu_start: Option<(usize, u8)>,
    keyframe: bool,
    last_ts: Option<u32>,
}

/// Find the index of the next `[0, 0, 1]` start code at or after `i` using 16-byte SWAR zero-byte scanning.
#[inline]
fn find_start_code(d: &[u8], mut i: usize) -> Option<usize> {
    let len = d.len();
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    while i + 3 <= len {
        let mut advance = 0usize;
        for chunk in d[i..].chunks_exact(16) {
            let w0 = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let w1 = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
            ]);
            let z0 = w0.wrapping_sub(LO) & !w0 & HI;
            let z1 = w1.wrapping_sub(LO) & !w1 & HI;
            if (z0 | z1) == 0 {
                advance += 16;
            } else {
                advance += if z0 != 0 {
                    (z0.trailing_zeros() >> 3) as usize
                } else {
                    8 + (z1.trailing_zeros() >> 3) as usize
                };
                break;
            }
        }
        i += advance;
        if i + 3 > len {
            break;
        }
        if d[i] != 0 {
            i += 1;
            continue;
        }
        if d[i + 1] == 0 {
            while i + 2 < len && d[i + 2] == 0 {
                i += 1;
            }
            if i + 2 < len && d[i + 2] == 1 {
                return Some(i);
            }
            i += 3;
        } else {
            i += 2;
        }
    }
    None
}

/// Split an Annex B stream into NAL units (start codes 00 00 01 or 00 00 00 01).
pub fn annexb_nals(d: &[u8]) -> Vec<&[u8]> {
    let mut v = Vec::with_capacity(4);
    let Some(mut sc) = find_start_code(d, 0) else {
        return v;
    };
    loop {
        let s = sc + 3;
        match find_start_code(d, s) {
            Some(next_sc) => {
                let mut e = next_sc;
                while e > s && d[e - 1] == 0 {
                    e -= 1;
                }
                if e > s {
                    v.push(&d[s..e]);
                }
                sc = next_sc;
            }
            None => {
                if d.len() > s {
                    v.push(&d[s..]);
                }
                break;
            }
        }
    }
    v
}

impl Packetizer for H264 {
    fn packetize(&mut self, frame: &[u8], mtu: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(frame.len() / mtu.max(1) + 2);
        let mut stap: Vec<&[u8]> = Vec::with_capacity(4);
        let mut stap_bytes = 1usize; // 1-byte STAP-A header
        let flush = |stap: &mut Vec<&[u8]>, stap_bytes: &mut usize, out: &mut Vec<Vec<u8>>| {
            match stap.len() {
                0 => {}
                1 => out.push(stap[0].to_vec()),
                _ => {
                    let mut nri = 0u8;
                    for n in stap.iter() {
                        let c = n[0] & 0x60;
                        if c > nri {
                            nri = c;
                        }
                    }
                    let mut p = Vec::with_capacity(*stap_bytes);
                    p.push(nri | 24);
                    for n in stap.iter() {
                        p.extend_from_slice(&(n.len() as u16).to_be_bytes());
                        p.extend_from_slice(n);
                    }
                    out.push(p);
                }
            }
            stap.clear();
            *stap_bytes = 1;
        };
        let mut sc = match find_start_code(frame, 0) {
            Some(x) => x,
            None => return out,
        };
        loop {
            let s = sc + 3;
            let (next_opt, e) = match find_start_code(frame, s) {
                Some(next_sc) => {
                    let mut e = next_sc;
                    while e > s && frame[e - 1] == 0 {
                        e -= 1;
                    }
                    (Some(next_sc), e)
                }
                None => (None, frame.len()),
            };
            if e > s {
                let nal = &frame[s..e];
                if (nal[0] & 0x1f) != 9 {
                    if nal.len() == 1 || nal.len() <= mtu.min(u16::MAX as usize) {
                        if stap_bytes + 2 + nal.len() > mtu {
                            flush(&mut stap, &mut stap_bytes, &mut out);
                        }
                        stap.push(nal);
                        stap_bytes += 2 + nal.len();
                    } else {
                        flush(&mut stap, &mut stap_bytes, &mut out);
                        let (hdr, body) = (nal[0], &nal[1..]);
                        let room = mtu.saturating_sub(2).max(1);
                        let n_chunks = body.len().div_ceil(room);
                        let fua_hdr0 = (hdr & 0xe0) | 28;
                        let nal_ty = hdr & 0x1f;
                        for (i, c) in body.chunks(room).enumerate() {
                            let mut p = Vec::with_capacity(2 + c.len());
                            p.push(fua_hdr0);
                            p.push(
                                if i == 0 { 0x80 } else { 0 }
                                    | if i + 1 == n_chunks { 0x40 } else { 0 }
                                    | nal_ty,
                            );
                            p.extend_from_slice(c);
                            out.push(p);
                        }
                    }
                }
            }
            match next_opt {
                Some(next_sc) => sc = next_sc,
                None => break,
            }
        }
        flush(&mut stap, &mut stap_bytes, &mut out);
        out
    }
}

impl H264 {
    #[inline]
    fn abort_fu(&mut self) {
        if let Some((start, _)) = self.fu_start.take() {
            self.buf.truncate(start);
        }
    }

    fn nal(&mut self, n: &[u8]) -> bool {
        if n.is_empty() {
            return true;
        }
        if 4usize.saturating_add(n.len()) > MAX_FRAME_BYTES.saturating_sub(self.buf.len()) {
            self.reset();
            return false;
        }
        if matches!(n[0] & 0x1f, 5 | 7) {
            self.keyframe = true;
        }
        self.buf.reserve(4 + n.len());
        self.buf.extend_from_slice(&[0, 0, 0, 1]);
        self.buf.extend_from_slice(n);
        true
    }
}

impl Depacketizer for H264 {
    fn reset(&mut self) {
        self.buf = Vec::new();
        self.fu_start = None;
        self.keyframe = false;
        self.last_ts = None;
    }

    fn push_timestamped(&mut self, p: &[u8], timestamp: u32, marker: bool) -> Option<Frame> {
        if self.last_ts.is_some_and(|prev| prev != timestamp) {
            self.reset();
        }
        self.last_ts = Some(timestamp);
        self.push(p, marker)
    }

    fn push(&mut self, p: &[u8], marker: bool) -> Option<Frame> {
        let t = p.first()? & 0x1f;
        match t {
            1..=23 => {
                self.abort_fu();
                if !self.nal(p) {
                    return None;
                }
            }
            24 => {
                self.abort_fu();
                let mut d = &p[1..];
                while d.len() >= 2 {
                    let n = u16::from_be_bytes([d[0], d[1]]) as usize;
                    if d.len() < 2 + n {
                        break;
                    }
                    if !self.nal(&d[2..2 + n]) {
                        return None;
                    }
                    d = &d[2 + n..];
                }
            }
            28 if p.len() >= 2 => {
                let (s, e) = (p[1] & 0x80 != 0, p[1] & 0x40 != 0);
                // RFC 6184 5.8: S and E bits MUST NOT both be set in the same FU-A header.
                if s && e {
                    self.abort_fu();
                    return None;
                }
                let nal_ty = p[1] & 0x1f;
                let frag = &p[2..];
                if s {
                    self.abort_fu();
                    if 5usize.saturating_add(frag.len()) > MAX_FRAME_BYTES.saturating_sub(self.buf.len()) {
                        self.reset();
                        return None;
                    }
                    let start = self.buf.len();
                    let nal_hdr = (p[0] & 0xe0) | nal_ty;
                    self.buf.reserve(5 + frag.len());
                    self.buf.extend_from_slice(&[0, 0, 0, 1, nal_hdr]);
                    self.buf.extend_from_slice(frag);
                    self.fu_start = Some((start, nal_ty));
                } else if let Some((_, active_ty)) = self.fu_start {
                    if active_ty != nal_ty {
                        self.abort_fu();
                        return None;
                    }
                    if frag.len() > MAX_FRAME_BYTES.saturating_sub(self.buf.len()) {
                        self.reset();
                        return None;
                    }
                    self.buf.extend_from_slice(frag);
                    if e {
                        if matches!(active_ty, 5 | 7) {
                            self.keyframe = true;
                        }
                        self.fu_start = None;
                    }
                }
            }
            _ => {}
        }
        if marker {
            self.abort_fu();
            self.last_ts = None;
            if !self.buf.is_empty() {
                let key = core::mem::take(&mut self.keyframe);
                return Some(Frame { data: core::mem::take(&mut self.buf), keyframe: key });
            }
            self.keyframe = false;
        }
        None
    }
}
