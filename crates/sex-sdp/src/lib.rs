// SPDX-License-Identifier: GPL-3.0-only
//! SDP (RFC 8866) as WebRTC uses it (JSEP, RFC 8829): the offers and answers a
//! peer connection trades with a signalling server.
//!
//! No I/O. `Session::parse` reads a description; `Display` writes one back with CRLF line
//! ends. Every attribute is kept in its place as text, so a parsed description writes back
//! line for line. The attributes WebRTC reads have typed forms in `attr`
//! (rtpmap, fmtp, rtcp-fb, extmap, ssrc, ssrc-group, msid, simulcast, rid, candidate,
//! fingerprint, setup, group, ice-ufrag/pwd/options, sctp-port, direction): read them with
//! `Attributes::get` and `Attributes::all`, add them with `push`.
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod attr;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
pub use attr::*;

/// Maximum SDP input size accepted by `Session::parse` (256 KiB).
pub const MAX_SDP_BYTES: usize = 256 * 1024;
/// Maximum lines accepted in one SDP description.
pub const MAX_LINES: usize = 4096;
/// Maximum `m=` media sections accepted per SDP description.
pub const MAX_MEDIA: usize = 64;
/// Maximum session-level `a=` attributes accepted per SDP description.
pub const MAX_SESSION_ATTRIBUTES: usize = 512;
/// Maximum media-level `a=` attributes accepted per `m=` section.
pub const MAX_MEDIA_ATTRIBUTES: usize = 1024;
/// Maximum total `a=` attributes accepted across an SDP description.
pub const MAX_TOTAL_ATTRIBUTES: usize = 4096;
/// Maximum formats allowed on one `m=` line (RTP has 128 payload types).
pub const MAX_FORMATS: usize = 128;
/// Maximum `c=` connection lines allowed in one `m=` section.
pub const MAX_CONNECTIONS: usize = 16;
/// Maximum `b=` bandwidth lines allowed per session or media section.
pub const MAX_BANDWIDTHS: usize = 16;
/// Maximum `t=` timing lines allowed per session.
pub const MAX_TIMINGS: usize = 16;
/// Maximum `r=` repeat lines allowed per timing entry.
pub const MAX_REPEATS: usize = 16;
/// Maximum `e=` email or `p=` phone lines allowed per session.
pub const MAX_CONTACTS: usize = 16;

// --- Borrow-free 8-byte SWAR byte classification (C0, DEL, C1 / high-bit) ---

const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const ADD60: u64 = 0x6060_6060_6060_6060;
const ADD5F: u64 = 0x5f5f_5f5f_5f5f_5f5f;

#[inline(always)]
pub(crate) fn is_bad_line_byte(b: u8) -> bool {
    (b < 0x20 && b != b'\t') || b >= 0x7F
}

#[inline(always)]
pub(crate) fn is_bad_token_byte(b: u8) -> bool {
    b.wrapping_sub(0x21) >= 0x5E
}

/// Fast 6-instruction borrow-free 8-byte SWAR mask: bit 7 is set in each lane
/// containing any byte `< 0x20` or `>= 0x7F` (including `\t`, `\r`, `\n`, `\0`, C0, DEL, C1+).
#[inline(always)]
fn swar_ctrl_or_high_mask(w: u64) -> u64 {
    let low = w & LOW7;
    let lt20 = !low.wrapping_add(ADD60) & HIGHS;
    let is_del = low.wrapping_add(ONES) & HIGHS;
    (w & HIGHS) | is_del | lt20
}

/// Returns a bitmask with bit 7 set in each lane containing a non-token byte
/// (`b <= 0x20 || b >= 0x7F`), with zero cross-lane borrow/carry.
#[inline(always)]
fn swar_bad_token_mask(w: u64) -> u64 {
    let low = w & LOW7;
    let le20 = !low.wrapping_add(ADD5F) & HIGHS;
    let is_del = low.wrapping_add(ONES) & HIGHS;
    (w & HIGHS) | is_del | le20
}

#[inline]
pub(crate) fn has_line_ctrl(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i + 8 <= b.len() {
        let w = u64::from_le_bytes([
            b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
        ]);
        let bad = swar_ctrl_or_high_mask(w);
        if bad != 0 {
            let idx = i + ((bad.trailing_zeros() as usize) >> 3);
            if b[idx] != b'\t' {
                return true;
            }
            i = idx + 1;
            continue;
        }
        i += 8;
    }
    let mut bad = false;
    while i < b.len() {
        bad |= is_bad_line_byte(b[i]);
        i += 1;
    }
    bad
}

#[inline]
pub(crate) fn has_token_bad(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return true;
    }
    let mut i = 0;
    while i + 8 <= b.len() {
        let w = u64::from_le_bytes([
            b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
        ]);
        if swar_bad_token_mask(w) != 0 {
            return true;
        }
        i += 8;
    }
    let mut bad = false;
    while i < b.len() {
        bad |= is_bad_token_byte(b[i]);
        i += 1;
    }
    bad
}

#[inline]
fn has_attr_name_bad(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return true;
    }
    let mut bad = false;
    for &c in b {
        bad |= is_bad_token_byte(c) | (c == b':');
    }
    bad
}

#[inline]
pub(crate) fn trim_ascii_ws(s: &str) -> &str {
    let b = s.as_bytes();
    let mut start = 0;
    while start < b.len() && (b[start] == b' ' || b[start] == b'\t') {
        start += 1;
    }
    let mut end = b.len();
    while end > start && (b[end - 1] == b' ' || b[end - 1] == b'\t') {
        end -= 1;
    }
    &s[start..end]
}

// --- Fast single-pass ASCII unsigned integer parsers ---

#[inline]
pub(crate) fn parse_u64(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    if b.len() <= 19 {
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u64;
        }
        return Some(acc);
    }
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(acc)
}

#[inline]
pub(crate) fn parse_u32(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut acc: u32 = 0;
    if b.len() <= 9 {
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u32;
        }
        return Some(acc);
    }
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u32)?;
    }
    Some(acc)
}

#[inline]
pub(crate) fn parse_u16(s: &str) -> Option<u16> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut acc: u16 = 0;
    if b.len() <= 4 {
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u16;
        }
        return Some(acc);
    }
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u16)?;
    }
    Some(acc)
}

#[inline]
pub(crate) fn parse_pt(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    if b.len() <= 3 {
        let mut acc: u16 = 0;
        for &c in b {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            acc = acc * 10 + d as u16;
        }
        return (acc <= 127).then_some(acc as u8);
    }
    let mut acc: u8 = 0;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d)?;
    }
    (acc <= 127).then_some(acc)
}

// --- Fast stack integer formatting (zero core::fmt overhead) ---

const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
pub(crate) fn fmt_u64_into(mut v: u64, buf: &mut [u8; 20]) -> usize {
    let mut i = 20;
    while v >= 100 {
        let pair = ((v % 100) as usize) * 2;
        v /= 100;
        i -= 2;
        buf[i] = DEC_PAIRS[pair];
        buf[i + 1] = DEC_PAIRS[pair + 1];
    }
    if v >= 10 {
        let pair = (v as usize) * 2;
        i -= 2;
        buf[i] = DEC_PAIRS[pair];
        buf[i + 1] = DEC_PAIRS[pair + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    i
}

#[inline]
pub(crate) fn push_u64(out: &mut String, v: u64) {
    let mut buf = [0u8; 20];
    let start = fmt_u64_into(v, &mut buf);
    if let Ok(s) = core::str::from_utf8(&buf[start..]) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_u32(out: &mut String, v: u32) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_u16(out: &mut String, v: u16) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_u8(out: &mut String, v: u8) {
    if v < 10 {
        out.push((b'0' + v) as char);
    } else if v < 100 {
        let p = (v as usize) * 2;
        out.push(DEC_PAIRS[p] as char);
        out.push(DEC_PAIRS[p + 1] as char);
    } else {
        out.push((b'0' + v / 100) as char);
        let p = ((v % 100) as usize) * 2;
        out.push(DEC_PAIRS[p] as char);
        out.push(DEC_PAIRS[p + 1] as char);
    }
}

#[inline]
fn u64_dec_len(v: u64) -> usize {
    if v < 10 {
        1
    } else if v < 100 {
        2
    } else if v < 1_000 {
        3
    } else if v < 10_000 {
        4
    } else if v < 100_000 {
        5
    } else if v < 1_000_000 {
        6
    } else if v < 10_000_000 {
        7
    } else if v < 100_000_000 {
        8
    } else if v < 1_000_000_000 {
        9
    } else if v < 10_000_000_000 {
        10
    } else {
        let mut n = 10;
        let mut x = v / 10_000_000_000;
        while x > 0 {
            n += 1;
            x /= 10;
        }
        n
    }
}

#[inline]
pub(crate) fn push_safe_str(out: &mut String, s: &str) {
    if !has_line_ctrl(s) {
        out.push_str(s);
        return;
    }
    push_safe_str_slow(out, s);
}

#[cold]
fn push_safe_str_slow(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if is_bad_line_byte(bytes[i]) {
            if start < i {
                out.push_str(&s[start..i]);
            }
            if bytes[i] >= 0x80 {
                i += 1;
                while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                    i += 1;
                }
            } else {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Stack-buffered formatter sink to collapse hundreds of tiny `f.write_str`
/// virtual calls inside `fmt::Display` into 2 KiB flushes.
struct FmtBuf<'a, 'b> {
    f: &'a mut fmt::Formatter<'b>,
    buf: [u8; 2048],
    len: usize,
}

impl<'a, 'b> FmtBuf<'a, 'b> {
    #[inline]
    fn new(f: &'a mut fmt::Formatter<'b>) -> Self {
        Self { f, buf: [0u8; 2048], len: 0 }
    }

    #[inline]
    fn flush(&mut self) -> fmt::Result {
        if self.len > 0 {
            if let Ok(s) = core::str::from_utf8(&self.buf[..self.len]) {
                self.f.write_str(s)?;
            }
            self.len = 0;
        }
        Ok(())
    }

    #[inline]
    fn push_ascii(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        if bytes.len() > self.buf.len() - self.len {
            self.flush()?;
            if bytes.len() > self.buf.len() {
                return self.f.write_str(s);
            }
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }

    #[inline]
    fn push_safe(&mut self, s: &str) -> fmt::Result {
        if !has_line_ctrl(s) {
            return self.push_ascii(s);
        }
        self.push_safe_slow(s)
    }

    #[cold]
    fn push_safe_slow(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if is_bad_line_byte(bytes[i]) {
                if start < i {
                    self.push_ascii(&s[start..i])?;
                }
                if bytes[i] >= 0x80 {
                    i += 1;
                    while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
                start = i;
            } else {
                i += 1;
            }
        }
        if start < bytes.len() {
            self.push_ascii(&s[start..])?;
        }
        Ok(())
    }

    #[inline]
    fn push_u64(&mut self, v: u64) -> fmt::Result {
        let mut tmp = [0u8; 20];
        let start = fmt_u64_into(v, &mut tmp);
        let n = 20 - start;
        if n > self.buf.len() - self.len {
            self.flush()?;
        }
        self.buf[self.len..self.len + n].copy_from_slice(&tmp[start..]);
        self.len += n;
        Ok(())
    }
}

/// Why a description was refused: the line (from 1) and what was wrong with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error { pub line: usize, pub what: &'static str }
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result { write!(f, "SDP line {}: {}", self.line, self.what) }
}

/// `o=`: who made the description, and its version (raised on each new offer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Origin { pub username: String, pub session_id: u64, pub session_version: u64, pub net: String, pub family: String, pub address: String }
impl Default for Origin {
    fn default() -> Self {
        Origin { username: "-".into(), session_id: 0, session_version: 2, net: "IN".into(), family: "IP4".into(), address: "127.0.0.1".into() }
    }
}

/// `c=`: network, family and address (with any `/ttl` kept as written).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connection { pub net: String, pub family: String, pub address: String }
impl Connection {
    /// The `c=IN IP4 0.0.0.0` every WebRTC section carries.
    pub fn none() -> Self { Connection { net: "IN".into(), family: "IP4".into(), address: "0.0.0.0".into() } }
}

/// `b=AS:2000`, `b=TIAS:...`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bandwidth { pub kind: String, pub value: u64 }

/// `t=` and the `r=` lines after it.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Timing { pub start: u64, pub stop: u64, pub repeats: Vec<String> }

/// One `a=` line: `a=name:value`, or `a=name` for a flag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute { pub name: String, pub value: Option<String> }
impl Attribute {
    pub fn new(name: &str, value: Option<&str>) -> Self { Attribute { name: name.into(), value: value.map(Into::into) } }
    pub fn flag(name: &str) -> Self { Attribute { name: name.into(), value: None } }

    /// Splits a line that has already passed SWAR line validation (only `0x20..=0x7E` and `\t`).
    #[inline]
    fn split_clean(s: &str, line: usize) -> Result<(&str, Option<&str>), Error> {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b':' {
                if i == 0 {
                    return Err(Error { line, what: "a= name must be a non-empty token" });
                }
                return Ok((&s[..i], Some(&s[i + 1..])));
            }
            if b == b' ' || b == b'\t' {
                return Err(Error { line, what: "a= name must be a non-empty token" });
            }
            i += 1;
        }
        if bytes.is_empty() {
            return Err(Error { line, what: "a= name must be a non-empty token" });
        }
        Ok((s, None))
    }
}

/// The whole description.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Session {
    pub version: u32,
    pub origin: Origin,
    pub name: String,
    pub info: Option<String>,
    pub uri: Option<String>,
    pub emails: Vec<String>,
    pub phones: Vec<String>,
    pub connection: Option<Connection>,
    pub bandwidths: Vec<Bandwidth>,
    pub timing: Vec<Timing>,
    pub zone: Option<String>,
    pub key: Option<String>,
    pub attributes: Vec<Attribute>,
    pub media: Vec<Media>,
}

/// One `m=` section and its lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Media {
    /// audio, video or application.
    pub kind: String,
    pub port: u16,
    /// The `/n` after the port, if written.
    pub ports: Option<u16>,
    /// UDP/TLS/RTP/SAVPF for media, UDP/DTLS/SCTP for data channels.
    pub proto: String,
    /// Payload types (or `webrtc-datachannel`).
    pub formats: Vec<String>,
    pub info: Option<String>,
    pub connections: Vec<Connection>,
    pub bandwidths: Vec<Bandwidth>,
    pub key: Option<String>,
    pub attributes: Vec<Attribute>,
}

impl Media {
    /// A section on the discard port 9 with `c=IN IP4 0.0.0.0`, as JSEP writes them.
    pub fn new(kind: &str, proto: &str, formats: &[&str]) -> Self {
        Media {
            kind: kind.into(), port: 9, ports: None, proto: proto.into(),
            formats: formats.iter().map(|f| (*f).into()).collect(),
            info: None, connections: alloc::vec![Connection::none()], bandwidths: Vec::new(), key: None, attributes: Vec::new(),
        }
    }
    /// The section's `a=mid` (RFC 8285 caps header extension values at 255 bytes).
    pub fn mid(&self) -> Option<&str> {
        self.value("mid").filter(|m| !has_token_bad(m) && m.len() <= 255)
    }
    /// Port 0: a section that was rejected or stopped.
    pub fn rejected(&self) -> bool { self.port == 0 }
    /// The payload types as numbers (RTP sections; RFC 3550 restricts payload types to 0..=127).
    pub fn payload_types(&self) -> Vec<u8> {
        let mut pts = Vec::with_capacity(self.formats.len());
        for f in &self.formats {
            if let Some(pt) = parse_pt(f) {
                pts.push(pt);
            }
        }
        pts
    }
    /// Each payload type with its rtpmap, fmtp and rtcp-fb lines, in `m=` order.
    /// Single-pass O(A + P) with O(1) direct-address payload-type dispatch.
    pub fn codecs(&self) -> Vec<Codec> {
        let pts = self.payload_types();
        if pts.is_empty() {
            return Vec::new();
        }
        // Direct-address lookup table: payload type (0..=127) -> first codec slot index.
        let mut pt_slot = [0xFFu8; 128];
        let mut codecs = Vec::with_capacity(pts.len());
        let mut has_dup_pt = false;
        for &pt in &pts {
            let slot = codecs.len();
            if pt_slot[pt as usize] == 0xFF && slot < 0xFF {
                pt_slot[pt as usize] = slot as u8;
            } else {
                has_dup_pt = true;
            }
            codecs.push(Codec { pt, rtpmap: None, fmtp: None, feedback: Vec::new() });
        }

        for a in &self.attributes {
            let nb = a.name.as_bytes();
            match nb.len() {
                6 if nb == b"rtpmap" => {
                    if let Some(raw) = a.value.as_deref() {
                        if let Some((pt, rest)) = parse_leading_pt(raw) {
                            let slot = pt_slot[pt as usize];
                            if slot != 0xFF && codecs[slot as usize].rtpmap.is_none() {
                                if let Some(r) = Rtpmap::parse_after_pt(pt, rest) {
                                    codecs[slot as usize].rtpmap = Some(r);
                                }
                            }
                        }
                    }
                }
                4 if nb == b"fmtp" => {
                    if let Some(raw) = a.value.as_deref() {
                        if let Some((pt, rest)) = parse_leading_pt(raw) {
                            let slot = pt_slot[pt as usize];
                            if slot != 0xFF && codecs[slot as usize].fmtp.is_none() && !has_line_ctrl(rest) {
                                codecs[slot as usize].fmtp = Some(String::from(trim_ascii_ws(rest)));
                            }
                        }
                    }
                }
                7 if nb == b"rtcp-fb" => {
                    if let Some(raw) = a.value.as_deref() {
                        if let Some(fb) = RtcpFb::parse_for_pt_table(raw, &pt_slot) {
                            match fb.pt {
                                Some(p) => {
                                    let slot = pt_slot[p as usize];
                                    if slot != 0xFF {
                                        let fv = &mut codecs[slot as usize].feedback;
                                        if fv.is_empty() {
                                            fv.reserve(6);
                                        }
                                        fv.push(fb);
                                    }
                                }
                                None => {
                                    for c in &mut codecs {
                                        if c.feedback.is_empty() {
                                            c.feedback.reserve(6);
                                        }
                                        c.feedback.push(fb.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if has_dup_pt {
            for i in 0..codecs.len() {
                let first = pt_slot[codecs[i].pt as usize] as usize;
                if first != i && first < codecs.len() {
                    let rtpmap = codecs[first].rtpmap.clone();
                    let fmtp = codecs[first].fmtp.clone();
                    let feedback = codecs[first].feedback.clone();
                    codecs[i].rtpmap = rtpmap;
                    codecs[i].fmtp = fmtp;
                    codecs[i].feedback = feedback;
                }
            }
        }
        codecs
    }
}

/// One payload type of a section, gathered from its lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Codec { pub pt: u8, pub rtpmap: Option<Rtpmap>, pub fmtp: Option<String>, pub feedback: Vec<RtcpFb> }
impl Codec {
    pub fn name(&self) -> Option<&str> { self.rtpmap.as_ref().map(|r| r.encoding.as_str()) }
}

/// Reading and adding attributes, the same at session and media level.
pub trait Attributes {
    fn attributes(&self) -> &[Attribute];
    fn attributes_mut(&mut self) -> &mut Vec<Attribute>;
    /// The first `a=name:value`'s value.
    #[inline]
    fn value(&self, name: &str) -> Option<&str> {
        let nb = name.as_bytes();
        self.attributes().iter().find(|a| a.name.as_bytes() == nb).and_then(|a| a.value.as_deref())
    }
    #[inline]
    fn has(&self, name: &str) -> bool {
        let nb = name.as_bytes();
        self.attributes().iter().any(|a| a.name.as_bytes() == nb)
    }
    /// The first attribute of this type that parses.
    #[inline]
    fn get<T: Attr>(&self) -> Option<T> {
        let nb = T::NAME.as_bytes();
        self.attributes().iter().filter(|a| a.name.as_bytes() == nb).find_map(|a| T::parse(a.value.as_deref()))
    }
    /// Every attribute of this type that parses, in order.
    #[inline]
    fn all<T: Attr>(&self) -> Vec<T> {
        let nb = T::NAME.as_bytes();
        let mut out = Vec::new();
        for a in self.attributes() {
            if a.name.as_bytes() == nb {
                if let Some(parsed) = T::parse(a.value.as_deref()) {
                    out.push(parsed);
                }
            }
        }
        out
    }
    /// sendrecv, sendonly, recvonly or inactive, if one is written here.
    #[inline]
    fn direction(&self) -> Option<Direction> {
        self.attributes().iter().find_map(|a| Direction::from_name(&a.name))
    }
    /// Sets the direction, replacing any written one.
    fn set_direction(&mut self, d: Direction) {
        let v = self.attributes_mut();
        match v.iter().position(|a| Direction::from_name(&a.name).is_some()) {
            Some(i) => v[i] = Attribute::flag(d.as_str()),
            None => v.push(Attribute::flag(d.as_str())),
        }
    }
    fn push<T: Attr>(&mut self, a: T) { let value = a.value(); self.attributes_mut().push(Attribute { name: T::NAME.into(), value }); }
    fn push_flag(&mut self, name: &str) { self.attributes_mut().push(Attribute::flag(name)); }
    /// Drops every attribute named `name`.
    fn remove(&mut self, name: &str) { self.attributes_mut().retain(|a| a.name != name); }
}
impl Attributes for Session {
    fn attributes(&self) -> &[Attribute] { &self.attributes }
    fn attributes_mut(&mut self) -> &mut Vec<Attribute> { &mut self.attributes }
}
impl Attributes for Media {
    fn attributes(&self) -> &[Attribute] { &self.attributes }
    fn attributes_mut(&mut self) -> &mut Vec<Attribute> { &mut self.attributes }
}

// --- Section parsing helpers (zero intermediate Vec allocations) ---

fn connection(v: &str, line: usize) -> Result<Connection, Error> {
    let mut w = v.split_ascii_whitespace();
    match (w.next(), w.next(), w.next(), w.next()) {
        (Some(n), Some(f), Some(a), None) => Ok(Connection { net: n.into(), family: f.into(), address: a.into() }),
        _ => Err(Error { line, what: "c= needs network, family and address" }),
    }
}

fn bandwidth(v: &str, line: usize) -> Result<Bandwidth, Error> {
    let (k, n) = v.split_once(':').ok_or(Error { line, what: "b= needs type:value" })?;
    if has_token_bad(k) {
        return Err(Error { line, what: "b= type must be a non-empty token" });
    }
    let value = parse_u64(trim_ascii_ws(n)).ok_or(Error { line, what: "b= value is not a number" })?;
    Ok(Bandwidth { kind: k.into(), value })
}

// O(1) bitmask for single-valued section attributes.
const U_DIR: u8 = 1 << 0;
const U_MID: u8 = 1 << 1;
const U_SETUP: u8 = 1 << 2;
const U_ICE_UFRAG: u8 = 1 << 3;
const U_ICE_PWD: u8 = 1 << 4;

#[inline]
fn check_unique_attr_fast(mask: &mut u8, name: &str, value: Option<&str>, line: usize) -> Result<(), Error> {
    let nb = name.as_bytes();
    match nb.len() {
        3 if nb == b"mid" => {
            if *mask & U_MID != 0 {
                return Err(Error { line, what: "duplicate single-valued attribute" });
            }
            let ok = value.is_some_and(|v| {
                let t = trim_ascii_ws(v);
                !t.is_empty() && t.len() <= 255 && !has_token_bad(t)
            });
            if !ok {
                return Err(Error { line, what: "mid attribute must be a non-empty token <= 255 bytes" });
            }
            *mask |= U_MID;
        }
        5 if nb == b"setup" => {
            if *mask & U_SETUP != 0 {
                return Err(Error { line, what: "duplicate single-valued attribute" });
            }
            *mask |= U_SETUP;
        }
        7 if nb == b"ice-pwd" => {
            if *mask & U_ICE_PWD != 0 {
                return Err(Error { line, what: "duplicate single-valued attribute" });
            }
            let ok = value.is_some_and(|v| {
                let t = trim_ascii_ws(v);
                !t.is_empty() && t.len() <= 256 && !has_token_bad(t)
            });
            if !ok {
                return Err(Error { line, what: "ICE credential must be a non-empty token <= 256 bytes" });
            }
            *mask |= U_ICE_PWD;
        }
        8 if Direction::from_name(name).is_some() => {
            if *mask & U_DIR != 0 {
                return Err(Error { line, what: "duplicate or contradictory direction attribute" });
            }
            *mask |= U_DIR;
        }
        9 if nb == b"ice-ufrag" => {
            if *mask & U_ICE_UFRAG != 0 {
                return Err(Error { line, what: "duplicate single-valued attribute" });
            }
            let ok = value.is_some_and(|v| {
                let t = trim_ascii_ws(v);
                !t.is_empty() && t.len() <= 256 && !has_token_bad(t)
            });
            if !ok {
                return Err(Error { line, what: "ICE credential must be a non-empty token <= 256 bytes" });
            }
            *mask |= U_ICE_UFRAG;
        }
        _ => {}
    }
    Ok(())
}

fn origin(v: &str, line: usize) -> Result<Origin, Error> {
    let mut w = v.split_ascii_whitespace();
    let username = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    let sid = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    let sver = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    let net = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    let family = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    let address = w.next().ok_or(Error { line, what: "o= needs six fields" })?;
    if w.next().is_some() {
        return Err(Error { line, what: "o= needs six fields" });
    }
    Ok(Origin {
        username: username.into(),
        session_id: parse_u64(sid).ok_or(Error { line, what: "o= session id is not a number" })?,
        session_version: parse_u64(sver).ok_or(Error { line, what: "o= version is not a number" })?,
        net: net.into(),
        family: family.into(),
        address: address.into(),
    })
}

fn media(v: &str, line: usize) -> Result<Media, Error> {
    let mut w = v.split_ascii_whitespace();
    let kind = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let port = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let proto = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let (port, ports) = match port.split_once('/') {
        Some((p, n)) => {
            let p = parse_u16(p).ok_or(Error { line, what: "m= port" })?;
            let n = parse_u16(n).ok_or(Error { line, what: "m= port count" })?;
            if n == 0 || (p as u32) + (n as u32) - 1 > u16::MAX as u32 {
                return Err(Error { line, what: "m= port range out of bounds" });
            }
            (p, Some(n))
        }
        None => (parse_u16(port).ok_or(Error { line, what: "m= port" })?, None),
    };
    let mut formats = Vec::with_capacity(8);
    for f in w {
        if formats.len() >= MAX_FORMATS {
            return Err(Error { line, what: "too many m= formats" });
        }
        formats.push(String::from(f));
    }
    if formats.is_empty() {
        return Err(Error { line, what: "m= needs at least one format" });
    }
    Ok(Media {
        kind: kind.into(), port, ports, proto: proto.into(), formats,
        info: None, connections: Vec::new(), bandwidths: Vec::new(), key: None,
        attributes: Vec::with_capacity(32),
    })
}

impl Session {
    /// An empty description as JSEP starts one: `v=0`, `s=-`, `t=0 0`.
    pub fn new(session_id: u64) -> Self {
        Session {
            origin: Origin { session_id, ..Origin::default() }, name: "-".into(),
            timing: alloc::vec![Timing::default()], ..Session::default()
        }
    }

    /// Reads a description. Lines may end in CRLF or LF. Unknown attributes are kept.
    /// Single-pass 8-byte SWAR line framing + C0/DEL/C1 validation + O(1) duplicate checks.
    pub fn parse(text: &str) -> Result<Session, Error> {
        let bytes = text.as_bytes();
        if bytes.len() > MAX_SDP_BYTES {
            return Err(Error { line: 1, what: "SDP exceeds maximum size" });
        }
        let mut s = Session {
            name: String::new(),
            attributes: Vec::with_capacity(8),
            media: Vec::with_capacity(4),
            ..Session::default()
        };
        let mut seen_v = false;
        let mut seen_o = false;
        let mut seen_s = false;
        let mut total_attrs = 0usize;
        let mut session_unique = 0u8;
        let mut media_unique = 0u8;

        let mut pos = 0usize;
        let mut line = 0usize;
        let mut finished = false;

        while !finished {
            line += 1;
            if line > MAX_LINES {
                return Err(Error { line, what: "SDP exceeds maximum line count" });
            }
            let start = pos;
            let mut at = pos;

            // Flat 6-instruction 8-byte SWAR scan: stops on \r, \n, C0, DEL, or >= 0x80.
            while at + 8 <= bytes.len() {
                let w = u64::from_le_bytes([
                    bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3],
                    bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7],
                ]);
                let bad = swar_ctrl_or_high_mask(w);
                if bad != 0 {
                    at += (bad.trailing_zeros() as usize) >> 3;
                    break;
                }
                at += 8;
            }
            let end = loop {
                if at == bytes.len() {
                    finished = true;
                    break at;
                }
                let b = bytes[at];
                if !is_bad_line_byte(b) {
                    at += 1;
                    continue;
                }
                if b == b'\n' {
                    pos = at + 1;
                    break at;
                }
                if b == b'\r' {
                    if at + 1 < bytes.len() && bytes[at + 1] == b'\n' {
                        pos = at + 2;
                        break at;
                    }
                    return Err(Error { line, what: "SDP line contains NUL or bare CR" });
                }
                return Err(Error { line, what: "SDP line contains forbidden control or non-ASCII byte" });
            };

            let len = end - start;
            if len == 0 {
                continue;
            }
            if len < 2 || bytes[start + 1] != b'=' {
                if bytes[start..end].iter().all(|&b| b == b' ' || b == b'\t') {
                    continue;
                }
                return Err(Error { line, what: "a line is type=value" });
            }

            let tag = bytes[start];
            let v = &text[start + 2..end];

            if let Some(m) = s.media.last_mut() {
                match tag {
                    b'a' => {
                        if m.attributes.len() >= MAX_MEDIA_ATTRIBUTES || total_attrs >= MAX_TOTAL_ATTRIBUTES {
                            return Err(Error { line, what: "too many a= lines" });
                        }
                        let (aname, aval) = Attribute::split_clean(v, line)?;
                        check_unique_attr_fast(&mut media_unique, aname, aval, line)?;
                        m.attributes.push(Attribute { name: String::from(aname), value: aval.map(String::from) });
                        total_attrs += 1;
                    }
                    b'm' => {
                        if s.media.len() >= MAX_MEDIA {
                            return Err(Error { line, what: "too many m= sections" });
                        }
                        s.media.push(media(v, line)?);
                        media_unique = 0;
                    }
                    b'c' => {
                        if m.connections.len() >= MAX_CONNECTIONS {
                            return Err(Error { line, what: "too many c= lines" });
                        }
                        m.connections.push(connection(v, line)?);
                    }
                    b'b' => {
                        if m.bandwidths.len() >= MAX_BANDWIDTHS {
                            return Err(Error { line, what: "too many b= lines" });
                        }
                        m.bandwidths.push(bandwidth(v, line)?);
                    }
                    b'i' => {
                        if m.info.is_some() {
                            return Err(Error { line, what: "duplicate i= line" });
                        }
                        m.info = Some(v.into());
                    }
                    b'k' => {
                        if m.key.is_some() {
                            return Err(Error { line, what: "duplicate k= line" });
                        }
                        m.key = Some(v.into());
                    }
                    _ => return Err(Error { line, what: "this line can't be in a media section" }),
                }
                continue;
            }

            match tag {
                b'v' => {
                    if seen_v { return Err(Error { line, what: "duplicate v= line" }); }
                    let ver = parse_u32(v).ok_or(Error { line, what: "v= is not a number" })?;
                    if ver != 0 { return Err(Error { line, what: "unsupported SDP version" }); }
                    s.version = ver;
                    seen_v = true;
                }
                b'o' => {
                    if seen_o { return Err(Error { line, what: "duplicate o= line" }); }
                    s.origin = origin(v, line)?;
                    seen_o = true;
                }
                b's' => {
                    if seen_s { return Err(Error { line, what: "duplicate s= line" }); }
                    s.name = v.into();
                    seen_s = true;
                }
                b'i' => {
                    if s.info.is_some() { return Err(Error { line, what: "duplicate i= line" }); }
                    s.info = Some(v.into());
                }
                b'u' => {
                    if s.uri.is_some() { return Err(Error { line, what: "duplicate u= line" }); }
                    s.uri = Some(v.into());
                }
                b'e' => {
                    if s.emails.len() >= MAX_CONTACTS { return Err(Error { line, what: "too many e= lines" }); }
                    s.emails.push(v.into());
                }
                b'p' => {
                    if s.phones.len() >= MAX_CONTACTS { return Err(Error { line, what: "too many p= lines" }); }
                    s.phones.push(v.into());
                }
                b'c' => {
                    if s.connection.is_some() { return Err(Error { line, what: "duplicate session c= line" }); }
                    s.connection = Some(connection(v, line)?);
                }
                b'b' => {
                    if s.bandwidths.len() >= MAX_BANDWIDTHS { return Err(Error { line, what: "too many b= lines" }); }
                    s.bandwidths.push(bandwidth(v, line)?);
                }
                b't' => {
                    if s.timing.len() >= MAX_TIMINGS { return Err(Error { line, what: "too many t= lines" }); }
                    let mut w = v.split_ascii_whitespace();
                    let start = w.next().and_then(parse_u64).ok_or(Error { line, what: "t= needs start and stop" })?;
                    let stop = w.next().and_then(parse_u64).ok_or(Error { line, what: "t= needs start and stop" })?;
                    if w.next().is_some() { return Err(Error { line, what: "t= has trailing tokens" }); }
                    s.timing.push(Timing { start, stop, repeats: Vec::new() });
                }
                b'r' => {
                    let t = s.timing.last_mut().ok_or(Error { line, what: "r= before t=" })?;
                    if t.repeats.len() >= MAX_REPEATS { return Err(Error { line, what: "too many r= lines" }); }
                    t.repeats.push(v.into());
                }
                b'z' => {
                    if s.zone.is_some() { return Err(Error { line, what: "duplicate z= line" }); }
                    s.zone = Some(v.into());
                }
                b'k' => {
                    if s.key.is_some() { return Err(Error { line, what: "duplicate k= line" }); }
                    s.key = Some(v.into());
                }
                b'a' => {
                    if s.attributes.len() >= MAX_SESSION_ATTRIBUTES || total_attrs >= MAX_TOTAL_ATTRIBUTES {
                        return Err(Error { line, what: "too many a= lines" });
                    }
                    let (aname, aval) = Attribute::split_clean(v, line)?;
                    check_unique_attr_fast(&mut session_unique, aname, aval, line)?;
                    s.attributes.push(Attribute { name: String::from(aname), value: aval.map(String::from) });
                    total_attrs += 1;
                }
                b'm' => {
                    if !seen_v || !seen_o { return Err(Error { line, what: "v= and o= are required" }); }
                    if s.media.len() >= MAX_MEDIA { return Err(Error { line, what: "too many m= sections" }); }
                    s.media.push(media(v, line)?);
                    media_unique = 0;
                }
                _ => return Err(Error { line, what: "unknown line type" }),
            }
        }
        if !seen_v || !seen_o { return Err(Error { line: 1, what: "v= and o= are required" }); }
        Ok(s)
    }

    /// Validates all fields and bounds while computing exact serialized byte length in one pass.
    fn validate_and_len(&self) -> Result<usize, Error> {
        let check_line = |s: &str, what: &'static str| {
            if has_line_ctrl(s) { Err(Error { line: 0, what }) } else { Ok(()) }
        };
        let check_tok = |s: &str, what: &'static str| {
            if has_token_bad(s) { Err(Error { line: 0, what }) } else { Ok(()) }
        };
        if self.version != 0 { return Err(Error { line: 0, what: "unsupported SDP version" }); }
        if self.emails.len() > MAX_CONTACTS { return Err(Error { line: 0, what: "too many e= lines" }); }
        if self.phones.len() > MAX_CONTACTS { return Err(Error { line: 0, what: "too many p= lines" }); }
        if self.bandwidths.len() > MAX_BANDWIDTHS { return Err(Error { line: 0, what: "too many b= lines" }); }
        if self.timing.len() > MAX_TIMINGS { return Err(Error { line: 0, what: "too many t= lines" }); }
        if self.attributes.len() > MAX_SESSION_ATTRIBUTES { return Err(Error { line: 0, what: "too many a= lines" }); }
        if self.media.len() > MAX_MEDIA { return Err(Error { line: 0, what: "too many m= sections" }); }

        let o = &self.origin;
        check_tok(&o.username, "invalid o= username")?;
        check_tok(&o.net, "invalid o= net")?;
        check_tok(&o.family, "invalid o= family")?;
        check_tok(&o.address, "invalid o= address")?;
        check_line(&self.name, "invalid s= line")?;

        let mut len = 2 + u64_dec_len(self.version as u64)
            + 4 + o.username.len() + 1 + u64_dec_len(o.session_id) + 1 + u64_dec_len(o.session_version)
            + 1 + o.net.len() + 1 + o.family.len() + 1 + o.address.len()
            + 4 + self.name.len() + 2;

        if let Some(i) = &self.info { check_line(i, "invalid i= line")?; len += 4 + i.len(); }
        if let Some(u) = &self.uri { check_line(u, "invalid u= line")?; len += 4 + u.len(); }
        for e in &self.emails { check_line(e, "invalid e= line")?; len += 4 + e.len(); }
        for p in &self.phones { check_line(p, "invalid p= line")?; len += 4 + p.len(); }
        if let Some(c) = &self.connection {
            check_tok(&c.net, "invalid c= net")?;
            check_tok(&c.family, "invalid c= family")?;
            check_tok(&c.address, "invalid c= address")?;
            len += 6 + c.net.len() + c.family.len() + c.address.len();
        }
        for b in &self.bandwidths {
            if has_attr_name_bad(&b.kind) { return Err(Error { line: 0, what: "invalid b= kind" }); }
            len += 5 + b.kind.len() + u64_dec_len(b.value);
        }
        for t in &self.timing {
            if t.repeats.len() > MAX_REPEATS { return Err(Error { line: 0, what: "too many r= lines" }); }
            len += 5 + u64_dec_len(t.start) + u64_dec_len(t.stop);
            for r in &t.repeats { check_line(r, "invalid r= line")?; len += 4 + r.len(); }
        }
        if let Some(z) = &self.zone { check_line(z, "invalid z= line")?; len += 4 + z.len(); }
        if let Some(k) = &self.key { check_line(k, "invalid k= line")?; len += 4 + k.len(); }

        let mut total_attrs = self.attributes.len();
        let mut session_unique = 0u8;
        for a in &self.attributes {
            if has_attr_name_bad(&a.name) { return Err(Error { line: 0, what: "invalid a= name" }); }
            len += 4 + a.name.len();
            if let Some(v) = &a.value {
                check_line(v, "invalid a= value")?;
                len += 1 + v.len();
            }
            check_unique_attr_fast(&mut session_unique, &a.name, a.value.as_deref(), 0)?;
        }
        for m in &self.media {
            check_tok(&m.kind, "invalid m= kind")?;
            check_tok(&m.proto, "invalid m= proto")?;
            if m.formats.is_empty() { return Err(Error { line: 0, what: "m= needs at least one format" }); }
            if m.formats.len() > MAX_FORMATS { return Err(Error { line: 0, what: "too many m= formats" }); }
            if m.connections.len() > MAX_CONNECTIONS { return Err(Error { line: 0, what: "too many c= lines" }); }
            if m.bandwidths.len() > MAX_BANDWIDTHS { return Err(Error { line: 0, what: "too many b= lines" }); }
            if m.attributes.len() > MAX_MEDIA_ATTRIBUTES { return Err(Error { line: 0, what: "too many a= lines" }); }
            total_attrs = total_attrs.saturating_add(m.attributes.len());
            if total_attrs > MAX_TOTAL_ATTRIBUTES { return Err(Error { line: 0, what: "too many a= lines" }); }
            len += 6 + m.kind.len() + u64_dec_len(m.port as u64) + m.proto.len();
            if let Some(n) = m.ports {
                if n == 0 || (m.port as u32) + (n as u32) - 1 > u16::MAX as u32 {
                    return Err(Error { line: 0, what: "invalid m= port range" });
                }
                len += 1 + u64_dec_len(n as u64);
            }
            for fmt in &m.formats { check_tok(fmt, "invalid m= format")?; len += 1 + fmt.len(); }
            if let Some(i) = &m.info { check_line(i, "invalid m= i= line")?; len += 4 + i.len(); }
            for c in &m.connections {
                check_tok(&c.net, "invalid c= net")?;
                check_tok(&c.family, "invalid c= family")?;
                check_tok(&c.address, "invalid c= address")?;
                len += 6 + c.net.len() + c.family.len() + c.address.len();
            }
            for b in &m.bandwidths {
                if has_attr_name_bad(&b.kind) { return Err(Error { line: 0, what: "invalid b= kind" }); }
                len += 5 + b.kind.len() + u64_dec_len(b.value);
            }
            if let Some(k) = &m.key { check_line(k, "invalid m= k= line")?; len += 4 + k.len(); }
            let mut media_unique = 0u8;
            for a in &m.attributes {
                if has_attr_name_bad(&a.name) { return Err(Error { line: 0, what: "invalid a= name" }); }
                len += 4 + a.name.len();
                if let Some(v) = &a.value {
                    check_line(v, "invalid a= value")?;
                    len += 1 + v.len();
                }
                check_unique_attr_fast(&mut media_unique, &a.name, a.value.as_deref(), 0)?;
            }
        }
        Ok(len)
    }

    /// Validates that serializing this session cannot inject CRLF/LF/NUL/C0/DEL/C1
    /// or malformed tokens, and enforces section/attribute bounds.
    pub fn validate(&self) -> Result<(), Error> {
        self.validate_and_len().map(|_| ())
    }

    /// Computes exact serialized byte length (assuming all fields are clean ASCII).
    fn exact_encoded_len(&self) -> usize {
        let o = &self.origin;
        // "v=" + version + "\r\no=" + username + " " + sid + " " + sver + " " + net + " " + family + " " + addr + "\r\ns=" + name + "\r\n"
        let mut n = 2 + u64_dec_len(self.version as u64)
            + 4 + o.username.len() + 1 + u64_dec_len(o.session_id) + 1 + u64_dec_len(o.session_version)
            + 1 + o.net.len() + 1 + o.family.len() + 1 + o.address.len()
            + 4 + self.name.len() + 2;
        if let Some(i) = &self.info { n += 4 + i.len(); }
        if let Some(u) = &self.uri { n += 4 + u.len(); }
        for e in &self.emails { n += 4 + e.len(); }
        for p in &self.phones { n += 4 + p.len(); }
        if let Some(c) = &self.connection { n += 6 + c.net.len() + c.family.len() + c.address.len(); }
        for b in &self.bandwidths { n += 5 + b.kind.len() + u64_dec_len(b.value); }
        for t in &self.timing {
            n += 5 + u64_dec_len(t.start) + u64_dec_len(t.stop);
            for r in &t.repeats { n += 4 + r.len(); }
        }
        if let Some(z) = &self.zone { n += 4 + z.len(); }
        if let Some(k) = &self.key { n += 4 + k.len(); }
        for a in &self.attributes {
            n += 4 + a.name.len();
            if let Some(v) = &a.value { n += 1 + v.len(); }
        }
        for m in &self.media {
            n += 6 + m.kind.len() + u64_dec_len(m.port as u64) + m.proto.len();
            if let Some(p) = m.ports { n += 1 + u64_dec_len(p as u64); }
            for f in &m.formats { n += 1 + f.len(); }
            if let Some(i) = &m.info { n += 4 + i.len(); }
            for c in &m.connections { n += 6 + c.net.len() + c.family.len() + c.address.len(); }
            for b in &m.bandwidths { n += 5 + b.kind.len() + u64_dec_len(b.value); }
            if let Some(k) = &m.key { n += 4 + k.len(); }
            for a in &m.attributes {
                n += 4 + a.name.len();
                if let Some(v) = &a.value { n += 1 + v.len(); }
            }
        }
        n
    }

    /// Writes a pre-validated session directly into `out` without re-scanning for control bytes.
    fn write_validated_into(&self, out: &mut String) {
        let o = &self.origin;
        out.push_str("v=");
        push_u32(out, self.version);
        out.push_str("\r\no=");
        out.push_str(&o.username);
        out.push(' ');
        push_u64(out, o.session_id);
        out.push(' ');
        push_u64(out, o.session_version);
        out.push(' ');
        out.push_str(&o.net);
        out.push(' ');
        out.push_str(&o.family);
        out.push(' ');
        out.push_str(&o.address);
        out.push_str("\r\ns=");
        out.push_str(&self.name);
        out.push_str("\r\n");
        if let Some(i) = &self.info { out.push_str("i="); out.push_str(i); out.push_str("\r\n"); }
        if let Some(u) = &self.uri { out.push_str("u="); out.push_str(u); out.push_str("\r\n"); }
        for e in &self.emails { out.push_str("e="); out.push_str(e); out.push_str("\r\n"); }
        for p in &self.phones { out.push_str("p="); out.push_str(p); out.push_str("\r\n"); }
        if let Some(c) = &self.connection {
            out.push_str("c="); out.push_str(&c.net); out.push(' '); out.push_str(&c.family); out.push(' '); out.push_str(&c.address); out.push_str("\r\n");
        }
        for b in &self.bandwidths {
            out.push_str("b="); out.push_str(&b.kind); out.push(':'); push_u64(out, b.value); out.push_str("\r\n");
        }
        for t in &self.timing {
            out.push_str("t="); push_u64(out, t.start); out.push(' '); push_u64(out, t.stop); out.push_str("\r\n");
            for r in &t.repeats { out.push_str("r="); out.push_str(r); out.push_str("\r\n"); }
        }
        if let Some(z) = &self.zone { out.push_str("z="); out.push_str(z); out.push_str("\r\n"); }
        if let Some(k) = &self.key { out.push_str("k="); out.push_str(k); out.push_str("\r\n"); }
        for a in &self.attributes {
            out.push_str("a=");
            out.push_str(&a.name);
            if let Some(v) = &a.value { out.push(':'); out.push_str(v); }
            out.push_str("\r\n");
        }
        for m in &self.media {
            out.push_str("m=");
            out.push_str(&m.kind);
            out.push(' ');
            push_u16(out, m.port);
            if let Some(n) = m.ports { out.push('/'); push_u16(out, n); }
            out.push(' ');
            out.push_str(&m.proto);
            for x in &m.formats { out.push(' '); out.push_str(x); }
            out.push_str("\r\n");
            if let Some(i) = &m.info { out.push_str("i="); out.push_str(i); out.push_str("\r\n"); }
            for c in &m.connections {
                out.push_str("c="); out.push_str(&c.net); out.push(' '); out.push_str(&c.family); out.push(' '); out.push_str(&c.address); out.push_str("\r\n");
            }
            for b in &m.bandwidths {
                out.push_str("b="); out.push_str(&b.kind); out.push(':'); push_u64(out, b.value); out.push_str("\r\n");
            }
            if let Some(k) = &m.key { out.push_str("k="); out.push_str(k); out.push_str("\r\n"); }
            for a in &m.attributes {
                out.push_str("a=");
                out.push_str(&a.name);
                if let Some(v) = &a.value { out.push(':'); out.push_str(v); }
                out.push_str("\r\n");
            }
        }
    }

    /// Appends the CRLF-formatted SDP into `out` (stripping any forbidden control/non-ASCII bytes).
    /// Reusable buffer fast path with a single upfront `reserve`.
    pub fn encode_to(&self, out: &mut String) {
        out.reserve(self.exact_encoded_len());
        let o = &self.origin;
        out.push_str("v=");
        push_u32(out, self.version);
        out.push_str("\r\no=");
        push_safe_str(out, &o.username);
        out.push(' ');
        push_u64(out, o.session_id);
        out.push(' ');
        push_u64(out, o.session_version);
        out.push(' ');
        push_safe_str(out, &o.net);
        out.push(' ');
        push_safe_str(out, &o.family);
        out.push(' ');
        push_safe_str(out, &o.address);
        out.push_str("\r\ns=");
        push_safe_str(out, &self.name);
        out.push_str("\r\n");
        if let Some(i) = &self.info { out.push_str("i="); push_safe_str(out, i); out.push_str("\r\n"); }
        if let Some(u) = &self.uri { out.push_str("u="); push_safe_str(out, u); out.push_str("\r\n"); }
        for e in &self.emails { out.push_str("e="); push_safe_str(out, e); out.push_str("\r\n"); }
        for p in &self.phones { out.push_str("p="); push_safe_str(out, p); out.push_str("\r\n"); }
        if let Some(c) = &self.connection {
            out.push_str("c="); push_safe_str(out, &c.net); out.push(' '); push_safe_str(out, &c.family); out.push(' '); push_safe_str(out, &c.address); out.push_str("\r\n");
        }
        for b in &self.bandwidths {
            out.push_str("b="); push_safe_str(out, &b.kind); out.push(':'); push_u64(out, b.value); out.push_str("\r\n");
        }
        for t in &self.timing {
            out.push_str("t="); push_u64(out, t.start); out.push(' '); push_u64(out, t.stop); out.push_str("\r\n");
            for r in &t.repeats { out.push_str("r="); push_safe_str(out, r); out.push_str("\r\n"); }
        }
        if let Some(z) = &self.zone { out.push_str("z="); push_safe_str(out, z); out.push_str("\r\n"); }
        if let Some(k) = &self.key { out.push_str("k="); push_safe_str(out, k); out.push_str("\r\n"); }
        for a in &self.attributes {
            out.push_str("a=");
            push_safe_str(out, &a.name);
            if let Some(v) = &a.value { out.push(':'); push_safe_str(out, v); }
            out.push_str("\r\n");
        }
        for m in &self.media {
            out.push_str("m=");
            push_safe_str(out, &m.kind);
            out.push(' ');
            push_u16(out, m.port);
            if let Some(n) = m.ports { out.push('/'); push_u16(out, n); }
            out.push(' ');
            push_safe_str(out, &m.proto);
            for x in &m.formats { out.push(' '); push_safe_str(out, x); }
            out.push_str("\r\n");
            if let Some(i) = &m.info { out.push_str("i="); push_safe_str(out, i); out.push_str("\r\n"); }
            for c in &m.connections {
                out.push_str("c="); push_safe_str(out, &c.net); out.push(' '); push_safe_str(out, &c.family); out.push(' '); push_safe_str(out, &c.address); out.push_str("\r\n");
            }
            for b in &m.bandwidths {
                out.push_str("b="); push_safe_str(out, &b.kind); out.push(':'); push_u64(out, b.value); out.push_str("\r\n");
            }
            if let Some(k) = &m.key { out.push_str("k="); push_safe_str(out, k); out.push_str("\r\n"); }
            for a in &m.attributes {
                out.push_str("a=");
                push_safe_str(out, &a.name);
                if let Some(v) = &a.value { out.push(':'); push_safe_str(out, v); }
                out.push_str("\r\n");
            }
        }
    }

    /// Strict serializer: rejects any CRLF/LF/NUL/C0/DEL/C1 or invalid token before writing SDP text.
    /// Fused validation + exact-capacity single allocation with zero `core::fmt` overhead.
    pub fn try_to_string(&self) -> Result<String, Error> {
        let len = self.validate_and_len()?;
        if len > MAX_SDP_BYTES {
            return Err(Error { line: 0, what: "SDP exceeds maximum size" });
        }
        let mut out = String::with_capacity(len);
        self.write_validated_into(&mut out);
        Ok(out)
    }

    /// The groups (`a=group:BUNDLE 0 1 2`).
    pub fn groups(&self) -> Vec<Group> { self.all() }
    /// The first BUNDLE group.
    pub fn bundle(&self) -> Option<Group> { self.groups().into_iter().find(|g| g.semantics == "BUNDLE") }
    pub fn media_by_mid(&self, mid: &str) -> Option<&Media> { self.media.iter().find(|m| m.mid() == Some(mid)) }
    /// A section's ICE username fragment and password, falling back to the session's.
    pub fn ice_credentials(&self, m: &Media) -> Option<(String, String)> {
        let u = m.get::<IceUfrag>().or_else(|| self.get())?;
        let p = m.get::<IcePwd>().or_else(|| self.get())?;
        Some((u.0, p.0))
    }
    /// A section's DTLS fingerprint, falling back to the session's.
    pub fn fingerprint(&self, m: &Media) -> Option<Fingerprint> { m.get().or_else(|| self.get()) }
    /// A section's DTLS role, falling back to the session's.
    pub fn setup(&self, m: &Media) -> Option<Setup> { m.get().or_else(|| self.get()) }
    /// True when the session says it is an ICE lite agent (as most SFUs are).
    pub fn ice_lite(&self) -> bool { self.has("ice-lite") }
}

fn fmt_attribute(b: &mut FmtBuf<'_, '_>, a: &Attribute) -> fmt::Result {
    b.push_ascii("a=")?;
    b.push_safe(&a.name)?;
    if let Some(v) = &a.value {
        b.push_ascii(":")?;
        b.push_safe(v)?;
    }
    b.push_ascii("\r\n")
}

fn fmt_connection(b: &mut FmtBuf<'_, '_>, c: &Connection) -> fmt::Result {
    b.push_ascii("c=")?;
    b.push_safe(&c.net)?;
    b.push_ascii(" ")?;
    b.push_safe(&c.family)?;
    b.push_ascii(" ")?;
    b.push_safe(&c.address)?;
    b.push_ascii("\r\n")
}

fn fmt_bandwidth(b: &mut FmtBuf<'_, '_>, bw: &Bandwidth) -> fmt::Result {
    b.push_ascii("b=")?;
    b.push_safe(&bw.kind)?;
    b.push_ascii(":")?;
    b.push_u64(bw.value)?;
    b.push_ascii("\r\n")
}

fn fmt_media(b: &mut FmtBuf<'_, '_>, m: &Media) -> fmt::Result {
    b.push_ascii("m=")?;
    b.push_safe(&m.kind)?;
    b.push_ascii(" ")?;
    b.push_u64(m.port as u64)?;
    if let Some(n) = m.ports {
        b.push_ascii("/")?;
        b.push_u64(n as u64)?;
    }
    b.push_ascii(" ")?;
    b.push_safe(&m.proto)?;
    for x in &m.formats {
        b.push_ascii(" ")?;
        b.push_safe(x)?;
    }
    b.push_ascii("\r\n")?;
    if let Some(i) = &m.info {
        b.push_ascii("i=")?;
        b.push_safe(i)?;
        b.push_ascii("\r\n")?;
    }
    for c in &m.connections { fmt_connection(b, c)?; }
    for bw in &m.bandwidths { fmt_bandwidth(b, bw)?; }
    if let Some(k) = &m.key {
        b.push_ascii("k=")?;
        b.push_safe(k)?;
        b.push_ascii("\r\n")?;
    }
    for a in &m.attributes { fmt_attribute(b, a)?; }
    Ok(())
}

impl fmt::Display for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = FmtBuf::new(f);
        fmt_attribute(&mut b, self)?;
        b.flush()
    }
}
impl fmt::Display for Connection {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = FmtBuf::new(f);
        fmt_connection(&mut b, self)?;
        b.flush()
    }
}
impl fmt::Display for Bandwidth {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = FmtBuf::new(f);
        fmt_bandwidth(&mut b, self)?;
        b.flush()
    }
}
impl fmt::Display for Media {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = FmtBuf::new(f);
        fmt_media(&mut b, self)?;
        b.flush()
    }
}
impl fmt::Display for Session {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut b = FmtBuf::new(f);
        let o = &self.origin;
        b.push_ascii("v=")?;
        b.push_u64(self.version as u64)?;
        b.push_ascii("\r\no=")?;
        b.push_safe(&o.username)?;
        b.push_ascii(" ")?;
        b.push_u64(o.session_id)?;
        b.push_ascii(" ")?;
        b.push_u64(o.session_version)?;
        b.push_ascii(" ")?;
        b.push_safe(&o.net)?;
        b.push_ascii(" ")?;
        b.push_safe(&o.family)?;
        b.push_ascii(" ")?;
        b.push_safe(&o.address)?;
        b.push_ascii("\r\ns=")?;
        b.push_safe(&self.name)?;
        b.push_ascii("\r\n")?;
        if let Some(i) = &self.info {
            b.push_ascii("i=")?;
            b.push_safe(i)?;
            b.push_ascii("\r\n")?;
        }
        if let Some(u) = &self.uri {
            b.push_ascii("u=")?;
            b.push_safe(u)?;
            b.push_ascii("\r\n")?;
        }
        for e in &self.emails {
            b.push_ascii("e=")?;
            b.push_safe(e)?;
            b.push_ascii("\r\n")?;
        }
        for p in &self.phones {
            b.push_ascii("p=")?;
            b.push_safe(p)?;
            b.push_ascii("\r\n")?;
        }
        if let Some(c) = &self.connection { fmt_connection(&mut b, c)?; }
        for bw in &self.bandwidths { fmt_bandwidth(&mut b, bw)?; }
        for t in &self.timing {
            b.push_ascii("t=")?;
            b.push_u64(t.start)?;
            b.push_ascii(" ")?;
            b.push_u64(t.stop)?;
            b.push_ascii("\r\n")?;
            for r in &t.repeats {
                b.push_ascii("r=")?;
                b.push_safe(r)?;
                b.push_ascii("\r\n")?;
            }
        }
        if let Some(z) = &self.zone {
            b.push_ascii("z=")?;
            b.push_safe(z)?;
            b.push_ascii("\r\n")?;
        }
        if let Some(k) = &self.key {
            b.push_ascii("k=")?;
            b.push_safe(k)?;
            b.push_ascii("\r\n")?;
        }
        for a in &self.attributes { fmt_attribute(&mut b, a)?; }
        for m in &self.media { fmt_media(&mut b, m)?; }
        b.flush()
    }
}
