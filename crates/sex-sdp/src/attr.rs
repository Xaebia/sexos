// SPDX-License-Identifier: GPL-3.0-only
//! Typed forms of the attributes WebRTC reads and writes. Each one parses from the text
//! after `a=name:` and writes the same text back.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{
    has_line_ctrl, has_token_bad, parse_pt, parse_u16, parse_u32, parse_u64, push_safe_str,
    push_u16, push_u32, push_u64, push_u8, trim_ascii_ws,
};

#[inline]
fn no_ctrl(s: &str) -> bool {
    !has_line_ctrl(s)
}

#[inline]
fn is_token(s: &str) -> bool {
    !has_token_bad(s)
}

#[inline]
fn safe_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_safe_str(&mut out, s);
    out
}

#[inline]
fn join_rest_words<'a>(mut w: impl Iterator<Item = &'a str>) -> Option<String> {
    let first = w.next()?;
    let Some(second) = w.next() else {
        return Some(String::from(first));
    };
    let mut out = String::with_capacity(first.len() + 1 + second.len() + 16);
    out.push_str(first);
    out.push(' ');
    out.push_str(second);
    for word in w {
        out.push(' ');
        out.push_str(word);
    }
    Some(out)
}

#[inline]
fn fast_ascii_lower(s: &str) -> String {
    if !s.bytes().any(|b| b.is_ascii_uppercase()) {
        return String::from(s);
    }
    s.to_ascii_lowercase()
}

/// 256-entry ASCII hex nibble LUT (`0..=15` for valid hex digits, `0xFF` otherwise).
const HEX_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        t[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        t[b'a' as usize + j] = (10 + j) as u8;
        t[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    t
};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// An attribute with a typed value.
pub trait Attr: Sized {
    const NAME: &'static str;
    /// From the value after the colon (None for a flag).
    fn parse(value: Option<&str>) -> Option<Self>;
    /// The value to write after the colon (None for a flag).
    fn value(&self) -> Option<String>;
}

macro_rules! text_attr {
    ($(#[$m:meta])* $t:ident, $name:literal, $max_len:expr) => {
        $(#[$m])*
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct $t(pub String);
        impl Attr for $t {
            const NAME: &'static str = $name;
            fn parse(v: Option<&str>) -> Option<Self> {
                let raw = v?;
                if !no_ctrl(raw) { return None; }
                let trimmed = trim_ascii_ws(raw);
                (is_token(trimmed) && trimmed.len() <= $max_len).then(|| $t(String::from(trimmed)))
            }
            fn value(&self) -> Option<String> { Some(safe_string(&self.0)) }
        }
    };
}
text_attr!(/// `a=mid:0` (RFC 8285 caps two-byte RTP header extension payloads at 255 bytes).
    Mid, "mid", 255);
text_attr!(/// `a=ice-ufrag:` (RFC 8839 §5.4 caps at 256 characters).
    IceUfrag, "ice-ufrag", 256);
text_attr!(/// `a=ice-pwd:` (RFC 8839 §5.4 caps at 256 characters).
    IcePwd, "ice-pwd", 256);

macro_rules! num_attr {
    ($(#[$m:meta])* $t:ident, $ty:ty, $parse_fn:ident, $push_fn:ident, $name:literal) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $t(pub $ty);
        impl Attr for $t {
            const NAME: &'static str = $name;
            fn parse(v: Option<&str>) -> Option<Self> {
                let raw = v?;
                if !no_ctrl(raw) { return None; }
                $parse_fn(trim_ascii_ws(raw)).map($t)
            }
            fn value(&self) -> Option<String> {
                let mut s = String::with_capacity(20);
                $push_fn(&mut s, self.0);
                Some(s)
            }
        }
    };
}
num_attr!(/// `a=sctp-port:5000`.
    SctpPort, u16, parse_u16, push_u16, "sctp-port");
num_attr!(/// `a=max-message-size:262144`.
    MaxMessageSize, u64, parse_u64, push_u64, "max-message-size");
num_attr!(/// `a=ptime:20`.
    Ptime, u32, parse_u32, push_u32, "ptime");
num_attr!(/// `a=maxptime:120`.
    MaxPtime, u32, parse_u32, push_u32, "maxptime");

#[inline]
fn checked_words(v: Option<&str>) -> Option<core::str::SplitAsciiWhitespace<'_>> {
    let raw = v?;
    if !no_ctrl(raw) { return None; }
    Some(raw.split_ascii_whitespace())
}

/// Maximum tokens parsed in list-valued attributes (`ice-options`, `group`, `msid-semantic`, `ssrc-group`).
const MAX_LIST_TOKENS: usize = 128;
/// Maximum simulcast streams per direction (`send` or `recv`).
const MAX_SIMULCAST_STREAMS: usize = 64;
/// Maximum alternative RIDs per simulcast stream.
const MAX_SIMULCAST_ALTS: usize = 16;

/// `a=ice-options:trickle renomination`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IceOptions(pub Vec<String>);
impl IceOptions { pub fn trickle(&self) -> bool { self.0.iter().any(|o| o == "trickle") } }
impl Attr for IceOptions {
    const NAME: &'static str = "ice-options";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut opts = Vec::new();
        for tok in checked_words(v)? {
            if opts.len() >= MAX_LIST_TOKENS { return None; }
            opts.push(String::from(tok));
        }
        Some(IceOptions(opts))
    }
    fn value(&self) -> Option<String> {
        let cap: usize = self.0.iter().map(|s| s.len() + 1).sum();
        let mut s = String::with_capacity(cap);
        for (i, o) in self.0.iter().enumerate() {
            if i > 0 { s.push(' '); }
            push_safe_str(&mut s, o);
        }
        Some(s)
    }
}

/// `a=group:BUNDLE 0 1 2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group { pub semantics: String, pub mids: Vec<String> }
impl Attr for Group {
    const NAME: &'static str = "group";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let semantics = String::from(w.next()?);
        let mut mids = Vec::new();
        for tok in w {
            if mids.len() >= MAX_LIST_TOKENS { return None; }
            mids.push(String::from(tok));
        }
        Some(Group { semantics, mids })
    }
    fn value(&self) -> Option<String> {
        let cap = self.semantics.len() + self.mids.iter().map(|m| m.len() + 1).sum::<usize>();
        let mut s = String::with_capacity(cap);
        push_safe_str(&mut s, &self.semantics);
        for m in &self.mids { s.push(' '); push_safe_str(&mut s, m); }
        Some(s)
    }
}

/// `a=msid-semantic: WMS *` (Chrome) or `a=msid-semantic:WMS *` (Firefox).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsidSemantic { pub semantics: String, pub ids: Vec<String> }
impl Attr for MsidSemantic {
    const NAME: &'static str = "msid-semantic";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let semantics = String::from(w.next()?);
        let mut ids = Vec::new();
        for tok in w {
            if ids.len() >= MAX_LIST_TOKENS { return None; }
            ids.push(String::from(tok));
        }
        Some(MsidSemantic { semantics, ids })
    }
    fn value(&self) -> Option<String> {
        let cap = 1 + self.semantics.len() + self.ids.iter().map(|m| m.len() + 1).sum::<usize>();
        let mut s = String::with_capacity(cap);
        s.push(' ');
        push_safe_str(&mut s, &self.semantics);
        for m in &self.ids { s.push(' '); push_safe_str(&mut s, m); }
        Some(s)
    }
}

/// `a=fingerprint:sha-256 AB:CD:...`, the DTLS certificate's hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fingerprint { pub algorithm: String, pub bytes: Vec<u8> }
impl Attr for Fingerprint {
    const NAME: &'static str = "fingerprint";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let alg_raw = w.next()?;
        let hex = w.next()?;
        if w.next().is_some() { return None; }

        let hb = hex.as_bytes();
        if hb.len() < 2 || (hb.len() + 1) % 3 != 0 {
            return None;
        }
        let n = (hb.len() + 1) / 3;
        if n > 64 {
            return None;
        }
        let algorithm = fast_ascii_lower(alg_raw);
        let expected_len = match algorithm.as_str() {
            "sha-1" => Some(20),
            "sha-256" => Some(32),
            "sha-384" => Some(48),
            "sha-512" => Some(64),
            _ => None,
        };
        if let Some(len) = expected_len {
            if n != len { return None; }
        }

        let mut bytes = Vec::with_capacity(n);
        let mut i = 0;
        while i < hb.len() {
            let hi = HEX_LUT[hb[i] as usize];
            let lo = HEX_LUT[hb[i + 1] as usize];
            if (hi | lo) >= 16 {
                return None;
            }
            if i + 2 < hb.len() && hb[i + 2] != b':' {
                return None;
            }
            bytes.push((hi << 4) | lo);
            i += 3;
        }
        Some(Fingerprint { algorithm, bytes })
    }
    fn value(&self) -> Option<String> {
        let hex_len = if self.bytes.is_empty() { 0 } else { self.bytes.len() * 3 - 1 };
        let mut s = String::with_capacity(self.algorithm.len() + 1 + hex_len);
        push_safe_str(&mut s, &self.algorithm);
        s.push(' ');
        if self.bytes.len() <= 64 {
            let mut buf = [0u8; 192];
            let mut p = 0;
            for (i, &b) in self.bytes.iter().enumerate() {
                if i > 0 {
                    buf[p] = b':';
                    p += 1;
                }
                buf[p] = HEX_UPPER[(b >> 4) as usize];
                buf[p + 1] = HEX_UPPER[(b & 0x0F) as usize];
                p += 2;
            }
            if let Ok(hex) = core::str::from_utf8(&buf[..p]) {
                s.push_str(hex);
            }
        } else {
            for (i, &b) in self.bytes.iter().enumerate() {
                if i > 0 { s.push(':'); }
                s.push(HEX_UPPER[(b >> 4) as usize] as char);
                s.push(HEX_UPPER[(b & 0x0F) as usize] as char);
            }
        }
        Some(s)
    }
}

/// `a=setup:`: which side starts DTLS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setup { Active, Passive, Actpass, Holdconn }
impl Attr for Setup {
    const NAME: &'static str = "setup";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        if !no_ctrl(raw) { return None; }
        Some(match trim_ascii_ws(raw) {
            "active" => Setup::Active,
            "passive" => Setup::Passive,
            "actpass" => Setup::Actpass,
            "holdconn" => Setup::Holdconn,
            _ => return None,
        })
    }
    fn value(&self) -> Option<String> {
        Some(String::from(match self {
            Setup::Active => "active",
            Setup::Passive => "passive",
            Setup::Actpass => "actpass",
            Setup::Holdconn => "holdconn",
        }))
    }
}

/// `a=sendrecv` and the other three flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction { SendRecv, SendOnly, RecvOnly, Inactive }
impl Direction {
    #[inline]
    pub fn from_name(n: &str) -> Option<Self> {
        let b = n.as_bytes();
        if b.len() != 8 {
            return None;
        }
        Some(match b {
            b"sendrecv" => Direction::SendRecv,
            b"sendonly" => Direction::SendOnly,
            b"recvonly" => Direction::RecvOnly,
            b"inactive" => Direction::Inactive,
            _ => return None,
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Direction::SendRecv => "sendrecv",
            Direction::SendOnly => "sendonly",
            Direction::RecvOnly => "recvonly",
            Direction::Inactive => "inactive",
        }
    }
    /// The direction an answer takes to this offered one.
    pub fn reverse(self) -> Self {
        match self { Direction::SendOnly => Direction::RecvOnly, Direction::RecvOnly => Direction::SendOnly, d => d }
    }
    pub fn sends(self) -> bool { matches!(self, Direction::SendRecv | Direction::SendOnly) }
    pub fn receives(self) -> bool { matches!(self, Direction::SendRecv | Direction::RecvOnly) }
}

#[inline]
pub(crate) fn parse_leading_pt(raw: &str) -> Option<(u8, &str)> {
    let trimmed = trim_ascii_ws(raw);
    let (pt_s, rest) = trimmed.split_once(' ')?;
    let pt = parse_pt(pt_s)?;
    Some((pt, rest))
}

/// `a=rtpmap:111 opus/48000/2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rtpmap { pub pt: u8, pub encoding: String, pub clock: u32, pub channels: Option<u16> }
impl Rtpmap {
    #[inline]
    pub(crate) fn parse_after_pt(pt: u8, rest: &str) -> Option<Self> {
        if !no_ctrl(rest) { return None; }
        let rest = trim_ascii_ws(rest);
        let (encoding, after_enc) = rest.split_once('/')?;
        if !is_token(encoding) { return None; }
        let (clock_s, channels) = match after_enc.split_once('/') {
            Some((clk, ch_s)) => {
                if ch_s.contains('/') { return None; }
                let ch = parse_u16(ch_s)?;
                if ch == 0 { return None; }
                (clk, Some(ch))
            }
            None => (after_enc, None),
        };
        let clock = parse_u32(clock_s)?;
        if clock == 0 { return None; }
        Some(Rtpmap { pt, encoding: String::from(encoding), clock, channels })
    }
}
impl Attr for Rtpmap {
    const NAME: &'static str = "rtpmap";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        let (pt, rest) = parse_leading_pt(raw)?;
        Self::parse_after_pt(pt, rest)
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(self.encoding.len() + 20);
        push_u8(&mut s, self.pt);
        s.push(' ');
        push_safe_str(&mut s, &self.encoding);
        s.push('/');
        push_u32(&mut s, self.clock);
        if let Some(c) = self.channels {
            s.push('/');
            push_u16(&mut s, c);
        }
        Some(s)
    }
}

/// `a=fmtp:111 minptime=10;useinbandfec=1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fmtp { pub pt: u8, pub params: String }
impl Fmtp {
    /// The `key=value` pairs; a part with no `=` comes back with an empty value.
    pub fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.params.split(';').map(trim_ascii_ws).filter(|p| !p.is_empty()).map(|p| p.split_once('=').unwrap_or((p, "")))
    }
    pub fn param(&self, key: &str) -> Option<&str> {
        self.pairs().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v)
    }
}
impl Attr for Fmtp {
    const NAME: &'static str = "fmtp";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        if !no_ctrl(raw) { return None; }
        let (pt, rest) = trim_ascii_ws(raw).split_once(' ')?;
        Some(Fmtp { pt: parse_pt(pt)?, params: String::from(trim_ascii_ws(rest)) })
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(self.params.len() + 4);
        push_u8(&mut s, self.pt);
        s.push(' ');
        push_safe_str(&mut s, &self.params);
        Some(s)
    }
}

/// `a=rtcp-fb:96 nack pli`; `pt` None for `*`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtcpFb { pub pt: Option<u8>, pub kind: String, pub param: Option<String> }
impl RtcpFb {
    #[inline]
    pub(crate) fn parse_for_pt_table(raw: &str, pt_slot: &[u8; 128]) -> Option<Self> {
        if !no_ctrl(raw) { return None; }
        let mut w = raw.split_ascii_whitespace();
        let pt = match w.next()? {
            "*" => None,
            p => {
                let p = parse_pt(p)?;
                if pt_slot[p as usize] == 0xFF {
                    return None;
                }
                Some(p)
            }
        };
        let kind = String::from(w.next()?);
        let param = join_rest_words(w);
        Some(RtcpFb { pt, kind, param })
    }
}
impl Attr for RtcpFb {
    const NAME: &'static str = "rtcp-fb";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let pt = match w.next()? { "*" => None, p => Some(parse_pt(p)?) };
        let kind = String::from(w.next()?);
        let param = join_rest_words(w);
        Some(RtcpFb { pt, kind, param })
    }
    fn value(&self) -> Option<String> {
        let cap = 4 + self.kind.len() + self.param.as_ref().map_or(0, |p| p.len() + 1);
        let mut s = String::with_capacity(cap);
        match self.pt {
            Some(p) => push_u8(&mut s, p),
            None => s.push('*'),
        }
        s.push(' ');
        push_safe_str(&mut s, &self.kind);
        if let Some(p) = &self.param {
            s.push(' ');
            push_safe_str(&mut s, p);
        }
        Some(s)
    }
}

/// `a=extmap:3/sendrecv urn:ietf:params:rtp-hdrext:sdes:mid`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extmap { pub id: u16, pub direction: Option<Direction>, pub uri: String, pub attributes: Option<String> }
impl Attr for Extmap {
    const NAME: &'static str = "extmap";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let head = w.next()?;
        let (id_s, direction) = match head.split_once('/') {
            Some((i, d)) => (i, Some(Direction::from_name(d)?)),
            None => (head, None),
        };
        let id = parse_u16(id_s)?;
        if id == 0 || id > 255 { return None; }
        let uri = String::from(w.next()?);
        let attributes = join_rest_words(w);
        Some(Extmap { id, direction, uri, attributes })
    }
    fn value(&self) -> Option<String> {
        let cap = 16 + self.uri.len() + self.attributes.as_ref().map_or(0, |a| a.len() + 1);
        let mut s = String::with_capacity(cap);
        push_u16(&mut s, self.id);
        if let Some(d) = self.direction {
            s.push('/');
            s.push_str(d.as_str());
        }
        s.push(' ');
        push_safe_str(&mut s, &self.uri);
        if let Some(a) = &self.attributes {
            s.push(' ');
            push_safe_str(&mut s, a);
        }
        Some(s)
    }
}

/// `a=ssrc:1234 cname:abc` or `a=ssrc:1234 msid:stream track`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ssrc { pub ssrc: u32, pub attribute: String, pub value: Option<String> }
impl Attr for Ssrc {
    const NAME: &'static str = "ssrc";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        if !no_ctrl(raw) { return None; }
        let (id, rest) = trim_ascii_ws(raw).split_once(' ')?;
        let ssrc = parse_u32(id)?;
        let rest = trim_ascii_ws(rest);
        let (attribute, value) = match rest.split_once(':') {
            Some((a, b)) => (a, Some(b)),
            None => (rest, None),
        };
        if !is_token(attribute) { return None; }
        Some(Ssrc { ssrc, attribute: String::from(attribute), value: value.map(String::from) })
    }
    fn value(&self) -> Option<String> {
        let cap = 12 + self.attribute.len() + self.value.as_ref().map_or(0, |v| v.len() + 1);
        let mut s = String::with_capacity(cap);
        push_u32(&mut s, self.ssrc);
        s.push(' ');
        push_safe_str(&mut s, &self.attribute);
        if let Some(v) = &self.value {
            s.push(':');
            push_safe_str(&mut s, v);
        }
        Some(s)
    }
}

/// `a=ssrc-group:FID 1234 5678` (RTX) or `SIM` (legacy simulcast).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrcGroup { pub semantics: String, pub ssrcs: Vec<u32> }
impl Attr for SsrcGroup {
    const NAME: &'static str = "ssrc-group";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let semantics = String::from(w.next()?);
        let mut ssrcs = Vec::with_capacity(4);
        for tok in w {
            if ssrcs.len() >= MAX_LIST_TOKENS { return None; }
            ssrcs.push(parse_u32(tok)?);
        }
        if ssrcs.is_empty() { return None; }
        Some(SsrcGroup { semantics, ssrcs })
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(self.semantics.len() + self.ssrcs.len() * 11);
        push_safe_str(&mut s, &self.semantics);
        for &x in &self.ssrcs {
            s.push(' ');
            push_u32(&mut s, x);
        }
        Some(s)
    }
}

/// `a=msid:stream track` (`-` for a track in no stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Msid { pub stream: String, pub track: Option<String> }
impl Attr for Msid {
    const NAME: &'static str = "msid";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let stream = String::from(w.next()?);
        let track = w.next().map(String::from);
        if w.next().is_some() { return None; }
        Some(Msid { stream, track })
    }
    fn value(&self) -> Option<String> {
        let cap = self.stream.len() + self.track.as_ref().map_or(0, |t| t.len() + 1);
        let mut s = String::with_capacity(cap);
        push_safe_str(&mut s, &self.stream);
        if let Some(t) = &self.track {
            s.push(' ');
            push_safe_str(&mut s, t);
        }
        Some(s)
    }
}

/// One rid in a simulcast list; `paused` when written with `~`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimulcastId { pub rid: String, pub paused: bool }

/// `a=simulcast:send h;m;l recv r` (RFC 8853). Each stream lists its alternatives.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Simulcast { pub send: Vec<Vec<SimulcastId>>, pub recv: Vec<Vec<SimulcastId>> }
fn streams(s: &str) -> Option<Vec<Vec<SimulcastId>>> {
    // Older Firefox wrote `send rid=h;m;l`.
    let s = s.strip_prefix("rid=").unwrap_or(s);
    if s.is_empty() { return None; }
    let mut out = Vec::new();
    for alt in s.split(';') {
        if out.len() >= MAX_SIMULCAST_STREAMS || alt.is_empty() {
            return None;
        }
        let mut group = Vec::new();
        for r in alt.split(',') {
            if group.len() >= MAX_SIMULCAST_ALTS {
                return None;
            }
            let (rid, paused) = match r.strip_prefix('~') {
                Some(r) => (r, true),
                None => (r, false),
            };
            if rid.is_empty() {
                return None;
            }
            group.push(SimulcastId { rid: String::from(rid), paused });
        }
        out.push(group);
    }
    Some(out)
}
fn write_streams(out: &mut String, v: &[Vec<SimulcastId>]) {
    for (i, alt) in v.iter().enumerate() {
        if i > 0 { out.push(';'); }
        for (j, r) in alt.iter().enumerate() {
            if j > 0 { out.push(','); }
            if r.paused { out.push('~'); }
            push_safe_str(out, &r.rid);
        }
    }
}
impl Attr for Simulcast {
    const NAME: &'static str = "simulcast";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut s = Simulcast::default();
        let mut w = checked_words(v)?;
        while let Some(dir) = w.next() {
            let list = streams(w.next()?)?;
            match dir {
                "send" => {
                    if !s.send.is_empty() { return None; }
                    s.send = list;
                }
                "recv" => {
                    if !s.recv.is_empty() { return None; }
                    s.recv = list;
                }
                _ => return None,
            }
        }
        if s.send.is_empty() && s.recv.is_empty() { None } else { Some(s) }
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(32);
        if !self.send.is_empty() { s.push_str("send "); write_streams(&mut s, &self.send); }
        if !self.recv.is_empty() {
            if !s.is_empty() { s.push(' '); }
            s.push_str("recv "); write_streams(&mut s, &self.recv);
        }
        Some(s)
    }
}

/// `a=rid:h send pt=96;max-width=1280` (RFC 8851).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rid { pub id: String, pub send: bool, pub restrictions: Option<String> }
impl Rid {
    /// The `pt=` payload types it allows, if it limits them (0..=127).
    pub fn payload_types(&self) -> Vec<u8> {
        self.restriction("pt").map(|v| v.split(',').filter_map(parse_pt).collect()).unwrap_or_default()
    }
    pub fn restriction(&self, key: &str) -> Option<&str> {
        self.restrictions.as_deref()?.split(';').filter_map(|p| p.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v)
    }
}
impl Attr for Rid {
    const NAME: &'static str = "rid";
    fn parse(v: Option<&str>) -> Option<Self> {
        let mut w = checked_words(v)?;
        let id = String::from(w.next()?);
        let send = match w.next()? { "send" => true, "recv" => false, _ => return None };
        let restrictions = w.next().map(String::from);
        if w.next().is_some() { return None; }
        Some(Rid { id, send, restrictions })
    }
    fn value(&self) -> Option<String> {
        let cap = self.id.len() + 6 + self.restrictions.as_ref().map_or(0, |r| r.len() + 1);
        let mut s = String::with_capacity(cap);
        push_safe_str(&mut s, &self.id);
        s.push_str(if self.send { " send" } else { " recv" });
        if let Some(r) = &self.restrictions {
            s.push(' ');
            push_safe_str(&mut s, r);
        }
        Some(s)
    }
}

/// `a=rtcp:9 IN IP4 0.0.0.0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rtcp { pub port: u16, pub address: Option<String> }
impl Attr for Rtcp {
    const NAME: &'static str = "rtcp";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        if !no_ctrl(raw) { return None; }
        let v = trim_ascii_ws(raw);
        let (port, rest) = v.split_once(' ').unwrap_or((v, ""));
        Some(Rtcp { port: parse_u16(port)?, address: if rest.is_empty() { None } else { Some(String::from(rest)) } })
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(6 + self.address.as_ref().map_or(0, |a| a.len() + 1));
        push_u16(&mut s, self.port);
        if let Some(a) = &self.address {
            s.push(' ');
            push_safe_str(&mut s, a);
        }
        Some(s)
    }
}

/// host, srflx, prflx or relay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateType { Host, ServerReflexive, PeerReflexive, Relay }
impl CandidateType {
    pub fn as_str(self) -> &'static str {
        match self {
            CandidateType::Host => "host",
            CandidateType::ServerReflexive => "srflx",
            CandidateType::PeerReflexive => "prflx",
            CandidateType::Relay => "relay",
        }
    }
    pub fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "host" => CandidateType::Host,
            "srflx" => CandidateType::ServerReflexive,
            "prflx" => CandidateType::PeerReflexive,
            "relay" => CandidateType::Relay,
            _ => return None,
        })
    }
}

/// `a=candidate:...` (RFC 8839). The address may be an mDNS `.local` name, as browsers
/// write host candidates now. Extensions after the known fields are kept in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub foundation: String,
    pub component: u16,
    /// udp or tcp.
    pub transport: String,
    pub priority: u32,
    pub address: String,
    pub port: u16,
    pub kind: CandidateType,
    pub related: Option<(String, u16)>,
    /// active, passive or so (ICE-TCP).
    pub tcptype: Option<String>,
    pub extensions: Vec<(String, String)>,
}

impl Candidate {
    #[inline]
    fn estimated_value_len(&self) -> usize {
        let mut n = self.foundation.len() + self.transport.len() + self.address.len() + 36;
        if let Some((a, _)) = &self.related { n += 20 + a.len(); }
        if let Some(t) = &self.tcptype { n += 9 + t.len(); }
        for (k, v) in &self.extensions { n += 2 + k.len() + v.len(); }
        n
    }

    #[inline]
    fn write_value_into(&self, s: &mut String, sanitize: bool) {
        if sanitize {
            push_safe_str(s, &self.foundation);
            s.push(' ');
            push_u16(s, self.component);
            s.push(' ');
            push_safe_str(s, &self.transport);
            s.push(' ');
            push_u32(s, self.priority);
            s.push(' ');
            push_safe_str(s, &self.address);
            s.push(' ');
            push_u16(s, self.port);
            s.push_str(" typ ");
            s.push_str(self.kind.as_str());
            if let Some((a, p)) = &self.related {
                s.push_str(" raddr ");
                push_safe_str(s, a);
                s.push_str(" rport ");
                push_u16(s, *p);
            }
            if let Some(t) = &self.tcptype {
                s.push_str(" tcptype ");
                push_safe_str(s, t);
            }
            for (k, v) in &self.extensions {
                s.push(' ');
                push_safe_str(s, k);
                s.push(' ');
                push_safe_str(s, v);
            }
        } else {
            s.push_str(&self.foundation);
            s.push(' ');
            push_u16(s, self.component);
            s.push(' ');
            s.push_str(&self.transport);
            s.push(' ');
            push_u32(s, self.priority);
            s.push(' ');
            s.push_str(&self.address);
            s.push(' ');
            push_u16(s, self.port);
            s.push_str(" typ ");
            s.push_str(self.kind.as_str());
            if let Some((a, p)) = &self.related {
                s.push_str(" raddr ");
                s.push_str(a);
                s.push_str(" rport ");
                push_u16(s, *p);
            }
            if let Some(t) = &self.tcptype {
                s.push_str(" tcptype ");
                s.push_str(t);
            }
            for (k, v) in &self.extensions {
                s.push(' ');
                s.push_str(k);
                s.push(' ');
                s.push_str(v);
            }
        }
    }

    /// From a trickled `candidate:...` string, or an `a=candidate:...` line.
    pub fn parse_line(s: &str) -> Option<Self> {
        if !no_ctrl(s) { return None; }
        let s = trim_ascii_ws(s);
        let s = s.strip_prefix("a=").unwrap_or(s);
        let s = s.strip_prefix("candidate:").unwrap_or(s);
        Self::parse_clean(s)
    }

    /// Strict serializer: returns `None` if any token contains whitespace, NUL, C0, DEL, or non-ASCII.
    pub fn try_to_line(&self) -> Option<String> {
        if !is_token(&self.foundation)
            || self.foundation.len() > 32
            || !is_token(&self.transport)
            || !is_token(&self.address)
            || self.component == 0
            || self.component > 256
            || self.priority == 0
            || self.extensions.len() > 32
        {
            return None;
        }
        if let Some((a, _)) = &self.related {
            if !is_token(a) { return None; }
        }
        if let Some(t) = &self.tcptype {
            if !is_token(t) { return None; }
        }
        for (k, v) in &self.extensions {
            if !is_token(k) || !is_token(v) { return None; }
        }
        let mut s = String::with_capacity(10 + self.estimated_value_len());
        s.push_str("candidate:");
        self.write_value_into(&mut s, false);
        Some(s)
    }

    /// The `candidate:...` string an RTCIceCandidate carries (strips any CR/LF/NUL/C0/DEL/non-ASCII).
    pub fn to_line(&self) -> String {
        let mut s = String::with_capacity(10 + self.estimated_value_len());
        s.push_str("candidate:");
        self.write_value_into(&mut s, true);
        s
    }

    /// Single-pass parser for a line already validated by `no_ctrl` (zero intermediate `Vec`).
    fn parse_clean(raw: &str) -> Option<Self> {
        let mut w = raw.split_ascii_whitespace();
        let foundation = w.next()?;
        if foundation.is_empty() || foundation.len() > 32 { return None; }
        let component = parse_u16(w.next()?)?;
        if component == 0 || component > 256 { return None; }
        let trans_raw = w.next()?;
        let priority = parse_u32(w.next()?)?;
        if priority == 0 { return None; }
        let address = w.next()?;
        let port = parse_u16(w.next()?)?;
        if w.next()? != "typ" { return None; }
        let kind = CandidateType::from_str(w.next()?)?;

        let transport = if trans_raw.eq_ignore_ascii_case("udp") {
            String::from("udp")
        } else if trans_raw.eq_ignore_ascii_case("tcp") {
            String::from("tcp")
        } else {
            fast_ascii_lower(trans_raw)
        };

        let mut c = Candidate {
            foundation: String::from(foundation),
            component,
            transport,
            priority,
            address: String::from(address),
            port,
            kind,
            related: None,
            tcptype: None,
            extensions: Vec::new(),
        };

        let mut raddr: Option<&str> = None;
        while let Some(k) = w.next() {
            let val = w.next()?;
            match k {
                "raddr" => {
                    if raddr.is_some() || c.related.is_some() { return None; }
                    raddr = Some(val);
                }
                "rport" => {
                    let addr = raddr.take()?;
                    let p = parse_u16(val)?;
                    c.related = Some((String::from(addr), p));
                }
                "tcptype" => {
                    if c.tcptype.is_some() { return None; }
                    c.tcptype = Some(String::from(val));
                }
                _ => {
                    if c.extensions.len() >= 32 { return None; }
                    c.extensions.push((String::from(k), String::from(val)));
                }
            }
        }
        if raddr.is_some() { return None; }
        Some(c)
    }
}

impl Attr for Candidate {
    const NAME: &'static str = "candidate";
    fn parse(v: Option<&str>) -> Option<Self> {
        let raw = v?;
        if !no_ctrl(raw) { return None; }
        Self::parse_clean(raw)
    }
    fn value(&self) -> Option<String> {
        let mut s = String::with_capacity(self.estimated_value_len());
        self.write_value_into(&mut s, true);
        Some(s)
    }
}
