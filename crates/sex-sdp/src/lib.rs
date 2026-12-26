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
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod attr;

use alloc::string::{String, ToString};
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

fn has_line_ctrl(s: &str) -> bool {
    s.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n')
}
fn has_token_bad(s: &str) -> bool {
    s.is_empty() || s.bytes().any(|b| b == 0 || b.is_ascii_whitespace())
}
fn has_attr_name_bad(s: &str) -> bool {
    has_token_bad(s) || s.contains(':')
}
fn write_safe(f: &mut fmt::Formatter, s: &str) -> fmt::Result {
    if !has_line_ctrl(s) {
        return f.write_str(s);
    }
    for part in s.split(|c| c == '\r' || c == '\n' || c == '\0') {
        f.write_str(part)?;
    }
    Ok(())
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
    fn parse_checked(s: &str, line: usize) -> Result<Self, Error> {
        let (n, v) = match s.split_once(':') {
            Some((n, v)) => (n, Some(v)),
            None => (s, None),
        };
        if has_token_bad(n) {
            return Err(Error { line, what: "a= name must be a non-empty token" });
        }
        Ok(Attribute { name: n.into(), value: v.map(Into::into) })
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
        self.value("mid").filter(|m| !m.is_empty() && m.len() <= 255)
    }
    /// Port 0: a section that was rejected or stopped.
    pub fn rejected(&self) -> bool { self.port == 0 }
    /// The payload types as numbers (RTP sections; RFC 3550 restricts payload types to 0..=127).
    pub fn payload_types(&self) -> Vec<u8> {
        self.formats
            .iter()
            .filter(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
            .filter_map(|f| f.parse::<u8>().ok().filter(|&pt| pt <= 127))
            .collect()
    }
    /// Each payload type with its rtpmap, fmtp and rtcp-fb lines, in `m=` order.
    pub fn codecs(&self) -> Vec<Codec> {
        let maps: Vec<Rtpmap> = self.all();
        let fmtps: Vec<Fmtp> = self.all();
        let fbs: Vec<RtcpFb> = self.all();
        self.payload_types().into_iter().map(|pt| Codec {
            pt,
            rtpmap: maps.iter().find(|m| m.pt == pt).cloned(),
            fmtp: fmtps.iter().find(|f| f.pt == pt).map(|f| f.params.clone()),
            feedback: fbs.iter().filter(|f| f.pt.map_or(true, |p| p == pt)).cloned().collect(),
        }).collect()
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
    fn value(&self, name: &str) -> Option<&str> {
        self.attributes().iter().find(|a| a.name == name).and_then(|a| a.value.as_deref())
    }
    fn has(&self, name: &str) -> bool { self.attributes().iter().any(|a| a.name == name) }
    /// The first attribute of this type that parses.
    fn get<T: Attr>(&self) -> Option<T> {
        self.attributes().iter().filter(|a| a.name == T::NAME).find_map(|a| T::parse(a.value.as_deref()))
    }
    /// Every attribute of this type that parses, in order.
    fn all<T: Attr>(&self) -> Vec<T> {
        self.attributes().iter().filter(|a| a.name == T::NAME).filter_map(|a| T::parse(a.value.as_deref())).collect()
    }
    /// sendrecv, sendonly, recvonly or inactive, if one is written here.
    fn direction(&self) -> Option<Direction> { self.attributes().iter().find_map(|a| Direction::from_name(&a.name)) }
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

fn num<T: core::str::FromStr>(s: Option<&str>, line: usize, what: &'static str) -> Result<T, Error> {
    s.filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
        .ok_or(Error { line, what })
}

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
    Ok(Bandwidth { kind: k.into(), value: num(Some(n.trim()), line, "b= value is not a number")? })
}

fn check_unique_attr(existing: &[Attribute], candidate: &Attribute, line: usize) -> Result<(), Error> {
    if Direction::from_name(&candidate.name).is_some()
        && existing.iter().any(|a| Direction::from_name(&a.name).is_some())
    {
        return Err(Error { line, what: "duplicate or contradictory direction attribute" });
    }
    if matches!(candidate.name.as_str(), "mid" | "setup" | "ice-ufrag" | "ice-pwd")
        && existing.iter().any(|a| a.name == candidate.name)
    {
        return Err(Error { line, what: "duplicate single-valued attribute" });
    }
    if candidate.name == "mid" {
        let ok = candidate
            .value
            .as_deref()
            .is_some_and(|v| {
                let t = v.trim();
                !t.is_empty() && t.len() <= 255 && !t.bytes().any(|b| b.is_ascii_whitespace())
            });
        if !ok {
            return Err(Error { line, what: "mid attribute must be a non-empty token <= 255 bytes" });
        }
    }
    if matches!(candidate.name.as_str(), "ice-ufrag" | "ice-pwd") {
        let ok = candidate
            .value
            .as_deref()
            .is_some_and(|v| {
                let t = v.trim();
                !t.is_empty() && t.len() <= 256 && !t.bytes().any(|b| b.is_ascii_whitespace())
            });
        if !ok {
            return Err(Error { line, what: "ICE credential must be a non-empty token <= 256 bytes" });
        }
    }
    Ok(())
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
    pub fn parse(text: &str) -> Result<Session, Error> {
        if text.len() > MAX_SDP_BYTES {
            return Err(Error { line: 1, what: "SDP exceeds maximum size" });
        }
        let mut s = Session { name: String::new(), ..Session::default() };
        let mut seen_v = false;
        let mut seen_o = false;
        let mut seen_s = false;
        let mut total_attrs = 0usize;
        for (i, raw) in text.split('\n').enumerate() {
            let line = i + 1;
            if line > MAX_LINES {
                return Err(Error { line, what: "SDP exceeds maximum line count" });
            }
            let l = raw.strip_suffix('\r').unwrap_or(raw);
            if l.bytes().any(|c| c == 0 || c == b'\r') {
                return Err(Error { line, what: "SDP line contains NUL or bare CR" });
            }
            if l.trim().is_empty() { continue; }
            let b = l.as_bytes();
            if b.len() < 2 || b[1] != b'=' { return Err(Error { line, what: "a line is type=value" }); }
            let v = &l[2..];
            if let Some(m) = s.media.last_mut() {
                match b[0] {
                    b'i' => {
                        if m.info.is_some() { return Err(Error { line, what: "duplicate i= line" }); }
                        m.info = Some(v.into());
                    }
                    b'c' => {
                        if m.connections.len() >= MAX_CONNECTIONS { return Err(Error { line, what: "too many c= lines" }); }
                        m.connections.push(connection(v, line)?);
                    }
                    b'b' => {
                        if m.bandwidths.len() >= MAX_BANDWIDTHS { return Err(Error { line, what: "too many b= lines" }); }
                        m.bandwidths.push(bandwidth(v, line)?);
                    }
                    b'k' => {
                        if m.key.is_some() { return Err(Error { line, what: "duplicate k= line" }); }
                        m.key = Some(v.into());
                    }
                    b'a' => {
                        if m.attributes.len() >= MAX_MEDIA_ATTRIBUTES || total_attrs >= MAX_TOTAL_ATTRIBUTES {
                            return Err(Error { line, what: "too many a= lines" });
                        }
                        let a = Attribute::parse_checked(v, line)?;
                        check_unique_attr(&m.attributes, &a, line)?;
                        m.attributes.push(a);
                        total_attrs += 1;
                    }
                    b'm' => {
                        if s.media.len() >= MAX_MEDIA { return Err(Error { line, what: "too many m= sections" }); }
                        s.media.push(media(v, line)?);
                    }
                    _ => return Err(Error { line, what: "this line can't be in a media section" }),
                }
                continue;
            }
            match b[0] {
                b'v' => {
                    if seen_v { return Err(Error { line, what: "duplicate v= line" }); }
                    let ver: u32 = num(Some(v), line, "v= is not a number")?;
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
                    let start = num(w.next(), line, "t= needs start and stop")?;
                    let stop = num(w.next(), line, "t= needs start and stop")?;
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
                    let a = Attribute::parse_checked(v, line)?;
                    check_unique_attr(&s.attributes, &a, line)?;
                    s.attributes.push(a);
                    total_attrs += 1;
                }
                b'm' => {
                    if s.media.len() >= MAX_MEDIA { return Err(Error { line, what: "too many m= sections" }); }
                    s.media.push(media(v, line)?);
                }
                _ => return Err(Error { line, what: "unknown line type" }),
            }
        }
        if !seen_v || !seen_o { return Err(Error { line: 1, what: "v= and o= are required" }); }
        Ok(s)
    }

    /// Validates that serializing this session cannot inject CRLF/LF/NUL or malformed tokens.
    pub fn validate(&self) -> Result<(), Error> {
        let check_line = |s: &str, what: &'static str| {
            if has_line_ctrl(s) { Err(Error { line: 0, what }) } else { Ok(()) }
        };
        let check_tok = |s: &str, what: &'static str| {
            if has_token_bad(s) { Err(Error { line: 0, what }) } else { Ok(()) }
        };
        if self.version != 0 { return Err(Error { line: 0, what: "unsupported SDP version" }); }
        check_tok(&self.origin.username, "invalid o= username")?;
        check_tok(&self.origin.net, "invalid o= net")?;
        check_tok(&self.origin.family, "invalid o= family")?;
        check_tok(&self.origin.address, "invalid o= address")?;
        check_line(&self.name, "invalid s= line")?;
        if let Some(i) = &self.info { check_line(i, "invalid i= line")?; }
        if let Some(u) = &self.uri { check_line(u, "invalid u= line")?; }
        for e in &self.emails { check_line(e, "invalid e= line")?; }
        for p in &self.phones { check_line(p, "invalid p= line")?; }
        if let Some(c) = &self.connection {
            check_tok(&c.net, "invalid c= net")?;
            check_tok(&c.family, "invalid c= family")?;
            check_tok(&c.address, "invalid c= address")?;
        }
        for b in &self.bandwidths {
            if has_attr_name_bad(&b.kind) { return Err(Error { line: 0, what: "invalid b= kind" }); }
        }
        for t in &self.timing {
            for r in &t.repeats { check_line(r, "invalid r= line")?; }
        }
        if let Some(z) = &self.zone { check_line(z, "invalid z= line")?; }
        if let Some(k) = &self.key { check_line(k, "invalid k= line")?; }
        for a in &self.attributes {
            if has_attr_name_bad(&a.name) { return Err(Error { line: 0, what: "invalid a= name" }); }
            if let Some(v) = &a.value { check_line(v, "invalid a= value")?; }
        }
        for m in &self.media {
            check_tok(&m.kind, "invalid m= kind")?;
            check_tok(&m.proto, "invalid m= proto")?;
            if m.formats.is_empty() { return Err(Error { line: 0, what: "m= needs at least one format" }); }
            if let Some(n) = m.ports {
                if n == 0 || (m.port as u32) + (n as u32) - 1 > u16::MAX as u32 {
                    return Err(Error { line: 0, what: "invalid m= port range" });
                }
            }
            for fmt in &m.formats { check_tok(fmt, "invalid m= format")?; }
            if let Some(i) = &m.info { check_line(i, "invalid m= i= line")?; }
            for c in &m.connections {
                check_tok(&c.net, "invalid c= net")?;
                check_tok(&c.family, "invalid c= family")?;
                check_tok(&c.address, "invalid c= address")?;
            }
            for b in &m.bandwidths {
                if has_attr_name_bad(&b.kind) { return Err(Error { line: 0, what: "invalid b= kind" }); }
            }
            if let Some(k) = &m.key { check_line(k, "invalid m= k= line")?; }
            for a in &m.attributes {
                if has_attr_name_bad(&a.name) { return Err(Error { line: 0, what: "invalid a= name" }); }
                if let Some(v) = &a.value { check_line(v, "invalid a= value")?; }
            }
        }
        Ok(())
    }

    /// Strict serializer: rejects any CRLF/LF/NUL or invalid token before writing SDP text.
    pub fn try_to_string(&self) -> Result<String, Error> {
        self.validate()?;
        Ok(self.to_string())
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

fn origin(v: &str, line: usize) -> Result<Origin, Error> {
    let w: Vec<&str> = v.split_ascii_whitespace().collect();
    if w.len() != 6 { return Err(Error { line, what: "o= needs six fields" }); }
    Ok(Origin {
        username: w[0].into(), session_id: num(Some(w[1]), line, "o= session id is not a number")?,
        session_version: num(Some(w[2]), line, "o= version is not a number")?,
        net: w[3].into(), family: w[4].into(), address: w[5].into(),
    })
}

fn media(v: &str, line: usize) -> Result<Media, Error> {
    let mut w = v.split_ascii_whitespace();
    let kind = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let port = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let proto = w.next().ok_or(Error { line, what: "m= needs media, port and protocol" })?;
    let (port, ports) = match port.split_once('/') {
        Some((p, n)) => {
            let p: u16 = num(Some(p), line, "m= port")?;
            let n: u16 = num(Some(n), line, "m= port count")?;
            if n == 0 || (p as u32) + (n as u32) - 1 > u16::MAX as u32 {
                return Err(Error { line, what: "m= port range out of bounds" });
            }
            (p, Some(n))
        }
        None => (num(Some(port), line, "m= port")?, None),
    };
    let formats: Vec<String> = w.map(|f| f.to_string()).collect();
    if formats.is_empty() {
        return Err(Error { line, what: "m= needs at least one format" });
    }
    if formats.len() > MAX_FORMATS {
        return Err(Error { line, what: "too many m= formats" });
    }
    Ok(Media {
        kind: kind.into(), port, ports, proto: proto.into(), formats,
        info: None, connections: Vec::new(), bandwidths: Vec::new(), key: None, attributes: Vec::new(),
    })
}

impl fmt::Display for Attribute {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a=")?;
        write_safe(f, &self.name)?;
        if let Some(v) = &self.value {
            f.write_str(":")?;
            write_safe(f, v)?;
        }
        f.write_str("\r\n")
    }
}
impl fmt::Display for Connection {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("c=")?;
        write_safe(f, &self.net)?;
        f.write_str(" ")?;
        write_safe(f, &self.family)?;
        f.write_str(" ")?;
        write_safe(f, &self.address)?;
        f.write_str("\r\n")
    }
}
impl fmt::Display for Bandwidth {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("b=")?;
        write_safe(f, &self.kind)?;
        write!(f, ":{}\r\n", self.value)
    }
}
impl fmt::Display for Media {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("m=")?;
        write_safe(f, &self.kind)?;
        write!(f, " {}", self.port)?;
        if let Some(n) = self.ports { write!(f, "/{}", n)?; }
        f.write_str(" ")?;
        write_safe(f, &self.proto)?;
        for x in &self.formats {
            f.write_str(" ")?;
            write_safe(f, x)?;
        }
        f.write_str("\r\n")?;
        if let Some(i) = &self.info {
            f.write_str("i=")?;
            write_safe(f, i)?;
            f.write_str("\r\n")?;
        }
        for c in &self.connections { c.fmt(f)?; }
        for b in &self.bandwidths { b.fmt(f)?; }
        if let Some(k) = &self.key {
            f.write_str("k=")?;
            write_safe(f, k)?;
            f.write_str("\r\n")?;
        }
        for a in &self.attributes { a.fmt(f)?; }
        Ok(())
    }
}
impl fmt::Display for Session {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let o = &self.origin;
        write!(f, "v={}\r\no=", self.version)?;
        write_safe(f, &o.username)?;
        write!(f, " {} {} ", o.session_id, o.session_version)?;
        write_safe(f, &o.net)?;
        f.write_str(" ")?;
        write_safe(f, &o.family)?;
        f.write_str(" ")?;
        write_safe(f, &o.address)?;
        f.write_str("\r\ns=")?;
        write_safe(f, &self.name)?;
        f.write_str("\r\n")?;
        if let Some(i) = &self.info {
            f.write_str("i=")?;
            write_safe(f, i)?;
            f.write_str("\r\n")?;
        }
        if let Some(u) = &self.uri {
            f.write_str("u=")?;
            write_safe(f, u)?;
            f.write_str("\r\n")?;
        }
        for e in &self.emails {
            f.write_str("e=")?;
            write_safe(f, e)?;
            f.write_str("\r\n")?;
        }
        for p in &self.phones {
            f.write_str("p=")?;
            write_safe(f, p)?;
            f.write_str("\r\n")?;
        }
        if let Some(c) = &self.connection { c.fmt(f)?; }
        for b in &self.bandwidths { b.fmt(f)?; }
        for t in &self.timing {
            write!(f, "t={} {}\r\n", t.start, t.stop)?;
            for r in &t.repeats {
                f.write_str("r=")?;
                write_safe(f, r)?;
                f.write_str("\r\n")?;
            }
        }
        if let Some(z) = &self.zone {
            f.write_str("z=")?;
            write_safe(f, z)?;
            f.write_str("\r\n")?;
        }
        if let Some(k) = &self.key {
            f.write_str("k=")?;
            write_safe(f, k)?;
            f.write_str("\r\n")?;
        }
        for a in &self.attributes { a.fmt(f)?; }
        for m in &self.media { m.fmt(f)?; }
        Ok(())
    }
}
