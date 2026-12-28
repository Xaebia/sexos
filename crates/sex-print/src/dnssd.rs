// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! DNS-SD over mDNS (RFC 6762, RFC 6763): browsing, advertising, TXT parsing
//! (`rp`, `pdl`, `URF`, `Color`, `Duplex`, `rs`, `cs`, `ty`, `UUID`), and a
//! TTL-expiring discovery cache for `_ipp._tcp.local`, `_ipps._tcp.local`,
//! `_uscan._tcp.local`, and `_uscans._tcp.local`.
//!
//! The same packets work as a legacy unicast query sent straight to one host's port
//! 5353 (RFC 6762 6.7), which is how Needle discovers when multicast is unavailable.
use crate::ipp_everywhere::PrinterCapabilities;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const MDNS_PORT: u16 = 5353;
pub const MDNS_V4: [u8; 4] = [224, 0, 0, 251];
pub const MDNS_V6: [u8; 16] = [0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xfb];

pub const IPP: &str = "_ipp._tcp.local";
pub const IPPS: &str = "_ipps._tcp.local";
pub const USCAN: &str = "_uscan._tcp.local";
pub const USCANS: &str = "_uscans._tcp.local";

/// Default TTL (seconds) for advertised/cached records when none is provided.
pub const DEFAULT_TTL_SECS: u32 = 120;
/// Maximum TTL (seconds) retained in [`DiscoveryCache`] (2 hours, RFC 6762 §10).
pub const MAX_TTL_SECS: u32 = 7200;
/// Maximum cached endpoints in [`DiscoveryCache`].
pub const MAX_CACHED_SERVICES: usize = 64;
/// Maximum cached `.local` host address records in [`DiscoveryCache`].
pub const MAX_CACHED_HOSTS: usize = 64;

pub mod rtype {
    pub const A: u16 = 1;
    pub const PTR: u16 = 12;
    pub const TXT: u16 = 16;
    pub const AAAA: u16 = 28;
    pub const SRV: u16 = 33;
    pub const ANY: u16 = 255;
}

/// Labels of a dotted name; `\.` keeps a dot inside a label (instance names).
fn labels(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = name.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => if let Some(n) = chars.next() { cur.push(n) },
            '.' => { out.push(core::mem::take(&mut cur)); }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

fn put_name(out: &mut Vec<u8>, name: &str) {
    let mut wire_len = 0usize;
    for l in labels(name) {
        if l.is_empty() { continue; }
        let b = l.as_bytes();
        let n = b.len().min(63);
        if wire_len + 1 + n >= MAX_DNS_NAME_WIRE_LEN { break; }
        out.push(n as u8);
        out.extend_from_slice(&b[..n]);
        wire_len += 1 + n;
    }
    out.push(0);
}

/// A query packet. `unicast_response` sets the QU bit (answer me directly).
pub fn query(id: u16, questions: &[(&str, u16)], unicast_response: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&id.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&(questions.len() as u16).to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    for (name, t) in questions {
        put_name(&mut out, name);
        out.extend_from_slice(&t.to_be_bytes());
        out.extend_from_slice(&(1u16 | if unicast_response { 0x8000 } else { 0 }).to_be_bytes());
    }
    out
}

/// The browse Needle sends: printers (IPP, IPPS) and scanners (eSCL, eSCL over TLS).
pub fn browse_query(id: u16, unicast_response: bool) -> Vec<u8> {
    query(id, &[(IPP, rtype::PTR), (IPPS, rtype::PTR), (USCAN, rtype::PTR), (USCANS, rtype::PTR)], unicast_response)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RData {
    Ptr(String),
    Srv { priority: u16, weight: u16, port: u16, target: String },
    Txt(Vec<Vec<u8>>),
    A([u8; 4]),
    Aaaa([u8; 16]),
    Other(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub name: String,
    pub rtype: u16,
    /// Without the cache-flush bit.
    pub class: u16,
    pub ttl: u32,
    pub data: RData,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    pub id: u16,
    pub flags: u16,
    pub questions: Vec<(String, u16)>,
    /// Answers, authority and additional records together.
    pub records: Vec<Record>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Truncated, BadName, Malformed }

pub const MAX_DNS_NAME_WIRE_LEN: usize = 255;
pub const MAX_NAME_JUMPS: usize = 16;
pub const MAX_QUESTIONS: usize = 256;
pub const MAX_RECORDS: usize = 512;
pub const MAX_TXT_ITEMS: usize = 256;

fn u16_at(b: &[u8], at: usize) -> Result<u16, Error> {
    let hi = *b.get(at).ok_or(Error::Truncated)?;
    let lo = *b.get(at.checked_add(1).ok_or(Error::Truncated)?).ok_or(Error::Truncated)?;
    Ok(u16::from_be_bytes([hi, lo]))
}

/// A (possibly compressed) name at `at`, whose uncompressed prefix stays within `limit`
/// (usually `b.len()`, or `start + len` inside an RR's RDATA); returns it and where the name ends.
fn read_name_in(b: &[u8], mut at: usize, limit: usize) -> Result<(String, usize), Error> {
    let mut name = String::new();
    let mut end = None;
    let mut cur_limit = limit.min(b.len());
    let mut wire_len = 0usize;
    let mut jumps = 0usize;
    for _ in 0..128 {
        if at >= cur_limit { return Err(Error::Truncated); }
        let len = b[at] as usize;
        if len == 0 {
            wire_len = wire_len.checked_add(1).ok_or(Error::BadName)?;
            if wire_len > MAX_DNS_NAME_WIRE_LEN {
                return Err(Error::BadName);
            }
            let next = at.checked_add(1).ok_or(Error::Truncated)?;
            return Ok((name, end.unwrap_or(next)));
        }
        if len & 0xC0 == 0xC0 {
            jumps += 1;
            if jumps > MAX_NAME_JUMPS {
                return Err(Error::BadName);
            }
            if at.checked_add(1).map_or(true, |n| n >= cur_limit) {
                return Err(Error::Truncated);
            }
            let ptr = (u16_at(b, at)? & 0x3FFF) as usize;
            if ptr < 12 || ptr >= at {
                return Err(Error::BadName);
            }
            if end.is_none() {
                end = Some(at.checked_add(2).ok_or(Error::Truncated)?);
            }
            at = ptr;
            // Following a back-pointer jumps into the earlier packet body.
            cur_limit = b.len();
            continue;
        }
        if len & 0xC0 != 0 { return Err(Error::BadName); }
        wire_len = wire_len.checked_add(1 + len).ok_or(Error::BadName)?;
        if wire_len > MAX_DNS_NAME_WIRE_LEN {
            return Err(Error::BadName);
        }
        let label_start = at.checked_add(1).ok_or(Error::Truncated)?;
        let label_end = label_start.checked_add(len).ok_or(Error::Truncated)?;
        if label_end > cur_limit {
            return Err(Error::Truncated);
        }
        let l = b.get(label_start..label_end).ok_or(Error::Truncated)?;
        if !name.is_empty() { name.push('.'); }
        let decoded = String::from_utf8_lossy(l);
        for c in decoded.chars() {
            if c == '.' || c == '\\' { name.push('\\'); }
            name.push(c);
        }
        at = label_end;
    }
    Err(Error::BadName)
}

fn read_name(b: &[u8], at: usize) -> Result<(String, usize), Error> {
    read_name_in(b, at, b.len())
}

impl Packet {
    pub fn parse(b: &[u8]) -> Result<Packet, Error> {
        let id = u16_at(b, 0)?;
        let flags = u16_at(b, 2)?;
        let counts = [u16_at(b, 4)?, u16_at(b, 6)?, u16_at(b, 8)?, u16_at(b, 10)?];
        let qcount = counts[0] as usize;
        let rcount = counts[1] as usize + counts[2] as usize + counts[3] as usize;
        if qcount > MAX_QUESTIONS || rcount > MAX_RECORDS {
            return Err(Error::Malformed);
        }
        let mut at = 12usize;
        let mut questions = Vec::new();
        for _ in 0..qcount {
            let (n, e) = read_name(b, at)?;
            let qtype = u16_at(b, e)?;
            let _qclass = u16_at(b, e.checked_add(2).ok_or(Error::Truncated)?)?;
            questions.push((n, qtype));
            at = e.checked_add(4).ok_or(Error::Truncated)?;
        }
        let mut records = Vec::new();
        for _ in 0..rcount {
            let (name, e) = read_name(b, at)?;
            let rtype = u16_at(b, e)?;
            let class = u16_at(b, e.checked_add(2).ok_or(Error::Truncated)?)? & 0x7FFF;
            let ttl_hi = u16_at(b, e.checked_add(4).ok_or(Error::Truncated)?)? as u32;
            let ttl_lo = u16_at(b, e.checked_add(6).ok_or(Error::Truncated)?)? as u32;
            let ttl = (ttl_hi << 16) | ttl_lo;
            let len = u16_at(b, e.checked_add(8).ok_or(Error::Truncated)?)? as usize;
            let start = e.checked_add(10).ok_or(Error::Truncated)?;
            let rdata_end = start.checked_add(len).ok_or(Error::Truncated)?;
            let rd = b.get(start..rdata_end).ok_or(Error::Truncated)?;
            let data = match rtype {
                rtype::PTR => {
                    let (target, name_end) = read_name_in(b, start, rdata_end)?;
                    if name_end != rdata_end {
                        return Err(Error::Malformed);
                    }
                    RData::Ptr(target)
                }
                rtype::SRV => {
                    if len < 7 {
                        return Err(Error::Truncated);
                    }
                    let target_start = start.checked_add(6).ok_or(Error::Truncated)?;
                    let (target, name_end) = read_name_in(b, target_start, rdata_end)?;
                    if name_end != rdata_end {
                        return Err(Error::Malformed);
                    }
                    RData::Srv {
                        priority: u16_at(rd, 0)?, weight: u16_at(rd, 2)?, port: u16_at(rd, 4)?, target,
                    }
                }
                rtype::TXT => {
                    let mut items = Vec::new();
                    let mut i = 0usize;
                    while i < rd.len() {
                        if items.len() >= MAX_TXT_ITEMS {
                            return Err(Error::Malformed);
                        }
                        let n = rd[i] as usize;
                        let item_start = i.checked_add(1).ok_or(Error::Truncated)?;
                        let item_end = item_start.checked_add(n).ok_or(Error::Truncated)?;
                        items.push(rd.get(item_start..item_end).ok_or(Error::Truncated)?.to_vec());
                        i = item_end;
                    }
                    RData::Txt(items)
                }
                rtype::A => {
                    if len != 4 {
                        return Err(Error::Malformed);
                    }
                    RData::A([rd[0], rd[1], rd[2], rd[3]])
                }
                rtype::AAAA => {
                    if len != 16 {
                        return Err(Error::Malformed);
                    }
                    let mut a = [0u8; 16];
                    a.copy_from_slice(rd);
                    RData::Aaaa(a)
                }
                _ => RData::Other(rd.to_vec()),
            };
            records.push(Record { name, rtype, class, ttl, data });
            at = rdata_end;
        }
        Ok(Packet { id, flags, questions, records })
    }

    pub fn is_response(&self) -> bool { self.flags & 0x8000 != 0 }

    /// Encode this packet into RFC 1035 / RFC 6762 DNS-SD wire format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.id.to_be_bytes());
        out.extend_from_slice(&self.flags.to_be_bytes());
        out.extend_from_slice(&(self.questions.len() as u16).to_be_bytes());
        out.extend_from_slice(&(self.records.len() as u16).to_be_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        for (name, rtype) in &self.questions {
            put_name(&mut out, name);
            out.extend_from_slice(&rtype.to_be_bytes());
            out.extend_from_slice(&1u16.to_be_bytes());
        }
        for r in &self.records {
            put_name(&mut out, &r.name);
            out.extend_from_slice(&r.rtype.to_be_bytes());
            out.extend_from_slice(&r.class.to_be_bytes());
            out.extend_from_slice(&r.ttl.to_be_bytes());
            let mut rdata = Vec::new();
            match &r.data {
                RData::Ptr(target) => put_name(&mut rdata, target),
                RData::Srv { priority, weight, port, target } => {
                    rdata.extend_from_slice(&priority.to_be_bytes());
                    rdata.extend_from_slice(&weight.to_be_bytes());
                    rdata.extend_from_slice(&port.to_be_bytes());
                    put_name(&mut rdata, target);
                }
                RData::Txt(items) => {
                    if items.is_empty() {
                        rdata.push(0);
                    } else {
                        for item in items {
                            let n = item.len().min(255);
                            rdata.push(n as u8);
                            rdata.extend_from_slice(&item[..n]);
                        }
                    }
                }
                RData::A(a) => rdata.extend_from_slice(a),
                RData::Aaaa(a) => rdata.extend_from_slice(a),
                RData::Other(raw) => rdata.extend_from_slice(raw),
            }
            out.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
            out.extend_from_slice(&rdata);
        }
        out
    }
}

/// Encode `key=value` TXT entries into RFC 6763 length-prefixed items.
pub fn encode_txt(entries: &[(&str, &str)]) -> Vec<Vec<u8>> {
    entries
        .iter()
        .map(|(k, v)| {
            let s = if v.is_empty() { k.to_string() } else { format!("{k}={v}") };
            s.into_bytes()
        })
        .collect()
}

/// Build an unsolicited or query-response DNS-SD advertisement packet (`PTR`, `SRV`,
/// `TXT`, and optional `A` / `AAAA`). Setting `ttl = 0` emits an RFC 6762 goodbye packet.
#[allow(clippy::too_many_arguments)]
pub fn advertise_service(
    id: u16,
    service_type: &str,
    instance_label: &str,
    host: &str,
    port: u16,
    ttl: u32,
    v4: Option<[u8; 4]>,
    v6: Option<[u8; 16]>,
    txt: &[(&str, &str)],
) -> Vec<u8> {
    let escaped_label: String = instance_label
        .chars()
        .flat_map(|c| match c {
            '.' | '\\' => alloc::vec!['\\', c],
            _ => alloc::vec![c],
        })
        .collect();
    let instance = format!("{escaped_label}.{service_type}");
    let mut records = Vec::new();
    records.push(Record {
        name: service_type.to_string(),
        rtype: rtype::PTR,
        class: 1,
        ttl,
        data: RData::Ptr(instance.clone()),
    });
    records.push(Record {
        name: instance.clone(),
        rtype: rtype::SRV,
        class: 1 | 0x8000,
        ttl,
        data: RData::Srv { priority: 0, weight: 0, port, target: host.to_string() },
    });
    records.push(Record {
        name: instance,
        rtype: rtype::TXT,
        class: 1 | 0x8000,
        ttl,
        data: RData::Txt(encode_txt(txt)),
    });
    if let Some(ip4) = v4 {
        records.push(Record {
            name: host.to_string(),
            rtype: rtype::A,
            class: 1 | 0x8000,
            ttl,
            data: RData::A(ip4),
        });
    }
    if let Some(ip6) = v6 {
        records.push(Record {
            name: host.to_string(),
            rtype: rtype::AAAA,
            class: 1 | 0x8000,
            ttl,
            data: RData::Aaaa(ip6),
        });
    }
    Packet { id, flags: 0x8400, questions: Vec::new(), records }.encode()
}

/// Typed TXT capabilities extracted from an eSCL (`_uscan._tcp.local` / `_uscans._tcp.local`) announcement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScannerTxtCaps {
    pub resource_path: String,
    pub color_spaces: Vec<String>,
    pub pdl_formats: Vec<String>,
    pub model: Option<String>,
    pub uuid: Option<String>,
    pub duplex: bool,
    pub is_tls: bool,
}

/// One advertised printer or scanner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Service {
    /// Full instance name, e.g. `Office Printer._ipp._tcp.local`.
    pub instance: String,
    /// `_ipp._tcp.local` ...
    pub service: String,
    pub host: String,
    pub port: u16,
    pub txt: Vec<(String, String)>,
    pub v4: Vec<[u8; 4]>,
    pub v6: Vec<[u8; 16]>,
    /// Minimum TTL (seconds) observed across this service's records (`0` on goodbye).
    pub ttl: u32,
}

fn parse_txt_bool(val: &str) -> bool {
    matches!(val.trim().to_ascii_lowercase().as_str(), "t" | "true" | "1" | "yes")
}

/// True when `ip` is RFC 1918 private (`10/8`, `172.16/12`, `192.168/16`) or IPv4 link-local (`169.254/16`).
pub fn is_local_mdns_ipv4(ip: [u8; 4]) -> bool {
    ip[0] == 10
        || (ip[0] == 172 && (16..=31).contains(&ip[1]))
        || (ip[0] == 192 && ip[1] == 168)
        || (ip[0] == 169 && ip[1] == 254)
}

/// True when `ip` is IPv6 link-local (`fe80::/10`) or Unique Local Address (`fc00::/7`).
pub fn is_local_mdns_ipv6(ip: [u8; 16]) -> bool {
    (ip[0] == 0xfe && (ip[1] & 0xc0) == 0x80) || ((ip[0] & 0xfe) == 0xfc)
}

/// True when `host` is a `.local` mDNS hostname (never an external/cloud FQDN).
pub fn is_local_mdns_host(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.');
    !h.is_empty()
        && !h.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || matches!(b, b'/' | b'?' | b'#' | b'@'))
        && h.len() > 6
        && h[h.len() - 6..].eq_ignore_ascii_case(".local")
}

fn parse_ipv4_literal(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.split('.');
    let ip = [
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    ];
    if parts.next().is_some() { return None; }
    Some(ip)
}

fn allowed_mdns_v4(ip: [u8; 4], allow_loopback: bool) -> bool {
    is_local_mdns_ipv4(ip) || (allow_loopback && ip[0] == 127)
}

fn allowed_mdns_v6(ip: [u8; 16], allow_loopback: bool) -> bool {
    is_local_mdns_ipv6(ip) || (allow_loopback && ip == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
}

impl Service {
    /// The person-facing name: the instance label, unescaped.
    pub fn name(&self) -> String { labels(&self.instance).into_iter().next().unwrap_or_default() }
    /// A TXT value by key (keys are case-insensitive, RFC 6763 6.4).
    pub fn txt(&self, key: &str) -> Option<&str> { self.txt.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str()) }
    pub fn is_printer(&self) -> bool { self.service.eq_ignore_ascii_case(IPP) || self.service.eq_ignore_ascii_case(IPPS) }
    pub fn is_scanner(&self) -> bool { self.service.eq_ignore_ascii_case(USCAN) || self.service.eq_ignore_ascii_case(USCANS) }
    pub fn is_tls(&self) -> bool { self.service.eq_ignore_ascii_case(IPPS) || self.service.eq_ignore_ascii_case(USCANS) }

    /// Printer resource path (`rp`, e.g. `ipp/print`).
    pub fn rp(&self) -> Option<&str> { self.txt("rp").filter(|s| !s.is_empty()) }
    /// Comma-separated document formats from `pdl`.
    pub fn pdl(&self) -> Vec<&str> {
        self.txt("pdl")
            .map(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    }
    /// Comma-separated URF tokens from `URF`.
    pub fn urf(&self) -> Vec<&str> {
        self.txt("URF")
            .map(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    }
    /// Color support advertised in TXT `Color` (`T`/`F`), if present.
    pub fn color_supported(&self) -> Option<bool> { self.txt("Color").map(parse_txt_bool) }
    /// Duplex support advertised in TXT `Duplex` (`T`/`F`), if present.
    pub fn duplex_supported(&self) -> Option<bool> { self.txt("Duplex").map(parse_txt_bool) }
    /// eSCL resource path (`rs`, e.g. `eSCL`).
    pub fn rs(&self) -> Option<&str> { self.txt("rs").filter(|s| !s.is_empty()) }
    /// eSCL color spaces from `cs` (`color,grayscale,binary`).
    pub fn cs(&self) -> Vec<&str> {
        self.txt("cs")
            .map(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default()
    }
    /// Device model/product display string from `ty` or `product`.
    pub fn ty(&self) -> Option<&str> {
        self.txt("ty")
            .filter(|s| !s.is_empty())
            .or_else(|| self.txt("product").map(|p| p.trim_start_matches('(').trim_end_matches(')')).filter(|s| !s.is_empty()))
    }

    /// Parse IPP TXT records (`rp`, `pdl`, `URF`, `Color`, `Duplex`, `ty`, `UUID`) into [`PrinterCapabilities`].
    pub fn printer_capabilities(&self) -> Option<PrinterCapabilities> {
        if !self.is_printer() {
            return None;
        }
        let entries: Vec<String> = self.txt.iter().map(|(k, v)| format!("{k}={v}")).collect();
        Some(PrinterCapabilities::from_mdns_txt_records(&entries))
    }

    /// Parse eSCL TXT records (`rs`, `cs`, `pdl`, `ty`, `UUID`, `duplex`) into [`ScannerTxtCaps`].
    pub fn scanner_txt_caps(&self) -> Option<ScannerTxtCaps> {
        if !self.is_scanner() {
            return None;
        }
        Some(ScannerTxtCaps {
            resource_path: self.rs().unwrap_or("eSCL").trim_start_matches('/').to_string(),
            color_spaces: self.cs().into_iter().map(String::from).collect(),
            pdl_formats: self.pdl().into_iter().map(String::from).collect(),
            model: self.ty().map(String::from),
            uuid: self.txt("uuid").map(String::from),
            duplex: self.duplex_supported().unwrap_or(false),
            is_tls: self.is_tls(),
        })
    }

    /// The address to use: the first IPv4 address, else IPv6, else the host name.
    pub fn address(&self) -> String {
        if let Some(a) = self.v4.first() { return format!("{}.{}.{}.{}", a[0], a[1], a[2], a[3]); }
        if let Some(a) = self.v6.first() {
            let groups: Vec<String> = a.chunks(2).map(|c| format!("{:x}", u16::from_be_bytes([c[0], c[1]]))).collect();
            return format!("[{}]", groups.join(":"));
        }
        self.host.trim_end_matches('.').to_string()
    }

    /// `ipp://addr:port/rp` for printers, `http://addr:port/rs` for scanners.
    /// Rejects CRLF/control/whitespace/SSRF host/path characters in untrusted TXT records
    /// and refuses non-local/public IP addresses or non-`.local` hostnames.
    pub fn uri(&self) -> String {
        let s = self.service.to_ascii_lowercase();
        let (scheme, key, default) = if s.starts_with("_ipps") { ("ipps", "rp", "ipp/print") } else if s.starts_with("_ipp") { ("ipp", "rp", "ipp/print") }
            else if s.starts_with("_uscans") { ("https", "rs", "eSCL") } else { ("http", "rs", "eSCL") };
        let path = self.txt(key).unwrap_or(default).trim_start_matches('/');
        if let Some(a) = self.v4.first() {
            if !allowed_mdns_v4(*a, true) { return String::new(); }
        } else if let Some(a) = self.v6.first() {
            if !allowed_mdns_v6(*a, true) { return String::new(); }
        } else if !is_local_mdns_host(&self.host)
            && !parse_ipv4_literal(&self.host).is_some_and(|ip| allowed_mdns_v4(ip, true))
            && self.host != "::1"
        {
            return String::new();
        }
        let addr = self.address();
        if addr.is_empty() || path.bytes().any(|b| b.is_ascii_control() || b.is_ascii_whitespace()) {
            return String::new();
        }
        let raw = format!("{scheme}://{}:{}/{path}", addr, self.port);
        match crate::url::Url::parse(&raw) {
            Some(valid) => valid.to_string(),
            None => String::new(),
        }
    }
}

/// Every service of the browsed types the packet describes. Instances whose SRV
/// wasn't included come back with port 0 (ask again for `instance` SRV/TXT).
/// Enforces local-network-only addresses (RFC 1918, `169.254/16`, `fe80::/10`, `fc00::/7`)
/// and `.local` SRV hosts.
pub fn services(p: &Packet) -> Vec<Service> {
    services_with_policy(p, false)
}

fn services_with_policy(p: &Packet, allow_loopback: bool) -> Vec<Service> {
    let wanted = [IPP, IPPS, USCAN, USCANS];
    let mut out: Vec<Service> = Vec::new();
    for r in &p.records {
        if let RData::Ptr(instance) = &r.data {
            if wanted.iter().any(|w| w.eq_ignore_ascii_case(&r.name)) && !out.iter().any(|s| s.instance.eq_ignore_ascii_case(instance)) {
                out.push(Service { instance: instance.clone(), service: r.name.clone(), ttl: r.ttl, ..Default::default() });
            }
        }
    }
    // A packet answering an SRV/TXT question directly, with no PTR.
    for r in &p.records {
        if matches!(r.data, RData::Srv { .. }) && !out.iter().any(|s| s.instance.eq_ignore_ascii_case(&r.name)) {
            if let Some(w) = wanted.iter().find(|w| r.name.to_ascii_lowercase().ends_with(&format!(".{}", w.to_ascii_lowercase()))) {
                out.push(Service { instance: r.name.clone(), service: w.to_string(), ttl: r.ttl, ..Default::default() });
            }
        }
    }
    for s in out.iter_mut() { fill_with_policy(s, p, allow_loopback); }
    out.retain(|s| {
        let had_bad_srv = s.host.is_empty()
            && p.records.iter().any(|r| {
                r.name.eq_ignore_ascii_case(&s.instance)
                    && matches!(&r.data, RData::Srv { target, .. } if !is_local_mdns_host(target))
            });
        !had_bad_srv
    });
    out
}

/// Fills SRV, TXT and local-network addresses for `s` from `p` (also for a follow-up answer).
pub fn fill(s: &mut Service, p: &Packet) {
    fill_with_policy(s, p, false);
}

fn fill_with_policy(s: &mut Service, p: &Packet, allow_loopback: bool) {
    let mut min_ttl = if s.ttl > 0 { Some(s.ttl) } else { None };
    let mut saw_zero = false;
    let mut note_ttl = |ttl: u32| {
        if ttl == 0 {
            saw_zero = true;
        } else {
            min_ttl = Some(match min_ttl { Some(cur) => cur.min(ttl), None => ttl });
        }
    };
    for r in &p.records {
        if !r.name.eq_ignore_ascii_case(&s.instance) { continue; }
        match &r.data {
            RData::Srv { port, target, .. } => {
                if is_local_mdns_host(target) {
                    s.port = *port;
                    s.host = target.clone();
                    note_ttl(r.ttl);
                }
            }
            RData::Txt(items) => {
                s.txt = items.iter().filter(|i| !i.is_empty()).map(|i| {
                    let t = String::from_utf8_lossy(i);
                    match t.split_once('=') { Some((k, v)) => (k.to_string(), v.to_string()), None => (t.to_string(), String::new()) }
                }).collect();
                note_ttl(r.ttl);
            }
            _ => {}
        }
    }
    for r in &p.records {
        if s.host.is_empty() || !r.name.eq_ignore_ascii_case(&s.host) { continue; }
        match r.data {
            RData::A(a) if allowed_mdns_v4(a, allow_loopback) => {
                if !s.v4.contains(&a) { s.v4.push(a); }
                note_ttl(r.ttl);
            }
            RData::Aaaa(a) if allowed_mdns_v6(a, allow_loopback) => {
                if !s.v6.contains(&a) { s.v6.push(a); }
                note_ttl(r.ttl);
            }
            _ => {}
        }
    }
    if saw_zero && min_ttl.is_none() {
        s.ttl = 0;
    } else if let Some(t) = min_ttl {
        s.ttl = t;
    }
}

/// One discovered service cached with explicit expiry timestamp (`now_ms` clock).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedService {
    pub service: Service,
    pub observed_ms: u64,
    pub expires_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CachedHost {
    host: String,
    v4: Option<[u8; 4]>,
    v6: Option<[u8; 16]>,
    observed_ms: u64,
    expires_ms: u64,
}

fn norm_host(host: &str) -> String {
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

/// Bounded TTL-expiring cache for mDNS/DNS-SD printer & scanner endpoints and `.local` hosts.
///
/// Pure state machine using explicit `now_ms: u64` timestamps (`#![no_std]` + `alloc`).
/// Clock rollback (`now_ms < last_clock_ms`) flushes all entries so stale endpoints never resurrect.
#[derive(Clone, Debug, Default)]
pub struct DiscoveryCache {
    services: Vec<CachedService>,
    hosts: Vec<CachedHost>,
    last_clock_ms: u64,
}

impl DiscoveryCache {
    pub const fn new() -> Self {
        Self { services: Vec::new(), hosts: Vec::new(), last_clock_ms: 0 }
    }

    pub fn clear(&mut self) {
        self.services.clear();
        self.hosts.clear();
    }

    fn check_clock(&mut self, now_ms: u64) {
        if now_ms < self.last_clock_ms {
            self.clear();
        }
        self.last_clock_ms = now_ms;
    }

    /// Prune expired services and `.local` host records at `now_ms`. Returns removed count.
    pub fn prune(&mut self, now_ms: u64) -> usize {
        self.check_clock(now_ms);
        let before = self.services.len() + self.hosts.len();
        self.services.retain(|e| now_ms >= e.observed_ms && now_ms < e.expires_ms);
        self.hosts.retain(|h| now_ms >= h.observed_ms && now_ms < h.expires_ms);
        before - (self.services.len() + self.hosts.len())
    }

    /// Ingest a parsed LAN multicast DNS-SD response packet at `now_ms`.
    ///
    /// Enforces local-network-only addresses (`10/8`, `172.16/12`, `192.168/16`,
    /// `169.254/16`, `fe80::/10`, `fc00::/7`) and `.local` hosts; rejects public/cloud
    /// and loopback IPs, handles TTL updates, and processes RFC 6762 goodbye (`ttl == 0`).
    pub fn ingest_packet(&mut self, packet: &Packet, now_ms: u64) -> usize {
        self.ingest_packet_with_policy(packet, now_ms, false)
    }

    /// Variant of [`DiscoveryCache::ingest_packet`] allowing loopback (`127.0.0.0/8`, `::1`)
    /// ONLY when `peer_is_loopback` is true (an explicit unicast query to `127.0.0.1`).
    /// Public/cloud IPs and external SRV targets are always rejected.
    pub fn ingest_packet_from_peer(&mut self, packet: &Packet, now_ms: u64, peer_is_loopback: bool) -> usize {
        self.ingest_packet_with_policy(packet, now_ms, peer_is_loopback)
    }

    fn ingest_packet_with_policy(&mut self, packet: &Packet, now_ms: u64, allow_loopback: bool) -> usize {
        if !packet.is_response() {
            return 0;
        }
        self.prune(now_ms);
        let mut touched = 0usize;

        // 1. Ingest standalone A/AAAA records for `.local` host resolution (local ranges only).
        for r in &packet.records {
            let norm = norm_host(&r.name);
            if !is_local_mdns_host(&norm) {
                continue;
            }
            match r.data {
                RData::A(ip4) if allowed_mdns_v4(ip4, allow_loopback) => {
                    touched += self.upsert_host(&norm, Some(ip4), None, r.ttl, now_ms);
                }
                RData::Aaaa(ip6) if allowed_mdns_v6(ip6, allow_loopback) => {
                    touched += self.upsert_host(&norm, None, Some(ip6), r.ttl, now_ms);
                }
                _ => {}
            }
        }

        // 2. Evict PTR instances advertised with TTL = 0 (goodbye).
        for r in &packet.records {
            if r.ttl == 0 {
                if let RData::Ptr(instance) = &r.data {
                    let before = self.services.len();
                    self.services.retain(|e| !e.service.instance.eq_ignore_ascii_case(instance));
                    touched += before - self.services.len();
                } else if matches!(r.data, RData::Srv { .. }) {
                    let before = self.services.len();
                    self.services.retain(|e| !e.service.instance.eq_ignore_ascii_case(&r.name));
                    touched += before - self.services.len();
                }
            }
        }

        // 3. Fill any already-cached services from follow-up SRV/TXT/A/AAAA records.
        for entry in &mut self.services {
            let before = entry.service.clone();
            fill_with_policy(&mut entry.service, packet, allow_loopback);
            if entry.service != before && entry.service.ttl > 0 {
                let ttl = entry.service.ttl.clamp(1, MAX_TTL_SECS);
                entry.observed_ms = now_ms;
                entry.expires_ms = now_ms.saturating_add(u64::from(ttl) * 1000);
                touched += 1;
            }
        }

        // 4. Insert/update services announced in this packet.
        for mut svc in services_with_policy(packet, allow_loopback) {
            if svc.ttl == 0 {
                self.services.retain(|e| !e.service.instance.eq_ignore_ascii_case(&svc.instance));
                continue;
            }
            if !svc.host.is_empty() && !is_local_mdns_host(&svc.host) {
                continue;
            }
            // If this packet carried explicit A/AAAA records for `svc.host` and ALL were
            // rejected as public/cloud/disallowed, refuse to cache the poisoned service.
            let had_rejected_addr = !svc.host.is_empty()
                && svc.v4.is_empty()
                && svc.v6.is_empty()
                && packet.records.iter().any(|r| {
                    r.name.eq_ignore_ascii_case(&svc.host)
                        && matches!(r.data, RData::A(_) | RData::Aaaa(_))
                });
            if had_rejected_addr {
                continue;
            }
            // Enrich from already-cached `.local` host addresses if A/AAAA came earlier.
            if !svc.host.is_empty() {
                let hnorm = norm_host(&svc.host);
                if let Some(h) = self.hosts.iter().find(|h| h.host == hnorm) {
                    if let Some(v4) = h.v4 {
                        if !svc.v4.contains(&v4) { svc.v4.push(v4); }
                    }
                    if let Some(v6) = h.v6 {
                        if !svc.v6.contains(&v6) { svc.v6.push(v6); }
                    }
                }
            }
            let ttl_secs = svc.ttl.clamp(1, MAX_TTL_SECS);
            let expires_ms = now_ms.saturating_add(u64::from(ttl_secs) * 1000);
            if let Some(existing) = self.services.iter_mut().find(|e| e.service.instance.eq_ignore_ascii_case(&svc.instance)) {
                if svc.port == 0 { svc.port = existing.service.port; }
                if svc.host.is_empty() { svc.host = existing.service.host.clone(); }
                if svc.txt.is_empty() { svc.txt = existing.service.txt.clone(); }
                if svc.v4.is_empty() { svc.v4 = existing.service.v4.clone(); }
                if svc.v6.is_empty() { svc.v6 = existing.service.v6.clone(); }
                existing.service = svc;
                existing.observed_ms = now_ms;
                existing.expires_ms = expires_ms;
            } else {
                if self.services.len() >= MAX_CACHED_SERVICES {
                    if let Some(oldest) = self.services.iter().enumerate().min_by_key(|(_, e)| e.expires_ms).map(|(i, _)| i) {
                        self.services.swap_remove(oldest);
                    }
                }
                self.services.push(CachedService { service: svc, observed_ms: now_ms, expires_ms });
            }
            touched += 1;
        }
        touched
    }

    fn upsert_host(&mut self, host: &str, v4: Option<[u8; 4]>, v6: Option<[u8; 16]>, ttl: u32, now_ms: u64) -> usize {
        if ttl == 0 {
            let before = self.hosts.len();
            self.hosts.retain(|h| h.host != host);
            return before - self.hosts.len();
        }
        let ttl_secs = ttl.clamp(1, MAX_TTL_SECS);
        let expires_ms = now_ms.saturating_add(u64::from(ttl_secs) * 1000);
        if let Some(existing) = self.hosts.iter_mut().find(|h| h.host == host) {
            if let Some(a4) = v4 { existing.v4 = Some(a4); }
            if let Some(a6) = v6 { existing.v6 = Some(a6); }
            existing.observed_ms = now_ms;
            existing.expires_ms = expires_ms;
        } else {
            if self.hosts.len() >= MAX_CACHED_HOSTS {
                if let Some(oldest) = self.hosts.iter().enumerate().min_by_key(|(_, h)| h.expires_ms).map(|(i, _)| i) {
                    self.hosts.swap_remove(oldest);
                }
            }
            self.hosts.push(CachedHost {
                host: host.to_string(),
                v4,
                v6,
                observed_ms: now_ms,
                expires_ms,
            });
        }
        1
    }

    /// All non-expired discovered services at `now_ms`.
    pub fn services(&mut self, now_ms: u64) -> Vec<&CachedService> {
        self.prune(now_ms);
        self.services.iter().collect()
    }

    /// All non-expired IPP / IPPS printers at `now_ms`.
    pub fn printers(&mut self, now_ms: u64) -> Vec<&CachedService> {
        self.prune(now_ms);
        self.services.iter().filter(|e| e.service.is_printer()).collect()
    }

    /// All non-expired eSCL scanners (`_uscan` / `_uscans`) at `now_ms`.
    pub fn scanners(&mut self, now_ms: u64) -> Vec<&CachedService> {
        self.prune(now_ms);
        self.services.iter().filter(|e| e.service.is_scanner()).collect()
    }

    /// Resolve a cached `.local` hostname at `now_ms`.
    pub fn resolve_local_host(&mut self, host: &str, now_ms: u64) -> Option<(Option<[u8; 4]>, Option<[u8; 16]>)> {
        self.prune(now_ms);
        let norm = norm_host(host);
        self.hosts
            .iter()
            .find(|h| h.host == norm)
            .map(|h| (h.v4, h.v6))
            .or_else(|| {
                self.services
                    .iter()
                    .find(|e| norm_host(&e.service.host) == norm)
                    .map(|e| (e.service.v4.first().copied(), e.service.v6.first().copied()))
                    .filter(|(v4, v6)| v4.is_some() || v6.is_some())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertise_parse_and_txt_helpers() {
        let pkt_bytes = advertise_service(
            0x4e64,
            USCAN,
            "Canon LiDE 400",
            "canon-scan.local",
            8080,
            120,
            Some([192, 168, 1, 77]),
            None,
            &[
                ("txtvers", "1"),
                ("rs", "eSCL"),
                ("cs", "color,grayscale,binary"),
                ("pdl", "image/png,image/jpeg,application/pdf"),
                ("ty", "Canon CanoScan LiDE 400"),
                ("Duplex", "F"),
                ("UUID", "11112222-3333-4444-5555-666677778888"),
            ],
        );
        let pkt = Packet::parse(&pkt_bytes).unwrap();
        assert!(pkt.is_response());
        let svcs = services(&pkt);
        assert_eq!(svcs.len(), 1);
        let s = &svcs[0];
        assert!(s.is_scanner());
        assert!(!s.is_tls());
        assert_eq!(s.ttl, 120);
        assert_eq!(s.rs(), Some("eSCL"));
        assert_eq!(s.cs(), ["color", "grayscale", "binary"]);
        assert_eq!(s.pdl(), ["image/png", "image/jpeg", "application/pdf"]);
        assert_eq!(s.ty(), Some("Canon CanoScan LiDE 400"));
        assert_eq!(s.duplex_supported(), Some(false));
        let sc = s.scanner_txt_caps().unwrap();
        assert_eq!(sc.resource_path, "eSCL");
        assert_eq!(sc.model.as_deref(), Some("Canon CanoScan LiDE 400"));
        assert_eq!(s.uri(), "http://192.168.1.77:8080/eSCL");
    }

    #[test]
    fn discovery_cache_ttl_expiry_goodbye_and_rollback() {
        let mut cache = DiscoveryCache::new();
        let ipp_bytes = advertise_service(
            1,
            IPP,
            "Office Laser",
            "laser.local",
            631,
            10,
            Some([10, 0, 0, 20]),
            None,
            &[
                ("rp", "ipp/print"),
                ("pdl", "application/pdf,image/pwg-raster"),
                ("Color", "T"),
                ("Duplex", "T"),
                ("URF", "V1.4,RS300,DM1"),
                ("ty", "Brother HL-L2350DW"),
            ],
        );
        let pkt = Packet::parse(&ipp_bytes).unwrap();
        assert!(cache.ingest_packet(&pkt, 1_000) > 0);
        assert_eq!(cache.printers(1_000).len(), 1);
        assert_eq!(cache.resolve_local_host("laser.local.", 5_000), Some((Some([10, 0, 0, 20]), None)));

        // Still valid at 10_999 ms, expired at 11_000 ms (10s TTL).
        assert_eq!(cache.printers(10_999).len(), 1);
        assert_eq!(cache.printers(11_000).len(), 0);
        assert_eq!(cache.resolve_local_host("laser.local", 11_000), None);

        // Re-add then evict with RFC 6762 goodbye (ttl=0).
        let pkt2 = Packet::parse(&advertise_service(
            2,
            IPPS,
            "Secure Laser",
            "sec.local",
            631,
            60,
            Some([10, 0, 0, 21]),
            None,
            &[("rp", "ipp/print"), ("ty", "Secure Printer")],
        )).unwrap();
        cache.ingest_packet(&pkt2, 20_000);
        assert_eq!(cache.printers(20_500).len(), 1);
        assert!(cache.printers(20_500)[0].service.is_tls());

        let bye = Packet::parse(&advertise_service(
            3,
            IPPS,
            "Secure Laser",
            "sec.local",
            631,
            0,
            Some([10, 0, 0, 21]),
            None,
            &[("rp", "ipp/print")],
        )).unwrap();
        cache.ingest_packet(&bye, 21_000);
        assert_eq!(cache.printers(21_000).len(), 0);

        // Clock rollback flushes cache cleanly.
        cache.ingest_packet(&pkt2, 30_000);
        assert_eq!(cache.printers(30_000).len(), 1);
        assert_eq!(cache.printers(29_999).len(), 0);
    }

    #[test]
    fn parser_rejects_truncation_loops_invalid_labels_and_crlf_txt() {
        // Truncated question QCLASS (missing final 2 bytes of QCLASS).
        use alloc::vec;
        let mut q_trunc = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        q_trunc.extend_from_slice(&[1, b'a', 0, 0, 12]);
        assert_eq!(Packet::parse(&q_trunc), Err(Error::Truncated));

        // Compression pointer loop (0xC0 0x0C pointing to offset 12 itself).
        let mut loop_pkt = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        loop_pkt.extend_from_slice(&[0xC0, 0x0C, 0, 12, 0, 1]);
        assert_eq!(Packet::parse(&loop_pkt), Err(Error::BadName));

        // Invalid label tag bits (0x40 / 0x80).
        let mut bad_bits = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        bad_bits.extend_from_slice(&[0x40, 0, 0, 12, 0, 1]);
        assert_eq!(Packet::parse(&bad_bits), Err(Error::BadName));
        bad_bits[12] = 0x80;
        assert_eq!(Packet::parse(&bad_bits), Err(Error::BadName));

        // Truncated SRV RDATA (rdlength = 6 < 7) must fail as Error::Truncated.
        let mut srv_short = vec![0, 1, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        srv_short.extend_from_slice(&[1, b'a', 0]);
        srv_short.extend_from_slice(&rtype::SRV.to_be_bytes());
        srv_short.extend_from_slice(&1u16.to_be_bytes());
        srv_short.extend_from_slice(&120u32.to_be_bytes());
        srv_short.extend_from_slice(&6u16.to_be_bytes());
        srv_short.extend_from_slice(&[0, 0, 0, 0, 0, 1]);
        assert_eq!(Packet::parse(&srv_short), Err(Error::Truncated));

        // PTR name extending past its rdlength must fail as Error::Truncated.
        let mut ptr_over = vec![0, 1, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        ptr_over.extend_from_slice(&[1, b'a', 0]);
        ptr_over.extend_from_slice(&rtype::PTR.to_be_bytes());
        ptr_over.extend_from_slice(&1u16.to_be_bytes());
        ptr_over.extend_from_slice(&120u32.to_be_bytes());
        ptr_over.extend_from_slice(&2u16.to_be_bytes());
        ptr_over.extend_from_slice(&[5, b'h', b'e', b'l', b'l', b'o', 0]);
        assert_eq!(Packet::parse(&ptr_over), Err(Error::Truncated));

        // Malicious TXT `rp` containing CRLF or whitespace must yield empty sanitized URI.
        let evil = Service {
            service: IPP.to_string(),
            host: "printer.local".to_string(),
            port: 631,
            txt: alloc::vec![("rp".to_string(), "ipp/print\r\nX-Evil: 1".to_string())],
            ..Default::default()
        };
        assert_eq!(evil.uri(), "");
    }

    #[test]
    fn mdns_enforces_local_network_only_ranges_and_rejects_public_or_cloud_ips() {
        // Range checks: RFC 1918 + 169.254/16 + fe80::/10 + fc00::/7 accepted.
        assert!(is_local_mdns_ipv4([10, 0, 0, 1]));
        assert!(is_local_mdns_ipv4([172, 16, 0, 1]));
        assert!(is_local_mdns_ipv4([172, 31, 255, 254]));
        assert!(is_local_mdns_ipv4([192, 168, 1, 50]));
        assert!(is_local_mdns_ipv4([169, 254, 42, 7]));
        assert!(is_local_mdns_ipv6([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(is_local_mdns_ipv6([0xfd, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));

        // Public, cloud, multicast, unspecified, and LAN-spoofed loopback rejected.
        assert!(!is_local_mdns_ipv4([8, 8, 8, 8]));
        assert!(!is_local_mdns_ipv4([172, 32, 0, 1]));
        assert!(!is_local_mdns_ipv4([93, 184, 216, 34]));
        assert!(!is_local_mdns_ipv4([127, 0, 0, 1]));
        assert!(!is_local_mdns_ipv4([224, 0, 0, 251]));
        assert!(!is_local_mdns_ipv6([0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(!is_local_mdns_ipv6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
        assert!(is_local_mdns_host("printer.local"));
        assert!(!is_local_mdns_host("printer.attacker-cloud.example"));

        // Multicast ingest rejects public IPv4/IPv6, LAN-spoofed 127.0.0.1, and external SRV targets.
        let mut cache = DiscoveryCache::new();
        for bad_ip in [[8, 8, 8, 8], [93, 184, 216, 34], [127, 0, 0, 1]] {
            let pkt = Packet::parse(&advertise_service(
                10,
                IPP,
                "Cloud Spoof",
                "cloud.local",
                631,
                120,
                Some(bad_ip),
                None,
                &[("rp", "ipp/print")],
            )).unwrap();
            cache.ingest_packet(&pkt, 1_000);
            assert!(cache.printers(1_000).is_empty(), "multicast must reject {bad_ip:?}");
            assert!(cache.resolve_local_host("cloud.local", 1_000).is_none());
        }

        // Public IPv6 in multicast packet is rejected.
        let pub_v6 = Packet::parse(&advertise_service(
            11,
            IPP,
            "Cloud V6",
            "cloud6.local",
            631,
            120,
            None,
            Some([0x20, 0x01, 0x48, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x88, 0x88]),
            &[("rp", "ipp/print")],
        )).unwrap();
        cache.ingest_packet(&pub_v6, 1_000);
        assert!(cache.printers(1_000).is_empty());

        // Non-.local SRV host is rejected even with a private IP.
        let ext_srv = Packet::parse(&advertise_service(
            12,
            IPP,
            "External SRV",
            "evil.cloud.example",
            631,
            120,
            Some([192, 168, 1, 99]),
            None,
            &[("rp", "ipp/print")],
        )).unwrap();
        cache.ingest_packet(&ext_srv, 1_000);
        assert!(cache.printers(1_000).is_empty());

        // Link-local 169.254.0.0/16 and fe80::/10 succeed on multicast.
        let ll_pkt = Packet::parse(&advertise_service(
            13,
            IPP,
            "LinkLocal Printer",
            "ll.local",
            631,
            120,
            Some([169, 254, 12, 34]),
            Some([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x42]),
            &[("rp", "ipp/print")],
        )).unwrap();
        cache.ingest_packet(&ll_pkt, 2_000);
        assert_eq!(cache.printers(2_000).len(), 1);
        assert_eq!(cache.printers(2_000)[0].service.uri(), "ipp://169.254.12.34:631/ipp/print");

        // Even with peer_is_loopback = true, public IPs remain rejected while 127.0.0.1 is allowed.
        let pub_from_lb = Packet::parse(&advertise_service(
            14,
            IPP,
            "Public From Loopback",
            "publb.local",
            631,
            120,
            Some([1, 1, 1, 1]),
            None,
            &[("rp", "ipp/print")],
        )).unwrap();
        cache.ingest_packet_from_peer(&pub_from_lb, 2_000, true);
        assert_eq!(cache.printers(2_000).len(), 1);
        assert!(cache.resolve_local_host("publb.local", 2_000).is_none());

        // Manually crafted public-IP Service also refuses to construct a URI.
        let manual_pub = Service {
            service: IPP.to_string(),
            host: "printer.local".to_string(),
            port: 631,
            v4: alloc::vec![[8, 8, 8, 8]],
            ..Default::default()
        };
        assert_eq!(manual_pub.uri(), "");
    }
}
