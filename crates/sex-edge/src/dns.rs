// SPDX-License-Identifier: GPL-3.0-only
//! `sexdns` — RFC 1035 DNS Server, Split-Horizon Tailnet Zones, Domain-Trie Ad-Blocker,
//! CNAME Cloaking Guard, TTL-Aware LRU Cache, DoH/DoT Framing & Live Telemetry Ring.
//!
//! Replaces `AdGuardHome` (~494 MiB on `narwal`, ~143 MiB on `zima`) inside `sex-edge`
//! in pure `#![no_std]` + `alloc` Rust (`#![forbid(unsafe_code)]`), reusing
//! `crates/sex-shields` for ABP/uBlock/hosts filter list compatibility.

use crate::acme::AcmeEngine;
use crate::util::{base64url_decode, base64url_encode, normalize_domain};
use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use sex_shields::{Engine as ShieldsEngine, Kind as ShieldsKind, Request as ShieldsRequest};

/// RFC 8484 DNS-over-HTTPS MIME type.
pub const DOH_CONTENT_TYPE: &str = "application/dns-message";

/// Maximum DNS compression pointer jumps allowed while decoding a name.
const MAX_POINTER_JUMPS: usize = 16;

/// Errors produced while parsing, encoding, or framing DNS messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnsError {
    Truncated,
    InvalidLabel,
    PointerLoop,
    NameTooLong,
    InvalidRData,
    InvalidBase64,
    FrameTooLarge,
    EmptyQuestion,
}

/// DNS Response Code (RFC 1035 §4.1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Rcode {
    NoError = 0,
    FormErr = 1,
    ServFail = 2,
    NxDomain = 3,
    NotImp = 4,
    Refused = 5,
}

impl Rcode {
    pub fn from_u8(v: u8) -> Self {
        match v & 0x0f {
            0 => Self::NoError,
            1 => Self::FormErr,
            2 => Self::ServFail,
            3 => Self::NxDomain,
            4 => Self::NotImp,
            _ => Self::Refused,
        }
    }
}

/// DNS Resource Record Type (RFC 1035, RFC 3596, RFC 2782, RFC 9460).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordType {
    A,
    Cname,
    Ptr,
    Mx,
    Txt,
    Aaaa,
    Srv,
    Svcb,
    Https,
    Any,
    Other(u16),
}

impl RecordType {
    pub fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::A,
            5 => Self::Cname,
            12 => Self::Ptr,
            15 => Self::Mx,
            16 => Self::Txt,
            28 => Self::Aaaa,
            33 => Self::Srv,
            64 => Self::Svcb,
            65 => Self::Https,
            255 => Self::Any,
            other => Self::Other(other),
        }
    }

    pub fn to_u16(self) -> u16 {
        match self {
            Self::A => 1,
            Self::Cname => 5,
            Self::Ptr => 12,
            Self::Mx => 15,
            Self::Txt => 16,
            Self::Aaaa => 28,
            Self::Srv => 33,
            Self::Svcb => 64,
            Self::Https => 65,
            Self::Any => 255,
            Self::Other(v) => v,
        }
    }
}

/// DNS Record Class (RFC 1035 §3.2.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordClass {
    In,
    Ch,
    Any,
    Other(u16),
}

impl RecordClass {
    pub fn from_u16(v: u16) -> Self {
        match v {
            1 => Self::In,
            3 => Self::Ch,
            255 => Self::Any,
            other => Self::Other(other),
        }
    }

    pub fn to_u16(self) -> u16 {
        match self {
            Self::In => 1,
            Self::Ch => 3,
            Self::Any => 255,
            Self::Other(v) => v,
        }
    }
}

/// DNS message header (12 bytes on the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DnsHeader {
    pub id: u16,
    /// `false` = query, `true` = response.
    pub qr: bool,
    pub opcode: u8,
    pub aa: bool,
    pub tc: bool,
    pub rd: bool,
    pub ra: bool,
    pub rcode: Rcode,
}

impl DnsHeader {
    pub fn query(id: u16) -> Self {
        Self {
            id,
            qr: false,
            opcode: 0,
            aa: false,
            tc: false,
            rd: true,
            ra: false,
            rcode: Rcode::NoError,
        }
    }

    pub fn response_for(q: &DnsHeader, aa: bool, rcode: Rcode) -> Self {
        Self {
            id: q.id,
            qr: true,
            opcode: q.opcode,
            aa,
            tc: false,
            rd: q.rd,
            ra: true,
            rcode,
        }
    }
}

/// DNS Question section entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnsQuestion {
    pub name: String,
    pub qtype: RecordType,
    pub qclass: RecordClass,
}

/// Typed DNS Resource Record payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RData {
    A([u8; 4]),
    Aaaa([u8; 16]),
    Cname(String),
    Ptr(String),
    /// One or more character-strings (each <= 255 bytes on the wire).
    Txt(Vec<Vec<u8>>),
    Mx {
        preference: u16,
        exchange: String,
    },
    Srv {
        priority: u16,
        weight: u16,
        port: u16,
        target: String,
    },
    /// Covers both `SVCB` (64) and `HTTPS` (65) per RFC 9460.
    Svcb {
        priority: u16,
        target: String,
        params: Vec<(u16, Vec<u8>)>,
    },
    Raw(Vec<u8>),
}

impl RData {
    pub fn txt_from_str(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Self::Txt(vec![Vec::new()]);
        }
        let chunks = bytes.chunks(255).map(|c| c.to_vec()).collect();
        Self::Txt(chunks)
    }

    pub fn txt_as_string(&self) -> Option<String> {
        match self {
            Self::Txt(chunks) => {
                let mut joined = Vec::new();
                for c in chunks {
                    joined.extend_from_slice(c);
                }
                String::from_utf8(joined).ok()
            }
            _ => None,
        }
    }
}

/// DNS Resource Record (answer / authority / additional).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnsRecord {
    pub name: String,
    pub rtype: RecordType,
    pub rclass: RecordClass,
    pub ttl: u32,
    pub rdata: RData,
}

/// Complete RFC 1035 DNS message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnsMessage {
    pub header: DnsHeader,
    pub questions: Vec<DnsQuestion>,
    pub answers: Vec<DnsRecord>,
    pub authorities: Vec<DnsRecord>,
    pub additionals: Vec<DnsRecord>,
}

impl DnsMessage {
    pub fn new_query(id: u16, name: impl Into<String>, qtype: RecordType) -> Self {
        Self {
            header: DnsHeader::query(id),
            questions: vec![DnsQuestion {
                name: normalize_domain(&name.into()),
                qtype,
                qclass: RecordClass::In,
            }],
            answers: Vec::new(),
            authorities: Vec::new(),
            additionals: Vec::new(),
        }
    }

    /// Decodes a wire-format RFC 1035 DNS packet.
    pub fn decode(packet: &[u8]) -> Result<Self, DnsError> {
        if packet.len() < 12 {
            return Err(DnsError::Truncated);
        }
        let id = u16::from_be_bytes([packet[0], packet[1]]);
        let flags = u16::from_be_bytes([packet[2], packet[3]]);
        let qdcount = u16::from_be_bytes([packet[4], packet[5]]) as usize;
        let ancount = u16::from_be_bytes([packet[6], packet[7]]) as usize;
        let nscount = u16::from_be_bytes([packet[8], packet[9]]) as usize;
        let arcount = u16::from_be_bytes([packet[10], packet[11]]) as usize;

        let header = DnsHeader {
            id,
            qr: (flags & 0x8000) != 0,
            opcode: ((flags >> 11) & 0x0f) as u8,
            aa: (flags & 0x0400) != 0,
            tc: (flags & 0x0200) != 0,
            rd: (flags & 0x0100) != 0,
            ra: (flags & 0x0080) != 0,
            rcode: Rcode::from_u8((flags & 0x000f) as u8),
        };

        let mut offset = 12usize;
        let mut questions = Vec::with_capacity(qdcount.min(32));
        for _ in 0..qdcount {
            let (name, next) = decode_name(packet, offset)?;
            offset = next;
            if offset + 4 > packet.len() {
                return Err(DnsError::Truncated);
            }
            let qtype = RecordType::from_u16(u16::from_be_bytes([packet[offset], packet[offset + 1]]));
            let qclass =
                RecordClass::from_u16(u16::from_be_bytes([packet[offset + 2], packet[offset + 3]]));
            offset += 4;
            questions.push(DnsQuestion {
                name,
                qtype,
                qclass,
            });
        }

        let answers = decode_records(packet, &mut offset, ancount)?;
        let authorities = decode_records(packet, &mut offset, nscount)?;
        let additionals = decode_records(packet, &mut offset, arcount)?;

        Ok(Self {
            header,
            questions,
            answers,
            authorities,
            additionals,
        })
    }

    /// Encodes this DNS message into wire format.
    pub fn encode(&self) -> Result<Vec<u8>, DnsError> {
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(&self.header.id.to_be_bytes());

        let mut flags: u16 = 0;
        if self.header.qr {
            flags |= 0x8000;
        }
        flags |= ((self.header.opcode as u16) & 0x0f) << 11;
        if self.header.aa {
            flags |= 0x0400;
        }
        if self.header.tc {
            flags |= 0x0200;
        }
        if self.header.rd {
            flags |= 0x0100;
        }
        if self.header.ra {
            flags |= 0x0080;
        }
        flags |= (self.header.rcode as u16) & 0x000f;

        out.extend_from_slice(&flags.to_be_bytes());
        out.extend_from_slice(&(self.questions.len() as u16).to_be_bytes());
        out.extend_from_slice(&(self.answers.len() as u16).to_be_bytes());
        out.extend_from_slice(&(self.authorities.len() as u16).to_be_bytes());
        out.extend_from_slice(&(self.additionals.len() as u16).to_be_bytes());

        for q in &self.questions {
            encode_name(&q.name, &mut out)?;
            out.extend_from_slice(&q.qtype.to_u16().to_be_bytes());
            out.extend_from_slice(&q.qclass.to_u16().to_be_bytes());
        }
        for r in &self.answers {
            encode_record(r, &mut out)?;
        }
        for r in &self.authorities {
            encode_record(r, &mut out)?;
        }
        for r in &self.additionals {
            encode_record(r, &mut out)?;
        }
        Ok(out)
    }
}

fn decode_name(packet: &[u8], start: usize) -> Result<(String, usize), DnsError> {
    let mut labels: Vec<String> = Vec::new();
    let mut pos = start;
    let mut jumped = false;
    let mut after_first_jump = start;
    let mut jumps = 0usize;
    let mut total_len = 0usize;

    loop {
        if pos >= packet.len() {
            return Err(DnsError::Truncated);
        }
        let len = packet[pos];
        if len == 0 {
            if !jumped {
                after_first_jump = pos + 1;
            }
            break;
        }
        match len & 0xc0 {
            0xc0 => {
                if pos + 1 >= packet.len() {
                    return Err(DnsError::Truncated);
                }
                jumps += 1;
                if jumps > MAX_POINTER_JUMPS {
                    return Err(DnsError::PointerLoop);
                }
                let ptr = (((len & 0x3f) as usize) << 8) | (packet[pos + 1] as usize);
                if ptr >= packet.len() {
                    return Err(DnsError::InvalidLabel);
                }
                if !jumped {
                    after_first_jump = pos + 2;
                    jumped = true;
                }
                pos = ptr;
            }
            0x00 => {
                let l = len as usize;
                if l > 63 || pos + 1 + l > packet.len() {
                    return Err(DnsError::InvalidLabel);
                }
                total_len += l + 1;
                if total_len > 255 {
                    return Err(DnsError::NameTooLong);
                }
                let label_bytes = &packet[pos + 1..pos + 1 + l];
                let label = core::str::from_utf8(label_bytes)
                    .map_err(|_| DnsError::InvalidLabel)?
                    .to_ascii_lowercase();
                labels.push(label);
                pos += 1 + l;
            }
            _ => return Err(DnsError::InvalidLabel),
        }
    }

    Ok((labels.join("."), after_first_jump))
}

fn encode_name(name: &str, out: &mut Vec<u8>) -> Result<(), DnsError> {
    let clean = name.trim().trim_end_matches('.');
    if clean.is_empty() {
        out.push(0);
        return Ok(());
    }
    let mut total = 1usize; // root zero byte
    for label in clean.split('.') {
        let bytes = label.as_bytes();
        if bytes.is_empty() || bytes.len() > 63 {
            return Err(DnsError::InvalidLabel);
        }
        total += 1 + bytes.len();
        if total > 255 {
            return Err(DnsError::NameTooLong);
        }
        out.push(bytes.len() as u8);
        out.extend_from_slice(bytes);
    }
    out.push(0);
    Ok(())
}

fn decode_records(packet: &[u8], offset: &mut usize, count: usize) -> Result<Vec<DnsRecord>, DnsError> {
    let mut records = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let (name, next) = decode_name(packet, *offset)?;
        *offset = next;
        if *offset + 10 > packet.len() {
            return Err(DnsError::Truncated);
        }
        let rtype = RecordType::from_u16(u16::from_be_bytes([packet[*offset], packet[*offset + 1]]));
        let rclass =
            RecordClass::from_u16(u16::from_be_bytes([packet[*offset + 2], packet[*offset + 3]]));
        let ttl = u32::from_be_bytes([
            packet[*offset + 4],
            packet[*offset + 5],
            packet[*offset + 6],
            packet[*offset + 7],
        ]);
        let rdlen = u16::from_be_bytes([packet[*offset + 8], packet[*offset + 9]]) as usize;
        *offset += 10;
        if *offset + rdlen > packet.len() {
            return Err(DnsError::Truncated);
        }
        let rdata_start = *offset;
        let rdata_end = rdata_start + rdlen;
        let rdata = decode_rdata(packet, rtype, rdata_start, rdata_end)?;
        *offset = rdata_end;
        records.push(DnsRecord {
            name,
            rtype,
            rclass,
            ttl,
            rdata,
        });
    }
    Ok(records)
}

fn decode_rdata(
    packet: &[u8],
    rtype: RecordType,
    start: usize,
    end: usize,
) -> Result<RData, DnsError> {
    let slice = &packet[start..end];
    match rtype {
        RecordType::A => {
            if slice.len() != 4 {
                return Err(DnsError::InvalidRData);
            }
            Ok(RData::A([slice[0], slice[1], slice[2], slice[3]]))
        }
        RecordType::Aaaa => {
            if slice.len() != 16 {
                return Err(DnsError::InvalidRData);
            }
            let mut ip = [0u8; 16];
            ip.copy_from_slice(slice);
            Ok(RData::Aaaa(ip))
        }
        RecordType::Cname => {
            let (target, _) = decode_name(packet, start)?;
            Ok(RData::Cname(target))
        }
        RecordType::Ptr => {
            let (target, _) = decode_name(packet, start)?;
            Ok(RData::Ptr(target))
        }
        RecordType::Txt => {
            let mut chunks = Vec::new();
            let mut i = 0;
            while i < slice.len() {
                let l = slice[i] as usize;
                i += 1;
                if i + l > slice.len() {
                    return Err(DnsError::InvalidRData);
                }
                chunks.push(slice[i..i + l].to_vec());
                i += l;
            }
            Ok(RData::Txt(chunks))
        }
        RecordType::Mx => {
            if slice.len() < 3 {
                return Err(DnsError::InvalidRData);
            }
            let preference = u16::from_be_bytes([slice[0], slice[1]]);
            let (exchange, _) = decode_name(packet, start + 2)?;
            Ok(RData::Mx {
                preference,
                exchange,
            })
        }
        RecordType::Srv => {
            if slice.len() < 7 {
                return Err(DnsError::InvalidRData);
            }
            let priority = u16::from_be_bytes([slice[0], slice[1]]);
            let weight = u16::from_be_bytes([slice[2], slice[3]]);
            let port = u16::from_be_bytes([slice[4], slice[5]]);
            let (target, _) = decode_name(packet, start + 6)?;
            Ok(RData::Srv {
                priority,
                weight,
                port,
                target,
            })
        }
        RecordType::Svcb | RecordType::Https => {
            if slice.len() < 3 {
                return Err(DnsError::InvalidRData);
            }
            let priority = u16::from_be_bytes([slice[0], slice[1]]);
            let (target, mut pos) = decode_name(packet, start + 2)?;
            if pos > end {
                return Err(DnsError::InvalidRData);
            }
            let mut params = Vec::new();
            while pos < end {
                if pos + 4 > end {
                    return Err(DnsError::InvalidRData);
                }
                let key = u16::from_be_bytes([packet[pos], packet[pos + 1]]);
                let vlen = u16::from_be_bytes([packet[pos + 2], packet[pos + 3]]) as usize;
                pos += 4;
                if pos + vlen > end {
                    return Err(DnsError::InvalidRData);
                }
                params.push((key, packet[pos..pos + vlen].to_vec()));
                pos += vlen;
            }
            Ok(RData::Svcb {
                priority,
                target,
                params,
            })
        }
        _ => Ok(RData::Raw(slice.to_vec())),
    }
}

fn encode_record(rec: &DnsRecord, out: &mut Vec<u8>) -> Result<(), DnsError> {
    encode_name(&rec.name, out)?;
    out.extend_from_slice(&rec.rtype.to_u16().to_be_bytes());
    out.extend_from_slice(&rec.rclass.to_u16().to_be_bytes());
    out.extend_from_slice(&rec.ttl.to_be_bytes());

    let mut rdata = Vec::new();
    match &rec.rdata {
        RData::A(ip) => rdata.extend_from_slice(ip),
        RData::Aaaa(ip) => rdata.extend_from_slice(ip),
        RData::Cname(target) | RData::Ptr(target) => encode_name(target, &mut rdata)?,
        RData::Txt(chunks) => {
            for chunk in chunks {
                if chunk.is_empty() {
                    rdata.push(0);
                } else {
                    for part in chunk.chunks(255) {
                        rdata.push(part.len() as u8);
                        rdata.extend_from_slice(part);
                    }
                }
            }
        }
        RData::Mx {
            preference,
            exchange,
        } => {
            rdata.extend_from_slice(&preference.to_be_bytes());
            encode_name(exchange, &mut rdata)?;
        }
        RData::Srv {
            priority,
            weight,
            port,
            target,
        } => {
            rdata.extend_from_slice(&priority.to_be_bytes());
            rdata.extend_from_slice(&weight.to_be_bytes());
            rdata.extend_from_slice(&port.to_be_bytes());
            encode_name(target, &mut rdata)?;
        }
        RData::Svcb {
            priority,
            target,
            params,
        } => {
            rdata.extend_from_slice(&priority.to_be_bytes());
            encode_name(target, &mut rdata)?;
            for (k, v) in params {
                rdata.extend_from_slice(&k.to_be_bytes());
                rdata.extend_from_slice(&(v.len() as u16).to_be_bytes());
                rdata.extend_from_slice(v);
            }
        }
        RData::Raw(bytes) => rdata.extend_from_slice(bytes),
    }

    if rdata.len() > u16::MAX as usize {
        return Err(DnsError::FrameTooLarge);
    }
    out.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    out.extend_from_slice(&rdata);
    Ok(())
}

// ============================================================================
// DoT (RFC 7858) & DoH (RFC 8484) Wire Framing Helpers
// ============================================================================

/// Frames a DNS wire message with RFC 7858 / TCP 2-byte big-endian length prefix.
pub fn encode_dot_frame(dns_wire: &[u8]) -> Result<Vec<u8>, DnsError> {
    if dns_wire.len() > u16::MAX as usize {
        return Err(DnsError::FrameTooLarge);
    }
    let mut out = Vec::with_capacity(2 + dns_wire.len());
    out.extend_from_slice(&(dns_wire.len() as u16).to_be_bytes());
    out.extend_from_slice(dns_wire);
    Ok(out)
}

/// Extracts one RFC 7858 / TCP length-prefixed DNS message from `stream_buf`.
/// Returns `Ok(Some((payload_slice, total_consumed_bytes)))` or `Ok(None)` if incomplete.
pub fn decode_dot_frame(stream_buf: &[u8]) -> Result<Option<(&[u8], usize)>, DnsError> {
    if stream_buf.len() < 2 {
        return Ok(None);
    }
    let len = u16::from_be_bytes([stream_buf[0], stream_buf[1]]) as usize;
    if stream_buf.len() < 2 + len {
        return Ok(None);
    }
    Ok(Some((&stream_buf[2..2 + len], 2 + len)))
}

/// Encodes a DNS wire packet into the RFC 8484 GET `?dns=<base64url>` query value.
pub fn encode_doh_get_param(dns_wire: &[u8]) -> String {
    base64url_encode(dns_wire)
}

/// Decodes an RFC 8484 GET `?dns=<base64url>` parameter into raw DNS wire bytes.
pub fn decode_doh_get_param(param: &str) -> Result<Vec<u8>, DnsError> {
    base64url_decode(param).ok_or(DnsError::InvalidBase64)
}

// ============================================================================
// Compact Reversed-Label Domain Trie + Allowlist + Shields Integration
// ============================================================================

#[derive(Clone, Debug, Default)]
struct TrieNode {
    terminal: bool,
    children: BTreeMap<String, TrieNode>,
}

/// Fast reversed-label domain suffix trie (`com -> doubleclick -> ads`).
/// `matches("sub.ads.doubleclick.com")` returns `true` if `doubleclick.com` is inserted.
#[derive(Clone, Debug, Default)]
pub struct DomainTrie {
    root: TrieNode,
    count: usize,
}

impl DomainTrie {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, domain: &str) {
        let norm = normalize_domain(domain);
        if norm.is_empty() {
            return;
        }
        let mut cur = &mut self.root;
        for label in norm.rsplit('.') {
            cur = cur.children.entry(label.to_string()).or_default();
        }
        if !cur.terminal {
            cur.terminal = true;
            self.count += 1;
        }
    }

    /// Returns `true` if `domain` or any parent suffix of `domain` is in the trie.
    pub fn matches(&self, domain: &str) -> bool {
        let norm = normalize_domain(domain);
        if norm.is_empty() {
            return false;
        }
        let mut cur = &self.root;
        for label in norm.rsplit('.') {
            let Some(next) = cur.children.get(label) else {
                return false;
            };
            cur = next;
            if cur.terminal {
                return true;
            }
        }
        cur.terminal
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Result of evaluating a domain (or CNAME chain) against the blocklist & allowlist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockVerdict {
    Allow,
    Allowlisted,
    Blocked { matched: String, via_cname: bool },
}

/// Combined domain-trie + allowlist + `sex_shields` ad/tracker blocker.
pub struct DnsBlocker {
    block_trie: DomainTrie,
    allow_trie: DomainTrie,
    shields: ShieldsEngine,
}

impl Default for DnsBlocker {
    fn default() -> Self {
        Self::new()
    }
}

impl DnsBlocker {
    pub fn new() -> Self {
        Self {
            block_trie: DomainTrie::new(),
            allow_trie: DomainTrie::new(),
            shields: ShieldsEngine::new(),
        }
    }

    pub fn block_domain(&mut self, domain: &str) {
        self.block_trie.insert(domain);
    }

    pub fn allow_domain(&mut self, domain: &str) {
        self.allow_trie.insert(domain);
    }

    /// Loads an Adblock Plus / uBlock / hosts-file blocklist into `sex-shields`.
    pub fn load_filter_list(&mut self, list_text: &str) {
        self.shields.add_list(list_text);
    }

    /// Checks a single domain name. Allowlist always wins over blocklist.
    pub fn check_domain(&self, domain: &str) -> BlockVerdict {
        let norm = normalize_domain(domain);
        if self.allow_trie.matches(&norm) {
            return BlockVerdict::Allowlisted;
        }
        if self.block_trie.matches(&norm) {
            return BlockVerdict::Blocked {
                matched: norm,
                via_cname: false,
            };
        }
        let synthetic_url = format!("https://{norm}/");
        let verdict = self.shields.check(&ShieldsRequest {
            url: &synthetic_url,
            page: "https://sexos.local/",
            kind: ShieldsKind::Other,
        });
        if verdict.blocked() {
            return BlockVerdict::Blocked {
                matched: norm,
                via_cname: false,
            };
        }
        BlockVerdict::Allow
    }

    /// Checks a queried domain AND all CNAME targets returned by an upstream resolver
    /// to defeat first-party CNAME cloaking trackers.
    pub fn check_with_cnames(&self, qname: &str, cnames: &[String]) -> BlockVerdict {
        let norm_q = normalize_domain(qname);
        if self.allow_trie.matches(&norm_q) {
            return BlockVerdict::Allowlisted;
        }
        if let BlockVerdict::Blocked { matched, .. } = self.check_domain(&norm_q) {
            return BlockVerdict::Blocked {
                matched,
                via_cname: false,
            };
        }
        for cname in cnames {
            if let BlockVerdict::Blocked { matched, .. } = self.check_domain(cname) {
                return BlockVerdict::Blocked {
                    matched,
                    via_cname: true,
                };
            }
        }
        BlockVerdict::Allow
    }

    pub fn blocked_domain_count(&self) -> usize {
        self.block_trie.len() + self.shields.counts().network
    }
}

// ============================================================================
// Split-Horizon Tailnet & Local LAN Zone Table
// ============================================================================

/// Network horizon of the client sending a DNS query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneScope {
    Tailnet,
    Lan,
    Public,
    All,
}

impl ZoneScope {
    fn matches(self, client_scope: ZoneScope) -> bool {
        self == ZoneScope::All || client_scope == ZoneScope::All || self == client_scope
    }
}

#[derive(Clone, Debug)]
struct ScopedRecord {
    scope: ZoneScope,
    record: DnsRecord,
}

/// Authoritative split-horizon zone table (`*.ts.net`, `*.narwallagram.com`, `*.lan`).
#[derive(Clone, Debug, Default)]
pub struct SplitHorizonZones {
    exact: BTreeMap<String, Vec<ScopedRecord>>,
    wildcards: Vec<(String, ScopedRecord)>,
}

impl SplitHorizonZones {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a local authoritative record for `scope`.
    /// Supports exact names (e.g. `zima.ts.net`) and wildcard names (e.g. `*.narwallagram.com`).
    pub fn add_record(&mut self, scope: ZoneScope, mut record: DnsRecord) {
        record.name = normalize_domain(&record.name);
        if record.name.starts_with("*.") {
            let suffix = record.name[1..].to_string(); // ".narwallagram.com"
            self.wildcards.push((suffix, ScopedRecord { scope, record }));
        } else {
            self.exact
                .entry(record.name.clone())
                .or_default()
                .push(ScopedRecord { scope, record });
        }
    }

    /// Convenience helper for adding an `A` record.
    pub fn add_a(&mut self, scope: ZoneScope, name: &str, ip: [u8; 4], ttl: u32) {
        self.add_record(
            scope,
            DnsRecord {
                name: name.to_string(),
                rtype: RecordType::A,
                rclass: RecordClass::In,
                ttl,
                rdata: RData::A(ip),
            },
        );
    }

    /// Convenience helper for adding an `AAAA` record.
    pub fn add_aaaa(&mut self, scope: ZoneScope, name: &str, ip: [u8; 16], ttl: u32) {
        self.add_record(
            scope,
            DnsRecord {
                name: name.to_string(),
                rtype: RecordType::Aaaa,
                rclass: RecordClass::In,
                ttl,
                rdata: RData::Aaaa(ip),
            },
        );
    }

    /// Looks up matching records for `(qname, qtype)` visible to `client_scope`.
    /// Exact records take precedence over wildcard records.
    pub fn lookup(&self, qname: &str, qtype: RecordType, client_scope: ZoneScope) -> Vec<DnsRecord> {
        let norm = normalize_domain(qname);
        let mut out = Vec::new();
        if let Some(entries) = self.exact.get(&norm) {
            for entry in entries {
                if entry.scope.matches(client_scope)
                    && (qtype == RecordType::Any
                        || entry.record.rtype == qtype
                        || entry.record.rtype == RecordType::Cname)
                {
                    out.push(entry.record.clone());
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
        for (suffix, entry) in &self.wildcards {
            if norm.ends_with(suffix)
                && norm.len() > suffix.len()
                && entry.scope.matches(client_scope)
                && (qtype == RecordType::Any || entry.record.rtype == qtype)
            {
                let mut rec = entry.record.clone();
                rec.name = norm.clone();
                out.push(rec);
            }
        }
        out
    }
}

// ============================================================================
// TTL-Aware Bounded LRU Cache
// ============================================================================

#[derive(Clone, Debug)]
struct CacheEntry {
    records: Vec<DnsRecord>,
    inserted_at_secs: u64,
    ttl_secs: u32,
    last_used_seq: u64,
}

/// Bounded TTL-aware LRU cache for resolved DNS records.
#[derive(Clone, Debug)]
pub struct DnsCache {
    capacity: usize,
    seq: u64,
    entries: BTreeMap<(String, RecordType), CacheEntry>,
}

impl DnsCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            seq: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Inserts `records` for `(qname, qtype)` using the minimum non-zero TTL across records.
    pub fn insert(&mut self, qname: &str, qtype: RecordType, records: Vec<DnsRecord>, now_secs: u64) {
        let min_ttl = records.iter().map(|r| r.ttl).min().unwrap_or(0);
        if min_ttl == 0 || records.is_empty() {
            return;
        }
        let key = (normalize_domain(qname), qtype);
        if !self.entries.contains_key(&key) && self.entries.len() >= self.capacity {
            // Evict expired first, otherwise LRU.
            let expired_key = self
                .entries
                .iter()
                .find(|(_, e)| now_secs.saturating_sub(e.inserted_at_secs) >= e.ttl_secs as u64)
                .map(|(k, _)| k.clone());
            if let Some(ek) = expired_key {
                self.entries.remove(&ek);
            } else if let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&lru_key);
            }
        }
        self.seq = self.seq.saturating_add(1);
        self.entries.insert(
            key,
            CacheEntry {
                records,
                inserted_at_secs: now_secs,
                ttl_secs: min_ttl,
                last_used_seq: self.seq,
            },
        );
    }

    /// Looks up cached records at `now_secs`, adjusting each record's TTL to remaining seconds.
    /// Automatically purges expired entries.
    pub fn get(&mut self, qname: &str, qtype: RecordType, now_secs: u64) -> Option<Vec<DnsRecord>> {
        let key = (normalize_domain(qname), qtype);
        let expired = match self.entries.get(&key) {
            Some(e) => now_secs.saturating_sub(e.inserted_at_secs) >= e.ttl_secs as u64,
            None => return None,
        };
        if expired {
            self.entries.remove(&key);
            return None;
        }
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let entry = self.entries.get_mut(&key)?;
        entry.last_used_seq = seq;
        let elapsed = now_secs.saturating_sub(entry.inserted_at_secs) as u32;
        let mut adjusted = entry.records.clone();
        for rec in &mut adjusted {
            rec.ttl = rec.ttl.saturating_sub(elapsed).max(1);
        }
        Some(adjusted)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ============================================================================
// Live Query Telemetry Ring
// ============================================================================

/// One recorded DNS query event in the telemetry ring buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryEvent {
    pub timestamp_ms: u64,
    pub domain: String,
    pub qtype: RecordType,
    pub blocked: bool,
    pub cached: bool,
    pub local_zone: bool,
    pub latency_us: u64,
}

/// Bounded ring buffer tracking live DNS query metrics (blocked %, top domains, latency).
#[derive(Clone, Debug)]
pub struct DnsTelemetry {
    capacity: usize,
    ring: VecDeque<QueryEvent>,
    total_queries: u64,
    blocked_queries: u64,
    cached_queries: u64,
    local_zone_queries: u64,
    total_latency_us: u64,
    domain_counts: BTreeMap<String, u64>,
    blocked_domain_counts: BTreeMap<String, u64>,
}

impl DnsTelemetry {
    pub fn new(ring_capacity: usize) -> Self {
        Self {
            capacity: ring_capacity.max(1),
            ring: VecDeque::with_capacity(ring_capacity.max(1)),
            total_queries: 0,
            blocked_queries: 0,
            cached_queries: 0,
            local_zone_queries: 0,
            total_latency_us: 0,
            domain_counts: BTreeMap::new(),
            blocked_domain_counts: BTreeMap::new(),
        }
    }

    pub fn record(&mut self, event: QueryEvent) {
        self.total_queries = self.total_queries.saturating_add(1);
        if event.blocked {
            self.blocked_queries = self.blocked_queries.saturating_add(1);
            *self
                .blocked_domain_counts
                .entry(event.domain.clone())
                .or_insert(0) += 1;
        }
        if event.cached {
            self.cached_queries = self.cached_queries.saturating_add(1);
        }
        if event.local_zone {
            self.local_zone_queries = self.local_zone_queries.saturating_add(1);
        }
        self.total_latency_us = self.total_latency_us.saturating_add(event.latency_us);
        *self.domain_counts.entry(event.domain.clone()).or_insert(0) += 1;

        if self.ring.len() == self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(event);
    }

    pub fn total_queries(&self) -> u64 {
        self.total_queries
    }

    pub fn blocked_queries(&self) -> u64 {
        self.blocked_queries
    }

    pub fn cached_queries(&self) -> u64 {
        self.cached_queries
    }

    /// Blocked ratio in integer permille (`0..=1000`, e.g., `250` == `25.0%`).
    pub fn blocked_permille(&self) -> u32 {
        if self.total_queries == 0 {
            return 0;
        }
        ((self.blocked_queries.saturating_mul(1000)) / self.total_queries) as u32
    }

    pub fn avg_latency_us(&self) -> u64 {
        if self.total_queries == 0 {
            return 0;
        }
        self.total_latency_us / self.total_queries
    }

    pub fn top_domains(&self, limit: usize) -> Vec<(String, u64)> {
        top_n(&self.domain_counts, limit)
    }

    pub fn top_blocked_domains(&self, limit: usize) -> Vec<(String, u64)> {
        top_n(&self.blocked_domain_counts, limit)
    }

    pub fn recent_events(&self) -> &VecDeque<QueryEvent> {
        &self.ring
    }
}

fn top_n(map: &BTreeMap<String, u64>, limit: usize) -> Vec<(String, u64)> {
    let mut items: Vec<(String, u64)> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(limit);
    items
}

// ============================================================================
// Unified DnsEngine (`sexdns`)
// ============================================================================

/// How `sexdns` answers a blocked domain query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockAction {
    /// Return `0.0.0.0` (A) / `::` (AAAA) with `NOERROR` (AdGuardHome default).
    NullIp,
    /// Return `NXDOMAIN`.
    NxDomain,
}

/// Outcome of processing a wire DNS query in [`DnsEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DnsOutcome {
    /// Answered locally (ACME DNS-01, split-horizon zone, blocklist, or cache hit).
    Respond {
        wire: Vec<u8>,
        blocked: bool,
        cached: bool,
        local_zone: bool,
    },
    /// Cache miss & not local/blocked: caller should forward to upstream resolver
    /// and pass the upstream reply back through [`DnsEngine::ingest_upstream_response`].
    ForwardUpstream {
        qname: String,
        qtype: RecordType,
        query_id: u16,
    },
}

/// Unified `sexdns` engine combining RFC 1035 codec, split-horizon zones, blocklist,
/// CNAME cloaking check, TTL cache, ACME DNS-01 hook, and telemetry ring.
pub struct DnsEngine {
    pub zones: SplitHorizonZones,
    pub blocker: DnsBlocker,
    pub cache: DnsCache,
    pub telemetry: DnsTelemetry,
    pub block_action: BlockAction,
}

impl DnsEngine {
    pub fn new(cache_capacity: usize, telemetry_capacity: usize) -> Self {
        Self {
            zones: SplitHorizonZones::new(),
            blocker: DnsBlocker::new(),
            cache: DnsCache::new(cache_capacity),
            telemetry: DnsTelemetry::new(telemetry_capacity),
            block_action: BlockAction::NullIp,
        }
    }

    /// Processes a raw wire DNS query from a client in `scope` at `now_ms`.
    pub fn handle_query(
        &mut self,
        wire: &[u8],
        scope: ZoneScope,
        acme: Option<&AcmeEngine>,
        now_ms: u64,
    ) -> Result<DnsOutcome, DnsError> {
        let req = DnsMessage::decode(wire)?;
        let Some(q) = req.questions.first() else {
            return Err(DnsError::EmptyQuestion);
        };
        let qname = normalize_domain(&q.name);
        let qtype = q.qtype;
        let now_secs = now_ms / 1000;

        // 1. Direct ACME DNS-01 `_acme-challenge.*` TXT hook.
        if let Some(acme_engine) = acme {
            if matches!(qtype, RecordType::Txt | RecordType::Any) {
                let txts = acme_engine.dns01_txt_records(&qname);
                if !txts.is_empty() {
                    let answers: Vec<DnsRecord> = txts
                        .iter()
                        .map(|val| DnsRecord {
                            name: qname.clone(),
                            rtype: RecordType::Txt,
                            rclass: RecordClass::In,
                            ttl: 60,
                            rdata: RData::txt_from_str(val),
                        })
                        .collect();
                    let resp = DnsMessage {
                        header: DnsHeader::response_for(&req.header, true, Rcode::NoError),
                        questions: req.questions.clone(),
                        answers,
                        authorities: Vec::new(),
                        additionals: Vec::new(),
                    };
                    let out = resp.encode()?;
                    self.telemetry.record(QueryEvent {
                        timestamp_ms: now_ms,
                        domain: qname,
                        qtype,
                        blocked: false,
                        cached: false,
                        local_zone: true,
                        latency_us: 15,
                    });
                    return Ok(DnsOutcome::Respond {
                        wire: out,
                        blocked: false,
                        cached: false,
                        local_zone: true,
                    });
                }
            }
        }

        // 2. Split-horizon Tailnet / LAN / Public authoritative zone table.
        let local_records = self.zones.lookup(&qname, qtype, scope);
        if !local_records.is_empty() {
            let resp = DnsMessage {
                header: DnsHeader::response_for(&req.header, true, Rcode::NoError),
                questions: req.questions.clone(),
                answers: local_records,
                authorities: Vec::new(),
                additionals: Vec::new(),
            };
            let out = resp.encode()?;
            self.telemetry.record(QueryEvent {
                timestamp_ms: now_ms,
                domain: qname,
                qtype,
                blocked: false,
                cached: false,
                local_zone: true,
                latency_us: 20,
            });
            return Ok(DnsOutcome::Respond {
                wire: out,
                blocked: false,
                cached: false,
                local_zone: true,
            });
        }

        // 3. Domain-trie + allowlist + shields ad/tracker blocklist check.
        if let BlockVerdict::Blocked { .. } = self.blocker.check_domain(&qname) {
            let resp = self.build_blocked_response(&req, &qname, qtype);
            let out = resp.encode()?;
            self.telemetry.record(QueryEvent {
                timestamp_ms: now_ms,
                domain: qname,
                qtype,
                blocked: true,
                cached: false,
                local_zone: false,
                latency_us: 10,
            });
            return Ok(DnsOutcome::Respond {
                wire: out,
                blocked: true,
                cached: false,
                local_zone: false,
            });
        }

        // 4. TTL-aware LRU cache lookup.
        if let Some(cached_answers) = self.cache.get(&qname, qtype, now_secs) {
            let resp = DnsMessage {
                header: DnsHeader::response_for(&req.header, false, Rcode::NoError),
                questions: req.questions.clone(),
                answers: cached_answers,
                authorities: Vec::new(),
                additionals: Vec::new(),
            };
            let out = resp.encode()?;
            self.telemetry.record(QueryEvent {
                timestamp_ms: now_ms,
                domain: qname,
                qtype,
                blocked: false,
                cached: true,
                local_zone: false,
                latency_us: 12,
            });
            return Ok(DnsOutcome::Respond {
                wire: out,
                blocked: false,
                cached: true,
                local_zone: false,
            });
        }

        // 5. Miss -> forward upstream.
        Ok(DnsOutcome::ForwardUpstream {
            qname,
            qtype,
            query_id: req.header.id,
        })
    }

    /// Inspects an upstream DNS wire response for CNAME cloaking, caches clean answers,
    /// records telemetry, and returns the final wire response to deliver to the client.
    pub fn ingest_upstream_response(
        &mut self,
        upstream_wire: &[u8],
        now_ms: u64,
        latency_us: u64,
    ) -> Result<(Vec<u8>, bool), DnsError> {
        let resp = DnsMessage::decode(upstream_wire)?;
        let Some(q) = resp.questions.first() else {
            return Err(DnsError::EmptyQuestion);
        };
        let qname = normalize_domain(&q.name);
        let qtype = q.qtype;
        let now_secs = now_ms / 1000;

        let cnames: Vec<String> = resp
            .answers
            .iter()
            .filter_map(|r| match &r.rdata {
                RData::Cname(target) => Some(target.clone()),
                _ => None,
            })
            .collect();

        if let BlockVerdict::Blocked { .. } = self.blocker.check_with_cnames(&qname, &cnames) {
            let blocked_msg = self.build_blocked_response(&resp, &qname, qtype);
            let out = blocked_msg.encode()?;
            self.telemetry.record(QueryEvent {
                timestamp_ms: now_ms,
                domain: qname,
                qtype,
                blocked: true,
                cached: false,
                local_zone: false,
                latency_us,
            });
            return Ok((out, true));
        }

        if resp.header.rcode == Rcode::NoError && !resp.answers.is_empty() {
            self.cache
                .insert(&qname, qtype, resp.answers.clone(), now_secs);
        }

        self.telemetry.record(QueryEvent {
            timestamp_ms: now_ms,
            domain: qname,
            qtype,
            blocked: false,
            cached: false,
            local_zone: false,
            latency_us,
        });
        Ok((upstream_wire.to_vec(), false))
    }

    fn build_blocked_response(&self, req: &DnsMessage, qname: &str, qtype: RecordType) -> DnsMessage {
        match self.block_action {
            BlockAction::NxDomain => DnsMessage {
                header: DnsHeader::response_for(&req.header, true, Rcode::NxDomain),
                questions: req.questions.clone(),
                answers: Vec::new(),
                authorities: Vec::new(),
                additionals: Vec::new(),
            },
            BlockAction::NullIp => {
                let mut answers = Vec::new();
                match qtype {
                    RecordType::A => answers.push(DnsRecord {
                        name: qname.to_string(),
                        rtype: RecordType::A,
                        rclass: RecordClass::In,
                        ttl: 60,
                        rdata: RData::A([0, 0, 0, 0]),
                    }),
                    RecordType::Aaaa => answers.push(DnsRecord {
                        name: qname.to_string(),
                        rtype: RecordType::Aaaa,
                        rclass: RecordClass::In,
                        ttl: 60,
                        rdata: RData::Aaaa([0; 16]),
                    }),
                    _ => {}
                }
                DnsMessage {
                    header: DnsHeader::response_for(&req.header, true, Rcode::NoError),
                    questions: req.questions.clone(),
                    answers,
                    authorities: Vec::new(),
                    additionals: Vec::new(),
                }
            }
        }
    }
}
