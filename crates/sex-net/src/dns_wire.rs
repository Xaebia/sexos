// SPDX-License-Identifier: GPL-3.0-only
//! Narrow, allocation-free DNS A codec for the canonical `probe.sexos.test`.
//! This module carries protocol data only. It grants no endpoint or app authority.
//! Supported replies bind one case-insensitive canonical A/IN question, at most
//! 32 answer records and 16 combined authority/additional records. Bounded
//! registered-boundary backward compression and up to four CNAME links are
//! supported. Extra sections accept IN A/CNAME/NS/SOA/AAAA with known RDATA
//! structure and skip EDNS0 OPT (type 41) records; they never supply the selected address.
//! UDP source/destination endpoint binding belongs to the private transport job.

pub const MAX_BYTES: usize = 512;
pub const TCP_MAX_BYTES: usize = 4096;
/// Big sites answer with an alias and many addresses (a CNAME and 9 A records
/// for www.youtube-nocookie.com); a 512-byte reply holds at most about 30.
pub const MAX_ANSWERS: usize = 32;
pub const QUERY_BYTES: usize = 12+sex_net_config::DNS_QUESTION.len();
const NAME: &[u8] = sex_net_config::DNS_NAME;
const QUESTION: &[u8] = sex_net_config::DNS_QUESTION;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer { pub address: [u8; 4], pub ttl: u32 }
/// An answer of either kind: an IPv4 address fills the first four bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found { pub kind: u16, pub address: [u8; 16], pub ttl: u32 }
pub const A: u16 = 1;
pub const AAAA: u16 = 28;
pub const OPT: u16 = 41;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidId,
    Oversized,
    Truncated,
    Malformed,
    Unsupported,
    Rcode(u8),
    NoAnswer,
}

/// Emit one standard recursive A/IN question. Bytes beyond the returned length
/// remain outside the datagram. A rejected zero ID leaves the buffer unchanged.
pub fn query(id: u16, out: &mut [u8; MAX_BYTES]) -> Result<usize, Error> {
    if id == 0 { return Err(Error::InvalidId); }
    out[..2].copy_from_slice(&id.to_be_bytes());
    out[2..12].copy_from_slice(&[1, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    out[12..QUERY_BYTES].copy_from_slice(QUESTION);
    Ok(QUERY_BYTES)
}

/// 256-byte ASCII DNS label lookup table: 0 = invalid (including all bytes >= 0x7F and C0/C1),
/// non-zero = lowercased valid label byte (`[a-z0-9_-]`).
const DNS_LABEL_LOWER: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = b'0';
    while i <= b'9' { t[i as usize] = i; i += 1; }
    let mut i = b'a';
    while i <= b'z' { t[i as usize] = i; i += 1; }
    let mut i = b'A';
    while i <= b'Z' { t[i as usize] = i + 32; i += 1; }
    t[b'-' as usize] = b'-';
    t[b'_' as usize] = b'_';
    t
};

/// `host` as DNS labels, ending in the root label. None if it isn't a usable name.
pub fn encode_name(host: &[u8], out: &mut [u8; MAX_NAME]) -> Option<usize> {
    if host.is_empty() || host.len() > 253 { return None; }
    let mut label_start = 0usize;
    let mut label_len = 0usize;
    for &b in host {
        if b == b'.' {
            if label_len == 0 || label_len > 63 { return None; }
            out[label_start] = label_len as u8;
            label_start += 1 + label_len;
            label_len = 0;
        } else {
            let lower = DNS_LABEL_LOWER[b as usize];
            if lower == 0 || label_len >= 63 { return None; }
            label_len += 1;
            out[label_start + label_len] = lower;
        }
    }
    if label_len == 0 { return None; }
    out[label_start] = label_len as u8;
    let root = label_start + 1 + label_len;
    out[root] = 0;
    Some(root + 1)
}
/// The same question as `query`, for any name already in wire form.
pub fn query_name(id: u16, name: &[u8], out: &mut [u8; MAX_BYTES]) -> Result<usize, Error> { query_type(id, name, A, out) }
/// A question of `kind` (`A` or `AAAA`) for a name in wire form.
pub fn query_type(id: u16, name: &[u8], kind: u16, out: &mut [u8; MAX_BYTES]) -> Result<usize, Error> {
    if id == 0 { return Err(Error::InvalidId); }
    if kind != A && kind != AAAA { return Err(Error::Unsupported); }
    let length = 12 + name.len() + 4;
    if length > MAX_BYTES { return Err(Error::Oversized); }
    out[..2].copy_from_slice(&id.to_be_bytes());
    out[2..12].copy_from_slice(&[1, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    out[12..12 + name.len()].copy_from_slice(name);
    out[length - 4..length - 2].copy_from_slice(&kind.to_be_bytes());
    out[length - 2..length].copy_from_slice(&[0, 1]);
    Ok(length)
}

fn take<'a>(bytes: &'a [u8], cursor: &mut usize, length: usize) -> Result<&'a [u8], Error> {
    let end = cursor.checked_add(length).ok_or(Error::Malformed)?;
    let data = bytes.get(*cursor..end).ok_or(Error::Truncated)?;
    *cursor = end;
    Ok(data)
}
fn u16_at(bytes: &[u8], offset: usize) -> Result<u16, Error> {
    let mut cursor = offset;
    let data = take(bytes, &mut cursor, 2)?;
    Ok(u16::from_be_bytes([data[0], data[1]]))
}
// RFC1035 §§3.3.1/4.1.4: names and CNAME RDATA use label sequences and
// compression. RFC2181 §§5/8/10: RRset TTL minimum, high-bit TTL→zero and
// exclusive CNAME ownership. https://www.rfc-editor.org/rfc/rfc1035.html
// https://www.rfc-editor.org/rfc/rfc2181.html
const MAX_EXTRA: usize = 16;
const MAX_RECORDS: usize = MAX_ANSWERS + MAX_EXTRA;
const MAX_NAME: usize = 255;
const MAX_HOPS: usize = 16;
const MAX_CHAIN: usize = 8;
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy)]
struct Name { bytes: [u8; MAX_NAME], length: usize, hash: u64, canon: u16 }
impl Name {
    fn new() -> Self { Self { bytes: [0; MAX_NAME], length: 0, hash: FNV_BASIS, canon: 0 } }
    #[inline]
    fn same(&self, other: &Self) -> bool {
        self.length == other.length
            && self.hash == other.hash
            && self.bytes[..self.length] == other.bytes[..other.length]
    }
}
struct Boundaries<const WORDS: usize>([u64; WORDS]);
impl<const WORDS: usize> Boundaries<WORDS> {
    #[inline]
    fn new() -> Self { Self([0u64; WORDS]) }
    #[inline]
    fn has(&self, offset: usize) -> bool {
        let word = offset >> 6;
        word < WORDS && (self.0[word] & (1u64 << (offset & 63))) != 0
    }
    #[inline]
    fn insert(&mut self, offset: usize) {
        let word = offset >> 6;
        if word < WORDS { self.0[word] |= 1u64 << (offset & 63); }
    }
}
/// Decode into one reused scratch. Only boundaries of *completed* prior names
/// are registered; field bytes, label payload and the current name are excluded.
/// Each physical pointer is backward, each name has ≤16 jumps and ≤255 expanded
/// wire bytes. The loop has a separate 255+16 step cap, independent of input.
fn name<const W: usize>(bytes: &[u8], start: usize, known: &mut Boundaries<W>, register: bool, out: &mut Name) -> Result<usize, Error> {
    out.length = 0;
    let mut h = FNV_BASIS;
    let mut cursor = start;
    let mut end = None;
    let mut hops = 0;
    let mut canon = start as u16;
    let mut seen_label = false;
    for _ in 0..MAX_NAME + MAX_HOPS {
        let tag = *bytes.get(cursor).ok_or(Error::Truncated)?;
        match tag & 0xC0 {
            0xC0 => {
                let target = (u16_at(bytes, cursor)? & 0x3FFF) as usize;
                if target >= cursor || !known.has(target) { return Err(Error::Unsupported); }
                hops += 1;
                if hops > MAX_HOPS { return Err(Error::Unsupported); }
                if end.is_none() { end = Some(cursor + 2); }
                cursor = target;
                if !seen_label { canon = target as u16; }
            },
            0 => {
                if !seen_label { canon = cursor as u16; seen_label = true; }
                let length = tag as usize;
                let expanded = out.length.checked_add(1 + length).ok_or(Error::Malformed)?;
                if expanded > MAX_NAME { return Err(Error::Malformed); }
                let mut next = cursor + 1;
                let label = take(bytes, &mut next, length)?;
                out.bytes[out.length] = tag;
                h = (h ^ tag as u64).wrapping_mul(FNV_PRIME);
                for (target, &source) in out.bytes[out.length + 1..expanded].iter_mut().zip(label) {
                    let lc = source.to_ascii_lowercase();
                    *target = lc;
                    h = (h ^ lc as u64).wrapping_mul(FNV_PRIME);
                }
                out.length = expanded;
                cursor = next;
                if length == 0 {
                    out.hash = h;
                    out.canon = canon;
                    let end = end.unwrap_or(cursor);
                    if register {
                        let mut physical = start;
                        while physical < end {
                            known.insert(physical);
                            let length = bytes[physical];
                            if length == 0 || length & 0xC0 == 0xC0 { break; }
                            physical += 1 + length as usize;
                        }
                    }
                    return Ok(end);
                }
            },
            _ => return Err(Error::Malformed),
        }
    }
    Err(Error::Malformed)
}
#[derive(Clone, Copy)]
struct Record {
    owner: u16,
    owner_canon: u16,
    owner_len: u16,
    owner_hash: u64,
    data: u16,
    data_canon: u16,
    data_len: u16,
    data_hash: u64,
    kind: u16,
    ttl: u32,
}
impl Record {
    const EMPTY: Self = Self {
        owner: 0, owner_canon: 0, owner_len: 0, owner_hash: 0,
        data: 0, data_canon: 0, data_len: 0, data_hash: 0,
        kind: 0, ttl: 0,
    };
}
fn ttl(bytes: &[u8]) -> u32 {
    let value = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if value & 0x8000_0000 != 0 { 0 } else { value }
}
/// `wanted` is the question's type: an AAAA question takes AAAA answers.
fn read_record<const W: usize>(bytes: &[u8], cursor: &mut usize, known: &mut Boundaries<W>, answer: bool, wanted: u16, scratch: &mut Name) -> Result<Record, Error> {
    let owner = *cursor;
    *cursor = name(bytes, owner, known, true, scratch)?;
    let owner_canon = scratch.canon;
    let owner_len = scratch.length as u16;
    let owner_hash = scratch.hash;
    let fields = take(bytes, cursor, 10)?;
    let kind = u16::from_be_bytes([fields[0], fields[1]]);
    // RFC 6891 §6.1.2: EDNS0 OPT encodes UDP payload size in CLASS and extended RCODE/flags in TTL.
    if kind != OPT && fields[2..4] != [0, 1] { return Err(Error::Unsupported); }
    let length = u16::from_be_bytes([fields[8], fields[9]]) as usize;
    let data = *cursor;
    let end = data.checked_add(length).ok_or(Error::Malformed)?;
    if kind == 1 && length != 4 || kind == 28 && (!answer || wanted == AAAA) && length != 16 { return Err(Error::Malformed); }
    if end > bytes.len() { return Err(Error::Truncated); }
    let mut data_canon = 0u16;
    let mut data_len = 0u16;
    let mut data_hash = 0u64;
    match kind {
        1 => if length != 4 { return Err(Error::Malformed); },
        5 | 2 if kind == 5 || !answer => {
            if name(bytes, data, known, true, scratch)? != end { return Err(Error::Malformed); }
            if kind == 5 {
                data_canon = scratch.canon;
                data_len = scratch.length as u16;
                data_hash = scratch.hash;
            }
        },
        6 if !answer => { // SOA: two domain names and five 32-bit integers.
            let next = name(bytes, data, known, true, scratch)?;
            let next = name(bytes, next, known, true, scratch)?;
            if next.checked_add(20) != Some(end) { return Err(Error::Malformed); }
        },
        28 if !answer || wanted == AAAA => if length != 16 { return Err(Error::Malformed); },
        OPT if !answer => {},
        _ => return Err(Error::Unsupported),
    }
    *cursor = end;
    Ok(Record {
        owner: owner as u16,
        owner_canon,
        owner_len,
        owner_hash,
        data: data as u16,
        data_canon,
        data_len,
        data_hash,
        kind,
        ttl: if kind == OPT { 0 } else { ttl(&fields[4..8]) },
    })
}
/// Check aliases across all accepted sections, including unrelated names. Each
/// pair involving a CNAME is checked; duplicate CNAMEs may agree but cannot
/// conflict or own any other supported data (RFC2181§10). Precomputed hashes
/// and canonical compression offsets skip non-matching pairs in O(1), while
/// every potential match is verified byte-for-byte with `name()`.
fn validate_aliases<const W: usize>(
    bytes: &[u8],
    records: &[Record],
    cnames: &[u8],
    known: &mut Boundaries<W>,
    left: &mut Name,
    right: &mut Name,
) -> Result<(), Error> {
    if cnames.is_empty() {
        return Ok(());
    }
    for &ci in cnames {
        let a_idx = ci as usize;
        let a = &records[a_idx];
        // 0 = empty, 1 = a.owner in `left`, 2 = a.data in `left`
        let mut left_state = 0u8;
        for (b_idx, b) in records.iter().enumerate() {
            if b_idx == a_idx { continue; }
            // Visit CNAME-vs-CNAME pairs once (a_idx < b_idx).
            if b.kind == 5 && b_idx < a_idx { continue; }
            if a.owner_hash != b.owner_hash || a.owner_len != b.owner_len { continue; }
            let same_owner = if a.owner_canon == b.owner_canon {
                true
            } else {
                if left_state != 1 {
                    name(bytes, a.owner as usize, known, false, left)?;
                    left_state = 1;
                }
                name(bytes, b.owner as usize, known, false, right)?;
                left.same(right)
            };
            if !same_owner { continue; }
            if b.kind != 5 { return Err(Error::Malformed); }
            // Both are CNAMEs with the same owner: targets must agree.
            if a.data_canon == b.data_canon { continue; }
            if a.data_hash != b.data_hash || a.data_len != b.data_len {
                return Err(Error::Malformed);
            }
            if left_state != 2 {
                name(bytes, a.data as usize, known, false, left)?;
                left_state = 2;
            }
            name(bytes, b.data as usize, known, false, right)?;
            if !left.same(right) { return Err(Error::Malformed); }
        }
    }
    for &ci in cnames {
        let record = &records[ci as usize];
        let mut cur_hash = record.owner_hash;
        let mut cur_len = record.owner_len;
        let mut cur_canon = record.owner_canon;
        let mut left_loaded = false;
        let mut visited = [(0u16, 0u16, 0u16, 0u64); MAX_CHAIN + 1];
        visited[0] = (record.owner, record.owner_canon, record.owner_len, record.owner_hash);
        for depth in 0..=MAX_CHAIN {
            let mut target: Option<&Record> = None;
            for &cj in cnames {
                let candidate = &records[cj as usize];
                if candidate.owner_hash != cur_hash || candidate.owner_len != cur_len { continue; }
                let matched = if candidate.owner_canon == cur_canon {
                    true
                } else {
                    if !left_loaded {
                        name(bytes, visited[depth].0 as usize, known, false, left)?;
                        left_loaded = true;
                    }
                    name(bytes, candidate.owner as usize, known, false, right)?;
                    left.same(right)
                };
                if matched {
                    target = Some(candidate);
                    break;
                }
            }
            let Some(cand) = target else { break; };
            if depth == MAX_CHAIN { return Err(Error::Unsupported); }
            cur_hash = cand.data_hash;
            cur_len = cand.data_len;
            cur_canon = cand.data_canon;
            left_loaded = false;
            for &(prev_off, prev_canon, prev_len, prev_hash) in &visited[..=depth] {
                if prev_hash != cur_hash || prev_len != cur_len { continue; }
                if prev_canon == cur_canon { return Err(Error::Malformed); }
                if !left_loaded {
                    name(bytes, cand.data as usize, known, false, left)?;
                    left_loaded = true;
                }
                name(bytes, prev_off as usize, known, false, right)?;
                if left.same(right) { return Err(Error::Malformed); }
            }
            visited[depth + 1] = (cand.data, cur_canon, cur_len, cur_hash);
        }
    }
    Ok(())
}

/// Parse endpoint-bound data. Wrong ID or a well-formed unrelated question gives
/// None. A positive answer requires full validation of all sections and extent.
/// Only the exact question's answer-section CNAME chain can select an A RRset;
/// authority/additional data never supplies its address or extends authority.
pub fn parse(expected_id: u16, response: &[u8]) -> Result<Option<Answer>, Error> { parse_name(expected_id, NAME, response) }
/// The same strict parse, for the name a `query_name` asked about.
pub fn parse_name(expected_id: u16, wanted: &[u8], response: &[u8]) -> Result<Option<Answer>, Error> {
    Ok(parse_type(expected_id, wanted, A, response)?.map(|f| Answer { address: [f.address[0], f.address[1], f.address[2], f.address[3]], ttl: f.ttl }))
}
/// True when the DNS header carries the `TC` (truncation) flag (`flags & 0x0200 != 0`).
pub fn has_tc_flag(response: &[u8]) -> bool {
    response.len() >= 12 && (u16::from_be_bytes([response[2], response[3]]) & 0x0200) != 0
}
/// The same strict parse for a `query_type` question of `kind`: its answer's address.
pub fn parse_type(expected_id: u16, wanted: &[u8], kind: u16, response: &[u8]) -> Result<Option<Found>, Error> {
    parse_type_limit::<{ MAX_BYTES / 64 }>(expected_id, wanted, kind, response, MAX_BYTES)
}
/// Strict parse for TCP/DoT/DoH DNS messages up to [`TCP_MAX_BYTES`] (4096 bytes).
pub fn parse_type_tcp(expected_id: u16, wanted: &[u8], kind: u16, response: &[u8]) -> Result<Option<Found>, Error> {
    parse_type_limit::<{ TCP_MAX_BYTES / 64 }>(expected_id, wanted, kind, response, TCP_MAX_BYTES)
}
fn parse_type_limit<const W: usize>(expected_id: u16, wanted: &[u8], kind: u16, response: &[u8], max_bytes: usize) -> Result<Option<Found>, Error> {
    if kind != A && kind != AAAA { return Err(Error::Unsupported); }
    if expected_id == 0 { return Err(Error::InvalidId); }
    if response.len() > max_bytes { return Err(Error::Oversized); }
    if response.len() < 12 { return Err(Error::Truncated); }
    let id = u16_at(response, 0)?;
    if id == 0 { return Err(Error::InvalidId); }
    if id != expected_id { return Ok(None); }
    if u16_at(response, 4)? != 1 { return Err(Error::Malformed); }
    let mut known = Boundaries::<W>::new();
    let mut current = Name::new();
    let mut scratch = Name::new();
    let mut cursor = name(response, 12, &mut known, true, &mut current)?;
    let q_hash = current.hash;
    let q_len = current.length as u16;
    let q_canon = current.canon;
    let question_tail = take(response, &mut cursor, 4)?;
    if !current.bytes[..current.length].eq_ignore_ascii_case(wanted) || question_tail[..2] != kind.to_be_bytes() || question_tail[2..] != [0, 1] { return Ok(None); }
    let flags = u16_at(response, 2)?;
    if flags & 0x8000 == 0 { return Err(Error::Malformed); }
    if flags & 0x7840 != 0 { return Err(Error::Unsupported); }
    if flags & 0x0200 != 0 { return Err(Error::Truncated); }
    if flags & 0x000F != 0 { return Err(Error::Rcode((flags & 15) as u8)); }
    let answers = u16_at(response, 6)? as usize;
    let authority = u16_at(response, 8)? as usize;
    let additional = u16_at(response, 10)? as usize;
    if answers > MAX_ANSWERS || authority + additional > MAX_EXTRA { return Err(Error::Unsupported); }
    let count = answers + authority + additional;
    let mut records = [Record::EMPTY; MAX_RECORDS];
    let mut cnames = [0u8; MAX_RECORDS];
    let mut cname_count = 0usize;
    for (index, record) in records[..count].iter_mut().enumerate() {
        let rec = read_record(response, &mut cursor, &mut known, index < answers, kind, &mut scratch)?;
        if rec.kind == 5 {
            cnames[cname_count] = index as u8;
            cname_count += 1;
        }
        *record = rec;
    }
    if cursor != response.len() { return Err(Error::Malformed); }
    let mut cur_loaded = true;
    if cname_count > 0 {
        validate_aliases(response, &records[..count], &cnames[..cname_count], &mut known, &mut current, &mut scratch)?;
        cur_loaded = false;
    }
    let mut cur_off = 12usize;
    let mut cur_hash = q_hash;
    let mut cur_len = q_len;
    let mut cur_canon = q_canon;
    let mut minimum = u32::MAX;
    let n = if kind == A { 4 } else { 16 };
    for depth in 0..=MAX_CHAIN {
        let mut address = None;
        let mut alias: Option<&Record> = None;
        for record in &records[..answers] {
            if record.owner_hash != cur_hash || record.owner_len != cur_len { continue; }
            let matched = if record.owner_canon == cur_canon {
                true
            } else {
                if !cur_loaded {
                    name(response, cur_off, &mut known, false, &mut current)?;
                    cur_loaded = true;
                }
                name(response, record.owner as usize, &mut known, false, &mut scratch)?;
                current.same(&scratch)
            };
            if !matched { continue; }
            minimum = minimum.min(record.ttl);
            if record.kind == kind && address.is_none() {
                let mut a = [0u8; 16];
                let d = record.data as usize;
                a[..n].copy_from_slice(&response[d..d + n]);
                address = Some(a);
            } else if record.kind == 5 {
                alias = Some(record);
            }
        }
        if let Some(address) = address { return Ok(Some(Found { kind, address, ttl: minimum })); }
        let Some(alias_rec) = alias else { return Err(Error::NoAnswer); };
        if depth == MAX_CHAIN { return Err(Error::Unsupported); }
        cur_off = alias_rec.data as usize;
        cur_hash = alias_rec.data_hash;
        cur_len = alias_rec.data_len;
        cur_canon = alias_rec.data_canon;
        cur_loaded = false;
    }
    Err(Error::NoAnswer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;
    const ID: u16 = 0x7942;
    const ADDRESS: [u8; 4] = [10, 0, 2, 2];
    fn response() -> Vec<u8> {
        let mut bytes = [0; MAX_BYTES]; let length = query(ID, &mut bytes).unwrap();
        let mut packet = bytes[..length].to_vec(); packet[2] = 0x81; packet[3] = 0x80; packet
    }
    fn append_a(packet: &mut Vec<u8>, compressed: bool, address: [u8; 4], ttl: u32) {
        let count = u16::from_be_bytes([packet[6], packet[7]]) + 1;
        packet[6..8].copy_from_slice(&count.to_be_bytes());
        packet.extend_from_slice(if compressed { &[0xC0, 0x0C] } else { NAME });
        packet.extend_from_slice(&[0, 1, 0, 1]); packet.extend_from_slice(&ttl.to_be_bytes());
        packet.extend_from_slice(&[0, 4]); packet.extend_from_slice(&address);
    }
    fn valid(compressed: bool) -> Vec<u8> {
        let mut packet = response(); append_a(&mut packet, compressed, ADDRESS, 60); packet
    }
    #[test] fn actual_query_bytes_and_nonzero_id() {
        let mut out = [0xA5; MAX_BYTES];
        assert_eq!(query(0, &mut out), Err(Error::InvalidId)); assert_eq!(out, [0xA5; MAX_BYTES]);
        assert_eq!(query(ID, &mut out), Ok(34));
        assert_eq!(&out[..34], b"\x79\x42\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x05probe\x05sexos\x04test\x00\x00\x01\x00\x01");
        assert!(out[34..].iter().all(|b| *b == 0xA5));
    }
    #[test] fn literal_and_exact_c00c_answers() {
        for compressed in [false, true] {
            assert_eq!(parse(ID, &valid(compressed)), Ok(Some(Answer { address: ADDRESS, ttl: 60 })));
        }
    }
    #[test] fn multiple_answers_return_first_after_complete_validation() {
        let mut packet = valid(false);
        for n in 1..8 { append_a(&mut packet, true, [192, 0, 2, n], u32::MAX); }
        assert_eq!(parse(ID, &packet), Ok(Some(Answer { address: ADDRESS, ttl: 0 })));
    }
    #[test] fn wrong_id_name_type_or_class_are_unrelated() {
        let mut packet = valid(true); assert_eq!(parse(ID+1, &packet), Ok(None));
        packet[13] = b'X'; assert_eq!(parse(ID, &packet), Ok(None));
        let mut packet = valid(true); packet[31] = 28; assert_eq!(parse(ID, &packet), Ok(None));
        let mut packet = valid(true); packet[33] = 3; assert_eq!(parse(ID, &packet), Ok(None));
    }
    #[test] fn every_truncation_cut_rejected_for_literal_and_compressed_answers() {
        for compressed in [false, true] {
            let packet = valid(compressed);
            for cut in 0..packet.len() { assert!(parse(ID, &packet[..cut]).is_err(), "cut={cut} compressed={compressed}"); }
        }
    }
    #[test] fn malformed_lengths_and_label_kinds_rejected() {
        let mut packet = valid(true); packet[12] = 63; assert_eq!(parse(ID, &packet), Err(Error::Truncated));
        for length in [0x40, 0x80] {
            let mut packet = valid(true); packet[12] = length; assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        }
        for length in [0, 3, 5, 255] {
            let mut packet = valid(true); packet[45] = length; assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        }
    }
    #[test] fn flags_rcode_and_reserved_opcode_rejected() {
        let mut packet = valid(true); packet[2] |= 2; assert_eq!(parse(ID, &packet), Err(Error::Truncated));
        for rcode in 1..16 {
            let mut packet = valid(true); packet[3] |= rcode; assert_eq!(parse(ID, &packet), Err(Error::Rcode(rcode)));
        }
        let mut packet = valid(true); packet[2] &= 0x7F; assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        let mut packet = valid(true); packet[2] |= 8; assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
        let mut packet = valid(true); packet[3] |= 0x40; assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
    }
    #[test] fn invalid_boundaries_loops_and_malformed_cname_rejected() {
        for pointer in [[0xC0, 0x22], [0xC0, 0], [0xC0, 0xFF], [0xFF, 0xFF]] {
            let mut packet = valid(true); packet[34..36].copy_from_slice(&pointer);
            assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
        }
        let mut packet = valid(true); packet[12] = 0xC0; packet[13] = 12;
        assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
        let mut packet = valid(true); packet[37] = 5; assert!(parse(ID, &packet).is_err());
        let mut packet = valid(false); packet[35] = b'X'; assert_eq!(parse(ID, &packet), Err(Error::NoAnswer));
    }
    #[test] fn counts_oversize_and_trailing_data_rejected() {
        for qd in [0, 2, 255] {
            let mut packet = valid(true); packet[5] = qd; assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        }
        let mut packet = valid(true); packet[7] = 33; assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
        for field in [9, 11] {
            let mut packet = valid(true); packet[field] = 17; assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
        }
        let mut packet = valid(true); packet.resize(513, 0); assert_eq!(parse(ID, &packet), Err(Error::Oversized));
        let mut packet = valid(true); packet.push(0); assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        assert_eq!(parse(ID, &response()), Err(Error::NoAnswer));
    }
    #[test] fn malformed_later_answer_never_returns_partial_success() {
        let mut packet = valid(true); append_a(&mut packet, true, [192, 0, 2, 1], 0);
        packet[61] = 3; assert_eq!(parse(ID, &packet), Err(Error::Malformed));
        let mut packet = valid(true); append_a(&mut packet, true, [192, 0, 2, 1], 0);
        packet[53] = 5; assert!(parse(ID, &packet).is_err());
        let mut packet = valid(true); append_a(&mut packet, true, [192, 0, 2, 1], 0); packet.pop();
        assert_eq!(parse(ID, &packet), Err(Error::Truncated));
    }
    #[test] fn zero_expected_or_response_id_rejected() {
        assert_eq!(parse(0, &valid(true)), Err(Error::InvalidId));
        let mut packet = valid(true); packet[..2].fill(0); assert_eq!(parse(ID, &packet), Err(Error::InvalidId));
    }
    fn wire(text: &str) -> Vec<u8> {
        let mut name = Vec::new();
        for label in text.split('.') { name.push(label.len() as u8); name.extend_from_slice(label.as_bytes()); }
        name.push(0); name
    }
    fn pointer(offset: usize) -> [u8; 2] { (0xC000 | offset as u16).to_be_bytes() }
    fn rr(packet: &mut Vec<u8>, section: usize, owner: &[u8], kind: u16, data: &[u8], ttl: u32) -> (usize, usize) {
        let field = 6 + section * 2;
        let count = u16::from_be_bytes([packet[field], packet[field+1]]) + 1;
        packet[field..field+2].copy_from_slice(&count.to_be_bytes());
        let start = packet.len(); packet.extend_from_slice(owner);
        packet.extend_from_slice(&kind.to_be_bytes()); packet.extend_from_slice(&1u16.to_be_bytes());
        packet.extend_from_slice(&ttl.to_be_bytes()); packet.extend_from_slice(&(data.len() as u16).to_be_bytes());
        let data_start = packet.len(); packet.extend_from_slice(data); (start, data_start)
    }
    fn chain(links: usize) -> Vec<u8> {
        let mut packet = response(); let mut owner = NAME.to_vec();
        for n in 0..links {
            let target = wire(&std::format!("alias{n}.sexos.test"));
            rr(&mut packet, 0, &owner, 5, &target, 50-n as u32); owner = target;
        }
        rr(&mut packet, 0, &owner, 1, &ADDRESS, 60); packet
    }
    #[test] fn alias_with_many_addresses_like_big_sites() {
        // www.youtube-nocookie.com answers with a CNAME and nine A records.
        let mut packet = response();
        let target = wire("youtube-ui.l.google.com");
        let (_, data) = rr(&mut packet, 0, &pointer(12), 5, &target, 300);
        for n in 0..9u8 { rr(&mut packet, 0, &pointer(data), 1, &[142, 250, 185, n], 60 + n as u32); }
        assert_eq!(parse(ID, &packet), Ok(Some(Answer { address: [142, 250, 185, 0], ttl: 60 })));
    }
    #[test] fn casefold_question_owner_and_alias_target_without_changing_wire_query() {
        let mut packet = response();
        for byte in &mut packet[12..30] { *byte = byte.to_ascii_uppercase(); }
        let alias = wire("Alias.SEXos.Test");
        rr(&mut packet, 0, &wire("PROBE.sexos.TEST"), 5, &alias, 40);
        rr(&mut packet, 0, &wire("ALIAS.sexos.test"), 1, &ADDRESS, 30);
        assert_eq!(parse(ID, &packet), Ok(Some(Answer { address: ADDRESS, ttl: 30 })));
    }
    #[test] fn cname_chain_record_permutations_and_final_rrset_ttl_minimum() {
        for order in [[0,1,2,3],[3,2,1,0],[2,0,3,1],[1,3,0,2],[0,3,2,1],[2,1,0,3]] {
            let mut packet = response();
            for index in order {
                match index {
                    0 => { rr(&mut packet,0,NAME,5,&wire("a.sexos.test"),40); },
                    1 => { rr(&mut packet,0,&wire("a.sexos.test"),5,&wire("b.sexos.test"),30); },
                    2 => { rr(&mut packet,0,&wire("b.sexos.test"),1,&ADDRESS,50); },
                    _ => { rr(&mut packet,0,&wire("b.sexos.test"),1,&[192,0,2,9],20); },
                }
            }
            let address = if order.iter().position(|n| *n==2) < order.iter().position(|n| *n==3) { ADDRESS } else { [192,0,2,9] };
            assert_eq!(parse(ID,&packet),Ok(Some(Answer { address,ttl:20 })),"{order:?}");
        }
    }
    #[test] fn registered_label_suffix_and_prior_pointer_boundaries_are_supported() {
        let mut packet = response(); let mut target = b"\x05alias".to_vec(); target.extend_from_slice(&pointer(18));
        let (_, target_offset) = rr(&mut packet,0,&pointer(12),5,&target,25);
        let (owner_offset,_) = rr(&mut packet,0,&pointer(target_offset),1,&ADDRESS,40);
        rr(&mut packet,0,&pointer(owner_offset),1,&[192,0,2,1],15);
        assert_eq!(parse(ID,&packet),Ok(Some(Answer { address:ADDRESS,ttl:15 })));
    }
    #[test] fn compression_hop_limit_accepts16_and_rejects17_with_registered_boundaries() {
        for extras in [4,5] {
            let mut packet=response();let mut target=12;
            for _ in 0..8 {target=rr(&mut packet,0,&pointer(target),1,&ADDRESS,60).0;}
            for _ in 0..extras {let start=packet.len();let (owner,data)=rr(&mut packet,1,&pointer(target),2,&pointer(start),60);assert!(data>owner);target=data;}
            if extras==4 {assert_eq!(parse(ID,&packet),Ok(Some(Answer {address:ADDRESS,ttl:60})));}
            else {assert_eq!(parse(ID,&packet),Err(Error::Unsupported));}
        }
    }
    #[test] fn pointers_to_field_label_payload_self_forward_and_header_fail_closed() {
        for target in [0,4,13,31,34,35,36,40,46,255] {
            let mut packet=valid(true);packet[34..36].copy_from_slice(&pointer(target));
            assert!(parse(ID,&packet).is_err(),"target={target}");
        }
        let mut packet=valid(true);let data=46;
        rr(&mut packet,0,&pointer(data),1,&ADDRESS,60);
        assert_eq!(parse(ID,&packet),Err(Error::Unsupported));
    }
    #[test] fn expanded_name255_is_supported_but256_is_not() {
        for last in [61,62] {
            let mut target=Vec::new();
            for (length,byte) in [(63,b'a'),(63,b'b'),(63,b'c'),(last,b'd')] {target.push(length);target.extend(core::iter::repeat_n(byte,length as usize));}
            target.push(0);let mut packet=response();let (_,offset)=rr(&mut packet,0,&pointer(12),5,&target,20);
            rr(&mut packet,0,&pointer(offset),1,&ADDRESS,60);
            if last==61 {assert_eq!(target.len(),255);assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:20})));}
            else {assert_eq!(parse(ID,&packet),Err(Error::Malformed));}
        }
    }
    #[test] fn cname_eight_links_are_accepted_ninth_and_cycles_are_rejected() {
        assert_eq!(parse(ID,&chain(8)),Ok(Some(Answer{address:ADDRESS,ttl:43})));
        assert_eq!(parse(ID,&chain(9)),Err(Error::Unsupported));
        let mut packet=response();rr(&mut packet,0,NAME,5,&pointer(12),60);
        assert_eq!(parse(ID,&packet),Err(Error::Malformed));
        let mut packet=response();rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),60);rr(&mut packet,0,&wire("alias.sexos.test"),5,NAME,60);
        assert_eq!(parse(ID,&packet),Err(Error::Malformed));
    }
    #[test] fn cname_conflicts_and_a_coexistence_in_later_records_prevent_success() {
        for different in [false,true] {
            let mut packet=response();rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),60);
            if different {rr(&mut packet,0,NAME,5,&wire("evil.sexos.test"),60);}
            else {rr(&mut packet,0,NAME,1,&ADDRESS,60);}
            rr(&mut packet,0,&wire("alias.sexos.test"),1,&ADDRESS,60);
            assert_eq!(parse(ID,&packet),Err(Error::Malformed));
        }
        let mut packet=valid(true);rr(&mut packet,2,NAME,5,&wire("elsewhere.sexos.test"),60);
        assert_eq!(parse(ID,&packet),Err(Error::Malformed));
        let mut packet=response();rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),60);rr(&mut packet,2,NAME,28,&[0;16],60);
        assert_eq!(parse(ID,&packet),Err(Error::Malformed));
        let mut packet=response();rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),60);rr(&mut packet,0,NAME,5,&wire("ALIAS.SEXOS.TEST"),10);rr(&mut packet,0,&wire("alias.sexos.test"),1,&ADDRESS,40);
        assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:10})));
    }
    #[test] fn unrelated_and_additional_a_cannot_supply_or_reduce_selected_answer() {
        let mut packet=response();rr(&mut packet,0,&wire("evil.sexos.test"),1,&ADDRESS,1);
        assert_eq!(parse(ID,&packet),Err(Error::NoAnswer));
        rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),60);rr(&mut packet,2,&wire("alias.sexos.test"),1,&ADDRESS,1);
        assert_eq!(parse(ID,&packet),Err(Error::NoAnswer));
        let mut packet=valid(true);rr(&mut packet,0,&wire("evil.sexos.test"),1,&[192,0,2,1],0);rr(&mut packet,2,NAME,1,&[192,0,2,2],0);
        assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:60})));
    }
    #[test] fn ttl_highbit_zero_and_minimum_across_chain_and_answer_rrset() {
        for high in [0x8000_0000,u32::MAX] {
            let mut packet=valid(true);rr(&mut packet,0,NAME,1,&[192,0,2,9],high);
            assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:0})));
            let mut packet=response();rr(&mut packet,0,NAME,5,&wire("alias.sexos.test"),high);rr(&mut packet,0,&wire("alias.sexos.test"),1,&ADDRESS,60);
            assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:0})));
        }
    }
    #[test] fn bounded_auxiliary_ns_soa_aaaa_and_a_validate_without_becoming_answers() {
        let mut packet=valid(true);let ns=wire("ns.sexos.test");rr(&mut packet,1,&pointer(18),2,&ns,60);
        let mut soa=ns.clone();soa.extend_from_slice(&wire("hostmaster.sexos.test"));soa.extend_from_slice(&[0;20]);rr(&mut packet,1,&pointer(18),6,&soa,60);
        rr(&mut packet,2,&ns,28,&[0;16],60);rr(&mut packet,2,&ns,1,&[192,0,2,1],60);
        assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:60})));
        for cut in 0..packet.len() {assert!(parse(ID,&packet[..cut]).is_err(),"cut={cut}");}
        let mut unsupported=valid(true);rr(&mut unsupported,2,&[0],99,&[],0);
        assert_eq!(parse(ID,&unsupported),Err(Error::Unsupported));
    }
    #[test] fn edns0_opt_record_is_accepted_and_skipped() {
        let mut packet = valid(true);
        // Append EDNS0 OPT (type 41) in additional section with UDP payload size 4096 (0x1000) and option RDATA.
        packet[11] = 1; // ARCOUNT = 1
        packet.push(0); // root name
        packet.extend_from_slice(&41u16.to_be_bytes()); // TYPE = OPT
        packet.extend_from_slice(&4096u16.to_be_bytes()); // CLASS = UDP payload size
        packet.extend_from_slice(&0x0000_8000u32.to_be_bytes()); // extended RCODE/flags (DO bit)
        packet.extend_from_slice(&4u16.to_be_bytes()); // RDLEN = 4
        packet.extend_from_slice(&[0x00, 0x0a, 0x00, 0x00]); // opaque EDNS option
        assert_eq!(parse(ID, &packet), Ok(Some(Answer { address: ADDRESS, ttl: 60 })));
    }
    #[test] fn parse_type_tcp_accepts_large_responses_up_to_4096() {
        let mut packet = valid(true);
        for n in 1..=30u8 { append_a(&mut packet, true, [192, 0, 2, n], 120); }
        // Pad with an EDNS0 OPT record containing large opaque payload so total exceeds 512 bytes.
        packet[11] = 1;
        packet.push(0);
        packet.extend_from_slice(&41u16.to_be_bytes());
        packet.extend_from_slice(&4096u16.to_be_bytes());
        packet.extend_from_slice(&0u32.to_be_bytes());
        packet.extend_from_slice(&300u16.to_be_bytes());
        packet.extend(core::iter::repeat_n(0xAAu8, 300));
        assert!(packet.len() > MAX_BYTES && packet.len() <= TCP_MAX_BYTES);
        assert_eq!(parse_type(ID, NAME, A, &packet), Err(Error::Oversized));
        let found = parse_type_tcp(ID, NAME, A, &packet).unwrap().unwrap();
        assert_eq!(found.address[..4], ADDRESS);
        let mut too_big = valid(true);
        too_big.resize(TCP_MAX_BYTES + 1, 0);
        assert_eq!(parse_type_tcp(ID, NAME, A, &too_big), Err(Error::Oversized));
    }
    #[test] fn malformed_late_auxiliary_rdata_and_cname_extent_cannot_return_earlier_a() {
        for (kind,data) in [(2,&[0xC0][..]),(6,&[0,0,0][..]),(28,&[0;15][..]),(5,&[0,0][..])] {
            let mut packet=valid(true);rr(&mut packet,2,&wire("other.sexos.test"),kind,data,60);
            assert!(parse(ID,&packet).is_err(),"kind={kind}");
        }
    }
    #[test] fn record_caps_are_explicit() {
        let mut packet=response();for _ in 0..8 {rr(&mut packet,0,&pointer(12),1,&ADDRESS,60);}
        for _ in 0..16 {rr(&mut packet,2,&pointer(12),1,&[192,0,2,1],0);}
        assert_eq!(parse(ID,&packet),Ok(Some(Answer{address:ADDRESS,ttl:60})));
        rr(&mut packet,2,&pointer(12),1,&ADDRESS,60);assert_eq!(parse(ID,&packet),Err(Error::Unsupported));
    }
    #[test] fn every_chain_truncation_and_late_invalid_label_preserve_whole_packet_validation() {
        let packet=chain(3);for cut in 0..packet.len() {assert!(parse(ID,&packet[..cut]).is_err(),"cut={cut}");}
        let mut packet=valid(true);rr(&mut packet,0,&[0x40],1,&ADDRESS,60);assert_eq!(parse(ID,&packet),Err(Error::Malformed));
    }

    fn aaaa_response(name: &[u8]) -> Vec<u8> {
        let mut out = [0; MAX_BYTES]; let n = query_type(ID, name, AAAA, &mut out).unwrap();
        let mut packet = out[..n].to_vec(); packet[2] = 0x81; packet[3] = 0x80; packet
    }
    #[test] fn aaaa_questions_take_aaaa_answers_through_aliases() {
        let six = [0xfd, 0, 0, 0x5e, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        let mut out = [0; MAX_BYTES];
        let n = query_type(ID, NAME, AAAA, &mut out).unwrap();
        assert_eq!(&out[n - 4..n], &[0, 28, 0, 1]);
        assert_eq!(query_type(ID, NAME, 5, &mut out), Err(Error::Unsupported));
        let mut packet = aaaa_response(NAME);
        let alias = wire("alias.sexos.test");
        rr(&mut packet, 0, NAME, 5, &alias, 90); rr(&mut packet, 0, &alias, 28, &six, 70);
        let found = parse_type(ID, NAME, AAAA, &packet).unwrap().unwrap();
        assert_eq!((found.kind, found.address, found.ttl), (AAAA, six, 70));
        // The same reply does not answer an A question, and an A parse of it finds no question.
        assert_eq!(parse_type(ID, NAME, A, &packet), Ok(None));
        // A short AAAA record is malformed; one with no answer has none.
        let mut packet = aaaa_response(NAME); rr(&mut packet, 0, NAME, 28, &six[..15], 70);
        assert_eq!(parse_type(ID, NAME, AAAA, &packet), Err(Error::Malformed));
        assert_eq!(parse_type(ID, NAME, AAAA, &aaaa_response(NAME)), Err(Error::NoAnswer));
        // An A question still refuses an AAAA record among its answers.
        let mut packet = response(); rr(&mut packet, 0, NAME, 28, &six, 60);
        assert_eq!(parse(ID, &packet), Err(Error::Unsupported));
    }
}
