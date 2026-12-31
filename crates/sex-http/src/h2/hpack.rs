// SPDX-License-Identifier: GPL-3.0-only
//! HPACK (RFC 7541): header compression for HTTP/2.
//!
//! Features:
//! - O(1) RFC 7541 Appendix A static table lookup (`static_lookup`).
//! - Shared 10-bit canonical Huffman LUT decoder (`huffman_decode_into_raw`) + 32-bit batched encoder.
//! - Stateful O(1) dynamic-table `Encoder` respecting peer `SETTINGS_HEADER_TABLE_SIZE`
//!   (including `0` = disabled and RFC 7541 §4.2 / §6.3 table size updates) and RFC 7541 §7.1.3
//!   Never-Indexed protection for sensitive headers (`authorization`, `proxy-authorization`, `cookie`, `set-cookie`).
//! - Stateless `encode` and full RFC 7541 `Decoder`.

use super::huffman_table::CODES;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    Integer,
    Huffman,
    Index,
    TableSize,
    TooLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HuffmanDecodeError {
    EosInData,
    InvalidPadding,
    InvalidCode,
    LimitExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticMatch {
    Exact(usize),
    NameOnly(usize),
    None,
}

/// RFC 7541 Appendix A.
pub(crate) const STATIC: [(&[u8], &[u8]); 61] = [
    (b":authority", b""), (b":method", b"GET"), (b":method", b"POST"), (b":path", b"/"),
    (b":path", b"/index.html"), (b":scheme", b"http"), (b":scheme", b"https"), (b":status", b"200"),
    (b":status", b"204"), (b":status", b"206"), (b":status", b"304"), (b":status", b"400"),
    (b":status", b"404"), (b":status", b"500"), (b"accept-charset", b""), (b"accept-encoding", b"gzip, deflate"),
    (b"accept-language", b""), (b"accept-ranges", b""), (b"accept", b""), (b"access-control-allow-origin", b""),
    (b"age", b""), (b"allow", b""), (b"authorization", b""), (b"cache-control", b""),
    (b"content-disposition", b""), (b"content-encoding", b""), (b"content-language", b""), (b"content-length", b""),
    (b"content-location", b""), (b"content-range", b""), (b"content-type", b""), (b"cookie", b""),
    (b"date", b""), (b"etag", b""), (b"expect", b""), (b"expires", b""),
    (b"from", b""), (b"host", b""), (b"if-match", b""), (b"if-modified-since", b""),
    (b"if-none-match", b""), (b"if-range", b""), (b"if-unmodified-since", b""), (b"last-modified", b""),
    (b"link", b""), (b"location", b""), (b"max-forwards", b""), (b"proxy-authenticate", b""),
    (b"proxy-authorization", b""), (b"range", b""), (b"referer", b""), (b"refresh", b""),
    (b"retry-after", b""), (b"server", b""), (b"set-cookie", b""), (b"strict-transport-security", b""),
    (b"transfer-encoding", b""), (b"user-agent", b""), (b"vary", b""), (b"via", b""),
    (b"www-authenticate", b""),
];

/// A header: lower-case name and value bytes.
pub type Header = (Vec<u8>, Vec<u8>);

#[inline]
fn empty_or_name(idx: usize, value: &[u8]) -> StaticMatch {
    if value.is_empty() {
        StaticMatch::Exact(idx)
    } else {
        StaticMatch::NameOnly(idx)
    }
}

/// O(1) lookup across all 61 RFC 7541 Appendix A static table entries via length + first-byte dispatch.
#[inline]
pub(crate) fn static_lookup(name: &[u8], value: &[u8]) -> StaticMatch {
    match name.len() {
        3 => match name[0] {
            b'a' if name == b"age" => empty_or_name(21, value),
            b'v' if name == b"via" => empty_or_name(60, value),
            _ => StaticMatch::None,
        },
        4 => match name[0] {
            b'd' if name == b"date" => empty_or_name(33, value),
            b'e' if name == b"etag" => empty_or_name(34, value),
            b'f' if name == b"from" => empty_or_name(37, value),
            b'h' if name == b"host" => empty_or_name(38, value),
            b'l' if name == b"link" => empty_or_name(45, value),
            b'v' if name == b"vary" => empty_or_name(59, value),
            _ => StaticMatch::None,
        },
        5 => match name[0] {
            b':' if name == b":path" => match value {
                b"/" => StaticMatch::Exact(4),
                b"/index.html" => StaticMatch::Exact(5),
                _ => StaticMatch::NameOnly(4),
            },
            b'a' if name == b"allow" => empty_or_name(22, value),
            b'r' if name == b"range" => empty_or_name(50, value),
            _ => StaticMatch::None,
        },
        6 => match name[0] {
            b'a' if name == b"accept" => empty_or_name(19, value),
            b'c' if name == b"cookie" => empty_or_name(32, value),
            b'e' if name == b"expect" => empty_or_name(35, value),
            b's' if name == b"server" => empty_or_name(54, value),
            _ => StaticMatch::None,
        },
        7 => match name[0] {
            b':' => match name {
                b":method" => match value {
                    b"GET" => StaticMatch::Exact(2),
                    b"POST" => StaticMatch::Exact(3),
                    _ => StaticMatch::NameOnly(2),
                },
                b":scheme" => match value {
                    b"http" => StaticMatch::Exact(6),
                    b"https" => StaticMatch::Exact(7),
                    _ => StaticMatch::NameOnly(6),
                },
                b":status" => match value {
                    b"200" => StaticMatch::Exact(8),
                    b"204" => StaticMatch::Exact(9),
                    b"206" => StaticMatch::Exact(10),
                    b"304" => StaticMatch::Exact(11),
                    b"400" => StaticMatch::Exact(12),
                    b"404" => StaticMatch::Exact(13),
                    b"500" => StaticMatch::Exact(14),
                    _ => StaticMatch::NameOnly(8),
                },
                _ => StaticMatch::None,
            },
            b'e' if name == b"expires" => empty_or_name(36, value),
            b'r' => match name {
                b"referer" => empty_or_name(51, value),
                b"refresh" => empty_or_name(52, value),
                _ => StaticMatch::None,
            },
            _ => StaticMatch::None,
        },
        8 => match name[0] {
            b'i' => match name {
                b"if-match" => empty_or_name(39, value),
                b"if-range" => empty_or_name(42, value),
                _ => StaticMatch::None,
            },
            b'l' if name == b"location" => empty_or_name(46, value),
            _ => StaticMatch::None,
        },
        10 => match name[0] {
            b':' if name == b":authority" => empty_or_name(1, value),
            b's' if name == b"set-cookie" => empty_or_name(55, value),
            b'u' if name == b"user-agent" => empty_or_name(58, value),
            _ => StaticMatch::None,
        },
        11 => {
            if name == b"retry-after" {
                empty_or_name(53, value)
            } else {
                StaticMatch::None
            }
        }
        12 => match name[0] {
            b'c' if name == b"content-type" => empty_or_name(31, value),
            b'm' if name == b"max-forwards" => empty_or_name(47, value),
            _ => StaticMatch::None,
        },
        13 => match name[0] {
            b'a' => match name {
                b"accept-ranges" => empty_or_name(18, value),
                b"authorization" => empty_or_name(23, value),
                _ => StaticMatch::None,
            },
            b'c' => match name {
                b"cache-control" => empty_or_name(24, value),
                b"content-range" => empty_or_name(30, value),
                _ => StaticMatch::None,
            },
            b'i' if name == b"if-none-match" => empty_or_name(41, value),
            b'l' if name == b"last-modified" => empty_or_name(44, value),
            _ => StaticMatch::None,
        },
        14 => match name[0] {
            b'a' if name == b"accept-charset" => empty_or_name(15, value),
            b'c' if name == b"content-length" => empty_or_name(28, value),
            _ => StaticMatch::None,
        },
        15 => match name {
            b"accept-encoding" => {
                if value == b"gzip, deflate" {
                    StaticMatch::Exact(16)
                } else {
                    StaticMatch::NameOnly(16)
                }
            }
            b"accept-language" => empty_or_name(17, value),
            _ => StaticMatch::None,
        },
        16 => match name[0] {
            b'c' => match name {
                b"content-encoding" => empty_or_name(26, value),
                b"content-language" => empty_or_name(27, value),
                b"content-location" => empty_or_name(29, value),
                _ => StaticMatch::None,
            },
            b'w' if name == b"www-authenticate" => empty_or_name(61, value),
            _ => StaticMatch::None,
        },
        17 => match name[0] {
            b'i' if name == b"if-modified-since" => empty_or_name(40, value),
            b't' if name == b"transfer-encoding" => empty_or_name(57, value),
            _ => StaticMatch::None,
        },
        18 => {
            if name == b"proxy-authenticate" {
                empty_or_name(48, value)
            } else {
                StaticMatch::None
            }
        }
        19 => match name[0] {
            b'c' if name == b"content-disposition" => empty_or_name(25, value),
            b'i' if name == b"if-unmodified-since" => empty_or_name(43, value),
            b'p' if name == b"proxy-authorization" => empty_or_name(49, value),
            _ => StaticMatch::None,
        },
        25 => {
            if name == b"strict-transport-security" {
                empty_or_name(56, value)
            } else {
                StaticMatch::None
            }
        }
        27 => {
            if name == b"access-control-allow-origin" {
                empty_or_name(20, value)
            } else {
                StaticMatch::None
            }
        }
        _ => StaticMatch::None,
    }
}

#[inline]
pub fn encode_integer(out: &mut Vec<u8>, first: u8, prefix: u8, mut value: usize) {
    let max = (1usize << prefix) - 1;
    if value < max {
        out.push(first | value as u8);
        return;
    }
    out.push(first | max as u8);
    value -= max;
    while value >= 128 {
        out.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn decode_integer(input: &[u8], at: &mut usize, prefix: u8) -> Result<usize, Error> {
    let max = (1usize << prefix) - 1;
    let mut value = (*input.get(*at).ok_or(Error::Truncated)? as usize) & max;
    *at += 1;
    if value < max {
        return Ok(value);
    }
    let mut shift = 0u32;
    loop {
        let b = *input.get(*at).ok_or(Error::Truncated)?;
        *at += 1;
        if shift > 28 {
            return Err(Error::Integer);
        }
        value = value
            .checked_add(((b & 0x7f) as usize) << shift)
            .ok_or(Error::Integer)?;
        shift += 7;
        if b & 0x80 == 0 {
            return Ok(value);
        }
    }
}

/// Compact 256-byte bit-length table (4 cache lines) for fast `huffman_len`.
const HUFFMAN_LENS: [u8; 256] = {
    let mut lens = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        lens[i] = CODES[i].1;
        i += 1;
    }
    lens
};

#[inline]
pub(crate) fn huffman_len(bytes: &[u8]) -> usize {
    let mut bits = 0usize;
    for &b in bytes {
        bits += HUFFMAN_LENS[b as usize] as usize;
    }
    (bits + 7) >> 3
}

#[inline]
fn huffman_encode_inner(out: &mut Vec<u8>, bytes: &[u8]) {
    let (mut acc, mut bits) = (0u64, 0u32);
    for &b in bytes {
        let (code, len) = CODES[b as usize];
        acc = (acc << len) | code as u64;
        bits += len as u32;
        if bits >= 32 {
            bits -= 32;
            out.extend_from_slice(&((acc >> bits) as u32).to_be_bytes());
        }
    }
    while bits >= 8 {
        bits -= 8;
        out.push((acc >> bits) as u8);
    }
    // Padding is the high bits of EOS: all ones.
    if bits > 0 {
        out.push(((acc << (8 - bits)) as u8) | (0xffu8 >> bits));
    }
}

pub fn huffman_encode(out: &mut Vec<u8>, bytes: &[u8]) {
    out.reserve(huffman_len(bytes));
    huffman_encode_inner(out, bytes);
}

const FAST_BITS: u32 = 12;
const FAST_SIZE: usize = 1 << FAST_BITS;

/// Compile-time RFC 7541 Appendix B canonical Huffman decoder:
/// 12-bit 1-or-2-symbol O(1) lookup table (covers >75% of HTTP header byte pairs in a single L1 load!)
/// + monotonic canonical dispatch for rare 13..=30 bit codes.
struct CanonicalDecode {
    /// Entry layout: `bits 0..8 = total_bits` (0 => >=13-bit code), `bits 8..16 = sym_count` (1 or 2),
    /// `bits 16..24 = sym0`, `bits 24..32 = sym1`.
    fast: [u32; FAST_SIZE],
    first_code: [u32; 31],
    end30: [u32; 31],
    offset: [u16; 31],
    symbols: [u16; 257],
}

const fn build_canonical_decode() -> CanonicalDecode {
    let mut fast = [0u32; FAST_SIZE];
    let mut first_code = [u32::MAX; 31];
    let mut count = [0u16; 31];
    let mut end30 = [0u32; 31];
    let mut offset = [0u16; 31];
    let mut symbols = [0u16; 257];

    // Pass 1: canonical length tables + single-symbol entries for 5..=12 bit codes.
    let mut sym = 0usize;
    while sym < 257 {
        let (code, len) = CODES[sym];
        let l = len as usize;
        count[l] += 1;
        if code < first_code[l] {
            first_code[l] = code;
        }
        if sym < 256 && (len as u32) <= FAST_BITS {
            let shift = FAST_BITS - len as u32;
            let mut idx = (code << shift) as usize;
            let end = ((code + 1) << shift) as usize;
            let entry = ((sym as u32) << 16) | (1u32 << 8) | (len as u32);
            while idx < end {
                fast[idx] = entry;
                idx += 1;
            }
        }
        sym += 1;
    }

    // Pass 2: fuse any two consecutive short symbols (len0 + len1 <= 12) into a single LUT lookup.
    let mut s0 = 0usize;
    while s0 < 256 {
        let (c0, l0) = CODES[s0];
        if l0 <= 7 {
            let mut s1 = 0usize;
            while s1 < 256 {
                let (c1, l1) = CODES[s1];
                let total = (l0 + l1) as u32;
                if total <= FAST_BITS {
                    let combined = (c0 << (l1 as u32)) | c1;
                    let shift = FAST_BITS - total;
                    let mut idx = (combined << shift) as usize;
                    let end = ((combined + 1) << shift) as usize;
                    let entry = ((s1 as u32) << 24) | ((s0 as u32) << 16) | (2u32 << 8) | total;
                    while idx < end {
                        fast[idx] = entry;
                        idx += 1;
                    }
                }
                s1 += 1;
            }
        }
        s0 += 1;
    }

    let mut running = 0u16;
    let mut l = 0usize;
    while l <= 30 {
        offset[l] = running;
        if count[l] > 0 {
            end30[l] = (first_code[l] + count[l] as u32) << (30 - l as u32);
        }
        running += count[l];
        l += 1;
    }

    sym = 0;
    while sym < 257 {
        let (code, len) = CODES[sym];
        let l = len as usize;
        let slot = offset[l] as usize + (code - first_code[l]) as usize;
        symbols[slot] = sym as u16;
        sym += 1;
    }

    CanonicalDecode { fast, first_code, end30, offset, symbols }
}

static DECODE_TABLE: CanonicalDecode = build_canonical_decode();

/// Shared MSB-aligned 12-bit 2-symbol LUT canonical Huffman decoder appending into `out`
/// (up to `max_out_len` newly appended bytes).
pub(crate) fn huffman_decode_into_raw(
    input: &[u8],
    out: &mut Vec<u8>,
    max_out_len: usize,
) -> Result<(), HuffmanDecodeError> {
    let cap_limit = out.len().saturating_add(max_out_len);
    let est = input
        .len()
        .saturating_add(input.len() >> 1)
        .saturating_add(input.len() >> 3)
        .min(max_out_len);
    out.reserve(est);

    let fast = &DECODE_TABLE.fast;
    let mut tmp = [0u8; 32];
    let mut n = 0usize;
    // MSB-aligned accumulator: top `bits` bits of `acc` are valid; lower `64 - bits` bits are 0.
    let (mut acc, mut bits) = (0u64, 0u32);
    let mut i = 0usize;

    while i < input.len() {
        // Branchless single-load 64-bit refill whenever >= 8 bytes remain (invariant: bits < 30).
        if i + 8 <= input.len() && bits <= 56 {
            let word = u64::from_be_bytes([
                input[i],
                input[i + 1],
                input[i + 2],
                input[i + 3],
                input[i + 4],
                input[i + 5],
                input[i + 6],
                input[i + 7],
            ]);
            let free_bits = (64 - bits) & !7;
            let mask = !0u64 << (64 - free_bits);
            acc |= (word & mask) >> bits;
            bits += free_bits;
            i += (free_bits >> 3) as usize;
        } else {
            while bits <= 56 && i < input.len() {
                acc |= (input[i] as u64) << (56 - bits);
                bits += 8;
                i += 1;
            }
        }

        loop {
            while bits >= FAST_BITS {
                let entry = fast[(acc >> (64 - FAST_BITS)) as usize];
                if entry == 0 {
                    break;
                }
                if n > 30 {
                    if n > cap_limit - out.len() {
                        return Err(HuffmanDecodeError::LimitExceeded);
                    }
                    out.extend_from_slice(&tmp[..n]);
                    n = 0;
                }
                tmp[n] = (entry >> 16) as u8;
                tmp[n + 1] = (entry >> 24) as u8;
                n += ((entry >> 8) & 0xff) as usize;
                let consumed = entry & 0xff;
                acc <<= consumed;
                bits -= consumed;
            }
            if bits < 13 {
                break;
            }
            if n > 0 {
                if n > cap_limit - out.len() {
                    return Err(HuffmanDecodeError::LimitExceeded);
                }
                out.extend_from_slice(&tmp[..n]);
                n = 0;
            }
            let top30 = (acc >> 34) as u32;
            let mut matched = false;
            for len in 13..=30u32 {
                if top30 < DECODE_TABLE.end30[len as usize] {
                    if len > bits {
                        break;
                    }
                    let code = top30 >> (30 - len);
                    let first = DECODE_TABLE.first_code[len as usize];
                    let slot = DECODE_TABLE.offset[len as usize] as usize + (code - first) as usize;
                    let sym = DECODE_TABLE.symbols[slot];
                    if sym == 256 {
                        return Err(HuffmanDecodeError::EosInData);
                    }
                    if out.len() >= cap_limit {
                        return Err(HuffmanDecodeError::LimitExceeded);
                    }
                    out.push(sym as u8);
                    acc <<= len;
                    bits -= len;
                    matched = true;
                    break;
                }
            }
            if !matched {
                if bits >= 30 {
                    return Err(HuffmanDecodeError::InvalidCode);
                }
                break;
            }
        }
    }

    if n > 0 {
        if n > cap_limit - out.len() {
            return Err(HuffmanDecodeError::LimitExceeded);
        }
        out.extend_from_slice(&tmp[..n]);
    }

    // Drain any final 5..=11-bit symbols at EOF (when bits >= 12, a longer code is incomplete).
    while bits >= 5 && bits < FAST_BITS {
        let entry = fast[(acc >> (64 - FAST_BITS)) as usize];
        if entry == 0 {
            break;
        }
        let sym0 = (entry >> 16) as u8;
        let len0 = HUFFMAN_LENS[sym0 as usize] as u32;
        if len0 > bits {
            break;
        }
        if out.len() >= cap_limit {
            return Err(HuffmanDecodeError::LimitExceeded);
        }
        out.push(sym0);
        acc <<= len0;
        bits -= len0;
    }

    // At most 7 bits of padding, all ones (RFC 7541 §5.2).
    if bits > 7 {
        return Err(HuffmanDecodeError::InvalidPadding);
    }
    if bits > 0 && acc != (!0u64 << (64 - bits)) {
        return Err(HuffmanDecodeError::InvalidPadding);
    }
    Ok(())
}

pub fn huffman_decode(input: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    huffman_decode_into_raw(input, &mut out, limit).map_err(|e| match e {
        HuffmanDecodeError::LimitExceeded => Error::TooLarge,
        HuffmanDecodeError::EosInData
        | HuffmanDecodeError::InvalidPadding
        | HuffmanDecodeError::InvalidCode => Error::Huffman,
    })?;
    Ok(out)
}

fn read_string(input: &[u8], at: &mut usize, limit: usize) -> Result<Vec<u8>, Error> {
    let huffman = *input.get(*at).ok_or(Error::Truncated)? & 0x80 != 0;
    let len = decode_integer(input, at, 7)?;
    let end = at.checked_add(len).ok_or(Error::Truncated)?;
    let raw = input.get(*at..end).ok_or(Error::Truncated)?;
    *at = end;
    if huffman {
        huffman_decode(raw, limit)
    } else if raw.len() > limit {
        Err(Error::TooLarge)
    } else {
        Ok(raw.to_vec())
    }
}

#[inline]
fn write_string(out: &mut Vec<u8>, bytes: &[u8]) {
    let raw_len = bytes.len();
    if raw_len == 0 {
        out.push(0);
        return;
    }
    // Single-pass stack-buffered Huffman encoding for typical headers (<= 126 bytes):
    // skips separate `huffman_len` scan, aborts early if Huffman does not shrink, and copies once.
    if raw_len <= 126 {
        let mut buf = [0u8; 132];
        let mut pos = 1usize;
        let max_end = raw_len; // winning encoded length <= raw_len - 1 => pos <= raw_len
        let (mut acc, mut bits) = (0u64, 0u32);
        let mut fits = true;
        for &b in bytes {
            let (code, len) = CODES[b as usize];
            acc = (acc << len) | code as u64;
            bits += len as u32;
            if bits >= 32 {
                bits -= 32;
                let w = ((acc >> bits) as u32).to_be_bytes();
                buf[pos..pos + 4].copy_from_slice(&w);
                pos += 4;
                if pos > max_end {
                    fits = false;
                    break;
                }
            }
        }
        if fits {
            while bits >= 8 {
                bits -= 8;
                buf[pos] = (acc >> bits) as u8;
                pos += 1;
            }
            if bits > 0 {
                buf[pos] = ((acc << (8 - bits)) as u8) | (0xffu8 >> bits);
                pos += 1;
            }
            if pos <= max_end {
                buf[0] = 0x80 | ((pos - 1) as u8);
                out.extend_from_slice(&buf[..pos]);
                return;
            }
        }
        out.reserve(raw_len + 1);
        out.push(raw_len as u8);
        out.extend_from_slice(bytes);
        return;
    }
    let h = huffman_len(bytes);
    if h < raw_len {
        out.reserve(h + 4);
        encode_integer(out, 0x80, 7, h);
        huffman_encode_inner(out, bytes);
    } else {
        out.reserve(raw_len + 4);
        encode_integer(out, 0, 7, raw_len);
        out.extend_from_slice(bytes);
    }
}

/// Entry overhead in the size accounting (section 4.1).
const ENTRY_OVERHEAD: usize = 32;

pub struct Decoder {
    table: VecDeque<Header>,
    size: usize,
    /// The most the peer may use: what our SETTINGS_HEADER_TABLE_SIZE allows.
    max: usize,
    current_max: usize,
    /// The largest decoded header list (names + values + 32 each).
    pub list_limit: usize,
}

impl Decoder {
    pub fn new(max: usize, list_limit: usize) -> Self {
        Self { table: VecDeque::new(), size: 0, max, current_max: max, list_limit }
    }
    fn evict(&mut self) {
        while self.size > self.current_max {
            let Some((n, v)) = self.table.pop_back() else { break };
            self.size -= n.len() + v.len() + ENTRY_OVERHEAD;
        }
    }
    fn get(&self, index: usize) -> Result<(&[u8], &[u8]), Error> {
        if index == 0 {
            return Err(Error::Index);
        }
        if index <= STATIC.len() {
            let (n, v) = STATIC[index - 1];
            return Ok((n, v));
        }
        let (n, v) = self.table.get(index - STATIC.len() - 1).ok_or(Error::Index)?;
        Ok((n, v))
    }
    /// Decodes one header block.
    pub fn decode(&mut self, input: &[u8]) -> Result<Vec<Header>, Error> {
        let mut out = Vec::new();
        let (mut at, mut total, mut first) = (0, 0usize, true);
        while at < input.len() {
            let b = input[at];
            let header = if b & 0x80 != 0 {
                let i = decode_integer(input, &mut at, 7)?;
                let (n, v) = self.get(i)?;
                let entry_size = n
                    .len()
                    .checked_add(v.len())
                    .and_then(|s| s.checked_add(ENTRY_OVERHEAD))
                    .ok_or(Error::TooLarge)?;
                total = total.checked_add(entry_size).ok_or(Error::TooLarge)?;
                if total > self.list_limit {
                    return Err(Error::TooLarge);
                }
                (n.to_vec(), v.to_vec())
            } else if b & 0xe0 == 0x20 {
                // Size updates come only at the start of a block (section 4.2).
                if !first {
                    return Err(Error::TableSize);
                }
                let size = decode_integer(input, &mut at, 5)?;
                if size > self.max {
                    return Err(Error::TableSize);
                }
                self.current_max = size;
                self.evict();
                continue;
            } else {
                let (prefix, index) = if b & 0x40 != 0 { (6, true) } else { (4, false) };
                let i = decode_integer(input, &mut at, prefix)?;
                // Enforce the remaining header-list budget before allocating name/value or indexing.
                let remaining = self
                    .list_limit
                    .checked_sub(total)
                    .and_then(|r| r.checked_sub(ENTRY_OVERHEAD))
                    .ok_or(Error::TooLarge)?;
                let name = if i == 0 {
                    read_string(input, &mut at, remaining)?
                } else {
                    let n = self.get(i)?.0;
                    if n.len() > remaining {
                        return Err(Error::TooLarge);
                    }
                    n.to_vec()
                };
                let value = read_string(input, &mut at, remaining - name.len())?;
                let entry_size = name.len() + value.len() + ENTRY_OVERHEAD;
                total += entry_size;
                if index {
                    if entry_size > self.current_max {
                        self.table.clear();
                        self.size = 0;
                    } else {
                        while self.size > self.current_max - entry_size {
                            let Some((n, v)) = self.table.pop_back() else { break };
                            self.size -= n.len() + v.len() + ENTRY_OVERHEAD;
                        }
                        self.table.push_front((name.clone(), value.clone()));
                        self.size += entry_size;
                    }
                }
                (name, value)
            };
            first = false;
            out.push(header);
        }
        Ok(out)
    }
}

/// Encodes one header block without modifying any dynamic table.
/// Uses O(1) RFC 7541 Appendix A static table dispatch and Huffman literals.
pub fn encode(out: &mut Vec<u8>, headers: &[(&[u8], &[u8])]) {
    for &(name, value) in headers {
        match static_lookup(name, value) {
            StaticMatch::Exact(idx) => encode_integer(out, 0x80, 7, idx),
            StaticMatch::NameOnly(idx) => {
                encode_integer(out, 0, 4, idx);
                write_string(out, value);
            }
            StaticMatch::None => {
                out.push(0);
                write_string(out, name);
                write_string(out, value);
            }
        }
    }
}

// ============================================================================
// Stateful O(1) Dynamic HPACK Encoder (RFC 7541 §4 / §6.1-§6.3 / §7.1.3)
// ============================================================================

const HASH_BUCKETS: usize = 64;
const HASH_MASK: usize = HASH_BUCKETS - 1;

#[inline]
fn hash_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        i += 8;
    }
    while i < bytes.len() {
        h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(K);
        i += 1;
    }
    h ^ (h >> 32)
}

struct DynEntry {
    /// Contiguous `name || value` buffer (single allocation per entry).
    buf: Vec<u8>,
    name_len: usize,
}

impl DynEntry {
    #[inline]
    fn name(&self) -> &[u8] {
        &self.buf[..self.name_len]
    }
    #[inline]
    fn value(&self) -> &[u8] {
        &self.buf[self.name_len..]
    }
    #[inline]
    fn entry_size(&self) -> usize {
        self.buf.len() + ENTRY_OVERHEAD
    }
}

/// Stateful RFC 7541 HPACK encoder with an O(1) 4-way set-associative dynamic table index.
///
/// Respects peer `SETTINGS_HEADER_TABLE_SIZE` (including `0` = disabled), emits RFC 7541 §4.2/§6.3
/// dynamic table size updates at block start, marks sensitive headers (`authorization`,
/// `proxy-authorization`, `cookie`, `set-cookie`) as Never-Indexed (§7.1.3), and avoids thrashing
/// the dynamic table with high-cardinality headers (`:path`, `content-length`, `etag`, etc.).
pub struct Encoder {
    entries: VecDeque<DynEntry>,
    /// Monotonic insertion sequence counter (starts at 1; `0` denotes empty hash slot).
    next_seq: u64,
    size: usize,
    max_size: usize,
    /// Pending RFC 7541 §4.2 table size updates: `Some((min_seen, final_size))`.
    pending_resize: Option<(usize, usize)>,
    /// Lazily allocated 64x4 set-associative index for `(name, value)` -> `seq`.
    pair_buckets: Vec<[u64; 4]>,
    /// Lazily allocated 64x2 set-associative index for `name` -> `seq`.
    name_buckets: Vec<[u64; 2]>,
}

impl Encoder {
    pub fn new(max_size: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            next_seq: 1,
            size: 0,
            max_size,
            pending_resize: None,
            pair_buckets: Vec::new(),
            name_buckets: Vec::new(),
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn oldest_seq(&self) -> u64 {
        self.next_seq - self.entries.len() as u64
    }

    fn evict_to(&mut self, target: usize) {
        while self.size > target {
            let Some(old) = self.entries.pop_back() else {
                self.size = 0;
                break;
            };
            self.size -= old.entry_size();
        }
    }

    /// Applies a new encoder dynamic table cap (from peer `SETTINGS_HEADER_TABLE_SIZE`),
    /// scheduling RFC 7541 §4.2 / §6.3 dynamic table size update(s) for the next header block.
    pub fn set_max_size(&mut self, new_max: usize) {
        let prev = self.max_size;
        self.max_size = new_max;
        self.evict_to(new_max);
        self.pending_resize = match self.pending_resize {
            None if new_max == prev => None,
            None => Some((new_max, new_max)),
            Some((min_seen, _)) => Some((min_seen.min(new_max), new_max)),
        };
    }

    /// Emits any pending RFC 7541 §6.3 dynamic table size updates at the start of a header block.
    #[inline]
    pub(crate) fn flush_pending_resizes(&mut self, out: &mut Vec<u8>) {
        if let Some((min_size, final_size)) = self.pending_resize.take() {
            if min_size < final_size {
                encode_integer(out, 0x20, 5, min_size);
            }
            encode_integer(out, 0x20, 5, final_size);
        }
    }

    #[inline]
    fn lookup_pair(&self, name: &[u8], value: &[u8], ph: u64) -> Option<usize> {
        if self.entries.is_empty() || self.pair_buckets.is_empty() {
            return None;
        }
        let oldest = self.oldest_seq();
        let newest = self.next_seq - 1;
        let bucket = &self.pair_buckets[(ph as usize) & HASH_MASK];
        for &seq in bucket {
            if seq >= oldest {
                let idx = (newest - seq) as usize;
                let e = &self.entries[idx];
                if e.name_len == name.len()
                    && e.buf.len() == name.len() + value.len()
                    && e.name() == name
                    && e.value() == value
                {
                    return Some(STATIC.len() + 1 + idx);
                }
            }
        }
        None
    }

    #[inline]
    fn lookup_name(&self, name: &[u8], nh: u64) -> Option<usize> {
        if self.entries.is_empty() || self.name_buckets.is_empty() {
            return None;
        }
        let oldest = self.oldest_seq();
        let newest = self.next_seq - 1;
        let bucket = &self.name_buckets[(nh as usize) & HASH_MASK];
        for &seq in bucket {
            if seq >= oldest {
                let idx = (newest - seq) as usize;
                let e = &self.entries[idx];
                if e.name() == name {
                    return Some(STATIC.len() + 1 + idx);
                }
            }
        }
        None
    }

    fn insert(&mut self, name: &[u8], value: &[u8], nh: u64, ph: u64) {
        let entry_size = name.len() + value.len() + ENTRY_OVERHEAD;
        if entry_size > self.max_size {
            self.evict_to(0);
            return;
        }
        self.evict_to(self.max_size - entry_size);

        let mut buf = Vec::with_capacity(name.len() + value.len());
        buf.extend_from_slice(name);
        buf.extend_from_slice(value);
        self.entries.push_front(DynEntry { buf, name_len: name.len() });
        self.size += entry_size;

        let seq = self.next_seq;
        self.next_seq += 1;
        let oldest = self.oldest_seq();

        if self.pair_buckets.is_empty() {
            self.pair_buckets = alloc::vec![[0u64; 4]; HASH_BUCKETS];
            self.name_buckets = alloc::vec![[0u64; 2]; HASH_BUCKETS];
        }

        // Insert into 4-way pair bucket, preferring dead slots or the oldest resident.
        let pb = &mut self.pair_buckets[(ph as usize) & HASH_MASK];
        let mut slot = 0usize;
        let mut min_seq = pb[0];
        for (i, &s) in pb.iter().enumerate() {
            if s < oldest {
                slot = i;
                break;
            }
            if s < min_seq {
                min_seq = s;
                slot = i;
            }
        }
        pb[slot] = seq;

        // Insert into 2-way name bucket, preferring dead slots or the older resident.
        let nb = &mut self.name_buckets[(nh as usize) & HASH_MASK];
        if nb[0] < oldest || nb[0] <= nb[1] {
            nb[0] = seq;
        } else {
            nb[1] = seq;
        }
    }

    /// Encodes one header field into `out` (caller must have flushed pending size updates at block start).
    #[inline]
    pub(crate) fn encode_field(&mut self, out: &mut Vec<u8>, name: &[u8], value: &[u8]) {
        let static_name = match static_lookup(name, value) {
            StaticMatch::Exact(idx) => {
                encode_integer(out, 0x80, 7, idx);
                return;
            }
            StaticMatch::NameOnly(idx) => Some(idx),
            StaticMatch::None => None,
        };

        // RFC 7541 §7.1.3: never index security-sensitive headers (authorization=23, cookie=32,
        // proxy-authorization=49, set-cookie=55).
        if let Some(idx @ (23 | 32 | 49 | 55)) = static_name {
            encode_integer(out, 0x10, 4, idx);
            write_string(out, value);
            return;
        }

        // Avoid polluting the dynamic table with high-cardinality per-request values
        // (:path=4, content-length=28, date=33, etag=34, if-modified-since=40, if-none-match=41, range=50).
        if let Some(idx @ (4 | 28 | 33 | 34 | 40 | 41 | 50)) = static_name {
            encode_integer(out, 0x00, 4, idx);
            write_string(out, value);
            return;
        }

        if self.max_size == 0 {
            match static_name {
                Some(idx) => {
                    encode_integer(out, 0x00, 4, idx);
                    write_string(out, value);
                }
                None => {
                    out.push(0);
                    write_string(out, name);
                    write_string(out, value);
                }
            }
            return;
        }

        let nh = hash_bytes(name.len() as u64, name);
        let ph = hash_bytes(
            nh ^ (value.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            value,
        );

        if let Some(idx) = self.lookup_pair(name, value, ph) {
            encode_integer(out, 0x80, 7, idx);
            return;
        }

        let name_idx = static_name.or_else(|| self.lookup_name(name, nh));
        let entry_size = name.len().saturating_add(value.len()).saturating_add(ENTRY_OVERHEAD);
        let index_budget = if self.max_size < 512 {
            self.max_size
        } else {
            self.max_size / 2
        };

        if entry_size <= index_budget {
            match name_idx {
                Some(idx) => {
                    encode_integer(out, 0x40, 6, idx);
                    write_string(out, value);
                }
                None => {
                    out.push(0x40);
                    write_string(out, name);
                    write_string(out, value);
                }
            }
            self.insert(name, value, nh, ph);
        } else {
            match name_idx {
                Some(idx) => {
                    encode_integer(out, 0x00, 4, idx);
                    write_string(out, value);
                }
                None => {
                    out.push(0);
                    write_string(out, name);
                    write_string(out, value);
                }
            }
        }
    }

    /// Encodes a complete header block, emitting any pending dynamic table size updates first.
    pub fn encode(&mut self, out: &mut Vec<u8>, headers: &[(&[u8], &[u8])]) {
        self.flush_pending_resizes(out);
        for &(name, value) in headers {
            self.encode_field(out, name, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex(s: &str) -> Vec<u8> {
        let s: alloc::string::String = s.split_whitespace().collect();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }
    #[test]
    fn rfc7541_c4_requests_with_huffman_and_the_dynamic_table() {
        let mut d = Decoder::new(4096, 65536);
        let h = d.decode(&hex("8286 8441 8cf1 e3c2 e5f2 3a6b a0ab 90f4 ff")).unwrap();
        assert_eq!(h[3], (b":authority".to_vec(), b"www.example.com".to_vec()));
        let h = d.decode(&hex("8286 84be 5886 a8eb 1064 9cbf")).unwrap();
        assert_eq!(h[3], (b":authority".to_vec(), b"www.example.com".to_vec()));
        assert_eq!(h[4], (b"cache-control".to_vec(), b"no-cache".to_vec()));
        let h = d.decode(&hex("8287 85bf 4088 25a8 49e9 5ba9 7d7f 8925 a849 e95b b8e8 b4bf")).unwrap();
        assert_eq!(h[4], (b"custom-key".to_vec(), b"custom-value".to_vec()));
        assert_eq!(d.size, 164);
    }
    #[test]
    fn rfc7541_c6_responses_evict_from_a_small_table() {
        let mut d = Decoder::new(256, 65536);
        d.decode(&hex("4882 6402 5885 aec3 771a 4b61 96d0 7abe 9410 54d4 44a8 2005 9504 0b81 66e0 82a6 2d1b ff6e 919d 29ad 1718 63c7 8f0b 97c8 e9ae 82ae 43d3")).unwrap();
        d.decode(&hex("4883 640e ffc1 c0bf")).unwrap();
        let h = d.decode(&hex("88c1 6196 d07a be94 1054 d444 a820 0595 040b 8166 e084 a62d 1bff c05a 839b d9ab 77ad 94e7 821d d7f2 e6c7 b335 dfdf cd5b 3960 d5af 2708 7f36 72c1 ab27 0fb5 291f 9587 3160 65c0 03ed 4ee5 b106 3d50 07")).unwrap();
        assert_eq!(h[0], (b":status".to_vec(), b"200".to_vec()));
        assert_eq!(h.last().unwrap().1, b"foo=ASDJKHQKBZXOQWEOPIUAXQWEOIU; max-age=3600; version=1".to_vec());
        assert_eq!(d.size, 215);
    }
    #[test]
    fn huffman_round_trips_every_octet_and_rejects_bad_padding() {
        let all: Vec<u8> = (0..=255u8).collect();
        let mut e = Vec::new();
        huffman_encode(&mut e, &all);
        assert_eq!(huffman_decode(&e, 1024).unwrap(), all);
        assert_eq!(huffman_decode(&[0x00], 16), Err(Error::Huffman), "zero padding");
        assert_eq!(huffman_decode(&[0xff, 0xff, 0xff, 0xff], 16), Err(Error::Huffman), "EOS");
    }
    #[test]
    fn encoded_blocks_decode_to_the_same_headers_and_limits_hold() {
        let mut out = Vec::new();
        encode(&mut out, &[(b":method", b"GET"), (b":path", b"/a/b?c=d"), (b"user-agent", b"SexOS"), (b"x-thing", b"Value")]);
        let h = Decoder::new(4096, 65536).decode(&out).unwrap();
        assert_eq!(
            h.iter().map(|(n, v)| (n.as_slice(), v.as_slice())).collect::<Vec<_>>(),
            [(&b":method"[..], &b"GET"[..]), (b":path", b"/a/b?c=d"), (b"user-agent", b"SexOS"), (b"x-thing", b"Value")]
        );
        assert_eq!(Decoder::new(4096, 40).decode(&out), Err(Error::TooLarge));
        assert_eq!(Decoder::new(4096, 65536).decode(&[0x3f, 0xe2, 0x1f]), Err(Error::TableSize), "beyond our setting");
        assert_eq!(Decoder::new(4096, 65536).decode(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]), Err(Error::Integer));
    }
    #[test]
    fn static_lookup_matches_all_61_rfc7541_entries_exactly() {
        for (i, &(name, val)) in STATIC.iter().enumerate() {
            let expected_idx = i + 1;
            assert_eq!(
                static_lookup(name, val),
                StaticMatch::Exact(expected_idx),
                "exact mismatch for static index {expected_idx} ({:?}, {:?})",
                core::str::from_utf8(name),
                core::str::from_utf8(val)
            );
            let first_name_idx = STATIC.iter().position(|(n, _)| *n == name).unwrap() + 1;
            assert_eq!(
                static_lookup(name, b"__non_matching_value__"),
                StaticMatch::NameOnly(first_name_idx),
                "name-only mismatch for static index {expected_idx}"
            );
        }
        for unknown in [&b""[..], b"a", b"x-custom", b"sec-fetch-dest", b"content-types", b"accept-encodings"] {
            assert_eq!(static_lookup(unknown, b""), StaticMatch::None);
        }
    }
    #[test]
    fn dynamic_encoder_decoder_roundtrip_resize_to_zero_and_eviction() {
        let mut enc = Encoder::new(4096);
        let mut dec = Decoder::new(4096, 65536);

        let req1: [(&[u8], &[u8]); 8] = [
            (b":method", b"GET"),
            (b":scheme", b"https"),
            (b":authority", b"www.example.com"),
            (b":path", b"/assets/app.js"),
            (b"user-agent", b"SexOS-Web/1.0"),
            (b"sec-ch-ua", b"\"SexOS\";v=\"1\""),
            (b"authorization", b"Bearer secret-token"),
            (b"cookie", b"sid=supersecret"),
        ];
        let mut b1 = Vec::new();
        enc.encode(&mut b1, &req1);
        let d1 = dec.decode(&b1).unwrap();
        assert_eq!(
            d1.iter().map(|(n, v)| (n.as_slice(), v.as_slice())).collect::<Vec<_>>(),
            req1
        );
        // Sensitive headers and :path must never enter the dynamic table.
        assert_eq!(enc.size(), dec.size);
        assert!(enc.len() == 3); // :authority, user-agent, sec-ch-ua

        // Second identical request collapses repeated headers to 1-byte indices.
        let mut b2 = Vec::new();
        enc.encode(&mut b2, &req1);
        assert!(b2.len() < b1.len(), "expected dynamic compression: {} < {}", b2.len(), b1.len());
        let d2 = dec.decode(&b2).unwrap();
        assert_eq!(d2, d1);

        // Shrink to small table forcing eviction, then expand back before emitting.
        enc.set_max_size(64);
        enc.set_max_size(128);
        let req3: [(&[u8], &[u8]); 4] = [
            (b":method", b"POST"),
            (b":authority", b"api.example.com"),
            (b"x-a", b"value-alpha"),
            (b"x-b", b"value-beta-long-enough-to-evict"),
        ];
        let mut b3 = Vec::new();
        enc.encode(&mut b3, &req3);
        let d3 = dec.decode(&b3).unwrap();
        assert_eq!(
            d3.iter().map(|(n, v)| (n.as_slice(), v.as_slice())).collect::<Vec<_>>(),
            req3
        );
        assert_eq!(dec.current_max, 128);
        assert_eq!(enc.size(), dec.size);
        assert!(dec.size <= 128);

        // Resize to 0 disables dynamic indexing cleanly.
        enc.set_max_size(0);
        assert_eq!(enc.len(), 0);
        assert_eq!(enc.size(), 0);
        let mut b4 = Vec::new();
        enc.encode(&mut b4, &req1);
        let d4 = dec.decode(&b4).unwrap();
        assert_eq!(d4, d1);
        assert_eq!(dec.current_max, 0);
        assert_eq!(dec.size, 0);
        assert_eq!(enc.len(), 0);
    }
}
