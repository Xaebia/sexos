// SPDX-License-Identifier: GPL-3.0-only
//! HTTP Content-Encoding Decoding, RFC 9110 `206` Byte Ranges & RFC 9111 HTTP Cache
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies).
//!
//! - **Content-Encoding Decoder:** `Identity`, `Gzip` (RFC 1952), `Deflate` (RFC 1951
//!   stored/fixed/dynamic Huffman + RFC 1950 zlib), `Brotli` (RFC 7932 framing & uncompressed
//!   meta-blocks), and `Zstd` (RFC 8878 magic/skippable/header validation, Raw & RLE blocks,
//!   xxHash64 checksum), all protected by a pre-allocation decompression-bomb guard.
//! - **RFC 9110 `Range` & `206 Partial Content`:** `RangeSpec`, `ByteRange`,
//!   `parse_range_header`, `resolve_byte_ranges`, `ContentRange`, `format_content_range`,
//!   `parse_content_range`, `416` detection, and sparse out-of-order `RangeAssembler`.
//! - **RFC 9111 HTTP Cache:** `CacheControl`, `CachedResponse`, `CacheLookup`
//!   (`Fresh`/`StaleWhileRevalidate`/`RevalidateWithEtag`/`Miss`), `HttpCache` with
//!   `no-store` refusal, `(url, Vary)` isolation, `ETag`/`304` revalidation, and LRU cap.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

// ============================================================================
// Part 1: HTTP Content-Encoding Decoder & Decompression-Bomb Guard
// ============================================================================

/// Supported HTTP `Content-Encoding` codings (RFC 9110 §8.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContentEncoding {
    Identity,
    Gzip,
    Deflate,
    Brotli,
    Zstd,
}

impl ContentEncoding {
    /// Parse a single `Content-Encoding` token (case-insensitive).
    pub fn parse(token: &str) -> Result<Self, DecodeError> {
        let t = token.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("identity") {
            Ok(Self::Identity)
        } else if t.eq_ignore_ascii_case("gzip") || t.eq_ignore_ascii_case("x-gzip") {
            Ok(Self::Gzip)
        } else if t.eq_ignore_ascii_case("deflate") {
            Ok(Self::Deflate)
        } else if t.eq_ignore_ascii_case("br") || t.eq_ignore_ascii_case("brotli") {
            Ok(Self::Brotli)
        } else if t.eq_ignore_ascii_case("zstd") {
            Ok(Self::Zstd)
        } else {
            Err(DecodeError::UnsupportedEncoding)
        }
    }
}

/// Parse a comma-separated `Content-Encoding` header value into ordered codings.
pub fn parse_content_encoding_header(header: &str) -> Result<Vec<ContentEncoding>, DecodeError> {
    let mut out = Vec::new();
    for part in header.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        out.push(ContentEncoding::parse(part)?);
    }
    if out.is_empty() {
        out.push(ContentEncoding::Identity);
    }
    Ok(out)
}

/// Safety limits enforced during decompression to defeat decompression bombs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderLimits {
    /// Absolute ceiling on decompressed output size in bytes.
    pub max_output_bytes: usize,
    /// Maximum allowed ratio `output_bytes / max(input_bytes, 1)`.
    pub max_expansion_ratio: usize,
}

impl Default for DecoderLimits {
    fn default() -> Self {
        Self {
            max_output_bytes: 64 * 1024 * 1024,
            max_expansion_ratio: 100,
        }
    }
}

impl DecoderLimits {
    /// Effective byte ceiling for a given compressed input size.
    #[inline]
    pub fn effective_max_output(&self, input_len: usize) -> usize {
        self.max_output_bytes
            .min(input_len.max(1).saturating_mul(self.max_expansion_ratio))
    }

    /// Check whether producing `projected_len` bytes violates the bomb guard.
    #[inline]
    pub fn check_output_len(&self, input_len: usize, projected_len: usize) -> Result<(), DecodeError> {
        if projected_len > self.effective_max_output(input_len) {
            Err(DecodeError::BombDetected)
        } else {
            Ok(())
        }
    }
}

/// Errors returned by HTTP content-encoding decoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    BombDetected,
    UnsupportedEncoding,
    InvalidMagic,
    InvalidHeader,
    TruncatedInput,
    InvalidBlockType,
    InvalidStoredLength,
    InvalidHuffmanTable,
    InvalidCode,
    InvalidDistance,
    ChecksumMismatch,
    SizeMismatch,
    UnsupportedEncodingFeature,
}

/// Decode a single `Content-Encoding` layer with strict bomb protection.
pub fn decode_content(
    encoding: ContentEncoding,
    input: &[u8],
    limits: &DecoderLimits,
) -> Result<Vec<u8>, DecodeError> {
    match encoding {
        ContentEncoding::Identity => {
            limits.check_output_len(input.len(), input.len())?;
            Ok(input.to_vec())
        }
        ContentEncoding::Gzip => decode_gzip(input, limits),
        ContentEncoding::Deflate => decode_deflate_auto(input, limits),
        ContentEncoding::Brotli => decode_brotli(input, limits),
        ContentEncoding::Zstd => decode_zstd(input, limits),
    }
}

/// Decode a stacked `Content-Encoding` list in reverse application order (RFC 9110 §8.4).
pub fn decode_content_chain(
    encodings: &[ContentEncoding],
    input: &[u8],
    limits: &DecoderLimits,
) -> Result<Vec<u8>, DecodeError> {
    let mut current: Option<Vec<u8>> = None;
    for &enc in encodings.iter().rev() {
        match enc {
            ContentEncoding::Identity => {
                let len = current.as_ref().map_or(input.len(), Vec::len);
                limits.check_output_len(len, len)?;
            }
            _ => {
                let src = current.as_deref().unwrap_or(input);
                current = Some(decode_content(enc, src, limits)?);
            }
        }
    }
    match current {
        Some(buf) => Ok(buf),
        None => {
            limits.check_output_len(input.len(), input.len())?;
            Ok(input.to_vec())
        }
    }
}

#[inline]
fn le_u16(b: &[u8], pos: usize) -> Result<u16, DecodeError> {
    if pos + 2 > b.len() {
        return Err(DecodeError::TruncatedInput);
    }
    Ok(u16::from_le_bytes([b[pos], b[pos + 1]]))
}

#[inline]
fn le_u32(b: &[u8], pos: usize) -> Result<u32, DecodeError> {
    if pos + 4 > b.len() {
        return Err(DecodeError::TruncatedInput);
    }
    Ok(u32::from_le_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]))
}

#[inline]
fn be_u32(b: &[u8], pos: usize) -> Result<u32, DecodeError> {
    if pos + 4 > b.len() {
        return Err(DecodeError::TruncatedInput);
    }
    Ok(u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]))
}

#[inline]
fn le_u64(b: &[u8], pos: usize) -> Result<u64, DecodeError> {
    if pos + 8 > b.len() {
        return Err(DecodeError::TruncatedInput);
    }
    Ok(u64::from_le_bytes([
        b[pos], b[pos + 1], b[pos + 2], b[pos + 3], b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7],
    ]))
}

// --- Checksums: CRC-32 (IEEE 802.3), Adler-32 (RFC 1950), xxHash64 (RFC 8878) ---

/// Compute IEEE 802.3 CRC-32 (`0xEDB88320`, RFC 1952 GZIP).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

/// Compute Adler-32 checksum (RFC 1950 zlib) with deferred modulo (`NMAX = 5552`).
pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    // Largest chunk guaranteed not to overflow u32 `a`/`b` starting from `< 65521`.
    const NMAX: usize = 5552;
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(NMAX) {
        let mut iter = chunk.chunks_exact(16);
        for block in &mut iter {
            let mut sum = 0u32;
            let mut wsum = 0u32;
            for (i, &byte) in block.iter().enumerate() {
                let v = byte as u32;
                sum += v;
                wsum += (16 - i as u32) * v;
            }
            b += 16 * a + wsum;
            a += sum;
        }
        for &byte in iter.remainder() {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

/// Compute xxHash64 with `seed` (RFC 8878 Zstandard content checksum).
pub fn xxhash64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P3: u64 = 1_609_587_929_392_839_161;
    const P4: u64 = 9_650_029_242_287_828_579;
    const P5: u64 = 2_870_177_450_012_600_261;

    #[inline(always)]
    fn load64(b: &[u8]) -> u64 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }
    #[inline(always)]
    fn round(acc: u64, inp: u64) -> u64 {
        acc.wrapping_add(inp.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }
    #[inline(always)]
    fn merge(acc: u64, val: u64) -> u64 {
        (acc ^ round(0, val)).wrapping_mul(P1).wrapping_add(P4)
    }

    let len = data.len();
    let mut chunks32 = data.chunks_exact(32);
    let mut h64 = if len >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        for blk in &mut chunks32 {
            v1 = round(v1, load64(&blk[0..8]));
            v2 = round(v2, load64(&blk[8..16]));
            v3 = round(v3, load64(&blk[16..24]));
            v4 = round(v4, load64(&blk[24..32]));
        }
        let h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        merge(merge(merge(merge(h, v1), v2), v3), v4)
    } else {
        seed.wrapping_add(P5)
    };
    h64 = h64.wrapping_add(len as u64);

    let mut rem = chunks32.remainder();
    let mut chunks8 = rem.chunks_exact(8);
    for blk in &mut chunks8 {
        h64 = (h64 ^ round(0, load64(blk)))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
    }
    rem = chunks8.remainder();
    if rem.len() >= 4 {
        let v = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]) as u64;
        h64 = (h64 ^ v.wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        rem = &rem[4..];
    }
    for &b in rem {
        h64 = (h64 ^ (b as u64).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(P2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(P3);
    h64 ^ (h64 >> 32)
}

// --- LSB-first Bitstream Reader & Writer ---

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    /// Invariant: always in `0..=63`, so `word << bit_count` never overflows shift width.
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bit_count: 0 }
    }

    /// Branchless 64-bit refill: guarantees `bit_count` in `56..=63` and all bits
    /// `>= bit_count` are zero when `byte_pos + 8 <= data.len()`.
    #[inline(always)]
    fn refill_fast(&mut self) {
        let p = self.byte_pos;
        let word = u64::from_le_bytes([
            self.data[p],
            self.data[p + 1],
            self.data[p + 2],
            self.data[p + 3],
            self.data[p + 4],
            self.data[p + 5],
            self.data[p + 6],
            self.data[p + 7],
        ]);
        self.bit_buf |= word << self.bit_count;
        self.byte_pos = p + ((63 - self.bit_count) >> 3) as usize;
        self.bit_count |= 56;
        self.bit_buf &= (1u64 << self.bit_count) - 1;
    }

    #[inline(never)]
    fn refill_slow(&mut self) {
        while self.bit_count <= 55 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.byte_pos + 8 <= self.data.len() {
            self.refill_fast();
        } else {
            self.refill_slow();
        }
    }

    #[inline(always)]
    fn ensure_bits(&mut self, n: u32) -> Result<(), DecodeError> {
        if self.bit_count < n {
            self.refill();
            if self.bit_count < n {
                return Err(DecodeError::TruncatedInput);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32, DecodeError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Result<u32, DecodeError> {
        self.read_bits(1)
    }

    fn align_to_byte(&mut self) -> u32 {
        let discard = self.bit_count & 7;
        if discard > 0 {
            let pad = (self.bit_buf & ((1u64 << discard) - 1)) as u32;
            self.bit_buf >>= discard;
            self.bit_count -= discard;
            pad
        } else {
            0
        }
    }

    fn read_aligned_u16_le(&mut self) -> Result<u16, DecodeError> {
        let b0 = self.read_bits(8)? as u16;
        let b1 = self.read_bits(8)? as u16;
        Ok(b0 | (b1 << 8))
    }

    fn read_aligned_bytes_into(&mut self, mut remaining: usize, out: &mut Vec<u8>) -> Result<(), DecodeError> {
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            let end = self.byte_pos.checked_add(remaining).ok_or(DecodeError::TruncatedInput)?;
            if end > self.data.len() {
                return Err(DecodeError::TruncatedInput);
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
        }
        Ok(())
    }

    fn skip_aligned_bytes(&mut self, mut remaining: usize) -> Result<(), DecodeError> {
        let buffered = (self.bit_count >> 3) as usize;
        if remaining <= buffered {
            let drop_bits = (remaining as u32) << 3;
            self.bit_buf >>= drop_bits;
            self.bit_count -= drop_bits;
            return Ok(());
        }
        remaining -= buffered;
        let drop_bits = (buffered as u32) << 3;
        if drop_bits > 0 {
            self.bit_buf >>= drop_bits;
            self.bit_count -= drop_bits;
        }
        let end = self.byte_pos.checked_add(remaining).ok_or(DecodeError::TruncatedInput)?;
        if end > self.data.len() {
            return Err(DecodeError::TruncatedInput);
        }
        self.byte_pos = end;
        Ok(())
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_count as usize / 8)
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self { out: Vec::new(), buf: 0, bits: 0 }
    }
    fn write_lsb(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    #[cfg(test)]
    fn write_msb(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.write_lsb((val >> i) & 1, 1);
        }
    }
    fn align_zero(&mut self) {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.align_zero();
        self.out
    }
}

// --- RFC 1951 DEFLATE Decoder (Uncompressed, Fixed Huffman, Dynamic Huffman) ---

const MAX_HUFFMAN_BITS: usize = 15;
const LITLEN_FAST_BITS: usize = 9;
const DIST_FAST_BITS: usize = 8;
const CL_FAST_BITS: usize = 7;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Packed `u32` LitLen LUT flags:
/// - `0`: unassigned code (or slow-path fallback)
/// - `FLAG_LIT`: bits 0..4 = code_len, bits 8..16 = literal byte
/// - `FLAG_EOB`: bits 0..4 = code_len
/// - `FLAG_LEN`: bits 0..4 = code_len, bits 8..12 = extra_bits, bits 16..31 = LEN_BASE
/// - `FLAG_INVALID`: bits 0..4 = code_len (symbols 286..=287 / dist 30..=31)
/// - `FLAG_SUB`: bit 31 = 1, bits 16..31 = subtable offset, bits 8..12 = sub_bits, bits 0..4 = root_bits
const FLAG_LIT: u32 = 0x10;
const FLAG_EOB: u32 = 0x20;
const FLAG_LEN: u32 = 0x40;
const FLAG_INVALID: u32 = 0x80;
const FLAG_SUB: u32 = 0x8000_0000;

#[inline(always)]
const fn pack_litlen_entry(sym: u16, code_len: u32) -> u32 {
    if sym < 256 {
        FLAG_LIT | ((sym as u32) << 8) | code_len
    } else if sym == 256 {
        FLAG_EOB | code_len
    } else if sym <= 285 {
        let li = (sym - 257) as usize;
        FLAG_LEN | ((LEN_BASE[li] as u32) << 16) | ((LEN_EXTRA[li] as u32) << 8) | code_len
    } else {
        FLAG_INVALID | code_len
    }
}

/// Packed `u32` Dist LUT entry (bit 31 is always 0 since `DIST_BASE[29] = 24577 < 32768`).
#[inline(always)]
const fn pack_dist_entry(sym: u16, code_len: u32) -> u32 {
    if sym < 30 {
        let di = sym as usize;
        ((DIST_BASE[di] as u32) << 16) | ((DIST_EXTRA[di] as u32) << 8) | code_len
    } else {
        FLAG_INVALID | code_len
    }
}

const fn build_fixed_litlen_fast() -> [u32; 512] {
    let mut table = [0u32; 512];
    let mut sym = 0u16;
    while sym < 288 {
        let (code, len): (u16, u32) = if sym <= 143 {
            (0x30 + sym, 8)
        } else if sym <= 255 {
            (0x190 + (sym - 144), 9)
        } else if sym <= 279 {
            (sym - 256, 7)
        } else {
            (0xC0 + (sym - 280), 8)
        };
        let rev = code.reverse_bits() >> (16 - len);
        let entry = pack_litlen_entry(sym, len);
        let step = 1usize << len;
        let mut idx = rev as usize;
        while idx < 512 {
            table[idx] = entry;
            idx += step;
        }
        sym += 1;
    }
    table
}

const fn build_fixed_dist_fast() -> [u32; 32] {
    let mut table = [0u32; 32];
    let mut sym = 0u16;
    while sym < 32 {
        let rev = sym.reverse_bits() >> (16 - 5);
        table[rev as usize] = pack_dist_entry(sym, 5);
        sym += 1;
    }
    table
}

static FIXED_LITLEN_FAST: [u32; 512] = build_fixed_litlen_fast();
static FIXED_DIST_FAST: [u32; 32] = build_fixed_dist_fast();

/// Stack-resident code-length Huffman table (max 7 bits -> 128-entry direct LUT, zero heap allocs).
struct ClHuffman {
    fast: [u16; 1 << CL_FAST_BITS],
    fast_bits: u32,
    fast_mask: u64,
}

impl ClHuffman {
    fn from_code_lengths(lengths: &[u8; 19]) -> Result<Self, DecodeError> {
        let mut counts = [0u16; CL_FAST_BITS + 1];
        let mut max_len = 0usize;
        for &len in lengths {
            if len as usize > CL_FAST_BITS {
                return Err(DecodeError::InvalidHuffmanTable);
            }
            if len > 0 {
                counts[len as usize] += 1;
                if len as usize > max_len {
                    max_len = len as usize;
                }
            }
        }
        let (mut left, mut total) = (1i32, 0usize);
        for &c in counts.iter().skip(1) {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err(DecodeError::InvalidHuffmanTable);
            }
            total += c as usize;
        }
        if total == 0 {
            return Err(DecodeError::InvalidHuffmanTable);
        }

        let mut next_code = [0u32; CL_FAST_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=CL_FAST_BITS {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        let fast_len = 1usize << max_len;
        let mut fast = [0u16; 1 << CL_FAST_BITS];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                let c = next_code[l];
                next_code[l] += 1;
                let rev = (c as u16).reverse_bits() >> (16 - l as u32);
                let entry = ((sym as u16) << 4) | (len as u16);
                let step = 1usize << l;
                let mut idx = rev as usize;
                while idx < fast_len {
                    fast[idx] = entry;
                    idx += step;
                }
            }
        }
        Ok(Self {
            fast,
            fast_bits: max_len as u32,
            fast_mask: (fast_len - 1) as u64,
        })
    }

    #[inline(always)]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, DecodeError> {
        if reader.bit_count < self.fast_bits {
            reader.refill();
            if reader.bit_count == 0 {
                return Err(DecodeError::TruncatedInput);
            }
        }
        let entry = self.fast[(reader.bit_buf & self.fast_mask) as usize];
        if entry == 0 {
            return Err(if reader.bit_count < self.fast_bits {
                DecodeError::TruncatedInput
            } else {
                DecodeError::InvalidCode
            });
        }
        let len = (entry & 0x0F) as u32;
        if len > reader.bit_count {
            return Err(DecodeError::TruncatedInput);
        }
        reader.bit_buf >>= len;
        reader.bit_count -= len;
        Ok(entry >> 4)
    }
}

/// Stack-resident 2-level canonical Huffman table (zero heap allocations, O(1) for all 1..=15-bit codes).
/// Primary table occupies `table[0..(1 << root_bits)]`; any codes longer than `root_bits`
/// are resolved in 1 extra array load via `FLAG_SUB` secondary subtables packed right after it.
struct CanonicalHuffman<const TABLE_SIZE: usize, const ROOT_CAP: usize> {
    table: [u32; TABLE_SIZE],
    root_bits: u32,
    root_mask: u64,
}

impl<const TABLE_SIZE: usize, const ROOT_CAP: usize> CanonicalHuffman<TABLE_SIZE, ROOT_CAP> {
    fn from_code_lengths(
        lengths: &[u8],
        max_root_bits: usize,
        pack: fn(u16, u32) -> u32,
    ) -> Result<Self, DecodeError> {
        let mut counts = [0u16; MAX_HUFFMAN_BITS + 1];
        let mut max_len = 0usize;
        for &len in lengths {
            if len as usize > MAX_HUFFMAN_BITS {
                return Err(DecodeError::InvalidHuffmanTable);
            }
            if len > 0 {
                counts[len as usize] = counts[len as usize]
                    .checked_add(1)
                    .ok_or(DecodeError::InvalidHuffmanTable)?;
                if len as usize > max_len {
                    max_len = len as usize;
                }
            }
        }

        let (mut left, mut total_symbols) = (1i32, 0usize);
        for &c in counts.iter().skip(1) {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err(DecodeError::InvalidHuffmanTable);
            }
            total_symbols += c as usize;
        }
        if total_symbols == 0 {
            return Err(DecodeError::InvalidHuffmanTable);
        }

        let mut next_code = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=MAX_HUFFMAN_BITS {
            code = (code + counts[bits - 1] as u32) << 1;
            next_code[bits] = code;
        }

        let root_bits = max_len.min(max_root_bits);
        let root_len = 1usize << root_bits;
        let mut table = [0u32; TABLE_SIZE];

        if max_len <= root_bits {
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let l = len as usize;
                    let c = next_code[l];
                    next_code[l] += 1;
                    let rev = (c as u16).reverse_bits() >> (16 - l as u32);
                    let entry = pack(sym as u16, len as u32);
                    let step = 1usize << l;
                    let mut idx = rev as usize;
                    while idx < root_len {
                        table[idx] = entry;
                        idx += step;
                    }
                }
            }
        } else {
            // Pass 1: fill primary entries (len <= root_bits) and record per-prefix max sub_bits.
            let mut sub_max_bits = [0u8; ROOT_CAP];
            let mut saved_next = next_code;
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let l = len as usize;
                    let c = next_code[l];
                    next_code[l] += 1;
                    if l <= root_bits {
                        let rev = (c as u16).reverse_bits() >> (16 - l as u32);
                        let entry = pack(sym as u16, len as u32);
                        let step = 1usize << l;
                        let mut idx = rev as usize;
                        while idx < root_len {
                            table[idx] = entry;
                            idx += step;
                        }
                    } else {
                        let sub_l = (l - root_bits) as u8;
                        let prefix = (c >> sub_l) as u16;
                        let prefix_rev = (prefix.reverse_bits() >> (16 - root_bits as u32)) as usize;
                        if sub_l > sub_max_bits[prefix_rev] {
                            sub_max_bits[prefix_rev] = sub_l;
                        }
                    }
                }
            }

            // Pass 2: allocate secondary subtables right after `table[0..root_len]`.
            let mut sub_cursor = root_len;
            for prefix_rev in 0..root_len {
                let sb = sub_max_bits[prefix_rev];
                if sb > 0 {
                    let sub_len = 1usize << sb;
                    if sub_cursor + sub_len > TABLE_SIZE {
                        return Err(DecodeError::InvalidHuffmanTable);
                    }
                    table[prefix_rev] =
                        FLAG_SUB | ((sub_cursor as u32) << 16) | ((sb as u32) << 8) | (root_bits as u32);
                    sub_cursor += sub_len;
                }
            }

            // Pass 3: populate secondary subtables with normal packed entries (full `code_len = len`).
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let l = len as usize;
                    let c = saved_next[l];
                    saved_next[l] += 1;
                    if l > root_bits {
                        let sub_l = l - root_bits;
                        let prefix = (c >> sub_l) as u16;
                        let prefix_rev = (prefix.reverse_bits() >> (16 - root_bits as u32)) as usize;
                        let root_entry = table[prefix_rev];
                        let sub_off = ((root_entry >> 16) & 0x7FFF) as usize;
                        let sb = ((root_entry >> 8) & 0x0F) as usize;
                        let sub_len = 1usize << sb;
                        let suffix = (c & ((1u32 << sub_l) - 1)) as u16;
                        let suffix_rev = (suffix.reverse_bits() >> (16 - sub_l as u32)) as usize;
                        let entry = pack(sym as u16, len as u32);
                        let step = 1usize << sub_l;
                        let mut idx = suffix_rev;
                        while idx < sub_len {
                            table[sub_off + idx] = entry;
                            idx += step;
                        }
                    }
                }
            }
        }

        Ok(Self {
            table,
            root_bits: root_bits as u32,
            root_mask: (root_len - 1) as u64,
        })
    }

    /// Resolves a `u32` entry (including 2nd-level subtable lookup) given `bit_buf`.
    /// Returns `(entry, max_checked_bits)` where `max_checked_bits` is the lookup depth.
    #[inline(always)]
    fn lookup(&self, bit_buf: u64) -> (u32, u32) {
        let entry = self.table[(bit_buf & self.root_mask) as usize];
        if (entry as i32) >= 0 {
            (entry, self.root_bits)
        } else {
            let sub_off = ((entry >> 16) & 0x7FFF) as usize;
            let sb = (entry >> 8) & 0x0F;
            let sub_idx = ((bit_buf >> self.root_bits) & ((1u64 << sb) - 1)) as usize;
            (self.table[sub_off + sub_idx], self.root_bits + sb)
        }
    }

    #[inline(always)]
    fn decode_dist_tail(&self, reader: &mut BitReader<'_>) -> Result<usize, DecodeError> {
        if reader.bit_count < 15 {
            reader.refill();
            if reader.bit_count == 0 {
                return Err(DecodeError::TruncatedInput);
            }
        }
        let (entry, depth) = self.lookup(reader.bit_buf);
        if entry == 0 {
            return Err(if reader.bit_count < depth {
                DecodeError::TruncatedInput
            } else {
                DecodeError::InvalidCode
            });
        }
        let len = entry & 0x0F;
        if len > reader.bit_count {
            return Err(DecodeError::TruncatedInput);
        }
        if (entry & FLAG_INVALID) != 0 {
            return Err(DecodeError::InvalidDistance);
        }
        let extra = (entry >> 8) & 0x0F;
        let base = (entry >> 16) as usize;
        reader.bit_buf >>= len;
        reader.bit_count -= len;
        if extra == 0 {
            Ok(base)
        } else {
            Ok(base + reader.read_bits(extra)? as usize)
        }
    }
}

// Per zlib's ENOUGH_LENS/ENOUGH_DISTS theorem:
// - LitLen (<= 286 syms, root 9 bits): max total entries = 852 <= 1024 (4 KiB on stack).
// - Dist (<= 30 syms, root 8 bits): max total entries <= 384 <= 512 (2 KiB on stack).
type LitLenTable = CanonicalHuffman<1024, { 1 << LITLEN_FAST_BITS }>;
type DistTable = CanonicalHuffman<512, { 1 << DIST_FAST_BITS }>;

#[inline]
fn copy_lz77_match(out: &mut Vec<u8>, distance: usize, length: usize) {
    let start = out.len() - distance;
    if distance == 1 {
        let b = out[start];
        out.resize(out.len() + length, b);
    } else if distance >= length {
        out.extend_from_within(start..start + length);
    } else {
        out.reserve(length);
        let mut remaining = length;
        let mut chunk = distance;
        while remaining > 0 {
            let copy_len = remaining.min(chunk);
            out.extend_from_within(start..start + copy_len);
            remaining -= copy_len;
            chunk = chunk.saturating_mul(2);
        }
    }
}

fn decode_dynamic_tables(
    reader: &mut BitReader<'_>,
) -> Result<(LitLenTable, Option<DistTable>), DecodeError> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(DecodeError::InvalidHuffmanTable);
    }

    let mut cl_lengths = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lengths[idx] = reader.read_bits(3)? as u8;
    }
    let cl_table = ClHuffman::from_code_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = [0u8; 316];
    let mut filled = 0usize;
    while filled < total {
        let sym = cl_table.decode(reader)?;
        let (val, repeat) = match sym {
            0..=15 => (sym as u8, 1usize),
            16 => {
                if filled == 0 {
                    return Err(DecodeError::InvalidHuffmanTable);
                }
                (lengths[filled - 1], reader.read_bits(2)? as usize + 3)
            }
            17 => (0u8, reader.read_bits(3)? as usize + 3),
            18 => (0u8, reader.read_bits(7)? as usize + 11),
            _ => return Err(DecodeError::InvalidCode),
        };
        if filled + repeat > total {
            return Err(DecodeError::InvalidHuffmanTable);
        }
        lengths[filled..filled + repeat].fill(val);
        filled += repeat;
    }

    if lengths[256] == 0 {
        return Err(DecodeError::InvalidHuffmanTable);
    }
    let litlen = LitLenTable::from_code_lengths(&lengths[..hlit], LITLEN_FAST_BITS, pack_litlen_entry)?;
    let dist_slice = &lengths[hlit..total];
    let dist = if dist_slice.iter().all(|&l| l == 0) {
        None
    } else {
        Some(DistTable::from_code_lengths(dist_slice, DIST_FAST_BITS, pack_dist_entry)?)
    };
    Ok((litlen, dist))
}

#[inline]
fn decode_fixed_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), DecodeError> {
    // Register-local hot loop: 1 branchless refill supplies >= 56 bits;
    // literals consume 8-9 bits and full matches consume <= 31 bits.
    let data = reader.data;
    if data.len() >= 8 && max_out >= 258 {
        let fast_in_limit = data.len() - 8;
        let fast_out_limit = max_out - 258;
        let mut byte_pos = reader.byte_pos;
        let mut bit_buf = reader.bit_buf;
        let mut bit_count = reader.bit_count;

        while byte_pos <= fast_in_limit && out.len() <= fast_out_limit {
            if bit_count < 32 {
                let word = u64::from_le_bytes([
                    data[byte_pos],
                    data[byte_pos + 1],
                    data[byte_pos + 2],
                    data[byte_pos + 3],
                    data[byte_pos + 4],
                    data[byte_pos + 5],
                    data[byte_pos + 6],
                    data[byte_pos + 7],
                ]);
                bit_buf |= word << bit_count;
                byte_pos += ((63 - bit_count) >> 3) as usize;
                bit_count |= 56;
                bit_buf &= (1u64 << bit_count) - 1;
            }
            let entry = FIXED_LITLEN_FAST[(bit_buf & 0x1FF) as usize];
            let code_len = entry & 0x0F;
            if (entry & FLAG_LIT) != 0 {
                bit_buf >>= code_len;
                bit_count -= code_len;
                out.push((entry >> 8) as u8);
            } else if (entry & FLAG_LEN) != 0 {
                let extra = (entry >> 8) & 0x0F;
                let base = (entry >> 16) as usize;
                bit_buf >>= code_len;
                let length = base + ((bit_buf & ((1u64 << extra) - 1)) as usize);
                bit_buf >>= extra;
                let d_entry = FIXED_DIST_FAST[(bit_buf & 0x1F) as usize];
                if (d_entry & FLAG_INVALID) != 0 {
                    reader.byte_pos = byte_pos;
                    reader.bit_buf = bit_buf;
                    reader.bit_count = bit_count;
                    return Err(DecodeError::InvalidDistance);
                }
                let d_extra = (d_entry >> 8) & 0x0F;
                let d_base = (d_entry >> 16) as usize;
                bit_buf >>= 5;
                let distance = d_base + ((bit_buf & ((1u64 << d_extra) - 1)) as usize);
                bit_buf >>= d_extra;
                bit_count -= code_len + extra + 5 + d_extra;
                if distance == 0 || distance > out.len() {
                    reader.byte_pos = byte_pos;
                    reader.bit_buf = bit_buf;
                    reader.bit_count = bit_count;
                    return Err(DecodeError::InvalidDistance);
                }
                copy_lz77_match(out, distance, length);
            } else if (entry & FLAG_EOB) != 0 {
                bit_buf >>= code_len;
                bit_count -= code_len;
                reader.byte_pos = byte_pos;
                reader.bit_buf = bit_buf;
                reader.bit_count = bit_count;
                return Ok(());
            } else {
                reader.byte_pos = byte_pos;
                reader.bit_buf = bit_buf;
                reader.bit_count = bit_count;
                return Err(DecodeError::InvalidCode);
            }
        }
        reader.byte_pos = byte_pos;
        reader.bit_buf = bit_buf;
        reader.bit_count = bit_count;
    }

    // Exact tail loop (handles last <= 7 input bytes and exact `max_out` boundary).
    loop {
        if reader.bit_count < 9 {
            reader.refill();
            if reader.bit_count == 0 {
                return Err(DecodeError::TruncatedInput);
            }
        }
        let entry = FIXED_LITLEN_FAST[(reader.bit_buf & 0x1FF) as usize];
        let code_len = entry & 0x0F;
        if code_len > reader.bit_count {
            return Err(DecodeError::TruncatedInput);
        }
        if (entry & FLAG_LIT) != 0 {
            if out.len() >= max_out {
                return Err(DecodeError::BombDetected);
            }
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            out.push((entry >> 8) as u8);
        } else if (entry & FLAG_EOB) != 0 {
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            return Ok(());
        } else if (entry & FLAG_LEN) != 0 {
            let extra = (entry >> 8) & 0x0F;
            let base = (entry >> 16) as usize;
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            let length = base + reader.read_bits(extra)? as usize;
            if reader.bit_count < 5 {
                reader.refill();
                if reader.bit_count < 5 {
                    return Err(DecodeError::TruncatedInput);
                }
            }
            let d_entry = FIXED_DIST_FAST[(reader.bit_buf & 0x1F) as usize];
            if (d_entry & FLAG_INVALID) != 0 {
                return Err(DecodeError::InvalidDistance);
            }
            let d_extra = (d_entry >> 8) & 0x0F;
            let d_base = (d_entry >> 16) as usize;
            reader.bit_buf >>= 5;
            reader.bit_count -= 5;
            let distance = d_base + reader.read_bits(d_extra)? as usize;
            if distance == 0 || distance > out.len() {
                return Err(DecodeError::InvalidDistance);
            }
            if out.len().checked_add(length).map_or(true, |p| p > max_out) {
                return Err(DecodeError::BombDetected);
            }
            copy_lz77_match(out, distance, length);
        } else {
            return Err(DecodeError::InvalidCode);
        }
    }
}

#[inline]
fn decode_dynamic_block(
    reader: &mut BitReader<'_>,
    litlen: &LitLenTable,
    dist_table: Option<&DistTable>,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), DecodeError> {
    // Register-local 2-level LUT hot loop:
    // - Refills lazily only when `bit_count < 20` (enough for any 15-bit litlen + 5-bit len extra)
    // - For matches, refills once more only if `bit_count < 28` (15-bit dist + 13-bit dist extra)
    // - Decodes 8-10 average literals per refill, with ZERO bit-by-bit slow loops!
    let data = reader.data;
    let ll_mask = litlen.root_mask;
    let ll_root_bits = litlen.root_bits;

    if data.len() >= 8 {
        let fast_in_limit = data.len() - 8;
        let mut byte_pos = reader.byte_pos;
        let mut bit_buf = reader.bit_buf;
        let mut bit_count = reader.bit_count;

        macro_rules! refill_local {
            () => {{
                let word = u64::from_le_bytes([
                    data[byte_pos],
                    data[byte_pos + 1],
                    data[byte_pos + 2],
                    data[byte_pos + 3],
                    data[byte_pos + 4],
                    data[byte_pos + 5],
                    data[byte_pos + 6],
                    data[byte_pos + 7],
                ]);
                bit_buf |= word << bit_count;
                byte_pos += ((63 - bit_count) >> 3) as usize;
                bit_count |= 56;
                bit_buf &= (1u64 << bit_count) - 1;
            }};
        }

        if let Some(dist_t) = dist_table {
            if max_out >= 258 {
                let fast_out_limit = max_out - 258;
                let d_mask = dist_t.root_mask;
                let d_root_bits = dist_t.root_bits;
                while byte_pos <= fast_in_limit && out.len() <= fast_out_limit {
                    if bit_count < 20 {
                        refill_local!();
                    }
                    let mut entry = litlen.table[(bit_buf & ll_mask) as usize];
                    if (entry as i32) < 0 {
                        let sub_off = ((entry >> 16) & 0x7FFF) as usize;
                        let sb = (entry >> 8) & 0x0F;
                        let sub_idx = ((bit_buf >> ll_root_bits) & ((1u64 << sb) - 1)) as usize;
                        entry = litlen.table[sub_off + sub_idx];
                    }
                    if (entry & FLAG_LIT) != 0 {
                        let code_len = entry & 0x0F;
                        bit_buf >>= code_len;
                        bit_count -= code_len;
                        out.push((entry >> 8) as u8);
                    } else if (entry & FLAG_LEN) != 0 {
                        let code_len = entry & 0x0F;
                        let extra = (entry >> 8) & 0x0F;
                        let base = (entry >> 16) as usize;
                        bit_buf >>= code_len;
                        let length = base + ((bit_buf & ((1u64 << extra) - 1)) as usize);
                        bit_buf >>= extra;
                        bit_count -= code_len + extra;

                        if bit_count < 28 {
                            if byte_pos > fast_in_limit {
                                reader.byte_pos = byte_pos;
                                reader.bit_buf = bit_buf;
                                reader.bit_count = bit_count;
                                let distance = dist_t.decode_dist_tail(reader)?;
                                if distance == 0 || distance > out.len() {
                                    return Err(DecodeError::InvalidDistance);
                                }
                                copy_lz77_match(out, distance, length);
                                byte_pos = reader.byte_pos;
                                bit_buf = reader.bit_buf;
                                bit_count = reader.bit_count;
                                break;
                            }
                            refill_local!();
                        }
                        let mut d_entry = dist_t.table[(bit_buf & d_mask) as usize];
                        if (d_entry as i32) < 0 {
                            let sub_off = ((d_entry >> 16) & 0x7FFF) as usize;
                            let sb = (d_entry >> 8) & 0x0F;
                            let sub_idx = ((bit_buf >> d_root_bits) & ((1u64 << sb) - 1)) as usize;
                            d_entry = dist_t.table[sub_off + sub_idx];
                        }
                        if d_entry == 0 {
                            reader.byte_pos = byte_pos;
                            reader.bit_buf = bit_buf;
                            reader.bit_count = bit_count;
                            return Err(DecodeError::InvalidCode);
                        }
                        if (d_entry & FLAG_INVALID) != 0 {
                            reader.byte_pos = byte_pos;
                            reader.bit_buf = bit_buf;
                            reader.bit_count = bit_count;
                            return Err(DecodeError::InvalidDistance);
                        }
                        let d_len = d_entry & 0x0F;
                        let d_extra = (d_entry >> 8) & 0x0F;
                        let d_base = (d_entry >> 16) as usize;
                        bit_buf >>= d_len;
                        let distance = d_base + ((bit_buf & ((1u64 << d_extra) - 1)) as usize);
                        bit_buf >>= d_extra;
                        bit_count -= d_len + d_extra;
                        if distance == 0 || distance > out.len() {
                            reader.byte_pos = byte_pos;
                            reader.bit_buf = bit_buf;
                            reader.bit_count = bit_count;
                            return Err(DecodeError::InvalidDistance);
                        }
                        copy_lz77_match(out, distance, length);
                    } else if (entry & FLAG_EOB) != 0 {
                        let code_len = entry & 0x0F;
                        bit_buf >>= code_len;
                        bit_count -= code_len;
                        reader.byte_pos = byte_pos;
                        reader.bit_buf = bit_buf;
                        reader.bit_count = bit_count;
                        return Ok(());
                    } else {
                        reader.byte_pos = byte_pos;
                        reader.bit_buf = bit_buf;
                        reader.bit_count = bit_count;
                        return Err(DecodeError::InvalidCode);
                    }
                }
            }
        } else {
            // Literal-only dynamic block (no distance table): tightest possible loop.
            while byte_pos <= fast_in_limit && out.len() < max_out {
                if bit_count < 15 {
                    refill_local!();
                }
                let mut entry = litlen.table[(bit_buf & ll_mask) as usize];
                if (entry as i32) < 0 {
                    let sub_off = ((entry >> 16) & 0x7FFF) as usize;
                    let sb = (entry >> 8) & 0x0F;
                    let sub_idx = ((bit_buf >> ll_root_bits) & ((1u64 << sb) - 1)) as usize;
                    entry = litlen.table[sub_off + sub_idx];
                }
                if (entry & FLAG_LIT) != 0 {
                    let code_len = entry & 0x0F;
                    bit_buf >>= code_len;
                    bit_count -= code_len;
                    out.push((entry >> 8) as u8);
                } else if (entry & FLAG_EOB) != 0 {
                    let code_len = entry & 0x0F;
                    bit_buf >>= code_len;
                    bit_count -= code_len;
                    reader.byte_pos = byte_pos;
                    reader.bit_buf = bit_buf;
                    reader.bit_count = bit_count;
                    return Ok(());
                } else if (entry & FLAG_LEN) != 0 {
                    reader.byte_pos = byte_pos;
                    reader.bit_buf = bit_buf;
                    reader.bit_count = bit_count;
                    return Err(DecodeError::InvalidDistance);
                } else {
                    reader.byte_pos = byte_pos;
                    reader.bit_buf = bit_buf;
                    reader.bit_count = bit_count;
                    return Err(DecodeError::InvalidCode);
                }
            }
        }
        reader.byte_pos = byte_pos;
        reader.bit_buf = bit_buf;
        reader.bit_count = bit_count;
    }

    // Exact tail loop (handles last <= 7 input bytes and exact `max_out`).
    loop {
        if reader.bit_count < 15 {
            reader.refill();
            if reader.bit_count == 0 {
                return Err(DecodeError::TruncatedInput);
            }
        }
        let (entry, depth) = litlen.lookup(reader.bit_buf);
        if entry == 0 {
            return Err(if reader.bit_count < depth {
                DecodeError::TruncatedInput
            } else {
                DecodeError::InvalidCode
            });
        }
        let code_len = entry & 0x0F;
        if code_len > reader.bit_count {
            return Err(DecodeError::TruncatedInput);
        }
        if (entry & FLAG_LIT) != 0 {
            if out.len() >= max_out {
                return Err(DecodeError::BombDetected);
            }
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            out.push((entry >> 8) as u8);
        } else if (entry & FLAG_EOB) != 0 {
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            return Ok(());
        } else if (entry & FLAG_LEN) != 0 {
            let extra = (entry >> 8) & 0x0F;
            let base = (entry >> 16) as usize;
            reader.bit_buf >>= code_len;
            reader.bit_count -= code_len;
            let length = base + reader.read_bits(extra)? as usize;
            let distance = dist_table
                .ok_or(DecodeError::InvalidDistance)?
                .decode_dist_tail(reader)?;
            if distance == 0 || distance > out.len() {
                return Err(DecodeError::InvalidDistance);
            }
            if out.len().checked_add(length).map_or(true, |p| p > max_out) {
                return Err(DecodeError::BombDetected);
            }
            copy_lz77_match(out, distance, length);
        } else {
            return Err(DecodeError::InvalidCode);
        }
    }
}

/// Decode raw RFC 1951 DEFLATE stream, returning `(output, bytes_consumed)`.
pub fn decode_deflate_raw_with_len(
    input: &[u8],
    limits: &DecoderLimits,
    total_compressed_len: usize,
) -> Result<(Vec<u8>, usize), DecodeError> {
    let max_out = limits.effective_max_output(total_compressed_len);
    let mut reader = BitReader::new(input);
    let init_cap = input.len().saturating_mul(2).min(max_out).min(64 * 1024);
    let mut out = Vec::with_capacity(init_cap);

    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                reader.align_to_byte();
                let len = reader.read_aligned_u16_le()?;
                let nlen = reader.read_aligned_u16_le()?;
                if len != !nlen {
                    return Err(DecodeError::InvalidStoredLength);
                }
                if out.len().checked_add(len as usize).map_or(true, |p| p > max_out) {
                    return Err(DecodeError::BombDetected);
                }
                reader.read_aligned_bytes_into(len as usize, &mut out)?;
            }
            1 => decode_fixed_block(&mut reader, &mut out, max_out)?,
            2 => {
                let (litlen, dist_table) = decode_dynamic_tables(&mut reader)?;
                decode_dynamic_block(&mut reader, &litlen, dist_table.as_ref(), &mut out, max_out)?;
            }
            _ => return Err(DecodeError::InvalidBlockType),
        }
        if bfinal == 1 {
            break;
        }
    }

    reader.align_to_byte();
    Ok((out, reader.bytes_consumed()))
}

/// Decode raw RFC 1951 DEFLATE stream.
pub fn decode_deflate_raw(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    Ok(decode_deflate_raw_with_len(input, limits, input.len())?.0)
}

/// Decode RFC 1950 zlib-wrapped DEFLATE stream with Adler-32 verification.
pub fn decode_zlib(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    if input.len() < 6 {
        return Err(DecodeError::TruncatedInput);
    }
    let (cmf, flg) = (input[0], input[1]);
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((cmf as u16) * 256 + (flg as u16)) % 31 != 0 {
        return Err(DecodeError::InvalidHeader);
    }
    let payload_start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if input.len() < payload_start + 4 {
        return Err(DecodeError::TruncatedInput);
    }
    let (out, consumed) = decode_deflate_raw_with_len(&input[payload_start..], limits, input.len())?;
    let expected_adler = be_u32(input, payload_start + consumed)?;
    if adler32(&out) != expected_adler {
        return Err(DecodeError::ChecksumMismatch);
    }
    Ok(out)
}

/// Decode HTTP `deflate`: RFC 1950 zlib wrapper if valid header detected, else raw RFC 1951.
pub fn decode_deflate_auto(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    if input.len() >= 6 {
        let (cmf, flg) = (input[0], input[1]);
        if (cmf & 0x0F) == 8 && (cmf >> 4) <= 7 && ((cmf as u16) * 256 + (flg as u16)) % 31 == 0 {
            return decode_zlib(input, limits);
        }
    }
    decode_deflate_raw(input, limits)
}

// --- RFC 1952 GZIP Decoder ---

/// Decode an RFC 1952 GZIP stream with magic, flags, FHCRC, CRC-32, and ISIZE checks.
pub fn decode_gzip(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    if input.len() < 18 {
        return Err(DecodeError::TruncatedInput);
    }
    if input[0] != 0x1F || input[1] != 0x8B {
        return Err(DecodeError::InvalidMagic);
    }
    let flg = input[3];
    if input[2] != 0x08 || (flg & 0xE0) != 0 {
        return Err(DecodeError::InvalidHeader);
    }

    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        let xlen = le_u16(input, pos)? as usize;
        pos = pos.checked_add(2 + xlen).filter(|&p| p <= input.len()).ok_or(DecodeError::TruncatedInput)?;
    }
    for flag_mask in [0x08u8, 0x10u8] {
        if (flg & flag_mask) != 0 {
            while pos < input.len() && input[pos] != 0 {
                pos += 1;
            }
            if pos >= input.len() {
                return Err(DecodeError::TruncatedInput);
            }
            pos += 1;
        }
    }
    if (flg & 0x02) != 0 {
        let expected_hcrc = le_u16(input, pos)?;
        if expected_hcrc != (crc32_ieee(&input[..pos]) & 0xFFFF) as u16 {
            return Err(DecodeError::ChecksumMismatch);
        }
        pos += 2;
    }
    if pos + 8 > input.len() {
        return Err(DecodeError::TruncatedInput);
    }

    let (out, consumed) = decode_deflate_raw_with_len(&input[pos..], limits, input.len())?;
    let trailer = pos + consumed;
    let expected_crc = le_u32(input, trailer)?;
    let expected_isize = le_u32(input, trailer + 4)?;
    if crc32_ieee(&out) != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }
    if (out.len() as u32) != expected_isize {
        return Err(DecodeError::SizeMismatch);
    }
    Ok(out)
}

// --- RFC 7932 Brotli Framing Validation & Uncompressed Meta-Block Decoder ---

/// Decode an RFC 7932 Brotli stream (validates `WBITS` header and meta-block framing,
/// decodes uncompressed and metadata blocks with strict bomb guards).
pub fn decode_brotli(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    if input.is_empty() {
        return Err(DecodeError::TruncatedInput);
    }
    let max_out = limits.effective_max_output(input.len());
    let mut reader = BitReader::new(input);

    // Parse WBITS (RFC 7932 §9.1).
    if reader.read_bit()? == 1 && reader.read_bits(3)? == 0 && reader.read_bits(3)? == 1 {
        return Err(DecodeError::InvalidHeader);
    }

    let mut out = Vec::new();
    loop {
        let is_last = reader.read_bit()?;
        if is_last == 1 && reader.read_bit()? == 1 {
            break;
        }
        let mnibbles_code = reader.read_bits(2)?;
        if mnibbles_code == 3 {
            if reader.read_bit()? != 0 {
                return Err(DecodeError::InvalidHeader);
            }
            let mskipbytes = reader.read_bits(2)?;
            let mskiplen = if mskipbytes > 0 {
                reader.read_bits(mskipbytes * 8)? as usize + 1
            } else {
                0
            };
            if reader.align_to_byte() != 0 {
                return Err(DecodeError::InvalidHeader);
            }
            if mskiplen > input.len() {
                return Err(DecodeError::TruncatedInput);
            }
            reader.skip_aligned_bytes(mskiplen)?;
            if is_last == 1 {
                break;
            }
            continue;
        }

        let mnibbles = mnibbles_code + 4;
        let mlen_minus_1 = reader.read_bits(mnibbles * 4)?;
        if mnibbles > 4 && (mlen_minus_1 >> ((mnibbles - 1) * 4)) == 0 {
            return Err(DecodeError::InvalidHeader);
        }
        let mlen = mlen_minus_1 as usize + 1;
        let is_uncompressed = if is_last == 0 { reader.read_bit()? } else { 0 };
        if is_uncompressed == 1 {
            if reader.align_to_byte() != 0 {
                return Err(DecodeError::InvalidHeader);
            }
            if out.len().checked_add(mlen).map_or(true, |p| p > max_out) {
                return Err(DecodeError::BombDetected);
            }
            reader.read_aligned_bytes_into(mlen, &mut out)?;
        } else {
            return Err(DecodeError::UnsupportedEncodingFeature);
        }
        if is_last == 1 {
            break;
        }
    }

    if reader.align_to_byte() != 0 {
        return Err(DecodeError::InvalidHeader);
    }
    Ok(out)
}

// --- RFC 8878 Zstandard Framing Validation & Raw/RLE Block Decoder ---

/// RFC 8878 Zstandard frame magic number (`0xFD2FB528`, little-endian).
pub const ZSTD_MAGIC: u32 = 0xFD2F_B528;

/// Decode an RFC 8878 Zstandard stream (magic, skippable frames, header validation,
/// Raw & RLE blocks, xxHash64 content checksum, and pre-allocation bomb guards).
pub fn decode_zstd(input: &[u8], limits: &DecoderLimits) -> Result<Vec<u8>, DecodeError> {
    if input.len() < 4 {
        return Err(DecodeError::TruncatedInput);
    }
    let max_out = limits.effective_max_output(input.len());
    let (mut pos, mut out, mut decoded_any) = (0usize, Vec::new(), false);

    while pos < input.len() {
        let magic = le_u32(input, pos)?;
        pos += 4;
        if (0x184D_2A50..=0x184D_2A5F).contains(&magic) {
            let skip = le_u32(input, pos)? as usize;
            pos = pos.checked_add(4 + skip).filter(|&p| p <= input.len()).ok_or(DecodeError::TruncatedInput)?;
            continue;
        }
        if magic != ZSTD_MAGIC {
            return Err(DecodeError::InvalidMagic);
        }
        decoded_any = true;
        if pos >= input.len() {
            return Err(DecodeError::TruncatedInput);
        }
        let fhd = input[pos];
        pos += 1;

        let fcs_flag = (fhd >> 6) & 0x03;
        let single_seg = ((fhd >> 5) & 0x01) != 0;
        let checksum_flag = ((fhd >> 2) & 0x01) != 0;
        if ((fhd >> 3) & 0x01) != 0 {
            return Err(DecodeError::InvalidHeader);
        }
        if !single_seg {
            if pos >= input.len() {
                return Err(DecodeError::TruncatedInput);
            }
            pos += 1;
        }
        let dict_bytes = [0usize, 1, 2, 4][(fhd & 0x03) as usize];
        if pos + dict_bytes > input.len() {
            return Err(DecodeError::TruncatedInput);
        }
        pos += dict_bytes;

        let fcs: Option<u64> = match (fcs_flag, single_seg) {
            (0, false) => None,
            (0, true) => {
                if pos >= input.len() {
                    return Err(DecodeError::TruncatedInput);
                }
                let v = input[pos] as u64;
                pos += 1;
                Some(v)
            }
            (1, _) => {
                let v = le_u16(input, pos)? as u64 + 256;
                pos += 2;
                Some(v)
            }
            (2, _) => {
                let v = le_u32(input, pos)? as u64;
                pos += 4;
                Some(v)
            }
            _ => {
                let v = le_u64(input, pos)?;
                pos += 8;
                Some(v)
            }
        };

        // Bomb guard BEFORE decoding blocks if Frame_Content_Size is declared.
        if let Some(declared) = fcs {
            let n = usize::try_from(declared).map_err(|_| DecodeError::BombDetected)?;
            if out.len().checked_add(n).map_or(true, |p| p > max_out) {
                return Err(DecodeError::BombDetected);
            }
            out.reserve(n.min(64 * 1024));
        }

        let frame_start = out.len();
        loop {
            if pos + 3 > input.len() {
                return Err(DecodeError::TruncatedInput);
            }
            let bh = (input[pos] as u32) | ((input[pos + 1] as u32) << 8) | ((input[pos + 2] as u32) << 16);
            pos += 3;
            let (last_block, block_type, block_size) = ((bh & 1) != 0, (bh >> 1) & 3, (bh >> 3) as usize);
            match block_type {
                0 => {
                    if pos.checked_add(block_size).map_or(true, |e| e > input.len()) {
                        return Err(DecodeError::TruncatedInput);
                    }
                    if out.len().checked_add(block_size).map_or(true, |p| p > max_out) {
                        return Err(DecodeError::BombDetected);
                    }
                    out.extend_from_slice(&input[pos..pos + block_size]);
                    pos += block_size;
                }
                1 => {
                    if pos >= input.len() {
                        return Err(DecodeError::TruncatedInput);
                    }
                    let byte = input[pos];
                    pos += 1;
                    let projected = out.len().checked_add(block_size).ok_or(DecodeError::BombDetected)?;
                    if projected > max_out {
                        return Err(DecodeError::BombDetected);
                    }
                    out.resize(projected, byte);
                }
                2 => return Err(DecodeError::UnsupportedEncodingFeature),
                _ => return Err(DecodeError::InvalidBlockType),
            }
            if last_block {
                break;
            }
        }

        let frame_slice = &out[frame_start..];
        if let Some(expected_fcs) = fcs {
            if frame_slice.len() as u64 != expected_fcs {
                return Err(DecodeError::SizeMismatch);
            }
        }
        if checksum_flag {
            let expected_hash = le_u32(input, pos)?;
            pos += 4;
            if (xxhash64(frame_slice, 0) & 0xFFFF_FFFF) as u32 != expected_hash {
                return Err(DecodeError::ChecksumMismatch);
            }
        }
    }

    if !decoded_any {
        return Err(DecodeError::InvalidMagic);
    }
    Ok(out)
}

// --- Lightweight Encoders (for round-trip & framing utilities) ---

/// Encode data into RFC 1951 stored (uncompressed) DEFLATE blocks.
pub fn encode_deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        return out;
    }
    let mut offset = 0;
    while offset < data.len() {
        let len = (data.len() - offset).min(65535);
        out.push(if offset + len == data.len() { 0x01 } else { 0x00 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + len]);
        offset += len;
    }
    out
}

/// Wrap raw data into an RFC 1952 GZIP stream (using stored DEFLATE blocks).
pub fn encode_gzip_stored(data: &[u8]) -> Vec<u8> {
    wrap_gzip_from_deflate(&encode_deflate_stored(data), data)
}

/// Wrap an already-encoded raw DEFLATE stream in an RFC 1952 GZIP container.
pub fn wrap_gzip_from_deflate(deflate_payload: &[u8], original: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(18 + deflate_payload.len());
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    out.extend_from_slice(deflate_payload);
    out.extend_from_slice(&crc32_ieee(original).to_le_bytes());
    out.extend_from_slice(&(original.len() as u32).to_le_bytes());
    out
}

/// Wrap an already-encoded raw DEFLATE stream in an RFC 1950 zlib container.
pub fn wrap_zlib_from_deflate(deflate_payload: &[u8], original: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + deflate_payload.len());
    out.extend_from_slice(&[0x78, 0x9C]);
    out.extend_from_slice(deflate_payload);
    out.extend_from_slice(&adler32(original).to_be_bytes());
    out
}

/// Encode raw bytes as a valid RFC 7932 Brotli stream using uncompressed meta-blocks.
pub fn encode_brotli_uncompressed(data: &[u8]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_lsb(0, 1); // WBITS = 16
    let mut pos = 0usize;
    while pos < data.len() {
        let len = (data.len() - pos).min(65536);
        w.write_lsb(0, 1); // ISLAST = 0
        w.write_lsb(0, 2); // MNIBBLES = 4
        w.write_lsb((len - 1) as u32, 16);
        w.write_lsb(1, 1); // ISUNCOMPRESSED = 1
        w.align_zero();
        w.out.extend_from_slice(&data[pos..pos + len]);
        pos += len;
    }
    w.write_lsb(1, 1); // ISLAST = 1
    w.write_lsb(1, 1); // ISLASTEMPTY = 1
    w.finish()
}

/// Encode raw bytes as a valid RFC 8878 Zstandard frame using Raw blocks + optional xxHash64.
pub fn encode_zstd_raw(data: &[u8], with_checksum: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    out.push((2 << 6) | (1 << 5) | if with_checksum { 1 << 2 } else { 0 });
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
    } else {
        let mut pos = 0usize;
        while pos < data.len() {
            let len = (data.len() - pos).min(128 * 1024);
            let bh: u32 = ((len as u32) << 3) | if pos + len == data.len() { 1 } else { 0 };
            out.extend_from_slice(&[bh as u8, (bh >> 8) as u8, (bh >> 16) as u8]);
            out.extend_from_slice(&data[pos..pos + len]);
            pos += len;
        }
    }
    if with_checksum {
        out.extend_from_slice(&((xxhash64(data, 0) & 0xFFFF_FFFF) as u32).to_le_bytes());
    }
    out
}

// ============================================================================
// Part 2: RFC 9110 `Range` & `206 Partial Content` Engine
// ============================================================================

/// Unresolved byte range specifier parsed from an HTTP `Range` header (RFC 9110 §14.1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeSpec {
    FromTo { start: u64, end: u64 },
    From { start: u64 },
    Suffix { length: u64 },
}

/// Resolved inclusive byte range `[start, end]` (`start <= end`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn new(start: u64, end: u64) -> Result<Self, RangeError> {
        if start > end {
            return Err(RangeError::InvalidSyntax);
        }
        Ok(Self { start, end })
    }

    #[inline]
    pub fn len(&self) -> u64 {
        (self.end - self.start).saturating_add(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Resolve a [`RangeSpec`] against a known resource `total_len`.
    pub fn resolve(spec: RangeSpec, total_len: u64) -> Result<Self, RangeError> {
        if total_len == 0 {
            return Err(RangeError::Unsatisfiable);
        }
        let last = total_len - 1;
        match spec {
            RangeSpec::FromTo { start, end } => {
                if start > end {
                    Err(RangeError::InvalidSyntax)
                } else if start >= total_len {
                    Err(RangeError::Unsatisfiable)
                } else {
                    Ok(Self { start, end: end.min(last) })
                }
            }
            RangeSpec::From { start } => {
                if start >= total_len {
                    Err(RangeError::Unsatisfiable)
                } else {
                    Ok(Self { start, end: last })
                }
            }
            RangeSpec::Suffix { length } => {
                if length == 0 {
                    Err(RangeError::Unsatisfiable)
                } else {
                    Ok(Self { start: total_len.saturating_sub(length), end: last })
                }
            }
        }
    }
}

/// Errors returned by HTTP `Range` / `Content-Range` parsing and chunk reassembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeError {
    InvalidUnit,
    InvalidSyntax,
    Unsatisfiable,
    LengthMismatch,
    TotalLengthMismatch,
    MemoryLimitExceeded,
}

/// Parse an HTTP `Range` request header (e.g. `"bytes=0-499, 500-, -100"`).
pub fn parse_range_header(header: &str) -> Result<Vec<RangeSpec>, RangeError> {
    let (unit, set) = header.trim().split_once('=').ok_or(RangeError::InvalidSyntax)?;
    if !unit.trim().eq_ignore_ascii_case("bytes") {
        return Err(RangeError::InvalidUnit);
    }
    let mut specs = Vec::new();
    for raw in set.split(',') {
        let part = raw.trim();
        let (l, r) = part.split_once('-').ok_or(RangeError::InvalidSyntax)?;
        let (l, r) = (l.trim(), r.trim());
        match (l.is_empty(), r.is_empty()) {
            (true, true) => return Err(RangeError::InvalidSyntax),
            (true, false) => specs.push(RangeSpec::Suffix {
                length: r.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?,
            }),
            (false, true) => specs.push(RangeSpec::From {
                start: l.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?,
            }),
            (false, false) => {
                let start = l.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?;
                let end = r.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?;
                if start > end {
                    return Err(RangeError::InvalidSyntax);
                }
                specs.push(RangeSpec::FromTo { start, end });
            }
        }
    }
    if specs.is_empty() { Err(RangeError::InvalidSyntax) } else { Ok(specs) }
}

/// Resolve parsed [`RangeSpec`]s against `total_len` (`416` if none satisfiable).
pub fn resolve_byte_ranges(specs: &[RangeSpec], total_len: u64) -> Result<Vec<ByteRange>, RangeError> {
    let mut resolved = Vec::new();
    for &spec in specs {
        match ByteRange::resolve(spec, total_len) {
            Ok(r) => resolved.push(r),
            Err(RangeError::Unsatisfiable) => {}
            Err(e) => return Err(e),
        }
    }
    if resolved.is_empty() { Err(RangeError::Unsatisfiable) } else { Ok(resolved) }
}

/// Parsed HTTP `Content-Range` header value (RFC 9110 §14.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentRange {
    Satisfied { range: ByteRange, complete_length: Option<u64> },
    Unsatisfied { complete_length: u64 },
}

/// Format a [`ContentRange`] as an RFC 9110 `Content-Range` header value.
pub fn format_content_range(cr: &ContentRange) -> String {
    match cr {
        ContentRange::Satisfied { range, complete_length: Some(total) } => {
            format!("bytes {}-{}/{}", range.start, range.end, total)
        }
        ContentRange::Satisfied { range, complete_length: None } => {
            format!("bytes {}-{}/*", range.start, range.end)
        }
        ContentRange::Unsatisfied { complete_length } => format!("bytes */{}", complete_length),
    }
}

/// Parse an RFC 9110 `Content-Range` header value.
pub fn parse_content_range(header: &str) -> Result<ContentRange, RangeError> {
    let (unit, rest) = header.trim().split_once(' ').ok_or(RangeError::InvalidSyntax)?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return Err(RangeError::InvalidUnit);
    }
    let (range_part, total_part) = rest.trim().split_once('/').ok_or(RangeError::InvalidSyntax)?;
    let (range_part, total_part) = (range_part.trim(), total_part.trim());
    if range_part == "*" {
        let complete_length = total_part.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?;
        return Ok(ContentRange::Unsatisfied { complete_length });
    }
    let (s, e) = range_part.split_once('-').ok_or(RangeError::InvalidSyntax)?;
    let range = ByteRange::new(
        s.trim().parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?,
        e.trim().parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?,
    )?;
    let complete_length = if total_part == "*" {
        None
    } else {
        let total = total_part.parse::<u64>().map_err(|_| RangeError::InvalidSyntax)?;
        if range.end >= total {
            return Err(RangeError::InvalidSyntax);
        }
        Some(total)
    };
    Ok(ContentRange::Satisfied { range, complete_length })
}

/// Sparse `206 Partial Content` chunk reassembler for streaming media and resumable downloads.
#[derive(Clone, Debug)]
pub struct RangeAssembler {
    total_length: Option<u64>,
    max_total_bytes: usize,
    stored_bytes: usize,
    chunks: BTreeMap<u64, Vec<u8>>,
}

impl RangeAssembler {
    pub fn new(total_length: Option<u64>, max_total_bytes: usize) -> Self {
        Self { total_length, max_total_bytes, stored_bytes: 0, chunks: BTreeMap::new() }
    }

    pub fn total_length(&self) -> Option<u64> {
        self.total_length
    }

    pub fn received_bytes(&self) -> u64 {
        self.stored_bytes as u64
    }

    /// Insert a `206 Partial Content` chunk validated against its `Content-Range` header.
    pub fn insert_chunk(&mut self, cr: &ContentRange, data: &[u8]) -> Result<(), RangeError> {
        match *cr {
            ContentRange::Unsatisfied { .. } => Err(RangeError::Unsatisfiable),
            ContentRange::Satisfied { range, complete_length } => {
                if (range.end - range.start).checked_add(1) != Some(data.len() as u64) {
                    return Err(RangeError::LengthMismatch);
                }
                if let Some(total) = complete_length {
                    if let Some(existing) = self.total_length {
                        if existing != total {
                            return Err(RangeError::TotalLengthMismatch);
                        }
                    } else {
                        self.total_length = Some(total);
                    }
                }
                self.insert_range(range.start, data)
            }
        }
    }

    /// Insert bytes at `start`, merging any overlapping or adjacent intervals.
    pub fn insert_range(&mut self, start: u64, data: &[u8]) -> Result<(), RangeError> {
        if data.is_empty() {
            return Ok(());
        }
        let new_end = start.checked_add(data.len() as u64).ok_or(RangeError::InvalidSyntax)?;
        if let Some(total) = self.total_length {
            if new_end > total {
                return Err(RangeError::InvalidSyntax);
            }
        }

        // Because stored chunks are strictly non-overlapping and non-adjacent, at most one
        // chunk with key <= `start` can overlap or touch `start`.
        let prev_key = self
            .chunks
            .range(..=start)
            .next_back()
            .and_then(|(&k, v)| {
                let v_end = k + v.len() as u64;
                if v_end >= start { Some((k, v.len(), v_end)) } else { None }
            });

        if let Some((pk, prev_len, prev_end)) = prev_key {
            let right_range = (
                core::ops::Bound::Excluded(pk),
                core::ops::Bound::Included(new_end),
            );
            // Fast path: no right-side chunks overlap or touch `new_end` (covers sequential
            // 206 appends, tail overlaps, and fully-contained overwrites in O(data.len())).
            if self.chunks.range(right_range).next().is_none() {
                let merge_end = prev_end.max(new_end);
                let merged_len = usize::try_from(merge_end - pk)
                    .map_err(|_| RangeError::MemoryLimitExceeded)?;
                let projected = (self.stored_bytes - prev_len)
                    .checked_add(merged_len)
                    .ok_or(RangeError::MemoryLimitExceeded)?;
                if projected > self.max_total_bytes {
                    return Err(RangeError::MemoryLimitExceeded);
                }
                if let Some(prev) = self.chunks.get_mut(&pk) {
                    let new_off = (start - pk) as usize;
                    if new_off == prev.len() {
                        prev.extend_from_slice(data);
                    } else {
                        let overlap = prev.len().saturating_sub(new_off).min(data.len());
                        prev[new_off..new_off + overlap].copy_from_slice(&data[..overlap]);
                        if overlap < data.len() {
                            prev.extend_from_slice(&data[overlap..]);
                        }
                    }
                }
                self.stored_bytes = projected;
                return Ok(());
            }

            // Bridging path: `prev` merges with one or more right chunks through `data`.
            let mut right_keys = Vec::new();
            let mut existing_bytes = prev_len;
            let mut merge_end = prev_end.max(new_end);
            for (&k, v) in self.chunks.range(right_range) {
                right_keys.push(k);
                existing_bytes += v.len();
                merge_end = merge_end.max(k + v.len() as u64);
            }
            let merged_len = usize::try_from(merge_end - pk)
                .map_err(|_| RangeError::MemoryLimitExceeded)?;
            let projected = (self.stored_bytes - existing_bytes)
                .checked_add(merged_len)
                .ok_or(RangeError::MemoryLimitExceeded)?;
            if projected > self.max_total_bytes {
                return Err(RangeError::MemoryLimitExceeded);
            }

            // Every right chunk except possibly the last is fully covered by `[start, new_end)`.
            let mut tail_chunk: Option<(u64, Vec<u8>)> = None;
            let last_idx = right_keys.len() - 1;
            for (i, k) in right_keys.into_iter().enumerate() {
                if let Some(buf) = self.chunks.remove(&k) {
                    if i == last_idx && k + buf.len() as u64 > new_end {
                        tail_chunk = Some((k, buf));
                    }
                }
            }
            if let Some(prev) = self.chunks.get_mut(&pk) {
                let new_off = (start - pk) as usize;
                prev.truncate(new_off);
                prev.extend_from_slice(data);
                if let Some((last_k, last_buf)) = tail_chunk {
                    let tail_off = (new_end - last_k) as usize;
                    prev.extend_from_slice(&last_buf[tail_off..]);
                }
            }
            self.stored_bytes = projected;
            return Ok(());
        }

        // No overlapping/adjacent chunk to the left (`pk <= start`).
        if self.chunks.range(start..=new_end).next().is_none() {
            let projected = self
                .stored_bytes
                .checked_add(data.len())
                .ok_or(RangeError::MemoryLimitExceeded)?;
            if projected > self.max_total_bytes {
                return Err(RangeError::MemoryLimitExceeded);
            }
            self.chunks.insert(start, data.to_vec());
            self.stored_bytes = projected;
            return Ok(());
        }

        let mut right_keys = Vec::new();
        let mut existing_bytes = 0usize;
        let mut merge_end = new_end;
        for (&k, v) in self.chunks.range(start..=new_end) {
            right_keys.push(k);
            existing_bytes += v.len();
            merge_end = merge_end.max(k + v.len() as u64);
        }
        let merged_len = usize::try_from(merge_end - start)
            .map_err(|_| RangeError::MemoryLimitExceeded)?;
        let projected = (self.stored_bytes - existing_bytes)
            .checked_add(merged_len)
            .ok_or(RangeError::MemoryLimitExceeded)?;
        if projected > self.max_total_bytes {
            return Err(RangeError::MemoryLimitExceeded);
        }

        let mut tail_chunk: Option<(u64, Vec<u8>)> = None;
        let last_idx = right_keys.len() - 1;
        for (i, k) in right_keys.into_iter().enumerate() {
            if let Some(buf) = self.chunks.remove(&k) {
                if i == last_idx && k + buf.len() as u64 > new_end {
                    tail_chunk = Some((k, buf));
                }
            }
        }
        let mut merged = Vec::with_capacity(merged_len);
        merged.extend_from_slice(data);
        if let Some((last_k, last_buf)) = tail_chunk {
            let tail_off = (new_end - last_k) as usize;
            merged.extend_from_slice(&last_buf[tail_off..]);
        }
        self.chunks.insert(start, merged);
        self.stored_bytes = projected;
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        match self.total_length {
            None => false,
            Some(0) => true,
            Some(total) => self.chunks.get(&0).map_or(false, |b| b.len() as u64 == total),
        }
    }

    pub fn missing_ranges(&self) -> Vec<ByteRange> {
        let Some(total) = self.total_length.filter(|&t| t > 0) else {
            return Vec::new();
        };
        let (mut missing, mut cursor) = (Vec::new(), 0u64);
        for (&start, buf) in &self.chunks {
            if start > cursor {
                missing.push(ByteRange { start: cursor, end: start - 1 });
            }
            cursor = cursor.max(start + buf.len() as u64);
        }
        if cursor < total {
            missing.push(ByteRange { start: cursor, end: total - 1 });
        }
        missing
    }

    pub fn assemble(&self) -> Option<Vec<u8>> {
        if !self.is_complete() {
            return None;
        }
        match self.total_length {
            Some(0) => Some(Vec::new()),
            Some(_) => self.chunks.get(&0).cloned(),
            None => None,
        }
    }

    pub fn read_at(&self, offset: u64, len: usize) -> Option<&[u8]> {
        if len == 0 {
            return Some(&[]);
        }
        let (&start, buf) = self.chunks.range(..=offset).next_back()?;
        let rel = usize::try_from(offset - start).ok()?;
        let end = rel.checked_add(len)?;
        if end <= buf.len() { Some(&buf[rel..end]) } else { None }
    }
}

// ============================================================================
// Part 3: RFC 9111 HTTP Cache
// ============================================================================

/// Parsed HTTP `Cache-Control` directives (RFC 9111 §5.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheControl {
    pub max_age: Option<u64>,
    pub s_maxage: Option<u64>,
    pub no_store: bool,
    pub no_cache: bool,
    pub must_revalidate: bool,
    pub immutable: bool,
    pub stale_while_revalidate: Option<u64>,
    pub public: bool,
    pub private: bool,
}

impl CacheControl {
    /// Parse a `Cache-Control` header value (case-insensitive, supports quoted values).
    pub fn parse(header: &str) -> Self {
        let mut cc = Self::default();
        cc.parse_into(header);
        cc
    }

    /// Zero-allocation parser that merges directives from `header` into `self`.
    fn parse_into(&mut self, header: &str) {
        let bytes = header.as_bytes();
        let (mut in_quotes, mut escaped, mut start) = (false, false, 0usize);
        for (i, &b) in bytes.iter().enumerate() {
            if escaped {
                escaped = false;
            } else if b == b'\\' && in_quotes {
                escaped = true;
            } else if b == b'"' {
                in_quotes = !in_quotes;
            } else if b == b',' && !in_quotes {
                self.apply_directive(&header[start..i]);
                start = i + 1;
            }
        }
        self.apply_directive(&header[start..]);
    }

    #[inline]
    fn apply_directive(&mut self, raw: &str) {
        let token = raw.trim();
        if token.is_empty() {
            return;
        }
        let (name, val) = match token.split_once('=') {
            Some((n, v)) => (n.trim(), Some(unquote(v.trim()))),
            None => (token, None),
        };
        match name.len() {
            6 if name.eq_ignore_ascii_case("public") => self.public = true,
            7 => {
                if name.eq_ignore_ascii_case("max-age") {
                    self.max_age = val.and_then(|s| s.parse().ok()).or(self.max_age);
                } else if name.eq_ignore_ascii_case("private") {
                    self.private = true;
                }
            }
            8 => {
                if name.eq_ignore_ascii_case("no-store") {
                    self.no_store = true;
                } else if name.eq_ignore_ascii_case("no-cache") {
                    self.no_cache = true;
                } else if name.eq_ignore_ascii_case("s-maxage") {
                    self.s_maxage = val.and_then(|s| s.parse().ok()).or(self.s_maxage);
                }
            }
            9 if name.eq_ignore_ascii_case("immutable") => self.immutable = true,
            15 if name.eq_ignore_ascii_case("must-revalidate") => self.must_revalidate = true,
            22 if name.eq_ignore_ascii_case("stale-while-revalidate") => {
                self.stale_while_revalidate =
                    val.and_then(|s| s.parse().ok()).or(self.stale_while_revalidate);
            }
            _ => {}
        }
    }
}

fn unquote(v: &str) -> &str {
    if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') { &v[1..v.len() - 1] } else { v }
}

/// Stored HTTP response representation inside [`HttpCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub etag: Option<String>,
    pub last_modified: Option<String>,
    pub cache_control: CacheControl,
    pub vary_headers: Vec<String>,
    pub stored_at_secs: u64,
    pub age_secs: u64,
}

impl CachedResponse {
    /// Build a [`CachedResponse`] by extracting `Cache-Control`, `ETag`, `Last-Modified`, `Vary`, and `Age`.
    pub fn from_response(
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        stored_at_secs: u64,
    ) -> Self {
        let mut cache_control = CacheControl::default();
        let mut etag = None;
        let mut last_modified = None;
        let mut vary_headers: Vec<String> = Vec::new();
        let mut age_secs = 0u64;
        for (k, v) in &headers {
            match k.len() {
                3 if k.eq_ignore_ascii_case("age") => {
                    if let Ok(a) = v.trim().parse::<u64>() {
                        age_secs = a;
                    }
                }
                4 => {
                    if k.eq_ignore_ascii_case("etag") {
                        etag = Some(v.trim().to_string());
                    } else if k.eq_ignore_ascii_case("vary") {
                        for f in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                            if !vary_headers.iter().any(|e| e.eq_ignore_ascii_case(f)) {
                                vary_headers.push(f.to_ascii_lowercase());
                            }
                        }
                    }
                }
                13 => {
                    if k.eq_ignore_ascii_case("cache-control") {
                        cache_control.parse_into(v);
                    } else if k.eq_ignore_ascii_case("last-modified") {
                        last_modified = Some(v.trim().to_string());
                    }
                }
                _ => {}
            }
        }
        if vary_headers.len() > 1 {
            vary_headers.sort();
        }
        Self {
            status,
            headers,
            body,
            etag,
            last_modified,
            cache_control,
            vary_headers,
            stored_at_secs,
            age_secs,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.body.len()
            + self.headers.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>()
            + self.vary_headers.iter().map(String::len).sum::<usize>()
            + self.etag.as_ref().map_or(0, String::len)
            + self.last_modified.as_ref().map_or(0, String::len)
    }
}

/// Result of querying [`HttpCache::lookup`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheLookup {
    Fresh { response: CachedResponse, current_age_secs: u64 },
    StaleWhileRevalidate { response: CachedResponse, etag: Option<String>, last_modified: Option<String> },
    RevalidateWithEtag { etag: String, last_modified: Option<String>, stale: CachedResponse },
    Miss,
}

impl CacheLookup {
    /// Build conditional request headers (`If-None-Match`, `If-Modified-Since`) for revalidation.
    pub fn conditional_request_headers(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        match self {
            Self::RevalidateWithEtag { etag, last_modified, .. } => {
                out.push(("If-None-Match".into(), etag.clone()));
                if let Some(lm) = last_modified {
                    out.push(("If-Modified-Since".into(), lm.clone()));
                }
            }
            Self::StaleWhileRevalidate { etag, last_modified, .. } => {
                if let Some(e) = etag {
                    out.push(("If-None-Match".into(), e.clone()));
                }
                if let Some(lm) = last_modified {
                    out.push(("If-Modified-Since".into(), lm.clone()));
                }
            }
            Self::Fresh { .. } | Self::Miss => {}
        }
        out
    }
}

const NONE: usize = usize::MAX;

#[inline]
fn hash_url(url: &str) -> u64 {
    // FNV-1a 64-bit with SplitMix64 avalanche finalizer (pure safe #![no_std]).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in url.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn vary_pairs_match(vary_pairs: &[(String, String)], req_headers: &[(String, String)]) -> bool {
    for (name, expected) in vary_pairs {
        let mut rem = expected.as_bytes();
        let mut first = true;
        for (rk, rv) in req_headers {
            if !rk.eq_ignore_ascii_case(name) {
                continue;
            }
            if !first {
                if !rem.starts_with(b", ") {
                    return false;
                }
                rem = &rem[2..];
            }
            first = false;
            let trimmed = rv.trim().as_bytes();
            if !rem.starts_with(trimmed) {
                return false;
            }
            rem = &rem[trimmed.len()..];
        }
        if !rem.is_empty() {
            return false;
        }
    }
    true
}

#[derive(Clone, Debug)]
struct CacheSlot {
    url: String,
    url_hash: u64,
    vary_pairs: Vec<(String, String)>,
    response: CachedResponse,
    /// Tick at which this entry was stored (breaks ties between equal `stored_at_secs`).
    stored_tick: u64,
    byte_size: usize,
    lru_prev: usize,
    lru_next: usize,
    bucket_prev: usize,
    bucket_next: usize,
}

impl CacheSlot {
    #[inline]
    fn key_byte_size(&self) -> usize {
        self.url.len() + self.vary_pairs.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>()
    }
}

/// RFC 9111 HTTP Cache with `Vary` isolation, `ETag` `304` revalidation, and byte-capped O(1) LRU.
#[derive(Clone, Debug)]
pub struct HttpCache {
    max_bytes: usize,
    current_bytes: usize,
    is_shared: bool,
    tick: u64,
    evictions: u64,
    live_count: usize,
    slots: Vec<Option<CacheSlot>>,
    free_slots: Vec<usize>,
    buckets: Vec<usize>,
    lru_head: usize,
    lru_tail: usize,
}

impl HttpCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            current_bytes: 0,
            is_shared: false,
            tick: 0,
            evictions: 0,
            live_count: 0,
            slots: Vec::new(),
            free_slots: Vec::new(),
            buckets: Vec::new(),
            lru_head: NONE,
            lru_tail: NONE,
        }
    }

    pub fn new_shared(max_bytes: usize) -> Self {
        Self { is_shared: true, ..Self::new(max_bytes) }
    }

    pub fn current_bytes(&self) -> usize { self.current_bytes }
    pub fn len(&self) -> usize { self.live_count }
    pub fn is_empty(&self) -> bool { self.live_count == 0 }
    pub fn evictions(&self) -> u64 { self.evictions }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn extract_vary_pairs(vary_headers: &[String], req_headers: &[(String, String)]) -> Vec<(String, String)> {
        if vary_headers.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(vary_headers.len());
        for name in vary_headers {
            let mut joined = String::new();
            let mut first = true;
            for (rk, rv) in req_headers {
                if rk.eq_ignore_ascii_case(name) {
                    if !first {
                        joined.push_str(", ");
                    }
                    first = false;
                    joined.push_str(rv.trim());
                }
            }
            out.push((name.clone(), joined));
        }
        out
    }

    #[inline]
    fn lru_unlink(&mut self, idx: usize) {
        let (prev, next) = match self.slots[idx].as_mut() {
            Some(s) => {
                let pair = (s.lru_prev, s.lru_next);
                s.lru_prev = NONE;
                s.lru_next = NONE;
                pair
            }
            None => return,
        };
        if prev != NONE {
            if let Some(p) = self.slots[prev].as_mut() {
                p.lru_next = next;
            }
        } else {
            self.lru_head = next;
        }
        if next != NONE {
            if let Some(n) = self.slots[next].as_mut() {
                n.lru_prev = prev;
            }
        } else {
            self.lru_tail = prev;
        }
    }

    #[inline]
    fn lru_push_back(&mut self, idx: usize) {
        let tail = self.lru_tail;
        if let Some(s) = self.slots[idx].as_mut() {
            s.lru_prev = tail;
            s.lru_next = NONE;
        }
        if tail != NONE {
            if let Some(t) = self.slots[tail].as_mut() {
                t.lru_next = idx;
            }
        } else {
            self.lru_head = idx;
        }
        self.lru_tail = idx;
    }

    #[inline]
    fn lru_touch(&mut self, idx: usize) {
        if self.lru_tail != idx {
            self.lru_unlink(idx);
            self.lru_push_back(idx);
        }
    }

    #[inline]
    fn bucket_link(&mut self, idx: usize, bucket: usize) {
        let head = self.buckets[bucket];
        if let Some(s) = self.slots[idx].as_mut() {
            s.bucket_prev = NONE;
            s.bucket_next = head;
        }
        if head != NONE {
            if let Some(h) = self.slots[head].as_mut() {
                h.bucket_prev = idx;
            }
        }
        self.buckets[bucket] = idx;
    }

    #[inline]
    fn bucket_unlink(&mut self, idx: usize, bucket: usize) {
        let (prev, next) = match self.slots[idx].as_mut() {
            Some(s) => {
                let pair = (s.bucket_prev, s.bucket_next);
                s.bucket_prev = NONE;
                s.bucket_next = NONE;
                pair
            }
            None => return,
        };
        if prev != NONE {
            if let Some(p) = self.slots[prev].as_mut() {
                p.bucket_next = next;
            }
        } else {
            self.buckets[bucket] = next;
        }
        if next != NONE {
            if let Some(n) = self.slots[next].as_mut() {
                n.bucket_prev = prev;
            }
        }
    }

    fn ensure_bucket_capacity(&mut self) {
        if self.buckets.is_empty() {
            self.buckets.resize(16, NONE);
            return;
        }
        if (self.live_count + 1) * 4 <= self.buckets.len() * 3 {
            return;
        }
        let new_cap = self.buckets.len() * 2;
        self.buckets = vec![NONE; new_cap];
        let mask = new_cap - 1;
        let mut cur = self.lru_head;
        while cur != NONE {
            let (next, h) = match self.slots[cur].as_ref() {
                Some(s) => (s.lru_next, s.url_hash),
                None => break,
            };
            self.bucket_link(cur, (h as usize) & mask);
            cur = next;
        }
    }

    fn remove_slot(&mut self, idx: usize) -> Option<CacheSlot> {
        let url_hash = self.slots[idx].as_ref()?.url_hash;
        let bucket = (url_hash as usize) & (self.buckets.len() - 1);
        self.lru_unlink(idx);
        self.bucket_unlink(idx, bucket);
        let removed = self.slots[idx].take()?;
        self.live_count -= 1;
        self.current_bytes = self.current_bytes.saturating_sub(removed.byte_size);
        self.free_slots.push(idx);
        Some(removed)
    }

    fn evict_lru_until(&mut self, needed_free: usize) {
        while self.current_bytes.saturating_add(needed_free) > self.max_bytes {
            let victim = self.lru_head;
            if victim == NONE {
                break;
            }
            if self.remove_slot(victim).is_some() {
                self.evictions += 1;
            }
        }
    }

    fn has_authorization(req_headers: &[(String, String)]) -> bool {
        req_headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("authorization"))
    }

    /// RFC 9111 section 3.5: a shared cache may keep a response to an authenticated request only
    /// when `public`, `s-maxage` or `must-revalidate` explicitly allows it.
    fn shared_auth_ok(cc: &CacheControl) -> bool {
        cc.public || cc.s_maxage.is_some() || cc.must_revalidate
    }

    fn find_exact_slot(&self, url: &str, url_hash: u64, vary_pairs: &[(String, String)]) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        let mut cur = self.buckets[(url_hash as usize) & (self.buckets.len() - 1)];
        while cur != NONE {
            let Some(slot) = self.slots[cur].as_ref() else { break };
            if slot.url_hash == url_hash && slot.url == url && slot.vary_pairs == vary_pairs {
                return Some(cur);
            }
            cur = slot.bucket_next;
        }
        None
    }

    /// Store a response. Refuses `no-store`, `private` (in shared caches), authenticated responses
    /// a shared cache may not keep, `Vary: *`, or oversized items.
    pub fn store(
        &mut self,
        url: &str,
        req_headers: &[(String, String)],
        mut response: CachedResponse,
        now_secs: u64,
    ) -> bool {
        if response.cache_control.no_store
            || (self.is_shared && response.cache_control.private)
            || (self.is_shared && Self::has_authorization(req_headers) && !Self::shared_auth_ok(&response.cache_control))
            || response.vary_headers.iter().any(|v| v == "*")
        {
            return false;
        }
        response.stored_at_secs = now_secs;
        let vary_pairs = Self::extract_vary_pairs(&response.vary_headers, req_headers);
        let key_bytes = url.len() + vary_pairs.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
        let entry_bytes = response.byte_size() + key_bytes;
        if entry_bytes > self.max_bytes {
            return false;
        }
        let url_hash = hash_url(url);
        if let Some(old_idx) = self.find_exact_slot(url, url_hash, &vary_pairs) {
            self.remove_slot(old_idx);
        }
        self.evict_lru_until(entry_bytes);
        self.ensure_bucket_capacity();
        let tick = self.next_tick();
        let slot = CacheSlot {
            url: url.to_string(),
            url_hash,
            vary_pairs,
            response,
            stored_tick: tick,
            byte_size: entry_bytes,
            lru_prev: NONE,
            lru_next: NONE,
            bucket_prev: NONE,
            bucket_next: NONE,
        };
        let idx = match self.free_slots.pop() {
            Some(free_idx) => {
                self.slots[free_idx] = Some(slot);
                free_idx
            }
            None => {
                let new_idx = self.slots.len();
                self.slots.push(Some(slot));
                new_idx
            }
        };
        let bucket = (url_hash as usize) & (self.buckets.len() - 1);
        self.bucket_link(idx, bucket);
        self.lru_push_back(idx);
        self.live_count += 1;
        self.current_bytes += entry_bytes;
        true
    }

    /// The newest stored entry for `url` whose `Vary` headers match `req_headers`
    /// (RFC 9111 §4.1: when several match, use the most recent one). Used by both
    /// lookup and revalidation.
    fn find_matching_slot(&self, url: &str, req_headers: &[(String, String)]) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        let url_hash = hash_url(url);
        let mut cur = self.buckets[(url_hash as usize) & (self.buckets.len() - 1)];
        let mut best: Option<(usize, (u64, u64))> = None;
        while cur != NONE {
            let Some(slot) = self.slots[cur].as_ref() else { break };
            if slot.url_hash == url_hash
                && slot.url == url
                && (slot.vary_pairs.is_empty() || vary_pairs_match(&slot.vary_pairs, req_headers))
            {
                let rank = (slot.response.stored_at_secs, slot.stored_tick);
                if best.map_or(true, |(_, best_rank)| rank > best_rank) {
                    best = Some((cur, rank));
                }
            }
            cur = slot.bucket_next;
        }
        best.map(|(idx, _)| idx)
    }

    /// Look up a cached response for `(url, req_headers)` at `now_secs`.
    pub fn lookup(&mut self, url: &str, req_headers: &[(String, String)], now_secs: u64) -> CacheLookup {
        let Some(idx) = self.find_matching_slot(url, req_headers) else {
            return CacheLookup::Miss;
        };
        self.next_tick();
        self.lru_touch(idx);
        let Some(slot) = self.slots[idx].as_ref() else {
            return CacheLookup::Miss;
        };
        let resp = &slot.response;

        let current_age = resp.age_secs.saturating_add(now_secs.saturating_sub(resp.stored_at_secs));
        let freshness = if self.is_shared {
            resp.cache_control.s_maxage.or(resp.cache_control.max_age).unwrap_or(0)
        } else {
            resp.cache_control.max_age.unwrap_or(0)
        };

        if resp.cache_control.no_cache {
            return match resp.etag.as_ref() {
                Some(etag) => CacheLookup::RevalidateWithEtag {
                    etag: etag.clone(),
                    last_modified: resp.last_modified.clone(),
                    stale: resp.clone(),
                },
                None => CacheLookup::Miss,
            };
        }
        if current_age < freshness || (resp.cache_control.immutable && freshness > 0 && current_age <= freshness) {
            return CacheLookup::Fresh { response: resp.clone(), current_age_secs: current_age };
        }
        let stale_for = current_age.saturating_sub(freshness);
        if !resp.cache_control.must_revalidate {
            if let Some(swr) = resp.cache_control.stale_while_revalidate {
                if stale_for < swr {
                    return CacheLookup::StaleWhileRevalidate {
                        etag: resp.etag.clone(),
                        last_modified: resp.last_modified.clone(),
                        response: resp.clone(),
                    };
                }
            }
        }
        match resp.etag.as_ref() {
            Some(etag) => CacheLookup::RevalidateWithEtag {
                etag: etag.clone(),
                last_modified: resp.last_modified.clone(),
                stale: resp.clone(),
            },
            None => CacheLookup::Miss,
        }
    }

    /// Apply a `304 Not Modified` origin response, refreshing headers, freshness timers, and LRU recency.
    pub fn revalidate_304(
        &mut self,
        url: &str,
        req_headers: &[(String, String)],
        response_headers: &[(String, String)],
        now_secs: u64,
    ) -> Option<CachedResponse> {
        let idx = self.find_matching_slot(url, req_headers)?;
        let tick = self.next_tick();
        let (merged, status, old_bytes, url_hash, vary_changed) = {
            let slot = self.slots[idx].as_ref()?;
            let mut merged = slot.response.headers.clone();
            for (nk, nv) in response_headers {
                if let Some((_, ev)) = merged.iter_mut().find(|(ek, _)| ek.eq_ignore_ascii_case(nk)) {
                    *ev = nv.clone();
                } else {
                    merged.push((nk.clone(), nv.clone()));
                }
            }
            (
                merged,
                slot.response.status,
                slot.byte_size,
                slot.url_hash,
                response_headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("vary")),
            )
        };

        // Parse directives and Vary headers BEFORE cloning the response body.
        let mut refreshed = CachedResponse::from_response(status, merged, Vec::new(), now_secs);
        let shared_forbidden = self.is_shared
            && (refreshed.cache_control.private
                || (Self::has_authorization(req_headers) && !Self::shared_auth_ok(&refreshed.cache_control)));
        if refreshed.cache_control.no_store
            || shared_forbidden
            || refreshed.vary_headers.iter().any(|v| v == "*")
        {
            self.remove_slot(idx);
            return None;
        }

        let (new_vary_pairs, key_bytes) = if vary_changed {
            let new_vp = Self::extract_vary_pairs(&refreshed.vary_headers, req_headers);
            let kb = url.len() + new_vp.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
            (Some(new_vp), kb)
        } else {
            let kb = self.slots[idx].as_ref()?.key_byte_size();
            (None, kb)
        };

        let old_body_len = self.slots[idx].as_ref()?.response.body.len();
        let new_bytes = refreshed.byte_size() + old_body_len + key_bytes;
        if new_bytes > self.max_bytes {
            // Refreshed response exceeds cache capacity: remove only this entry instead of
            // evicting unrelated cached items, and return the refreshed response without cloning.
            refreshed.body = core::mem::take(&mut self.slots[idx].as_mut()?.response.body);
            self.remove_slot(idx);
            return Some(refreshed);
        }

        if let Some(ref new_vp) = new_vary_pairs {
            if let Some(dup_idx) = self.find_exact_slot(url, url_hash, new_vp) {
                if dup_idx != idx {
                    // Slot indices are stable across remove_slot; keep `(url, vary_pairs)` unique.
                    self.remove_slot(dup_idx);
                }
            }
        }

        // Move the existing body into `refreshed` so we clone the body only once (for the return value).
        refreshed.body = core::mem::take(&mut self.slots[idx].as_mut()?.response.body);

        let returned = refreshed.clone();
        self.current_bytes = self.current_bytes.saturating_sub(old_bytes) + new_bytes;
        if let Some(slot) = self.slots[idx].as_mut() {
            if let Some(new_vp) = new_vary_pairs {
                slot.vary_pairs = new_vp;
            }
            slot.stored_tick = tick;
            slot.byte_size = new_bytes;
            slot.response = refreshed;
        }
        self.lru_touch(idx);
        if self.current_bytes > self.max_bytes {
            self.evict_lru_until(0);
        }
        Some(returned)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_deflate_fixed_repeat(literal: u8, repeat_258_count: usize) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write_lsb(1, 1); // BFINAL=1
        w.write_lsb(1, 2); // BTYPE=01 (Fixed Huffman)
        w.write_msb(0x30 + literal as u32, 8);
        for _ in 0..repeat_258_count {
            w.write_msb(0xC0 + (285 - 280), 8); // len=258
            w.write_msb(0, 5); // dist=1
        }
        w.write_msb(0, 7); // EOB (256)
        w.finish()
    }

    #[test]
    fn test_gzip_and_deflate_roundtrip_and_crc32_tamper_rejection() {
        let payload = b"Hello, RFC 1951 & RFC 1952! The quick brown fox jumps over the lazy dog.";
        let limits = DecoderLimits::default();

        let gz = encode_gzip_stored(payload);
        assert_eq!(decode_content(ContentEncoding::Gzip, &gz, &limits).unwrap(), payload);

        let expected_fixed = vec![b'A'; 1 + 4 * 258];
        let deflate_fixed = build_deflate_fixed_repeat(b'A', 4);
        let wide = DecoderLimits { max_output_bytes: 10_000, max_expansion_ratio: 1000 };
        assert_eq!(decode_deflate_raw(&deflate_fixed, &wide).unwrap(), expected_fixed);
        let gz_fixed = wrap_gzip_from_deflate(&deflate_fixed, &expected_fixed);
        assert_eq!(decode_gzip(&gz_fixed, &wide).unwrap(), expected_fixed);

        let mut zlib = wrap_zlib_from_deflate(&encode_deflate_stored(payload), payload);
        assert_eq!(decode_content(ContentEncoding::Deflate, &zlib, &limits).unwrap(), payload);
        let zlast = zlib.len() - 1;
        zlib[zlast] ^= 0xFF;
        assert_eq!(decode_content(ContentEncoding::Deflate, &zlib, &limits), Err(DecodeError::ChecksumMismatch));

        let mut bad_crc = gz.clone();
        let ci = bad_crc.len() - 6;
        bad_crc[ci] ^= 0x01;
        assert_eq!(decode_content(ContentEncoding::Gzip, &bad_crc, &limits), Err(DecodeError::ChecksumMismatch));

        let mut bad_isize = gz;
        let ii = bad_isize.len() - 1;
        bad_isize[ii] ^= 0x01;
        assert_eq!(decode_content(ContentEncoding::Gzip, &bad_isize, &limits), Err(DecodeError::SizeMismatch));
    }

    #[test]
    fn test_deflate_dynamic_huffman_decoding() {
        const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let mut w = BitWriter::new();
        w.write_lsb(1, 1);  // BFINAL=1
        w.write_lsb(2, 2);  // BTYPE=10 (Dynamic Huffman)
        w.write_lsb(0, 5);  // HLIT=257
        w.write_lsb(0, 5);  // HDIST=1
        w.write_lsb(15, 4); // HCLEN=19
        for &sym in &CL_ORDER {
            w.write_lsb(if matches!(sym, 0 | 2 | 3 | 18) { 2 } else { 0 }, 3);
        }
        // CL codes: 0->00, 2->01, 3->10, 18->11.
        w.write_msb(0b11, 2); w.write_lsb(86, 7);  // 0..97: 97 zeros
        w.write_msb(0b01, 2); w.write_msb(0b01, 2); w.write_msb(0b01, 2); // 'a','b','c' len 2
        w.write_msb(0b10, 2); // 'd' len 3
        w.write_msb(0b11, 2); w.write_lsb(127, 7); // 138 zeros
        w.write_msb(0b11, 2); w.write_lsb(6, 7);   // 17 zeros -> reaches 256
        w.write_msb(0b10, 2); // EOB(256) len 3
        w.write_msb(0b00, 2); // dist 0 len 0

        // Litlen codes: 'a'->00, 'b'->01, 'c'->10, 'd'->110, EOB->111.
        for (code, bits) in [(0b00, 2), (0b01, 2), (0b10, 2), (0b110, 3), (0b00, 2), (0b111, 3)] {
            w.write_msb(code, bits);
        }
        assert_eq!(decode_deflate_raw(&w.finish(), &DecoderLimits::default()).unwrap(), b"abcda");
    }

    #[test]
    fn test_decompression_bomb_refusal_deflate_and_zstd_rle() {
        let strict = DecoderLimits { max_output_bytes: 16 * 1024, max_expansion_ratio: 20 };
        let bomb_deflate = build_deflate_fixed_repeat(b'Z', 200);
        assert_eq!(decode_content(ContentEncoding::Deflate, &bomb_deflate, &strict), Err(DecodeError::BombDetected));

        let mut zstd_bomb = Vec::new();
        zstd_bomb.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
        zstd_bomb.push((2 << 6) | (1 << 5));
        zstd_bomb.extend_from_slice(&(10_000_000u32).to_le_bytes());
        let bh: u32 = (100_000u32 << 3) | (1 << 1) | 1;
        zstd_bomb.extend_from_slice(&[bh as u8, (bh >> 8) as u8, (bh >> 16) as u8, 0x00]);
        assert_eq!(decode_content(ContentEncoding::Zstd, &zstd_bomb, &strict), Err(DecodeError::BombDetected));
    }

    #[test]
    fn test_brotli_and_zstd_frame_validation_and_roundtrip() {
        let payload = b"Brotli & Zstandard framing verification payload 0123456789!";
        let limits = DecoderLimits::default();

        let br = encode_brotli_uncompressed(payload);
        assert_eq!(decode_content(ContentEncoding::Brotli, &br, &limits).unwrap(), payload);
        assert_eq!(decode_content(ContentEncoding::Brotli, &[], &limits), Err(DecodeError::TruncatedInput));

        let zst = encode_zstd_raw(payload, true);
        assert_eq!(decode_content(ContentEncoding::Zstd, &zst, &limits).unwrap(), payload);

        let mut bad_magic = zst.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(decode_content(ContentEncoding::Zstd, &bad_magic, &limits), Err(DecodeError::InvalidMagic));

        let mut bad_cksum = zst;
        let last = bad_cksum.len() - 1;
        bad_cksum[last] ^= 0x55;
        assert_eq!(decode_content(ContentEncoding::Zstd, &bad_cksum, &limits), Err(DecodeError::ChecksumMismatch));
    }

    #[test]
    fn test_range_header_parsing_and_416_detection() {
        let specs = parse_range_header("bytes=0-499, 500-, -200").unwrap();
        assert_eq!(resolve_byte_ranges(&specs, 1000).unwrap(), vec![
            ByteRange { start: 0, end: 499 },
            ByteRange { start: 500, end: 999 },
            ByteRange { start: 800, end: 999 },
        ]);
        let clamp = parse_range_header("bytes=900-5000").unwrap();
        assert_eq!(resolve_byte_ranges(&clamp, 1000).unwrap(), vec![ByteRange { start: 900, end: 999 }]);

        assert_eq!(resolve_byte_ranges(&parse_range_header("bytes=1000-1500").unwrap(), 1000), Err(RangeError::Unsatisfiable));
        assert_eq!(resolve_byte_ranges(&parse_range_header("bytes=-0").unwrap(), 1000), Err(RangeError::Unsatisfiable));
        assert_eq!(resolve_byte_ranges(&specs, 0), Err(RangeError::Unsatisfiable));

        let cr = ContentRange::Satisfied { range: ByteRange { start: 0, end: 499 }, complete_length: Some(1000) };
        assert_eq!(format_content_range(&cr), "bytes 0-499/1000");
        assert_eq!(parse_content_range("bytes 0-499/1000").unwrap(), cr);
        assert_eq!(format_content_range(&ContentRange::Unsatisfied { complete_length: 1000 }), "bytes */1000");
        assert_eq!(parse_content_range("bytes */1000").unwrap(), ContentRange::Unsatisfied { complete_length: 1000 });
    }

    #[test]
    fn test_range_assembler_out_of_order_206_reassembly() {
        let full = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let mut asm = RangeAssembler::new(None, 1024);

        asm.insert_chunk(&parse_content_range("bytes 24-35/36").unwrap(), &full[24..36]).unwrap();
        assert!(!asm.is_complete());
        assert_eq!(asm.missing_ranges(), vec![ByteRange { start: 0, end: 23 }]);

        asm.insert_chunk(&parse_content_range("bytes 0-11/36").unwrap(), &full[0..12]).unwrap();
        assert_eq!(asm.missing_ranges(), vec![ByteRange { start: 12, end: 23 }]);
        assert_eq!(asm.read_at(4, 4), Some(&b"4567"[..]));
        assert_eq!(asm.read_at(10, 5), None);

        asm.insert_chunk(&parse_content_range("bytes 10-25/36").unwrap(), &full[10..26]).unwrap();
        assert!(asm.is_complete());
        assert!(asm.missing_ranges().is_empty());
        assert_eq!(asm.received_bytes(), 36);
        assert_eq!(asm.assemble().unwrap(), full);
    }

    #[test]
    fn test_cache_control_no_store_refusal() {
        let mut cache = HttpCache::new(64 * 1024);
        let resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "private, no-store, max-age=3600".into()), ("ETag".into(), "\"v1\"".into())],
            b"secret-banking-data".to_vec(),
            1000,
        );
        assert!(resp.cache_control.no_store);
        assert!(!cache.store("https://bank.example/account", &[], resp, 1000));
        assert!(cache.is_empty());
        assert_eq!(cache.lookup("https://bank.example/account", &[], 1001), CacheLookup::Miss);
    }

    #[test]
    fn test_cache_max_age_freshness_and_stale_while_revalidate() {
        let mut cache = HttpCache::new(64 * 1024);
        let resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=60, stale-while-revalidate=30".into()), ("ETag".into(), "\"abc\"".into())],
            b"cached-page".to_vec(),
            1000,
        );
        assert!(cache.store("https://example.com/news", &[], resp, 1000));

        match cache.lookup("https://example.com/news", &[], 1059) {
            CacheLookup::Fresh { response, current_age_secs } => {
                assert_eq!(response.body, b"cached-page");
                assert_eq!(current_age_secs, 59);
            }
            other => panic!("expected Fresh, got {:?}", other),
        }
        match cache.lookup("https://example.com/news", &[], 1075) {
            CacheLookup::StaleWhileRevalidate { response, etag, .. } => {
                assert_eq!(response.body, b"cached-page");
                assert_eq!(etag.as_deref(), Some("\"abc\""));
            }
            other => panic!("expected StaleWhileRevalidate, got {:?}", other),
        }
        assert!(matches!(cache.lookup("https://example.com/news", &[], 1095), CacheLookup::RevalidateWithEtag { .. }));
    }

    #[test]
    fn test_cache_etag_304_revalidation() {
        let mut cache = HttpCache::new(64 * 1024);
        let resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=10, must-revalidate".into()), ("ETag".into(), "\"etag-v1\"".into())],
            b"immutable-body-bytes".to_vec(),
            500,
        );
        assert!(cache.store("https://example.com/app.js", &[], resp, 500));

        let lookup = cache.lookup("https://example.com/app.js", &[], 520);
        assert_eq!(lookup.conditional_request_headers(), vec![("If-None-Match".into(), "\"etag-v1\"".into())]);

        let refreshed = cache
            .revalidate_304("https://example.com/app.js", &[], &[("Cache-Control".into(), "max-age=120".into())], 520)
            .unwrap();
        assert_eq!(refreshed.body, b"immutable-body-bytes");
        assert!(matches!(cache.lookup("https://example.com/app.js", &[], 600), CacheLookup::Fresh { current_age_secs: 80, .. }));
    }

    #[test]
    fn test_cache_vary_header_isolation() {
        let mut cache = HttpCache::new(64 * 1024);
        let url = "https://example.com/doc";
        let req_gz = vec![("Accept-Encoding".into(), "gzip".into())];
        let req_br = vec![("Accept-Encoding".into(), "br".into())];

        let mk = |body: &[u8]| CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=300".into()), ("Vary".into(), "Accept-Encoding".into())],
            body.to_vec(),
            100,
        );
        assert!(cache.store(url, &req_gz, mk(b"gzip-variant"), 100));
        assert!(cache.store(url, &req_br, mk(b"br-variant"), 100));
        assert_eq!(cache.len(), 2);

        match cache.lookup(url, &req_gz, 110) {
            CacheLookup::Fresh { response, .. } => assert_eq!(response.body, b"gzip-variant"),
            other => panic!("expected gzip Fresh, got {:?}", other),
        }
        match cache.lookup(url, &req_br, 110) {
            CacheLookup::Fresh { response, .. } => assert_eq!(response.body, b"br-variant"),
            other => panic!("expected br Fresh, got {:?}", other),
        }
        assert_eq!(cache.lookup(url, &[], 110), CacheLookup::Miss);
    }

    #[test]
    fn test_cache_lru_eviction_enforces_byte_cap() {
        let mut cache = HttpCache::new(280);
        let mk = |fill: u8| CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=300".into())],
            vec![fill; 100],
            10,
        );
        assert!(cache.store("https://a.test/1", &[], mk(1), 10));
        assert!(cache.store("https://a.test/2", &[], mk(2), 11));
        assert!(matches!(cache.lookup("https://a.test/1", &[], 12), CacheLookup::Fresh { .. }));
        assert!(cache.store("https://a.test/3", &[], mk(3), 13));
        assert!(cache.current_bytes() <= 280);
        assert_eq!(cache.evictions(), 1);
        assert!(matches!(cache.lookup("https://a.test/1", &[], 14), CacheLookup::Fresh { .. }));
        assert_eq!(cache.lookup("https://a.test/2", &[], 14), CacheLookup::Miss);
        assert!(matches!(cache.lookup("https://a.test/3", &[], 14), CacheLookup::Fresh { .. }));
    }

    #[test]
    fn test_content_encoding_chain_and_shared_cache_s_maxage() {
        let payload = b"stacked encoding test payload";
        let zst_over_gz = encode_zstd_raw(&encode_gzip_stored(payload), true);
        let chain = parse_content_encoding_header("gzip, zstd").unwrap();
        assert_eq!(decode_content_chain(&chain, &zst_over_gz, &DecoderLimits::default()).unwrap(), payload);

        let mut shared = HttpCache::new_shared(4096);
        let priv_resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "private, max-age=600".into())],
            b"user-private".to_vec(),
            100,
        );
        assert!(!shared.store("https://cdn.test/me", &[], priv_resp, 100));

        let pub_resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "public, max-age=10, s-maxage=120".into())],
            b"cdn-asset".to_vec(),
            100,
        );
        assert!(shared.store("https://cdn.test/logo", &[], pub_resp, 100));
        assert!(matches!(shared.lookup("https://cdn.test/logo", &[], 180), CacheLookup::Fresh { .. }));
    }

    #[test]
    fn shared_cache_refuses_authenticated_responses_without_permission() {
        let auth = vec![("Authorization".to_string(), "Bearer secret".to_string())];
        let mut shared = HttpCache::new_shared(4096);
        let resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=600".into())],
            b"account".to_vec(),
            100,
        );
        assert!(!shared.store("https://api.test/me", &auth, resp, 100));
        assert!(!matches!(shared.lookup("https://api.test/me", &[], 120), CacheLookup::Fresh { .. }));
        let ok = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "public, max-age=600".into())],
            b"shared".to_vec(),
            100,
        );
        assert!(shared.store("https://api.test/pub", &auth, ok, 100));
        // A private cache may keep it.
        let mut private = HttpCache::new(4096);
        let resp = CachedResponse::from_response(200, vec![("Cache-Control".into(), "max-age=600".into())], b"a".to_vec(), 100);
        assert!(private.store("https://api.test/me", &auth, resp, 100));
    }

    #[test]
    fn shared_cache_evicts_when_304_makes_response_private() {
        let mut shared = HttpCache::new_shared(4096);
        let resp = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=60".into()), ("ETag".into(), "\"v1\"".into())],
            b"page".to_vec(),
            100,
        );
        assert!(shared.store("https://cdn.test/p", &[], resp, 100));
        let r = shared.revalidate_304("https://cdn.test/p", &[], &[("Cache-Control".into(), "private, max-age=600".into())], 200);
        assert!(r.is_none());
        assert!(!matches!(shared.lookup("https://cdn.test/p", &[], 210), CacheLookup::Fresh { .. }));
    }

    #[test]
    fn test_cache_picks_newest_matching_vary_entry_for_lookup_and_revalidation() {
        let mut cache = HttpCache::new(64 * 1024);
        let url = "https://example.com/doc";
        let req_gz = vec![("Accept-Encoding".into(), "gzip".into())];
        let old = CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=300".into()), ("ETag".into(), "\"old\"".into())],
            b"old-no-vary".to_vec(),
            100,
        );
        let new = CachedResponse::from_response(
            200,
            vec![
                ("Cache-Control".into(), "max-age=300".into()),
                ("Vary".into(), "Accept-Encoding".into()),
                ("ETag".into(), "\"new\"".into()),
            ],
            b"new-gzip".to_vec(),
            200,
        );
        assert!(cache.store(url, &[], old, 100));
        assert!(cache.store(url, &req_gz, new, 200));
        // Both entries match a gzip request; the newer one wins (the old code took the
        // lexicographically first key, the empty Vary list).
        match cache.lookup(url, &req_gz, 210) {
            CacheLookup::Fresh { response, .. } => assert_eq!(response.body, b"new-gzip"),
            other => panic!("expected Fresh new-gzip, got {:?}", other),
        }
        let refreshed = cache
            .revalidate_304(url, &req_gz, &[("Cache-Control".into(), "max-age=600".into())], 220)
            .unwrap();
        assert_eq!(refreshed.body, b"new-gzip");
        // A request without the header only matches the old entry.
        match cache.lookup(url, &[], 230) {
            CacheLookup::Fresh { response, .. } => assert_eq!(response.body, b"old-no-vary"),
            other => panic!("expected Fresh old, got {:?}", other),
        }
    }
}
