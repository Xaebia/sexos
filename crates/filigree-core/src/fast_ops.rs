// SPDX-License-Identifier: GPL-3.0-only
//! Internal zero-allocation, `#![no_std]`, `#![forbid(unsafe_code)]` performance
//! primitives shared across Filigree's catalog, specimen, validator, CLI, and arena.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use sex_font::{FontMetadata, Panose, UnicodeCoverage};
use ttf_parser::cmap::Format as CmapFormat;
use ttf_parser::name::{name_id, Name, PlatformId};
use ttf_parser::{Face, Tag};

use crate::specimen::ScalarRange;

/// Lowercase hexadecimal digit lookup table.
pub(crate) const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// SWAR 8-byte ASCII lowercase (`'A'..='Z'` -> `'a'..='z'`), leaving all other bytes
/// (`0x00..=0x40`, `0x5B..=0x7F`, and all non-ASCII / C1 bytes `>= 0x80`) untouched.
#[inline]
pub(crate) const fn swar_ascii_lower_u64(w: u64) -> u64 {
    let a = w & 0x7F7F_7F7F_7F7F_7F7F;
    let ge_a = a.wrapping_add(0x3F3F_3F3F_3F3F_3F3F);
    let ge_z1 = a.wrapping_add(0x2525_2525_2525_2525);
    let upper = ge_a & !ge_z1 & !w & 0x8080_8080_8080_8080;
    w | (upper >> 2)
}

/// Fast `#![no_std]` UTF-8 trim: skips Unicode table lookups whenever both ends are
/// visible ASCII (`0x21..=0x7E`), falling back to `str::trim()` otherwise.
#[inline]
pub(crate) fn trim_fast(s: &str) -> &str {
    let b = s.as_bytes();
    if b.is_empty() {
        return s;
    }
    let first = b[0];
    let last = b[b.len() - 1];
    if first > b' ' && first < 0x7f && last > b' ' && last < 0x7f {
        return s;
    }
    s.trim()
}

/// Zero-allocation SWAR ASCII-case-insensitive lexicographical byte comparison.
///
/// Mathematically identical to `a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase())`
/// for all valid UTF-8 byte slices (only `b'A'..=b'Z'` are folded; all bytes `>= 0x80`
/// and all control bytes are preserved verbatim).
#[inline]
pub(crate) fn cmp_ascii_ignore_case(a: &[u8], b: &[u8]) -> Ordering {
    let min_len = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= min_len {
        let wa = swar_ascii_lower_u64(u64::from_le_bytes([
            a[i], a[i + 1], a[i + 2], a[i + 3], a[i + 4], a[i + 5], a[i + 6], a[i + 7],
        ]));
        let wb = swar_ascii_lower_u64(u64::from_le_bytes([
            b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7],
        ]));
        if wa != wb {
            let diff = wa ^ wb;
            let byte_idx = (diff.trailing_zeros() >> 3) as usize;
            let ca = ((wa >> (byte_idx * 8)) & 0xFF) as u8;
            let cb = ((wb >> (byte_idx * 8)) & 0xFF) as u8;
            return ca.cmp(&cb);
        }
        i += 8;
    }
    while i < min_len {
        let ca = a[i].to_ascii_lowercase();
        let cb = b[i].to_ascii_lowercase();
        if ca != cb {
            return ca.cmp(&cb);
        }
        i += 1;
    }
    a.len().cmp(&b.len())
}

/// Zero-allocation ASCII-case-insensitive borrowed string key.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AsciiLowerStr<'a>(pub(crate) &'a str);

impl PartialEq for AsciiLowerStr<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_ignore_ascii_case(other.0)
    }
}

impl Eq for AsciiLowerStr<'_> {}

impl PartialOrd for AsciiLowerStr<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AsciiLowerStr<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_ascii_ignore_case(self.0.as_bytes(), other.0.as_bytes())
    }
}

/// Zero-allocation ASCII-case-insensitive suffix test.
#[inline]
pub(crate) fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    let sb = s.as_bytes();
    let suf = suffix.as_bytes();
    sb.len() >= suf.len() && sb[sb.len() - suf.len()..].eq_ignore_ascii_case(suf)
}

/// Fast 8-byte word-at-a-time 64-bit hash over exact bytes (for internal O(1) hash indices).
#[inline]
pub(crate) fn fast_hash_exact(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K) ^ 0x9e37_79b9_7f4a_7c15;
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^ (h >> 33)
}

/// Fast 8-byte SWAR 64-bit hash over ASCII-lowercased bytes (C1/UTF-8 safe).
#[inline]
pub(crate) fn fast_hash_ascii_lower(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K) ^ 0x9e37_79b9_7f4a_7c15;
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = swar_ascii_lower_u64(u64::from_le_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]));
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b.to_ascii_lowercase() as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^ (h >> 33)
}

/// Mix a `u64` hash with an extra `u64` word.
#[inline]
pub(crate) const fn mix_hash(h: u64, extra: u64) -> u64 {
    (h ^ extra).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// 256-bit Bloom filter (`[u64; 4]`) with 2 probes per key for low false-positive rates
/// even at 40-128 deactivated entries.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bloom256 {
    words: [u64; 4],
}

impl Bloom256 {
    #[inline]
    pub(crate) fn insert(&mut self, h: u64) {
        let b1 = (h & 255) as usize;
        let b2 = ((h >> 16) & 255) as usize;
        self.words[b1 >> 6] |= 1u64 << (b1 & 63);
        self.words[b2 >> 6] |= 1u64 << (b2 & 63);
    }

    #[inline]
    pub(crate) fn may_contain(&self, h: u64) -> bool {
        let b1 = (h & 255) as usize;
        let b2 = ((h >> 16) & 255) as usize;
        (self.words[b1 >> 6] & (1u64 << (b1 & 63))) != 0
            && (self.words[b2 >> 6] & (1u64 << (b2 & 63))) != 0
    }
}

/// Fast `#![no_std]` stack-buffer decimal formatting for `u32` (zero intermediate `String`).
#[inline]
pub(crate) fn push_u32(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    // SAFETY-free: all bytes in `buf[pos..]` are ASCII digits `b'0'..=b'9'`.
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Fast `#![no_std]` stack-buffer decimal formatting for `usize`.
#[inline]
pub(crate) fn push_usize(out: &mut String, mut v: usize) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Fast `#![no_std]` stack-buffer decimal formatting for `i32`.
#[inline]
pub(crate) fn push_i32(out: &mut String, v: i32) {
    if v < 0 {
        out.push('-');
        push_u32(out, v.unsigned_abs());
    } else {
        push_u32(out, v as u32);
    }
}

/// Push a 2-digit lowercase `\u00XX` escape for ASCII byte `b`.
#[inline]
fn push_unicode_ctrl_escape(out: &mut String, b: u8) {
    let esc = [
        b'\\',
        b'u',
        b'0',
        b'0',
        HEX_LOWER[(b >> 4) as usize],
        HEX_LOWER[(b & 0x0f) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&esc) {
        out.push_str(s);
    }
}

/// Chunked byte-slice JSON string escaper with compile-time hex LUT.
///
/// Exact parity with char-by-char escaping (`"`, `\`, `\n`, `\r`, `\t`, `< 0x20` -> `\u00xx`).
/// UTF-8 multi-byte sequences (all bytes `>= 0x80`) are copied verbatim in contiguous slices.
pub(crate) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            if start < i {
                out.push_str(&s[start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => push_unicode_ctrl_escape(out, b),
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

/// Chunked byte-slice TOML string content escaper (without surrounding quotes).
///
/// Exact parity with `emit_toml_array` / `escape_toml_str` (`\`, `"`, `\n`, `\r`, `\t`,
/// `< 0x20` and `0x7F` -> `\u00xx`). UTF-8 multi-byte sequences (`>= 0x80`) are copied verbatim.
pub(crate) fn push_toml_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' || b == b'"' || b < 0x20 || b == 0x7f {
            if start < i {
                out.push_str(&s[start..i]);
            }
            match b {
                b'\\' => out.push_str("\\\\"),
                b'"' => out.push_str("\\\""),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => push_unicode_ctrl_escape(out, b),
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Open-addressed hash index mapping `(hash, eq)` keys to dense `Vec` indices in O(1).
///
/// Pure `#![no_std]` + `alloc`, zero per-node heap allocations.
pub(crate) struct HashIndex {
    /// Stored slot is `index + 1`; `0` means empty.
    slots: Vec<u32>,
    mask: usize,
    count: usize,
}

impl HashIndex {
    pub(crate) fn with_expected(expected: usize) -> Self {
        let cap = expected
            .saturating_mul(2)
            .max(16)
            .next_power_of_two();
        Self {
            slots: vec![0u32; cap],
            mask: cap - 1,
            count: 0,
        }
    }

    #[inline]
    fn probe_start(&self, hash: u64) -> usize {
        ((hash ^ (hash >> 32)) as usize) & self.mask
    }

    #[inline]
    pub(crate) fn find(&self, hash: u64, mut matches: impl FnMut(usize) -> bool) -> Option<usize> {
        let mut idx = self.probe_start(hash);
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                return None;
            }
            let entry_idx = (slot - 1) as usize;
            if matches(entry_idx) {
                return Some(entry_idx);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn insert_unique(
        &mut self,
        hash: u64,
        entry_idx: usize,
        mut hash_of: impl FnMut(usize) -> u64,
    ) {
        if (self.count + 1) * 10 >= self.slots.len() * 7 {
            self.grow(&mut hash_of);
        }
        let mut idx = self.probe_start(hash);
        while self.slots[idx] != 0 {
            idx = (idx + 1) & self.mask;
        }
        self.slots[idx] = (entry_idx + 1) as u32;
        self.count += 1;
    }

    #[cold]
    fn grow(&mut self, hash_of: &mut impl FnMut(usize) -> u64) {
        let new_cap = (self.slots.len() * 2).max(16);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![0u32; new_cap];
        for &slot in &self.slots {
            if slot == 0 {
                continue;
            }
            let entry_idx = (slot - 1) as usize;
            let h = hash_of(entry_idx);
            let mut idx = ((h ^ (h >> 32)) as usize) & new_mask;
            while new_slots[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = slot;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

/// Fast `#![no_std]` OpenType/TrueType inspection helpers avoiding double `Face::parse`,
/// 9x `name` table rescans, and per-codepoint `cmap` binary searches.
const MAC_ROMAN_HIGH: [char; 128] = [
    'Ä', 'Å', 'Ç', 'É', 'Ñ', 'Ö', 'Ü', 'á', 'à', 'â', 'ä', 'ã', 'å', 'ç', 'é', 'è',
    'ê', 'ë', 'í', 'ì', 'î', 'ï', 'ñ', 'ó', 'ò', 'ô', 'ö', 'õ', 'ú', 'ù', 'û', 'ü',
    '†', '°', '¢', '£', '§', '•', '¶', 'ß', '®', '©', '™', '´', '¨', '≠', 'Æ', 'Ø',
    '∞', '±', '≤', '≥', '¥', 'µ', '∂', '∑', '∏', 'π', '∫', 'ª', 'º', 'Ω', 'æ', 'ø',
    '¿', '¡', '¬', '√', 'ƒ', '≈', '∆', '«', '»', '…', '\u{00A0}', 'À', 'Ã', 'Õ', 'Œ', 'œ',
    '–', '—', '“', '”', '‘', '’', '÷', '◊', 'ÿ', 'Ÿ', '⁄', '€', '‹', '›', 'ﬁ', 'ﬂ',
    '‡', '·', '‚', '„', '‰', 'Â', 'Ê', 'Á', 'Ë', 'È', 'Í', 'Î', 'Ï', 'Ì', 'Ó', 'Ô',
    '\u{F8FF}', 'Ò', 'Ú', 'Û', 'Ù', 'ı', 'ˆ', '˜', '¯', '˘', '˙', '˚', '¸', '˝', '˛', 'ˇ',
];

#[inline]
fn decode_mac_roman(b: u8) -> char {
    if b < 0x80 {
        b as char
    } else {
        MAC_ROMAN_HIGH[(b - 0x80) as usize]
    }
}

#[inline]
fn name_priority(rec: &Name<'_>) -> u8 {
    if rec.is_unicode() {
        if rec.platform_id == PlatformId::Windows && rec.language_id == 0x0409 {
            3
        } else {
            2
        }
    } else if rec.platform_id == PlatformId::Macintosh && rec.encoding_id == 0 {
        1
    } else {
        0
    }
}

fn decode_name_record_trimmed(rec: &Name<'_>) -> Option<String> {
    if rec.is_unicode() {
        if rec.name.len() % 2 != 0 {
            return None;
        }
        let units = rec
            .name
            .chunks_exact(2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]));
        let mut out = String::with_capacity(rec.name.len() / 2);
        for ch in core::char::decode_utf16(units) {
            let c = ch.unwrap_or('\u{FFFD}');
            if c != '\0' {
                out.push(c);
            }
        }
        let trimmed = out.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() == out.len() {
            Some(out)
        } else {
            Some(String::from(trimmed))
        }
    } else if rec.platform_id == PlatformId::Macintosh && rec.encoding_id == 0 {
        let mut out = String::with_capacity(rec.name.len());
        for &b in rec.name {
            if b == 0 {
                continue;
            }
            out.push(decode_mac_roman(b));
        }
        let trimmed = out.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() == out.len() {
            Some(out)
        } else {
            Some(String::from(trimmed))
        }
    } else {
        None
    }
}

/// Single-pass extractor for `(family, subfamily)` matching `sex_font::inspect_font`
/// without scanning `cmap` or decoding unrelated `name` records.
pub(crate) fn read_family_subfamily_fast(face: &Face<'_>) -> (String, String) {
    // 0: FAMILY (1), 1: SUBFAMILY (2), 2: TYPOGRAPHIC_FAMILY (16), 3: TYPOGRAPHIC_SUBFAMILY (17)
    let mut best: [Option<(u8, String)>; 4] = [None, None, None, None];
    let mut maxed = 0u8;

    for rec in face.names() {
        let slot = match rec.name_id {
            name_id::FAMILY => 0,
            name_id::SUBFAMILY => 1,
            name_id::TYPOGRAPHIC_FAMILY => 2,
            name_id::TYPOGRAPHIC_SUBFAMILY => 3,
            _ => continue,
        };
        let rank = name_priority(&rec);
        if rank == 0 {
            continue;
        }
        if best[slot].as_ref().is_some_and(|(r, _)| *r >= rank) {
            continue;
        }
        if let Some(decoded) = decode_name_record_trimmed(&rec) {
            best[slot] = Some((rank, decoded));
            if rank == 3 {
                maxed |= 1 << slot;
                if maxed == 0b1111 {
                    break;
                }
            }
        }
    }

    let [legacy_fam, legacy_sub, typo_fam, typo_sub] = best;
    let family = typo_fam
        .map(|(_, s)| s)
        .or_else(|| legacy_fam.map(|(_, s)| s))
        .unwrap_or_default();
    let subfamily = typo_sub
        .map(|(_, s)| s)
        .or_else(|| legacy_sub.map(|(_, s)| s))
        .unwrap_or_default();
    (family, subfamily)
}

/// Complete script coverage intervals matching `sex_font::inspect::classify_codepoint_script`.
const ALL_SCRIPTS_MASK: u32 = (1u32 << 12) - 1;

const SCRIPT_INTERVALS: &[(u32, u32, u32)] = &[
    (0x0020, 0x007E, UnicodeCoverage::BASIC_LATIN),
    (0x0080, 0x024F, UnicodeCoverage::LATIN_EXT),
    (0x0370, 0x03FF, UnicodeCoverage::GREEK),
    (0x0400, 0x052F, UnicodeCoverage::CYRILLIC),
    (0x0590, 0x05FF, UnicodeCoverage::HEBREW),
    (0x0600, 0x06FF, UnicodeCoverage::ARABIC),
    (0x0750, 0x077F, UnicodeCoverage::ARABIC),
    (0x08A0, 0x08FF, UnicodeCoverage::ARABIC),
    (0x0900, 0x097F, UnicodeCoverage::DEVANAGARI),
    (0x1100, 0x11FF, UnicodeCoverage::HANGUL),
    (0x1E00, 0x1EFF, UnicodeCoverage::LATIN_EXT),
    (0x1F00, 0x1FFF, UnicodeCoverage::GREEK),
    (0x2200, 0x22FF, UnicodeCoverage::MATH_SYMBOLS),
    (0x2500, 0x257F, UnicodeCoverage::BOX_DRAWING),
    (0x2600, 0x27BF, UnicodeCoverage::EMOJI),
    (0x27C0, 0x27EF, UnicodeCoverage::MATH_SYMBOLS),
    (0x2980, 0x2AFF, UnicodeCoverage::MATH_SYMBOLS),
    (0x2DE0, 0x2DFF, UnicodeCoverage::CYRILLIC),
    (0x2E80, 0x2FDF, UnicodeCoverage::CJK),
    (0x3000, 0x30FF, UnicodeCoverage::CJK),
    (0x3130, 0x318F, UnicodeCoverage::HANGUL),
    (0x3190, 0x319F, UnicodeCoverage::CJK),
    (0x31C0, 0x31EF, UnicodeCoverage::CJK),
    (0x3400, 0x4DBF, UnicodeCoverage::CJK),
    (0x4E00, 0x9FFF, UnicodeCoverage::CJK),
    (0xA640, 0xA69F, UnicodeCoverage::CYRILLIC),
    (0xA8E0, 0xA8FF, UnicodeCoverage::DEVANAGARI),
    (0xAC00, 0xD7AF, UnicodeCoverage::HANGUL),
    (0xF900, 0xFAFF, UnicodeCoverage::CJK),
    (0xFB1D, 0xFB4F, UnicodeCoverage::HEBREW),
    (0xFB50, 0xFDFF, UnicodeCoverage::ARABIC),
    (0xFE70, 0xFEFF, UnicodeCoverage::ARABIC),
    (0x1F300, 0x1FAFF, UnicodeCoverage::EMOJI),
    (0x20000, 0x2A6DF, UnicodeCoverage::CJK),
];

#[inline]
const fn classify_codepoint_bit(cp: u32) -> u32 {
    match cp {
        0x0020..=0x007E => UnicodeCoverage::BASIC_LATIN,
        0x0080..=0x024F | 0x1E00..=0x1EFF => UnicodeCoverage::LATIN_EXT,
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => UnicodeCoverage::CYRILLIC,
        0x0370..=0x03FF | 0x1F00..=0x1FFF => UnicodeCoverage::GREEK,
        0x0600..=0x06FF
        | 0x0750..=0x077F
        | 0x08A0..=0x08FF
        | 0xFB50..=0xFDFF
        | 0xFE70..=0xFEFF => UnicodeCoverage::ARABIC,
        0x0590..=0x05FF | 0xFB1D..=0xFB4F => UnicodeCoverage::HEBREW,
        0x0900..=0x097F | 0xA8E0..=0xA8FF => UnicodeCoverage::DEVANAGARI,
        0x2E80..=0x2FDF
        | 0x3000..=0x30FF
        | 0x3190..=0x319F
        | 0x31C0..=0x31EF
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2A6DF => UnicodeCoverage::CJK,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => UnicodeCoverage::HANGUL,
        0x2200..=0x22FF | 0x27C0..=0x27EF | 0x2980..=0x2AFF => UnicodeCoverage::MATH_SYMBOLS,
        0x2500..=0x257F => UnicodeCoverage::BOX_DRAWING,
        0x2600..=0x27BF | 0x1F300..=0x1FAFF => UnicodeCoverage::EMOJI,
        _ => 0,
    }
}

#[inline]
fn update_coverage_for_range_cursor(cov_bits: &mut u32, cursor: &mut usize, start: u32, end: u32) {
    if *cov_bits == ALL_SCRIPTS_MASK || start > end || end < 0x0020 || start > 0x2A6DF {
        return;
    }
    while *cursor < SCRIPT_INTERVALS.len() && SCRIPT_INTERVALS[*cursor].1 < start {
        *cursor += 1;
    }
    let mut j = *cursor;
    while j < SCRIPT_INTERVALS.len() {
        let (lo, hi, bit) = SCRIPT_INTERVALS[j];
        if lo > end {
            break;
        }
        if (*cov_bits & bit) == 0 && start <= hi {
            *cov_bits |= bit;
            if *cov_bits == ALL_SCRIPTS_MASK {
                return;
            }
        }
        j += 1;
    }
}

/// Read the raw subtable byte offset and slice for encoding record `idx` in a `cmap` table.
#[inline]
fn raw_cmap_subtable<'a>(cmap_bytes: &'a [u8], idx: u16) -> Option<(u32, &'a [u8])> {
    let rec_off = 4usize.checked_add((idx as usize).checked_mul(8)?)?;
    let sub_off = read_be_u32(cmap_bytes, rec_off + 4)?;
    Some((sub_off, cmap_bytes.get(sub_off as usize..)?))
}

#[inline]
fn read_be_u16(data: &[u8], off: usize) -> Option<u16> {
    let s = data.get(off..off + 2)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

#[inline]
fn read_be_u32(data: &[u8], off: usize) -> Option<u32> {
    let s = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parsed raw Format 4 `cmap` subtable slices for O(segments) walking.
struct RawFormat4<'a> {
    data: &'a [u8],
    seg_count: usize,
    end_codes: &'a [u8],
    start_codes: &'a [u8],
    id_deltas: &'a [u8],
    id_range_offsets: &'a [u8],
    id_range_offset_pos: usize,
}

impl<'a> RawFormat4<'a> {
    fn parse_sorted(data: &'a [u8]) -> Option<Self> {
        if read_be_u16(data, 0)? != 4 {
            return None;
        }
        let seg_count_x2 = read_be_u16(data, 6)? as usize;
        if seg_count_x2 < 2 {
            return None;
        }
        let seg_count = seg_count_x2 / 2;
        let bytes_per_arr = seg_count.checked_mul(2)?;
        let end_off = 14usize;
        let start_off = end_off.checked_add(bytes_per_arr)?.checked_add(2)?;
        let delta_off = start_off.checked_add(bytes_per_arr)?;
        let range_off = delta_off.checked_add(bytes_per_arr)?;
        let table_end = range_off.checked_add(bytes_per_arr)?;
        if table_end > data.len() {
            return None;
        }
        let end_codes = &data[end_off..end_off + bytes_per_arr];
        let start_codes = &data[start_off..start_off + bytes_per_arr];
        let id_deltas = &data[delta_off..delta_off + bytes_per_arr];
        let id_range_offsets = &data[range_off..range_off + bytes_per_arr];

        // Verify strictly sorted, non-overlapping segments so direct iteration is 100%
        // identical to `Subtable4::glyph_index`'s binary search.
        let mut prev_end: Option<u16> = None;
        for i in 0..seg_count {
            let s = u16::from_be_bytes([start_codes[i * 2], start_codes[i * 2 + 1]]);
            let e = u16::from_be_bytes([end_codes[i * 2], end_codes[i * 2 + 1]]);
            if s == 0xFFFF && e == 0xFFFF {
                if i + 1 != seg_count {
                    return None;
                }
                break;
            }
            if s > e {
                return None;
            }
            if let Some(pe) = prev_end {
                if s <= pe {
                    return None;
                }
            }
            prev_end = Some(e);
        }

        Some(Self {
            data,
            seg_count,
            end_codes,
            start_codes,
            id_deltas,
            id_range_offsets,
            id_range_offset_pos: range_off,
        })
    }

    #[inline]
    fn glyph_from_array(&self, seg_idx: usize, start: u16, cp: u16, id_delta: i16, id_range_offset: u16) -> Option<u16> {
        let delta = (u32::from(cp) - u32::from(start)) * 2;
        let delta = u16::try_from(delta).ok()?;
        let id_range_offset_pos = (self.id_range_offset_pos + seg_idx * 2) as u16;
        let pos = id_range_offset_pos
            .wrapping_add(delta)
            .wrapping_add(id_range_offset) as usize;
        let glyph_array_value = read_be_u16(self.data, pos)?;
        if glyph_array_value == 0 {
            return None;
        }
        let glyph_id = (glyph_array_value as i16).wrapping_add(id_delta);
        u16::try_from(glyph_id).ok()
    }
}

/// Parsed raw Format 12 `cmap` subtable groups for O(groups) walking.
struct RawFormat12<'a> {
    groups: &'a [u8],
}

impl<'a> RawFormat12<'a> {
    fn parse_sorted(data: &'a [u8]) -> Option<Self> {
        if read_be_u16(data, 0)? != 12 {
            return None;
        }
        let count = read_be_u32(data, 12)? as usize;
        let total = 16usize.checked_add(count.checked_mul(12)?)?;
        let groups = data.get(16..total)?;

        let mut prev_end: Option<u32> = None;
        for g in groups.chunks_exact(12) {
            let s = u32::from_be_bytes([g[0], g[1], g[2], g[3]]);
            let e = u32::from_be_bytes([g[4], g[5], g[6], g[7]]);
            if s > e {
                return None;
            }
            if let Some(pe) = prev_end {
                if s <= pe {
                    return None;
                }
            }
            prev_end = Some(e);
        }

        Some(Self { groups })
    }
}

/// Small inline set for deduplicating shared `cmap` subtable byte offsets (e.g. Platform 0 & 3).
struct SeenOffsets {
    buf: [u32; 8],
    len: usize,
}

impl SeenOffsets {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0; 8],
            len: 0,
        }
    }

    #[inline]
    fn insert(&mut self, off: u32) -> bool {
        for i in 0..self.len {
            if self.buf[i] == off {
                return false;
            }
        }
        if self.len < self.buf.len() {
            self.buf[self.len] = off;
            self.len += 1;
        }
        true
    }
}

/// Compute `UnicodeCoverage` directly from `cmap` segments in O(segments) time
/// (exact parity with `sex_font::inspect::scan_unicode_coverage`).
pub(crate) fn scan_cmap_coverage_fast(face: &Face<'_>) -> UnicodeCoverage {
    let Some(cmap) = face.tables().cmap else {
        return UnicodeCoverage::empty();
    };
    let cmap_bytes = face.raw_face().table(Tag::from_bytes(b"cmap"));
    let mut cov_bits = 0u32;
    let mut seen_offs = SeenOffsets::new();

    for idx in 0..cmap.subtables.len() {
        if cov_bits == ALL_SCRIPTS_MASK {
            break;
        }
        let Some(subtable) = cmap.subtables.get(idx) else {
            break;
        };
        if !subtable.is_unicode() {
            continue;
        }
        if matches!(
            subtable.format,
            CmapFormat::UnicodeVariationSequences(_) | CmapFormat::MixedCoverage
        ) {
            continue;
        }

        let raw_opt = cmap_bytes.and_then(|b| raw_cmap_subtable(b, idx));
        if let Some((off, _)) = raw_opt {
            if !seen_offs.insert(off) {
                continue;
            }
        }

        let handled = match (subtable.format, raw_opt.map(|(_, raw)| raw)) {
            (CmapFormat::SegmentMappingToDeltaValues(_), Some(raw)) => {
                if let Some(f4) = RawFormat4::parse_sorted(raw) {
                    let mut si = 0usize;
                    for i in 0..f4.seg_count {
                        if cov_bits == ALL_SCRIPTS_MASK {
                            break;
                        }
                        let start = u16::from_be_bytes([f4.start_codes[i * 2], f4.start_codes[i * 2 + 1]]);
                        let end = u16::from_be_bytes([f4.end_codes[i * 2], f4.end_codes[i * 2 + 1]]);
                        if start == 0xFFFF && end == 0xFFFF {
                            break;
                        }
                        let id_range_offset = u16::from_be_bytes([
                            f4.id_range_offsets[i * 2],
                            f4.id_range_offsets[i * 2 + 1],
                        ]);
                        if id_range_offset == 0 {
                            update_coverage_for_range_cursor(
                                &mut cov_bits,
                                &mut si,
                                u32::from(start),
                                u32::from(end),
                            );
                        } else if id_range_offset != 0xFFFF {
                            let mut probe = cov_bits;
                            let mut probe_si = si;
                            update_coverage_for_range_cursor(
                                &mut probe,
                                &mut probe_si,
                                u32::from(start),
                                u32::from(end),
                            );
                            si = probe_si;
                            if probe != cov_bits {
                                let id_delta = i16::from_be_bytes([
                                    f4.id_deltas[i * 2],
                                    f4.id_deltas[i * 2 + 1],
                                ]);
                                for cp in start..=end {
                                    let bit = classify_codepoint_bit(u32::from(cp));
                                    if (bit & !cov_bits) != 0
                                        && f4
                                            .glyph_from_array(i, start, cp, id_delta, id_range_offset)
                                            .is_some()
                                    {
                                        cov_bits |= bit;
                                        if cov_bits == ALL_SCRIPTS_MASK {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    true
                } else {
                    false
                }
            }
            (CmapFormat::SegmentedCoverage(_), Some(raw)) => {
                if let Some(f12) = RawFormat12::parse_sorted(raw) {
                    let mut si = 0usize;
                    for g in f12.groups.chunks_exact(12) {
                        if cov_bits == ALL_SCRIPTS_MASK {
                            break;
                        }
                        let start = u32::from_be_bytes([g[0], g[1], g[2], g[3]]);
                        let end = u32::from_be_bytes([g[4], g[5], g[6], g[7]]);
                        let start_gid = u32::from_be_bytes([g[8], g[9], g[10], g[11]]);
                        if start_gid > u16::MAX as u32 {
                            continue;
                        }
                        let max_by_u32 = u32::MAX - start_gid;
                        let max_by_u16 = start.saturating_add((u16::MAX as u32) - start_gid);
                        let valid_end = end.min(max_by_u32).min(max_by_u16);
                        if start <= valid_end {
                            update_coverage_for_range_cursor(&mut cov_bits, &mut si, start, valid_end);
                        }
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };

        if !handled {
            subtable.codepoints(|cp| {
                let bit = classify_codepoint_bit(cp);
                if (bit & !cov_bits) != 0 && subtable.glyph_index(cp).is_some() {
                    cov_bits |= bit;
                }
            });
        }
    }

    UnicodeCoverage::from_bits(cov_bits)
}

/// Fast single-pass `Face` -> `FontMetadata` inspector matching `sex_font::inspect_font`
/// bit-for-bit without double `Face::parse`, 9x `name` scans, or per-codepoint `cmap` scans.
pub(crate) fn inspect_face_fast(face: &Face<'_>, face_index: u32) -> Option<FontMetadata> {
    let upem = face.units_per_em();
    if upem == 0 {
        return None;
    }

    // Single pass over `face.names()` collecting all 9 metadata strings simultaneously.
    // Indices: 0=FAMILY(1), 1=SUBFAMILY(2), 2=TYPO_FAM(16), 3=TYPO_SUB(17),
    //          4=PS(6), 5=DESIGNER(9), 6=MANUF(8), 7=LICENSE(13), 8=VERSION(5)
    let mut best: [Option<(u8, String)>; 9] = [None, None, None, None, None, None, None, None, None];
    let mut maxed_mask = 0u16;

    for rec in face.names() {
        let slot = match rec.name_id {
            name_id::FAMILY => 0,
            name_id::SUBFAMILY => 1,
            name_id::TYPOGRAPHIC_FAMILY => 2,
            name_id::TYPOGRAPHIC_SUBFAMILY => 3,
            name_id::POST_SCRIPT_NAME => 4,
            name_id::DESIGNER => 5,
            name_id::MANUFACTURER => 6,
            name_id::LICENSE => 7,
            name_id::VERSION => 8,
            _ => continue,
        };
        let rank = name_priority(&rec);
        if rank == 0 {
            continue;
        }
        if best[slot].as_ref().is_some_and(|(r, _)| *r >= rank) {
            continue;
        }
        if let Some(decoded) = decode_name_record_trimmed(&rec) {
            best[slot] = Some((rank, decoded));
            if rank == 3 {
                maxed_mask |= 1u16 << slot;
                if maxed_mask == 0x01FF {
                    break;
                }
            }
        }
    }

    let [s_fam, s_sub, s_tfam, s_tsub, s_ps, s_des, s_mfg, s_lic, s_ver] = best;
    let legacy_family = s_fam.map(|(_, s)| s).unwrap_or_default();
    let legacy_subfamily = s_sub.map(|(_, s)| s).unwrap_or_default();
    let family = s_tfam
        .map(|(_, s)| s)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| legacy_family.clone());
    let subfamily = s_tsub
        .map(|(_, s)| s)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| legacy_subfamily.clone());

    let raw_weight = face.weight().to_number();
    let weight = if raw_weight == 0 {
        400
    } else {
        raw_weight.clamp(100, 900)
    };
    let width_class = (face.width().to_number() as u8).clamp(1, 9);

    let panose = face
        .raw_face()
        .table(Tag::from_bytes(b"OS/2"))
        .and_then(|os2| os2.get(32..42))
        .and_then(|slice| <[u8; 10]>::try_from(slice).ok())
        .map(Panose::new)
        .unwrap_or_default();

    let is_monospace = face.is_monospaced() || panose.is_monospace();
    let is_variable = face
        .raw_face()
        .table(Tag::from_bytes(b"fvar"))
        .is_some_and(|d| d.len() >= 16 && u16::from_be_bytes([d[8], d[9]]) > 0);

    let coverage = scan_cmap_coverage_fast(face);

    Some(FontMetadata {
        face_index,
        family,
        subfamily,
        legacy_family,
        legacy_subfamily,
        postscript_name: s_ps.map(|(_, s)| s),
        designer: s_des.map(|(_, s)| s),
        manufacturer: s_mfg.map(|(_, s)| s),
        license: s_lic.map(|(_, s)| s),
        version: s_ver.map(|(_, s)| s),
        weight,
        width_class,
        is_italic: face.is_italic(),
        is_oblique: face.is_oblique(),
        is_bold: face.is_bold(),
        is_monospace,
        is_variable,
        panose,
        glyph_count: face.number_of_glyphs(),
        units_per_em: upem,
        ascender: face.ascender(),
        descender: face.descender(),
        line_gap: face.line_gap(),
        x_height: face.x_height(),
        cap_height: face.capital_height(),
        coverage,
    })
}

/// Sparse 2-level bitset over all Unicode codepoints `0..=0x10FFFF`.
///
/// Allocates 8 KiB for plane 0 (BMP) and lazily allocates 8 KiB planes for
/// supplementary planes `1..=16` only when actually referenced.
struct CodepointBitset {
    planes: [Option<Box<[u64; 1024]>>; 17],
}

impl CodepointBitset {
    fn new() -> Self {
        Self {
            planes: core::array::from_fn(|_| None),
        }
    }

    #[inline]
    fn plane_mut(&mut self, plane: usize) -> &mut [u64; 1024] {
        self.planes[plane].get_or_insert_with(|| Box::new([0u64; 1024]))
    }

    #[inline]
    fn contains(&self, cp: u32) -> bool {
        if cp > 0x10_FFFF {
            return false;
        }
        let plane = (cp >> 16) as usize;
        match self.planes[plane] {
            Some(ref words) => {
                let w = ((cp & 0xFFFF) >> 6) as usize;
                (words[w] & (1u64 << (cp & 63))) != 0
            }
            None => false,
        }
    }

    #[inline]
    fn insert(&mut self, cp: u32) {
        if cp > 0x10_FFFF {
            return;
        }
        let plane = (cp >> 16) as usize;
        let words = self.plane_mut(plane);
        let w = ((cp & 0xFFFF) >> 6) as usize;
        words[w] |= 1u64 << (cp & 63);
    }

    /// Insert inclusive range `[lo, hi]`, optionally masking out bits present in `blocked`.
    fn insert_range(&mut self, lo: u32, hi: u32, blocked: Option<&CodepointBitset>) {
        let hi = hi.min(0x10_FFFF);
        if lo > hi {
            return;
        }
        let start_plane = (lo >> 16) as usize;
        let end_plane = (hi >> 16) as usize;

        for p in start_plane..=end_plane {
            let p_lo = if p == start_plane { lo & 0xFFFF } else { 0 };
            let p_hi = if p == end_plane { hi & 0xFFFF } else { 0xFFFF };
            let start_w = (p_lo >> 6) as usize;
            let end_w = (p_hi >> 6) as usize;
            let start_bit = p_lo & 63;
            let end_bit = p_hi & 63;

            let words = self.plane_mut(p);
            let blk = blocked.and_then(|b| b.planes[p].as_deref());

            if start_w == end_w {
                let mask = (u64::MAX << start_bit) & (u64::MAX >> (63 - end_bit));
                let eff = match blk {
                    Some(bw) => mask & !bw[start_w],
                    None => mask,
                };
                words[start_w] |= eff;
            } else {
                let first_mask = u64::MAX << start_bit;
                let last_mask = u64::MAX >> (63 - end_bit);
                match blk {
                    Some(bw) => {
                        words[start_w] |= first_mask & !bw[start_w];
                        for w in (start_w + 1)..end_w {
                            words[w] |= !bw[w];
                        }
                        words[end_w] |= last_mask & !bw[end_w];
                    }
                    None => {
                        words[start_w] |= first_mask;
                        for w in (start_w + 1)..end_w {
                            words[w] = u64::MAX;
                        }
                        words[end_w] |= last_mask;
                    }
                }
            }
        }
    }

    /// Clear UTF-16 surrogate range `0xD800..=0xDFFF` (exact 32 words `864..896` in plane 0).
    fn clear_surrogates(&mut self) {
        if let Some(ref mut bmp) = self.planes[0] {
            for w in &mut bmp[864..896] {
                *w = 0;
            }
        }
    }

    /// Extract exact `(total_codepoints, sorted_merged_ranges)` via `count_ones` + `trailing_zeros`.
    fn extract_ranges(&self) -> (usize, Vec<ScalarRange>) {
        let mut total = 0usize;
        let mut ranges: Vec<ScalarRange> = Vec::new();
        let mut open: Option<(u32, u32)> = None;

        for (p, plane_opt) in self.planes.iter().enumerate() {
            let Some(words) = plane_opt.as_deref() else {
                if let Some((start, end)) = open.take() {
                    ranges.push(ScalarRange { start, end });
                }
                continue;
            };
            let plane_base = (p as u32) << 16;
            for (w_idx, &raw_word) in words.iter().enumerate() {
                if raw_word == 0 {
                    if let Some((start, end)) = open.take() {
                        ranges.push(ScalarRange { start, end });
                    }
                    continue;
                }
                let w_lo = plane_base + ((w_idx as u32) << 6);
                if raw_word == u64::MAX {
                    total += 64;
                    let w_hi = w_lo + 63;
                    match open {
                        Some((_, ref mut end)) if *end + 1 == w_lo => *end = w_hi,
                        Some((start, end)) => {
                            ranges.push(ScalarRange { start, end });
                            open = Some((w_lo, w_hi));
                        }
                        None => open = Some((w_lo, w_hi)),
                    }
                    continue;
                }

                total += raw_word.count_ones() as usize;
                let mut word = raw_word;
                while word != 0 {
                    let tz = word.trailing_zeros();
                    let shifted = word >> tz;
                    let ones = shifted.trailing_ones();
                    let r_lo = w_lo + tz;
                    let r_hi = r_lo + ones - 1;
                    match open {
                        Some((_, ref mut end)) if *end + 1 == r_lo => *end = r_hi,
                        Some((start, end)) => {
                            ranges.push(ScalarRange { start, end });
                            open = Some((r_lo, r_hi));
                        }
                        None => open = Some((r_lo, r_hi)),
                    }
                    let next_bit = tz + ones;
                    if next_bit >= 64 {
                        break;
                    }
                    word &= u64::MAX << next_bit;
                }
            }
        }

        if let Some((start, end)) = open {
            ranges.push(ScalarRange { start, end });
        }
        (total, ranges)
    }
}

/// Push a sorted non-overlapping scalar range `[lo, hi]` into `ranges`, excluding surrogates
/// `0xD800..=0xDFFF` and codepoints `> 0x10_FFFF`, merging with the previous range if adjacent.
#[inline]
fn push_scalar_range_streaming(
    ranges: &mut Vec<ScalarRange>,
    total: &mut usize,
    lo: u32,
    hi: u32,
) {
    let hi = hi.min(0x10_FFFF);
    if lo > hi {
        return;
    }
    let mut emit = |a: u32, b: u32| {
        *total += (b - a) as usize + 1;
        if let Some(last) = ranges.last_mut() {
            if last.end + 1 == a {
                last.end = b;
                return;
            }
        }
        ranges.push(ScalarRange { start: a, end: b });
    };
    if hi < 0xD800 || lo > 0xDFFF {
        emit(lo, hi);
    } else {
        if lo < 0xD800 {
            emit(lo, 0xD7FF);
        }
        if hi > 0xDFFF {
            emit(0xE000, hi);
        }
    }
}

/// Zero-bitset streaming repertoire + coverage extractor for a single sorted Format 4 subtable.
fn stream_repertoire_format4(f4: &RawFormat4<'_>) -> (usize, Vec<ScalarRange>, UnicodeCoverage) {
    let mut ranges = Vec::with_capacity(f4.seg_count.min(4096));
    let mut total = 0usize;
    let mut cov_bits = 0u32;
    let mut si = 0usize;

    for i in 0..f4.seg_count {
        let start = u16::from_be_bytes([f4.start_codes[i * 2], f4.start_codes[i * 2 + 1]]);
        let end = u16::from_be_bytes([f4.end_codes[i * 2], f4.end_codes[i * 2 + 1]]);
        if start == 0xFFFF && end == 0xFFFF {
            break;
        }
        let id_range_offset = u16::from_be_bytes([
            f4.id_range_offsets[i * 2],
            f4.id_range_offsets[i * 2 + 1],
        ]);
        let id_delta = i16::from_be_bytes([f4.id_deltas[i * 2], f4.id_deltas[i * 2 + 1]]);

        if id_range_offset == 0 {
            let s32 = u32::from(start);
            let e32 = u32::from(end);
            update_coverage_for_range_cursor(&mut cov_bits, &mut si, s32, e32);

            let zero_cp = (id_delta as u16).wrapping_neg();
            if zero_cp >= start && zero_cp <= end {
                let z32 = u32::from(zero_cp);
                if s32 < z32 {
                    push_scalar_range_streaming(&mut ranges, &mut total, s32, z32 - 1);
                }
                if z32 < e32 {
                    push_scalar_range_streaming(&mut ranges, &mut total, z32 + 1, e32);
                }
            } else {
                push_scalar_range_streaming(&mut ranges, &mut total, s32, e32);
            }
        } else if id_range_offset != 0xFFFF {
            for cp in start..=end {
                if let Some(gid) = f4.glyph_from_array(i, start, cp, id_delta, id_range_offset) {
                    let cp32 = u32::from(cp);
                    let bit = classify_codepoint_bit(cp32);
                    if bit != 0 {
                        cov_bits |= bit;
                    }
                    if gid != 0 {
                        push_scalar_range_streaming(&mut ranges, &mut total, cp32, cp32);
                    }
                }
            }
        }
    }

    (total, ranges, UnicodeCoverage::from_bits(cov_bits))
}

/// Zero-bitset streaming repertoire + coverage extractor for a single sorted Format 12 subtable.
fn stream_repertoire_format12(f12: &RawFormat12<'_>) -> (usize, Vec<ScalarRange>, UnicodeCoverage) {
    let mut ranges = Vec::with_capacity((f12.groups.len() / 12).min(4096));
    let mut total = 0usize;
    let mut cov_bits = 0u32;
    let mut si = 0usize;

    for g in f12.groups.chunks_exact(12) {
        let start = u32::from_be_bytes([g[0], g[1], g[2], g[3]]);
        let end = u32::from_be_bytes([g[4], g[5], g[6], g[7]]);
        let start_gid = u32::from_be_bytes([g[8], g[9], g[10], g[11]]);
        if start_gid > u16::MAX as u32 {
            continue;
        }
        let max_by_u32 = u32::MAX - start_gid;
        let max_by_u16 = start.saturating_add((u16::MAX as u32) - start_gid);
        let valid_end = end.min(max_by_u32).min(max_by_u16);
        if start > valid_end {
            continue;
        }
        update_coverage_for_range_cursor(&mut cov_bits, &mut si, start, valid_end);
        let lo = if start_gid == 0 {
            match start.checked_add(1) {
                Some(s) if s <= valid_end => s,
                _ => continue,
            }
        } else {
            start
        };
        push_scalar_range_streaming(&mut ranges, &mut total, lo, valid_end);
    }

    (total, ranges, UnicodeCoverage::from_bits(cov_bits))
}

/// Single-pass repertoire + coverage extractor using subtable offset deduplication,
/// zero-bitset streaming for single-subtable fonts, and sparse 2-level bitsets for
/// multi-subtable fonts — bit-exact to `inspect_repertoire` + `inspect_font().coverage`.
pub(crate) fn scan_cmap_repertoire_fast(
    face: &Face<'_>,
) -> Option<(usize, Vec<ScalarRange>, UnicodeCoverage)> {
    if face.units_per_em() == 0 {
        return None;
    }
    let cmap = face.tables().cmap?;
    let cmap_bytes = face.raw_face().table(Tag::from_bytes(b"cmap"));

    // Collect unique active Unicode subtables (deduplicating shared offsets such as
    // Platform 0 / Platform 3 sharing the same Format 4/12 table, and skipping Format 14).
    let mut unique_indices: [u16; 8] = [0; 8];
    let mut unique_len = 0usize;
    let mut overflowed = false;
    let mut seen_offs = SeenOffsets::new();

    for idx in 0..cmap.subtables.len() {
        let Some(subtable) = cmap.subtables.get(idx) else {
            break;
        };
        if !subtable.is_unicode()
            || matches!(
                subtable.format,
                CmapFormat::UnicodeVariationSequences(_) | CmapFormat::MixedCoverage
            )
        {
            continue;
        }
        if let Some((off, _)) = cmap_bytes.and_then(|b| raw_cmap_subtable(b, idx)) {
            if !seen_offs.insert(off) {
                continue;
            }
        }
        if unique_len < unique_indices.len() {
            unique_indices[unique_len] = idx;
            unique_len += 1;
        } else {
            overflowed = true;
            break;
        }
    }

    if unique_len == 0 {
        return Some((0, Vec::new(), UnicodeCoverage::empty()));
    }

    // Fast path: 1 unique sorted Format 4 or Format 12 subtable -> direct streaming, zero bitset!
    if unique_len == 1 && !overflowed {
        let idx = unique_indices[0];
        if let (Some(subtable), Some((_, raw))) = (
            cmap.subtables.get(idx),
            cmap_bytes.and_then(|b| raw_cmap_subtable(b, idx)),
        ) {
            match subtable.format {
                CmapFormat::SegmentMappingToDeltaValues(_) => {
                    if let Some(f4) = RawFormat4::parse_sorted(raw) {
                        return Some(stream_repertoire_format4(&f4));
                    }
                }
                CmapFormat::SegmentedCoverage(_) => {
                    if let Some(f12) = RawFormat12::parse_sorted(raw) {
                        return Some(stream_repertoire_format12(&f12));
                    }
                }
                _ => {}
            }
        }
    }

    // Multi-subtable / fallback path using sparse 2-level bitsets.
    let mut present = CodepointBitset::new();
    let mut blocked: Option<CodepointBitset> = None;
    let mut cov_bits = 0u32;
    let mut seen_offs2 = SeenOffsets::new();

    for idx in 0..cmap.subtables.len() {
        let Some(subtable) = cmap.subtables.get(idx) else {
            break;
        };
        if !subtable.is_unicode()
            || matches!(
                subtable.format,
                CmapFormat::UnicodeVariationSequences(_) | CmapFormat::MixedCoverage
            )
        {
            continue;
        }

        let raw_opt = cmap_bytes.and_then(|b| raw_cmap_subtable(b, idx));
        if let Some((off, _)) = raw_opt {
            if !seen_offs2.insert(off) {
                continue;
            }
        }

        let handled = match (subtable.format, raw_opt.map(|(_, raw)| raw)) {
            (CmapFormat::SegmentMappingToDeltaValues(_), Some(raw)) => {
                if let Some(f4) = RawFormat4::parse_sorted(raw) {
                    let mut si = 0usize;
                    for i in 0..f4.seg_count {
                        let start = u16::from_be_bytes([f4.start_codes[i * 2], f4.start_codes[i * 2 + 1]]);
                        let end = u16::from_be_bytes([f4.end_codes[i * 2], f4.end_codes[i * 2 + 1]]);
                        if start == 0xFFFF && end == 0xFFFF {
                            break;
                        }
                        let id_range_offset = u16::from_be_bytes([
                            f4.id_range_offsets[i * 2],
                            f4.id_range_offsets[i * 2 + 1],
                        ]);
                        let id_delta = i16::from_be_bytes([
                            f4.id_deltas[i * 2],
                            f4.id_deltas[i * 2 + 1],
                        ]);

                        if id_range_offset == 0 {
                            let s32 = u32::from(start);
                            let e32 = u32::from(end);
                            update_coverage_for_range_cursor(&mut cov_bits, &mut si, s32, e32);

                            let zero_cp = (id_delta as u16).wrapping_neg();
                            if zero_cp >= start && zero_cp <= end {
                                let z32 = u32::from(zero_cp);
                                if s32 < z32 {
                                    present.insert_range(s32, z32 - 1, blocked.as_ref());
                                }
                                if !present.contains(z32) {
                                    blocked.get_or_insert_with(CodepointBitset::new).insert(z32);
                                }
                                if z32 < e32 {
                                    present.insert_range(z32 + 1, e32, blocked.as_ref());
                                }
                            } else {
                                present.insert_range(s32, e32, blocked.as_ref());
                            }
                        } else if id_range_offset != 0xFFFF {
                            for cp in start..=end {
                                if let Some(gid) =
                                    f4.glyph_from_array(i, start, cp, id_delta, id_range_offset)
                                {
                                    let cp32 = u32::from(cp);
                                    let bit = classify_codepoint_bit(cp32);
                                    if bit != 0 {
                                        cov_bits |= bit;
                                    }
                                    if gid != 0 {
                                        if !blocked.as_ref().is_some_and(|b| b.contains(cp32)) {
                                            present.insert(cp32);
                                        }
                                    } else if !present.contains(cp32) {
                                        blocked
                                            .get_or_insert_with(CodepointBitset::new)
                                            .insert(cp32);
                                    }
                                }
                            }
                        }
                    }
                    true
                } else {
                    false
                }
            }
            (CmapFormat::SegmentedCoverage(_), Some(raw)) => {
                if let Some(f12) = RawFormat12::parse_sorted(raw) {
                    let mut si = 0usize;
                    for g in f12.groups.chunks_exact(12) {
                        let start = u32::from_be_bytes([g[0], g[1], g[2], g[3]]);
                        let end = u32::from_be_bytes([g[4], g[5], g[6], g[7]]);
                        let start_gid = u32::from_be_bytes([g[8], g[9], g[10], g[11]]);
                        if start_gid > u16::MAX as u32 {
                            continue;
                        }
                        let max_by_u32 = u32::MAX - start_gid;
                        let max_by_u16 = start.saturating_add((u16::MAX as u32) - start_gid);
                        let valid_end = end.min(max_by_u32).min(max_by_u16);
                        if start > valid_end {
                            continue;
                        }
                        update_coverage_for_range_cursor(&mut cov_bits, &mut si, start, valid_end);
                        if start_gid == 0 {
                            if start <= 0x10_FFFF && !present.contains(start) {
                                blocked
                                    .get_or_insert_with(CodepointBitset::new)
                                    .insert(start);
                            }
                            if start < valid_end {
                                present.insert_range(start + 1, valid_end, blocked.as_ref());
                            }
                        } else {
                            present.insert_range(start, valid_end, blocked.as_ref());
                        }
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };

        if !handled {
            subtable.codepoints(|cp| {
                if let Some(gid) = subtable.glyph_index(cp) {
                    let bit = classify_codepoint_bit(cp);
                    if bit != 0 {
                        cov_bits |= bit;
                    }
                    if cp <= 0x10_FFFF {
                        if gid.0 != 0 {
                            if !blocked.as_ref().is_some_and(|b| b.contains(cp)) {
                                present.insert(cp);
                            }
                        } else if !present.contains(cp) {
                            blocked.get_or_insert_with(CodepointBitset::new).insert(cp);
                        }
                    }
                }
            });
        }
    }

    present.clear_surrogates();
    let (total, ranges) = present.extract_ranges();
    Some((total, ranges, UnicodeCoverage::from_bits(cov_bits)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_ascii_lower_matches_byte_lowercase_across_all_256_values_and_8_lanes() {
        for lane in 0..8usize {
            for b in 0u8..=255u8 {
                // Fill adjacent lanes with 0xFF and 0x7F to catch any cross-lane carry leak.
                let mut bytes = [0xFFu8, 0x7F, 0x80, 0x41, 0x5A, 0x00, 0x5B, 0x40];
                bytes[lane] = b;
                let w = u64::from_le_bytes(bytes);
                let out = swar_ascii_lower_u64(w).to_le_bytes();
                for j in 0..8 {
                    assert_eq!(
                        out[j],
                        bytes[j].to_ascii_lowercase(),
                        "lane={lane} b=0x{b:02x} j={j}"
                    );
                }
            }
        }
    }

    #[test]
    fn cmp_ascii_ignore_case_and_trim_fast_match_std_for_utf8_and_c1() {
        let samples = [
            "",
            " ",
            "\t\r\n",
            "\u{00A0}Hello\u{00A0}",
            "\u{0085}NEL\u{0085}",
            "\u{3000}日本語\u{3000}",
            "ABCDEFGH_12345678",
            "abcdefgh_12345678",
            "ABCDEFGH_12345679",
            "ABCDEFGH\u{0080}\u{009F}XYZ",
            "abcdefgh\u{0080}\u{009F}xyz",
            "Foo\x7fBar",
        ];
        for s in samples {
            assert_eq!(trim_fast(s), s.trim(), "trim_fast mismatch for {s:?}");
        }
        for a in samples {
            for b in samples {
                assert_eq!(
                    cmp_ascii_ignore_case(a.as_bytes(), b.as_bytes()),
                    a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()),
                    "cmp_ascii_ignore_case mismatch for {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn codepoint_bitset_surrogates_and_plane_boundaries() {
        let mut bs = CodepointBitset::new();
        bs.insert_range(0x0041, 0x005A, None);
        bs.insert_range(0xD7FE, 0xE002, None);
        bs.insert_range(0xFFFF, 0x10002, None);
        bs.insert_range(0x10_FFFE, 0x11_0010, None);
        bs.clear_surrogates();
        let (total, ranges) = bs.extract_ranges();
        assert_eq!(
            ranges,
            alloc::vec![
                ScalarRange { start: 0x0041, end: 0x005A },
                ScalarRange { start: 0xD7FE, end: 0xD7FF },
                ScalarRange { start: 0xE000, end: 0xE002 },
                ScalarRange { start: 0xFFFF, end: 0x10002 },
                ScalarRange { start: 0x10_FFFE, end: 0x10_FFFF },
            ]
        );
        assert_eq!(total, 26 + 2 + 3 + 4 + 2);
    }
}
