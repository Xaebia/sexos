// SPDX-License-Identifier: GPL-3.0-only
//! Files as they are on disk versus text as the editor holds it. The editor always
//! holds UTF-8 with `\n` line ends; a file can be UTF-8 (with or without a byte-order
//! mark), UTF-16 (either byte order, with its mark), or Windows-1252/Latin-1 when it
//! is not valid UTF-8, and its lines can end in `\n` or `\r\n`. Saving writes it back
//! the way it came, unless the person chose otherwise.

use alloc::vec;
use alloc::vec::Vec;
use crate::swar_zero_bytes;

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_NL: u64 = (b'\n' as u64) * SWAR_LO;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding { Utf8, Utf8Bom, Utf16Le, Utf16Be, Windows1252 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eol { Lf, CrLf }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format { pub encoding: Encoding, pub eol: Eol }

impl Default for Format { fn default() -> Self { Format { encoding: Encoding::Utf8, eol: Eol::Lf } } }

impl Encoding {
    pub fn name(self) -> &'static str {
        match self { Encoding::Utf8 => "UTF-8", Encoding::Utf8Bom => "UTF-8 BOM", Encoding::Utf16Le => "UTF-16 LE", Encoding::Utf16Be => "UTF-16 BE", Encoding::Windows1252 => "Windows-1252" }
    }
    /// The next choice when the person cycles through encodings.
    pub fn next(self) -> Encoding {
        match self { Encoding::Utf8 => Encoding::Utf8Bom, Encoding::Utf8Bom => Encoding::Utf16Le, Encoding::Utf16Le => Encoding::Utf16Be, Encoding::Utf16Be => Encoding::Windows1252, Encoding::Windows1252 => Encoding::Utf8 }
    }
    pub fn to_byte(self) -> u8 { self as u8 }
    pub fn from_byte(b: u8) -> Encoding {
        match b { 1 => Encoding::Utf8Bom, 2 => Encoding::Utf16Le, 3 => Encoding::Utf16Be, 4 => Encoding::Windows1252, _ => Encoding::Utf8 }
    }
}
impl Eol {
    pub fn name(self) -> &'static str { match self { Eol::Lf => "LF", Eol::CrLf => "CRLF" } }
}

/// Windows-1252's 0x80..0x9F; the rest of the byte range is Latin-1.
const CP1252: [u16; 32] = [
    0x20AC, 0xFFFD, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0xFFFD, 0x017D, 0xFFFD,
    0xFFFD, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0xFFFD, 0x017E, 0x0178,
];

#[inline]
fn cp1252_reverse(u: u32) -> Option<u8> {
    if u < 0x80 || (0xA0..=0xFF).contains(&u) {
        return Some(u as u8);
    }
    match u {
        0x20AC => Some(0x80), 0x201A => Some(0x82), 0x0192 => Some(0x83), 0x201E => Some(0x84),
        0x2026 => Some(0x85), 0x2020 => Some(0x86), 0x2021 => Some(0x87), 0x02C6 => Some(0x88),
        0x2030 => Some(0x89), 0x0160 => Some(0x8A), 0x2039 => Some(0x8B), 0x0152 => Some(0x8C),
        0x017D => Some(0x8E), 0x2018 => Some(0x91), 0x2019 => Some(0x92), 0x201C => Some(0x93),
        0x201D => Some(0x94), 0x2022 => Some(0x95), 0x2013 => Some(0x96), 0x2014 => Some(0x97),
        0x02DC => Some(0x98), 0x2122 => Some(0x99), 0x0161 => Some(0x9A), 0x203A => Some(0x9B),
        0x0153 => Some(0x9C), 0x017E => Some(0x9E), 0x0178 => Some(0x9F),
        _ => None,
    }
}

#[inline]
fn push_char(out: &mut Vec<u8>, c: char) {
    let mut b = [0u8; 4];
    out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
}

#[inline]
fn is_all_ascii(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        if (w & SWAR_HI) != 0 {
            return false;
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}

/// Counts `(lf, crlf)` in a single SWAR pass.
#[inline]
fn count_eol(bytes: &[u8]) -> (usize, usize) {
    let mut lf = 0usize;
    let mut crlf = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let mut m = swar_zero_bytes(w ^ SWAR_NL);
        while m != 0 {
            let off = m.trailing_zeros() as usize >> 3;
            let pos = i + off;
            lf += 1;
            if pos > 0 && bytes[pos - 1] == b'\r' {
                crlf += 1;
            }
            m &= m - 1;
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            lf += 1;
            if i > 0 && bytes[i - 1] == b'\r' {
                crlf += 1;
            }
        }
        i += 1;
    }
    (lf, crlf)
}

#[inline(always)]
fn read_u16<const LE: bool>(bytes: &[u8], off: usize) -> u16 {
    if LE {
        u16::from_le_bytes([bytes[off], bytes[off + 1]])
    } else {
        u16::from_be_bytes([bytes[off], bytes[off + 1]])
    }
}

fn decode_utf16_dir<const LE: bool>(bytes: &[u8]) -> Vec<u8> {
    let pairs = bytes.len() / 2;
    let mut out = Vec::with_capacity(pairs + pairs / 8);
    let mut i = 0usize;
    while i + 8 <= pairs {
        let off = i * 2;
        let u0 = read_u16::<LE>(bytes, off);
        let u1 = read_u16::<LE>(bytes, off + 2);
        let u2 = read_u16::<LE>(bytes, off + 4);
        let u3 = read_u16::<LE>(bytes, off + 6);
        let u4 = read_u16::<LE>(bytes, off + 8);
        let u5 = read_u16::<LE>(bytes, off + 10);
        let u6 = read_u16::<LE>(bytes, off + 12);
        let u7 = read_u16::<LE>(bytes, off + 14);
        if (u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7) < 0x80 {
            out.extend_from_slice(&[
                u0 as u8, u1 as u8, u2 as u8, u3 as u8,
                u4 as u8, u5 as u8, u6 as u8, u7 as u8,
            ]);
            i += 8;
            continue;
        }
        break;
    }
    while i < pairs {
        let off = i * 2;
        let u = read_u16::<LE>(bytes, off);
        if u < 0x80 {
            out.push(u as u8);
            i += 1;
            continue;
        }
        if (0xD800..=0xDBFF).contains(&u) {
            if i + 1 < pairs {
                let lo = read_u16::<LE>(bytes, off + 2);
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                    if let Some(c) = char::from_u32(cp) {
                        push_char(&mut out, c);
                    } else {
                        out.extend_from_slice("\u{FFFD}".as_bytes());
                    }
                    i += 2;
                    continue;
                }
            }
            out.extend_from_slice("\u{FFFD}".as_bytes());
            i += 1;
        } else if (0xDC00..=0xDFFF).contains(&u) {
            out.extend_from_slice("\u{FFFD}".as_bytes());
            i += 1;
        } else if u < 0x800 {
            out.extend_from_slice(&[(0xC0 | (u >> 6)) as u8, (0x80 | (u & 0x3F)) as u8]);
            i += 1;
        } else {
            out.extend_from_slice(&[
                (0xE0 | (u >> 12)) as u8,
                (0x80 | ((u >> 6) & 0x3F)) as u8,
                (0x80 | (u & 0x3F)) as u8,
            ]);
            i += 1;
        }
    }
    out
}

fn decode_utf16_fast<const LE: bool>(bytes: &[u8]) -> Vec<u8> {
    let pairs = bytes.len() / 2;
    let mut out = Vec::with_capacity(pairs + pairs / 8);
    let mut i = 0usize;
    while i < pairs {
        if i + 8 <= pairs {
            let off = i * 2;
            let u0 = read_u16::<LE>(bytes, off);
            let u1 = read_u16::<LE>(bytes, off + 2);
            let u2 = read_u16::<LE>(bytes, off + 4);
            let u3 = read_u16::<LE>(bytes, off + 6);
            let u4 = read_u16::<LE>(bytes, off + 8);
            let u5 = read_u16::<LE>(bytes, off + 10);
            let u6 = read_u16::<LE>(bytes, off + 12);
            let u7 = read_u16::<LE>(bytes, off + 14);
            if (u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7) < 0x80 {
                out.extend_from_slice(&[
                    u0 as u8, u1 as u8, u2 as u8, u3 as u8,
                    u4 as u8, u5 as u8, u6 as u8, u7 as u8,
                ]);
                i += 8;
                continue;
            }
        }
        let u = read_u16::<LE>(bytes, i * 2);
        if u < 0x80 {
            out.push(u as u8);
            i += 1;
        } else {
            let tail = decode_utf16_dir::<LE>(&bytes[i * 2..]);
            out.extend_from_slice(&tail);
            return out;
        }
    }
    out
}

fn decode_cp1252(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + bytes.len() / 4);
    for &b in bytes {
        if b < 0x80 {
            out.push(b);
        } else if b >= 0xA0 {
            out.extend_from_slice(&[0xC0 | (b >> 6), 0x80 | (b & 0x3F)]);
        } else {
            let cp = CP1252[(b - 0x80) as usize] as u32;
            if let Some(c) = char::from_u32(cp) {
                push_char(&mut out, c);
            } else {
                out.extend_from_slice("\u{FFFD}".as_bytes());
            }
        }
    }
    out
}

/// Reads a file's bytes into editor text, saying how it was stored.
pub fn decode(bytes: &[u8]) -> (Vec<u8>, Format) {
    let (text, encoding) = if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        (rest.to_vec(), Encoding::Utf8Bom)
    } else if bytes.starts_with(&[0xFF, 0xFE]) {
        (decode_utf16_fast::<true>(&bytes[2..]), Encoding::Utf16Le)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        (decode_utf16_fast::<false>(&bytes[2..]), Encoding::Utf16Be)
    } else if is_all_ascii(bytes) || core::str::from_utf8(bytes).is_ok() {
        (bytes.to_vec(), Encoding::Utf8)
    } else {
        (decode_cp1252(bytes), Encoding::Windows1252)
    };
    // The file's line ends are whatever most of its lines use.
    let (lf, crlf) = count_eol(&text);
    let eol = if crlf > 0 && crlf * 2 >= lf { Eol::CrLf } else { Eol::Lf };
    let text = if crlf > 0 { strip_cr(&text) } else { text };
    (text, Format { encoding, eol })
}

fn strip_cr(t: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0usize;
    while i < t.len() {
        if t[i] == b'\r' && t.get(i + 1) == Some(&b'\n') {
            i += 1;
            continue;
        }
        out.push(t[i]);
        i += 1;
    }
    out
}

fn push_crlf(text: &[u8], out: &mut Vec<u8>) {
    let mut start = 0usize;
    let mut i = 0usize;
    while i + 8 <= text.len() {
        let w = u64::from_le_bytes([
            text[i], text[i + 1], text[i + 2], text[i + 3],
            text[i + 4], text[i + 5], text[i + 6], text[i + 7],
        ]);
        let mut m = swar_zero_bytes(w ^ SWAR_NL);
        while m != 0 {
            let off = m.trailing_zeros() as usize >> 3;
            let nl = i + off;
            out.extend_from_slice(&text[start..nl]);
            out.push(b'\r');
            out.push(b'\n');
            start = nl + 1;
            m &= m - 1;
        }
        i += 8;
    }
    while i < text.len() {
        if text[i] == b'\n' {
            out.extend_from_slice(&text[start..i]);
            out.push(b'\r');
            out.push(b'\n');
            start = i + 1;
        }
        i += 1;
    }
    if start < text.len() {
        out.extend_from_slice(&text[start..]);
    }
}

fn encode_utf16_bytes<const LE: bool, const CRLF: bool>(text: &[u8]) -> Vec<u8> {
    if !CRLF && is_all_ascii(text) {
        let mut v = vec![0u8; 2 + text.len() * 2];
        if LE {
            v[0] = 0xFF;
            v[1] = 0xFE;
            for (dst, &b) in v[2..].chunks_exact_mut(2).zip(text) {
                dst[0] = b;
            }
        } else {
            v[0] = 0xFE;
            v[1] = 0xFF;
            for (dst, &b) in v[2..].chunks_exact_mut(2).zip(text) {
                dst[1] = b;
            }
        }
        return v;
    }
    let mut v = Vec::with_capacity(2 + text.len().saturating_mul(2) + if CRLF { text.len() / 16 } else { 0 });
    v.extend_from_slice(if LE { &[0xFF, 0xFE] } else { &[0xFE, 0xFF] });
    if let Ok(s) = core::str::from_utf8(text) {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                if CRLF && b == b'\n' {
                    if LE {
                        v.extend_from_slice(&[b'\r', 0, b'\n', 0]);
                    } else {
                        v.extend_from_slice(&[0, b'\r', 0, b'\n']);
                    }
                } else if LE {
                    v.extend_from_slice(&[b, 0]);
                } else {
                    v.extend_from_slice(&[0, b]);
                }
                i += 1;
            } else {
                let Some(c) = s[i..].chars().next() else { break };
                let mut ubuf = [0u16; 2];
                for u in c.encode_utf16(&mut ubuf) {
                    v.extend_from_slice(&if LE { u.to_le_bytes() } else { u.to_be_bytes() });
                }
                i += c.len_utf8();
            }
        }
    }
    v
}

/// Editor text to file bytes in `f`. Characters Windows-1252 cannot hold become `?`;
/// the count of those comes back so the editor can warn.
pub fn encode(text: &[u8], f: Format) -> (Vec<u8>, usize) {
    let crlf = f.eol == Eol::CrLf;
    match f.encoding {
        Encoding::Utf8 => {
            if !crlf {
                return (text.to_vec(), 0);
            }
            let mut out = Vec::with_capacity(text.len() + text.len() / 16);
            push_crlf(text, &mut out);
            (out, 0)
        }
        Encoding::Utf8Bom => {
            let mut out = Vec::with_capacity(3 + text.len() + if crlf { text.len() / 16 } else { 0 });
            out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
            if crlf {
                push_crlf(text, &mut out);
            } else {
                out.extend_from_slice(text);
            }
            (out, 0)
        }
        Encoding::Utf16Le => (
            if crlf { encode_utf16_bytes::<true, true>(text) } else { encode_utf16_bytes::<true, false>(text) },
            0,
        ),
        Encoding::Utf16Be => (
            if crlf { encode_utf16_bytes::<false, true>(text) } else { encode_utf16_bytes::<false, false>(text) },
            0,
        ),
        Encoding::Windows1252 => {
            let mut v = Vec::with_capacity(text.len() + if crlf { text.len() / 16 } else { 0 });
            let mut lost = 0usize;
            if let Ok(s) = core::str::from_utf8(text) {
                let bytes = s.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b < 0x80 {
                        if crlf && b == b'\n' {
                            v.push(b'\r');
                        }
                        v.push(b);
                        i += 1;
                    } else {
                        let Some(c) = s[i..].chars().next() else { break };
                        match cp1252_reverse(c as u32) {
                            Some(cb) => v.push(cb),
                            None => { v.push(b'?'); lost += 1; }
                        }
                        i += c.len_utf8();
                    }
                }
            }
            (v, lost)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cp1252_table_round_trips_and_rejects_unmapped() {
        for b in 0u8..=255 {
            if matches!(b, 0x81 | 0x8D | 0x8F | 0x90 | 0x9D) {
                continue;
            }
            let cp = if (0x80..=0x9F).contains(&b) {
                CP1252[(b - 0x80) as usize] as u32
            } else {
                b as u32
            };
            assert_eq!(cp1252_reverse(cp), Some(b), "byte={b:#x} cp={cp:#x}");
        }
        assert_eq!(cp1252_reverse(0xFFFD), None);
        assert_eq!(cp1252_reverse(0x2603), None); // ☃
        assert_eq!(
            encode("€ and ☃".as_bytes(), Format { encoding: Encoding::Windows1252, eol: Eol::Lf }),
            (alloc::vec![0x80, b' ', b'a', b'n', b'd', b' ', b'?'], 1)
        );
        // UTF-16 surrogate pair + lone surrogate replacement + CRLF edges.
        let src = "😀\r\nGrüße\r\n\r\nend";
        for enc in [Encoding::Utf8, Encoding::Utf8Bom, Encoding::Utf16Le, Encoding::Utf16Be] {
            let (raw, lost) = encode(src.replace("\r\n", "\n").as_bytes(), Format { encoding: enc, eol: Eol::CrLf });
            assert_eq!(lost, 0);
            let (back, fmt) = decode(&raw);
            assert_eq!(back, src.replace("\r\n", "\n").as_bytes());
            assert_eq!(fmt, Format { encoding: enc, eol: Eol::CrLf });
        }
        // Lone high surrogate becomes U+FFFD.
        let bad_u16 = [0xFF, 0xFE, 0x00, 0xD8, b'a', 0];
        assert_eq!(decode(&bad_u16).0, "\u{FFFD}a".as_bytes());
    }
}
