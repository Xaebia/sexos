// SPDX-License-Identifier: GPL-3.0-only
//! Zero-allocation LUT formatting, escaping, FNV-1a streaming, and constant-time
//! comparison primitives for `sex-ops` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Two-digit ASCII decimal lookup table (`00`..`99`) for fast integer formatting.
const DEC_PAIRS: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

/// 256-byte LUT classifying bytes for JSON string escaping.
/// - `0`: pass through verbatim
/// - `1`: `"` -> `\"`
/// - `2`: `\` -> `\\`
/// - `3`: `\n` -> `\n`
/// - `4`: `\r` -> `\r`
/// - `5`: `\t` -> `\t`
/// - `6`: other C0 control (`0x00..=0x1F`) or DEL (`0x7F`) -> `\u00XX`
/// - `7`: `0xC2` (potential UTF-8 prefix for C1 control `U+0080..=U+009F`)
const JSON_ESC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 0x20 {
        t[i] = 6;
        i += 1;
    }
    t[b'"' as usize] = 1;
    t[b'\\' as usize] = 2;
    t[b'\n' as usize] = 3;
    t[b'\r' as usize] = 4;
    t[b'\t' as usize] = 5;
    t[0x7F] = 6;
    t[0xC2] = 7;
    t
};

/// 256-byte LUT classifying bytes for TOML basic-string escaping.
const TOML_ESC_LUT: [u8; 256] = JSON_ESC_LUT;

/// Format a `u64` into a 20-byte stack buffer, returning the formatted byte slice.
#[inline]
pub(crate) fn fmt_u64_buf(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut pos = 20usize;
    while n >= 100 {
        let rem = (n % 100) as usize;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem * 2];
        buf[pos + 1] = DEC_PAIRS[rem * 2 + 1];
    }
    if n < 10 {
        pos -= 1;
        buf[pos] = b'0' + (n as u8);
    } else {
        let rem = n as usize;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem * 2];
        buf[pos + 1] = DEC_PAIRS[rem * 2 + 1];
    }
    &buf[pos..]
}

#[inline]
pub(crate) fn push_u64(out: &mut String, n: u64) {
    let mut buf = [0u8; 20];
    let bytes = fmt_u64_buf(n, &mut buf);
    if let Ok(s) = core::str::from_utf8(bytes) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_u64_bytes(out: &mut Vec<u8>, n: u64) {
    let mut buf = [0u8; 20];
    out.extend_from_slice(fmt_u64_buf(n, &mut buf));
}

#[inline]
pub(crate) fn push_hex_u64(out: &mut String, n: u64) {
    let mut buf = [0u8; 16];
    let mut v = n;
    let mut i = 16usize;
    while i > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0x0f) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Push `s` with JSON string escaping (without enclosing quotes), bulk-copying
/// clean slices and escaping C0 (`0x00..=0x1F`), DEL (`0x7F`), and C1
/// (`U+0080..=U+009F`) control characters as `\u00XX`.
#[inline]
pub(crate) fn push_json_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < len {
        let code = JSON_ESC_LUT[bytes[i] as usize];
        if code == 0 {
            i += 1;
            continue;
        }
        if code == 7 {
            // Check for UTF-8 C1 control U+0080..=U+009F (0xC2, 0x80..=0x9F).
            if i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
                if start < i {
                    out.push_str(&s[start..i]);
                }
                push_unicode_escape_byte(out, bytes[i + 1]);
                i += 2;
                start = i;
            } else {
                i += 1;
            }
            continue;
        }

        if start < i {
            out.push_str(&s[start..i]);
        }
        match code {
            1 => out.push_str("\\\""),
            2 => out.push_str("\\\\"),
            3 => out.push_str("\\n"),
            4 => out.push_str("\\r"),
            5 => out.push_str("\\t"),
            _ => push_unicode_escape_byte(out, bytes[i]),
        }
        i += 1;
        start = i;
    }

    if start < len {
        out.push_str(&s[start..]);
    }
}

#[inline]
fn push_unicode_escape_byte(out: &mut String, b: u8) {
    let buf = [
        b'\\',
        b'u',
        b'0',
        b'0',
        HEX_LOWER[(b >> 4) as usize],
        HEX_LOWER[(b & 0x0f) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_escaped(out, s);
    out.push('"');
}

#[inline]
pub(crate) fn push_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

#[inline]
pub(crate) fn push_json_str_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, item);
    }
    out.push(']');
}

/// Zero-overhead streaming byte sink used to unify `ServerManifest::to_toml()`
/// and zero-allocation `ServerManifest::fingerprint()`.
pub(crate) trait ByteSink {
    fn write_bytes(&mut self, bytes: &[u8]);

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        self.write_bytes(&[b]);
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        let mut buf = [0u8; 20];
        self.write_bytes(fmt_u64_buf(n, &mut buf));
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_bytes(if v { b"true" } else { b"false" });
    }

    #[inline]
    fn write_toml_escaped(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let len = bytes.len();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < len {
            let code = TOML_ESC_LUT[bytes[i] as usize];
            if code == 0 {
                i += 1;
                continue;
            }
            if code == 7 {
                if i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
                    if start < i {
                        self.write_bytes(&bytes[start..i]);
                    }
                    let b = bytes[i + 1];
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX_LOWER[(b >> 4) as usize],
                        HEX_LOWER[(b & 0x0f) as usize],
                    ];
                    self.write_bytes(&esc);
                    i += 2;
                    start = i;
                } else {
                    i += 1;
                }
                continue;
            }
            if start < i {
                self.write_bytes(&bytes[start..i]);
            }
            match code {
                1 => self.write_bytes(b"\\\""),
                2 => self.write_bytes(b"\\\\"),
                3 => self.write_bytes(b"\\n"),
                4 => self.write_bytes(b"\\r"),
                5 => self.write_bytes(b"\\t"),
                _ => {
                    let b = bytes[i];
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX_LOWER[(b >> 4) as usize],
                        HEX_LOWER[(b & 0x0f) as usize],
                    ];
                    self.write_bytes(&esc);
                }
            }
            i += 1;
            start = i;
        }
        if start < len {
            self.write_bytes(&bytes[start..]);
        }
    }

    #[inline]
    fn write_toml_str_array(&mut self, items: &[String]) {
        self.write_byte(b'[');
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.write_bytes(b", ");
            }
            self.write_byte(b'"');
            self.write_toml_escaped(item);
            self.write_byte(b'"');
        }
        self.write_byte(b']');
    }
}

impl ByteSink for String {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        if let Ok(s) = core::str::from_utf8(bytes) {
            self.push_str(s);
        }
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.push_str(s);
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        if b < 0x80 {
            self.push(b as char);
        }
    }
}

/// Streaming 64-bit FNV-1a hasher implementing [`ByteSink`] with zero heap allocation.
pub(crate) struct Fnv1aSink {
    hash: u64,
}

impl Fnv1aSink {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            hash: 0xcbf2_9ce4_8422_2325,
        }
    }

    #[inline]
    pub(crate) const fn finish(self) -> u64 {
        self.hash
    }
}

impl ByteSink for Fnv1aSink {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.hash = h;
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        let mut h = self.hash ^ (b as u64);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        self.hash = h;
    }

    #[inline]
    fn write_toml_escaped(&mut self, s: &str) {
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let bytes = s.as_bytes();
        let len = bytes.len();
        let mut h = self.hash;
        let mut i = 0usize;
        while i < len {
            let b = bytes[i];
            let code = TOML_ESC_LUT[b as usize];
            if code == 0 {
                h = (h ^ (b as u64)).wrapping_mul(PRIME);
                i += 1;
                continue;
            }
            if code == 7 {
                if i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
                    let c = bytes[i + 1];
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX_LOWER[(c >> 4) as usize],
                        HEX_LOWER[(c & 0x0f) as usize],
                    ];
                    for &eb in &esc {
                        h = (h ^ (eb as u64)).wrapping_mul(PRIME);
                    }
                    i += 2;
                } else {
                    h = (h ^ (b as u64)).wrapping_mul(PRIME);
                    i += 1;
                }
                continue;
            }
            match code {
                1 => {
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                    h = (h ^ (b'"' as u64)).wrapping_mul(PRIME);
                }
                2 => {
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                }
                3 => {
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                    h = (h ^ (b'n' as u64)).wrapping_mul(PRIME);
                }
                4 => {
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                    h = (h ^ (b'r' as u64)).wrapping_mul(PRIME);
                }
                5 => {
                    h = (h ^ (b'\\' as u64)).wrapping_mul(PRIME);
                    h = (h ^ (b't' as u64)).wrapping_mul(PRIME);
                }
                _ => {
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX_LOWER[(b >> 4) as usize],
                        HEX_LOWER[(b & 0x0f) as usize],
                    ];
                    for &eb in &esc {
                        h = (h ^ (eb as u64)).wrapping_mul(PRIME);
                    }
                }
            }
            i += 1;
        }
        self.hash = h;
    }
}

/// Constant-time byte slice equality (resists token timing side channels).
#[inline]
pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    core::hint::black_box(diff) == 0
}

/// Normalize ASCII token by trimming whitespace, dropping `-`, `_`, ` `, and
/// lowercasing ASCII into a fixed stack buffer (zero heap allocation).
#[inline]
pub(crate) fn norm_ident_stack<'a>(s: &str, buf: &'a mut [u8; 32]) -> Option<&'a [u8]> {
    let mut len = 0usize;
    for b in s.trim().bytes() {
        if b == b'-' || b == b'_' || b == b' ' {
            continue;
        }
        if len >= buf.len() {
            return None;
        }
        buf[len] = b.to_ascii_lowercase();
        len += 1;
    }
    Some(&buf[..len])
}

/// Returns `true` if `s` contains any C0 control (`0x00..=0x1F`), DEL (`0x7F`),
/// or C1 control (`U+0080..=U+009F`). Auto-vectorizes cleanly on printable ASCII.
#[inline]
pub(crate) fn has_control_or_c1(s: &str) -> bool {
    let bytes = s.as_bytes();
    // Fast check: if all bytes are printable ASCII (0x20..=0x7E), immediately false.
    let mut non_printable_ascii = false;
    for &b in bytes {
        if b.wrapping_sub(0x20) >= 0x5F {
            non_printable_ascii = true;
            break;
        }
    }
    if !non_printable_ascii {
        return false;
    }
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == 0x7F {
            return true;
        }
        if b == 0xC2 && i + 1 < bytes.len() && (0x80..=0x9F).contains(&bytes[i + 1]) {
            return true;
        }
        i += 1;
    }
    false
}
