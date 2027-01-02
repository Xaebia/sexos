// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Record lines: `[tag] key=value key="a value with spaces"`.
//!
//! This is how a SexOS driver reports: one line per fact, on the serial record
//! stream. Gates read them in QEMU, Spindle `hw save` collects them on a real
//! machine, and `scripts/hw_report.py` and `scripts/hardware_list.py` turn them
//! into verdicts and the public hardware list. [`Record`] makes lines those tools
//! can always parse: tags of `[a-z0-9_.]`, keys of `[A-Za-z0-9_]`, and values
//! quoted when they hold a space (inner quotes become `'`). Lines are built in a
//! fixed buffer (no allocation) and cut at [`MAX_LINE`] bytes.
#![forbid(unsafe_code)]

pub const MAX_LINE: usize = 240;

pub(crate) const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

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

#[inline]
pub(crate) fn fmt_hex_u32(mut v: u32, buf: &mut [u8; 8]) -> &[u8] {
    if v == 0 {
        buf[7] = b'0';
        return &buf[7..8];
    }
    let mut i = 8;
    while v != 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xf) as usize];
        v >>= 4;
    }
    &buf[i..8]
}

#[inline]
pub(crate) fn fmt_hex_u64(mut v: u64, buf: &mut [u8; 16]) -> &[u8] {
    if v == 0 {
        buf[15] = b'0';
        return &buf[15..16];
    }
    let mut i = 16;
    while v != 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xf) as usize];
        v >>= 4;
    }
    &buf[i..16]
}

#[inline]
pub(crate) fn fmt_dec_u64(mut v: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = 20;
    while v >= 100 {
        let rem = (v % 100) as usize * 2;
        v /= 100;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = v as usize * 2;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + v as u8;
    }
    &buf[i..20]
}

#[inline]
pub(crate) fn fmt_dec_i64(v: i64, buf: &mut [u8; 21]) -> &[u8] {
    let mut u = v.unsigned_abs();
    let mut i = 21;
    while u >= 100 {
        let rem = (u % 100) as usize * 2;
        u /= 100;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    }
    if u >= 10 {
        let rem = u as usize * 2;
        i -= 2;
        buf[i] = DEC_PAIRS[rem];
        buf[i + 1] = DEC_PAIRS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + u as u8;
    }
    if v < 0 {
        i -= 1;
        buf[i] = b'-';
    }
    &buf[i..21]
}

/// Where finished lines go: the serial record stream on SexOS, a `Vec` in tests.
pub trait Sink {
    fn line(&mut self, line: &str);
}

impl<S: Sink + ?Sized> Sink for &mut S {
    fn line(&mut self, line: &str) { (**self).line(line) }
}

/// A sink that drops everything (a driver used where nobody listens).
pub struct Quiet;
impl Sink for Quiet { fn line(&mut self, _: &str) {} }

/// Whether `tag` is a valid record tag: `[a-z0-9_]` words joined by single dots.
pub fn valid_tag(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    if bytes.is_empty() { return false; }
    let mut prev_dot = true;
    for &b in bytes {
        if b == b'.' {
            if prev_dot { return false; }
            prev_dot = true;
        } else if b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' {
            prev_dot = false;
        } else {
            return false;
        }
    }
    !prev_dot
}

struct Line { buf: [u8; MAX_LINE], len: usize }

impl Line {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.len < MAX_LINE {
            self.buf[self.len] = b;
            self.len += 1;
        }
    }
    #[inline]
    fn push_bytes(&mut self, s: &[u8]) {
        let avail = MAX_LINE - self.len;
        let take = s.len().min(avail);
        if take > 0 {
            self.buf[self.len..self.len + take].copy_from_slice(&s[..take]);
            self.len += take;
        }
    }
    #[inline]
    fn push_char(&mut self, c: char) {
        if c.is_ascii() {
            self.push_byte(c as u8);
        } else {
            let mut tmp = [0u8; 4];
            self.push_bytes(c.encode_utf8(&mut tmp).as_bytes());
        }
    }
    fn as_str(&self) -> &str {
        // Cut back to a char boundary if a multi-byte char was split at the end.
        let mut n = self.len;
        if n > 0 && self.buf[n - 1] >= 0x80 {
            let mut start = n - 1;
            while start > 0 && (self.buf[start] & 0xC0) == 0x80 {
                start -= 1;
            }
            let lead = self.buf[start];
            let expected = if lead < 0x80 { 1 } else if lead < 0xE0 { 2 } else if lead < 0xF0 { 3 } else { 4 };
            if start + expected > n {
                n = start;
            }
        }
        while core::str::from_utf8(&self.buf[..n]).is_err() { n -= 1; }
        core::str::from_utf8(&self.buf[..n]).unwrap_or("")
    }
}

/// One record line under construction. Built with chained calls and sent with
/// [`Record::emit`]:
///
/// ```
/// # use harness::record::{Record, Sink};
/// # struct V(Vec<String>); impl Sink for V { fn line(&mut self, l: &str) { self.0.push(l.into()) } }
/// # let mut out = V(Vec::new());
/// Record::new("edu.ready").hex("id", 0x0100_00ed).num("n", 3).text("mode", "msi x").emit(&mut out);
/// assert_eq!(out.0[0], "[edu.ready] id=0x10000ed n=3 mode=\"msi x\"");
/// ```
pub struct Record { line: Line }

impl Record {
    /// Starts a line. An invalid tag is replaced by `harness.bad_tag` (and the
    /// line still goes out), so a typo shows up instead of vanishing.
    #[inline]
    pub fn new(tag: &str) -> Record {
        let mut line = Line { buf: [0; MAX_LINE], len: 0 };
        let tag = if valid_tag(tag) { tag } else { "harness.bad_tag" };
        line.push_byte(b'[');
        line.push_bytes(tag.as_bytes());
        line.push_byte(b']');
        Record { line }
    }
    #[inline]
    fn key(&mut self, key: &str) {
        self.line.push_byte(b' ');
        let bytes = key.as_bytes();
        if bytes.is_empty() {
            self.line.push_bytes(b"_=");
            return;
        }
        if bytes.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_') {
            self.line.push_bytes(bytes);
            self.line.push_byte(b'=');
            return;
        }
        for c in key.chars() {
            let b = if c.is_ascii_alphanumeric() || c == '_' { c as u8 } else { b'_' };
            self.line.push_byte(b);
        }
        self.line.push_byte(b'=');
    }
    #[inline]
    pub fn num(mut self, key: &str, value: u64) -> Record {
        self.key(key);
        let mut tmp = [0u8; 20];
        self.line.push_bytes(fmt_dec_u64(value, &mut tmp));
        self
    }
    #[inline]
    pub fn int(mut self, key: &str, value: i64) -> Record {
        self.key(key);
        let mut tmp = [0u8; 21];
        self.line.push_bytes(fmt_dec_i64(value, &mut tmp));
        self
    }
    #[inline]
    pub fn hex(mut self, key: &str, value: u64) -> Record {
        self.key(key);
        self.line.push_bytes(b"0x");
        let mut tmp = [0u8; 16];
        self.line.push_bytes(fmt_hex_u64(value, &mut tmp));
        self
    }
    #[inline]
    pub fn flag(mut self, key: &str, value: bool) -> Record {
        self.key(key);
        self.line.push_byte(if value { b'1' } else { b'0' });
        self
    }
    /// Text; quoted when it holds whitespace, `"` or nothing. Control characters
    /// become `?` so one record is always one line.
    #[inline]
    pub fn text(mut self, key: &str, value: &str) -> Record {
        self.key(key);
        let bytes = value.as_bytes();
        if bytes.is_empty() {
            self.line.push_bytes(b"\"\"");
            return self;
        }
        if value.is_ascii() {
            let mut quote = false;
            let mut clean = false;
            for &b in bytes {
                if matches!(b, 0x09..=0x0D | 0x20) || b == b'"' {
                    quote = true;
                }
                if b == b'"' || b < 0x20 || b == 0x7F {
                    clean = true;
                }
            }
            if !clean {
                if quote { self.line.push_byte(b'"'); }
                self.line.push_bytes(bytes);
                if quote { self.line.push_byte(b'"'); }
                return self;
            }
            if quote { self.line.push_byte(b'"'); }
            let mut len = self.line.len;
            for &b in bytes {
                if len >= MAX_LINE { break; }
                self.line.buf[len] = if b == b'"' {
                    b'\''
                } else if b < 0x20 || b == 0x7F {
                    b'?'
                } else {
                    b
                };
                len += 1;
            }
            self.line.len = len;
            if quote { self.line.push_byte(b'"'); }
            return self;
        }
        let quote = value.chars().any(|c| c.is_whitespace() || c == '"');
        if quote { self.line.push_byte(b'"'); }
        for c in value.chars() {
            if self.line.len >= MAX_LINE { break; }
            let c = match c {
                '"' => '\'',
                c if c.is_control() => '?',
                c if quote || !c.is_whitespace() => c,
                _ => '_',
            };
            self.line.push_char(c);
        }
        if quote { self.line.push_byte(b'"'); }
        self
    }
    /// Bytes as unbroken hex (an EDID, a descriptor). `hw_report.py --seeds`
    /// turns such fields into fuzz seeds.
    #[inline]
    pub fn bytes(mut self, key: &str, value: &[u8]) -> Record {
        self.key(key);
        let mut len = self.line.len;
        let avail = MAX_LINE - len;
        let full = value.len().min(avail / 2);
        for &b in &value[..full] {
            self.line.buf[len] = HEX_LOWER[(b >> 4) as usize];
            self.line.buf[len + 1] = HEX_LOWER[(b & 0xf) as usize];
            len += 2;
        }
        if full < value.len() && len < MAX_LINE {
            self.line.buf[len] = HEX_LOWER[(value[full] >> 4) as usize];
            len += 1;
        }
        self.line.len = len;
        self
    }
    #[inline]
    pub fn as_str(&self) -> &str { self.line.as_str() }
    #[inline]
    pub fn emit<S: Sink>(self, sink: &mut S) { sink.line(self.line.as_str()) }
}
