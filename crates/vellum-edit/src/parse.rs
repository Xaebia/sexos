//! A forgiving tokenizer and object parser over the raw file bytes.

use std::collections::HashSet;

use crate::cos::{Dict, ObjId, Object, Stream};

const CLASS_WHITE: u8 = 1;
const CLASS_DELIM: u8 = 2;

const CHAR_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'\0' as usize] = CLASS_WHITE;
    t[b'\t' as usize] = CLASS_WHITE;
    t[b'\n' as usize] = CLASS_WHITE;
    t[b'\x0c' as usize] = CLASS_WHITE;
    t[b'\r' as usize] = CLASS_WHITE;
    t[b' ' as usize] = CLASS_WHITE;
    t[b'(' as usize] = CLASS_DELIM;
    t[b')' as usize] = CLASS_DELIM;
    t[b'<' as usize] = CLASS_DELIM;
    t[b'>' as usize] = CLASS_DELIM;
    t[b'[' as usize] = CLASS_DELIM;
    t[b']' as usize] = CLASS_DELIM;
    t[b'{' as usize] = CLASS_DELIM;
    t[b'}' as usize] = CLASS_DELIM;
    t[b'/' as usize] = CLASS_DELIM;
    t[b'%' as usize] = CLASS_DELIM;
    t
};

pub(crate) const HEX_VAL: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    t
};

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SPLAT_LF: u64 = SWAR_LO * (b'\n' as u64);
const SPLAT_CR: u64 = SWAR_LO * (b'\r' as u64);
const SPLAT_LPAREN: u64 = SWAR_LO * (b'(' as u64);
const SPLAT_RPAREN: u64 = SWAR_LO * (b')' as u64);
const SPLAT_BSLASH: u64 = SWAR_LO * (b'\\' as u64);

#[inline(always)]
fn has_zero_byte(x: u64) -> u64 {
    x.wrapping_sub(SWAR_LO) & !x & SWAR_HI
}

#[inline]
pub(crate) fn find_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let splat = SWAR_LO * (needle as u64);
    let len = hay.len();
    let mut i = 0usize;
    while i + 8 <= len {
        let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let m = has_zero_byte(w ^ splat);
        if m != 0 {
            return Some(i + ((m.trailing_zeros() as usize) >> 3));
        }
        i += 8;
    }
    while i < len {
        if hay[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn rfind_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let splat = SWAR_LO * (needle as u64);
    let mut end = hay.len();
    while end >= 8 {
        let base = end - 8;
        let w = u64::from_le_bytes(hay[base..end].try_into().unwrap());
        let mut m = has_zero_byte(w ^ splat);
        while m != 0 {
            let lane = 7 - ((m.leading_zeros() as usize) >> 3);
            let at = base + lane;
            if hay[at] == needle {
                return Some(at);
            }
            m ^= 0x80u64 << (lane * 8);
        }
        end = base;
    }
    for i in (0..end).rev() {
        if hay[i] == needle {
            return Some(i);
        }
    }
    None
}

#[inline(always)]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline(always)]
pub fn is_white(b: u8) -> bool {
    CHAR_CLASS[b as usize] == CLASS_WHITE
}

#[inline(always)]
pub fn is_delim(b: u8) -> bool {
    CHAR_CLASS[b as usize] == CLASS_DELIM
}

/// A cursor over the bytes.
pub struct Parser<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

/// How a stream's `/Length` given as an indirect reference gets resolved.
pub type LengthResolver<'r> = &'r dyn Fn(ObjId) -> Option<i64>;

impl<'a> Parser<'a> {
    #[inline]
    pub fn new(data: &'a [u8], pos: usize) -> Parser<'a> {
        Parser { data, pos }
    }

    #[inline(always)]
    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    #[inline]
    pub fn skip_ws(&mut self) {
        let data = self.data;
        let len = data.len();
        let mut pos = self.pos;
        while pos < len {
            let b = data[pos];
            if CHAR_CLASS[b as usize] == CLASS_WHITE {
                pos += 1;
            } else if b == b'%' {
                pos += 1;
                while pos + 8 <= len {
                    let w = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                    let m = has_zero_byte(w ^ SPLAT_LF) | has_zero_byte(w ^ SPLAT_CR);
                    if m != 0 {
                        pos += (m.trailing_zeros() as usize) >> 3;
                        break;
                    }
                    pos += 8;
                }
                while pos < len {
                    let c = data[pos];
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                    pos += 1;
                }
            } else {
                break;
            }
        }
        self.pos = pos;
    }

    /// Reads a bare keyword or number token (no delimiters).
    #[inline]
    pub fn word(&mut self) -> &'a [u8] {
        self.skip_ws();
        let data = self.data;
        let len = data.len();
        let start = self.pos;
        let mut pos = start;
        while pos < len && CHAR_CLASS[data[pos] as usize] == 0 {
            pos += 1;
        }
        self.pos = pos;
        &data[start..pos]
    }

    #[inline]
    pub fn expect_word(&mut self, w: &[u8]) -> bool {
        let save = self.pos;
        if self.word() == w {
            true
        } else {
            self.pos = save;
            false
        }
    }

    #[inline]
    pub fn uint(&mut self) -> Option<u64> {
        let save = self.pos;
        self.skip_ws();
        let data = self.data;
        let len = data.len();
        let start = self.pos;
        let mut pos = start;
        let mut val = 0u64;
        while pos < len {
            let b = data[pos];
            let d = b.wrapping_sub(b'0');
            if d <= 9 {
                match val.checked_mul(10).and_then(|v| v.checked_add(d as u64)) {
                    Some(v) => val = v,
                    None => {
                        self.pos = save;
                        return None;
                    }
                }
                pos += 1;
            } else if CHAR_CLASS[b as usize] != 0 {
                break;
            } else {
                self.pos = save;
                return None;
            }
        }
        if pos == start {
            self.pos = save;
            return None;
        }
        self.pos = pos;
        Some(val)
    }

    /// Parses `n g obj <object> endobj` at the cursor.
    pub fn indirect(&mut self, len: LengthResolver) -> Option<(ObjId, Object)> {
        let num = self.uint()?;
        let gen = self.uint()?;
        if !self.expect_word(b"obj") {
            return None;
        }
        let obj = self.object(len, 0)?;
        Some((ObjId(num as u32, gen as u16), obj))
    }

    /// Parses one object; dictionaries followed by `stream` become streams.
    pub fn object(&mut self, len: LengthResolver, depth: usize) -> Option<Object> {
        if depth > 64 {
            return None;
        }
        self.skip_ws();
        let b = self.peek()?;
        match b {
            b'/' => {
                self.pos += 1;
                Some(Object::Name(self.name_body()))
            }
            b'(' => {
                self.pos += 1;
                Some(Object::Str(self.literal()))
            }
            b'<' if self.data.get(self.pos + 1) == Some(&b'<') => {
                self.pos += 2;
                let dict = self.dict_body(len, depth)?;
                let save = self.pos;
                if self.expect_word(b"stream") {
                    Some(Object::Stream(self.stream_body(dict, len)?))
                } else {
                    self.pos = save;
                    Some(Object::Dict(dict))
                }
            }
            b'<' => {
                self.pos += 1;
                Some(Object::Str(self.hex()))
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    match self.peek()? {
                        b']' => {
                            self.pos += 1;
                            break;
                        }
                        _ => items.push(self.object(len, depth + 1)?),
                    }
                }
                Some(Object::Array(items))
            }
            _ => {
                let save = self.pos;
                let w = self.word();
                match w {
                    b"true" => Some(Object::Bool(true)),
                    b"false" => Some(Object::Bool(false)),
                    b"null" => Some(Object::Null),
                    _ => {
                        let n = parse_number(w)?;
                        if let Object::Int(i) = n {
                            // `n g R`?
                            if i >= 0 {
                                let after = self.pos;
                                if let Some(g) = self.uint() {
                                    if self.expect_word(b"R") {
                                        return Some(Object::Ref(ObjId(i as u32, g as u16)));
                                    }
                                }
                                self.pos = after;
                            }
                        }
                        if w.is_empty() {
                            self.pos = save;
                            return None;
                        }
                        Some(n)
                    }
                }
            }
        }
    }

    fn name_body(&mut self) -> Vec<u8> {
        let data = self.data;
        let len = data.len();
        let start = self.pos;
        let mut pos = start;
        let mut has_hash = false;
        while pos < len {
            let b = data[pos];
            if CHAR_CLASS[b as usize] != 0 {
                break;
            }
            if b == b'#' {
                has_hash = true;
            }
            pos += 1;
        }
        self.pos = pos;
        let raw = &data[start..pos];
        if !has_hash {
            return raw.to_vec();
        }
        let mut out = Vec::with_capacity(raw.len());
        let mut i = 0usize;
        let mut chunk_start = 0usize;
        while i < raw.len() {
            if raw[i] == b'#' && i + 2 < raw.len() {
                let hi = HEX_VAL[raw[i + 1] as usize];
                let lo = HEX_VAL[raw[i + 2] as usize];
                if hi < 16 && lo < 16 {
                    if i > chunk_start {
                        out.extend_from_slice(&raw[chunk_start..i]);
                    }
                    out.push((hi << 4) | lo);
                    i += 3;
                    chunk_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if chunk_start < raw.len() {
            out.extend_from_slice(&raw[chunk_start..]);
        }
        out
    }

    fn literal(&mut self) -> Vec<u8> {
        let data = self.data;
        let len = data.len();
        let mut pos = self.pos;
        let mut out = Vec::new();
        let mut depth = 1usize;
        while pos < len {
            let chunk_start = pos;
            while pos + 8 <= len {
                let w = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
                let m = has_zero_byte(w ^ SPLAT_LPAREN)
                    | has_zero_byte(w ^ SPLAT_RPAREN)
                    | has_zero_byte(w ^ SPLAT_BSLASH);
                if m != 0 {
                    pos += (m.trailing_zeros() as usize) >> 3;
                    break;
                }
                pos += 8;
            }
            while pos < len {
                let c = data[pos];
                if c == b'(' || c == b')' || c == b'\\' {
                    break;
                }
                pos += 1;
            }
            if pos > chunk_start {
                out.extend_from_slice(&data[chunk_start..pos]);
            }
            if pos >= len {
                break;
            }
            let b = data[pos];
            pos += 1;
            match b {
                b'(' => {
                    depth += 1;
                    out.push(b);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push(b);
                }
                b'\\' => {
                    if pos >= len {
                        break;
                    }
                    let e = data[pos];
                    pos += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'\r' => {
                            if pos < len && data[pos] == b'\n' {
                                pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut v = (e - b'0') as u32;
                            for _ in 0..2 {
                                if pos < len {
                                    let d = data[pos];
                                    if (b'0'..=b'7').contains(&d) {
                                        v = v * 8 + (d - b'0') as u32;
                                        pos += 1;
                                        continue;
                                    }
                                }
                                break;
                            }
                            out.push(v as u8);
                        }
                        other => out.push(other),
                    }
                }
                _ => out.push(b),
            }
        }
        self.pos = pos;
        out
    }

    fn hex(&mut self) -> Vec<u8> {
        let rest = &self.data[self.pos..];
        let body = match find_byte(rest, b'>') {
            Some(end) => {
                self.pos += end + 1;
                &rest[..end]
            }
            None => {
                self.pos = self.data.len();
                rest
            }
        };
        let mut out = Vec::with_capacity((body.len() + 1) / 2);
        let mut hi: u8 = 0xFF;
        let mut i = 0usize;
        let mut stage = [0u8; 64];
        while i < body.len() {
            if hi == 0xFF && i + 8 <= body.len() {
                let mut produced = 0usize;
                while i + 8 <= body.len() {
                    let h0 = HEX_VAL[body[i] as usize];
                    let h1 = HEX_VAL[body[i + 1] as usize];
                    let h2 = HEX_VAL[body[i + 2] as usize];
                    let h3 = HEX_VAL[body[i + 3] as usize];
                    let h4 = HEX_VAL[body[i + 4] as usize];
                    let h5 = HEX_VAL[body[i + 5] as usize];
                    let h6 = HEX_VAL[body[i + 6] as usize];
                    let h7 = HEX_VAL[body[i + 7] as usize];
                    if (h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7) >= 16 {
                        break;
                    }
                    stage[produced] = (h0 << 4) | h1;
                    stage[produced + 1] = (h2 << 4) | h3;
                    stage[produced + 2] = (h4 << 4) | h5;
                    stage[produced + 3] = (h6 << 4) | h7;
                    produced += 4;
                    i += 8;
                    if produced == 64 {
                        out.extend_from_slice(&stage);
                        produced = 0;
                    }
                }
                if produced > 0 {
                    out.extend_from_slice(&stage[..produced]);
                }
                if i >= body.len() {
                    break;
                }
            }
            let v = HEX_VAL[body[i] as usize];
            i += 1;
            if v < 16 {
                if hi == 0xFF {
                    hi = v;
                } else {
                    out.push((hi << 4) | v);
                    hi = 0xFF;
                }
            }
        }
        if hi != 0xFF {
            out.push(hi << 4);
        }
        out
    }

    fn dict_body(&mut self, len: LengthResolver, depth: usize) -> Option<Dict> {
        let mut d = Dict::new();
        let mut seen_hashes: Option<HashSet<u64>> = None;
        loop {
            self.skip_ws();
            match self.peek()? {
                b'>' => {
                    self.pos += 1;
                    if self.peek() == Some(b'>') {
                        self.pos += 1;
                    }
                    return Some(d);
                }
                b'/' => {
                    self.pos += 1;
                    let k = self.name_body();
                    let v = self.object(len, depth + 1)?;
                    // A null value means the key is absent (7.3.7).
                    if v != Object::Null {
                        if let Some(hashes) = seen_hashes.as_mut() {
                            if !hashes.insert(fnv1a(&k)) {
                                d.0.retain(|(kk, _)| kk != &k);
                            }
                        } else if d.0.len() < 16 {
                            if let Some(pos) = d.0.iter().position(|(kk, _)| kk == &k) {
                                d.0.remove(pos);
                            }
                        } else {
                            let mut hashes = HashSet::with_capacity(32);
                            for (kk, _) in &d.0 {
                                hashes.insert(fnv1a(kk));
                            }
                            if !hashes.insert(fnv1a(&k)) {
                                d.0.retain(|(kk, _)| kk != &k);
                            }
                            seen_hashes = Some(hashes);
                        }
                        d.0.push((k, v));
                    }
                }
                _ => {
                    // Junk inside a dictionary: skip one token.
                    let w = self.word();
                    if w.is_empty() {
                        self.pos += 1;
                    }
                }
            }
        }
    }

    fn stream_body(&mut self, dict: Dict, len: LengthResolver) -> Option<Stream> {
        // EOL after `stream`: CRLF or LF (CR alone tolerated).
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let start = self.pos;
        let declared = match dict.get(b"Length") {
            Some(Object::Int(n)) => Some(*n),
            Some(Object::Ref(r)) => len(*r),
            _ => None,
        };
        if let Some(n) = declared {
            if n >= 0 {
                let end = start.checked_add(n as usize)?;
                if end <= self.data.len() {
                    let mut p = Parser::new(self.data, end);
                    if p.expect_word(b"endstream") {
                        self.pos = p.pos;
                        return Some(Stream {
                            dict,
                            data: self.data[start..end].to_vec(),
                        });
                    }
                }
            }
        }
        // Wrong or missing length: search for `endstream`.
        let rel = find(&self.data[start..], b"endstream")?;
        let mut end = start + rel;
        if end > start && self.data[end - 1] == b'\n' {
            end -= 1;
        }
        if end > start && self.data[end - 1] == b'\r' {
            end -= 1;
        }
        self.pos = start + rel + b"endstream".len();
        Some(Stream {
            dict,
            data: self.data[start..end].to_vec(),
        })
    }
}

#[inline]
pub fn parse_number(w: &[u8]) -> Option<Object> {
    if w.is_empty() {
        return None;
    }
    // Fast path for integers (optional leading '+' or '-' followed by ASCII digits).
    let (neg, digits) = match w[0] {
        b'-' => (true, &w[1..]),
        b'+' => (false, &w[1..]),
        _ => (false, w),
    };
    if !digits.is_empty() {
        let mut acc = 0u64;
        let mut ok = true;
        for &b in digits {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                ok = false;
                break;
            }
            match acc.checked_mul(10).and_then(|v| v.checked_add(d as u64)) {
                Some(v) => acc = v,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if neg {
                if acc <= (i64::MAX as u64) + 1 {
                    return Some(Object::Int(acc.wrapping_neg() as i64));
                }
            } else if acc <= i64::MAX as u64 {
                return Some(Object::Int(acc as i64));
            }
        }
    }
    // Reals: `.5`, `-.5`, `4.`, also tolerate `--5` written by some producers.
    let s = std::str::from_utf8(w).ok()?;
    let t = s.trim_start_matches('+');
    let t = if t.starts_with("--") { &t[1..] } else { t };
    if t.bytes()
        .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        && t.bytes().any(|b| b.is_ascii_digit())
    {
        return t.parse::<f64>().ok().map(Object::Real);
    }
    None
}

pub fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let n = needle.len();
    if n == 0 {
        return Some(0);
    }
    if n > hay.len() {
        return None;
    }
    if n == 1 {
        return find_byte(hay, needle[0]);
    }
    let last = n - 1;
    let limit = hay.len() - last;
    let splat0 = SWAR_LO * (needle[0] as u64);
    let splat_last = SWAR_LO * (needle[last] as u64);
    let mut i = 0usize;
    while i + 8 <= limit {
        let w0 = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(hay[i + last..i + last + 8].try_into().unwrap());
        let mut mask = has_zero_byte(w0 ^ splat0) & has_zero_byte(w1 ^ splat_last);
        while mask != 0 {
            let lane = (mask.trailing_zeros() as usize) >> 3;
            let at = i + lane;
            if &hay[at..at + n] == needle {
                return Some(at);
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < limit {
        if hay[i] == needle[0] && hay[i + last] == needle[last] && &hay[i..i + n] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

pub fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let n = needle.len();
    if n == 0 {
        return Some(hay.len());
    }
    if n > hay.len() {
        return None;
    }
    if n == 1 {
        return rfind_byte(hay, needle[0]);
    }
    let last = n - 1;
    let limit = hay.len() - last;
    let splat0 = SWAR_LO * (needle[0] as u64);
    let splat_last = SWAR_LO * (needle[last] as u64);
    let mut end = limit;
    while end >= 8 {
        let base = end - 8;
        let w0 = u64::from_le_bytes(hay[base..end].try_into().unwrap());
        let w1 = u64::from_le_bytes(hay[base + last..end + last].try_into().unwrap());
        let mut mask = has_zero_byte(w0 ^ splat0) & has_zero_byte(w1 ^ splat_last);
        while mask != 0 {
            let lane = 7 - ((mask.leading_zeros() as usize) >> 3);
            let at = base + lane;
            if &hay[at..at + n] == needle {
                return Some(at);
            }
            mask ^= 0x80u64 << (lane * 8);
        }
        end = base;
    }
    for at in (0..end).rev() {
        if hay[at] == needle[0] && hay[at + last] == needle[last] && &hay[at..at + n] == needle {
            return Some(at);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn baseline_find(hay: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        hay.windows(needle.len()).position(|w| w == needle)
    }

    fn baseline_rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(hay.len());
        }
        hay.windows(needle.len()).rposition(|w| w == needle)
    }

    #[test]
    fn swar_find_and_rfind_parity_including_borrow_cases() {
        // Test byte sequences like [b, b+1] that trigger SWAR borrow false-positives in has_zero_byte.
        let mut tricky = vec![0u8; 64];
        for i in 0..64 {
            tricky[i] = (i as u8).wrapping_mul(3) ^ 0x55;
        }
        // Place exact [b'e', b'f'] (diff 1 -> borrow trap) and real needles at every alignment 0..=8.
        for offset in 0..=16 {
            let mut buf = tricky.clone();
            buf[offset] = b'e';
            buf[offset + 1] = b'f';
            buf[offset + 2] = b'e';
            for needle in [
                &b""[..],
                b"e",
                b"ef",
                b"fe",
                b"efe",
                b"endstream",
                b"obj",
                b"startxref",
            ] {
                assert_eq!(find(&buf, needle), baseline_find(&buf, needle));
                assert_eq!(rfind(&buf, needle), baseline_rfind(&buf, needle));
            }
        }
        // Also test > 16 key dict with duplicates (HashSet bloom path) and hex with odd whitespace.
        let mut src = Vec::from(&b"<<"[..]);
        for i in 0..32 {
            src.extend_from_slice(format!("/K{i} {i} ").as_bytes());
        }
        src.extend_from_slice(b"/K5 999 /Hex <0A 1B\n2C\r3D4> /Name /A#20B#23C /Lit (hello (nested) \\n\\101) >>");
        let obj = Parser::new(&src, 0).object(&|_| None, 0).unwrap();
        let d = obj.as_dict().unwrap();
        assert_eq!(d.get(b"K5"), Some(&Object::Int(999)));
        assert_eq!(d.get(b"Hex"), Some(&Object::Str(vec![0x0A, 0x1B, 0x2C, 0x3D, 0x40])));
        assert_eq!(d.get(b"Name"), Some(&Object::Name(b"A B#C".to_vec())));
        assert_eq!(d.get(b"Lit"), Some(&Object::Str(b"hello (nested) \nA".to_vec())));

        // Number edge cases.
        assert_eq!(parse_number(b"-9223372036854775808"), Some(Object::Int(i64::MIN)));
        assert_eq!(parse_number(b"9223372036854775807"), Some(Object::Int(i64::MAX)));
        assert_eq!(parse_number(b"--5"), Some(Object::Real(-5.0)));
        assert_eq!(parse_number(b".5"), Some(Object::Real(0.5)));
        assert_eq!(parse_number(b"4."), Some(Object::Real(4.0)));
        assert_eq!(parse_number(b"1e5"), None);
    }

    #[test]
    fn bench_swar_find_before_vs_after() {
        let mut hay = vec![b'X'; 512 * 1024];
        hay[512 * 1024 - 16..512 * 1024 - 7].copy_from_slice(b"endstream");
        let iters = if cfg!(debug_assertions) { 4 } else { 500 };

        let t0 = Instant::now();
        let mut acc_b = 0usize;
        for _ in 0..iters {
            acc_b += baseline_find(black_box(&hay), black_box(b"endstream")).unwrap();
        }
        let dt_b = t0.elapsed();

        let t1 = Instant::now();
        let mut acc_a = 0usize;
        for _ in 0..iters {
            acc_a += find(black_box(&hay), black_box(b"endstream")).unwrap();
        }
        let dt_a = t1.elapsed();
        assert_eq!(acc_a, acc_b);
        eprintln!(
            "[parse::find 512KiB x {iters}] BEFORE={dt_b:?} -> AFTER={dt_a:?} ({:.2}x)",
            dt_b.as_secs_f64() / dt_a.as_secs_f64().max(1e-12)
        );
    }
}
