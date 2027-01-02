// SPDX-License-Identifier: GPL-3.0-only
//! Compact `#![no_std]` JSONL diary codec and human-readable formatter for
//! Tatami's Collar Diary viewer.
//!
//! Encodes `sex_collar::DiaryRecord` values as single-line JSON objects
//! (`{"at":...,"effect":"...","right":"...","target":"...","run":...,"until":...,"actor":"..."}`)
//! and parses them back losslessly without external JSON crate dependencies.

use alloc::{borrow::Cow, string::String, vec::Vec};
use core::str::FromStr;
use sex_collar::{DiaryRecord, Effect, Right};

/// Error returned when decoding a JSONL Collar diary line fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiaryCodecError {
    MalformedJson,
    InvalidEscape,
    UnexpectedToken,
    MissingField(&'static str),
    InvalidNumber(&'static str),
    InvalidEffect,
    InvalidRight,
    EmptyField(&'static str),
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Fast 256-byte stop LUT for JSON string scanning (`0` = safe unescaped byte,
/// `1` = requires escape/termination/C1 inspection).
const JSON_STOP_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 0x20 {
        lut[i] = 1;
        i += 1;
    }
    lut[b'"' as usize] = 1;
    lut[b'\\' as usize] = 1;
    lut[0x7F] = 1;
    lut[0xC2] = 1;
    lut
};

/// 256-byte ASCII hex nibble LUT (`0xFF` = invalid).
const HEX_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        lut[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        lut[b'a' as usize + j] = (10 + j) as u8;
        lut[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    lut
};

#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    // `buf[i..]` contains only ASCII digits `'0'..='9'`.
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Bulk-copying JSON string escaper. Escapes `"`, `\`, C0 (`< 0x20`), DEL (`0x7F`),
/// and UTF-8 C1 controls (`U+0080..=U+009F`) so raw control sequences can never
/// appear in Tatami's JSONL diary stream.
fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut chunk_start = 0usize;
    let mut i = 0usize;

    while i < len {
        while i < len && JSON_STOP_LUT[bytes[i] as usize] == 0 {
            i += 1;
        }
        if i >= len {
            break;
        }
        let b = bytes[i];
        if b == 0xC2 && (i + 1 >= len || !(0x80..=0x9F).contains(&bytes[i + 1])) {
            i += 1;
            continue;
        }

        if chunk_start < i {
            out.push_str(&s[chunk_start..i]);
        }

        match b {
            b'"' => {
                out.push_str("\\\"");
                i += 1;
            }
            b'\\' => {
                out.push_str("\\\\");
                i += 1;
            }
            b'\n' => {
                out.push_str("\\n");
                i += 1;
            }
            b'\r' => {
                out.push_str("\\r");
                i += 1;
            }
            b'\t' => {
                out.push_str("\\t");
                i += 1;
            }
            0xC2 => {
                // UTF-8 C1 control U+0080..=U+009F: 2-byte sequence [0xC2, code].
                let code = bytes[i + 1];
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX_LOWER[(code >> 4) as usize],
                    HEX_LOWER[(code & 0x0F) as usize],
                ];
                if let Ok(es) = core::str::from_utf8(&esc) {
                    out.push_str(es);
                }
                i += 2;
            }
            code => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX_LOWER[(code >> 4) as usize],
                    HEX_LOWER[(code & 0x0F) as usize],
                ];
                if let Ok(es) = core::str::from_utf8(&esc) {
                    out.push_str(es);
                }
                i += 1;
            }
        }
        chunk_start = i;
    }

    if chunk_start < len {
        out.push_str(&s[chunk_start..len]);
    }
    out.push('"');
}

#[inline]
fn encode_jsonl_into(out: &mut String, record: &DiaryRecord) {
    out.push_str("{\"at\":");
    push_u64(out, record.at);
    out.push_str(",\"effect\":\"");
    out.push_str(record.effect.as_str());
    out.push_str("\",\"right\":\"");
    out.push_str(record.right.as_str());
    out.push_str("\",\"target\":");
    push_json_escaped(out, &record.target);
    out.push_str(",\"run\":");
    push_u64(out, record.run);
    out.push_str(",\"until\":");
    push_u64(out, record.expires_at);
    out.push_str(",\"actor\":");
    push_json_escaped(out, &record.actor);
    out.push('}');
}

/// Encode a single `DiaryRecord` into a compact JSONL line (no trailing newline).
pub fn encode_jsonl(record: &DiaryRecord) -> String {
    let cap = 104usize
        .saturating_add(record.target.len())
        .saturating_add(record.actor.len());
    let mut out = String::with_capacity(cap);
    encode_jsonl_into(&mut out, record);
    out
}

/// Encode a slice of `DiaryRecord`s as newline-delimited JSONL text.
pub fn encode_jsonl_batch(records: &[DiaryRecord]) -> String {
    if records.is_empty() {
        return String::new();
    }
    let mut total_cap = records.len().saturating_mul(106);
    for r in records {
        total_cap = total_cap
            .saturating_add(r.target.len())
            .saturating_add(r.actor.len());
    }
    let mut out = String::with_capacity(total_cap);
    for (idx, r) in records.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        encode_jsonl_into(&mut out, r);
    }
    out
}

/// Render a human-readable single-line audit summary for Tatami's Collar Diary viewer.
pub fn format_human_line(record: &DiaryRecord) -> String {
    let verdict = match record.effect {
        Effect::Permit => "PERMIT",
        Effect::Deny => "DENY",
    };
    let label = record.right.label();
    let cap = 48usize
        .saturating_add(label.len())
        .saturating_add(record.target.len())
        .saturating_add(record.actor.len());
    let mut out = String::with_capacity(cap);
    out.push_str("[t=");
    push_u64(&mut out, record.at);
    out.push_str("] ");
    out.push_str(verdict);
    out.push(' ');
    out.push_str(label);
    out.push_str(" on ");
    out.push_str(&record.target);
    out.push_str(" (run ");
    push_u64(&mut out, record.run);
    out.push_str(", until ");
    push_u64(&mut out, record.expires_at);
    out.push_str(") by ");
    out.push_str(&record.actor);
    out
}

struct Cursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(s: &'a str) -> Self {
        Self {
            src: s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), DiaryCodecError> {
        if self.pos < self.bytes.len() && self.bytes[self.pos] == expected {
            self.pos += 1;
            return Ok(());
        }
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(DiaryCodecError::UnexpectedToken)
        }
    }

    /// Parse a JSON string in O(len) with zero heap allocation when no escapes
    /// are present (returns `Cow::Borrowed` directly into `self.src`).
    fn parse_str(&mut self) -> Result<Cow<'a, str>, DiaryCodecError> {
        self.expect_byte(b'"')?;
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        let mut i = start;

        // Fast path: 1-LUT-load-per-byte scan until `"`, `\`, or control/C1 byte.
        loop {
            while i < len && JSON_STOP_LUT[bytes[i] as usize] == 0 {
                i += 1;
            }
            if i >= len {
                return Err(DiaryCodecError::MalformedJson);
            }
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(Cow::Borrowed(&self.src[start..i]));
            }
            if b == b'\\' {
                break;
            }
            if b == 0xC2 {
                if i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
                    return Err(DiaryCodecError::MalformedJson);
                }
                i += 1;
                continue;
            }
            return Err(DiaryCodecError::MalformedJson);
        }

        // Slow path: string contains at least one escape sequence.
        let mut out = String::with_capacity((i - start).saturating_add(16));
        if start < i {
            out.push_str(&self.src[start..i]);
        }
        self.pos = i;

        let mut chunk_start = self.pos;
        loop {
            while self.pos < len && JSON_STOP_LUT[bytes[self.pos] as usize] == 0 {
                self.pos += 1;
            }
            if self.pos >= len {
                return Err(DiaryCodecError::MalformedJson);
            }
            let b = bytes[self.pos];
            if b == b'"' {
                if chunk_start < self.pos {
                    out.push_str(&self.src[chunk_start..self.pos]);
                }
                self.pos += 1;
                return Ok(Cow::Owned(out));
            }
            if b == b'\\' {
                if chunk_start < self.pos {
                    out.push_str(&self.src[chunk_start..self.pos]);
                }
                self.pos += 1;
                if self.pos >= len {
                    return Err(DiaryCodecError::InvalidEscape);
                }
                let esc = bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if len - self.pos < 4 {
                            return Err(DiaryCodecError::InvalidEscape);
                        }
                        let d0 = HEX_LUT[bytes[self.pos] as usize];
                        let d1 = HEX_LUT[bytes[self.pos + 1] as usize];
                        let d2 = HEX_LUT[bytes[self.pos + 2] as usize];
                        let d3 = HEX_LUT[bytes[self.pos + 3] as usize];
                        if (d0 | d1 | d2 | d3) == 0xFF {
                            return Err(DiaryCodecError::InvalidEscape);
                        }
                        let code = ((d0 as u32) << 12)
                            | ((d1 as u32) << 8)
                            | ((d2 as u32) << 4)
                            | (d3 as u32);
                        let ch = char::from_u32(code).ok_or(DiaryCodecError::InvalidEscape)?;
                        self.pos += 4;
                        out.push(ch);
                    }
                    _ => return Err(DiaryCodecError::InvalidEscape),
                }
                chunk_start = self.pos;
                continue;
            }
            if b == 0xC2 {
                if self.pos + 1 < len && (0x80..=0x9F).contains(&bytes[self.pos + 1]) {
                    return Err(DiaryCodecError::MalformedJson);
                }
                self.pos += 1;
                continue;
            }
            return Err(DiaryCodecError::MalformedJson);
        }
    }

    /// Skip a JSON string value without allocating, validating escapes and control bytes.
    fn skip_string(&mut self) -> Result<(), DiaryCodecError> {
        self.expect_byte(b'"')?;
        let bytes = self.bytes;
        let len = bytes.len();
        while self.pos < len {
            let b = bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                if self.pos >= len {
                    return Err(DiaryCodecError::InvalidEscape);
                }
                let esc = bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        if len - self.pos < 4 {
                            return Err(DiaryCodecError::InvalidEscape);
                        }
                        let d0 = HEX_LUT[bytes[self.pos] as usize];
                        let d1 = HEX_LUT[bytes[self.pos + 1] as usize];
                        let d2 = HEX_LUT[bytes[self.pos + 2] as usize];
                        let d3 = HEX_LUT[bytes[self.pos + 3] as usize];
                        if (d0 | d1 | d2 | d3) == 0xFF {
                            return Err(DiaryCodecError::InvalidEscape);
                        }
                        let code = ((d0 as u32) << 12)
                            | ((d1 as u32) << 8)
                            | ((d2 as u32) << 4)
                            | (d3 as u32);
                        if char::from_u32(code).is_none() {
                            return Err(DiaryCodecError::InvalidEscape);
                        }
                        self.pos += 4;
                    }
                    _ => return Err(DiaryCodecError::InvalidEscape),
                }
                continue;
            }
            if b < 0x20 || b == 0x7F {
                return Err(DiaryCodecError::MalformedJson);
            }
            if b == 0xC2 && self.pos < len && (0x80..=0x9F).contains(&bytes[self.pos]) {
                return Err(DiaryCodecError::MalformedJson);
            }
        }
        Err(DiaryCodecError::MalformedJson)
    }

    #[inline]
    fn parse_u64(&mut self, field: &'static str) -> Result<u64, DiaryCodecError> {
        self.skip_ws();
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        let mut val = 0u64;
        while self.pos < len {
            let b = bytes[self.pos];
            if !b.is_ascii_digit() {
                break;
            }
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as u64))
                .ok_or(DiaryCodecError::InvalidNumber(field))?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(DiaryCodecError::InvalidNumber(field));
        }
        Ok(val)
    }

    fn skip_unknown_value(&mut self) -> Result<(), DiaryCodecError> {
        match self.peek() {
            Some(b'"') => self.skip_string(),
            Some(b'0'..=b'9') => {
                let _ = self.parse_u64("unknown")?;
                Ok(())
            }
            _ => Err(DiaryCodecError::MalformedJson),
        }
    }
}

/// Decode a single JSONL line back into a `sex_collar::DiaryRecord`.
pub fn decode_jsonl(line: &str) -> Result<DiaryRecord, DiaryCodecError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(DiaryCodecError::MalformedJson);
    }
    let mut cur = Cursor::new(trimmed);
    cur.expect_byte(b'{')?;

    let mut at: Option<u64> = None;
    let mut effect: Option<Effect> = None;
    let mut right: Option<Right> = None;
    let mut target: Option<String> = None;
    let mut run: Option<u64> = None;
    let mut expires_at: Option<u64> = None;
    let mut actor: Option<String> = None;

    let mut first = true;
    loop {
        match cur.peek() {
            Some(b'}') => {
                cur.pos += 1;
                break;
            }
            Some(b',') if !first => {
                cur.pos += 1;
            }
            Some(b'"') if first => {}
            _ => return Err(DiaryCodecError::MalformedJson),
        }
        first = false;

        let key = cur.parse_str()?;
        cur.expect_byte(b':')?;
        match key.as_ref() {
            "at" => at = Some(cur.parse_u64("at")?),
            "effect" => {
                let s = cur.parse_str()?;
                effect = Some(match s.as_ref() {
                    "permit" => Effect::Permit,
                    "deny" => Effect::Deny,
                    _ => return Err(DiaryCodecError::InvalidEffect),
                });
            }
            "right" => {
                let s = cur.parse_str()?;
                right = Some(Right::from_str(s.as_ref()).map_err(|_| DiaryCodecError::InvalidRight)?);
            }
            "target" => target = Some(cur.parse_str()?.into_owned()),
            "run" => run = Some(cur.parse_u64("run")?),
            "until" => expires_at = Some(cur.parse_u64("until")?),
            "actor" => actor = Some(cur.parse_str()?.into_owned()),
            _ => cur.skip_unknown_value()?,
        }
    }

    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return Err(DiaryCodecError::UnexpectedToken);
    }

    let target = target.ok_or(DiaryCodecError::MissingField("target"))?;
    if target.is_empty() {
        return Err(DiaryCodecError::EmptyField("target"));
    }
    let actor = actor.ok_or(DiaryCodecError::MissingField("actor"))?;
    if actor.is_empty() {
        return Err(DiaryCodecError::EmptyField("actor"));
    }

    Ok(DiaryRecord {
        at: at.ok_or(DiaryCodecError::MissingField("at"))?,
        effect: effect.ok_or(DiaryCodecError::MissingField("effect"))?,
        right: right.ok_or(DiaryCodecError::MissingField("right"))?,
        target,
        run: run.ok_or(DiaryCodecError::MissingField("run"))?,
        expires_at: expires_at.ok_or(DiaryCodecError::MissingField("until"))?,
        actor,
    })
}

/// Decode newline-delimited JSONL diary text, ignoring blank lines.
pub fn decode_jsonl_batch(text: &str) -> Result<Vec<DiaryRecord>, (usize, DiaryCodecError)> {
    let mut out = Vec::with_capacity(text.len() / 112);
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let rec = decode_jsonl(line).map_err(|e| (idx + 1, e))?;
        out.push(rec);
    }
    Ok(out)
}
