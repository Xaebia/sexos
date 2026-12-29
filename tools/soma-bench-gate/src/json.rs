// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Strict, zero-dependency, bounded JSON parser & escaper for benchmark reports.

#![forbid(unsafe_code)]

use std::collections::HashSet;

const MAX_DEPTH: usize = 64;
const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Number {
    raw: String,
    as_f64: f64,
    as_u64: Option<u64>,
}

impl Number {
    pub fn raw(&self) -> &str {
        &self.raw
    }

    pub fn as_f64(&self) -> f64 {
        self.as_f64
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_u64
    }
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(n.as_f64),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Number(n) => n.as_u64,
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }
}

/// Parse a complete RFC-8259 JSON document with duplicate-key rejection, finite-number
/// overflow checks, strict UTF-16 surrogate-pair handling, and depth/size bounds.
pub fn parse(input: &str) -> Result<Value, String> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "json input exceeds limit ({} > {} bytes)",
            input.len(),
            MAX_INPUT_BYTES
        ));
    }
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    if p.eof() {
        return Err("empty json input".into());
    }
    let val = p.parse_value(0)?;
    p.skip_ws();
    if !p.eof() {
        return Err(format!(
            "trailing garbage at byte offset {}",
            p.pos
        ));
    }
    Ok(val)
}

/// Escape a string as a quoted JSON string literal.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.len().saturating_sub(self.pos) < lit.len()
            || &self.bytes[self.pos..self.pos + lit.len()] != lit
        {
            return Err(format!("invalid token at byte offset {}", self.pos));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err(format!("json nesting exceeds max depth ({MAX_DEPTH})"));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| format!("unexpected EOF at byte offset {}", self.pos))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(Value::String),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(Value::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number().map(Value::Number),
            _ => Err(format!(
                "unexpected byte 0x{b:02x} at byte offset {}",
                self.pos
            )),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
        self.bump(); // '{'
        let mut entries: Vec<(String, Value)> = Vec::new();
        let mut seen_keys: HashSet<String> = HashSet::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!(
                    "expected object key string at byte offset {}",
                    self.pos
                ));
            }
            let key = self.parse_string()?;
            if !seen_keys.insert(key.clone()) {
                return Err(format!("duplicate object key {key:?} at byte offset {}", self.pos));
            }
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(format!("expected ':' after key {key:?} at byte offset {}", self.pos));
            }
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(Value::Object(entries)),
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in object at byte offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
        self.bump(); // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(Value::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Ok(Value::Array(items)),
                _ => {
                    return Err(format!(
                        "expected ',' or ']' in array at byte offset {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.bump(); // '"'
        let mut out = String::new();
        loop {
            let b = self
                .bump()
                .ok_or_else(|| "unterminated string literal".to_string())?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| "truncated escape sequence".to_string())?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // Must be followed by a low surrogate \uDC00..\uDFFF.
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(format!(
                                        "unpaired high surrogate \\u{code:04x}"
                                    ));
                                }
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(format!(
                                        "invalid low surrogate \\u{lo:04x} after \\u{code:04x}"
                                    ));
                                }
                                let scalar = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                let ch = char::from_u32(scalar)
                                    .ok_or_else(|| "invalid unicode scalar value".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(format!("unexpected low surrogate \\u{code:04x}"));
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode scalar value".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("invalid escape '\\{}'", other as char));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(format!(
                        "unescaped control byte 0x{c:02x} in string at byte offset {}",
                        self.pos - 1
                    ));
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Decode UTF-8 multi-byte sequence from already-validated &str input.
                    let start = self.pos - 1;
                    let width = if (b & 0xE0) == 0xC0 {
                        2
                    } else if (b & 0xF0) == 0xE0 {
                        3
                    } else if (b & 0xF8) == 0xF0 {
                        4
                    } else {
                        return Err(format!("invalid UTF-8 lead byte at offset {start}"));
                    };
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err("truncated UTF-8 sequence in string".into());
                    }
                    let s = core::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| format!("invalid UTF-8 sequence at offset {start}"))?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self
                .bump()
                .ok_or_else(|| "truncated \\uXXXX escape".to_string())?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(format!("invalid hex digit '{}' in \\u escape", b as char)),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<Number, String> {
        let start = self.pos;
        let is_neg = if self.peek() == Some(b'-') {
            self.bump();
            true
        } else {
            false
        };

        let first = self
            .peek()
            .ok_or_else(|| format!("incomplete number at byte offset {start}"))?;
        match first {
            b'0' => {
                self.bump();
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("leading zero in number at byte offset {start}"));
                }
            }
            b'1'..=b'9' => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.bump();
                }
            }
            _ => return Err(format!("invalid number at byte offset {start}")),
        }

        let mut is_int = true;
        if self.peek() == Some(b'.') {
            is_int = false;
            self.bump();
            let mut frac_digits = 0usize;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
                frac_digits += 1;
            }
            if frac_digits == 0 {
                return Err(format!("missing fraction digits at byte offset {start}"));
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_int = false;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            let mut exp_digits = 0usize;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
                exp_digits += 1;
            }
            if exp_digits == 0 {
                return Err(format!("missing exponent digits at byte offset {start}"));
            }
        }

        let raw = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?
            .to_string();

        let as_u64 = if !is_neg && is_int {
            Some(raw.parse::<u64>().map_err(|_| {
                format!("integer overflow in number {raw:?} at byte offset {start}")
            })?)
        } else {
            None
        };

        // Also reject signed integer overflow when an integer literal is negative.
        if is_neg && is_int && raw.parse::<i64>().is_err() {
            return Err(format!(
                "signed integer overflow in number {raw:?} at byte offset {start}"
            ));
        }

        let as_f64 = raw
            .parse::<f64>()
            .map_err(|_| format!("invalid float {raw:?} at byte offset {start}"))?;
        if !as_f64.is_finite() {
            return Err(format!(
                "numeric overflow (non-finite float) {raw:?} at byte offset {start}"
            ));
        }

        Ok(Number {
            raw,
            as_f64,
            as_u64,
        })
    }
}
