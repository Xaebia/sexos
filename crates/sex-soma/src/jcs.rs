// SPDX-License-Identifier: Apache-2.0
//! RFC 8785 (JCS) canonical JSON model, strict parser, and UTF-8 serializer.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::error::SomaError;

/// Canonical JSON object map.
pub type JsonObject = BTreeMap<String, JsonValue>;

/// Dynamic JSON value supporting RFC 8785 canonical serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(JsonObject),
}

impl JsonValue {
    /// Returns the inner string if this value is `JsonValue::String`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the inner `i64` if this value is `JsonValue::Integer` (or an exact integer float).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// Returns the inner `f64` if this value is `Integer` or `Float`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Integer(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Returns the inner boolean if this value is `JsonValue::Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns the inner array slice if this value is `JsonValue::Array`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Returns the inner object map if this value is `JsonValue::Object`.
    pub fn as_object(&self) -> Option<&JsonObject> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }
}

/// Compares two strings by UTF-16 code units, as required by RFC 8785 §3.2.3.
pub fn cmp_utf16_code_units(a: &str, b: &str) -> Ordering {
    let mut ia = a.encode_utf16();
    let mut ib = b.encode_utf16();
    loop {
        match (ia.next(), ib.next()) {
            (Some(ca), Some(cb)) => match ca.cmp(&cb) {
                Ordering::Equal => continue,
                ord => return ord,
            },
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (None, None) => return Ordering::Equal,
        }
    }
}

/// Formats an IEEE-754 `f64` according to ECMAScript `Number::toString` (RFC 8785 §3.2.2.3).
pub fn format_rfc8785_f64(x: f64) -> Result<String, SomaError> {
    if !x.is_finite() {
        return Err(SomaError::NonFiniteFloat);
    }
    if x == 0.0 {
        return Ok(String::from("0"));
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let abs = x.abs();
    let sci = format!("{:e}", abs);
    let (mant_str, exp_str) = sci
        .split_once('e')
        .ok_or_else(|| SomaError::ParseError(String::from("internal float formatting error")))?;
    let exp: i32 = exp_str
        .parse()
        .map_err(|_| SomaError::ParseError(String::from("internal float exponent error")))?;

    let mut digits = String::with_capacity(mant_str.len());
    for ch in mant_str.chars() {
        if ch != '.' {
            digits.push(ch);
        }
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }

    let n = exp + 1;
    let k = digits.len() as i32;
    let mut out = String::new();
    out.push_str(sign);

    if k <= n && n <= 21 {
        out.push_str(&digits);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp >= 0 {
            out.push('+');
        } else {
            out.push('-');
        }
        out.push_str(&exp.abs().to_string());
    }
    Ok(out)
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let b = c as u8;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_canonical(val: &JsonValue, out: &mut String) -> Result<(), SomaError> {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Integer(i) => out.push_str(&i.to_string()),
        JsonValue::Float(f) => {
            let s = format_rfc8785_f64(*f)?;
            out.push_str(&s);
        }
        JsonValue::String(s) => write_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| cmp_utf16_code_units(a.as_str(), b.as_str()));
            out.push('{');
            for (idx, k) in keys.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_escaped_string(k, out);
                out.push(':');
                write_canonical(&map[k], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serializes `value` as RFC 8785 (JCS) canonical JSON string.
pub fn canonical_json_string(value: &JsonValue) -> Result<String, SomaError> {
    let mut out = String::new();
    write_canonical(value, &mut out)?;
    Ok(out)
}

/// Serializes `value` as RFC 8785 (JCS) UTF-8 bytes.
pub fn canonical_json(value: &JsonValue) -> Result<Vec<u8>, SomaError> {
    Ok(canonical_json_string(value)?.into_bytes())
}

// ------------------------------------------------------------------ JSON Parser

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Result<u8, SomaError> {
        let b = self
            .peek()
            .ok_or_else(|| SomaError::ParseError(String::from("unexpected EOF in JSON")))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, SomaError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_null(),
            Some(b't') => self.parse_true(),
            Some(b'f') => self.parse_false(),
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(SomaError::ParseError(format!(
                "unexpected byte 0x{:02x} at offset {}",
                other, self.pos
            ))),
            None => Err(SomaError::ParseError(String::from("empty JSON input"))),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, SomaError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(SomaError::ParseError(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_true(&mut self) -> Result<JsonValue, SomaError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else {
            Err(SomaError::ParseError(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_false(&mut self) -> Result<JsonValue, SomaError> {
        if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(SomaError::ParseError(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, SomaError> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(SomaError::ParseError(String::from(
                        "invalid hex digit in \\u escape",
                    )))
                }
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, SomaError> {
        if self.next()? != b'"' {
            return Err(SomaError::ParseError(String::from("expected '\"'")));
        }
        let mut out = String::new();
        loop {
            let b = self.next()?;
            if b == b'"' {
                return Ok(out);
            }
            if b < 0x20 {
                return Err(SomaError::ParseError(String::from(
                    "unescaped control char in JSON string",
                )));
            }
            if b == b'\\' {
                let esc = self.next()?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code1) {
                            if self.next()? != b'\\' || self.next()? != b'u' {
                                return Err(SomaError::ParseError(String::from(
                                    "missing low surrogate",
                                )));
                            }
                            let code2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&code2) {
                                return Err(SomaError::ParseError(String::from(
                                    "invalid low surrogate",
                                )));
                            }
                            let cp = 0x10000
                                + (((code1 as u32 - 0xD800) << 10) | (code2 as u32 - 0xDC00));
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                SomaError::ParseError(String::from("invalid surrogate codepoint"))
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code1) {
                            return Err(SomaError::ParseError(String::from(
                                "unexpected unpaired low surrogate",
                            )));
                        } else {
                            let ch = char::from_u32(code1 as u32).ok_or_else(|| {
                                SomaError::ParseError(String::from("invalid unicode scalar"))
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(SomaError::ParseError(format!(
                            "invalid JSON escape \\{}",
                            esc as char
                        )))
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence starting at self.pos - 1.
                let start = self.pos - 1;
                let width = if b & 0xE0 == 0xC0 {
                    2
                } else if b & 0xF0 == 0xE0 {
                    3
                } else if b & 0xF8 == 0xF0 {
                    4
                } else {
                    return Err(SomaError::ParseError(String::from("invalid UTF-8 lead byte")));
                };
                if start + width > self.bytes.len() {
                    return Err(SomaError::ParseError(String::from("truncated UTF-8 sequence")));
                }
                let s = core::str::from_utf8(&self.bytes[start..start + width])
                    .map_err(|_| SomaError::ParseError(String::from("invalid UTF-8 in string")))?;
                out.push_str(s);
                self.pos = start + width;
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, SomaError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(SomaError::ParseError(String::from(
                        "leading zero in JSON number",
                    )));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(SomaError::ParseError(String::from("invalid JSON number"))),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SomaError::ParseError(String::from(
                    "expected digit after decimal point",
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SomaError::ParseError(String::from(
                    "expected digit in exponent",
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let num_str = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SomaError::ParseError(String::from("invalid UTF-8 in number")))?;
        if !is_float {
            if num_str == "-0" {
                return Ok(JsonValue::Float(-0.0));
            }
            if let Ok(i) = num_str.parse::<i64>() {
                return Ok(JsonValue::Integer(i));
            }
        }
        let f: f64 = num_str
            .parse()
            .map_err(|_| SomaError::ParseError(format!("invalid number '{num_str}'")))?;
        if !f.is_finite() {
            return Err(SomaError::NonFiniteFloat);
        }
        Ok(JsonValue::Float(f))
    }

    fn parse_array(&mut self) -> Result<JsonValue, SomaError> {
        self.next()?; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                _ => {
                    return Err(SomaError::ParseError(String::from(
                        "expected ',' or ']' in array",
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, SomaError> {
        self.next()?; // '{'
        let mut map = JsonObject::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next()? != b':' {
                return Err(SomaError::ParseError(String::from(
                    "expected ':' after object key",
                )));
            }
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(SomaError::ParseError(format!(
                    "duplicate JSON object key '{key}'"
                )));
            }
            self.skip_ws();
            match self.next()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                _ => {
                    return Err(SomaError::ParseError(String::from(
                        "expected ',' or '}' in object",
                    )))
                }
            }
        }
    }
}

/// Parses a JSON string into a [`JsonValue`], rejecting trailing garbage and duplicate keys.
pub fn parse_json(input: &str) -> Result<JsonValue, SomaError> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(SomaError::ParseError(format!(
            "trailing content after JSON at offset {}",
            parser.pos
        )));
    }
    Ok(val)
}
