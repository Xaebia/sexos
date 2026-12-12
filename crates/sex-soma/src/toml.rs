// SPDX-License-Identifier: Apache-2.0
//! Strict pure-Rust `#![no_std]` TOML parser for SOMA contract documents.
//!
//! Produces a [`JsonValue::Object`] tree and explicitly rejects native unquoted
//! TOML date/time values per `CONTRACT.md` ("Timestamps are strings, never native
//! TOML datetimes").

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::error::SomaError;
use crate::jcs::{JsonObject, JsonValue};

/// Parses a SOMA TOML document string into [`JsonValue::Object`].
pub fn parse_toml(input: &str) -> Result<JsonValue, SomaError> {
    let mut parser = TomlParser::new(input);
    parser.parse_document()
}

struct TomlParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> TomlParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_n(&self, n: usize) -> &[u8] {
        let end = (self.pos + n).min(self.bytes.len());
        &self.bytes[self.pos..end]
    }

    fn next(&mut self) -> Result<u8, SomaError> {
        let b = self
            .peek()
            .ok_or_else(|| SomaError::ParseError(String::from("unexpected EOF in TOML")))?;
        self.pos += 1;
        Ok(b)
    }

    fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => self.pos += 1,
                Some(b'#') => {
                    while let Some(b) = self.peek() {
                        self.pos += 1;
                        if b == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn expect_line_end(&mut self) -> Result<(), SomaError> {
        self.skip_inline_ws();
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.pos += 1;
                Ok(())
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                Ok(())
            }
            Some(b'#') => {
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                Ok(())
            }
            Some(other) => Err(SomaError::ParseError(format!(
                "expected newline or comment in TOML, found '{}' at offset {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_document(&mut self) -> Result<JsonValue, SomaError> {
        let mut root = JsonObject::new();
        let mut current_path: Vec<String> = Vec::new();
        let mut current_is_aot = false;

        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                if self.peek_n(2) == b"[[" {
                    self.pos += 2;
                    let path = self.parse_key_path(b']')?;
                    if self.next()? != b']' || self.next()? != b']' {
                        return Err(SomaError::ParseError(String::from(
                            "expected ']]' closing array of tables",
                        )));
                    }
                    self.expect_line_end()?;
                    push_array_of_tables(&mut root, &path)?;
                    current_path = path;
                    current_is_aot = true;
                } else {
                    self.pos += 1;
                    let path = self.parse_key_path(b']')?;
                    if self.next()? != b']' {
                        return Err(SomaError::ParseError(String::from(
                            "expected ']' closing table header",
                        )));
                    }
                    self.expect_line_end()?;
                    ensure_table(&mut root, &path)?;
                    current_path = path;
                    current_is_aot = false;
                }
            } else {
                let key_path = self.parse_key_path(b'=')?;
                self.skip_inline_ws();
                if self.next()? != b'=' {
                    return Err(SomaError::ParseError(String::from(
                        "expected '=' after TOML key",
                    )));
                }
                self.skip_inline_ws();
                let full_key = key_path.join(".");
                let val = self.parse_value(&full_key)?;
                self.expect_line_end()?;
                let target = resolve_current_table(&mut root, &current_path, current_is_aot)?;
                insert_dotted(target, &key_path, val)?;
            }
        }

        Ok(JsonValue::Object(root))
    }

    fn parse_key_path(&mut self, stop_char: u8) -> Result<Vec<String>, SomaError> {
        let mut parts = Vec::new();
        loop {
            self.skip_inline_ws();
            let key = self.parse_single_key()?;
            parts.push(key);
            self.skip_inline_ws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
                continue;
            }
            if self.peek() == Some(stop_char) {
                break;
            }
            // Allow caller to verify delimiter if needed, unless unexpected char.
            break;
        }
        Ok(parts)
    }

    fn parse_single_key(&mut self) -> Result<String, SomaError> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(b) if is_bare_key_char(b) => {
                let start = self.pos;
                while matches!(self.peek(), Some(c) if is_bare_key_char(c)) {
                    self.pos += 1;
                }
                let s = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| SomaError::ParseError(String::from("invalid UTF-8 in key")))?;
                Ok(String::from(s))
            }
            _ => Err(SomaError::ParseError(format!(
                "invalid TOML key at offset {}",
                self.pos
            ))),
        }
    }

    fn parse_value(&mut self, key_ctx: &str) -> Result<JsonValue, SomaError> {
        match self.peek() {
            Some(b'"') => {
                if self.peek_n(3) == b"\"\"\"" {
                    Ok(JsonValue::String(self.parse_multiline_basic_string()?))
                } else {
                    Ok(JsonValue::String(self.parse_basic_string()?))
                }
            }
            Some(b'\'') => {
                if self.peek_n(3) == b"'''" {
                    Ok(JsonValue::String(self.parse_multiline_literal_string()?))
                } else {
                    Ok(JsonValue::String(self.parse_literal_string()?))
                }
            }
            Some(b'[') => self.parse_array(key_ctx),
            Some(b'{') => self.parse_inline_table(key_ctx),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") && is_token_end(self.bytes.get(self.pos + 4).copied()) => {
                self.pos += 4;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") && is_token_end(self.bytes.get(self.pos + 5).copied()) => {
                self.pos += 5;
                Ok(JsonValue::Bool(false))
            }
            Some(_) => self.parse_number_or_reject_datetime(key_ctx),
            None => Err(SomaError::ParseError(String::from("missing TOML value"))),
        }
    }

    fn parse_basic_string(&mut self) -> Result<String, SomaError> {
        if self.next()? != b'"' {
            return Err(SomaError::ParseError(String::from("expected '\"'")));
        }
        let mut out = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'"' => return Ok(out),
                b'\n' | b'\r' => {
                    return Err(SomaError::ParseError(String::from(
                        "newline in single-line TOML string",
                    )))
                }
                b'\\' => self.parse_escape(&mut out)?,
                _ if b < 0x80 => {
                    if b < 0x20 && b != b'\t' {
                        return Err(SomaError::ParseError(String::from(
                            "unescaped control char in TOML string",
                        )));
                    }
                    out.push(b as char);
                }
                _ => self.push_utf8_char(b, &mut out)?,
            }
        }
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, SomaError> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let mut out = String::new();
        loop {
            if self.peek_n(3) == b"\"\"\"" {
                self.pos += 3;
                while self.peek() == Some(b'"') && out.len() < out.len() + 2 {
                    // Up to 2 extra quotes at end of multiline string.
                    self.pos += 1;
                    out.push('"');
                }
                return Ok(out);
            }
            let b = self.next()?;
            if b == b'\\' {
                if matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                    // Line-ending backslash trims whitespace and newlines.
                    while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                        self.pos += 1;
                    }
                } else {
                    self.parse_escape(&mut out)?;
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                self.push_utf8_char(b, &mut out)?;
            }
        }
    }

    fn parse_literal_string(&mut self) -> Result<String, SomaError> {
        if self.next()? != b'\'' {
            return Err(SomaError::ParseError(String::from("expected '\''")));
        }
        let mut out = String::new();
        loop {
            let b = self.next()?;
            match b {
                b'\'' => return Ok(out),
                b'\n' | b'\r' => {
                    return Err(SomaError::ParseError(String::from(
                        "newline in single-line literal TOML string",
                    )))
                }
                _ if b < 0x80 => out.push(b as char),
                _ => self.push_utf8_char(b, &mut out)?,
            }
        }
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String, SomaError> {
        self.pos += 3;
        if self.peek() == Some(b'\r') {
            self.pos += 1;
        }
        if self.peek() == Some(b'\n') {
            self.pos += 1;
        }
        let mut out = String::new();
        loop {
            if self.peek_n(3) == b"'''" {
                self.pos += 3;
                return Ok(out);
            }
            let b = self.next()?;
            if b < 0x80 {
                out.push(b as char);
            } else {
                self.push_utf8_char(b, &mut out)?;
            }
        }
    }

    fn parse_escape(&mut self, out: &mut String) -> Result<(), SomaError> {
        match self.next()? {
            b'b' => out.push('\u{0008}'),
            b't' => out.push('\t'),
            b'n' => out.push('\n'),
            b'f' => out.push('\u{000c}'),
            b'r' => out.push('\r'),
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'u' => {
                let code = self.parse_hex_n(4)?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| SomaError::ParseError(String::from("invalid \\u escape")))?;
                out.push(ch);
            }
            b'U' => {
                let code = self.parse_hex_n(8)?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| SomaError::ParseError(String::from("invalid \\U escape")))?;
                out.push(ch);
            }
            other => {
                return Err(SomaError::ParseError(format!(
                    "invalid TOML escape \\{}",
                    other as char
                )))
            }
        }
        Ok(())
    }

    fn parse_hex_n(&mut self, count: usize) -> Result<u32, SomaError> {
        let mut val = 0u32;
        for _ in 0..count {
            let b = self.next()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(SomaError::ParseError(String::from("invalid hex escape"))),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn push_utf8_char(&mut self, first: u8, out: &mut String) -> Result<(), SomaError> {
        let start = self.pos - 1;
        let width = if first & 0xE0 == 0xC0 {
            2
        } else if first & 0xF0 == 0xE0 {
            3
        } else if first & 0xF8 == 0xF0 {
            4
        } else {
            return Err(SomaError::ParseError(String::from("invalid UTF-8 byte")));
        };
        if start + width > self.bytes.len() {
            return Err(SomaError::ParseError(String::from("truncated UTF-8")));
        }
        let s = core::str::from_utf8(&self.bytes[start..start + width])
            .map_err(|_| SomaError::ParseError(String::from("invalid UTF-8")))?;
        out.push_str(s);
        self.pos = start + width;
        Ok(())
    }

    fn parse_array(&mut self, key_ctx: &str) -> Result<JsonValue, SomaError> {
        self.next()?; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            items.push(self.parse_value(key_ctx)?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(SomaError::ParseError(String::from(
                        "expected ',' or ']' in TOML array",
                    )))
                }
            }
        }
    }

    fn parse_inline_table(&mut self, key_ctx: &str) -> Result<JsonValue, SomaError> {
        self.next()?; // '{'
        let mut map = JsonObject::new();
        self.skip_inline_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_inline_ws();
            let path = self.parse_key_path(b'=')?;
            self.skip_inline_ws();
            if self.next()? != b'=' {
                return Err(SomaError::ParseError(String::from(
                    "expected '=' in inline table",
                )));
            }
            self.skip_inline_ws();
            let full_key = format!("{key_ctx}.{}", path.join("."));
            let val = self.parse_value(&full_key)?;
            insert_dotted(&mut map, &path, val)?;
            self.skip_inline_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    continue;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(SomaError::ParseError(String::from(
                        "expected ',' or '}' in inline table",
                    )))
                }
            }
        }
    }

    fn parse_number_or_reject_datetime(&mut self, key_ctx: &str) -> Result<JsonValue, SomaError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(
                b,
                b' ' | b'\t' | b'\r' | b'\n' | b'#' | b',' | b']' | b'}'
            ) {
                break;
            }
            self.pos += 1;
        }
        // Handle RFC 3339 space-separated native TOML datetime like `2026-12-05 17:00:00Z`.
        let tok = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SomaError::ParseError(String::from("invalid UTF-8 in TOML token")))?;
        if looks_like_toml_datetime(tok) {
            return Err(SomaError::NativeTomlDatetimeNotAllowed(String::from(
                key_ctx,
            )));
        }

        if matches!(tok, "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf") {
            return Err(SomaError::NonFiniteFloat);
        }

        let cleaned: String = tok.chars().filter(|&c| c != '_').collect();
        if cleaned.is_empty() {
            return Err(SomaError::ParseError(String::from("empty TOML value")));
        }

        if let Some(hex) = cleaned.strip_prefix("0x") {
            let v = i64::from_str_radix(hex, 16)
                .map_err(|_| SomaError::ParseError(format!("invalid hex int '{tok}'")))?;
            return Ok(JsonValue::Integer(v));
        }
        if let Some(oct) = cleaned.strip_prefix("0o") {
            let v = i64::from_str_radix(oct, 8)
                .map_err(|_| SomaError::ParseError(format!("invalid oct int '{tok}'")))?;
            return Ok(JsonValue::Integer(v));
        }
        if let Some(bin) = cleaned.strip_prefix("0b") {
            let v = i64::from_str_radix(bin, 2)
                .map_err(|_| SomaError::ParseError(format!("invalid bin int '{tok}'")))?;
            return Ok(JsonValue::Integer(v));
        }

        if !cleaned.contains('.') && !cleaned.contains('e') && !cleaned.contains('E') {
            if cleaned == "-0" {
                return Ok(JsonValue::Float(-0.0));
            }
            let v = cleaned
                .parse::<i64>()
                .map_err(|_| SomaError::ParseError(format!("invalid TOML token '{tok}'")))?;
            return Ok(JsonValue::Integer(v));
        }

        let f = cleaned
            .parse::<f64>()
            .map_err(|_| SomaError::ParseError(format!("invalid TOML float '{tok}'")))?;
        if !f.is_finite() {
            return Err(SomaError::NonFiniteFloat);
        }
        Ok(JsonValue::Float(f))
    }
}

fn is_bare_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn is_token_end(b: Option<u8>) -> bool {
    matches!(
        b,
        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b'#' | b',' | b']' | b'}')
    )
}

fn looks_like_toml_datetime(tok: &str) -> bool {
    let b = tok.as_bytes();
    // YYYY-MM-DD... or HH:MM:SS...
    (b.len() >= 10
        && b[0..4].iter().all(u8::is_ascii_digit)
        && b[4] == b'-'
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[7] == b'-'
        && b[8..10].iter().all(u8::is_ascii_digit))
        || (b.len() >= 8
            && b[0..2].iter().all(u8::is_ascii_digit)
            && b[2] == b':'
            && b[3..5].iter().all(u8::is_ascii_digit)
            && b[5] == b':'
            && b[6..8].iter().all(u8::is_ascii_digit))
}

fn ensure_table<'a>(root: &'a mut JsonObject, path: &[String]) -> Result<&'a mut JsonObject, SomaError> {
    let mut cur = root;
    for seg in path {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| JsonValue::Object(JsonObject::new()));
        cur = match entry {
            JsonValue::Object(map) => map,
            JsonValue::Array(arr) => {
                // Subtable under an array-of-tables attaches to the last element.
                match arr.last_mut() {
                    Some(JsonValue::Object(map)) => map,
                    _ => {
                        return Err(SomaError::ParseError(format!(
                            "table path segment '{seg}' conflicts with non-table array"
                        )))
                    }
                }
            }
            _ => {
                return Err(SomaError::ParseError(format!(
                    "table path segment '{seg}' conflicts with scalar"
                )))
            }
        };
    }
    Ok(cur)
}

fn push_array_of_tables(root: &mut JsonObject, path: &[String]) -> Result<(), SomaError> {
    if path.is_empty() {
        return Err(SomaError::ParseError(String::from("empty [[...]] header")));
    }
    let (parent_path, leaf) = (&path[..path.len() - 1], &path[path.len() - 1]);
    let parent = ensure_table(root, parent_path)?;
    let entry = parent
        .entry(leaf.clone())
        .or_insert_with(|| JsonValue::Array(Vec::new()));
    match entry {
        JsonValue::Array(arr) => {
            arr.push(JsonValue::Object(JsonObject::new()));
            Ok(())
        }
        _ => Err(SomaError::ParseError(format!(
            "array of tables '{leaf}' conflicts with existing non-array"
        ))),
    }
}

fn resolve_current_table<'a>(
    root: &'a mut JsonObject,
    path: &[String],
    is_aot: bool,
) -> Result<&'a mut JsonObject, SomaError> {
    if path.is_empty() {
        return Ok(root);
    }
    if !is_aot {
        return ensure_table(root, path);
    }
    let (parent_path, leaf) = (&path[..path.len() - 1], &path[path.len() - 1]);
    let parent = ensure_table(root, parent_path)?;
    match parent.get_mut(leaf) {
        Some(JsonValue::Array(arr)) => match arr.last_mut() {
            Some(JsonValue::Object(map)) => Ok(map),
            _ => Err(SomaError::ParseError(format!(
                "missing array-of-tables element for '{leaf}'"
            ))),
        },
        _ => Err(SomaError::ParseError(format!(
            "missing array-of-tables '{leaf}'"
        ))),
    }
}

fn insert_dotted(table: &mut JsonObject, path: &[String], val: JsonValue) -> Result<(), SomaError> {
    if path.is_empty() {
        return Err(SomaError::ParseError(String::from("empty key path")));
    }
    let mut cur = table;
    for seg in &path[..path.len() - 1] {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| JsonValue::Object(JsonObject::new()));
        cur = match entry {
            JsonValue::Object(map) => map,
            _ => {
                return Err(SomaError::ParseError(format!(
                    "dotted key '{seg}' conflicts with non-table"
                )))
            }
        };
    }
    let leaf = &path[path.len() - 1];
    if cur.insert(leaf.clone(), val).is_some() {
        return Err(SomaError::ParseError(format!("duplicate TOML key '{leaf}'")));
    }
    Ok(())
}
