// SPDX-License-Identifier: GPL-3.0-only
//! Minimal `#![no_std]` JSON serializer and lightweight field extractor.
//!
//! Keeps `sex-media-srv` free of serde/proc-macro bloat so the compiled binary
//! and idle heap stay tiny inside SexOS Server Edition.

use alloc::format;
use alloc::string::String;
use core::fmt::Write;

/// Append a JSON-escaped string literal (including surrounding quotes) to `out`.
pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Escape `s` into a newly allocated JSON string literal (with quotes).
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_str(&mut out, s);
    out
}

/// Lightweight streaming JSON builder.
pub struct JsonBuf {
    buf: String,
    need_comma: bool,
}

impl JsonBuf {
    pub fn new() -> Self {
        Self {
            buf: String::with_capacity(256),
            need_comma: false,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: String::with_capacity(cap),
            need_comma: false,
        }
    }

    pub fn into_string(self) -> String {
        self.buf
    }

    pub fn into_bytes(self) -> alloc::vec::Vec<u8> {
        self.buf.into_bytes()
    }

    #[inline]
    fn comma(&mut self) {
        if self.need_comma {
            self.buf.push(',');
        }
    }

    pub fn begin_object(&mut self) {
        self.comma();
        self.buf.push('{');
        self.need_comma = false;
    }

    pub fn end_object(&mut self) {
        self.buf.push('}');
        self.need_comma = true;
    }

    pub fn begin_array(&mut self) {
        self.comma();
        self.buf.push('[');
        self.need_comma = false;
    }

    pub fn end_array(&mut self) {
        self.buf.push(']');
        self.need_comma = true;
    }

    pub fn key(&mut self, k: &str) {
        self.comma();
        push_json_str(&mut self.buf, k);
        self.buf.push(':');
        self.need_comma = false;
    }

    pub fn str_val(&mut self, v: &str) {
        self.comma();
        push_json_str(&mut self.buf, v);
        self.need_comma = true;
    }

    pub fn u64_val(&mut self, v: u64) {
        self.comma();
        let _ = write!(self.buf, "{}", v);
        self.need_comma = true;
    }

    pub fn i64_val(&mut self, v: i64) {
        self.comma();
        let _ = write!(self.buf, "{}", v);
        self.need_comma = true;
    }

    pub fn f64_val(&mut self, v: f64) {
        self.comma();
        if v.is_finite() {
            let _ = write!(self.buf, "{:.4}", v);
            // Trim trailing zeros after decimal point for clean JSON numbers.
            while self.buf.ends_with('0') {
                self.buf.pop();
            }
            if self.buf.ends_with('.') {
                self.buf.push('0');
            }
        } else {
            self.buf.push('0');
        }
        self.need_comma = true;
    }

    pub fn bool_val(&mut self, v: bool) {
        self.comma();
        self.buf.push_str(if v { "true" } else { "false" });
        self.need_comma = true;
    }

    pub fn null_val(&mut self) {
        self.comma();
        self.buf.push_str("null");
        self.need_comma = true;
    }

    pub fn field_str(&mut self, k: &str, v: &str) {
        self.key(k);
        self.str_val(v);
    }

    pub fn field_u64(&mut self, k: &str, v: u64) {
        self.key(k);
        self.u64_val(v);
    }

    pub fn field_i64(&mut self, k: &str, v: i64) {
        self.key(k);
        self.i64_val(v);
    }

    pub fn field_f64(&mut self, k: &str, v: f64) {
        self.key(k);
        self.f64_val(v);
    }

    pub fn field_bool(&mut self, k: &str, v: bool) {
        self.key(k);
        self.bool_val(v);
    }

    pub fn field_null(&mut self, k: &str) {
        self.key(k);
        self.null_val();
    }

    pub fn field_object<F: FnOnce(&mut Self)>(&mut self, k: &str, f: F) {
        self.key(k);
        self.begin_object();
        f(self);
        self.end_object();
    }

    pub fn field_array<F: FnOnce(&mut Self)>(&mut self, k: &str, f: F) {
        self.key(k);
        self.begin_array();
        f(self);
        self.end_array();
    }

    pub fn elem_object<F: FnOnce(&mut Self)>(&mut self, f: F) {
        self.begin_object();
        f(self);
        self.end_object();
    }
}

impl Default for JsonBuf {
    fn default() -> Self {
        Self::new()
    }
}

/// Find the value slice immediately following `"key":` in a JSON object body.
/// Case-insensitive key matching is supported via `case_insensitive`.
fn find_json_value<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{}\"", key);
    let b = body.as_bytes();
    let n = needle.as_bytes();
    if n.len() > b.len() {
        return None;
    }
    let mut i = 0;
    while i + n.len() <= b.len() {
        if b[i..i + n.len()].eq_ignore_ascii_case(n) {
            let mut j = i + n.len();
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == b':' {
                j += 1;
                while j < b.len() && b[j].is_ascii_whitespace() {
                    j += 1;
                }
                return Some(&body[j..]);
            }
        }
        i += 1;
    }
    None
}

/// Extract a JSON string field value (handling basic escape sequences).
pub fn extract_str(body: &str, key: &str) -> Option<String> {
    let rest = find_json_value(body, key)?;
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

/// Extract an unsigned integer field from a JSON object.
pub fn extract_u64(body: &str, key: &str) -> Option<u64> {
    let rest = find_json_value(body, key)?;
    let end = rest
        .bytes()
        .position(|c| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

/// Extract a floating-point field from a JSON object.
pub fn extract_f64(body: &str, key: &str) -> Option<f64> {
    let rest = find_json_value(body, key)?;
    let end = rest
        .bytes()
        .position(|c| !(c.is_ascii_digit() || matches!(c, b'.' | b'-' | b'+' | b'e' | b'E')))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok()
}

/// Extract a boolean field from a JSON object.
pub fn extract_bool(body: &str, key: &str) -> Option<bool> {
    let rest = find_json_value(body, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}
