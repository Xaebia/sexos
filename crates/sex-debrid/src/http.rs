// SPDX-License-Identifier: GPL-3.0-only
//! Transport-agnostic HTTP types, query/form parsing, percent-encoding, and
//! allocation-minimal JSON escaping for `#![no_std]` Debrid routing.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Delete,
    Head,
    Options,
    Other(String),
}

impl HttpMethod {
    pub fn parse(s: &str) -> Self {
        match s {
            "GET" | "get" => Self::Get,
            "POST" | "post" => Self::Post,
            "PUT" | "put" => Self::Put,
            "DELETE" | "delete" => Self::Delete,
            "HEAD" | "head" => Self::Head,
            "OPTIONS" | "options" => Self::Options,
            other => Self::Other(other.to_ascii_uppercase()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
            Self::Other(s) => s.as_str(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: HttpMethod,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn new(method: HttpMethod, target: &str) -> Self {
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target.to_string(), String::new()),
        };
        Self {
            method,
            path,
            query,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    pub fn with_body(mut self, body: Vec<u8>) -> Self {
        self.body = body;
        self
    }

    pub fn with_form_body(mut self, body: &str) -> Self {
        self.headers.push((
            String::from("Content-Type"),
            String::from("application/x-www-form-urlencoded"),
        ));
        self.body = body.as_bytes().to_vec();
        self
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn bearer_token(&self) -> Option<&str> {
        let auth = self.header("authorization")?;
        let trimmed = auth.trim();
        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            Some(trimmed[7..].trim())
        } else {
            None
        }
    }

    pub fn query_param(&self, key: &str) -> Option<String> {
        parse_urlencoded_pairs(&self.query)
            .into_iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn query_params(&self, key: &str) -> Vec<String> {
        parse_urlencoded_pairs(&self.query)
            .into_iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v)
            .collect()
    }

    pub fn form_param(&self, key: &str) -> Option<String> {
        let body_str = core::str::from_utf8(&self.body).ok()?;
        parse_urlencoded_pairs(body_str)
            .into_iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn form_params(&self, key: &str) -> Vec<String> {
        let Ok(body_str) = core::str::from_utf8(&self.body) else {
            return Vec::new();
        };
        parse_urlencoded_pairs(body_str)
            .into_iter()
            .filter(|(k, _)| k == key)
            .map(|(_, v)| v)
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn new(status: u16, body: Vec<u8>, content_type: &str) -> Self {
        let mut headers = Vec::new();
        headers.push((String::from("Content-Type"), content_type.to_string()));
        headers.push((
            String::from("Access-Control-Allow-Origin"),
            String::from("*"),
        ));
        headers.push((
            String::from("Access-Control-Allow-Headers"),
            String::from("Authorization, Content-Type, Range, X-API-Key"),
        ));
        headers.push((
            String::from("Access-Control-Allow-Methods"),
            String::from("GET, POST, PUT, DELETE, HEAD, OPTIONS"),
        ));
        Self {
            status,
            reason: status_reason(status),
            headers,
            body,
        }
    }

    pub fn json(status: u16, json: String) -> Self {
        Self::new(status, json.into_bytes(), "application/json; charset=utf-8")
    }

    pub fn html(status: u16, html: String) -> Self {
        Self::new(status, html.into_bytes(), "text/html; charset=utf-8")
    }

    pub fn text(status: u16, text: String) -> Self {
        Self::new(status, text.into_bytes(), "text/plain; charset=utf-8")
    }

    pub fn empty(status: u16) -> Self {
        Self {
            status,
            reason: status_reason(status),
            headers: alloc::vec![(
                String::from("Access-Control-Allow-Origin"),
                String::from("*"),
            )],
            body: Vec::new(),
        }
    }

    pub fn rd_error(status: u16, error: &str, error_code: u32) -> Self {
        let body = format!(
            "{{\"error\":\"{}\",\"error_code\":{}}}",
            json_escape(error),
            error_code
        );
        Self::json(status, body)
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn body_str(&self) -> &str {
        core::str::from_utf8(&self.body).unwrap_or("")
    }

    pub fn to_http1_bytes(&self) -> Vec<u8> {
        let mut head = format!("HTTP/1.1 {} {}\r\n", self.status, self.reason);
        let mut has_len = false;
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case("content-length") {
                has_len = true;
            }
            let _ = write!(head, "{}: {}\r\n", k, v);
        }
        if !has_len {
            let _ = write!(head, "Content-Length: {}\r\n", self.body.len());
        }
        head.push_str("Connection: close\r\n\r\n");
        let mut out = head.into_bytes();
        out.extend_from_slice(&self.body);
        out
    }
}

pub fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        416 => "Range Not Satisfiable",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

pub fn parse_urlencoded_pairs(input: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for pair in input.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        out.push((percent_decode(k, true), percent_decode(v, true)));
    }
    out
}

pub fn percent_decode(input: &str, plus_as_space: bool) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{:02X}", b);
        }
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Minimal JSON string field extractor (sufficient for simple flat JSON payloads).
pub fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let mut rest = json;
    while let Some(idx) = rest.find(&needle) {
        rest = &rest[idx + needle.len()..];
        let trimmed = rest.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(after_quote) = val.strip_prefix('"') {
                let mut out = String::new();
                let mut chars = after_quote.chars();
                while let Some(c) = chars.next() {
                    if c == '"' {
                        return Some(out);
                    }
                    if c == '\\' {
                        match chars.next()? {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            '/' => out.push('/'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            other => out.push(other),
                        }
                    } else {
                        out.push(c);
                    }
                }
            }
        }
    }
    None
}
