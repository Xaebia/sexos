// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust HTTP/1.1 client, minimal JSON parser/serializer, and background worker thread
//! for communicating with a MOSSlanding TTS server.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::audio;
use crate::types::{
    GeneratedAudio, ModelInfo, ServerStatus, SynthesizeParams, VoiceSample, WorkerCommand,
    WorkerEvent,
};

const FAST_TIMEOUT: Duration = Duration::from_secs(15);
const LONG_TIMEOUT: Duration = Duration::from_secs(300);

// ---------------------------------------------------------------------------
// Minimal self-contained JSON value, parser, and serializer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n) if *n >= 0.0 && n.is_finite() => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    // Format whole numbers cleanly without trailing `.0` when safe
                    if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => write_json_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_string(s: &str, out: &mut String) {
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
}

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

    fn parse(mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos < self.bytes.len() {
            return Err(format!("Unexpected trailing data at byte {}", self.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!(
                "Unexpected character '{}' at byte {}",
                c as char, self.pos
            )),
            None => Err("Unexpected end of JSON input".to_string()),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(value)
        } else {
            Err(format!("Invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte() != Some(b'"') {
            return Err(format!("Expected '\"' at byte {}", self.pos));
        }
        let mut out = String::new();
        while let Some(b) = self.next_byte() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .next_byte()
                        .ok_or_else(|| "Unterminated escape in JSON string".to_string())?;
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
                                // High surrogate: expect \uXXXX low surrogate
                                if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let combined = 0x10000
                                            + (((code as u32) - 0xD800) << 10)
                                            + ((low as u32) - 0xDC00);
                                        if let Some(ch) = char::from_u32(combined) {
                                            out.push(ch);
                                            continue;
                                        }
                                    }
                                }
                                out.push(char::REPLACEMENT_CHARACTER);
                            } else if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            } else {
                                out.push(char::REPLACEMENT_CHARACTER);
                            }
                        }
                        other => {
                            return Err(format!(
                                "Invalid JSON escape '\\{}' at byte {}",
                                other as char, self.pos
                            ));
                        }
                    }
                }
                b if b < 0x80 => out.push(b as char),
                _ => {
                    // Multi-byte UTF-8 sequence: slice directly from original UTF-8 input.
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len()
                        && (self.bytes[self.pos] & 0xC0) == 0x80
                    {
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(slice);
                }
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Truncated \\uXXXX escape in JSON string".to_string());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "Invalid UTF-8 in \\uXXXX escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16)
            .map_err(|_| format!("Invalid hex digits '{}' in \\uXXXX escape", hex))
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("Invalid JSON number at byte {}", self.pos)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Invalid fractional JSON number at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Invalid exponent in JSON number at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("Invalid UTF-8 in number: {e}"))?;
        let n = s
            .parse::<f64>()
            .map_err(|e| format!("Failed to parse JSON number '{}': {e}", s))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let item = self.parse_value()?;
            items.push(item);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(format!("Expected ',' or ']' in array at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(format!("Expected ':' after object key at byte {}", self.pos));
            }
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(entries)),
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' in object at byte {}",
                        self.pos
                    ))
                }
            }
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    JsonParser::new(input).parse()
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP/1.1 client over std::net::TcpStream
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedEndpoint {
    host: String,
    port: u16,
    base_path: String,
}

impl ParsedEndpoint {
    fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let rest = if let Some(r) = trimmed.strip_prefix("http://") {
            r
        } else if let Some(idx) = trimmed.find("://") {
            let scheme = &trimmed[..idx];
            return Err(format!(
                "Unsupported URL scheme '{scheme}://' (only plain http:// is supported)"
            ));
        } else {
            return Err(format!(
                "Invalid endpoint '{trimmed}': must start with http://"
            ));
        };

        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        if authority.is_empty() {
            return Err("Invalid endpoint: missing host".to_string());
        }

        let (host, port) = if authority.starts_with('[') {
            // IPv6 literal, e.g. [::1]:8787
            let end_bracket = authority
                .find(']')
                .ok_or_else(|| "Invalid IPv6 host in endpoint".to_string())?;
            let host_str = &authority[..=end_bracket];
            let after = &authority[end_bracket + 1..];
            if after.is_empty() {
                (host_str.to_string(), 80u16)
            } else if let Some(port_str) = after.strip_prefix(':') {
                let p = port_str
                    .parse::<u16>()
                    .map_err(|_| format!("Invalid port '{port_str}'"))?;
                (host_str.to_string(), p)
            } else {
                return Err(format!("Invalid authority '{authority}'"));
            }
        } else if let Some(colon) = authority.rfind(':') {
            let h = &authority[..colon];
            let port_str = &authority[colon + 1..];
            if h.is_empty() {
                return Err("Invalid endpoint: missing host before ':'".to_string());
            }
            let p = port_str
                .parse::<u16>()
                .map_err(|_| format!("Invalid port '{port_str}'"))?;
            (h.to_string(), p)
        } else {
            (authority.to_string(), 80u16)
        };

        let base_path = path_part.trim_end_matches('/').to_string();
        Ok(Self {
            host,
            port,
            base_path,
        })
    }

    fn host_header(&self) -> String {
        if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn connect_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    fn full_path(&self, path: &str) -> String {
        if self.base_path.is_empty() {
            path.to_string()
        } else {
            format!("{}{}", self.base_path, path)
        }
    }
}

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_http_response(stream: &mut TcpStream) -> Result<HttpResponse, String> {
    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    // Read until we have the complete header block (`\r\n\r\n`).
    let header_end = loop {
        if let Some(pos) = find_subslice(&raw, b"\r\n\r\n") {
            break pos;
        }
        if raw.len() > 256 * 1024 {
            return Err("HTTP response headers exceeded 256 KiB".to_string());
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("Failed reading HTTP response headers: {e}"))?;
        if n == 0 {
            return Err("Connection closed before HTTP headers were received".to_string());
        }
        raw.extend_from_slice(&chunk[..n]);
    };

    let header_bytes = &raw[..header_end];
    let leftover = raw[header_end + 4..].to_vec();

    let header_text = std::str::from_utf8(header_bytes)
        .map_err(|e| format!("Invalid UTF-8 in HTTP headers: {e}"))?;
    let mut lines = header_text.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "Empty HTTP status line".to_string())?;
    let mut parts = status_line.split_whitespace();
    let _http_ver = parts
        .next()
        .ok_or_else(|| format!("Malformed HTTP status line: {status_line}"))?;
    let status_str = parts
        .next()
        .ok_or_else(|| format!("Missing HTTP status code: {status_line}"))?;
    let status = status_str
        .parse::<u16>()
        .map_err(|_| format!("Invalid HTTP status code '{status_str}'"))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some(colon) = line.find(':') {
            let k = line[..colon].trim().to_string();
            let v = line[colon + 1..].trim().to_string();
            headers.push((k, v));
        }
    }

    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding")
            && v.to_ascii_lowercase().contains("chunked")
    });

    let content_length = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse::<usize>().ok());

    let body = if is_chunked {
        read_chunked_body(stream, leftover)?
    } else if let Some(len) = content_length {
        read_exact_body(stream, leftover, len)?
    } else {
        let mut body = leftover;
        stream
            .read_to_end(&mut body)
            .map_err(|e| format!("Failed reading HTTP body: {e}"))?;
        body
    };

    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

fn read_exact_body(
    stream: &mut TcpStream,
    mut buf: Vec<u8>,
    expected: usize,
) -> Result<Vec<u8>, String> {
    if buf.len() >= expected {
        buf.truncate(expected);
        return Ok(buf);
    }
    let remaining = expected - buf.len();
    let old_len = buf.len();
    buf.resize(expected, 0);
    stream
        .read_exact(&mut buf[old_len..old_len + remaining])
        .map_err(|e| format!("Truncated HTTP response body (expected {expected} bytes): {e}"))?;
    Ok(buf)
}

fn read_chunked_body(stream: &mut TcpStream, mut wire: Vec<u8>) -> Result<Vec<u8>, String> {
    // Since we send `Connection: close`, we can stream-parse chunks as they arrive
    // without waiting for EOF if the server keeps the connection open briefly.
    let mut decoded = Vec::new();
    let mut cursor = 0usize;
    let mut tmp = [0u8; 4096];

    loop {
        // Ensure we have the chunk size line ending in `\r\n`.
        let line_end = loop {
            if let Some(rel) = find_subslice(&wire[cursor..], b"\r\n") {
                break cursor + rel;
            }
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("Failed reading chunked header: {e}"))?;
            if n == 0 {
                return Err("Unexpected EOF while reading chunked transfer encoding".to_string());
            }
            wire.extend_from_slice(&tmp[..n]);
        };

        let size_line = std::str::from_utf8(&wire[cursor..line_end])
            .map_err(|_| "Invalid UTF-8 in chunk size line".to_string())?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("Invalid chunk size '{hex_part}'"))?;
        cursor = line_end + 2;

        if chunk_len == 0 {
            break;
        }

        // Ensure chunk payload + trailing `\r\n` are in `wire`.
        let needed = cursor + chunk_len + 2;
        while wire.len() < needed {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("Failed reading chunk payload: {e}"))?;
            if n == 0 {
                return Err("Unexpected EOF inside HTTP chunk payload".to_string());
            }
            wire.extend_from_slice(&tmp[..n]);
        }

        decoded.extend_from_slice(&wire[cursor..cursor + chunk_len]);
        cursor += chunk_len + 2;

        // Compact consumed prefix periodically to avoid unbounded growth on large WAVs.
        if cursor > 64 * 1024 {
            wire.drain(..cursor);
            cursor = 0;
        }
    }

    Ok(decoded)
}

fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push_str(&format!("%{:02X}", b));
            }
        }
    }
    out
}

fn sanitize_header_filename(name: &str) -> String {
    name.chars()
        .filter(|&c| c != '"' && c != '\r' && c != '\n' && c != '\\')
        .collect()
}

fn extract_message_from_body(body: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(json) = parse_json(text) {
        for key in ["message", "detail", "error", "status", "filename", "name"] {
            if let Some(s) = json.get(key).and_then(JsonValue::as_str) {
                if !s.trim().is_empty() {
                    return Some(s.to_string());
                }
            }
        }
    }
    Some(text.chars().take(240).collect())
}

fn parse_content_disposition_filename(header_val: &str) -> Option<String> {
    for part in header_val.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("filename=") {
            let unquoted = rest.trim().trim_matches('"');
            if !unquoted.is_empty() {
                return Some(unquoted.to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// MossClient
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MossClient {
    endpoint: String,
    token: Option<String>,
}

impl MossClient {
    pub fn new(endpoint: String, token: Option<String>) -> Self {
        Self { endpoint, token }
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
        timeout: Duration,
    ) -> Result<HttpResponse, String> {
        let parsed = ParsedEndpoint::parse(&self.endpoint)?;
        let addr = parsed.connect_addr();
        let mut stream = TcpStream::connect(&addr)
            .map_err(|e| format!("Unable to connect to {addr}: {e}"))?;

        // Ignore errors if the target OS (e.g. SexOS/hermit) does not support socket timeouts.
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(FAST_TIMEOUT));

        let full_path = parsed.full_path(path);
        let mut req = String::with_capacity(256);
        req.push_str(&format!("{method} {full_path} HTTP/1.1\r\n"));
        req.push_str(&format!("Host: {}\r\n", parsed.host_header()));
        req.push_str("User-Agent: MOSSlanding-SexOS/0.1\r\n");
        req.push_str("Accept: */*\r\n");
        req.push_str("Connection: close\r\n");

        if let Some(tok) = &self.token {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                req.push_str(&format!("Authorization: Bearer {trimmed}\r\n"));
            }
        }
        if let Some(ct) = content_type {
            req.push_str(&format!("Content-Type: {ct}\r\n"));
        }
        if !body.is_empty() || method == "POST" || method == "PUT" {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");

        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("Failed sending HTTP request headers: {e}"))?;
        if !body.is_empty() {
            stream
                .write_all(body)
                .map_err(|e| format!("Failed sending HTTP request body: {e}"))?;
        }
        let _ = stream.flush();

        read_http_response(&mut stream)
    }

    fn ensure_ok(resp: &HttpResponse, context: &str) -> Result<(), String> {
        if (200..300).contains(&resp.status) {
            return Ok(());
        }
        let detail = extract_message_from_body(&resp.body)
            .unwrap_or_else(|| format!("HTTP {}", resp.status));
        Err(format!("{context} (HTTP {}): {detail}", resp.status))
    }

    pub fn get_status(&self) -> Result<ServerStatus, String> {
        let resp = self.request("GET", "/api/status", None, &[], FAST_TIMEOUT)?;
        Self::ensure_ok(&resp, "GET /api/status failed")?;
        let text = std::str::from_utf8(&resp.body)
            .map_err(|e| format!("Invalid UTF-8 in /api/status response: {e}"))?;
        let json = parse_json(text)?;

        let status = json
            .get("status")
            .and_then(JsonValue::as_str)
            .unwrap_or("idle")
            .to_string();
        let progress = json
            .get("progress")
            .and_then(JsonValue::as_f64)
            .map(|v| v.clamp(0.0, 100.0) as u8)
            .unwrap_or(0);
        let message = json
            .get("message")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let model_id = json
            .get("model_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let device = json
            .get("device")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let chip = json
            .get("chip")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let models_dir = json
            .get("models_dir")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let error = json
            .get("error")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        Ok(ServerStatus {
            status,
            progress,
            message,
            model_id,
            device,
            chip,
            models_dir,
            error,
        })
    }

    pub fn list_models(&self) -> Result<Vec<ModelInfo>, String> {
        let resp = self.request("GET", "/api/models", None, &[], FAST_TIMEOUT)?;
        Self::ensure_ok(&resp, "GET /api/models failed")?;
        let text = std::str::from_utf8(&resp.body)
            .map_err(|e| format!("Invalid UTF-8 in /api/models response: {e}"))?;
        let json = parse_json(text)?;

        let mut models = Vec::new();
        let parse_item = |fallback_key: Option<&str>, item: &JsonValue| -> ModelInfo {
            let id = item
                .get("id")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let key = item
                .get("key")
                .and_then(JsonValue::as_str)
                .map(ToString::to_string)
                .or_else(|| fallback_key.map(ToString::to_string))
                .unwrap_or_else(|| id.clone());
            ModelInfo {
                key,
                id,
                description: item
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string(),
                size_gb: item
                    .get("size_gb")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as f32,
                recommended: item
                    .get("recommended")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
                downloaded: item
                    .get("downloaded")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
                active: item
                    .get("active")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
            }
        };

        if let Some(arr) = json.as_array() {
            for item in arr {
                models.push(parse_item(None, item));
            }
        } else if let Some(inner) = json.get("models") {
            if let Some(arr) = inner.as_array() {
                for item in arr {
                    models.push(parse_item(None, item));
                }
            } else if let Some(obj) = inner.as_object() {
                for (k, item) in obj {
                    models.push(parse_item(Some(k), item));
                }
            }
        } else {
            return Err("Unexpected JSON shape from /api/models".to_string());
        }

        Ok(models)
    }

    pub fn load_model(&self) -> Result<String, String> {
        let resp = self.request(
            "POST",
            "/api/load",
            Some("application/json"),
            b"{}",
            LONG_TIMEOUT,
        )?;
        Self::ensure_ok(&resp, "POST /api/load failed")?;
        Ok(extract_message_from_body(&resp.body)
            .unwrap_or_else(|| "Model load started".to_string()))
    }

    pub fn unload_model(&self) -> Result<String, String> {
        let resp = self.request(
            "POST",
            "/api/unload",
            Some("application/json"),
            b"{}",
            FAST_TIMEOUT,
        )?;
        Self::ensure_ok(&resp, "POST /api/unload failed")?;
        Ok(extract_message_from_body(&resp.body).unwrap_or_else(|| "Model unloaded".to_string()))
    }

    pub fn switch_model(&self, model_key: &str) -> Result<String, String> {
        let payload = JsonValue::Object(vec![(
            "model_key".to_string(),
            JsonValue::String(model_key.to_string()),
        )])
        .to_json_string();
        let resp = self.request(
            "POST",
            "/api/switch-model",
            Some("application/json"),
            payload.as_bytes(),
            LONG_TIMEOUT,
        )?;
        Self::ensure_ok(&resp, "POST /api/switch-model failed")?;
        Ok(extract_message_from_body(&resp.body)
            .unwrap_or_else(|| format!("Switched model to {model_key}")))
    }

    pub fn list_voices(&self) -> Result<Vec<VoiceSample>, String> {
        let resp = self.request("GET", "/api/voices", None, &[], FAST_TIMEOUT)?;
        Self::ensure_ok(&resp, "GET /api/voices failed")?;
        let text = std::str::from_utf8(&resp.body)
            .map_err(|e| format!("Invalid UTF-8 in /api/voices response: {e}"))?;
        let json = parse_json(text)?;

        let arr = json
            .as_array()
            .or_else(|| json.get("voices").and_then(JsonValue::as_array))
            .ok_or_else(|| "Unexpected JSON shape from /api/voices".to_string())?;

        let mut voices = Vec::with_capacity(arr.len());
        for item in arr {
            let filename = item
                .get("filename")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let name = item
                .get("name")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| filename.clone());
            let size = item.get("size").and_then(JsonValue::as_u64).unwrap_or(0);
            voices.push(VoiceSample {
                name,
                filename,
                size,
            });
        }
        Ok(voices)
    }

    pub fn upload_voice(
        &self,
        filename: &str,
        name: &str,
        bytes: &[u8],
    ) -> Result<String, String> {
        let boundary = "----MossLandingSexOSBoundary7MA4YWxkTrZu0gW";
        let safe_filename = sanitize_header_filename(filename);
        let mut body = Vec::with_capacity(bytes.len() + 512);

        let trimmed_name = name.trim();
        let path = if trimmed_name.is_empty() {
            "/api/voices/upload".to_string()
        } else {
            // Include `name` as both a multipart form field and query param for server compatibility.
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            body.extend_from_slice(b"Content-Disposition: form-data; name=\"name\"\r\n\r\n");
            body.extend_from_slice(trimmed_name.as_bytes());
            body.extend_from_slice(b"\r\n");
            format!(
                "/api/voices/upload?name={}",
                url_encode_component(trimmed_name)
            )
        };

        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{safe_filename}\"\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

        let ct = format!("multipart/form-data; boundary={boundary}");
        let resp = self.request("POST", &path, Some(&ct), &body, LONG_TIMEOUT)?;
        Self::ensure_ok(&resp, "POST /api/voices/upload failed")?;
        Ok(extract_message_from_body(&resp.body)
            .unwrap_or_else(|| format!("Uploaded voice '{filename}'")))
    }

    pub fn delete_voice(&self, filename: &str) -> Result<String, String> {
        let path = format!("/api/voices/{}", url_encode_component(filename));
        let resp = self.request("DELETE", &path, None, &[], FAST_TIMEOUT)?;
        Self::ensure_ok(&resp, "DELETE /api/voices failed")?;
        Ok(extract_message_from_body(&resp.body)
            .unwrap_or_else(|| format!("Deleted voice '{filename}'")))
    }

    pub fn synthesize(&self, params: &SynthesizeParams) -> Result<GeneratedAudio, String> {
        let mut fields = Vec::with_capacity(14);
        fields.push(("text".to_string(), JsonValue::String(params.text.clone())));
        fields.push((
            "language".to_string(),
            JsonValue::String(params.language.clone()),
        ));
        fields.push((
            "mode".to_string(),
            JsonValue::String(params.mode.as_str().to_string()),
        ));
        fields.push((
            "voice".to_string(),
            match &params.voice {
                Some(v) if !v.is_empty() => JsonValue::String(v.clone()),
                _ => JsonValue::Null,
            },
        ));
        fields.push((
            "quality".to_string(),
            JsonValue::Number(params.quality as f64),
        ));
        fields.push((
            "max_new_tokens".to_string(),
            JsonValue::Number(params.max_new_tokens as f64),
        ));
        fields.push((
            "duration_tokens".to_string(),
            match params.duration_tokens {
                Some(dt) => JsonValue::Number(dt as f64),
                None => JsonValue::Null,
            },
        ));
        fields.push((
            "temperature".to_string(),
            JsonValue::Number(params.temperature as f64),
        ));
        fields.push(("top_p".to_string(), JsonValue::Number(params.top_p as f64)));
        fields.push(("top_k".to_string(), JsonValue::Number(params.top_k as f64)));
        fields.push((
            "repetition_penalty".to_string(),
            JsonValue::Number(params.repetition_penalty as f64),
        ));
        fields.push((
            "seed".to_string(),
            match params.seed {
                Some(s) => JsonValue::Number(s as f64),
                None => JsonValue::Null,
            },
        ));
        if !params.job_id.is_empty() {
            fields.push((
                "job_id".to_string(),
                JsonValue::String(params.job_id.clone()),
            ));
        }
        fields.push(("save_to_desktop".to_string(), JsonValue::Bool(false)));

        let payload = JsonValue::Object(fields).to_json_string();
        let resp = self.request(
            "POST",
            "/api/synthesize",
            Some("application/json"),
            payload.as_bytes(),
            LONG_TIMEOUT,
        )?;

        if resp.status == 202 {
            let detail = extract_message_from_body(&resp.body)
                .unwrap_or_else(|| "Synthesis accepted and queued".to_string());
            return Err(format!("Server returned 202 Accepted: {detail}"));
        }
        if resp.status == 503 {
            let detail = extract_message_from_body(&resp.body)
                .unwrap_or_else(|| "Model is not ready or server is busy".to_string());
            return Err(format!("Server unavailable (503): {detail}"));
        }
        Self::ensure_ok(&resp, "POST /api/synthesize failed")?;

        let suggested_filename = resp
            .header("x-filename")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                resp.header("content-disposition")
                    .and_then(parse_content_disposition_filename)
            })
            .unwrap_or_else(|| "mosslanding_output.wav".to_string());

        audio::build_generated_audio(resp.body, params.text.clone(), suggested_filename)
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<String, String> {
        let path = format!("/api/jobs/{}/cancel", url_encode_component(job_id));
        let resp = self.request(
            "POST",
            &path,
            Some("application/json"),
            b"{}",
            FAST_TIMEOUT,
        )?;
        Self::ensure_ok(&resp, "POST /api/jobs/.../cancel failed")?;
        Ok(extract_message_from_body(&resp.body)
            .unwrap_or_else(|| format!("Cancelled job {job_id}")))
    }
}

// ---------------------------------------------------------------------------
// Background worker handle
// ---------------------------------------------------------------------------

pub struct WorkerHandle {
    cmd_tx: Sender<WorkerCommand>,
    event_rx: Receiver<WorkerEvent>,
    event_tx_cancel: Sender<WorkerEvent>,
    shared_config: Arc<Mutex<(String, Option<String>)>>,
}

impl WorkerHandle {
    pub fn spawn(endpoint: String, token: Option<String>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let event_tx_cancel = event_tx.clone();
        let shared_config = Arc::new(Mutex::new((endpoint.clone(), token.clone())));

        thread::spawn(move || {
            let mut client = MossClient::new(endpoint, token);

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCommand::Configure { endpoint, token } => {
                        client = MossClient::new(endpoint, token);
                    }
                    WorkerCommand::RefreshAll => {
                        let _ = event_tx.send(WorkerEvent::Status(client.get_status()));
                        let _ = event_tx.send(WorkerEvent::Models(client.list_models()));
                        let _ = event_tx.send(WorkerEvent::Voices(client.list_voices()));
                    }
                    WorkerCommand::PollStatus => {
                        let _ = event_tx.send(WorkerEvent::Status(client.get_status()));
                    }
                    WorkerCommand::LoadModel => match client.load_model() {
                        Ok(msg) => {
                            let _ = event_tx.send(WorkerEvent::Notice(msg));
                            let _ = event_tx.send(WorkerEvent::Status(client.get_status()));
                        }
                        Err(e) => {
                            let _ = event_tx.send(WorkerEvent::Error(e));
                        }
                    },
                    WorkerCommand::UnloadModel => match client.unload_model() {
                        Ok(msg) => {
                            let _ = event_tx.send(WorkerEvent::Notice(msg));
                            let _ = event_tx.send(WorkerEvent::Status(client.get_status()));
                        }
                        Err(e) => {
                            let _ = event_tx.send(WorkerEvent::Error(e));
                        }
                    },
                    WorkerCommand::SwitchModel { model_key } => {
                        match client.switch_model(&model_key) {
                            Ok(msg) => {
                                let _ = event_tx.send(WorkerEvent::Notice(msg));
                                let _ = event_tx.send(WorkerEvent::Status(client.get_status()));
                                let _ = event_tx.send(WorkerEvent::Models(client.list_models()));
                            }
                            Err(e) => {
                                let _ = event_tx.send(WorkerEvent::Error(e));
                            }
                        }
                    }
                    WorkerCommand::Synthesize(params) => {
                        let res = client.synthesize(&params);
                        let _ = event_tx.send(WorkerEvent::Synthesized(res));
                    }
                    WorkerCommand::CancelJob { job_id } => {
                        // Normally dispatched out-of-band in `send()`, handled here as fallback.
                        match client.cancel_job(&job_id) {
                            Ok(msg) => {
                                let _ = event_tx.send(WorkerEvent::Notice(msg));
                            }
                            Err(e) => {
                                let _ = event_tx.send(WorkerEvent::Error(e));
                            }
                        }
                    }
                    WorkerCommand::UploadVoice {
                        filename,
                        name,
                        bytes,
                    } => match client.upload_voice(&filename, &name, &bytes) {
                        Ok(msg) => {
                            let _ = event_tx.send(WorkerEvent::Notice(msg));
                            let _ = event_tx.send(WorkerEvent::Voices(client.list_voices()));
                        }
                        Err(e) => {
                            let _ = event_tx.send(WorkerEvent::Error(e));
                        }
                    },
                    WorkerCommand::DeleteVoice { filename } => {
                        match client.delete_voice(&filename) {
                            Ok(msg) => {
                                let _ = event_tx.send(WorkerEvent::Notice(msg));
                                let _ = event_tx.send(WorkerEvent::Voices(client.list_voices()));
                            }
                            Err(e) => {
                                let _ = event_tx.send(WorkerEvent::Error(e));
                            }
                        }
                    }
                }
            }
        });

        Self {
            cmd_tx,
            event_rx,
            event_tx_cancel,
            shared_config,
        }
    }

    /// Queue a command for the background worker.
    ///
    /// `WorkerCommand::CancelJob` is dispatched on a dedicated lightweight thread so that
    /// cancelling an active synthesis request is never blocked behind the in-flight `Synthesize`.
    pub fn send(&self, cmd: WorkerCommand) {
        match cmd {
            WorkerCommand::Configure { endpoint, token } => {
                if let Ok(mut guard) = self.shared_config.lock() {
                    *guard = (endpoint.clone(), token.clone());
                }
                let _ = self.cmd_tx.send(WorkerCommand::Configure { endpoint, token });
            }
            WorkerCommand::CancelJob { job_id } => {
                let (endpoint, token) = self
                    .shared_config
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let tx = self.event_tx_cancel.clone();
                thread::spawn(move || {
                    let client = MossClient::new(endpoint, token);
                    match client.cancel_job(&job_id) {
                        Ok(msg) => {
                            let _ = tx.send(WorkerEvent::Notice(msg));
                        }
                        Err(e) => {
                            let _ = tx.send(WorkerEvent::Error(e));
                        }
                    }
                });
            }
            other => {
                let _ = self.cmd_tx.send(other);
            }
        }
    }

    /// Non-blocking poll for the next event from the background worker.
    pub fn try_recv(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }
}

// ---------------------------------------------------------------------------
// Unit tests with local TcpListener mock server
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SynthesisMode;
    use std::net::TcpListener;

    fn tiny_pcm16_wav() -> Vec<u8> {
        let samples: [i16; 8] = [0, 8192, 16384, 8192, 0, -8192, -16384, -8192];
        let data_len = (samples.len() * 2) as u32;
        let mut body = Vec::new();
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&24_000u32.to_le_bytes());
        body.extend_from_slice(&(24_000u32 * 2).to_le_bytes());
        body.extend_from_slice(&2u16.to_le_bytes());
        body.extend_from_slice(&16u16.to_le_bytes());
        body.extend_from_slice(b"data");
        body.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            body.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(&body);
        wav
    }

    struct RecordedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    fn read_mock_request(stream: &mut TcpStream) -> RecordedRequest {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos;
            }
            let n = stream.read(&mut tmp).expect("read mock request");
            if n == 0 {
                break buf.len();
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let header_str = std::str::from_utf8(&buf[..header_end]).unwrap();
        let mut lines = header_str.split("\r\n");
        let req_line = lines.next().unwrap();
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap().to_string();
        let path = parts.next().unwrap().to_string();
        let mut headers = Vec::new();
        let mut content_length = 0usize;
        for line in lines {
            if let Some(c) = line.find(':') {
                let k = line[..c].trim().to_string();
                let v = line[c + 1..].trim().to_string();
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.parse().unwrap_or(0);
                }
                headers.push((k, v));
            }
        }
        let mut body = buf[header_end + 4..].to_vec();
        while body.len() < content_length {
            let n = stream.read(&mut tmp).expect("read mock body");
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(content_length);
        RecordedRequest {
            method,
            path,
            headers,
            body,
        }
    }

    fn spawn_one_shot_server<F>(handler: F) -> String
    where
        F: FnOnce(RecordedRequest) -> Vec<u8> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept connection");
            let req = read_mock_request(&mut stream);
            let resp = handler(req);
            stream.write_all(&resp).expect("write mock response");
            let _ = stream.flush();
        });
        format!("http://127.0.0.1:{port}")
    }

    #[test]
    fn json_parser_and_serializer_roundtrip() {
        let src = r#"{
            "str": "hello \"world\"\nline2 \u0041 \uD83D\uDE00",
            "num": -42.5,
            "int": 100,
            "bool_t": true,
            "bool_f": false,
            "nil": null,
            "arr": [1, "two", {"nested": true}]
        }"#;
        let val = parse_json(src).expect("parse json");
        assert_eq!(
            val.get("str").and_then(JsonValue::as_str),
            Some("hello \"world\"\nline2 A \u{1F600}")
        );
        assert_eq!(val.get("num").and_then(JsonValue::as_f64), Some(-42.5));
        assert_eq!(val.get("int").and_then(JsonValue::as_u64), Some(100));
        assert_eq!(val.get("bool_t").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(val.get("bool_f").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(val.get("nil"), Some(&JsonValue::Null));

        let serialized = val.to_json_string();
        let reparsed = parse_json(&serialized).expect("reparse json");
        assert_eq!(val, reparsed);
    }

    #[test]
    fn endpoint_parsing_and_scheme_validation() {
        let ep = ParsedEndpoint::parse("http://localhost").unwrap();
        assert_eq!(ep.host, "localhost");
        assert_eq!(ep.port, 80);

        let ep2 = ParsedEndpoint::parse("http://10.0.2.2:8787/").unwrap();
        assert_eq!(ep2.host, "10.0.2.2");
        assert_eq!(ep2.port, 8787);
        assert_eq!(ep2.base_path, "");

        assert!(ParsedEndpoint::parse("https://example.com").is_err());
        assert!(ParsedEndpoint::parse("ftp://example.com").is_err());
        assert!(ParsedEndpoint::parse("127.0.0.1:8787").is_err());
    }

    #[test]
    fn client_get_status_with_bearer_and_chunked_encoding() {
        let url = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "GET");
            assert_eq!(req.path, "/api/status");
            let auth = req
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                .map(|(_, v)| v.as_str());
            assert_eq!(auth, Some("Bearer secret-tok"));

            let part1 = r#"{"status":"ready","progress":100,"message":"Loaded","#;
            let part2 = r#""model_id":"moss-v1","device":"mps","chip":"Apple M5","models_dir":"/models","error":null}"#;
            format!(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                part1.len(),
                part1,
                part2.len(),
                part2
            )
            .into_bytes()
        });

        let client = MossClient::new(url, Some("secret-tok".to_string()));
        let status = client.get_status().expect("get_status");
        assert_eq!(status.status, "ready");
        assert_eq!(status.progress, 100);
        assert_eq!(status.model_id, "moss-v1");
        assert_eq!(status.chip, "Apple M5");
        assert_eq!(status.error, None);
    }

    #[test]
    fn client_list_models_and_switch_model() {
        let url_list = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "GET");
            assert_eq!(req.path, "/api/models");
            let body = r#"{"models":[{"key":"moss-pro","id":"OpenMOSS/MOSS-TTS-Pro","description":"Pro model","size_gb":4.5,"recommended":true,"downloaded":true,"active":true}]}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let client = MossClient::new(url_list, None);
        let models = client.list_models().expect("list_models");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].key, "moss-pro");
        assert!(models[0].active);
        assert!((models[0].size_gb - 4.5).abs() < 1e-4);

        let url_switch = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/api/switch-model");
            let parsed = parse_json(std::str::from_utf8(&req.body).unwrap()).unwrap();
            assert_eq!(
                parsed.get("model_key").and_then(JsonValue::as_str),
                Some("moss-lite")
            );
            let body = r#"{"message":"Switched to moss-lite"}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let client2 = MossClient::new(url_switch, None);
        let msg = client2.switch_model("moss-lite").expect("switch_model");
        assert_eq!(msg, "Switched to moss-lite");
    }

    #[test]
    fn client_voices_list_upload_and_delete() {
        let url_list = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "GET");
            assert_eq!(req.path, "/api/voices");
            let body = r#"{"voices":[{"name":"Narrator","filename":"narrator sample.wav","size":12345}]}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let voices = MossClient::new(url_list, None)
            .list_voices()
            .expect("list_voices");
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].name, "Narrator");
        assert_eq!(voices[0].filename, "narrator sample.wav");
        assert_eq!(voices[0].size, 12345);

        let wav = tiny_pcm16_wav();
        let wav_expected = wav.clone();
        let url_upload = spawn_one_shot_server(move |req| {
            assert_eq!(req.method, "POST");
            assert!(req.path.starts_with("/api/voices/upload"));
            assert!(req.path.contains("name=My%20Voice"));
            let ct = req
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            assert!(ct.starts_with("multipart/form-data; boundary="));
            let body_str = String::from_utf8_lossy(&req.body);
            assert!(body_str.contains("name=\"file\"; filename=\"clip.wav\""));
            assert!(body_str.contains("name=\"name\""));
            assert!(body_str.contains("My Voice"));
            assert!(find_subslice(&req.body, &wav_expected).is_some());

            let body = r#"{"message":"Voice uploaded"}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let upload_msg = MossClient::new(url_upload, None)
            .upload_voice("clip.wav", "My Voice", &wav)
            .expect("upload_voice");
        assert_eq!(upload_msg, "Voice uploaded");

        let url_delete = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "DELETE");
            assert_eq!(req.path, "/api/voices/narrator%20sample.wav");
            let body = r#"{"message":"Deleted"}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let del_msg = MossClient::new(url_delete, None)
            .delete_voice("narrator sample.wav")
            .expect("delete_voice");
        assert_eq!(del_msg, "Deleted");
    }

    #[test]
    fn client_synthesize_and_cancel_job() {
        let wav = tiny_pcm16_wav();
        let url_synth = spawn_one_shot_server(move |req| {
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/api/synthesize");
            let parsed = parse_json(std::str::from_utf8(&req.body).unwrap()).unwrap();
            assert_eq!(parsed.get("text").and_then(JsonValue::as_str), Some("Test line"));
            assert_eq!(parsed.get("mode").and_then(JsonValue::as_str), Some("clone"));
            assert_eq!(parsed.get("voice").and_then(JsonValue::as_str), Some("hero.wav"));
            assert_eq!(parsed.get("save_to_desktop").and_then(JsonValue::as_bool), Some(false));
            assert_eq!(parsed.get("seed").and_then(JsonValue::as_u64), Some(42));
            assert_eq!(parsed.get("job_id").and_then(JsonValue::as_str), Some("job-99"));

            let mut resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nX-Filename: synth_42.wav\r\nContent-Length: {}\r\n\r\n",
                wav.len()
            )
            .into_bytes();
            resp.extend_from_slice(&wav);
            resp
        });

        let params = SynthesizeParams {
            text: "Test line".to_string(),
            language: "English".to_string(),
            voice: Some("hero.wav".to_string()),
            mode: SynthesisMode::Clone,
            seed: Some(42),
            job_id: "job-99".to_string(),
            ..SynthesizeParams::default()
        };
        let audio = MossClient::new(url_synth, None)
            .synthesize(&params)
            .expect("synthesize");
        assert_eq!(audio.suggested_filename, "synth_42.wav");
        assert_eq!(audio.sample_rate, 24_000);
        assert_eq!(audio.peaks.len(), crate::audio::WAVEFORM_BINS);

        // 503 handling
        let url_503 = spawn_one_shot_server(|_| {
            let body = r#"{"detail":"Model loading"}"#;
            format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let err = MossClient::new(url_503, None)
            .synthesize(&params)
            .expect_err("503 should return Err");
        assert!(err.contains("503"));
        assert!(err.contains("Model loading"));

        // cancel_job
        let url_cancel = spawn_one_shot_server(|req| {
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/api/jobs/job-99/cancel");
            let body = r#"{"message":"Cancellation requested"}"#;
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        });
        let cancel_msg = MossClient::new(url_cancel, None)
            .cancel_job("job-99")
            .expect("cancel_job");
        assert_eq!(cancel_msg, "Cancellation requested");
    }
}
