// SPDX-License-Identifier: GPL-3.0-only
//! Fast HTTP/1.1 request parser and static-file response builder.
//!
//! Supports keep-alive, `GET`/`HEAD`, `If-None-Match` (304), single byte-range
//! `Range` (206 / 416), pre-compressed `.br`/`.gz` negotiation, optional
//! COOP/COEP headers for WASM/SharedArrayBuffer Three.js games, and WebSocket
//! upgrade detection.

use crate::cache::CachedAsset;
use crate::mime::{cache_control_for_path, mime_for_path, sanitize_path};

pub const MAX_HEADER_BYTES: usize = 16 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub method: String,
    pub target: String,
    pub keep_alive: bool,
    pub accept_br: bool,
    pub accept_gzip: bool,
    pub if_none_match: Option<String>,
    pub range: Option<String>,
    pub ws_key: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    Incomplete,
    TooLarge,
    Malformed,
}

/// Parse one HTTP/1.1 request header block from `buf`.
/// Returns `Ok((request, header_bytes_consumed))`.
pub fn parse_request(buf: &[u8]) -> Result<(Request, usize), ParseError> {
    let end = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4);
    let Some(consumed) = end else {
        return if buf.len() > MAX_HEADER_BYTES {
            Err(ParseError::TooLarge)
        } else {
            Err(ParseError::Incomplete)
        };
    };
    if consumed > MAX_HEADER_BYTES {
        return Err(ParseError::TooLarge);
    }
    let text = core::str::from_utf8(&buf[..consumed - 4]).map_err(|_| ParseError::Malformed)?;
    let mut lines = text.split("\r\n");
    let first = lines.next().ok_or(ParseError::Malformed)?;
    let mut parts = first.split_whitespace();
    let method = parts.next().ok_or(ParseError::Malformed)?.to_string();
    let target = parts.next().ok_or(ParseError::Malformed)?.to_string();
    let version = parts.next().ok_or(ParseError::Malformed)?;
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(ParseError::Malformed);
    }

    let mut keep_alive = version == "HTTP/1.1";
    let mut accept_br = false;
    let mut accept_gzip = false;
    let mut if_none_match = None;
    let mut range = None;
    let mut upgrade_ws = false;
    let mut ws_key = None;

    for line in lines {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if key.eq_ignore_ascii_case("connection") {
            let low = val.to_ascii_lowercase();
            if low.contains("close") {
                keep_alive = false;
            } else if low.contains("keep-alive") {
                keep_alive = true;
            }
        } else if key.eq_ignore_ascii_case("accept-encoding") {
            let low = val.to_ascii_lowercase();
            accept_br = low.contains("br");
            accept_gzip = low.contains("gzip");
        } else if key.eq_ignore_ascii_case("if-none-match") {
            if_none_match = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("range") {
            range = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("upgrade") {
            upgrade_ws = val.eq_ignore_ascii_case("websocket");
        } else if key.eq_ignore_ascii_case("sec-websocket-key") {
            ws_key = Some(val.to_string());
        }
    }

    if !upgrade_ws {
        ws_key = None;
    }

    Ok((
        Request {
            method,
            target,
            keep_alive,
            accept_br,
            accept_gzip,
            if_none_match,
            range,
            ws_key,
        },
        consumed,
    ))
}

/// Parse a single `bytes=start-end` Range header against `total_len`.
pub fn parse_byte_range(header: &str, total_len: usize) -> Option<(usize, usize)> {
    if total_len == 0 {
        return None;
    }
    let spec = header.strip_prefix("bytes=")?.trim();
    if spec.contains(',') {
        return None;
    }
    let (start_s, end_s) = spec.split_once('-')?;
    if start_s.is_empty() {
        let suffix: usize = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total_len.saturating_sub(suffix);
        return Some((start, total_len - 1));
    }
    let start: usize = start_s.parse().ok()?;
    if start >= total_len {
        return None;
    }
    let end = if end_s.is_empty() {
        total_len - 1
    } else {
        end_s.parse::<usize>().ok()?.min(total_len - 1)
    };
    if start > end {
        return None;
    }
    Some((start, end))
}

#[derive(Clone, Copy, Debug)]
pub struct ServeOptions {
    pub coop_coep: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self { coop_coep: true }
    }
}

pub trait AssetStore {
    fn read_file(&mut self, rel_path: &str) -> Option<Vec<u8>>;
}

/// Resolve a request target into a cached/loaded asset, preferring `.br` then `.gz`
/// when the client advertises support.
pub fn resolve_asset(
    req: &Request,
    cache: &mut crate::cache::AssetCache,
    store: &mut impl AssetStore,
) -> Option<CachedAsset> {
    let rel = sanitize_path(&req.target)?;
    let mime = mime_for_path(&rel);
    let cc = cache_control_for_path(&rel);

    let candidates: &[(&str, Option<&'static str>)] = if req.accept_br && req.accept_gzip {
        &[(".br", Some("br")), (".gz", Some("gzip")), ("", None)]
    } else if req.accept_br {
        &[(".br", Some("br")), ("", None)]
    } else if req.accept_gzip {
        &[(".gz", Some("gzip")), ("", None)]
    } else {
        &[("", None)]
    };

    for &(suffix, enc) in candidates {
        let path = if suffix.is_empty() {
            rel.clone()
        } else {
            format!("{rel}{suffix}")
        };
        if let Some(hit) = cache.get(&path) {
            return Some(hit);
        }
        if let Some(bytes) = store.read_file(&path) {
            return Some(cache.insert(path, bytes, mime, enc, cc));
        }
    }
    // Directory fallback: `/game` -> `game/index.html`
    if !rel.ends_with("index.html") {
        let idx = format!("{rel}/index.html");
        if let Some(hit) = cache.get(&idx) {
            return Some(hit);
        }
        if let Some(bytes) = store.read_file(&idx) {
            return Some(cache.insert(
                idx,
                bytes,
                "text/html; charset=utf-8",
                None,
                cache_control_for_path("index.html"),
            ));
        }
    }
    None
}

pub fn build_static_response(req: &Request, asset: &CachedAsset, opts: ServeOptions) -> Vec<u8> {
    let conn = if req.keep_alive { "keep-alive" } else { "close" };
    let head_only = req.method == "HEAD";
    let coop = if opts.coop_coep {
        "Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n"
    } else {
        ""
    };
    let enc_hdr = match asset.encoding {
        Some(e) => format!("Content-Encoding: {e}\r\nVary: Accept-Encoding\r\n"),
        None => "Vary: Accept-Encoding\r\n".to_string(),
    };

    if let Some(ref inm) = req.if_none_match {
        if inm.trim() == asset.etag || inm.trim() == "*" {
            return format!(
                "HTTP/1.1 304 Not Modified\r\n\
                 ETag: {}\r\n\
                 Cache-Control: {}\r\n\
                 Connection: {conn}\r\n\
                 {enc_hdr}{coop}\r\n",
                asset.etag, asset.cache_control
            )
            .into_bytes();
        }
    }

    let total = asset.bytes.len();
    if let Some(ref range_hdr) = req.range {
        match parse_byte_range(range_hdr, total) {
            Some((start, end)) => {
                let slice = &asset.bytes[start..=end];
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\n\
                     Content-Type: {}\r\n\
                     Content-Length: {}\r\n\
                     Content-Range: bytes {start}-{end}/{total}\r\n\
                     Accept-Ranges: bytes\r\n\
                     ETag: {}\r\n\
                     Cache-Control: {}\r\n\
                     Connection: {conn}\r\n\
                     {enc_hdr}{coop}\r\n",
                    asset.mime,
                    slice.len(),
                    asset.etag,
                    asset.cache_control
                );
                let mut out = hdr.into_bytes();
                if !head_only {
                    out.extend_from_slice(slice);
                }
                return out;
            }
            None => {
                return format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\n\
                     Content-Range: bytes */{total}\r\n\
                     Content-Length: 0\r\n\
                     Connection: {conn}\r\n\r\n"
                )
                .into_bytes();
            }
        }
    }

    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {}\r\n\
         Content-Length: {total}\r\n\
         Accept-Ranges: bytes\r\n\
         ETag: {}\r\n\
         Cache-Control: {}\r\n\
         Connection: {conn}\r\n\
         {enc_hdr}{coop}\r\n",
        asset.mime, asset.etag, asset.cache_control
    );
    let mut out = hdr.into_bytes();
    if !head_only {
        out.extend_from_slice(&asset.bytes);
    }
    out
}

pub fn build_error_response(code: u16, reason: &str, keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let body = format!("{code} {reason}\n");
    format!(
        "HTTP/1.1 {code} {reason}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: {conn}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

pub fn build_json_response(json: &str, keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: {conn}\r\n\r\n{json}",
        json.len()
    )
    .into_bytes()
}
