// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The HTTP/1.1 Needle needs: one request per connection (`Connection: close`),
//! bodies by `Content-Length`, `chunked`, or the end of the connection.
use crate::url::Url;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HEADERS: usize = 128;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_INTERIM_RESPONSES: usize = 8;
const MAX_CHUNK_LINE_BYTES: usize = 4096;

#[inline]
fn find_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 { return None; }
    let mut i = 0;
    for c in buf.chunks_exact(16) {
        let mut any = false;
        for &x in c { any |= x == b'\r'; }
        if any {
            for (k, &x) in c.iter().enumerate() {
                if x == b'\r' {
                    let p = i + k;
                    if p + 1 < buf.len() && buf[p + 1] == b'\n' {
                        return Some(p);
                    }
                }
            }
        }
        i += 16;
    }
    for (k, &x) in buf[i..].iter().enumerate() {
        if x == b'\r' {
            let p = i + k;
            if p + 1 < buf.len() && buf[p + 1] == b'\n' {
                return Some(p);
            }
        }
    }
    None
}

#[inline]
fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 { return None; }
    let mut i = 0;
    for c in buf.chunks_exact(16) {
        let mut any = false;
        for &x in c { any |= x == b'\r'; }
        if any {
            for (k, &x) in c.iter().enumerate() {
                if x == b'\r' {
                    let p = i + k;
                    if p + 3 < buf.len() && buf[p + 1] == b'\n' && buf[p + 2] == b'\r' && buf[p + 3] == b'\n' {
                        return Some(p);
                    }
                }
            }
        }
        i += 16;
    }
    for (k, &x) in buf[i..].iter().enumerate() {
        if x == b'\r' {
            let p = i + k;
            if p + 3 < buf.len() && buf[p + 1] == b'\n' && buf[p + 2] == b'\r' && buf[p + 3] == b'\n' {
                return Some(p);
            }
        }
    }
    None
}

#[inline]
fn push_usize(out: &mut Vec<u8>, mut v: usize) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 { break; }
    }
    out.extend_from_slice(&tmp[i..]);
}

#[inline]
fn build_request(method: &str, path: &str, host: &str, content_type: Option<&str>, body: &[u8]) -> Vec<u8> {
    let need_len = content_type.is_some() || !body.is_empty() || method == "POST" || method == "PUT";
    let mut cap = 68 + method.len() + path.len() + host.len() + body.len();
    if let Some(t) = content_type {
        cap = cap.saturating_add(16).saturating_add(t.len());
    }
    if need_len {
        cap = cap.saturating_add(38);
    }
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(method.as_bytes());
    out.push(b' ');
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    out.extend_from_slice(host.as_bytes());
    out.extend_from_slice(b"\r\nUser-Agent: Needle/0.1 (SexOS)\r\nConnection: close\r\n");
    if let Some(t) = content_type {
        out.extend_from_slice(b"Content-Type: ");
        out.extend_from_slice(t.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if need_len {
        out.extend_from_slice(b"Content-Length: ");
        push_usize(&mut out, body.len());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(body);
    out
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
        )
}

fn is_valid_header_value(s: &str) -> bool {
    s.bytes().all(|b| b == b'\t' || (b >= 0x20 && b != 0x7F))
}

fn is_valid_request_target(s: &str) -> bool {
    s.starts_with('/') && s.bytes().all(|b| b > 0x20 && b < 0x7F)
}

fn is_valid_host(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if s.contains(':') {
        return s.bytes().all(|b| b.is_ascii_hexdigit() || matches!(b, b':' | b'.'));
    }
    s.bytes()
        .all(|b| b > 0x20 && b < 0x7F && !matches!(b, b'/' | b'?' | b'#' | b'@' | b'\\' | b'[' | b']'))
}

fn sanitize_token(s: &str, fallback: &str) -> String {
    let clean: String = s.chars().filter(|c| c.is_ascii() && is_tchar(*c as u8)).collect();
    if clean.is_empty() { fallback.to_string() } else { clean }
}

fn sanitize_target(s: &str) -> String {
    let mut clean = String::with_capacity(s.len() + 1);
    let mut first = true;
    for c in s.chars() {
        if c.is_ascii() && (c as u8) > 0x20 && (c as u8) < 0x7F {
            if first && c != '/' {
                clean.push('/');
            }
            first = false;
            clean.push(c);
        }
    }
    if first {
        clean.push('/');
    }
    clean
}

fn sanitize_header_value(s: &str) -> String {
    s.chars()
        .filter(|&c| !c.is_ascii() || c == '\t' || ((c as u8) >= 0x20 && (c as u8) != 0x7F))
        .collect()
}

/// Strictly validated request builder; rejects CRLF/header/target injection.
pub fn try_request(method: &str, url: &Url, content_type: Option<&str>, body: &[u8]) -> Result<Vec<u8>, Error> {
    if method.is_empty() || !method.bytes().all(is_tchar) {
        return Err(Error::Malformed);
    }
    if !is_valid_host(&url.host) || url.port == 0 {
        return Err(Error::Malformed);
    }
    if !is_valid_request_target(&url.path) {
        return Err(Error::Malformed);
    }
    if let Some(t) = content_type {
        if t.is_empty() || !is_valid_header_value(t) {
            return Err(Error::Malformed);
        }
    }
    let host_hdr = url.host_header();
    if !is_valid_header_value(&host_hdr) {
        return Err(Error::Malformed);
    }
    Ok(build_request(method, &url.path, &host_hdr, content_type, body))
}

/// A request's bytes. `body` with a `content_type` gets a Content-Length.
///
/// Strips any control/CRLF bytes if called with an unvalidated `Url` or header
/// value; prefer [`try_request`] when strict error reporting is desired.
pub fn request(method: &str, url: &Url, content_type: Option<&str>, body: &[u8]) -> Vec<u8> {
    if let Ok(req) = try_request(method, url, content_type, body) {
        return req;
    }
    let clean_method = sanitize_token(method, "GET");
    let clean_path = sanitize_target(&url.path);
    let clean_host = sanitize_header_value(&url.host_header())
        .chars()
        .filter(|&c| !c.is_ascii_whitespace())
        .collect::<String>();
    let clean_ct = content_type.map(sanitize_header_value).filter(|ct| !ct.is_empty());
    build_request(&clean_method, &clean_path, &clean_host, clean_ct.as_deref(), body)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}
impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Malformed, Truncated, TooLarge }

/// A whole response from `data`, or `Ok(None)` while more bytes are needed.
/// `eof` says the connection has closed (which ends a body with no length).
pub fn parse_response(mut data: &[u8], eof: bool) -> Result<Option<Response>, Error> {
    let mut interim_count = 0usize;
    loop {
        let search_len = data.len().min(MAX_HEADER_BYTES.saturating_add(4));
        let Some(end) = find_crlfcrlf(&data[..search_len]) else {
            if data.len() > MAX_HEADER_BYTES {
                return Err(Error::TooLarge);
            }
            return if eof { Err(Error::Truncated) } else { Ok(None) };
        };
        if end > MAX_HEADER_BYTES {
            return Err(Error::TooLarge);
        }
        let head = core::str::from_utf8(&data[..end]).map_err(|_| Error::Malformed)?;
        let mut lines = head.split("\r\n");
        let status_line = lines.next().ok_or(Error::Malformed)?;
        if status_line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(Error::Malformed);
        }
        let mut parts = status_line.splitn(3, ' ');
        let version = parts.next().ok_or(Error::Malformed)?;
        if version != "HTTP/1.1" && version != "HTTP/1.0" {
            return Err(Error::Malformed);
        }
        let status_str = parts.next().ok_or(Error::Malformed)?;
        if status_str.len() != 3 || !status_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Error::Malformed);
        }
        let status: u16 = status_str.parse().map_err(|_| Error::Malformed)?;
        if !(100..=599).contains(&status) {
            return Err(Error::Malformed);
        }

        let mut headers = Vec::with_capacity(8);
        for l in lines {
            if headers.len() >= MAX_HEADERS {
                return Err(Error::TooLarge);
            }
            let (k, v) = l.split_once(':').ok_or(Error::Malformed)?;
            if k.is_empty() || !k.bytes().all(is_tchar) {
                return Err(Error::Malformed);
            }
            if !is_valid_header_value(v) {
                return Err(Error::Malformed);
            }
            let v_trimmed = v.trim_matches(|c| c == ' ' || c == '\t');
            headers.push((k.to_string(), v_trimmed.to_string()));
        }

        let rest = &data[end + 4..];
        // 1xx (100 Continue) carries no body: skip iteratively up to MAX_INTERIM_RESPONSES.
        if (100..200).contains(&status) {
            interim_count += 1;
            if interim_count > MAX_INTERIM_RESPONSES {
                return Err(Error::Malformed);
            }
            data = rest;
            continue;
        }

        let mut has_te = false;
        let mut is_chunked = false;
        let mut content_length: Option<usize> = None;
        for (k, v) in &headers {
            if k.eq_ignore_ascii_case("transfer-encoding") {
                if has_te || !v.eq_ignore_ascii_case("chunked") {
                    return Err(Error::Malformed);
                }
                has_te = true;
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("content-length") {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(Error::Malformed);
                }
                let parsed: usize = v.parse().map_err(|_| Error::TooLarge)?;
                if let Some(prev) = content_length {
                    if prev != parsed {
                        return Err(Error::Malformed);
                    }
                } else {
                    content_length = Some(parsed);
                }
            }
        }
        if has_te && content_length.is_some() {
            return Err(Error::Malformed);
        }

        let mut r = Response { status, headers, body: Vec::new() };

        if status == 204 || status == 304 {
            return Ok(Some(r));
        }

        if is_chunked {
            let mut at = 0usize;
            loop {
                let tail = &rest[at..];
                let line_search = tail.len().min(MAX_CHUNK_LINE_BYTES.saturating_add(2));
                let Some(nl) = find_crlf(&tail[..line_search]) else {
                    if tail.len() > MAX_CHUNK_LINE_BYTES {
                        return Err(Error::TooLarge);
                    }
                    return if eof { Err(Error::Truncated) } else { Ok(None) };
                };
                if nl > MAX_CHUNK_LINE_BYTES {
                    return Err(Error::TooLarge);
                }
                let size_text = core::str::from_utf8(&tail[..nl]).map_err(|_| Error::Malformed)?;
                if size_text.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
                    return Err(Error::Malformed);
                }
                let hex = size_text.split(';').next().unwrap_or("").trim();
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(Error::Malformed);
                }
                let size = usize::from_str_radix(hex, 16).map_err(|_| Error::TooLarge)?;
                at = at.checked_add(nl).and_then(|x| x.checked_add(2)).ok_or(Error::TooLarge)?;
                if size == 0 {
                    // Terminating CRLF (or optional trailer headers ending in CRLFCRLF).
                    let trailer = &rest[at..];
                    if trailer.starts_with(b"\r\n") {
                        return Ok(Some(r));
                    }
                    if trailer.len() < 2 {
                        return if eof { Err(Error::Truncated) } else { Ok(None) };
                    }
                    if trailer[0] == b'\r' || trailer[0] == b'\n' {
                        return Err(Error::Malformed);
                    }
                    let tr_search = trailer.len().min(MAX_HEADER_BYTES.saturating_add(4));
                    if find_crlfcrlf(&trailer[..tr_search]).is_some() {
                        return Ok(Some(r));
                    }
                    if trailer.len() > MAX_HEADER_BYTES {
                        return Err(Error::TooLarge);
                    }
                    return if eof { Err(Error::Truncated) } else { Ok(None) };
                }
                if size > MAX_BODY_BYTES {
                    return Err(Error::TooLarge);
                }
                let new_len = r.body.len().checked_add(size).ok_or(Error::TooLarge)?;
                if new_len > MAX_BODY_BYTES {
                    return Err(Error::TooLarge);
                }
                let data_end = at.checked_add(size).ok_or(Error::TooLarge)?;
                let chunk_end = data_end.checked_add(2).ok_or(Error::TooLarge)?;
                if rest.len() < chunk_end {
                    return if eof { Err(Error::Truncated) } else { Ok(None) };
                }
                if &rest[data_end..chunk_end] != b"\r\n" {
                    return Err(Error::Malformed);
                }
                r.body.extend_from_slice(&rest[at..data_end]);
                at = chunk_end;
            }
        }

        if let Some(n) = content_length {
            if n > MAX_BODY_BYTES {
                return Err(Error::TooLarge);
            }
            if rest.len() < n {
                return if eof { Err(Error::Truncated) } else { Ok(None) };
            }
            r.body = rest[..n].to_vec();
            return Ok(Some(r));
        }

        if !eof {
            return Ok(None);
        }
        if rest.len() > MAX_BODY_BYTES {
            return Err(Error::TooLarge);
        }
        r.body = rest.to_vec();
        return Ok(Some(r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bodies() {
        let u = Url::parse("http://h:8080/eSCL/ScanJobs").unwrap();
        assert_eq!(request("POST", &u, Some("text/xml"), b"<x/>"),
            b"POST /eSCL/ScanJobs HTTP/1.1\r\nHost: h:8080\r\nUser-Agent: Needle/0.1 (SexOS)\r\nConnection: close\r\nContent-Type: text/xml\r\nContent-Length: 4\r\n\r\n<x/>".to_vec());
        let full = b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc";
        assert_eq!(parse_response(&full[..full.len() - 1], false), Ok(None));
        assert_eq!(parse_response(full, false).unwrap().unwrap().body, b"abc");
        let ch = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x=y\r\nde\r\n0\r\n\r\n";
        assert_eq!(parse_response(ch, false).unwrap().unwrap().body, b"abcde");
        let close = b"HTTP/1.0 201 Created\r\nLocation: /eSCL/ScanJobs/7\r\n\r\nxy";
        assert_eq!(parse_response(close, false), Ok(None));
        let r = parse_response(close, true).unwrap().unwrap();
        assert_eq!((r.status, r.header("location"), r.body.as_slice()), (201, Some("/eSCL/ScanJobs/7"), &b"xy"[..]));
        let cont = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
        assert_eq!(parse_response(cont, false).unwrap().unwrap().status, 404);
    }

    #[test]
    fn boundary_and_split_edges() {
        for pad in 12..20 {
            let mut msg = alloc::vec![b'a'; pad];
            msg[0] = b'\r';
            msg.extend_from_slice(b"\r\n\r\n");
            assert_eq!(find_crlfcrlf(&msg), Some(pad));
            assert_eq!(find_crlf(&msg), Some(pad));
        }
        let mut exact = alloc::vec![b'x'; MAX_HEADER_BYTES];
        exact.extend_from_slice(b"\r\n\r\n");
        assert_eq!(parse_response(&exact, false), Err(Error::Malformed));
        let mut over = alloc::vec![b'x'; MAX_HEADER_BYTES + 1];
        over.extend_from_slice(b"\r\n\r\n");
        assert_eq!(parse_response(&over, false), Err(Error::TooLarge));
        let mut trailer = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n0\r\nX-A: 1".to_vec();
        assert_eq!(parse_response(&trailer, false), Ok(None));
        trailer.extend_from_slice(b"\r\n\r\n");
        assert_eq!(parse_response(&trailer, false).unwrap().unwrap().body, b"hi");
        let bad_url = Url { scheme: alloc::string::String::from("http"), host: alloc::string::String::from("h"), port: 8080, path: alloc::string::String::from("no-slash\r\n") };
        assert_eq!(try_request("GET", &bad_url, None, b""), Err(Error::Malformed));
        assert!(request("GET", &bad_url, None, b"").starts_with(b"GET /no-slash HTTP/1.1\r\n"));
    }
}
