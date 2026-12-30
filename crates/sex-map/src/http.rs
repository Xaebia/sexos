// SPDX-License-Identifier: GPL-3.0-only
//! Just enough HTTP/1.1 for tiles and JSON: `http://` URLs, a GET request, and a
//! response read whole (Content-Length, chunked, or to the close).
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Url { pub host: String, pub port: u16, pub path: String }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error { NotHttp, BadUrl, BadResponse, Truncated }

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
fn push_u16(out: &mut String, mut v: u16) {
    let mut tmp = [0u8; 5];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 { break; }
    }
    out.push_str(core::str::from_utf8(&tmp[i..]).unwrap_or(""));
}

pub fn parse_url(url: &str) -> Result<Url, Error> {
    let rest = url.strip_prefix("http://").ok_or(if url.starts_with("https://") { Error::NotHttp } else { Error::BadUrl })?;
    let (authority, path) = match rest.find('/') { Some(i) => (&rest[..i], &rest[i..]), None => (rest, "/") };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.is_empty() => (h, p.parse().map_err(|_| Error::BadUrl)?),
        _ => (authority, 80),
    };
    if host.is_empty() || host.contains(['@', ' ']) { return Err(Error::BadUrl); }
    Ok(Url { host: host.to_string(), port, path: path.to_string() })
}

pub fn request(u: &Url) -> String {
    let cap = 104 + u.path.len() + u.host.len() + if u.port == 80 { 0 } else { 6 };
    let mut out = String::with_capacity(cap);
    out.push_str("GET ");
    out.push_str(&u.path);
    out.push_str(" HTTP/1.1\r\nHost: ");
    out.push_str(&u.host);
    if u.port != 80 {
        out.push(':');
        push_u16(&mut out, u.port);
    }
    out.push_str("\r\nUser-Agent: Rendezvous/0.1 (SexOS)\r\nAccept: */*\r\nAccept-Encoding: gzip\r\nConnection: close\r\n\r\n");
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response { pub status: u16, pub headers: Vec<(String, String)>, pub body: Vec<u8> }

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> { self.headers.iter().find(|h| h.0.eq_ignore_ascii_case(name)).map(|h| h.1.as_str()) }
}

/// Parses a whole response (the connection has closed). A gzip Content-Encoding is
/// left for the caller ([`crate::inflate`]).
pub fn parse_response(raw: &[u8]) -> Result<Response, Error> {
    let end = find_crlfcrlf(raw).ok_or(Error::Truncated)?;
    let head = core::str::from_utf8(&raw[..end]).map_err(|_| Error::BadResponse)?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or(Error::BadResponse)?;
    let mut parts = status_line.splitn(3, ' ');
    if !parts.next().unwrap_or("").starts_with("HTTP/1.") { return Err(Error::BadResponse); }
    let status = parts.next().and_then(|s| s.parse().ok()).ok_or(Error::BadResponse)?;
    let mut headers = Vec::with_capacity(8);
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let rest = &raw[end + 4..];
    let mut r = Response { status, headers, body: Vec::new() };
    if r.header("Transfer-Encoding").is_some_and(|t| t.eq_ignore_ascii_case("chunked")) {
        r.body = dechunk(rest)?;
    } else if let Some(n) = r.header("Content-Length").and_then(|n| n.parse::<usize>().ok()) {
        if rest.len() < n { return Err(Error::Truncated); }
        r.body = rest[..n].to_vec();
    } else {
        r.body = rest.to_vec();
    }
    Ok(r)
}

fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    loop {
        let eol = find_crlf(b).ok_or(Error::Truncated)?;
        let size_text = core::str::from_utf8(&b[..eol]).map_err(|_| Error::BadResponse)?;
        let size = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16).map_err(|_| Error::BadResponse)?;
        b = &b[eol + 2..];
        if size == 0 { return Ok(out); }
        let need = size.checked_add(2).ok_or(Error::Truncated)?;
        if b.len() < need { return Err(Error::Truncated); }
        out.extend_from_slice(&b[..size]);
        b = &b[need..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_and_parse_edges() {
        let u80 = parse_url("http://tiles.example/14/1/2.mvt").unwrap();
        assert_eq!(request(&u80), "GET /14/1/2.mvt HTTP/1.1\r\nHost: tiles.example\r\nUser-Agent: Rendezvous/0.1 (SexOS)\r\nAccept: */*\r\nAccept-Encoding: gzip\r\nConnection: close\r\n\r\n");
        let u8080 = parse_url("http://127.0.0.1:8080/a").unwrap();
        assert!(request(&u8080).contains("Host: 127.0.0.1:8080\r\n"));
        for pad in 12..20 {
            let mut msg = alloc::vec![b'a'; pad];
            msg[0] = b'\r';
            msg.extend_from_slice(b"\r\n\r\n");
            assert_eq!(find_crlfcrlf(&msg), Some(pad));
            assert_eq!(find_crlf(&msg), Some(pad));
        }
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let r = parse_response(chunked).unwrap();
        assert_eq!((r.status, r.body.as_slice()), (200, &b"hello world"[..]));
        let overflow = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n";
        assert_eq!(parse_response(overflow), Err(Error::Truncated));
        assert_eq!(parse_response(&alloc::vec![b'x'; 200]), Err(Error::Truncated));
    }
}
