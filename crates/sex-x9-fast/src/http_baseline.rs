// SPDX-License-Identifier: GPL-3.0-only
//! Fair, single-process HTTP/1.1 keep-alive (`TCP_NODELAY`) baseline server
//! and client over `127.0.0.1` using pure `std::net`.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const READ_TIMEOUT: Duration = Duration::from_millis(25);
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Format a lowercase hex string for a byte slice (e.g. a 32-byte BLAKE3 digest).
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Format a standard HTTP/1.1 `GET` request with `Connection: keep-alive`.
pub fn format_http_get_request(path: &str, host: &str) -> Vec<u8> {
    format_http_get_with_etag(path, host, None)
}

/// Format a standard HTTP/1.1 `GET` request with optional `If-None-Match`.
pub fn format_http_get_with_etag(path: &str, host: &str, if_none_match: Option<&str>) -> Vec<u8> {
    match if_none_match {
        Some(tag) => {
            let trimmed = tag.trim();
            if trimmed.starts_with('"') || trimmed == "*" {
                format!(
                    "GET {path} HTTP/1.1\r\n\
                     Host: {host}\r\n\
                     User-Agent: x9-bench-http/1.0\r\n\
                     Accept: application/json\r\n\
                     If-None-Match: {trimmed}\r\n\
                     Connection: keep-alive\r\n\r\n"
                )
                .into_bytes()
            } else {
                format!(
                    "GET {path} HTTP/1.1\r\n\
                     Host: {host}\r\n\
                     User-Agent: x9-bench-http/1.0\r\n\
                     Accept: application/json\r\n\
                     If-None-Match: \"{trimmed}\"\r\n\
                     Connection: keep-alive\r\n\r\n"
                )
                .into_bytes()
            }
        }
        None => format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host}\r\n\
             User-Agent: x9-bench-http/1.0\r\n\
             Accept: application/json\r\n\
             Connection: keep-alive\r\n\r\n"
        )
        .into_bytes(),
    }
}

/// Format a standard HTTP/1.1 `GET` request with `Connection: keep-alive` and optional
/// `Authorization: Bearer <token>` + `If-None-Match`.
#[allow(dead_code)]
pub fn format_http_get_with_auth(
    path: &str,
    host: &str,
    if_none_match: Option<&str>,
    bearer_token: Option<&str>,
) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(384);
    let _ = write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: x9-bench-http/1.0\r\nAccept: application/json\r\n"
    );
    if let Some(tok) = bearer_token {
        let _ = write!(s, "Authorization: Bearer {tok}\r\n");
    }
    if let Some(tag) = if_none_match {
        let trimmed = tag.trim();
        if trimmed.starts_with('"') || trimmed == "*" {
            let _ = write!(s, "If-None-Match: {trimmed}\r\n");
        } else {
            let _ = write!(s, "If-None-Match: \"{trimmed}\"\r\n");
        }
    }
    s.push_str("Connection: keep-alive\r\n\r\n");
    s.into_bytes()
}

/// Format a standard HTTP/1.1 `POST` request with `Content-Length` and `Connection: keep-alive`.
pub fn format_http_post_request(path: &str, host: &str, body: &[u8]) -> Vec<u8> {
    let hdr = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host}\r\n\
         User-Agent: x9-bench-http/1.0\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: keep-alive\r\n\r\n",
        body.len()
    );
    let mut out = Vec::with_capacity(hdr.len() + body.len());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Format a standard HTTP/1.1 `200 OK` response header + body.
pub fn format_http_200_response(content_type: &str, etag_hex: &str, body: &[u8]) -> Vec<u8> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         ETag: \"blake3:{etag_hex}\"\r\n\
         Cache-Control: no-cache\r\n\
         Connection: keep-alive\r\n\r\n",
        body.len()
    );
    let mut out = Vec::with_capacity(hdr.len() + body.len());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Format a standard HTTP/1.1 `304 Not Modified` response.
pub fn format_http_304_response(etag_hex: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 304 Not Modified\r\n\
         ETag: \"blake3:{etag_hex}\"\r\n\
         Cache-Control: no-cache\r\n\
         Content-Length: 0\r\n\
         Connection: keep-alive\r\n\r\n"
    )
    .into_bytes()
}

/// Parse the HTTP/1.1 request line (`METHOD PATH HTTP/1.x`), returning `(method, path)`.
pub fn parse_http_request_line(buf: &[u8]) -> Option<(&str, &str)> {
    let line_end = buf
        .windows(2)
        .position(|w| w == b"\r\n")
        .or_else(|| buf.iter().position(|&b| b == b'\n'))
        .unwrap_or(buf.len());
    let first = std::str::from_utf8(&buf[..line_end]).ok()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    let version = parts.next()?;
    if !version.starts_with("HTTP/1.") || parts.next().is_some() {
        return None;
    }
    Some((method, path))
}

/// Parse a full HTTP/1.1 request head, returning `(method, path, header_count)`.
#[allow(dead_code)]
pub fn parse_http_request(buf: &[u8]) -> Option<(&str, &str, usize)> {
    let (head_end, _) = find_header_end(buf)?;
    let head = std::str::from_utf8(&buf[..head_end]).ok()?;
    let mut lines = head.split("\r\n");
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    let version = parts.next()?;
    if !version.starts_with("HTTP/1.") || parts.next().is_some() {
        return None;
    }
    let mut header_count = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let (_k, _v) = line.split_once(':')?;
        header_count += 1;
    }
    Some((method, path, header_count))
}

/// Parse an HTTP/1.1 response, returning `(status, content_len, body_slice)`.
#[allow(dead_code)]
pub fn parse_http_response(buf: &[u8]) -> Option<(u16, usize, &[u8])> {
    let (head_end, sep_len) = find_header_end(buf)?;
    let head = std::str::from_utf8(&buf[..head_end]).ok()?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next()?;
    let status: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok()?;
            }
        }
    }
    let body = &buf[head_end + sep_len..];
    if body.len() < content_len {
        return None;
    }
    Some((status, content_len, &body[..content_len]))
}

fn find_header_end(buf: &[u8]) -> Option<(usize, usize)> {
    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
        return Some((pos, 4));
    }
    if let Some(pos) = buf.windows(2).position(|w| w == b"\n\n") {
        return Some((pos, 2));
    }
    None
}

fn normalize_etag(raw: &str) -> &str {
    let s = raw.trim();
    let s = s.strip_prefix("W/").unwrap_or(s).trim();
    let s = s.trim_matches('"');
    s.strip_prefix("blake3:").unwrap_or(s)
}

fn etag_matches(header_val: &str, expected_hex: &str) -> bool {
    if header_val.trim() == "*" {
        return true;
    }
    header_val
        .split(',')
        .map(normalize_etag)
        .any(|candidate| candidate.eq_ignore_ascii_case(expected_hex))
}

fn write_all_retry(stream: &mut TcpStream, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        match stream.write(data) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write response bytes",
                ))
            }
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::yield_now();
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_exact_retry(stream: &mut TcpStream, mut dst: &mut [u8]) -> io::Result<()> {
    while !dst.is_empty() {
        match stream.read(dst) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading HTTP body",
                ))
            }
            Ok(n) => dst = &mut dst[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

struct SharedServerState {
    telemetry_json: Vec<u8>,
    telemetry_etag_hex: String,
    asset_4m: Vec<u8>,
    asset_etag_hex: String,
    state_json: RwLock<Vec<u8>>,
}

/// Single-process, multi-connection HTTP/1.1 keep-alive baseline server on `127.0.0.1`.
pub struct HttpBaselineServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpBaselineServer {
    /// Start an HTTP/1.1 keep-alive server on an ephemeral `127.0.0.1` port.
    pub fn start(
        telemetry_json: Vec<u8>,
        asset_4m: Vec<u8>,
        asset_etag: [u8; 32],
        state_json: Vec<u8>,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;

        let telemetry_etag = *blake3::hash(&telemetry_json).as_bytes();
        let telemetry_etag_hex = encode_hex(&telemetry_etag);
        let asset_etag_hex = encode_hex(&asset_etag);

        let shared = Arc::new(SharedServerState {
            telemetry_json,
            telemetry_etag_hex,
            asset_4m,
            asset_etag_hex,
            state_json: RwLock::new(state_json),
        });

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_accept = Arc::clone(&shutdown);

        let accept_thread = thread::Builder::new()
            .name("http-baseline-accept".into())
            .spawn(move || {
                let mut workers: Vec<JoinHandle<()>> = Vec::new();
                while !shutdown_accept.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if shutdown_accept.load(Ordering::Acquire) {
                                drop(stream);
                                break;
                            }
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
                            let state = Arc::clone(&shared);
                            let worker_shutdown = Arc::clone(&shutdown_accept);
                            if let Ok(handle) = thread::Builder::new()
                                .name("http-baseline-conn".into())
                                .spawn(move || handle_connection(stream, state, worker_shutdown))
                            {
                                workers.push(handle);
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                    workers.retain(|h| !h.is_finished());
                }
                for worker in workers {
                    let _ = worker.join();
                }
            })?;

        Ok(Self {
            addr,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Return the bound `127.0.0.1:<port>` socket address.
    #[inline]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Gracefully stop the server and wait for all worker threads to exit.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if self.shutdown.swap(true, Ordering::AcqRel) {
            if let Some(handle) = self.accept_thread.take() {
                let _ = handle.join();
            }
            return;
        }
        // Wake up blocking listener.accept().
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for HttpBaselineServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    if_none_match: Option<String>,
    keep_alive: bool,
    body: Vec<u8>,
}

fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    shutdown: &AtomicBool,
) -> io::Result<Option<ParsedRequest>> {
    let mut chunk = [0u8; 4096];
    let (head_end, sep_len) = loop {
        if let Some(found) = find_header_end(buf) {
            break found;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "HTTP header exceeds maximum size",
            ));
        }
        if shutdown.load(Ordering::Acquire) {
            return Ok(None);
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "truncated HTTP request header",
                ));
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                if shutdown.load(Ordering::Acquire) {
                    return Ok(None);
                }
                continue;
            }
            Err(e) => return Err(e),
        }
    };

    let head_str = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "invalid UTF-8 in HTTP headers"))?;

    let mut lines = head_str.split('\n').map(|l| l.trim_end_matches('\r'));
    let req_line = lines
        .next()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "missing request line"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "missing HTTP method"))?
        .to_owned();
    let path = parts
        .next()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "missing HTTP path"))?
        .to_owned();
    let version = parts.next().unwrap_or("HTTP/1.1");

    let mut keep_alive = !version.eq_ignore_ascii_case("HTTP/1.0");
    let mut content_len = 0usize;
    let mut if_none_match: Option<String> = None;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse::<usize>().map_err(|_| {
                    io::Error::new(ErrorKind::InvalidData, "invalid Content-Length")
                })?;
                if content_len > MAX_BODY_BYTES {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "Content-Length exceeds limit",
                    ));
                }
            } else if key.eq_ignore_ascii_case("connection") {
                if val.eq_ignore_ascii_case("close") {
                    keep_alive = false;
                } else if val.eq_ignore_ascii_case("keep-alive") {
                    keep_alive = true;
                }
            } else if key.eq_ignore_ascii_case("if-none-match") {
                if_none_match = Some(val.to_owned());
            }
        }
    }

    let body_start = head_end + sep_len;
    let total_needed = body_start + content_len;
    while buf.len() < total_needed {
        if shutdown.load(Ordering::Acquire) {
            return Ok(None);
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "truncated HTTP request body",
                ))
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                if shutdown.load(Ordering::Acquire) {
                    return Ok(None);
                }
                continue;
            }
            Err(e) => return Err(e),
        }
    }

    let body = buf[body_start..total_needed].to_vec();
    buf.drain(..total_needed);

    Ok(Some(ParsedRequest {
        method,
        path,
        if_none_match,
        keep_alive,
        body,
    }))
}

fn handle_connection(
    mut stream: TcpStream,
    shared: Arc<SharedServerState>,
    shutdown: Arc<AtomicBool>,
) {
    let mut read_buf = Vec::with_capacity(8192);
    let mut hdr_buf = String::with_capacity(256);

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let req = match read_http_request(&mut stream, &mut read_buf, &shutdown) {
            Ok(Some(r)) => r,
            Ok(None) | Err(_) => break,
        };

        let conn_hdr = if req.keep_alive {
            "keep-alive"
        } else {
            "close"
        };

        hdr_buf.clear();
        let write_res = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/telemetry/summary") => {
                let not_modified = req
                    .if_none_match
                    .as_deref()
                    .is_some_and(|tag| etag_matches(tag, &shared.telemetry_etag_hex));
                if not_modified {
                    use std::fmt::Write as _;
                    let _ = write!(
                        hdr_buf,
                        "HTTP/1.1 304 Not Modified\r\n\
                         ETag: \"blake3:{}\"\r\n\
                         Cache-Control: no-cache\r\n\
                         Content-Length: 0\r\n\
                         Connection: {conn_hdr}\r\n\r\n",
                        shared.telemetry_etag_hex
                    );
                    write_all_retry(&mut stream, hdr_buf.as_bytes())
                } else {
                    use std::fmt::Write as _;
                    let _ = write!(
                        hdr_buf,
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/json\r\n\
                         Content-Length: {}\r\n\
                         ETag: \"blake3:{}\"\r\n\
                         Cache-Control: no-cache\r\n\
                         Connection: {conn_hdr}\r\n\r\n",
                        shared.telemetry_json.len(),
                        shared.telemetry_etag_hex
                    );
                    write_all_retry(&mut stream, hdr_buf.as_bytes())
                        .and_then(|()| write_all_retry(&mut stream, &shared.telemetry_json))
                }
            }
            ("GET", "/asset/4m.glb") => {
                let not_modified = req
                    .if_none_match
                    .as_deref()
                    .is_some_and(|tag| etag_matches(tag, &shared.asset_etag_hex));
                if not_modified {
                    use std::fmt::Write as _;
                    let _ = write!(
                        hdr_buf,
                        "HTTP/1.1 304 Not Modified\r\n\
                         ETag: \"blake3:{}\"\r\n\
                         Content-Length: 0\r\n\
                         Connection: {conn_hdr}\r\n\r\n",
                        shared.asset_etag_hex
                    );
                    write_all_retry(&mut stream, hdr_buf.as_bytes())
                } else {
                    use std::fmt::Write as _;
                    let _ = write!(
                        hdr_buf,
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/octet-stream\r\n\
                         Content-Length: {}\r\n\
                         ETag: \"blake3:{}\"\r\n\
                         Connection: {conn_hdr}\r\n\r\n",
                        shared.asset_4m.len(),
                        shared.asset_etag_hex
                    );
                    write_all_retry(&mut stream, hdr_buf.as_bytes())
                        .and_then(|()| write_all_retry(&mut stream, &shared.asset_4m))
                }
            }
            ("GET", "/state") => {
                let snapshot = shared
                    .state_json
                    .read()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let etag_hex = encode_hex(blake3::hash(&snapshot).as_bytes());
                use std::fmt::Write as _;
                let _ = write!(
                    hdr_buf,
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/json\r\n\
                     Content-Length: {}\r\n\
                     ETag: \"blake3:{etag_hex}\"\r\n\
                     Connection: {conn_hdr}\r\n\r\n",
                    snapshot.len()
                );
                write_all_retry(&mut stream, hdr_buf.as_bytes())
                    .and_then(|()| write_all_retry(&mut stream, &snapshot))
            }
            ("POST", "/state") => {
                if let Ok(mut guard) = shared.state_json.write() {
                    *guard = req.body.clone();
                }
                let etag_hex = encode_hex(blake3::hash(&req.body).as_bytes());
                use std::fmt::Write as _;
                let _ = write!(
                    hdr_buf,
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/json\r\n\
                     Content-Length: {}\r\n\
                     ETag: \"blake3:{etag_hex}\"\r\n\
                     Connection: {conn_hdr}\r\n\r\n",
                    req.body.len()
                );
                write_all_retry(&mut stream, hdr_buf.as_bytes())
                    .and_then(|()| write_all_retry(&mut stream, &req.body))
            }
            _ => {
                use std::fmt::Write as _;
                let _ = write!(
                    hdr_buf,
                    "HTTP/1.1 404 Not Found\r\n\
                     Content-Length: 0\r\n\
                     Connection: {conn_hdr}\r\n\r\n"
                );
                write_all_retry(&mut stream, hdr_buf.as_bytes())
            }
        };

        if write_res.is_err() || stream.flush().is_err() || !req.keep_alive {
            break;
        }
    }
}

/// Persistent HTTP/1.1 keep-alive client over `127.0.0.1` (`TCP_NODELAY`).
pub struct HttpKeepAliveClient {
    stream: TcpStream,
    host_header: String,
    read_buf: Vec<u8>,
    last_etag: Option<String>,
}

impl HttpKeepAliveClient {
    /// Connect to an [`HttpBaselineServer`] address with `TCP_NODELAY`.
    pub fn connect(addr: SocketAddr) -> io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        Ok(Self {
            stream,
            host_header: addr.to_string(),
            read_buf: Vec::with_capacity(64 * 1024),
            last_etag: None,
        })
    }

    /// Return the `ETag` header value from the most recent HTTP response, if any.
    #[allow(dead_code)]
    pub fn last_etag(&self) -> Option<&str> {
        self.last_etag.as_deref()
    }

    /// Send an HTTP/1.1 `GET` request (optionally with `If-None-Match`) and read `(status, body)`.
    pub fn get(&mut self, path: &str, if_none_match: Option<&str>) -> io::Result<(u16, Vec<u8>)> {
        let mut body = Vec::new();
        let status = self.get_into(path, if_none_match, &mut body)?;
        Ok((status, body))
    }

    /// Send an HTTP/1.1 `GET` request reusing `body_out`, returning the status code.
    pub fn get_into(
        &mut self,
        path: &str,
        if_none_match: Option<&str>,
        body_out: &mut Vec<u8>,
    ) -> io::Result<u16> {
        let req = format_http_get_with_etag(path, &self.host_header, if_none_match);
        self.execute(&req, body_out)
    }

    /// Send a conditional HTTP/1.1 `GET` with `If-None-Match` reusing `body_out`.
    #[allow(dead_code)]
    pub fn get_conditional_etag(
        &mut self,
        path: &str,
        etag_hex: &str,
        body_out: &mut Vec<u8>,
    ) -> io::Result<u16> {
        self.get_into(path, Some(etag_hex), body_out)
    }

    /// Send an HTTP/1.1 `POST` request with `body` and read `(status, response_body)`.
    pub fn post_state(&mut self, path: &str, body: &[u8]) -> io::Result<(u16, Vec<u8>)> {
        let req = format_http_post_request(path, &self.host_header, body);
        let mut resp_body = Vec::new();
        let status = self.execute(&req, &mut resp_body)?;
        Ok((status, resp_body))
    }

    fn execute(&mut self, req_bytes: &[u8], body_out: &mut Vec<u8>) -> io::Result<u16> {
        write_all_retry(&mut self.stream, req_bytes)?;
        self.stream.flush()?;

        let mut chunk = [0u8; 16 * 1024];
        let (head_end, sep_len) = loop {
            if let Some(found) = find_header_end(&self.read_buf) {
                break found;
            }
            if self.read_buf.len() > MAX_HEADER_BYTES {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "HTTP response header exceeds maximum size",
                ));
            }
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    return Err(io::Error::new(
                        ErrorKind::UnexpectedEof,
                        "unexpected EOF reading HTTP response headers",
                    ))
                }
                Ok(n) => self.read_buf.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        };

        let head_str = std::str::from_utf8(&self.read_buf[..head_end]).map_err(|_| {
            io::Error::new(ErrorKind::InvalidData, "invalid UTF-8 in response headers")
        })?;
        let mut lines = head_str.split('\n').map(|l| l.trim_end_matches('\r'));
        let status_line = lines
            .next()
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "missing status line"))?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "invalid HTTP status code"))?;

        let mut content_len = 0usize;
        let mut etag: Option<String> = None;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key.eq_ignore_ascii_case("content-length") {
                    content_len = val.parse::<usize>().map_err(|_| {
                        io::Error::new(ErrorKind::InvalidData, "invalid Content-Length")
                    })?;
                    if content_len > MAX_BODY_BYTES {
                        return Err(io::Error::new(
                            ErrorKind::InvalidData,
                            "response Content-Length exceeds limit",
                        ));
                    }
                } else if key.eq_ignore_ascii_case("etag") {
                    etag = Some(val.to_owned());
                }
            }
        }
        self.last_etag = etag;

        let body_start = head_end + sep_len;
        body_out.clear();
        if content_len == 0 {
            self.read_buf.drain(..body_start);
            return Ok(status);
        }

        let already = self.read_buf.len() - body_start;
        if already >= content_len {
            body_out.extend_from_slice(&self.read_buf[body_start..body_start + content_len]);
            self.read_buf.drain(..body_start + content_len);
        } else {
            body_out.extend_from_slice(&self.read_buf[body_start..]);
            self.read_buf.clear();
            let have = body_out.len();
            body_out.resize(content_len, 0);
            read_exact_retry(&mut self.stream, &mut body_out[have..])?;
        }

        Ok(status)
    }
}
