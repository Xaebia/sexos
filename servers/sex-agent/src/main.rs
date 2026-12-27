// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-agent` HTTP/1.1 daemon serving the Agent Gateway, Dograh Voice API,
//! Cron Pollers, Local GPU AI Dispatcher, Radicle Smart-HTTP Seed Node,
//! `drag-vmm` DeepFreeze Controller, and embedded zero-CDN dark-mode WebUI.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sex_agent::{json_escape, AgentEngine, HttpResponse};

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8096";
const MAX_REQUEST_LINE_BYTES: usize = 4 * 1024;
const MAX_TARGET_BYTES: usize = 2 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 256 * 1024;
const MAX_CONCURRENT_CONNS: usize = 64;
const IO_READ_TIMEOUT: Duration = Duration::from_secs(5);
const IO_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_READ_DEADLINE: Duration = Duration::from_secs(10);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Secret bearer token wrapper that redacts its contents in `Debug` output.
#[derive(Clone, PartialEq, Eq)]
struct AuthToken(String);

impl AuthToken {
    fn new(raw: String) -> Result<Self, String> {
        if raw.trim().is_empty() || raw.bytes().any(|b| b < 0x21 || b >= 0x7f) {
            return Err(String::from(
                "auth token must be non-empty printable ASCII without whitespace",
            ));
        }
        Ok(Self(raw))
    }

    fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl fmt::Debug for AuthToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AuthToken([REDACTED])")
    }
}

#[derive(Clone, Debug)]
struct ServerConfig {
    bind_addr: String,
    auth_token: Option<AuthToken>,
    allow_unauthenticated_remote: bool,
}

impl ServerConfig {
    fn from_env_and_args<I, F>(args: I, env_get: F) -> Result<Self, String>
    where
        I: IntoIterator<Item = OsString>,
        F: Fn(&str) -> Option<String>,
    {
        let mut bind_addr: Option<String> = None;
        let mut auth_token_raw: Option<String> = None;
        let mut allow_unauthenticated_remote = matches!(
            env_get("SEX_AGENT_ALLOW_UNAUTHENTICATED").as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        );

        let mut iter = args.into_iter().skip(1);
        while let Some(arg_os) = iter.next() {
            let arg = arg_os
                .to_str()
                .ok_or_else(|| String::from("CLI argument contains invalid UTF-8"))?;
            match arg {
                "--bind" | "-b" => {
                    let val = iter
                        .next()
                        .ok_or_else(|| String::from("--bind requires an address argument"))?;
                    let val_str = val
                        .to_str()
                        .ok_or_else(|| String::from("--bind value contains invalid UTF-8"))?;
                    bind_addr = Some(val_str.to_string());
                }
                "--auth-token" => {
                    let val = iter
                        .next()
                        .ok_or_else(|| String::from("--auth-token requires a token argument"))?;
                    let val_str = val
                        .to_str()
                        .ok_or_else(|| String::from("--auth-token contains invalid UTF-8"))?;
                    auth_token_raw = Some(val_str.to_string());
                }
                "--allow-unauthenticated-remote" => {
                    allow_unauthenticated_remote = true;
                }
                other => {
                    return Err(format!("unknown CLI flag: {}", other));
                }
            }
        }

        let bind_addr = bind_addr
            .or_else(|| env_get("SEX_AGENT_BIND"))
            .unwrap_or_else(|| String::from(DEFAULT_BIND_ADDR));

        let auth_token = match auth_token_raw.or_else(|| env_get("SEX_AGENT_AUTH_TOKEN")) {
            Some(raw) => Some(AuthToken::new(raw)?),
            None => None,
        };

        validate_bind_policy(
            &bind_addr,
            auth_token.as_ref(),
            allow_unauthenticated_remote,
        )?;

        Ok(Self {
            bind_addr,
            auth_token,
            allow_unauthenticated_remote,
        })
    }
}

fn is_loopback_bind(addr: &str) -> bool {
    if let Ok(sock) = addr.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    if let Some((host, port_str)) = addr.rsplit_once(':') {
        if port_str.parse::<u16>().is_err() {
            return false;
        }
        return host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]";
    }
    false
}

fn validate_bind_policy(
    bind_addr: &str,
    auth_token: Option<&AuthToken>,
    allow_unauthenticated_remote: bool,
) -> Result<(), String> {
    if bind_addr.trim().is_empty() {
        return Err(String::from("bind address must not be empty"));
    }
    if !is_loopback_bind(bind_addr) && auth_token.is_none() && !allow_unauthenticated_remote {
        return Err(format!(
            "refusing to bind unauthenticated sex-agent on non-loopback address '{}'; set SEX_AGENT_AUTH_TOKEN/--auth-token or --allow-unauthenticated-remote",
            bind_addr
        ));
    }
    Ok(())
}

/// Constant-time equality over the secret slice length.
fn constant_time_eq(candidate: &[u8], secret: &[u8]) -> bool {
    let mut diff = candidate.len() ^ secret.len();
    for (i, &sb) in secret.iter().enumerate() {
        let cb = candidate.get(i).copied().unwrap_or(0);
        diff |= usize::from(cb ^ sb);
    }
    std::hint::black_box(diff) == 0
}

/// RAII bounded connection limiter preventing thread-bomb DoS.
#[derive(Clone)]
struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
}

struct ConnPermit {
    active: Arc<AtomicUsize>,
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            max,
        }
    }

    fn try_acquire(&self) -> Option<ConnPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnPermit {
                        active: Arc::clone(&self.active),
                    })
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}

impl Drop for ConnPermit {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Poison-safe isolation wrapper around [`AgentEngine`].
struct EngineCell {
    inner: Mutex<AgentEngine>,
}

impl EngineCell {
    fn new(engine: AgentEngine) -> Self {
        Self {
            inner: Mutex::new(engine),
        }
    }

    fn handle_http(&self, method: &str, path: &str, body: &[u8], now_ms: u64) -> HttpResponse {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let g = poisoned.into_inner();
                self.inner.clear_poison();
                g
            }
        };
        match catch_unwind(AssertUnwindSafe(|| {
            guard.handle_http(method, path, body, now_ms)
        })) {
            Ok(resp) => resp,
            Err(_) => HttpResponse::error(500, "Internal Server Error", "internal engine error"),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ParseError {
    Closed,
    Timeout,
    BadRequest(&'static str),
    MethodNotAllowed(&'static str),
    PayloadTooLarge(&'static str),
    UriTooLong(&'static str),
    HeadersTooLarge(&'static str),
    NotImplemented(&'static str),
    VersionNotSupported,
}

impl ParseError {
    fn into_http_response(self) -> Option<HttpResponse> {
        match self {
            Self::Closed => None,
            Self::Timeout => Some(HttpResponse::error(
                408,
                "Request Timeout",
                "request read timed out",
            )),
            Self::BadRequest(msg) => Some(HttpResponse::error(400, "Bad Request", msg)),
            Self::MethodNotAllowed(msg) => {
                Some(HttpResponse::error(405, "Method Not Allowed", msg))
            }
            Self::PayloadTooLarge(msg) => Some(HttpResponse::error(413, "Payload Too Large", msg)),
            Self::UriTooLong(msg) => Some(HttpResponse::error(414, "URI Too Long", msg)),
            Self::HeadersTooLarge(msg) => Some(HttpResponse::error(
                431,
                "Request Header Fields Too Large",
                msg,
            )),
            Self::NotImplemented(msg) => Some(HttpResponse::error(501, "Not Implemented", msg)),
            Self::VersionNotSupported => Some(HttpResponse::error(
                505,
                "HTTP Version Not Supported",
                "supported versions are HTTP/1.0 and HTTP/1.1",
            )),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedHead {
    method: String,
    raw_path: String,
    content_length: usize,
    authorization: Option<String>,
    x_agent_token: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedRequest {
    method: String,
    raw_path: String,
    authorization: Option<String>,
    x_agent_token: Option<String>,
    body: Vec<u8>,
}

/// RFC 9110 §5.6.2 HTTP token character (`tchar`).
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Trims only RFC 9110 HTTP optional whitespace (SP / HTAB), never arbitrary Unicode whitespace.
fn trim_http_ows(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t')
}

fn has_invalid_header_value_bytes(s: &str) -> bool {
    s.bytes().any(|b| (b < 0x20 && b != b'\t') || b >= 0x7f)
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

fn validate_request_target(target: &str) -> Result<(), ParseError> {
    if target.is_empty() {
        return Err(ParseError::BadRequest("empty request target"));
    }
    if target.len() > MAX_TARGET_BYTES {
        return Err(ParseError::UriTooLong(
            "request target exceeds maximum length",
        ));
    }
    // Enforce origin-form only: rejects absolute-form SSRF (`http://...`), authority-form, and `*`.
    if !target.starts_with('/') {
        return Err(ParseError::BadRequest(
            "only origin-form request targets starting with '/' are allowed",
        ));
    }
    if target
        .bytes()
        .any(|b| b <= 0x20 || b >= 0x7f || b == b'#' || b == b'\\')
    {
        return Err(ParseError::BadRequest(
            "invalid character in request target",
        ));
    }
    if contains_ascii_ci(target, "%00") {
        return Err(ParseError::BadRequest(
            "null byte encoding in request target",
        ));
    }

    let path_part = match target.split_once('?') {
        Some((p, _)) => p,
        None => target,
    };
    if path_part.split('/').any(|seg| seg == "." || seg == "..") {
        return Err(ParseError::BadRequest("dot-segment traversal not allowed"));
    }
    if contains_ascii_ci(path_part, "%2e")
        || contains_ascii_ci(path_part, "%2f")
        || contains_ascii_ci(path_part, "%5c")
    {
        return Err(ParseError::BadRequest(
            "encoded dot or slash traversal not allowed in path",
        ));
    }
    Ok(())
}

fn validate_host_header(host: &str) -> Result<(), ParseError> {
    if host.is_empty()
        || host
            .bytes()
            .any(|b| b <= 0x20 || b >= 0x7f || b == b'/' || b == b'\\' || b == b'@')
    {
        return Err(ParseError::BadRequest("invalid Host header"));
    }
    Ok(())
}

fn parse_content_length_value(val: &str) -> Result<usize, ParseError> {
    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ParseError::BadRequest("invalid Content-Length header"));
    }
    let len = val
        .parse::<usize>()
        .map_err(|_| ParseError::PayloadTooLarge("Content-Length exceeds maximum body size"))?;
    if len > MAX_BODY_BYTES {
        return Err(ParseError::PayloadTooLarge(
            "Content-Length exceeds maximum body size",
        ));
    }
    Ok(len)
}

fn parse_http_head(head_bytes: &[u8]) -> Result<ParsedHead, ParseError> {
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| ParseError::BadRequest("non-UTF-8 HTTP head"))?;

    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP request line"))?;

    if request_line.len() > MAX_REQUEST_LINE_BYTES {
        return Err(ParseError::UriTooLong("HTTP request line exceeds limit"));
    }
    if request_line.bytes().any(|b| b < 0x20 || b >= 0x7f) {
        return Err(ParseError::BadRequest("control character in request line"));
    }

    let mut rl_parts = request_line.split(' ');
    let method = rl_parts
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP method"))?;
    let target = rl_parts
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP request target"))?;
    let version = rl_parts
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP version"))?;
    if rl_parts.next().is_some() {
        return Err(ParseError::BadRequest("malformed HTTP request line"));
    }

    if method.is_empty()
        || method.len() > 16
        || !method
            .bytes()
            .all(|b| is_http_tchar(b) && b.is_ascii_uppercase())
    {
        return Err(ParseError::BadRequest("invalid HTTP method"));
    }
    if method == "CONNECT" {
        return Err(ParseError::MethodNotAllowed("CONNECT is not supported"));
    }

    validate_request_target(target)?;

    let is_http_1_1 = match version {
        "HTTP/1.1" => true,
        "HTTP/1.0" => false,
        v if v.starts_with("HTTP/") => return Err(ParseError::VersionNotSupported),
        _ => return Err(ParseError::BadRequest("invalid HTTP version")),
    };

    let mut header_count = 0usize;
    let mut content_length: Option<usize> = None;
    let mut has_transfer_encoding = false;
    let mut has_host = false;
    let mut authorization: Option<String> = None;
    let mut x_agent_token: Option<String> = None;

    for line in lines {
        if line.is_empty() {
            return Err(ParseError::BadRequest("unexpected empty header line"));
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            return Err(ParseError::BadRequest("obsolete header folding rejected"));
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            return Err(ParseError::HeadersTooLarge("too many HTTP headers"));
        }

        let (raw_name, raw_val) = line
            .split_once(':')
            .ok_or(ParseError::BadRequest("malformed HTTP header line"))?;
        if raw_name.is_empty() || !raw_name.bytes().all(is_http_tchar) {
            return Err(ParseError::BadRequest("invalid HTTP header name"));
        }

        let val = trim_http_ows(raw_val);
        if has_invalid_header_value_bytes(val) {
            return Err(ParseError::BadRequest("invalid character in header value"));
        }

        if raw_name.eq_ignore_ascii_case("content-length") {
            let parsed = parse_content_length_value(val)?;
            if content_length.is_some() {
                return Err(ParseError::BadRequest(
                    "duplicate or conflicting Content-Length headers",
                ));
            }
            content_length = Some(parsed);
        } else if raw_name.eq_ignore_ascii_case("transfer-encoding") {
            has_transfer_encoding = true;
        } else if raw_name.eq_ignore_ascii_case("host") {
            if has_host {
                return Err(ParseError::BadRequest("duplicate Host header"));
            }
            validate_host_header(val)?;
            has_host = true;
        } else if raw_name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(ParseError::BadRequest("duplicate Authorization header"));
            }
            authorization = Some(val.to_string());
        } else if raw_name.eq_ignore_ascii_case("x-sex-agent-token") {
            if x_agent_token.is_some() {
                return Err(ParseError::BadRequest("duplicate X-Sex-Agent-Token header"));
            }
            x_agent_token = Some(val.to_string());
        }
    }

    if is_http_1_1 && !has_host {
        return Err(ParseError::BadRequest(
            "HTTP/1.1 request missing Host header",
        ));
    }

    if has_transfer_encoding {
        if content_length.is_some() {
            return Err(ParseError::BadRequest(
                "conflicting Transfer-Encoding and Content-Length headers",
            ));
        }
        return Err(ParseError::NotImplemented(
            "Transfer-Encoding is not supported",
        ));
    }

    Ok(ParsedHead {
        method: method.to_string(),
        raw_path: target.to_string(),
        content_length: content_length.unwrap_or(0),
        authorization,
        x_agent_token,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn read_http_request(stream: &mut TcpStream) -> Result<ParsedRequest, ParseError> {
    read_http_request_with_timeouts(
        stream,
        IO_READ_TIMEOUT,
        IO_WRITE_TIMEOUT,
        REQUEST_READ_DEADLINE,
    )
}

fn read_http_request_with_timeouts(
    stream: &mut TcpStream,
    read_timeout: Duration,
    write_timeout: Duration,
    read_deadline: Duration,
) -> Result<ParsedRequest, ParseError> {
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(write_timeout));
    let deadline = Instant::now() + read_deadline;

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    let header_pos = loop {
        let scan_limit = buf.len().min(MAX_HEADER_BYTES);
        if let Some(pos) = find_header_end(&buf[..scan_limit]) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(ParseError::HeadersTooLarge(
                "HTTP headers exceed maximum size",
            ));
        }
        if Instant::now() >= deadline {
            return Err(ParseError::Timeout);
        }

        match stream.read(&mut tmp) {
            Ok(0) => {
                return if buf.is_empty() {
                    Err(ParseError::Closed)
                } else {
                    Err(ParseError::BadRequest("truncated HTTP headers"))
                };
            }
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ParseError::Timeout);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(ParseError::Closed),
        }
    };

    let head = parse_http_head(&buf[..header_pos])?;
    let body_start = header_pos
        .checked_add(4)
        .ok_or(ParseError::BadRequest("header offset overflow"))?;
    let _total_end = body_start
        .checked_add(head.content_length)
        .ok_or(ParseError::PayloadTooLarge("request size overflow"))?;

    let mut body = buf[body_start..].to_vec();
    if body.len() > head.content_length {
        body.truncate(head.content_length);
    }

    while body.len() < head.content_length {
        if Instant::now() >= deadline {
            return Err(ParseError::Timeout);
        }
        let remaining = head.content_length - body.len();
        let to_read = remaining.min(tmp.len());
        match stream.read(&mut tmp[..to_read]) {
            Ok(0) => {
                return Err(ParseError::BadRequest(
                    "unexpected EOF while reading request body",
                ));
            }
            Ok(n) => body.extend_from_slice(&tmp[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ParseError::Timeout);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(ParseError::Closed),
        }
    }

    Ok(ParsedRequest {
        method: head.method,
        raw_path: head.raw_path,
        authorization: head.authorization,
        x_agent_token: head.x_agent_token,
        body,
    })
}

fn is_authorized(req: &ParsedRequest, expected: &AuthToken) -> bool {
    if let Some(auth_header) = req.authorization.as_deref() {
        let Some((scheme, creds)) = auth_header.split_once(' ') else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return false;
        }
        let token = trim_http_ows(creds);
        return constant_time_eq(token.as_bytes(), expected.as_bytes());
    }
    if let Some(x_token) = req.x_agent_token.as_deref() {
        return constant_time_eq(x_token.as_bytes(), expected.as_bytes());
    }
    false
}

fn is_safe_header_value(s: &str) -> bool {
    !s.bytes().any(|b| (b < 0x20 && b != b'\t') || b >= 0x7f)
}

fn write_http_response_with_headers(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    extra_headers: &[(&str, &str)],
) {
    let (status, reason, content_type, body): (u16, &str, &str, &[u8]) =
        if is_safe_header_value(resp.reason) && is_safe_header_value(resp.content_type) {
            (resp.status, resp.reason, resp.content_type, &resp.body)
        } else {
            (
                500,
                "Internal Server Error",
                "application/json; charset=utf-8",
                br#"{"error":"invalid response header"}"#,
            )
        };

    let mut header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nConnection: close\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    for &(k, v) in extra_headers {
        if !k.is_empty() && k.bytes().all(is_http_tchar) && is_safe_header_value(v) {
            header.push_str(k);
            header.push_str(": ");
            header.push_str(v);
            header.push_str("\r\n");
        }
    }
    header.push_str("\r\n");

    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) {
    write_http_response_with_headers(stream, resp, &[]);
}

fn reject_saturated_nonblocking(mut stream: TcpStream) {
    let _ = stream.set_nonblocking(true);
    let body = format!(
        "{{\"error\":\"{}\"}}",
        json_escape("server connection limit reached")
    );
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nRetry-After: 1\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_client(
    mut stream: TcpStream,
    engine: &EngineCell,
    auth_token: Option<&AuthToken>,
    _permit: ConnPermit,
) {
    let req = match read_http_request(&mut stream) {
        Ok(req) => req,
        Err(err) => {
            if let Some(resp) = err.into_http_response() {
                write_http_response(&mut stream, &resp);
            }
            return;
        }
    };

    if let Some(expected) = auth_token {
        if !is_authorized(&req, expected) {
            let resp = HttpResponse::error(401, "Unauthorized", "missing or invalid bearer token");
            write_http_response_with_headers(
                &mut stream,
                &resp,
                &[("WWW-Authenticate", "Bearer realm=\"sex-agent\"")],
            );
            return;
        }
    }

    let resp = engine.handle_http(&req.method, &req.raw_path, &req.body, now_ms());
    write_http_response(&mut stream, &resp);
}

fn serve_listener(
    listener: TcpListener,
    engine: Arc<EngineCell>,
    auth_token: Option<Arc<AuthToken>>,
    limiter: ConnLimiter,
) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let Some(permit) = limiter.try_acquire() else {
                    reject_saturated_nonblocking(stream);
                    continue;
                };
                let eng = Arc::clone(&engine);
                let tok = auth_token.clone();
                if let Err(e) = std::thread::Builder::new()
                    .name(String::from("sex-agent-conn"))
                    .spawn(move || handle_client(stream, &eng, tok.as_deref(), permit))
                {
                    eprintln!("sex-agent: worker spawn failed: {}", e);
                }
            }
            Err(e) => {
                eprintln!("sex-agent: accept error: {}", e);
            }
        }
    }
}

fn main() {
    let config = ServerConfig::from_env_and_args(std::env::args_os(), |k| std::env::var(k).ok())
        .unwrap_or_else(|e| {
            eprintln!("sex-agent: configuration error: {}", e);
            std::process::exit(2);
        });

    let engine = Arc::new(EngineCell::new(AgentEngine::bootstrap_default(now_ms())));
    let listener = TcpListener::bind(&config.bind_addr).unwrap_or_else(|e| {
        eprintln!("sex-agent: failed to bind {}: {}", config.bind_addr, e);
        std::process::exit(1);
    });

    eprintln!(
        "sex-agent (Engine 6 & 8) listening on http://{}/ (auth={}, max_conns={})",
        config.bind_addr,
        if config.auth_token.is_some() {
            "required"
        } else if config.allow_unauthenticated_remote && !is_loopback_bind(&config.bind_addr) {
            "remote-unauthenticated"
        } else {
            "loopback-only"
        },
        MAX_CONCURRENT_CONNS
    );

    let limiter = ConnLimiter::new(MAX_CONCURRENT_CONNS);
    let auth_token = config.auth_token.map(Arc::new);
    serve_listener(listener, engine, auth_token, limiter);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Barrier;
    use std::thread;

    fn send_raw_http(addr: SocketAddr, raw: &[u8]) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("set read timeout");
        stream.write_all(raw).expect("write request");
        let _ = stream.flush();
        let mut resp = Vec::new();
        let _ = stream.read_to_end(&mut resp);
        String::from_utf8_lossy(&resp).into_owned()
    }

    fn spawn_test_server(
        auth_token: Option<&str>,
        max_conns: usize,
    ) -> (SocketAddr, Arc<EngineCell>, ConnLimiter) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        let engine = Arc::new(EngineCell::new(AgentEngine::bootstrap_default(10_000)));
        let limiter = ConnLimiter::new(max_conns);
        let tok = auth_token.map(|t| Arc::new(AuthToken::new(t.to_string()).unwrap()));

        let eng_clone = Arc::clone(&engine);
        let lim_clone = limiter.clone();
        thread::spawn(move || serve_listener(listener, eng_clone, tok, lim_clone));
        (addr, engine, limiter)
    }

    #[test]
    fn content_length_usize_max_returns_413_without_panic() {
        let raw = format!(
            "POST /api/vmm/tick HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n",
            usize::MAX
        );
        let err = parse_http_head(raw.trim_end_matches("\r\n\r\n").as_bytes()).unwrap_err();
        assert_eq!(
            err,
            ParseError::PayloadTooLarge("Content-Length exceeds maximum body size")
        );

        let (addr, _, _) = spawn_test_server(None, 16);
        let resp = send_raw_http(addr, raw.as_bytes());
        assert!(
            resp.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "unexpected response: {}",
            resp
        );
    }

    #[test]
    fn content_length_overflow_digits_and_malformed_rejected() {
        let huge = b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9999999999999999999999999999999999\r\n";
        assert!(matches!(
            parse_http_head(huge),
            Err(ParseError::PayloadTooLarge(_))
        ));

        for bad in [
            "Content-Length: -1",
            "Content-Length: +5",
            "Content-Length: 5, 5",
            "Content-Length: abc",
            "Content-Length: ",
            "Content-Length : 5",
        ] {
            let head = format!("POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\n{}", bad);
            assert!(
                matches!(
                    parse_http_head(head.as_bytes()),
                    Err(ParseError::BadRequest(_))
                ),
                "expected 400 for '{}'",
                bad
            );
        }
    }

    #[test]
    fn duplicate_and_conflicting_content_length_rejected() {
        let (addr, _, _) = spawn_test_server(None, 16);

        let dup_same = b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}";
        let resp_same = send_raw_http(addr, dup_same);
        assert!(
            resp_same.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "unexpected response: {}",
            resp_same
        );

        let dup_diff = b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nContent-Length: 5\r\n\r\nhello";
        let resp_diff = send_raw_http(addr, dup_diff);
        assert!(
            resp_diff.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "unexpected response: {}",
            resp_diff
        );
    }

    #[test]
    fn transfer_encoding_smuggling_rejected() {
        let (addr, _, _) = spawn_test_server(None, 16);

        let te_only = b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let resp_te = send_raw_http(addr, te_only);
        assert!(
            resp_te.starts_with("HTTP/1.1 501 Not Implemented\r\n"),
            "unexpected response: {}",
            resp_te
        );

        let te_cl = b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let resp_te_cl = send_raw_http(addr, te_cl);
        assert!(
            resp_te_cl.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "unexpected response: {}",
            resp_te_cl
        );
    }

    #[test]
    fn oversized_headers_and_too_many_headers_rejected() {
        let (addr, _, _) = spawn_test_server(None, 16);

        let big_val = "A".repeat(MAX_HEADER_BYTES + 256);
        let big_req = format!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {}\r\n\r\n",
            big_val
        );
        let resp_big = send_raw_http(addr, big_req.as_bytes());
        assert!(
            resp_big.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"),
            "unexpected response: {}",
            resp_big
        );

        let mut many = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
        for i in 0..=MAX_HEADERS {
            many.push_str(&format!("X-H-{}: v\r\n", i));
        }
        many.push_str("\r\n");
        let resp_many = send_raw_http(addr, many.as_bytes());
        assert!(
            resp_many.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"),
            "unexpected response: {}",
            resp_many
        );
    }

    #[test]
    fn ssrf_path_traversal_crlf_and_obs_fold_rejected() {
        for bad_req in [
            "GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\nHost: localhost",
            "GET /api/../../etc/passwd HTTP/1.1\r\nHost: localhost",
            "GET /api/%2e%2e/vmm/vms HTTP/1.1\r\nHost: localhost",
            "GET /api/vmm\\vms HTTP/1.1\r\nHost: localhost",
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Fold: a\r\n b",
            "GET /health HTTP/1.1\nHost: localhost",
            "GET /health HTTP/1.1",
            "CONNECT evil.example:443 HTTP/1.1\r\nHost: evil.example:443",
        ] {
            assert!(
                parse_http_head(bad_req.as_bytes()).is_err(),
                "expected parse rejection for {:?}",
                bad_req
            );
        }
    }

    #[test]
    fn conn_limiter_bounds_concurrency_and_returns_503() {
        let limiter = ConnLimiter::new(2);
        let p1 = limiter.try_acquire().expect("slot 1");
        let p2 = limiter.try_acquire().expect("slot 2");
        assert!(limiter.try_acquire().is_none(), "must saturate at 2");
        assert_eq!(limiter.active_count(), 2);
        drop(p1);
        assert_eq!(limiter.active_count(), 1);
        let _p3 = limiter.try_acquire().expect("slot freed via RAII");
        drop(p2);

        // Live server saturation test with max_conns = 1
        let (addr, _, _) = spawn_test_server(None, 1);
        // Hold the single slot open with a silent connection (no headers sent yet).
        let holder = TcpStream::connect(addr).expect("connect holder");
        // Wait briefly until server accepts the holder connection.
        thread::sleep(Duration::from_millis(50));

        let resp = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(
            resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "expected 503 when saturated, got: {}",
            resp
        );
        drop(holder);
    }

    #[test]
    fn mutex_poison_recovers_cleanly_without_permanent_500() {
        let cell = Arc::new(EngineCell::new(AgentEngine::bootstrap_default(10_000)));
        let cell_for_panic = Arc::clone(&cell);

        let join = thread::spawn(move || {
            let _guard = cell_for_panic.inner.lock().unwrap();
            panic!("simulated panic while holding AgentEngine lock");
        });
        assert!(join.join().is_err());
        assert!(
            cell.inner.is_poisoned(),
            "mutex should be poisoned before recovery"
        );

        let resp = cell.handle_http("GET", "/health", b"", 10_001);
        assert_eq!(resp.status, 200);
        assert!(String::from_utf8_lossy(&resp.body).contains("\"status\":\"ok\""));
        assert!(
            !cell.inner.is_poisoned(),
            "poison must be cleared after recovery"
        );

        let status = cell.handle_http("GET", "/api/status", b"", 10_002);
        assert_eq!(status.status, 200);
    }

    #[test]
    fn normal_api_and_webui_and_git_routes_succeed() {
        let (addr, _, _) = spawn_test_server(None, 16);

        let root = send_raw_http(addr, b"GET / HTTP/1.1\r\nHost: 127.0.0.1:8096\r\n\r\n");
        assert!(root.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(root.contains("X-Content-Type-Options: nosniff\r\n"));
        assert!(root.contains("drag-vmm DeepFreeze"));

        let health = send_raw_http(
            addr,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1:8096\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(health.contains("\"status\":\"ok\""));

        let wake = send_raw_http(
            addr,
            b"POST /api/vmm/vm-xmeta/wake HTTP/1.1\r\nHost: 127.0.0.1:8096\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(wake.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(wake.contains("vm-xmeta"));

        let git_refs = send_raw_http(
            addr,
            b"GET /git/sexos/info/refs?service=git-upload-pack HTTP/1.1\r\nHost: 127.0.0.1:8096\r\n\r\n",
        );
        assert!(git_refs.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(git_refs.contains("application/x-git-upload-pack-advertisement"));
    }

    #[test]
    fn auth_token_enforced_with_constant_time_check_and_redacted_debug() {
        let tok = AuthToken::new(String::from("super-secret-token-123")).unwrap();
        assert_eq!(format!("{:?}", tok), "AuthToken([REDACTED])");
        assert!(constant_time_eq(b"super-secret-token-123", tok.as_bytes()));
        assert!(!constant_time_eq(b"super-secret-token-124", tok.as_bytes()));
        assert!(!constant_time_eq(b"short", tok.as_bytes()));

        let (addr, _, _) = spawn_test_server(Some("super-secret-token-123"), 16);

        let unauth = send_raw_http(addr, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert!(unauth.contains("WWW-Authenticate: Bearer realm=\"sex-agent\"\r\n"));

        let wrong = send_raw_http(
            addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-token\r\n\r\n",
        );
        assert!(wrong.starts_with("HTTP/1.1 401 Unauthorized\r\n"));

        let ok = send_raw_http(
            addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer super-secret-token-123\r\n\r\n",
        );
        assert!(ok.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ok.contains("\"status\":\"ok\""));
    }

    #[test]
    fn bind_policy_defaults_loopback_and_blocks_unauthenticated_remote() {
        let empty_env: HashMap<&str, &str> = HashMap::new();
        let cfg = ServerConfig::from_env_and_args([OsString::from("sex-agent")], |k| {
            empty_env.get(k).map(|v| (*v).to_string())
        })
        .expect("default loopback config");
        assert_eq!(cfg.bind_addr, "127.0.0.1:8096");
        assert!(cfg.auth_token.is_none());

        let remote_err = ServerConfig::from_env_and_args(
            [
                OsString::from("sex-agent"),
                OsString::from("--bind"),
                OsString::from("0.0.0.0:8096"),
            ],
            |k| empty_env.get(k).map(|v| (*v).to_string()),
        );
        assert!(remote_err.is_err());

        let remote_ok = ServerConfig::from_env_and_args(
            [
                OsString::from("sex-agent"),
                OsString::from("--bind"),
                OsString::from("0.0.0.0:8096"),
                OsString::from("--auth-token"),
                OsString::from("tok-abc"),
            ],
            |k| empty_env.get(k).map(|v| (*v).to_string()),
        );
        assert!(remote_ok.is_ok());
    }

    #[test]
    fn crlf_response_injection_prevented() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        thread::spawn(move || {
            b2.wait();
            let (mut stream, _) = listener.accept().unwrap();
            let evil_resp = HttpResponse {
                status: 200,
                reason: "OK\r\nSet-Cookie: pwned=1",
                content_type: "text/plain\r\nX-Injected: yes",
                body: b"hi".to_vec(),
            };
            write_http_response(&mut stream, &evil_resp);
        });
        barrier.wait();
        let resp = send_raw_http(addr, b"");
        assert!(resp.starts_with("HTTP/1.1 500 Internal Server Error\r\n"));
        assert!(!resp.contains("Set-Cookie: pwned=1"));
        assert!(!resp.contains("X-Injected: yes"));
    }

    #[test]
    fn truncated_body_missing_host_and_http_versions_handled() {
        let (addr, _, _) = spawn_test_server(None, 16);

        // Truncated body (closes after 3 of 10 bytes) -> 400 Bad Request
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s.write_all(
            b"POST /api/vmm/tick HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\nabc",
        )
        .unwrap();
        s.shutdown(std::net::Shutdown::Write).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for truncated body, got: {}",
            resp_str
        );

        // HTTP/1.1 without Host -> 400; HTTP/1.0 without Host -> 200; HTTP/2.0 -> 505
        let no_host_11 = send_raw_http(addr, b"GET /health HTTP/1.1\r\n\r\n");
        assert!(no_host_11.starts_with("HTTP/1.1 400 Bad Request\r\n"));

        let no_host_10 = send_raw_http(addr, b"GET /health HTTP/1.0\r\n\r\n");
        assert!(no_host_10.starts_with("HTTP/1.1 200 OK\r\n"));

        let http2 = send_raw_http(addr, b"GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n");
        assert!(http2.starts_with("HTTP/1.1 505 HTTP Version Not Supported\r\n"));
    }

    #[test]
    fn slowloris_read_timeout_returns_408() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let err = read_http_request_with_timeouts(
                &mut stream,
                Duration::from_millis(40),
                Duration::from_millis(200),
                Duration::from_millis(80),
            )
            .unwrap_err();
            assert_eq!(err, ParseError::Timeout);
            if let Some(resp) = err.into_http_response() {
                write_http_response(&mut stream, &resp);
            }
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
        let mut resp = Vec::new();
        let _ = client.read_to_end(&mut resp);
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 408 Request Timeout\r\n"),
            "expected 408, got: {}",
            resp_str
        );
        handle.join().unwrap();
    }
}
