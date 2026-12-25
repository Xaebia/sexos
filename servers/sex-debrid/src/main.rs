// SPDX-License-Identifier: GPL-3.0-only
//! `sex-debrid`: Ultra-light pure-Rust local Debrid HTTP daemon.
//!
//! Serves:
//! - Real-Debrid v1.0 REST API (`/rest/1.0/*`) for RoxxyHub, Torrentio, Comet, MediaFusion
//! - TorBox v1 & AllDebrid v4 compatibility shims (`/v1/api/torrents/*`, `/v4/*`)
//! - Stremio v3 Addon endpoints (`/stremio/{token}/manifest.json`, `/stremio/{token}/stream/...`)
//! - Direct HTTP `206 Partial Content` byte-range streaming (`/stream/{token}/{filename}`)
//! - Embedded zero-CDN frosted-glass dark-mode WebUI (`/`)

#![forbid(unsafe_code)]

use std::env::VarError;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sex_debrid::aggregator::{FetchTask, TorznabIndexer, UpstreamAddon};
use sex_debrid::guard::VpnTunnelState;
use sex_debrid::http::{
    parse_urlencoded_pairs, percent_decode, HttpMethod, HttpRequest, HttpResponse,
};
use sex_debrid::{DebridConfig, DebridEngine};

const DEFAULT_BIND: &str = "127.0.0.1:8099";
const ENV_BIND: &str = "SEX_DEBRID_BIND";
const ENV_API_KEY: &str = "SEX_DEBRID_API_KEY";
const ENV_ALLOW_PRIVATE_UPSTREAM: &str = "SEX_DEBRID_ALLOW_PRIVATE_UPSTREAM";

const API_KEY_RANDOM_BYTES: usize = 32;
const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_COUNT: usize = 64;
const MAX_TOTAL_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(10);
const WRITE_TIMEOUT: Duration = Duration::from_secs(15);
const SATURATED_WRITE_TIMEOUT: Duration = Duration::from_millis(500);

const OUTBOUND_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const OUTBOUND_IO_TIMEOUT: Duration = Duration::from_secs(5);
const OUTBOUND_TOTAL_DEADLINE: Duration = Duration::from_secs(8);
const MAX_OUTBOUND_HEADER_BYTES: usize = 64 * 1024;
const MAX_OUTBOUND_BODY_BYTES: usize = 4 * 1024 * 1024;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
const O_NOFOLLOW_FLAG: i32 = 0x0100;

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const O_NOFOLLOW_FLAG: i32 = 0x8000;

#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))
))]
const O_NOFOLLOW_FLAG: i32 = 0x20000;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos"
))]
const O_OPEN_FLAGS: i32 = O_NOFOLLOW_FLAG | 0x0004; // O_NOFOLLOW | O_NONBLOCK

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const O_OPEN_FLAGS: i32 = O_NOFOLLOW_FLAG | 0x0800; // O_NOFOLLOW | O_NONBLOCK

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos"
    )),
    not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))
))]
const O_OPEN_FLAGS: i32 = O_NOFOLLOW_FLAG;

#[derive(Clone, Copy, Debug)]
struct RequestLimits {
    max_request_line: usize,
    max_header_line: usize,
    max_header_count: usize,
    max_total_headers: usize,
    max_body_bytes: usize,
    read_timeout: Duration,
    write_timeout: Duration,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_request_line: MAX_REQUEST_LINE_BYTES,
            max_header_line: MAX_HEADER_LINE_BYTES,
            max_header_count: MAX_HEADER_COUNT,
            max_total_headers: MAX_TOTAL_HEADER_BYTES,
            max_body_bytes: MAX_BODY_BYTES,
            read_timeout: READ_TIMEOUT,
            write_timeout: WRITE_TIMEOUT,
        }
    }
}

#[derive(Clone)]
struct ServerContext {
    engine: Arc<Mutex<DebridEngine>>,
    cache_dir: PathBuf,
    api_key: Arc<str>,
    allow_private_upstream: bool,
    limits: RequestLimits,
}

struct ConnLimiter {
    active: AtomicUsize,
    max: usize,
}

struct ConnPermit {
    limiter: Arc<ConnLimiter>,
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: AtomicUsize::new(0),
            max,
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnPermit> {
        let mut cur = self.active.load(Ordering::Relaxed);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(ConnPermit {
                        limiter: Arc::clone(self),
                    });
                }
                Err(next) => cur = next,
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
        self.limiter.active.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliArgs {
    bind: String,
    cache_dir: PathBuf,
    api_key: Option<String>,
    public_url: String,
    vpn_strict: bool,
    vpn_up: bool,
    quota_gib: u64,
    library_dir: String,
    allow_private_upstream: bool,
    upstream_addons: Vec<UpstreamAddon>,
    torznab_indexers: Vec<TorznabIndexer>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            bind: String::from(DEFAULT_BIND),
            cache_dir: PathBuf::from("/srv/debrid"),
            api_key: None,
            public_url: format!("http://{}", DEFAULT_BIND),
            vpn_strict: false,
            vpn_up: false,
            quota_gib: 50,
            library_dir: String::from("/srv/media"),
            allow_private_upstream: false,
            upstream_addons: Vec::new(),
            torznab_indexers: Vec::new(),
        }
    }
}

fn contains_ctl_or_crlf(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn contains_ctl_or_ws(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b == 0x7f)
}

fn is_http_token_byte(b: u8) -> bool {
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

fn is_http_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_http_token_byte)
}

fn validate_api_key(raw: &str) -> Result<String, String> {
    if raw.trim().is_empty() {
        return Err(String::from("API key must not be empty or whitespace"));
    }
    if contains_ctl_or_ws(raw) {
        return Err(String::from(
            "API key must not contain whitespace or control characters",
        ));
    }
    Ok(raw.to_string())
}

fn validate_bind_addr(raw: &str) -> Result<(String, SocketAddr), String> {
    if raw.trim().is_empty() || contains_ctl_or_ws(raw) {
        return Err(String::from("invalid --bind address"));
    }
    let addr = raw
        .parse::<SocketAddr>()
        .map_err(|_| format!("invalid --bind socket address '{}'", raw))?;
    Ok((raw.to_string(), addr))
}

fn generate_api_key_from_path(path: &Path) -> Result<String, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open CSPRNG source {}: {}", path.display(), e))?;
    let mut bytes = [0u8; API_KEY_RANDOM_BYTES];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("failed to read CSPRNG entropy from {}: {}", path.display(), e))?;
    let mut hex = String::with_capacity(API_KEY_RANDOM_BYTES * 2);
    const LUT: &[u8; 16] = b"0123456789abcdef";
    for b in bytes {
        hex.push(LUT[(b >> 4) as usize] as char);
        hex.push(LUT[(b & 0x0f) as usize] as char);
    }
    Ok(hex)
}

fn parse_env_bool(name: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" | "" => Ok(false),
        other => Err(format!("invalid {} value '{}': expected 0/1/true/false", name, other)),
    }
}

fn resolve_runtime_config(
    args: &mut CliArgs,
    bind_flag_set: bool,
    env_bind: Option<Result<String, VarError>>,
    env_api_key: Option<Result<String, VarError>>,
    env_allow_private: Option<Result<String, VarError>>,
    csprng_path: &Path,
) -> Result<(String, SocketAddr, bool), String> {
    if !bind_flag_set {
        if let Some(res) = env_bind {
            let val = res.map_err(|_| format!("{} must be valid UTF-8", ENV_BIND))?;
            let (bind_str, _) = validate_bind_addr(&val)?;
            args.bind = bind_str;
        }
    }
    let (_, bind_addr) = validate_bind_addr(&args.bind)?;

    if !args.allow_private_upstream {
        if let Some(res) = env_allow_private {
            let val =
                res.map_err(|_| format!("{} must be valid UTF-8", ENV_ALLOW_PRIVATE_UPSTREAM))?;
            args.allow_private_upstream = parse_env_bool(ENV_ALLOW_PRIVATE_UPSTREAM, &val)?;
        }
    }

    let (api_key, generated) = match &args.api_key {
        Some(k) => (validate_api_key(k)?, false),
        None => match env_api_key {
            Some(Ok(v)) => (validate_api_key(&v)?, false),
            Some(Err(VarError::NotUnicode(_))) => {
                return Err(format!("{} must be valid UTF-8", ENV_API_KEY));
            }
            Some(Err(VarError::NotPresent)) | None => {
                (generate_api_key_from_path(csprng_path)?, true)
            }
        },
    };
    args.api_key = Some(api_key.clone());
    Ok((api_key, bind_addr, generated))
}

fn parse_addon_spec(spec: &str) -> Result<UpstreamAddon, String> {
    if contains_ctl_or_crlf(spec) {
        return Err(String::from("--upstream-addon must not contain control characters"));
    }
    if let Some((name, url)) = spec.split_once('=') {
        let trimmed_url = url.trim();
        if trimmed_url.starts_with("http://") || trimmed_url.starts_with("https://") {
            return Ok(UpstreamAddon::new(name.trim(), trimmed_url));
        }
    }
    let trimmed = spec.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let host = trimmed
            .split("://")
            .nth(1)
            .unwrap_or("addon")
            .split('/')
            .next()
            .unwrap_or("addon");
        return Ok(UpstreamAddon::new(host, trimmed));
    }
    Err(format!(
        "invalid --upstream-addon '{}': expected name=http(s)://url or http(s)://url",
        spec
    ))
}

fn parse_torznab_spec(spec: &str) -> Result<TorznabIndexer, String> {
    if contains_ctl_or_crlf(spec) {
        return Err(String::from("--torznab must not contain control characters"));
    }
    let (name, rest) = spec
        .split_once('=')
        .ok_or_else(|| format!("invalid --torznab '{}': expected name=url|apikey", spec))?;
    let (url, key) = rest.split_once('|').unwrap_or((rest, ""));
    let trimmed_url = url.trim();
    if !(trimmed_url.starts_with("http://") || trimmed_url.starts_with("https://")) {
        return Err(format!("invalid --torznab url '{}'", url));
    }
    Ok(TorznabIndexer::new(name.trim(), trimmed_url, key.trim()))
}

fn parse_args_tracked<I: IntoIterator<Item = String>>(iter: I) -> Result<(CliArgs, bool), String> {
    let mut args = CliArgs::default();
    let mut bind_flag_set = false;
    let mut it = iter.into_iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--bind" => {
                let raw = it.next().ok_or("--bind requires a value")?;
                let (validated, _) = validate_bind_addr(&raw)?;
                args.bind = validated;
                bind_flag_set = true;
            }
            "--cache-dir" => {
                let raw = it.next().ok_or("--cache-dir requires a value")?;
                if raw.is_empty() || raw.contains('\0') {
                    return Err(String::from("invalid --cache-dir value"));
                }
                args.cache_dir = PathBuf::from(raw);
            }
            "--api-key" => {
                let raw = it.next().ok_or("--api-key requires a value")?;
                args.api_key = Some(validate_api_key(&raw)?);
            }
            "--public-url" => {
                let raw = it.next().ok_or("--public-url requires a value")?;
                if raw.trim().is_empty() || contains_ctl_or_ws(&raw) {
                    return Err(String::from("invalid --public-url value"));
                }
                args.public_url = raw;
            }
            "--library-dir" => {
                let raw = it.next().ok_or("--library-dir requires a value")?;
                if raw.is_empty() || contains_ctl_or_crlf(&raw) {
                    return Err(String::from("invalid --library-dir value"));
                }
                args.library_dir = raw;
            }
            "--quota-gib" => {
                let raw = it.next().ok_or("--quota-gib requires a value")?;
                args.quota_gib = raw.parse().map_err(|_| "invalid --quota-gib value")?;
            }
            "--vpn-strict" => {
                args.vpn_strict = true;
            }
            "--vpn-up" => {
                args.vpn_up = true;
            }
            "--allow-private-upstream" => {
                args.allow_private_upstream = true;
            }
            "--upstream-addon" => {
                let spec = it.next().ok_or("--upstream-addon requires a value")?;
                args.upstream_addons.push(parse_addon_spec(&spec)?);
            }
            "--torznab" => {
                let spec = it.next().ok_or("--torznab requires a value")?;
                args.torznab_indexers.push(parse_torznab_spec(&spec)?);
            }
            "--help" | "-h" => {
                return Err(String::from(
                    "Usage: sex-debrid [--bind 127.0.0.1:8099] [--cache-dir /srv/debrid] [--api-key <token>] [--public-url http://127.0.0.1:8099] [--vpn-strict] [--vpn-up] [--allow-private-upstream] [--quota-gib 50] [--library-dir /srv/media] [--upstream-addon name=https://...] [--torznab name=http://.../api|apikey]\nEnv: SEX_DEBRID_BIND, SEX_DEBRID_API_KEY, SEX_DEBRID_ALLOW_PRIVATE_UPSTREAM",
                ));
            }
            other => return Err(format!("unknown argument: {}", other)),
        }
    }
    Ok((args, bind_flag_set))
}

#[cfg(test)]
fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    parse_args_tracked(iter).map(|(args, _)| args)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn build_engine(args: &CliArgs, api_key: &str) -> DebridEngine {
    let cfg = DebridConfig {
        public_url: args.public_url.clone(),
        cache_quota_bytes: args.quota_gib.saturating_mul(1024 * 1024 * 1024),
        library_root: args.library_dir.clone(),
        vpn_strict: args.vpn_strict,
        default_api_key: api_key.to_string(),
        username: String::from("sexos_local"),
        email: String::from("debrid@sexos.local"),
    };
    let mut engine = DebridEngine::new(cfg);
    if args.vpn_up {
        engine.vpn.set_state(VpnTunnelState::Up {
            interface: String::from("wg0"),
            exit_ip: String::from("10.64.0.1"),
        });
    }
    for addon in &args.upstream_addons {
        engine.add_upstream_addon(addon.clone());
    }
    for idx in &args.torznab_indexers {
        engine.add_torznab_indexer(idx.clone());
    }
    engine
}

/// Constant-time byte slice comparison without early returns on byte or length mismatch.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = 0u8;
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= std::hint::black_box(x ^ y);
    }
    let len_diff = std::hint::black_box(a.len() ^ b.len());
    std::hint::black_box(diff) == 0 && len_diff == 0
}

fn verify_secret(expected: &str, candidate: &str) -> bool {
    if expected.is_empty() || candidate.is_empty() {
        return false;
    }
    ct_eq(expected.as_bytes(), candidate.as_bytes())
}

fn extract_bearer(header_val: &str) -> Option<&str> {
    let trimmed = header_val.trim();
    if trimmed.len() > 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
        let tok = trimmed[7..].trim();
        if !tok.is_empty() && !contains_ctl_or_ws(tok) {
            return Some(tok);
        }
    }
    None
}

fn authenticate_request_ct(req: &HttpRequest, expected_api_key: &str) -> bool {
    let auth_hdr = req.header("authorization");
    let api_key_hdr = req.header("x-api-key");
    if auth_hdr.is_some() || api_key_hdr.is_some() {
        let auth_ok = match auth_hdr {
            Some(auth) => {
                extract_bearer(auth).is_some_and(|tok| verify_secret(expected_api_key, tok))
            }
            None => true,
        };
        let key_ok = match api_key_hdr {
            Some(key) => verify_secret(expected_api_key, key.trim()),
            None => true,
        };
        // Evaluate both unconditionally so valid Bearer cannot mask an invalid X-API-Key.
        return auth_ok & key_ok;
    }
    let mut matched_param: Option<String> = None;
    for (k, v) in parse_urlencoded_pairs(&req.query) {
        if matches!(k.as_str(), "auth_token" | "apikey" | "token") {
            if matched_param.is_some() {
                return false; // reject duplicate auth query params
            }
            matched_param = Some(v);
        }
    }
    match matched_param {
        Some(v) => verify_secret(expected_api_key, v.trim()),
        None => false,
    }
}

fn lock_engine(engine: &Mutex<DebridEngine>) -> Result<MutexGuard<'_, DebridEngine>, ()> {
    engine.lock().map_err(|_| ())
}

fn write_http_error(stream: &mut TcpStream, status: u16, reason: &str, code: &str) {
    let body = format!("{{\"error\":\"{}\",\"error_code\":{}}}", code, status);
    let extra = if status == 401 {
        "WWW-Authenticate: Bearer realm=\"sex-debrid\"\r\n"
    } else {
        ""
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        extra,
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
}

enum HttpReadError {
    Eof,
    Status(u16, &'static str, &'static str),
}

struct DeadlineReader<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
    buf: [u8; 8192],
    pos: usize,
    len: usize,
}

impl<'a> DeadlineReader<'a> {
    fn new(stream: &'a TcpStream, deadline: Instant) -> Self {
        Self {
            stream,
            deadline,
            buf: [0u8; 8192],
            pos: 0,
            len: 0,
        }
    }

    fn remaining(&self) -> Result<Duration, HttpReadError> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(HttpReadError::Status(408, "Request Timeout", "read_timeout"))
    }

    fn fill(&mut self) -> Result<usize, HttpReadError> {
        let mut s = self.stream;
        loop {
            let rem = self.remaining()?;
            let _ = self.stream.set_read_timeout(Some(rem));
            match s.read(&mut self.buf) {
                Ok(n) => {
                    self.pos = 0;
                    self.len = n;
                    return Ok(n);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Err(HttpReadError::Status(408, "Request Timeout", "read_timeout"));
                }
                Err(_) => {
                    return Err(HttpReadError::Status(400, "Bad Request", "read_error"));
                }
            }
        }
    }

    /// Reads a single strict CRLF-terminated line (without trailing `\r\n`).
    /// Returns `Ok(None)` only on clean EOF with zero bytes read for this line.
    fn read_line_crlf(
        &mut self,
        max_len: usize,
        total_left: &mut usize,
    ) -> Result<Option<Vec<u8>>, HttpReadError> {
        let mut out = Vec::new();
        loop {
            if self.pos >= self.len {
                if self.fill()? == 0 {
                    if out.is_empty() {
                        return Ok(None);
                    }
                    return Err(HttpReadError::Status(400, "Bad Request", "truncated_line"));
                }
            }
            let b = self.buf[self.pos];
            self.pos += 1;

            if *total_left == 0 {
                return Err(HttpReadError::Status(
                    431,
                    "Request Header Fields Too Large",
                    "headers_too_large",
                ));
            }
            *total_left -= 1;

            if b == b'\n' {
                match out.last().copied() {
                    Some(b'\r') => {
                        out.pop();
                        return Ok(Some(out));
                    }
                    _ => {
                        return Err(HttpReadError::Status(400, "Bad Request", "bare_lf"));
                    }
                }
            }
            if out.len() >= max_len {
                return Err(HttpReadError::Status(
                    431,
                    "Request Header Fields Too Large",
                    "header_line_too_large",
                ));
            }
            out.push(b);
        }
    }

    fn read_exact_bounded(&mut self, len: usize, max_bytes: usize) -> Result<Vec<u8>, HttpReadError> {
        if len > max_bytes {
            return Err(HttpReadError::Status(
                413,
                "Payload Too Large",
                "payload_too_large",
            ));
        }
        let mut body = Vec::with_capacity(len.min(64 * 1024));
        while body.len() < len {
            if self.pos >= self.len {
                if self.fill()? == 0 {
                    return Err(HttpReadError::Status(400, "Bad Request", "truncated_body"));
                }
            }
            let avail = self.len - self.pos;
            let need = len - body.len();
            let take = avail.min(need);
            body.extend_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
        }
        Ok(body)
    }
}

struct ParsedHead {
    req: HttpRequest,
    content_length: usize,
}

fn is_valid_host_header(val: &str) -> bool {
    if val.is_empty() || contains_ctl_or_ws(val) {
        return false;
    }
    if val.contains('/') || val.contains('\\') || val.contains('?') || val.contains('#') || val.contains('@') {
        return false;
    }
    true
}

fn parse_content_length_strict(val: &str, max_body: usize) -> Result<usize, HttpReadError> {
    if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
        return Err(HttpReadError::Status(
            400,
            "Bad Request",
            "invalid_content_length",
        ));
    }
    let parsed = val.parse::<u64>().map_err(|_| {
        HttpReadError::Status(413, "Payload Too Large", "payload_too_large")
    })?;
    if parsed > max_body as u64 {
        return Err(HttpReadError::Status(
            413,
            "Payload Too Large",
            "payload_too_large",
        ));
    }
    Ok(parsed as usize)
}

fn read_http_head(
    reader: &mut DeadlineReader<'_>,
    limits: &RequestLimits,
) -> Result<ParsedHead, HttpReadError> {
    let mut total_left = limits.max_total_headers;
    let Some(req_line_bytes) = reader.read_line_crlf(limits.max_request_line, &mut total_left)?
    else {
        return Err(HttpReadError::Eof);
    };
    if req_line_bytes.is_empty() {
        return Err(HttpReadError::Status(
            400,
            "Bad Request",
            "empty_request_line",
        ));
    }
    if req_line_bytes.iter().any(|&b| b < 0x20 || b == 0x7f) {
        return Err(HttpReadError::Status(
            400,
            "Bad Request",
            "control_in_request_line",
        ));
    }
    let req_line = std::str::from_utf8(&req_line_bytes)
        .map_err(|_| HttpReadError::Status(400, "Bad Request", "invalid_request_line_utf8"))?;

    let mut parts = req_line.split(' ');
    let Some(method_s) = parts.next() else {
        return Err(HttpReadError::Status(400, "Bad Request", "invalid_request_line"));
    };
    let Some(target_s) = parts.next() else {
        return Err(HttpReadError::Status(400, "Bad Request", "invalid_request_line"));
    };
    let Some(version_s) = parts.next() else {
        return Err(HttpReadError::Status(400, "Bad Request", "missing_http_version"));
    };
    if parts.next().is_some() {
        return Err(HttpReadError::Status(400, "Bad Request", "invalid_request_line"));
    }
    if !is_http_token(method_s) {
        return Err(HttpReadError::Status(400, "Bad Request", "invalid_method"));
    }
    if !target_s.starts_with('/') || target_s.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
        return Err(HttpReadError::Status(400, "Bad Request", "invalid_target"));
    }
    if version_s != "HTTP/1.1" && version_s != "HTTP/1.0" {
        return Err(HttpReadError::Status(400, "Bad Request", "unsupported_http_version"));
    }

    let mut req = HttpRequest::new(HttpMethod::parse(method_s), target_s);
    let mut header_count: usize = 0;
    let mut saw_host = false;
    let mut saw_content_length = false;
    let mut saw_auth = false;
    let mut saw_api_key = false;
    let mut saw_range = false;
    let mut content_length: usize = 0;

    loop {
        let Some(line_bytes) = reader.read_line_crlf(limits.max_header_line, &mut total_left)?
        else {
            return Err(HttpReadError::Status(
                400,
                "Bad Request",
                "incomplete_headers",
            ));
        };
        if line_bytes.is_empty() {
            break;
        }
        if header_count >= limits.max_header_count {
            return Err(HttpReadError::Status(
                431,
                "Request Header Fields Too Large",
                "too_many_headers",
            ));
        }
        header_count += 1;

        if matches!(line_bytes[0], b' ' | b'\t') {
            return Err(HttpReadError::Status(400, "Bad Request", "obs_fold_rejected"));
        }
        let Some(colon) = line_bytes.iter().position(|&b| b == b':') else {
            return Err(HttpReadError::Status(400, "Bad Request", "malformed_header"));
        };
        let name_bytes = &line_bytes[..colon];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_http_token_byte(b)) {
            return Err(HttpReadError::Status(
                400,
                "Bad Request",
                "invalid_header_name",
            ));
        }
        let val_bytes = &line_bytes[colon + 1..];
        if val_bytes.iter().any(|&b| b == 0x7f || (b < 0x20 && b != b'\t')) {
            return Err(HttpReadError::Status(
                400,
                "Bad Request",
                "control_in_header_value",
            ));
        }
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| HttpReadError::Status(400, "Bad Request", "invalid_header_utf8"))?;
        let raw_val = std::str::from_utf8(val_bytes)
            .map_err(|_| HttpReadError::Status(400, "Bad Request", "invalid_header_utf8"))?;
        let val = raw_val.trim_matches(|c| c == ' ' || c == '\t');

        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpReadError::Status(
                400,
                "Bad Request",
                "transfer_encoding_rejected",
            ));
        } else if name.eq_ignore_ascii_case("content-length") {
            if saw_content_length {
                return Err(HttpReadError::Status(
                    400,
                    "Bad Request",
                    "duplicate_content_length",
                ));
            }
            saw_content_length = true;
            content_length = parse_content_length_strict(val, limits.max_body_bytes)?;
        } else if name.eq_ignore_ascii_case("host") {
            if saw_host {
                return Err(HttpReadError::Status(400, "Bad Request", "duplicate_host"));
            }
            if !is_valid_host_header(val) {
                return Err(HttpReadError::Status(400, "Bad Request", "invalid_host"));
            }
            saw_host = true;
        } else if name.eq_ignore_ascii_case("authorization") {
            if saw_auth {
                return Err(HttpReadError::Status(
                    400,
                    "Bad Request",
                    "duplicate_authorization",
                ));
            }
            saw_auth = true;
        } else if name.eq_ignore_ascii_case("x-api-key") {
            if saw_api_key {
                return Err(HttpReadError::Status(
                    400,
                    "Bad Request",
                    "duplicate_api_key",
                ));
            }
            saw_api_key = true;
        } else if name.eq_ignore_ascii_case("range") {
            if saw_range {
                return Err(HttpReadError::Status(400, "Bad Request", "duplicate_range"));
            }
            saw_range = true;
        }

        req.headers.push((name.to_string(), val.to_string()));
    }

    if version_s == "HTTP/1.1" && !saw_host {
        return Err(HttpReadError::Status(400, "Bad Request", "missing_host"));
    }

    Ok(ParsedHead {
        req,
        content_length,
    })
}

#[cfg(test)]
fn read_http_request(stream: &TcpStream) -> Option<HttpRequest> {
    let limits = RequestLimits::default();
    let deadline = Instant::now() + limits.read_timeout;
    let mut reader = DeadlineReader::new(stream, deadline);
    let mut head = read_http_head(&mut reader, &limits).ok()?;
    if head.content_length > 0 {
        head.req.body = reader
            .read_exact_bounded(head.content_length, limits.max_body_bytes)
            .ok()?;
    }
    Some(head.req)
}

fn handle_connection(mut stream: TcpStream, ctx: &ServerContext) {
    let _ = stream.set_write_timeout(Some(ctx.limits.write_timeout));
    let deadline = Instant::now() + ctx.limits.read_timeout;
    let mut reader = DeadlineReader::new(&stream, deadline);

    let mut head = match read_http_head(&mut reader, &ctx.limits) {
        Ok(h) => h,
        Err(HttpReadError::Eof) => return,
        Err(HttpReadError::Status(status, reason, code)) => {
            write_http_error(&mut stream, status, reason, code);
            return;
        }
    };

    // Gate every non-OPTIONS route (including /stream/*) BEFORE reading body or touching engine.
    // `crates/sex-debrid`'s stream tokens are derived without a secret, so /stream/* must never
    // bypass API-key authentication.
    if head.req.method != HttpMethod::Options {
        let authorized = if let Some((token, _, _)) = parse_stremio_route_token(&head.req.path) {
            let path_ok = verify_secret(&ctx.api_key, &token);
            let hdr_ok = if head.req.header("authorization").is_some()
                || head.req.header("x-api-key").is_some()
            {
                authenticate_request_ct(&head.req, &ctx.api_key)
            } else {
                true
            };
            let mut query_ok = true;
            for (k, v) in parse_urlencoded_pairs(&head.req.query) {
                if matches!(k.as_str(), "auth_token" | "apikey" | "token") {
                    query_ok &= verify_secret(&ctx.api_key, v.trim());
                }
            }
            path_ok & hdr_ok & query_ok
        } else {
            authenticate_request_ct(&head.req, &ctx.api_key)
        };
        if !authorized {
            write_http_error(&mut stream, 401, "Unauthorized", "bad_token");
            return;
        }
    }

    // Direct byte-range streaming route: API-key authenticated AND stream-token verified.
    if matches!(head.req.method, HttpMethod::Get | HttpMethod::Head) {
        if let Some(rest) = head.req.path.strip_prefix("/stream/") {
            let token = rest.split('/').next().unwrap_or("");
            if token.is_empty() || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
                write_http_error(&mut stream, 404, "Not Found", "stream_token_not_found");
                return;
            }
            let range_hdr = head.req.header("range").map(|s| s.to_string());
            let plan_res = {
                let Ok(mut guard) = lock_engine(&ctx.engine) else {
                    write_http_error(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "engine_unavailable",
                    );
                    return;
                };
                // Constant-time scan over issued stream tokens.
                let mut token_valid = false;
                for existing in guard.stream_tokens.keys() {
                    if ct_eq(existing.as_bytes(), token.as_bytes()) {
                        token_valid = true;
                    }
                }
                if !token_valid {
                    Err(HttpResponse::rd_error(404, "stream_token_not_found", 7))
                } else {
                    guard.plan_stream_request(token, range_hdr.as_deref(), now_ms())
                }
            };
            match plan_res {
                Ok((target, plan)) => {
                    serve_stream_range(
                        &mut stream,
                        &ctx.cache_dir,
                        &target,
                        &plan,
                        head.req.method == HttpMethod::Head,
                    );
                    return;
                }
                Err(resp) => {
                    let _ = stream.write_all(&resp.to_http1_bytes());
                    return;
                }
            }
        }
    }

    // Read bounded request body strictly AFTER authentication succeeds.
    if head.content_length > 0 && head.req.method != HttpMethod::Options {
        match reader.read_exact_bounded(head.content_length, ctx.limits.max_body_bytes) {
            Ok(body) => head.req.body = body,
            Err(HttpReadError::Eof) => {
                write_http_error(&mut stream, 400, "Bad Request", "truncated_body");
                return;
            }
            Err(HttpReadError::Status(status, reason, code)) => {
                write_http_error(&mut stream, status, reason, code);
                return;
            }
        }
    }

    // Aggregated Stremio stream route: fans out to configured upstream addons &
    // Torznab indexers concurrently when external mirror sources are configured.
    if head.req.method == HttpMethod::Get {
        if let Some((_, media_type, item_id)) = parse_stremio_stream_route(&head.req.path) {
            let fanout = {
                let Ok(guard) = lock_engine(&ctx.engine) else {
                    write_http_error(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "engine_unavailable",
                    );
                    return;
                };
                if guard.has_external_mirror_sources() {
                    Some(guard.plan_mirror_fetches(&media_type, &item_id))
                } else {
                    None
                }
            };
            if let Some(tasks) = fanout {
                let (addon_resps, torznab_resps) =
                    execute_mirror_fetches(tasks, ctx.allow_private_upstream);
                let addon_refs: Vec<(&str, &str)> = addon_resps
                    .iter()
                    .map(|(n, b)| (n.as_str(), b.as_str()))
                    .collect();
                let torznab_refs: Vec<(&str, &[u8])> = torznab_resps
                    .iter()
                    .map(|(n, b)| (n.as_str(), b.as_slice()))
                    .collect();
                let body = {
                    let Ok(mut guard) = lock_engine(&ctx.engine) else {
                        write_http_error(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "engine_unavailable",
                        );
                        return;
                    };
                    guard.aggregate_stremio_streams(
                        &media_type,
                        &item_id,
                        &addon_refs,
                        &torznab_refs,
                        now_ms(),
                    )
                };
                let resp = HttpResponse::json(200, body);
                let _ = stream.write_all(&resp.to_http1_bytes());
                return;
            }
        }
    }

    let resp: HttpResponse = {
        let Ok(mut guard) = lock_engine(&ctx.engine) else {
            write_http_error(
                &mut stream,
                503,
                "Service Unavailable",
                "engine_unavailable",
            );
            return;
        };
        guard.handle_http(&head.req, now_ms())
    };
    let _ = stream.write_all(&resp.to_http1_bytes());
}

fn parse_stremio_route_token(path: &str) -> Option<(String, &str, &str)> {
    let rest = path.strip_prefix("/stremio/")?;
    let (raw_token, tail) = rest.split_once('/')?;
    Some((percent_decode(raw_token, false), raw_token, tail))
}

fn parse_stremio_stream_route(path: &str) -> Option<(String, String, String)> {
    let (token, _, tail) = parse_stremio_route_token(path)?;
    let stream_tail = tail.strip_prefix("stream/")?;
    let (media_type, raw_id_json) = stream_tail.split_once('/')?;
    let raw_id = raw_id_json.strip_suffix(".json").unwrap_or(raw_id_json);
    Some((token, media_type.to_string(), percent_decode(raw_id, false)))
}

fn execute_mirror_fetches(
    tasks: Vec<FetchTask>,
    allow_private_upstream: bool,
) -> (Vec<(String, String)>, Vec<(String, Vec<u8>)>) {
    let mut addons = Vec::new();
    let mut torznabs = Vec::new();

    let results: Vec<(FetchTask, Option<Vec<u8>>)> = thread::scope(|s| {
        let handles: Vec<_> = tasks
            .into_iter()
            .map(|task| {
                s.spawn(move || {
                    let url = match &task {
                        FetchTask::StremioAddon { url, .. }
                        | FetchTask::TorznabIndexer { url, .. } => url.as_str(),
                    };
                    let body = fetch_url_bytes(url, allow_private_upstream, MAX_OUTBOUND_BODY_BYTES);
                    (task, body)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    for (task, body_opt) in results {
        let Some(body) = body_opt else { continue };
        match task {
            FetchTask::StremioAddon { name, .. } => {
                if let Ok(text) = String::from_utf8(body) {
                    addons.push((name, text));
                }
            }
            FetchTask::TorznabIndexer { name, .. } => {
                torznabs.push((name, body));
            }
        }
    }
    (addons, torznabs)
}

#[derive(Debug, PartialEq, Eq)]
struct ValidatedTarget {
    authority: String,
    host: String,
    port: u16,
    path: String,
    addrs: Vec<SocketAddr>,
}

fn is_obfuscated_ipv4(host: &str) -> bool {
    let trimmed = host.strip_suffix('.').unwrap_or(host);
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    let all_numeric_like = parts.iter().all(|p| {
        if p.is_empty() {
            return false;
        }
        if let Some(hex) = p.strip_prefix("0x").or_else(|| p.strip_prefix("0X")) {
            !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())
        } else {
            p.bytes().all(|b| b.is_ascii_digit())
        }
    });
    if !all_numeric_like {
        return false;
    }
    let canonical = parts.len() == 4
        && trimmed.parse::<Ipv4Addr>().is_ok()
        && parts
            .iter()
            .all(|p| p.len() == 1 || (!p.starts_with('0') && !p.starts_with("0x") && !p.starts_with("0X")));
    !canonical
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 0 // 0.0.0.0/8 unspecified / this-network
        || o[0] == 10 // 10.0.0.0/8 RFC 1918
        || (o[0] == 100 && (64..=127).contains(&o[1])) // 100.64.0.0/10 CGNAT / Alibaba IMDS
        || o[0] == 127 // 127.0.0.0/8 loopback
        || (o[0] == 169 && o[1] == 254) // 169.254.0.0/16 link-local & cloud IMDS
        || (o[0] == 172 && (16..=31).contains(&o[1])) // 172.16.0.0/12 RFC 1918
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24 IETF protocol assignments
        || (o[0] == 192 && o[1] == 168) // 192.168.0.0/16 RFC 1918
        || (o[0] == 198 && (18..=19).contains(&o[1])) // 198.18.0.0/15 benchmarking
        || o[0] >= 224 // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved + broadcast
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_loopback() {
        return true;
    }
    // Block all IPv4-mapped IPv6 addresses (`::ffff:0:0/96`).
    if ip.to_ipv4_mapped().is_some() {
        return true;
    }
    let seg = ip.segments();
    // Block all IPv4-translated IPv6 addresses (`::ffff:0:0:0/96`, RFC 2765).
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0xffff && seg[5] == 0 {
        return true;
    }
    // Deprecated IPv4-compatible ::a.b.c.d
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0 {
        let v4 = Ipv4Addr::new(
            (seg[6] >> 8) as u8,
            (seg[6] & 0xff) as u8,
            (seg[7] >> 8) as u8,
            (seg[7] & 0xff) as u8,
        );
        return is_blocked_ipv4(v4);
    }
    // NAT64: block all local-use 64:ff9b:1::/48 (RFC 8215); validate embedded IPv4 in 64:ff9b::/96.
    if seg[0] == 0x0064 && seg[1] == 0xff9b {
        if seg[2] == 0x0001 {
            return true;
        }
        if seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0 {
            let v4 = Ipv4Addr::new(
                (seg[6] >> 8) as u8,
                (seg[6] & 0xff) as u8,
                (seg[7] >> 8) as u8,
                (seg[7] & 0xff) as u8,
            );
            return is_blocked_ipv4(v4);
        }
    }
    // 6to4 2002::/16
    if seg[0] == 0x2002 {
        let v4 = Ipv4Addr::new(
            (seg[1] >> 8) as u8,
            (seg[1] & 0xff) as u8,
            (seg[2] >> 8) as u8,
            (seg[2] & 0xff) as u8,
        );
        return is_blocked_ipv4(v4);
    }
    // Teredo 2001:0000::/32 (can tunnel arbitrary IPv4)
    if seg[0] == 0x2001 && seg[1] == 0x0000 {
        return true;
    }
    // ULA fc00::/7, link-local fe80::/10, site-local fec0::/10, multicast ff00::/8
    (seg[0] & 0xfe00) == 0xfc00
        || (seg[0] & 0xffc0) == 0xfe80
        || (seg[0] & 0xffc0) == 0xfec0
        || (seg[0] & 0xff00) == 0xff00
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

fn is_blocked_hostname(host: &str) -> bool {
    let lower = host.strip_suffix('.').unwrap_or(host).to_ascii_lowercase();
    lower == "localhost"
        || lower.ends_with(".localhost")
        || lower == "metadata.google.internal"
        || lower == "metadata.goog"
        || lower.ends_with(".internal")
}

fn parse_authority(authority: &str, default_port: u16) -> Result<(String, u16), &'static str> {
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains(',')
        || contains_ctl_or_ws(authority)
    {
        return Err("invalid_authority");
    }
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ip_s, rest)) = after_open.split_once(']') else {
            return Err("invalid_ipv6_authority");
        };
        if ip_s.parse::<Ipv6Addr>().is_err() {
            return Err("invalid_ipv6_literal");
        }
        let port = if rest.is_empty() {
            default_port
        } else if let Some(p_s) = rest.strip_prefix(':') {
            parse_port_strict(p_s)?
        } else {
            return Err("invalid_ipv6_authority");
        };
        return Ok((ip_s.to_string(), port));
    }
    let (host, port) = match authority.split_once(':') {
        Some((h, p_s)) => {
            if h.is_empty() || p_s.contains(':') {
                return Err("invalid_authority");
            }
            (h, parse_port_strict(p_s)?)
        }
        None => (authority, default_port),
    };
    // Reject hosts starting with '-', '+', ',', or '.', or containing brackets,
    // so `curl --resolve` can never interpret a host as a directive or glob.
    if host.starts_with('-')
        || host.starts_with('+')
        || host.starts_with(',')
        || host.starts_with('.')
        || host.contains('[')
        || host.contains(']')
    {
        return Err("invalid_host");
    }
    Ok((host.to_string(), port))
}

fn parse_port_strict(raw: &str) -> Result<u16, &'static str> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid_port");
    }
    let port = raw.parse::<u16>().map_err(|_| "invalid_port")?;
    if port == 0 {
        return Err("invalid_port");
    }
    Ok(port)
}

fn validate_outbound_url(
    authority_and_path: &str,
    default_port: u16,
    allow_private: bool,
) -> Result<ValidatedTarget, &'static str> {
    if authority_and_path.is_empty() || contains_ctl_or_ws(authority_and_path) {
        return Err("invalid_url_chars");
    }
    let (authority, path) = match authority_and_path.split_once('/') {
        Some((a, p)) => (a, format!("/{}", p)),
        None => (authority_and_path, String::from("/")),
    };
    let (host, port) = parse_authority(authority, default_port)?;
    if is_obfuscated_ipv4(&host) {
        return Err("obfuscated_ipv4_blocked");
    }
    if !allow_private && is_blocked_hostname(&host) {
        return Err("ssrf_hostname_blocked");
    }
    let addrs: Vec<SocketAddr> = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|_| "dns_resolve_failed")?
            .collect()
    };
    if addrs.is_empty() {
        return Err("dns_resolve_empty");
    }
    if !allow_private && addrs.iter().any(|sa| is_blocked_ip(sa.ip())) {
        return Err("ssrf_ip_blocked");
    }
    Ok(ValidatedTarget {
        authority: authority.to_string(),
        host,
        port,
        path,
        addrs,
    })
}

/// Fetches an outbound URL with CRLF rejection, SSRF validation, timeouts, and body caps.
fn fetch_url_bytes(url: &str, allow_private: bool, max_body_bytes: usize) -> Option<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("http://") {
        return fetch_http_plain_with_opts(rest, allow_private, max_body_bytes);
    }
    if let Some(rest) = url.strip_prefix("https://") {
        return fetch_https_curl_with_opts(rest, allow_private, max_body_bytes);
    }
    None
}

fn build_curl_args(target: &ValidatedTarget, max_body_bytes: usize) -> Vec<String> {
    let mut args = vec![
        String::from("-q"), // MUST be first arg to suppress curlrc
        String::from("-sS"),
        String::from("-i"),
        String::from("-g"), // disable URL globbing ({}, [])
        String::from("--noproxy"),
        String::from("*"),
        String::from("--proto"),
        String::from("=https"),
        String::from("--max-redirs"),
        String::from("0"),
        String::from("--connect-timeout"),
        String::from("5"),
        String::from("--max-time"),
        String::from("8"),
        String::from("--max-filesize"),
        max_body_bytes.to_string(),
    ];
    // Pin DNS resolution to the SSRF-validated IP to prevent DNS rebinding.
    if target.host.parse::<IpAddr>().is_err() {
        let ip_s = match target.addrs[0].ip() {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{}]", v6),
        };
        args.push(String::from("--resolve"));
        args.push(format!("{}:{}:{}", target.host, target.port, ip_s));
    }
    args.push(String::from("--"));
    args.push(format!("https://{}{}", target.authority, target.path));
    args
}

fn parse_curl_header_block(head: &str, max_body_bytes: usize) -> Result<u16, ()> {
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or(())?;
    let mut parts = status_line.split(' ');
    let version = parts.next().ok_or(())?;
    if !matches!(version, "HTTP/1.0" | "HTTP/1.1" | "HTTP/2" | "HTTP/3") {
        return Err(());
    }
    let status = parts.next().ok_or(())?.parse::<u16>().map_err(|_| ())?;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                let len = v.trim().parse::<u64>().map_err(|_| ())?;
                if len > max_body_bytes as u64 {
                    return Err(());
                }
            }
        }
    }
    Ok(status)
}

fn read_curl_i_bounded<R: Read>(
    mut reader: R,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 16 * 1024];
    let mut header_bytes_seen: usize = 0;

    // Parse and discard any 1xx header blocks while bounding cumulative header size.
    let body_start = loop {
        if let Some(rel_split) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let block_len = rel_split + 4;
            header_bytes_seen = header_bytes_seen.saturating_add(block_len);
            if header_bytes_seen > max_header_bytes {
                return None;
            }
            let head = std::str::from_utf8(&buf[..rel_split]).ok()?;
            let status = parse_curl_header_block(head, max_body_bytes).ok()?;
            if (100..200).contains(&status) {
                buf.drain(..block_len);
                continue;
            }
            if !(200..300).contains(&status) {
                return None;
            }
            break block_len;
        }
        if header_bytes_seen.saturating_add(buf.len()) > max_header_bytes {
            return None;
        }
        match reader.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    };

    let mut body = buf.split_off(body_start);
    if body.len() > max_body_bytes {
        return None;
    }
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if body.len().saturating_add(n) > max_body_bytes {
                    return None;
                }
                body.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(body)
}

fn fetch_https_curl_with_opts(
    authority_and_path: &str,
    allow_private: bool,
    max_body_bytes: usize,
) -> Option<Vec<u8>> {
    let target = validate_outbound_url(authority_and_path, 443, allow_private).ok()?;
    let args = build_curl_args(&target, max_body_bytes);

    let mut cmd = Command::new("curl");
    cmd.args(&args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());

    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take()?;
    let body_opt = read_curl_i_bounded(stdout, MAX_OUTBOUND_HEADER_BYTES, max_body_bytes);
    if body_opt.is_none() {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    body_opt
}

#[cfg(test)]
fn fetch_http_plain(authority_and_path: &str) -> Option<Vec<u8>> {
    fetch_http_plain_with_opts(authority_and_path, false, MAX_OUTBOUND_BODY_BYTES)
}

fn fetch_http_plain_with_opts(
    authority_and_path: &str,
    allow_private: bool,
    max_body_bytes: usize,
) -> Option<Vec<u8>> {
    fetch_http_plain_inner(
        authority_and_path,
        allow_private,
        max_body_bytes,
        OUTBOUND_IO_TIMEOUT,
        OUTBOUND_TOTAL_DEADLINE,
    )
}

fn fetch_http_plain_inner(
    authority_and_path: &str,
    allow_private: bool,
    max_body_bytes: usize,
    io_timeout: Duration,
    total_deadline: Duration,
) -> Option<Vec<u8>> {
    let target = validate_outbound_url(authority_and_path, 80, allow_private).ok()?;
    let mut sock_opt = None;
    for sa in &target.addrs {
        if let Ok(s) = TcpStream::connect_timeout(sa, OUTBOUND_CONNECT_TIMEOUT) {
            sock_opt = Some(s);
            break;
        }
    }
    let mut sock = sock_opt?;
    let _ = sock.set_read_timeout(Some(io_timeout));
    let _ = sock.set_write_timeout(Some(io_timeout));

    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: sex-debrid/0.1\r\nConnection: close\r\n\r\n",
        target.path, target.authority
    );
    sock.write_all(req.as_bytes()).ok()?;

    let deadline = Instant::now() + total_deadline;
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 16 * 1024];

    // 1. Read bounded response headers.
    let split = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_OUTBOUND_HEADER_BYTES {
                return None;
            }
            break pos;
        }
        if buf.len() > MAX_OUTBOUND_HEADER_BYTES {
            return None;
        }
        let rem = deadline.checked_duration_since(Instant::now())?;
        if rem.is_zero() {
            return None;
        }
        let _ = sock.set_read_timeout(Some(rem.min(io_timeout)));
        match sock.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    };

    let head = std::str::from_utf8(&buf[..split]).ok()?;
    let mut lines = head.split("\r\n");
    let status_ok = lines
        .next()
        .and_then(|l| l.split(' ').nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .map(|c| (200..300).contains(&c))
        .unwrap_or(false);
    if !status_ok {
        return None;
    }
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                let len = v.trim().parse::<u64>().ok()?;
                if len > max_body_bytes as u64 {
                    return None;
                }
            }
        }
    }

    // 2. Read bounded response body (fail closed if exceeded; never truncate silently).
    let mut body = buf[split + 4..].to_vec();
    if body.len() > max_body_bytes {
        return None;
    }
    loop {
        let rem = deadline.checked_duration_since(Instant::now())?;
        if rem.is_zero() {
            return None;
        }
        let _ = sock.set_read_timeout(Some(rem.min(io_timeout)));
        match sock.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if body.len().saturating_add(n) > max_body_bytes {
                    return None;
                }
                body.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(body)
}

#[derive(Debug, PartialEq, Eq)]
enum CacheFileError {
    Forbidden(&'static str),
    NotFound,
    Io,
}

fn open_contained_cache_file(cache_dir: &Path, rel: &str) -> Result<File, CacheFileError> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(CacheFileError::Forbidden("invalid_relative_path"));
    }

    let mut segments = Vec::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(seg) => segments.push(seg),
            Component::Prefix(_) | Component::RootDir | Component::ParentDir | Component::CurDir => {
                return Err(CacheFileError::Forbidden("path_traversal_rejected"));
            }
        }
    }
    if segments.is_empty() {
        return Err(CacheFileError::Forbidden("empty_relative_path"));
    }

    let root_canon = fs::canonicalize(cache_dir).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            CacheFileError::NotFound
        } else {
            CacheFileError::Forbidden("cache_dir_unavailable")
        }
    })?;
    let root_meta = fs::metadata(&root_canon).map_err(|_| CacheFileError::Forbidden("cache_dir_stat_failed"))?;
    if !root_meta.is_dir() {
        return Err(CacheFileError::Forbidden("cache_dir_not_directory"));
    }

    // Walk every component from canonicalized root, rejecting any symlink along the path.
    let mut current = root_canon.clone();
    let last_idx = segments.len() - 1;
    let mut expected_meta = None;
    for (idx, seg) in segments.iter().enumerate() {
        current.push(seg);
        let meta = fs::symlink_metadata(&current).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                CacheFileError::NotFound
            } else {
                CacheFileError::Forbidden("path_stat_failed")
            }
        })?;
        if meta.file_type().is_symlink() {
            return Err(CacheFileError::Forbidden("symlink_rejected"));
        }
        if idx < last_idx {
            if !meta.is_dir() {
                return Err(CacheFileError::Forbidden("parent_not_directory"));
            }
        } else {
            if !meta.is_file() {
                return Err(CacheFileError::Forbidden("target_not_regular_file"));
            }
            expected_meta = Some(meta);
        }
    }

    let expected_meta = expected_meta.ok_or(CacheFileError::Forbidden("missing_target"))?;
    let canon_path = fs::canonicalize(&current).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            CacheFileError::NotFound
        } else {
            CacheFileError::Forbidden("canonicalize_failed")
        }
    })?;
    // Component-wise root containment check (blocks prefix collisions like cache_dir-secret).
    if !canon_path.starts_with(&root_canon) || canon_path == root_canon {
        return Err(CacheFileError::Forbidden("root_jail_escape"));
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(O_OPEN_FLAGS);

    let file = opts.open(&canon_path).map_err(|e| match e.kind() {
        ErrorKind::NotFound => CacheFileError::NotFound,
        ErrorKind::PermissionDenied => CacheFileError::Forbidden("open_denied"),
        _ => {
            #[cfg(unix)]
            if e.raw_os_error().is_some() {
                return CacheFileError::Forbidden("open_nofollow_rejected");
            }
            CacheFileError::Io
        }
    })?;

    let fd_meta = file.metadata().map_err(|_| CacheFileError::Io)?;
    if !fd_meta.is_file() {
        return Err(CacheFileError::Forbidden("fd_not_regular_file"));
    }
    #[cfg(unix)]
    {
        if fd_meta.dev() != expected_meta.dev() || fd_meta.ino() != expected_meta.ino() {
            return Err(CacheFileError::Forbidden("inode_mismatch"));
        }
    }
    #[cfg(not(unix))]
    let _ = expected_meta;

    Ok(file)
}

fn serve_stream_range(
    stream: &mut TcpStream,
    cache_dir: &Path,
    target: &sex_debrid::StreamTarget,
    plan: &sex_debrid::streamer::RangePlan,
    head_only: bool,
) {
    let rel = target
        .storage_rel_path
        .clone()
        .unwrap_or_else(|| format!("{}/{}", target.info_hash, target.filename));

    if contains_ctl_or_crlf(plan.content_type)
        || contains_ctl_or_crlf(&target.info_hash)
        || plan
            .content_range
            .as_deref()
            .is_some_and(contains_ctl_or_crlf)
    {
        write_http_error(stream, 500, "Internal Server Error", "invalid_response_header");
        return;
    }

    let mut file = match open_contained_cache_file(cache_dir, &rel) {
        Ok(f) => f,
        Err(CacheFileError::Forbidden(code)) => {
            write_http_error(stream, 403, "Forbidden", code);
            return;
        }
        Err(CacheFileError::NotFound) => {
            write_http_error(stream, 404, "Not Found", "cached_file_not_found");
            return;
        }
        Err(CacheFileError::Io) => {
            write_http_error(stream, 500, "Internal Server Error", "stream_open_failed");
            return;
        }
    };

    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nX-SexDebrid-InfoHash: {}\r\nX-SexDebrid-Ready: {}\r\n",
        plan.status,
        sex_debrid::http::status_reason(plan.status),
        plan.content_type,
        plan.range.len(),
        target.info_hash,
        if plan.ready_now { "1" } else { "0" },
    );
    if let Some(cr) = &plan.content_range {
        head.push_str(&format!("Content-Range: {}\r\n", cr));
    }
    head.push_str("Connection: close\r\n\r\n");

    if stream.write_all(head.as_bytes()).is_err() || head_only {
        return;
    }

    let mut remaining = plan.range.len();
    if file.seek(SeekFrom::Start(plan.range.start)).is_ok() {
        let mut buf = [0u8; 64 * 1024];
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            match file.read(&mut buf[..to_read]) {
                Ok(0) => break,
                Ok(n) => {
                    if stream.write_all(&buf[..n]).is_err() {
                        return;
                    }
                    remaining -= n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }
}

fn main() {
    let (mut args, bind_flag_set) = match parse_args_tracked(std::env::args().skip(1)) {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("{}", msg);
            std::process::exit(1);
        }
    };

    let env_bind = match std::env::var(ENV_BIND) {
        Err(VarError::NotPresent) => None,
        other => Some(other),
    };
    let env_api_key = match std::env::var(ENV_API_KEY) {
        Err(VarError::NotPresent) => None,
        other => Some(other),
    };
    let env_allow_private = match std::env::var(ENV_ALLOW_PRIVATE_UPSTREAM) {
        Err(VarError::NotPresent) => None,
        other => Some(other),
    };

    let (api_key, bind_addr, generated_key) = match resolve_runtime_config(
        &mut args,
        bind_flag_set,
        env_bind,
        env_api_key,
        env_allow_private,
        Path::new("/dev/urandom"),
    ) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("sex-debrid: configuration error: {}", msg);
            std::process::exit(1);
        }
    };

    if generated_key {
        eprintln!(
            "sex-debrid: generated ephemeral API key (set {} or --api-key to persist): {}",
            ENV_API_KEY, api_key
        );
    }
    if !bind_addr.ip().is_loopback() {
        eprintln!(
            "sex-debrid: warning: binding to non-loopback address {}",
            bind_addr
        );
    }

    if let Err(e) = fs::create_dir_all(&args.cache_dir) {
        eprintln!(
            "sex-debrid: warning: could not create cache dir {}: {}",
            args.cache_dir.display(),
            e
        );
    }

    let engine = Arc::new(Mutex::new(build_engine(&args, &api_key)));
    let ctx = ServerContext {
        engine,
        cache_dir: args.cache_dir.clone(),
        api_key: Arc::from(api_key),
        allow_private_upstream: args.allow_private_upstream,
        limits: RequestLimits::default(),
    };
    let limiter = Arc::new(ConnLimiter::new(MAX_CONCURRENT_CONNS));
    let listener = TcpListener::bind(bind_addr).unwrap_or_else(|e| {
        eprintln!("sex-debrid: failed to bind {}: {}", bind_addr, e);
        std::process::exit(1);
    });

    println!(
        "sex-debrid listening on {} (public: {}, cache: {}, vpn_strict: {}, allow_private_upstream: {})",
        bind_addr,
        args.public_url,
        args.cache_dir.display(),
        args.vpn_strict,
        args.allow_private_upstream
    );

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else {
            continue;
        };
        let Some(permit) = limiter.try_acquire() else {
            let _ = stream.set_write_timeout(Some(SATURATED_WRITE_TIMEOUT));
            write_http_error(
                &mut stream,
                503,
                "Service Unavailable",
                "too_many_connections",
            );
            continue;
        };
        let conn_ctx = ctx.clone();
        let spawn_res = thread::Builder::new()
            .name(String::from("debrid-conn"))
            .spawn(move || {
                let _permit = permit;
                handle_connection(stream, &conn_ctx);
            });
        if let Err(e) = spawn_res {
            eprintln!("sex-debrid: failed to spawn connection thread: {}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_debrid::cache::{CachedFile, CachedTorrent};

    fn unique_tmp_dir(label: &str) -> PathBuf {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sex_debrid_{}_{}_{}", label, pid, nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_ctx(engine: DebridEngine, cache_dir: PathBuf, api_key: &str, allow_private: bool) -> ServerContext {
        ServerContext {
            engine: Arc::new(Mutex::new(engine)),
            cache_dir,
            api_key: Arc::from(api_key),
            allow_private_upstream: allow_private,
            limits: RequestLimits::default(),
        }
    }

    fn send_raw_request(ctx: ServerContext, raw: &[u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let h = thread::spawn(move || {
            if let Ok((sock, _)) = listener.accept() {
                handle_connection(sock, &ctx);
            }
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(raw).unwrap();
        let _ = client.shutdown(std::net::Shutdown::Write);
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).unwrap();
        h.join().unwrap();
        String::from_utf8_lossy(&resp).into_owned()
    }

    #[test]
    fn cli_args_default_bind_loopback_and_no_static_key() {
        let defaults = CliArgs::default();
        assert_eq!(defaults.bind, "127.0.0.1:8099");
        assert!(defaults.api_key.is_none());
        assert!(!defaults.allow_private_upstream);

        // Reject empty and whitespace API keys via flag.
        assert!(parse_args(["--api-key", ""].into_iter().map(String::from)).is_err());
        assert!(parse_args(["--api-key", "   \t"].into_iter().map(String::from)).is_err());
        assert!(parse_args(["--api-key", "bad key"].into_iter().map(String::from)).is_err());
        assert!(parse_args(["--api-key", "bad\r\nkey"].into_iter().map(String::from)).is_err());

        // Reject empty/whitespace/invalid env API key (fail closed, never fall back).
        let mut a = CliArgs::default();
        assert!(resolve_runtime_config(
            &mut a,
            false,
            None,
            Some(Ok(String::from(""))),
            None,
            Path::new("/dev/urandom")
        )
        .is_err());
        assert!(resolve_runtime_config(
            &mut a,
            false,
            None,
            Some(Ok(String::from("  \t\n "))),
            None,
            Path::new("/dev/urandom")
        )
        .is_err());

        // Reject missing CSPRNG source (fail closed).
        let mut b = CliArgs::default();
        assert!(resolve_runtime_config(
            &mut b,
            false,
            None,
            None,
            None,
            Path::new("/nonexistent/csprng-source")
        )
        .is_err());

        // Generate distinct 256-bit CSPRNG keys from /dev/urandom.
        let mut c1 = CliArgs::default();
        let (k1, addr1, gen1) =
            resolve_runtime_config(&mut c1, false, None, None, None, Path::new("/dev/urandom"))
                .expect("csprng key 1");
        let mut c2 = CliArgs::default();
        let (k2, addr2, gen2) =
            resolve_runtime_config(&mut c2, false, None, None, None, Path::new("/dev/urandom"))
                .expect("csprng key 2");
        assert!(gen1 && gen2);
        assert_eq!(addr1, "127.0.0.1:8099".parse().unwrap());
        assert_eq!(addr2, "127.0.0.1:8099".parse().unwrap());
        assert_eq!(k1.len(), 64);
        assert!(k1.bytes().all(|x| x.is_ascii_hexdigit()));
        assert_ne!(k1, k2);
        assert_ne!(k1, ["sexos", "local", "debrid", "key"].join("-"));

        // Env bind opt-in works when --bind not passed.
        let mut d = CliArgs::default();
        let (k3, addr3, gen3) = resolve_runtime_config(
            &mut d,
            false,
            Some(Ok(String::from("0.0.0.0:9099"))),
            Some(Ok(String::from("env-secret-key"))),
            Some(Ok(String::from("1"))),
            Path::new("/dev/urandom"),
        )
        .expect("env overrides");
        assert!(!gen3);
        assert_eq!(k3, "env-secret-key");
        assert_eq!(addr3, "0.0.0.0:9099".parse().unwrap());
        assert!(d.allow_private_upstream);
    }

    #[test]
    fn cli_args_parse_flags() {
        let parsed = parse_args(
            [
                "--bind",
                "0.0.0.0:8099",
                "--cache-dir",
                "/srv/debrid",
                "--api-key",
                "tok-123",
                "--public-url",
                "http://debrid.zima.lan:8099",
                "--vpn-strict",
                "--allow-private-upstream",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse args");
        assert_eq!(parsed.bind, "0.0.0.0:8099");
        assert_eq!(parsed.cache_dir, PathBuf::from("/srv/debrid"));
        assert_eq!(parsed.api_key.as_deref(), Some("tok-123"));
        assert_eq!(parsed.public_url, "http://debrid.zima.lan:8099");
        assert!(parsed.vpn_strict);
        assert!(parsed.allow_private_upstream);
    }

    #[test]
    fn auth_unauth_401_ct_eq_and_duplicate_authorization_rejected() {
        assert!(ct_eq(b"secret-abc", b"secret-abc"));
        assert!(!ct_eq(b"secret-abc", b"secret-abd"));
        assert!(!ct_eq(b"secret-abc", b"secret-ab"));
        assert!(!ct_eq(b"", b"a"));
        assert!(ct_eq(b"", b""));

        let dir = unique_tmp_dir("auth");
        let args = CliArgs {
            cache_dir: dir.clone(),
            ..CliArgs::default()
        };
        let secret = "real-csprng-secret-999";
        let old_static = ["sexos", "local", "debrid", "key"].join("-");
        let ctx = make_ctx(build_engine(&args, secret), dir.clone(), secret, false);

        // Unauthenticated requests to WebUI, status, RD API, promote, and Stremio all return 401.
        for path in [
            "/",
            "/api/status",
            "/api/sources",
            "/rest/1.0/user",
            "/stremio/wrong/manifest.json",
        ] {
            let req = format!("GET {} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", path);
            let resp = send_raw_request(ctx.clone(), req.as_bytes());
            assert!(
                resp.starts_with("HTTP/1.1 401 Unauthorized"),
                "expected 401 for {}, got: {}",
                path,
                resp
            );
            assert!(resp.contains("WWW-Authenticate: Bearer"));
            assert!(!resp.contains(secret), "secret leaked on unauth {}", path);
        }

        // Old static key is rejected with 401.
        let static_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\n\r\n",
            old_static
        );
        let static_resp = send_raw_request(ctx.clone(), static_req.as_bytes());
        assert!(static_resp.starts_with("HTTP/1.1 401 Unauthorized"));

        // Wrong Authorization must NOT fall back to valid X-API-Key.
        let fallback_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\nX-API-Key: {}\r\n\r\n",
            secret
        );
        let fallback_resp = send_raw_request(ctx.clone(), fallback_req.as_bytes());
        assert!(fallback_resp.starts_with("HTTP/1.1 401 Unauthorized"));

        // Valid Authorization with conflicting invalid X-API-Key MUST also return 401.
        let conflict_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nX-API-Key: wrong\r\n\r\n",
            secret
        );
        let conflict_resp = send_raw_request(ctx.clone(), conflict_req.as_bytes());
        assert!(conflict_resp.starts_with("HTTP/1.1 401 Unauthorized"));

        // Valid Authorization AND matching X-API-Key succeeds.
        let both_ok_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nX-API-Key: {}\r\n\r\n",
            secret, secret
        );
        let both_ok_resp = send_raw_request(ctx.clone(), both_ok_req.as_bytes());
        assert!(both_ok_resp.starts_with("HTTP/1.1 200 OK"));

        // Predictable stream token derived without a secret MUST be rejected with 401 when unauth.
        let mut eng_guard = ctx.engine.lock().unwrap();
        let hash = "0123456789abcdef0123456789abcdef01234567";
        eng_guard.cache.insert_or_update(
            CachedTorrent::new_complete(
                hash,
                "secret.mkv",
                16 * 1024,
                vec![CachedFile::new(1, "/secret.mkv", 4096, 0, true)],
                1000,
            ),
            1000,
        );
        let stream_url = eng_guard.issue_direct_stream_url(hash, 1, 1000);
        let stream_path = stream_url
            .strip_prefix("http://127.0.0.1:8099")
            .unwrap()
            .to_string();
        drop(eng_guard);
        let unauth_stream = format!("GET {} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", stream_path);
        let unauth_stream_resp = send_raw_request(ctx.clone(), unauth_stream.as_bytes());
        assert!(
            unauth_stream_resp.starts_with("HTTP/1.1 401 Unauthorized"),
            "predictable /stream token bypassed auth: {}",
            unauth_stream_resp
        );

        // Valid Authorization succeeds.
        let ok_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\n\r\n",
            secret
        );
        let ok_resp = send_raw_request(ctx.clone(), ok_req.as_bytes());
        assert!(ok_resp.starts_with("HTTP/1.1 200 OK"), "got: {}", ok_resp);

        // Duplicate Authorization header rejected with 400.
        let dup_req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\nAuthorization: Bearer other\r\n\r\n",
            secret
        );
        let dup_resp = send_raw_request(ctx.clone(), dup_req.as_bytes());
        assert!(dup_resp.starts_with("HTTP/1.1 400 Bad Request"));

        // Pre-auth POST with declared body returns 401 without waiting to read body bytes.
        let preauth_post = "POST /api/promote/abc/1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4096\r\n\r\n";
        let preauth_resp = send_raw_request(ctx, preauth_post.as_bytes());
        assert!(preauth_resp.starts_with("HTTP/1.1 401 Unauthorized"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_framing_rejects_crlf_smuggling_obs_fold_and_duplicates() {
        let dir = unique_tmp_dir("framing");
        let args = CliArgs {
            cache_dir: dir.clone(),
            ..CliArgs::default()
        };
        let secret = "framing-key";
        let ctx = make_ctx(build_engine(&args, secret), dir.clone(), secret, false);

        let bad_requests: &[(&str, &[u8])] = &[
            ("bare_lf", b"GET / HTTP/1.1\nHost: x\n\n"),
            ("bare_cr_in_val", b"GET / HTTP/1.1\r\nHost: x\r\nX-A: a\rb\r\n\r\n"),
            ("nul_in_val", b"GET / HTTP/1.1\r\nHost: x\r\nX-A: a\0b\r\n\r\n"),
            ("obs_fold", b"GET / HTTP/1.1\r\nHost: x\r\nX-A: 1\r\n 2\r\n\r\n"),
            ("ws_before_colon", b"GET / HTTP/1.1\r\nHost : x\r\n\r\n"),
            ("dup_host", b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n"),
            (
                "dup_content_length",
                b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
            ),
            (
                "transfer_encoding",
                b"POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            ),
            (
                "te_plus_cl",
                b"POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n",
            ),
            (
                "signed_cl",
                b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: +5\r\n\r\n",
            ),
            ("missing_host_11", b"GET / HTTP/1.1\r\n\r\n"),
            ("bad_http_ver", b"GET / HTTP/2.0\r\nHost: x\r\n\r\n"),
            ("missing_http_ver", b"GET /\r\nHost: x\r\n\r\n"),
            ("dup_x_api_key", b"GET / HTTP/1.1\r\nHost: x\r\nX-API-Key: a\r\nX-API-Key: b\r\n\r\n"),
        ];

        for (label, raw) in bad_requests {
            let resp = send_raw_request(ctx.clone(), raw);
            assert!(
                resp.starts_with("HTTP/1.1 400 Bad Request"),
                "case '{}' expected 400, got: {}",
                label,
                resp
            );
        }

        // Truncated authenticated body returns 400.
        let trunc = format!(
            "POST /rest/1.0/torrents/addMagnet HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\nContent-Length: 100\r\n\r\nshort",
            secret
        );
        let trunc_resp = send_raw_request(ctx, trunc.as_bytes());
        assert!(
            trunc_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "truncated body expected 400, got: {}",
            trunc_resp
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_limits_reject_oversized_headers_body_and_slowloris() {
        let dir = unique_tmp_dir("limits");
        let args = CliArgs {
            cache_dir: dir.clone(),
            ..CliArgs::default()
        };
        let mut ctx = make_ctx(build_engine(&args, "lim-key"), dir.clone(), "lim-key", false);
        ctx.limits = RequestLimits {
            max_request_line: 128,
            max_header_line: 64,
            max_header_count: 4,
            max_total_headers: 256,
            max_body_bytes: 1024,
            read_timeout: Duration::from_millis(120),
            write_timeout: Duration::from_secs(2),
        };

        // Oversized header line -> 431.
        let big_line = format!(
            "GET / HTTP/1.1\r\nHost: x\r\nX-Big: {}\r\n\r\n",
            "a".repeat(80)
        );
        assert!(send_raw_request(ctx.clone(), big_line.as_bytes())
            .starts_with("HTTP/1.1 431 Request Header Fields Too Large"));

        // Too many headers -> 431.
        let too_many = "GET / HTTP/1.1\r\nHost: x\r\nA: 1\r\nB: 2\r\nC: 3\r\nD: 4\r\n\r\n";
        assert!(send_raw_request(ctx.clone(), too_many.as_bytes())
            .starts_with("HTTP/1.1 431 Request Header Fields Too Large"));

        // Oversized Content-Length -> 413 without buffering.
        let big_body = "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2048\r\n\r\n";
        assert!(send_raw_request(ctx.clone(), big_body.as_bytes())
            .starts_with("HTTP/1.1 413 Payload Too Large"));

        // Slowloris trickle -> 408.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let slow_ctx = ctx.clone();
        let h = thread::spawn(move || {
            if let Ok((sock, _)) = listener.accept() {
                handle_connection(sock, &slow_ctx);
            }
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n").unwrap();
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).unwrap();
        h.join().unwrap();
        let resp_s = String::from_utf8_lossy(&resp);
        assert!(
            resp_s.starts_with("HTTP/1.1 408 Request Timeout"),
            "expected 408, got: {}",
            resp_s
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn outbound_rejects_crlf_ssrf_and_oversized_body() {
        // CRLF & control injection in path/authority must fail before connect.
        for bad in [
            "example.com/a\r\nX-Evil: 1",
            "example.com/a\nX-Evil: 1",
            "example.com/a\0b",
            "example.com/a b",
            "evil.com\r\nHost:victim/path",
            "user:pass@example.com/path",
            "example.com\\evil",
        ] {
            assert!(
                fetch_http_plain(bad).is_none(),
                "expected CRLF/malformed outbound URL '{}' to be rejected",
                bad
            );
        }

        // SSRF & obfuscated IPv4 blocklist (default allow_private = false).
        for blocked in [
            "169.254.169.254/latest/meta-data/",
            "127.0.0.1:8080/",
            "10.0.0.1/",
            "172.16.0.1/",
            "192.168.1.1/",
            "100.64.0.1/",
            "0.0.0.0/",
            "224.0.0.1/",
            "255.255.255.255/",
            "[::1]:8080/",
            "[::]/",
            "[fe80::1]/",
            "[fc00::1]/",
            "[fd00::1]/",
            "[fec0::1]/",
            "[::ffff:127.0.0.1]/",
            "[::ffff:169.254.169.254]/",
            "[::ffff:8.8.8.8]/",
            "[::ffff:0:8.8.8.8]/",
            "[::127.0.0.1]/",
            "[64:ff9b::169.254.169.254]/",
            "[64:ff9b:1::8.8.8.8]/",
            "[64:ff9b:1:2::1]/",
            "[2002:7f00:0001::1]/",
            "[2001:0000::1]/",
            "localhost/",
            "foo.localhost/",
            "metadata.google.internal/",
            "2130706433/",
            "0x7f000001/",
            "0177.0.0.1/",
            "127.1/",
            "169.254.43518/",
            "0/",
            "0x7f.1/",
        ] {
            assert!(
                validate_outbound_url(blocked, 80, false).is_err(),
                "expected SSRF target '{}' to be blocked",
                blocked
            );
        }

        // Obfuscated IPv4 blocked even when allow_private = true.
        assert!(validate_outbound_url("0x7f000001/", 80, true).is_err());
        assert!(validate_outbound_url("127.1/", 80, true).is_err());

        // Oversized response body returns None (never truncated / never OOM).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let _ = read_http_request(&s);
                let big = vec![b'A'; 4096];
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    big.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&big);
            }
        });
        assert!(fetch_http_plain_with_opts(&addr.to_string(), true, 1024).is_none());
        srv.join().unwrap();

        // Streamed oversized response (no Content-Length) also returns None.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let srv2 = thread::spawn(move || {
            if let Ok((mut s, _)) = listener2.accept() {
                let _ = read_http_request(&s);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                let _ = s.write_all(&[b'B'; 4096]);
            }
        });
        assert!(fetch_http_plain_with_opts(&addr2.to_string(), true, 1024).is_none());
        srv2.join().unwrap();

        // Outbound stalled upstream times out promptly.
        let listener3 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr3 = listener3.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let srv3 = thread::spawn(move || {
            if let Ok((s, _)) = listener3.accept() {
                let _ = read_http_request(&s);
                let _ = rx.recv_timeout(Duration::from_secs(2));
            }
        });
        assert!(fetch_http_plain_inner(
            &addr3.to_string(),
            true,
            1024,
            Duration::from_millis(80),
            Duration::from_millis(120),
        )
        .is_none());
        let _ = tx.send(());
        srv3.join().unwrap();
    }

    #[test]
    fn serve_stream_range_blocks_traversal_symlink_and_prefix_collision() {
        let base = unique_tmp_dir("jail");
        let cache_dir = base.join("cache");
        let sibling_secret_dir = base.join("cache-secret");
        fs::create_dir_all(cache_dir.join("hash")).unwrap();
        fs::create_dir_all(&sibling_secret_dir).unwrap();
        let secret_file = sibling_secret_dir.join("secret.mkv");
        fs::write(&secret_file, b"TOP_SECRET_DATA").unwrap();
        fs::write(cache_dir.join("hash/ok.mkv"), b"ALLOWED_DATA_0123").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret_file, cache_dir.join("hash/link_file.mkv")).unwrap();
            std::os::unix::fs::symlink(&sibling_secret_dir, cache_dir.join("link_dir")).unwrap();
        }

        for bad_rel in [
            "../cache-secret/secret.mkv",
            "hash/../../cache-secret/secret.mkv",
            "hash\\ok.mkv",
            "hash/ok\0.mkv",
            "/etc/passwd",
            "",
            "./hash/ok.mkv",
            #[cfg(unix)]
            "hash/link_file.mkv",
            #[cfg(unix)]
            "link_dir/secret.mkv",
        ] {
            let res = open_contained_cache_file(&cache_dir, bad_rel);
            assert!(
                matches!(res, Err(CacheFileError::Forbidden(_))),
                "expected Forbidden for '{}', got: {:?}",
                bad_rel,
                res
            );
        }

        assert_eq!(
            open_contained_cache_file(&cache_dir, "hash/missing.mkv").unwrap_err(),
            CacheFileError::NotFound
        );
        assert!(open_contained_cache_file(&cache_dir, "hash/ok.mkv").is_ok());

        // End-to-end HTTP 403 via serve_stream_range.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let target = sex_debrid::StreamTarget {
            stream_token: String::from("0123456789abcdef"),
            info_hash: String::from("0123456789abcdef0123456789abcdef01234567"),
            file_id: 1,
            filename: String::from("secret.mkv"),
            file_offset: 0,
            file_length: 15,
            piece_length: 16384,
            storage_rel_path: Some(String::from("../cache-secret/secret.mkv")),
        };
        let plan = sex_debrid::streamer::RangePlan {
            status: 200,
            range: sex_debrid::streamer::ByteRange { start: 0, end: 14 },
            total_length: 15,
            content_range: None,
            content_type: "video/x-matroska",
            required_pieces: 0..1,
            ready_now: true,
            missing_pieces: Vec::new(),
        };
        let jail_dir = cache_dir.clone();
        let srv = thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                serve_stream_range(&mut s, &jail_dir, &target, &plan, false);
            }
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).unwrap();
        srv.join().unwrap();
        let resp_s = String::from_utf8_lossy(&resp);
        assert!(
            resp_s.starts_with("HTTP/1.1 403 Forbidden"),
            "expected 403, got: {}",
            resp_s
        );
        assert!(!resp_s.contains("TOP_SECRET_DATA"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn conn_limiter_enforces_cap_and_releases_on_drop_and_panic() {
        let limiter = Arc::new(ConnLimiter::new(2));
        let p1 = limiter.try_acquire().expect("permit 1");
        let p2 = limiter.try_acquire().expect("permit 2");
        assert!(limiter.try_acquire().is_none(), "third permit must fail");
        assert_eq!(limiter.active_count(), 2);

        drop(p1);
        assert_eq!(limiter.active_count(), 1);

        let lim_clone = Arc::clone(&limiter);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _p = lim_clone.try_acquire().expect("permit during panic");
            assert_eq!(lim_clone.active_count(), 2);
            panic!("simulated worker panic");
        }));
        assert!(panicked.is_err());
        assert_eq!(limiter.active_count(), 1, "permit must release on panic unwind");

        drop(p2);
        assert_eq!(limiter.active_count(), 0);
    }

    #[test]
    fn poisoned_mutex_returns_503_without_panicking() {
        let dir = unique_tmp_dir("poison");
        let args = CliArgs {
            cache_dir: dir.clone(),
            ..CliArgs::default()
        };
        let secret = "poison-key";
        let ctx = make_ctx(build_engine(&args, secret), dir.clone(), secret, false);
        let eng = Arc::clone(&ctx.engine);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = eng.lock().unwrap();
            panic!("poison the mutex");
        }));
        assert!(ctx.engine.is_poisoned());

        let req = format!(
            "GET /rest/1.0/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {}\r\n\r\n",
            secret
        );
        let resp = send_raw_request(ctx, req.as_bytes());
        assert!(
            resp.starts_with("HTTP/1.1 503 Service Unavailable"),
            "expected 503 on poisoned mutex, got: {}",
            resp
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loopback_http_206_partial_content_streaming() {
        let tmp_dir = unique_tmp_dir("range_206");
        let hash = "0123456789abcdef0123456789abcdef01234567";
        let rel = format!("{}/sample.mkv", hash);
        let file_path = tmp_dir.join(&rel);
        fs::create_dir_all(file_path.parent().unwrap()).unwrap();
        let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        fs::write(&file_path, &payload).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let args = CliArgs {
            bind: addr.to_string(),
            cache_dir: tmp_dir.clone(),
            api_key: Some(String::from("test-key")),
            public_url: format!("http://{}", addr),
            vpn_strict: false,
            vpn_up: true,
            quota_gib: 10,
            library_dir: String::from("/srv/media"),
            allow_private_upstream: false,
            ..CliArgs::default()
        };
        let mut engine = build_engine(&args, "test-key");
        let mut cached = CachedTorrent::new_complete(
            hash,
            "sample.mkv",
            16 * 1024,
            vec![CachedFile::new(1, "/sample.mkv", 4096, 0, true)],
            1000,
        );
        cached.storage_rel_path = Some(rel);
        engine.cache.insert_or_update(cached, 1000);
        let stream_url = engine.issue_direct_stream_url(hash, 1, 1000);
        let stream_path = stream_url
            .strip_prefix(&format!("http://{}", addr))
            .unwrap()
            .to_string();

        let ctx = make_ctx(engine, tmp_dir.clone(), "test-key", false);
        let handle = thread::spawn(move || {
            if let Ok((sock, _)) = listener.accept() {
                handle_connection(sock, &ctx);
            }
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer test-key\r\nRange: bytes=100-199\r\nConnection: close\r\n\r\n",
            stream_path, addr
        );
        client.write_all(req.as_bytes()).unwrap();
        let mut raw_resp = Vec::new();
        client.read_to_end(&mut raw_resp).unwrap();
        handle.join().unwrap();

        let split = raw_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = std::str::from_utf8(&raw_resp[..split]).unwrap();
        let body = &raw_resp[split + 4..];

        assert!(head.starts_with("HTTP/1.1 206 Partial Content"));
        assert!(head.contains("Content-Range: bytes 100-199/4096"));
        assert!(head.contains("Content-Length: 100"));
        assert_eq!(body, &payload[100..200]);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_parses_upstream_addons_and_torznab_indexers() {
        let parsed = parse_args(
            [
                "--upstream-addon",
                "webstreamr=https://webstreamr.hayd.uk",
                "--upstream-addon",
                "https://torrentio.strem.fun",
                "--torznab",
                "prowlarr=http://127.0.0.1:9696/1/api|secretkey",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse mirror flags");
        assert_eq!(parsed.upstream_addons.len(), 2);
        assert_eq!(parsed.upstream_addons[0].name, "webstreamr");
        assert_eq!(parsed.upstream_addons[1].name, "torrentio.strem.fun");
        assert_eq!(parsed.torznab_indexers.len(), 1);
        assert_eq!(parsed.torznab_indexers[0].name, "prowlarr");
        assert_eq!(parsed.torznab_indexers[0].api_key, "secretkey");

        // Reject CRLF in mirror specs.
        assert!(parse_addon_spec("bad=http://example.com/\r\nX-Injected: 1").is_err());
        assert!(parse_torznab_spec("bad=http://example.com/api\r\n|k").is_err());
    }

    #[test]
    fn curl_args_and_response_header_caps_hardened() {
        // Leading '-', '+', ',', '.' and embedded ',' or brackets rejected in host.
        for bad_auth in [
            "-example.com",
            "+example.com",
            ",example.com",
            ".example.com",
            "a.com,b.com",
            "a[0].com",
            "a]b.com",
            "a.com:443,127.0.0.1",
        ] {
            assert!(
                parse_authority(bad_auth, 443).is_err(),
                "expected authority '{}' to be rejected",
                bad_auth
            );
        }

        // IPv4 pinned --resolve and exact hardening arg order.
        let v4_target = ValidatedTarget {
            authority: String::from("example.com"),
            host: String::from("example.com"),
            port: 443,
            path: String::from("/stream/{id}/[0].json"),
            addrs: vec!["93.184.216.34:443".parse().unwrap()],
        };
        let args = build_curl_args(&v4_target, 4096);
        assert_eq!(args[0], "-q", "-q must be the first curl argument");
        assert!(args.windows(2).any(|w| w == ["--noproxy", "*"]));
        assert!(args.iter().any(|a| a == "-g"));
        assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--max-redirs", "0"]));
        assert!(args.windows(2).any(|w| w == ["--max-filesize", "4096"]));
        assert!(args
            .windows(2)
            .any(|w| w == ["--resolve", "example.com:443:93.184.216.34"]));
        let sep = args.iter().position(|a| a == "--").expect("-- separator");
        assert_eq!(args[sep + 1], "https://example.com/stream/{id}/[0].json");

        // IPv6 pinned --resolve brackets the address.
        let v6_target = ValidatedTarget {
            authority: String::from("example.com:8443"),
            host: String::from("example.com"),
            port: 8443,
            path: String::from("/a"),
            addrs: vec!["[2606:2800:220:1:248:1893:25c8:1946]:8443"
                .parse()
                .unwrap()],
        };
        let v6_args = build_curl_args(&v6_target, 2048);
        assert!(v6_args.windows(2).any(|w| {
            w == [
                "--resolve",
                "example.com:8443:[2606:2800:220:1:248:1893:25c8:1946]",
            ]
        }));

        // Bounded curl -i header & body parsing: 100 Continue + HTTP/2 200 OK succeeds.
        let ok_h2 = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/2 200\r\ncontent-length: 5\r\n\r\nhello";
        assert_eq!(
            read_curl_i_bounded(&ok_h2[..], 1024, 10).as_deref(),
            Some(&b"hello"[..])
        );
        // Oversized headers rejected.
        let big_hdr = format!("HTTP/2 200\r\nx-pad: {}\r\n\r\nhi", "a".repeat(256));
        assert!(read_curl_i_bounded(big_hdr.as_bytes(), 128, 1024).is_none());
        // Redirect (302) rejected.
        let redir = b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\n\r\n";
        assert!(read_curl_i_bounded(&redir[..], 1024, 1024).is_none());
        // Declared Content-Length > max rejected.
        let big_cl = b"HTTP/2 200\r\ncontent-length: 9999\r\n\r\nhi";
        assert!(read_curl_i_bounded(&big_cl[..], 1024, 100).is_none());
        // Streamed body > max rejected.
        let big_body = format!("HTTP/2 200\r\n\r\n{}", "x".repeat(200));
        assert!(read_curl_i_bounded(big_body.as_bytes(), 1024, 100).is_none());
    }

    #[test]
    fn loopback_aggregated_stremio_fanout_addon_and_torznab() {
        // 1. Mock upstream Stremio addon serving a direct HTTPS web mirror
        let addon_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addon_addr = addon_listener.local_addr().unwrap();
        let addon_thread = thread::spawn(move || {
            if let Ok((mut s, _)) = addon_listener.accept() {
                let _ = read_http_request(&s);
                let body = r#"{"streams":[{"name":"WebStreamr 1080p","title":"Direct Web Mirror","url":"https://cdn.example/movie.mp4"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        // 2. Mock Torznab XML indexer (Prowlarr/Jackett)
        let tz_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tz_addr = tz_listener.local_addr().unwrap();
        let tz_thread = thread::spawn(move || {
            if let Ok((mut s, _)) = tz_listener.accept() {
                let _ = read_http_request(&s);
                let xml = r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed"><channel><item><title>Test.Movie.2160p</title><torznab:attr name="infohash" value="fedcba9876543210fedcba9876543210fedcba98"/><torznab:attr name="seeders" value="99"/></item></channel></rss>"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    xml.len(),
                    xml
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        // 3. Start sex-debrid server with both sources configured and explicit loopback opt-in
        let srv_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let srv_addr = srv_listener.local_addr().unwrap();
        let tmp_dir = unique_tmp_dir("fanout");
        let args = CliArgs {
            bind: srv_addr.to_string(),
            cache_dir: tmp_dir.clone(),
            api_key: Some(String::from("agg-key")),
            public_url: format!("http://{}", srv_addr),
            vpn_strict: false,
            vpn_up: true,
            quota_gib: 10,
            library_dir: String::from("/srv/media"),
            allow_private_upstream: true,
            upstream_addons: vec![UpstreamAddon::new(
                "WebStreamr",
                format!("http://{}", addon_addr),
            )],
            torznab_indexers: vec![TorznabIndexer::new(
                "Prowlarr",
                format!("http://{}/api", tz_addr),
                "k1",
            )],
        };
        let ctx = make_ctx(build_engine(&args, "agg-key"), tmp_dir.clone(), "agg-key", true);
        let srv_handle = thread::spawn(move || {
            if let Ok((sock, _)) = srv_listener.accept() {
                handle_connection(sock, &ctx);
            }
        });

        let mut client = TcpStream::connect(srv_addr).unwrap();
        let req = format!(
            "GET /stremio/agg-key/stream/movie/tt15398776.json HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv_addr
        );
        client.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();

        srv_handle.join().unwrap();
        addon_thread.join().unwrap();
        tz_thread.join().unwrap();

        let text = String::from_utf8(raw).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK"));
        let pos_web = text.find("[WEB] WebStreamr").expect("web mirror present");
        let pos_p2p = text.find("[P2P] Prowlarr").expect("torznab mirror present");
        assert!(pos_web < pos_p2p, "direct web mirror ranks before uncached P2P");
        assert!(text.contains("https://cdn.example/movie.mp4"));
        assert!(text.contains("/stream/"));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
