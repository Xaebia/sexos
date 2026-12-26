// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-edge` daemon binary (`sex-edge-server`).
//!
//! Usage:
//! ```text
//! sex-edge serve --http :8081 --dns :5353 --admin 127.0.0.1:8082 \
//!   [--admin-token <token>] [--multipass-secret <secret>] \
//!   [--rustdesk-key <64-hex>] [--lan-ip 127.0.0.1] [--allow-loopback-upstreams]
//! ```
//!
//! Environment overrides (CLI flags take precedence):
//! - `SEX_EDGE_HTTP_BIND`
//! - `SEX_EDGE_DNS_BIND`
//! - `SEX_EDGE_ADMIN_BIND`
//! - `SEX_EDGE_ADMIN_TOKEN`
//! - `SEX_EDGE_MULTIPASS_SECRET`
//! - `SEX_EDGE_RUSTDESK_KEY`
//! - `SEX_EDGE_LAN_IP`
//! - `SEX_EDGE_ALLOW_LOOPBACK_UPSTREAMS`
//!
//! Runs three concurrent listeners over a shared [`sex_edge::EdgeEngine`] +
//! [`sex_edge::multipass_auth::MultipassShibariVerifier`]:
//! 1. TCP HTTP/1.1 reverse proxy (`--http`) with Multipass SSO/Shibari gate, ACME HTTP-01
//!    responder, rate limiting, SSRF egress guard, and HTML/CSS transform middleware.
//! 2. TCP Admin JSON API (`--admin`, loopback-only by default, constant-time Bearer auth on
//!    all endpoints except minimal `/healthz`) exposing `/health`, Headscale `/api/v1/tailnet/*`,
//!    `/api/v1/routes`, `/api/v1/dns/*`, and `/api/v1/auth/*`.
//! 3. UDP DNS + mDNS (`*.zima.lan`) listener (`--dns`).

#![forbid(unsafe_code)]

use sex_edge::coord::{AdminApiResponse, DerpNode, DerpRegion};
use sex_edge::dns::{DnsOutcome, ZoneScope};
use sex_edge::multipass_auth::{AppClientKind, MultipassRole, MultipassShibariVerifier};
use sex_edge::router::{
    AuthMode, HttpRequest, HttpResponse, RouteDecision, RouteRule, TlsMode, UpstreamTarget,
};
use sex_edge::{ct_eq, sha256, EdgeEngine};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONCURRENT_PROXY_CONNS: usize = 256;
const MAX_CONCURRENT_ADMIN_CONNS: usize = 32;
const MAX_UPSTREAM_CONNECT_ADDRS: usize = 8;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_READ_DEADLINE: Duration = Duration::from_secs(10);
const ADMIN_REALM: &str = "sex-edge-admin";

#[derive(Clone, Debug, PartialEq, Eq)]
struct ServeConfig {
    http_bind: String,
    dns_bind: String,
    admin_bind: String,
    admin_token: Option<String>,
    multipass_secret: Option<String>,
    rustdesk_key: Option<[u8; 32]>,
    lan_ip: Ipv4Addr,
    allow_loopback_upstreams: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            http_bind: "0.0.0.0:8081".to_string(),
            dns_bind: "0.0.0.0:5353".to_string(),
            admin_bind: "127.0.0.1:8082".to_string(),
            admin_token: None,
            multipass_secret: None,
            rustdesk_key: None,
            lan_ip: Ipv4Addr::new(127, 0, 0, 1),
            allow_loopback_upstreams: false,
        }
    }
}

struct RuntimeSecrets {
    admin_token: String,
    admin_token_ephemeral: bool,
    multipass_secret: String,
    multipass_secret_ephemeral: bool,
    rustdesk_key: [u8; 32],
    rustdesk_key_ephemeral: bool,
    derp_private_key: [u8; 32],
    turn_nonce: String,
}

impl RuntimeSecrets {
    fn resolve(cfg: &ServeConfig) -> Result<Self, String> {
        let (admin_token, admin_token_ephemeral) = match &cfg.admin_token {
            Some(tok) if !tok.trim().is_empty() => (tok.clone(), false),
            Some(_) => return Err("admin token must not be empty".to_string()),
            None => (hex_encode(&os_random_bytes::<32>()?), true),
        };
        let (multipass_secret, multipass_secret_ephemeral) = match &cfg.multipass_secret {
            Some(sec) if !sec.trim().is_empty() => (sec.clone(), false),
            Some(_) => return Err("multipass secret must not be empty".to_string()),
            None => (hex_encode(&os_random_bytes::<32>()?), true),
        };
        let (rustdesk_key, rustdesk_key_ephemeral) = match cfg.rustdesk_key {
            Some(k) if k != [0u8; 32] => (k, false),
            Some(_) => return Err("rustdesk key must not be all-zero".to_string()),
            None => (os_random_bytes::<32>()?, true),
        };
        let derp_private_key = os_random_bytes::<32>()?;
        let turn_nonce = hex_encode(&os_random_bytes::<16>()?);
        Ok(Self {
            admin_token,
            admin_token_ephemeral,
            multipass_secret,
            multipass_secret_ephemeral,
            rustdesk_key,
            rustdesk_key_ephemeral,
            derp_private_key,
            turn_nonce,
        })
    }
}

struct DaemonState {
    engine: EdgeEngine,
    multipass: MultipassShibariVerifier,
    admin_token_sha256: Option<[u8; 32]>,
    admin_bind_addr: Option<SocketAddr>,
    allow_loopback_upstreams: bool,
    next_session_seq: u64,
}

impl DaemonState {
    fn new(
        lan_ip: Ipv4Addr,
        multipass_secret: &str,
        admin_token: Option<&str>,
        rustdesk_key: [u8; 32],
        derp_private_key: [u8; 32],
        turn_nonce: &str,
        allow_loopback_upstreams: bool,
    ) -> Result<Self, String> {
        if multipass_secret.trim().is_empty() {
            return Err("multipass secret must not be empty".to_string());
        }
        if turn_nonce.trim().is_empty() {
            return Err("turn nonce must not be empty".to_string());
        }
        let admin_token_sha256 = admin_token
            .filter(|t| !t.trim().is_empty())
            .map(|t| sha256(t.as_bytes()));

        let mut engine = EdgeEngine::new_with_keys(
            "https://acme-v02.api.letsencrypt.org/directory",
            "sex-edge-jwk-thumbprint",
            "zima.lan",
            turn_nonce,
            IpAddr::V4(lan_ip),
            2048,
            1024,
            derp_private_key,
            rustdesk_key,
        )
        .map_err(|e| format!("failed to initialize EdgeEngine keys: {e:?}"))?;

        engine
            .dns
            .zones
            .add_a(ZoneScope::Lan, "edge.zima.lan", lan_ip.octets(), 120);
        engine
            .dns
            .zones
            .add_a(ZoneScope::Lan, "zima.zima.lan", lan_ip.octets(), 120);
        engine.coord.derp_map.upsert_region(DerpRegion {
            region_id: 901,
            region_code: "zima-lan".to_string(),
            region_name: "Zima Local LAN".to_string(),
            nodes: vec![DerpNode {
                name: "zima-lan-1".to_string(),
                hostname: "edge.zima.lan".to_string(),
                ipv4: lan_ip.octets(),
                stun_port: 3478,
                derp_port: 443,
            }],
        });

        let multipass = MultipassShibariVerifier::for_passport_xirtus(multipass_secret.as_bytes());
        multipass.set_now_ms(now_epoch_ms());

        Ok(Self {
            engine,
            multipass,
            admin_token_sha256,
            admin_bind_addr: None,
            allow_loopback_upstreams,
            next_session_seq: 1,
        })
    }

    /// Verifies `Authorization: Bearer <token>` using SHA-256 + constant-time compare (`ct_eq`).
    /// Fails closed whenever no admin token is configured or duplicate Authorization headers exist.
    fn verify_admin_headers(&self, headers: &[(String, String)]) -> bool {
        let Some(expected_sha256) = self.admin_token_sha256 else {
            return false;
        };
        let mut bearer: Option<&str> = None;
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("authorization") {
                if bearer.is_some() {
                    return false;
                }
                let Some((scheme, token)) = v.trim().split_once(' ') else {
                    return false;
                };
                if !scheme.eq_ignore_ascii_case("bearer") {
                    return false;
                }
                let token = token.trim();
                if token.is_empty() {
                    return false;
                }
                bearer = Some(token);
            }
        }
        let Some(token) = bearer else {
            return false;
        };
        let provided_sha256 = sha256(token.as_bytes());
        ct_eq(&provided_sha256, &expected_sha256)
    }
}

fn lock_state(state: &Arc<Mutex<DaemonState>>) -> MutexGuard<'_, DaemonState> {
    state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ============================================================================
// OS CSPRNG & Key Encoding Helpers
// ============================================================================

fn os_random_bytes<const N: usize>() -> Result<[u8; N], String> {
    let mut buf = [0u8; N];
    let mut f = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("CSPRNG entropy unavailable (/dev/urandom): {e}"))?;
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read OS CSPRNG entropy: {e}"))?;
    if buf.iter().all(|&b| b == 0) {
        return Err("OS CSPRNG returned all-zero entropy".to_string());
    }
    Ok(buf)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], String> {
    let trimmed = s.trim();
    if trimmed.len() != 64 {
        return Err(format!(
            "expected 64 hex chars (32 bytes), got {} chars",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])
            .ok_or_else(|| "invalid hex character in 32-byte key".to_string())?;
        let lo = hex_nibble(bytes[i * 2 + 1])
            .ok_or_else(|| "invalid hex character in 32-byte key".to_string())?;
        out[i] = (hi << 4) | lo;
    }
    if out == [0u8; 32] {
        return Err("all-zero 32-byte key is forbidden".to_string());
    }
    Ok(out)
}

// ============================================================================
// CLI & Environment Configuration
// ============================================================================

fn normalize_bind(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with(':') {
        format!("0.0.0.0{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn parse_env_bool(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn parse_cli(args: &[String]) -> Result<Option<ServeConfig>, String> {
    parse_cli_with_env(args, |_| None)
}

fn parse_cli_with_env<F>(args: &[String], get_env: F) -> Result<Option<ServeConfig>, String>
where
    F: Fn(&str) -> Option<String>,
{
    if args.len() <= 1 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        return Ok(None);
    }
    if args[1] != "serve" {
        return Err(format!(
            "unknown subcommand `{}` (expected `serve`)",
            args[1]
        ));
    }
    let mut cfg = ServeConfig::default();

    // Load environment defaults first (CLI flags override).
    if let Some(v) = get_env("SEX_EDGE_HTTP_BIND") {
        if !v.trim().is_empty() {
            cfg.http_bind = normalize_bind(&v);
        }
    }
    if let Some(v) = get_env("SEX_EDGE_DNS_BIND") {
        if !v.trim().is_empty() {
            cfg.dns_bind = normalize_bind(&v);
        }
    }
    if let Some(v) = get_env("SEX_EDGE_ADMIN_BIND") {
        if !v.trim().is_empty() {
            cfg.admin_bind = normalize_bind(&v);
        }
    }
    if let Some(v) = get_env("SEX_EDGE_ADMIN_TOKEN") {
        if v.trim().is_empty() {
            return Err("SEX_EDGE_ADMIN_TOKEN must not be empty".to_string());
        }
        cfg.admin_token = Some(v);
    }
    if let Some(v) = get_env("SEX_EDGE_MULTIPASS_SECRET") {
        if v.trim().is_empty() {
            return Err("SEX_EDGE_MULTIPASS_SECRET must not be empty".to_string());
        }
        cfg.multipass_secret = Some(v);
    }
    if let Some(v) = get_env("SEX_EDGE_RUSTDESK_KEY") {
        cfg.rustdesk_key = Some(
            decode_hex_32(&v).map_err(|e| format!("invalid SEX_EDGE_RUSTDESK_KEY: {e}"))?,
        );
    }
    if let Some(v) = get_env("SEX_EDGE_LAN_IP") {
        cfg.lan_ip = v
            .trim()
            .parse()
            .map_err(|_| format!("invalid IPv4 address `{v}` for SEX_EDGE_LAN_IP"))?;
    }
    if let Some(v) = get_env("SEX_EDGE_ALLOW_LOOPBACK_UPSTREAMS") {
        cfg.allow_loopback_upstreams = parse_env_bool(&v);
    }

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--http" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --http")?;
                cfg.http_bind = normalize_bind(v);
            }
            "--dns" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --dns")?;
                cfg.dns_bind = normalize_bind(v);
            }
            "--admin" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --admin")?;
                cfg.admin_bind = normalize_bind(v);
            }
            "--admin-token" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --admin-token")?;
                if v.trim().is_empty() {
                    return Err("--admin-token must not be empty".to_string());
                }
                cfg.admin_token = Some(v.clone());
            }
            "--multipass-secret" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --multipass-secret")?;
                if v.trim().is_empty() {
                    return Err("--multipass-secret must not be empty".to_string());
                }
                cfg.multipass_secret = Some(v.clone());
            }
            "--rustdesk-key" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --rustdesk-key")?;
                cfg.rustdesk_key = Some(
                    decode_hex_32(v).map_err(|e| format!("invalid --rustdesk-key: {e}"))?,
                );
            }
            "--lan-ip" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --lan-ip")?;
                cfg.lan_ip = v
                    .parse()
                    .map_err(|_| format!("invalid IPv4 address `{v}` for --lan-ip"))?;
            }
            "--allow-loopback-upstreams" => {
                cfg.allow_loopback_upstreams = true;
            }
            "-h" | "--help" => return Ok(None),
            other => return Err(format!("unknown flag `{other}`")),
        }
        i += 1;
    }
    Ok(Some(cfg))
}

fn is_loopback_socket_addr(addr: Option<SocketAddr>) -> bool {
    addr.is_some_and(|a| a.ip().is_loopback())
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_cli_with_env(&args, |k| std::env::var(k).ok()) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!("sex-edge — SexOS Server Edition Edge Daemon");
            println!(
                "Usage: sex-edge serve --http :8081 --dns :5353 --admin 127.0.0.1:8082 [--admin-token <token>] [--multipass-secret <secret>] [--rustdesk-key <64-hex>] [--lan-ip 127.0.0.1] [--allow-loopback-upstreams]"
            );
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let secrets = match RuntimeSecrets::resolve(&cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to initialize daemon secrets: {e}");
            std::process::exit(1);
        }
    };

    let mut daemon_state = match DaemonState::new(
        cfg.lan_ip,
        &secrets.multipass_secret,
        Some(&secrets.admin_token),
        secrets.rustdesk_key,
        secrets.derp_private_key,
        &secrets.turn_nonce,
        cfg.allow_loopback_upstreams,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to initialize daemon state: {e}");
            std::process::exit(1);
        }
    };

    let http_listener = TcpListener::bind(&cfg.http_bind).unwrap_or_else(|e| {
        eprintln!("failed to bind --http {}: {e}", cfg.http_bind);
        std::process::exit(1);
    });
    let admin_listener = TcpListener::bind(&cfg.admin_bind).unwrap_or_else(|e| {
        eprintln!("failed to bind --admin {}: {e}", cfg.admin_bind);
        std::process::exit(1);
    });
    let dns_socket = UdpSocket::bind(&cfg.dns_bind).unwrap_or_else(|e| {
        eprintln!("failed to bind --dns {}: {e}", cfg.dns_bind);
        std::process::exit(1);
    });

    let admin_local = admin_listener.local_addr().ok();
    daemon_state.admin_bind_addr = admin_local;
    if !is_loopback_socket_addr(admin_local) {
        eprintln!(
            "warning: --admin is bound to non-loopback address {}; ensure Bearer token transport is protected",
            admin_local
                .map(|a| a.to_string())
                .unwrap_or_else(|| cfg.admin_bind.clone())
        );
    }
    if secrets.admin_token_ephemeral {
        eprintln!(
            "sex-edge: no SEX_EDGE_ADMIN_TOKEN/--admin-token configured; generated ephemeral 256-bit CSPRNG token (admin API locked until configured)"
        );
    }
    if secrets.multipass_secret_ephemeral {
        eprintln!(
            "sex-edge: no SEX_EDGE_MULTIPASS_SECRET/--multipass-secret configured; generated ephemeral 256-bit CSPRNG secret"
        );
    }
    if secrets.rustdesk_key_ephemeral {
        eprintln!(
            "sex-edge: no SEX_EDGE_RUSTDESK_KEY/--rustdesk-key configured; generated ephemeral 256-bit CSPRNG key"
        );
    }

    let http_addr_str = http_listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| cfg.http_bind.clone());
    let admin_addr_str = admin_local
        .map(|a| a.to_string())
        .unwrap_or_else(|| cfg.admin_bind.clone());
    let dns_addr_str = dns_socket
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| cfg.dns_bind.clone());

    eprintln!(
        "sex-edge listening: http={} admin={} dns={}",
        http_addr_str, admin_addr_str, dns_addr_str,
    );

    let state = Arc::new(Mutex::new(daemon_state));

    let s_dns = Arc::clone(&state);
    let dns_handle = thread::Builder::new()
        .name("sex-edge-dns".into())
        .spawn(move || run_dns_loop(dns_socket, s_dns))
        .unwrap_or_else(|e| {
            eprintln!("failed to spawn DNS listener thread: {e}");
            std::process::exit(1);
        });

    let s_admin = Arc::clone(&state);
    let admin_handle = thread::Builder::new()
        .name("sex-edge-admin".into())
        .spawn(move || run_admin_loop(admin_listener, s_admin))
        .unwrap_or_else(|e| {
            eprintln!("failed to spawn Admin listener thread: {e}");
            std::process::exit(1);
        });

    run_http_proxy_loop(http_listener, state);

    let _ = dns_handle.join();
    let _ = admin_handle.join();
}

// ============================================================================
// Bounded Connection Limiter (Anti-Thread-Spawn DoS)
// ============================================================================

struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
}

struct ConnGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ConnLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            max,
        }
    }

    fn try_acquire(&self) -> Option<ConnGuard> {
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
                    return Some(ConnGuard {
                        active: Arc::clone(&self.active),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

fn reject_overloaded(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
    let _ = stream.write_all(
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"error\":\"too many requests\"}",
    );
}

// ============================================================================
// HTTP/1.1 Validation, Wire Parser & Writer (CRLF/NUL/Smuggling Hardened)
// ============================================================================

struct RawHttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

#[derive(Debug)]
enum HttpParseError {
    HeadersTooLarge,
    PayloadTooLarge,
    UnsupportedTransferEncoding,
    Malformed(&'static str),
    Io,
}

impl HttpParseError {
    fn to_http_response(&self) -> Option<HttpResponse> {
        match self {
            Self::HeadersTooLarge => Some(json_error_response(431, "request headers too large")),
            Self::PayloadTooLarge => Some(json_error_response(413, "request body too large")),
            Self::UnsupportedTransferEncoding => {
                Some(json_error_response(501, "transfer-encoding not supported"))
            }
            Self::Malformed(msg) => Some(json_error_response(400, msg)),
            Self::Io => None,
        }
    }
}

fn is_valid_http_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| {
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
        })
}

fn is_valid_header_name(name: &str) -> bool {
    is_valid_http_token(name)
}

fn is_valid_header_value(val: &str) -> bool {
    val.bytes()
        .all(|b| b == b'\t' || (0x20..=0x7e).contains(&b) || b >= 0x80)
}

fn is_valid_request_target(target: &str) -> bool {
    !target.is_empty()
        && (target.starts_with('/') || target == "*")
        && target.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

fn has_ctrl_char(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn has_ctrl_or_ws(s: &str) -> bool {
    s.bytes()
        .any(|b| b <= 0x20 || b == 0x7f || b.is_ascii_whitespace())
}

fn set_remaining_read_timeout(stream: &TcpStream, deadline: Instant) -> Result<(), HttpParseError> {
    let now = Instant::now();
    if now >= deadline {
        return Err(HttpParseError::Io);
    }
    let remain = deadline.saturating_duration_since(now).min(IO_TIMEOUT);
    let _ = stream.set_read_timeout(Some(remain));
    Ok(())
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<RawHttpRequest>, HttpParseError> {
    let deadline = Instant::now() + REQUEST_READ_DEADLINE;
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_crlfcrlf(&buf) {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(HttpParseError::HeadersTooLarge);
            }
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES + 4 {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let remain = (MAX_HTTP_HEADER_BYTES + 4).saturating_sub(buf.len());
        let to_read = remain.min(tmp.len());
        set_remaining_read_timeout(stream, deadline)?;
        let n = stream
            .read(&mut tmp[..to_read])
            .map_err(|_| HttpParseError::Io)?;
        if n == 0 {
            return if buf.is_empty() {
                Ok(None)
            } else {
                Err(HttpParseError::Malformed("unexpected EOF in HTTP headers"))
            };
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_bytes = buf
        .get(..header_end)
        .ok_or(HttpParseError::Malformed("invalid header boundary"))?;
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| HttpParseError::Malformed("non-UTF8 HTTP headers"))?;

    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or(HttpParseError::Malformed("empty HTTP request line"))?;
    if req_line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(HttpParseError::Malformed(
            "illegal control byte in request line",
        ));
    }
    let mut rl_parts = req_line.split(' ');
    let method = rl_parts
        .next()
        .ok_or(HttpParseError::Malformed("missing HTTP method"))?;
    let path = rl_parts
        .next()
        .ok_or(HttpParseError::Malformed("missing HTTP request target"))?;
    let version = rl_parts
        .next()
        .ok_or(HttpParseError::Malformed("missing HTTP version"))?;
    if rl_parts.next().is_some() {
        return Err(HttpParseError::Malformed("malformed HTTP request line"));
    }
    if !is_valid_http_token(method) {
        return Err(HttpParseError::Malformed("invalid HTTP method"));
    }
    if !is_valid_request_target(path) {
        return Err(HttpParseError::Malformed("invalid HTTP request target"));
    }
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(HttpParseError::Malformed("unsupported HTTP version"));
    }

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut host_seen = false;
    for line in lines {
        if headers.len() >= MAX_HTTP_HEADERS {
            return Err(HttpParseError::HeadersTooLarge);
        }
        if line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(HttpParseError::Malformed(
                "illegal bare CR/LF/NUL in HTTP header",
            ));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpParseError::Malformed("malformed HTTP header line"));
        };
        if !is_valid_header_name(k) {
            return Err(HttpParseError::Malformed("invalid HTTP header name"));
        }
        let val = v.trim_matches(|c| c == ' ' || c == '\t');
        if !is_valid_header_value(val) {
            return Err(HttpParseError::Malformed("invalid HTTP header value"));
        }
        if k.eq_ignore_ascii_case("host") {
            if host_seen {
                return Err(HttpParseError::Malformed("duplicate Host header"));
            }
            if val.is_empty() || val.bytes().any(|b| b <= 0x20 || b == 0x7f) {
                return Err(HttpParseError::Malformed("invalid Host header"));
            }
            host_seen = true;
        }
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpParseError::UnsupportedTransferEncoding);
        }
        if k.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() {
                return Err(HttpParseError::Malformed("duplicate Content-Length header"));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseError::Malformed("invalid Content-Length header"));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| HttpParseError::PayloadTooLarge)?;
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(HttpParseError::PayloadTooLarge);
            }
            content_len = Some(parsed);
        }
        headers.push((k.to_string(), val.to_string()));
    }
    if version == "HTTP/1.1" && !host_seen {
        return Err(HttpParseError::Malformed(
            "missing Host header in HTTP/1.1 request",
        ));
    }

    let expected_len = content_len.unwrap_or(0);
    let body_start = header_end + 4;
    let mut body = buf.get(body_start..).unwrap_or(&[]).to_vec();
    while body.len() < expected_len {
        let need = (expected_len - body.len()).min(tmp.len());
        set_remaining_read_timeout(stream, deadline)?;
        let n = stream
            .read(&mut tmp[..need])
            .map_err(|_| HttpParseError::Io)?;
        if n == 0 {
            return Err(HttpParseError::Malformed("truncated HTTP request body"));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(expected_len);

    Ok(Some(RawHttpRequest {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body,
    }))
}

fn read_http_response(stream: &mut TcpStream) -> std::io::Result<HttpResponse> {
    let deadline = Instant::now() + REQUEST_READ_DEADLINE;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_crlfcrlf(&buf) {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "upstream headers too large",
                ));
            }
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES + 4 {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "upstream headers too large",
            ));
        }
        let remain = (MAX_HTTP_HEADER_BYTES + 4).saturating_sub(buf.len());
        let to_read = remain.min(tmp.len());
        let now = Instant::now();
        if now >= deadline {
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "upstream read deadline exceeded",
            ));
        }
        let _ = stream.set_read_timeout(Some(deadline.saturating_duration_since(now).min(IO_TIMEOUT)));
        let n = stream.read(&mut tmp[..to_read])?;
        if n == 0 {
            return Err(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                "upstream closed before headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_bytes = buf
        .get(..header_end)
        .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidData, "invalid upstream boundary"))?;
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidData, "non-UTF8 upstream"))?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidData, "empty upstream status line"))?;
    if status_line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "invalid upstream status line",
        ));
    }
    let mut status_parts = status_line.split(' ');
    let version = status_parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "invalid upstream HTTP version",
        ));
    }
    let status = status_parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|&code| (100..=599).contains(&code))
        .ok_or_else(|| std::io::Error::new(ErrorKind::InvalidData, "invalid upstream status"))?;

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    for line in lines {
        if headers.len() >= MAX_HTTP_HEADERS {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "too many upstream headers",
            ));
        }
        if line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "invalid upstream header control byte",
            ));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "malformed upstream header",
            ));
        };
        if !is_valid_header_name(k) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "invalid upstream header name",
            ));
        }
        let val = v.trim_matches(|c| c == ' ' || c == '\t');
        if !is_valid_header_value(val) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "invalid upstream header value",
            ));
        }
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                "unsupported upstream transfer-encoding",
            ));
        }
        if k.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "duplicate upstream Content-Length",
                ));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "invalid upstream Content-Length",
                ));
            }
            let parsed = val.parse::<usize>().map_err(|_| {
                std::io::Error::new(ErrorKind::InvalidData, "upstream Content-Length overflow")
            })?;
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "upstream body exceeds maximum size",
                ));
            }
            content_len = Some(parsed);
        }
        headers.push((k.to_string(), val.to_string()));
    }

    let mut body = buf.get(header_end + 4..).unwrap_or(&[]).to_vec();
    if let Some(target) = content_len {
        while body.len() < target {
            let need = (target - body.len()).min(tmp.len());
            let now = Instant::now();
            if now >= deadline {
                return Err(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "upstream body read deadline exceeded",
                ));
            }
            let _ =
                stream.set_read_timeout(Some(deadline.saturating_duration_since(now).min(IO_TIMEOUT)));
            let n = stream.read(&mut tmp[..need])?;
            if n == 0 {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "truncated upstream body",
                ));
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(target);
    } else {
        loop {
            if body.len() > MAX_HTTP_BODY_BYTES {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "upstream body exceeds maximum size",
                ));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "upstream body read deadline exceeded",
                ));
            }
            let _ =
                stream.set_read_timeout(Some(deadline.saturating_duration_since(now).min(IO_TIMEOUT)));
            let to_read = (MAX_HTTP_BODY_BYTES + 1 - body.len()).min(tmp.len());
            let n = stream.read(&mut tmp[..to_read])?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
            if body.len() > MAX_HTTP_BODY_BYTES {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "upstream body exceeds maximum size",
                ));
            }
        }
    }

    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

fn is_hop_by_hop_or_framing_header(k: &str) -> bool {
    k.eq_ignore_ascii_case("connection")
        || k.eq_ignore_ascii_case("keep-alive")
        || k.eq_ignore_ascii_case("proxy-connection")
        || k.eq_ignore_ascii_case("transfer-encoding")
        || k.eq_ignore_ascii_case("content-length")
}

/// Serializes an [`HttpResponse`] after rejecting any CRLF/NUL/control header injection.
fn encode_http_response(resp: &HttpResponse) -> std::io::Result<Vec<u8>> {
    let reason = status_reason(resp.status);
    let mut out = format!("HTTP/1.1 {} {}\r\n", resp.status, reason).into_bytes();
    for (k, v) in &resp.headers {
        if !is_valid_header_name(k) || !is_valid_header_value(v) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                "rejected HTTP response header containing CRLF/NUL/control characters",
            ));
        }
        if is_hop_by_hop_or_framing_header(k) {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("Content-Length: {}\r\n", resp.body.len()).as_bytes());
    out.extend_from_slice(b"Connection: close\r\n\r\n");
    out.extend_from_slice(&resp.body);
    Ok(out)
}

/// Serializes a proxied upstream HTTP/1.1 request after validating method, path, and headers.
fn encode_upstream_request(
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> std::io::Result<Vec<u8>> {
    if !is_valid_http_token(method) || !is_valid_request_target(path) {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "rejected upstream HTTP request line containing invalid characters",
        ));
    }
    let mut out = format!("{method} {path} HTTP/1.1\r\n").into_bytes();
    for (k, v) in headers {
        if !is_valid_header_name(k) || !is_valid_header_value(v) {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                "rejected upstream HTTP request header containing CRLF/NUL/control characters",
            ));
        }
        if is_hop_by_hop_or_framing_header(k) {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if !body.is_empty() {
        out.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    out.extend_from_slice(b"Connection: close\r\n\r\n");
    out.extend_from_slice(body);
    Ok(out)
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) -> std::io::Result<()> {
    let wire = encode_http_response(resp)?;
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    stream.write_all(&wire)?;
    stream.flush()
}

fn json_error_response(status: u16, msg: &str) -> HttpResponse {
    HttpResponse {
        status,
        headers: vec![("Content-Type".into(), "application/json".into())],
        body: format!("{{\"error\":\"{}\"}}", json_escape(msg)).into_bytes(),
    }
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Internal Server Error",
    }
}

fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

// ============================================================================
// SSRF Egress & Route Validation
// ============================================================================

fn is_blocked_metadata_hostname(host_lower: &str) -> bool {
    let h = host_lower.trim_end_matches('.');
    matches!(
        h,
        "metadata"
            | "metadata.google.internal"
            | "metadata.goog"
            | "instance-data"
            | "metadata.azure.internal"
    ) || h.ends_with(".metadata.google.internal")
        || h.ends_with(".metadata.goog")
}

fn is_loopback_hostname(host_lower: &str) -> bool {
    let h = host_lower.trim_end_matches('.');
    h == "localhost" || h.ends_with(".localhost")
}

/// Detects obfuscated numeric IPv4 forms (e.g. `2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`)
/// that do not parse as strict dotted-quad `Ipv4Addr` but may be interpreted as loopback/IMDS
/// by OS resolvers.
fn is_obfuscated_numeric_ipv4(host: &str) -> bool {
    if host.is_empty() || host.parse::<Ipv4Addr>().is_ok() {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && (label.bytes().all(|b| b.is_ascii_digit())
                || label
                    .strip_prefix("0x")
                    .or_else(|| label.strip_prefix("0X"))
                    .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())))
    })
}

fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return IpAddr::V4(mapped);
            }
            let segs = v6.segments();
            if segs[0..6] == [0, 0, 0, 0, 0, 0] && !v6.is_unspecified() && !v6.is_loopback() {
                let v4 = Ipv4Addr::from(((segs[6] as u32) << 16) | (segs[7] as u32));
                return IpAddr::V4(v4);
            }
            IpAddr::V6(v6)
        }
    }
}

/// Returns `true` for IPv4 loopback, IPv6 `::1`, IPv4-mapped `::ffff:127.0.0.0/104`,
/// and IPv4-compatible `::127.0.0.0/104`.
fn is_effective_loopback(ip: IpAddr) -> bool {
    match canonical_ip(ip) {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

/// Returns `true` if `(ip, port)` could reach the local Admin API listener, including via
/// IPv4-mapped/compatible loopback aliases or a wildcard admin bind (`0.0.0.0` / `::`).
fn targets_local_admin_ip(ip: IpAddr, port: u16, admin_bind_addr: Option<SocketAddr>) -> bool {
    let Some(admin) = admin_bind_addr else {
        return false;
    };
    if port != admin.port() {
        return false;
    }
    if admin.ip().is_unspecified() {
        return true;
    }
    if is_effective_loopback(ip) && is_effective_loopback(admin.ip()) {
        return true;
    }
    canonical_ip(ip) == canonical_ip(admin.ip())
}

fn validate_upstream_ipv4(v4: Ipv4Addr, allow_loopback: bool) -> Result<(), &'static str> {
    let [a, b, _, _] = v4.octets();
    if a == 0 {
        return Err("unspecified IPv4 address (0.0.0.0/8) blocked");
    }
    if a == 169 && b == 254 {
        return Err("link-local / cloud metadata IPv4 address (169.254.0.0/16) blocked");
    }
    if v4.is_multicast() || v4.is_broadcast() || a >= 240 {
        return Err("multicast/broadcast/reserved IPv4 address blocked");
    }
    if v4.is_loopback() && !allow_loopback {
        return Err("loopback IPv4 upstream blocked");
    }
    Ok(())
}

fn validate_upstream_ip(ip: IpAddr, allow_loopback: bool) -> Result<(), &'static str> {
    match ip {
        IpAddr::V4(v4) => validate_upstream_ipv4(v4, allow_loopback),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return validate_upstream_ipv4(mapped, allow_loopback);
            }
            if v6.is_unspecified() {
                return Err("unspecified IPv6 address blocked");
            }
            if v6.is_loopback() {
                if !allow_loopback {
                    return Err("loopback IPv6 upstream blocked");
                }
                return Ok(());
            }
            if v6.is_multicast() {
                return Err("multicast IPv6 address blocked");
            }
            let segs = v6.segments();
            // Deprecated IPv4-compatible ::/96 (:: and ::1 already handled above)
            if segs[0..6] == [0, 0, 0, 0, 0, 0] {
                return Err("IPv4-compatible IPv6 address (::/96) blocked");
            }
            // IPv4-translated ::ffff:0:0:0/96 (RFC 2765)
            if segs[0..6] == [0, 0, 0, 0, 0xffff, 0] {
                return Err("IPv4-translated IPv6 address (::ffff:0:0/96) blocked");
            }
            // NAT64 well-known (64:ff9b::/96) and local-use (64:ff9b:1::/48)
            if segs[0] == 0x0064 && segs[1] == 0xff9b {
                return Err("NAT64 IPv6 address (64:ff9b::/96) blocked");
            }
            // Unique local addresses fc00::/7 (includes AWS IPv6 IMDS fd00:ec2::*)
            if (segs[0] & 0xfe00) == 0xfc00 {
                return Err("unique-local IPv6 address (fc00::/7) blocked");
            }
            // Link-local fe80::/10
            if (segs[0] & 0xffc0) == 0xfe80 {
                return Err("link-local IPv6 address (fe80::/10) blocked");
            }
            // Deprecated site-local fec0::/10
            if (segs[0] & 0xffc0) == 0xfec0 {
                return Err("site-local IPv6 address (fec0::/10) blocked");
            }
            Ok(())
        }
    }
}

fn validate_upstream_target(
    upstream: &UpstreamTarget,
    allow_loopback: bool,
    admin_bind_addr: Option<SocketAddr>,
) -> Result<(), &'static str> {
    match upstream {
        UpstreamTarget::Ring { engine, endpoint } => {
            if has_ctrl_or_ws(engine) || has_ctrl_or_ws(endpoint) {
                return Err("invalid control/whitespace character in ring upstream");
            }
            Ok(())
        }
        UpstreamTarget::Tcp { host, port } => {
            if host.is_empty()
                || has_ctrl_or_ws(host)
                || host.contains('/')
                || host.contains('@')
                || host.contains('\\')
                || host.contains('%')
            {
                return Err("invalid host in TCP upstream");
            }
            let host_lower = host.to_ascii_lowercase();
            let host_clean = host_lower.trim_end_matches('.');
            if host_clean.is_empty() {
                return Err("invalid host in TCP upstream");
            }
            if is_blocked_metadata_hostname(host_clean) {
                return Err("cloud metadata hostname blocked");
            }
            if is_obfuscated_numeric_ipv4(host_clean) {
                return Err("obfuscated numeric IPv4 upstream host blocked");
            }
            if is_loopback_hostname(host_clean) {
                if !allow_loopback {
                    return Err("loopback hostname upstream blocked");
                }
                if admin_bind_addr.is_some_and(|a| {
                    a.port() == *port
                        && (a.ip().is_unspecified() || is_effective_loopback(a.ip()))
                }) {
                    return Err("proxying to local admin API port is forbidden");
                }
            }
            if let Ok(ip) = host_clean.parse::<IpAddr>() {
                validate_upstream_ip(ip, allow_loopback)?;
                if targets_local_admin_ip(ip, *port, admin_bind_addr) {
                    return Err("proxying to local admin API port is forbidden");
                }
            }
            Ok(())
        }
    }
}

enum UpstreamConnectError {
    Blocked(&'static str),
    Unreachable,
}

fn connect_validated_upstream(
    host: &str,
    port: u16,
    allow_loopback: bool,
    admin_bind_addr: Option<SocketAddr>,
) -> Result<TcpStream, UpstreamConnectError> {
    let target = UpstreamTarget::Tcp {
        host: host.to_string(),
        port,
    };
    validate_upstream_target(&target, allow_loopback, admin_bind_addr)
        .map_err(UpstreamConnectError::Blocked)?;

    let resolved: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|_| UpstreamConnectError::Unreachable)?
        .collect();
    if resolved.is_empty() {
        return Err(UpstreamConnectError::Unreachable);
    }

    // Validate EVERY resolved IP (prevents DNS rebinding to metadata/loopback/admin).
    for addr in &resolved {
        validate_upstream_ip(addr.ip(), allow_loopback).map_err(UpstreamConnectError::Blocked)?;
        if targets_local_admin_ip(addr.ip(), addr.port(), admin_bind_addr) {
            return Err(UpstreamConnectError::Blocked(
                "proxying to local admin API port is forbidden",
            ));
        }
    }

    let connect_deadline = Instant::now() + CONNECT_TIMEOUT;
    for addr in resolved.into_iter().take(MAX_UPSTREAM_CONNECT_ADDRS) {
        let now = Instant::now();
        if now >= connect_deadline {
            break;
        }
        let remain = connect_deadline.saturating_duration_since(now);
        if let Ok(stream) = TcpStream::connect_timeout(&addr, remain) {
            let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
            return Ok(stream);
        }
    }
    Err(UpstreamConnectError::Unreachable)
}

// ============================================================================
// Listener 1: TCP HTTP Reverse Proxy + Multipass Auth Gate
// ============================================================================

fn run_http_proxy_loop(listener: TcpListener, state: Arc<Mutex<DaemonState>>) {
    let limiter = ConnLimiter::new(MAX_CONCURRENT_PROXY_CONNS);
    for stream in listener.incoming().flatten() {
        let Some(guard) = limiter.try_acquire() else {
            reject_overloaded(stream);
            continue;
        };
        let st = Arc::clone(&state);
        if thread::Builder::new()
            .name("sex-edge-proxy-conn".into())
            .spawn(move || {
                let _conn_guard = guard;
                handle_proxy_connection(stream, st);
            })
            .is_err()
        {
            eprintln!("warning: failed to spawn proxy handler thread");
        }
    }
}

fn handle_proxy_connection(mut stream: TcpStream, state: Arc<Mutex<DaemonState>>) {
    let client_ip = stream
        .peer_addr()
        .map(|a| a.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let raw = match read_http_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return,
        Err(err) => {
            if let Some(resp) = err.to_http_response() {
                let _ = write_http_response(&mut stream, &resp);
            }
            return;
        }
    };
    let host = raw
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default();

    let edge_req = HttpRequest {
        method: raw.method.clone(),
        host,
        sni: None,
        path: raw.path.clone(),
        headers: raw.headers.clone(),
        client_ip,
    };

    let now_ms = now_epoch_ms();
    let (decision, allow_loopback, admin_bind_addr) = {
        let mut guard = lock_state(&state);
        guard.multipass.set_now_ms(now_ms);
        let allow_loopback = guard.allow_loopback_upstreams;
        let admin_bind_addr = guard.admin_bind_addr;
        let DaemonState { engine, multipass, .. } = &mut *guard;
        let d = engine.route_request(&edge_req, Some(multipass), now_ms);
        (d, allow_loopback, admin_bind_addr)
    };

    match decision {
        RouteDecision::AcmeChallenge {
            key_authorization, ..
        } => {
            let resp = HttpResponse {
                status: 200,
                headers: vec![("Content-Type".into(), "text/plain".into())],
                body: key_authorization.into_bytes(),
            };
            let _ = write_http_response(&mut stream, &resp);
        }
        RouteDecision::Rejected { status, reason } => {
            let resp = json_error_response(status, &reason);
            let _ = write_http_response(&mut stream, &resp);
        }
        RouteDecision::Proxy(proxied) => match proxied.upstream {
            UpstreamTarget::Tcp { host, port } => {
                let mut upstream = match connect_validated_upstream(
                    &host,
                    port,
                    allow_loopback,
                    admin_bind_addr,
                ) {
                        Ok(s) => s,
                        Err(UpstreamConnectError::Blocked(reason)) => {
                            let resp = json_error_response(403, reason);
                            let _ = write_http_response(&mut stream, &resp);
                            return;
                        }
                        Err(UpstreamConnectError::Unreachable) => {
                            let resp = json_error_response(502, "upstream unreachable");
                            let _ = write_http_response(&mut stream, &resp);
                            return;
                        }
                    };
                let Ok(req_wire) = encode_upstream_request(
                    &proxied.method,
                    &proxied.path,
                    &proxied.headers,
                    &raw.body,
                ) else {
                    let resp = json_error_response(502, "invalid upstream request headers");
                    let _ = write_http_response(&mut stream, &resp);
                    return;
                };

                if upstream.write_all(&req_wire).is_err() {
                    let resp = json_error_response(502, "failed writing to upstream");
                    let _ = write_http_response(&mut stream, &resp);
                    return;
                }
                let Ok(mut resp) = read_http_response(&mut upstream) else {
                    let err_resp = json_error_response(502, "invalid upstream response");
                    let _ = write_http_response(&mut stream, &err_resp);
                    return;
                };
                {
                    let guard = lock_state(&state);
                    guard.engine.transform_response(&proxied.route_id, &mut resp);
                }
                if write_http_response(&mut stream, &resp).is_err() {
                    let fallback = json_error_response(502, "upstream returned invalid headers");
                    let _ = write_http_response(&mut stream, &fallback);
                }
            }
            UpstreamTarget::Ring { engine, endpoint } => {
                let msg = format!(
                    "SASOS ring://{engine}/{endpoint} requires native SexOS kernel"
                );
                let resp = json_error_response(502, &msg);
                let _ = write_http_response(&mut stream, &resp);
            }
        },
    }
}

// ============================================================================
// Listener 2: Admin JSON API (Headscale + DNS + Routes + Multipass)
// ============================================================================

fn run_admin_loop(listener: TcpListener, state: Arc<Mutex<DaemonState>>) {
    let limiter = ConnLimiter::new(MAX_CONCURRENT_ADMIN_CONNS);
    for stream in listener.incoming().flatten() {
        let Some(guard) = limiter.try_acquire() else {
            reject_overloaded(stream);
            continue;
        };
        let st = Arc::clone(&state);
        if thread::Builder::new()
            .name("sex-edge-admin-conn".into())
            .spawn(move || {
                let _conn_guard = guard;
                handle_admin_connection(stream, st);
            })
            .is_err()
        {
            eprintln!("warning: failed to spawn admin handler thread");
        }
    }
}

fn handle_admin_connection(mut stream: TcpStream, state: Arc<Mutex<DaemonState>>) {
    let raw = match read_http_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return,
        Err(err) => {
            if let Some(resp) = err.to_http_response() {
                let _ = write_http_response(&mut stream, &resp);
            }
            return;
        }
    };
    let body_str = String::from_utf8_lossy(&raw.body);
    let now_ms = now_epoch_ms();
    let api_resp = dispatch_admin(
        &state,
        &raw.method,
        &raw.path,
        &raw.headers,
        &body_str,
        now_ms,
    );
    let mut headers = vec![("Content-Type".into(), api_resp.content_type.into())];
    if api_resp.status == 401 {
        headers.push((
            "WWW-Authenticate".into(),
            format!("Bearer realm=\"{ADMIN_REALM}\""),
        ));
    }
    let http_resp = HttpResponse {
        status: api_resp.status,
        headers,
        body: api_resp.body.into_bytes(),
    };
    let _ = write_http_response(&mut stream, &http_resp);
}

fn admin_err_json(status: u16, message: &str) -> AdminApiResponse {
    AdminApiResponse {
        status,
        content_type: "application/json",
        body: format!("{{\"error\":\"{}\"}}", json_escape(message)),
    }
}

fn dispatch_admin(
    state: &Arc<Mutex<DaemonState>>,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &str,
    now_ms: u64,
) -> AdminApiResponse {
    let clean_path = path.split('?').next().unwrap_or(path).trim_end_matches('/');

    // Minimal non-sensitive liveness probe is the ONLY unauthenticated endpoint.
    if method == "GET" && clean_path == "/healthz" {
        return AdminApiResponse::ok_json("{\"status\":\"ok\"}".to_string());
    }

    let mut guard = lock_state(state);
    if !guard.verify_admin_headers(headers) {
        return admin_err_json(401, "unauthorized");
    }

    guard.multipass.set_now_ms(now_ms);

    if path.starts_with("/api/v1/tailnet/") {
        return guard
            .engine
            .coord
            .handle_admin_request(method, path, body, now_ms);
    }

    match (method, clean_path) {
        ("GET", "/health") => AdminApiResponse::ok_json(format!(
            "{{\"status\":\"ok\",\"routes\":{},\"tailnet_nodes\":{},\"mdns_services\":{},\"derp_clients\":{},\"rustdesk_peers\":{}}}",
            guard.engine.router.routes().len(),
            guard.engine.coord.nodes().len(),
            guard.engine.mdns.services().len(),
            guard.engine.derp.client_count(),
            guard.engine.rustdesk.hbbs.peer_count(),
        )),
        ("GET", "/api/v1/routes") => {
            let items: Vec<String> = guard
                .engine
                .router
                .routes()
                .iter()
                .map(|r| {
                    let up = r.upstream.to_string();
                    format!(
                        "{{\"id\":\"{}\",\"host\":\"{}\",\"path_prefix\":\"{}\",\"upstream\":\"{}\"}}",
                        json_escape(&r.id),
                        json_escape(&r.host),
                        json_escape(&r.path_prefix),
                        json_escape(&up),
                    )
                })
                .collect();
            AdminApiResponse::ok_json(format!("{{\"routes\":[{}]}}", items.join(",")))
        }
        ("POST", "/api/v1/routes") => {
            let Some(id) = extract_json_str(body, "id") else {
                return admin_err_json(400, "missing id");
            };
            let Some(host) = extract_json_str(body, "host") else {
                return admin_err_json(400, "missing host");
            };
            let Some(up_str) = extract_json_str(body, "upstream") else {
                return admin_err_json(400, "missing upstream");
            };
            if id.is_empty() {
                return admin_err_json(400, "empty id");
            }
            if host.is_empty() || has_ctrl_or_ws(&host) {
                return admin_err_json(400, "invalid host");
            }
            let Ok(upstream) = UpstreamTarget::parse(&up_str) else {
                return admin_err_json(400, "invalid upstream");
            };
            if let Err(reason) = validate_upstream_target(
                &upstream,
                guard.allow_loopback_upstreams,
                guard.admin_bind_addr,
            ) {
                return admin_err_json(403, reason);
            }
            let mut rule = RouteRule::new(id.clone(), host.clone(), upstream);
            rule.tls_mode = TlsMode::Plain;
            if let Some(policy) = extract_json_str(body, "shibari_policy") {
                rule.auth = AuthMode::Shibari {
                    policy,
                    required_scope: extract_json_str(body, "required_scope"),
                };
            }
            match guard.engine.router.add_route(rule) {
                Ok(()) => AdminApiResponse::created_json(format!(
                    "{{\"id\":\"{}\",\"host\":\"{}\"}}",
                    json_escape(&id),
                    json_escape(&host),
                )),
                Err(e) => admin_err_json(400, &format!("{e:?}")),
            }
        }
        ("DELETE", p) if p.starts_with("/api/v1/routes/") => {
            let id = p.strip_prefix("/api/v1/routes/").unwrap_or("");
            if guard.engine.router.remove_route(id) {
                AdminApiResponse::ok_json(format!(
                    "{{\"deleted\":true,\"id\":\"{}\"}}",
                    json_escape(id)
                ))
            } else {
                admin_err_json(404, "route not found")
            }
        }
        ("POST", "/api/v1/dns/zones") => {
            let Some(name) = extract_json_str(body, "name") else {
                return admin_err_json(400, "missing name");
            };
            if name.is_empty() || has_ctrl_or_ws(&name) {
                return admin_err_json(400, "invalid dns zone name");
            }
            let Some(ip_str) = extract_json_str(body, "ipv4") else {
                return admin_err_json(400, "missing ipv4");
            };
            let Ok(ip) = ip_str.parse::<Ipv4Addr>() else {
                return admin_err_json(400, "invalid ipv4");
            };
            guard
                .engine
                .dns
                .zones
                .add_a(ZoneScope::Lan, &name, ip.octets(), 120);
            AdminApiResponse::created_json(format!(
                "{{\"added\":true,\"name\":\"{}\",\"ipv4\":\"{ip}\"}}",
                json_escape(&name)
            ))
        }
        ("GET", "/api/v1/dns/stats") => AdminApiResponse::ok_json(format!(
            "{{\"total_queries\":{},\"blocked_queries\":{},\"cached_queries\":{},\"mdns_services\":{}}}",
            guard.engine.dns.telemetry.total_queries(),
            guard.engine.dns.telemetry.blocked_queries(),
            guard.engine.dns.telemetry.cached_queries(),
            guard.engine.mdns.services().len(),
        )),
        ("POST", "/api/v1/auth/session") => {
            let subject = extract_json_str(body, "subject").unwrap_or_else(|| "admin".into());
            let policy = extract_json_str(body, "policy").unwrap_or_else(|| "*".into());
            if subject.trim().is_empty()
                || policy.trim().is_empty()
                || subject.contains('|')
                || policy.contains('|')
                || has_ctrl_char(&subject)
                || has_ctrl_char(&policy)
            {
                return admin_err_json(400, "invalid subject or policy");
            }
            let role = match extract_json_str(body, "role") {
                Some(r) => match MultipassRole::parse(&r) {
                    Some(parsed) => parsed,
                    None => return admin_err_json(400, "invalid role"),
                },
                None => MultipassRole::Member,
            };
            let seq = guard.next_session_seq;
            guard.next_session_seq = guard.next_session_seq.saturating_add(1);
            let token = guard.multipass.mint_session(
                &format!("sess-{now_ms}-{seq}"),
                &subject,
                role,
                &policy,
                &["*"],
                now_ms.saturating_add(3_600_000),
            );
            AdminApiResponse::created_json(format!("{{\"token\":\"{}\"}}", json_escape(&token)))
        }
        ("POST", "/api/v1/auth/app-token") => {
            let user = extract_json_str(body, "user").unwrap_or_else(|| "admin".into());
            let device = extract_json_str(body, "device_id").unwrap_or_else(|| "device-1".into());
            let policy = extract_json_str(body, "policy").unwrap_or_else(|| "media".into());
            if user.trim().is_empty()
                || device.trim().is_empty()
                || policy.trim().is_empty()
                || user.contains('|')
                || device.contains('|')
                || policy.contains('|')
                || has_ctrl_char(&user)
                || has_ctrl_char(&device)
                || has_ctrl_char(&policy)
            {
                return admin_err_json(400, "invalid app-token parameters");
            }
            let app = match extract_json_str(body, "app") {
                None => AppClientKind::Jellyfin,
                Some(a) => match a.trim().to_ascii_lowercase().as_str() {
                    "jellyfin" => AppClientKind::Jellyfin,
                    "subsonic" => AppClientKind::Subsonic,
                    "immich" => AppClientKind::Immich,
                    "s3" => AppClientKind::S3,
                    "dav" => AppClientKind::Dav,
                    _ => return admin_err_json(400, "invalid app client kind"),
                },
            };
            let (id, token) = guard
                .multipass
                .issue_app_token(user, device, app, policy, vec![], None);
            AdminApiResponse::created_json(format!(
                "{{\"token_id\":\"{}\",\"token\":\"{}\"}}",
                json_escape(&id),
                json_escape(&token),
            ))
        }
        _ => admin_err_json(404, "unknown admin endpoint"),
    }
}

// ============================================================================
// Listener 3: UDP DNS + mDNS (*.zima.lan) Listener
// ============================================================================

fn run_dns_loop(socket: UdpSocket, state: Arc<Mutex<DaemonState>>) {
    let mut buf = [0u8; 4096];
    loop {
        match socket.recv_from(&mut buf) {
            Ok((len, peer)) => {
                let packet = &buf[..len];
                let reply = handle_dns_packet(&state, packet, now_epoch_ms());
                if let Some(wire) = reply {
                    let _ = socket.send_to(&wire, peer);
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {
                continue;
            }
            Err(_) => break,
        }
    }
}

fn handle_dns_packet(state: &Arc<Mutex<DaemonState>>, wire: &[u8], now_ms: u64) -> Option<Vec<u8>> {
    let mut guard = lock_state(state);
    // Try mDNS responder first for `*.zima.lan` DNS-SD / host queries.
    if let Ok(Some(mdns_resp)) = guard.engine.mdns.handle_query(wire) {
        return Some(mdns_resp.wire);
    }
    match guard.engine.handle_dns_query(wire, ZoneScope::Lan, now_ms) {
        Ok(DnsOutcome::Respond { wire, .. }) => Some(wire),
        _ => None,
    }
}

// ============================================================================
// Safe JSON Escaping & Top-Level Object String Extraction
// ============================================================================

/// Escapes `"`, `\`, `\b`, `\f`, `\n`, `\r`, `\t`, and all `< 0x20` ASCII control
/// characters (`\u00XX`) so untrusted input can never break out of a JSON string literal.
fn json_escape(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn skip_json_ws(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while matches!(chars.peek(), Some(' ' | '\t' | '\r' | '\n')) {
        chars.next();
    }
}

fn parse_json_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<String> {
    if chars.next()? != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => {
                let esc = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut code: u32 = 0;
                        for _ in 0..4 {
                            let h = chars.next()?;
                            let digit = h.to_digit(16)?;
                            code = (code << 4) | digit;
                        }
                        if let Some(decoded) = char::from_u32(code) {
                            out.push(decoded);
                        } else {
                            out.push('\u{FFFD}');
                        }
                    }
                    other => out.push(other),
                }
            }
            c => out.push(c),
        }
    }
    None
}

fn skip_json_value(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<()> {
    skip_json_ws(chars);
    match *chars.peek()? {
        '"' => {
            let _ = parse_json_string(chars)?;
            Some(())
        }
        '{' | '[' => {
            let mut depth = 0usize;
            while let Some(&ch) = chars.peek() {
                match ch {
                    '"' => {
                        let _ = parse_json_string(chars)?;
                    }
                    '{' | '[' => {
                        chars.next();
                        depth += 1;
                    }
                    '}' | ']' => {
                        chars.next();
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return Some(());
                        }
                    }
                    _ => {
                        chars.next();
                    }
                }
            }
            None
        }
        _ => {
            while let Some(&ch) = chars.peek() {
                if matches!(ch, ',' | '}' | ']' | ' ' | '\t' | '\r' | '\n') {
                    break;
                }
                chars.next();
            }
            Some(())
        }
    }
}

/// Extracts a top-level string field `key` from a JSON object without matching keys embedded
/// inside string values or nested objects.
fn extract_json_str(body: &str, key: &str) -> Option<String> {
    let mut chars = body.chars().peekable();
    skip_json_ws(&mut chars);
    if chars.next()? != '{' {
        return None;
    }
    loop {
        skip_json_ws(&mut chars);
        match chars.peek()? {
            '}' => return None,
            '"' => {
                let field = parse_json_string(&mut chars)?;
                skip_json_ws(&mut chars);
                if chars.next()? != ':' {
                    return None;
                }
                skip_json_ws(&mut chars);
                if field == key && chars.peek() == Some(&'"') {
                    return parse_json_string(&mut chars);
                }
                skip_json_value(&mut chars)?;
                skip_json_ws(&mut chars);
                match chars.peek() {
                    Some(',') => {
                        chars.next();
                    }
                    Some('}') => return None,
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

// ============================================================================
// End-to-End Daemon & Security Regression Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use sex_edge::dns::{DnsMessage, RData, RecordType};
    use sex_edge::router::HtmlCssTransform;
    use std::net::SocketAddr;

    const TEST_ADMIN_TOKEN: &str = "adm_9f8e7d6c5b4a39281716151413121110";
    const TEST_MULTIPASS_SECRET: &str = "mp_test_secret_material_0123456789abcdef";
    const TEST_RUSTDESK_KEY: [u8; 32] = [0x71u8; 32];
    const TEST_DERP_KEY: [u8; 32] = [0x82u8; 32];
    const TEST_TURN_NONCE: &str = "test-turn-nonce-9f8e7d6c";

    fn send_http(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        resp
    }

    fn make_test_state(admin_token: Option<&str>, allow_loopback: bool) -> Arc<Mutex<DaemonState>> {
        Arc::new(Mutex::new(
            DaemonState::new(
                Ipv4Addr::new(192, 168, 1, 50),
                TEST_MULTIPASS_SECRET,
                admin_token,
                TEST_RUSTDESK_KEY,
                TEST_DERP_KEY,
                TEST_TURN_NONCE,
                allow_loopback,
            )
            .unwrap(),
        ))
    }

    #[test]
    fn cli_defaults_admin_to_loopback_and_has_no_hardcoded_secrets() {
        let args: Vec<String> = ["sex-edge", "serve"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let cfg = parse_cli(&args).unwrap().unwrap();
        assert_eq!(cfg.http_bind, "0.0.0.0:8081");
        assert_eq!(cfg.dns_bind, "0.0.0.0:5353");
        assert_eq!(cfg.admin_bind, "127.0.0.1:8082");
        assert!(cfg.admin_token.is_none());
        assert!(cfg.multipass_secret.is_none());
        assert!(cfg.rustdesk_key.is_none());
        assert!(!cfg.allow_loopback_upstreams);

        // Resolving runtime secrets generates distinct 256-bit OS CSPRNG values — never static.
        let s1 = RuntimeSecrets::resolve(&cfg).unwrap();
        let s2 = RuntimeSecrets::resolve(&cfg).unwrap();
        assert_eq!(s1.admin_token.len(), 64);
        assert_eq!(s1.multipass_secret.len(), 64);
        assert_ne!(s1.multipass_secret, "sex-edge-dev-multipass-secret");
        assert_ne!(s1.rustdesk_key, [0x5au8; 32]);
        assert_ne!(s1.rustdesk_key, [0u8; 32]);
        assert_ne!(s1.derp_private_key, [0x42u8; 32]);
        assert_ne!(s1.admin_token, s2.admin_token);
        assert_ne!(s1.multipass_secret, s2.multipass_secret);
        assert_ne!(s1.rustdesk_key, s2.rustdesk_key);
    }

    #[test]
    fn cli_parses_serve_flags_with_colon_ports_and_env_overrides() {
        let args: Vec<String> = [
            "sex-edge",
            "serve",
            "--http",
            ":8081",
            "--dns",
            ":5353",
            "--admin",
            ":8082",
            "--admin-token",
            TEST_ADMIN_TOKEN,
            "--multipass-secret",
            TEST_MULTIPASS_SECRET,
            "--rustdesk-key",
            "1111111111111111111111111111111111111111111111111111111111111111",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_cli(&args).unwrap().unwrap();
        assert_eq!(cfg.http_bind, "0.0.0.0:8081");
        assert_eq!(cfg.dns_bind, "0.0.0.0:5353");
        assert_eq!(cfg.admin_bind, "0.0.0.0:8082");
        assert_eq!(cfg.admin_token.as_deref(), Some(TEST_ADMIN_TOKEN));
        assert_eq!(cfg.multipass_secret.as_deref(), Some(TEST_MULTIPASS_SECRET));
        assert_eq!(cfg.rustdesk_key, Some([0x11u8; 32]));

        // Env opt-in works when CLI flags are omitted.
        let bare_args: Vec<String> = ["sex-edge", "serve"].iter().map(|s| s.to_string()).collect();
        let env_cfg = parse_cli_with_env(&bare_args, |k| match k {
            "SEX_EDGE_ADMIN_BIND" => Some("127.0.0.1:9082".into()),
            "SEX_EDGE_ADMIN_TOKEN" => Some(TEST_ADMIN_TOKEN.into()),
            "SEX_EDGE_MULTIPASS_SECRET" => Some(TEST_MULTIPASS_SECRET.into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        assert_eq!(env_cfg.admin_bind, "127.0.0.1:9082");
        assert_eq!(env_cfg.admin_token.as_deref(), Some(TEST_ADMIN_TOKEN));

        // Empty env secrets fail closed.
        for (env_k, env_v) in [
            ("SEX_EDGE_ADMIN_TOKEN", ""),
            ("SEX_EDGE_ADMIN_TOKEN", "   "),
            ("SEX_EDGE_MULTIPASS_SECRET", ""),
            ("SEX_EDGE_MULTIPASS_SECRET", " \t "),
        ] {
            let res = parse_cli_with_env(&bare_args, |k| {
                if k == env_k {
                    Some(env_v.into())
                } else {
                    None
                }
            });
            assert!(
                res.is_err(),
                "{env_k}={env_v:?} must fail closed"
            );
        }

        // Empty secrets / all-zero rustdesk key are rejected.
        let bad_args: Vec<String> = ["sex-edge", "serve", "--admin-token", "   "]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(parse_cli(&bad_args).is_err());

        let zero_key_args: Vec<String> = [
            "sex-edge",
            "serve",
            "--rustdesk-key",
            "0000000000000000000000000000000000000000000000000000000000000000",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(parse_cli(&zero_key_args).is_err());
    }

    #[test]
    fn admin_api_rejects_unauth_wrong_token_and_fails_closed_when_unconfigured() {
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), false);
        let now = now_epoch_ms();

        // /healthz returns minimal liveness without auth (no sensitive counts).
        let hz = dispatch_admin(&state, "GET", "/healthz", &[], "", now);
        assert_eq!(hz.status, 200);
        assert_eq!(hz.body, "{\"status\":\"ok\"}");

        // All real admin endpoints MUST return 401 when unauthenticated.
        let endpoints = [
            ("GET", "/health", ""),
            ("GET", "/api/v1/routes", ""),
            (
                "POST",
                "/api/v1/routes",
                r#"{"id":"r1","host":"evil.lan","upstream":"tcp://192.168.1.5:80"}"#,
            ),
            (
                "POST",
                "/api/v1/dns/zones",
                r#"{"name":"bank.lan","ipv4":"192.168.1.66"}"#,
            ),
            ("POST", "/api/v1/auth/session", r#"{"subject":"root","role":"admin"}"#),
            ("POST", "/api/v1/auth/app-token", r#"{"user":"root"}"#),
            ("POST", "/api/v1/tailnet/nodes", r#"{"tailnet":"primary","name":"rogue","user":"x"}"#),
            ("GET", "/api/v1/nonexistent", ""),
        ];
        for (method, path, body) in endpoints {
            let unauth = dispatch_admin(&state, method, path, &[], body, now);
            assert_eq!(unauth.status, 401, "{method} {path} must reject missing token");

            let wrong_same_len = dispatch_admin(
                &state,
                method,
                path,
                &[(
                    "Authorization".into(),
                    format!("Bearer {}", "x".repeat(TEST_ADMIN_TOKEN.len())),
                )],
                body,
                now,
            );
            assert_eq!(wrong_same_len.status, 401, "{method} {path} must reject wrong token");

            let wrong_short = dispatch_admin(
                &state,
                method,
                path,
                &[("Authorization".into(), "Bearer short".into())],
                body,
                now,
            );
            assert_eq!(wrong_short.status, 401, "{method} {path} must reject short wrong token");

            // Duplicate Authorization header smuggling MUST be rejected.
            let dup = dispatch_admin(
                &state,
                method,
                path,
                &[
                    ("Authorization".into(), format!("Bearer {TEST_ADMIN_TOKEN}")),
                    ("Authorization".into(), "Bearer extra".into()),
                ],
                body,
                now,
            );
            assert_eq!(dup.status, 401, "{method} {path} must reject duplicate auth headers");
        }

        // Valid bearer token succeeds on /health.
        let authed = dispatch_admin(
            &state,
            "GET",
            "/health",
            &[("Authorization".into(), format!("Bearer {TEST_ADMIN_TOKEN}"))],
            "",
            now,
        );
        assert_eq!(authed.status, 200);
        assert!(authed.body.contains("\"routes\":0"));

        // Fail-closed when no admin token is configured (admin_token = None).
        let unconfigured = make_test_state(None, false);
        let res = dispatch_admin(
            &unconfigured,
            "GET",
            "/health",
            &[("Authorization".into(), format!("Bearer {TEST_ADMIN_TOKEN}"))],
            "",
            now,
        );
        assert_eq!(res.status, 401, "unconfigured admin token must fail closed");
    }

    #[test]
    fn crlf_and_nul_header_injection_rejected_on_encode_and_parse() {
        // Response header CRLF / LF / NUL injection rejected by encode_http_response.
        for (k, v) in [
            ("X-Evil", "ok\r\nSet-Cookie: pwn=1"),
            ("X-Evil", "ok\nSet-Cookie: pwn=1"),
            ("X-Evil", "ok\rSet-Cookie: pwn=1"),
            ("X-Evil", "ok\0null"),
            ("X-Evil\r\nInjected", "val"),
            ("X-Bad Name", "val"),
            ("", "val"),
        ] {
            let resp = HttpResponse {
                status: 200,
                headers: vec![(k.into(), v.into())],
                body: b"hi".to_vec(),
            };
            assert!(
                encode_http_response(&resp).is_err(),
                "must reject invalid response header ({k:?}, {v:?})"
            );
        }

        // Upstream request line & header CRLF / NUL injection rejected by encode_upstream_request.
        assert!(encode_upstream_request("GET\r\nEvil", "/", &[], b"").is_err());
        assert!(encode_upstream_request("GET", "/ok\r\nX-Injected: 1", &[], b"").is_err());
        assert!(encode_upstream_request("GET", "/ok HTTP/1.1", &[], b"").is_err());
        assert!(encode_upstream_request(
            "GET",
            "/",
            &[("X-Test".into(), "foo\r\nX-Smuggled: bar".into())],
            b""
        )
        .is_err());
        assert!(encode_upstream_request(
            "GET",
            "/",
            &[("X-Test".into(), "foo\0bar".into())],
            b""
        )
        .is_err());

        // Live TCP listener rejects bare LF header injection & CL-CL / TE smuggling with 400/501.
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), false);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = Arc::clone(&state);
        thread::spawn(move || run_admin_loop(listener, st));

        let bare_lf = send_http(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: localhost\r\nX-Test: a\nX-Evil: b\r\n\r\n",
        );
        assert!(
            bare_lf.starts_with("HTTP/1.1 400 Bad Request"),
            "bare LF header must be rejected with 400, got: {bare_lf}"
        );

        let dup_cl = send_http(
            addr,
            "POST /healthz HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nContent-Length: 4\r\n\r\nabcd",
        );
        assert!(
            dup_cl.starts_with("HTTP/1.1 400 Bad Request"),
            "duplicate Content-Length must be rejected with 400, got: {dup_cl}"
        );

        let te = send_http(
            addr,
            "POST /healthz HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert!(
            te.starts_with("HTTP/1.1 501 Not Implemented"),
            "Transfer-Encoding smuggling must be rejected with 501, got: {te}"
        );

        // [P1-1] Duplicate Host, whitespace Host, empty Host, and missing HTTP/1.1 Host -> 400.
        let dup_host = send_http(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: public\r\nHost: internal\r\n\r\n",
        );
        assert!(
            dup_host.starts_with("HTTP/1.1 400 Bad Request"),
            "duplicate Host header must return 400, got: {dup_host}"
        );

        let ws_host = send_http(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: bad host\r\n\r\n",
        );
        assert!(
            ws_host.starts_with("HTTP/1.1 400 Bad Request"),
            "whitespace Host header must return 400, got: {ws_host}"
        );

        let empty_host = send_http(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: \r\n\r\n",
        );
        assert!(
            empty_host.starts_with("HTTP/1.1 400 Bad Request"),
            "empty Host header must return 400, got: {empty_host}"
        );

        let missing_host = send_http(
            addr,
            "GET /healthz HTTP/1.1\r\n\r\n",
        );
        assert!(
            missing_host.starts_with("HTTP/1.1 400 Bad Request"),
            "missing HTTP/1.1 Host header must return 400, got: {missing_host}"
        );
    }

    #[test]
    fn json_escape_handles_quotes_backslashes_newlines_and_control_chars() {
        let evil = "a\"b\\c\nd\re\tf\x00g\x08h\x0ci\x1fj";
        let escaped = json_escape(evil);
        assert_eq!(escaped, r#"a\"b\\c\nd\re\tf\u0000g\bh\fi\u001fj"#);

        // Round-trip through extract_json_str and dispatch_admin without JSON breakout.
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), false);
        let auth = vec![("Authorization".into(), format!("Bearer {TEST_ADMIN_TOKEN}"))];
        let body = r#"{"id":"r1\",\"admin\":true,\"x\":\"\\n\u0000","host":"safe.zima.lan","upstream":"tcp://192.168.1.50:8080"}"#;
        let resp = dispatch_admin(&state, "POST", "/api/v1/routes", &auth, body, now_epoch_ms());
        assert_eq!(resp.status, 201, "resp={:?}", resp);
        // Ensure the response JSON contains escaped quotes and \u0000, NOT an injected top-level field.
        assert!(resp.body.contains(r#"\u0000"#), "body={}", resp.body);
        assert!(
            !resp.body.contains(r#","admin":true"#),
            "JSON breakout detected in body: {}",
            resp.body
        );
        assert_eq!(
            extract_json_str(&resp.body, "host").as_deref(),
            Some("safe.zima.lan")
        );
        assert!(
            extract_json_str(&resp.body, "admin").is_none(),
            "injected field must not exist at top level"
        );

        // GET /api/v1/routes & POST /api/v1/dns/zones also properly escape special chars.
        let list = dispatch_admin(&state, "GET", "/api/v1/routes", &auth, "", now_epoch_ms());
        assert_eq!(list.status, 200);
        assert!(list.body.contains(r#"\u0000"#));
        assert!(!list.body.contains(r#","admin":true"#));

        let dns_resp = dispatch_admin(
            &state,
            "POST",
            "/api/v1/dns/zones",
            &auth,
            r#"{"name":"bad\",\"pwn\":true","ipv4":"192.168.1.77"}"#,
            now_epoch_ms(),
        );
        assert_eq!(dns_resp.status, 201);
        assert!(!dns_resp.body.contains(r#","pwn":true"#));
        assert!(extract_json_str(&dns_resp.body, "pwn").is_none());

        // Session mint rejects pipe claim smuggling and produces unique tokens.
        let smuggled = dispatch_admin(
            &state,
            "POST",
            "/api/v1/auth/session",
            &auth,
            r#"{"subject":"eve|admin","policy":"media"}"#,
            now_epoch_ms(),
        );
        assert_eq!(smuggled.status, 400);

        let s_ok = dispatch_admin(
            &state,
            "POST",
            "/api/v1/auth/session",
            &auth,
            r#"{"subject":"alice","policy":"media","role":"member"}"#,
            now_epoch_ms(),
        );
        assert_eq!(s_ok.status, 201);
        assert!(extract_json_str(&s_ok.body, "token").is_some());

        // [P1-3] Reject empty/whitespace claims, pipe chars in app-token, and unrecognized role/app.
        for bad_session in [
            r#"{"subject":"","policy":"media"}"#,
            r#"{"subject":"   ","policy":"media"}"#,
            r#"{"subject":"alice","policy":""}"#,
            r#"{"subject":"alice","policy":"  "}"#,
            r#"{"subject":"alice","policy":"media","role":"superadmin"}"#,
            r#"{"subject":"alice","policy":"media","role":""}"#,
        ] {
            let r = dispatch_admin(
                &state,
                "POST",
                "/api/v1/auth/session",
                &auth,
                bad_session,
                now_epoch_ms(),
            );
            assert_eq!(
                r.status, 400,
                "session body {bad_session} must return 400, got {r:?}"
            );
        }

        for bad_app in [
            r#"{"user":"","device_id":"d1","policy":"media"}"#,
            r#"{"user":"   ","device_id":"d1","policy":"media"}"#,
            r#"{"user":"alice","device_id":" ","policy":"media"}"#,
            r#"{"user":"alice","device_id":"d1","policy":" "}"#,
            r#"{"user":"alice|admin","device_id":"d1","policy":"media"}"#,
            r#"{"user":"alice","device_id":"d1|x","policy":"media"}"#,
            r#"{"user":"alice","device_id":"d1","policy":"media|*"}"#,
            r#"{"user":"alice","device_id":"d1","policy":"media","app":"unknown-client"}"#,
        ] {
            let r = dispatch_admin(
                &state,
                "POST",
                "/api/v1/auth/app-token",
                &auth,
                bad_app,
                now_epoch_ms(),
            );
            assert_eq!(
                r.status, 400,
                "app-token body {bad_app} must return 400, got {r:?}"
            );
        }

        let app_ok = dispatch_admin(
            &state,
            "POST",
            "/api/v1/auth/app-token",
            &auth,
            r#"{"user":"alice","device_id":"dev-1","policy":"media","app":"jellyfin"}"#,
            now_epoch_ms(),
        );
        assert_eq!(app_ok.status, 201);
        assert!(extract_json_str(&app_ok.body, "token").is_some());
    }

    #[test]
    fn conn_limiter_enforces_cap_and_releases_on_drop() {
        let limiter = ConnLimiter::new(2);
        let g1 = limiter.try_acquire();
        let g2 = limiter.try_acquire();
        assert!(g1.is_some());
        assert!(g2.is_some());
        assert!(limiter.try_acquire().is_none(), "must reject above cap");
        drop(g1);
        assert!(limiter.try_acquire().is_some(), "must release slot on drop");
    }

    #[test]
    fn bounded_http_header_and_body_caps_enforced() {
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), false);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let st = Arc::clone(&state);
        thread::spawn(move || run_admin_loop(listener, st));

        // Oversized headers (> 64 KiB) rejected with 431.
        let huge_header = format!(
            "GET /healthz HTTP/1.1\r\nHost: localhost\r\nX-Pad: {}\r\n\r\n",
            "A".repeat(MAX_HTTP_HEADER_BYTES + 1024)
        );
        let resp_431 = send_http(addr, &huge_header);
        assert!(
            resp_431.starts_with("HTTP/1.1 431 Request Header Fields Too Large"),
            "oversized headers must return 431, got: {resp_431}"
        );

        // Excess header count (> MAX_HTTP_HEADERS) rejected with 431.
        let mut many_headers = String::from("GET /healthz HTTP/1.1\r\nHost: localhost\r\n");
        for i in 0..=MAX_HTTP_HEADERS {
            many_headers.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many_headers.push_str("\r\n");
        let resp_many = send_http(addr, &many_headers);
        assert!(
            resp_many.starts_with("HTTP/1.1 431 Request Header Fields Too Large"),
            "excess header count must return 431, got: {resp_many}"
        );

        // Oversized Content-Length (> MAX_HTTP_BODY_BYTES) rejected with 413 without reading body.
        let huge_cl = format!(
            "POST /healthz HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            MAX_HTTP_BODY_BYTES + 1
        );
        let resp_413 = send_http(addr, &huge_cl);
        assert!(
            resp_413.starts_with("HTTP/1.1 413 Payload Too Large"),
            "oversized Content-Length must return 413, got: {resp_413}"
        );
    }

    #[test]
    fn ssrf_blocks_metadata_link_local_obfuscated_and_loopback_upstreams() {
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), false);
        let auth = vec![("Authorization".into(), format!("Bearer {TEST_ADMIN_TOKEN}"))];
        let now = now_epoch_ms();

        for blocked_upstream in [
            "tcp://169.254.169.254:80",
            "tcp://169.254.169.254.:80",
            "tcp://[::ffff:169.254.169.254]:80",
            "tcp://[::169.254.169.254]:80",
            "tcp://[::ffff:0:169.254.169.254]:80",
            "tcp://[64:ff9b::169.254.169.254]:80",
            "tcp://[fc00::1]:80",
            "tcp://[fd00:ec2::253]:80",
            "tcp://[fd00:ec2::254]:80",
            "tcp://[fe80::1]:80",
            "tcp://[fe80::1%en0]:80",
            "tcp://[fec0::1]:80",
            "tcp://metadata.google.internal:80",
            "tcp://metadata.google.internal.:80",
            "tcp://0.0.0.0:8082",
            "tcp://[::]:8082",
            "tcp://127.0.0.1:8082",
            "tcp://127.0.0.1.:8082",
            "tcp://[::1]:8082",
            "tcp://[::ffff:127.0.0.1]:8082",
            "tcp://localhost:8082",
            "tcp://2130706433:8082",
            "tcp://2130706433.:8082",
            "tcp://0x7f000001:8082",
            "tcp://0x7f000001.:8082",
            "tcp://0177.0.0.1:8082",
        ] {
            let body = format!(
                r#"{{"id":"ssrf","host":"ssrf.zima.lan","upstream":"{blocked_upstream}"}}"#
            );
            let resp = dispatch_admin(&state, "POST", "/api/v1/routes", &auth, &body, now);
            assert_eq!(
                resp.status, 403,
                "SSRF target {blocked_upstream} must be blocked with 403, got {resp:?}"
            );
        }

        // Legitimate LAN / Tailnet targets are accepted.
        for allowed_upstream in [
            "tcp://192.168.1.50:8096",
            "tcp://100.64.0.5:8080",
            "ring://sex-media/jellyfin",
        ] {
            let body = format!(
                r#"{{"id":"ok-route","host":"ok.zima.lan","upstream":"{allowed_upstream}"}}"#
            );
            let resp = dispatch_admin(&state, "POST", "/api/v1/routes", &auth, &body, now);
            assert_eq!(
                resp.status, 201,
                "legitimate target {allowed_upstream} should succeed, got {resp:?}"
            );
        }

        // Even with allow_loopback=true, IMDS & local admin port (including IPv4-mapped / IPv6
        // loopback / wildcard bind aliases) stay blocked.
        let lb_state = make_test_state(Some(TEST_ADMIN_TOKEN), true);
        lock_state(&lb_state).admin_bind_addr = Some("127.0.0.1:8082".parse().unwrap());
        for blocked_even_with_lb in [
            "tcp://169.254.169.254:80",
            "tcp://127.0.0.1:8082",
            "tcp://[::ffff:127.0.0.1]:8082",
            "tcp://[::1]:8082",
            "tcp://localhost:8082",
            "tcp://[fc00::1]:80",
            "tcp://[fd00:ec2::253]:80",
            "tcp://[::169.254.169.254]:80",
            "tcp://[::ffff:0:169.254.169.254]:80",
            "tcp://[64:ff9b::169.254.169.254]:80",
            "tcp://[fec0::1]:80",
        ] {
            let body = format!(
                r#"{{"id":"self","host":"self.zima.lan","upstream":"{blocked_even_with_lb}"}}"#
            );
            let r = dispatch_admin(&lb_state, "POST", "/api/v1/routes", &auth, &body, now);
            assert_eq!(
                r.status, 403,
                "target {blocked_even_with_lb} must stay blocked with allow_loopback=true, got {r:?}"
            );
        }

        // Wildcard admin bind (0.0.0.0:8082) blocks matching port across all IPs.
        lock_state(&lb_state).admin_bind_addr = Some("0.0.0.0:8082".parse().unwrap());
        let wildcard_self = dispatch_admin(
            &lb_state,
            "POST",
            "/api/v1/routes",
            &auth,
            r#"{"id":"wc","host":"wc.zima.lan","upstream":"tcp://192.168.1.50:8082"}"#,
            now,
        );
        assert_eq!(wildcard_self.status, 403);

        // Explicit LAN admin bind blocks direct IP and IPv4-mapped alias on admin port.
        lock_state(&lb_state).admin_bind_addr = Some("192.168.1.50:8082".parse().unwrap());
        for self_lan in [
            "tcp://192.168.1.50:8082",
            "tcp://[::ffff:192.168.1.50]:8082",
        ] {
            let r = dispatch_admin(
                &lb_state,
                "POST",
                "/api/v1/routes",
                &auth,
                &format!(r#"{{"id":"lan-self","host":"ls.zima.lan","upstream":"{self_lan}"}}"#),
                now,
            );
            assert_eq!(r.status, 403, "{self_lan} must be blocked");
        }

        // Direct unit check on is_effective_loopback for IPv4-mapped and IPv4-compatible aliases.
        assert!(is_effective_loopback("127.0.0.1".parse().unwrap()));
        assert!(is_effective_loopback("::1".parse().unwrap()));
        assert!(is_effective_loopback("::ffff:127.0.0.1".parse().unwrap()));
        assert!(is_effective_loopback("::127.0.0.1".parse().unwrap()));
        assert!(!is_effective_loopback("192.168.1.50".parse().unwrap()));
    }

    #[test]
    fn daemon_http_proxy_multipass_gate_admin_api_and_udp_dns() {
        // 1. Spin up a mock upstream HTTP server returning HTML.
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        thread::spawn(move || {
            for mut conn in upstream_listener.incoming().flatten() {
                let _ = read_http_request(&mut conn);
                let body = "<html><head><title>App</title></head><body>Hello</body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = conn.write_all(resp.as_bytes());
            }
        });

        // 2. Initialize shared DaemonState with a Multipass-protected route + CSS injection.
        let state = make_test_state(Some(TEST_ADMIN_TOKEN), true);
        let valid_cookie = {
            let mut guard = lock_state(&state);
            let mut rule = RouteRule::new(
                "app-route",
                "app.zima.lan",
                UpstreamTarget::Tcp {
                    host: "127.0.0.1".into(),
                    port: upstream_addr.port(),
                },
            );
            rule.auth = AuthMode::Shibari {
                policy: "media".into(),
                required_scope: Some("media:read".into()),
            };
            rule.transform = Some(HtmlCssTransform {
                inject_css: Some("body{background:#111}".into()),
                inject_head_html: None,
                replace_literal: vec![],
            });
            guard.engine.router.add_route(rule).unwrap();
            guard.multipass.mint_session(
                "s1",
                "alice@xirtus.com",
                MultipassRole::Member,
                "media",
                &["media:read"],
                now_epoch_ms() + 3_600_000,
            )
        };

        // 3. Start HTTP proxy, Admin API, and UDP DNS listeners on ephemeral ports.
        let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let s1 = Arc::clone(&state);
        thread::spawn(move || run_http_proxy_loop(http_listener, s1));

        let admin_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let admin_addr = admin_listener.local_addr().unwrap();
        lock_state(&state).admin_bind_addr = Some(admin_addr);
        let s2 = Arc::clone(&state);
        thread::spawn(move || run_admin_loop(admin_listener, s2));

        let dns_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let dns_addr = dns_sock.local_addr().unwrap();
        let s3 = Arc::clone(&state);
        thread::spawn(move || run_dns_loop(dns_sock, s3));

        // 4. Verify HTTP proxy rejects unauthenticated request (401).
        let unauth_resp = send_http(
            http_addr,
            "GET / HTTP/1.1\r\nHost: app.zima.lan\r\nConnection: close\r\n\r\n",
        );
        assert!(unauth_resp.starts_with("HTTP/1.1 401 Unauthorized"));

        // 5. Verify HTTP proxy forwards authenticated Multipass cookie & injects CSS + HSTS.
        let auth_resp = send_http(
            http_addr,
            &format!(
                "GET / HTTP/1.1\r\nHost: app.zima.lan\r\nCookie: multipass_session={valid_cookie}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(auth_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(auth_resp.contains("Strict-Transport-Security:"));
        assert!(auth_resp.contains("<style data-sex-edge=\"1\">body{background:#111}</style>"));

        // 6. Verify Admin JSON API rejects unauthenticated /health and /api/v1/tailnet/nodes (401),
        //    and accepts valid Bearer token.
        let unauth_health = send_http(
            admin_addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(unauth_health.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(unauth_health.contains("WWW-Authenticate: Bearer"));

        let health = send_http(
            admin_addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_ADMIN_TOKEN}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"status\":\"ok\""));

        let create_node_body = r#"{"tailnet":"primary","name":"narwal","user":"alice@xirtus.com"}"#;
        let created = send_http(
            admin_addr,
            &format!(
                "POST /api/v1/tailnet/nodes HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_ADMIN_TOKEN}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                create_node_body.len(),
                create_node_body
            ),
        );
        assert!(created.starts_with("HTTP/1.1 201 Created"));
        assert!(created.contains("\"name\":\"narwal\""));

        // 7. Verify UDP DNS listener answers `*.zima.lan` mDNS/DNS-SD query.
        let client_udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        client_udp
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let query = DnsMessage::new_query(0x4242, "_s3._tcp.zima.lan", RecordType::Ptr)
            .encode()
            .unwrap();
        client_udp.send_to(&query, dns_addr).unwrap();
        let mut resp_buf = [0u8; 1024];
        let (n, _) = client_udp.recv_from(&mut resp_buf).unwrap();
        let decoded = DnsMessage::decode(&resp_buf[..n]).unwrap();
        assert_eq!(decoded.answers.len(), 1);
        assert_eq!(
            decoded.answers[0].rdata,
            RData::Ptr("zima-s3._s3._tcp.zima.lan".into())
        );
    }
}
