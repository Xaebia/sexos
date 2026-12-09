// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-edge` daemon binary (`sex-edge-server`).
//!
//! Usage:
//! ```text
//! sex-edge serve --http :8081 --dns :5353 --admin :8082 [--multipass-secret <secret>] [--lan-ip 127.0.0.1]
//! ```
//!
//! Runs three concurrent listeners over a shared [`sex_edge::EdgeEngine`] +
//! [`sex_edge::multipass_auth::MultipassShibariVerifier`]:
//! 1. TCP HTTP/1.1 reverse proxy (`--http`) with Multipass SSO/Shibari gate, ACME HTTP-01
//!    responder, rate limiting, and HTML/CSS transform middleware.
//! 2. TCP Admin JSON API (`--admin`) exposing `/health`, Headscale `/api/v1/tailnet/*`,
//!    `/api/v1/routes`, `/api/v1/dns/*`, and `/api/v1/auth/*`.
//! 3. UDP DNS + mDNS (`*.zima.lan`) listener (`--dns`).

#![forbid(unsafe_code)]

#[cfg(target_os = "hermit")]
use sex_std as _;

use sex_edge::coord::{AdminApiResponse, DerpNode, DerpRegion};
use sex_edge::dns::{DnsOutcome, ZoneScope};
use sex_edge::multipass_auth::{AppClientKind, MultipassRole, MultipassShibariVerifier};
use sex_edge::router::{
    AuthMode, HttpRequest, HttpResponse, RouteDecision, RouteRule, TlsMode, UpstreamTarget,
};
use sex_edge::EdgeEngine;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, PartialEq, Eq)]
struct ServeConfig {
    http_bind: String,
    dns_bind: String,
    admin_bind: String,
    multipass_secret: String,
    explicit_multipass_secret: bool,
    admin_token: Option<String>,
    lan_ip: Ipv4Addr,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            http_bind: "0.0.0.0:8081".to_string(),
            dns_bind: "0.0.0.0:5353".to_string(),
            admin_bind: "127.0.0.1:8082".to_string(),
            multipass_secret: "sex-edge-dev-multipass-secret".to_string(),
            explicit_multipass_secret: false,
            admin_token: std::env::var("SEX_EDGE_ADMIN_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
            lan_ip: Ipv4Addr::new(127, 0, 0, 1),
        }
    }
}

struct DaemonState {
    engine: EdgeEngine,
    multipass: MultipassShibariVerifier,
    admin_token: Option<String>,
    multipass_secret: String,
    explicit_multipass_secret: bool,
    require_admin_auth: bool,
}

impl DaemonState {
    #[cfg(test)]
    fn new(lan_ip: Ipv4Addr, multipass_secret: &str) -> Self {
        Self::with_admin_policy(lan_ip, multipass_secret, false, None, false)
    }

    fn with_admin_policy(
        lan_ip: Ipv4Addr,
        multipass_secret: &str,
        explicit_multipass_secret: bool,
        admin_token: Option<String>,
        require_admin_auth: bool,
    ) -> Self {
        let mut engine = EdgeEngine::new(
            "https://acme-v02.api.letsencrypt.org/directory",
            "sex-edge-jwk-thumbprint",
            "zima.lan",
            "sex-edge-nonce",
            IpAddr::V4(lan_ip),
            2048,
            1024,
        );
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

        Self {
            engine,
            multipass,
            admin_token,
            multipass_secret: multipass_secret.to_string(),
            explicit_multipass_secret,
            require_admin_auth,
        }
    }
}

fn is_loopback_bind(bind: &str) -> bool {
    let host = bind
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(bind)
        .trim_matches(|c| c == '[' || c == ']');
    host == "127.0.0.1" || host == "::1" || host.eq_ignore_ascii_case("localhost")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn normalize_bind(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with(':') {
        format!("0.0.0.0{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn parse_cli(args: &[String]) -> Result<Option<ServeConfig>, String> {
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
            "--multipass-secret" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --multipass-secret")?;
                cfg.multipass_secret = v.clone();
                cfg.explicit_multipass_secret = true;
            }
            "--admin-token" | "--auth-token" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --admin-token")?;
                if !v.is_empty() {
                    cfg.admin_token = Some(v.clone());
                }
            }
            "--lan-ip" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --lan-ip")?;
                cfg.lan_ip = v
                    .parse()
                    .map_err(|_| format!("invalid IPv4 address `{v}` for --lan-ip"))?;
            }
            "-h" | "--help" => return Ok(None),
            other => return Err(format!("unknown flag `{other}`")),
        }
        i += 1;
    }
    Ok(Some(cfg))
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_cli(&args) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!("sex-edge — SexOS Server Edition Edge Daemon");
            println!(
                "Usage: sex-edge serve --http :8081 --dns :5353 --admin :8082 [--multipass-secret <secret>] [--lan-ip 127.0.0.1]"
            );
            return;
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let require_admin_auth = cfg.admin_token.is_some()
        || cfg.explicit_multipass_secret
        || !is_loopback_bind(&cfg.admin_bind);
    let state = Arc::new(Mutex::new(DaemonState::with_admin_policy(
        cfg.lan_ip,
        &cfg.multipass_secret,
        cfg.explicit_multipass_secret,
        cfg.admin_token.clone(),
        require_admin_auth,
    )));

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

    eprintln!(
        "sex-edge listening: http={} admin={} dns={}",
        http_listener.local_addr().unwrap(),
        admin_listener.local_addr().unwrap(),
        dns_socket.local_addr().unwrap(),
    );

    let s_dns = Arc::clone(&state);
    let dns_handle = thread::spawn(move || run_dns_loop(dns_socket, s_dns));

    let s_admin = Arc::clone(&state);
    let admin_handle = thread::spawn(move || run_admin_loop(admin_listener, s_admin));

    run_http_proxy_loop(http_listener, state);

    let _ = dns_handle.join();
    let _ = admin_handle.join();
}

// ============================================================================
// HTTP/1.1 Wire Parser & Writer
// ============================================================================

struct RawHttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct HttpParseErr {
    status: u16,
    msg: &'static str,
}

fn is_http_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

fn read_http_request_checked(
    stream: &mut TcpStream,
) -> std::result::Result<Option<RawHttpRequest>, HttpParseErr> {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = find_crlfcrlf(&buf) {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(HttpParseErr { status: 431, msg: "HTTP headers too large" });
            }
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(HttpParseErr { status: 431, msg: "HTTP headers too large" });
        }
        let n = stream.read(&mut tmp).map_err(|_| HttpParseErr { status: 400, msg: "read timeout or error" })?;
        if n == 0 {
            return if buf.is_empty() {
                Ok(None)
            } else {
                Err(HttpParseErr { status: 400, msg: "incomplete HTTP headers" })
            };
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| HttpParseErr { status: 400, msg: "non-UTF8 headers" })?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    if req_line.is_empty() || req_line.bytes().any(|b| b.is_ascii_control()) {
        return Err(HttpParseErr {
            status: 400,
            msg: "invalid HTTP request line",
        });
    }
    let mut rl_parts = req_line.split_whitespace();
    let Some(method_tok) = rl_parts.next() else {
        return Err(HttpParseErr {
            status: 400,
            msg: "missing HTTP method",
        });
    };
    let Some(path_tok) = rl_parts.next() else {
        return Err(HttpParseErr {
            status: 400,
            msg: "missing HTTP request target",
        });
    };
    if !method_tok.bytes().all(is_http_token_byte)
        || path_tok.is_empty()
        || path_tok.bytes().any(|b| b.is_ascii_control())
    {
        return Err(HttpParseErr {
            status: 400,
            msg: "invalid HTTP method or target",
        });
    }
    let method = method_tok.to_string();
    let path = path_tok.to_string();

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    for line in lines {
        if line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(HttpParseErr {
                status: 400,
                msg: "invalid control character in HTTP header",
            });
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpParseErr {
                status: 400,
                msg: "malformed HTTP header line",
            });
        };
        if k.is_empty() || !k.bytes().all(is_http_token_byte) {
            return Err(HttpParseErr {
                status: 400,
                msg: "invalid HTTP header name",
            });
        }
        if v.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            return Err(HttpParseErr {
                status: 400,
                msg: "invalid control character in HTTP header value",
            });
        }
        let key = k.to_string();
        let val = v.trim().to_string();
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpParseErr { status: 501, msg: "Transfer-Encoding not supported" });
        }
        if key.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseErr { status: 400, msg: "invalid Content-Length" });
            }
            let parsed = val.parse::<usize>().map_err(|_| HttpParseErr {
                status: 413,
                msg: "Content-Length overflow",
            })?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpParseErr {
                        status: 400,
                        msg: "conflicting Content-Length",
                    });
                }
            }
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(HttpParseErr {
                    status: 413,
                    msg: "HTTP request body exceeds 4 MiB limit",
                });
            }
            content_len = Some(parsed);
        }
        headers.push((key, val));
    }

    let target_len = content_len.unwrap_or(0);
    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(target_len.min(64 * 1024));
    let tail = &buf[body_start..];
    if tail.len() >= target_len {
        body.extend_from_slice(&tail[..target_len]);
    } else {
        body.extend_from_slice(tail);
        while body.len() < target_len {
            let need = (target_len - body.len()).min(tmp.len());
            let n = stream
                .read(&mut tmp[..need])
                .map_err(|_| HttpParseErr { status: 400, msg: "body read error" })?;
            if n == 0 {
                return Err(HttpParseErr { status: 400, msg: "truncated HTTP body" });
            }
            body.extend_from_slice(&tmp[..n]);
        }
    }

    Ok(Some(RawHttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn read_http_response(stream: &mut TcpStream) -> std::io::Result<HttpResponse> {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_crlfcrlf(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "upstream headers too large",
            ));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "upstream closed before headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "non-UTF8 upstream"))?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap_or("HTTP/1.1 502 Bad Gateway");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse().ok();
            }
            headers.push((key, val));
        }
    }

    let mut body = buf[header_end + 4..].to_vec();
    if let Some(cl) = content_len {
        let target = cl.min(MAX_HTTP_BODY_BYTES);
        while body.len() < target {
            let need = (target - body.len()).min(tmp.len());
            let n = stream.read(&mut tmp[..need])?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(target);
    } else {
        while body.len() < MAX_HTTP_BODY_BYTES {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
    }

    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) -> std::io::Result<()> {
    let reason = status_reason(resp.status);
    let mut out = format!("HTTP/1.1 {} {}\r\n", resp.status, reason).into_bytes();
    let mut has_cl = false;
    for (k, v) in &resp.headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_cl = true;
        }
        if k.eq_ignore_ascii_case("connection") {
            continue;
        }
        out.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    if !has_cl {
        out.extend_from_slice(format!("Content-Length: {}\r\n", resp.body.len()).as_bytes());
    }
    out.extend_from_slice(b"Connection: close\r\n\r\n");
    out.extend_from_slice(&resp.body);
    stream.write_all(&out)?;
    stream.flush()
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
        _ => "Internal Server Error",
    }
}

fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

// ============================================================================
// Listener 1: TCP HTTP Reverse Proxy + Multipass Auth Gate
// ============================================================================

fn run_http_proxy_loop(listener: TcpListener, state: Arc<Mutex<DaemonState>>) {
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_proxy_connection(stream, st));
    }
}

fn handle_proxy_connection(mut stream: TcpStream, state: Arc<Mutex<DaemonState>>) {
    let client_ip = stream
        .peer_addr()
        .map(|a| a.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let raw = match read_http_request_checked(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            let resp = HttpResponse {
                status: e.status,
                headers: vec![("Content-Type".into(), "application/json".into())],
                body: format!("{{\"error\":\"{}\"}}", e.msg).into_bytes(),
            };
            let _ = write_http_response(&mut stream, &resp);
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
    let decision = {
        let mut guard = state.lock().unwrap();
        guard.multipass.set_now_ms(now_ms);
        let DaemonState { engine, multipass, .. } = &mut *guard;
        engine.route_request(&edge_req, Some(multipass), now_ms)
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
            let resp = HttpResponse {
                status,
                headers: vec![("Content-Type".into(), "application/json".into())],
                body: format!("{{\"error\":\"{reason}\"}}").into_bytes(),
            };
            let _ = write_http_response(&mut stream, &resp);
        }
        RouteDecision::Proxy(proxied) => match proxied.upstream {
            UpstreamTarget::Tcp { host, port } => {
                let target_addr = format!("{host}:{port}");
                let Ok(mut upstream) = TcpStream::connect(&target_addr) else {
                    let resp = HttpResponse {
                        status: 502,
                        headers: vec![("Content-Type".into(), "application/json".into())],
                        body: b"{\"error\":\"upstream unreachable\"}".to_vec(),
                    };
                    let _ = write_http_response(&mut stream, &resp);
                    return;
                };
                let _ = upstream.set_write_timeout(Some(IO_TIMEOUT));
                let mut connection_hop_headers: Vec<String> = Vec::new();
                for (k, v) in raw.headers.iter().chain(proxied.headers.iter()) {
                    if k.eq_ignore_ascii_case("connection") {
                        for tok in v.split(',') {
                            let name = tok.trim();
                            if !name.is_empty() {
                                connection_hop_headers.push(name.to_ascii_lowercase());
                            }
                        }
                    }
                }
                let mut req_wire = format!("{} {} HTTP/1.1\r\n", proxied.method, proxied.path)
                    .into_bytes();
                for (k, v) in &proxied.headers {
                    if k.eq_ignore_ascii_case("connection")
                        || k.eq_ignore_ascii_case("keep-alive")
                        || k.eq_ignore_ascii_case("proxy-authenticate")
                        || k.eq_ignore_ascii_case("proxy-authorization")
                        || k.eq_ignore_ascii_case("te")
                        || k.eq_ignore_ascii_case("trailers")
                        || k.eq_ignore_ascii_case("transfer-encoding")
                        || k.eq_ignore_ascii_case("upgrade")
                        || k.eq_ignore_ascii_case("content-length")
                        || connection_hop_headers
                            .iter()
                            .any(|h| k.eq_ignore_ascii_case(h))
                    {
                        continue;
                    }
                    req_wire.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
                }
                req_wire.extend_from_slice(
                    format!("Content-Length: {}\r\nConnection: close\r\n\r\n", raw.body.len())
                        .as_bytes(),
                );
                req_wire.extend_from_slice(&raw.body);

                if upstream.write_all(&req_wire).is_err() {
                    return;
                }
                let Ok(mut resp) = read_http_response(&mut upstream) else {
                    let err_resp = HttpResponse {
                        status: 502,
                        headers: vec![("Content-Type".into(), "application/json".into())],
                        body: b"{\"error\":\"invalid upstream response\"}".to_vec(),
                    };
                    let _ = write_http_response(&mut stream, &err_resp);
                    return;
                };
                {
                    let guard = state.lock().unwrap();
                    guard.engine.transform_response(&proxied.route_id, &mut resp);
                }
                let _ = write_http_response(&mut stream, &resp);
            }
            UpstreamTarget::Ring { engine, endpoint } => {
                let resp = HttpResponse {
                    status: 502,
                    headers: vec![("Content-Type".into(), "application/json".into())],
                    body: format!(
                        "{{\"error\":\"SASOS ring://{engine}/{endpoint} requires native SexOS kernel\"}}"
                    )
                    .into_bytes(),
                };
                let _ = write_http_response(&mut stream, &resp);
            }
        },
    }
}

// ============================================================================
// Listener 2: Admin JSON API (Headscale + DNS + Routes + Multipass)
// ============================================================================

fn run_admin_loop(listener: TcpListener, state: Arc<Mutex<DaemonState>>) {
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_admin_connection(stream, st));
    }
}

fn handle_admin_connection(mut stream: TcpStream, state: Arc<Mutex<DaemonState>>) {
    let raw = match read_http_request_checked(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            let resp = HttpResponse {
                status: e.status,
                headers: vec![("Content-Type".into(), "application/json".into())],
                body: format!("{{\"error\":\"{}\"}}", e.msg).into_bytes(),
            };
            let _ = write_http_response(&mut stream, &resp);
            return;
        }
    };
    let body_str = String::from_utf8_lossy(&raw.body);
    let now_ms = now_epoch_ms();
    let clean_path = raw.path.split('?').next().unwrap_or(&raw.path).trim_end_matches('/');
    let api_resp = if clean_path != "/health" && !is_admin_authorized(&state, &raw.headers, now_ms) {
        AdminApiResponse::err_json(401, "admin authentication required")
    } else {
        dispatch_admin(&state, &raw.method, &raw.path, &body_str, now_ms)
    };
    let http_resp = HttpResponse {
        status: api_resp.status,
        headers: vec![("Content-Type".into(), api_resp.content_type.into())],
        body: api_resp.body.into_bytes(),
    };
    let _ = write_http_response(&mut stream, &http_resp);
}

fn is_admin_authorized(
    state: &Arc<Mutex<DaemonState>>,
    headers: &[(String, String)],
    now_ms: u64,
) -> bool {
    let guard = state.lock().unwrap();
    if !guard.require_admin_auth {
        return true;
    }
    guard.multipass.set_now_ms(now_ms);
    let bearer = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
        .and_then(|(_, v)| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .map(str::trim);
    let sess_hdr = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-multipass-session"))
        .map(|(_, v)| v.trim());
    let presented = bearer.or(sess_hdr);

    if let Some(ref exp) = guard.admin_token {
        return presented.is_some_and(|tok| constant_time_eq(tok.as_bytes(), exp.as_bytes()));
    }
    if guard.explicit_multipass_secret {
        if presented.is_some_and(|tok| {
            constant_time_eq(tok.as_bytes(), guard.multipass_secret.as_bytes())
        }) {
            return true;
        }
        if let Some(tok) = presented {
            if let Some(claims) = guard.multipass.inspect_token(tok, now_ms) {
                return claims.role == MultipassRole::Admin;
            }
        }
    }
    false
}

fn dispatch_admin(
    state: &Arc<Mutex<DaemonState>>,
    method: &str,
    path: &str,
    body: &str,
    now_ms: u64,
) -> AdminApiResponse {
    let mut guard = state.lock().unwrap();
    guard.multipass.set_now_ms(now_ms);

    if path.starts_with("/api/v1/tailnet/") {
        return guard
            .engine
            .coord
            .handle_admin_request(method, path, body, now_ms);
    }

    let clean_path = path.split('?').next().unwrap_or(path).trim_end_matches('/');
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
                    format!(
                        "{{\"id\":\"{}\",\"host\":\"{}\",\"path_prefix\":\"{}\",\"upstream\":\"{}\"}}",
                        r.id, r.host, r.path_prefix, r.upstream
                    )
                })
                .collect();
            AdminApiResponse::ok_json(format!("{{\"routes\":[{}]}}", items.join(",")))
        }
        ("POST", "/api/v1/routes") => {
            let Some(id) = extract_json_str(body, "id") else {
                return AdminApiResponse::err_json(400, "missing id");
            };
            let Some(host) = extract_json_str(body, "host") else {
                return AdminApiResponse::err_json(400, "missing host");
            };
            let Some(up_str) = extract_json_str(body, "upstream") else {
                return AdminApiResponse::err_json(400, "missing upstream");
            };
            let Ok(upstream) = UpstreamTarget::parse(&up_str) else {
                return AdminApiResponse::err_json(400, "invalid upstream");
            };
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
                    "{{\"id\":\"{id}\",\"host\":\"{host}\"}}"
                )),
                Err(e) => AdminApiResponse::err_json(400, &format!("{e:?}")),
            }
        }
        ("DELETE", p) if p.starts_with("/api/v1/routes/") => {
            let id = &p["/api/v1/routes/".len()..];
            if guard.engine.router.remove_route(id) {
                AdminApiResponse::ok_json(format!("{{\"deleted\":true,\"id\":\"{id}\"}}"))
            } else {
                AdminApiResponse::err_json(404, "route not found")
            }
        }
        ("POST", "/api/v1/dns/zones") => {
            let Some(name) = extract_json_str(body, "name") else {
                return AdminApiResponse::err_json(400, "missing name");
            };
            let Some(ip_str) = extract_json_str(body, "ipv4") else {
                return AdminApiResponse::err_json(400, "missing ipv4");
            };
            let Ok(ip) = ip_str.parse::<Ipv4Addr>() else {
                return AdminApiResponse::err_json(400, "invalid ipv4");
            };
            guard
                .engine
                .dns
                .zones
                .add_a(ZoneScope::Lan, &name, ip.octets(), 120);
            AdminApiResponse::created_json(format!(
                "{{\"added\":true,\"name\":\"{name}\",\"ipv4\":\"{ip}\"}}"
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
            let role = extract_json_str(body, "role")
                .and_then(|r| MultipassRole::parse(&r))
                .unwrap_or(MultipassRole::Member);
            let token = guard.multipass.mint_session(
                &format!("sess-{now_ms}"),
                &subject,
                role,
                &policy,
                &["*"],
                now_ms.saturating_add(3_600_000),
            );
            AdminApiResponse::created_json(format!("{{\"token\":\"{token}\"}}"))
        }
        ("POST", "/api/v1/auth/app-token") => {
            let user = extract_json_str(body, "user").unwrap_or_else(|| "admin".into());
            let device = extract_json_str(body, "device_id").unwrap_or_else(|| "device-1".into());
            let policy = extract_json_str(body, "policy").unwrap_or_else(|| "media".into());
            let app = match extract_json_str(body, "app").as_deref() {
                Some("subsonic") => AppClientKind::Subsonic,
                Some("immich") => AppClientKind::Immich,
                Some("s3") => AppClientKind::S3,
                Some("dav") => AppClientKind::Dav,
                _ => AppClientKind::Jellyfin,
            };
            let (id, token) = guard
                .multipass
                .issue_app_token(user, device, app, policy, vec![], None);
            AdminApiResponse::created_json(format!("{{\"token_id\":\"{id}\",\"token\":\"{token}\"}}"))
        }
        _ => AdminApiResponse::err_json(404, "unknown admin endpoint"),
    }
}

// ============================================================================
// Listener 3: UDP DNS + mDNS (*.zima.lan) Listener
// ============================================================================

fn run_dns_loop(socket: UdpSocket, state: Arc<Mutex<DaemonState>>) {
    let mut buf = [0u8; 4096];
    while let Ok((len, peer)) = socket.recv_from(&mut buf) {
        let packet = &buf[..len];
        let reply = handle_dns_packet(&state, packet, now_epoch_ms());
        if let Some(wire) = reply {
            let _ = socket.send_to(&wire, peer);
        }
    }
}

fn handle_dns_packet(state: &Arc<Mutex<DaemonState>>, wire: &[u8], now_ms: u64) -> Option<Vec<u8>> {
    let mut guard = state.lock().unwrap();
    // Try mDNS responder first for `*.zima.lan` DNS-SD / host queries.
    if let Ok(Some(mdns_resp)) = guard.engine.mdns.handle_query(wire) {
        return Some(mdns_resp.wire);
    }
    match guard.engine.handle_dns_query(wire, ZoneScope::Lan, now_ms) {
        Ok(DnsOutcome::Respond { wire, .. }) => Some(wire),
        _ => None,
    }
}

fn extract_json_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let rest = body[pos + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut esc = false;
    for ch in rest.chars() {
        if esc {
            out.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

// ============================================================================
// End-to-End Daemon Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use sex_edge::dns::{DnsMessage, RData, RecordType};
    use sex_edge::router::HtmlCssTransform;
    use std::net::SocketAddr;

    fn send_http(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn cli_parses_serve_flags_with_colon_ports() {
        let args: Vec<String> = [
            "sex-edge",
            "serve",
            "--http",
            ":8081",
            "--dns",
            ":5353",
            "--admin",
            ":8082",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_cli(&args).unwrap().unwrap();
        assert_eq!(cfg.http_bind, "0.0.0.0:8081");
        assert_eq!(cfg.dns_bind, "0.0.0.0:5353");
        assert_eq!(cfg.admin_bind, "0.0.0.0:8082");
    }

    #[test]
    fn daemon_http_proxy_multipass_gate_admin_api_and_udp_dns() {
        // 1. Spin up a mock upstream HTTP server returning HTML.
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        thread::spawn(move || {
            for mut conn in upstream_listener.incoming().flatten() {
                let _ = read_http_request_checked(&mut conn);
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
        let state = Arc::new(Mutex::new(DaemonState::new(
            Ipv4Addr::new(192, 168, 1, 50),
            "test-secret-key",
        )));
        let valid_cookie = {
            let mut guard = state.lock().unwrap();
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

        // 6. Verify Admin JSON API: /health + Headscale /api/v1/tailnet/nodes + /preauth.
        let health = send_http(
            admin_addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"status\":\"ok\""));

        let create_node_body = r#"{"tailnet":"primary","name":"narwal","user":"alice@xirtus.com"}"#;
        let created = send_http(
            admin_addr,
            &format!(
                "POST /api/v1/tailnet/nodes HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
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

    #[test]
    fn tier5_admin_auth_enforced_when_configured_or_non_loopback_and_defaults_to_loopback() {
        assert_eq!(ServeConfig::default().admin_bind, "127.0.0.1:8082");

        // Non-loopback without explicit token fails closed (401)
        let st_net = Arc::new(Mutex::new(DaemonState::with_admin_policy(
            Ipv4Addr::LOCALHOST,
            "sex-edge-dev-multipass-secret",
            false,
            None,
            true,
        )));
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let s1 = Arc::clone(&st_net);
        thread::spawn(move || run_admin_loop(l1, s1));

        let unauth = send_http(
            a1,
            "POST /api/v1/auth/session HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "got: {unauth}");

        // Explicit --admin-token enforces Bearer auth on /api/v1/* while /health stays 200
        let st_tok = Arc::new(Mutex::new(DaemonState::with_admin_policy(
            Ipv4Addr::LOCALHOST,
            "sex-edge-dev-multipass-secret",
            false,
            Some("edge-admin-secret".into()),
            true,
        )));
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a2 = l2.local_addr().unwrap();
        let s2 = Arc::clone(&st_tok);
        thread::spawn(move || run_admin_loop(l2, s2));

        let hz = send_http(a2, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        assert!(hz.starts_with("HTTP/1.1 200 OK"));
        let r401 = send_http(a2, "GET /api/v1/routes HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        assert!(r401.starts_with("HTTP/1.1 401 Unauthorized"));
        let r200 = send_http(
            a2,
            "GET /api/v1/routes HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer edge-admin-secret\r\nConnection: close\r\n\r\n",
        );
        assert!(r200.starts_with("HTTP/1.1 200 OK"));
    }

    #[test]
    fn tier5_proxy_rejects_bare_lf_cr_nul_invalid_headers_and_strips_connection_tokens() {
        let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_srv = Arc::clone(&captured);
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        thread::spawn(move || {
            for mut conn in upstream_listener.incoming().flatten() {
                let mut buf = [0u8; 4096];
                let n = conn.read(&mut buf).unwrap_or(0);
                captured_srv
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                let _ = conn.write_all(resp.as_bytes());
            }
        });

        let state = Arc::new(Mutex::new(DaemonState::new(
            Ipv4Addr::new(127, 0, 0, 1),
            "test-secret-key",
        )));
        {
            let mut guard = state.lock().unwrap();
            let mut rule = RouteRule::new(
                "echo-route",
                "echo.zima.lan",
                UpstreamTarget::Tcp {
                    host: "127.0.0.1".into(),
                    port: upstream_addr.port(),
                },
            );
            rule.tls_mode = TlsMode::Plain;
            guard.engine.router.add_route(rule).unwrap();
        }

        let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let s1 = Arc::clone(&state);
        thread::spawn(move || run_http_proxy_loop(http_listener, s1));

        for bad_req in [
            "GET /api/status HTTP/1.1\r\nHost: echo.zima.lan\r\nX-Foo: bar\nTransfer-Encoding: chunked\r\n\r\n",
            "GET /check HTTP/1.1\r\nHost: echo.zima.lan\r\nX-Innocent: foo\nX-Injected-Admin: true\r\n\r\n",
            "GET /b HTTP/1.1\r\nHost: echo.zima.lan\r\nX-Foo: 1\rX-Evil: true\r\n\r\n",
            "GET /nul HTTP/1.1\r\nHost: echo.zima.lan\r\nX-Foo: 1\0evil\r\n\r\n",
            "GET /badname HTTP/1.1\r\nHost: echo.zima.lan\r\nX Bad: val\r\n\r\n",
            "GET /emptyname HTTP/1.1\r\nHost: echo.zima.lan\r\n: val\r\n\r\n",
            "GET /bad\nline HTTP/1.1\r\nHost: echo.zima.lan\r\n\r\n",
        ] {
            let resp = send_http(http_addr, bad_req);
            assert!(
                resp.starts_with("HTTP/1.1 400 Bad Request"),
                "expected 400 for {bad_req:?}, got: {resp}"
            );
        }

        // Connection-nominated hop-by-hop headers (RFC 9110 §7.6.1) must be stripped upstream
        let ok_resp = send_http(
            http_addr,
            "GET /c HTTP/1.1\r\nHost: echo.zima.lan\r\nConnection: keep-alive, X-Hop-Custom\r\nX-Hop-Custom: should_strip\r\nX-End-To-End: keep-me\r\n\r\n",
        );
        assert!(ok_resp.starts_with("HTTP/1.1 200 OK"), "got: {ok_resp}");
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1, "bad requests must never reach upstream: {reqs:?}");
        assert!(!reqs[0].contains("X-Hop-Custom"), "X-Hop-Custom leaked upstream: {}", reqs[0]);
        assert!(!reqs[0].contains("should_strip"), "X-Hop-Custom value leaked upstream: {}", reqs[0]);
        assert!(reqs[0].contains("X-End-To-End: keep-me"), "end-to-end header missing: {}", reqs[0]);
    }
}
