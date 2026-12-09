// SPDX-License-Identifier: GPL-3.0-only
//! Reverse Proxy & Ingress Router for SexOS Server Edition (`sex-edge`).
//!
//! Replaces `caddy` + 4 custom sidecar proxies (`jellyfin-proxy`, `navidrome-proxy`,
//! `homarr-proxy`, `glances-proxy`) + `nginx_https` in a single `#![no_std]` + `alloc` module:
//! - Host/SNI (exact + wildcard) & longest-prefix path matcher.
//! - Zero-copy SASOS `ring://<engine>/<ep>` and `drag-vmm` `tcp://<host>:<port>` upstreams.
//! - WebSocket & Server-Sent Events (SSE) upgrade classification & enforcement.
//! - Native request/response header manipulation and zero-regex HTML/CSS injection & literal
//!   rewrite middleware.
//! - Per-route, per-client token-bucket rate limiter (integer millisecond math, bounded memory).
//! - Constant-time Bearer token & `shibari` capability/auth gate hooks.
//! - Integrated ACME v2 HTTP-01 (`/.well-known/acme-challenge/<token>`) direct responder.

use crate::acme::AcmeEngine;
use crate::util::{find_ascii_case_insensitive, normalize_domain};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;
use core::net::IpAddr;
use sex_http::tls13_trust_hsts::{ct_eq, hmac_sha256, match_san_dns, sha256};

/// Path prefix for ACME v2 HTTP-01 challenges (RFC 8555 §8.3).
pub const ACME_HTTP01_PREFIX: &str = "/.well-known/acme-challenge/";

/// Errors produced when parsing upstream targets or configuring routes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouterError {
    InvalidUpstreamScheme,
    InvalidRingTarget,
    InvalidTcpTarget,
    InvalidPort,
    EmptyHost,
}

/// Upstream backend address for a route rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpstreamTarget {
    /// Zero-copy SASOS `sex-io-ring` endpoint: `ring://<engine>/<endpoint>`.
    Ring { engine: String, endpoint: String },
    /// Standard TCP fallback (used for `drag-vmm` microVMs): `tcp://<host>:<port>`.
    Tcp { host: String, port: u16 },
}

impl UpstreamTarget {
    /// Parses `ring://<engine>/<endpoint>` or `tcp://<host>:<port>`.
    pub fn parse(uri: &str) -> Result<Self, RouterError> {
        let uri = uri.trim();
        if let Some(rest) = uri.strip_prefix("ring://") {
            let (engine, endpoint) = rest.split_once('/').ok_or(RouterError::InvalidRingTarget)?;
            if engine.is_empty() || endpoint.is_empty() {
                return Err(RouterError::InvalidRingTarget);
            }
            return Ok(Self::Ring {
                engine: engine.to_string(),
                endpoint: endpoint.to_string(),
            });
        }
        if let Some(rest) = uri.strip_prefix("tcp://") {
            // Support IPv6 `[::1]:8080` or `host:port`.
            let (host, port_str) = if let Some(after_bracket) = rest.strip_prefix('[') {
                let (h, tail) = after_bracket
                    .split_once("]:")
                    .ok_or(RouterError::InvalidTcpTarget)?;
                (h, tail)
            } else {
                rest.rsplit_once(':').ok_or(RouterError::InvalidTcpTarget)?
            };
            if host.is_empty() || port_str.is_empty() {
                return Err(RouterError::InvalidTcpTarget);
            }
            let port: u16 = port_str.parse().map_err(|_| RouterError::InvalidPort)?;
            if port == 0 {
                return Err(RouterError::InvalidPort);
            }
            return Ok(Self::Tcp {
                host: host.to_string(),
                port,
            });
        }
        Err(RouterError::InvalidUpstreamScheme)
    }

    pub fn is_zero_copy_ring(&self) -> bool {
        matches!(self, Self::Ring { .. })
    }
}

impl fmt::Display for UpstreamTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ring { engine, endpoint } => write!(f, "ring://{engine}/{endpoint}"),
            Self::Tcp { host, port } => {
                if host.contains(':') {
                    write!(f, "tcp://[{host}]:{port}")
                } else {
                    write!(f, "tcp://{host}:{port}")
                }
            }
        }
    }
}

/// TLS provisioning mode for a route (aligned with `/system/server.toml`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsMode {
    Acme,
    Manual,
    Plain,
}

/// Detected streaming/upgrade protocol on an incoming HTTP request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolUpgrade {
    None,
    WebSocket,
    Sse,
}

/// Authentication gate policy for a route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthMode {
    /// Publicly accessible route.
    None,
    /// Constant-time `Authorization: Bearer <token>` check against SHA-256 digest.
    Bearer { token_sha256: [u8; 32] },
    /// Delegated SexOS `shibari` capability/session gate.
    Shibari {
        policy: String,
        required_scope: Option<String>,
    },
}

impl AuthMode {
    /// Helper to construct a `Bearer` auth mode from a raw secret token.
    pub fn bearer_from_secret(secret: &str) -> Self {
        Self::Bearer {
            token_sha256: sha256(secret.as_bytes()),
        }
    }
}

/// Hook trait allowing `sex-edge` to verify `shibari` tokens/cookies without coupling to IPC.
pub trait ShibariVerifier {
    fn verify(&self, policy: &str, required_scope: Option<&str>, token: &str) -> bool;
}

/// Built-in stateless HMAC-SHA256 `shibari` verifier (`<policy>:<scope>:<hex_mac>`).
/// Useful for both lightweight edge verification and unit testing.
#[derive(Clone, Debug)]
pub struct HmacShibariVerifier {
    secret_key: Vec<u8>,
}

impl HmacShibariVerifier {
    pub fn new(secret_key: impl Into<Vec<u8>>) -> Self {
        Self {
            secret_key: secret_key.into(),
        }
    }

    /// Mints a verifiable token for `(policy, scope)` using `HMAC-SHA256(key, "policy|scope")`.
    pub fn mint(&self, policy: &str, scope: &str) -> String {
        let payload = format!("{policy}|{scope}");
        let mac = hmac_sha256(&self.secret_key, payload.as_bytes());
        let mut hex = String::with_capacity(64);
        for b in mac {
            hex.push_str(&format!("{b:02x}"));
        }
        format!("{policy}:{scope}:{hex}")
    }
}

impl ShibariVerifier for HmacShibariVerifier {
    fn verify(&self, policy: &str, required_scope: Option<&str>, token: &str) -> bool {
        let Some((tok_policy, rest)) = token.split_once(':') else {
            return false;
        };
        let Some((tok_scope, tok_hex)) = rest.rsplit_once(':') else {
            return false;
        };
        if tok_policy != policy {
            return false;
        }
        if let Some(req) = required_scope {
            if tok_scope != req && tok_scope != "*" {
                return false;
            }
        }
        let Some(provided_mac) = decode_hex_32(tok_hex) else {
            return false;
        };
        let payload = format!("{tok_policy}|{tok_scope}");
        let expected_mac = hmac_sha256(&self.secret_key, payload.as_bytes());
        ct_eq(&provided_mac, &expected_mac)
    }
}

fn decode_hex_32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Request or response HTTP header transformation operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeaderOp {
    /// Sets (replaces or inserts) a header.
    Set { name: String, value: String },
    /// Appends a new header occurrence without removing existing ones.
    Append { name: String, value: String },
    /// Removes all occurrences of a header (case-insensitive name match).
    Remove { name: String },
}

/// Zero-regex HTML/CSS response body transform middleware.
/// Replaces Caddy's 4 custom CSS-injection sidecar proxies (`jellyfin-proxy`, `navidrome-proxy`,
/// `homarr-proxy`, `glances-proxy`) directly inside `sex-edge`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HtmlCssTransform {
    /// CSS rules injected as `<style data-sex-edge="1">...</style>` before `</head>`.
    pub inject_css: Option<String>,
    /// Arbitrary HTML snippet injected before `</head>`.
    pub inject_head_html: Option<String>,
    /// Bounded exact literal replacements `(needle, replacement)` applied to HTML/CSS bodies.
    pub replace_literal: Vec<(String, String)>,
}

impl HtmlCssTransform {
    /// Applies HTML/CSS transforms in place if `content_type` is `text/html` or `text/css`.
    /// Returns `true` if `body` was modified.
    pub fn apply(&self, content_type: Option<&str>, body: &mut Vec<u8>) -> bool {
        let ct = match content_type {
            Some(c) => c.to_ascii_lowercase(),
            None => return false,
        };
        let is_html = ct.contains("text/html");
        let is_css = ct.contains("text/css");
        if !is_html && !is_css {
            return false;
        }
        let Ok(mut text) = core::str::from_utf8(body).map(|s| s.to_string()) else {
            return false;
        };
        let mut changed = false;

        for (needle, replacement) in &self.replace_literal {
            if !needle.is_empty() && text.contains(needle.as_str()) {
                text = text.replace(needle.as_str(), replacement.as_str());
                changed = true;
            }
        }

        if is_html {
            let mut injection = String::new();
            if let Some(css) = &self.inject_css {
                if !css.is_empty() {
                    injection.push_str("<style data-sex-edge=\"1\">");
                    injection.push_str(css);
                    injection.push_str("</style>");
                }
            }
            if let Some(html) = &self.inject_head_html {
                if !html.is_empty() {
                    injection.push_str(html);
                }
            }
            if !injection.is_empty() {
                if let Some(pos) = find_ascii_case_insensitive(&text, "</head>") {
                    text.insert_str(pos, &injection);
                } else {
                    text.insert_str(0, &injection);
                }
                changed = true;
            }
        }

        if changed {
            *body = text.into_bytes();
        }
        changed
    }
}

/// Token-bucket rate limit configuration (integer millisecond precision, no floats).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateLimitConfig {
    /// Burst capacity in tokens.
    pub burst: u32,
    /// Steady-state refill rate in tokens per second.
    pub refill_per_sec: u32,
    /// Maximum tracked client IPs per route before evicting the oldest entry.
    pub max_clients: usize,
}

#[derive(Clone, Copy, Debug)]
struct BucketState {
    /// Tokens scaled by 1000 (milli-tokens) for exact integer refill per millisecond.
    milli_tokens: u64,
    last_ms: u64,
}

/// Per-route bounded token-bucket limiter keyed by client IP.
#[derive(Clone, Debug)]
pub struct TokenBucketLimiter {
    config: RateLimitConfig,
    clients: BTreeMap<IpAddr, BucketState>,
}

impl TokenBucketLimiter {
    pub fn new(config: RateLimitConfig) -> Self {
        Self {
            config,
            clients: BTreeMap::new(),
        }
    }

    /// Consumes 1 token for `client_ip` at `now_ms`. Returns `true` if allowed, `false` if throttled.
    pub fn allow(&mut self, client_ip: IpAddr, now_ms: u64) -> bool {
        let cap_milli = (self.config.burst as u64).saturating_mul(1000);
        if cap_milli < 1000 {
            return false;
        }

        if !self.clients.contains_key(&client_ip) && self.clients.len() >= self.config.max_clients.max(1) {
            // Evict the least-recently-updated client entry.
            if let Some(oldest_ip) = self
                .clients
                .iter()
                .min_by_key(|(_, st)| st.last_ms)
                .map(|(ip, _)| *ip)
            {
                self.clients.remove(&oldest_ip);
            }
        }

        let state = self.clients.entry(client_ip).or_insert(BucketState {
            milli_tokens: cap_milli,
            last_ms: now_ms,
        });

        let elapsed_ms = now_ms.saturating_sub(state.last_ms);
        if elapsed_ms > 0 {
            let added = elapsed_ms.saturating_mul(self.config.refill_per_sec as u64);
            state.milli_tokens = state.milli_tokens.saturating_add(added).min(cap_milli);
            state.last_ms = now_ms;
        }

        if state.milli_tokens >= 1000 {
            state.milli_tokens -= 1000;
            true
        } else {
            false
        }
    }

    pub fn tracked_clients(&self) -> usize {
        self.clients.len()
    }
}

/// A single reverse-proxy route rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRule {
    pub id: String,
    /// Exact host (e.g. `jellyfin.narwallagram.com`) or wildcard (`*.narwallagram.com`).
    pub host: String,
    /// Path prefix (e.g. `/` or `/api/`).
    pub path_prefix: String,
    /// Strip `path_prefix` before forwarding to upstream.
    pub strip_prefix: bool,
    pub upstream: UpstreamTarget,
    pub allow_websocket: bool,
    pub allow_sse: bool,
    pub auth: AuthMode,
    pub rate_limit: Option<RateLimitConfig>,
    pub request_headers: Vec<HeaderOp>,
    pub response_headers: Vec<HeaderOp>,
    pub transform: Option<HtmlCssTransform>,
    pub tls_mode: TlsMode,
    pub hsts: bool,
}

impl RouteRule {
    /// Creates a minimal route rule with sensible defaults (`/` prefix, ACME TLS, HSTS on).
    pub fn new(
        id: impl Into<String>,
        host: impl Into<String>,
        upstream: UpstreamTarget,
    ) -> Self {
        Self {
            id: id.into(),
            host: normalize_domain(&host.into()),
            path_prefix: "/".to_string(),
            strip_prefix: false,
            upstream,
            allow_websocket: true,
            allow_sse: true,
            auth: AuthMode::None,
            rate_limit: None,
            request_headers: Vec::new(),
            response_headers: Vec::new(),
            transform: None,
            tls_mode: TlsMode::Acme,
            hsts: true,
        }
    }
}

/// Incoming HTTP request metadata evaluated by [`Router`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    /// Request `Host` header (or TLS SNI if Host is absent).
    pub host: String,
    /// Optional TLS SNI observed during handshake.
    pub sni: Option<String>,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub client_ip: IpAddr,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// HTTP response passed through [`Router::apply_response_middleware`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Transformed request ready to dispatch to an upstream `ring://` or `tcp://` target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxiedRequest {
    pub route_id: String,
    pub upstream: UpstreamTarget,
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub upgrade: ProtocolUpgrade,
    pub hsts: bool,
}

/// Outcome of routing an incoming [`HttpRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteDecision {
    /// Forward request to the matched upstream engine or microVM.
    Proxy(ProxiedRequest),
    /// Direct ACME v2 HTTP-01 challenge response (`200 OK`, `text/plain`).
    AcmeChallenge {
        token: String,
        key_authorization: String,
    },
    /// Request rejected before reaching any upstream.
    Rejected { status: u16, reason: &'static str },
}

/// Unified reverse-proxy & ingress router.
#[derive(Clone, Debug, Default)]
pub struct Router {
    routes: Vec<RouteRule>,
    limiters: BTreeMap<String, TokenBucketLimiter>,
}

impl Router {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a route rule by `rule.id`.
    pub fn add_route(&mut self, mut rule: RouteRule) -> Result<(), RouterError> {
        rule.host = normalize_domain(&rule.host);
        if rule.host.is_empty() {
            return Err(RouterError::EmptyHost);
        }
        if rule.path_prefix.is_empty() {
            rule.path_prefix = "/".to_string();
        }
        if let Some(rl) = rule.rate_limit {
            self.limiters
                .insert(rule.id.clone(), TokenBucketLimiter::new(rl));
        } else {
            self.limiters.remove(&rule.id);
        }
        if let Some(existing) = self.routes.iter_mut().find(|r| r.id == rule.id) {
            *existing = rule;
        } else {
            self.routes.push(rule);
        }
        Ok(())
    }

    pub fn remove_route(&mut self, route_id: &str) -> bool {
        let before = self.routes.len();
        self.routes.retain(|r| r.id != route_id);
        self.limiters.remove(route_id);
        self.routes.len() < before
    }

    pub fn routes(&self) -> &[RouteRule] {
        &self.routes
    }

    /// Routes `req` at `now_ms`, checking ACME HTTP-01 challenges first, then matching host/SNI
    /// and longest path prefix, enforcing rate limits, WebSocket/SSE policy, auth gates,
    /// and applying request header middleware.
    pub fn route(
        &mut self,
        req: &HttpRequest,
        acme: Option<&AcmeEngine>,
        shibari: Option<&dyn ShibariVerifier>,
        now_ms: u64,
    ) -> RouteDecision {
        // 1. Direct ACME v2 HTTP-01 challenge responder (RFC 8555 §8.3).
        if let Some(acme_engine) = acme {
            if let Some(token) = req.path.strip_prefix(ACME_HTTP01_PREFIX) {
                let token_clean = token.split('?').next().unwrap_or(token);
                if !token_clean.is_empty() && !token_clean.contains('/') {
                    if let Some(key_auth) = acme_engine.http01_response(token_clean) {
                        return RouteDecision::AcmeChallenge {
                            token: token_clean.to_string(),
                            key_authorization: key_auth.to_string(),
                        };
                    }
                }
            }
        }

        // 2. Host/SNI + longest path-prefix match (exact host beats wildcard host).
        let effective_host = effective_host(req);
        let Some(matched_idx) = self.match_route_index(&effective_host, &req.path) else {
            return RouteDecision::Rejected {
                status: 404,
                reason: "no matching route",
            };
        };

        let route_id = self.routes[matched_idx].id.clone();

        // 3. Per-route token-bucket rate limiter.
        if let Some(limiter) = self.limiters.get_mut(&route_id) {
            if !limiter.allow(req.client_ip, now_ms) {
                return RouteDecision::Rejected {
                    status: 429,
                    reason: "rate limit exceeded",
                };
            }
        }

        let rule = &self.routes[matched_idx];

        // 4. WebSocket / SSE protocol detection & policy check.
        let upgrade = detect_upgrade(req);
        if upgrade == ProtocolUpgrade::WebSocket && !rule.allow_websocket {
            return RouteDecision::Rejected {
                status: 403,
                reason: "websocket upgrade forbidden on route",
            };
        }
        if upgrade == ProtocolUpgrade::Sse && !rule.allow_sse {
            return RouteDecision::Rejected {
                status: 403,
                reason: "sse stream forbidden on route",
            };
        }

        // 5. Auth gate (Bearer or Shibari).
        if let Some(rej) = check_auth(&rule.auth, req, shibari) {
            return rej;
        }

        // 6. Path rewrite & request header middleware.
        let rewritten_path = if rule.strip_prefix && rule.path_prefix != "/" {
            let stripped = req
                .path
                .strip_prefix(rule.path_prefix.trim_end_matches('/'))
                .unwrap_or(&req.path);
            if stripped.is_empty() {
                "/".to_string()
            } else if stripped.starts_with('/') {
                stripped.to_string()
            } else {
                format!("/{stripped}")
            }
        } else {
            req.path.clone()
        };

        let mut headers = req.headers.clone();
        apply_header_ops(&mut headers, &rule.request_headers);
        set_header(&mut headers, "X-Forwarded-For", &req.client_ip.to_string());
        set_header(&mut headers, "X-Forwarded-Host", &effective_host);

        RouteDecision::Proxy(ProxiedRequest {
            route_id: rule.id.clone(),
            upstream: rule.upstream.clone(),
            method: req.method.clone(),
            path: rewritten_path,
            headers,
            upgrade,
            hsts: rule.hsts,
        })
    }

    /// Applies response header middleware, HSTS, and native HTML/CSS transforms for `route_id`.
    pub fn apply_response_middleware(&self, route_id: &str, resp: &mut HttpResponse) -> bool {
        let Some(rule) = self.routes.iter().find(|r| r.id == route_id) else {
            return false;
        };

        apply_header_ops(&mut resp.headers, &rule.response_headers);
        if rule.hsts && resp.header("Strict-Transport-Security").is_none() {
            set_header(
                &mut resp.headers,
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            );
        }

        if let Some(transform) = &rule.transform {
            let ct = resp.header("Content-Type").map(|s| s.to_string());
            if transform.apply(ct.as_deref(), &mut resp.body) {
                set_header(
                    &mut resp.headers,
                    "Content-Length",
                    &resp.body.len().to_string(),
                );
            }
        }
        true
    }

    fn match_route_index(&self, host: &str, path: &str) -> Option<usize> {
        let mut best: Option<(bool, usize, usize)> = None; // (is_exact_host, prefix_len, idx)
        for (idx, rule) in self.routes.iter().enumerate() {
            let (host_ok, is_exact) = if rule.host == host {
                (true, true)
            } else if rule.host.starts_with("*.") && match_san_dns(&rule.host, host) {
                (true, false)
            } else {
                (false, false)
            };
            if !host_ok {
                continue;
            }
            if !path_matches_prefix(path, &rule.path_prefix) {
                continue;
            }
            let cand = (is_exact, rule.path_prefix.len(), idx);
            match best {
                None => best = Some(cand),
                Some(cur) if (cand.0, cand.1) > (cur.0, cur.1) => best = Some(cand),
                _ => {}
            }
        }
        best.map(|(_, _, idx)| idx)
    }
}

fn effective_host(req: &HttpRequest) -> String {
    let raw = if !req.host.is_empty() {
        req.host.as_str()
    } else {
        req.sni.as_deref().unwrap_or("")
    };
    // Strip optional `:port` suffix (ignoring IPv6 brackets).
    let without_port = if raw.starts_with('[') {
        raw
    } else {
        raw.split(':').next().unwrap_or(raw)
    };
    normalize_domain(without_port)
}

fn path_matches_prefix(path: &str, prefix: &str) -> bool {
    if prefix == "/" {
        return path.starts_with('/');
    }
    let clean_prefix = prefix.trim_end_matches('/');
    if !path.starts_with(clean_prefix) {
        return false;
    }
    let rest = &path[clean_prefix.len()..];
    rest.is_empty() || rest.starts_with('/') || rest.starts_with('?')
}

fn detect_upgrade(req: &HttpRequest) -> ProtocolUpgrade {
    if let Some(upg) = req.header("Upgrade") {
        if upg.eq_ignore_ascii_case("websocket") {
            let conn_ok = req
                .header("Connection")
                .is_some_and(|c| find_ascii_case_insensitive(c, "upgrade").is_some());
            if conn_ok {
                return ProtocolUpgrade::WebSocket;
            }
        }
    }
    if let Some(accept) = req.header("Accept") {
        if find_ascii_case_insensitive(accept, "text/event-stream").is_some() {
            return ProtocolUpgrade::Sse;
        }
    }
    ProtocolUpgrade::None
}

fn check_auth(
    auth: &AuthMode,
    req: &HttpRequest,
    shibari: Option<&dyn ShibariVerifier>,
) -> Option<RouteDecision> {
    match auth {
        AuthMode::None => None,
        AuthMode::Bearer { token_sha256 } => {
            let Some(raw) = req.header("Authorization") else {
                return Some(RouteDecision::Rejected {
                    status: 401,
                    reason: "missing bearer authorization",
                });
            };
            let Some(token) = raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")) else {
                return Some(RouteDecision::Rejected {
                    status: 401,
                    reason: "malformed bearer authorization",
                });
            };
            let digest = sha256(token.trim().as_bytes());
            if ct_eq(&digest, token_sha256) {
                None
            } else {
                Some(RouteDecision::Rejected {
                    status: 403,
                    reason: "invalid bearer token",
                })
            }
        }
        AuthMode::Shibari {
            policy,
            required_scope,
        } => {
            let Some(verifier) = shibari else {
                return Some(RouteDecision::Rejected {
                    status: 401,
                    reason: "shibari verifier unavailable",
                });
            };
            let token = req
                .header("X-Shibari-Token")
                .or_else(|| {
                    req.header("Authorization")
                        .and_then(|v| v.strip_prefix("Shibari ").or_else(|| v.strip_prefix("Bearer ")))
                });
            let Some(tok) = token else {
                return Some(RouteDecision::Rejected {
                    status: 401,
                    reason: "missing shibari token",
                });
            };
            if verifier.verify(policy, required_scope.as_deref(), tok.trim()) {
                None
            } else {
                Some(RouteDecision::Rejected {
                    status: 403,
                    reason: "shibari policy denied",
                })
            }
        }
    }
}

pub fn apply_header_ops(headers: &mut Vec<(String, String)>, ops: &[HeaderOp]) {
    for op in ops {
        match op {
            HeaderOp::Set { name, value } => set_header(headers, name, value),
            HeaderOp::Append { name, value } => headers.push((name.clone(), value.clone())),
            HeaderOp::Remove { name } => headers.retain(|(k, _)| !k.eq_ignore_ascii_case(name)),
        }
    }
}

fn set_header(headers: &mut Vec<(String, String)>, name: &str, value: &str) {
    let mut replaced = false;
    headers.retain_mut(|(k, v)| {
        if k.eq_ignore_ascii_case(name) {
            if !replaced {
                *v = value.to_string();
                replaced = true;
                true
            } else {
                false
            }
        } else {
            true
        }
    });
    if !replaced {
        headers.push((name.to_string(), value.to_string()));
    }
}
