// SPDX-License-Identifier: GPL-3.0-only
//! Embedded Single-Binary Server Dashboard Workspace (zero-CDN dark-mode
//! HTML5/CSS/JS + strict CSP) and full JSON REST + SSE (`/api/v1/events`)
//! router. Pure `#![no_std]` + `alloc`.

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::fleet::PatchworkChannel;
use crate::fmt_fast::{
    ct_eq, has_control_or_c1, push_bool, push_hex_u64, push_json_escaped, push_json_opt_str,
    push_json_str, push_json_str_array, push_u64, push_u64_bytes,
};
use crate::manifest::{DenimPolicy, EngineSpec, KillSwitchMode};
use crate::network_admin::AclAction;
use crate::supervisor::{EngineRuntime, OpsEvent, OpsWorkspace};
use crate::telemetry::EngineMemoryStats;
use crate::tui::{execute_command, strip_ansi};

/// Strict Content-Security-Policy blocking all external origins and framing.
pub const STRICT_CSP: &str = "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'";

/// HTTP method supported by the embedded control-plane router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Options,
}

impl HttpMethod {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "GET" => Some(Self::Get),
            "POST" => Some(Self::Post),
            "OPTIONS" => Some(Self::Options),
            _ => None,
        }
    }
}

/// Minimal `#![no_std]` HTTP request representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: HttpMethod,
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub headers: BTreeMap<String, String>,
    pub body: String,
}

impl HttpRequest {
    pub fn new(method: HttpMethod, raw_target: &str, body: impl Into<String>) -> Self {
        let (path, query) = split_path_query(raw_target);
        Self {
            method,
            path,
            query,
            headers: BTreeMap::new(),
            body: body.into(),
        }
    }
}

/// Minimal `#![no_std]` HTTP response representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl HttpResponse {
    pub fn ok_json(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "application/json; charset=utf-8",
            headers: vec![
                (String::from("Cache-Control"), String::from("no-store")),
                (String::from("X-Content-Type-Options"), String::from("nosniff")),
            ],
            body,
        }
    }

    pub fn ok_html(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            headers: vec![
                (String::from("Content-Security-Policy"), String::from(STRICT_CSP)),
                (String::from("X-Content-Type-Options"), String::from("nosniff")),
                (String::from("X-Frame-Options"), String::from("DENY")),
                (String::from("Cache-Control"), String::from("no-cache")),
            ],
            body,
        }
    }

    pub fn ok_text(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/plain; charset=utf-8",
            headers: vec![(String::from("Cache-Control"), String::from("no-store"))],
            body,
        }
    }

    pub fn ok_sse(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream",
            headers: vec![
                (String::from("Cache-Control"), String::from("no-cache")),
                (String::from("Connection"), String::from("keep-alive")),
                (String::from("X-Accel-Buffering"), String::from("no")),
            ],
            body,
        }
    }

    pub fn error_json(status: u16, reason: &'static str, msg: &str) -> Self {
        let mut body = String::with_capacity(24 + msg.len());
        body.push_str("{\"ok\":false,\"error\":");
        push_json_str(&mut body, msg);
        body.push('}');
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            headers: vec![(String::from("Cache-Control"), String::from("no-store"))],
            body,
        }
    }

    /// Serialize into wire HTTP/1.1 bytes in a single pre-sized buffer.
    pub fn to_http1_bytes(&self) -> Vec<u8> {
        let mut cap = 64 + self.reason.len() + self.content_type.len() + self.body.len();
        for (k, v) in &self.headers {
            cap += k.len() + v.len() + 4;
        }
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(b"HTTP/1.1 ");
        push_u64_bytes(&mut out, self.status as u64);
        out.push(b' ');
        out.extend_from_slice(self.reason.as_bytes());
        out.extend_from_slice(b"\r\nContent-Type: ");
        out.extend_from_slice(self.content_type.as_bytes());
        out.extend_from_slice(b"\r\nContent-Length: ");
        push_u64_bytes(&mut out, self.body.len() as u64);
        out.extend_from_slice(b"\r\nConnection: close\r\n");
        for (k, v) in &self.headers {
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(v.as_bytes());
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(self.body.as_bytes());
        out
    }
}

/// Fast single-pass check that an HTTP header block contains no bare CR/LF
/// smuggling, C0 controls (except `\t` and valid `\r\n` pairs), DEL (`0x7F`),
/// or UTF-8 C1 (`U+0080..=U+009F`) control bytes.
#[inline]
fn head_has_forbidden_control(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'\r' {
            if i + 1 >= len || bytes[i + 1] != b'\n' {
                return true;
            }
            i += 2;
            continue;
        }
        if b == b'\n' || (b < 0x20 && b != b'\t') || b == 0x7F {
            return true;
        }
        if b == 0xC2 && i + 1 < len && (0x80..=0x9F).contains(&bytes[i + 1]) {
            return true;
        }
        i += 1;
    }
    false
}

/// Parse an HTTP/1.1 request buffer into an [`HttpRequest`].
/// Rejects control-character / CRLF smuggling in request target and headers.
pub fn parse_http_request(raw: &[u8]) -> Option<HttpRequest> {
    let text = core::str::from_utf8(raw).ok()?;
    let (head, body) = match text.find("\r\n\r\n") {
        Some(idx) => (&text[..idx], &text[idx + 4..]),
        None => (text, ""),
    };
    if head_has_forbidden_control(head.as_bytes()) {
        return None;
    }
    let mut lines = head.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = HttpMethod::parse(parts.next()?)?;
    let target = parts.next()?;
    if target.is_empty() {
        return None;
    }
    if let Some(version) = parts.next() {
        if !version.starts_with("HTTP/1.") {
            return None;
        }
    }
    if parts.next().is_some() {
        return None;
    }
    let (path, query) = split_path_query(target);
    let mut headers = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once(':')?;
        let k_trim = k.trim();
        if k_trim.is_empty() || k_trim.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return None;
        }
        headers.insert(k_trim.to_ascii_lowercase(), v.trim().to_string());
    }
    Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body: body.to_string(),
    })
}

/// Push an SSE header token stripped of CR/LF/control characters to prevent frame injection.
#[inline]
fn push_sse_safe_field(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == 0x7F {
            if start < i {
                out.push_str(&s[start..i]);
            }
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Write a single [`OpsEvent`] as an SSE wire frame directly into `out`.
fn write_sse_event_into(out: &mut String, ev: &OpsEvent) {
    out.push_str("id: ");
    push_u64(out, ev.id);
    out.push_str("\nevent: ");
    push_sse_safe_field(out, &ev.kind);
    out.push_str("\ndata: {\"id\":");
    push_u64(out, ev.id);
    out.push_str(",\"timestamp_ms\":");
    push_u64(out, ev.timestamp_ms);
    out.push_str(",\"kind\":");
    push_json_str(out, &ev.kind);
    out.push_str(",\"engine\":");
    push_json_opt_str(out, ev.engine.as_deref());
    out.push_str(",\"message\":");
    push_json_str(out, &ev.message);
    out.push_str("}\n\n");
}

/// Format a single [`OpsEvent`] as an SSE wire frame.
pub fn format_sse_event(ev: &OpsEvent) -> String {
    let cap = 96
        + ev.kind.len() * 2
        + ev.engine.as_ref().map_or(4, |e| e.len() + 2)
        + ev.message.len();
    let mut out = String::with_capacity(cap);
    write_sse_event_into(&mut out, ev);
    out
}

/// Authentication enforcement mode for `/api/v1/*` routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthModePolicy {
    /// Open access (suitable for localhost or trusted LAN).
    None,
    /// Require a valid Leeloo Multipass Bearer token or Shibari reverse-proxy identity header.
    Multipass,
}

impl AuthModePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Multipass => "multipass",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("none") {
            Some(Self::None)
        } else if t.eq_ignore_ascii_case("multipass") || t.eq_ignore_ascii_case("shibari") {
            Some(Self::Multipass)
        } else {
            None
        }
    }
}

/// Multipass / Shibari authentication middleware hook for `/api/v1/*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthMiddleware {
    pub mode: AuthModePolicy,
    /// Optional expected token secret; if `None` in `Multipass` mode, accepts
    /// any non-empty `mp_` / `shibari_` / `leeloo-` prefixed token or `X-Shibari-User`.
    pub expected_token: Option<String>,
}

impl Default for AuthMiddleware {
    fn default() -> Self {
        Self::none()
    }
}

impl AuthMiddleware {
    pub fn none() -> Self {
        Self {
            mode: AuthModePolicy::None,
            expected_token: None,
        }
    }

    pub fn multipass(expected_token: Option<String>) -> Self {
        Self {
            mode: AuthModePolicy::Multipass,
            expected_token,
        }
    }

    /// Validate an incoming [`HttpRequest`]. Returns `Ok(principal)` on success
    /// or `Err(401 HttpResponse)` when blocked.
    pub fn check_request(&self, req: &HttpRequest) -> Result<Option<String>, HttpResponse> {
        if self.mode == AuthModePolicy::None {
            return Ok(None);
        }
        // Always allow static UI shell, CORS preflight, and auth status probe.
        if req.method == HttpMethod::Options
            || req.path == "/"
            || req.path == "/index.html"
            || req.path == "/api/v1/auth/status"
        {
            return Ok(None);
        }
        if !req.path.starts_with("/api/v1/") {
            return Ok(None);
        }

        // 1. Check Shibari reverse-proxy authenticated user + token headers.
        if let Some(shibari_user) = req
            .headers
            .get("x-shibari-user")
            .filter(|u| !u.trim().is_empty() && !has_control_or_c1(u))
        {
            let sig = req
                .headers
                .get("x-shibari-token")
                .or_else(|| req.headers.get("x-multipass-token"));
            match (&self.expected_token, sig) {
                (Some(expected), Some(actual))
                    if !has_control_or_c1(actual) && ct_eq(actual.as_bytes(), expected.as_bytes()) =>
                {
                    return Ok(Some(shibari_user.clone()));
                }
                (None, Some(actual)) if !actual.trim().is_empty() && !has_control_or_c1(actual) => {
                    return Ok(Some(shibari_user.clone()));
                }
                (None, None) => {
                    return Ok(Some(shibari_user.clone()));
                }
                _ => {}
            }
        }

        // 2. Check Authorization: Bearer <token>, X-Multipass-Token, or ?token=... (for SSE EventSource).
        let bearer = req.headers.get("authorization").and_then(|v| {
            if !has_control_or_c1(v)
                && v.len() >= 7
                && v.as_bytes()[..7].eq_ignore_ascii_case(b"bearer ")
            {
                Some(v[7..].trim())
            } else {
                None
            }
        });
        let header_tok = req.headers.get("x-multipass-token").map(|s| s.as_str());
        let query_tok = req.query.get("token").map(|s| s.as_str());
        let presented = bearer.or(header_tok).or(query_tok);

        if let Some(tok) = presented.filter(|t| !has_control_or_c1(t)) {
            let valid = match &self.expected_token {
                Some(expected) => ct_eq(tok.as_bytes(), expected.as_bytes()),
                None => {
                    tok.starts_with("mp_")
                        || tok.starts_with("shibari_")
                        || tok.starts_with("leeloo-")
                }
            };
            if valid {
                return Ok(Some(String::from("multipass-user")));
            }
        }

        let mut resp = HttpResponse::error_json(
            401,
            "Unauthorized",
            "Multipass / Shibari authentication required for /api/v1/*",
        );
        resp.headers.push((
            String::from("WWW-Authenticate"),
            String::from("Bearer realm=\"SexOS-Multipass\""),
        ));
        Err(resp)
    }
}

/// Route an HTTP request with Multipass / Shibari auth middleware applied.
pub fn handle_http_with_auth(
    ws: &mut OpsWorkspace,
    req: &HttpRequest,
    auth: &AuthMiddleware,
    now_ms: u64,
) -> HttpResponse {
    if req.method == HttpMethod::Get && req.path == "/api/v1/auth/status" {
        return HttpResponse::ok_json(format!(
            "{{\"mode\":\"{}\",\"required\":{}}}",
            auth.mode.as_str(),
            auth.mode == AuthModePolicy::Multipass
        ));
    }
    if let Err(unauth) = auth.check_request(req) {
        return unauth;
    }
    handle_http(ws, req, now_ms)
}

/// Route an HTTP request against the live [`OpsWorkspace`].
pub fn handle_http(ws: &mut OpsWorkspace, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let path = req.path.as_str();
    match (req.method, path) {
        (HttpMethod::Get, "/") | (HttpMethod::Get, "/index.html") => {
            HttpResponse::ok_html(DASHBOARD_HTML.to_string())
        }
        (HttpMethod::Get, "/api/v1/auth/status") => {
            HttpResponse::ok_json(String::from("{\"mode\":\"none\",\"required\":false}"))
        }
        (HttpMethod::Get, "/api/v1/status") => HttpResponse::ok_json(serialize_status_json(ws)),
        (HttpMethod::Get, "/api/v1/engines") => HttpResponse::ok_json(serialize_engines_json(ws)),
        (HttpMethod::Get, "/api/v1/boot-plan") => match ws.boot_plan() {
            Ok(waves) => HttpResponse::ok_json(serialize_boot_plan_json(&waves)),
            Err(e) => HttpResponse::error_json(409, "Conflict", &e.to_string()),
        },
        (HttpMethod::Get, "/api/v1/doctor") => {
            let rep = ws.doctor();
            HttpResponse::ok_json(serialize_doctor_json(&rep))
        }
        (HttpMethod::Post, "/api/v1/doctor/fix") => {
            let fix = ws.fix(now_ms);
            HttpResponse::ok_json(serialize_fix_json(&fix))
        }
        (HttpMethod::Get, "/api/v1/snapshots") => {
            HttpResponse::ok_json(serialize_snapshots_json(ws))
        }
        (HttpMethod::Post, "/api/v1/snapshots") => {
            let reason = extract_param(req, "reason").unwrap_or_else(|| String::from("manual-webui"));
            let snap = ws.create_snapshot(&reason, now_ms);
            HttpResponse::ok_json(serialize_snapshot_obj(&snap))
        }
        (HttpMethod::Get, "/api/v1/routes") => HttpResponse::ok_json(serialize_routes_json(ws)),
        (HttpMethod::Get, "/api/v1/collar") => HttpResponse::ok_json(serialize_collar_json(ws)),
        (HttpMethod::Get, "/api/v1/manifest") => HttpResponse::ok_text(ws.manifest.to_toml()),
        (HttpMethod::Get, "/api/v1/backend") => HttpResponse::ok_json(serialize_backend_json(ws)),
        (HttpMethod::Get, "/api/v1/logs") => HttpResponse::ok_json(serialize_logs_json(ws, req)),
        (HttpMethod::Post, "/api/v1/terminal/exec") => handle_terminal_exec(ws, req, now_ms),
        (HttpMethod::Get, "/api/v1/fleet") => {
            ws.sync_fleet_local(now_ms);
            HttpResponse::ok_json(serialize_fleet_json(ws))
        }
        (_, p) if p.starts_with("/api/v1/fleet/") => handle_fleet_route(ws, req, p, now_ms),
        (HttpMethod::Get, "/api/v1/network") => HttpResponse::ok_json(serialize_network_json(ws)),
        (_, p) if p.starts_with("/api/v1/network/") => handle_network_route(ws, req, p, now_ms),
        (HttpMethod::Get, "/api/v1/events") => {
            let mut body = String::with_capacity(1024 + ws.events.len() * 140);
            body.push_str("event: status\ndata: ");
            write_status_json(&mut body, ws);
            body.push_str("\n\n");
            for ev in &ws.events {
                write_sse_event_into(&mut body, ev);
            }
            HttpResponse::ok_sse(body)
        }
        (HttpMethod::Post, p) if p.starts_with("/api/v1/preset/") => {
            let preset = &p["/api/v1/preset/".len()..];
            match ws.load_preset(preset, now_ms) {
                Ok(()) => HttpResponse::ok_json(serialize_status_json(ws)),
                Err(e) => HttpResponse::error_json(400, "Bad Request", &e.to_string()),
            }
        }
        (HttpMethod::Post, p) if p.starts_with("/api/v1/snapshots/") && p.ends_with("/rollback") => {
            let id = &p["/api/v1/snapshots/".len()..p.len() - "/rollback".len()];
            match ws.rollback_snapshot(id, now_ms) {
                Ok(res) => HttpResponse::ok_json(format!(
                    "{{\"ok\":true,\"snapshot_id\":\"{}\",\"restored_txg\":{},\"engines_restored\":{}}}",
                    json_escape(&res.snapshot_id),
                    res.restored_txg,
                    res.engines_restored
                )),
                Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
            }
        }
        (_, p) if p.starts_with("/api/v1/engines/") => handle_engine_route(ws, req, p, now_ms),
        (HttpMethod::Options, _) => HttpResponse::ok_text(String::new()),
        _ => HttpResponse::error_json(404, "Not Found", &format!("unknown route '{}'", path)),
    }
}

fn handle_engine_route(
    ws: &mut OpsWorkspace,
    req: &HttpRequest,
    path: &str,
    now_ms: u64,
) -> HttpResponse {
    let rest = &path["/api/v1/engines/".len()..];
    let mut segs = rest.split('/');
    let Some(name) = segs.next().filter(|s| !s.is_empty()) else {
        return HttpResponse::error_json(400, "Bad Request", "missing engine name");
    };
    let action = segs.next();

    match (req.method, action) {
        (HttpMethod::Get, None) => match serialize_single_engine_json(ws, name) {
            Some(json) => HttpResponse::ok_json(json),
            None => HttpResponse::error_json(404, "Not Found", &format!("engine '{}' not found", name)),
        },
        (HttpMethod::Post, Some("start")) => match ws.start_engine(name, now_ms) {
            Ok(()) => {
                let _ = ws.report_health(name, true, "started via API", now_ms);
                HttpResponse::ok_json(serialize_single_engine_json(ws, name).unwrap_or_default())
            }
            Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
        },
        (HttpMethod::Post, Some("stop")) => match ws.stop_engine(name, now_ms) {
            Ok(()) => HttpResponse::ok_json(serialize_single_engine_json(ws, name).unwrap_or_default()),
            Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
        },
        (HttpMethod::Post, Some("restart")) => match ws.restart_engine(name, now_ms) {
            Ok(()) => HttpResponse::ok_json(serialize_single_engine_json(ws, name).unwrap_or_default()),
            Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
        },
        (HttpMethod::Post, Some("toggle")) => match ws.toggle_engine(name, now_ms) {
            Ok(_) => HttpResponse::ok_json(serialize_single_engine_json(ws, name).unwrap_or_default()),
            Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
        },
        (HttpMethod::Post, Some("denim")) => {
            if let Some(pol_str) = extract_param(req, "policy") {
                let Some(policy) = DenimPolicy::parse(&pol_str) else {
                    return HttpResponse::error_json(
                        400,
                        "Bad Request",
                        &format!("invalid denim policy '{}'", pol_str),
                    );
                };
                match ws.set_denim_policy(name, policy, true, now_ms) {
                    Ok(reclaimed) => {
                        let mut out = String::with_capacity(72 + name.len());
                        out.push_str("{\"ok\":true,\"engine\":");
                        push_json_str(&mut out, name);
                        out.push_str(",\"policy\":\"");
                        out.push_str(policy.as_str());
                        out.push_str("\",\"reclaimed_kib\":");
                        push_u64(&mut out, reclaimed);
                        out.push('}');
                        HttpResponse::ok_json(out)
                    }
                    Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
                }
            } else {
                match ws.sweep_denim(Some(name), now_ms) {
                    Ok(reclaimed) => {
                        let mut out = String::with_capacity(56 + name.len());
                        out.push_str("{\"ok\":true,\"engine\":");
                        push_json_str(&mut out, name);
                        out.push_str(",\"reclaimed_kib\":");
                        push_u64(&mut out, reclaimed);
                        out.push('}');
                        HttpResponse::ok_json(out)
                    }
                    Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
                }
            }
        }
        (HttpMethod::Post, Some("hotswap")) => {
            let simulate_fail = extract_param(req, "fail").as_deref() == Some("true");
            match ws.begin_hotswap(name, now_ms) {
                Ok(_) => match ws.complete_hotswap(name, !simulate_fail, now_ms) {
                    Ok(cap) => HttpResponse::ok_json(format!(
                        "{{\"ok\":{},\"engine\":\"{}\",\"capsule_id\":\"{}\",\"phase\":\"{}\",\"generation\":{},\"pre_snapshot_id\":\"{}\"}}",
                        !simulate_fail,
                        json_escape(&cap.engine),
                        json_escape(&cap.capsule_id),
                        cap.phase.as_str(),
                        if simulate_fail { cap.from_generation } else { cap.to_generation },
                        json_escape(&cap.pre_snapshot_id)
                    )),
                    Err(e) => HttpResponse::error_json(500, "Internal Server Error", &e.to_string()),
                },
                Err(e) => HttpResponse::error_json(409, "Conflict", &e.to_string()),
            }
        }
        (HttpMethod::Post, Some("vpn")) => {
            let ks = extract_param(req, "kill_switch").and_then(|s| KillSwitchMode::parse(&s));
            let reg = extract_param(req, "vpn_egress").map(|s| if s.is_empty() { None } else { Some(s) });
            let guard = extract_param(req, "dns_leak_guard").map(|s| s == "true");
            match ws.update_vpn_policy(name, ks, reg, guard, now_ms) {
                Ok(()) => HttpResponse::ok_json(serialize_single_engine_json(ws, name).unwrap_or_default()),
                Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
            }
        }
        _ => HttpResponse::error_json(404, "Not Found", &format!("unknown engine endpoint '{}'", path)),
    }
}

// ============================================================================
// Zero-dep single-buffer JSON serialization helpers
// ============================================================================

fn write_status_json(out: &mut String, ws: &OpsWorkspace) {
    let denim = ws.telemetry.denim_summary();

    let mut active_region: Option<&str> = None;
    let mut strict_count = 0usize;
    let mut dns_guard = true;
    let mut enabled_count = 0usize;
    for eng in &ws.manifest.engines {
        if eng.enabled {
            enabled_count += 1;
        }
        if let Some(ref reg) = eng.vpn_egress {
            if active_region.is_none() {
                active_region = Some(reg.as_str());
            }
            if !eng.dns_leak_guard {
                dns_guard = false;
            }
        }
        if eng.kill_switch == KillSwitchMode::Strict {
            strict_count += 1;
        }
    }

    let healthy_count = ws
        .runtimes
        .values()
        .filter(|r| r.state == crate::supervisor::EngineState::Healthy)
        .count();
    let (doctor_healthy, doctor_findings) = ws.doctor_summary();

    out.push_str("{\"hostname\":");
    push_json_str(out, &ws.telemetry.host.hostname);
    out.push_str(",\"profile\":\"");
    out.push_str(ws.manifest.server.profile.as_str());
    out.push_str("\",\"edition\":");
    push_json_str(out, &ws.manifest.server.edition);
    out.push_str(",\"ota_channel\":");
    push_json_str(out, &ws.manifest.server.ota_channel);
    out.push_str(",\"uptime_secs\":");
    push_u64(out, ws.telemetry.host.uptime_secs);
    out.push_str(",\"cpu_cores\":");
    push_u64(out, ws.telemetry.host.cpu_cores as u64);
    out.push_str(",\"cpu_usage_pct_x10\":");
    push_u64(out, ws.telemetry.host.cpu_usage_pct_x10 as u64);
    out.push_str(",\"vpn_cpu_pct_x10\":");
    push_u64(out, ws.telemetry.host.vpn_cpu_pct_x10 as u64);
    out.push_str(",\"ram_total_mib\":");
    push_u64(out, ws.telemetry.host.ram_total_mib as u64);
    out.push_str(",\"ram_resident_kib\":");
    push_u64(out, denim.total_resident_kib);
    out.push_str(",\"denim_active_kib\":");
    push_u64(out, denim.active_working_set_kib);
    out.push_str(",\"denim_uncompressed_kib\":");
    push_u64(out, denim.denim_uncompressed_kib);
    out.push_str(",\"denim_slab_kib\":");
    push_u64(out, denim.denim_slab_kib);
    out.push_str(",\"denim_saved_kib\":");
    push_u64(out, denim.total_saved_kib);
    out.push_str(",\"denim_ratio_x100\":");
    push_u64(out, denim.aggregate_ratio_x100 as u64);
    out.push_str(",\"swap_total_mib\":");
    push_u64(out, ws.telemetry.host.swap_total_mib as u64);
    out.push_str(",\"swap_used_mib\":");
    push_u64(out, ws.telemetry.host.swap_used_mib as u64);
    out.push_str(",\"engines_total\":");
    push_u64(out, ws.manifest.engines.len() as u64);
    out.push_str(",\"engines_enabled\":");
    push_u64(out, enabled_count as u64);
    out.push_str(",\"engines_healthy\":");
    push_u64(out, healthy_count as u64);
    out.push_str(",\"doctor_healthy\":");
    push_bool(out, doctor_healthy);
    out.push_str(",\"doctor_findings\":");
    push_u64(out, doctor_findings as u64);
    out.push_str(",\"snapshots_count\":");
    push_u64(out, ws.snapshots.len() as u64);
    out.push_str(",\"vpn_region\":");
    push_json_opt_str(out, active_region);
    out.push_str(",\"vpn_strict_count\":");
    push_u64(out, strict_count as u64);
    out.push_str(",\"vpn_dns_leak_guard\":");
    push_bool(out, dns_guard);
    out.push_str(",\"disks\":[");
    for (i, d) in ws.telemetry.host.disks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"device\":");
        push_json_str(out, &d.device);
        out.push_str(",\"model\":");
        push_json_str(out, &d.model);
        out.push_str(",\"protocol\":\"");
        out.push_str(d.protocol.as_str());
        out.push_str("\",\"capacity_gib\":");
        push_u64(out, d.capacity_gib);
        out.push_str(",\"used_gib\":");
        push_u64(out, d.used_gib);
        out.push_str(",\"temp_c\":");
        push_u64(out, d.temp_c as u64);
        out.push_str(",\"wear_pct\":");
        push_u64(out, d.wear_pct as u64);
        out.push_str(",\"smart_healthy\":");
        push_bool(out, d.smart_healthy);
        out.push('}');
    }
    out.push_str("]}");
}

pub fn serialize_status_json(ws: &OpsWorkspace) -> String {
    let mut out = String::with_capacity(640 + ws.telemetry.host.disks.len() * 144);
    write_status_json(&mut out, ws);
    out
}

fn write_engine_json(
    out: &mut String,
    eng: &EngineSpec,
    rt: &EngineRuntime,
    mem: Option<&EngineMemoryStats>,
) {
    let (active_kib, uncomp_kib, slab_kib, ratio_x100) = match mem {
        Some(m) => (
            m.active_working_set_kib,
            m.denim_uncompressed_kib,
            m.denim_slab_kib,
            m.compression_ratio_x100(),
        ),
        None => (0, 0, 0, 100),
    };

    out.push_str("{\"name\":");
    push_json_str(out, &eng.name);
    out.push_str(",\"description\":");
    push_json_str(out, &eng.description);
    out.push_str(",\"enabled\":");
    push_bool(out, eng.enabled);
    out.push_str(",\"binary\":");
    push_json_str(out, &eng.binary);
    out.push_str(",\"pku_key\":");
    push_u64(out, eng.pku_key as u64);
    out.push_str(",\"state\":\"");
    out.push_str(rt.state.as_str());
    out.push_str("\",\"pd_id\":");
    push_u64(out, rt.pd_id as u64);
    out.push_str(",\"generation\":");
    push_u64(out, rt.generation as u64);
    out.push_str(",\"restart_count\":");
    push_u64(out, rt.restart_count as u64);
    out.push_str(",\"uptime_secs\":");
    push_u64(out, rt.uptime_secs);
    out.push_str(",\"denim_policy\":\"");
    out.push_str(eng.denim_policy.as_str());
    out.push_str("\",\"ram_cap_mib\":");
    push_u64(out, eng.ram_cap_mib as u64);
    out.push_str(",\"active_kib\":");
    push_u64(out, active_kib);
    out.push_str(",\"denim_uncompressed_kib\":");
    push_u64(out, uncomp_kib);
    out.push_str(",\"denim_slab_kib\":");
    push_u64(out, slab_kib);
    out.push_str(",\"compression_ratio_x100\":");
    push_u64(out, ratio_x100 as u64);
    out.push_str(",\"kill_switch\":\"");
    out.push_str(eng.kill_switch.as_str());
    out.push_str("\",\"vpn_egress\":");
    push_json_opt_str(out, eng.vpn_egress.as_deref());
    out.push_str(",\"dns_leak_guard\":");
    push_bool(out, eng.dns_leak_guard);
    out.push_str(",\"depends_on\":");
    push_json_str_array(out, &eng.depends_on);
    out.push_str(",\"caps\":");
    push_json_str_array(out, &eng.caps);
    out.push_str(",\"routes_count\":");
    push_u64(out, eng.routes.len() as u64);
    out.push_str(",\"timers_count\":");
    push_u64(out, eng.timers.len() as u64);
    out.push('}');
}

pub fn serialize_engines_json(ws: &OpsWorkspace) -> String {
    let mut out = String::with_capacity(16 + ws.manifest.engines.len() * 512);
    out.push('[');
    let mut first = true;
    for eng in &ws.manifest.engines {
        let Some(rt) = ws.runtimes.get(&eng.name) else {
            continue;
        };
        if !first {
            out.push(',');
        }
        first = false;
        write_engine_json(&mut out, eng, rt, ws.telemetry.engines.get(&eng.name));
    }
    out.push(']');
    out
}

pub fn serialize_single_engine_json(ws: &OpsWorkspace, name: &str) -> Option<String> {
    let eng = ws.manifest.engine(name)?;
    let rt = ws.runtimes.get(name)?;
    let mut out = String::with_capacity(512);
    write_engine_json(&mut out, eng, rt, ws.telemetry.engines.get(name));
    Some(out)
}

fn serialize_boot_plan_json(waves: &[crate::supervisor::BootWave]) -> String {
    let mut out = String::with_capacity(32 + waves.len() * 80);
    out.push_str("{\"waves\":[");
    for (i, w) in waves.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"wave\":");
        push_u64(&mut out, w.wave_index as u64);
        out.push_str(",\"engines\":");
        push_json_str_array(&mut out, &w.engines);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn serialize_doctor_json(rep: &crate::supervisor::DoctorReport) -> String {
    let mut out = String::with_capacity(32 + rep.findings.len() * 140);
    out.push_str("{\"healthy\":");
    push_bool(&mut out, rep.healthy);
    out.push_str(",\"findings\":[");
    for (i, f) in rep.findings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"severity\":\"");
        out.push_str(f.severity.as_str());
        out.push_str("\",\"engine\":");
        push_json_opt_str(&mut out, f.engine.as_deref());
        out.push_str(",\"code\":");
        push_json_str(&mut out, &f.code);
        out.push_str(",\"message\":");
        push_json_str(&mut out, &f.message);
        out.push_str(",\"auto_fixable\":");
        push_bool(&mut out, f.auto_fixable);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn serialize_fix_json(fix: &crate::supervisor::FixReport) -> String {
    let mut out = String::with_capacity(64 + fix.actions_taken.len() * 64);
    out.push_str("{\"ok\":true,\"actions_taken\":");
    push_json_str_array(&mut out, &fix.actions_taken);
    out.push_str(",\"remaining_issues\":");
    push_u64(&mut out, fix.remaining_issues as u64);
    out.push('}');
    out
}

fn write_snapshot_obj(out: &mut String, s: &crate::supervisor::SnapshotRecord) {
    out.push_str("{\"id\":");
    push_json_str(out, &s.id);
    out.push_str(",\"created_at_ms\":");
    push_u64(out, s.created_at_ms);
    out.push_str(",\"reason\":");
    push_json_str(out, &s.reason);
    out.push_str(",\"root_txg\":");
    push_u64(out, s.root_txg);
    out.push_str(",\"manifest_hash\":\"");
    push_hex_u64(out, s.manifest_hash);
    out.push_str("\",\"cow_bytes_saved\":");
    push_u64(out, s.cow_bytes_saved);
    out.push('}');
}

fn serialize_snapshots_json(ws: &OpsWorkspace) -> String {
    let mut out = String::with_capacity(16 + ws.snapshots.len() * 144);
    out.push('[');
    for (i, s) in ws.snapshots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_snapshot_obj(&mut out, s);
    }
    out.push(']');
    out
}

fn serialize_snapshot_obj(s: &crate::supervisor::SnapshotRecord) -> String {
    let mut out = String::with_capacity(144);
    write_snapshot_obj(&mut out, s);
    out
}

fn serialize_routes_json(ws: &OpsWorkspace) -> String {
    let mut out = String::with_capacity(64 + ws.manifest.engines.len() * 160);
    out.push('[');
    let mut first = true;
    for eng in &ws.manifest.engines {
        for r in &eng.routes {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str("{\"engine\":");
            push_json_str(&mut out, &eng.name);
            out.push_str(",\"host\":");
            push_json_str(&mut out, &r.host);
            out.push_str(",\"upstream\":");
            push_json_str(&mut out, &r.upstream);
            out.push_str(",\"tls\":\"");
            out.push_str(r.tls.as_str());
            out.push_str("\",\"auth\":\"");
            out.push_str(r.auth.as_str());
            out.push_str("\",\"css_inject\":");
            push_json_opt_str(&mut out, r.css_inject.as_deref());
            out.push('}');
        }
    }
    out.push(']');
    out
}

fn serialize_collar_json(ws: &OpsWorkspace) -> String {
    let entries = ws.telemetry.audit_collar(&ws.manifest);
    let mut out = String::with_capacity(64 + entries.len() * 240);
    out.push('[');
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"engine\":");
        push_json_str(&mut out, &e.engine);
        out.push_str(",\"pku_key\":");
        push_u64(&mut out, e.pku_key as u64);
        out.push_str(",\"runtime_mint\":");
        push_bool(&mut out, e.runtime_mint);
        out.push_str(",\"capabilities\":");
        push_json_str_array(&mut out, &e.capabilities);
        out.push_str(",\"vpn_egress\":");
        push_json_opt_str(&mut out, e.vpn_egress.as_deref());
        out.push_str(",\"kill_switch\":\"");
        out.push_str(e.kill_switch.as_str());
        out.push_str("\",\"dns_leak_guard\":");
        push_bool(&mut out, e.dns_leak_guard);
        out.push_str(",\"audit_ok\":");
        push_bool(&mut out, e.audit_ok);
        out.push_str(",\"warnings\":");
        push_json_str_array(&mut out, &e.warnings);
        out.push('}');
    }
    out.push(']');
    out
}

fn handle_terminal_exec(ws: &mut OpsWorkspace, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let raw_cmd = extract_param(req, "command")
        .or_else(|| extract_param(req, "cmd"))
        .unwrap_or_default();
    let cmd = raw_cmd.trim();
    if cmd.is_empty() {
        return HttpResponse::error_json(400, "Bad Request", "missing 'command' parameter");
    }
    let res = execute_command(ws, cmd, now_ms, false);
    let safe_output = strip_ansi(&res.text);
    ws.push_event(
        now_ms,
        "terminal.exec",
        None,
        format!("Web terminal executed: {}", cmd),
    );
    let mut out = String::with_capacity(
        80 + cmd.len() + safe_output.len() + ws.manifest.server.hostname.len(),
    );
    out.push_str("{\"ok\":");
    push_bool(&mut out, res.ok);
    out.push_str(",\"command\":");
    push_json_str(&mut out, cmd);
    out.push_str(",\"output\":");
    push_json_str(&mut out, &safe_output);
    out.push_str(",\"hostname\":");
    push_json_str(&mut out, &ws.manifest.server.hostname);
    out.push_str(",\"exit_requested\":");
    push_bool(&mut out, res.exit_requested);
    out.push('}');
    HttpResponse::ok_json(out)
}

fn handle_fleet_route(
    ws: &mut OpsWorkspace,
    req: &HttpRequest,
    path: &str,
    now_ms: u64,
) -> HttpResponse {
    let rest = &path["/api/v1/fleet/".len()..];
    let segs: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
    match (req.method, segs.as_slice()) {
        (HttpMethod::Post, ["x9", id, "remount"]) => match ws.fleet.remount_x9(id, now_ms) {
            Ok(m) => {
                let msg = format!(
                    "Remounted X9 '{}' ({}:{} -> {}:{})",
                    m.id, m.source_node, m.source_export, m.target_node, m.mount_point
                );
                ws.push_event(now_ms, "fleet.x9", None, msg);
                HttpResponse::ok_json(serialize_fleet_json(ws))
            }
            Err(e) => HttpResponse::error_json(404, "Not Found", &e),
        },
        (HttpMethod::Post, ["x9", id, "unmount"]) => match ws.fleet.unmount_x9(id, now_ms) {
            Ok(m) => {
                let msg = format!("Unmounted X9 '{}'", m.id);
                ws.push_event(now_ms, "fleet.x9", None, msg);
                HttpResponse::ok_json(serialize_fleet_json(ws))
            }
            Err(e) => HttpResponse::error_json(404, "Not Found", &e),
        },
        (HttpMethod::Post, ["replication", id, "trigger"]) => {
            let txg = ws.allocate_txg();
            match ws.fleet.trigger_replication(id, txg, now_ms) {
                Ok(job) => {
                    let msg = format!(
                        "SEXFS2 send/receive '{}' synced txg {} ({} -> {})",
                        job.id, job.last_txg, job.source_node, job.target_node
                    );
                    ws.push_event(now_ms, "fleet.replication", None, msg);
                    HttpResponse::ok_json(serialize_fleet_json(ws))
                }
                Err(e) => HttpResponse::error_json(404, "Not Found", &e),
            }
        }
        (HttpMethod::Post, ["replication", id, "toggle"]) => match ws.fleet.toggle_replication(id) {
            Ok(enabled) => {
                ws.push_event(
                    now_ms,
                    "fleet.replication",
                    None,
                    format!("Replication '{}' enabled={}", id, enabled),
                );
                HttpResponse::ok_json(serialize_fleet_json(ws))
            }
            Err(e) => HttpResponse::error_json(404, "Not Found", &e),
        },
        (HttpMethod::Post, ["ota", "channel"]) => {
            let ch_str = extract_param(req, "channel").unwrap_or_default();
            let Some(ch) = PatchworkChannel::parse(&ch_str) else {
                return HttpResponse::error_json(
                    400,
                    "Bad Request",
                    &format!(
                        "invalid Patchwork channel '{}' (expected stable|beta|canary)",
                        ch_str
                    ),
                );
            };
            ws.fleet.set_ota_channel(ch, now_ms);
            ws.push_event(
                now_ms,
                "fleet.ota",
                None,
                format!("Switched Patchwork OTA channel to '{}'", ch.as_str()),
            );
            HttpResponse::ok_json(serialize_fleet_json(ws))
        }
        (HttpMethod::Post, ["ota", "stage"]) => {
            let ver = extract_param(req, "version");
            let staged = ws.fleet.stage_ota(ver.as_deref(), now_ms);
            ws.push_event(
                now_ms,
                "fleet.ota",
                None,
                format!("Staged signed Patchwork OTA '{}'", staged),
            );
            HttpResponse::ok_json(serialize_fleet_json(ws))
        }
        (HttpMethod::Post, ["ota", "rollout"]) => {
            let snap = ws.create_snapshot("pre-patchwork-ota", now_ms);
            match ws.fleet.apply_ota(&snap.id, now_ms) {
                Ok(ver) => {
                    ws.push_event(
                        now_ms,
                        "fleet.ota",
                        None,
                        format!(
                            "Rolled out signed Patchwork OTA '{}' (pre-snap {})",
                            ver, snap.id
                        ),
                    );
                    HttpResponse::ok_json(serialize_fleet_json(ws))
                }
                Err(e) => HttpResponse::error_json(409, "Conflict", &e),
            }
        }
        (HttpMethod::Post, ["ota", "rollback"]) => {
            let ver = ws.fleet.rollback_ota(now_ms);
            ws.push_event(
                now_ms,
                "fleet.ota",
                None,
                format!("Rolled back Patchwork OTA to '{}'", ver),
            );
            HttpResponse::ok_json(serialize_fleet_json(ws))
        }
        _ => HttpResponse::error_json(404, "Not Found", &format!("unknown fleet route '{}'", path)),
    }
}

fn handle_network_route(
    ws: &mut OpsWorkspace,
    req: &HttpRequest,
    path: &str,
    now_ms: u64,
) -> HttpResponse {
    let rest = &path["/api/v1/network/".len()..];
    let segs: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
    match (req.method, segs.as_slice()) {
        (HttpMethod::Post, ["nodes", id, "approve-route"]) => {
            let cidr = extract_param(req, "cidr").unwrap_or_default();
            match ws.network.approve_subnet_route(id, &cidr) {
                Ok(n) => {
                    let msg = format!("Approved Headscale route '{}' on '{}'", cidr, n.hostname);
                    ws.push_event(now_ms, "network.route", None, msg);
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(400, "Bad Request", &e),
            }
        }
        (HttpMethod::Post, ["nodes", id, "revoke-route"]) => {
            let cidr = extract_param(req, "cidr").unwrap_or_default();
            match ws.network.revoke_subnet_route(id, &cidr) {
                Ok(n) => {
                    let msg = format!("Revoked Headscale route '{}' on '{}'", cidr, n.hostname);
                    ws.push_event(now_ms, "network.route", None, msg);
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(400, "Bad Request", &e),
            }
        }
        (HttpMethod::Post, ["nodes", id, "exit-node"]) => {
            let approved = extract_param(req, "approved").and_then(|v| match v.as_str() {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            });
            match ws.network.toggle_exit_node(id, approved) {
                Ok(n) => {
                    let msg = format!(
                        "Headscale exit-node on '{}' -> {}",
                        n.hostname,
                        if n.exit_node_approved {
                            "approved"
                        } else {
                            "disabled"
                        }
                    );
                    ws.push_event(now_ms, "network.exit_node", None, msg);
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(404, "Not Found", &e),
            }
        }
        (HttpMethod::Post, ["tokens"]) => {
            let user = extract_param(req, "user").unwrap_or_else(|| String::from("admin"));
            let reusable = extract_param(req, "reusable").as_deref() == Some("true");
            let ephemeral = extract_param(req, "ephemeral").as_deref() == Some("true");
            let tags_raw = extract_param(req, "tags").unwrap_or_else(|| String::from("tag:client"));
            let tags: Vec<String> = tags_raw
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let tok = ws
                .network
                .generate_join_token(&user, reusable, ephemeral, tags, 3600, now_ms);
            ws.push_event(
                now_ms,
                "network.token",
                None,
                format!(
                    "Generated 1-tap Wink/preauth token '{}' for '{}'",
                    tok.id, tok.user
                ),
            );
            HttpResponse::ok_json(format!(
                "{{\"ok\":true,\"id\":\"{}\",\"token\":\"{}\",\"wink_uri\":\"{}\",\"user\":\"{}\",\"reusable\":{},\"ephemeral\":{},\"expires_at_ms\":{}}}",
                json_escape(&tok.id),
                json_escape(&tok.token),
                json_escape(&tok.wink_uri),
                json_escape(&tok.user),
                tok.reusable,
                tok.ephemeral,
                tok.expires_at_ms
            ))
        }
        (HttpMethod::Post, ["acls"]) => {
            let action_str = extract_param(req, "action").unwrap_or_else(|| String::from("allow"));
            let Some(action) = AclAction::parse(&action_str) else {
                return HttpResponse::error_json(400, "Bad Request", "invalid ACL action (allow|deny)");
            };
            let src: Vec<String> = extract_param(req, "src")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let dst: Vec<String> = extract_param(req, "dst")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let comment = extract_param(req, "comment").unwrap_or_default();
            match ws.network.add_acl_rule(action, src, dst, comment) {
                Ok(rule) => {
                    ws.push_event(
                        now_ms,
                        "network.acl",
                        None,
                        format!(
                            "Added Headscale ACL rule '{}' ({})",
                            rule.id,
                            rule.action.as_str()
                        ),
                    );
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(400, "Bad Request", &e),
            }
        }
        (HttpMethod::Post, ["acls", id, "delete"]) => match ws.network.remove_acl_rule(id) {
            Ok(()) => {
                ws.push_event(now_ms, "network.acl", None, format!("Removed ACL '{}'", id));
                HttpResponse::ok_json(serialize_network_json(ws))
            }
            Err(e) => HttpResponse::error_json(404, "Not Found", &e),
        },
        (HttpMethod::Post, ["dns", "adblock"]) => {
            let enabled = extract_param(req, "enabled").and_then(|v| match v.as_str() {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            });
            let next = ws.network.toggle_adblock(enabled);
            ws.push_event(
                now_ms,
                "network.dns",
                None,
                format!("sexdns AdBlock -> {}", if next { "ON" } else { "OFF" }),
            );
            HttpResponse::ok_json(serialize_network_json(ws))
        }
        (HttpMethod::Post, ["dns", "blocklists", id, "toggle"]) => {
            match ws.network.toggle_blocklist(id) {
                Ok(enabled) => {
                    ws.push_event(
                        now_ms,
                        "network.dns",
                        None,
                        format!("sexdns blocklist '{}' enabled={}", id, enabled),
                    );
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(404, "Not Found", &e),
            }
        }
        (HttpMethod::Post, ["dns", "rewrites"]) => {
            let pattern = extract_param(req, "pattern").unwrap_or_default();
            let target = extract_param(req, "target").unwrap_or_default();
            let rtype = extract_param(req, "record_type").unwrap_or_else(|| String::from("A"));
            let comment = extract_param(req, "comment").unwrap_or_default();
            match ws.network.add_rewrite(&pattern, &target, &rtype, &comment) {
                Ok(rw) => {
                    ws.push_event(
                        now_ms,
                        "network.dns",
                        None,
                        format!("Added sexdns rewrite '{}' -> {}", rw.pattern, rw.target),
                    );
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(400, "Bad Request", &e),
            }
        }
        (HttpMethod::Post, ["dns", "rewrites", id, "delete"]) => {
            match ws.network.remove_rewrite(id) {
                Ok(()) => {
                    ws.push_event(
                        now_ms,
                        "network.dns",
                        None,
                        format!("Removed sexdns rewrite '{}'", id),
                    );
                    HttpResponse::ok_json(serialize_network_json(ws))
                }
                Err(e) => HttpResponse::error_json(404, "Not Found", &e),
            }
        }
        _ => HttpResponse::error_json(404, "Not Found", &format!("unknown network route '{}'", path)),
    }
}

pub fn serialize_backend_json(ws: &OpsWorkspace) -> String {
    let mut out = String::with_capacity(96 + ws.backend.subsystems.len() * 96);
    out.push_str("{\"name\":");
    push_json_str(&mut out, &ws.backend.name);
    out.push_str(",\"kind\":\"");
    out.push_str(ws.backend.kind.as_str());
    out.push_str("\",\"subsystems\":[");
    for (i, s) in ws.backend.subsystems.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"subsystem\":");
        push_json_str(&mut out, &s.subsystem);
        out.push_str(",\"endpoint\":");
        push_json_str(&mut out, &s.endpoint);
        out.push_str(",\"connected\":");
        push_bool(&mut out, s.connected);
        out.push_str(",\"latency_us\":");
        push_u64(&mut out, s.latency_us as u64);
        out.push('}');
    }
    out.push_str("]}");
    out
}

pub fn serialize_logs_json(ws: &OpsWorkspace, req: &HttpRequest) -> String {
    let engine_filter = req
        .query
        .get("engine")
        .map(|s| s.as_str())
        .filter(|s| !s.is_empty());
    let kind_filter = req
        .query
        .get("kind")
        .map(|s| s.as_str())
        .filter(|s| !s.is_empty());
    let limit = req
        .query
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100)
        .min(256);

    if limit == 0 || ws.events.is_empty() {
        return String::from("[]");
    }

    // Reverse bounded scan collects at most `limit` newest matching events in stack array.
    let mut matched_idx = [0usize; 256];
    let mut count = 0usize;
    for (idx, ev) in ws.events.iter().enumerate().rev() {
        if let Some(ef) = engine_filter {
            if ev.engine.as_deref() != Some(ef) {
                continue;
            }
        }
        if let Some(kf) = kind_filter {
            if !ev.kind.contains(kf) {
                continue;
            }
        }
        matched_idx[count] = idx;
        count += 1;
        if count >= limit {
            break;
        }
    }

    let mut out = String::with_capacity(16 + count * 128);
    out.push('[');
    for (pos, &ev_idx) in matched_idx[..count].iter().rev().enumerate() {
        if pos > 0 {
            out.push(',');
        }
        let ev = &ws.events[ev_idx];
        out.push_str("{\"id\":");
        push_u64(&mut out, ev.id);
        out.push_str(",\"timestamp_ms\":");
        push_u64(&mut out, ev.timestamp_ms);
        out.push_str(",\"kind\":");
        push_json_str(&mut out, &ev.kind);
        out.push_str(",\"engine\":");
        push_json_opt_str(&mut out, ev.engine.as_deref());
        out.push_str(",\"message\":");
        push_json_str(&mut out, &ev.message);
        out.push('}');
    }
    out.push(']');
    out
}

pub fn serialize_fleet_json(ws: &OpsWorkspace) -> String {
    let f = &ws.fleet;
    let sum = f.health_summary();
    let cap = 384
        + f.nodes.len() * 240
        + f.x9_mounts.len() * 200
        + f.replications.len() * 240
        + f.ota.nodes.len() * 128;
    let mut out = String::with_capacity(cap);

    out.push_str("{\"local_hostname\":");
    push_json_str(&mut out, &f.local_hostname);
    out.push_str(",\"summary\":{\"nodes_online\":");
    push_u64(&mut out, sum.nodes_online as u64);
    out.push_str(",\"nodes_total\":");
    push_u64(&mut out, sum.nodes_total as u64);
    out.push_str(",\"mounts_healthy\":");
    push_u64(&mut out, sum.mounts_healthy as u64);
    out.push_str(",\"mounts_total\":");
    push_u64(&mut out, sum.mounts_total as u64);
    out.push_str(",\"replications_healthy\":");
    push_u64(&mut out, sum.replications_healthy as u64);
    out.push_str(",\"replications_total\":");
    push_u64(&mut out, sum.replications_total as u64);
    out.push_str("},\"nodes\":[");

    for (i, n) in f.nodes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"hostname\":");
        push_json_str(&mut out, &n.hostname);
        out.push_str(",\"role\":\"");
        out.push_str(n.role.as_str());
        out.push_str("\",\"is_local\":");
        push_bool(&mut out, n.is_local);
        out.push_str(",\"tailnet_ip\":");
        push_json_str(&mut out, &n.tailnet_ip);
        out.push_str(",\"addr\":");
        push_json_str(&mut out, &n.public_or_lan_addr);
        out.push_str(",\"status\":\"");
        out.push_str(n.status.as_str());
        out.push_str("\",\"latency_ms\":");
        push_u64(&mut out, n.latency_ms as u64);
        out.push_str(",\"cpu_usage_pct_x10\":");
        push_u64(&mut out, n.cpu_usage_pct_x10 as u64);
        out.push_str(",\"ram_resident_mib\":");
        push_u64(&mut out, n.ram_resident_mib as u64);
        out.push_str(",\"ram_total_mib\":");
        push_u64(&mut out, n.ram_total_mib as u64);
        out.push_str(",\"engines_healthy\":");
        push_u64(&mut out, n.engines_healthy as u64);
        out.push_str(",\"engines_total\":");
        push_u64(&mut out, n.engines_total as u64);
        out.push_str(",\"os_version\":");
        push_json_str(&mut out, &n.os_version);
        out.push('}');
    }

    out.push_str("],\"x9_mounts\":[");
    for (i, m) in f.x9_mounts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &m.id);
        out.push_str(",\"source_node\":");
        push_json_str(&mut out, &m.source_node);
        out.push_str(",\"source_export\":");
        push_json_str(&mut out, &m.source_export);
        out.push_str(",\"target_node\":");
        push_json_str(&mut out, &m.target_node);
        out.push_str(",\"mount_point\":");
        push_json_str(&mut out, &m.mount_point);
        out.push_str(",\"state\":\"");
        out.push_str(m.state.as_str());
        out.push_str("\",\"read_only\":");
        push_bool(&mut out, m.read_only);
        out.push_str(",\"latency_us\":");
        push_u64(&mut out, m.latency_us as u64);
        out.push_str(",\"bytes_read\":");
        push_u64(&mut out, m.bytes_read);
        out.push_str(",\"bytes_written\":");
        push_u64(&mut out, m.bytes_written);
        out.push('}');
    }

    out.push_str("],\"replications\":[");
    for (i, r) in f.replications.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &r.id);
        out.push_str(",\"source_node\":");
        push_json_str(&mut out, &r.source_node);
        out.push_str(",\"source_dataset\":");
        push_json_str(&mut out, &r.source_dataset);
        out.push_str(",\"target_node\":");
        push_json_str(&mut out, &r.target_node);
        out.push_str(",\"target_dataset\":");
        push_json_str(&mut out, &r.target_dataset);
        out.push_str(",\"schedule\":");
        push_json_str(&mut out, &r.schedule);
        out.push_str(",\"enabled\":");
        push_bool(&mut out, r.enabled);
        out.push_str(",\"state\":\"");
        out.push_str(r.state.as_str());
        out.push_str("\",\"last_txg\":");
        push_u64(&mut out, r.last_txg);
        out.push_str(",\"last_snapshot_id\":");
        push_json_str(&mut out, &r.last_snapshot_id);
        out.push_str(",\"bytes_transferred\":");
        push_u64(&mut out, r.bytes_transferred);
        out.push_str(",\"transfer_rate_kib_s\":");
        push_u64(&mut out, r.transfer_rate_kib_s as u64);
        out.push_str(",\"progress_pct\":");
        push_u64(&mut out, r.progress_pct as u64);
        out.push('}');
    }

    let ota = &f.ota;
    out.push_str("],\"ota\":{\"channel\":\"");
    out.push_str(ota.channel.as_str());
    out.push_str("\",\"current_version\":");
    push_json_str(&mut out, &ota.current_version);
    out.push_str(",\"available_version\":");
    push_json_str(&mut out, &ota.available_version);
    out.push_str(",\"signature_verified\":");
    push_bool(&mut out, ota.signature_verified);
    out.push_str(",\"signing_key_fingerprint\":");
    push_json_str(&mut out, &ota.signing_key_fingerprint);
    out.push_str(",\"phase\":\"");
    out.push_str(ota.phase.as_str());
    out.push_str("\",\"nodes\":[");

    for (i, st) in ota.nodes.values().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"hostname\":");
        push_json_str(&mut out, &st.hostname);
        out.push_str(",\"current_version\":");
        push_json_str(&mut out, &st.current_version);
        out.push_str(",\"staged_version\":");
        push_json_opt_str(&mut out, st.staged_version.as_deref());
        out.push_str(",\"phase\":\"");
        out.push_str(st.phase.as_str());
        out.push_str("\"}");
    }
    out.push_str("]}}");
    out
}

pub fn serialize_network_json(ws: &OpsWorkspace) -> String {
    let net = &ws.network;
    let cap = 384
        + net.nodes.len() * 256
        + net.tokens.len() * 192
        + net.acls.len() * 144
        + net.blocklists.len() * 160
        + net.rewrites.len() * 144;
    let mut out = String::with_capacity(cap);

    out.push_str("{\"headscale_url\":");
    push_json_str(&mut out, &net.headscale_url);
    out.push_str(",\"tailnet_domain\":");
    push_json_str(&mut out, &net.tailnet_domain);
    out.push_str(",\"nodes\":[");

    for (i, n) in net.nodes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &n.id);
        out.push_str(",\"hostname\":");
        push_json_str(&mut out, &n.hostname);
        out.push_str(",\"user\":");
        push_json_str(&mut out, &n.user);
        out.push_str(",\"tailnet_ip\":");
        push_json_str(&mut out, &n.tailnet_ip);
        out.push_str(",\"endpoint\":");
        push_json_str(&mut out, &n.endpoint);
        out.push_str(",\"os\":");
        push_json_str(&mut out, &n.os);
        out.push_str(",\"online\":");
        push_bool(&mut out, n.online);
        out.push_str(",\"is_exit_node\":");
        push_bool(&mut out, n.is_exit_node);
        out.push_str(",\"exit_node_approved\":");
        push_bool(&mut out, n.exit_node_approved);
        out.push_str(",\"advertised_routes\":");
        push_json_str_array(&mut out, &n.advertised_routes);
        out.push_str(",\"approved_routes\":");
        push_json_str_array(&mut out, &n.approved_routes);
        out.push_str(",\"tags\":");
        push_json_str_array(&mut out, &n.tags);
        out.push('}');
    }

    out.push_str("],\"tokens\":[");
    for (i, t) in net.tokens.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &t.id);
        out.push_str(",\"token\":");
        push_json_str(&mut out, &t.token);
        out.push_str(",\"wink_uri\":");
        push_json_str(&mut out, &t.wink_uri);
        out.push_str(",\"user\":");
        push_json_str(&mut out, &t.user);
        out.push_str(",\"reusable\":");
        push_bool(&mut out, t.reusable);
        out.push_str(",\"ephemeral\":");
        push_bool(&mut out, t.ephemeral);
        out.push_str(",\"used\":");
        push_bool(&mut out, t.used);
        out.push_str(",\"expires_at_ms\":");
        push_u64(&mut out, t.expires_at_ms);
        out.push('}');
    }

    out.push_str("],\"acls\":[");
    for (i, a) in net.acls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &a.id);
        out.push_str(",\"action\":\"");
        out.push_str(a.action.as_str());
        out.push_str("\",\"src\":");
        push_json_str_array(&mut out, &a.src);
        out.push_str(",\"dst\":");
        push_json_str_array(&mut out, &a.dst);
        out.push_str(",\"comment\":");
        push_json_str(&mut out, &a.comment);
        out.push('}');
    }

    let dns = &net.dns_stats;
    out.push_str("],\"dns\":{\"total_queries\":");
    push_u64(&mut out, dns.total_queries);
    out.push_str(",\"blocked_queries\":");
    push_u64(&mut out, dns.blocked_queries);
    out.push_str(",\"cached_queries\":");
    push_u64(&mut out, dns.cached_queries);
    out.push_str(",\"block_rate_pct_x10\":");
    push_u64(&mut out, dns.block_rate_pct_x10() as u64);
    out.push_str(",\"avg_latency_us\":");
    push_u64(&mut out, dns.avg_latency_us as u64);
    out.push_str(",\"adblock_enabled\":");
    push_bool(&mut out, dns.adblock_enabled);
    out.push_str(",\"dnssec_enabled\":");
    push_bool(&mut out, dns.dnssec_enabled);
    out.push_str(",\"upstream_doh\":");
    push_json_str_array(&mut out, &dns.upstream_doh);
    out.push_str(",\"blocklists\":[");

    for (i, b) in net.blocklists.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &b.id);
        out.push_str(",\"name\":");
        push_json_str(&mut out, &b.name);
        out.push_str(",\"source_url\":");
        push_json_str(&mut out, &b.source_url);
        out.push_str(",\"entries\":");
        push_u64(&mut out, b.entries);
        out.push_str(",\"enabled\":");
        push_bool(&mut out, b.enabled);
        out.push_str(",\"hits\":");
        push_u64(&mut out, b.hits);
        out.push('}');
    }

    out.push_str("],\"rewrites\":[");
    for (i, r) in net.rewrites.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_json_str(&mut out, &r.id);
        out.push_str(",\"pattern\":");
        push_json_str(&mut out, &r.pattern);
        out.push_str(",\"target\":");
        push_json_str(&mut out, &r.target);
        out.push_str(",\"record_type\":");
        push_json_str(&mut out, &r.record_type);
        out.push_str(",\"enabled\":");
        push_bool(&mut out, r.enabled);
        out.push_str(",\"comment\":");
        push_json_str(&mut out, &r.comment);
        out.push('}');
    }
    out.push_str("]}}");
    out
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escaped(&mut out, s);
    out
}

fn split_path_query(target: &str) -> (String, BTreeMap<String, String>) {
    let mut query = BTreeMap::new();
    let Some((p, q)) = target.split_once('?') else {
        return (target.to_string(), query);
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            query.insert(k.to_string(), v.to_string());
        } else {
            query.insert(pair.to_string(), String::from("true"));
        }
    }
    (p.to_string(), query)
}

#[inline]
fn skip_json_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

/// Scan a JSON string starting at `bytes[start] == b'"'`, returning `(end_after_quote, has_escapes)`.
fn scan_json_string(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut i = start + 1;
    let mut has_esc = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                has_esc = true;
                i += 1;
                if i >= bytes.len() {
                    return None;
                }
                // Advance over a complete UTF-8 codepoint after `\`.
                i += 1;
                while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                    i += 1;
                }
            }
            b'"' => return Some((i + 1, has_esc)),
            _ => i += 1,
        }
    }
    None
}

fn unescape_json_str(raw_inner: &str) -> String {
    let bytes = raw_inner.as_bytes();
    let mut out = String::with_capacity(raw_inner.len());
    let mut i = 0usize;
    let mut start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if start < i {
                out.push_str(&raw_inner[start..i]);
            }
            match bytes[i + 1] {
                b'"' => {
                    out.push('"');
                    i += 2;
                }
                b'\\' => {
                    out.push('\\');
                    i += 2;
                }
                b'/' => {
                    out.push('/');
                    i += 2;
                }
                b'b' => {
                    out.push('\x08');
                    i += 2;
                }
                b'f' => {
                    out.push('\x0c');
                    i += 2;
                }
                b'n' => {
                    out.push('\n');
                    i += 2;
                }
                b'r' => {
                    out.push('\r');
                    i += 2;
                }
                b't' => {
                    out.push('\t');
                    i += 2;
                }
                b'u' if i + 5 < bytes.len() => {
                    let hex = |b: u8| -> Option<u32> {
                        match b {
                            b'0'..=b'9' => Some((b - b'0') as u32),
                            b'a'..=b'f' => Some((b - b'a' + 10) as u32),
                            b'A'..=b'F' => Some((b - b'A' + 10) as u32),
                            _ => None,
                        }
                    };
                    if let Some(cp) = hex(bytes[i + 2])
                        .zip(hex(bytes[i + 3]))
                        .zip(hex(bytes[i + 4]))
                        .zip(hex(bytes[i + 5]))
                        .map(|(((a, b), c), d)| (a << 12) | (b << 8) | (c << 4) | d)
                        .and_then(char::from_u32)
                    {
                        out.push(cp);
                        i += 6;
                    } else {
                        i += 2;
                    }
                }
                _ => {
                    let step = raw_inner[i + 1..]
                        .chars()
                        .next()
                        .map_or(0, char::len_utf8);
                    i += 1 + step;
                }
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&raw_inner[start..]);
    }
    out
}

/// Skip any JSON value starting at `i` (strings, nested objects/arrays, or primitives).
fn skip_json_value(bytes: &[u8], i: usize) -> Option<usize> {
    let i = skip_json_ws(bytes, i);
    if i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'"' => scan_json_string(bytes, i).map(|(end, _)| end),
        b'{' | b'[' => {
            let mut depth = 1usize;
            let mut p = i + 1;
            while p < bytes.len() && depth > 0 {
                match bytes[p] {
                    b'"' => {
                        let (end, _) = scan_json_string(bytes, p)?;
                        p = end;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        p += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        p += 1;
                    }
                    _ => p += 1,
                }
            }
            if depth == 0 {
                Some(p)
            } else {
                None
            }
        }
        _ => {
            let mut p = i;
            while p < bytes.len()
                && !matches!(bytes[p], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                p += 1;
            }
            Some(p)
        }
    }
}

/// Zero-alloc top-level JSON object key extractor (ignores keys inside string
/// values or nested objects, and properly unescapes string values).
fn extract_json_top_level(body: &str, key: &str) -> Option<String> {
    let bytes = body.as_bytes();
    let mut i = skip_json_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        i = skip_json_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        let (key_end, key_has_esc) = scan_json_string(bytes, i)?;
        let raw_key = &body[i + 1..key_end - 1];
        let matched = if !key_has_esc {
            raw_key == key
        } else {
            unescape_json_str(raw_key) == key
        };
        i = skip_json_ws(bytes, key_end);
        if i >= bytes.len() || bytes[i] != b':' {
            return None;
        }
        i = skip_json_ws(bytes, i + 1);
        if i >= bytes.len() {
            return None;
        }
        if matched {
            if bytes[i] == b'"' {
                let (val_end, val_has_esc) = scan_json_string(bytes, i)?;
                let raw_val = &body[i + 1..val_end - 1];
                return Some(if !val_has_esc {
                    raw_val.to_string()
                } else {
                    unescape_json_str(raw_val)
                });
            }
            let val_end = skip_json_value(bytes, i)?;
            return Some(body[i..val_end].to_string());
        }
        i = skip_json_value(bytes, i)?;
    }
}

/// Extract a parameter from either query string, top-level JSON body, or `k=v` form body.
fn extract_param(req: &HttpRequest, key: &str) -> Option<String> {
    if let Some(v) = req.query.get(key) {
        return Some(v.clone());
    }
    let body = req.body.trim();
    if body.is_empty() {
        return None;
    }
    if body.as_bytes()[0] == b'{' {
        return extract_json_top_level(body, key);
    }
    // Form-encoded fallback: `key=val&...`
    for pair in body.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k.trim() == key {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

/// Self-contained, zero-external-CDN dark-mode HTML5/CSS/JS Server Dashboard Workspace
/// with tabbed navigation: Overview & Engines, Fleet (`zima`↔`narwal` + Replication + Patchwork OTA),
/// Leeloo Tailnet / Headscale & `sexdns` AdBlock, Media/Acquire/Cloud Quick-Launch,
/// Live Logs / Journal, and Web Terminal (`/api/v1/terminal/exec`).
pub const DASHBOARD_HTML: &str = r##"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SexOS Server Workspace — sex-ops</title>
<style>
:root{--bg:#0d0f14;--panel:#151922;--card:#1b212d;--line:#2a3244;--fg:#e8ecf4;--mut:#8b95ab;--acc:#c084fc;--cyan:#38bdf8;--ok:#4ade80;--warn:#fbbf24;--err:#f87171;--bar:#242c3d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:11px 18px;background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:20}
.brand{font-weight:700;font-size:16px;letter-spacing:.02em;display:flex;align-items:center;gap:8px}
.brand b{color:var(--acc)}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:999px;font-size:11.5px;font-weight:600;background:var(--card);border:1px solid var(--line)}
.pill.ok{color:var(--ok);border-color:#22543d}.pill.warn{color:var(--warn);border-color:#78350f}.pill.err{color:var(--err);border-color:#7f1d1d}.pill.acc{color:var(--acc);border-color:#581c87}
.spacer{flex:1}
button,select,input{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:5px 10px;font:inherit}
button,select{cursor:pointer}
button:hover,select:hover{border-color:var(--acc)}
button.primary{background:var(--acc);color:#0d0f14;border-color:var(--acc);font-weight:600}
nav.tabs{display:flex;gap:6px;flex-wrap:wrap;padding:9px 18px;background:#11151e;border-bottom:1px solid var(--line);position:sticky;top:53px;z-index:15}
nav.tabs button{background:transparent;border:1px solid transparent;color:var(--mut);font-weight:600;padding:6px 12px}
nav.tabs button.active{background:var(--card);color:var(--fg);border-color:var(--acc)}
main{max-width:1380px;margin:0 auto;padding:16px 18px 48px}
.tab-panel{display:none;flex-direction:column;gap:16px}
.tab-panel.active{display:flex}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.kpi label{display:block;color:var(--mut);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
.kpi strong{display:block;font-size:19px;margin-top:3px;font-variant-numeric:tabular-nums}
.kpi small{color:var(--mut);font-size:11.5px}
section h2{margin:0 0 10px;font-size:14px;letter-spacing:.03em;text-transform:uppercase;color:var(--mut);display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 14px;display:flex;flex-direction:column;gap:8px}
.tile-head{display:flex;align-items:center;gap:8px;justify-content:space-between}
.tile-name{font-weight:700;font-size:15px}
.desc{color:var(--mut);font-size:12px;min-height:28px}
.meta{display:flex;gap:6px;flex-wrap:wrap;font-size:11.5px}
.bar{height:8px;background:var(--bar);border-radius:4px;overflow:hidden;display:flex}
.bar-active{background:var(--cyan);height:100%}.bar-slab{background:var(--acc);height:100%}
.actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:2px;align-items:center}
.actions button,.actions select,.actions input{padding:4px 8px;font-size:12px}
.split{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:900px){.split{grid-template-columns:1fr}}
.box{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 14px;overflow:auto}
.waves{display:flex;gap:10px;flex-wrap:wrap}
.wave{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:140px}
.wave b{display:block;color:var(--acc);font-size:11.5px;margin-bottom:4px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
#events,#journal-list{max-height:420px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;display:flex;flex-direction:column;gap:4px}
.ev{padding:5px 8px;background:var(--card);border-radius:5px;border-left:3px solid var(--acc);white-space:pre-wrap;word-break:break-word}
.term-out{background:#090b10;border:1px solid var(--line);border-radius:8px;padding:12px;min-height:340px;max-height:520px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;white-space:pre-wrap;color:#d8e3f5}
.term-row{display:flex;gap:8px;margin-top:10px;align-items:center}
.term-row input{flex:1;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.launch-card{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:14px;display:flex;flex-direction:column;gap:8px}
.launch-card a{color:var(--cyan);text-decoration:none;font-weight:600}
.launch-card a:hover{text-decoration:underline}
.inline-form{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
#toast{position:fixed;bottom:16px;right:16px;background:var(--acc);color:#0d0f14;padding:8px 14px;border-radius:8px;font-weight:600;display:none;z-index:50}
</style></head><body>
<header>
  <div class="brand"><b>SexOS</b> Server Workspace <span id="host-pill" class="pill acc">...</span></div>
  <span id="sse-pill" class="pill">SSE: connecting</span>
  <span id="doc-pill" class="pill">doctor: ...</span>
  <span id="backend-pill" class="pill">backend: ...</span>
  <div class="spacer"></div>
  <button onclick="setMultipassToken()" id="auth-btn" title="Configure Multipass Bearer Token">Auth</button>
  <button onclick="switchPreset('zima')">Preset: zima</button>
  <button onclick="switchPreset('narwal')">Preset: narwal</button>
  <button onclick="runDoctor()">sv doctor</button>
  <button onclick="runFix()">sv fix</button>
  <button class="primary" onclick="createSnapshot()">+ SEXFS2 Snapshot</button>
</header>
<nav class="tabs" id="tab-bar">
  <button class="active" data-tab="overview" onclick="showTab('overview')">Overview &amp; Engines</button>
  <button data-tab="fleet" onclick="showTab('fleet')">Fleet (zima&harr;narwal + Replication)</button>
  <button data-tab="network" onclick="showTab('network')">Leeloo Tailnet / Headscale &amp; DNS</button>
  <button data-tab="launch" onclick="showTab('launch')">Media / Acquire / Cloud Quick-Launch</button>
  <button data-tab="logs" onclick="showTab('logs')">Live Logs / Journal</button>
  <button data-tab="terminal" onclick="showTab('terminal')">Web Terminal</button>
</nav>
<main>
  <!-- TAB 1: OVERVIEW & ENGINES -->
  <div id="tab-overview" class="tab-panel active">
    <div class="kpis" id="kpis"></div>
    <section>
      <h2><span>PKU-Isolated Server Engines</span><span id="eng-summary"></span></h2>
      <div class="grid" id="engines"></div>
    </section>
    <section class="box">
      <h2><span>Kahn DAG Parallel Boot Waves</span></h2>
      <div class="waves" id="waves"></div>
    </section>
    <div class="split">
      <section class="box">
        <h2><span>Routes / TLS / DNS Bindings</span></h2>
        <table><thead><tr><th>Host</th><th>Engine</th><th>Upstream</th><th>TLS</th><th>Auth</th></tr></thead><tbody id="routes"></tbody></table>
      </section>
      <section class="box">
        <h2><span>collar Capabilities &amp; VPN Kill-Switch Audit</span></h2>
        <table><thead><tr><th>Engine</th><th>PKU</th><th>VPN / Kill-Switch</th><th>Caps</th><th>Audit</th></tr></thead><tbody id="collar"></tbody></table>
      </section>
    </div>
    <div class="split">
      <section class="box">
        <h2><span>SEXFS2 CoW Snapshots &amp; Rollback</span></h2>
        <table><thead><tr><th>Snapshot ID</th><th>TXG</th><th>Reason</th><th>Action</th></tr></thead><tbody id="snaps"></tbody></table>
      </section>
      <section class="box">
        <h2><span>Live Workspace Events (SSE /api/v1/events)</span></h2>
        <div id="events"></div>
      </section>
    </div>
  </div>

  <!-- TAB 2: MULTI-NODE FLEET -->
  <div id="tab-fleet" class="tab-panel">
    <div class="kpis" id="fleet-kpis"></div>
    <section>
      <h2><span>Multi-Node Fleet Peers (zima Home NAS &harr; narwal Public VPS)</span></h2>
      <div class="grid" id="fleet-nodes"></div>
    </section>
    <section class="box">
      <h2><span>Cross-Node X9 Distributed Mounts</span></h2>
      <table><thead><tr><th>Mount ID</th><th>Source</th><th>Target Mount</th><th>Mode</th><th>Latency</th><th>State</th><th>Actions</th></tr></thead><tbody id="x9-mounts"></tbody></table>
    </section>
    <section class="box">
      <h2><span>Automated SEXFS2 Send/Receive Replication Schedules</span></h2>
      <table><thead><tr><th>Job ID</th><th>Source &rarr; Target</th><th>Schedule</th><th>Last TXG</th><th>Transferred</th><th>State</th><th>Actions</th></tr></thead><tbody id="replications"></tbody></table>
    </section>
    <section class="box">
      <h2><span>Patchwork Signed OTA Channel Rollout</span><span id="ota-sig" class="pill ok">Ed25519 Verified</span></h2>
      <div id="ota-box"></div>
    </section>
  </div>

  <!-- TAB 3: LEELOO TAILNET / HEADSCALE & DNS -->
  <div id="tab-network" class="tab-panel">
    <div class="kpis" id="net-kpis"></div>
    <section class="box">
      <h2><span>Headscale / Leeloo Multipass Nodes</span><span id="hs-url" class="mono"></span></h2>
      <table><thead><tr><th>Node</th><th>User</th><th>Tailnet IP</th><th>Advertised / Approved Routes</th><th>Exit Node</th><th>Actions</th></tr></thead><tbody id="hs-nodes"></tbody></table>
    </section>
    <div class="split">
      <section class="box">
        <h2><span>1-Tap Wink / Preauth Join Tokens</span></h2>
        <div class="inline-form">
          <input id="tok-user" placeholder="user (admin)" value="admin">
          <input id="tok-tags" placeholder="tags (tag:client)" value="tag:client">
          <button class="primary" onclick="genJoinToken()">Generate 1-Tap Wink Token</button>
        </div>
        <div id="tok-list" style="margin-top:10px;display:flex;flex-direction:column;gap:6px"></div>
      </section>
      <section class="box">
        <h2><span>Tailnet ACL Policy Rules</span></h2>
        <table><thead><tr><th>ID</th><th>Action</th><th>Source</th><th>Destination</th><th></th></tr></thead><tbody id="acl-rows"></tbody></table>
        <div class="inline-form">
          <select id="acl-act"><option value="allow">allow</option><option value="deny">deny</option></select>
          <input id="acl-src" placeholder="src (tag:admin)">
          <input id="acl-dst" placeholder="dst (tag:nas:443)">
          <button onclick="addAcl()">+ Add ACL</button>
        </div>
      </section>
    </div>
    <div class="split">
      <section class="box">
        <h2><span>sexdns AdBlock Filter Lists</span><button id="adblock-toggle" onclick="toggleAdblock()">Toggle AdBlock</button></h2>
        <table><thead><tr><th>Blocklist</th><th>Entries</th><th>Hits</th><th>Status</th><th>Action</th></tr></thead><tbody id="dns-lists"></tbody></table>
      </section>
      <section class="box">
        <h2><span>sexdns Custom Rewrites (*.zima.lan / *.narwallagram.com)</span></h2>
        <table><thead><tr><th>Pattern</th><th>Target</th><th>Type</th><th></th></tr></thead><tbody id="dns-rewrites"></tbody></table>
        <div class="inline-form">
          <input id="rw-pat" placeholder="*.zima.lan">
          <input id="rw-tgt" placeholder="100.64.0.10">
          <button onclick="addRewrite()">+ Add Rewrite</button>
        </div>
      </section>
    </div>
  </div>

  <!-- TAB 4: QUICK-LAUNCH -->
  <div id="tab-launch" class="tab-panel">
    <section>
      <h2><span>Media, Acquire &amp; Cloud Services Quick-Launch</span></h2>
      <div class="grid" id="launch-grid"></div>
    </section>
  </div>

  <!-- TAB 5: LIVE LOGS / JOURNAL -->
  <div id="tab-logs" class="tab-panel">
    <section class="box">
      <h2>
        <span>Live Workspace Journal (/api/v1/logs + SSE)</span>
        <span class="actions">
          <input id="log-filter-eng" placeholder="filter engine..." oninput="loadLogs()">
          <input id="log-filter-kind" placeholder="filter kind..." oninput="loadLogs()">
          <button onclick="loadLogs()">Refresh</button>
        </span>
      </h2>
      <div id="journal-list"></div>
    </section>
  </div>

  <!-- TAB 6: WEB TERMINAL -->
  <div id="tab-terminal" class="tab-panel">
    <section class="box">
      <h2><span>SexOS Web Terminal (live sv shell via /api/v1/terminal/exec)</span><button onclick="clearTerm()">Clear</button></h2>
      <div class="chips">
        <button onclick="runTermCmd('sv status')">sv status</button>
        <button onclick="runTermCmd('sv fleet')">sv fleet</button>
        <button onclick="runTermCmd('sv net')">sv net</button>
        <button onclick="runTermCmd('sv denim')">sv denim</button>
        <button onclick="runTermCmd('sv doctor')">sv doctor</button>
        <button onclick="runTermCmd('sv boot-plan')">sv boot-plan</button>
        <button onclick="runTermCmd('sv routes')">sv routes</button>
        <button onclick="runTermCmd('sv collar')">sv collar</button>
        <button onclick="runTermCmd('sv logs')">sv logs</button>
      </div>
      <div id="term-out" class="term-out">SexOS Server Workspace Web Terminal ready. Type 'sv help' or click a quick command above.</div>
      <div class="term-row">
        <span id="term-prompt" class="mono" style="color:var(--acc)">sv&gt;</span>
        <input id="term-in" placeholder="sv status" onkeydown="termKey(event)">
        <button class="primary" onclick="submitTerm()">Run</button>
      </div>
    </section>
  </div>
</main>
<div id="toast"></div>
<script>
"use strict";
const $=id=>document.getElementById(id);
let activeTab="overview", termHist=[], termIdx=-1;
function authToken(){return sessionStorage.getItem("sex_ops_token")||""}
function authHeaders(extra){const h=Object.assign({},extra||{});const t=authToken();if(t)h["Authorization"]="Bearer "+t;return h}
function setMultipassToken(){const t=prompt("Enter Leeloo Multipass / Shibari Bearer token (blank to clear):",authToken());if(t!==null){sessionStorage.setItem("sex_ops_token",t.trim());toast(t.trim()?"Multipass token saved":"Token cleared");refresh();}}
function toast(msg){const t=$("toast");t.textContent=msg;t.style.display="block";clearTimeout(toast.t);toast.t=setTimeout(()=>t.style.display="none",2600)}
function mib(kib){return (kib/1024).toFixed(1)+" MiB"}
function gib(bytes){return (bytes/1073741824).toFixed(2)+" GiB"}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function stateCls(s){return (s==="Healthy"||s==="Online"||s==="Mounted"||s==="Succeeded"||s==="Verified")?"ok":(s==="Degraded"||s==="Backoff"||s==="Hotswapping"||s==="Staged"||s==="RollingOut"||s==="Reconnecting")?"warn":(s==="Quarantined"||s==="Failed"||s==="Unreachable"||s==="Unmounted")?"err":""}
async function apiGet(url){const r=await fetch(url,{headers:authHeaders()});if(r.status===401){toast("401: Multipass token required (click Auth)");throw new Error("401")}if(!r.ok)throw new Error("HTTP "+r.status);return r.json()}
async function post(url,body){const r=await fetch(url,{method:"POST",headers:authHeaders({"Content-Type":"application/json"}),body:body?JSON.stringify(body):"{}"});if(r.status===401){toast("401: Multipass token required (click Auth)");throw new Error("401")}if(!r.ok)throw new Error("HTTP "+r.status);return r.json()}
function showTab(name){
  activeTab=name;
  document.querySelectorAll("#tab-bar button").forEach(b=>b.classList.toggle("active",b.dataset.tab===name));
  document.querySelectorAll(".tab-panel").forEach(p=>p.classList.toggle("active",p.id==="tab-"+name));
  if(name==="logs")loadLogs();
  if(name==="terminal")$("term-in").focus();
}
async function refresh(){
  try{
    const [st,engs,plan,routes,collar,snaps,fleet,net,backend]=await Promise.all([
      apiGet("/api/v1/status"),apiGet("/api/v1/engines"),apiGet("/api/v1/boot-plan"),
      apiGet("/api/v1/routes"),apiGet("/api/v1/collar"),apiGet("/api/v1/snapshots"),
      apiGet("/api/v1/fleet"),apiGet("/api/v1/network"),apiGet("/api/v1/backend")
    ]);
    $("host-pill").textContent=st.hostname+" ("+st.profile+")";
    $("term-prompt").textContent="sv("+st.hostname+")>";
    $("backend-pill").textContent="backend: "+backend.name;
    const dp=$("doc-pill");dp.textContent=st.doctor_healthy?"doctor: OK":"doctor: "+st.doctor_findings+" issue(s)";dp.className="pill "+(st.doctor_healthy?"ok":"warn");
    renderOverview(st,engs,plan,routes,collar,snaps);
    renderFleet(fleet);
    renderNetwork(net);
    renderQuickLaunch(engs,routes);
    if(activeTab==="logs")loadLogs();
  }catch(e){}
}
function renderOverview(st,engs,plan,routes,collar,snaps){
  $("kpis").innerHTML=[
    ["Resident RAM",mib(st.ram_resident_kib),"of "+st.ram_total_mib+" MiB ("+st.swap_used_mib+" MiB swap)"],
    ["Denim Compressed",mib(st.denim_slab_kib),"saved "+mib(st.denim_saved_kib)+" ("+(st.denim_ratio_x100/100).toFixed(2)+"x)"],
    ["Host CPU / VPN",(st.cpu_usage_pct_x10/10).toFixed(1)+"%","VPN WG: "+(st.vpn_cpu_pct_x10/10).toFixed(1)+"% ("+st.cpu_cores+" cores)"],
    ["Engines Healthy",st.engines_healthy+" / "+st.engines_enabled,st.engines_total+" declared in server.toml"],
    ["VPN Kill-Switch",st.vpn_region||"none",st.vpn_strict_count+" strict engine(s), DNS guard: "+(st.vpn_dns_leak_guard?"ON":"OFF")]
  ].map(k=>`<div class="kpi"><label>${k[0]}</label><strong>${k[1]}</strong><small>${k[2]}</small></div>`).join("");
  $("eng-summary").textContent=st.engines_healthy+" healthy / "+st.engines_total+" total";
  $("engines").innerHTML=engs.map(e=>{
    const capKib=Math.max(e.ram_cap_mib*1024,1);
    const actPct=Math.min(100,(e.active_kib/capKib)*100);
    const slabPct=Math.min(100-actPct,(e.denim_slab_kib/capKib)*100);
    return `<div class="tile">
      <div class="tile-head"><span class="tile-name">${esc(e.name)}</span><span class="pill ${stateCls(e.state)}">${esc(e.state)}</span></div>
      <div class="desc">${esc(e.description||e.binary)}</div>
      <div class="meta">
        <span class="pill acc">PKEY_${e.pku_key}</span>
        <span class="pill">gen ${e.generation}</span>
        <span class="pill">Denim: ${esc(e.denim_policy)} (${(e.compression_ratio_x100/100).toFixed(2)}x)</span>
        ${e.vpn_egress?`<span class="pill ok">VPN ${esc(e.vpn_egress)} (${esc(e.kill_switch)})</span>`:""}
      </div>
      <div><small>${mib(e.active_kib)} active + ${mib(e.denim_slab_kib)} slab / ${e.ram_cap_mib} MiB cap</small>
        <div class="bar"><div class="bar-active" style="width:${actPct}%"></div><div class="bar-slab" style="width:${slabPct}%"></div></div>
      </div>
      <div class="actions">
        <button onclick="engAct('${esc(e.name)}','start')">Start</button>
        <button onclick="engAct('${esc(e.name)}','stop')">Stop</button>
        <button onclick="engAct('${esc(e.name)}','restart')">Restart</button>
        <button onclick="engAct('${esc(e.name)}','toggle')">${e.enabled?"Disable":"Enable"}</button>
        <button onclick="engAct('${esc(e.name)}','hotswap')">Hotswap</button>
        <select onchange="setDenim('${esc(e.name)}',this.value)">
          ${["Pinned","Standard","AggressiveIdle","DeepFreeze"].map(p=>`<option ${p===e.denim_policy?"selected":""}>${p}</option>`).join("")}
        </select>
      </div>
    </div>`;
  }).join("");
  $("waves").innerHTML=(plan.waves||[]).map(w=>`<div class="wave"><b>Wave ${w.wave}</b>${w.engines.map(n=>`<div>${esc(n)}</div>`).join("")}</div>`).join("");
  $("routes").innerHTML=routes.map(r=>`<tr><td>${esc(r.host)}</td><td>${esc(r.engine)}</td><td class="mono">${esc(r.upstream)}</td><td>${esc(r.tls)}</td><td>${esc(r.auth)}</td></tr>`).join("");
  $("collar").innerHTML=collar.map(c=>`<tr><td>${esc(c.engine)}</td><td>PKEY_${c.pku_key}</td><td>${c.vpn_egress?esc(c.vpn_egress)+" ("+esc(c.kill_switch)+")":"direct"}</td><td>${c.capabilities.length}</td><td><span class="pill ${c.audit_ok?"ok":"err"}">${c.audit_ok?"OK":"WARN"}</span></td></tr>`).join("");
  $("snaps").innerHTML=snaps.slice().reverse().map(s=>`<tr><td class="mono">${esc(s.id)}</td><td>${s.root_txg}</td><td>${esc(s.reason)}</td><td><button onclick="rollback('${esc(s.id)}')">Rollback</button></td></tr>`).join("");
}
function renderFleet(f){
  const s=f.summary;
  $("fleet-kpis").innerHTML=[
    ["Fleet Nodes Online",s.nodes_online+" / "+s.nodes_total,"local: "+f.local_hostname],
    ["X9 Mounts Healthy",s.mounts_healthy+" / "+s.mounts_total,"zima <-> narwal Plan 9"],
    ["SEXFS2 Replications",s.replications_healthy+" / "+s.replications_total,"incremental CoW send/recv"],
    ["Patchwork OTA",f.ota.channel+" / "+f.ota.phase,f.ota.current_version]
  ].map(k=>`<div class="kpi"><label>${k[0]}</label><strong>${esc(k[1])}</strong><small>${esc(k[2])}</small></div>`).join("");
  $("fleet-nodes").innerHTML=f.nodes.map(n=>`<div class="tile">
    <div class="tile-head"><span class="tile-name">${esc(n.hostname)} ${n.is_local?'<span class="pill acc">LOCAL</span>':""}</span><span class="pill ${stateCls(n.status)}">${esc(n.status)}</span></div>
    <div class="meta"><span class="pill">${esc(n.role)}</span><span class="pill mono">${esc(n.tailnet_ip)}</span><span class="pill">${n.latency_ms} ms RTT</span><span class="pill">${n.engines_healthy}/${n.engines_total} engines</span></div>
    <div class="desc">CPU ${(n.cpu_usage_pct_x10/10).toFixed(1)}% &bull; RAM ${n.ram_resident_mib} / ${n.ram_total_mib} MiB &bull; OS ${esc(n.os_version)}</div>
  </div>`).join("");
  $("x9-mounts").innerHTML=f.x9_mounts.map(m=>`<tr>
    <td class="mono">${esc(m.id)}</td><td class="mono">${esc(m.source_node)}:${esc(m.source_export)}</td>
    <td class="mono">${esc(m.target_node)}:${esc(m.mount_point)}</td><td>${m.read_only?"ro":"rw"}</td>
    <td>${(m.latency_us/1000).toFixed(1)} ms</td><td><span class="pill ${stateCls(m.state)}">${esc(m.state)}</span></td>
    <td class="actions"><button onclick="fleetAct('/api/v1/fleet/x9/${esc(m.id)}/remount','Remounted ${esc(m.id)}')">Remount</button><button onclick="fleetAct('/api/v1/fleet/x9/${esc(m.id)}/unmount','Unmounted ${esc(m.id)}')">Unmount</button></td>
  </tr>`).join("");
  $("replications").innerHTML=f.replications.map(r=>`<tr>
    <td class="mono">${esc(r.id)}</td><td class="mono">${esc(r.source_node)}:${esc(r.source_dataset)} &rarr; ${esc(r.target_node)}:${esc(r.target_dataset)}</td>
    <td class="mono">${esc(r.schedule)}</td><td class="mono">txg ${r.last_txg}</td><td>${gib(r.bytes_transferred)}</td>
    <td><span class="pill ${stateCls(r.state)}">${esc(r.state)}</span></td>
    <td class="actions"><button onclick="fleetAct('/api/v1/fleet/replication/${esc(r.id)}/trigger','Synced ${esc(r.id)}')">Run Now</button><button onclick="fleetAct('/api/v1/fleet/replication/${esc(r.id)}/toggle','Toggled ${esc(r.id)}')">${r.enabled?"Pause":"Resume"}</button></td>
  </tr>`).join("");
  const o=f.ota;
  $("ota-sig").textContent=o.signature_verified?"Signed ("+o.signing_key_fingerprint+")":"UNVERIFIED";
  $("ota-box").innerHTML=`<div class="actions" style="margin-bottom:10px">
    <span>Channel:</span>
    <select onchange="setOtaChannel(this.value)">${["stable","beta","canary"].map(c=>`<option ${c===o.channel?"selected":""}>${c}</option>`).join("")}</select>
    <span class="pill">Current: ${esc(o.current_version)}</span>
    <span class="pill acc">Available: ${esc(o.available_version)}</span>
    <span class="pill ${stateCls(o.phase)}">${esc(o.phase)}</span>
    <button onclick="fleetAct('/api/v1/fleet/ota/stage','Staged Patchwork OTA')">Stage</button>
    <button class="primary" onclick="fleetAct('/api/v1/fleet/ota/rollout','Rolled out Patchwork OTA')">Rollout Fleet</button>
    <button onclick="fleetAct('/api/v1/fleet/ota/rollback','Rolled back Patchwork OTA')">Rollback</button>
  </div>
  <table><thead><tr><th>Node</th><th>Current Version</th><th>Staged</th><th>Phase</th></tr></thead><tbody>${
    o.nodes.map(n=>`<tr><td>${esc(n.hostname)}</td><td class="mono">${esc(n.current_version)}</td><td class="mono">${esc(n.staged_version||"-")}</td><td><span class="pill ${stateCls(n.phase)}">${esc(n.phase)}</span></td></tr>`).join("")
  }</tbody></table>`;
}
function renderNetwork(net){
  const d=net.dns;
  $("hs-url").textContent=net.headscale_url+" ("+net.tailnet_domain+")";
  $("net-kpis").innerHTML=[
    ["Tailnet Nodes",net.nodes.filter(n=>n.online).length+" / "+net.nodes.length,"Leeloo Multipass + Headscale"],
    ["sexdns Queries",d.total_queries.toLocaleString(),"avg latency "+d.avg_latency_us+" us"],
    ["AdBlock Blocked",d.blocked_queries.toLocaleString(),(d.block_rate_pct_x10/10).toFixed(1)+"% block rate ("+(d.adblock_enabled?"ON":"OFF")+")"],
    ["Custom Rewrites",net.rewrites.length,"*.zima.lan & *.narwallagram.com"]
  ].map(k=>`<div class="kpi"><label>${k[0]}</label><strong>${esc(k[1])}</strong><small>${esc(k[2])}</small></div>`).join("");
  $("hs-nodes").innerHTML=net.nodes.map(n=>{
    const pending=n.advertised_routes.filter(r=>!n.approved_routes.includes(r));
    return `<tr>
      <td><b>${esc(n.hostname)}</b><br><small style="color:var(--mut)">${esc(n.os)}</small></td>
      <td>${esc(n.user)}</td><td class="mono">${esc(n.tailnet_ip)}</td>
      <td class="mono">approved: ${esc(n.approved_routes.join(", ")||"-")}<br><small style="color:var(--mut)">adv: ${esc(n.advertised_routes.join(", ")||"-")}</small></td>
      <td><span class="pill ${n.exit_node_approved?"ok":""}">${n.exit_node_approved?"Approved":"Off"}</span></td>
      <td class="actions">
        <button onclick="netAct('/api/v1/network/nodes/${esc(n.id)}/exit-node',{},'Toggled exit node on ${esc(n.hostname)}')">${n.exit_node_approved?"Disable Exit":"Approve Exit"}</button>
        ${pending.map(r=>`<button class="primary" onclick="netAct('/api/v1/network/nodes/${esc(n.id)}/approve-route',{cidr:'${esc(r)}'},'Approved ${esc(r)}')">Approve ${esc(r)}</button>`).join("")}
      </td>
    </tr>`;
  }).join("");
  $("tok-list").innerHTML=net.tokens.slice().reverse().map(t=>`<div class="ev"><b>${esc(t.id)}</b> (${esc(t.user)})<br>Wink: ${esc(t.wink_uri)}<br>Key: ${esc(t.token)}</div>`).join("")||'<small style="color:var(--mut)">No active join tokens generated yet.</small>';
  $("acl-rows").innerHTML=net.acls.map(a=>`<tr><td class="mono">${esc(a.id)}</td><td><span class="pill ${a.action==="allow"?"ok":"err"}">${esc(a.action)}</span></td><td class="mono">${esc(a.src.join(","))}</td><td class="mono">${esc(a.dst.join(","))}</td><td><button onclick="netAct('/api/v1/network/acls/${esc(a.id)}/delete',{},'Deleted ${esc(a.id)}')">Del</button></td></tr>`).join("");
  $("adblock-toggle").textContent=d.adblock_enabled?"AdBlock: ON":"AdBlock: OFF";
  $("dns-lists").innerHTML=d.blocklists.map(b=>`<tr><td>${esc(b.name)}</td><td>${b.entries.toLocaleString()}</td><td>${b.hits.toLocaleString()}</td><td><span class="pill ${b.enabled?"ok":"warn"}">${b.enabled?"Enabled":"Paused"}</span></td><td><button onclick="netAct('/api/v1/network/dns/blocklists/${esc(b.id)}/toggle',{},'Toggled ${esc(b.name)}')">${b.enabled?"Pause":"Enable"}</button></td></tr>`).join("");
  $("dns-rewrites").innerHTML=d.rewrites.map(r=>`<tr><td class="mono">${esc(r.pattern)}</td><td class="mono">${esc(r.target)}</td><td>${esc(r.record_type)}</td><td><button onclick="netAct('/api/v1/network/dns/rewrites/${esc(r.id)}/delete',{},'Removed ${esc(r.pattern)}')">Del</button></td></tr>`).join("");
}
function renderQuickLaunch(engs,routes){
  const byEng={};routes.forEach(r=>{(byEng[r.engine]=byEng[r.engine]||[]).push(r)});
  const catalog=[
    {eng:"sex-media-srv",cat:"Media",title:"SexOS Media & Fin Streaming",blurb:"Hardware-transcoded 4K HDR library & live TV"},
    {eng:"sex-acquire",cat:"Acquire",title:"Acquire (Torrent / Arr Automation)",blurb:"Strict VPN kill-switch downloads & media indexing"},
    {eng:"sex-vault",cat:"Cloud",title:"SexOS Cloud, Files & Photos",blurb:"SEXFS2 CoW drive, Immich-class photos & WebDAV"},
    {eng:"sex-edge",cat:"Edge",title:"Edge Reverse Proxy & Shibari SSO",blurb:"Zero-copy ACME TLS ingress & Multipass auth"},
    {eng:"sex-agent",cat:"AI / Ops",title:"SexOS Agent & Local Inference",blurb:"Autonomous maintenance & local LLM runner"},
    {eng:"sex-comms",cat:"Comms",title:"Self-Hosted Comms & Mail",blurb:"Encrypted chat, voice & federation gateway"}
  ];
  $("launch-grid").innerHTML=catalog.map(c=>{
    const e=engs.find(x=>x.name===c.eng);
    const rs=byEng[c.eng]||[];
    const st=e?e.state:"Stopped";
    return `<div class="launch-card">
      <div class="tile-head"><span class="pill acc">${c.cat}</span><span class="pill ${stateCls(st)}">${esc(st)}</span></div>
      <div class="tile-name">${c.title}</div>
      <div class="desc">${c.blurb}</div>
      <div class="meta">${rs.map(r=>`<a href="https://${esc(r.host)}" target="_blank" rel="noreferrer">https://${esc(r.host)} &nearr;</a>`).join(" &middot; ")||'<small style="color:var(--mut)">No public route declared</small>'}</div>
    </div>`;
  }).join("");
}
async function loadLogs(){
  const eng=encodeURIComponent($("log-filter-eng").value.trim());
  const kind=encodeURIComponent($("log-filter-kind").value.trim());
  try{
    const logs=await apiGet(`/api/v1/logs?engine=${eng}&kind=${kind}&limit=120`);
    $("journal-list").innerHTML=logs.slice().reverse().map(ev=>`<div class="ev">#${ev.id} [${esc(ev.kind)}] (${esc(ev.engine||"system")}) ${esc(ev.message)}</div>`).join("");
  }catch(e){}
}
async function runTermCmd(cmd){
  const out=$("term-out");
  out.textContent+="\n"+$("term-prompt").textContent+" "+cmd+"\n";
  try{
    const res=await post("/api/v1/terminal/exec",{command:cmd});
    out.textContent+=(res.output||"(no output)");
    if(!out.textContent.endsWith("\n"))out.textContent+="\n";
  }catch(e){out.textContent+="error: "+e.message+"\n"}
  out.scrollTop=out.scrollHeight;
  refresh();
}
function submitTerm(){
  const inp=$("term-in");const cmd=inp.value.trim();if(!cmd)return;
  termHist.unshift(cmd);termIdx=-1;inp.value="";
  runTermCmd(cmd);
}
function termKey(e){
  if(e.key==="Enter"){submitTerm()}
  else if(e.key==="ArrowUp"&&termHist.length){e.preventDefault();termIdx=Math.min(termIdx+1,termHist.length-1);$("term-in").value=termHist[termIdx]}
  else if(e.key==="ArrowDown"){e.preventDefault();termIdx=Math.max(termIdx-1,-1);$("term-in").value=termIdx>=0?termHist[termIdx]:""}
}
function clearTerm(){$("term-out").textContent=""}
async function engAct(n,a){await post(`/api/v1/engines/${n}/${a}`);toast(`${n}: ${a}`);refresh()}
async function setDenim(n,p){await post(`/api/v1/engines/${n}/denim`,{policy:p});toast(`${n}: Denim=${p}`);refresh()}
async function switchPreset(p){await post(`/api/v1/preset/${p}`);toast(`Loaded preset ${p}`);refresh()}
async function runDoctor(){const d=await apiGet("/api/v1/doctor");toast(d.healthy?"sv doctor: all checks passed":"sv doctor: "+d.findings.length+" finding(s)");refresh()}
async function runFix(){const f=await post("/api/v1/doctor/fix");toast("sv fix: "+f.actions_taken.length+" action(s)");refresh()}
async function createSnapshot(){const s=await post("/api/v1/snapshots",{reason:"webui-manual"});toast("Snapshot "+s.id);refresh()}
async function rollback(id){await post(`/api/v1/snapshots/${id}/rollback`);toast("Rolled back to "+id);refresh()}
async function fleetAct(url,msg){await post(url);toast(msg);refresh()}
async function setOtaChannel(ch){await post("/api/v1/fleet/ota/channel",{channel:ch});toast("OTA channel -> "+ch);refresh()}
async function netAct(url,body,msg){await post(url,body);toast(msg);refresh()}
async function genJoinToken(){const t=await post("/api/v1/network/tokens",{user:$("tok-user").value||"admin",tags:$("tok-tags").value||"tag:client",reusable:false});toast("Generated Wink token "+t.id);refresh()}
async function addAcl(){await post("/api/v1/network/acls",{action:$("acl-act").value,src:$("acl-src").value,dst:$("acl-dst").value,comment:"webui"});$("acl-src").value="";$("acl-dst").value="";toast("Added ACL rule");refresh()}
async function toggleAdblock(){await post("/api/v1/network/dns/adblock");toast("Toggled sexdns AdBlock");refresh()}
async function addRewrite(){await post("/api/v1/network/dns/rewrites",{pattern:$("rw-pat").value,target:$("rw-tgt").value,record_type:"A"});$("rw-pat").value="";$("rw-tgt").value="";toast("Added DNS rewrite");refresh()}
function connectSSE(){
  const t=authToken();
  const es=new EventSource("/api/v1/events"+(t?"?token="+encodeURIComponent(t):""));
  es.onopen=()=>{$("sse-pill").textContent="SSE: live";$("sse-pill").className="pill ok"};
  es.onerror=()=>{$("sse-pill").textContent="SSE: reconnecting";$("sse-pill").className="pill warn"};
  es.onmessage=e=>addEv("event",e.data);
  ["workspace.init","supervisor.boot","engine.start","engine.stop","denim.policy","denim.sweep","hotswap.begin","hotswap.commit","hotswap.rollback","sexfs2.snapshot","sexfs2.rollback","supervisor.fix","collar.vpn","fleet.x9","fleet.replication","fleet.ota","network.route","network.exit_node","network.token","network.acl","network.dns","terminal.exec","backend.sync"].forEach(k=>{
    es.addEventListener(k,e=>{try{const j=JSON.parse(e.data);addEv(j.kind,j.message)}catch{addEv(k,e.data)}});
  });
}
function addEv(kind,msg){
  const box=$("events");const d=document.createElement("div");d.className="ev";d.textContent=`[${kind}] ${msg}`;
  box.prepend(d);while(box.children.length>40)box.removeChild(box.lastChild);
}
refresh();connectSSE();setInterval(refresh,5000);
</script></body></html>
"##;
