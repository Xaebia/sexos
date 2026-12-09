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

use crate::manifest::{DenimPolicy, KillSwitchMode};
use crate::supervisor::{OpsEvent, OpsWorkspace};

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
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            headers: vec![(String::from("Cache-Control"), String::from("no-store"))],
            body: format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(msg)),
        }
    }

    /// Serialize into wire HTTP/1.1 bytes.
    pub fn to_http1_bytes(&self) -> Vec<u8> {
        let mut out = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len()
        );
        for (k, v) in &self.headers {
            out.push_str(k);
            out.push_str(": ");
            out.push_str(v);
            out.push_str("\r\n");
        }
        out.push_str("\r\n");
        out.push_str(&self.body);
        out.into_bytes()
    }
}

/// Parse an HTTP/1.1 request buffer into an [`HttpRequest`].
pub fn parse_http_request(raw: &[u8]) -> Option<HttpRequest> {
    let text = core::str::from_utf8(raw).ok()?;
    let (head, body) = match text.find("\r\n\r\n") {
        Some(idx) => (&text[..idx], &text[idx + 4..]),
        None => (text, ""),
    };
    let mut lines = head.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = HttpMethod::parse(parts.next()?)?;
    let target = parts.next()?;
    let (path, query) = split_path_query(target);
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body: body.to_string(),
    })
}

/// Format a single [`OpsEvent`] as an SSE wire frame.
pub fn format_sse_event(ev: &OpsEvent) -> String {
    let eng_json = match &ev.engine {
        Some(e) => format!("\"{}\"", json_escape(e)),
        None => String::from("null"),
    };
    format!(
        "id: {}\nevent: {}\ndata: {{\"id\":{},\"timestamp_ms\":{},\"kind\":\"{}\",\"engine\":{},\"message\":\"{}\"}}\n\n",
        ev.id,
        ev.kind,
        ev.id,
        ev.timestamp_ms,
        json_escape(&ev.kind),
        eng_json,
        json_escape(&ev.message)
    )
}

/// Route an HTTP request against the live [`OpsWorkspace`].
pub fn handle_http(ws: &mut OpsWorkspace, req: &HttpRequest, now_ms: u64) -> HttpResponse {
    let path = req.path.as_str();
    match (req.method, path) {
        (HttpMethod::Get, "/") | (HttpMethod::Get, "/index.html") => {
            HttpResponse::ok_html(DASHBOARD_HTML.to_string())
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
        (HttpMethod::Get, "/api/v1/events") => {
            let mut body = String::new();
            body.push_str(&format!(
                "event: status\ndata: {}\n\n",
                serialize_status_json(ws)
            ));
            for ev in &ws.events {
                body.push_str(&format_sse_event(ev));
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
                    Ok(reclaimed) => HttpResponse::ok_json(format!(
                        "{{\"ok\":true,\"engine\":\"{}\",\"policy\":\"{}\",\"reclaimed_kib\":{}}}",
                        json_escape(name),
                        policy.as_str(),
                        reclaimed
                    )),
                    Err(e) => HttpResponse::error_json(404, "Not Found", &e.to_string()),
                }
            } else {
                match ws.sweep_denim(Some(name), now_ms) {
                    Ok(reclaimed) => HttpResponse::ok_json(format!(
                        "{{\"ok\":true,\"engine\":\"{}\",\"reclaimed_kib\":{}}}",
                        json_escape(name),
                        reclaimed
                    )),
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
// Zero-dep JSON serialization helpers
// ============================================================================

pub fn serialize_status_json(ws: &OpsWorkspace) -> String {
    let denim = ws.telemetry.denim_summary();
    let vpn = ws.telemetry.vpn_policy_status(&ws.manifest);
    let healthy_count = ws
        .runtimes
        .values()
        .filter(|r| r.state == crate::supervisor::EngineState::Healthy)
        .count();
    let enabled_count = ws.manifest.engines.iter().filter(|e| e.enabled).count();
    let doctor = ws.doctor();

    let mut disks_json = String::from("[");
    for (i, d) in ws.telemetry.host.disks.iter().enumerate() {
        if i > 0 {
            disks_json.push(',');
        }
        disks_json.push_str(&format!(
            "{{\"device\":\"{}\",\"model\":\"{}\",\"protocol\":\"{}\",\"capacity_gib\":{},\"used_gib\":{},\"temp_c\":{},\"wear_pct\":{},\"smart_healthy\":{}}}",
            json_escape(&d.device),
            json_escape(&d.model),
            d.protocol.as_str(),
            d.capacity_gib,
            d.used_gib,
            d.temp_c,
            d.wear_pct,
            d.smart_healthy
        ));
    }
    disks_json.push(']');

    format!(
        "{{\"hostname\":\"{}\",\"profile\":\"{}\",\"edition\":\"{}\",\"ota_channel\":\"{}\",\"uptime_secs\":{},\"cpu_cores\":{},\"cpu_usage_pct_x10\":{},\"vpn_cpu_pct_x10\":{},\"ram_total_mib\":{},\"ram_resident_kib\":{},\"denim_active_kib\":{},\"denim_uncompressed_kib\":{},\"denim_slab_kib\":{},\"denim_saved_kib\":{},\"denim_ratio_x100\":{},\"swap_total_mib\":{},\"swap_used_mib\":{},\"engines_total\":{},\"engines_enabled\":{},\"engines_healthy\":{},\"doctor_healthy\":{},\"doctor_findings\":{},\"snapshots_count\":{},\"vpn_region\":{},\"vpn_strict_count\":{},\"vpn_dns_leak_guard\":{},\"disks\":{}}}",
        json_escape(&ws.telemetry.host.hostname),
        ws.manifest.server.profile.as_str(),
        json_escape(&ws.manifest.server.edition),
        json_escape(&ws.manifest.server.ota_channel),
        ws.telemetry.host.uptime_secs,
        ws.telemetry.host.cpu_cores,
        ws.telemetry.host.cpu_usage_pct_x10,
        ws.telemetry.host.vpn_cpu_pct_x10,
        ws.telemetry.host.ram_total_mib,
        denim.total_resident_kib,
        denim.active_working_set_kib,
        denim.denim_uncompressed_kib,
        denim.denim_slab_kib,
        denim.total_saved_kib,
        denim.aggregate_ratio_x100,
        ws.telemetry.host.swap_total_mib,
        ws.telemetry.host.swap_used_mib,
        ws.manifest.engines.len(),
        enabled_count,
        healthy_count,
        doctor.healthy,
        doctor.findings.len(),
        ws.snapshots.len(),
        match vpn.active_egress_region {
            Some(ref r) => format!("\"{}\"", json_escape(r)),
            None => String::from("null"),
        },
        vpn.strict_engines.len(),
        vpn.dns_leak_guard_enabled,
        disks_json
    )
}

pub fn serialize_engines_json(ws: &OpsWorkspace) -> String {
    let mut out = String::from("[");
    for (i, eng) in ws.manifest.engines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if let Some(obj) = serialize_single_engine_json(ws, &eng.name) {
            out.push_str(&obj);
        }
    }
    out.push(']');
    out
}

pub fn serialize_single_engine_json(ws: &OpsWorkspace, name: &str) -> Option<String> {
    let eng = ws.manifest.engine(name)?;
    let rt = ws.runtimes.get(name)?;
    let mem = ws.telemetry.engines.get(name);
    let (active_kib, uncomp_kib, slab_kib, ratio_x100) = match mem {
        Some(m) => (
            m.active_working_set_kib,
            m.denim_uncompressed_kib,
            m.denim_slab_kib,
            m.compression_ratio_x100(),
        ),
        None => (0, 0, 0, 100),
    };

    Some(format!(
        "{{\"name\":\"{}\",\"description\":\"{}\",\"enabled\":{},\"binary\":\"{}\",\"pku_key\":{},\"state\":\"{}\",\"pd_id\":{},\"generation\":{},\"restart_count\":{},\"uptime_secs\":{},\"denim_policy\":\"{}\",\"ram_cap_mib\":{},\"active_kib\":{},\"denim_uncompressed_kib\":{},\"denim_slab_kib\":{},\"compression_ratio_x100\":{},\"kill_switch\":\"{}\",\"vpn_egress\":{},\"dns_leak_guard\":{},\"depends_on\":{},\"caps\":{},\"routes_count\":{},\"timers_count\":{}}}",
        json_escape(&eng.name),
        json_escape(&eng.description),
        eng.enabled,
        json_escape(&eng.binary),
        eng.pku_key,
        rt.state.as_str(),
        rt.pd_id,
        rt.generation,
        rt.restart_count,
        rt.uptime_secs,
        eng.denim_policy.as_str(),
        eng.ram_cap_mib,
        active_kib,
        uncomp_kib,
        slab_kib,
        ratio_x100,
        eng.kill_switch.as_str(),
        match &eng.vpn_egress {
            Some(r) => format!("\"{}\"", json_escape(r)),
            None => String::from("null"),
        },
        eng.dns_leak_guard,
        json_str_array(&eng.depends_on),
        json_str_array(&eng.caps),
        eng.routes.len(),
        eng.timers.len()
    ))
}

fn serialize_boot_plan_json(waves: &[crate::supervisor::BootWave]) -> String {
    let mut out = String::from("{\"waves\":[");
    for (i, w) in waves.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"wave\":{},\"engines\":{}}}",
            w.wave_index,
            json_str_array(&w.engines)
        ));
    }
    out.push_str("]}");
    out
}

fn serialize_doctor_json(rep: &crate::supervisor::DoctorReport) -> String {
    let mut out = format!("{{\"healthy\":{},\"findings\":[", rep.healthy);
    for (i, f) in rep.findings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"severity\":\"{}\",\"engine\":{},\"code\":\"{}\",\"message\":\"{}\",\"auto_fixable\":{}}}",
            f.severity.as_str(),
            match &f.engine {
                Some(e) => format!("\"{}\"", json_escape(e)),
                None => String::from("null"),
            },
            json_escape(&f.code),
            json_escape(&f.message),
            f.auto_fixable
        ));
    }
    out.push_str("]}");
    out
}

fn serialize_fix_json(fix: &crate::supervisor::FixReport) -> String {
    format!(
        "{{\"ok\":true,\"actions_taken\":{},\"remaining_issues\":{}}}",
        json_str_array(&fix.actions_taken),
        fix.remaining_issues
    )
}

fn serialize_snapshots_json(ws: &OpsWorkspace) -> String {
    let mut out = String::from("[");
    for (i, s) in ws.snapshots.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serialize_snapshot_obj(s));
    }
    out.push(']');
    out
}

fn serialize_snapshot_obj(s: &crate::supervisor::SnapshotRecord) -> String {
    format!(
        "{{\"id\":\"{}\",\"created_at_ms\":{},\"reason\":\"{}\",\"root_txg\":{},\"manifest_hash\":\"{:016x}\",\"cow_bytes_saved\":{}}}",
        json_escape(&s.id),
        s.created_at_ms,
        json_escape(&s.reason),
        s.root_txg,
        s.manifest_hash,
        s.cow_bytes_saved
    )
}

fn serialize_routes_json(ws: &OpsWorkspace) -> String {
    let mut out = String::from("[");
    let mut first = true;
    for eng in &ws.manifest.engines {
        for r in &eng.routes {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&format!(
                "{{\"engine\":\"{}\",\"host\":\"{}\",\"upstream\":\"{}\",\"tls\":\"{}\",\"auth\":\"{}\",\"css_inject\":{}}}",
                json_escape(&eng.name),
                json_escape(&r.host),
                json_escape(&r.upstream),
                r.tls.as_str(),
                r.auth.as_str(),
                match &r.css_inject {
                    Some(c) => format!("\"{}\"", json_escape(c)),
                    None => String::from("null"),
                }
            ));
        }
    }
    out.push(']');
    out
}

fn serialize_collar_json(ws: &OpsWorkspace) -> String {
    let entries = ws.telemetry.audit_collar(&ws.manifest);
    let mut out = String::from("[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"engine\":\"{}\",\"pku_key\":{},\"runtime_mint\":{},\"capabilities\":{},\"vpn_egress\":{},\"kill_switch\":\"{}\",\"dns_leak_guard\":{},\"audit_ok\":{},\"warnings\":{}}}",
            json_escape(&e.engine),
            e.pku_key,
            e.runtime_mint,
            json_str_array(&e.capabilities),
            match &e.vpn_egress {
                Some(r) => format!("\"{}\"", json_escape(r)),
                None => String::from("null"),
            },
            e.kill_switch.as_str(),
            e.dns_leak_guard,
            e.audit_ok,
            json_str_array(&e.warnings)
        ));
    }
    out.push(']');
    out
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(item));
        out.push('"');
    }
    out.push(']');
    out
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            other => out.push(other),
        }
    }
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

/// Extract a parameter from either query string, `k=v` form body, or simple JSON body.
fn extract_param(req: &HttpRequest, key: &str) -> Option<String> {
    if let Some(v) = req.query.get(key) {
        return Some(v.clone());
    }
    let body = req.body.trim();
    if body.is_empty() {
        return None;
    }
    // Simple JSON extraction: `"key":"val"` or `"key":true`
    let needle = format!("\"{}\"", key);
    if let Some(pos) = body.find(&needle) {
        let after = body[pos + needle.len()..].trim_start();
        if let Some(after_colon) = after.strip_prefix(':') {
            let val_part = after_colon.trim_start();
            if let Some(rest) = val_part.strip_prefix('"') {
                if let Some(end) = rest.find('"') {
                    return Some(rest[..end].to_string());
                }
            } else {
                let end = val_part
                    .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
                    .unwrap_or(val_part.len());
                return Some(val_part[..end].to_string());
            }
        }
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

/// Self-contained, zero-external-CDN dark-mode HTML5/CSS/JS Server Dashboard Workspace.
pub const DASHBOARD_HTML: &str = r##"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SexOS Server Workspace — sex-ops</title>
<style>
:root{--bg:#0d0f14;--panel:#151922;--card:#1b212d;--line:#2a3244;--fg:#e8ecf4;--mut:#8b95ab;--acc:#c084fc;--cyan:#38bdf8;--ok:#4ade80;--warn:#fbbf24;--err:#f87171;--bar:#242c3d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:12px 18px;background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:10}
.brand{font-weight:700;font-size:16px;letter-spacing:.02em;display:flex;align-items:center;gap:8px}
.brand b{color:var(--acc)}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 8px;border-radius:999px;font-size:11.5px;font-weight:600;background:var(--card);border:1px solid var(--line)}
.pill.ok{color:var(--ok);border-color:#22543d}.pill.warn{color:var(--warn);border-color:#78350f}.pill.err{color:var(--err);border-color:#7f1d1d}.pill.acc{color:var(--acc);border-color:#581c87}
.spacer{flex:1}
button,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:7px;padding:5px 10px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:var(--acc)}
button.primary{background:var(--acc);color:#0d0f14;border-color:var(--acc);font-weight:600}
main{max-width:1360px;margin:0 auto;padding:16px 18px 48px;display:flex;flex-direction:column;gap:18px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.kpi label{display:block;color:var(--mut);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em}
.kpi strong{display:block;font-size:19px;margin-top:3px;font-variant-numeric:tabular-nums}
.kpi small{color:var(--mut);font-size:11.5px}
section h2{margin:0 0 10px;font-size:14.5px;letter-spacing:.03em;text-transform:uppercase;color:var(--mut);display:flex;align-items:center;justify-content:space-between}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 14px;display:flex;flex-direction:column;gap:8px}
.tile-head{display:flex;align-items:center;gap:8px;justify-content:space-between}
.tile-name{font-weight:700;font-size:15px}
.desc{color:var(--mut);font-size:12px;min-height:30px}
.meta{display:flex;gap:6px;flex-wrap:wrap;font-size:11.5px}
.bar{height:8px;background:var(--bar);border-radius:4px;overflow:hidden;display:flex}
.bar-active{background:var(--cyan);height:100%}.bar-slab{background:var(--acc);height:100%}
.actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:2px}
.actions button,.actions select{padding:4px 8px;font-size:12px}
.split{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:900px){.split{grid-template-columns:1fr}}
.box{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px 14px;overflow:auto}
.waves{display:flex;gap:10px;flex-wrap:wrap}
.wave{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:140px}
.wave b{display:block;color:var(--acc);font-size:11.5px;margin-bottom:4px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:600;font-size:11.5px;text-transform:uppercase}
#events{max-height:220px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;display:flex;flex-direction:column;gap:4px}
.ev{padding:4px 7px;background:var(--card);border-radius:5px;border-left:3px solid var(--acc)}
#toast{position:fixed;bottom:16px;right:16px;background:var(--acc);color:#0d0f14;padding:8px 14px;border-radius:8px;font-weight:600;display:none}
</style></head><body>
<header>
  <div class="brand"><b>SexOS</b> Server Workspace <span id="host-pill" class="pill acc">...</span></div>
  <span id="sse-pill" class="pill">SSE: connecting</span>
  <span id="doc-pill" class="pill">doctor: ...</span>
  <div class="spacer"></div>
  <button onclick="switchPreset('zima')">Preset: zima</button>
  <button onclick="switchPreset('narwal')">Preset: narwal</button>
  <button onclick="runDoctor()">sv doctor</button>
  <button onclick="runFix()">sv fix</button>
  <button class="primary" onclick="createSnapshot()">+ SEXFS2 Snapshot</button>
</header>
<main>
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
</main>
<div id="toast"></div>
<script>
"use strict";
const $=id=>document.getElementById(id);
function toast(msg){const t=$("toast");t.textContent=msg;t.style.display="block";clearTimeout(toast.t);toast.t=setTimeout(()=>t.style.display="none",2600)}
function mib(kib){return (kib/1024).toFixed(1)+" MiB"}
function stateCls(s){return s==="Healthy"?"ok":(s==="Degraded"||s==="Backoff"||s==="Hotswapping")?"warn":s==="Quarantined"?"err":""}
async function post(url,body){const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):"{}"});if(!r.ok)throw new Error("HTTP "+r.status);return r.json()}
async function refresh(){
  const [st,engs,plan,routes,collar,snaps]=await Promise.all([
    fetch("/api/v1/status").then(r=>r.json()),
    fetch("/api/v1/engines").then(r=>r.json()),
    fetch("/api/v1/boot-plan").then(r=>r.json()),
    fetch("/api/v1/routes").then(r=>r.json()),
    fetch("/api/v1/collar").then(r=>r.json()),
    fetch("/api/v1/snapshots").then(r=>r.json())
  ]);
  $("host-pill").textContent=st.hostname+" ("+st.profile+")";
  const dp=$("doc-pill");dp.textContent=st.doctor_healthy?"doctor: OK":"doctor: "+st.doctor_findings+" issue(s)";dp.className="pill "+(st.doctor_healthy?"ok":"warn");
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
      <div class="tile-head"><span class="tile-name">${e.name}</span><span class="pill ${stateCls(e.state)}">${e.state}</span></div>
      <div class="desc">${e.description||e.binary}</div>
      <div class="meta">
        <span class="pill acc">PKEY_${e.pku_key}</span>
        <span class="pill">gen ${e.generation}</span>
        <span class="pill">Denim: ${e.denim_policy} (${(e.compression_ratio_x100/100).toFixed(2)}x)</span>
        ${e.vpn_egress?`<span class="pill ok">VPN ${e.vpn_egress} (${e.kill_switch})</span>`:""}
      </div>
      <div><small>${mib(e.active_kib)} active + ${mib(e.denim_slab_kib)} slab / ${e.ram_cap_mib} MiB cap</small>
        <div class="bar"><div class="bar-active" style="width:${actPct}%"></div><div class="bar-slab" style="width:${slabPct}%"></div></div>
      </div>
      <div class="actions">
        <button onclick="engAct('${e.name}','start')">Start</button>
        <button onclick="engAct('${e.name}','stop')">Stop</button>
        <button onclick="engAct('${e.name}','restart')">Restart</button>
        <button onclick="engAct('${e.name}','toggle')">${e.enabled?"Disable":"Enable"}</button>
        <button onclick="engAct('${e.name}','hotswap')">Hotswap</button>
        <select onchange="setDenim('${e.name}',this.value)">
          ${["Pinned","Standard","AggressiveIdle","DeepFreeze"].map(p=>`<option ${p===e.denim_policy?"selected":""}>${p}</option>`).join("")}
        </select>
      </div>
    </div>`;
  }).join("");
  $("waves").innerHTML=(plan.waves||[]).map(w=>`<div class="wave"><b>Wave ${w.wave}</b>${w.engines.map(n=>`<div>${n}</div>`).join("")}</div>`).join("");
  $("routes").innerHTML=routes.map(r=>`<tr><td>${r.host}</td><td>${r.engine}</td><td>${r.upstream}</td><td>${r.tls}</td><td>${r.auth}</td></tr>`).join("");
  $("collar").innerHTML=collar.map(c=>`<tr><td>${c.engine}</td><td>PKEY_${c.pku_key}</td><td>${c.vpn_egress?c.vpn_egress+" ("+c.kill_switch+")":"direct"}</td><td>${c.capabilities.length}</td><td><span class="pill ${c.audit_ok?"ok":"err"}">${c.audit_ok?"OK":"WARN"}</span></td></tr>`).join("");
  $("snaps").innerHTML=snaps.slice().reverse().map(s=>`<tr><td>${s.id}</td><td>${s.root_txg}</td><td>${s.reason}</td><td><button onclick="rollback('${s.id}')">Rollback</button></td></tr>`).join("");
}
async function engAct(n,a){await post(`/api/v1/engines/${n}/${a}`);toast(`${n}: ${a}`);refresh()}
async function setDenim(n,p){await post(`/api/v1/engines/${n}/denim`,{policy:p});toast(`${n}: Denim=${p}`);refresh()}
async function switchPreset(p){await post(`/api/v1/preset/${p}`);toast(`Loaded preset ${p}`);refresh()}
async function runDoctor(){const d=await fetch("/api/v1/doctor").then(r=>r.json());toast(d.healthy?"sv doctor: all checks passed":"sv doctor: "+d.findings.length+" finding(s)");refresh()}
async function runFix(){const f=await post("/api/v1/doctor/fix");toast("sv fix: "+f.actions_taken.length+" action(s)");refresh()}
async function createSnapshot(){const s=await post("/api/v1/snapshots",{reason:"webui-manual"});toast("Snapshot "+s.id);refresh()}
async function rollback(id){await post(`/api/v1/snapshots/${id}/rollback`);toast("Rolled back to "+id);refresh()}
function connectSSE(){
  const es=new EventSource("/api/v1/events");
  es.onopen=()=>{$("sse-pill").textContent="SSE: live";$("sse-pill").className="pill ok"};
  es.onerror=()=>{$("sse-pill").textContent="SSE: reconnecting";$("sse-pill").className="pill warn"};
  es.onmessage=e=>addEv("event",e.data);
  ["workspace.init","supervisor.boot","engine.start","engine.stop","denim.policy","denim.sweep","hotswap.begin","hotswap.commit","hotswap.rollback","sexfs2.snapshot","sexfs2.rollback","supervisor.fix","collar.vpn"].forEach(k=>{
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
