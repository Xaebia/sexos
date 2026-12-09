// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS Server Edition — `sex-vault` Daemon Binary**
//!
//! Single lightweight native daemon replacing Nextcloud + Collabora + MinIO + Samba + Immich:
//! - Persistent filesystem / `SEXFS2` [`DiskObjectStorage`] backing S3, WebUI Files, and SMB3.
//! - HTTP/1.1 server exposing:
//!   - `/` & `/ui` — Embedded zero-CDN dark-mode Quil Cloud + Files + Gaze + Health WebUI
//!   - `/api/quil/*` — Quil Cloud live CRDT docs/sheets, presence, comments, Multipass shares & SEXFS2 revisions
//!   - `/api/assets*`, `/api/timeline/*`, `/api/search/smart`, `/api/people*`, `/api/albums*` — Gaze / Immich API
//!   - `/api/files*` — Direct Vault file browser & drag-and-drop upload
//!   - `/api/health/storage`, `/api/telemetry` — NVMe/SATA SMART & SEXFS2 snapshot telemetry
//!   - `/dav/*`, `/caldav/*`, `/carddav/*` — WebDAV / CalDAV / CardDAV router
//!   - `/s3/*` — S3-compatible object gateway (buckets, objects, byte ranges, ListObjectsV2 XML)
//! - Optional SMB3 Direct-TCP listener (`--smb-bind`, e.g. `0.0.0.0:4450`).

mod disk_storage;

#[cfg(target_os = "hermit")]
use sex_std as _;

use disk_storage::DiskObjectStorage;
use sex_vault::dav::{CollectionKind, DavCapability, DavMethod, DavRequest};
use sex_vault::s3::{
    list_buckets_xml, list_objects_v2_xml, ListObjectsV2Request, ObjectStorage, SigV4Credentials,
};
use sex_vault::smb3::{decode_netbios_frame, encode_netbios_frame};
use sex_vault::storage_health::{RetentionPolicy, SmartThresholds};
use sex_vault::{webui, VaultEngine};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADER_LINES: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

pub struct HttpResponse {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn json(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: String::from("application/json; charset=utf-8"),
            headers: Vec::new(),
            body: body.into_bytes(),
        }
    }

    fn html(status: u16, body: &str) -> Self {
        Self {
            status,
            content_type: String::from("text/html; charset=utf-8"),
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    fn xml(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: String::from("application/xml; charset=utf-8"),
            headers: Vec::new(),
            body: body.into_bytes(),
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        206 => "Partial Content",
        207 => "Multi-Status",
        93 => "Locked",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        412 => "Precondition Failed",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    }
}

#[derive(Clone, Debug)]
pub struct AuthPolicy {
    pub require_auth: bool,
    pub bearer_token: Option<String>,
}

impl Default for AuthPolicy {
    fn default() -> Self {
        Self {
            require_auth: false,
            bearer_token: None,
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

fn is_http_bearer_or_s3_authorized(
    engine: &VaultEngine<DiskObjectStorage>,
    policy: &AuthPolicy,
    req: &HttpRequest,
) -> bool {
    if !policy.require_auth {
        return true;
    }
    if let Some(auth) = req.headers.get("authorization") {
        if let Some(tok) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
            .map(str::trim)
        {
            if let Some(ref exp) = policy.bearer_token {
                if !exp.is_empty() && constant_time_eq(tok.as_bytes(), exp.as_bytes()) {
                    return true;
                }
            }
            if engine.s3.credentials.iter().any(|c| {
                !c.secret_access_key.is_empty()
                    && constant_time_eq(tok.as_bytes(), c.secret_access_key.as_bytes())
            }) {
                return true;
            }
        }
    }
    if is_sigv4_authorized(engine, req) {
        return true;
    }
    false
}

fn is_sigv4_authorized(engine: &VaultEngine<DiskObjectStorage>, req: &HttpRequest) -> bool {
    let hdr_refs: Vec<(&str, &str)> = req
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    engine.s3.credentials.iter().any(|creds| {
        sex_vault::s3::verify_request(
            creds,
            &req.method,
            &req.path,
            &req.query,
            &hdr_refs,
            &req.body,
        )
        .is_ok()
    })
}

pub fn dispatch_http_with_auth(
    engine: &mut VaultEngine<DiskObjectStorage>,
    req: &HttpRequest,
    ts_ms: u64,
    policy: &AuthPolicy,
) -> HttpResponse {
    let p = req.path.as_str();
    let m = req.method.to_ascii_uppercase();

    // 1. Embedded WebUI and Health remain accessible; data/control/storage endpoints check policy.
    if m == "GET" && (p == "/" || p == "/ui" || p == "/index.html") {
        return HttpResponse::html(200, webui::WORKSPACE_HTML);
    }

    if policy.require_auth {
        if p == "/s3" || p.starts_with("/s3/") {
            let bearer_ok = req
                .headers
                .get("authorization")
                .and_then(|a| a.strip_prefix("Bearer ").or_else(|| a.strip_prefix("bearer ")))
                .is_some_and(|tok| {
                    policy
                        .bearer_token
                        .as_deref()
                        .is_some_and(|exp| !exp.is_empty() && constant_time_eq(tok.trim().as_bytes(), exp.as_bytes()))
                });
            if !bearer_ok && !is_sigv4_authorized(engine, req) {
                return HttpResponse::xml(
                    403,
                    sex_vault::s3::S3Error::AccessDenied.to_xml(p),
                );
            }
        } else if p.starts_with("/api/quil/")
            || p.starts_with("/api/assets")
            || p.starts_with("/api/timeline/")
            || p == "/api/search/smart"
            || p.starts_with("/api/people")
            || p.starts_with("/api/albums")
            || p == "/api/files"
            || p.starts_with("/api/files/")
            || p.starts_with("/dav")
            || p.starts_with("/caldav")
            || p.starts_with("/carddav")
        {
            if !is_http_bearer_or_s3_authorized(engine, policy, req) {
                let mut resp = HttpResponse::json(401, String::from("{\"error\":\"unauthorized\"}"));
                resp.headers.push((
                    String::from("WWW-Authenticate"),
                    String::from("Bearer realm=\"SexOS-Vault\""),
                ));
                return resp;
            }
        }
    }

    dispatch_http(engine, req, ts_ms)
}

/// Dispatch an HTTP request across all `sex-vault` subsystems.
pub fn dispatch_http(
    engine: &mut VaultEngine<DiskObjectStorage>,
    req: &HttpRequest,
    ts_ms: u64,
) -> HttpResponse {
    let p = req.path.as_str();
    let m = req.method.to_ascii_uppercase();

    // 1. Embedded WebUI
    if m == "GET" && (p == "/" || p == "/ui" || p == "/index.html") {
        return HttpResponse::html(200, webui::WORKSPACE_HTML);
    }

    // 2. Quil Cloud CRDT Docs/Sheets + Multipass Shares
    if p.starts_with("/api/quil/") {
        let body_str = String::from_utf8_lossy(&req.body);
        let (st, json) = engine.quil.handle_http(
            &m,
            p,
            &req.query,
            &body_str,
            ts_ms,
            Some(&mut engine.snapshots),
        );
        return HttpResponse::json(st, json);
    }

    // 3. Gaze Photo Cloud / Immich API
    if p.starts_with("/api/assets")
        || p.starts_with("/api/timeline/")
        || p == "/api/search/smart"
        || p.starts_with("/api/people")
        || p.starts_with("/api/albums")
    {
        let body_str = String::from_utf8_lossy(&req.body);
        let (st, json) = engine.gaze.handle_api(&m, p, &req.query, &body_str, ts_ms);
        return HttpResponse::json(st, json);
    }

    // 4. WebUI File Browser Bridge over DiskObjectStorage (`/api/files`)
    if p == "/api/files" && m == "GET" {
        let bucket = query_get(&req.query, "bucket").unwrap_or("cloud");
        if !engine.s3.storage.bucket_exists(bucket) {
            let _ = engine.s3.storage.create_bucket(bucket, ts_ms);
        }
        return match engine.s3.storage.list_objects_v2(&ListObjectsV2Request {
            bucket: String::from(bucket),
            prefix: String::new(),
            delimiter: None,
            continuation_token: None,
            max_keys: 1000,
        }) {
            Ok(res) => {
                let mut out = String::from("{\"files\":[");
                for (i, obj) in res.contents.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!(
                        "{{\"key\":\"{}\",\"size\":{},\"content_type\":\"{}\"}}",
                        escape_json(&obj.key),
                        obj.size,
                        escape_json(&obj.content_type)
                    ));
                }
                out.push_str("]}");
                HttpResponse::json(200, out)
            }
            Err(e) => HttpResponse::json(e.http_status(), format!("{{\"error\":\"{}\"}}", e.code())),
        };
    }

    if let Some(rest) = p.strip_prefix("/api/files/") {
        if let Some((bucket, key)) = rest.split_once('/') {
            if !engine.s3.storage.bucket_exists(bucket) {
                let _ = engine.s3.storage.create_bucket(bucket, ts_ms);
            }
            return match m.as_str() {
                "PUT" | "POST" => {
                    let ct = req
                        .headers
                        .get("content-type")
                        .cloned()
                        .unwrap_or_else(|| String::from("application/octet-stream"));
                    match engine.s3.storage.put_object(
                        bucket,
                        key,
                        &ct,
                        BTreeMap::new(),
                        req.body.clone(),
                        ts_ms,
                    ) {
                        Ok(meta) => HttpResponse::json(
                            201,
                            format!(
                                "{{\"key\":\"{}\",\"size\":{},\"etag\":{}}}",
                                escape_json(&meta.key),
                                meta.size,
                                meta.etag
                            ),
                        ),
                        Err(e) => {
                            HttpResponse::json(e.http_status(), format!("{{\"error\":\"{}\"}}", e.code()))
                        }
                    }
                }
                "GET" => match engine.s3.storage.get_object(bucket, key, None) {
                    Ok(slice) => HttpResponse {
                        status: 200,
                        content_type: slice.meta.content_type,
                        headers: vec![(String::from("ETag"), slice.meta.etag)],
                        body: slice.data,
                    },
                    Err(e) => {
                        HttpResponse::json(e.http_status(), format!("{{\"error\":\"{}\"}}", e.code()))
                    }
                },
                "DELETE" => match engine.s3.storage.delete_object(bucket, key) {
                    Ok(()) => HttpResponse::json(200, String::from("{\"deleted\":true}")),
                    Err(e) => {
                        HttpResponse::json(e.http_status(), format!("{{\"error\":\"{}\"}}", e.code()))
                    }
                },
                _ => HttpResponse::json(405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }
    }

    // 5. Storage Health & Telemetry
    if m == "GET" && (p == "/api/health/storage" || p == "/api/telemetry") {
        let t = engine.telemetry();
        let mut drives_json = String::from("[");
        for (i, d) in engine.smart.reports().iter().enumerate() {
            if i > 0 {
                drives_json.push(',');
            }
            drives_json.push_str(&format!(
                "{{\"device\":\"{}\",\"model\":\"{}\",\"temp_c\":{},\"wear_remaining_pct\":{},\"severity\":\"{:?}\"}}",
                escape_json(&d.device_id),
                escape_json(&d.model),
                d.temperature_c,
                d.wear_remaining_pct,
                d.severity
            ));
        }
        drives_json.push(']');
        let body = format!(
            "{{\"severity\":\"{:?}\",\"alerts\":{},\"snapshots\":{},\"s3_buckets\":{},\"gaze_assets\":{},\"quil_docs\":{},\"smb3_sessions\":{},\"drives\":{}}}",
            t.storage_severity,
            t.active_alerts,
            t.tracked_snapshots,
            t.s3_buckets,
            t.gaze_assets,
            t.quil_docs,
            t.smb3_sessions,
            drives_json
        );
        return HttpResponse::json(200, body);
    }

    // 6. WebDAV / CalDAV / CardDAV
    if p.starts_with("/dav") || p.starts_with("/caldav") || p.starts_with("/carddav") {
        let Some(dav_method) = DavMethod::parse(&m) else {
            return HttpResponse::json(405, String::from("{\"error\":\"unsupported_dav_method\"}"));
        };
        let depth = req
            .headers
            .get("depth")
            .and_then(|d| d.parse::<u8>().ok())
            .unwrap_or(1);
        let cap = DavCapability::full_access("admin", "/");
        let dav_req = DavRequest {
            method: dav_method,
            path: req.path.clone(),
            depth,
            content_type: req
                .headers
                .get("content-type")
                .cloned()
                .unwrap_or_else(|| String::from("application/octet-stream")),
            if_match: req.headers.get("if-match").cloned(),
            if_none_match: req.headers.get("if-none-match").cloned(),
            body: req.body.clone(),
        };
        let reply = engine.dav.handle(&cap, &dav_req);
        let mut hdrs = reply.headers;
        if let Some(etag) = reply.etag {
            hdrs.push((String::from("ETag"), etag));
        }
        return HttpResponse {
            status: reply.status,
            content_type: reply.content_type,
            headers: hdrs,
            body: reply.body,
        };
    }

    // 7. S3 Object Gateway (`/s3`, `/s3/:bucket`, `/s3/:bucket/:key`)
    if p == "/s3" || p == "/s3/" {
        if m == "GET" {
            return HttpResponse::xml(200, list_buckets_xml(&engine.s3.storage.list_buckets()));
        }
    }
    if let Some(rest) = p.strip_prefix("/s3/") {
        let rest = rest.trim_matches('/');
        if let Some((bucket, key)) = rest.split_once('/') {
            return match m.as_str() {
                "PUT" => {
                    let ct = req
                        .headers
                        .get("content-type")
                        .cloned()
                        .unwrap_or_else(|| String::from("application/octet-stream"));
                    match engine.s3.storage.put_object(
                        bucket,
                        key,
                        &ct,
                        BTreeMap::new(),
                        req.body.clone(),
                        ts_ms,
                    ) {
                        Ok(meta) => HttpResponse {
                            status: 200,
                            content_type: String::from("text/plain"),
                            headers: vec![(String::from("ETag"), meta.etag)],
                            body: Vec::new(),
                        },
                        Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                    }
                }
                "GET" => {
                    let range = req.headers.get("range").map(|s| s.as_str());
                    match engine.s3.storage.get_object(bucket, key, range) {
                        Ok(slice) => {
                            let mut hdrs = vec![(String::from("ETag"), slice.meta.etag)];
                            let status = if let Some((s, e, tot)) = slice.content_range {
                                hdrs.push((
                                    String::from("Content-Range"),
                                    format!("bytes {s}-{e}/{tot}"),
                                ));
                                206
                            } else {
                                200
                            };
                            HttpResponse {
                                status,
                                content_type: slice.meta.content_type,
                                headers: hdrs,
                                body: slice.data,
                            }
                        }
                        Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                    }
                }
                "HEAD" => match engine.s3.storage.head_object(bucket, key) {
                    Ok(meta) => HttpResponse {
                        status: 200,
                        content_type: meta.content_type,
                        headers: vec![
                            (String::from("ETag"), meta.etag),
                            (String::from("Content-Length"), meta.size.to_string()),
                        ],
                        body: Vec::new(),
                    },
                    Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                },
                "DELETE" => match engine.s3.storage.delete_object(bucket, key) {
                    Ok(()) => HttpResponse {
                        status: 204,
                        content_type: String::from("text/plain"),
                        headers: Vec::new(),
                        body: Vec::new(),
                    },
                    Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                },
                _ => HttpResponse::json(405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        } else if !rest.is_empty() {
            let bucket = rest;
            return match m.as_str() {
                "PUT" => match engine.s3.storage.create_bucket(bucket, ts_ms) {
                    Ok(()) => HttpResponse {
                        status: 200,
                        content_type: String::from("text/plain"),
                        headers: Vec::new(),
                        body: Vec::new(),
                    },
                    Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                },
                "DELETE" => match engine.s3.storage.delete_bucket(bucket) {
                    Ok(()) => HttpResponse {
                        status: 204,
                        content_type: String::from("text/plain"),
                        headers: Vec::new(),
                        body: Vec::new(),
                    },
                    Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                },
                "GET" => {
                    let prefix = query_get(&req.query, "prefix").unwrap_or("").to_string();
                    let delimiter = query_get(&req.query, "delimiter").map(String::from);
                    let continuation_token =
                        query_get(&req.query, "continuation-token").map(String::from);
                    let max_keys = query_get(&req.query, "max-keys")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1000);
                    match engine.s3.storage.list_objects_v2(&ListObjectsV2Request {
                        bucket: String::from(bucket),
                        prefix,
                        delimiter,
                        continuation_token,
                        max_keys,
                    }) {
                        Ok(res) => HttpResponse::xml(200, list_objects_v2_xml(&res)),
                        Err(e) => HttpResponse::xml(e.http_status(), e.to_xml(p)),
                    }
                }
                _ => HttpResponse::json(405, String::from("{\"error\":\"method_not_allowed\"}")),
            };
        }
    }

    HttpResponse::json(404, String::from("{\"error\":\"not_found\"}"))
}

fn query_get<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn read_http_request_checked(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpResponse> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(HttpResponse::json(431, String::from("{\"error\":\"headers too large\"}")));
            }
            break pos + 4;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(HttpResponse::json(431, String::from("{\"error\":\"headers too large\"}")));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Err(HttpResponse::json(400, String::from("{\"error\":\"incomplete headers\"}")))
                };
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Err(HttpResponse::json(400, String::from("{\"error\":\"read error\"}")))
                };
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };

    let head_str = std::str::from_utf8(&buf[..header_end - 4])
        .map_err(|_| HttpResponse::json(400, String::from("{\"error\":\"non-UTF8 headers\"}")))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| HttpResponse::json(400, String::from("{\"error\":\"missing request line\"}")))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpResponse::json(400, String::from("{\"error\":\"missing method\"}")))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpResponse::json(400, String::from("{\"error\":\"missing target\"}")))?;
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = BTreeMap::new();
    let mut content_len: Option<usize> = None;
    for (idx, line) in lines.enumerate() {
        if idx >= MAX_HTTP_HEADER_LINES {
            return Err(HttpResponse::json(431, String::from("{\"error\":\"too many headers\"}")));
        }
        let (k, v) = line
            .split_once(':')
            .ok_or_else(|| HttpResponse::json(400, String::from("{\"error\":\"malformed header\"}")))?;
        let kl = k.trim().to_ascii_lowercase();
        let val = v.trim();
        if kl.is_empty() || kl.contains(' ') {
            return Err(HttpResponse::json(400, String::from("{\"error\":\"invalid header name\"}")));
        }
        if kl == "transfer-encoding" {
            return Err(HttpResponse::json(501, String::from("{\"error\":\"Transfer-Encoding not supported\"}")));
        }
        if kl == "content-length" {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpResponse::json(400, String::from("{\"error\":\"invalid Content-Length\"}")));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| HttpResponse::json(413, String::from("{\"error\":\"Content-Length overflow\"}")))?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpResponse::json(400, String::from("{\"error\":\"conflicting Content-Length\"}")));
                }
            }
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(HttpResponse::json(413, String::from("{\"error\":\"Payload Too Large\"}")));
            }
            content_len = Some(parsed);
        }
        headers.insert(kl, val.to_string());
    }

    let target_len = content_len.unwrap_or(0);
    let mut body = Vec::with_capacity(target_len.min(64 * 1024));
    let tail = &buf[header_end..];
    if tail.len() >= target_len {
        body.extend_from_slice(&tail[..target_len]);
    } else {
        body.extend_from_slice(tail);
        while body.len() < target_len {
            let need = (target_len - body.len()).min(tmp.len());
            match stream.read(&mut tmp[..need]) {
                Ok(0) => return Err(HttpResponse::json(400, String::from("{\"error\":\"truncated body\"}"))),
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(HttpResponse::json(400, String::from("{\"error\":\"body read error\"}"))),
                Ok(n) => body.extend_from_slice(&tmp[..n]),
            }
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    }))
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        resp.status,
        status_reason(resp.status),
        resp.content_type,
        resp.body.len()
    );
    for (k, v) in &resp.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&resp.body);
}

fn handle_smb_stream(mut stream: TcpStream, engine: Arc<Mutex<VaultEngine<DiskObjectStorage>>>) {
    let mut len_hdr = [0u8; 4];
    while stream.read_exact(&mut len_hdr).is_ok() {
        let len = ((len_hdr[1] as usize) << 16)
            | ((len_hdr[2] as usize) << 8)
            | (len_hdr[3] as usize);
        if len > 4 * 1024 * 1024 {
            break;
        }
        let mut pkt = vec![0u8; 4 + len];
        pkt[..4].copy_from_slice(&len_hdr);
        if stream.read_exact(&mut pkt[4..]).is_err() {
            break;
        }
        let Some(frame) = decode_netbios_frame(&pkt) else {
            break;
        };
        let reply = {
            let mut guard = engine.lock().unwrap();
            let VaultEngine {
                ref mut smb3,
                ref mut s3,
                ..
            } = *guard;
            smb3.handle_frame(&frame, &mut s3.storage, now_ms())
        };
        if stream.write_all(&encode_netbios_frame(&reply)).is_err() {
            break;
        }
    }
}

fn init_engine(data_dir: PathBuf, access_key: &str, secret_key: &str) -> VaultEngine<DiskObjectStorage> {
    let storage = DiskObjectStorage::open(&data_dir).expect("failed to initialize DiskObjectStorage");
    let mut engine = VaultEngine::new(
        storage,
        vec![SigV4Credentials::new(access_key, secret_key, "us-east-1")],
        SmartThresholds::default(),
        RetentionPolicy::default(),
    );
    // Ensure default Zima NAS buckets and DAV roots exist.
    let ts = now_ms();
    for b in ["cloud", "photos", "media"] {
        if !engine.s3.storage.bucket_exists(b) {
            let _ = engine.s3.storage.create_bucket(b, ts);
        }
    }
    engine
        .dav
        .register_collection("/dav/files/", CollectionKind::Files, "Vault Files", None);
    engine
        .dav
        .register_collection("/caldav/personal/", CollectionKind::Calendar, "Personal Calendar", None);
    engine
        .dav
        .register_collection("/carddav/contacts/", CollectionKind::AddressBook, "Contacts", None);
    engine
}

fn main() {
    let mut bind_addr = std::env::var("SEX_VAULT_BIND").unwrap_or_else(|_| String::from("127.0.0.1:8084"));
    let mut data_dir = PathBuf::from(
        std::env::var("SEX_VAULT_DATA_DIR").unwrap_or_else(|_| String::from("./sex-vault-data")),
    );
    let mut access_key = String::from("sexvault");
    let mut secret_key = String::from("sexvault-secret");
    let mut auth_configured = false;
    if let Ok(v) = std::env::var("SEX_VAULT_S3_ACCESS_KEY") {
        if !v.is_empty() {
            access_key = v;
            auth_configured = true;
        }
    }
    if let Ok(v) = std::env::var("SEX_VAULT_S3_SECRET_KEY") {
        if !v.is_empty() {
            secret_key = v;
            auth_configured = true;
        }
    }
    let mut auth_token: Option<String> = std::env::var("SEX_VAULT_AUTH_TOKEN")
        .ok()
        .filter(|s| !s.is_empty());
    if auth_token.is_some() {
        auth_configured = true;
    }
    let mut smb_bind: Option<String> = std::env::var("SEX_VAULT_SMB_BIND").ok();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                if let Some(v) = args.next() {
                    bind_addr = v;
                }
            }
            "--data-dir" => {
                if let Some(v) = args.next() {
                    data_dir = PathBuf::from(v);
                }
            }
            "--s3-access-key" => {
                if let Some(v) = args.next() {
                    access_key = v;
                    auth_configured = true;
                }
            }
            "--s3-secret-key" => {
                if let Some(v) = args.next() {
                    secret_key = v;
                    auth_configured = true;
                }
            }
            "--auth-token" => {
                if let Some(v) = args.next() {
                    if !v.is_empty() {
                        auth_token = Some(v);
                        auth_configured = true;
                    }
                }
            }
            "--smb-bind" => {
                smb_bind = args.next();
            }
            _ => {}
        }
    }

    let auth_policy = Arc::new(AuthPolicy {
        require_auth: auth_configured || !is_loopback_bind(&bind_addr),
        bearer_token: auth_token,
    });

    let engine = Arc::new(Mutex::new(init_engine(
        data_dir.clone(),
        &access_key,
        &secret_key,
    )));

    if let Some(smb_addr) = smb_bind {
        let smb_engine = Arc::clone(&engine);
        std::thread::spawn(move || {
            if let Ok(listener) = TcpListener::bind(&smb_addr) {
                eprintln!("[sex-vault] SMB3 LAN listener bound on {smb_addr}");
                for stream in listener.incoming().flatten() {
                    let eng = Arc::clone(&smb_engine);
                    std::thread::spawn(move || handle_smb_stream(stream, eng));
                }
            }
        });
    }

    let listener = TcpListener::bind(&bind_addr).expect("failed to bind sex-vault HTTP listener");
    eprintln!(
        "[sex-vault] listening on http://{bind_addr} (data-dir: {})",
        data_dir.display()
    );

    for stream in listener.incoming().flatten() {
        let eng = Arc::clone(&engine);
        let pol = Arc::clone(&auth_policy);
        std::thread::spawn(move || {
            let mut s = stream;
            match read_http_request_checked(&mut s) {
                Ok(Some(req)) => {
                    let resp = {
                        let mut guard = eng.lock().unwrap();
                        dispatch_http_with_auth(&mut guard, &req, now_ms(), &pol)
                    };
                    write_http_response(&mut s, &resp);
                }
                Ok(None) => {}
                Err(err_resp) => {
                    write_http_response(&mut s, &err_resp);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_req(method: &str, path: &str, query: &str, body: &[u8]) -> HttpRequest {
        HttpRequest {
            method: String::from(method),
            path: String::from(path),
            query: String::from(query),
            headers: BTreeMap::new(),
            body: body.to_vec(),
        }
    }

    #[test]
    fn daemon_http_router_serves_webui_quil_files_gaze_dav_s3_and_health() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sex-vault-daemon-{nanos}"));
        let mut engine = init_engine(dir.clone(), "AKIA1", "SECRET1");

        // 1. WebUI
        let r = dispatch_http(&mut engine, &mk_req("GET", "/", "", b""), 1_000);
        assert_eq!(r.status, 200);
        assert!(String::from_utf8_lossy(&r.body).contains("SexOS Vault"));

        // 2. Quil Cloud create + CRDT op + SEXFS2 snapshot
        let r = dispatch_http(
            &mut engine,
            &mk_req("POST", "/api/quil/docs", "", br#"{"title":"Spec","content":"V1"}"#),
            1_100,
        );
        assert_eq!(r.status, 201);
        let r = dispatch_http(
            &mut engine,
            &mk_req("POST", "/api/quil/docs/doc-1/snapshot", "", br#"{"saved_by":"alice"}"#),
            1_200,
        );
        assert_eq!(r.status, 201);
        assert_eq!(engine.snapshots.snapshots().len(), 1);

        // 3. Files upload + S3 GET
        let r = dispatch_http(
            &mut engine,
            &mk_req("PUT", "/api/files/cloud/readme.md", "", b"# Hello Vault"),
            1_300,
        );
        assert_eq!(r.status, 201);
        let r = dispatch_http(&mut engine, &mk_req("GET", "/s3/cloud/readme.md", "", b""), 1_400);
        assert_eq!(r.status, 200);
        assert_eq!(r.body, b"# Hello Vault");

        // 4. Gaze asset ingest + timeline
        let r = dispatch_http(
            &mut engine,
            &mk_req("POST", "/api/assets", "", br#"{"filename":"beach.jpg","width":4000,"height":3000}"#),
            1_500,
        );
        assert_eq!(r.status, 201);
        let r = dispatch_http(&mut engine, &mk_req("GET", "/api/assets", "", b""), 1_600);
        assert_eq!(r.status, 200);
        assert!(String::from_utf8_lossy(&r.body).contains("beach.jpg"));

        // 5. WebDAV OPTIONS
        let r = dispatch_http(&mut engine, &mk_req("OPTIONS", "/dav/files/", "", b""), 1_700);
        assert_eq!(r.status, 200);

        // 6. Storage Health JSON
        let r = dispatch_http(&mut engine, &mk_req("GET", "/api/health/storage", "", b""), 1_800);
        assert_eq!(r.status, 200);
        let health = String::from_utf8_lossy(&r.body);
        assert!(health.contains("\"quil_docs\":1"));
        assert!(health.contains("\"snapshots\":1"));

        // 7. When AuthPolicy requires auth, unauthenticated S3/Files/Quil/Gaze/DAV fail closed (403/401)
        let pol = AuthPolicy {
            require_auth: true,
            bearer_token: Some(String::from("vault-tok-1")),
        };
        assert_eq!(
            dispatch_http_with_auth(&mut engine, &mk_req("PUT", "/s3/cloud/unauth.txt", "", b"X"), 1_900, &pol).status,
            403
        );
        assert_eq!(
            dispatch_http_with_auth(&mut engine, &mk_req("GET", "/api/files", "", b""), 1_900, &pol).status,
            401
        );
        assert_eq!(
            dispatch_http_with_auth(&mut engine, &mk_req("OPTIONS", "/dav/files/", "", b""), 1_900, &pol).status,
            401
        );
        let mut authed = mk_req("GET", "/api/files", "", b"");
        authed.headers.insert(String::from("authorization"), String::from("Bearer vault-tok-1"));
        assert_eq!(dispatch_http_with_auth(&mut engine, &authed, 1_900, &pol).status, 200);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
