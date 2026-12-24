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

use disk_storage::DiskObjectStorage;
use sex_vault::dav::{CollectionKind, DavCapability, DavMethod, DavRequest};
use sex_vault::s3::{
    list_buckets_xml, list_objects_v2_xml, ListObjectsV2Request, ObjectStorage, SigV4Credentials,
};
use sex_vault::smb3::{decode_netbios_frame, encode_netbios_frame, SmbFrame, SMB2_HEADER_LEN};
use sex_vault::storage_health::{RetentionPolicy, SmartThresholds};
use sex_vault::{webui, VaultEngine};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum 24-bit payload length representable in a NetBIOS Direct-TCP header.
const NETBIOS_MAX_FRAME_LEN: usize = 0x00FF_FFFF;
/// Length in bytes of an ephemeral CSPRNG-generated SMB3 Shibari secret.
const SMB_SECRET_LEN: usize = 32;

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
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        412 => "Precondition Failed",
        416 => "Range Not Satisfiable",
        _ => "Internal Server Error",
    }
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

fn read_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
    }

    let head_str = std::str::from_utf8(&buf[..header_end - 4]).ok()?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let raw_target = parts.next()?;
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
        .min(64 * 1024 * 1024);

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        let need = content_len - body.len();
        body.extend_from_slice(&tmp[..n.min(need)]);
    }

    Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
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

fn encode_netbios_frame_bounded(frame: &SmbFrame) -> Option<Vec<u8>> {
    let wire_len = SMB2_HEADER_LEN.checked_add(frame.payload.len())?;
    if wire_len > NETBIOS_MAX_FRAME_LEN {
        return None;
    }
    Some(encode_netbios_frame(frame))
}

fn lock_engine(
    engine: &Mutex<VaultEngine<DiskObjectStorage>>,
) -> Option<MutexGuard<'_, VaultEngine<DiskObjectStorage>>> {
    engine.lock().ok()
}

fn engine_unavailable_response() -> HttpResponse {
    HttpResponse::json(500, String::from("{\"error\":\"engine_unavailable\"}"))
}

fn dispatch_http_locked(
    engine: &Mutex<VaultEngine<DiskObjectStorage>>,
    req: &HttpRequest,
    ts_ms: u64,
) -> HttpResponse {
    let Some(mut guard) = lock_engine(engine) else {
        eprintln!("[sex-vault] engine mutex poisoned; returning 500");
        return engine_unavailable_response();
    };
    dispatch_http(&mut guard, req, ts_ms)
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
            let Some(mut guard) = lock_engine(&engine) else {
                eprintln!("[sex-vault] engine mutex poisoned; closing SMB3 connection");
                break;
            };
            let VaultEngine {
                ref mut smb3,
                ref mut s3,
                ..
            } = *guard;
            smb3.handle_frame(&frame, &mut s3.storage, now_ms())
        };
        let Some(encoded) = encode_netbios_frame_bounded(&reply) else {
            eprintln!(
                "[sex-vault] closing SMB3 connection: reply exceeds NetBIOS 24-bit limit ({} bytes)",
                SMB2_HEADER_LEN.saturating_add(reply.payload.len())
            );
            break;
        };
        if stream.write_all(&encoded).is_err() {
            break;
        }
    }
}

#[derive(PartialEq, Eq)]
enum ResolvedSmbSecret {
    Configured(Vec<u8>),
    Generated(Vec<u8>),
}

impl std::fmt::Debug for ResolvedSmbSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Configured(b) => write!(f, "Configured(<redacted:{} bytes>)", b.len()),
            Self::Generated(b) => write!(f, "Generated(<redacted:{} bytes>)", b.len()),
        }
    }
}

impl ResolvedSmbSecret {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Configured(b) | Self::Generated(b) => b,
        }
    }
}

fn generate_smb_secret() -> Result<[u8; SMB_SECRET_LEN], String> {
    let mut buf = [0u8; SMB_SECRET_LEN];
    let mut file = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("failed to open /dev/urandom for SMB3 secret: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("failed to read CSPRNG bytes for SMB3 secret: {e}"))?;
    Ok(buf)
}

fn resolve_smb_secret_with<F>(
    cli_secret: Option<Vec<u8>>,
    env_secret: Option<Vec<u8>>,
    generate: F,
) -> Result<ResolvedSmbSecret, String>
where
    F: FnOnce() -> Result<[u8; SMB_SECRET_LEN], String>,
{
    match cli_secret.or(env_secret) {
        Some(secret) => {
            if secret.is_empty() || std::str::from_utf8(&secret).is_ok_and(|s| s.trim().is_empty()) {
                return Err(String::from("SMB3 secret must not be empty"));
            }
            Ok(ResolvedSmbSecret::Configured(secret))
        }
        None => Ok(ResolvedSmbSecret::Generated(generate()?.to_vec())),
    }
}

fn read_env_smb_secret() -> Result<Option<Vec<u8>>, String> {
    match std::env::var_os("SEX_VAULT_SMB_SECRET") {
        None => Ok(None),
        Some(val) => val
            .into_string()
            .map(|s| Some(s.into_bytes()))
            .map_err(|_| String::from("SEX_VAULT_SMB_SECRET must be valid UTF-8")),
    }
}

fn init_engine(
    data_dir: PathBuf,
    access_key: &str,
    secret_key: &str,
    smb_secret: &[u8],
) -> Result<VaultEngine<DiskObjectStorage>, String> {
    let storage = DiskObjectStorage::open(&data_dir)
        .map_err(|e| format!("failed to initialize DiskObjectStorage: {e:?}"))?;
    let mut engine = VaultEngine::with_smb_secret(
        storage,
        vec![SigV4Credentials::new(access_key, secret_key, "us-east-1")],
        SmartThresholds::default(),
        RetentionPolicy::default(),
        smb_secret,
    )
    .map_err(|e| e.to_string())?;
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
    Ok(engine)
}

fn run() -> Result<(), String> {
    let mut bind_addr = std::env::var("SEX_VAULT_BIND").unwrap_or_else(|_| String::from("127.0.0.1:8080"));
    let mut data_dir = PathBuf::from(
        std::env::var("SEX_VAULT_DATA_DIR").unwrap_or_else(|_| String::from("./sex-vault-data")),
    );
    let mut access_key =
        std::env::var("SEX_VAULT_S3_ACCESS_KEY").unwrap_or_else(|_| String::from("sexvault"));
    let mut secret_key =
        std::env::var("SEX_VAULT_S3_SECRET_KEY").unwrap_or_else(|_| String::from("sexvault-secret"));
    let mut smb_bind: Option<String> = std::env::var("SEX_VAULT_SMB_BIND").ok();
    let mut cli_smb_secret: Option<Vec<u8>> = None;

    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let bytes = arg.as_encoded_bytes();
        if let Some(rest) = bytes.strip_prefix(b"--smb-secret=") {
            let s = std::str::from_utf8(rest)
                .map_err(|_| String::from("--smb-secret must be valid UTF-8"))?;
            cli_smb_secret = Some(s.as_bytes().to_vec());
            continue;
        }
        match bytes {
            b"--bind" => {
                if let Some(v) = args.next().and_then(|v| v.into_string().ok()) {
                    bind_addr = v;
                }
            }
            b"--data-dir" => {
                if let Some(v) = args.next() {
                    data_dir = PathBuf::from(v);
                }
            }
            b"--s3-access-key" => {
                if let Some(v) = args.next().and_then(|v| v.into_string().ok()) {
                    access_key = v;
                }
            }
            b"--s3-secret-key" => {
                if let Some(v) = args.next().and_then(|v| v.into_string().ok()) {
                    secret_key = v;
                }
            }
            b"--smb-bind" => {
                smb_bind = args.next().and_then(|v| v.into_string().ok());
            }
            b"--smb-secret" => {
                let v = args
                    .next()
                    .ok_or_else(|| String::from("--smb-secret requires a value"))?;
                let s = v
                    .into_string()
                    .map_err(|_| String::from("--smb-secret must be valid UTF-8"))?;
                cli_smb_secret = Some(s.into_bytes());
            }
            _ => {}
        }
    }

    let env_smb_secret = if cli_smb_secret.is_none() {
        read_env_smb_secret()?
    } else {
        None
    };

    let smb_secret = resolve_smb_secret_with(cli_smb_secret, env_smb_secret, generate_smb_secret)?;
    if matches!(smb_secret, ResolvedSmbSecret::Generated(_)) {
        eprintln!(
            "[sex-vault] WARNING: neither --smb-secret nor SEX_VAULT_SMB_SECRET was set; generated ephemeral 32-byte SMB3 secret for this process"
        );
    }

    let engine = Arc::new(Mutex::new(init_engine(
        data_dir.clone(),
        &access_key,
        &secret_key,
        smb_secret.as_bytes(),
    )?));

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

    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("failed to bind sex-vault HTTP listener on {bind_addr}: {e}"))?;
    eprintln!(
        "[sex-vault] listening on http://{bind_addr} (data-dir: {})",
        data_dir.display()
    );

    for stream in listener.incoming().flatten() {
        let eng = Arc::clone(&engine);
        std::thread::spawn(move || {
            let mut s = stream;
            if let Some(req) = read_http_request(&mut s) {
                let resp = dispatch_http_locked(&eng, &req, now_ms());
                write_http_response(&mut s, &resp);
            }
        });
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[sex-vault] error: {err}");
            ExitCode::FAILURE
        }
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

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        std::env::temp_dir().join(format!("sex-vault-daemon-{tag}-{nanos}"))
    }

    #[test]
    fn daemon_http_router_serves_webui_quil_files_gaze_dav_s3_and_health() {
        let dir = temp_dir("http");
        let mut engine = init_engine(dir.clone(), "AKIA1", "SECRET1", b"test-smb-secret-01")
            .expect("init engine");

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

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_smb_secret_rejects_public_default_token() {
        use sex_vault::smb3::{
            build_negotiate_req, build_session_setup_req, mint_shibari_token, NtStatus, SmbDialect,
            SMB2_FLAGS_SIGNED,
        };

        let dir = temp_dir("smb-secret");
        let configured = b"configured-vault-secret-9876543210";
        let mut engine =
            init_engine(dir.clone(), "AKIA1", "SECRET1", configured).expect("init engine");

        let neg = engine.smb3.handle_frame(
            &build_negotiate_req(1, &[SmbDialect::Smb311]),
            &mut engine.s3.storage,
            1_000,
        );
        assert_eq!(neg.header.status, NtStatus::Success as u32);

        let forged = mint_shibari_token(b"sex-vault-shibari-smb3-key", "admin");
        let denied = engine.smb3.handle_frame(
            &build_session_setup_req(2, &forged),
            &mut engine.s3.storage,
            1_001,
        );
        assert_eq!(denied.header.status, NtStatus::AccessDenied as u32);

        let valid = mint_shibari_token(configured, "alice");
        let ok = engine.smb3.handle_frame(
            &build_session_setup_req(3, &valid),
            &mut engine.s3.storage,
            1_002,
        );
        assert_eq!(ok.header.status, NtStatus::Success as u32);
        assert_ne!(ok.header.flags & SMB2_FLAGS_SIGNED, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_smb_secret_is_rejected() {
        let dir = temp_dir("empty-secret");
        assert!(init_engine(dir.clone(), "AKIA1", "SECRET1", b"").is_err());
        let _ = std::fs::remove_dir_all(&dir);

        assert!(resolve_smb_secret_with(Some(Vec::new()), None, || Ok([1u8; 32])).is_err());
        assert!(resolve_smb_secret_with(Some(b"   \t\n".to_vec()), None, || Ok([1u8; 32])).is_err());
        assert!(resolve_smb_secret_with(
            Some("\u{00a0}\u{3000}".as_bytes().to_vec()),
            None,
            || Ok([1u8; 32]),
        )
        .is_err());
        assert!(resolve_smb_secret_with(None, Some(Vec::new()), || Ok([1u8; 32])).is_err());
        assert!(resolve_smb_secret_with(
            None,
            Some("\u{00a0}\u{3000}".as_bytes().to_vec()),
            || Ok([1u8; 32]),
        )
        .is_err());
        assert!(
            resolve_smb_secret_with(Some(Vec::new()), Some(b"valid-env".to_vec()), || Ok([1u8; 32]))
                .is_err()
        );
        assert_eq!(
            resolve_smb_secret_with(
                Some(b"cli-secret".to_vec()),
                Some(Vec::new()),
                || Ok([1u8; 32])
            )
            .expect("CLI secret overrides empty env"),
            ResolvedSmbSecret::Configured(b"cli-secret".to_vec())
        );
    }

    #[test]
    fn resolve_smb_secret_fails_closed_when_csprng_errors() {
        let err = resolve_smb_secret_with(None, None, || Err(String::from("entropy unavailable")))
            .expect_err("must fail closed when CSPRNG fails");
        assert!(err.contains("entropy unavailable"));
    }

    #[test]
    fn resolved_smb_secret_debug_is_redacted() {
        let needle = "super-secret-value-99";
        let cfg_dbg = format!("{:?}", ResolvedSmbSecret::Configured(needle.as_bytes().to_vec()));
        let gen_dbg = format!("{:?}", ResolvedSmbSecret::Generated(needle.as_bytes().to_vec()));
        assert!(cfg_dbg.contains("redacted") && !cfg_dbg.contains(needle));
        assert!(gen_dbg.contains("redacted") && !gen_dbg.contains(needle));
    }

    #[test]
    fn csprng_fallback_generates_unique_32_byte_secrets() {
        let first = resolve_smb_secret_with(None, None, generate_smb_secret)
            .expect("first CSPRNG secret");
        let second = resolve_smb_secret_with(None, None, generate_smb_secret)
            .expect("second CSPRNG secret");

        let (ResolvedSmbSecret::Generated(a), ResolvedSmbSecret::Generated(b)) = (first, second)
        else {
            panic!("expected generated secrets");
        };
        assert_eq!(a.len(), SMB_SECRET_LEN);
        assert_eq!(b.len(), SMB_SECRET_LEN);
        assert_ne!(a, vec![0u8; SMB_SECRET_LEN]);
        assert_ne!(a.as_slice(), b"sex-vault-shibari-smb3-key");
        assert_ne!(a, b);
    }

    #[test]
    fn oversized_netbios_reply_rejected_without_panic() {
        use sex_vault::smb3::build_negotiate_req;
        use sex_vault::smb3::{Smb2Header, SmbCommand, SmbDialect};

        let small = build_negotiate_req(1, &[SmbDialect::Smb311]);
        let encoded = encode_netbios_frame_bounded(&small).expect("small frame fits");
        assert_eq!(encoded[0], 0x00);

        let exact_max = SmbFrame {
            header: Smb2Header::new_request(SmbCommand::Echo, 2, 0, 0),
            payload: vec![0u8; NETBIOS_MAX_FRAME_LEN - SMB2_HEADER_LEN],
        };
        let encoded_max = encode_netbios_frame_bounded(&exact_max).expect("exact limit fits");
        assert_eq!(&encoded_max[0..4], &[0x00, 0xFF, 0xFF, 0xFF]);

        let oversized = SmbFrame {
            header: Smb2Header::new_request(SmbCommand::Echo, 3, 0, 0),
            payload: vec![0u8; NETBIOS_MAX_FRAME_LEN - SMB2_HEADER_LEN + 1],
        };
        assert!(encode_netbios_frame_bounded(&oversized).is_none());
    }

    #[test]
    fn poisoned_mutex_returns_500_and_closes_smb_without_panic() {
        use sex_vault::smb3::{build_negotiate_req, SmbDialect};

        let dir = temp_dir("poison");
        let engine = Arc::new(Mutex::new(
            init_engine(dir.clone(), "AKIA1", "SECRET1", b"poison-test-secret")
                .expect("init engine"),
        ));

        let poison_eng = Arc::clone(&engine);
        let _ = std::thread::spawn(move || {
            let _guard = poison_eng.lock().expect("lock before intentional panic");
            panic!("intentional test poison");
        })
        .join();
        assert!(engine.is_poisoned());

        let resp = dispatch_http_locked(&engine, &mk_req("GET", "/api/telemetry", "", b""), 2_000);
        assert_eq!(resp.status, 500);
        assert!(String::from_utf8_lossy(&resp.body).contains("engine_unavailable"));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let smb_eng = Arc::clone(&engine);
        let server_thread = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            handle_smb_stream(stream, smb_eng);
        });

        let mut client = TcpStream::connect(addr).expect("connect loopback");
        let neg_wire = encode_netbios_frame(&build_negotiate_req(1, &[SmbDialect::Smb311]));
        client.write_all(&neg_wire).expect("write negotiate");
        let mut reply_buf = Vec::new();
        let n = client.read_to_end(&mut reply_buf).expect("read EOF");
        assert_eq!(n, 0);
        server_thread.join().expect("smb handler exited cleanly");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
