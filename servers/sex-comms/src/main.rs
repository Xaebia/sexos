// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-comms` daemon binary.
//!
//! Serves:
//! - Matrix Client-Server v1.11 & Federation HTTP API (`/_matrix/...`, `/.well-known/matrix/...`)
//! - Multipass Shibari SSO (`/_sex/multipass/v1/...`)
//! - E2EE WebRTC SFU signaling & 1-click Guest Pass (`/_sex/rtc/v1/...`, `/join/<token>`)
//! - Zero-CDN Multipass Comms & Video Chat WebUI (`/`)
//! - Atomic disk persistence (`SEX_COMMS_DATA_DIR/state.json`)

#![forbid(unsafe_code)]

#[cfg(target_os = "hermit")]
use sex_std as _;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADER_LINES: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;

use sex_comms::matrix::MatrixConfig;
use sex_comms::rtc_sfu::SfuConfig;
use sex_comms::storage::{CommsStorage, MemoryCommsStorage, PersistenceBackend, StorageError};
use sex_comms::{CommsEngine, HttpRequest, HttpResponse};

struct FilePersistence {
    state_path: PathBuf,
}

impl FilePersistence {
    fn new(data_dir: &Path) -> Self {
        Self {
            state_path: data_dir.join("state.json"),
        }
    }
}

impl PersistenceBackend for FilePersistence {
    fn save_snapshot(&self, snapshot_bytes: &[u8]) -> Result<(), StorageError> {
        if let Some(parent) = self.state_path.parent() {
            fs::create_dir_all(parent).map_err(|e| StorageError::Io(e.to_string()))?;
        }
        let tmp = self.state_path.with_extension("json.tmp");
        fs::write(&tmp, snapshot_bytes).map_err(|e| StorageError::Io(e.to_string()))?;
        fs::rename(&tmp, &self.state_path).map_err(|e| StorageError::Io(e.to_string()))?;
        Ok(())
    }

    fn load_snapshot(&self) -> Result<Option<Vec<u8>>, StorageError> {
        if !self.state_path.exists() {
            return Ok(None);
        }
        fs::read(&self.state_path)
            .map(Some)
            .map_err(|e| StorageError::Io(e.to_string()))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn main() {
    let bind_addr = env::var("SEX_COMMS_BIND").unwrap_or_else(|_| "127.0.0.1:8008".to_string());
    let server_name =
        env::var("SEX_COMMS_SERVER_NAME").unwrap_or_else(|_| "comms.sexos.local".to_string());
    let public_url = env::var("SEX_COMMS_PUBLIC_URL")
        .unwrap_or_else(|_| format!("http://{bind_addr}"));
    let data_dir = PathBuf::from(
        env::var("SEX_COMMS_DATA_DIR").unwrap_or_else(|_| "./sex-comms-data".to_string()),
    );
    let edge_turn_host =
        env::var("SEX_COMMS_TURN_HOST").unwrap_or_else(|_| "edge.sexos.local".to_string());
    let turn_secret = env::var("SEX_COMMS_TURN_SECRET")
        .unwrap_or_else(|_| "sex-edge-turn-dev-secret-rotate-me".to_string());

    let persistence = Arc::new(FilePersistence::new(&data_dir));
    let mut storage = MemoryCommsStorage::new();
    match persistence.load_snapshot() {
        Ok(Some(bytes)) => {
            if let Err(e) = storage.import_snapshot_bytes(&bytes) {
                eprintln!("[sex-comms] warning: failed to import persisted state: {e}");
            } else {
                eprintln!(
                    "[sex-comms] loaded persisted state from {}",
                    persistence.state_path.display()
                );
            }
        }
        Ok(None) => {}
        Err(e) => eprintln!("[sex-comms] warning: could not read state file: {e}"),
    }

    let matrix_cfg = MatrixConfig {
        server_name: server_name.clone(),
        public_base_url: public_url.clone(),
        ..MatrixConfig::default()
    };
    let sfu_cfg = SfuConfig {
        public_base_url: public_url.clone(),
        edge_turn_host,
        turn_shared_secret: turn_secret,
        ..SfuConfig::default()
    };

    let engine = Arc::new(Mutex::new(CommsEngine::with_storage(
        matrix_cfg, sfu_cfg, storage,
    )));

    let listener = TcpListener::bind(&bind_addr).unwrap_or_else(|e| {
        eprintln!("[sex-comms] failed to bind {bind_addr}: {e}");
        std::process::exit(1);
    });

    let multipass_secret = env::var("SEX_COMMS_MULTIPASS_SECRET")
        .ok()
        .filter(|s| !s.is_empty());
    let require_sso_auth = multipass_secret.is_some() || !is_loopback_bind(&bind_addr);
    let sso_secret = Arc::new(multipass_secret);

    eprintln!(
        "[sex-comms] Engine 7 listening on http://{bind_addr} (server_name={server_name}, data_dir={})",
        data_dir.display()
    );

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let engine = Arc::clone(&engine);
                let persistence = Arc::clone(&persistence);
                let secret = Arc::clone(&sso_secret);
                thread::spawn(move || {
                    handle_connection(stream, engine, persistence, require_sso_auth, secret.as_deref());
                });
            }
            Err(e) => eprintln!("[sex-comms] accept error: {e}"),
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

fn json_raw(status: u16, body: &str) -> HttpResponse {
    HttpResponse {
        status,
        content_type: "application/json; charset=utf-8",
        body: body.as_bytes().to_vec(),
    }
}

fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<CommsEngine<MemoryCommsStorage>>>,
    persistence: Arc<FilePersistence>,
    require_sso_auth: bool,
    sso_secret: Option<&str>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let req = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(err_resp) => {
            let _ = write_http_response(&mut stream, &err_resp);
            return;
        }
    };

    if req.method == "OPTIONS" {
        let resp = HttpResponse {
            status: 204,
            content_type: "text/plain",
            body: Vec::new(),
        };
        let _ = write_http_response(&mut stream, &resp);
        return;
    }

    if require_sso_auth && req.method == "POST" && req.path == "/_sex/multipass/v1/sso-token" {
        let presented = req
            .headers
            .get("authorization")
            .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
            .map(str::trim);
        let authorized = match (sso_secret, presented) {
            (Some(exp), Some(act)) if !exp.is_empty() => constant_time_eq(exp.as_bytes(), act.as_bytes()),
            _ => false,
        };
        if !authorized {
            let resp = json_raw(401, r#"{"errcode":"M_UNAUTHORIZED","error":"Multipass admin token required"}"#);
            let _ = write_http_response(&mut stream, &resp);
            return;
        }
    }

    let is_mutating = matches!(req.method.as_str(), "POST" | "PUT" | "DELETE" | "PATCH");
    let (resp, snapshot_bytes) = {
        let mut guard = match engine.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let r = guard.handle_http(&req, now_ms());
        let snap = if is_mutating && r.status < 400 {
            guard.matrix.storage.export_snapshot_bytes().ok()
        } else {
            None
        };
        (r, snap)
    };

    if let Some(bytes) = snapshot_bytes {
        if let Err(e) = persistence.save_snapshot(&bytes) {
            eprintln!("[sex-comms] failed to persist snapshot: {e}");
        }
    }

    let _ = write_http_response(&mut stream, &resp);
}

fn parse_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpResponse> {
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(json_raw(431, r#"{"error":"headers too large"}"#));
            }
            break pos + 4;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(json_raw(431, r#"{"error":"headers too large"}"#));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Err(json_raw(400, r#"{"error":"incomplete headers"}"#))
                };
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Err(json_raw(400, r#"{"error":"read error"}"#))
                };
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };

    let head_str = std::str::from_utf8(&buf[..header_end - 4])
        .map_err(|_| json_raw(400, r#"{"error":"non-UTF8 headers"}"#))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| json_raw(400, r#"{"error":"missing request line"}"#))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| json_raw(400, r#"{"error":"missing method"}"#))?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| json_raw(400, r#"{"error":"missing target"}"#))?;
    let (path, query_str) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q)),
        None => (target.to_string(), None),
    };

    let mut query = BTreeMap::new();
    if let Some(qs) = query_str {
        for pair in qs.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(k.to_string(), v.to_string());
            } else if !pair.is_empty() {
                query.insert(pair.to_string(), String::new());
            }
        }
    }

    let mut headers = BTreeMap::new();
    let mut content_length: Option<usize> = None;
    for (idx, line) in lines.enumerate() {
        if idx >= MAX_HTTP_HEADER_LINES {
            return Err(json_raw(431, r#"{"error":"too many headers"}"#));
        }
        let (k, v) = line
            .split_once(':')
            .ok_or_else(|| json_raw(400, r#"{"error":"malformed header"}"#))?;
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        if key.is_empty() || key.contains(' ') {
            return Err(json_raw(400, r#"{"error":"invalid header name"}"#));
        }
        if key == "transfer-encoding" {
            return Err(json_raw(501, r#"{"error":"Transfer-Encoding not supported"}"#));
        }
        if key == "content-length" {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(json_raw(400, r#"{"error":"invalid Content-Length"}"#));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| json_raw(413, r#"{"error":"Content-Length overflow"}"#))?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(json_raw(400, r#"{"error":"conflicting Content-Length"}"#));
                }
            }
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(json_raw(413, r#"{"error":"Payload Too Large"}"#));
            }
            content_length = Some(parsed);
        }
        headers.insert(key, val.to_string());
    }

    let target_len = content_length.unwrap_or(0);
    let mut body = Vec::with_capacity(target_len.min(64 * 1024));
    let tail = &buf[header_end..];
    if tail.len() >= target_len {
        body.extend_from_slice(&tail[..target_len]);
    } else {
        body.extend_from_slice(tail);
        while body.len() < target_len {
            let need = (target_len - body.len()).min(tmp.len());
            match stream.read(&mut tmp[..need]) {
                Ok(0) => return Err(json_raw(400, r#"{"error":"truncated body"}"#)),
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(json_raw(400, r#"{"error":"body read error"}"#)),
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

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) -> std::io::Result<()> {
    let reason = match resp.status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        _ => "OK",
    };
    let header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
         Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        resp.status,
        reason,
        resp.content_type,
        resp.body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&resp.body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_raw_comms(
        engine: &Arc<Mutex<CommsEngine<MemoryCommsStorage>>>,
        persistence: &Arc<FilePersistence>,
        require_auth: bool,
        secret: Option<&str>,
        raw_req: &[u8],
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (srv, _) = listener.accept().unwrap();
        client.write_all(raw_req).unwrap();
        let _ = client.shutdown(std::net::Shutdown::Write);
        handle_connection(
            srv,
            Arc::clone(engine),
            Arc::clone(persistence),
            require_auth,
            secret,
        );
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn tier5_sso_token_enforces_bearer_auth_and_strict_framing() {
        let dir = env::temp_dir().join(format!("sex-comms-t5-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let engine = Arc::new(Mutex::new(CommsEngine::with_storage(
            MatrixConfig::default(),
            SfuConfig::default(),
            MemoryCommsStorage::default(),
        )));
        let persistence = Arc::new(FilePersistence::new(&dir));

        let unauth = send_raw_comms(
            &engine,
            &persistence,
            true,
            Some("comms-admin-tok"),
            b"POST /_sex/multipass/v1/sso-token HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "got: {unauth}");

        let authed = send_raw_comms(
            &engine,
            &persistence,
            true,
            Some("comms-admin-tok"),
            b"POST /_sex/multipass/v1/sso-token HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer comms-admin-tok\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(!authed.starts_with("HTTP/1.1 401"), "unexpected 401: {authed}");

        let bad_cl = send_raw_comms(
            &engine,
            &persistence,
            false,
            None,
            b"POST /_matrix/client/v3/login HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello",
        );
        assert!(bad_cl.starts_with("HTTP/1.1 400 Bad Request"), "got: {bad_cl}");

        let bad_te = send_raw_comms(
            &engine,
            &persistence,
            false,
            None,
            b"POST /_matrix/client/v3/login HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        );
        assert!(bad_te.starts_with("HTTP/1.1 501 Not Implemented"), "got: {bad_te}");

        let _ = fs::remove_dir_all(&dir);
    }
}
