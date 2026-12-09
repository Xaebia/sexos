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
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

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

    eprintln!(
        "[sex-comms] Engine 7 listening on http://{bind_addr} (server_name={server_name}, data_dir={})",
        data_dir.display()
    );

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let engine = Arc::clone(&engine);
                let persistence = Arc::clone(&persistence);
                thread::spawn(move || {
                    handle_connection(stream, engine, persistence);
                });
            }
            Err(e) => eprintln!("[sex-comms] accept error: {e}"),
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<CommsEngine<MemoryCommsStorage>>>,
    persistence: Arc<FilePersistence>,
) {
    let Some(req) = parse_http_request(&mut stream) else {
        return;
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

fn parse_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let parts: Vec<&str> = request_line.trim_end().split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let method = parts[0].to_ascii_uppercase();
    let target = parts[1];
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
    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0).min(8 * 1024 * 1024);
            }
            headers.insert(key, val);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return None;
    }

    Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) -> std::io::Result<()> {
    let reason = match resp.status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        500 => "Internal Server Error",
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
