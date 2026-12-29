// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-comms` daemon binary.
//!
//! Serves:
//! - Matrix Client-Server v1.11 & Federation HTTP API (`/_matrix/...`, `/.well-known/matrix/...`)
//! - Multipass Shibari SSO (`/_sex/multipass/v1/...`)
//! - E2EE WebRTC SFU signaling & 1-click Guest Pass (`/_sex/rtc/v1/...`, `/join/<token>`)
//! - Zero-CDN Multipass Comms & Video Chat WebUI (`/`)
//! - Atomic, generation-ordered disk persistence (`SEX_COMMS_DATA_DIR/state.json`, mode `0600`)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

#[cfg(all(unix, target_vendor = "apple"))]
const OPEN_NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
#[cfg(all(unix, target_os = "linux", target_arch = "x86_64"))]
const OPEN_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
#[cfg(all(unix, target_os = "linux", target_arch = "aarch64"))]
const OPEN_NOFOLLOW_NONBLOCK: i32 = 0x8000 | 0x0800;
#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))
))]
const OPEN_NOFOLLOW_NONBLOCK: i32 = 0;

use sex_comms::matrix::MatrixConfig;
use sex_comms::rtc_sfu::SfuConfig;
use sex_comms::storage::{CommsStorage, MemoryCommsStorage, PersistenceBackend, StorageError};
use sex_comms::{CommsEngine, HttpRequest, HttpResponse};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_COUNT: usize = 64;
const MAX_TOTAL_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_QUERY_PARAMS: usize = 64;
const MAX_SNAPSHOT_BYTES: u64 = 128 * 1024 * 1024;
const BODY_READ_CHUNK_BYTES: usize = 64 * 1024;
const TEMP_FILE_RETRIES: u32 = 128;

const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const REJECT_WRITE_TIMEOUT: Duration = Duration::from_millis(500);

const SECRET_RANDOM_BYTES: usize = 32;
const KNOWN_WEAK_SECRETS: &[&str] = &[
    "sex-edge-turn-dev-secret-rotate-me",
    "sex-comms-guest-pass-secret-rotate-me",
];

#[derive(Clone)]
struct ServerConfig {
    cors_origin: Option<String>,
    header_timeout: Duration,
    body_timeout: Duration,
    write_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            cors_origin: None,
            header_timeout: HEADER_READ_TIMEOUT,
            body_timeout: BODY_READ_TIMEOUT,
            write_timeout: WRITE_TIMEOUT,
        }
    }
}

#[derive(PartialEq, Eq)]
enum ResolvedSecret {
    Configured(String),
    Ephemeral(String),
}

impl fmt::Debug for ResolvedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configured(s) => write!(f, "Configured(<redacted:{} bytes>)", s.len()),
            Self::Ephemeral(s) => write!(f, "Ephemeral(<redacted:{} bytes>)", s.len()),
        }
    }
}

impl ResolvedSecret {
    fn as_str(&self) -> &str {
        match self {
            Self::Configured(s) | Self::Ephemeral(s) => s.as_str(),
        }
    }

    fn is_ephemeral(&self) -> bool {
        matches!(self, Self::Ephemeral(_))
    }
}

fn generate_hex_secret() -> Result<String, String> {
    let mut buf = [0u8; SECRET_RANDOM_BYTES];
    let mut file = File::open("/dev/urandom")
        .map_err(|e| format!("failed to open /dev/urandom for ephemeral secret: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("failed to read CSPRNG bytes for ephemeral secret: {e}"))?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(SECRET_RANDOM_BYTES * 2);
    for byte in buf {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(out)
}

fn resolve_secret<F>(
    env_name: &str,
    env_val: Option<OsString>,
    known_weak: &[&str],
    generate: F,
) -> Result<ResolvedSecret, String>
where
    F: FnOnce() -> Result<String, String>,
{
    match env_val {
        None => Ok(ResolvedSecret::Ephemeral(generate()?)),
        Some(raw) => {
            let value = raw
                .into_string()
                .map_err(|_| format!("{env_name} must be valid UTF-8"))?;
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err(format!("{env_name} must not be empty"));
            }
            if known_weak
                .iter()
                .any(|weak| trimmed.eq_ignore_ascii_case(weak))
            {
                return Err(format!(
                    "{env_name} must not use a known hardcoded default secret"
                ));
            }
            Ok(ResolvedSecret::Configured(value))
        }
    }
}

fn validate_cors_origin(raw: &str) -> Result<String, String> {
    let origin = raw.trim();
    if origin.is_empty() {
        return Err("SEX_COMMS_CORS_ORIGIN must not be empty".to_string());
    }
    if origin == "*" {
        return Err("SEX_COMMS_CORS_ORIGIN must not be wildcard '*'".to_string());
    }
    if !origin.is_ascii()
        || has_header_forbidden_bytes(origin.as_bytes())
        || origin
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'*' | b'@' | b'\\'))
    {
        return Err("SEX_COMMS_CORS_ORIGIN contains forbidden characters".to_string());
    }
    let rest = origin
        .strip_prefix("https://")
        .or_else(|| origin.strip_prefix("http://"))
        .ok_or_else(|| "SEX_COMMS_CORS_ORIGIN must start with http:// or https://".to_string())?;
    if rest.is_empty() || rest.contains('/') || rest.contains('?') || rest.contains('#') {
        return Err("SEX_COMMS_CORS_ORIGIN must be an origin (scheme://host[:port])".to_string());
    }
    let (host, port_opt) = if let Some(after_open) = rest.strip_prefix('[') {
        let Some((v6, tail)) = after_open.split_once(']') else {
            return Err("SEX_COMMS_CORS_ORIGIN has unclosed IPv6 literal".to_string());
        };
        if v6.is_empty()
            || !v6
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return Err("SEX_COMMS_CORS_ORIGIN has invalid IPv6 host".to_string());
        }
        let port = if tail.is_empty() {
            None
        } else if let Some(p) = tail.strip_prefix(':') {
            Some(p)
        } else {
            return Err("SEX_COMMS_CORS_ORIGIN has invalid suffix after IPv6 host".to_string());
        };
        (v6, port)
    } else if let Some((h, p)) = rest.split_once(':') {
        (h, Some(p))
    } else {
        (rest, None)
    };
    if host.is_empty()
        || (!rest.starts_with('[')
            && !host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'))
    {
        return Err("SEX_COMMS_CORS_ORIGIN has invalid host".to_string());
    }
    if let Some(p) = port_opt {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return Err("SEX_COMMS_CORS_ORIGIN has invalid port".to_string());
        }
        let parsed: u16 = p
            .parse()
            .map_err(|_| "SEX_COMMS_CORS_ORIGIN port out of range".to_string())?;
        if parsed == 0 {
            return Err("SEX_COMMS_CORS_ORIGIN port must be non-zero".to_string());
        }
    }
    Ok(origin.to_string())
}

fn validate_data_dir(raw: &str) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("SEX_COMMS_DATA_DIR must not be empty".to_string());
    }
    if raw.contains('\0') {
        return Err("SEX_COMMS_DATA_DIR must not contain NUL bytes".to_string());
    }
    Ok(PathBuf::from(raw))
}

fn is_loopback_bind(addr: &str) -> bool {
    if let Ok(sock) = addr.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    addr.starts_with("localhost:")
}

struct ConnLimiter {
    active: Arc<AtomicUsize>,
    max: usize,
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
                Err(next) => cur = next,
            }
        }
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}

struct ConnGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

struct EngineState {
    engine: CommsEngine<MemoryCommsStorage>,
    state_gen: u64,
}

struct PersistState {
    persisted_gen: u64,
    temp_seq: u64,
}

struct FilePersistence {
    state_path: PathBuf,
    writer: Mutex<PersistState>,
}

impl FilePersistence {
    fn new(data_dir: &Path) -> Self {
        Self {
            state_path: data_dir.join("state.json"),
            writer: Mutex::new(PersistState {
                persisted_gen: 0,
                temp_seq: 0,
            }),
        }
    }

    fn verify_parent_dir(&self) -> Result<&Path, StorageError> {
        let parent = self
            .state_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match fs::symlink_metadata(parent) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StorageError::Io("data directory must not be a symlink".into()));
                }
                if !meta.file_type().is_dir() {
                    return Err(StorageError::Io("data path is not a directory".into()));
                }
                Ok(parent)
            }
            Err(e) => Err(StorageError::Io(e.to_string())),
        }
    }

    fn ensure_parent_dir(&self) -> Result<&Path, StorageError> {
        let parent = self
            .state_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match fs::symlink_metadata(parent) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StorageError::Io("data directory must not be a symlink".into()));
                }
                if !meta.file_type().is_dir() {
                    return Err(StorageError::Io("data path is not a directory".into()));
                }
                Ok(parent)
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let mut builder = DirBuilder::new();
                builder.recursive(true);
                #[cfg(unix)]
                builder.mode(0o700);
                builder
                    .create(parent)
                    .map_err(|e| StorageError::Io(e.to_string()))?;
                self.verify_parent_dir()
            }
            Err(e) => Err(StorageError::Io(e.to_string())),
        }
    }

    fn reject_symlink(&self) -> Result<Option<fs::Metadata>, StorageError> {
        match fs::symlink_metadata(&self.state_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StorageError::Io("state file must not be a symlink".into()));
                }
                if !meta.file_type().is_file() {
                    return Err(StorageError::Io("state path is not a regular file".into()));
                }
                Ok(Some(meta))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(StorageError::Io(e.to_string())),
        }
    }

    fn save_snapshot_at_gen(
        &self,
        generation: Option<u64>,
        snapshot_bytes: &[u8],
    ) -> Result<bool, StorageError> {
        let parent = self.ensure_parent_dir()?;

        let mut state = self
            .writer
            .lock()
            .map_err(|_| StorageError::Io("persistence mutex poisoned".into()))?;

        self.reject_symlink()?;

        if let Some(gen) = generation {
            if gen <= state.persisted_gen {
                return Ok(false);
            }
        }

        let pid = std::process::id();
        let file_name = self
            .state_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state.json");

        let (tmp_path, mut file) = {
            let mut created = None;
            let mut last_err = None;
            for _ in 0..TEMP_FILE_RETRIES {
                state.temp_seq = state.temp_seq.wrapping_add(1);
                let candidate = parent.join(format!("{file_name}.{pid}.{}.tmp", state.temp_seq));
                let mut opts = OpenOptions::new();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                opts.mode(0o600);
                match opts.open(&candidate) {
                    Ok(f) => {
                        created = Some((candidate, f));
                        break;
                    }
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(e) => {
                        last_err = Some(e);
                        break;
                    }
                }
            }
            match created {
                Some(pair) => pair,
                None => {
                    let msg = last_err
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| "exhausted unique temp file attempts".to_string());
                    return Err(StorageError::Io(msg));
                }
            }
        };

        let write_res = file
            .write_all(snapshot_bytes)
            .and_then(|()| file.sync_all());
        drop(file);
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(StorageError::Io(e.to_string()));
        }

        if let Err(e) = fs::rename(&tmp_path, &self.state_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(StorageError::Io(e.to_string()));
        }

        #[cfg(unix)]
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }

        if let Some(gen) = generation {
            state.persisted_gen = gen;
        }
        Ok(true)
    }

    fn save_snapshot_gen(&self, gen: u64, snapshot_bytes: &[u8]) -> Result<bool, StorageError> {
        self.save_snapshot_at_gen(Some(gen), snapshot_bytes)
    }
}

impl PersistenceBackend for FilePersistence {
    fn save_snapshot(&self, snapshot_bytes: &[u8]) -> Result<(), StorageError> {
        self.save_snapshot_at_gen(None, snapshot_bytes).map(|_| ())
    }

    fn load_snapshot(&self) -> Result<Option<Vec<u8>>, StorageError> {
        let parent = self
            .state_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match fs::symlink_metadata(parent) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StorageError::Io("data directory must not be a symlink".into()));
                }
                if !meta.file_type().is_dir() {
                    return Err(StorageError::Io("data path is not a directory".into()));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StorageError::Io(e.to_string())),
        }

        let Some(lmeta) = self.reject_symlink()? else {
            return Ok(None);
        };
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        if OPEN_NOFOLLOW_NONBLOCK != 0 {
            opts.custom_flags(OPEN_NOFOLLOW_NONBLOCK);
        }
        let file = opts
            .open(&self.state_path)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let fmeta = file.metadata().map_err(|e| StorageError::Io(e.to_string()))?;
        if !fmeta.file_type().is_file() {
            return Err(StorageError::Io("state path is not a regular file".into()));
        }
        #[cfg(unix)]
        if fmeta.dev() != lmeta.dev() || fmeta.ino() != lmeta.ino() {
            return Err(StorageError::Io("state file changed during open".into()));
        }
        let _ = lmeta;
        let mut bytes = Vec::new();
        file.take(MAX_SNAPSHOT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if bytes.len() as u64 > MAX_SNAPSHOT_BYTES {
            return Err(StorageError::Io("state file exceeds maximum size".into()));
        }
        Ok(Some(bytes))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[sex-comms] fatal: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let bind_addr = env::var("SEX_COMMS_BIND").unwrap_or_else(|_| "127.0.0.1:8008".to_string());
    let server_name =
        env::var("SEX_COMMS_SERVER_NAME").unwrap_or_else(|_| "comms.sexos.local".to_string());
    let public_url = env::var("SEX_COMMS_PUBLIC_URL")
        .unwrap_or_else(|_| format!("http://{bind_addr}"));
    let data_dir_raw =
        env::var("SEX_COMMS_DATA_DIR").unwrap_or_else(|_| "./sex-comms-data".to_string());
    let data_dir = validate_data_dir(&data_dir_raw)?;
    let edge_turn_host =
        env::var("SEX_COMMS_TURN_HOST").unwrap_or_else(|_| "edge.sexos.local".to_string());
    let turn_secret = resolve_secret(
        "SEX_COMMS_TURN_SECRET",
        env::var_os("SEX_COMMS_TURN_SECRET"),
        KNOWN_WEAK_SECRETS,
        generate_hex_secret,
    )?;
    let guest_pass_secret = resolve_secret(
        "SEX_COMMS_GUEST_PASS_SECRET",
        env::var_os("SEX_COMMS_GUEST_PASS_SECRET"),
        KNOWN_WEAK_SECRETS,
        generate_hex_secret,
    )?;
    let cors_origin = match env::var("SEX_COMMS_CORS_ORIGIN") {
        Ok(raw) => Some(validate_cors_origin(&raw)?),
        Err(env::VarError::NotPresent) => None,
        Err(env::VarError::NotUnicode(_)) => {
            return Err("SEX_COMMS_CORS_ORIGIN must be valid UTF-8".to_string());
        }
    };

    if turn_secret.is_ephemeral() {
        eprintln!(
            "[sex-comms] SEX_COMMS_TURN_SECRET unset; generated ephemeral CSPRNG TURN secret"
        );
    }
    if guest_pass_secret.is_ephemeral() {
        eprintln!(
            "[sex-comms] SEX_COMMS_GUEST_PASS_SECRET unset; generated ephemeral CSPRNG guest-pass secret"
        );
    }
    if !is_loopback_bind(&bind_addr) {
        eprintln!(
            "[sex-comms] warning: binding non-loopback address {bind_addr}; terminate TLS at reverse proxy"
        );
    }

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
        public_base_url: public_url,
        edge_turn_host,
        turn_shared_secret: turn_secret.as_str().to_string(),
        guest_pass_secret: guest_pass_secret.as_str().to_string(),
        ..SfuConfig::default()
    };

    let engine = Arc::new(Mutex::new(EngineState {
        engine: CommsEngine::with_storage(matrix_cfg, sfu_cfg, storage),
        state_gen: 0,
    }));
    let server_cfg = Arc::new(ServerConfig {
        cors_origin,
        ..ServerConfig::default()
    });
    let limiter = ConnLimiter::new(MAX_CONCURRENT_CONNS);

    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;

    eprintln!(
        "[sex-comms] Engine 7 listening on http://{bind_addr} (server_name={server_name}, data_dir={}, max_conns={MAX_CONCURRENT_CONNS})",
        data_dir.display()
    );

    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let Some(guard) = limiter.try_acquire() else {
                    write_busy_response(&mut stream);
                    continue;
                };
                let engine = Arc::clone(&engine);
                let persistence = Arc::clone(&persistence);
                let server_cfg = Arc::clone(&server_cfg);
                if thread::Builder::new()
                    .name("sex-comms-conn".to_string())
                    .spawn(move || {
                        let _guard = guard;
                        handle_connection(stream, engine, persistence, &server_cfg);
                    })
                    .is_err()
                {
                    eprintln!("[sex-comms] failed to spawn connection thread");
                }
            }
            Err(e) => eprintln!("[sex-comms] accept error: {e}"),
        }
    }
    Ok(())
}

fn write_busy_response(stream: &mut TcpStream) {
    let _ = stream.set_write_timeout(Some(REJECT_WRITE_TIMEOUT));
    const BUSY_RESPONSE: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: 52\r\n\
         Retry-After: 1\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n\
         {\"errcode\":\"M_LIMIT_EXCEEDED\",\"error\":\"Server busy\"}";
    let _ = stream.write_all(BUSY_RESPONSE);
    let _ = stream.flush();
}

fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<EngineState>>,
    persistence: Arc<FilePersistence>,
    cfg: &ServerConfig,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(cfg.write_timeout));

    let req = match parse_http_request(&mut stream, cfg.header_timeout, cfg.body_timeout) {
        Ok(req) => req,
        Err(ParseError::Closed) => return,
        Err(err) => {
            let resp = err.to_response();
            let _ = write_http_response(&mut stream, &resp, cfg.cors_origin.as_deref());
            return;
        }
    };

    if req.method == "OPTIONS" {
        let resp = HttpResponse {
            status: 204,
            content_type: "text/plain",
            body: Vec::new(),
        };
        let _ = write_http_response(&mut stream, &resp, cfg.cors_origin.as_deref());
        return;
    }

    let is_mutating = matches!(req.method.as_str(), "POST" | "PUT" | "DELETE" | "PATCH");
    let (resp, snapshot) = {
        let mut guard = match engine.lock() {
            Ok(g) => g,
            Err(_) => {
                eprintln!("[sex-comms] engine mutex poisoned; returning 500");
                let resp = HttpResponse {
                    status: 500,
                    content_type: "application/json; charset=utf-8",
                    body: br#"{"errcode":"M_UNKNOWN","error":"engine_unavailable"}"#.to_vec(),
                };
                let _ = write_http_response(&mut stream, &resp, cfg.cors_origin.as_deref());
                return;
            }
        };
        let r = guard.engine.handle_http(&req, now_ms());
        let snap = if is_mutating && r.status < 400 {
            match guard.engine.matrix.storage.export_snapshot_bytes() {
                Ok(bytes) => {
                    guard.state_gen = guard.state_gen.checked_add(1).unwrap_or(u64::MAX);
                    Some((guard.state_gen, bytes))
                }
                Err(e) => {
                    eprintln!("[sex-comms] failed to export snapshot: {e}");
                    None
                }
            }
        } else {
            None
        };
        (r, snap)
    };

    if let Some((gen, bytes)) = snapshot {
        if let Err(e) = persistence.save_snapshot_gen(gen, &bytes) {
            eprintln!("[sex-comms] failed to persist snapshot (gen={gen}): {e}");
        }
    }

    let _ = write_http_response(&mut stream, &resp, cfg.cors_origin.as_deref());
}

struct DeadlineTcpReader {
    stream: TcpStream,
    deadline: Instant,
}

impl DeadlineTcpReader {
    fn new(stream: TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }

    fn set_deadline(&mut self, deadline: Instant) {
        self.deadline = deadline;
    }
}

impl Read for DeadlineTcpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "request read deadline exceeded",
            ));
        }
        let remaining = self.deadline.duration_since(now).max(Duration::from_millis(1));
        self.stream.set_read_timeout(Some(remaining))?;
        self.stream.read(buf)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ParseError {
    Closed,
    Timeout,
    UriTooLong,
    HeadersTooLarge,
    PayloadTooLarge,
    NotImplemented(&'static str),
    HttpVersionNotSupported,
    BadRequest(&'static str),
}

impl ParseError {
    fn to_response(&self) -> HttpResponse {
        let (status, errcode, msg) = match self {
            Self::Closed => (400, "M_BAD_REQUEST", "connection closed"),
            Self::Timeout => (408, "M_TIMEOUT", "request timeout"),
            Self::UriTooLong => (414, "M_URI_TOO_LONG", "request line too long"),
            Self::HeadersTooLarge => (431, "M_HEADERS_TOO_LARGE", "request headers too large"),
            Self::PayloadTooLarge => (413, "M_TOO_LARGE", "request body too large"),
            Self::NotImplemented(m) => (501, "M_UNRECOGNIZED", *m),
            Self::HttpVersionNotSupported => {
                (505, "M_UNSUPPORTED", "HTTP version not supported")
            }
            Self::BadRequest(m) => (400, "M_BAD_REQUEST", *m),
        };
        let body = serde_json::json!({ "errcode": errcode, "error": msg });
        HttpResponse::json(status, &body)
    }
}

enum LineRead {
    Eof,
    Line(Vec<u8>),
}

fn is_tchar(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.'
        | b'^' | b'_' | b'`' | b'|' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
    )
}

fn has_header_forbidden_bytes(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .any(|&b| b <= 0x08 || (0x0A..=0x1F).contains(&b) || b == 0x7F)
}

fn map_io_err(err: io::Error) -> ParseError {
    match err.kind() {
        ErrorKind::TimedOut | ErrorKind::WouldBlock => ParseError::Timeout,
        _ => ParseError::BadRequest("I/O error reading request"),
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    deadline: Instant,
    too_long: ParseError,
) -> Result<LineRead, ParseError> {
    let mut line = Vec::new();
    let mut pending_cr = false;

    loop {
        if Instant::now() >= deadline {
            return Err(ParseError::Timeout);
        }
        let buf = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(map_io_err(e)),
        };
        if buf.is_empty() {
            if line.is_empty() && !pending_cr {
                return Ok(LineRead::Eof);
            }
            return Err(ParseError::BadRequest("truncated HTTP line"));
        }

        let mut consumed = 0;
        let mut found_lf = false;
        for &b in buf {
            consumed += 1;
            if pending_cr {
                if b == b'\n' {
                    found_lf = true;
                    break;
                }
                reader.consume(consumed);
                return Err(ParseError::BadRequest("bare CR in HTTP header"));
            }
            if b == b'\n' {
                reader.consume(consumed);
                return Err(ParseError::BadRequest("bare LF in HTTP header"));
            }
            if b == b'\r' {
                pending_cr = true;
                continue;
            }
            if b == 0 {
                reader.consume(consumed);
                return Err(ParseError::BadRequest("NUL byte in HTTP header"));
            }
            if line.len() >= max_bytes {
                reader.consume(consumed);
                return Err(too_long);
            }
            line.push(b);
        }
        reader.consume(consumed);
        if found_lf {
            return Ok(LineRead::Line(line));
        }
    }
}

struct ParsedHead {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
    headers: BTreeMap<String, String>,
    content_length: usize,
}

fn parse_http_head<R: BufRead>(
    reader: &mut R,
    header_deadline: Instant,
) -> Result<ParsedHead, ParseError> {
    let req_line_bytes = match read_bounded_line(
        reader,
        MAX_REQUEST_LINE_BYTES,
        header_deadline,
        ParseError::UriTooLong,
    )? {
        LineRead::Eof => return Err(ParseError::Closed),
        LineRead::Line(b) => b,
    };

    let mut parts = req_line_bytes.split(|&b| b == b' ');
    let method_bytes = parts
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP method"))?;
    let target_bytes = parts
        .next()
        .ok_or(ParseError::BadRequest("missing request target"))?;
    let version_bytes = parts
        .next()
        .ok_or(ParseError::BadRequest("missing HTTP version"))?;
    if parts.next().is_some() {
        return Err(ParseError::BadRequest("malformed request line"));
    }

    if method_bytes.is_empty() || !method_bytes.iter().all(|&b| is_tchar(b)) {
        return Err(ParseError::BadRequest("invalid HTTP method"));
    }
    let method = std::str::from_utf8(method_bytes)
        .map_err(|_| ParseError::BadRequest("invalid HTTP method"))?
        .to_string();

    if version_bytes != b"HTTP/1.1" && version_bytes != b"HTTP/1.0" {
        return Err(ParseError::HttpVersionNotSupported);
    }

    if target_bytes.is_empty()
        || has_header_forbidden_bytes(target_bytes)
        || target_bytes.iter().any(|&b| b == b'\t' || b == b' ')
    {
        return Err(ParseError::BadRequest("invalid request target"));
    }
    let target = std::str::from_utf8(target_bytes)
        .map_err(|_| ParseError::BadRequest("invalid request target UTF-8"))?;
    if !target.starts_with('/') && !(method == "OPTIONS" && target == "*") {
        return Err(ParseError::BadRequest("request target must be origin-form"));
    }

    let (path, query_str) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q)),
        None => (target.to_string(), None),
    };

    let mut query = BTreeMap::new();
    if let Some(qs) = query_str {
        for pair in qs.split('&') {
            if pair.is_empty() {
                continue;
            }
            if query.len() >= MAX_QUERY_PARAMS {
                return Err(ParseError::BadRequest("too many query parameters"));
            }
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(k.to_string(), v.to_string());
            } else {
                query.insert(pair.to_string(), String::new());
            }
        }
    }

    let mut headers = BTreeMap::new();
    let mut header_count: usize = 0;
    let mut total_header_bytes: usize = req_line_bytes.len();
    let mut has_transfer_encoding = false;
    let mut content_length: Option<usize> = None;

    loop {
        let line_bytes = match read_bounded_line(
            reader,
            MAX_HEADER_LINE_BYTES,
            header_deadline,
            ParseError::HeadersTooLarge,
        )? {
            LineRead::Eof => return Err(ParseError::BadRequest("incomplete HTTP headers")),
            LineRead::Line(b) => b,
        };
        if line_bytes.is_empty() {
            break;
        }
        if matches!(line_bytes[0], b' ' | b'\t') {
            return Err(ParseError::BadRequest("obs-fold header rejected"));
        }

        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(ParseError::HeadersTooLarge);
        }
        total_header_bytes = total_header_bytes
            .saturating_add(line_bytes.len())
            .saturating_add(2);
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
            return Err(ParseError::HeadersTooLarge);
        }

        let Some(colon_pos) = line_bytes.iter().position(|&b| b == b':') else {
            return Err(ParseError::BadRequest("header missing colon"));
        };
        let name_bytes = &line_bytes[..colon_pos];
        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_tchar(b)) {
            return Err(ParseError::BadRequest("invalid header name"));
        }
        let val_bytes = trim_ows(&line_bytes[colon_pos + 1..]);
        if has_header_forbidden_bytes(val_bytes) {
            return Err(ParseError::BadRequest("invalid header value"));
        }
        let key = std::str::from_utf8(name_bytes)
            .map_err(|_| ParseError::BadRequest("invalid header name"))?
            .to_ascii_lowercase();
        let val = std::str::from_utf8(val_bytes)
            .map_err(|_| ParseError::BadRequest("invalid header value UTF-8"))?;

        match key.as_str() {
            "transfer-encoding" => {
                has_transfer_encoding = true;
            }
            "content-length" => {
                if content_length.is_some() {
                    return Err(ParseError::BadRequest("duplicate Content-Length header"));
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ParseError::BadRequest("invalid Content-Length header"));
                }
                let parsed: u64 = val
                    .parse()
                    .map_err(|_| ParseError::BadRequest("invalid Content-Length header"))?;
                if parsed > MAX_BODY_BYTES as u64 {
                    return Err(ParseError::PayloadTooLarge);
                }
                content_length = Some(parsed as usize);
            }
            "host" | "authorization" => {
                if headers.contains_key(&key) {
                    return Err(ParseError::BadRequest("duplicate singleton header"));
                }
            }
            _ => {}
        }

        headers.insert(key, val.to_string());
    }

    if has_transfer_encoding {
        if content_length.is_some() {
            return Err(ParseError::BadRequest(
                "conflicting Transfer-Encoding and Content-Length",
            ));
        }
        return Err(ParseError::NotImplemented(
            "Transfer-Encoding is not supported",
        ));
    }

    if version_bytes == b"HTTP/1.1" && !headers.contains_key("host") {
        return Err(ParseError::BadRequest("missing Host header for HTTP/1.1"));
    }

    Ok(ParsedHead {
        method,
        path,
        query,
        headers,
        content_length: content_length.unwrap_or(0),
    })
}

fn read_bounded_body<R: Read>(
    reader: &mut R,
    content_length: usize,
    body_deadline: Instant,
) -> Result<Vec<u8>, ParseError> {
    if content_length == 0 {
        return Ok(Vec::new());
    }
    let mut body = Vec::with_capacity(content_length.min(BODY_READ_CHUNK_BYTES));
    let mut remaining = content_length;
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        if Instant::now() >= body_deadline {
            return Err(ParseError::Timeout);
        }
        let want = remaining.min(scratch.len());
        match reader.read(&mut scratch[..want]) {
            Ok(0) => return Err(ParseError::BadRequest("incomplete request body")),
            Ok(n) => {
                body.extend_from_slice(&scratch[..n]);
                remaining -= n;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(map_io_err(e)),
        }
    }
    Ok(body)
}

#[cfg(test)]
fn parse_http_request_from_reader<R: BufRead>(
    reader: &mut R,
    header_deadline: Instant,
    body_deadline: Instant,
) -> Result<HttpRequest, ParseError> {
    let head = parse_http_head(reader, header_deadline)?;
    let body = read_bounded_body(reader, head.content_length, body_deadline)?;
    Ok(HttpRequest {
        method: head.method,
        path: head.path,
        query: head.query,
        headers: head.headers,
        body,
    })
}

fn parse_http_request(
    stream: &mut TcpStream,
    header_timeout: Duration,
    body_timeout: Duration,
) -> Result<HttpRequest, ParseError> {
    let cloned = stream.try_clone().map_err(map_io_err)?;
    let header_deadline = Instant::now() + header_timeout;
    let mut reader = BufReader::with_capacity(8192, DeadlineTcpReader::new(cloned, header_deadline));
    let head = parse_http_head(&mut reader, header_deadline)?;
    let body_deadline = Instant::now() + body_timeout;
    reader.get_mut().set_deadline(body_deadline);
    let body = read_bounded_body(&mut reader, head.content_length, body_deadline)?;
    Ok(HttpRequest {
        method: head.method,
        path: head.path,
        query: head.query,
        headers: head.headers,
        body,
    })
}

fn trim_ows(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first == b' ' || first == b'\t' {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last == b' ' || last == b'\t' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn sanitize_header_value(val: &str) -> io::Result<&str> {
    if has_header_forbidden_bytes(val.as_bytes()) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "forbidden character in HTTP response header",
        ));
    }
    Ok(val)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Unknown",
    }
}

fn format_http_response_header(
    resp: &HttpResponse,
    cors_origin: Option<&str>,
) -> io::Result<String> {
    let content_type = sanitize_header_value(resp.content_type)?;
    let mut header = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n",
        resp.status,
        reason_phrase(resp.status),
        content_type
    );
    if !matches!(resp.status, 100..=199 | 204) {
        header.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
    }
    header.push_str(
        "X-Content-Type-Options: nosniff\r\n\
         X-Frame-Options: DENY\r\n\
         Referrer-Policy: no-referrer\r\n\
         Cache-Control: no-store\r\n",
    );
    if let Some(origin) = cors_origin {
        let safe_origin = sanitize_header_value(origin)?;
        header.push_str(&format!(
            "Access-Control-Allow-Origin: {safe_origin}\r\n\
             Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
             Access-Control-Allow-Methods: GET, POST, PUT, DELETE, PATCH, OPTIONS\r\n\
             Vary: Origin\r\n"
        ));
    }
    header.push_str("Connection: close\r\n\r\n");
    Ok(header)
}

fn write_http_response(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    cors_origin: Option<&str>,
) -> io::Result<()> {
    let header = format_http_response_header(resp, cors_origin)?;
    stream.write_all(header.as_bytes())?;
    stream.write_all(&resp.body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    struct OneByteReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> Read for OneByteReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.data[self.pos];
            self.pos += 1;
            Ok(1)
        }
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "sex-comms-srv-test-{label}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn parse_raw(raw: &[u8]) -> Result<HttpRequest, ParseError> {
        let mut reader = BufReader::new(Cursor::new(raw));
        let deadline = Instant::now() + Duration::from_secs(5);
        parse_http_request_from_reader(&mut reader, deadline, deadline)
    }

    fn read_tcp_response(stream: &mut TcpStream) -> String {
        stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
        let mut out = String::new();
        let _ = stream.read_to_string(&mut out);
        out
    }

    #[test]
    fn secret_resolution_generates_ephemeral_and_rejects_defaults() {
        let s1 = resolve_secret("SEX_COMMS_TURN_SECRET", None, KNOWN_WEAK_SECRETS, generate_hex_secret)
            .expect("ephemeral secret");
        let s2 = resolve_secret("SEX_COMMS_TURN_SECRET", None, KNOWN_WEAK_SECRETS, generate_hex_secret)
            .expect("second ephemeral secret");
        assert!(s1.is_ephemeral());
        assert_eq!(s1.as_str().len(), SECRET_RANDOM_BYTES * 2);
        assert_ne!(s1.as_str(), s2.as_str());
        assert_ne!(s1.as_str(), "sex-edge-turn-dev-secret-rotate-me");
        assert!(format!("{s1:?}").contains("redacted"));
        assert!(!format!("{s1:?}").contains(s1.as_str()));

        assert!(resolve_secret(
            "SEX_COMMS_TURN_SECRET",
            Some(OsString::from("SEX-EDGE-TURN-DEV-SECRET-ROTATE-ME")),
            KNOWN_WEAK_SECRETS,
            generate_hex_secret
        )
        .is_err());

        assert!(resolve_secret(
            "SEX_COMMS_GUEST_PASS_SECRET",
            Some(OsString::from("sex-comms-guest-pass-secret-rotate-me")),
            KNOWN_WEAK_SECRETS,
            generate_hex_secret
        )
        .is_err());

        assert!(resolve_secret(
            "SEX_COMMS_TURN_SECRET",
            Some(OsString::from("sex-comms-guest-pass-secret-rotate-me")),
            KNOWN_WEAK_SECRETS,
            generate_hex_secret
        )
        .is_err());

        assert!(resolve_secret(
            "SEX_COMMS_TURN_SECRET",
            Some(OsString::from("   ")),
            KNOWN_WEAK_SECRETS,
            generate_hex_secret
        )
        .is_err());

        let custom = resolve_secret(
            "SEX_COMMS_TURN_SECRET",
            Some(OsString::from("my-strong-operator-secret-value")),
            KNOWN_WEAK_SECRETS,
            generate_hex_secret,
        )
        .expect("configured secret");
        assert!(!custom.is_ephemeral());
        assert_eq!(custom.as_str(), "my-strong-operator-secret-value");
    }

    #[test]
    fn deadline_reader_enforces_wall_clock_without_infinite_zero_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (srv, _) = listener.accept().expect("accept");
        // Set a deadline that is only nanoseconds away so un-clamped Duration
        // would truncate to 0 usec (infinite blocking SO_RCVTIMEO on POSIX).
        let mut reader = DeadlineTcpReader::new(srv, Instant::now() + Duration::from_nanos(500));
        let mut buf = [0u8; 16];
        let start = Instant::now();
        let err = reader.read(&mut buf).expect_err("must time out");
        assert!(
            matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock),
            "unexpected error kind: {:?}",
            err.kind()
        );
        assert!(start.elapsed() < Duration::from_secs(1));
        drop(client);
    }

    #[test]
    fn conn_limiter_enforces_cap_and_releases_on_unwind() {
        let limiter = ConnLimiter::new(2);
        let g1 = limiter.try_acquire().expect("first");
        let g2 = limiter.try_acquire().expect("second");
        assert_eq!(limiter.active_count(), 2);
        assert!(limiter.try_acquire().is_none());

        let _ = catch_unwind(AssertUnwindSafe(|| {
            let _held = g2;
            panic!("simulated handler panic");
        }));
        assert_eq!(limiter.active_count(), 1);
        let _g3 = limiter.try_acquire().expect("re-acquired after unwind");
        assert_eq!(limiter.active_count(), 2);
        drop(g1);
        drop(_g3);
        assert_eq!(limiter.active_count(), 0);
    }

    #[test]
    fn http_parser_rejects_smuggling_and_oversized_inputs() {
        // Oversized request line -> 414
        let long_path = format!("GET /{} HTTP/1.1\r\nHost: x\r\n\r\n", "a".repeat(MAX_REQUEST_LINE_BYTES + 1));
        assert_eq!(parse_raw(long_path.as_bytes()).unwrap_err(), ParseError::UriTooLong);

        // Oversized header line -> 431
        let long_hdr = format!("GET /healthz HTTP/1.1\r\nX-Big: {}\r\n\r\n", "b".repeat(MAX_HEADER_LINE_BYTES + 1));
        assert_eq!(parse_raw(long_hdr.as_bytes()).unwrap_err(), ParseError::HeadersTooLarge);

        // Too many headers -> 431
        let mut many_hdrs = String::from("GET /healthz HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            many_hdrs.push_str(&format!("X-H-{i}: v\r\n"));
        }
        many_hdrs.push_str("\r\n");
        assert_eq!(parse_raw(many_hdrs.as_bytes()).unwrap_err(), ParseError::HeadersTooLarge);

        // Total header bytes cap -> 431
        let mut big_total = String::from("GET /healthz HTTP/1.1\r\n");
        for i in 0..6 {
            big_total.push_str(&format!("X-B-{i}: {}\r\n", "c".repeat(6 * 1024)));
        }
        big_total.push_str("\r\n");
        assert_eq!(parse_raw(big_total.as_bytes()).unwrap_err(), ParseError::HeadersTooLarge);

        // Transfer-Encoding alone -> 501
        assert_eq!(
            parse_raw(b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap_err(),
            ParseError::NotImplemented("Transfer-Encoding is not supported")
        );

        // Transfer-Encoding + Content-Length -> 400
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello"),
            Err(ParseError::BadRequest(_))
        ));

        // Duplicate / conflicting Content-Length -> 400
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 5\r\n\r\nhello"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi"),
            Err(ParseError::BadRequest(_))
        ));

        // Non-digit / signed Content-Length -> 400
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nContent-Length: +5\r\n\r\nhello"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nContent-Length: 5abc\r\n\r\nhello"),
            Err(ParseError::BadRequest(_))
        ));

        // Oversized Content-Length -> 413
        let huge_cl = format!("POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY_BYTES + 1);
        assert_eq!(parse_raw(huge_cl.as_bytes()).unwrap_err(), ParseError::PayloadTooLarge);

        // Duplicate Host / Authorization -> 400
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));

        // Space before colon, obs-fold, bare CR, NUL, bad version, incomplete body
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost : a\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost: a\r\n continued\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost: a\rb\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost: a\0b\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert_eq!(
            parse_raw(b"GET /x HTTP/2.0\r\nHost: a\r\n\r\n").unwrap_err(),
            ParseError::HttpVersionNotSupported
        );
        assert!(matches!(
            parse_raw(b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nshort"),
            Err(ParseError::BadRequest(_))
        ));

        // P1: bare LF without CR rejected in request line and headers (RFC 9112)
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\nHost: a\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert!(matches!(
            parse_raw(b"GET /x HTTP/1.1\r\nHost: a\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));

        // P2: HTTP/1.1 requires Host header; HTTP/1.0 may omit Host
        assert!(matches!(
            parse_raw(b"GET /healthz HTTP/1.1\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert_eq!(
            parse_raw(b"GET /healthz HTTP/1.0\r\n\r\n").expect("http/1.0 ok").method,
            "GET"
        );

        // P2: HTAB forbidden in request target; methods remain case-sensitive
        assert!(matches!(
            parse_raw(b"GET /a\tb HTTP/1.1\r\nHost: x\r\n\r\n"),
            Err(ParseError::BadRequest(_))
        ));
        assert_eq!(
            parse_raw(b"get /healthz HTTP/1.1\r\nHost: x\r\n\r\n").expect("parsed").method,
            "get"
        );
    }

    #[test]
    fn http_parser_handles_chunk_split_crlf_and_query_params() {
        let raw = b"POST /_matrix/client/v3/login?a=1&b=two HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
        let mut reader = BufReader::with_capacity(1, OneByteReader { data: raw, pos: 0 });
        let deadline = Instant::now() + Duration::from_secs(5);
        let req = parse_http_request_from_reader(&mut reader, deadline, deadline)
            .expect("valid split-chunk request");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/_matrix/client/v3/login");
        assert_eq!(req.query.get("a").map(String::as_str), Some("1"));
        assert_eq!(req.query.get("b").map(String::as_str), Some("two"));
        assert_eq!(req.body, b"{}");
    }

    #[test]
    fn cors_and_response_header_sanitization() {
        assert!(validate_cors_origin("*").is_err());
        assert!(validate_cors_origin("https://app.example.com\r\nX-Evil: 1").is_err());
        assert!(validate_cors_origin("ftp://app.example.com").is_err());
        assert!(validate_cors_origin("https://app.example.com/path").is_err());
        assert!(validate_cors_origin("https://user@app.example.com").is_err());
        assert!(validate_cors_origin("https://app.example.com\\evil").is_err());
        assert!(validate_cors_origin("https://app.*.example.com").is_err());
        assert!(validate_cors_origin("https://exämple.com").is_err());
        assert!(validate_cors_origin("https://app.example.com:0").is_err());
        assert!(validate_cors_origin("https://app.example.com:99999").is_err());
        assert_eq!(
            validate_cors_origin("https://app.example.com:8443").expect("valid origin"),
            "https://app.example.com:8443"
        );
        assert_eq!(
            validate_cors_origin("http://[::1]:8008").expect("valid ipv6 origin"),
            "http://[::1]:8008"
        );

        let no_content = HttpResponse {
            status: 204,
            content_type: "text/plain",
            body: Vec::new(),
        };
        let h_204 = format_http_response_header(&no_content, None).expect("204 headers");
        assert!(!h_204.contains("Content-Length:"));

        let resp = HttpResponse::json(200, &serde_json::json!({"ok": true}));
        let h_default = format_http_response_header(&resp, None).expect("default headers");
        assert!(!h_default.contains("Access-Control-Allow-Origin"));
        assert!(h_default.contains("X-Content-Type-Options: nosniff\r\n"));
        assert!(h_default.contains("Cache-Control: no-store\r\n"));

        let h_cors = format_http_response_header(&resp, Some("https://app.example.com"))
            .expect("cors headers");
        assert!(h_cors.contains("Access-Control-Allow-Origin: https://app.example.com\r\n"));
        assert!(h_cors.contains("Vary: Origin\r\n"));
        assert!(!h_cors.contains("Access-Control-Allow-Origin: *"));

        assert!(format_http_response_header(&resp, Some("https://evil.test\r\nInject: yes")).is_err());
    }

    #[test]
    fn concurrent_persistence_is_atomic_monotonic_and_leaves_no_tmp() {
        let dir = temp_test_dir("persist-race");
        let persistence = Arc::new(FilePersistence::new(&dir));
        let max_gen = 80u64;
        let threads = 16usize;

        let mut handles = Vec::new();
        for t in 0..threads {
            let p = Arc::clone(&persistence);
            handles.push(thread::spawn(move || {
                for step in 0..(max_gen / threads as u64) {
                    // Scramble submission order across threads to exercise stale-overwrite guard.
                    let gen = if step % 2 == 0 {
                        (t as u64) + step * (threads as u64) + 1
                    } else {
                        max_gen - ((t as u64) + (step - 1) * (threads as u64))
                    };
                    let payload = format!(r#"{{"gen":{gen},"pad":"{}"}}"#, "x".repeat(4096));
                    p.save_snapshot_gen(gen, payload.as_bytes())
                        .expect("save_snapshot_gen must succeed");
                }
            }));
        }
        for h in handles {
            h.join().expect("writer thread finished cleanly");
        }

        let loaded = persistence
            .load_snapshot()
            .expect("load_snapshot ok")
            .expect("snapshot exists");
        let parsed: serde_json::Value =
            serde_json::from_slice(&loaded).expect("valid non-corrupted JSON snapshot");
        assert_eq!(parsed.get("gen").and_then(|v| v.as_u64()), Some(max_gen));

        // Verify no leftover .tmp files exist.
        let entries: Vec<String> = fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["state.json".to_string()]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join("state.json"))
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn persistence_rejects_symlink_state_file() {
        let dir = temp_test_dir("symlink");
        let target = dir.join("real.json");
        fs::write(&target, b"{}").expect("write target");
        std::os::unix::fs::symlink(&target, dir.join("state.json")).expect("create symlink");

        let persistence = FilePersistence::new(&dir);
        assert!(persistence.save_snapshot_gen(1, b"{\"new\":1}").is_err());
        assert!(persistence.load_snapshot().is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn persistence_rejects_symlink_parent_dir_and_fifo() {
        let root = temp_test_dir("parent-symlink");
        let real_dir = root.join("real-data");
        fs::create_dir_all(&real_dir).expect("create real dir");
        let link_dir = root.join("link-data");
        std::os::unix::fs::symlink(&real_dir, &link_dir).expect("create dir symlink");

        let persistence = FilePersistence::new(&link_dir);
        assert!(persistence.save_snapshot_gen(1, b"{\"x\":1}").is_err());
        assert!(persistence.load_snapshot().is_err());

        // Non-regular file (FIFO) rejected without hanging.
        let fifo_dir = root.join("fifo-data");
        fs::create_dir_all(&fifo_dir).expect("create fifo dir");
        let fifo_path = fifo_dir.join("state.json");
        if std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .is_ok_and(|s| s.success())
        {
            let fifo_persistence = FilePersistence::new(&fifo_dir);
            assert!(fifo_persistence.load_snapshot().is_err());
            assert!(fifo_persistence.save_snapshot_gen(1, b"{\"x\":1}").is_err());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tcp_routes_persistence_roundtrip_and_slowloris_timeout() {
        let dir = temp_test_dir("tcp-e2e");
        let persistence = Arc::new(FilePersistence::new(&dir));
        let turn_secret = generate_hex_secret().expect("turn secret");
        let guest_secret = generate_hex_secret().expect("guest secret");
        let sfu_cfg = SfuConfig {
            public_base_url: "http://127.0.0.1:0".to_string(),
            edge_turn_host: "edge.sexos.local".to_string(),
            turn_shared_secret: turn_secret,
            guest_pass_secret: guest_secret,
            ..SfuConfig::default()
        };
        let engine = Arc::new(Mutex::new(EngineState {
            engine: CommsEngine::with_storage(
                MatrixConfig::default(),
                sfu_cfg,
                MemoryCommsStorage::new(),
            ),
            state_gen: 0,
        }));
        let cfg = Arc::new(ServerConfig {
            cors_origin: None,
            header_timeout: Duration::from_millis(250),
            body_timeout: Duration::from_millis(250),
            write_timeout: Duration::from_secs(2),
        });

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");

        let send_one = |payload: &[u8]| -> String {
            let mut client = TcpStream::connect(addr).expect("connect");
            client.write_all(payload).expect("write");
            let (stream, _) = listener.accept().expect("accept");
            let e = Arc::clone(&engine);
            let p = Arc::clone(&persistence);
            let c = Arc::clone(&cfg);
            let t = thread::spawn(move || handle_connection(stream, e, p, &c));
            let resp = read_tcp_response(&mut client);
            t.join().expect("handler joined");
            resp
        };

        // 1. /healthz
        let r = send_one(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r}");
        assert!(!r.contains("Access-Control-Allow-Origin"));

        // 2. Register user -> persists to state.json
        let body = r#"{"username":"alice","password":"correct-horse-battery"}"#;
        let reg_req = format!(
            "POST /_matrix/client/v3/register HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let r = send_one(reg_req.as_bytes());
        assert!(r.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r}");
        let (_, json_str) = r.split_once("\r\n\r\n").expect("http split");
        let reg_json: serde_json::Value = serde_json::from_str(json_str).expect("register json");
        let token = reg_json["access_token"].as_str().expect("access_token");

        // 3. Reload persisted snapshot into fresh storage
        let reloaded_bytes = persistence
            .load_snapshot()
            .expect("load ok")
            .expect("snapshot saved");
        let mut fresh_storage = MemoryCommsStorage::new();
        fresh_storage
            .import_snapshot_bytes(&reloaded_bytes)
            .expect("import ok");
        assert!(fresh_storage.resolve_token(token).is_some());

        // 4. Authenticated whoami
        let whoami_req = format!(
            "GET /_matrix/client/v3/account/whoami HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
        );
        let r = send_one(whoami_req.as_bytes());
        assert!(r.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r}");
        assert!(r.contains("@alice:comms.sexos.local"));

        // 5. ICE credentials do NOT match the old hardcoded TURN secret
        let ice_req = format!(
            "GET /_sex/rtc/v1/ice-credentials HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
        );
        let r = send_one(ice_req.as_bytes());
        assert!(r.starts_with("HTTP/1.1 200 OK\r\n"), "got: {r}");
        let (_, ice_str) = r.split_once("\r\n\r\n").expect("http split");
        let ice_json: serde_json::Value = serde_json::from_str(ice_str).expect("ice json");
        let username = ice_json["username"].as_str().expect("ice username");
        let cred = ice_json["credential"].as_str().expect("ice credential");
        let default_sfu = sex_comms::rtc_sfu::RtcSfu::new(SfuConfig::default());
        let ts_secs: u64 = username
            .split(':')
            .next()
            .expect("expiry")
            .parse()
            .expect("expiry u64");
        let default_ice = default_sfu.mint_ice_credentials(
            "@alice:comms.sexos.local",
            3600,
            ts_secs.saturating_sub(3600),
        );
        assert_eq!(default_ice.username, username);
        assert_ne!(cred, default_ice.credential);

        // 6. OPTIONS preflight
        let r = send_one(b"OPTIONS /_matrix/client/v3/login HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 204 No Content\r\n"), "got: {r}");

        // 7. Slowloris timeout -> 408
        let mut slow_client = TcpStream::connect(addr).expect("connect slow");
        slow_client.write_all(b"GET /healthz HTTP/1.1\r\n").expect("partial header");
        let (stream, _) = listener.accept().expect("accept slow");
        let e = Arc::clone(&engine);
        let p = Arc::clone(&persistence);
        let c = Arc::clone(&cfg);
        let t = thread::spawn(move || handle_connection(stream, e, p, &c));
        let slow_resp = read_tcp_response(&mut slow_client);
        t.join().expect("slow handler joined");
        assert!(slow_resp.starts_with("HTTP/1.1 408 Request Timeout\r\n"), "got: {slow_resp}");

        // 8. 503 busy response format
        let mut busy_client = TcpStream::connect(addr).expect("connect busy");
        let (mut busy_srv, _) = listener.accept().expect("accept busy");
        write_busy_response(&mut busy_srv);
        drop(busy_srv);
        let busy_resp = read_tcp_response(&mut busy_client);
        assert!(busy_resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "got: {busy_resp}");
        assert!(busy_resp.contains("Retry-After: 1\r\n"));

        // 9. Poisoned engine mutex -> 500 without panicking
        let e_poison = Arc::clone(&engine);
        let _ = thread::spawn(move || {
            let _guard = e_poison.lock().expect("lock for poison");
            panic!("intentional poison");
        })
        .join();
        let r = send_one(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 500 Internal Server Error\r\n"), "got: {r}");
        assert!(r.contains("engine_unavailable"));

        let _ = fs::remove_dir_all(&dir);
    }
}
