// SPDX-License-Identifier: GPL-3.0-only
//! Runnable SexOS Brootlite / Qupid Media Cloud HTTP daemon (`sex-media-srv`).
//!
//! Serves:
//! - Embedded zero-CDN Brootlite / Qupid WebUI (`/`, `/ui`, `/app`)
//! - Jellyfin / Emby REST API & Adaptive HLS (`/System/*`, `/Users/*`, `/Items/*`, `/Videos/*`)
//! - OpenSubsonic & Koito Music API (`/rest/*`, `/api/v1/koito/scrobbles`)
//! - OPDS 2.0 & Audiobookshelf (`/opds/*`, `/api/libraries*`, `/api/items/*`, `/api/me/*`)
//! - HDHomeRun / IPTV / Built-in Dispatcharr / DVR (`/discover.json`, `/lineup.json`, `/playlist.m3u`, `/auto/v*`, `/api/v1/iptv/*`, `/api/v1/dvr/*`)
//! - Tracearr Stream Analytics (`/api/v1/analytics/sessions`, `/api/v1/analytics/history`)
//! - Unified Upload, CoW-Reflink Ingest & Documents (`/api/v1/upload`, `/api/v1/ingest/*`, `/api/v1/documents`, `/api/v1/photos`)
//! - Hardware Transcode Job Bridge (`/api/v1/transcode/*`)

use sex_media_srv::http::{
    HttpRequest, HttpResponse, HwAccelBackend, Method, ResponseBody, ServerConfig, StreamDescriptor,
};
use sex_media_srv::ingest::ScanEntry;
use sex_media_srv::json::{self, JsonBuf};
use sex_media_srv::MediaServer;
use std::collections::hash_map::DefaultHasher;
use std::env;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADER_COUNT: usize = 64;
const MAX_TOTAL_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 128;
const READ_TIMEOUT: Duration = Duration::from_secs(10);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

struct CliArgs {
    bind: String,
    allow_external: bool,
    base_url: Option<String>,
    server_name: String,
    hw_accel: HwAccelBackend,
    tuners: u32,
    media_dirs: Vec<PathBuf>,
    m3u_path: Option<PathBuf>,
    xmltv_path: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            bind: String::from("127.0.0.1:8096"),
            allow_external: false,
            base_url: None,
            server_name: String::from("Brootlite / Qupid Media Cloud"),
            hw_accel: HwAccelBackend::IntelQuickSyncVaapi,
            tuners: 4,
            media_dirs: Vec::new(),
            m3u_path: None,
            xmltv_path: None,
        }
    }
}

fn env_flag_enabled(name: &str) -> bool {
    env::var(name)
        .ok()
        .map(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("yes")
        })
        .unwrap_or(false)
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs::default();
    if let Ok(bind_env) = env::var("SEX_MEDIA_BIND") {
        if !bind_env.trim().is_empty() {
            cfg.bind = bind_env;
        }
    }
    cfg.allow_external = env_flag_enabled("SEX_MEDIA_ALLOW_EXTERNAL");

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--bind" => {
                if let Some(v) = it.next() {
                    cfg.bind = v;
                }
            }
            "--allow-external" => {
                cfg.allow_external = true;
            }
            "--base-url" => {
                cfg.base_url = it.next();
            }
            "--server-name" => {
                if let Some(v) = it.next() {
                    cfg.server_name = v;
                }
            }
            "--tuners" => {
                if let Some(v) = it.next().and_then(|s| s.parse::<u32>().ok()) {
                    cfg.tuners = v.max(1);
                }
            }
            "--hw-accel" => {
                if let Some(v) = it.next() {
                    cfg.hw_accel = match v.to_ascii_lowercase().as_str() {
                        "nvenc" | "nvidia" | "nvdec" => HwAccelBackend::NvidiaNvdecNvenc,
                        "sw" | "software" | "cpu" => HwAccelBackend::Software,
                        _ => HwAccelBackend::IntelQuickSyncVaapi,
                    };
                }
            }
            "--media-dir" => {
                if let Some(v) = it.next() {
                    cfg.media_dirs.push(PathBuf::from(v));
                }
            }
            "--m3u" => {
                cfg.m3u_path = it.next().map(PathBuf::from);
            }
            "--xmltv" => {
                cfg.xmltv_path = it.next().map(PathBuf::from);
            }
            _ => {}
        }
    }
    cfg
}

fn is_loopback_bind(bind: &str) -> bool {
    if let Ok(addr) = bind.parse::<SocketAddr>() {
        return addr.ip().is_loopback();
    }
    if let Some((host, port)) = bind.rsplit_once(':') {
        if port.parse::<u16>().is_ok() {
            let h = host.trim_matches(['[', ']']);
            return h.eq_ignore_ascii_case("localhost") || h == "::1";
        }
    }
    false
}

fn validate_bind_address(bind: &str, allow_external: bool) -> io::Result<()> {
    if allow_external || is_loopback_bind(bind) {
        return Ok(());
    }
    Err(io::Error::new(
        ErrorKind::PermissionDenied,
        format!(
            "refusing to bind non-loopback address '{}' without --allow-external or SEX_MEDIA_ALLOW_EXTERNAL=1",
            bind
        ),
    ))
}

fn os_random_bytes(buf: &mut [u8]) -> io::Result<()> {
    let mut f = File::open("/dev/urandom")?;
    f.read_exact(buf)?;
    if !buf.is_empty() && buf.iter().all(|&b| b == 0) {
        return Err(io::Error::new(
            ErrorKind::Other,
            "OS CSPRNG returned all-zero entropy",
        ));
    }
    Ok(())
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Resolve the startup admin password: uses `env_pw` if non-empty, otherwise generates a
/// 192-bit ephemeral password from the OS CSPRNG. Returns `(password, generated)`.
fn resolve_admin_password(env_pw: Option<&str>) -> io::Result<(String, bool)> {
    if let Some(pw) = env_pw {
        if !pw.trim().is_empty() {
            return Ok((String::from(pw), false));
        }
    }
    let mut rand_bytes = [0u8; 24];
    os_random_bytes(&mut rand_bytes)?;
    Ok((hex_encode_lower(&rand_bytes), true))
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn stable_inode(path: &Path) -> u64 {
    let mut h = DefaultHasher::new();
    path.to_string_lossy().hash(&mut h);
    h.finish()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JailError {
    NoRoots,
    InvalidPath,
    NotFound,
    EscapesRoot,
}

fn canonicalize_media_roots(dirs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let mut roots = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let canon = fs::canonicalize(dir)?;
        if !canon.is_dir() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("--media-dir '{}' is not a directory", dir.display()),
            ));
        }
        if canon.parent().is_none() {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "refusing to expose filesystem root '/' as a media directory",
            ));
        }
        if !roots.contains(&canon) {
            roots.push(canon);
        }
    }
    Ok(roots)
}

fn lexical_check_raw_path(raw_path: &str) -> Result<&Path, JailError> {
    if raw_path.is_empty()
        || raw_path
            .bytes()
            .any(|b| b == 0 || b < 0x20 || b == 0x7f || b == b'\\')
    {
        return Err(JailError::InvalidPath);
    }
    let p = Path::new(raw_path);
    if !p.is_absolute() {
        return Err(JailError::InvalidPath);
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(JailError::EscapesRoot);
        }
    }
    Ok(p)
}

/// Resolve an existing regular file strictly contained inside one of `allowed_roots`,
/// canonicalizing all symlinks and failing closed on any escape, non-regular file, or empty root set.
fn resolve_jailed_file(raw_path: &str, allowed_roots: &[PathBuf]) -> Result<PathBuf, JailError> {
    if allowed_roots.is_empty() {
        return Err(JailError::NoRoots);
    }
    let p = lexical_check_raw_path(raw_path)?;
    let canon = fs::canonicalize(p).map_err(|_| JailError::NotFound)?;
    let meta = fs::symlink_metadata(&canon).map_err(|_| JailError::NotFound)?;
    if !meta.is_file() {
        return Err(JailError::InvalidPath);
    }
    let inside = allowed_roots
        .iter()
        .any(|root| canon.starts_with(root) && canon != *root);
    if !inside {
        return Err(JailError::EscapesRoot);
    }
    Ok(canon)
}

/// Validate a target upload path whose file may or may not exist yet.
/// Existing targets must pass [`resolve_jailed_file`]; non-existent targets must have their
/// deepest existing ancestor canonicalize inside `allowed_roots`.
fn resolve_jailed_upload_target(
    raw_path: &str,
    allowed_roots: &[PathBuf],
) -> Result<(), JailError> {
    if allowed_roots.is_empty() {
        return Err(JailError::NoRoots);
    }
    let p = lexical_check_raw_path(raw_path)?;
    if fs::symlink_metadata(p).is_ok() {
        resolve_jailed_file(raw_path, allowed_roots)?;
        return Ok(());
    }
    let mut cur = p.parent();
    while let Some(dir) = cur {
        if fs::symlink_metadata(dir).is_ok() {
            let canon = fs::canonicalize(dir).map_err(|_| JailError::EscapesRoot)?;
            if !canon.is_dir() {
                return Err(JailError::InvalidPath);
            }
            let inside = allowed_roots.iter().any(|root| canon.starts_with(root));
            return if inside {
                Ok(())
            } else {
                Err(JailError::EscapesRoot)
            };
        }
        cur = dir.parent();
    }
    Err(JailError::EscapesRoot)
}

fn collect_scan_entries(root: &Path, dir: &Path, out: &mut Vec<ScanEntry>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if let Ok(canon_dir) = fs::canonicalize(&path) {
                if canon_dir.starts_with(root) {
                    collect_scan_entries(root, &canon_dir, out);
                }
            }
        } else if meta.is_file() {
            let Ok(canon) = fs::canonicalize(&path) else {
                continue;
            };
            if !canon.starts_with(root) || canon == root {
                continue;
            }
            let mut header_bytes = vec![0u8; 4096.min(meta.len() as usize)];
            if !header_bytes.is_empty() {
                if let Ok(mut f) = File::open(&canon) {
                    let n = f.read(&mut header_bytes).unwrap_or(0);
                    header_bytes.truncate(n);
                } else {
                    header_bytes.clear();
                }
            }
            let mtime_epoch = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            out.push(ScanEntry {
                path: canon.to_string_lossy().into_owned(),
                inode: stable_inode(&canon),
                size_bytes: meta.len(),
                header_bytes,
                mtime_epoch,
            });
        }
    }
}

struct ConnectionGuard {
    active: Arc<AtomicUsize>,
}

impl ConnectionGuard {
    fn try_acquire(active: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut cur = active.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match active.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        active: Arc::clone(active),
                    });
                }
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::Release);
    }
}

fn main() -> io::Result<()> {
    let args = parse_args();
    validate_bind_address(&args.bind, args.allow_external)?;

    let canonical_roots = canonicalize_media_roots(&args.media_dirs)?;
    let base_url = args
        .base_url
        .unwrap_or_else(|| format!("http://{}", args.bind));

    let server_cfg = ServerConfig {
        server_name: args.server_name,
        base_url,
        hw_accel: args.hw_accel,
        ..ServerConfig::default()
    };

    let mut srv = MediaServer::new(server_cfg, args.tuners);

    // Seed catalog CSPRNG from OS entropy (fail closed if unavailable).
    let mut seed = [0u8; 32];
    os_random_bytes(&mut seed)?;
    if !srv.catalog.seed_entropy(seed) {
        return Err(io::Error::new(
            ErrorKind::Other,
            "failed to seed media server CSPRNG",
        ));
    }

    // Configure operator-supplied admin password or generate a random ephemeral password.
    let admin_user = env::var("SEX_MEDIA_ADMIN_USER")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| String::from("admin"));
    let env_pw = env::var("SEX_MEDIA_ADMIN_PASSWORD").ok();
    let (admin_pw, generated) = resolve_admin_password(env_pw.as_deref())?;
    srv.catalog.add_user(&admin_user, &admin_pw, true);
    if generated {
        eprintln!(
            "[sex-media-srv] generated ephemeral password for admin '{}' (set SEX_MEDIA_ADMIN_PASSWORD to override): {}",
            admin_user, admin_pw
        );
    }

    // Lock IngestPipeline root jail strictly to the canonicalized --media-dir list.
    srv.ingest.set_allowed_roots(
        canonical_roots
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
    );

    if let Some(m3u) = &args.m3u_path {
        if let Ok(text) = fs::read_to_string(m3u) {
            let n = srv.iptv.load_m3u(&text);
            srv.sync_iptv_to_catalog();
            eprintln!(
                "[sex-media-srv] loaded {} IPTV channels from {}",
                n,
                m3u.display()
            );
        }
    }
    if let Some(xmltv) = &args.xmltv_path {
        if let Ok(xml) = fs::read_to_string(xmltv) {
            let n = srv.iptv.load_xmltv(&xml);
            eprintln!(
                "[sex-media-srv] indexed {} XMLTV programmes from {}",
                n,
                xmltv.display()
            );
        }
    }
    for root in &canonical_roots {
        let mut entries = Vec::new();
        collect_scan_entries(root, root, &mut entries);
        let report = srv.ingest.scan_entries(&mut srv.catalog, &entries, now_epoch());
        eprintln!(
            "[sex-media-srv] scanned {}: {} indexed, {} skipped, {} unsupported",
            root.display(),
            report.indexed,
            report.skipped_existing,
            report.unsupported
        );
    }

    let state = Arc::new(Mutex::new(srv));
    let allowed_roots = Arc::new(canonical_roots);
    let active_conns = Arc::new(AtomicUsize::new(0));

    // Background DVR state-machine & stale-session reaper thread.
    {
        let bg = Arc::clone(&state);
        let _ = thread::Builder::new()
            .name(String::from("sex-media-reaper"))
            .spawn(move || loop {
                thread::sleep(Duration::from_secs(5));
                let ts = now_epoch();
                if let Ok(mut s) = bg.lock() {
                    let _ = s.iptv.tick_dvr(ts);
                    let _ = s.iptv.tuners.reap_expired(ts, 120);
                    let _ = s.analytics.reap_stale_sessions(ts, 120);
                }
            });
    }

    let listener = TcpListener::bind(&args.bind)?;
    eprintln!(
        "[sex-media-srv] Brootlite / Qupid Media Cloud listening on http://{}",
        args.bind
    );

    for stream in listener.incoming() {
        match stream {
            Ok(mut sock) => {
                let Some(guard) = ConnectionGuard::try_acquire(&active_conns, MAX_CONCURRENT_CONNECTIONS) else {
                    let _ = write_http_response(
                        &mut sock,
                        HttpResponse::service_unavailable("too many concurrent connections"),
                        None,
                        &[],
                    );
                    continue;
                };
                let st = Arc::clone(&state);
                let roots = Arc::clone(&allowed_roots);
                if let Err(e) = thread::Builder::new()
                    .name(String::from("sex-media-conn"))
                    .spawn(move || {
                        let _slot = guard;
                        let _ = handle_connection(sock, &st, &roots);
                    })
                {
                    eprintln!("[sex-media-srv] worker spawn failed: {}", e);
                }
            }
            Err(e) => {
                eprintln!("[sex-media-srv] accept error: {}", e);
            }
        }
    }
    Ok(())
}

fn json_error_body(msg: &str) -> String {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("error", msg);
    j.end_object();
    j.into_string()
}

fn forbidden_response(msg: &str) -> HttpResponse {
    HttpResponse::json(403, json_error_body(msg))
}

fn precheck_host_ingest_jail(
    srv: &MediaServer,
    req: &HttpRequest,
    allowed_roots: &[PathBuf],
) -> Option<HttpResponse> {
    if req.method != Method::Post {
        return None;
    }
    let path = req.path.trim_end_matches('/');
    if path != "/api/v1/upload" && path != "/api/v1/ingest/cow-reflink" {
        return None;
    }
    // Only apply host-filesystem symlink checks once caller is verified as admin,
    // so unauthenticated/non-admin callers receive crisp 401/403 from the router.
    let uid = req
        .auth_token()
        .and_then(|t| srv.catalog.user_by_token(&t))?;
    if !srv.catalog.is_admin(uid) {
        return None;
    }

    let body = req.body_str();
    if path == "/api/v1/ingest/cow-reflink" {
        if let Some(dest) = json::extract_str(body, "dest_path") {
            match resolve_jailed_file(&dest, allowed_roots) {
                Ok(_) => {}
                Err(JailError::NotFound) => {
                    return Some(HttpResponse::not_found("target media file not found"));
                }
                Err(_) => {
                    return Some(forbidden_response("path outside allowed media root"));
                }
            }
        }
    } else if path == "/api/v1/upload" {
        let explicit_path = json::extract_str(body, "path")
            .or_else(|| req.header("X-File-Path").map(String::from));
        if let Some(p) = explicit_path {
            if resolve_jailed_upload_target(&p, allowed_roots).is_err() {
                return Some(forbidden_response("path outside allowed media root"));
            }
        } else {
            let fname = json::extract_str(body, "filename")
                .or_else(|| req.header("X-Filename").map(String::from))
                .or_else(|| req.query_param("filename"))
                .unwrap_or_default();
            if !fname.is_empty() && !fname.contains(['/', '\\', '\0']) && !fname.contains("..") {
                if let Some(root) = allowed_roots.first() {
                    let derived = root.join("uploads").join(&fname);
                    if resolve_jailed_upload_target(&derived.to_string_lossy(), allowed_roots)
                        .is_err()
                    {
                        return Some(forbidden_response("path outside allowed media root"));
                    }
                }
            }
        }
    }
    None
}

fn handle_connection(
    mut stream: TcpStream,
    state: &Arc<Mutex<MediaServer>>,
    allowed_roots: &[PathBuf],
) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));

    let req = {
        let mut reader = BufReader::new(&mut stream);
        match parse_http_request(&mut reader) {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(ParseError::Timeout) => {
                return write_http_response(
                    &mut stream,
                    HttpResponse::json(408, json_error_body("request timed out")),
                    None,
                    allowed_roots,
                );
            }
            Err(ParseError::HeadersTooLarge) => {
                return write_http_response(
                    &mut stream,
                    HttpResponse::json(431, json_error_body("request headers too large")),
                    None,
                    allowed_roots,
                );
            }
            Err(ParseError::BodyTooLarge) => {
                return write_http_response(
                    &mut stream,
                    HttpResponse::json(413, json_error_body("request body too large")),
                    None,
                    allowed_roots,
                );
            }
            Err(ParseError::MethodNotAllowed) => {
                return write_http_response(
                    &mut stream,
                    HttpResponse::json(405, json_error_body("method not allowed")),
                    None,
                    allowed_roots,
                );
            }
            Err(ParseError::BadRequest) => {
                return write_http_response(
                    &mut stream,
                    HttpResponse::bad_request("malformed HTTP request"),
                    None,
                    allowed_roots,
                );
            }
            Err(ParseError::Io(e)) => return Err(e),
        }
    };

    let range_hdr = req.header("Range").map(String::from);

    let resp = match state.lock() {
        Ok(mut guard) => {
            if req.method == Method::Post
                && req.path.trim_end_matches('/').eq_ignore_ascii_case("/Users/AuthenticateByName")
            {
                let mut fresh = [0u8; 32];
                if os_random_bytes(&mut fresh).is_ok() {
                    let _ = guard.catalog.seed_entropy(fresh);
                }
            }
            if let Some(rejected) = precheck_host_ingest_jail(&guard, &req, allowed_roots) {
                rejected
            } else {
                guard.handle(&req)
            }
        }
        Err(_) => {
            eprintln!("[sex-media-srv] media server state lock poisoned; failing closed");
            HttpResponse::service_unavailable("media server temporarily unavailable")
        }
    };

    write_http_response(&mut stream, resp, range_hdr.as_deref(), allowed_roots)
}

#[derive(Debug)]
enum ParseError {
    BadRequest,
    MethodNotAllowed,
    HeadersTooLarge,
    BodyTooLarge,
    Timeout,
    Io(io::Error),
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    max_len: usize,
) -> Result<Option<String>, ParseError> {
    let mut buf = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ParseError::Timeout);
            }
            Err(e) => return Err(ParseError::Io(e)),
        };
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len().saturating_add(take) > max_len {
                return Err(ParseError::HeadersTooLarge);
            }
            buf.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        } else {
            let len = available.len();
            if buf.len().saturating_add(len) > max_len {
                return Err(ParseError::HeadersTooLarge);
            }
            buf.extend_from_slice(available);
            reader.consume(len);
        }
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| ParseError::BadRequest)
}

fn parse_http_request<R: BufRead>(reader: &mut R) -> Result<Option<HttpRequest>, ParseError> {
    let Some(request_line) = read_line_bounded(reader, MAX_REQUEST_LINE_BYTES)? else {
        return Ok(None);
    };

    let mut parts = request_line.trim_end_matches(['\r', '\n']).split_whitespace();
    let Some(method_str) = parts.next() else {
        return Err(ParseError::BadRequest);
    };
    let Some(target) = parts.next() else {
        return Err(ParseError::BadRequest);
    };
    if target.is_empty() || !target.starts_with('/') {
        return Err(ParseError::BadRequest);
    }

    let method = match method_str {
        "GET" => Method::Get,
        "POST" => Method::Post,
        "PATCH" => Method::Patch,
        "PUT" => Method::Put,
        "DELETE" => Method::Delete,
        "HEAD" => Method::Head,
        _ => return Err(ParseError::MethodNotAllowed),
    };

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (String::from(p), String::from(q)),
        None => (String::from(target), String::new()),
    };

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut has_transfer_encoding = false;
    let mut total_header_bytes: usize = request_line.len();

    loop {
        let Some(line) = read_line_bounded(reader, MAX_HEADER_LINE_BYTES)? else {
            break;
        };
        total_header_bytes = total_header_bytes.saturating_add(line.len());
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
            return Err(ParseError::HeadersTooLarge);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err(ParseError::HeadersTooLarge);
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return Err(ParseError::BadRequest);
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() {
            return Err(ParseError::BadRequest);
        }
        if key.eq_ignore_ascii_case("Transfer-Encoding") {
            has_transfer_encoding = true;
        }
        if key.eq_ignore_ascii_case("Content-Length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParseError::BadRequest);
            }
            let parsed = val.parse::<usize>().map_err(|_| ParseError::BadRequest)?;
            if parsed > MAX_BODY_BYTES {
                return Err(ParseError::BodyTooLarge);
            }
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(ParseError::BadRequest);
                }
            }
            content_len = Some(parsed);
        }
        headers.push((String::from(key), String::from(val)));
    }
    if has_transfer_encoding && content_len.is_some() {
        return Err(ParseError::BadRequest);
    }

    let expected_len = content_len.unwrap_or(0);
    let mut body = Vec::with_capacity(expected_len.min(64 * 1024));
    if expected_len > 0 {
        let mut limited = reader.take(expected_len as u64);
        match limited.read_to_end(&mut body) {
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return Err(ParseError::Timeout);
            }
            Err(e) => return Err(ParseError::Io(e)),
        }
        if body.len() != expected_len {
            return Err(ParseError::BadRequest);
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
        now_epoch: now_epoch(),
    }))
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        206 => "Partial Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn write_safe_headers<W: Write>(stream: &mut W, headers: &[(String, String)]) -> io::Result<()> {
    for (k, v) in headers {
        if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) {
            continue;
        }
        write!(stream, "{}: {}\r\n", k, v)?;
    }
    Ok(())
}

fn write_json_response<W: Write>(
    stream: &mut W,
    status: u16,
    body: &str,
    headers: &[(String, String)],
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
        status,
        status_reason(status),
        body.len()
    )?;
    write_safe_headers(stream, headers)?;
    write!(stream, "\r\n")?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn format_stream_descriptor_json(desc: &StreamDescriptor) -> String {
    let mut j = JsonBuf::new();
    j.begin_object();
    match desc {
        StreamDescriptor::DirectFile(lend) => {
            j.field_str("stream", "direct_file");
            j.field_u64("inode", lend.inode);
            j.field_u64("size_bytes", lend.size_bytes);
        }
        StreamDescriptor::HlsSegment {
            segment_index,
            start_ms,
            duration_ms,
            hw_accel,
            remux_only,
            video_codec,
            audio_codec,
            target_height,
            target_bitrate_kbps,
            ..
        } => {
            j.field_str("stream", "hls_segment");
            j.field_u64("segment_index", *segment_index as u64);
            j.field_u64("start_ms", *start_ms);
            j.field_u64("duration_ms", *duration_ms);
            j.field_str("hw_accel", hw_accel.as_str());
            j.field_bool("remux_only", *remux_only);
            j.field_str("video_codec", video_codec);
            j.field_str("audio_codec", audio_codec);
            j.field_u64("target_height", *target_height as u64);
            j.field_u64("target_bitrate_kbps", *target_bitrate_kbps as u64);
        }
        StreamDescriptor::AudioTranscode {
            target_format,
            target_bitrate_kbps,
            ..
        } => {
            j.field_str("stream", "audio_transcode");
            j.field_str("target_format", target_format);
            j.field_u64("target_bitrate_kbps", *target_bitrate_kbps as u64);
        }
        StreamDescriptor::LiveIptv {
            lease_id,
            tuner_index,
            channel_id,
            ..
        } => {
            j.field_str("stream", "live_iptv");
            j.field_u64("lease_id", *lease_id);
            j.field_u64("tuner_index", *tuner_index as u64);
            j.field_str("channel_id", channel_id);
        }
    }
    j.end_object();
    j.into_string()
}

fn write_http_response<W: Write>(
    stream: &mut W,
    resp: HttpResponse,
    range_header: Option<&str>,
    allowed_roots: &[PathBuf],
) -> io::Result<()> {
    match resp.body {
        ResponseBody::Empty => {
            write!(
                stream,
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: 0\r\nConnection: close\r\n",
                resp.status,
                status_reason(resp.status),
                resp.content_type
            )?;
            write_safe_headers(stream, &resp.headers)?;
            write!(stream, "\r\n")?;
            stream.flush()
        }
        ResponseBody::Bytes(bytes) => {
            write!(
                stream,
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                resp.status,
                status_reason(resp.status),
                resp.content_type,
                bytes.len()
            )?;
            write_safe_headers(stream, &resp.headers)?;
            write!(stream, "\r\n")?;
            stream.write_all(&bytes)?;
            stream.flush()
        }
        ResponseBody::Stream(StreamDescriptor::DirectFile(lend)) => {
            let safe_path = match resolve_jailed_file(&lend.path, allowed_roots) {
                Ok(p) => p,
                Err(JailError::NotFound) => {
                    let body = json_error_body("media file unavailable");
                    return write_json_response(stream, 404, &body, &[]);
                }
                Err(_) => {
                    let body = json_error_body("access denied");
                    return write_json_response(stream, 403, &body, &[]);
                }
            };

            let Ok(mut file) = File::open(&safe_path) else {
                let body = json_error_body("media file unavailable");
                return write_json_response(stream, 404, &body, &[]);
            };
            let Ok(meta) = file.metadata() else {
                let body = json_error_body("media file unavailable");
                return write_json_response(stream, 404, &body, &[]);
            };
            if !meta.is_file() {
                let body = json_error_body("access denied");
                return write_json_response(stream, 403, &body, &[]);
            }

            let total = meta.len();
            let (start, end, partial) = parse_byte_range(range_header, total);
            let len = if total == 0 {
                0
            } else {
                end.saturating_sub(start).saturating_add(1).min(total)
            };
            let status = if partial { 206 } else { 200 };
            write!(
                stream,
                "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\n",
                status,
                status_reason(status),
                resp.content_type,
                len
            )?;
            if partial {
                write!(stream, "Content-Range: bytes {}-{}/{}\r\n", start, end, total)?;
            }
            write_safe_headers(stream, &resp.headers)?;
            write!(stream, "Connection: close\r\n\r\n")?;
            if len > 0 {
                let _ = file.seek(SeekFrom::Start(start));
                let mut limited = file.take(len);
                let _ = io::copy(&mut limited, stream);
            }
            stream.flush()
        }
        ResponseBody::Stream(other) => {
            let body = format_stream_descriptor_json(&other);
            write_json_response(stream, 200, &body, &resp.headers)
        }
    }
}

fn parse_byte_range(range: Option<&str>, total: u64) -> (u64, u64, bool) {
    if total == 0 {
        return (0, 0, false);
    }
    let Some(r) = range.and_then(|s| s.strip_prefix("bytes=")) else {
        return (0, total - 1, false);
    };
    let Some((s_str, e_str)) = r.split_once('-') else {
        return (0, total - 1, false);
    };
    let start = s_str.trim().parse::<u64>().unwrap_or(0).min(total - 1);
    let end = e_str
        .trim()
        .parse::<u64>()
        .unwrap_or(total - 1)
        .min(total - 1)
        .max(start);
    (start, end, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_media_srv::catalog::FileLendRef;
    use std::io::Cursor;

    fn make_temp_dir(label: &str) -> PathBuf {
        let mut r = [0u8; 8];
        os_random_bytes(&mut r).expect("os entropy");
        let dir = env::temp_dir().join(format!(
            "sex-media-srv-test-{}-{}",
            label,
            hex_encode_lower(&r)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn default_bind_is_loopback_and_external_requires_opt_in() {
        let cfg = CliArgs::default();
        assert_eq!(cfg.bind, "127.0.0.1:8096");
        assert!(!cfg.allow_external);
        assert!(validate_bind_address("127.0.0.1:8096", false).is_ok());
        assert!(validate_bind_address("[::1]:8096", false).is_ok());
        assert!(validate_bind_address("localhost:8096", false).is_ok());
        assert!(validate_bind_address("0.0.0.0:8096", false).is_err());
        assert!(validate_bind_address("192.168.1.50:8096", false).is_err());
        assert!(validate_bind_address("0.0.0.0:8096", true).is_ok());
    }

    #[test]
    fn admin_password_never_uses_hardcoded_default() {
        let (pw1, gen1) = resolve_admin_password(None).expect("generated pw 1");
        let (pw2, gen2) = resolve_admin_password(None).expect("generated pw 2");
        assert!(gen1 && gen2);
        assert_ne!(pw1, "sexos");
        assert_ne!(pw1, pw2);
        assert_eq!(pw1.len(), 48);

        let (env_pw, gen3) = resolve_admin_password(Some("custom-strong-pw")).expect("env pw");
        assert!(!gen3);
        assert_eq!(env_pw, "custom-strong-pw");
    }

    #[test]
    fn direct_file_jail_blocks_outside_and_symlink_escape() {
        let base = make_temp_dir("jail");
        let root_dir = base.join("media");
        let outside_dir = base.join("outside");
        fs::create_dir_all(&root_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let legit = root_dir.join("book.epub");
        let secret = outside_dir.join("secret.txt");
        fs::write(&legit, b"HELLO-BOOK").unwrap();
        fs::write(&secret, b"TOP-SECRET-HOST-FILE").unwrap();

        let escape_link = root_dir.join("escape.epub");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret, &escape_link).unwrap();

        let canon_roots = canonicalize_media_roots(&[root_dir.clone()]).unwrap();

        // Legitimate file inside root succeeds and streams content
        assert!(resolve_jailed_file(legit.to_str().unwrap(), &canon_roots).is_ok());
        let mut ok_out = Vec::new();
        let ok_resp = HttpResponse::stream(
            "application/epub+zip",
            StreamDescriptor::DirectFile(FileLendRef::new(
                1,
                10,
                "application/epub+zip",
                legit.to_string_lossy().into_owned(),
            )),
        );
        write_http_response(&mut ok_out, ok_resp, None, &canon_roots).unwrap();
        let ok_str = String::from_utf8(ok_out).unwrap();
        assert!(ok_str.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ok_str.ends_with("HELLO-BOOK"));

        // Direct outside file read is blocked (403, no secret leaked)
        assert_eq!(
            resolve_jailed_file(secret.to_str().unwrap(), &canon_roots),
            Err(JailError::EscapesRoot)
        );
        let mut out_outside = Vec::new();
        let bad_resp = HttpResponse::stream(
            "application/epub+zip",
            StreamDescriptor::DirectFile(FileLendRef::new(
                2,
                20,
                "application/epub+zip",
                secret.to_string_lossy().into_owned(),
            )),
        );
        write_http_response(&mut out_outside, bad_resp, None, &canon_roots).unwrap();
        let s_out = String::from_utf8(out_outside).unwrap();
        assert!(s_out.starts_with("HTTP/1.1 403 Forbidden\r\n"));
        assert!(!s_out.contains("TOP-SECRET-HOST-FILE"));
        assert!(!s_out.contains("secret.txt"));

        // Symlink inside root escaping outside root is blocked (403, no secret leaked)
        #[cfg(unix)]
        {
            assert_eq!(
                resolve_jailed_file(escape_link.to_str().unwrap(), &canon_roots),
                Err(JailError::EscapesRoot)
            );
            let mut out_sym = Vec::new();
            let sym_resp = HttpResponse::stream(
                "application/epub+zip",
                StreamDescriptor::DirectFile(FileLendRef::new(
                    3,
                    20,
                    "application/epub+zip",
                    escape_link.to_string_lossy().into_owned(),
                )),
            );
            write_http_response(&mut out_sym, sym_resp, None, &canon_roots).unwrap();
            let s_sym = String::from_utf8(out_sym).unwrap();
            assert!(s_sym.starts_with("HTTP/1.1 403 Forbidden\r\n"));
            assert!(!s_sym.contains("TOP-SECRET-HOST-FILE"));
        }

        // Empty allowed_roots fails closed even for real files
        assert_eq!(
            resolve_jailed_file(legit.to_str().unwrap(), &[]),
            Err(JailError::NoRoots)
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn direct_file_error_escapes_json_and_never_leaks_host_path() {
        let base = make_temp_dir("json-esc");
        let canon_roots = canonicalize_media_roots(&[base.clone()]).unwrap();
        let malicious_path = format!(
            "{}/missing\"injected\":\"pwned\\n.epub",
            canon_roots[0].display()
        );

        let mut out = Vec::new();
        let resp = HttpResponse::stream(
            "application/epub+zip",
            StreamDescriptor::DirectFile(FileLendRef::new(
                9,
                123,
                "application/epub+zip",
                malicious_path.clone(),
            )),
        );
        write_http_response(&mut out, resp, None, &canon_roots).unwrap();
        let raw = String::from_utf8(out).unwrap();
        assert!(!raw.starts_with("HTTP/1.1 200"));
        assert!(!raw.contains("pwned"));
        assert!(!raw.contains(&canon_roots[0].to_string_lossy().as_ref()));
        let (_, body) = raw.split_once("\r\n\r\n").unwrap();
        assert!(json::extract_str(body, "error").is_some());
        assert_eq!(json::extract_str(body, "injected"), None);

        // Non-DirectFile stream descriptor fallback also produces valid JSON without raw host paths
        let mut out2 = Vec::new();
        let transcode_resp = HttpResponse::stream(
            "audio/ogg",
            StreamDescriptor::AudioTranscode {
                source: FileLendRef::new(10, 500, "audio/flac", "/secret/host/\"quoted\".flac"),
                target_format: String::from("opus\"evil"),
                target_bitrate_kbps: 128,
            },
        );
        write_http_response(&mut out2, transcode_resp, None, &canon_roots).unwrap();
        let raw2 = String::from_utf8(out2).unwrap();
        let (_, body2) = raw2.split_once("\r\n\r\n").unwrap();
        assert!(!body2.contains("/secret/host"));
        assert_eq!(
            json::extract_str(body2, "target_format").as_deref(),
            Some("opus\"evil")
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn http_parser_enforces_header_body_and_method_bounds() {
        // 1. Oversized request line -> HeadersTooLarge
        let long_req = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_REQUEST_LINE_BYTES + 16));
        let mut cur = Cursor::new(long_req.into_bytes());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::HeadersTooLarge)
        ));

        // 2. Too many headers -> HeadersTooLarge
        let mut many_hdrs = String::from("GET /System/Info/Public HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            many_hdrs.push_str(&format!("X-H-{}: v\r\n", i));
        }
        many_hdrs.push_str("\r\n");
        let mut cur = Cursor::new(many_hdrs.into_bytes());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::HeadersTooLarge)
        ));

        // 3. Oversized Content-Length -> BodyTooLarge
        let big_body = format!(
            "POST /api/v1/upload HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let mut cur = Cursor::new(big_body.into_bytes());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::BodyTooLarge)
        ));

        // 4. Conflicting duplicate Content-Length -> BadRequest
        let dup_cl = b"POST /api/v1/upload HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 8\r\n\r\nabcd";
        let mut cur = Cursor::new(dup_cl.as_slice());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::BadRequest)
        ));

        // 5. Unknown HTTP method -> MethodNotAllowed
        let bad_method = b"TRACE /System/Info/Public HTTP/1.1\r\n\r\n";
        let mut cur = Cursor::new(bad_method.as_slice());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::MethodNotAllowed)
        ));

        // 6. Transfer-Encoding + Content-Length smuggling attempt -> BadRequest
        let cl_te = b"POST /api/v1/upload HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\nabcd";
        let mut cur = Cursor::new(cl_te.as_slice());
        assert!(matches!(
            parse_http_request(&mut cur),
            Err(ParseError::BadRequest)
        ));
    }

    #[test]
    fn end_to_end_tcp_auth_symlink_escape_and_poisoned_lock_recovery() {
        let base = make_temp_dir("e2e");
        let root_dir = base.join("media");
        let outside_dir = base.join("outside");
        fs::create_dir_all(&root_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let legit = root_dir.join("dune.epub");
        let secret = outside_dir.join("host_secret.epub");
        fs::write(&legit, b"LEGIT-EPUB-BYTES").unwrap();
        fs::write(&secret, b"HOST-SECRET-BYTES").unwrap();

        let escape_link = root_dir.join("escape.epub");
        let dir_escape_link = root_dir.join("sub");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&secret, &escape_link).unwrap();
            std::os::unix::fs::symlink(&outside_dir, &dir_escape_link).unwrap();
        }

        let canon_roots = canonicalize_media_roots(&[root_dir.clone()]).unwrap();
        #[cfg(unix)]
        {
            // Directory symlink upload escape rejected
            let via_dir_sym = dir_escape_link.join("new_book.epub");
            assert_eq!(
                resolve_jailed_upload_target(via_dir_sym.to_str().unwrap(), &canon_roots),
                Err(JailError::EscapesRoot)
            );
        }

        let mut srv = MediaServer::new(ServerConfig::default(), 1);
        let mut seed = [0u8; 32];
        os_random_bytes(&mut seed).unwrap();
        assert!(srv.catalog.seed_entropy(seed));
        srv.catalog.add_user("admin", "e2e-strong-pw!", true);
        srv.ingest.set_allowed_roots(
            canon_roots
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
        );

        let state = Arc::new(Mutex::new(srv));
        let roots = Arc::new(canon_roots.clone());

        let send_raw = |raw_req: &str| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let st = Arc::clone(&state);
            let rts = Arc::clone(&roots);
            let h = thread::spawn(move || {
                let (sock, _) = listener.accept().unwrap();
                let _ = handle_connection(sock, &st, &rts);
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(raw_req.as_bytes()).unwrap();
            client.shutdown(std::net::Shutdown::Write).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            h.join().unwrap();
            resp
        };

        // 1. Unauthenticated ingest attempt -> 401
        let payload = r#"{"filename":"a.epub","path":"/etc/passwd","category":"book"}"#;
        let r_unauth = send_raw(&format!(
            "POST /api/v1/upload HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        ));
        assert!(r_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{}", r_unauth);

        // 2. Authenticate via Jellyfin endpoint to get 256-bit token
        let login_body = r#"{"Username":"admin","Pw":"e2e-strong-pw!"}"#;
        let r_login = send_raw(&format!(
            "POST /Users/AuthenticateByName HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            login_body.len(),
            login_body
        ));
        assert!(r_login.starts_with("HTTP/1.1 200 OK\r\n"), "{}", r_login);
        let (_, login_json) = r_login.split_once("\r\n\r\n").unwrap();
        let tok = json::extract_str(login_json, "AccessToken").expect("token");
        assert_eq!(tok.len(), "sexos-tok-".len() + 64);

        // 3. Authenticated admin symlink escape via CoW-reflink -> 403 Forbidden
        #[cfg(unix)]
        {
            let cow_evil = format!(
                r#"{{"dest_path":"{}","category":"book","size_bytes":17}}"#,
                escape_link.display()
            );
            let r_sym = send_raw(&format!(
                "POST /api/v1/ingest/cow-reflink HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                tok,
                cow_evil.len(),
                cow_evil
            ));
            assert!(r_sym.starts_with("HTTP/1.1 403 Forbidden\r\n"), "{}", r_sym);
        }

        // 4. Authenticated admin legitimate CoW-reflink -> 201, then authenticated download -> 200, unauth download -> 401
        let canon_legit = fs::canonicalize(&legit).unwrap();
        let cow_ok = format!(
            r#"{{"dest_path":"{}","category":"book","size_bytes":16}}"#,
            canon_legit.display()
        );
        let r_ok = send_raw(&format!(
            "POST /api/v1/ingest/cow-reflink HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            tok,
            cow_ok.len(),
            cow_ok
        ));
        assert!(r_ok.starts_with("HTTP/1.1 201 Created\r\n"), "{}", r_ok);
        let (_, ok_json) = r_ok.split_once("\r\n\r\n").unwrap();
        let item_id = json::extract_u64(ok_json, "item_id").expect("item_id");

        let r_dl_unauth = send_raw(&format!("GET /opds/v2/download/{} HTTP/1.1\r\n\r\n", item_id));
        assert!(r_dl_unauth.starts_with("HTTP/1.1 401 Unauthorized\r\n"));

        let r_dl_ok = send_raw(&format!(
            "GET /opds/v2/download/{} HTTP/1.1\r\nAuthorization: Bearer {}\r\n\r\n",
            item_id, tok
        ));
        assert!(r_dl_ok.starts_with("HTTP/1.1 200 OK\r\n"), "{}", r_dl_ok);
        assert!(r_dl_ok.ends_with("LEGIT-EPUB-BYTES"));

        // 5. Poisoned mutex fails closed with 503 instead of panicking worker
        let st_poison = Arc::clone(&state);
        let _ = thread::spawn(move || {
            let _g = st_poison.lock().unwrap();
            panic!("simulated worker panic to poison mutex");
        })
        .join();
        let r_poison = send_raw("GET /System/Info/Public HTTP/1.1\r\n\r\n");
        assert!(
            r_poison.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "{}",
            r_poison
        );

        let _ = fs::remove_dir_all(&base);
    }
}
