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
#[cfg(target_os = "hermit")]
use sex_std as _;
use sex_media_srv::ingest::ScanEntry;
use sex_media_srv::MediaServer;
use std::collections::hash_map::DefaultHasher;
use std::env;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADER_LINES: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

struct CliArgs {
    bind: String,
    base_url: Option<String>,
    server_name: String,
    hw_accel: HwAccelBackend,
    tuners: u32,
    media_dirs: Vec<PathBuf>,
    m3u_path: Option<PathBuf>,
    xmltv_path: Option<PathBuf>,
    auth_token: Option<String>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            bind: String::from("0.0.0.0:8096"),
            base_url: None,
            server_name: String::from("Brootlite / Qupid Media Cloud"),
            hw_accel: HwAccelBackend::IntelQuickSyncVaapi,
            tuners: 4,
            media_dirs: Vec::new(),
            m3u_path: None,
            xmltv_path: None,
            auth_token: env::var("SEX_MEDIA_AUTH_TOKEN").ok().filter(|s| !s.is_empty()),
        }
    }
}

fn parse_args() -> CliArgs {
    let mut cfg = CliArgs::default();
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--bind" => {
                if let Some(v) = it.next() {
                    cfg.bind = v;
                }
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
            "--auth-token" => {
                cfg.auth_token = it.next().filter(|s| !s.is_empty());
            }
            _ => {}
        }
    }
    cfg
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

fn collect_scan_entries(dir: &Path, out: &mut Vec<ScanEntry>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            collect_scan_entries(&path, out);
        } else if meta.is_file() {
            let mut header_bytes = vec![0u8; 4096.min(meta.len() as usize)];
            if !header_bytes.is_empty() {
                if let Ok(mut f) = File::open(&path) {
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
                path: path.to_string_lossy().into_owned(),
                inode: stable_inode(&path),
                size_bytes: meta.len(),
                header_bytes,
                mtime_epoch,
            });
        }
    }
}

fn main() -> io::Result<()> {
    let args = parse_args();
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
    srv.catalog.add_user("admin", "sexos", true);

    if let Some(m3u) = &args.m3u_path {
        if let Ok(text) = fs::read_to_string(m3u) {
            let n = srv.iptv.load_m3u(&text);
            srv.sync_iptv_to_catalog();
            eprintln!("[sex-media-srv] loaded {} IPTV channels from {}", n, m3u.display());
        }
    }
    if let Some(xmltv) = &args.xmltv_path {
        if let Ok(xml) = fs::read_to_string(xmltv) {
            let n = srv.iptv.load_xmltv(&xml);
            eprintln!("[sex-media-srv] indexed {} XMLTV programmes from {}", n, xmltv.display());
        }
    }
    for dir in &args.media_dirs {
        let mut entries = Vec::new();
        collect_scan_entries(dir, &mut entries);
        let report = srv.ingest.scan_entries(&mut srv.catalog, &entries, now_epoch());
        eprintln!(
            "[sex-media-srv] scanned {}: {} indexed, {} skipped, {} unsupported",
            dir.display(),
            report.indexed,
            report.skipped_existing,
            report.unsupported
        );
    }

    let canonical_media_roots: Arc<Vec<PathBuf>> = Arc::new(
        args.media_dirs
            .iter()
            .filter_map(|d| fs::canonicalize(d).ok())
            .collect(),
    );
    let require_ingest_auth = args.auth_token.is_some() || !is_loopback_bind(&args.bind);
    let expected_auth_token = Arc::new(args.auth_token.clone());

    let state = Arc::new(Mutex::new(srv));

    // Background DVR state-machine & stale-session reaper thread.
    {
        let bg = Arc::clone(&state);
        thread::spawn(move || loop {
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
            Ok(sock) => {
                let st = Arc::clone(&state);
                let roots = Arc::clone(&canonical_media_roots);
                let tok = Arc::clone(&expected_auth_token);
                thread::spawn(move || {
                    let _ = handle_connection(sock, &st, &roots, require_ingest_auth, tok.as_deref());
                });
            }
            Err(e) => {
                eprintln!("[sex-media-srv] accept error: {}", e);
            }
        }
    }
    Ok(())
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

fn is_valid_direct_file_path(path: &str, allowed_roots: &[PathBuf]) -> Option<PathBuf> {
    if allowed_roots.is_empty() {
        return None;
    }
    let canon = fs::canonicalize(path).ok()?;
    if allowed_roots.iter().any(|root| canon.starts_with(root)) {
        Some(canon)
    } else {
        None
    }
}

fn handle_connection(
    mut stream: TcpStream,
    state: &Arc<Mutex<MediaServer>>,
    allowed_roots: &[PathBuf],
    require_ingest_auth: bool,
    expected_auth_token: Option<&str>,
) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let req = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(err_resp) => {
            return write_http_response(&mut stream, err_resp, None, allowed_roots);
        }
    };
    let range_hdr = req.header("Range").map(String::from);

    let clean_path = req.path.trim_end_matches('/');
    if require_ingest_auth
        && req.method == Method::Post
        && (clean_path == "/api/v1/upload" || clean_path == "/api/v1/ingest/cow-reflink")
    {
        let presented = req.auth_token();
        let authorized = match (expected_auth_token, presented.as_deref()) {
            (Some(exp), Some(act)) => constant_time_eq(exp.as_bytes(), act.as_bytes()),
            _ => false,
        };
        if !authorized {
            return write_http_response(
                &mut stream,
                HttpResponse::unauthorized("authentication required for ingest"),
                None,
                allowed_roots,
            );
        }
    }

    let resp = {
        let mut guard = state.lock().expect("media server lock poisoned");
        guard.handle(&req)
    };

    write_http_response(&mut stream, resp, range_hdr.as_deref(), allowed_roots)
}

fn parse_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpResponse> {
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(HttpResponse::json(431, "{\"error\":\"headers too large\"}".into()));
            }
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(HttpResponse::json(431, "{\"error\":\"headers too large\"}".into()));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(HttpResponse::bad_request("incomplete HTTP request"));
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(HttpResponse::bad_request("HTTP read error"));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| HttpResponse::bad_request("non-UTF8 HTTP headers"))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().ok_or_else(|| HttpResponse::bad_request("missing request line"))?;

    let mut parts = request_line.split_whitespace();
    let method_str = parts.next().ok_or_else(|| HttpResponse::bad_request("missing method"))?;
    let target = parts.next().ok_or_else(|| HttpResponse::bad_request("missing target"))?;

    let method = match method_str {
        "GET" => Method::Get,
        "POST" => Method::Post,
        "PATCH" => Method::Patch,
        "PUT" => Method::Put,
        "DELETE" => Method::Delete,
        "HEAD" => Method::Head,
        _ => Method::Get,
    };

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (String::from(p), String::from(q)),
        None => (String::from(target), String::new()),
    };

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    for (idx, line) in lines.enumerate() {
        if idx >= MAX_HTTP_HEADER_LINES {
            return Err(HttpResponse::json(431, "{\"error\":\"too many headers\"}".into()));
        }
        let (k, v) = line
            .split_once(':')
            .ok_or_else(|| HttpResponse::bad_request("malformed header"))?;
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() || key.contains(' ') {
            return Err(HttpResponse::bad_request("invalid header name"));
        }
        if key.eq_ignore_ascii_case("Transfer-Encoding") {
            return Err(HttpResponse::json(501, "{\"error\":\"Transfer-Encoding not supported\"}".into()));
        }
        if key.eq_ignore_ascii_case("Content-Length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpResponse::bad_request("invalid Content-Length"));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| HttpResponse::json(413, "{\"error\":\"Content-Length overflow\"}".into()))?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpResponse::bad_request("conflicting Content-Length"));
                }
            }
            if parsed > MAX_HTTP_BODY_BYTES {
                return Err(HttpResponse::json(413, "{\"error\":\"Payload Too Large\"}".into()));
            }
            content_len = Some(parsed);
        }
        headers.push((String::from(key), String::from(val)));
    }

    let target_len = content_len.unwrap_or(0);
    let mut body = Vec::with_capacity(target_len.min(64 * 1024));
    let tail = &buf[header_end + 4..];
    if tail.len() >= target_len {
        body.extend_from_slice(&tail[..target_len]);
    } else {
        body.extend_from_slice(tail);
        while body.len() < target_len {
            let need = (target_len - body.len()).min(tmp.len());
            match stream.read(&mut tmp[..need]) {
                Ok(0) => return Err(HttpResponse::bad_request("truncated request body")),
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(HttpResponse::bad_request("request body read error")),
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
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn write_http_response(
    stream: &mut TcpStream,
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
            for (k, v) in &resp.headers {
                write!(stream, "{}: {}\r\n", k, v)?;
            }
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
            for (k, v) in &resp.headers {
                write!(stream, "{}: {}\r\n", k, v)?;
            }
            write!(stream, "\r\n")?;
            stream.write_all(&bytes)?;
            stream.flush()
        }
        ResponseBody::Stream(StreamDescriptor::DirectFile(lend)) => {
            if let Some(canon_path) = is_valid_direct_file_path(&lend.path, allowed_roots) {
                if let Ok(mut file) = File::open(&canon_path) {
                    let total = file.metadata().map(|m| m.len()).unwrap_or(lend.size_bytes);
                    let (start, end, partial) = parse_byte_range(range_header, total);
                    let len = end.saturating_sub(start).saturating_add(1).min(total);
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
                    for (k, v) in &resp.headers {
                        write!(stream, "{}: {}\r\n", k, v)?;
                    }
                    write!(stream, "Connection: close\r\n\r\n")?;
                    let _ = file.seek(SeekFrom::Start(start));
                    let mut limited = file.take(len);
                    let _ = io::copy(&mut limited, stream);
                    return stream.flush();
                }
            }
            let body = b"{\"error\":\"file outside configured media root or unavailable\"}";
            write!(
                stream,
                "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )?;
            stream.write_all(body)?;
            stream.flush()
        }
        ResponseBody::Stream(other) => {
            let body = format!("{{\"stream_descriptor\":\"{:?}\"}}", other);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                body.len()
            )?;
            for (k, v) in &resp.headers {
                write!(stream, "{}: {}\r\n", k, v)?;
            }
            write!(stream, "\r\n{}", body)?;
            stream.flush()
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

    #[test]
    fn direct_file_streaming_rejects_paths_outside_configured_media_roots() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("sex-media-root-{nanos}"));
        let outside = std::env::temp_dir().join(format!("sex-media-outside-{nanos}.txt"));
        fs::create_dir_all(&root).unwrap();
        let inside_file = root.join("book.epub");
        fs::write(&inside_file, b"EPUB_DATA").unwrap();
        fs::write(&outside, b"SECRET_OUTSIDE").unwrap();

        let canon_root = fs::canonicalize(&root).unwrap();
        assert!(is_valid_direct_file_path(inside_file.to_str().unwrap(), &[canon_root.clone()]).is_some());
        assert!(is_valid_direct_file_path(outside.to_str().unwrap(), &[canon_root.clone()]).is_none());
        assert!(is_valid_direct_file_path(inside_file.to_str().unwrap(), &[]).is_none());

        // Verify write_http_response returns 403 Forbidden for outside DirectFile
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let outside_str = outside.to_string_lossy().into_owned();
        let h = thread::spawn(move || {
            let (mut srv_sock, _) = listener.accept().unwrap();
            let resp = HttpResponse::stream(
                "application/epub+zip",
                StreamDescriptor::DirectFile(FileLendRef::new(1, 14, "application/epub+zip", outside_str)),
            );
            write_http_response(&mut srv_sock, resp, None, &[canon_root]).unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        h.join().unwrap();
        assert!(raw.starts_with("HTTP/1.1 403 Forbidden"));
        assert!(!raw.contains("SECRET_OUTSIDE"));

        let _ = fs::remove_file(&outside);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn http_framing_rejects_transfer_encoding_and_signed_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_thread = thread::spawn(move || {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                let res = parse_http_request(&mut sock);
                assert!(res.is_err());
                let err_resp = res.unwrap_err();
                write_http_response(&mut sock, err_resp, None, &[]).unwrap();
            }
        });

        let mut c1 = TcpStream::connect(addr).unwrap();
        c1.write_all(b"POST /api/v1/upload HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello").unwrap();
        let mut r1 = String::new();
        c1.read_to_string(&mut r1).unwrap();
        assert!(r1.starts_with("HTTP/1.1 400 Bad Request"), "got: {r1}");

        let mut c2 = TcpStream::connect(addr).unwrap();
        c2.write_all(b"POST /api/v1/upload HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n").unwrap();
        let mut r2 = String::new();
        c2.read_to_string(&mut r2).unwrap();
        assert!(r2.starts_with("HTTP/1.1 501 Not Implemented"), "got: {r2}");

        srv_thread.join().unwrap();
    }
}
