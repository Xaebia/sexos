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
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct CliArgs {
    bind: String,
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
            bind: String::from("0.0.0.0:8096"),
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
                thread::spawn(move || {
                    let _ = handle_connection(sock, &st);
                });
            }
            Err(e) => {
                eprintln!("[sex-media-srv] accept error: {}", e);
            }
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &Arc<Mutex<MediaServer>>) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let Some(req) = parse_http_request(&mut stream)? else {
        return Ok(());
    };
    let range_hdr = req.header("Range").map(String::from);

    let resp = {
        let mut guard = state.lock().expect("media server lock poisoned");
        guard.handle(&req)
    };

    write_http_response(&mut stream, resp, range_hdr.as_deref())
}

fn parse_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }

    let mut parts = request_line.trim_end_matches(['\r', '\n']).split_whitespace();
    let Some(method_str) = parts.next() else {
        return Ok(None);
    };
    let Some(target) = parts.next() else {
        return Ok(None);
    };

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
    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("Content-Length") {
                content_len = val.parse::<usize>().unwrap_or(0).min(64 * 1024 * 1024);
            }
            headers.push((String::from(key), String::from(val)));
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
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
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    resp: HttpResponse,
    range_header: Option<&str>,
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
            if let Ok(mut file) = File::open(&lend.path) {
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
                stream.flush()
            } else {
                let body = format!(
                    "{{\"stream\":\"direct_file\",\"path\":\"{}\",\"inode\":{},\"size_bytes\":{}}}",
                    lend.path, lend.inode, lend.size_bytes
                );
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                stream.flush()
            }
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
