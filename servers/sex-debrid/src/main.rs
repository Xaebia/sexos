// SPDX-License-Identifier: GPL-3.0-only
//! `sex-debrid`: Ultra-light pure-Rust local Debrid HTTP daemon.
//!
//! Serves:
//! - Real-Debrid v1.0 REST API (`/rest/1.0/*`) for RoxxyHub, Torrentio, Comet, MediaFusion
//! - TorBox v1 & AllDebrid v4 compatibility shims (`/v1/api/torrents/*`, `/v4/*`)
//! - Stremio v3 Addon endpoints (`/stremio/{token}/manifest.json`, `/stremio/{token}/stream/...`)
//! - Direct HTTP `206 Partial Content` byte-range streaming (`/stream/{token}/{filename}`)
//! - Embedded zero-CDN frosted-glass dark-mode WebUI (`/`)

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sex_debrid::aggregator::{FetchTask, TorznabIndexer, UpstreamAddon};
use sex_debrid::guard::VpnTunnelState;
use sex_debrid::http::{percent_decode, HttpMethod, HttpRequest, HttpResponse};
use sex_debrid::{DebridConfig, DebridEngine};

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliArgs {
    bind: String,
    cache_dir: PathBuf,
    api_key: String,
    public_url: String,
    vpn_strict: bool,
    vpn_up: bool,
    quota_gib: u64,
    library_dir: String,
    upstream_addons: Vec<UpstreamAddon>,
    torznab_indexers: Vec<TorznabIndexer>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            bind: String::from("0.0.0.0:8099"),
            cache_dir: PathBuf::from("/srv/debrid"),
            api_key: String::from("sexos-local-debrid-key"),
            public_url: String::from("http://127.0.0.1:8099"),
            vpn_strict: false,
            vpn_up: false,
            quota_gib: 50,
            library_dir: String::from("/srv/media"),
            upstream_addons: Vec::new(),
            torznab_indexers: Vec::new(),
        }
    }
}

fn parse_addon_spec(spec: &str) -> Result<UpstreamAddon, String> {
    if let Some((name, url)) = spec.split_once('=') {
        if url.starts_with("http://") || url.starts_with("https://") {
            return Ok(UpstreamAddon::new(name.trim(), url.trim()));
        }
    }
    if spec.starts_with("http://") || spec.starts_with("https://") {
        let host = spec
            .split("://")
            .nth(1)
            .unwrap_or("addon")
            .split('/')
            .next()
            .unwrap_or("addon");
        return Ok(UpstreamAddon::new(host, spec.trim()));
    }
    Err(format!(
        "invalid --upstream-addon '{}': expected name=http(s)://url or http(s)://url",
        spec
    ))
}

fn parse_torznab_spec(spec: &str) -> Result<TorznabIndexer, String> {
    let (name, rest) = spec
        .split_once('=')
        .ok_or_else(|| format!("invalid --torznab '{}': expected name=url|apikey", spec))?;
    let (url, key) = rest.split_once('|').unwrap_or((rest, ""));
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(format!("invalid --torznab url '{}'", url));
    }
    Ok(TorznabIndexer::new(name.trim(), url.trim(), key.trim()))
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = iter.into_iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--bind" => {
                args.bind = it.next().ok_or("--bind requires a value")?;
            }
            "--cache-dir" => {
                args.cache_dir = PathBuf::from(it.next().ok_or("--cache-dir requires a value")?);
            }
            "--api-key" => {
                args.api_key = it.next().ok_or("--api-key requires a value")?;
            }
            "--public-url" => {
                args.public_url = it.next().ok_or("--public-url requires a value")?;
            }
            "--library-dir" => {
                args.library_dir = it.next().ok_or("--library-dir requires a value")?;
            }
            "--quota-gib" => {
                let raw = it.next().ok_or("--quota-gib requires a value")?;
                args.quota_gib = raw.parse().map_err(|_| "invalid --quota-gib value")?;
            }
            "--vpn-strict" => {
                args.vpn_strict = true;
            }
            "--vpn-up" => {
                args.vpn_up = true;
            }
            "--upstream-addon" => {
                let spec = it.next().ok_or("--upstream-addon requires a value")?;
                args.upstream_addons.push(parse_addon_spec(&spec)?);
            }
            "--torznab" => {
                let spec = it.next().ok_or("--torznab requires a value")?;
                args.torznab_indexers.push(parse_torznab_spec(&spec)?);
            }
            "--help" | "-h" => {
                return Err(String::from(
                    "Usage: sex-debrid [--bind 0.0.0.0:8099] [--cache-dir /srv/debrid] [--api-key <token>] [--public-url http://debrid.zima.lan:8099] [--vpn-strict] [--vpn-up] [--quota-gib 50] [--library-dir /srv/media] [--upstream-addon name=https://...] [--torznab name=http://.../api|apikey]",
                ));
            }
            other => return Err(format!("unknown argument: {}", other)),
        }
    }
    Ok(args)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn build_engine(args: &CliArgs) -> DebridEngine {
    let cfg = DebridConfig {
        public_url: args.public_url.clone(),
        cache_quota_bytes: args.quota_gib.saturating_mul(1024 * 1024 * 1024),
        library_root: args.library_dir.clone(),
        vpn_strict: args.vpn_strict,
        default_api_key: args.api_key.clone(),
        username: String::from("sexos_local"),
        email: String::from("debrid@sexos.local"),
    };
    let mut engine = DebridEngine::new(cfg);
    if args.vpn_up {
        engine.vpn.set_state(VpnTunnelState::Up {
            interface: String::from("wg0"),
            exit_ip: String::from("10.64.0.1"),
        });
    }
    for addon in &args.upstream_addons {
        engine.add_upstream_addon(addon.clone());
    }
    for idx in &args.torznab_indexers {
        engine.add_torznab_indexer(idx.clone());
    }
    engine
}

fn read_http_request(stream: &TcpStream) -> Option<HttpRequest> {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let mut parts = req_line.trim().split_whitespace();
    let method = HttpMethod::parse(parts.next()?);
    let target = parts.next()?;

    let mut req = HttpRequest::new(method, target);
    let mut content_length: usize = 0;

    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse().unwrap_or(0);
            }
            req.headers.push((key.to_string(), val.to_string()));
        }
    }

    if content_length > 0 {
        // Bound single request body to 32 MiB (plenty for .torrent uploads).
        let capped = content_length.min(32 * 1024 * 1024);
        let mut body = vec![0u8; capped];
        if reader.read_exact(&mut body).is_ok() {
            req.body = body;
        }
    }

    Some(req)
}

fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<DebridEngine>>,
    cache_dir: PathBuf,
) {
    let Some(req) = read_http_request(&stream) else {
        return;
    };

    // Direct byte-range streaming route: serve actual file bytes from `--cache-dir`!
    if matches!(req.method, HttpMethod::Get | HttpMethod::Head) {
        if let Some(rest) = req.path.strip_prefix("/stream/") {
            let token = rest.split('/').next().unwrap_or("");
            let range_hdr = req.header("range").map(|s| s.to_string());
            let plan_res = {
                let mut guard = engine.lock().unwrap();
                guard.plan_stream_request(token, range_hdr.as_deref(), now_ms())
            };
            match plan_res {
                Ok((target, plan)) => {
                    serve_stream_range(
                        &mut stream,
                        &cache_dir,
                        &target,
                        &plan,
                        req.method == HttpMethod::Head,
                    );
                    return;
                }
                Err(resp) => {
                    let _ = stream.write_all(&resp.to_http1_bytes());
                    return;
                }
            }
        }
    }

    // Aggregated Stremio stream route: fans out to configured upstream addons &
    // Torznab indexers concurrently when external mirror sources are configured.
    if req.method == HttpMethod::Get {
        if let Some((token, media_type, item_id)) = parse_stremio_stream_route(&req.path) {
            let fanout = {
                let guard = engine.lock().unwrap();
                if guard.has_external_mirror_sources() {
                    if let Err(e) = guard.auth.authenticate_token(&token, now_ms()) {
                        let resp = HttpResponse::rd_error(e.http_status(), &e.message(), 8);
                        let _ = stream.write_all(&resp.to_http1_bytes());
                        return;
                    }
                    Some(guard.plan_mirror_fetches(&media_type, &item_id))
                } else {
                    None
                }
            };
            if let Some(tasks) = fanout {
                let (addon_resps, torznab_resps) = execute_mirror_fetches(tasks);
                let addon_refs: Vec<(&str, &str)> = addon_resps
                    .iter()
                    .map(|(n, b)| (n.as_str(), b.as_str()))
                    .collect();
                let torznab_refs: Vec<(&str, &[u8])> = torznab_resps
                    .iter()
                    .map(|(n, b)| (n.as_str(), b.as_slice()))
                    .collect();
                let body = {
                    let mut guard = engine.lock().unwrap();
                    guard.aggregate_stremio_streams(
                        &media_type,
                        &item_id,
                        &addon_refs,
                        &torznab_refs,
                        now_ms(),
                    )
                };
                let resp = HttpResponse::json(200, body);
                let _ = stream.write_all(&resp.to_http1_bytes());
                return;
            }
        }
    }

    let resp: HttpResponse = {
        let mut guard = engine.lock().unwrap();
        guard.handle_http(&req, now_ms())
    };
    let _ = stream.write_all(&resp.to_http1_bytes());
}

fn parse_stremio_stream_route(path: &str) -> Option<(String, String, String)> {
    let rest = path.strip_prefix("/stremio/")?;
    let (raw_token, tail) = rest.split_once('/')?;
    let stream_tail = tail.strip_prefix("stream/")?;
    let (media_type, raw_id_json) = stream_tail.split_once('/')?;
    let raw_id = raw_id_json.strip_suffix(".json").unwrap_or(raw_id_json);
    Some((
        percent_decode(raw_token, false),
        media_type.to_string(),
        percent_decode(raw_id, false),
    ))
}

fn execute_mirror_fetches(
    tasks: Vec<FetchTask>,
) -> (Vec<(String, String)>, Vec<(String, Vec<u8>)>) {
    let mut addons = Vec::new();
    let mut torznabs = Vec::new();

    let results: Vec<(FetchTask, Option<Vec<u8>>)> = thread::scope(|s| {
        let handles: Vec<_> = tasks
            .into_iter()
            .map(|task| {
                s.spawn(move || {
                    let url = match &task {
                        FetchTask::StremioAddon { url, .. }
                        | FetchTask::TorznabIndexer { url, .. } => url.as_str(),
                    };
                    let body = fetch_url_bytes(url);
                    (task, body)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    for (task, body_opt) in results {
        let Some(body) = body_opt else { continue };
        match task {
            FetchTask::StremioAddon { name, .. } => {
                if let Ok(text) = String::from_utf8(body) {
                    addons.push((name, text));
                }
            }
            FetchTask::TorznabIndexer { name, .. } => {
                torznabs.push((name, body));
            }
        }
    }
    (addons, torznabs)
}

/// Fetches an outbound URL: pure-Rust HTTP/1.1 over `TcpStream` for `http://`
/// (LAN Prowlarr/Jackett/local addons), and `curl -fsSL --max-time 8` for `https://`.
fn fetch_url_bytes(url: &str) -> Option<Vec<u8>> {
    if let Some(rest) = url.strip_prefix("http://") {
        return fetch_http_plain(rest);
    }
    if url.starts_with("https://") {
        let out = Command::new("curl")
            .args(["-fsSL", "--max-time", "8", url])
            .output()
            .ok()?;
        if out.status.success() {
            return Some(out.stdout);
        }
    }
    None
}

fn fetch_http_plain(authority_and_path: &str) -> Option<Vec<u8>> {
    let (authority, path) = match authority_and_path.split_once('/') {
        Some((a, p)) => (a, format!("/{}", p)),
        None => (authority_and_path, String::from("/")),
    };
    let addr = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{}:80", authority)
    };
    let mut sock = TcpStream::connect(&addr).ok()?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(5)));
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: sex-debrid/0.1\r\nConnection: close\r\n\r\n",
        path, authority
    );
    sock.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    sock.read_to_end(&mut buf).ok()?;
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&buf[..split]).ok()?;
    let status_ok = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .map(|c| (200..300).contains(&c))
        .unwrap_or(false);
    if !status_ok {
        return None;
    }
    Some(buf[split + 4..].to_vec())
}

fn serve_stream_range(
    stream: &mut TcpStream,
    cache_dir: &Path,
    target: &sex_debrid::StreamTarget,
    plan: &sex_debrid::streamer::RangePlan,
    head_only: bool,
) {
    let rel = target
        .storage_rel_path
        .clone()
        .unwrap_or_else(|| format!("{}/{}", target.info_hash, target.filename));
    let full_path = cache_dir.join(rel);

    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nX-SexDebrid-InfoHash: {}\r\nX-SexDebrid-Ready: {}\r\n",
        plan.status,
        sex_debrid::http::status_reason(plan.status),
        plan.content_type,
        plan.range.len(),
        target.info_hash,
        if plan.ready_now { "1" } else { "0" },
    );
    if let Some(cr) = &plan.content_range {
        head.push_str(&format!("Content-Range: {}\r\n", cr));
    }
    head.push_str("Connection: close\r\n\r\n");

    if stream.write_all(head.as_bytes()).is_err() || head_only {
        return;
    }

    let mut remaining = plan.range.len();
    if let Ok(mut file) = File::open(&full_path) {
        if file.seek(SeekFrom::Start(plan.range.start)).is_ok() {
            let mut buf = [0u8; 64 * 1024];
            while remaining > 0 {
                let to_read = (remaining as usize).min(buf.len());
                match file.read(&mut buf[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => {
                        if stream.write_all(&buf[..n]).is_err() {
                            return;
                        }
                        remaining -= n as u64;
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

fn main() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{}", msg);
            std::process::exit(1);
        }
    };

    let _ = std::fs::create_dir_all(&args.cache_dir);
    let engine = Arc::new(Mutex::new(build_engine(&args)));
    let listener = TcpListener::bind(&args.bind).unwrap_or_else(|e| {
        eprintln!("sex-debrid: failed to bind {}: {}", args.bind, e);
        std::process::exit(1);
    });

    println!(
        "sex-debrid listening on {} (public: {}, cache: {}, vpn_strict: {})",
        args.bind,
        args.public_url,
        args.cache_dir.display(),
        args.vpn_strict
    );

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let eng = Arc::clone(&engine);
        let dir = args.cache_dir.clone();
        thread::spawn(move || handle_connection(stream, eng, dir));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_debrid::cache::{CachedFile, CachedTorrent};

    #[test]
    fn cli_args_parse_flags() {
        let parsed = parse_args(
            [
                "--bind",
                "0.0.0.0:8099",
                "--cache-dir",
                "/srv/debrid",
                "--api-key",
                "tok-123",
                "--public-url",
                "http://debrid.zima.lan:8099",
                "--vpn-strict",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse args");
        assert_eq!(parsed.bind, "0.0.0.0:8099");
        assert_eq!(parsed.cache_dir, PathBuf::from("/srv/debrid"));
        assert_eq!(parsed.api_key, "tok-123");
        assert_eq!(parsed.public_url, "http://debrid.zima.lan:8099");
        assert!(parsed.vpn_strict);
    }

    #[test]
    fn loopback_http_206_partial_content_streaming() {
        let tmp_dir = std::env::temp_dir().join("sex_debrid_server_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let hash = "0123456789abcdef0123456789abcdef01234567";
        let rel = format!("{}/sample.mkv", hash);
        let file_path = tmp_dir.join(&rel);
        std::fs::create_dir_all(file_path.parent().unwrap()).unwrap();
        let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        std::fs::write(&file_path, &payload).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let args = CliArgs {
            bind: addr.to_string(),
            cache_dir: tmp_dir.clone(),
            api_key: String::from("test-key"),
            public_url: format!("http://{}", addr),
            vpn_strict: false,
            vpn_up: true,
            quota_gib: 10,
            library_dir: String::from("/srv/media"),
            ..CliArgs::default()
        };
        let mut engine = build_engine(&args);
        let mut cached = CachedTorrent::new_complete(
            hash,
            "sample.mkv",
            16 * 1024,
            vec![CachedFile::new(1, "/sample.mkv", 4096, 0, true)],
            1000,
        );
        cached.storage_rel_path = Some(rel);
        engine.cache.insert_or_update(cached, 1000);
        let stream_url = engine.issue_direct_stream_url(hash, 1, 1000);
        let stream_path = stream_url
            .strip_prefix(&format!("http://{}", addr))
            .unwrap()
            .to_string();

        let shared = Arc::new(Mutex::new(engine));
        let srv_engine = Arc::clone(&shared);
        let srv_dir = tmp_dir.clone();
        let handle = thread::spawn(move || {
            if let Ok((sock, _)) = listener.accept() {
                handle_connection(sock, srv_engine, srv_dir);
            }
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nRange: bytes=100-199\r\nConnection: close\r\n\r\n",
            stream_path, addr
        );
        client.write_all(req.as_bytes()).unwrap();
        let mut raw_resp = Vec::new();
        client.read_to_end(&mut raw_resp).unwrap();
        handle.join().unwrap();

        let split = raw_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = std::str::from_utf8(&raw_resp[..split]).unwrap();
        let body = &raw_resp[split + 4..];

        assert!(head.starts_with("HTTP/1.1 206 Partial Content"));
        assert!(head.contains("Content-Range: bytes 100-199/4096"));
        assert!(head.contains("Content-Length: 100"));
        assert_eq!(body, &payload[100..200]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn cli_parses_upstream_addons_and_torznab_indexers() {
        let parsed = parse_args(
            [
                "--upstream-addon",
                "webstreamr=https://webstreamr.hayd.uk",
                "--upstream-addon",
                "https://torrentio.strem.fun",
                "--torznab",
                "prowlarr=http://127.0.0.1:9696/1/api|secretkey",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse mirror flags");
        assert_eq!(parsed.upstream_addons.len(), 2);
        assert_eq!(parsed.upstream_addons[0].name, "webstreamr");
        assert_eq!(parsed.upstream_addons[1].name, "torrentio.strem.fun");
        assert_eq!(parsed.torznab_indexers.len(), 1);
        assert_eq!(parsed.torznab_indexers[0].name, "prowlarr");
        assert_eq!(parsed.torznab_indexers[0].api_key, "secretkey");
    }

    #[test]
    fn loopback_aggregated_stremio_fanout_addon_and_torznab() {
        // 1. Mock upstream Stremio addon serving a direct HTTPS web mirror
        let addon_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addon_addr = addon_listener.local_addr().unwrap();
        let addon_thread = thread::spawn(move || {
            if let Ok((mut s, _)) = addon_listener.accept() {
                let _ = read_http_request(&s);
                let body = r#"{"streams":[{"name":"WebStreamr 1080p","title":"Direct Web Mirror","url":"https://cdn.example/movie.mp4"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        // 2. Mock Torznab XML indexer (Prowlarr/Jackett)
        let tz_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tz_addr = tz_listener.local_addr().unwrap();
        let tz_thread = thread::spawn(move || {
            if let Ok((mut s, _)) = tz_listener.accept() {
                let _ = read_http_request(&s);
                let xml = r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed"><channel><item><title>Test.Movie.2160p</title><torznab:attr name="infohash" value="fedcba9876543210fedcba9876543210fedcba98"/><torznab:attr name="seeders" value="99"/></item></channel></rss>"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    xml.len(),
                    xml
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        // 3. Start sex-debrid server with both sources configured
        let srv_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let srv_addr = srv_listener.local_addr().unwrap();
        let args = CliArgs {
            bind: srv_addr.to_string(),
            cache_dir: std::env::temp_dir(),
            api_key: String::from("agg-key"),
            public_url: format!("http://{}", srv_addr),
            vpn_strict: false,
            vpn_up: true,
            quota_gib: 10,
            library_dir: String::from("/srv/media"),
            upstream_addons: vec![UpstreamAddon::new(
                "WebStreamr",
                format!("http://{}", addon_addr),
            )],
            torznab_indexers: vec![TorznabIndexer::new(
                "Prowlarr",
                format!("http://{}/api", tz_addr),
                "k1",
            )],
        };
        let shared = Arc::new(Mutex::new(build_engine(&args)));
        let srv_engine = Arc::clone(&shared);
        let srv_handle = thread::spawn(move || {
            if let Ok((sock, _)) = srv_listener.accept() {
                handle_connection(sock, srv_engine, std::env::temp_dir());
            }
        });

        let mut client = TcpStream::connect(srv_addr).unwrap();
        let req = format!(
            "GET /stremio/agg-key/stream/movie/tt15398776.json HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv_addr
        );
        client.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();

        srv_handle.join().unwrap();
        addon_thread.join().unwrap();
        tz_thread.join().unwrap();

        let text = String::from_utf8(raw).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK"));
        let pos_web = text.find("[WEB] WebStreamr").expect("web mirror present");
        let pos_p2p = text.find("[P2P] Prowlarr").expect("torznab mirror present");
        assert!(pos_web < pos_p2p, "direct web mirror ranks before uncached P2P");
        assert!(text.contains("https://cdn.example/movie.mp4"));
        assert!(text.contains("/stream/"));
    }
}
