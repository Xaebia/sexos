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
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use sex_debrid::guard::VpnTunnelState;
use sex_debrid::http::{HttpMethod, HttpRequest, HttpResponse};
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
        }
    }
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
            "--help" | "-h" => {
                return Err(String::from(
                    "Usage: sex-debrid [--bind 0.0.0.0:8099] [--cache-dir /srv/debrid] [--api-key <token>] [--public-url http://debrid.zima.lan:8099] [--vpn-strict] [--vpn-up] [--quota-gib 50] [--library-dir /srv/media]",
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

    let resp: HttpResponse = {
        let mut guard = engine.lock().unwrap();
        guard.handle_http(&req, now_ms())
    };
    let _ = stream.write_all(&resp.to_http1_bytes());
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
}
