// SPDX-License-Identifier: GPL-3.0-only
//! `sex-ops` — SexOS Server Edition Dashboard Workspace binary.
//!
//! Modes:
//! - `sex-ops serve [--bind 127.0.0.1:8080] [--preset zima|narwal] [--config path]`
//! - `sex-ops tui [--preset zima|narwal] [--config path] [--no-color]`
//! - `sex-ops sv <subcommand...> [--preset zima|narwal] [--config path] [--no-color]`
//! - `sex-ops check <path-to-server.toml>`

use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sex_ops::manifest::ServerManifest;
use sex_ops::supervisor::OpsWorkspace;
use sex_ops::tui::execute_command;
use sex_ops::webui::{format_sse_event, handle_http, parse_http_request, serialize_status_json};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn load_workspace(preset: &str, config_path: Option<&str>) -> Result<OpsWorkspace, String> {
    if let Some(path) = config_path {
        let content =
            fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
        let manifest = ServerManifest::parse(&content)
            .map_err(|e| format!("manifest parse error in '{}': {}", path, e))?;
        if let Err(errs) = manifest.validate() {
            let joined: Vec<String> = errs.into_iter().map(|e| e.to_string()).collect();
            return Err(format!("manifest validation failed:\n  {}", joined.join("\n  ")));
        }
        let mut ws = OpsWorkspace::new(manifest);
        ws.boot_all(now_ms())
            .map_err(|e| format!("boot failed: {}", e))?;
        ws.create_snapshot("initial-config-boot", now_ms());
        return Ok(ws);
    }

    match preset.trim().to_ascii_lowercase().as_str() {
        "zima" => Ok(OpsWorkspace::preset_zima(now_ms())),
        "narwal" => Ok(OpsWorkspace::preset_narwal(now_ms())),
        other => Err(format!(
            "unknown preset '{}' (expected 'zima' or 'narwal')",
            other
        )),
    }
}

/// Handle one incoming HTTP/1.1 connection (including live streaming SSE on `/api/v1/events`).
pub fn handle_connection(mut stream: TcpStream, ws: Arc<Mutex<OpsWorkspace>>, live_sse: bool) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 16_384];
    let n = match stream.read(&mut buf) {
        Ok(0) | Err(_) => return,
        Ok(n) => n,
    };
    let Some(req) = parse_http_request(&buf[..n]) else {
        let resp = sex_ops::HttpResponse::error_json(400, "Bad Request", "malformed HTTP request");
        let _ = stream.write_all(&resp.to_http1_bytes());
        return;
    };

    if live_sse && req.method == sex_ops::HttpMethod::Get && req.path == "/api/v1/events" {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\n\r\n";
        if stream.write_all(header.as_bytes()).is_err() {
            return;
        }
        let mut last_event_id = 0u64;
        loop {
            let chunk = {
                let mut guard = ws.lock().unwrap();
                guard.tick(now_ms(), 1);
                let mut out = format!("event: status\ndata: {}\n\n", serialize_status_json(&guard));
                for ev in &guard.events {
                    if ev.id > last_event_id {
                        out.push_str(&format_sse_event(ev));
                        last_event_id = ev.id;
                    }
                }
                out
            };
            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                break;
            }
            thread::sleep(Duration::from_secs(1));
        }
        return;
    }

    let resp = {
        let mut guard = ws.lock().unwrap();
        handle_http(&mut guard, &req, now_ms())
    };
    let _ = stream.write_all(&resp.to_http1_bytes());
    let _ = stream.flush();
}

fn run_serve(bind_addr: &str, preset: &str, config_path: Option<&str>) -> Result<(), String> {
    let ws = Arc::new(Mutex::new(load_workspace(preset, config_path)?));
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind '{}': {}", bind_addr, e))?;
    let local = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| bind_addr.to_string());
    eprintln!(
        "sex-ops Server Dashboard Workspace listening on http://{}/ (preset={})",
        local, preset
    );
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            let ws_clone = Arc::clone(&ws);
            thread::spawn(move || handle_connection(s, ws_clone, true));
        }
    }
    Ok(())
}

fn run_tui(preset: &str, config_path: Option<&str>, color: bool) -> Result<(), String> {
    let mut ws = load_workspace(preset, config_path)?;
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let _ = writeln!(
        stdout,
        "SexOS Server Workspace TUI (host={}, type 'help' or 'quit')",
        ws.manifest.server.hostname
    );
    loop {
        let _ = write!(stdout, "sv({})> ", ws.manifest.server.hostname);
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let res = execute_command(&mut ws, &line, now_ms(), color);
                let _ = write!(stdout, "{}", res.text);
                let _ = stdout.flush();
                if res.exit_requested {
                    break;
                }
            }
            Err(e) => return Err(format!("stdin error: {}", e)),
        }
    }
    Ok(())
}

fn run_check(path: &str) -> Result<(), String> {
    let content =
        fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    let manifest = ServerManifest::parse(&content)
        .map_err(|e| format!("parse error in '{}': {}", path, e))?;
    if let Err(errs) = manifest.validate() {
        let list: Vec<String> = errs.into_iter().map(|e| e.to_string()).collect();
        return Err(format!("validation failed:\n  {}", list.join("\n  ")));
    }
    let ws = OpsWorkspace::new(manifest);
    let waves = ws
        .boot_plan()
        .map_err(|e| format!("DAG error: {}", e))?;
    println!(
        "OK: '{}' valid ({} engines, {} parallel boot wave(s))",
        path,
        ws.manifest.engines.len(),
        waves.len()
    );
    for w in waves {
        println!("  Wave {}: {}", w.wave_index, w.engines.join(", "));
    }
    Ok(())
}

fn print_usage() {
    println!("sex-ops — SexOS Server Edition Dashboard Workspace & Control Plane");
    println!("Usage:");
    println!("  sex-ops serve [--bind 127.0.0.1:8080] [--preset zima|narwal] [--config path]");
    println!("  sex-ops tui [--preset zima|narwal] [--config path] [--no-color]");
    println!("  sex-ops sv <command...> [--preset zima|narwal] [--config path] [--no-color]");
    println!("  sex-ops check <path-to-server.toml>");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    let mut preset = String::from("zima");
    let mut bind = String::from("127.0.0.1:8080");
    let mut config: Option<String> = None;
    let mut color = true;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--bind" if i + 1 < args.len() => {
                bind = args[i + 1].clone();
                i += 2;
            }
            "--config" if i + 1 < args.len() => {
                config = Some(args[i + 1].clone());
                i += 2;
            }
            "--no-color" => {
                color = false;
                i += 1;
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    if positional.is_empty() {
        print_usage();
        return;
    }

    let result = match positional[0].as_str() {
        "serve" => run_serve(&bind, &preset, config.as_deref()),
        "tui" => run_tui(&preset, config.as_deref(), color),
        "check" => match positional.get(1) {
            Some(path) => run_check(path),
            None => Err(String::from("usage: sex-ops check <path-to-server.toml>")),
        },
        "sv" => match load_workspace(&preset, config.as_deref()) {
            Ok(mut ws) => {
                let cmd = positional[1..].join(" ");
                let out = execute_command(&mut ws, &cmd, now_ms(), color);
                print!("{}", out.text);
                if out.ok {
                    Ok(())
                } else {
                    Err(String::from("sv command failed"))
                }
            }
            Err(e) => Err(e),
        },
        other => Err(format!("unknown mode '{}' (try: serve | tui | sv | check)", other)),
    };

    if let Err(e) = result {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_roundtrip(addr: std::net::SocketAddr, raw_req: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect failed");
        stream.write_all(raw_req.as_bytes()).expect("write failed");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read failed");
        resp
    }

    #[test]
    fn http_server_serves_webui_rest_and_sse_over_tcp() {
        let ws = Arc::new(Mutex::new(OpsWorkspace::preset_narwal(1000)));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let ws_srv = Arc::clone(&ws);
        let handle = thread::spawn(move || {
            for _ in 0..5 {
                if let Ok((stream, _)) = listener.accept() {
                    handle_connection(stream, Arc::clone(&ws_srv), false);
                }
            }
        });

        let root = http_roundtrip(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(root.starts_with("HTTP/1.1 200 OK"));
        assert!(root.contains("SexOS Server Workspace"));

        let status = http_roundtrip(addr, "GET /api/v1/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status.contains("\"hostname\":\"narwal\""));

        let stop = http_roundtrip(
            addr,
            "POST /api/v1/engines/sex-acquire/stop HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(stop.contains("\"state\":\"Stopped\""));

        let fix = http_roundtrip(
            addr,
            "POST /api/v1/doctor/fix HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(fix.contains("\"remaining_issues\":0"));

        let sse = http_roundtrip(addr, "GET /api/v1/events HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(sse.contains("Content-Type: text/event-stream"));
        assert!(sse.contains("event: status"));

        handle.join().unwrap();
    }

    #[test]
    fn load_workspace_from_preset_and_temp_toml_file() {
        let ws = load_workspace("zima", None).expect("zima preset");
        assert_eq!(ws.manifest.server.hostname, "zima");

        let tmp = env::temp_dir().join("sex-ops-test-server.toml");
        fs::write(&tmp, ws.manifest.to_toml()).expect("write temp toml");
        let ws2 = load_workspace("zima", tmp.to_str()).expect("load from file");
        assert_eq!(ws2.manifest.engines.len(), 8);
        let _ = fs::remove_file(&tmp);
    }
}
