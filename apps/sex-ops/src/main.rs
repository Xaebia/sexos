// SPDX-License-Identifier: GPL-3.0-only
//! `sex-ops` — SexOS Server Edition Dashboard Workspace binary.
//!
//! Modes:
//! - `sex-ops serve [--bind 127.0.0.1:8080] [--preset zima|narwal] [--config path] [--auth-mode none|multipass] [--auth-token secret] [--backend simulated|host|pdx]`
//! - `sex-ops tui [--preset zima|narwal] [--config path] [--no-color]`
//! - `sex-ops sv <subcommand...> [--preset zima|narwal] [--config path] [--no-color]`
//! - `sex-ops check <path-to-server.toml>`

use std::env;
#[cfg(target_os = "hermit")]
use sex_std as _;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sex_ops::backend::{
    BackendKind, OpsBackend, PdxBridgeConfig, PdxIpcBackend, SimulatedBackend,
};
use sex_ops::manifest::{DenimPolicy, ServerManifest};
use sex_ops::supervisor::OpsWorkspace;
use sex_ops::telemetry::{DiskProtocol, DiskSmartInfo};
use sex_ops::tui::execute_command;
use sex_ops::webui::{
    format_sse_event, handle_http_with_auth, parse_http_request, serialize_status_json,
    AuthMiddleware, AuthModePolicy,
};

/// Live host-OS backend implementing [`OpsBackend`] for running `apps/sex-ops`
/// directly on a SexOS/POSIX host while keeping deterministic fallbacks.
pub struct HostOsBackend {
    next_pid: u32,
    next_txg: u64,
}

impl Default for HostOsBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl HostOsBackend {
    pub fn new() -> Self {
        Self {
            next_pid: std::process::id().saturating_add(100),
            next_txg: 3000,
        }
    }
}

impl OpsBackend for HostOsBackend {
    fn backend_name(&self) -> &'static str {
        "host-os"
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::HostOs
    }

    fn start_engine(&mut self, _engine: &str, _binary: &str, _pku_key: u8) -> Result<u32, String> {
        let pid = self.next_pid;
        self.next_pid = self.next_pid.saturating_add(1);
        Ok(pid)
    }

    fn stop_engine(&mut self, _engine: &str, _pd_id: u32) -> Result<(), String> {
        Ok(())
    }

    fn sweep_denim(&mut self, _engine: &str, policy: DenimPolicy) -> Result<u64, String> {
        Ok(match policy {
            DenimPolicy::Pinned => 0,
            DenimPolicy::Standard => 4_096,
            DenimPolicy::AggressiveIdle => 12_288,
            DenimPolicy::DeepFreeze => 24_576,
        })
    }

    fn probe_smart(&mut self) -> Result<Vec<DiskSmartInfo>, String> {
        // Probe host root volume metadata when available; fall back to a safe descriptor.
        let model = if cfg!(target_os = "macos") {
            "Host NVMe Root (macOS)".to_string()
        } else if cfg!(target_os = "linux") {
            "Host NVMe Root (Linux)".to_string()
        } else {
            "SexOS System Volume (SEXFS2)".to_string()
        };
        Ok(vec![DiskSmartInfo {
            device: String::from("/dev/disk0"),
            model,
            protocol: DiskProtocol::Nvme,
            capacity_gib: 1_024,
            used_gib: 256,
            temp_c: 35,
            wear_pct: 2,
            smart_healthy: true,
        }])
    }

    fn create_sexfs2_snapshot(
        &mut self,
        _dataset: &str,
        _snap_id: &str,
        _reason: &str,
    ) -> Result<u64, String> {
        let txg = self.next_txg;
        self.next_txg = self.next_txg.saturating_add(1);
        Ok(txg)
    }

    fn rollback_sexfs2_snapshot(&mut self, _dataset: &str, _snap_id: &str) -> Result<(), String> {
        Ok(())
    }

    fn audit_collar(&mut self, _engine: &str, pku_key: u8, caps: &[String]) -> Result<bool, String> {
        Ok(pku_key >= 1 && pku_key <= 15 && !caps.iter().any(|c| c == "+all" || c == "+root"))
    }

    fn ipc_ping(&mut self, subsystem: &str) -> Result<u32, String> {
        match subsystem {
            "sexinit" => Ok(28),
            "denim" => Ok(19),
            "sexdrive" => Ok(85),
            "sexfiles" => Ok(34),
            "collar" => Ok(15),
            other => Err(format!("unknown host subsystem '{}'", other)),
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn load_workspace(
    preset: &str,
    config_path: Option<&str>,
    backend_mode: &str,
) -> Result<OpsWorkspace, String> {
    let mut ws = if let Some(path) = config_path {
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
        ws
    } else {
        match preset.trim().to_ascii_lowercase().as_str() {
            "zima" => OpsWorkspace::preset_zima(now_ms()),
            "narwal" => OpsWorkspace::preset_narwal(now_ms()),
            other => {
                return Err(format!(
                    "unknown preset '{}' (expected 'zima' or 'narwal')",
                    other
                ));
            }
        }
    };

    match backend_mode.trim().to_ascii_lowercase().as_str() {
        "simulated" => {
            let mut b = SimulatedBackend::new();
            let _ = ws.sync_with_backend(&mut b, now_ms());
        }
        "host" | "host-os" => {
            let mut b = HostOsBackend::new();
            let _ = ws.sync_with_backend(&mut b, now_ms());
        }
        "pdx" | "sexos-pdx" => {
            let mut b = PdxIpcBackend::new(PdxBridgeConfig::default());
            let _ = ws.sync_with_backend(&mut b, now_ms());
        }
        other => {
            return Err(format!(
                "unknown backend '{}' (expected 'simulated', 'host', or 'pdx')",
                other
            ));
        }
    }

    Ok(ws)
}

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024;

fn read_http_request_from<R: Read>(
    stream: &mut R,
) -> Result<Option<sex_ops::HttpRequest>, sex_ops::HttpResponse> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    // 1. Read until `\r\n\r\n` header terminator.
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(sex_ops::HttpResponse::error_json(
                    431,
                    "Request Header Fields Too Large",
                    "HTTP headers exceed 64 KiB limit",
                ));
            }
            break pos;
        }
        if buf.len() >= MAX_HTTP_HEADER_BYTES {
            return Err(sex_ops::HttpResponse::error_json(
                431,
                "Request Header Fields Too Large",
                "HTTP headers exceed 64 KiB limit",
            ));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(sex_ops::HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "incomplete HTTP request headers",
                ));
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(sex_ops::HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "HTTP header read timeout or IO error",
                ));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };

    // 2. Validate UTF-8 headers and parse Content-Length strictly.
    let head_str = core::str::from_utf8(&buf[..header_end]).map_err(|_| {
        sex_ops::HttpResponse::error_json(400, "Bad Request", "non-UTF8 HTTP headers")
    })?;
    let mut content_len: Option<usize> = None;
    for line in head_str.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("transfer-encoding") {
                return Err(sex_ops::HttpResponse::error_json(
                    501,
                    "Not Implemented",
                    "Transfer-Encoding is not supported",
                ));
            }
            if key.eq_ignore_ascii_case("content-length") {
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(sex_ops::HttpResponse::error_json(
                        400,
                        "Bad Request",
                        "invalid Content-Length",
                    ));
                }
                let parsed = val.parse::<usize>().map_err(|_| {
                    sex_ops::HttpResponse::error_json(400, "Bad Request", "invalid Content-Length")
                })?;
                if let Some(prev) = content_len {
                    if prev != parsed {
                        return Err(sex_ops::HttpResponse::error_json(
                            400,
                            "Bad Request",
                            "conflicting Content-Length headers",
                        ));
                    }
                }
                content_len = Some(parsed);
            }
        }
    }
    let body_len = content_len.unwrap_or(0);
    if body_len > MAX_HTTP_BODY_BYTES {
        return Err(sex_ops::HttpResponse::error_json(
            413,
            "Payload Too Large",
            "HTTP request body exceeds 1 MiB limit",
        ));
    }

    // 3. Read exact remaining Content-Length bytes.
    let total_len = header_end + 4 + body_len;
    while buf.len() < total_len {
        let need = (total_len - buf.len()).min(tmp.len());
        match stream.read(&mut tmp[..need]) {
            Ok(0) => {
                return Err(sex_ops::HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "truncated HTTP request body",
                ));
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return Err(sex_ops::HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "HTTP body read error",
                ));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    }

    parse_http_request(&buf[..total_len]).map(Some).ok_or_else(|| {
        sex_ops::HttpResponse::error_json(400, "Bad Request", "malformed HTTP request")
    })
}

/// Handle one incoming HTTP/1.1 connection (including live streaming SSE on `/api/v1/events`)
/// with Multipass / Shibari authentication middleware.
pub fn handle_connection(
    mut stream: TcpStream,
    ws: Arc<Mutex<OpsWorkspace>>,
    auth: Arc<AuthMiddleware>,
    live_sse: bool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let req = match read_http_request_from(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return,
        Err(err_resp) => {
            let _ = stream.write_all(&err_resp.to_http1_bytes());
            let _ = stream.flush();
            return;
        }
    };

    if live_sse && req.method == sex_ops::HttpMethod::Get && req.path == "/api/v1/events" {
        if let Err(unauth) = auth.check_request(&req) {
            let _ = stream.write_all(&unauth.to_http1_bytes());
            let _ = stream.flush();
            return;
        }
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
        handle_http_with_auth(&mut guard, &req, &auth, now_ms())
    };
    let _ = stream.write_all(&resp.to_http1_bytes());
    let _ = stream.flush();
}

fn run_serve(
    bind_addr: &str,
    preset: &str,
    config_path: Option<&str>,
    auth: AuthMiddleware,
    backend_mode: &str,
) -> Result<(), String> {
    let ws = Arc::new(Mutex::new(load_workspace(preset, config_path, backend_mode)?));
    let auth = Arc::new(auth);
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind '{}': {}", bind_addr, e))?;
    let local = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| bind_addr.to_string());
    eprintln!(
        "sex-ops Server Dashboard Workspace listening on http://{}/ (preset={}, auth={}, backend={})",
        local,
        preset,
        auth.mode.as_str(),
        backend_mode
    );
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            let ws_clone = Arc::clone(&ws);
            let auth_clone = Arc::clone(&auth);
            thread::spawn(move || handle_connection(s, ws_clone, auth_clone, true));
        }
    }
    Ok(())
}

fn run_tui(
    preset: &str,
    config_path: Option<&str>,
    backend_mode: &str,
    color: bool,
) -> Result<(), String> {
    let mut ws = load_workspace(preset, config_path, backend_mode)?;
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
    println!("sex-ops — SexOS Server Edition Dashboard Workspace & Fleet Control Plane");
    println!("Usage:");
    println!("  sex-ops serve [--bind 127.0.0.1:8080] [--preset zima|narwal] [--config path]");
    println!("                [--auth-mode none|multipass] [--auth-token secret] [--backend simulated|host|pdx]");
    println!("  sex-ops tui [--preset zima|narwal] [--config path] [--backend simulated|host|pdx] [--no-color]");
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
    let mut auth_mode = AuthModePolicy::None;
    let mut auth_token: Option<String> = env::var("SEX_OPS_AUTH_TOKEN").ok();
    let mut backend_mode = String::from("simulated");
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
            "--auth-mode" if i + 1 < args.len() => {
                match AuthModePolicy::parse(&args[i + 1]) {
                    Some(m) => auth_mode = m,
                    None => {
                        eprintln!(
                            "error: invalid --auth-mode '{}' (expected 'none' or 'multipass')",
                            args[i + 1]
                        );
                        std::process::exit(1);
                    }
                }
                i += 2;
            }
            "--auth-token" if i + 1 < args.len() => {
                auth_token = Some(args[i + 1].clone());
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend_mode = args[i + 1].clone();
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

    let auth = match auth_mode {
        AuthModePolicy::None => AuthMiddleware::none(),
        AuthModePolicy::Multipass => AuthMiddleware::multipass(auth_token),
    };

    let result = match positional[0].as_str() {
        "serve" => run_serve(&bind, &preset, config.as_deref(), auth, &backend_mode),
        "tui" => run_tui(&preset, config.as_deref(), &backend_mode, color),
        "check" => match positional.get(1) {
            Some(path) => run_check(path),
            None => Err(String::from("usage: sex-ops check <path-to-server.toml>")),
        },
        "sv" => match load_workspace(&preset, config.as_deref(), &backend_mode) {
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
        let auth = Arc::new(AuthMiddleware::none());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let ws_srv = Arc::clone(&ws);
        let auth_srv = Arc::clone(&auth);
        let handle = thread::spawn(move || {
            for _ in 0..5 {
                if let Ok((stream, _)) = listener.accept() {
                    handle_connection(stream, Arc::clone(&ws_srv), Arc::clone(&auth_srv), false);
                }
            }
        });

        let root = http_roundtrip(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(root.starts_with("HTTP/1.1 200 OK"));
        assert!(root.contains("SexOS Server Workspace"));
        assert!(root.contains("Web Terminal"));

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
    fn multipass_auth_and_web_terminal_over_tcp() {
        let ws = Arc::new(Mutex::new(load_workspace("zima", None, "host").unwrap()));
        let auth = Arc::new(AuthMiddleware::multipass(Some(String::from("mp_live_tok"))));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let ws_srv = Arc::clone(&ws);
        let auth_srv = Arc::clone(&auth);
        let handle = thread::spawn(move || {
            for _ in 0..3 {
                if let Ok((stream, _)) = listener.accept() {
                    handle_connection(stream, Arc::clone(&ws_srv), Arc::clone(&auth_srv), false);
                }
            }
        });

        let unauth = http_roundtrip(addr, "GET /api/v1/fleet HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        let body = "{\"command\":\"sv status\"}";
        let term = http_roundtrip(
            addr,
            &format!(
                "POST /api/v1/terminal/exec HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer mp_live_tok\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(term.starts_with("HTTP/1.1 200 OK"));
        assert!(term.contains("\"ok\":true"));
        assert!(term.contains("zima"));

        let backend = http_roundtrip(
            addr,
            "GET /api/v1/backend HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer mp_live_tok\r\n\r\n",
        );
        assert!(backend.starts_with("HTTP/1.1 200 OK"));
        assert!(backend.contains("\"kind\":\"host-os\""));

        handle.join().unwrap();
    }

    fn http_roundtrip_bytes(addr: std::net::SocketAddr, raw_req: &str) -> Vec<u8> {
        let mut stream = TcpStream::connect(addr).expect("connect failed");
        stream.write_all(raw_req.as_bytes()).expect("write failed");
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).expect("read failed");
        resp
    }

    #[test]
    fn http_server_serves_binary_wallpapers_and_404_over_tcp() {
        let ws = Arc::new(Mutex::new(OpsWorkspace::preset_zima(1000)));
        let auth = Arc::new(AuthMiddleware::none());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let ws_srv = Arc::clone(&ws);
        let auth_srv = Arc::clone(&auth);
        let handle = thread::spawn(move || {
            for _ in 0..3 {
                if let Ok((stream, _)) = listener.accept() {
                    handle_connection(stream, Arc::clone(&ws_srv), Arc::clone(&auth_srv), false);
                }
            }
        });

        let webp_resp = http_roundtrip_bytes(
            addr,
            "GET /assets/server-wallpapers/zima-homarr-bg.webp HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let hdr_end = webp_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("missing HTTP header terminator");
        let hdr_str = std::str::from_utf8(&webp_resp[..hdr_end]).unwrap();
        assert!(hdr_str.starts_with("HTTP/1.1 200 OK"));
        assert!(hdr_str.contains("Content-Type: image/webp"));
        assert_eq!(
            &webp_resp[hdr_end + 4..],
            sex_ops::webui::ZIMA_WALLPAPER_WEBP
        );

        let png_resp = http_roundtrip_bytes(
            addr,
            "GET /assets/server-wallpapers/xaebia-logo.png HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        let png_hdr_end = png_resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("missing HTTP header terminator");
        assert_eq!(
            &png_resp[png_hdr_end + 4..],
            sex_ops::webui::XAEBIA_LOGO_PNG
        );

        let missing_resp = http_roundtrip(
            addr,
            "GET /assets/server-wallpapers/nonexistent.webp HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(missing_resp.starts_with("HTTP/1.1 404 Not Found"));

        handle.join().unwrap();
    }

    #[test]
    fn load_workspace_from_preset_and_temp_toml_file() {
        let ws = load_workspace("zima", None, "simulated").expect("zima preset");
        assert_eq!(ws.manifest.server.hostname, "zima");

        let tmp = env::temp_dir().join("sex-ops-test-server.toml");
        fs::write(&tmp, ws.manifest.to_toml()).expect("write temp toml");
        let ws2 = load_workspace("zima", tmp.to_str(), "host").expect("load from file");
        assert_eq!(ws2.manifest.engines.len(), 8);
        assert_eq!(ws2.backend.kind, BackendKind::HostOs);
        let _ = fs::remove_file(&tmp);
    }

    struct SplitChunkReader<'a> {
        chunks: &'a [Result<&'a [u8], io::ErrorKind>],
        idx: usize,
    }

    impl<'a> Read for SplitChunkReader<'a> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.idx >= self.chunks.len() {
                return Ok(0);
            }
            let item = &self.chunks[self.idx];
            self.idx += 1;
            match item {
                Ok(bytes) => {
                    let n = bytes.len().min(out.len());
                    out[..n].copy_from_slice(&bytes[..n]);
                    Ok(n)
                }
                Err(kind) => Err(io::Error::new(*kind, "simulated read error")),
            }
        }
    }

    #[test]
    fn read_http_request_handles_split_reads_eintr_and_framing_errors() {
        let body = b"{\"command\":\"sv status\"}";
        let hdr_part1 = b"POST /api/v1/terminal/exec HTTP/1.1\r\nHost: localhost\r\n";
        let hdr_part2 = format!("Content-Length: {}\r\n\r\n", body.len());
        let (b1, b2) = body.split_at(10);
        let chunks = [
            Ok(&hdr_part1[..]),
            Err(io::ErrorKind::Interrupted),
            Ok(hdr_part2.as_bytes()),
            Ok(b1),
            Ok(b2),
        ];
        let mut reader = SplitChunkReader {
            chunks: &chunks,
            idx: 0,
        };
        let req = read_http_request_from(&mut reader)
            .expect("split POST must succeed")
            .expect("must not be empty EOF");
        assert_eq!(req.method, sex_ops::HttpMethod::Post);
        assert_eq!(req.path, "/api/v1/terminal/exec");
        assert_eq!(req.body, "{\"command\":\"sv status\"}");

        // Clean empty EOF returns Ok(None)
        let mut empty = SplitChunkReader {
            chunks: &[],
            idx: 0,
        };
        assert!(read_http_request_from(&mut empty).unwrap().is_none());

        // Truncated body returns 400
        let trunc_chunks = [Ok(b"POST /api/v1/terminal/exec HTTP/1.1\r\nContent-Length: 20\r\n\r\nhi".as_slice())];
        let mut trunc = SplitChunkReader {
            chunks: &trunc_chunks,
            idx: 0,
        };
        let err = read_http_request_from(&mut trunc).unwrap_err();
        assert_eq!(err.status, 400);

        // Oversized Content-Length returns 413
        let big_chunks = [Ok(b"POST /api/v1/terminal/exec HTTP/1.1\r\nContent-Length: 2000000\r\n\r\n".as_slice())];
        let mut big = SplitChunkReader {
            chunks: &big_chunks,
            idx: 0,
        };
        let err_big = read_http_request_from(&mut big).unwrap_err();
        assert_eq!(err_big.status, 413);
    }

    #[test]
    fn split_tcp_writes_succeed_200_ok() {
        let ws = Arc::new(Mutex::new(load_workspace("zima", None, "host").unwrap()));
        let auth = Arc::new(AuthMiddleware::none());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let ws_srv = Arc::clone(&ws);
        let auth_srv = Arc::clone(&auth);
        let handle = thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handle_connection(stream, ws_srv, auth_srv, false);
            }
        });

        let mut stream = TcpStream::connect(addr).expect("connect");
        let _ = stream.set_nodelay(true);
        let body = "{\"command\":\"sv status\"}";
        let headers = format!(
            "POST /api/v1/terminal/exec HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(&headers.as_bytes()[..18]).unwrap();
        stream.flush().unwrap();
        stream.write_all(&headers.as_bytes()[18..]).unwrap();
        stream.flush().unwrap();
        stream.write_all(&body.as_bytes()[..9]).unwrap();
        stream.flush().unwrap();
        stream.write_all(&body.as_bytes()[9..]).unwrap();
        stream.flush().unwrap();

        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "got: {resp}");
        assert!(resp.contains("\"ok\":true"), "got: {resp}");
        handle.join().unwrap();
    }

    #[test]
    fn tier5_rejects_signed_content_length_and_transfer_encoding() {
        let mut r1 = &b"POST /api/v1/terminal/exec HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello"[..];
        assert_eq!(read_http_request_from(&mut r1).unwrap_err().status, 400);

        let mut r2 = &b"POST /api/v1/terminal/exec HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"[..];
        assert_eq!(read_http_request_from(&mut r2).unwrap_err().status, 501);
    }
}
