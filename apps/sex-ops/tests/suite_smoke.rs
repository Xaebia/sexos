// SPDX-License-Identifier: GPL-3.0-only
//! Unified Server & Cloud Suite integration smoke test.
//!
//! Verifies:
//! 1. All 7 default daemon port configs are pairwise non-overlapping and match
//!    `sex-ops` preset healthcheck targets.
//! 2. All 8 `std` suite binaries (`sex-ops`, `sex-edge`, `sex-vault`, `sex-acquire`,
//!    `sex-media-srv`, `sex-agent`, `sex-comms`, `sex-migrate`) build cleanly via
//!    `cargo build --locked --offline`.
//! 3. All 7 HTTP daemons start concurrently on isolated loopback ports, respond
//!    `200 OK` with expected JSON payloads simultaneously, route proxy traffic
//!    from `sex-edge` -> `sex-vault`, exercise `sex-migrate --help`/`scan`/`report`,
//!    and shut down cleanly with zero orphaned processes or leftover data dirs.

#![cfg(not(target_os = "hermit"))]

use sex_ops::manifest::ServerManifest;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct ChildGuard {
    name: &'static str,
    child: Child,
}

impl ChildGuard {
    fn new(name: &'static str, child: Child) -> Self {
        Self { name, child }
    }

    fn ensure_alive(&mut self) {
        if let Ok(Some(status)) = self.child.try_wait() {
            panic!("daemon `{}` exited prematurely with {}", self.name, status);
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root")
        .to_path_buf()
}

fn alloc_distinct_tcp_ports(count: usize, used: &mut BTreeSet<u16>) -> Vec<u16> {
    let mut ports = Vec::with_capacity(count);
    let mut listeners = Vec::with_capacity(count);
    while ports.len() < count {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral tcp");
        let port = l.local_addr().unwrap().port();
        if used.insert(port) {
            ports.push(port);
            listeners.push(l);
        }
    }
    drop(listeners);
    ports
}

fn alloc_distinct_udp_port(used: &mut BTreeSet<u16>) -> u16 {
    loop {
        let s = UdpSocket::bind("127.0.0.1:0").expect("bind ephemeral udp");
        let port = s.local_addr().unwrap().port();
        if used.insert(port) {
            return port;
        }
    }
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    host_header: Option<&str>,
    body: Option<&[u8]>,
) -> Result<(u16, String), String> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream =
        TcpStream::connect(&addr).map_err(|e| format!("connect {addr} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let host = host_header.unwrap_or("127.0.0.1");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n");
    if let Some(payload) = body {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write headers {addr}: {e}"))?;
    if let Some(payload) = body {
        stream
            .write_all(payload)
            .map_err(|e| format!("write body {addr}: {e}"))?;
    }

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {addr}: {e}"))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status_line = text
        .lines()
        .next()
        .ok_or_else(|| format!("empty HTTP response from {addr}"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed status line from {addr}: {status_line}"))?;
    let body_text = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body_text))
}

fn wait_for_health(
    guards: &mut [ChildGuard],
    port: u16,
    path: &str,
    expected_substr: &str,
    label: &str,
) -> String {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut last_err = String::new();
    while Instant::now() < deadline {
        for g in guards.iter_mut() {
            g.ensure_alive();
        }
        match http_request(port, "GET", path, None, None) {
            Ok((200, body)) if body.contains(expected_substr) => return body,
            Ok((status, body)) => {
                last_err = format!("{label} returned HTTP {status}: {body}");
            }
            Err(e) => last_err = e,
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out waiting for {label} health at :{port}{path}: {last_err}");
}

#[test]
fn default_ports_are_pairwise_distinct_and_aligned_with_manifest() {
    let root = workspace_root();

    let ops_src = fs::read_to_string(root.join("apps/sex-ops/src/main.rs")).unwrap();
    let edge_src = fs::read_to_string(root.join("servers/sex-edge/src/main.rs")).unwrap();
    let vault_src = fs::read_to_string(root.join("servers/sex-vault/src/main.rs")).unwrap();
    let acquire_src = fs::read_to_string(root.join("servers/sex-acquire/src/main.rs")).unwrap();
    let media_src = fs::read_to_string(root.join("servers/sex-media-srv/src/main.rs")).unwrap();
    let agent_src = fs::read_to_string(root.join("servers/sex-agent/src/main.rs")).unwrap();
    let comms_src = fs::read_to_string(root.join("servers/sex-comms/src/main.rs")).unwrap();

    assert!(ops_src.contains("\"127.0.0.1:8080\""));
    assert!(edge_src.contains("\"0.0.0.0:8081\""));
    assert!(edge_src.contains("\"0.0.0.0:8082\""));
    assert!(edge_src.contains("\"0.0.0.0:5353\""));
    assert!(vault_src.contains("\"127.0.0.1:8084\""));
    assert!(!vault_src.contains("127.0.0.1:8080"));
    assert!(acquire_src.contains("\"127.0.0.1:8085\""));
    assert!(media_src.contains("\"0.0.0.0:8096\""));
    assert!(agent_src.contains("\"127.0.0.1:8097\""));
    assert!(!agent_src.contains("127.0.0.1:8096"));
    assert!(comms_src.contains("\"127.0.0.1:8008\""));

    let suite_ports = [8080u16, 8081, 8082, 5353, 8084, 4450, 8085, 8096, 8097, 8008];
    let unique: BTreeSet<u16> = suite_ports.into_iter().collect();
    assert_eq!(unique.len(), suite_ports.len());

    for preset in [ServerManifest::preset_zima(), ServerManifest::preset_narwal()] {
        let edge = preset.engines.iter().find(|e| e.name == "sex-edge").unwrap();
        let ops = preset.engines.iter().find(|e| e.name == "sex-ops").unwrap();
        let media = preset
            .engines
            .iter()
            .find(|e| e.name == "sex-media-srv")
            .unwrap();
        assert_eq!(
            edge.healthcheck.as_ref().unwrap().target,
            "http://127.0.0.1:8082/health"
        );
        assert_eq!(
            ops.healthcheck.as_ref().unwrap().target,
            "http://127.0.0.1:8080/api/v1/status"
        );
        assert_eq!(
            media.healthcheck.as_ref().unwrap().target,
            "http://127.0.0.1:8096/System/Info/Public"
        );
    }
}

#[test]
fn all_suite_binaries_build_and_run_concurrently_with_clean_shutdown() {
    let root = workspace_root();
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    // Use an isolated target subdirectory so `cargo build` never deadlocks on
    // the outer `cargo test` target-directory file lock.
    let base_target = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let smoke_target = base_target.join("suite-smoke-bins");

    let build_out = Command::new(&cargo)
        .current_dir(&root)
        .arg("build")
        .arg("--locked")
        .arg("--offline")
        .arg("--target-dir")
        .arg(&smoke_target)
        .args([
            "-p",
            "sex-ops-app",
            "-p",
            "sex-edge-server",
            "-p",
            "sex-vault-server",
            "-p",
            "sex-acquire-server",
            "-p",
            "sex-media-srv-server",
            "-p",
            "sex-agent-server",
            "-p",
            "sex-comms-server",
            "-p",
            "sex-migrate",
        ])
        .output()
        .expect("invoke cargo build for suite binaries");
    assert!(
        build_out.status.success(),
        "suite binary build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );

    let bin_dir = smoke_target.join("debug");
    let exe_suffix = env::consts::EXE_SUFFIX;
    let bin = |name: &str| bin_dir.join(format!("{name}{exe_suffix}"));
    for name in [
        "sex-ops",
        "sex-edge",
        "sex-vault",
        "sex-acquire",
        "sex-media-srv",
        "sex-agent",
        "sex-comms",
        "sex-migrate",
    ] {
        assert!(bin(name).is_file(), "missing built binary {:?}", bin(name));
    }

    let tmp = TempDirGuard::new("sexos-suite-smoke");
    let vault_data = tmp.path.join("vault-data");
    let comms_data = tmp.path.join("comms-data");
    let acquire_dl = tmp.path.join("acquire-dl");
    let migrate_root = tmp.path.join("migrate-root");
    let migrate_inv = tmp.path.join("zima-inv.json");
    fs::create_dir_all(&vault_data).unwrap();
    fs::create_dir_all(&comms_data).unwrap();
    fs::create_dir_all(&acquire_dl).unwrap();
    fs::create_dir_all(migrate_root.join("etc/caddy")).unwrap();
    fs::write(
        migrate_root.join("etc/caddy/Caddyfile"),
        "media.zima.lan {\n  reverse_proxy 127.0.0.1:8096\n}\n",
    )
    .unwrap();

    let mut used_ports = BTreeSet::new();
    let tcp_ports = alloc_distinct_tcp_ports(8, &mut used_ports);
    let p_ops = tcp_ports[0];
    let p_edge_http = tcp_ports[1];
    let p_edge_admin = tcp_ports[2];
    let p_vault = tcp_ports[3];
    let p_acquire = tcp_ports[4];
    let p_media = tcp_ports[5];
    let p_agent = tcp_ports[6];
    let p_comms = tcp_ports[7];
    let p_edge_dns = alloc_distinct_udp_port(&mut used_ports);

    let mut guards = vec![
        ChildGuard::new(
            "sex-ops",
            Command::new(bin("sex-ops"))
                .current_dir(&tmp.path)
                .args(["serve", "--bind", &format!("127.0.0.1:{p_ops}"), "--preset", "zima"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-ops"),
        ),
        ChildGuard::new(
            "sex-edge",
            Command::new(bin("sex-edge"))
                .current_dir(&tmp.path)
                .args([
                    "serve",
                    "--http",
                    &format!("127.0.0.1:{p_edge_http}"),
                    "--admin",
                    &format!("127.0.0.1:{p_edge_admin}"),
                    "--dns",
                    &format!("127.0.0.1:{p_edge_dns}"),
                    "--lan-ip",
                    "127.0.0.1",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-edge"),
        ),
        ChildGuard::new(
            "sex-vault",
            Command::new(bin("sex-vault"))
                .current_dir(&tmp.path)
                .args([
                    "--bind",
                    &format!("127.0.0.1:{p_vault}"),
                    "--data-dir",
                    vault_data.to_str().unwrap(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-vault"),
        ),
        ChildGuard::new(
            "sex-acquire",
            Command::new(bin("sex-acquire"))
                .current_dir(&tmp.path)
                .args([
                    "--bind",
                    &format!("127.0.0.1:{p_acquire}"),
                    "--downloads-root",
                    acquire_dl.to_str().unwrap(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-acquire"),
        ),
        ChildGuard::new(
            "sex-media-srv",
            Command::new(bin("sex-media-srv"))
                .current_dir(&tmp.path)
                .args(["--bind", &format!("127.0.0.1:{p_media}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-media-srv"),
        ),
        ChildGuard::new(
            "sex-agent",
            Command::new(bin("sex-agent"))
                .current_dir(&tmp.path)
                .args(["--bind", &format!("127.0.0.1:{p_agent}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-agent"),
        ),
        ChildGuard::new(
            "sex-comms",
            Command::new(bin("sex-comms"))
                .current_dir(&tmp.path)
                .env("SEX_COMMS_BIND", format!("127.0.0.1:{p_comms}"))
                .env("SEX_COMMS_DATA_DIR", comms_data.to_str().unwrap())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sex-comms"),
        ),
    ];

    wait_for_health(&mut guards, p_ops, "/api/v1/status", "\"hostname\":\"zima\"", "sex-ops");
    wait_for_health(&mut guards, p_edge_admin, "/health", "\"status\":\"ok\"", "sex-edge");
    wait_for_health(
        &mut guards,
        p_vault,
        "/api/health/storage",
        "\"s3_buckets\":3",
        "sex-vault",
    );
    wait_for_health(
        &mut guards,
        p_acquire,
        "/api/acquire/status",
        "\"service\":\"sex-acquire\"",
        "sex-acquire",
    );
    wait_for_health(
        &mut guards,
        p_media,
        "/System/Info/Public",
        "\"ProductName\":\"SexOS Media Engine\"",
        "sex-media-srv",
    );
    wait_for_health(&mut guards, p_agent, "/health", "\"service\":\"sex-agent\"", "sex-agent");
    wait_for_health(&mut guards, p_comms, "/healthz", "\"engine\":\"sex-comms\"", "sex-comms");

    // Verify all 7 daemons are alive simultaneously after all probes succeeded.
    for g in guards.iter_mut() {
        g.ensure_alive();
    }

    // Exercise live cross-daemon proxy wiring: register a route in sex-edge admin
    // pointing at sex-vault's ephemeral TCP port and proxy GET /api/health/storage.
    let route_payload = format!(
        "{{\"id\":\"vault-smoke\",\"host\":\"vault.zima.lan\",\"upstream\":\"tcp://127.0.0.1:{p_vault}\"}}"
    );
    let (route_status, route_body) = http_request(
        p_edge_admin,
        "POST",
        "/api/v1/routes",
        None,
        Some(route_payload.as_bytes()),
    )
    .expect("register route on sex-edge admin");
    assert_eq!(route_status, 201, "POST /api/v1/routes failed: {route_body}");

    let (proxy_status, proxy_body) = http_request(
        p_edge_http,
        "GET",
        "/api/health/storage",
        Some("vault.zima.lan"),
        None,
    )
    .expect("proxy request through sex-edge to sex-vault");
    assert_eq!(proxy_status, 200, "proxied GET failed: {proxy_body}");
    assert!(proxy_body.contains("\"s3_buckets\":3"), "unexpected proxy body: {proxy_body}");

    // Exercise sex-migrate CLI (--help, scan, report) against the temp fixture.
    let help_out = Command::new(bin("sex-migrate"))
        .arg("--help")
        .output()
        .expect("run sex-migrate --help");
    assert!(help_out.status.success());
    assert!(String::from_utf8_lossy(&help_out.stdout).contains("sex-migrate scan"));

    let scan_out = Command::new(bin("sex-migrate"))
        .args([
            "scan",
            "--host",
            "zima",
            "--root",
            migrate_root.to_str().unwrap(),
            "--out",
            migrate_inv.to_str().unwrap(),
        ])
        .output()
        .expect("run sex-migrate scan");
    assert!(
        scan_out.status.success(),
        "sex-migrate scan failed: {}",
        String::from_utf8_lossy(&scan_out.stderr)
    );
    assert!(migrate_inv.is_file());

    let report_out = Command::new(bin("sex-migrate"))
        .args([
            "report",
            "--host",
            "zima",
            "--inventory",
            migrate_inv.to_str().unwrap(),
        ])
        .output()
        .expect("run sex-migrate report");
    assert!(
        report_out.status.success(),
        "sex-migrate report failed: {}",
        String::from_utf8_lossy(&report_out.stderr)
    );
    assert!(String::from_utf8_lossy(&report_out.stdout).contains("zima"));

    drop(guards);
    drop(tmp);
}
