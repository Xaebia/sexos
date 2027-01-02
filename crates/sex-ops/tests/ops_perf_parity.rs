// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive parity, adversarial edge-case hardening, and `black_box`
//! BEFORE->AFTER performance tests for `sex-ops`.

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

use sex_ops::fleet::{FleetManager, PatchworkChannel};
use sex_ops::manifest::{
    AuthMode, DenimPolicy, EngineSpec, HealthCheckKind, KillSwitchMode, RestartPolicy, RouteSpec,
    ServerManifest, ServerProfile, TlsMode, BASE_OS_SERVICES,
};
use sex_ops::network_admin::{AclAction, DnsRewrite, DnsStats, NetworkAdminState};
use sex_ops::supervisor::{BootWave, OpsEvent, OpsWorkspace, SupervisorError};
use sex_ops::telemetry::EngineMemoryStats;
use sex_ops::tui::{execute_command, strip_ansi};
use sex_ops::webui::{
    format_sse_event, handle_http, handle_http_with_auth, json_escape, parse_http_request,
    serialize_engines_json, serialize_fleet_json, serialize_logs_json, serialize_network_json,
    serialize_status_json, AuthMiddleware, AuthModePolicy, HttpMethod, HttpRequest,
};

// ============================================================================
// Reference BEFORE baselines (for bit-exact parity + BEFORE->AFTER benches)
// ============================================================================

fn ref_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn ref_kahn_boot_plan(manifest: &ServerManifest) -> Result<Vec<BootWave>, SupervisorError> {
    let mut all_declared: BTreeSet<&str> = BTreeSet::new();
    let mut enabled_names: BTreeSet<&str> = BTreeSet::new();
    for eng in &manifest.engines {
        all_declared.insert(eng.name.as_str());
        if eng.enabled {
            enabled_names.insert(eng.name.as_str());
        }
    }
    let mut indegree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for &name in &enabled_names {
        indegree.insert(name, 0);
        dependents.insert(name, Vec::new());
    }
    for eng in &manifest.engines {
        if !eng.enabled {
            continue;
        }
        let mut seen_deps = BTreeSet::new();
        for dep in &eng.depends_on {
            if !seen_deps.insert(dep.as_str()) {
                continue;
            }
            if BASE_OS_SERVICES.contains(&dep.as_str()) {
                continue;
            }
            if !all_declared.contains(dep.as_str()) {
                return Err(SupervisorError::MissingDependency {
                    engine: eng.name.clone(),
                    dependency: dep.clone(),
                });
            }
            if enabled_names.contains(dep.as_str()) {
                *indegree.get_mut(eng.name.as_str()).unwrap() += 1;
                dependents
                    .get_mut(dep.as_str())
                    .unwrap()
                    .push(eng.name.as_str());
            }
        }
    }
    let mut waves = Vec::new();
    let mut processed = 0usize;
    while processed < enabled_names.len() {
        let mut current_wave: Vec<&str> = indegree
            .iter()
            .filter_map(|(&name, &deg)| if deg == 0 { Some(name) } else { None })
            .collect();
        current_wave.sort_unstable();
        if current_wave.is_empty() {
            let cycle_nodes: Vec<String> = indegree.keys().map(|k| (*k).to_string()).collect();
            return Err(SupervisorError::DependencyCycle(cycle_nodes));
        }
        for &node in &current_wave {
            indegree.remove(node);
            processed += 1;
            if let Some(children) = dependents.get(node) {
                for &child in children {
                    if let Some(deg) = indegree.get_mut(child) {
                        *deg = deg.saturating_sub(1);
                    }
                }
            }
        }
        waves.push(BootWave {
            wave_index: waves.len(),
            engines: current_wave.into_iter().map(String::from).collect(),
        });
    }
    Ok(waves)
}

fn ref_match_rewrite<'a>(rewrites: &'a [DnsRewrite], hostname: &str) -> Option<&'a DnsRewrite> {
    let host = hostname.trim().trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    if let Some(exact) = rewrites
        .iter()
        .find(|r| r.enabled && r.pattern.to_ascii_lowercase() == host)
    {
        return Some(exact);
    }
    rewrites.iter().find(|r| {
        if !r.enabled {
            return false;
        }
        if let Some(suffix) = r.pattern.strip_prefix("*.") {
            if suffix.is_empty() {
                return false;
            }
            let s = suffix.to_ascii_lowercase();
            host.ends_with(&format!(".{}", s)) || host == s
        } else {
            false
        }
    })
}

fn ref_denim_policy_parse(s: &str) -> Option<DenimPolicy> {
    let norm: String = s
        .trim()
        .chars()
        .filter(|c| *c != '-' && *c != '_' && *c != ' ')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "pinned" => Some(DenimPolicy::Pinned),
        "standard" => Some(DenimPolicy::Standard),
        "aggressiveidle" => Some(DenimPolicy::AggressiveIdle),
        "deepfreeze" => Some(DenimPolicy::DeepFreeze),
        _ => None,
    }
}

fn ref_json_escape_c0(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            other => out.push(other),
        }
    }
    out
}

fn build_layered_manifest(count: usize, add_cycle: bool) -> ServerManifest {
    let mut m = ServerManifest::preset_narwal();
    m.engines.clear();
    for i in 0..count {
        let mut e = EngineSpec::new(
            format!("eng-{:03}", i),
            format!("/programs/eng-{:03}", i),
            ((i % 15) + 1) as u8,
        );
        if i % 11 == 10 {
            e.enabled = false;
        }
        if i >= 4 {
            e.depends_on.push(format!("eng-{:03}", i - 4));
            e.depends_on.push(format!("eng-{:03}", i - 3));
            // Duplicate dependency to verify O(1) edge deduplication parity.
            e.depends_on.push(format!("eng-{:03}", i - 4));
        } else {
            e.depends_on.push(String::from("sexnet"));
        }
        e.routes.push(RouteSpec {
            host: format!("svc-{:03}.narwallagram.com", i),
            upstream: format!("ring://eng-{:03}/http", i),
            tls: TlsMode::Acme,
            auth: AuthMode::Shibari,
            css_inject: None,
        });
        m.engines.push(e);
    }
    if add_cycle && count >= 8 {
        // `count - 4` is reachable from `eng-000` via stride-4 edges (0 -> 4 -> 8 -> ...).
        let target = count - 4;
        m.engines[target].enabled = true;
        m.engines[0].depends_on.push(format!("eng-{:03}", target));
    }
    m
}

// ============================================================================
// 1. Parity Tests
// ============================================================================

#[test]
fn parity_manifest_fingerprint_and_toml_roundtrip() {
    for mut m in [
        ServerManifest::preset_zima(),
        ServerManifest::preset_narwal(),
        build_layered_manifest(48, false),
    ] {
        // Inject quotes, backslashes, tabs, newlines, unicode, C0, DEL, and C1 chars.
        m.engines[0].description =
            String::from("Line1\nLine2\t\"quoted\" \\path © ↔ 🚀 \x07 \x7f \u{0085}\u{009b}");
        let toml = m.to_toml();
        assert_eq!(
            m.fingerprint(),
            ref_fnv1a(toml.as_bytes()),
            "streaming FNV-1a fingerprint must be bit-identical to to_toml()"
        );
        let reparsed = ServerManifest::parse(&toml).expect("round-trip parse failed");
        assert_eq!(reparsed.server, m.server);
        assert_eq!(reparsed.denim, m.denim);
        assert_eq!(reparsed.engines, m.engines);
        assert_eq!(reparsed.fingerprint(), m.fingerprint());
    }
}

#[test]
fn parity_kahn_boot_plan_small_and_large_dags_and_cycles() {
    for count in [0usize, 1, 8, 32, 64, 65, 128] {
        let m = build_layered_manifest(count, false);
        let ws = OpsWorkspace::new(m.clone());
        assert_eq!(ws.boot_plan(), ref_kahn_boot_plan(&m), "count={}", count);
        assert_eq!(ws.manifest.validate(), Ok(()));
    }

    for count in [8usize, 64, 96] {
        let cyclic = build_layered_manifest(count, true);
        let ws = OpsWorkspace::new(cyclic.clone());
        assert_eq!(
            ws.boot_plan(),
            ref_kahn_boot_plan(&cyclic),
            "cycle count={}",
            count
        );
        assert!(matches!(
            ws.boot_plan(),
            Err(SupervisorError::DependencyCycle(_))
        ));
    }

    // Missing dependency in both <=64 and >64 paths
    for count in [8usize, 70] {
        let mut m = build_layered_manifest(count, false);
        m.engines[count - 1]
            .depends_on
            .push(String::from("ghost-service"));
        let ws = OpsWorkspace::new(m.clone());
        assert_eq!(ws.boot_plan(), ref_kahn_boot_plan(&m));
        assert!(matches!(
            ws.boot_plan(),
            Err(SupervisorError::MissingDependency { .. })
        ));
    }
}

#[test]
fn parity_status_doctor_summary_matches_full_doctor() {
    let mut ws = OpsWorkspace::preset_narwal(1000);
    let check_parity = |w: &OpsWorkspace| {
        let doc = w.doctor();
        let json = serialize_status_json(w);
        let expected_h = format!("\"doctor_healthy\":{}", doc.healthy);
        let expected_n = format!("\"doctor_findings\":{}", doc.findings.len());
        assert!(
            json.contains(&expected_h) && json.contains(&expected_n),
            "status json mismatch: expected {} and {} in {}",
            expected_h,
            expected_n,
            json
        );
    };

    check_parity(&ws);

    // Inject multiple fault classes simultaneously
    ws.manifest.engine_mut("sex-agent").unwrap().max_restarts = 1;
    let _ = ws.report_health("sex-agent", false, "err1", 2000);
    let _ = ws.report_health("sex-agent", false, "err2", 2100);
    let _ = ws.report_health("sex-agent", false, "err3", 2200);
    check_parity(&ws);

    let _ = ws.stop_engine("sex-media-srv", 2300);
    let _ = ws.update_vpn_policy(
        "sex-acquire",
        Some(KillSwitchMode::Off),
        None,
        Some(false),
        2400,
    );
    ws.telemetry.host.disks[0].smart_healthy = false;
    ws.manifest.engines[0].pku_key = 99;
    ws.manifest.engines[0].routes.push(RouteSpec {
        host: String::from("dash.narwallagram.com"),
        upstream: String::from("ring://dup/ui"),
        tls: TlsMode::Internal,
        auth: AuthMode::None,
        css_inject: None,
    });
    check_parity(&ws);
}

#[test]
fn parity_logs_filter_and_bounds() {
    let mut ws = OpsWorkspace::preset_zima(1000);
    for i in 0..300u64 {
        let eng = if i % 2 == 0 {
            "sex-media-srv"
        } else {
            "sex-vault"
        };
        let _ = ws.sweep_denim(Some(eng), 2000 + i);
    }
    assert_eq!(ws.events.len(), 256);

    for url in [
        "/api/v1/logs?limit=0",
        "/api/v1/logs?limit=1",
        "/api/v1/logs?engine=sex-vault&limit=10",
        "/api/v1/logs?kind=denim&limit=50",
        "/api/v1/logs?engine=sex-media-srv&kind=denim&limit=500",
        "/api/v1/logs?engine=nonexistent&limit=10",
    ] {
        let req = HttpRequest::new(HttpMethod::Get, url, "");
        let actual = serialize_logs_json(&ws, &req);
        if url.contains("limit=0") || url.contains("nonexistent") {
            assert_eq!(actual, "[]", "url={}", url);
        } else {
            assert!(actual.starts_with('[') && actual.ends_with(']'));
            if url.contains("engine=sex-vault") {
                assert!(actual.contains("\"engine\":\"sex-vault\""));
                assert!(!actual.contains("\"engine\":\"sex-media-srv\""));
            }
        }
    }
}

#[test]
fn parity_dns_match_rewrite_case_and_boundaries() {
    let mut net = NetworkAdminState::default_fleet(1000);
    net.add_rewrite("*.Sub.Zima.LAN", "100.64.0.99", "A", "sub")
        .unwrap();
    net.add_rewrite("disabled.zima.lan", "100.64.0.77", "A", "off")
        .unwrap();
    net.rewrites.last_mut().unwrap().enabled = false;

    let probes = [
        "dash.zima.lan",
        "DASH.ZIMA.LAN.",
        "media.zima.lan",
        "zima.lan",
        "notzima.lan",
        "a.b.sub.zima.lan.",
        "disabled.zima.lan",
        "torrent.narwallagram.com",
        "evilnarwallagram.com",
        "",
        "...",
    ];
    for p in probes {
        assert_eq!(
            net.match_rewrite(p),
            ref_match_rewrite(&net.rewrites, p),
            "probe={:?}",
            p
        );
    }
    assert!(net.match_rewrite("notzima.lan").is_none());
    assert!(net.match_rewrite("evilnarwallagram.com").is_none());
    assert_eq!(net.match_rewrite("DASH.ZIMA.LAN.").unwrap().id, "rw-3");
}

#[test]
fn parity_zero_alloc_enum_parsers() {
    for s in [
        "Pinned",
        " pinned ",
        "STANDARD",
        "aggressive-idle",
        "aggressive_idle",
        "Aggressive Idle",
        "deep-freeze",
        "unknown",
        "way-too-long-identifier-exceeding-32-bytes-limit",
    ] {
        assert_eq!(DenimPolicy::parse(s), ref_denim_policy_parse(s));
    }
    assert_eq!(KillSwitchMode::parse("split-app-bypass"), Some(KillSwitchMode::SplitAppBypass));
    assert_eq!(KillSwitchMode::parse("SPLIT_APP_BYPASS"), Some(KillSwitchMode::SplitAppBypass));
    assert_eq!(KillSwitchMode::parse("STRICT"), Some(KillSwitchMode::Strict));
    assert_eq!(KillSwitchMode::parse("none"), Some(KillSwitchMode::Off));
    assert_eq!(ServerProfile::parse("NAS"), Some(ServerProfile::Nas));
    assert_eq!(RestartPolicy::parse("On-Failure"), Some(RestartPolicy::OnFailure));
    assert_eq!(HealthCheckKind::parse("PDX"), Some(HealthCheckKind::Ring));
    assert_eq!(TlsMode::parse("TAILNET"), Some(TlsMode::Internal));
    assert_eq!(AuthMode::parse("PUBLIC"), Some(AuthMode::None));
    assert_eq!(PatchworkChannel::parse("CANARY"), Some(PatchworkChannel::Canary));
    assert_eq!(AclAction::parse("ACCEPT"), Some(AclAction::Allow));
    assert_eq!(AclAction::parse("DROP"), Some(AclAction::Deny));
    assert_eq!(AuthModePolicy::parse("SHIBARI"), Some(AuthModePolicy::Multipass));
}

// ============================================================================
// 2. Adversarial & Edge-Case Hardening Tests
// ============================================================================

#[test]
fn adversarial_overflow_safety_telemetry_dns_and_fleet() {
    let mut mem = EngineMemoryStats {
        engine: String::from("huge"),
        policy: DenimPolicy::DeepFreeze,
        ram_cap_mib: u32::MAX,
        active_working_set_kib: u64::MAX / 2,
        denim_uncompressed_kib: u64::MAX / 2,
        denim_slab_kib: 1024,
        zero_pages: 0,
        fill_pages: 0,
        lz4_pages: 0,
        sweep_count: u64::MAX,
    };
    let _ = mem.sweep_denim();
    assert!(mem.total_resident_kib() <= mem.logical_total_kib());
    assert!(mem.compression_ratio_x100() >= 400);
    assert_eq!(mem.sweep_count, u64::MAX);

    // Tiny logical memory must never grow physical resident footprint.
    let mut tiny = EngineMemoryStats {
        engine: String::from("tiny"),
        policy: DenimPolicy::Standard,
        ram_cap_mib: 1,
        active_working_set_kib: 3,
        denim_uncompressed_kib: 0,
        denim_slab_kib: 0,
        zero_pages: 0,
        fill_pages: 0,
        lz4_pages: 0,
        sweep_count: 0,
    };
    let _ = tiny.sweep_denim();
    assert!(tiny.total_resident_kib() <= 3);

    // DnsStats near u64::MAX must stay exact without overflow/premature saturation.
    let dns = DnsStats {
        total_queries: u64::MAX,
        blocked_queries: u64::MAX / 2,
        cached_queries: 0,
        avg_latency_us: 100,
        upstream_doh: vec![],
        adblock_enabled: true,
        dnssec_enabled: true,
    };
    assert_eq!(dns.block_rate_pct_x10(), 499);
    let dns_even = DnsStats {
        total_queries: u64::MAX - 1,
        blocked_queries: (u64::MAX - 1) / 2,
        ..dns
    };
    assert_eq!(dns_even.block_rate_pct_x10(), 500);

    // Fleet replication near u64::MAX TXG must saturate without panic.
    let mut fleet = FleetManager::for_host("zima", 1000);
    fleet.replications[0].last_txg = u64::MAX;
    let job = fleet
        .trigger_replication("rep-vault-offsite", u64::MAX, 2000)
        .unwrap();
    assert_eq!(job.last_txg, u64::MAX);
}

#[test]
fn adversarial_c0_del_c1_ansi_json_and_sse_hardening() {
    // JSON escaping: C0, DEL (0x7F), and C1 (U+0080..=U+009F) are escaped; >= U+00A0 kept.
    let input = "ok\"\\\n\r\t\x00\x1f\x7f\u{0080}\u{009b}\u{009f}©↔🚀";
    let escaped = json_escape(input);
    assert_eq!(
        escaped,
        "ok\\\"\\\\\\n\\r\\t\\u0000\\u001f\\u007f\\u0080\\u009b\\u009f©↔🚀"
    );

    // ANSI stripping: CSI, OSC (BEL + ST), charset ESC, 2-byte ESC, 8-bit C1 CSI, DEL, C1.
    let hostile_ansi = "\x1b[31mRed\x1b[0m \x1b]52;c;cHdu\x07\x1b]8;;http://evil\x1b\\link\x1b(B\x1b=\u{009b}32mC1\x7f\u{0085}\x00ok\n\t↔";
    assert_eq!(strip_ansi(hostile_ansi), "Red linkC1ok\n\t↔");

    // Multi-byte UTF-8 right after ESC charset / CSI / OSC / C1 must never panic on char boundary.
    assert_eq!(strip_ansi("\x1b(é"), "é");
    assert_eq!(strip_ansi("\x1b)🚀ok"), "🚀ok");
    assert_eq!(strip_ansi("\x1b("), "");
    assert_eq!(strip_ansi("\x1bé"), "é");
    assert_eq!(strip_ansi("\x1b[é"), "");
    assert_eq!(strip_ansi("\u{009b}é"), "");

    // SSE frame injection via CR/LF in event kind must be neutralized.
    let ev = OpsEvent {
        id: 7,
        timestamp_ms: 1234,
        kind: String::from("bad\r\ndata: injected\nevent: fake"),
        engine: Some(String::from("sex-ops")),
        message: String::from("msg\x7f\u{009b}"),
    };
    let frame = format_sse_event(&ev);
    let lines: Vec<&str> = frame.lines().collect();
    assert_eq!(lines.len(), 4); // id, event, data, empty separator
    assert!(lines[1].starts_with("event: baddata: injectedevent: fake"));
    assert!(lines[2].contains("\\u007f\\u009b"));
}

#[test]
fn adversarial_http_smuggling_auth_and_json_extract_param() {
    // Reject HTTP request smuggling / control chars / invalid versions / bad headers.
    let malformed: &[&[u8]] = &[
        b"GET /api/v1/status HTTP/1.1\r\nHost: a\nInjected: b\r\n\r\n",
        b"GET /api/v1/status HTTP/1.1\r\nHost: a\rInjected: b\r\n\r\n",
        b"GET /api/v1/\x00status HTTP/1.1\r\nHost: a\r\n\r\n",
        b"GET /api/v1/status HTTP/1.1\r\nBad Header: x\r\n\r\n",
        b"GET /api/v1/status HTTP/1.1\r\n: emptykey\r\n\r\n",
        b"GET /api/v1/status HTTP/1.1\r\nX-Test: val\x7f\r\n\r\n",
        "GET /api/v1/status HTTP/1.1\r\nX-Test: val\u{0085}\r\n\r\n".as_bytes(),
        b"GET /api/v1/status HTTP/9.9\r\n\r\n",
        b"GET /api/v1/status HTTP/1.1 EXTRA\r\n\r\n",
        b"\xff\xfe\xfd",
    ];
    for raw in malformed {
        assert!(
            parse_http_request(raw).is_none(),
            "must reject malformed HTTP: {:?}",
            raw
        );
    }

    // Auth middleware rejects control/C1 bytes in tokens & enforces exact secret match.
    let mut ws = OpsWorkspace::preset_zima(1000);
    let auth = AuthMiddleware::multipass(Some(String::from("mp_secret_123")));

    let mut bad_tok = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
    bad_tok.headers.insert(
        String::from("authorization"),
        String::from("Bearer mp_secret_123\r\n"),
    );
    assert_eq!(handle_http_with_auth(&mut ws, &bad_tok, &auth, 1100).status, 401);

    let mut wrong_tok = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
    wrong_tok.headers.insert(
        String::from("authorization"),
        String::from("Bearer mp_secret_124"),
    );
    assert_eq!(handle_http_with_auth(&mut ws, &wrong_tok, &auth, 1100).status, 401);

    let mut ok_tok = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
    ok_tok.headers.insert(
        String::from("authorization"),
        String::from("BEARER mp_secret_123"),
    );
    assert_eq!(handle_http_with_auth(&mut ws, &ok_tok, &auth, 1100).status, 200);

    // JSON extract_param must ignore keys inside string values & nested objects, and unescape strings.
    let tricky_body = r#"{"note":"\"policy\":\"Pinned\"","nested":{"policy":"Standard"},"policy":"DeepFreeze"}"#;
    let resp = handle_http(
        &mut ws,
        &HttpRequest::new(HttpMethod::Post, "/api/v1/engines/sex-media-srv/denim", tricky_body),
        1200,
    );
    assert_eq!(resp.status, 200);
    assert!(resp.body.contains("\"policy\":\"DeepFreeze\""), "body={}", resp.body);

    let escaped_reason = r#"{"reason":"upgrade \"v2\" \\ ok"}"#;
    let snap_resp = handle_http(
        &mut ws,
        &HttpRequest::new(HttpMethod::Post, "/api/v1/snapshots", escaped_reason),
        1300,
    );
    assert_eq!(snap_resp.status, 200);
    assert_eq!(ws.snapshots.last().unwrap().reason, "upgrade \"v2\" \\ ok");

    // Unknown backslash escape followed by multi-byte UTF-8 (in key or value) must never panic.
    let utf8_esc_body = "{\"reason\":\"\\é\",\"\\🚀\":\"x\"}";
    let utf8_snap = handle_http(
        &mut ws,
        &HttpRequest::new(HttpMethod::Post, "/api/v1/snapshots", utf8_esc_body),
        1301,
    );
    assert_eq!(utf8_snap.status, 200);
    let utf8_key_body = "{\"\\é\":\"ignored\",\"reason\":\"\\🚀ok\"}";
    let utf8_snap2 = handle_http(
        &mut ws,
        &HttpRequest::new(HttpMethod::Post, "/api/v1/snapshots", utf8_key_body),
        1302,
    );
    assert_eq!(utf8_snap2.status, 200);
    assert_eq!(ws.snapshots.last().unwrap().reason, "ok");
}

#[test]
fn adversarial_toml_parser_and_tui_safety() {
    let bad_tomls = [
        "[server]\nram_total_mib = 4294967296\n",
        "[server]\nram_total_mib = _100\n",
        "[server]\nram_total_mib = 100_\n",
        "[server]\nram_total_mib = 1__00\n",
        "[denim]\ntarget_ratio_x10 = 70000\n",
        "[engine.a.healthcheck]\nretries = 300\n",
        "[engine.a]\npku_key = 16\n",
        "[engine.bad name]\nenabled = true\n",
        "[server]\nhostname = \"bad\x07ctrl\"\n",
        "[server]\nhostname = \"bad\x7fdel\"\n",
        "[server]\nhostname = \"bad\\uD800\"\n",
        "[server]\nhostname = \"bad\\u12\"\n",
        "[engine.a.timers]\n\"t\" = { schedule = \"cron:* * * * *\x7f\", command = \"x\" }\n",
    ];
    for doc in bad_tomls {
        assert!(
            ServerManifest::parse(doc).is_err(),
            "must reject malformed TOML: {:?}",
            doc
        );
    }

    // Explicit `binary = ""` must be preserved (NOT rewritten to `/programs/<a>`) and fail validate().
    let empty_bin = ServerManifest::parse("[server]\nhostname = \"h\"\n[engine.a]\nbinary = \"\"\n")
        .expect("parse should preserve explicit empty binary for validate()");
    assert_eq!(empty_bin.engine("a").unwrap().binary, "");
    let errs = empty_bin.validate().expect_err("empty binary must fail validate()");
    assert!(errs.iter().any(|e| e.message.contains("empty binary path")));

    // Omitted `binary` still gets default `/programs/<a>`.
    let omitted_bin = ServerManifest::parse("[server]\nhostname = \"h\"\n[engine.a]\nenabled = true\n")
        .expect("parse with omitted binary should succeed");
    assert_eq!(omitted_bin.engine("a").unwrap().binary, "/programs/a");
    assert_eq!(omitted_bin.validate(), Ok(()));

    // TUI status must not panic even if manifest has an extra engine not in runtimes/telemetry.
    let mut ws = OpsWorkspace::preset_zima(1000);
    ws.manifest
        .engines
        .push(EngineSpec::new("orphan-eng", "/programs/orphan", 9));
    let out = execute_command(&mut ws, "sv status", 1500, false);
    assert!(out.ok);
}

// ============================================================================
// 3. `--release` `black_box` BEFORE -> AFTER Benchmarks
// ============================================================================

#[test]
fn bench_before_vs_after_black_box() {
    let scale = if cfg!(debug_assertions) { 1u32 } else { 100u32 };

    let narwal = ServerManifest::preset_narwal();
    let dag128_manifest = build_layered_manifest(128, false);
    let dag128 = OpsWorkspace::new(dag128_manifest.clone());

    let mut net64 = NetworkAdminState::default_fleet(1000);
    for i in 0..64 {
        let _ = net64.add_rewrite(&format!("*.svc{:02}.zima.lan", i), "100.64.0.10", "A", "svc");
    }

    let mut ws = OpsWorkspace::preset_narwal(1000);
    for i in 0..256u64 {
        let _ = ws.sweep_denim(Some("sex-media-srv"), 2000 + i);
    }
    let logs_req = HttpRequest::new(HttpMethod::Get, "/api/v1/logs?kind=denim&limit=50", "");
    let clean_str = "Unified Server Dashboard Workspace, DAG supervisor, telemetry & OTA";

    fn measure<F: FnMut()>(iters: u32, mut f: F) -> f64 {
        for _ in 0..(iters / 10).max(2) {
            f();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        t0.elapsed().as_nanos() as f64 / iters as f64
    }

    // 1. manifest_fingerprint: BEFORE (to_toml + fnv1a) vs AFTER (streaming Fnv1aSink)
    let fp_before = measure(20 * scale, || {
        let s = black_box(&narwal).to_toml();
        black_box(ref_fnv1a(s.as_bytes()));
    });
    let fp_after = measure(20 * scale, || {
        black_box(black_box(&narwal).fingerprint());
    });

    // 2. boot_plan_128: BEFORE (BTreeMap/BTreeSet O(V^2 log V)) vs AFTER (flat CSR O(V log V + E))
    let bp_before = measure(5 * scale, || {
        black_box(ref_kahn_boot_plan(black_box(&dag128_manifest)).unwrap());
    });
    let bp_after = measure(5 * scale, || {
        black_box(black_box(&dag128).boot_plan().unwrap());
    });

    // 3. match_rewrite_64_wildcard: BEFORE (to_ascii_lowercase + format!) vs AFTER (zero-alloc)
    let dns_before = measure(100 * scale, || {
        black_box(ref_match_rewrite(black_box(&net64.rewrites), black_box("app.svc63.ZIMA.LAN.")).unwrap());
    });
    let dns_after = measure(100 * scale, || {
        black_box(net64.match_rewrite(black_box("app.svc63.ZIMA.LAN.")).unwrap());
    });

    // 4. denim_policy_parse: BEFORE (heap String normalize) vs AFTER (stack LUT)
    let pol_before = measure(500 * scale, || {
        black_box(ref_denim_policy_parse(black_box("aggressive-idle")).unwrap());
    });
    let pol_after = measure(500 * scale, || {
        black_box(DenimPolicy::parse(black_box("aggressive-idle")).unwrap());
    });

    // 5. json_escape_clean: BEFORE (char-by-char) vs AFTER (256B LUT bulk copy)
    let esc_before = measure(500 * scale, || {
        black_box(ref_json_escape_c0(black_box(clean_str)));
    });
    let esc_after = measure(500 * scale, || {
        black_box(json_escape(black_box(clean_str)));
    });

    // 6. Hot JSON serializers (smoke-timed under black_box)
    let st_ns = measure(20 * scale, || {
        black_box(serialize_status_json(black_box(&ws)));
    });
    let eng_ns = measure(20 * scale, || {
        black_box(serialize_engines_json(black_box(&ws)));
    });
    let flt_ns = measure(20 * scale, || {
        black_box(serialize_fleet_json(black_box(&ws)));
    });
    let net_ns = measure(20 * scale, || {
        black_box(serialize_network_json(black_box(&ws)));
    });
    let log_ns = measure(20 * scale, || {
        black_box(serialize_logs_json(black_box(&ws), black_box(&logs_req)));
    });

    println!("=== sex-ops black_box BEFORE -> AFTER ===");
    println!("boot_plan_128:      {:.1} ns -> {:.1} ns ({:.2}x)", bp_before, bp_after, bp_before / bp_after.max(0.1));
    println!("match_rewrite_64:   {:.1} ns -> {:.1} ns ({:.2}x)", dns_before, dns_after, dns_before / dns_after.max(0.1));
    println!("denim_policy_parse: {:.1} ns -> {:.1} ns ({:.2}x)", pol_before, pol_after, pol_before / pol_after.max(0.1));
    println!("json_escape_clean:  {:.1} ns -> {:.1} ns ({:.2}x)", esc_before, esc_after, esc_before / esc_after.max(0.1));
    println!("fingerprint_narwal: {:.1} ns -> {:.1} ns (streaming zero-alloc)", fp_before, fp_after);
    println!(
        "json_hot_paths:     status={:.1}ns engines={:.1}ns fleet={:.1}ns network={:.1}ns logs256={:.1}ns",
        st_ns, eng_ns, flt_ns, net_ns, log_ns
    );

    if !cfg!(debug_assertions) {
        assert!(bp_after < bp_before, "boot_plan_128 must be faster than reference");
        assert!(dns_after < dns_before, "match_rewrite must be faster than reference");
        assert!(pol_after < pol_before, "DenimPolicy::parse must be faster than reference");
        assert!(esc_after < esc_before, "json_escape must be faster than reference");
    }
}
