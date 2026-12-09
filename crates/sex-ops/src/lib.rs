// SPDX-License-Identifier: GPL-3.0-only
//! **SexOS Server Edition — Engine 2 (`sex-ops`)**
//!
//! Unified Server Dashboard Workspace & declarative `/system/server.toml`
//! control plane replacing Cockpit + Portainer + CasaOS + Homarr + Glances +
//! Dashdot + Watchtower/autoheal in a `#![no_std]` + `alloc` core.
//!
//! Modules:
//! - [`manifest`]: Zero-dep `/system/server.toml` TOML parser, serializer,
//!   validator, and built-in `zima` / `narwal` presets.
//! - [`supervisor`]: Kahn topological sort parallel boot waves, lifecycle state
//!   machine, exponential backoff/quarantine, `doctor()`/`fix()` self-healing,
//!   and `SXSX` v1 hotswap + `SEXFS2` CoW snapshot rollback coordinator.
//! - [`telemetry`]: Per-engine working-set vs. `Denim` compressed-slab
//!   accounting, host CPU/RAM/swap/SMART summary, `collar` capability audit,
//!   and `vpn_policy` kill-switch inspector.
//! - [`webui`]: Embedded zero-CDN dark-mode Dashboard Workspace HTML5/CSS/JS,
//!   JSON REST API router (`/api/v1/*`), and SSE `/api/v1/events` stream.
//! - [`tui`]: Headless `sexgate` SSH / serial `sv` command shell & ANSI renderer.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod manifest;
pub mod supervisor;
pub mod telemetry;
pub mod tui;
pub mod webui;

pub use manifest::{DenimPolicy, EngineSpec, KillSwitchMode, ServerManifest, ServerProfile};
pub use supervisor::{BootWave, EngineState, OpsWorkspace, SupervisorError};
pub use telemetry::TelemetryStore;
pub use tui::{execute_command, CommandOutput};
pub use webui::{handle_http, HttpMethod, HttpRequest, HttpResponse};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{HealthCheckKind, RouteSpec, TimerSchedule, TlsMode};
    use crate::supervisor::HotswapPhase;
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn zima_and_narwal_presets_validate_and_roundtrip_toml() {
        for preset in [ServerManifest::preset_zima(), ServerManifest::preset_narwal()] {
            assert_eq!(preset.validate(), Ok(()));
            assert_eq!(preset.engines.len(), 8);
            let toml = preset.to_toml();
            let parsed = ServerManifest::parse(&toml).expect("round-trip parse failed");
            assert_eq!(parsed.validate(), Ok(()));
            assert_eq!(parsed.server, preset.server);
            assert_eq!(parsed.denim, preset.denim);
            assert_eq!(parsed.engines.len(), preset.engines.len());
            for (a, b) in parsed.engines.iter().zip(preset.engines.iter()) {
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn parse_report_style_server_toml_with_after_and_kebab_denim() {
        let doc = r#"
# /system/server.toml — Single atomic OS + Engine + Route + Capability manifest
[server]
hostname = "narwal"
profile = "vps"
ram_total_mib = 15360
swap_total_mib = 0

[denim]
enabled = true
sweep_interval_ms = 3000
default_policy = "standard"

[engine.sex-edge]
binary = "/programs/sex-edge"
pku_key = 1
denim_policy = "pinned"
ram_cap_mib = 64

[engine.sex-acquire]
binary       = "/programs/sex-acquire"
pku_key      = 3
after        = ["sexnet", "sexfiles", "sexstore", "sex-edge"]
restart      = "always"
backoff_ms   = 500
max_restarts = 8
denim_policy = "aggressive-idle"
ram_cap_mib  = 64

[engine.sex-acquire.collar]
capabilities = ["+net:vpn-egress", "+fs:/srv/media:rw", "+store:acquire"]
vpn_egress = "nl-amsterdam"
vpn_killswitch = "strict"
dns_leak_guard = true

[engine.sex-acquire.healthcheck]
kind = "ring"
target = "ring://sex-acquire/health"
interval_secs = 20
timeout_ms = 1500
retries = 3

[engine.sex-acquire.timers]
"arr-poll" = { schedule = "cron:*/15 * * * *", command = "swingers arr-poll", enabled = true }

[engine.sex-acquire.routes]
"torrent.narwallagram.com" = { upstream = "ring://sex-acquire/rpc", tls = "acme", auth = "shibari" }
"arr.narwallagram.com"     = { upstream = "ring://sex-acquire/arr", tls = "acme", auth = "shibari" }
"#;
        let manifest = ServerManifest::parse(doc).expect("parse failed");
        assert_eq!(manifest.validate(), Ok(()));
        let acq = manifest.engine("sex-acquire").unwrap();
        assert_eq!(acq.denim_policy, DenimPolicy::AggressiveIdle);
        assert_eq!(acq.kill_switch, KillSwitchMode::Strict);
        assert!(acq.dns_leak_guard);
        assert_eq!(acq.routes.len(), 2);
        assert_eq!(acq.routes[0].tls, TlsMode::Acme);
        assert_eq!(acq.timers.len(), 1);
        assert_eq!(
            acq.timers[0].schedule,
            TimerSchedule::Cron(String::from("*/15 * * * *"))
        );
        assert_eq!(acq.healthcheck.as_ref().unwrap().kind, HealthCheckKind::Ring);
    }

    #[test]
    fn manifest_validation_rejects_duplicate_routes_and_bad_pku() {
        let mut m = ServerManifest::preset_zima();
        m.engines[0].pku_key = 99;
        let dup = RouteSpec {
            host: String::from("dash.zima.lan"),
            upstream: String::from("ring://dup/ui"),
            tls: TlsMode::Internal,
            auth: manifest::AuthMode::None,
            css_inject: None,
        };
        m.engines[0].routes.push(dup);
        let errs = m.validate().expect_err("expected validation errors");
        assert!(errs.iter().any(|e| e.message.contains("pku_key")));
        assert!(errs.iter().any(|e| e.message.contains("duplicate route")));
    }

    #[test]
    fn kahn_boot_plan_computes_parallel_waves_and_detects_cycles() {
        let ws = OpsWorkspace::preset_zima(1000);
        let waves = ws.boot_plan().expect("zima boot_plan should succeed");
        assert!(waves.len() >= 3);
        // Wave 0 must contain sex-edge (only depends on base OS services).
        assert_eq!(waves[0].engines, vec![String::from("sex-edge")]);
        // Wave 1 contains engines depending only on sex-edge + base OS services.
        assert!(waves[1].engines.contains(&String::from("sex-ops")));
        assert!(waves[1].engines.contains(&String::from("sex-vault")));
        assert!(waves[1].engines.contains(&String::from("sex-agent")));
        // Wave 2 contains engines depending on sex-vault.
        assert!(waves[2].engines.contains(&String::from("sex-media-srv")));
        assert!(waves[2].engines.contains(&String::from("sex-acquire")));
        assert!(waves[2].engines.contains(&String::from("drag-vmm")));
        // Disabled sex-comms is excluded.
        assert!(!waves
            .iter()
            .any(|w| w.engines.iter().any(|e| e == "sex-comms")));

        // Inject a cycle between sex-edge and sex-vault.
        let mut cyclic = ws.manifest.clone();
        cyclic
            .engine_mut("sex-edge")
            .unwrap()
            .depends_on
            .push(String::from("sex-vault"));
        let cyclic_ws = OpsWorkspace::new(cyclic);
        let err = cyclic_ws.boot_plan().expect_err("must detect cycle");
        assert!(matches!(err, SupervisorError::DependencyCycle(_)));
    }

    #[test]
    fn lifecycle_backoff_quarantine_and_doctor_fix_self_healing() {
        let mut ws = OpsWorkspace::preset_narwal(1000);
        assert!(ws.doctor().healthy);

        // Configure low max_restarts to test full Degraded -> Backoff -> Quarantined lifecycle.
        ws.manifest.engine_mut("sex-agent").unwrap().max_restarts = 2;
        ws.manifest.engine_mut("sex-agent").unwrap().backoff_ms = 500;
        // Healthcheck retries defaults to 3 if None.
        let s1 = ws
            .report_health("sex-agent", false, "timeout 1", 2000)
            .unwrap();
        assert_eq!(s1, EngineState::Degraded);
        let s2 = ws
            .report_health("sex-agent", false, "timeout 2", 3000)
            .unwrap();
        assert_eq!(s2, EngineState::Degraded);
        let s3 = ws
            .report_health("sex-agent", false, "timeout 3", 4000)
            .unwrap();
        assert_eq!(s3, EngineState::Backoff);
        assert_eq!(ws.runtimes["sex-agent"].current_backoff_ms, 500);

        // Advance past backoff window -> tick retries into Starting.
        ws.tick(4500, 1);
        assert_eq!(ws.runtimes["sex-agent"].state, EngineState::Starting);

        // Fail 3 more times -> hits max_restarts=2 -> Quarantined.
        ws.report_health("sex-agent", false, "crash 1", 5000).unwrap();
        ws.report_health("sex-agent", false, "crash 2", 6000).unwrap();
        let sq = ws.report_health("sex-agent", false, "crash 3", 7000).unwrap();
        assert_eq!(sq, EngineState::Quarantined);

        // Also weaken VPN kill-switch on sex-acquire and stop an enabled engine.
        ws.update_vpn_policy(
            "sex-acquire",
            Some(KillSwitchMode::Off),
            None,
            Some(false),
            7100,
        )
        .unwrap();
        ws.stop_engine("sex-media-srv", 7200).unwrap();

        let doc = ws.doctor();
        assert!(!doc.healthy);
        assert!(doc.findings.iter().any(|f| f.code == "ENGINE_QUARANTINED"));
        assert!(doc.findings.iter().any(|f| f.code == "VPN_KILLSWITCH_WEAK"));
        assert!(doc.findings.iter().any(|f| f.code == "DRIFT_STOPPED"));

        // Run sv fix -> repairs all 3 issues!
        let fix = ws.fix(8000);
        assert!(fix.actions_taken.len() >= 3);
        assert_eq!(fix.remaining_issues, 0);
        assert!(ws.doctor().healthy);
        assert_eq!(ws.runtimes["sex-agent"].state, EngineState::Healthy);
        assert_eq!(ws.runtimes["sex-media-srv"].state, EngineState::Healthy);
        assert_eq!(
            ws.manifest.engine("sex-acquire").unwrap().kill_switch,
            KillSwitchMode::Strict
        );
    }

    #[test]
    fn sxsx_hotswap_commit_and_rollback_with_sexfs2_snapshots() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let initial_snaps = ws.snapshots.len();
        assert_eq!(ws.runtimes["sex-media-srv"].generation, 1);

        // Successful hotswap: commits gen 2 and creates a pre-upgrade CoW snapshot.
        let cap = ws.begin_hotswap("sex-media-srv", 2000).unwrap();
        assert_eq!(cap.magic, *b"SXSX");
        assert_eq!(cap.version, 1);
        assert_eq!(ws.runtimes["sex-media-srv"].state, EngineState::Hotswapping);
        assert_eq!(ws.snapshots.len(), initial_snaps + 1);

        let committed = ws.complete_hotswap("sex-media-srv", true, 2500).unwrap();
        assert_eq!(committed.phase, HotswapPhase::Committed);
        assert_eq!(ws.runtimes["sex-media-srv"].generation, 2);
        assert_eq!(ws.runtimes["sex-media-srv"].state, EngineState::Healthy);

        // Failed hotswap: automatically rolls back to gen 2!
        ws.begin_hotswap("sex-media-srv", 3000).unwrap();
        let rolled = ws.complete_hotswap("sex-media-srv", false, 3500).unwrap();
        assert_eq!(rolled.phase, HotswapPhase::RolledBack);
        assert_eq!(ws.runtimes["sex-media-srv"].generation, 2);
        assert_eq!(ws.runtimes["sex-media-srv"].state, EngineState::Healthy);
    }

    #[test]
    fn denim_telemetry_and_collar_audit() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let sum = ws.telemetry.denim_summary();
        assert!(sum.total_saved_kib > 0);
        assert!(sum.aggregate_ratio_x100 > 300);
        assert_eq!(ws.telemetry.host.swap_used_mib, 0);

        let audit = ws.telemetry.audit_collar(&ws.manifest);
        assert!(audit.iter().all(|a| a.audit_ok && !a.runtime_mint));

        // Switch sex-media-srv to DeepFreeze and verify more RAM is reclaimed.
        let before = ws.telemetry.engines["sex-media-srv"].total_resident_kib();
        let reclaimed = ws
            .set_denim_policy("sex-media-srv", DenimPolicy::DeepFreeze, true, 2000)
            .unwrap();
        let after = ws.telemetry.engines["sex-media-srv"].total_resident_kib();
        assert!(reclaimed > 0);
        assert!(after < before);
    }

    #[test]
    fn webui_rest_api_and_sse_endpoints() {
        let mut ws = OpsWorkspace::preset_narwal(1000);

        let root = handle_http(&mut ws, &HttpRequest::new(HttpMethod::Get, "/", ""), 1100);
        assert_eq!(root.status, 200);
        assert!(root.body.contains("SexOS Server Workspace"));
        assert!(root
            .headers
            .iter()
            .any(|(k, _)| k == "Content-Security-Policy"));

        let st = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/status", ""),
            1100,
        );
        assert_eq!(st.status, 200);
        assert!(st.body.contains("\"hostname\":\"narwal\""));
        assert!(st.body.contains("\"swap_used_mib\":0"));

        let plan = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/boot-plan", ""),
            1100,
        );
        assert_eq!(plan.status, 200);
        assert!(plan.body.contains("\"waves\""));

        let stop = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/engines/sex-acquire/stop", ""),
            1200,
        );
        assert_eq!(stop.status, 200);
        assert!(stop.body.contains("\"state\":\"Stopped\""));

        let denim = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/engines/sex-media-srv/denim",
                "{\"policy\":\"AggressiveIdle\"}",
            ),
            1300,
        );
        assert_eq!(denim.status, 200);
        assert!(denim.body.contains("\"policy\":\"AggressiveIdle\""));

        let sse = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/events", ""),
            1400,
        );
        assert_eq!(sse.status, 200);
        assert_eq!(sse.content_type, "text/event-stream");
        assert!(sse.body.contains("event: status"));
        assert!(sse.body.contains("event: engine.stop"));
    }

    #[test]
    fn tui_commands_cover_full_sv_workflow() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let status = execute_command(&mut ws, "sv status", 1100, false);
        assert!(status.ok);
        assert!(status.text.contains("zima"));
        assert!(status.text.contains("sex-vault"));

        let plan = execute_command(&mut ws, "sv boot-plan", 1100, false);
        assert!(plan.ok);
        assert!(plan.text.contains("Wave 0"));

        let dis = execute_command(&mut ws, "sv disable sex-agent", 1200, false);
        assert!(dis.ok);
        assert!(!ws.manifest.engine("sex-agent").unwrap().enabled);

        let en = execute_command(&mut ws, "sv enable sex-agent", 1300, false);
        assert!(en.ok);
        assert!(ws.manifest.engine("sex-agent").unwrap().enabled);

        let denim = execute_command(&mut ws, "sv denim", 1400, false);
        assert!(denim.ok);
        assert!(denim.text.contains("Aggregate Ratio"));

        let routes = execute_command(&mut ws, "sv routes", 1400, false);
        assert!(routes.ok);
        assert!(routes.text.contains("dash.zima.lan"));

        let snap = execute_command(&mut ws, "sv snapshot create test-point", 1500, false);
        assert!(snap.ok);
        assert!(snap.text.contains("snap-txg-"));

        let narwal = execute_command(&mut ws, "sv preset narwal", 1600, false);
        assert!(narwal.ok);
        assert_eq!(ws.manifest.server.hostname, "narwal");

        let doc = execute_command(&mut ws, "sv doctor", 1700, false);
        assert!(doc.ok);
        assert!(doc.text.contains("ALL CHECKS PASSED"));
    }

    #[test]
    fn missing_dependency_detected_and_interval_timers_fire_on_tick() {
        let mut m = ServerManifest::preset_zima();
        m.engine_mut("sex-agent")
            .unwrap()
            .depends_on
            .push(String::from("nonexistent-engine"));
        let ws = OpsWorkspace::new(m);
        let err = ws.boot_plan().expect_err("must detect missing dep");
        assert!(matches!(
            err,
            SupervisorError::MissingDependency {
                engine,
                dependency
            } if engine == "sex-agent" && dependency == "nonexistent-engine"
        ));

        // Verify interval timer on sex-vault (`smart-poll`, every 300s) fires on tick.
        let mut zima = OpsWorkspace::preset_zima(1000);
        assert_eq!(zima.runtimes["sex-vault"].timer_runs, 0);
        zima.tick(301_000, 300);
        assert_eq!(zima.runtimes["sex-vault"].timer_runs, 1);
    }

    #[test]
    fn rest_api_hotswap_snapshot_rollback_and_preset_switch() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let snap_id = ws.snapshots[0].id.clone();

        // Disable sex-agent, then roll back to initial snapshot -> sex-agent restored enabled & Healthy.
        let tog = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/engines/sex-agent/toggle", ""),
            1100,
        );
        assert_eq!(tog.status, 200);
        assert!(!ws.manifest.engine("sex-agent").unwrap().enabled);

        let rb = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                &alloc::format!("/api/v1/snapshots/{}/rollback", snap_id),
                "",
            ),
            1200,
        );
        assert_eq!(rb.status, 200);
        assert!(ws.manifest.engine("sex-agent").unwrap().enabled);
        assert_eq!(ws.runtimes["sex-agent"].state, EngineState::Healthy);

        // Hotswap commit & simulated rollback over HTTP API.
        let hs_ok = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/engines/sex-ops/hotswap", ""),
            1300,
        );
        assert_eq!(hs_ok.status, 200);
        assert!(hs_ok.body.contains("\"phase\":\"Committed\""));
        assert_eq!(ws.runtimes["sex-ops"].generation, 2);

        let hs_fail = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/engines/sex-ops/hotswap?fail=true",
                "",
            ),
            1400,
        );
        assert_eq!(hs_fail.status, 200);
        assert!(hs_fail.body.contains("\"phase\":\"RolledBack\""));
        assert_eq!(ws.runtimes["sex-ops"].generation, 2);

        // Switch preset via REST API.
        let sw = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/preset/narwal", ""),
            1500,
        );
        assert_eq!(sw.status, 200);
        assert!(sw.body.contains("\"hostname\":\"narwal\""));
    }
}
