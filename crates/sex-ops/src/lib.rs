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

pub mod backend;
pub mod fleet;
pub mod manifest;
pub mod maya_glyphs;
pub mod network_admin;
pub mod supervisor;
pub mod telemetry;
pub mod tui;
pub mod webui;

pub use backend::{BackendKind, OpsBackend, PdxBridgeConfig, PdxIpcBackend, SimulatedBackend};
pub use fleet::{FleetManager, FleetNode, PatchworkChannel, ReplicationJob, X9Mount};
pub use manifest::{DenimPolicy, EngineSpec, KillSwitchMode, ServerManifest, ServerProfile};
pub use network_admin::{AclAction, DnsRewrite, JoinToken, NetworkAdminState, TailnetNode};
pub use supervisor::{BootWave, EngineState, OpsWorkspace, SupervisorError};
pub use telemetry::TelemetryStore;
pub use tui::{execute_command, strip_ansi, CommandOutput};
pub use webui::{
    handle_http, handle_http_with_auth, AuthMiddleware, AuthModePolicy, HttpMethod, HttpRequest,
    HttpResponse,
};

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

    #[test]
    fn fleet_manager_x9_replication_and_patchwork_ota_lifecycle() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let fleet_get = handle_http(&mut ws, &HttpRequest::new(HttpMethod::Get, "/api/v1/fleet", ""), 1100);
        assert_eq!(fleet_get.status, 200);
        assert!(fleet_get.body.contains("\"hostname\":\"zima\""));
        assert!(fleet_get.body.contains("\"hostname\":\"narwal\""));
        assert!(fleet_get.body.contains("x9-zima-media"));
        assert!(fleet_get.body.contains("rep-vault-offsite"));

        // Unmount and remount X9 mount.
        let unm = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/fleet/x9/x9-zima-media/unmount", ""),
            1200,
        );
        assert_eq!(unm.status, 200);
        assert!(unm.body.contains("\"state\":\"Unmounted\""));

        let rem = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/fleet/x9/x9-zima-media/remount", ""),
            1300,
        );
        assert_eq!(rem.status, 200);
        assert_eq!(ws.fleet.health_summary().mounts_healthy, 3);

        // Trigger SEXFS2 send/receive replication and verify TXG advances.
        let before_txg = ws.fleet.replications[0].last_txg;
        let rep = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/fleet/replication/rep-vault-offsite/trigger",
                "",
            ),
            1400,
        );
        assert_eq!(rep.status, 200);
        assert!(ws.fleet.replications[0].last_txg > before_txg);

        // Patchwork signed OTA channel switch -> stage -> rollout -> rollback.
        let ch = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/fleet/ota/channel",
                "{\"channel\":\"beta\"}",
            ),
            1500,
        );
        assert_eq!(ch.status, 200);
        assert!(ch.body.contains("\"channel\":\"beta\""));

        let stg = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/fleet/ota/stage", ""),
            1600,
        );
        assert_eq!(stg.status, 200);
        assert!(stg.body.contains("\"phase\":\"Staged\""));

        let roll = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/fleet/ota/rollout", ""),
            1700,
        );
        assert_eq!(roll.status, 200);
        assert!(roll.body.contains("\"phase\":\"Verified\""));
        assert!(ws.fleet.nodes.iter().all(|n| n.os_version == "0.9.5-beta.2"));

        let rb = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/fleet/ota/rollback", ""),
            1800,
        );
        assert_eq!(rb.status, 200);
        assert!(rb.body.contains("\"phase\":\"RolledBack\""));
    }

    #[test]
    fn headscale_tailnet_and_sexdns_adblock_admin_controls() {
        let mut ws = OpsWorkspace::preset_zima(1000);

        // Verify wildcard DNS rewrites for *.zima.lan and *.narwallagram.com.
        assert_eq!(
            ws.network.match_rewrite("media.zima.lan").unwrap().target,
            "100.64.0.10"
        );
        assert_eq!(
            ws.network
                .match_rewrite("torrent.narwallagram.com")
                .unwrap()
                .target,
            "100.64.0.20"
        );

        // Approve subnet route & toggle exit node via REST API.
        let rt = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/network/nodes/node-zima/approve-route",
                "{\"cidr\":\"10.42.0.0/16\"}",
            ),
            1100,
        );
        assert_eq!(rt.status, 200);
        assert!(ws.network.nodes[0]
            .approved_routes
            .contains(&String::from("10.42.0.0/16")));

        let ex = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/network/nodes/node-narwal/exit-node",
                "{\"approved\":true}",
            ),
            1200,
        );
        assert_eq!(ex.status, 200);
        assert!(ws.network.nodes[1].exit_node_approved);

        // Generate 1-tap Wink / preauth join token.
        let tok = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/network/tokens",
                "{\"user\":\"family\",\"tags\":\"tag:mobile\"}",
            ),
            1300,
        );
        assert_eq!(tok.status, 200);
        assert!(tok.body.contains("wink://leeloo.narwallagram.com/join"));
        assert!(tok.body.contains("leeloo-preauth-"));

        // Add & remove ACL rule, toggle AdBlock, add custom rewrite.
        let acl = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/network/acls",
                "{\"action\":\"deny\",\"src\":\"tag:guest\",\"dst\":\"tag:nas:*\",\"comment\":\"isolate guests\"}",
            ),
            1400,
        );
        assert_eq!(acl.status, 200);
        assert!(ws.network.acls.iter().any(|a| a.id == "acl-4"));

        let adb = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/network/dns/adblock", ""),
            1500,
        );
        assert_eq!(adb.status, 200);
        assert!(!ws.network.dns_stats.adblock_enabled);

        let rw = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/network/dns/rewrites",
                "{\"pattern\":\"photos.zima.lan\",\"target\":\"100.64.0.10\",\"record_type\":\"A\"}",
            ),
            1600,
        );
        assert_eq!(rw.status, 200);
        assert!(ws
            .network
            .rewrites
            .iter()
            .any(|r| r.pattern == "photos.zima.lan"));
    }

    #[test]
    fn ops_backend_simulated_and_pdx_bridge_hooks() {
        let mut ws = OpsWorkspace::preset_zima(1000);

        let mut sim = SimulatedBackend::new();
        let pd = sim.start_engine("sex-vault", "/programs/sex-vault", 2).unwrap();
        assert!(pd >= 200);
        assert!(sim.sweep_denim("sex-vault", DenimPolicy::AggressiveIdle).unwrap() > 0);
        assert!(sim.create_sexfs2_snapshot("tank/vault", "snap-1", "test").unwrap() >= 2000);
        assert!(sim.audit_collar("sex-vault", 2, &[String::from("+fs:/srv/cloud:rw")]).unwrap());
        ws.sync_with_backend(&mut sim, 1100).unwrap();
        assert_eq!(ws.backend.name, "simulated");
        assert_eq!(ws.backend.subsystems.len(), 5);

        let mut pdx = PdxIpcBackend::new(PdxBridgeConfig::default());
        ws.sync_with_backend(&mut pdx, 1200).unwrap();
        assert_eq!(ws.backend.kind, BackendKind::SexOsPdx);
        assert!(!pdx.dispatched_frames.is_empty());

        let be_resp = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/backend", ""),
            1300,
        );
        assert_eq!(be_resp.status, 200);
        assert!(be_resp.body.contains("\"kind\":\"sexos-pdx\""));
    }

    #[test]
    fn web_terminal_ansi_safe_logs_and_multipass_auth_middleware() {
        let mut ws = OpsWorkspace::preset_zima(1000);

        // Verify strip_ansi removes CSI color codes.
        assert_eq!(strip_ansi("\x1b[32mHealthy\x1b[0m"), "Healthy");

        // Execute live sv command via /api/v1/terminal/exec.
        let term = handle_http(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Post,
                "/api/v1/terminal/exec",
                "{\"command\":\"sv fleet\"}",
            ),
            1100,
        );
        assert_eq!(term.status, 200);
        assert!(term.body.contains("\"ok\":true"));
        assert!(term.body.contains("zima"));
        assert!(term.body.contains("narwal"));
        assert!(!term.body.contains("\\u001b"));

        // Verify /api/v1/logs returns filtered journal entries.
        let logs = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/logs?kind=terminal", ""),
            1200,
        );
        assert_eq!(logs.status, 200);
        assert!(logs.body.contains("terminal.exec"));

        // Verify Multipass / Shibari auth middleware enforcement.
        let auth = AuthMiddleware::multipass(Some(String::from("mp_secret_123")));

        // Root HTML shell stays accessible.
        let root = handle_http_with_auth(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/", ""),
            &auth,
            1300,
        );
        assert_eq!(root.status, 200);
        assert!(root.body.contains("Web Terminal"));

        // Unauthenticated /api/v1/status is rejected with 401.
        let unauth = handle_http_with_auth(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/status", ""),
            &auth,
            1300,
        );
        assert_eq!(unauth.status, 401);

        // Valid Bearer token passes.
        let mut authed_req = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
        authed_req.headers.insert(
            String::from("authorization"),
            String::from("Bearer mp_secret_123"),
        );
        let ok = handle_http_with_auth(&mut ws, &authed_req, &auth, 1300);
        assert_eq!(ok.status, 200);

        // Valid Shibari proxy headers pass.
        let mut shibari_req = HttpRequest::new(HttpMethod::Get, "/api/v1/fleet", "");
        shibari_req
            .headers
            .insert(String::from("x-shibari-user"), String::from("admin"));
        shibari_req
            .headers
            .insert(String::from("x-shibari-token"), String::from("mp_secret_123"));
        let ok_shibari = handle_http_with_auth(&mut ws, &shibari_req, &auth, 1300);
        assert_eq!(ok_shibari.status, 200);
    }

    #[test]
    fn pure_glass_webui_dynamic_presets_and_wallpaper_assets() {
        let mut ws = OpsWorkspace::preset_zima(1000);

        // 1. Dynamic GET / for zima embeds zima wallpaper and pure-glass markers.
        let zima_root = handle_http(&mut ws, &HttpRequest::new(HttpMethod::Get, "/", ""), 1100);
        assert_eq!(zima_root.status, 200);
        assert!(zima_root.body.contains("SexOS Server Workspace"));
        assert!(zima_root.body.contains("data-preset=\"zima\""));
        assert!(zima_root
            .body
            .contains("/assets/server-wallpapers/zima-homarr-bg.webp"));
        assert!(zima_root.body.contains("backdrop-filter:blur(18px) saturate(140%)"));
        assert!(zima_root.body.contains("Dreamroot Mayan Calendar"));
        assert!(zima_root.body.contains("GMT 584283"));
        for ring in ["#00e5ff", "#ff00ff", "#ff9100", "#00ff88"] {
            assert!(zima_root.body.contains(ring), "missing neon ring {}", ring);
        }

        // 2. Active wallpaper switches from zima to narwal after POST /api/v1/preset/narwal.
        let active_zima = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/wallpaper/active", ""),
            1150,
        );
        assert_eq!(active_zima.status, 200);
        assert_eq!(active_zima.content_type, "image/webp");
        assert_eq!(
            active_zima.body_bytes.as_deref(),
            Some(webui::ZIMA_WALLPAPER_WEBP)
        );

        let sw = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Post, "/api/v1/preset/narwal", ""),
            1200,
        );
        assert_eq!(sw.status, 200);

        let narwal_root = handle_http(&mut ws, &HttpRequest::new(HttpMethod::Get, "/", ""), 1250);
        assert_eq!(narwal_root.status, 200);
        assert!(narwal_root.body.contains("data-preset=\"narwal\""));
        assert!(narwal_root
            .body
            .contains("/assets/server-wallpapers/narwal-homarr-bg.webp"));

        let active_narwal = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/api/v1/wallpaper/active", ""),
            1300,
        );
        assert_eq!(active_narwal.status, 200);
        assert_eq!(
            active_narwal.body_bytes.as_deref(),
            Some(webui::NARWAL_WALLPAPER_WEBP)
        );

        // 3. Binary HTTP serialization for WebP/PNG assets and 404 on unknown paths.
        let logo = handle_http(
            &mut ws,
            &HttpRequest::new(HttpMethod::Get, "/assets/server-wallpapers/xaebia-logo.png", ""),
            1350,
        );
        assert_eq!(logo.status, 200);
        assert_eq!(logo.content_type, "image/png");
        let wire_logo = logo.to_http1_bytes();
        assert!(wire_logo.ends_with(webui::XAEBIA_LOGO_PNG));

        // 4. Static /assets/* stays accessible under Multipass auth, while missing paths return 404.
        let auth = AuthMiddleware::multipass(Some(String::from("mp_secret_123")));
        let zima_asset = handle_http_with_auth(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Get,
                "/assets/server-wallpapers/zima-homarr-bg.webp",
                "",
            ),
            &auth,
            1400,
        );
        assert_eq!(zima_asset.status, 200);
        assert_eq!(zima_asset.content_type, "image/webp");

        let missing_asset = handle_http_with_auth(
            &mut ws,
            &HttpRequest::new(
                HttpMethod::Get,
                "/assets/server-wallpapers/nonexistent.webp",
                "",
            ),
            &auth,
            1450,
        );
        assert_eq!(missing_asset.status, 404);

        let mut authed_missing = HttpRequest::new(HttpMethod::Get, "/api/v1/wallpaper/nonexistent", "");
        authed_missing.headers.insert(
            String::from("authorization"),
            String::from("Bearer mp_secret_123"),
        );
        let missing_api = handle_http_with_auth(&mut ws, &authed_missing, &auth, 1500);
        assert_eq!(missing_api.status, 404);
    }

    #[test]
    fn tier5_auth_multipass_none_fails_closed_and_webui_xss_mayan_hardening() {
        let mut ws = OpsWorkspace::preset_zima(1000);
        let fail_closed_auth = AuthMiddleware::multipass(None);

        // X-Shibari-User without expected token MUST fail closed with 401.
        let mut shibari_forged = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
        shibari_forged
            .headers
            .insert(String::from("x-shibari-user"), String::from("admin"));
        assert_eq!(
            handle_http_with_auth(&mut ws, &shibari_forged, &fail_closed_auth, 1100).status,
            401
        );

        // Prefix-only Bearer mp_... without expected token MUST fail closed with 401.
        let mut bearer_forged = HttpRequest::new(HttpMethod::Get, "/api/v1/status", "");
        bearer_forged
            .headers
            .insert(String::from("authorization"), String::from("Bearer mp_forged"));
        assert_eq!(
            handle_http_with_auth(&mut ws, &bearer_forged, &fail_closed_auth, 1100).status,
            401
        );

        // Hostname HTML-injection must be escaped in render_dashboard_html and rejected by validate().
        ws.manifest.server.hostname = String::from("<img src=x onerror=alert(1)>");
        assert!(ws.manifest.validate().is_err());
        let html = webui::render_dashboard_html(&ws);
        assert!(!html.contains("<img src=x onerror=alert(1)>"));
        assert!(html.contains("&lt;img src=x onerror=alert(1)&gt;"));
        assert!(html.contains("&#39;"));
        assert!(html.contains("const mod=(n,m)=>((n%m)+m)%m;"));

        // Regression: renderOverview KPI values (including st.vpn_region) MUST escape k[1] and k[2].
        assert!(html.contains(
            "<div class=\"kpi\"><label>${k[0]}</label><strong>${esc(k[1])}</strong><small>${esc(k[2])}</small></div>"
        ));
        assert!(!html.contains("<strong>${k[1]}</strong>"));
        assert!(!html.contains("<small>${k[2]}</small>"));

        // DNS rewrite injection characters must be rejected.
        assert!(ws
            .network
            .add_rewrite("a');alert(1)//", "1.2.3.4", "A", "")
            .is_err());
    }
}
