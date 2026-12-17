// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive host tests for `sex-init`:
//! - `/system/sv.cfg` parsing, round-trip serialization, and app toggling (`quil`/`spindle`/`tether`)
//! - Topological parallel boot-wave planner and DAG cycle / critical-service validation
//! - Runit-style runtime supervisor with exponential backoff, healthy-uptime reset, and quarantine
//! - `sv doctor` / `sv fix` automated recovery for every failure mode
//! - `sv` CLI command parser, executor, critical-service guards, and tabular status output

use sex_init::{
    default_sexos_table, execute, parse_command, plan_boot_waves, validate_table, Doctor,
    IssueKind, RestartPolicy, ServiceEntry, ServiceKind, ServiceState, ServiceTable, Severity,
    Supervisor, SupervisorAction, SvCommand, SvError, ValidationError, DEFAULT_BACKOFF_MS,
    HEALTHY_UPTIME_RESET_MS, MAX_BACKOFF_MS,
};

#[test]
fn cfg_round_trip_and_toggle_apps() {
    let mut table = default_sexos_table();

    // Default state: spindle enabled, quil & tether disabled
    assert!(table.get("spindle").unwrap().enabled);
    assert!(!table.get("quil").unwrap().enabled);
    assert!(!table.get("tether").unwrap().enabled);

    // Toggle apps cleanly
    assert!(table.set_enabled("tether", true));
    assert!(table.set_enabled("spindle", false));
    assert!(table.set_enabled("quil", true));

    let serialized = table.to_cfg_string();
    assert!(serialized.contains("tether kind=app enabled=1 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000"));
    assert!(serialized.contains("spindle kind=app enabled=0 restart=on-failure after=silk-shell max_restarts=3 backoff_ms=500"));
    assert!(serialized.contains("quil kind=app enabled=1 restart=never after=silk-shell,sexfiles max_restarts=0 backoff_ms=0"));

    // Round-trip parse must yield identical table
    let reparsed = ServiceTable::parse(&serialized).expect("round-trip parse");
    assert_eq!(reparsed, table);

    // Comments and blank lines are ignored safely
    let with_comments = format!(
        "\n# user header comment\n\n{}# trailing comment\n",
        serialized.replace(
            "tether kind=app",
            "tether kind=app"
        )
    );
    let reparsed2 = ServiceTable::parse(&with_comments).expect("parse with comments");
    assert_eq!(reparsed2, table);
}

#[test]
fn strict_parser_rejects_malformed_lines() {
    let bad = "sexdisplay kind=service enabled=maybe restart=always after=-";
    let err = ServiceTable::parse(bad).unwrap_err();
    assert_eq!(err.line, 1);
    assert!(err.message.contains("invalid enabled"));

    let bad2 = "broken_token_without_equals kind=service enabled=1\nmissing_eq foo";
    let err2 = ServiceTable::parse(bad2).unwrap_err();
    assert_eq!(err2.line, 2);
}

#[test]
fn parallel_boot_wave_planner_default_table() {
    let table = default_sexos_table();
    let plan = plan_boot_waves(&table).expect("default SexOS table must be valid");

    // Wave 0 has root hardware/display/drive/input/net/usb services running in parallel
    assert!(plan.waves.len() >= 4);
    let w0 = &plan.waves[0].entries;
    assert!(w0.contains(&"sexdisplay".to_string()));
    assert!(w0.contains(&"sexdrive".to_string()));
    assert!(w0.contains(&"sexinput".to_string()));
    assert!(w0.contains(&"sexusb".to_string()));
    assert!(w0.contains(&"sexnet".to_string()));

    // Wave 1 has sexfiles (after sexdrive) and sexbell (after sexusb)
    let w1 = &plan.waves[1].entries;
    assert!(w1.contains(&"sexfiles".to_string()));
    assert!(w1.contains(&"sexbell".to_string()));

    // Wave 2 has silk-shell (after sexdisplay, sexfiles, sexinput)
    let w2 = &plan.waves[2].entries;
    assert!(w2.contains(&"silk-shell".to_string()));

    // Wave 3 has silkbar and spindle (after silk-shell)
    let w3 = &plan.waves[3].entries;
    assert!(w3.contains(&"silkbar".to_string()));
    assert!(w3.contains(&"spindle".to_string()));

    // Disabled legacy placeholders & optional apps stay out of active waves
    assert!(plan.disabled.contains(&"quil".to_string()));
    assert!(plan.disabled.contains(&"linen".to_string()));
    assert!(plan.disabled.contains(&"kaleidoscope".to_string()));
    assert!(plan.disabled.contains(&"tether".to_string()));

    let formatted = plan.format_plan();
    assert!(formatted.contains("Wave 0:"));
    assert!(formatted.contains("Wave 2: silk-shell"));
}

#[test]
fn dag_validator_catches_cycles_missing_deps_and_disabled_critical() {
    let mut table = default_sexos_table();

    // Introduce a 3-node cycle: a -> b -> c -> a
    table.upsert(ServiceEntry::new("svc-a", ServiceKind::Service, true, RestartPolicy::Always, &["svc-b"], 4, 250));
    table.upsert(ServiceEntry::new("svc-b", ServiceKind::Service, true, RestartPolicy::Always, &["svc-c"], 4, 250));
    table.upsert(ServiceEntry::new("svc-c", ServiceKind::Service, true, RestartPolicy::Always, &["svc-a"], 4, 250));

    // Disable a critical service
    table.set_enabled("sexdisplay", false);

    // Add missing dependency
    table.upsert(ServiceEntry::new("dangling", ServiceKind::App, true, RestartPolicy::Never, &["ghost-svc"], 0, 0));

    let errs = validate_table(&table).unwrap_err();
    assert!(errs.iter().any(|e| matches!(e, ValidationError::DependencyCycle { cycle } if cycle.len() == 4)));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::CriticalServiceDisabled { name } if name == "sexdisplay")));
    assert!(errs.iter().any(|e| matches!(e, ValidationError::MissingDependency { entry, dependency } if entry == "dangling" && dependency == "ghost-svc")));
}

#[test]
fn supervisor_exponential_backoff_quarantine_and_healthy_reset() {
    let table = default_sexos_table();
    let entry = ServiceEntry::new(
        "sexnet",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        3,
        250,
    );
    let mut sup = Supervisor::from_table(&table);

    // Start running at t=1000ms
    sup.mark_running("sexnet", 13, 1_000);
    assert_eq!(sup.record("sexnet").unwrap().uptime_ms(2_500), 1_500);

    // Crash #1 at t=2000ms -> backoff 250ms (retry at 2250ms)
    assert_eq!(sup.report_exit(&entry, 1, 2_000), None);
    assert_eq!(
        sup.record("sexnet").unwrap().state,
        ServiceState::Backoff {
            retry_at_ms: 2_250,
            delay_ms: 250
        }
    );

    // Tick before backoff elapses -> no action
    assert!(sup.tick(2_249).is_empty());

    // Tick at 2250ms -> Start action emitted, total_restarts = 1
    let actions = sup.tick(2_250);
    assert_eq!(
        actions,
        vec![SupervisorAction::Start {
            name: "sexnet".to_string()
        }]
    );
    assert_eq!(sup.record("sexnet").unwrap().total_restarts, 1);

    // Crash #2 at t=2300ms -> backoff 500ms (250 * 2^1)
    sup.mark_running("sexnet", 13, 2_260);
    assert_eq!(sup.report_exit(&entry, 1, 2_300), None);
    assert_eq!(
        sup.record("sexnet").unwrap().state,
        ServiceState::Backoff {
            retry_at_ms: 2_800,
            delay_ms: 500
        }
    );

    // Crash #3 at t=2900ms -> backoff 1000ms (250 * 2^2)
    sup.tick(2_800);
    sup.mark_running("sexnet", 13, 2_810);
    assert_eq!(sup.report_exit(&entry, 1, 2_900), None);
    assert_eq!(
        sup.record("sexnet").unwrap().state,
        ServiceState::Backoff {
            retry_at_ms: 3_900,
            delay_ms: 1_000
        }
    );

    // Crash #4 exceeds max_restarts (3) -> Quarantined!
    sup.tick(3_900);
    sup.mark_running("sexnet", 13, 3_910);
    let action = sup.report_exit(&entry, 1, 4_000);
    assert!(matches!(
        action,
        Some(SupervisorAction::Quarantined { ref name, .. }) if name == "sexnet"
    ));
    assert!(matches!(
        sup.record("sexnet").unwrap().state,
        ServiceState::Quarantined { .. }
    ));

    // Tick while quarantined -> does NOT spin-restart!
    assert!(sup.tick(100_000).is_empty());

    // Unquarantine and run cleanly past HEALTHY_UPTIME_RESET_MS -> crash counter resets
    assert!(sup.unquarantine("sexnet"));
    sup.mark_running("sexnet", 13, 100_000);
    let after_healthy = 100_000 + HEALTHY_UPTIME_RESET_MS + 500;
    assert_eq!(sup.report_exit(&entry, 1, after_healthy), None);
    assert_eq!(sup.record("sexnet").unwrap().consecutive_failures, 1);
    assert_eq!(
        sup.record("sexnet").unwrap().state,
        ServiceState::Backoff {
            retry_at_ms: after_healthy + 250,
            delay_ms: 250
        }
    );

    // Backoff cap check
    assert_eq!(
        sex_init::supervisor::compute_backoff_ms(10_000, 10),
        MAX_BACKOFF_MS
    );
    assert_eq!(
        sex_init::supervisor::compute_backoff_ms(0, 1),
        DEFAULT_BACKOFF_MS
    );
}

#[test]
fn doctor_and_fix_recover_corrupt_config_preserving_user_choices() {
    let corrupt_cfg = r#"
# User customized config with corruption & mistakes
!!! GARBAGE CORRUPT LINE !!!
sexdisplay kind=service enabled=0 restart=always after=- max_restarts=8 backoff_ms=250
# sexfiles and sexdrive accidentally deleted!
silk-shell kind=service enabled=1 restart=always after=sexdisplay,sexfiles,sexinput max_restarts=8 backoff_ms=0
sexinput kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexnet kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=500
# User enabled tether and disabled spindle — these valid choices must survive!
spindle kind=app enabled=0 restart=on-failure after=silk-shell max_restarts=3 backoff_ms=500
tether kind=app enabled=1 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000
# User accidentally enabled legacy quil placeholder on quiet desktop
quil kind=app enabled=1 restart=never after=silk-shell,sexfiles max_restarts=0 backoff_ms=0
# Corrupt partial line
broken_service kind=bogus enabled=99
"#;

    let (table, sup, report) = Doctor::recover_config(corrupt_cfg, true);

    // Parse warnings recorded for the 2 corrupt lines
    assert_eq!(report.parse_warnings.len(), 2);

    // Critical services restored & enabled
    for crit in ["sexdisplay", "sexfiles", "sexdrive", "silk-shell"] {
        let e = table.get(crit).expect("critical service restored");
        assert!(e.enabled, "critical service {} must be enabled", crit);
    }

    // Unsafe zero backoff on silk-shell repaired
    assert!(table.get("silk-shell").unwrap().backoff_ms >= DEFAULT_BACKOFF_MS);

    // Unwanted legacy placeholder `quil` disabled on quiet desktop
    assert!(!table.get("quil").unwrap().enabled);

    // Valid user choices preserved!
    assert!(table.get("tether").unwrap().enabled);
    assert!(!table.get("spindle").unwrap().enabled);

    // Post-fix diagnosis must be 100% healthy and boot-plan valid
    let post = Doctor::diagnose(&table, &sup, true);
    assert!(post.is_healthy(), "post-fix diagnostics: {:?}", post.diagnostics);
    assert!(plan_boot_waves(&table).is_ok());
}

#[test]
fn doctor_and_fix_handle_duplicates_orphans_cycles_and_quarantine() {
    let mut table = default_sexos_table();

    // 1. Add duplicate entry for spindle (second one disables it)
    table.entries.push(ServiceEntry::new(
        "spindle",
        ServiceKind::App,
        false,
        RestartPolicy::OnFailure,
        &["silk-shell"],
        3,
        500,
    ));

    // 2. Add circular dependency between two custom services
    table.entries.push(ServiceEntry::new(
        "alpha",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["beta"],
        4,
        250,
    ));
    table.entries.push(ServiceEntry::new(
        "beta",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["alpha"],
        4,
        250,
    ));

    // 3. Add dangling dependency
    table.get_mut("tether").unwrap().after.push("nonexistent-svc".to_string());

    // 4. Put sexnet into Quarantined state + add orphaned runtime record
    let mut sup = Supervisor::from_table(&table);
    sup.records.insert(
        "stale-orphan".to_string(),
        sex_init::RuntimeRecord::new("stale-orphan", false),
    );
    sup.record_mut("sexnet").unwrap().state = ServiceState::Quarantined {
        reason: "simulated crash loop".to_string(),
    };

    // Diagnose catches every single issue
    let diag = Doctor::diagnose(&table, &sup, true);
    assert!(!diag.is_healthy());
    assert!(diag.diagnostics.iter().any(|d| d.kind == IssueKind::DuplicateEntry));
    assert!(diag.diagnostics.iter().any(|d| d.kind == IssueKind::DependencyCycle && d.severity == Severity::Critical));
    assert!(diag.diagnostics.iter().any(|d| d.kind == IssueKind::MissingDependency));
    assert!(diag.diagnostics.iter().any(|d| d.kind == IssueKind::OrphanedRuntimeRecord));
    assert!(diag.diagnostics.iter().any(|d| d.kind == IssueKind::ServiceQuarantined));

    // Fix repairs everything automatically
    let fix_report = Doctor::fix(&mut table, &mut sup, true);
    assert!(!fix_report.repairs.is_empty());

    // Verify all issues resolved
    assert_eq!(table.entries.iter().filter(|e| e.name == "spindle").count(), 1);
    assert!(!table.get("spindle").unwrap().enabled); // latest duplicate preserved
    assert!(!sup.records.contains_key("stale-orphan"));
    assert_eq!(sup.record("sexnet").unwrap().state, ServiceState::Down);

    let post = Doctor::diagnose(&table, &sup, true);
    assert!(post.is_healthy(), "remaining issues: {:?}", post.diagnostics);
    assert!(validate_table(&table).is_ok());
}

#[test]
fn sv_cli_operations_and_critical_guards() {
    let mut table = default_sexos_table();
    let mut sup = Supervisor::from_table(&table);
    sup.mark_running("sexdisplay", 1, 100);
    sup.mark_running("silk-shell", 3, 500);

    // sv status
    let cmd = parse_command("sv status").unwrap();
    assert_eq!(cmd, SvCommand::Status { name: None });
    let out = execute(&mut table, &mut sup, cmd, 65_100, true).unwrap();
    assert!(out.contains("NAME"));
    assert!(out.contains("sexdisplay"));
    assert!(out.contains("1m5s")); // 65s uptime for sexdisplay

    // sv disable on critical service refused without --force
    let err = execute(
        &mut table,
        &mut sup,
        parse_command("sv disable sexdisplay").unwrap(),
        65_100,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, SvError::ProtectedCriticalService(ref s) if s == "sexdisplay"));
    assert!(table.get("sexdisplay").unwrap().enabled);

    // sv enable / disable on user app works cleanly
    execute(&mut table, &mut sup, parse_command("sv enable tether").unwrap(), 65_100, true).unwrap();
    assert!(table.get("tether").unwrap().enabled);
    execute(&mut table, &mut sup, parse_command("sv disable tether").unwrap(), 65_100, true).unwrap();
    assert!(!table.get("tether").unwrap().enabled);

    // sv up / restart / down
    execute(&mut table, &mut sup, parse_command("sv up spindle").unwrap(), 65_100, true).unwrap();
    assert_eq!(sup.record("spindle").unwrap().state, ServiceState::Starting);
    execute(&mut table, &mut sup, parse_command("sv restart silk-shell").unwrap(), 65_100, true).unwrap();
    assert_eq!(sup.record("silk-shell").unwrap().state, ServiceState::Starting);
    execute(&mut table, &mut sup, parse_command("sv down spindle").unwrap(), 65_100, true).unwrap();
    assert_eq!(sup.record("spindle").unwrap().state, ServiceState::Down);

    // sv boot-plan
    let plan_out = execute(&mut table, &mut sup, parse_command("sv boot-plan").unwrap(), 65_100, true).unwrap();
    assert!(plan_out.contains("Wave 0:"));
    assert!(plan_out.contains("Wave 2: silk-shell"));

    // sv doctor & sv fix
    let doc_out = execute(&mut table, &mut sup, parse_command("sv doctor").unwrap(), 65_100, true).unwrap();
    assert!(doc_out.contains("OK:"));

    // Enable quil by mistake, then run sv doctor + sv fix
    execute(&mut table, &mut sup, parse_command("sv enable quil").unwrap(), 65_100, true).unwrap();
    let doc_out2 = execute(&mut table, &mut sup, parse_command("sv doctor").unwrap(), 65_100, true).unwrap();
    assert!(doc_out2.contains("quil"));
    let fix_out = execute(&mut table, &mut sup, parse_command("sv fix").unwrap(), 65_100, true).unwrap();
    assert!(fix_out.contains("[FIXED] quil"));
    assert!(!table.get("quil").unwrap().enabled);
}
