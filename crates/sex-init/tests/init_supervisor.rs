// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive host tests for `sex-init`:
//! - `/system/sv.cfg` parsing, round-trip serialization, and app toggling (`quil`/`spindle`/`tether`)
//! - Topological parallel boot-wave planner and DAG cycle / critical-service validation
//! - Runit-style runtime supervisor with exponential backoff, healthy-uptime reset, and quarantine
//! - `sv doctor` / `sv fix` automated recovery for every failure mode
//! - `sv` CLI command parser, executor, critical-service guards, and tabular status output

use sex_init::{
    default_sexos_table, execute, parse_command, plan_boot_waves, validate_table, BootStage,
    Doctor, IssueKind, RestartPolicy, ServiceEntry, ServiceKind, ServiceState, ServiceTable,
    Severity, Supervisor, SupervisorAction, SvCommand, SvError, TantalizeScheduler,
    ValidationError, DEFAULT_BACKOFF_MS, HEALTHY_UPTIME_RESET_MS, MAX_BACKOFF_MS,
    POST_DESKTOP_FALLBACK_MS,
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

#[test]
fn tantalize_parallel_boot_prewarms_display_launches_spindle_early_and_defers_post_desktop() {
    let mut table = default_sexos_table();
    table.set_enabled("tether", true);
    let mut sched = TantalizeScheduler::from_table(&table, 0).expect("valid schedule");

    // Prewarm stage contains Display, Drive, Input; Essential contains Files, Shell, Bar, Spindle.
    assert_eq!(sched.stage_of("sexdisplay"), Some(BootStage::Prewarm));
    assert_eq!(sched.stage_of("sexdrive"), Some(BootStage::Prewarm));
    assert_eq!(sched.stage_of("sexinput"), Some(BootStage::Prewarm));
    assert_eq!(sched.stage_of("spindle"), Some(BootStage::Essential));
    assert_eq!(sched.stage_of("denim"), Some(BootStage::PostDesktop));
    assert_eq!(sched.stage_of("tether"), Some(BootStage::PostDesktop));

    // Wave 0 launches Prewarm services concurrently with sexdisplay first; PostDesktop stays deferred!
    let w0 = sched.poll_ready(10);
    let names0: Vec<&str> = w0.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names0, vec!["sexdisplay", "sexdrive", "sexinput"]);
    assert!(!names0.contains(&"denim"));
    assert!(!names0.contains(&"sexnet"));

    // Drive finishes -> sexfiles unlocks immediately even before sexdisplay/sexinput finish.
    sched.mark_ready("sexdrive", 20);
    let w1 = sched.poll_ready(20);
    assert_eq!(w1.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), vec!["sexfiles"]);

    // Display + Input + Files finish -> silk-shell unlocks.
    sched.mark_ready("sexdisplay", 25);
    sched.mark_ready("sexinput", 28);
    sched.mark_ready("sexfiles", 35);
    let w2 = sched.poll_ready(35);
    assert_eq!(w2.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), vec!["silk-shell"]);

    // Shell finishes -> spindle launches right alongside silkbar (spindle prioritized first!).
    sched.mark_ready("silk-shell", 50);
    let w3 = sched.poll_ready(50);
    assert_eq!(
        w3.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        vec!["spindle", "silkbar"]
    );
    sched.mark_ready("silkbar", 60);
    sched.mark_ready("spindle", 65);

    // Before `[boot.desktop.shown]` (and before fallback), PostDesktop stays held.
    assert!(sched.poll_ready(70).is_empty());

    // `[boot.desktop.shown]` arrives -> PostDesktop services release concurrently in DAG order!
    assert!(sched.on_desktop_shown(75));
    let post0 = sched.poll_ready(75);
    let post0_names: Vec<&str> = post0.iter().map(|l| l.name.as_str()).collect();
    assert!(post0_names.contains(&"sexnet"));
    assert!(post0_names.contains(&"sexusb"));
    assert!(post0_names.contains(&"denim"));
    assert!(post0_names.contains(&"saddle"));
    // Tether still waits on sexnet (exact dependency order preserved).
    assert!(!post0_names.contains(&"tether"));
    sched.mark_ready("sexnet", 90);
    let post1 = sched.poll_ready(90);
    assert!(post1.iter().any(|l| l.name == "tether"));
}

#[test]
fn tantalize_deterministic_host_timing_beats_sequential_without_blocking_spindle_or_tether() {
    let mut table = default_sexos_table();
    table.set_enabled("tether", true);
    let sched = TantalizeScheduler::from_table(&table, 0).expect("valid schedule");

    let mut costs = std::collections::BTreeMap::new();
    costs.insert("sexdisplay", 40);
    costs.insert("sexdrive", 35);
    costs.insert("sexinput", 20);
    costs.insert("sexfiles", 45);
    costs.insert("silk-shell", 60);
    costs.insert("silkbar", 25);
    costs.insert("spindle", 30);
    costs.insert("sexnet", 50);
    costs.insert("sexusb", 40);
    costs.insert("sexacpi", 30);
    costs.insert("denim", 25);
    costs.insert("saddle", 20);
    costs.insert("sexbell", 20);
    costs.insert("cufflinks", 20);
    costs.insert("tether", 35);

    let report = sched.simulate_parallel_boot(&costs);
    // Critical path to desktop: max(sexdisplay=40, sexdrive=35+sexfiles=45, sexinput=20)=80 + silk-shell(60) + silkbar(25) = 165ms
    // vs sequential sum (~480ms)!
    assert!(
        report.parallel_desktop_ms < report.sequential_desktop_ms / 2,
        "parallel desktop {}ms must beat half of sequential {}ms",
        report.parallel_desktop_ms,
        report.sequential_desktop_ms
    );
    assert!(report.desktop_speedup_x100 >= 250);
    // Spindle becomes ready as soon as silk-shell + spindle complete (80 + 60 + 30 = 170ms), never blocked by PostDesktop!
    assert_eq!(report.parallel_spindle_ms, 170);
    assert_eq!(report.launch_order[0], "sexdisplay");

    // Also verify safety fallback unlocks PostDesktop if desktop_shown never fires.
    let mut headless = TantalizeScheduler::from_table(&table, 1_000).unwrap();
    let _ = headless.poll_ready(1_000);
    assert!(headless.poll_ready(1_000 + POST_DESKTOP_FALLBACK_MS - 1).is_empty());
    assert!(!headless.poll_ready(1_000 + POST_DESKTOP_FALLBACK_MS).is_empty());
}

#[test]
fn upgraded_machine_fixture_preserves_dependency_order_and_existing_settings() {
    // Rule 1: Simulate an upgraded machine with an older `/system/sv.cfg` (no stage fields,
    // custom user app, tether enabled, and a custom dependency from sexfiles -> sexacpi).
    let legacy_cfg = "\
# Existing machine /system/sv.cfg from prior SexOS release
sexdisplay kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexdrive kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexinput kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=250
sexacpi kind=service enabled=1 restart=always after=- max_restarts=5 backoff_ms=500
sexfiles kind=service enabled=1 restart=always after=sexdrive,sexacpi max_restarts=8 backoff_ms=250
silk-shell kind=service enabled=1 restart=always after=sexdisplay,sexfiles,sexinput max_restarts=8 backoff_ms=250
silkbar kind=service enabled=1 restart=always after=sexdisplay,silk-shell max_restarts=8 backoff_ms=500
spindle kind=app enabled=1 restart=on-failure after=silk-shell max_restarts=3 backoff_ms=500
sexnet kind=service enabled=1 restart=always after=- max_restarts=8 backoff_ms=500
tether kind=app enabled=1 restart=on-failure after=silk-shell,sexnet max_restarts=3 backoff_ms=1000
my-editor kind=app enabled=1 restart=never after=sexfiles,silk-shell max_restarts=0 backoff_ms=0
quil kind=app enabled=0 restart=never after=silk-shell,sexfiles max_restarts=0 backoff_ms=0
";
    let mut table = ServiceTable::parse(legacy_cfg).expect("legacy /system/sv.cfg must parse");
    let mut sup = Supervisor::from_table(&table);
    let report = Doctor::fix(&mut table, &mut sup, true);
    assert!(report.parse_warnings.is_empty());

    // Existing settings preserved intact: tether & my-editor stay enabled, quil stays disabled.
    assert!(table.get("tether").unwrap().enabled);
    assert!(table.get("my-editor").unwrap().enabled);
    assert!(!table.get("quil").unwrap().enabled);

    let mut sched = TantalizeScheduler::from_table(&table, 0).expect("upgraded table valid");
    // Because sexfiles (Essential) depends on sexacpi, Tantalize MUST promote sexacpi out of PostDesktop
    // so early boot never deadlocks!
    assert_eq!(sched.stage_of("sexacpi"), Some(BootStage::Essential));

    let w0: Vec<String> = sched.poll_ready(0).into_iter().map(|l| l.name).collect();
    assert!(w0.contains(&"sexdisplay".to_string()));
    assert!(w0.contains(&"sexdrive".to_string()));
    assert!(w0.contains(&"sexacpi".to_string()));
    assert!(!w0.contains(&"sexfiles".to_string()), "sexfiles must wait for sexdrive + sexacpi");
    assert!(!w0.contains(&"tether".to_string()), "tether stays PostDesktop");

    // Only sexdrive ready -> sexfiles still blocked on sexacpi!
    sched.mark_ready("sexdrive", 10);
    assert!(sched.poll_ready(10).is_empty());

    // sexacpi ready -> sexfiles unlocks!
    sched.mark_ready("sexacpi", 20);
    let w1: Vec<String> = sched.poll_ready(20).into_iter().map(|l| l.name).collect();
    assert_eq!(w1, vec!["sexfiles"]);

    // Verify exact dependency order across full simulated boot.
    let sim = sched.simulate_parallel_boot(&std::collections::BTreeMap::new());
    let pos = |name: &str| sim.launch_order.iter().position(|n| n == name).unwrap();
    assert!(pos("sexdrive") < pos("sexfiles"));
    assert!(pos("sexacpi") < pos("sexfiles"));
    assert!(pos("sexfiles") < pos("silk-shell"));
    assert!(pos("silk-shell") < pos("spindle"));
    assert!(pos("sexnet") < pos("tether"));
    assert!(pos("silk-shell") < pos("my-editor"));
}

#[test]
fn tantalize_caller_authorization_rejects_unprivileged_and_wrong_senders() {
    use sex_init::{
        authorize_control_op, pack_tantalize_stats, unpack_tantalize_stats, OP_DESKTOP_SHOWN,
        OP_DOCTOR, OP_FIX, OP_PING, OP_REPORT_EXIT, OP_RESTART, OP_TANTALIZE_STATS,
        OP_UNQUARANTINE, PD_DISPLAY, PD_SHELL, PD_SPINDLE_VIEWS,
    };

    // OP_DESKTOP_SHOWN: ONLY sexdisplay (PD 1). Shell, Spindle, kernel, and apps must be denied.
    assert!(authorize_control_op(PD_DISPLAY, OP_DESKTOP_SHOWN));
    for denied in [0, PD_SHELL, 11, PD_SPINDLE_VIEWS[0], 15, 32, 99] {
        assert!(
            !authorize_control_op(denied, OP_DESKTOP_SHOWN),
            "caller {} must not authorize OP_DESKTOP_SHOWN",
            denied
        );
    }

    // OP_TANTALIZE_STATS: ONLY silk-shell (PD 3) and Spindle ([12, 28, 29]).
    assert!(authorize_control_op(PD_SHELL, OP_TANTALIZE_STATS));
    for sp in PD_SPINDLE_VIEWS {
        assert!(authorize_control_op(sp, OP_TANTALIZE_STATS));
    }
    for denied in [0, PD_DISPLAY, 11, 15, 32, 50, 99] {
        assert!(
            !authorize_control_op(denied, OP_TANTALIZE_STATS),
            "caller {} must not read OP_TANTALIZE_STATS",
            denied
        );
    }

    // Mutating supervisor operations: ONLY kernel (0), silk-shell (3), or Spindle ([12, 28, 29]).
    for op in [OP_FIX, OP_REPORT_EXIT, OP_RESTART, OP_UNQUARANTINE] {
        assert!(authorize_control_op(0, op));
        assert!(authorize_control_op(PD_SHELL, op));
        assert!(authorize_control_op(PD_SPINDLE_VIEWS[0], op));
        assert!(!authorize_control_op(PD_DISPLAY, op));
        assert!(!authorize_control_op(15, op));
        assert!(!authorize_control_op(40, op));
    }

    // Read-only ping/doctor allowed for core system services, denied for arbitrary apps (e.g. 15, 35).
    assert!(authorize_control_op(PD_SHELL, OP_PING));
    assert!(authorize_control_op(PD_SPINDLE_VIEWS[0], OP_DOCTOR));
    assert!(!authorize_control_op(15, OP_PING));
    assert!(!authorize_control_op(35, OP_DOCTOR));

    // Stats wire packing round-trips pre/ess/post/shown cleanly and rejects untagged words.
    let packed = pack_tantalize_stats(3, 4, 9, true);
    assert_eq!(unpack_tantalize_stats(packed), Some((3, 4, 9, true)));
    let packed_unshown = pack_tantalize_stats(3, 4, 9, false);
    assert_eq!(unpack_tantalize_stats(packed_unshown), Some((3, 4, 9, false)));
    assert_eq!(unpack_tantalize_stats(0), None);
}

#[test]
fn spindle_and_tether_still_start_when_optional_services_fail_or_hang() {
    use sex_init::{default_sexos_table, Supervisor, SupervisorAction, TantalizeScheduler};

    let mut table = default_sexos_table();
    table.set_enabled("tether", true);
    let mut sched = TantalizeScheduler::from_table(&table, 0).expect("valid schedule");
    let mut sup = Supervisor::from_table(&table);

    // Launch Prewarm Wave 0 (sexdisplay, sexdrive, sexinput) and bring up core critical path.
    let w0 = sched.poll_ready(10);
    assert!(w0.iter().any(|l| l.name == "sexdisplay"));
    sched.mark_ready("sexdisplay", 20);
    sched.mark_ready("sexdrive", 25);
    sched.mark_ready("sexinput", 30);

    // Essential sexfiles unlocks and finishes.
    let w1 = sched.poll_ready(35);
    assert_eq!(w1.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), vec!["sexfiles"]);
    sched.mark_ready("sexfiles", 45);

    // Essential silk-shell unlocks and finishes -> Spindle MUST launch even though
    // optional services (sexacpi, denim, saddle, sexusb, sexbell, cufflinks) have NOT started or failed!
    let w2 = sched.poll_ready(50);
    assert_eq!(w2.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), vec!["silk-shell"]);
    sched.mark_ready("silk-shell", 60);

    let w3: Vec<String> = sched.poll_ready(65).into_iter().map(|l| l.name).collect();
    assert!(w3.contains(&"spindle".to_string()), "Spindle must launch without optional services");
    assert_eq!(w3[0], "spindle", "Spindle keeps top Essential priority");
    sched.mark_ready("silkbar", 70);
    sched.mark_ready("spindle", 72);

    // Optional services fail / crash-loop into quarantine or hang forever without calling mark_ready.
    for opt in ["sexacpi", "denim", "saddle"] {
        let entry = table.get(opt).unwrap().clone();
        for attempt in 0..=entry.max_restarts {
            let act = sup.report_exit(&entry, -1, 75 + attempt as u64);
            if attempt == entry.max_restarts {
                assert!(matches!(act, Some(SupervisorAction::Quarantined { .. })));
            }
        }
    }
    // `sexusb` stays hung forever (never mark_ready), blocking only `sexbell` and `cufflinks`.

    // Desktop painted -> PostDesktop unlocks; Tether depends ONLY on `silk-shell` + `sexnet`.
    assert!(sched.on_desktop_shown(80));
    let post0: Vec<String> = sched.poll_ready(80).into_iter().map(|l| l.name).collect();
    assert!(post0.contains(&"sexnet".to_string()));
    sched.mark_ready("sexnet", 95);

    // Even with sexacpi/denim/saddle quarantined and sexusb hung, Tether MUST launch once sexnet is ready!
    let post1: Vec<String> = sched.poll_ready(100).into_iter().map(|l| l.name).collect();
    assert!(
        post1.contains(&"tether".to_string()),
        "Tether must still start when optional services fail or hang: got {:?}",
        post1
    );
}

#[test]
fn supervisor_next_deadline_ms_tracks_steady_earliest_overdue_and_disabled() {
    let table = default_sexos_table();
    let mut sup = Supervisor::from_table(&table);

    // Steady states (Down/Dormant/Running/Starting) have no timer deadline -> 0 Hz idle.
    assert_eq!(sup.next_deadline_ms(1_000), None);
    sup.mark_running("sexnet", 13, 1_000);
    sup.mark_running("sexusb", 5, 1_000);
    let _ = sup.request_up("spindle");
    assert_eq!(sup.next_deadline_ms(1_000), None);

    // Crash sexnet (backoff 500 -> retry_at 2500) and sexusb (backoff 200 -> retry_at 2250).
    let net_entry = ServiceEntry::new(
        "sexnet",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        3,
        500,
    );
    let usb_entry = ServiceEntry::new(
        "sexusb",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        3,
        200,
    );
    assert_eq!(sup.report_exit(&net_entry, 1, 2_000), None);
    assert_eq!(sup.next_deadline_ms(2_000), Some(2_500));
    assert_eq!(sup.next_deadline_ms(2_499), Some(2_500));

    assert_eq!(sup.report_exit(&usb_entry, 1, 2_050), None);
    // Earliest pending backoff wins.
    assert_eq!(sup.next_deadline_ms(2_050), Some(2_250));
    assert_eq!(sup.next_deadline_ms(2_249), Some(2_250));

    // Exact deadline and overdue timestamps return Some(now_ms).
    assert_eq!(sup.next_deadline_ms(2_250), Some(2_250));
    assert_eq!(sup.next_deadline_ms(2_400), Some(2_400));

    // Ticking fires sexusb; only sexnet's 2500 deadline remains.
    let actions = sup.tick(2_400);
    assert_eq!(
        actions,
        vec![SupervisorAction::Start {
            name: "sexusb".to_string()
        }]
    );
    assert_eq!(sup.next_deadline_ms(2_400), Some(2_500));

    // Ticking at 2500 clears the last backoff -> back to None (0 Hz idle).
    let actions2 = sup.tick(2_500);
    assert_eq!(
        actions2,
        vec![SupervisorAction::Start {
            name: "sexnet".to_string()
        }]
    );
    assert_eq!(sup.next_deadline_ms(2_500), None);

    // Backoff with desired_up == false or cleared via request_down/request_restart/quarantine -> None.
    assert_eq!(sup.report_exit(&net_entry, 1, 3_000), None);
    assert_eq!(sup.next_deadline_ms(3_000), Some(4_000));
    sup.record_mut("sexnet").unwrap().desired_up = false;
    assert_eq!(sup.next_deadline_ms(3_000), None);

    sup.record_mut("sexnet").unwrap().desired_up = true;
    assert_eq!(sup.next_deadline_ms(3_000), Some(4_000));
    let _ = sup.request_restart("sexnet");
    assert_eq!(sup.next_deadline_ms(3_000), None);

    // Quarantined service produces no periodic wakeup.
    let zero_retry = ServiceEntry::new(
        "saddle",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        0,
        250,
    );
    sup.mark_running("saddle", 54, 3_000);
    assert!(matches!(
        sup.report_exit(&zero_retry, 1, 3_100),
        Some(SupervisorAction::Quarantined { .. })
    ));
    assert_eq!(sup.next_deadline_ms(3_100), None);
}

#[test]
fn tantalize_next_deadline_ms_and_zero_churn_steady_state() {
    let table = default_sexos_table();
    let created = 1_000;
    let fallback_at = created + POST_DESKTOP_FALLBACK_MS;
    let mut sched = TantalizeScheduler::from_table(&table, created).expect("valid schedule");

    // Immediately after creation, Prewarm nodes are runnable now.
    assert!(sched.has_pending_transitions(created));
    assert_eq!(sched.next_deadline_ms(created), Some(created));

    // After launching Prewarm, only PostDesktop roots have satisfied deps -> exact fallback deadline.
    let w0 = sched.poll_ready(created);
    assert_eq!(w0.len(), 3);
    assert!(!sched.has_pending_transitions(created));
    assert_eq!(sched.next_deadline_ms(created), Some(fallback_at));
    assert_eq!(sched.next_deadline_ms(fallback_at - 1), Some(fallback_at));

    // At exact fallback boundary or overdue, deadline collapses to Some(now_ms).
    assert!(sched.has_pending_transitions(fallback_at));
    assert_eq!(sched.next_deadline_ms(fallback_at), Some(fallback_at));
    assert!(sched.has_pending_transitions(fallback_at + 4_321));
    assert_eq!(
        sched.next_deadline_ms(fallback_at + 4_321),
        Some(fallback_at + 4_321)
    );

    // Desktop-shown arriving early unlocks PostDesktop roots immediately.
    assert!(sched.on_desktop_shown(2_000));
    assert!(sched.has_pending_transitions(2_000));
    assert_eq!(sched.next_deadline_ms(2_000), Some(2_000));
    let post_roots = sched.poll_ready(2_000);
    assert!(!post_roots.is_empty());

    // Remaining pending nodes are blocked on dependencies (event-driven, no timer needed).
    assert!(!sched.has_pending_transitions(2_000));
    assert_eq!(sched.next_deadline_ms(2_000), None);
    assert!(sched.poll_ready(2_000).is_empty());

    // Bring all dependencies up and drain remaining launches to steady state.
    for name in [
        "sexdisplay",
        "sexdrive",
        "sexinput",
        "sexusb",
        "sexfiles",
        "silk-shell",
        "silkbar",
        "spindle",
        "sexbell",
        "cufflinks",
        "sexnet",
        "sexacpi",
        "denim",
        "saddle",
    ] {
        sched.mark_ready(name, 2_100);
        let _ = sched.poll_ready(2_100);
    }

    // Steady state: 0 pending transitions, None deadline, repeated polls are no-ops.
    for t in [2_100, 3_000, 10_000, 1_000_000] {
        assert!(!sched.has_pending_transitions(t));
        assert_eq!(sched.next_deadline_ms(t), None);
        assert!(sched.poll_ready(t).is_empty());
    }
}

#[test]
fn tantalize_post_desktop_blocked_on_dep_and_sexinit_boot_reaches_zero_hz() {
    // 1. Custom table where the only PostDesktop service depends on an Essential service:
    //    no fallback wakeup until that dependency is ready.
    let mut custom = ServiceTable::new();
    custom.upsert(ServiceEntry::new(
        "sexdisplay",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        8,
        250,
    ));
    custom.upsert(ServiceEntry::new(
        "sexdrive",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &[],
        8,
        250,
    ));
    custom.upsert(ServiceEntry::new(
        "sexfiles",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["sexdrive"],
        8,
        250,
    ));
    custom.upsert(ServiceEntry::new(
        "silk-shell",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["sexdisplay", "sexfiles"],
        8,
        250,
    ));
    custom.upsert(ServiceEntry::new(
        "late-bg",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["silk-shell"],
        4,
        250,
    ));

    let mut sched = TantalizeScheduler::from_table(&custom, 1_000).expect("valid custom table");
    let _ = sched.poll_ready(1_000); // launches sexdisplay, sexdrive
    // late-bg depends on silk-shell (not ready) -> no timer deadline yet!
    assert_eq!(sched.next_deadline_ms(1_000), None);

    sched.mark_ready("sexdisplay", 1_050);
    sched.mark_ready("sexdrive", 1_050);
    let _ = sched.poll_ready(1_050); // launches sexfiles
    sched.mark_ready("sexfiles", 1_100);
    let _ = sched.poll_ready(1_100); // launches silk-shell
    assert_eq!(sched.next_deadline_ms(1_100), None);

    // Once silk-shell is ready before fallback, late-bg now arms the exact fallback deadline.
    sched.mark_ready("silk-shell", 1_200);
    assert_eq!(
        sched.next_deadline_ms(1_200),
        Some(1_000 + POST_DESKTOP_FALLBACK_MS)
    );
    let launched = sched.poll_ready(1_000 + POST_DESKTOP_FALLBACK_MS);
    assert_eq!(
        launched.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        vec!["late-bg"]
    );
    assert_eq!(
        sched.next_deadline_ms(1_000 + POST_DESKTOP_FALLBACK_MS),
        None
    );

    // 2. Replicate `sexinit`'s exact Stage-0 boot handoff and prove both Supervisor
    //    and TantalizeScheduler reach None (0 Hz idle) once PostDesktop releases.
    let table = default_sexos_table();
    let boot_now = 500;
    let mut sup = Supervisor::from_table(&table);
    let mut boot_sched = TantalizeScheduler::from_table(&table, boot_now).expect("valid table");
    let _ = boot_sched.poll_ready(boot_now);
    for (pd_id, name) in [
        (1u32, "sexdisplay"),
        (2, "sexdrive"),
        (3, "silk-shell"),
        (4, "sexinput"),
        (5, "sexusb"),
        (6, "silkbar"),
        (10, "sexbell"),
        (11, "sexfiles"),
        (13, "sexnet"),
    ] {
        sup.mark_running(name, pd_id, boot_now);
        boot_sched.mark_ready(name, boot_now);
    }
    // First loop tick launches `spindle` immediately.
    let ess = boot_sched.poll_ready(boot_now);
    assert_eq!(
        ess.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
        vec!["spindle"]
    );
    // Next deadline is exact PostDesktop fallback.
    assert_eq!(sup.next_deadline_ms(boot_now), None);
    assert_eq!(
        boot_sched.next_deadline_ms(boot_now),
        Some(boot_now + POST_DESKTOP_FALLBACK_MS)
    );
    // OP_DESKTOP_SHOWN arrives -> launches sexacpi/denim/saddle/cufflinks -> permanent 0 Hz!
    assert!(boot_sched.on_desktop_shown(boot_now + 120));
    let post = boot_sched.poll_ready(boot_now + 120);
    assert_eq!(post.len(), 4);
    assert_eq!(sup.next_deadline_ms(boot_now + 120), None);
    assert_eq!(boot_sched.next_deadline_ms(boot_now + 120), None);
    assert!(!boot_sched.has_pending_transitions(boot_now + 120));

    // 3. Saturating arithmetic near u64::MAX must never overflow.
    let mut near_max = TantalizeScheduler::from_table(&table, u64::MAX - 10).expect("valid");
    let _ = near_max.poll_ready(u64::MAX - 10);
    assert_eq!(near_max.next_deadline_ms(u64::MAX - 5), Some(u64::MAX));
}
