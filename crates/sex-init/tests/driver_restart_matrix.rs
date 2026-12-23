// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Multi-round automated driver-restart stress test matrix covering every
//! restartable service/driver in `sex-init` (`DRIVER_RESTART_MATRIX`).

use sex_init::{
    audit_table, capability_for, default_sexos_table, execute, non_restartable_drivers,
    parse_command, restartable_drivers, RestartPolicy, ServiceEntry, ServiceKind, ServiceState,
    Supervisor, SupervisorAction, HEALTHY_UPTIME_RESET_MS,
};

#[test]
fn matrix_covers_every_driver_and_documents_non_restartable_silkbar() {
    let restartable: Vec<_> = restartable_drivers().collect();
    let non_restartable: Vec<_> = non_restartable_drivers().collect();

    // All 13 kernel-captured services/drivers must be present and marked hot-restartable.
    for expected in [
        "sexdisplay",
        "sexdrive",
        "silk-shell",
        "sexinput",
        "sexusb",
        "sexbell",
        "sexfiles",
        "sexnet",
        "sexacpi",
        "denim",
        "cufflinks",
        "sexgpu-nv",
        "saddle",
    ] {
        let cap = capability_for(expected).expect("driver missing from DRIVER_RESTART_MATRIX");
        assert!(cap.kernel_captured, "{} must be kernel-captured", expected);
        assert!(cap.hot_restartable, "{} must be hot-restartable", expected);
        assert!(cap.epoch_fenced, "{} must enforce epoch fencing", expected);
        assert!(!cap.notes.is_empty());
    }
    assert_eq!(restartable.len(), 13);

    // `silkbar` must be explicitly documented as non-hot-restartable with root cause.
    assert_eq!(non_restartable.len(), 1);
    let silkbar = non_restartable[0];
    assert_eq!(silkbar.name, "silkbar");
    assert!(!silkbar.kernel_captured);
    assert!(!silkbar.hot_restartable);
    assert!(silkbar.notes.contains("startup_inbox"));

    // Auditing the default table surfaces `silkbar` as a documented gap.
    let table = default_sexos_table();
    let gaps = audit_table(&table);
    assert!(
        gaps.iter().any(|g| g.service == "silkbar" && g.reason.contains("not hot-restartable")),
        "expected silkbar audit gap, got {:?}",
        gaps
    );

    // `sv matrix` CLI command executes and prints every driver + notes.
    let mut mut_table = default_sexos_table();
    let mut sup = Supervisor::from_table(&mut_table);
    let cmd = parse_command("sv matrix").unwrap();
    let out = execute(&mut mut_table, &mut sup, cmd, 1000, true).unwrap();
    assert!(out.contains("sexdrive"));
    assert!(out.contains("sexfiles"));
    assert!(out.contains("silkbar"));
    assert!(out.contains("NOT hot-restartable"));
}

#[test]
fn multi_round_restart_stress_matrix_across_all_restartable_drivers() {
    let mut table = default_sexos_table();
    // Ensure `sexgpu-nv` is present in the test supervisor table as well.
    table.upsert(ServiceEntry::new(
        "sexgpu-nv",
        ServiceKind::Service,
        true,
        RestartPolicy::Always,
        &["sexacpi"],
        5,
        500,
    ));

    let mut sup = Supervisor::from_table(&table);
    let mut now_ms = 1_000u64;

    // Seed every restartable service as initially running at epoch 1.
    for cap in restartable_drivers() {
        sup.mark_running(cap.name, cap.pd_id, now_ms);
    }

    // Exercise 5 full fault -> backoff -> tick -> restart -> epoch-advance rounds
    // across every restartable driver in the matrix (13 * 5 = 65 restart cycles).
    for round in 1u32..=5 {
        for cap in restartable_drivers() {
            let entry = table.get(cap.name).unwrap().clone();
            // Advance past healthy uptime reset every odd round to verify counter reset;
            // keep inside crash-loop window on even rounds to verify backoff growth.
            if round % 2 == 1 {
                now_ms += HEALTHY_UPTIME_RESET_MS + 50;
            } else {
                now_ms += 200;
            }

            let action = sup.report_exit(&entry, -11, now_ms);
            assert_eq!(
                action, None,
                "driver {} prematurely quarantined on round {}",
                cap.name, round
            );

            let delay_ms = match sup.record(cap.name).unwrap().state {
                ServiceState::Backoff { delay_ms, .. } => delay_ms,
                ref other => panic!("expected Backoff for {}, got {:?}", cap.name, other),
            };

            // Before backoff elapses, tick must NOT start it.
            let early_actions = sup.tick(now_ms + delay_ms - 1);
            assert!(
                !early_actions
                    .iter()
                    .any(|a| matches!(a, SupervisorAction::Start { name } if name == cap.name)),
                "{} restarted before backoff {} ms elapsed",
                cap.name,
                delay_ms
            );

            // Once backoff elapses, tick emits Start and increments total_restarts.
            now_ms += delay_ms;
            let ready_actions = sup.tick(now_ms);
            assert!(
                ready_actions
                    .iter()
                    .any(|a| matches!(a, SupervisorAction::Start { name } if name == cap.name)),
                "{} did not restart after backoff {} ms",
                cap.name,
                delay_ms
            );

            sup.mark_running(cap.name, cap.pd_id, now_ms);
            let rec = sup.record(cap.name).unwrap();
            assert_eq!(rec.state, ServiceState::Running);
            assert_eq!(rec.total_restarts, round);
        }
    }

    // Verify crash-loop quarantine & recovery on every restartable driver.
    for cap in restartable_drivers() {
        let entry = table.get(cap.name).unwrap().clone();
        // Ensure a full healthy-uptime window has elapsed since `mark_running`
        // so the first rapid fault resets `consecutive_failures` back to 1.
        sup.mark_running(cap.name, cap.pd_id, now_ms);
        now_ms += HEALTHY_UPTIME_RESET_MS + 100;

        for failure in 1..=entry.max_restarts {
            now_ms += 100;
            assert_eq!(sup.report_exit(&entry, -9, now_ms), None);
            if let ServiceState::Backoff { delay_ms, .. } = sup.record(cap.name).unwrap().state {
                now_ms += delay_ms;
                let _ = sup.tick(now_ms);
                sup.mark_running(cap.name, cap.pd_id, now_ms);
            } else {
                panic!("expected Backoff on failure {} for {}", failure, cap.name);
            }
        }

        // Next rapid crash exceeds max_restarts -> must quarantine.
        now_ms += 100;
        let q = sup.report_exit(&entry, -9, now_ms);
        assert!(
            matches!(q, Some(SupervisorAction::Quarantined { ref name, .. }) if name == cap.name),
            "expected quarantine for {} after >{} rapid crashes",
            cap.name,
            entry.max_restarts
        );
        assert!(matches!(
            sup.record(cap.name).unwrap().state,
            ServiceState::Quarantined { .. }
        ));

        // Unquarantine must return it cleanly to Down/Starting.
        assert!(sup.unquarantine(cap.name));
        assert_eq!(sup.record(cap.name).unwrap().state, ServiceState::Down);
    }
}
