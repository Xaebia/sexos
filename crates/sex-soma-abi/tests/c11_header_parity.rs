// SPDX-License-Identifier: Apache-2.0 OR MIT
//! C11 header ABI parity tests for `#2005` (`DekkerDoorbell`) and `#2035`
//! (`ShadowGateConfig`, `ShadowRegretTracker`, `AdvisoryMode`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use sex_soma_abi::ring::{AWAKE_ACTIVE, AWAKE_NOTIFIED, AWAKE_SLEEPING};
use sex_soma_abi::{AdvisoryMode, DekkerDoorbell, ShadowGateConfig, ShadowRegretTracker};
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn rust_layout_matches_c11_abi_contract() {
    // DekkerDoorbell 3-state constants (#2005)
    assert_eq!(AWAKE_SLEEPING, 0);
    assert_eq!(AWAKE_ACTIVE, 1);
    assert_eq!(AWAKE_NOTIFIED, 2);

    // DekkerDoorbell size/align (field offsets 0/64/128 are const-asserted in src/ring.rs)
    assert_eq!(size_of::<DekkerDoorbell>(), 192);
    assert_eq!(align_of::<DekkerDoorbell>(), 64);

    // AdvisoryMode constants (#2035)
    assert_eq!(AdvisoryMode::Off as u8, 0);
    assert_eq!(AdvisoryMode::Shadow as u8, 1);
    assert_eq!(AdvisoryMode::On as u8, 2);

    // ShadowGateConfig size/align/field offsets (#2035)
    assert_eq!(size_of::<ShadowGateConfig>(), 24);
    assert_eq!(align_of::<ShadowGateConfig>(), 8);
    assert_eq!(offset_of!(ShadowGateConfig, min_pairs), 0);
    assert_eq!(offset_of!(ShadowGateConfig, required_margin), 8);
    assert_eq!(offset_of!(ShadowGateConfig, max_consecutive_regressions), 16);
    assert_eq!(offset_of!(ShadowGateConfig, reserved), 20);

    // ShadowRegretTracker size/align/field offsets (#2035)
    assert_eq!(size_of::<ShadowRegretTracker>(), 80);
    assert_eq!(align_of::<ShadowRegretTracker>(), 8);
    assert_eq!(offset_of!(ShadowRegretTracker, config), 0);
    assert_eq!(offset_of!(ShadowRegretTracker, pairs), 24);
    assert_eq!(offset_of!(ShadowRegretTracker, wins), 32);
    assert_eq!(offset_of!(ShadowRegretTracker, regressions), 40);
    assert_eq!(offset_of!(ShadowRegretTracker, soma_violations), 48);
    assert_eq!(offset_of!(ShadowRegretTracker, regret_sum_lo), 56);
    assert_eq!(offset_of!(ShadowRegretTracker, regret_sum_hi), 64);
    assert_eq!(offset_of!(ShadowRegretTracker, consecutive_regressions), 72);
    assert_eq!(offset_of!(ShadowRegretTracker, kill_tripped), 76);
    assert_eq!(offset_of!(ShadowRegretTracker, reserved), 77);
}

#[test]
fn c11_header_compiles_cleanly_and_matches_rust() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!(
        "sex_soma_abi_c11_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir for C11 probe");

    let c_src = tmp_dir.join("probe.c");
    let bin_path = tmp_dir.join("probe");

    let probe_code = r#"
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>
#include "sex_soma_abi.h"

int main(void) {
    printf("AWAKE_SLEEPING=%u\n", (unsigned)SEX_SOMA_AWAKE_SLEEPING);
    printf("AWAKE_ACTIVE=%u\n", (unsigned)SEX_SOMA_AWAKE_ACTIVE);
    printf("AWAKE_NOTIFIED=%u\n", (unsigned)SEX_SOMA_AWAKE_NOTIFIED);

    printf("ADVISORY_OFF=%u\n", (unsigned)SEX_SOMA_ADVISORY_OFF);
    printf("ADVISORY_SHADOW=%u\n", (unsigned)SEX_SOMA_ADVISORY_SHADOW);
    printf("ADVISORY_ON=%u\n", (unsigned)SEX_SOMA_ADVISORY_ON);

    printf("dekker.size=%zu\n", sizeof(sex_soma_dekker_doorbell_t));
    printf("dekker.align=%zu\n", alignof(sex_soma_dekker_doorbell_t));
    printf("dekker.awake=%zu\n", offsetof(sex_soma_dekker_doorbell_t, awake));
    printf("dekker.wakes_needed=%zu\n", offsetof(sex_soma_dekker_doorbell_t, wakes_needed));
    printf("dekker.wakes_suppressed=%zu\n", offsetof(sex_soma_dekker_doorbell_t, wakes_suppressed));
    printf("dekker.wakes_coalesced=%zu\n", offsetof(sex_soma_dekker_doorbell_t, wakes_coalesced));
    printf("dekker.sleep_aborts=%zu\n", offsetof(sex_soma_dekker_doorbell_t, sleep_aborts));

    printf("shadow_cfg.size=%zu\n", sizeof(sex_soma_shadow_gate_config_t));
    printf("shadow_cfg.align=%zu\n", alignof(sex_soma_shadow_gate_config_t));
    printf("shadow_cfg.min_pairs=%zu\n", offsetof(sex_soma_shadow_gate_config_t, min_pairs));
    printf("shadow_cfg.required_margin=%zu\n", offsetof(sex_soma_shadow_gate_config_t, required_margin));
    printf("shadow_cfg.max_consecutive_regressions=%zu\n", offsetof(sex_soma_shadow_gate_config_t, max_consecutive_regressions));
    printf("shadow_cfg.reserved=%zu\n", offsetof(sex_soma_shadow_gate_config_t, reserved));

    printf("shadow_trk.size=%zu\n", sizeof(sex_soma_shadow_regret_tracker_t));
    printf("shadow_trk.align=%zu\n", alignof(sex_soma_shadow_regret_tracker_t));
    printf("shadow_trk.config=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, config));
    printf("shadow_trk.pairs=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, pairs));
    printf("shadow_trk.wins=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, wins));
    printf("shadow_trk.regressions=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, regressions));
    printf("shadow_trk.soma_violations=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, soma_violations));
    printf("shadow_trk.regret_sum_lo=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, regret_sum_lo));
    printf("shadow_trk.regret_sum_hi=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, regret_sum_hi));
    printf("shadow_trk.consecutive_regressions=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, consecutive_regressions));
    printf("shadow_trk.kill_tripped=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, kill_tripped));
    printf("shadow_trk.reserved=%zu\n", offsetof(sex_soma_shadow_regret_tracker_t, reserved));
    return 0;
}
"#;
    fs::write(&c_src, probe_code).expect("write probe.c");

    let compile = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&include_dir)
        .arg(&c_src)
        .arg("-o")
        .arg(&bin_path)
        .output();

    let compile = match compile {
        Ok(out) => out,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            eprintln!("SKIP: `cc` not found; skipping C11 header compile check");
            let _ = fs::remove_dir_all(&tmp_dir);
            return;
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&tmp_dir);
            panic!("failed to invoke cc: {e}");
        }
    };

    if !compile.status.success() {
        let stderr = String::from_utf8_lossy(&compile.stderr);
        let stdout = String::from_utf8_lossy(&compile.stdout);
        let _ = fs::remove_dir_all(&tmp_dir);
        panic!("cc -std=c11 -Wall -Wextra -Werror failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    }

    let run = Command::new(&bin_path)
        .output()
        .expect("run compiled C11 probe");
    let _ = fs::remove_dir_all(&tmp_dir);
    assert!(
        run.status.success(),
        "C11 probe exited with {:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );

    let stdout = String::from_utf8(run.stdout).expect("UTF-8 probe output");
    print!("C11_PROBE_OK:\n{stdout}");

    let mut kv = BTreeMap::new();
    for line in stdout.lines() {
        let (k, v) = line
            .split_once('=')
            .unwrap_or_else(|| panic!("unexpected probe line: {line}"));
        let parsed: usize = v
            .parse()
            .unwrap_or_else(|e| panic!("bad int in `{line}`: {e}"));
        kv.insert(k.to_string(), parsed);
    }

    let expected: &[(&str, usize)] = &[
        ("AWAKE_SLEEPING", AWAKE_SLEEPING as usize),
        ("AWAKE_ACTIVE", AWAKE_ACTIVE as usize),
        ("AWAKE_NOTIFIED", AWAKE_NOTIFIED as usize),
        ("ADVISORY_OFF", AdvisoryMode::Off as usize),
        ("ADVISORY_SHADOW", AdvisoryMode::Shadow as usize),
        ("ADVISORY_ON", AdvisoryMode::On as usize),
        ("dekker.size", size_of::<DekkerDoorbell>()),
        ("dekker.align", align_of::<DekkerDoorbell>()),
        ("dekker.awake", 0),
        ("dekker.wakes_needed", 64),
        ("dekker.wakes_suppressed", 72),
        ("dekker.wakes_coalesced", 80),
        ("dekker.sleep_aborts", 128),
        ("shadow_cfg.size", size_of::<ShadowGateConfig>()),
        ("shadow_cfg.align", align_of::<ShadowGateConfig>()),
        ("shadow_cfg.min_pairs", offset_of!(ShadowGateConfig, min_pairs)),
        (
            "shadow_cfg.required_margin",
            offset_of!(ShadowGateConfig, required_margin),
        ),
        (
            "shadow_cfg.max_consecutive_regressions",
            offset_of!(ShadowGateConfig, max_consecutive_regressions),
        ),
        ("shadow_cfg.reserved", offset_of!(ShadowGateConfig, reserved)),
        ("shadow_trk.size", size_of::<ShadowRegretTracker>()),
        ("shadow_trk.align", align_of::<ShadowRegretTracker>()),
        ("shadow_trk.config", offset_of!(ShadowRegretTracker, config)),
        ("shadow_trk.pairs", offset_of!(ShadowRegretTracker, pairs)),
        ("shadow_trk.wins", offset_of!(ShadowRegretTracker, wins)),
        (
            "shadow_trk.regressions",
            offset_of!(ShadowRegretTracker, regressions),
        ),
        (
            "shadow_trk.soma_violations",
            offset_of!(ShadowRegretTracker, soma_violations),
        ),
        (
            "shadow_trk.regret_sum_lo",
            offset_of!(ShadowRegretTracker, regret_sum_lo),
        ),
        (
            "shadow_trk.regret_sum_hi",
            offset_of!(ShadowRegretTracker, regret_sum_hi),
        ),
        (
            "shadow_trk.consecutive_regressions",
            offset_of!(ShadowRegretTracker, consecutive_regressions),
        ),
        (
            "shadow_trk.kill_tripped",
            offset_of!(ShadowRegretTracker, kill_tripped),
        ),
        ("shadow_trk.reserved", offset_of!(ShadowRegretTracker, reserved)),
    ];

    for (k, want) in expected {
        let got = kv.get(*k).copied().unwrap_or_else(|| panic!("missing key {k}"));
        assert_eq!(got, *want, "C11 vs Rust mismatch for {k}: C11={got}, Rust={want}");
    }
    assert_eq!(kv.len(), expected.len(), "unexpected extra keys in C11 probe output");
}
