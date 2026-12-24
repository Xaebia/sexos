// SPDX-License-Identifier: GPL-3.0-only

use sex_episodes::vericoding::{
    content_fingerprint, validate_for_training, QualityScore, RejectReason, VericodingEpisode,
};

fn valid_episode() -> VericodingEpisode<'static> {
    VericodingEpisode {
        task: "Fix integer overflow in episode duration parser",
        reasoning_summary: "Observed unchecked addition in duration calculation; replaced with saturating_add and added boundary tests.",
        verifier_cmd: "cargo test -p sex-episodes",
        verifier_passed: true,
        repaired: false,
        diff_lines_added: 12,
        diff_lines_deleted: 4,
        formal_spec_present: false,
    }
}

#[test]
fn rejects_unverified_episode() {
    let mut ep = valid_episode();
    ep.verifier_passed = false;
    assert_eq!(validate_for_training(&ep), Err(RejectReason::Unverified));
}

#[test]
fn rejects_empty_and_whitespace_fields() {
    let mut ep = valid_episode();
    ep.task = "";
    assert_eq!(validate_for_training(&ep), Err(RejectReason::EmptyTask));

    ep.task = "   \t\n  ";
    assert_eq!(validate_for_training(&ep), Err(RejectReason::EmptyTask));

    let mut ep = valid_episode();
    ep.reasoning_summary = "";
    assert_eq!(validate_for_training(&ep), Err(RejectReason::EmptyReasoning));

    ep.reasoning_summary = " \n ";
    assert_eq!(validate_for_training(&ep), Err(RejectReason::EmptyReasoning));

    let mut ep = valid_episode();
    ep.verifier_cmd = "";
    assert_eq!(
        validate_for_training(&ep),
        Err(RejectReason::EmptyVerifierCommand)
    );

    ep.verifier_cmd = "\t ";
    assert_eq!(
        validate_for_training(&ep),
        Err(RejectReason::EmptyVerifierCommand)
    );
}

#[test]
fn rejects_zero_signal_empty_diff() {
    let mut ep = valid_episode();
    ep.diff_lines_added = 0;
    ep.diff_lines_deleted = 0;
    assert_eq!(validate_for_training(&ep), Err(RejectReason::EmptyDiff));
}

#[test]
fn accepts_single_line_add_or_delete_diffs() {
    let mut add_only = valid_episode();
    add_only.diff_lines_added = 1;
    add_only.diff_lines_deleted = 0;
    assert!(validate_for_training(&add_only).is_ok());

    let mut delete_only = valid_episode();
    delete_only.diff_lines_added = 0;
    delete_only.diff_lines_deleted = 5;
    assert!(validate_for_training(&delete_only).is_ok());
}

#[test]
fn rejects_all_secret_and_pii_patterns_across_fields() {
    let patterns = [
        "ghp_",
        "github_pat_",
        "sk-",
        "AIza",
        "AKIA",
        "BEGIN PRIVATE KEY",
        "/Users/",
        "/home/",
    ];

    for pattern in patterns {
        let leaked = format!("prefix {pattern}example_value suffix");

        let mut ep_task = valid_episode();
        ep_task.task = &leaked;
        assert_eq!(
            validate_for_training(&ep_task),
            Err(RejectReason::SecretOrPiiDetected(pattern)),
            "failed to detect {pattern} in task"
        );

        let mut ep_reasoning = valid_episode();
        ep_reasoning.reasoning_summary = &leaked;
        assert_eq!(
            validate_for_training(&ep_reasoning),
            Err(RejectReason::SecretOrPiiDetected(pattern)),
            "failed to detect {pattern} in reasoning_summary"
        );

        let mut ep_cmd = valid_episode();
        ep_cmd.verifier_cmd = &leaked;
        assert_eq!(
            validate_for_training(&ep_cmd),
            Err(RejectReason::SecretOrPiiDetected(pattern)),
            "failed to detect {pattern} in verifier_cmd"
        );
    }
}

#[test]
fn rejects_algorithm_qualified_pem_private_keys_across_fields() {
    let pem_headers = [
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----",
        "noise BEGIN something then -----BEGIN RSA PRIVATE KEY-----",
    ];

    for header in pem_headers {
        let payload = format!("line1\n{header}\nline3");

        let mut ep_task = valid_episode();
        ep_task.task = &payload;
        assert_eq!(
            validate_for_training(&ep_task),
            Err(RejectReason::SecretOrPiiDetected("BEGIN PRIVATE KEY")),
            "failed to detect PEM header {header} in task"
        );

        let mut ep_reasoning = valid_episode();
        ep_reasoning.reasoning_summary = &payload;
        assert_eq!(
            validate_for_training(&ep_reasoning),
            Err(RejectReason::SecretOrPiiDetected("BEGIN PRIVATE KEY")),
            "failed to detect PEM header {header} in reasoning_summary"
        );

        let mut ep_cmd = valid_episode();
        ep_cmd.verifier_cmd = &payload;
        assert_eq!(
            validate_for_training(&ep_cmd),
            Err(RejectReason::SecretOrPiiDetected("BEGIN PRIVATE KEY")),
            "failed to detect PEM header {header} in verifier_cmd"
        );
    }

    // Separate lines ("BEGIN " on line 1, "PRIVATE KEY" on line 2) should not false-positive.
    let mut benign = valid_episode();
    benign.reasoning_summary = "BEGIN section\nPRIVATE KEY discussion in docs";
    assert!(validate_for_training(&benign).is_ok());
}

#[test]
fn enforces_score_ordering_and_bounds() {
    let basic_pass = valid_episode();

    let mut verified_repair = valid_episode();
    verified_repair.repaired = true;

    let mut verified_repair_formal = valid_episode();
    verified_repair_formal.repaired = true;
    verified_repair_formal.formal_spec_present = true;

    let basic_score = validate_for_training(&basic_pass).expect("basic pass should validate");
    let repair_score =
        validate_for_training(&verified_repair).expect("verified repair should validate");
    let formal_score = validate_for_training(&verified_repair_formal)
        .expect("verified repair + formal spec should validate");

    assert!(formal_score > repair_score);
    assert!(repair_score > basic_score);
    assert!(formal_score.get() <= QualityScore::MAX);
    assert!(u8::from(basic_score) > 0);
}

#[test]
fn tier_ordering_holds_even_across_diff_and_reasoning_extremes() {
    let best_basic = VericodingEpisode {
        task: "Tighten parser",
        reasoning_summary: &"x".repeat(200),
        verifier_cmd: "cargo test",
        verifier_passed: true,
        repaired: false,
        diff_lines_added: 5,
        diff_lines_deleted: 2,
        formal_spec_present: false,
    };

    let worst_repair = VericodingEpisode {
        task: "Repair large module",
        reasoning_summary: "x",
        verifier_cmd: "cargo test",
        verifier_passed: true,
        repaired: true,
        diff_lines_added: u32::MAX,
        diff_lines_deleted: u32::MAX,
        formal_spec_present: false,
    };

    let best_repair = VericodingEpisode {
        formal_spec_present: false,
        repaired: true,
        ..best_basic
    };

    let worst_repair_formal = VericodingEpisode {
        formal_spec_present: true,
        ..worst_repair
    };

    let s_best_basic = validate_for_training(&best_basic).unwrap();
    let s_worst_repair = validate_for_training(&worst_repair).unwrap();
    let s_best_repair = validate_for_training(&best_repair).unwrap();
    let s_worst_repair_formal = validate_for_training(&worst_repair_formal).unwrap();

    assert!(s_worst_repair > s_best_basic);
    assert!(s_worst_repair_formal > s_best_repair);
}

#[test]
fn concise_diffs_score_higher_within_same_tier() {
    let mut concise = valid_episode();
    concise.diff_lines_added = 8;
    concise.diff_lines_deleted = 4;

    let mut bloated = valid_episode();
    bloated.diff_lines_added = 600;
    bloated.diff_lines_deleted = 350;

    let concise_score = validate_for_training(&concise).unwrap();
    let bloated_score = validate_for_training(&bloated).unwrap();
    assert!(concise_score > bloated_score);
}

#[test]
fn fingerprint_is_deterministic_and_sensitive_to_all_fields() {
    let base = valid_episode();
    assert_eq!(base.fingerprint(), content_fingerprint(&base));
    assert_eq!(base.fingerprint(), base.fingerprint());

    let mut changed_task = base;
    changed_task.task = "Different task";
    assert_ne!(base.fingerprint(), changed_task.fingerprint());

    let mut changed_reasoning = base;
    changed_reasoning.reasoning_summary = "Different reasoning";
    assert_ne!(base.fingerprint(), changed_reasoning.fingerprint());

    let mut changed_cmd = base;
    changed_cmd.verifier_cmd = "cargo test --all";
    assert_ne!(base.fingerprint(), changed_cmd.fingerprint());

    let mut changed_verified = base;
    changed_verified.verifier_passed = false;
    assert_ne!(base.fingerprint(), changed_verified.fingerprint());

    let mut changed_repaired = base;
    changed_repaired.repaired = true;
    assert_ne!(base.fingerprint(), changed_repaired.fingerprint());

    let mut changed_added = base;
    changed_added.diff_lines_added += 1;
    assert_ne!(base.fingerprint(), changed_added.fingerprint());

    let mut changed_deleted = base;
    changed_deleted.diff_lines_deleted += 1;
    assert_ne!(base.fingerprint(), changed_deleted.fingerprint());

    let mut changed_formal = base;
    changed_formal.formal_spec_present = true;
    assert_ne!(base.fingerprint(), changed_formal.fingerprint());
}

#[test]
fn fingerprint_avoids_concatenation_collisions() {
    let mut a = valid_episode();
    a.task = "ab";
    a.reasoning_summary = "c";

    let mut b = valid_episode();
    b.task = "a";
    b.reasoning_summary = "bc";

    assert_ne!(a.fingerprint(), b.fingerprint());
}
