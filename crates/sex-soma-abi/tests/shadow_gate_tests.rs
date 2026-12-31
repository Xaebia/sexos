// SPDX-License-Identifier: Apache-2.0 OR MIT
use core::hint::black_box;
use core::mem::size_of;
use sex_soma_abi::*;
use std::time::Instant;

#[test]
fn advisory_switch_tri_state_and_fail_closed_invalid_byte() {
    let sw = AdvisorySwitch::off();
    assert_eq!(sw.mode(), AdvisoryMode::Off);
    assert!(sw.is_off());
    assert!(!sw.should_evaluate());

    // OFF -> Shadow -> ON -> OFF
    assert_eq!(
        sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
        Ok(AdvisoryMode::Shadow)
    );
    assert!(sw.is_shadow());
    assert!(sw.should_evaluate());

    assert_eq!(
        sw.transition(AdvisoryMode::Shadow, AdvisoryMode::On),
        Ok(AdvisoryMode::On)
    );
    assert!(sw.is_on());
    assert!(sw.should_evaluate());

    // Wrong expected state fails without mutating.
    assert_eq!(
        sw.transition(AdvisoryMode::Off, AdvisoryMode::Shadow),
        Err(AdvisoryMode::On)
    );
    assert_eq!(sw.mode(), AdvisoryMode::On);

    // Instant kill reverts to Off.
    sw.kill();
    assert_eq!(sw.mode(), AdvisoryMode::Off);

    // Every byte outside {0, 1, 2} fails closed to Off.
    for raw in 3u8..=u8::MAX {
        sw.store_raw(raw);
        assert_eq!(sw.raw(), raw);
        assert_eq!(sw.mode(), AdvisoryMode::Off, "raw={raw} must fail closed");
        assert!(!sw.should_evaluate());
    }

    // Global static defaults to Off (fail-closed).
    assert_eq!(ADVISORY_SWITCH.mode(), AdvisoryMode::Off);
    assert_eq!(size_of::<AdvisorySwitch>(), 1);
}

#[test]
fn o2_promotion_gate_win_underpowered_violation_and_kill() {
    // 1. WIN passes
    let cfg = ShadowGateConfig::new(8, 10, 3);
    let mut o2 = O2ShadowGate::new(cfg, cfg);
    for _ in 0..7 {
        o2.record(10_000, 9_950, 100, 120, false);
        assert!(!o2.promote_ready(), "underpowered must refuse promote");
        assert_eq!(
            o2.frame_p99_ns.promote_check(),
            Err(PromoteBlock::Underpowered)
        );
    }
    o2.record(10_000, 9_950, 100, 120, false);
    assert!(o2.promote_ready());
    assert!(!o2.should_kill());
    assert_eq!(o2.frame_p99_ns.mean_regret(), Some(-50));
    assert_eq!(o2.tok_per_sec.mean_regret(), Some(-20));

    // 2. Violation blocks promote even with massive improvement
    let mut viol = O2ShadowGate::new(ShadowGateConfig::new(4, 1, 3), ShadowGateConfig::new(4, 1, 3));
    for i in 0..4 {
        viol.record(10_000, 8_000, 100, 200, i == 2);
    }
    assert!(!viol.promote_ready());
    assert_eq!(
        viol.frame_p99_ns.promote_check(),
        Err(PromoteBlock::SomaViolation)
    );
    assert_eq!(
        viol.tok_per_sec.promote_check(),
        Err(PromoteBlock::SomaViolation)
    );

    // 3. Consecutive regressions trip kill-switch and revert AdvisorySwitch to Off
    let sw = AdvisorySwitch::new(AdvisoryMode::On);
    let mut reg = O2ShadowGate::new(ShadowGateConfig::new(4, 1, 3), ShadowGateConfig::new(4, 1, 3));
    reg.record(10_000, 10_100, 100, 90, false);
    reg.record(10_000, 10_100, 100, 90, false);
    assert!(!reg.should_kill());
    assert!(!reg.enforce_switch(&sw));
    assert_eq!(sw.mode(), AdvisoryMode::On);

    // Third consecutive regression trips kill
    reg.record(10_000, 10_100, 100, 90, false);
    assert!(reg.should_kill());
    assert!(reg.enforce_switch(&sw));
    assert_eq!(sw.mode(), AdvisoryMode::Off);
    assert_eq!(
        reg.frame_p99_ns.promote_check(),
        Err(PromoteBlock::KilledByRegressions)
    );
}

#[test]
fn o3_promotion_gate_margin_and_reset_streak() {
    let cfg = ShadowGateConfig::new(6, 50, 2);
    let mut o3 = O3ShadowGate::new(cfg, ShadowGateConfig::new(6, 10, 2));

    // Exact boundary: mean regret == -50 is NOT strictly < -50 => refused!
    for _ in 0..6 {
        o3.record(8_000, 7_950, 6_000, 6_050, false);
    }
    assert!(!o3.promote_ready());
    assert_eq!(
        o3.battery_mw.promote_check(),
        Err(PromoteBlock::InsufficientMargin)
    );
    assert!(o3.idle_bp.promote_ready());

    // One better sample pushes battery mean regret strictly below -50
    o3.record(8_000, 7_940, 6_000, 6_050, false);
    assert!(o3.promote_ready());

    // Single regression resets after a clean win (does not kill)
    o3.record(8_000, 8_200, 6_000, 5_900, false);
    assert!(!o3.should_kill());
    o3.record(8_000, 7_500, 6_000, 6_500, false);
    assert!(!o3.should_kill());
    assert_eq!(o3.battery_mw.consecutive_regressions, 0);
    assert!(o3.promote_ready());
}

#[test]
fn o4_promotion_gate_vram_ctx_and_eval_pass() {
    let cfg = ShadowGateConfig::new(4, 1_024, 2);
    let ctx_cfg = ShadowGateConfig::new(4, 256, 2);
    let mut o4 = O4ShadowGate::new(cfg, ctx_cfg);

    for _ in 0..4 {
        o4.record(4_000_000, 5_000_000, 8_192, 16_384, true);
    }
    assert!(o4.promote_ready());
    assert!(!o4.should_kill());

    // A single eval failure permanently blocks promote
    o4.record(4_000_000, 5_000_000, 8_192, 16_384, false);
    assert_eq!(o4.eval_failures, 1);
    assert!(!o4.promote_ready());
    assert_eq!(
        o4.free_vram_bytes.promote_check(),
        Err(PromoteBlock::SomaViolation)
    );
}

#[test]
fn zero_margin_rejects_tie_and_i64_extremes_never_overflow() {
    let mut t = ShadowRegretTracker::new(ShadowGateConfig::new(2, 0, 4));
    t.record(100, 100, false);
    t.record(100, 100, false);
    assert!(!t.promote_ready(), "tie must not satisfy strictly negative regret");
    assert_eq!(t.promote_check(), Err(PromoteBlock::InsufficientMargin));

    // Extreme i64 values must not panic or wrap
    let mut ext = ShadowRegretTracker::new(ShadowGateConfig::new(2, 0, 4));
    ext.record(i64::MAX, i64::MIN, false);
    ext.record(i64::MAX, i64::MIN, false);
    assert!(ext.promote_ready());
    assert!(ext.regret_sum() < 0);

    // Higher-is-better extreme values must not overflow either
    let mut ext_hib = ShadowRegretTracker::new(ShadowGateConfig::new(2, 0, 4));
    ext_hib.record_higher_is_better(i64::MIN, i64::MAX, false);
    ext_hib.record_higher_is_better(i64::MIN, i64::MAX, false);
    assert!(ext_hib.promote_ready());
    assert!(ext_hib.regret_sum() < 0);
}

#[test]
fn copy_safe_repr_c_and_defaults() {
    let o2 = O2ShadowGate::with_defaults();
    let o2_copy = o2;
    assert_eq!(o2, o2_copy);

    let o3 = O3ShadowGate::with_defaults();
    let o3_copy = o3;
    assert_eq!(o3, o3_copy);

    let o4 = O4ShadowGate::with_defaults();
    let o4_copy = o4;
    assert_eq!(o4, o4_copy);
}

#[test]
fn release_bench_switch_and_tracker_under_50ns() {
    let sw = AdvisorySwitch::new(AdvisoryMode::Shadow);
    let mut tr = ShadowRegretTracker::new(ShadowGateConfig::new(1_000_000, 1, 10_000_000));

    // Warmup
    for i in 0..10_000i64 {
        let _ = black_box(sw.mode());
        tr.record(black_box(10_000 + i), black_box(9_900 + i), black_box(false));
    }

    const SAMPLES: usize = 2_000;
    const BATCH: usize = 1_000;
    let mut per_op_ns = Vec::with_capacity(SAMPLES);

    for s in 0..SAMPLES {
        let base = (s * BATCH) as i64;
        let t0 = Instant::now();
        for j in 0..BATCH {
            let mode = black_box(sw.mode());
            if mode == AdvisoryMode::Shadow {
                let x = base + j as i64;
                tr.record(black_box(10_000 + x), black_box(9_950 + x), black_box(false));
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        per_op_ns.push(elapsed_ns / BATCH as f64);
    }
    black_box(&tr);

    per_op_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = per_op_ns[SAMPLES / 2];
    let p99 = per_op_ns[(SAMPLES * 99) / 100];

    println!("BENCH shadow_gate: mode()+record() p50={p50:.2} ns/op | p99={p99:.2} ns/op");

    if !cfg!(debug_assertions) {
        assert!(
            p50 < 50.0,
            "expected AdvisorySwitch::mode() + ShadowRegretTracker::record() p50 < 50 ns, got {p50:.2} ns"
        );
    }
}
