// SPDX-License-Identifier: GPL-3.0-only
//! Gate 2 `WB-M3b` falsification tests & `--release` micro-bench for
//! `soma::retro_ring::RetroactiveLoopRing` and `SomaDaemon::consolidate_with_loop_closure`.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::mem::size_of;
use std::time::Instant;

use soma::retro_ring::{RetroactiveLoopRing, RETRO_DIM, RETRO_RING_CAP};
use soma::sleep_consolidation::LoopClosureObservation;
use soma::{
    BaseModelSlot, ClusterNode, CompartmentPolicy, HostProfile, NightlyThermalPolicy,
    ProofCertificate, SleepEpisode, SomaDaemon, SomaDaemonConfig, D_A, D_Z,
};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self, amp: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * amp
    }
}

fn rmse_vec(est: &[[f32; RETRO_DIM]], truth: &[[f32; RETRO_DIM]], range: core::ops::Range<usize>) -> f64 {
    let mut sq = 0.0_f64;
    let mut n = 0usize;
    for t in range {
        for d in 0..RETRO_DIM {
            let e = est[t][d] as f64 - truth[t][d] as f64;
            sq += e * e;
            n += 1;
        }
    }
    (sq / n as f64).sqrt()
}

#[test]
fn retro_ring_footprint_and_basic_window_semantics() {
    let sz = size_of::<RetroactiveLoopRing>();
    println!("size_of::<RetroactiveLoopRing>() = {sz} bytes (cap={RETRO_RING_CAP}, dim={RETRO_DIM})");
    assert!(sz <= 12_288, "ring exceeded 12 KiB budget: {sz}");

    let mut ring = RetroactiveLoopRing::new();
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.capacity(), RETRO_RING_CAP);
    assert!(ring.latest().is_none());
    assert!(ring.get(0).is_none());

    // Push past capacity to verify rolling overwrite of oldest slots.
    for ep in 0..(RETRO_RING_CAP + 20) as u64 {
        let mut z = [0.0_f32; RETRO_DIM];
        z[0] = ep as f32;
        ring.push(ep, z, 0.1, ep + 1000).expect("valid push");
    }
    assert_eq!(ring.len(), RETRO_RING_CAP);
    assert!(ring.get(0).is_none());
    assert_eq!(ring.get(20).unwrap().z_est[0], 20.0);
    assert_eq!(ring.latest().unwrap().epoch, (RETRO_RING_CAP + 19) as u64);

    let epochs: Vec<u64> = ring.iter_window().map(|e| e.epoch).collect();
    assert_eq!(epochs.len(), RETRO_RING_CAP);
    assert_eq!(epochs[0], 20);
    assert_eq!(epochs[epochs.len() - 1], (RETRO_RING_CAP + 19) as u64);
    assert_eq!(ring.find_anchor_epoch(1020), Some(20));
    assert_eq!(ring.find_anchor_epoch(0), None);
}

#[test]
fn wb_m3b_three_hallway_featureless_drift_500_steps_3_loops() {
    // 500 steps total: 3 featureless-hallway loops (120 steps each: 40 textured + 80 white hallway)
    // followed by a fourth return-to-anchor leg to cover all 500 steps cleanly.
    const TOTAL_STEPS: usize = 500;
    const LOOP_PERIOD: usize = 120;

    let mut rng = SplitMix64::new(0xBEEF_CAFE_2026_03B0);

    // Deterministic ground-truth trajectory returning to the room anchor at t = 120, 240, 360, 480.
    let mut truth = vec![[0.0_f32; RETRO_DIM]; TOTAL_STEPS];
    for t in 0..TOTAL_STEPS {
        let phase = (t % LOOP_PERIOD) as f32 * (core::f32::consts::TAU / LOOP_PERIOD as f32);
        for d in 0..RETRO_DIM {
            let freq = 1.0 + (d % 3) as f32;
            truth[t][d] = (phase * freq).sin() * 2.5 + ((phase * 0.5) + d as f32 * 0.3).cos() * 1.2;
        }
        // Pin exact anchor states at loop multiples so all 3 loops close on the shared anchor.
        if t % LOOP_PERIOD == 0 {
            truth[t] = truth[0];
        }
    }
    let anchor_truth = truth[0];

    // Uncorrected forward odometry baseline: mild drift in textured zone [0..40),
    // heavy drift in featureless white hallway [40..120), compounding unboundedly across 500 steps.
    let mut uncorr = vec![[0.0_f32; RETRO_DIM]; TOTAL_STEPS];
    let mut step_var = vec![0.0_f32; TOTAL_STEPS];
    let mut cum_drift = [0.0_f32; RETRO_DIM];
    uncorr[0] = truth[0];
    step_var[0] = 0.05;
    for t in 1..TOTAL_STEPS {
        let in_hallway = (t % LOOP_PERIOD) >= 40;
        let drift_mag = if in_hallway { 0.45_f32 } else { 0.02_f32 };
        step_var[t] = if in_hallway { 1.0_f32 } else { 0.02_f32 };
        for d in 0..RETRO_DIM {
            // Systematic bias + small random walk along featureless hallway.
            let sign = if d % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            cum_drift[d] += sign * drift_mag + rng.next_signed(if in_hallway { 0.03 } else { 0.005 });
            uncorr[t][d] = truth[t][d] + cum_drift[d];
        }
    }

    // Online rolling RetroactiveLoopRing closing at t = 120, 240, 360 (the 3 loops) and t = 480.
    let mut ring = RetroactiveLoopRing::new();
    let mut corrected = vec![[0.0_f32; RETRO_DIM]; TOTAL_STEPS];
    let mut running_offset = [0.0_f32; RETRO_DIM];
    let mut prev_est = truth[0];

    // Track per-loop anchor epoch so each hallway closes strictly onto the previous anchor.
    let mut anchor_epoch = 0u64;
    ring.push(0, truth[0], step_var[0], 0xA11C_0001).unwrap();
    corrected[0] = truth[0];

    for t in 1..TOTAL_STEPS {
        let raw_delta_d: [f32; RETRO_DIM] = core::array::from_fn(|d| {
            (uncorr[t][d] - uncorr[t - 1][d]) - (truth[t][d] - truth[t - 1][d])
        });
        for d in 0..RETRO_DIM {
            prev_est[d] = truth[t][d] + running_offset[d] + raw_delta_d[d];
            running_offset[d] += raw_delta_d[d];
        }
        ring.push(t as u64, prev_est, step_var[t], 0).unwrap();
        corrected[t] = prev_est;

        // Close each completed 120-step featureless hallway loop onto the shared anchor
        // with realistic non-zero observation noise.
        if t == 120 || t == 240 || t == 360 || t == 480 {
            let obs_z: [f32; RETRO_DIM] =
                core::array::from_fn(|d| anchor_truth[d] + rng.next_signed(0.08));
            let report = ring.close_loop(anchor_epoch, &obs_z, 0.05).expect("loop closure");
            assert_eq!(report.span_len, LOOP_PERIOD + 1);
            assert!(report.post_closure_l2 < report.pre_closure_l2);
            assert_eq!(report.corrected_entries, LOOP_PERIOD);

            for e in ring.iter_window() {
                if (e.epoch as usize) >= anchor_epoch as usize && (e.epoch as usize) <= t {
                    corrected[e.epoch as usize] = e.z_est;
                }
            }
            prev_est = ring.latest().unwrap().z_est;
            for d in 0..RETRO_DIM {
                running_offset[d] = prev_est[d] - truth[t][d];
            }
            anchor_epoch = t as u64;
        }
    }

    let rmse_120_before = rmse_vec(&uncorr, &truth, 0..120);
    let rmse_120_after = rmse_vec(&corrected, &truth, 0..120);
    let ratio_120 = rmse_120_before / rmse_120_after;

    let rmse_hall_before = rmse_vec(&uncorr, &truth, 40..120);
    let rmse_hall_after = rmse_vec(&corrected, &truth, 40..120);
    let ratio_hall = rmse_hall_before / rmse_hall_after;

    let rmse_500_before = rmse_vec(&uncorr, &truth, 0..TOTAL_STEPS);
    let rmse_500_after = rmse_vec(&corrected, &truth, 0..TOTAL_STEPS);
    let ratio_500 = rmse_500_before / rmse_500_after;

    println!(
        "WB-M3b 3-hallway benchmark (500 steps, loops @120/240/360/480):\n\
         \t[0..120]  RMSE: {rmse_120_before:.4} -> {rmse_120_after:.4} ({ratio_120:.2}x)\n\
         \t[40..120] RMSE: {rmse_hall_before:.4} -> {rmse_hall_after:.4} ({ratio_hall:.2}x)\n\
         \t[0..500]  RMSE: {rmse_500_before:.4} -> {rmse_500_after:.4} ({ratio_500:.2}x)"
    );

    assert!(
        ratio_120 >= 20.0,
        "expected >=20x RMSE reduction on [0..120], got {ratio_120:.2}x"
    );
    assert!(
        ratio_hall >= 20.0,
        "expected >=20x RMSE reduction on hallway [40..120], got {ratio_hall:.2}x"
    );
    assert!(
        ratio_500 >= 20.0,
        "expected >=20x RMSE reduction on full [0..500], got {ratio_500:.2}x"
    );
}

#[test]
fn retro_ring_close_loop_120_micro_bench() {
    let mut template = RetroactiveLoopRing::new();
    for t in 0..121u64 {
        let mut z = [0.0_f32; RETRO_DIM];
        for d in 0..RETRO_DIM {
            z[d] = (t as f32) * 0.05 * (d as f32 + 1.0);
        }
        let v = if t < 40 { 0.05 } else { 1.0 };
        template.push(t, z, v, if t == 0 { 0xCAFE } else { 0 }).unwrap();
    }
    let anchor_obs = [0.0_f32; RETRO_DIM];

    // Warmup passes.
    for _ in 0..200 {
        let mut r = template.clone();
        black_box(r.close_loop(black_box(0), black_box(&anchor_obs), black_box(0.05)).unwrap());
    }

    // 9 sorted runs measuring batched `[0..120]` loop-closure bursts (1,000 closures/run)
    // to eliminate OS timer quantization noise while keeping cache state realistic.
    const ITERS_PER_RUN: usize = 1_000;
    let mut samples_ns = [0.0_f64; 9];
    for sample in &mut samples_ns {
        let mut rings = vec![template.clone(); ITERS_PER_RUN];
        let t0 = Instant::now();
        for r in &mut rings {
            black_box(
                r.close_loop(black_box(0), black_box(&anchor_obs), black_box(0.05))
                    .unwrap(),
            );
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        *sample = elapsed_ns / (ITERS_PER_RUN as f64);
    }
    samples_ns.sort_by(|a, b| a.total_cmp(b));
    let min_ns = samples_ns[0];
    let med_ns = samples_ns[4];
    let max_ns = samples_ns[8];
    println!(
        "retro_ring close_loop [0..120] (9 runs x {ITERS_PER_RUN}): min={min_ns:.1} ns / med={med_ns:.1} ns / max={max_ns:.1} ns"
    );

    if cfg!(not(debug_assertions)) {
        assert!(
            min_ns < 2_000.0,
            "expected release min_ns < 2000 ns, got {min_ns:.1} ns"
        );
        assert!(
            med_ns < 5_000.0,
            "expected release median_ns < 5000 ns, got {med_ns:.1} ns"
        );
    }
}

#[test]
fn retro_ring_rejects_hostile_inputs_without_panic_or_corruption() {
    let mut ring = RetroactiveLoopRing::new();
    let valid_z = [1.0_f32; RETRO_DIM];

    // Empty ring rejection.
    assert!(ring.close_loop(0, &valid_z, 0.1).is_err());

    // Invalid variances on push.
    for bad_v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, -1.5] {
        assert!(ring.push(0, valid_z, bad_v, 0).is_err());
    }
    assert!(ring.is_empty());

    // Non-finite coordinates on push.
    for bad_x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_z = valid_z;
        bad_z[7] = bad_x;
        assert!(ring.push(0, bad_z, 0.1, 0).is_err());
    }
    assert!(ring.is_empty());

    // Seed valid state and snapshot it.
    ring.push(10, [1.0; RETRO_DIM], 0.5, 0xAA).unwrap();
    ring.push(11, [2.0; RETRO_DIM], 0.5, 0).unwrap();
    let snapshot = ring.clone();

    // Invalid closure variance and non-finite observed anchor.
    for bad_v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, -0.2] {
        assert!(ring.close_loop(10, &valid_z, bad_v).is_err());
        assert_eq!(ring, snapshot);
    }
    for bad_x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_obs = valid_z;
        bad_obs[15] = bad_x;
        assert!(ring.close_loop(10, &bad_obs, 0.1).is_err());
        assert_eq!(ring, snapshot);
    }

    // Overflowing residual diff must reject atomically.
    let huge_obs = [f32::MAX; RETRO_DIM];
    let mut ring2 = RetroactiveLoopRing::new();
    ring2.push(0, [-f32::MAX; RETRO_DIM], 0.5, 0).unwrap();
    let snap2 = ring2.clone();
    assert!(ring2.close_loop(0, &huge_obs, 0.1).is_err());
    assert_eq!(ring2, snap2);

    // Evicted anchor falls back to oldest slot in window and explicitly reports `anchor_evicted`.
    let mut ring3 = RetroactiveLoopRing::new();
    for ep in 100..228u64 {
        ring3.push(ep, [ep as f32; RETRO_DIM], 1.0, 0).unwrap();
    }
    let rep = ring3.close_loop(5, &[100.0; RETRO_DIM], 0.01).expect("fallback to oldest");
    assert!(rep.anchor_evicted);
    assert_eq!(rep.span_len, RETRO_RING_CAP);
    assert_eq!(rep.corrected_entries, RETRO_RING_CAP - 1);
    assert!(rep.post_closure_l2 < rep.pre_closure_l2);

    // Single-entry self-update works cleanly and does not flag eviction.
    let mut single = RetroactiveLoopRing::new();
    single.push(42, [10.0; RETRO_DIM], 1.0, 0).unwrap();
    let srep = single.close_loop(42, &[0.0; RETRO_DIM], 1.0).unwrap();
    assert!(!srep.anchor_evicted);
    assert_eq!(srep.span_len, 1);
    assert_eq!(srep.corrected_entries, 1);
    assert!((single.get(42).unwrap().z_est[0] - 5.0).abs() < 1.0e-5);
}

fn assert_ring_bit_exact(actual: &RetroactiveLoopRing, expected: &RetroactiveLoopRing) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter_window().zip(expected.iter_window()) {
        assert_eq!(a.epoch, b.epoch);
        assert_eq!(a.anchor_hash, b.anchor_hash);
        assert_eq!(a.variance.to_bits(), b.variance.to_bits());
        for d in 0..RETRO_DIM {
            assert_eq!(a.z_est[d].to_bits(), b.z_est[d].to_bits());
        }
    }
}

#[test]
fn g33_anchor_eviction_signaled_and_missing_or_future_anchor_rejected_atomically() {
    let mut ring = RetroactiveLoopRing::new();
    for ep in 100..228u64 {
        ring.push(ep, [ep as f32; RETRO_DIM], 1.0, 0).unwrap();
    }
    let snap = ring.clone();

    // Future anchor strictly newer than latest MUST return Err(NotFound) without mutating the ring.
    assert!(ring.close_loop(999, &[100.0; RETRO_DIM], 0.05).is_err());
    assert_ring_bit_exact(&ring, &snap);

    // Non-existent gap epoch inside [oldest..=newest] MUST return Err(NotFound) without mutating.
    let mut gapped = RetroactiveLoopRing::new();
    gapped.push(10, [1.0; RETRO_DIM], 1.0, 0).unwrap();
    gapped.push(20, [2.0; RETRO_DIM], 1.0, 0).unwrap();
    let gapped_snap = gapped.clone();
    assert!(gapped.close_loop(15, &[1.0; RETRO_DIM], 0.05).is_err());
    assert_ring_bit_exact(&gapped, &gapped_snap);

    // Exact in-window anchor sets anchor_evicted == false.
    let in_win = ring
        .close_loop(200, &[200.0; RETRO_DIM], 0.05)
        .expect("in-window anchor");
    assert!(!in_win.anchor_evicted);
    assert_eq!(in_win.span_len, 28);

    // Strictly evicted anchor (< oldest epoch 100) falls back to oldest and flags anchor_evicted == true.
    let evicted = ring
        .close_loop(42, &[100.0; RETRO_DIM], 0.05)
        .expect("evicted anchor fallback");
    assert!(evicted.anchor_evicted);
    assert_eq!(evicted.span_len, RETRO_RING_CAP);
}

#[test]
fn g33_extreme_finite_state_overflow_aborts_close_loop_atomically() {
    // Construct a span where:
    // - residual delta = [1.0e38, 0, ...] has finite L2 norm (1.0e38),
    // - slot 1 (z = [1.0, ...]) would update cleanly to a finite value,
    // - slot 2 (z = [3.0e38, ...]) overflows to +Inf under `z + alpha * delta`.
    // `close_loop` MUST reject BEFORE writing slot 1, leaving the entire ring bit-for-bit identical!
    let mut ring = RetroactiveLoopRing::new();
    let mut z_extreme = [0.0_f32; RETRO_DIM];
    z_extreme[0] = 3.0e38;
    let mut obs_huge = [0.0_f32; RETRO_DIM];
    obs_huge[0] = 1.0e38;

    ring.push(0, [0.0; RETRO_DIM], 1.0, 0xAA).unwrap();
    ring.push(1, [1.0; RETRO_DIM], 1.0, 0).unwrap();
    ring.push(2, z_extreme, 1.0, 0).unwrap();
    ring.push(3, [0.0; RETRO_DIM], 1.0, 0).unwrap();
    let snap = ring.clone();

    assert!(ring.close_loop(0, &obs_huge, 0.01).is_err());
    assert_ring_bit_exact(&ring, &snap);

    // Also verify negative-direction overflow (-3.0e38 + alpha * -1.0e38 -> -Inf) aborts atomically.
    let mut neg_ring = RetroactiveLoopRing::new();
    let mut z_neg = [0.0_f32; RETRO_DIM];
    z_neg[0] = -3.0e38;
    let mut obs_neg = [0.0_f32; RETRO_DIM];
    obs_neg[0] = -1.0e38;
    neg_ring.push(0, [0.0; RETRO_DIM], 1.0, 0).unwrap();
    neg_ring.push(1, [-1.0; RETRO_DIM], 1.0, 0).unwrap();
    neg_ring.push(2, z_neg, 1.0, 0).unwrap();
    neg_ring.push(3, [0.0; RETRO_DIM], 1.0, 0).unwrap();
    let neg_snap = neg_ring.clone();

    assert!(neg_ring.close_loop(0, &obs_neg, 0.01).is_err());
    assert_ring_bit_exact(&neg_ring, &neg_snap);

    // And full-vector 1e38 residual (L2 norm = 4e38 > f32::MAX) rejects atomically.
    let mut all_ring = RetroactiveLoopRing::new();
    all_ring.push(0, [0.0; RETRO_DIM], 1.0, 0).unwrap();
    all_ring.push(1, [1.0e38; RETRO_DIM], 1.0, 0).unwrap();
    let all_snap = all_ring.clone();
    assert!(all_ring.close_loop(0, &[2.0e38; RETRO_DIM], 0.01).is_err());
    assert_ring_bit_exact(&all_ring, &all_snap);
}

#[test]
fn g11_rejects_duplicate_and_non_monotonic_epochs_atomically() {
    let mut ring = RetroactiveLoopRing::new();
    ring.push(10, [1.0; RETRO_DIM], 0.5, 0xA1).unwrap();
    ring.push(20, [2.0; RETRO_DIM], 0.5, 0xA2).unwrap();
    let snap = ring.clone();

    // Duplicate epoch must be rejected without mutating the ring.
    assert!(ring.push(20, [9.0; RETRO_DIM], 0.5, 0xBAD).is_err());
    assert_ring_bit_exact(&ring, &snap);

    // Decreasing (non-monotonic) epoch must be rejected without mutating the ring.
    assert!(ring.push(15, [9.0; RETRO_DIM], 0.5, 0xBAD).is_err());
    assert!(ring.push(10, [9.0; RETRO_DIM], 0.5, 0xBAD).is_err());
    assert!(ring.push(0, [9.0; RETRO_DIM], 0.5, 0xBAD).is_err());
    assert_ring_bit_exact(&ring, &snap);

    // Strictly greater epoch still succeeds, and `get()` + `close_loop()` agree unambiguously.
    ring.push(25, [3.0; RETRO_DIM], 0.5, 0xA3).unwrap();
    assert_eq!(ring.get(20).unwrap().z_est[0], 2.0);
    let rep = ring.close_loop(20, &[2.0; RETRO_DIM], 0.1).expect("close on unique epoch 20");
    assert!(!rep.anchor_evicted);
    assert_eq!(rep.span_len, 2);

    // After clear(), a fresh epoch sequence starting from 0 is accepted cleanly.
    ring.clear();
    assert!(ring.is_empty());
    assert!(ring.push(0, [0.5; RETRO_DIM], 0.5, 0).is_ok());
}

fn boot_test_daemon() -> SomaDaemon {
    let cfg = SomaDaemonConfig {
        local_node: ClusterNode::AmdTufA14,
        session_id: 7,
        cluster_secret: vec![0x5A; 32],
        cap_id: 0x0003_0001,
        compartment_policy: CompartmentPolicy::default(),
        nightly_policy: NightlyThermalPolicy::default(),
    };
    let base = BaseModelSlot::seal_ro(
        "qwen2.5-coder-32b-q4k",
        "Q4_K",
        32,
        0x2000_0000,
        1,
        HostProfile::AmdTufA14Unified32G,
        vec![0x11; 4096],
    )
    .expect("seal base model");
    SomaDaemon::boot(cfg, base, 1_765_432_000_000).expect("boot daemon")
}

#[test]
fn g33_consolidate_rejects_unverified_closure_and_rolls_back_ring_atomically_on_mid_batch_error() {
    let mut daemon = boot_test_daemon();
    let jepa_before = daemon.jepa().encode_bytes();

    // Pre-populate ring with an existing anchor so we verify non-empty ring rollback is bit-exact.
    let mut ring = RetroactiveLoopRing::new();
    ring.push(0, [0.5; D_Z], 0.25, 0x1234).unwrap();
    ring.push(1, [0.75; D_Z], 0.25, 0).unwrap();
    let ring_before = ring.clone();

    let make_ep = |i: usize, verified: bool, z_next_val: f32| SleepEpisode {
        cue: format!("g33_cue_{i}"),
        winning_action: format!("g33_act_{i}"),
        rejected_trap: None,
        z_t: [0.1 * i as f32; D_Z],
        a_t: [0.05; D_A],
        z_next: [z_next_val; D_Z],
        verified,
    };

    // 1. Mixed batch: closure targeting verified==false episode MUST return Err (never silent skip)
    //    and leave both ring and daemon bit-for-bit untouched.
    let mixed = vec![
        make_ep(0, true, 0.2),
        make_ep(1, false, 99.0),
        make_ep(2, true, 0.4),
    ];
    let unverified_closure = [LoopClosureObservation {
        at_episode: 1,
        anchor_epoch: 0,
        observed_z: [0.5; D_Z],
        obs_variance: 0.05,
    }];
    assert!(daemon
        .consolidate_with_loop_closure(1, &mixed, 0.05, 1.0, &mut ring, &unverified_closure)
        .is_err());
    assert_ring_bit_exact(&ring, &ring_before);
    assert_eq!(daemon.jepa().encode_bytes(), jepa_before);

    // 2. Out-of-bounds at_episode MUST return Err and leave ring untouched.
    let oob_closure = [LoopClosureObservation {
        at_episode: mixed.len(),
        anchor_epoch: 0,
        observed_z: [0.5; D_Z],
        obs_variance: 0.05,
    }];
    assert!(daemon
        .consolidate_with_loop_closure(1, &mixed, 0.05, 1.0, &mut ring, &oob_closure)
        .is_err());
    assert_ring_bit_exact(&ring, &ring_before);
    assert_eq!(daemon.jepa().encode_bytes(), jepa_before);

    // 3. Mid-batch failure (closure #1 succeeds, closure #2 fails on non-existent future anchor):
    //    staged_ring must NOT leak any pushed episodes or closure #1 into caller's ring.
    let verified_batch = vec![
        make_ep(0, true, 0.2),
        make_ep(1, true, 0.3),
        make_ep(2, true, 0.4),
        make_ep(3, true, 0.5),
    ];
    let mid_batch_fail_anchor = [
        LoopClosureObservation {
            at_episode: 1,
            anchor_epoch: 0,
            observed_z: [0.5; D_Z],
            obs_variance: 0.05,
        },
        LoopClosureObservation {
            at_episode: 3,
            anchor_epoch: 9999, // future/missing anchor -> fails mid-batch
            observed_z: [0.5; D_Z],
            obs_variance: 0.05,
        },
    ];
    assert!(daemon
        .consolidate_with_loop_closure(
            2,
            &verified_batch,
            0.05,
            1.0,
            &mut ring,
            &mid_batch_fail_anchor,
        )
        .is_err());
    assert_ring_bit_exact(&ring, &ring_before);
    assert_eq!(daemon.jepa().encode_bytes(), jepa_before);

    // 4. Mid-batch overflow failure (closure #1 succeeds, closure #2 overflows an extreme 3e38 entry):
    //    caller's ring and daemon must remain bit-for-bit identical.
    let mut extreme_z = [0.0_f32; D_Z];
    extreme_z[0] = 3.0e38;
    let mut huge_obs = [0.0_f32; D_Z];
    huge_obs[0] = 1.0e38;
    let overflow_batch = vec![
        make_ep(0, true, 0.2),
        make_ep(1, true, 0.3),
        SleepEpisode {
            cue: String::from("g33_extreme"),
            winning_action: String::from("g33_act"),
            rejected_trap: None,
            z_t: [0.3; D_Z],
            a_t: [0.05; D_A],
            z_next: extreme_z,
            verified: true,
        },
        make_ep(3, true, 0.0),
    ];
    let mid_batch_fail_overflow = [
        LoopClosureObservation {
            at_episode: 1,
            anchor_epoch: 0,
            observed_z: [0.5; D_Z],
            obs_variance: 0.05,
        },
        LoopClosureObservation {
            at_episode: 3,
            anchor_epoch: 0,
            observed_z: huge_obs,
            obs_variance: 0.01,
        },
    ];
    assert!(daemon
        .consolidate_with_loop_closure(
            3,
            &overflow_batch,
            0.05,
            1.0,
            &mut ring,
            &mid_batch_fail_overflow,
        )
        .is_err());
    assert_ring_bit_exact(&ring, &ring_before);
    assert_eq!(daemon.jepa().encode_bytes(), jepa_before);
}

#[test]
fn sleep_consolidate_with_loop_closure_lowers_replay_surprise_and_seals_cert() {
    let mut daemon_baseline = boot_test_daemon();
    let mut daemon_closed = boot_test_daemon();

    // Build a smooth 64-step true trajectory that returns to anchor `truth[0]` at step 64,
    // corrupted by linear featureless hallway drift.
    const N: usize = 64;
    let mut truth = vec![[0.0_f32; D_Z]; N + 1];
    let mut actions = vec![[0.0_f32; D_A]; N];
    for t in 0..=N {
        let phase = (t as f32) * (core::f32::consts::TAU / N as f32);
        for d in 0..D_Z {
            truth[t][d] = 0.25 * (phase + d as f32 * 0.2).sin();
        }
    }
    truth[N] = truth[0];
    for t in 0..N {
        for m in 0..D_A {
            actions[t][m] = (truth[t + 1][m] - truth[t][m]) * 2.0;
        }
    }

    // Drift grows across the hallway so raw episode transitions are heavily biased.
    let mut episodes = Vec::with_capacity(N);
    let drift_per_step = 0.12_f32;
    let drift_at = |step: usize| -> [f32; D_Z] {
        core::array::from_fn(|d| {
            let s = if d % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            s * drift_per_step * (step as f32)
        })
    };
    for t in 0..N {
        let d0 = drift_at(t);
        let d1 = drift_at(t + 1);
        let z_t = core::array::from_fn(|d| truth[t][d] + d0[d]);
        let z_next = core::array::from_fn(|d| truth[t + 1][d] + d1[d]);
        episodes.push(SleepEpisode {
            cue: format!("hall_cue_{t:02}"),
            winning_action: format!("hall_act_{t:02}"),
            rejected_trap: Some(format!("hall_trap_{t:02}")),
            z_t,
            a_t: actions[t],
            z_next,
            verified: true,
        });
    }

    // Also confirm hostile loop-closure observations are rejected without mutating daemon state.
    let mut ring = RetroactiveLoopRing::new();
    let jepa_snap = daemon_closed.jepa().encode_bytes();
    let bad_obs = [LoopClosureObservation {
        at_episode: N - 1,
        anchor_epoch: 0,
        observed_z: truth[0],
        obs_variance: 0.0,
    }];
    assert!(daemon_closed
        .consolidate_with_loop_closure(1, &episodes, 0.05, 1.0, &mut ring, &bad_obs)
        .is_err());
    assert_eq!(daemon_closed.jepa().encode_bytes(), jepa_snap);
    assert!(ring.is_empty());

    // Baseline consolidation without loop closure.
    let raw_report = daemon_baseline.run_sleep_consolidation(1, &episodes, 0.05);
    assert!(raw_report.cert_sealed);

    // Loop-closed consolidation on identical starting daemon.
    let closures = [LoopClosureObservation {
        at_episode: N - 1,
        anchor_epoch: 0,
        observed_z: truth[0],
        obs_variance: 0.01,
    }];
    let lc_report = daemon_closed
        .consolidate_with_loop_closure(1, &episodes, 0.05, 1.0, &mut ring, &closures)
        .expect("consolidate with loop closure");

    assert_eq!(lc_report.closures_applied, 1);
    let cl = lc_report.last_closure.expect("closure metrics");
    assert_eq!(cl.span_len, N + 1);
    assert!(cl.post_closure_l2 < cl.pre_closure_l2 * 0.01);
    assert!(lc_report.consolidation.cert_sealed);
    assert_eq!(lc_report.consolidation.episodes_folded, N);

    // Verify replay surprise dropped sharply compared to raw drifted episodes.
    println!(
        "sleep loop closure surprise: raw_before={:.4}, closed_before={:.4}, closed_after={:.4}, baseline_after={:.4}",
        lc_report.raw_before_mean_surprise,
        lc_report.consolidation.before_mean_surprise,
        lc_report.consolidation.after_mean_surprise,
        raw_report.after_mean_surprise
    );
    assert!(
        lc_report.consolidation.before_mean_surprise < lc_report.raw_before_mean_surprise * 0.25,
        "expected loop closure to drop pre-replay surprise >4x"
    );
    assert!(
        lc_report.consolidation.after_mean_surprise < lc_report.consolidation.before_mean_surprise
    );
    assert!(lc_report.consolidation.after_mean_surprise < raw_report.after_mean_surprise);

    // Verify sealed ProofCertificate integrity.
    let cert = daemon_closed.cert_chain().latest().expect("sealed cert");
    assert!(cert.verify_seal());
    let wire = cert.encode_bytes();
    assert_eq!(ProofCertificate::decode_bytes(&wire).unwrap(), *cert);
    daemon_closed.cert_chain().verify_all().expect("chain verify");

    // Verify unverified episodes never enter the ring or daemon.
    let mut ring2 = RetroactiveLoopRing::new();
    let unv_batch = [SleepEpisode {
        cue: String::from("evil"),
        winning_action: String::from("bad"),
        rejected_trap: None,
        z_t: truth[0],
        a_t: actions[0],
        z_next: [42.0; D_Z],
        verified: false,
    }];
    let unv_rep = daemon_closed
        .consolidate_with_loop_closure(2, &unv_batch, 0.05, 1.0, &mut ring2, &[])
        .unwrap();
    assert_eq!(unv_rep.consolidation.episodes_folded, 0);
    assert_eq!(unv_rep.closures_applied, 0);
    assert!(ring2.is_empty());
}
