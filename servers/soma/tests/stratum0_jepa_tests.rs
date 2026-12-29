// SPDX-License-Identifier: GPL-3.0-only
//! Standalone falsification tests and `--release` micro-bench for `stratum0_jepa`.

use core::hint::black_box;
use std::time::Instant;

use soma::{
    tanh_approx, tanh_approx_and_deriv, JepaError, Stratum0Jepa, D_A, D_Z, JEPA_SNAPSHOT_BYTES,
    Q16_ONE, WEIGHT_BYTES,
};

/// Deterministic SplitMix64 helper used solely to synthesize independent teacher dynamics.
struct TestRng(u64);
impl TestRng {
    fn next_signed(&mut self, limit: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 40) as f32 * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * limit
    }
}

/// Independent 6-mode nonlinear OS/workload transition teacher `z_next = z + b + W_o * tanh(W_z*z + W_a*a)`.
struct NonlinearTeacher {
    w_z: [[f32; D_Z]; 6],
    w_a: [[f32; D_A]; 6],
    w_o: [[f32; 6]; D_Z],
    b_o: [f32; D_Z],
}

impl NonlinearTeacher {
    fn new(seed: u64, bias_scale: f32) -> Self {
        let mut rng = TestRng(seed);
        let mut w_z = [[0.0_f32; D_Z]; 6];
        let mut w_a = [[0.0_f32; D_A]; 6];
        let mut w_o = [[0.0_f32; 6]; D_Z];
        let mut b_o = [0.0_f32; D_Z];
        for j in 0..6 {
            for k in 0..D_Z {
                w_z[j][k] = rng.next_signed(0.35);
            }
            for m in 0..D_A {
                w_a[j][m] = rng.next_signed(0.6);
            }
        }
        for i in 0..D_Z {
            for j in 0..6 {
                w_o[i][j] = rng.next_signed(0.6);
            }
            b_o[i] = rng.next_signed(bias_scale);
        }
        Self { w_z, w_a, w_o, b_o }
    }

    fn step(&self, z: &[f32; D_Z], a: &[f32; D_A]) -> [f32; D_Z] {
        let mut h = [0.0_f32; 6];
        for j in 0..6 {
            let mut acc = 0.0_f32;
            for k in 0..D_Z {
                acc += self.w_z[j][k] * z[k];
            }
            for m in 0..D_A {
                acc += self.w_a[j][m] * a[m];
            }
            h[j] = tanh_approx(acc);
        }
        let mut out = [0.0_f32; D_Z];
        for i in 0..D_Z {
            let mut delta = self.b_o[i];
            for j in 0..6 {
                delta += self.w_o[i][j] * h[j];
            }
            out[i] = z[i] + delta;
        }
        out
    }
}

fn dynamics_regime_1(z: &[f32; D_Z], a: &[f32; D_A]) -> [f32; D_Z] {
    NonlinearTeacher::new(0xAAAA, 0.0).step(z, a)
}

fn dynamics_regime_2(z: &[f32; D_Z], a: &[f32; D_A]) -> [f32; D_Z] {
    NonlinearTeacher::new(0xBBBB, 0.35).step(z, a)
}

/// Deterministic smooth cyclic OS workload trace (`z_t`, `a_t`) with healthy per-dim variance.
fn sample_state_action(step: usize) -> ([f32; D_Z], [f32; D_A]) {
    let t = (step as f32) * 0.52;
    let mut z = [0.0_f32; D_Z];
    let mut a = [0.0_f32; D_A];
    for i in 0..D_Z {
        z[i] = 0.65 * (t + (i as f32) * 0.4).sin();
    }
    for m in 0..D_A {
        a[m] = 0.80 * (t * 1.5 + (m as f32) * 0.7).cos();
    }
    (z, a)
}

fn mean(xs: &[f32]) -> f32 {
    xs.iter().copied().sum::<f32>() / (xs.len() as f32)
}

#[test]
fn regime_shift_500_step_learning_curve() {
    let mut model = Stratum0Jepa::new();
    let lr = 0.025_f32;
    let r1 = NonlinearTeacher::new(0xAAAA, 0.0);
    let r2 = NonlinearTeacher::new(0xBBBB, 0.35);
    let mut surprises = Vec::with_capacity(500);
    let mut identity_errors = Vec::with_capacity(500);

    for step in 0..500 {
        let (z_t, a_t) = sample_state_action(step);
        let z_next = if step < 250 {
            r1.step(&z_t, &a_t)
        } else {
            r2.step(&z_t, &a_t)
        };
        let id_err = (0..D_Z)
            .map(|i| {
                let d = z_t[i] - z_next[i];
                d * d
            })
            .sum::<f32>()
            .sqrt();
        identity_errors.push(id_err);

        let receipt = model.predict_and_learn(&z_t, &a_t, &z_next, lr, None);
        assert!(receipt.accepted, "step {step} rejected unexpectedly");
        assert!(receipt.surprise.is_finite());
        assert_eq!(receipt.step, (step + 1) as u64);
        surprises.push(receipt.surprise);
    }

    let init_r1 = mean(&surprises[0..20]);
    let late_r1 = mean(&surprises[200..250]);
    let peak_r2 = mean(&surprises[250..260]);
    let late_r2 = mean(&surprises[450..500]);
    let id_late_r1 = mean(&identity_errors[200..250]);

    let r1_drop = init_r1 / late_r1;
    let shift_spike = peak_r2 / late_r1;
    let r2_drop = peak_r2 / late_r2;
    let vs_identity = id_late_r1 / late_r1;

    println!(
        "REGIME_SHIFT init_r1={init_r1:.4} late_r1={late_r1:.4} peak_r2={peak_r2:.4} late_r2={late_r2:.4} \
         r1_drop={r1_drop:.2}x shift_spike={shift_spike:.2}x r2_drop={r2_drop:.2}x \
         vs_identity={vs_identity:.2}x collapse_risk_q16={}",
        model.collapse_risk_q16()
    );

    assert!(
        r1_drop >= 5.0,
        "expected regime-1 drop >= 5.0x, got {r1_drop:.2}x (init={init_r1:.4}, late={late_r1:.4})"
    );
    assert!(
        shift_spike >= 3.0,
        "expected regime-shift spike >= 3.0x, got {shift_spike:.2}x (late_r1={late_r1:.4}, peak_r2={peak_r2:.4})"
    );
    assert!(
        r2_drop >= 4.0,
        "expected regime-2 recovery drop >= 4.0x, got {r2_drop:.2}x (peak={peak_r2:.4}, late={late_r2:.4})"
    );
    assert!(
        vs_identity >= 5.0,
        "expected predictor to beat identity baseline >= 5.0x, got {vs_identity:.2}x"
    );
    assert_eq!(
        model.collapse_risk_q16(),
        0,
        "healthy non-collapsed trace must report zero collapse risk"
    );
}

#[test]
fn nan_inf_injection_leaves_weights_and_stats_bit_identical() {
    let mut model = Stratum0Jepa::new();
    for step in 0..32 {
        let (z_t, a_t) = sample_state_action(step);
        let z_next = dynamics_regime_1(&z_t, &a_t);
        assert!(model.predict_and_learn(&z_t, &a_t, &z_next, 0.1, None).accepted);
    }

    let before = model.encode_bytes();
    let (ok_z, ok_a) = sample_state_action(33);
    let ok_next = dynamics_regime_1(&ok_z, &ok_a);

    let mut bad_z = ok_z;
    bad_z[4] = f32::NAN;
    assert!(!model.predict_and_learn(&bad_z, &ok_a, &ok_next, 0.1, None).accepted);

    let mut bad_a = ok_a;
    bad_a[7] = f32::INFINITY;
    assert!(!model.predict_and_learn(&ok_z, &bad_a, &ok_next, 0.1, None).accepted);

    let mut bad_next = ok_next;
    bad_next[0] = f32::NEG_INFINITY;
    assert!(!model.predict_and_learn(&ok_z, &ok_a, &bad_next, 0.1, None).accepted);

    let mut huge_z = ok_z;
    huge_z[2] = 1.0e30;
    assert!(!model.predict_and_learn(&huge_z, &ok_a, &ok_next, 0.1, None).accepted);

    assert!(!model.predict_and_learn(&ok_z, &ok_a, &ok_next, f32::NAN, None).accepted);
    assert!(!model.predict_and_learn(&ok_z, &ok_a, &ok_next, -0.05, None).accepted);
    assert!(!model.predict_and_learn(&ok_z, &ok_a, &ok_next, f32::INFINITY, None).accepted);

    let after = model.encode_bytes();
    assert_eq!(before, after, "rejected steps must leave snapshot bit-identical");
}

#[test]
fn snapshot_soma_j0_roundtrip_bit_exact_and_rejects_corruption() {
    let mut model = Stratum0Jepa::new_with_seed(0x1234_5678_9ABC_DEF0);
    for step in 0..48 {
        let (z_t, a_t) = sample_state_action(step);
        let z_next = dynamics_regime_1(&z_t, &a_t);
        model.predict_and_learn(&z_t, &a_t, &z_next, 0.12, None);
    }

    let snap = model.encode_bytes();
    assert_eq!(snap.len(), JEPA_SNAPSHOT_BYTES);
    assert_eq!(&snap[..7], b"SOMA-J0");

    let mut restored = Stratum0Jepa::decode_bytes(&snap).expect("valid snapshot decode");
    assert_eq!(restored.encode_bytes(), snap, "round-trip bytes must be bit-exact");
    assert_eq!(restored.steps(), model.steps());

    // Continued online learning from original and restored must remain bit-identical.
    for step in 48..64 {
        let (z_t, a_t) = sample_state_action(step);
        let z_next = dynamics_regime_1(&z_t, &a_t);
        let r1 = model.predict_and_learn(&z_t, &a_t, &z_next, 0.1, None);
        let r2 = restored.predict_and_learn(&z_t, &a_t, &z_next, 0.1, None);
        assert_eq!(r1.z_hat, r2.z_hat);
        assert_eq!(r1.surprise.to_bits(), r2.surprise.to_bits());
        assert_eq!(r1.surprise_q16, r2.surprise_q16);
    }

    // Corrupting a payload byte must fail checksum verification.
    let mut bad = snap;
    bad[JEPA_SNAPSHOT_BYTES / 2] ^= 0x01;
    assert!(matches!(
        Stratum0Jepa::decode_bytes(&bad),
        Err(JepaError::ChecksumMismatch { .. })
    ));

    // Truncated buffer must fail length validation.
    assert!(matches!(
        Stratum0Jepa::decode_bytes(&snap[..128]),
        Err(JepaError::InvalidLength { .. })
    ));
}

#[test]
fn protected_mask_freezes_selected_output_coordinates() {
    let mut model = Stratum0Jepa::new();
    let mut mask = [false; D_Z];
    mask[0] = true;
    mask[3] = true;
    mask[7] = true;
    mask[15] = true;

    let orig_w_out = *model.w_out();
    let orig_b_out = *model.b_out();

    for step in 0..100 {
        let (z_t, a_t) = sample_state_action(step);
        let z_next = dynamics_regime_2(&z_t, &a_t);
        let r = model.predict_and_learn(&z_t, &a_t, &z_next, 0.12, Some(&mask));
        assert!(r.accepted);
    }

    for i in 0..D_Z {
        if mask[i] {
            assert_eq!(model.w_out()[i], orig_w_out[i], "protected w_out[{i}] mutated");
            assert_eq!(model.b_out()[i], orig_b_out[i], "protected b_out[{i}] mutated");
        } else {
            assert_ne!(model.b_out()[i], orig_b_out[i], "unprotected b_out[{i}] did not update");
        }
    }
}

#[test]
fn sigreg_collapse_risk_detects_constant_state_collapse() {
    let mut model = Stratum0Jepa::new();
    let zero_z = [0.0_f32; D_Z];
    let zero_a = [0.0_f32; D_A];
    for _ in 0..64 {
        let r = model.predict_and_learn(&zero_z, &zero_a, &zero_z, 0.05, None);
        assert!(r.accepted);
    }
    assert_eq!(
        model.collapse_risk_q16(),
        Q16_ONE,
        "constant zero states must trigger maximum collapse risk"
    );
    for &v in model.dim_variance() {
        assert_eq!(v, 0.0);
    }
    for &v in model.predicted_variance() {
        assert!(v.is_finite() && v >= 0.0);
    }
    assert!(model.set_hyperparams(0.02, 4.0, 0.05).is_ok());
    assert_eq!(
        model.set_hyperparams(-1.0, 4.0, 0.05),
        Err(JepaError::InvalidFloat)
    );
}

#[test]
fn imagine_rollout_matches_iterated_predict_and_tanh_deriv_matches_fd() {
    let model = Stratum0Jepa::new();
    let (z0, _) = sample_state_action(5);
    let actions = [
        sample_state_action(6).1,
        sample_state_action(7).1,
        sample_state_action(8).1,
        sample_state_action(9).1,
    ];
    let imagined = model.imagine(&z0, &actions);
    let mut step_z = z0;
    for a in &actions {
        step_z = model.predict(&step_z, a);
    }
    assert_eq!(imagined, step_z);

    // Verify exact analytical derivative of rational tanh via central finite differences.
    let eps = 1.0e-3_f32;
    for k in -28..=28 {
        let x = (k as f32) * 0.1;
        let (y, dy) = tanh_approx_and_deriv(x);
        assert_eq!(y, tanh_approx(x));
        let fd = (tanh_approx(x + eps) - tanh_approx(x - eps)) / (2.0 * eps);
        assert!(
            (dy - fd).abs() < 2.0e-3,
            "x={x}: analytical={dy}, finite_diff={fd}"
        );
    }
}

#[test]
fn bench_m6a_stratum0_jepa_sub_5us() {
    assert_eq!(Stratum0Jepa::weight_bytes(), WEIGHT_BYTES);
    assert!(WEIGHT_BYTES < 16 * 1024, "weights must fit under 16 KiB");

    let mut model = Stratum0Jepa::new();
    let (z_t, a_t) = sample_state_action(11);
    let z_next = dynamics_regime_1(&z_t, &a_t);

    // Warmup.
    for i in 0..10_000 {
        let (z, a) = sample_state_action(i & 255);
        let zn = dynamics_regime_1(&z, &a);
        black_box(model.predict_and_learn(black_box(&z), black_box(&a), black_box(&zn), 0.05, None));
    }

    const RUNS: usize = 5;
    const ITERS: usize = 50_000;

    let mut predict_ns_runs = [0.0_f64; RUNS];
    let mut learn_ns_runs = [0.0_f64; RUNS];

    for r in 0..RUNS {
        let t0 = Instant::now();
        for _ in 0..ITERS {
            black_box(model.predict(black_box(&z_t), black_box(&a_t)));
        }
        predict_ns_runs[r] = t0.elapsed().as_nanos() as f64 / (ITERS as f64);

        let t1 = Instant::now();
        for _ in 0..ITERS {
            black_box(model.predict_and_learn(
                black_box(&z_t),
                black_box(&a_t),
                black_box(&z_next),
                0.01,
                None,
            ));
        }
        learn_ns_runs[r] = t1.elapsed().as_nanos() as f64 / (ITERS as f64);
    }

    predict_ns_runs.sort_by(|a, b| a.total_cmp(b));
    learn_ns_runs.sort_by(|a, b| a.total_cmp(b));
    let predict_ns = predict_ns_runs[RUNS / 2];
    let predict_and_learn_ns = learn_ns_runs[RUNS / 2];

    println!(
        "BENCH m6a_stratum0_jepa: predict_ns={predict_ns:.1} predict_and_learn_ns={predict_and_learn_ns:.1} weight_bytes={WEIGHT_BYTES}"
    );
    assert!(
        predict_and_learn_ns <= 5_000.0,
        "predict_and_learn_ns={predict_and_learn_ns:.1} exceeded 5,000 ns target"
    );
}
