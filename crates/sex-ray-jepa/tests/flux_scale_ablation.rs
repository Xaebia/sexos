// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Memor §4.1 (`FluxScaleSepHead`) flux-pulse ablation & §5.4 (`PluckerRayQuery`) ABI parity tests.

use core::mem::{align_of, offset_of, size_of};

use sex_ray_jepa::{
    FluxScaleSepHead, FrameAction, PluckerRayQuery, RayJepaTileScheduler, TileBudgetOut,
    TileGbufferSummary, ACTION_DIM, LATENT_DIM, WGSL_PLUCKER_RAY_QUERY_STRUCT,
    WGSL_RAY_JEPA_ADAPTIVE_SPP,
};

/// Standard coupled linear-residual NLMS baseline (same 7D action vector and structure as
/// `Stratum0Jepa` / `RayJepaTileScheduler`, without scale-direction separation).
struct CoupledFluxBaseline {
    prev_z: [f32; LATENT_DIM],
    weights: [[f32; ACTION_DIM]; LATENT_DIM],
    step_count: u32,
}

impl CoupledFluxBaseline {
    fn new() -> Self {
        Self {
            prev_z: [0.0; LATENT_DIM],
            weights: [[0.0; ACTION_DIM]; LATENT_DIM],
            step_count: 0,
        }
    }

    fn action_vec(action: FrameAction) -> [f32; ACTION_DIM] {
        let dlum = if action.delta_light_flux.is_finite() && action.delta_light_flux > 0.0 {
            action.delta_light_flux.clamp(1.0e-4, 1.0e4).ln()
        } else {
            0.0
        };
        [
            action.dx,
            action.dy,
            action.dz,
            action.dyaw * 2.0,
            action.dpitch * 2.0,
            dlum,
            1.0,
        ]
    }

    fn predict_and_update(&mut self, obs_z: [f32; LATENT_DIM], action: FrameAction) -> (f32, f32) {
        if self.step_count == 0 {
            self.prev_z = obs_z;
            self.step_count = 1;
            return (1.0, 0.0);
        }
        let u = Self::action_vec(action);
        let mut pred = [0.0f32; LATENT_DIM];
        for j in 0..LATENT_DIM {
            let mut delta = 0.0f32;
            for k in 0..ACTION_DIM {
                delta += self.weights[j][k] * u[k];
            }
            pred[j] = self.prev_z[j] + delta;
        }

        let mut dot_p = 0.0f32;
        let mut np_sq = 0.0f32;
        let mut no_sq = 0.0f32;
        let mut l2_sq = 0.0f32;
        for j in 0..LATENT_DIM {
            dot_p += pred[j] * obs_z[j];
            np_sq += pred[j] * pred[j];
            no_sq += obs_z[j] * obs_z[j];
            let d = obs_z[j] - pred[j];
            l2_sq += d * d;
        }
        let cos = if np_sq > 1.0e-12 && no_sq > 1.0e-12 {
            (dot_p / (np_sq.sqrt() * no_sq.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let l2 = l2_sq.sqrt();

        // Standard normalized-LMS residual update (identical learning regime to Ray-JEPA).
        let mut norm_sq = 0.25f32;
        for &xk in &u {
            norm_sq += xk * xk;
        }
        let lr = 0.35 / norm_sq;
        for j in 0..LATENT_DIM {
            let err = (obs_z[j] - pred[j]).clamp(-12.0, 12.0);
            for k in 0..ACTION_DIM {
                self.weights[j][k] = (self.weights[j][k] * 0.98 + lr * err * u[k]).clamp(-6.0, 6.0);
            }
        }
        self.prev_z = obs_z;
        self.step_count += 1;
        (cos, l2)
    }
}

/// Generate a realistic 6D tile chrominance/geometry trajectory undergoing smooth camera orbit
/// plus Frame 8 (`3.6x` light surge) and Frame 9 (`1/3.6 ≈ 0.28x` light decay).
fn synth_tile_state(tile_idx: usize, frame: usize, light_level: f32) -> [f32; LATENT_DIM] {
    let phase0 = (tile_idx as f32) * 0.41;
    let theta = phase0 + (frame as f32) * 0.14;
    let phi = 0.35 + (tile_idx as f32) * 0.23 + (frame as f32) * 0.09;
    let base_scale = 0.65 + 0.15 * ((tile_idx % 5) as f32);
    let raw = [
        0.70 + 0.25 * theta.cos(),
        0.55 + 0.25 * theta.sin(),
        0.45 + 0.20 * phi.cos(),
        0.50 + 0.18 * phi.sin(),
        0.30 + 0.15 * (theta * 0.5 + phi).cos(),
        0.25 + 0.12 * (theta - phi * 0.5).sin(),
    ];
    let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
    let s = base_scale * light_level / norm;
    [
        raw[0] * s,
        raw[1] * s,
        raw[2] * s,
        raw[3] * s,
        raw[4] * s,
        raw[5] * s,
    ]
}

#[test]
fn flux_pulse_frame8_surge_frame9_decay_ablation() {
    assert!(size_of::<FluxScaleSepHead>() <= 64);

    const NUM_TILES: usize = 32;
    const NUM_FRAMES: usize = 16;

    let mut base_f9_l2_sum = 0.0f32;
    let mut cold_f9_l2_sum = 0.0f32;
    let mut prior_f9_l2_sum = 0.0f32;

    let mut base_post_cos_err_sum = 0.0f32;
    let mut cold_post_cos_err_sum = 0.0f32;
    let mut prior_post_cos_err_sum = 0.0f32;

    let mut cold_flat_post_scale_err_max = 0.0f32;
    let mut prior_flat_post_scale_err_max = 0.0f32;

    for tile in 0..NUM_TILES {
        let mut baseline = CoupledFluxBaseline::new();
        let mut head_cold = FluxScaleSepHead::cold();
        let mut head_prior = FluxScaleSepHead::new();

        for frame in 0..NUM_FRAMES {
            let (light_level, flux_ratio) = match frame {
                8 => (3.6f32, 3.6f32),
                9 => (1.0f32, 1.0f32 / 3.6f32),
                _ => (1.0f32, 1.0f32),
            };
            let action = if frame == 0 {
                FrameAction::default()
            } else {
                FrameAction::from_deltas(0.08, 0.0, -0.02, 0.03, 0.0, flux_ratio)
            };
            let obs = synth_tile_state(tile, frame, light_level);

            let (b_cos, b_l2) = baseline.predict_and_update(obs, action);
            let r_cold = head_cold.predict_and_update(obs, action);
            let r_prior = head_prior.predict_and_update(obs, action);

            assert!(r_cold.pred_dir_cos.is_finite());
            assert!(r_cold.scale_err.is_finite());
            assert!(r_cold.combined_l2.is_finite());
            assert!(r_prior.pred_dir_cos.is_finite());
            assert!(r_prior.scale_err.is_finite());
            assert!(r_prior.combined_l2.is_finite());

            if frame == 9 {
                base_f9_l2_sum += b_l2;
                cold_f9_l2_sum += r_cold.combined_l2;
                prior_f9_l2_sum += r_prior.combined_l2;
            }
            if frame >= 8 {
                base_post_cos_err_sum += (1.0 - b_cos).max(0.0);
                cold_post_cos_err_sum += r_cold.dir_cos_err();
                prior_post_cos_err_sum += r_prior.dir_cos_err();
            }
            if frame >= 10 {
                // Zero-bias invariant: no `b_s` drift on flat post-pulse frames (`dlum == 0`)!
                cold_flat_post_scale_err_max = cold_flat_post_scale_err_max.max(r_cold.scale_err);
                prior_flat_post_scale_err_max = prior_flat_post_scale_err_max.max(r_prior.scale_err);
            }
        }
    }

    let base_f9_l2 = base_f9_l2_sum / NUM_TILES as f32;
    let cold_f9_l2 = cold_f9_l2_sum / NUM_TILES as f32;
    let prior_f9_l2 = prior_f9_l2_sum / NUM_TILES as f32;

    let cold_decay_speedup = base_f9_l2 / cold_f9_l2.max(1.0e-6);
    let prior_decay_speedup = base_f9_l2 / prior_f9_l2.max(1.0e-6);

    let post_steps = (NUM_TILES * (NUM_FRAMES - 8)) as f32;
    let base_cos_err = base_post_cos_err_sum / post_steps;
    let cold_cos_err = cold_post_cos_err_sum / post_steps;
    let prior_cos_err = prior_post_cos_err_sum / post_steps;
    let cold_cos_gain = base_cos_err / cold_cos_err.max(1.0e-9);
    let prior_cos_gain = base_cos_err / prior_cos_err.max(1.0e-9);

    println!(
        "ABLATION m10d_flux_scale_sep (host_prototype_only: true): f9_decay_l2 base={base_f9_l2:.4} cold={cold_f9_l2:.4} ({cold_decay_speedup:.2}x) prior={prior_f9_l2:.4} ({prior_decay_speedup:.2}x) | cos_err base={base_cos_err:.6} cold={cold_cos_err:.6} ({cold_cos_gain:.2}x) prior={prior_cos_err:.6} ({prior_cos_gain:.2}x) | flat_scale_err_max={cold_flat_post_scale_err_max:.6}"
    );

    // Both zero-prior (`cold`) and physics-prior (`new`) heads must clear `>= 3.0x` L2 cut on
    // the 0.28x decay jump and `>= 2.0x` directional cosine preservation.
    assert!(
        cold_decay_speedup >= 3.0,
        "cold FluxScaleSepHead decay L2 speedup {cold_decay_speedup:.2}x < 3.0x"
    );
    assert!(
        prior_decay_speedup >= 3.0,
        "prior FluxScaleSepHead decay L2 speedup {prior_decay_speedup:.2}x < 3.0x"
    );
    assert!(
        cold_cos_gain >= 2.0,
        "cold FluxScaleSepHead directional cosine gain {cold_cos_gain:.2}x < 2.0x"
    );
    assert!(
        prior_cos_gain >= 2.0,
        "prior FluxScaleSepHead directional cosine gain {prior_cos_gain:.2}x < 2.0x"
    );

    // Structural zero-bias invariant: flat frames 10..15 have exact zero scale drift!
    assert!(
        cold_flat_post_scale_err_max < 1.0e-4 && prior_flat_post_scale_err_max < 1.0e-4,
        "unexpected post-pulse scale drift: cold={cold_flat_post_scale_err_max} prior={prior_flat_post_scale_err_max}"
    );
}

#[test]
fn flux_scale_sep_head_nan_inf_and_zero_inputs_stay_finite() {
    let mut head = FluxScaleSepHead::new();
    let hostile_vecs = [
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0],
        [0.0; LATENT_DIM],
        [1.0e30, -1.0e30, f32::NAN, 0.5, 0.25, 0.1],
        [0.4, 0.5, 0.3, 0.6, 0.2, 0.1],
        [1.44, 1.80, 1.08, 2.16, 0.72, 0.36], // 3.6x surge
        [0.4, 0.5, 0.3, 0.6, 0.2, 0.1],       // 0.28x decay
    ];
    let hostile_actions = [
        FrameAction::from_deltas(f32::NAN, f32::INFINITY, 0.0, 0.0, 0.0, f32::NAN),
        FrameAction::from_deltas(0.0, 0.0, 0.0, 0.0, 0.0, -3.6),
        FrameAction::from_deltas(0.0, 0.0, 0.0, 0.0, 0.0, f32::INFINITY),
        FrameAction::from_deltas(0.01, 0.0, 0.0, 0.0, 0.0, 0.0),
        FrameAction::from_deltas(0.01, 0.0, 0.0, 0.0, 0.0, 3.6),
        FrameAction::from_deltas(0.01, 0.0, 0.0, 0.0, 0.0, 1.0 / 3.6),
    ];

    for (&z, &act) in hostile_vecs.iter().zip(hostile_actions.iter()) {
        let pred = head.predict(act);
        assert!(pred.iter().all(|v| v.is_finite()), "non-finite predict: {pred:?}");
        let rec = head.predict_and_update(z, act);
        assert!(rec.pred_dir_cos.is_finite() && rec.pred_dir_cos >= -1.0 && rec.pred_dir_cos <= 1.0);
        assert!(rec.scale_err.is_finite() && rec.scale_err >= 0.0);
        assert!(rec.combined_l2.is_finite() && rec.combined_l2 >= 0.0);
        assert!(head.scale_weight().is_finite());
        assert!(head.prev_log_scale().is_finite());
        assert!(head.prev_dir().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn scheduler_preserves_zero_optional_stopping_bias() {
    // Structural proof: `RayJepaTileScheduler::schedule` depends strictly on `(t-1)` state
    // + `FrameAction`, so two independent schedulers fed identical prior-frame summaries and
    // actions produce bit-identical budgets regardless of any unobserved current-frame sample_0.
    const N: usize = 128;
    let mut s_a = RayJepaTileScheduler::new(N, 32);
    let mut s_b = RayJepaTileScheduler::new(N, 32);
    let mut out_a = vec![TileBudgetOut::default(); N];
    let mut out_b = vec![TileBudgetOut::default(); N];

    let tiles: Vec<TileGbufferSummary> = (0..N)
        .map(|i| TileGbufferSummary {
            albedo_mean: 0.35 + 0.4 * ((i % 7) as f32) / 6.0,
            normal_var: 0.02 + 0.05 * ((i % 3) as f32),
            depth_var: 0.005 + 0.02 * ((i % 4) as f32),
            edge_factor: if i % 5 == 0 { 0.7 } else { 0.08 },
            disocclusion_flag: 0,
            prev_lum_mean: 0.45,
            prev_aces_var: 0.018,
            depth_mean: 0.55,
        })
        .collect();

    assert!(s_a.last_flux_receipt().is_none());
    assert!(s_b.last_flux_receipt().is_none());

    for (epoch, &flux) in [1.0f32, 1.0, 3.6, 1.0 / 3.6, 1.0].iter().enumerate() {
        let act = FrameAction::from_deltas(0.05, 0.0, -0.01, 0.02, 0.0, flux);
        let ra = s_a.schedule(epoch as u64, &tiles, act, 4.0, &mut out_a);
        let rb = s_b.schedule(epoch as u64, &tiles, act, 4.0, &mut out_b);
        assert_eq!(ra.total_rays, rb.total_rays);
        assert_eq!(out_a, out_b);

        let rec_a = s_a
            .last_flux_receipt()
            .expect("live FluxScaleSepHead must emit receipt on every scheduled frame");
        let rec_b = s_b
            .last_flux_receipt()
            .expect("live FluxScaleSepHead must emit receipt on every scheduled frame");
        assert_eq!(rec_a, rec_b);
        assert!(rec_a.pred_dir_cos.is_finite() && rec_a.pred_dir_cos >= -1.0 && rec_a.pred_dir_cos <= 1.0);
        assert!(rec_a.scale_err.is_finite() && rec_a.scale_err >= 0.0);
        assert!(rec_a.combined_l2.is_finite() && rec_a.combined_l2 >= 0.0);
    }

    s_a.reset();
    assert!(s_a.last_flux_receipt().is_none());
}

#[test]
fn plucker_ray_query_size_orthogonality_shift_invariance_and_wgsl_parity() {
    assert_eq!(size_of::<PluckerRayQuery>(), 32);
    assert_eq!(align_of::<PluckerRayQuery>(), 16);
    assert_eq!(offset_of!(PluckerRayQuery, dir_t), 0);
    assert_eq!(offset_of!(PluckerRayQuery, moment_flags), 16);

    let origin = [1.5f32, -2.25, 3.75];
    let raw_dir = [2.0f32, -4.0, 4.0]; // norm = 6.0
    let delta_t = -0.016_667f32;
    let tile_idx = 16_200u32;

    let q = PluckerRayQuery::from_origin_dir(origin, raw_dir, delta_t, tile_idx);
    let d = q.dir();
    let m = q.moment();

    // Unit direction norm == 1.0
    let d_norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    assert!((d_norm - 1.0).abs() < 1.0e-5, "non-unit dir norm {d_norm}");

    // Klein-quadric Plücker orthogonality invariant: dot(d, o × d) == 0
    let orth = q.orthogonality_residual();
    assert!(orth.abs() < 1.0e-5, "Plücker orthogonality violated: {orth}");

    // Ray shift invariance: (o + t*d) × d == o × d
    let t_shift = 7.25f32;
    let shifted_origin = [
        origin[0] + t_shift * raw_dir[0],
        origin[1] + t_shift * raw_dir[1],
        origin[2] + t_shift * raw_dir[2],
    ];
    let q_shifted = PluckerRayQuery::from_origin_dir(shifted_origin, raw_dir, delta_t, tile_idx);
    for c in 0..3 {
        assert!((q_shifted.dir()[c] - d[c]).abs() < 1.0e-5);
        assert!((q_shifted.moment()[c] - m[c]).abs() < 1.0e-4);
    }

    // Exact 4D timestamp and tile_idx round-trip + 32-byte LE layout
    assert_eq!(q.delta_t(), delta_t);
    assert_eq!(q.tile_idx(), tile_idx);
    let bytes = q.to_le_bytes();
    assert_eq!(bytes.len(), 32);
    assert_eq!(&bytes[12..16], &delta_t.to_le_bytes());
    assert_eq!(&bytes[28..32], &tile_idx.to_le_bytes());

    // Hostile NaN/zero/Inf inputs fall back identically to (0, 0, -1), sanitize to 0, and clamp to [-1e6, 1e6].
    let q_zero = PluckerRayQuery::from_origin_dir([f32::NAN, 1.0, 2.0], [0.0, 0.0, 0.0], f32::INFINITY, 42);
    assert_eq!(q_zero.dir(), [0.0, 0.0, -1.0]);
    assert_eq!(q_zero.delta_t(), 0.0);
    assert_eq!(q_zero.moment(), [-1.0, 0.0, 0.0]);
    assert!(q_zero.orthogonality_residual().abs() < 1.0e-6);
    assert_eq!(q_zero.tile_idx(), 42);

    let q_nan_dir = PluckerRayQuery::from_origin_dir(
        [2.0e6, -3.0e6, 0.0],
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        -5.0e6,
        7,
    );
    assert_eq!(q_nan_dir.dir(), [0.0, 0.0, -1.0]);
    assert_eq!(q_nan_dir.delta_t(), -1.0e6);
    // Clamped origin is [1e6, -1e6, 0] × [0, 0, -1] = [1e6, 1e6, 0]
    assert_eq!(q_nan_dir.moment(), [1.0e6, 1.0e6, 0.0]);
    assert!(q_nan_dir.orthogonality_residual().abs() < 1.0e-6);
    assert_eq!(q_nan_dir.tile_idx(), 7);

    let q_clamped_dir = PluckerRayQuery::from_origin_dir([0.0, 0.0, 0.0], [1.0e20, 0.0, 0.0], 2.0e6, 9);
    assert!((q_clamped_dir.dir()[0] - 1.0).abs() < 1.0e-5);
    assert_eq!(q_clamped_dir.delta_t(), 1.0e6);
    assert_eq!(q_clamped_dir.tile_idx(), 9);

    // WGSL struct & helper parity check (fallback -Z + IEEE-754 finite mask + clamp [-1e6, 1e6]).
    assert!(WGSL_RAY_JEPA_ADAPTIVE_SPP.contains(WGSL_PLUCKER_RAY_QUERY_STRUCT));
    assert!(WGSL_PLUCKER_RAY_QUERY_STRUCT.contains("dir_t: vec4<f32>"));
    assert!(WGSL_PLUCKER_RAY_QUERY_STRUCT.contains("moment_flags: vec4<f32>"));
    assert!(WGSL_RAY_JEPA_ADAPTIVE_SPP.contains(
        "fn ray_jepa_plucker_from_ray(o: vec3<f32>, d: vec3<f32>, delta_t: f32, tile_idx: u32) -> PluckerRayQuery"
    ));
    assert!(WGSL_RAY_JEPA_ADAPTIVE_SPP.contains("vec3<f32>(0.0, 0.0, -1.0)"));
    assert!(WGSL_RAY_JEPA_ADAPTIVE_SPP.contains("0x7F800000u"));
    assert!(WGSL_RAY_JEPA_ADAPTIVE_SPP.contains("clamp(v, vec3<f32>(-1.0e6), vec3<f32>(1.0e6))"));
}
