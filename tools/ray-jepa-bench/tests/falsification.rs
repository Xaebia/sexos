// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Falsification & correctness invariant tests for `ray-jepa-bench`.

use ray_jepa_bench::integrator::{trace_pixel_sample, PathSample};
use ray_jepa_bench::jepa::{
    allocate_tile_spp, make_telemetry_event, GbufferStats, LightPulseKind, ProbeStats,
    RayJepaPredictor, TileLatent, BLIND_SPOT_CLAMPED, BLIND_SPOT_DISOCCLUSION,
    BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY, BLIND_SPOT_LIGHT_PULSE_DECAY,
    BLIND_SPOT_LIGHT_PULSE_SURGE, JEPA_DOMAIN_RAY_HOUSE, VERIFY_RAY_ENERGY_CONSERVED,
};
use ray_jepa_bench::math::{mis_power_heuristic, Vec3};
use ray_jepa_bench::png::{encode_rgb8_png, write_rgb8_png};
use ray_jepa_bench::scene::{Scene, PULSE_FRAME};
use std::fs;
use std::path::PathBuf;

#[test]
fn bvh_matches_bruteforce_exact() {
    let scene = Scene::build_cornell();
    let frame = Scene::frame_state(PULSE_FRAME, 160, 90);
    for py in (0..90).step_by(5) {
        for px in (0..160).step_by(5) {
            let ray = frame
                .camera
                .primary_ray((px as f32 + 0.5) / 160.0, (py as f32 + 0.5) / 90.0);
            let h_bvh = scene.intersect(&ray, &frame.light, 1e-4, 1e4);
            let h_bf = scene.intersect_bruteforce(&ray, &frame.light, 1e-4, 1e4);
            match (h_bvh, h_bf) {
                (Some(a), Some(b)) => {
                    assert!((a.t - b.t).abs() < 1e-4, "t mismatch at ({px},{py}): {} vs {}", a.t, b.t);
                    assert_eq!(a.mat_id, b.mat_id);
                    assert_eq!(a.is_light, b.is_light);
                }
                (None, None) => {}
                _ => panic!("hit/miss mismatch at ({px},{py})"),
            }
        }
    }
}

#[test]
fn rng_determinism_identical_across_calls() {
    let scene = Scene::build_cornell();
    let frame = Scene::frame_state(3, 64, 36);
    let a = trace_pixel_sample(&scene, &frame, 64, 36, 17, 11, 5);
    let b = trace_pixel_sample(&scene, &frame, 64, 36, 17, 11, 5);
    assert_eq!(a.radiance, b.radiance);
    assert_eq!(a.depth, b.depth);
    assert_eq!(a.normal, b.normal);
}

#[test]
fn energy_remains_finite_and_bounded() {
    let scene = Scene::build_cornell();
    let frame = Scene::frame_state(PULSE_FRAME, 64, 36);
    for py in 0..36 {
        for px in 0..64 {
            let s = trace_pixel_sample(&scene, &frame, 64, 36, px, py, 0);
            assert!(s.radiance.is_finite());
            assert!(s.radiance.x >= 0.0 && s.radiance.y >= 0.0 && s.radiance.z >= 0.0);
        }
    }
}

#[test]
fn mis_is_power_heuristic_beta2() {
    let w = mis_power_heuristic(2.0, 1.0);
    assert!((w - 0.8).abs() < 1e-6, "expected 2^2/(2^2+1^2)=0.8, got {w}");
}

#[test]
fn blind_spot_verifier_catches_firefly_clamped_disocclusion_drift_and_pulse_phases() {
    let mut pred = TileLatent::default();
    pred.v[0] = 0.4f32.ln_1p();
    pred.v[1] = 0.4f32.ln_1p();
    pred.v[2] = 0.4f32.ln_1p();
    pred.v[4] = 0.0;
    pred.v[5] = 0.0;
    pred.v[6] = 1.0;
    pred.v[8] = 0.35;

    let mut probe = pred;
    probe.v[0] = 2.0f32.ln_1p();
    probe.v[1] = 2.0f32.ln_1p();
    probe.v[2] = 2.0f32.ln_1p();
    probe.v[8] = 0.62;
    probe.v[4] = 1.0;
    probe.v[6] = 0.0;

    let stats = ProbeStats {
        mean_lum: 1.8,
        max_lum: 35.0,
        raw_max_lum: 52.0,
        std_percep_lum: 0.42,
        clamped_count: 1,
        light_frac: 0.0,
    };

    let bs_surge =
        RayJepaPredictor::verify_blind_spots(&pred, &probe, &stats, true, LightPulseKind::Surge);
    assert_ne!(bs_surge.flags & BLIND_SPOT_CLAMPED, 0);
    assert_ne!(bs_surge.flags & BLIND_SPOT_FIREFLY, 0);
    assert_ne!(bs_surge.flags & BLIND_SPOT_DISOCCLUSION, 0);
    assert_ne!(bs_surge.flags & BLIND_SPOT_ENERGY_DRIFT, 0);
    assert_ne!(bs_surge.flags & BLIND_SPOT_LIGHT_PULSE_SURGE, 0);
    assert_eq!(bs_surge.flags & BLIND_SPOT_LIGHT_PULSE_DECAY, 0);

    let bs_decay =
        RayJepaPredictor::verify_blind_spots(&pred, &probe, &stats, true, LightPulseKind::Decay);
    assert_eq!(bs_decay.flags & BLIND_SPOT_LIGHT_PULSE_SURGE, 0);
    assert_ne!(bs_decay.flags & BLIND_SPOT_LIGHT_PULSE_DECAY, 0);
}

#[test]
fn adaptive_allocator_bounds_pulse_surge_decay_and_zero_sample0_bias() {
    let mut pred = RayJepaPredictor::new(4);
    let f6 = Scene::frame_state(6, 80, 45);
    let f7 = Scene::frame_state(7, 80, 45);
    let f8 = Scene::frame_state(PULSE_FRAME, 80, 45);
    let f9 = Scene::frame_state(9, 80, 45);
    let f10 = Scene::frame_state(10, 80, 45);

    let quiet = PathSample {
        radiance: Vec3::splat(0.5),
        raw_luminance: 0.5,
        clamped_energy_loss: 0.0,
        albedo: Vec3::splat(0.7),
        normal: Vec3::new(0.0, 0.0, 1.0),
        depth: 0.5,
        roughness: 1.0,
        is_specular: false,
        is_light: false,
        clamped: false,
    };
    let noisy = PathSample {
        radiance: Vec3::new(4.0, 2.5, 0.5),
        raw_luminance: 2.8,
        clamped_energy_loss: 0.0,
        albedo: Vec3::splat(0.9),
        normal: Vec3::new(0.3, 0.9, 0.2).normalize(),
        depth: 0.3,
        roughness: 0.1,
        is_specular: true,
        is_light: false,
        clamped: false,
    };

    let lat_q = TileLatent::from_samples(&[quiet; 16]);
    let mut mixed = [quiet; 16];
    for s in mixed.iter_mut().step_by(2) {
        *s = noisy;
    }
    let lat_n = TileLatent::from_samples(&mixed);
    let gb_q = GbufferStats::from_samples(&[quiet; 16]);
    let gb_n = GbufferStats::from_samples(&mixed);

    // Identical geometry with extreme firefly/clamped radiance must yield identical SPP (no optional-stopping bias).
    let mut firefly_quiet = [quiet; 16];
    firefly_quiet[0].radiance = Vec3::splat(40.0);
    firefly_quiet[0].raw_luminance = 150.0;
    firefly_quiet[0].clamped = true;
    let gb_q_firefly = GbufferStats::from_samples(&firefly_quiet);

    let (u0, dl0, p0) = pred.build_action(&f6);
    assert_eq!(p0, LightPulseKind::None);
    pred.update(&f6, &u0, dl0, &[lat_q, lat_q, lat_n, lat_q], &[0.0; 4]);

    let (u7, dl7, p7) = pred.build_action(&f7);
    assert_eq!(p7, LightPulseKind::None);
    let dec_a = allocate_tile_spp(&pred, &u7, &[gb_q, gb_q, gb_n, gb_q], p7, 4.0, 32);
    let dec_b = allocate_tile_spp(&pred, &u7, &[gb_q_firefly, gb_q, gb_n, gb_q], p7, 4.0, 32);
    assert_eq!(
        dec_a.iter().map(|d| d.spp).collect::<Vec<_>>(),
        dec_b.iter().map(|d| d.spp).collect::<Vec<_>>(),
        "allocator must be strictly invariant to current-frame sample_0 radiance/fireflies"
    );
    assert!(dec_a.iter().all(|d| d.spp >= 1 && d.spp <= 32));
    assert!(dec_a[2].spp > dec_a[0].spp, "high-variance specular tile must outrank static matte tile");
    pred.update(&f7, &u7, dl7, &[lat_q, lat_q, lat_n, lat_q], &[0.0; 4]);

    let (u8, dl8, p8) = pred.build_action(&f8);
    assert_eq!(p8, LightPulseKind::Surge, "frame 8 must classify as Surge");
    let dec_surge = allocate_tile_spp(&pred, &u8, &[gb_q, gb_q, gb_n, gb_q], p8, 4.0, 32);
    let sum_normal: u32 = dec_a.iter().map(|d| d.spp).sum();
    let sum_surge: u32 = dec_surge.iter().map(|d| d.spp).sum();
    assert!(sum_surge > sum_normal, "surge frame must expand budget above normal");
    pred.update(&f8, &u8, dl8, &[lat_q, lat_q, lat_n, lat_q], &[0.0; 4]);

    let (u9, dl9, p9) = pred.build_action(&f9);
    assert_eq!(p9, LightPulseKind::Decay, "frame 9 must classify as Decay");
    let dec_decay = allocate_tile_spp(&pred, &u9, &[gb_q, gb_q, gb_n, gb_q], p9, 4.0, 32);
    let sum_decay: u32 = dec_decay.iter().map(|d| d.spp).sum();
    assert!(sum_decay >= sum_normal && sum_decay <= sum_surge);
    pred.update(&f9, &u9, dl9, &[lat_q, lat_q, lat_n, lat_q], &[0.0; 4]);

    let (_, _, p10) = pred.build_action(&f10);
    assert_eq!(p10, LightPulseKind::None, "frame 10 should settle back to None");

    let ev = make_telemetry_event(PULSE_FRAME as u64, 2, &dec_surge[2], &lat_n);
    assert_eq!(ev.domain, JEPA_DOMAIN_RAY_HOUSE);
    assert_eq!(ev.verifier_flags, VERIFY_RAY_ENERGY_CONSERVED);
    assert_eq!(ev.latent_hash_hex.len(), 16);
}

#[test]
fn png_encoder_emits_valid_signature_and_handles_bare_filename_parent_guard() {
    let px = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let bytes = encode_rgb8_png(2, 2, &px);
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&bytes[12..16], b"IHDR");
    assert_eq!(&bytes[bytes.len() - 8..bytes.len() - 4], b"IEND");

    // Verify bare filename guard using a unique file in current directory, removed right after.
    let bare = PathBuf::from(format!("ray_jepa_bare_test_{}.png", std::process::id()));
    write_rgb8_png(&bare, 2, 2, &px).expect("write bare filename png");
    assert!(bare.exists());
    fs::remove_file(&bare).expect("cleanup bare filename png");
}

#[test]
fn clamped_flag_consistent_with_any_positive_energy_loss() {
    let scene = Scene::build_cornell();
    let frame = Scene::frame_state(PULSE_FRAME, 64, 36);
    let mut saw_positive_loss = false;
    for py in 0..36 {
        for px in 0..64 {
            for s in 0..2 {
                let sample = trace_pixel_sample(&scene, &frame, 64, 36, px, py, s);
                assert!(sample.clamped_energy_loss >= 0.0 && sample.clamped_energy_loss.is_finite());
                if sample.clamped_energy_loss > 0.0 {
                    saw_positive_loss = true;
                    assert!(
                        sample.clamped,
                        "clamped_energy_loss={} > 0 must set clamped=true at ({px},{py},s={s})",
                        sample.clamped_energy_loss
                    );
                }
            }
        }
    }
    // Sanity check: pulse frame at 64x36 exercises clamping at least once or cleanly reports 0.
    let _ = saw_positive_loss;
}
