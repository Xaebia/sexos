// SPDX-License-Identifier: Apache-2.0 OR MIT
//! 4K (`3840x2160`, `16x16` tiles = `240 x 135 = 32,400` tiles) verification & `< 500 us`
//! physics-floor release benchmark.

use std::hint::black_box;
use std::time::Instant;

use sex_ray_jepa::{
    effective_avg_spp, target_ray_budget, FrameAction, JepaDomain, LightPulseKind,
    RayJepaTileScheduler, TileBudgetOut, TileGbufferSummary, BLIND_SPOT_DISOCCLUSION,
    BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY, BLIND_SPOT_LIGHT_PULSE_DECAY,
    BLIND_SPOT_LIGHT_PULSE_SURGE, GBUF_FLAG_DISOCCLUDED, GBUF_FLAG_FLAT_EMITTER,
    GBUF_FLAG_PREV_CLAMPED, GBUF_FLAG_SPECULAR, VERIFY_RAY_ENERGY_CONSERVED,
};

const TILES_X_4K: usize = 240; // 3840 / 16
const TILES_Y_4K: usize = 135; // 2160 / 16
const NUM_TILES_4K: usize = TILES_X_4K * TILES_Y_4K; // 32,400
const MAX_SPP: u32 = 32;
const BASE_AVG_SPP: f32 = 4.0;
const FIREFLY_TILE_IDX: usize = 16_200;

fn build_4k_frame_tiles(
    frame: usize,
    prev_lums: &[f32],
    prev_vars: &[f32],
) -> Vec<TileGbufferSummary> {
    let cam_shift = frame as f32 * 0.08;
    let mut tiles = Vec::with_capacity(NUM_TILES_4K);
    for ty in 0..TILES_Y_4K {
        for tx in 0..TILES_X_4K {
            let idx = ty * TILES_X_4K + tx;
            let u = (tx as f32 + 0.5) / TILES_X_4K as f32;
            let v = (ty as f32 + 0.5) / TILES_Y_4K as f32;

            let box_cx = 0.35 + cam_shift * 0.25;
            let in_box = (u - box_cx).abs() < 0.10 && (v - 0.52).abs() < 0.20;
            let on_edge = ((u - box_cx).abs() - 0.10).abs() < 0.015 && (v - 0.52).abs() < 0.22;
            let is_emitter = v < 0.06 && (u - 0.5).abs() < 0.08;
            let is_specular = !in_box && (u - 0.72).abs() < 0.09 && (v - 0.58).abs() < 0.14;
            let disoccluded = frame > 0 && on_edge && (tx % 2 == 0);

            let mut flag = 0u32;
            if disoccluded {
                flag |= GBUF_FLAG_DISOCCLUDED;
            }
            if is_specular {
                flag |= GBUF_FLAG_SPECULAR;
            }
            if is_emitter {
                flag |= GBUF_FLAG_FLAT_EMITTER;
            }
            if frame == 5 && idx == FIREFLY_TILE_IDX {
                flag |= GBUF_FLAG_PREV_CLAMPED;
            }

            let albedo = if is_emitter {
                1.0
            } else if in_box {
                0.72
            } else if u < 0.25 {
                0.55
            } else {
                0.38
            };
            let depth = if is_emitter {
                0.28
            } else if in_box {
                0.35
            } else if is_specular {
                0.48
            } else {
                0.82 - 0.15 * v
            };
            let edge = if on_edge {
                0.85
            } else if is_specular {
                0.35
            } else {
                0.04
            };
            let normal_var = if on_edge {
                0.28
            } else if is_specular {
                0.14
            } else {
                0.01
            };
            let depth_var = if on_edge { 0.09 } else { 0.004 };

            tiles.push(TileGbufferSummary {
                albedo_mean: albedo,
                normal_var,
                depth_var,
                edge_factor: edge,
                disocclusion_flag: flag,
                prev_lum_mean: prev_lums[idx],
                prev_aces_var: prev_vars[idx],
                depth_mean: depth,
            });
        }
    }
    tiles
}

fn simulate_prev_radiance_history_4k(
    frame: usize,
    tiles: &[TileGbufferSummary],
) -> (Vec<f32>, Vec<f32>) {
    let light_gain = match frame {
        8 => 3.6,
        _ => 1.0,
    };
    let mut lums = Vec::with_capacity(NUM_TILES_4K);
    let mut vars = Vec::with_capacity(NUM_TILES_4K);
    for (idx, t) in tiles.iter().enumerate() {
        let base_lum = if t.is_flat_emitter() {
            16.0 * light_gain
        } else {
            (0.25 + 0.5 * t.albedo_mean) * light_gain
        };
        let mut var = if t.is_flat_emitter() {
            0.0001
        } else if t.is_specular() {
            0.045
        } else if t.edge_factor > 0.5 {
            0.060
        } else {
            0.008
        };
        if frame == 4 && idx == FIREFLY_TILE_IDX {
            var = 0.25;
        }
        lums.push(base_lum);
        vars.push(var);
    }
    (lums, vars)
}

#[test]
fn sequence_4k_32400_tiles_pulse_conservation_and_500us_physics_floor() {
    assert_eq!(NUM_TILES_4K, 32_400);
    let mut scheduler = RayJepaTileScheduler::new(NUM_TILES_4K, MAX_SPP);
    let mut budgets = vec![TileBudgetOut::default(); NUM_TILES_4K];
    let mut events = Vec::new();
    let mut prev_lums = vec![0.35f32; NUM_TILES_4K];
    let mut prev_vars = vec![0.01f32; NUM_TILES_4K];

    let mut frame_sequences = Vec::with_capacity(12);
    for frame in 0..12 {
        let tiles = build_4k_frame_tiles(frame, &prev_lums, &prev_vars);
        let flux = match frame {
            8 => 3.6,
            9 => 1.0 / 3.6,
            _ => 1.0,
        };
        let action = if frame == 0 {
            FrameAction::default()
        } else {
            FrameAction::from_deltas(0.08, 0.0, -0.02, 0.03, 0.0, flux)
        };
        let report = scheduler.schedule_with_events(
            frame as u64,
            &tiles,
            action,
            BASE_AVG_SPP,
            &mut budgets,
            16,
            &mut events,
        );

        let sum_spp: u64 = budgets.iter().map(|b| b.spp as u64).sum();
        let want_rays =
            target_ray_budget(NUM_TILES_4K, BASE_AVG_SPP, MAX_SPP, action.pulse_kind());
        assert_eq!(sum_spp, report.total_rays, "4K frame {frame}: sum mismatch");
        assert_eq!(
            report.total_rays, want_rays,
            "4K frame {frame}: exact budget violated"
        );
        assert_eq!(report.target_rays, want_rays);
        assert!(budgets.iter().all(|b| b.spp >= 1 && b.spp <= MAX_SPP));
        assert!(report.mean_surprise.is_finite() && report.max_surprise.is_finite());

        assert_eq!(events.len(), 16);
        for ev in &events {
            assert_eq!(ev.epoch, frame as u64);
            assert_eq!(ev.domain, JepaDomain::RayHouse as u16);
            assert_eq!(ev.verifier_flags, VERIFY_RAY_ENERGY_CONSERVED);
            assert!(ev.requires_verifier());
            assert!((ev.tile_or_id as usize) < NUM_TILES_4K);
        }

        match frame {
            5 => {
                assert!(report.firefly_count >= 1);
                assert!(report.clamped_count >= 1);
                assert!((budgets[FIREFLY_TILE_IDX].blind_spot_mask & BLIND_SPOT_FIREFLY) != 0);
                assert!(report.disoccluded_count > 0);
                assert!(budgets
                    .iter()
                    .any(|b| (b.blind_spot_mask & BLIND_SPOT_DISOCCLUSION) != 0));
            }
            7 => {
                assert_eq!(report.pulse_kind, LightPulseKind::None);
                assert_eq!(report.effective_avg_spp, BASE_AVG_SPP);
                let emitter_idx = 1 * TILES_X_4K + (TILES_X_4K / 2);
                assert!(tiles[emitter_idx].is_flat_emitter());
                assert_eq!(budgets[emitter_idx].spp, 1);
            }
            8 => {
                assert_eq!(report.pulse_kind, LightPulseKind::Surge);
                assert!((report.effective_avg_spp - 7.5).abs() < 1e-4);
                assert_eq!(report.surge_count, NUM_TILES_4K as u32);
                assert_eq!(report.decay_count, 0);
                assert!(budgets
                    .iter()
                    .all(|b| (b.blind_spot_mask & BLIND_SPOT_LIGHT_PULSE_SURGE) != 0));
            }
            9 => {
                assert_eq!(report.pulse_kind, LightPulseKind::Decay);
                assert!(
                    (report.effective_avg_spp
                        - effective_avg_spp(BASE_AVG_SPP, MAX_SPP, LightPulseKind::Decay))
                    .abs()
                        < 1e-4
                );
                assert_eq!(report.decay_count, NUM_TILES_4K as u32);
                assert_eq!(report.surge_count, 0);
                assert!(report.energy_drift_count > 0);
                assert!(budgets
                    .iter()
                    .all(|b| (b.blind_spot_mask & BLIND_SPOT_LIGHT_PULSE_DECAY) != 0));
                assert!(budgets
                    .iter()
                    .all(|b| (b.blind_spot_mask & BLIND_SPOT_ENERGY_DRIFT) != 0));
            }
            10 => {
                assert_eq!(report.pulse_kind, LightPulseKind::None);
                assert_eq!(report.effective_avg_spp, BASE_AVG_SPP);
            }
            _ => {}
        }

        let (next_lums, next_vars) = simulate_prev_radiance_history_4k(frame, &tiles);
        prev_lums = next_lums;
        prev_vars = next_vars;
        frame_sequences.push((tiles, action));
    }

    // 5-run warmed `black_box` benchmark over steady 4K frame 7 (`32,400` tiles).
    let (bench_tiles, bench_action) = &frame_sequences[7];
    for i in 0..16 {
        let rep = scheduler.schedule(
            100 + i,
            black_box(bench_tiles),
            black_box(*bench_action),
            black_box(BASE_AVG_SPP),
            black_box(&mut budgets),
        );
        black_box(rep);
    }

    let mut run_us = [0.0f64; 15];
    for slot in &mut run_us {
        let t0 = Instant::now();
        let rep = scheduler.schedule(
            200,
            black_box(bench_tiles),
            black_box(*bench_action),
            black_box(BASE_AVG_SPP),
            black_box(&mut budgets),
        );
        let dt = t0.elapsed().as_secs_f64() * 1.0e6;
        black_box(rep);
        *slot = dt;
    }
    run_us.sort_by(|a, b| a.total_cmp(b));
    let min_us = run_us[0];
    let median_us = run_us[run_us.len() / 2];
    let max_us = run_us[run_us.len() - 1];
    println!(
        "BENCH w8c_ray_jepa_4k (host_prototype_only: true): tiles={NUM_TILES_4K} min_us={min_us:.1} schedule_us={median_us:.1} max_us={max_us:.1} (runs=15, physics_floor < 500 us)"
    );
    assert!(
        min_us < 500.0 || cfg!(debug_assertions),
        "4K schedule min {min_us:.1} us exceeded 500 us physics floor"
    );
    assert!(
        median_us < 1000.0 || cfg!(debug_assertions),
        "4K schedule median {median_us:.1} us exceeded 1000 us CI ceiling"
    );
}

#[test]
fn non_strip_multiple_tile_counts_conserve_budget_and_stay_finite() {
    for &n in &[0usize, 1, 2, 3, 5, 63, 64, 65, 130] {
        let mut sched = RayJepaTileScheduler::new(n, MAX_SPP);
        let mut budgets = vec![TileBudgetOut::default(); n];
        let mut events = Vec::new();
        let tiles: Vec<TileGbufferSummary> = (0..n)
            .map(|i| TileGbufferSummary {
                albedo_mean: 0.35 + 0.4 * ((i % 5) as f32) / 4.0,
                normal_var: if i % 3 == 0 { 0.22 } else { 0.01 },
                depth_var: if i % 4 == 0 { 0.08 } else { 0.003 },
                edge_factor: if i % 3 == 0 { 0.75 } else { 0.05 },
                disocclusion_flag: if i % 7 == 0 { GBUF_FLAG_SPECULAR } else { 0 },
                prev_lum_mean: 0.4 + 0.2 * ((i % 3) as f32),
                prev_aces_var: if i % 2 == 0 { 0.04 } else { 0.005 },
                depth_mean: 0.5,
            })
            .collect();
        for epoch in 0..4u64 {
            let flux = match epoch {
                2 => 3.5,
                3 => 1.0 / 3.5,
                _ => 1.0,
            };
            let action = FrameAction::from_deltas(0.05, 0.0, -0.01, 0.02, 0.0, flux);
            let rep = sched.schedule_with_events(
                epoch,
                &tiles,
                action,
                BASE_AVG_SPP,
                &mut budgets,
                4,
                &mut events,
            );
            let want = target_ray_budget(n, BASE_AVG_SPP, MAX_SPP, action.pulse_kind());
            let sum: u64 = budgets.iter().map(|b| b.spp as u64).sum();
            assert_eq!(sum, want, "n={n} epoch={epoch}: budget mismatch");
            assert_eq!(rep.total_rays, want);
            assert_eq!(events.len(), n.min(4));
        }
    }
}
