// SPDX-License-Identifier: Apache-2.0 OR MIT
//! 1080p (`1920x1080`, `16x16` tiles = `120 x 68 = 8,160` tiles) verification & release bench.

use std::hint::black_box;
use std::time::Instant;

use sex_ray_jepa::{
    effective_avg_spp, target_ray_budget, FrameAction, JepaDomain, LightPulseKind,
    RayJepaTileScheduler, SurpriseEvent, TileBudgetOut, TileGbufferSummary,
    BLIND_SPOT_DISOCCLUSION, BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY,
    BLIND_SPOT_LIGHT_PULSE_DECAY, BLIND_SPOT_LIGHT_PULSE_SURGE, GBUF_FLAG_DISOCCLUDED,
    GBUF_FLAG_FLAT_EMITTER, GBUF_FLAG_PREV_CLAMPED, GBUF_FLAG_SPECULAR,
    VERIFY_RAY_ENERGY_CONSERVED, WGSL_TILE_BUDGET_STRUCT,
};

const TILES_X: usize = 120; // 1920 / 16
const TILES_Y: usize = 68;  // ceil(1080 / 16)
const NUM_TILES: usize = TILES_X * TILES_Y; // 8,160
const MAX_SPP: u32 = 32;
const BASE_AVG_SPP: f32 = 4.0;

fn build_frame_tiles(frame: usize, prev_lums: &[f32], prev_vars: &[f32]) -> Vec<TileGbufferSummary> {
    let cam_shift = frame as f32 * 0.08;
    let mut tiles = Vec::with_capacity(NUM_TILES);
    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let idx = ty * TILES_X + tx;
            let u = (tx as f32 + 0.5) / TILES_X as f32;
            let v = (ty as f32 + 0.5) / TILES_Y as f32;

            // Moving foreground box creating realistic silhouettes & disocclusion bands.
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
            if frame == 5 && idx == 4200 {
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
            let normal_var = if on_edge { 0.28 } else if is_specular { 0.14 } else { 0.01 };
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

fn simulate_prev_radiance_history(frame: usize, tiles: &[TileGbufferSummary]) -> (Vec<f32>, Vec<f32>) {
    // Strictly prior-frame luminance & perceptual ACES variance fed into frame `frame + 1`.
    let light_gain = match frame {
        8 => 3.6, // bright flash pulse traced on frame 8 -> visible as `t-1` history on frame 9
        9 => 1.0, // recovery step
        _ => 1.0,
    };
    let mut lums = Vec::with_capacity(NUM_TILES);
    let mut vars = Vec::with_capacity(NUM_TILES);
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
        if frame == 4 && idx == 4200 {
            var = 0.25; // high prior-frame firefly variance spike
        }
        lums.push(base_lum);
        vars.push(var);
    }
    (lums, vars)
}

#[test]
fn pod_layouts_and_wgsl_export_match() {
    assert_eq!(core::mem::size_of::<TileGbufferSummary>(), 32);
    assert_eq!(core::mem::size_of::<FrameAction>(), 32);
    assert_eq!(core::mem::size_of::<TileBudgetOut>(), 16);
    assert_eq!(core::mem::size_of::<SurpriseEvent>(), 64);
    assert!(WGSL_TILE_BUDGET_STRUCT.contains("struct TileBudgetOut"));
    assert!(WGSL_TILE_BUDGET_STRUCT.contains("spp: u32"));
    assert!(WGSL_TILE_BUDGET_STRUCT.contains("surprise_q16: u32"));
    assert!(WGSL_TILE_BUDGET_STRUCT.contains("blind_spot_mask: u32"));
    assert!(WGSL_TILE_BUDGET_STRUCT.contains("pad: u32"));
}

#[test]
fn sequence_1080p_12_frames_pulse_conservation_and_bench() {
    let mut scheduler = RayJepaTileScheduler::new(NUM_TILES, MAX_SPP);
    let mut budgets = vec![TileBudgetOut::default(); NUM_TILES];
    let mut events = Vec::new();
    let mut prev_lums = vec![0.35f32; NUM_TILES];
    let mut prev_vars = vec![0.01f32; NUM_TILES];

    let mut frame_sequences = Vec::with_capacity(12);
    for frame in 0..12 {
        let tiles = build_frame_tiles(frame, &prev_lums, &prev_vars);
        let flux = match frame {
            8 => 3.6,        // Frame 8 rising light-pulse surge
            9 => 1.0 / 3.6,  // Frame 9 recovery decay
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
        let want_rays = target_ray_budget(NUM_TILES, BASE_AVG_SPP, MAX_SPP, action.pulse_kind());
        assert_eq!(sum_spp, report.total_rays, "frame {frame}: sum mismatch");
        assert_eq!(report.total_rays, want_rays, "frame {frame}: exact budget violated");
        assert_eq!(report.target_rays, want_rays);
        assert!(budgets.iter().all(|b| b.spp >= 1 && b.spp <= MAX_SPP));
        assert!(report.mean_surprise.is_finite() && report.max_surprise.is_finite());

        // Check `sex_soma_abi::SurpriseEvent` invariants on every emitted event.
        assert_eq!(events.len(), 16);
        assert_eq!(report.emitted_events, 16);
        for ev in &events {
            assert_eq!(ev.epoch, frame as u64);
            assert_eq!(ev.domain, JepaDomain::RayHouse as u16);
            assert_eq!(ev.domain, 6);
            assert_eq!(ev.verifier_flags, VERIFY_RAY_ENERGY_CONSERVED);
            assert!(ev.requires_verifier());
            assert!((ev.tile_or_id as usize) < NUM_TILES);
            assert!(ev.energy_budget >= 1 && ev.energy_budget <= MAX_SPP);
        }

        // Verify WGSL byte serialization matches element count.
        let mut gpu_bytes = Vec::new();
        RayJepaTileScheduler::encode_budgets_le_bytes(&budgets, &mut gpu_bytes);
        assert_eq!(gpu_bytes.len(), NUM_TILES * 16);

        match frame {
            7 => {
                assert_eq!(report.pulse_kind, LightPulseKind::None);
                assert_eq!(report.effective_avg_spp, BASE_AVG_SPP);
                assert_eq!(report.surge_count, 0);
                assert_eq!(report.decay_count, 0);
            }
            8 => {
                assert_eq!(report.pulse_kind, LightPulseKind::Surge);
                assert!((report.effective_avg_spp - 7.5).abs() < 1e-4);
                assert_eq!(report.surge_count, NUM_TILES as u32);
                assert_eq!(report.decay_count, 0);
                assert!(budgets.iter().all(|b| (b.blind_spot_mask & BLIND_SPOT_LIGHT_PULSE_SURGE) != 0));
                assert!(budgets.iter().all(|b| (b.blind_spot_mask & BLIND_SPOT_LIGHT_PULSE_DECAY) == 0));
            }
            9 => {
                assert_eq!(report.pulse_kind, LightPulseKind::Decay);
                assert!((report.effective_avg_spp - effective_avg_spp(BASE_AVG_SPP, MAX_SPP, LightPulseKind::Decay)).abs() < 1e-4);
                assert!(report.effective_avg_spp < 7.5 && report.effective_avg_spp > BASE_AVG_SPP);
                assert_eq!(report.decay_count, NUM_TILES as u32);
                assert_eq!(report.surge_count, 0);
                assert!(report.energy_drift_count > 0, "frame 9 must catch frame-8 luminance drift");
                assert!(budgets.iter().all(|b| (b.blind_spot_mask & BLIND_SPOT_LIGHT_PULSE_DECAY) != 0));
                assert!(budgets.iter().all(|b| (b.blind_spot_mask & BLIND_SPOT_ENERGY_DRIFT) != 0));
            }
            10 => {
                assert_eq!(report.pulse_kind, LightPulseKind::None);
                assert_eq!(report.effective_avg_spp, BASE_AVG_SPP);
            }
            5 => {
                assert!(report.firefly_count >= 1, "frame 5 must flag prior firefly tile");
                assert!(report.clamped_count >= 1, "frame 5 must flag prior clamped tile");
                assert!((budgets[4200].blind_spot_mask & BLIND_SPOT_FIREFLY) != 0);
                assert!(report.disoccluded_count > 0);
                assert!(budgets.iter().any(|b| (b.blind_spot_mask & BLIND_SPOT_DISOCCLUSION) != 0));
            }
            _ => {}
        }

        // Flat emitter tiles must remain strictly frugal (1 SPP) on steady frames.
        if frame == 7 {
            let emitter_idx = 1 * TILES_X + (TILES_X / 2);
            assert!(tiles[emitter_idx].is_flat_emitter());
            assert_eq!(budgets[emitter_idx].spp, 1);
        }

        let (next_lums, next_vars) = simulate_prev_radiance_history(frame, &tiles);
        prev_lums = next_lums;
        prev_vars = next_vars;
        frame_sequences.push((tiles, action));
    }

    // 5-run warmed `black_box` benchmark over steady 1080p frame 7 (`8,160` tiles).
    let (bench_tiles, bench_action) = &frame_sequences[7];
    // Warmup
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

    let mut run_us = [0.0f64; 5];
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
    let median_us = run_us[2];
    println!(
        "BENCH m6d_ray_jepa_1080p (host_prototype_only: true): tiles={NUM_TILES} schedule_us={median_us:.1} (runs={run_us:.1?}, target <= 500 us!)"
    );
    assert!(
        median_us <= 500.0 || cfg!(debug_assertions),
        "1080p schedule median {median_us:.1} us exceeded 500 us release target"
    );
}

#[test]
fn hostile_nan_inf_inputs_stay_finite_and_conserve_budget() {
    let mut scheduler = RayJepaTileScheduler::new(NUM_TILES, MAX_SPP);
    let mut budgets = vec![TileBudgetOut::default(); NUM_TILES];
    let mut events = Vec::new();
    let mut hostile = vec![
        TileGbufferSummary {
            albedo_mean: f32::NAN,
            normal_var: f32::INFINITY,
            depth_var: f32::NEG_INFINITY,
            edge_factor: f32::NAN,
            disocclusion_flag: 0xFFFF_FFFF,
            prev_lum_mean: f32::INFINITY,
            prev_aces_var: f32::NAN,
            depth_mean: -42.0,
        };
        NUM_TILES
    ];
    hostile[0].prev_lum_mean = -5.0;
    hostile[1].prev_aces_var = -99.0;

    let hostile_action = FrameAction {
        dx: f32::NAN,
        dy: f32::INFINITY,
        dz: f32::NEG_INFINITY,
        dyaw: f32::NAN,
        dpitch: 1.0e9,
        delta_light_flux: f32::NAN,
        pulse_state: 0,
        pad: 0,
    };

    for epoch in 0..3 {
        let rep = scheduler.schedule_with_events(
            epoch,
            &hostile,
            hostile_action,
            f32::NAN,
            &mut budgets,
            8,
            &mut events,
        );
        let sum_spp: u64 = budgets.iter().map(|b| b.spp as u64).sum();
        assert_eq!(sum_spp, NUM_TILES as u64);
        assert_eq!(rep.total_rays, NUM_TILES as u64);
        assert!(rep.mean_surprise.is_finite());
        assert!(rep.max_surprise.is_finite());
        for ev in &events {
            assert_eq!(ev.domain, JepaDomain::RayHouse as u16);
            assert!(ev.requires_verifier());
        }
    }
}
