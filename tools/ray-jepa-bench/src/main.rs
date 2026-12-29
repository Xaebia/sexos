// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `ray-jepa-bench`: Honest multi-frame CPU path-tracer falsification harness comparing:
//! 1. Uniform 32 SPP (`reference`, uncorrelated RNG stream)
//! 2. Uniform 16 SPP (`incumbent`)
//! 3. Uniform 4 SPP (`naive_low`)
//! 4. Uniform matched-SPP (`uniform_matched`, exact per-frame ray-count match, stratified `{lo, hi}`)
//! 5. `Ray-JEPA` Adaptive SPP (`1..=32` per tile, strictly unbiased prior-only + G-buffer allocator)

use ray_jepa_bench::integrator::{trace_pixel_sample, PathSample};
use ray_jepa_bench::jepa::{
    allocate_tile_spp, make_telemetry_event, perceptual_rgb, GbufferStats, LightPulseKind,
    ProbeStats, RayJepaPredictor, SurpriseEventTelemetry, TileLatent, BLIND_SPOT_CLAMPED,
    BLIND_SPOT_DISOCCLUSION, BLIND_SPOT_ENERGY_DRIFT, BLIND_SPOT_FIREFLY,
    BLIND_SPOT_LIGHT_PULSE_DECAY, BLIND_SPOT_LIGHT_PULSE_SURGE,
};
use ray_jepa_bench::math::{tonemap_aces_srgb, Vec3};
use ray_jepa_bench::png::{inferno, upscale_nn, write_rgb8_png};
use ray_jepa_bench::rng::splitmix64;
use ray_jepa_bench::scene::{FrameState, Scene, NUM_FRAMES, PULSE_FRAME};
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

const WIDTH: usize = 256;
const HEIGHT: usize = 144;
const TILE_W: usize = 8;
const TILE_H: usize = 8;
const TILES_X: usize = WIDTH / TILE_W; // 32
const TILES_Y: usize = HEIGHT / TILE_H; // 18
const NUM_TILES: usize = TILES_X * TILES_Y; // 576
const PIXELS_PER_TILE: usize = TILE_W * TILE_H; // 64
const TOTAL_PIXELS: usize = WIDTH * HEIGHT; // 36_864
const MAX_SPP: u32 = 32;
const TARGET_AVG_SPP: f32 = 4.0;
/// Independent RNG sample stream offset for reference ground truth so adaptive/uniform modes
/// get ZERO artificial sample-correlation error cancellation against `ref32`.
const REF_STREAM_OFFSET: u32 = 100_000;
const EXPOSURE: f32 = 0.85;
const UPSCALE: usize = 2; // 256x144 -> 512x288 crisp nearest-neighbor visual PNGs
/// Analytical host CPU power proxy (W) so `energy_mj = ms_per_frame * HOST_PROXY_WATTS`.
/// Explicitly flagged as NOT a measured hardware power/energy reading.
const HOST_PROXY_WATTS: f64 = 15.0;

struct FrameRender {
    rgb: Vec<Vec3>,
    spp_per_tile: Vec<u32>,
    total_rays: u64,
    ms: f64,
    predictor_ms: f64,
    mean_surprise: f32,
    max_surprise: f32,
    static_1spp_tiles: usize,
    high_spp_tiles: usize,
    blind_spot_tiles: usize,
    clamped_events: usize,
    firefly_events: usize,
    disocclusion_events: usize,
    energy_drift_events: usize,
    pulse_surge_events: usize,
    pulse_decay_events: usize,
    pulse_phase: LightPulseKind,
    telemetry_sample: Vec<SurpriseEventTelemetry>,
}

fn parse_out_dir_from(args: impl IntoIterator<Item = String>) -> Result<Option<PathBuf>, String> {
    let mut out_dir = PathBuf::from("./out");
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--out-dir requires a path argument".to_string())?;
                if val.is_empty() {
                    return Err("--out-dir requires a non-empty path".into());
                }
                out_dir = PathBuf::from(val);
            }
            "--help" | "-h" => {
                println!("Usage: ray-jepa-bench [--out-dir <path>]");
                println!("  --out-dir <path>  Output directory for PNGs and ray_jepa_metrics.json (default: ./out)");
                return Ok(None);
            }
            other => {
                if let Some(val) = other.strip_prefix("--out-dir=") {
                    if val.is_empty() {
                        return Err("--out-dir= requires a non-empty path".into());
                    }
                    out_dir = PathBuf::from(val);
                } else {
                    return Err(format!("unknown argument `{other}` (use --help)"));
                }
            }
        }
    }
    Ok(Some(out_dir))
}

fn ensure_out_dir(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output directory {}: {e}", out_dir.display()))?;
    if !out_dir.is_dir() {
        return Err(format!(
            "output path is not a directory: {}",
            out_dir.display()
        ));
    }
    Ok(())
}

fn render_uniform(
    scene: &Scene,
    frame: &FrameState,
    spp: u32,
    stream_offset: u32,
    num_threads: usize,
) -> FrameRender {
    let t0 = Instant::now();
    let mut rgb = vec![Vec3::ZERO; TOTAL_PIXELS];
    let rows_per_chunk = (HEIGHT + num_threads - 1) / num_threads;
    thread::scope(|scope| {
        for (chunk_idx, row_slice) in rgb.chunks_mut(rows_per_chunk * WIDTH).enumerate() {
            let y0 = chunk_idx * rows_per_chunk;
            scope.spawn(move || {
                let chunk_h = row_slice.len() / WIDTH;
                for ly in 0..chunk_h {
                    let py = y0 + ly;
                    for px in 0..WIDTH {
                        let mut sum = Vec3::ZERO;
                        for s in 0..spp {
                            let sample =
                                trace_pixel_sample(scene, frame, WIDTH, HEIGHT, px, py, s + stream_offset);
                            sum += sample.radiance;
                        }
                        row_slice[ly * WIDTH + px] = sum / spp as f32;
                    }
                }
            });
        }
    });
    black_box(&rgb);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    FrameRender {
        rgb,
        spp_per_tile: vec![spp; NUM_TILES],
        total_rays: (TOTAL_PIXELS as u64) * (spp as u64),
        ms,
        predictor_ms: 0.0,
        mean_surprise: 0.0,
        max_surprise: 0.0,
        static_1spp_tiles: if spp == 1 { NUM_TILES } else { 0 },
        high_spp_tiles: if spp >= 16 { NUM_TILES } else { 0 },
        blind_spot_tiles: 0,
        clamped_events: 0,
        firefly_events: 0,
        disocclusion_events: 0,
        energy_drift_events: 0,
        pulse_surge_events: 0,
        pulse_decay_events: 0,
        pulse_phase: LightPulseKind::None,
        telemetry_sample: Vec::new(),
    }
}

/// Deterministic scene-independent spatial permutation inside a tile for exact ray-matched
/// stratified `{spp_lo, spp_hi}` uniform baseline (zero fake `1/N` scaling!).
#[inline]
fn stratified_tile_rank(frame_idx: usize, px: usize, py: usize) -> usize {
    let lx = px % TILE_W;
    let ly = py % TILE_H;
    let idx = ly * TILE_W + lx;
    // Rotate deterministically per frame and tile via splitmix64, then pick bijective slot.
    let offset = (splitmix64(((frame_idx as u64) << 20) ^ (((py / TILE_H) * TILES_X + (px / TILE_W)) as u64))
        % PIXELS_PER_TILE as u64) as usize;
    // Stride 21 is coprime to 64, giving low-discrepancy coverage inside every 8x8 tile.
    (idx * 21 + offset) % PIXELS_PER_TILE
}

fn render_uniform_exact_budget(
    scene: &Scene,
    frame: &FrameState,
    target_total_rays: u64,
    stream_offset: u32,
    num_threads: usize,
) -> FrameRender {
    let spp_lo = (target_total_rays / TOTAL_PIXELS as u64) as u32;
    let rem = (target_total_rays % TOTAL_PIXELS as u64) as usize;
    if rem == 0 {
        return render_uniform(scene, frame, spp_lo, stream_offset, num_threads);
    }

    let base_extra_per_tile = rem / NUM_TILES;
    let tile_rem = rem % NUM_TILES;

    let t0 = Instant::now();
    let mut rgb = vec![Vec3::ZERO; TOTAL_PIXELS];
    let rows_per_chunk = (HEIGHT + num_threads - 1) / num_threads;
    thread::scope(|scope| {
        for (chunk_idx, row_slice) in rgb.chunks_mut(rows_per_chunk * WIDTH).enumerate() {
            let y0 = chunk_idx * rows_per_chunk;
            scope.spawn(move || {
                let chunk_h = row_slice.len() / WIDTH;
                for ly in 0..chunk_h {
                    let py = y0 + ly;
                    let ty = py / TILE_H;
                    for px in 0..WIDTH {
                        let tx = px / TILE_W;
                        let tid = ty * TILES_X + tx;
                        // Spread leftover remainder rays across tiles with a coprime stride.
                        let extra_tile_slot = (tid * 37 + frame.frame_idx * 11) % NUM_TILES;
                        let k_tile = base_extra_per_tile + usize::from(extra_tile_slot < tile_rem);
                        let spp = spp_lo + u32::from(stratified_tile_rank(frame.frame_idx, px, py) < k_tile);
                        let mut sum = Vec3::ZERO;
                        for s in 0..spp {
                            let sample =
                                trace_pixel_sample(scene, frame, WIDTH, HEIGHT, px, py, s + stream_offset);
                            sum += sample.radiance;
                        }
                        row_slice[ly * WIDTH + px] = sum / spp as f32;
                    }
                }
            });
        }
    });
    black_box(&rgb);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let spp_per_tile = (0..NUM_TILES)
        .map(|tid| {
            let extra_tile_slot = (tid * 37 + frame.frame_idx * 11) % NUM_TILES;
            let k_tile = base_extra_per_tile + usize::from(extra_tile_slot < tile_rem);
            if k_tile * 2 >= PIXELS_PER_TILE {
                spp_lo + 1
            } else {
                spp_lo
            }
        })
        .collect();
    FrameRender {
        rgb,
        spp_per_tile,
        total_rays: target_total_rays,
        ms,
        predictor_ms: 0.0,
        mean_surprise: 0.0,
        max_surprise: 0.0,
        static_1spp_tiles: 0,
        high_spp_tiles: 0,
        blind_spot_tiles: 0,
        clamped_events: 0,
        firefly_events: 0,
        disocclusion_events: 0,
        energy_drift_events: 0,
        pulse_surge_events: 0,
        pulse_decay_events: 0,
        pulse_phase: LightPulseKind::None,
        telemetry_sample: Vec::new(),
    }
}

fn render_adaptive(
    scene: &Scene,
    frame: &FrameState,
    predictor: &mut RayJepaPredictor,
    num_threads: usize,
) -> FrameRender {
    let frame_t0 = Instant::now();
    let mut rgb = vec![Vec3::ZERO; TOTAL_PIXELS];
    let mut probe_samples: Vec<Vec<PathSample>> = vec![Vec::new(); NUM_TILES];

    // Pass 1: Trace sample 0 per pixel (accounted inside tile SPP budget).
    // IMPORTANT: `allocate_tile_spp` reads ONLY non-radiance primary G-buffer geometry from
    // Pass 1 plus `t-1` history, eliminating optional-stopping radiance bias completely.
    let tiles_per_chunk = (NUM_TILES + num_threads - 1) / num_threads;
    thread::scope(|scope| {
        for (chunk_idx, slice) in probe_samples.chunks_mut(tiles_per_chunk).enumerate() {
            let t_start = chunk_idx * tiles_per_chunk;
            scope.spawn(move || {
                for (local_t, buf) in slice.iter_mut().enumerate() {
                    let tid = t_start + local_t;
                    let tx = tid % TILES_X;
                    let ty = tid / TILES_X;
                    buf.reserve(PIXELS_PER_TILE);
                    for ly in 0..TILE_H {
                        let py = ty * TILE_H + ly;
                        for lx in 0..TILE_W {
                            let px = tx * TILE_W + lx;
                            buf.push(trace_pixel_sample(scene, frame, WIDTH, HEIGHT, px, py, 0));
                        }
                    }
                }
            });
        }
    });

    // Strictly unbiased predictor + geometry-only allocator (zero frame-t radiance read).
    let pred_t0 = Instant::now();
    let (action, dlum, pulse_kind) = predictor.build_action(frame);
    let has_history = predictor.has_history();
    let mut gbuf_stats = Vec::with_capacity(NUM_TILES);
    for samples in &probe_samples {
        gbuf_stats.push(GbufferStats::from_samples(samples));
    }
    let decisions = allocate_tile_spp(
        predictor,
        &action,
        &gbuf_stats,
        pulse_kind,
        TARGET_AVG_SPP,
        MAX_SPP,
    );
    let mut pred_ms = pred_t0.elapsed().as_secs_f64() * 1000.0;

    // Pass 2: Trace remaining `decisions[t].spp - 1` samples per tile in parallel.
    struct TileOut {
        pixels: [Vec3; PIXELS_PER_TILE],
        obs: TileLatent,
        post_stats: ProbeStats,
    }
    let mut tile_outs: Vec<TileOut> = (0..NUM_TILES)
        .map(|_| TileOut {
            pixels: [Vec3::ZERO; PIXELS_PER_TILE],
            obs: TileLatent::default(),
            post_stats: ProbeStats::default(),
        })
        .collect();
    let probe_ref = &probe_samples;
    let dec_ref = &decisions;

    thread::scope(|scope| {
        for (chunk_idx, slice) in tile_outs.chunks_mut(tiles_per_chunk).enumerate() {
            let t_start = chunk_idx * tiles_per_chunk;
            scope.spawn(move || {
                for (local_t, out) in slice.iter_mut().enumerate() {
                    let tid = t_start + local_t;
                    let tx = tid % TILES_X;
                    let ty = tid / TILES_X;
                    let spp = dec_ref[tid].spp;

                    let mut all_sum_rgb = Vec3::ZERO;
                    let mut all_sum_lum = 0.0f32;
                    let mut all_max_lum = 0.0f32;
                    let mut all_raw_max = 0.0f32;
                    let mut clamped_count = 0u32;
                    let mut light_cnt = 0u32;
                    let mut sum_n = Vec3::ZERO;
                    let mut sum_alb = 0.0f32;
                    let mut sum_depth = 0.0f32;
                    let mut spec_cnt = 0.0f32;
                    let mut sum_rough = 0.0f32;

                    // Tile-wide perceptual RGB moments (fallback for `spp == 1`) + exact
                    // Bessel-corrected within-pixel MC variance accumulator (for `spp >= 2`).
                    let mut tile_sum_prgb = Vec3::ZERO;
                    let mut tile_sum_prgb_sq = Vec3::ZERO;
                    let mut within_var_sum = 0.0f32;
                    let mut sample_count = 0.0f32;

                    for ly in 0..TILE_H {
                        let py = ty * TILE_H + ly;
                        for lx in 0..TILE_W {
                            let px = tx * TILE_W + lx;
                            let li = ly * TILE_W + lx;
                            let s0 = probe_ref[tid][li];
                            sum_n += s0.normal;
                            sum_alb += s0.albedo.luminance();
                            sum_depth += s0.depth;
                            if s0.is_specular {
                                spec_cnt += 1.0;
                            }
                            if s0.is_light {
                                light_cnt += 1;
                            }
                            sum_rough += s0.roughness;

                            let mut p_sum = s0.radiance;
                            let p0 = perceptual_rgb(s0.radiance);
                            let mut p_prgb_mean = p0;
                            let mut p_m2 = Vec3::ZERO;
                            let mut k_n = 1.0f32;

                            let l0 = s0.radiance.luminance().max(0.0);
                            all_sum_lum += l0;
                            if l0 > all_max_lum {
                                all_max_lum = l0;
                            }
                            if s0.raw_luminance > all_raw_max {
                                all_raw_max = s0.raw_luminance;
                            }
                            if s0.clamped {
                                clamped_count += 1;
                            }
                            tile_sum_prgb += p0;
                            tile_sum_prgb_sq += p0.hadamard(p0);
                            sample_count += 1.0;

                            for s in 1..spp {
                                let sample =
                                    trace_pixel_sample(scene, frame, WIDTH, HEIGHT, px, py, s);
                                p_sum += sample.radiance;
                                let l = sample.radiance.luminance().max(0.0);
                                let p = perceptual_rgb(sample.radiance);
                                all_sum_lum += l;
                                if l > all_max_lum {
                                    all_max_lum = l;
                                }
                                if sample.raw_luminance > all_raw_max {
                                    all_raw_max = sample.raw_luminance;
                                }
                                if sample.clamped {
                                    clamped_count += 1;
                                }
                                tile_sum_prgb += p;
                                tile_sum_prgb_sq += p.hadamard(p);
                                k_n += 1.0;
                                let delta = p - p_prgb_mean;
                                p_prgb_mean += delta / k_n;
                                let delta2 = p - p_prgb_mean;
                                p_m2 += delta.hadamard(delta2);
                                sample_count += 1.0;
                            }
                            if spp >= 2 {
                                let v_rgb = p_m2 / (spp - 1) as f32;
                                within_var_sum += (v_rgb.x + v_rgb.y + v_rgb.z) / 3.0;
                            }
                            let mean_p = p_sum / spp as f32;
                            out.pixels[li] = mean_p;
                            all_sum_rgb += mean_p;
                        }
                    }

                    let np = PIXELS_PER_TILE as f32;
                    let mean_rgb = all_sum_rgb / np;
                    let mean_lum = all_sum_lum / sample_count.max(1.0);
                    let mean_prgb = tile_sum_prgb / sample_count.max(1.0);
                    let var_r = (tile_sum_prgb_sq.x / sample_count.max(1.0) - mean_prgb.x * mean_prgb.x).max(0.0);
                    let var_g = (tile_sum_prgb_sq.y / sample_count.max(1.0) - mean_prgb.y * mean_prgb.y).max(0.0);
                    let var_b = (tile_sum_prgb_sq.z / sample_count.max(1.0) - mean_prgb.z * mean_prgb.z).max(0.0);
                    let tile_std = ((var_r + var_g + var_b) / 3.0).sqrt();

                    // Exact within-pixel MC perceptual RGB std eliminates checkerboard/edge bias
                    // in next frame's Neyman allocation (`spp >= 2`); fallback cleanly for `spp == 1`.
                    let mc_std = if spp >= 2 {
                        (within_var_sum / np).max(0.0).sqrt()
                    } else {
                        0.45 * tile_std
                    };
                    let mean_n = (sum_n / np).normalize();
                    let obs = TileLatent {
                        v: [
                            mean_rgb.x.max(0.0).ln_1p(),
                            mean_rgb.y.max(0.0).ln_1p(),
                            mean_rgb.z.max(0.0).ln_1p(),
                            mc_std,
                            mean_n.x,
                            mean_n.y,
                            mean_n.z,
                            (sum_alb / np).clamp(0.0, 1.5),
                            (sum_depth / np).clamp(0.0, 1.0),
                            spec_cnt / np,
                            (sum_rough / np).clamp(0.0, 1.0),
                            (all_max_lum / (mean_lum + 0.05)).ln_1p(),
                        ],
                    };
                    out.obs = obs;
                    out.post_stats = ProbeStats {
                        mean_lum,
                        max_lum: all_max_lum,
                        raw_max_lum: all_raw_max,
                        std_percep_lum: mc_std,
                        clamped_count,
                        light_frac: light_cnt as f32 / np,
                    };
                }
            });
        }
    });

    // Post-allocation blind-spot verification, honest telemetry, and predictor update.
    let mut spp_per_tile = Vec::with_capacity(NUM_TILES);
    let mut observed_latents = Vec::with_capacity(NUM_TILES);
    let mut post_surprises = Vec::with_capacity(NUM_TILES);
    let mut post_bs_flags = Vec::with_capacity(NUM_TILES);
    let mut post_decisions = decisions;
    let mut total_rays = 0u64;
    let mut static_1spp_tiles = 0usize;
    let mut high_spp_tiles = 0usize;
    let mut blind_spot_tiles = 0usize;
    let mut clamped_events = 0usize;
    let mut firefly_events = 0usize;
    let mut disocclusion_events = 0usize;
    let mut energy_drift_events = 0usize;
    let mut pulse_surge_events = 0usize;
    let mut pulse_decay_events = 0usize;

    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let tid = ty * TILES_X + tx;
            let out = &tile_outs[tid];
            let pred = post_decisions[tid].pred_latent;
            let bs = RayJepaPredictor::verify_blind_spots(
                &pred,
                &out.obs,
                &out.post_stats,
                has_history,
                pulse_kind,
            );
            let post_surprise = if has_history {
                pred.surprise_l2(&out.obs)
            } else {
                post_decisions[tid].surprise
            };
            post_decisions[tid].blind_spot = bs;
            post_decisions[tid].surprise = post_surprise;

            let spp = post_decisions[tid].spp;
            spp_per_tile.push(spp);
            post_surprises.push(post_surprise);
            post_bs_flags.push(bs.flags);
            total_rays += (PIXELS_PER_TILE as u64) * (spp as u64);
            if spp == 1 {
                static_1spp_tiles += 1;
            }
            if spp >= 16 {
                high_spp_tiles += 1;
            }
            if bs.triggered() {
                blind_spot_tiles += 1;
            }
            if bs.flags & BLIND_SPOT_CLAMPED != 0 {
                clamped_events += 1;
            }
            if bs.flags & BLIND_SPOT_FIREFLY != 0 {
                firefly_events += 1;
            }
            if bs.flags & BLIND_SPOT_DISOCCLUSION != 0 {
                disocclusion_events += 1;
            }
            if bs.flags & BLIND_SPOT_ENERGY_DRIFT != 0 {
                energy_drift_events += 1;
            }
            if bs.flags & BLIND_SPOT_LIGHT_PULSE_SURGE != 0 {
                pulse_surge_events += 1;
            }
            if bs.flags & BLIND_SPOT_LIGHT_PULSE_DECAY != 0 {
                pulse_decay_events += 1;
            }

            for ly in 0..TILE_H {
                let py = ty * TILE_H + ly;
                let row = py * WIDTH + tx * TILE_W;
                let src = ly * TILE_W;
                rgb[row..row + TILE_W].copy_from_slice(&out.pixels[src..src + TILE_W]);
            }
            observed_latents.push(out.obs);
        }
    }

    let upd_t0 = Instant::now();
    predictor.update_with_flags(
        frame,
        &action,
        dlum,
        &observed_latents,
        &post_surprises,
        &post_bs_flags,
    );

    // Emit SurpriseEvent-compatible telemetry for the top 8 highest-surprise tiles on this frame.
    let mut ranked: Vec<usize> = (0..NUM_TILES).collect();
    ranked.sort_by(|&a, &b| {
        post_decisions[b]
            .surprise
            .partial_cmp(&post_decisions[a].surprise)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut telemetry_sample = Vec::new();
    for &tid in ranked.iter().take(8) {
        telemetry_sample.push(make_telemetry_event(
            frame.frame_idx as u64,
            tid,
            &post_decisions[tid],
            &observed_latents[tid],
        ));
    }
    pred_ms += upd_t0.elapsed().as_secs_f64() * 1000.0;

    black_box(&rgb);
    let ms = frame_t0.elapsed().as_secs_f64() * 1000.0;
    let mean_surprise = post_surprises.iter().sum::<f32>() / NUM_TILES as f32;
    let max_surprise = post_surprises.iter().copied().fold(0.0f32, f32::max);

    FrameRender {
        rgb,
        spp_per_tile,
        total_rays,
        ms,
        predictor_ms: pred_ms,
        mean_surprise,
        max_surprise,
        static_1spp_tiles,
        high_spp_tiles,
        blind_spot_tiles,
        clamped_events,
        firefly_events,
        disocclusion_events,
        energy_drift_events,
        pulse_surge_events,
        pulse_decay_events,
        pulse_phase: pulse_kind,
        telemetry_sample,
    }
}

#[derive(Clone, Copy, Debug)]
struct FrameErrorStats {
    psnr_aces_srgb_db: f64,
    rmse_linear: f64,
    energy_drift_pct: f64,
    max_tile_rmse_linear: f64,
}

fn compare_to_ref(test: &[Vec3], reference: &[Vec3]) -> FrameErrorStats {
    let mut mse_srgb = 0.0f64;
    let mut mse_lin = 0.0f64;
    let mut sum_lum_test = 0.0f64;
    let mut sum_lum_ref = 0.0f64;

    for i in 0..TOTAL_PIXELS {
        let a = test[i];
        let b = reference[i];
        let dr = (a.x - b.x) as f64;
        let dg = (a.y - b.y) as f64;
        let db = (a.z - b.z) as f64;
        mse_lin += (dr * dr + dg * dg + db * db) / 3.0;
        sum_lum_test += a.luminance() as f64;
        sum_lum_ref += b.luminance() as f64;

        let sa = tonemap_aces_srgb(a, EXPOSURE);
        let sb = tonemap_aces_srgb(b, EXPOSURE);
        for c in 0..3 {
            let d = (sa[c] as f64 - sb[c] as f64) / 255.0;
            mse_srgb += d * d / 3.0;
        }
    }
    mse_srgb /= TOTAL_PIXELS as f64;
    mse_lin /= TOTAL_PIXELS as f64;

    let psnr = if mse_srgb > 1e-12 {
        -10.0 * mse_srgb.log10()
    } else {
        99.0
    };
    let energy_drift_pct = if sum_lum_ref > 1e-9 {
        ((sum_lum_test - sum_lum_ref) / sum_lum_ref) * 100.0
    } else {
        0.0
    };

    let mut max_tile_rmse = 0.0f64;
    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let mut tmse = 0.0f64;
            for ly in 0..TILE_H {
                let py = ty * TILE_H + ly;
                for lx in 0..TILE_W {
                    let px = tx * TILE_W + lx;
                    let idx = py * WIDTH + px;
                    let dr = (test[idx].x - reference[idx].x) as f64;
                    let dg = (test[idx].y - reference[idx].y) as f64;
                    let db = (test[idx].z - reference[idx].z) as f64;
                    tmse += (dr * dr + dg * dg + db * db) / 3.0;
                }
            }
            let trmse = (tmse / PIXELS_PER_TILE as f64).sqrt();
            if trmse > max_tile_rmse {
                max_tile_rmse = trmse;
            }
        }
    }

    FrameErrorStats {
        psnr_aces_srgb_db: psnr,
        rmse_linear: mse_lin.sqrt(),
        energy_drift_pct,
        max_tile_rmse_linear: max_tile_rmse,
    }
}

fn to_srgb_image(rgb: &[Vec3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(TOTAL_PIXELS * 3);
    for &p in rgb {
        let b = tonemap_aces_srgb(p, EXPOSURE);
        out.extend_from_slice(&b);
    }
    out
}

fn render_heatmap_image(spp_per_tile: &[u32], scale: usize) -> (u32, u32, Vec<u8>) {
    let ow = WIDTH * scale;
    let oh = HEIGHT * scale;
    let tile_pw = TILE_W * scale;
    let tile_ph = TILE_H * scale;
    let mut out = vec![0u8; ow * oh * 3];

    for ty in 0..TILES_Y {
        for tx in 0..TILES_X {
            let spp = spp_per_tile[ty * TILES_X + tx];
            let norm = ((spp as f32 - 1.0) / (MAX_SPP as f32 - 1.0)).clamp(0.0, 1.0);
            let col = inferno(norm);
            for py in 0..tile_ph {
                for px in 0..tile_pw {
                    let gx = tx * tile_pw + px;
                    let gy = ty * tile_ph + py;
                    let dst = (gy * ow + gx) * 3;
                    if px == 0 || py == 0 {
                        out[dst] = (col[0] as u16 / 3) as u8;
                        out[dst + 1] = (col[1] as u16 / 3) as u8;
                        out[dst + 2] = (col[2] as u16 / 3) as u8;
                    } else {
                        out[dst] = col[0];
                        out[dst + 1] = col[1];
                        out[dst + 2] = col[2];
                    }
                }
            }
        }
    }

    let bar_h = 10;
    let bar_y0 = oh - bar_h - 4;
    let bar_x0 = 16;
    let bar_x1 = ow - 16;
    for y in (bar_y0 - 2)..(bar_y0 + bar_h + 2) {
        for x in (bar_x0 - 2)..(bar_x1 + 2) {
            let dst = (y * ow + x) * 3;
            out[dst] = 12;
            out[dst + 1] = 12;
            out[dst + 2] = 16;
        }
    }
    for x in bar_x0..bar_x1 {
        let t = (x - bar_x0) as f32 / (bar_x1 - bar_x0 - 1) as f32;
        let col = inferno(t);
        for y in bar_y0..(bar_y0 + bar_h) {
            let dst = (y * ow + x) * 3;
            out[dst] = col[0];
            out[dst + 1] = col[1];
            out[dst + 2] = col[2];
        }
    }
    (ow as u32, oh as u32, out)
}

fn agg_summary(
    renders: &[FrameRender],
    errs: &[FrameErrorStats],
    ref_total_rays_16: u64,
) -> (f64, u64, f64, f64, f64, f64, f64, f64, f64) {
    let total_rays: u64 = renders.iter().map(|r| r.total_rays).sum();
    let avg_spp = total_rays as f64 / (NUM_FRAMES * TOTAL_PIXELS) as f64;
    let ray_red = ref_total_rays_16 as f64 / total_rays.max(1) as f64;
    let ms_per_frame = renders.iter().map(|r| r.ms).sum::<f64>() / NUM_FRAMES as f64;
    let pred_ms = renders.iter().map(|r| r.predictor_ms).sum::<f64>() / NUM_FRAMES as f64;
    let psnr = errs.iter().map(|e| e.psnr_aces_srgb_db).sum::<f64>() / NUM_FRAMES as f64;
    let rmse = errs.iter().map(|e| e.rmse_linear).sum::<f64>() / NUM_FRAMES as f64;
    let drift = errs.iter().map(|e| e.energy_drift_pct).sum::<f64>() / NUM_FRAMES as f64;
    let max_tile = errs
        .iter()
        .map(|e| e.max_tile_rmse_linear)
        .fold(0.0f64, f64::max);
    (avg_spp, total_rays, ray_red, ms_per_frame, psnr, rmse, drift, max_tile, pred_ms)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let Some(out_dir) = parse_out_dir_from(env::args().skip(1))? else {
        return Ok(());
    };
    ensure_out_dir(&out_dir)?;

    let num_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let wall_t0 = Instant::now();
    let scene = Scene::build_cornell();
    let mut predictor = RayJepaPredictor::new(NUM_TILES);

    let mut ref32_frames = Vec::with_capacity(NUM_FRAMES);
    let mut u16_frames = Vec::with_capacity(NUM_FRAMES);
    let mut u4_frames = Vec::with_capacity(NUM_FRAMES);
    let mut umat_frames = Vec::with_capacity(NUM_FRAMES);
    let mut adap_frames = Vec::with_capacity(NUM_FRAMES);

    let mut ref32_errs = Vec::with_capacity(NUM_FRAMES);
    let mut u16_errs = Vec::with_capacity(NUM_FRAMES);
    let mut u4_errs = Vec::with_capacity(NUM_FRAMES);
    let mut umat_errs = Vec::with_capacity(NUM_FRAMES);
    let mut adap_errs = Vec::with_capacity(NUM_FRAMES);

    for f in 0..NUM_FRAMES {
        let state = Scene::frame_state(f, WIDTH, HEIGHT);
        let r32 = render_uniform(&scene, &state, 32, REF_STREAM_OFFSET, num_threads);
        let r16 = render_uniform(&scene, &state, 16, 0, num_threads);
        let r4 = render_uniform(&scene, &state, 4, 0, num_threads);
        let ra = render_adaptive(&scene, &state, &mut predictor, num_threads);
        // True exact-ray-matched stratified uniform pass (zero fake 1/N ACES scaling!).
        let rm = render_uniform_exact_budget(&scene, &state, ra.total_rays, 0, num_threads);

        ref32_errs.push(FrameErrorStats {
            psnr_aces_srgb_db: 99.0,
            rmse_linear: 0.0,
            energy_drift_pct: 0.0,
            max_tile_rmse_linear: 0.0,
        });
        u16_errs.push(compare_to_ref(&r16.rgb, &r32.rgb));
        u4_errs.push(compare_to_ref(&r4.rgb, &r32.rgb));
        umat_errs.push(compare_to_ref(&rm.rgb, &r32.rgb));
        adap_errs.push(compare_to_ref(&ra.rgb, &r32.rgb));

        ref32_frames.push(r32);
        u16_frames.push(r16);
        u4_frames.push(r4);
        umat_frames.push(rm);
        adap_frames.push(ra);
    }

    // Export Frame 8 (light pulse surge) visual proof PNGs.
    let (w_out, h_out, p_ref) = upscale_nn(WIDTH, HEIGHT, &to_srgb_image(&ref32_frames[PULSE_FRAME].rgb), UPSCALE);
    let (_, _, p_u4) = upscale_nn(WIDTH, HEIGHT, &to_srgb_image(&u4_frames[PULSE_FRAME].rgb), UPSCALE);
    let (_, _, p_ad) = upscale_nn(WIDTH, HEIGHT, &to_srgb_image(&adap_frames[PULSE_FRAME].rgb), UPSCALE);
    let (hw, hh, p_hm) = render_heatmap_image(&adap_frames[PULSE_FRAME].spp_per_tile, UPSCALE);

    write_rgb8_png(out_dir.join("ray_jepa_ref32.png"), w_out, h_out, &p_ref)
        .map_err(|e| format!("failed to write ray_jepa_ref32.png: {e}"))?;
    write_rgb8_png(out_dir.join("ray_jepa_uniform4.png"), w_out, h_out, &p_u4)
        .map_err(|e| format!("failed to write ray_jepa_uniform4.png: {e}"))?;
    write_rgb8_png(out_dir.join("ray_jepa_adaptive.png"), w_out, h_out, &p_ad)
        .map_err(|e| format!("failed to write ray_jepa_adaptive.png: {e}"))?;
    write_rgb8_png(out_dir.join("ray_jepa_heatmap.png"), hw, hh, &p_hm)
        .map_err(|e| format!("failed to write ray_jepa_heatmap.png: {e}"))?;

    let u16_total_rays: u64 = u16_frames.iter().map(|r| r.total_rays).sum();
    let s_ref = agg_summary(&ref32_frames, &ref32_errs, u16_total_rays);
    let s_u16 = agg_summary(&u16_frames, &u16_errs, u16_total_rays);
    let s_u4 = agg_summary(&u4_frames, &u4_errs, u16_total_rays);
    let s_um = agg_summary(&umat_frames, &umat_errs, u16_total_rays);
    let s_ad = agg_summary(&adap_frames, &adap_errs, u16_total_rays);

    // Real measured matched-SPP comparison (zero analytical 1/N ACES scaling!).
    let equal_budget_gain_db = s_ad.4 - s_um.4;
    let f8_ad_spp = adap_frames[PULSE_FRAME].total_rays as f64 / TOTAL_PIXELS as f64;
    let f8_gain_db = adap_errs[PULSE_FRAME].psnr_aces_srgb_db - umat_errs[PULSE_FRAME].psnr_aces_srgb_db;
    let f9_ad_spp = adap_frames[9].total_rays as f64 / TOTAL_PIXELS as f64;

    let pulse_surge_events_total: usize = adap_frames.iter().map(|r| r.pulse_surge_events).sum();
    let pulse_decay_events_total: usize = adap_frames.iter().map(|r| r.pulse_decay_events).sum();

    let total_wall_s = wall_t0.elapsed().as_secs_f64();
    let host_arch = std::env::consts::ARCH;
    let opt_level = if !cfg!(debug_assertions) { "3" } else { "0" };
    let energy_mj = s_ad.3 * HOST_PROXY_WATTS;

    // Serialize JSON cleanly with zero external crates.
    let mut json = String::with_capacity(20_480);
    json.push_str("{\n");
    json.push_str("  \"name\": \"ray-jepa-bench\",\n");
    json.push_str(&format!("  \"host_arch\": \"{host_arch}\",\n"));
    json.push_str("  \"target_arch\": \"x86_64\",\n");
    json.push_str(&format!("  \"opt_level\": \"{opt_level}\",\n"));
    json.push_str("  \"black_box\": true,\n");
    json.push_str(&format!("  \"ms_per_frame\": {:.3},\n", s_ad.3));
    json.push_str(&format!("  \"psnr_db\": {:.4},\n", s_ad.4));
    json.push_str(&format!("  \"energy_mj\": {energy_mj:.3},\n"));
    json.push_str("  \"energy_mj_is_analytical_proxy\": true,\n");
    json.push_str(&format!(
        "  \"energy_mj_proxy_model\": \"ANALYTICAL_HOST_PROXY ({HOST_PROXY_WATTS:.1} W * adaptive ms_per_frame; NOT measured hardware energy)\",\n"
    ));
    json.push_str(&format!("  \"threads\": {num_threads},\n"));
    json.push_str("  \"host_prototype_only\": true,\n");
    json.push_str("  \"note\": \"Pure-Rust CPU reference path tracer prototype on host CPU; NOT an RTX 3070 GPU measurement. energy_mj is an analytical host proxy (15.0 W * ms_per_frame).\",\n");
    json.push_str(&format!("  \"resolution\": [{WIDTH}, {HEIGHT}],\n"));
    json.push_str(&format!("  \"tile_grid\": [{TILES_X}, {TILES_Y}],\n"));
    json.push_str(&format!("  \"tile_size\": [{TILE_W}, {TILE_H}],\n"));
    json.push_str(&format!("  \"png_output_resolution\": [{w_out}, {h_out}],\n"));
    json.push_str(&format!("  \"num_frames\": {NUM_FRAMES},\n"));
    json.push_str(&format!("  \"pulse_frame\": {PULSE_FRAME},\n"));
    json.push_str(&format!("  \"pulse_surge_events_total\": {pulse_surge_events_total},\n"));
    json.push_str(&format!("  \"pulse_decay_events_total\": {pulse_decay_events_total},\n"));
    json.push_str("  \"psnr_space\": \"aces_srgb_peak_1.0\",\n");
    json.push_str("  \"allocator_mode\": \"unbiased_prior_t_minus_1_plus_gbuffer_geometry\",\n");
    json.push_str(&format!("  \"ref_stream_offset\": {REF_STREAM_OFFSET},\n"));
    json.push_str("  \"ref_uncorrelated_from_candidates\": true,\n");
    json.push_str(&format!("  \"total_wall_seconds\": {total_wall_s:.4},\n"));

    let write_mode = |buf: &mut String, key: &str, s: (f64, u64, f64, f64, f64, f64, f64, f64, f64), comma: bool| {
        buf.push_str(&format!("    \"{key}\": {{\n"));
        buf.push_str(&format!("      \"avg_spp\": {:.4},\n", s.0));
        buf.push_str(&format!("      \"total_rays\": {},\n", s.1));
        buf.push_str(&format!("      \"ray_reduction_vs_16spp\": {:.4},\n", s.2));
        buf.push_str(&format!("      \"ms_per_frame\": {:.3},\n", s.3));
        buf.push_str(&format!("      \"psnr_db_vs_ref32\": {:.4},\n", s.4));
        buf.push_str(&format!("      \"rmse_vs_ref32\": {:.6},\n", s.5));
        buf.push_str(&format!("      \"energy_drift_pct\": {:.4},\n", s.6));
        buf.push_str(&format!("      \"max_tile_rmse\": {:.6},\n", s.7));
        buf.push_str(&format!("      \"predictor_overhead_ms\": {:.4}\n", s.8));
        buf.push_str(if comma { "    },\n" } else { "    }\n" });
    };

    json.push_str("  \"modes\": {\n");
    write_mode(&mut json, "uniform_32", s_ref, true);
    write_mode(&mut json, "uniform_16", s_u16, true);
    write_mode(&mut json, "uniform_4", s_u4, true);
    write_mode(&mut json, "uniform_matched", s_um, true);
    write_mode(&mut json, "ray_jepa_adaptive", s_ad, false);
    json.push_str("  },\n");

    json.push_str("  \"equal_budget_check\": {\n");
    json.push_str("    \"method\": \"exact_rendered_stratified_floor_ceil_per_frame_ray_match\",\n");
    json.push_str(&format!("    \"adaptive_avg_spp\": {:.4},\n", s_ad.0));
    json.push_str(&format!("    \"uniform_matched_avg_spp\": {:.4},\n", s_um.0));
    json.push_str(&format!("    \"uniform_matched_total_rays\": {},\n", s_um.1));
    json.push_str(&format!("    \"adaptive_total_rays\": {},\n", s_ad.1));
    json.push_str(&format!("    \"uniform_matched_psnr_db\": {:.4},\n", s_um.4));
    json.push_str(&format!("    \"adaptive_psnr_db\": {:.4},\n", s_ad.4));
    json.push_str(&format!("    \"adaptive_minus_equal_uniform_psnr_db\": {equal_budget_gain_db:.4},\n"));
    json.push_str(&format!("    \"frame8_adaptive_spp\": {f8_ad_spp:.4},\n"));
    json.push_str(&format!(
        "    \"frame8_uniform4_psnr_db\": {:.4},\n",
        u4_errs[PULSE_FRAME].psnr_aces_srgb_db
    ));
    json.push_str(&format!(
        "    \"frame8_uniform_matched_psnr_db\": {:.4},\n",
        umat_errs[PULSE_FRAME].psnr_aces_srgb_db
    ));
    json.push_str(&format!(
        "    \"frame8_adaptive_psnr_db\": {:.4},\n",
        adap_errs[PULSE_FRAME].psnr_aces_srgb_db
    ));
    json.push_str(&format!("    \"frame8_adaptive_minus_matched_db\": {f8_gain_db:.4},\n"));
    json.push_str(&format!("    \"frame9_adaptive_spp\": {f9_ad_spp:.4},\n"));
    json.push_str(&format!(
        "    \"frame9_uniform_matched_psnr_db\": {:.4},\n",
        umat_errs[9].psnr_aces_srgb_db
    ));
    json.push_str(&format!(
        "    \"frame9_adaptive_psnr_db\": {:.4}\n",
        adap_errs[9].psnr_aces_srgb_db
    ));
    json.push_str("  },\n");

    json.push_str("  \"per_frame\": [\n");
    for f in 0..NUM_FRAMES {
        let ra = &adap_frames[f];
        let ea = &adap_errs[f];
        let em = &umat_errs[f];
        let eu4 = &u4_errs[f];
        let eu16 = &u16_errs[f];
        let f_spp = ra.total_rays as f64 / TOTAL_PIXELS as f64;
        let pulse_events = ra.pulse_surge_events + ra.pulse_decay_events;
        let comma = if f + 1 < NUM_FRAMES { "," } else { "" };
        json.push_str(&format!(
            "    {{\"frame\": {f}, \"is_pulse\": {}, \"pulse_phase\": \"{}\", \"adaptive_avg_spp\": {f_spp:.3}, \"mean_surprise\": {:.4}, \"max_surprise\": {:.4}, \"static_1spp_tiles\": {}, \"high_spp_tiles\": {}, \"blind_spot_tiles\": {}, \"clamped_events\": {}, \"firefly_events\": {}, \"disocclusion_events\": {}, \"energy_drift_events\": {}, \"pulse_surge_events\": {}, \"pulse_decay_events\": {}, \"pulse_events\": {}, \"adaptive_ms\": {:.3}, \"predictor_ms\": {:.4}, \"adaptive_psnr_db\": {:.4}, \"uniform_matched_psnr_db\": {:.4}, \"uniform4_psnr_db\": {:.4}, \"uniform16_psnr_db\": {:.4}, \"adaptive_rmse\": {:.6}, \"uniform_matched_rmse\": {:.6}, \"uniform4_rmse\": {:.6}, \"adaptive_energy_drift_pct\": {:.4}, \"uniform_matched_energy_drift_pct\": {:.4}, \"adaptive_max_tile_rmse\": {:.6}}}{comma}\n",
            ra.pulse_phase == LightPulseKind::Surge,
            ra.pulse_phase.as_str(),
            ra.mean_surprise,
            ra.max_surprise,
            ra.static_1spp_tiles,
            ra.high_spp_tiles,
            ra.blind_spot_tiles,
            ra.clamped_events,
            ra.firefly_events,
            ra.disocclusion_events,
            ra.energy_drift_events,
            ra.pulse_surge_events,
            ra.pulse_decay_events,
            pulse_events,
            ra.ms,
            ra.predictor_ms,
            ea.psnr_aces_srgb_db,
            em.psnr_aces_srgb_db,
            eu4.psnr_aces_srgb_db,
            eu16.psnr_aces_srgb_db,
            ea.rmse_linear,
            em.rmse_linear,
            eu4.rmse_linear,
            ea.energy_drift_pct,
            em.energy_drift_pct,
            ea.max_tile_rmse_linear
        ));
    }
    json.push_str("  ],\n");

    // Emit real SurpriseEvent-compatible telemetry for frame 8 pulse surge peak.
    json.push_str("  \"frame8_surprise_events\": [\n");
    let evs = &adap_frames[PULSE_FRAME].telemetry_sample;
    for (i, ev) in evs.iter().enumerate() {
        let comma = if i + 1 < evs.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"epoch\": {}, \"domain\": {}, \"tile_or_id\": {}, \"surprise_q16\": {}, \"energy_budget\": {}, \"confidence_q16\": {}, \"verifier_flags\": {}, \"blind_spot_mask\": {}, \"latent_hash\": \"{}\"}}{comma}\n",
            ev.epoch,
            ev.domain,
            ev.tile_or_id,
            ev.surprise_q16,
            ev.energy_budget,
            ev.confidence_q16,
            ev.verifier_flags,
            ev.blind_spot_mask,
            ev.latent_hash_hex
        ));
    }
    json.push_str("  ]\n");
    json.push_str("}\n");

    let metrics_path = out_dir.join("ray_jepa_metrics.json");
    fs::write(&metrics_path, &json)
        .map_err(|e| format!("failed to write {}: {e}", metrics_path.display()))?;

    println!("ray-jepa-bench complete in {total_wall_s:.2}s (arch={host_arch}, opt_level={opt_level}, host_prototype_only=true)");
    println!("  Uniform 32 (ref)    : avg_spp={:.2}, ms/f={:.2}", s_ref.0, s_ref.3);
    println!(
        "  Uniform 16 (base)   : avg_spp={:.2}, psnr={:.2} dB, rmse={:.5}, drift={:+.4}%, ms/f={:.2}",
        s_u16.0, s_u16.4, s_u16.5, s_u16.6, s_u16.3
    );
    println!(
        "  Uniform  4 (low)    : avg_spp={:.2}, psnr={:.2} dB, rmse={:.5}, drift={:+.4}%, ms/f={:.2}",
        s_u4.0, s_u4.4, s_u4.5, s_u4.6, s_u4.3
    );
    println!(
        "  Uniform Matched (eq): avg_spp={:.4}, rays={}, psnr={:.4} dB, rmse={:.5}, drift={:+.4}%, ms/f={:.2}",
        s_um.0, s_um.1, s_um.4, s_um.5, s_um.6, s_um.3
    );
    println!(
        "  Ray-JEPA Adaptive   : avg_spp={:.4} ({:.4}x vs 16spp), rays={}, psnr={:.4} dB, rmse={:.5}, drift={:+.4}%, max_tile_rmse={:.5}, ms/f={:.2}, pred_ms={:.3}, energy_mj(proxy)={:.2}",
        s_ad.0, s_ad.2, s_ad.1, s_ad.4, s_ad.5, s_ad.6, s_ad.7, s_ad.3, s_ad.8, energy_mj
    );
    println!(
        "  Equal-budget check  : uniform_matched@{:.4}spp={:.4} dB vs Ray-JEPA={:.4} dB (delta={:+.4} dB)",
        s_um.0, s_um.4, s_ad.4, equal_budget_gain_db
    );
    println!(
        "  Pulse surge/decay   : f8 surge={} ({:.3} spp, ad={:.4} dB vs matched={:.4} dB, d={:+.4} dB), f9 decay={} ({:.3} spp, ad={:.4} dB vs matched={:.4} dB)",
        adap_frames[PULSE_FRAME].pulse_surge_events,
        f8_ad_spp,
        adap_errs[PULSE_FRAME].psnr_aces_srgb_db,
        umat_errs[PULSE_FRAME].psnr_aces_srgb_db,
        f8_gain_db,
        adap_frames[9].pulse_decay_events,
        f9_ad_spp,
        adap_errs[9].psnr_aces_srgb_db,
        umat_errs[9].psnr_aces_srgb_db,
    );
    println!("  Wrote: {}", metrics_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_out_dir_handles_valid_and_invalid_flags() {
        assert_eq!(parse_out_dir_from(Vec::<String>::new()).unwrap(), Some(PathBuf::from("./out")));
        assert_eq!(
            parse_out_dir_from(vec!["--out-dir".into(), "/tmp/x".into()]).unwrap(),
            Some(PathBuf::from("/tmp/x"))
        );
        assert_eq!(
            parse_out_dir_from(vec!["--out-dir=/tmp/y".into()]).unwrap(),
            Some(PathBuf::from("/tmp/y"))
        );
        assert!(parse_out_dir_from(vec!["--out-dir".into()]).is_err());
        assert!(parse_out_dir_from(vec!["--out-dir=".into()]).is_err());
        assert!(parse_out_dir_from(vec!["--bogus".into()]).is_err());
    }

    #[test]
    fn ensure_out_dir_rejects_invalid_path_without_panic() {
        assert!(ensure_out_dir(Path::new("/dev/null/sub")).is_err());
    }
}
