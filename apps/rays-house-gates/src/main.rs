// SPDX-License-Identifier: GPL-3.0-only
//! Rays House gates on SexOS: fp-engine's ray-traced renderer (`foreplay-render::rays_house`)
//! judged by its own gates (`foreplay-rays-gate`) on the GPU wgpu finds, which on the x17 is
//! the RTX through the NVK driver linked into this program.
//!
//! Gates, in order:
//! - competitive gate: proptest invariants, pre-tonemap linear-HDR parity (M1 point, emissive
//!   and opacity-mask shadows on both ray backends, M2 multi-light, M3 one bounce and the full
//!   renderer against the reference path tracer), the earn-your-keep A/B scorecard, and frame
//!   times (judged only on a real GPU);
//! - moonshot gate: moonshots 1 to 6;
//! - static-sun tier (`sun.rs`): Matsynth sun bake in M1 and M2, and casters missing from the
//!   bake shadowing baked receivers.
//!
//! First it runs a few driver probes (`probe.rs`: barriers between dispatches, shared-memory
//! halo, packing math, the denoiser frame by frame) and prints `[rayshouse.probe] ...` lines.
//!
//! Prints `[rayshouse.gate] ...` lines. Exit 0 all passed, 1 a gate failed, 10 no GPU.

mod breakdown;
mod probe;
mod sun;
#[cfg(target_os = "hermit")]
mod sexos;

use std::time::Instant;

use foreplay_rays_gate::{run_rays_house_competitive_gate, verify_moonshot_supremacy_gate, LinearHdrParityReceipt};
use foreplay_render::WgpuRenderDevice;

fn parity_line(r: &LinearHdrParityReceipt) {
    println!(
        "[rayshouse.gate] parity scene={} rmse={:.5} relmse={:.5} hdr_flip={:.4} ldr_flip={:.4} energy={:.3} fireflies={} pass={}",
        r.scene_name.replace(' ', "_"),
        r.hdr_metrics.rmse,
        r.hdr_metrics.rel_mse,
        r.hdr_flip_mean,
        r.ldr_flip_mean,
        r.hdr_metrics.energy_conservation_ratio,
        r.hdr_metrics.firefly_pixel_count,
        r.passed,
    );
}

fn run() -> i32 {
    let t0 = Instant::now();
    let rd = WgpuRenderDevice::new_or_fallback();
    if rd.device().is_none() {
        println!("[rayshouse.gate] no GPU");
        return 10;
    }
    println!(
        "[rayshouse.gate] adapter {} hw={} device ms={}",
        rd.adapter_summary(),
        rd.is_hardware_accelerated(),
        t0.elapsed().as_millis()
    );

    // Built with RH_MODE=breakdown: only measure where the frame's time goes.
    // RH_MODE=breakdown+gates: measure, then run every gate below with the new defaults.
    let mode = option_env!("RH_MODE").unwrap_or("");
    let mut breakdown_ok = true;
    if mode.starts_with("breakdown") {
        breakdown_ok = breakdown::run(&rd);
        println!(
            "[rayshouse.breakdown] {} total_ms={}",
            if breakdown_ok { "PASS" } else { "FAIL" },
            t0.elapsed().as_millis()
        );
        if mode == "breakdown" {
            return if breakdown_ok { 0 } else { 1 };
        }
    }

    let t = Instant::now();
    let probes_ok = probe::run(&rd);
    println!("[rayshouse.gate] probes ms={} pass={probes_ok}", t.elapsed().as_millis());

    let t = Instant::now();
    let c = run_rays_house_competitive_gate(&rd);
    println!(
        "[rayshouse.gate] competitive ms={} backend={:?} proptest cases={} pass={}",
        t.elapsed().as_millis(),
        c.active_ray_backend,
        c.proptest_cases_executed,
        c.proptest_passed
    );
    let p = &c.parity_report;
    for r in [
        &p.m1_point_dual_backend,
        &p.m1_point_vs_reference,
        &p.m1_emissive_dual_backend,
        &p.m1_omm_dual_backend,
        &p.m2_multi_light_dual_backend,
        &p.m2_multi_light_vs_reference,
        &p.m3_one_bounce_vs_reference,
        &p.m3_unified_pipeline_vs_reference,
    ] {
        parity_line(r);
    }
    for row in &c.scorecard.feature_ab_rows {
        println!(
            "[rayshouse.gate] ab feature={} baseline={} candidate={} gain={} pass={}",
            row.feature_name.replace(' ', "_"),
            row.baseline_metric.replace(' ', "_"),
            row.candidate_metric.replace(' ', "_"),
            row.improvement_summary.replace(' ', "_"),
            row.passed
        );
    }
    println!(
        "[rayshouse.gate] frame res={}x{} p50_ms={:.3} p95_ms={:.3} unified_p95_ms={:.3} rays_p50_ms={:.3} rays_p95_ms={:.3} m3_baseline_p95_ms={:.3} vram_mib={:.2} stream_p99_ms={:.3} settle={} real_gpu={} speed_pct={:.1}",
        c.bench_resolution[0],
        c.bench_resolution[1],
        c.p50_gpu_frame_ms,
        c.p95_gpu_frame_ms,
        c.unified_full_frame_p95_ms,
        c.rays_passes_p50_ms,
        c.rays_passes_p95_ms,
        c.m3_triangle_baseline_p95_ms,
        c.peak_resident_vram_mib,
        c.p99_streaming_ms,
        c.settle_frames,
        c.timing_measured_on_real_gpu,
        c.p95_speedup_vs_ue5_pct
    );
    println!(
        "[rayshouse.gate] competitive parity={} scorecard={} pass={}",
        p.all_passed, c.scorecard.all_passed, c.passes_competitive_gate
    );

    let t = Instant::now();
    let m = verify_moonshot_supremacy_gate(&rd);
    for r in &m.rows {
        println!(
            "[rayshouse.gate] moonshot id={} gpu={} pass={} {}",
            r.moonshot_id, r.hardware_gpu, r.passed, r.metric_summary
        );
    }
    println!("[rayshouse.gate] moonshots ms={} pass={}", t.elapsed().as_millis(), m.all_passed);

    let t = Instant::now();
    let sun_ok = sun::run(&rd);
    println!("[rayshouse.gate] sun ms={} pass={sun_ok}", t.elapsed().as_millis());

    let ok = p.all_passed
        && c.proptest_passed
        && c.scorecard.all_passed
        && c.passes_competitive_gate
        && m.all_passed
        && sun_ok
        && breakdown_ok;
    println!(
        "[rayshouse.gate] {} total_ms={}",
        if ok { "PASS" } else { "FAIL" },
        t0.elapsed().as_millis()
    );
    if ok {
        0
    } else {
        1
    }
}

fn main() {
    std::process::exit(run());
}
