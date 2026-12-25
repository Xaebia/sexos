// SPDX-License-Identifier: GPL-3.0-only
//! Where a Rays House frame's time goes on this GPU (`foreplay_rays_gate::frame_breakdown`).
//!
//! SexOS's `Instant` counts whole milliseconds, so CPU times use the TSC, calibrated
//! against `Instant` over two seconds at start. Prints `[rayshouse.breakdown] ...` lines.

use std::sync::OnceLock;
use std::time::Instant;

use foreplay_rays_gate::frame_breakdown::{nrc_infer_ab, rays_house_frame_breakdown, shader_ab};
use foreplay_render::WgpuRenderDevice;

static TSC_PER_MS: OnceLock<f64> = OnceLock::new();

#[cfg(target_arch = "x86_64")]
fn tsc() -> u64 {
    // SAFETY: RDTSC has no preconditions on x86_64.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn calibrate() -> f64 {
    let i0 = Instant::now();
    // Start on a fresh millisecond so the whole-ms clock's rounding counts once.
    while i0.elapsed().as_millis() < 1 {}
    let i1 = Instant::now();
    let t1 = tsc();
    while i1.elapsed().as_millis() < 2000 {}
    let t2 = tsc();
    let ms = i1.elapsed().as_secs_f64() * 1000.0;
    (t2 - t1) as f64 / ms
}

fn clock_ms() -> f64 {
    tsc() as f64 / TSC_PER_MS.get().copied().unwrap_or(1.0e6)
}

pub fn run(rd: &WgpuRenderDevice) -> bool {
    let per_ms = calibrate();
    let _ = TSC_PER_MS.set(per_ms);
    println!("[rayshouse.breakdown] tsc_per_ms={per_ms:.0}");
    let mut ok = true;
    for (w, h, cubes) in [(1920, 1080, 0), (1920, 1080, 400), (1280, 720, 0)] {
        let r = rays_house_frame_breakdown(rd, w, h, 30, cubes, clock_ms);
        for l in r.lines() {
            println!("[rayshouse.breakdown] {l}");
        }
        ok &= r.marks_available && !r.rays_stages.is_empty();
    }
    // Same picture? Each shader against itself (the renderer's run-to-run noise), then the
    // new shaders against the old one.
    use foreplay_render::rays_house::pipeline::NrcInferShader as S;
    let mut noise = 0.0f64;
    for (a, b) in [
        (S::Arrayed, S::Arrayed),
        (S::Unrolled, S::Unrolled),
        (S::Arrayed, S::Unrolled),
        (S::Arrayed, S::UnrolledVec4),
    ] {
        match nrc_infer_ab(rd, 1920, 1080, 12, a, b) {
            Some(r) => {
                println!("[rayshouse.breakdown] {}", r.line());
                if a == b {
                    noise = noise.max(r.rmse);
                } else {
                    let same = r.rmse <= (2.0 * noise).max(5e-3 * r.mean);
                    println!(
                        "[rayshouse.breakdown] same_picture a={a:?} b={b:?} rmse={:.7} noise_rmse={noise:.7} pass={same}",
                        r.rmse
                    );
                    ok &= same;
                }
            }
            None => {
                println!("[rayshouse.breakdown] nrc_infer_ab a={a:?} b={b:?} did not run");
                ok = false;
            }
        }
    }
    // Denoiser U-Net with its 3x3 loops written out, against today's.
    use foreplay_render::rays_house::pipeline::RayShaderChoice;
    let a = RayShaderChoice::default();
    let b = RayShaderChoice { denoiser_unet_unrolled: true, ..a };
    for (x, y, name) in [(a, a, "unet_looped_vs_itself"), (a, b, "unet_looped_vs_unrolled")] {
        match shader_ab(rd, 1920, 1080, 12, x, y, "denoiser_unet") {
            Some(r) => {
                println!("[rayshouse.breakdown] {name} {}", r.line());
                if x != y {
                    let same = r.rmse <= (2.0 * noise).max(5e-3 * r.mean);
                    println!("[rayshouse.breakdown] same_picture {name} pass={same}");
                    ok &= same;
                }
            }
            None => {
                println!("[rayshouse.breakdown] {name} did not run");
                ok = false;
            }
        }
    }
    ok
}
