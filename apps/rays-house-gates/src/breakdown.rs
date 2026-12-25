// SPDX-License-Identifier: GPL-3.0-only
//! Where a Rays House frame's time goes on this GPU (`foreplay_rays_gate::frame_breakdown`).
//!
//! SexOS's `Instant` counts whole milliseconds, so CPU times use the TSC, calibrated
//! against `Instant` over two seconds at start. Prints `[rayshouse.breakdown] ...` lines.

use std::sync::OnceLock;
use std::time::Instant;

use foreplay_rays_gate::frame_breakdown::rays_house_frame_breakdown;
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
    ok
}
