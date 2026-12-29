// SPDX-License-Identifier: GPL-3.0-only
//! Static-sun tier check (Matsynth sun-time bake inside Rays House), on the GPU wgpu finds.
//!
//! Same scene as the fp-engine tests in `rays_house::sun_time_bake`: a floor and a pillar under
//! a sun at a fixed time. For each ray backend and for M1 (direct shadow rays) and M2 (ReSTIR
//! DI) it renders the all-rays image and the baked one, and checks:
//! - `bake`: baked sun visibility on static receivers stays within 6% of shadow rays;
//! - `spawned`: a box added after the bake was attached still shadows the baked floor (the
//!   extra sun ray restricted to casters missing from the bake).
//!
//! Prints `[rayshouse.sun] ...` lines; returns true when every check passes.

use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::clustered_lighting::ClusteredLight3D;
use foreplay_render::rays_house::sun_time_bake::{triangles_from_draw_items, StaticSunBakeParams, StaticSunGrid};
use foreplay_render::rays_house::RayBackendKind;
use foreplay_render::unified_pipeline::{
    UnifiedPipelineConfig, UnifiedRayConfig, UnifiedRenderFrameInput, UnifiedSceneRenderer,
};
use foreplay_render::{HardwareDrawItem3D, PerspectiveCamera3D, WgpuRenderDevice};

const DEC: f32 = 0.2;
const HOUR: f32 = -0.9;
const W: u32 = 256;
const H: u32 = 256;

fn scene() -> Vec<HardwareDrawItem3D> {
    vec![
        HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.1, 0.0)) * Mat4::from_scale(Vec3::new(8.0, 0.2, 8.0)),
            [0.8, 0.8, 0.8, 1.0],
            0.8,
            0.0,
        ),
        HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)) * Mat4::from_scale(Vec3::new(0.6, 2.0, 0.6)),
            [0.5, 0.5, 0.55, 1.0],
            0.7,
            0.0,
        ),
    ]
}

/// One persistent renderer, one frame per entry; returns the last frame's HDR and its ms.
fn render(
    rd: &WgpuRenderDevice,
    frames: &[Vec<HardwareDrawItem3D>],
    grid: Option<&StaticSunGrid>,
    sun: Vec3,
    restir: bool,
    backend: RayBackendKind,
) -> (Vec<f32>, f64) {
    let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 8.0, 6.0), 55.0, 1.0);
    cam.look_at(Vec3::new(-1.0, 0.0, 0.0), Vec3::Y);
    let mut r = UnifiedSceneRenderer::new(Some(rd));
    if let Some(g) = grid {
        r.ray_pipeline_mut().set_static_sun_grid(g.clone(), DEC, HOUR, 0.0);
    }
    let (mut out, mut ms) = (Vec::new(), 0.0);
    for items in frames {
        let mut input = UnifiedRenderFrameInput::new(W, H, cam);
        input.draw_items = items.clone();
        input.lights = vec![ClusteredLight3D::directional((-sun).to_array(), [1.0, 0.97, 0.9], 4.0, false)];
        let mut cfg = UnifiedPipelineConfig::default();
        cfg.enable_occlusion_culling = false;
        cfg.enable_decals = false;
        cfg.enable_ssgi = false;
        cfg.enable_ssr = false;
        cfg.enable_sss = false;
        cfg.enable_volumetric_fog = false;
        cfg.enable_taa = false;
        cfg.scene.gi.ambient_energy = 0.02;
        cfg.rays = UnifiedRayConfig {
            enable_rt_shadows: !restir,
            enable_restir_di: restir,
            backend,
            ..Default::default()
        };
        input.config = cfg;
        let t = Instant::now();
        match r.capture_frame_with_blocking_readback(Some(rd), &input) {
            Ok(f) => out = f.hdr_rgba32f,
            Err(e) => {
                println!("[rayshouse.sun] render error {e:?}");
                return (Vec::new(), 0.0);
            }
        }
        ms = t.elapsed().as_secs_f64() * 1e3;
    }
    (out, ms)
}

fn rel_diff(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::INFINITY;
    }
    let luma = |img: &[f32], i: usize| 0.2126 * img[4 * i] + 0.7152 * img[4 * i + 1] + 0.0722 * img[4 * i + 2];
    let (mut d, mut s) = (0.0f64, 0.0f64);
    for i in 0..a.len() / 4 {
        d += f64::from((luma(a, i) - luma(b, i)).abs());
        s += f64::from(luma(a, i));
    }
    d / s.max(1e-9)
}

pub fn run(rd: &WgpuRenderDevice) -> bool {
    let base = scene();
    let t = Instant::now();
    let grid = StaticSunGrid::bake(&triangles_from_draw_items(&base), 0.2, StaticSunBakeParams { sky_rays: 8, ..Default::default() });
    println!(
        "[rayshouse.sun] bake ms={} cells={} kib={}",
        t.elapsed().as_millis(),
        grid.cells,
        grid.gpu_bytes() / 1024
    );
    let sun = grid.sun_dir(DEC, HOUR);
    let mut with_box = base.clone();
    with_box.push(HardwareDrawItem3D::new_cube(
        1.0,
        Mat4::from_translation(Vec3::new(-2.0, 0.6, 1.5)) * Mat4::from_scale(Vec3::new(1.0, 1.2, 1.0)),
        [0.7, 0.3, 0.3, 1.0],
        0.6,
        0.0,
    ));
    let mut backends = vec![RayBackendKind::ComputeCwbvh8];
    if rd.hardware_capabilities().has_ray_query {
        backends.push(RayBackendKind::WgpuRayQuery);
    }
    let mut ok = true;
    for backend in backends {
        for restir in [false, true] {
            let m = if restir { "m2" } else { "m1" };
            let (rays, rays_ms) = render(rd, &[base.clone()], None, sun, restir, backend);
            let (baked, baked_ms) = render(rd, &[base.clone()], Some(&grid), sun, restir, backend);
            let rel = rel_diff(&rays, &baked);
            let pass = rel > 0.0 && rel < 0.06;
            ok &= pass;
            println!(
                "[rayshouse.sun] bake backend={backend:?} path={m} rel={rel:.4} rays_ms={rays_ms:.1} baked_ms={baked_ms:.1} pass={pass}"
            );

            let (rays_box, _) = render(rd, &[with_box.clone()], None, sun, restir, backend);
            let (baked_box, _) = render(rd, &[base.clone(), with_box.clone()], Some(&grid), sun, restir, backend);
            let effect = rel_diff(&rays_box, &rays);
            let rel = rel_diff(&rays_box, &baked_box);
            let vs_no_box = rel_diff(&rays, &baked_box);
            let pass = effect > 0.02 && rel < 0.3 * effect && vs_no_box > 0.7 * effect;
            ok &= pass;
            println!(
                "[rayshouse.sun] spawned backend={backend:?} path={m} box_effect={effect:.4} rel={rel:.4} vs_no_box={vs_no_box:.4} pass={pass}"
            );
        }
    }
    ok
}
