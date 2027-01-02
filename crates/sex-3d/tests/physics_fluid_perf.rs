// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, and matched-load performance suite for `fluid.rs` and `liquid.rs`.

use sex_3d::math::Vec3;
use sex_3d::modifiers::Modifier;
use sex_3d::physics::cache::SimFrame;
use sex_3d::physics::fluid::{self, FluidFrame};
use sex_3d::physics::liquid::{self, LiquidFrame};
use sex_3d::physics::*;
use sex_3d::{primitives, Scene};
use std::hint::black_box;
use std::time::Instant;

fn empty_scene() -> Scene {
    let mut s = Scene::new();
    s.objects.clear();
    s
}

fn add_box(s: &mut Scene, name: &str, lo: Vec3, hi: Vec3, f: FluidSettings) -> usize {
    let o = s.add_mesh_object(name, primitives::cube(1.0));
    s.objects[o].transform.location = (lo + hi) * 0.5;
    s.objects[o].transform.scale = hi - lo;
    s.objects[o].modifiers.push(Modifier::Physics(PhysicsModifier::Fluid(Box::new(f))));
    o
}

fn smoke_domain(s: &mut Scene, res: i32, edit: impl FnOnce(&mut FluidSettings)) -> (usize, FluidSettings) {
    let d = s.add_mesh_object("Domain", primitives::cube(2.0));
    let mut dom = FluidSettings::new(FluidType::Domain);
    dom.domain_type = DomainType::Gas;
    dom.resolution_max = res;
    dom.use_collision_border = true;
    dom.alpha = 1.0;
    dom.beta = 1.0;
    dom.vorticity = 1.0;
    dom.cache_frame_end = 120;
    edit(&mut dom);
    s.objects[d].modifiers.push(Modifier::Physics(PhysicsModifier::Fluid(Box::new(dom.clone()))));
    (d, dom)
}

fn liquid_domain(s: &mut Scene, res: i32, edit: impl FnOnce(&mut FluidSettings)) -> (usize, FluidSettings) {
    let d = s.add_mesh_object("Domain", primitives::cube(2.0));
    s.objects[d].transform.scale = Vec3::new(1.0, 0.5, 0.75);
    let mut dom = FluidSettings::new(FluidType::Domain);
    dom.domain_type = DomainType::Liquid;
    dom.resolution_max = res;
    dom.use_collision_border_front = true;
    dom.use_collision_border_back = true;
    dom.use_collision_border_left = true;
    dom.use_collision_border_right = true;
    dom.use_collision_border_top = true;
    dom.use_collision_border_bottom = true;
    dom.cache_frame_end = 120;
    edit(&mut dom);
    s.objects[d].modifiers.push(Modifier::Physics(PhysicsModifier::Fluid(Box::new(dom.clone()))));
    (d, dom)
}

fn liquid_flow(behavior: FlowBehavior) -> FluidSettings {
    let mut f = FluidSettings::new(FluidType::Flow);
    f.flow_type = FlowType::Liquid;
    f.flow_behavior = behavior;
    f.surface_distance = 0.0;
    f
}

fn build_smoke_fire_scene(res: i32, closed_border: bool, with_obstacle: bool, adaptive: bool) -> (Scene, usize, FluidSettings) {
    let mut s = empty_scene();
    let (d, dom) = smoke_domain(&mut s, res, |f| {
        f.use_collision_border = closed_border;
        f.use_adaptive_timesteps = adaptive;
        f.timesteps_min = 1;
        f.timesteps_max = 4;
        f.vorticity = 1.2;
        f.flame_vorticity = 0.5;
        f.use_dissolve_smoke = true;
        f.dissolve_speed = 40.0;
    });

    let mut fl = FluidSettings::new(FluidType::Flow);
    fl.flow_type = FlowType::Both;
    fl.flow_behavior = FlowBehavior::Inflow;
    fl.density = 1.0;
    fl.fuel_amount = 1.0;
    fl.temperature = 1.5;
    fl.use_initial_velocity = true;
    fl.velocity_coord = [0.2, 0.0, 1.2];
    fl.velocity_factor = 1.0;
    add_box(&mut s, "Burner", Vec3::new(-0.35, -0.35, -0.8), Vec3::new(0.35, 0.35, -0.4), fl);

    if with_obstacle {
        let mut ef = FluidSettings::new(FluidType::Effector);
        ef.use_effector = true;
        add_box(&mut s, "Baffle", Vec3::new(-0.25, -0.5, -0.05), Vec3::new(0.25, 0.5, 0.2), ef);
    }

    (s, d, dom)
}

fn build_liquid_dam_scene(res: i32, method: SimulationMethod, surface_tension: f32, viscosity: f32, with_obstacle: bool, adaptive: bool) -> (Scene, usize, FluidSettings) {
    let mut s = empty_scene();
    let (d, dom) = liquid_domain(&mut s, res, |f| {
        f.simulation_method = method;
        f.use_adaptive_timesteps = adaptive;
        f.timesteps_min = 1;
        f.timesteps_max = 4;
        if surface_tension > 0.0 {
            f.use_diffusion = true;
            f.surface_tension = surface_tension;
        }
        if viscosity > 0.0 {
            f.use_viscosity = true;
            f.viscosity_value = viscosity;
        }
        f.use_flip_particles = true;
    });
    add_box(&mut s, "Column", Vec3::new(-1.0, -0.5, -0.75), Vec3::new(-0.45, 0.5, 0.25), liquid_flow(FlowBehavior::Geometry));
    if with_obstacle {
        let mut ef = FluidSettings::new(FluidType::Effector);
        ef.effector_type = EffectorType::Collision;
        add_box(&mut s, "Pillar", Vec3::new(0.05, -0.2, -0.75), Vec3::new(0.3, 0.2, 0.4), ef);
    }
    (s, d, dom)
}

fn step_fluid_frames(s: &mut Scene, d: usize, dom: &FluidSettings, frames: usize) -> FluidFrame {
    s.frame_current = 1;
    let mut cur = fluid::initial(s, d, dom).expect("fluid initial");
    for f in 2..=frames {
        s.frame_current = f as i32;
        cur = fluid::step(s, d, dom, &cur).expect("fluid step");
    }
    cur
}

fn step_liquid_frames(s: &mut Scene, d: usize, dom: &FluidSettings, frames: usize) -> LiquidFrame {
    s.frame_current = 1;
    let mut cur = liquid::initial(s, d, dom).expect("liquid initial");
    for f in 2..=frames {
        s.frame_current = f as i32;
        cur = liquid::step(s, d, dom, &cur).expect("liquid step");
    }
    cur
}

fn fluid_summary(f: &FluidFrame, dom: &FluidSettings) -> (f64, f64, f64, f64, f32) {
    let st = f.state.as_ref().expect("state");
    let sum_d: f64 = st.density.iter().map(|&x| x as f64).sum();
    let sum_h: f64 = st.heat.iter().map(|&x| x as f64).sum();
    let sum_fl: f64 = st.flame.iter().map(|&x| x as f64).sum();
    let ke: f64 = st.u.iter().chain(&st.v).chain(&st.w).map(|&x| (x as f64) * (x as f64)).sum();
    let div = fluid::test_divergence(f, dom);
    (sum_d, sum_h, sum_fl, ke, div)
}

fn liquid_summary(f: &LiquidFrame) -> (usize, f32, Vec3, f64, usize) {
    let st = f.state.as_ref().expect("state");
    let n = st.pos.len().max(1) as f64;
    let mut com = [0.0f64; 3];
    let mut ke = 0.0f64;
    for (p, v) in st.pos.iter().zip(&st.vel) {
        com[0] += p.x as f64;
        com[1] += p.y as f64;
        com[2] += p.z as f64;
        ke += v.length_squared() as f64;
    }
    (
        f.count,
        f.volume(),
        Vec3::new((com[0] / n) as f32, (com[1] / n) as f32, (com[2] / n) as f32),
        ke,
        f.mesh.faces.len(),
    )
}

// ---------------------------------------------------------------------------
// Edge-case & parity tests

#[test]
fn fluid_empty_domain_is_stable() {
    let mut s = empty_scene();
    let (d, dom) = smoke_domain(&mut s, 12, |_| {});
    let f = step_fluid_frames(&mut s, d, &dom, 4);
    assert_eq!(f.total_density(), 0.0);
    assert!(f.flame.is_none());
    assert_eq!(fluid::test_divergence(&f, &dom), 0.0);
}

#[test]
fn liquid_empty_domain_is_stable() {
    let mut s = empty_scene();
    let (d, dom) = liquid_domain(&mut s, 12, |_| {});
    let f = step_liquid_frames(&mut s, d, &dom, 4);
    assert_eq!(f.count, 0);
    assert_eq!(f.volume(), 0.0);
    assert!(f.mesh.faces.is_empty());
}

#[test]
fn fluid_smoke_fire_closed_obstacle_adaptive() {
    let (mut s, d, dom) = build_smoke_fire_scene(16, true, true, true);
    let f = step_fluid_frames(&mut s, d, &dom, 8);
    let (sum_d, sum_h, sum_fl, ke, div) = fluid_summary(&f, &dom);
    assert!(sum_d > 10.0 && sum_d.is_finite(), "sum_d={sum_d}");
    assert!(sum_h > 10.0 && sum_h.is_finite(), "sum_h={sum_h}");
    assert!(sum_fl > 0.0 && sum_fl.is_finite(), "sum_fl={sum_fl}");
    assert!(ke > 0.0 && ke.is_finite(), "ke={ke}");
    // Obstacle cells are zeroed so test_divergence checks non-obstacle divergence; verify finite & bounded.
    assert!(div.is_finite() && div < 25.0, "div={div}");
}

#[test]
fn fluid_smoke_open_border_no_obstacle_divergence_free() {
    let (mut s, d, dom) = build_smoke_fire_scene(16, false, false, true);
    let f = step_fluid_frames(&mut s, d, &dom, 8);
    let (sum_d, sum_h, sum_fl, ke, div) = fluid_summary(&f, &dom);
    assert!(sum_d > 10.0 && sum_d.is_finite(), "sum_d={sum_d}");
    assert!(sum_h > 10.0 && sum_h.is_finite(), "sum_h={sum_h}");
    assert!(sum_fl > 0.0 && sum_fl.is_finite(), "sum_fl={sum_fl}");
    assert!(ke > 0.0 && ke.is_finite(), "ke={ke}");
    assert!(div < 5e-2, "open border divergence too high: {div}");
}

#[test]
fn fluid_outflow_and_log_dissolve() {
    let mut s = empty_scene();
    let (d, dom) = smoke_domain(&mut s, 14, |f| {
        f.use_dissolve_smoke = true;
        f.use_dissolve_smoke_log = true;
        f.dissolve_speed = 10.0;
        f.use_adaptive_timesteps = false;
        f.timesteps_min = 2;
    });
    let mut fl = FluidSettings::new(FluidType::Flow);
    fl.flow_type = FlowType::Smoke;
    fl.flow_behavior = FlowBehavior::Geometry;
    add_box(&mut s, "Cloud", Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5), fl);
    let mut out = FluidSettings::new(FluidType::Flow);
    out.flow_type = FlowType::Smoke;
    out.flow_behavior = FlowBehavior::Outflow;
    add_box(&mut s, "Drain", Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.8, 0.5, 0.8), out);
    let f1 = step_fluid_frames(&mut s, d, &dom, 1);
    let f6 = step_fluid_frames(&mut s, d, &dom, 6);
    assert!(f1.total_density() > 0.0);
    assert!(f6.total_density() < f1.total_density());
    assert!(fluid::test_divergence(&f6, &dom) < 2e-2);
}

#[test]
fn liquid_flip_apic_surface_tension_viscosity_obstacle() {
    // FLIP closed box with obstacle & adaptive timesteps
    let (mut s1, d1, dom1) = build_liquid_dam_scene(16, SimulationMethod::Flip, 0.0, 0.0, true, true);
    let f1_init = step_liquid_frames(&mut s1, d1, &dom1, 1);
    let f1_end = step_liquid_frames(&mut s1, d1, &dom1, 8);
    assert_eq!(f1_init.count, f1_end.count, "closed box keeps all particles");
    assert!((f1_end.volume() - f1_init.volume()).abs() / f1_init.volume() < 0.08);

    // APIC with surface tension + viscosity + fixed timesteps
    let (mut s2, d2, dom2) = build_liquid_dam_scene(14, SimulationMethod::Apic, 0.05, 0.25, false, false);
    let f2_init = step_liquid_frames(&mut s2, d2, &dom2, 1);
    let f2_end = step_liquid_frames(&mut s2, d2, &dom2, 6);
    assert_eq!(f2_init.count, f2_end.count);
    assert!(f2_end.mesh.faces.len() > 20);
    let (_, _, com, ke, _) = liquid_summary(&f2_end);
    assert!(com.x.is_finite() && com.y.is_finite() && com.z.is_finite() && ke.is_finite());
}

#[test]
fn liquid_thread_determinism_with_surface_tension_and_viscosity() {
    let run = |threads: usize, method: SimulationMethod| {
        liquid::set_threads(threads);
        let (mut s, d, dom) = build_liquid_dam_scene(24, method, 0.04, 0.15, true, true);
        let fr = step_liquid_frames(&mut s, d, &dom, 4);
        liquid::set_threads(0);
        let st = fr.state.as_ref().unwrap();
        let mut bits: Vec<u32> = st.pos.iter().flat_map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).collect();
        bits.extend(st.vel.iter().flat_map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]));
        bits.extend(fr.mesh.positions.iter().flat_map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]));
        (fr.count, bits)
    };
    let (c1, b1) = run(1, SimulationMethod::Flip);
    let (c4, b4) = run(4, SimulationMethod::Flip);
    assert!(c1 > 2000);
    assert_eq!(c1, c4);
    assert_eq!(b1, b4, "FLIP 1 vs 4 threads must be bit-identical");

    let (ac1, ab1) = run(1, SimulationMethod::Apic);
    let (ac3, ab3) = run(3, SimulationMethod::Apic);
    assert_eq!(ac1, ac3);
    assert_eq!(ab1, ab3, "APIC 1 vs 3 threads must be bit-identical");
}

#[test]
fn numerical_parity_signatures() {
    let assert_rel = |label: &str, got: f64, expected: f64, rel_tol: f64| {
        let rel = (got - expected).abs() / expected.abs().max(1e-9);
        assert!(rel <= rel_tol, "{label}: got={got:.6} expected={expected:.6} rel={rel:.3e} > {rel_tol:.3e}");
    };

    // Smoke + fire closed border without obstacle (golden reference from origin/master)
    let (mut sf, df, domf) = build_smoke_fire_scene(16, true, false, true);
    let ff = step_fluid_frames(&mut sf, df, &domf, 6);
    let (sum_d, sum_h, sum_fl, ke_f, div_f) = fluid_summary(&ff, &domf);
    eprintln!("PARITY fluid_smoke_fire_16: sum_d={sum_d:.6} sum_h={sum_h:.6} sum_fl={sum_fl:.6} ke={ke_f:.6} div={div_f:.6}");
    assert_rel("fluid_smoke_fire_16.sum_d", sum_d, 521.838402, 1e-4);
    assert_rel("fluid_smoke_fire_16.sum_h", sum_h, 1525.669963, 1e-4);
    assert_rel("fluid_smoke_fire_16.sum_fl", sum_fl, 554.099068, 1e-4);
    assert_rel("fluid_smoke_fire_16.ke", ke_f, 5643.994932, 1e-4);
    assert!(div_f < 2e-2, "div_f={div_f}");

    // Smoke open border with obstacle (golden reference from origin/master)
    let (mut so, do_, domo) = build_smoke_fire_scene(16, false, true, false);
    let fo = step_fluid_frames(&mut so, do_, &domo, 6);
    let (od, oh, ofl, oke, _odiv) = fluid_summary(&fo, &domo);
    eprintln!("PARITY fluid_open_obs_16: sum_d={od:.6} sum_h={oh:.6} sum_fl={ofl:.6} ke={oke:.6}");
    assert_rel("fluid_open_obs_16.sum_d", od, 711.076758, 1e-4);
    assert_rel("fluid_open_obs_16.sum_h", oh, 2280.780124, 1e-4);
    assert_rel("fluid_open_obs_16.sum_fl", ofl, 714.909911, 1e-4);
    assert_rel("fluid_open_obs_16.ke", oke, 16752.811692, 1e-4);

    // Liquid FLIP dam break with obstacle (golden reference from origin/master)
    let (mut sl, dl, doml) = build_liquid_dam_scene(18, SimulationMethod::Flip, 0.0, 0.0, true, true);
    let fl = step_liquid_frames(&mut sl, dl, &doml, 6);
    let (cnt_l, vol_l, com_l, ke_l, faces_l) = liquid_summary(&fl);
    eprintln!(
        "PARITY liquid_flip_obs_18: count={cnt_l} vol={vol_l:.6} com=({:.6},{:.6},{:.6}) ke={ke_l:.6} faces={faces_l}",
        com_l.x, com_l.y, com_l.z
    );
    assert_eq!(cnt_l, 3240);
    assert_rel("liquid_flip_obs_18.vol", vol_l as f64, 0.556889, 1e-4);
    assert!((com_l - Vec3::new(3.219058, 4.500377, 3.291104)).length() < 1e-4, "com_l={com_l:?}");
    assert_rel("liquid_flip_obs_18.ke", ke_l, 6458.229882, 1e-4);
    assert_eq!(faces_l, 3224);

    // Liquid APIC with surface tension + viscosity (golden reference from origin/master)
    let (mut sa, da, doma) = build_liquid_dam_scene(16, SimulationMethod::Apic, 0.05, 0.2, false, true);
    let fa = step_liquid_frames(&mut sa, da, &doma, 6);
    let (cnt_a, vol_a, com_a, ke_a, faces_a) = liquid_summary(&fa);
    eprintln!(
        "PARITY liquid_apic_st_visc_16: count={cnt_a} vol={vol_a:.6} com=({:.6},{:.6},{:.6}) ke={ke_a:.6} faces={faces_a}",
        com_a.x, com_a.y, com_a.z
    );
    assert_eq!(cnt_a, 2048);
    assert_rel("liquid_apic_st_visc_16.vol", vol_a as f64, 0.500412, 1e-4);
    assert!((com_a - Vec3::new(2.600405, 4.000207, 2.889447)).length() < 1e-4, "com_a={com_a:?}");
    assert_rel("liquid_apic_st_visc_16.ke", ke_a, 3939.983173, 1e-4);
    assert_eq!(faces_a, 2412);

    // Verify scene update cache integration still works cleanly.
    let mut sc = empty_scene();
    smoke_domain(&mut sc, 12, |_| {});
    let mut fl_s = FluidSettings::new(FluidType::Flow);
    fl_s.flow_behavior = FlowBehavior::Inflow;
    add_box(&mut sc, "Emitter", Vec3::new(-0.3, -0.3, -0.6), Vec3::new(0.3, 0.3, -0.2), fl_s);
    for frame in 1..=4 {
        sc.frame_current = frame;
        update(&sc);
    }
    let cached = sc.physics.caches.exact(&fluid::key("Domain", 0), 4).expect("cached frame 4");
    assert!(matches!(&*cached, SimFrame::Fluid(fr) if fr.total_density() > 0.0));
}

// ---------------------------------------------------------------------------
// Matched-load benchmarks (run in --release with --nocapture)

fn bench_stats(name: &str, iters: usize, mut f: impl FnMut() -> f64) {
    // Warmup
    black_box(f());
    let mut times_ms = Vec::with_capacity(iters);
    let mut acc = 0.0f64;
    for _ in 0..iters {
        let t0 = Instant::now();
        acc += black_box(f());
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    black_box(acc);
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let min = times_ms[0];
    let p50 = times_ms[times_ms.len() / 2];
    let p99 = times_ms[(times_ms.len() * 99) / 100];
    eprintln!("BENCH {name:<36} min={min:8.3}ms  p50={p50:8.3}ms  p99={p99:8.3}ms  (n={iters})");
}

#[test]
fn perf_fluid_and_liquid_benchmarks() {
    // 1. Fluid smoke+fire with obstacle & vorticity (32^3, 5 frames)
    bench_stats("fluid_smoke_fire_obs_32_5f", 7, || {
        let (mut s, d, dom) = build_smoke_fire_scene(32, true, true, true);
        let fr = step_fluid_frames(&mut s, d, &dom, 5);
        black_box(fr.total_density() as f64)
    });

    // 2. Fluid smoke open border without obstacle (36^3, 5 frames)
    bench_stats("fluid_smoke_open_36_5f", 7, || {
        let (mut s, d, dom) = build_smoke_fire_scene(36, false, false, true);
        let fr = step_fluid_frames(&mut s, d, &dom, 5);
        black_box(fr.total_density() as f64)
    });

    // 3. Liquid FLIP dam break with surface mesh (res=28, 6 frames, 1 thread)
    liquid::set_threads(1);
    bench_stats("liquid_flip_dam_28_6f_1t", 5, || {
        let (mut s, d, dom) = build_liquid_dam_scene(28, SimulationMethod::Flip, 0.0, 0.0, false, true);
        let fr = step_liquid_frames(&mut s, d, &dom, 6);
        black_box(fr.volume() as f64 + fr.count as f64)
    });

    // 4. Liquid APIC with surface tension + viscosity + obstacle (res=24, 5 frames, 1 thread)
    bench_stats("liquid_apic_st_visc_24_5f_1t", 5, || {
        let (mut s, d, dom) = build_liquid_dam_scene(24, SimulationMethod::Apic, 0.05, 0.25, true, true);
        let fr = step_liquid_frames(&mut s, d, &dom, 5);
        black_box(fr.volume() as f64 + fr.count as f64)
    });

    // 5. Liquid FLIP larger parallel workload (res=40, 4 frames, default threads)
    liquid::set_threads(0);
    bench_stats("liquid_flip_dam_40_4f_mt", 5, || {
        let (mut s, d, dom) = build_liquid_dam_scene(40, SimulationMethod::Flip, 0.0, 0.0, false, true);
        let fr = step_liquid_frames(&mut s, d, &dom, 4);
        black_box(fr.volume() as f64 + fr.count as f64)
    });
}
