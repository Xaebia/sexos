// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end parity, edge-case, and `--release` micro-benchmark suite for
//! EEVEE post-processing (`post.rs`) and environment probe capture/prefilter
//! (`probe.rs`).
use core::hint::black_box;
use sex_3d::math::{Mat4, Vec3};
use sex_3d::nodes::{NodeTree, TreeKind, Value};
use sex_3d::primitives;
use sex_3d::render::eevee::{render_eevee, Eevee, EeveeScene, EeveeSettings, Lens};
use sex_3d::render::RasterCamera;
use sex_3d::scene::{Camera, Image, Light, LightKind, Material, Object, ObjectData, Scene, Transform};
use std::time::{Duration, Instant};

fn node_material(build: impl FnOnce(&mut NodeTree) -> (usize, &'static str)) -> Material {
    let mut t = NodeTree::new("Shader Nodetree", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputMaterial", [300.0, 0.0]).unwrap();
    let (n, sock) = build(&mut t);
    t.link(n, sock, out, "Surface").unwrap();
    Material { node_tree: Some(t), ..Material::default() }
}

fn principled(inputs: &[(&str, Value)]) -> Material {
    let inputs: Vec<(String, Value)> = inputs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    node_material(move |t| {
        let p = t.add("ShaderNodeBsdfPrincipled", [0.0, 0.0]).unwrap();
        for (k, v) in inputs {
            t.nodes[p].set_input(&k, v);
        }
        (p, "BSDF")
    })
}

fn glossy(c: f32, rough: f32) -> Material {
    node_material(|t| {
        let g = t.add("ShaderNodeBsdfGlossy", [0.0, 0.0]).unwrap();
        t.nodes[g].set_input("Color", Value::Color([c, c, c, 1.0]));
        t.nodes[g].set_input("Roughness", Value::Float(rough));
        (g, "BSDF")
    })
}

fn emission(c: [f32; 4], strength: f32) -> Material {
    node_material(|t| {
        let e = t.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        t.nodes[e].set_input("Color", Value::Color(c));
        t.nodes[e].set_input("Strength", Value::Float(strength));
        (e, "Emission")
    })
}

fn add_camera(s: &mut Scene, eye: Vec3, target: Vec3, fov_y: f32, ortho_scale: Option<f32>) -> usize {
    let mut cam = Object::new("Camera", ObjectData::Camera(Camera { fov_y, ortho_scale, ..Camera::default() }));
    let up = if (target - eye).normalize().dot(Vec3::Z).abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    cam.transform = Transform::from_matrix(&Mat4::look_at(eye, target, up).inverse());
    let c = s.add_object(cam);
    s.active_camera = Some(c);
    c
}

fn add_sun(s: &mut Scene, from: Vec3, power: f32) {
    let mut o = Object::new("Sun", ObjectData::Light(Light { kind: LightKind::Sun, power, radius: 0.01, ..Default::default() }));
    o.transform = Transform::from_matrix(&Mat4::look_at(from, Vec3::ZERO, Vec3::Z).inverse());
    s.add_object(o);
}

fn gradient_hdri(w: u32, h: u32) -> Image {
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = 1.0 - (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let sun = if (u - 0.35).abs() < 0.04 && (v - 0.72).abs() < 0.06 { 12.0 } else { 0.0 };
            pixels.push([0.15 + 0.6 * v + sun, 0.2 + 0.4 * v + 0.1 * u + sun * 0.9, 0.35 + 0.5 * v + sun * 0.7, 1.0]);
        }
    }
    Image { name: "Env".into(), width: w, height: h, pixels }
}

fn probe_scene() -> Scene {
    let mut s = Scene::new();
    let idx = s.images.len();
    s.images.push(gradient_hdri(64, 32));
    s.world.hdri = Some(idx);
    s.world.strength = 1.0;
    let m = s.add_material(glossy(0.8, 0.2));
    let o = s.add_mesh_object("Cube", primitives::cube(1.0));
    s.objects[o].materials.push(m);
    add_camera(&mut s, Vec3::new(0.0, -4.0, 2.0), Vec3::ZERO, 0.6, None);
    s
}

fn sss_scene(radius: [f32; 3], scale: f32, ortho: bool) -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::ZERO;
    let m = s.add_material(principled(&[
        ("Base Color", Value::Color([0.9, 0.85, 0.8, 1.0])),
        ("Subsurface Weight", Value::Float(1.0)),
        ("Subsurface Radius", Value::Vector(radius)),
        ("Subsurface Scale", Value::Float(scale)),
        ("Roughness", Value::Float(1.0)),
        ("Specular IOR Level", Value::Float(0.0)),
    ]));
    let o = s.add_mesh_object("Wall", primitives::plane(8.0));
    s.objects[o].materials.push(m);
    add_sun(&mut s, Vec3::new(6.0, -2.0, 5.0), 4.0);
    add_camera(&mut s, Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 0.7, ortho.then_some(3.5));
    s
}

fn ssr_scene(ortho: bool) -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::ZERO;
    let floor = s.add_material(glossy(0.95, 0.12));
    let red = s.add_material(emission([1.0, 0.1, 0.05, 1.0], 3.0));
    let f = s.add_mesh_object("Floor", primitives::plane(20.0));
    s.objects[f].materials.push(floor);
    let c = s.add_mesh_object("Cube", primitives::cube(1.2));
    s.objects[c].materials.push(red);
    s.objects[c].transform.location = Vec3::new(0.0, 1.6, 0.6);
    add_camera(&mut s, Vec3::new(0.0, -6.5, 1.3), Vec3::new(0.0, 0.0, 0.4), 0.65, ortho.then_some(5.0));
    s
}

fn bloom_scene() -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::splat(0.02);
    let glow = s.add_material(emission([1.0, 0.85, 0.5, 1.0], 30.0));
    let dark = s.add_material(emission([0.05, 0.05, 0.06, 1.0], 1.0));
    let f = s.add_mesh_object("Floor", primitives::plane(12.0));
    s.objects[f].materials.push(dark);
    let c = s.add_mesh_object("Glow", primitives::cube(0.8));
    s.objects[c].materials.push(glow);
    s.objects[c].transform.location = Vec3::new(0.0, 0.0, 0.5);
    add_camera(&mut s, Vec3::new(0.0, -4.5, 2.2), Vec3::ZERO, 0.7, None);
    s
}

fn dof_scene(ortho: bool) -> (Scene, usize) {
    let mut s = Scene::new();
    s.world.color = Vec3::splat(0.05);
    let a = s.add_material(emission([0.9, 0.2, 0.1, 1.0], 1.5));
    let b = s.add_material(emission([0.1, 0.4, 0.95, 1.0], 1.5));
    let near = s.add_mesh_object("Near", primitives::plane(2.0));
    s.objects[near].materials.push(a);
    s.objects[near].transform.location = Vec3::new(-0.8, 0.0, 0.0);
    let far = s.add_mesh_object("Far", primitives::plane(4.0));
    s.objects[far].materials.push(b);
    s.objects[far].transform.location = Vec3::new(0.8, 0.0, -4.0);
    let c = add_camera(&mut s, Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -2.0), 0.7, ortho.then_some(5.0));
    if let ObjectData::Camera(cam) = &mut s.objects[c].data {
        cam.dof.enabled = true;
        cam.dof.focus_distance = 5.0;
        cam.dof.fstop = 0.25;
    }
    (s, c)
}

fn active_cam(s: &Scene, w: u32, h: u32) -> RasterCamera {
    let ci = s.active_camera.unwrap();
    let ObjectData::Camera(cam) = &s.objects[ci].data else { panic!("no camera") };
    RasterCamera::from_camera(&s.world_matrix(ci), cam, w, h)
}

fn bench<T>(name: &str, warmup: usize, iters: usize, mut f: impl FnMut() -> T) -> (f64, f64, f64) {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        black_box(f());
        times.push(t0.elapsed());
    }
    times.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let min = ms(times[0]);
    let p50 = ms(times[iters / 2]);
    let p99 = ms(times[((iters - 1) * 99) / 100]);
    println!("{name:28} min={min:8.3}ms  p50={p50:8.3}ms  p99={p99:8.3}ms");
    (min, p50, p99)
}

fn assert_all_finite(img: &Image, label: &str) {
    for (i, p) in img.pixels.iter().enumerate() {
        assert!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite(),
            "{label}: non-finite pixel {i}: {p:?}"
        );
    }
}

#[test]
fn eevee_post_edge_cases_and_determinism() {
    // 1x1 with every effect enabled on an HDRI world.
    let s = probe_scene();
    let st = EeveeSettings {
        width: 1,
        height: 1,
        samples: 1,
        shadows: false,
        ao: false,
        volumetrics: false,
        ssr: true,
        bloom: true,
        bloom_intensity: 0.2,
        sss_samples: 64,
        threads: 1,
        lens: Some(Lens { aperture: 0.2, focus: 3.0 }),
        ..EeveeSettings::default()
    };
    let a = render_eevee(&s, &st);
    let b = render_eevee(&s, &EeveeSettings { threads: 3, ..st });
    assert_all_finite(&a, "1x1_all");
    assert_eq!(a.pixels, b.pixels);

    // SSS: perspective, ortho, zero radius, determinism.
    for (label, radius, scale, ortho) in [
        ("sss_persp", [1.0, 0.3, 0.1], 0.2, false),
        ("sss_ortho", [1.0, 0.3, 0.1], 0.2, true),
        ("sss_zero_r", [0.0, 0.0, 0.0], 0.0, false),
        ("sss_uniform_r", [0.5, 0.5, 0.5], 0.2, false),
    ] {
        let sc = sss_scene(radius, scale, ortho);
        let st1 = EeveeSettings { width: 64, height: 48, samples: 1, shadows: false, ao: false, volumetrics: false, sss_samples: 32, threads: 1, ..EeveeSettings::default() };
        let img1 = render_eevee(&sc, &st1);
        let img3 = render_eevee(&sc, &EeveeSettings { threads: 3, ..st1 });
        assert_all_finite(&img1, label);
        assert_eq!(img1.pixels, img3.pixels, "{label}: thread determinism");
    }

    // SSR: perspective and ortho determinism.
    for (label, ortho) in [("ssr_persp", false), ("ssr_ortho", true)] {
        let sc = ssr_scene(ortho);
        let st1 = EeveeSettings { width: 64, height: 48, samples: 1, shadows: false, ao: false, volumetrics: false, ssr: true, threads: 1, ..EeveeSettings::default() };
        let img1 = render_eevee(&sc, &st1);
        let img3 = render_eevee(&sc, &EeveeSettings { threads: 3, ..st1 });
        assert_all_finite(&img1, label);
        assert_eq!(img1.pixels, img3.pixels, "{label}: thread determinism");
    }

    // DOF: perspective and ortho, zero radius.
    for (label, ortho) in [("dof_persp", false), ("dof_ortho", true)] {
        let (sc, c) = dof_scene(ortho);
        let lens = Lens::from_camera(&sc, c, 64, 48);
        let st1 = EeveeSettings { width: 64, height: 48, samples: 1, shadows: false, ao: false, volumetrics: false, dof_max_size: 24.0, lens, threads: 1, ..EeveeSettings::default() };
        let img1 = render_eevee(&sc, &st1);
        let img3 = render_eevee(&sc, &EeveeSettings { threads: 3, ..st1 });
        assert_all_finite(&img1, label);
        assert_eq!(img1.pixels, img3.pixels, "{label}: thread determinism");
    }
    let (sc, c) = dof_scene(false);
    let lens = Lens::from_camera(&sc, c, 32, 24);
    let zero_dof = render_eevee(&sc, &EeveeSettings { width: 32, height: 24, samples: 1, shadows: false, ao: false, volumetrics: false, dof_max_size: 0.0, lens, threads: 1, ..EeveeSettings::default() });
    assert_all_finite(&zero_dof, "dof_zero_max_size");

    // Bloom: zero intensity leaves image unchanged; finite + deterministic when on.
    let bs = bloom_scene();
    let base = EeveeSettings { width: 64, height: 48, samples: 1, shadows: false, ao: false, volumetrics: false, threads: 1, ..EeveeSettings::default() };
    let off = render_eevee(&bs, &base);
    let zero = render_eevee(&bs, &EeveeSettings { bloom: true, bloom_intensity: 0.0, ..base });
    assert_eq!(off.pixels, zero.pixels);
    let on1 = render_eevee(&bs, &EeveeSettings { bloom: true, bloom_intensity: 0.2, ..base });
    let on3 = render_eevee(&bs, &EeveeSettings { bloom: true, bloom_intensity: 0.2, threads: 3, ..base });
    assert_all_finite(&on1, "bloom_on");
    assert_eq!(on1.pixels, on3.pixels);
}

#[test]
fn eevee_post_microbench() {
    if cfg!(debug_assertions) {
        println!("(skipping timing assertions in debug profile)");
        return;
    }

    // 1. Probe build + 1024x512 equirectangular capture (non-constant HDRI).
    let ps = probe_scene();
    let (p_min, p_p50, _) = bench("probe_build_capture_1t", 1, 7, || {
        let es = EeveeScene::new(black_box(&ps), false);
        es.triangle_count()
    });
    assert!(p_min > 0.0 && p_p50 >= p_min);

    // 2. Lookdev probe rebuild (Forest studio world, pure Probe::build).
    let lds = Scene::startup();
    let ld_scene = EeveeScene::new(&lds, true);
    let ld_base = EeveeSettings { lookdev: true, lookdev_world: 0, threads: 1, ..EeveeSettings::default() };
    let mut ee_ld = Eevee::new(ld_scene, &ld_base);
    let mut world_toggle = 1usize;
    let mut rot_step = 0.0f32;
    bench("probe_lookdev_rebuild_1t", 1, 7, || {
        world_toggle = if world_toggle == 1 { 2 } else { 1 };
        rot_step += 0.13;
        ee_ld.set_settings(&EeveeSettings { lookdev_world: world_toggle, lookdev_rotation: rot_step, ..ld_base })
    });

    // 3. SSS 320x180, 64 taps, 1 thread (post::subsurface dominates).
    let ss = sss_scene([1.0, 0.35, 0.15], 0.25, false);
    let ss_es = EeveeScene::new(&ss, false);
    let ss_st = EeveeSettings { width: 320, height: 180, samples: 1, shadows: false, ao: false, volumetrics: false, sss_samples: 64, threads: 1, ..EeveeSettings::default() };
    let mut ss_ee = Eevee::new(ss_es, &ss_st);
    ss_ee.set_view(active_cam(&ss, 320, 180));
    bench("sss_320x180_t64_1t", 2, 11, || {
        ss_ee.reset();
        ss_ee.add_sample();
        ss_ee.image().pixels[320 * 90 + 160]
    });

    // 4. SSS uniform radius 320x180, 64 taps, 1 thread.
    let ssu = sss_scene([0.4, 0.4, 0.4], 0.25, false);
    let ssu_es = EeveeScene::new(&ssu, false);
    let mut ssu_ee = Eevee::new(ssu_es, &ss_st);
    ssu_ee.set_view(active_cam(&ssu, 320, 180));
    bench("sss_uniform_320x180_t64_1t", 2, 11, || {
        ssu_ee.reset();
        ssu_ee.add_sample();
        ssu_ee.image().pixels[320 * 90 + 160]
    });

    // 5. SSR 320x180, 1 thread.
    let sr = ssr_scene(false);
    let sr_es = EeveeScene::new(&sr, false);
    let sr_st = EeveeSettings { width: 320, height: 180, samples: 1, shadows: false, ao: false, volumetrics: false, ssr: true, ssr_max_roughness: 0.5, threads: 1, ..EeveeSettings::default() };
    let mut sr_ee = Eevee::new(sr_es, &sr_st);
    sr_ee.set_view(active_cam(&sr, 320, 180));
    bench("ssr_320x180_1t", 2, 15, || {
        sr_ee.reset();
        sr_ee.add_sample();
        sr_ee.image().pixels[320 * 140 + 160]
    });

    // 6. Bloom 640x360, 1 thread.
    let bm = bloom_scene();
    let bm_es = EeveeScene::new(&bm, false);
    let bm_st = EeveeSettings { width: 640, height: 360, samples: 1, shadows: false, ao: false, volumetrics: false, bloom: true, bloom_radius: 6.5, bloom_intensity: 0.15, threads: 1, ..EeveeSettings::default() };
    let mut bm_ee = Eevee::new(bm_es, &bm_st);
    bm_ee.set_view(active_cam(&bm, 640, 360));
    bench("bloom_640x360_1t", 2, 15, || {
        bm_ee.reset();
        bm_ee.add_sample();
        bm_ee.image().pixels[640 * 180 + 320]
    });

    // 7. DOF 320x180, 1 thread.
    let (df, dc) = dof_scene(false);
    let df_es = EeveeScene::new(&df, false);
    let lens = Lens::from_camera(&df, dc, 320, 180);
    let df_st = EeveeSettings { width: 320, height: 180, samples: 1, shadows: false, ao: false, volumetrics: false, dof_max_size: 32.0, lens, threads: 1, ..EeveeSettings::default() };
    let mut df_ee = Eevee::new(df_es, &df_st);
    df_ee.set_view(active_cam(&df, 320, 180));
    bench("dof_320x180_1t", 2, 11, || {
        df_ee.reset();
        df_ee.add_sample();
        df_ee.image().pixels[320 * 90 + 160]
    });
}
