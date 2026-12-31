// SPDX-License-Identifier: GPL-3.0-only
//! Strict pixel-by-pixel parity tests and matched-load `--release`
//! benchmarks for the tiled rasterizer (`render::raster`) and EEVEE
//! deferred renderer (`render::eevee`).

use sex_3d::math::{Mat4, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::nodes::{NodeTree, TreeKind, Value};
use sex_3d::primitives;
use sex_3d::render::eevee::mean_luminance;
use sex_3d::render::viewport::{ViewCamera, ViewportScene, ViewportSettings};
use sex_3d::render::workbench::{Lighting, Workbench};
use sex_3d::render::{render_eevee, Eevee, EeveeScene, EeveeSettings, RasterCamera};
use sex_3d::scene::{
    AreaShape, Camera, Image, Light, LightKind, Material, MaterialEevee, Object, ObjectData,
    RenderMethod, Scene, Transform,
};
use std::hint::black_box;
use std::time::Instant;

fn add_camera(s: &mut Scene, eye: Vec3, target: Vec3, fov_y: f32, ortho_scale: Option<f32>) -> usize {
    let mut cam = Object::new(
        "Camera",
        ObjectData::Camera(Camera {
            fov_y,
            ortho_scale,
            near: 0.1,
            ..Camera::default()
        }),
    );
    let dir = (target - eye).normalize();
    let up = if dir.dot(Vec3::Z).abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    cam.transform = Transform::from_matrix(&Mat4::look_at(eye, target, up).inverse());
    let c = s.add_object(cam);
    s.active_camera = Some(c);
    c
}

fn node_material(build: impl FnOnce(&mut NodeTree) -> (usize, &'static str)) -> Material {
    let mut t = NodeTree::new("Shader Nodetree", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputMaterial", [300.0, 0.0]).unwrap();
    let (n, s) = build(&mut t);
    t.link(n, s, out, "Surface").unwrap();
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

fn add_light(s: &mut Scene, name: &str, light: Light, from: Vec3, target: Vec3) -> usize {
    let mut o = Object::new(name, ObjectData::Light(light));
    let dir = (target - from).normalize();
    let up = if dir.dot(Vec3::Z).abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    o.transform = Transform::from_matrix(&Mat4::look_at(from, target, up).inverse());
    s.add_object(o)
}

/// Multi-light shadowed PBR scene exercising Sun, Point, Spot, Rect Area,
/// and Ellipse Area lights across diffuse, glossy, metallic, and coated
/// Principled BSDF materials.
fn multi_light_pbr_scene(ortho_scale: Option<f32>) -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::new(0.08, 0.10, 0.14);
    s.world.strength = 0.8;

    let m_floor = s.add_material(principled(&[
        ("Base Color", Value::Color([0.65, 0.63, 0.60, 1.0])),
        ("Roughness", Value::Float(0.7)),
    ]));
    let m_metal = s.add_material(principled(&[
        ("Base Color", Value::Color([0.92, 0.72, 0.35, 1.0])),
        ("Metallic", Value::Float(0.95)),
        ("Roughness", Value::Float(0.22)),
    ]));
    let m_red = s.add_material(principled(&[
        ("Base Color", Value::Color([0.78, 0.12, 0.09, 1.0])),
        ("Metallic", Value::Float(0.05)),
        ("Roughness", Value::Float(0.32)),
        ("Coat Weight", Value::Float(0.4)),
    ]));
    let m_blue = s.add_material(principled(&[
        ("Base Color", Value::Color([0.14, 0.32, 0.76, 1.0])),
        ("Roughness", Value::Float(0.55)),
        ("Sheen Weight", Value::Float(0.5)),
    ]));

    let floor = s.add_mesh_object("Floor", primitives::plane(16.0));
    s.objects[floor].materials.push(m_floor);

    let mut sphere = primitives::uv_sphere(32, 24, 1.1);
    for f in &mut sphere.faces {
        f.smooth = true;
    }
    let sp = s.add_mesh_object("GoldSphere", sphere);
    s.objects[sp].materials.push(m_metal);
    s.objects[sp].transform.location = Vec3::new(-1.8, 0.4, 1.1);

    let mut monkey = primitives::monkey();
    for f in &mut monkey.faces {
        f.smooth = true;
    }
    let mk = s.add_mesh_object("Suzanne", monkey);
    s.objects[mk].materials.push(m_red);
    s.objects[mk].transform.location = Vec3::new(0.2, -0.5, 1.15);

    let cb = s.add_mesh_object("BlueCube", primitives::cube(1.4));
    s.objects[cb].materials.push(m_blue);
    s.objects[cb].transform.location = Vec3::new(2.0, 0.8, 0.7);

    // 1. Sun light (cascaded shadows)
    add_light(
        &mut s,
        "Sun",
        Light {
            kind: LightKind::Sun,
            color: Vec3::new(1.0, 0.96, 0.88),
            power: 2.5,
            radius: 0.03,
            ..Default::default()
        },
        Vec3::new(5.0, -4.0, 8.0),
        Vec3::ZERO,
    );
    // 2. Point light (cube shadow map)
    add_light(
        &mut s,
        "Point",
        Light {
            kind: LightKind::Point,
            color: Vec3::new(0.6, 0.8, 1.0),
            power: 90.0,
            radius: 0.15,
            ..Default::default()
        },
        Vec3::new(-3.2, -2.5, 3.0),
        Vec3::ZERO,
    );
    // 3. Spot light (frustum shadow map + cone)
    add_light(
        &mut s,
        "Spot",
        Light {
            kind: LightKind::Spot { angle: 0.85, blend: 0.25 },
            color: Vec3::new(1.0, 0.75, 0.55),
            power: 140.0,
            radius: 0.1,
            ..Default::default()
        },
        Vec3::new(3.5, -3.0, 4.2),
        Vec3::new(0.0, 0.0, 0.8),
    );
    // 4. Rectangular Area light
    add_light(
        &mut s,
        "RectArea",
        Light {
            kind: LightKind::Area { size: 1.8 },
            color: Vec3::new(0.85, 0.95, 1.0),
            power: 80.0,
            size_y: 1.0,
            shape: AreaShape::Rectangle,
            ..Default::default()
        },
        Vec3::new(0.0, -3.5, 4.5),
        Vec3::new(0.0, 0.0, 0.8),
    );
    // 5. Elliptical Area light (16-gon outline!)
    add_light(
        &mut s,
        "EllipseArea",
        Light {
            kind: LightKind::Area { size: 1.5 },
            color: Vec3::new(1.0, 0.85, 0.9),
            power: 65.0,
            size_y: 1.1,
            shape: AreaShape::Ellipse,
            ..Default::default()
        },
        Vec3::new(-2.8, 2.5, 3.6),
        Vec3::new(0.0, 0.0, 0.8),
    );

    add_camera(
        &mut s,
        Vec3::new(0.4, -7.2, 3.8),
        Vec3::new(0.0, 0.1, 0.9),
        0.65,
        ortho_scale,
    );
    s
}

/// Clipped, guard-band, near-plane, degenerate, and zero-area triangles.
fn clipped_degenerate_scene() -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::new(0.12, 0.14, 0.18);
    s.world.strength = 1.0;

    let mat = s.add_material(principled(&[
        ("Base Color", Value::Color([0.35, 0.72, 0.45, 1.0])),
        ("Roughness", Value::Float(0.5)),
    ]));
    let mut cull_mat = principled(&[
        ("Base Color", Value::Color([0.85, 0.3, 0.25, 1.0])),
        ("Roughness", Value::Float(0.4)),
    ]);
    cull_mat.eevee = MaterialEevee {
        backface_culling: true,
        backface_culling_shadow: true,
        ..Default::default()
    };
    let m_cull = s.add_material(cull_mat);

    let mut mesh = Mesh::default();
    // 0..3: Huge guard-band triangle extending far off screen
    mesh.positions.push(Vec3::new(-1e5, -1e5, -1.0));
    mesh.positions.push(Vec3::new(1e5, -1e5, -1.0));
    mesh.positions.push(Vec3::new(0.0, 1e5, -1.0));
    mesh.faces.push(Face::new(vec![0, 1, 2]));
    // 3..6: Near-plane straddling triangle (1 vertex behind camera at (0, -4, 1.5))
    mesh.positions.push(Vec3::new(-1.2, -5.0, 1.2));
    mesh.positions.push(Vec3::new(1.2, -1.0, 0.4));
    mesh.positions.push(Vec3::new(-0.3, -1.0, 2.2));
    mesh.faces.push(Face::new(vec![3, 4, 5]));
    // 6..9: Near-plane straddling triangle (2 vertices behind camera)
    mesh.positions.push(Vec3::new(-1.0, -5.5, 0.5));
    mesh.positions.push(Vec3::new(1.0, -5.5, 2.0));
    mesh.positions.push(Vec3::new(0.0, -1.5, 1.2));
    mesh.faces.push(Face::new(vec![6, 7, 8]));
    // 9..12: Zero-area collinear triangle
    mesh.positions.push(Vec3::new(0.0, 0.0, 1.0));
    mesh.positions.push(Vec3::new(1.0, 0.0, 1.0));
    mesh.positions.push(Vec3::new(2.0, 0.0, 1.0));
    mesh.faces.push(Face::new(vec![9, 10, 11]));
    // 12..15: Duplicate-vertex degenerate triangle
    mesh.positions.push(Vec3::new(0.5, 0.5, 1.0));
    mesh.positions.push(Vec3::new(0.5, 0.5, 1.0));
    mesh.positions.push(Vec3::new(0.9, 0.5, 1.0));
    mesh.faces.push(Face::new(vec![12, 13, 14]));
    // 15..18: Subpixel sliver
    mesh.positions.push(Vec3::new(0.1, 0.0, 1.0));
    mesh.positions.push(Vec3::new(0.10001, 0.0, 1.0));
    mesh.positions.push(Vec3::new(0.1, 0.0, 1.00001));
    mesh.faces.push(Face::new(vec![15, 16, 17]));

    let o = s.add_mesh_object("EdgeCases", mesh);
    s.objects[o].materials.push(mat);

    let sp = s.add_mesh_object("CulledIco", primitives::ico_sphere(2, 0.9));
    s.objects[sp].materials.push(m_cull);
    s.objects[sp].transform.location = Vec3::new(1.1, 0.2, 1.0);

    add_light(
        &mut s,
        "Sun",
        Light { kind: LightKind::Sun, power: 3.0, radius: 0.02, ..Default::default() },
        Vec3::new(3.0, -3.0, 5.0),
        Vec3::ZERO,
    );
    add_camera(&mut s, Vec3::new(0.0, -4.0, 1.5), Vec3::new(0.0, 0.0, 1.0), 0.8, None);
    s
}

/// Volumes (world fog + object volume) and transparency (dithered + blended).
fn volumes_transparency_scene() -> Scene {
    let mut s = Scene::new();
    s.world.color = Vec3::new(0.15, 0.2, 0.3);
    s.world.strength = 1.0;

    // World volume (fog)
    let mut wt = NodeTree::new("World", TreeKind::Shader);
    let wout = wt.add("ShaderNodeOutputWorld", [300.0, 0.0]).unwrap();
    let wbg = wt.add("ShaderNodeBackground", [0.0, 100.0]).unwrap();
    wt.nodes[wbg].set_input("Color", Value::Color([0.15, 0.2, 0.3, 1.0]));
    wt.nodes[wbg].set_input("Strength", Value::Float(1.0));
    wt.link(wbg, "Background", wout, "Surface").unwrap();
    let wvol = wt.add("ShaderNodeVolumePrincipled", [0.0, -100.0]).unwrap();
    wt.nodes[wvol].set_input("Color", Value::Color([0.8, 0.85, 0.9, 1.0]));
    wt.nodes[wvol].set_input("Density", Value::Float(0.06));
    wt.nodes[wvol].set_input("Anisotropy", Value::Float(0.35));
    wt.link(wvol, "Volume", wout, "Volume").unwrap();
    s.world.node_tree = Some(wt);

    let m_opaque = s.add_material(principled(&[
        ("Base Color", Value::Color([0.75, 0.72, 0.68, 1.0])),
        ("Roughness", Value::Float(0.5)),
    ]));

    let mut m_dith_mat = node_material(|t| {
        let d = t.add("ShaderNodeBsdfDiffuse", [0.0, 0.0]).unwrap();
        t.nodes[d].set_input("Color", Value::Color([0.9, 0.2, 0.2, 1.0]));
        let tr = t.add("ShaderNodeBsdfTransparent", [0.0, 0.0]).unwrap();
        let mix = t.add("ShaderNodeMixShader", [0.0, 0.0]).unwrap();
        t.nodes[mix].set_input("Fac", Value::Float(0.4));
        t.link(d, "BSDF", mix, "Shader").unwrap();
        t.link(tr, "BSDF", mix, "Shader_001").unwrap();
        (mix, "Shader")
    });
    m_dith_mat.eevee = MaterialEevee {
        render_method: RenderMethod::Dithered,
        transparent_shadows: true,
        ..Default::default()
    };
    let m_dith = s.add_material(m_dith_mat);

    let mut m_blend_mat = node_material(|t| {
        let d = t.add("ShaderNodeBsdfDiffuse", [0.0, 0.0]).unwrap();
        t.nodes[d].set_input("Color", Value::Color([0.2, 0.4, 0.95, 1.0]));
        let tr = t.add("ShaderNodeBsdfTransparent", [0.0, 0.0]).unwrap();
        let mix = t.add("ShaderNodeMixShader", [0.0, 0.0]).unwrap();
        t.nodes[mix].set_input("Fac", Value::Float(0.55));
        t.link(d, "BSDF", mix, "Shader").unwrap();
        t.link(tr, "BSDF", mix, "Shader_001").unwrap();
        (mix, "Shader")
    });
    m_blend_mat.eevee = MaterialEevee {
        render_method: RenderMethod::Blended,
        ..Default::default()
    };
    let m_blend = s.add_material(m_blend_mat);

    let mut vt = NodeTree::new("VolMat", TreeKind::Shader);
    let vout = vt.add("ShaderNodeOutputMaterial", [300.0, 0.0]).unwrap();
    let vnode = vt.add("ShaderNodeVolumePrincipled", [0.0, 0.0]).unwrap();
    vt.nodes[vnode].set_input("Color", Value::Color([0.9, 0.6, 0.3, 1.0]));
    vt.nodes[vnode].set_input("Density", Value::Float(0.4));
    vt.link(vnode, "Volume", vout, "Volume").unwrap();
    let m_vol = s.add_material(Material { node_tree: Some(vt), ..Default::default() });

    let fl = s.add_mesh_object("Floor", primitives::plane(14.0));
    s.objects[fl].materials.push(m_opaque);
    let d_obj = s.add_mesh_object("DitherCube", primitives::cube(1.2));
    s.objects[d_obj].materials.push(m_dith);
    s.objects[d_obj].transform.location = Vec3::new(-1.2, 0.0, 0.8);
    let b_obj = s.add_mesh_object("BlendCube", primitives::cube(1.2));
    s.objects[b_obj].materials.push(m_blend);
    s.objects[b_obj].transform.location = Vec3::new(0.2, -1.0, 0.8);
    let v_obj = s.add_mesh_object("VolCube", primitives::cube(1.6));
    s.objects[v_obj].materials.push(m_vol);
    s.objects[v_obj].transform.location = Vec3::new(1.4, 0.4, 1.0);

    add_light(
        &mut s,
        "Sun",
        Light { kind: LightKind::Sun, power: 3.0, radius: 0.02, ..Default::default() },
        Vec3::new(4.0, -3.0, 6.0),
        Vec3::ZERO,
    );
    add_light(
        &mut s,
        "Point",
        Light { kind: LightKind::Point, power: 60.0, radius: 0.1, ..Default::default() },
        Vec3::new(-2.0, -2.0, 2.5),
        Vec3::ZERO,
    );
    add_camera(&mut s, Vec3::new(0.0, -6.0, 2.8), Vec3::new(0.0, 0.0, 0.8), 0.7, None);
    s
}

/// High-poly mesh scene for hammering `raster.rs` (visibility + depth-only shadows).
fn high_poly_raster_scene() -> Scene {
    let mut s = Scene::new();
    let m = s.add_material(Material { base_color: [0.72, 0.55, 0.42, 1.0], ..Default::default() });
    let fl = s.add_mesh_object("Floor", primitives::plane(16.0));
    s.objects[fl].materials.push(m);
    for (idx, pos) in [
        Vec3::new(-2.0, -1.0, 1.0),
        Vec3::new(2.0, -1.0, 1.0),
        Vec3::new(-1.2, 1.8, 1.2),
        Vec3::new(1.5, 1.6, 1.1),
    ]
    .into_iter()
    .enumerate()
    {
        let mut sp = primitives::uv_sphere(64, 48, 1.0);
        for f in &mut sp.faces {
            f.smooth = true;
        }
        let o = s.add_mesh_object(&format!("HiSphere{idx}"), sp);
        s.objects[o].materials.push(m);
        s.objects[o].transform.location = pos;
    }
    add_light(
        &mut s,
        "Sun",
        Light { kind: LightKind::Sun, power: 3.0, radius: 0.02, ..Default::default() },
        Vec3::new(4.0, -3.0, 7.0),
        Vec3::ZERO,
    );
    add_camera(&mut s, Vec3::new(0.0, -8.0, 4.2), Vec3::new(0.0, 0.2, 0.9), 0.65, None);
    s
}

fn assert_golden_rgba8(
    name: &str,
    rgba: &[u8],
    want_mean: [f64; 4],
    want_samples: &[(usize, [u8; 4])],
    mean_tol: f64,
    px_tol: u8,
) {
    assert!(!rgba.is_empty() && rgba.len() % 4 == 0, "{name}: invalid RGBA8 buffer len {}", rgba.len());
    let mut sum = [0u64; 4];
    for p in rgba.chunks_exact(4) {
        for c in 0..4 {
            sum[c] += p[c] as u64;
        }
    }
    let n = (rgba.len() / 4) as f64;
    let mean = [
        sum[0] as f64 / n,
        sum[1] as f64 / n,
        sum[2] as f64 / n,
        sum[3] as f64 / n,
    ];
    for c in 0..4 {
        let d = (mean[c] - want_mean[c]).abs();
        assert!(
            d <= mean_tol,
            "{name}: mean ch {c} mismatch: got {:.6} want {:.6} (diff {d:.6e} > {mean_tol:.6e})",
            mean[c],
            want_mean[c]
        );
    }
    for &(idx, want) in want_samples {
        let base = idx * 4;
        let got = [rgba[base], rgba[base + 1], rgba[base + 2], rgba[base + 3]];
        for c in 0..4 {
            let d = got[c].abs_diff(want[c]);
            assert!(
                d <= px_tol,
                "{name}: px[{idx}] ch {c} mismatch: got {got:?} want {want:?} (diff {d} > {px_tol})"
            );
        }
    }
}

fn assert_golden_f32(
    name: &str,
    img: &Image,
    want_mean: [f32; 4],
    want_samples: &[(usize, [f32; 4])],
    mean_tol: f32,
    px_tol: f32,
) {
    assert!(!img.pixels.is_empty(), "{name}: empty image");
    let mut sum = [0.0f64; 4];
    for (i, p) in img.pixels.iter().enumerate() {
        for c in 0..4 {
            assert!(p[c].is_finite(), "{name}: non-finite pixel {i} ch {c}: {}", p[c]);
            sum[c] += p[c] as f64;
        }
    }
    let n = img.pixels.len() as f64;
    let mean = [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
        (sum[3] / n) as f32,
    ];
    for c in 0..4 {
        let d = (mean[c] - want_mean[c]).abs();
        assert!(
            d <= mean_tol,
            "{name}: mean ch {c} mismatch: got {:.6} want {:.6} (diff {d:.6e} > {mean_tol:.6e})",
            mean[c],
            want_mean[c]
        );
    }
    for &(idx, want) in want_samples {
        let got = img.pixels[idx];
        for c in 0..4 {
            let d = (got[c] - want[c]).abs();
            assert!(
                d <= px_tol,
                "{name}: px[{idx}] ch {c} mismatch: got {got:?} want {want:?} (diff {d:.6e} > {px_tol:.6e})"
            );
        }
    }
}

#[test]
fn parity_edge_cases_zero_and_tiny_frames() {
    let s = multi_light_pbr_scene(None);
    for (w, h) in [(0u32, 0u32), (0, 16), (16, 0), (1, 1)] {
        let st = EeveeSettings {
            width: w,
            height: h,
            samples: 2,
            shadow_resolution: 64,
            threads: 1,
            ..EeveeSettings::default()
        };
        let mut e = Eevee::new(EeveeScene::new(&s, false), &st);
        let cam = RasterCamera::from_view(&ViewCamera::default(), w, h);
        e.set_view(cam);
        let ran = e.add_sample();
        let img = e.image();
        assert_eq!((img.width, img.height), (w, h));
        assert_eq!(img.pixels.len(), (w * h) as usize);
        if w == 0 || h == 0 {
            assert!(!ran);
        } else {
            assert!(img.pixels[0].iter().all(|v| v.is_finite()));
        }
    }
    // Verify RasterCamera sees_box & project/unproject round-trip in persp & ortho.
    for ortho in [false, true] {
        let v = ViewCamera { ortho, distance: 8.0, ..ViewCamera::default() };
        let cam = RasterCamera::from_view(&v, 160, 90);
        assert!(cam.sees_box(Vec3::splat(-1.0), Vec3::splat(1.0)));
        assert!(!cam.sees_box(Vec3::new(0.0, -500.0, 0.0), Vec3::new(1.0, -499.0, 1.0)));
        let vp = cam.to_view(Vec3::new(0.3, 0.1, -0.2));
        let (sx, sy, key) = cam.project(vp).unwrap();
        let back = cam.unproject(sx as usize, sy as usize, key);
        assert!((back.z - vp.z).abs() < 1e-4, "ortho={ortho}: {back:?} vs {vp:?}");
    }
}

#[test]
fn parity_multi_light_pbr_persp_and_ortho() {
    // Verbatim origin/master golden baselines (128x72, 4 spp, 5 lights, soft shadows, GTAO).
    const PERSP_MEAN: [f32; 4] = [0.374270, 0.336471, 0.333416, 1.0];
    const PERSP_SAMPLES: &[(usize, [f32; 4])] = &[
        (2346, [0.140644, 0.118961, 0.074389, 1.0]),
        (2389, [0.064000, 0.080000, 0.112000, 1.0]),
        (4650, [0.097788, 0.088338, 0.053899, 1.0]),
        (4693, [0.143633, 0.239674, 0.473899, 1.0]),
        (6186, [0.279298, 0.288032, 0.291762, 1.0]),
        (6229, [0.595113, 0.558150, 0.516869, 1.0]),
        (6954, [0.709332, 0.693131, 0.672477, 1.0]),
        (6997, [0.611781, 0.584746, 0.542296, 1.0]),
    ];
    const ORTHO_MEAN: [f32; 4] = [0.391639, 0.369191, 0.358235, 1.0];
    const ORTHO_SAMPLES: &[(usize, [f32; 4])] = &[
        (2346, [0.436298, 0.420820, 0.394776, 1.0]),
        (2389, [0.443348, 0.425971, 0.399848, 1.0]),
        (4650, [0.076247, 0.073029, 0.047539, 1.0]),
        (4693, [0.139273, 0.232188, 0.459496, 1.0]),
        (6186, [0.629709, 0.630634, 0.615577, 1.0]),
        (6229, [0.529031, 0.522355, 0.498666, 1.0]),
        (6954, [0.665792, 0.671683, 0.665932, 1.0]),
        (6997, [0.544484, 0.537609, 0.514159, 1.0]),
    ];
    for (tag, ortho, mean, samples) in [
        ("pbr_persp", None, PERSP_MEAN, PERSP_SAMPLES),
        ("pbr_ortho", Some(7.5), ORTHO_MEAN, ORTHO_SAMPLES),
    ] {
        let s = multi_light_pbr_scene(ortho);
        let st = EeveeSettings {
            width: 128,
            height: 72,
            samples: 4,
            shadows: true,
            shadow_resolution: 256,
            soft_shadows: true,
            shadow_cascades: 3,
            ao: true,
            ao_distance: 0.4,
            volumetrics: false,
            threads: 1,
            ..EeveeSettings::default()
        };
        let img1 = render_eevee(&s, &st);
        let img4 = render_eevee(&s, &EeveeSettings { threads: 4, ..st });
        assert_eq!(img1.pixels, img4.pixels, "{tag}: thread determinism");
        assert!(mean_luminance(&img1) > 0.05, "{tag}: non-black image");
        assert_golden_f32(tag, &img1, mean, samples, 5e-5, 5e-5);
    }
}

#[test]
fn parity_clipped_degenerate_and_shadow_raster() {
    const CLIPPED_MEAN: [f32; 4] = [0.242557, 0.443025, 0.317581, 1.0];
    const CLIPPED_SAMPLES: &[(usize, [f32; 4])] = &[
        (1568, [0.342327, 0.698745, 0.464735, 1.0]),
        (1600, [0.586458, 0.228341, 0.208769, 1.0]),
        (3104, [0.346797, 0.710576, 0.470570, 1.0]),
        (3136, [0.149712, 0.299064, 0.218535, 1.0]),
        (4064, [0.346068, 0.709341, 0.468294, 1.0]),
        (4096, [0.150838, 0.308065, 0.220198, 1.0]),
        (4640, [0.341184, 0.698640, 0.458800, 1.0]),
        (4672, [0.151219, 0.311186, 0.220766, 1.0]),
    ];
    let s = clipped_degenerate_scene();
    let st = EeveeSettings {
        width: 96,
        height: 64,
        samples: 2,
        shadows: true,
        shadow_resolution: 128,
        ao: true,
        volumetrics: false,
        threads: 1,
        ..EeveeSettings::default()
    };
    let img1 = render_eevee(&s, &st);
    let img4 = render_eevee(&s, &EeveeSettings { threads: 4, ..st });
    assert_eq!(img1.pixels, img4.pixels);
    assert_golden_f32("clipped_degen", &img1, CLIPPED_MEAN, CLIPPED_SAMPLES, 5e-5, 5e-5);

    // High-poly Workbench with shadow map (exercises Bins::depth_only + raster_tile).
    // Verbatim origin/master golden baselines (192x108 RGBA8).
    const WB_SHADOW_MEAN: [f64; 4] = [141.653983, 128.705295, 117.114776, 255.0];
    const WB_SHADOW_SAMPLES: &[(usize, [u8; 4])] = &[
        (1930, [69, 69, 69, 255]),
        (2400, [69, 69, 69, 255]),
        (10416, [152, 136, 122, 255]),
        (10464, [216, 192, 171, 255]),
        (11984, [157, 141, 126, 255]),
        (15040, [168, 151, 136, 255]),
        (16608, [170, 153, 137, 255]),
        (17704, [175, 157, 142, 255]),
    ];
    let hp = high_poly_raster_scene();
    let vs = ViewportScene::new(&hp);
    let view = ViewCamera { yaw: -0.6, pitch: 0.4, distance: 9.0, ..ViewCamera::default() };
    let vst = ViewportSettings {
        width: 192,
        height: 108,
        grid: false,
        overlays: false,
        threads: 1,
        workbench: Workbench {
            lighting: Lighting::Studio,
            shadow: true,
            cavity: false,
            ..Workbench::default()
        },
        ..ViewportSettings::default()
    };
    let px1 = vs.draw(&view, &vst);
    let px1_repeat = vs.draw(&view, &vst);
    let px4 = vs.draw(&view, &ViewportSettings { threads: 4, ..vst });
    assert_eq!(px1, px1_repeat, "high_poly_workbench_shadow: repeated render determinism");
    assert_eq!(px1, px4, "high_poly_workbench_shadow: thread determinism");
    assert_eq!(px1.len(), 192 * 108 * 4);
    // Architecture- and profile-independent golden parity (avoids brittle
    // cross-ISA FNV-1a hashes where libm/FMA 1-ULP rounding flips isolated
    // u8 boundary pixels by 1 LSB between aarch64 and x86_64).
    assert_golden_rgba8("high_poly_workbench_shadow", &px1, WB_SHADOW_MEAN, WB_SHADOW_SAMPLES, 0.05, 1);
    assert_eq!(&px1[..8], &[71, 71, 71, 255, 71, 71, 71, 255]);
    let dark_floor = px1.chunks_exact(4).filter(|p| p[0] < 95 && p[0] > 40 && p[1] < 85 && p[2] < 70).count();
    assert!(
        (3200..=3400).contains(&dark_floor),
        "expected shadowed floor footprint near origin/master baseline (3295), got {dark_floor}"
    );
}

#[test]
fn parity_volumes_fog_and_transparency() {
    const VOL_MEAN: [f32; 4] = [0.438411, 0.449294, 0.529128, 1.0];
    const VOL_SAMPLES: &[(usize, [f32; 4])] = &[
        (1568, [0.150000, 0.200000, 0.300000, 1.0]),
        (1600, [0.174312, 0.202299, 0.270872, 1.0]),
        (3104, [0.622199, 0.148303, 0.168308, 1.0]),
        (3136, [0.455196, 0.421237, 0.395867, 1.0]),
        (4064, [0.551011, 0.132468, 0.152473, 1.0]),
        (4096, [0.639047, 0.651506, 0.687532, 1.0]),
        (4640, [0.649813, 0.661523, 0.696340, 1.0]),
        (4672, [0.647939, 0.659838, 0.694961, 1.0]),
    ];
    let s = volumes_transparency_scene();
    let st = EeveeSettings {
        width: 96,
        height: 64,
        samples: 2,
        shadows: true,
        shadow_resolution: 128,
        ao: true,
        volumetrics: true,
        volumetric_steps: 16,
        volumetric_shadows: true,
        threads: 1,
        ..EeveeSettings::default()
    };
    let img1 = render_eevee(&s, &st);
    let img4 = render_eevee(&s, &EeveeSettings { threads: 4, ..st });
    assert_eq!(img1.pixels, img4.pixels);
    assert_golden_f32("volumes_transparency", &img1, VOL_MEAN, VOL_SAMPLES, 5e-5, 5e-5);
}

fn summarize(label: &str, mut samples_ms: Vec<f64>) {
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let n = samples_ms.len();
    let min = samples_ms[0];
    let p50 = samples_ms[n / 2];
    let p99 = samples_ms[(n * 99 / 100).min(n - 1)];
    println!("BENCH {label}: min={min:.3}ms p50={p50:.3}ms p99={p99:.3}ms (n={n})");
}

#[test]
fn perf_eevee_and_raster_benchmarks() {
    // 1. Raster core: high-poly visibility + 2048^2 depth-only shadow map (Workbench)
    {
        let hp = high_poly_raster_scene();
        let vs = ViewportScene::new(&hp);
        let view = ViewCamera { yaw: -0.6, pitch: 0.4, distance: 9.0, ..ViewCamera::default() };
        let vst = ViewportSettings {
            width: 640,
            height: 360,
            grid: false,
            overlays: false,
            threads: 1,
            workbench: Workbench {
                lighting: Lighting::Studio,
                shadow: true,
                ..Workbench::default()
            },
            ..ViewportSettings::default()
        };
        // Warmup
        black_box(vs.draw(&view, &vst));
        let mut times = Vec::new();
        for i in 0..9 {
            let mut v = view;
            v.yaw += i as f32 * 0.01;
            let mut w = vst;
            // Slightly perturb light dir so shadow map (Bins::depth_only) re-renders each iter
            w.workbench.light_direction = Vec3::new(0.577 + i as f32 * 0.002, -0.577, 0.577).normalize();
            let t0 = Instant::now();
            let out = vs.draw(&v, &w);
            black_box(out.len());
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        summarize("raster_workbench_shadow_640x360_1t", times);
    }

    // 2. EEVEE multi-light shadowed PBR: full render (shadows + 4 samples @ 320x180, 1 thread)
    {
        let s = multi_light_pbr_scene(None);
        let st = EeveeSettings {
            width: 320,
            height: 180,
            samples: 4,
            shadows: true,
            shadow_resolution: 512,
            soft_shadows: true,
            shadow_cascades: 3,
            ao: true,
            ao_distance: 0.4,
            volumetrics: false,
            threads: 1,
            ..EeveeSettings::default()
        };
        let cam = {
            let ci = s.active_camera.unwrap();
            let ObjectData::Camera(c) = s.objects[ci].data else { unreachable!() };
            RasterCamera::from_camera(&s.world_matrix(ci), &c, st.width, st.height)
        };
        let mut ee = Eevee::new(EeveeScene::new(&s, false), &st);
        ee.set_view(cam);
        // Warmup (builds static shadows + 1 sample)
        ee.add_sample();
        // Steady-state per-sample (visibility + normals + GTAO + 5-light deferred PBR + PCF)
        let mut sample_times = Vec::new();
        for _ in 0..7 {
            ee.reset();
            let t0 = Instant::now();
            ee.add_sample();
            black_box(ee.samples());
            sample_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        summarize("eevee_pbr_5lights_sample_320x180_1t", sample_times);

        // Full cold shadow rebuild + 2 samples (measures shadow map raster + deferred shading)
        let mut full_times = Vec::new();
        for i in 0..5 {
            let mut s2 = st;
            s2.samples = 2;
            s2.shadow_resolution = if i % 2 == 0 { 512 } else { 510 };
            ee.set_settings(&s2);
            let t0 = Instant::now();
            while ee.add_sample() {}
            let img = ee.image();
            black_box(img.pixels[0]);
            full_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        summarize("eevee_pbr_5lights_cold_shadows_2spp_320x180_1t", full_times);
    }

    // 3. EEVEE multi-light PBR @ 640x360 with AO off (pure deferred shading + shadows)
    {
        let s = multi_light_pbr_scene(None);
        let st = EeveeSettings {
            width: 640,
            height: 360,
            samples: 1,
            shadows: true,
            shadow_resolution: 512,
            soft_shadows: true,
            shadow_cascades: 3,
            ao: false,
            volumetrics: false,
            threads: 1,
            ..EeveeSettings::default()
        };
        let cam = {
            let ci = s.active_camera.unwrap();
            let ObjectData::Camera(c) = s.objects[ci].data else { unreachable!() };
            RasterCamera::from_camera(&s.world_matrix(ci), &c, st.width, st.height)
        };
        let mut ee = Eevee::new(EeveeScene::new(&s, false), &st);
        ee.set_view(cam);
        ee.add_sample();
        let mut times = Vec::new();
        for _ in 0..5 {
            ee.reset();
            let t0 = Instant::now();
            ee.add_sample();
            let img = ee.image();
            black_box(img.pixels[0]);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        summarize("eevee_pbr_5lights_no_ao_640x360_1t", times);
    }

    // 4. EEVEE volumes + fog + transparency @ 256x144
    {
        let s = volumes_transparency_scene();
        let st = EeveeSettings {
            width: 256,
            height: 144,
            samples: 1,
            shadows: true,
            shadow_resolution: 256,
            ao: true,
            volumetrics: true,
            volumetric_steps: 24,
            volumetric_shadows: true,
            threads: 1,
            ..EeveeSettings::default()
        };
        let cam = {
            let ci = s.active_camera.unwrap();
            let ObjectData::Camera(c) = s.objects[ci].data else { unreachable!() };
            RasterCamera::from_camera(&s.world_matrix(ci), &c, st.width, st.height)
        };
        let mut ee = Eevee::new(EeveeScene::new(&s, false), &st);
        ee.set_view(cam);
        ee.add_sample();
        let mut times = Vec::new();
        for _ in 0..5 {
            ee.reset();
            let t0 = Instant::now();
            ee.add_sample();
            black_box(ee.samples());
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        summarize("eevee_volumes_fog_transp_256x144_1t", times);
    }
}
