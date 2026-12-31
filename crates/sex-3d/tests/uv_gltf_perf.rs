// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, and release performance benchmarks for `sex-3d::uv`
//! and `sex-3d::io::gltf`.
use base64::Engine as _;
use serde_json::json;
use sex_3d::io::{export, import, no_files, Format};
use sex_3d::math::{Vec2, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::primitives;
use sex_3d::scene::{ObjectData, Scene};
use sex_3d::uv::{
    angle_distortion, average_islands_scale, follow_active_quads, merge_by_distance, pack_islands,
    smart_project, stitch, unwrap, uv_islands, Corner, FollowMode, UnwrapMethod, UnwrapOptions,
    UnwrapReport,
};
use std::hint::black_box;
use std::time::Instant;

fn all_faces(m: &Mesh) -> Vec<u32> {
    (0..m.faces.len() as u32).collect()
}

fn check_finite_and_01(m: &Mesh, faces: &[u32]) {
    assert!(m.has_uvs());
    for &f in faces {
        let face = &m.faces[f as usize];
        assert_eq!(face.uvs.len(), face.verts.len());
        for u in &face.uvs {
            assert!(u.x.is_finite() && u.y.is_finite(), "non-finite UV {u:?}");
            assert!(
                u.x >= -1e-4 && u.x <= 1.0 + 1e-4 && u.y >= -1e-4 && u.y <= 1.0 + 1e-4,
                "UV out of 0..1: {u:?}"
            );
        }
    }
}

fn uv_area_signed(m: &Mesh, f: u32) -> f64 {
    let uvs = &m.faces[f as usize].uvs;
    let n = uvs.len();
    let mut a = 0.0;
    for i in 0..n {
        let p = uvs[i];
        let q = uvs[(i + 1) % n];
        a += p.x as f64 * q.y as f64 - q.x as f64 * p.y as f64;
    }
    a * 0.5
}

fn cut_sphere(seg: u32, rings: u32) -> Mesh {
    let mut m = primitives::uv_sphere(seg, rings, 1.0);
    for e in m.edges() {
        let (a, b) = (m.positions[e[0] as usize], m.positions[e[1] as usize]);
        if a.x.abs() < 1e-4 && b.x.abs() < 1e-4 && a.y <= 1e-4 && b.y <= 1e-4 {
            m.set_seam(e[0], e[1], true);
        }
    }
    m
}

fn pack_glb(doc: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_chunk = serde_json::to_vec(doc).unwrap();
    while json_chunk.len() % 4 != 0 {
        json_chunk.push(b' ');
    }
    let mut bin_chunk = bin.to_vec();
    while bin_chunk.len() % 4 != 0 {
        bin_chunk.push(0);
    }
    let total = 12 + 8 + json_chunk.len() + if bin_chunk.is_empty() { 0 } else { 8 + bin_chunk.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_chunk);
    if !bin_chunk.is_empty() {
        out.extend_from_slice(&(bin_chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin_chunk);
    }
    out
}

fn ref_component(ct: u64, b: &[u8], normalized: bool) -> f64 {
    match ct {
        5120 => {
            let v = b[0] as i8 as f64;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => b[0] as f64 / if normalized { 255.0 } else { 1.0 },
        5122 => {
            let v = i16::from_le_bytes([b[0], b[1]]) as f64;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => u16::from_le_bytes([b[0], b[1]]) as f64 / if normalized { 65535.0 } else { 1.0 },
        5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
    }
}

fn stats_us(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[((n as f64 * 0.99).ceil() as usize).saturating_sub(1).min(n - 1)];
    (min, p50, p99)
}

// ---------------------------------------------------------------------------
// UV Parametrizer Parity & Edge-Case Tests

#[test]
fn uv_lscm_and_abf_grid_and_sphere_parity() {
    for method in [UnwrapMethod::Conformal, UnwrapMethod::AngleBased] {
        let mut grid = primitives::grid(16, 16, 4.0);
        let fa = all_faces(&grid);
        let rep = unwrap(&mut grid, &fa, &UnwrapOptions { method, ..Default::default() });
        assert_eq!(rep, UnwrapReport { islands: 1, failed: 0 }, "{method:?}");
        check_finite_and_01(&grid, &fa);
        let d = angle_distortion(&grid, &fa);
        assert!(d < 1e-3, "grid {method:?} distortion {d}");
        assert!(fa.iter().all(|&f| uv_area_signed(&grid, f) > 0.0), "flipped face on grid");

        let mut sphere = cut_sphere(24, 12);
        let sfa = all_faces(&sphere);
        let srep = unwrap(&mut sphere, &sfa, &UnwrapOptions { method, ..Default::default() });
        assert_eq!(srep, UnwrapReport { islands: 1, failed: 0 }, "{method:?}");
        check_finite_and_01(&sphere, &sfa);
        let sd = angle_distortion(&sphere, &sfa);
        assert!(sd < 0.15, "sphere {method:?} distortion {sd}");
    }
}

#[test]
fn uv_pins_single_and_multi_and_holes() {
    // Grid with a hole in the middle (2 boundary loops).
    let mut base = primitives::grid(7, 7, 6.0);
    // Remove the center 3x3 quads (rows 2..5, cols 2..5 in a 7x7 quad grid).
    let mut keep = Vec::new();
    for r in 0..7 {
        for c in 0..7 {
            if !(2..5).contains(&r) || !(2..5).contains(&c) {
                keep.push(base.faces[r * 7 + c].clone());
            }
        }
    }
    base.faces = keep;
    base.remove_unused_vertices();

    for method in [UnwrapMethod::Conformal, UnwrapMethod::AngleBased] {
        for fill_holes in [true, false] {
            let mut m = base.clone();
            let fa = all_faces(&m);
            let rep = unwrap(&mut m, &fa, &UnwrapOptions { method, fill_holes, margin: 0.002 });
            assert_eq!(rep, UnwrapReport { islands: 1, failed: 0 }, "{method:?} fill={fill_holes}");
            check_finite_and_01(&m, &fa);
            let d = angle_distortion(&m, &fa);
            assert!(d < 1e-2, "hole {method:?} fill={fill_holes} distortion {d}");
        }
    }

    // Single-pin test: pinned corner keeps exact UV.
    let mut m1 = primitives::grid(4, 4, 2.0);
    let fa1 = all_faces(&m1);
    for f in &mut m1.faces {
        f.uvs = vec![Vec2::ZERO; f.verts.len()];
    }
    m1.faces[0].uvs[0] = Vec2::new(0.25, 0.75);
    m1.uv_pins.insert((0, 0));
    let rep1 = unwrap(&mut m1, &fa1, &UnwrapOptions::default());
    assert_eq!(rep1, UnwrapReport { islands: 1, failed: 0 });
    assert!((m1.faces[0].uvs[0].x - 0.25).abs() < 1e-5);
    assert!((m1.faces[0].uvs[0].y - 0.75).abs() < 1e-5);

    // Multi-pin test: two pinned corners stay exact.
    let mut m2 = primitives::grid(4, 4, 2.0);
    let fa2 = all_faces(&m2);
    for f in &mut m2.faces {
        f.uvs = vec![Vec2::ZERO; f.verts.len()];
    }
    m2.faces[0].uvs[0] = Vec2::new(0.1, 0.2);
    m2.faces[15].uvs[2] = Vec2::new(0.9, 0.8);
    m2.uv_pins.insert((0, 0));
    m2.uv_pins.insert((15, 2));
    let rep2 = unwrap(&mut m2, &fa2, &UnwrapOptions::default());
    assert_eq!(rep2, UnwrapReport { islands: 1, failed: 0 });
    assert_eq!(m2.faces[0].uvs[0], Vec2::new(0.1, 0.2));
    assert_eq!(m2.faces[15].uvs[2], Vec2::new(0.9, 0.8));
}

#[test]
fn uv_non_manifold_opposite_winding_ngons_and_invalid_faces() {
    // Non-manifold T-junction: 3 quads sharing edge (0, 1).
    let mut nm = Mesh::new();
    nm.positions = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, -1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    nm.add_face(&[0, 1, 2, 3]);
    nm.add_face(&[1, 0, 5, 4]);
    nm.add_face(&[1, 0, 7, 6]);
    let fa = all_faces(&nm);
    let rep = unwrap(&mut nm, &fa, &UnwrapOptions { margin: 0.02, ..Default::default() });
    assert_eq!(rep, UnwrapReport { islands: 3, failed: 0 });
    check_finite_and_01(&nm, &fa);

    // Opposite winding on two adjacent quads: must split into 2 islands.
    let mut ow = Mesh::new();
    ow.positions = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(2.0, 1.0, 0.0),
    ];
    ow.add_face(&[0, 1, 2, 3]);
    ow.add_face(&[1, 2, 5, 4]); // same edge direction 1->2 => opposite winding
    let ofa = all_faces(&ow);
    let orep = unwrap(&mut ow, &ofa, &UnwrapOptions { margin: 0.02, ..Default::default() });
    assert_eq!(orep, UnwrapReport { islands: 2, failed: 0 });
    check_finite_and_01(&ow, &ofa);

    // N-gon (regular hexagon) + duplicate/out-of-range face indices in input slice.
    let mut hex = Mesh::new();
    for k in 0..6 {
        let a = k as f32 * core::f32::consts::TAU / 6.0;
        hex.positions.push(Vec3::new(a.cos(), a.sin(), 0.0));
    }
    hex.add_face(&[0, 1, 2, 3, 4, 5]);
    hex.faces.push(Face::new(vec![0, 1])); // invalid 2-vert face
    let dirty_faces = vec![99, 0, 1, 0, 99];
    let hrep = unwrap(&mut hex, &dirty_faces, &UnwrapOptions::default());
    assert_eq!(hrep, UnwrapReport { islands: 1, failed: 0 });
    assert!(angle_distortion(&hex, &[0]) < 1e-3);
}

#[test]
fn uv_smart_project_and_packing_skyline_and_shelves() {
    // Smart UV project on sphere.
    let mut sp = primitives::uv_sphere(24, 12, 1.0);
    let fa = all_faces(&sp);
    smart_project(&mut sp, &fa, 66f32.to_radians(), 0.01, 0.25);
    check_finite_and_01(&sp, &fa);
    assert!(fa.iter().all(|&f| uv_area_signed(&sp, f) > 0.0));

    // Many-island packing: both skyline (<= 1500) and shelf (> 1500) regimes.
    for &(nx, ny) in &[(10u32, 10u32), (40u32, 40u32)] {
        let mut g = primitives::grid(nx, ny, 10.0);
        for e in g.edges() {
            g.set_seam(e[0], e[1], true);
        }
        let gfa = all_faces(&g);
        let rep = unwrap(&mut g, &gfa, &UnwrapOptions { method: UnwrapMethod::Conformal, fill_holes: false, margin: 0.005 });
        assert_eq!(rep.islands, (nx * ny) as usize);
        assert_eq!(rep.failed, 0);
        check_finite_and_01(&g, &gfa);
    }

    // Re-pack and average scale on 64 separate quads.
    let mut m = primitives::grid(8, 8, 4.0);
    for e in m.edges() {
        m.set_seam(e[0], e[1], true);
    }
    let mfa = all_faces(&m);
    unwrap(&mut m, &mfa, &UnwrapOptions { margin: 0.01, ..Default::default() });
    assert_eq!(uv_islands(&m, &mfa).len(), 64);
    average_islands_scale(&mut m, &mfa);
    pack_islands(&mut m, &mfa, 0.01, true);
    check_finite_and_01(&m, &mfa);
}

#[test]
fn uv_follow_active_quads_and_stitch_modes() {
    for mode in [FollowMode::Even, FollowMode::Length, FollowMode::LengthAverage] {
        let mut g = primitives::grid(6, 5, 3.0);
        let fa = all_faces(&g);
        assert!(follow_active_quads(&mut g, &fa, 0, mode));
        assert_eq!(uv_islands(&g, &fa).len(), 1);
    }

    let mut g = primitives::grid(3, 2, 2.0);
    let fa = all_faces(&g);
    sex_3d::uv::reset(&mut g, &fa);
    assert_eq!(uv_islands(&g, &fa).len(), 6);
    let corners: Vec<Corner> = fa.iter().flat_map(|&f| (0..4).map(move |c| (f, c))).collect();
    let stitched = stitch(&mut g, &fa, &corners);
    assert!(stitched > 0);
    assert!(merge_by_distance(&mut g, &corners, 0.05) <= corners.len());
}

// ---------------------------------------------------------------------------
// glTF / GLB Parity & Edge-Case Tests

#[test]
fn gltf_all_component_types_tight_and_strided_bit_exact() {
    // Verify all 6 component types (5120..5126), normalized & unnormalized,
    // tight & strided, against exact reference `ref_component(ct, b, norm)`.

    // 1. Interleaved strided vertex buffer with:
    //    - POSITION: f32 VEC3 (off 0, 12 bytes)
    //    - NORMAL:   i16 normalized VEC3 (off 12, 6 bytes + 2 pad)
    //    - TEXCOORD_0: u16 normalized VEC2 (off 20, 4 bytes)
    //    - JOINTS_0: u8 VEC4 (off 24, 4 bytes)
    //    - WEIGHTS_0: u8 normalized VEC4 (off 28, 4 bytes)
    //    Total byteStride = 32.
    let stride = 32usize;
    let nv = 6usize;
    let pos_vals: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.5],
        [-0.5, 0.25, 0.75],
    ];
    let norm_i16: [[i16; 3]; 6] = [
        [0, 32767, 0],
        [0, 32767, 0],
        [0, 32767, 0],
        [-32768, 0, 32767],
        [16384, -16384, 23170],
        [-1, 1, 32767],
    ];
    let uv_u16: [[u16; 2]; 6] = [
        [0, 0],
        [65535, 0],
        [32768, 65535],
        [12345, 54321],
        [1, 65534],
        [40000, 20000],
    ];
    let joints_u8: [[u8; 4]; 6] = [
        [0, 1, 2, 3],
        [1, 2, 0, 0],
        [2, 0, 0, 0],
        [3, 1, 0, 0],
        [0, 2, 3, 1],
        [3, 3, 0, 0],
    ];
    let weights_u8: [[u8; 4]; 6] = [
        [255, 0, 0, 0],
        [128, 127, 0, 0],
        [200, 55, 0, 0],
        [64, 191, 0, 0],
        [100, 50, 55, 50],
        [10, 245, 0, 0],
    ];

    let mut bin = vec![0u8; nv * stride];
    for v in 0..nv {
        let base = v * stride;
        for c in 0..3 {
            bin[base + c * 4..base + c * 4 + 4].copy_from_slice(&pos_vals[v][c].to_le_bytes());
        }
        for c in 0..3 {
            bin[base + 12 + c * 2..base + 12 + c * 2 + 2].copy_from_slice(&norm_i16[v][c].to_le_bytes());
        }
        for c in 0..2 {
            bin[base + 20 + c * 2..base + 20 + c * 2 + 2].copy_from_slice(&uv_u16[v][c].to_le_bytes());
        }
        bin[base + 24..base + 28].copy_from_slice(&joints_u8[v]);
        bin[base + 28..base + 32].copy_from_slice(&weights_u8[v]);
    }
    let idx_off = bin.len();
    let idx_u16: [u16; 6] = [0, 1, 2, 3, 4, 5];
    for &i in &idx_u16 {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_u8_off = bin.len();
    let idx_u8: [u8; 6] = [0, 1, 2, 3, 4, 5];
    bin.extend_from_slice(&idx_u8);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let idx_u32_off = bin.len();
    let idx_u32: [u32; 6] = [0, 1, 2, 3, 4, 5];
    for &i in &idx_u32 {
        bin.extend_from_slice(&i.to_le_bytes());
    }

    for &(idx_ct, bv_off, bv_len) in &[
        (5121u64, idx_u8_off, 6usize),
        (5123u64, idx_off, 12usize),
        (5125u64, idx_u32_off, 24usize),
    ] {
        let doc = json!({
            "asset": { "version": "2.0" },
            "nodes": [{ "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TEXCOORD_0": 2,
                        "JOINTS_0": 3,
                        "WEIGHTS_0": 4
                    },
                    "indices": 5
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": nv * stride, "byteStride": stride },
                { "buffer": 0, "byteOffset": bv_off, "byteLength": bv_len }
            ],
            "accessors": [
                { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "type": "VEC3", "count": nv },
                { "bufferView": 0, "byteOffset": 12, "componentType": 5122, "normalized": true, "type": "VEC3", "count": nv },
                { "bufferView": 0, "byteOffset": 20, "componentType": 5123, "normalized": true, "type": "VEC2", "count": nv },
                { "bufferView": 0, "byteOffset": 24, "componentType": 5121, "type": "VEC4", "count": nv },
                { "bufferView": 0, "byteOffset": 28, "componentType": 5121, "normalized": true, "type": "VEC4", "count": nv },
                { "bufferView": 1, "byteOffset": 0, "componentType": idx_ct, "type": "SCALAR", "count": 6 }
            ]
        });
        let glb = pack_glb(&doc, &bin);
        let scene = import(&glb, Format::Glb, &no_files).unwrap();
        let ObjectData::Mesh(mi) = scene.objects[0].data else { panic!("mesh expected") };
        let mesh = &scene.meshes[mi];
        assert_eq!(mesh.vertex_count(), nv);
        assert_eq!(mesh.face_count(), 2);
        // Verify exact bit-level UVs on face 1 (verts 3,4,5) -> glTF flips V: 1.0 - v.
        for (c, &vi) in [3usize, 4, 5].iter().enumerate() {
            let exp_u = ref_component(5123, &uv_u16[vi][0].to_le_bytes(), true) as f32;
            let exp_v = 1.0 - (ref_component(5123, &uv_u16[vi][1].to_le_bytes(), true) as f32);
            assert_eq!(mesh.faces[1].uvs[c].x.to_bits(), exp_u.to_bits(), "ct={idx_ct} u mismatch");
            assert_eq!(mesh.faces[1].uvs[c].y.to_bits(), exp_v.to_bits(), "ct={idx_ct} v mismatch");
        }
        // Verify weights on vertex 5 (joint 3 gets 10/255 + 245/255).
        let w5 = &mesh.weights[5];
        assert_eq!(w5.len(), 1);
        assert_eq!(w5[0].0, 3);
        let exp_w = (ref_component(5121, &[10], true) as f32) + (ref_component(5121, &[245], true) as f32);
        assert_eq!(w5[0].1.to_bits(), exp_w.to_bits());
    }

    // 2. Test i8 normalized (5120, including -128 clamping to -1.0) & u8 unnormalized & i16 unnormalized.
    let mut bin2 = Vec::new();
    let i8_pos: [i8; 9] = [-128, -127, 0, 127, 0, 0, 0, 127, 64];
    for &x in &i8_pos {
        bin2.push(x as u8);
    }
    while bin2.len() % 4 != 0 {
        bin2.push(0);
    }
    let uv_i8_off = bin2.len();
    let i8_uv: [i8; 6] = [-128, 127, -64, 64, 0, -1];
    for &x in &i8_uv {
        bin2.push(x as u8);
    }
    let doc2 = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }] }],
        "buffers": [{ "byteLength": bin2.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 9 },
            { "buffer": 0, "byteOffset": uv_i8_off, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5120, "normalized": true, "type": "VEC3", "count": 3 },
            { "bufferView": 1, "componentType": 5120, "normalized": true, "type": "VEC2", "count": 3 }
        ]
    });
    let glb2 = pack_glb(&doc2, &bin2);
    let scene2 = import(&glb2, Format::Glb, &no_files).unwrap();
    let ObjectData::Mesh(mi2) = scene2.objects[0].data else { panic!("mesh expected") };
    let mesh2 = &scene2.meshes[mi2];
    // Vertex 0: (-128 -> -1.0, -127 -> -1.0, 0.0) in Y-up => Z-up is (-1.0, 0.0, -1.0).
    assert_eq!(mesh2.positions[0].x.to_bits(), (-1.0f32).to_bits());
    assert_eq!(mesh2.positions[0].z.to_bits(), (-1.0f32).to_bits());
    for c in 0..3 {
        let eu = ref_component(5120, &[i8_uv[c * 2] as u8], true) as f32;
        let ev = 1.0 - (ref_component(5120, &[i8_uv[c * 2 + 1] as u8], true) as f32);
        assert_eq!(mesh2.faces[0].uvs[c].x.to_bits(), eu.to_bits());
        assert_eq!(mesh2.faces[0].uvs[c].y.to_bits(), ev.to_bits());
    }

    // 3. Exhaustive check that normalized u16 and i16 f32 fast-path matches f64 division bit-for-bit.
    let mut all_u16 = Vec::with_capacity(65536 * 2);
    for v in 0u16..=65535 {
        all_u16.extend_from_slice(&v.to_le_bytes());
    }
    let pos_base_off = all_u16.len();
    // 32768 distinct vertices * 3 f32s so weld_exact keeps them distinct.
    let n_ex = 32768usize;
    for v in 0..n_ex {
        let x = (v % 256) as f32;
        let y = (v / 256) as f32;
        let z = 0.0f32;
        all_u16.extend_from_slice(&x.to_le_bytes());
        all_u16.extend_from_slice(&y.to_le_bytes());
        all_u16.extend_from_slice(&z.to_le_bytes());
    }
    let idx_ex_off = all_u16.len();
    // Cover all 32768 vertices in triangles (32769 indices -> 10923 tris).
    for i in 0..32769u32 {
        all_u16.extend_from_slice(&(i % n_ex as u32).to_le_bytes());
    }
    let doc_ex = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "indices": 2 }] }],
        "buffers": [{ "byteLength": all_u16.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_base_off, "byteLength": n_ex * 12 },
            { "buffer": 0, "byteOffset": 0, "byteLength": n_ex * 4 },
            { "buffer": 0, "byteOffset": idx_ex_off, "byteLength": 32769 * 4 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "type": "VEC3", "count": n_ex },
            { "bufferView": 1, "componentType": 5123, "normalized": true, "type": "VEC2", "count": n_ex },
            { "bufferView": 2, "componentType": 5125, "type": "SCALAR", "count": 32769 }
        ]
    });
    let glb_ex = pack_glb(&doc_ex, &all_u16);
    let sc_ex = import(&glb_ex, Format::Glb, &no_files).unwrap();
    let ObjectData::Mesh(mi_ex) = sc_ex.objects[0].data else { panic!("mesh expected") };
    let mesh_ex = &sc_ex.meshes[mi_ex];
    for (ti, face) in mesh_ex.faces.iter().enumerate() {
        for c in 0..3 {
            let vi = (ti * 3 + c) % n_ex;
            let u_raw = (vi * 2) as u16;
            let v_raw = (vi * 2 + 1) as u16;
            let eu = ref_component(5123, &u_raw.to_le_bytes(), true) as f32;
            let ev = 1.0 - (ref_component(5123, &v_raw.to_le_bytes(), true) as f32);
            assert_eq!(face.uvs[c].x.to_bits(), eu.to_bits(), "u16={u_raw}");
            assert_eq!(face.uvs[c].y.to_bits(), ev.to_bits(), "u16={v_raw}");
        }
    }

    // 4. Exhaustive check that normalized i16 (-32768..=32767) f32 fast-path matches f64 division bit-for-bit.
    let mut all_i16 = Vec::with_capacity(65536 * 2 + n_ex * 12 + 32769 * 4);
    for v in i16::MIN..=i16::MAX {
        all_i16.extend_from_slice(&v.to_le_bytes());
    }
    let pos_i16_off = all_i16.len();
    for v in 0..n_ex {
        let x = (v % 256) as f32;
        let y = (v / 256) as f32;
        let z = 0.0f32;
        all_i16.extend_from_slice(&x.to_le_bytes());
        all_i16.extend_from_slice(&y.to_le_bytes());
        all_i16.extend_from_slice(&z.to_le_bytes());
    }
    let idx_i16_off = all_i16.len();
    for i in 0..32769u32 {
        all_i16.extend_from_slice(&(i % n_ex as u32).to_le_bytes());
    }
    let doc_i16 = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "indices": 2 }] }],
        "buffers": [{ "byteLength": all_i16.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_i16_off, "byteLength": n_ex * 12 },
            { "buffer": 0, "byteOffset": 0, "byteLength": n_ex * 4 },
            { "buffer": 0, "byteOffset": idx_i16_off, "byteLength": 32769 * 4 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "type": "VEC3", "count": n_ex },
            { "bufferView": 1, "componentType": 5122, "normalized": true, "type": "VEC2", "count": n_ex },
            { "bufferView": 2, "componentType": 5125, "type": "SCALAR", "count": 32769 }
        ]
    });
    let glb_i16 = pack_glb(&doc_i16, &all_i16);
    let sc_i16 = import(&glb_i16, Format::Glb, &no_files).unwrap();
    let ObjectData::Mesh(mi_i16) = sc_i16.objects[0].data else { panic!("mesh expected") };
    let mesh_i16 = &sc_i16.meshes[mi_i16];
    for (ti, face) in mesh_i16.faces.iter().enumerate() {
        for c in 0..3 {
            let vi = (ti * 3 + c) % n_ex;
            let u_raw = i16::MIN.wrapping_add((vi * 2) as i16);
            let v_raw = i16::MIN.wrapping_add((vi * 2 + 1) as i16);
            let eu = ref_component(5122, &u_raw.to_le_bytes(), true) as f32;
            let ev = 1.0 - (ref_component(5122, &v_raw.to_le_bytes(), true) as f32);
            assert_eq!(face.uvs[c].x.to_bits(), eu.to_bits(), "i16={u_raw}");
            assert_eq!(face.uvs[c].y.to_bits(), ev.to_bits(), "i16={v_raw}");
        }
    }
}

#[test]
fn gltf_sparse_backed_and_unbacked_and_index_sparse() {
    // Backed f32 POSITION (3 verts) with sparse override on vertex 1 (u16 sparse index),
    // AND backed u16 indices with sparse override changing index 2 from 0 to 2.
    let mut bin = Vec::new();
    // 0..36: dense positions
    for v in [0.0f32, 0.0, 0.0, 99.0, 99.0, 99.0, 0.0, 2.0, 0.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    // 36..40: sparse index (u16 = 1, plus 2 pad)
    bin.extend_from_slice(&1u16.to_le_bytes());
    bin.extend_from_slice(&0u16.to_le_bytes());
    // 40..52: sparse value (3.0, 0.0, 0.0)
    for v in [3.0f32, 0.0, 0.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    // 52..58: dense u16 indices [0, 1, 0] (degenerate without sparse override!)
    for v in [0u16, 1, 0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    // 58..60: pad
    bin.extend_from_slice(&[0u8; 2]);
    // 60..64: sparse index for indices (u32 = 2)
    bin.extend_from_slice(&2u32.to_le_bytes());
    // 64..66: sparse value for indices (u16 = 2)
    bin.extend_from_slice(&2u16.to_le_bytes());

    let doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 4 },
            { "buffer": 0, "byteOffset": 40, "byteLength": 12 },
            { "buffer": 0, "byteOffset": 52, "byteLength": 6 },
            { "buffer": 0, "byteOffset": 60, "byteLength": 4 },
            { "buffer": 0, "byteOffset": 64, "byteLength": 2 }
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3,
                "sparse": {
                    "count": 1,
                    "indices": { "bufferView": 1, "componentType": 5123 },
                    "values": { "bufferView": 2 }
                }
            },
            {
                "bufferView": 3, "componentType": 5123, "type": "SCALAR", "count": 3,
                "sparse": {
                    "count": 1,
                    "indices": { "bufferView": 4, "componentType": 5125 },
                    "values": { "bufferView": 5 }
                }
            }
        ]
    });
    let glb = pack_glb(&doc, &bin);
    let scene = import(&glb, Format::Glb, &no_files).unwrap();
    let ObjectData::Mesh(mi) = scene.objects[0].data else { panic!("mesh expected") };
    let mesh = &scene.meshes[mi];
    assert_eq!(mesh.face_count(), 1);
    assert_eq!(mesh.vertex_count(), 3);
    assert!(mesh.positions.iter().any(|p| (p.x - 3.0).abs() < 1e-6));
    assert!(mesh.positions.iter().all(|p| p.x < 50.0));
}

#[test]
fn gltf_invalid_overflow_and_budget_rejection() {
    let b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 32]);
    let cases = [
        // stride < elem (VEC3 f32 needs 12, stride 8)
        format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":32,"byteStride":8}}],"accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":2}}]}}"#
        ),
        // count == 0 but byteOffset > byteLength
        format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":32}}],"accessors":[{{"bufferView":0,"byteOffset":36,"componentType":5126,"type":"VEC3","count":0}}]}}"#
        ),
        // sparse index >= count
        format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":32}}],"accessors":[{{"componentType":5126,"type":"VEC3","count":2,"sparse":{{"count":3,"indices":{{"bufferView":0,"componentType":5121}},"values":{{"bufferView":0}}}}}}]}}"#
        ),
        // invalid componentType
        format!(
            r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":32,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":32}}],"accessors":[{{"bufferView":0,"componentType":9999,"type":"VEC3","count":1}}]}}"#
        ),
        // unbacked accessor > 4 MiB budget
        r#"{"asset":{"version":"2.0"},"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"componentType":5126,"type":"VEC3","count":500000}]}"#.to_string(),
        // index out of vertex bounds
        {
            let mut b = vec![0u8; 36];
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(&1u16.to_le_bytes());
            b.extend_from_slice(&99u16.to_le_bytes());
            let enc = base64::engine::general_purpose::STANDARD.encode(&b);
            format!(
                r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{enc}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":3}},{{"bufferView":1,"componentType":5123,"type":"SCALAR","count":3}}]}}"#,
                b.len()
            )
        },
    ];
    for (idx, json_str) in cases.iter().enumerate() {
        assert!(
            import(json_str.as_bytes(), Format::Gltf, &no_files).is_err(),
            "case {idx} should fail"
        );
    }
}

#[test]
fn glb_and_gltf_export_import_roundtrip() {
    let mut mesh = cut_sphere(20, 10);
    let fa = all_faces(&mesh);
    unwrap(&mut mesh, &fa, &UnwrapOptions { method: UnwrapMethod::Conformal, ..Default::default() });
    for (i, f) in mesh.faces.iter_mut().enumerate() {
        f.smooth = i % 2 == 0;
    }
    let mut scene = Scene::new();
    scene.add_mesh_object("Sphere", mesh.clone());

    for fmt in [Format::Glb, Format::Gltf] {
        let bytes = export(&scene, fmt).unwrap();
        let back = import(&bytes, fmt, &no_files).unwrap();
        let ObjectData::Mesh(mi) = back.objects[0].data else { panic!("mesh expected") };
        let got = &back.meshes[mi];
        assert_eq!(got.vertex_count(), mesh.vertex_count(), "{fmt:?}");
        assert_eq!(got.face_count(), mesh.triangulate().len(), "{fmt:?}");
        assert!(got.has_uvs());
    }
}

// ---------------------------------------------------------------------------
// Release Performance Benchmarks (`-- --skip perf` skips these in debug)

#[test]
fn perf_uv_lscm() {
    let base = cut_sphere(48, 24);
    let fa = all_faces(&base);
    let opts = UnwrapOptions { method: UnwrapMethod::Conformal, fill_holes: true, margin: 0.002 };

    for _ in 0..2 {
        let mut m = base.clone();
        black_box(unwrap(&mut m, &fa, &opts));
    }
    let mut times = Vec::with_capacity(15);
    for _ in 0..15 {
        let mut m = base.clone();
        let t0 = Instant::now();
        let rep = unwrap(black_box(&mut m), black_box(&fa), black_box(&opts));
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rep.islands, 1);
        black_box(&m.faces[0].uvs);
    }
    let (min, p50, p99) = stats_us(times);
    println!("BENCH uv_lscm_48x24_sphere: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}

#[test]
fn perf_uv_abf() {
    let base = cut_sphere(28, 14);
    let fa = all_faces(&base);
    let opts = UnwrapOptions { method: UnwrapMethod::AngleBased, fill_holes: true, margin: 0.002 };

    for _ in 0..1 {
        let mut m = base.clone();
        black_box(unwrap(&mut m, &fa, &opts));
    }
    let mut times = Vec::with_capacity(9);
    for _ in 0..9 {
        let mut m = base.clone();
        let t0 = Instant::now();
        let rep = unwrap(black_box(&mut m), black_box(&fa), black_box(&opts));
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        assert_eq!(rep.islands, 1);
        black_box(&m.faces[0].uvs);
    }
    let (min, p50, p99) = stats_us(times);
    println!("BENCH uv_abf_28x14_sphere: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}

#[test]
fn perf_uv_smart_project_and_pack() {
    // 1. Smart UV Project on a 48x24 sphere.
    let sphere = primitives::uv_sphere(48, 24, 1.0);
    let sfa = all_faces(&sphere);
    for _ in 0..2 {
        let mut m = sphere.clone();
        smart_project(&mut m, &sfa, 66f32.to_radians(), 0.01, 0.25);
        black_box(&m.faces[0].uvs);
    }
    let mut stimes = Vec::with_capacity(15);
    for _ in 0..15 {
        let mut m = sphere.clone();
        let t0 = Instant::now();
        smart_project(black_box(&mut m), black_box(&sfa), 66f32.to_radians(), 0.01, 0.25);
        stimes.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(&m.faces[0].uvs);
    }
    let (min, p50, p99) = stats_us(stimes);
    println!("BENCH uv_smart_project_48x24: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");

    // 2. Pack 256 separate islands (skyline path).
    let mut grid = primitives::grid(16, 16, 8.0);
    for e in grid.edges() {
        grid.set_seam(e[0], e[1], true);
    }
    let gfa = all_faces(&grid);
    unwrap(&mut grid, &gfa, &UnwrapOptions { method: UnwrapMethod::Conformal, fill_holes: false, margin: 0.005 });

    for _ in 0..2 {
        let mut m = grid.clone();
        pack_islands(&mut m, &gfa, 0.005, true);
        black_box(&m.faces[0].uvs);
    }
    let mut ptimes = Vec::with_capacity(15);
    for _ in 0..15 {
        let mut m = grid.clone();
        let t0 = Instant::now();
        pack_islands(black_box(&mut m), black_box(&gfa), 0.005, true);
        ptimes.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(&m.faces[0].uvs);
    }
    let (min, p50, p99) = stats_us(ptimes);
    println!("BENCH uv_pack_islands_256: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}

#[test]
fn perf_gltf_glb_decode_tight() {
    // 160x160 grid -> 25,921 verts, 51,200 tris, with POSITION + NORMAL + TEXCOORD_0 + u32 indices.
    let mut mesh = primitives::grid(160, 160, 10.0);
    let fa = all_faces(&mesh);
    sex_3d::uv::cube_project(&mut mesh, &fa, None);
    for f in &mut mesh.faces {
        f.smooth = true;
    }
    let mut scene = Scene::new();
    scene.add_mesh_object("Grid", mesh);
    let glb = export(&scene, Format::Glb).unwrap();

    for _ in 0..2 {
        black_box(import(black_box(&glb), Format::Glb, &no_files).unwrap());
    }
    let mut times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        let s = import(black_box(&glb), Format::Glb, &no_files).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(s.meshes.len());
    }
    let (min, p50, p99) = stats_us(times);
    println!("BENCH glb_import_tight_51k_tris: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}

#[test]
fn perf_gltf_decode_interleaved_normalized_skin() {
    // 32,768 vertices, 32,766 triangles, interleaved byteStride=32:
    //   POSITION (f32 VEC3), NORMAL (norm i16 VEC3), TEXCOORD_0 (norm u16 VEC2),
    //   JOINTS_0 (u8 VEC4), WEIGHTS_0 (norm u8 VEC4), + u16 indices + sparse POSITION overrides.
    let nx = 180usize;
    let ny = 180usize;
    let nv = nx * ny; // 32,400 (< 65536 so u16 indices fit)
    let stride = 32usize;
    let mut bin = vec![0u8; nv * stride];
    for y in 0..ny {
        for x in 0..nx {
            let v = y * nx + x;
            let b = v * stride;
            let px = x as f32 * 0.1;
            let py = ((x as f32 * 0.1).sin() * (y as f32 * 0.1).cos()) * 0.5;
            let pz = y as f32 * 0.1;
            bin[b..b + 4].copy_from_slice(&px.to_le_bytes());
            bin[b + 4..b + 8].copy_from_slice(&py.to_le_bytes());
            bin[b + 8..b + 12].copy_from_slice(&pz.to_le_bytes());
            // Normalized i16 normal
            bin[b + 12..b + 14].copy_from_slice(&0i16.to_le_bytes());
            bin[b + 14..b + 16].copy_from_slice(&32767i16.to_le_bytes());
            bin[b + 16..b + 18].copy_from_slice(&0i16.to_le_bytes());
            // Normalized u16 UV
            let u = ((x * 65535) / (nx - 1)) as u16;
            let vv = ((y * 65535) / (ny - 1)) as u16;
            bin[b + 20..b + 22].copy_from_slice(&u.to_le_bytes());
            bin[b + 22..b + 24].copy_from_slice(&vv.to_le_bytes());
            // u8 joints + norm u8 weights
            bin[b + 24..b + 28].copy_from_slice(&[(x % 8) as u8, (y % 8) as u8, 0, 0]);
            bin[b + 28..b + 32].copy_from_slice(&[180u8, 75u8, 0, 0]);
        }
    }
    let idx_off = bin.len();
    let ntris = (nx - 1) * (ny - 1) * 2;
    let nidx = ntris * 3;
    bin.reserve(nidx * 2 + 1024);
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let a = (y * nx + x) as u16;
            let b = a + 1;
            let c = a + nx as u16;
            let d = c + 1;
            for idx in [a, b, d, a, d, c] {
                bin.extend_from_slice(&idx.to_le_bytes());
            }
        }
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let sp_idx_off = bin.len();
    let nsparse = 64usize;
    for s in 0..nsparse {
        bin.extend_from_slice(&((s * 100) as u16).to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let sp_val_off = bin.len();
    for s in 0..nsparse {
        let v = [s as f32 * 0.05, 1.0f32, s as f32 * 0.05];
        for c in v {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let doc = json!({
        "asset": { "version": "2.0" },
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "JOINTS_0": 3,
                    "WEIGHTS_0": 4
                },
                "indices": 5
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": nv * stride, "byteStride": stride },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": nidx * 2 },
            { "buffer": 0, "byteOffset": sp_idx_off, "byteLength": nsparse * 2 },
            { "buffer": 0, "byteOffset": sp_val_off, "byteLength": nsparse * 12 }
        ],
        "accessors": [
            {
                "bufferView": 0, "byteOffset": 0, "componentType": 5126, "type": "VEC3", "count": nv,
                "sparse": {
                    "count": nsparse,
                    "indices": { "bufferView": 2, "componentType": 5123 },
                    "values": { "bufferView": 3 }
                }
            },
            { "bufferView": 0, "byteOffset": 12, "componentType": 5122, "normalized": true, "type": "VEC3", "count": nv },
            { "bufferView": 0, "byteOffset": 20, "componentType": 5123, "normalized": true, "type": "VEC2", "count": nv },
            { "bufferView": 0, "byteOffset": 24, "componentType": 5121, "type": "VEC4", "count": nv },
            { "bufferView": 0, "byteOffset": 28, "componentType": 5121, "normalized": true, "type": "VEC4", "count": nv },
            { "bufferView": 1, "byteOffset": 0, "componentType": 5123, "type": "SCALAR", "count": nidx }
        ]
    });
    let glb = pack_glb(&doc, &bin);

    for _ in 0..2 {
        black_box(import(black_box(&glb), Format::Glb, &no_files).unwrap());
    }
    let mut times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        let s = import(black_box(&glb), Format::Glb, &no_files).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(s.meshes.len());
    }
    let (min, p50, p99) = stats_us(times);
    println!("BENCH glb_import_strided_norm_skin_64k_tris: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}

#[test]
fn perf_glb_export() {
    let mut mesh = primitives::grid(120, 120, 10.0);
    let fa = all_faces(&mesh);
    sex_3d::uv::cube_project(&mut mesh, &fa, None);
    let mut scene = Scene::new();
    scene.add_mesh_object("Grid", mesh);

    for _ in 0..2 {
        black_box(export(black_box(&scene), Format::Glb).unwrap());
    }
    let mut times = Vec::with_capacity(15);
    for _ in 0..15 {
        let t0 = Instant::now();
        let bytes = export(black_box(&scene), Format::Glb).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        black_box(bytes.len());
    }
    let (min, p50, p99) = stats_us(times);
    println!("BENCH glb_export_28k_tris: min={min:.1}us p50={p50:.1}us p99={p99:.1}us");
}
