// SPDX-License-Identifier: GPL-3.0-only
//! Parity, security, edge-case, and matched-load `--release` benchmark suite
//! for `sex_3d::io::fbx` and `sex_3d::io::blend`.

use core::hint::black_box;
use flate2::write::{GzEncoder, ZlibEncoder};
use flate2::Compression;
use sex_3d::armature::{Armature, Bone, PoseBone};
use sex_3d::io::blend::{export_blend, import_blend, import_blend_full, BlendAction, BlendExport, BlendFCurve, BlendKey, INTERP_BEZIER};
use sex_3d::io::{self, export, import, no_files, Format};
use sex_3d::math::{Mat4, Quat, Vec2, Vec3};
use sex_3d::mesh::{Face, KeyInterpolation, Mesh, ShapeKey};
use sex_3d::modifiers::Modifier;
use sex_3d::primitives;
use sex_3d::scene::{Camera, Image, Light, LightKind, Material, Object, ObjectData, ParentType, Scene, Transform};
use std::io::Write as _;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Helpers

fn approx_m(a: &Mat4, b: &Mat4, eps: f32) -> bool {
    a.to_cols_array().iter().zip(b.to_cols_array()).all(|(x, y)| (x - y).abs() < eps)
}

fn bench_stats<F: FnMut() -> usize>(label: &str, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        black_box(f());
    }
    let mut times_us = Vec::with_capacity(iters);
    let mut checksum = 0usize;
    for _ in 0..iters {
        let t0 = Instant::now();
        checksum ^= black_box(f());
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let min = times_us[0];
    let p50 = times_us[iters / 2];
    let p99 = times_us[((iters as f64) * 0.99).ceil().min((iters - 1) as f64) as usize];
    println!("BENCH {label}: min={min:.1}us p50={p50:.1}us p99={p99:.1}us (iters={iters}, chk={checksum})");
}

/// Build a rich multi-mesh scene with hierarchy, materials, texture, camera,
/// lights, armature, skinning, and loose edges.
fn build_rich_fbx_scene(seg_u: u32, seg_v: u32, grid_n: u32) -> Scene {
    let mut sc = Scene::new();
    let red = sc.add_material(Material {
        name: "RedMetal".into(),
        base_color: [0.8, 0.15, 0.1, 1.0],
        metallic: 0.35,
        roughness: 0.3,
        ..Default::default()
    });
    let mut img = Image::new("checker", 4, 4);
    img.pixels = (0..16)
        .map(|i| if (i + i / 4) % 2 == 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.1, 0.2, 0.3, 1.0] })
        .collect();
    sc.images.push(img);
    let tex_mat = sc.add_material(Material {
        name: "Checkered".into(),
        base_color_texture: Some(sc.images.len() - 1),
        roughness: 0.6,
        ..Default::default()
    });

    // 1. Torus with mixed smooth/flat faces, multi-material, and loose edge.
    let mut torus = primitives::torus(seg_u, seg_v, 1.5, 0.45);
    for (i, f) in torus.faces.iter_mut().enumerate() {
        f.material = (i % 2) as u16;
        f.smooth = i % 3 != 0;
    }
    if torus.positions.len() >= 2 {
        torus.loose_edges.push([0, 1]);
    }
    let ti = sc.add_mesh_object("Torus", torus);
    sc.objects[ti].materials = vec![red, tex_mat];
    sc.objects[ti].transform = Transform {
        location: Vec3::new(1.5, -2.0, 0.75),
        rotation: Quat::from_euler_xyz(0.25, -0.4, 0.8),
        scale: Vec3::new(1.0, 1.2, 0.9),
    };

    // 2. Grid mesh parented to Torus.
    let mut grid = primitives::grid(grid_n, grid_n, 4.0);
    for (i, f) in grid.faces.iter_mut().enumerate() {
        f.smooth = false;
        f.material = (i % 2) as u16;
    }
    let gi = sc.add_mesh_object("Ground", grid);
    sc.objects[gi].materials = vec![red, tex_mat];
    sc.objects[gi].parent = Some(ti);
    sc.objects[gi].transform.location = Vec3::new(0.0, 0.0, -1.5);

    // 3. Armature + skinned cylinder with multi-bone chain.
    let mut arm = Armature::default();
    let num_bones = 6usize;
    let mut prev = None;
    for bi in 0..num_bones {
        let z0 = bi as f32 * 0.5;
        let z1 = z0 + 0.5;
        let mut b = Bone::new(&format!("Bone{bi}"), Vec3::new(0.0, 0.0, z0), Vec3::new(0.0, 0.0, z1));
        b.parent = prev;
        prev = Some(arm.add_bone(b));
    }
    let ai = sc.add_armature("HeroRig", arm);
    let mut ao = Object::new("HeroRig", ObjectData::Armature(ai));
    ao.transform.location = Vec3::new(-3.0, 1.0, 0.0);
    let ao = sc.add_object(ao);

    let mut body = primitives::uv_sphere(seg_u, seg_v, 1.2);
    body.transform(&Mat4::translation(Vec3::new(0.0, 0.0, 1.5)));
    let groups: Vec<usize> = (0..num_bones).map(|bi| body.add_vertex_group(&format!("Bone{bi}"))).collect();
    for v in 0..body.positions.len() {
        let z = (body.positions[v].z / 3.0).clamp(0.0, 0.999) * (num_bones - 1) as f32;
        let b0 = (z.floor() as usize).min(num_bones - 2);
        let frac = z - b0 as f32;
        body.set_weight(v, groups[b0], 1.0 - frac);
        body.set_weight(v, groups[b0 + 1], frac);
    }
    let bo = sc.add_mesh_object("SkinnedBody", body);
    sc.objects[bo].materials = vec![red];
    let mut md = Modifier::with_defaults("Armature").unwrap();
    if let Modifier::Armature { object, .. } = &mut md {
        *object = "HeroRig".into();
    }
    sc.objects[bo].modifiers.push(md);
    sc.objects[bo].parent = Some(ao);
    sc.objects[bo].parent_type = ParentType::Armature;
    sc.objects[bo].transform.location = Vec3::new(0.5, 0.0, 0.0);

    // Bone-parented child empty.
    let mut hat = Object::new("Hat", ObjectData::Empty);
    hat.parent = Some(ao);
    hat.parent_type = ParentType::Bone;
    hat.parent_bone = format!("Bone{}", num_bones - 1);
    hat.transform.location = Vec3::new(0.0, 0.25, 0.0);
    sc.add_object(hat);

    // Camera + child empty + lights.
    let mut cam = Object::new("MainCam", ObjectData::Camera(Camera::default()));
    cam.transform.location = Vec3::new(6.0, -7.0, 4.0);
    cam.transform.rotation = Quat::from_euler_xyz(1.1, 0.0, 0.7);
    let cam_i = sc.add_object(cam);

    let mut cam_tag = Object::new("CamTag", ObjectData::Empty);
    cam_tag.parent = Some(cam_i);
    cam_tag.transform.location = Vec3::new(0.0, 0.5, -1.0);
    sc.add_object(cam_tag);

    let mut spot = Object::new(
        "KeySpot",
        ObjectData::Light(Light {
            kind: LightKind::Spot { angle: 0.75, blend: 0.2 },
            power: 600.0,
            color: Vec3::new(1.0, 0.92, 0.8),
            ..Default::default()
        }),
    );
    spot.transform.location = Vec3::new(-4.0, 3.0, 5.0);
    spot.transform.rotation = Quat::from_euler_xyz(0.5, 0.1, -0.4);
    sc.add_object(spot);

    let mut sun = Object::new(
        "SunLight",
        ObjectData::Light(Light {
            kind: LightKind::Sun,
            power: 3.5,
            color: Vec3::new(1.0, 0.98, 0.95),
            ..Default::default()
        }),
    );
    sun.transform.rotation = Quat::from_euler_xyz(0.3, 0.2, 0.1);
    sc.add_object(sun);

    sc
}

/// Build an ASCII FBX 7.4 document for a `nx x ny` quad grid with UVs,
/// normals (no Smoothing layer, exercising normal-based smooth heuristic),
/// and materials.
fn generate_ascii_fbx_grid(nx: usize, ny: usize) -> Vec<u8> {
    let nv = (nx + 1) * (ny + 1);
    let nf = nx * ny;
    let mut s = String::with_capacity(nv * 28 + nf * 48);
    s.push_str("; FBX 7.4.0 project file\nFBXHeaderExtension: {\n\tFBXVersion: 7400\n}\n");
    s.push_str("GlobalSettings: {\n\tProperties70: {\n");
    s.push_str("\t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",1\n");
    s.push_str("\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1\n");
    s.push_str("\t\tP: \"FrontAxis\", \"int\", \"Integer\", \"\",2\n");
    s.push_str("\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1\n");
    s.push_str("\t\tP: \"CoordAxis\", \"int\", \"Integer\", \"\",0\n");
    s.push_str("\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1\n");
    s.push_str("\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",100\n");
    s.push_str("\t}\n}\nObjects: {\n\tGeometry: 100, \"Geometry::Grid\", \"Mesh\" {\n");
    s.push_str(&format!("\t\tVertices: *{} {{\n\t\t\ta: ", nv * 3));
    for y in 0..=ny {
        for x in 0..=nx {
            if x > 0 || y > 0 {
                s.push(',');
            }
            let xf = x as f64 / nx as f64;
            let zf = y as f64 / ny as f64;
            let yf = ((xf * 3.14159).sin() * (zf * 3.14159).cos()) * 0.25;
            s.push_str(&format!("{xf:.4},{yf:.4},{zf:.4}"));
        }
    }
    s.push_str("\n\t\t}\n");
    s.push_str(&format!("\t\tPolygonVertexIndex: *{} {{\n\t\t\ta: ", nf * 4));
    let mut first = true;
    for y in 0..ny {
        for x in 0..nx {
            let v0 = y * (nx + 1) + x;
            let v1 = v0 + 1;
            let v2 = v1 + (nx + 1);
            let v3 = v0 + (nx + 1);
            if !first {
                s.push(',');
            }
            first = false;
            s.push_str(&format!("{v0},{v1},{v2},{}", -(v3 as isize) - 1));
        }
    }
    s.push_str("\n\t\t}\n");
    s.push_str("\t\tLayerElementNormal: 0 {\n\t\t\tMappingInformationType: \"ByVertice\"\n\t\t\tReferenceInformationType: \"Direct\"\n");
    s.push_str(&format!("\t\t\tNormals: *{} {{\n\t\t\t\ta: ", nv * 3));
    for i in 0..nv {
        if i > 0 {
            s.push(',');
        }
        s.push_str("0,1,0");
    }
    s.push_str("\n\t\t\t}\n\t\t}\n");
    s.push_str("\t\tLayerElementUV: 0 {\n\t\t\tMappingInformationType: \"ByVertice\"\n\t\t\tReferenceInformationType: \"Direct\"\n");
    s.push_str(&format!("\t\t\tUV: *{} {{\n\t\t\t\ta: ", nv * 2));
    for y in 0..=ny {
        for x in 0..=nx {
            if x > 0 || y > 0 {
                s.push(',');
            }
            s.push_str(&format!("{:.4},{:.4}", x as f64 / nx as f64, y as f64 / ny as f64));
        }
    }
    s.push_str("\n\t\t\t}\n\t\t}\n");
    s.push_str("\t\tLayerElementMaterial: 0 {\n\t\t\tMappingInformationType: \"AllSame\"\n\t\t\tReferenceInformationType: \"IndexToDirect\"\n\t\t\tMaterials: *1 {\n\t\t\t\ta: 0\n\t\t\t}\n\t\t}\n");
    s.push_str("\t}\n\tModel: 200, \"Model::Grid\", \"Mesh\" {\n\t\tProperties70: {\n\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",1,2,3\n\t\t}\n\t}\n");
    s.push_str("\tMaterial: 300, \"Material::MatA\", \"\" {\n\t\tProperties70: {\n\t\t\tP: \"DiffuseColor\", \"Color\", \"\", \"A\",0.7,0.3,0.2\n\t\t}\n\t}\n}\n");
    s.push_str("Connections: {\n\tC: \"OO\",200,0\n\tC: \"OO\",100,200\n\tC: \"OO\",300,200\n}\n");
    s.into_bytes()
}

/// Build a synthetic legacy `.blend` file (MVert/MEdge/MPoly/MLoop/MLoopUV)
/// with configurable grid size, pointer size (4 or 8), and endianness.
fn build_legacy_blend(nx: usize, ny: usize, ptr_size: usize, big: bool) -> Vec<u8> {
    let put_u16 = |out: &mut Vec<u8>, v: u16| out.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
    let put_i32 = |out: &mut Vec<u8>, v: i32| out.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
    let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
    let put_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
    let put_f32 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&if big { v.to_be_bytes() } else { v.to_le_bytes() });
    let put_ptr = |out: &mut Vec<u8>, v: u64| {
        if ptr_size == 4 {
            put_u32(out, v as u32);
        } else {
            put_u64(out, v);
        }
    };
    let align4 = |out: &mut Vec<u8>| {
        while out.len() % 4 != 0 {
            out.push(0);
        }
    };

    // Types & sizes.
    let ps = ptr_size as u16;
    let types: Vec<(&str, u16)> = vec![
        ("char", 1),
        ("short", 2),
        ("int", 4),
        ("float", 4),
        ("void", 0),
        ("ID", 66),              // name[66]
        ("MVert", 16),           // co[3] (12) + flag (4)
        ("MEdge", 8),            // v1 (4) + v2 (4)
        ("MPoly", 16),           // loopstart (4) + totloop (4) + mat_nr (2) + flag (2) + _pad (4)
        ("MLoop", 8),            // v (4) + e (4)
        ("MLoopUV", 8),          // uv[2] (8)
        ("Mesh", 66 + 2 + 16 + 5 * ps), // id(66) + _pad0(2) + totvert/totedge/totpoly/totloop(16) + 5 ptrs
        ("Object", 66 + 2 + 2 + 2 + 12 + 12 + 12 + 4 + ps), // id(66)+_pad0(2)+type(2)+rotmode(2)+loc(12)+rot(12)+scale(12)+_pad1(4)+*data
    ];
    let tidx = |n: &str| types.iter().position(|t| t.0 == n).unwrap() as u16;

    let structs: Vec<(&str, Vec<(&str, &str)>)> = vec![
        ("ID", vec![("char", "name[66]")]),
        ("MVert", vec![("float", "co[3]"), ("int", "flag")]),
        ("MEdge", vec![("int", "v1"), ("int", "v2")]),
        ("MPoly", vec![("int", "loopstart"), ("int", "totloop"), ("short", "mat_nr"), ("short", "flag"), ("int", "_pad")]),
        ("MLoop", vec![("int", "v"), ("int", "e")]),
        ("MLoopUV", vec![("float", "uv[2]")]),
        (
            "Mesh",
            vec![
                ("ID", "id"),
                ("char", "_pad0[2]"),
                ("int", "totvert"),
                ("int", "totedge"),
                ("int", "totpoly"),
                ("int", "totloop"),
                ("MVert", "*mvert"),
                ("MEdge", "*medge"),
                ("MPoly", "*mpoly"),
                ("MLoop", "*mloop"),
                ("MLoopUV", "*mloopuv"),
            ],
        ),
        (
            "Object",
            vec![
                ("ID", "id"),
                ("char", "_pad0[2]"),
                ("short", "type"),
                ("short", "rotmode"),
                ("float", "loc[3]"),
                ("float", "rot[3]"),
                ("float", "scale[3]"),
                ("int", "_pad1"),
                ("void", "*data"),
            ],
        ),
    ];
    let sidx = |n: &str| structs.iter().position(|s| s.0 == n).unwrap() as i32;

    let mut names: Vec<&str> = Vec::new();
    for (_, ms) in &structs {
        for (_, mn) in ms {
            if !names.contains(mn) {
                names.push(mn);
            }
        }
    }
    let nidx = |n: &str| names.iter().position(|&x| x == n).unwrap() as u16;

    let mut dna = Vec::new();
    dna.extend_from_slice(b"SDNANAME");
    put_u32(&mut dna, names.len() as u32);
    for n in &names {
        dna.extend_from_slice(n.as_bytes());
        dna.push(0);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"TYPE");
    put_u32(&mut dna, types.len() as u32);
    for (t, _) in &types {
        dna.extend_from_slice(t.as_bytes());
        dna.push(0);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"TLEN");
    for (_, sz) in &types {
        put_u16(&mut dna, *sz);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"STRC");
    put_u32(&mut dna, structs.len() as u32);
    for (sn, ms) in &structs {
        put_u16(&mut dna, tidx(sn));
        put_u16(&mut dna, ms.len() as u16);
        for (mt, mn) in ms {
            put_u16(&mut dna, tidx(mt));
            put_u16(&mut dna, nidx(mn));
        }
    }

    let nv = (nx + 1) * (ny + 1) + 1; // +1 extra vertex for a loose edge
    let nf = nx * ny;
    let nl = nf * 4;
    let ne_grid = ny * (nx + 1) + nx * (ny + 1);
    let ne = ne_grid + 1; // +1 loose edge

    let mut mvert = Vec::with_capacity(nv * 16);
    for y in 0..=ny {
        for x in 0..=nx {
            put_f32(&mut mvert, x as f32);
            put_f32(&mut mvert, y as f32);
            put_f32(&mut mvert, ((x + y) % 5) as f32 * 0.1);
            put_i32(&mut mvert, 0);
        }
    }
    // Loose vertex at index nv - 1.
    put_f32(&mut mvert, -1.0);
    put_f32(&mut mvert, -1.0);
    put_f32(&mut mvert, 2.0);
    put_i32(&mut mvert, 0);

    let mut medge = Vec::with_capacity(ne * 8);
    for y in 0..=ny {
        for x in 0..nx {
            let a = (y * (nx + 1) + x) as i32;
            put_i32(&mut medge, a);
            put_i32(&mut medge, a + 1);
        }
    }
    for y in 0..ny {
        for x in 0..=nx {
            let a = (y * (nx + 1) + x) as i32;
            put_i32(&mut medge, a);
            put_i32(&mut medge, a + (nx + 1) as i32);
        }
    }
    // Loose edge connecting vertex (nv - 1) and vertex 0.
    put_i32(&mut medge, (nv - 1) as i32);
    put_i32(&mut medge, 0);

    let mut mpoly = Vec::with_capacity(nf * 16);
    let mut mloop = Vec::with_capacity(nl * 8);
    let mut mloopuv = Vec::with_capacity(nl * 8);
    for y in 0..ny {
        for x in 0..nx {
            let fi = y * nx + x;
            let ls = (fi * 4) as i32;
            put_i32(&mut mpoly, ls);
            put_i32(&mut mpoly, 4);
            put_u16(&mut mpoly, (fi % 3) as u16);
            put_u16(&mut mpoly, (fi % 2) as u16);
            put_i32(&mut mpoly, 0);

            let v0 = (y * (nx + 1) + x) as i32;
            let v1 = v0 + 1;
            let v2 = v1 + (nx + 1) as i32;
            let v3 = v0 + (nx + 1) as i32;
            for (k, v) in [v0, v1, v2, v3].into_iter().enumerate() {
                put_i32(&mut mloop, v);
                put_i32(&mut mloop, 0);
                let (u, w) = match k {
                    0 => (0.0, 0.0),
                    1 => (1.0, 0.0),
                    2 => (1.0, 1.0),
                    _ => (0.0, 1.0),
                };
                put_f32(&mut mloopuv, u);
                put_f32(&mut mloopuv, w);
            }
        }
    }

    let addr_ob = 0x1000u64;
    let addr_me = 0x2000u64;
    let addr_mv = 0x3000u64;
    let addr_ed = 0x4000u64;
    let addr_mp = 0x5000u64;
    let addr_ml = 0x6000u64;
    let addr_uv = 0x7000u64;

    let mut me_buf = Vec::new();
    let mut id = [0u8; 66];
    id[..10].copy_from_slice(b"MELegacyMe");
    me_buf.extend_from_slice(&id);
    me_buf.extend_from_slice(&[0u8; 2]);
    put_i32(&mut me_buf, nv as i32);
    put_i32(&mut me_buf, ne as i32);
    put_i32(&mut me_buf, nf as i32);
    put_i32(&mut me_buf, nl as i32);
    put_ptr(&mut me_buf, addr_mv);
    put_ptr(&mut me_buf, addr_ed);
    put_ptr(&mut me_buf, addr_mp);
    put_ptr(&mut me_buf, addr_ml);
    put_ptr(&mut me_buf, addr_uv);

    let mut ob_buf = Vec::new();
    let mut oid = [0u8; 66];
    oid[..10].copy_from_slice(b"OBLegacyOb");
    ob_buf.extend_from_slice(&oid);
    ob_buf.extend_from_slice(&[0u8; 2]);
    put_u16(&mut ob_buf, 1); // OB_MESH
    put_u16(&mut ob_buf, 1); // XYZ
    for f in [1.0f32, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0] {
        put_f32(&mut ob_buf, f);
    }
    put_i32(&mut ob_buf, 0);
    put_ptr(&mut ob_buf, addr_me);

    let mut out = Vec::new();
    out.extend_from_slice(b"BLENDER");
    out.push(if ptr_size == 4 { b'_' } else { b'-' });
    out.push(if big { b'V' } else { b'v' });
    out.extend_from_slice(b"293");

    let push_blk = |out: &mut Vec<u8>, code: &[u8; 4], old: u64, sdna: i32, nr: i32, data: &[u8]| {
        out.extend_from_slice(code);
        put_i32(out, data.len() as i32);
        put_ptr(out, old);
        put_i32(out, sdna);
        put_i32(out, nr);
        out.extend_from_slice(data);
    };

    push_blk(&mut out, b"OB\0\0", addr_ob, sidx("Object"), 1, &ob_buf);
    push_blk(&mut out, b"ME\0\0", addr_me, sidx("Mesh"), 1, &me_buf);
    push_blk(&mut out, b"DATA", addr_mv, sidx("MVert"), nv as i32, &mvert);
    push_blk(&mut out, b"DATA", addr_ed, sidx("MEdge"), ne as i32, &medge);
    push_blk(&mut out, b"DATA", addr_mp, sidx("MPoly"), nf as i32, &mpoly);
    push_blk(&mut out, b"DATA", addr_ml, sidx("MLoop"), nl as i32, &mloop);
    push_blk(&mut out, b"DATA", addr_uv, sidx("MLoopUV"), nl as i32, &mloopuv);
    push_blk(&mut out, b"DNA1", 0, 0, 1, &dna);
    push_blk(&mut out, b"ENDB", 0, 0, 0, &[]);
    out
}

fn build_rich_blend_scene(seg_u: u32, seg_v: u32, grid_n: u32) -> (Scene, Vec<BlendAction>) {
    let mut sc = Scene::new();
    sc.name = "PerfScene".into();
    sc.frame_start = 1;
    sc.frame_end = 120;
    sc.fps = 30.0;

    let mat_a = sc.add_material(Material {
        name: "Alloy".into(),
        base_color: [0.7, 0.72, 0.75, 1.0],
        metallic: 0.9,
        roughness: 0.2,
        ..Default::default()
    });
    let mat_b = sc.add_material(Material {
        name: "Ceramic".into(),
        base_color: [0.9, 0.85, 0.8, 1.0],
        metallic: 0.0,
        roughness: 0.35,
        ..Default::default()
    });

    // High-res sphere with sharp edges, loose edges, shape keys, and multi-material.
    let mut sphere = primitives::uv_sphere(seg_u, seg_v, 1.5);
    for (i, f) in sphere.faces.iter_mut().enumerate() {
        f.material = (i % 2) as u16;
        f.smooth = i % 4 != 0;
    }
    if sphere.positions.len() >= 4 {
        sphere.sharp_edges.insert((0, 1));
        sphere.sharp_edges.insert((1, 2));
        let loose_v = sphere.add_vertex(Vec3::new(0.0, 0.0, 4.0));
        sphere.loose_edges.push([0, loose_v]);
    }
    let basis_pos = sphere.positions.clone();
    let inflated: Vec<Vec3> = sphere.positions.iter().map(|&p| p * 1.15).collect();
    sphere.shape_keys.push(ShapeKey {
        name: "Basis".into(),
        positions: basis_pos,
        value: 0.0,
        slider_min: 0.0,
        slider_max: 1.0,
        relative_key: 0,
        vertex_group: None,
        mute: false,
        interpolation: KeyInterpolation::Cardinal,
        frame: 0.0,
    });
    sphere.shape_keys.push(ShapeKey {
        name: "Inflate".into(),
        positions: inflated,
        value: 0.4,
        slider_min: 0.0,
        slider_max: 1.0,
        relative_key: 0,
        vertex_group: None,
        mute: false,
        interpolation: KeyInterpolation::Cardinal,
        frame: 10.0,
    });
    let si = sc.add_mesh_object("HeroSphere", sphere);
    sc.objects[si].materials = vec![mat_a, mat_b];
    sc.objects[si].transform = Transform {
        location: Vec3::new(1.0, -2.0, 3.0),
        rotation: Quat::from_euler_xyz(0.2, 0.3, -0.4),
        scale: Vec3::new(1.0, 1.5, 1.0),
    };

    // High-res grid parented to sphere.
    let mut grid = primitives::grid(grid_n, grid_n, 10.0);
    for (i, f) in grid.faces.iter_mut().enumerate() {
        f.material = (i % 2) as u16;
        f.smooth = true;
    }
    let gi = sc.add_mesh_object("TerrainGrid", grid);
    sc.objects[gi].materials = vec![mat_b, mat_a];
    sc.objects[gi].parent = Some(si);
    sc.objects[gi].transform.location = Vec3::new(0.0, 0.0, -2.0);

    // Armature with pose.
    let mut arm = Armature::default();
    let b0 = arm.add_bone(Bone::new("Spine", Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)));
    let mut b1 = Bone::new("Head", Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 1.8));
    b1.parent = Some(b0);
    arm.add_bone(b1);
    let ai = sc.add_armature_object("Rig", arm);
    let mut pb = PoseBone::new("Head");
    pb.rotation_quaternion = Quat::from_axis_angle(Vec3::X, 0.35);
    sc.objects[ai].pose.push(pb);

    // Camera + Light.
    let mut cam = Object::new("Cam", ObjectData::Camera(Camera::default()));
    cam.transform.location = Vec3::new(5.0, -5.0, 3.0);
    let ci = sc.add_object(cam);
    sc.active_camera = Some(ci);
    sc.add_object(Object::new(
        "KeyLight",
        ObjectData::Light(Light {
            kind: LightKind::Spot { angle: 0.7, blend: 0.2 },
            power: 800.0,
            color: Vec3::new(1.0, 0.95, 0.9),
            ..Default::default()
        }),
    ));

    // Animation with 64 keyframes on location.x.
    let keys: Vec<BlendKey> = (0..64)
        .map(|k| BlendKey {
            frame: (k * 2) as f32,
            value: (k as f32 * 0.1).sin(),
            interpolation: INTERP_BEZIER,
            handles: Some([[(k * 2) as f32 - 0.5, 0.0], [(k * 2) as f32 + 0.5, 0.0]]),
        })
        .collect();
    let actions = vec![BlendAction {
        object: "HeroSphere".into(),
        action: "HeroAction".into(),
        curves: vec![BlendFCurve { path: "location".into(), index: 0, keys }],
        parent_inverse: None,
    }];
    (sc, actions)
}

// ---------------------------------------------------------------------------
// 1. FBX Parity Tests

#[test]
fn fbx_binary_round_trip_multi_mesh_uv_smooth_skin_hierarchy() {
    let sc = build_rich_fbx_scene(16, 8, 8);
    let bytes = export(&sc, Format::Fbx).expect("fbx export");
    assert_eq!(Format::sniff(&bytes), Some(Format::Fbx));
    // Verify spec compliance against the reference tree parser.
    let doc = io::fbx::tree::parse(&bytes).expect("reference tree::parse must accept exported FBX");
    assert!(doc.binary && doc.version == 7400);

    let back = import(&bytes, Format::Fbx, &no_files).expect("fbx import");
    assert_eq!(back.objects.len(), sc.objects.len());
    for (i, o) in sc.objects.iter().enumerate() {
        let j = back.find_object(&o.name).unwrap_or_else(|| panic!("missing object {}", o.name));
        assert!(
            approx_m(&sc.world_matrix(i), &back.world_matrix(j), 1e-4),
            "world matrix drift for {}",
            o.name
        );
    }

    // Verify Torus mesh geometry, UVs, smoothing, materials, loose edges.
    let orig_t = sc.find_object("Torus").unwrap();
    let back_t = back.find_object("Torus").unwrap();
    let (ObjectData::Mesh(om), ObjectData::Mesh(bm)) = (&sc.objects[orig_t].data, &back.objects[back_t].data) else {
        panic!("Torus not a mesh");
    };
    let (ma, mb) = (&sc.meshes[*om], &back.meshes[*bm]);
    assert_eq!((ma.positions.len(), ma.faces.len(), ma.loose_edges.len()), (mb.positions.len(), mb.faces.len(), mb.loose_edges.len()));
    for (pa, pb) in ma.positions.iter().zip(&mb.positions) {
        assert!(pa.approx_eq(*pb, 1e-5), "{pa:?} vs {pb:?}");
    }
    for (fa, fb) in ma.faces.iter().zip(&mb.faces) {
        assert_eq!(fa.verts, fb.verts);
        assert_eq!(fa.material, fb.material);
        assert_eq!(fa.smooth, fb.smooth);
        assert_eq!(fa.uvs.len(), fb.uvs.len());
        for (ua, ub) in fa.uvs.iter().zip(&fb.uvs) {
            assert!((ua.x - ub.x).abs() < 1e-5 && (ua.y - ub.y).abs() < 1e-5);
        }
    }
    assert_eq!(ma.loose_edges, mb.loose_edges);

    // Verify skin weights on SkinnedBody.
    let orig_b = sc.find_object("SkinnedBody").unwrap();
    let back_b = back.find_object("SkinnedBody").unwrap();
    let (ObjectData::Mesh(obm), ObjectData::Mesh(bbm)) = (&sc.objects[orig_b].data, &back.objects[back_b].data) else {
        panic!("SkinnedBody not a mesh");
    };
    let (sa, sb) = (&sc.meshes[*obm], &back.meshes[*bbm]);
    for v in 0..sa.positions.len() {
        for bi in 0..6 {
            let bname = format!("Bone{bi}");
            let wa = sa.weight(v, sa.vertex_group_index(&bname).unwrap());
            let wb = sb.vertex_group_index(&bname).map_or(0.0, |g| sb.weight(v, g));
            assert!((wa - wb).abs() < 1e-5, "v={v} {bname}: {wa} vs {wb}");
        }
    }

    // Verify texture image & camera & lights.
    assert_eq!(back.images.len(), 1);
    assert_eq!((back.images[0].width, back.images[0].height), (4, 4));
    let hat = back.find_object("Hat").unwrap();
    assert_eq!(back.objects[hat].parent_type, ParentType::Bone);
    assert_eq!(back.objects[hat].parent_bone, "Bone5");
}

#[test]
fn fbx_ascii_import_multi_mesh_uv_normals_colors_edges_skin() {
    let text = r#"; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXVersion: 7400
}
GlobalSettings: {
    Properties70: {
        P: "UpAxis", "int", "Integer", "",2
        P: "UpAxisSign", "int", "Integer", "",1
        P: "FrontAxis", "int", "Integer", "",1
        P: "FrontAxisSign", "int", "Integer", "",-1
        P: "CoordAxis", "int", "Integer", "",0
        P: "CoordAxisSign", "int", "Integer", "",1
        P: "UnitScaleFactor", "double", "Number", "",100
    }
}
Objects: {
    Geometry: 10, "Geometry::QuadMesh", "Mesh" {
        Vertices: *12 {
            a: 0,0,0, 1,0,0, 1,1,0, 0,1,0
        }
        PolygonVertexIndex: *4 {
            a: 0,1,2,-4
        }
        LayerElementNormal: 0 {
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "Direct"
            Normals: *12 {
                a: 0,0,1, 0,0.5,0.866025, 0,0,1, 0,0,1
            }
        }
        LayerElementUV: 0 {
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            UV: *8 {
                a: 0,0, 1,0, 1,1, 0,1
            }
            UVIndex: *4 {
                a: 0,1,2,3
            }
        }
        LayerElementColor: 0 {
            MappingInformationType: "ByVertice"
            ReferenceInformationType: "Direct"
            Colors: *16 {
                a: 1,0,0,1, 0,1,0,1, 0,0,1,1, 1,1,1,1
            }
        }
        LayerElementMaterial: 0 {
            MappingInformationType: "ByPolygon"
            ReferenceInformationType: "IndexToDirect"
            Materials: *1 {
                a: 0
            }
        }
    }
    Geometry: 11, "Geometry::EdgeMesh", "Mesh" {
        Vertices: *9 {
            a: 0,0,0, 1,0,0, 0,1,0
        }
        PolygonVertexIndex: *3 {
            a: 0,1,-3
        }
        Edges: *3 {
            a: 0,1,2
        }
        LayerElementSmoothing: 0 {
            MappingInformationType: "ByEdge"
            ReferenceInformationType: "Direct"
            Smoothing: *3 {
                a: 0,1,1
            }
        }
    }
    Model: 20, "Model::Quad&quot;A", "Mesh" {
        Properties70: {
            P: "Lcl Translation", "Lcl Translation", "", "A", 2, 3, 4
            P: "RotationPivot", "Vector3D", "Vector", "", 0.5, 0, 0
            P: "PreRotation", "Vector3D", "Vector", "", 0, 0, 90
        }
    }
    Model: 21, "Model::EdgeObj", "Mesh" {
    }
    Model: 30, "Model::BoneRoot", "LimbNode" {
        Properties70: {
            P: "Lcl Translation", "Lcl Translation", "", "A", 0, 0, 0
        }
    }
    Deformer: 40, "Deformer::Skin", "Skin" {}
    Deformer: 41, "SubDeformer::Cluster", "Cluster" {
        Indexes: *2 { a: 0, 2 }
        Weights: *2 { a: 0.75, 0.25 }
        Transform: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
        TransformLink: *16 { a: 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 }
    }
}
Connections: {
    C: "OO", 20, 0
    C: "OO", 10, 20
    C: "OO", 21, 0
    C: "OO", 11, 21
    C: "OO", 30, 0
    C: "OO", 40, 10
    C: "OO", 41, 40
    C: "OO", 30, 41
}
"#;
    let sc = import(text.as_bytes(), Format::Fbx, &no_files).expect("ascii fbx import");
    let q = sc.find_object("Quad\"A").expect("unescaped name Quad\"A");
    let ObjectData::Mesh(qm) = &sc.objects[q].data else { panic!() };
    let mesh = &sc.meshes[*qm];
    assert_eq!(mesh.positions.len(), 4);
    assert_eq!(mesh.faces.len(), 1);
    assert!(mesh.faces[0].smooth, "tilted corner normal should infer smooth=true");
    assert_eq!(mesh.faces[0].uvs, vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)]);
    assert_eq!(mesh.color_attributes.len(), 1);
    assert_eq!(mesh.color_attributes[0].data[0], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(mesh.color_attributes[0].data[2], [0.0, 0.0, 1.0, 1.0]);
    let vg = mesh.vertex_group_index("BoneRoot").expect("BoneRoot group");
    assert!((mesh.weight(0, vg) - 0.75).abs() < 1e-5);
    assert!((mesh.weight(2, vg) - 0.25).abs() < 1e-5);

    let e = sc.find_object("EdgeObj").expect("EdgeObj");
    let ObjectData::Mesh(em) = &sc.objects[e].data else { panic!() };
    assert!(sc.meshes[*em].faces[0].smooth);
    assert!(sc.meshes[*em].sharp_edges.contains(&(0, 1)));
    assert_eq!(sc.meshes[*em].sharp_edges.len(), 1);
}

#[test]
fn fbx_security_and_edge_cases() {
    // 1. Old FBX 6.1 rejected cleanly.
    let v6 = b"; FBX 6.1\nFBXHeaderExtension: { FBXVersion: 6100 }\nObjects: {}\n";
    assert!(import(v6, Format::Fbx, &no_files).is_err());

    // 2. Truncated binary header.
    assert!(import(&io::fbx::tree::BINARY_MAGIC[..10], Format::Fbx, &no_files).is_err());

    // 3. Invalid end offset < pos.
    let mut bad_end = Vec::new();
    bad_end.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    bad_end.extend_from_slice(&7400u32.to_le_bytes());
    bad_end.extend_from_slice(&30u32.to_le_bytes()); // end < 27 + 13 + 4
    bad_end.extend_from_slice(&0u32.to_le_bytes());
    bad_end.extend_from_slice(&0u32.to_le_bytes());
    bad_end.push(4);
    bad_end.extend_from_slice(b"Node");
    bad_end.extend_from_slice(&[0u8; 16]);
    assert!(import(&bad_end, Format::Fbx, &no_files).is_err());

    // 4. Huge array count bomb in binary FBX.
    let mut bomb = Vec::new();
    bomb.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    bomb.extend_from_slice(&7400u32.to_le_bytes());
    let start = bomb.len();
    bomb.extend_from_slice(&[0u8; 12]);
    bomb.push(8);
    bomb.extend_from_slice(b"Vertices");
    let pstart = bomb.len();
    bomb.push(b'd');
    bomb.extend_from_slice(&(1u32 << 28).to_le_bytes());
    bomb.extend_from_slice(&1u32.to_le_bytes());
    bomb.extend_from_slice(&2u32.to_le_bytes());
    bomb.extend_from_slice(&[0x78, 0x9c]);
    let plen = (bomb.len() - pstart) as u32;
    let end = bomb.len() as u32;
    bomb[start..start + 4].copy_from_slice(&end.to_le_bytes());
    bomb[start + 4..start + 8].copy_from_slice(&1u32.to_le_bytes());
    bomb[start + 8..start + 12].copy_from_slice(&plen.to_le_bytes());
    bomb.extend_from_slice(&[0u8; 13]);
    assert!(import(&bomb, Format::Fbx, &no_files).is_err());

    // 5. Zlib bomb expanding beyond declared size inside Geometry::Vertices.
    let mut z = ZlibEncoder::new(Vec::new(), Compression::best());
    z.write_all(&vec![0u8; 128 * 1024]).unwrap();
    let payload = z.finish().unwrap();
    let mut zbomb = Vec::new();
    zbomb.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    zbomb.extend_from_slice(&7400u32.to_le_bytes());
    // Minimal Objects -> Geometry -> Vertices with 4 f64 declared but 128 KiB zlib payload.
    let write_hdr = |buf: &mut Vec<u8>, name: &[u8]| -> usize {
        let s = buf.len();
        buf.extend_from_slice(&[0u8; 12]);
        buf.push(name.len() as u8);
        buf.extend_from_slice(name);
        s
    };
    let s_obj = write_hdr(&mut zbomb, b"Objects");
    let s_geo = write_hdr(&mut zbomb, b"Geometry");
    let gp = zbomb.len();
    zbomb.push(b'L');
    zbomb.extend_from_slice(&10i64.to_le_bytes());
    let gplen = (zbomb.len() - gp) as u32;
    let s_v = write_hdr(&mut zbomb, b"Vertices");
    let vp = zbomb.len();
    zbomb.push(b'd');
    zbomb.extend_from_slice(&4u32.to_le_bytes());
    zbomb.extend_from_slice(&1u32.to_le_bytes());
    zbomb.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    zbomb.extend_from_slice(&payload);
    let vplen = (zbomb.len() - vp) as u32;
    let vend = zbomb.len() as u32;
    zbomb[s_v..s_v + 4].copy_from_slice(&vend.to_le_bytes());
    zbomb[s_v + 4..s_v + 8].copy_from_slice(&1u32.to_le_bytes());
    zbomb[s_v + 8..s_v + 12].copy_from_slice(&vplen.to_le_bytes());
    zbomb.extend_from_slice(&[0u8; 13]); // end Geometry children
    let gend = zbomb.len() as u32;
    zbomb[s_geo..s_geo + 4].copy_from_slice(&gend.to_le_bytes());
    zbomb[s_geo + 4..s_geo + 8].copy_from_slice(&1u32.to_le_bytes());
    zbomb[s_geo + 8..s_geo + 12].copy_from_slice(&gplen.to_le_bytes());
    let s_mod = write_hdr(&mut zbomb, b"Model");
    let mp = zbomb.len();
    zbomb.push(b'L');
    zbomb.extend_from_slice(&20i64.to_le_bytes());
    let mplen = (zbomb.len() - mp) as u32;
    let mend = zbomb.len() as u32;
    zbomb[s_mod..s_mod + 4].copy_from_slice(&mend.to_le_bytes());
    zbomb[s_mod + 4..s_mod + 8].copy_from_slice(&1u32.to_le_bytes());
    zbomb[s_mod + 8..s_mod + 12].copy_from_slice(&mplen.to_le_bytes());
    zbomb.extend_from_slice(&[0u8; 13]); // end Objects children
    let oend = zbomb.len() as u32;
    zbomb[s_obj..s_obj + 4].copy_from_slice(&oend.to_le_bytes());
    let s_con = write_hdr(&mut zbomb, b"Connections");
    let s_c = write_hdr(&mut zbomb, b"C");
    let cp = zbomb.len();
    zbomb.push(b'S');
    zbomb.extend_from_slice(&2u32.to_le_bytes());
    zbomb.extend_from_slice(b"OO");
    zbomb.push(b'L');
    zbomb.extend_from_slice(&10i64.to_le_bytes());
    zbomb.push(b'L');
    zbomb.extend_from_slice(&20i64.to_le_bytes());
    let cplen = (zbomb.len() - cp) as u32;
    let cend = zbomb.len() as u32;
    zbomb[s_c..s_c + 4].copy_from_slice(&cend.to_le_bytes());
    zbomb[s_c + 4..s_c + 8].copy_from_slice(&3u32.to_le_bytes());
    zbomb[s_c + 8..s_c + 12].copy_from_slice(&cplen.to_le_bytes());
    zbomb.extend_from_slice(&[0u8; 13]);
    let conend = zbomb.len() as u32;
    zbomb[s_con..s_con + 4].copy_from_slice(&conend.to_le_bytes());
    zbomb.extend_from_slice(&[0u8; 13]);
    assert!(import(&zbomb, Format::Fbx, &no_files).is_err());

    // 6. ASCII huge array count & deep nesting & i64::MIN PVI.
    assert!(import(b"Vertices: *268435456 { a: }\n", Format::Fbx, &no_files).is_err());
    let deep: String = (0..70).map(|_| "A: {").collect::<String>() + &(0..70).map(|_| "}").collect::<String>();
    assert!(import(deep.as_bytes(), Format::Fbx, &no_files).is_err());
    let pvi_min = b"FBXHeaderExtension:{FBXVersion:7400}\nObjects:{Geometry:1,\"Geometry::X\",\"Mesh\"{Vertices:*9{a:0,0,0,1,0,0,0,1,0}PolygonVertexIndex:*3{a:0,1,-9223372036854775808}}Model:2,\"Model::X\",\"Mesh\"{}}Connections:{C:\"OO\",1,2 C:\"OO\",2,0}";
    assert!(import(pvi_min, Format::Fbx, &no_files).is_err());
}

// ---------------------------------------------------------------------------
// 2. Blend Parity & Security Tests

#[test]
fn blend_round_trip_rich_scene_and_gzip() {
    let (sc, actions) = build_rich_blend_scene(16, 8, 8);
    let bytes = export_blend(&sc, &actions, BlendExport::default());
    assert!(bytes.starts_with(b"BLENDER-v402"));

    // Raw round-trip.
    let (back, back_acts) = import_blend_full(&bytes).expect("import_blend_full");
    assert_eq!(back.name, sc.name);
    assert_eq!(back.objects.len(), sc.objects.len());
    assert_eq!(back_acts.len(), 1);
    assert_eq!(back_acts[0].curves[0].keys.len(), 64);

    let orig_s = sc.find_object("HeroSphere").unwrap();
    let back_s = back.find_object("HeroSphere").unwrap();
    assert!(approx_m(&sc.world_matrix(orig_s), &back.world_matrix(back_s), 1e-4));
    let (ObjectData::Mesh(om), ObjectData::Mesh(bm)) = (&sc.objects[orig_s].data, &back.objects[back_s].data) else {
        panic!("HeroSphere not a mesh");
    };
    let (ma, mb) = (&sc.meshes[*om], &back.meshes[*bm]);
    assert_eq!(ma.positions.len(), mb.positions.len());
    assert_eq!(ma.faces.len(), mb.faces.len());
    assert_eq!(ma.sharp_edges, mb.sharp_edges);
    assert_eq!(ma.loose_edges, mb.loose_edges);
    assert_eq!(ma.shape_keys.len(), mb.shape_keys.len());
    for (pa, pb) in ma.positions.iter().zip(&mb.positions) {
        assert!(pa.approx_eq(*pb, 1e-5));
    }
    for (fa, fb) in ma.faces.iter().zip(&mb.faces) {
        assert_eq!(fa.verts, fb.verts);
        assert_eq!(fa.material, fb.material);
        assert_eq!(fa.smooth, fb.smooth);
        assert_eq!(fa.uvs.len(), fb.uvs.len());
        for (ua, ub) in fa.uvs.iter().zip(&fb.uvs) {
            assert!((ua.x - ub.x).abs() < 1e-5 && (ua.y - ub.y).abs() < 1e-5);
        }
    }

    // Gzip-compressed .blend produces identical mesh counts & positions.
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(&bytes).unwrap();
    let gz_bytes = gz.finish().unwrap();
    let back_gz = import_blend(&gz_bytes).expect("import gzip blend");
    assert_eq!(back_gz.objects.len(), back.objects.len());
    let gzs = back_gz.find_object("HeroSphere").unwrap();
    let ObjectData::Mesh(gzm) = &back_gz.objects[gzs].data else { panic!() };
    assert_eq!(back_gz.meshes[*gzm].positions, mb.positions);
    assert_eq!(back_gz.meshes[*gzm].faces.len(), mb.faces.len());
}

#[test]
fn blend_legacy_layouts_little_and_big_endian_parity() {
    for (ptr_size, big) in [(8usize, false), (4usize, true)] {
        let bytes = build_legacy_blend(12, 10, ptr_size, big);
        let sc = import_blend(&bytes).unwrap_or_else(|e| panic!("ptr={ptr_size} big={big}: {e}"));
        assert_eq!(sc.objects.len(), 1);
        assert_eq!(sc.objects[0].name, "LegacyOb");
        assert!(sc.objects[0].transform.location.approx_eq(Vec3::new(1.0, 2.0, 3.0), 1e-5));
        let ObjectData::Mesh(mi) = &sc.objects[0].data else { panic!() };
        let m = &sc.meshes[*mi];
        assert_eq!(m.positions.len(), 13 * 11 + 1);
        assert_eq!(m.faces.len(), 12 * 10);
        assert_eq!(m.loose_edges, vec![[(13 * 11) as u32, 0]]);
        for (fi, f) in m.faces.iter().enumerate() {
            assert_eq!(f.verts.len(), 4);
            assert_eq!(f.uvs.len(), 4);
            assert_eq!(f.material as usize, fi % 3);
            assert_eq!(f.smooth, fi % 2 == 1);
        }
    }
}

#[test]
fn blend_security_and_edge_cases() {
    assert!(import_blend(b"NOTBLENDER").is_err());
    assert!(import_blend(b"BLENDER-v40").is_err());
    assert!(import_blend(b"BLENDER-v402").is_err()); // missing ENDB
    // Missing DNA1.
    let mut no_dna = b"BLENDER-v402".to_vec();
    no_dna.extend_from_slice(b"ENDB");
    no_dna.extend_from_slice(&[0u8; 20]);
    assert!(import_blend(&no_dna).is_err());

    // Negative block length in BHead.
    let mut neg_len = b"BLENDER-v402".to_vec();
    neg_len.extend_from_slice(b"DATA");
    neg_len.extend_from_slice(&(-1i32).to_le_bytes());
    neg_len.extend_from_slice(&0u64.to_le_bytes());
    neg_len.extend_from_slice(&0i32.to_le_bytes());
    neg_len.extend_from_slice(&0i32.to_le_bytes());
    assert!(import_blend(&neg_len).is_err());

    // Corrupt SDNA count claiming millions of members on tiny payload.
    let mut bad_sdna = b"BLENDER-v402".to_vec();
    let mut dna_payload = b"SDNANAME".to_vec();
    dna_payload.extend_from_slice(&999_999u32.to_le_bytes());
    bad_sdna.extend_from_slice(b"DNA1");
    bad_sdna.extend_from_slice(&(dna_payload.len() as i32).to_le_bytes());
    bad_sdna.extend_from_slice(&0u64.to_le_bytes());
    bad_sdna.extend_from_slice(&0i32.to_le_bytes());
    bad_sdna.extend_from_slice(&1i32.to_le_bytes());
    bad_sdna.extend_from_slice(&dna_payload);
    bad_sdna.extend_from_slice(b"ENDB");
    bad_sdna.extend_from_slice(&[0u8; 20]);
    assert!(import_blend(&bad_sdna).is_err());

    // Truncated gzip & zstd.
    assert!(import_blend(&[0x1f, 0x8b, 0x08, 0x00]).is_err());
    assert!(import_blend(&[0x28, 0xb5, 0x2f, 0xfd, 0x00]).is_err());

    // Degenerate empty mesh in Face checks.
    let mut m = Mesh::new();
    m.positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    m.faces.push(Face::new(vec![0, 1, 2]));
    let mut sc = Scene::new();
    sc.add_mesh_object("Tri", m);
    let b = export_blend(&sc, &[], BlendExport::default());
    let back = import_blend(&b).unwrap();
    assert_eq!(back.meshes[0].face_count(), 1);
}

#[test]
fn blend_corrupt_sdna_tlen_no_panic() {
    // Regression test: corrupt SDNA defining `int` with TLEN=1 and `MLoop` with TLEN=1
    // must return `Err` cleanly rather than panicking OOB on fixed 4-byte reads.
    let put_u16 = |out: &mut Vec<u8>, v: u16| out.extend_from_slice(&v.to_le_bytes());
    let put_i32 = |out: &mut Vec<u8>, v: i32| out.extend_from_slice(&v.to_le_bytes());
    let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let put_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
    let align4 = |out: &mut Vec<u8>| {
        while out.len() % 4 != 0 {
            out.push(0);
        }
    };

    // Deliberately bogus TLEN: `int` has size 1, `MLoop` has size 1, while
    // `Mesh`/`MPoly` counts use `short` (TLEN=2) so parsing reaches `MLoop`!
    let types: Vec<(&str, u16)> = vec![
        ("char", 1),
        ("short", 2),
        ("int", 1),
        ("float", 4),
        ("void", 0),
        ("ID", 66),
        ("MVert", 12),
        ("MPoly", 6),
        ("MLoop", 1),
        ("Mesh", 66 + 6 + 24),
        ("Object", 66 + 2 + 8),
    ];
    let tidx = |n: &str| types.iter().position(|t| t.0 == n).unwrap() as u16;
    let structs: Vec<(&str, Vec<(&str, &str)>)> = vec![
        ("ID", vec![("char", "name[66]")]),
        ("MVert", vec![("float", "co[3]")]),
        ("MPoly", vec![("short", "loopstart"), ("short", "totloop"), ("short", "flag")]),
        ("MLoop", vec![("int", "v")]),
        (
            "Mesh",
            vec![
                ("ID", "id"),
                ("short", "totvert"),
                ("short", "totpoly"),
                ("short", "totloop"),
                ("MVert", "*mvert"),
                ("MPoly", "*mpoly"),
                ("MLoop", "*mloop"),
            ],
        ),
        ("Object", vec![("ID", "id"), ("short", "type"), ("void", "*data")]),
    ];
    let sidx = |n: &str| structs.iter().position(|s| s.0 == n).unwrap() as i32;
    let mut names: Vec<&str> = Vec::new();
    for (_, ms) in &structs {
        for (_, mn) in ms {
            if !names.contains(mn) {
                names.push(mn);
            }
        }
    }
    let nidx = |n: &str| names.iter().position(|&x| x == n).unwrap() as u16;

    let mut dna = Vec::new();
    dna.extend_from_slice(b"SDNANAME");
    put_u32(&mut dna, names.len() as u32);
    for n in &names {
        dna.extend_from_slice(n.as_bytes());
        dna.push(0);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"TYPE");
    put_u32(&mut dna, types.len() as u32);
    for (t, _) in &types {
        dna.extend_from_slice(t.as_bytes());
        dna.push(0);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"TLEN");
    for (_, sz) in &types {
        put_u16(&mut dna, *sz);
    }
    align4(&mut dna);
    dna.extend_from_slice(b"STRC");
    put_u32(&mut dna, structs.len() as u32);
    for (sn, ms) in &structs {
        put_u16(&mut dna, tidx(sn));
        put_u16(&mut dna, ms.len() as u16);
        for (mt, mn) in ms {
            put_u16(&mut dna, tidx(mt));
            put_u16(&mut dna, nidx(mn));
        }
    }

    let mut mvert = Vec::new();
    for _ in 0..3 {
        for c in [0.0f32, 0.0, 0.0] {
            mvert.extend_from_slice(&c.to_le_bytes());
        }
    }
    // 1 MPoly (6 bytes: loopstart=0, totloop=3, flag=0), 3 MLoop (3 bytes total, 1 byte each).
    let mut mpoly = Vec::new();
    put_u16(&mut mpoly, 0);
    put_u16(&mut mpoly, 3);
    put_u16(&mut mpoly, 0);
    let mloop = [0u8, 1, 2];

    let mut me = vec![0u8; 66];
    me[..5].copy_from_slice(b"MEBad");
    put_u16(&mut me, 3); // totvert
    put_u16(&mut me, 1); // totpoly
    put_u16(&mut me, 3); // totloop
    put_u64(&mut me, 0x3000);
    put_u64(&mut me, 0x4000);
    put_u64(&mut me, 0x5000);

    let mut ob = vec![0u8; 66];
    ob[..5].copy_from_slice(b"OBBad");
    put_u16(&mut ob, 1);
    put_u64(&mut ob, 0x2000);

    let mut out = b"BLENDER-v293".to_vec();
    let push_blk = |out: &mut Vec<u8>, code: &[u8; 4], old: u64, sdna: i32, nr: i32, data: &[u8]| {
        out.extend_from_slice(code);
        put_i32(out, data.len() as i32);
        put_u64(out, old);
        put_i32(out, sdna);
        put_i32(out, nr);
        out.extend_from_slice(data);
    };
    push_blk(&mut out, b"OB\0\0", 0x1000, sidx("Object"), 1, &ob);
    push_blk(&mut out, b"ME\0\0", 0x2000, sidx("Mesh"), 1, &me);
    push_blk(&mut out, b"DATA", 0x3000, sidx("MVert"), 3, &mvert);
    push_blk(&mut out, b"DATA", 0x4000, sidx("MPoly"), 1, &mpoly);
    push_blk(&mut out, b"DATA", 0x5000, sidx("MLoop"), 3, &mloop);
    push_blk(&mut out, b"DNA1", 0, 0, 1, &dna);
    push_blk(&mut out, b"ENDB", 0, 0, 0, &[]);

    let err = import_blend(&out).unwrap_err();
    assert!(err.contains("face corners"), "unexpected error: {err}");
}

// ---------------------------------------------------------------------------
// 3. Matched-Load `--release` Benchmarks (skipped in debug via `--skip perf`)

#[test]
fn perf_fbx_binary_export_and_import() {
    let sc = build_rich_fbx_scene(96, 48, 96);
    let exported = export(&sc, Format::Fbx).expect("fbx export");
    println!(
        "FBX binary fixture: objs={}, verts={}, bytes={}",
        sc.objects.len(),
        sc.meshes.iter().map(|m| m.positions.len()).sum::<usize>(),
        exported.len()
    );
    bench_stats("fbx_binary_export", 2, 11, || {
        let out = export(black_box(&sc), Format::Fbx).unwrap();
        out.len()
    });
    bench_stats("fbx_binary_import", 2, 11, || {
        let s = import(black_box(&exported), Format::Fbx, &no_files).unwrap();
        s.meshes.iter().map(|m| m.positions.len() + m.faces.len()).sum()
    });
}

#[test]
fn perf_fbx_ascii_import() {
    let ascii = generate_ascii_fbx_grid(100, 100);
    println!("FBX ASCII fixture: bytes={}", ascii.len());
    bench_stats("fbx_ascii_import", 2, 11, || {
        let s = import(black_box(&ascii), Format::Fbx, &no_files).unwrap();
        s.meshes.iter().map(|m| m.positions.len() + m.faces.len()).sum()
    });
}

#[test]
fn perf_blend_attr42_export_and_import() {
    let (sc, actions) = build_rich_blend_scene(96, 48, 96);
    let opts = BlendExport::default();
    let bytes = export_blend(&sc, &actions, opts);
    println!(
        "Blend 4.2 fixture: objs={}, verts={}, bytes={}",
        sc.objects.len(),
        sc.meshes.iter().map(|m| m.positions.len()).sum::<usize>(),
        bytes.len()
    );
    bench_stats("blend_attr42_export", 2, 11, || {
        let out = export_blend(black_box(&sc), black_box(&actions), black_box(BlendExport::default()));
        out.len()
    });
    bench_stats("blend_attr42_import", 2, 11, || {
        let (s, a) = import_blend_full(black_box(&bytes)).unwrap();
        s.meshes.iter().map(|m| m.positions.len() + m.faces.len()).sum::<usize>() + a.len()
    });
}

#[test]
fn perf_blend_legacy_mvert_mpoly_import() {
    let bytes = build_legacy_blend(150, 150, 8, false);
    println!("Blend legacy MVert/MPoly fixture: bytes={}", bytes.len());
    bench_stats("blend_legacy_import_le64", 2, 11, || {
        let s = import_blend(black_box(&bytes)).unwrap();
        s.meshes.iter().map(|m| m.positions.len() + m.faces.len() + m.loose_edges.len()).sum()
    });
}
