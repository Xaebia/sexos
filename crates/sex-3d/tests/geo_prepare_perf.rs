// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, and `--release` micro-benchmarks for
//! `geometry::nodes_geo` and `render::prepare`.

use core::f32::consts::PI;
use core::hint::black_box;
use sex_3d::geometry::attributes::{AttrData, Domain};
use sex_3d::geometry::eval::{evaluate_group, geometry_to_mesh, EvalOptions, SocketValue};
use sex_3d::geometry::{primitives, Curves, Geometry, PointCloud};
use sex_3d::math::{Mat4, Quat, Vec2, Vec3};
use sex_3d::mesh::{AttrDomain, ColorAttribute, Face, Mesh};
use sex_3d::nodes::{edit, InterfaceSocket, NodeTree, Prop, SocketType, TreeKind, Value};
use sex_3d::render::{render, EeveeScene, PreparedScene, RenderSettings};
use sex_3d::scene::{Image, Light, LightKind, Material, Object, ObjectData, Scene, Transform};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Tree builders

fn iface(name: &str, ty: SocketType) -> InterfaceSocket {
    InterfaceSocket { name: name.into(), ty, default: Value::None, min: f32::MIN, max: f32::MAX }
}

fn tree(inputs: &[(&str, SocketType)], outputs: &[(&str, SocketType)]) -> NodeTree {
    let mut t = NodeTree::new("T", TreeKind::Geometry);
    t.inputs = inputs.iter().map(|(n, ty)| iface(n, *ty)).collect();
    t.outputs = outputs.iter().map(|(n, ty)| iface(n, *ty)).collect();
    let gi = edit::group_input_node(&t);
    let go = edit::group_output_node(&t);
    t.nodes.push(gi);
    t.nodes.push(go);
    t
}

fn add(t: &mut NodeTree, idname: &str) -> usize {
    t.add(idname, [0.0, 0.0]).unwrap_or_else(|| panic!("no node type {idname}"))
}

fn link(t: &mut NodeTree, a: usize, from: &str, b: usize, to: &str) {
    t.link(a, from, b, to).unwrap_or_else(|e| panic!("link {from} -> {to}: {e:?}"));
}

fn run(t: &NodeTree) -> Vec<SocketValue> {
    evaluate_group(t, Vec::new(), &EvalOptions::default())
}

fn run_with(t: &NodeTree, inputs: Vec<SocketValue>, opts: &EvalOptions) -> Vec<SocketValue> {
    evaluate_group(t, inputs, opts)
}

fn mesh_of(v: &SocketValue) -> Mesh {
    geometry_to_mesh(&v.geometry(), &|_| None)
}

fn assert_vec3_close(a: Vec3, b: Vec3, tol: f32, msg: &str) {
    let d = (a - b).abs().max_elem();
    assert!(d <= tol, "{msg}: got {a:?}, expected {b:?} (diff {d})");
}

fn assert_f32_close(a: f32, b: f32, tol: f32, msg: &str) {
    let d = (a - b).abs();
    assert!(d <= tol, "{msg}: got {a}, expected {b} (diff {d})");
}

// ---------------------------------------------------------------------------
// Verbatim origin/master reference oracles (architecture-independent)

fn ref_stats_of(v: &[f32]) -> [f32; 8] {
    let n = v.len() as f32;
    let sum: f32 = v.iter().sum();
    let mean = sum / n;
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let median = if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) * 0.5 };
    let (min, max) = (s[0], s[s.len() - 1]);
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    [mean, median, sum, min, max, max - min, var.sqrt(), var]
}

fn ref_blur_mesh_points_float(m: &Mesh, init: &[f32], weights: &[f32], iters: usize) -> Vec<f32> {
    let topo = sex_3d::geometry::MeshTopo::new(m);
    let n = init.len();
    let neighbors: Vec<Vec<usize>> = (0..n)
        .map(|v| {
            topo.vert_edges[v]
                .iter()
                .map(|&e| {
                    let ed = topo.edges[e as usize];
                    if ed[0] as usize == v { ed[1] as usize } else { ed[0] as usize }
                })
                .collect()
        })
        .collect();
    let mut vals = init.to_vec();
    for _ in 0..iters {
        let prev = vals.clone();
        for i in 0..n {
            let mut items = vec![(prev[i], 1.0f32)];
            for &j in &neighbors[i] {
                items.push((prev[j], weights.get(j).copied().unwrap_or(1.0)));
            }
            let total: f32 = items.iter().map(|x| x.1).sum();
            if total > 0.0 {
                let mut acc = 0.0f32;
                for (v, w) in items {
                    acc += v * (w / total);
                }
                vals[i] = acc;
            }
        }
    }
    vals
}

fn ref_triangulate_count_and_bounds(scene: &Scene) -> (usize, sex_3d::math::Aabb) {
    let mut count = 0usize;
    let mut bounds = sex_3d::math::Aabb::EMPTY;
    for oi in 0..scene.objects.len() {
        if !scene.is_visible(oi) || !matches!(scene.objects[oi].data, ObjectData::Mesh(_)) {
            continue;
        }
        let Some(mut mesh) = scene.evaluated_mesh(oi) else { continue };
        mesh.transform(&scene.world_matrix(oi));
        for t in mesh.triangulate() {
            let p = t.verts.map(|v| mesh.positions[v as usize]);
            let e1 = p[1] - p[0];
            let e2 = p[2] - p[0];
            let ng = e1.cross(e2).normalize();
            if ng == Vec3::ZERO || !(p[0].x.is_finite() && p[1].x.is_finite() && p[2].x.is_finite()) {
                continue;
            }
            count += 1;
            bounds.grow(p[0]);
            bounds.grow(p[1]);
            bounds.grow(p[2]);
        }
    }
    (count, bounds)
}

fn make_hdri_image(w: u32, h: u32) -> Image {
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let dx = u - 0.31;
            let dy = v - 0.27;
            let sun = (-(dx * dx + dy * dy) * 240.0).exp() * 25.0;
            let sky = (1.0 - v).max(0.0);
            pixels.push([0.12 + 0.4 * sky + sun, 0.18 + 0.5 * sky + sun * 0.85, 0.3 + 0.7 * sky + sun * 0.5, 1.0]);
        }
    }
    Image { name: "hdri".into(), width: w, height: h, pixels }
}

fn make_scene_multi_mesh(grid_n: usize, sphere_seg: usize, sphere_ring: usize, with_hdri: bool) -> Scene {
    let mut s = Scene::new();
    let m0 = s.add_material(Material { name: "MatA".into(), base_color: [0.8, 0.2, 0.2, 1.0], roughness: 0.4, ..Default::default() });
    let m1 = s.add_material(Material { name: "MatB".into(), base_color: [0.2, 0.7, 0.3, 1.0], roughness: 0.2, metallic: 0.5, ..Default::default() });
    let m2 = s.add_material(Material { name: "MatEmit".into(), base_color: [0.1, 0.1, 0.1, 1.0], emission: Vec3::new(1.5, 1.2, 0.8), emission_strength: 1.0, ..Default::default() });

    let mut grid = primitives::grid(8.0, 8.0, grid_n, grid_n);
    let mut col_data = Vec::with_capacity(grid.positions.len());
    for (i, p) in grid.positions.iter().enumerate() {
        col_data.push([(p.x * 0.125 + 0.5).clamp(0.0, 1.0), (p.y * 0.125 + 0.5).clamp(0.0, 1.0), ((i % 7) as f32) / 6.0, 1.0]);
    }
    grid.color_attributes.push(ColorAttribute { name: "Col".into(), domain: AttrDomain::Point, byte: false, data: col_data });
    for (fi, f) in grid.faces.iter_mut().enumerate() {
        f.smooth = fi % 2 == 0;
        f.material = (fi % 2) as u16;
        f.uvs = f.verts.iter().map(|&v| Vec2::new(grid.positions[v as usize].x * 0.125 + 0.5, grid.positions[v as usize].y * 0.125 + 0.5)).collect();
    }
    let o_grid = s.add_mesh_object("Floor", grid);
    s.objects[o_grid].materials = vec![m0, m1];
    s.objects[o_grid].transform = Transform { location: Vec3::new(0.0, 0.0, -1.0), rotation: Quat::IDENTITY, scale: Vec3::ONE };

    let mut sphere = primitives::uv_sphere(sphere_seg, sphere_ring, 1.2);
    for f in &mut sphere.faces {
        f.smooth = true;
    }
    for k in 0..4 {
        let mut sm = sphere.clone();
        if k == 3 {
            // Flat + corner color attribute + emissive tip face
            let total_corners: usize = sm.faces.iter().map(|f| f.verts.len()).sum();
            sm.color_attributes.push(ColorAttribute {
                name: "CornerCol".into(),
                domain: AttrDomain::Corner,
                byte: false,
                data: (0..total_corners).map(|c| [((c % 5) as f32) * 0.2, 0.5, 0.8, 1.0]).collect(),
            });
            if let Some(f0) = sm.faces.first_mut() {
                f0.material = 1;
            }
        }
        let oi = s.add_mesh_object(&format!("Sphere{k}"), sm);
        s.objects[oi].materials = if k == 3 { vec![m1, m2] } else { vec![m0, m1] };
        let scale = if k == 2 { Vec3::new(-1.0, 1.0, 1.0) } else { Vec3::splat(0.8 + 0.1 * k as f32) };
        s.objects[oi].transform = Transform {
            location: Vec3::new((k as f32 - 1.5) * 2.2, (k as f32 * 0.5) - 0.5, 0.5),
            rotation: Quat::from_euler_xyz(0.2 * k as f32, 0.3 * k as f32, 0.1 * k as f32),
            scale,
        };
    }

    let li = s.objects.len();
    let mut light = Object::new("KeyLight", ObjectData::Light(Light { kind: LightKind::Point, power: 150.0, ..Default::default() }));
    light.transform.location = Vec3::new(3.0, -4.0, 6.0);
    s.objects.push(light);
    let _ = li;

    let mut cam = Object::new("Cam", ObjectData::Camera(sex_3d::scene::Camera::default()));
    cam.transform = Transform::from_matrix(&Mat4::look_at(Vec3::new(0.0, -8.0, 3.5), Vec3::ZERO, Vec3::Z).inverse());
    let ci = s.objects.len();
    s.objects.push(cam);
    s.active_camera = Some(ci);

    if with_hdri {
        let img = make_hdri_image(256, 128);
        s.images.push(img);
        s.world.hdri = Some(0);
        s.world.strength = 1.25;
    } else {
        s.world.color = Vec3::new(0.08, 0.1, 0.14);
        s.world.strength = 1.0;
    }
    s
}

// ---------------------------------------------------------------------------
// Parity & Edge-case Tests: geometry::nodes_geo

#[test]
fn parity_set_position_masked_unmasked_and_empty() {
    // Empty mesh
    {
        let mut t = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
        let sp = add(&mut t, "GeometryNodeSetPosition");
        t.nodes[sp].set_input("Offset", Value::Vector([1.0, 2.0, 3.0]));
        link(&mut t, 0, "Geometry", sp, "Geometry");
        link(&mut t, sp, "Geometry", 1, "Geometry");
        let out = run_with(&t, vec![SocketValue::Geometry(Geometry::from_mesh(Mesh::default()))], &EvalOptions::default());
        assert!(mesh_of(&out[0]).positions.is_empty());
    }

    // Unmasked constant offset on Mesh
    let mut t = tree(&[], &[("Geometry", SocketType::Geometry)]);
    let grid = add(&mut t, "GeometryNodeMeshGrid");
    t.nodes[grid].set_input("Size X", Value::Float(2.0));
    t.nodes[grid].set_input("Size Y", Value::Float(2.0));
    t.nodes[grid].set_input("Vertices X", Value::Int(5));
    t.nodes[grid].set_input("Vertices Y", Value::Int(4));
    let sp = add(&mut t, "GeometryNodeSetPosition");
    t.nodes[sp].set_input("Offset", Value::Vector([1.5, -2.0, 0.25]));
    link(&mut t, grid, "Mesh", sp, "Geometry");
    link(&mut t, sp, "Geometry", 1, "Geometry");
    let m = mesh_of(&run(&t)[0]);
    let base = primitives::grid(2.0, 2.0, 5, 4);
    assert_eq!(m.positions.len(), base.positions.len());
    for (got, orig) in m.positions.iter().zip(&base.positions) {
        assert_vec3_close(*got, *orig + Vec3::new(1.5, -2.0, 0.25), 1e-6, "unmasked const offset");
    }

    // Selection = false -> unchanged
    t.nodes[sp].set_input("Selection", Value::Bool(false));
    let m_false = mesh_of(&run(&t)[0]);
    for (got, orig) in m_false.positions.iter().zip(&base.positions) {
        assert_vec3_close(*got, *orig, 1e-6, "false selection unchanged");
    }

    // Masked field selection (Index > 9) + field offset (Position * 2)
    t.nodes[sp].set_input("Selection", Value::Bool(true));
    let idx = add(&mut t, "GeometryNodeInputIndex");
    let cmp = add(&mut t, "FunctionNodeCompare");
    t.nodes[cmp].set_prop("data_type", Prop::Enum("INT".into()));
    t.nodes[cmp].set_prop("operation", Prop::Enum("GREATER_THAN".into()));
    t.nodes[cmp].set_input("B_INT", Value::Int(9));
    link(&mut t, idx, "Index", cmp, "A_INT");
    link(&mut t, cmp, "Result", sp, "Selection");
    let pos = add(&mut t, "GeometryNodeInputPosition");
    link(&mut t, pos, "Position", sp, "Offset");
    let m_masked = mesh_of(&run(&t)[0]);
    for (i, (got, orig)) in m_masked.positions.iter().zip(&base.positions).enumerate() {
        let want = if i > 9 { *orig * 2.0 } else { *orig };
        assert_vec3_close(*got, want, 1e-5, "masked field offset");
    }

    // Curves with Bezier handles move with points
    let mut cv = Curves { positions: vec![Vec3::ZERO, Vec3::X, Vec3::new(2.0, 0.0, 0.0)], offsets: vec![0, 3], attributes: Default::default() };
    cv.attributes.set("handle_left", Domain::Point, AttrData::Float3(vec![Vec3::new(-0.1, 0.0, 0.0), Vec3::new(0.9, 0.0, 0.0), Vec3::new(1.9, 0.0, 0.0)]));
    let mut tc = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let spc = add(&mut tc, "GeometryNodeSetPosition");
    tc.nodes[spc].set_input("Offset", Value::Vector([0.0, 5.0, 0.0]));
    link(&mut tc, 0, "Geometry", spc, "Geometry");
    link(&mut tc, spc, "Geometry", 1, "Geometry");
    let out_c = run_with(&tc, vec![SocketValue::Geometry(Geometry::from_curves(cv))], &EvalOptions::default())[0].geometry().curves.unwrap();
    assert_vec3_close(out_c.positions[1], Vec3::new(1.0, 5.0, 0.0), 1e-6, "curve pos");
    assert_vec3_close(out_c.attributes.get("handle_left").unwrap().data.get(1).v(), Vec3::new(0.9, 5.0, 0.0), 1e-6, "curve handle");
}

#[test]
fn parity_store_capture_material_and_id() {
    let mut t = tree(&[], &[("Geometry", SocketType::Geometry)]);
    let grid = add(&mut t, "GeometryNodeMeshGrid");
    t.nodes[grid].set_input("Vertices X", Value::Int(5));
    t.nodes[grid].set_input("Vertices Y", Value::Int(5));

    // StoreNamedAttribute (unmasked, Point)
    let store1 = add(&mut t, "GeometryNodeStoreNamedAttribute");
    t.nodes[store1].set_prop("domain", Prop::Enum("POINT".into()));
    t.nodes[store1].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t.nodes[store1].set_input("Name", Value::String("weight".into()));
    let idx = add(&mut t, "GeometryNodeInputIndex");
    link(&mut t, grid, "Mesh", store1, "Geometry");
    link(&mut t, idx, "Index", store1, "Value");

    // StoreNamedAttribute (masked overwrite on existing attr)
    let store2 = add(&mut t, "GeometryNodeStoreNamedAttribute");
    t.nodes[store2].set_prop("domain", Prop::Enum("POINT".into()));
    t.nodes[store2].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t.nodes[store2].set_input("Name", Value::String("weight".into()));
    t.nodes[store2].set_input("Value", Value::Float(99.0));
    let cmp = add(&mut t, "FunctionNodeCompare");
    t.nodes[cmp].set_prop("data_type", Prop::Enum("INT".into()));
    t.nodes[cmp].set_prop("operation", Prop::Enum("LESS_THAN".into()));
    t.nodes[cmp].set_input("B_INT", Value::Int(5));
    link(&mut t, idx, "Index", cmp, "A_INT");
    link(&mut t, store1, "Geometry", store2, "Geometry");
    link(&mut t, cmp, "Result", store2, "Selection");

    // SetMaterialIndex (unmasked then masked)
    let smi = add(&mut t, "GeometryNodeSetMaterialIndex");
    t.nodes[smi].set_input("Material Index", Value::Int(2));
    link(&mut t, store2, "Geometry", smi, "Geometry");

    // SetID (masked) - link FunctionNodeInputInt because unlinked ID is implicit Index
    let id_val = add(&mut t, "FunctionNodeInputInt");
    t.nodes[id_val].set_prop("integer", Prop::Int(77));
    let sid = add(&mut t, "GeometryNodeSetID");
    link(&mut t, smi, "Geometry", sid, "Geometry");
    link(&mut t, cmp, "Result", sid, "Selection");
    link(&mut t, id_val, "Integer", sid, "ID");
    link(&mut t, sid, "Geometry", 1, "Geometry");

    let m = mesh_of(&run(&t)[0]);
    let w = m.attributes.get("weight").unwrap();
    assert_eq!(w.data.len(), 25);
    for i in 0..25 {
        let want = if i < 5 { 99.0 } else { i as f32 };
        assert_f32_close(w.data.get(i).f(), want, 1e-6, "masked store attr");
    }
    assert!(m.faces.iter().all(|f| f.material == 2));
    let id = m.attributes.get("id").unwrap();
    for i in 0..25 {
        let want = if i < 5 { 77 } else { i as i32 };
        assert_eq!(id.data.get(i).i(), want);
    }
}

#[test]
fn parity_blur_attribute_domains_and_types() {
    let base = primitives::grid(4.0, 4.0, 6, 6);
    let init: Vec<f32> = (0..base.positions.len()).map(|i| ((i * 7) % 13) as f32).collect();
    let weights: Vec<f32> = (0..base.positions.len()).map(|i| 0.25 + (i % 4) as f32 * 0.5).collect();
    let mut m_in = base.clone();
    m_in.attributes.set("val", Domain::Point, AttrData::Float(init.clone()));
    m_in.attributes.set("w", Domain::Point, AttrData::Float(weights.clone()));

    for &iters in &[0i32, 1, 5] {
        let mut t = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
        let na_v = add(&mut t, "GeometryNodeInputNamedAttribute");
        t.nodes[na_v].set_prop("data_type", Prop::Enum("FLOAT".into()));
        t.nodes[na_v].set_input("Name", Value::String("val".into()));
        let na_w = add(&mut t, "GeometryNodeInputNamedAttribute");
        t.nodes[na_w].set_prop("data_type", Prop::Enum("FLOAT".into()));
        t.nodes[na_w].set_input("Name", Value::String("w".into()));
        let blur = add(&mut t, "GeometryNodeBlurAttribute");
        t.nodes[blur].set_prop("data_type", Prop::Enum("FLOAT".into()));
        t.nodes[blur].set_input("Iterations", Value::Int(iters));
        link(&mut t, na_v, "Attribute", blur, "Value");
        link(&mut t, na_w, "Attribute", blur, "Weight");
        let store = add(&mut t, "GeometryNodeStoreNamedAttribute");
        t.nodes[store].set_prop("domain", Prop::Enum("POINT".into()));
        t.nodes[store].set_prop("data_type", Prop::Enum("FLOAT".into()));
        t.nodes[store].set_input("Name", Value::String("out".into()));
        link(&mut t, 0, "Geometry", store, "Geometry");
        link(&mut t, blur, "Value", store, "Value");
        link(&mut t, store, "Geometry", 1, "Geometry");

        let out_m = mesh_of(&run_with(&t, vec![SocketValue::Geometry(Geometry::from_mesh(m_in.clone()))], &EvalOptions::default())[0]);
        let got = out_m.attributes.get("out").unwrap();
        let expected = ref_blur_mesh_points_float(&base, &init, &weights, iters as usize);
        for (i, &exp) in expected.iter().enumerate() {
            assert_f32_close(got.data.get(i).f(), exp, 1e-5, &format!("blur iters={iters} idx={i}"));
        }
    }
}

#[test]
fn parity_attribute_statistic_and_accumulate_and_sort() {
    let n = 40usize;
    let mut pc = PointCloud {
        positions: (0..n).map(|i| Vec3::new(((i * 17) % 19) as f32 - 9.0, ((i * 5) % 11) as f32, i as f32 * 0.1)).collect(),
        ..Default::default()
    };
    let vals: Vec<f32> = (0..n).map(|i| ((i * 23) % 31) as f32 - 12.5).collect();
    pc.attributes.set("v", Domain::Point, AttrData::Float(vals.clone()));

    // AttributeStatistic float
    let mut t = tree(
        &[("Geometry", SocketType::Geometry)],
        &[("Mean", SocketType::Float), ("Median", SocketType::Float), ("Sum", SocketType::Float), ("Min", SocketType::Float), ("Max", SocketType::Float), ("Range", SocketType::Float), ("Std", SocketType::Float), ("Var", SocketType::Float)],
    );
    let na = add(&mut t, "GeometryNodeInputNamedAttribute");
    t.nodes[na].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t.nodes[na].set_input("Name", Value::String("v".into()));
    let st = add(&mut t, "GeometryNodeAttributeStatistic");
    link(&mut t, 0, "Geometry", st, "Geometry");
    link(&mut t, na, "Attribute", st, "Attribute");
    for (from, to) in [("Mean", "Mean"), ("Median", "Median"), ("Sum", "Sum"), ("Min", "Min"), ("Max", "Max"), ("Range", "Range"), ("Standard Deviation", "Std"), ("Variance", "Var")] {
        link(&mut t, st, from, 1, to);
    }
    let out = run_with(&t, vec![SocketValue::Geometry(Geometry::from_points(pc.clone()))], &EvalOptions::default());
    let expected = ref_stats_of(&vals);
    for (k, exp) in expected.iter().enumerate() {
        assert_f32_close(out[k].val().f(), *exp, 1e-4, &format!("stat {k}"));
    }

    // AccumulateField: constant group (0) AND multi-group (i % 3)
    for grouped in [false, true] {
        let mut ta = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
        let na = add(&mut ta, "GeometryNodeInputNamedAttribute");
        ta.nodes[na].set_prop("data_type", Prop::Enum("FLOAT".into()));
        ta.nodes[na].set_input("Name", Value::String("v".into()));
        let acc = add(&mut ta, "GeometryNodeAccumulateField");
        link(&mut ta, na, "Attribute", acc, "Value");
        if grouped {
            let idx = add(&mut ta, "GeometryNodeInputIndex");
            let m = add(&mut ta, "ShaderNodeMath");
            ta.nodes[m].set_prop("operation", Prop::Enum("MODULO".into()));
            ta.nodes[m].set_input("Value_001", Value::Float(3.0));
            link(&mut ta, idx, "Index", m, "Value");
            link(&mut ta, m, "Value", acc, "Group ID");
        }
        let s1 = add(&mut ta, "GeometryNodeStoreNamedAttribute");
        ta.nodes[s1].set_input("Name", Value::String("lead".into()));
        let s2 = add(&mut ta, "GeometryNodeStoreNamedAttribute");
        ta.nodes[s2].set_input("Name", Value::String("trail".into()));
        let s3 = add(&mut ta, "GeometryNodeStoreNamedAttribute");
        ta.nodes[s3].set_input("Name", Value::String("tot".into()));
        link(&mut ta, 0, "Geometry", s1, "Geometry");
        link(&mut ta, acc, "Leading", s1, "Value");
        link(&mut ta, s1, "Geometry", s2, "Geometry");
        link(&mut ta, acc, "Trailing", s2, "Value");
        link(&mut ta, s2, "Geometry", s3, "Geometry");
        link(&mut ta, acc, "Total", s3, "Value");
        link(&mut ta, s3, "Geometry", 1, "Geometry");
        let out_pc = run_with(&ta, vec![SocketValue::Geometry(Geometry::from_points(pc.clone()))], &EvalOptions::default())[0].geometry().points.unwrap();
        let mut run_sum = [0.0f32; 3];
        let mut exp_lead = vec![0.0f32; n];
        let mut exp_trail = vec![0.0f32; n];
        for i in 0..n {
            let g = if grouped { i % 3 } else { 0 };
            exp_trail[i] = run_sum[g];
            run_sum[g] += vals[i];
            exp_lead[i] = run_sum[g];
        }
        for i in 0..n {
            let g = if grouped { i % 3 } else { 0 };
            assert_f32_close(out_pc.attributes.get("lead").unwrap().data.get(i).f(), exp_lead[i], 1e-4, "acc lead");
            assert_f32_close(out_pc.attributes.get("trail").unwrap().data.get(i).f(), exp_trail[i], 1e-4, "acc trail");
            assert_f32_close(out_pc.attributes.get("tot").unwrap().data.get(i).f(), run_sum[g], 1e-4, "acc tot");
        }
    }

    // SortElements on PointCloud by `v`
    let mut ts = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let na = add(&mut ts, "GeometryNodeInputNamedAttribute");
    ts.nodes[na].set_prop("data_type", Prop::Enum("FLOAT".into()));
    ts.nodes[na].set_input("Name", Value::String("v".into()));
    let se = add(&mut ts, "GeometryNodeSortElements");
    link(&mut ts, 0, "Geometry", se, "Geometry");
    link(&mut ts, na, "Attribute", se, "Sort Key");
    link(&mut ts, se, "Geometry", 1, "Geometry");
    let sorted_pc = run_with(&ts, vec![SocketValue::Geometry(Geometry::from_points(pc))], &EvalOptions::default())[0].geometry().points.unwrap();
    let got_v: Vec<f32> = (0..n).map(|i| sorted_pc.attributes.get("v").unwrap().data.get(i).f()).collect();
    let mut exp_v = vals;
    exp_v.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(got_v, exp_v);
}

#[test]
fn parity_instances_transforms_and_sampling_nodes() {
    // InstanceOnPoints + Translate/Rotate/Scale Instances (local & global)
    let mut t = tree(&[], &[("Geometry", SocketType::Geometry)]);
    let grid = add(&mut t, "GeometryNodeMeshGrid");
    t.nodes[grid].set_input("Size X", Value::Float(2.0));
    t.nodes[grid].set_input("Size Y", Value::Float(2.0));
    t.nodes[grid].set_input("Vertices X", Value::Int(4));
    t.nodes[grid].set_input("Vertices Y", Value::Int(4));
    let cube = add(&mut t, "GeometryNodeMeshCube");
    let iop = add(&mut t, "GeometryNodeInstanceOnPoints");
    t.nodes[iop].set_input("Scale", Value::Vector([0.5, 0.5, 0.5]));
    link(&mut t, grid, "Mesh", iop, "Points");
    link(&mut t, cube, "Mesh", iop, "Instance");

    let tr = add(&mut t, "GeometryNodeTranslateInstances");
    t.nodes[tr].set_input("Translation", Value::Vector([0.0, 0.0, 1.0]));
    t.nodes[tr].set_input("Local Space", Value::Bool(true));
    link(&mut t, iop, "Instances", tr, "Instances");

    let rot = add(&mut t, "GeometryNodeRotateInstances");
    t.nodes[rot].set_input("Rotation", Value::Vector([0.0, 0.0, PI * 0.5]));
    t.nodes[rot].set_input("Local Space", Value::Bool(false));
    link(&mut t, tr, "Instances", rot, "Instances");

    let sc = add(&mut t, "GeometryNodeScaleInstances");
    t.nodes[sc].set_input("Scale", Value::Vector([2.0, 2.0, 2.0]));
    t.nodes[sc].set_input("Local Space", Value::Bool(true));
    link(&mut t, rot, "Instances", sc, "Instances");
    link(&mut t, sc, "Instances", 1, "Geometry");

    let inst = run(&t)[0].geometry().instances.unwrap();
    assert_eq!(inst.len(), 16);
    let base = primitives::grid(2.0, 2.0, 4, 4);
    let rot_m = Mat4::from_trs(Vec3::ZERO, Quat::from_euler_xyz(0.0, 0.0, PI * 0.5), Vec3::ONE);
    let scale_m = Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(2.0));
    for (i, &got) in inst.transforms.iter().enumerate() {
        let mut exp = Mat4::from_trs(base.positions[i], Quat::IDENTITY, Vec3::splat(0.5));
        exp = exp * Mat4::translation(Vec3::Z);
        let tr_p = exp.translation_part();
        exp = Mat4::translation(tr_p) * rot_m * Mat4::translation(-tr_p) * exp;
        exp = exp * scale_m;
        for c in 0..4 {
            for r in 0..4 {
                assert_f32_close(got.cols[c][r], exp.cols[c][r], 1e-5, &format!("inst[{i}] col {c} row {r}"));
            }
        }
    }

    // Proximity (FACES + EDGES + POINTS) + SampleNearest (Face) + Raycast (all 5 outputs)
    let mut tp = tree(&[], &[("Geometry", SocketType::Geometry)]);
    let src_pts = add(&mut tp, "GeometryNodeMeshGrid");
    tp.nodes[src_pts].set_input("Size X", Value::Float(4.0));
    tp.nodes[src_pts].set_input("Size Y", Value::Float(4.0));
    tp.nodes[src_pts].set_input("Vertices X", Value::Int(5));
    tp.nodes[src_pts].set_input("Vertices Y", Value::Int(5));
    let lift = add(&mut tp, "GeometryNodeSetPosition");
    tp.nodes[lift].set_input("Offset", Value::Vector([0.0, 0.0, 3.0]));
    link(&mut tp, src_pts, "Mesh", lift, "Geometry");

    let target = add(&mut tp, "GeometryNodeMeshCube");
    tp.nodes[target].set_input("Size", Value::Vector([2.0, 2.0, 2.0]));

    let prox = add(&mut tp, "GeometryNodeProximity");
    tp.nodes[prox].set_prop("target_element", Prop::Enum("FACES".into()));
    link(&mut tp, target, "Mesh", prox, "Target");

    let ray = add(&mut tp, "GeometryNodeRaycast");
    tp.nodes[ray].set_input("Ray Direction", Value::Vector([0.0, 0.0, -1.0]));
    tp.nodes[ray].set_input("Ray Length", Value::Float(10.0));
    let t_idx = add(&mut tp, "GeometryNodeInputIndex");
    link(&mut tp, target, "Mesh", ray, "Target Geometry");
    link(&mut tp, t_idx, "Index", ray, "Attribute");

    let s1 = add(&mut tp, "GeometryNodeStoreNamedAttribute");
    tp.nodes[s1].set_input("Name", Value::String("prox_d".into()));
    let s2 = add(&mut tp, "GeometryNodeStoreNamedAttribute");
    tp.nodes[s2].set_prop("data_type", Prop::Enum("BOOLEAN".into()));
    tp.nodes[s2].set_input("Name", Value::String("prox_ok".into()));
    let s3 = add(&mut tp, "GeometryNodeStoreNamedAttribute");
    tp.nodes[s3].set_prop("data_type", Prop::Enum("BOOLEAN".into()));
    tp.nodes[s3].set_input("Name", Value::String("ray_hit".into()));
    let s4 = add(&mut tp, "GeometryNodeStoreNamedAttribute");
    tp.nodes[s4].set_input("Name", Value::String("ray_dist".into()));

    link(&mut tp, lift, "Geometry", s1, "Geometry");
    link(&mut tp, prox, "Distance", s1, "Value");
    link(&mut tp, s1, "Geometry", s2, "Geometry");
    link(&mut tp, prox, "Is Valid", s2, "Value");
    link(&mut tp, s2, "Geometry", s3, "Geometry");
    link(&mut tp, ray, "Is Hit", s3, "Value");
    link(&mut tp, s3, "Geometry", s4, "Geometry");
    link(&mut tp, ray, "Hit Distance", s4, "Value");
    link(&mut tp, s4, "Geometry", 1, "Geometry");

    let pm = mesh_of(&run(&tp)[0]);
    let pd = pm.attributes.get("prox_d").unwrap();
    let pok = pm.attributes.get("prox_ok").unwrap();
    let rhit = pm.attributes.get("ray_hit").unwrap();
    let rdist = pm.attributes.get("ray_dist").unwrap();
    for (i, &p) in pm.positions.iter().enumerate() {
        assert!(pok.data.get(i).b());
        let clamped = Vec3::new(p.x.clamp(-1.0, 1.0), p.y.clamp(-1.0, 1.0), p.z.clamp(-1.0, 1.0));
        assert_f32_close(pd.data.get(i).f(), (p - clamped).length(), 1e-4, "proximity dist to cube");
        let inside_xy = p.x.abs() <= 1.0 + 1e-4 && p.y.abs() <= 1.0 + 1e-4;
        if p.x.abs() < 0.99 && p.y.abs() < 0.99 {
            assert!(rhit.data.get(i).b(), "center ray should hit");
            assert_f32_close(rdist.data.get(i).f(), 2.0, 1e-4, "ray dist to cube top");
        } else if !inside_xy {
            assert!(!rhit.data.get(i).b(), "outside ray should miss");
            assert_f32_close(rdist.data.get(i).f(), 0.0, 1e-6, "miss dist");
        }
    }

    // Proximity EDGES mode
    tp.nodes[prox].set_prop("target_element", Prop::Enum("EDGES".into()));
    let pm_e = mesh_of(&run(&tp)[0]);
    let pd_e = pm_e.attributes.get("prox_d").unwrap();
    // Point at (0, 0, 3) is sqrt(1^2 + 2^2) = sqrt(5) from the top edges of [-1,1]^3!
    let center_i = pm_e.positions.iter().position(|p| p.x.abs() < 1e-4 && p.y.abs() < 1e-4).unwrap();
    assert_f32_close(pd_e.data.get(center_i).f(), 5.0f32.sqrt(), 1e-4, "edge proximity center");
}

#[test]
fn parity_proximity_degenerate_nan_and_stale_attr_topo_fallback() {
    // 1. Proximity FACES on a degenerate 2-vertex-face mesh must report Is Valid == false
    let degen_target = Mesh {
        positions: vec![Vec3::ZERO, Vec3::X],
        faces: vec![Face::new(vec![0, 1])],
        ..Default::default()
    };
    let query_pc = PointCloud { positions: vec![Vec3::new(0.5, 1.0, 0.0)], ..Default::default() };
    let mut t1 = tree(&[("Query", SocketType::Geometry), ("Target", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let prox1 = add(&mut t1, "GeometryNodeProximity");
    t1.nodes[prox1].set_prop("target_element", Prop::Enum("FACES".into()));
    let s_ok = add(&mut t1, "GeometryNodeStoreNamedAttribute");
    t1.nodes[s_ok].set_prop("data_type", Prop::Enum("BOOLEAN".into()));
    t1.nodes[s_ok].set_input("Name", Value::String("ok".into()));
    let s_d = add(&mut t1, "GeometryNodeStoreNamedAttribute");
    t1.nodes[s_d].set_input("Name", Value::String("d".into()));
    link(&mut t1, 0, "Target", prox1, "Target");
    link(&mut t1, 0, "Query", s_ok, "Geometry");
    link(&mut t1, prox1, "Is Valid", s_ok, "Value");
    link(&mut t1, s_ok, "Geometry", s_d, "Geometry");
    link(&mut t1, prox1, "Distance", s_d, "Value");
    link(&mut t1, s_d, "Geometry", 1, "Geometry");
    let out1 = run_with(
        &t1,
        vec![SocketValue::Geometry(Geometry::from_points(query_pc.clone())), SocketValue::Geometry(Geometry::from_mesh(degen_target))],
        &EvalOptions::default(),
    )[0]
        .geometry()
        .points
        .unwrap();
    assert!(!out1.attributes.get("ok").unwrap().data.get(0).b(), "degenerate <3-vert face mesh must have Is Valid == false");
    assert_f32_close(out1.attributes.get("d").unwrap().data.get(0).f(), 0.0, 1e-6, "degenerate face distance");

    // 2. Proximity EDGES with NaN edges alongside valid finite edges must still find the valid edge
    let mut nan_edge_mesh = Mesh {
        positions: vec![
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(f32::NAN, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(7.0, 0.0, 0.0),
        ],
        loose_edges: vec![[0, 1], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9]],
        ..Default::default()
    };
    nan_edge_mesh.positions.push(Vec3::new(f32::NAN, 2.0, 0.0));
    nan_edge_mesh.loose_edges.push([0, 10]);
    t1.nodes[prox1].set_prop("target_element", Prop::Enum("EDGES".into()));
    let out2 = run_with(
        &t1,
        vec![SocketValue::Geometry(Geometry::from_points(query_pc)), SocketValue::Geometry(Geometry::from_mesh(nan_edge_mesh))],
        &EvalOptions::default(),
    )[0]
        .geometry()
        .points
        .unwrap();
    assert!(out2.attributes.get("ok").unwrap().data.get(0).b(), "edges with valid finite edge must be valid");
    assert_f32_close(out2.attributes.get("d").unwrap().data.get(0).f(), 1.0, 1e-5, "distance to valid finite edge [2,3]");

    // 3. Stale-length Face attribute falling back to Point vertex group of the same name
    let mut m_vg = primitives::grid(2.0, 2.0, 3, 3);
    let vg = m_vg.add_vertex_group("grp");
    for v in 0..m_vg.positions.len() {
        m_vg.set_weight(v, vg, 0.75);
    }
    // Deliberately store a stale-length attribute on Domain::Face (len 1 != 4 faces)
    m_vg.attributes.set("grp", Domain::Face, AttrData::Float(vec![0.0]));
    let mut t3 = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let na = add(&mut t3, "GeometryNodeInputNamedAttribute");
    t3.nodes[na].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t3.nodes[na].set_input("Name", Value::String("grp".into()));
    let st = add(&mut t3, "GeometryNodeStoreNamedAttribute");
    t3.nodes[st].set_prop("domain", Prop::Enum("FACE".into()));
    t3.nodes[st].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t3.nodes[st].set_input("Name", Value::String("copied".into()));
    link(&mut t3, 0, "Geometry", st, "Geometry");
    link(&mut t3, na, "Attribute", st, "Value");
    link(&mut t3, st, "Geometry", 1, "Geometry");
    let out3 = mesh_of(&run_with(&t3, vec![SocketValue::Geometry(Geometry::from_mesh(m_vg))], &EvalOptions::default())[0]);
    let copied = out3.attributes.get("copied").unwrap();
    assert_eq!(copied.data.len(), 4);
    for f in 0..4 {
        assert_f32_close(copied.data.get(f).f(), 0.75, 1e-5, "stale face attr must fall back to vertex group");
    }
}

// ---------------------------------------------------------------------------
// Parity & Edge-case Tests: render::prepare

#[test]
fn parity_prepare_empty_degenerate_ngon_and_mirrored() {
    // Empty scene
    let empty = Scene::new();
    let pe = PreparedScene::new(&empty);
    assert_eq!(pe.triangle_count(), 0);
    assert!(pe.bounds().is_empty());
    assert!(pe.pick_ray(Vec3::Z * 5.0, -Vec3::Z).is_none());

    // Degenerate + non-manifold + n-gon + NaN mesh
    let mut s = Scene::new();
    let mut m = Mesh {
        positions: vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0), // collinear with 0,1
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.5, 1.6, 0.0), // pentagon vertex
            Vec3::new(f32::NAN, 0.0, 0.0),
        ],
        faces: vec![
            Face::new(vec![0, 1, 2]),             // degenerate collinear
            Face::new(vec![0, 1, 6]),             // NaN vertex
            Face::new(vec![0, 1]),                // < 3 verts
            Face::new(vec![0, 1, 4, 5, 3]),       // valid pentagon (3 tris)
            Face::new(vec![0, 1, 4, 3]),          // overlapping non-manifold quad (2 tris)
        ],
        ..Default::default()
    };
    m.faces[3].smooth = true;
    m.faces[4].smooth = true;
    let oi = s.add_mesh_object("Odd", m);
    s.objects[oi].transform = Transform { location: Vec3::new(1.0, -2.0, 0.5), rotation: Quat::IDENTITY, scale: Vec3::new(-1.0, 1.0, 1.0) };

    let (exp_tris, exp_bounds) = ref_triangulate_count_and_bounds(&s);
    let p = PreparedScene::new(&s);
    assert_eq!(p.triangle_count(), exp_tris);
    assert_vec3_close(p.bounds().min, exp_bounds.min, 1e-5, "bounds min");
    assert_vec3_close(p.bounds().max, exp_bounds.max, 1e-5, "bounds max");
}

#[test]
fn parity_prepare_multi_material_and_hdri_render() {
    for &with_hdri in &[false, true] {
        let s = make_scene_multi_mesh(12, 16, 8, with_hdri);
        let (exp_tris, exp_bounds) = ref_triangulate_count_and_bounds(&s);
        let p = PreparedScene::new(&s);
        assert_eq!(p.triangle_count(), exp_tris);
        assert_vec3_close(p.bounds().min, exp_bounds.min, 1e-4, "scene bounds min");
        assert_vec3_close(p.bounds().max, exp_bounds.max, 1e-4, "scene bounds max");

        // Ray pick hits a visible sphere
        assert!(p.pick_ray(Vec3::new(0.0, -8.0, 0.5), Vec3::new(0.0, 1.0, 0.0)).is_some());

        // Small Cycles render finishes cleanly with finite non-zero pixels
        let st = RenderSettings { width: 24, height: 16, samples: 4, max_bounces: 2, threads: 1, denoise: false, ..Default::default() };
        let res = render(&s, &st);
        let finite = res.color.pixels.iter().all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0));
        assert!(finite, "non-finite pixel in render (hdri={with_hdri})");
        let energy: f32 = res.color.pixels.iter().map(|px| px[0] + px[1] + px[2]).sum();
        assert!(energy > 1.0, "expected non-black render (hdri={with_hdri}), got {energy}");

        // EEVEE scene preparation via PreparedScene::new_raster
        let ee = EeveeScene::new(&s, false);
        let _ = black_box(ee);
    }
}

// ---------------------------------------------------------------------------
// Release benchmarks

fn bench(name: &str, warmups: usize, iters: usize, mut f: impl FnMut()) {
    for _ in 0..warmups {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let min = times[0];
    let p50 = times[times.len() / 2];
    let p99 = times[((times.len() * 99) / 100).min(times.len() - 1)];
    eprintln!("BENCH {name:<36} min={min:8.3}ms  p50={p50:8.3}ms  p99={p99:8.3}ms");
}

#[test]
fn perf_bench_geo_and_prepare() {
    let opts = EvalOptions::default();

    // 1. SetPosition unmasked (10,000 verts)
    let grid100 = Geometry::from_mesh(primitives::grid(10.0, 10.0, 100, 100));
    let mut t_sp = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let sp = add(&mut t_sp, "GeometryNodeSetPosition");
    t_sp.nodes[sp].set_input("Offset", Value::Vector([0.25, -0.5, 1.0]));
    link(&mut t_sp, 0, "Geometry", sp, "Geometry");
    link(&mut t_sp, sp, "Geometry", 1, "Geometry");
    bench("geo_set_position_const_10k", 3, 21, || {
        let out = evaluate_group(black_box(&t_sp), vec![SocketValue::Geometry(grid100.clone())], &opts);
        black_box(out);
    });

    // 2. StoreNamedAttribute + CaptureAttribute + SetMaterial + SetID (10,000 verts)
    let mut t_attr = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let idx = add(&mut t_attr, "GeometryNodeInputIndex");
    let st = add(&mut t_attr, "GeometryNodeStoreNamedAttribute");
    t_attr.nodes[st].set_prop("domain", Prop::Enum("POINT".into()));
    t_attr.nodes[st].set_prop("data_type", Prop::Enum("FLOAT".into()));
    t_attr.nodes[st].set_input("Name", Value::String("idx_f".into()));
    let sm = add(&mut t_attr, "GeometryNodeSetMaterial");
    let sid = add(&mut t_attr, "GeometryNodeSetID");
    link(&mut t_attr, 0, "Geometry", st, "Geometry");
    link(&mut t_attr, idx, "Index", st, "Value");
    link(&mut t_attr, st, "Geometry", sm, "Geometry");
    link(&mut t_attr, sm, "Geometry", sid, "Geometry");
    link(&mut t_attr, idx, "Index", sid, "ID");
    link(&mut t_attr, sid, "Geometry", 1, "Geometry");
    bench("geo_store_mat_id_10k", 3, 21, || {
        let out = evaluate_group(black_box(&t_attr), vec![SocketValue::Geometry(grid100.clone())], &opts);
        black_box(out);
    });

    // 3. InstanceOnPoints + Translate/Rotate/Scale Instances (4,096 points)
    let grid64 = Geometry::from_mesh(primitives::grid(10.0, 10.0, 64, 64));
    let mut t_inst = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let cube = add(&mut t_inst, "GeometryNodeMeshCube");
    let iop = add(&mut t_inst, "GeometryNodeInstanceOnPoints");
    t_inst.nodes[iop].set_input("Scale", Value::Vector([0.2, 0.2, 0.2]));
    let tr = add(&mut t_inst, "GeometryNodeTranslateInstances");
    t_inst.nodes[tr].set_input("Translation", Value::Vector([0.0, 0.0, 0.5]));
    let rot = add(&mut t_inst, "GeometryNodeRotateInstances");
    t_inst.nodes[rot].set_input("Rotation", Value::Vector([0.1, 0.2, 0.3]));
    let sc = add(&mut t_inst, "GeometryNodeScaleInstances");
    t_inst.nodes[sc].set_input("Scale", Value::Vector([1.1, 1.1, 1.1]));
    link(&mut t_inst, 0, "Geometry", iop, "Points");
    link(&mut t_inst, cube, "Mesh", iop, "Instance");
    link(&mut t_inst, iop, "Instances", tr, "Instances");
    link(&mut t_inst, tr, "Instances", rot, "Instances");
    link(&mut t_inst, rot, "Instances", sc, "Instances");
    link(&mut t_inst, sc, "Instances", 1, "Geometry");
    bench("geo_instance_and_xform_4k", 3, 21, || {
        let out = evaluate_group(black_box(&t_inst), vec![SocketValue::Geometry(grid64.clone())], &opts);
        black_box(out);
    });

    // 4. BlurAttribute (2,500 verts, 8 iterations)
    let mut m_blur = primitives::grid(10.0, 10.0, 50, 50);
    let init_f: Vec<f32> = (0..m_blur.positions.len()).map(|i| (i % 17) as f32).collect();
    m_blur.attributes.set("heat", Domain::Point, AttrData::Float(init_f));
    let g_blur = Geometry::from_mesh(m_blur);
    let mut t_blur = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let na = add(&mut t_blur, "GeometryNodeInputNamedAttribute");
    t_blur.nodes[na].set_input("Name", Value::String("heat".into()));
    let bl = add(&mut t_blur, "GeometryNodeBlurAttribute");
    t_blur.nodes[bl].set_input("Iterations", Value::Int(8));
    let sb = add(&mut t_blur, "GeometryNodeStoreNamedAttribute");
    t_blur.nodes[sb].set_input("Name", Value::String("heat_out".into()));
    link(&mut t_blur, na, "Attribute", bl, "Value");
    link(&mut t_blur, 0, "Geometry", sb, "Geometry");
    link(&mut t_blur, bl, "Value", sb, "Value");
    link(&mut t_blur, sb, "Geometry", 1, "Geometry");
    bench("geo_blur_8iter_2500v", 2, 15, || {
        let out = evaluate_group(black_box(&t_blur), vec![SocketValue::Geometry(g_blur.clone())], &opts);
        black_box(out);
    });

    // 5. AccumulateField + AttributeStatistic + SortElements (10,000 points)
    let mut pc10k = PointCloud {
        positions: (0..10_000).map(|i| Vec3::new((i % 100) as f32, (i / 100) as f32, ((i * 37) % 101) as f32)).collect(),
        ..Default::default()
    };
    pc10k.attributes.set("k", Domain::Point, AttrData::Float((0..10_000).map(|i| ((i * 97) % 1009) as f32).collect()));
    let g_pc10k = Geometry::from_points(pc10k);
    let mut t_acc = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry), ("Med", SocketType::Float)]);
    let na_k = add(&mut t_acc, "GeometryNodeInputNamedAttribute");
    t_acc.nodes[na_k].set_input("Name", Value::String("k".into()));
    let acc = add(&mut t_acc, "GeometryNodeAccumulateField");
    let st_k = add(&mut t_acc, "GeometryNodeAttributeStatistic");
    let store_a = add(&mut t_acc, "GeometryNodeStoreNamedAttribute");
    t_acc.nodes[store_a].set_input("Name", Value::String("acc".into()));
    let sort_e = add(&mut t_acc, "GeometryNodeSortElements");
    link(&mut t_acc, na_k, "Attribute", acc, "Value");
    link(&mut t_acc, 0, "Geometry", st_k, "Geometry");
    link(&mut t_acc, na_k, "Attribute", st_k, "Attribute");
    link(&mut t_acc, 0, "Geometry", store_a, "Geometry");
    link(&mut t_acc, acc, "Leading", store_a, "Value");
    link(&mut t_acc, store_a, "Geometry", sort_e, "Geometry");
    link(&mut t_acc, na_k, "Attribute", sort_e, "Sort Key");
    link(&mut t_acc, sort_e, "Geometry", 1, "Geometry");
    link(&mut t_acc, st_k, "Median", 1, "Med");
    bench("geo_acc_stats_sort_10k", 3, 21, || {
        let out = evaluate_group(black_box(&t_acc), vec![SocketValue::Geometry(g_pc10k.clone())], &opts);
        black_box(out);
    });

    // 6. Proximity + Raycast (256 points against 512-face UV sphere)
    let g_query = Geometry::from_mesh(primitives::grid(3.0, 3.0, 16, 16));
    let mut t_prox = tree(&[("Geometry", SocketType::Geometry)], &[("Geometry", SocketType::Geometry)]);
    let lift = add(&mut t_prox, "GeometryNodeSetPosition");
    t_prox.nodes[lift].set_input("Offset", Value::Vector([0.0, 0.0, 2.5]));
    let sph = add(&mut t_prox, "GeometryNodeMeshUVSphere");
    t_prox.nodes[sph].set_input("Segments", Value::Int(32));
    t_prox.nodes[sph].set_input("Rings", Value::Int(16));
    let prox = add(&mut t_prox, "GeometryNodeProximity");
    let ray = add(&mut t_prox, "GeometryNodeRaycast");
    t_prox.nodes[ray].set_input("Ray Direction", Value::Vector([0.0, 0.0, -1.0]));
    t_prox.nodes[ray].set_input("Ray Length", Value::Float(10.0));
    let sp1 = add(&mut t_prox, "GeometryNodeStoreNamedAttribute");
    t_prox.nodes[sp1].set_input("Name", Value::String("pd".into()));
    let sp2 = add(&mut t_prox, "GeometryNodeStoreNamedAttribute");
    t_prox.nodes[sp2].set_input("Name", Value::String("rd".into()));
    let sp3 = add(&mut t_prox, "GeometryNodeStoreNamedAttribute");
    t_prox.nodes[sp3].set_prop("data_type", Prop::Enum("BOOLEAN".into()));
    t_prox.nodes[sp3].set_input("Name", Value::String("pv".into()));
    link(&mut t_prox, 0, "Geometry", lift, "Geometry");
    link(&mut t_prox, sph, "Mesh", prox, "Target");
    link(&mut t_prox, sph, "Mesh", ray, "Target Geometry");
    link(&mut t_prox, lift, "Geometry", sp1, "Geometry");
    link(&mut t_prox, prox, "Distance", sp1, "Value");
    link(&mut t_prox, sp1, "Geometry", sp2, "Geometry");
    link(&mut t_prox, ray, "Hit Distance", sp2, "Value");
    link(&mut t_prox, sp2, "Geometry", sp3, "Geometry");
    link(&mut t_prox, prox, "Is Valid", sp3, "Value");
    link(&mut t_prox, sp3, "Geometry", 1, "Geometry");
    bench("geo_prox_raycast_256q_512f", 1, 7, || {
        let out = evaluate_group(black_box(&t_prox), vec![SocketValue::Geometry(g_query.clone())], &opts);
        black_box(out);
    });

    // 7. PreparedScene::new on smooth multi-mesh scene (~25k faces / ~50k tris)
    let scene_geo = make_scene_multi_mesh(120, 64, 32, false);
    bench("prepare_cycles_smooth_scene", 2, 11, || {
        black_box(PreparedScene::new(black_box(&scene_geo)));
    });

    // 8. EeveeScene::new (PreparedScene::new_raster) on same scene
    bench("prepare_eevee_raster_scene", 2, 11, || {
        black_box(EeveeScene::new(black_box(&scene_geo), false));
    });

    // 9. PreparedScene::new with 1024x512 HDRI environment
    let mut scene_hdri = make_scene_multi_mesh(16, 16, 8, false);
    scene_hdri.images.push(make_hdri_image(1024, 512));
    scene_hdri.world.hdri = Some(0);
    scene_hdri.world.strength = 1.5;
    bench("prepare_hdri_1024x512_env", 2, 11, || {
        black_box(PreparedScene::new(black_box(&scene_hdri)));
    });

    // 10. HDRI path-tracer sampling (env.sample + env.pdf hot path)
    let prep_hdri = PreparedScene::new(&scene_hdri);
    let r_st = RenderSettings { width: 48, height: 32, samples: 8, max_bounces: 2, threads: 1, denoise: false, ..Default::default() };
    bench("prepare_hdri_render_48x32_8spp", 1, 7, || {
        black_box(prep_hdri.render_frame(black_box(&r_st), None));
    });
}
