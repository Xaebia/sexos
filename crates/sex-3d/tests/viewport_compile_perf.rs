// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired `--release` performance tests for
//! `crates/sex-3d/src/render/viewport.rs` and `crates/sex-3d/src/render/shader/compile.rs`.
use sex_3d::math::Vec3;
use sex_3d::nodes::{new_node, InterfaceSocket, Link, Node, NodeTree, Prop, SocketType, TreeKind, Value};
use sex_3d::primitives;
use sex_3d::render::viewport::{self, ViewCamera, ViewportScene, ViewportSettings};
use sex_3d::render::workbench::{CavityType, ColorType, Lighting, Workbench};
use sex_3d::render::{self, PreparedScene, RasterCamera, RenderSettings};
use sex_3d::scene::{Material, ObjectData, Scene};
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim `origin/master` baselines for cross-arch parity & paired benchmarks
// ---------------------------------------------------------------------------

mod baseline {
    use super::*;

    /// Verbatim `origin/master` Möller-Trumbore triangle intersection.
    #[inline(always)]
    fn tri_intersect(v0: Vec3, e1: Vec3, e2: Vec3, o: Vec3, d: Vec3, tmax: f32) -> Option<f32> {
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o - v0;
        let u = s.dot(p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = d.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(q) * inv;
        (t > 0.0 && t < tmax).then_some(t)
    }

    pub struct PickData {
        pub positions: Vec<Vec3>,
        pub tris: Vec<([u32; 3], usize)>,
        pub gizmos: Vec<(usize, Vec3)>,
    }

    impl PickData {
        pub fn from_scene(scene: &Scene) -> Self {
            let mut positions = Vec::new();
            let mut tris = Vec::new();
            let mut gizmos = Vec::new();
            for oi in 0..scene.objects.len() {
                if !scene.is_visible(oi) {
                    continue;
                }
                match &scene.objects[oi].data {
                    ObjectData::Mesh(_) => {
                        let Some((mesh, _)) = scene.world_mesh(oi) else { continue };
                        let base = positions.len() as u32;
                        positions.extend_from_slice(&mesh.positions);
                        for t in mesh.triangulate() {
                            tris.push((t.verts.map(|v| v + base), oi));
                        }
                    }
                    _ => {
                        let o = scene.world_matrix(oi).transform_point(Vec3::ZERO);
                        gizmos.push((oi, o));
                    }
                }
            }
            PickData { positions, tris, gizmos }
        }

        /// Verbatim `origin/master` `ViewportScene::pick` linear triangle + gizmo scan.
        pub fn pick(&self, view: &ViewCamera, width: u32, height: u32, x: f32, y: f32) -> Option<usize> {
            let (o, d) = view.ray(x, y, width, height);
            let mut best: Option<(f32, usize)> = None;
            for &(v, obj) in &self.tris {
                let a = self.positions[v[0] as usize];
                let b = self.positions[v[1] as usize];
                let c = self.positions[v[2] as usize];
                if let Some(dist) = tri_intersect(a, b - a, c - a, o, d, best.map_or(f32::INFINITY, |b| b.0)) {
                    best = Some((dist, obj));
                }
            }
            let proj = RasterCamera::from_view(view, width, height);
            for &(obj, origin) in &self.gizmos {
                let v = proj.to_view(origin);
                if let Some((sx, sy, _)) = proj.project(v) {
                    let dist = -v.z;
                    if (sx - x).hypot(sy - y) <= 8.0 && (proj.ortho || dist > 0.0) && best.is_none_or(|b| dist < b.0) {
                        best = Some((dist, obj));
                    }
                }
            }
            best.map(|(_, obj)| obj)
        }
    }

    #[inline(always)]
    fn ffloor(x: f32) -> f32 {
        let c = x.clamp(-1e9, 1e9);
        let i = c as i64 as f32;
        if i > c { i - 1.0 } else { i }
    }

    #[inline(always)]
    fn to_byte(v: f32) -> u8 {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }

    #[derive(Clone, Copy)]
    pub struct RawLine {
        pub a: Vec3,
        pub b: Vec3,
        pub color: [f32; 3],
        pub alpha: f32,
    }

    #[derive(Clone, Copy)]
    struct ScreenLine {
        a: (f32, f32, f32),
        b: (f32, f32, f32),
        color: [f32; 3],
        alpha: f32,
    }

    /// Verbatim `origin/master` `line_to_screen` + unbinned all-bands `Band::line`.
    pub fn raster_lines_baseline(cam: &RasterCamera, lines: &[RawLine], w: usize, _h: usize, depth_tile_major: &[f32], out: &mut [u8]) {
        const TILE: usize = 32;
        const TILE_PX: usize = TILE * TILE;
        let tx = w.div_ceil(TILE);
        let mut screen_lines = Vec::with_capacity(lines.len());
        let nz = cam.near_z();
        for l in lines {
            let (mut a, mut b) = (cam.to_view(l.a), cam.to_view(l.b));
            if a.z > nz && b.z > nz {
                continue;
            }
            if a.z > nz {
                a = b.lerp(a, (nz - b.z) / (a.z - b.z));
            } else if b.z > nz {
                b = a.lerp(b, (nz - a.z) / (b.z - a.z));
            }
            let (Some(pa), Some(pb)) = (cam.project(a), cam.project(b)) else { continue };
            screen_lines.push(ScreenLine { a: pa, b: pb, color: l.color, alpha: l.alpha });
        }
        for (b, rgba) in out.chunks_mut(w * 4 * TILE).enumerate() {
            let y0 = b * TILE;
            let y1 = y0 + rgba.len() / (w * 4);
            for l in &screen_lines {
                let ((xa, ya, za), (xb, yb, zb)) = (l.a, l.b);
                let (dx, dy) = (xb - xa, yb - ya);
                let steps = dx.abs().max(dy.abs()).ceil();
                if !steps.is_finite() || steps > 1e5 {
                    continue;
                }
                let steps = steps.max(1.0);
                let (mut t0, mut t1) = (0.0f32, 1.0f32);
                if dy.abs() > 1e-6 {
                    let (ta, tb) = ((y0 as f32 - 1.0 - ya) / dy, (y1 as f32 + 1.0 - ya) / dy);
                    t0 = t0.max(ta.min(tb));
                    t1 = t1.min(ta.max(tb));
                } else if ya < y0 as f32 - 1.0 || ya > y1 as f32 + 1.0 {
                    continue;
                }
                if t1 < t0 {
                    continue;
                }
                let (k0, k1) = ((t0 * steps).floor() as i64, (t1 * steps).ceil() as i64);
                let a = l.alpha;
                for k in k0..=k1 {
                    let t = k as f32 / steps;
                    let (px, py) = (ffloor(xa + dx * t), ffloor(ya + dy * t));
                    if px < 0.0 || py < y0 as f32 || px >= w as f32 || py >= y1 as f32 {
                        continue;
                    }
                    let (px, py) = (px as usize, py as usize);
                    let d = za + (zb - za) * t;
                    let li = ((py / TILE) * tx + px / TILE) * TILE_PX + (py % TILE) * TILE + px % TILE;
                    let zbuf = depth_tile_major[li];
                    if d < zbuf - zbuf.abs() * 2e-3 - 1e-7 {
                        continue;
                    }
                    let o = ((py - y0) * w + px) * 4;
                    for c in 0..3 {
                        let cur = rgba[o + c] as f32 / 255.0;
                        rgba[o + c] = to_byte(cur + (l.color[c] - cur) * a);
                    }
                    rgba[o + 3] = rgba[o + 3].max(to_byte(a));
                }
            }
        }
    }

    /// Verbatim `origin/master` world-cavity pixel factor (computes 12 `sin`/`cos`/`sqrt` per pixel).
    #[allow(clippy::too_many_arguments)]
    pub fn world_cavity_factor_baseline(wb: &Workbench, n: Vec3, depth: &[f32], tx: usize, cam: &RasterCamera, w: usize, h: usize, x: usize, y: usize) -> f32 {
        const TILE: usize = 32;
        const TILE_PX: usize = TILE * TILE;
        let idx = |xx: usize, yy: usize| ((yy / TILE) * tx + xx / TILE) * TILE_PX + (yy % TILE) * TILE + xx % TILE;
        if n == Vec3::ZERO {
            return 1.0;
        }
        let key = depth[idx(x, y)];
        let p = cam.unproject(x, y, key);
        let dist = 0.2 * (1.0 + 0.02 * cam.depth_of(key).abs());
        let r_px = if cam.ortho { dist * cam.scale } else { dist * cam.scale / (-p.z).max(1e-4) };
        if r_px < 1.0 {
            return 1.0;
        }
        let rot = (((x * 7 + y * 13) % 16) as f32) * 0.3927;
        let (mut valley, mut ridge) = (0.0, 0.0);
        for k in 0..12 {
            let a = rot + k as f32 * 2.399_963;
            let rr = r_px.min(64.0) * ((k as f32 + 0.5) / 12.0).sqrt();
            let (sx, sy) = (x as f32 + a.cos() * rr, y as f32 + a.sin() * rr);
            if !(sx >= 0.0 && sy >= 0.0 && sx < w as f32 && sy < h as f32) {
                continue;
            }
            let (qx, qy) = (sx as usize, sy as usize);
            let qk = depth[idx(qx, qy)];
            if qk == f32::NEG_INFINITY {
                continue;
            }
            let d = cam.unproject(qx, qy, qk) - p;
            let len = d.length();
            if !(len > 1e-6) || len > dist * 2.0 {
                continue;
            }
            let cos = n.dot(d) / len;
            let fall = 1.0 - (len / (dist * 2.0));
            valley += (cos - 0.1).max(0.0) * fall;
            ridge += (-cos - 0.1).max(0.0) * fall;
        }
        (1.0 - wb.cavity_valley * valley / 12.0 * 1.5).clamp(0.2, 1.0) * (1.0 + wb.cavity_ridge * ridge / 12.0 * 0.8)
    }

    /// Verbatim `origin/master` shader compiler graph-traversal mechanics:
    /// O(N * L) linear `tree.links.iter().find(...)`, per-compile `HashMap<String, Option<Node>>`,
    /// per-node `canon_ids: Vec<String>` cloning, `HashMap<(usize, usize, u8), Vec<u32>>` memo,
    /// and `HashSet<(usize, usize, u8)>` busy guard.
    pub fn compile_graph_baseline(tree: &NodeTree) -> usize {
        struct OldWalker<'a> {
            tree: &'a NodeTree,
            memo: HashMap<(usize, usize, u8), Vec<u32>>,
            busy: HashSet<(usize, usize, u8)>,
            canon: HashMap<String, Option<Node>>,
            emitted: usize,
        }
        impl<'a> OldWalker<'a> {
            fn canon_node(&mut self, idname: &str) -> Option<&Node> {
                self.canon.entry(idname.to_string()).or_insert_with(|| new_node(idname)).as_ref()
            }
            fn input(&mut self, node: usize, sock: usize, v: u8) -> u32 {
                let link = self.tree.links.iter().find(|l| l.to_node == node && l.to_socket == sock && !l.muted).copied();
                match link {
                    Some(l) if l.from_node < self.tree.nodes.len() => self.output(l.from_node, l.from_socket, v),
                    _ => 0,
                }
            }
            fn output(&mut self, node: usize, sock: usize, v: u8) -> u32 {
                let n = &self.tree.nodes[node];
                if sock >= n.outputs.len() {
                    return 0;
                }
                if n.idname == "NodeReroute" {
                    return self.input(node, 0, v);
                }
                let key = (0, node, v);
                if let Some(o) = self.memo.get(&key) {
                    return o.get(sock).copied().unwrap_or(0);
                }
                if !self.busy.insert(key) {
                    return 0;
                }
                for si in 0..n.inputs.len() {
                    let _ = self.input(node, si, v);
                }
                self.emitted += 1;
                let outs: Vec<u32> = (0..n.outputs.len()).map(|k| (self.emitted as u32) + k as u32).collect();
                self.busy.remove(&key);
                let canon_ids: Vec<String> = match self.canon_node(&n.idname) {
                    Some(c) => c.outputs.iter().map(|s| s.identifier.clone()).collect(),
                    None => Vec::new(),
                };
                let mapped: Vec<u32> = n
                    .outputs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let k = canon_ids.iter().position(|id| *id == s.identifier).unwrap_or(i);
                        outs.get(k).copied().unwrap_or(0)
                    })
                    .collect();
                let r = mapped.get(sock).copied().unwrap_or(0);
                self.memo.insert(key, mapped);
                r
            }
        }
        let Some(out) = tree.nodes.iter().position(|n| n.idname == "ShaderNodeOutputMaterial") else { return 0 };
        let mut w = OldWalker { tree, memo: HashMap::new(), busy: HashSet::new(), canon: HashMap::new(), emitted: 0 };
        if let Some(si) = tree.nodes[out].input("Surface") {
            let _ = w.input(out, si, 0);
        }
        w.emitted
    }
}

// ---------------------------------------------------------------------------
// Scene & Shader Graph Builders
// ---------------------------------------------------------------------------

/// Build a large procedural shader DAG with `layers` diamond layers, dead branches,
/// constant-folding chains, duplicate subgraphs (CSE), and a Principled BSDF.
fn build_large_shader_tree(layers: usize, dead_nodes: usize) -> NodeTree {
    let mut t = NodeTree::new("LargeProcedural", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputMaterial", [1200.0, 0.0]).unwrap();
    let bsdf = t.add("ShaderNodeBsdfPrincipled", [900.0, 0.0]).unwrap();
    t.link(bsdf, "BSDF", out, "Surface").unwrap();

    // Base geometry position -> SeparateXYZ -> diamond DAG of Math & Mix nodes.
    let geo = t.add("ShaderNodeNewGeometry", [-1200.0, 0.0]).unwrap();
    let sep = t.add("ShaderNodeSeparateXYZ", [-1000.0, 0.0]).unwrap();
    t.link(geo, "Position", sep, "Vector").unwrap();

    let mut prev_a = (sep, "X");
    let mut prev_b = (sep, "Y");
    let ops = ["ADD", "MULTIPLY", "SINE", "COSINE", "SUBTRACT", "MAXIMUM"];
    for i in 0..layers {
        let a = t.add("ShaderNodeMath", [-900.0 + i as f32 * 20.0, 100.0]).unwrap();
        let b = t.add("ShaderNodeMath", [-900.0 + i as f32 * 20.0, -100.0]).unwrap();
        let op = ops[i % ops.len()];
        t.nodes[a].set_prop("operation", Prop::Enum(op.into()));
        t.nodes[b].set_prop("operation", Prop::Enum(op.into()));
        t.nodes[a].set_prop("use_clamp", Prop::Bool(true));
        t.nodes[b].set_prop("use_clamp", Prop::Bool(true));
        t.link(prev_a.0, prev_a.1, a, "Value").unwrap();
        t.link(prev_b.0, prev_b.1, a, "Value_001").unwrap();
        // Feed identical inputs on even layers to exercise CSE, swapped on odd layers.
        if i % 2 == 0 {
            t.link(prev_a.0, prev_a.1, b, "Value").unwrap();
            t.link(prev_b.0, prev_b.1, b, "Value_001").unwrap();
        } else {
            t.link(prev_b.0, prev_b.1, b, "Value").unwrap();
            t.link(prev_a.0, prev_a.1, b, "Value_001").unwrap();
        }
        prev_a = (a, "Value");
        prev_b = (b, "Value");
    }

    // Constant-folding chain feeding Metallic & Roughness.
    let mut cprev = t.add("ShaderNodeValue", [-800.0, -300.0]).unwrap();
    t.nodes[cprev].outputs[0].value = Value::Float(0.05);
    for _ in 0..40 {
        let m = t.add("ShaderNodeMath", [-700.0, -300.0]).unwrap();
        t.nodes[m].set_prop("operation", Prop::Enum("ADD".into()));
        t.nodes[m].inputs[1].value = Value::Float(0.01);
        t.link(cprev, "Value", m, "Value").unwrap();
        cprev = m;
    }

    let comb = t.add("ShaderNodeCombineColor", [500.0, 0.0]).unwrap();
    t.link(prev_a.0, prev_a.1, comb, "Red").unwrap();
    t.link(prev_b.0, prev_b.1, comb, "Green").unwrap();
    t.link(cprev, "Value", comb, "Blue").unwrap();
    t.link(comb, "Color", bsdf, "Base Color").unwrap();
    t.link(cprev, "Value", bsdf, "Roughness").unwrap();

    // Disconnected dead subgraph (must be pruned by reachability walk).
    let mut dprev = None;
    for i in 0..dead_nodes {
        let dn = t.add("ShaderNodeMath", [0.0, -600.0 - i as f32 * 5.0]).unwrap();
        t.nodes[dn].inputs[0].value = Value::Float(1.0);
        t.nodes[dn].inputs[1].value = Value::Float(2.0);
        if let Some(p) = dprev {
            t.link(p, "Value", dn, "Value").unwrap();
        }
        dprev = Some(dn);
    }
    t
}

/// Multi-object scene spread across a 6x6 grid (~36 spheres, ~36k tris) for picking & culling.
fn build_multi_object_scene(grid: usize, segs: u32, rings: u32) -> Scene {
    let mut s = Scene::new();
    let half = (grid as f32 - 1.0) * 0.5;
    for iy in 0..grid {
        for ix in 0..grid {
            let mut m = primitives::uv_sphere(segs, rings, 0.65);
            for f in &mut m.faces {
                f.smooth = true;
            }
            let oi = s.add_mesh_object(&format!("Sphere_{ix}_{iy}"), m);
            s.objects[oi].transform.location = Vec3::new((ix as f32 - half) * 2.2, (iy as f32 - half) * 2.2, 0.65);
        }
    }
    s.selected = vec![0, grid * grid / 2];
    s.active_object = Some(0);
    s
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

// ---------------------------------------------------------------------------
// 1. Cross-Arch Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn parity_pick_matches_baseline_across_single_and_repeated_queries() {
    let s = build_multi_object_scene(4, 16, 12);
    let base = baseline::PickData::from_scene(&s);
    let vs = ViewportScene::new(&s);
    let view = ViewCamera { target: Vec3::new(0.0, 0.0, 0.5), distance: 12.0, yaw: -0.7, pitch: 0.55, fov_y: 0.7, ortho: false };
    let ortho = ViewCamera { ortho: true, ..view };

    // Sweep a 32x18 grid of rays (exercises both Tier-1 AABB cull on call 1 and Tier-2 BVH on calls 2..).
    let (w, h) = (320u32, 180u32);
    let mut hits = 0usize;
    for cam in [view, ortho] {
        for gy in 0..18 {
            for gx in 0..32 {
                let x = (gx as f32 + 0.5) * 10.0;
                let y = (gy as f32 + 0.5) * 10.0;
                let want = base.pick(&cam, w, h, x, y);
                let got = vs.pick(&cam, w, h, x, y);
                assert_eq!(got, want, "pick mismatch at ({x}, {y}) ortho={}", cam.ortho);
                if got.is_some() {
                    hits += 1;
                }
            }
        }
    }
    assert!(hits > 100, "expected substantial hits in parity sweep, got {hits}");

    // Also verify single-shot `viewport::pick` matches baseline.
    assert_eq!(viewport::pick(&s, &view, w, h, 160.0, 90.0), base.pick(&view, w, h, 160.0, 90.0));
}

#[test]
fn parity_wireframe_and_grid_lines_match_baseline() {
    let mut s = Scene::startup();
    let cube = s.find_object("Cube").unwrap();
    let sphere = s.add_mesh_object("Sphere", primitives::uv_sphere(24, 16, 1.2));
    s.objects[sphere].transform.location = Vec3::new(2.0, -1.0, 0.5);
    s.selected = vec![cube];
    s.active_object = Some(cube);

    let view = ViewCamera { target: Vec3::new(0.5, 0.0, 0.3), distance: 9.0, yaw: -0.6, pitch: 0.5, fov_y: 0.7, ortho: false };
    let (w, h) = (320u32, 180u32);
    let st_base = ViewportSettings { width: w, height: h, wireframe: false, grid: false, overlays: false, threads: 1, background: Some([0.2, 0.2, 0.2]), ..ViewportSettings::default() };
    let st_wire = ViewportSettings { wireframe: true, ..st_base };

    let vs = ViewportScene::new(&s);
    let solid = vs.draw(&view, &st_base);
    let depth = vs.last_depth();
    let got_wire = vs.draw(&view, &st_wire);

    // Build exact world-space edges matching `ViewportScene` wireframe lines.
    let mut raw_lines = Vec::new();
    for oi in 0..s.objects.len() {
        if !s.is_visible(oi) {
            continue;
        }
        let Some((mesh, _)) = s.world_mesh(oi) else { continue };
        let color = if Some(oi) == s.active_object {
            [1.0, 0.63, 0.16]
        } else if s.selected.contains(&oi) {
            [0.93, 0.36, 0.0]
        } else {
            [0.0, 0.0, 0.0]
        };
        for e in mesh.edges() {
            raw_lines.push(baseline::RawLine { a: mesh.positions[e[0] as usize], b: mesh.positions[e[1] as usize], color, alpha: 0.6 });
        }
    }
    let cam = RasterCamera::from_view(&view, w, h);
    let mut want_wire = solid.clone();
    baseline::raster_lines_baseline(&cam, &raw_lines, w as usize, h as usize, &depth, &mut want_wire);

    // Compare every pixel: our alpha blend eliminates per-pixel /255.0 so channel diff <= 1
    // (with at most tiny 1-ULP DDA boundary differences across the frame).
    let mut sum_diff = 0u64;
    let mut big_diff = 0usize;
    for (g, b) in got_wire.chunks_exact(4).zip(want_wire.chunks_exact(4)) {
        let d = (0..4).map(|c| (g[c] as i32 - b[c] as i32).unsigned_abs()).max().unwrap();
        sum_diff += (0..4).map(|c| (g[c] as i32 - b[c] as i32).unsigned_abs() as u64).sum::<u64>();
        if d > 1 {
            big_diff += 1;
        }
    }
    let total_px = (w * h) as usize;
    let mean_diff = sum_diff as f64 / (total_px * 4) as f64;
    assert!(mean_diff < 0.05 && big_diff * 500 < total_px, "wireframe parity drifted: mean={mean_diff:.4}, big_diff={big_diff}/{total_px}");

    // Thread-count independence on wireframe + grid + overlays + cavity + xray.
    let full = ViewportSettings { width: w, height: h, wireframe: true, grid: true, overlays: true, threads: 1, workbench: Workbench { cavity: true, cavity_type: CavityType::Both, outline: true, ..Workbench::default() }, ..ViewportSettings::default() };
    let t1 = vs.draw(&view, &full);
    let t4 = vs.draw(&view, &ViewportSettings { threads: 4, ..full });
    assert_eq!(t1, t4, "multi-threaded full viewport render must be bit-identical");

    // `draw_over` determinism & surface occlusion parity.
    let mut over1 = Vec::new();
    let mut over4 = Vec::new();
    vs.draw_over(&view, &full, &solid, &mut over1);
    vs.draw_over(&view, &ViewportSettings { threads: 4, ..full }, &solid, &mut over4);
    assert_eq!(over1, over4, "draw_over must be thread-count independent");
    assert_ne!(over1, solid, "draw_over must draw overlays over under-image");
}

#[test]
fn parity_world_cavity_lut_matches_baseline_tightly() {
    // Concave L-corner of two flat planes (+Z floor and +Y wall) so surface normals are exact.
    let mut s = Scene::new();
    let floor = primitives::plane(6.0);
    s.add_mesh_object("Floor", floor);
    let mut wall = primitives::plane(6.0);
    for p in &mut wall.positions {
        *p = Vec3::new(p.x, 0.0, p.y + 3.0);
    }
    s.add_mesh_object("Wall", wall);
    let vs = ViewportScene::new(&s);
    let view = ViewCamera { target: Vec3::new(0.0, 1.0, 1.0), distance: 6.0, yaw: -1.1, pitch: 0.45, fov_y: 0.7, ortho: false };
    let (w, h) = (160u32, 90u32);
    let base_wb = Workbench { lighting: Lighting::Flat, color: ColorType::Single, single_color: [0.5, 0.5, 0.5], ..Workbench::default() };
    let st_plain = ViewportSettings { width: w, height: h, grid: false, overlays: false, threads: 1, background: Some([0.0; 3]), workbench: base_wb, ..ViewportSettings::default() };
    let st_cav = ViewportSettings { workbench: Workbench { cavity: true, cavity_type: CavityType::World, ..base_wb }, ..st_plain };
    let plain = vs.draw(&view, &st_plain);
    let depth = vs.last_depth();
    let cav_img = vs.draw(&view, &st_cav);

    // Check that world cavity matches baseline factor within 8-bit quantization on the floor plane (exact +Z normal).
    let cam = RasterCamera::from_view(&view, w, h);
    let tx = (w as usize).div_ceil(32);
    let floor_n = cam.rotate(Vec3::Z);
    let mut checked = 0usize;
    let mut max_err = 0.0f32;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p0 = plain[(y * w as usize + x) * 4];
            if p0 == 0 {
                continue;
            }
            let li = ((y / 32) * tx + x / 32) * 1024 + (y % 32) * 32 + x % 32;
            let key = depth[li];
            if key == f32::NEG_INFINITY {
                continue;
            }
            let wp = cam.to_world(cam.unproject(x, y, key));
            // Only sample interior floor pixels (z ~ 0 and away from the z=0/y=0 crease normal flip).
            if wp.z.abs() > 0.05 || wp.y.abs() < 0.08 {
                continue;
            }
            let f_base = baseline::world_cavity_factor_baseline(&st_cav.workbench, floor_n, &depth, tx, &cam, w as usize, h as usize, x, y);
            let got_f = cav_img[(y * w as usize + x) * 4] as f32 / p0 as f32;
            max_err = max_err.max((f_base - got_f).abs());
            checked += 1;
        }
    }
    assert!(checked > 200, "expected >200 covered floor pixels, got {checked}");
    assert!(max_err < 0.015, "world cavity deviated from baseline: max_err={max_err}");
}

#[test]
fn parity_compiled_shader_graphs_render_exact_values() {
    // 1. Constant-folding chain: 40 additions of 0.01 starting from 0.05 -> 0.45.
    //    Verify path tracer evaluates exact emission color with folded + compacted program.
    let mut s = Scene::startup();
    let mut t = NodeTree::new("FoldMat", TreeKind::Shader);
    let out = t.add("ShaderNodeOutputMaterial", [400.0, 0.0]).unwrap();
    let em = t.add("ShaderNodeEmission", [200.0, 0.0]).unwrap();
    let mut cur = t.add("ShaderNodeValue", [-400.0, 0.0]).unwrap();
    t.nodes[cur].outputs[0].value = Value::Float(0.25);
    for _ in 0..10 {
        let m = t.add("ShaderNodeMath", [-200.0, 0.0]).unwrap();
        t.nodes[m].set_prop("operation", Prop::Enum("ADD".into()));
        t.nodes[m].inputs[1].value = Value::Float(0.05);
        t.link(cur, "Value", m, "Value").unwrap();
        cur = m;
    }
    t.link(cur, "Value", em, "Strength").unwrap();
    t.nodes[em].set_input("Color", Value::Color([1.0, 0.5, 0.25, 1.0]));
    t.link(em, "Emission", out, "Surface").unwrap();

    // Expected strength = 0.25 + 10 * 0.05 = 0.75 -> emission = [0.75, 0.375, 0.1875].
    let mat_idx = s.add_material(Material { name: "Fold".into(), node_tree: Some(t), ..Default::default() });
    let cube = s.find_object("Cube").unwrap();
    s.objects[cube].materials = vec![mat_idx];
    let r = render::render(&s, &RenderSettings { width: 32, height: 18, samples: 1, max_bounces: 0, threads: 1, ..RenderSettings::default() });
    let c = r.color.pixels[9 * 32 + 16];
    assert!((c[0] - 0.75).abs() < 1e-4 && (c[1] - 0.375).abs() < 1e-4 && (c[2] - 0.1875).abs() < 1e-4, "folded emission mismatch: {c:?}");

    // 2. CSE parity: identical runtime subgraphs vs separate single-branch graph render identically.
    let make_cse_scene = |duplicate: bool| {
        let mut sc = Scene::startup();
        let mut nt = NodeTree::new("CseTest", TreeKind::Shader);
        let out = nt.add("ShaderNodeOutputMaterial", [400.0, 0.0]).unwrap();
        let em = nt.add("ShaderNodeEmission", [200.0, 0.0]).unwrap();
        let geo = nt.add("ShaderNodeNewGeometry", [-400.0, 0.0]).unwrap();
        let sep1 = nt.add("ShaderNodeSeparateXYZ", [-250.0, 50.0]).unwrap();
        let sin1 = nt.add("ShaderNodeMath", [-100.0, 50.0]).unwrap();
        nt.nodes[sin1].set_prop("operation", Prop::Enum("SINE".into()));
        nt.link(geo, "Position", sep1, "Vector").unwrap();
        nt.link(sep1, "X", sin1, "Value").unwrap();
        let add = nt.add("ShaderNodeMath", [50.0, 0.0]).unwrap();
        nt.nodes[add].set_prop("operation", Prop::Enum("ADD".into()));
        nt.link(sin1, "Value", add, "Value").unwrap();
        if duplicate {
            let sep2 = nt.add("ShaderNodeSeparateXYZ", [-250.0, -50.0]).unwrap();
            let sin2 = nt.add("ShaderNodeMath", [-100.0, -50.0]).unwrap();
            nt.nodes[sin2].set_prop("operation", Prop::Enum("SINE".into()));
            nt.link(geo, "Position", sep2, "Vector").unwrap();
            nt.link(sep2, "X", sin2, "Value").unwrap();
            nt.link(sin2, "Value", add, "Value_001").unwrap();
        } else {
            nt.link(sin1, "Value", add, "Value_001").unwrap();
        }
        nt.link(add, "Value", em, "Strength").unwrap();
        nt.link(em, "Emission", out, "Surface").unwrap();
        let m = sc.add_material(Material { name: "M".into(), node_tree: Some(nt), ..Default::default() });
        let cb = sc.find_object("Cube").unwrap();
        sc.objects[cb].materials = vec![m];
        sc
    };
    let rs = RenderSettings { width: 32, height: 18, samples: 1, max_bounces: 0, threads: 1, ..RenderSettings::default() };
    let r_dup = render::render(&make_cse_scene(true), &rs);
    let r_ref = render::render(&make_cse_scene(false), &rs);
    for (a, b) in r_dup.color.pixels.iter().zip(&r_ref.color.pixels) {
        for ch in 0..4 {
            assert!((a[ch] - b[ch]).abs() < 1e-6, "CSE render diff: {a:?} vs {b:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Edge-Case & Adversarial Tests
// ---------------------------------------------------------------------------

#[test]
fn adversarial_shader_cycles_and_broken_links_compile_safely() {
    let mut s = Scene::new();

    // Case A: Direct Math cycle.
    let mut t1 = NodeTree::new("CycleMath", TreeKind::Shader);
    let out = t1.add("ShaderNodeOutputMaterial", [200.0, 0.0]).unwrap();
    let em = t1.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
    let a = t1.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    let b = t1.add("ShaderNodeMath", [-100.0, 0.0]).unwrap();
    t1.links.push(Link { from_node: a, from_socket: 0, to_node: b, to_socket: 0, muted: false });
    t1.links.push(Link { from_node: b, from_socket: 0, to_node: a, to_socket: 0, muted: false });
    t1.links.push(Link { from_node: a, from_socket: 0, to_node: em, to_socket: 1, muted: false });
    t1.link(em, "Emission", out, "Surface").unwrap();

    // Case B: Reroute cycle (stack-overflowed on origin/master!).
    let mut t2 = NodeTree::new("CycleReroute", TreeKind::Shader);
    let out2 = t2.add("ShaderNodeOutputMaterial", [200.0, 0.0]).unwrap();
    let em2 = t2.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
    let r1 = t2.add("NodeReroute", [0.0, 0.0]).unwrap();
    let r2 = t2.add("NodeReroute", [-100.0, 0.0]).unwrap();
    t2.links.push(Link { from_node: r1, from_socket: 0, to_node: r2, to_socket: 0, muted: false });
    t2.links.push(Link { from_node: r2, from_socket: 0, to_node: r1, to_socket: 0, muted: false });
    t2.links.push(Link { from_node: r1, from_socket: 0, to_node: em2, to_socket: 1, muted: false });
    t2.link(em2, "Emission", out2, "Surface").unwrap();

    // Case C: Muted node cycle (stack-overflowed on origin/master!).
    let mut t3 = NodeTree::new("CycleMuted", TreeKind::Shader);
    let out3 = t3.add("ShaderNodeOutputMaterial", [200.0, 0.0]).unwrap();
    let em3 = t3.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
    let m1 = t3.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
    let m2 = t3.add("ShaderNodeMath", [-100.0, 0.0]).unwrap();
    t3.nodes[m1].mute = true;
    t3.nodes[m2].mute = true;
    t3.links.push(Link { from_node: m1, from_socket: 0, to_node: m2, to_socket: 0, muted: false });
    t3.links.push(Link { from_node: m2, from_socket: 0, to_node: m1, to_socket: 0, muted: false });
    t3.links.push(Link { from_node: m1, from_socket: 0, to_node: em3, to_socket: 1, muted: false });
    t3.link(em3, "Emission", out3, "Surface").unwrap();

    // Case D: Out-of-bounds link indices + disconnected sockets + valid Surface link.
    let mut t4 = NodeTree::new("BadLinks", TreeKind::Shader);
    let out4 = t4.add("ShaderNodeOutputMaterial", [200.0, 0.0]).unwrap();
    let em4 = t4.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
    t4.link(em4, "Emission", out4, "Surface").unwrap();
    // Push corrupted out-of-bounds links directly (simulating malformed imported files).
    t4.links.push(Link { from_node: 999, from_socket: 99, to_node: em4, to_socket: 0, muted: false });
    t4.links.push(Link { from_node: em4, from_socket: 99, to_node: out4, to_socket: 99, muted: false });
    t4.links.push(Link { from_node: 0, from_socket: 0, to_node: 999, to_socket: 0, muted: false });

    // Case E: Self-recursive ShaderNodeGroup.
    let mut g = NodeTree::new("SelfGroup", TreeKind::Shader);
    g.outputs.push(InterfaceSocket { name: "Out".into(), ty: SocketType::Float, default: Value::Float(0.0), min: f32::MIN, max: f32::MAX });
    let go = g.add("NodeGroupOutput", [100.0, 0.0]).unwrap();
    let gn_inner = g.add("ShaderNodeGroup", [0.0, 0.0]).unwrap();
    g.nodes[gn_inner].set_prop("node_tree", Prop::Id(Some(0)));
    let mut go_n = g.nodes[go].clone();
    let mut gi_n = g.nodes[gn_inner].clone();
    sex_3d::nodes::sync_group_sockets(&mut go_n, &g);
    sex_3d::nodes::sync_group_sockets(&mut gi_n, &g);
    g.nodes[go] = go_n;
    g.nodes[gn_inner] = gi_n;
    g.link_sockets(gn_inner, 0, go, 0).unwrap();
    s.node_groups.push(g.clone());

    let mut t5 = NodeTree::new("CallSelfGroup", TreeKind::Shader);
    let out5 = t5.add("ShaderNodeOutputMaterial", [200.0, 0.0]).unwrap();
    let em5 = t5.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
    let gn5 = t5.add("ShaderNodeGroup", [0.0, 0.0]).unwrap();
    t5.nodes[gn5].set_prop("node_tree", Prop::Id(Some(0)));
    let mut gn5_n = t5.nodes[gn5].clone();
    sex_3d::nodes::sync_group_sockets(&mut gn5_n, &g);
    t5.nodes[gn5] = gn5_n;
    t5.link_sockets(gn5, 0, em5, 1).unwrap();
    t5.link(em5, "Emission", out5, "Surface").unwrap();

    for (name, tree) in [("M1", t1), ("M2", t2), ("M3", t3), ("M4", t4), ("M5", t5)] {
        s.add_material(Material { name: name.into(), node_tree: Some(tree), ..Default::default() });
    }
    // Must compile all 5 adversarial materials cleanly without panic or stack overflow.
    let _prepared = PreparedScene::new(&s);
}

#[test]
fn adversarial_viewport_zero_size_nan_and_near_clipped_lines() {
    let s = Scene::startup();
    let vs = ViewportScene::new(&s);
    let view = ViewCamera::default();

    // 1. Zero-size viewports: draw, draw_into, draw_over, pick.
    for (w, h) in [(0, 0), (0, 100), (100, 0)] {
        let st = ViewportSettings { width: w, height: h, wireframe: true, grid: true, ..ViewportSettings::default() };
        assert!(vs.draw(&view, &st).is_empty());
        let mut out = vec![42u8; 16];
        vs.draw_over(&view, &st, &[], &mut out);
        assert!(out.is_empty());
        assert_eq!(vs.pick(&view, w, h, 0.0, 0.0), None);
    }

    // 2. NaN camera & NaN pick coordinates: must not panic and must produce clean background / None.
    let st = ViewportSettings { width: 64, height: 48, wireframe: true, grid: true, background: Some([0.25, 0.5, 0.75]), ..ViewportSettings::default() };
    let nan_cam = ViewCamera { target: Vec3::new(f32::NAN, 0.0, 0.0), distance: f32::NAN, yaw: f32::NAN, pitch: 0.5, fov_y: 0.7, ortho: false };
    let px = vs.draw(&nan_cam, &st);
    assert_eq!(px.len(), 64 * 48 * 4);
    assert_eq!(&px[0..4], &[64, 128, 191, 255]);
    assert_eq!(vs.pick(&nan_cam, 64, 48, 32.0, 24.0), None);
    assert_eq!(vs.pick(&view, 64, 48, f32::NAN, 24.0), None);

    // 3. NaN vertex coords inside a mesh alongside valid geometry: must not poison AABB or panic.
    let mut s_nan = Scene::new();
    let mut m = primitives::cube(2.0);
    m.positions.push(Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY));
    let cube = s_nan.add_mesh_object("NanCube", m);
    let vs_nan = ViewportScene::new(&s_nan);
    let px_nan = vs_nan.draw(&view, &ViewportSettings { width: 80, height: 60, wireframe: true, ..ViewportSettings::default() });
    assert_eq!(px_nan.len(), 80 * 60 * 4);
    assert_eq!(vs_nan.pick(&view, 80, 60, 40.0, 30.0), Some(cube));

    // 4. Behind-camera & giant close-to-camera line clipping (regression test for `steps > 1e5` drop).
    // Camera at (+0.2, 0, 0) looks along -X with right = +Y; line spans y in [-5000, +5000] across screen center,
    // plus a diagonal line starting behind the camera (+10, -5000, 0) and crossing in front (-10, +5000, 0).
    let mut s_line = Scene::new();
    let mut m_line = sex_3d::mesh::Mesh::new();
    m_line.positions = vec![
        Vec3::new(0.0, -5000.0, 0.0),
        Vec3::new(0.0, 5000.0, 0.0),
        Vec3::new(10.0, -5000.0, 0.0),
        Vec3::new(-10.0, 5000.0, 0.0),
    ];
    m_line.loose_edges = vec![[0, 1], [2, 3]];
    s_line.add_mesh_object("HugeLine", m_line);
    let vs_line = ViewportScene::new(&s_line);
    let close_cam = ViewCamera { target: Vec3::ZERO, distance: 0.2, yaw: 0.0, pitch: 0.0, fov_y: 0.8, ortho: false };
    let bg_st = ViewportSettings { width: 120, height: 80, grid: false, overlays: true, wireframe: false, background: Some([1.0, 1.0, 1.0]), threads: 1, ..ViewportSettings::default() };
    let line_img = vs_line.draw(&close_cam, &bg_st);
    // The black loose edge crossing y = 40 must actually be drawn (not dropped by `steps > 1e5`).
    let drawn = line_img.chunks_exact(4).filter(|p| p[0] < 200).count();
    assert!(drawn >= 80, "expected huge screen-crossing line to draw after 2D clip, got only {drawn} px");

    // 5. `patch_object` must invalidate Tier-2 cached pick BVH.
    let mut s_patch = build_multi_object_scene(3, 16, 12);
    let mut vs_patch = ViewportScene::new(&s_patch);
    let pcam = ViewCamera { target: Vec3::new(0.0, 0.0, 0.65), distance: 10.0, yaw: -0.6, pitch: 0.5, fov_y: 0.7, ortho: false };
    let center_obj = 4usize; // middle sphere at (0, 0, 0.65)
    // Call pick twice so Tier-2 BVH is built and cached.
    assert_eq!(vs_patch.pick(&pcam, 160, 90, 80.0, 45.0), Some(center_obj));
    assert_eq!(vs_patch.pick(&pcam, 160, 90, 80.0, 45.0), Some(center_obj));
    // Move center sphere far away via patch_object.
    let mi = match s_patch.objects[center_obj].data {
        ObjectData::Mesh(mi) => mi,
        _ => unreachable!(),
    };
    for p in &mut s_patch.meshes[mi].positions {
        *p += Vec3::new(100.0, 100.0, 0.0);
    }
    let all: Vec<u32> = (0..s_patch.meshes[mi].positions.len() as u32).collect();
    let normals = s_patch.meshes[mi].vertex_normals();
    assert!(vs_patch.patch_object(center_obj, &s_patch.meshes[mi].positions, &normals, &all));
    // Next pick at screen center must no longer hit `center_obj`!
    assert_ne!(vs_patch.pick(&pcam, 160, 90, 80.0, 45.0), Some(center_obj));

    // 6. Axis-aligned orthographic ray lying exactly on an AABB boundary face (both <512 tris and >=512 tris Tier-2 BVH).
    let mut s_axis = Scene::new();
    let cube_id = s_axis.add_mesh_object("UnitCube", primitives::cube(2.0));
    let vs_axis = ViewportScene::new(&s_axis);
    let base_axis = baseline::PickData::from_scene(&s_axis);
    let axis_cam = ViewCamera { target: Vec3::new(0.0, -1.0, 0.0), distance: 10.0, yaw: 0.0, pitch: 0.0, fov_y: 0.7, ortho: true };
    assert_eq!(base_axis.pick(&axis_cam, 160, 90, 80.0, 45.0), Some(cube_id));
    assert_eq!(vs_axis.pick(&axis_cam, 160, 90, 80.0, 45.0), Some(cube_id));

    // Same with >=512 triangles + repeated picks (triggers Tier-2 BVH caching).
    let mut s_axis_dense = Scene::new();
    let dense_cube = s_axis_dense.add_mesh_object("UnitCube", primitives::cube(2.0));
    let filler = s_axis_dense.add_mesh_object("Filler", primitives::uv_sphere(32, 24, 0.5));
    s_axis_dense.objects[filler].transform.location = Vec3::new(0.0, 10.0, 0.0);
    let vs_axis_dense = ViewportScene::new(&s_axis_dense);
    let base_axis_dense = baseline::PickData::from_scene(&s_axis_dense);
    // Prime Tier-2 BVH with two non-axis-aligned picks, then test the exact axis-aligned boundary pick.
    let _ = vs_axis_dense.pick(&pcam, 160, 90, 80.0, 45.0);
    let _ = vs_axis_dense.pick(&pcam, 160, 90, 80.0, 45.0);
    assert_eq!(base_axis_dense.pick(&axis_cam, 160, 90, 80.0, 45.0), Some(dense_cube));
    assert_eq!(vs_axis_dense.pick(&axis_cam, 160, 90, 80.0, 45.0), Some(dense_cube));
}

// ---------------------------------------------------------------------------
// 3. Paired `--release` Wall-Clock Microbenchmarks
// ---------------------------------------------------------------------------

#[test]
fn bench_paired_shader_compile_and_viewport() {
    let trials = 7usize;

    // --- Benchmark 1: Shader Graph Compilation (16 materials x ~650 nodes / ~1200 links each) ---
    let mut shader_scene = Scene::new();
    let trees: Vec<NodeTree> = (0..16).map(|_| build_large_shader_tree(220, 200)).collect();
    for (i, t) in trees.iter().cloned().enumerate() {
        shader_scene.add_material(Material { name: format!("Mat_{i}"), node_tree: Some(t), ..Default::default() });
    }
    let mut base_compile = Vec::with_capacity(trials);
    let mut opt_compile = Vec::with_capacity(trials);
    // Warmup
    black_box(PreparedScene::new(&shader_scene));
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut sum = 0usize;
        for t in &trees {
            sum += baseline::compile_graph_baseline(t);
        }
        black_box(sum);
        base_compile.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        black_box(PreparedScene::new(&shader_scene));
        opt_compile.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let b1 = median_ms(base_compile);
    let o1 = median_ms(opt_compile);

    // --- Benchmark 2: Viewport Wireframe Line Stage (1280x720, 2 visible + 2 frustum-culled spheres, ~150k edges) ---
    let mut wire_scene = Scene::new();
    for (name, pos) in [
        ("VisA", Vec3::new(-1.8, 0.0, 0.0)),
        ("VisB", Vec3::new(1.8, 0.0, 0.0)),
        ("OffscreenA", Vec3::new(0.0, -400.0, 0.0)),
        ("OffscreenB", Vec3::new(0.0, 400.0, 0.0)),
    ] {
        let mut sp = primitives::uv_sphere(160, 120, 1.3);
        for f in &mut sp.faces {
            f.smooth = true;
        }
        let oi = wire_scene.add_mesh_object(name, sp);
        wire_scene.objects[oi].transform.location = pos;
    }
    let vs_wire = ViewportScene::new(&wire_scene);
    let view_wire = ViewCamera { target: Vec3::ZERO, distance: 7.5, yaw: -0.6, pitch: 0.45, fov_y: 0.7, ortho: false };
    let (w, h) = (1280u32, 720u32);
    let st_solid = ViewportSettings { width: w, height: h, wireframe: false, grid: false, overlays: false, threads: 1, ..ViewportSettings::default() };
    let st_wire = ViewportSettings { wireframe: true, ..st_solid };
    let mut solid_buf = Vec::new();
    vs_wire.draw_into(&view_wire, &st_solid, &mut solid_buf);
    let depth_buf = vs_wire.last_depth();
    let cam_wire = RasterCamera::from_view(&view_wire, w, h);
    let mut raw_edges = Vec::new();
    for oi in 0..wire_scene.objects.len() {
        let (wmesh, _) = wire_scene.world_mesh(oi).unwrap();
        raw_edges.extend(
            wmesh
                .edges()
                .into_iter()
                .map(|e| baseline::RawLine { a: wmesh.positions[e[0] as usize], b: wmesh.positions[e[1] as usize], color: [0.0; 3], alpha: 0.6 }),
        );
    }

    let mut base_wire = Vec::with_capacity(trials);
    let mut opt_solid_t = Vec::with_capacity(trials);
    let mut opt_wire_full = Vec::with_capacity(trials);
    let mut scratch_out = solid_buf.clone();
    vs_wire.draw_into(&view_wire, &st_wire, &mut scratch_out);
    for _ in 0..trials {
        scratch_out.copy_from_slice(&solid_buf);
        let t0 = Instant::now();
        baseline::raster_lines_baseline(&cam_wire, &raw_edges, w as usize, h as usize, &depth_buf, &mut scratch_out);
        black_box(scratch_out[0]);
        base_wire.push(t0.elapsed().as_secs_f64() * 1e3);

        let ts = Instant::now();
        vs_wire.draw_into(&view_wire, &st_solid, &mut scratch_out);
        black_box(scratch_out[0]);
        opt_solid_t.push(ts.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        vs_wire.draw_into(&view_wire, &st_wire, &mut scratch_out);
        black_box(scratch_out[0]);
        opt_wire_full.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let b2_lines = median_ms(base_wire);
    let o2_solid = median_ms(opt_solid_t);
    let o2_full = median_ms(opt_wire_full);
    let o2_delta = (o2_full - o2_solid).max(0.05);

    // --- Benchmark 3: Viewport World Cavity Stage (640x360 smooth sphere, single thread) ---
    let mut cav_scene = Scene::new();
    let mut cav_sp = primitives::uv_sphere(64, 48, 2.0);
    for f in &mut cav_sp.faces {
        f.smooth = true;
    }
    cav_scene.add_mesh_object("CavSphere", cav_sp);
    let vs_cav = ViewportScene::new(&cav_scene);
    let view_cav = ViewCamera { target: Vec3::ZERO, distance: 5.5, yaw: -0.6, pitch: 0.45, fov_y: 0.7, ortho: false };
    let (cw, ch) = (640u32, 360u32);
    let st_cav_plain = ViewportSettings { width: cw, height: ch, grid: false, overlays: false, threads: 1, workbench: Workbench { lighting: Lighting::Flat, ..Workbench::default() }, ..ViewportSettings::default() };
    let st_cav = ViewportSettings { workbench: Workbench { cavity: true, cavity_type: CavityType::World, ..st_cav_plain.workbench }, ..st_cav_plain };
    let mut cav_buf = Vec::new();
    vs_cav.draw_into(&view_cav, &st_cav_plain, &mut cav_buf);
    let cav_depth = vs_cav.last_depth();
    let cam_cav = RasterCamera::from_view(&view_cav, cw, ch);
    let ctx = (cw as usize).div_ceil(32);
    let mut cav_norms = vec![Vec3::ZERO; (cw * ch) as usize];
    for y in 0..ch as usize {
        for x in 0..cw as usize {
            let li = ((y / 32) * ctx + x / 32) * 1024 + (y % 32) * 32 + x % 32;
            if cav_depth[li] != f32::NEG_INFINITY {
                cav_norms[y * cw as usize + x] = Vec3::new(0.0, 0.0, 1.0);
            }
        }
    }
    let mut base_cav = Vec::with_capacity(trials);
    let mut opt_cav_plain = Vec::with_capacity(trials);
    let mut opt_cav_full = Vec::with_capacity(trials);
    vs_cav.draw_into(&view_cav, &st_cav, &mut cav_buf);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for y in 0..ch as usize {
            for x in 0..cw as usize {
                let n = cav_norms[y * cw as usize + x];
                if n != Vec3::ZERO {
                    acc += baseline::world_cavity_factor_baseline(&st_cav.workbench, n, &cav_depth, ctx, &cam_cav, cw as usize, ch as usize, x, y);
                }
            }
        }
        black_box(acc);
        base_cav.push(t0.elapsed().as_secs_f64() * 1e3);

        let tp = Instant::now();
        vs_cav.draw_into(&view_cav, &st_cav_plain, &mut cav_buf);
        black_box(cav_buf[0]);
        opt_cav_plain.push(tp.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        vs_cav.draw_into(&view_cav, &st_cav, &mut cav_buf);
        black_box(cav_buf[0]);
        opt_cav_full.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let b3_cav = median_ms(base_cav);
    let o3_plain = median_ms(opt_cav_plain);
    let o3_full = median_ms(opt_cav_full);
    let o3_delta = (o3_full - o3_plain).max(0.05);

    // --- Benchmark 4: Viewport Picking (36 objects / ~36k tris) ---
    let pick_scene = build_multi_object_scene(6, 24, 20);
    let pick_base = baseline::PickData::from_scene(&pick_scene);
    let pick_opt = ViewportScene::new(&pick_scene);
    let pick_view = ViewCamera { target: Vec3::new(0.0, 0.0, 0.5), distance: 18.0, yaw: -0.65, pitch: 0.55, fov_y: 0.7, ortho: false };
    let queries: Vec<(f32, f32)> = (0..20).flat_map(|y| (0..20).map(move |x| (x as f32 * 64.0 + 32.0, y as f32 * 36.0 + 18.0))).collect();

    // 4a. Single-shot Tier-1 (object AABB cull, fresh scene clone per trial so no BVH is built).
    let mut base_pick_1 = Vec::with_capacity(trials);
    let mut opt_pick_1 = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        black_box(pick_base.pick(&pick_view, 1280, 720, 640.0, 360.0));
        base_pick_1.push(t0.elapsed().as_secs_f64() * 1e3);

        let fresh = pick_opt.clone();
        let t1 = Instant::now();
        black_box(fresh.pick(&pick_view, 1280, 720, 640.0, 360.0));
        opt_pick_1.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let b4a = median_ms(base_pick_1);
    let o4a = median_ms(opt_pick_1);

    // 4b. Interactive 400-ray Tier-2 cached SAH-BVH.
    black_box(pick_opt.pick(&pick_view, 1280, 720, 640.0, 360.0));
    black_box(pick_opt.pick(&pick_view, 1280, 720, 640.0, 360.0));
    let mut base_pick = Vec::with_capacity(trials);
    let mut opt_pick = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut hits = 0usize;
        for &(qx, qy) in &queries {
            hits += pick_base.pick(&pick_view, 1280, 720, qx, qy).is_some() as usize;
        }
        black_box(hits);
        base_pick.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let mut hits = 0usize;
        for &(qx, qy) in &queries {
            hits += pick_opt.pick(&pick_view, 1280, 720, qx, qy).is_some() as usize;
        }
        black_box(hits);
        opt_pick.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let b4 = median_ms(base_pick);
    let o4 = median_ms(opt_pick);

    println!("\n=== sex-3d Viewport + Shader Compile Paired Benchmarks (median of {trials} trials) ===");
    println!("1. Shader compile (16 mats x ~650 nodes): baseline={b1:.3} ms  optimized={o1:.3} ms  speedup={:.2}x", b1 / o1);
    println!(
        "2. Wireframe stage 1280x720 (~150k edges, 1T): baseline_lines={b2_lines:.3} ms  opt_wire_delta={o2_delta:.3} ms (solid={o2_solid:.3}, full={o2_full:.3})  stage_speedup={:.2}x",
        b2_lines / o2_delta
    );
    println!(
        "3. World cavity stage 640x360 (1T):       baseline_cav={b3_cav:.3} ms  opt_cav_delta={o3_delta:.3} ms (plain={o3_plain:.3}, full={o3_full:.3})  stage_speedup={:.2}x",
        b3_cav / o3_delta
    );
    println!("4a. Pick single-shot Tier-1 (36 objs):    baseline={b4a:.4} ms  optimized={o4a:.4} ms  speedup={:.2}x", b4a / o4a);
    println!("4b. Pick 400 rays Tier-2 BVH (36 objs):   baseline={b4:.3} ms  optimized={o4:.3} ms  speedup={:.2}x", b4 / o4);

    assert!(b1 > 0.0 && o1 > 0.0 && b2_lines > 0.0 && o2_delta > 0.0 && b3_cav > 0.0 && o3_delta > 0.0 && b4a > 0.0 && o4a > 0.0 && b4 > 0.0 && o4 > 0.0);
}
