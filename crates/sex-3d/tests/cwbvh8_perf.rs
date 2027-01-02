// SPDX-License-Identifier: GPL-3.0-only
//! Correctness, edge-case, and matched-load performance tests for CWBVH8 and CowMesh.

use sex_3d::gpu::cwbvh::{
    intersect_tri_mt, CowMesh, CowMeshUndoStack, Cwbvh, CwbvhNode, PAGE_VERTS,
};
use sex_3d::gpu::pack::GpuTri;
use sex_3d::math::Vec3;
use sex_3d::mesh::Mesh;
use sex_3d::primitives;
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
    fn unit_vec(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l2 = v.length_squared();
            if l2 > 1e-4 && l2 <= 1.0 {
                return v / l2.sqrt();
            }
        }
    }
}

fn make_tri(v0: Vec3, v1: Vec3, v2: Vec3) -> GpuTri {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let n = e1.cross(e2).normalize().to_array();
    GpuTri {
        v0: v0.to_array(),
        mat_id: 0,
        e1: e1.to_array(),
        _pad0: 0,
        e2: e2.to_array(),
        _pad1: 0,
        n0: n,
        _pad2: 0,
        n1: n,
        _pad3: 0,
        n2: n,
        _pad4: 0,
    }
}

fn mesh_to_gpu_tris(mesh: &Mesh, offset: Vec3, scale: f32) -> Vec<GpuTri> {
    let normals = mesh.vertex_normals();
    let mut out = Vec::new();
    for tri in mesh.triangulate() {
        let [ia, ib, ic] = tri.verts.map(|i| i as usize);
        let v0 = mesh.positions[ia] * scale + offset;
        let v1 = mesh.positions[ib] * scale + offset;
        let v2 = mesh.positions[ic] * scale + offset;
        out.push(GpuTri {
            v0: v0.to_array(),
            mat_id: 0,
            e1: (v1 - v0).to_array(),
            _pad0: 0,
            e2: (v2 - v0).to_array(),
            _pad1: 0,
            n0: normals[ia].to_array(),
            _pad2: 0,
            n1: normals[ib].to_array(),
            _pad3: 0,
            n2: normals[ic].to_array(),
            _pad4: 0,
        });
    }
    out
}

fn brute_force_intersect(
    tris: &[GpuTri],
    origin: Vec3,
    dir: Vec3,
    tmax: f32,
) -> Option<(f32, u32, f32, f32)> {
    let mut best_t = tmax;
    let mut best_hit = None;
    for (i, tri) in tris.iter().enumerate() {
        if let Some((t, u, v)) = intersect_tri_mt(origin, dir, tri, best_t) {
            best_t = t;
            best_hit = Some((t, i as u32, u, v));
        }
    }
    best_hit
}

fn assert_hit_eq(
    cwbvh_hit: Option<(f32, u32, f32, f32)>,
    bf_hit: Option<(f32, u32, f32, f32)>,
    ctx: &str,
) {
    match (cwbvh_hit, bf_hit) {
        (Some((ct, ci, cu, cv)), Some((bt, bi, bu, bv))) => {
            let tol = 1e-4_f32.max(bt.abs() * 1e-5);
            assert!(
                (ct - bt).abs() <= tol,
                "{ctx}: t mismatch cwbvh={ct} vs bf={bt} (ci={ci}, bi={bi})"
            );
            if ci == bi {
                assert!(
                    (cu - bu).abs() <= 1e-4 && (cv - bv).abs() <= 1e-4,
                    "{ctx}: bary mismatch ({cu},{cv}) vs ({bu},{bv})"
                );
            }
        }
        (None, None) => {}
        (c, b) => panic!("{ctx}: hit/miss mismatch cwbvh={c:?} vs bf={b:?}"),
    }
}

fn build_parity_scene() -> Vec<GpuTri> {
    let mut tris = Vec::new();
    tris.extend(mesh_to_gpu_tris(
        &primitives::ico_sphere(3, 1.0),
        Vec3::new(-2.1, 0.2, 0.1),
        1.0,
    ));
    tris.extend(mesh_to_gpu_tris(
        &primitives::torus(28, 14, 1.1, 0.35),
        Vec3::new(1.8, -0.3, 0.4),
        1.0,
    ));
    tris.extend(mesh_to_gpu_tris(
        &primitives::grid(20, 20, 6.0),
        Vec3::new(0.0, -2.0, 0.0),
        1.0,
    ));
    tris.extend(mesh_to_gpu_tris(
        &primitives::cube(1.2),
        Vec3::new(0.2, 1.8, -1.2),
        1.0,
    ));
    tris
}

#[test]
fn cwbvh8_node_layout_exact_80_bytes() {
    assert_eq!(std::mem::size_of::<CwbvhNode>(), 80);
    assert_eq!(std::mem::align_of::<CwbvhNode>(), 4);
}

#[test]
fn cwbvh8_edge_cases_empty_single_degenerate_extreme_deep() {
    // 1. Empty mesh
    let (empty, estats) = Cwbvh::build(Vec::new());
    assert_eq!(estats.tri_count, 0);
    assert!(empty.nodes.is_empty());
    assert!(empty.intersect(Vec3::ZERO, Vec3::Z, 100.0).is_none());
    assert!(!empty.occluded(Vec3::ZERO, Vec3::Z, 100.0));

    // 2. Single triangle (1 tri)
    let single_tri = vec![make_tri(
        Vec3::new(-1.0, -1.0, 2.0),
        Vec3::new(1.0, -1.0, 2.0),
        Vec3::new(0.0, 1.0, 2.0),
    )];
    let (c1, s1) = Cwbvh::build(single_tri);
    assert_eq!(s1.tri_count, 1);
    assert_hit_eq(
        c1.intersect(Vec3::ZERO, Vec3::Z, 10.0),
        brute_force_intersect(&c1.tris, Vec3::ZERO, Vec3::Z, 10.0),
        "single_tri_hit",
    );
    assert!(c1.intersect(Vec3::ZERO, Vec3::Z, 10.0).is_some());
    assert!(c1.occluded(Vec3::ZERO, Vec3::Z, 10.0));
    assert!(c1.intersect(Vec3::ZERO, -Vec3::Z, 10.0).is_none());
    assert!(!c1.occluded(Vec3::ZERO, -Vec3::Z, 10.0));
    assert!(c1.intersect(Vec3::ZERO, Vec3::Z, 1.5).is_none());
    assert!(!c1.occluded(Vec3::ZERO, Vec3::Z, 1.5));

    // 3. Degenerate + valid triangles mixed
    let deg_tris = vec![
        make_tri(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
        make_tri(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0)),
        make_tri(Vec3::new(-0.5, -0.5, 3.0), Vec3::new(0.5, -0.5, 3.0), Vec3::new(0.0, 0.5, 3.0)),
        make_tri(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 5.0), Vec3::new(1.0, 0.0, 5.0)),
    ];
    let (cd, _) = Cwbvh::build(deg_tris);
    for z_dir in [1.0f32, -1.0] {
        let dir = Vec3::new(0.0, 0.0, z_dir);
        assert_hit_eq(
            cd.intersect(Vec3::ZERO, dir, 20.0),
            brute_force_intersect(&cd.tris, Vec3::ZERO, dir, 20.0),
            "degenerate_mix",
        );
    }

    // 4. Axis-aligned zero-direction rays (all 6 cardinal directions, including grazing planes)
    let scene = build_parity_scene();
    let (cwbvh, _) = Cwbvh::build(scene);
    let cardinal_dirs = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ];
    let mut rng = Rng::new(0xA115_A116_0001);
    for &dir in &cardinal_dirs {
        for r in 0..120 {
            let origin = Vec3::new(
                rng.range(-4.0, 4.0),
                rng.range(-4.0, 4.0),
                rng.range(-4.0, 4.0),
            );
            let tmax = if r % 10 == 0 { f32::INFINITY } else { 50.0 };
            let bf = brute_force_intersect(&cwbvh.tris, origin, dir, tmax);
            assert_hit_eq(
                cwbvh.intersect(origin, dir, tmax),
                bf,
                "cardinal_zero_dir",
            );
            assert_eq!(cwbvh.occluded(origin, dir, tmax), bf.is_some(), "cardinal_zero_dir_occ");
        }
    }

    // 5. Extreme coordinates (large world offset 1e6 + small micro-triangles)
    let base = Vec3::new(1.0e6, -2.5e6, 7.5e5);
    let extreme_tris = mesh_to_gpu_tris(&primitives::ico_sphere(2, 1.0), base, 1.0);
    let (ce, _) = Cwbvh::build(extreme_tris);
    let mut hit_extreme = 0usize;
    for _ in 0..200 {
        let origin = base + Vec3::new(rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0));
        let target = base + Vec3::new(rng.range(-1.2, 1.2), rng.range(-1.2, 1.2), rng.range(-1.2, 1.2));
        let dir = (target - origin).normalize();
        let ch = ce.intersect(origin, dir, 50.0);
        let bh = brute_force_intersect(&ce.tris, origin, dir, 50.0);
        if bh.is_some() {
            hit_extreme += 1;
        }
        assert_hit_eq(ch, bh, "extreme_coords");
    }
    assert!(hit_extreme > 40, "expected >40 hits at extreme coords, got {hit_extreme}");

    // 6. Deep / adversarial trees:
    // (a) 256 triangles with identical centroids (tests midpoint fallback & deep binary tree)
    let mut coincident = Vec::with_capacity(256);
    for i in 0..256 {
        let ang = (i as f32) * 0.13;
        let r = 0.5 + (i % 7) as f32 * 0.1;
        let v0 = Vec3::new(r * ang.cos(), r * ang.sin(), 0.0);
        let v1 = Vec3::new(-r * ang.cos(), -r * ang.sin(), 0.25);
        let v2 = Vec3::new(0.0, 0.0, -0.25);
        coincident.push(make_tri(v0, v1, v2));
    }
    let (cc, _) = Cwbvh::build(coincident);
    for _ in 0..100 {
        let origin = Vec3::new(rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
        let dir = (Vec3::ZERO - origin).normalize();
        assert_hit_eq(
            cc.intersect(origin, dir, 20.0),
            brute_force_intersect(&cc.tris, origin, dir, 20.0),
            "coincident_deep",
        );
    }

    // (b) Geometric progression strip (forces deep skewed SAH tree)
    let mut skewed = Vec::with_capacity(128);
    let mut x = 1.0f32;
    for i in 0..128 {
        let s = x * 0.05;
        let y = (i % 5) as f32 * 0.1;
        skewed.push(make_tri(
            Vec3::new(x, y, 0.0),
            Vec3::new(x + s, y, 0.0),
            Vec3::new(x, y + s, 0.1),
        ));
        x *= 1.08;
    }
    let (cs, _) = Cwbvh::build(skewed);
    for i in 0..64 {
        let target_x = 1.08f32.powi((i * 2) as i32);
        let origin = Vec3::new(target_x, 0.2, -5.0);
        let dir = Vec3::Z;
        assert_hit_eq(
            cs.intersect(origin, dir, 20.0),
            brute_force_intersect(&cs.tris, origin, dir, 20.0),
            "skewed_deep",
        );
    }
}

#[test]
fn cwbvh8_parity_coherent_and_incoherent_rays() {
    let tris = build_parity_scene();
    let orig_count = tris.len();
    let (cwbvh, stats) = Cwbvh::build(tris);

    assert_eq!(stats.tri_count, orig_count);
    assert_eq!(cwbvh.tris.len(), orig_count);
    assert_eq!(cwbvh.orig_tri_indices.len(), orig_count);
    assert!(stats.compression_ratio_vs_bvh2 > 1.5);
    assert!(stats.avg_children_per_node > 3.0);

    // Coherent primary camera rays (50x50 = 2,500 rays)
    let cam_origin = Vec3::new(0.0, 0.5, 6.5);
    let mut coherent_hits = 0usize;
    for py in 0..50 {
        for px in 0..50 {
            let u = (px as f32 + 0.5) / 50.0 * 2.0 - 1.0;
            let v = (py as f32 + 0.5) / 50.0 * 2.0 - 1.0;
            let dir = Vec3::new(u * 0.8, v * 0.8, -1.0).normalize();
            let ch = cwbvh.intersect(cam_origin, dir, 100.0);
            let bh = brute_force_intersect(&cwbvh.tris, cam_origin, dir, 100.0);
            if bh.is_some() {
                coherent_hits += 1;
            }
            assert_hit_eq(ch, bh, "coherent_ray");
            assert_eq!(cwbvh.occluded(cam_origin, dir, 100.0), bh.is_some(), "coherent_occ");
            if let Some((bt, _, _, _)) = bh {
                // Short shadow ray just before the hit must NOT be occluded; just after MUST be occluded.
                assert!(!cwbvh.occluded(cam_origin, dir, (bt - 1e-3).max(0.0)));
                assert!(cwbvh.occluded(cam_origin, dir, bt + 1e-3));
            }
        }
    }
    assert!(coherent_hits > 500, "expected >500 coherent hits, got {coherent_hits}");

    // Incoherent omnidirectional rays across all 8 octants (2,500 rays)
    let mut rng = Rng::new(0xBEEF_CAFE_7777_0003);
    let mut incoherent_hits = 0usize;
    for _ in 0..2500 {
        let origin = Vec3::new(
            rng.range(-4.5, 4.5),
            rng.range(-3.5, 3.5),
            rng.range(-4.5, 4.5),
        );
        let dir = rng.unit_vec();
        let tmax = rng.range(1.0, 30.0);
        let ch = cwbvh.intersect(origin, dir, tmax);
        let bh = brute_force_intersect(&cwbvh.tris, origin, dir, tmax);
        if bh.is_some() {
            incoherent_hits += 1;
        }
        assert_hit_eq(ch, bh, "incoherent_ray");
        assert_eq!(cwbvh.occluded(origin, dir, tmax), bh.is_some(), "incoherent_occ");
    }
    assert!(incoherent_hits > 300, "expected >300 incoherent hits, got {incoherent_hits}");
}

#[test]
fn cwbvh8_far_from_parent_origin_no_cancellation() {
    // Regression for catastrophic cancellation when parent `p.x = 0` spans [0, 8000]
    // and rays originate right next to a child wall/flat-AABB at x = 8000 (and x = 200).
    for far_x in [200.0f32, 8000.0f32] {
        let mut tris = Vec::new();
        // Anchor parent `p.x = 0` with an object at the origin.
        tris.extend(mesh_to_gpu_tris(&primitives::cube(1.0), Vec3::ZERO, 1.0));
        // Flat X-plane wall at `x = far_x` (y in [0, 2], z in [-1, 1]) + small cube nearby.
        tris.push(make_tri(
            Vec3::new(far_x, 0.0, -1.0),
            Vec3::new(far_x, 0.0, 1.0),
            Vec3::new(far_x, 2.0, -1.0),
        ));
        tris.push(make_tri(
            Vec3::new(far_x, 0.0, 1.0),
            Vec3::new(far_x, 2.0, 1.0),
            Vec3::new(far_x, 2.0, -1.0),
        ));
        tris.extend(mesh_to_gpu_tris(
            &primitives::ico_sphere(1, 0.5),
            Vec3::new(far_x + 2.0, 1.0, 0.0),
            1.0,
        ));

        let (cwbvh, _) = Cwbvh::build(tris);
        let mut rng = Rng::new(0xFA80_0001 ^ (far_x.to_bits() as u64));

        // 1. Dead-center short-range hits & tight shadow rays (`tmax = bt + 1e-3`).
        let mut center_hits = 0usize;
        for _ in 0..500 {
            let origin = Vec3::new(
                far_x - rng.range(0.02, 0.15),
                rng.range(0.2, 1.8),
                rng.range(-0.8, 0.8),
            );
            let target = Vec3::new(far_x, rng.range(0.2, 1.8), rng.range(-0.8, 0.8));
            let dir = (target - origin).normalize();
            let bf = brute_force_intersect(&cwbvh.tris, origin, dir, 100.0);
            let ch = cwbvh.intersect(origin, dir, 100.0);
            assert_hit_eq(ch, bf, "far_child_center");
            if let Some((bt, _, _, _)) = bf {
                center_hits += 1;
                let tight_max = bt + 1e-3;
                assert_hit_eq(
                    cwbvh.intersect(origin, dir, tight_max),
                    brute_force_intersect(&cwbvh.tris, origin, dir, tight_max),
                    "far_child_tight_tmax",
                );
                assert!(
                    cwbvh.occluded(origin, dir, tight_max),
                    "far_x={far_x}: shadow ray missed at bt={bt}, tmax={tight_max}"
                );
                assert!(!cwbvh.occluded(origin, dir, (bt - 1e-3).max(0.0)));
            }
        }
        assert!(center_hits >= 490, "far_x={far_x}: expected >=490 center hits, got {center_hits}");

        // 2. Near-edge flat-AABB hits (`y_at_hit = 0.002`) with `tmax = 100.0`.
        let mut edge_hits = 0usize;
        for _ in 0..500 {
            let origin = Vec3::new(
                far_x - rng.range(0.02, 0.15),
                rng.range(-0.2, 0.3),
                rng.range(-0.8, 0.8),
            );
            let target = Vec3::new(far_x, 0.002, rng.range(-0.8, 0.8));
            let dir = (target - origin).normalize();
            let bf = brute_force_intersect(&cwbvh.tris, origin, dir, 100.0);
            let ch = cwbvh.intersect(origin, dir, 100.0);
            assert_hit_eq(ch, bf, "far_child_edge_grazing");
            assert_eq!(
                cwbvh.occluded(origin, dir, 100.0),
                bf.is_some(),
                "far_child_edge_grazing_occ"
            );
            if bf.is_some() {
                edge_hits += 1;
            }
        }
        assert!(edge_hits >= 480, "far_x={far_x}: expected >=480 edge hits, got {edge_hits}");
    }
}

#[test]
fn cwbvh8_nan_inf_zero_dir_and_invalid_tmax_guards() {
    let (cwbvh, _) = Cwbvh::build(build_parity_scene());

    let bad_origins = [
        Vec3::new(f32::NAN, 0.0, 5.0),
        Vec3::new(0.0, f32::NAN, 5.0),
        Vec3::new(0.0, 0.0, f32::NAN),
        Vec3::new(f32::INFINITY, 0.0, 5.0),
        Vec3::new(0.0, f32::NEG_INFINITY, 5.0),
        Vec3::new(0.0, 0.0, f32::INFINITY),
    ];
    for o in bad_origins {
        assert!(cwbvh.intersect(o, -Vec3::Z, 100.0).is_none());
        assert!(!cwbvh.occluded(o, -Vec3::Z, 100.0));
    }

    let bad_dirs = [
        Vec3::new(f32::NAN, 0.0, -1.0),
        Vec3::new(0.0, f32::NAN, -1.0),
        Vec3::new(0.0, 0.0, f32::NAN),
        Vec3::new(f32::INFINITY, 0.0, -1.0),
        Vec3::new(0.0, f32::NEG_INFINITY, -1.0),
        Vec3::ZERO,
        Vec3::new(-0.0, -0.0, -0.0),
    ];
    let good_origin = Vec3::new(0.0, 0.0, 5.0);
    for d in bad_dirs {
        assert!(cwbvh.intersect(good_origin, d, 100.0).is_none());
        assert!(!cwbvh.occluded(good_origin, d, 100.0));
    }

    for bad_tmax in [f32::NAN, f32::NEG_INFINITY, -10.0, 0.0, 1e-7, 1e-6] {
        assert!(cwbvh.intersect(good_origin, -Vec3::Z, bad_tmax).is_none());
        assert!(!cwbvh.occluded(good_origin, -Vec3::Z, bad_tmax));
    }
}

#[test]
fn cow_mesh_snapshot_isolation_and_edge_cases() {
    // Empty mesh
    let empty_cow = CowMesh::from_mesh(&Mesh::default());
    assert_eq!(empty_cow.vertex_count(), 0);
    assert_eq!(empty_cow.page_count(), 0);
    assert_eq!(empty_cow.to_mesh().positions.len(), 0);

    // Exact page boundary (256 verts) and +1 (257 verts)
    for n in [PAGE_VERTS, PAGE_VERTS + 1] {
        let mut m = Mesh::default();
        for i in 0..n {
            m.positions.push(Vec3::new(i as f32 * 0.1, 0.0, 0.0));
        }
        let mut cow = CowMesh::from_mesh(&m);
        assert_eq!(cow.vertex_count(), n);
        assert_eq!(cow.page_count(), n.div_ceil(PAGE_VERTS));
        assert_eq!(cow.to_mesh().positions, m.positions);
        let touched = cow.apply_sculpt_brush(Vec3::new((n - 1) as f32 * 0.1, 0.0, 0.0), 0.05, Vec3::Y);
        assert_eq!(touched, 1);
        let dirty = cow.take_dirty_pages();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].page_index, cow.page_count() - 1);
    }

    // Multi-stroke isolation, inward+outward strokes, out-of-bounds brush, undo/redo
    let base = primitives::grid(80, 80, 10.0);
    let mut cow = CowMesh::from_mesh(&base);
    let mut undo = CowMeshUndoStack::new();
    undo.snapshot(&cow);

    // Out-of-bounds brush touches nothing & dirties nothing
    assert_eq!(cow.apply_sculpt_brush(Vec3::new(50.0, 50.0, 50.0), 1.0, Vec3::Z), 0);
    assert!(cow.take_dirty_pages().is_empty());
    // Non-positive radius touches nothing
    assert_eq!(cow.apply_sculpt_brush(Vec3::ZERO, 0.0, Vec3::Z), 0);
    assert_eq!(cow.apply_sculpt_brush(Vec3::ZERO, -1.0, Vec3::Z), 0);

    // Stroke 1: outward push
    let t1 = cow.apply_sculpt_brush(Vec3::new(-3.0, -3.0, 0.0), 0.6, Vec3::new(0.0, 0.0, 0.8));
    assert!(t1 > 0);
    let s1_pos = cow.to_mesh().positions;
    let s1_nrm: Vec<Vec3> = (0..cow.vertex_count()).map(|i| cow.normal(i)).collect();
    undo.snapshot(&cow);

    // Stroke 2: inward push on SAME region (tests page bounds stay accurate after shrinking!)
    let t2 = cow.apply_sculpt_brush(Vec3::new(-3.0, -3.0, 0.8), 0.6, Vec3::new(0.0, 0.0, -0.5));
    assert!(t2 > 0);
    let s2_pos = cow.to_mesh().positions;
    undo.snapshot(&cow);

    // Stroke 3: far corner
    let t3 = cow.apply_sculpt_brush(Vec3::new(4.0, 4.0, 0.0), 0.5, Vec3::new(0.0, 0.0, 0.4));
    assert!(t3 > 0);
    let s3_pos = cow.to_mesh().positions;
    undo.snapshot(&cow);

    // Verify full undo/redo chain
    assert!(undo.undo(&mut cow));
    assert_eq!(cow.to_mesh().positions, s2_pos);
    assert!(undo.undo(&mut cow));
    assert_eq!(cow.to_mesh().positions, s1_pos);
    let restored_nrm: Vec<Vec3> = (0..cow.vertex_count()).map(|i| cow.normal(i)).collect();
    assert_eq!(restored_nrm, s1_nrm);
    assert!(undo.undo(&mut cow));
    assert_eq!(cow.to_mesh().positions, base.positions);
    assert!(!undo.undo(&mut cow));

    assert!(undo.redo(&mut cow));
    assert_eq!(cow.to_mesh().positions, s1_pos);
    assert!(undo.redo(&mut cow));
    assert_eq!(cow.to_mesh().positions, s2_pos);
    assert!(undo.redo(&mut cow));
    assert_eq!(cow.to_mesh().positions, s3_pos);
    assert!(!undo.redo(&mut cow));
}

fn summarize_us(samples_us: &mut [f64]) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[((n * 99) / 100).min(n - 1)];
    (min, p50, p99)
}

#[test]
fn perf_cwbvh8_and_cowmesh_benchmark() {
    // Build a realistic ~25,600-triangle multi-object benchmark scene:
    // icosphere(5) = 20,480 tris + torus(64, 32) = 4,096 tris + grid(24, 24) = 1,152 tris = 25,728 tris
    let mut bench_tris = Vec::with_capacity(26_000);
    bench_tris.extend(mesh_to_gpu_tris(
        &primitives::ico_sphere(5, 1.4),
        Vec3::new(-1.6, 0.2, 0.0),
        1.0,
    ));
    bench_tris.extend(mesh_to_gpu_tris(
        &primitives::torus(64, 32, 1.2, 0.4),
        Vec3::new(1.7, 0.0, 0.3),
        1.0,
    ));
    bench_tris.extend(mesh_to_gpu_tris(
        &primitives::grid(24, 24, 8.0),
        Vec3::new(0.0, -2.0, 0.0),
        1.0,
    ));
    let tri_count = bench_tris.len();

    // 1. CWBVH8 Build benchmark (15 runs after 2 warmups)
    for _ in 0..2 {
        let (b, s) = Cwbvh::build(black_box(bench_tris.clone()));
        black_box((b.nodes.len(), s.cwbvh_node_count));
    }
    let mut build_samples = Vec::with_capacity(15);
    let mut cwbvh_opt = None;
    let mut stats_opt = None;
    for _ in 0..15 {
        let input = bench_tris.clone();
        let t0 = Instant::now();
        let (bvh, stats) = Cwbvh::build(black_box(input));
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box(bvh.nodes.len());
        build_samples.push(dt);
        cwbvh_opt = Some(bvh);
        stats_opt = Some(stats);
    }
    let cwbvh = cwbvh_opt.unwrap();
    let stats = stats_opt.unwrap();
    let (b_min, b_p50, b_p99) = summarize_us(&mut build_samples);

    // Prepare ray batches
    // (a) 65,536 coherent primary camera rays (256x256)
    let mut coherent_rays = Vec::with_capacity(256 * 256);
    let cam_origin = Vec3::new(0.0, 0.4, 6.2);
    for py in 0..256 {
        for px in 0..256 {
            let u = (px as f32 + 0.5) / 256.0 * 2.0 - 1.0;
            let v = (py as f32 + 0.5) / 256.0 * 2.0 - 1.0;
            let dir = Vec3::new(u * 0.85, v * 0.85, -1.0).normalize();
            coherent_rays.push((cam_origin, dir));
        }
    }

    // (b) 65,536 incoherent omnidirectional rays
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let mut incoherent_rays = Vec::with_capacity(65_536);
    for _ in 0..65_536 {
        let o = Vec3::new(
            rng.range(-4.5, 4.5),
            rng.range(-3.0, 3.0),
            rng.range(-4.5, 4.5),
        );
        let d = rng.unit_vec();
        incoherent_rays.push((o, d));
    }

    // (c) 32,768 axis-aligned orthographic rays (0, 0, -1)
    let mut ortho_rays = Vec::with_capacity(32_768);
    for py in 0..128 {
        for px in 0..256 {
            let x = (px as f32 / 255.0) * 7.0 - 3.5;
            let y = (py as f32 / 127.0) * 5.0 - 2.5;
            ortho_rays.push((Vec3::new(x, y, 6.0), -Vec3::Z));
        }
    }

    // 2. Coherent primary rays benchmark
    let mut coh_hits = 0usize;
    let mut coh_samples = Vec::with_capacity(11);
    for iter in 0..13 {
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut acc_t = 0.0f32;
        for &(o, d) in &coherent_rays {
            if let Some((t, idx, _, _)) = cwbvh.intersect(black_box(o), black_box(d), 100.0) {
                hits += 1;
                acc_t += t + (idx as f32) * 1e-6;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box((hits, acc_t));
        if iter >= 2 {
            coh_samples.push(dt);
            coh_hits = hits;
        }
    }
    let (c_min, c_p50, c_p99) = summarize_us(&mut coh_samples);

    // 3. Incoherent random rays benchmark
    let mut inc_hits = 0usize;
    let mut inc_samples = Vec::with_capacity(11);
    for iter in 0..13 {
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut acc_t = 0.0f32;
        for &(o, d) in &incoherent_rays {
            if let Some((t, idx, _, _)) = cwbvh.intersect(black_box(o), black_box(d), 100.0) {
                hits += 1;
                acc_t += t + (idx as f32) * 1e-6;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box((hits, acc_t));
        if iter >= 2 {
            inc_samples.push(dt);
            inc_hits = hits;
        }
    }
    let (i_min, i_p50, i_p99) = summarize_us(&mut inc_samples);

    // 4. Axis-aligned orthographic rays benchmark
    let mut ort_hits = 0usize;
    let mut ort_samples = Vec::with_capacity(11);
    for iter in 0..13 {
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut acc_t = 0.0f32;
        for &(o, d) in &ortho_rays {
            if let Some((t, idx, _, _)) = cwbvh.intersect(black_box(o), black_box(d), 100.0) {
                hits += 1;
                acc_t += t + (idx as f32) * 1e-6;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box((hits, acc_t));
        if iter >= 2 {
            ort_samples.push(dt);
            ort_hits = hits;
        }
    }
    let (o_min, o_p50, o_p99) = summarize_us(&mut ort_samples);

    // 4b. Occlusion / shadow rays benchmark (65,536 incoherent rays)
    let mut occ_hits = 0usize;
    let mut occ_samples = Vec::with_capacity(11);
    for iter in 0..13 {
        let t0 = Instant::now();
        let mut hits = 0usize;
        for &(o, d) in &incoherent_rays {
            if cwbvh.occluded(black_box(o), black_box(d), 100.0) {
                hits += 1;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box(hits);
        if iter >= 2 {
            occ_samples.push(dt);
            occ_hits = hits;
        }
    }
    let (s_min, s_p50, s_p99) = summarize_us(&mut occ_samples);

    // 5. CowMesh sculpt benchmark: 200x200 grid (40,401 verts, 158 pages), 200 brush dabs + undo/redo
    let sculpt_base = primitives::grid(200, 200, 20.0);
    let mut cow_samples = Vec::with_capacity(11);
    let mut cow_touched_total = 0usize;
    for iter in 0..13 {
        let mut cow = CowMesh::from_mesh(&sculpt_base);
        let mut undo = CowMeshUndoStack::new();
        undo.snapshot(&cow);
        let t0 = Instant::now();
        let mut touched = 0usize;
        for step in 0..200 {
            let t = (step as f32) / 200.0;
            let cx = -8.0 + t * 16.0;
            let cy = (t * 12.0).sin() * 6.0;
            touched += cow.apply_sculpt_brush(
                black_box(Vec3::new(cx, cy, 0.0)),
                0.45,
                Vec3::new(0.0, 0.0, 0.08),
            );
            let dirty = cow.take_dirty_pages();
            black_box(dirty.len());
            if step % 10 == 9 {
                undo.snapshot(&cow);
            }
        }
        for _ in 0..10 {
            black_box(undo.undo(&mut cow));
            black_box(cow.take_dirty_pages().len());
        }
        for _ in 0..10 {
            black_box(undo.redo(&mut cow));
            black_box(cow.take_dirty_pages().len());
        }
        let exported = cow.to_mesh();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        black_box((touched, exported.positions.len()));
        if iter >= 2 {
            cow_samples.push(dt);
            cow_touched_total = touched;
        }
    }
    let (m_min, m_p50, m_p99) = summarize_us(&mut cow_samples);

    eprintln!("=== CWBVH8 & CowMesh Matched-Load Benchmark ({tri_count} tris) ===");
    eprintln!(
        "  CWBVH8 stats: bvh2_nodes={} cwbvh_nodes={} ratio={:.2}x avg_children={:.2} max_depth={}",
        stats.bvh2_node_count,
        stats.cwbvh_node_count,
        stats.compression_ratio_vs_bvh2,
        stats.avg_children_per_node,
        stats.max_depth
    );
    eprintln!(
        "  build ({tri_count} tris):            min={b_min:.1}us  p50={b_p50:.1}us  p99={b_p99:.1}us  ({:.2} Mtris/s)",
        (tri_count as f64) / b_p50
    );
    eprintln!(
        "  coherent (65536 rays, {coh_hits} hits):  min={c_min:.1}us  p50={c_p50:.1}us  p99={c_p99:.1}us  ({:.2} Mrays/s)",
        65_536.0 / c_p50
    );
    eprintln!(
        "  incoherent (65536 rays, {inc_hits} hits): min={i_min:.1}us  p50={i_p50:.1}us  p99={i_p99:.1}us  ({:.2} Mrays/s)",
        65_536.0 / i_p50
    );
    eprintln!(
        "  ortho-0dir (32768 rays, {ort_hits} hits): min={o_min:.1}us  p50={o_p50:.1}us  p99={o_p99:.1}us  ({:.2} Mrays/s)",
        32_768.0 / o_p50
    );
    eprintln!(
        "  occluded (65536 rays, {occ_hits} hits):   min={s_min:.1}us  p50={s_p50:.1}us  p99={s_p99:.1}us  ({:.2} Mrays/s)",
        65_536.0 / s_p50
    );
    eprintln!(
        "  cowmesh (40401v, 200 dabs, {cow_touched_total} touched): min={m_min:.1}us  p50={m_p50:.1}us  p99={m_p99:.1}us"
    );
}
