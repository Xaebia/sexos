// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests, edge-case coverage, and matched-load `--release` benchmarks for
//! `sex_3d::gpu::wavefront` (SAH BVH builder, TLAS/BLAS traversal, and CPU wavefront loops).

use sex_3d::gpu::wavefront::{GpuTlasBlasCache, TlasHit, WavefrontConfig, WavefrontRenderer};
use sex_3d::math::{Mat4, Quat, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::primitives::{cube, ico_sphere, plane, uv_sphere};
use sex_3d::scene::{Light, LightKind, Material, Object, ObjectData, Scene};
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG & Reference Brute-Force Oracle (BVH-independent)
// ---------------------------------------------------------------------------

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        let state = self.0.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let shift = (state >> 28).wrapping_add(4);
        let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
        self.0 = (word >> 22) ^ word;
        self.0
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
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

struct OracleTri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    mat_id: u32,
}

struct OracleInst {
    world_to_local: Mat4,
    object_id: u32,
    default_mat: u32,
    mat_slots: Vec<u32>,
    tris: Vec<OracleTri>,
}

struct BruteForceOracle {
    instances: Vec<OracleInst>,
}

impl BruteForceOracle {
    fn from_scene(scene: &Scene) -> Self {
        let mat_count = scene.materials.len();
        let default_mat_idx = if mat_count > 0 {
            (mat_count - 1) as u32
        } else {
            0
        };
        let mut instances = Vec::new();
        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible {
                continue;
            }
            let ObjectData::Mesh(mid) = obj.data else {
                continue;
            };
            if mid >= scene.meshes.len() {
                continue;
            }
            let mesh = &scene.meshes[mid];
            let vnorms = mesh.vertex_normals();
            let mut tris = Vec::new();
            for face in &mesh.faces {
                if face.verts.len() < 3 {
                    continue;
                }
                let i0 = face.verts[0] as usize;
                if i0 >= mesh.positions.len() {
                    continue;
                }
                for k in 1..face.verts.len() - 1 {
                    let i1 = face.verts[k] as usize;
                    let i2 = face.verts[k + 1] as usize;
                    if i1 >= mesh.positions.len() || i2 >= mesh.positions.len() {
                        continue;
                    }
                    let p0 = mesh.positions[i0];
                    let p1 = mesh.positions[i1];
                    let p2 = mesh.positions[i2];
                    let e1 = p1 - p0;
                    let e2 = p2 - p0;
                    let gn = e1.cross(e2);
                    if gn.dot(gn) < 1e-16 {
                        continue;
                    }
                    let gn = gn.normalize();
                    let (n0, n1, n2) = if face.smooth {
                        (
                            vnorms.get(i0).copied().unwrap_or(gn).normalize(),
                            vnorms.get(i1).copied().unwrap_or(gn).normalize(),
                            vnorms.get(i2).copied().unwrap_or(gn).normalize(),
                        )
                    } else {
                        (gn, gn, gn)
                    };
                    tris.push(OracleTri {
                        v0: p0,
                        e1,
                        e2,
                        n0,
                        n1,
                        n2,
                        mat_id: face.material as u32,
                    });
                }
            }
            if tris.is_empty() {
                continue;
            }
            let world = scene.world_matrix(obj_idx);
            let inv_world = world.inverse();
            let mat_slots: Vec<u32> = obj
                .materials
                .iter()
                .map(|&m| {
                    if m < mat_count {
                        m as u32
                    } else {
                        default_mat_idx
                    }
                })
                .collect();
            let default_mat = mat_slots.first().copied().unwrap_or(default_mat_idx);
            instances.push(OracleInst {
                world_to_local: inv_world,
                object_id: obj_idx as u32,
                default_mat,
                mat_slots,
                tris,
            });
        }
        Self { instances }
    }

    fn intersect(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<TlasHit> {
        const EPS: f32 = 1e-4;
        let mut best_t = tmax;
        let mut best: Option<(usize, usize, f32, f32)> = None;

        for (ii, inst) in self.instances.iter().enumerate() {
            let ro = inst.world_to_local.transform_point(origin);
            let rd = inst.world_to_local.transform_vector(dir);
            for (ti, tri) in inst.tris.iter().enumerate() {
                let h = rd.cross(tri.e2);
                let a = tri.e1.dot(h);
                if a.abs() < 1e-9 {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - tri.v0;
                let u = f * s.dot(h);
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(tri.e1);
                let v = f * rd.dot(q);
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = f * tri.e2.dot(q);
                if t > EPS && t < best_t {
                    best_t = t;
                    best = Some((ii, ti, u, v));
                }
            }
        }

        let (ii, ti, u, v) = best?;
        let inst = &self.instances[ii];
        let tri = &inst.tris[ti];
        let w = 1.0 - u - v;
        let local_n = (tri.n0 * w + tri.n1 * u + tri.n2 * v).normalize();
        let local_gn = tri.e1.cross(tri.e2).normalize();
        let normal_mat = inst.world_to_local.transpose();
        let mut world_n = normal_mat.transform_vector(local_n).normalize();
        let mut world_gn = normal_mat.transform_vector(local_gn).normalize();
        if world_n.length_squared() < 1e-12 {
            world_n = world_gn;
        }
        if world_gn.length_squared() < 1e-12 {
            world_gn = Vec3::Z;
        }
        if world_n.dot(world_gn) < 0.0 {
            world_n = -world_n;
        }
        let material_id = inst
            .mat_slots
            .get(tri.mat_id as usize)
            .copied()
            .unwrap_or(inst.default_mat);

        Some(TlasHit {
            t: best_t,
            pos: origin + dir * best_t,
            normal: world_n,
            geom_normal: world_gn,
            u,
            v,
            material_id,
            object_id: inst.object_id,
            instance_idx: ii as u32,
            tri_idx: ti as u32,
        })
    }

    fn occluded(&self, origin: Vec3, dir: Vec3, tmax: f32) -> bool {
        self.intersect(origin, dir, tmax).is_some()
    }
}

fn build_rich_test_scene() -> Scene {
    let mut scene = Scene::startup();
    let mat_red = scene.add_material(Material {
        name: "RedMetal".into(),
        base_color: [0.9, 0.2, 0.15, 1.0],
        metallic: 0.85,
        roughness: 0.25,
        ..Default::default()
    });
    let mat_glass = scene.add_material(Material {
        name: "Glass".into(),
        base_color: [0.95, 0.98, 1.0, 1.0],
        metallic: 0.0,
        roughness: 0.05,
        transmission: 0.95,
        ior: 1.5,
        ..Default::default()
    });
    let mat_emissive = scene.add_material(Material {
        name: "Glow".into(),
        base_color: [0.2, 0.2, 0.2, 1.0],
        emission: Vec3::new(1.0, 0.8, 0.4),
        emission_strength: 3.0,
        ..Default::default()
    });
    let mat_floor = scene.add_material(Material {
        name: "Floor".into(),
        base_color: [0.65, 0.68, 0.72, 1.0],
        metallic: 0.0,
        roughness: 0.8,
        ..Default::default()
    });

    // Multi-material floor plane
    let floor = scene.add_mesh_object("Floor", plane(16.0));
    scene.objects[floor].transform.location = Vec3::new(0.0, 0.0, -1.5);
    scene.objects[floor].materials.push(mat_floor);

    // Shared mesh instanced with non-uniform scale, rotation, and negative mirror scale
    let sphere_mid = scene.add_mesh("SharedSphere", ico_sphere(2, 0.85));
    let configs = [
        (
            "SphereA",
            Vec3::new(-2.4, 1.2, 0.3),
            Quat::from_euler_xyz(0.3, -0.5, 0.8),
            Vec3::new(1.2, 0.8, 1.5),
            mat_red,
        ),
        (
            "SphereB",
            Vec3::new(2.5, -0.8, 0.6),
            Quat::from_euler_xyz(-0.7, 0.4, 0.2),
            Vec3::new(1.0, 1.0, 1.0),
            mat_glass,
        ),
        (
            "SphereC",
            Vec3::new(0.2, 2.8, 1.4),
            Quat::from_euler_xyz(0.1, 0.9, -0.4),
            Vec3::new(-0.9, 1.1, 0.7),
            mat_emissive,
        ),
    ];
    for (name, loc, rot, scale, mat) in configs {
        let oi = scene.add_object(Object::new(name, ObjectData::Mesh(sphere_mid)));
        scene.objects[oi].transform.location = loc;
        scene.objects[oi].transform.rotation = rot;
        scene.objects[oi].transform.scale = scale;
        scene.objects[oi].materials.push(mat);
    }

    // Multi-material cube (different face material slots)
    let mut multi_cube = cube(1.4);
    for (i, f) in multi_cube.faces.iter_mut().enumerate() {
        f.material = (i % 3) as u16;
    }
    let mc_obj = scene.add_mesh_object("MultiMatCube", multi_cube);
    scene.objects[mc_obj].transform.location = Vec3::new(-1.8, -2.0, 0.2);
    scene.objects[mc_obj].transform.rotation = Quat::from_euler_xyz(0.25, 0.35, 0.45);
    scene.objects[mc_obj].materials = vec![mat_red, mat_floor, mat_emissive];

    // Add a Sun light alongside the startup Point light
    let sun = scene.add_object(Object::new(
        "Sun",
        ObjectData::Light(Light {
            kind: LightKind::Sun,
            color: Vec3::new(1.0, 0.95, 0.85),
            power: 2.5,
            ..Default::default()
        }),
    ));
    scene.objects[sun].transform.rotation = Quat::from_euler_xyz(0.6, 0.3, 0.2);

    scene
}

fn assert_hit_parity(got: Option<TlasHit>, expected: Option<TlasHit>, label: &str) {
    match (got, expected) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert!(
                (a.t - b.t).abs() < 2e-4,
                "{label}: t mismatch got={} expected={}",
                a.t,
                b.t
            );
            assert_eq!(
                a.object_id, b.object_id,
                "{label}: object_id mismatch got={} expected={} (t={} vs {})",
                a.object_id, b.object_id, a.t, b.t
            );
            assert_eq!(
                a.material_id, b.material_id,
                "{label}: material_id mismatch got={} expected={}",
                a.material_id, b.material_id
            );
            assert!(
                (a.u - b.u).abs() < 2e-3 && (a.v - b.v).abs() < 2e-3,
                "{label}: bary mismatch got=({}, {}) expected=({}, {})",
                a.u,
                a.v,
                b.u,
                b.v
            );
            assert!(
                a.pos.approx_eq(b.pos, 2e-3),
                "{label}: pos mismatch got={:?} expected={:?}",
                a.pos,
                b.pos
            );
            assert!(
                a.normal.dot(b.normal) > 0.999,
                "{label}: normal mismatch got={:?} expected={:?}",
                a.normal,
                b.normal
            );
            assert!(
                a.geom_normal.dot(b.geom_normal) > 0.999,
                "{label}: geom_normal mismatch got={:?} expected={:?}",
                a.geom_normal,
                b.geom_normal
            );
        }
        (a, b) => panic!("{label}: hit presence mismatch got={a:?} expected={b:?}"),
    }
}

// ---------------------------------------------------------------------------
// Strict Parity & Edge-Case Tests
// ---------------------------------------------------------------------------

#[test]
fn parity_intersect_and_occluded_match_brute_force_oracle() {
    let scene = build_rich_test_scene();
    let oracle = BruteForceOracle::from_scene(&scene);
    let mut cache = GpuTlasBlasCache::new();
    let stats = cache.sync_scene(&scene);
    assert!(stats.instance_count >= 5);

    let mut rng = Rng::new(0xDEADBEEF);
    let mut hits = 0usize;
    let mut misses = 0usize;

    for i in 0..2500 {
        let origin = if i % 3 == 0 {
            Vec3::new(rng.range(-6.0, 6.0), rng.range(-6.0, 6.0), rng.range(-3.0, 5.0))
        } else {
            Vec3::new(7.0, -6.5, 4.5)
        };
        let target = Vec3::new(
            rng.range(-3.5, 3.5),
            rng.range(-3.5, 3.5),
            rng.range(-2.0, 2.5),
        );
        let dir = if i % 5 == 0 {
            rng.unit_vec()
        } else {
            (target - origin).normalize()
        };
        let tmax = if i % 4 == 0 { rng.range(1.5, 12.0) } else { 100.0 };

        let expected = oracle.intersect(origin, dir, tmax);
        let got = cache.intersect_world(origin, dir, tmax);
        assert_hit_parity(got, expected, &format!("ray#{i}"));

        let occ_expected = oracle.occluded(origin, dir, tmax);
        let occ_got = cache.occluded_world(origin, dir, tmax);
        assert_eq!(occ_got, occ_expected, "ray#{i} occlusion mismatch");

        if let Some(h) = expected {
            hits += 1;
            // Tight tmax boundaries just before and just after hit
            if h.t > 2e-3 {
                assert!(
                    !cache.occluded_world(origin, dir, h.t - 1e-3),
                    "ray#{i} occluded before hit t={}",
                    h.t
                );
            }
            assert!(
                cache.occluded_world(origin, dir, h.t + 1e-3),
                "ray#{i} not occluded after hit t={}",
                h.t
            );
        } else {
            misses += 1;
        }
    }

    assert!(hits > 500, "expected substantial hits, got {hits}");
    assert!(misses > 100, "expected substantial misses, got {misses}");
}

#[test]
fn edge_cases_empty_degenerate_axis_aligned_flat_aabb_and_deep_tree() {
    // 1. Empty scene
    let empty_scene = Scene::new();
    let mut cache = GpuTlasBlasCache::new();
    let st = cache.sync_scene(&empty_scene);
    assert_eq!(st.instance_count, 0);
    assert!(cache.intersect_world(Vec3::ZERO, Vec3::X, 100.0).is_none());
    assert!(!cache.occluded_world(Vec3::ZERO, Vec3::X, 100.0));

    // 2. Empty mesh + degenerate triangles (collinear, repeated verts, < 3 verts)
    let mut degen_scene = Scene::new();
    let _empty_obj = degen_scene.add_mesh_object("Empty", Mesh::new());

    let mut degen_mesh = Mesh::new();
    degen_mesh.add_vertex(Vec3::new(0.0, 0.0, 0.0));
    degen_mesh.add_vertex(Vec3::new(1.0, 0.0, 0.0));
    degen_mesh.add_vertex(Vec3::new(2.0, 0.0, 0.0)); // collinear!
    degen_mesh.faces.push(Face {
        verts: vec![0, 1, 2],
        ..Default::default()
    });
    degen_mesh.faces.push(Face {
        verts: vec![0, 0, 1], // zero-area duplicate vertex
        ..Default::default()
    });
    degen_mesh.faces.push(Face {
        verts: vec![0, 1], // < 3 verts
        ..Default::default()
    });
    let _degen_obj = degen_scene.add_mesh_object("Degen", degen_mesh);
    let st_d = cache.sync_scene(&degen_scene);
    assert_eq!(st_d.instance_count, 0);
    assert!(cache.intersect_world(Vec3::new(0.5, -1.0, 0.0), Vec3::Y, 10.0).is_none());

    // 3. Zero-thickness flat AABB (XY plane at z=0.3) + axis-aligned zero-component rays
    let mut flat_scene = Scene::new();
    let p = flat_scene.add_mesh_object("FlatPlane", plane(4.0));
    flat_scene.objects[p].transform.location = Vec3::new(0.0, 0.0, 0.3);
    cache.sync_scene(&flat_scene);

    // Axis-aligned rays with exact +0.0 and -0.0 components
    for &dz in &[-1.0f32, 1.0] {
        let origin = Vec3::new(0.3, -0.3, if dz < 0.0 { 2.3 } else { -1.7 });
        let dir = Vec3::new(0.0, -0.0, dz);
        let hit = cache
            .intersect_world(origin, dir, 10.0)
            .expect("axis-aligned ray must hit flat plane");
        assert!((hit.t - 2.0).abs() < 1e-4, "expected t=2.0 got {}", hit.t);
        assert!(cache.occluded_world(origin, dir, 2.5));
        assert!(!cache.occluded_world(origin, dir, 1.5));
    }

    // Ray exactly on slab boundary coordinate (x = -2.0, dir.x = 0.0)
    let edge_hit = cache.intersect_world(Vec3::new(-2.0, 0.0, 2.3), Vec3::new(0.0, 0.0, -1.0), 10.0);
    assert!(edge_hit.is_some(), "ray on AABB boundary with zero dir component must hit");

    // Axis-aligned ray missing the flat plane in Z (parallel at z = 0.3001)
    assert!(
        cache
            .intersect_world(Vec3::new(-5.0, 0.0, 0.3001), Vec3::new(1.0, 0.0, 0.0), 20.0)
            .is_none()
    );

    // 4a. Degenerate zero-extent centroid cluster (120 overlapping coplanar triangles at identical centroid)
    let mut cluster_mesh = Mesh::new();
    for i in 0..120 {
        let angle = (i as f32) * 0.05;
        let r = 0.5 + (i as f32) * 0.001;
        let base = cluster_mesh.positions.len() as u32;
        cluster_mesh.add_vertex(Vec3::new(r * angle.cos(), r * angle.sin(), 0.0));
        cluster_mesh.add_vertex(Vec3::new(
            r * (angle + 2.0).cos(),
            r * (angle + 2.0).sin(),
            0.0,
        ));
        cluster_mesh.add_vertex(Vec3::new(
            r * (angle + 4.0).cos(),
            r * (angle + 4.0).sin(),
            0.0,
        ));
        cluster_mesh.faces.push(Face {
            verts: vec![base, base + 1, base + 2],
            ..Default::default()
        });
    }
    let mut cluster_scene = Scene::new();
    cluster_scene.add_mesh_object("ClusterMesh", cluster_mesh);
    let cluster_oracle = BruteForceOracle::from_scene(&cluster_scene);
    cache.sync_scene(&cluster_scene);

    let mut rng = Rng::new(0x1234_5678);
    for i in 0..200 {
        let o = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-2.0, 2.0));
        let d = rng.unit_vec();
        let got = cache.intersect_world(o, d, 50.0);
        let exp = cluster_oracle.intersect(o, d, 50.0);
        match (got, exp) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                // Coplanar overlapping triangles share identical hit distance `t` and hit point `pos`.
                assert!((a.t - b.t).abs() < 2e-4, "cluster#{i}: t mismatch {} vs {}", a.t, b.t);
                assert!(a.pos.approx_eq(b.pos, 2e-3), "cluster#{i}: pos mismatch");
                assert_eq!(a.object_id, b.object_id);
            }
            (a, b) => panic!("cluster#{i}: hit presence mismatch got={a:?} exp={b:?}"),
        }
        assert_eq!(
            cache.occluded_world(o, d, 50.0),
            cluster_oracle.occluded(o, d, 50.0),
            "cluster#{i} occluded"
        );
    }

    // 4b. Deep unbalanced BVH tree: 60 exponentially spaced disjoint triangles along +X
    let mut deep_mesh = Mesh::new();
    for i in 0..60 {
        let x = 2.0_f32.powi((i as i32) - 20).min(1e5);
        let base = deep_mesh.positions.len() as u32;
        deep_mesh.add_vertex(Vec3::new(x, -0.5, -0.5));
        deep_mesh.add_vertex(Vec3::new(x, 0.5, -0.5));
        deep_mesh.add_vertex(Vec3::new(x, 0.0, 0.5));
        deep_mesh.faces.push(Face {
            verts: vec![base, base + 1, base + 2],
            ..Default::default()
        });
    }
    let mut deep_scene = Scene::new();
    deep_scene.add_mesh_object("DeepMesh", deep_mesh);
    let deep_oracle = BruteForceOracle::from_scene(&deep_scene);
    cache.sync_scene(&deep_scene);

    for i in 0..300 {
        let o = Vec3::new(rng.range(-3.0, 50.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
        let d = rng.unit_vec();
        assert_hit_parity(
            cache.intersect_world(o, d, 200.0),
            deep_oracle.intersect(o, d, 200.0),
            &format!("deep#{i}"),
        );
        assert_eq!(
            cache.occluded_world(o, d, 200.0),
            deep_oracle.occluded(o, d, 200.0),
            "deep#{i} occluded"
        );
    }

    // 5. NaN / non-positive tmax and manual cache construction (without sync_scene)
    assert!(cache.intersect_world(Vec3::ZERO, Vec3::X, 0.0).is_none());
    assert!(cache.intersect_world(Vec3::ZERO, Vec3::X, -1.0).is_none());
    assert!(cache.intersect_world(Vec3::ZERO, Vec3::X, f32::NAN).is_none());
    assert!(!cache.occluded_world(Vec3::ZERO, Vec3::X, 0.0));
    assert!(!cache.occluded_world(Vec3::ZERO, Vec3::X, f32::NAN));
    assert!(cache
        .intersect_world(Vec3::ZERO, Vec3::new(f32::NAN, 1.0, 0.0), 100.0)
        .is_none());

    // Manually populated cache (bypassing `sync_scene`) must fall back cleanly to `blas_tris`.
    let mut manual = GpuTlasBlasCache::new();
    manual.blas_nodes = cache.blas_nodes.clone();
    manual.blas_tris = cache.blas_tris.clone();
    manual.tlas_nodes = cache.tlas_nodes.clone();
    manual.tlas_instances = cache.tlas_instances.clone();
    let test_o = Vec3::new(-2.0, 0.0, 0.0);
    let test_d = Vec3::X;
    assert_hit_parity(
        manual.intersect_world(test_o, test_d, 200.0),
        cache.intersect_world(test_o, test_d, 200.0),
        "manual_cache",
    );
    assert_eq!(
        manual.occluded_world(test_o, test_d, 200.0),
        cache.occluded_world(test_o, test_d, 200.0)
    );
}

#[test]
fn wavefront_render_parity_sorted_vs_unsorted_and_multi_material() {
    let scene = build_rich_test_scene();
    let cfg_sorted = WavefrontConfig {
        sort_by_material: true,
        seed: 42,
        ..Default::default()
    };
    let cfg_unsorted = WavefrontConfig {
        sort_by_material: false,
        seed: 42,
        ..Default::default()
    };

    let mut r_sorted = WavefrontRenderer::with_config(cfg_sorted);
    let mut r_unsorted = WavefrontRenderer::with_config(cfg_unsorted);

    let (img_s, st_s) = r_sorted.render(&scene, 48, 36, 2, 4);
    let (img_u, st_u) = r_unsorted.render(&scene, 48, 36, 2, 4);

    assert_eq!(img_s.pixels.len(), img_u.pixels.len());
    assert_eq!(st_s.active_rays_per_bounce, st_u.active_rays_per_bounce);
    assert_eq!(st_s.hits_per_bounce, st_u.hits_per_bounce);
    assert_eq!(st_s.shadow_rays_per_bounce, st_u.shadow_rays_per_bounce);
    assert!(
        st_s.material_coherence_ratio >= st_u.material_coherence_ratio,
        "sorted coherence {} < unsorted {}",
        st_s.material_coherence_ratio,
        st_u.material_coherence_ratio
    );

    let mut max_diff = 0.0f32;
    let mut sum_rgb = [0.0f64; 3];
    for (p_s, p_u) in img_s.pixels.iter().zip(img_u.pixels.iter()) {
        for c in 0..4 {
            assert!(p_s[c].is_finite());
            max_diff = max_diff.max((p_s[c] - p_u[c]).abs());
        }
        sum_rgb[0] += p_s[0] as f64;
        sum_rgb[1] += p_s[1] as f64;
        sum_rgb[2] += p_s[2] as f64;
    }
    assert!(
        max_diff < 1e-5,
        "sorted and unsorted renders must match per-pixel, max_diff={max_diff}"
    );
    let mean_lum =
        (0.2126 * sum_rgb[0] + 0.7152 * sum_rgb[1] + 0.0722 * sum_rgb[2]) / img_s.pixels.len() as f64;
    assert!(mean_lum > 0.05 && mean_lum < 10.0, "unexpected mean_lum={mean_lum}");
}

// ---------------------------------------------------------------------------
// Matched-Load `--release` Benchmarks (min / p50 / p99 with black_box)
// ---------------------------------------------------------------------------

fn report_bench(name: &str, mut samples_us: Vec<f64>, ops_desc: &str) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let min = samples_us[0];
    let p50 = samples_us[n / 2];
    let p99 = samples_us[(n * 99) / 100];
    println!(
        "[BENCH] {name:<28} min={min:9.2}us  p50={p50:9.2}us  p99={p99:9.2}us  ({ops_desc})"
    );
}

fn build_bench_scene() -> Scene {
    let mut scene = Scene::startup();
    let mat_a = scene.add_material(Material {
        name: "MatA".into(),
        base_color: [0.85, 0.35, 0.2, 1.0],
        metallic: 0.7,
        roughness: 0.3,
        ..Default::default()
    });
    let mat_b = scene.add_material(Material {
        name: "MatB".into(),
        base_color: [0.2, 0.65, 0.85, 1.0],
        metallic: 0.1,
        roughness: 0.6,
        ..Default::default()
    });
    let mat_c = scene.add_material(Material {
        name: "MatC".into(),
        base_color: [0.95, 0.95, 0.95, 1.0],
        transmission: 0.85,
        roughness: 0.08,
        ior: 1.5,
        ..Default::default()
    });
    let mats = [0usize, mat_a, mat_b, mat_c];

    let floor = scene.add_mesh_object("BenchFloor", plane(40.0));
    scene.objects[floor].transform.location = Vec3::new(0.0, 0.0, -1.5);
    scene.objects[floor].materials.push(mat_b);

    // 16 instances of a 5,120-tri icosphere (81,920 instanced tris)
    let ico_mid = scene.add_mesh("BenchIco4", ico_sphere(4, 0.85));
    for gx in 0..4 {
        for gy in 0..4 {
            let oi = scene.add_object(Object::new(
                &format!("Ico_{gx}_{gy}"),
                ObjectData::Mesh(ico_mid),
            ));
            scene.objects[oi].transform.location =
                Vec3::new((gx as f32 - 1.5) * 2.4, (gy as f32 - 1.5) * 2.4, 0.0);
            scene.objects[oi].transform.rotation =
                Quat::from_euler_xyz(gx as f32 * 0.4, gy as f32 * 0.3, 0.2);
            scene.objects[oi].materials.push(mats[(gx + gy) % mats.len()]);
        }
    }
    scene
}

#[test]
fn perf_wavefront_bvh_suite() {
    // 1. BLAS SAH BVH Build (~32.5k tris across 2 dense meshes)
    {
        let mut scene = Scene::new();
        scene.add_mesh_object("DenseIco5", ico_sphere(5, 2.0)); // 20,480 tris
        scene.add_mesh_object("DenseUv", uv_sphere(96, 64, 1.5)); // ~12,096 tris

        // Warmup
        let mut warm = GpuTlasBlasCache::new();
        let ws = warm.sync_scene(&scene);
        black_box(ws);

        let mut times = Vec::with_capacity(11);
        let mut tri_count = 0usize;
        for _ in 0..11 {
            let mut cache = GpuTlasBlasCache::new();
            let t0 = Instant::now();
            let st = cache.sync_scene(black_box(&scene));
            times.push(t0.elapsed().as_secs_f64() * 1e6);
            tri_count = st.total_blas_tris;
            black_box(cache.blas_nodes.len());
        }
        report_bench("bvh_build_blas_32k", times, &format!("{tri_count} tris"));
    }

    // 2. TLAS Refit/Rebuild (256 instances, BLAS cached)
    {
        let mut scene = Scene::new();
        let mid = scene.add_mesh("UnitCube", cube(0.8));
        let mut inst_ids = Vec::with_capacity(256);
        for x in 0..16 {
            for y in 0..16 {
                let oi = scene.add_object(Object::new(
                    &format!("Inst_{x}_{y}"),
                    ObjectData::Mesh(mid),
                ));
                scene.objects[oi].transform.location =
                    Vec3::new((x as f32 - 7.5) * 1.5, (y as f32 - 7.5) * 1.5, 0.0);
                inst_ids.push(oi);
            }
        }
        let mut cache = GpuTlasBlasCache::new();
        cache.sync_scene(&scene);

        let mut times = Vec::with_capacity(31);
        for iter in 0..31 {
            let shift = (iter as f32) * 0.05;
            for &oi in &inst_ids {
                scene.objects[oi].transform.location.z = shift;
            }
            let t0 = Instant::now();
            let st = cache.sync_scene(black_box(&scene));
            times.push(t0.elapsed().as_secs_f64() * 1e6);
            assert_eq!(st.blas_rebuilt, 0);
            black_box(st.tlas_node_count);
        }
        report_bench("bvh_build_tlas_256inst", times, "256 instances");
    }

    // 3 & 4. World Ray Intersection & Shadow Occlusion (100k rays on 16-instance 82k-tri scene)
    {
        let scene = build_bench_scene();
        let mut cache = GpuTlasBlasCache::new();
        cache.sync_scene(&scene);

        let mut rng = Rng::new(0xCAFEBABE);
        let mut primary_rays = Vec::with_capacity(100_000);
        let mut shadow_rays = Vec::with_capacity(100_000);
        for i in 0..100_000 {
            let o = if i % 2 == 0 {
                Vec3::new(7.5, -7.0, 5.5)
            } else {
                Vec3::new(rng.range(-6.0, 6.0), rng.range(-6.0, 6.0), rng.range(0.5, 5.0))
            };
            let target = Vec3::new(
                rng.range(-4.5, 4.5),
                rng.range(-4.5, 4.5),
                rng.range(-1.5, 1.0),
            );
            let d = (target - o).normalize();
            primary_rays.push((o, d, 100.0f32));

            let so = Vec3::new(rng.range(-4.0, 4.0), rng.range(-4.0, 4.0), -1.45);
            let lpos = Vec3::new(4.08, 1.0, 5.9);
            let to_l = lpos - so;
            let dist = to_l.length();
            shadow_rays.push((so, to_l / dist, dist - 2e-3));
        }

        // Warmup
        let mut hit_acc = 0u64;
        for &(o, d, tm) in &primary_rays[..5000] {
            if let Some(h) = cache.intersect_world(o, d, tm) {
                hit_acc += h.tri_idx as u64;
            }
        }
        black_box(hit_acc);

        let mut times_hit = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            let mut sum_t = 0.0f64;
            for &(o, d, tm) in black_box(&primary_rays) {
                if let Some(h) = cache.intersect_world(o, d, tm) {
                    sum_t += h.t as f64;
                }
            }
            times_hit.push(t0.elapsed().as_secs_f64() * 1e6);
            black_box(sum_t);
        }
        report_bench("intersect_world_100k", times_hit, "100k rays, 82k tris");

        let mut times_occ = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            let mut count = 0usize;
            for &(o, d, tm) in black_box(&shadow_rays) {
                if cache.occluded_world(o, d, tm) {
                    count += 1;
                }
            }
            times_occ.push(t0.elapsed().as_secs_f64() * 1e6);
            black_box(count);
        }
        report_bench("occluded_world_100k", times_occ, "100k shadow rays, 82k tris");
    }

    // 5. Full 6-stage WavefrontRenderer::render (128x96, 4 spp, 4 bounces, multi-material)
    {
        let scene = build_bench_scene();
        let mut renderer = WavefrontRenderer::new();
        // Warmup & prime BLAS cache
        let (warm_img, _) = renderer.render(&scene, 64, 48, 2, 4);
        black_box(warm_img.pixels[0]);

        let mut times = Vec::with_capacity(7);
        let mut checksum = 0.0f64;
        for _ in 0..7 {
            let t0 = Instant::now();
            let (img, st) = renderer.render(black_box(&scene), 128, 96, 4, 4);
            times.push(t0.elapsed().as_secs_f64() * 1e6);
            checksum = img.pixels.iter().map(|p| (p[0] + p[1] + p[2]) as f64).sum();
            black_box((st.total_primary_rays, st.total_secondary_rays, st.total_shadow_rays));
        }
        report_bench(
            "wavefront_render_128x96x4",
            times,
            &format!("4spp 4bounces sum={checksum:.4}"),
        );
    }
}
