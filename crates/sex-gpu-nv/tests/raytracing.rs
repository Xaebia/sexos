// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for GA104 Hardware Ray Tracing (`VK_KHR_ray_tracing_pipeline`,
//! 2nd-Gen RT Core SAH BVH Builder, BLAS/TLAS, Shader Binding Table, software
//! ray-BVH reference verification, `AMPERE_COMPUTE_B` `0xC7C0` dispatch via
//! `UserdRing`, and clean 8 GiB GDDR6 `free_owner` teardown).

use core::mem::{align_of, size_of};

use sex_gpu_nv::layout::FbLayout;
use sex_gpu_nv::raytracing::{
    method_inc, method_non_inc, methods as rt_methods, trace_ray, trace_ray_blas,
    AccelerationStructureKind, BvhBuildConfig, BvhBuilder, BvhNode, Mat3x4, Ray, RtError,
    SbtBuildSpec, SbtLayout, SbtRegion, TlasBuilder, TlasInstance, TraceRaysDispatch, Triangle,
    Vec3, AMPERE_COMPUTE_B, AS_HEADER_BYTES, AS_VRAM_ALIGN, BVH_NODE_BYTES,
    INSTANCE_FLAG_TRIANGLE_FLIP_FACING, MAX_RAY_RECURSION_DEPTH, RAY_FLAG_CULL_BACK_FACING,
    RAY_FLAG_TERMINATE_ON_FIRST_HIT, RT_COMPUTE_SUBCH, RT_LAUNCH_PARAMS_DWORDS,
    SHADER_GROUP_BASE_ALIGNMENT, SHADER_GROUP_HANDLE_ALIGNMENT, SHADER_GROUP_HANDLE_SIZE,
};
use sex_gpu_nv::userd_ring::{DoorbellTransport, GpEntry, UserdRing};
use sex_gpu_nv::vram_alloc::{VramAllocator, PAGE_4K, RTX_3070_VRAM_BYTES};

struct SimDoorbell {
    gp_get: u32,
    gp_put: u32,
    last_token: u32,
    ring_count: u64,
}

impl SimDoorbell {
    fn new() -> Self {
        Self {
            gp_get: 0,
            gp_put: 0,
            last_token: 0,
            ring_count: 0,
        }
    }
}

impl DoorbellTransport for SimDoorbell {
    fn read_gp_get(&self) -> u32 {
        self.gp_get
    }
    fn write_gp_put(&mut self, put: u32) {
        self.gp_put = put;
    }
    fn ring_doorbell(&mut self, token: u32) {
        self.last_token = token;
        self.ring_count += 1;
    }
}

/// Build a 12-triangle axis-aligned unit cube `[-0.5, +0.5]^3` with outward CCW winding.
fn unit_cube_triangles(geometry_index: u32) -> Vec<Triangle> {
    let v = [
        [-0.5f32, -0.5, -0.5], // 0
        [0.5, -0.5, -0.5],     // 1
        [0.5, 0.5, -0.5],      // 2
        [-0.5, 0.5, -0.5],     // 3
        [-0.5, -0.5, 0.5],     // 4
        [0.5, -0.5, 0.5],      // 5
        [0.5, 0.5, 0.5],       // 6
        [-0.5, 0.5, 0.5],      // 7
    ];
    let faces: [(usize, usize, usize); 12] = [
        // +Z front
        (4, 5, 6),
        (4, 6, 7),
        // -Z back
        (1, 0, 3),
        (1, 3, 2),
        // +X right
        (5, 1, 2),
        (5, 2, 6),
        // -X left
        (0, 4, 7),
        (0, 7, 3),
        // +Y top
        (7, 6, 2),
        (7, 2, 3),
        // -Y bottom
        (0, 1, 5),
        (0, 5, 4),
    ];
    faces
        .iter()
        .enumerate()
        .map(|(prim, &(a, b, c))| {
            Triangle::with_indices(v[a], v[b], v[c], geometry_index, prim as u32)
        })
        .collect()
}

/// Build a subdivided planar grid of `nx * ny * 2` triangles at `z = z_plane`.
fn subdivided_grid_triangles(
    nx: usize,
    ny: usize,
    z_plane: f32,
    geometry_index: u32,
    prim_base: u32,
) -> Vec<Triangle> {
    let mut tris = Vec::with_capacity(nx * ny * 2);
    let mut prim = prim_base;
    for iy in 0..ny {
        let y0 = -4.0 + (iy as f32) * (8.0 / ny as f32);
        let y1 = -4.0 + ((iy + 1) as f32) * (8.0 / ny as f32);
        for ix in 0..nx {
            let x0 = -4.0 + (ix as f32) * (8.0 / nx as f32);
            let x1 = -4.0 + ((ix + 1) as f32) * (8.0 / nx as f32);
            tris.push(Triangle::with_indices(
                [x0, y0, z_plane],
                [x1, y0, z_plane],
                [x1, y1, z_plane],
                geometry_index,
                prim,
            ));
            prim += 1;
            tris.push(Triangle::with_indices(
                [x0, y0, z_plane],
                [x1, y1, z_plane],
                [x0, y1, z_plane],
                geometry_index,
                prim,
            ));
            prim += 1;
        }
    }
    tris
}

/// Independent brute-force Möller–Trumbore oracle for verifying BVH accuracy.
fn brute_force_blas(triangles: &[Triangle], ray: &Ray) -> Option<(f32, u32, bool)> {
    let mut best: Option<(f32, u32, bool)> = None;
    let mut closest_t = ray.t_max;
    let cull_back = (ray.flags & RAY_FLAG_CULL_BACK_FACING) != 0;

    for tri in triangles {
        if let Some((t, _u, _v, front_face)) =
            tri.intersect_ray(ray.origin, ray.direction, ray.t_min, closest_t)
        {
            if cull_back && !front_face {
                continue;
            }
            closest_t = t;
            best = Some((t, tri.primitive_index, front_face));
        }
    }
    best
}

#[test]
fn sah_blas_64b_nodes_and_ray_accuracy_match_brute_force_oracle() {
    assert_eq!(size_of::<BvhNode>(), BVH_NODE_BYTES);
    assert_eq!(align_of::<BvhNode>(), BVH_NODE_BYTES);

    let layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let mut vram = VramAllocator::from_fb_layout(&layout, 64 << 20).unwrap();

    // 12 cube triangles + 128 subdivided grid triangles = 140 triangles total.
    let mut mesh = unit_cube_triangles(0);
    mesh.extend(subdivided_grid_triangles(8, 8, -2.0, 1, 100));
    assert_eq!(mesh.len(), 140);

    let blas = BvhBuilder::build_blas(&mesh, BvhBuildConfig::default(), &mut vram, 7).unwrap();
    assert_eq!(blas.accel.kind, AccelerationStructureKind::BottomLevel);
    assert_eq!(blas.device_address() % AS_VRAM_ALIGN, 0);
    assert_eq!(
        blas.accel.node_buffer_gpu_va,
        blas.device_address() + AS_HEADER_BYTES
    );
    assert_eq!(blas.accel.primitive_count, 140);
    assert!(blas.accel.leaf_count >= 20);
    assert!(blas.accel.max_depth <= 12, "SAH BVH should stay balanced");

    // Verify every internal node has valid 64-byte-aligned child GPU VAs and every leaf points into payload.
    for node in &blas.nodes {
        if node.is_leaf() {
            assert!(node.left_child_gpu_va >= blas.accel.payload_gpu_va);
            assert_eq!(node.right_child_gpu_va, 0);
        } else {
            assert_eq!(
                (node.left_child_gpu_va - blas.accel.node_buffer_gpu_va) % (BVH_NODE_BYTES as u64),
                0
            );
            assert_eq!(
                (node.right_child_gpu_va - blas.accel.node_buffer_gpu_va) % (BVH_NODE_BYTES as u64),
                0
            );
        }
    }

    // Cast a 13x13 grid of rays (169 rays: hits on cube, hits on backplane, and misses outside).
    let mut hit_count = 0usize;
    let mut miss_count = 0usize;
    let mut total_tested = 0u64;

    for iy in -6..=6 {
        for ix in -6..=6 {
            let x = (ix as f32) * 0.85 + 0.03;
            let y = (iy as f32) * 0.85 + 0.07;
            let ray = Ray::new(Vec3::new(x, y, 5.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 100.0);

            let bvh_hit = trace_ray_blas(&blas, &ray);
            let oracle = brute_force_blas(&mesh, &ray);

            match (bvh_hit, oracle) {
                (Some(h), Some((ot, oprim, ofront))) => {
                    hit_count += 1;
                    total_tested += h.triangles_tested as u64;
                    assert!(
                        (h.t - ot).abs() < 1e-5,
                        "ray ({x},{y}) t mismatch: bvh={} oracle={}",
                        h.t,
                        ot
                    );
                    assert_eq!(h.primitive_index, oprim);
                    assert_eq!(h.front_face, ofront);
                    assert!(h.barycentrics[0] >= 0.0 && h.barycentrics[1] >= 0.0);
                    assert!(h.barycentrics[0] + h.barycentrics[1] <= 1.0001);
                }
                (None, None) => {
                    miss_count += 1;
                }
                (b, o) => panic!("ray ({x},{y}) mismatch: bvh={b:?} oracle={o:?}"),
            }
        }
    }

    assert!(hit_count > 60, "expected substantial hits, got {hit_count}");
    assert!(miss_count > 40, "expected substantial misses, got {miss_count}");
    // SAH BVH must prune dramatically compared to testing all 140 triangles per hit ray.
    let avg_tested = (total_tested as f32) / (hit_count as f32);
    assert!(
        avg_tested < 35.0,
        "SAH BVH should prune most triangles (avg tested = {avg_tested:.1} / 140)"
    );

    // Shadow ray with TERMINATE_ON_FIRST_HIT against cube center must return a valid hit.
    let shadow_ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 100.0)
        .with_mask_and_flags(0xFF, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
    let shadow_hit = trace_ray_blas(&blas, &shadow_ray).expect("shadow ray must hit");
    assert!(shadow_hit.t > 0.0 && shadow_hit.t < 10.0);

    // Back-face culling from inside the cube towards +Z hits nothing when front face is culled?
    // Actually from inside the cube shooting +Z hits the +Z face from behind (back-face), so CULL_BACK_FACING skips it!
    let inside_ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 0.001, 10.0)
        .with_mask_and_flags(0xFF, RAY_FLAG_CULL_BACK_FACING);
    assert!(trace_ray_blas(&blas, &inside_ray).is_none());

    blas.free(&mut vram).unwrap();
    assert_eq!(vram.stats().allocated_bytes, 0);
}

#[test]
fn multi_instance_tlas_transforms_cull_masks_and_sbt_offsets() {
    let layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let mut vram = VramAllocator::from_fb_layout(&layout, 64 << 20).unwrap();

    let cube_blas = BvhBuilder::build_blas_default(&unit_cube_triangles(0), &mut vram, 20).unwrap();
    let plate_blas = BvhBuilder::build_blas_default(
        &subdivided_grid_triangles(4, 4, 0.0, 2, 0),
        &mut vram,
        20,
    )
    .unwrap();
    let blases = [cube_blas, plate_blas];

    // 4 instances in world space:
    //  0: cube at (0, 0, 0), mask 0x01, custom_index 101, sbt_offset 1
    //  1: scaled cube (2x2x2) at (0, 0, -5), mask 0x02, custom_index 202, sbt_offset 2
    //  2: cube at (6, 0, 0), mask 0xFF, custom_index 303, sbt_offset 3, flipped facing
    //  3: large plate at (0, 0, -12), mask 0xFF, custom_index 404, sbt_offset 4
    let instances = [
        TlasInstance {
            transform: Mat3x4::translation(0.0, 0.0, 0.0),
            instance_custom_index: 101,
            mask: 0x01,
            sbt_record_offset: 1,
            flags: 0,
            blas_index: 0,
        },
        TlasInstance {
            transform: Mat3x4::scale_translate(2.0, 2.0, 2.0, 0.0, 0.0, -5.0),
            instance_custom_index: 202,
            mask: 0x02,
            sbt_record_offset: 2,
            flags: 0,
            blas_index: 0,
        },
        TlasInstance {
            transform: Mat3x4::translation(6.0, 0.0, 0.0),
            instance_custom_index: 303,
            mask: 0xFF,
            sbt_record_offset: 3,
            flags: INSTANCE_FLAG_TRIANGLE_FLIP_FACING,
            blas_index: 0,
        },
        TlasInstance {
            transform: Mat3x4::translation(0.0, 0.0, -12.0),
            instance_custom_index: 404,
            mask: 0xFF,
            sbt_record_offset: 4,
            flags: 0,
            blas_index: 1,
        },
    ];

    let tlas = TlasBuilder::build_tlas_default(&instances, &blases, &mut vram, 20).unwrap();
    assert_eq!(tlas.accel.kind, AccelerationStructureKind::TopLevel);
    assert_eq!(tlas.device_address() % AS_VRAM_ALIGN, 0);
    assert_eq!(tlas.accel.primitive_count, 4);

    // 1. Ray down -Z from (0, 0, 5) with mask 0xFF hits nearest cube (instance 0, front face at z = +0.5 => t = 4.5).
    let r_center = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 100.0);
    let h0 = trace_ray(&tlas, &blases, &r_center).expect("must hit instance 0");
    assert_eq!(h0.instance_custom_index, 101);
    assert_eq!(h0.sbt_record_offset, 1);
    assert!((h0.t - 4.5).abs() < 1e-4, "expected t=4.5, got {}", h0.t);
    assert!((h0.position.z - 0.5).abs() < 1e-4);
    assert!(h0.front_face);

    // 2. Same ray with cull_mask = 0x02 skips instance 0 (mask 0x01) and hits 2x-scaled cube at z=-5 (front face at z=-4 => t=9.0).
    let r_mask2 = r_center.with_mask_and_flags(0x02, 0);
    let h1 = trace_ray(&tlas, &blases, &r_mask2).expect("must hit instance 1");
    assert_eq!(h1.instance_custom_index, 202);
    assert_eq!(h1.sbt_record_offset, 2);
    assert!((h1.t - 9.0).abs() < 1e-4, "expected t=9.0, got {}", h1.t);
    assert!((h1.position.z - (-4.0)).abs() < 1e-4);

    // 3. Same ray with cull_mask = 0x04 skips instances 0 & 1 and hits backplate at z=-12 (t=17.0).
    let r_mask4 = r_center.with_mask_and_flags(0x04, 0);
    let h3 = trace_ray(&tlas, &blases, &r_mask4).expect("must hit instance 3");
    assert_eq!(h3.instance_custom_index, 404);
    assert_eq!(h3.sbt_record_offset, 4);
    assert_eq!(h3.geometry_index, 2);
    assert!((h3.t - 17.0).abs() < 1e-4);

    // 4. Ray hitting instance 2 at (6, 0, 0) observes INSTANCE_FLAG_TRIANGLE_FLIP_FACING (front_face == false).
    let r_right = Ray::new(Vec3::new(6.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 100.0);
    let h2 = trace_ray(&tlas, &blases, &r_right).expect("must hit instance 2");
    assert_eq!(h2.instance_custom_index, 303);
    assert_eq!(h2.sbt_record_offset, 3);
    assert!(!h2.front_face);

    // 5. Ray aimed into empty space cleanly misses.
    let r_miss = Ray::new(Vec3::new(20.0, 20.0, 5.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 100.0);
    assert!(trace_ray(&tlas, &blases, &r_miss).is_none());

    // 6. Singular transform and invalid BLAS index are rejected.
    let bad_singular = [TlasInstance::new(
        Mat3x4::from_rows([[0.0; 4], [0.0; 4], [0.0; 4]]),
        0,
    )];
    assert_eq!(
        TlasBuilder::build_tlas_default(&bad_singular, &blases, &mut vram, 20).unwrap_err(),
        RtError::SingularTransform { instance_index: 0 }
    );
    let bad_blas = [TlasInstance::new(Mat3x4::IDENTITY, 99)];
    assert_eq!(
        TlasBuilder::build_tlas_default(&bad_blas, &blases, &mut vram, 20).unwrap_err(),
        RtError::InvalidInstanceBlas {
            instance_index: 0,
            blas_index: 99,
        }
    );

    // Clean bulk teardown via free_owner.
    let summary = vram.free_owner(20);
    assert_eq!(summary.freed_blocks, 3); // 2 BLAS + 1 TLAS
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.free_extent_count(), 1);
}

#[test]
fn sbt_alignment_and_trace_rays_dispatch_via_ampere_compute_b_userd_ring() {
    let layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let mut vram = VramAllocator::from_fb_layout(&layout, 64 << 20).unwrap();
    let owner_pd = 33u32;

    // Build BLAS + TLAS in GDDR6.
    let blas = BvhBuilder::build_blas_default(&unit_cube_triangles(0), &mut vram, owner_pd).unwrap();
    let blases = [blas];
    let tlas = TlasBuilder::build_tlas_default(
        &[TlasInstance::new(Mat3x4::IDENTITY, 0)],
        &blases,
        &mut vram,
        owner_pd,
    )
    .unwrap();

    // Allocate GDDR6 SBT with custom per-record inline shader data.
    let sbt = SbtLayout::allocate_in_vram(
        SbtBuildSpec {
            raygen_data_bytes: 16,  // 32 + 16 = 48 -> aligned to 64
            miss_count: 2,
            miss_data_bytes: 8,     // 32 + 8 = 40 -> aligned to 64
            hit_count: 4,
            hit_data_bytes: 40,     // 32 + 40 = 72 -> aligned to 96
            callable_count: 2,
            callable_data_bytes: 0, // 32 -> aligned to 32
        },
        &mut vram,
        owner_pd,
    )
    .unwrap();

    // Verify GA104 alignment invariants on every SBT region.
    for region in [sbt.raygen, sbt.miss, sbt.hit, sbt.callable] {
        assert_eq!(region.device_address % (SHADER_GROUP_BASE_ALIGNMENT as u64), 0);
        assert!(region.stride >= SHADER_GROUP_HANDLE_SIZE as u64);
        assert_eq!(region.stride % (SHADER_GROUP_HANDLE_ALIGNMENT as u64), 0);
        assert_eq!(region.size % region.stride, 0);
    }
    assert_eq!(sbt.raygen.stride, 64);
    assert_eq!(sbt.raygen.size, 64);
    assert_eq!(sbt.miss.stride, 64);
    assert_eq!(sbt.miss.record_count(), 2);
    assert_eq!(sbt.hit.stride, 96);
    assert_eq!(sbt.hit.record_count(), 4);
    assert_eq!(sbt.callable.stride, 32);
    assert_eq!(sbt.callable.record_count(), 2);

    // Allocate QMD, root constant param buffer, pushbuffer, and fence in GDDR6.
    let qmd_alloc = vram.alloc(PAGE_4K, PAGE_4K, owner_pd).unwrap();
    let param_alloc = vram.alloc(PAGE_4K, PAGE_4K, owner_pd).unwrap();
    let pushbuf_alloc = vram.alloc(PAGE_4K, PAGE_4K, owner_pd).unwrap();
    let fence_alloc = vram.alloc(PAGE_4K, PAGE_4K, owner_pd).unwrap();

    // Construct a 1920x1080x1 vkCmdTraceRaysKHR dispatch (recursion depth 8 <= 31).
    let dispatch = TraceRaysDispatch::new(
        tlas.device_address(),
        sbt,
        qmd_alloc.addr,
        param_alloc.addr,
        1920,
        1080,
        1,
        8,
    )
    .unwrap()
    .with_fence(fence_alloc.addr, 0xC7C0_0001)
    .unwrap();

    let mut ring = UserdRing::new(16, 0x0001_0021, owner_pd, 3).unwrap();
    let mut ring_buf = vec![GpEntry::default(); 16];
    let mut doorbell = SimDoorbell::new();
    let mut pushbuf = Vec::new();

    let sub = dispatch
        .submit_to_ring(
            pushbuf_alloc.addr,
            true,
            true,
            &mut pushbuf,
            &mut ring,
            &mut ring_buf,
            &mut doorbell,
        )
        .unwrap();

    assert_eq!(sub.total_rays, 1920 * 1080);
    assert_eq!(sub.pushbuf_dwords as usize, pushbuf.len());
    assert_eq!(sub.gp_entry.gpu_va(), pushbuf_alloc.addr);
    assert_eq!(sub.gp_entry.length_dwords(), sub.pushbuf_dwords);
    assert!(sub.gp_entry.sync());
    assert_eq!(doorbell.gp_put, 1);
    assert_eq!(doorbell.ring_count, 1);
    assert_eq!(doorbell.last_token, 0x0001_0021);

    // Verify exact AMPERE_COMPUTE_B (0xC7C0) method stream encoding.
    assert_eq!(pushbuf[0], method_inc(RT_COMPUTE_SUBCH, rt_methods::SET_OBJECT, 1));
    assert_eq!(pushbuf[1], AMPERE_COMPUTE_B);
    assert_eq!(pushbuf[2], method_inc(RT_COMPUTE_SUBCH, rt_methods::LINE_LENGTH_IN, 4));
    assert_eq!(pushbuf[3], (RT_LAUNCH_PARAMS_DWORDS * 4) as u32);
    assert_eq!(
        pushbuf[9],
        method_non_inc(
            RT_COMPUTE_SUBCH,
            rt_methods::LOAD_INLINE_DATA,
            RT_LAUNCH_PARAMS_DWORDS as u32
        )
    );
    // Inline params start at index 10: verify TLAS VA, raygen VA, and launch dimensions.
    let inline_tlas_va = (pushbuf[10] as u64) | ((pushbuf[11] as u64) << 32);
    assert_eq!(inline_tlas_va, tlas.device_address());
    let inline_raygen_va = (pushbuf[12] as u64) | ((pushbuf[13] as u64) << 32);
    assert_eq!(inline_raygen_va, sbt.raygen.device_address);
    assert_eq!(pushbuf[10 + 18], 1920);
    assert_eq!(pushbuf[10 + 19], 1080);
    assert_eq!(pushbuf[10 + 20], 1);
    assert_eq!(pushbuf[10 + 21], 8);

    // Verify SEND_PCAS_A uses 256-byte shifted QMD address.
    let pcas_hdr = method_inc(RT_COMPUTE_SUBCH, rt_methods::SEND_PCAS_A, 1);
    let pcas_pos = pushbuf
        .iter()
        .position(|&w| w == pcas_hdr)
        .expect("SEND_PCAS_A present");
    assert_eq!(pushbuf[pcas_pos + 1], (qmd_alloc.addr >> 8) as u32);

    // Verify rejection of invalid dispatch parameters.
    assert_eq!(
        TraceRaysDispatch::new(
            tlas.device_address(),
            sbt,
            qmd_alloc.addr,
            param_alloc.addr,
            1920,
            1080,
            1,
            MAX_RAY_RECURSION_DEPTH + 1,
        ),
        Err(RtError::RecursionDepthExceeded {
            requested: 32,
            max: 31,
        })
    );
    assert_eq!(
        TraceRaysDispatch::new(
            tlas.device_address(),
            sbt,
            qmd_alloc.addr,
            param_alloc.addr,
            0,
            1080,
            1,
            4,
        ),
        Err(RtError::InvalidDispatchDimensions {
            width: 0,
            height: 1080,
            depth: 1,
        })
    );
    assert!(matches!(
        SbtLayout::from_regions(
            SbtRegion::new(0x1020, 32, 32),
            SbtRegion::EMPTY,
            SbtRegion::EMPTY,
            SbtRegion::EMPTY,
        ),
        Err(RtError::InvalidSbtRegion { region: "raygen", .. })
    ));

    // Reclaim all 7 allocations owned by PD 33 in a single call.
    let reclaimed = vram.free_owner(owner_pd);
    assert_eq!(reclaimed.freed_blocks, 7);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.free_extent_count(), 1);
}

#[test]
fn multi_pd_8gib_gddr6_isolation_and_clean_vram_reclamation() {
    let layout = FbLayout::compute(RTX_3070_VRAM_BYTES, None, 64 << 10, 32 << 20).unwrap();
    let mut vram = VramAllocator::from_fb_layout(&layout, 64 << 20).unwrap();
    let initial_total = vram.stats().total_bytes;

    // PD 41 and PD 42 each allocate a BLAS, TLAS, and SBT in the shared 8 GiB GDDR6 heap.
    let blas_a = BvhBuilder::build_blas_default(&unit_cube_triangles(0), &mut vram, 41).unwrap();
    let blas_b = BvhBuilder::build_blas_default(
        &subdivided_grid_triangles(6, 6, 0.0, 0, 0),
        &mut vram,
        42,
    )
    .unwrap();
    let blases_a = [blas_a];
    let blases_b = [blas_b];

    let tlas_a = TlasBuilder::build_tlas_default(
        &[TlasInstance::new(Mat3x4::IDENTITY, 0)],
        &blases_a,
        &mut vram,
        41,
    )
    .unwrap();
    let tlas_b = TlasBuilder::build_tlas_default(
        &[TlasInstance::new(Mat3x4::translation(0.0, 0.0, -3.0), 0)],
        &blases_b,
        &mut vram,
        42,
    )
    .unwrap();
    let _sbt_a = SbtLayout::allocate_in_vram(SbtBuildSpec::default(), &mut vram, 41).unwrap();
    let _sbt_b = SbtLayout::allocate_in_vram(SbtBuildSpec::default(), &mut vram, 42).unwrap();

    assert_eq!(vram.owner_allocation_count(41), 3);
    assert_eq!(vram.owner_allocation_count(42), 3);

    // PD 41 crashes -> free_owner(41) reclaims 100% of PD 41 while PD 42 stays intact and traceable.
    let r41 = vram.free_owner(41);
    assert_eq!(r41.freed_blocks, 3);
    assert_eq!(vram.owner_allocated_bytes(41), 0);
    assert_eq!(vram.owner_allocation_count(42), 3);

    // PD 42's TLAS is still resident and geometrically valid.
    assert!(vram.lookup(tlas_b.device_address()).is_some());
    assert!(vram.lookup(tlas_a.device_address()).is_none());
    let hit_b = trace_ray(
        &tlas_b,
        &blases_b,
        &Ray::new(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -1.0), 0.001, 50.0),
    )
    .expect("PD 42 scene must still hit");
    assert!((hit_b.t - 5.0).abs() < 1e-4);

    // PD 42 exits cleanly -> 100% of 8 GiB heap coalesced back to 1 contiguous extent.
    let r42 = vram.free_owner(42);
    assert_eq!(r42.freed_blocks, 3);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.stats().free_bytes, initial_total);
    assert_eq!(vram.free_extent_count(), 1);
}
