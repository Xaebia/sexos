// SPDX-License-Identifier: GPL-3.0-only
//! Phase 1: Persistent Two-Level TLAS/BLAS Acceleration Cache & Wavefront Path Tracing Architecture.
//!
//! Decouples mesh-local Bottom-Level Acceleration Structures (BLAS) from per-frame
//! Top-Level Acceleration Structure (TLAS) instance transforms so moving/animating
//! objects reuse 100% of cached BLASes and only refit/rebuild the lightweight TLAS.
//!
//! Implements a 6-stage Wavefront Path Tracing pipeline:
//!   RayGen -> Intersect (TLAS->BLAS) -> Material Sort -> Shade -> Shadow Connect -> Accumulate
//! alongside four dedicated WGSL compute shaders (`WF_RAYGEN_WGSL`, `WF_INTERSECT_WGSL`,
//! `WF_SHADE_WGSL`, `WF_SHADOW_WGSL`) with atomic compacted work-queue counters.

use crate::gpu::pack::{GpuBvhNode, GpuCamera, GpuLight, GpuMaterial, GpuTri};
use crate::math::{Aabb, Mat4, Vec3};
use crate::mesh::Mesh;
use crate::scene::{Image, LightKind, ObjectData, Scene};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Two-Level TLAS / BLAS Persistent Acceleration Cache
// ---------------------------------------------------------------------------

/// Cached Bottom-Level Acceleration Structure for a single mesh in local space.
/// Keyed by mesh index and validated by `geometry_hash` so unchanged meshes
/// never rebuild their 32-byte SAH BVH across frames.
#[derive(Clone, Debug)]
pub struct BlasEntry {
    /// Local-space 32-byte SAH BVH nodes (0-based indices relative to this BLAS).
    pub nodes: Vec<GpuBvhNode>,
    /// Local-space triangles ordered to match `nodes` leaf ranges.
    pub tris: Vec<GpuTri>,
    /// Tight local-space bounding box.
    pub local_aabb: Aabb,
    /// FNV-1a 64-bit content hash of mesh positions, topology, smooth flags, and material slots.
    pub geometry_hash: u64,
    /// Offset of this BLAS's root node inside `GpuTlasBlasCache::blas_nodes`.
    pub node_offset: u32,
    /// Offset of this BLAS's first triangle inside `GpuTlasBlasCache::blas_tris`.
    pub tri_offset: u32,
}

/// 176-byte (16-byte aligned) GPU TLAS instance descriptor mapping a world-space
/// scene object to a cached local-space BLAS.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TlasInstance {
    pub local_to_world: [[f32; 4]; 4],
    pub world_to_local: [[f32; 4]; 4],
    pub blas_node_offset: u32,
    pub blas_tri_offset: u32,
    pub material_id: u32,
    pub object_id: u32,
    pub world_min: [f32; 3],
    pub _pad0: u32,
    pub world_max: [f32; 3],
    pub _pad1: u32,
}

/// 32-byte (16-byte aligned) GPU TLAS BVH node over `TlasInstance`s.
/// Inner nodes have `count == 0` with children at `first` and `first + 1`.
/// Leaf nodes have `count > 0` referencing `tlas_instances[first..first + count]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TlasNode {
    pub min: [f32; 3],
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// Telemetry returned by [`GpuTlasBlasCache::sync_scene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheUpdateStats {
    pub blas_rebuilt: usize,
    pub blas_reused: usize,
    pub blas_evicted: usize,
    pub instance_count: usize,
    pub total_blas_nodes: usize,
    pub total_blas_tris: usize,
    pub tlas_node_count: usize,
    pub blas_build_us: u64,
    pub tlas_refit_us: u64,
}

/// World-space ray intersection result returned by [`GpuTlasBlasCache::intersect_world`].
#[derive(Clone, Copy, Debug)]
pub struct TlasHit {
    pub t: f32,
    pub pos: Vec3,
    pub normal: Vec3,
    pub geom_normal: Vec3,
    pub u: f32,
    pub v: f32,
    pub material_id: u32,
    pub object_id: u32,
    pub instance_idx: u32,
    pub tri_idx: u32,
}

/// Compact 36-byte triangle geometry for hot CPU ray-triangle intersection (excludes normals/pads).
#[derive(Clone, Copy, Debug, Default)]
struct HotTri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
}

/// Persistent two-level TLAS/BLAS acceleration structure cache.
///
/// Holds per-mesh local-space BLAS entries across frames, flattened GPU-ready
/// BLAS buffers, and a lightweight per-frame TLAS built over active instances.
#[derive(Clone, Debug, Default)]
pub struct GpuTlasBlasCache {
    /// Persistent BLAS cache keyed by `Scene::meshes` index.
    pub blas_map: HashMap<usize, BlasEntry>,
    /// Flattened global BLAS node buffer ready for GPU upload.
    pub blas_nodes: Vec<GpuBvhNode>,
    /// Flattened global BLAS triangle buffer ready for GPU upload.
    pub blas_tris: Vec<GpuTri>,
    /// Lightweight world-space TLAS BVH nodes.
    pub tlas_nodes: Vec<TlasNode>,
    /// Active TLAS instances reordered to match `tlas_nodes` leaf ranges.
    pub tlas_instances: Vec<TlasInstance>,
    /// Compact 36-byte hot intersection triangles mirroring `blas_tris` (2.67x smaller cache footprint).
    hot_tris: Vec<HotTri>,
    /// Flat per-object material slot table indexed by `object_id` (`(start, len)` into `object_mat_slots`).
    object_mat_ranges: Vec<(u32, u32)>,
    object_mat_slots: Vec<u32>,
    /// Default material index used when a slot is unassigned.
    default_mat_idx: u32,
    /// True if `blas_nodes`/`blas_tris` changed on the last sync and require GPU re-upload.
    pub blas_dirty: bool,
}

impl GpuTlasBlasCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Synchronize the cache with `scene`.
    ///
    /// - Reuses cached BLASes whose `geometry_hash` is unchanged (`blas_reused`).
    /// - Rebuilds only meshes whose geometry changed (`blas_rebuilt`).
    /// - Evicts stale BLASes for meshes no longer referenced by any visible object.
    /// - Rebuilds/refits the world-space TLAS over active `TlasInstance`s in microseconds.
    pub fn sync_scene(&mut self, scene: &Scene) -> CacheUpdateStats {
        let blas_t0 = Instant::now();
        let mat_count = scene.materials.len();
        self.default_mat_idx = if mat_count > 0 { (mat_count - 1) as u32 } else { 0 };

        let mesh_count = scene.meshes.len();
        let mut active_meshes = vec![false; mesh_count];
        for obj in &scene.objects {
            if !obj.visible {
                continue;
            }
            if let ObjectData::Mesh(mid) = obj.data {
                if mid < mesh_count {
                    active_meshes[mid] = true;
                }
            }
        }

        let mut blas_rebuilt = 0usize;
        let mut blas_reused = 0usize;
        let mut blas_changed = false;

        // Evict unused mesh BLASes
        let prev_len = self.blas_map.len();
        self.blas_map
            .retain(|&mid, _| mid < mesh_count && active_meshes[mid]);
        let blas_evicted = prev_len.saturating_sub(self.blas_map.len());
        if blas_evicted > 0 {
            blas_changed = true;
        }

        // Build or reuse BLAS for each active mesh (already in ascending mesh-id order)
        for (mid, &is_active) in active_meshes.iter().enumerate() {
            if !is_active {
                continue;
            }
            let mesh = &scene.meshes[mid];
            let hash = hash_mesh_geometry(mesh);
            let needs_rebuild = match self.blas_map.get(&mid) {
                Some(entry) => entry.geometry_hash != hash,
                None => true,
            };
            if needs_rebuild {
                let entry = build_blas_entry(mesh, hash);
                self.blas_map.insert(mid, entry);
                blas_rebuilt += 1;
                blas_changed = true;
            } else {
                blas_reused += 1;
            }
        }

        // Re-flatten global BLAS buffers only when at least one BLAS changed
        if blas_changed {
            self.flatten_blas_buffers();
        }
        self.blas_dirty = blas_changed;
        let blas_build_us = blas_t0.elapsed().as_micros() as u64;

        // Build/refit lightweight TLAS over active instances
        let tlas_t0 = Instant::now();
        self.object_mat_ranges.clear();
        self.object_mat_ranges.resize(scene.objects.len(), (0, 0));
        self.object_mat_slots.clear();
        let mut raw_instances = Vec::with_capacity(scene.objects.len());

        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            if !obj.visible {
                continue;
            }
            let ObjectData::Mesh(mid) = obj.data else {
                continue;
            };
            let Some(blas) = self.blas_map.get(&mid) else {
                continue;
            };
            if blas.tris.is_empty() || blas.local_aabb.is_empty() {
                continue;
            }

            let world = scene.world_matrix(obj_idx);
            let inv_world = fast_inverse_mat4(&world);
            let world_aabb = transform_aabb(blas.local_aabb, &world);

            let slot_start = self.object_mat_slots.len() as u32;
            for &m in &obj.materials {
                self.object_mat_slots.push(if m < mat_count {
                    m as u32
                } else {
                    self.default_mat_idx
                });
            }
            let slot_len = self.object_mat_slots.len() as u32 - slot_start;
            self.object_mat_ranges[obj_idx] = (slot_start, slot_len);
            let primary_mat = if slot_len > 0 {
                self.object_mat_slots[slot_start as usize]
            } else {
                self.default_mat_idx
            };

            raw_instances.push(TlasInstance {
                local_to_world: world.cols,
                world_to_local: inv_world.cols,
                blas_node_offset: blas.node_offset,
                blas_tri_offset: blas.tri_offset,
                material_id: primary_mat,
                object_id: obj_idx as u32,
                world_min: world_aabb.min.to_array(),
                _pad0: 0,
                world_max: world_aabb.max.to_array(),
                _pad1: 0,
            });
        }

        let (tlas_nodes, tlas_instances) = build_tlas_bvh(raw_instances);
        self.tlas_nodes = tlas_nodes;
        self.tlas_instances = tlas_instances;
        let tlas_refit_us = tlas_t0.elapsed().as_micros() as u64;

        CacheUpdateStats {
            blas_rebuilt,
            blas_reused,
            blas_evicted,
            instance_count: self.tlas_instances.len(),
            total_blas_nodes: self.blas_nodes.len(),
            total_blas_tris: self.blas_tris.len(),
            tlas_node_count: self.tlas_nodes.len(),
            blas_build_us,
            tlas_refit_us,
        }
    }

    fn flatten_blas_buffers(&mut self) {
        self.blas_nodes.clear();
        self.blas_tris.clear();
        self.hot_tris.clear();

        let mut keys: Vec<usize> = self.blas_map.keys().copied().collect();
        keys.sort_unstable();

        let total_nodes: usize = self.blas_map.values().map(|e| e.nodes.len()).sum();
        let total_tris: usize = self.blas_map.values().map(|e| e.tris.len()).sum();
        self.blas_nodes.reserve(total_nodes.max(1));
        self.blas_tris.reserve(total_tris.max(1));
        self.hot_tris.reserve(total_tris.max(1));

        for mid in keys {
            if let Some(entry) = self.blas_map.get_mut(&mid) {
                // Keep each BLAS starting at an even node index so internal sibling pairs
                // `(2k, 2k+1)` remain 64-byte cache-line aligned across concatenated BLASes.
                if (self.blas_nodes.len() & 1) != 0 {
                    self.blas_nodes.push(GpuBvhNode::default());
                }
                entry.node_offset = self.blas_nodes.len() as u32;
                entry.tri_offset = self.blas_tris.len() as u32;
                self.blas_nodes.extend_from_slice(&entry.nodes);
                self.blas_tris.extend_from_slice(&entry.tris);
                self.hot_tris.extend(entry.tris.iter().map(|t| HotTri {
                    v0: Vec3::from_array(t.v0),
                    e1: Vec3::from_array(t.e1),
                    e2: Vec3::from_array(t.e2),
                }));
            }
        }

        // Ensure non-empty buffers for GPU storage buffer binding safety
        if self.blas_nodes.is_empty() {
            self.blas_nodes.push(GpuBvhNode::default());
        }
        if self.blas_tris.is_empty() {
            self.blas_tris.push(GpuTri::default());
            self.hot_tris.push(HotTri::default());
        }
    }

    /// Resolve a face's local material slot for an instance into a scene material index.
    #[inline]
    fn resolve_material(&self, inst: &TlasInstance, face_slot: u32) -> u32 {
        if let Some(&(start, len)) = self.object_mat_ranges.get(inst.object_id as usize) {
            if face_slot < len {
                return self.object_mat_slots[(start + face_slot) as usize];
            }
        }
        inst.material_id
    }

    /// Closest-hit world-space ray intersection:
    /// traverses TLAS -> transforms ray into instance local space -> traverses BLAS
    /// -> transforms hit point & normals back into world space.
    pub fn intersect_world(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<TlasHit> {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() || !(tmax > 0.0) {
            return None;
        }
        let inv_d = safe_inv_dir(dir);
        let root = &self.tlas_nodes[0];
        if hit_aabb(origin, inv_d, root.min, root.max, tmax) >= tmax {
            return None;
        }
        let mut tlas_stack = [(0u32, 0.0f32); 32];
        let mut blas_stack = [(0u32, 0.0f32); 48];
        self.intersect_world_inner(origin, dir, inv_d, tmax, &mut tlas_stack, &mut blas_stack)
    }

    #[inline]
    fn intersect_world_with_stacks(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        tlas_stack: &mut [(u32, f32); 32],
        blas_stack: &mut [(u32, f32); 48],
    ) -> Option<TlasHit> {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() || !(tmax > 0.0) {
            return None;
        }
        let inv_d = safe_inv_dir(dir);
        let root = &self.tlas_nodes[0];
        if hit_aabb(origin, inv_d, root.min, root.max, tmax) >= tmax {
            return None;
        }
        self.intersect_world_inner(origin, dir, inv_d, tmax, tlas_stack, blas_stack)
    }

    fn intersect_world_inner(
        &self,
        origin: Vec3,
        dir: Vec3,
        inv_d: Vec3,
        tmax: f32,
        tlas_stack: &mut [(u32, f32); 32],
        blas_stack: &mut [(u32, f32); 48],
    ) -> Option<TlasHit> {
        let mut best_t = tmax;
        let mut best_inst_idx: u32 = 0;
        let mut best_tri_idx: u32 = 0;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut hit_any = false;

        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.tlas_nodes[cur as usize];
            if node.count > 0 {
                let first = node.first as usize;
                let count = node.count as usize;
                let check_inst_bb = count > 1;
                for (offset, inst) in self.tlas_instances[first..first + count].iter().enumerate() {
                    if check_inst_bb
                        && hit_aabb(origin, inv_d, inst.world_min, inst.world_max, best_t) >= best_t
                    {
                        continue;
                    }

                    let local_o = transform_point_affine(&inst.world_to_local, origin);
                    // Keep local_d unnormalized so ray parameter `t` matches world-space `t`.
                    let local_d = transform_vector_affine(&inst.world_to_local, dir);

                    if let Some((t, u, v, global_tri_idx)) = self.intersect_blas(
                        inst.blas_node_offset,
                        inst.blas_tri_offset,
                        local_o,
                        local_d,
                        best_t,
                        blas_stack,
                    ) {
                        best_t = t;
                        best_u = u;
                        best_v = v;
                        best_inst_idx = (first + offset) as u32;
                        best_tri_idx = global_tri_idx;
                        hit_any = true;
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let nl = &self.tlas_nodes[left as usize];
                let nr = &self.tlas_nodes[right as usize];
                let dl = hit_aabb(origin, inv_d, nl.min, nl.max, best_t);
                let dr = hit_aabb(origin, inv_d, nr.min, nr.max, best_t);

                if dl < dr {
                    if dl < best_t {
                        if dr < best_t && sp < tlas_stack.len() {
                            tlas_stack[sp] = (right, dr);
                            sp += 1;
                        }
                        cur = left;
                        continue;
                    }
                } else if dr < best_t {
                    if dl < best_t && sp < tlas_stack.len() {
                        tlas_stack[sp] = (left, dl);
                        sp += 1;
                    }
                    cur = right;
                    continue;
                }
            }

            loop {
                if sp == 0 {
                    if !hit_any {
                        return None;
                    }
                    let inst = &self.tlas_instances[best_inst_idx as usize];
                    let tri = &self.blas_tris[best_tri_idx as usize];
                    let w = 1.0 - best_u - best_v;

                    let local_n = Vec3::from_array(tri.n0) * w
                        + Vec3::from_array(tri.n1) * best_u
                        + Vec3::from_array(tri.n2) * best_v;
                    let local_gn = Vec3::from_array(tri.e1).cross(Vec3::from_array(tri.e2));

                    // Transform normals by inverse-transpose of local_to_world (= transpose of world_to_local).
                    let mut world_n = fast_normalize(transform_normal_by_w2l_transpose(
                        &inst.world_to_local,
                        local_n,
                    ));
                    let mut world_gn = fast_normalize(transform_normal_by_w2l_transpose(
                        &inst.world_to_local,
                        local_gn,
                    ));
                    if world_n.length_squared() < 1e-12 {
                        world_n = world_gn;
                    }
                    if world_gn.length_squared() < 1e-12 {
                        world_gn = Vec3::Z;
                    }
                    if world_n.dot(world_gn) < 0.0 {
                        world_n = -world_n;
                    }

                    let pos = origin + dir * best_t;
                    let material_id = self.resolve_material(inst, tri.mat_id);

                    return Some(TlasHit {
                        t: best_t,
                        pos,
                        normal: world_n,
                        geom_normal: world_gn,
                        u: best_u,
                        v: best_v,
                        material_id,
                        object_id: inst.object_id,
                        instance_idx: best_inst_idx,
                        tri_idx: best_tri_idx,
                    });
                }
                sp -= 1;
                let (next_idx, entry_t) = tlas_stack[sp];
                if entry_t < best_t {
                    cur = next_idx;
                    break;
                }
            }
        }
    }

    /// Fast any-hit world-space occlusion query for shadow rays.
    pub fn occluded_world(&self, origin: Vec3, dir: Vec3, tmax: f32) -> bool {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() || !(tmax > 0.0) {
            return false;
        }
        let inv_d = safe_inv_dir(dir);
        let root = &self.tlas_nodes[0];
        if hit_aabb(origin, inv_d, root.min, root.max, tmax) >= tmax {
            return false;
        }
        let mut tlas_stack = [0u32; 32];
        let mut blas_stack = [0u32; 48];
        self.occluded_world_inner(origin, dir, inv_d, tmax, &mut tlas_stack, &mut blas_stack)
    }

    #[inline]
    fn occluded_world_with_stacks(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        tlas_stack: &mut [u32; 32],
        blas_stack: &mut [u32; 48],
    ) -> bool {
        if self.tlas_nodes.is_empty() || self.tlas_instances.is_empty() || !(tmax > 0.0) {
            return false;
        }
        let inv_d = safe_inv_dir(dir);
        let root = &self.tlas_nodes[0];
        if hit_aabb(origin, inv_d, root.min, root.max, tmax) >= tmax {
            return false;
        }
        self.occluded_world_inner(origin, dir, inv_d, tmax, tlas_stack, blas_stack)
    }

    fn occluded_world_inner(
        &self,
        origin: Vec3,
        dir: Vec3,
        inv_d: Vec3,
        tmax: f32,
        tlas_stack: &mut [u32; 32],
        blas_stack: &mut [u32; 48],
    ) -> bool {
        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.tlas_nodes[cur as usize];
            if node.count > 0 {
                let first = node.first as usize;
                let count = node.count as usize;
                let check_inst_bb = count > 1;
                for inst in &self.tlas_instances[first..first + count] {
                    if check_inst_bb
                        && hit_aabb(origin, inv_d, inst.world_min, inst.world_max, tmax) >= tmax
                    {
                        continue;
                    }
                    let local_o = transform_point_affine(&inst.world_to_local, origin);
                    let local_d = transform_vector_affine(&inst.world_to_local, dir);
                    if self.occluded_blas(
                        inst.blas_node_offset,
                        inst.blas_tri_offset,
                        local_o,
                        local_d,
                        tmax,
                        blas_stack,
                    ) {
                        return true;
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let nl = &self.tlas_nodes[left as usize];
                let nr = &self.tlas_nodes[right as usize];
                let dl = hit_aabb(origin, inv_d, nl.min, nl.max, tmax);
                let dr = hit_aabb(origin, inv_d, nr.min, nr.max, tmax);

                if dl < dr {
                    if dl < tmax {
                        if dr < tmax && sp < tlas_stack.len() {
                            tlas_stack[sp] = right;
                            sp += 1;
                        }
                        cur = left;
                        continue;
                    }
                } else if dr < tmax {
                    if dl < tmax && sp < tlas_stack.len() {
                        tlas_stack[sp] = left;
                        sp += 1;
                    }
                    cur = right;
                    continue;
                }
            }

            if sp == 0 {
                return false;
            }
            sp -= 1;
            cur = tlas_stack[sp];
        }
    }

    fn intersect_blas(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        tmax_in: f32,
        stack: &mut [(u32, f32); 48],
    ) -> Option<(f32, f32, f32, u32)> {
        let inv_d = safe_inv_dir(rd);
        let neg_ro_inv = Vec3::new(-ro.x * inv_d.x, -ro.y * inv_d.y, -ro.z * inv_d.z);
        if neg_ro_inv.abs().max_elem() < 1e3 && inv_d.abs().max_elem() < 1e4 {
            self.intersect_blas_impl::<true>(
                node_offset,
                tri_offset,
                ro,
                rd,
                inv_d,
                neg_ro_inv,
                tmax_in,
                stack,
            )
        } else {
            self.intersect_blas_impl::<false>(
                node_offset,
                tri_offset,
                ro,
                rd,
                inv_d,
                neg_ro_inv,
                tmax_in,
                stack,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn intersect_blas_impl<const USE_FMA: bool>(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        inv_d: Vec3,
        neg_ro_inv: Vec3,
        tmax_in: f32,
        stack: &mut [(u32, f32); 48],
    ) -> Option<(f32, f32, f32, u32)> {
        let nodes = &self.blas_nodes[node_offset as usize..];
        let root = &nodes[0];
        let mut best_t = tmax_in;
        if hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, root.min, root.max, best_t) >= best_t {
            return None;
        }

        let use_hot = self.hot_tris.len() == self.blas_tris.len();
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut best_tri = 0u32;
        let mut hit = false;

        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &nodes[cur as usize];
            if node.count > 0 {
                let start = (tri_offset + node.first) as usize;
                let end = start + node.count as usize;
                if use_hot {
                    for (offset, tri) in self.hot_tris[start..end].iter().enumerate() {
                        if let Some((t, u, v)) = intersect_hot_tri(ro, rd, tri, best_t) {
                            best_t = t;
                            best_u = u;
                            best_v = v;
                            best_tri = (start + offset) as u32;
                            hit = true;
                        }
                    }
                } else {
                    for (offset, tri) in self.blas_tris[start..end].iter().enumerate() {
                        let ht = HotTri {
                            v0: Vec3::from_array(tri.v0),
                            e1: Vec3::from_array(tri.e1),
                            e2: Vec3::from_array(tri.e2),
                        };
                        if let Some((t, u, v)) = intersect_hot_tri(ro, rd, &ht, best_t) {
                            best_t = t;
                            best_u = u;
                            best_v = v;
                            best_tri = (start + offset) as u32;
                            hit = true;
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let nl = &nodes[left as usize];
                let nr = &nodes[right as usize];
                let dl = hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, nl.min, nl.max, best_t);
                let dr = hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, nr.min, nr.max, best_t);

                if dl < dr {
                    if dl < best_t {
                        if dr < best_t && sp < stack.len() {
                            stack[sp] = (right, dr);
                            sp += 1;
                        }
                        cur = left;
                        continue;
                    }
                } else if dr < best_t {
                    if dl < best_t && sp < stack.len() {
                        stack[sp] = (left, dl);
                        sp += 1;
                    }
                    cur = right;
                    continue;
                }
            }

            loop {
                if sp == 0 {
                    return if hit {
                        Some((best_t, best_u, best_v, best_tri))
                    } else {
                        None
                    };
                }
                sp -= 1;
                let (next_idx, entry_t) = stack[sp];
                if entry_t < best_t {
                    cur = next_idx;
                    break;
                }
            }
        }
    }

    fn occluded_blas(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        tmax: f32,
        stack: &mut [u32; 48],
    ) -> bool {
        let inv_d = safe_inv_dir(rd);
        let neg_ro_inv = Vec3::new(-ro.x * inv_d.x, -ro.y * inv_d.y, -ro.z * inv_d.z);
        if neg_ro_inv.abs().max_elem() < 1e3 && inv_d.abs().max_elem() < 1e4 {
            self.occluded_blas_impl::<true>(
                node_offset,
                tri_offset,
                ro,
                rd,
                inv_d,
                neg_ro_inv,
                tmax,
                stack,
            )
        } else {
            self.occluded_blas_impl::<false>(
                node_offset,
                tri_offset,
                ro,
                rd,
                inv_d,
                neg_ro_inv,
                tmax,
                stack,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn occluded_blas_impl<const USE_FMA: bool>(
        &self,
        node_offset: u32,
        tri_offset: u32,
        ro: Vec3,
        rd: Vec3,
        inv_d: Vec3,
        neg_ro_inv: Vec3,
        tmax: f32,
        stack: &mut [u32; 48],
    ) -> bool {
        let nodes = &self.blas_nodes[node_offset as usize..];
        let root = &nodes[0];
        if hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, root.min, root.max, tmax) >= tmax {
            return false;
        }

        let use_hot = self.hot_tris.len() == self.blas_tris.len();
        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &nodes[cur as usize];
            if node.count > 0 {
                let start = (tri_offset + node.first) as usize;
                let end = start + node.count as usize;
                if use_hot {
                    for tri in &self.hot_tris[start..end] {
                        if intersect_hot_tri_any(ro, rd, tri, tmax) {
                            return true;
                        }
                    }
                } else {
                    for tri in &self.blas_tris[start..end] {
                        let ht = HotTri {
                            v0: Vec3::from_array(tri.v0),
                            e1: Vec3::from_array(tri.e1),
                            e2: Vec3::from_array(tri.e2),
                        };
                        if intersect_hot_tri_any(ro, rd, &ht, tmax) {
                            return true;
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let nl = &nodes[left as usize];
                let nr = &nodes[right as usize];
                let dl = hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, nl.min, nl.max, tmax);
                let dr = hit_aabb_mode::<USE_FMA>(ro, inv_d, neg_ro_inv, nr.min, nr.max, tmax);

                if dl < dr {
                    if dl < tmax {
                        if dr < tmax && sp < stack.len() {
                            stack[sp] = right;
                            sp += 1;
                        }
                        cur = left;
                        continue;
                    }
                } else if dr < tmax {
                    if dl < tmax && sp < stack.len() {
                        stack[sp] = left;
                        sp += 1;
                    }
                    cur = right;
                    continue;
                }
            }

            if sp == 0 {
                return false;
            }
            sp -= 1;
            cur = stack[sp];
        }
    }
}

// ---------------------------------------------------------------------------
// BLAS & TLAS Construction Helpers
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit hash over mesh positions, face vertex indices, smooth flags, and material slots.
fn hash_mesh_geometry(mesh: &Mesh) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;

    let mut h = FNV_OFFSET;
    let mix_u32 = |h: &mut u64, v: u32| {
        for b in v.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };

    mix_u32(&mut h, mesh.positions.len() as u32);
    for p in &mesh.positions {
        mix_u32(&mut h, p.x.to_bits());
        mix_u32(&mut h, p.y.to_bits());
        mix_u32(&mut h, p.z.to_bits());
    }
    mix_u32(&mut h, mesh.faces.len() as u32);
    for f in &mesh.faces {
        mix_u32(&mut h, f.verts.len() as u32);
        mix_u32(&mut h, f.material as u32);
        mix_u32(&mut h, u32::from(f.smooth));
        for &vi in &f.verts {
            mix_u32(&mut h, vi);
        }
    }
    h
}

fn build_blas_entry(mesh: &Mesh, geometry_hash: u64) -> BlasEntry {
    let has_smooth = mesh.faces.iter().any(|f| f.smooth);
    let vnorms = if has_smooth {
        mesh.vertex_normals()
    } else {
        Vec::new()
    };
    let mut raw_tris = Vec::with_capacity(mesh.faces.len());
    let mut local_aabb = Aabb::EMPTY;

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
            let gn_len2 = gn.dot(gn);
            if gn_len2 < 1e-16 {
                continue;
            }
            let gn = gn * (1.0 / gn_len2.sqrt());
            let (n0, n1, n2) = if face.smooth {
                (
                    fast_normalize(vnorms.get(i0).copied().unwrap_or(gn)),
                    fast_normalize(vnorms.get(i1).copied().unwrap_or(gn)),
                    fast_normalize(vnorms.get(i2).copied().unwrap_or(gn)),
                )
            } else {
                (gn, gn, gn)
            };
            local_aabb.grow(p0);
            local_aabb.grow(p1);
            local_aabb.grow(p2);
            raw_tris.push(GpuTri {
                v0: p0.to_array(),
                mat_id: face.material as u32,
                e1: e1.to_array(),
                _pad0: 0,
                e2: e2.to_array(),
                _pad1: 0,
                n0: n0.to_array(),
                _pad2: 0,
                n1: n1.to_array(),
                _pad3: 0,
                n2: n2.to_array(),
                _pad4: 0,
            });
        }
    }

    let (nodes, tris) = build_local_sah_bvh(raw_tris);
    BlasEntry {
        nodes,
        tris,
        local_aabb,
        geometry_hash,
        node_offset: 0,
        tri_offset: 0,
    }
}

#[inline]
fn fast_normalize(v: Vec3) -> Vec3 {
    let l2 = v.length_squared();
    if l2 > 1e-40 {
        v * (1.0 / l2.sqrt())
    } else {
        Vec3::ZERO
    }
}

#[inline]
fn transform_point_affine(m: &[[f32; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0],
        m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1],
        m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2],
    )
}

#[inline]
fn transform_vector_affine(m: &[[f32; 4]; 4], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
        m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
        m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn transform_normal_by_w2l_transpose(w2l: &[[f32; 4]; 4], v: Vec3) -> Vec3 {
    Vec3::new(
        w2l[0][0] * v.x + w2l[0][1] * v.y + w2l[0][2] * v.z,
        w2l[1][0] * v.x + w2l[1][1] * v.y + w2l[1][2] * v.z,
        w2l[2][0] * v.x + w2l[2][1] * v.y + w2l[2][2] * v.z,
    )
}

/// Fast affine 4x4 matrix inverse with fallback to general `Mat4::inverse`.
#[inline]
fn fast_inverse_mat4(m: &Mat4) -> Mat4 {
    let c = &m.cols;
    if c[0][3] != 0.0 || c[1][3] != 0.0 || c[2][3] != 0.0 || c[3][3] != 1.0 {
        return m.inverse();
    }
    let m00 = c[0][0];
    let m10 = c[0][1];
    let m20 = c[0][2];
    let m01 = c[1][0];
    let m11 = c[1][1];
    let m21 = c[1][2];
    let m02 = c[2][0];
    let m12 = c[2][1];
    let m22 = c[2][2];

    let c00 = m11 * m22 - m12 * m21;
    let c01 = m12 * m20 - m10 * m22;
    let c02 = m10 * m21 - m11 * m20;
    let det = m00 * c00 + m01 * c01 + m02 * c02;
    if det.abs() < 1e-30 {
        return Mat4::IDENTITY;
    }
    let inv_det = 1.0 / det;

    let i00 = c00 * inv_det;
    let i10 = c01 * inv_det;
    let i20 = c02 * inv_det;
    let i01 = (m02 * m21 - m01 * m22) * inv_det;
    let i11 = (m00 * m22 - m02 * m20) * inv_det;
    let i21 = (m01 * m20 - m00 * m21) * inv_det;
    let i02 = (m01 * m12 - m02 * m11) * inv_det;
    let i12 = (m02 * m10 - m00 * m12) * inv_det;
    let i22 = (m00 * m11 - m01 * m10) * inv_det;

    let tx = c[3][0];
    let ty = c[3][1];
    let tz = c[3][2];
    let itx = -(i00 * tx + i01 * ty + i02 * tz);
    let ity = -(i10 * tx + i11 * ty + i12 * tz);
    let itz = -(i20 * tx + i21 * ty + i22 * tz);

    Mat4 {
        cols: [
            [i00, i10, i20, 0.0],
            [i01, i11, i21, 0.0],
            [i02, i12, i22, 0.0],
            [itx, ity, itz, 1.0],
        ],
    }
}

#[inline]
fn tri_bounds(t: &GpuTri) -> Aabb {
    let v0 = Vec3::from_array(t.v0);
    let v1 = v0 + Vec3::from_array(t.e1);
    let v2 = v0 + Vec3::from_array(t.e2);
    Aabb {
        min: v0.min(v1).min(v2),
        max: v0.max(v1).max(v2),
    }
}

/// Arvo's exact affine AABB transform (18 muls vs 8-corner full Mat4 transform).
fn transform_aabb(local: Aabb, m: &Mat4) -> Aabb {
    if local.is_empty() {
        return Aabb::EMPTY;
    }
    let c = &m.cols;
    if c[0][3] != 0.0 || c[1][3] != 0.0 || c[2][3] != 0.0 || c[3][3] != 1.0 {
        let xs = [local.min.x, local.max.x];
        let ys = [local.min.y, local.max.y];
        let zs = [local.min.z, local.max.z];
        let mut out = Aabb::EMPTY;
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    out.grow(m.transform_point(Vec3::new(x, y, z)));
                }
            }
        }
        return out;
    }
    let mut out_min = [c[3][0], c[3][1], c[3][2]];
    let mut out_max = out_min;
    let lmin = local.min.to_array();
    let lmax = local.max.to_array();
    for col in 0..3 {
        let lo = lmin[col];
        let hi = lmax[col];
        for row in 0..3 {
            let a = c[col][row] * lo;
            let b = c[col][row] * hi;
            out_min[row] += a.min(b);
            out_max[row] += a.max(b);
        }
    }
    Aabb {
        min: Vec3::from_array(out_min),
        max: Vec3::from_array(out_max),
    }
}

#[inline]
fn union_bb_in_place(dst: &mut Aabb, src: Aabb) {
    dst.min = dst.min.min(src.min);
    dst.max = dst.max.max(src.max);
}

#[inline]
fn half_surface_area(bb: Aabb) -> f32 {
    let d = bb.max - bb.min;
    d.x * (d.y + d.z) + d.y * d.z
}

#[derive(Clone, Copy)]
struct PrimInfo {
    min: Vec3,
    max: Vec3,
    idx: u32,
}

#[inline]
fn compute_prim_bounds(prims: &[PrimInfo]) -> (Aabb, Aabb) {
    let mut node_bb = Aabb::EMPTY;
    let mut cent_bb = Aabb::EMPTY;
    for p in prims {
        node_bb.min = node_bb.min.min(p.min);
        node_bb.max = node_bb.max.max(p.max);
        cent_bb.grow(p.min + p.max);
    }
    (node_bb, cent_bb)
}

#[inline]
fn partition_prims(
    prims: &mut [PrimInfo],
    axis: usize,
    split_pos2: f32,
) -> (usize, Aabb, Aabb, Aabb, Aabb) {
    let mut i = 0usize;
    let mut j = prims.len();
    let mut l_bb = Aabb::EMPTY;
    let mut l_cb = Aabb::EMPTY;
    let mut r_bb = Aabb::EMPTY;
    let mut r_cb = Aabb::EMPTY;

    match axis {
        0 => {
            while i < j {
                let p = prims[i];
                let c2 = p.min + p.max;
                if c2.x < split_pos2 {
                    l_bb.min = l_bb.min.min(p.min);
                    l_bb.max = l_bb.max.max(p.max);
                    l_cb.grow(c2);
                    i += 1;
                } else {
                    j -= 1;
                    prims.swap(i, j);
                    r_bb.min = r_bb.min.min(p.min);
                    r_bb.max = r_bb.max.max(p.max);
                    r_cb.grow(c2);
                }
            }
        }
        1 => {
            while i < j {
                let p = prims[i];
                let c2 = p.min + p.max;
                if c2.y < split_pos2 {
                    l_bb.min = l_bb.min.min(p.min);
                    l_bb.max = l_bb.max.max(p.max);
                    l_cb.grow(c2);
                    i += 1;
                } else {
                    j -= 1;
                    prims.swap(i, j);
                    r_bb.min = r_bb.min.min(p.min);
                    r_bb.max = r_bb.max.max(p.max);
                    r_cb.grow(c2);
                }
            }
        }
        _ => {
            while i < j {
                let p = prims[i];
                let c2 = p.min + p.max;
                if c2.z < split_pos2 {
                    l_bb.min = l_bb.min.min(p.min);
                    l_bb.max = l_bb.max.max(p.max);
                    l_cb.grow(c2);
                    i += 1;
                } else {
                    j -= 1;
                    prims.swap(i, j);
                    r_bb.min = r_bb.min.min(p.min);
                    r_bb.max = r_bb.max.max(p.max);
                    r_cb.grow(c2);
                }
            }
        }
    }
    (i, l_bb, l_cb, r_bb, r_cb)
}

#[derive(Clone, Copy)]
struct SahBin {
    bb: Aabb,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        bb: Aabb::EMPTY,
        count: 0,
    };
}

/// 8-bin single-pass 3-axis SAH BVH builder producing 32-byte `GpuBvhNode`s in local space.
fn build_local_sah_bvh(tris: Vec<GpuTri>) -> (Vec<GpuBvhNode>, Vec<GpuTri>) {
    if tris.is_empty() {
        return (vec![GpuBvhNode::default()], Vec::new());
    }
    let n = tris.len();
    let mut prims = Vec::with_capacity(n);
    let mut root_bb = Aabb::EMPTY;
    let mut root_cb = Aabb::EMPTY;
    for (idx, t) in tris.iter().enumerate() {
        let b = tri_bounds(t);
        root_bb.min = root_bb.min.min(b.min);
        root_bb.max = root_bb.max.max(b.max);
        root_cb.grow(b.min + b.max);
        prims.push(PrimInfo {
            min: b.min,
            max: b.max,
            idx: idx as u32,
        });
    }

    let mut nodes = Vec::with_capacity(2 * n + 2);
    nodes.push(GpuBvhNode::default());
    // Padding slot at index 1 keeps every internal sibling pair `(2k, 2k+1)` in a single 64-byte cache line.
    if n > 4 {
        nodes.push(GpuBvhNode::default());
    }

    fn recurse(
        node_idx: usize,
        start: usize,
        depth: u32,
        prims: &mut [PrimInfo],
        node_bb: Aabb,
        cent_bb: Aabb,
        nodes: &mut Vec<GpuBvhNode>,
    ) {
        let count = prims.len();
        nodes[node_idx].min = node_bb.min.to_array();
        nodes[node_idx].max = node_bb.max.to_array();

        if count <= 4 || depth >= 46 {
            nodes[node_idx].first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        const BINS: usize = 8;
        let extent = cent_bb.max - cent_bb.min;
        let active_x = extent.x >= 2e-6;
        let active_y = extent.y >= 2e-6;
        let active_z = extent.z >= 2e-6;

        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split = 0usize;

        if active_x || active_y || active_z {
            let sx = if active_x { BINS as f32 / extent.x } else { 0.0 };
            let sy = if active_y { BINS as f32 / extent.y } else { 0.0 };
            let sz = if active_z { BINS as f32 / extent.z } else { 0.0 };
            let cmin = cent_bb.min;

            let mut bins = [[SahBin::EMPTY; BINS]; 3];

            for p in prims.iter() {
                let cx = p.min.x + p.max.x;
                let cy = p.min.y + p.max.y;
                let cz = p.min.z + p.max.z;
                let bx = (((cx - cmin.x) * sx) as usize).min(BINS - 1);
                let by = (((cy - cmin.y) * sy) as usize).min(BINS - 1);
                let bz = (((cz - cmin.z) * sz) as usize).min(BINS - 1);

                let b0 = &mut bins[0][bx];
                b0.count += 1;
                b0.bb.min = b0.bb.min.min(p.min);
                b0.bb.max = b0.bb.max.max(p.max);

                let b1 = &mut bins[1][by];
                b1.count += 1;
                b1.bb.min = b1.bb.min.min(p.min);
                b1.bb.max = b1.bb.max.max(p.max);

                let b2 = &mut bins[2][bz];
                b2.count += 1;
                b2.bb.min = b2.bb.min.min(p.min);
                b2.bb.max = b2.bb.max.max(p.max);
            }

            let active = [active_x, active_y, active_z];
            for axis in 0..3 {
                if !active[axis] {
                    continue;
                }
                let mut left_area = [0.0f32; BINS - 1];
                let mut left_cnt = [0u32; BINS - 1];
                let mut cur_bb = Aabb::EMPTY;
                let mut cur_c = 0u32;
                for i in 0..BINS - 1 {
                    let bin = bins[axis][i];
                    if bin.count > 0 {
                        union_bb_in_place(&mut cur_bb, bin.bb);
                        cur_c += bin.count;
                    }
                    left_area[i] = if cur_c > 0 {
                        half_surface_area(cur_bb)
                    } else {
                        0.0
                    };
                    left_cnt[i] = cur_c;
                }

                cur_bb = Aabb::EMPTY;
                cur_c = 0;
                for i in (1..BINS).rev() {
                    let bin = bins[axis][i];
                    if bin.count > 0 {
                        union_bb_in_place(&mut cur_bb, bin.bb);
                        cur_c += bin.count;
                    }
                    let lc = left_cnt[i - 1];
                    if lc > 0 && cur_c > 0 {
                        let cost = lc as f32 * left_area[i - 1]
                            + cur_c as f32 * half_surface_area(cur_bb);
                        if cost > 0.0 && cost < best_cost {
                            best_cost = cost;
                            best_axis = axis;
                            best_split = i;
                        }
                    }
                }
            }
        }

        // SAH leaf termination for small clusters: stop splitting if leaf beats traversal + children.
        if count <= 8 && best_cost.is_finite() {
            let parent_hsa = half_surface_area(node_bb);
            if parent_hsa > 0.0 && (0.5 * parent_hsa + best_cost) >= (count as f32) * parent_hsa {
                nodes[node_idx].first = start as u32;
                nodes[node_idx].count = count as u32;
                return;
            }
        }

        let (mid, l_bb, l_cb, r_bb, r_cb) = if best_cost.is_finite() {
            let split_pos2 =
                cent_bb.min[best_axis] + (best_split as f32 / BINS as f32) * extent[best_axis];
            let (m, lb, lcb, rb, rcb) = partition_prims(prims, best_axis, split_pos2);
            if m == 0 || m == count {
                let half = count / 2;
                let (lb, lcb) = compute_prim_bounds(&prims[..half]);
                let (rb, rcb) = compute_prim_bounds(&prims[half..]);
                (half, lb, lcb, rb, rcb)
            } else {
                (m, lb, lcb, rb, rcb)
            }
        } else {
            let half = count / 2;
            let (lb, lcb) = compute_prim_bounds(&prims[..half]);
            let (rb, rcb) = compute_prim_bounds(&prims[half..]);
            (half, lb, lcb, rb, rcb)
        };

        let left_idx = nodes.len();
        nodes.push(GpuBvhNode::default());
        nodes.push(GpuBvhNode::default());
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        let (left_prims, right_prims) = prims.split_at_mut(mid);
        recurse(left_idx, start, depth + 1, left_prims, l_bb, l_cb, nodes);
        recurse(
            left_idx + 1,
            start + mid,
            depth + 1,
            right_prims,
            r_bb,
            r_cb,
            nodes,
        );
    }

    recurse(0, 0, 0, &mut prims, root_bb, root_cb, &mut nodes);
    let ordered: Vec<GpuTri> = prims.iter().map(|p| tris[p.idx as usize]).collect();
    (nodes, ordered)
}

/// Lightweight midpoint BVH builder over world-space `TlasInstance`s.
fn build_tlas_bvh(instances: Vec<TlasInstance>) -> (Vec<TlasNode>, Vec<TlasInstance>) {
    if instances.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let n = instances.len();
    if n <= 2 {
        let mut root_bb = Aabb::EMPTY;
        for inst in &instances {
            root_bb.min = root_bb.min.min(Vec3::from_array(inst.world_min));
            root_bb.max = root_bb.max.max(Vec3::from_array(inst.world_max));
        }
        return (
            vec![TlasNode {
                min: root_bb.min.to_array(),
                first: 0,
                max: root_bb.max.to_array(),
                count: n as u32,
            }],
            instances,
        );
    }

    let mut prims = Vec::with_capacity(n);
    let mut root_bb = Aabb::EMPTY;
    let mut root_cb = Aabb::EMPTY;
    for (idx, inst) in instances.iter().enumerate() {
        let bmin = Vec3::from_array(inst.world_min);
        let bmax = Vec3::from_array(inst.world_max);
        root_bb.min = root_bb.min.min(bmin);
        root_bb.max = root_bb.max.max(bmax);
        root_cb.grow(bmin + bmax);
        prims.push(PrimInfo {
            min: bmin,
            max: bmax,
            idx: idx as u32,
        });
    }

    let mut nodes = Vec::with_capacity(2 * n + 2);
    nodes.push(TlasNode::default());
    // Padding slot at index 1 keeps TLAS sibling pairs `(2k, 2k+1)` cache-line aligned.
    nodes.push(TlasNode::default());

    fn recurse(
        node_idx: usize,
        start: usize,
        depth: u32,
        prims: &mut [PrimInfo],
        node_bb: Aabb,
        cent_bb: Aabb,
        nodes: &mut Vec<TlasNode>,
    ) {
        let count = prims.len();
        nodes[node_idx].min = node_bb.min.to_array();
        nodes[node_idx].max = node_bb.max.to_array();

        if count <= 2 || depth >= 30 {
            nodes[node_idx].first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        let extent = cent_bb.max - cent_bb.min;
        let mut axis = 0usize;
        if extent.y > extent.x {
            axis = 1;
        }
        if extent.z > extent[axis] {
            axis = 2;
        }

        let (mid, l_bb, l_cb, r_bb, r_cb) = if extent[axis] > 2e-6 {
            let split_pos2 = cent_bb.min[axis] + 0.5 * extent[axis];
            let (m, lb, lcb, rb, rcb) = partition_prims(prims, axis, split_pos2);
            if m == 0 || m == count {
                let half = count / 2;
                let (lb, lcb) = compute_prim_bounds(&prims[..half]);
                let (rb, rcb) = compute_prim_bounds(&prims[half..]);
                (half, lb, lcb, rb, rcb)
            } else {
                (m, lb, lcb, rb, rcb)
            }
        } else {
            let half = count / 2;
            let (lb, lcb) = compute_prim_bounds(&prims[..half]);
            let (rb, rcb) = compute_prim_bounds(&prims[half..]);
            (half, lb, lcb, rb, rcb)
        };

        let left_idx = nodes.len();
        nodes.push(TlasNode::default());
        nodes.push(TlasNode::default());
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        let (left_prims, right_prims) = prims.split_at_mut(mid);
        recurse(left_idx, start, depth + 1, left_prims, l_bb, l_cb, nodes);
        recurse(
            left_idx + 1,
            start + mid,
            depth + 1,
            right_prims,
            r_bb,
            r_cb,
            nodes,
        );
    }

    recurse(0, 0, 0, &mut prims, root_bb, root_cb, &mut nodes);
    let ordered: Vec<TlasInstance> = prims.iter().map(|p| instances[p.idx as usize]).collect();
    (nodes, ordered)
}

#[inline]
fn safe_inv_dir(d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x.abs() > 1e-12 { 1.0 / d.x } else { 1e12_f32.copysign(d.x) },
        if d.y.abs() > 1e-12 { 1.0 / d.y } else { 1e12_f32.copysign(d.y) },
        if d.z.abs() > 1e-12 { 1.0 / d.z } else { 1e12_f32.copysign(d.z) },
    )
}

#[inline]
fn hit_aabb(ro: Vec3, inv_d: Vec3, bmin: [f32; 3], bmax: [f32; 3], tmax: f32) -> f32 {
    let tx0 = (bmin[0] - ro.x) * inv_d.x;
    let tx1 = (bmax[0] - ro.x) * inv_d.x;
    let ty0 = (bmin[1] - ro.y) * inv_d.y;
    let ty1 = (bmax[1] - ro.y) * inv_d.y;
    let tz0 = (bmin[2] - ro.z) * inv_d.z;
    let tz1 = (bmax[2] - ro.z) * inv_d.z;

    let tmin_x = tx0.min(tx1);
    let tmax_x = tx0.max(tx1);
    let tmin_y = ty0.min(ty1);
    let tmax_y = ty0.max(ty1);
    let tmin_z = tz0.min(tz1);
    let tmax_z = tz0.max(tz1);

    let tnear = tmin_x.max(tmin_y).max(tmin_z).max(0.0);
    let tfar = tmax_x.min(tmax_y).min(tmax_z).min(tmax);
    if tnear <= tfar {
        tnear
    } else {
        f32::INFINITY
    }
}

#[inline]
fn hit_aabb_mode<const USE_FMA: bool>(
    ro: Vec3,
    inv_d: Vec3,
    neg_ro_inv: Vec3,
    bmin: [f32; 3],
    bmax: [f32; 3],
    tmax: f32,
) -> f32 {
    if USE_FMA {
        let tx0 = bmin[0].mul_add(inv_d.x, neg_ro_inv.x);
        let tx1 = bmax[0].mul_add(inv_d.x, neg_ro_inv.x);
        let ty0 = bmin[1].mul_add(inv_d.y, neg_ro_inv.y);
        let ty1 = bmax[1].mul_add(inv_d.y, neg_ro_inv.y);
        let tz0 = bmin[2].mul_add(inv_d.z, neg_ro_inv.z);
        let tz1 = bmax[2].mul_add(inv_d.z, neg_ro_inv.z);

        let tmin_x = tx0.min(tx1);
        let tmax_x = tx0.max(tx1);
        let tmin_y = ty0.min(ty1);
        let tmax_y = ty0.max(ty1);
        let tmin_z = tz0.min(tz1);
        let tmax_z = tz0.max(tz1);

        let tnear = tmin_x.max(tmin_y).max(tmin_z).max(0.0);
        let tfar = tmax_x.min(tmax_y).min(tmax_z).min(tmax);
        if tnear <= tfar {
            tnear
        } else {
            f32::INFINITY
        }
    } else {
        hit_aabb(ro, inv_d, bmin, bmax, tmax)
    }
}

#[inline]
fn intersect_hot_tri(ro: Vec3, rd: Vec3, tri: &HotTri, tmax: f32) -> Option<(f32, f32, f32)> {
    const EPS: f32 = 1e-4;
    let h = rd.cross(tri.e2);
    let a = tri.e1.dot(h);
    if !(a.abs() >= 1e-9) {
        return None;
    }
    let sign = 1.0_f32.copysign(a);
    let det = a.abs();
    let s = ro - tri.v0;
    let u_det = s.dot(h) * sign;
    if !(u_det >= 0.0 && u_det <= det) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v_det = rd.dot(q) * sign;
    if !(v_det >= 0.0 && u_det + v_det <= det) {
        return None;
    }
    let t_det = tri.e2.dot(q) * sign;
    let hi = tmax * det;
    if !(t_det > EPS * det && t_det < hi) {
        return None;
    }
    let inv_det = 1.0 / det;
    let t = t_det * inv_det;
    if t > EPS && t < tmax {
        Some((t, u_det * inv_det, v_det * inv_det))
    } else {
        None
    }
}

#[inline]
fn intersect_hot_tri_any(ro: Vec3, rd: Vec3, tri: &HotTri, tmax: f32) -> bool {
    const EPS: f32 = 1e-4;
    let h = rd.cross(tri.e2);
    let a = tri.e1.dot(h);
    if !(a.abs() >= 1e-9) {
        return false;
    }
    let sign = 1.0_f32.copysign(a);
    let det = a.abs();
    let s = ro - tri.v0;
    let u_det = s.dot(h) * sign;
    if !(u_det >= 0.0 && u_det <= det) {
        return false;
    }
    let q = s.cross(tri.e1);
    let v_det = rd.dot(q) * sign;
    if !(v_det >= 0.0 && u_det + v_det <= det) {
        return false;
    }
    let t_det = tri.e2.dot(q) * sign;
    if !(t_det > EPS * det) {
        return false;
    }
    let hi = tmax * det;
    if hi.is_finite() {
        t_det < hi
    } else {
        t_det / det < tmax
    }
}

// ---------------------------------------------------------------------------
// Wavefront Path Tracing Queue Data Structures (std430 / 16-byte aligned)
// ---------------------------------------------------------------------------

/// 64-byte active path ray in the wavefront ray queue.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontRay {
    /// xyz = world ray origin, w = tmin.
    pub origin_tmin: [f32; 4],
    /// xyz = world ray direction (unit), w = tmax.
    pub dir_tmax: [f32; 4],
    /// xyz = RGB path throughput, w = previous BSDF pdf.
    pub throughput_pdf: [f32; 4],
    /// `[pixel_idx, bounce, rng_state, flags]`.
    pub pixel_bounce_rng_flags: [u32; 4],
}

/// 64-byte surface hit record emitted by the intersection stage and sorted by material.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontHit {
    /// xyz = world hit position, w = hit distance `t`.
    pub pos_t: [f32; 4],
    /// xyz = world shading normal, w = barycentric `u`.
    pub normal_u: [f32; 4],
    /// xyz = world geometric normal, w = barycentric `v`.
    pub geom_normal_v: [f32; 4],
    /// `[material_id, object_id, ray_queue_idx, hit_flags]`.
    pub mat_obj_ray_flags: [u32; 4],
}

/// 48-byte NEE shadow ray queued by the shading stage for coherent visibility testing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontShadowRay {
    /// xyz = shadow ray origin (offset along normal), w = tmin.
    pub origin_tmin: [f32; 4],
    /// xyz = unit direction toward light, w = max distance to light.
    pub dir_tmax: [f32; 4],
    /// Linear RGB direct lighting contribution if unoccluded.
    pub radiance: [f32; 3],
    /// Target pixel index in the accumulation buffer.
    pub pixel_idx: u32,
}

/// 16-byte atomic work-queue counters mirrored on GPU (`atomic<u32>` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu-wgpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct WavefrontQueueCounters {
    pub active_rays: u32,
    pub next_rays: u32,
    pub hit_count: u32,
    pub shadow_rays: u32,
}

/// Configuration for [`WavefrontRenderer`].
#[derive(Clone, Copy, Debug)]
pub struct WavefrontConfig {
    /// Bounce depth at which Russian Roulette path termination begins.
    pub russian_roulette_start: u32,
    /// Sort compacted surface hits by `material_id` before shading to maximize warp coherence.
    pub sort_by_material: bool,
    /// Indirect radiance clamp to suppress fireflies.
    pub firefly_clamp: f32,
    /// Base RNG seed.
    pub seed: u32,
}

impl Default for WavefrontConfig {
    fn default() -> Self {
        Self {
            russian_roulette_start: 2,
            sort_by_material: true,
            firefly_clamp: 10.0,
            seed: 1,
        }
    }
}

/// Per-frame telemetry and queue-compaction statistics from [`WavefrontRenderer::render`].
#[derive(Clone, Debug, Default)]
pub struct WavefrontStats {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub max_bounces: u32,
    /// Total active rays dispatched at each bounce depth `0..max_bounces`.
    pub active_rays_per_bounce: Vec<usize>,
    /// Total surface hits compacted at each bounce depth `0..max_bounces`.
    pub hits_per_bounce: Vec<usize>,
    /// Total NEE shadow rays dispatched at each bounce depth `0..max_bounces`.
    pub shadow_rays_per_bounce: Vec<usize>,
    pub total_primary_rays: usize,
    pub total_secondary_rays: usize,
    pub total_shadow_rays: usize,
    /// Fraction of adjacent shaded hits sharing the same `material_id` (`0.0..=1.0`).
    pub material_coherence_ratio: f32,
    /// Fraction of secondary bounce slots eliminated by stream compaction (`0.0..=1.0`).
    pub compaction_ratio: f32,
    /// TLAS/BLAS cache update statistics for this render call.
    pub cache_stats: CacheUpdateStats,
    pub total_ms: f64,
}

// ---------------------------------------------------------------------------
// Stage-Separated WGSL Compute Shaders (Atomic Compacted Work Queues)
// ---------------------------------------------------------------------------

/// Stage 1 WGSL shader: generates primary camera rays and atomically compacts them into `ray_queue`.
pub const WF_RAYGEN_WGSL: &str = r#"
struct GpuCamera {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sky_fov: vec4<f32>,
};

struct WavefrontParams {
    width: u32,
    height: u32,
    sample_index: u32,
    bounce: u32,
    max_bounces: u32,
    light_count: u32,
    seed: u32,
    rr_start: u32,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<uniform> cam: GpuCamera;
@group(0) @binding(1) var<uniform> params: WavefrontParams;
@group(0) @binding(2) var<storage, read_write> ray_queue: array<WavefrontRay>;
@group(0) @binding(3) var<storage, read_write> counters: WavefrontCounters;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(8, 8, 1)
fn wf_raygen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel_idx = gid.y * params.width + gid.x;
    var rng = pcg_hash(pixel_idx ^ (params.sample_index * 9781u + params.seed * 6271u + 17u));
    let jx = rand01(&rng);
    let jy = rand01(&rng);

    let aspect = cam.origin.w;
    let tan_half_fov = cam.sky_fov.w;
    let ndc_x = ((f32(gid.x) + jx) / f32(params.width)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(gid.y) + jy) / f32(params.height)) * 2.0;

    let dir = normalize(
        cam.forward.xyz
        + cam.right.xyz * (ndc_x * aspect * tan_half_fov)
        + cam.up.xyz * (ndc_y * tan_half_fov)
    );

    let slot = atomicAdd(&counters.active_rays, 1u);
    var ray: WavefrontRay;
    ray.origin_tmin = vec4<f32>(cam.origin.xyz, 1e-4);
    ray.dir_tmax = vec4<f32>(dir, 1e20);
    ray.throughput_pdf = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    ray.pixel_bounce_rng_flags = vec4<u32>(pixel_idx, 0u, rng, 1u);
    ray_queue[slot] = ray;
}
"#;

/// Stage 2 WGSL shader: traverses the two-level TLAS -> BLAS hierarchy, compacts hits into
/// `hit_queue`, and accumulates sky radiance on miss.
pub const WF_INTERSECT_WGSL: &str = r#"
struct TlasNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct TlasInstance {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    blas_node_offset: u32,
    blas_tri_offset: u32,
    material_id: u32,
    object_id: u32,
    world_min: vec3<f32>,
    _pad0: u32,
    world_max: vec3<f32>,
    _pad1: u32,
};

struct BvhNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct Tri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    _pad0: u32,
    e2: vec3<f32>,
    _pad1: u32,
    n0: vec3<f32>,
    _pad2: u32,
    n1: vec3<f32>,
    _pad3: u32,
    n2: vec3<f32>,
    _pad4: u32,
};

struct GpuCamera {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sky_fov: vec4<f32>,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_u: vec4<f32>,
    geom_normal_v: vec4<f32>,
    mat_obj_ray_flags: vec4<u32>,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> tlas_nodes: array<TlasNode>;
@group(0) @binding(1) var<storage, read> tlas_instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read> blas_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> blas_tris: array<Tri>;
@group(0) @binding(4) var<uniform> cam: GpuCamera;
@group(0) @binding(5) var<storage, read> ray_queue: array<WavefrontRay>;
@group(0) @binding(6) var<storage, read_write> hit_queue: array<WavefrontHit>;
@group(0) @binding(7) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> counters: WavefrontCounters;

fn hit_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    if (tnear <= tfar) {
        return tnear;
    }
    return 1e30;
}

@compute @workgroup_size(64, 1, 1)
fn wf_intersect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_idx = gid.x;
    let active = atomicLoad(&counters.active_rays);
    if (ray_idx >= active) {
        return;
    }
    let ray = ray_queue[ray_idx];
    let ro = ray.origin_tmin.xyz;
    let rd = ray.dir_tmax.xyz;
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-12), abs(rd) < vec3<f32>(1e-12));

    var best_t = ray.dir_tmax.w;
    var best_u = 0.0;
    var best_v = 0.0;
    var best_inst = 0u;
    var best_tri = 0u;
    var hit_any = false;

    var tstack: array<u32, 32>;
    var tsp: i32 = 0;
    if (arrayLength(&tlas_nodes) > 0u && arrayLength(&tlas_instances) > 0u) {
        tstack[0] = 0u;
        tsp = 1;
    }

    while (tsp > 0) {
        tsp = tsp - 1;
        let tnode = tlas_nodes[tstack[tsp]];
        if (hit_aabb(ro, inv_d, tnode.min_b, tnode.max_b, best_t) >= best_t) {
            continue;
        }
        if (tnode.count > 0u) {
            for (var i = 0u; i < tnode.count; i = i + 1u) {
                let inst_idx = tnode.first + i;
                let inst = tlas_instances[inst_idx];
                if (hit_aabb(ro, inv_d, inst.world_min, inst.world_max, best_t) >= best_t) {
                    continue;
                }
                let lro = (inst.world_to_local * vec4<f32>(ro, 1.0)).xyz;
                let lrd = (inst.world_to_local * vec4<f32>(rd, 0.0)).xyz;
                let linv = 1.0 / select(lrd, vec3<f32>(1e-12), abs(lrd) < vec3<f32>(1e-12));

                var bstack: array<u32, 32>;
                var bsp: i32 = 1;
                bstack[0] = 0u;
                while (bsp > 0) {
                    bsp = bsp - 1;
                    let bnode = blas_nodes[inst.blas_node_offset + bstack[bsp]];
                    if (hit_aabb(lro, linv, bnode.min_b, bnode.max_b, best_t) >= best_t) {
                        continue;
                    }
                    if (bnode.count > 0u) {
                        for (var k = 0u; k < bnode.count; k = k + 1u) {
                            let ti = inst.blas_tri_offset + bnode.first + k;
                            let tri = blas_tris[ti];
                            let h = cross(lrd, tri.e2);
                            let a = dot(tri.e1, h);
                            if (abs(a) < 1e-9) { continue; }
                            let f = 1.0 / a;
                            let s = lro - tri.v0;
                            let u = f * dot(s, h);
                            if (u < 0.0 || u > 1.0) { continue; }
                            let q = cross(s, tri.e1);
                            let v = f * dot(lrd, q);
                            if (v < 0.0 || u + v > 1.0) { continue; }
                            let t = f * dot(tri.e2, q);
                            if (t > 1e-4 && t < best_t) {
                                best_t = t;
                                best_u = u;
                                best_v = v;
                                best_inst = inst_idx;
                                best_tri = ti;
                                hit_any = true;
                            }
                        }
                    } else if (bsp < 30) {
                        bstack[bsp] = bnode.first + 1u;
                        bsp = bsp + 1;
                        bstack[bsp] = bnode.first;
                        bsp = bsp + 1;
                    }
                }
            }
        } else if (tsp < 30) {
            tstack[tsp] = tnode.first + 1u;
            tsp = tsp + 1;
            tstack[tsp] = tnode.first;
            tsp = tsp + 1;
        }
    }

    if (!hit_any) {
        let px = ray.pixel_bounce_rng_flags.x;
        accum_color[px] = accum_color[px] + vec4<f32>(ray.throughput_pdf.xyz * cam.sky_fov.xyz, 0.0);
        return;
    }

    let inst = tlas_instances[best_inst];
    let tri = blas_tris[best_tri];
    let w = 1.0 - best_u - best_v;
    let ln = normalize(tri.n0 * w + tri.n1 * best_u + tri.n2 * best_v);
    let lgn = normalize(cross(tri.e1, tri.e2));
    let nmat = transpose(inst.world_to_local);
    let wn = normalize((nmat * vec4<f32>(ln, 0.0)).xyz);
    let wgn = normalize((nmat * vec4<f32>(lgn, 0.0)).xyz);

    let slot = atomicAdd(&counters.hit_count, 1u);
    var hit: WavefrontHit;
    hit.pos_t = vec4<f32>(ro + rd * best_t, best_t);
    hit.normal_u = vec4<f32>(wn, best_u);
    hit.geom_normal_v = vec4<f32>(wgn, best_v);
    hit.mat_obj_ray_flags = vec4<u32>(inst.material_id, inst.object_id, ray_idx, 1u);
    hit_queue[slot] = hit;
}
"#;

/// Stage 3/4 WGSL shader: shades material-sorted hits, emits NEE shadow rays into `shadow_queue`,
/// applies Russian Roulette, and compacts surviving continuation rays into `next_ray_queue`.
pub const WF_SHADE_WGSL: &str = r#"
struct Material {
    base_color_metallic: vec4<f32>,
    rough_trans_ior_emstr: vec4<f32>,
    emission: vec4<f32>,
};

struct Light {
    pos_kind: vec4<f32>,
    color_radius: vec4<f32>,
    dir_spot: vec4<f32>,
};

struct WavefrontParams {
    width: u32,
    height: u32,
    sample_index: u32,
    bounce: u32,
    max_bounces: u32,
    light_count: u32,
    seed: u32,
    rr_start: u32,
};

struct WavefrontRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    throughput_pdf: vec4<f32>,
    pixel_bounce_rng_flags: vec4<u32>,
};

struct WavefrontHit {
    pos_t: vec4<f32>,
    normal_u: vec4<f32>,
    geom_normal_v: vec4<f32>,
    mat_obj_ray_flags: vec4<u32>,
};

struct WavefrontShadowRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    radiance: vec3<f32>,
    pixel_idx: u32,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<uniform> params: WavefrontParams;
@group(0) @binding(1) var<storage, read> materials: array<Material>;
@group(0) @binding(2) var<storage, read> lights: array<Light>;
@group(0) @binding(3) var<storage, read> ray_queue: array<WavefrontRay>;
@group(0) @binding(4) var<storage, read> hit_queue: array<WavefrontHit>;
@group(0) @binding(5) var<storage, read_write> next_ray_queue: array<WavefrontRay>;
@group(0) @binding(6) var<storage, read_write> shadow_queue: array<WavefrontShadowRay>;
@group(0) @binding(7) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> counters: WavefrontCounters;

const PI: f32 = 3.14159265359;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) * (1.0 / 4294967296.0);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let lx = r * cos(phi);
    let ly = r * sin(phi);
    let lz = sqrt(max(0.0, 1.0 - u1));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * lx + b * ly + n * lz);
}

@compute @workgroup_size(64, 1, 1)
fn wf_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hit_idx = gid.x;
    let total_hits = atomicLoad(&counters.hit_count);
    if (hit_idx >= total_hits) {
        return;
    }

    let hit = hit_queue[hit_idx];
    let ray_idx = hit.mat_obj_ray_flags.z;
    let ray = ray_queue[ray_idx];
    let pixel_idx = ray.pixel_bounce_rng_flags.x;
    let bounce = ray.pixel_bounce_rng_flags.y;
    var rng = ray.pixel_bounce_rng_flags.z;

    let mat = materials[hit.mat_obj_ray_flags.x];
    let albedo = mat.base_color_metallic.xyz;
    let metallic = mat.base_color_metallic.w;
    let roughness = clamp(mat.rough_trans_ior_emstr.x, 0.02, 1.0);
    let em_str = mat.rough_trans_ior_emstr.w;

    var n = hit.normal_u.xyz;
    if (dot(n, ray.dir_tmax.xyz) > 0.0) {
        n = -n;
    }
    let hit_pos = hit.pos_t.xyz;
    var throughput = ray.throughput_pdf.xyz;

    // Emission contribution
    if (em_str > 0.0) {
        let em = mat.emission.xyz * em_str * throughput;
        accum_color[pixel_idx] = accum_color[pixel_idx] + vec4<f32>(em, 0.0);
    }

    // NEE shadow ray emission
    if (params.light_count > 0u) {
        let li = min(u32(rand01(&rng) * f32(params.light_count)), params.light_count - 1u);
        let light = lights[li];
        var ldir = vec3<f32>(0.0, 0.0, 1.0);
        var ldist = 1e20;
        var atten = 1.0;
        if (light.pos_kind.w > 0.5) {
            ldir = normalize(light.dir_spot.xyz);
        } else {
            let to_l = light.pos_kind.xyz - hit_pos;
            let dist2 = max(dot(to_l, to_l), 1e-4);
            ldist = sqrt(dist2);
            ldir = to_l / ldist;
            atten = 1.0 / dist2;
        }
        let ndotl = dot(n, ldir);
        if (ndotl > 0.0) {
            let direct = throughput * (albedo * (1.0 - metallic) / PI) * light.color_radius.xyz * (ndotl * atten * f32(params.light_count));
            let sslot = atomicAdd(&counters.shadow_rays, 1u);
            var sray: WavefrontShadowRay;
            sray.origin_tmin = vec4<f32>(hit_pos + n * 1e-3, 1e-4);
            sray.dir_tmax = vec4<f32>(ldir, ldist - 2e-3);
            sray.radiance = min(direct, vec3<f32>(10.0));
            sray.pixel_idx = pixel_idx;
            shadow_queue[sslot] = sray;
        }
    }

    // Continuation bounce + Russian Roulette compaction
    if (bounce + 1u >= params.max_bounces) {
        return;
    }

    let u1 = rand01(&rng);
    let u2 = rand01(&rng);
    let u3 = rand01(&rng);
    var next_dir: vec3<f32>;
    if (u3 < metallic) {
        let refl = reflect(ray.dir_tmax.xyz, n);
        let jitter = cosine_hemisphere(n, u1, u2);
        next_dir = normalize(mix(refl, jitter, roughness * roughness));
        throughput = throughput * albedo;
    } else {
        next_dir = cosine_hemisphere(n, u1, u2);
        throughput = throughput * albedo;
    }

    if (bounce >= params.rr_start) {
        let p = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
        if (rand01(&rng) > p) {
            return;
        }
        throughput = throughput / p;
    }

    let nslot = atomicAdd(&counters.next_rays, 1u);
    var nray: WavefrontRay;
    nray.origin_tmin = vec4<f32>(hit_pos + n * 1e-3, 1e-4);
    nray.dir_tmax = vec4<f32>(next_dir, 1e20);
    nray.throughput_pdf = vec4<f32>(throughput, 1.0);
    nray.pixel_bounce_rng_flags = vec4<u32>(pixel_idx, bounce + 1u, rng, 1u);
    next_ray_queue[nslot] = nray;
}
"#;

/// Stage 5 WGSL shader: tests queued NEE shadow rays for TLAS->BLAS occlusion and accumulates
/// unoccluded direct lighting.
pub const WF_SHADOW_WGSL: &str = r#"
struct TlasNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct TlasInstance {
    local_to_world: mat4x4<f32>,
    world_to_local: mat4x4<f32>,
    blas_node_offset: u32,
    blas_tri_offset: u32,
    material_id: u32,
    object_id: u32,
    world_min: vec3<f32>,
    _pad0: u32,
    world_max: vec3<f32>,
    _pad1: u32,
};

struct BvhNode {
    min_b: vec3<f32>,
    first: u32,
    max_b: vec3<f32>,
    count: u32,
};

struct Tri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    _pad0: u32,
    e2: vec3<f32>,
    _pad1: u32,
    n0: vec3<f32>,
    _pad2: u32,
    n1: vec3<f32>,
    _pad3: u32,
    n2: vec3<f32>,
    _pad4: u32,
};

struct WavefrontShadowRay {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    radiance: vec3<f32>,
    pixel_idx: u32,
};

struct WavefrontCounters {
    active_rays: atomic<u32>,
    next_rays: atomic<u32>,
    hit_count: atomic<u32>,
    shadow_rays: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> tlas_nodes: array<TlasNode>;
@group(0) @binding(1) var<storage, read> tlas_instances: array<TlasInstance>;
@group(0) @binding(2) var<storage, read> blas_nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> blas_tris: array<Tri>;
@group(0) @binding(4) var<storage, read> shadow_queue: array<WavefrontShadowRay>;
@group(0) @binding(5) var<storage, read_write> accum_color: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> counters: WavefrontCounters;

fn hit_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tnear = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tfar = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    if (tnear <= tfar) {
        return tnear;
    }
    return 1e30;
}

@compute @workgroup_size(64, 1, 1)
fn wf_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = atomicLoad(&counters.shadow_rays);
    if (idx >= total) {
        return;
    }
    let sray = shadow_queue[idx];
    let ro = sray.origin_tmin.xyz;
    let rd = sray.dir_tmax.xyz;
    let tmax = sray.dir_tmax.w;
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-12), abs(rd) < vec3<f32>(1e-12));

    var tstack: array<u32, 32>;
    var tsp: i32 = 0;
    if (arrayLength(&tlas_nodes) > 0u && arrayLength(&tlas_instances) > 0u) {
        tstack[0] = 0u;
        tsp = 1;
    }

    while (tsp > 0) {
        tsp = tsp - 1;
        let tnode = tlas_nodes[tstack[tsp]];
        if (hit_aabb(ro, inv_d, tnode.min_b, tnode.max_b, tmax) >= tmax) {
            continue;
        }
        if (tnode.count > 0u) {
            for (var i = 0u; i < tnode.count; i = i + 1u) {
                let inst = tlas_instances[tnode.first + i];
                if (hit_aabb(ro, inv_d, inst.world_min, inst.world_max, tmax) >= tmax) {
                    continue;
                }
                let lro = (inst.world_to_local * vec4<f32>(ro, 1.0)).xyz;
                let lrd = (inst.world_to_local * vec4<f32>(rd, 0.0)).xyz;
                let linv = 1.0 / select(lrd, vec3<f32>(1e-12), abs(lrd) < vec3<f32>(1e-12));

                var bstack: array<u32, 32>;
                var bsp: i32 = 1;
                bstack[0] = 0u;
                while (bsp > 0) {
                    bsp = bsp - 1;
                    let bnode = blas_nodes[inst.blas_node_offset + bstack[bsp]];
                    if (hit_aabb(lro, linv, bnode.min_b, bnode.max_b, tmax) >= tmax) {
                        continue;
                    }
                    if (bnode.count > 0u) {
                        for (var k = 0u; k < bnode.count; k = k + 1u) {
                            let tri = blas_tris[inst.blas_tri_offset + bnode.first + k];
                            let h = cross(lrd, tri.e2);
                            let a = dot(tri.e1, h);
                            if (abs(a) < 1e-9) { continue; }
                            let f = 1.0 / a;
                            let s = lro - tri.v0;
                            let u = f * dot(s, h);
                            if (u < 0.0 || u > 1.0) { continue; }
                            let q = cross(s, tri.e1);
                            let v = f * dot(lrd, q);
                            if (v < 0.0 || u + v > 1.0) { continue; }
                            let t = f * dot(tri.e2, q);
                            if (t > 1e-4 && t < tmax) {
                                return; // Occluded
                            }
                        }
                    } else if (bsp < 30) {
                        bstack[bsp] = bnode.first + 1u;
                        bsp = bsp + 1;
                        bstack[bsp] = bnode.first;
                        bsp = bsp + 1;
                    }
                }
            }
        } else if (tsp < 30) {
            tstack[tsp] = tnode.first + 1u;
            tsp = tsp + 1;
            tstack[tsp] = tnode.first;
            tsp = tsp + 1;
        }
    }

    accum_color[sray.pixel_idx] = accum_color[sray.pixel_idx] + vec4<f32>(sray.radiance, 0.0);
}
"#;

// ---------------------------------------------------------------------------
// Wavefront Path Tracer Execution Engine
// ---------------------------------------------------------------------------

/// Multi-stage Wavefront Path Tracer backed by a persistent [`GpuTlasBlasCache`].
#[derive(Clone, Debug, Default)]
pub struct WavefrontRenderer {
    pub cache: GpuTlasBlasCache,
    pub config: WavefrontConfig,
}

impl WavefrontRenderer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: WavefrontConfig) -> Self {
        Self {
            cache: GpuTlasBlasCache::new(),
            config,
        }
    }

    /// Execute the full 6-stage Wavefront Path Tracing pipeline:
    /// RayGen -> Intersect -> Material Sort -> Shade -> Shadow Connect -> Accumulate.
    pub fn render(
        &mut self,
        scene: &Scene,
        width: u32,
        height: u32,
        samples: u32,
        max_bounces: u32,
    ) -> (Image, WavefrontStats) {
        let t0 = Instant::now();
        let width = width.max(1);
        let height = height.max(1);
        let samples = samples.max(1);
        let max_bounces = max_bounces.max(1);

        // 0. Sync persistent TLAS/BLAS acceleration cache
        let cache_stats = self.cache.sync_scene(scene);

        // Pack materials, lights, and camera
        let materials = pack_materials(scene);
        let lights = pack_lights(scene);
        let camera = pack_camera(scene, width, height);
        let sky = Vec3::new(camera.sky_fov[0], camera.sky_fov[1], camera.sky_fov[2]);

        let pixel_count = (width * height) as usize;
        let mut accum = vec![Vec3::ZERO; pixel_count];

        let mut active_rays_per_bounce = vec![0usize; max_bounces as usize];
        let mut hits_per_bounce = vec![0usize; max_bounces as usize];
        let mut shadow_rays_per_bounce = vec![0usize; max_bounces as usize];

        let mut ray_queue = Vec::<WavefrontRay>::with_capacity(pixel_count);
        let mut next_ray_queue = Vec::<WavefrontRay>::with_capacity(pixel_count);
        let mut hit_queue = Vec::<WavefrontHit>::with_capacity(pixel_count);
        let mut hit_scratch = Vec::<WavefrontHit>::new();
        let mut shadow_queue = Vec::<WavefrontShadowRay>::with_capacity(pixel_count);

        let mut coherent_pairs = 0usize;
        let mut total_pairs = 0usize;
        let num_materials = materials.len();

        for s in 0..samples {
            // Stage 1: RayGen
            ray_queue.clear();
            stage_raygen(
                &camera,
                width,
                height,
                s,
                self.config.seed,
                &mut ray_queue,
            );

            for bounce in 0..max_bounces {
                if ray_queue.is_empty() {
                    break;
                }
                active_rays_per_bounce[bounce as usize] += ray_queue.len();

                // Stage 2: Intersect (TLAS -> BLAS)
                hit_queue.clear();
                stage_intersect(&self.cache, sky, &ray_queue, &mut hit_queue, &mut accum);
                hits_per_bounce[bounce as usize] += hit_queue.len();

                if hit_queue.is_empty() {
                    ray_queue.clear();
                    break;
                }

                // Stage 3: Material Sort for warp coherence (O(N) counting sort for <=256 materials)
                let hits_len = hit_queue.len();
                if self.config.sort_by_material && hits_len > 1 {
                    let counted = if num_materials <= 256 {
                        counting_sort_hits_by_material(&mut hit_queue, &mut hit_scratch, num_materials)
                    } else {
                        None
                    };
                    if let Some(coh) = counted {
                        total_pairs += hits_len - 1;
                        coherent_pairs += coh;
                    } else {
                        hit_queue.sort_unstable_by_key(|h| h.mat_obj_ray_flags[0]);
                        total_pairs += hits_len - 1;
                        for pair in hit_queue.windows(2) {
                            if pair[0].mat_obj_ray_flags[0] == pair[1].mat_obj_ray_flags[0] {
                                coherent_pairs += 1;
                            }
                        }
                    }
                } else if hits_len > 1 {
                    total_pairs += hits_len - 1;
                    for pair in hit_queue.windows(2) {
                        if pair[0].mat_obj_ray_flags[0] == pair[1].mat_obj_ray_flags[0] {
                            coherent_pairs += 1;
                        }
                    }
                }

                // Stage 4: Shade (Principled PBR BSDF + NEE Shadow Emission + RR Compaction)
                next_ray_queue.clear();
                shadow_queue.clear();
                stage_shade(
                    &materials,
                    &lights,
                    &ray_queue,
                    &hit_queue,
                    max_bounces,
                    &self.config,
                    &mut next_ray_queue,
                    &mut shadow_queue,
                    &mut accum,
                );
                shadow_rays_per_bounce[bounce as usize] += shadow_queue.len();

                // Stage 5: Shadow Connect (Any-hit TLAS -> BLAS occlusion)
                stage_shadow(&self.cache, &shadow_queue, &mut accum);

                // Swap compacted continuation queue into active queue for next bounce
                std::mem::swap(&mut ray_queue, &mut next_ray_queue);
            }
        }

        // Stage 6: Accumulate / Resolve linear RGBA Image
        let mut image = Image::new("WavefrontRender", width, height);
        let inv_samples = 1.0 / samples as f32;
        for (i, c) in accum.iter().enumerate() {
            let r = (c.x * inv_samples).max(0.0);
            let g = (c.y * inv_samples).max(0.0);
            let b = (c.z * inv_samples).max(0.0);
            image.pixels[i] = [
                if r.is_finite() { r } else { 0.0 },
                if g.is_finite() { g } else { 0.0 },
                if b.is_finite() { b } else { 0.0 },
                1.0,
            ];
        }

        let total_primary_rays = active_rays_per_bounce.first().copied().unwrap_or(0);
        let total_secondary_rays: usize = active_rays_per_bounce.iter().skip(1).sum();
        let total_shadow_rays: usize = shadow_rays_per_bounce.iter().sum();

        let material_coherence_ratio = if total_pairs > 0 {
            coherent_pairs as f32 / total_pairs as f32
        } else {
            1.0
        };
        let max_possible_secondary = total_primary_rays * (max_bounces.saturating_sub(1) as usize);
        let compaction_ratio = if max_possible_secondary > 0 {
            (1.0 - (total_secondary_rays as f32 / max_possible_secondary as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let stats = WavefrontStats {
            width,
            height,
            samples,
            max_bounces,
            active_rays_per_bounce,
            hits_per_bounce,
            shadow_rays_per_bounce,
            total_primary_rays,
            total_secondary_rays,
            total_shadow_rays,
            material_coherence_ratio,
            compaction_ratio,
            cache_stats,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };

        (image, stats)
    }
}

// ---------------------------------------------------------------------------
// Wavefront Pipeline Stages (CPU Reference Execution Matching WGSL Kernels)
// ---------------------------------------------------------------------------

/// Linear-time counting sort of `hit_queue` by `material_id` (`mat_obj_ray_flags[0]`).
/// Returns `Some(coherent_pairs)` on success, or `None` if a material id exceeds `num_buckets`.
fn counting_sort_hits_by_material(
    hit_queue: &mut Vec<WavefrontHit>,
    scratch: &mut Vec<WavefrontHit>,
    num_buckets: usize,
) -> Option<usize> {
    debug_assert!(num_buckets <= 256);
    let mut counts = [0u32; 256];
    for h in hit_queue.iter() {
        let m = h.mat_obj_ray_flags[0] as usize;
        if m >= num_buckets {
            return None;
        }
        counts[m] += 1;
    }

    let mut non_empty = 0usize;
    let mut prefix = 0u32;
    let mut offsets = [0u32; 256];
    for m in 0..num_buckets {
        let c = counts[m];
        offsets[m] = prefix;
        prefix += c;
        if c > 0 {
            non_empty += 1;
        }
    }

    // Already grouped into a single material: skip copy completely.
    if non_empty <= 1 {
        return Some(hit_queue.len().saturating_sub(1));
    }

    scratch.resize(hit_queue.len(), WavefrontHit::default());
    for &h in hit_queue.iter() {
        let m = h.mat_obj_ray_flags[0] as usize;
        let dst = offsets[m] as usize;
        offsets[m] = (dst + 1) as u32;
        scratch[dst] = h;
    }
    std::mem::swap(hit_queue, scratch);
    Some(hit_queue.len().saturating_sub(non_empty))
}

#[inline]
fn pcg_hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let shift = (state >> 28).wrapping_add(4);
    let word = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
fn rand01(rng: &mut u32) -> f32 {
    *rng = pcg_hash(*rng);
    (*rng as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let (sin_phi, cos_phi) = phi.sin_cos();
    let lx = r * cos_phi;
    let ly = r * sin_phi;
    let lz = (1.0 - u1).max(0.0).sqrt();
    let a = if n.x.abs() > 0.9 { Vec3::Y } else { Vec3::X };
    let t = fast_normalize(n.cross(a));
    let b = n.cross(t);
    t * lx + b * ly + n * lz
}

#[inline]
fn reflect_vec(v: Vec3, n: Vec3) -> Vec3 {
    v - n * (2.0 * v.dot(n))
}

#[inline]
fn refract_vec(uv: Vec3, n: Vec3, etai_over_etat: f32) -> Option<Vec3> {
    let cos_theta = (-uv).dot(n).min(1.0);
    let r_out_perp = (uv + n * cos_theta) * etai_over_etat;
    let k = 1.0 - r_out_perp.length_squared();
    if k < 0.0 {
        return None;
    }
    let r_out_parallel = n * (-k.sqrt());
    Some(fast_normalize(r_out_perp + r_out_parallel))
}

#[inline]
fn schlick_fresnel(cos_theta: f32, f0: f32) -> f32 {
    let omc = 1.0 - cos_theta.clamp(0.0, 1.0);
    let omc2 = omc * omc;
    f0 + (1.0 - f0) * (omc2 * omc2 * omc)
}

fn stage_raygen(
    camera: &GpuCamera,
    width: u32,
    height: u32,
    sample_idx: u32,
    seed: u32,
    ray_queue: &mut Vec<WavefrontRay>,
) {
    let origin = [camera.origin[0], camera.origin[1], camera.origin[2], 1e-4];
    let aspect = camera.origin[3];
    let tan_half_fov = camera.sky_fov[3];
    let right_scaled =
        Vec3::new(camera.right[0], camera.right[1], camera.right[2]) * (aspect * tan_half_fov);
    let up_scaled = Vec3::new(camera.up[0], camera.up[1], camera.up[2]) * tan_half_fov;
    let forward = Vec3::new(camera.forward[0], camera.forward[1], camera.forward[2]);

    let inv_w = 2.0 / width as f32;
    let inv_h = 2.0 / height as f32;
    let sample_salt = sample_idx
        .wrapping_mul(9781)
        .wrapping_add(seed.wrapping_mul(6271))
        .wrapping_add(17);

    let mut pixel_idx = 0u32;
    for y in 0..height {
        let yf = y as f32;
        for x in 0..width {
            let mut rng = pcg_hash(pixel_idx ^ sample_salt);
            let jx = rand01(&mut rng);
            let jy = rand01(&mut rng);
            let ndc_x = (x as f32 + jx) * inv_w - 1.0;
            let ndc_y = 1.0 - (yf + jy) * inv_h;

            let dir = fast_normalize(forward + right_scaled * ndc_x + up_scaled * ndc_y);

            ray_queue.push(WavefrontRay {
                origin_tmin: origin,
                dir_tmax: [dir.x, dir.y, dir.z, 1e20],
                throughput_pdf: [1.0, 1.0, 1.0, 1.0],
                pixel_bounce_rng_flags: [pixel_idx, 0, rng, 1],
            });
            pixel_idx += 1;
        }
    }
}

fn stage_intersect(
    cache: &GpuTlasBlasCache,
    sky: Vec3,
    ray_queue: &[WavefrontRay],
    hit_queue: &mut Vec<WavefrontHit>,
    accum: &mut [Vec3],
) {
    let mut tlas_stack = [(0u32, 0.0f32); 32];
    let mut blas_stack = [(0u32, 0.0f32); 48];
    for (ray_idx, ray) in ray_queue.iter().enumerate() {
        let ro = Vec3::new(ray.origin_tmin[0], ray.origin_tmin[1], ray.origin_tmin[2]);
        let rd = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
        let tmax = ray.dir_tmax[3];

        if let Some(hit) =
            cache.intersect_world_with_stacks(ro, rd, tmax, &mut tlas_stack, &mut blas_stack)
        {
            hit_queue.push(WavefrontHit {
                pos_t: [hit.pos.x, hit.pos.y, hit.pos.z, hit.t],
                normal_u: [hit.normal.x, hit.normal.y, hit.normal.z, hit.u],
                geom_normal_v: [hit.geom_normal.x, hit.geom_normal.y, hit.geom_normal.z, hit.v],
                mat_obj_ray_flags: [hit.material_id, hit.object_id, ray_idx as u32, 1],
            });
        } else {
            let px = ray.pixel_bounce_rng_flags[0] as usize;
            let throughput = Vec3::new(
                ray.throughput_pdf[0],
                ray.throughput_pdf[1],
                ray.throughput_pdf[2],
            );
            accum[px] += throughput.mul_elem(sky);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_shade(
    materials: &[GpuMaterial],
    lights: &[GpuLight],
    ray_queue: &[WavefrontRay],
    hit_queue: &[WavefrontHit],
    max_bounces: u32,
    config: &WavefrontConfig,
    next_ray_queue: &mut Vec<WavefrontRay>,
    shadow_queue: &mut Vec<WavefrontShadowRay>,
    accum: &mut [Vec3],
) {
    let max_mat_idx = materials.len().saturating_sub(1);
    let lights_len = lights.len();
    let lights_len_f = lights_len as f32;
    let inv_pi = 1.0 / PI;
    let clamp = config.firefly_clamp;
    let rr_start = config.russian_roulette_start;

    for hit in hit_queue {
        let ray_idx = hit.mat_obj_ray_flags[2] as usize;
        let ray = &ray_queue[ray_idx];
        let pixel_idx = ray.pixel_bounce_rng_flags[0];
        let bounce = ray.pixel_bounce_rng_flags[1];
        let mut rng = ray.pixel_bounce_rng_flags[2];

        let mat_idx = (hit.mat_obj_ray_flags[0] as usize).min(max_mat_idx);
        let mat = &materials[mat_idx];
        let albedo = Vec3::new(
            mat.base_color_metallic[0],
            mat.base_color_metallic[1],
            mat.base_color_metallic[2],
        );
        let metallic = mat.base_color_metallic[3].clamp(0.0, 1.0);
        let roughness = mat.rough_trans_ior_emstr[0].clamp(0.02, 1.0);
        let transmission = mat.rough_trans_ior_emstr[1].clamp(0.0, 1.0);
        let ior = mat.rough_trans_ior_emstr[2].max(1.0);
        let em_str = mat.rough_trans_ior_emstr[3].max(0.0);

        let ray_dir = Vec3::new(ray.dir_tmax[0], ray.dir_tmax[1], ray.dir_tmax[2]);
        let hit_pos = Vec3::new(hit.pos_t[0], hit.pos_t[1], hit.pos_t[2]);
        // `hit.normal_u.xyz` is already unit-normalized by `intersect_world`.
        let raw_n = Vec3::new(hit.normal_u[0], hit.normal_u[1], hit.normal_u[2]);
        let front_face = raw_n.dot(ray_dir) < 0.0;
        let n = if front_face { raw_n } else { -raw_n };

        let mut throughput = Vec3::new(
            ray.throughput_pdf[0],
            ray.throughput_pdf[1],
            ray.throughput_pdf[2],
        );

        // 1. Surface emission
        if em_str > 0.0 {
            let em = Vec3::new(mat.emission[0], mat.emission[1], mat.emission[2]) * em_str;
            accum[pixel_idx as usize] += throughput.mul_elem(em);
        }

        // 2. Next-Event Estimation (NEE) shadow ray queuing
        if lights_len > 0 && transmission < 0.99 {
            let li = ((rand01(&mut rng) * lights_len_f) as usize).min(lights_len - 1);
            let light = &lights[li];
            let (ldir, ldist, atten) = if light.pos_kind[3] > 0.5 {
                // Sun direction is already unit-normalized in `pack_lights`.
                let d = Vec3::new(light.dir_spot[0], light.dir_spot[1], light.dir_spot[2]);
                (d, 1e20_f32, 1.0_f32)
            } else {
                let lpos = Vec3::new(light.pos_kind[0], light.pos_kind[1], light.pos_kind[2]);
                let to_l = lpos - hit_pos;
                let dist2 = to_l.length_squared().max(1e-4);
                let dist = dist2.sqrt();
                let inv_dist = 1.0 / dist;
                (to_l * inv_dist, dist, inv_dist * inv_dist)
            };

            let ndotl = n.dot(ldir);
            if ndotl > 0.0 {
                let lcol = Vec3::new(
                    light.color_radius[0],
                    light.color_radius[1],
                    light.color_radius[2],
                );
                let scale = (1.0 - metallic) * inv_pi * ndotl * atten * lights_len_f;
                let direct = throughput.mul_elem(albedo).mul_elem(lcol) * scale;
                let clamped = Vec3::new(
                    direct.x.min(clamp),
                    direct.y.min(clamp),
                    direct.z.min(clamp),
                );
                if clamped.max_elem() > 1e-6 {
                    let sorig = hit_pos + n * 1e-3;
                    shadow_queue.push(WavefrontShadowRay {
                        origin_tmin: [sorig.x, sorig.y, sorig.z, 1e-4],
                        dir_tmax: [ldir.x, ldir.y, ldir.z, (ldist - 2e-3).max(1e-4)],
                        radiance: clamped.to_array(),
                        pixel_idx,
                    });
                }
            }
        }

        // 3. Bounce continuation + Russian Roulette stream compaction
        if bounce + 1 >= max_bounces {
            continue;
        }

        let u1 = rand01(&mut rng);
        let u2 = rand01(&mut rng);
        let u3 = rand01(&mut rng);

        let cos_theta = (-ray_dir).dot(n).clamp(0.0, 1.0);
        let r0 = (1.0 - ior) / (1.0 + ior);
        let f0 = r0 * r0;
        let fresnel = schlick_fresnel(cos_theta, f0);

        let (next_origin, next_dir) = if transmission > 0.0 && u3 < transmission {
            let ratio = if front_face { 1.0 / ior } else { ior };
            if rand01(&mut rng) < fresnel {
                (hit_pos + n * 1e-3, reflect_vec(ray_dir, n))
            } else if let Some(refr) = refract_vec(ray_dir, n, ratio) {
                throughput = throughput.mul_elem(albedo);
                (hit_pos - n * 1e-3, refr)
            } else {
                (hit_pos + n * 1e-3, reflect_vec(ray_dir, n))
            }
        } else if u3 < metallic + (1.0 - metallic) * fresnel {
            let refl = reflect_vec(ray_dir, n);
            let jitter = cosine_hemisphere(n, u1, u2);
            let d = fast_normalize(refl.lerp(jitter, roughness * roughness));
            let spec_tint = Vec3::ONE.lerp(albedo, metallic);
            throughput = throughput.mul_elem(spec_tint);
            (hit_pos + n * 1e-3, d)
        } else {
            let d = cosine_hemisphere(n, u1, u2);
            throughput = throughput.mul_elem(albedo);
            (hit_pos + n * 1e-3, d)
        };

        if throughput.max_elem() < 1e-5 {
            continue;
        }

        if bounce >= rr_start {
            let p = throughput.max_elem().clamp(0.05, 0.95);
            if rand01(&mut rng) > p {
                continue;
            }
            throughput *= 1.0 / p;
        }

        next_ray_queue.push(WavefrontRay {
            origin_tmin: [next_origin.x, next_origin.y, next_origin.z, 1e-4],
            dir_tmax: [next_dir.x, next_dir.y, next_dir.z, 1e20],
            throughput_pdf: [throughput.x, throughput.y, throughput.z, 1.0],
            pixel_bounce_rng_flags: [pixel_idx, bounce + 1, rng, 1],
        });
    }
}

fn stage_shadow(
    cache: &GpuTlasBlasCache,
    shadow_queue: &[WavefrontShadowRay],
    accum: &mut [Vec3],
) {
    let mut tlas_stack = [0u32; 32];
    let mut blas_stack = [0u32; 48];
    for sray in shadow_queue {
        let ro = Vec3::new(sray.origin_tmin[0], sray.origin_tmin[1], sray.origin_tmin[2]);
        let rd = Vec3::new(sray.dir_tmax[0], sray.dir_tmax[1], sray.dir_tmax[2]);
        let tmax = sray.dir_tmax[3];
        if !cache.occluded_world_with_stacks(ro, rd, tmax, &mut tlas_stack, &mut blas_stack) {
            accum[sray.pixel_idx as usize] += Vec3::from_array(sray.radiance);
        }
    }
}

// ---------------------------------------------------------------------------
// Scene Packing Helpers (Materials, Lights, Camera)
// ---------------------------------------------------------------------------

fn pack_materials(scene: &Scene) -> Vec<GpuMaterial> {
    let mut materials: Vec<GpuMaterial> = scene
        .materials
        .iter()
        .map(|m| GpuMaterial {
            base_color_metallic: [m.base_color[0], m.base_color[1], m.base_color[2], m.metallic],
            rough_trans_ior_emstr: [
                m.roughness.clamp(0.02, 1.0),
                m.transmission.clamp(0.0, 1.0),
                m.ior.max(1.0),
                m.emission_strength.max(0.0),
            ],
            emission: [m.emission.x, m.emission.y, m.emission.z, 0.0],
        })
        .collect();
    if materials.is_empty() {
        materials.push(GpuMaterial {
            base_color_metallic: [0.75, 0.75, 0.75, 0.0],
            rough_trans_ior_emstr: [0.5, 0.0, 1.45, 0.0],
            emission: [0.0; 4],
        });
    }
    materials
}

fn pack_lights(scene: &Scene) -> Vec<GpuLight> {
    let mut lights = Vec::new();
    for (obj_idx, obj) in scene.objects.iter().enumerate() {
        if !obj.visible {
            continue;
        }
        if let ObjectData::Light(l) = &obj.data {
            let world = scene.world_matrix(obj_idx);
            let pos = world.transform_point(Vec3::ZERO);
            let dir = world.transform_vector(-Vec3::Z).normalize();
            let kind = match l.kind {
                LightKind::Sun => 1.0,
                _ => 0.0,
            };
            let power_scale = match l.kind {
                LightKind::Sun => l.power,
                _ => l.power / (4.0 * PI),
            };
            lights.push(GpuLight {
                pos_kind: [pos.x, pos.y, pos.z, kind],
                color_radius: [
                    l.color.x * power_scale,
                    l.color.y * power_scale,
                    l.color.z * power_scale,
                    l.radius.max(0.05),
                ],
                dir_spot: [-dir.x, -dir.y, -dir.z, -1.0],
            });
        }
    }
    lights
}

fn pack_camera(scene: &Scene, width: u32, height: u32) -> GpuCamera {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let cam_obj = scene.active_camera.filter(|&i| i < scene.objects.len());
    let (origin, right, up, forward, tan_half_fov_y) = if let Some(idx) = cam_obj {
        let m = scene.world_matrix(idx);
        let orig = m.transform_point(Vec3::ZERO);
        let r = m.transform_vector(Vec3::X).normalize();
        let u = m.transform_vector(Vec3::Y).normalize();
        let f = m.transform_vector(-Vec3::Z).normalize();
        let fov = if let ObjectData::Camera(c) = &scene.objects[idx].data {
            (c.fov_y.clamp(0.1, 2.8) * 0.5).tan()
        } else {
            0.36
        };
        (orig, r, u, f, fov)
    } else {
        let orig = Vec3::new(7.35, -6.92, 4.95);
        let f = (Vec3::ZERO - orig).normalize();
        let r = f.cross(Vec3::Z).normalize();
        let u = r.cross(f).normalize();
        (orig, r, u, f, 0.36)
    };

    GpuCamera {
        origin: [origin.x, origin.y, origin.z, aspect],
        right: [right.x, right.y, right.z, 0.0],
        up: [up.x, up.y, up.z, 0.0],
        forward: [forward.x, forward.y, forward.z, 0.0],
        sky_fov: [
            scene.world.color.x * scene.world.strength,
            scene.world.color.y * scene.world.strength,
            scene.world.color.z * scene.world.strength,
            tan_half_fov_y,
        ],
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;
    use crate::scene::Material;
    use std::mem::size_of;

    #[test]
    fn gpu_struct_alignments_are_16_byte_multiple() {
        assert_eq!(size_of::<TlasInstance>() % 16, 0);
        assert_eq!(size_of::<TlasNode>(), 32);
        assert_eq!(size_of::<WavefrontRay>(), 64);
        assert_eq!(size_of::<WavefrontHit>(), 64);
        assert_eq!(size_of::<WavefrontShadowRay>(), 48);
        assert_eq!(size_of::<WavefrontQueueCounters>(), 16);

        #[cfg(feature = "gpu-wgpu")]
        {
            let inst = TlasInstance::default();
            assert_eq!(bytemuck::bytes_of(&inst).len(), size_of::<TlasInstance>());
            let ray = WavefrontRay::default();
            assert_eq!(bytemuck::bytes_of(&ray).len(), 64);
            let hit = WavefrontHit::default();
            assert_eq!(bytemuck::bytes_of(&hit).len(), 64);
            let sray = WavefrontShadowRay::default();
            assert_eq!(bytemuck::bytes_of(&sray).len(), 48);
            let ctr = WavefrontQueueCounters::default();
            assert_eq!(bytemuck::bytes_of(&ctr).len(), 16);
        }
    }

    #[test]
    fn wgsl_shaders_contain_atomic_queue_entry_points() {
        assert!(WF_RAYGEN_WGSL.contains("fn wf_raygen"));
        assert!(WF_RAYGEN_WGSL.contains("atomicAdd(&counters.active_rays"));
        assert!(WF_INTERSECT_WGSL.contains("fn wf_intersect"));
        assert!(WF_INTERSECT_WGSL.contains("atomicAdd(&counters.hit_count"));
        assert!(WF_SHADE_WGSL.contains("fn wf_shade"));
        assert!(WF_SHADE_WGSL.contains("atomicAdd(&counters.shadow_rays"));
        assert!(WF_SHADE_WGSL.contains("atomicAdd(&counters.next_rays"));
        assert!(WF_SHADOW_WGSL.contains("fn wf_shadow"));
        assert!(WF_SHADOW_WGSL.contains("atomicLoad(&counters.shadow_rays"));
    }

    #[test]
    fn tlas_blas_cache_reuses_blas_on_transform_change_and_updates_hits() {
        let mut scene = Scene::startup();
        let cube_idx = scene.find_object("Cube").expect("startup Cube");

        let mut cache = GpuTlasBlasCache::new();

        // First sync builds the Cube BLAS
        let stats1 = cache.sync_scene(&scene);
        assert_eq!(stats1.blas_rebuilt, 1);
        assert_eq!(stats1.blas_reused, 0);
        assert_eq!(stats1.instance_count, 1);
        assert!(cache.blas_dirty);

        // Ray along +X from x=-5 hits the unit cube [-1, 1]^3 at x=-1 (t=4.0), normal (-1, 0, 0)
        let hit1 = cache
            .intersect_world(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 100.0)
            .expect("should hit cube at origin");
        assert!((hit1.t - 4.0).abs() < 1e-3, "expected t=4.0, got {}", hit1.t);
        assert!((hit1.pos.x - (-1.0)).abs() < 1e-3);
        assert!(hit1.normal.approx_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-3));

        // Move and rotate the Cube without touching mesh geometry
        scene.objects[cube_idx].transform.location = Vec3::new(3.0, 0.0, 0.0);
        scene.objects[cube_idx].transform.rotation = Quat::from_axis_angle(Vec3::Z, 0.0);
        scene.objects[cube_idx].transform.scale = Vec3::new(2.0, 1.0, 1.0);

        let stats2 = cache.sync_scene(&scene);
        assert_eq!(stats2.blas_rebuilt, 0, "transform-only update must reuse 100% of BLASes");
        assert_eq!(stats2.blas_reused, 1);
        assert!(!cache.blas_dirty);

        // Cube now spans x in [3 - 2, 3 + 2] = [1, 5]; ray from x=-5 along +X hits at x=1 (t=6.0)
        let hit2 = cache
            .intersect_world(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 100.0)
            .expect("should hit translated/scaled cube");
        assert!((hit2.t - 6.0).abs() < 1e-3, "expected t=6.0, got {}", hit2.t);
        assert!((hit2.pos.x - 1.0).abs() < 1e-3);
        assert!(hit2.normal.approx_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-3));

        // Ray passing through old cube edge (y=0, z=0) starting at x=0 going +Y should miss now
        assert!(
            cache
                .intersect_world(Vec3::new(0.0, -5.0, 0.0), Vec3::Y, 100.0)
                .is_none(),
            "old cube location should no longer intersect"
        );

        // Mutating mesh geometry MUST trigger a BLAS rebuild
        let ObjectData::Mesh(mid) = scene.objects[cube_idx].data else {
            panic!("expected mesh");
        };
        scene.meshes[mid].positions[0].x += 0.25;
        let stats3 = cache.sync_scene(&scene);
        assert_eq!(stats3.blas_rebuilt, 1);
        assert_eq!(stats3.blas_reused, 0);
        assert!(cache.blas_dirty);
    }

    #[test]
    fn wavefront_renderer_startup_scene_produces_lit_image_and_compacts_bounces() {
        let scene = Scene::startup();
        let mut renderer = WavefrontRenderer::new();

        let (img, stats) = renderer.render(&scene, 48, 36, 4, 4);

        assert_eq!(img.width, 48);
        assert_eq!(img.height, 36);
        assert_eq!(img.pixels.len(), 48 * 36);

        // Verify valid finite pixels and that the cube is genuinely lit (brighter than dark sky)
        let mut max_lum = 0.0f32;
        let mut min_lum = f32::INFINITY;
        for px in &img.pixels {
            for &c in px {
                assert!(c.is_finite(), "pixel channel must be finite");
            }
            assert!((px[3] - 1.0).abs() < 1e-6);
            let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            max_lum = max_lum.max(lum);
            min_lum = min_lum.min(lum);
        }
        assert!(max_lum > 0.15, "expected lit cube surface, max_lum={max_lum}");
        assert!(max_lum > min_lum + 0.05, "expected contrast between lit cube and sky");

        // Verify active_rays_per_bounce decreases monotonically across bounces
        assert_eq!(stats.active_rays_per_bounce.len(), 4);
        assert_eq!(stats.active_rays_per_bounce[0], 48 * 36 * 4);
        for w in stats.active_rays_per_bounce.windows(2) {
            assert!(
                w[1] <= w[0],
                "active rays must decrease monotonically: {:?}",
                stats.active_rays_per_bounce
            );
        }
        assert!(
            stats.active_rays_per_bounce[1] < stats.active_rays_per_bounce[0],
            "sky misses must compact primary rays before bounce 1: {:?}",
            stats.active_rays_per_bounce
        );
        assert!(stats.compaction_ratio > 0.0);
        assert!(stats.total_shadow_rays > 0);
        assert_eq!(stats.cache_stats.blas_rebuilt, 1);

        // Second render on unchanged scene reuses 100% of BLASes
        let (_img2, stats2) = renderer.render(&scene, 24, 18, 2, 3);
        assert_eq!(stats2.cache_stats.blas_rebuilt, 0);
        assert_eq!(stats2.cache_stats.blas_reused, 1);
    }

    #[test]
    fn wavefront_material_sorting_maximizes_coherence() {
        let mut scene = Scene::startup();
        let mat2 = scene.add_material(Material {
            name: "RedMetal".into(),
            base_color: [0.9, 0.15, 0.1, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            ..Default::default()
        });
        let cube2 = scene.add_mesh_object("Cube2", crate::primitives::cube(1.5));
        scene.objects[cube2].transform.location = Vec3::new(2.2, 0.0, 0.0);
        scene.objects[cube2].materials.push(mat2);

        let mut renderer = WavefrontRenderer::with_config(WavefrontConfig {
            sort_by_material: true,
            ..Default::default()
        });
        let (_img, stats) = renderer.render(&scene, 32, 24, 2, 3);
        assert!(
            stats.material_coherence_ratio > 0.95,
            "material-sorted wavefront hits should have high coherence, got {}",
            stats.material_coherence_ratio
        );
    }
}
