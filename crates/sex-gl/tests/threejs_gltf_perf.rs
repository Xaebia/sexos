// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired `--release` microbenchmark suite for
//! `sex_gl::threejs_scene_graph` and `sex_gl::gltf_loader_web`.
//!
//! Compares the optimized implementations directly against embedded verbatim
//! `origin/master` baseline logic with tight cross-architecture float tolerances
//! (no host-specific float hashes).

use core::f32::consts::{FRAC_PI_4, PI};
use core::hint::black_box;
use std::time::Instant;

use sex_gl::gltf_loader_web::{
    parse_glb, trs_to_mat4, GltfAnimChannel, GltfAnimPath, GltfError, GltfInterpolation, GltfNode,
    GltfWebScene, CHUNK_TYPE_BIN, CHUNK_TYPE_JSON, GLB_CHUNK_HEADER_LEN, GLB_HEADER_LEN, GLB_MAGIC,
    GLB_VERSION,
};
use sex_gl::threejs_scene_graph::{
    blend_morph_targets, compute_csm_splits, compute_skin_matrices, pack_skin_matrices_std140,
    skin_vertex, sqrt_f32, Aabb, Bone, BoundingSphere, Camera, DepthRange, InstancedMesh, Mat4,
    MorphTarget, NodeId, PbrLight, PbrLightList, Quat, SceneError, SceneGraph, Skeleton,
    Transform3D, Vec3,
};

// ============================================================================
// Embedded Verbatim `origin/master` Baselines for Parity & Paired Benchmarks
// ============================================================================

mod baseline_scene {
    use core::cmp::Ordering;
    use core::f32::consts::LN_2;
    use sex_gl::threejs_scene_graph::{
        Aabb, BoundingSphere, Camera, CsmCascade, DepthRange, DrawItem, DrawQueue, Frustum,
        InstanceBuffer, InstanceData, Mat4, NodeId, Projection, Quat, SceneError, SceneNode,
        Transform3D, Vec3,
    };

    #[inline]
    fn fabs(x: f32) -> f32 {
        f32::from_bits(x.to_bits() & 0x7fff_ffff)
    }

    #[inline]
    fn floor_f32(x: f32) -> f32 {
        let i = x as i64;
        let f = i as f32;
        if x < f {
            f - 1.0
        } else {
            f
        }
    }

    #[inline]
    pub fn sqrt_f32_ref(x: f32) -> f32 {
        if x <= 0.0 {
            return if x == 0.0 { x } else { f32::NAN };
        }
        if !x.is_finite() {
            return x;
        }
        let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        y
    }

    fn ln_f32(x: f32) -> f32 {
        if x <= 0.0 {
            return f32::NEG_INFINITY;
        }
        if !x.is_finite() {
            return x;
        }
        let bits = x.to_bits();
        let exp_unbiased = ((bits >> 23) & 0xff) as i32 - 127;
        let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
        let t = (m - 1.0) / (m + 1.0);
        let t2 = t * t;
        let poly = 2.0
            * t
            * (1.0
                + t2 * (1.0 / 3.0
                    + t2 * (1.0 / 5.0
                        + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0))))));
        (exp_unbiased as f32) * LN_2 + poly
    }

    fn exp_f32(x: f32) -> f32 {
        if x < -87.0 {
            return 0.0;
        }
        if x > 88.0 {
            return f32::INFINITY;
        }
        let k = floor_f32(x / LN_2 + 0.5);
        let r = x - k * LN_2;
        let poly = 1.0
            + r * (1.0
                + r * (0.5
                    + r * (1.0 / 6.0
                        + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
        let ki = k as i32;
        let scale_bits = ((ki + 127).clamp(1, 254) as u32) << 23;
        poly * f32::from_bits(scale_bits)
    }

    fn pow_f32(base: f32, exp: f32) -> f32 {
        if base <= 0.0 {
            return 0.0;
        }
        if exp == 0.0 {
            return 1.0;
        }
        exp_f32(exp * ln_f32(base))
    }

    #[inline]
    fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
        if x < lo {
            lo
        } else if x > hi {
            hi
        } else {
            x
        }
    }

    #[inline]
    fn cmp_f32(a: f32, b: f32) -> Ordering {
        a.total_cmp(&b)
    }

    pub fn mat4_mul_ref(a: &Mat4, rhs: &Mat4) -> Mat4 {
        let mut out = [0.0_f32; 16];
        for c in 0..4 {
            let b0 = rhs.m[c * 4];
            let b1 = rhs.m[c * 4 + 1];
            let b2 = rhs.m[c * 4 + 2];
            let b3 = rhs.m[c * 4 + 3];
            for r in 0..4 {
                out[c * 4 + r] = a.m[r] * b0
                    + a.m[4 + r] * b1
                    + a.m[8 + r] * b2
                    + a.m[12 + r] * b3;
            }
        }
        Mat4 { m: out }
    }

    pub fn quat_normalize_ref(q: Quat) -> Quat {
        let len = sqrt_f32_ref(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if len > 1e-12 {
            let inv = 1.0 / len;
            Quat::new(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
        } else {
            Quat::IDENTITY
        }
    }

    pub fn from_trs_ref(position: Vec3, rotation: Quat, scale: Vec3) -> Mat4 {
        let q = quat_normalize_ref(rotation);
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        let (x2, y2, z2) = (x + x, y + y, z + z);
        let (xx, xy, xz) = (x * x2, x * y2, x * z2);
        let (yy, yz, zz) = (y * y2, y * z2, z * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        let (sx, sy, sz) = (scale.x, scale.y, scale.z);
        Mat4 {
            m: [
                (1.0 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0.0,
                (xy - wz) * sy, (1.0 - (xx + zz)) * sy, (yz + wx) * sy, 0.0,
                (xz + wy) * sz, (yz - wx) * sz, (1.0 - (xx + yy)) * sz, 0.0,
                position.x, position.y, position.z, 1.0,
            ],
        }
    }

    pub fn aabb_transform_ref(aabb: &Aabb, m: &Mat4) -> Aabb {
        let c = aabb.center();
        let e = aabb.half_extents();
        let new_center = m.transform_point3(c);
        let rx = fabs(m.m[0]) * e.x + fabs(m.m[4]) * e.y + fabs(m.m[8]) * e.z;
        let ry = fabs(m.m[1]) * e.x + fabs(m.m[5]) * e.y + fabs(m.m[9]) * e.z;
        let rz = fabs(m.m[2]) * e.x + fabs(m.m[6]) * e.y + fabs(m.m[10]) * e.z;
        let new_ext = Vec3::new(rx, ry, rz);
        Aabb {
            min: new_center.sub(new_ext),
            max: new_center.add(new_ext),
        }
    }

    pub fn frustum_intersects_aabb_ref(frustum: &Frustum, aabb: &Aabb) -> bool {
        for plane in &frustum.planes {
            let px = if plane.normal.x >= 0.0 { aabb.max.x } else { aabb.min.x };
            let py = if plane.normal.y >= 0.0 { aabb.max.y } else { aabb.min.y };
            let pz = if plane.normal.z >= 0.0 { aabb.max.z } else { aabb.min.z };
            if plane.signed_distance(Vec3::new(px, py, pz)) < 0.0 {
                return false;
            }
        }
        true
    }

    #[derive(Clone, Debug, Default)]
    pub struct BaselineSceneGraph {
        pub nodes: Vec<SceneNode>,
    }

    impl BaselineSceneGraph {
        pub fn new() -> Self {
            Self { nodes: Vec::new() }
        }

        pub fn add_node(&mut self, name: impl Into<String>, local: Transform3D) -> NodeId {
            let id = NodeId(self.nodes.len() as u32);
            let local_matrix = from_trs_ref(local.position, local.rotation, local.scale);
            self.nodes.push(SceneNode {
                id,
                name: name.into(),
                parent: None,
                children: Vec::new(),
                local,
                local_matrix,
                world_matrix: local_matrix,
                local_dirty: false,
                world_dirty: true,
                visible: true,
                mesh_handle: None,
                material_handle: None,
                is_transparent: false,
                render_order: 0,
                local_bounds: None,
            });
            id
        }

        pub fn add_child(
            &mut self,
            parent: NodeId,
            name: impl Into<String>,
            local: Transform3D,
        ) -> Result<NodeId, SceneError> {
            if self.nodes.get(parent.0 as usize).is_none() {
                return Err(SceneError::NodeNotFound(parent));
            }
            let child = self.add_node(name, local);
            self.nodes[child.0 as usize].parent = Some(parent);
            self.nodes[parent.0 as usize].children.push(child);
            Ok(child)
        }

        fn would_create_cycle(&self, child: NodeId, parent: NodeId) -> bool {
            let mut cursor = Some(parent);
            let mut steps = 0usize;
            let max_steps = self.nodes.len() + 1;
            while let Some(curr) = cursor {
                if curr == child {
                    return true;
                }
                steps += 1;
                if steps > max_steps {
                    return true;
                }
                cursor = self.nodes.get(curr.0 as usize).and_then(|n| n.parent);
            }
            false
        }

        pub fn set_parent(
            &mut self,
            child: NodeId,
            new_parent: Option<NodeId>,
        ) -> Result<(), SceneError> {
            if self.nodes.get(child.0 as usize).is_none() {
                return Err(SceneError::NodeNotFound(child));
            }
            if let Some(p) = new_parent {
                if self.nodes.get(p.0 as usize).is_none() {
                    return Err(SceneError::NodeNotFound(p));
                }
                if self.would_create_cycle(child, p) {
                    return Err(SceneError::CycleDetected { child, parent: p });
                }
            }
            let old_parent = self.nodes[child.0 as usize].parent;
            if old_parent == new_parent {
                return Ok(());
            }
            if let Some(op) = old_parent {
                self.nodes[op.0 as usize].children.retain(|&c| c != child);
            }
            self.nodes[child.0 as usize].parent = new_parent;
            if let Some(np) = new_parent {
                self.nodes[np.0 as usize].children.push(child);
            }
            self.mark_world_dirty_subtree(child);
            Ok(())
        }

        pub fn set_local_transform(
            &mut self,
            id: NodeId,
            local: Transform3D,
        ) -> Result<(), SceneError> {
            let node = self
                .nodes
                .get_mut(id.0 as usize)
                .ok_or(SceneError::NodeNotFound(id))?;
            node.local = local;
            node.local_dirty = true;
            self.mark_world_dirty_subtree(id);
            Ok(())
        }

        pub fn set_position(&mut self, id: NodeId, position: Vec3) -> Result<(), SceneError> {
            let mut t = self
                .nodes
                .get(id.0 as usize)
                .ok_or(SceneError::NodeNotFound(id))?
                .local;
            t.position = position;
            self.set_local_transform(id, t)
        }

        pub fn set_visible(&mut self, id: NodeId, visible: bool) -> Result<(), SceneError> {
            let node = self
                .nodes
                .get_mut(id.0 as usize)
                .ok_or(SceneError::NodeNotFound(id))?;
            node.visible = visible;
            Ok(())
        }

        pub fn attach_renderable(
            &mut self,
            id: NodeId,
            mesh_handle: u32,
            material_handle: u32,
            is_transparent: bool,
            render_order: i32,
            local_bounds: Option<Aabb>,
        ) -> Result<(), SceneError> {
            let node = self
                .nodes
                .get_mut(id.0 as usize)
                .ok_or(SceneError::NodeNotFound(id))?;
            node.mesh_handle = Some(mesh_handle);
            node.material_handle = Some(material_handle);
            node.is_transparent = is_transparent;
            node.render_order = render_order;
            node.local_bounds = local_bounds;
            Ok(())
        }

        fn mark_world_dirty_subtree(&mut self, root: NodeId) {
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                let idx = id.0 as usize;
                if self.nodes[idx].world_dirty && id != root {
                    continue;
                }
                self.nodes[idx].world_dirty = true;
                for &child in &self.nodes[idx].children {
                    stack.push(child);
                }
            }
        }

        pub fn update_world_matrices(&mut self) -> usize {
            let mut updated = 0usize;
            let mut stack: Vec<(NodeId, bool)> = Vec::new();
            for i in 0..self.nodes.len() {
                if self.nodes[i].parent.is_none() {
                    stack.push((NodeId(i as u32), false));
                }
            }
            while let Some((id, parent_was_updated)) = stack.pop() {
                let idx = id.0 as usize;
                let local_dirty = self.nodes[idx].local_dirty;
                if local_dirty {
                    let loc = self.nodes[idx].local;
                    self.nodes[idx].local_matrix = from_trs_ref(loc.position, loc.rotation, loc.scale);
                    self.nodes[idx].local_dirty = false;
                }
                let needs_world = self.nodes[idx].world_dirty || local_dirty || parent_was_updated;
                if needs_world {
                    let local_m = self.nodes[idx].local_matrix;
                    let world_m = match self.nodes[idx].parent {
                        Some(pid) => mat4_mul_ref(&self.nodes[pid.0 as usize].world_matrix, &local_m),
                        None => local_m,
                    };
                    self.nodes[idx].world_matrix = world_m;
                    self.nodes[idx].world_dirty = false;
                    updated += 1;
                }
                let children_len = self.nodes[idx].children.len();
                for c_idx in (0..children_len).rev() {
                    let child = self.nodes[idx].children[c_idx];
                    stack.push((child, needs_world));
                }
            }
            updated
        }

        pub fn build_draw_queue(&mut self, camera: &Camera) -> DrawQueue {
            self.update_world_matrices();
            let frustum = camera.frustum();
            let mut opaque = Vec::new();
            let mut transparent = Vec::new();
            let mut culled_count = 0usize;

            let mut effective_visible = vec![false; self.nodes.len()];
            let mut stack: Vec<(NodeId, bool)> = Vec::new();
            for i in 0..self.nodes.len() {
                if self.nodes[i].parent.is_none() {
                    stack.push((NodeId(i as u32), true));
                }
            }
            while let Some((id, parent_vis)) = stack.pop() {
                let idx = id.0 as usize;
                let vis = parent_vis && self.nodes[idx].visible;
                effective_visible[idx] = vis;
                for &child in &self.nodes[idx].children {
                    stack.push((child, vis));
                }
            }

            for (idx, node) in self.nodes.iter().enumerate() {
                let (Some(mesh_handle), Some(material_handle)) =
                    (node.mesh_handle, node.material_handle)
                else {
                    continue;
                };
                if !effective_visible[idx] {
                    culled_count += 1;
                    continue;
                }
                let in_frustum = match node.local_bounds {
                    Some(aabb) => {
                        let world_aabb = aabb_transform_ref(&aabb, &node.world_matrix);
                        frustum_intersects_aabb_ref(&frustum, &world_aabb)
                    }
                    None => {
                        let pos = node.world_matrix.translation();
                        frustum.contains_point(pos)
                    }
                };
                if !in_frustum {
                    culled_count += 1;
                    continue;
                }
                let world_center = match node.local_bounds {
                    Some(aabb) => aabb_transform_ref(&aabb, &node.world_matrix).center(),
                    None => node.world_matrix.translation(),
                };
                let distance_sq = world_center.distance_sq(camera.position);
                let item = DrawItem {
                    node_id: node.id,
                    mesh_handle,
                    material_handle,
                    render_order: node.render_order,
                    distance_sq,
                    world_matrix: node.world_matrix,
                    is_transparent: node.is_transparent,
                };
                if node.is_transparent {
                    transparent.push(item);
                } else {
                    opaque.push(item);
                }
            }

            opaque.sort_by(|a, b| {
                a.render_order
                    .cmp(&b.render_order)
                    .then_with(|| cmp_f32(a.distance_sq, b.distance_sq))
                    .then_with(|| a.material_handle.cmp(&b.material_handle))
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });
            transparent.sort_by(|a, b| {
                a.render_order
                    .cmp(&b.render_order)
                    .then_with(|| cmp_f32(b.distance_sq, a.distance_sq))
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });

            DrawQueue {
                opaque,
                transparent,
                culled_count,
            }
        }
    }

    pub fn pack_culled_ref(
        local_bounds: Aabb,
        instances: &[InstanceData],
        parent_world: &Mat4,
        frustum: &Frustum,
    ) -> InstanceBuffer {
        let mut data = Vec::with_capacity(instances.len() * InstanceBuffer::FLOATS_PER_INSTANCE);
        let mut visible_count = 0usize;
        let mut culled_count = 0usize;
        for inst in instances {
            if !inst.visible {
                culled_count += 1;
                continue;
            }
            let local = from_trs_ref(
                inst.transform.position,
                inst.transform.rotation,
                inst.transform.scale,
            );
            let world = mat4_mul_ref(parent_world, &local);
            let world_aabb = aabb_transform_ref(&local_bounds, &world);
            if !frustum_intersects_aabb_ref(frustum, &world_aabb) {
                culled_count += 1;
                continue;
            }
            data.extend_from_slice(&world.m);
            data.extend_from_slice(&inst.color);
            visible_count += 1;
        }
        InstanceBuffer {
            data,
            visible_count,
            culled_count,
        }
    }

    pub fn compute_csm_splits_ref(
        camera: &Camera,
        light_direction: Vec3,
        lambda: f32,
        z_padding: f32,
    ) -> [CsmCascade; 4] {
        let (cam_near, cam_far) = camera.near_far();
        let near = if cam_near > 1e-4 { cam_near } else { 1e-4 };
        let far = if cam_far > near + 1e-3 {
            cam_far
        } else {
            near + 1.0
        };
        let l = clamp_f32(lambda, 0.0, 1.0);
        let ratio = far / near;

        let mut splits = [0.0_f32; 5];
        splits[0] = near;
        for i in 1..4 {
            let p = (i as f32) / 4.0;
            let c_log = near * pow_f32(ratio, p);
            let c_uni = near + (far - near) * p;
            splits[i] = l * c_log + (1.0 - l) * c_uni;
        }
        splits[4] = far;

        let light_dir = light_direction.normalize();
        let light_dir = if light_dir.length_sq() > 1e-6 {
            light_dir
        } else {
            Vec3::new(0.0, -1.0, 0.0)
        };
        let up = if fabs(light_dir.y) > 0.95 {
            Vec3::Z
        } else {
            Vec3::Y
        };

        let view = camera.view_matrix();
        let (ndc_near, ndc_far) = match camera.depth_range {
            DepthRange::OpenGl => (-1.0_f32, 1.0_f32),
            DepthRange::WebGpu => (0.0_f32, 1.0_f32),
        };

        let mut cascades = [CsmCascade {
            split_near: near,
            split_far: far,
            light_view: Mat4::IDENTITY,
            light_proj: Mat4::IDENTITY,
            light_view_proj: Mat4::IDENTITY,
        }; 4];

        for c in 0..4 {
            let s_near = splits[c];
            let s_far = splits[c + 1];
            let sub_proj = match (camera.projection, camera.depth_range) {
                (Projection::Perspective { fov_y_radians, aspect, .. }, DepthRange::OpenGl) => {
                    Mat4::perspective_rh_gl(fov_y_radians, aspect, s_near, s_far)
                }
                (Projection::Perspective { fov_y_radians, aspect, .. }, DepthRange::WebGpu) => {
                    Mat4::perspective_rh_wgpu(fov_y_radians, aspect, s_near, s_far)
                }
                (Projection::Orthographic { left, right, bottom, top, .. }, DepthRange::OpenGl) => {
                    Mat4::orthographic_rh_gl(left, right, bottom, top, s_near, s_far)
                }
                (Projection::Orthographic { left, right, bottom, top, .. }, DepthRange::WebGpu) => {
                    Mat4::orthographic_rh_wgpu(left, right, bottom, top, s_near, s_far)
                }
            };
            let inv_vp = mat4_mul_ref(&sub_proj, &view)
                .inverse()
                .unwrap_or(Mat4::IDENTITY);
            let mut corners = [Vec3::ZERO; 8];
            let mut center = Vec3::ZERO;
            let mut k = 0usize;
            for &z in &[ndc_near, ndc_far] {
                for &y in &[-1.0_f32, 1.0_f32] {
                    for &x in &[-1.0_f32, 1.0_f32] {
                        let wp = inv_vp.transform_point3(Vec3::new(x, y, z));
                        corners[k] = wp;
                        center = center.add(wp);
                        k += 1;
                    }
                }
            }
            center = center.scale(1.0 / 8.0);
            let light_eye = center.sub(light_dir.scale(1.0));
            let light_view = Mat4::look_at_rh(light_eye, center, up);

            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            for &corner in &corners {
                let ls = light_view.transform_point3(corner);
                min_x = min_x.min(ls.x);
                max_x = max_x.max(ls.x);
                min_y = min_y.min(ls.y);
                max_y = max_y.max(ls.y);
                min_z = min_z.min(ls.z);
                max_z = max_z.max(ls.z);
            }
            let pad = if z_padding > 0.0 { z_padding } else { 0.0 };
            let ortho_near = -max_z - pad;
            let ortho_far = -min_z + pad;
            let light_proj = match camera.depth_range {
                DepthRange::OpenGl => {
                    Mat4::orthographic_rh_gl(min_x, max_x, min_y, max_y, ortho_near, ortho_far)
                }
                DepthRange::WebGpu => {
                    Mat4::orthographic_rh_wgpu(min_x, max_x, min_y, max_y, ortho_near, ortho_far)
                }
            };
            let light_view_proj = mat4_mul_ref(&light_proj, &light_view);
            cascades[c] = CsmCascade {
                split_near: s_near,
                split_far: s_far,
                light_view,
                light_proj,
                light_view_proj,
            };
        }
        cascades
    }

    pub fn sphere_transform_ref(s: &BoundingSphere, m: &Mat4) -> BoundingSphere {
        let sx = sqrt_f32_ref(m.m[0] * m.m[0] + m.m[1] * m.m[1] + m.m[2] * m.m[2]);
        let sy = sqrt_f32_ref(m.m[4] * m.m[4] + m.m[5] * m.m[5] + m.m[6] * m.m[6]);
        let sz = sqrt_f32_ref(m.m[8] * m.m[8] + m.m[9] * m.m[9] + m.m[10] * m.m[10]);
        let max_s = if sx >= sy && sx >= sz {
            sx
        } else if sy >= sz {
            sy
        } else {
            sz
        };
        BoundingSphere {
            center: m.transform_point3(s.center),
            radius: s.radius * max_s,
        }
    }
}

mod baseline_gltf {
    use sex_gl::canvas_gl_bridge::ThreeJsVertex;
    use sex_gl::gltf_loader_web::{
        GltfAlphaMode, GltfAnimChannel, GltfAnimPath, GltfError, GltfInterpolation, GltfMesh,
        GltfNode, GltfPbrMaterial, GltfPrimitive, GltfSkin, GltfThreeJsRenderable, GltfWebScene,
        CHUNK_TYPE_BIN, CHUNK_TYPE_JSON, GLB_CHUNK_HEADER_LEN, GLB_HEADER_LEN, GLB_MAGIC,
        GLB_VERSION,
    };
    use sex_gl::threejs_materials::{cross3, mat4_identity, mat4_mul, normalize3, sub3};
    use sex_gl::webxr_stereo::quat_normalize;

    const MAX_JSON_DEPTH: usize = 64;
    const COMP_I8: u32 = 5120;
    const COMP_U8: u32 = 5121;
    const COMP_I16: u32 = 5122;
    const COMP_U16: u32 = 5123;
    const COMP_U32: u32 = 5125;
    const COMP_F32: u32 = 5126;

    #[derive(Clone, Debug)]
    enum JsonValue {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<JsonValue>),
        Object(Vec<(String, JsonValue)>),
    }

    impl JsonValue {
        fn get(&self, key: &str) -> Option<&JsonValue> {
            if let JsonValue::Object(entries) = self {
                for (k, v) in entries {
                    if k == key {
                        return Some(v);
                    }
                }
            }
            None
        }
        fn as_array(&self) -> Option<&[JsonValue]> {
            match self {
                JsonValue::Array(a) => Some(a),
                _ => None,
            }
        }
        fn as_str(&self) -> Option<&str> {
            match self {
                JsonValue::String(s) => Some(s.as_str()),
                _ => None,
            }
        }
        fn as_f64(&self) -> Option<f64> {
            match self {
                JsonValue::Number(n) => Some(*n),
                _ => None,
            }
        }
        fn as_f32(&self) -> Option<f32> {
            self.as_f64().map(|n| n as f32)
        }
        fn as_u32(&self) -> Option<u32> {
            self.as_f64().and_then(|n| {
                if n.is_finite() && n >= 0.0 && n <= u32::MAX as f64 {
                    Some(n as u32)
                } else {
                    None
                }
            })
        }
        fn as_usize(&self) -> Option<usize> {
            self.as_f64().and_then(|n| {
                if n.is_finite() && n >= 0.0 && n <= usize::MAX as f64 {
                    Some(n as usize)
                } else {
                    None
                }
            })
        }
        fn as_bool(&self) -> Option<bool> {
            match self {
                JsonValue::Bool(b) => Some(*b),
                _ => None,
            }
        }
    }

    struct JsonParser<'a> {
        src: &'a [u8],
        pos: usize,
        depth: usize,
    }

    impl<'a> JsonParser<'a> {
        fn new(input: &'a str) -> Self {
            Self {
                src: input.as_bytes(),
                pos: 0,
                depth: 0,
            }
        }
        fn skip_ws(&mut self) {
            while self.pos < self.src.len() {
                match self.src[self.pos] {
                    b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                    _ => break,
                }
            }
        }
        fn peek(&self) -> Option<u8> {
            self.src.get(self.pos).copied()
        }
        fn parse_root(&mut self) -> Result<JsonValue, GltfError> {
            self.skip_ws();
            let val = self.parse_value()?;
            self.skip_ws();
            if self.pos != self.src.len() {
                return Err(GltfError::JsonSyntaxError("trailing characters"));
            }
            Ok(val)
        }
        fn parse_value(&mut self) -> Result<JsonValue, GltfError> {
            self.skip_ws();
            let b = self
                .peek()
                .ok_or(GltfError::JsonSyntaxError("unexpected EOF"))?;
            match b {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string().map(JsonValue::String),
                b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
                b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
                b'n' => self.parse_literal(b"null", JsonValue::Null),
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => Err(GltfError::JsonSyntaxError("unexpected token")),
            }
        }
        fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, GltfError> {
            if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(GltfError::JsonSyntaxError("invalid literal"))
            }
        }
        fn parse_object(&mut self) -> Result<JsonValue, GltfError> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err(GltfError::TooDeepNesting);
            }
            self.pos += 1;
            self.skip_ws();
            let mut entries = Vec::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(GltfError::JsonSyntaxError("expected object key"));
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(GltfError::JsonSyntaxError("expected ':'"));
                }
                self.pos += 1;
                let val = self.parse_value()?;
                entries.push((key, val));
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(JsonValue::Object(entries));
                    }
                    _ => return Err(GltfError::JsonSyntaxError("expected ',' or '}'")),
                }
            }
        }
        fn parse_array(&mut self) -> Result<JsonValue, GltfError> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err(GltfError::TooDeepNesting);
            }
            self.pos += 1;
            self.skip_ws();
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                let val = self.parse_value()?;
                items.push(val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(JsonValue::Array(items));
                    }
                    _ => return Err(GltfError::JsonSyntaxError("expected ',' or ']'")),
                }
            }
        }
        fn parse_string(&mut self) -> Result<String, GltfError> {
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.src.len() {
                let b = self.src[self.pos];
                self.pos += 1;
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        if self.pos >= self.src.len() {
                            return Err(GltfError::JsonSyntaxError("unterminated escape"));
                        }
                        let esc = self.src[self.pos];
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000C}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                if self.pos + 4 > self.src.len() {
                                    return Err(GltfError::JsonSyntaxError(
                                        "truncated unicode escape",
                                    ));
                                }
                                let hex = core::str::from_utf8(&self.src[self.pos..self.pos + 4])
                                    .map_err(|_| GltfError::JsonSyntaxError("bad unicode escape"))?;
                                let code = u32::from_str_radix(hex, 16)
                                    .map_err(|_| GltfError::JsonSyntaxError("bad unicode hex"))?;
                                self.pos += 4;
                                out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                            }
                            _ => return Err(GltfError::JsonSyntaxError("unknown escape")),
                        }
                    }
                    0x00..=0x1F => {
                        return Err(GltfError::JsonSyntaxError("unescaped control char"))
                    }
                    _ if b < 0x80 => out.push(b as char),
                    _ => {
                        let start = self.pos - 1;
                        while self.pos < self.src.len() && (self.src[self.pos] & 0xC0) == 0x80 {
                            self.pos += 1;
                        }
                        let s = core::str::from_utf8(&self.src[start..self.pos])
                            .map_err(|_| GltfError::InvalidJsonUtf8)?;
                        out.push_str(s);
                    }
                }
            }
            Err(GltfError::JsonSyntaxError("unterminated string"))
        }
        fn parse_number(&mut self) -> Result<JsonValue, GltfError> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            let digit_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == digit_start {
                return Err(GltfError::JsonSyntaxError("expected digit"));
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                let frac_start = self.pos;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
                if self.pos == frac_start {
                    return Err(GltfError::JsonSyntaxError("expected fraction digit"));
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                let exp_start = self.pos;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
                if self.pos == exp_start {
                    return Err(GltfError::JsonSyntaxError("expected exponent digit"));
                }
            }
            let s = core::str::from_utf8(&self.src[start..self.pos])
                .map_err(|_| GltfError::JsonSyntaxError("bad number"))?;
            let num = s
                .parse::<f64>()
                .map_err(|_| GltfError::JsonSyntaxError("invalid float"))?;
            if !num.is_finite() {
                return Err(GltfError::JsonSyntaxError("non-finite number"));
            }
            Ok(JsonValue::Number(num))
        }
    }

    #[derive(Clone, Copy)]
    struct BufferViewDesc {
        byte_offset: usize,
        byte_length: usize,
        byte_stride: Option<usize>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AccessorType {
        Scalar,
        Vec2,
        Vec3,
        Vec4,
        Mat4,
    }
    impl AccessorType {
        fn from_str(s: &str) -> Result<Self, GltfError> {
            match s {
                "SCALAR" => Ok(Self::Scalar),
                "VEC2" => Ok(Self::Vec2),
                "VEC3" => Ok(Self::Vec3),
                "VEC4" => Ok(Self::Vec4),
                "MAT4" => Ok(Self::Mat4),
                _ => Err(GltfError::UnsupportedAccessorType),
            }
        }
        const fn num_components(self) -> usize {
            match self {
                Self::Scalar => 1,
                Self::Vec2 => 2,
                Self::Vec3 => 3,
                Self::Vec4 => 4,
                Self::Mat4 => 16,
            }
        }
    }

    #[derive(Clone, Copy)]
    struct AccessorDesc {
        buffer_view: Option<usize>,
        byte_offset: usize,
        component_type: u32,
        count: usize,
        ty: AccessorType,
        normalized: bool,
    }

    fn component_byte_size(c: u32) -> Result<usize, GltfError> {
        match c {
            COMP_I8 | COMP_U8 => Ok(1),
            COMP_I16 | COMP_U16 => Ok(2),
            COMP_U32 | COMP_F32 => Ok(4),
            other => Err(GltfError::UnsupportedComponentType(other)),
        }
    }

    fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
        let slice = bytes.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_le_f32(bytes: &[u8], off: usize) -> f32 {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    }

    fn read_component_as_f32(bytes: &[u8], off: usize, comp: u32, normalized: bool) -> f32 {
        match comp {
            COMP_F32 => read_le_f32(bytes, off),
            COMP_U8 => {
                let v = bytes[off] as f32;
                if normalized { v / 255.0 } else { v }
            }
            COMP_I8 => {
                let v = (bytes[off] as i8) as f32;
                if normalized { (v / 127.0).max(-1.0) } else { v }
            }
            COMP_U16 => {
                let v = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32;
                if normalized { v / 65535.0 } else { v }
            }
            COMP_I16 => {
                let v = i16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32;
                if normalized { (v / 32767.0).max(-1.0) } else { v }
            }
            COMP_U32 => u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]) as f32,
            _ => 0.0,
        }
    }

    fn compute_flat_normals_ref(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
        let mut normals = vec![[0.0f32; 3]; positions.len()];
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                let e1 = sub3(positions[i1], positions[i0]);
                let e2 = sub3(positions[i2], positions[i0]);
                let n = cross3(e1, e2);
                for &idx in &[i0, i1, i2] {
                    normals[idx][0] += n[0];
                    normals[idx][1] += n[1];
                    normals[idx][2] += n[2];
                }
            }
        }
        for n in &mut normals {
            let norm = normalize3(*n);
            *n = if norm == [0.0, 0.0, 0.0] {
                [0.0, 1.0, 0.0]
            } else {
                norm
            };
        }
        normals
    }

    struct BinaryContext<'a> {
        bin: Option<&'a [u8]>,
        buffer_views: Vec<BufferViewDesc>,
        accessors: Vec<AccessorDesc>,
    }

    impl<'a> BinaryContext<'a> {
        fn resolve_accessor_slice(
            &self,
            acc_idx: usize,
            expected_ty: AccessorType,
        ) -> Result<(&'a [u8], usize, usize, AccessorDesc), GltfError> {
            let acc = *self
                .accessors
                .get(acc_idx)
                .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
            if acc.ty != expected_ty {
                return Err(GltfError::UnsupportedAccessorType);
            }
            let comp_size = component_byte_size(acc.component_type)?;
            let elem_size = comp_size
                .checked_mul(acc.ty.num_components())
                .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
            let bv_idx = acc
                .buffer_view
                .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
            let bv = *self
                .buffer_views
                .get(bv_idx)
                .ok_or(GltfError::BufferViewOutOfBounds { index: bv_idx })?;
            let bin = self.bin.ok_or(GltfError::MissingBinChunk)?;
            let bv_end = bv
                .byte_offset
                .checked_add(bv.byte_length)
                .ok_or(GltfError::BufferViewOutOfBounds { index: bv_idx })?;
            if bv_end > bin.len() {
                return Err(GltfError::BufferViewOutOfBounds { index: bv_idx });
            }
            let stride = bv.byte_stride.unwrap_or(elem_size);
            if stride < elem_size {
                return Err(GltfError::BufferViewOutOfBounds { index: bv_idx });
            }
            if acc.count > 0 {
                let last_elem_off = (acc.count - 1)
                    .checked_mul(stride)
                    .and_then(|o| o.checked_add(acc.byte_offset))
                    .and_then(|o| o.checked_add(elem_size))
                    .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
                if last_elem_off > bv.byte_length {
                    return Err(GltfError::AccessorOutOfBounds { index: acc_idx });
                }
            }
            Ok((&bin[bv.byte_offset..bv_end], acc.byte_offset, stride, acc))
        }

        fn read_scalar_f32(&self, acc_idx: usize) -> Result<Vec<f32>, GltfError> {
            let (slice, base_off, stride, acc) =
                self.resolve_accessor_slice(acc_idx, AccessorType::Scalar)?;
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                out.push(read_component_as_f32(
                    slice,
                    base_off + i * stride,
                    acc.component_type,
                    acc.normalized,
                ));
            }
            Ok(out)
        }

        fn read_vec2_f32(&self, acc_idx: usize) -> Result<Vec<[f32; 2]>, GltfError> {
            let (slice, base_off, stride, acc) =
                self.resolve_accessor_slice(acc_idx, AccessorType::Vec2)?;
            let cs = component_byte_size(acc.component_type)?;
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = base_off + i * stride;
                out.push([
                    read_component_as_f32(slice, off, acc.component_type, acc.normalized),
                    read_component_as_f32(slice, off + cs, acc.component_type, acc.normalized),
                ]);
            }
            Ok(out)
        }

        fn read_vec3_f32(&self, acc_idx: usize) -> Result<Vec<[f32; 3]>, GltfError> {
            let (slice, base_off, stride, acc) =
                self.resolve_accessor_slice(acc_idx, AccessorType::Vec3)?;
            let cs = component_byte_size(acc.component_type)?;
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = base_off + i * stride;
                out.push([
                    read_component_as_f32(slice, off, acc.component_type, acc.normalized),
                    read_component_as_f32(slice, off + cs, acc.component_type, acc.normalized),
                    read_component_as_f32(slice, off + 2 * cs, acc.component_type, acc.normalized),
                ]);
            }
            Ok(out)
        }

        fn read_flat_f32(&self, acc_idx: usize) -> Result<Vec<f32>, GltfError> {
            let acc = *self
                .accessors
                .get(acc_idx)
                .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
            let (slice, base_off, stride, acc) = self.resolve_accessor_slice(acc_idx, acc.ty)?;
            let cs = component_byte_size(acc.component_type)?;
            let comps = acc.ty.num_components();
            let mut out = Vec::with_capacity(acc.count * comps);
            for i in 0..acc.count {
                let off = base_off + i * stride;
                for c in 0..comps {
                    out.push(read_component_as_f32(
                        slice,
                        off + c * cs,
                        acc.component_type,
                        acc.normalized,
                    ));
                }
            }
            Ok(out)
        }

        fn read_indices_u32(&self, acc_idx: usize) -> Result<Vec<u32>, GltfError> {
            let (slice, base_off, stride, acc) =
                self.resolve_accessor_slice(acc_idx, AccessorType::Scalar)?;
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = base_off + i * stride;
                let idx = match acc.component_type {
                    COMP_U8 => slice[off] as u32,
                    COMP_U16 => u16::from_le_bytes([slice[off], slice[off + 1]]) as u32,
                    COMP_U32 => u32::from_le_bytes([
                        slice[off],
                        slice[off + 1],
                        slice[off + 2],
                        slice[off + 3],
                    ]),
                    other => return Err(GltfError::UnsupportedComponentType(other)),
                };
                out.push(idx);
            }
            Ok(out)
        }

        fn read_mat4_f32(&self, acc_idx: usize) -> Result<Vec<[[f32; 4]; 4]>, GltfError> {
            let (slice, base_off, stride, acc) =
                self.resolve_accessor_slice(acc_idx, AccessorType::Mat4)?;
            if acc.component_type != COMP_F32 {
                return Err(GltfError::UnsupportedComponentType(acc.component_type));
            }
            let mut out = Vec::with_capacity(acc.count);
            for i in 0..acc.count {
                let off = base_off + i * stride;
                let mut m = [[0.0f32; 4]; 4];
                for col in 0..4 {
                    for row in 0..4 {
                        m[col][row] = read_le_f32(slice, off + (col * 4 + row) * 4);
                    }
                }
                out.push(m);
            }
            Ok(out)
        }
    }

    fn parse_f32_array<const N: usize>(val: &JsonValue) -> Option<[f32; N]> {
        let arr = val.as_array()?;
        if arr.len() < N {
            return None;
        }
        let mut out = [0.0f32; N];
        for i in 0..N {
            out[i] = arr[i].as_f32()?;
        }
        Some(out)
    }

    pub fn parse_glb_ref(bytes: &[u8]) -> Result<GltfWebScene, GltfError> {
        if bytes.len() < GLB_HEADER_LEN {
            return Err(GltfError::TooShort);
        }
        let magic = read_le_u32(bytes, 0).ok_or(GltfError::TooShort)?;
        if magic != GLB_MAGIC {
            return Err(GltfError::InvalidMagic(magic));
        }
        let version = read_le_u32(bytes, 4).ok_or(GltfError::TooShort)?;
        if version != GLB_VERSION {
            return Err(GltfError::UnsupportedVersion(version));
        }
        let declared_len = read_le_u32(bytes, 8).ok_or(GltfError::TooShort)? as usize;
        if declared_len < GLB_HEADER_LEN || declared_len > bytes.len() {
            return Err(GltfError::DeclaredLengthMismatch {
                declared: declared_len,
                actual: bytes.len(),
            });
        }
        let container = &bytes[..declared_len];
        let mut cursor = GLB_HEADER_LEN;
        let json_hdr_end = cursor
            .checked_add(GLB_CHUNK_HEADER_LEN)
            .ok_or(GltfError::TruncatedChunk)?;
        if json_hdr_end > container.len() {
            return Err(GltfError::MissingJsonChunk);
        }
        let json_len = read_le_u32(container, cursor).ok_or(GltfError::TruncatedChunk)? as usize;
        let json_type = read_le_u32(container, cursor + 4).ok_or(GltfError::TruncatedChunk)?;
        if json_type != CHUNK_TYPE_JSON {
            return Err(GltfError::MissingJsonChunk);
        }
        let json_end = json_hdr_end
            .checked_add(json_len)
            .ok_or(GltfError::TruncatedChunk)?;
        if json_end > container.len() {
            return Err(GltfError::TruncatedChunk);
        }
        let json_bytes = &container[json_hdr_end..json_end];
        cursor = json_end;

        let mut bin_chunk: Option<&[u8]> = None;
        while cursor < container.len() {
            let hdr_end = cursor
                .checked_add(GLB_CHUNK_HEADER_LEN)
                .ok_or(GltfError::TruncatedChunk)?;
            if hdr_end > container.len() {
                return Err(GltfError::TruncatedChunk);
            }
            let chunk_len =
                read_le_u32(container, cursor).ok_or(GltfError::TruncatedChunk)? as usize;
            let chunk_type =
                read_le_u32(container, cursor + 4).ok_or(GltfError::TruncatedChunk)?;
            let payload_end = hdr_end
                .checked_add(chunk_len)
                .ok_or(GltfError::TruncatedChunk)?;
            if payload_end > container.len() {
                return Err(GltfError::TruncatedChunk);
            }
            if chunk_type == CHUNK_TYPE_BIN && bin_chunk.is_none() {
                bin_chunk = Some(&container[hdr_end..payload_end]);
            }
            cursor = payload_end;
        }

        let json_str = core::str::from_utf8(json_bytes)
            .map_err(|_| GltfError::InvalidJsonUtf8)?
            .trim_end_matches(|c| c == ' ' || c == '\0');
        let root = JsonParser::new(json_str).parse_root()?;

        let asset = root
            .get("asset")
            .ok_or(GltfError::JsonSyntaxError("missing asset object"))?;
        let asset_version = asset
            .get("version")
            .and_then(JsonValue::as_str)
            .ok_or(GltfError::JsonSyntaxError("missing asset.version"))?
            .to_string();
        let generator = asset
            .get("generator")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string);

        let mut buffer_views = Vec::new();
        if let Some(arr) = root.get("bufferViews").and_then(JsonValue::as_array) {
            for bv in arr {
                let byte_offset = bv
                    .get("byteOffset")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0);
                let byte_length = bv
                    .get("byteLength")
                    .and_then(JsonValue::as_usize)
                    .ok_or(GltfError::JsonSyntaxError("bufferView missing byteLength"))?;
                let byte_stride = bv.get("byteStride").and_then(JsonValue::as_usize);
                buffer_views.push(BufferViewDesc {
                    byte_offset,
                    byte_length,
                    byte_stride,
                });
            }
        }

        let mut accessors = Vec::new();
        if let Some(arr) = root.get("accessors").and_then(JsonValue::as_array) {
            for acc in arr {
                let buffer_view = acc.get("bufferView").and_then(JsonValue::as_usize);
                let byte_offset = acc
                    .get("byteOffset")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0);
                let component_type = acc
                    .get("componentType")
                    .and_then(JsonValue::as_u32)
                    .ok_or(GltfError::JsonSyntaxError("accessor missing componentType"))?;
                let count = acc
                    .get("count")
                    .and_then(JsonValue::as_usize)
                    .ok_or(GltfError::JsonSyntaxError("accessor missing count"))?;
                let ty_str = acc
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .ok_or(GltfError::JsonSyntaxError("accessor missing type"))?;
                let ty = AccessorType::from_str(ty_str)?;
                let normalized = acc
                    .get("normalized")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                accessors.push(AccessorDesc {
                    buffer_view,
                    byte_offset,
                    component_type,
                    count,
                    ty,
                    normalized,
                });
            }
        }

        let bin_ctx = BinaryContext {
            bin: bin_chunk,
            buffer_views,
            accessors,
        };

        let mut materials = Vec::new();
        if let Some(arr) = root.get("materials").and_then(JsonValue::as_array) {
            for mat in arr {
                let mut m = GltfPbrMaterial {
                    name: mat
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                    ..GltfPbrMaterial::default()
                };
                if let Some(pbr) = mat.get("pbrMetallicRoughness") {
                    if let Some(bc) = pbr.get("baseColorFactor").and_then(parse_f32_array::<4>) {
                        m.base_color_factor = bc;
                    }
                    if let Some(mf) = pbr.get("metallicFactor").and_then(JsonValue::as_f32) {
                        m.metallic_factor = mf;
                    }
                    if let Some(rf) = pbr.get("roughnessFactor").and_then(JsonValue::as_f32) {
                        m.roughness_factor = rf;
                    }
                }
                if let Some(em) = mat.get("emissiveFactor").and_then(parse_f32_array::<3>) {
                    m.emissive_factor = em;
                }
                if let Some(mode) = mat.get("alphaMode").and_then(JsonValue::as_str) {
                    m.alpha_mode = match mode {
                        "MASK" => GltfAlphaMode::Mask,
                        "BLEND" => GltfAlphaMode::Blend,
                        _ => GltfAlphaMode::Opaque,
                    };
                }
                if let Some(cutoff) = mat.get("alphaCutoff").and_then(JsonValue::as_f32) {
                    m.alpha_cutoff = cutoff;
                }
                if let Some(ds) = mat.get("doubleSided").and_then(JsonValue::as_bool) {
                    m.double_sided = ds;
                }
                materials.push(m);
            }
        }

        let mut meshes = Vec::new();
        if let Some(arr) = root.get("meshes").and_then(JsonValue::as_array) {
            for mesh_val in arr {
                let name = mesh_val
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let mut primitives = Vec::new();
                if let Some(prims) = mesh_val.get("primitives").and_then(JsonValue::as_array) {
                    for prim_val in prims {
                        let attrs = prim_val
                            .get("attributes")
                            .ok_or(GltfError::JsonSyntaxError("primitive missing attributes"))?;
                        let positions = if let Some(pos_idx) =
                            attrs.get("POSITION").and_then(JsonValue::as_usize)
                        {
                            bin_ctx.read_vec3_f32(pos_idx)?
                        } else {
                            Vec::new()
                        };
                        let indices = if let Some(idx_acc) =
                            prim_val.get("indices").and_then(JsonValue::as_usize)
                        {
                            bin_ctx.read_indices_u32(idx_acc)?
                        } else {
                            (0..positions.len() as u32).collect()
                        };
                        let normals = if let Some(norm_idx) =
                            attrs.get("NORMAL").and_then(JsonValue::as_usize)
                        {
                            bin_ctx.read_vec3_f32(norm_idx)?
                        } else {
                            compute_flat_normals_ref(&positions, &indices)
                        };
                        let uvs = if let Some(uv_idx) =
                            attrs.get("TEXCOORD_0").and_then(JsonValue::as_usize)
                        {
                            bin_ctx.read_vec2_f32(uv_idx)?
                        } else {
                            Vec::new()
                        };
                        let material_index =
                            prim_val.get("material").and_then(JsonValue::as_usize);
                        primitives.push(GltfPrimitive {
                            positions,
                            normals,
                            uvs,
                            indices,
                            material_index,
                        });
                    }
                }
                meshes.push(GltfMesh { name, primitives });
            }
        }

        let mut nodes = Vec::new();
        if let Some(arr) = root.get("nodes").and_then(JsonValue::as_array) {
            for node_val in arr {
                let mut node = GltfNode {
                    name: node_val
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string(),
                    mesh: node_val.get("mesh").and_then(JsonValue::as_usize),
                    skin: node_val.get("skin").and_then(JsonValue::as_usize),
                    ..GltfNode::default()
                };
                if let Some(ch_arr) = node_val.get("children").and_then(JsonValue::as_array) {
                    for ch in ch_arr {
                        if let Some(idx) = ch.as_usize() {
                            node.children.push(idx);
                        }
                    }
                }
                if let Some(t) = node_val.get("translation").and_then(parse_f32_array::<3>) {
                    node.translation = t;
                }
                if let Some(r) = node_val.get("rotation").and_then(parse_f32_array::<4>) {
                    node.rotation = quat_normalize(r);
                }
                if let Some(s) = node_val.get("scale").and_then(parse_f32_array::<3>) {
                    node.scale = s;
                }
                if let Some(m16) = node_val.get("matrix").and_then(parse_f32_array::<16>) {
                    node.matrix = Some([
                        [m16[0], m16[1], m16[2], m16[3]],
                        [m16[4], m16[5], m16[6], m16[7]],
                        [m16[8], m16[9], m16[10], m16[11]],
                        [m16[12], m16[13], m16[14], m16[15]],
                    ]);
                }
                nodes.push(node);
            }
        }

        let node_count = nodes.len();
        let mut child_links: Vec<(usize, usize)> = Vec::new();
        for (p_idx, node) in nodes.iter().enumerate() {
            for &c_idx in &node.children {
                if c_idx >= node_count || c_idx == p_idx {
                    return Err(GltfError::InvalidHierarchy);
                }
                child_links.push((p_idx, c_idx));
            }
        }
        for (p_idx, c_idx) in child_links {
            if nodes[c_idx].parent.is_some() {
                return Err(GltfError::InvalidHierarchy);
            }
            nodes[c_idx].parent = Some(p_idx);
        }
        for i in 0..node_count {
            let mut cur = nodes[i].parent;
            let mut steps = 0usize;
            while let Some(p) = cur {
                steps += 1;
                if steps > node_count {
                    return Err(GltfError::InvalidHierarchy);
                }
                cur = nodes[p].parent;
            }
        }

        let mut root_nodes = Vec::new();
        let scene_idx = root.get("scene").and_then(JsonValue::as_usize).unwrap_or(0);
        if let Some(scenes) = root.get("scenes").and_then(JsonValue::as_array) {
            if let Some(sc) = scenes.get(scene_idx) {
                if let Some(rn) = sc.get("nodes").and_then(JsonValue::as_array) {
                    for n in rn {
                        if let Some(idx) = n.as_usize() {
                            if idx >= node_count {
                                return Err(GltfError::InvalidHierarchy);
                            }
                            root_nodes.push(idx);
                        }
                    }
                }
            }
        }

        let mut skins = Vec::new();
        if let Some(arr) = root.get("skins").and_then(JsonValue::as_array) {
            for skin_val in arr {
                let name = skin_val
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let skeleton = skin_val.get("skeleton").and_then(JsonValue::as_usize);
                let mut joints = Vec::new();
                if let Some(j_arr) = skin_val.get("joints").and_then(JsonValue::as_array) {
                    for j in j_arr {
                        if let Some(idx) = j.as_usize() {
                            joints.push(idx);
                        }
                    }
                }
                let inverse_bind_matrices = if let Some(ibm_acc) = skin_val
                    .get("inverseBindMatrices")
                    .and_then(JsonValue::as_usize)
                {
                    bin_ctx.read_mat4_f32(ibm_acc)?
                } else {
                    vec![mat4_identity(); joints.len()]
                };
                skins.push(GltfSkin {
                    name,
                    skeleton,
                    joints,
                    inverse_bind_matrices,
                });
            }
        }

        let mut anim_channels = Vec::new();
        if let Some(arr) = root.get("animations").and_then(JsonValue::as_array) {
            for anim_val in arr {
                let anim_name = anim_val
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let samplers = anim_val
                    .get("samplers")
                    .and_then(JsonValue::as_array)
                    .unwrap_or(&[]);
                let channels = anim_val
                    .get("channels")
                    .and_then(JsonValue::as_array)
                    .unwrap_or(&[]);
                for ch in channels {
                    let Some(sampler_idx) = ch.get("sampler").and_then(JsonValue::as_usize) else {
                        continue;
                    };
                    let Some(sampler) = samplers.get(sampler_idx) else {
                        continue;
                    };
                    let Some(target) = ch.get("target") else {
                        continue;
                    };
                    let Some(target_node) = target.get("node").and_then(JsonValue::as_usize)
                    else {
                        continue;
                    };
                    let Some(path_str) = target.get("path").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let path = match path_str {
                        "translation" => GltfAnimPath::Translation,
                        "rotation" => GltfAnimPath::Rotation,
                        "scale" => GltfAnimPath::Scale,
                        "weights" => GltfAnimPath::Weights,
                        _ => continue,
                    };
                    let interpolation = match sampler
                        .get("interpolation")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("LINEAR")
                    {
                        "STEP" => GltfInterpolation::Step,
                        "CUBICSPLINE" => GltfInterpolation::CubicSpline,
                        _ => GltfInterpolation::Linear,
                    };
                    let input_acc = sampler
                        .get("input")
                        .and_then(JsonValue::as_usize)
                        .ok_or(GltfError::JsonSyntaxError("sampler missing input"))?;
                    let output_acc = sampler
                        .get("output")
                        .and_then(JsonValue::as_usize)
                        .ok_or(GltfError::JsonSyntaxError("sampler missing output"))?;
                    let times = bin_ctx.read_scalar_f32(input_acc)?;
                    let values = bin_ctx.read_flat_f32(output_acc)?;
                    anim_channels.push(GltfAnimChannel {
                        animation_name: anim_name.clone(),
                        target_node,
                        path,
                        interpolation,
                        times,
                        values,
                    });
                }
            }
        }

        Ok(GltfWebScene {
            asset_version,
            generator,
            root_nodes,
            nodes,
            meshes,
            materials,
            skins,
            anim_channels,
        })
    }

    pub fn compute_world_matrices_ref(scene: &GltfWebScene) -> Vec<[[f32; 4]; 4]> {
        let mut world = vec![mat4_identity(); scene.nodes.len()];
        let mut visited = vec![false; scene.nodes.len()];
        let mut stack: Vec<(usize, [[f32; 4]; 4])> = Vec::new();
        for &root in &scene.root_nodes {
            if root < scene.nodes.len() {
                stack.push((root, mat4_identity()));
            }
        }
        for (idx, node) in scene.nodes.iter().enumerate() {
            if node.parent.is_none() && !scene.root_nodes.contains(&idx) {
                stack.push((idx, mat4_identity()));
            }
        }
        while let Some((idx, parent_mat)) = stack.pop() {
            if idx >= scene.nodes.len() || visited[idx] {
                continue;
            }
            visited[idx] = true;
            let local = scene.nodes[idx].local_matrix();
            let w = mat4_mul(&parent_mat, &local);
            world[idx] = w;
            for &child in &scene.nodes[idx].children {
                if child < scene.nodes.len() && !visited[child] {
                    stack.push((child, w));
                }
            }
        }
        world
    }

    pub fn build_threejs_renderables_ref(scene: &GltfWebScene) -> Vec<GltfThreeJsRenderable> {
        let world_mats = compute_world_matrices_ref(scene);
        let default_mat = GltfPbrMaterial::default().to_three_material();
        let mut out = Vec::new();
        for (node_idx, node) in scene.nodes.iter().enumerate() {
            let Some(mesh_idx) = node.mesh else {
                continue;
            };
            let Some(mesh) = scene.meshes.get(mesh_idx) else {
                continue;
            };
            let model_matrix = world_mats[node_idx];
            for (prim_idx, prim) in mesh.primitives.iter().enumerate() {
                let material = prim
                    .material_index
                    .and_then(|mi| scene.materials.get(mi))
                    .map(GltfPbrMaterial::to_three_material)
                    .unwrap_or(default_mat);
                let mut verts = Vec::with_capacity(prim.positions.len());
                for (i, &pos) in prim.positions.iter().enumerate() {
                    let norm = prim.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                    verts.push(ThreeJsVertex::new(pos, norm));
                }
                let mut tris = Vec::with_capacity(prim.indices.len() / 3);
                for chunk in prim.indices.chunks_exact(3) {
                    tris.push([chunk[0], chunk[1], chunk[2]]);
                }
                out.push(GltfThreeJsRenderable {
                    node_index: node_idx,
                    mesh_index: mesh_idx,
                    primitive_index: prim_idx,
                    vertices: verts,
                    indices: tris,
                    model_matrix,
                    material,
                });
            }
        }
        out
    }
}

// ============================================================================
// Helpers & Synthetic Scene / GLB Builders
// ============================================================================

fn assert_mat4_close(a: &Mat4, b: &Mat4, tol: f32, ctx: &str) {
    let scale = b.m.iter().fold(1.0_f32, |acc, v| acc.max(v.abs()));
    let allowed = tol + 2e-5 * scale;
    for i in 0..16 {
        let diff = (a.m[i] - b.m[i]).abs();
        assert!(
            diff <= allowed,
            "{ctx}: mat4[{i}] mismatch: opt={} ref={} diff={diff} > {allowed}",
            a.m[i],
            b.m[i]
        );
    }
}

fn assert_mat4_cols_close(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], tol: f32, ctx: &str) {
    for c in 0..4 {
        for r in 0..4 {
            let diff = (a[c][r] - b[c][r]).abs();
            assert!(
                diff <= tol,
                "{ctx}: mat[{c}][{r}] mismatch: opt={} ref={} diff={diff} > {tol}",
                a[c][r],
                b[c][r]
            );
        }
    }
}

fn build_glb(json: &str, bin: Option<&[u8]>) -> Vec<u8> {
    let mut json_bytes = json.as_bytes().to_vec();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.map(|b| b.to_vec());
    if let Some(ref mut b) = bin_bytes {
        while b.len() % 4 != 0 {
            b.push(0);
        }
    }
    let total_len = GLB_HEADER_LEN
        + GLB_CHUNK_HEADER_LEN
        + json_bytes.len()
        + bin_bytes
            .as_ref()
            .map_or(0, |b| GLB_CHUNK_HEADER_LEN + b.len());
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_TYPE_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if let Some(b) = bin_bytes {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_TYPE_BIN.to_le_bytes());
        out.extend_from_slice(&b);
    }
    out
}

fn push_f32s(buf: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
    let off = buf.len();
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    (off, buf.len() - off)
}

fn push_u16s(buf: &mut Vec<u8>, vals: &[u16]) -> (usize, usize) {
    let off = buf.len();
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let len = buf.len() - off;
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
    (off, len)
}

fn push_u32s(buf: &mut Vec<u8>, vals: &[u32]) -> (usize, usize) {
    let off = buf.len();
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    (off, buf.len() - off)
}

/// Deterministic pseudo-random LCG for reproducible cross-arch fixtures.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + (hi - lo) * t
    }
}

fn build_paired_scene_graphs(
    node_count: usize,
    renderable_stride: usize,
) -> (SceneGraph, baseline_scene::BaselineSceneGraph, Vec<NodeId>) {
    let mut opt = SceneGraph::new();
    let mut base = baseline_scene::BaselineSceneGraph::new();
    let mut rng = Rng::new(0x5EED_CAFE_1234_5678);
    let mut ids = Vec::with_capacity(node_count);
    let bounds = Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));

    for i in 0..node_count {
        let trs = Transform3D::from_trs(
            Vec3::new(
                rng.f32_range(-25.0, 25.0),
                rng.f32_range(-12.0, 12.0),
                rng.f32_range(-60.0, 20.0),
            ),
            Quat::from_euler_xyz(
                rng.f32_range(-PI, PI),
                rng.f32_range(-PI, PI),
                rng.f32_range(-PI, PI),
            ),
            Vec3::new(
                rng.f32_range(0.5, 2.0),
                rng.f32_range(0.5, 2.0),
                rng.f32_range(0.5, 2.0),
            ),
        );
        let name = format!("n{i}");
        let local_i = i % 16;
        let id = if local_i == 0 {
            let a = opt.add_node(name.clone(), trs);
            let b = base.add_node(name, trs);
            assert_eq!(a, b);
            a
        } else {
            let root_base = i - local_i;
            let parent = ids[root_base + (local_i - 1) / 2];
            let a = opt.add_child(parent, name.clone(), trs).unwrap();
            let b = base.add_child(parent, name, trs).unwrap();
            assert_eq!(a, b);
            a
        };
        if i % renderable_stride == 0 {
            let mat_h = (i % 17) as u32;
            let trans = (i % 5) == 0;
            let ro = ((i % 3) as i32) - 1;
            let bnd = if i % 7 == 0 { None } else { Some(bounds) };
            opt.attach_renderable(id, i as u32, mat_h, trans, ro, bnd)
                .unwrap();
            base.attach_renderable(id, i as u32, mat_h, trans, ro, bnd)
                .unwrap();
        }
        ids.push(id);
    }
    (opt, base, ids)
}

fn build_synthetic_rich_glb(
    num_nodes: usize,
    num_meshes: usize,
    verts_per_mesh: usize,
    include_extras: bool,
) -> Vec<u8> {
    let mut bin = Vec::new();
    let mut bv_json = Vec::new();
    let mut acc_json = Vec::new();
    let mut mesh_json = Vec::new();
    let mut rng = Rng::new(0xABCD_EF01_2345_6789);

    for m in 0..num_meshes {
        let mut positions = Vec::with_capacity(verts_per_mesh * 3);
        let mut normals = Vec::with_capacity(verts_per_mesh * 3);
        let mut uvs = Vec::with_capacity(verts_per_mesh * 2);
        for v in 0..verts_per_mesh {
            let a = (v as f32) * 0.13 + (m as f32);
            positions.extend_from_slice(&[a.sin(), a.cos(), (v as f32) * 0.01]);
            normals.extend_from_slice(&[0.0, 1.0, 0.0]);
            uvs.extend_from_slice(&[(v as f32) / (verts_per_mesh as f32), 0.5]);
        }
        let tri_count = verts_per_mesh.saturating_sub(2);
        let mut indices_u16 = Vec::with_capacity(tri_count * 3);
        for t in 0..tri_count {
            indices_u16.push(0u16);
            indices_u16.push((t + 1) as u16);
            indices_u16.push((t + 2) as u16);
        }

        let (p_off, p_len) = push_f32s(&mut bin, &positions);
        let (n_off, n_len) = push_f32s(&mut bin, &normals);
        let (u_off, u_len) = push_f32s(&mut bin, &uvs);
        let (i_off, i_len) = push_u16s(&mut bin, &indices_u16);

        let bv_base = bv_json.len();
        bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{p_off},"byteLength":{p_len}}}"#));
        bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{n_off},"byteLength":{n_len}}}"#));
        bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{u_off},"byteLength":{u_len}}}"#));
        bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{i_off},"byteLength":{i_len}}}"#));

        let acc_base = acc_json.len();
        acc_json.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{verts_per_mesh},"type":"VEC3"}}"#,
            bv_base
        ));
        acc_json.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{verts_per_mesh},"type":"VEC3"}}"#,
            bv_base + 1
        ));
        acc_json.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{verts_per_mesh},"type":"VEC2"}}"#,
            bv_base + 2
        ));
        acc_json.push(format!(
            r#"{{"bufferView":{},"componentType":5123,"count":{},"type":"SCALAR"}}"#,
            bv_base + 3,
            indices_u16.len()
        ));

        let mat_idx = m % 4;
        mesh_json.push(format!(
            r#"{{"name":"mesh_{m}","primitives":[{{"attributes":{{"POSITION":{},"NORMAL":{},"TEXCOORD_0":{}}},"indices":{},"material":{mat_idx}}}]}}"#,
            acc_base,
            acc_base + 1,
            acc_base + 2,
            acc_base + 3
        ));
    }

    // Animation times + translation + rotation
    let (t_off, t_len) = push_f32s(&mut bin, &[0.0, 0.5, 1.0, 2.0]);
    let (tr_off, tr_len) = push_f32s(
        &mut bin,
        &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, -2.0, 4.0, 1.0, 5.0, -1.0, 2.0],
    );
    let (rot_off, rot_len) = push_f32s(
        &mut bin,
        &[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.70710677, 0.0, 0.70710677, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0,
        ],
    );
    let (ibm_off, ibm_len) = push_f32s(
        &mut bin,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0,
        ],
    );
    let bv_anim_base = bv_json.len();
    bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{t_off},"byteLength":{t_len}}}"#));
    bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{tr_off},"byteLength":{tr_len}}}"#));
    bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{rot_off},"byteLength":{rot_len}}}"#));
    bv_json.push(format!(r#"{{"buffer":0,"byteOffset":{ibm_off},"byteLength":{ibm_len}}}"#));

    let acc_anim_base = acc_json.len();
    acc_json.push(format!(
        r#"{{"bufferView":{},"componentType":5126,"count":4,"type":"SCALAR"}}"#,
        bv_anim_base
    ));
    acc_json.push(format!(
        r#"{{"bufferView":{},"componentType":5126,"count":4,"type":"VEC3"}}"#,
        bv_anim_base + 1
    ));
    acc_json.push(format!(
        r#"{{"bufferView":{},"componentType":5126,"count":4,"type":"VEC4"}}"#,
        bv_anim_base + 2
    ));
    acc_json.push(format!(
        r#"{{"bufferView":{},"componentType":5126,"count":2,"type":"MAT4"}}"#,
        bv_anim_base + 3
    ));

    let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    let mut roots = Vec::new();
    for i in 0..num_nodes {
        if i % 8 == 0 {
            roots.push(i);
        } else {
            children_map[i - 1].push(i);
        }
    }

    let mut node_json = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        let tx = rng.f32_range(-10.0, 10.0);
        let ty = rng.f32_range(-10.0, 10.0);
        let tz = rng.f32_range(-10.0, 10.0);
        let mesh_field = if num_meshes > 0 && i % 2 == 0 {
            format!(r#","mesh":{}"#, i % num_meshes)
        } else {
            String::new()
        };
        let ch_field = if !children_map[i].is_empty() {
            let list: Vec<String> = children_map[i].iter().map(|c| c.to_string()).collect();
            format!(r#","children":[{}]"#, list.join(","))
        } else {
            String::new()
        };
        let extras_field = if include_extras {
            format!(r#","extras":{{"tag":"item_{i}","lod":[0,1,2],"flags":{{"cast":true,"recv":false}}}}"#)
        } else {
            String::new()
        };
        node_json.push(format!(
            r#"{{"name":"node_{i}","translation":[{tx:.4},{ty:.4},{tz:.4}],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]{mesh_field}{ch_field}{extras_field}}}"#
        ));
    }

    let root_list: Vec<String> = roots.iter().map(|r| r.to_string()).collect();
    let json = format!(
        r#"{{
          "meshes":[{}],
          "nodes":[{}],
          "materials":[
            {{"name":"m0","pbrMetallicRoughness":{{"baseColorFactor":[0.9,0.2,0.1,1.0],"metallicFactor":0.8,"roughnessFactor":0.3}},"alphaMode":"OPAQUE"}},
            {{"name":"m1","pbrMetallicRoughness":{{"baseColorFactor":[0.1,0.8,0.2,0.7],"metallicFactor":0.1,"roughnessFactor":0.9}},"alphaMode":"MASK","alphaCutoff":0.45,"doubleSided":true}},
            {{"name":"m2","pbrMetallicRoughness":{{"baseColorFactor":[0.2,0.3,0.9,0.5],"metallicFactor":0.0,"roughnessFactor":0.1}},"emissiveFactor":[0.1,0.2,0.3],"alphaMode":"BLEND"}},
            {{"name":"m3","pbrMetallicRoughness":{{"baseColorFactor":[1.0,1.0,1.0,1.0]}}}}
          ],
          "skins":[{{"name":"rig","skeleton":0,"joints":[0,1],"inverseBindMatrices":{}}}],
          "animations":[{{
            "name":"clip0",
            "samplers":[
              {{"input":{},"output":{},"interpolation":"LINEAR"}},
              {{"input":{},"output":{},"interpolation":"STEP"}}
            ],
            "channels":[
              {{"sampler":0,"target":{{"node":0,"path":"translation"}}}},
              {{"sampler":1,"target":{{"node":1,"path":"rotation"}}}}
            ]
          }}],
          "scenes":[{{"nodes":[{}]}}],
          "scene":0,
          "bufferViews":[{}],
          "accessors":[{}],
          "asset":{{"version":"2.0","generator":"perf-fixture-v1"}}
        }}"#,
        mesh_json.join(","),
        node_json.join(","),
        acc_anim_base + 3,
        acc_anim_base,
        acc_anim_base + 1,
        acc_anim_base,
        acc_anim_base + 2,
        root_list.join(","),
        bv_json.join(","),
        acc_json.join(","),
    );
    build_glb(&json, Some(&bin))
}

fn build_deep_chain_glb(depth: usize) -> Vec<u8> {
    let mut nodes = Vec::with_capacity(depth);
    for i in 0..depth {
        if i + 1 < depth {
            nodes.push(format!(
                r#"{{"name":"j{i}","translation":[1.0,0.0,0.0],"children":[{}]}}"#,
                i + 1
            ));
        } else {
            nodes.push(format!(r#"{{"name":"j{i}","translation":[1.0,0.0,0.0]}}"#));
        }
    }
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{}]}}"#,
        nodes.join(",")
    );
    build_glb(&json, None)
}

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

// ============================================================================
// 1. Cross-Arch Parity Tests (Optimized vs Verbatim `origin/master` Baseline)
// ============================================================================

#[test]
fn parity_scene_graph_hierarchy_reparenting_dirty_and_draw_queue() {
    let (mut opt, mut base, ids) = build_paired_scene_graphs(512, 2);

    // Full initial propagation
    assert_eq!(opt.update_world_matrices(), base.update_world_matrices());
    assert_eq!(opt.update_world_matrices(), 0);
    assert_eq!(base.update_world_matrices(), 0);

    for &id in &ids {
        assert_mat4_close(
            &opt.world_matrix(id).unwrap(),
            &base.nodes[id.0 as usize].world_matrix,
            1e-4,
            "initial world",
        );
    }

    // Sparse transform updates + reparenting BEFORE update_world_matrices
    opt.set_position(ids[16], Vec3::new(3.0, -4.0, 5.0)).unwrap();
    base.set_position(ids[16], Vec3::new(3.0, -4.0, 5.0)).unwrap();

    // Dirty child reparented under a clean parent BEFORE update
    opt.set_parent(ids[17], Some(ids[0])).unwrap();
    base.set_parent(ids[17], Some(ids[0])).unwrap();

    // Dirty descendant then dirty ancestor
    opt.set_position(ids[35], Vec3::new(1.0, 2.0, 3.0)).unwrap();
    base.set_position(ids[35], Vec3::new(1.0, 2.0, 3.0)).unwrap();
    opt.set_position(ids[32], Vec3::new(-5.0, 1.0, 2.0)).unwrap();
    base.set_position(ids[32], Vec3::new(-5.0, 1.0, 2.0)).unwrap();

    // Detach a dirty child to root
    opt.set_parent(ids[33], None).unwrap();
    base.set_parent(ids[33], None).unwrap();

    let u_opt = opt.update_world_matrices();
    let u_base = base.update_world_matrices();
    assert_eq!(u_opt, u_base, "sparse updated count must match");
    assert_eq!(opt.update_world_matrices(), 0);

    for &id in &ids {
        assert_mat4_close(
            &opt.world_matrix(id).unwrap(),
            &base.nodes[id.0 as usize].world_matrix,
            1e-4,
            "post-reparent world",
        );
    }

    // Hide a few subtrees and compare DrawQueue across OpenGL & WebGPU cameras
    for &hide_idx in &[16usize, 64, 128] {
        opt.set_visible(ids[hide_idx], false).unwrap();
        base.set_visible(ids[hide_idx], false).unwrap();
    }

    let cameras = [
        Camera::perspective(
            Vec3::new(0.0, 5.0, 30.0),
            Vec3::ZERO,
            Vec3::Y,
            PI / 3.0,
            16.0 / 9.0,
            0.5,
            120.0,
        ),
        Camera::perspective(
            Vec3::new(10.0, 8.0, 25.0),
            Vec3::new(0.0, 0.0, -10.0),
            Vec3::Y,
            PI / 4.0,
            4.0 / 3.0,
            0.25,
            150.0,
        )
        .with_depth_range(DepthRange::WebGpu),
        Camera::orthographic(
            Vec3::new(0.0, 0.0, 40.0),
            Vec3::ZERO,
            Vec3::Y,
            -20.0,
            20.0,
            -15.0,
            15.0,
            1.0,
            100.0,
        ),
    ];

    for cam in &cameras {
        let q_opt = opt.build_draw_queue(cam);
        let q_base = base.build_draw_queue(cam);
        assert_eq!(q_opt.culled_count, q_base.culled_count);
        assert_eq!(q_opt.opaque.len(), q_base.opaque.len());
        assert_eq!(q_opt.transparent.len(), q_base.transparent.len());

        for (a, b) in q_opt.opaque.iter().zip(q_base.opaque.iter()) {
            assert_eq!(a.node_id, b.node_id);
            assert_eq!(a.mesh_handle, b.mesh_handle);
            assert_eq!(a.material_handle, b.material_handle);
            assert_eq!(a.render_order, b.render_order);
            assert!((a.distance_sq - b.distance_sq).abs() <= 1e-2);
            assert_mat4_close(&a.world_matrix, &b.world_matrix, 1e-4, "opaque item");
        }
        for (a, b) in q_opt.transparent.iter().zip(q_base.transparent.iter()) {
            assert_eq!(a.node_id, b.node_id);
            assert_eq!(a.render_order, b.render_order);
            assert!((a.distance_sq - b.distance_sq).abs() <= 1e-2);
            assert_mat4_close(&a.world_matrix, &b.world_matrix, 1e-4, "transparent item");
        }
    }
}

#[test]
fn parity_instanced_mesh_csm_and_math_primitives() {
    let mut rng = Rng::new(0x1357_9BDF);
    let bounds = Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));
    let mut inst = InstancedMesh::new(1, 2, bounds);
    for i in 0..512 {
        let idx = inst.add_instance(
            Transform3D::from_trs(
                Vec3::new(
                    rng.f32_range(-30.0, 30.0),
                    rng.f32_range(-15.0, 15.0),
                    rng.f32_range(-60.0, 30.0),
                ),
                Quat::from_euler_xyz(
                    rng.f32_range(-PI, PI),
                    rng.f32_range(-PI, PI),
                    rng.f32_range(-PI, PI),
                ),
                Vec3::new(
                    rng.f32_range(0.5, 2.0),
                    rng.f32_range(0.5, 2.0),
                    rng.f32_range(0.5, 2.0),
                ),
            ),
            [1.0, (i as f32) / 512.0, 0.25, 1.0],
        );
        if i % 11 == 0 {
            inst.set_visible_at(idx, false);
        }
    }

    let cam = Camera::perspective(
        Vec3::new(0.0, 3.0, 20.0),
        Vec3::ZERO,
        Vec3::Y,
        PI / 3.0,
        16.0 / 9.0,
        0.5,
        80.0,
    );
    let frustum = cam.frustum();
    let parent_mats = [
        Mat4::IDENTITY,
        Mat4::from_trs(
            Vec3::new(2.0, -1.0, 3.0),
            Quat::from_axis_angle(Vec3::Y, 0.4),
            Vec3::new(1.2, 0.8, 1.5),
        ),
    ];
    for pm in &parent_mats {
        let b_opt = inst.pack_culled(pm, &frustum);
        let b_ref = baseline_scene::pack_culled_ref(bounds, &inst.instances, pm, &frustum);
        assert_eq!(b_opt.visible_count, b_ref.visible_count);
        assert_eq!(b_opt.culled_count, b_ref.culled_count);
        assert_eq!(b_opt.data.len(), b_ref.data.len());
        for (x, y) in b_opt.data.iter().zip(b_ref.data.iter()) {
            assert!((x - y).abs() <= 1e-4, "instanced pack mismatch: {x} vs {y}");
        }
    }

    // CSM 4-cascade parity across Perspective/Orthographic x OpenGl/WebGpu
    let csm_cams = [
        cam,
        cam.with_depth_range(DepthRange::WebGpu),
        Camera::orthographic(
            Vec3::new(5.0, 10.0, 20.0),
            Vec3::ZERO,
            Vec3::Y,
            -12.0,
            12.0,
            -8.0,
            8.0,
            0.5,
            100.0,
        ),
        Camera::orthographic(
            Vec3::new(5.0, 10.0, 20.0),
            Vec3::ZERO,
            Vec3::Y,
            -12.0,
            12.0,
            -8.0,
            8.0,
            0.5,
            100.0,
        )
        .with_depth_range(DepthRange::WebGpu),
    ];
    let ldir = Vec3::new(-0.35, -1.0, -0.25);
    for c in &csm_cams {
        let opt_c = compute_csm_splits(c, ldir, 0.65, 10.0);
        let ref_c = baseline_scene::compute_csm_splits_ref(c, ldir, 0.65, 10.0);
        for i in 0..4 {
            assert!((opt_c[i].split_near - ref_c[i].split_near).abs() <= 2e-3);
            assert!((opt_c[i].split_far - ref_c[i].split_far).abs() <= 2e-3);
            assert_mat4_close(&opt_c[i].light_view, &ref_c[i].light_view, 2e-3, "csm view");
            assert_mat4_close(&opt_c[i].light_proj, &ref_c[i].light_proj, 2e-3, "csm proj");
            assert_mat4_close(
                &opt_c[i].light_view_proj,
                &ref_c[i].light_view_proj,
                3e-3,
                "csm vp",
            );
        }
    }

    // BoundingSphere::transform parity
    let sp = BoundingSphere::new(Vec3::new(1.0, -2.0, 3.0), 2.5);
    let m = Mat4::from_trs(
        Vec3::new(4.0, 5.0, -6.0),
        Quat::from_euler_xyz(0.3, -0.8, 1.2),
        Vec3::new(1.5, 3.25, 0.75),
    );
    let sp_opt = sp.transform(&m);
    let sp_ref = baseline_scene::sphere_transform_ref(&sp, &m);
    assert!((sp_opt.center.x - sp_ref.center.x).abs() <= 1e-4);
    assert!((sp_opt.center.y - sp_ref.center.y).abs() <= 1e-4);
    assert!((sp_opt.center.z - sp_ref.center.z).abs() <= 1e-4);
    assert!((sp_opt.radius - sp_ref.radius).abs() <= 1e-4);

    // sqrt_f32 precision across full exponent range + edge cases
    let vals = [
        0.0f32, -0.0, 1e-38, 1e-30, 1e-12, 0.25, 1.0, 2.0, 3.0, 9.0, 12345.678, 1e20, 1e30, 1e37,
    ];
    for &v in &vals {
        let o = sqrt_f32(v);
        let r = baseline_scene::sqrt_f32_ref(v);
        if v == 0.0 {
            assert_eq!(o.to_bits(), r.to_bits());
        } else {
            let rel = (o - r).abs() / r.max(1e-38);
            assert!(rel <= 1e-5, "sqrt({v}): opt={o} ref={r} rel={rel}");
        }
    }
    assert!(sqrt_f32(-1.0).is_nan());
    assert!(sqrt_f32(f32::NAN).is_nan());
    assert_eq!(sqrt_f32(f32::INFINITY), f32::INFINITY);
}

#[test]
fn parity_gltf_parse_glb_world_matrices_and_renderables() {
    let glb = build_synthetic_rich_glb(64, 8, 64, true);
    let opt = parse_glb(&glb).expect("optimized parse_glb must succeed");
    let base = baseline_gltf::parse_glb_ref(&glb).expect("baseline parse_glb must succeed");

    assert_eq!(opt.asset_version, base.asset_version);
    assert_eq!(opt.generator, base.generator);
    assert_eq!(opt.root_nodes, base.root_nodes);
    assert_eq!(opt.nodes.len(), base.nodes.len());
    assert_eq!(opt.meshes.len(), base.meshes.len());
    assert_eq!(opt.materials.len(), base.materials.len());
    assert_eq!(opt.skins.len(), base.skins.len());
    assert_eq!(opt.anim_channels.len(), base.anim_channels.len());

    for (a, b) in opt.nodes.iter().zip(base.nodes.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.children, b.children);
        assert_eq!(a.parent, b.parent);
        assert_eq!(a.mesh, b.mesh);
        assert_eq!(a.skin, b.skin);
        for k in 0..3 {
            assert!((a.translation[k] - b.translation[k]).abs() <= 1e-5);
            assert!((a.scale[k] - b.scale[k]).abs() <= 1e-5);
        }
        for k in 0..4 {
            assert!((a.rotation[k] - b.rotation[k]).abs() <= 1e-5);
        }
    }

    for (am, bm) in opt.meshes.iter().zip(base.meshes.iter()) {
        assert_eq!(am.name, bm.name);
        assert_eq!(am.primitives.len(), bm.primitives.len());
        for (ap, bp) in am.primitives.iter().zip(bm.primitives.iter()) {
            assert_eq!(ap.positions, bp.positions);
            assert_eq!(ap.normals, bp.normals);
            assert_eq!(ap.uvs, bp.uvs);
            assert_eq!(ap.indices, bp.indices);
            assert_eq!(ap.material_index, bp.material_index);
        }
    }

    // World matrices & renderables parity
    let w_opt = opt.compute_world_matrices();
    let w_base = baseline_gltf::compute_world_matrices_ref(&base);
    assert_eq!(w_opt.len(), w_base.len());
    for (i, (a, b)) in w_opt.iter().zip(w_base.iter()).enumerate() {
        assert_mat4_cols_close(a, b, 1e-4, &format!("gltf world[{i}]"));
    }

    let r_opt = opt.build_threejs_renderables();
    let r_base = baseline_gltf::build_threejs_renderables_ref(&base);
    assert_eq!(r_opt.len(), r_base.len());
    for (a, b) in r_opt.iter().zip(r_base.iter()) {
        assert_eq!(a.node_index, b.node_index);
        assert_eq!(a.mesh_index, b.mesh_index);
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.indices, b.indices);
        assert_mat4_cols_close(&a.model_matrix, &b.model_matrix, 1e-4, "renderable model");
    }

    // Strided interleaved bufferView + normalized I8/U8/I16/U16 + U8/U32 indices + escapes
    let mut bin = Vec::new();
    // Stride 20 bytes: VEC3 f32 (12B) + VEC2 u16 normalized (4B) + VEC3 i8 normalized (3B) + 1B pad
    for i in 0..3u32 {
        let p = [i as f32, (i as f32) * 0.5, -1.0];
        for &f in &p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let uv = [(i as u16) * 32767, 65535u16 - (i as u16) * 10000];
        for &u in &uv {
            bin.extend_from_slice(&u.to_le_bytes());
        }
        bin.extend_from_slice(&[0u8, 127u8, 0u8, 0u8]);
    }
    let idx_u32_off = bin.len();
    let (_, idx_u32_len) = push_u32s(&mut bin, &[0, 1, 2]);
    let idx_u8_off = bin.len();
    bin.extend_from_slice(&[0u8, 2u8, 1u8, 0u8]);
    let json = format!(
        r#"{{
          "asset":{{"version":"2.0","generator":"esc\"\\\n\t\u0041\uD800"}},
          "bufferViews":[
            {{"buffer":0,"byteOffset":0,"byteLength":60,"byteStride":20}},
            {{"buffer":0,"byteOffset":{idx_u32_off},"byteLength":{idx_u32_len}}},
            {{"buffer":0,"byteOffset":{idx_u8_off},"byteLength":3}}
          ],
          "accessors":[
            {{"bufferView":0,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3"}},
            {{"bufferView":0,"byteOffset":12,"componentType":5123,"count":3,"type":"VEC2","normalized":true}},
            {{"bufferView":0,"byteOffset":16,"componentType":5120,"count":3,"type":"VEC3","normalized":true}},
            {{"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}},
            {{"bufferView":2,"componentType":5121,"count":3,"type":"SCALAR"}}
          ],
          "meshes":[
            {{"name":"strided_\u0042","primitives":[
              {{"attributes":{{"POSITION":0,"TEXCOORD_0":1,"NORMAL":2}},"indices":3}},
              {{"attributes":{{"POSITION":0}},"indices":4}}
            ]}}
          ]
        }}"#
    );
    let strided_glb = build_glb(&json, Some(&bin));
    let s_opt = parse_glb(&strided_glb).unwrap();
    let s_ref = baseline_gltf::parse_glb_ref(&strided_glb).unwrap();
    assert_eq!(s_opt.generator, s_ref.generator);
    assert_eq!(s_opt.meshes[0].name, s_ref.meshes[0].name);
    for p_i in 0..2 {
        let a = &s_opt.meshes[0].primitives[p_i];
        let b = &s_ref.meshes[0].primitives[p_i];
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.positions, b.positions);
        for (x, y) in a.uvs.iter().zip(b.uvs.iter()) {
            assert!((x[0] - y[0]).abs() <= 1e-6 && (x[1] - y[1]).abs() <= 1e-6);
        }
        for (x, y) in a.normals.iter().zip(b.normals.iter()) {
            assert!(
                (x[0] - y[0]).abs() <= 1e-5
                    && (x[1] - y[1]).abs() <= 1e-5
                    && (x[2] - y[2]).abs() <= 1e-5
            );
        }
    }
}

// ============================================================================
// 2. Adversarial & Edge-Case Tests
// ============================================================================

#[test]
fn edge_deep_hierarchy_reparenting_and_cycle_guards() {
    // 2,500-node deep chain in SceneGraph (no stack overflow, exact propagation)
    let depth = 2500usize;
    let mut g = SceneGraph::new();
    let mut prev = g.add_node("root", Transform3D::from_position(Vec3::new(1.0, 0.0, 0.0)));
    let root = prev;
    for i in 1..depth {
        prev = g
            .add_child(prev, format!("c{i}"), Transform3D::from_position(Vec3::new(1.0, 0.0, 0.0)))
            .unwrap();
    }
    let leaf = prev;
    assert_eq!(g.update_world_matrices(), depth);
    assert!((g.world_matrix(leaf).unwrap().translation().x - depth as f32).abs() <= 1e-3);

    // Cycle rejection across entire depth
    assert_eq!(
        g.set_parent(root, Some(leaf)),
        Err(SceneError::CycleDetected {
            child: root,
            parent: leaf
        })
    );
    assert_eq!(
        g.set_parent(leaf, Some(leaf)),
        Err(SceneError::CycleDetected {
            child: leaf,
            parent: leaf
        })
    );
    assert_eq!(
        g.set_parent(NodeId(99999), Some(root)),
        Err(SceneError::NodeNotFound(NodeId(99999)))
    );

    // Mutate middle node -> only half the chain updates
    let mid = NodeId((depth / 2) as u32);
    g.set_position(mid, Vec3::new(11.0, 0.0, 0.0)).unwrap();
    assert_eq!(g.update_world_matrices(), depth - (depth / 2));
    assert!((g.world_matrix(leaf).unwrap().translation().x - (depth as f32 + 10.0)).abs() <= 1e-3);

    // Deep chain in parse_glb (2,000 nodes: O(N) cycle check & world matrix)
    let deep_glb = build_deep_chain_glb(2000);
    let scene = parse_glb(&deep_glb).expect("2000-node deep GLB should parse");
    let worlds = scene.compute_world_matrices();
    assert!((worlds[1999][3][0] - 2000.0).abs() <= 1e-2);
}

#[test]
fn edge_nan_transforms_and_frustum_guards() {
    let cam = Camera::perspective(
        Vec3::new(0.0, 0.0, 10.0),
        Vec3::ZERO,
        Vec3::Y,
        PI / 3.0,
        1.0,
        0.5,
        100.0,
    );
    let frustum = cam.frustum();

    // NaN point, sphere, and AABB MUST be rejected (culled), never falsely accepted.
    assert!(!frustum.contains_point(Vec3::new(f32::NAN, 0.0, 0.0)));
    assert!(!frustum.intersects_sphere(&BoundingSphere::new(Vec3::new(0.0, f32::NAN, 0.0), 1.0)));
    assert!(!frustum.intersects_sphere(&BoundingSphere::new(Vec3::ZERO, f32::NAN)));
    assert!(!frustum.intersects_aabb(&Aabb::new(
        Vec3::new(f32::NAN, -1.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
    )));
    assert!(!frustum.intersects_aabb(&Aabb::new(
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, f32::NAN, 1.0),
    )));

    // SceneGraph with NaN node transform must be culled cleanly
    let mut g = SceneGraph::new();
    let ok = g.add_node("ok", Transform3D::IDENTITY);
    let nan_pos = g.add_node("nan_pos", Transform3D::from_position(Vec3::new(f32::NAN, 0.0, 0.0)));
    let nan_scale = g.add_node(
        "nan_scale",
        Transform3D::from_trs(Vec3::ZERO, Quat::IDENTITY, Vec3::new(f32::NAN, 1.0, 1.0)),
    );
    let nan_point_only =
        g.add_node("nan_pt", Transform3D::from_position(Vec3::new(0.0, f32::NAN, 0.0)));
    let unit = Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));
    g.attach_renderable(ok, 1, 1, false, 0, Some(unit)).unwrap();
    g.attach_renderable(nan_pos, 2, 1, false, 0, Some(unit)).unwrap();
    g.attach_renderable(nan_scale, 3, 1, false, 0, Some(unit)).unwrap();
    g.attach_renderable(nan_point_only, 4, 1, false, 0, None).unwrap();

    // Double attach_renderable on `ok` must not duplicate it in DrawQueue.
    g.attach_renderable(ok, 1, 1, false, 0, Some(unit)).unwrap();

    let q = g.build_draw_queue(&cam);
    assert_eq!(q.opaque.len(), 1);
    assert_eq!(q.opaque[0].node_id, ok);
    assert_eq!(q.culled_count, 3);

    // InstancedMesh with NaN instance must be culled cleanly
    let mut im = InstancedMesh::new(1, 1, unit);
    im.add_instance(Transform3D::IDENTITY, [1.0; 4]);
    im.add_instance(Transform3D::from_position(Vec3::new(f32::NAN, 0.0, 0.0)), [1.0; 4]);
    let buf = im.pack_culled(&Mat4::IDENTITY, &frustum);
    assert_eq!(buf.visible_count, 1);
    assert_eq!(buf.culled_count, 1);

    // Degenerate camera inputs to compute_csm_splits match baseline safely (no NaN/panic).
    let deg_cam = Camera::perspective(Vec3::ZERO, Vec3::ZERO, Vec3::Y, 0.0, 0.0, 0.1, 10.0);
    let csm_deg_opt = compute_csm_splits(&deg_cam, Vec3::new(0.0, -1.0, 0.0), 0.5, 1.0);
    let csm_deg_ref = baseline_scene::compute_csm_splits_ref(&deg_cam, Vec3::new(0.0, -1.0, 0.0), 0.5, 1.0);
    for i in 0..4 {
        assert_mat4_close(
            &csm_deg_opt[i].light_view_proj,
            &csm_deg_ref[i].light_view_proj,
            1e-3,
            "degenerate csm",
        );
    }

    // Quat::normalize with NaN or zero safely returns IDENTITY
    assert_eq!(Quat::new(f32::NAN, 0.0, 0.0, 1.0).normalize(), Quat::IDENTITY);
    assert_eq!(Quat::new(0.0, 0.0, 0.0, 0.0).normalize(), Quat::IDENTITY);
    assert_eq!(trs_to_mat4([0.0; 3], [f32::NAN, 0.0, 0.0, 0.0], [1.0; 3])[3], [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn edge_malformed_glb_empty_and_sparse_accessors() {
    // Deep nesting > 64 inside unknown `extras` field must still return TooDeepNesting!
    let deep_open: String = "[".repeat(70);
    let deep_close: String = "]".repeat(70);
    let deep_json = format!(r#"{{"asset":{{"version":"2.0"}},"extras":{deep_open}0{deep_close}}}"#);
    assert_eq!(
        parse_glb(&build_glb(&deep_json, None)),
        Err(GltfError::TooDeepNesting)
    );

    // Trailing garbage after JSON root
    assert!(matches!(
        parse_glb(&build_glb(r#"{"asset":{"version":"2.0"}} trailing"#, None)),
        Err(GltfError::JsonSyntaxError(_))
    ));

    // Unescaped control character in string
    assert!(matches!(
        parse_glb(&build_glb("{\"asset\":{\"version\":\"2.\x01\"}}", None)),
        Err(GltfError::JsonSyntaxError(_))
    ));

    // Non-finite float (overflow to Inf)
    assert!(matches!(
        parse_glb(&build_glb(r#"{"asset":{"version":"2.0"},"extras":1e400}"#, None)),
        Err(GltfError::JsonSyntaxError(_))
    ));

    // Sparse-only accessor without bufferView -> AccessorOutOfBounds
    let sparse_no_bv = r#"{
      "asset":{"version":"2.0"},
      "accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
    }"#;
    assert_eq!(
        parse_glb(&build_glb(sparse_no_bv, Some(&[0u8; 64]))),
        Err(GltfError::AccessorOutOfBounds { index: 0 })
    );

    // Empty accessor (count == 0) with valid bufferView succeeds cleanly
    let empty_acc = r#"{
      "asset":{"version":"2.0"},
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":0}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":0,"type":"VEC3"},
        {"bufferView":0,"componentType":5123,"count":0,"type":"SCALAR"}
      ],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]
    }"#;
    let scene = parse_glb(&build_glb(empty_acc, Some(&[]))).expect("count==0 accessor valid");
    assert!(scene.meshes[0].primitives[0].positions.is_empty());
    assert!(scene.meshes[0].primitives[0].indices.is_empty());

    // Multi-parent diamond graph rejected as InvalidHierarchy
    let diamond = r#"{
      "asset":{"version":"2.0"},
      "nodes":[{"children":[2]},{"children":[2]},{}]
    }"#;
    assert_eq!(
        parse_glb(&build_glb(diamond, None)),
        Err(GltfError::InvalidHierarchy)
    );

    // 200-node cycle rejected in O(N)
    let mut cyc_nodes = Vec::new();
    for i in 0..200 {
        cyc_nodes.push(format!(r#"{{"children":[{}]}}"#, (i + 1) % 200));
    }
    let cyc_json = format!(r#"{{"asset":{{"version":"2.0"}},"nodes":[{}]}}"#, cyc_nodes.join(","));
    assert_eq!(
        parse_glb(&build_glb(&cyc_json, None)),
        Err(GltfError::InvalidHierarchy)
    );

    // Animation sampling with NaN time returns keyframe 0 safely (no NaN propagation)
    let ch = GltfAnimChannel {
        animation_name: "a".into(),
        target_node: 0,
        path: GltfAnimPath::Translation,
        interpolation: GltfInterpolation::Linear,
        times: vec![0.0, 1.0],
        values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    };
    assert_eq!(ch.sample_vec3(f32::NAN), Some([1.0, 2.0, 3.0]));

    // Skinning + morph target edge cases
    let mut g = SceneGraph::new();
    let r = g.add_node("r", Transform3D::IDENTITY);
    let skel = Skeleton::new(vec![Bone::new("r", r, Mat4::IDENTITY)]);
    let pal = compute_skin_matrices(&skel, &mut g).unwrap();
    assert_eq!(pack_skin_matrices_std140(&pal).len(), 16);
    let (sp, sn) = skin_vertex(Vec3::X, Vec3::Y, [0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], &pal);
    assert_eq!(sp, Vec3::X);
    assert_eq!(sn, Vec3::Y);
    let (mp, mn) = blend_morph_targets(
        &[[1.0, 2.0, 3.0]],
        Some(&[[0.0, 2.0, 0.0]]),
        &[MorphTarget::new("t", vec![[1.0, 0.0, 0.0]], None)],
        &[0.0],
    )
    .unwrap();
    assert_eq!(mp[0], [1.0, 2.0, 3.0]);
    assert!((mn.unwrap()[0][1] - 1.0).abs() <= 1e-5);

    let mut lights = PbrLightList::default();
    lights.add_light(PbrLight::directional(Vec3::new(0.0, -1.0, 0.0), [1.0; 3], 2.0, true));
    let packed = lights.pack_std140(4);
    assert_eq!(packed.active_count, 1);
    assert_eq!(packed.byte_len() % 16, 0);
}

// ============================================================================
// 3. Paired `--release` Wall-Clock Microbenchmarks (Baseline vs Optimized)
// ============================================================================

#[test]
fn bench_threejs_scene_graph_and_gltf_loader_paired() {
    const TRIALS: usize = 9;
    println!("\n=== Wave 9 Moonshot Paired Microbenchmarks (median of {TRIALS} trials) ===");
    println!(
        "{:<44} {:>12} {:>12} {:>10}",
        "Benchmark", "Baseline", "Optimized", "Speedup"
    );
    println!("{}", "-".repeat(82));

    // 1. SceneGraph::update_world_matrices (0 dirty / clean frame, 4096 nodes)
    {
        let (mut opt, mut base, _) = build_paired_scene_graphs(4096, 4);
        opt.update_world_matrices();
        base.update_world_matrices();
        const ITERS: usize = 200;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                acc += base.update_world_matrices();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                acc2 += opt.update_world_matrices();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "scene_update_clean (4096 nodes x200)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 2. SceneGraph::update_world_matrices (sparse: 8 dirty leaf/subtrees out of 4096)
    {
        let (mut opt, mut base, ids) = build_paired_scene_graphs(4096, 4);
        opt.update_world_matrices();
        base.update_world_matrices();
        let dirty_ids: Vec<NodeId> = (0..8).map(|k| ids[k * 512 + 12]).collect();
        const ITERS: usize = 100;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for trial in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for it in 0..ITERS {
                let x = (trial * ITERS + it) as f32 * 0.01;
                for &id in &dirty_ids {
                    base.set_position(id, Vec3::new(x, 1.0, -2.0)).unwrap();
                }
                acc += base.update_world_matrices();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for it in 0..ITERS {
                let x = (trial * ITERS + it) as f32 * 0.01;
                for &id in &dirty_ids {
                    opt.set_position(id, Vec3::new(x, 1.0, -2.0)).unwrap();
                }
                acc2 += opt.update_world_matrices();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "scene_update_sparse (8/4096 dirty x100)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 3. SceneGraph::update_world_matrices (full: all 4096 nodes dirty)
    {
        let (mut opt, mut base, ids) = build_paired_scene_graphs(4096, 4);
        let roots: Vec<NodeId> = ids.iter().copied().step_by(16).collect();
        const ITERS: usize = 30;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for trial in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for it in 0..ITERS {
                let x = (trial * ITERS + it) as f32 * 0.01;
                for &r in &roots {
                    base.set_position(r, Vec3::new(x, 0.5, -1.0)).unwrap();
                }
                acc += base.update_world_matrices();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for it in 0..ITERS {
                let x = (trial * ITERS + it) as f32 * 0.01;
                for &r in &roots {
                    opt.set_position(r, Vec3::new(x, 0.5, -1.0)).unwrap();
                }
                acc2 += opt.update_world_matrices();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "scene_update_full (4096 dirty x30)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 4. SceneGraph::build_draw_queue (4096 nodes, 1024 renderables)
    {
        let (mut opt, mut base, _) = build_paired_scene_graphs(4096, 4);
        opt.update_world_matrices();
        base.update_world_matrices();
        let cam = Camera::perspective(
            Vec3::new(0.0, 5.0, 35.0),
            Vec3::ZERO,
            Vec3::Y,
            PI / 3.0,
            16.0 / 9.0,
            0.5,
            120.0,
        );
        const ITERS: usize = 50;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                let q = base.build_draw_queue(&cam);
                acc += q.opaque.len() + q.transparent.len() + q.culled_count;
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                let q = opt.build_draw_queue(&cam);
                acc2 += q.opaque.len() + q.transparent.len() + q.culled_count;
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "build_draw_queue (4096n/1024r x50)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 5. InstancedMesh::pack_culled (8192 instances)
    {
        let mut rng = Rng::new(0x9999_8888);
        let bounds = Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));
        let mut inst = InstancedMesh::new(1, 1, bounds);
        for _ in 0..8192 {
            inst.add_instance(
                Transform3D::from_trs(
                    Vec3::new(
                        rng.f32_range(-30.0, 30.0),
                        rng.f32_range(-20.0, 20.0),
                        rng.f32_range(-80.0, 20.0),
                    ),
                    Quat::from_axis_angle(Vec3::Y, FRAC_PI_4),
                    Vec3::ONE,
                ),
                [1.0, 0.5, 0.25, 1.0],
            );
        }
        let cam = Camera::perspective(
            Vec3::new(0.0, 4.0, 25.0),
            Vec3::ZERO,
            Vec3::Y,
            PI / 3.0,
            16.0 / 9.0,
            0.5,
            100.0,
        );
        let frustum = cam.frustum();
        const ITERS: usize = 20;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                let b = baseline_scene::pack_culled_ref(
                    bounds,
                    &inst.instances,
                    &Mat4::IDENTITY,
                    &frustum,
                );
                acc += b.visible_count;
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                let b = inst.pack_culled(&Mat4::IDENTITY, &frustum);
                acc2 += b.visible_count;
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "instanced_pack_culled (8192 inst x20)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 6. compute_csm_splits (4 cascades x 2000)
    {
        let cam = Camera::perspective(
            Vec3::new(0.0, 8.0, 30.0),
            Vec3::ZERO,
            Vec3::Y,
            PI / 3.0,
            16.0 / 9.0,
            0.5,
            250.0,
        );
        let ldir = Vec3::new(-0.4, -1.0, -0.3);
        const ITERS: usize = 2000;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..ITERS {
                let c = baseline_scene::compute_csm_splits_ref(&cam, ldir, 0.65, 10.0);
                acc += c[3].light_view_proj.m[0];
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0.0f32;
            for _ in 0..ITERS {
                let c = compute_csm_splits(&cam, ldir, 0.65, 10.0);
                acc2 += c[3].light_view_proj.m[0];
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "compute_csm_splits (4 cascades x2000)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 7. parse_glb (rich scene: 256 nodes, 16 meshes x 512 verts, extras)
    {
        let glb = build_synthetic_rich_glb(256, 16, 512, true);
        const ITERS: usize = 10;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                let s = baseline_gltf::parse_glb_ref(black_box(&glb)).unwrap();
                acc += s.nodes.len() + s.meshes.len();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                let s = parse_glb(black_box(&glb)).unwrap();
                acc2 += s.nodes.len() + s.meshes.len();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "parse_glb rich (256n/16m/8192v x10)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 8. parse_glb deep 2000-node hierarchy (O(N^2) -> O(N) cycle check + zero-DOM JSON)
    {
        let deep_glb = build_deep_chain_glb(2000);
        const ITERS: usize = 5;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                let s = baseline_gltf::parse_glb_ref(black_box(&deep_glb)).unwrap();
                acc += s.nodes.len();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                let s = parse_glb(black_box(&deep_glb)).unwrap();
                acc2 += s.nodes.len();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "parse_glb deep chain (2000 nodes x5)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 9. GltfWebScene::compute_world_matrices (2000 root nodes: O(N^2) -> O(N))
    {
        let mut scene = GltfWebScene::default();
        for i in 0..2000 {
            scene.nodes.push(GltfNode {
                name: format!("r{i}"),
                translation: [i as f32, 0.0, 0.0],
                ..GltfNode::default()
            });
            scene.root_nodes.push(i);
        }
        const ITERS: usize = 20;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0.0f32;
            for _ in 0..ITERS {
                let w = baseline_gltf::compute_world_matrices_ref(black_box(&scene));
                acc += w[1999][3][0];
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0.0f32;
            for _ in 0..ITERS {
                let w = scene.compute_world_matrices();
                acc2 += w[1999][3][0];
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "gltf_world_matrices (2000 roots x20)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }

    // 10. GltfWebScene::build_threejs_renderables
    {
        let glb = build_synthetic_rich_glb(128, 8, 1024, false);
        let scene = parse_glb(&glb).unwrap();
        const ITERS: usize = 10;
        let mut t_base = Vec::with_capacity(TRIALS);
        let mut t_opt = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for _ in 0..ITERS {
                let r = baseline_gltf::build_threejs_renderables_ref(black_box(&scene));
                acc += r.len();
            }
            black_box(acc);
            t_base.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut acc2 = 0usize;
            for _ in 0..ITERS {
                let r = scene.build_threejs_renderables();
                acc2 += r.len();
            }
            black_box(acc2);
            t_opt.push(t1.elapsed().as_nanos());
        }
        let mb = median_ns(t_base);
        let mo = median_ns(t_opt).max(1);
        println!(
            "{:<44} {:>9.1} us {:>9.1} us {:>9.2}x",
            "gltf_build_renderables (128n/1024v x10)",
            mb as f64 / 1e3,
            mo as f64 / 1e3,
            mb as f64 / mo as f64
        );
    }
    println!("{}", "=".repeat(82));
}
