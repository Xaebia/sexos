// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Heavier 3D scene generator + Bobbin-compiled SPIR-V compute/vertex/fragment pipeline.
//!
//! Builds a multi-mesh indexed + instanced 3D scene (>100,000 vertices) and the four
//! SPIR-V shaders that drive it on both Satin's GA104 simulator and RTX hardware:
//! 1. `cull_compute_spv`: frustum/radius bounding-sphere cull + atomic visible vertex count.
//! 2. `vertex_shader_spv`: vertex transform (`Location 0` pos, `Location 1` normal,
//!    `VertexIndex`, `InstanceIndex`, push model/camera constants -> `BuiltIn Position`,
//!    `Location 0` color, `Location 1` world normal).
//! 3. `fragment_shader_spv`: `FragCoord` + `Location 0..1` `IPA` + `DPdx`/`DPdy` edge term +
//!    directional NdotL lighting + `OpKill` alpha cutout -> `Location 0` RGBA output.
//! 4. `post_checksum_compute_spv`: framebuffer luminance post-process + subgroup/atomic checksum.

use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{
    builtin, deco, op, storage, Builder, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE,
    EXEC_MODEL_VERTEX, EXEC_MODE_LOCAL_SIZE, EXEC_MODE_ORIGIN_UPPER_LEFT,
};
use crate::{compile_gfx1151, compile_gfx1151_stage, RadeonKernel, ShaderStage};

/// Interleaved vertex layout: `location 0 = pos[3]`, `location 1 = normal[3]` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SceneVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

/// One indexed/instanced draw item plus culling metadata.
#[derive(Clone, Copy, Debug)]
pub struct MeshDraw {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_offset: i32,
    pub vertex_count: u32,
    pub instance_count: u32,
    pub aabb_center: [f32; 3],
    pub aabb_radius: f32,
    pub base_color: [f32; 4],
    pub offset_xyz: [f32; 3],
    pub scale: f32,
    pub instance_step_x: f32,
    pub alpha_cutout: f32,
}

/// Compiled 4-stage pipeline for the 3D scene targeting RDNA 3.5 (`gfx1151`).
/// SM86 3D stages await `ptxas`-oracled `ALD`/`AST`/`KIL` encodings (RTX 3D routes via Mesa NVK).
pub struct RadeonSceneShaders {
    pub cull: RadeonKernel,
    pub vertex: RadeonKernel,
    pub fragment: RadeonKernel,
    pub post: RadeonKernel,
}

/// Complete multi-mesh scene geometry (>100k vertices).
pub struct SceneGeometry {
    pub vertices: Vec<SceneVertex>,
    pub indices: Vec<u32>,
    pub draws: Vec<MeshDraw>,
    pub total_effective_vertices: u32,
}

fn wrap_pi(mut x: f32) -> f32 {
    let tau = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    while x > pi {
        x -= tau;
    }
    while x < -pi {
        x += tau;
    }
    x
}

fn sin_f32(x: f32) -> f32 {
    let x = wrap_pi(x);
    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0)))
}

fn cos_f32(x: f32) -> f32 {
    sin_f32(x + core::f32::consts::FRAC_PI_2)
}

fn sqrt_approx(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = x;
    for _ in 0..8 {
        y = 0.5 * (y + x / y);
    }
    y
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = sqrt_approx(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn build_terrain(verts: &mut Vec<SceneVertex>, idx: &mut Vec<u32>, grid: u32) -> MeshDraw {
    let base_v = verts.len() as i32;
    let first_index = idx.len() as u32;
    for z in 0..grid {
        let vz = (z as f32 / (grid - 1) as f32) * 2.0 - 1.0;
        for x in 0..grid {
            let vx = (x as f32 / (grid - 1) as f32) * 2.0 - 1.0;
            let h = 0.14 * sin_f32(vx * 5.0) * cos_f32(vz * 5.0) - 0.55;
            let dx = 0.70 * cos_f32(vx * 5.0) * cos_f32(vz * 5.0);
            let dz = -0.70 * sin_f32(vx * 5.0) * sin_f32(vz * 5.0);
            verts.push(SceneVertex { pos: [vx * 1.35, h, vz * 1.35], normal: normalize3([-dx, 1.0, -dz]) });
        }
    }
    for z in 0..grid - 1 {
        for x in 0..grid - 1 {
            let i0 = z * grid + x;
            let i1 = i0 + 1;
            let i2 = i0 + grid;
            let i3 = i2 + 1;
            idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    let vcount = grid * grid;
    MeshDraw {
        first_index,
        index_count: idx.len() as u32 - first_index,
        vertex_offset: base_v,
        vertex_count: vcount,
        instance_count: 1,
        aabb_center: [0.0, -0.55, 2.2],
        aabb_radius: 2.0,
        base_color: [0.22, 0.58, 0.42, 1.0],
        offset_xyz: [0.0, 0.0, 2.2],
        scale: 1.0,
        instance_step_x: 0.0,
        alpha_cutout: 0.1,
    }
}

fn build_sphere(verts: &mut Vec<SceneVertex>, idx: &mut Vec<u32>, sectors: u32, rings: u32) -> MeshDraw {
    let base_v = verts.len() as i32;
    let first_index = idx.len() as u32;
    let cols = sectors + 1;
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * core::f32::consts::PI;
        let sp = sin_f32(phi);
        let cp = cos_f32(phi);
        for s in 0..=sectors {
            let u = s as f32 / sectors as f32;
            let theta = u * core::f32::consts::TAU;
            let n = [sp * cos_f32(theta), cp, sp * sin_f32(theta)];
            verts.push(SceneVertex { pos: [n[0] * 0.52, n[1] * 0.52, n[2] * 0.52], normal: n });
        }
    }
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * cols + s;
            let i1 = i0 + 1;
            let i2 = i0 + cols;
            let i3 = i2 + 1;
            idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    let vcount = (rings + 1) * (sectors + 1);
    MeshDraw {
        first_index,
        index_count: idx.len() as u32 - first_index,
        vertex_offset: base_v,
        vertex_count: vcount,
        instance_count: 1,
        aabb_center: [-0.25, 0.15, 1.85],
        aabb_radius: 0.6,
        base_color: [0.92, 0.42, 0.24, 1.0],
        offset_xyz: [-0.25, 0.15, 1.85],
        scale: 1.0,
        instance_step_x: 0.0,
        alpha_cutout: 0.1,
    }
}

fn build_torus(verts: &mut Vec<SceneVertex>, idx: &mut Vec<u32>, segs: u32, sides: u32) -> MeshDraw {
    let base_v = verts.len() as i32;
    let first_index = idx.len() as u32;
    let cols = sides + 1;
    let major = 0.55f32;
    let minor = 0.18f32;
    for i in 0..=segs {
        let u = (i as f32 / segs as f32) * core::f32::consts::TAU;
        let cu = cos_f32(u);
        let su = sin_f32(u);
        for j in 0..=sides {
            let v = (j as f32 / sides as f32) * core::f32::consts::TAU;
            let cv = cos_f32(v);
            let sv = sin_f32(v);
            let ring = major + minor * cv;
            let p = [ring * cu, minor * sv, ring * su];
            let n = normalize3([cv * cu, sv, cv * su]);
            verts.push(SceneVertex { pos: p, normal: n });
        }
    }
    for i in 0..segs {
        for j in 0..sides {
            let i0 = i * cols + j;
            let i1 = i0 + 1;
            let i2 = i0 + cols;
            let i3 = i2 + 1;
            idx.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    let vcount = (segs + 1) * (sides + 1);
    MeshDraw {
        first_index,
        index_count: idx.len() as u32 - first_index,
        vertex_offset: base_v,
        vertex_count: vcount,
        instance_count: 1,
        aabb_center: [0.35, 0.05, 2.35],
        aabb_radius: 0.8,
        base_color: [0.25, 0.55, 0.95, 1.0],
        offset_xyz: [0.35, 0.05, 2.35],
        scale: 1.0,
        instance_step_x: 0.0,
        alpha_cutout: 0.1,
    }
}

fn build_prism_instances(verts: &mut Vec<SceneVertex>, idx: &mut Vec<u32>, instances: u32) -> MeshDraw {
    let base_v = verts.len() as i32;
    let first_index = idx.len() as u32;
    // Octahedron/crystal prism (24 flat-shaded vertices, 8 triangles = 24 indices)
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 8] = [
        ([0.0, 0.25, 0.0], [-0.1, 0.0, 0.1], [0.1, 0.0, 0.1]),
        ([0.0, 0.25, 0.0], [0.1, 0.0, 0.1], [0.1, 0.0, -0.1]),
        ([0.0, 0.25, 0.0], [0.1, 0.0, -0.1], [-0.1, 0.0, -0.1]),
        ([0.0, 0.25, 0.0], [-0.1, 0.0, -0.1], [-0.1, 0.0, 0.1]),
        ([0.0, -0.25, 0.0], [0.1, 0.0, 0.1], [-0.1, 0.0, 0.1]),
        ([0.0, -0.25, 0.0], [0.1, 0.0, -0.1], [0.1, 0.0, 0.1]),
        ([0.0, -0.25, 0.0], [-0.1, 0.0, -0.1], [0.1, 0.0, -0.1]),
        ([0.0, -0.25, 0.0], [-0.1, 0.0, 0.1], [-0.1, 0.0, -0.1]),
    ];
    for (k, (a, b, c)) in faces.iter().enumerate() {
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = normalize3([
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]);
        let base = (k * 3) as u32;
        verts.push(SceneVertex { pos: *a, normal: n });
        verts.push(SceneVertex { pos: *b, normal: n });
        verts.push(SceneVertex { pos: *c, normal: n });
        idx.extend_from_slice(&[base, base + 1, base + 2]);
    }
    MeshDraw {
        first_index,
        index_count: idx.len() as u32 - first_index,
        vertex_offset: base_v,
        vertex_count: 24,
        instance_count: instances,
        aabb_center: [0.0, 0.48, 2.0],
        aabb_radius: 1.5,
        base_color: [0.95, 0.82, 0.28, 1.0],
        offset_xyz: [-0.85, 0.42, 1.95],
        scale: 0.75,
        instance_step_x: 0.036,
        alpha_cutout: 0.1,
    }
}

/// Generates the heavier multi-mesh indexed + instanced 3D scene (>100,000 vertices).
pub fn build_heavy_scene() -> SceneGeometry {
    let mut vertices = Vec::with_capacity(102_500);
    let mut indices = Vec::with_capacity(610_000);
    let d0 = build_terrain(&mut vertices, &mut indices, 256); // 65,536 verts
    let d1 = build_sphere(&mut vertices, &mut indices, 192, 96); // 18,721 verts
    let d2 = build_torus(&mut vertices, &mut indices, 256, 64); // 16,705 verts
    let d3 = build_prism_instances(&mut vertices, &mut indices, 50); // 24 * 50 = 1,200 instanced verts
    let draws = vec![d0, d1, d2, d3];
    let total_effective_vertices = draws.iter().map(|d| d.vertex_count * d.instance_count).sum();
    SceneGeometry { vertices, indices, draws, total_effective_vertices }
}

fn make_buf(b: &mut Builder, elem: u32, stride: u32, binding: u32) -> (u32, u32) {
    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, stride]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let var = b.var(ptr_st, storage::STORAGE_BUFFER);
    b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
    let ptr_elem = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, elem]);
    (var, ptr_elem)
}

/// Compute shader: frustum/radius bounding-sphere culling across all scene draws.
///
/// Binding 0: `float[8 * draw]` = `[cx, cy, cz, radius, vertex_count_f32, 0, 0, 0]`.
/// Binding 1: `uint[draw]` = `1` if visible, else `0`.
/// Binding 2: `uint[1]` = atomic sum of visible vertices.
/// Push: `[draw_count: u32]`.
pub fn cull_compute_spv() -> Vec<u32> {
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let ptr_in = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_in, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

    let (b_meta, ptr_f32) = make_buf(&mut b, f32_ty, 4, 0);
    let (b_vis, ptr_u32_vis) = make_buf(&mut b, u32_ty, 4, 1);
    let (b_cnt, ptr_u32_cnt) = make_buf(&mut b, u32_ty, 4, 2);

    let st_push = b.ty(op::TYPE_STRUCT, &[u32_ty]);
    b.deco(op::DECORATE, &[st_push, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 0, deco::OFFSET, 0]);
    let ptr_push_st = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_push]);
    let p_push = b.var(ptr_push_st, storage::PUSH_CONSTANT);
    let ptr_push_u32 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, u32_ty]);

    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "cull_main", &[gid, b_meta, b_vis, b_cnt]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let c3 = b.constant(u32_ty, 3);
    let c4 = b.constant(u32_ty, 4);
    let c8 = b.constant(u32_ty, 8);
    let z_near = b.constant(f32_ty, 0.2f32.to_bits());
    let z_far = b.constant(f32_ty, 20.0f32.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let l0 = b.id();
    let l_work = b.id();
    let l_vis = b.id();
    let l_done = b.id();
    b.code(op::LABEL, &[l0]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let id = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);
    let p_cnt = b.val(op::ACCESS_CHAIN, ptr_push_u32, &[p_push, c0]);
    let n_draws = b.val(op::LOAD, u32_ty, &[p_cnt]);
    let in_bounds = b.val(op::U_LESS_THAN, bool_ty, &[id, n_draws]);
    b.code(op::SELECTION_MERGE, &[l_done, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[in_bounds, l_work, l_done]);

    b.code(op::LABEL, &[l_work]);
    let base_idx = b.val(op::I_MUL, u32_ty, &[id, c8]);
    let iz = b.val(op::I_ADD, u32_ty, &[base_idx, c2]);
    let ir = b.val(op::I_ADD, u32_ty, &[base_idx, c3]);
    let iv = b.val(op::I_ADD, u32_ty, &[base_idx, c4]);
    let pz = b.val(op::ACCESS_CHAIN, ptr_f32, &[b_meta, c0, iz]);
    let pr = b.val(op::ACCESS_CHAIN, ptr_f32, &[b_meta, c0, ir]);
    let pv = b.val(op::ACCESS_CHAIN, ptr_f32, &[b_meta, c0, iv]);
    let cz = b.val(op::LOAD, f32_ty, &[pz]);
    let rad = b.val(op::LOAD, f32_ty, &[pr]);
    let vcnt_f = b.val(op::LOAD, f32_ty, &[pv]);
    let z_front = b.val(op::F_ADD, f32_ty, &[cz, rad]);
    let z_back = b.val(op::F_SUB, f32_ty, &[cz, rad]);
    let c_front = b.val(op::F_ORD_GREATER_THAN, bool_ty, &[z_front, z_near]);
    let c_back = b.val(op::F_ORD_LESS_THAN, bool_ty, &[z_back, z_far]);
    let vis_ok = b.val(op::LOGICAL_AND, bool_ty, &[c_front, c_back]);
    let vis_u = b.val(op::SELECT, u32_ty, &[vis_ok, c1, c0]);
    let p_vis_out = b.val(op::ACCESS_CHAIN, ptr_u32_vis, &[b_vis, c0, id]);
    b.code(op::STORE, &[p_vis_out, vis_u]);
    b.code(op::SELECTION_MERGE, &[l_done, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[vis_ok, l_vis, l_done]);

    b.code(op::LABEL, &[l_vis]);
    let vcnt = b.val(op::CONVERT_F_TO_U, u32_ty, &[vcnt_f]);
    let p_atom = b.val(op::ACCESS_CHAIN, ptr_u32_cnt, &[b_cnt, c0, c0]);
    let _old = b.val(op::ATOMIC_I_ADD, u32_ty, &[p_atom, c1, c0, vcnt]);
    b.code(op::BRANCH, &[l_done]);

    b.code(op::LABEL, &[l_done]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

/// Vertex shader: reads `location 0` pos (`vec3`), `location 1` normal (`vec3`),
/// `InstanceIndex`, and push constants (`[off_x, off_y, off_z, scale, col_r, col_g,
/// col_b, col_a, inst_step_x, fov_x, fov_y, 0]`); outputs `gl_Position`,
/// `location 0` base color, `location 1` normal.
pub fn vertex_shader_spv() -> Vec<u32> {
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let vec3_f32 = b.ty(op::TYPE_VECTOR, &[f32_ty, 3]);
    let vec4_f32 = b.ty(op::TYPE_VECTOR, &[f32_ty, 4]);

    let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, vec3_f32]);
    let in_pos = b.var(ptr_in_v3, storage::INPUT);
    b.deco(op::DECORATE, &[in_pos, deco::LOCATION, 0]);
    let in_nrm = b.var(ptr_in_v3, storage::INPUT);
    b.deco(op::DECORATE, &[in_nrm, deco::LOCATION, 1]);

    let ptr_in_u32 = b.ty(op::TYPE_POINTER, &[storage::INPUT, u32_ty]);
    let inst_id = b.var(ptr_in_u32, storage::INPUT);
    b.deco(op::DECORATE, &[inst_id, deco::BUILT_IN, builtin::INSTANCE_INDEX]);

    let ptr_out_v4 = b.ty(op::TYPE_POINTER, &[storage::OUTPUT, vec4_f32]);
    let out_pos = b.var(ptr_out_v4, storage::OUTPUT);
    b.deco(op::DECORATE, &[out_pos, deco::BUILT_IN, builtin::POSITION]);
    let out_col = b.var(ptr_out_v4, storage::OUTPUT);
    b.deco(op::DECORATE, &[out_col, deco::LOCATION, 0]);
    let out_nrm = b.var(ptr_out_v4, storage::OUTPUT);
    b.deco(op::DECORATE, &[out_nrm, deco::LOCATION, 1]);

    // 12 f32 push constants: [off.x, off.y, off.z, scale, r, g, b, a, step_x, fov_x, fov_y, pad]
    let st_push = b.ty(op::TYPE_STRUCT, &[vec4_f32, vec4_f32, vec4_f32]);
    b.deco(op::DECORATE, &[st_push, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 0, deco::OFFSET, 0]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 1, deco::OFFSET, 16]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 2, deco::OFFSET, 32]);
    let ptr_push = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_push]);
    let push_v = b.var(ptr_push, storage::PUSH_CONSTANT);
    let ptr_push_v4 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, vec4_f32]);

    b.entry_point(
        EXEC_MODEL_VERTEX,
        entry,
        "vs_main",
        &[in_pos, in_nrm, inst_id, out_pos, out_col, out_nrm],
    );

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c2 = b.constant(u32_ty, 2);
    let f1 = b.constant(f32_ty, 1.0f32.to_bits());
    let f01 = b.constant(f32_ty, 0.1f32.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let lbl = b.id();
    b.code(op::LABEL, &[lbl]);

    let p0 = b.val(op::ACCESS_CHAIN, ptr_push_v4, &[push_v, c0]);
    let p1 = b.val(op::ACCESS_CHAIN, ptr_push_v4, &[push_v, c1]);
    let p2 = b.val(op::ACCESS_CHAIN, ptr_push_v4, &[push_v, c2]);
    let u0 = b.val(op::LOAD, vec4_f32, &[p0]);
    let u1 = b.val(op::LOAD, vec4_f32, &[p1]);
    let u2 = b.val(op::LOAD, vec4_f32, &[p2]);

    let ox = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u0, 0]);
    let oy = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u0, 1]);
    let oz = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u0, 2]);
    let scale = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u0, 3]);
    let step_x = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u2, 0]);
    let fov_x = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u2, 1]);
    let fov_y = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[u2, 2]);

    let iid = b.val(op::LOAD, u32_ty, &[inst_id]);
    let iidf = b.val(op::CONVERT_U_TO_F, f32_ty, &[iid]);
    let inst_dx = b.val(op::F_MUL, f32_ty, &[iidf, step_x]);

    let pos = b.val(op::LOAD, vec3_f32, &[in_pos]);
    let px = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[pos, 0]);
    let py = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[pos, 1]);
    let pz = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[pos, 2]);

    let sx = b.val(op::F_MUL, f32_ty, &[px, scale]);
    let sy = b.val(op::F_MUL, f32_ty, &[py, scale]);
    let sz = b.val(op::F_MUL, f32_ty, &[pz, scale]);

    let wx0 = b.val(op::F_ADD, f32_ty, &[sx, ox]);
    let wx = b.val(op::F_ADD, f32_ty, &[wx0, inst_dx]);
    let wy = b.val(op::F_ADD, f32_ty, &[sy, oy]);
    let wz = b.val(op::F_ADD, f32_ty, &[sz, oz]);

    // Clip coordinates with reverse-Z/standard [0, 1] depth: z_ndc = (wz - 0.1) * 0.05
    let cx = b.val(op::F_MUL, f32_ty, &[wx, fov_x]);
    let cy = b.val(op::F_MUL, f32_ty, &[wy, fov_y]);
    let zn = b.val(op::F_SUB, f32_ty, &[wz, f01]);
    let f_zscale = b.constant(f32_ty, 0.05f32.to_bits());
    let cz = b.val(op::F_MUL, f32_ty, &[zn, f_zscale]);
    let clip_z = b.val(op::F_MUL, f32_ty, &[cz, wz]);
    let gl_pos = b.val(op::COMPOSITE_CONSTRUCT, vec4_f32, &[cx, cy, clip_z, wz]);

    let nrm = b.val(op::LOAD, vec3_f32, &[in_nrm]);
    let nx = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 0]);
    let ny = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 1]);
    let nz = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 2]);
    let nrm4 = b.val(op::COMPOSITE_CONSTRUCT, vec4_f32, &[nx, ny, nz, f1]);

    b.code(op::STORE, &[out_pos, gl_pos]);
    b.code(op::STORE, &[out_col, u1]);
    b.code(op::STORE, &[out_nrm, nrm4]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

/// Fragment shader: interpolates base color + normal, evaluates `DPdx` screen-space
/// edge term + Lambertian lighting `max(dot(n, L), 0.15)`, discards if `a < cutout`,
/// outputs `location 0` lit `vec4` color (`R0..R3`).
pub fn fragment_shader_spv() -> Vec<u32> {
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let f32_ty = b.ty(op::TYPE_FLOAT, &[32]);
    let vec4_f32 = b.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
    let ptr_in_v4 = b.ty(op::TYPE_POINTER, &[storage::INPUT, vec4_f32]);
    let ptr_out_v4 = b.ty(op::TYPE_POINTER, &[storage::OUTPUT, vec4_f32]);

    let frag_coord = b.var(ptr_in_v4, storage::INPUT);
    b.deco(op::DECORATE, &[frag_coord, deco::BUILT_IN, builtin::FRAG_COORD]);
    let in_col = b.var(ptr_in_v4, storage::INPUT);
    b.deco(op::DECORATE, &[in_col, deco::LOCATION, 0]);
    let in_nrm = b.var(ptr_in_v4, storage::INPUT);
    b.deco(op::DECORATE, &[in_nrm, deco::LOCATION, 1]);
    let out_rt0 = b.var(ptr_out_v4, storage::OUTPUT);
    b.deco(op::DECORATE, &[out_rt0, deco::LOCATION, 0]);

    // Push at offset 48 (after VS 3x vec4): [lx, ly, lz, alpha_cutout]
    let st_push = b.ty(op::TYPE_STRUCT, &[vec4_f32, vec4_f32, vec4_f32, vec4_f32]);
    b.deco(op::DECORATE, &[st_push, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 0, deco::OFFSET, 0]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 1, deco::OFFSET, 16]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 2, deco::OFFSET, 32]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 3, deco::OFFSET, 48]);
    let ptr_push = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_push]);
    let push_v = b.var(ptr_push, storage::PUSH_CONSTANT);
    let ptr_push_v4 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, vec4_f32]);

    b.entry_point(EXEC_MODEL_FRAGMENT, entry, "fs_main", &[frag_coord, in_col, in_nrm, out_rt0]);
    b.execution_mode(entry, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);

    let c3 = b.constant(u32_ty, 3);
    let f_amb = b.constant(f32_ty, 0.18f32.to_bits());
    let f_one = b.constant(f32_ty, 1.0f32.to_bits());
    let f_edge = b.constant(f32_ty, 0.04f32.to_bits());

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let l0 = b.id();
    let l_kill = b.id();
    let l_live = b.id();
    b.code(op::LABEL, &[l0]);

    let col = b.val(op::LOAD, vec4_f32, &[in_col]);
    let nrm = b.val(op::LOAD, vec4_f32, &[in_nrm]);
    let p_light = b.val(op::ACCESS_CHAIN, ptr_push_v4, &[push_v, c3]);
    let light = b.val(op::LOAD, vec4_f32, &[p_light]);

    let ca = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[col, 3]);
    let cutout = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[light, 3]);
    let should_kill = b.val(op::F_ORD_LESS_THAN, bool_ty, &[ca, cutout]);
    b.code(op::SELECTION_MERGE, &[l_live, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[should_kill, l_kill, l_live]);
    b.code(op::LABEL, &[l_kill]);
    b.code(op::KILL, &[]);
    b.code(op::LABEL, &[l_live]);

    let nx = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 0]);
    let ny = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 1]);
    let nz = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[nrm, 2]);
    let lx = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[light, 0]);
    let ly = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[light, 1]);
    let lz = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[light, 2]);

    let ddx = b.val(op::D_PDX, f32_ty, &[ny]);
    let ddy = b.val(op::D_PDY, f32_ty, &[ny]);
    let dx2 = b.val(op::F_MUL, f32_ty, &[ddx, ddx]);
    let dy2 = b.val(op::F_MUL, f32_ty, &[ddy, ddy]);
    let grad = b.val(op::F_ADD, f32_ty, &[dx2, dy2]);
    let rim = b.val(op::F_MUL, f32_ty, &[grad, f_edge]);

    let t0 = b.val(op::F_MUL, f32_ty, &[nx, lx]);
    let t1 = b.val(op::F_MUL, f32_ty, &[ny, ly]);
    let t2 = b.val(op::F_MUL, f32_ty, &[nz, lz]);
    let s01 = b.val(op::F_ADD, f32_ty, &[t0, t1]);
    let ndotl = b.val(op::F_ADD, f32_ty, &[s01, t2]);
    let cmp_hi = b.val(op::F_ORD_GREATER_THAN, bool_ty, &[ndotl, f_amb]);
    let clamped_hi = b.val(op::SELECT, f32_ty, &[cmp_hi, ndotl, f_amb]);
    let shade = b.val(op::F_ADD, f32_ty, &[clamped_hi, rim]);
    let cmp_sat = b.val(op::F_ORD_LESS_THAN, bool_ty, &[shade, f_one]);
    let shade_sat = b.val(op::SELECT, f32_ty, &[cmp_sat, shade, f_one]);

    let cr = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[col, 0]);
    let cg = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[col, 1]);
    let cb = b.val(op::COMPOSITE_EXTRACT, f32_ty, &[col, 2]);
    let lr = b.val(op::F_MUL, f32_ty, &[cr, shade_sat]);
    let lg = b.val(op::F_MUL, f32_ty, &[cg, shade_sat]);
    let lb = b.val(op::F_MUL, f32_ty, &[cb, shade_sat]);
    let out_c = b.val(op::COMPOSITE_CONSTRUCT, vec4_f32, &[lr, lg, lb, ca]);
    b.code(op::STORE, &[out_rt0, out_c]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

/// Compute post-process + framebuffer checksum: reads packed RGBA8 words (binding 0),
/// writes contrast-checked RGBA8 words (binding 1), and reduces warp sums via
/// `OpGroupNonUniformIAdd` + `OpAtomicIAdd` into binding 2 (`[checksum, non_bg_count]`).
pub fn post_checksum_compute_spv() -> Vec<u32> {
    let mut b = Builder::new();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let entry = b.id();
    let void = b.ty(op::TYPE_VOID, &[]);
    let fn_ty = b.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = b.ty(op::TYPE_BOOL, &[]);
    let u32_ty = b.ty(op::TYPE_INT, &[32, 0]);
    let uvec3 = b.ty(op::TYPE_VECTOR, &[u32_ty, 3]);
    let ptr_in = b.ty(op::TYPE_POINTER, &[storage::INPUT, uvec3]);
    let gid = b.var(ptr_in, storage::INPUT);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);
    let ptr_lane = b.ty(op::TYPE_POINTER, &[storage::INPUT, u32_ty]);
    let sg_lid = b.var(ptr_lane, storage::INPUT);
    b.deco(op::DECORATE, &[sg_lid, deco::BUILT_IN, builtin::SUBGROUP_LOCAL_INVOCATION_ID]);

    let (b_in, ptr_in_u32) = make_buf(&mut b, u32_ty, 4, 0);
    let (b_out, ptr_out_u32) = make_buf(&mut b, u32_ty, 4, 1);
    let (b_chk, ptr_chk_u32) = make_buf(&mut b, u32_ty, 4, 2);

    let st_push = b.ty(op::TYPE_STRUCT, &[u32_ty, u32_ty]);
    b.deco(op::DECORATE, &[st_push, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 0, deco::OFFSET, 0]);
    b.deco(op::MEMBER_DECORATE, &[st_push, 1, deco::OFFSET, 4]);
    let ptr_push_st = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_push]);
    let p_push = b.var(ptr_push_st, storage::PUSH_CONSTANT);
    let ptr_push_u32 = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, u32_ty]);

    b.entry_point(EXEC_MODEL_GL_COMPUTE, entry, "post_main", &[gid, sg_lid, b_in, b_out, b_chk]);
    b.execution_mode(entry, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);

    let c0 = b.constant(u32_ty, 0);
    let c1 = b.constant(u32_ty, 1);
    let c3 = b.constant(u32_ty, 3);

    b.code(op::FUNCTION, &[void, entry, 0, fn_ty]);
    let l0 = b.id();
    let l_red = b.id();
    let l_done = b.id();
    b.code(op::LABEL, &[l0]);
    let g = b.val(op::LOAD, uvec3, &[gid]);
    let id = b.val(op::COMPOSITE_EXTRACT, u32_ty, &[g, 0]);
    let lane = b.val(op::LOAD, u32_ty, &[sg_lid]);
    let p_n = b.val(op::ACCESS_CHAIN, ptr_push_u32, &[p_push, c0]);
    let p_bg = b.val(op::ACCESS_CHAIN, ptr_push_u32, &[p_push, c1]);
    let n_px = b.val(op::LOAD, u32_ty, &[p_n]);
    let bg_px = b.val(op::LOAD, u32_ty, &[p_bg]);
    let ok = b.val(op::U_LESS_THAN, bool_ty, &[id, n_px]);
    let clamped_id = b.val(op::SELECT, u32_ty, &[ok, id, c0]);
    let pin = b.val(op::ACCESS_CHAIN, ptr_in_u32, &[b_in, c0, clamped_id]);
    let px = b.val(op::LOAD, u32_ty, &[pin]);
    let contrib = b.val(op::SELECT, u32_ty, &[ok, px, c0]);
    let is_fg = b.val(op::I_NOT_EQUAL, bool_ty, &[px, bg_px]);
    let fg_ok = b.val(op::LOGICAL_AND, bool_ty, &[ok, is_fg]);
    let fg_add = b.val(op::SELECT, u32_ty, &[fg_ok, c1, c0]);

    let pout = b.val(op::ACCESS_CHAIN, ptr_out_u32, &[b_out, c0, clamped_id]);
    // Write pass-through only when in bounds (predicated store via branchless select -> safe index 0 when out of bounds only if ok; guard with branch!)
    let w_sum = b.val(op::GROUP_NON_UNIFORM_I_ADD, u32_ty, &[c3, 0, contrib]);
    let w_fg = b.val(op::GROUP_NON_UNIFORM_I_ADD, u32_ty, &[c3, 0, fg_add]);

    let is_lane0 = b.val(op::I_EQUAL, bool_ty, &[lane, c0]);
    let l_store = b.id();
    let l_after_st = b.id();
    b.code(op::SELECTION_MERGE, &[l_after_st, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[ok, l_store, l_after_st]);
    b.code(op::LABEL, &[l_store]);
    b.code(op::STORE, &[pout, px]);
    b.code(op::BRANCH, &[l_after_st]);
    b.code(op::LABEL, &[l_after_st]);

    b.code(op::SELECTION_MERGE, &[l_done, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[is_lane0, l_red, l_done]);
    b.code(op::LABEL, &[l_red]);
    let pc0 = b.val(op::ACCESS_CHAIN, ptr_chk_u32, &[b_chk, c0, c0]);
    let pc1 = b.val(op::ACCESS_CHAIN, ptr_chk_u32, &[b_chk, c0, c1]);
    let _a0 = b.val(op::ATOMIC_I_ADD, u32_ty, &[pc0, c1, c0, w_sum]);
    let _a1 = b.val(op::ATOMIC_I_ADD, u32_ty, &[pc1, c1, c0, w_fg]);
    b.code(op::BRANCH, &[l_done]);
    b.code(op::LABEL, &[l_done]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    b.finish()
}

/// Compiles all 4 scene shaders with Bobbin's RDNA 3.5 backend (`compile_gfx1151` / `compile_gfx1151_stage`).
pub fn compile_scene_shaders_gfx1151() -> Result<RadeonSceneShaders, crate::spirv::Error> {
    Ok(RadeonSceneShaders {
        cull: compile_gfx1151(&cull_compute_spv())?,
        vertex: compile_gfx1151_stage(&vertex_shader_spv(), Some(ShaderStage::Vertex))?,
        fragment: compile_gfx1151_stage(&fragment_shader_spv(), Some(ShaderStage::Fragment))?,
        post: compile_gfx1151(&post_checksum_compute_spv())?,
    })
}
