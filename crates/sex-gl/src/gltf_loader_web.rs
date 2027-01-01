// SPDX-License-Identifier: GPL-3.0-only
//! Zero-dependency glTF 2.0 `.glb` binary container parser & scene builder
//! (`#![no_std]` + `alloc`).
//!
//! Parses binary glTF 2.0 (`.glb`) assets directly in pure Rust with strict
//! bounds checking and zero external JSON/glTF dependencies:
//! - Validates the 12-byte `glTF` v2 header (`magic`, `version == 2`, total
//!   declared `length`) and `JSON` / `BIN` chunk headers with overflow-safe
//!   bounds checks.
//! - Extracts mesh primitives (`POSITION`, `NORMAL`, `TEXCOORD_0`, `indices`
//!   supporting `UNSIGNED_BYTE`, `UNSIGNED_SHORT`, and `UNSIGNED_INT`).
//! - Extracts PBR metallic-roughness materials ([`GltfPbrMaterial`]) and maps
//!   them directly to [`ThreeMaterial::Standard`] ([`MeshStandardMaterial`]).
//! - Reconstructs the node TRS hierarchy ([`GltfNode`]), world transforms,
//!   skinning joints + inverse bind matrices ([`GltfSkin`]), and keyframe
//!   animation channels ([`GltfAnimChannel`]) with linear / step / slerp
//!   evaluation.
//! - Produces [`ThreeJsMesh`]-ready renderables for
//!   [`crate::canvas_gl_bridge::Canvas3dContext::render_threejs_pass`].

use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::canvas_gl_bridge::{ThreeJsMesh, ThreeJsVertex};
use crate::threejs_materials::{
    clamp01, cross3, mat4_identity, sub3, MeshStandardMaterial, ThreeMaterial,
};
use crate::webxr_stereo::quat_slerp;

// ============================================================================
// 1. GLB Container Constants & Error Types
// ============================================================================

/// Little-endian ASCII `"glTF"` (`0x46546C67`).
pub const GLB_MAGIC: u32 = 0x4654_6C67;

/// Supported glTF binary container version (`2`).
pub const GLB_VERSION: u32 = 2;

/// Little-endian ASCII `"JSON"` (`0x4E4F534A`).
pub const CHUNK_TYPE_JSON: u32 = 0x4E4F_534A;

/// Little-endian ASCII `"BIN\0"` (`0x004E4942`).
pub const CHUNK_TYPE_BIN: u32 = 0x004E_4942;

/// Size of the fixed GLB header in bytes.
pub const GLB_HEADER_LEN: usize = 12;

/// Size of each GLB chunk header (`chunkLength` + `chunkType`) in bytes.
pub const GLB_CHUNK_HEADER_LEN: usize = 8;

/// Maximum JSON nesting depth permitted during parsing.
const MAX_JSON_DEPTH: usize = 64;

/// glTF component type constants (WebGL / glTF 2.0 spec).
const COMP_I8: u32 = 5120;
const COMP_U8: u32 = 5121;
const COMP_I16: u32 = 5122;
const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

/// Error returned by [`parse_glb`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GltfError {
    /// Input buffer is shorter than the 12-byte GLB header.
    TooShort,
    /// First 4 bytes do not match [`GLB_MAGIC`] (`"glTF"`).
    InvalidMagic(u32),
    /// GLB version field is not `2`.
    UnsupportedVersion(u32),
    /// Declared total length in header is `< 12` or exceeds actual slice length.
    DeclaredLengthMismatch { declared: usize, actual: usize },
    /// A chunk header or chunk payload extends past the declared container length.
    TruncatedChunk,
    /// First chunk is absent or does not have type [`CHUNK_TYPE_JSON`].
    MissingJsonChunk,
    /// JSON chunk is not valid UTF-8.
    InvalidJsonUtf8,
    /// JSON payload failed syntax or schema validation.
    JsonSyntaxError(&'static str),
    /// JSON nesting exceeded [`MAX_JSON_DEPTH`].
    TooDeepNesting,
    /// An accessor required a `BIN` chunk that is missing.
    MissingBinChunk,
    /// A `bufferView` index or byte range is out of bounds of the `BIN` chunk.
    BufferViewOutOfBounds { index: usize },
    /// An `accessor` index or element slice is out of bounds of its `bufferView`.
    AccessorOutOfBounds { index: usize },
    /// Unsupported glTF `componentType`.
    UnsupportedComponentType(u32),
    /// Accessor `type` does not match the attribute being decoded.
    UnsupportedAccessorType,
    /// Node hierarchy contains an out-of-range child index or cycle.
    InvalidHierarchy,
}

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

// ============================================================================
// 2. Public Scene, Material, Mesh, Node, Skin & Animation Types
// ============================================================================

/// glTF 2.0 material alpha rendering mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GltfAlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// PBR metallic-roughness material extracted from a glTF 2.0 `material` entry.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfPbrMaterial {
    pub name: String,
    /// Linear RGBA base color factor (default `[1, 1, 1, 1]`).
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `[0, 1]` (glTF 2.0 default `1.0`).
    pub metallic_factor: f32,
    /// Roughness factor in `[0, 1]` (glTF 2.0 default `1.0`).
    pub roughness_factor: f32,
    /// Linear RGB emissive factor (default `[0, 0, 0]`).
    pub emissive_factor: [f32; 3],
    pub alpha_mode: GltfAlphaMode,
    /// Alpha cutoff threshold used when `alpha_mode == GltfAlphaMode::Mask`.
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl Default for GltfPbrMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_mode: GltfAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        }
    }
}

impl GltfPbrMaterial {
    /// Converts this glTF 2.0 PBR material into a Three.js [`MeshStandardMaterial`]
    /// wrapped in [`ThreeMaterial::Standard`].
    pub fn to_three_material(&self) -> ThreeMaterial {
        let opacity = match self.alpha_mode {
            GltfAlphaMode::Opaque => 1.0,
            GltfAlphaMode::Mask | GltfAlphaMode::Blend => clamp01(self.base_color_factor[3]),
        };
        let alpha_test = match self.alpha_mode {
            GltfAlphaMode::Mask => clamp01(self.alpha_cutoff),
            GltfAlphaMode::Opaque | GltfAlphaMode::Blend => 0.0,
        };
        ThreeMaterial::Standard(MeshStandardMaterial {
            color: [
                self.base_color_factor[0].max(0.0),
                self.base_color_factor[1].max(0.0),
                self.base_color_factor[2].max(0.0),
            ],
            roughness: clamp01(self.roughness_factor),
            metalness: clamp01(self.metallic_factor),
            emissive: [
                self.emissive_factor[0].max(0.0),
                self.emissive_factor[1].max(0.0),
                self.emissive_factor[2].max(0.0),
            ],
            emissive_intensity: 1.0,
            env_map_intensity: 1.0,
            opacity,
            alpha_test,
            ao_map_intensity: 1.0,
            receive_shadow: true,
            tone_mapped: true,
        })
    }
}

/// Single renderable triangle primitive within a [`GltfMesh`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfPrimitive {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub material_index: Option<usize>,
}

impl GltfPrimitive {
    /// Builds [`ThreeJsVertex`] array ready for [`crate::canvas_gl_bridge::Canvas3dContext`].
    pub fn to_threejs_vertices(&self) -> Vec<ThreeJsVertex> {
        let len = self.positions.len();
        let mut verts = Vec::with_capacity(len);
        if self.normals.len() >= len {
            for (&pos, &norm) in self.positions.iter().zip(self.normals.iter()) {
                verts.push(ThreeJsVertex::new(pos, norm));
            }
        } else {
            for (i, &pos) in self.positions.iter().enumerate() {
                let norm = self.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                verts.push(ThreeJsVertex::new(pos, norm));
            }
        }
        verts
    }

    /// Groups flat triangle indices into `[u32; 3]` tuples.
    pub fn triangle_indices(&self) -> Vec<[u32; 3]> {
        self.indices
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    }
}

/// Mesh containing one or more geometry primitives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfMesh {
    pub name: String,
    pub primitives: Vec<GltfPrimitive>,
}

/// Scene graph node with TRS transform, optional raw matrix, mesh, and skin.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfNode {
    pub name: String,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
    pub translation: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    /// Optional explicit column-major 4x4 local matrix from glTF `node.matrix`.
    pub matrix: Option<[[f32; 4]; 4]>,
}

impl Default for GltfNode {
    fn default() -> Self {
        Self {
            name: String::new(),
            children: Vec::new(),
            parent: None,
            mesh: None,
            skin: None,
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            matrix: None,
        }
    }
}

impl GltfNode {
    /// Returns the node's column-major local transform matrix (`T * R * S` unless
    /// an explicit `matrix` was supplied).
    pub fn local_matrix(&self) -> [[f32; 4]; 4] {
        if let Some(m) = self.matrix {
            return m;
        }
        trs_to_mat4(self.translation, self.rotation, self.scale)
    }
}

/// Skeletal skinning binding (`joints` + `inverseBindMatrices`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfSkin {
    pub name: String,
    pub skeleton: Option<usize>,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<[[f32; 4]; 4]>,
}

/// Animated node property path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GltfAnimPath {
    Translation,
    Rotation,
    Scale,
    Weights,
}

/// Keyframe interpolation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GltfInterpolation {
    #[default]
    Linear,
    Step,
    CubicSpline,
}

/// Single keyframe animation channel targeting a [`GltfNode`] property.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAnimChannel {
    pub animation_name: String,
    pub target_node: usize,
    pub path: GltfAnimPath,
    pub interpolation: GltfInterpolation,
    /// Keyframe timestamps in seconds (monotonically increasing).
    pub times: Vec<f32>,
    /// Flattened keyframe values (3 floats per keyframe for Translation/Scale,
    /// 4 floats per keyframe for Rotation; 3x stride for CubicSpline).
    pub values: Vec<f32>,
}

impl GltfAnimChannel {
    /// Evaluates a `VEC3` channel (`Translation` or `Scale`) at `time` seconds.
    pub fn sample_vec3(&self, time: f32) -> Option<[f32; 3]> {
        let n = self.times.len();
        if n == 0 {
            return None;
        }
        let stride = match self.interpolation {
            GltfInterpolation::CubicSpline => 9,
            _ => 3,
        };
        let val_offset = match self.interpolation {
            GltfInterpolation::CubicSpline => 3,
            _ => 0,
        };
        if self.values.len() < n * stride {
            return None;
        }
        let read_v = |idx: usize| -> [f32; 3] {
            let base = idx * stride + val_offset;
            [self.values[base], self.values[base + 1], self.values[base + 2]]
        };
        if n == 1 || time <= self.times[0] {
            return Some(read_v(0));
        }
        if time >= self.times[n - 1] {
            return Some(read_v(n - 1));
        }
        let seg = find_keyframe_segment(&self.times, time);
        let a = read_v(seg);
        if self.interpolation == GltfInterpolation::Step {
            return Some(a);
        }
        let b = read_v(seg + 1);
        let dt = self.times[seg + 1] - self.times[seg];
        let t = if dt > 1e-8 {
            clamp01((time - self.times[seg]) / dt)
        } else {
            0.0
        };
        Some([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ])
    }

    /// Evaluates a `VEC4` quaternion `Rotation` channel at `time` seconds using
    /// normalized slerp (or step).
    pub fn sample_quat(&self, time: f32) -> Option<[f32; 4]> {
        let n = self.times.len();
        if n == 0 {
            return None;
        }
        let stride = match self.interpolation {
            GltfInterpolation::CubicSpline => 12,
            _ => 4,
        };
        let val_offset = match self.interpolation {
            GltfInterpolation::CubicSpline => 4,
            _ => 0,
        };
        if self.values.len() < n * stride {
            return None;
        }
        let read_q = |idx: usize| -> [f32; 4] {
            let base = idx * stride + val_offset;
            fast_quat_normalize([
                self.values[base],
                self.values[base + 1],
                self.values[base + 2],
                self.values[base + 3],
            ])
        };
        if n == 1 || time <= self.times[0] {
            return Some(read_q(0));
        }
        if time >= self.times[n - 1] {
            return Some(read_q(n - 1));
        }
        let seg = find_keyframe_segment(&self.times, time);
        let a = read_q(seg);
        if self.interpolation == GltfInterpolation::Step {
            return Some(a);
        }
        let b = read_q(seg + 1);
        let dt = self.times[seg + 1] - self.times[seg];
        let t = if dt > 1e-8 {
            clamp01((time - self.times[seg]) / dt)
        } else {
            0.0
        };
        Some(quat_slerp(a, b, t))
    }
}

/// Owned `ThreeJsMesh`-ready renderable built from a [`GltfWebScene`] node/primitive.
#[derive(Clone, Debug)]
pub struct GltfThreeJsRenderable {
    pub node_index: usize,
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub vertices: Vec<ThreeJsVertex>,
    pub indices: Vec<[u32; 3]>,
    pub model_matrix: [[f32; 4]; 4],
    pub material: ThreeMaterial,
}

impl GltfThreeJsRenderable {
    /// Borrows this renderable as a [`ThreeJsMesh`] ready for
    /// [`crate::canvas_gl_bridge::Canvas3dContext::render_threejs_pass`].
    pub fn as_threejs_mesh(&self) -> ThreeJsMesh<'_> {
        ThreeJsMesh {
            vertices: &self.vertices,
            indices: &self.indices,
            model_matrix: self.model_matrix,
            material: self.material,
            cast_shadow: true,
            env_radiance: None,
        }
    }
}

/// Complete parsed glTF 2.0 Web scene.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfWebScene {
    pub asset_version: String,
    pub generator: Option<String>,
    pub root_nodes: Vec<usize>,
    pub nodes: Vec<GltfNode>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfPbrMaterial>,
    pub skins: Vec<GltfSkin>,
    pub anim_channels: Vec<GltfAnimChannel>,
}

impl GltfWebScene {
    /// Computes column-major world-space 4x4 matrices for every node in the scene
    /// by traversing from `root_nodes` down the parent-child hierarchy in O(N).
    pub fn compute_world_matrices(&self) -> Vec<[[f32; 4]; 4]> {
        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut world = vec![mat4_identity(); n];
        let mut visited = vec![false; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n.min(64));

        // Traverse explicit scene roots first (zero O(N*R) linear scans).
        for &root in &self.root_nodes {
            if root < n && !visited[root] {
                visited[root] = true;
                world[root] = self.nodes[root].local_matrix();
                stack.push(root);
                while let Some(parent_idx) = stack.pop() {
                    let parent_mat = world[parent_idx];
                    for &child in &self.nodes[parent_idx].children {
                        if child < n && !visited[child] {
                            visited[child] = true;
                            let local = self.nodes[child].local_matrix();
                            world[child] = fast_mat4_mul(&parent_mat, &local);
                            stack.push(child);
                        }
                    }
                }
            }
        }

        // Cover any orphan root nodes not listed in `scenes[0].nodes` in O(N).
        for idx in 0..n {
            if !visited[idx] && self.nodes[idx].parent.is_none() {
                visited[idx] = true;
                world[idx] = self.nodes[idx].local_matrix();
                stack.push(idx);
                while let Some(parent_idx) = stack.pop() {
                    let parent_mat = world[parent_idx];
                    for &child in &self.nodes[parent_idx].children {
                        if child < n && !visited[child] {
                            visited[child] = true;
                            let local = self.nodes[child].local_matrix();
                            world[child] = fast_mat4_mul(&parent_mat, &local);
                            stack.push(child);
                        }
                    }
                }
            }
        }
        world
    }

    /// Evaluates all [`GltfAnimChannel`]s at `time` seconds and applies the
    /// resulting TRS updates to target nodes.
    pub fn apply_animation(&mut self, time: f32) {
        for ch in &self.anim_channels {
            if ch.target_node >= self.nodes.len() {
                continue;
            }
            match ch.path {
                GltfAnimPath::Translation => {
                    if let Some(t) = ch.sample_vec3(time) {
                        self.nodes[ch.target_node].translation = t;
                        self.nodes[ch.target_node].matrix = None;
                    }
                }
                GltfAnimPath::Rotation => {
                    if let Some(q) = ch.sample_quat(time) {
                        self.nodes[ch.target_node].rotation = q;
                        self.nodes[ch.target_node].matrix = None;
                    }
                }
                GltfAnimPath::Scale => {
                    if let Some(s) = ch.sample_vec3(time) {
                        self.nodes[ch.target_node].scale = s;
                        self.nodes[ch.target_node].matrix = None;
                    }
                }
                GltfAnimPath::Weights => {}
            }
        }
    }

    /// Flattens all visible mesh-bearing nodes into [`GltfThreeJsRenderable`]s
    /// with world matrices and converted [`ThreeMaterial`]s.
    pub fn build_threejs_renderables(&self) -> Vec<GltfThreeJsRenderable> {
        let world_mats = self.compute_world_matrices();
        let default_mat = GltfPbrMaterial::default().to_three_material();
        let converted_mats: Vec<ThreeMaterial> = self
            .materials
            .iter()
            .map(GltfPbrMaterial::to_three_material)
            .collect();

        // Count per-mesh usage so shared meshes pack vertices/triangles once and memcpy on reuse.
        let mut mesh_uses = vec![0u32; self.meshes.len()];
        let mut total_prims = 0usize;
        for node in &self.nodes {
            if let Some(mesh_idx) = node.mesh {
                if let Some(mesh) = self.meshes.get(mesh_idx) {
                    mesh_uses[mesh_idx] += 1;
                    total_prims += mesh.primitives.len();
                }
            }
        }
        let mut cached_prims: Vec<Option<Vec<(Vec<ThreeJsVertex>, Vec<[u32; 3]>)>>> =
            vec![None; self.meshes.len()];
        let mut out = Vec::with_capacity(total_prims);

        for (node_idx, node) in self.nodes.iter().enumerate() {
            let Some(mesh_idx) = node.mesh else {
                continue;
            };
            let Some(mesh) = self.meshes.get(mesh_idx) else {
                continue;
            };
            let model_matrix = world_mats[node_idx];
            if mesh_uses[mesh_idx] > 1 {
                let cache = cached_prims[mesh_idx].get_or_insert_with(|| {
                    mesh.primitives
                        .iter()
                        .map(|p| (p.to_threejs_vertices(), p.triangle_indices()))
                        .collect()
                });
                for (prim_idx, (prim, (verts, tris))) in
                    mesh.primitives.iter().zip(cache.iter()).enumerate()
                {
                    let material = prim
                        .material_index
                        .and_then(|mi| converted_mats.get(mi).copied())
                        .unwrap_or(default_mat);
                    out.push(GltfThreeJsRenderable {
                        node_index: node_idx,
                        mesh_index: mesh_idx,
                        primitive_index: prim_idx,
                        vertices: verts.clone(),
                        indices: tris.clone(),
                        model_matrix,
                        material,
                    });
                }
            } else {
                for (prim_idx, prim) in mesh.primitives.iter().enumerate() {
                    let material = prim
                        .material_index
                        .and_then(|mi| converted_mats.get(mi).copied())
                        .unwrap_or(default_mat);
                    out.push(GltfThreeJsRenderable {
                        node_index: node_idx,
                        mesh_index: mesh_idx,
                        primitive_index: prim_idx,
                        vertices: prim.to_threejs_vertices(),
                        indices: prim.triangle_indices(),
                        model_matrix,
                        material,
                    });
                }
            }
        }
        out
    }
}

// ============================================================================
// 3. TRS Math & Keyframe Helpers
// ============================================================================

#[inline]
fn fast_inv_sqrt(x: f32) -> f32 {
    if x > 1e-30 && x < 1e30 {
        let xhalf = 0.5 * x;
        let mut y = f32::from_bits(0x5f37_5a86_u32.wrapping_sub(x.to_bits() >> 1));
        y *= 1.5 - xhalf * y * y;
        y *= 1.5 - xhalf * y * y;
        y *= 1.5 - xhalf * y * y;
        return y;
    }
    1.0 / libm::sqrtf(x)
}

#[inline]
fn fast_quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (n2 - 1.0).abs() <= 1.2e-7 {
        return q;
    }
    if n2 <= 1e-12 || !n2.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = fast_inv_sqrt(n2);
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn fast_mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    if a[0][3] == 0.0
        && a[1][3] == 0.0
        && a[2][3] == 0.0
        && a[3][3] == 1.0
        && b[0][3] == 0.0
        && b[1][3] == 0.0
        && b[2][3] == 0.0
        && b[3][3] == 1.0
    {
        return [
            [
                a[0][0] * b[0][0] + a[1][0] * b[0][1] + a[2][0] * b[0][2],
                a[0][1] * b[0][0] + a[1][1] * b[0][1] + a[2][1] * b[0][2],
                a[0][2] * b[0][0] + a[1][2] * b[0][1] + a[2][2] * b[0][2],
                0.0,
            ],
            [
                a[0][0] * b[1][0] + a[1][0] * b[1][1] + a[2][0] * b[1][2],
                a[0][1] * b[1][0] + a[1][1] * b[1][1] + a[2][1] * b[1][2],
                a[0][2] * b[1][0] + a[1][2] * b[1][1] + a[2][2] * b[1][2],
                0.0,
            ],
            [
                a[0][0] * b[2][0] + a[1][0] * b[2][1] + a[2][0] * b[2][2],
                a[0][1] * b[2][0] + a[1][1] * b[2][1] + a[2][1] * b[2][2],
                a[0][2] * b[2][0] + a[1][2] * b[2][1] + a[2][2] * b[2][2],
                0.0,
            ],
            [
                a[0][0] * b[3][0] + a[1][0] * b[3][1] + a[2][0] * b[3][2] + a[3][0],
                a[0][1] * b[3][0] + a[1][1] * b[3][1] + a[2][1] * b[3][2] + a[3][1],
                a[0][2] * b[3][0] + a[1][2] * b[3][1] + a[2][2] * b[3][2] + a[3][2],
                1.0,
            ],
        ];
    }
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        let bc = b[c];
        out[c] = [
            a[0][0] * bc[0] + a[1][0] * bc[1] + a[2][0] * bc[2] + a[3][0] * bc[3],
            a[0][1] * bc[0] + a[1][1] * bc[1] + a[2][1] * bc[2] + a[3][1] * bc[3],
            a[0][2] * bc[0] + a[1][2] * bc[1] + a[2][2] * bc[2] + a[3][2] * bc[3],
            a[0][3] * bc[0] + a[1][3] * bc[1] + a[2][3] * bc[2] + a[3][3] * bc[3],
        ];
    }
    out
}

fn find_keyframe_segment(times: &[f32], time: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = times.len() - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if times[mid] <= time {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Converts glTF TRS (`translation`, unit quaternion `[x, y, z, w]`, `scale`)
/// into a column-major 4x4 matrix `T * R * S`.
#[inline]
pub fn trs_to_mat4(t: [f32; 3], q_raw: [f32; 4], s: [f32; 3]) -> [[f32; 4]; 4] {
    let q = fast_quat_normalize(q_raw);
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);

    let c0 = [(1.0 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0.0];
    let c1 = [(xy - wz) * s[1], (1.0 - (xx + zz)) * s[1], (yz + wx) * s[1], 0.0];
    let c2 = [(xz + wy) * s[2], (yz - wx) * s[2], (1.0 - (xx + yy)) * s[2], 0.0];
    let c3 = [t[0], t[1], t[2], 1.0];
    [c0, c1, c2, c3]
}

fn compute_flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let len = positions.len();
    let mut normals = vec![[0.0f32; 3]; len];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0.max(i1).max(i2) < len {
            let p0 = positions[i0];
            let e1 = sub3(positions[i1], p0);
            let e2 = sub3(positions[i2], p0);
            let n = cross3(e1, e2);
            normals[i0][0] += n[0];
            normals[i0][1] += n[1];
            normals[i0][2] += n[2];
            normals[i1][0] += n[0];
            normals[i1][1] += n[1];
            normals[i1][2] += n[2];
            normals[i2][0] += n[0];
            normals[i2][1] += n[1];
            normals[i2][2] += n[2];
        }
    }
    for n in &mut normals {
        let len_sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if len_sq <= 1e-16 || !len_sq.is_finite() {
            *n = [0.0, 1.0, 0.0];
        } else {
            let inv = fast_inv_sqrt(len_sq);
            *n = [n[0] * inv, n[1] * inv, n[2] * inv];
        }
    }
    normals
}

// ============================================================================
// 4. Zero-DOM Streaming `#![no_std]` JSON Parser
// ============================================================================

/// Exact IEEE-754 powers of ten `10^0..=10^22` (all representable without rounding in `f64`).
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Zero-copy string token: borrows directly from the UTF-8 JSON chunk when unescaped.
enum JsonStr<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl<'a> JsonStr<'a> {
    #[inline]
    fn as_str(&self) -> &str {
        match self {
            JsonStr::Borrowed(s) => s,
            JsonStr::Owned(s) => s.as_str(),
        }
    }

    #[inline]
    fn into_string(self) -> String {
        match self {
            JsonStr::Borrowed(s) => s.to_string(),
            JsonStr::Owned(s) => s,
        }
    }
}

struct RawBufferView {
    byte_offset: usize,
    byte_length: Option<usize>,
    byte_stride: Option<usize>,
}

struct RawAccessor<'a> {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: Option<u32>,
    count: Option<usize>,
    ty: Option<JsonStr<'a>>,
    normalized: bool,
}

struct RawPrimitive {
    has_attributes: bool,
    pos_acc: Option<usize>,
    norm_acc: Option<usize>,
    uv_acc: Option<usize>,
    indices_acc: Option<usize>,
    material_index: Option<usize>,
}

struct RawMesh {
    name: String,
    primitives: Vec<RawPrimitive>,
}

struct RawSkin {
    name: String,
    skeleton: Option<usize>,
    joints: Vec<usize>,
    ibm_acc: Option<usize>,
}

struct RawAnimSampler {
    input: Option<usize>,
    output: Option<usize>,
    interpolation: GltfInterpolation,
}

struct RawAnimChannel {
    sampler: Option<usize>,
    target_node: Option<usize>,
    path: Option<GltfAnimPath>,
}

struct RawAnimation {
    name: String,
    samplers: Vec<RawAnimSampler>,
    channels: Vec<RawAnimChannel>,
}

struct RawGltf<'a> {
    has_asset: bool,
    asset_version: Option<String>,
    generator: Option<String>,
    buffer_views: Vec<RawBufferView>,
    accessors: Vec<RawAccessor<'a>>,
    materials: Vec<GltfPbrMaterial>,
    meshes: Vec<RawMesh>,
    nodes: Vec<GltfNode>,
    scene_idx: Option<usize>,
    scenes: Vec<Vec<usize>>,
    skins: Vec<RawSkin>,
    animations: Vec<RawAnimation>,
}

impl<'a> RawGltf<'a> {
    fn new() -> Self {
        Self {
            has_asset: false,
            asset_version: None,
            generator: None,
            buffer_views: Vec::new(),
            accessors: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
            nodes: Vec::new(),
            scene_idx: None,
            scenes: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
        }
    }
}

struct StreamingJson<'a> {
    str_src: &'a str,
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> StreamingJson<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        Self {
            str_src: input,
            src: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        let src = self.src;
        let len = src.len();
        let mut p = self.pos;
        while p < len && matches!(src[p], b' ' | b'\t' | b'\r' | b'\n') {
            p += 1;
        }
        self.pos = p;
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn enter_container(&mut self) -> Result<(), GltfError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(GltfError::TooDeepNesting);
        }
        self.pos += 1;
        Ok(())
    }

    #[inline]
    fn exit_container(&mut self) {
        self.depth -= 1;
    }

    /// Parses a JSON string with zero heap allocation when unescaped.
    fn parse_string(&mut self) -> Result<JsonStr<'a>, GltfError> {
        if self.peek() != Some(b'"') {
            return Err(GltfError::JsonSyntaxError("expected string"));
        }
        self.pos += 1;
        let start = self.pos;
        let src = self.src;
        let len = src.len();

        while self.pos < len {
            let b = src[self.pos];
            if b == b'"' {
                let s = &self.str_src[start..self.pos];
                self.pos += 1;
                return Ok(JsonStr::Borrowed(s));
            }
            if b == b'\\' {
                let mut out = String::with_capacity(self.pos - start + 16);
                out.push_str(&self.str_src[start..self.pos]);
                return self.parse_string_escaped(out).map(JsonStr::Owned);
            }
            if b < 0x20 {
                return Err(GltfError::JsonSyntaxError("unescaped control char"));
            }
            self.pos += 1;
        }
        Err(GltfError::JsonSyntaxError("unterminated string"))
    }

    fn parse_string_escaped(&mut self, mut out: String) -> Result<String, GltfError> {
        let src = self.src;
        let len = src.len();
        while self.pos < len {
            let b = src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= len {
                    return Err(GltfError::JsonSyntaxError("unterminated escape"));
                }
                let esc = src[self.pos];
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
                        if self.pos + 4 > len {
                            return Err(GltfError::JsonSyntaxError("truncated unicode escape"));
                        }
                        let hex = core::str::from_utf8(&src[self.pos..self.pos + 4])
                            .map_err(|_| GltfError::JsonSyntaxError("bad unicode escape"))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| GltfError::JsonSyntaxError("bad unicode hex"))?;
                        self.pos += 4;
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                    _ => return Err(GltfError::JsonSyntaxError("unknown escape")),
                }
            } else if b < 0x20 {
                return Err(GltfError::JsonSyntaxError("unescaped control char"));
            } else {
                let seg_start = self.pos;
                self.pos += 1;
                while self.pos < len {
                    let nb = src[self.pos];
                    if nb == b'"' || nb == b'\\' || nb < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                out.push_str(&self.str_src[seg_start..self.pos]);
            }
        }
        Err(GltfError::JsonSyntaxError("unterminated string"))
    }

    /// Validates and skips a JSON string with zero heap allocation.
    fn skip_string(&mut self) -> Result<(), GltfError> {
        self.pos += 1; // '"'
        let src = self.src;
        let len = src.len();
        while self.pos < len {
            let b = src[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                if self.pos >= len {
                    return Err(GltfError::JsonSyntaxError("unterminated escape"));
                }
                let esc = src[self.pos];
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        if self.pos + 4 > len {
                            return Err(GltfError::JsonSyntaxError("truncated unicode escape"));
                        }
                        for i in 0..4 {
                            if !src[self.pos + i].is_ascii_hexdigit() {
                                return Err(GltfError::JsonSyntaxError("bad unicode hex"));
                            }
                        }
                        self.pos += 4;
                    }
                    _ => return Err(GltfError::JsonSyntaxError("unknown escape")),
                }
            } else if b < 0x20 {
                return Err(GltfError::JsonSyntaxError("unescaped control char"));
            }
        }
        Err(GltfError::JsonSyntaxError("unterminated string"))
    }

    /// Validates and parses a JSON number into `f64`, fast-pathing common integers
    /// and short decimals without calling `str::parse::<f64>()`.
    fn parse_number_f64(&mut self) -> Result<f64, GltfError> {
        let src = self.src;
        let len = src.len();
        let start = self.pos;
        let neg = if self.pos < len && src[self.pos] == b'-' {
            self.pos += 1;
            true
        } else {
            false
        };

        let digit_start = self.pos;
        let mut mantissa: u64 = 0;
        let mut sig_digits: u32 = 0;
        let mut overflow = false;
        while self.pos < len && src[self.pos].is_ascii_digit() {
            let d = (src[self.pos] - b'0') as u64;
            if mantissa != 0 || d != 0 {
                sig_digits += 1;
                if sig_digits <= 15 {
                    mantissa = mantissa * 10 + d;
                } else {
                    overflow = true;
                }
            }
            self.pos += 1;
        }
        if self.pos == digit_start {
            return Err(GltfError::JsonSyntaxError("expected digit"));
        }

        let mut frac_digits: usize = 0;
        if self.pos < len && src[self.pos] == b'.' {
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < len && src[self.pos].is_ascii_digit() {
                let d = (src[self.pos] - b'0') as u64;
                if mantissa != 0 || d != 0 {
                    sig_digits += 1;
                    if sig_digits <= 15 {
                        mantissa = mantissa * 10 + d;
                    } else {
                        overflow = true;
                    }
                }
                frac_digits += 1;
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(GltfError::JsonSyntaxError("expected fraction digit"));
            }
        }

        let mut has_exp = false;
        if self.pos < len && matches!(src[self.pos], b'e' | b'E') {
            has_exp = true;
            self.pos += 1;
            if self.pos < len && matches!(src[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < len && src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(GltfError::JsonSyntaxError("expected exponent digit"));
            }
        }

        if !has_exp && !overflow && frac_digits < POW10_F64.len() {
            let mut val = mantissa as f64;
            if frac_digits > 0 {
                val /= POW10_F64[frac_digits];
            }
            return Ok(if neg { -val } else { val });
        }

        let s = &self.str_src[start..self.pos];
        let num = s
            .parse::<f64>()
            .map_err(|_| GltfError::JsonSyntaxError("invalid float"))?;
        if !num.is_finite() {
            return Err(GltfError::JsonSyntaxError("non-finite number"));
        }
        Ok(num)
    }

    /// Fast path for non-negative integer fields (`byteOffset`, `count`, indices, etc.).
    fn parse_opt_usize(&mut self) -> Result<Option<usize>, GltfError> {
        self.skip_ws();
        match self.peek() {
            Some(b'0'..=b'9') => {
                let src = self.src;
                let len = src.len();
                let start = self.pos;
                let mut acc: u64 = 0;
                let mut digits = 0usize;
                while self.pos < len && src[self.pos].is_ascii_digit() {
                    if digits < 15 {
                        acc = acc * 10 + (src[self.pos] - b'0') as u64;
                    }
                    digits += 1;
                    self.pos += 1;
                }
                let next = self.peek();
                if digits <= 15 && !matches!(next, Some(b'.' | b'e' | b'E')) {
                    if acc <= usize::MAX as u64 {
                        return Ok(Some(acc as usize));
                    }
                    return Ok(None);
                }
                // Rewind and parse as general float number (handles `1.0`, `1e3`, etc.).
                self.pos = start;
                let n = self.parse_number_f64()?;
                if n.is_finite() && n >= 0.0 && n <= usize::MAX as f64 {
                    Ok(Some(n as usize))
                } else {
                    Ok(None)
                }
            }
            Some(b'-') => {
                let n = self.parse_number_f64()?;
                if n.is_finite() && n >= 0.0 && n <= usize::MAX as f64 {
                    Ok(Some(n as usize))
                } else {
                    Ok(None)
                }
            }
            _ => {
                self.skip_value()?;
                Ok(None)
            }
        }
    }

    fn parse_opt_u32(&mut self) -> Result<Option<u32>, GltfError> {
        self.skip_ws();
        match self.peek() {
            Some(b'0'..=b'9') => {
                let src = self.src;
                let len = src.len();
                let start = self.pos;
                let mut acc: u64 = 0;
                let mut digits = 0usize;
                while self.pos < len && src[self.pos].is_ascii_digit() {
                    if digits < 10 {
                        acc = acc * 10 + (src[self.pos] - b'0') as u64;
                    }
                    digits += 1;
                    self.pos += 1;
                }
                let next = self.peek();
                if digits <= 10 && !matches!(next, Some(b'.' | b'e' | b'E')) {
                    if acc <= u32::MAX as u64 {
                        return Ok(Some(acc as u32));
                    }
                    return Ok(None);
                }
                self.pos = start;
                let n = self.parse_number_f64()?;
                if n.is_finite() && n >= 0.0 && n <= u32::MAX as f64 {
                    Ok(Some(n as u32))
                } else {
                    Ok(None)
                }
            }
            Some(b'-') => {
                let n = self.parse_number_f64()?;
                if n.is_finite() && n >= 0.0 && n <= u32::MAX as f64 {
                    Ok(Some(n as u32))
                } else {
                    Ok(None)
                }
            }
            _ => {
                self.skip_value()?;
                Ok(None)
            }
        }
    }

    fn parse_opt_f32(&mut self) -> Result<Option<f32>, GltfError> {
        self.skip_ws();
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => Ok(Some(self.parse_number_f64()? as f32)),
            _ => {
                self.skip_value()?;
                Ok(None)
            }
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, GltfError> {
        self.skip_ws();
        match self.peek() {
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(Some(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(Some(false))
            }
            _ => {
                self.skip_value()?;
                Ok(None)
            }
        }
    }

    fn parse_opt_string(&mut self) -> Result<Option<JsonStr<'a>>, GltfError> {
        self.skip_ws();
        if self.peek() == Some(b'"') {
            Ok(Some(self.parse_string()?))
        } else {
            self.skip_value()?;
            Ok(None)
        }
    }

    fn parse_opt_f32_array<const N: usize>(&mut self) -> Result<Option<[f32; N]>, GltfError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            self.skip_value()?;
            return Ok(None);
        }
        self.enter_container()?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.exit_container();
            return Ok(None);
        }
        let mut out = [0.0f32; N];
        let mut count = 0usize;
        let mut valid = true;
        loop {
            if count < N {
                if let Some(v) = self.parse_opt_f32()? {
                    out[count] = v;
                } else {
                    valid = false;
                }
            } else {
                self.skip_value()?;
            }
            count += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(if valid && count >= N { Some(out) } else { None });
                }
                _ => return Err(GltfError::JsonSyntaxError("expected ',' or ']'")),
            }
        }
    }

    fn parse_opt_usize_vec(&mut self) -> Result<Vec<usize>, GltfError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            self.skip_value()?;
            return Ok(Vec::new());
        }
        self.enter_container()?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.exit_container();
            return Ok(out);
        }
        loop {
            if let Some(idx) = self.parse_opt_usize()? {
                out.push(idx);
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(out);
                }
                _ => return Err(GltfError::JsonSyntaxError("expected ',' or ']'")),
            }
        }
    }

    #[inline]
    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), GltfError> {
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(GltfError::JsonSyntaxError("invalid literal"))
        }
    }

    /// Validates and skips any JSON value with zero heap allocation.
    fn skip_value(&mut self) -> Result<(), GltfError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or(GltfError::JsonSyntaxError("unexpected EOF"))?;
        match b {
            b'{' => {
                self.enter_container()?;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    if self.peek() != Some(b'"') {
                        return Err(GltfError::JsonSyntaxError("expected object key"));
                    }
                    self.skip_string()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err(GltfError::JsonSyntaxError("expected ':'"));
                    }
                    self.pos += 1;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.exit_container();
                            return Ok(());
                        }
                        _ => return Err(GltfError::JsonSyntaxError("expected ',' or '}'")),
                    }
                }
            }
            b'[' => {
                self.enter_container()?;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.exit_container();
                            return Ok(());
                        }
                        _ => return Err(GltfError::JsonSyntaxError("expected ',' or ']'")),
                    }
                }
            }
            b'"' => self.skip_string(),
            b't' => self.expect_literal(b"true"),
            b'f' => self.expect_literal(b"false"),
            b'n' => self.expect_literal(b"null"),
            b'-' | b'0'..=b'9' => {
                let _ = self.parse_number_f64()?;
                Ok(())
            }
            _ => Err(GltfError::JsonSyntaxError("unexpected token")),
        }
    }

    /// Helper to iterate object fields with key/colon/comma syntax validation.
    fn parse_object_fields<F>(&mut self, mut on_field: F) -> Result<(), GltfError>
    where
        F: FnMut(&mut Self, JsonStr<'a>) -> Result<(), GltfError>,
    {
        self.enter_container()?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.exit_container();
            return Ok(());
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
            on_field(self, key)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(());
                }
                _ => return Err(GltfError::JsonSyntaxError("expected ',' or '}'")),
            }
        }
    }

    /// Helper to iterate array elements with comma/bracket syntax validation.
    fn parse_array_elems<F>(&mut self, mut on_elem: F) -> Result<(), GltfError>
    where
        F: FnMut(&mut Self) -> Result<(), GltfError>,
    {
        self.enter_container()?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.exit_container();
            return Ok(());
        }
        loop {
            self.skip_ws();
            on_elem(self)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.exit_container();
                    return Ok(());
                }
                _ => return Err(GltfError::JsonSyntaxError("expected ',' or ']'")),
            }
        }
    }

    fn parse_gltf_root(&mut self) -> Result<RawGltf<'a>, GltfError> {
        let mut raw = RawGltf::new();
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value()?;
            self.skip_ws();
            if self.pos != self.src.len() {
                return Err(GltfError::JsonSyntaxError("trailing characters"));
            }
            return Ok(raw);
        }

        let mut seen_asset = false;
        let mut seen_bvs = false;
        let mut seen_accs = false;
        let mut seen_mats = false;
        let mut seen_meshes = false;
        let mut seen_nodes = false;
        let mut seen_scene = false;
        let mut seen_scenes = false;
        let mut seen_skins = false;
        let mut seen_anims = false;

        self.parse_object_fields(|p, key| {
            match key.as_str() {
                "asset" if !seen_asset => {
                    seen_asset = true;
                    raw.has_asset = true;
                    p.skip_ws();
                    if p.peek() == Some(b'{') {
                        p.parse_object_fields(|p, k| match k.as_str() {
                            "version" if raw.asset_version.is_none() => {
                                if let Some(s) = p.parse_opt_string()? {
                                    raw.asset_version = Some(s.into_string());
                                }
                                Ok(())
                            }
                            "generator" if raw.generator.is_none() => {
                                if let Some(s) = p.parse_opt_string()? {
                                    raw.generator = Some(s.into_string());
                                }
                                Ok(())
                            }
                            _ => p.skip_value(),
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "bufferViews" if !seen_bvs => {
                    seen_bvs = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            if p.peek() == Some(b'{') {
                                let mut bv = RawBufferView {
                                    byte_offset: 0,
                                    byte_length: None,
                                    byte_stride: None,
                                };
                                let mut got_off = false;
                                let mut got_stride = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "byteOffset" if !got_off => {
                                        got_off = true;
                                        if let Some(v) = p.parse_opt_usize()? {
                                            bv.byte_offset = v;
                                        }
                                        Ok(())
                                    }
                                    "byteLength" if bv.byte_length.is_none() => {
                                        bv.byte_length = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "byteStride" if !got_stride => {
                                        got_stride = true;
                                        bv.byte_stride = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                                raw.buffer_views.push(bv);
                            } else {
                                p.skip_value()?;
                                raw.buffer_views.push(RawBufferView {
                                    byte_offset: 0,
                                    byte_length: None,
                                    byte_stride: None,
                                });
                            }
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "accessors" if !seen_accs => {
                    seen_accs = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            if p.peek() == Some(b'{') {
                                let mut acc = RawAccessor {
                                    buffer_view: None,
                                    byte_offset: 0,
                                    component_type: None,
                                    count: None,
                                    ty: None,
                                    normalized: false,
                                };
                                let mut got_bv = false;
                                let mut got_off = false;
                                let mut got_norm = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "bufferView" if !got_bv => {
                                        got_bv = true;
                                        acc.buffer_view = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "byteOffset" if !got_off => {
                                        got_off = true;
                                        if let Some(v) = p.parse_opt_usize()? {
                                            acc.byte_offset = v;
                                        }
                                        Ok(())
                                    }
                                    "componentType" if acc.component_type.is_none() => {
                                        acc.component_type = p.parse_opt_u32()?;
                                        Ok(())
                                    }
                                    "count" if acc.count.is_none() => {
                                        acc.count = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "type" if acc.ty.is_none() => {
                                        acc.ty = p.parse_opt_string()?;
                                        Ok(())
                                    }
                                    "normalized" if !got_norm => {
                                        got_norm = true;
                                        if let Some(b) = p.parse_opt_bool()? {
                                            acc.normalized = b;
                                        }
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                                raw.accessors.push(acc);
                            } else {
                                p.skip_value()?;
                                raw.accessors.push(RawAccessor {
                                    buffer_view: None,
                                    byte_offset: 0,
                                    component_type: None,
                                    count: None,
                                    ty: None,
                                    normalized: false,
                                });
                            }
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "materials" if !seen_mats => {
                    seen_mats = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut m = GltfPbrMaterial::default();
                            if p.peek() == Some(b'{') {
                                let mut got_name = false;
                                let mut got_pbr = false;
                                let mut got_em = false;
                                let mut got_mode = false;
                                let mut got_cut = false;
                                let mut got_ds = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "name" if !got_name => {
                                        got_name = true;
                                        if let Some(s) = p.parse_opt_string()? {
                                            m.name = s.into_string();
                                        }
                                        Ok(())
                                    }
                                    "pbrMetallicRoughness" if !got_pbr => {
                                        got_pbr = true;
                                        p.skip_ws();
                                        if p.peek() == Some(b'{') {
                                            let mut got_bc = false;
                                            let mut got_mf = false;
                                            let mut got_rf = false;
                                            p.parse_object_fields(|p, pk| match pk.as_str() {
                                                "baseColorFactor" if !got_bc => {
                                                    got_bc = true;
                                                    if let Some(bc) = p.parse_opt_f32_array::<4>()? {
                                                        m.base_color_factor = bc;
                                                    }
                                                    Ok(())
                                                }
                                                "metallicFactor" if !got_mf => {
                                                    got_mf = true;
                                                    if let Some(mf) = p.parse_opt_f32()? {
                                                        m.metallic_factor = mf;
                                                    }
                                                    Ok(())
                                                }
                                                "roughnessFactor" if !got_rf => {
                                                    got_rf = true;
                                                    if let Some(rf) = p.parse_opt_f32()? {
                                                        m.roughness_factor = rf;
                                                    }
                                                    Ok(())
                                                }
                                                _ => p.skip_value(),
                                            })?;
                                        } else {
                                            p.skip_value()?;
                                        }
                                        Ok(())
                                    }
                                    "emissiveFactor" if !got_em => {
                                        got_em = true;
                                        if let Some(em) = p.parse_opt_f32_array::<3>()? {
                                            m.emissive_factor = em;
                                        }
                                        Ok(())
                                    }
                                    "alphaMode" if !got_mode => {
                                        got_mode = true;
                                        if let Some(mode) = p.parse_opt_string()? {
                                            m.alpha_mode = match mode.as_str() {
                                                "MASK" => GltfAlphaMode::Mask,
                                                "BLEND" => GltfAlphaMode::Blend,
                                                _ => GltfAlphaMode::Opaque,
                                            };
                                        }
                                        Ok(())
                                    }
                                    "alphaCutoff" if !got_cut => {
                                        got_cut = true;
                                        if let Some(c) = p.parse_opt_f32()? {
                                            m.alpha_cutoff = c;
                                        }
                                        Ok(())
                                    }
                                    "doubleSided" if !got_ds => {
                                        got_ds = true;
                                        if let Some(ds) = p.parse_opt_bool()? {
                                            m.double_sided = ds;
                                        }
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.materials.push(m);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "meshes" if !seen_meshes => {
                    seen_meshes = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut mesh = RawMesh {
                                name: String::new(),
                                primitives: Vec::new(),
                            };
                            if p.peek() == Some(b'{') {
                                let mut got_name = false;
                                let mut got_prims = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "name" if !got_name => {
                                        got_name = true;
                                        if let Some(s) = p.parse_opt_string()? {
                                            mesh.name = s.into_string();
                                        }
                                        Ok(())
                                    }
                                    "primitives" if !got_prims => {
                                        got_prims = true;
                                        p.skip_ws();
                                        if p.peek() == Some(b'[') {
                                            p.parse_array_elems(|p| {
                                                let mut prim = RawPrimitive {
                                                    has_attributes: false,
                                                    pos_acc: None,
                                                    norm_acc: None,
                                                    uv_acc: None,
                                                    indices_acc: None,
                                                    material_index: None,
                                                };
                                                if p.peek() == Some(b'{') {
                                                    let mut got_idx = false;
                                                    let mut got_mat = false;
                                                    p.parse_object_fields(|p, pk| match pk.as_str() {
                                                        "attributes" if !prim.has_attributes => {
                                                            prim.has_attributes = true;
                                                            p.skip_ws();
                                                            if p.peek() == Some(b'{') {
                                                                p.parse_object_fields(|p, ak| {
                                                                    match ak.as_str() {
                                                                        "POSITION"
                                                                            if prim
                                                                                .pos_acc
                                                                                .is_none() =>
                                                                        {
                                                                            prim.pos_acc =
                                                                                p.parse_opt_usize()?;
                                                                            Ok(())
                                                                        }
                                                                        "NORMAL"
                                                                            if prim
                                                                                .norm_acc
                                                                                .is_none() =>
                                                                        {
                                                                            prim.norm_acc =
                                                                                p.parse_opt_usize()?;
                                                                            Ok(())
                                                                        }
                                                                        "TEXCOORD_0"
                                                                            if prim
                                                                                .uv_acc
                                                                                .is_none() =>
                                                                        {
                                                                            prim.uv_acc =
                                                                                p.parse_opt_usize()?;
                                                                            Ok(())
                                                                        }
                                                                        _ => p.skip_value(),
                                                                    }
                                                                })?;
                                                            } else {
                                                                p.skip_value()?;
                                                            }
                                                            Ok(())
                                                        }
                                                        "indices" if !got_idx => {
                                                            got_idx = true;
                                                            prim.indices_acc =
                                                                p.parse_opt_usize()?;
                                                            Ok(())
                                                        }
                                                        "material" if !got_mat => {
                                                            got_mat = true;
                                                            prim.material_index =
                                                                p.parse_opt_usize()?;
                                                            Ok(())
                                                        }
                                                        _ => p.skip_value(),
                                                    })?;
                                                } else {
                                                    p.skip_value()?;
                                                }
                                                mesh.primitives.push(prim);
                                                Ok(())
                                            })?;
                                        } else {
                                            p.skip_value()?;
                                        }
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.meshes.push(mesh);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "nodes" if !seen_nodes => {
                    seen_nodes = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut node = GltfNode::default();
                            if p.peek() == Some(b'{') {
                                let mut got_name = false;
                                let mut got_mesh = false;
                                let mut got_skin = false;
                                let mut got_children = false;
                                let mut got_t = false;
                                let mut got_r = false;
                                let mut got_s = false;
                                let mut got_m = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "name" if !got_name => {
                                        got_name = true;
                                        if let Some(s) = p.parse_opt_string()? {
                                            node.name = s.into_string();
                                        }
                                        Ok(())
                                    }
                                    "mesh" if !got_mesh => {
                                        got_mesh = true;
                                        node.mesh = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "skin" if !got_skin => {
                                        got_skin = true;
                                        node.skin = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "children" if !got_children => {
                                        got_children = true;
                                        node.children = p.parse_opt_usize_vec()?;
                                        Ok(())
                                    }
                                    "translation" if !got_t => {
                                        got_t = true;
                                        if let Some(t) = p.parse_opt_f32_array::<3>()? {
                                            node.translation = t;
                                        }
                                        Ok(())
                                    }
                                    "rotation" if !got_r => {
                                        got_r = true;
                                        if let Some(r) = p.parse_opt_f32_array::<4>()? {
                                            node.rotation = fast_quat_normalize(r);
                                        }
                                        Ok(())
                                    }
                                    "scale" if !got_s => {
                                        got_s = true;
                                        if let Some(s) = p.parse_opt_f32_array::<3>()? {
                                            node.scale = s;
                                        }
                                        Ok(())
                                    }
                                    "matrix" if !got_m => {
                                        got_m = true;
                                        if let Some(m16) = p.parse_opt_f32_array::<16>()? {
                                            node.matrix = Some([
                                                [m16[0], m16[1], m16[2], m16[3]],
                                                [m16[4], m16[5], m16[6], m16[7]],
                                                [m16[8], m16[9], m16[10], m16[11]],
                                                [m16[12], m16[13], m16[14], m16[15]],
                                            ]);
                                        }
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.nodes.push(node);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "scene" if !seen_scene => {
                    seen_scene = true;
                    raw.scene_idx = p.parse_opt_usize()?;
                }
                "scenes" if !seen_scenes => {
                    seen_scenes = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut sc_nodes = Vec::new();
                            if p.peek() == Some(b'{') {
                                let mut got_nodes = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "nodes" if !got_nodes => {
                                        got_nodes = true;
                                        sc_nodes = p.parse_opt_usize_vec()?;
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.scenes.push(sc_nodes);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "skins" if !seen_skins => {
                    seen_skins = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut skin = RawSkin {
                                name: String::new(),
                                skeleton: None,
                                joints: Vec::new(),
                                ibm_acc: None,
                            };
                            if p.peek() == Some(b'{') {
                                let mut got_name = false;
                                let mut got_skel = false;
                                let mut got_joints = false;
                                let mut got_ibm = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "name" if !got_name => {
                                        got_name = true;
                                        if let Some(s) = p.parse_opt_string()? {
                                            skin.name = s.into_string();
                                        }
                                        Ok(())
                                    }
                                    "skeleton" if !got_skel => {
                                        got_skel = true;
                                        skin.skeleton = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    "joints" if !got_joints => {
                                        got_joints = true;
                                        skin.joints = p.parse_opt_usize_vec()?;
                                        Ok(())
                                    }
                                    "inverseBindMatrices" if !got_ibm => {
                                        got_ibm = true;
                                        skin.ibm_acc = p.parse_opt_usize()?;
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.skins.push(skin);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                "animations" if !seen_anims => {
                    seen_anims = true;
                    p.skip_ws();
                    if p.peek() == Some(b'[') {
                        p.parse_array_elems(|p| {
                            let mut anim = RawAnimation {
                                name: String::new(),
                                samplers: Vec::new(),
                                channels: Vec::new(),
                            };
                            if p.peek() == Some(b'{') {
                                let mut got_name = false;
                                let mut got_samplers = false;
                                let mut got_channels = false;
                                p.parse_object_fields(|p, k| match k.as_str() {
                                    "name" if !got_name => {
                                        got_name = true;
                                        if let Some(s) = p.parse_opt_string()? {
                                            anim.name = s.into_string();
                                        }
                                        Ok(())
                                    }
                                    "samplers" if !got_samplers => {
                                        got_samplers = true;
                                        p.skip_ws();
                                        if p.peek() == Some(b'[') {
                                            p.parse_array_elems(|p| {
                                                let mut samp = RawAnimSampler {
                                                    input: None,
                                                    output: None,
                                                    interpolation: GltfInterpolation::Linear,
                                                };
                                                if p.peek() == Some(b'{') {
                                                    let mut got_in = false;
                                                    let mut got_out = false;
                                                    let mut got_interp = false;
                                                    p.parse_object_fields(|p, sk| match sk.as_str() {
                                                        "input" if !got_in => {
                                                            got_in = true;
                                                            samp.input = p.parse_opt_usize()?;
                                                            Ok(())
                                                        }
                                                        "output" if !got_out => {
                                                            got_out = true;
                                                            samp.output = p.parse_opt_usize()?;
                                                            Ok(())
                                                        }
                                                        "interpolation" if !got_interp => {
                                                            got_interp = true;
                                                            if let Some(s) = p.parse_opt_string()? {
                                                                samp.interpolation =
                                                                    match s.as_str() {
                                                                        "STEP" => {
                                                                            GltfInterpolation::Step
                                                                        }
                                                                        "CUBICSPLINE" => {
                                                                            GltfInterpolation::CubicSpline
                                                                        }
                                                                        _ => {
                                                                            GltfInterpolation::Linear
                                                                        }
                                                                    };
                                                            }
                                                            Ok(())
                                                        }
                                                        _ => p.skip_value(),
                                                    })?;
                                                } else {
                                                    p.skip_value()?;
                                                }
                                                anim.samplers.push(samp);
                                                Ok(())
                                            })?;
                                        } else {
                                            p.skip_value()?;
                                        }
                                        Ok(())
                                    }
                                    "channels" if !got_channels => {
                                        got_channels = true;
                                        p.skip_ws();
                                        if p.peek() == Some(b'[') {
                                            p.parse_array_elems(|p| {
                                                let mut ch = RawAnimChannel {
                                                    sampler: None,
                                                    target_node: None,
                                                    path: None,
                                                };
                                                if p.peek() == Some(b'{') {
                                                    let mut got_samp = false;
                                                    let mut got_target = false;
                                                    p.parse_object_fields(|p, ck| match ck.as_str() {
                                                        "sampler" if !got_samp => {
                                                            got_samp = true;
                                                            ch.sampler = p.parse_opt_usize()?;
                                                            Ok(())
                                                        }
                                                        "target" if !got_target => {
                                                            got_target = true;
                                                            p.skip_ws();
                                                            if p.peek() == Some(b'{') {
                                                                let mut got_node = false;
                                                                let mut got_path = false;
                                                                p.parse_object_fields(|p, tk| {
                                                                    match tk.as_str() {
                                                                        "node" if !got_node => {
                                                                            got_node = true;
                                                                            ch.target_node = p
                                                                                .parse_opt_usize()?;
                                                                            Ok(())
                                                                        }
                                                                        "path" if !got_path => {
                                                                            got_path = true;
                                                                            if let Some(ps) = p
                                                                                .parse_opt_string()?
                                                                            {
                                                                                ch.path = match ps
                                                                                    .as_str()
                                                                                {
                                                                                    "translation" => Some(GltfAnimPath::Translation),
                                                                                    "rotation" => Some(GltfAnimPath::Rotation),
                                                                                    "scale" => Some(GltfAnimPath::Scale),
                                                                                    "weights" => Some(GltfAnimPath::Weights),
                                                                                    _ => None,
                                                                                };
                                                                            }
                                                                            Ok(())
                                                                        }
                                                                        _ => p.skip_value(),
                                                                    }
                                                                })?;
                                                            } else {
                                                                p.skip_value()?;
                                                            }
                                                            Ok(())
                                                        }
                                                        _ => p.skip_value(),
                                                    })?;
                                                } else {
                                                    p.skip_value()?;
                                                }
                                                anim.channels.push(ch);
                                                Ok(())
                                            })?;
                                        } else {
                                            p.skip_value()?;
                                        }
                                        Ok(())
                                    }
                                    _ => p.skip_value(),
                                })?;
                            } else {
                                p.skip_value()?;
                            }
                            raw.animations.push(anim);
                            Ok(())
                        })?;
                    } else {
                        p.skip_value()?;
                    }
                }
                _ => p.skip_value()?,
            }
            Ok(())
        })?;

        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(GltfError::JsonSyntaxError("trailing characters"));
        }
        Ok(raw)
    }
}

// ============================================================================
// 5. BufferView & Accessor Binary Decoding
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct BufferViewDesc {
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

#[derive(Clone, Copy, Debug)]
struct AccessorDesc {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    ty: AccessorType,
    normalized: bool,
}

#[inline]
fn component_byte_size(component_type: u32) -> Result<usize, GltfError> {
    match component_type {
        COMP_I8 | COMP_U8 => Ok(1),
        COMP_I16 | COMP_U16 => Ok(2),
        COMP_U32 | COMP_F32 => Ok(4),
        other => Err(GltfError::UnsupportedComponentType(other)),
    }
}

#[inline]
fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_le_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_component_as_f32(bytes: &[u8], off: usize, comp: u32, normalized: bool) -> f32 {
    match comp {
        COMP_F32 => read_le_f32(bytes, off),
        COMP_U8 => {
            let v = bytes[off] as f32;
            if normalized { v * (1.0 / 255.0) } else { v }
        }
        COMP_I8 => {
            let v = (bytes[off] as i8) as f32;
            if normalized { (v * (1.0 / 127.0)).max(-1.0) } else { v }
        }
        COMP_U16 => {
            let v = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32;
            if normalized { v * (1.0 / 65535.0) } else { v }
        }
        COMP_I16 => {
            let v = i16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32;
            if normalized { (v * (1.0 / 32767.0)).max(-1.0) } else { v }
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

        let view_slice = &bin[bv.byte_offset..bv_end];
        Ok((view_slice, acc.byte_offset, stride, acc))
    }

    fn read_scalar_f32(&self, acc_idx: usize) -> Result<Vec<f32>, GltfError> {
        let (slice, base_off, stride, acc) =
            self.resolve_accessor_slice(acc_idx, AccessorType::Scalar)?;
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(acc.count);
        if acc.component_type == COMP_F32 {
            if stride == 4 {
                let data = &slice[base_off..base_off + acc.count * 4];
                out.extend(
                    data.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            } else {
                for i in 0..acc.count {
                    out.push(read_le_f32(slice, base_off + i * stride));
                }
            }
            return Ok(out);
        }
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
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(acc.count);
        if acc.component_type == COMP_F32 {
            if stride == 8 {
                let data = &slice[base_off..base_off + acc.count * 8];
                out.extend(data.chunks_exact(8).map(|c| {
                    [
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    ]
                }));
            } else {
                for i in 0..acc.count {
                    let off = base_off + i * stride;
                    let c = &slice[off..off + 8];
                    out.push([
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    ]);
                }
            }
            return Ok(out);
        }
        let cs = component_byte_size(acc.component_type)?;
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
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(acc.count);
        if acc.component_type == COMP_F32 {
            if stride == 12 {
                let data = &slice[base_off..base_off + acc.count * 12];
                out.extend(data.chunks_exact(12).map(|c| {
                    [
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    ]
                }));
            } else {
                for i in 0..acc.count {
                    let off = base_off + i * stride;
                    let c = &slice[off..off + 12];
                    out.push([
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    ]);
                }
            }
            return Ok(out);
        }
        let cs = component_byte_size(acc.component_type)?;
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
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let comps = acc.ty.num_components();
        let total = acc
            .count
            .checked_mul(comps)
            .ok_or(GltfError::AccessorOutOfBounds { index: acc_idx })?;
        let mut out = Vec::with_capacity(total);
        if acc.component_type == COMP_F32 {
            let elem_bytes = comps * 4;
            if stride == elem_bytes {
                let data = &slice[base_off..base_off + total * 4];
                out.extend(
                    data.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            } else {
                for i in 0..acc.count {
                    let off = base_off + i * stride;
                    out.extend(
                        slice[off..off + elem_bytes]
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
            }
            return Ok(out);
        }
        let cs = component_byte_size(acc.component_type)?;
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
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(acc.count);
        match acc.component_type {
            COMP_U16 => {
                if stride == 2 {
                    let data = &slice[base_off..base_off + acc.count * 2];
                    out.extend(
                        data.chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32),
                    );
                } else {
                    for i in 0..acc.count {
                        let off = base_off + i * stride;
                        out.push(u16::from_le_bytes([slice[off], slice[off + 1]]) as u32);
                    }
                }
            }
            COMP_U32 => {
                if stride == 4 {
                    let data = &slice[base_off..base_off + acc.count * 4];
                    out.extend(
                        data.chunks_exact(4)
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                } else {
                    for i in 0..acc.count {
                        let off = base_off + i * stride;
                        out.push(u32::from_le_bytes([
                            slice[off],
                            slice[off + 1],
                            slice[off + 2],
                            slice[off + 3],
                        ]));
                    }
                }
            }
            COMP_U8 => {
                if stride == 1 {
                    let data = &slice[base_off..base_off + acc.count];
                    out.extend(data.iter().map(|&b| b as u32));
                } else {
                    for i in 0..acc.count {
                        out.push(slice[base_off + i * stride] as u32);
                    }
                }
            }
            other => return Err(GltfError::UnsupportedComponentType(other)),
        }
        Ok(out)
    }

    fn read_mat4_f32(&self, acc_idx: usize) -> Result<Vec<[[f32; 4]; 4]>, GltfError> {
        let (slice, base_off, stride, acc) =
            self.resolve_accessor_slice(acc_idx, AccessorType::Mat4)?;
        if acc.component_type != COMP_F32 {
            return Err(GltfError::UnsupportedComponentType(acc.component_type));
        }
        if acc.count == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(acc.count);
        #[inline]
        fn decode_mat4(c: &[u8]) -> [[f32; 4]; 4] {
            [
                [
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                    f32::from_le_bytes([c[12], c[13], c[14], c[15]]),
                ],
                [
                    f32::from_le_bytes([c[16], c[17], c[18], c[19]]),
                    f32::from_le_bytes([c[20], c[21], c[22], c[23]]),
                    f32::from_le_bytes([c[24], c[25], c[26], c[27]]),
                    f32::from_le_bytes([c[28], c[29], c[30], c[31]]),
                ],
                [
                    f32::from_le_bytes([c[32], c[33], c[34], c[35]]),
                    f32::from_le_bytes([c[36], c[37], c[38], c[39]]),
                    f32::from_le_bytes([c[40], c[41], c[42], c[43]]),
                    f32::from_le_bytes([c[44], c[45], c[46], c[47]]),
                ],
                [
                    f32::from_le_bytes([c[48], c[49], c[50], c[51]]),
                    f32::from_le_bytes([c[52], c[53], c[54], c[55]]),
                    f32::from_le_bytes([c[56], c[57], c[58], c[59]]),
                    f32::from_le_bytes([c[60], c[61], c[62], c[63]]),
                ],
            ]
        }
        if stride == 64 {
            let data = &slice[base_off..base_off + acc.count * 64];
            out.extend(data.chunks_exact(64).map(decode_mat4));
        } else {
            for i in 0..acc.count {
                let off = base_off + i * stride;
                out.push(decode_mat4(&slice[off..off + 64]));
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 6. Top-Level `.glb` Parser Entrypoint
// ============================================================================

/// Parses a binary glTF 2.0 (`.glb`) container into a [`GltfWebScene`].
///
/// Validates the 12-byte header (`"glTF"`, version `2`, total length), slices
/// the mandatory `JSON` chunk and optional `BIN` chunk with overflow-safe
/// bounds checks, and extracts meshes, PBR materials, node hierarchy, skins,
/// and animation channels using a single-pass zero-DOM streaming JSON parser.
pub fn parse_glb(bytes: &[u8]) -> Result<GltfWebScene, GltfError> {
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

    // First chunk MUST be JSON.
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

    // Optional BIN chunk (plus skip any unknown trailing chunks safely).
    let mut bin_chunk: Option<&[u8]> = None;
    while cursor < container.len() {
        let hdr_end = cursor
            .checked_add(GLB_CHUNK_HEADER_LEN)
            .ok_or(GltfError::TruncatedChunk)?;
        if hdr_end > container.len() {
            return Err(GltfError::TruncatedChunk);
        }
        let chunk_len = read_le_u32(container, cursor).ok_or(GltfError::TruncatedChunk)? as usize;
        let chunk_type = read_le_u32(container, cursor + 4).ok_or(GltfError::TruncatedChunk)?;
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
    let raw = StreamingJson::new(json_str).parse_gltf_root()?;

    // Asset header validation
    if !raw.has_asset {
        return Err(GltfError::JsonSyntaxError("missing asset object"));
    }
    let asset_version = raw
        .asset_version
        .ok_or(GltfError::JsonSyntaxError("missing asset.version"))?;
    let generator = raw.generator;

    // Validate bufferViews
    let mut buffer_views = Vec::with_capacity(raw.buffer_views.len());
    for bv in raw.buffer_views {
        let byte_length = bv
            .byte_length
            .ok_or(GltfError::JsonSyntaxError("bufferView missing byteLength"))?;
        buffer_views.push(BufferViewDesc {
            byte_offset: bv.byte_offset,
            byte_length,
            byte_stride: bv.byte_stride,
        });
    }

    // Validate accessors
    let mut accessors = Vec::with_capacity(raw.accessors.len());
    for acc in raw.accessors {
        let component_type = acc
            .component_type
            .ok_or(GltfError::JsonSyntaxError("accessor missing componentType"))?;
        let count = acc
            .count
            .ok_or(GltfError::JsonSyntaxError("accessor missing count"))?;
        let ty_str = acc
            .ty
            .ok_or(GltfError::JsonSyntaxError("accessor missing type"))?;
        let ty = AccessorType::from_str(ty_str.as_str())?;
        accessors.push(AccessorDesc {
            buffer_view: acc.buffer_view,
            byte_offset: acc.byte_offset,
            component_type,
            count,
            ty,
            normalized: acc.normalized,
        });
    }

    let bin_ctx = BinaryContext {
        bin: bin_chunk,
        buffer_views,
        accessors,
    };

    let materials = raw.materials;

    // Decode meshes
    let mut meshes = Vec::with_capacity(raw.meshes.len());
    for raw_mesh in raw.meshes {
        let mut primitives = Vec::with_capacity(raw_mesh.primitives.len());
        for prim in raw_mesh.primitives {
            if !prim.has_attributes {
                return Err(GltfError::JsonSyntaxError("primitive missing attributes"));
            }
            let positions = if let Some(pos_idx) = prim.pos_acc {
                bin_ctx.read_vec3_f32(pos_idx)?
            } else {
                Vec::new()
            };
            let indices = if let Some(idx_acc) = prim.indices_acc {
                bin_ctx.read_indices_u32(idx_acc)?
            } else {
                (0..positions.len() as u32).collect()
            };
            let normals = if let Some(norm_idx) = prim.norm_acc {
                bin_ctx.read_vec3_f32(norm_idx)?
            } else {
                compute_flat_normals(&positions, &indices)
            };
            let uvs = if let Some(uv_idx) = prim.uv_acc {
                bin_ctx.read_vec2_f32(uv_idx)?
            } else {
                Vec::new()
            };
            primitives.push(GltfPrimitive {
                positions,
                normals,
                uvs,
                indices,
                material_index: prim.material_index,
            });
        }
        meshes.push(GltfMesh {
            name: raw_mesh.name,
            primitives,
        });
    }

    // Populate parent back-links and validate hierarchy in O(N) (no OOB, multi-parent, or cycles).
    let mut nodes = raw.nodes;
    let node_count = nodes.len();
    if node_count > 0 {
        let mut parents: Vec<Option<usize>> = vec![None; node_count];
        for (p_idx, node) in nodes.iter().enumerate() {
            for &c_idx in &node.children {
                if c_idx >= node_count || c_idx == p_idx || parents[c_idx].is_some() {
                    return Err(GltfError::InvalidHierarchy);
                }
                parents[c_idx] = Some(p_idx);
            }
        }
        for i in 0..node_count {
            nodes[i].parent = parents[i];
        }
        // O(N) 3-color cycle detection: 0 = unvisited, 1 = on current path, 2 = verified acyclic.
        let mut state = vec![0u8; node_count];
        for start in 0..node_count {
            if state[start] != 0 {
                continue;
            }
            let mut cur = Some(start);
            while let Some(u) = cur {
                match state[u] {
                    0 => {
                        state[u] = 1;
                        cur = parents[u];
                    }
                    1 => return Err(GltfError::InvalidHierarchy),
                    _ => break,
                }
            }
            let mut mark = Some(start);
            while let Some(u) = mark {
                if state[u] == 1 {
                    state[u] = 2;
                    mark = parents[u];
                } else {
                    break;
                }
            }
        }
    }

    // Validate default scene root nodes
    let mut root_nodes = Vec::new();
    let scene_idx = raw.scene_idx.unwrap_or(0);
    if let Some(sc_nodes) = raw.scenes.get(scene_idx) {
        root_nodes.reserve(sc_nodes.len());
        for &idx in sc_nodes {
            if idx >= node_count {
                return Err(GltfError::InvalidHierarchy);
            }
            root_nodes.push(idx);
        }
    }

    // Decode skins
    let mut skins = Vec::with_capacity(raw.skins.len());
    for raw_skin in raw.skins {
        let inverse_bind_matrices = if let Some(ibm_acc) = raw_skin.ibm_acc {
            bin_ctx.read_mat4_f32(ibm_acc)?
        } else {
            vec![mat4_identity(); raw_skin.joints.len()]
        };
        skins.push(GltfSkin {
            name: raw_skin.name,
            skeleton: raw_skin.skeleton,
            joints: raw_skin.joints,
            inverse_bind_matrices,
        });
    }

    // Decode animations
    let mut anim_channels = Vec::new();
    for raw_anim in raw.animations {
        for ch in raw_anim.channels {
            let Some(sampler_idx) = ch.sampler else {
                continue;
            };
            let Some(sampler) = raw_anim.samplers.get(sampler_idx) else {
                continue;
            };
            let Some(target_node) = ch.target_node else {
                continue;
            };
            let Some(path) = ch.path else {
                continue;
            };
            let input_acc = sampler
                .input
                .ok_or(GltfError::JsonSyntaxError("sampler missing input"))?;
            let output_acc = sampler
                .output
                .ok_or(GltfError::JsonSyntaxError("sampler missing output"))?;

            let times = bin_ctx.read_scalar_f32(input_acc)?;
            let values = bin_ctx.read_flat_f32(output_acc)?;
            anim_channels.push(GltfAnimChannel {
                animation_name: raw_anim.name.clone(),
                target_node,
                path,
                interpolation: sampler.interpolation,
                times,
                values,
            });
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

// ============================================================================
// 7. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    /// Packs a JSON string and optional BIN payload into a valid spec-compliant
    /// 4-byte-aligned GLB container.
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

    #[test]
    fn parse_synthetic_glb_scene_hierarchy_pbr_skin_and_animation() {
        let mut bin = Vec::new();
        // 0: POSITION (3 vertices)
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[-0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.0, 0.5, 0.0],
        );
        // 1: NORMAL (3 vertices)
        let (nrm_off, nrm_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        );
        // 2: TEXCOORD_0 (3 vertices)
        let (uv_off, uv_len) = push_f32s(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.5, 1.0]);
        // 3: INDICES (3 u16s)
        let (idx_off, idx_len) = push_u16s(&mut bin, &[0, 1, 2]);
        // 4: Animation times (2 keyframes: 0.0s, 2.0s)
        let (time_off, time_len) = push_f32s(&mut bin, &[0.0, 2.0]);
        // 5: Animation translation values ([0,0,0] -> [4,2,0])
        let (tr_off, tr_len) = push_f32s(&mut bin, &[0.0, 0.0, 0.0, 4.0, 2.0, 0.0]);
        // 6: Inverse bind matrix (1 identity mat4)
        let (ibm_off, ibm_len) = push_f32s(
            &mut bin,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );

        let json = format!(
            r#"{{
              "asset": {{ "version": "2.0", "generator": "sex-gl-test" }},
              "scene": 0,
              "scenes": [{{ "nodes": [0] }}],
              "nodes": [
                {{ "name": "Root", "translation": [1.0, 2.0, 3.0], "scale": [2.0, 2.0, 2.0], "children": [1] }},
                {{ "name": "ChildMesh", "translation": [0.5, 0.0, 0.0], "mesh": 0, "skin": 0 }}
              ],
              "materials": [{{
                "name": "GoldPBR",
                "pbrMetallicRoughness": {{
                  "baseColorFactor": [1.0, 0.8, 0.2, 0.9],
                  "metallicFactor": 0.95,
                  "roughnessFactor": 0.25
                }},
                "emissiveFactor": [0.1, 0.05, 0.0],
                "alphaMode": "MASK",
                "alphaCutoff": 0.4,
                "doubleSided": true
              }}],
              "meshes": [{{
                "name": "Tri",
                "primitives": [{{
                  "attributes": {{ "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }},
                  "indices": 3,
                  "material": 0
                }}]
              }}],
              "skins": [{{
                "name": "Armature",
                "skeleton": 0,
                "joints": [0],
                "inverseBindMatrices": 6
              }}],
              "animations": [{{
                "name": "Slide",
                "samplers": [{{ "input": 4, "output": 5, "interpolation": "LINEAR" }}],
                "channels": [{{ "sampler": 0, "target": {{ "node": 0, "path": "translation" }} }}]
              }}],
              "bufferViews": [
                {{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }},
                {{ "buffer": 0, "byteOffset": {nrm_off}, "byteLength": {nrm_len} }},
                {{ "buffer": 0, "byteOffset": {uv_off}, "byteLength": {uv_len} }},
                {{ "buffer": 0, "byteOffset": {idx_off}, "byteLength": {idx_len} }},
                {{ "buffer": 0, "byteOffset": {time_off}, "byteLength": {time_len} }},
                {{ "buffer": 0, "byteOffset": {tr_off}, "byteLength": {tr_len} }},
                {{ "buffer": 0, "byteOffset": {ibm_off}, "byteLength": {ibm_len} }}
              ],
              "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" }},
                {{ "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }},
                {{ "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR" }},
                {{ "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 6, "componentType": 5126, "count": 1, "type": "MAT4" }}
              ]
            }}"#
        );

        let glb = build_glb(&json, Some(&bin));
        let mut scene = parse_glb(&glb).expect("valid synthetic GLB should parse");

        assert_eq!(scene.asset_version, "2.0");
        assert_eq!(scene.generator.as_deref(), Some("sex-gl-test"));
        assert_eq!(scene.root_nodes, vec![0]);
        assert_eq!(scene.nodes.len(), 2);
        assert_eq!(scene.nodes[1].parent, Some(0));

        // Mesh extraction
        assert_eq!(scene.meshes.len(), 1);
        let prim = &scene.meshes[0].primitives[0];
        assert_eq!(prim.positions.len(), 3);
        assert_eq!(prim.normals.len(), 3);
        assert_eq!(prim.uvs.len(), 3);
        assert_eq!(prim.indices, vec![0, 1, 2]);
        assert_eq!(prim.uvs[2], [0.5, 1.0]);

        // Hierarchy world matrix: Root translates [1,2,3] & scales 2x; Child translates [0.5,0,0]
        // Expected child world translation = [1 + 2*0.5, 2, 3] = [2.0, 2.0, 3.0]
        let world = scene.compute_world_matrices();
        assert!((world[1][3][0] - 2.0).abs() < 1e-5);
        assert!((world[1][3][1] - 2.0).abs() < 1e-5);
        assert!((world[1][3][2] - 3.0).abs() < 1e-5);

        // PBR material -> ThreeMaterial::Standard
        assert_eq!(scene.materials.len(), 1);
        let three_mat = scene.materials[0].to_three_material();
        match three_mat {
            ThreeMaterial::Standard(std_mat) => {
                assert!((std_mat.color[0] - 1.0).abs() < 1e-5);
                assert!((std_mat.color[1] - 0.8).abs() < 1e-5);
                assert!((std_mat.metalness - 0.95).abs() < 1e-5);
                assert!((std_mat.roughness - 0.25).abs() < 1e-5);
                assert!((std_mat.alpha_test - 0.4).abs() < 1e-5);
                assert!((std_mat.opacity - 0.9).abs() < 1e-5);
            }
            _ => panic!("expected ThreeMaterial::Standard"),
        }

        // Skin extraction
        assert_eq!(scene.skins.len(), 1);
        assert_eq!(scene.skins[0].joints, vec![0]);
        assert_eq!(scene.skins[0].inverse_bind_matrices, vec![mat4_identity()]);

        // Animation channel sampling at t = 1.0s (midpoint -> [2.0, 1.0, 0.0])
        assert_eq!(scene.anim_channels.len(), 1);
        scene.apply_animation(1.0);
        assert!((scene.nodes[0].translation[0] - 2.0).abs() < 1e-5);
        assert!((scene.nodes[0].translation[1] - 1.0).abs() < 1e-5);
        let world_anim = scene.compute_world_matrices();
        // Child world x = 2.0 + 2.0 * 0.5 = 3.0
        assert!((world_anim[1][3][0] - 3.0).abs() < 1e-5);

        // Renderables build cleanly for ThreeJsMesh
        let renderables = scene.build_threejs_renderables();
        assert_eq!(renderables.len(), 1);
        let mesh_ref = renderables[0].as_threejs_mesh();
        assert_eq!(mesh_ref.vertices.len(), 3);
        assert_eq!(mesh_ref.indices, &[[0, 1, 2]]);
    }

    #[test]
    fn reject_truncated_and_corrupted_glb_containers() {
        // 1. Too short (< 12 bytes)
        assert_eq!(parse_glb(&[0u8; 8]), Err(GltfError::TooShort));

        // 2. Bad magic
        let mut bad_magic = build_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        bad_magic[0] = b'X';
        assert!(matches!(parse_glb(&bad_magic), Err(GltfError::InvalidMagic(_))));

        // 3. Unsupported version (v1)
        let mut bad_ver = build_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(parse_glb(&bad_ver), Err(GltfError::UnsupportedVersion(1)));

        // 4. Declared length exceeds actual slice (truncated file)
        let valid = build_glb(r#"{"asset":{"version":"2.0"}}"#, None);
        let truncated = &valid[..valid.len() - 4];
        assert!(matches!(
            parse_glb(truncated),
            Err(GltfError::DeclaredLengthMismatch { .. })
        ));

        // 5. Truncated JSON chunk length inside valid total length
        let mut bad_chunk = valid.clone();
        bad_chunk[12..16].copy_from_slice(&9999u32.to_le_bytes());
        assert_eq!(parse_glb(&bad_chunk), Err(GltfError::TruncatedChunk));

        // 6. Wrong first chunk type (BIN instead of JSON)
        let mut wrong_type = valid.clone();
        wrong_type[16..20].copy_from_slice(&CHUNK_TYPE_BIN.to_le_bytes());
        assert_eq!(parse_glb(&wrong_type), Err(GltfError::MissingJsonChunk));

        // 7. Invalid UTF-8 in JSON chunk
        let mut bad_utf8 = valid.clone();
        bad_utf8[20] = 0xFF;
        bad_utf8[21] = 0xFE;
        assert_eq!(parse_glb(&bad_utf8), Err(GltfError::InvalidJsonUtf8));

        // 8. Accessor / BufferView out of bounds of BIN chunk
        let oob_json = r#"{
          "asset": { "version": "2.0" },
          "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
          "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 1024 }],
          "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }"#;
        let oob_glb = build_glb(oob_json, Some(&[0u8; 16]));
        assert_eq!(
            parse_glb(&oob_glb),
            Err(GltfError::BufferViewOutOfBounds { index: 0 })
        );

        // 9. Cyclic node hierarchy rejected
        let cycle_json = r#"{
          "asset": { "version": "2.0" },
          "nodes": [
            { "children": [1] },
            { "children": [0] }
          ]
        }"#;
        let cycle_glb = build_glb(cycle_json, None);
        assert_eq!(parse_glb(&cycle_glb), Err(GltfError::InvalidHierarchy));
    }

    #[test]
    fn glb_omitted_normals_and_indices_auto_generated() {
        let mut bin = Vec::new();
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let json = format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "meshes": [{{ "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}] }}],
              "bufferViews": [{{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }}],
              "accessors": [{{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }}]
            }}"#
        );
        let glb = build_glb(&json, Some(&bin));
        let scene = parse_glb(&glb).expect("parse ok");
        let prim = &scene.meshes[0].primitives[0];
        assert_eq!(prim.indices, vec![0, 1, 2]);
        assert_eq!(prim.normals.len(), 3);
        // Cross product of (1,0,0) x (0,1,0) = (0,0,1)
        for n in &prim.normals {
            assert!((n[2] - 1.0).abs() < 1e-5);
        }
    }
}
