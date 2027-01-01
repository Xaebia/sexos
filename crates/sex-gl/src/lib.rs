// SPDX-License-Identifier: GPL-3.0-only
//! Software WebGL: GLSL ES shaders translated for naga and run by an interpreter, drawn
//! by a rasterizer with depth testing, blending and textures.
//!
//! [`Context`] mirrors the WebGL 1 API with integer object names chosen by the caller.
#![no_std]
extern crate alloc;

pub mod about_gpu;
pub mod canvas_gl_bridge;
pub mod exec;
pub mod glsl;
pub mod gltf_loader_web;
pub mod gpu;
pub mod nvk_bridge;
pub mod post_process;
pub mod program;
pub mod raster;
pub mod spirv;
pub mod threejs_materials;
pub mod threejs_scene_graph;
pub mod webgl2_ext;
pub mod webgl2_glsl300;
pub mod webgpu_compute;
pub mod webxr_stereo;
pub mod wgsl_webgpu_render;

pub use about_gpu::{
    render_about_gpu_html, run_spirv_selftest_probe, AboutGpuReport, GpuHardwareTelemetry,
    NvkHardwareIdentity,
};
pub use gltf_loader_web::{
    parse_glb, trs_to_mat4, GltfAlphaMode, GltfAnimChannel, GltfAnimPath, GltfError,
    GltfInterpolation, GltfMesh, GltfNode, GltfPbrMaterial, GltfPrimitive, GltfSkin,
    GltfThreeJsRenderable, GltfWebScene, CHUNK_TYPE_BIN, CHUNK_TYPE_JSON, GLB_HEADER_LEN,
    GLB_MAGIC, GLB_VERSION,
};
pub use nvk_bridge::{
    compute_shader_hash, fnv1a_64, fnv1a_64_extend, shader_pair_hash, GpuBackend, GpuBackendKind,
    GpuComputeShader, GpuDeviceInfo, GpuDispatchKind, GpuDispatchPacket, GpuDriverBridge,
    GpuShaderPair, GpuSubmitOutcome, NvkPipelineCache, ShaderLanguage,
};
pub use post_process::{
    aces_filmic_safe, sanitize_hdr_channel, PostProcessConfig, PostProcessError,
    PostProcessPipeline,
};

pub use canvas_gl_bridge::{
    Canvas3dAttributes, Canvas3dContext, Canvas3dError, Canvas3dStats, CanvasContextKind,
    CanvasLifecycleEvent, ContextLossReason, ContextLossState, DisplaySurfaceView, Rgba8Swapchain,
    ThreeJsMesh, ThreeJsPassParams, ThreeJsPassReport, ThreeJsVertex, WebGpuDispatchReport,
    WebXrStereoReport,
};

pub use threejs_materials::{
    aces_filmic_tone_map, brdf_blinn_phong, brdf_ggx, d_ggx, distance_attenuation,
    encode_output_rgba8, f_schlick, f_schlick_roughness, f_schlick_scalar, linear_to_srgb,
    linear_to_srgb_channel, mat4_identity, mat4_look_at, mat4_mul, mat4_mul_vec4, mat4_ortho,
    pack_rgba8_u32, shade_basic, shade_lambert, shade_phong, shade_physical, shade_standard,
    shade_surface, spot_attenuation, srgb_to_linear, srgb_to_linear_channel, tone_map,
    v_ggx_smith_correlated, AmbientLight, DirectionalLight, HemisphereLight, MeshBasicMaterial,
    MeshLambertMaterial, MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial, PointLight,
    RenderOutputConfig, SceneLights, ShaderOutput, ShadowMap2D, SpotLight, SurfaceInput,
    ThreeMaterial, ToneMapping, DEFAULT_DIELECTRIC_F0, MIN_ROUGHNESS, RECIPROCAL_PI,
};
pub use webgl2_ext::{
    CubeFace, CubeMapTexture, FilterMode, InstanceAttribOffset, InstancedDrawCall,
    InstancedDrawKind, MipLevel, MipTexture, Std140Layout, Std140Type, UboBinding,
    UboBindingTable, UboError, VertexArrayObject, VertexArrayTable, VertexAttribBinding, WrapMode,
};
pub use webgpu_compute::{
    execute_render_bundles, BarrierTracker, BindGroup, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutEntry, BindingResource, BindingType, BufferAccess, BufferUsage, ComputePass,
    ComputePassSummary, ComputePipeline, DispatchRecord, HazardKind, IndexFormat, MemoryBarrier,
    RenderBundle, RenderBundleCommand, RenderBundleDescriptor, RenderBundleEncoder,
    RenderBundleSink, ShaderStage, ShaderStageFlags, TextureFormat, WebGpuError, WorkgroupAxis,
    MAX_BINDINGS_PER_GROUP, MAX_BIND_GROUPS, MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
    MAX_STORAGE_BUFFER_BINDING_SIZE, MAX_UNIFORM_BUFFER_BINDING_SIZE, MAX_VERTEX_BUFFERS,
    MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT, MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
};
pub use webxr_stereo::{
    quat_conjugate, quat_from_axis_angle, quat_mul, quat_normalize, quat_rotate_vec3, quat_slerp,
    xr_mat4_mul, xr_mat4_mul_vec4, FoveationConfig, FoveationGrid, FoveationTier, ProjectionZMode,
    XrEye, XrFov, XrFrame, XrGamepadButton, XrGamepadState, XrHandJoint, XrHandPose, XrHandedness,
    XrInputEvent, XrInputEventKind, XrInputSource, XrInputTracker, XrJointPose, XrReferenceSpace,
    XrRenderState, XrRigidTransform, XrSession, XrSessionMode, XrTargetRayMode, XrView,
    XrViewerPose, XrViewport, XrVisibilityState, DEFAULT_DEPTH_FAR, DEFAULT_DEPTH_NEAR,
    DEFAULT_FLOOR_HEIGHT_METERS, DEFAULT_IPD_METERS, XR_HAND_JOINT_COUNT,
};

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use exec::{Io, Textures};
use glsl::{SamplerKind, Stage};
use program::{Program, Shader};
use raster::{gl as rg, Fixed, Frag, Shade, Target, Vert};

/// WebGL enums the context reads.
pub mod enums {
    pub const DEPTH_BUFFER_BIT: u32 = 0x0100;
    pub const STENCIL_BUFFER_BIT: u32 = 0x0400;
    pub const COLOR_BUFFER_BIT: u32 = 0x4000;
    pub const ARRAY_BUFFER: u32 = 0x8892;
    pub const ELEMENT_ARRAY_BUFFER: u32 = 0x8893;
    pub const BYTE: u32 = 0x1400;
    pub const UNSIGNED_BYTE: u32 = 0x1401;
    pub const SHORT: u32 = 0x1402;
    pub const UNSIGNED_SHORT: u32 = 0x1403;
    pub const INT: u32 = 0x1404;
    pub const UNSIGNED_INT: u32 = 0x1405;
    pub const FLOAT: u32 = 0x1406;
    pub const HALF_FLOAT: u32 = 0x140B;
    pub const HALF_FLOAT_OES: u32 = 0x8D61;
    pub const UNSIGNED_SHORT_4_4_4_4: u32 = 0x8033;
    pub const UNSIGNED_SHORT_5_5_5_1: u32 = 0x8034;
    pub const UNSIGNED_SHORT_5_6_5: u32 = 0x8363;
    pub const CULL_FACE: u32 = 0x0B44;
    pub const BLEND: u32 = 0x0BE2;
    pub const DEPTH_TEST: u32 = 0x0B71;
    pub const SCISSOR_TEST: u32 = 0x0C11;
    pub const POLYGON_OFFSET_FILL: u32 = 0x8037;
    pub const CW: u32 = 0x0900;
    pub const CCW: u32 = 0x0901;
    pub const TEXTURE_2D: u32 = 0x0DE1;
    pub const TEXTURE_CUBE_MAP: u32 = 0x8513;
    pub const TEXTURE_3D: u32 = 0x806F;
    pub const TEXTURE_2D_ARRAY: u32 = 0x8C1A;
    pub const TEXTURE_CUBE_MAP_POSITIVE_X: u32 = 0x8515;
    pub const COLOR_ATTACHMENT0: u32 = 0x8CE0;
    pub const TEXTURE0: u32 = 0x84C0;
    pub const TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const TEXTURE_WRAP_S: u32 = 0x2802;
    pub const TEXTURE_WRAP_T: u32 = 0x2803;
    pub const NEAREST: u32 = 0x2600;
    pub const LINEAR: u32 = 0x2601;
    pub const NEAREST_MIPMAP_NEAREST: u32 = 0x2700;
    pub const LINEAR_MIPMAP_NEAREST: u32 = 0x2701;
    pub const NEAREST_MIPMAP_LINEAR: u32 = 0x2702;
    pub const LINEAR_MIPMAP_LINEAR: u32 = 0x2703;
    pub const REPEAT: u32 = 0x2901;
    pub const CLAMP_TO_EDGE: u32 = 0x812F;
    pub const MIRRORED_REPEAT: u32 = 0x8370;
    pub const ALPHA: u32 = 0x1906;
    pub const RGB: u32 = 0x1907;
    pub const RGBA: u32 = 0x1908;
    pub const LUMINANCE: u32 = 0x1909;
    pub const LUMINANCE_ALPHA: u32 = 0x190A;
    pub const RED: u32 = 0x1903;
    pub const RG: u32 = 0x8227;
    pub const RED_INTEGER: u32 = 0x8D94;
    pub const RG_INTEGER: u32 = 0x8228;
    pub const RGB_INTEGER: u32 = 0x8D98;
    pub const RGBA_INTEGER: u32 = 0x8D99;
    pub const UNPACK_ALIGNMENT: u32 = 0x0CF5;
    pub const UNPACK_FLIP_Y_WEBGL: u32 = 0x9240;
    pub const UNPACK_PREMULTIPLY_ALPHA_WEBGL: u32 = 0x9241;
    pub const NO_ERROR: u32 = 0;
    pub const INVALID_ENUM: u32 = 0x0500;
    pub const INVALID_VALUE: u32 = 0x0501;
    pub const INVALID_OPERATION: u32 = 0x0502;
    pub const VERTEX_SHADER: u32 = 0x8B31;
    pub const FRAGMENT_SHADER: u32 = 0x8B30;
}
use enums::*;

pub const MAX_ATTRIBS: usize = 16;
pub const MAX_UNITS: usize = 16;
/// Largest texture or drawing-buffer side.
pub const MAX_SIZE: u32 = 4096;

/// Runs `f(i)` for every `i` in `0..n`, on several cores at once if it can.
pub type Parallel = fn(usize, &(dyn Fn(usize) + Sync));

static PARALLEL_FN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static PARALLEL_CORES: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(1);

/// Draws covering at least this many pixels are split across cores.
const PARALLEL_PIXELS: u64 = 24_000;

/// Lets draws run on `cores` cores through `run` (the program's thread pool).
pub fn set_parallel(run: Parallel, cores: usize) {
    PARALLEL_FN.store(run as usize, core::sync::atomic::Ordering::Relaxed);
    PARALLEL_CORES.store(cores.max(1), core::sync::atomic::Ordering::Relaxed);
}

fn parallel() -> (Option<Parallel>, usize) {
    let f = PARALLEL_FN.load(core::sync::atomic::Ordering::Relaxed);
    // SAFETY: only `set_parallel` stores here, and it stores a `Parallel`.
    let run = (f != 0).then(|| unsafe { core::mem::transmute::<usize, Parallel>(f) });
    (run, PARALLEL_CORES.load(core::sync::atomic::Ordering::Relaxed))
}
/// Mip levels a texture keeps (4096 down to 1).
pub const MAX_LEVELS: usize = 13;

#[derive(Clone, Copy, Debug)]
pub struct Attrib {
    pub enabled: bool,
    pub buffer: u32,
    pub size: u32,
    pub ty: u32,
    pub normalized: bool,
    pub stride: u32,
    pub offset: u32,
    pub divisor: u32,
    /// Integer components reach the shader as integers (vertexAttribIPointer, WebGPU
    /// uint/sint formats), not converted to floats.
    pub integer: bool,
}

impl Default for Attrib {
    fn default() -> Self { Self { enabled: false, buffer: 0, size: 4, ty: FLOAT, normalized: false, stride: 0, offset: 0, divisor: 0, integer: false } }
}

#[derive(Clone, Default)]
pub struct Vao {
    pub element: u32,
    pub attribs: [Attrib; MAX_ATTRIBS],
}

/// One texture image; row 0 is t = 0. Normalized textures keep RGBA8 in `px`
/// (`r | g << 8 | b << 16 | a << 24`); float and integer ones keep four 32-bit lanes per
/// texel in `raw` (f32, u32 or i32 bits).
#[derive(Clone, Default)]
pub struct Level {
    pub width: u32,
    pub height: u32,
    pub px: Vec<u32>,
    pub class: Class,
    pub raw: Vec<u32>,
}

/// What a texture's texels hold.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Class {
    #[default]
    Norm,
    Float,
    Uint,
    Int,
}

impl Class {
    /// The class texImage2D's format and type give.
    pub fn of(format: u32, ty: u32) -> Class {
        let integer = matches!(format, RED_INTEGER | RG_INTEGER | RGB_INTEGER | RGBA_INTEGER);
        match ty {
            _ if integer => if matches!(ty, BYTE | SHORT | INT) { Class::Int } else { Class::Uint },
            FLOAT | HALF_FLOAT | HALF_FLOAT_OES => Class::Float,
            _ => Class::Norm,
        }
    }
}

/// Exact `(floor(x), floor(x) as i32)` without `libm::floorf` call overhead on finite in-range coordinates.
#[inline(always)]
fn fast_floor_i32(x: f32) -> (f32, i32) {
    if x.abs() < 8_388_608.0 {
        let xi = x as i32;
        let xf = xi as f32;
        if x < xf { ((xi - 1) as f32, xi - 1) } else { (xf, xi) }
    } else {
        let f = libm::floorf(x);
        (f, f as i32)
    }
}

/// Exact `i as f32 / 255.0` lookup table (bit-identical to float division, zero div latency).
const INV255: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

#[inline(always)]
fn level_storage_ok(l: &Level) -> bool {
    let Some(n) = (l.width as usize).checked_mul(l.height as usize) else { return false };
    if n == 0 { return false; }
    match l.class {
        Class::Norm => l.px.len() >= n,
        _ => n.checked_mul(4).is_some_and(|m| l.raw.len() >= m),
    }
}

impl Level {
    /// The next mip level: half the size (at least 1), each texel the mean of the 2x2
    /// texels it covers.
    fn halved(&self) -> Level {
        if !level_storage_ok(self) {
            return Level { width: 0, height: 0, class: self.class, ..Level::default() };
        }
        let (w, h) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let (sw, sh) = (self.width as usize, self.height as usize);
        let (wu, hu) = (w as usize, h as usize);
        let mut out = Level { width: w, height: h, class: self.class, ..Level::default() };
        if self.class == Class::Norm {
            out.px = Vec::with_capacity(wu * hu);
            let px = &self.px;
            let sw_last = sw - 1;
            let sh_last = sh - 1;
            for y in 0..hu {
                let y0 = (2 * y).min(sh_last) * sw;
                let y1 = (2 * y + 1).min(sh_last) * sw;
                let r0 = &px[y0..y0 + sw];
                let r1 = &px[y1..y1 + sw];
                for x in 0..wu {
                    let x0 = (2 * x).min(sw_last);
                    let x1 = (2 * x + 1).min(sw_last);
                    let (p0, p1, p2, p3) = (r0[x0], r0[x1], r1[x0], r1[x1]);
                    // SWAR exact ((c0+c1+c2+c3+2)/4) for R|B and G|A in parallel (max sum 1022 < 65536).
                    let rb = ((p0 & 0x00FF_00FF)
                        + (p1 & 0x00FF_00FF)
                        + (p2 & 0x00FF_00FF)
                        + (p3 & 0x00FF_00FF)
                        + 0x0002_0002)
                        >> 2
                        & 0x00FF_00FF;
                    let ga = (((p0 >> 8) & 0x00FF_00FF)
                        + ((p1 >> 8) & 0x00FF_00FF)
                        + ((p2 >> 8) & 0x00FF_00FF)
                        + ((p3 >> 8) & 0x00FF_00FF)
                        + 0x0002_0002)
                        >> 2
                        & 0x00FF_00FF;
                    out.px.push(rb | (ga << 8));
                }
            }
        } else {
            out.raw = Vec::with_capacity(4 * wu * hu);
            let raw = &self.raw;
            let sw_last = sw - 1;
            let sh_last = sh - 1;
            for y in 0..hu {
                let y0 = (2 * y).min(sh_last) * sw;
                let y1 = (2 * y + 1).min(sh_last) * sw;
                for x in 0..wu {
                    let x0 = (2 * x).min(sw_last);
                    let x1 = (2 * x + 1).min(sw_last);
                    let (i0, i1, i2, i3) = (4 * (y0 + x0), 4 * (y0 + x1), 4 * (y1 + x0), 4 * (y1 + x1));
                    for k in 0..4 {
                        let sum = f32::from_bits(raw[i0 + k])
                            + f32::from_bits(raw[i1 + k])
                            + f32::from_bits(raw[i2 + k])
                            + f32::from_bits(raw[i3 + k]);
                        out.raw.push((sum * 0.25).to_bits());
                    }
                }
            }
        }
        out
    }

    /// The texel's four lanes as a shader reads them.
    #[inline]
    fn bits(&self, x: i32, y: i32) -> [u32; 4] {
        let i = (y as u32 * self.width + x as u32) as usize;
        match self.class {
            Class::Norm => {
                let Some(&p) = self.px.get(i) else { return [0; 4] };
                [
                    INV255[(p & 0xFF) as usize].to_bits(),
                    INV255[((p >> 8) & 0xFF) as usize].to_bits(),
                    INV255[((p >> 16) & 0xFF) as usize].to_bits(),
                    INV255[(p >> 24) as usize].to_bits(),
                ]
            }
            _ => {
                let base = 4 * i;
                if base + 4 > self.raw.len() { return [0; 4]; }
                [self.raw[base], self.raw[base + 1], self.raw[base + 2], self.raw[base + 3]]
            }
        }
    }
}

#[derive(Clone)]
pub struct Texture {
    pub target: u32,
    /// Level 0 of each face (one for 2D, six for cube maps).
    pub faces: Vec<Level>,
    /// Levels 1.. of each face (2D and cube maps), from generateMipmap or uploads.
    pub mips: Vec<Vec<Level>>,
    pub min_filter: u32,
    pub mag_filter: u32,
    pub wrap_s: u32,
    pub wrap_t: u32,
}

impl Texture {
    fn new(target: u32) -> Self {
        Texture { target, faces: vec![Level::default(); match target { TEXTURE_CUBE_MAP => 6, TEXTURE_3D | TEXTURE_2D_ARRAY => 0, _ => 1 }], mips: Vec::new(), min_filter: 0x2702, mag_filter: LINEAR, wrap_s: REPEAT, wrap_t: REPEAT }
    }

    #[inline]
    fn complete(&self) -> bool {
        if self.faces.len() == 1 {
            level_storage_ok(&self.faces[0])
        } else {
            !self.faces.is_empty() && self.faces.iter().all(level_storage_ok)
        }
    }

    /// Layers (2D arrays) or slices (3D): one level each.
    #[inline]
    fn layered(&self) -> bool { matches!(self.target, TEXTURE_3D | TEXTURE_2D_ARRAY) }

    #[inline(always)]
    fn fetch_norm_px(p: u32) -> [f32; 4] {
        [
            INV255[(p & 0xFF) as usize],
            INV255[((p >> 8) & 0xFF) as usize],
            INV255[((p >> 16) & 0xFF) as usize],
            INV255[(p >> 24) as usize],
        ]
    }

    #[inline]
    fn fetch(l: &Level, x: i32, y: i32) -> [f32; 4] {
        let i = (y as u32 * l.width + x as u32) as usize;
        match l.class {
            Class::Norm => l.px.get(i).map_or([0.0, 0.0, 0.0, 1.0], |&p| Self::fetch_norm_px(p)),
            Class::Float => {
                let base = 4 * i;
                if base + 4 > l.raw.len() { return [0.0, 0.0, 0.0, 1.0]; }
                [
                    f32::from_bits(l.raw[base]),
                    f32::from_bits(l.raw[base + 1]),
                    f32::from_bits(l.raw[base + 2]),
                    f32::from_bits(l.raw[base + 3]),
                ]
            }
            Class::Uint => {
                let base = 4 * i;
                if base + 4 > l.raw.len() { return [0.0, 0.0, 0.0, 1.0]; }
                [l.raw[base] as f32, l.raw[base + 1] as f32, l.raw[base + 2] as f32, l.raw[base + 3] as f32]
            }
            Class::Int => {
                let base = 4 * i;
                if base + 4 > l.raw.len() { return [0.0, 0.0, 0.0, 1.0]; }
                [
                    l.raw[base] as i32 as f32,
                    l.raw[base + 1] as i32 as f32,
                    l.raw[base + 2] as i32 as f32,
                    l.raw[base + 3] as i32 as f32,
                ]
            }
        }
    }

    fn level(&self, face: usize, mip: usize) -> Option<&Level> {
        if mip == 0 { self.faces.get(face) } else { self.mips.get(face)?.get(mip - 1) }
    }

    fn level_mut(&mut self, face: usize, mip: usize) -> Option<&mut Level> {
        if mip == 0 { self.faces.get_mut(face) } else { self.mips.get_mut(face)?.get_mut(mip - 1) }
    }

    /// Integer texture coordinates, array layer or cube face, and mip level.
    pub fn load(&self, c: [i32; 3]) -> [u32; 4] { self.load_level(c, 0) }

    fn load_level(&self, c: [i32; 3], mip: usize) -> [u32; 4] {
        let face = if self.target == TEXTURE_CUBE_MAP || self.layered() {
            if c[2] < 0 { return [0; 4]; }
            c[2] as usize
        } else {
            0
        };
        let Some(l) = self.level(face, mip) else { return [0; 4] };
        if c[0] < 0 || c[1] < 0 || c[0] >= l.width as i32 || c[1] >= l.height as i32 { return [0; 4]; }
        l.bits(c[0], c[1])
    }

    #[inline(always)]
    fn wrap(mode: u32, i: i32, n: i32) -> i32 {
        match mode {
            CLAMP_TO_EDGE => i.clamp(0, n - 1),
            MIRRORED_REPEAT => {
                let two_n = n << 1;
                let p = if (n & (n - 1)) == 0 {
                    i & (two_n - 1)
                } else {
                    i.rem_euclid(two_n)
                };
                if p < n { p } else { two_n - 1 - p }
            }
            _ => {
                if (n & (n - 1)) == 0 {
                    i & (n - 1)
                } else if (i as u32) < (n as u32) {
                    i
                } else {
                    i.rem_euclid(n)
                }
            }
        }
    }

    /// Level `l` at (s, t) with `filter`; `clamp` overrides the wrap modes (cube faces).
    #[inline]
    fn sample_level(&self, l: &Level, s: f32, t: f32, filter: u32, clamp: bool) -> [f32; 4] {
        let (w, h) = (l.width as i32, l.height as i32);
        if w <= 0 || h <= 0 { return [0.0, 0.0, 0.0, 1.0]; }
        let s = if s.is_finite() { s } else { 0.0 };
        let t = if t.is_finite() { t } else { 0.0 };
        let (wrap_s, wrap_t) = if clamp { (CLAMP_TO_EDGE, CLAMP_TO_EDGE) } else { (self.wrap_s, self.wrap_t) };
        if filter == NEAREST {
            let x = Self::wrap(wrap_s, fast_floor_i32(s * w as f32).1, w);
            let y = Self::wrap(wrap_t, fast_floor_i32(t * h as f32).1, h);
            return Self::fetch(l, x, y);
        }
        let (u, v) = (s * w as f32 - 0.5, t * h as f32 - 0.5);
        let (x0f, x0) = fast_floor_i32(u);
        let (y0f, y0) = fast_floor_i32(v);
        let (fx, fy) = (u - x0f, v - y0f);
        let (xa, xb) = (Self::wrap(wrap_s, x0, w), Self::wrap(wrap_s, x0.wrapping_add(1), w));
        let (ya, yb) = (Self::wrap(wrap_t, y0, h), Self::wrap(wrap_t, y0.wrapping_add(1), h));
        let (a, b, c, d) = if l.class == Class::Norm && l.px.len() >= (w as usize) * (h as usize) {
            let wu = w as usize;
            let ra = ya as usize * wu;
            let rb = yb as usize * wu;
            (
                Self::fetch_norm_px(l.px[ra + xa as usize]),
                Self::fetch_norm_px(l.px[ra + xb as usize]),
                Self::fetch_norm_px(l.px[rb + xa as usize]),
                Self::fetch_norm_px(l.px[rb + xb as usize]),
            )
        } else {
            (Self::fetch(l, xa, ya), Self::fetch(l, xb, ya), Self::fetch(l, xa, yb), Self::fetch(l, xb, yb))
        };
        let top0 = a[0] + (b[0] - a[0]) * fx;
        let bot0 = c[0] + (d[0] - c[0]) * fx;
        let top1 = a[1] + (b[1] - a[1]) * fx;
        let bot1 = c[1] + (d[1] - c[1]) * fx;
        let top2 = a[2] + (b[2] - a[2]) * fx;
        let bot2 = c[2] + (d[2] - c[2]) * fx;
        let top3 = a[3] + (b[3] - a[3]) * fx;
        let bot3 = c[3] + (d[3] - c[3]) * fx;
        [
            top0 + (bot0 - top0) * fy,
            top1 + (bot1 - top1) * fy,
            top2 + (bot2 - top2) * fy,
            top3 + (bot3 - top3) * fy,
        ]
    }

    /// The level of detail: log2 of texels per pixel at level 0 (minified above 0).
    #[inline]
    fn lambda(&self, lod: &exec::Lod) -> f32 {
        if let Some(e) = lod.exact { return if e.is_nan() { 0.0 } else { e }; }
        let base = match (lod.grad, self.faces.first()) {
            (Some([a, b, c, d]), Some(l)) => {
                let (w, h) = (l.width as f32, l.height as f32);
                let rho2 = ((a * w) * (a * w) + (b * h) * (b * h)).max((c * w) * (c * w) + (d * h) * (d * h));
                // No footprint at all (constant coordinates) magnifies whatever the bias.
                if rho2 == 0.0 { return f32::NEG_INFINITY; }
                if rho2.is_finite() { 0.5 * libm::log2f(rho2) } else { 0.0 }
            }
            _ => 0.0,
        };
        let res = base + lod.bias;
        if res.is_nan() { 0.0 } else { res }
    }

    /// The filter within a level at `lambda`, and how levels are chosen: None (level 0
    /// only), Some(false) the nearest level, Some(true) between the two nearest.
    #[inline(always)]
    fn filters(&self, lambda: f32) -> (u32, Option<bool>) {
        if lambda <= 0.0 || lambda.is_nan() { return (self.mag_filter, None); }
        match self.min_filter {
            NEAREST => (NEAREST, None),
            NEAREST_MIPMAP_NEAREST => (NEAREST, Some(false)),
            LINEAR_MIPMAP_NEAREST => (LINEAR, Some(false)),
            NEAREST_MIPMAP_LINEAR => (NEAREST, Some(true)),
            LINEAR_MIPMAP_LINEAR => (LINEAR, Some(true)),
            _ => (LINEAR, None),
        }
    }

    /// Face `face` filtered at `lambda` through its mip levels.
    #[inline]
    fn sample_face(&self, face: usize, s: f32, t: f32, lambda: f32, clamp: bool) -> [f32; 4] {
        let l0 = &self.faces[face];
        let (filter, mip) = self.filters(lambda);
        let Some(trilinear) = mip else {
            return self.sample_level(l0, s, t, filter, clamp);
        };
        let levels: &[Level] = self.mips.get(face).map_or(&[], |m| m);
        let max = levels.iter().take_while(|l| level_storage_ok(l) && l.class == l0.class).count();
        if max == 0 {
            return self.sample_level(l0, s, t, filter, clamp);
        }
        let level = |i: usize| if i == 0 { l0 } else { &levels[i - 1] };
        if !trilinear {
            let idx = (libm::floorf(lambda + 0.5).max(0.0) as usize).min(max);
            return self.sample_level(level(idx), s, t, filter, clamp);
        }
        let lo = libm::floorf(lambda);
        let i = lo.max(0.0) as usize;
        if i >= max { return self.sample_level(level(max), s, t, filter, clamp); }
        let f = (lambda - lo).clamp(0.0, 1.0);
        let (a, b) = (self.sample_level(level(i), s, t, filter, clamp), self.sample_level(level(i + 1), s, t, filter, clamp));
        [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
            a[3] + (b[3] - a[3]) * f,
        ]
    }

    pub fn sample(&self, c: [f32; 4], depth_ref: Option<f32>, lod: &exec::Lod) -> [f32; 4] {
        if !self.complete() { return [0.0, 0.0, 0.0, 1.0]; }
        let px = if self.target == TEXTURE_2D {
            let lambda = self.lambda(lod);
            self.sample_face(0, c[0], c[1], lambda, false)
        } else if self.target == TEXTURE_CUBE_MAP {
            let (x, y, z) = (c[0], c[1], c[2]);
            let (ax, ay, az) = (libm::fabsf(x), libm::fabsf(y), libm::fabsf(z));
            let (face, sc, tc, ma) = if ax >= ay && ax >= az {
                if x > 0.0 { (0, -z, -y, ax) } else { (1, z, -y, ax) }
            } else if ay >= az {
                if y > 0.0 { (2, x, z, ay) } else { (3, x, -z, ay) }
            } else if z > 0.0 { (4, x, -y, az) } else { (5, -x, -y, az) };
            let ma = if ma == 0.0 || !ma.is_finite() { 1.0 } else { ma };
            // Cube lookups take no screen derivatives: a level only when asked for.
            let cube_lod = lod.exact.unwrap_or(lod.bias);
            self.sample_face(face, (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5, if cube_lod.is_nan() { 0.0 } else { cube_lod }, true)
        } else if self.target == TEXTURE_2D_ARRAY {
            let lambda = self.lambda(lod);
            let r = if c[2].is_finite() { c[2] } else { 0.0 };
            let layer = (libm::floorf(r + 0.5).max(0.0) as usize).min(self.faces.len() - 1);
            self.sample_level(&self.faces[layer], c[0], c[1], self.filters(lambda).0, false)
        } else if self.target == TEXTURE_3D {
            let lambda = self.lambda(lod);
            // Between the two nearest slices.
            let n = self.faces.len();
            let coord_z = if c[2].is_finite() { c[2] } else { 0.0 };
            let r = coord_z * n as f32 - 0.5;
            let z0 = libm::floorf(r);
            let f = if self.mag_filter == NEAREST { 0.0 } else { r - z0 };
            let wrap = |z: i32| Self::wrap(self.wrap_s, z, n as i32) as usize;
            let z0 = if self.mag_filter == NEAREST { libm::floorf(coord_z * n as f32) as i32 } else { z0 as i32 };
            let filter = self.filters(lambda).0;
            let a = self.sample_level(&self.faces[wrap(z0)], c[0], c[1], filter, false);
            if f == 0.0 { a } else {
                let b = self.sample_level(&self.faces[wrap(z0.wrapping_add(1))], c[0], c[1], filter, false);
                [
                    a[0] + (b[0] - a[0]) * f,
                    a[1] + (b[1] - a[1]) * f,
                    a[2] + (b[2] - a[2]) * f,
                    a[3] + (b[3] - a[3]) * f,
                ]
            }
        } else {
            let lambda = self.lambda(lod);
            self.sample_face(0, c[0], c[1], lambda, false)
        };
        match depth_ref {
            Some(r) => { let v = if r <= px[0] { 1.0 } else { 0.0 }; [v, v, v, 1.0] }
            None => px,
        }
    }
}

/// A shader object: its stage, source and last compile result.
pub struct ShaderObj {
    pub stage: Stage,
    pub source: String,
    pub compiled: Option<Shader>,
}

impl ShaderObj {
    fn checked_for_link<'a>(&'a self, temporary: &'a mut Option<Shader>) -> &'a Shader {
        match &self.compiled {
            Some(shader) if shader.source == self.source => shader,
            _ => temporary.insert(Shader::compile(self.stage, &self.source)),
        }
    }
}

#[derive(Default)]
pub struct ProgramObj {
    pub shaders: Vec<u32>,
    pub bindings: BTreeMap<String, u32>,
    pub linked: Option<Program>,
    pub log: String,
    /// Uniform locations handed out: uniform index and element.
    pub locations: Vec<(usize, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct ProgKey {
    id: u32,
    gen: u64,
    ptr: usize,
    vs_inputs: usize,
    fs_inputs: usize,
    vs_outputs: usize,
    fs_outputs: usize,
    vs_uniforms: usize,
    fs_uniforms: usize,
    links: usize,
    varying_lanes: u32,
    position: u32,
}

impl ProgKey {
    #[inline]
    fn of(id: u32, gen: u64, prog: &Program) -> Self {
        Self {
            id,
            gen,
            ptr: prog as *const Program as usize,
            vs_inputs: prog.vs.inputs.len(),
            fs_inputs: prog.fs.inputs.len(),
            vs_outputs: prog.vs.outputs.len(),
            fs_outputs: prog.fs.outputs.len(),
            vs_uniforms: prog.vs_uniforms.len(),
            fs_uniforms: prog.fs_uniforms.len(),
            links: prog.links.len(),
            varying_lanes: prog.varying_lanes,
            position: prog.position,
        }
    }
}

#[derive(Default)]
struct UniformCacheEntry {
    prog_id: u32,
    prog_gen: u64,
    prog_ptr: usize,
    name: String,
    loc: u32,
    target: (usize, u32),
    valid: bool,
}

const UNIFORM_CACHE_SLOTS: usize = 32;
const MAX_RETAINED_VERTS: usize = 4096;
const MAX_RETAINED_CACHE: usize = 65536;

/// Persistent scratch memory reused across draws and instances to eliminate per-draw heap churn.
#[derive(Default)]
struct DrawScratch {
    indices: Vec<u32>,
    local: Vec<u32>,
    seq_ramp: Vec<u32>,
    verts: Vec<Vert>,
    cache_gen: Vec<u32>,
    cache_val: Vec<u32>,
    gen: u32,
    sparse_keys: Vec<u32>,
    sparse_gen: Vec<u32>,
    sparse_vals: Vec<u32>,
    prog_key: ProgKey,
    fs_plan: Option<FsInputPlan>,
    vs_machine: Option<exec::Machine>,
    fs_machine: Option<exec::Machine>,
    wide_machine: Option<exec::WideMachine>,
    #[cfg(feature = "native-shaders")]
    wide_native_prev: (u64, u64),
}

impl DrawScratch {
    #[inline]
    fn next_gen(&mut self) -> u32 {
        let g = self.gen.wrapping_add(1);
        if g == 0 {
            self.cache_gen.fill(0);
            self.sparse_gen.fill(0);
            self.gen = 1;
        } else {
            self.gen = g;
        }
        self.gen
    }

    #[inline]
    fn invalidate_machines(&mut self) {
        self.prog_key = ProgKey::default();
        self.fs_plan = None;
        self.vs_machine = None;
        self.fs_machine = None;
        self.wide_machine = None;
        #[cfg(feature = "native-shaders")]
        { self.wide_native_prev = (0, 0); }
    }

    #[inline]
    fn trim_if_huge(&mut self) {
        if self.verts.len() > MAX_RETAINED_VERTS {
            self.verts.truncate(MAX_RETAINED_VERTS);
            self.verts.shrink_to(MAX_RETAINED_VERTS);
        }
        if self.cache_gen.len() > MAX_RETAINED_CACHE {
            self.cache_gen.clear();
            self.cache_gen.shrink_to_fit();
            self.cache_val.clear();
            self.cache_val.shrink_to_fit();
        }
        if self.sparse_keys.len() > MAX_RETAINED_CACHE {
            self.sparse_keys.clear();
            self.sparse_keys.shrink_to_fit();
            self.sparse_gen.clear();
            self.sparse_gen.shrink_to_fit();
            self.sparse_vals.clear();
            self.sparse_vals.shrink_to_fit();
        }
    }
}

/// A WebGL drawing buffer and its state.
pub struct Context {
    #[cfg(feature = "native-shaders")]
    native_counts: [core::sync::atomic::AtomicU64; 2],
    pub width: u32,
    pub height: u32,
    pub color: Vec<u32>,
    pub depth: Vec<f32>,
    pub buffers: BTreeMap<u32, Vec<u8>>,
    pub textures: BTreeMap<u32, Texture>,
    pub shaders: BTreeMap<u32, ShaderObj>,
    pub programs: BTreeMap<u32, ProgramObj>,
    pub vaos: BTreeMap<u32, Vao>,
    pub default_vao: Vao,
    pub vao: u32,
    pub current: u32,
    pub array_buffer: u32,
    pub generic: [[f32; 4]; MAX_ATTRIBS],
    /// Each unit's bindings: 2D, cube map, 3D, 2D array.
    pub units: [[u32; 4]; MAX_UNITS],
    pub active_unit: usize,
    pub fixed: Fixed,
    pub scissor_box: [i32; 4],
    pub scissor_test: bool,
    pub polygon_offset: [f32; 2],
    pub polygon_offset_fill: bool,
    pub clear_color: [f32; 4],
    pub clear_depth: f32,
    pub unpack_alignment: u32,
    pub flip_y: bool,
    pub premultiply: bool,
    pub error: u32,
    /// Bumped by every draw or clear, so the page knows to show the new frame.
    pub frame: u64,
    pub framebuffers: BTreeMap<u32, Framebuffer>,
    /// Renderbuffers: their size (storage is allocated in the framebuffer using one).
    pub renderbuffers: BTreeMap<u32, (u32, u32)>,
    pub renderbuffer: u32,
    /// The bound framebuffer; 0 is the canvas.
    pub fb: u32,
    /// The canvas's own size, colour and depth while a framebuffer is drawn into.
    canvas: Option<(u32, u32, Vec<u32>, Vec<f32>)>,
    /// Monotonic generation bumped when any program is created, linked, replaced, or deleted.
    prog_gen: u64,
    /// Reusable per-draw buffers and shader execution machines.
    scratch: DrawScratch,
    /// Direct-mapped cache for repeated `uniform_location` queries.
    uniform_cache: Vec<UniformCacheEntry>,
}

/// A framebuffer object: draws land in its colour texture (level 0 of a 2D texture or
/// cube face) and its own depth buffer.
#[derive(Default, Clone)]
pub struct Framebuffer {
    /// Texture and face (0 for 2D, 0..6 for cube faces).
    pub color: Option<(u32, usize)>,
    /// WebGPU attachment texel (0, 0) addresses the top row.
    pub top_left: bool,
    pub mip: usize,
    /// A colour renderbuffer, used when there is no colour texture.
    pub color_rb: Option<u32>,
    pub depth: Vec<f32>,
    /// Pixels of a colour renderbuffer.
    pub rb_pixels: Vec<u32>,
}

fn flip_color_rows(pixels: &mut [u32], width: usize) {
    if width == 0 { return; }
    let height = pixels.len() / width;
    for y in 0..height / 2 {
        let (head, tail) = pixels.split_at_mut((height - 1 - y) * width);
        head[y * width..(y + 1) * width].swap_with_slice(&mut tail[..width]);
    }
}

impl Context {
    pub fn new(width: u32, height: u32) -> Self {
        let (w, h) = (width.clamp(1, MAX_SIZE), height.clamp(1, MAX_SIZE));
        Context {
            #[cfg(feature = "native-shaders")]
            native_counts: Default::default(),
            width: w, height: h, color: vec![0; (w * h) as usize], depth: vec![1.0; (w * h) as usize],
            buffers: BTreeMap::new(), textures: BTreeMap::new(), shaders: BTreeMap::new(), programs: BTreeMap::new(),
            vaos: BTreeMap::new(), default_vao: Vao::default(), vao: 0, current: 0, array_buffer: 0,
            generic: [[0.0, 0.0, 0.0, 1.0]; MAX_ATTRIBS], units: [[0; 4]; MAX_UNITS], active_unit: 0,
            fixed: Fixed {
                viewport: [0, 0, w as i32, h as i32], scissor: None, depth_test: false, depth_func: rg::LESS, depth_mask: true,
                depth_range: [0.0, 1.0], blend: false, blend_src: [rg::ONE; 2], blend_dst: [rg::ZERO; 2], blend_eq: [rg::FUNC_ADD; 2],
                blend_color: [0.0; 4], color_mask: [true; 4], cull: false, cull_face: rg::BACK, front_ccw: true, polygon_offset: None, zero_one: false, flat: [0; 4],
            },
            scissor_box: [0, 0, w as i32, h as i32], scissor_test: false, polygon_offset: [0.0; 2], polygon_offset_fill: false,
            clear_color: [0.0; 4], clear_depth: 1.0, unpack_alignment: 4, flip_y: false, premultiply: false, error: NO_ERROR, frame: 0,
            framebuffers: BTreeMap::new(), renderbuffers: BTreeMap::new(), renderbuffer: 0, fb: 0, canvas: None,
            prog_gen: 1,
            scratch: DrawScratch::default(),
            uniform_cache: Vec::new(),
        }
    }

    /// Counts accumulated over completed draws (including every raster band) since the last read.
    #[cfg(feature = "native-shaders")]
    pub fn take_native_counts(&mut self) -> (u64, u64) {
        let [blocks, steps] = &mut self.native_counts;
        (core::mem::take(blocks.get_mut()), core::mem::take(steps.get_mut()))
    }

    #[cfg(feature = "native-shaders")]
    fn record_native(&self, wide: Option<&exec::WideMachine>) {
        if let Some((blocks, steps)) = wide.map(exec::WideMachine::native_counts).filter(|v| v.0 != 0) {
            use core::sync::atomic::Ordering;
            self.native_counts[0].fetch_add(blocks, Ordering::Relaxed);
            self.native_counts[1].fetch_add(steps, Ordering::Relaxed);
        }
    }

    fn err(&mut self, e: u32) { if self.error == NO_ERROR { self.error = e; } }

    pub fn get_error(&mut self) -> u32 { core::mem::replace(&mut self.error, NO_ERROR) }

    /// Resizes (and clears) the drawing buffer, as setting canvas.width/height does.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (w, h) = (width.clamp(1, MAX_SIZE), height.clamp(1, MAX_SIZE));
        let n = (w as usize) * (h as usize);
        if let Some(c) = self.canvas.as_mut() {
            c.0 = w;
            c.1 = h;
            if c.2.len() == n { c.2.fill(0); } else { c.2.clear(); c.2.resize(n, 0); }
            if c.3.len() == n { c.3.fill(1.0); } else { c.3.clear(); c.3.resize(n, 1.0); }
            self.frame += 1;
            return;
        }
        self.width = w;
        self.height = h;
        if self.color.len() == n { self.color.fill(0); } else { self.color.clear(); self.color.resize(n, 0); }
        if self.depth.len() == n { self.depth.fill(1.0); } else { self.depth.clear(); self.depth.resize(n, 1.0); }
        self.frame += 1;
    }

    fn vao_mut(&mut self) -> &mut Vao {
        if self.vao == 0 { &mut self.default_vao } else { self.vaos.entry(self.vao).or_default() }
    }
    fn vao_ref(&self) -> &Vao { if self.vao == 0 { &self.default_vao } else { self.vaos.get(&self.vao).unwrap_or(&self.default_vao) } }

    // ---- State ----
    pub fn enable(&mut self, cap: u32, on: bool) {
        match cap {
            CULL_FACE => self.fixed.cull = on,
            BLEND => self.fixed.blend = on,
            DEPTH_TEST => self.fixed.depth_test = on,
            SCISSOR_TEST => self.scissor_test = on,
            POLYGON_OFFSET_FILL => self.polygon_offset_fill = on,
            _ => {}
        }
    }
    pub fn is_enabled(&self, cap: u32) -> bool {
        match cap {
            CULL_FACE => self.fixed.cull,
            BLEND => self.fixed.blend,
            DEPTH_TEST => self.fixed.depth_test,
            SCISSOR_TEST => self.scissor_test,
            POLYGON_OFFSET_FILL => self.polygon_offset_fill,
            _ => false,
        }
    }
    pub fn viewport(&mut self, x: i32, y: i32, w: i32, h: i32) { self.fixed.viewport = [x, y, w.max(0), h.max(0)]; }
    pub fn scissor(&mut self, x: i32, y: i32, w: i32, h: i32) { self.scissor_box = [x, y, w.max(0), h.max(0)]; }
    pub fn depth_func(&mut self, f: u32) { self.fixed.depth_func = f; }
    pub fn depth_mask(&mut self, m: bool) { self.fixed.depth_mask = m; }
    pub fn depth_range(&mut self, n: f32, f: f32) { self.fixed.depth_range = [n.clamp(0.0, 1.0), f.clamp(0.0, 1.0)]; }
    pub fn color_mask(&mut self, r: bool, g: bool, b: bool, a: bool) { self.fixed.color_mask = [r, g, b, a]; }
    pub fn cull_face(&mut self, m: u32) { self.fixed.cull_face = m; }
    pub fn front_face(&mut self, m: u32) { self.fixed.front_ccw = m != CW; }
    pub fn blend_func(&mut self, src_rgb: u32, dst_rgb: u32, src_a: u32, dst_a: u32) {
        self.fixed.blend_src = [src_rgb, src_a];
        self.fixed.blend_dst = [dst_rgb, dst_a];
    }
    pub fn blend_equation(&mut self, rgb: u32, a: u32) { self.fixed.blend_eq = [rgb, a]; }
    pub fn blend_color(&mut self, c: [f32; 4]) { self.fixed.blend_color = c; }
    pub fn polygon_offset(&mut self, factor: f32, units: f32) { self.polygon_offset = [factor, units]; }
    pub fn clear_color(&mut self, c: [f32; 4]) { self.clear_color = c; }
    pub fn clear_depth(&mut self, d: f32) { self.clear_depth = d.clamp(0.0, 1.0); }
    pub fn pixel_store(&mut self, pname: u32, v: i32) {
        match pname {
            UNPACK_ALIGNMENT => self.unpack_alignment = (v as u32).clamp(1, 8),
            UNPACK_FLIP_Y_WEBGL => self.flip_y = v != 0,
            UNPACK_PREMULTIPLY_ALPHA_WEBGL => self.premultiply = v != 0,
            _ => {}
        }
    }

    pub fn clear(&mut self, mask: u32) {
        let (x0, y0, x1, y1) = self.clip_rect();
        let (w, h) = (self.width as usize, self.height as usize);
        let full = x0 == 0 && y0 == 0 && x1 as usize == w && y1 as usize == h;
        if mask & COLOR_BUFFER_BIT != 0 && x0 < x1 && y0 < y1 && w > 0 {
            let c = raster::pack(self.clear_color);
            let cm = self.fixed.color_mask;
            let m = (if cm[0] { 0x0000_00FF } else { 0 })
                | (if cm[1] { 0x0000_FF00 } else { 0 })
                | (if cm[2] { 0x00FF_0000 } else { 0 })
                | (if cm[3] { 0xFF00_0000 } else { 0 });
            if m == 0xFFFF_FFFF {
                if full && self.color.len() >= w * h {
                    self.color[..w * h].fill(c);
                } else {
                    let (ux0, ux1) = (x0 as usize, x1 as usize);
                    for y in y0 as usize..y1 as usize {
                        let start = y * w + ux0;
                        let end = y * w + ux1;
                        if end <= self.color.len() {
                            self.color[start..end].fill(c);
                        }
                    }
                }
            } else if m != 0 {
                let cm_c = c & m;
                let inv_m = !m;
                if full && self.color.len() >= w * h {
                    for p in &mut self.color[..w * h] {
                        *p = cm_c | (*p & inv_m);
                    }
                } else {
                    let (ux0, ux1) = (x0 as usize, x1 as usize);
                    for y in y0 as usize..y1 as usize {
                        let start = y * w + ux0;
                        let end = y * w + ux1;
                        if end <= self.color.len() {
                            for p in &mut self.color[start..end] {
                                *p = cm_c | (*p & inv_m);
                            }
                        }
                    }
                }
            }
        }
        if mask & DEPTH_BUFFER_BIT != 0 && self.fixed.depth_mask && x0 < x1 && y0 < y1 && w > 0 {
            let d = self.clear_depth;
            if full && self.depth.len() >= w * h {
                self.depth[..w * h].fill(d);
            } else {
                let (ux0, ux1) = (x0 as usize, x1 as usize);
                for y in y0 as usize..y1 as usize {
                    let start = y * w + ux0;
                    let end = y * w + ux1;
                    if end <= self.depth.len() {
                        self.depth[start..end].fill(d);
                    }
                }
            }
        }
        self.frame += 1;
    }

    fn clip_rect(&self) -> (i32, i32, i32, i32) {
        let (mut x0, mut y0, mut x1, mut y1) = (0, 0, self.width as i32, self.height as i32);
        if self.scissor_test {
            let s = self.scissor_box;
            x0 = x0.max(s[0]);
            y0 = y0.max(s[1]);
            x1 = x1.min(s[0].saturating_add(s[2]));
            y1 = y1.min(s[1].saturating_add(s[3]));
        }
        (x0, y0, x1.max(x0), y1.max(y0))
    }

    // ---- Buffers ----
    pub fn bind_buffer(&mut self, target: u32, id: u32) {
        match target {
            ARRAY_BUFFER => self.array_buffer = id,
            ELEMENT_ARRAY_BUFFER => self.vao_mut().element = id,
            _ => self.err(INVALID_ENUM),
        }
        if id != 0 { self.buffers.entry(id).or_default(); }
    }
    fn bound(&self, target: u32) -> u32 { if target == ELEMENT_ARRAY_BUFFER { self.vao_ref().element } else { self.array_buffer } }
    pub fn buffer_data(&mut self, target: u32, data: &[u8]) {
        let id = self.bound(target);
        if id == 0 { return self.err(INVALID_OPERATION); }
        let b = self.buffers.entry(id).or_default();
        b.clear();
        b.extend_from_slice(data);
    }
    pub fn buffer_sub_data(&mut self, target: u32, offset: usize, data: &[u8]) {
        let id = self.bound(target);
        match self.buffers.get_mut(&id) {
            Some(b) if offset.checked_add(data.len()).is_some_and(|end| end <= b.len()) => {
                b[offset..offset + data.len()].copy_from_slice(data);
            }
            _ => self.err(INVALID_VALUE),
        }
    }
    pub fn delete_buffer(&mut self, id: u32) { self.buffers.remove(&id); }

    // ---- Vertex arrays ----
    pub fn bind_vertex_array(&mut self, id: u32) { self.vao = id; if id != 0 { self.vaos.entry(id).or_default(); } }
    pub fn delete_vertex_array(&mut self, id: u32) { self.vaos.remove(&id); if self.vao == id { self.vao = 0; } }
    pub fn enable_attrib(&mut self, i: u32, on: bool) {
        if (i as usize) < MAX_ATTRIBS { self.vao_mut().attribs[i as usize].enabled = on; } else { self.err(INVALID_VALUE); }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attrib_pointer(&mut self, i: u32, size: u32, ty: u32, normalized: bool, stride: u32, offset: u32) {
        if i as usize >= MAX_ATTRIBS { return self.err(INVALID_VALUE); }
        let buffer = self.array_buffer;
        let a = &mut self.vao_mut().attribs[i as usize];
        *a = Attrib { enabled: a.enabled, buffer, size: size.clamp(1, 4), ty, normalized, stride, offset, divisor: a.divisor, integer: false };
    }
    /// An integer attribute: components keep their integer values.
    pub fn attrib_ipointer(&mut self, i: u32, size: u32, ty: u32, stride: u32, offset: u32) {
        self.attrib_pointer(i, size, ty, false, stride, offset);
        if (i as usize) < MAX_ATTRIBS { self.vao_mut().attribs[i as usize].integer = true; }
    }
    pub fn attrib_divisor(&mut self, i: u32, d: u32) { if (i as usize) < MAX_ATTRIBS { self.vao_mut().attribs[i as usize].divisor = d; } }
    pub fn vertex_attrib(&mut self, i: u32, v: [f32; 4]) { if (i as usize) < MAX_ATTRIBS { self.generic[i as usize] = v; } }

    // ---- Textures ----
    pub fn active_texture(&mut self, unit: u32) {
        let u = unit.wrapping_sub(TEXTURE0) as usize;
        if u < MAX_UNITS { self.active_unit = u; } else { self.err(INVALID_ENUM); }
    }
    pub fn bind_texture(&mut self, target: u32, id: u32) {
        let Some(slot) = unit_slot(target) else { return self.err(INVALID_ENUM) };
        if id != 0 {
            let t = self.textures.entry(id).or_insert_with(|| Texture::new(target));
            if t.target != target { return self.err(INVALID_OPERATION); }
        }
        self.units[self.active_unit][slot] = id;
    }
    pub fn delete_texture(&mut self, id: u32) {
        self.textures.remove(&id);
        for u in self.units.iter_mut() { for s in u.iter_mut() { if *s == id { *s = 0; } } }
    }
    fn bound_texture(&mut self, target: u32) -> Option<(&mut Texture, usize)> {
        let (slot, face) = match unit_slot(target) { Some(s) => (s, 0), None => {
            let f = target.wrapping_sub(TEXTURE_CUBE_MAP_POSITIVE_X);
            if f < 6 { (1, f as usize) } else { return None }
        } };
        let id = self.units[self.active_unit][slot];
        self.textures.get_mut(&id).map(|t| (t, face))
    }
    pub fn tex_parameter(&mut self, target: u32, pname: u32, v: u32) {
        let Some((t, _)) = self.bound_texture(target) else { return self.err(INVALID_OPERATION) };
        match pname {
            TEXTURE_MIN_FILTER => t.min_filter = v,
            TEXTURE_MAG_FILTER => t.mag_filter = v,
            TEXTURE_WRAP_S => t.wrap_s = v,
            TEXTURE_WRAP_T => t.wrap_t = v,
            _ => {}
        }
    }

    /// Converts client pixels in `format`/`ty` to RGBA8 rows, honouring the unpack state.
    pub fn convert(&self, width: u32, height: u32, format: u32, ty: u32, data: &[u8]) -> Option<Vec<u32>> {
        let comps = match format { RGBA | RGBA_INTEGER => 4, RGB | RGB_INTEGER => 3, LUMINANCE_ALPHA | RG | RG_INTEGER => 2, _ => 1 };
        let size = match ty { FLOAT | INT | UNSIGNED_INT => 4, HALF_FLOAT | HALF_FLOAT_OES | SHORT | UNSIGNED_SHORT => 2, _ => 1 };
        let bpp = match ty { UNSIGNED_SHORT_5_6_5 | UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 => 2, _ => size * comps };
        let (wu, hu) = (width as usize, height as usize);
        let total_px = wu.checked_mul(hu)?;
        let row = wu.checked_mul(bpp)?;
        let align = (self.unpack_alignment as usize).max(1);
        let stride = row.checked_add(align - 1)? / align * align;
        if hu > 0 {
            let needed = stride.checked_mul(hu - 1)?.checked_add(row)?;
            if data.len() < needed { return None; }
        }
        if total_px == 0 { return Some(Vec::new()); }
        // Fast path: RGBA8 / RGB8 without premultiplication (bit-exact to raster::pack).
        if ty == UNSIGNED_BYTE && !self.premultiply {
            if format == RGBA || format == RGBA_INTEGER {
                let mut out = Vec::with_capacity(total_px);
                for y in 0..hu {
                    let src_y = if self.flip_y { hu - 1 - y } else { y };
                    let r = &data[src_y * stride..src_y * stride + row];
                    for px in r.chunks_exact(4) {
                        out.push(u32::from_le_bytes([px[0], px[1], px[2], px[3]]));
                    }
                }
                return Some(out);
            }
            if format == RGB || format == RGB_INTEGER {
                let mut out = Vec::with_capacity(total_px);
                for y in 0..hu {
                    let src_y = if self.flip_y { hu - 1 - y } else { y };
                    let r = &data[src_y * stride..src_y * stride + row];
                    for px in r.chunks_exact(3) {
                        out.push(px[0] as u32 | (px[1] as u32) << 8 | (px[2] as u32) << 16 | 0xFF00_0000);
                    }
                }
                return Some(out);
            }
        }
        let mut out = vec![0u32; total_px];
        for y in 0..hu {
            let src_y = if self.flip_y { hu - 1 - y } else { y };
            let r = &data[src_y * stride..src_y * stride + row];
            let dst_row = &mut out[y * wu..(y + 1) * wu];
            for x in 0..wu {
                let mut c: [f32; 4];
                let comp = |i: usize| -> f32 {
                    match ty {
                        FLOAT => f32::from_le_bytes([r[x * bpp + i * 4], r[x * bpp + i * 4 + 1], r[x * bpp + i * 4 + 2], r[x * bpp + i * 4 + 3]]),
                        HALF_FLOAT | HALF_FLOAT_OES => half(u16::from_le_bytes([r[x * bpp + i * 2], r[x * bpp + i * 2 + 1]])),
                        _ => INV255[r[x * bpp + i * size] as usize],
                    }
                };
                match ty {
                    UNSIGNED_SHORT_5_6_5 | UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 => {
                        let v = u16::from_le_bytes([r[x * 2], r[x * 2 + 1]]) as u32;
                        c = match ty {
                            UNSIGNED_SHORT_5_6_5 => [(v >> 11) as f32 / 31.0, ((v >> 5) & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0],
                            UNSIGNED_SHORT_4_4_4_4 => [(v >> 12) as f32 / 15.0, ((v >> 8) & 15) as f32 / 15.0, ((v >> 4) & 15) as f32 / 15.0, (v & 15) as f32 / 15.0],
                            _ => [(v >> 11) as f32 / 31.0, ((v >> 6) & 31) as f32 / 31.0, ((v >> 1) & 31) as f32 / 31.0, (v & 1) as f32],
                        };
                    }
                    _ => match format {
                        RGBA | RGBA_INTEGER => c = [comp(0), comp(1), comp(2), comp(3)],
                        RGB | RGB_INTEGER => c = [comp(0), comp(1), comp(2), 1.0],
                        LUMINANCE => { let l = comp(0); c = [l, l, l, 1.0]; }
                        LUMINANCE_ALPHA => { let l = comp(0); c = [l, l, l, comp(1)]; }
                        ALPHA => c = [0.0, 0.0, 0.0, comp(0)],
                        RG | RG_INTEGER => c = [comp(0), comp(1), 0.0, 1.0],
                        _ => c = [comp(0), 0.0, 0.0, 1.0],
                    },
                }
                if self.premultiply { for i in 0..3 { c[i] *= c[3]; } }
                dst_row[x] = raster::pack(c);
            }
        }
        Some(out)
    }

    /// texImage2D with client data (`None` allocates zeroed storage), at any mip level.
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image(&mut self, target: u32, level: i32, width: u32, height: u32, format: u32, ty: u32, data: Option<&[u8]>) {
        if !(0..MAX_LEVELS as i32).contains(&level) { return self.err(INVALID_VALUE); }
        if width > MAX_SIZE || height > MAX_SIZE { return self.err(INVALID_VALUE); }
        let class = Class::of(format, ty);
        if class != Class::Norm {
            let raw = match data {
                Some(d) => match self.convert_raw(width, height, format, ty, class, d) { Some(r) => r, None => return self.err(INVALID_OPERATION) },
                None => vec![0; 4 * (width * height) as usize],
            };
            return self.store_level(target, level as usize, Level { width, height, px: Vec::new(), class, raw });
        }
        let px = match data {
            Some(d) => match self.convert(width, height, format, ty, d) { Some(p) => p, None => return self.err(INVALID_OPERATION) },
            None => vec![0; (width * height) as usize],
        };
        self.store_level(target, level as usize, Level { width, height, px, ..Level::default() });
    }

    /// Puts `l` at mip `level` of the bound texture's face. A new level 0 drops the
    /// levels made from the old one.
    fn store_level(&mut self, target: u32, level: usize, l: Level) {
        let Some((t, face)) = self.bound_texture(target) else { return self.err(INVALID_OPERATION) };
        if face >= t.faces.len() { return self.err(INVALID_ENUM); }
        if level == 0 {
            t.faces[face] = l;
            if let Some(m) = t.mips.get_mut(face) { m.clear(); }
            return;
        }
        if t.mips.len() < t.faces.len() { t.mips.resize(t.faces.len(), Vec::new()); }
        let m = &mut t.mips[face];
        if m.len() < level { m.resize(level, Level::default()); }
        m[level - 1] = l;
    }

    /// generateMipmap: every level down to 1x1, each texel the mean of four above it.
    pub fn generate_mipmap(&mut self, target: u32) {
        let Some((t, _)) = self.bound_texture(target) else { return self.err(INVALID_OPERATION) };
        if t.layered() || !t.complete() { return self.err(INVALID_OPERATION); }
        t.mips = t.faces.iter().map(|base| {
            let mut chain: Vec<Level> = Vec::new();
            if !matches!(base.class, Class::Norm | Class::Float) { return chain; }
            while chain.len() + 1 < MAX_LEVELS {
                let src = chain.last().unwrap_or(base);
                if src.width <= 1 && src.height <= 1 { break; }
                chain.push(src.halved());
            }
            chain
        }).collect();
    }

    /// Client texels of a float or integer texture, four lanes each (missing ones 0, alpha 1).
    #[allow(clippy::too_many_arguments)]
    fn convert_raw(&self, width: u32, height: u32, format: u32, ty: u32, class: Class, data: &[u8]) -> Option<Vec<u32>> {
        let comps = match format { RGBA | RGBA_INTEGER => 4, RGB | RGB_INTEGER => 3, RG | RG_INTEGER | LUMINANCE_ALPHA => 2, _ => 1 };
        let size = match ty { FLOAT | INT | UNSIGNED_INT => 4, HALF_FLOAT | HALF_FLOAT_OES | SHORT | UNSIGNED_SHORT => 2, _ => 1 };
        let bpp = comps * size;
        let (wu, hu) = (width as usize, height as usize);
        let total_px = wu.checked_mul(hu)?;
        let total_lanes = total_px.checked_mul(4)?;
        let row = wu.checked_mul(bpp)?;
        let align = (self.unpack_alignment as usize).max(1);
        let stride = row.checked_add(align - 1)? / align * align;
        if hu > 0 {
            let needed = stride.checked_mul(hu - 1)?.checked_add(row)?;
            if data.len() < needed { return None; }
        }
        if total_lanes == 0 { return Some(Vec::new()); }
        // Fast path: 4-component 32-bit raw upload (RGBA32F / RGBA32UI / RGBA32I).
        if comps == 4 && size == 4 {
            let mut out = Vec::with_capacity(total_lanes);
            for y in 0..hu {
                let src_y = if self.flip_y { hu - 1 - y } else { y };
                let r = &data[src_y * stride..src_y * stride + row];
                for chunk in r.chunks_exact(4) {
                    out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            return Some(out);
        }
        let one = if class == Class::Float { 1.0f32.to_bits() } else { 1 };
        let mut out = vec![0u32; total_lanes];
        for y in 0..hu {
            let src_y = if self.flip_y { hu - 1 - y } else { y };
            let r = &data[src_y * stride..src_y * stride + row];
            for x in 0..wu {
                let o = 4 * (y * wu + x);
                out[o + 3] = one;
                for k in 0..comps {
                    let b = &r[x * bpp + k * size..];
                    out[o + k] = match ty {
                        FLOAT | INT | UNSIGNED_INT => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        HALF_FLOAT | HALF_FLOAT_OES => half(u16::from_le_bytes([b[0], b[1]])).to_bits(),
                        SHORT => i16::from_le_bytes([b[0], b[1]]) as i32 as u32,
                        UNSIGNED_SHORT => u16::from_le_bytes([b[0], b[1]]) as u32,
                        BYTE => b[0] as i8 as i32 as u32,
                        _ => b[0] as u32,
                    };
                }
                if format == LUMINANCE_ALPHA { out[o + 3] = out[o + 1]; out[o + 1] = out[o]; out[o + 2] = out[o]; }
                if format == LUMINANCE { out[o + 1] = out[o]; out[o + 2] = out[o]; }
            }
        }
        Some(out)
    }

    /// texImage2D from RGBA8 pixels already decoded (pictures, other canvases), top row
    /// first as images are; flip-y and premultiply apply.
    pub fn tex_image_rgba(&mut self, target: u32, width: u32, height: u32, px: Vec<u32>) {
        self.store_level(target, 0, Level { width, height, px, ..Level::default() });
    }

    /// Uploads a decoded picture (0xAARRGGBB, top row first, not premultiplied).
    pub fn tex_image_argb(&mut self, target: u32, width: u32, height: u32, argb: &[u32]) {
        if width > MAX_SIZE || height > MAX_SIZE { return self.err(INVALID_VALUE); }
        let (wu, hu) = (width as usize, height as usize);
        let Some(total) = wu.checked_mul(hu) else { return self.err(INVALID_VALUE) };
        if argb.len() < total { return self.err(INVALID_OPERATION); }
        let mut px = Vec::with_capacity(total);
        if !self.premultiply {
            for y in 0..hu {
                let src_y = if self.flip_y { hu - 1 - y } else { y };
                let src = &argb[src_y * wu..(src_y + 1) * wu];
                for &p in src {
                    px.push((p & 0xFF00_FF00) | ((p & 0x00FF_0000) >> 16) | ((p & 0x0000_00FF) << 16));
                }
            }
        } else {
            for y in 0..hu {
                let src_y = if self.flip_y { hu - 1 - y } else { y };
                let src = &argb[src_y * wu..(src_y + 1) * wu];
                for &p in src {
                    let (a, r, g, b) = (p >> 24, (p >> 16) & 0xFF, (p >> 8) & 0xFF, p & 0xFF);
                    px.push((r * a / 255) | (g * a / 255) << 8 | (b * a / 255) << 16 | a << 24);
                }
            }
        }
        self.tex_image_rgba(target, width, height, px);
    }

    /// Uploads a picture whose pixels arrived late into texture `tex`, with the unpack
    /// state of the moment it was asked for; bindings and unpack state are kept.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_picture(&mut self, target: u32, tex: u32, width: u32, height: u32, argb: &[u32], flip_y: bool, premultiply: bool) {
        let Some(total) = (width as usize).checked_mul(height as usize) else { return };
        if !self.textures.contains_key(&tex) || argb.len() < total { return; }
        let slot = if target == TEXTURE_2D { 0 } else { 1 };
        let saved = (self.units[self.active_unit][slot], self.flip_y, self.premultiply);
        self.units[self.active_unit][slot] = tex;
        self.flip_y = flip_y;
        self.premultiply = premultiply;
        self.tex_image_argb(target, width, height, argb);
        self.units[self.active_unit][slot] = saved.0;
        self.flip_y = saved.1;
        self.premultiply = saved.2;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image(&mut self, target: u32, level: i32, x: u32, y: u32, width: u32, height: u32, format: u32, ty: u32, data: &[u8]) {
        if !(0..MAX_LEVELS as i32).contains(&level) { return self.err(INVALID_VALUE); }
        let face = match unit_slot(target) {
            Some(_) => 0,
            None => {
                let f = target.wrapping_sub(TEXTURE_CUBE_MAP_POSITIVE_X);
                if f < 6 { f as usize } else { return self.err(INVALID_OPERATION); }
            }
        };
        self.sub_image(target, face, level as usize, x, y, width, height, format, ty, data);
    }

    /// Writes client texels into level `face` (cube face or layer) of the bound texture.
    #[allow(clippy::too_many_arguments)]
    fn sub_image(&mut self, target: u32, face: usize, level: usize, x: u32, y: u32, width: u32, height: u32, format: u32, ty: u32, data: &[u8]) {
        let Some((class, lw, lh)) = self.bound_texture(target).and_then(|(t, _)| t.level(face, level)).map(|l| (l.class, l.width, l.height)) else {
            return self.err(INVALID_OPERATION);
        };
        if x > lw || width > lw - x || y > lh || height > lh - y { return self.err(INVALID_VALUE); }
        let (raw, px) = if class != Class::Norm {
            match self.convert_raw(width, height, format, ty, class, data) { Some(r) => (r, Vec::new()), None => return self.err(INVALID_OPERATION) }
        } else {
            match self.convert(width, height, format, ty, data) { Some(p) => (Vec::new(), p), None => return self.err(INVALID_OPERATION) }
        };
        let Some((t, _)) = self.bound_texture(target) else { return };
        let Some(l) = t.level_mut(face, level) else { return };
        for row in 0..height {
            if class != Class::Norm {
                let d = (4 * ((y + row) * l.width + x)) as usize;
                let s = (4 * row * width) as usize;
                let len = 4 * width as usize;
                if d + len <= l.raw.len() && s + len <= raw.len() {
                    l.raw[d..d + len].copy_from_slice(&raw[s..s + len]);
                }
            } else {
                let d = ((y + row) * l.width + x) as usize;
                let s = (row * width) as usize;
                let len = width as usize;
                if d + len <= l.px.len() && s + len <= px.len() {
                    l.px[d..d + len].copy_from_slice(&px[s..s + len]);
                }
            }
        }
    }

    /// texImage3D / texStorage3D: `depth` layers (2D arrays) or slices (3D), each a level.
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_3d(&mut self, target: u32, level: i32, width: u32, height: u32, depth: u32, format: u32, ty: u32, data: Option<&[u8]>) {
        if !(0..MAX_LEVELS as i32).contains(&level) { return self.err(INVALID_VALUE); }
        if !matches!(target, TEXTURE_3D | TEXTURE_2D_ARRAY) { return self.err(INVALID_ENUM); }
        if width > MAX_SIZE || height > MAX_SIZE || depth > MAX_SIZE || (width as u64 * height as u64 * depth as u64) > 1 << 26 { return self.err(INVALID_VALUE); }
        let class = Class::of(format, ty);
        let layer = self.image_bytes(width, height, format, ty);
        let mut faces = Vec::with_capacity(depth as usize);
        for z in 0..depth as usize {
            let part = data.map(|d| d.get(z * layer..(z + 1) * layer).unwrap_or(&[]));
            let l = match (class, part) {
                (Class::Norm, Some(p)) => match self.convert(width, height, format, ty, p) { Some(px) => Level { width, height, px, ..Level::default() }, None => return self.err(INVALID_OPERATION) },
                (Class::Norm, None) => Level { width, height, px: vec![0; (width * height) as usize], ..Level::default() },
                (_, Some(p)) => match self.convert_raw(width, height, format, ty, class, p) { Some(raw) => Level { width, height, class, raw, px: Vec::new() }, None => return self.err(INVALID_OPERATION) },
                (_, None) => Level { width, height, class, raw: vec![0; 4 * (width * height) as usize], px: Vec::new() },
            };
            faces.push(l);
        }
        let Some((t, _)) = self.bound_texture(target) else { return self.err(INVALID_OPERATION) };
        if level == 0 {
            t.faces = faces;
            t.mips.clear();
        } else {
            if depth as usize > t.faces.len() { return self.err(INVALID_VALUE); }
            t.mips.resize(t.faces.len(), Vec::new());
            for (layer, image) in faces.into_iter().enumerate() {
                let chain = &mut t.mips[layer];
                if chain.len() < level as usize { chain.resize(level as usize, Level::default()); }
                chain[level as usize - 1] = image;
            }
        }
    }

    /// texSubImage3D: a box of texels, `depth` layers from layer `z`.
    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image_3d(&mut self, target: u32, level: i32, x: u32, y: u32, z: u32, width: u32, height: u32, depth: u32, format: u32, ty: u32, data: &[u8]) {
        if !(0..MAX_LEVELS as i32).contains(&level) { return self.err(INVALID_VALUE); }
        if !matches!(target, TEXTURE_3D | TEXTURE_2D_ARRAY) { return self.err(INVALID_ENUM); }
        let layer = self.image_bytes(width, height, format, ty);
        for i in 0..depth as usize {
            let Some(part) = data.get(i * layer..(i + 1) * layer) else { return self.err(INVALID_OPERATION) };
            self.sub_image(target, z as usize + i, level as usize, x, y, width, height, format, ty, part);
        }
    }

    /// Bytes of one client image, rows padded to the unpack alignment.
    fn image_bytes(&self, width: u32, height: u32, format: u32, ty: u32) -> usize {
        let comps = match format { RGBA | RGBA_INTEGER => 4, RGB | RGB_INTEGER => 3, LUMINANCE_ALPHA | RG | RG_INTEGER => 2, _ => 1 };
        let size = match ty { FLOAT | INT | UNSIGNED_INT => 4, HALF_FLOAT | HALF_FLOAT_OES | SHORT | UNSIGNED_SHORT => 2, _ => 1 };
        let bpp = match ty { UNSIGNED_SHORT_5_6_5 | UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 => 2, _ => size * comps };
        let row = (width as usize).saturating_mul(bpp);
        let align = (self.unpack_alignment as usize).max(1);
        row.div_ceil(align).saturating_mul(align).saturating_mul(height as usize)
    }

    #[inline]
    fn bump_prog_gen(&mut self) {
        self.prog_gen = self.prog_gen.wrapping_add(1).max(1);
        self.scratch.invalidate_machines();
    }

    // ---- Shaders and programs ----
    pub fn create_shader(&mut self, id: u32, kind: u32) {
        let stage = if kind == VERTEX_SHADER { Stage::Vertex } else { Stage::Fragment };
        self.shaders.insert(id, ShaderObj { stage, source: String::new(), compiled: None });
    }
    pub fn shader_source(&mut self, id: u32, src: &str) {
        if let Some(s) = self.shaders.get_mut(&id) { s.source = src.into(); }
    }
    pub fn compile_shader(&mut self, id: u32) {
        if let Some(s) = self.shaders.get_mut(&id) { s.compiled = Some(Shader::compile(s.stage, &s.source)); }
    }
    pub fn shader_status(&self, id: u32) -> (bool, String) {
        match self.shaders.get(&id).and_then(|s| s.compiled.as_ref()) {
            Some(c) => (c.ok, c.log.clone()),
            None => (false, String::new()),
        }
    }
    pub fn create_program(&mut self, id: u32) {
        self.programs.insert(id, ProgramObj::default());
        self.bump_prog_gen();
    }
    pub fn delete_program(&mut self, id: u32) {
        if self.programs.remove(&id).is_some() {
            self.bump_prog_gen();
        }
    }
    pub fn delete_shader(&mut self, id: u32) { self.shaders.remove(&id); }
    pub fn attach_shader(&mut self, p: u32, s: u32) { if let Some(p) = self.programs.get_mut(&p) { if !p.shaders.contains(&s) { p.shaders.push(s); } } }
    pub fn bind_attrib_location(&mut self, p: u32, loc: u32, name: &str) {
        if let Some(p) = self.programs.get_mut(&p) { p.bindings.insert(name.into(), loc); }
    }
    pub fn link_program(&mut self, id: u32) {
        let Some(p) = self.programs.get(&id) else { return };
        let attached = |stage| p.shaders.iter().rev().filter_map(|id| self.shaders.get(id))
            .find(|shader| shader.stage == stage);
        let res = match (attached(Stage::Vertex), attached(Stage::Fragment)) {
            (Some(v), Some(f)) => Program::link(v.checked_for_link(&mut None), f.checked_for_link(&mut None), &p.bindings),
            _ => Err("ERROR: a program needs a vertex and a fragment shader".into()),
        };
        if let Some(p) = self.programs.get_mut(&id) {
            p.locations.clear();
            match res {
                Ok(prog) => { p.linked = Some(prog); p.log.clear(); }
                Err(e) => { p.linked = None; p.log = e; }
            }
        }
        self.bump_prog_gen();
    }
    pub fn use_program(&mut self, id: u32) { self.current = id; }

    /// WebGPU: a render pipeline's program from WGSL modules, as program `id`.
    pub fn gpu_program(&mut self, id: u32, vs_code: &str, vs_entry: &str, fs_code: &str, fs_entry: &str) {
        let (linked, log) = match Program::from_wgsl(vs_code, vs_entry, fs_code, fs_entry) {
            Ok(p) => (Some(p), String::new()),
            Err(e) => (None, e),
        };
        self.programs.insert(id, ProgramObj { linked, log, ..Default::default() });
        self.bump_prog_gen();
    }

    /// WebGPU: binds `size` bytes of buffer `buf` from `offset` to a buffer binding.
    pub fn gpu_bind_buffer(&mut self, prog: u32, group: u32, binding: u32, buf: u32, offset: usize, size: usize) {
        let Some(b) = self.buffers.get(&buf) else { return };
        let end = offset.saturating_add(size).min(b.len());
        let slice = b.get(offset.min(end)..end).unwrap_or(&[]);
        if let Some(p) = self.programs.get_mut(&prog).and_then(|p| p.linked.as_mut()) {
            p.bind_buffer(group, binding, slice);
        }
    }

    /// WebGPU: a texture binding samples the texture bound to `unit`.
    pub fn gpu_bind_texture(&mut self, prog: u32, group: u32, binding: u32, unit: u32) {
        let Some(p) = self.programs.get_mut(&prog).and_then(|p| p.linked.as_mut()) else { return };
        let Some(b) = p.gpu.iter().find(|b| b.group == group && b.binding == binding) else { return };
        if let gpu::BindKind::Texture(i) = b.kind { p.samplers[i].units = alloc::vec![unit as i32]; }
    }

    /// WebGPU: a sampler binding sets the filters and wrapping of the textures it samples.
    pub fn gpu_bind_sampler(&mut self, prog: u32, group: u32, binding: u32, filters: [u32; 4]) {
        let Some(p) = self.programs.get(&prog).and_then(|p| p.linked.as_ref()) else { return };
        let Some(b) = p.gpu.iter().find(|b| b.group == group && b.binding == binding) else { return };
        let gpu::BindKind::Sampler(texs) = &b.kind else { return };
        if texs.len() <= 16 {
            let mut ids = [0u32; 16];
            let mut n = 0;
            for &i in texs {
                let s = &p.samplers[i];
                let unit = s.units.first().copied().unwrap_or(0).clamp(0, MAX_UNITS as i32 - 1) as usize;
                ids[n] = self.units[unit][kind_slot(s.kind)];
                n += 1;
            }
            for &id in &ids[..n] {
                if let Some(t) = self.textures.get_mut(&id) {
                    [t.min_filter, t.mag_filter, t.wrap_s, t.wrap_t] = filters;
                }
            }
        } else {
            let mut ids = Vec::with_capacity(texs.len());
            for &i in texs {
                let s = &p.samplers[i];
                let unit = s.units.first().copied().unwrap_or(0).clamp(0, MAX_UNITS as i32 - 1) as usize;
                ids.push(self.units[unit][kind_slot(s.kind)]);
            }
            for id in ids {
                if let Some(t) = self.textures.get_mut(&id) {
                    [t.min_filter, t.mag_filter, t.wrap_s, t.wrap_t] = filters;
                }
            }
        }
    }
    pub fn program(&self, id: u32) -> Option<&Program> { self.programs.get(&id).and_then(|p| p.linked.as_ref()) }

    /// A uniform location (an index for this program), or `None`.
    pub fn uniform_location(&mut self, prog: u32, name: &str) -> Option<u32> {
        let p = self.programs.get_mut(&prog)?;
        let lp = p.linked.as_ref()?;
        let prog_ptr = lp as *const Program as usize;
        let slot = (fnv1a_str(name) as usize) & (UNIFORM_CACHE_SLOTS - 1);
        if let Some(entry) = self.uniform_cache.get(slot) {
            if entry.valid
                && entry.prog_id == prog
                && entry.prog_gen == self.prog_gen
                && entry.prog_ptr == prog_ptr
                && entry.name == name
                && p.locations.get(entry.loc as usize) == Some(&entry.target)
            {
                return Some(entry.loc);
            }
        }
        let loc = if let Some(stripped) = name.strip_suffix("[0]") {
            match lp.locate(stripped) {
                Some((u, elem)) if lp.uniforms[u].size > 1 || lp.uniforms[u].name.ends_with(']') => (u, elem),
                _ => lp.locate(name)?,
            }
        } else {
            lp.locate(name)?
        };
        let out = if let Some(i) = p.locations.iter().position(|l| *l == loc) {
            i as u32
        } else {
            p.locations.push(loc);
            p.locations.len() as u32 - 1
        };
        if self.uniform_cache.len() < UNIFORM_CACHE_SLOTS {
            self.uniform_cache.resize_with(UNIFORM_CACHE_SLOTS, UniformCacheEntry::default);
        }
        let entry = &mut self.uniform_cache[slot];
        entry.prog_id = prog;
        entry.prog_gen = self.prog_gen;
        entry.prog_ptr = prog_ptr;
        entry.name.clear();
        entry.name.push_str(name);
        entry.loc = out;
        entry.target = loc;
        entry.valid = true;
        Some(out)
    }

    /// Sets a uniform of the current program from float or integer values.
    pub fn uniform(&mut self, loc: u32, floats: Option<&[f32]>, ints: Option<&[i32]>) {
        let Some(p) = self.programs.get_mut(&self.current) else { return self.err(INVALID_OPERATION) };
        let Some(&(u, elem)) = p.locations.get(loc as usize) else { return };
        let Some(prog) = p.linked.as_mut() else { return };
        let kind = prog.uniforms[u].vs.or(prog.uniforms[u].fs).map(|s| s.kind);
        let len = match (floats, ints) {
            (Some(f), _) => f.len(),
            (None, Some(i)) => i.len(),
            (None, None) => return,
        };
        if len <= 64 {
            let mut stack = [0u32; 64];
            let dst = &mut stack[..len];
            fill_uniform_bits(floats, ints, kind, dst);
            prog.set(u, elem, dst);
        } else {
            let mut heap = vec![0u32; len];
            fill_uniform_bits(floats, ints, kind, &mut heap);
            prog.set(u, elem, &heap);
        }
    }

    // ---- Drawing ----
    fn resolve_attribs<'a>(&'a self, vao: &Vao) -> [ResolvedAttrib<'a>; MAX_ATTRIBS] {
        let mut out = [ResolvedAttrib::EMPTY; MAX_ATTRIBS];
        let mut last_id = 0u32;
        let mut last_buf: Option<&'a [u8]> = None;
        for (slot, a) in vao.attribs.iter().enumerate() {
            if !a.enabled { continue; }
            let buf = if a.buffer == last_id && last_buf.is_some() {
                last_buf
            } else {
                let b = self.buffers.get(&a.buffer).map(Vec::as_slice);
                last_id = a.buffer;
                last_buf = b;
                b
            };
            let Some(buf) = buf else { continue };
            let csize: usize = match a.ty {
                BYTE | UNSIGNED_BYTE => 1,
                SHORT | UNSIGNED_SHORT | HALF_FLOAT | HALF_FLOAT_OES => 2,
                _ => 4,
            };
            let size = a.size.clamp(1, 4) as usize;
            let stride = if a.stride == 0 { size * csize } else { a.stride as usize };
            let fmt = if a.integer {
                match a.ty {
                    UNSIGNED_BYTE => FetchFmt::IntU8,
                    BYTE => FetchFmt::IntI8,
                    UNSIGNED_SHORT => FetchFmt::IntU16,
                    SHORT => FetchFmt::IntI16,
                    _ => FetchFmt::Int32,
                }
            } else {
                match a.ty {
                    FLOAT => FetchFmt::Float,
                    HALF_FLOAT | HALF_FLOAT_OES => FetchFmt::Half,
                    UNSIGNED_BYTE => if a.normalized { FetchFmt::U8Norm } else { FetchFmt::U8 },
                    BYTE => if a.normalized { FetchFmt::I8Norm } else { FetchFmt::I8 },
                    UNSIGNED_SHORT => if a.normalized { FetchFmt::U16Norm } else { FetchFmt::U16 },
                    SHORT => if a.normalized { FetchFmt::I16Norm } else { FetchFmt::I16 },
                    UNSIGNED_INT => FetchFmt::U32,
                    INT => FetchFmt::I32,
                    _ => FetchFmt::Zero,
                }
            };
            out[slot] = ResolvedAttrib {
                enabled: true,
                has_buf: true,
                buf,
                size,
                csize,
                stride,
                offset: a.offset as usize,
                divisor: a.divisor,
                fmt,
            };
        }
        out
    }

    pub fn draw_arrays(&mut self, mode: u32, first: i32, count: i32) { self.draw_arrays_instanced(mode, first, count, 1) }

    /// `instances` copies, each with its own `gl_InstanceID` and per-instance attributes.
    pub fn draw_arrays_instanced(&mut self, mode: u32, first: i32, count: i32, instances: i32) {
        if first < 0 || count < 0 || instances < 0 { return self.err(INVALID_VALUE); }
        let (first_u, count_u) = (first as u32, count as u32);
        if first_u.checked_add(count_u).is_none() { return self.err(INVALID_VALUE); }
        self.draw_indexed(mode, DrawIndices::Range { first: first_u, count: count_u }, instances as u32);
    }

    pub fn draw_elements(&mut self, mode: u32, count: i32, ty: u32, offset: u32) { self.draw_elements_instanced(mode, count, ty, offset, 1) }

    pub fn draw_elements_instanced(&mut self, mode: u32, count: i32, ty: u32, offset: u32, instances: i32) {
        if count < 0 || instances < 0 { return self.err(INVALID_VALUE); }
        let Some(buf) = self.buffers.get(&self.vao_ref().element) else { return self.err(INVALID_OPERATION) };
        let size = match ty { UNSIGNED_BYTE => 1usize, UNSIGNED_SHORT => 2, UNSIGNED_INT => 4, _ => return self.err(INVALID_ENUM) };
        let count_u = count as usize;
        let Some(byte_len) = count_u.checked_mul(size) else { return self.err(INVALID_OPERATION) };
        let Some(end) = (offset as usize).checked_add(byte_len) else { return self.err(INVALID_OPERATION) };
        if end > buf.len() { return self.err(INVALID_OPERATION); }
        let slice = &buf[offset as usize..end];
        let mut indices = core::mem::take(&mut self.scratch.indices);
        indices.clear();
        indices.reserve(count_u);
        match size {
            1 => indices.extend(slice.iter().map(|&b| b as u32)),
            2 => indices.extend(slice.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)),
            _ => indices.extend(slice.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
        }
        let mut scratch = core::mem::take(&mut self.scratch);
        let (mut color, mut depth) = (core::mem::take(&mut self.color), core::mem::take(&mut self.depth));
        let res = if indices.is_empty() || instances == 0 {
            Ok(())
        } else {
            self.draw_pass(mode, DrawIndices::Slice(&indices), instances as u32, &mut color, &mut depth, &mut scratch)
        };
        scratch.indices = indices;
        scratch.trim_if_huge();
        self.scratch = scratch;
        self.color = color;
        self.depth = depth;
        if count_u > 0 && instances > 0 {
            match res { Ok(()) => self.frame += 1, Err(e) => self.err(e) }
        }
    }

    fn draw_indexed(&mut self, mode: u32, indices: DrawIndices<'_>, instances: u32) {
        if indices.is_empty() || instances == 0 { return; }
        let mut scratch = core::mem::take(&mut self.scratch);
        let (mut color, mut depth) = (core::mem::take(&mut self.color), core::mem::take(&mut self.depth));
        let res = self.draw_pass(mode, indices, instances, &mut color, &mut depth, &mut scratch);
        scratch.trim_if_huge();
        self.scratch = scratch;
        self.color = color;
        self.depth = depth;
        match res { Ok(()) => self.frame += 1, Err(e) => self.err(e) }
    }

    fn draw_pass(
        &self,
        mode: u32,
        indices: DrawIndices<'_>,
        instances: u32,
        color: &mut [u32],
        depth: &mut [f32],
        scratch: &mut DrawScratch,
    ) -> Result<(), u32> {
        let Some(prog) = self.programs.get(&self.current).and_then(|p| p.linked.as_ref()) else {
            return Err(INVALID_OPERATION);
        };
        let (w, h) = (self.width as i32, self.height as i32);
        if w <= 0 || h <= 0 || color.len() < (w as usize).saturating_mul(h as usize) || depth.len() < (w as usize).saturating_mul(h as usize) {
            return Ok(());
        }
        // Validate index span once (preserves > 2^24 error contract).
        let span_info = match indices {
            DrawIndices::Range { first, count } => {
                if count.saturating_sub(1) > (1 << 24) { return Err(INVALID_OPERATION); }
                Some((first, count))
            }
            DrawIndices::Slice(idx) => {
                let mut lo = u32::MAX;
                let mut hi = 0u32;
                for &i in idx {
                    if i < lo { lo = i; }
                    if i > hi { hi = i; }
                }
                if hi - lo > (1 << 24) { return Err(INVALID_OPERATION); }
                Some((lo, hi - lo + 1))
            }
        };
        let Some((lo, span)) = span_info else { return Ok(()) };

        let vao = self.vao_ref();
        let attribs = self.resolve_attribs(vao);
        let any_instanced_attrib = attribs.iter().any(|a| a.enabled && a.divisor > 0);
        let tex_vs = DrawTextures::new(self, prog, true);
        let tex_fs = DrawTextures::new(self, prog, false);

        let mut fixed = self.fixed;
        fixed.scissor = if self.scissor_test { Some(self.scissor_box) } else { None };
        fixed.polygon_offset = if self.polygon_offset_fill { Some(self.polygon_offset) } else { None };
        fixed.zero_one = prog.zero_one;
        fixed.flat = prog.flat;
        let quads = prog.fs.wants_quads();
        let is_line_or_point = matches!(mode, rg::POINTS | rg::LINES | rg::LINE_LOOP | rg::LINE_STRIP);

        // Reuse shader machines & fragment input plan across draws/instances when program matches.
        let pkey = ProgKey::of(self.current, self.prog_gen, prog);
        if scratch.prog_key != pkey {
            scratch.prog_key = pkey;
            scratch.fs_plan = Some(FsInputPlan::build(prog));
            scratch.vs_machine = Some(prog.vs.machine());
            scratch.fs_machine = Some(prog.fs.machine());
            scratch.wide_machine = None;
            #[cfg(feature = "native-shaders")]
            { scratch.wide_native_prev = (0, 0); }
        }
        let fs_plan = scratch.fs_plan.take().unwrap_or_else(|| FsInputPlan::build(prog));
        let mut vm = scratch.vs_machine.take().unwrap_or_else(|| prog.vs.machine());
        let mut fm = scratch.fs_machine.take().unwrap_or_else(|| prog.fs.machine());
        let mut wm = scratch.wide_machine.take();
        #[cfg(feature = "native-shaders")]
        let mut prev_native = scratch.wide_native_prev;

        // Prepare sequential ramp once for draw_arrays.
        if let DrawIndices::Range { count, .. } = indices {
            let need = count as usize;
            if scratch.seq_ramp.len() < need {
                let old = scratch.seq_ramp.len() as u32;
                scratch.seq_ramp.reserve(need - scratch.seq_ramp.len());
                for k in old..count { scratch.seq_ramp.push(k); }
            }
        }

        let (run_par, cores) = parallel();
        let varying_lanes = prog.varying_lanes as usize;
        let pos_off = prog.position as usize;
        let ps_off = prog.point_size.map(|o| o as usize);
        let links = &prog.links;
        let mut inst_vals = [[0u32; 4]; MAX_ATTRIBS];

        for inst in 0..instances {
            if any_instanced_attrib {
                for (loc, a) in attribs.iter().enumerate() {
                    if a.enabled && a.divisor > 0 {
                        a.fetch_into(inst / a.divisor, &mut inst_vals[loc], 4);
                    }
                }
            }

            let vert_count: usize;
            let local_len: usize;
            let use_seq_ramp: bool;

            match indices {
                DrawIndices::Range { first, count } => {
                    let count_u = count as usize;
                    if scratch.verts.len() < count_u {
                        scratch.verts.resize_with(count_u, || Vert { pos: [0.0; 4], point_size: 1.0, vary: Vec::new() });
                    }
                    for idx_k in 0..count_u {
                        let i = first + idx_k as u32;
                        shade_vertex(
                            prog, &mut vm, &tex_vs, &attribs, &self.generic, &inst_vals, i, inst,
                            pos_off, ps_off, varying_lanes, links, is_line_or_point, &mut scratch.verts[idx_k],
                        );
                    }
                    vert_count = count_u;
                    local_len = count_u;
                    use_seq_ramp = true;
                }
                DrawIndices::Slice(idx) => {
                    scratch.local.clear();
                    scratch.local.reserve(idx.len());
                    let gen = scratch.next_gen();
                    let span_u = span as usize;
                    let use_dense = span_u <= 65536 || span_u <= idx.len().saturating_mul(4);
                    let mut vcount = 0usize;
                    if use_dense {
                        if scratch.cache_gen.len() < span_u {
                            scratch.cache_gen.resize(span_u, 0);
                            scratch.cache_val.resize(span_u, 0);
                        }
                        for &i in idx {
                            let s = (i - lo) as usize;
                            let vi = if scratch.cache_gen[s] == gen {
                                scratch.cache_val[s]
                            } else {
                                if vcount >= scratch.verts.len() {
                                    scratch.verts.push(Vert { pos: [0.0; 4], point_size: 1.0, vary: Vec::new() });
                                }
                                shade_vertex(
                                    prog, &mut vm, &tex_vs, &attribs, &self.generic, &inst_vals, i, inst,
                                    pos_off, ps_off, varying_lanes, links, is_line_or_point, &mut scratch.verts[vcount],
                                );
                                let v = vcount as u32;
                                vcount += 1;
                                scratch.cache_gen[s] = gen;
                                scratch.cache_val[s] = v;
                                v
                            };
                            scratch.local.push(vi);
                        }
                    } else {
                        // Sparse index span: open-addressed generation-stamped hash table (O(idx.len()) memory).
                        let cap = (idx.len().saturating_mul(2)).max(16).next_power_of_two();
                        if scratch.sparse_gen.len() < cap {
                            scratch.sparse_keys.resize(cap, 0);
                            scratch.sparse_gen.resize(cap, 0);
                            scratch.sparse_vals.resize(cap, 0);
                        }
                        let mask = scratch.sparse_gen.len() - 1;
                        for &i in idx {
                            let mut slot = (i.wrapping_mul(0x9E37_79B1) as usize) & mask;
                            let vi = loop {
                                if scratch.sparse_gen[slot] != gen {
                                    if vcount >= scratch.verts.len() {
                                        scratch.verts.push(Vert { pos: [0.0; 4], point_size: 1.0, vary: Vec::new() });
                                    }
                                    shade_vertex(
                                        prog, &mut vm, &tex_vs, &attribs, &self.generic, &inst_vals, i, inst,
                                        pos_off, ps_off, varying_lanes, links, is_line_or_point, &mut scratch.verts[vcount],
                                    );
                                    let v = vcount as u32;
                                    vcount += 1;
                                    scratch.sparse_keys[slot] = i;
                                    scratch.sparse_gen[slot] = gen;
                                    scratch.sparse_vals[slot] = v;
                                    break v;
                                }
                                if scratch.sparse_keys[slot] == i {
                                    break scratch.sparse_vals[slot];
                                }
                                slot = (slot + 1) & mask;
                            };
                            scratch.local.push(vi);
                        }
                    }
                    vert_count = vcount;
                    local_len = scratch.local.len();
                    use_seq_ramp = false;
                }
            }

            let verts_slice = &scratch.verts[..vert_count];
            let local_slice = if use_seq_ramp { &scratch.seq_ramp[..local_len] } else { &scratch.local[..local_len] };

            if let Some(run) = run_par.filter(|_| cores > 1 && h >= 2 * cores as i32 && raster::coverage(w, h, &fixed, mode, local_slice, verts_slice, PARALLEL_PIXELS) >= PARALLEL_PIXELS) {
                // Bands of rows, one per core, each drawing every primitive into its own
                // rows: pixels see the primitives in the same order, so the frame is the same.
                // Bands start on even rows so 2x2 quads never straddle two.
                let rows = ((h as usize).div_ceil(cores) + 1) & !1;
                let band_pixels = rows * w as usize;
                let bands: Vec<core::cell::UnsafeCell<(i32, &mut [u32], &mut [f32])>> = color.chunks_mut(band_pixels).zip(depth.chunks_mut(band_pixels))
                    .enumerate().map(|(i, (c, d))| core::cell::UnsafeCell::new(((i * rows) as i32, c, d))).collect();
                struct Shared<T>(T);
                // Each band is touched by exactly one call of the job below.
                unsafe impl<T> Sync for Shared<T> {}
                impl<T> Shared<T> { fn get(&self) -> &T { &self.0 } }
                let shared = Shared(&bands);
                let job = |i: usize| {
                    let Some(cell) = shared.get().get(i) else { return };
                    let (y0, c, d) = unsafe { &mut *cell.get() };
                    let mut band_fm = prog.fs.machine();
                    let mut band_wm = None;
                    let mut shader = FragShader { prog, m: &mut band_fm, wide: &mut band_wm, tex: &tex_fs, plan: &fs_plan, quads };
                    let mut target = Target { width: w, height: h, y0: *y0, color: c, depth: d };
                    raster::assemble(&mut target, &fixed, mode, local_slice, verts_slice, &mut shader);
                    #[cfg(feature = "native-shaders")]
                    self.record_native(band_wm.as_ref());
                };
                let job = Shared(&job);
                run(bands.len(), &|i| (job.get())(i));
            } else {
                let mut shader = FragShader { prog, m: &mut fm, wide: &mut wm, tex: &tex_fs, plan: &fs_plan, quads };
                let mut target = Target { width: w, height: h, y0: 0, color, depth };
                raster::assemble(&mut target, &fixed, mode, local_slice, verts_slice, &mut shader);
                #[cfg(feature = "native-shaders")]
                if let Some(ref wref) = wm {
                    let cur = wref.native_counts();
                    let db = cur.0.saturating_sub(prev_native.0);
                    let ds = cur.1.saturating_sub(prev_native.1);
                    if db != 0 {
                        use core::sync::atomic::Ordering;
                        self.native_counts[0].fetch_add(db, Ordering::Relaxed);
                        self.native_counts[1].fetch_add(ds, Ordering::Relaxed);
                    }
                    prev_native = cur;
                }
            }
        }

        scratch.fs_plan = Some(fs_plan);
        scratch.vs_machine = Some(vm);
        scratch.fs_machine = Some(fm);
        scratch.wide_machine = wm;
        #[cfg(feature = "native-shaders")]
        { scratch.wide_native_prev = prev_native; }
        Ok(())
    }

    /// RGBA8 bytes of a rectangle, bottom row first (readPixels).
    pub fn read_pixels(&self, x: i32, y: i32, w: u32, h: u32) -> Vec<u8> {
        let Some(total_bytes) = (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)) else {
            return Vec::new();
        };
        let mut out = vec![0u8; total_bytes];
        if total_bytes == 0 || self.width == 0 || self.height == 0 {
            return out;
        }
        let (sw, sh) = (self.width as i64, self.height as i64);
        let (x64, y64, w64, h64) = (x as i64, y as i64, w as i64, h as i64);
        let col0 = (0 - x64).clamp(0, w64);
        let col1 = (sw - x64).clamp(0, w64);
        let row0 = (0 - y64).clamp(0, h64);
        let row1 = (sh - y64).clamp(0, h64);
        if col0 >= col1 || row0 >= row1 { return out; }
        let wu = w as usize;
        let swu = self.width as usize;
        for row in row0..row1 {
            let py = (y64 + row) as usize;
            let src_start = py * swu + (x64 + col0) as usize;
            let count = (col1 - col0) as usize;
            if src_start + count > self.color.len() { break; }
            let src = &self.color[src_start..src_start + count];
            let mut dst_off = (row as usize * wu + col0 as usize) * 4;
            for &p in src {
                out[dst_off..dst_off + 4].copy_from_slice(&p.to_le_bytes());
                dst_off += 4;
            }
        }
        out
    }

    // ---- Framebuffers ----
    /// The size a framebuffer draws at: its colour attachment's.
    fn fb_size(&self, f: &Framebuffer) -> Option<(u32, u32)> {
        if let Some((t, face)) = f.color {
            let l = self.textures.get(&t)?.level(face, f.mip)?;
            return (l.width > 0 && l.height > 0).then_some((l.width, l.height));
        }
        f.color_rb.and_then(|r| self.renderbuffers.get(&r).copied()).filter(|s| s.0 > 0 && s.1 > 0)
    }
    /// Puts what was drawn into the bound framebuffer back into its attachments.
    fn fb_store(&mut self) {
        if self.fb == 0 { return; }
        let id = self.fb;
        let Some(mut f) = self.framebuffers.remove(&id) else { return };
        let (w, h) = (self.width, self.height);
        f.depth = core::mem::take(&mut self.depth);
        let mut color = core::mem::take(&mut self.color);
        if f.top_left { flip_color_rows(&mut color, w as usize); }
        match f.color {
            Some((t, face)) => if let Some(l) = self.textures.get_mut(&t).and_then(|t| t.level_mut(face, f.mip)) {
                if l.width == w && l.height == h {
                    match l.class {
                        Class::Norm => l.px = color,
                        Class::Float => {
                            let mut raw = Vec::with_capacity(color.len() * 4);
                            for p in color {
                                raw.push(INV255[(p & 0xFF) as usize].to_bits());
                                raw.push(INV255[((p >> 8) & 0xFF) as usize].to_bits());
                                raw.push(INV255[((p >> 16) & 0xFF) as usize].to_bits());
                                raw.push(INV255[(p >> 24) as usize].to_bits());
                            }
                            l.raw = raw;
                        }
                        _ => {}
                    }
                }
            },
            None => f.rb_pixels = color,
        }
        self.framebuffers.insert(id, f);
    }
    /// Draws into the framebuffer's attachments as they are now.
    fn fb_load(&mut self) {
        let Some(f) = self.framebuffers.get(&self.fb) else { return };
        let (w, h) = self.fb_size(f).unwrap_or((1, 1));
        let Some(f) = self.framebuffers.get_mut(&self.fb) else { return };
        let n = (w as usize) * (h as usize);
        let mut color = match f.color {
            Some((t, face)) => match self.textures.get(&t).and_then(|t| t.level(face, f.mip)) {
                Some(l) if l.class == Class::Norm && l.px.len() == n => l.px.clone(),
                Some(l) if l.class == Class::Float && l.raw.len() == 4 * n => (0..n).map(|i| raster::pack([0, 1, 2, 3].map(|k| f32::from_bits(l.raw[4 * i + k])))).collect(),
                _ => vec![0; n],
            },
            None => if f.rb_pixels.len() == n { core::mem::take(&mut f.rb_pixels) } else { vec![0; n] },
        };
        if f.top_left { flip_color_rows(&mut color, w as usize); }
        self.width = w;
        self.height = h;
        self.color = color;
        self.depth = if f.depth.len() == n { core::mem::take(&mut f.depth) } else { vec![1.0; n] };
    }
    pub fn bind_framebuffer(&mut self, id: u32) {
        if id == self.fb { return; }
        self.fb_store();
        if self.fb == 0 {
            self.canvas = Some((self.width, self.height, core::mem::take(&mut self.color), core::mem::take(&mut self.depth)));
        }
        self.fb = id;
        if id == 0 {
            if let Some((w, h, c, d)) = self.canvas.take() {
                self.width = w; self.height = h; self.color = c; self.depth = d;
            }
        } else {
            self.framebuffers.entry(id).or_default();
            self.fb_load();
        }
    }
    /// Attaches a texture (or nothing, with 0) to the bound framebuffer's colour; depth
    /// attachments keep the framebuffer's own depth buffer.
    pub fn framebuffer_texture(&mut self, attachment: u32, target: u32, texture: u32) {
        let face = if (TEXTURE_CUBE_MAP_POSITIVE_X..TEXTURE_CUBE_MAP_POSITIVE_X + 6).contains(&target) { (target - TEXTURE_CUBE_MAP_POSITIVE_X) as usize } else { 0 };
        self.framebuffer_texture_view(attachment, texture, face, 0, false);
    }

    pub fn framebuffer_texture_view(&mut self, attachment: u32, texture: u32, face: usize, mip: usize, top_left: bool) {
        if self.fb == 0 { return self.err(INVALID_OPERATION); }
        if attachment != COLOR_ATTACHMENT0 { return; }
        self.fb_store();
        let f = self.framebuffers.entry(self.fb).or_default();
        f.color = (texture != 0).then_some((texture, face));
        f.mip = mip;
        f.top_left = top_left;
        f.color_rb = None;
        self.fb_load();
    }
    pub fn framebuffer_renderbuffer(&mut self, attachment: u32, rb: u32) {
        if self.fb == 0 { return self.err(INVALID_OPERATION); }
        if attachment != COLOR_ATTACHMENT0 { return; }
        self.fb_store();
        let f = self.framebuffers.entry(self.fb).or_default();
        f.color = None;
        f.color_rb = (rb != 0).then_some(rb);
        f.mip = 0;
        f.top_left = false;
        self.fb_load();
    }
    pub fn bind_renderbuffer(&mut self, id: u32) { self.renderbuffer = id; if id != 0 { self.renderbuffers.entry(id).or_insert((0, 0)); } }
    pub fn renderbuffer_storage(&mut self, w: u32, h: u32) {
        if self.renderbuffer == 0 { return self.err(INVALID_OPERATION); }
        self.renderbuffers.insert(self.renderbuffer, (w.min(MAX_SIZE), h.min(MAX_SIZE)));
        // A framebuffer drawing into it now draws at the new size.
        if self.fb != 0 && self.framebuffers.get(&self.fb).is_some_and(|f| f.color_rb == Some(self.renderbuffer)) { self.fb_store(); self.fb_load(); }
    }
    pub fn delete_framebuffer(&mut self, id: u32) {
        if id == self.fb { self.bind_framebuffer(0); }
        self.framebuffers.remove(&id);
    }
    pub fn delete_renderbuffer(&mut self, id: u32) { self.renderbuffers.remove(&id); if self.renderbuffer == id { self.renderbuffer = 0; } }
    /// Brings the bound framebuffer's texture up to date, so a later draw can sample it
    /// (render to texture, then draw with that texture).
    pub fn sync_framebuffer(&mut self) { if self.fb != 0 { self.fb_store(); self.fb_load(); } }
    /// Copies a rectangle of the read framebuffer's colour into the draw framebuffer
    /// (nearest), as blitFramebuffer does. `read` and `draw` are framebuffer ids.
    pub fn blit_framebuffer(&mut self, read: u32, draw: u32, src: [i32; 4], dst: [i32; 4]) {
        let bound = self.fb;
        self.bind_framebuffer(read);
        let (sw, sh, pixels) = (self.width as i64, self.height as i64, self.color.clone());
        self.bind_framebuffer(draw);
        let (dw, dh) = (self.width as i64, self.height as i64);
        let (sx0, sy0, sx1, sy1) = (src[0] as i64, src[1] as i64, src[2] as i64, src[3] as i64);
        let (dx0, dy0, dx1, dy1) = (dst[0] as i64, dst[1] as i64, dst[2] as i64, dst[3] as i64);
        let (dsx, dsy) = (sx1 - sx0, sy1 - sy0);
        let (ddx, ddy) = (dx1 - dx0, dy1 - dy0);
        if ddx != 0 && ddy != 0 && sw > 0 && sh > 0 && dw > 0 && dh > 0 {
            let y_lo = dy0.min(dy1).max(0);
            let y_hi = dy0.max(dy1).min(dh);
            let x_lo = dx0.min(dx1).max(0);
            let x_hi = dx0.max(dx1).min(dw);
            if dsx == ddx && dsy == ddy && ddx > 0 && ddy > 0 {
                // Fast 1:1 unscaled copy.
                let cx0 = x_lo.max(dx0 - sx0);
                let cx1 = x_hi.min(dx0 + sw - sx0);
                let cy0 = y_lo.max(dy0 - sy0);
                let cy1 = y_hi.min(dy0 + sh - sy0);
                if cx0 < cx1 && cy0 < cy1 {
                    let count = (cx1 - cx0) as usize;
                    for y in cy0..cy1 {
                        let v = (sy0 + (y - dy0)) as usize;
                        let u = (sx0 + (cx0 - dx0)) as usize;
                        let s_off = v * sw as usize + u;
                        let d_off = y as usize * dw as usize + cx0 as usize;
                        if s_off + count <= pixels.len() && d_off + count <= self.color.len() {
                            self.color[d_off..d_off + count].copy_from_slice(&pixels[s_off..s_off + count]);
                        }
                    }
                }
            } else {
                let scale_x = dsx as f32 / ddx as f32;
                let scale_y = dsy as f32 / ddy as f32;
                for y in y_lo..y_hi {
                    let fy = (y - dy0) as f32 + 0.5;
                    let v = sy0 + libm::floorf(fy * scale_y) as i64;
                    if v < 0 || v >= sh { continue; }
                    let s_row = (v * sw) as usize;
                    let d_row = (y * dw) as usize;
                    for x in x_lo..x_hi {
                        let fx = (x - dx0) as f32 + 0.5;
                        let u = sx0 + libm::floorf(fx * scale_x) as i64;
                        if u < 0 || u >= sw { continue; }
                        let si = s_row + u as usize;
                        let di = d_row + x as usize;
                        if si < pixels.len() && di < self.color.len() {
                            self.color[di] = pixels[si];
                        }
                    }
                }
            }
        }
        self.frame += 1;
        self.bind_framebuffer(bound);
    }

    /// The drawing buffer as a picture: 0xAARRGGBB, top row first, un-premultiplied.
    /// `alpha: false` contexts are shown opaque.
    /// The canvas's own size (a bound framebuffer may differ).
    pub fn canvas_size(&self) -> (u32, u32) {
        match &self.canvas { Some((w, h, _, _)) => (*w, *h), None => (self.width, self.height) }
    }

    pub fn present(&self, alpha: bool) -> Vec<u32> {
        let (w, h, color) = match &self.canvas {
            Some((w, h, c, _)) => (*w as usize, *h as usize, c.as_slice()),
            None => (self.width as usize, self.height as usize, self.color.as_slice()),
        };
        let total = w.saturating_mul(h);
        if total == 0 || color.len() < total { return vec![0u32; total]; }
        let mut out = Vec::with_capacity(total);
        if !alpha {
            for y in 0..h {
                let src = &color[(h - 1 - y) * w..(h - y) * w];
                out.extend(src.iter().map(|&p| {
                    0xFF00_0000 | (p & 0x0000_FF00) | ((p & 0x0000_00FF) << 16) | ((p & 0x00FF_0000) >> 16)
                }));
            }
        } else {
            for y in 0..h {
                let src = &color[(h - 1 - y) * w..(h - y) * w];
                out.extend(src.iter().map(|&p| {
                    let a = p >> 24;
                    if a == 255 {
                        0xFF00_0000 | (p & 0x0000_FF00) | ((p & 0x0000_00FF) << 16) | ((p & 0x00FF_0000) >> 16)
                    } else if a == 0 {
                        0
                    } else {
                        let (r, g, b) = (p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF);
                        let un = |c: u32| ((c * 255 + a / 2) / a).min(255);
                        a << 24 | un(r) << 16 | un(g) << 8 | un(b)
                    }
                }));
            }
        }
        out
    }
}

#[inline]
fn fnv1a_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fill_uniform_bits(floats: Option<&[f32]>, ints: Option<&[i32]>, kind: Option<exec::K>, dst: &mut [u32]) {
    match (floats, ints, kind) {
        (Some(f), _, Some(exec::K::B)) => {
            for (o, &v) in dst.iter_mut().zip(f.iter()) { *o = (v != 0.0) as u32; }
        }
        (_, Some(i), Some(exec::K::B)) => {
            for (o, &v) in dst.iter_mut().zip(i.iter()) { *o = (v != 0) as u32; }
        }
        (Some(f), _, Some(exec::K::I | exec::K::U)) => {
            for (o, &v) in dst.iter_mut().zip(f.iter()) { *o = v as i32 as u32; }
        }
        (Some(f), _, _) => {
            for (o, &v) in dst.iter_mut().zip(f.iter()) { *o = v.to_bits(); }
        }
        (_, Some(i), Some(exec::K::F)) => {
            for (o, &v) in dst.iter_mut().zip(i.iter()) { *o = (v as f32).to_bits(); }
        }
        (_, Some(i), _) => {
            for (o, &v) in dst.iter_mut().zip(i.iter()) { *o = v as u32; }
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum DrawIndices<'a> {
    Range { first: u32, count: u32 },
    Slice(&'a [u32]),
}

impl DrawIndices<'_> {
    #[inline]
    fn is_empty(&self) -> bool {
        match *self {
            DrawIndices::Range { count, .. } => count == 0,
            DrawIndices::Slice(s) => s.is_empty(),
        }
    }
}

#[derive(Clone, Copy)]
enum FetchFmt {
    Float,
    Half,
    U8Norm,
    U8,
    I8Norm,
    I8,
    U16Norm,
    U16,
    I16Norm,
    I16,
    U32,
    I32,
    IntU8,
    IntI8,
    IntU16,
    IntI16,
    Int32,
    Zero,
}

#[derive(Clone, Copy)]
struct ResolvedAttrib<'a> {
    enabled: bool,
    has_buf: bool,
    buf: &'a [u8],
    size: usize,
    csize: usize,
    stride: usize,
    offset: usize,
    divisor: u32,
    fmt: FetchFmt,
}

impl<'a> ResolvedAttrib<'a> {
    const EMPTY: Self = Self {
        enabled: false,
        has_buf: false,
        buf: &[],
        size: 4,
        csize: 4,
        stride: 0,
        offset: 0,
        divisor: 0,
        fmt: FetchFmt::Zero,
    };

    #[inline(always)]
    fn fetch_into(&self, idx: u32, out: &mut [u32], lanes: usize) {
        if !self.has_buf {
            for o in out.iter_mut().take(lanes.min(4)) { *o = 0; }
            return;
        }
        let Some(base) = (idx as usize).checked_mul(self.stride).and_then(|s| self.offset.checked_add(s)) else {
            for o in out.iter_mut().take(lanes.min(4)) { *o = 0; }
            return;
        };
        let end = match base.checked_add(self.size * self.csize) {
            Some(e) if e <= self.buf.len() => e,
            _ => {
                for o in out.iter_mut().take(lanes.min(4)) { *o = 0; }
                return;
            }
        };
        let src = &self.buf[base..end];
        let n = lanes.min(4);
        match self.fmt {
            FetchFmt::Float => {
                let take = self.size.min(n);
                for c in 0..take {
                    let o = c * 4;
                    out[c] = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                }
                for c in take..n {
                    out[c] = if c == 3 { 0x3F80_0000 } else { 0 };
                }
            }
            FetchFmt::IntU8 | FetchFmt::IntI8 | FetchFmt::IntU16 | FetchFmt::IntI16 | FetchFmt::Int32 => {
                let mut v = [0u32, 0, 0, 1];
                for c in 0..self.size {
                    let b = &src[c * self.csize..];
                    v[c] = match self.fmt {
                        FetchFmt::IntU8 => b[0] as u32,
                        FetchFmt::IntI8 => b[0] as i8 as i32 as u32,
                        FetchFmt::IntU16 => u16::from_le_bytes([b[0], b[1]]) as u32,
                        FetchFmt::IntI16 => i16::from_le_bytes([b[0], b[1]]) as i32 as u32,
                        _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    };
                }
                out[..n].copy_from_slice(&v[..n]);
            }
            _ => {
                let mut v = [0f32, 0.0, 0.0, 1.0];
                for c in 0..self.size {
                    let b = &src[c * self.csize..];
                    v[c] = match self.fmt {
                        FetchFmt::Half => half(u16::from_le_bytes([b[0], b[1]])),
                        FetchFmt::U8Norm => INV255[b[0] as usize],
                        FetchFmt::U8 => b[0] as f32,
                        FetchFmt::I8Norm => (b[0] as i8 as f32 / 127.0).max(-1.0),
                        FetchFmt::I8 => b[0] as i8 as f32,
                        FetchFmt::U16Norm => u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0,
                        FetchFmt::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
                        FetchFmt::I16Norm => (i16::from_le_bytes([b[0], b[1]]) as f32 / 32767.0).max(-1.0),
                        FetchFmt::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
                        FetchFmt::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                        FetchFmt::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                        _ => 0.0,
                    };
                }
                for (j, o) in out.iter_mut().enumerate().take(n) { *o = v[j].to_bits(); }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shade_vertex(
    prog: &Program,
    vm: &mut exec::Machine,
    tex_vs: &DrawTextures<'_>,
    attribs: &[ResolvedAttrib<'_>; MAX_ATTRIBS],
    generic: &[[f32; 4]; MAX_ATTRIBS],
    inst_vals: &[[u32; 4]; MAX_ATTRIBS],
    vert_idx: u32,
    inst: u32,
    pos_off: usize,
    ps_off: Option<usize>,
    varying_lanes: usize,
    links: &[(u32, u32, u32)],
    is_line_or_point: bool,
    dst: &mut Vert,
) {
    prog.vs.run(vm, &prog.vs_uniforms, tex_vs, &mut |io, lanes| match io {
        Io::Location(l) => {
            let n = lanes.len();
            if n <= 4 {
                let loc = (l as usize).min(MAX_ATTRIBS - 1);
                let a = &attribs[loc];
                if a.enabled {
                    if a.divisor > 0 {
                        lanes.copy_from_slice(&inst_vals[loc][..n]);
                    } else {
                        a.fetch_into(vert_idx, lanes, n);
                    }
                } else {
                    let g = &generic[loc];
                    for (j, p) in lanes.iter_mut().enumerate() { *p = g[j].to_bits(); }
                }
            } else {
                // Matrices span consecutive locations, one column each.
                let cols = n / if n == 9 { 3 } else if n == 4 { 2 } else { 4 };
                let per = n / cols;
                for c in 0..cols {
                    let loc = (l as usize + c).min(MAX_ATTRIBS - 1);
                    let a = &attribs[loc];
                    let part = &mut lanes[c * per..(c + 1) * per];
                    if a.enabled {
                        if a.divisor > 0 {
                            part.copy_from_slice(&inst_vals[loc][..per.min(4)]);
                        } else {
                            a.fetch_into(vert_idx, part, per);
                        }
                    } else {
                        let g = &generic[loc];
                        for (j, p) in part.iter_mut().enumerate() { *p = g[j.min(3)].to_bits(); }
                    }
                }
            }
        }
        Io::VertexIndex => lanes[0] = vert_idx,
        Io::InstanceIndex => lanes[0] = inst,
        _ => {}
    });
    let out = &vm.out;
    let mut pos = [
        f32::from_bits(out[pos_off]),
        f32::from_bits(out[pos_off + 1]),
        f32::from_bits(out[pos_off + 2]),
        f32::from_bits(out[pos_off + 3]),
    ];
    if is_line_or_point && (pos[0].is_nan() || pos[1].is_nan() || pos[2].is_nan() || pos[3].is_nan()) {
        pos[3] = -1.0;
    }
    let ps = ps_off.map_or(1.0, |o| {
        let v = f32::from_bits(out[o]);
        if v.is_nan() { 1.0 } else { v }
    });
    dst.pos = pos;
    dst.point_size = ps;
    dst.vary.clear();
    if varying_lanes > 0 {
        if dst.vary.capacity() < varying_lanes {
            dst.vary.reserve(varying_lanes - dst.vary.len());
        }
        for &(vo, _, n) in links {
            let base = vo as usize;
            for k in 0..n as usize {
                dst.vary.push(f32::from_bits(out[base + k]));
            }
        }
    }
}

fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            s << 31 | (e2 as u32) << 23 | (m2 & 0x3FF) << 13
        }
    } else if e == 31 { s << 31 | 0xFF << 23 | m << 13 } else { s << 31 | (e + 127 - 15) << 23 | m << 13 };
    f32::from_bits(bits)
}

/// Texture lookups for one stage of one draw: texture global -> bound texture.
/// A unit's binding slot for a texture target.
fn unit_slot(target: u32) -> Option<usize> {
    match target { TEXTURE_2D => Some(0), TEXTURE_CUBE_MAP => Some(1), TEXTURE_3D => Some(2), TEXTURE_2D_ARRAY => Some(3), _ => None }
}

/// The unit slot a sampler of `kind` reads.
fn kind_slot(kind: SamplerKind) -> usize {
    match kind { SamplerKind::Cube => 1, SamplerKind::D3 => 2, SamplerKind::D2Array => 3, _ => 0 }
}

const INLINE_TEX_SLOTS: usize = 16;

struct DrawTextures<'a> {
    inline: [Option<&'a Texture>; INLINE_TEX_SLOTS],
    extra: Vec<Option<&'a Texture>>,
}

impl<'a> DrawTextures<'a> {
    fn new(ctx: &'a Context, prog: &Program, vs: bool) -> Self {
        let mut inline = [None; INLINE_TEX_SLOTS];
        let mut extra: Vec<Option<&Texture>> = Vec::new();
        if prog.samplers.is_empty() {
            return DrawTextures { inline, extra };
        }
        let mut last_id = 0u32;
        let mut last_tex: Option<&'a Texture> = None;
        for s in &prog.samplers {
            let globals = if vs { &s.vs_globals } else { &s.fs_globals };
            if globals.is_empty() { continue; }
            let slot = kind_slot(s.kind);
            for (i, &g) in globals.iter().enumerate() {
                let unit = s.units.get(i).copied().unwrap_or(0).clamp(0, MAX_UNITS as i32 - 1) as usize;
                let id = ctx.units[unit][slot];
                let tex = if id == 0 {
                    None
                } else if id == last_id {
                    last_tex
                } else {
                    let t = ctx.textures.get(&id);
                    last_id = id;
                    last_tex = t;
                    t
                };
                let gi = g as usize;
                if gi < INLINE_TEX_SLOTS {
                    inline[gi] = tex;
                } else {
                    let ei = gi - INLINE_TEX_SLOTS;
                    if extra.len() <= ei { extra.resize(ei + 1, None); }
                    extra[ei] = tex;
                }
            }
        }
        DrawTextures { inline, extra }
    }

    #[inline(always)]
    fn get(&self, global: u32) -> Option<&'a Texture> {
        let g = global as usize;
        if g < INLINE_TEX_SLOTS {
            self.inline[g]
        } else {
            self.extra.get(g - INLINE_TEX_SLOTS).copied().flatten()
        }
    }
}

impl Textures for DrawTextures<'_> {
    #[inline]
    fn sample(&self, global: u32, coord: [f32; 4], lod: exec::Lod, depth_ref: Option<f32>) -> [f32; 4] {
        match self.get(global) {
            Some(t) => t.sample(coord, depth_ref, &lod),
            None => [0.0, 0.0, 0.0, 1.0],
        }
    }
    #[inline]
    fn load_level(&self, global: u32, coord: [i32; 3], level: usize) -> [u32; 4] {
        self.get(global).map_or([0; 4], |t| t.load_level(coord, level))
    }
    #[inline]
    fn size(&self, global: u32) -> [u32; 3] {
        self.get(global).map_or([0; 3], |t| match t.faces.first() {
            Some(l) => [l.width, l.height, if t.layered() { t.faces.len() as u32 } else { 1 }],
            None => [0; 3],
        })
    }
}

#[derive(Clone, Copy)]
enum FsInputOp {
    Varying { reg_off: u32, vary_at: u32, count: u32 },
    Position { reg_off: u32, count: u32 },
    FrontFacing { reg_off: u32 },
    PointCoord { reg_off: u32, count: u32 },
}

const INLINE_FS_OPS: usize = 24;

struct FsInputPlan {
    ops_inline: [FsInputOp; INLINE_FS_OPS],
    ops_len: usize,
    ops_extra: Vec<FsInputOp>,
    /// O(1) location -> (vary_at, count) lookup for scalar `shade()` path.
    loc_map: [Option<(u32, u32)>; MAX_ATTRIBS],
    loc_extra: Vec<(u32, u32, u32)>,
}

impl FsInputPlan {
    fn build(prog: &Program) -> Self {
        let mut ops_inline = [FsInputOp::FrontFacing { reg_off: 0 }; INLINE_FS_OPS];
        let mut ops_len = 0usize;
        let mut ops_extra = Vec::new();
        let mut loc_map = [None; MAX_ATTRIBS];
        let mut loc_extra = Vec::new();

        // Map fragment input register offset -> packed varying offset.
        let mut packed_inline = [(0u32, 0u32); INLINE_FS_OPS];
        let mut packed_len = 0usize;
        let mut packed_extra = Vec::new();
        let mut at = 0u32;
        for &(_, fo, n) in &prog.links {
            if packed_len < INLINE_FS_OPS {
                packed_inline[packed_len] = (fo, at);
                packed_len += 1;
            } else {
                packed_extra.push((fo, at));
            }
            at += n;
        }
        let find_packed = |off: u32| -> Option<u32> {
            for &(fo, p) in &packed_inline[..packed_len] {
                if fo == off { return Some(p); }
            }
            for &(fo, p) in &packed_extra {
                if fo == off { return Some(p); }
            }
            None
        };

        let mut push_op = |op: FsInputOp| {
            if ops_len < INLINE_FS_OPS {
                ops_inline[ops_len] = op;
                ops_len += 1;
            } else {
                ops_extra.push(op);
            }
        };

        for &(io, off, n) in &prog.fs.inputs {
            match io {
                Io::Location(l) => {
                    if let Some(vary_at) = find_packed(off) {
                        push_op(FsInputOp::Varying { reg_off: off, vary_at, count: n });
                        if (l as usize) < MAX_ATTRIBS {
                            loc_map[l as usize] = Some((vary_at, n));
                        } else {
                            loc_extra.push((l, vary_at, n));
                        }
                    }
                }
                Io::Position => push_op(FsInputOp::Position { reg_off: off, count: n.min(4) }),
                Io::FrontFacing => push_op(FsInputOp::FrontFacing { reg_off: off }),
                Io::PointCoord => push_op(FsInputOp::PointCoord { reg_off: off, count: n.min(2) }),
                _ => {}
            }
        }

        FsInputPlan { ops_inline, ops_len, ops_extra, loc_map, loc_extra }
    }

    #[inline(always)]
    fn lookup_loc(&self, l: u32) -> Option<(u32, u32)> {
        if (l as usize) < MAX_ATTRIBS {
            self.loc_map[l as usize]
        } else {
            self.loc_extra.iter().find(|&&(k, _, _)| k == l).map(|&(_, at, n)| (at, n))
        }
    }
}

struct FragShader<'a> {
    prog: &'a Program,
    m: &'a mut exec::Machine,
    wide: &'a mut Option<exec::WideMachine>,
    tex: &'a DrawTextures<'a>,
    plan: &'a FsInputPlan,
    quads: bool,
}

impl FragShader<'_> {
    #[inline]
    fn fill(plan: &FsInputPlan, frag: &Frag, vary: &[f32], io: Io, lanes: &mut [u32]) {
        match io {
            Io::Location(l) => {
                if let Some((at, n)) = plan.lookup_loc(l) {
                    let count = (n as usize).min(lanes.len());
                    let base = at as usize;
                    if base + count <= vary.len() {
                        for k in 0..count { lanes[k] = vary[base + k].to_bits(); }
                    } else {
                        for k in 0..count { lanes[k] = vary.get(base + k).copied().unwrap_or(0.0).to_bits(); }
                    }
                }
            }
            Io::Position => {
                let v = [frag.x, frag.y, frag.z, frag.inv_w];
                for (k, l) in lanes.iter_mut().enumerate().take(4) { *l = v[k].to_bits(); }
            }
            Io::FrontFacing => lanes[0] = frag.front as u32,
            Io::PointCoord => { lanes[0] = frag.point[0].to_bits(); if lanes.len() > 1 { lanes[1] = frag.point[1].to_bits(); } }
            _ => {}
        }
    }

    #[inline(always)]
    fn result(&self, out: impl Fn(u32) -> u32) -> ([f32; 4], Option<f32>) {
        let c = match self.prog.color {
            Some((o, n)) => {
                let mut c = [0f32, 0.0, 0.0, 1.0];
                for k in 0..(n as usize).min(4) { c[k] = f32::from_bits(out(o + k as u32)); }
                c
            }
            None => [0.0; 4],
        };
        let z = self.prog.frag_depth.map(|o| f32::from_bits(out(o)).clamp(0.0, 1.0));
        (c, z)
    }

    #[inline(always)]
    fn apply_op(op: FsInputOp, wm: &mut exec::WideMachine, fr: &[Frag], vary: &[f32], base: usize, stride: usize) {
        let fr_len = fr.len();
        match op {
            FsInputOp::Varying { reg_off, vary_at, count } => {
                let va = vary_at as usize;
                let cnt = count as usize;
                if fr_len > 0 && (base + fr_len - 1) * stride + va + cnt <= vary.len() {
                    for k in 0..cnt {
                        let row = wm.reg(reg_off + k as u32);
                        let mut idx = base * stride + va + k;
                        for v in row.iter_mut().take(fr_len) {
                            *v = vary[idx].to_bits();
                            idx += stride;
                        }
                    }
                } else {
                    for k in 0..cnt {
                        let row = wm.reg(reg_off + k as u32);
                        for (l, v) in row.iter_mut().enumerate().take(fr_len) {
                            *v = vary.get((base + l) * stride + va + k).copied().unwrap_or(0.0).to_bits();
                        }
                    }
                }
            }
            FsInputOp::Position { reg_off, count } => {
                if count >= 1 {
                    let row = wm.reg(reg_off);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.x.to_bits(); }
                }
                if count >= 2 {
                    let row = wm.reg(reg_off + 1);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.y.to_bits(); }
                }
                if count >= 3 {
                    let row = wm.reg(reg_off + 2);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.z.to_bits(); }
                }
                if count >= 4 {
                    let row = wm.reg(reg_off + 3);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.inv_w.to_bits(); }
                }
            }
            FsInputOp::FrontFacing { reg_off } => {
                let row = wm.reg(reg_off);
                for (l, f) in fr.iter().enumerate() { row[l] = f.front as u32; }
            }
            FsInputOp::PointCoord { reg_off, count } => {
                if count >= 1 {
                    let row = wm.reg(reg_off);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.point[0].to_bits(); }
                }
                if count >= 2 {
                    let row = wm.reg(reg_off + 1);
                    for (l, f) in fr.iter().enumerate() { row[l] = f.point[1].to_bits(); }
                }
            }
        }
    }
}

impl Shade for FragShader<'_> {
    fn writes_depth(&self) -> bool { self.prog.frag_depth.is_some() }
    fn batch(&self) -> usize { exec::WIDE }
    fn quads(&self) -> bool { self.quads }
    fn shade(&mut self, frag: &Frag, vary: &[f32]) -> Option<([f32; 4], Option<f32>)> {
        let plan = self.plan;
        let ok = self.prog.fs.run(self.m, &self.prog.fs_uniforms, self.tex, &mut |io, lanes| Self::fill(plan, frag, vary, io, lanes));
        if !ok { return None; }
        let out = &self.m.out;
        Some(self.result(|k| out[k as usize]))
    }
    fn shade_many(&mut self, frags: &[Frag], vary: &[f32], stride: usize, out: &mut [Option<([f32; 4], Option<f32>)>]) {
        let wm = self.wide.get_or_insert_with(|| self.prog.fs.wide_machine());
        wm.quads = self.quads;
        let fs = &self.prog.fs;
        let ops_inline = &self.plan.ops_inline[..self.plan.ops_len];
        let ops_extra = &self.plan.ops_extra;
        let color_out = self.prog.color;
        let depth_out = self.prog.frag_depth;
        for (b, (fr, o)) in frags.chunks(exec::WIDE).zip(out.chunks_mut(exec::WIDE)).enumerate() {
            let base = b * exec::WIDE;
            for &op in ops_inline {
                Self::apply_op(op, wm, fr, vary, base, stride);
            }
            for &op in ops_extra {
                Self::apply_op(op, wm, fr, vary, base, stride);
            }
            let live = fs.run_rows(wm, fr.len(), &self.prog.fs_uniforms, self.tex);
            for (l, slot) in o.iter_mut().enumerate() {
                *slot = if (live >> l) & 1 != 0 {
                    let c = match color_out {
                        Some((co, cn)) => {
                            let mut c = [0f32, 0.0, 0.0, 1.0];
                            for k in 0..(cn as usize).min(4) { c[k] = f32::from_bits(wm.out(l, co + k as u32)); }
                            c
                        }
                        None => [0.0; 4],
                    };
                    let z = depth_out.map(|doff| f32::from_bits(wm.out(l, doff)).clamp(0.0, 1.0));
                    Some((c, z))
                } else {
                    None
                };
            }
        }
    }
}
