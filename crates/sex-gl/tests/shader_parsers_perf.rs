// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and release performance benchmarks for
//! `sex_gl::webgl2_glsl300` and `sex_gl::wgsl_webgpu_render`.

use core::hint::black_box;
use std::time::Instant;

use sex_gl::webgl2_glsl300 as gl2;
use sex_gl::wgsl_webgpu_render as wgpu;

// ============================================================================
// Realistic Complex Shaders (PBR + Deferred + Compute + Comments/Preprocessor)
// ============================================================================

const COMPLEX_GLSL_VERT: &str = r#"
// Three.js-style PBR vertex shader with comments, defines, and multiple UBOs
/* Multi-line header comment
   containing { fake braces } and // nested slashes */
#version 300 es // version trailing comment
#define MAX_LIGHTS 4
#ifdef USE_SKINNING
#define HAS_SKIN 1
#endif

precision highp float;
precision highp int;
precision lowp sampler2D;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aTangent;
layout(location = 3) in vec2 aUv;
layout(location = 4) in vec2 aUv2;
layout(location = 5) in vec4 aColor;
layout(location = 6) in mat4 aInstanceMatrix;

// Camera & frame uniforms
layout(std140, binding = 0) uniform CameraBlock {
    mat4 viewMatrix;
    mat4 projMatrix;
    mat4 viewProjMatrix;
    vec3 cameraPos;
    float time;
    vec2 resolution;
    float nearPlane;
    float farPlane;
} uCamera;

/* Material uniform block with std140 alignment torture */
layout(std140, binding = 1) uniform MaterialBlock {
    vec4 baseColorFactor;
    vec3 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    vec3 sheenColor;
    float clearcoat;
    float cascadeSplits[4];
    mat3 normalMatrix;
} uMaterial;

uniform mat4 uModel;
uniform highp vec4 uMorphWeights[4];
uniform sampler2D uHeightMap;

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vTangent;
out vec2 vUv;
centroid out vec2 vUv2;
flat out int vMaterialId;

void main() {
    // Transform vertex position
    vec4 localPos = vec4(aPosition, 1.0);
    /* Sample displacement */
    vec4 disp = textureLod(uHeightMap, aUv, 0.0);
    vec4 world = uModel * localPos;
    vWorldPos = world.xyz + disp.xyz;
    vNormal = aNormal;
    vTangent = aTangent;
    vUv = aUv;
    vUv2 = aUv2;
    vMaterialId = 1;
    gl_Position = uCamera.viewProjMatrix * world;
}
"#;

const COMPLEX_GLSL_FRAG: &str = r#"
// Three.js-style PBR + MRT fragment shader
#version 300 es
#define PI 3.14159265359
precision highp float;
precision highp int;

layout(std140, binding = 0) uniform CameraBlock {
    mat4 viewMatrix;
    mat4 projMatrix;
    mat4 viewProjMatrix;
    vec3 cameraPos;
    float time;
    vec2 resolution;
    float nearPlane;
    float farPlane;
} uCamera;

layout(std140, binding = 1) uniform MaterialBlock {
    vec4 baseColorFactor;
    vec3 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    vec3 sheenColor;
    float clearcoat;
    float cascadeSplits[4];
    mat3 normalMatrix;
} uMaterial;

uniform sampler2D uAlbedoMap;
uniform sampler2D uMetallicRoughnessMap;
uniform sampler2D uNormalMap;
uniform samplerCube uEnvMap;
uniform sampler3D uColorLut;
uniform sampler2DArray uShadowCascades;
uniform sampler2DShadow uShadowCompare;
uniform float uAlphaCutoff;

in vec3 vWorldPos;
in vec3 vNormal;
in vec4 vTangent;
in vec2 vUv;
centroid in vec2 vUv2;
flat in int vMaterialId;

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragNormal;
layout(location = 2) out vec4 fragEmissive;

void main() {
    vec4 albedo = texture(uAlbedoMap, vUv) * uMaterial.baseColorFactor;
    if (albedo.a < uAlphaCutoff) { discard; }
    vec4 mr = texture(uMetallicRoughnessMap, vUv);
    vec4 nrm = texture(uNormalMap, vUv);
    vec4 env = textureLod(uEnvMap, vNormal, mr.g * 7.0);
    vec4 lut = texelFetch(uColorLut, ivec3(0, 0, 0), 0);
    vec4 shd = texture(uShadowCascades, vec3(vUv2, 0.0));
    /* Write MRT targets */
    fragColor = albedo + env * shd + lut;
    fragNormal = vec4(nrm.xyz, 1.0);
    fragEmissive = vec4(uMaterial.emissiveFactor, 1.0);
}
"#;

const CLEAN_GLSL_VERT: &str = "#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(std140, binding = 0) uniform SceneUbo {
    mat4 viewProj;
    vec3 eye;
    float pad0;
    vec4 frustumPlanes[6];
} uScene;
uniform mat4 uModel;
out vec3 vNormal;
out vec2 vUv;
void main() {
    vNormal = aNormal;
    vUv = aUv;
    gl_Position = uScene.viewProj * uModel * vec4(aPos, 1.0);
}
";

const COMPLEX_PBR_WGSL: &str = r#"
// Full WebGPU PBR shader with nested structs, helper functions, and nested comments
/* Outer comment /* inner nested comment */ back to outer */
const PI: f32 = 3.14159265;
override SHADOW_BIAS: f32 = 0.0005;
alias Vec3f = vec3<f32>;

struct CameraUniform {
    view_matrix: mat4x4<f32>,
    proj_matrix: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    exposure: f32,
    viewport: vec2<f32>,
    near_plane: f32,
    far_plane: f32,
};

struct Light {
    position: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    range: f32,
    direction: vec3<f32>,
    cone_cos: f32,
};

struct MaterialParams {
    base_color: vec4<f32>,
    emissive: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32,
    @align(16) sheen_tint: vec3<f32>,
    @size(16) flags: u32,
};

struct SceneBlock {
    camera: CameraUniform,
    material: MaterialParams,
    cascade_splits: array<f32, 4>,
    light_count: u32,
    lights: array<Light>,
};

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct FragOutput {
    @location(0) color: vec4<f32>,
    @location(1) normal_out: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> scene: SceneBlock;
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var normal_tex: texture_2d<f32>;
@group(1) @binding(2) var env_cube: texture_cube<f32>;
@group(1) @binding(3) var shadow_depth: texture_depth_2d;
@group(1) @binding(4) var linear_sampler: sampler;
@group(1) @binding(5) var shadow_sampler: sampler_comparison;

var<private> g_scratch: vec4<f32>;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    let gv = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let gl = n_dot_l / (n_dot_l * (1.0 - k) + k);
    return gv * gl;
}

@vertex
fn vs_main(in: VertexInput, @location(4) instance_offset: vec4<f32>) -> VertexOutput {
    var out: VertexOutput;
    let world = vec4<f32>(in.position + instance_offset.xyz, 1.0);
    out.clip_pos = camera.view_proj * world;
    out.world_pos = world.xyz;
    out.world_normal = in.normal;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragOutput {
    /* nested /* comment with 0x1A and 42u */ */
    var out: FragOutput;
    let n = normalize(in.world_normal);
    let v = normalize(camera.camera_pos - in.world_pos);
    let f0 = vec3<f32>(0.04, 0.04, 0.04);
    let fresnel = fresnel_schlick(max(dot(n, v), 0.0), f0);
    let ndf = distribution_ggx(0.75, 0.35);
    let vis = geometry_smith(0.5, 0.5, 0.35);
    out.color = vec4<f32>(fresnel * ndf * vis, 1.0);
    out.normal_out = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    return out;
}
"#;

const COMPLEX_COMPUTE_WGSL: &str = r#"
struct Particle {
    pos: vec3<f32>,
    mass: f32,
    vel: vec3<f32>,
    life: f32,
    color: vec4<f16>,
    flags: u32,
};

struct GridHeader {
    cell_size: f32,
    origin: vec3<f32>,
    dims: vec3<u32>,
    count: atomic<u32>,
};

struct SimParams {
    dt: f32,
    gravity: vec3<f32>,
    damping: f32,
    max_particles: u32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> src_particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst_particles: array<Particle>;
@group(0) @binding(3) var<storage, read_write> grid: GridHeader;

var<workgroup> shared_tiles: array<vec4<f32>, 64>;

fn integrate(p: Particle, dt: f32) -> Particle {
    var next = p;
    next.vel = p.vel + params.gravity * dt;
    next.pos = p.pos + next.vel * dt;
    next.life = p.life - dt;
    return next;
}

@compute @workgroup_size(16, 16, 1,)
fn cs_simulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 0x10u;
    if (idx >= params.max_particles) { return; }
    let p = src_particles[idx];
    dst_particles[idx] = integrate(p, params.dt);
}
"#;

// ============================================================================
// 1. GLSL 3.00 Parity & Adversarial Edge-Case Tests
// ============================================================================

#[test]
fn glsl300_complex_pbr_parse_layout_and_link_parity() {
    let vs = gl2::parse_glsl300(COMPLEX_GLSL_VERT, gl2::ShaderStage::Vertex).expect("vs parse");
    let fs = gl2::parse_glsl300(COMPLEX_GLSL_FRAG, gl2::ShaderStage::Fragment).expect("fs parse");

    assert_eq!(vs.version, 300);
    assert_eq!(vs.default_float_precision, Some(gl2::PrecisionQualifier::Highp));
    assert_eq!(vs.default_int_precision, Some(gl2::PrecisionQualifier::Highp));
    assert_eq!(vs.inputs.len(), 7);
    assert_eq!(vs.inputs[6].ty, gl2::GlslType::Mat4);
    assert_eq!(vs.inputs[6].location, Some(6));
    assert_eq!(vs.outputs.len(), 6);
    assert_eq!(vs.outputs[4].interpolation, gl2::InterpolationQualifier::Centroid);
    assert_eq!(vs.outputs[5].interpolation, gl2::InterpolationQualifier::Flat);
    assert_eq!(vs.uniforms.len(), 2);
    assert_eq!(vs.uniforms[1].name, "uMorphWeights");
    assert_eq!(vs.uniforms[1].array_len, Some(4));
    assert_eq!(vs.uniforms[1].precision, Some(gl2::PrecisionQualifier::Highp));
    assert_eq!(vs.samplers.len(), 1);
    assert_eq!(vs.uniform_blocks.len(), 2);

    // Exact std140 layout verification for CameraBlock & MaterialBlock
    let cam = vs.find_uniform_block("CameraBlock").unwrap();
    assert_eq!(cam.binding, Some(0));
    assert_eq!(cam.instance_name.as_deref(), Some("uCamera"));
    assert_eq!(cam.field("viewMatrix").unwrap().offset, 0);
    assert_eq!(cam.field("projMatrix").unwrap().offset, 64);
    assert_eq!(cam.field("viewProjMatrix").unwrap().offset, 128);
    assert_eq!(cam.field("cameraPos").unwrap().offset, 192);
    assert_eq!(cam.field("cameraPos").unwrap().size, 12);
    assert_eq!(cam.field("time").unwrap().offset, 204);
    assert_eq!(cam.field("resolution").unwrap().offset, 208);
    assert_eq!(cam.field("nearPlane").unwrap().offset, 216);
    assert_eq!(cam.field("farPlane").unwrap().offset, 220);
    assert_eq!(cam.byte_size, 224);

    let mat = vs.find_uniform_block("MaterialBlock").unwrap();
    assert_eq!(mat.binding, Some(1));
    assert_eq!(mat.field("baseColorFactor").unwrap().offset, 0);
    assert_eq!(mat.field("emissiveFactor").unwrap().offset, 16);
    assert_eq!(mat.field("metallicFactor").unwrap().offset, 28);
    assert_eq!(mat.field("roughnessFactor").unwrap().offset, 32);
    assert_eq!(mat.field("sheenColor").unwrap().offset, 48);
    assert_eq!(mat.field("clearcoat").unwrap().offset, 60);
    let splits = mat.field("cascadeSplits").unwrap();
    assert_eq!((splits.offset, splits.array_stride, splits.size), (64, 16, 64));
    let nmat = mat.field("normalMatrix").unwrap();
    assert_eq!((nmat.offset, nmat.size, nmat.matrix_stride), (128, 48, 16));
    assert_eq!(mat.byte_size, 176);

    // IR verification
    assert!(vs.ir_ops.contains(&gl2::IrOp::WriteBuiltinPosition));
    assert!(vs.ir_ops.contains(&gl2::IrOp::SampleTexture { sampler: "uHeightMap".into() }));
    assert!(vs.ir_ops.contains(&gl2::IrOp::WriteOutput { name: "vWorldPos".into() }));
    assert!(vs.ir_ops.contains(&gl2::IrOp::WriteOutput { name: "vMaterialId".into() }));

    assert_eq!(fs.samplers.len(), 7);
    assert_eq!(fs.outputs.len(), 3);
    assert!(fs.ir_ops.contains(&gl2::IrOp::Discard));
    assert!(fs.ir_ops.contains(&gl2::IrOp::SampleTexture { sampler: "uAlbedoMap".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::SampleTexture { sampler: "uEnvMap".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::SampleTexture { sampler: "uColorLut".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::SampleTexture { sampler: "uShadowCascades".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::WriteOutput { name: "fragColor".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::WriteOutput { name: "fragNormal".into() }));
    assert!(fs.ir_ops.contains(&gl2::IrOp::WriteOutput { name: "fragEmissive".into() }));

    let linked = gl2::link_program(&vs, &fs).expect("link pbr");
    assert_eq!(linked.varyings.len(), 6);
    assert_eq!(linked.uniform_blocks.len(), 2);
    assert_eq!(linked.samplers.len(), 8);
    assert_eq!(linked.fragment_outputs.len(), 3);
}

#[test]
fn glsl300_adversarial_edge_cases() {
    // Empty and comment-only inputs
    assert_eq!(
        gl2::parse_glsl300("", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::MissingVersionDirective)
    );
    assert_eq!(
        gl2::parse_glsl300("   \n// just comment\n/* block */\n", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::MissingVersionDirective)
    );

    // UTF-8 inside comments + comments before #version + inline comments in layout/decl
    let utf8_and_inline = r#"
        /* café 日本語 🚀 */
        // comment with { and ;
        /* inline */ #version 300 /* mid */ es // end
        precision highp float;
        layout(/* c */ location = 0 /* c2 */) in /* t */ vec3 aPos;
        layout(std140, binding = 2) uniform /* c */ U {
            highp float a, b[2];
            vec3 c;
        } /* inst */ uInst;
        out vec3 vPos;
        void main() {
            /* discard; fake */
            // vPos = aPos;
            vPos = aPos;
            gl_Position = vec4(vPos, 1.0);
        }
    "#;
    let sh = gl2::parse_glsl300(utf8_and_inline, gl2::ShaderStage::Vertex).expect("utf8 + inline comments");
    assert_eq!(sh.inputs.len(), 1);
    assert_eq!(sh.inputs[0].name, "aPos");
    assert_eq!(sh.inputs[0].location, Some(0));
    let u = sh.find_uniform_block("U").unwrap();
    assert_eq!(u.binding, Some(2));
    assert_eq!(u.instance_name.as_deref(), Some("uInst"));
    assert_eq!(u.fields.len(), 3);
    assert_eq!(u.field("a").unwrap().offset, 0);
    assert_eq!(u.field("b").unwrap().offset, 16);
    assert_eq!(u.field("b").unwrap().size, 32);
    assert_eq!(u.field("c").unwrap().offset, 48);
    assert_eq!(u.byte_size, 64);
    assert!(!sh.ir_ops.contains(&gl2::IrOp::Discard));
    assert_eq!(
        sh.ir_ops.iter().filter(|op| matches!(op, gl2::IrOp::WriteOutput { name } if name == "vPos")).count(),
        1
    );

    // Duplicate location (low and high >= 64)
    assert_eq!(
        gl2::parse_glsl300(
            "#version 300 es\nlayout(location=3) in vec3 a;\nlayout(location=3) in vec3 b;\nvoid main(){}",
            gl2::ShaderStage::Vertex,
        ),
        Err(gl2::GlslError::DuplicateLocation { stage: gl2::ShaderStage::Vertex, is_output: false, location: 3 })
    );
    assert_eq!(
        gl2::parse_glsl300(
            "#version 300 es\nprecision highp float;\nlayout(location=70) out vec4 a;\nlayout(location=70) out vec4 b;\nvoid main(){}",
            gl2::ShaderStage::Fragment,
        ),
        Err(gl2::GlslError::DuplicateLocation { stage: gl2::ShaderStage::Fragment, is_output: true, location: 70 })
    );

    // Unterminated block comment does not panic and returns SyntaxError
    let unterm_comment = "#version 300 es\nvoid main() { gl_Position = vec4(0.0); } /* unterminated";
    assert!(matches!(
        gl2::parse_glsl300(unterm_comment, gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::SyntaxError(_))
    ));

    // Unmatched '{', missing ';' after UBO, unterminated decl, missing main
    assert!(matches!(
        gl2::parse_glsl300("#version 300 es\nvoid main() { gl_Position = vec4(0.0);", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::SyntaxError(_))
    ));
    assert!(matches!(
        gl2::parse_glsl300("#version 300 es\nlayout(std140) uniform B { float x; }", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::SyntaxError(_))
    ));
    assert!(matches!(
        gl2::parse_glsl300("#version 300 es\nuniform vec4 dangling", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::SyntaxError(_))
    ));
    assert_eq!(
        gl2::parse_glsl300("#version 300 es\nuniform vec4 x;", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::MissingMainFunction)
    );

    // Zero-length array & empty uniform block
    assert_eq!(
        gl2::parse_glsl300("#version 300 es\nuniform float a[0];\nvoid main(){}", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::ZeroLengthArray { name: "a".into() })
    );
    assert_eq!(
        gl2::parse_glsl300("#version 300 es\nlayout(std140) uniform Empty {};\nvoid main(){}", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::EmptyUniformBlock { name: "Empty".into() })
    );

    // Invalid layout & precision directives
    assert!(matches!(
        gl2::parse_glsl300("#version 300 es\nprecision superp float;\nvoid main(){}", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::InvalidPrecisionDirective(_))
    ));
    assert!(matches!(
        gl2::parse_glsl300("#version 300 es\nlayout(location = nope) in vec3 p;\nvoid main(){}", gl2::ShaderStage::Vertex),
        Err(gl2::GlslError::InvalidLayoutQualifier(_))
    ));

    // Opaque vs syntax error order inside uniform block: parse_block_fields runs before Std140Block::compute
    assert_eq!(
        gl2::parse_glsl300(
            "#version 300 es\nlayout(std140) uniform B { sampler2D s; float z[0]; };\nvoid main(){}",
            gl2::ShaderStage::Vertex,
        ),
        Err(gl2::GlslError::ZeroLengthArray { name: "z".into() })
    );

    // Multi-line comment spanning out of a #define line
    let pp_comment = "#version 300 es\n#define X /* start\nend */ uniform float uVal;\nvoid main(){}";
    let sh_pp = gl2::parse_glsl300(pp_comment, gl2::ShaderStage::Vertex).expect("pp comment");
    assert_eq!(sh_pp.uniforms.len(), 1);
    assert_eq!(sh_pp.uniforms[0].name, "uVal");

    // Linker auto-assigning attribute locations skipping occupied ones
    let vs = gl2::parse_glsl300(
        "#version 300 es\nlayout(location = 0) in vec3 a;\nin vec2 b;\nlayout(location = 1) in vec4 c;\nin float d;\nvoid main(){}",
        gl2::ShaderStage::Vertex,
    ).unwrap();
    let fs = gl2::parse_glsl300(
        "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main(){ o = vec4(1.0); }",
        gl2::ShaderStage::Fragment,
    ).unwrap();
    let linked = gl2::link_program(&vs, &fs).unwrap();
    assert_eq!(linked.attributes[0].location, Some(0));
    assert_eq!(linked.attributes[1].location, Some(2));
    assert_eq!(linked.attributes[2].location, Some(1));
    assert_eq!(linked.attributes[3].location, Some(3));
}

// ============================================================================
// 2. WGSL & WebGPU Parity & Adversarial Edge-Case Tests
// ============================================================================

#[test]
fn wgsl_complex_pbr_and_compute_layout_parity() {
    let pbr = wgpu::parse_wgsl(COMPLEX_PBR_WGSL).expect("pbr wgsl");
    assert_eq!(pbr.structs.len(), 7);
    assert_eq!(pbr.bindings.len(), 8);
    assert_eq!(pbr.entry_points.len(), 2);

    // CameraUniform: 3*mat4(192) + vec3(192..204) + f32(204..208) + vec2(208..216) + 2*f32(216..224)
    let cam = pbr.struct_layout("CameraUniform").unwrap();
    assert_eq!((cam.align, cam.size, cam.has_runtime_sized_array), (16, 224, false));
    assert_eq!(cam.fields[3].offset, 192);
    assert_eq!(cam.fields[4].offset, 204);

    // MaterialParams with @align(16) and @size(16)
    let mat = pbr.struct_layout("MaterialParams").unwrap();
    assert_eq!(mat.fields[0].offset, 0);  // vec4
    assert_eq!(mat.fields[1].offset, 16); // vec3
    assert_eq!(mat.fields[2].offset, 28); // f32
    assert_eq!(mat.fields[3].offset, 32); // f32
    assert_eq!(mat.fields[4].offset, 36); // f32
    assert_eq!(mat.fields[5].offset, 48); // @align(16) vec3
    assert_eq!(mat.fields[6].offset, 60); // @size(16) u32 (align 4 -> packs at 60, size 16 -> end 76)
    assert_eq!(mat.fields[6].size, 16);
    assert_eq!((mat.align, mat.size), (16, 80));

    // SceneBlock: Camera(0..224) + Material(224..304) + array<f32,4>(304..320) + u32(320..324) + array<Light>(align 16 -> 336, runtime)
    let scene = pbr.struct_layout("SceneBlock").unwrap();
    assert!(scene.has_runtime_sized_array);
    assert_eq!(scene.fields[0].offset, 0);
    assert_eq!(scene.fields[1].offset, 224);
    assert_eq!(scene.fields[2].offset, 304);
    assert_eq!(scene.fields[3].offset, 320);
    assert_eq!(scene.fields[4].offset, 336);
    assert_eq!((scene.align, scene.size), (16, 336));

    // Entry point locations (struct fields + direct param)
    let vs = pbr.find_entry_point("vs_main", wgpu::ShaderStage::Vertex).unwrap();
    assert_eq!(vs.input_locations, vec![0, 1, 2, 3, 4]);
    assert_eq!(vs.output_locations, vec![0, 1, 2]);
    let fs = pbr.find_entry_point("fs_main", wgpu::ShaderStage::Fragment).unwrap();
    assert_eq!(fs.input_locations, vec![0, 1, 2]);
    assert_eq!(fs.output_locations, vec![0, 1]);

    // Compute shader with f16, atomic, trailing comma in @workgroup_size(16, 16, 1,)
    let cs = wgpu::parse_wgsl(COMPLEX_COMPUTE_WGSL).expect("compute wgsl");
    assert_eq!(cs.structs.len(), 3);
    assert_eq!(cs.bindings.len(), 4);
    let ep = cs.find_entry_point("cs_simulate", wgpu::ShaderStage::Compute).unwrap();
    assert_eq!(ep.workgroup_size, Some([16, 16, 1]));

    let particle = cs.struct_layout("Particle").unwrap();
    // pos(0..12), mass(12..16), vel(16..28), life(28..32), vec4<f16>(align 8, size 8 -> 32..40), flags(40..44) => size 48
    assert_eq!(particle.fields[4].offset, 32);
    assert_eq!((particle.fields[4].align, particle.fields[4].size), (8, 8));
    assert_eq!(particle.fields[5].offset, 40);
    assert_eq!((particle.align, particle.size), (16, 48));

    let grid = cs.struct_layout("GridHeader").unwrap();
    assert_eq!(grid.fields[0].offset, 0);
    assert_eq!(grid.fields[1].offset, 16);
    assert_eq!(grid.fields[2].offset, 32);
    assert_eq!(grid.fields[3].offset, 44);
    assert_eq!((grid.align, grid.size), (16, 48));
}

#[test]
fn wgsl_adversarial_edge_cases() {
    // Empty and comment-only modules
    let empty = wgpu::parse_wgsl("").expect("empty wgsl");
    assert!(empty.structs.is_empty() && empty.bindings.is_empty() && empty.entry_points.is_empty());
    let comments_only = wgpu::parse_wgsl("// line\n/* outer /* inner café 🚀 */ outer */\n").expect("comments only");
    assert!(comments_only.structs.is_empty());

    // Unterminated nested comment & unmatched brace
    assert_eq!(wgpu::parse_wgsl("/* outer /* inner */"), Err(wgpu::WgslError::UnexpectedEof));
    assert_eq!(wgpu::parse_wgsl("@vertex fn vs() { let x = 1;"), Err(wgpu::WgslError::UnexpectedEof));
    assert_eq!(wgpu::parse_wgsl("@vertex fn vs("), Err(wgpu::WgslError::UnexpectedEof));
    assert_eq!(wgpu::parse_wgsl("struct S { a: f32,"), Err(wgpu::WgslError::UnexpectedEof));

    // Non-ASCII character outside comment -> UnexpectedChar
    assert!(matches!(
        wgpu::parse_wgsl("struct S { a: f32 }; \u{00E9}"),
        Err(wgpu::WgslError::UnexpectedChar { .. })
    ));

    // Invalid integer literals (hex empty, decimal overflow)
    assert!(matches!(
        wgpu::parse_wgsl("@group(0x) @binding(0) var<uniform> u: f32;"),
        Err(wgpu::WgslError::InvalidInteger(_))
    ));
    assert!(matches!(
        wgpu::parse_wgsl("@group(99999999999999) @binding(0) var<uniform> u: f32;"),
        Err(wgpu::WgslError::InvalidInteger(_))
    ));

    // Duplicate bindings (both in bitmask range and high indices >= 64)
    assert_eq!(
        wgpu::parse_wgsl("@group(3) @binding(63) var<uniform> a: f32; @group(3) @binding(63) var<uniform> b: f32;"),
        Err(wgpu::WgslError::DuplicateBinding { group: 3, binding: 63 })
    );
    assert_eq!(
        wgpu::parse_wgsl("@group(5) @binding(100) var<uniform> a: f32; @group(5) @binding(100) var<uniform> b: f32;"),
        Err(wgpu::WgslError::DuplicateBinding { group: 5, binding: 100 })
    );

    // Duplicate struct, duplicate entry point, unknown type
    assert_eq!(
        wgpu::parse_wgsl("struct A { x: f32 }; struct A { y: f32 };"),
        Err(wgpu::WgslError::DuplicateStruct("A".into()))
    );
    assert_eq!(
        wgpu::parse_wgsl("@vertex fn main() {} @fragment fn main() {}"),
        Err(wgpu::WgslError::DuplicateEntryPoint("main".into()))
    );
    assert_eq!(
        wgpu::parse_wgsl("struct A { x: MissingType };"),
        Err(wgpu::WgslError::UnknownType("MissingType".into()))
    );

    // Workgroup validation: missing, non-compute, z > 64, 1-arg / 2-arg forms
    assert_eq!(
        wgpu::parse_wgsl("@compute fn cs() {}"),
        Err(wgpu::WgslError::MissingWorkgroupSize("cs".into()))
    );
    assert_eq!(
        wgpu::parse_wgsl("@vertex @workgroup_size(1) fn vs() {}"),
        Err(wgpu::WgslError::WorkgroupSizeOnNonCompute("vs".into()))
    );
    assert!(matches!(
        wgpu::parse_wgsl("@compute @workgroup_size(1, 1, 65) fn cs() {}"),
        Err(wgpu::WgslError::WorkgroupLimitExceeded { z: 65, .. })
    ));
    let wg1 = wgpu::parse_wgsl("@compute @workgroup_size(64) fn cs1() {} @compute @workgroup_size(8, 4) fn cs2() {}").unwrap();
    assert_eq!(wg1.entry_points[0].workgroup_size, Some([64, 1, 1]));
    assert_eq!(wg1.entry_points[1].workgroup_size, Some([8, 4, 1]));

    // Runtime array not last & layout overflow
    assert!(matches!(
        wgpu::parse_wgsl("struct Bad { a: array<f32>, b: f32 };"),
        Err(wgpu::WgslError::RuntimeArrayNotLast { .. })
    ));
    assert!(matches!(
        wgpu::parse_wgsl("struct Huge { a: array<vec4<f32>, 300000000> };"),
        Err(wgpu::WgslError::LayoutOverflow(_))
    ));
}

#[test]
fn webgpu_device_validation_and_negative_base_vertex() {
    let mut dev = wgpu::GpuDevice::new();
    let pbr_mod = dev.create_shader_module(COMPLEX_PBR_WGSL).unwrap();
    let cs_mod = dev.create_shader_module(COMPLEX_COMPUTE_WGSL).unwrap();

    let bgl0 = dev.create_bind_group_layout("g0", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 224 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: true }, min_binding_size: 336 },
    ]).unwrap();
    let bgl1 = dev.create_bind_group_layout("g1", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Texture2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Texture2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::TextureCube, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::TextureDepth2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Sampler, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Sampler, min_binding_size: 0 },
    ]).unwrap();

    // Duplicate binding in layout rejected (both low and >= 64)
    assert!(matches!(
        dev.create_bind_group_layout("dup", vec![
            wgpu::GpuBindGroupLayoutEntry { binding: 70, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 0 },
            wgpu::GpuBindGroupLayoutEntry { binding: 70, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 0 },
        ]),
        Err(wgpu::GpuError::BindGroupLayoutMismatch { binding: 70, .. })
    ));

    let cam_buf = dev.create_buffer("cam", 256, wgpu::BufferUsage::UNIFORM);
    let scene_buf = dev.create_buffer("scene", 1024, wgpu::BufferUsage::STORAGE);
    let tex_c = dev.create_texture(wgpu::GpuTextureDescriptor { label: "c".into(), width: 256, height: 256, format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1 }).unwrap();
    let tex_d = dev.create_texture(wgpu::GpuTextureDescriptor { label: "d".into(), width: 256, height: 256, format: wgpu::TextureFormat::Depth32Float, sample_count: 1 }).unwrap();
    let samp = dev.create_sampler("s");

    let bg0 = dev.create_bind_group(bgl0, vec![
        wgpu::GpuBindGroupEntry { binding: 0, resource: wgpu::GpuBindingResource::Buffer { buffer_id: cam_buf, offset: 0, size: 224 } },
        wgpu::GpuBindGroupEntry { binding: 1, resource: wgpu::GpuBindingResource::Buffer { buffer_id: scene_buf, offset: 0, size: 512 } },
    ]).unwrap();
    let bg1 = dev.create_bind_group(bgl1, vec![
        wgpu::GpuBindGroupEntry { binding: 0, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 1, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 2, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 3, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_d } },
        wgpu::GpuBindGroupEntry { binding: 4, resource: wgpu::GpuBindingResource::Sampler { sampler_id: samp } },
        wgpu::GpuBindGroupEntry { binding: 5, resource: wgpu::GpuBindingResource::Sampler { sampler_id: samp } },
    ]).unwrap();

    let pipe = dev.create_render_pipeline(wgpu::RenderPipelineDescriptor {
        label: "pbr".into(),
        bind_group_layouts: vec![bgl0, bgl1],
        vertex: wgpu::VertexState {
            module: pbr_mod,
            entry_point: "vs_main".into(),
            buffers: vec![wgpu::VertexBufferLayout {
                array_stride: 48,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: vec![
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 40, shader_location: 3 },
                ],
            }],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: pbr_mod,
            entry_point: "fs_main".into(),
            targets: vec![
                wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: 0xF },
                wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF },
            ],
        }),
    }).unwrap();

    let rt0 = dev.create_texture(wgpu::GpuTextureDescriptor { label: "rt0".into(), width: 256, height: 256, format: wgpu::TextureFormat::Rgba16Float, sample_count: 1 }).unwrap();
    let rt1 = dev.create_texture(wgpu::GpuTextureDescriptor { label: "rt1".into(), width: 256, height: 256, format: wgpu::TextureFormat::Rgba8Unorm, sample_count: 1 }).unwrap();
    let vb = dev.create_buffer("vb", 16 * 48, wgpu::BufferUsage::VERTEX);
    let ib_bytes: Vec<u8> = [2u16, 3, 4].iter().flat_map(|i| i.to_le_bytes()).collect();
    let ib = dev.create_buffer_with_data("ib", &ib_bytes, wgpu::BufferUsage::INDEX);

    // Valid negative base_vertex (-2 => indices 0, 1, 2)
    let mut enc = wgpu::GpuCommandEncoder::new("neg_base_ok");
    {
        let mut rp = enc.begin_render_pass(wgpu::RenderPassDescriptor {
            label: "rp".into(),
            color_attachments: vec![
                wgpu::RenderPassColorAttachment { texture_id: rt0, resolve_target: None, load_op: wgpu::LoadOp::Load, store_op: wgpu::StoreOp::Store },
                wgpu::RenderPassColorAttachment { texture_id: rt1, resolve_target: None, load_op: wgpu::LoadOp::Load, store_op: wgpu::StoreOp::Store },
            ],
            depth_stencil_attachment: None,
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, bg0);
        rp.set_bind_group(1, bg1);
        rp.set_vertex_buffer(0, vb, 0, None);
        rp.set_index_buffer(ib, wgpu::IndexFormat::Uint16, 0, None);
        rp.draw_indexed(3, 1, 0, -2, 0);
        rp.end();
    }
    let tel = dev.submit_and_execute(&enc.finish()).unwrap();
    assert_eq!((tel.draw_calls, tel.indexed_draw_calls, tel.primitives_assembled), (1, 1, 1));

    // Underflowing negative base_vertex (-3 => index -1) must error
    let mut enc_bad = wgpu::GpuCommandEncoder::new("neg_base_bad");
    {
        let mut rp = enc_bad.begin_render_pass(wgpu::RenderPassDescriptor {
            label: "rp".into(),
            color_attachments: vec![
                wgpu::RenderPassColorAttachment { texture_id: rt0, resolve_target: None, load_op: wgpu::LoadOp::Load, store_op: wgpu::StoreOp::Store },
                wgpu::RenderPassColorAttachment { texture_id: rt1, resolve_target: None, load_op: wgpu::LoadOp::Load, store_op: wgpu::StoreOp::Store },
            ],
            depth_stencil_attachment: None,
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, bg0);
        rp.set_bind_group(1, bg1);
        rp.set_vertex_buffer(0, vb, 0, None);
        rp.set_index_buffer(ib, wgpu::IndexFormat::Uint16, 0, None);
        rp.draw_indexed(3, 1, 0, -3, 0);
        rp.end();
    }
    assert!(matches!(dev.submit_and_execute(&enc_bad.finish()), Err(wgpu::GpuError::DrawOutOfBounds(_))));

    // Compute pipeline creation check
    let cs_bgl = dev.create_bind_group_layout("cs_g0", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: true }, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: false }, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: false }, min_binding_size: 48 },
    ]).unwrap();
    let _cs_pipe = dev.create_compute_pipeline(wgpu::ComputePipelineDescriptor {
        label: "sim".into(),
        bind_group_layouts: vec![cs_bgl],
        module: cs_mod,
        entry_point: "cs_simulate".into(),
    }).unwrap();
}

// ============================================================================
// 3. Matched-Load Release Benchmarks (`min / p50 / p99`, `black_box`)
// ============================================================================

fn bench_ns(name: &str, warmup: usize, samples: usize, batch: usize, mut f: impl FnMut() -> usize) {
    let mut sink = 0usize;
    for _ in 0..warmup {
        sink ^= f();
    }
    black_box(sink);

    let mut times_ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..batch {
            acc = acc.wrapping_add(f());
        }
        black_box(acc);
        let dt = t0.elapsed().as_nanos() as f64 / (batch as f64);
        times_ns.push(dt);
    }
    times_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = times_ns[0];
    let p50 = times_ns[samples / 2];
    let p99 = times_ns[(samples * 99) / 100];
    eprintln!("PERF {:<38} min={:8.1} ns  p50={:8.1} ns  p99={:8.1} ns", name, min, p50, p99);
}

#[test]
fn perf_shader_parsers_suite() {
    // 1. GLSL 3.00 complex PBR (comments + #define + 2 UBOs + MRT + link)
    bench_ns("glsl300_parse_link_pbr_complex", 100, 100, 40, || {
        let vs = gl2::parse_glsl300(black_box(COMPLEX_GLSL_VERT), gl2::ShaderStage::Vertex).unwrap();
        let fs = gl2::parse_glsl300(black_box(COMPLEX_GLSL_FRAG), gl2::ShaderStage::Fragment).unwrap();
        let linked = gl2::link_program(&vs, &fs).unwrap();
        linked.uniform_blocks.len() + linked.samplers.len() + linked.vertex_ir.len() + linked.fragment_ir.len()
    });

    // 2. GLSL 3.00 clean generated shader (no comments/preprocessor)
    bench_ns("glsl300_parse_clean_vert", 200, 100, 100, || {
        let vs = gl2::parse_glsl300(black_box(CLEAN_GLSL_VERT), gl2::ShaderStage::Vertex).unwrap();
        vs.inputs.len() + vs.uniform_blocks[0].byte_size + vs.ir_ops.len()
    });

    // 3. WebGL2 indexed draw validation (1500 uint16 indices + 2 UBOs)
    let mut gl = gl2::WebGl2Context::new();
    let vs_id = gl.create_shader(gl2::ShaderStage::Vertex);
    let fs_id = gl.create_shader(gl2::ShaderStage::Fragment);
    gl.compile_shader(vs_id, COMPLEX_GLSL_VERT).unwrap();
    gl.compile_shader(fs_id, COMPLEX_GLSL_FRAG).unwrap();
    let prog = gl.create_program();
    gl.attach_shader(prog, vs_id).unwrap();
    gl.attach_shader(prog, fs_id).unwrap();
    gl.link_program_id(prog).unwrap();
    gl.use_program(Some(prog)).unwrap();
    let ubo0 = gl.create_buffer();
    gl.bind_buffer(gl2::UNIFORM_BUFFER, Some(ubo0)).unwrap();
    gl.buffer_data_size(gl2::UNIFORM_BUFFER, 256).unwrap();
    gl.bind_buffer_base(gl2::UNIFORM_BUFFER, 0, Some(ubo0)).unwrap();
    let ubo1 = gl.create_buffer();
    gl.bind_buffer(gl2::UNIFORM_BUFFER, Some(ubo1)).unwrap();
    gl.buffer_data_size(gl2::UNIFORM_BUFFER, 256).unwrap();
    gl.bind_buffer_base(gl2::UNIFORM_BUFFER, 1, Some(ubo1)).unwrap();
    let vao = gl.create_vertex_array();
    gl.bind_vertex_array(Some(vao)).unwrap();
    let vbo = gl.create_buffer();
    gl.bind_buffer(gl2::ARRAY_BUFFER, Some(vbo)).unwrap();
    gl.buffer_data_size(gl2::ARRAY_BUFFER, 1024 * 16).unwrap();
    gl.enable_vertex_attrib_array(0).unwrap();
    gl.vertex_attrib_pointer(0, 3, gl2::FLOAT, false, 16, 0).unwrap();
    let ibo = gl.create_buffer();
    gl.bind_buffer(gl2::ELEMENT_ARRAY_BUFFER, Some(ibo)).unwrap();
    let indices: Vec<u8> = (0u16..1500).map(|i| i % 512).flat_map(|i| i.to_le_bytes()).collect();
    gl.buffer_data(gl2::ELEMENT_ARRAY_BUFFER, &indices).unwrap();

    bench_ns("webgl2_draw_elements_1500_idx", 200, 100, 100, || {
        let rep = gl.draw_elements_instanced(gl2::TRIANGLES, black_box(1500), gl2::UNSIGNED_SHORT, 0, 4).unwrap();
        rep.max_vertex_index as usize
    });

    // 4. WGSL parse complex PBR shader (nested structs, helpers, nested comments)
    bench_ns("wgsl_parse_pbr_complex", 100, 100, 40, || {
        let m = wgpu::parse_wgsl(black_box(COMPLEX_PBR_WGSL)).unwrap();
        m.structs.len() + m.bindings.len() + m.entry_points.len()
    });

    // 5. WGSL parse complex compute shader
    bench_ns("wgsl_parse_compute_complex", 100, 100, 60, || {
        let m = wgpu::parse_wgsl(black_box(COMPLEX_COMPUTE_WGSL)).unwrap();
        m.structs.len() + m.bindings.len() + m.entry_points.len()
    });

    // 6. WebGPU GpuDevice::submit_and_execute (multi-draw render pass + compute pass)
    let mut dev = wgpu::GpuDevice::new();
    let pbr_mod = dev.create_shader_module(COMPLEX_PBR_WGSL).unwrap();
    let cs_mod = dev.create_shader_module(COMPLEX_COMPUTE_WGSL).unwrap();
    let bgl0 = dev.create_bind_group_layout("g0", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 224 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: true }, min_binding_size: 336 },
    ]).unwrap();
    let bgl1 = dev.create_bind_group_layout("g1", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Texture2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Texture2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::TextureCube, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::TextureDepth2d, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Sampler, min_binding_size: 0 },
        wgpu::GpuBindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStageFlags::VERTEX_FRAGMENT, resource_type: wgpu::GpuBindingResourceType::Sampler, min_binding_size: 0 },
    ]).unwrap();
    let cs_bgl = dev.create_bind_group_layout("cs", vec![
        wgpu::GpuBindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::UniformBuffer, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: true }, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: false }, min_binding_size: 48 },
        wgpu::GpuBindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStageFlags::COMPUTE, resource_type: wgpu::GpuBindingResourceType::StorageBuffer { read_only: false }, min_binding_size: 48 },
    ]).unwrap();

    let cam_b = dev.create_buffer("cam", 256, wgpu::BufferUsage::UNIFORM);
    let scene_b = dev.create_buffer("scene", 1024, wgpu::BufferUsage::STORAGE);
    let p_in = dev.create_buffer("p_in", 4096, wgpu::BufferUsage::STORAGE);
    let p_out = dev.create_buffer("p_out", 4096, wgpu::BufferUsage::STORAGE);
    let grid_b = dev.create_buffer("grid", 256, wgpu::BufferUsage::STORAGE);
    let tex_c = dev.create_texture(wgpu::GpuTextureDescriptor { label: "c".into(), width: 512, height: 512, format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1 }).unwrap();
    let tex_d = dev.create_texture(wgpu::GpuTextureDescriptor { label: "d".into(), width: 512, height: 512, format: wgpu::TextureFormat::Depth32Float, sample_count: 1 }).unwrap();
    let rt0 = dev.create_texture(wgpu::GpuTextureDescriptor { label: "rt0".into(), width: 1280, height: 720, format: wgpu::TextureFormat::Rgba16Float, sample_count: 1 }).unwrap();
    let rt1 = dev.create_texture(wgpu::GpuTextureDescriptor { label: "rt1".into(), width: 1280, height: 720, format: wgpu::TextureFormat::Rgba8Unorm, sample_count: 1 }).unwrap();
    let samp = dev.create_sampler("s");

    let bg0 = dev.create_bind_group(bgl0, vec![
        wgpu::GpuBindGroupEntry { binding: 0, resource: wgpu::GpuBindingResource::Buffer { buffer_id: cam_b, offset: 0, size: 224 } },
        wgpu::GpuBindGroupEntry { binding: 1, resource: wgpu::GpuBindingResource::Buffer { buffer_id: scene_b, offset: 0, size: 512 } },
    ]).unwrap();
    let bg1 = dev.create_bind_group(bgl1, vec![
        wgpu::GpuBindGroupEntry { binding: 0, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 1, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 2, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_c } },
        wgpu::GpuBindGroupEntry { binding: 3, resource: wgpu::GpuBindingResource::TextureView { texture_id: tex_d } },
        wgpu::GpuBindGroupEntry { binding: 4, resource: wgpu::GpuBindingResource::Sampler { sampler_id: samp } },
        wgpu::GpuBindGroupEntry { binding: 5, resource: wgpu::GpuBindingResource::Sampler { sampler_id: samp } },
    ]).unwrap();
    let cs_bg = dev.create_bind_group(cs_bgl, vec![
        wgpu::GpuBindGroupEntry { binding: 0, resource: wgpu::GpuBindingResource::Buffer { buffer_id: cam_b, offset: 0, size: 64 } },
        wgpu::GpuBindGroupEntry { binding: 1, resource: wgpu::GpuBindingResource::Buffer { buffer_id: p_in, offset: 0, size: 4096 } },
        wgpu::GpuBindGroupEntry { binding: 2, resource: wgpu::GpuBindingResource::Buffer { buffer_id: p_out, offset: 0, size: 4096 } },
        wgpu::GpuBindGroupEntry { binding: 3, resource: wgpu::GpuBindingResource::Buffer { buffer_id: grid_b, offset: 0, size: 64 } },
    ]).unwrap();

    let rp_pipe = dev.create_render_pipeline(wgpu::RenderPipelineDescriptor {
        label: "pbr".into(),
        bind_group_layouts: vec![bgl0, bgl1],
        vertex: wgpu::VertexState {
            module: pbr_mod,
            entry_point: "vs_main".into(),
            buffers: vec![wgpu::VertexBufferLayout {
                array_stride: 48,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: vec![
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 40, shader_location: 3 },
                ],
            }],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: pbr_mod,
            entry_point: "fs_main".into(),
            targets: vec![
                wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: 0xF },
                wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF },
            ],
        }),
    }).unwrap();
    let cs_pipe = dev.create_compute_pipeline(wgpu::ComputePipelineDescriptor {
        label: "sim".into(),
        bind_group_layouts: vec![cs_bgl],
        module: cs_mod,
        entry_point: "cs_simulate".into(),
    }).unwrap();

    let vb = dev.create_buffer("vb", 1024 * 48, wgpu::BufferUsage::VERTEX);
    let ib_bytes: Vec<u8> = (0u16..600).map(|i| i % 512).flat_map(|i| i.to_le_bytes()).collect();
    let ib = dev.create_buffer_with_data("ib", &ib_bytes, wgpu::BufferUsage::INDEX);
    let ind_draw_bytes: Vec<u8> = [36u32, 4, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let ind_draw = dev.create_buffer_with_data("ind_d", &ind_draw_bytes, wgpu::BufferUsage::INDIRECT);
    let ind_cs_bytes: Vec<u8> = [8u32, 8, 1].iter().flat_map(|w| w.to_le_bytes()).collect();
    let ind_cs = dev.create_buffer_with_data("ind_c", &ind_cs_bytes, wgpu::BufferUsage::INDIRECT);

    let mut enc = wgpu::GpuCommandEncoder::new("frame");
    {
        let mut cp = enc.begin_compute_pass(wgpu::ComputePassDescriptor { label: "sim".into() });
        cp.set_pipeline(cs_pipe);
        cp.set_bind_group(0, cs_bg);
        for _ in 0..16 {
            cp.dispatch_workgroups(8, 8, 1);
            cp.dispatch_workgroups_indirect(ind_cs, 0);
        }
        cp.end();
    }
    {
        let mut rp = enc.begin_render_pass(wgpu::RenderPassDescriptor {
            label: "gbuffer".into(),
            color_attachments: vec![
                wgpu::RenderPassColorAttachment { texture_id: rt0, resolve_target: None, load_op: wgpu::LoadOp::Clear([0.0; 4]), store_op: wgpu::StoreOp::Store },
                wgpu::RenderPassColorAttachment { texture_id: rt1, resolve_target: None, load_op: wgpu::LoadOp::Clear([0.0; 4]), store_op: wgpu::StoreOp::Store },
            ],
            depth_stencil_attachment: None,
        });
        rp.set_pipeline(rp_pipe);
        rp.set_bind_group(0, bg0);
        rp.set_bind_group(1, bg1);
        rp.set_vertex_buffer(0, vb, 0, None);
        rp.set_index_buffer(ib, wgpu::IndexFormat::Uint16, 0, None);
        for _ in 0..16 {
            rp.draw(120, 4, 0, 0);
            rp.draw_indexed(600, 2, 0, 0, 0);
            rp.draw_indirect(ind_draw, 0);
        }
        rp.end();
    }
    let cmd_buf = enc.finish();

    bench_ns("webgpu_submit_and_execute_frame", 100, 100, 40, || {
        let tel = dev.submit_and_execute(black_box(&cmd_buf)).unwrap();
        (tel.vertices_processed + tel.compute_invocations) as usize
    });
}
