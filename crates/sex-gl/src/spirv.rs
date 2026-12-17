// SPDX-License-Identifier: GPL-3.0-only
//! SPIR-V 1.3 backend for Kaleidoscope WebGL2 (GLSL ES) & WebGPU (WGSL) shaders.
//!
//! Compiles validated `naga::Module` IR directly into SPIR-V 1.3 word streams
//! (`magic = 0x07230203`) ready for `vkCreateShaderModule` on SexOS's Mesa
//! 25.0.3 NVK Vulkan driver (RTX 3070 GA104 / SM86).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use naga::back::spv::{self, Options, PipelineOptions, WriterFlags};
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{Module, ShaderStage};

/// Standard SPIR-V binary magic word (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Emit a SPIR-V 1.3 binary word stream for a single entry point of a validated
/// `naga::Module`.
pub fn module_to_spirv(
    module: &Module,
    info: &ModuleInfo,
    stage: ShaderStage,
    entry: &str,
) -> Result<Vec<u32>, String> {
    let entry_name = if entry.is_empty() {
        module
            .entry_points
            .iter()
            .find(|ep| ep.stage == stage)
            .map(|ep| ep.name.as_str())
            .ok_or_else(|| format!("no {stage:?} entry point in module"))?
    } else {
        entry
    };

    let options = Options {
        lang_version: (1, 3),
        flags: WriterFlags::ADJUST_COORDINATE_SPACE,
        ..Options::default()
    };
    let pipeline_options = PipelineOptions {
        shader_stage: stage,
        entry_point: String::from(entry_name),
    };

    let words = spv::write_vec(module, info, &options, Some(&pipeline_options))
        .map_err(|e| format!("spv write failed: {e}"))?;
    if words.first().copied() != Some(SPIRV_MAGIC) {
        return Err(String::from("spv output missing SPIR-V magic header"));
    }
    Ok(words)
}

/// Compile a WGSL shader source (WebGPU) directly into SPIR-V 1.3 words.
pub fn compile_wgsl_to_spirv(
    source: &str,
    stage: ShaderStage,
    entry: &str,
) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| format!("wgsl parse error: {}", e.message()))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("wgsl validation error: {}", e.as_inner()))?;
    module_to_spirv(&module, &info, stage, entry)
}

/// Compile a GLSL 450 / GLSL ES 300+ shader source (WebGL2) directly into
/// SPIR-V 1.3 words.
pub fn compile_glsl_to_spirv(source: &str, stage: ShaderStage) -> Result<Vec<u32>, String> {
    let mut frontend = naga::front::glsl::Frontend::default();
    let opts = naga::front::glsl::Options::from(stage);
    let module = frontend
        .parse(&opts, source)
        .map_err(|errs| format!("glsl parse error: {errs:?}"))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("glsl validation error: {}", e.as_inner()))?;
    module_to_spirv(&module, &info, stage, "main")
}

/// Convert SPIR-V `u32` words to little-endian bytes for `VkShaderModuleCreateInfo`.
pub fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_vertex_and_fragment_compile_to_valid_spirv13() {
        let wgsl = r#"
            @vertex
            fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                var pos = array<vec2<f32>, 3>(
                    vec2<f32>(0.0, 0.5),
                    vec2<f32>(-0.5, -0.5),
                    vec2<f32>(0.5, -0.5)
                );
                return vec4<f32>(pos[vid], 0.0, 1.0);
            }

            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(0.2, 0.8, 1.0, 1.0);
            }
        "#;
        let vs = compile_wgsl_to_spirv(wgsl, ShaderStage::Vertex, "vs_main").unwrap();
        let fs = compile_wgsl_to_spirv(wgsl, ShaderStage::Fragment, "fs_main").unwrap();
        assert_eq!(vs[0], SPIRV_MAGIC);
        assert_eq!(fs[0], SPIRV_MAGIC);
        assert_eq!(vs[1], 0x0001_0300, "SPIR-V 1.3 version word");
        assert!(words_to_bytes(&vs).len() == vs.len() * 4);
    }

    #[test]
    fn wgsl_compute_shader_compiles_to_valid_spirv13() {
        let wgsl = r#"
            @group(0) @binding(0) var<storage, read_write> data: array<u32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                data[gid.x] = data[gid.x] + 1u;
            }
        "#;
        let cs = compile_wgsl_to_spirv(wgsl, ShaderStage::Compute, "main").unwrap();
        assert_eq!(cs[0], SPIRV_MAGIC);
        assert!(cs.len() > 20);
    }

    #[test]
    fn glsl_vertex_and_fragment_compile_to_valid_spirv13() {
        let vs_src = "#version 450\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
        let fs_src = "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1.0, 0.5, 0.25, 1.0); }\n";
        let vs = compile_glsl_to_spirv(vs_src, ShaderStage::Vertex).unwrap();
        let fs = compile_glsl_to_spirv(fs_src, ShaderStage::Fragment).unwrap();
        assert_eq!(vs[0], SPIRV_MAGIC);
        assert_eq!(fs[0], SPIRV_MAGIC);
    }
}
