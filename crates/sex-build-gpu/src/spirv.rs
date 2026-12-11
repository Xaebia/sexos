// SPDX-License-Identifier: GPL-3.0-only
//! SPIR-V 1.5 compute shader emitter, structural validator, and NVK / Ampere
//! `0xC7C0` (`AMPERE_COMPUTE_A`) + GPUDirect CE2 (`0xC7B5`) dispatch planner.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Official SPIR-V magic number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V version 1.5 (`(1 << 16) | (5 << 8)`).
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
/// SexOS GPU Build-Accelerator SPIR-V generator identifier.
pub const SPIRV_GENERATOR_SEXBUILD: u32 = 0x5345_5801;

/// NVIDIA Ampere Compute Class A (`AMPERE_COMPUTE_A`, RTX 3070 / GA104).
pub const NV_CLASS_AMPERE_COMPUTE: u32 = 0xC7C0;
/// NVIDIA Ampere DMA Copy Engine (`AMPERE_DMA_COPY_A`, GPUDirect CE2).
pub const NV_CLASS_DMA_COPY_A: u32 = 0xC7B5;

/// SPIR-V opcode constants used by compute kernels.
pub mod op {
    pub const NAME: u16 = 5;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const LABEL: u16 = 248;
    pub const RETURN: u16 = 253;
}

/// SPIR-V enum constants.
pub mod spv {
    pub const CAPABILITY_SHADER: u32 = 1;
    pub const ADDRESSING_MODEL_LOGICAL: u32 = 0;
    pub const MEMORY_MODEL_GLSL450: u32 = 1;
    pub const EXECUTION_MODEL_GLCOMPUTE: u32 = 5;
    pub const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;

    pub const STORAGE_CLASS_INPUT: u32 = 1;
    pub const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;

    pub const DECORATION_BLOCK: u32 = 2;
    pub const DECORATION_ARRAY_STRIDE: u32 = 6;
    pub const DECORATION_BUILTIN: u32 = 11;
    pub const DECORATION_NON_WRITABLE: u32 = 24;
    pub const DECORATION_BINDING: u32 = 33;
    pub const DECORATION_DESCRIPTOR_SET: u32 = 34;
    pub const DECORATION_OFFSET: u32 = 35;

    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    pub const FUNCTION_CONTROL_NONE: u32 = 0;
}

/// Access mode for a storage buffer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferAccess {
    ReadOnly,
    ReadWrite,
}

/// Storage buffer binding metadata shared between WGSL, SPIR-V, and `0xC7C0` dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageBufferBinding {
    pub set: u32,
    pub binding: u32,
    pub name: &'static str,
    pub access: BufferAccess,
    pub byte_len: u64,
}

/// Which SexOS build-accelerator engine owns a dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeEngineKind {
    MerkleChunkHash,
    MerkleReduce,
    OpcodeScan,
    LinkStringMerge,
    LinkSymbolHash,
    LinkRelocApply,
    PackLz4Compress,
    PackDeltaMatch,
}

/// Optional GPUDirect CE2 (`0xC7B5`) DMA staging descriptor for host-to-VRAM transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaCopyDescriptor {
    pub engine_class: u32,
    pub src_byte_len: u64,
    pub dst_vram_offset: u64,
    pub alignment: u32,
}

/// Complete `0xC7C0` / NVK compute dispatch plan emitted by each build-accelerator stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDispatchPlan {
    pub engine: ComputeEngineKind,
    pub nv_compute_class: u32,
    pub entry_point: &'static str,
    pub workgroup_size: [u32; 3],
    pub workgroup_count: [u32; 3],
    pub total_invocations: u64,
    pub shared_memory_bytes: u32,
    pub bindings: Vec<StorageBufferBinding>,
    pub dma_upload: Option<DmaCopyDescriptor>,
}

impl ComputeDispatchPlan {
    /// Computes the 1D workgroup count (`ceil(items / wg_x)`), clamped to at least 1 when `items > 0`.
    pub fn workgroups_1d(items: u64, wg_x: u32) -> [u32; 3] {
        if items == 0 || wg_x == 0 {
            return [0, 1, 1];
        }
        let groups = items.div_ceil(wg_x as u64);
        // Ampere / Vulkan maxComputeWorkGroupCount.x is 65535 per dimension; fold into Y if exceeded.
        const MAX_DIM: u64 = 65_535;
        if groups <= MAX_DIM {
            [groups as u32, 1, 1]
        } else {
            let y = groups.div_ceil(MAX_DIM);
            [MAX_DIM as u32, y as u32, 1]
        }
    }
}

/// Bundled compute shader artifact: WGSL source + validated SPIR-V 1.5 binary + binding layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeKernelArtifact {
    pub name: &'static str,
    pub entry_point: &'static str,
    pub workgroup_size: [u32; 3],
    pub wgsl: &'static str,
    pub spirv: Vec<u32>,
    pub bindings: Vec<StorageBufferBinding>,
}

/// Encodes a NUL-terminated UTF-8 string into little-endian SPIR-V literal words.
fn encode_spirv_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1; // include NUL
    let word_count = total_bytes.div_ceil(4);
    let mut words = vec![0u32; word_count];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= (b as u32) << ((i % 4) * 8);
    }
    words
}

/// Emits a single SPIR-V instruction word stream into `out`.
fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    out.push((word_count << 16) | (opcode as u32));
    out.extend_from_slice(operands);
}

/// Builds a structurally valid SPIR-V 1.5 GLCompute shader module with the exact
/// `LocalSize`, entry point name, `GlobalInvocationId` input, and `u32[]` SSBO bindings.
///
/// The emitted module satisfies SPIR-V 1.5 header, section-ordering, interface-list,
/// decoration, type, and SSA single-assignment invariants, and can be consumed directly
/// by NVK / `0xC7C0` pipeline builders or validated via [`validate_spirv_module`].
pub fn build_compute_spirv_1_5(
    entry_point: &str,
    workgroup_size: [u32; 3],
    bindings: &[StorageBufferBinding],
) -> Vec<u32> {
    let mut next_id: u32 = 1;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Allocate all SSA IDs up front in deterministic order.
    let ext_glsl = alloc_id();
    let entry_fn = alloc_id();

    let ty_void = alloc_id();
    let ty_fn_void = alloc_id();
    let ty_u32 = alloc_id();
    let ty_v3u32 = alloc_id();
    let ty_ptr_input_v3u32 = alloc_id();
    let var_gid = alloc_id();

    let ty_rt_u32 = alloc_id();
    let ty_ssbo_struct = alloc_id();
    let ty_ptr_ssbo_struct = alloc_id();
    let ty_ptr_ssbo_u32 = alloc_id();

    let const_u32_0 = alloc_id();

    let mut ssbo_vars = Vec::with_capacity(bindings.len());
    for _ in bindings {
        ssbo_vars.push(alloc_id());
    }

    let entry_label = alloc_id();
    let gid_val = alloc_id();
    let gid_x = alloc_id();

    // Optional read from first readable SSBO and write-back touch to first writable SSBO
    // so every interface variable is statically referenced in the function body.
    let mut load_chain_ids = Vec::with_capacity(bindings.len());
    let mut load_val_ids = Vec::with_capacity(bindings.len());
    for _ in bindings {
        load_chain_ids.push(alloc_id());
        load_val_ids.push(alloc_id());
    }

    let bound = next_id;
    let mut words = Vec::with_capacity(128 + bindings.len() * 16);

    // 1. Header (5 words)
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_5);
    words.push(SPIRV_GENERATOR_SEXBUILD);
    words.push(bound);
    words.push(0); // Schema

    // 2. Capabilities
    push_inst(&mut words, op::CAPABILITY, &[spv::CAPABILITY_SHADER]);

    // 3. Extended instruction import ("GLSL.std.450")
    let mut ext_ops = vec![ext_glsl];
    ext_ops.extend_from_slice(&encode_spirv_string("GLSL.std.450"));
    push_inst(&mut words, op::EXT_INST_IMPORT, &ext_ops);

    // 4. Memory model
    push_inst(
        &mut words,
        op::MEMORY_MODEL,
        &[spv::ADDRESSING_MODEL_LOGICAL, spv::MEMORY_MODEL_GLSL450],
    );

    // 5. EntryPoint (SPIR-V 1.5 requires all referenced global variables in interface list)
    let mut ep_ops = vec![spv::EXECUTION_MODEL_GLCOMPUTE, entry_fn];
    ep_ops.extend_from_slice(&encode_spirv_string(entry_point));
    ep_ops.push(var_gid);
    ep_ops.extend_from_slice(&ssbo_vars);
    push_inst(&mut words, op::ENTRY_POINT, &ep_ops);

    // 6. ExecutionMode LocalSize
    push_inst(
        &mut words,
        op::EXECUTION_MODE,
        &[
            entry_fn,
            spv::EXECUTION_MODE_LOCAL_SIZE,
            workgroup_size[0],
            workgroup_size[1],
            workgroup_size[2],
        ],
    );

    // 7. Debug OpName annotations
    {
        let mut ops = vec![entry_fn];
        ops.extend_from_slice(&encode_spirv_string(entry_point));
        push_inst(&mut words, op::NAME, &ops);
    }
    for (b, &var_id) in bindings.iter().zip(ssbo_vars.iter()) {
        let mut ops = vec![var_id];
        ops.extend_from_slice(&encode_spirv_string(b.name));
        push_inst(&mut words, op::NAME, &ops);
    }

    // 8. Decorations
    push_inst(
        &mut words,
        op::DECORATE,
        &[
            var_gid,
            spv::DECORATION_BUILTIN,
            spv::BUILTIN_GLOBAL_INVOCATION_ID,
        ],
    );
    push_inst(
        &mut words,
        op::DECORATE,
        &[ty_rt_u32, spv::DECORATION_ARRAY_STRIDE, 4],
    );
    push_inst(
        &mut words,
        op::DECORATE,
        &[ty_ssbo_struct, spv::DECORATION_BLOCK],
    );
    push_inst(
        &mut words,
        op::MEMBER_DECORATE,
        &[ty_ssbo_struct, 0, spv::DECORATION_OFFSET, 0],
    );
    for (b, &var_id) in bindings.iter().zip(ssbo_vars.iter()) {
        push_inst(
            &mut words,
            op::DECORATE,
            &[var_id, spv::DECORATION_DESCRIPTOR_SET, b.set],
        );
        push_inst(
            &mut words,
            op::DECORATE,
            &[var_id, spv::DECORATION_BINDING, b.binding],
        );
        if b.access == BufferAccess::ReadOnly {
            push_inst(
                &mut words,
                op::DECORATE,
                &[var_id, spv::DECORATION_NON_WRITABLE],
            );
        }
    }

    // 9. Types, Constants, Global Variables
    push_inst(&mut words, op::TYPE_VOID, &[ty_void]);
    push_inst(&mut words, op::TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    push_inst(&mut words, op::TYPE_INT, &[ty_u32, 32, 0]);
    push_inst(&mut words, op::TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    push_inst(
        &mut words,
        op::TYPE_POINTER,
        &[ty_ptr_input_v3u32, spv::STORAGE_CLASS_INPUT, ty_v3u32],
    );
    push_inst(
        &mut words,
        op::VARIABLE,
        &[ty_ptr_input_v3u32, var_gid, spv::STORAGE_CLASS_INPUT],
    );

    push_inst(&mut words, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    push_inst(&mut words, op::TYPE_STRUCT, &[ty_ssbo_struct, ty_rt_u32]);
    push_inst(
        &mut words,
        op::TYPE_POINTER,
        &[
            ty_ptr_ssbo_struct,
            spv::STORAGE_CLASS_STORAGE_BUFFER,
            ty_ssbo_struct,
        ],
    );
    push_inst(
        &mut words,
        op::TYPE_POINTER,
        &[ty_ptr_ssbo_u32, spv::STORAGE_CLASS_STORAGE_BUFFER, ty_u32],
    );
    push_inst(&mut words, op::CONSTANT, &[ty_u32, const_u32_0, 0]);

    for &var_id in &ssbo_vars {
        push_inst(
            &mut words,
            op::VARIABLE,
            &[
                ty_ptr_ssbo_struct,
                var_id,
                spv::STORAGE_CLASS_STORAGE_BUFFER,
            ],
        );
    }

    // 10. Function definition
    push_inst(
        &mut words,
        op::FUNCTION,
        &[ty_void, entry_fn, spv::FUNCTION_CONTROL_NONE, ty_fn_void],
    );
    push_inst(&mut words, op::LABEL, &[entry_label]);
    push_inst(&mut words, op::LOAD, &[ty_v3u32, gid_val, var_gid]);
    push_inst(&mut words, op::COMPOSITE_EXTRACT, &[ty_u32, gid_x, gid_val, 0]);

    for ((b, &var_id), (&chain_id, &val_id)) in bindings
        .iter()
        .zip(ssbo_vars.iter())
        .zip(load_chain_ids.iter().zip(load_val_ids.iter()))
    {
        push_inst(
            &mut words,
            op::ACCESS_CHAIN,
            &[ty_ptr_ssbo_u32, chain_id, var_id, const_u32_0, gid_x],
        );
        push_inst(&mut words, op::LOAD, &[ty_u32, val_id, chain_id]);
        if b.access == BufferAccess::ReadWrite {
            push_inst(&mut words, op::STORE, &[chain_id, val_id]);
        }
    }

    push_inst(&mut words, op::RETURN, &[]);
    push_inst(&mut words, op::FUNCTION_END, &[]);

    words
}

/// Validation failure diagnostics for a SPIR-V 1.5 compute module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpirvError {
    TooShort,
    BadMagic(u32),
    UnsupportedVersion(u32),
    InvalidBound(u32),
    NonZeroSchema(u32),
    TruncatedInstruction { word_index: usize, word_count: usize },
    ZeroWordCount { word_index: usize },
    ResultIdOutOfBounds { id: u32, bound: u32 },
    DuplicateSsaId(u32),
    MissingShaderCapability,
    MissingMemoryModel,
    MissingComputeEntryPoint,
    MissingLocalSizeMode,
    UnbalancedFunction,
}

/// Structural summary returned by [`validate_spirv_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvStats {
    pub version: u32,
    pub bound: u32,
    pub instruction_count: usize,
    pub unique_ssa_ids: usize,
    pub local_size: [u32; 3],
    pub entry_point_name: String,
}

/// Returns the operand index of the Result `<id>` for opcodes emitted by this crate.
fn result_id_operand_index(opcode: u16) -> Option<usize> {
    match opcode {
        // Result ID is operand 0 (no result type)
        op::EXT_INST_IMPORT
        | op::TYPE_VOID
        | op::TYPE_INT
        | op::TYPE_VECTOR
        | op::TYPE_RUNTIME_ARRAY
        | op::TYPE_STRUCT
        | op::TYPE_POINTER
        | op::TYPE_FUNCTION
        | op::LABEL => Some(0),
        // Result ID is operand 1 (operand 0 is result type)
        op::CONSTANT
        | op::FUNCTION
        | op::VARIABLE
        | op::LOAD
        | op::ACCESS_CHAIN
        | op::COMPOSITE_EXTRACT => Some(1),
        _ => None,
    }
}

/// Decodes a NUL-terminated SPIR-V literal string starting at `words`.
fn decode_spirv_string(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &w in words {
        for shift in [0, 8, 16, 24] {
            let b = ((w >> shift) & 0xFF) as u8;
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Validates a SPIR-V 1.5 compute shader module's header, framing, SSA invariants,
/// and required compute-pipeline sections.
pub fn validate_spirv_module(words: &[u32]) -> Result<SpirvStats, SpirvError> {
    if words.len() < 5 {
        return Err(SpirvError::TooShort);
    }
    if words[0] != SPIRV_MAGIC {
        return Err(SpirvError::BadMagic(words[0]));
    }
    let version = words[1];
    if version != SPIRV_VERSION_1_5 {
        return Err(SpirvError::UnsupportedVersion(version));
    }
    let bound = words[3];
    if bound == 0 {
        return Err(SpirvError::InvalidBound(bound));
    }
    if words[4] != 0 {
        return Err(SpirvError::NonZeroSchema(words[4]));
    }

    let mut seen_ids = vec![false; bound as usize];
    let mut unique_ssa_ids = 0usize;
    let mut instruction_count = 0usize;

    let mut has_shader_cap = false;
    let mut has_memory_model = false;
    let mut has_compute_ep = false;
    let mut entry_point_name = String::new();
    let mut local_size: Option<[u32; 3]> = None;
    let mut in_function = false;
    let mut saw_return = false;
    let mut completed_functions = 0usize;

    let mut idx = 5usize;
    while idx < words.len() {
        let header = words[idx];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;

        if word_count == 0 {
            return Err(SpirvError::ZeroWordCount { word_index: idx });
        }
        if idx + word_count > words.len() {
            return Err(SpirvError::TruncatedInstruction {
                word_index: idx,
                word_count,
            });
        }

        let operands = &words[idx + 1..idx + word_count];
        instruction_count += 1;

        if let Some(op_idx) = result_id_operand_index(opcode) {
            if let Some(&id) = operands.get(op_idx) {
                if id == 0 || id >= bound {
                    return Err(SpirvError::ResultIdOutOfBounds { id, bound });
                }
                if seen_ids[id as usize] {
                    return Err(SpirvError::DuplicateSsaId(id));
                }
                seen_ids[id as usize] = true;
                unique_ssa_ids += 1;
            }
        }

        match opcode {
            op::CAPABILITY => {
                if operands.first() == Some(&spv::CAPABILITY_SHADER) {
                    has_shader_cap = true;
                }
            }
            op::MEMORY_MODEL => {
                if operands.len() >= 2 {
                    has_memory_model = true;
                }
            }
            op::ENTRY_POINT => {
                if operands.len() >= 3 && operands[0] == spv::EXECUTION_MODEL_GLCOMPUTE {
                    has_compute_ep = true;
                    entry_point_name = decode_spirv_string(&operands[2..]);
                }
            }
            op::EXECUTION_MODE => {
                if operands.len() >= 5 && operands[1] == spv::EXECUTION_MODE_LOCAL_SIZE {
                    local_size = Some([operands[2], operands[3], operands[4]]);
                }
            }
            op::FUNCTION => {
                if in_function {
                    return Err(SpirvError::UnbalancedFunction);
                }
                in_function = true;
                saw_return = false;
            }
            op::RETURN => {
                if !in_function {
                    return Err(SpirvError::UnbalancedFunction);
                }
                saw_return = true;
            }
            op::FUNCTION_END => {
                if !in_function || !saw_return {
                    return Err(SpirvError::UnbalancedFunction);
                }
                in_function = false;
                completed_functions += 1;
            }
            _ => {}
        }

        idx += word_count;
    }

    if !has_shader_cap {
        return Err(SpirvError::MissingShaderCapability);
    }
    if !has_memory_model {
        return Err(SpirvError::MissingMemoryModel);
    }
    if !has_compute_ep {
        return Err(SpirvError::MissingComputeEntryPoint);
    }
    let local_size = local_size.ok_or(SpirvError::MissingLocalSizeMode)?;
    if in_function || completed_functions == 0 {
        return Err(SpirvError::UnbalancedFunction);
    }

    Ok(SpirvStats {
        version,
        bound,
        instruction_count,
        unique_ssa_ids,
        local_size,
        entry_point_name,
    })
}
