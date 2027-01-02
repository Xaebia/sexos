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
        // Ampere / Vulkan maxComputeWorkGroupCount is 65535 per dimension; fold into Y then Z if exceeded.
        const MAX_DIM: u64 = 65_535;
        if groups <= MAX_DIM {
            [groups as u32, 1, 1]
        } else {
            let y = groups.div_ceil(MAX_DIM);
            if y <= MAX_DIM {
                [MAX_DIM as u32, y as u32, 1]
            } else {
                let z = y.div_ceil(MAX_DIM).min(u32::MAX as u64);
                [MAX_DIM as u32, MAX_DIM as u32, z as u32]
            }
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

/// Returns the number of 32-bit SPIR-V literal words required for a NUL-terminated UTF-8 string.
#[inline]
const fn spirv_str_word_len(s: &str) -> usize {
    (s.len() + 1).div_ceil(4)
}

/// Appends a NUL-terminated UTF-8 string directly as little-endian SPIR-V literal words.
#[inline]
fn push_spirv_str_words(out: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 4];
    tail[..rem.len()].copy_from_slice(rem);
    // Always pushes one final word containing the trailing bytes + NUL terminator.
    out.push(u32::from_le_bytes(tail));
}

/// Emits a single SPIR-V instruction word stream into `out`.
#[inline]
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
    let n = bindings.len();

    // Deterministic SSA IDs laid out contiguously without intermediate Vec allocations.
    let ext_glsl: u32 = 1;
    let entry_fn: u32 = 2;

    let ty_void: u32 = 3;
    let ty_fn_void: u32 = 4;
    let ty_u32: u32 = 5;
    let ty_v3u32: u32 = 6;
    let ty_ptr_input_v3u32: u32 = 7;
    let var_gid: u32 = 8;

    let ty_rt_u32: u32 = 9;
    let ty_ssbo_struct: u32 = 10;
    let ty_ptr_ssbo_struct: u32 = 11;
    let ty_ptr_ssbo_u32: u32 = 12;
    let const_u32_0: u32 = 13;

    let ssbo_base: u32 = 14;
    let n_u32 = n as u32;
    let entry_label: u32 = ssbo_base.wrapping_add(n_u32);
    let gid_val: u32 = entry_label.wrapping_add(1);
    let gid_x: u32 = entry_label.wrapping_add(2);
    let load_base: u32 = entry_label.wrapping_add(3);
    let bound: u32 = load_base.wrapping_add(n_u32.wrapping_mul(2));

    let ep_str_words = spirv_str_word_len(entry_point);
    let mut exact_words = 5 // header
        + 2 // OpCapability
        + (2 + spirv_str_word_len("GLSL.std.450")) // OpExtInstImport
        + 3 // OpMemoryModel
        + (3 + ep_str_words + 1 + n) // OpEntryPoint
        + 6 // OpExecutionMode
        + (2 + ep_str_words) // OpName(entry_fn)
        + 4 + 4 + 3 + 5 // fixed decorations
        + 2 + 3 + 4 + 4 + 4 + 4 + 3 + 3 + 4 + 4 + 4 // fixed types/consts/gid var
        + 5 + 2 + 4 + 5 + 1 + 1; // function framing + gid load/extract + return/end
    for b in bindings {
        exact_words += 2 + spirv_str_word_len(b.name); // OpName
        exact_words += 4 + 4 + usize::from(b.access == BufferAccess::ReadOnly) * 3; // Decorations
        exact_words += 4; // OpVariable
        exact_words += 6 + 4 + usize::from(b.access == BufferAccess::ReadWrite) * 3; // AccessChain + Load + Store
    }

    let mut words = Vec::with_capacity(exact_words);

    // 1. Header (5 words)
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_5);
    words.push(SPIRV_GENERATOR_SEXBUILD);
    words.push(bound);
    words.push(0); // Schema

    // 2. Capabilities
    push_inst(&mut words, op::CAPABILITY, &[spv::CAPABILITY_SHADER]);

    // 3. Extended instruction import ("GLSL.std.450")
    {
        let wc = (2 + spirv_str_word_len("GLSL.std.450")) as u32;
        words.push((wc << 16) | (op::EXT_INST_IMPORT as u32));
        words.push(ext_glsl);
        push_spirv_str_words(&mut words, "GLSL.std.450");
    }

    // 4. Memory model
    push_inst(
        &mut words,
        op::MEMORY_MODEL,
        &[spv::ADDRESSING_MODEL_LOGICAL, spv::MEMORY_MODEL_GLSL450],
    );

    // 5. EntryPoint (SPIR-V 1.5 requires all referenced global variables in interface list)
    {
        let wc = (3 + ep_str_words + 1 + n) as u32;
        words.push((wc << 16) | (op::ENTRY_POINT as u32));
        words.push(spv::EXECUTION_MODEL_GLCOMPUTE);
        words.push(entry_fn);
        push_spirv_str_words(&mut words, entry_point);
        words.push(var_gid);
        for i in 0..n_u32 {
            words.push(ssbo_base + i);
        }
    }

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
        let wc = (2 + ep_str_words) as u32;
        words.push((wc << 16) | (op::NAME as u32));
        words.push(entry_fn);
        push_spirv_str_words(&mut words, entry_point);
    }
    for (i, b) in bindings.iter().enumerate() {
        let var_id = ssbo_base + i as u32;
        let wc = (2 + spirv_str_word_len(b.name)) as u32;
        words.push((wc << 16) | (op::NAME as u32));
        words.push(var_id);
        push_spirv_str_words(&mut words, b.name);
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
    for (i, b) in bindings.iter().enumerate() {
        let var_id = ssbo_base + i as u32;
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

    for i in 0..n_u32 {
        push_inst(
            &mut words,
            op::VARIABLE,
            &[
                ty_ptr_ssbo_struct,
                ssbo_base + i,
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

    for (i, b) in bindings.iter().enumerate() {
        let i_u32 = i as u32;
        let var_id = ssbo_base + i_u32;
        let chain_id = load_base + i_u32 * 2;
        let val_id = chain_id + 1;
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
    let mut stack_buf = [0u8; 64];
    if words.len() <= 16 {
        let mut len = 0usize;
        'outer: for &w in words {
            for b in w.to_le_bytes() {
                if b == 0 {
                    break 'outer;
                }
                stack_buf[len] = b;
                len += 1;
            }
        }
        return match core::str::from_utf8(&stack_buf[..len]) {
            Ok(s) => String::from(s),
            Err(_) => String::from_utf8_lossy(&stack_buf[..len]).into_owned(),
        };
    }
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    'outer_heap: for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                break 'outer_heap;
            }
            bytes.push(b);
        }
    }
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

/// O(1), OOM-proof SSA ID uniqueness tracker:
/// - `Inline([u64; 4])` for `bound <= 256` (zero heap allocation)
/// - `Bitset(Vec<u64>)` for dense bounds (`<= 65,536` and `<= 8 * words.len()`)
/// - `SparseSet { mask, table }` for arbitrarily large/adversarial `bound` (up to `u32::MAX`)
///   so memory stays `O(words.len())` regardless of header `bound`.
enum SsaIdSet {
    Inline([u64; 4]),
    Bitset(Vec<u64>),
    Sparse { mask: usize, table: Vec<u32> },
}

impl SsaIdSet {
    fn new(bound: u32, module_words: usize) -> Self {
        if bound <= 256 {
            Self::Inline([0u64; 4])
        } else if bound <= 65_536 && (bound as usize) <= module_words.saturating_mul(8).max(256) {
            let word_len = (bound as usize).div_ceil(64);
            Self::Bitset(vec![0u64; word_len])
        } else {
            // Every instruction with a result ID consumes >= 2 words, so unique IDs <= (module_words - 5) / 2.
            let max_ids = module_words.saturating_sub(5) / 2;
            let cap = max_ids
                .saturating_mul(2)
                .max(16)
                .checked_next_power_of_two()
                .unwrap_or(1 << 28);
            Self::Sparse {
                mask: cap - 1,
                table: vec![0u32; cap],
            }
        }
    }

    /// Inserts non-zero SSA `id`; returns `false` if already present.
    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        match self {
            Self::Inline(bits) => {
                let idx = (id as usize) >> 6;
                let mask = 1u64 << (id & 63);
                if (bits[idx] & mask) != 0 {
                    return false;
                }
                bits[idx] |= mask;
                true
            }
            Self::Bitset(bits) => {
                let idx = (id as usize) >> 6;
                let mask = 1u64 << (id & 63);
                if (bits[idx] & mask) != 0 {
                    return false;
                }
                bits[idx] |= mask;
                true
            }
            Self::Sparse { mask, table } => {
                let mut h = id;
                h ^= h >> 16;
                h = h.wrapping_mul(0x7feb_352d);
                h ^= h >> 15;
                let mut slot = (h as usize) & *mask;
                loop {
                    let cur = table[slot];
                    if cur == 0 {
                        table[slot] = id;
                        return true;
                    }
                    if cur == id {
                        return false;
                    }
                    slot = (slot + 1) & *mask;
                }
            }
        }
    }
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

    let mut seen_ids = SsaIdSet::new(bound, words.len());
    let mut unique_ssa_ids = 0usize;
    let mut instruction_count = 0usize;

    let mut has_shader_cap = false;
    let mut has_memory_model = false;
    let mut has_compute_ep = false;
    let mut ep_name_range: Option<(usize, usize)> = None;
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
        if word_count > words.len() - idx {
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
                if !seen_ids.insert(id) {
                    return Err(SpirvError::DuplicateSsaId(id));
                }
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
                    ep_name_range = Some((idx + 3, idx + word_count));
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

    let entry_point_name = match ep_name_range {
        Some((start, end)) => decode_spirv_string(&words[start..end]),
        None => String::new(),
    };

    Ok(SpirvStats {
        version,
        bound,
        instruction_count,
        unique_ssa_ids,
        local_size,
        entry_point_name,
    })
}
