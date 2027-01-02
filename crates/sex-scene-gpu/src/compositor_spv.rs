// SPDX-License-Identifier: GPL-3.0-only
//! Real SPIR-V 1.5 Single-Pass Compositor Compute Shader & Software Reference Rasterizer.
//!
//! Emits a valid little-endian SPIR-V 1.5 `GLCompute` shader (`magic = 0x07230203`,
//! `version = 1.5`, `LocalSize 16 16 1`) ready for Mesa 25.0.3 NAK → GA104 SM 86 SASS.
//!
//! The SPIR-V 1.5 word and byte streams are constructed entirely at compile time
//! (`const`) with `#![forbid(unsafe_code)]`, zero heap allocations, and zero
//! runtime initialization locks.
//!
//! Also provides a `no_std` pure-Rust software reference rasterizer
//! ([`reference_render_tile`] and [`reference_render_frame`]) for pixel-exact
//! verification of blending, rounded corners, clipping, gradients, shadows,
//! backdrop blur, zero-copy surfaces, and front-to-back occlusion culling.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::scene::{RectI32, Rgba8, SceneOp, SceneOpKind};
use crate::tiler::{TileGrid, TILE_SIZE};

/// Khronos SPIR-V magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// SPIR-V 1.5 version word (`(1 << 16) | (5 << 8)`).
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

/// SexOS SPIR-V generator ID (`"SEX\0"`).
pub const SPIRV_GENERATOR_SEXOS: u32 = 0x5345_5800;

// SPIR-V 1.5 opcodes (from Khronos spirv.core.grammar.json).
mod spv {
    pub const OP_NAME: u16 = 5;
    pub const OP_EXT_INST_IMPORT: u16 = 11;
    pub const OP_EXT_INST: u16 = 12;
    pub const OP_MEMORY_MODEL: u16 = 14;
    pub const OP_ENTRY_POINT: u16 = 15;
    pub const OP_EXECUTION_MODE: u16 = 16;
    pub const OP_CAPABILITY: u16 = 17;
    pub const OP_TYPE_VOID: u16 = 19;
    pub const OP_TYPE_BOOL: u16 = 20;
    pub const OP_TYPE_INT: u16 = 21;
    pub const OP_TYPE_FLOAT: u16 = 22;
    pub const OP_TYPE_VECTOR: u16 = 23;
    pub const OP_TYPE_ARRAY: u16 = 28;
    pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const OP_TYPE_STRUCT: u16 = 30;
    pub const OP_TYPE_POINTER: u16 = 32;
    pub const OP_TYPE_FUNCTION: u16 = 33;
    pub const OP_CONSTANT: u16 = 43;
    pub const OP_FUNCTION: u16 = 54;
    pub const OP_FUNCTION_END: u16 = 56;
    pub const OP_VARIABLE: u16 = 59;
    pub const OP_LOAD: u16 = 61;
    pub const OP_STORE: u16 = 62;
    pub const OP_ACCESS_CHAIN: u16 = 65;
    pub const OP_DECORATE: u16 = 71;
    pub const OP_MEMBER_DECORATE: u16 = 72;
    pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    pub const OP_COMPOSITE_EXTRACT: u16 = 81;
    pub const OP_CONVERT_F_TO_U: u16 = 109;
    pub const OP_CONVERT_S_TO_F: u16 = 111;
    pub const OP_CONVERT_U_TO_F: u16 = 112;
    pub const OP_BITCAST: u16 = 124;
    pub const OP_I_ADD: u16 = 128;
    pub const OP_F_ADD: u16 = 129;
    pub const OP_I_SUB: u16 = 130;
    pub const OP_F_SUB: u16 = 131;
    pub const OP_I_MUL: u16 = 132;
    pub const OP_F_MUL: u16 = 133;
    pub const OP_F_DIV: u16 = 136;
    pub const OP_LOGICAL_AND: u16 = 167;
    pub const OP_SELECT: u16 = 169;
    pub const OP_I_EQUAL: u16 = 170;
    pub const OP_I_NOT_EQUAL: u16 = 171;
    pub const OP_U_GREATER_THAN: u16 = 172;
    pub const OP_S_GREATER_THAN: u16 = 173;
    pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
    pub const OP_U_LESS_THAN: u16 = 176;
    pub const OP_S_LESS_THAN: u16 = 177;
    pub const OP_F_ORD_GREATER_THAN: u16 = 186;
    pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const OP_BITWISE_OR: u16 = 197;
    pub const OP_BITWISE_AND: u16 = 199;
    pub const OP_LOOP_MERGE: u16 = 246;
    pub const OP_SELECTION_MERGE: u16 = 247;
    pub const OP_LABEL: u16 = 248;
    pub const OP_BRANCH: u16 = 249;
    pub const OP_BRANCH_CONDITIONAL: u16 = 250;
    pub const OP_RETURN: u16 = 253;

    // GLSL.std.450 extended instruction IDs.
    pub const GLSL_FABS: u32 = 4;
    pub const GLSL_SQRT: u32 = 31;
    pub const GLSL_FMIN: u32 = 37;
    pub const GLSL_FMAX: u32 = 40;
    pub const GLSL_FCLAMP: u32 = 43;

    pub const CAP_SHADER: u32 = 1;
    pub const ADDR_LOGICAL: u32 = 0;
    pub const MEM_GLSL450: u32 = 1;
    pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;

    pub const STORAGE_INPUT: u32 = 1;
    pub const STORAGE_FUNCTION: u32 = 7;
    pub const STORAGE_STORAGE_BUFFER: u32 = 12;

    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_NON_WRITABLE: u32 = 24;
    pub const DEC_BINDING: u32 = 33;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    pub const DEC_OFFSET: u32 = 35;

    pub const BUILTIN_WORKGROUP_ID: u32 = 26;
    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
}

/// Compile-time fixed-capacity `u32` buffer for zero-alloc SPIR-V assembly.
struct ConstWords<const CAP: usize> {
    data: [u32; CAP],
    len: usize,
}

impl<const CAP: usize> ConstWords<CAP> {
    const fn new() -> Self {
        Self {
            data: [0; CAP],
            len: 0,
        }
    }

    const fn push(&mut self, v: u32) {
        self.data[self.len] = v;
        self.len += 1;
    }

    const fn push_slice(&mut self, s: &[u32]) {
        let mut i = 0;
        while i < s.len() {
            self.data[self.len] = s[i];
            self.len += 1;
            i += 1;
        }
    }

    const fn push_inst(&mut self, opcode: u16, operands: &[u32]) {
        let word_count = (1 + operands.len()) as u32;
        self.push((word_count << 16) | (opcode as u32));
        self.push_slice(operands);
    }

    const fn push_encoded_str_inst(&mut self, opcode: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
        let bytes = s.as_bytes();
        let str_words = (bytes.len() + 1).div_ceil(4);
        let word_count = (1 + prefix.len() + str_words + suffix.len()) as u32;
        self.push((word_count << 16) | (opcode as u32));
        self.push_slice(prefix);
        let mut w_idx = 0;
        while w_idx < str_words {
            let mut word = 0u32;
            let mut lane = 0;
            while lane < 4 {
                let b_idx = w_idx * 4 + lane;
                if b_idx < bytes.len() {
                    word |= (bytes[b_idx] as u32) << (lane * 8);
                }
                lane += 1;
            }
            self.push(word);
            w_idx += 1;
        }
        self.push_slice(suffix);
    }
}

/// Compile-time SPIR-V 1.5 binary word builder (zero heap, zero `unsafe`).
struct ConstSpvBuilder {
    next_id: u32,
    cap_words: ConstWords<8>,
    ext_words: ConstWords<16>,
    mem_words: ConstWords<8>,
    entry_words: ConstWords<32>,
    exec_mode_words: ConstWords<16>,
    debug_words: ConstWords<128>,
    annot_words: ConstWords<256>,
    type_words: ConstWords<512>,
    fn_words: ConstWords<2048>,
}

const MAX_SPV_WORDS: usize = 2560;

impl ConstSpvBuilder {
    const fn new() -> Self {
        Self {
            next_id: 1,
            cap_words: ConstWords::new(),
            ext_words: ConstWords::new(),
            mem_words: ConstWords::new(),
            entry_words: ConstWords::new(),
            exec_mode_words: ConstWords::new(),
            debug_words: ConstWords::new(),
            annot_words: ConstWords::new(),
            type_words: ConstWords::new(),
            fn_words: ConstWords::new(),
        }
    }

    const fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    const fn op_name(&mut self, target: u32, name: &str) {
        self.debug_words
            .push_encoded_str_inst(spv::OP_NAME, &[target], name, &[]);
    }

    const fn decorate(&mut self, target: u32, decoration: u32, extra: &[u32]) {
        let word_count = (3 + extra.len()) as u32;
        self.annot_words
            .push((word_count << 16) | (spv::OP_DECORATE as u32));
        self.annot_words.push(target);
        self.annot_words.push(decoration);
        self.annot_words.push_slice(extra);
    }

    const fn member_decorate(
        &mut self,
        struct_ty: u32,
        member: u32,
        decoration: u32,
        extra: &[u32],
    ) {
        let word_count = (4 + extra.len()) as u32;
        self.annot_words
            .push((word_count << 16) | (spv::OP_MEMBER_DECORATE as u32));
        self.annot_words.push(struct_ty);
        self.annot_words.push(member);
        self.annot_words.push(decoration);
        self.annot_words.push_slice(extra);
    }

    const fn finish(&self) -> ([u32; MAX_SPV_WORDS], usize) {
        let mut out = ConstWords::<MAX_SPV_WORDS>::new();
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(SPIRV_GENERATOR_SEXOS);
        out.push(self.next_id);
        out.push(0);

        macro_rules! append_sec {
            ($sec:expr) => {{
                let mut i = 0;
                while i < $sec.len {
                    out.push($sec.data[i]);
                    i += 1;
                }
            }};
        }

        append_sec!(self.cap_words);
        append_sec!(self.ext_words);
        append_sec!(self.mem_words);
        append_sec!(self.entry_words);
        append_sec!(self.exec_mode_words);
        append_sec!(self.debug_words);
        append_sec!(self.annot_words);
        append_sec!(self.type_words);
        append_sec!(self.fn_words);

        (out.data, out.len)
    }
}

const fn spv_unpack_ch(
    b: &mut ConstSpvBuilder,
    ty_u32: u32,
    ty_f32: u32,
    c_ff: u32,
    cf_inv255: u32,
    packed: u32,
    shift: u32,
) -> u32 {
    let shifted = if shift != 0 {
        let t = b.alloc_id();
        b.fn_words
            .push_inst(spv::OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, t, packed, shift]);
        t
    } else {
        packed
    };
    let masked = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_AND, &[ty_u32, masked, shifted, c_ff]);
    let as_f = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_U_TO_F, &[ty_f32, as_f, masked]);
    let norm = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, norm, as_f, cf_inv255]);
    norm
}

#[allow(clippy::too_many_arguments)]
const fn spv_blend_rgb(
    b: &mut ConstSpvBuilder,
    ty_f32: u32,
    cf_0: u32,
    sa: u32,
    da_inv: u32,
    has_a: u32,
    safe_a: u32,
    sc: u32,
    dc: u32,
) -> u32 {
    let sc_sa = b.alloc_id();
    b.fn_words.push_inst(spv::OP_F_MUL, &[ty_f32, sc_sa, sc, sa]);
    let dc_da = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, dc_da, dc, da_inv]);
    let num = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, num, sc_sa, dc_da]);
    let div = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_DIV, &[ty_f32, div, num, safe_a]);
    let res = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_f32, res, has_a, div, cf_0]);
    res
}

#[allow(clippy::too_many_arguments)]
const fn spv_pack_ch(
    b: &mut ConstSpvBuilder,
    ty_u32: u32,
    ty_f32: u32,
    glsl_ext: u32,
    cf_0: u32,
    cf_half: u32,
    cf_255: u32,
    ch: u32,
) -> u32 {
    let scaled = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, scaled, ch, cf_255]);
    let rounded = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, rounded, scaled, cf_half]);
    let clamped = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, clamped, glsl_ext, spv::GLSL_FCLAMP, rounded, cf_0, cf_255],
    );
    let as_u = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_F_TO_U, &[ty_u32, as_u, clamped]);
    as_u
}

/// Build the SPIR-V 1.5 `GLCompute` single-pass compositor shader (`LocalSize 16 16 1`) at compile time.
const fn build_compositor_spv_const() -> ([u32; MAX_SPV_WORDS], usize) {
    let mut b = ConstSpvBuilder::new();

    // 1. Capabilities, Extended Instruction Import & Memory Model.
    b.cap_words
        .push_inst(spv::OP_CAPABILITY, &[spv::CAP_SHADER]);

    let glsl_ext = b.alloc_id();
    b.ext_words
        .push_encoded_str_inst(spv::OP_EXT_INST_IMPORT, &[glsl_ext], "GLSL.std.450", &[]);

    b.mem_words
        .push_inst(spv::OP_MEMORY_MODEL, &[spv::ADDR_LOGICAL, spv::MEM_GLSL450]);

    // 2. Types & Constants.
    let ty_void = b.alloc_id();
    b.type_words.push_inst(spv::OP_TYPE_VOID, &[ty_void]);

    let ty_fn = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    let ty_bool = b.alloc_id();
    b.type_words.push_inst(spv::OP_TYPE_BOOL, &[ty_bool]);

    let ty_u32 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_INT, &[ty_u32, 32, 0]);

    let ty_i32 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_INT, &[ty_i32, 32, 1]);

    let ty_f32 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_FLOAT, &[ty_f32, 32]);

    let ty_uvec3 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);

    let ty_ivec4 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_VECTOR, &[ty_ivec4, ty_i32, 4]);

    // Constants (emitted before OpTypeArray so c_8 is defined for array length).
    let c_0 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_0, 0]);
    let c_1 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_1, 1]);
    let c_2 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_2, 2]);
    let c_3 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_3, 3]);
    let c_4 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_4, 4]);
    let c_8 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_8, 8]);
    let c_9 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_9, 9]);
    let c_16 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_16, 16]);
    let c_24 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_24, 24]);
    let c_ff = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_ff, 0xFF]);
    let c_ffff = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_u32, c_ffff, 0xFFFF]);

    let ci_16 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_i32, ci_16, 16]);

    let cf_0 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_f32, cf_0, 0.0f32.to_bits()]);
    let cf_half = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_f32, cf_half, 0.5f32.to_bits()]);
    let cf_1 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_f32, cf_1, 1.0f32.to_bits()]);
    let cf_255 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_CONSTANT, &[ty_f32, cf_255, 255.0f32.to_bits()]);
    let cf_inv255 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_CONSTANT,
        &[ty_f32, cf_inv255, (1.0f32 / 255.0f32).to_bits()],
    );

    // Fixed-depth (8) clip stack array type: [ivec4; 8] storing (x0, y0, x1, y1).
    let ty_arr_clip = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_ARRAY, &[ty_arr_clip, ty_ivec4, c_8]);

    let ty_ptr_in_uvec3 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_in_uvec3, spv::STORAGE_INPUT, ty_uvec3],
    );

    let ty_ptr_fn_u32 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_fn_u32, spv::STORAGE_FUNCTION, ty_u32],
    );

    let ty_ptr_fn_f32 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_fn_f32, spv::STORAGE_FUNCTION, ty_f32],
    );

    let ty_ptr_fn_ivec4 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_fn_ivec4, spv::STORAGE_FUNCTION, ty_ivec4],
    );

    let ty_ptr_fn_arr_clip = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_fn_arr_clip, spv::STORAGE_FUNCTION, ty_arr_clip],
    );

    let ty_ptr_ssbo_u32 = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_u32, spv::STORAGE_STORAGE_BUFFER, ty_u32],
    );

    // RuntimeArray<u32> with ArrayStride 4 for SSBOs.
    let ty_rt_u32 = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    b.decorate(ty_rt_u32, spv::DEC_ARRAY_STRIDE, &[4]);

    // Block struct { data: RuntimeArray<u32> }
    let ty_buf_block = b.alloc_id();
    b.type_words
        .push_inst(spv::OP_TYPE_STRUCT, &[ty_buf_block, ty_rt_u32]);
    b.decorate(ty_buf_block, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_buf_block, 0, spv::DEC_OFFSET, &[0]);
    b.op_name(ty_buf_block, "U32BufferBlock");

    let ty_ptr_ssbo_block = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_block, spv::STORAGE_STORAGE_BUFFER, ty_buf_block],
    );

    // CompositorParams struct { screen_w, screen_h, tiles_x, tiles_y, clear_color }
    let ty_params_block = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_STRUCT,
        &[ty_params_block, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    b.decorate(ty_params_block, spv::DEC_BLOCK, &[]);
    let mut m = 0u32;
    while m < 5 {
        b.member_decorate(ty_params_block, m, spv::DEC_OFFSET, &[m * 4]);
        m += 1;
    }
    b.op_name(ty_params_block, "CompositorParams");

    let ty_ptr_ssbo_params = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_params, spv::STORAGE_STORAGE_BUFFER, ty_params_block],
    );

    // 3. Global Variables (BuiltIns + Descriptor Set 0 SSBOs).
    let var_gid = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_in_uvec3, var_gid, spv::STORAGE_INPUT],
    );
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);
    b.op_name(var_gid, "gl_GlobalInvocationID");

    let var_wgid = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_in_uvec3, var_wgid, spv::STORAGE_INPUT],
    );
    b.decorate(var_wgid, spv::DEC_BUILTIN, &[spv::BUILTIN_WORKGROUP_ID]);
    b.op_name(var_wgid, "gl_WorkGroupID");

    let var_scene_ops = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_scene_ops, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_scene_ops, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_scene_ops, spv::DEC_BINDING, &[0]);
    b.decorate(var_scene_ops, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_scene_ops, "SceneOps");

    let var_tile_bins = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_tile_bins, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_tile_bins, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_tile_bins, spv::DEC_BINDING, &[1]);
    b.decorate(var_tile_bins, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_tile_bins, "TileBins");

    let var_scanout = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_scanout, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_scanout, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_scanout, spv::DEC_BINDING, &[2]);
    b.op_name(var_scanout, "Scanout");

    let var_params = b.alloc_id();
    b.type_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_params, var_params, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_params, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_params, spv::DEC_BINDING, &[3]);
    b.decorate(var_params, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_params, "Params");

    // 4. Entry Point & Execution Mode (LocalSize 16 16 1).
    let fn_main = b.alloc_id();
    b.op_name(fn_main, "main");
    b.entry_words.push_encoded_str_inst(
        spv::OP_ENTRY_POINT,
        &[spv::EXEC_MODEL_GL_COMPUTE, fn_main],
        "main",
        &[
            var_gid,
            var_wgid,
            var_scene_ops,
            var_tile_bins,
            var_scanout,
            var_params,
        ],
    );
    b.exec_mode_words.push_inst(
        spv::OP_EXECUTION_MODE,
        &[fn_main, spv::EXEC_MODE_LOCAL_SIZE, TILE_SIZE, TILE_SIZE, 1],
    );

    // 5. Function %main.
    b.fn_words
        .push_inst(spv::OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);

    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_loop_hdr = b.alloc_id();
    let lbl_loop_body = b.alloc_id();
    let lbl_clip_push = b.alloc_id();
    let lbl_push_do = b.alloc_id();
    let lbl_push_intersect = b.alloc_id();
    let lbl_push_intersect_merge = b.alloc_id();
    let lbl_push_done = b.alloc_id();
    let lbl_not_push = b.alloc_id();
    let lbl_clip_pop = b.alloc_id();
    let lbl_draw_check = b.alloc_id();
    let lbl_clip_test_do = b.alloc_id();
    let lbl_clip_test_merge = b.alloc_id();
    let lbl_hit_then = b.alloc_id();
    let lbl_rounded_cov = b.alloc_id();
    let lbl_cov_merge = b.alloc_id();
    let lbl_hit_merge = b.alloc_id();
    let lbl_after_pop = b.alloc_id();
    let lbl_after_push = b.alloc_id();
    let lbl_loop_cont = b.alloc_id();
    let lbl_loop_merge = b.alloc_id();
    let lbl_exit = b.alloc_id();

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_entry]);

    // Function-scope variables must appear at the start of the entry block.
    let var_color = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_color, spv::STORAGE_FUNCTION],
    );
    let var_i = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_i, spv::STORAGE_FUNCTION],
    );
    let var_clip_stack = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_arr_clip, var_clip_stack, spv::STORAGE_FUNCTION],
    );
    let var_clip_depth = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_clip_depth, spv::STORAGE_FUNCTION],
    );
    let var_tmp_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_ivec4, var_tmp_clip, spv::STORAGE_FUNCTION],
    );
    let var_in_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_in_clip, spv::STORAGE_FUNCTION],
    );
    let var_cov = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_VARIABLE,
        &[ty_ptr_fn_f32, var_cov, spv::STORAGE_FUNCTION],
    );

    // Load pixel (px, py) and workgroup tile (tx, ty).
    let gid_val = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_uvec3, gid_val, var_gid]);
    let px = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_u32, px, gid_val, 0]);
    let py = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_u32, py, gid_val, 1]);

    let wgid_val = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_uvec3, wgid_val, var_wgid]);
    let tx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_u32, tx, wgid_val, 0]);
    let ty_coord = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_u32, ty_coord, wgid_val, 1]);

    // Load Params.{screen_w, screen_h, tiles_x, clear_color}.
    let ptr_sw = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_sw, var_params, c_0],
    );
    let screen_w = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, screen_w, ptr_sw]);

    let ptr_sh = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_sh, var_params, c_1],
    );
    let screen_h = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, screen_h, ptr_sh]);

    let ptr_tx_cnt = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_tx_cnt, var_params, c_2],
    );
    let tiles_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, tiles_x, ptr_tx_cnt]);

    let ptr_clear = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_clear, var_params, c_4],
    );
    let clear_color = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, clear_color, ptr_clear]);

    // Bounds check: px < screen_w && py < screen_h.
    let cmp_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_LESS_THAN, &[ty_bool, cmp_x, px, screen_w]);
    let cmp_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_LESS_THAN, &[ty_bool, cmp_y, py, screen_h]);
    let in_bounds = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, in_bounds, cmp_x, cmp_y]);

    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_exit, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[in_bounds, lbl_body, lbl_exit],
    );

    // Body: compute signed pixel coords, pixel centers, tile_idx, (tile_offset, tile_count).
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_body]);

    let px_i32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_i32, px_i32, px]);
    let py_i32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_i32, py_i32, py]);

    let px_f32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, px_f32, px_i32]);
    let fpx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, fpx, px_f32, cf_half]);

    let py_f32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, py_f32, py_i32]);
    let fpy = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, fpy, py_f32, cf_half]);

    let ty_mul = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_MUL, &[ty_u32, ty_mul, ty_coord, tiles_x]);
    let tile_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, tile_idx, ty_mul, tx]);
    let hdr_base = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_MUL, &[ty_u32, hdr_base, tile_idx, c_2]);
    let hdr_cnt_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, hdr_cnt_idx, hdr_base, c_1]);

    let ptr_off = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_off, var_tile_bins, c_0, hdr_base],
    );
    let tile_offset = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, tile_offset, ptr_off]);

    let ptr_cnt = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_cnt, var_tile_bins, c_0, hdr_cnt_idx],
    );
    let tile_count = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, tile_count, ptr_cnt]);

    b.fn_words
        .push_inst(spv::OP_STORE, &[var_color, clear_color]);
    b.fn_words.push_inst(spv::OP_STORE, &[var_i, c_0]);
    b.fn_words.push_inst(spv::OP_STORE, &[var_clip_depth, c_0]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_loop_hdr]);

    // Loop header: i < tile_count.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_loop_hdr]);
    let cur_i = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, cur_i, var_i]);
    let loop_cond = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_LESS_THAN, &[ty_bool, loop_cond, cur_i, tile_count]);
    b.fn_words
        .push_inst(spv::OP_LOOP_MERGE, &[lbl_loop_merge, lbl_loop_cont, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[loop_cond, lbl_loop_body, lbl_loop_merge],
    );

    // Loop body: fetch op_idx, load w0/w1/w2, decode opcode & signed (x, y, w, h).
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_loop_body]);
    let bin_pos = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, bin_pos, tile_offset, cur_i]);
    let ptr_op_idx = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_op_idx, var_tile_bins, c_0, bin_pos],
    );
    let op_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, op_idx, ptr_op_idx]);

    let op_base = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_MUL, &[ty_u32, op_base, op_idx, c_8]);
    let w1_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, w1_idx, op_base, c_1]);
    let w2_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, w2_idx, op_base, c_2]);
    let w3_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, w3_idx, op_base, c_3]);
    let w4_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, w4_idx, op_base, c_4]);

    // Load w0 = opcode | (flags << 16).
    let ptr_w0 = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w0, var_scene_ops, c_0, op_base],
    );
    let w0 = b.alloc_id();
    b.fn_words.push_inst(spv::OP_LOAD, &[ty_u32, w0, ptr_w0]);
    let opcode = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_AND, &[ty_u32, opcode, w0, c_ffff]);
    let _flags = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, _flags, w0, c_16]);

    // Load w1 = (x: i16) | ((y: i16) << 16), w2 = (w: u16) | ((h: u16) << 16).
    let ptr_w1 = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w1, var_scene_ops, c_0, w1_idx],
    );
    let w1 = b.alloc_id();
    b.fn_words.push_inst(spv::OP_LOAD, &[ty_u32, w1, ptr_w1]);

    let ptr_w2 = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w2, var_scene_ops, c_0, w2_idx],
    );
    let w2 = b.alloc_id();
    b.fn_words.push_inst(spv::OP_LOAD, &[ty_u32, w2, ptr_w2]);

    // Sign-extend packed i16 (x, y) into signed i32.
    let w1_i32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_i32, w1_i32, w1]);
    let w1_shl16 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_LEFT_LOGICAL, &[ty_i32, w1_shl16, w1_i32, ci_16]);
    let op_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_RIGHT_ARITHMETIC, &[ty_i32, op_x, w1_shl16, ci_16]);
    let op_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_RIGHT_ARITHMETIC, &[ty_i32, op_y, w1_i32, ci_16]);

    // Zero-extend u16 (w, h) into signed i32 (safe since 0..=65535 fits in i32).
    let op_w_u32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_AND, &[ty_u32, op_w_u32, w2, c_ffff]);
    let op_w = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_i32, op_w, op_w_u32]);

    let op_h_u32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, op_h_u32, w2, c_16]);
    let op_h = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_i32, op_h, op_h_u32]);

    let op_r = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_i32, op_r, op_x, op_w]);
    let op_b = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_i32, op_b, op_y, op_h]);

    // Dispatch: ClipPush (8) vs ClipPop (9) vs drawable ops.
    let is_clip_push = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_EQUAL, &[ty_bool, is_clip_push, opcode, c_8]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_after_push, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[is_clip_push, lbl_clip_push, lbl_not_push],
    );

    // ClipPush (opcode == 8): intersect with active clip (if any) and push if depth < 8.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_clip_push]);
    let push_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, push_depth, var_clip_depth]);
    let can_push = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_LESS_THAN, &[ty_bool, can_push, push_depth, c_8]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_push_done, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[can_push, lbl_push_do, lbl_push_done],
    );

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_push_do]);
    let new_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_COMPOSITE_CONSTRUCT,
        &[ty_ivec4, new_clip, op_x, op_y, op_r, op_b],
    );
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_tmp_clip, new_clip]);
    let has_prev_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_GREATER_THAN, &[ty_bool, has_prev_clip, push_depth, c_0]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_push_intersect_merge, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[has_prev_clip, lbl_push_intersect, lbl_push_intersect_merge],
    );

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_push_intersect]);
    let prev_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_SUB, &[ty_u32, prev_idx, push_depth, c_1]);
    let ptr_prev_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_fn_ivec4, ptr_prev_clip, var_clip_stack, prev_idx],
    );
    let prev_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_ivec4, prev_clip, ptr_prev_clip]);
    let px0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, px0, prev_clip, 0]);
    let py0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, py0, prev_clip, 1]);
    let px1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, px1, prev_clip, 2]);
    let py1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, py1, prev_clip, 3]);

    let gt_x0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN, &[ty_bool, gt_x0, op_x, px0]);
    let ix0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_i32, ix0, gt_x0, op_x, px0]);

    let gt_y0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN, &[ty_bool, gt_y0, op_y, py0]);
    let iy0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_i32, iy0, gt_y0, op_y, py0]);

    let lt_x1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, lt_x1, op_r, px1]);
    let ix1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_i32, ix1, lt_x1, op_r, px1]);

    let lt_y1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, lt_y1, op_b, py1]);
    let iy1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_i32, iy1, lt_y1, op_b, py1]);

    let inter_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_COMPOSITE_CONSTRUCT,
        &[ty_ivec4, inter_clip, ix0, iy0, ix1, iy1],
    );
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_tmp_clip, inter_clip]);
    b.fn_words
        .push_inst(spv::OP_BRANCH, &[lbl_push_intersect_merge]);

    b.fn_words
        .push_inst(spv::OP_LABEL, &[lbl_push_intersect_merge]);
    let eff_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_ivec4, eff_clip, var_tmp_clip]);
    let ptr_slot = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_fn_ivec4, ptr_slot, var_clip_stack, push_depth],
    );
    b.fn_words
        .push_inst(spv::OP_STORE, &[ptr_slot, eff_clip]);
    let next_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, next_depth, push_depth, c_1]);
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_clip_depth, next_depth]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_push_done]);

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_push_done]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_after_push]);

    // Not ClipPush -> check ClipPop (opcode == 9) vs drawable op.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_not_push]);
    let is_clip_pop = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_EQUAL, &[ty_bool, is_clip_pop, opcode, c_9]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_after_pop, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[is_clip_pop, lbl_clip_pop, lbl_draw_check],
    );

    // ClipPop (opcode == 9): depth = (depth > 0) ? (depth - 1) : depth.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_clip_pop]);
    let pop_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, pop_depth, var_clip_depth]);
    let can_pop = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_GREATER_THAN, &[ty_bool, can_pop, pop_depth, c_0]);
    let dec_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_SUB, &[ty_u32, dec_depth, pop_depth, c_1]);
    let popped_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_u32, popped_depth, can_pop, dec_depth, pop_depth]);
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_clip_depth, popped_depth]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_after_pop]);

    // Drawable op: signed bounds check + active clip check.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_draw_check]);
    let ge_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN_EQUAL, &[ty_bool, ge_x, px_i32, op_x]);
    let lt_r = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, lt_r, px_i32, op_r]);
    let ge_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN_EQUAL, &[ty_bool, ge_y, py_i32, op_y]);
    let lt_b = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, lt_b, py_i32, op_b]);

    let hit_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, hit_x, ge_x, lt_r]);
    let hit_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, hit_y, ge_y, lt_b]);
    let hit_rect = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, hit_rect, hit_x, hit_y]);

    // Evaluate active clip stack if depth > 0.
    b.fn_words.push_inst(spv::OP_STORE, &[var_in_clip, c_1]);
    let cur_depth = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, cur_depth, var_clip_depth]);
    let has_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_U_GREATER_THAN, &[ty_bool, has_clip, cur_depth, c_0]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_clip_test_merge, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[has_clip, lbl_clip_test_do, lbl_clip_test_merge],
    );

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_clip_test_do]);
    let top_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_SUB, &[ty_u32, top_idx, cur_depth, c_1]);
    let ptr_top_clip = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_fn_ivec4, ptr_top_clip, var_clip_stack, top_idx],
    );
    let top_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_ivec4, top_clip, ptr_top_clip]);
    let cx0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, cx0, top_clip, 0]);
    let cy0 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, cy0, top_clip, 1]);
    let cx1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, cx1, top_clip, 2]);
    let cy1 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_COMPOSITE_EXTRACT, &[ty_i32, cy1, top_clip, 3]);

    let c_ge_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN_EQUAL, &[ty_bool, c_ge_x, px_i32, cx0]);
    let c_lt_r = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, c_lt_r, px_i32, cx1]);
    let c_ge_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_GREATER_THAN_EQUAL, &[ty_bool, c_ge_y, py_i32, cy0]);
    let c_lt_b = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_S_LESS_THAN, &[ty_bool, c_lt_b, py_i32, cy1]);

    let c_hit_x = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, c_hit_x, c_ge_x, c_lt_r]);
    let c_hit_y = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, c_hit_y, c_ge_y, c_lt_b]);
    let c_hit = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, c_hit, c_hit_x, c_hit_y]);
    let c_flag = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_u32, c_flag, c_hit, c_1, c_0]);
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_in_clip, c_flag]);
    b.fn_words
        .push_inst(spv::OP_BRANCH, &[lbl_clip_test_merge]);

    b.fn_words
        .push_inst(spv::OP_LABEL, &[lbl_clip_test_merge]);
    let in_clip_u32 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, in_clip_u32, var_in_clip]);
    let in_clip = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_NOT_EQUAL, &[ty_bool, in_clip, in_clip_u32, c_0]);
    let hit_all = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOGICAL_AND, &[ty_bool, hit_all, hit_rect, in_clip]);

    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_hit_merge, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[hit_all, lbl_hit_then, lbl_hit_merge],
    );

    // Hit: compute coverage (1.0 for SolidRect, SDF AA for RoundedRect), then Porter-Duff blend_over.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_hit_then]);
    b.fn_words.push_inst(spv::OP_STORE, &[var_cov, cf_1]);
    let is_rounded = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_EQUAL, &[ty_bool, is_rounded, opcode, c_1]);
    b.fn_words
        .push_inst(spv::OP_SELECTION_MERGE, &[lbl_cov_merge, 0]);
    b.fn_words.push_inst(
        spv::OP_BRANCH_CONDITIONAL,
        &[is_rounded, lbl_rounded_cov, lbl_cov_merge],
    );

    // RoundedRect (opcode == 1): SDF coverage = clamp(0.5 - sdf, 0.0, 1.0).
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_rounded_cov]);
    let ptr_w4 = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w4, var_scene_ops, c_0, w4_idx],
    );
    let w4 = b.alloc_id();
    b.fn_words.push_inst(spv::OP_LOAD, &[ty_u32, w4, ptr_w4]);
    let raw_radius = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITCAST, &[ty_f32, raw_radius, w4]);

    let fx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, fx, op_x]);
    let fy = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, fy, op_y]);
    let fw = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, fw, op_w]);
    let fh = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_CONVERT_S_TO_F, &[ty_f32, fh, op_h]);

    let hw = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, hw, fw, cf_half]);
    let hh = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, hh, fh, cf_half]);
    let rcx = b.alloc_id();
    b.fn_words.push_inst(spv::OP_F_ADD, &[ty_f32, rcx, fx, hw]);
    let rcy = b.alloc_id();
    b.fn_words.push_inst(spv::OP_F_ADD, &[ty_f32, rcy, fy, hh]);

    let min_half = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, min_half, glsl_ext, spv::GLSL_FMIN, hw, hh],
    );
    let r_clamped = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[
            ty_f32,
            r_clamped,
            glsl_ext,
            spv::GLSL_FCLAMP,
            raw_radius,
            cf_0,
            min_half,
        ],
    );

    let dx_raw = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, dx_raw, fpx, rcx]);
    let dx_abs = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, dx_abs, glsl_ext, spv::GLSL_FABS, dx_raw],
    );
    let hw_mr = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, hw_mr, hw, r_clamped]);
    let qx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, qx, dx_abs, hw_mr]);

    let dy_raw = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, dy_raw, fpy, rcy]);
    let dy_abs = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, dy_abs, glsl_ext, spv::GLSL_FABS, dy_raw],
    );
    let hh_mr = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, hh_mr, hh, r_clamped]);
    let qy = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, qy, dy_abs, hh_mr]);

    let out_x = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, out_x, glsl_ext, spv::GLSL_FMAX, qx, cf_0],
    );
    let out_y = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, out_y, glsl_ext, spv::GLSL_FMAX, qy, cf_0],
    );
    let ox2 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, ox2, out_x, out_x]);
    let oy2 = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, oy2, out_y, out_y]);
    let dist_sq = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, dist_sq, ox2, oy2]);
    let outside = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, outside, glsl_ext, spv::GLSL_SQRT, dist_sq],
    );
    let max_q = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, max_q, glsl_ext, spv::GLSL_FMAX, qx, qy],
    );
    let inside = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, inside, glsl_ext, spv::GLSL_FMIN, max_q, cf_0],
    );
    let sdf_sum = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, sdf_sum, outside, inside]);
    let sdf = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, sdf, sdf_sum, r_clamped]);
    let cov_raw = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, cov_raw, cf_half, sdf]);
    let cov_clamped = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_EXT_INST,
        &[ty_f32, cov_clamped, glsl_ext, spv::GLSL_FCLAMP, cov_raw, cf_0, cf_1],
    );
    b.fn_words
        .push_inst(spv::OP_STORE, &[var_cov, cov_clamped]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_cov_merge]);

    // Porter-Duff source-over alpha blending: out = src over dst with coverage.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_cov_merge]);
    let ptr_w3 = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w3, var_scene_ops, c_0, w3_idx],
    );
    let op_color = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, op_color, ptr_w3]);
    let dst_color = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, dst_color, var_color]);
    let cov = b.alloc_id();
    b.fn_words.push_inst(spv::OP_LOAD, &[ty_f32, cov, var_cov]);

    let sr = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, op_color, 0);
    let sg = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, op_color, c_8);
    let sb = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, op_color, c_16);
    let sa_raw = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, op_color, c_24);
    let sa = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, sa, sa_raw, cov]);

    let dr = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, dst_color, 0);
    let dg = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, dst_color, c_8);
    let db = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, dst_color, c_16);
    let da = spv_unpack_ch(&mut b, ty_u32, ty_f32, c_ff, cf_inv255, dst_color, c_24);

    let inv_sa = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_SUB, &[ty_f32, inv_sa, cf_1, sa]);
    let da_inv = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_MUL, &[ty_f32, da_inv, da, inv_sa]);
    let out_a = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ADD, &[ty_f32, out_a, sa, da_inv]);

    let has_a = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_F_ORD_GREATER_THAN, &[ty_bool, has_a, out_a, cf_0]);
    let safe_a = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SELECT, &[ty_f32, safe_a, has_a, out_a, cf_1]);

    let out_r = spv_blend_rgb(&mut b, ty_f32, cf_0, sa, da_inv, has_a, safe_a, sr, dr);
    let out_g = spv_blend_rgb(&mut b, ty_f32, cf_0, sa, da_inv, has_a, safe_a, sg, dg);
    let out_b = spv_blend_rgb(&mut b, ty_f32, cf_0, sa, da_inv, has_a, safe_a, sb, db);

    let ur = spv_pack_ch(&mut b, ty_u32, ty_f32, glsl_ext, cf_0, cf_half, cf_255, out_r);
    let ug = spv_pack_ch(&mut b, ty_u32, ty_f32, glsl_ext, cf_0, cf_half, cf_255, out_g);
    let ub = spv_pack_ch(&mut b, ty_u32, ty_f32, glsl_ext, cf_0, cf_half, cf_255, out_b);
    let ua = spv_pack_ch(&mut b, ty_u32, ty_f32, glsl_ext, cf_0, cf_half, cf_255, out_a);

    let ug_sh = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ug_sh, ug, c_8]);
    let ub_sh = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ub_sh, ub, c_16]);
    let ua_sh = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ua_sh, ua, c_24]);

    let rg = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_OR, &[ty_u32, rg, ur, ug_sh]);
    let rgb = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_OR, &[ty_u32, rgb, rg, ub_sh]);
    let blended = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_BITWISE_OR, &[ty_u32, blended, rgb, ua_sh]);

    b.fn_words.push_inst(spv::OP_STORE, &[var_color, blended]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_hit_merge]);

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_hit_merge]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_after_pop]);

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_after_pop]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_after_push]);

    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_after_push]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_loop_cont]);

    // Loop continue: i += 1.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_loop_cont]);
    let next_i = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, next_i, cur_i, c_1]);
    b.fn_words.push_inst(spv::OP_STORE, &[var_i, next_i]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_loop_hdr]);

    // Loop merge: write composited pixel to Scanout[py * screen_w + px].
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_loop_merge]);
    let final_color = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_LOAD, &[ty_u32, final_color, var_color]);
    let row_off = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_MUL, &[ty_u32, row_off, py, screen_w]);
    let pixel_idx = b.alloc_id();
    b.fn_words
        .push_inst(spv::OP_I_ADD, &[ty_u32, pixel_idx, row_off, px]);
    let ptr_out = b.alloc_id();
    b.fn_words.push_inst(
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_out, var_scanout, c_0, pixel_idx],
    );
    b.fn_words
        .push_inst(spv::OP_STORE, &[ptr_out, final_color]);
    b.fn_words.push_inst(spv::OP_BRANCH, &[lbl_exit]);

    // Exit block.
    b.fn_words.push_inst(spv::OP_LABEL, &[lbl_exit]);
    b.fn_words.push_inst(spv::OP_RETURN, &[]);
    b.fn_words.push_inst(spv::OP_FUNCTION_END, &[]);

    b.finish()
}

const COMPOSITOR_SPV_RAW: ([u32; MAX_SPV_WORDS], usize) = build_compositor_spv_const();
const COMPOSITOR_SPV_LEN: usize = COMPOSITOR_SPV_RAW.1;

static COMPOSITOR_SPV_WORDS: [u32; COMPOSITOR_SPV_LEN] = {
    let mut arr = [0u32; COMPOSITOR_SPV_LEN];
    let mut i = 0;
    while i < COMPOSITOR_SPV_LEN {
        arr[i] = COMPOSITOR_SPV_RAW.0[i];
        i += 1;
    }
    arr
};

static COMPOSITOR_SPV_BYTES: [u8; COMPOSITOR_SPV_LEN * 4] = {
    let mut arr = [0u8; COMPOSITOR_SPV_LEN * 4];
    let mut i = 0;
    while i < COMPOSITOR_SPV_LEN {
        let le = COMPOSITOR_SPV_WORDS[i].to_le_bytes();
        arr[i * 4] = le[0];
        arr[i * 4 + 1] = le[1];
        arr[i * 4 + 2] = le[2];
        arr[i * 4 + 3] = le[3];
        i += 1;
    }
    arr
};

/// Return a cached `'static` slice of the SPIR-V 1.5 `GLCompute` single-pass compositor
/// shader (`LocalSize 16 16 1`).
///
/// Descriptor bindings (Descriptor Set 0):
/// - Binding 0 (`SceneOps` SSBO, readonly): flat `u32[]` (8 words per [`SceneOp`])
/// - Binding 1 (`TileBins` SSBO, readonly): flat `u32[]` (`(offset, count)` table + op indices)
/// - Binding 2 (`Scanout` SSBO, write): flat `u32[]` (packed RGBA8 framebuffer)
/// - Binding 3 (`Params` SSBO, readonly): `{ screen_width, screen_height, tiles_x, tiles_y, clear_color }`
///
/// Shader features:
/// - Proper signed `i16` sign-extension for `SceneOp` `(x, y)` coordinates (`OpShiftLeftLogical` +
///   `OpShiftRightArithmetic` + `OpSGreaterThanEqual`/`OpSLessThan`), so partially offscreen windows
///   at negative coordinates render accurately.
/// - Loads word 0 (`opcode | flags << 16`) for opcode dispatch (`SolidRect`, `RoundedRect` SDF AA,
///   `ClipPush` / `ClipPop` with an 8-level clip stack).
/// - Exact Porter-Duff source-over straight-alpha blending instead of blind overwrite.
///
/// Built at compile time into `.rodata` — zero heap allocations, zero locks, zero `unsafe`.
#[inline]
pub fn compositor_spv_words() -> &'static [u32] {
    &COMPOSITOR_SPV_WORDS
}

/// Return a cached `'static` little-endian byte slice of the SPIR-V 1.5 compositor shader
/// (`compositor_spv_words().len() * 4` bytes) with zero heap allocations and zero `unsafe`.
#[inline]
pub fn compositor_spv_bytes() -> &'static [u8] {
    &COMPOSITOR_SPV_BYTES
}

/// Copy the cached SPIR-V 1.5 compositor shader words into a caller-owned buffer,
/// reusing `out`'s existing capacity (zero allocations once `out.capacity() >= words.len()`).
pub fn emit_compositor_spv_into(out: &mut Vec<u32>) {
    let words = compositor_spv_words();
    out.clear();
    if out.capacity() < words.len() {
        out.reserve(words.len() - out.capacity());
    }
    out.extend_from_slice(words);
}

/// Copy the cached SPIR-V 1.5 compositor shader little-endian bytes into a caller-owned buffer,
/// reusing `out`'s existing capacity.
pub fn emit_compositor_spv_bytes_into(out: &mut Vec<u8>) {
    let bytes = compositor_spv_bytes();
    out.clear();
    if out.capacity() < bytes.len() {
        out.reserve(bytes.len() - out.capacity());
    }
    out.extend_from_slice(bytes);
}

/// Emit a valid SPIR-V 1.5 `GLCompute` single-pass compositor shader (`LocalSize 16 16 1`)
/// as an owned `Vec<u32>`.
///
/// Backed by [`compositor_spv_words`] so the SPIR-V module is built at compile time.
/// Prefer [`compositor_spv_words`] or [`emit_compositor_spv_into`] on hot paths.
pub fn emit_compositor_spv_words() -> Vec<u32> {
    compositor_spv_words().to_vec()
}

/// Emit the SPIR-V 1.5 compositor shader as little-endian bytes (`words.len() * 4`).
///
/// Backed by [`compositor_spv_bytes`] so the SPIR-V module is built at compile time.
/// Prefer [`compositor_spv_bytes`] or [`emit_compositor_spv_bytes_into`] on hot paths.
pub fn emit_compositor_spv_bytes() -> Vec<u8> {
    compositor_spv_bytes().to_vec()
}

/// Summary extracted by [`validate_spirv_module`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvModuleInfo {
    pub version_major: u8,
    pub version_minor: u8,
    pub id_bound: u32,
    pub instruction_count: usize,
    pub entry_point_name: String,
    pub local_size: [u32; 3],
}

/// Errors detected by [`validate_spirv_module`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpirvError {
    TooShort,
    BadMagic(u32),
    UnsupportedVersion(u32),
    ZeroBound,
    NonZeroSchema(u32),
    TruncatedInstruction { word_offset: usize },
    ZeroWordCount { word_offset: usize },
    MissingShaderCapability,
    MissingMemoryModel,
    MissingComputeEntryPoint,
    MissingLocalSize,
    UnclosedFunction,
}

/// Structurally validate a SPIR-V 1.5 compute shader word stream.
pub fn validate_spirv_module(words: &[u32]) -> Result<SpirvModuleInfo, SpirvError> {
    if words.len() < 5 {
        return Err(SpirvError::TooShort);
    }
    if words[0] != SPIRV_MAGIC {
        return Err(SpirvError::BadMagic(words[0]));
    }
    let version = words[1];
    let version_major = ((version >> 16) & 0xFF) as u8;
    let version_minor = ((version >> 8) & 0xFF) as u8;
    if version_major != 1 || version_minor < 5 {
        return Err(SpirvError::UnsupportedVersion(version));
    }
    let id_bound = words[3];
    if id_bound == 0 {
        return Err(SpirvError::ZeroBound);
    }
    if words[4] != 0 {
        return Err(SpirvError::NonZeroSchema(words[4]));
    }

    let mut has_shader_cap = false;
    let mut has_mem_model = false;
    let mut entry_point_slice: Option<&[u32]> = None;
    let mut local_size: Option<[u32; 3]> = None;
    let mut in_function = false;
    let mut instruction_count = 0usize;

    let total_words = words.len();
    let mut pos = 5usize;
    while pos < total_words {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let next_pos = pos.wrapping_add(wc);
        if next_pos <= pos || next_pos > total_words {
            return Err(if wc == 0 {
                SpirvError::ZeroWordCount { word_offset: pos }
            } else {
                SpirvError::TruncatedInstruction { word_offset: pos }
            });
        }
        let opcode = (head & 0xFFFF) as u16;
        instruction_count += 1;

        // All structurally validated opcodes are <= 56 (OP_FUNCTION_END), skipping
        // >95% of instructions in a single branchless range test.
        if opcode <= spv::OP_FUNCTION_END {
            let ops = &words[pos + 1..next_pos];
            match opcode {
                spv::OP_CAPABILITY if ops.first() == Some(&spv::CAP_SHADER) => {
                    has_shader_cap = true;
                }
                spv::OP_MEMORY_MODEL
                    if ops.len() >= 2
                        && ops[0] == spv::ADDR_LOGICAL
                        && ops[1] == spv::MEM_GLSL450 =>
                {
                    has_mem_model = true;
                }
                spv::OP_ENTRY_POINT
                    if ops.len() >= 3 && ops[0] == spv::EXEC_MODEL_GL_COMPUTE =>
                {
                    entry_point_slice = Some(&ops[2..]);
                }
                spv::OP_EXECUTION_MODE
                    if ops.len() >= 5 && ops[1] == spv::EXEC_MODE_LOCAL_SIZE =>
                {
                    local_size = Some([ops[2], ops[3], ops[4]]);
                }
                spv::OP_FUNCTION => {
                    in_function = true;
                }
                spv::OP_FUNCTION_END => {
                    in_function = false;
                }
                _ => {}
            }
        }

        pos = next_pos;
    }

    if !has_shader_cap {
        return Err(SpirvError::MissingShaderCapability);
    }
    if !has_mem_model {
        return Err(SpirvError::MissingMemoryModel);
    }
    let entry_point_name = match entry_point_slice {
        Some(name_words) => {
            let mut name_bytes = Vec::with_capacity(name_words.len().min(16) * 4);
            'decode: for &w in name_words {
                for b in w.to_le_bytes() {
                    if b == 0 {
                        break 'decode;
                    }
                    name_bytes.push(b);
                }
            }
            String::from_utf8(name_bytes).map_err(|_| SpirvError::MissingComputeEntryPoint)?
        }
        None => return Err(SpirvError::MissingComputeEntryPoint),
    };
    let Some(local_size) = local_size else {
        return Err(SpirvError::MissingLocalSize);
    };
    if in_function {
        return Err(SpirvError::UnclosedFunction);
    }

    Ok(SpirvModuleInfo {
        version_major,
        version_minor,
        id_bound,
        instruction_count,
        entry_point_name,
        local_size,
    })
}

// ============================================================================
// Pure-Rust `no_std` Software Reference Rasterizer
// ============================================================================

#[inline]
fn abs_f32(x: f32) -> f32 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    min_f32(max_f32(x, lo), hi)
}

#[inline]
fn sanitize_nonneg_f32(x: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        0.0
    }
}

/// Pure-core IEEE-754 `sqrt(f32)` via 4 Newton-Raphson iterations (exact to <1 ULP,
/// hardened against `NaN`, `-0.0`, negative values, and `+Inf`).
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if !(x > 0.0) {
        return 0.0;
    }
    if !x.is_finite() {
        return f32::INFINITY;
    }
    // Initial guess from half exponent.
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Precomputed rounded-rectangle SDF parameters hoisted outside the pixel loop.
#[derive(Clone, Copy)]
struct RoundedRectParams {
    cx: f32,
    cy: f32,
    hw_mr: f32,
    hh_mr: f32,
    r: f32,
}

impl RoundedRectParams {
    #[inline]
    fn new(rect: RectI32, radius: f32) -> Self {
        let hw = (rect.w as f32) * 0.5;
        let hh = (rect.h as f32) * 0.5;
        let cx = (rect.x as f32) + hw;
        let cy = (rect.y as f32) + hh;
        let r = clamp_f32(sanitize_nonneg_f32(radius), 0.0, min_f32(hw, hh));
        Self {
            cx,
            cy,
            hw_mr: hw - r,
            hh_mr: hh - r,
            r,
        }
    }

    /// Evaluate exact SDF at `(px, py)`. Skips `sqrt_f32` whenever `qx <= 0 || qy <= 0`
    /// (>90% of pixels, algebraically identical to `sqrt(max(qx,0)^2 + max(qy,0)^2) + min(max(qx,qy),0) - r`).
    #[inline]
    fn sdf(&self, px: f32, py: f32) -> f32 {
        let qx = abs_f32(px - self.cx) - self.hw_mr;
        let qy = abs_f32(py - self.cy) - self.hh_mr;
        if qx > 0.0 && qy > 0.0 {
            sqrt_f32(qx * qx + qy * qy) - self.r
        } else {
            max_f32(qx, qy) - self.r
        }
    }

    /// Evaluate exact SDF given precomputed row `qy = |py - cy| - hh_mr`.
    #[inline]
    fn sdf_with_qy(&self, px: f32, qy: f32) -> f32 {
        let qx = abs_f32(px - self.cx) - self.hw_mr;
        if qx > 0.0 && qy > 0.0 {
            sqrt_f32(qx * qx + qy * qy) - self.r
        } else {
            max_f32(qx, qy) - self.r
        }
    }
}

/// Exact division by 255 with round-to-nearest for `x in 0..=65025`: `(x + 127) / 255`.
#[inline]
const fn div_255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

/// Porter-Duff source-over blending (straight alpha) with exact integer rounding.
#[inline]
pub fn blend_over(dst: Rgba8, src: Rgba8) -> Rgba8 {
    if src.a == 0 {
        return dst;
    }
    if src.a == 255 {
        return src;
    }
    let sa = src.a as u32;
    let inv_sa = 255 - sa;

    // Fast division-free path for opaque destination (99% of compositing over wallpaper/clear).
    if dst.a == 255 {
        return Rgba8::new(
            div_255_round((src.r as u32) * sa + (dst.r as u32) * inv_sa) as u8,
            div_255_round((src.g as u32) * sa + (dst.g as u32) * inv_sa) as u8,
            div_255_round((src.b as u32) * sa + (dst.b as u32) * inv_sa) as u8,
            255,
        );
    }

    let da = dst.a as u32;
    let da_inv = div_255_round(da * inv_sa);
    let out_a = sa + da_inv;
    if out_a == 0 {
        return Rgba8::TRANSPARENT;
    }
    let half_out = out_a >> 1;
    let blend_ch = |sc: u8, dc: u8| -> u8 {
        let num = (sc as u32) * sa + ((dc as u32) * da * inv_sa + 127) / 255;
        ((num + half_out) / out_a).min(255) as u8
    };
    Rgba8::new(
        blend_ch(src.r, dst.r),
        blend_ch(src.g, dst.g),
        blend_ch(src.b, dst.b),
        out_a.min(255) as u8,
    )
}

#[inline]
fn scale_alpha(c: Rgba8, coverage: f32) -> Rgba8 {
    let a = clamp_f32((c.a as f32) * coverage + 0.5, 0.0, 255.0) as u8;
    Rgba8::new(c.r, c.g, c.b, a)
}

/// Deterministic surface color derived from a zero-copy [`GpuCapHandle`] for software testing.
#[inline]
fn deterministic_surface_color(op: &SceneOp) -> Rgba8 {
    let cap = op.gpu_cap_handle().map(|c| c.raw()).unwrap_or(0);
    let r = ((cap.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16) & 0xFF) as u8;
    let g = ((cap.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 24) & 0xFF) as u8;
    let b = ((cap.wrapping_mul(0x94D0_49BB_1331_11EB) >> 32) & 0xFF) as u8;
    let a = if op.is_opaque() { 255 } else { 220 };
    Rgba8::new(r, g, b, a)
}

/// Clip entry on the reference rasterizer's inline clip stack.
#[derive(Clone, Copy)]
struct ClipEntry {
    rect: RectI32,
    radius: f32,
    params: RoundedRectParams,
}

impl ClipEntry {
    const EMPTY: Self = Self {
        rect: RectI32::EMPTY,
        radius: 0.0,
        params: RoundedRectParams {
            cx: 0.0,
            cy: 0.0,
            hw_mr: 0.0,
            hh_mr: 0.0,
            r: 0.0,
        },
    };
}

/// Zero-allocation (up to depth 16) clip stack for `reference_render_tile`.
struct InlineClipStack {
    inline: [ClipEntry; 16],
    len: usize,
    overflow: Vec<ClipEntry>,
    rounded_count: usize,
}

impl InlineClipStack {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [ClipEntry::EMPTY; 16],
            len: 0,
            overflow: Vec::new(),
            rounded_count: 0,
        }
    }

    #[inline]
    fn current_rect(&self, fallback: RectI32) -> RectI32 {
        if self.len == 0 {
            fallback
        } else if self.len <= 16 {
            self.inline[self.len - 1].rect
        } else {
            self.overflow[self.len - 17].rect
        }
    }

    #[inline]
    fn has_rounded(&self) -> bool {
        self.rounded_count > 0
    }

    #[inline]
    fn push(&mut self, raw: RectI32, raw_radius: f32) {
        let radius = sanitize_nonneg_f32(raw_radius);
        let rect = if self.len == 0 {
            raw
        } else {
            self.current_rect(raw).intersect(raw)
        };
        let entry = ClipEntry {
            rect,
            radius,
            params: RoundedRectParams::new(rect, radius),
        };
        if radius > 0.0 {
            self.rounded_count += 1;
        }
        if self.len < 16 {
            self.inline[self.len] = entry;
        } else {
            self.overflow.push(entry);
        }
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) {
        if self.len == 0 {
            return;
        }
        self.len -= 1;
        let popped = if self.len < 16 {
            self.inline[self.len]
        } else {
            self.overflow.pop().unwrap_or(ClipEntry::EMPTY)
        };
        if popped.radius > 0.0 {
            self.rounded_count = self.rounded_count.saturating_sub(1);
        }
    }

    /// Evaluate rounded clip coverage for pixel `(px, py)` (caller already clipped to `current_rect`).
    #[inline]
    fn eval_rounded_cov(&self, px: i32, py: i32) -> f32 {
        let mut cov = 1.0f32;
        let fpx = px as f32 + 0.5;
        let fpy = py as f32 + 0.5;
        let inline_n = self.len.min(16);
        for entry in &self.inline[..inline_n] {
            if entry.radius > 0.0 {
                let c = clamp_f32(0.5 - entry.params.sdf(fpx, fpy), 0.0, 1.0);
                cov = min_f32(cov, c);
                if cov <= 0.0 {
                    return 0.0;
                }
            }
        }
        for entry in &self.overflow {
            if entry.radius > 0.0 {
                let c = clamp_f32(0.5 - entry.params.sdf(fpx, fpy), 0.0, 1.0);
                cov = min_f32(cov, c);
                if cov <= 0.0 {
                    return 0.0;
                }
            }
        }
        cov
    }
}

/// Convert a screen-space rectangle intersected with `tile_rect` into local tile coords `(lx0, ly0, lx1, ly1)`.
#[inline]
fn local_tile_span(rect: RectI32, base_x: i32, base_y: i32) -> (usize, usize, usize, usize) {
    if rect.is_empty() {
        return (0, 0, 0, 0);
    }
    let lx0 = (rect.x - base_x).clamp(0, 16) as usize;
    let ly0 = (rect.y - base_y).clamp(0, 16) as usize;
    let lx1 = (rect.right() - base_x).clamp(0, 16) as usize;
    let ly1 = (rect.bottom() - base_y).clamp(0, 16) as usize;
    (lx0, ly0, lx1, ly1)
}

/// Render a single `16×16` tile (`256` RGBA8 pixels, row-major) using the pure-Rust
/// reference rasterizer. Evaluates all binned ops for `(tile_x, tile_y)` in painter's
/// order with exact alpha blending, rounded-corner SDFs, clipping, gradients,
/// drop shadows, and backdrop blur.
pub fn reference_render_tile(
    grid: &TileGrid,
    tile_x: u32,
    tile_y: u32,
    clear_color: Rgba8,
) -> [Rgba8; 256] {
    let mut pixels = [clear_color; 256];
    let Some(tile) = grid.tile(tile_x, tile_y) else {
        return pixels;
    };
    if tile.op_indices.is_empty() {
        return pixels;
    }

    let base_x = (tile_x as i32).saturating_mul(TILE_SIZE as i32);
    let base_y = (tile_y as i32).saturating_mul(TILE_SIZE as i32);
    let tile_rect = RectI32::new(base_x, base_y, TILE_SIZE, TILE_SIZE);
    let mut clip_stack: Option<InlineClipStack> = None;

    for &op_idx in &tile.op_indices {
        let Some(op) = grid.global_ops.get(op_idx as usize) else {
            continue;
        };
        let Some(kind) = op.kind() else {
            continue;
        };

        match kind {
            SceneOpKind::ClipPush => {
                clip_stack
                    .get_or_insert_with(InlineClipStack::new)
                    .push(op.bounds(), op.corner_radius());
                continue;
            }
            SceneOpKind::ClipPop => {
                if let Some(cs) = clip_stack.as_mut() {
                    cs.pop();
                }
                continue;
            }
            _ => {}
        }

        let (active_clip, has_rounded_clip) = match clip_stack.as_ref() {
            Some(cs) if cs.len > 0 => (cs.current_rect(tile_rect).intersect(tile_rect), cs.has_rounded()),
            _ => (tile_rect, false),
        };
        if active_clip.is_empty() {
            continue;
        }

        match kind {
            SceneOpKind::SolidRect | SceneOpKind::MsdfGlyphRun => {
                let eff = op.bounds().intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let color = op.primary_color();
                if color.a == 0 {
                    continue;
                }
                if !has_rounded_clip {
                    if color.a == 255 {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            pixels[row + lx0..row + lx1].fill(color);
                        }
                    } else {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            for p in &mut pixels[row + lx0..row + lx1] {
                                *p = blend_over(*p, color);
                            }
                        }
                    }
                } else if let Some(cs) = clip_stack.as_ref() {
                    for ly in ly0..ly1 {
                        let py = base_y + ly as i32;
                        let row = ly * 16;
                        for lx in lx0..lx1 {
                            let clip_cov = cs.eval_rounded_cov(base_x + lx as i32, py);
                            if clip_cov > 0.0 {
                                pixels[row + lx] =
                                    blend_over(pixels[row + lx], scale_alpha(color, clip_cov));
                            }
                        }
                    }
                }
            }
            SceneOpKind::RoundedRect => {
                let rect = op.bounds();
                let eff = rect.intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let radius = sanitize_nonneg_f32(op.corner_radius());
                let border_w = sanitize_nonneg_f32(f32::from_bits(op.payload[3]));
                let fill_color = op.primary_color();
                let border_color = Rgba8::from_u32(op.payload[2]);

                if radius <= 0.0 && border_w <= 0.0 && !has_rounded_clip {
                    if fill_color.a == 255 {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            pixels[row + lx0..row + lx1].fill(fill_color);
                        }
                    } else if fill_color.a > 0 {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            for p in &mut pixels[row + lx0..row + lx1] {
                                *p = blend_over(*p, fill_color);
                            }
                        }
                    }
                    continue;
                }

                let params = RoundedRectParams::new(rect, radius);
                let neg_border_w = -border_w;
                // Interior tile fast path: entire clipped tile span lies strictly inside
                // the rounded rectangle's interior (no AA edge, no border)!
                let interior_margin = max_f32(border_w, 0.5);
                if !has_rounded_clip {
                    let tx_min = (base_x + lx0 as i32) as f32 + 0.5;
                    let tx_max = (base_x + (lx1 - 1) as i32) as f32 + 0.5;
                    let ty_min = (base_y + ly0 as i32) as f32 + 0.5;
                    let ty_max = (base_y + (ly1 - 1) as i32) as f32 + 0.5;
                    let max_dx = max_f32(abs_f32(tx_min - params.cx), abs_f32(tx_max - params.cx));
                    let max_dy = max_f32(abs_f32(ty_min - params.cy), abs_f32(ty_max - params.cy));
                    let worst_qx = max_dx - params.hw_mr;
                    let worst_qy = max_dy - params.hh_mr;
                    if worst_qx <= 0.0
                        && worst_qy <= 0.0
                        && (max_f32(worst_qx, worst_qy) - params.r) <= -interior_margin
                    {
                        if fill_color.a == 255 {
                            for ly in ly0..ly1 {
                                let row = ly * 16;
                                pixels[row + lx0..row + lx1].fill(fill_color);
                            }
                        } else if fill_color.a > 0 {
                            for ly in ly0..ly1 {
                                let row = ly * 16;
                                for p in &mut pixels[row + lx0..row + lx1] {
                                    *p = blend_over(*p, fill_color);
                                }
                            }
                        }
                        continue;
                    }
                }

                for ly in ly0..ly1 {
                    let py = base_y + ly as i32;
                    let qy = abs_f32((py as f32 + 0.5) - params.cy) - params.hh_mr;
                    let row = ly * 16;
                    for lx in lx0..lx1 {
                        let px = base_x + lx as i32;
                        let clip_cov = if has_rounded_clip {
                            let c = clip_stack
                                .as_ref()
                                .map_or(1.0, |cs| cs.eval_rounded_cov(px, py));
                            if c <= 0.0 {
                                continue;
                            }
                            c
                        } else {
                            1.0
                        };
                        let sdf = params.sdf_with_qy(px as f32 + 0.5, qy);
                        let cov = if radius > 0.0 {
                            clamp_f32(0.5 - sdf, 0.0, 1.0) * clip_cov
                        } else {
                            clip_cov
                        };
                        if cov <= 0.0 {
                            continue;
                        }
                        let color = if border_w > 0.0 && sdf > neg_border_w {
                            border_color
                        } else {
                            fill_color
                        };
                        let src = if cov >= 1.0 {
                            color
                        } else {
                            scale_alpha(color, cov)
                        };
                        pixels[row + lx] = blend_over(pixels[row + lx], src);
                    }
                }
            }
            SceneOpKind::LinearGradient => {
                let rect = op.bounds();
                let eff = rect.intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let c0 = Rgba8::from_u32(op.payload[0]);
                let c1 = Rgba8::from_u32(op.payload[1]);
                let raw_dx = f32::from_bits(op.payload[2]);
                let raw_dy = f32::from_bits(op.payload[3]);
                let dx = if raw_dx.is_finite() { raw_dx } else { 0.0 };
                let dy = if raw_dy.is_finite() { raw_dy } else { 0.0 };
                let dx_over_w = if rect.w > 0 { dx / (rect.w as f32) } else { 0.0 };
                let dy_over_h = if rect.h > 0 { dy / (rect.h as f32) } else { 0.0 };
                let r0 = c0.r as f32;
                let g0 = c0.g as f32;
                let b0 = c0.b as f32;
                let a0 = c0.a as f32;
                let dr = (c1.r as f32) - r0;
                let dg = (c1.g as f32) - g0;
                let db = (c1.b as f32) - b0;
                let da = (c1.a as f32) - a0;

                // Pure horizontal gradient fast path (dy == 0, no rounded clip):
                // compute 1 scanline of colors and broadcast across all rows!
                if !has_rounded_clip && dy == 0.0 {
                    let mut row_colors = [Rgba8::TRANSPARENT; 16];
                    let opaque_grad = c0.a == 255 && c1.a == 255;
                    for lx in lx0..lx1 {
                        let px = base_x + lx as i32;
                        let t = clamp_f32(((px - rect.x) as f32) * dx_over_w, 0.0, 1.0);
                        row_colors[lx] = Rgba8::new(
                            clamp_f32(r0 + dr * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(g0 + dg * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(b0 + db * t + 0.5, 0.0, 255.0) as u8,
                            if opaque_grad {
                                255
                            } else {
                                clamp_f32(a0 + da * t + 0.5, 0.0, 255.0) as u8
                            },
                        );
                    }
                    if opaque_grad {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            pixels[row + lx0..row + lx1].copy_from_slice(&row_colors[lx0..lx1]);
                        }
                    } else {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            for lx in lx0..lx1 {
                                pixels[row + lx] = blend_over(pixels[row + lx], row_colors[lx]);
                            }
                        }
                    }
                    continue;
                }

                // Pure vertical gradient fast path (dx == 0, no rounded clip):
                // 1 color evaluation per scanline!
                if !has_rounded_clip && dx == 0.0 {
                    let opaque_grad = c0.a == 255 && c1.a == 255;
                    for ly in ly0..ly1 {
                        let py = base_y + ly as i32;
                        let t = clamp_f32(((py - rect.y) as f32) * dy_over_h, 0.0, 1.0);
                        let grad = Rgba8::new(
                            clamp_f32(r0 + dr * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(g0 + dg * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(b0 + db * t + 0.5, 0.0, 255.0) as u8,
                            if opaque_grad {
                                255
                            } else {
                                clamp_f32(a0 + da * t + 0.5, 0.0, 255.0) as u8
                            },
                        );
                        let row = ly * 16;
                        if opaque_grad {
                            pixels[row + lx0..row + lx1].fill(grad);
                        } else {
                            for p in &mut pixels[row + lx0..row + lx1] {
                                *p = blend_over(*p, grad);
                            }
                        }
                    }
                    continue;
                }

                for ly in ly0..ly1 {
                    let py = base_y + ly as i32;
                    let tv = ((py - rect.y) as f32) * dy_over_h;
                    let row = ly * 16;
                    for lx in lx0..lx1 {
                        let px = base_x + lx as i32;
                        let clip_cov = if has_rounded_clip {
                            let c = clip_stack
                                .as_ref()
                                .map_or(1.0, |cs| cs.eval_rounded_cov(px, py));
                            if c <= 0.0 {
                                continue;
                            }
                            c
                        } else {
                            1.0
                        };
                        let t = clamp_f32(((px - rect.x) as f32) * dx_over_w + tv, 0.0, 1.0);
                        let grad = Rgba8::new(
                            clamp_f32(r0 + dr * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(g0 + dg * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(b0 + db * t + 0.5, 0.0, 255.0) as u8,
                            clamp_f32(a0 + da * t + 0.5, 0.0, 255.0) as u8,
                        );
                        let src = if has_rounded_clip {
                            scale_alpha(grad, clip_cov)
                        } else {
                            grad
                        };
                        pixels[row + lx] = blend_over(pixels[row + lx], src);
                    }
                }
            }
            SceneOpKind::DropShadow => {
                let eff = op.visual_bounds().intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let raw_blur = f32::from_bits(op.payload[1]);
                let blur = if raw_blur.is_finite() {
                    max_f32(raw_blur, 1.0)
                } else {
                    1.0
                };
                let inv_blur = 1.0 / blur;
                let radius = sanitize_nonneg_f32(f32::from_bits(op.payload[2]));
                let off_x = (op.payload[3] & 0xFFFF) as u16 as i16 as i32;
                let off_y = ((op.payload[3] >> 16) & 0xFFFF) as u16 as i16 as i32;
                let raw_spread = f32::from_bits(op.payload[4]);
                let spread = if raw_spread.is_finite() {
                    raw_spread
                } else {
                    0.0
                };
                let srect = RectI32::new(
                    (op.x as i32).saturating_add(off_x),
                    (op.y as i32).saturating_add(off_y),
                    op.w as u32,
                    op.h as u32,
                );
                let params = RoundedRectParams::new(srect, radius);
                let color = op.primary_color();

                // Interior shadow fast path: entire tile lies inside shadow core (sdf - spread <= 0 -> falloff = 1.0)!
                if !has_rounded_clip {
                    let tx_min = (base_x + lx0 as i32) as f32 + 0.5;
                    let tx_max = (base_x + (lx1 - 1) as i32) as f32 + 0.5;
                    let ty_min = (base_y + ly0 as i32) as f32 + 0.5;
                    let ty_max = (base_y + (ly1 - 1) as i32) as f32 + 0.5;
                    let max_dx = max_f32(abs_f32(tx_min - params.cx), abs_f32(tx_max - params.cx));
                    let max_dy = max_f32(abs_f32(ty_min - params.cy), abs_f32(ty_max - params.cy));
                    let worst_qx = max_dx - params.hw_mr;
                    let worst_qy = max_dy - params.hh_mr;
                    if worst_qx <= 0.0
                        && worst_qy <= 0.0
                        && (max_f32(worst_qx, worst_qy) - params.r - spread) <= 0.0
                    {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            for p in &mut pixels[row + lx0..row + lx1] {
                                *p = blend_over(*p, color);
                            }
                        }
                        continue;
                    }
                }

                for ly in ly0..ly1 {
                    let py = base_y + ly as i32;
                    let qy = abs_f32((py as f32 + 0.5) - params.cy) - params.hh_mr;
                    let row = ly * 16;
                    for lx in lx0..lx1 {
                        let px = base_x + lx as i32;
                        let clip_cov = if has_rounded_clip {
                            let c = clip_stack
                                .as_ref()
                                .map_or(1.0, |cs| cs.eval_rounded_cov(px, py));
                            if c <= 0.0 {
                                continue;
                            }
                            c
                        } else {
                            1.0
                        };
                        let sdf = params.sdf_with_qy(px as f32 + 0.5, qy) - spread;
                        if sdf >= blur {
                            continue;
                        }
                        let falloff = if sdf <= 0.0 {
                            1.0
                        } else {
                            clamp_f32(1.0 - sdf * inv_blur, 0.0, 1.0)
                        };
                        let src = scale_alpha(color, falloff * falloff * clip_cov);
                        pixels[row + lx] = blend_over(pixels[row + lx], src);
                    }
                }
            }
            SceneOpKind::VideoSurfaceRef | SceneOpKind::Viewport3dRef => {
                let rect = op.bounds();
                let eff = rect.intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let radius = sanitize_nonneg_f32(op.corner_radius());
                let surf_color = deterministic_surface_color(op);

                if radius <= 0.0 && !has_rounded_clip {
                    if surf_color.a == 255 {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            pixels[row + lx0..row + lx1].fill(surf_color);
                        }
                    } else {
                        for ly in ly0..ly1 {
                            let row = ly * 16;
                            for p in &mut pixels[row + lx0..row + lx1] {
                                *p = blend_over(*p, surf_color);
                            }
                        }
                    }
                    continue;
                }

                let params = RoundedRectParams::new(rect, radius);
                for ly in ly0..ly1 {
                    let py = base_y + ly as i32;
                    let qy = abs_f32((py as f32 + 0.5) - params.cy) - params.hh_mr;
                    let row = ly * 16;
                    for lx in lx0..lx1 {
                        let px = base_x + lx as i32;
                        let clip_cov = if has_rounded_clip {
                            let c = clip_stack
                                .as_ref()
                                .map_or(1.0, |cs| cs.eval_rounded_cov(px, py));
                            if c <= 0.0 {
                                continue;
                            }
                            c
                        } else {
                            1.0
                        };
                        let cov = if radius > 0.0 {
                            clamp_f32(0.5 - params.sdf_with_qy(px as f32 + 0.5, qy), 0.0, 1.0)
                                * clip_cov
                        } else {
                            clip_cov
                        };
                        if cov > 0.0 {
                            let src = if cov >= 1.0 {
                                surf_color
                            } else {
                                scale_alpha(surf_color, cov)
                            };
                            pixels[row + lx] = blend_over(pixels[row + lx], src);
                        }
                    }
                }
            }
            SceneOpKind::BackdropBlur => {
                let rect = op.bounds();
                let eff = rect.intersect(active_clip);
                let (lx0, ly0, lx1, ly1) = local_tile_span(eff, base_x, base_y);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let radius = sanitize_nonneg_f32(op.corner_radius());
                let tint = op.primary_color();
                let params = RoundedRectParams::new(rect, radius);

                // Rolling 3-row horizontal 3-tap sum (384 bytes on stack vs 2 KiB full tile).
                // Note: row `yp = ly + 1` is always read BEFORE row `ly` is modified, so
                // `h_prev`/`h_curr`/`h_next` reflect the exact pre-blur tile snapshot without copying `pixels`.
                #[inline]
                fn compute_hrow(
                    src: &[Rgba8; 256],
                    y: usize,
                    lx0: usize,
                    lx1: usize,
                    dst: &mut [[u16; 4]; 16],
                ) {
                    let row = y * 16;
                    for x in lx0..lx1 {
                        let xm = if x == 0 { 0 } else { x - 1 };
                        let xp = if x == 15 { 15 } else { x + 1 };
                        let c0 = src[row + xm];
                        let c1 = src[row + x];
                        let c2 = src[row + xp];
                        dst[x] = [
                            c0.r as u16 + c1.r as u16 + c2.r as u16,
                            c0.g as u16 + c1.g as u16 + c2.g as u16,
                            c0.b as u16 + c1.b as u16 + c2.b as u16,
                            c0.a as u16 + c1.a as u16 + c2.a as u16,
                        ];
                    }
                }
                // Check if entire tile span is strictly inside the rounded rect (cov == 1.0).
                let interior_full = if !has_rounded_clip {
                    if radius <= 0.0 {
                        true
                    } else {
                        let tx_min = (base_x + lx0 as i32) as f32 + 0.5;
                        let tx_max = (base_x + (lx1 - 1) as i32) as f32 + 0.5;
                        let ty_min = (base_y + ly0 as i32) as f32 + 0.5;
                        let ty_max = (base_y + (ly1 - 1) as i32) as f32 + 0.5;
                        let max_dx =
                            max_f32(abs_f32(tx_min - params.cx), abs_f32(tx_max - params.cx));
                        let max_dy =
                            max_f32(abs_f32(ty_min - params.cy), abs_f32(ty_max - params.cy));
                        let worst_qx = max_dx - params.hw_mr;
                        let worst_qy = max_dy - params.hh_mr;
                        worst_qx <= 0.0
                            && worst_qy <= 0.0
                            && (max_f32(worst_qx, worst_qy) - params.r) <= -0.5
                    }
                } else {
                    false
                };

                let mut h_prev = [[0u16; 4]; 16];
                let mut h_curr = [[0u16; 4]; 16];
                let mut h_next = [[0u16; 4]; 16];
                compute_hrow(&pixels, ly0.saturating_sub(1), lx0, lx1, &mut h_prev);
                compute_hrow(&pixels, ly0, lx0, lx1, &mut h_curr);

                for ly in ly0..ly1 {
                    let yp = if ly == 15 { 15 } else { ly + 1 };
                    if yp == ly {
                        h_next = h_curr;
                    } else {
                        compute_hrow(&pixels, yp, lx0, lx1, &mut h_next);
                    }
                    let r0 = ly * 16;
                    if interior_full {
                        for lx in lx0..lx1 {
                            let a = h_prev[lx];
                            let b = h_curr[lx];
                            let c = h_next[lx];
                            let blurred = Rgba8::new(
                                ((a[0] as u32 + b[0] as u32 + c[0] as u32) / 9) as u8,
                                ((a[1] as u32 + b[1] as u32 + c[1] as u32) / 9) as u8,
                                ((a[2] as u32 + b[2] as u32 + c[2] as u32) / 9) as u8,
                                ((a[3] as u32 + b[3] as u32 + c[3] as u32) / 9) as u8,
                            );
                            let tinted = blend_over(blurred, tint);
                            pixels[r0 + lx] = blend_over(pixels[r0 + lx], tinted);
                        }
                    } else {
                        let py = base_y + ly as i32;
                        let qy = abs_f32((py as f32 + 0.5) - params.cy) - params.hh_mr;
                        for lx in lx0..lx1 {
                            let px = base_x + lx as i32;
                            let clip_cov = if has_rounded_clip {
                                let c = clip_stack
                                    .as_ref()
                                    .map_or(1.0, |cs| cs.eval_rounded_cov(px, py));
                                if c <= 0.0 {
                                    continue;
                                }
                                c
                            } else {
                                1.0
                            };
                            let cov = if radius > 0.0 {
                                clamp_f32(0.5 - params.sdf_with_qy(px as f32 + 0.5, qy), 0.0, 1.0)
                                    * clip_cov
                            } else {
                                clip_cov
                            };
                            if cov <= 0.0 {
                                continue;
                            }
                            let a = h_prev[lx];
                            let b = h_curr[lx];
                            let c = h_next[lx];
                            let blurred = Rgba8::new(
                                ((a[0] as u32 + b[0] as u32 + c[0] as u32) / 9) as u8,
                                ((a[1] as u32 + b[1] as u32 + c[1] as u32) / 9) as u8,
                                ((a[2] as u32 + b[2] as u32 + c[2] as u32) / 9) as u8,
                                ((a[3] as u32 + b[3] as u32 + c[3] as u32) / 9) as u8,
                            );
                            let tinted = blend_over(blurred, tint);
                            let src = if cov >= 1.0 {
                                tinted
                            } else {
                                scale_alpha(tinted, cov)
                            };
                            pixels[r0 + lx] = blend_over(pixels[r0 + lx], src);
                        }
                    }
                    h_prev = h_curr;
                    h_curr = h_next;
                }
            }
            SceneOpKind::ClipPush | SceneOpKind::ClipPop => {}
        }
    }

    pixels
}

/// Render an entire frame into a row-major `screen_width * screen_height` RGBA8 buffer
/// by evaluating each `16×16` tile via [`reference_render_tile`].
pub fn reference_render_frame(grid: &TileGrid, clear_color: Rgba8) -> Vec<Rgba8> {
    let w = grid.screen_width as usize;
    let h = grid.screen_height as usize;
    let Some(total_px) = w.checked_mul(h) else {
        return Vec::new();
    };
    if total_px == 0 {
        return Vec::new();
    }
    let mut fb = vec![clear_color; total_px];

    for ty in 0..grid.tiles_y {
        let base_y = (ty as usize) * (TILE_SIZE as usize);
        if base_y >= h {
            break;
        }
        let rows = (h - base_y).min(TILE_SIZE as usize);
        for tx in 0..grid.tiles_x {
            let base_x = (tx as usize) * (TILE_SIZE as usize);
            if base_x >= w {
                break;
            }
            // Skip tiles with 0 ops (framebuffer is already filled with `clear_color`).
            let Some(tile) = grid.tile(tx, ty) else {
                continue;
            };
            if tile.op_indices.is_empty() {
                continue;
            }
            let tile_pixels = reference_render_tile(grid, tx, ty, clear_color);
            let cols = (w - base_x).min(TILE_SIZE as usize);
            for ly in 0..rows {
                let dst_start = (base_y + ly) * w + base_x;
                let src_start = ly * 16;
                fb[dst_start..dst_start + cols]
                    .copy_from_slice(&tile_pixels[src_start..src_start + cols]);
            }
        }
    }
    fb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{AppSceneBuffer, GpuCapHandle};
    use crate::tiler::{TileBinner, WindowLayer};

    /// Parse a SPIR-V word stream into `(opcode, operands)` tuples after the 5-word header.
    fn decode_instructions(words: &[u32]) -> Vec<(u16, &[u32])> {
        let mut out = Vec::new();
        let mut pos = 5usize;
        while pos < words.len() {
            let head = words[pos];
            let wc = (head >> 16) as usize;
            let op = (head & 0xFFFF) as u16;
            assert!(wc >= 1 && pos + wc <= words.len());
            out.push((op, &words[pos + 1..pos + wc]));
            pos += wc;
        }
        out
    }

    /// Return the result ID (if any) defined by a SPIR-V instruction we emit.
    fn result_id_of(op: u16, ops: &[u32]) -> Option<u32> {
        match op {
            // Instructions whose ResultId is operand 0 (no ResultType).
            spv::OP_EXT_INST_IMPORT
            | spv::OP_TYPE_VOID
            | spv::OP_TYPE_BOOL
            | spv::OP_TYPE_INT
            | spv::OP_TYPE_FLOAT
            | spv::OP_TYPE_VECTOR
            | spv::OP_TYPE_ARRAY
            | spv::OP_TYPE_RUNTIME_ARRAY
            | spv::OP_TYPE_STRUCT
            | spv::OP_TYPE_POINTER
            | spv::OP_TYPE_FUNCTION
            | spv::OP_LABEL => Some(ops[0]),
            // Instructions with no ResultId.
            spv::OP_CAPABILITY
            | spv::OP_MEMORY_MODEL
            | spv::OP_ENTRY_POINT
            | spv::OP_EXECUTION_MODE
            | spv::OP_NAME
            | spv::OP_DECORATE
            | spv::OP_MEMBER_DECORATE
            | spv::OP_STORE
            | spv::OP_LOOP_MERGE
            | spv::OP_SELECTION_MERGE
            | spv::OP_BRANCH
            | spv::OP_BRANCH_CONDITIONAL
            | spv::OP_RETURN
            | spv::OP_FUNCTION_END => None,
            // Standard value-producing instructions: [ResultType, ResultId, ...].
            _ => Some(ops[1]),
        }
    }

    fn is_terminator(op: u16) -> bool {
        matches!(
            op,
            spv::OP_BRANCH | spv::OP_BRANCH_CONDITIONAL | spv::OP_RETURN
        )
    }

    #[test]
    fn spirv_1_5_header_ssa_and_structured_control_flow_invariants() {
        let words = emit_compositor_spv_words();
        let info = validate_spirv_module(&words).expect("module must pass structural validation");
        assert_eq!(info.version_major, 1);
        assert_eq!(info.version_minor, 5);
        assert_eq!(info.entry_point_name, "main");
        assert_eq!(info.local_size, [16, 16, 1]);

        let id_bound = words[3];
        let insts = decode_instructions(&words);

        // 1. Verify section ordering (SPIR-V 1.5 §2.4 Logical Layout).
        let section_of = |op: u16, in_fn: bool| -> u8 {
            if in_fn || op == spv::OP_FUNCTION || op == spv::OP_FUNCTION_END {
                return 8;
            }
            match op {
                spv::OP_CAPABILITY => 0,
                spv::OP_EXT_INST_IMPORT => 1,
                spv::OP_MEMORY_MODEL => 2,
                spv::OP_ENTRY_POINT => 3,
                spv::OP_EXECUTION_MODE => 4,
                spv::OP_NAME => 5,
                spv::OP_DECORATE | spv::OP_MEMBER_DECORATE => 6,
                _ => 7, // Types, Constants, Global Variables
            }
        };

        let mut max_section = 0u8;
        let mut in_fn = false;
        let mut defined = vec![false; id_bound as usize];
        let mut labels = vec![false; id_bound as usize];

        for &(op, ops) in &insts {
            if op == spv::OP_FUNCTION {
                in_fn = true;
            }
            let sec = section_of(op, in_fn);
            assert!(
                sec >= max_section,
                "SPIR-V section ordering violation: opcode {op} (section {sec}) after section {max_section}"
            );
            max_section = sec;

            if let Some(id) = result_id_of(op, ops) {
                assert!(
                    id >= 1 && id < id_bound,
                    "result ID {id} out of bounds [1, {id_bound}) for opcode {op}"
                );
                assert!(
                    !defined[id as usize],
                    "SSA violation: duplicate definition of result ID {id}"
                );
                defined[id as usize] = true;
                if op == spv::OP_LABEL {
                    labels[id as usize] = true;
                }
            }

            if op == spv::OP_FUNCTION_END {
                in_fn = false;
            }
        }

        // 2. Verify function-body CFG, block terminators, merge instructions, and entry-block variables.
        let fn_start = insts
            .iter()
            .position(|&(op, _)| op == spv::OP_FUNCTION)
            .unwrap();
        let fn_end = insts
            .iter()
            .position(|&(op, _)| op == spv::OP_FUNCTION_END)
            .unwrap();
        let body = &insts[fn_start + 1..fn_end];

        assert_eq!(body[0].0, spv::OP_LABEL, "function must start with OpLabel");
        let mut block_index = 0usize;
        let mut in_block = false;
        let mut seen_non_var_in_entry = false;

        for idx in 0..body.len() {
            let (op, ops) = body[idx];
            if op == spv::OP_LABEL {
                assert!(
                    !in_block,
                    "previous basic block missing terminator before OpLabel {}",
                    ops[0]
                );
                in_block = true;
                block_index += 1;
                continue;
            }
            assert!(in_block, "instruction {op} outside basic block");

            if op == spv::OP_VARIABLE {
                assert_eq!(
                    block_index, 1,
                    "Function-scope OpVariable must appear only in the entry block"
                );
                assert!(
                    !seen_non_var_in_entry,
                    "Function-scope OpVariable must appear before non-variable instructions"
                );
            } else if block_index == 1 {
                seen_non_var_in_entry = true;
            }

            if op == spv::OP_SELECTION_MERGE {
                let merge_lbl = ops[0];
                assert!(
                    labels[merge_lbl as usize],
                    "invalid selection merge label {merge_lbl}"
                );
                let next_op = body[idx + 1].0;
                assert_eq!(
                    next_op,
                    spv::OP_BRANCH_CONDITIONAL,
                    "OpSelectionMerge must be immediately followed by OpBranchConditional"
                );
            }
            if op == spv::OP_LOOP_MERGE {
                let merge_lbl = ops[0];
                let cont_lbl = ops[1];
                assert!(
                    labels[merge_lbl as usize],
                    "invalid loop merge label {merge_lbl}"
                );
                assert!(
                    labels[cont_lbl as usize],
                    "invalid loop continue label {cont_lbl}"
                );
                let next_op = body[idx + 1].0;
                assert!(
                    next_op == spv::OP_BRANCH || next_op == spv::OP_BRANCH_CONDITIONAL,
                    "OpLoopMerge must be immediately followed by branch"
                );
            }

            if op == spv::OP_BRANCH {
                assert!(
                    labels[ops[0] as usize],
                    "OpBranch target {} is not a label",
                    ops[0]
                );
            }
            if op == spv::OP_BRANCH_CONDITIONAL {
                assert!(
                    labels[ops[1] as usize],
                    "true target {} is not a label",
                    ops[1]
                );
                assert!(
                    labels[ops[2] as usize],
                    "false target {} is not a label",
                    ops[2]
                );
            }

            if is_terminator(op) {
                in_block = false;
            }
        }
        assert!(!in_block, "final basic block must end with a terminator");
    }

    #[test]
    fn spirv_uses_signed_i16_decoding_alpha_blending_and_opcode_dispatch() {
        let words = emit_compositor_spv_words();
        let insts = decode_instructions(&words);

        // Must declare signed 32-bit int (OpTypeInt 32 1) and float32 (OpTypeFloat 32).
        assert!(
            insts.iter().any(|&(op, ops)| {
                op == spv::OP_TYPE_INT && ops.len() == 3 && ops[1] == 32 && ops[2] == 1
            }),
            "shader must declare signed 32-bit integer type for i16 coordinate sign-extension"
        );
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == spv::OP_TYPE_FLOAT && ops.len() == 2 && ops[1] == 32),
            "shader must declare f32 type for alpha blending and rounded-rect SDF"
        );

        // Must use arithmetic right shift + signed comparisons for (x, y) coordinates,
        // and must NOT use unsigned OpUGreaterThanEqual (opcode 174).
        let op_u_ge: u16 = 174;
        assert!(insts.iter().any(|&(op, _)| op == spv::OP_SHIFT_LEFT_LOGICAL));
        assert!(insts
            .iter()
            .any(|&(op, _)| op == spv::OP_SHIFT_RIGHT_ARITHMETIC));
        assert!(insts
            .iter()
            .any(|&(op, _)| op == spv::OP_S_GREATER_THAN_EQUAL));
        assert!(insts.iter().any(|&(op, _)| op == spv::OP_S_LESS_THAN));
        assert!(
            !insts.iter().any(|&(op, _)| op == op_u_ge),
            "shader must not use unsigned OpUGreaterThanEqual for signed coordinate bounds"
        );

        // Must emit Porter-Duff alpha blending and RoundedRect SDF extended instructions.
        assert!(insts.iter().any(|&(op, _)| op == spv::OP_F_DIV));
        assert!(insts.iter().any(|&(op, _)| op == spv::OP_BITWISE_OR));
        assert!(insts
            .iter()
            .any(|&(op, ops)| op == spv::OP_EXT_INST && ops[3] == spv::GLSL_SQRT));
        assert!(insts
            .iter()
            .any(|&(op, ops)| op == spv::OP_EXT_INST && ops[3] == spv::GLSL_FCLAMP));
    }

    #[test]
    fn signed_i16_coordinate_decoding_matches_scene_op_packing_and_offscreen_render() {
        let coords: &[(i16, i16)] = &[
            (i16::MIN, i16::MIN),
            (-1024, -512),
            (-8, -1),
            (-1, 0),
            (0, -1),
            (0, 0),
            (16, 32),
            (3840, 2160),
            (i16::MAX, i16::MAX),
        ];

        for &(x, y) in coords {
            let op = SceneOp::solid_rect(x, y, 100, 50, Rgba8::WHITE);
            let w1 = op.to_words()[1];
            let w1_i32 = w1 as i32;
            let decoded_x = (w1_i32 << 16) >> 16;
            let decoded_y = w1_i32 >> 16;
            assert_eq!(decoded_x, x as i32, "x sign-extension mismatch for ({x}, {y})");
            assert_eq!(decoded_y, y as i32, "y sign-extension mismatch for ({x}, {y})");
        }

        // Verify a window partially offscreen left/top (-8, -8, 16x16) renders its visible
        // [0..8, 0..8] quadrant properly over the clear color.
        let binner = TileBinner::new(16, 16);
        let clear = Rgba8::rgb(10, 20, 30);
        let fill = Rgba8::new(200, 60, 40, 128);
        let mut win = AppSceneBuffer::with_default_capacity(
            1,
            1,
            GpuCapHandle::from_parts(77, 1),
            RectI32::new(-8, -8, 16, 16),
        );
        win.push_op(SceneOp::solid_rect(0, 0, 16, 16, fill))
            .unwrap();

        let grid = binner.bin_windows(&[WindowLayer::new(1, 0, &win)]);
        let pixels = reference_render_tile(&grid, 0, 0, clear);
        let blended = blend_over(clear, fill);

        for py in 0..16usize {
            for px in 0..16usize {
                let p = pixels[py * 16 + px];
                if px < 8 && py < 8 {
                    assert_eq!(
                        p, blended,
                        "offscreen-shifted pixel ({px}, {py}) should blend"
                    );
                } else {
                    assert_eq!(p, clear, "outside pixel ({px}, {py}) should remain clear");
                }
            }
        }
    }
}
