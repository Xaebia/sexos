// SPDX-License-Identifier: GPL-3.0-only
//! Real SPIR-V 1.5 Single-Pass Compositor Compute Shader & Software Reference Rasterizer.
//!
//! Emits a valid little-endian SPIR-V 1.5 `GLCompute` shader (`magic = 0x07230203`,
//! `version = 1.5`, `LocalSize 16 16 1`) ready for Mesa 25.0.3 NAK → GA104 SM 86 SASS.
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
    pub const OP_MEMORY_MODEL: u16 = 14;
    pub const OP_ENTRY_POINT: u16 = 15;
    pub const OP_EXECUTION_MODE: u16 = 16;
    pub const OP_CAPABILITY: u16 = 17;
    pub const OP_TYPE_VOID: u16 = 19;
    pub const OP_TYPE_BOOL: u16 = 20;
    pub const OP_TYPE_INT: u16 = 21;
    pub const OP_TYPE_VECTOR: u16 = 23;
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
    pub const OP_COMPOSITE_EXTRACT: u16 = 81;
    pub const OP_I_ADD: u16 = 128;
    pub const OP_I_MUL: u16 = 132;
    pub const OP_LOGICAL_AND: u16 = 167;
    pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
    pub const OP_U_LESS_THAN: u16 = 176;
    pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const OP_BITWISE_AND: u16 = 199;
    pub const OP_LOOP_MERGE: u16 = 246;
    pub const OP_SELECTION_MERGE: u16 = 247;
    pub const OP_LABEL: u16 = 248;
    pub const OP_BRANCH: u16 = 249;
    pub const OP_BRANCH_CONDITIONAL: u16 = 250;
    pub const OP_RETURN: u16 = 253;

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

/// Minimal SPIR-V 1.5 binary word builder.
struct SpvBuilder {
    next_id: u32,
    cap_words: Vec<u32>,
    mem_words: Vec<u32>,
    entry_words: Vec<u32>,
    exec_mode_words: Vec<u32>,
    debug_words: Vec<u32>,
    annot_words: Vec<u32>,
    type_words: Vec<u32>,
    fn_words: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            cap_words: Vec::new(),
            mem_words: Vec::new(),
            entry_words: Vec::new(),
            exec_mode_words: Vec::new(),
            debug_words: Vec::new(),
            annot_words: Vec::new(),
            type_words: Vec::new(),
            fn_words: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
        let word_count = (1 + operands.len()) as u32;
        buf.push((word_count << 16) | (opcode as u32));
        buf.extend_from_slice(operands);
    }

    fn encode_string(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let word_count = (bytes.len() + 1).div_ceil(4);
        let mut words = vec![0u32; word_count];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= (b as u32) << ((i % 4) * 8);
        }
        words
    }

    fn op_name(&mut self, target: u32, name: &str) {
        let mut ops = Vec::new();
        ops.push(target);
        ops.extend_from_slice(&Self::encode_string(name));
        Self::push_inst(&mut self.debug_words, spv::OP_NAME, &ops);
    }

    fn decorate(&mut self, target: u32, decoration: u32, extra: &[u32]) {
        let mut ops = Vec::with_capacity(2 + extra.len());
        ops.push(target);
        ops.push(decoration);
        ops.extend_from_slice(extra);
        Self::push_inst(&mut self.annot_words, spv::OP_DECORATE, &ops);
    }

    fn member_decorate(&mut self, struct_ty: u32, member: u32, decoration: u32, extra: &[u32]) {
        let mut ops = Vec::with_capacity(3 + extra.len());
        ops.push(struct_ty);
        ops.push(member);
        ops.push(decoration);
        ops.extend_from_slice(extra);
        Self::push_inst(&mut self.annot_words, spv::OP_MEMBER_DECORATE, &ops);
    }

    fn finish(self) -> Vec<u32> {
        let total = 5
            + self.cap_words.len()
            + self.mem_words.len()
            + self.entry_words.len()
            + self.exec_mode_words.len()
            + self.debug_words.len()
            + self.annot_words.len()
            + self.type_words.len()
            + self.fn_words.len();
        let mut out = Vec::with_capacity(total);
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(SPIRV_GENERATOR_SEXOS);
        out.push(self.next_id); // ID bound
        out.push(0); // Schema
        out.extend_from_slice(&self.cap_words);
        out.extend_from_slice(&self.mem_words);
        out.extend_from_slice(&self.entry_words);
        out.extend_from_slice(&self.exec_mode_words);
        out.extend_from_slice(&self.debug_words);
        out.extend_from_slice(&self.annot_words);
        out.extend_from_slice(&self.type_words);
        out.extend_from_slice(&self.fn_words);
        out
    }
}

/// Emit a valid SPIR-V 1.5 `GLCompute` single-pass compositor shader (`LocalSize 16 16 1`).
///
/// Descriptor bindings (Descriptor Set 0):
/// - Binding 0 (`SceneOps` SSBO, readonly): flat `u32[]` (8 words per [`SceneOp`])
/// - Binding 1 (`TileBins` SSBO, readonly): flat `u32[]` (`(offset, count)` table + op indices)
/// - Binding 2 (`Scanout` SSBO, write): flat `u32[]` (packed RGBA8 framebuffer)
/// - Binding 3 (`Params` SSBO, readonly): `{ screen_width, screen_height, tiles_x, tiles_y, clear_color }`
pub fn emit_compositor_spv_words() -> Vec<u32> {
    let mut b = SpvBuilder::new();

    // 1. Capabilities & Memory Model.
    SpvBuilder::push_inst(&mut b.cap_words, spv::OP_CAPABILITY, &[spv::CAP_SHADER]);
    SpvBuilder::push_inst(
        &mut b.mem_words,
        spv::OP_MEMORY_MODEL,
        &[spv::ADDR_LOGICAL, spv::MEM_GLSL450],
    );

    // 2. Types.
    let ty_void = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_VOID, &[ty_void]);

    let ty_fn = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    let ty_bool = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_BOOL, &[ty_bool]);

    let ty_u32 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_INT, &[ty_u32, 32, 0]);

    let ty_uvec3 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);

    let ty_ptr_in_uvec3 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_POINTER,
        &[ty_ptr_in_uvec3, spv::STORAGE_INPUT, ty_uvec3],
    );

    let ty_ptr_fn_u32 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_POINTER,
        &[ty_ptr_fn_u32, spv::STORAGE_FUNCTION, ty_u32],
    );

    let ty_ptr_ssbo_u32 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_u32, spv::STORAGE_STORAGE_BUFFER, ty_u32],
    );

    // RuntimeArray<u32> with ArrayStride 4 for SSBOs.
    let ty_rt_u32 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    b.decorate(ty_rt_u32, spv::DEC_ARRAY_STRIDE, &[4]);

    // Block struct { data: RuntimeArray<u32> }
    let ty_buf_block = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_TYPE_STRUCT, &[ty_buf_block, ty_rt_u32]);
    b.decorate(ty_buf_block, spv::DEC_BLOCK, &[]);
    b.member_decorate(ty_buf_block, 0, spv::DEC_OFFSET, &[0]);
    b.op_name(ty_buf_block, "U32BufferBlock");

    let ty_ptr_ssbo_block = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_block, spv::STORAGE_STORAGE_BUFFER, ty_buf_block],
    );

    // CompositorParams struct { screen_w, screen_h, tiles_x, tiles_y, clear_color }
    let ty_params_block = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_STRUCT,
        &[ty_params_block, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    b.decorate(ty_params_block, spv::DEC_BLOCK, &[]);
    for m in 0..5u32 {
        b.member_decorate(ty_params_block, m, spv::DEC_OFFSET, &[m * 4]);
    }
    b.op_name(ty_params_block, "CompositorParams");

    let ty_ptr_ssbo_params = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_TYPE_POINTER,
        &[ty_ptr_ssbo_params, spv::STORAGE_STORAGE_BUFFER, ty_params_block],
    );

    // 3. Constants.
    let c_0 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_0, 0]);
    let c_1 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_1, 1]);
    let c_2 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_2, 2]);
    let c_3 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_3, 3]);
    let c_4 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_4, 4]);
    let c_8 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_8, 8]);
    let c_16 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_16, 16]);
    let c_ffff = b.alloc_id();
    SpvBuilder::push_inst(&mut b.type_words, spv::OP_CONSTANT, &[ty_u32, c_ffff, 0xFFFF]);

    // 4. Global Variables (BuiltIns + Descriptor Set 0 SSBOs).
    let var_gid = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_in_uvec3, var_gid, spv::STORAGE_INPUT],
    );
    b.decorate(var_gid, spv::DEC_BUILTIN, &[spv::BUILTIN_GLOBAL_INVOCATION_ID]);
    b.op_name(var_gid, "gl_GlobalInvocationID");

    let var_wgid = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_in_uvec3, var_wgid, spv::STORAGE_INPUT],
    );
    b.decorate(var_wgid, spv::DEC_BUILTIN, &[spv::BUILTIN_WORKGROUP_ID]);
    b.op_name(var_wgid, "gl_WorkGroupID");

    let var_scene_ops = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_scene_ops, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_scene_ops, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_scene_ops, spv::DEC_BINDING, &[0]);
    b.decorate(var_scene_ops, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_scene_ops, "SceneOps");

    let var_tile_bins = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_tile_bins, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_tile_bins, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_tile_bins, spv::DEC_BINDING, &[1]);
    b.decorate(var_tile_bins, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_tile_bins, "TileBins");

    let var_scanout = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_block, var_scanout, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_scanout, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_scanout, spv::DEC_BINDING, &[2]);
    b.op_name(var_scanout, "Scanout");

    let var_params = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.type_words,
        spv::OP_VARIABLE,
        &[ty_ptr_ssbo_params, var_params, spv::STORAGE_STORAGE_BUFFER],
    );
    b.decorate(var_params, spv::DEC_DESCRIPTOR_SET, &[0]);
    b.decorate(var_params, spv::DEC_BINDING, &[3]);
    b.decorate(var_params, spv::DEC_NON_WRITABLE, &[]);
    b.op_name(var_params, "Params");

    // 5. Entry Point & Execution Mode (LocalSize 16 16 1).
    let fn_main = b.alloc_id();
    b.op_name(fn_main, "main");
    {
        let mut ep = Vec::new();
        ep.push(spv::EXEC_MODEL_GL_COMPUTE);
        ep.push(fn_main);
        ep.extend_from_slice(&SpvBuilder::encode_string("main"));
        // SPIR-V 1.5 requires all statically referenced global variables in the interface list.
        ep.extend_from_slice(&[
            var_gid,
            var_wgid,
            var_scene_ops,
            var_tile_bins,
            var_scanout,
            var_params,
        ]);
        SpvBuilder::push_inst(&mut b.entry_words, spv::OP_ENTRY_POINT, &ep);
    }
    SpvBuilder::push_inst(
        &mut b.exec_mode_words,
        spv::OP_EXECUTION_MODE,
        &[fn_main, spv::EXEC_MODE_LOCAL_SIZE, TILE_SIZE, TILE_SIZE, 1],
    );

    // 6. Function %main.
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);

    let lbl_entry = b.alloc_id();
    let lbl_body = b.alloc_id();
    let lbl_loop_hdr = b.alloc_id();
    let lbl_loop_body = b.alloc_id();
    let lbl_hit_then = b.alloc_id();
    let lbl_hit_merge = b.alloc_id();
    let lbl_loop_cont = b.alloc_id();
    let lbl_loop_merge = b.alloc_id();
    let lbl_exit = b.alloc_id();

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_entry]);

    // Function-scope variables must appear at the start of the entry block.
    let var_color = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_color, spv::STORAGE_FUNCTION],
    );
    let var_i = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_VARIABLE,
        &[ty_ptr_fn_u32, var_i, spv::STORAGE_FUNCTION],
    );

    // Load pixel (px, py) and workgroup tile (tx, ty).
    let gid_val = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_uvec3, gid_val, var_gid]);
    let px = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_COMPOSITE_EXTRACT, &[ty_u32, px, gid_val, 0]);
    let py = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_COMPOSITE_EXTRACT, &[ty_u32, py, gid_val, 1]);

    let wgid_val = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_uvec3, wgid_val, var_wgid]);
    let tx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_COMPOSITE_EXTRACT, &[ty_u32, tx, wgid_val, 0]);
    let ty_coord = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_COMPOSITE_EXTRACT,
        &[ty_u32, ty_coord, wgid_val, 1],
    );

    // Load Params.{screen_w, screen_h, tiles_x, clear_color}.
    let ptr_sw = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_sw, var_params, c_0],
    );
    let screen_w = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, screen_w, ptr_sw]);

    let ptr_sh = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_sh, var_params, c_1],
    );
    let screen_h = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, screen_h, ptr_sh]);

    let ptr_tx_cnt = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_tx_cnt, var_params, c_2],
    );
    let tiles_x = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, tiles_x, ptr_tx_cnt]);

    let ptr_clear = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_clear, var_params, c_4],
    );
    let clear_color = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, clear_color, ptr_clear]);

    // Bounds check: px < screen_w && py < screen_h.
    let cmp_x = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_LESS_THAN, &[ty_bool, cmp_x, px, screen_w]);
    let cmp_y = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_LESS_THAN, &[ty_bool, cmp_y, py, screen_h]);
    let in_bounds = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_LOGICAL_AND,
        &[ty_bool, in_bounds, cmp_x, cmp_y],
    );

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_SELECTION_MERGE, &[lbl_exit, 0]);
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_BRANCH_CONDITIONAL,
        &[in_bounds, lbl_body, lbl_exit],
    );

    // Body: compute tile_idx = ty * tiles_x + tx, read (tile_offset, tile_count).
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_body]);
    let ty_mul = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_MUL, &[ty_u32, ty_mul, ty_coord, tiles_x]);
    let tile_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, tile_idx, ty_mul, tx]);
    let hdr_base = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_MUL, &[ty_u32, hdr_base, tile_idx, c_2]);
    let hdr_cnt_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, hdr_cnt_idx, hdr_base, c_1]);

    let ptr_off = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_off, var_tile_bins, c_0, hdr_base],
    );
    let tile_offset = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, tile_offset, ptr_off]);

    let ptr_cnt = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_cnt, var_tile_bins, c_0, hdr_cnt_idx],
    );
    let tile_count = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, tile_count, ptr_cnt]);

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_STORE, &[var_color, clear_color]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_STORE, &[var_i, c_0]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BRANCH, &[lbl_loop_hdr]);

    // Loop header: i < tile_count.
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_loop_hdr]);
    let cur_i = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, cur_i, var_i]);
    let loop_cond = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_U_LESS_THAN,
        &[ty_bool, loop_cond, cur_i, tile_count],
    );
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_LOOP_MERGE,
        &[lbl_loop_merge, lbl_loop_cont, 0],
    );
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_BRANCH_CONDITIONAL,
        &[loop_cond, lbl_loop_body, lbl_loop_merge],
    );

    // Loop body: fetch op_idx, unpack (x, y, w, h, color), hit-test pixel.
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_loop_body]);
    let bin_pos = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, bin_pos, tile_offset, cur_i]);
    let ptr_op_idx = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_op_idx, var_tile_bins, c_0, bin_pos],
    );
    let op_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, op_idx, ptr_op_idx]);

    let op_base = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_MUL, &[ty_u32, op_base, op_idx, c_8]);
    let w1_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, w1_idx, op_base, c_1]);
    let w2_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, w2_idx, op_base, c_2]);
    let w3_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, w3_idx, op_base, c_3]);

    let ptr_w1 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w1, var_scene_ops, c_0, w1_idx],
    );
    let w1 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, w1, ptr_w1]);

    let ptr_w2 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w2, var_scene_ops, c_0, w2_idx],
    );
    let w2 = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, w2, ptr_w2]);

    let ptr_w3 = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_w3, var_scene_ops, c_0, w3_idx],
    );
    let op_color = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, op_color, ptr_w3]);

    let op_x = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BITWISE_AND, &[ty_u32, op_x, w1, c_ffff]);
    let op_y = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, op_y, w1, c_16]);
    let op_w = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BITWISE_AND, &[ty_u32, op_w, w2, c_ffff]);
    let op_h = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, op_h, w2, c_16]);

    let op_r = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, op_r, op_x, op_w]);
    let op_b = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, op_b, op_y, op_h]);

    let ge_x = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge_x, px, op_x]);
    let lt_r = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_LESS_THAN, &[ty_bool, lt_r, px, op_r]);
    let ge_y = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_GREATER_THAN_EQUAL, &[ty_bool, ge_y, py, op_y]);
    let lt_b = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_U_LESS_THAN, &[ty_bool, lt_b, py, op_b]);

    let hit_x = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOGICAL_AND, &[ty_bool, hit_x, ge_x, lt_r]);
    let hit_y = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOGICAL_AND, &[ty_bool, hit_y, ge_y, lt_b]);
    let hit_all = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOGICAL_AND, &[ty_bool, hit_all, hit_x, hit_y]);

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_SELECTION_MERGE, &[lbl_hit_merge, 0]);
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_BRANCH_CONDITIONAL,
        &[hit_all, lbl_hit_then, lbl_hit_merge],
    );

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_hit_then]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_STORE, &[var_color, op_color]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BRANCH, &[lbl_hit_merge]);

    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_hit_merge]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BRANCH, &[lbl_loop_cont]);

    // Loop continue: i += 1.
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_loop_cont]);
    let next_i = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, next_i, cur_i, c_1]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_STORE, &[var_i, next_i]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BRANCH, &[lbl_loop_hdr]);

    // Loop merge: write composited pixel to Scanout[py * screen_w + px].
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_loop_merge]);
    let final_color = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LOAD, &[ty_u32, final_color, var_color]);
    let row_off = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_MUL, &[ty_u32, row_off, py, screen_w]);
    let pixel_idx = b.alloc_id();
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_I_ADD, &[ty_u32, pixel_idx, row_off, px]);
    let ptr_out = b.alloc_id();
    SpvBuilder::push_inst(
        &mut b.fn_words,
        spv::OP_ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, ptr_out, var_scanout, c_0, pixel_idx],
    );
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_STORE, &[ptr_out, final_color]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_BRANCH, &[lbl_exit]);

    // Exit block.
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_LABEL, &[lbl_exit]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_RETURN, &[]);
    SpvBuilder::push_inst(&mut b.fn_words, spv::OP_FUNCTION_END, &[]);

    b.finish()
}

/// Emit the SPIR-V 1.5 compositor shader as little-endian bytes (`words.len() * 4`).
pub fn emit_compositor_spv_bytes() -> Vec<u8> {
    let words = emit_compositor_spv_words();
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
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
    let mut entry_point_name: Option<String> = None;
    let mut local_size: Option<[u32; 3]> = None;
    let mut in_function = false;
    let mut instruction_count = 0usize;

    let mut pos = 5usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if wc == 0 {
            return Err(SpirvError::ZeroWordCount { word_offset: pos });
        }
        if pos + wc > words.len() {
            return Err(SpirvError::TruncatedInstruction { word_offset: pos });
        }
        let ops = &words[pos + 1..pos + wc];
        instruction_count += 1;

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
                // Decode NUL-terminated UTF-8 literal starting at ops[2].
                let mut name_bytes = Vec::new();
                'decode: for &w in &ops[2..] {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break 'decode;
                        }
                        name_bytes.push(b);
                    }
                }
                if let Ok(s) = String::from_utf8(name_bytes) {
                    entry_point_name = Some(s);
                }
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

        pos += wc;
    }

    if !has_shader_cap {
        return Err(SpirvError::MissingShaderCapability);
    }
    if !has_mem_model {
        return Err(SpirvError::MissingMemoryModel);
    }
    let Some(entry_point_name) = entry_point_name else {
        return Err(SpirvError::MissingComputeEntryPoint);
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
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
fn min_f32(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline]
fn max_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    min_f32(max_f32(x, lo), hi)
}

/// Pure-core IEEE-754 `sqrt(f32)` via 4 Newton-Raphson iterations (exact to <1 ULP).
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial guess from half exponent.
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Signed distance from point `(px, py)` to a rounded rectangle `(rect, radius)`.
/// Negative inside, `0` on boundary, positive outside.
#[inline]
fn rounded_rect_sdf(px: f32, py: f32, rect: RectI32, radius: f32) -> f32 {
    let hw = (rect.w as f32) * 0.5;
    let hh = (rect.h as f32) * 0.5;
    let cx = (rect.x as f32) + hw;
    let cy = (rect.y as f32) + hh;
    let r = clamp_f32(radius, 0.0, min_f32(hw, hh));

    let qx = abs_f32(px - cx) - (hw - r);
    let qy = abs_f32(py - cy) - (hh - r);
    let out_x = max_f32(qx, 0.0);
    let out_y = max_f32(qy, 0.0);
    let outside = sqrt_f32(out_x * out_x + out_y * out_y);
    let inside = min_f32(max_f32(qx, qy), 0.0);
    outside + inside - r
}

/// Anti-aliased coverage in `[0.0, 1.0]` for a rounded rectangle at pixel center `(px+0.5, py+0.5)`.
#[inline]
fn rounded_rect_coverage(px: i32, py: i32, rect: RectI32, radius: f32) -> f32 {
    if radius <= 0.0 {
        return if rect.contains_point(px, py) { 1.0 } else { 0.0 };
    }
    let sdf = rounded_rect_sdf(px as f32 + 0.5, py as f32 + 0.5, rect, radius);
    clamp_f32(0.5 - sdf, 0.0, 1.0)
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
    let da = dst.a as u32;

    let out_a = sa + (da * inv_sa + 127) / 255;
    if out_a == 0 {
        return Rgba8::TRANSPARENT;
    }
    let blend_ch = |sc: u8, dc: u8| -> u8 {
        let num = (sc as u32) * sa + ((dc as u32) * da * inv_sa + 127) / 255;
        ((num + out_a / 2) / out_a).min(255) as u8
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

/// Clip entry on the reference rasterizer's clip stack.
#[derive(Clone, Copy)]
struct ClipEntry {
    rect: RectI32,
    radius: f32,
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

    let base_x = (tile_x * TILE_SIZE) as i32;
    let base_y = (tile_y * TILE_SIZE) as i32;
    let mut clip_stack: Vec<ClipEntry> = Vec::new();

    for &op_idx in &tile.op_indices {
        let op = &grid.global_ops[op_idx as usize];
        let Some(kind) = op.kind() else {
            continue;
        };

        match kind {
            SceneOpKind::ClipPush => {
                let raw = op.bounds();
                let radius = op.corner_radius();
                let rect = match clip_stack.last() {
                    Some(prev) => prev.rect.intersect(raw),
                    None => raw,
                };
                clip_stack.push(ClipEntry { rect, radius });
                continue;
            }
            SceneOpKind::ClipPop => {
                let _ = clip_stack.pop();
                continue;
            }
            SceneOpKind::BackdropBlur => {
                // Snapshot current tile pixels for 3x3 box blur under the backdrop rect.
                let snapshot = pixels;
                let rect = op.bounds();
                let radius = op.corner_radius();
                let tint = op.primary_color();

                for ly in 0..TILE_SIZE as i32 {
                    for lx in 0..TILE_SIZE as i32 {
                        let px = base_x + lx;
                        let py = base_y + ly;
                        let clip_cov = eval_clip_stack(&clip_stack, px, py);
                        if clip_cov <= 0.0 {
                            continue;
                        }
                        let cov = rounded_rect_coverage(px, py, rect, radius) * clip_cov;
                        if cov <= 0.0 {
                            continue;
                        }
                        let mut sr = 0u32;
                        let mut sg = 0u32;
                        let mut sb = 0u32;
                        let mut sa = 0u32;
                        let mut count = 0u32;
                        for dy in -1..=1i32 {
                            for dx in -1..=1i32 {
                                let nx = (lx + dx).clamp(0, 15) as usize;
                                let ny = (ly + dy).clamp(0, 15) as usize;
                                let c = snapshot[ny * 16 + nx];
                                sr += c.r as u32;
                                sg += c.g as u32;
                                sb += c.b as u32;
                                sa += c.a as u32;
                                count += 1;
                            }
                        }
                        let blurred = Rgba8::new(
                            (sr / count) as u8,
                            (sg / count) as u8,
                            (sb / count) as u8,
                            (sa / count) as u8,
                        );
                        let tinted = blend_over(blurred, tint);
                        let idx = (ly as usize) * 16 + (lx as usize);
                        pixels[idx] = blend_over(pixels[idx], scale_alpha(tinted, cov));
                    }
                }
                continue;
            }
            _ => {}
        }

        // Standard per-pixel evaluation for all other primitives.
        for ly in 0..TILE_SIZE as i32 {
            for lx in 0..TILE_SIZE as i32 {
                let px = base_x + lx;
                let py = base_y + ly;

                let clip_cov = eval_clip_stack(&clip_stack, px, py);
                if clip_cov <= 0.0 {
                    continue;
                }

                let src = match kind {
                    SceneOpKind::SolidRect => {
                        if op.bounds().contains_point(px, py) {
                            scale_alpha(op.primary_color(), clip_cov)
                        } else {
                            continue;
                        }
                    }
                    SceneOpKind::RoundedRect => {
                        let rect = op.bounds();
                        let radius = op.corner_radius();
                        let cov = rounded_rect_coverage(px, py, rect, radius) * clip_cov;
                        if cov <= 0.0 {
                            continue;
                        }
                        let border_w = f32::from_bits(op.payload[3]);
                        let mut color = op.primary_color();
                        if border_w > 0.0 {
                            let sdf = rounded_rect_sdf(px as f32 + 0.5, py as f32 + 0.5, rect, radius);
                            if sdf > -border_w {
                                color = Rgba8::from_u32(op.payload[2]);
                            }
                        }
                        scale_alpha(color, cov)
                    }
                    SceneOpKind::LinearGradient => {
                        let rect = op.bounds();
                        if !rect.contains_point(px, py) {
                            continue;
                        }
                        let c0 = Rgba8::from_u32(op.payload[0]);
                        let c1 = Rgba8::from_u32(op.payload[1]);
                        let dx = f32::from_bits(op.payload[2]);
                        let dy = f32::from_bits(op.payload[3]);
                        let u = if rect.w > 0 {
                            (px - rect.x) as f32 / (rect.w as f32)
                        } else {
                            0.0
                        };
                        let v = if rect.h > 0 {
                            (py - rect.y) as f32 / (rect.h as f32)
                        } else {
                            0.0
                        };
                        let t = clamp_f32(u * dx + v * dy, 0.0, 1.0);
                        let lerp = |a: u8, b: u8| -> u8 {
                            clamp_f32((a as f32) + ((b as f32) - (a as f32)) * t + 0.5, 0.0, 255.0)
                                as u8
                        };
                        let grad = Rgba8::new(
                            lerp(c0.r, c1.r),
                            lerp(c0.g, c1.g),
                            lerp(c0.b, c1.b),
                            lerp(c0.a, c1.a),
                        );
                        scale_alpha(grad, clip_cov)
                    }
                    SceneOpKind::DropShadow => {
                        let blur = max_f32(f32::from_bits(op.payload[1]), 1.0);
                        let radius = f32::from_bits(op.payload[2]);
                        let off_x = (op.payload[3] & 0xFFFF) as u16 as i16 as i32;
                        let off_y = ((op.payload[3] >> 16) & 0xFFFF) as u16 as i16 as i32;
                        let spread = f32::from_bits(op.payload[4]);
                        let srect = RectI32::new(
                            op.x as i32 + off_x,
                            op.y as i32 + off_y,
                            op.w as u32,
                            op.h as u32,
                        );
                        let sdf =
                            rounded_rect_sdf(px as f32 + 0.5, py as f32 + 0.5, srect, radius)
                                - spread;
                        if sdf >= blur {
                            continue;
                        }
                        let falloff = clamp_f32(1.0 - max_f32(sdf, 0.0) / blur, 0.0, 1.0);
                        scale_alpha(op.primary_color(), falloff * falloff * clip_cov)
                    }
                    SceneOpKind::MsdfGlyphRun => {
                        if op.bounds().contains_point(px, py) {
                            scale_alpha(op.primary_color(), clip_cov)
                        } else {
                            continue;
                        }
                    }
                    SceneOpKind::VideoSurfaceRef | SceneOpKind::Viewport3dRef => {
                        let rect = op.bounds();
                        let radius = op.corner_radius();
                        let cov = rounded_rect_coverage(px, py, rect, radius) * clip_cov;
                        if cov <= 0.0 {
                            continue;
                        }
                        scale_alpha(deterministic_surface_color(op), cov)
                    }
                    SceneOpKind::ClipPush | SceneOpKind::ClipPop | SceneOpKind::BackdropBlur => {
                        unreachable!()
                    }
                };

                let idx = (ly as usize) * 16 + (lx as usize);
                pixels[idx] = blend_over(pixels[idx], src);
            }
        }
    }

    pixels
}

#[inline]
fn eval_clip_stack(stack: &[ClipEntry], px: i32, py: i32) -> f32 {
    let mut cov = 1.0f32;
    for entry in stack {
        let c = rounded_rect_coverage(px, py, entry.rect, entry.radius);
        cov = min_f32(cov, c);
        if cov <= 0.0 {
            return 0.0;
        }
    }
    cov
}

/// Render an entire frame into a row-major `screen_width * screen_height` RGBA8 buffer
/// by evaluating each `16×16` tile via [`reference_render_tile`].
pub fn reference_render_frame(grid: &TileGrid, clear_color: Rgba8) -> Vec<Rgba8> {
    let w = grid.screen_width as usize;
    let h = grid.screen_height as usize;
    let mut fb = vec![clear_color; w * h];

    for ty in 0..grid.tiles_y {
        for tx in 0..grid.tiles_x {
            let tile_pixels = reference_render_tile(grid, tx, ty, clear_color);
            let base_x = (tx * TILE_SIZE) as usize;
            let base_y = (ty * TILE_SIZE) as usize;
            for ly in 0..TILE_SIZE as usize {
                let py = base_y + ly;
                if py >= h {
                    break;
                }
                for lx in 0..TILE_SIZE as usize {
                    let px = base_x + lx;
                    if px >= w {
                        break;
                    }
                    fb[py * w + px] = tile_pixels[ly * 16 + lx];
                }
            }
        }
    }
    fb
}
