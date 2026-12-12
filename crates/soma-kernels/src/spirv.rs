// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Validated SPIR-V 1.5 compute shader builder, structural validator, and
//! emitters for SexOS SOMA compute kernels (`gfx1151` Wave32 and `sm_86` Warp32,
//! directly consumable by `sex-bobbin`).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Khronos SPIR-V binary magic number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word (`1 << 16 | 5 << 8`).
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
/// SexOS SOMA shader emitter generator word.
pub const SOMA_GENERATOR_ID: u32 = 0x0053_4f4d;

/// SPIR-V core opcodes used by SOMA compute kernels.
pub mod op {
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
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
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const U_MOD: u16 = 137;
    pub const I_EQUAL: u16 = 170;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const U_LESS_THAN: u16 = 176;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
}

/// SPIR-V capability constants.
pub mod cap {
    pub const SHADER: u32 = 1;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 64;
}

/// SPIR-V storage classes.
pub mod storage {
    pub const INPUT: u32 = 1;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
}

/// SPIR-V decorations.
pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const NON_WRITABLE: u32 = 24;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
}

/// SPIR-V built-in variables.
pub mod builtin {
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
}

pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub const ADDR_MODEL_LOGICAL: u32 = 0;
pub const MEM_MODEL_GLSL450: u32 = 1;
pub const SCOPE_SUBGROUP: u32 = 3;
pub const GROUP_OP_REDUCE: u32 = 0;

/// GLSL.std.450 extended instructions used by SOMA shaders.
pub const GLSL_FMAX: u32 = 40;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;

/// Packs a NUL-terminated UTF-8 string into little-endian SPIR-V literal words.
pub fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Decode a NUL-terminated SPIR-V literal string from operand words.
fn decode_string(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    let mut used = 0usize;
    for &w in words {
        used += 1;
        let le = w.to_le_bytes();
        let mut ended = false;
        for b in le {
            if b == 0 {
                ended = true;
                break;
            }
            bytes.push(b);
        }
        if ended {
            break;
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), used)
}

/// Structured SPIR-V 1.5 compute module builder maintaining strict Khronos
/// logical section ordering and SPIR-V 1.4/1.5 `OpEntryPoint` interface lists.
struct SpvComputeBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    ext_imports: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    fn_vars: Vec<u32>,
    body: Vec<u32>,
    interface_vars: Vec<u32>,
    consts_u32: Vec<(u32, u32)>,
    consts_f32: Vec<(u32, u32)>,
    // Common pre-declared IDs
    main_id: u32,
    glsl_id: u32,
    void_ty: u32,
    fn_ty: u32,
    uint_ty: u32,
    float_ty: u32,
    bool_ty: u32,
    v3_uint_ty: u32,
    v2_float_ty: u32,
    ptr_in_v3u: u32,
    ptr_in_u: u32,
    ptr_fn_u: u32,
    ptr_fn_f: u32,
    ptr_sb_u: u32,
    ptr_sb_f: u32,
    ptr_pc_u: u32,
    ptr_pc_f: u32,
    local_size: [u32; 3],
    entry_label: u32,
}

impl SpvComputeBuilder {
    fn new(local_size: [u32; 3], uses_subgroup: bool) -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            ext_imports: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            fn_vars: Vec::new(),
            body: Vec::new(),
            interface_vars: Vec::new(),
            consts_u32: Vec::new(),
            consts_f32: Vec::new(),
            main_id: 0,
            glsl_id: 0,
            void_ty: 0,
            fn_ty: 0,
            uint_ty: 0,
            float_ty: 0,
            bool_ty: 0,
            v3_uint_ty: 0,
            v2_float_ty: 0,
            ptr_in_v3u: 0,
            ptr_in_u: 0,
            ptr_fn_u: 0,
            ptr_fn_f: 0,
            ptr_sb_u: 0,
            ptr_sb_f: 0,
            ptr_pc_u: 0,
            ptr_pc_f: 0,
            local_size,
            entry_label: 0,
        };

        b.emit_cap(cap::SHADER);
        if uses_subgroup {
            b.emit_cap(cap::GROUP_NON_UNIFORM);
            b.emit_cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
        }

        b.glsl_id = b.id();
        let mut ext = vec![b.glsl_id];
        ext.extend(string_words("GLSL.std.450"));
        Self::emit_into(&mut b.ext_imports, op::EXT_INST_IMPORT, &ext);

        b.main_id = b.id();
        b.void_ty = b.ty(op::TYPE_VOID, &[]);
        b.fn_ty = b.ty(op::TYPE_FUNCTION, &[b.void_ty]);
        b.bool_ty = b.ty(op::TYPE_BOOL, &[]);
        b.uint_ty = b.ty(op::TYPE_INT, &[32, 0]);
        b.float_ty = b.ty(op::TYPE_FLOAT, &[32]);
        b.v3_uint_ty = b.ty(op::TYPE_VECTOR, &[b.uint_ty, 3]);
        b.v2_float_ty = b.ty(op::TYPE_VECTOR, &[b.float_ty, 2]);
        b.ptr_in_v3u = b.ty(op::TYPE_POINTER, &[storage::INPUT, b.v3_uint_ty]);
        b.ptr_in_u = b.ty(op::TYPE_POINTER, &[storage::INPUT, b.uint_ty]);
        b.ptr_fn_u = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, b.uint_ty]);
        b.ptr_fn_f = b.ty(op::TYPE_POINTER, &[storage::FUNCTION, b.float_ty]);
        b.ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, b.uint_ty]);
        b.ptr_sb_f = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, b.float_ty]);
        b.ptr_pc_u = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, b.uint_ty]);
        b.ptr_pc_f = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, b.float_ty]);
        b.entry_label = b.id();
        b
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit_into(dst: &mut Vec<u32>, opc: u16, args: &[u32]) {
        dst.push((((args.len() + 1) as u32) << 16) | (opc as u32));
        dst.extend_from_slice(args);
    }

    fn emit_cap(&mut self, c: u32) {
        Self::emit_into(&mut self.capabilities, op::CAPABILITY, &[c]);
    }

    fn deco(&mut self, opc: u16, args: &[u32]) {
        Self::emit_into(&mut self.annotations, opc, args);
    }

    fn global(&mut self, opc: u16, args: &[u32]) {
        Self::emit_into(&mut self.globals, opc, args);
    }

    fn code(&mut self, opc: u16, args: &[u32]) {
        Self::emit_into(&mut self.body, opc, args);
    }

    fn ty(&mut self, opc: u16, args: &[u32]) -> u32 {
        let id = self.id();
        let mut a = Vec::with_capacity(args.len() + 1);
        a.push(id);
        a.extend_from_slice(args);
        self.global(opc, &a);
        id
    }

    fn val(&mut self, opc: u16, res_ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        let mut a = Vec::with_capacity(args.len() + 2);
        a.push(res_ty);
        a.push(id);
        a.extend_from_slice(args);
        self.code(opc, &a);
        id
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        for &(val, id) in &self.consts_u32 {
            if val == v {
                return id;
            }
        }
        let id = self.id();
        self.global(op::CONSTANT, &[self.uint_ty, id, v]);
        self.consts_u32.push((v, id));
        id
    }

    fn const_f32(&mut self, v: f32) -> u32 {
        let bits = v.to_bits();
        for &(val, id) in &self.consts_f32 {
            if val == bits {
                return id;
            }
        }
        let id = self.id();
        self.global(op::CONSTANT, &[self.float_ty, id, bits]);
        self.consts_f32.push((bits, id));
        id
    }

    /// Declare a `uvec3` BuiltIn input variable and register it in `OpEntryPoint`.
    fn input_v3_builtin(&mut self, bi: u32) -> u32 {
        let var = self.id();
        self.deco(op::DECORATE, &[var, deco::BUILT_IN, bi]);
        self.global(op::VARIABLE, &[self.ptr_in_v3u, var, storage::INPUT]);
        self.interface_vars.push(var);
        var
    }

    /// Declare a scalar `uint` BuiltIn input variable (e.g. `SubgroupLocalInvocationId`).
    fn input_u32_builtin(&mut self, bi: u32) -> u32 {
        let var = self.id();
        self.deco(op::DECORATE, &[var, deco::BUILT_IN, bi]);
        self.global(op::VARIABLE, &[self.ptr_in_u, var, storage::INPUT]);
        self.interface_vars.push(var);
        var
    }

    /// Declare a set=0 `StorageBuffer` runtime array of `uint` or `float`.
    fn storage_buffer(&mut self, binding: u32, is_float: bool, readonly: bool) -> u32 {
        let elem = if is_float { self.float_ty } else { self.uint_ty };
        let rta = self.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        self.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
        let st = self.ty(op::TYPE_STRUCT, &[rta]);
        self.deco(op::DECORATE, &[st, deco::BLOCK]);
        self.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
        if readonly {
            self.deco(op::MEMBER_DECORATE, &[st, 0, deco::NON_WRITABLE]);
        }
        let ptr = self.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
        let var = self.id();
        self.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
        self.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
        self.deco(op::DECORATE, &[var, deco::BINDING, binding]);
        self.interface_vars.push(var);
        var
    }

    /// Declare a 32-bit-member `PushConstant` block and register it in `OpEntryPoint`.
    fn push_constants(&mut self, member_is_float: &[bool]) -> u32 {
        let members: Vec<u32> = member_is_float
            .iter()
            .map(|&f| if f { self.float_ty } else { self.uint_ty })
            .collect();
        let st = self.ty(op::TYPE_STRUCT, &members);
        self.deco(op::DECORATE, &[st, deco::BLOCK]);
        for idx in 0..members.len() {
            self.deco(op::MEMBER_DECORATE, &[st, idx as u32, deco::OFFSET, (idx * 4) as u32]);
        }
        let ptr = self.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st]);
        let var = self.id();
        self.global(op::VARIABLE, &[ptr, var, storage::PUSH_CONSTANT]);
        self.interface_vars.push(var);
        var
    }

    /// Allocate a function-local variable (emitted at the start of entry block).
    fn local_var(&mut self, is_float: bool) -> u32 {
        let id = self.id();
        let ptr = if is_float { self.ptr_fn_f } else { self.ptr_fn_u };
        Self::emit_into(&mut self.fn_vars, op::VARIABLE, &[ptr, id, storage::FUNCTION]);
        id
    }

    fn load_u32(&mut self, ptr: u32) -> u32 {
        self.val(op::LOAD, self.uint_ty, &[ptr])
    }

    fn load_f32(&mut self, ptr: u32) -> u32 {
        self.val(op::LOAD, self.float_ty, &[ptr])
    }

    fn store(&mut self, ptr: u32, val: u32) {
        self.code(op::STORE, &[ptr, val]);
    }

    fn load_builtin_comp(&mut self, var: u32, comp: u32) -> u32 {
        let k = self.const_u32(comp);
        let p = self.val(op::ACCESS_CHAIN, self.ptr_in_u, &[var, k]);
        self.load_u32(p)
    }

    fn load_pc_u32(&mut self, pc: u32, idx: u32) -> u32 {
        let k = self.const_u32(idx);
        let p = self.val(op::ACCESS_CHAIN, self.ptr_pc_u, &[pc, k]);
        self.load_u32(p)
    }

    fn load_pc_f32(&mut self, pc: u32, idx: u32) -> u32 {
        let k = self.const_u32(idx);
        let p = self.val(op::ACCESS_CHAIN, self.ptr_pc_f, &[pc, k]);
        self.load_f32(p)
    }

    fn sb_elem_ptr(&mut self, buf: u32, idx: u32, is_float: bool) -> u32 {
        let c0 = self.const_u32(0);
        let ptr_ty = if is_float { self.ptr_sb_f } else { self.ptr_sb_u };
        self.val(op::ACCESS_CHAIN, ptr_ty, &[buf, c0, idx])
    }

    fn load_sb_u32(&mut self, buf: u32, idx: u32) -> u32 {
        let p = self.sb_elem_ptr(buf, idx, false);
        self.load_u32(p)
    }

    fn load_sb_f32(&mut self, buf: u32, idx: u32) -> u32 {
        let p = self.sb_elem_ptr(buf, idx, true);
        self.load_f32(p)
    }

    fn store_sb_f32(&mut self, buf: u32, idx: u32, val: u32) {
        let p = self.sb_elem_ptr(buf, idx, true);
        self.store(p, val);
    }

    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::I_ADD, self.uint_ty, &[a, b])
    }

    fn imul(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::I_MUL, self.uint_ty, &[a, b])
    }

    fn udiv(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::U_DIV, self.uint_ty, &[a, b])
    }

    fn umod(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::U_MOD, self.uint_ty, &[a, b])
    }

    fn shr(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::SHIFT_RIGHT_LOGICAL, self.uint_ty, &[a, b])
    }

    fn shl(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::SHIFT_LEFT_LOGICAL, self.uint_ty, &[a, b])
    }

    fn bit_and(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::BITWISE_AND, self.uint_ty, &[a, b])
    }

    fn bit_or(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::BITWISE_OR, self.uint_ty, &[a, b])
    }

    fn bit_xor(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::BITWISE_XOR, self.uint_ty, &[a, b])
    }

    fn u_to_f(&mut self, a: u32) -> u32 {
        self.val(op::CONVERT_U_TO_F, self.float_ty, &[a])
    }

    fn fadd(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::F_ADD, self.float_ty, &[a, b])
    }

    fn fsub(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::F_SUB, self.float_ty, &[a, b])
    }

    fn fmul(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::F_MUL, self.float_ty, &[a, b])
    }

    fn fma(&mut self, a: u32, b: u32, c: u32) -> u32 {
        self.val(op::EXT_INST, self.float_ty, &[self.glsl_id, GLSL_FMA, a, b, c])
    }

    fn fmax(&mut self, a: u32, b: u32) -> u32 {
        self.val(op::EXT_INST, self.float_ty, &[self.glsl_id, GLSL_FMAX, a, b])
    }

    fn unpack_half_2x16(&mut self, packed_u32: u32) -> (u32, u32) {
        let v2 = self.val(
            op::EXT_INST,
            self.v2_float_ty,
            &[self.glsl_id, GLSL_UNPACK_HALF_2X16, packed_u32],
        );
        let lo = self.val(op::COMPOSITE_EXTRACT, self.float_ty, &[v2, 0]);
        let hi = self.val(op::COMPOSITE_EXTRACT, self.float_ty, &[v2, 1]);
        (lo, hi)
    }

    fn subgroup_fadd(&mut self, val: u32) -> u32 {
        let scope = self.const_u32(SCOPE_SUBGROUP);
        self.val(
            op::GROUP_NON_UNIFORM_F_ADD,
            self.float_ty,
            &[scope, GROUP_OP_REDUCE, val],
        )
    }

    /// Extract byte at `byte_off` relative to `base_word` in a `uint[]` storage buffer.
    fn byte_at(&mut self, buf: u32, base_word: u32, byte_off: u32) -> u32 {
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let c8 = self.const_u32(8);
        let cff = self.const_u32(0xff);
        let w_off = self.shr(byte_off, c2);
        let w_idx = self.iadd(base_word, w_off);
        let word = self.load_sb_u32(buf, w_idx);
        let b_in_w = self.bit_and(byte_off, c3);
        let shift = self.imul(b_in_w, c8);
        let shifted = self.shr(word, shift);
        self.bit_and(shifted, cff)
    }

    /// Emit `if (lhs >= rhs) return;`.
    fn early_return_ge(&mut self, lhs: u32, rhs: u32) {
        let cond = self.val(op::U_GREATER_THAN_EQUAL, self.bool_ty, &[lhs, rhs]);
        let ret_lbl = self.id();
        let merge_lbl = self.id();
        self.code(op::SELECTION_MERGE, &[merge_lbl, 0]);
        self.code(op::BRANCH_CONDITIONAL, &[cond, ret_lbl, merge_lbl]);
        self.code(op::LABEL, &[ret_lbl]);
        self.code(op::RETURN, &[]);
        self.code(op::LABEL, &[merge_lbl]);
    }

    /// Assemble the final SPIR-V 1.5 binary word stream.
    fn finish(mut self) -> Vec<u32> {
        self.code(op::RETURN, &[]);
        self.code(op::FUNCTION_END, &[]);

        let mut out = vec![
            SPIRV_MAGIC,
            SPIRV_VERSION_1_5,
            SOMA_GENERATOR_ID,
            self.next_id,
            0,
        ];
        // 1. Capabilities
        out.extend_from_slice(&self.capabilities);
        // 2. ExtInstImport
        out.extend_from_slice(&self.ext_imports);
        // 3. MemoryModel
        Self::emit_into(&mut out, op::MEMORY_MODEL, &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450]);
        // 4. EntryPoint (lists all statically referenced global interface variables per SPIR-V 1.5)
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, self.main_id];
        ep.extend(string_words("main"));
        ep.extend_from_slice(&self.interface_vars);
        Self::emit_into(&mut out, op::ENTRY_POINT, &ep);
        // 5. ExecutionMode
        Self::emit_into(
            &mut out,
            op::EXECUTION_MODE,
            &[
                self.main_id,
                EXEC_MODE_LOCAL_SIZE,
                self.local_size[0],
                self.local_size[1],
                self.local_size[2],
            ],
        );
        // 6. Annotations
        out.extend_from_slice(&self.annotations);
        // 7. Types, Constants, Global Variables
        out.extend_from_slice(&self.globals);
        // 8. Function definition (entry label + function-local variables + body)
        Self::emit_into(&mut out, op::FUNCTION, &[self.void_ty, self.main_id, 0, self.fn_ty]);
        Self::emit_into(&mut out, op::LABEL, &[self.entry_label]);
        out.extend_from_slice(&self.fn_vars);
        out.extend_from_slice(&self.body);
        out
    }
}

/// Emit validated SPIR-V 1.5 compute shader for `Q4_K` matrix-vector multiply:
/// `o[row] = dot(dequant_q4k(W[row]), x)`.
///
/// - Workgroup: `(32, 4, 1)` — 4 output rows per workgroup, 1 Wave32 (`gfx1151`)
///   or Warp32 (`sm_86`) subgroup per row.
/// - Descriptor set 0 bindings:
///   - `0` (`NonWritable`, RO PKU): `uint w[]` (36 words / 144 bytes per `BlockQ4K`)
///   - `1` (`NonWritable`): `float x[]`
///   - `2`: `float o[]`
/// - Push constants: `{ uint cols; uint rows; }`
pub fn spv_q4k_gemv() -> Vec<u32> {
    let mut b = SpvComputeBuilder::new([32, 4, 1], true);

    let wg_id = b.input_v3_builtin(builtin::WORKGROUP_ID);
    let lid = b.input_v3_builtin(builtin::LOCAL_INVOCATION_ID);
    let sg_id = b.input_u32_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID);

    let w_buf = b.storage_buffer(0, false, true);
    let x_buf = b.storage_buffer(1, true, true);
    let o_buf = b.storage_buffer(2, true, false);
    let pc = b.push_constants(&[false, false]);

    let v_acc = b.local_var(true);
    let v_b = b.local_var(false);
    let v_sc = b.local_var(false);
    let v_mn = b.local_var(false);

    // row = gl_WorkGroupID.x * 4 + gl_LocalInvocationID.y
    let wg_x = b.load_builtin_comp(wg_id, 0);
    let lid_y = b.load_builtin_comp(lid, 1);
    let c4 = b.const_u32(4);
    let row_base = b.imul(wg_x, c4);
    let row = b.iadd(row_base, lid_y);
    let rows = b.load_pc_u32(pc, 1);
    b.early_return_ge(row, rows);

    let lane = b.load_u32(sg_id);
    let cols = b.load_pc_u32(pc, 0);
    let c8 = b.const_u32(8);
    let nb = b.shr(cols, c8);

    // is = lane >> 2, l0 = (lane & 3) * 8, j = is >> 1, hi = is & 1
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c6 = b.const_u32(6);
    let c15 = b.const_u32(15);
    let c32 = b.const_u32(32);
    let c36 = b.const_u32(36);
    let c63 = b.const_u32(63);
    let c64 = b.const_u32(64);
    let c256 = b.const_u32(256);

    let is_idx = b.shr(lane, c2);
    let lane_m4 = b.bit_and(lane, c3);
    let l0 = b.imul(lane_m4, c8);
    let j = b.shr(is_idx, c1);
    let hi = b.bit_and(is_idx, c1);
    let sh = b.imul(hi, c4);
    let j8 = b.imul(j, c8);
    let l0_w = b.shr(l0, c2);
    let c4_j8 = b.iadd(c4, j8);
    let q_rel0 = b.iadd(c4_j8, l0_w);
    let q_rel1 = b.iadd(q_rel0, c1);
    let j64 = b.imul(j, c64);
    let hi32 = b.imul(hi, c32);
    let j64_hi32 = b.iadd(j64, hi32);
    let x_within = b.iadd(j64_hi32, l0);
    let row_nb = b.imul(row, nb);

    let f0 = b.const_f32(0.0);
    b.store(v_acc, f0);
    b.store(v_b, c0);

    // Loop over b in 0..nb
    let loop_hdr = b.id();
    let loop_body = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.code(op::BRANCH, &[loop_hdr]);
    b.code(op::LABEL, &[loop_hdr]);
    let cur_b = b.load_u32(v_b);
    let cond = b.val(op::U_LESS_THAN, b.bool_ty, &[cur_b, nb]);
    b.code(op::LOOP_MERGE, &[loop_merge, loop_cont, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[cond, loop_body, loop_merge]);

    b.code(op::LABEL, &[loop_body]);
    let blk_idx = b.iadd(row_nb, cur_b);
    let base = b.imul(blk_idx, c36);
    let dm_word = b.load_sb_u32(w_buf, base);
    let (dx, dy) = b.unpack_half_2x16(dm_word);

    // Unpack 6-bit (sc, mn): if (is < 4) { ... } else { ... }
    let is_lt4 = b.val(op::U_LESS_THAN, b.bool_ty, &[is_idx, c4]);
    let then_lbl = b.id();
    let else_lbl = b.id();
    let sel_merge = b.id();
    b.code(op::SELECTION_MERGE, &[sel_merge, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[is_lt4, then_lbl, else_lbl]);

    b.code(op::LABEL, &[then_lbl]);
    let off_sc_lo = b.iadd(c4, is_idx);
    let off_mn_lo = b.iadd(c8, is_idx);
    let b_sc_lo = b.byte_at(w_buf, base, off_sc_lo);
    let b_mn_lo = b.byte_at(w_buf, base, off_mn_lo);
    let sc_lo = b.bit_and(b_sc_lo, c63);
    let mn_lo = b.bit_and(b_mn_lo, c63);
    b.store(v_sc, sc_lo);
    b.store(v_mn, mn_lo);
    b.code(op::BRANCH, &[sel_merge]);

    b.code(op::LABEL, &[else_lbl]);
    let off_mix = b.iadd(c8, is_idx);
    let mix_b = b.byte_at(w_buf, base, off_mix);
    let hi_sc_b = b.byte_at(w_buf, base, is_idx);
    let off_hi_mn = b.iadd(c4, is_idx);
    let hi_mn_b = b.byte_at(w_buf, base, off_hi_mn);
    let mix_lo4 = b.bit_and(mix_b, c15);
    let hi_sc_top = b.shr(hi_sc_b, c6);
    let hi_sc_sh = b.shl(hi_sc_top, c4);
    let sc_hi = b.bit_or(mix_lo4, hi_sc_sh);
    let mix_hi4 = b.shr(mix_b, c4);
    let hi_mn_top = b.shr(hi_mn_b, c6);
    let hi_mn_sh = b.shl(hi_mn_top, c4);
    let mn_hi = b.bit_or(mix_hi4, hi_mn_sh);
    b.store(v_sc, sc_hi);
    b.store(v_mn, mn_hi);
    b.code(op::BRANCH, &[sel_merge]);

    b.code(op::LABEL, &[sel_merge]);
    let sc_val = b.load_u32(v_sc);
    let mn_val = b.load_u32(v_mn);
    let sc_f = b.u_to_f(sc_val);
    let mn_f = b.u_to_f(mn_val);
    let d_eff = b.fmul(dx, sc_f);
    let m_eff = b.fmul(dy, mn_f);

    let q0_idx = b.iadd(base, q_rel0);
    let q1_idx = b.iadd(base, q_rel1);
    let q0 = b.load_sb_u32(w_buf, q0_idx);
    let q1 = b.load_sb_u32(w_buf, q1_idx);
    let b256 = b.imul(cur_b, c256);
    let xb = b.iadd(b256, x_within);

    let mut s_sum = f0;
    let mut sx_sum = f0;
    for k in 0..4u32 {
        let ck = b.const_u32(k);
        let ck4 = b.const_u32(k + 4);
        let c8k = b.const_u32(8 * k);
        let shift_k = b.iadd(c8k, sh);
        let xa_idx = b.iadd(xb, ck);
        let xc_idx = b.iadd(xb, ck4);
        let xa = b.load_sb_f32(x_buf, xa_idx);
        let xc = b.load_sb_f32(x_buf, xc_idx);
        let q0_s = b.shr(q0, shift_k);
        let q0_n = b.bit_and(q0_s, c15);
        let qa = b.u_to_f(q0_n);
        let q1_s = b.shr(q1, shift_k);
        let q1_n = b.bit_and(q1_s, c15);
        let qc = b.u_to_f(q1_n);
        s_sum = b.fma(qa, xa, s_sum);
        s_sum = b.fma(qc, xc, s_sum);
        let xpair = b.fadd(xa, xc);
        sx_sum = b.fadd(sx_sum, xpair);
    }

    let ds = b.fmul(d_eff, s_sum);
    let msx = b.fmul(m_eff, sx_sum);
    let term = b.fsub(ds, msx);
    let cur_acc = b.load_f32(v_acc);
    let next_acc = b.fadd(cur_acc, term);
    b.store(v_acc, next_acc);
    b.code(op::BRANCH, &[loop_cont]);

    b.code(op::LABEL, &[loop_cont]);
    let b_next = b.iadd(cur_b, c1);
    b.store(v_b, b_next);
    b.code(op::BRANCH, &[loop_hdr]);

    b.code(op::LABEL, &[loop_merge]);
    let lane_acc = b.load_f32(v_acc);
    let total = b.subgroup_fadd(lane_acc);

    // if (lane == 0) o[row] = total;
    let is_lane0 = b.val(op::I_EQUAL, b.bool_ty, &[lane, c0]);
    let st_lbl = b.id();
    let done_lbl = b.id();
    b.code(op::SELECTION_MERGE, &[done_lbl, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[is_lane0, st_lbl, done_lbl]);
    b.code(op::LABEL, &[st_lbl]);
    b.store_sb_f32(o_buf, row, total);
    b.code(op::BRANCH, &[done_lbl]);
    b.code(op::LABEL, &[done_lbl]);

    b.finish()
}

/// Emit validated SPIR-V 1.5 compute shader for `Q6_K` matrix-vector multiply:
/// `o[row] = dot(dequant_q6k(W[row]), x)`.
///
/// - Workgroup: `(32, 4, 1)` — 4 output rows per workgroup, 1 Wave32 (`gfx1151`)
///   or Warp32 (`sm_86`) subgroup per row. Each lane processes 8 weights per
///   256-element super-block (`4` from half 0 + `4` from half 1).
/// - Descriptor set 0 bindings:
///   - `0` (`NonWritable`, RO PKU): `uint w[]` (53 padded words / 212 bytes per `BlockQ6K`)
///   - `1` (`NonWritable`): `float x[]`
///   - `2`: `float o[]`
/// - Push constants: `{ uint cols; uint rows; }`
pub fn spv_q6k_gemv() -> Vec<u32> {
    let mut b = SpvComputeBuilder::new([32, 4, 1], true);

    let wg_id = b.input_v3_builtin(builtin::WORKGROUP_ID);
    let lid = b.input_v3_builtin(builtin::LOCAL_INVOCATION_ID);
    let sg_id = b.input_u32_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID);

    let w_buf = b.storage_buffer(0, false, true);
    let x_buf = b.storage_buffer(1, true, true);
    let o_buf = b.storage_buffer(2, true, false);
    let pc = b.push_constants(&[false, false]);

    let v_acc = b.local_var(true);
    let v_b = b.local_var(false);

    let wg_x = b.load_builtin_comp(wg_id, 0);
    let lid_y = b.load_builtin_comp(lid, 1);
    let c4 = b.const_u32(4);
    let row_base = b.imul(wg_x, c4);
    let row = b.iadd(row_base, lid_y);
    let rows = b.load_pc_u32(pc, 1);
    b.early_return_ge(row, rows);

    let lane = b.load_u32(sg_id);
    let cols = b.load_pc_u32(pc, 0);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c6 = b.const_u32(6);
    let c8 = b.const_u32(8);
    let c15 = b.const_u32(15);
    let c52 = b.const_u32(52);
    let c53 = b.const_u32(53);
    let c128 = b.const_u32(128);
    let c256 = b.const_u32(256);

    let f0 = b.const_f32(0.0);
    let f32_bias = b.const_f32(32.0);
    let f128_bias = b.const_f32(128.0);

    let nb = b.shr(cols, c8);
    let is_idx = b.shr(lane, c4); // 0 for lane 0..15, 1 for lane 16..31
    let row_nb = b.imul(row, nb);

    b.store(v_acc, f0);
    b.store(v_b, c0);

    let loop_hdr = b.id();
    let loop_body = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.code(op::BRANCH, &[loop_hdr]);
    b.code(op::LABEL, &[loop_hdr]);
    let cur_b = b.load_u32(v_b);
    let cond = b.val(op::U_LESS_THAN, b.bool_ty, &[cur_b, nb]);
    b.code(op::LOOP_MERGE, &[loop_merge, loop_cont, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[cond, loop_body, loop_merge]);

    b.code(op::LABEL, &[loop_body]);
    let blk_idx = b.iadd(row_nb, cur_b);
    let base = b.imul(blk_idx, c53);
    let d_idx = b.iadd(base, c52);
    let d_word = b.load_sb_u32(w_buf, d_idx);
    let (d_val, _) = b.unpack_half_2x16(d_word);

    let mut blk_sum = f0;
    for half in 0..2u32 {
        let c_ql0 = b.const_u32(half * 64);
        let c_ql1 = b.const_u32(half * 64 + 32);
        let c_qh = b.const_u32(128 + half * 32);
        let ql0_off = b.iadd(c_ql0, lane);
        let ql1_off = b.iadd(c_ql1, lane);
        let qh_off = b.iadd(c_qh, lane);

        let ql0 = b.byte_at(w_buf, base, ql0_off);
        let ql1 = b.byte_at(w_buf, base, ql1_off);
        let qhv = b.byte_at(w_buf, base, qh_off);

        let ql0_lo = b.bit_and(ql0, c15);
        let qhv_0 = b.bit_and(qhv, c3);
        let qhv_0s = b.shl(qhv_0, c4);
        let q1_u = b.bit_or(ql0_lo, qhv_0s);

        let ql1_lo = b.bit_and(ql1, c15);
        let qhv_2r = b.shr(qhv, c2);
        let qhv_2 = b.bit_and(qhv_2r, c3);
        let qhv_2s = b.shl(qhv_2, c4);
        let q2_u = b.bit_or(ql1_lo, qhv_2s);

        let ql0_hi = b.shr(ql0, c4);
        let qhv_4r = b.shr(qhv, c4);
        let qhv_4 = b.bit_and(qhv_4r, c3);
        let qhv_4s = b.shl(qhv_4, c4);
        let q3_u = b.bit_or(ql0_hi, qhv_4s);

        let ql1_hi = b.shr(ql1, c4);
        let qhv_6r = b.shr(qhv, c6);
        let qhv_6 = b.bit_and(qhv_6r, c3);
        let qhv_6s = b.shl(qhv_6, c4);
        let q4_u = b.bit_or(ql1_hi, qhv_6s);

        let q1_f = b.u_to_f(q1_u);
        let q2_f = b.u_to_f(q2_u);
        let q3_f = b.u_to_f(q3_u);
        let q4_f = b.u_to_f(q4_u);
        let q1 = b.fsub(q1_f, f32_bias);
        let q2 = b.fsub(q2_f, f32_bias);
        let q3 = b.fsub(q3_f, f32_bias);
        let q4 = b.fsub(q4_f, f32_bias);

        // Decode signed i8 scales via `(u8 ^ 0x80) as f32 - 128.0`.
        let c_sc = b.const_u32(192 + half * 8);
        let sc_base = b.iadd(c_sc, is_idx);
        let sc2_off = b.iadd(sc_base, c2);
        let sc4_off = b.iadd(sc_base, c4);
        let sc6_off = b.iadd(sc_base, c6);
        let s0_b = b.byte_at(w_buf, base, sc_base);
        let s2_b = b.byte_at(w_buf, base, sc2_off);
        let s4_b = b.byte_at(w_buf, base, sc4_off);
        let s6_b = b.byte_at(w_buf, base, sc6_off);

        let s0_x = b.bit_xor(s0_b, c128);
        let s2_x = b.bit_xor(s2_b, c128);
        let s4_x = b.bit_xor(s4_b, c128);
        let s6_x = b.bit_xor(s6_b, c128);
        let s0_f = b.u_to_f(s0_x);
        let s2_f = b.u_to_f(s2_x);
        let s4_f = b.u_to_f(s4_x);
        let s6_f = b.u_to_f(s6_x);
        let s0 = b.fsub(s0_f, f128_bias);
        let s2 = b.fsub(s2_f, f128_bias);
        let s4 = b.fsub(s4_f, f128_bias);
        let s6 = b.fsub(s6_f, f128_bias);

        let b256 = b.imul(cur_b, c256);
        let c_half128 = b.const_u32(half * 128);
        let xb_h = b.iadd(b256, c_half128);
        let xb = b.iadd(xb_h, lane);
        let c32_off = b.const_u32(32);
        let c64_off = b.const_u32(64);
        let c96_off = b.const_u32(96);
        let xb1 = b.iadd(xb, c32_off);
        let xb2 = b.iadd(xb, c64_off);
        let xb3 = b.iadd(xb, c96_off);
        let x0 = b.load_sb_f32(x_buf, xb);
        let x1 = b.load_sb_f32(x_buf, xb1);
        let x2 = b.load_sb_f32(x_buf, xb2);
        let x3 = b.load_sb_f32(x_buf, xb3);

        let sq0 = b.fmul(s0, q1);
        let sq1 = b.fmul(s2, q2);
        let sq2 = b.fmul(s4, q3);
        let sq3 = b.fmul(s6, q4);
        blk_sum = b.fma(sq0, x0, blk_sum);
        blk_sum = b.fma(sq1, x1, blk_sum);
        blk_sum = b.fma(sq2, x2, blk_sum);
        blk_sum = b.fma(sq3, x3, blk_sum);
    }

    let cur_acc = b.load_f32(v_acc);
    let next_acc = b.fma(d_val, blk_sum, cur_acc);
    b.store(v_acc, next_acc);
    b.code(op::BRANCH, &[loop_cont]);

    b.code(op::LABEL, &[loop_cont]);
    let b_next = b.iadd(cur_b, c1);
    b.store(v_b, b_next);
    b.code(op::BRANCH, &[loop_hdr]);

    b.code(op::LABEL, &[loop_merge]);
    let lane_acc = b.load_f32(v_acc);
    let total = b.subgroup_fadd(lane_acc);

    let is_lane0 = b.val(op::I_EQUAL, b.bool_ty, &[lane, c0]);
    let st_lbl = b.id();
    let done_lbl = b.id();
    b.code(op::SELECTION_MERGE, &[done_lbl, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[is_lane0, st_lbl, done_lbl]);
    b.code(op::LABEL, &[st_lbl]);
    b.store_sb_f32(o_buf, row, total);
    b.code(op::BRANCH, &[done_lbl]);
    b.code(op::LABEL, &[done_lbl]);

    b.finish()
}

/// Emit validated SPIR-V 1.5 compute shader for LoRA `.craft` fused forward:
/// `y_out[row] = y_base[row] + scale * sum_{r=0..rank} B[row, r] * (sum_{k=0..in_dim} A[r, k] * x[k])`.
///
/// Guarantees zero mutation of RO PKU `y_base` (`NonWritable`).
/// - Workgroup: `(32, 4, 1)` — 1 Wave32 (`gfx1151`) / Warp32 (`sm_86`) subgroup per output row.
/// - Descriptor set 0 bindings:
///   - `0` (`NonWritable`, RO PKU): `float y_base[]`
///   - `1` (`NonWritable`): `float a[]` (`[rank, in_dim]`)
///   - `2` (`NonWritable`): `float b[]` (`[out_dim, rank]`)
///   - `3` (`NonWritable`): `float x[]` (`[in_dim]`)
///   - `4`: `float y_out[]` (`[out_dim]`)
/// - Push constants: `{ uint out_dim; uint in_dim; uint rank; float scale; }`
pub fn spv_lora_fwd() -> Vec<u32> {
    let mut b = SpvComputeBuilder::new([32, 4, 1], true);

    let wg_id = b.input_v3_builtin(builtin::WORKGROUP_ID);
    let lid = b.input_v3_builtin(builtin::LOCAL_INVOCATION_ID);
    let sg_id = b.input_u32_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID);

    let y_base_buf = b.storage_buffer(0, true, true);
    let a_buf = b.storage_buffer(1, true, true);
    let b_buf = b.storage_buffer(2, true, true);
    let x_buf = b.storage_buffer(3, true, true);
    let y_out_buf = b.storage_buffer(4, true, false);
    let pc = b.push_constants(&[false, false, false, true]);

    let v_acc = b.local_var(true);
    let v_part = b.local_var(true);
    let v_r = b.local_var(false);
    let v_k = b.local_var(false);

    let wg_x = b.load_builtin_comp(wg_id, 0);
    let lid_y = b.load_builtin_comp(lid, 1);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);
    let c32 = b.const_u32(32);
    let f0 = b.const_f32(0.0);

    let row_base = b.imul(wg_x, c4);
    let row = b.iadd(row_base, lid_y);
    let out_dim = b.load_pc_u32(pc, 0);
    b.early_return_ge(row, out_dim);

    let in_dim = b.load_pc_u32(pc, 1);
    let rank = b.load_pc_u32(pc, 2);
    let scale = b.load_pc_f32(pc, 3);
    let lane = b.load_u32(sg_id);
    let b_row_off = b.imul(row, rank);

    b.store(v_acc, f0);
    b.store(v_r, c0);

    // Outer loop: for (r = 0; r < rank; ++r)
    let r_hdr = b.id();
    let r_body = b.id();
    let r_cont = b.id();
    let r_merge = b.id();

    b.code(op::BRANCH, &[r_hdr]);
    b.code(op::LABEL, &[r_hdr]);
    let cur_r = b.load_u32(v_r);
    let r_cond = b.val(op::U_LESS_THAN, b.bool_ty, &[cur_r, rank]);
    b.code(op::LOOP_MERGE, &[r_merge, r_cont, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[r_cond, r_body, r_merge]);

    b.code(op::LABEL, &[r_body]);
    let a_row_off = b.imul(cur_r, in_dim);
    b.store(v_part, f0);
    b.store(v_k, lane);

    // Inner strided loop: for (k = lane; k < in_dim; k += 32)
    let k_hdr = b.id();
    let k_body = b.id();
    let k_cont = b.id();
    let k_merge = b.id();

    b.code(op::BRANCH, &[k_hdr]);
    b.code(op::LABEL, &[k_hdr]);
    let cur_k = b.load_u32(v_k);
    let k_cond = b.val(op::U_LESS_THAN, b.bool_ty, &[cur_k, in_dim]);
    b.code(op::LOOP_MERGE, &[k_merge, k_cont, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[k_cond, k_body, k_merge]);

    b.code(op::LABEL, &[k_body]);
    let a_idx = b.iadd(a_row_off, cur_k);
    let a_val = b.load_sb_f32(a_buf, a_idx);
    let x_val = b.load_sb_f32(x_buf, cur_k);
    let p_cur = b.load_f32(v_part);
    let p_next = b.fma(a_val, x_val, p_cur);
    b.store(v_part, p_next);
    b.code(op::BRANCH, &[k_cont]);

    b.code(op::LABEL, &[k_cont]);
    let k_next = b.iadd(cur_k, c32);
    b.store(v_k, k_next);
    b.code(op::BRANCH, &[k_hdr]);

    b.code(op::LABEL, &[k_merge]);
    let part_val = b.load_f32(v_part);
    let h_r = b.subgroup_fadd(part_val);
    let b_idx = b.iadd(b_row_off, cur_r);
    let b_val = b.load_sb_f32(b_buf, b_idx);
    let acc_cur = b.load_f32(v_acc);
    let acc_next = b.fma(b_val, h_r, acc_cur);
    b.store(v_acc, acc_next);
    b.code(op::BRANCH, &[r_cont]);

    b.code(op::LABEL, &[r_cont]);
    let r_next = b.iadd(cur_r, c1);
    b.store(v_r, r_next);
    b.code(op::BRANCH, &[r_hdr]);

    b.code(op::LABEL, &[r_merge]);
    let delta_sum = b.load_f32(v_acc);
    let is_lane0 = b.val(op::I_EQUAL, b.bool_ty, &[lane, c0]);
    let st_lbl = b.id();
    let done_lbl = b.id();
    b.code(op::SELECTION_MERGE, &[done_lbl, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[is_lane0, st_lbl, done_lbl]);
    b.code(op::LABEL, &[st_lbl]);
    let base_y = b.load_sb_f32(y_base_buf, row);
    let final_y = b.fma(scale, delta_sum, base_y);
    b.store_sb_f32(y_out_buf, row, final_y);
    b.code(op::BRANCH, &[done_lbl]);
    b.code(op::LABEL, &[done_lbl]);

    b.finish()
}

/// Emit validated SPIR-V 1.5 compute shader for LoRA `.craft` backward gradient
/// accumulation (`grad_a += g_h @ x^T`, `grad_b += scale * grad_y @ h^T`) with
/// zero writes to RO PKU base weights.
///
/// - Workgroup: `(64, 1, 1)` (2 × Wave32/Warp32).
/// - Descriptor set 0 bindings:
///   - `0` (`NonWritable`): `float x[]` (`[in_dim]`)
///   - `1` (`NonWritable`): `float grad_y[]` (`[out_dim]`)
///   - `2` (`NonWritable`): `float h[]` (`[rank]`, forward `A @ x`)
///   - `3` (`NonWritable`): `float g_h[]` (`[rank]`, `scale * B^T @ grad_y`)
///   - `4`: `float grad_a[]` (`[rank, in_dim]`)
///   - `5`: `float grad_b[]` (`[out_dim, rank]`)
/// - Push constants: `{ uint out_dim; uint in_dim; uint rank; float scale; }`
pub fn spv_lora_bwd() -> Vec<u32> {
    let mut b = SpvComputeBuilder::new([64, 1, 1], false);

    let gid_var = b.input_v3_builtin(builtin::GLOBAL_INVOCATION_ID);

    let x_buf = b.storage_buffer(0, true, true);
    let gy_buf = b.storage_buffer(1, true, true);
    let h_buf = b.storage_buffer(2, true, true);
    let gh_buf = b.storage_buffer(3, true, true);
    let ga_buf = b.storage_buffer(4, true, false);
    let gb_buf = b.storage_buffer(5, true, false);
    let pc = b.push_constants(&[false, false, false, true]);

    let gid = b.load_builtin_comp(gid_var, 0);
    let out_dim = b.load_pc_u32(pc, 0);
    let in_dim = b.load_pc_u32(pc, 1);
    let rank = b.load_pc_u32(pc, 2);
    let scale = b.load_pc_f32(pc, 3);

    let n_a = b.imul(rank, in_dim);
    let n_b = b.imul(out_dim, rank);

    // Block 1: if (gid < n_a) grad_a[gid] = fma(g_h[gid / in_dim], x[gid % in_dim], grad_a[gid]);
    let cond_a = b.val(op::U_LESS_THAN, b.bool_ty, &[gid, n_a]);
    let a_then = b.id();
    let a_merge = b.id();
    b.code(op::SELECTION_MERGE, &[a_merge, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[cond_a, a_then, a_merge]);
    b.code(op::LABEL, &[a_then]);
    let r_a = b.udiv(gid, in_dim);
    let k_a = b.umod(gid, in_dim);
    let gh_val = b.load_sb_f32(gh_buf, r_a);
    let x_val = b.load_sb_f32(x_buf, k_a);
    let old_ga = b.load_sb_f32(ga_buf, gid);
    let new_ga = b.fma(gh_val, x_val, old_ga);
    b.store_sb_f32(ga_buf, gid, new_ga);
    b.code(op::BRANCH, &[a_merge]);
    b.code(op::LABEL, &[a_merge]);

    // Block 2: if (gid < n_b) grad_b[gid] = fma(scale * grad_y[gid / rank], h[gid % rank], grad_b[gid]);
    let cond_b = b.val(op::U_LESS_THAN, b.bool_ty, &[gid, n_b]);
    let b_then = b.id();
    let b_merge = b.id();
    b.code(op::SELECTION_MERGE, &[b_merge, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[cond_b, b_then, b_merge]);
    b.code(op::LABEL, &[b_then]);
    let m_b = b.udiv(gid, rank);
    let r_b = b.umod(gid, rank);
    let gy_val = b.load_sb_f32(gy_buf, m_b);
    let s_gy = b.fmul(scale, gy_val);
    let h_val = b.load_sb_f32(h_buf, r_b);
    let old_gb = b.load_sb_f32(gb_buf, gid);
    let new_gb = b.fma(s_gy, h_val, old_gb);
    b.store_sb_f32(gb_buf, gid, new_gb);
    b.code(op::BRANCH, &[b_merge]);
    b.code(op::LABEL, &[b_merge]);

    b.finish()
}

/// Emit validated SPIR-V 1.5 compute shader for SOMA Fnords / EGM nightly
/// recovery on `.craft` adapter parameters (zero mutation of RO PKU `W_base`):
///
/// `g = grad[i] + lambda * fisher[i] * (weights[i] - anchor[i])`
/// `weights[i] = weights[i] - lr * clamp(g, -clip_val, clip_val)`
///
/// - Workgroup: `(64, 1, 1)` (2 × Wave32/Warp32).
/// - Descriptor set 0 bindings:
///   - `0`: `float weights[]` (ReadWrite `.craft` parameters)
///   - `1` (`NonWritable`): `float anchor[]`
///   - `2` (`NonWritable`): `float grad[]`
///   - `3` (`NonWritable`): `float fisher[]`
/// - Push constants: `{ uint len; float lr; float lambda; float clip_val; }`
pub fn spv_fnords_recover() -> Vec<u32> {
    let mut b = SpvComputeBuilder::new([64, 1, 1], false);

    let gid_var = b.input_v3_builtin(builtin::GLOBAL_INVOCATION_ID);

    let w_buf = b.storage_buffer(0, true, false);
    let anchor_buf = b.storage_buffer(1, true, true);
    let grad_buf = b.storage_buffer(2, true, true);
    let fisher_buf = b.storage_buffer(3, true, true);
    let pc = b.push_constants(&[false, true, true, true]);

    let gid = b.load_builtin_comp(gid_var, 0);
    let len = b.load_pc_u32(pc, 0);
    b.early_return_ge(gid, len);

    let lr = b.load_pc_f32(pc, 1);
    let lambda = b.load_pc_f32(pc, 2);
    let clip_val = b.load_pc_f32(pc, 3);
    let f0 = b.const_f32(0.0);

    let w_val = b.load_sb_f32(w_buf, gid);
    let anc_val = b.load_sb_f32(anchor_buf, gid);
    let grad_val = b.load_sb_f32(grad_buf, gid);
    let fish_val = b.load_sb_f32(fisher_buf, gid);

    // g = fma(lambda * fisher, w - anchor, grad)
    let diff = b.fsub(w_val, anc_val);
    let lam_fish = b.fmul(lambda, fish_val);
    let g = b.fma(lam_fish, diff, grad_val);

    // Branchless symmetric clamp into [-clip_val, +clip_val] via GLSL FMax:
    // clamped = fmax(-clip_val, -fmax(-clip_val, -g))
    let neg_clip = b.fsub(f0, clip_val);
    let neg_g = b.fsub(f0, g);
    let max_neg = b.fmax(neg_clip, neg_g);
    let hi_clamped = b.fsub(f0, max_neg);
    let clamped = b.fmax(neg_clip, hi_clamped);

    let neg_lr = b.fsub(f0, lr);
    let updated = b.fma(neg_lr, clamped, w_val);
    b.store_sb_f32(w_buf, gid, updated);

    b.finish()
}

/// Errors reported by [`validate_spirv_1_5`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpvValidationError {
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion(u32),
    NonZeroSchema,
    InvalidBound,
    TruncatedInstruction(usize),
    InvalidSectionOrder { opcode: u16, word_index: usize },
    IdOutOfBounds(u32),
    DuplicateResultId(u32),
    MissingMemoryModel,
    MissingComputeEntryPoint,
    MissingLocalSize,
    InvalidLocalSize,
    MissingInterfaceVariable(u32),
    MissingSubgroupCapability,
    UnbalancedFunction,
    MissingBlockLabel,
    UnterminatedBlock,
    FunctionVarAfterCode,
}

/// Summary extracted by [`validate_spirv_1_5`] from a validated SPIR-V 1.5 module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpvModuleInfo {
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub entry_name: String,
    pub local_size: [u32; 3],
    pub capabilities: Vec<u32>,
    pub storage_bindings: Vec<u32>,
    pub readonly_bindings: Vec<u32>,
    pub push_constant_members: u32,
    pub uses_subgroup_ops: bool,
    pub instruction_count: usize,
}

/// Map a SPIR-V opcode to its Khronos logical layout section rank (`0..=8`).
fn section_rank(opc: u16) -> u8 {
    match opc {
        op::CAPABILITY => 0,
        op::EXT_INST_IMPORT => 1,
        op::MEMORY_MODEL => 2,
        op::ENTRY_POINT => 3,
        op::EXECUTION_MODE => 4,
        op::DECORATE | op::MEMBER_DECORATE => 5,
        op::TYPE_VOID
        | op::TYPE_BOOL
        | op::TYPE_INT
        | op::TYPE_FLOAT
        | op::TYPE_VECTOR
        | op::TYPE_RUNTIME_ARRAY
        | op::TYPE_STRUCT
        | op::TYPE_POINTER
        | op::TYPE_FUNCTION
        | op::CONSTANT
        | op::VARIABLE => 6,
        op::FUNCTION => 7,
        _ => 8,
    }
}

/// Return the result ID defined by an instruction (if any).
fn defined_result_id(opc: u16, args: &[u32]) -> Option<u32> {
    match opc {
        op::EXT_INST_IMPORT
        | op::TYPE_VOID
        | op::TYPE_BOOL
        | op::TYPE_INT
        | op::TYPE_FLOAT
        | op::TYPE_VECTOR
        | op::TYPE_RUNTIME_ARRAY
        | op::TYPE_STRUCT
        | op::TYPE_POINTER
        | op::TYPE_FUNCTION
        | op::LABEL => args.first().copied(),
        op::CONSTANT
        | op::FUNCTION
        | op::VARIABLE
        | op::LOAD
        | op::ACCESS_CHAIN
        | op::COMPOSITE_EXTRACT
        | op::CONVERT_U_TO_F
        | op::I_ADD
        | op::F_ADD
        | op::I_SUB
        | op::F_SUB
        | op::I_MUL
        | op::F_MUL
        | op::U_DIV
        | op::U_MOD
        | op::I_EQUAL
        | op::U_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::EXT_INST
        | op::GROUP_NON_UNIFORM_F_ADD => args.get(1).copied(),
        _ => None,
    }
}

fn is_terminator(opc: u16) -> bool {
    matches!(opc, op::BRANCH | op::BRANCH_CONDITIONAL | op::RETURN)
}

/// Validate a SPIR-V 1.5 compute shader binary module against Khronos header,
/// section ordering, SSA ID-bound, entry-point interface, subgroup capability,
/// and basic-block structure invariants.
pub fn validate_spirv_1_5(words: &[u32]) -> Result<SpvModuleInfo, SpvValidationError> {
    if words.len() < 5 {
        return Err(SpvValidationError::TruncatedHeader);
    }
    if words[0] != SPIRV_MAGIC {
        return Err(SpvValidationError::BadMagic);
    }
    let version = words[1];
    if version != SPIRV_VERSION_1_5 {
        return Err(SpvValidationError::UnsupportedVersion(version));
    }
    let generator = words[2];
    let bound = words[3];
    if bound <= 1 {
        return Err(SpvValidationError::InvalidBound);
    }
    if words[4] != 0 {
        return Err(SpvValidationError::NonZeroSchema);
    }

    let mut capabilities = Vec::new();
    let mut has_memory_model = false;
    let mut entry_fn: Option<u32> = None;
    let mut entry_name = String::new();
    let mut entry_interfaces = BTreeSet::new();
    let mut local_size: Option<[u32; 3]> = None;

    let mut defined_ids = BTreeSet::new();
    let mut global_vars = BTreeSet::new();
    let mut var_bindings: Vec<(u32, u32)> = Vec::new();
    let mut var_pointee: Vec<(u32, u32)> = Vec::new();
    let mut ptr_pointee: Vec<(u32, u32)> = Vec::new();
    let mut struct_members: Vec<(u32, u32)> = Vec::new();
    let mut readonly_structs = BTreeSet::new();
    let mut push_const_structs = BTreeSet::new();
    let mut uses_subgroup_ops = false;

    let mut cur_section = 0u8;
    let mut in_fn = false;
    let mut in_entry_block = false;
    let mut seen_non_var_in_entry = false;
    let mut in_block = false;
    let mut instruction_count = 0usize;

    let mut i = 5usize;
    while i < words.len() {
        let head = words[i];
        let count = (head >> 16) as usize;
        let opc = (head & 0xffff) as u16;
        if count == 0 || i + count > words.len() {
            return Err(SpvValidationError::TruncatedInstruction(i));
        }
        let args = &words[i + 1..i + count];
        instruction_count += 1;

        // Check logical section ordering outside function bodies.
        if !in_fn {
            let rank = section_rank(opc);
            if rank < cur_section {
                return Err(SpvValidationError::InvalidSectionOrder {
                    opcode: opc,
                    word_index: i,
                });
            }
            cur_section = rank;
        }

        // Check SSA uniqueness & ID bound.
        if let Some(res_id) = defined_result_id(opc, args) {
            if res_id == 0 || res_id >= bound {
                return Err(SpvValidationError::IdOutOfBounds(res_id));
            }
            if !defined_ids.insert(res_id) {
                return Err(SpvValidationError::DuplicateResultId(res_id));
            }
        }

        if in_fn {
            match opc {
                op::FUNCTION_END => {
                    if in_block {
                        return Err(SpvValidationError::UnterminatedBlock);
                    }
                    in_fn = false;
                    in_entry_block = false;
                }
                op::LABEL => {
                    if in_block {
                        return Err(SpvValidationError::UnterminatedBlock);
                    }
                    in_block = true;
                    if seen_non_var_in_entry {
                        in_entry_block = false;
                    }
                }
                op::VARIABLE => {
                    if !in_block {
                        return Err(SpvValidationError::MissingBlockLabel);
                    }
                    if !in_entry_block || seen_non_var_in_entry {
                        return Err(SpvValidationError::FunctionVarAfterCode);
                    }
                }
                _ => {
                    if !in_block {
                        return Err(SpvValidationError::MissingBlockLabel);
                    }
                    seen_non_var_in_entry = true;
                    if opc == op::GROUP_NON_UNIFORM_F_ADD {
                        uses_subgroup_ops = true;
                    }
                    if is_terminator(opc) {
                        in_block = false;
                        in_entry_block = false;
                    }
                }
            }
        } else {
            match opc {
                op::CAPABILITY => {
                    if let Some(&c) = args.first() {
                        capabilities.push(c);
                    }
                }
                op::MEMORY_MODEL => {
                    if args.len() == 2 && args[0] == ADDR_MODEL_LOGICAL && args[1] == MEM_MODEL_GLSL450 {
                        has_memory_model = true;
                    }
                }
                op::ENTRY_POINT => {
                    if args.len() >= 3 && args[0] == EXEC_MODEL_GL_COMPUTE {
                        entry_fn = Some(args[1]);
                        let (name, used) = decode_string(&args[2..]);
                        entry_name = name;
                        for &iface in &args[2 + used..] {
                            entry_interfaces.insert(iface);
                        }
                    }
                }
                op::EXECUTION_MODE => {
                    if args.len() >= 5 && args[1] == EXEC_MODE_LOCAL_SIZE {
                        local_size = Some([args[2], args[3], args[4]]);
                    }
                }
                op::DECORATE => {
                    if args.len() >= 3 && args[1] == deco::BINDING {
                        var_bindings.push((args[0], args[2]));
                    }
                }
                op::MEMBER_DECORATE => {
                    if args.len() >= 3 && args[2] == deco::NON_WRITABLE {
                        readonly_structs.insert(args[0]);
                    }
                }
                op::TYPE_STRUCT => {
                    if let Some(&st_id) = args.first() {
                        struct_members.push((st_id, (args.len() - 1) as u32));
                    }
                }
                op::TYPE_POINTER => {
                    if args.len() >= 3 {
                        ptr_pointee.push((args[0], args[2]));
                    }
                }
                op::VARIABLE => {
                    if args.len() >= 3 {
                        let ptr_ty = args[0];
                        let var_id = args[1];
                        let sc = args[2];
                        global_vars.insert(var_id);
                        if let Some(&(_, pointee)) = ptr_pointee.iter().find(|&&(p, _)| p == ptr_ty) {
                            var_pointee.push((var_id, pointee));
                            if sc == storage::PUSH_CONSTANT {
                                push_const_structs.insert(pointee);
                            }
                        }
                    }
                }
                op::FUNCTION => {
                    in_fn = true;
                    in_entry_block = true;
                    seen_non_var_in_entry = false;
                    in_block = false;
                }
                _ => {}
            }
        }

        i += count;
    }

    if in_fn {
        return Err(SpvValidationError::UnbalancedFunction);
    }
    if !has_memory_model {
        return Err(SpvValidationError::MissingMemoryModel);
    }
    let Some(ep_fn) = entry_fn else {
        return Err(SpvValidationError::MissingComputeEntryPoint);
    };
    if !defined_ids.contains(&ep_fn) || entry_name.is_empty() {
        return Err(SpvValidationError::MissingComputeEntryPoint);
    }
    let Some(ls) = local_size else {
        return Err(SpvValidationError::MissingLocalSize);
    };
    let wg_threads = ls[0].saturating_mul(ls[1]).saturating_mul(ls[2]);
    if wg_threads == 0 || wg_threads % 32 != 0 {
        return Err(SpvValidationError::InvalidLocalSize);
    }
    // SPIR-V 1.4/1.5 rule: every global interface variable must be listed on OpEntryPoint.
    for &gv in &global_vars {
        if !entry_interfaces.contains(&gv) {
            return Err(SpvValidationError::MissingInterfaceVariable(gv));
        }
    }
    for &iface in &entry_interfaces {
        if !global_vars.contains(&iface) {
            return Err(SpvValidationError::IdOutOfBounds(iface));
        }
    }
    if uses_subgroup_ops
        && (!capabilities.contains(&cap::GROUP_NON_UNIFORM)
            || !capabilities.contains(&cap::GROUP_NON_UNIFORM_ARITHMETIC))
    {
        return Err(SpvValidationError::MissingSubgroupCapability);
    }

    let mut storage_bindings = Vec::new();
    let mut readonly_bindings = Vec::new();
    for &(var_id, binding) in &var_bindings {
        storage_bindings.push(binding);
        if let Some(&(_, st_id)) = var_pointee.iter().find(|&&(v, _)| v == var_id) {
            if readonly_structs.contains(&st_id) {
                readonly_bindings.push(binding);
            }
        }
    }
    storage_bindings.sort_unstable();
    readonly_bindings.sort_unstable();

    let mut push_constant_members = 0u32;
    for &st_id in &push_const_structs {
        if let Some(&(_, count)) = struct_members.iter().find(|&&(s, _)| s == st_id) {
            push_constant_members += count;
        }
    }

    Ok(SpvModuleInfo {
        version,
        generator,
        bound,
        entry_name,
        local_size: ls,
        capabilities,
        storage_bindings,
        readonly_bindings,
        push_constant_members,
        uses_subgroup_ops,
        instruction_count,
    })
}
