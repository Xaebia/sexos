// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SPIR-V modules: reading the words a Vulkan program hands to `vkCreateShaderModule`,
//! and a small builder that writes them (for tests, and for kernels SexOS generates).
//!
//! Opcodes and enums are from Khronos' `spirv.core.grammar.json` (MIT-style licence).

use alloc::vec::Vec;

pub const MAGIC: u32 = 0x0723_0203;

pub mod op {
    pub const SOURCE_CONTINUED: u16 = 2;
    pub const SOURCE: u16 = 3;
    pub const SOURCE_EXTENSION: u16 = 4;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const LINE: u16 = 8;
    pub const NO_LINE: u16 = 317;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const RETURN_VALUE: u16 = 254;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const BITCAST: u16 = 124;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const ARRAY_LENGTH: u16 = 68;
    pub const IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_INSERT_DYNAMIC: u16 = 78;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const U_DIV: u16 = 134;
    pub const U_MOD: u16 = 137;
    pub const F_DIV: u16 = 136;
    pub const LOOP_MERGE: u16 = 246;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
    pub const GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_I_MUL: u16 = 351;
    pub const GROUP_NON_UNIFORM_F_MUL: u16 = 352;
    pub const GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
    pub const GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
    pub const GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
    pub const BIT_REVERSE: u16 = 204;
    pub const SWITCH: u16 = 251;
    pub const BIT_COUNT: u16 = 205;
    pub const F_MUL: u16 = 133;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const EXT_INST: u16 = 12;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    /// `discard`, and SPIR-V 1.6's names for it.
    pub const KILL: u16 = 252;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const DEMOTE_TO_HELPER: u16 = 5380;
    pub const UNREACHABLE: u16 = 255;
    // Stage V4: the rest of what llama.cpp's and Magnitude's compute shaders use.
    pub const UNDEF: u16 = 1;
    pub const CONSTANT_NULL: u16 = 46;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const S_DIV: u16 = 135;
    pub const S_REM: u16 = 138;
    pub const S_MOD: u16 = 139;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const DOT: u16 = 148;
    // Matrices, and what `expand` turns into the rest.
    pub const TYPE_MATRIX: u16 = 24;
    pub const COPY_OBJECT: u16 = 83;
    pub const TRANSPOSE: u16 = 84;
    pub const COPY_LOGICAL: u16 = 400;
    pub const F_REM: u16 = 140;
    pub const F_MOD: u16 = 141;
    pub const MATRIX_TIMES_SCALAR: u16 = 143;
    pub const VECTOR_TIMES_MATRIX: u16 = 144;
    pub const MATRIX_TIMES_VECTOR: u16 = 145;
    pub const MATRIX_TIMES_MATRIX: u16 = 146;
    pub const OUTER_PRODUCT: u16 = 147;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ANY: u16 = 154;
    pub const ALL: u16 = 155;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const NOT: u16 = 200;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    // Images and samplers.
    pub const TYPE_IMAGE: u16 = 25;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    pub const FWIDTH: u16 = 209;
    pub const FWIDTH_COARSE: u16 = 215;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
}

pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const OUTPUT: u32 = 3;
    pub const UNIFORM: u32 = 2;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
    /// Buffer device addresses (SPV_KHR_physical_storage_buffer).
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const ROW_MAJOR: u32 = 4;
    pub const MATRIX_STRIDE: u32 = 7;
    pub const BUFFER_BLOCK: u32 = 3;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const INDEX: u32 = 32;
    pub const FLAT: u32 = 14;
    pub const LOCATION: u32 = 30;
    pub const COMPONENT: u32 = 31;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
}

pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const POINT_SIZE: u32 = 1;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const FRAG_COORD: u32 = 15;
    pub const FRONT_FACING: u32 = 17;
    pub const FRAG_DEPTH: u32 = 22;
    pub const NUM_WORKGROUPS: u32 = 24;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_SIZE: u32 = 36;
    pub const NUM_SUBGROUPS: u32 = 38;
    pub const SUBGROUP_ID: u32 = 40;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
}

pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
/// GLSL.std.450 `Sin` and `Cos`.
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_EXP: u32 = 27;
pub const GLSL_INVERSE_SQRT: u32 = 32;
pub const GLSL_FMAX: u32 = 40;
/// GLSL.std.450 `Fma`.
pub const GLSL_FMA: u32 = 50;
/// GLSL.std.450 `UnpackHalf2x16`.
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
/// More GLSL.std.450 instructions (stage V4).
pub mod glsl {
    pub const F_SIGN: u32 = 6;
    pub const S_SIGN: u32 = 7;
    pub const RADIANS: u32 = 11;
    pub const DEGREES: u32 = 12;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const TAN: u32 = 15;
    pub const ASIN: u32 = 16;
    pub const ACOS: u32 = 17;
    pub const ATAN: u32 = 18;
    pub const SINH: u32 = 19;
    pub const COSH: u32 = 20;
    pub const ASINH: u32 = 22;
    pub const ACOSH: u32 = 23;
    pub const ATANH: u32 = 24;
    pub const ATAN2: u32 = 25;
    pub const EXP: u32 = 27;
    pub const INVERSE_SQRT: u32 = 32;
    pub const DETERMINANT: u32 = 33;
    pub const MATRIX_INVERSE: u32 = 34;
    pub const MODF: u32 = 35;
    pub const MODF_STRUCT: u32 = 36;
    pub const F_MAX: u32 = 40;
    pub const STEP: u32 = 48;
    pub const SMOOTH_STEP: u32 = 49;
    pub const FMA: u32 = 50;
    pub const LDEXP: u32 = 53;
    pub const PACK_SNORM_4X8: u32 = 54;
    pub const PACK_UNORM_4X8: u32 = 55;
    pub const PACK_SNORM_2X16: u32 = 56;
    pub const PACK_UNORM_2X16: u32 = 57;
    pub const UNPACK_SNORM_2X16: u32 = 60;
    pub const UNPACK_UNORM_2X16: u32 = 61;
    pub const UNPACK_SNORM_4X8: u32 = 63;
    pub const UNPACK_UNORM_4X8: u32 = 64;
    pub const LENGTH: u32 = 66;
    pub const DISTANCE: u32 = 67;
    pub const CROSS: u32 = 68;
    pub const NORMALIZE: u32 = 69;
    pub const FACE_FORWARD: u32 = 70;
    pub const REFLECT: u32 = 71;
    pub const REFRACT: u32 = 72;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
    pub const ROUND: u32 = 1;
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const TANH: u32 = 21;
    pub const POW: u32 = 26;
    pub const LOG: u32 = 28;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const U_CLAMP: u32 = 44;
    pub const S_CLAMP: u32 = 45;
    pub const F_MIX: u32 = 46;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    Truncated,
    NoComputeEntry,
    Unsupported(u16),
    BadId(u32),
    Shape(&'static str),
}

/// One instruction: opcode and its operand words.
#[derive(Clone, Copy, Debug)]
pub struct Inst<'a> {
    pub op: u16,
    pub args: &'a [u32],
}

/// The header and the instruction stream, checked for length.
pub struct Module<'a> {
    pub version: u32,
    pub bound: u32,
    words: &'a [u32],
}

impl<'a> Module<'a> {
    pub fn parse(words: &'a [u32]) -> Result<Module<'a>, Error> {
        if words.len() < 5 {
            return Err(Error::Truncated);
        }
        if words[0] != MAGIC {
            return Err(Error::BadMagic);
        }
        let m = Module { version: words[1], bound: words[3], words };
        // Walk once so later iteration never needs to fail.
        let mut i = 5;
        while i < words.len() {
            let n = (words[i] >> 16) as usize;
            if n == 0 || i + n > words.len() {
                return Err(Error::Truncated);
            }
            i += n;
        }
        Ok(m)
    }

    pub fn insts(&self) -> impl Iterator<Item = Inst<'a>> + '_ {
        let words = self.words;
        let mut i = 5;
        core::iter::from_fn(move || {
            if i >= words.len() {
                return None;
            }
            let w = words[i];
            let n = (w >> 16) as usize;
            let inst = Inst { op: (w & 0xffff) as u16, args: &words[i + 1..i + n] };
            i += n;
            Some(inst)
        })
    }
}

/// Bytes as handed to `vkCreateShaderModule` (little-endian words).
pub fn words_from_bytes(b: &[u8]) -> Option<Vec<u32>> {
    if b.len() % 4 != 0 {
        return None;
    }
    Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Writes SPIR-V. Ids are handed out in order from 1.
pub struct Builder {
    next: u32,
    pub head: Vec<u32>,
    pub annotations: Vec<u32>,
    pub globals: Vec<u32>,
    pub body: Vec<u32>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Builder {
        Builder { next: 1, head: Vec::new(), annotations: Vec::new(), globals: Vec::new(), body: Vec::new() }
    }
    pub fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
    fn emit(dst: &mut Vec<u32>, op: u16, args: &[u32]) {
        dst.push((((args.len() + 1) as u32) << 16) | op as u32);
        dst.extend_from_slice(args);
    }
    pub fn head(&mut self, op: u16, args: &[u32]) {
        Self::emit(&mut self.head, op, args)
    }
    pub fn deco(&mut self, op: u16, args: &[u32]) {
        Self::emit(&mut self.annotations, op, args)
    }
    pub fn global(&mut self, op: u16, args: &[u32]) {
        Self::emit(&mut self.globals, op, args)
    }
    pub fn code(&mut self, op: u16, args: &[u32]) {
        Self::emit(&mut self.body, op, args)
    }
    /// Defines a new id with `op result_type? id args...` in the globals section.
    pub fn ty(&mut self, op: u16, args: &[u32]) -> u32 {
        let id = self.id();
        let mut a = Vec::with_capacity(args.len() + 1);
        a.push(id);
        a.extend_from_slice(args);
        self.global(op, &a);
        id
    }
    pub fn constant(&mut self, ty: u32, value: u32) -> u32 {
        let id = self.id();
        self.global(op::CONSTANT, &[ty, id, value]);
        id
    }
    /// A body instruction with result type and result id.
    pub fn val(&mut self, op: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        let mut a = Vec::with_capacity(args.len() + 2);
        a.push(ty);
        a.push(id);
        a.extend_from_slice(args);
        self.code(op, &a);
        id
    }
    pub fn finish(self) -> Vec<u32> {
        let mut out = alloc::vec![MAGIC, 0x0001_0300, 0, self.next, 0];
        out.extend(self.head);
        out.extend(self.annotations);
        out.extend(self.globals);
        out.extend(self.body);
        out
    }
}

/// Packs a literal string the way SPIR-V does (nul-terminated, word-padded).
pub fn string_words(s: &str) -> Vec<u32> {
    let mut b: Vec<u8> = s.as_bytes().to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
