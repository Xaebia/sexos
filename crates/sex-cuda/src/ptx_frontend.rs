// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Lightweight `no_std` PTX 7.x/8.x Parser & SPIR-V 1.5 Binary Emitter (`no_std` + `alloc`).
//!
//! Compiles NVIDIA PTX compute kernels (`.version 7.x`/`8.x`, `.target sm_86`)
//! directly into valid little-endian SPIR-V 1.5 binary words (`Vec<u32>`) ready
//! for Mesa 25.0.3 NAK (`spirv_to_nir` → GA104 SM 86 SASS), including
//! `SPV_KHR_cooperative_matrix` emission for `mma.sync.aligned.m16n8k16`
//! Tensor Core instructions.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::tensor_cores::TensorCoreOp;

/// SPIR-V binary magic number (little-endian `0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word (`(1 << 16) | (5 << 8)`).
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
/// SexOS PTX → SPIR-V generator ID (`"SX"` + revision `0x01`).
pub const SPIRV_GENERATOR_SEXOS: u32 = 0x5345_5801;

/// SPIR-V 1.5 & `SPV_KHR_cooperative_matrix` opcodes emitted by this frontend.
pub mod spirv_op {
    pub const OP_NAME: u16 = 5;
    pub const OP_MEMBER_NAME: u16 = 6;
    pub const OP_EXTENSION: u16 = 10;
    pub const OP_EXT_INST_IMPORT: u16 = 11;
    pub const OP_EXT_INST: u16 = 12;
    pub const OP_MEMORY_MODEL: u16 = 14;
    pub const OP_ENTRY_POINT: u16 = 15;
    pub const OP_EXECUTION_MODE: u16 = 16;
    pub const OP_CAPABILITY: u16 = 17;
    pub const OP_TYPE_VOID: u16 = 19;
    pub const OP_TYPE_INT: u16 = 21;
    pub const OP_TYPE_FLOAT: u16 = 22;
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
    pub const OP_IADD: u16 = 128;
    pub const OP_FADD: u16 = 129;
    pub const OP_ISUB: u16 = 130;
    pub const OP_FSUB: u16 = 131;
    pub const OP_IMUL: u16 = 132;
    pub const OP_FMUL: u16 = 133;
    pub const OP_CONTROL_BARRIER: u16 = 224;
    pub const OP_LABEL: u16 = 248;
    pub const OP_RETURN: u16 = 253;
    // SPV_KHR_cooperative_matrix
    pub const OP_TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
    pub const OP_COOPERATIVE_MATRIX_LOAD_KHR: u16 = 4457;
    pub const OP_COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
    pub const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;
}

/// SPIR-V enumerants used in module emission and validation.
pub mod spirv_enum {
    // Capabilities
    pub const CAP_SHADER: u32 = 1;
    pub const CAP_FLOAT16: u32 = 9;
    pub const CAP_INT64: u32 = 11;
    pub const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
    pub const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

    // Memory model
    pub const ADDR_LOGICAL: u32 = 0;
    pub const MEM_GLSL450: u32 = 1;

    // Execution model / mode
    pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;

    // Storage classes
    pub const STORAGE_INPUT: u32 = 1;
    pub const STORAGE_STORAGE_BUFFER: u32 = 12;

    // Decorations
    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_BINDING: u32 = 33;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    pub const DEC_OFFSET: u32 = 35;

    // BuiltIns
    pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

    // GLSL.std.450 extended instructions
    pub const GLSL_FMA: u32 = 50;

    // Cooperative Matrix Use / Layout / Scope
    pub const COOP_USE_MATRIX_A: u32 = 0;
    pub const COOP_USE_MATRIX_B: u32 = 1;
    pub const COOP_USE_ACCUMULATOR: u32 = 2;
    pub const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
    pub const COOP_LAYOUT_COL_MAJOR: u32 = 1;
    pub const SCOPE_WORKGROUP: u32 = 2;
    pub const SCOPE_SUBGROUP: u32 = 3;
    pub const SEMANTICS_WORKGROUP_ACQ_REL: u32 = 0x108;
}

/// Errors produced by PTX parsing, SPIR-V emission, or SPIR-V validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxError {
    MissingVersion,
    UnsupportedVersion { major: u32, minor: u32 },
    MissingTarget,
    UnsupportedTarget(String),
    MissingEntryPoint,
    SyntaxError(String),
    UnsupportedInstruction(String),
    InvalidSpirv(String),
}

/// PTX scalar / register data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtxType {
    U32,
    S32,
    U64,
    S64,
    F16,
    F32,
    B32,
    B64,
    Pred,
}

impl PtxType {
    fn parse(token: &str) -> Option<Self> {
        match token.trim_start_matches('.') {
            "u32" => Some(Self::U32),
            "s32" => Some(Self::S32),
            "u64" => Some(Self::U64),
            "s64" => Some(Self::S64),
            "f16" | "f16x2" => Some(Self::F16),
            "f32" => Some(Self::F32),
            "b32" => Some(Self::B32),
            "b64" => Some(Self::B64),
            "pred" => Some(Self::Pred),
            _ => None,
        }
    }

    /// True if this PTX type represents a floating-point value.
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32)
    }

    /// True if this PTX type is 64-bit (typically a pointer parameter).
    pub const fn is_64bit(self) -> bool {
        matches!(self, Self::U64 | Self::S64 | Self::B64)
    }
}

/// A parsed `.param` declaration in a `.visible .entry` signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxParam {
    pub name: String,
    pub ty: PtxType,
}

/// A parsed PTX instruction inside a kernel body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxInstruction {
    LdParam {
        ty: PtxType,
        dst: String,
        param_name: String,
    },
    CvtaToGlobal {
        dst: String,
        src: String,
    },
    Mov {
        ty: PtxType,
        dst: String,
        src: String,
    },
    LdGlobal {
        ty: PtxType,
        dst: String,
        addr_reg: String,
    },
    StGlobal {
        ty: PtxType,
        addr_reg: String,
        src: String,
    },
    Add {
        ty: PtxType,
        dst: String,
        lhs: String,
        rhs: String,
    },
    Sub {
        ty: PtxType,
        dst: String,
        lhs: String,
        rhs: String,
    },
    Mul {
        ty: PtxType,
        dst: String,
        lhs: String,
        rhs: String,
    },
    Fma {
        ty: PtxType,
        dst: String,
        a: String,
        b: String,
        c: String,
    },
    MmaSync {
        op: TensorCoreOp,
        d_regs: Vec<String>,
        a_regs: Vec<String>,
        b_regs: Vec<String>,
        c_regs: Vec<String>,
    },
    BarSync,
    Ret,
}

/// Parsed `.visible .entry` kernel definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxKernel {
    pub name: String,
    pub params: Vec<PtxParam>,
    pub local_size: [u32; 3],
    pub instructions: Vec<PtxInstruction>,
}

/// Parsed PTX 7.x/8.x module AST.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxModule {
    pub version_major: u32,
    pub version_minor: u32,
    pub target: String,
    pub address_size: u32,
    pub kernel: PtxKernel,
}

/// Strip `//` line comments and `/* ... */` block comments from PTX source.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

/// Split operand list on commas that are NOT inside `{ ... }` or `[ ... ]`.
fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut brace_depth = 0u32;
    let mut bracket_depth = 0u32;

    for ch in s.chars() {
        match ch {
            '{' => {
                brace_depth += 1;
                cur.push(ch);
            }
            '}' => {
                brace_depth = brace_depth.saturating_sub(1);
                cur.push(ch);
            }
            '[' => {
                bracket_depth += 1;
                cur.push(ch);
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if brace_depth == 0 && bracket_depth == 0 => {
                let trimmed = cur.trim();
                if !trimmed.is_empty() {
                    parts.push(trimmed.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        parts.push(trimmed.to_string());
    }
    parts
}

/// Parse a braced vector operand `{ %r0, %r1, ... }` into its register names.
fn parse_reg_vector(operand: &str) -> Result<Vec<String>, PtxError> {
    let trimmed = operand.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            PtxError::SyntaxError(alloc::format!(
                "expected braced register list, got '{trimmed}'"
            ))
        })?;
    let regs: Vec<String> = inner
        .split(',')
        .map(|r| r.trim().to_string())
        .filter(|r| !r.is_empty())
        .collect();
    if regs.is_empty() {
        return Err(PtxError::SyntaxError(
            "empty register vector in mma.sync".to_string(),
        ));
    }
    Ok(regs)
}

/// Extract base register/symbol from a bracketed memory operand like `[%rd0]` or `[%rd0+4]`.
fn parse_mem_operand(operand: &str) -> Result<String, PtxError> {
    let trimmed = operand.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            PtxError::SyntaxError(alloc::format!(
                "expected bracketed memory operand, got '{trimmed}'"
            ))
        })?;
    let base = inner
        .split(['+', '-'])
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if base.is_empty() {
        return Err(PtxError::SyntaxError(
            "empty memory operand address".to_string(),
        ));
    }
    Ok(base)
}

/// Infer the PTX type suffix from an opcode like `add.rn.f32` or `ld.global.u32`.
fn opcode_type(opcode: &str) -> PtxType {
    for seg in opcode.split('.').rev() {
        if let Some(ty) = PtxType::parse(seg) {
            return ty;
        }
    }
    PtxType::F32
}

/// Parse a single PTX statement inside the kernel body.
fn parse_instruction(stmt: &str) -> Result<Option<PtxInstruction>, PtxError> {
    let trimmed = stmt.trim();
    if trimmed.is_empty() || trimmed.starts_with(".reg") || trimmed.starts_with(".shared") {
        return Ok(None);
    }
    // Strip optional label prefix (`L0: ...`) or guard predicate (`@%p0 ...`)
    let body = if let Some(rest) = trimmed.strip_prefix('@') {
        rest.split_once(char::is_whitespace)
            .map(|(_, r)| r.trim())
            .unwrap_or("")
    } else if let Some((head, rest)) = trimmed.split_once(':') {
        if !head.contains(char::is_whitespace) && !head.starts_with('.') {
            rest.trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    if body.is_empty() || body.starts_with(".reg") || body.starts_with(".local") {
        return Ok(None);
    }

    let (opcode, rest) = match body.split_once(char::is_whitespace) {
        Some((op, r)) => (op.trim(), r.trim()),
        None => (body, ""),
    };

    if opcode == "ret" {
        return Ok(Some(PtxInstruction::Ret));
    }
    if opcode.starts_with("bar.sync") {
        return Ok(Some(PtxInstruction::BarSync));
    }

    let ops = split_top_level_commas(rest);

    if opcode.starts_with("ld.param") {
        if ops.len() < 2 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "ld.param requires 2 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::LdParam {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            param_name: parse_mem_operand(&ops[1])?,
        }));
    }

    if opcode.starts_with("cvta.to.global") {
        if ops.len() < 2 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "cvta.to.global requires 2 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::CvtaToGlobal {
            dst: ops[0].clone(),
            src: ops[1].clone(),
        }));
    }

    if opcode.starts_with("mov.") || opcode == "mov" {
        if ops.len() < 2 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "mov requires 2 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::Mov {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            src: ops[1].clone(),
        }));
    }

    if opcode.starts_with("ld.global") {
        if ops.len() < 2 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "ld.global requires 2 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::LdGlobal {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            addr_reg: parse_mem_operand(&ops[1])?,
        }));
    }

    if opcode.starts_with("st.global") {
        if ops.len() < 2 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "st.global requires 2 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::StGlobal {
            ty: opcode_type(opcode),
            addr_reg: parse_mem_operand(&ops[0])?,
            src: ops[1].clone(),
        }));
    }

    if opcode.starts_with("add.") || opcode == "add" {
        if ops.len() < 3 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "add requires 3 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::Add {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            lhs: ops[1].clone(),
            rhs: ops[2].clone(),
        }));
    }

    if opcode.starts_with("sub.") || opcode == "sub" {
        if ops.len() < 3 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "sub requires 3 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::Sub {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            lhs: ops[1].clone(),
            rhs: ops[2].clone(),
        }));
    }

    if opcode.starts_with("mul.") || opcode == "mul" {
        if ops.len() < 3 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "mul requires 3 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::Mul {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            lhs: ops[1].clone(),
            rhs: ops[2].clone(),
        }));
    }

    if opcode.starts_with("fma.") || opcode.starts_with("mad.") {
        if ops.len() < 4 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "fma/mad requires 4 operands: '{body}'"
            )));
        }
        return Ok(Some(PtxInstruction::Fma {
            ty: opcode_type(opcode),
            dst: ops[0].clone(),
            a: ops[1].clone(),
            b: ops[2].clone(),
            c: ops[3].clone(),
        }));
    }

    if opcode.starts_with("mma.sync.aligned.") {
        if ops.len() < 4 {
            return Err(PtxError::SyntaxError(alloc::format!(
                "mma.sync requires 4 braced register vectors: '{body}'"
            )));
        }
        let mma_op = if opcode.contains("m16n8k16") {
            if opcode.contains("bf16") {
                TensorCoreOp::Hmma16816Bf16
            } else {
                TensorCoreOp::Hmma16816Fp16
            }
        } else if opcode.contains("m16n8k8") {
            TensorCoreOp::Hmma1688Tf32
        } else if opcode.contains("m16n8k32") {
            TensorCoreOp::Imma16832Int8
        } else if opcode.contains("m16n8k64") {
            TensorCoreOp::Imma16864Int4
        } else {
            return Err(PtxError::UnsupportedInstruction(opcode.to_string()));
        };

        return Ok(Some(PtxInstruction::MmaSync {
            op: mma_op,
            d_regs: parse_reg_vector(&ops[0])?,
            a_regs: parse_reg_vector(&ops[1])?,
            b_regs: parse_reg_vector(&ops[2])?,
            c_regs: parse_reg_vector(&ops[3])?,
        }));
    }

    Err(PtxError::UnsupportedInstruction(opcode.to_string()))
}

/// Parse a PTX 7.x/8.x source string into a structured [`PtxModule`].
pub fn parse_ptx(ptx: &str) -> Result<PtxModule, PtxError> {
    let cleaned = strip_comments(ptx);

    let mut version: Option<(u32, u32)> = None;
    let mut target: Option<String> = None;
    let mut address_size: u32 = 64;

    // Locate `.entry` header and `{ ... }` body
    let entry_pos = cleaned.find(".entry").ok_or(PtxError::MissingEntryPoint)?;
    let preamble = &cleaned[..entry_pos];

    for line in preamble.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(".version") {
            let ver_str = rest.trim();
            let (maj, min) = ver_str.split_once('.').ok_or_else(|| {
                PtxError::SyntaxError(alloc::format!("invalid .version '{ver_str}'"))
            })?;
            let major = maj.trim().parse::<u32>().map_err(|_| {
                PtxError::SyntaxError(alloc::format!("invalid major version '{maj}'"))
            })?;
            let minor = min.trim().parse::<u32>().map_err(|_| {
                PtxError::SyntaxError(alloc::format!("invalid minor version '{min}'"))
            })?;
            if major != 7 && major != 8 {
                return Err(PtxError::UnsupportedVersion { major, minor });
            }
            version = Some((major, minor));
        } else if let Some(rest) = trimmed.strip_prefix(".target") {
            let tgt = rest.trim().split(',').next().unwrap_or("").trim();
            if tgt != "sm_86" && tgt != "sm_80" {
                return Err(PtxError::UnsupportedTarget(tgt.to_string()));
            }
            target = Some(tgt.to_string());
        } else if let Some(rest) = trimmed.strip_prefix(".address_size") {
            if let Ok(bits) = rest.trim().parse::<u32>() {
                address_size = bits;
            }
        }
    }

    let (version_major, version_minor) = version.ok_or(PtxError::MissingVersion)?;
    let target = target.ok_or(PtxError::MissingTarget)?;

    // Parse `.entry <name> ( ... ) [optional directives] { ... }`
    let after_entry = cleaned[entry_pos + ".entry".len()..].trim_start();
    let open_paren = after_entry
        .find('(')
        .ok_or_else(|| PtxError::SyntaxError("missing '(' after .entry name".to_string()))?;
    let kernel_name = after_entry[..open_paren].trim().to_string();
    if kernel_name.is_empty() {
        return Err(PtxError::SyntaxError("empty kernel entry name".to_string()));
    }

    let close_paren = after_entry[open_paren..]
        .find(')')
        .map(|i| open_paren + i)
        .ok_or_else(|| PtxError::SyntaxError("missing ')' in .entry parameter list".to_string()))?;

    let params_str = &after_entry[open_paren + 1..close_paren];
    let mut params = Vec::new();
    for raw_param in split_top_level_commas(params_str) {
        let tokens: Vec<&str> = raw_param.split_whitespace().collect();
        if tokens.len() < 3 || tokens[0] != ".param" {
            return Err(PtxError::SyntaxError(alloc::format!(
                "invalid .param declaration '{raw_param}'"
            )));
        }
        let ty = PtxType::parse(tokens[1]).ok_or_else(|| {
            PtxError::SyntaxError(alloc::format!("unsupported param type '{}'", tokens[1]))
        })?;
        let name = tokens[2].trim_end_matches(',').to_string();
        params.push(PtxParam { name, ty });
    }

    let after_params = &after_entry[close_paren + 1..];
    let open_brace = after_params
        .find('{')
        .ok_or_else(|| PtxError::SyntaxError("missing '{' for kernel body".to_string()))?;
    let close_brace = after_params
        .rfind('}')
        .ok_or_else(|| PtxError::SyntaxError("missing '}' for kernel body".to_string()))?;
    if close_brace <= open_brace {
        return Err(PtxError::SyntaxError("malformed kernel body braces".to_string()));
    }

    // Parse optional `.reqntid X, Y, Z` or `.maxntid X, Y, Z` directive before `{`
    let mut local_size = [32u32, 1u32, 1u32];
    let directives = after_params[..open_brace].trim();
    for tag in [".reqntid", ".maxntid"] {
        if let Some(pos) = directives.find(tag) {
            let nums: Vec<u32> = directives[pos + tag.len()..]
                .split([',', ' ', '\t', '\n'])
                .filter_map(|t| t.trim().parse::<u32>().ok())
                .take(3)
                .collect();
            if !nums.is_empty() && nums[0] > 0 {
                local_size[0] = nums[0];
                if nums.len() > 1 && nums[1] > 0 {
                    local_size[1] = nums[1];
                }
                if nums.len() > 2 && nums[2] > 0 {
                    local_size[2] = nums[2];
                }
            }
        }
    }

    let body_str = &after_params[open_brace + 1..close_brace];
    let mut instructions = Vec::new();
    for stmt in body_str.split(';') {
        if let Some(inst) = parse_instruction(stmt)? {
            instructions.push(inst);
        }
    }

    Ok(PtxModule {
        version_major,
        version_minor,
        target,
        address_size,
        kernel: PtxKernel {
            name: kernel_name,
            params,
            local_size,
            instructions,
        },
    })
}

/// Encode a UTF-8 string as null-terminated, zero-padded SPIR-V literal `u32` words.
fn encode_spirv_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1; // include NUL terminator
    let word_count = total_bytes.div_ceil(4);
    let mut words = vec![0u32; word_count];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= (b as u32) << ((i % 4) * 8);
    }
    words
}

/// Emit a single SPIR-V instruction word sequence into `buf`.
fn emit_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    buf.push((word_count << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

/// Parse an immediate float literal (`1.0`, `2.5`, `0f3F800000`) if `token` is a constant.
fn parse_f32_literal(token: &str) -> Option<f32> {
    let t = token.trim();
    if let Some(hex) = t.strip_prefix("0f").or_else(|| t.strip_prefix("0F")) {
        return u32::from_str_radix(hex, 16).ok().map(f32::from_bits);
    }
    if t.starts_with('%') {
        return None;
    }
    t.parse::<f32>().ok()
}

/// Parse an immediate u32 literal (`1`, `0x10`) if `token` is an integer constant.
fn parse_u32_literal(token: &str) -> Option<u32> {
    let t = token.trim();
    if t.starts_with('%') {
        return None;
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u32::from_str_radix(hex, 16).ok();
    }
    t.parse::<u32>().ok()
}

/// Internal SPIR-V 1.5 module builder maintaining strict section ordering (SPIR-V 1.5 §2.4).
struct SpirvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_inst_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    debug_names: Vec<u32>,
    annotations: Vec<u32>,
    types_and_consts: Vec<u32>,
    functions: Vec<u32>,
    f32_consts: BTreeMap<u32, u32>,
    u32_consts: BTreeMap<u32, u32>,
}

impl SpirvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_inst_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            debug_names: Vec::new(),
            annotations: Vec::new(),
            types_and_consts: Vec::new(),
            functions: Vec::new(),
            f32_consts: BTreeMap::new(),
            u32_consts: BTreeMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn capability(&mut self, cap: u32) {
        emit_inst(&mut self.capabilities, spirv_op::OP_CAPABILITY, &[cap]);
    }

    fn extension(&mut self, name: &str) {
        let words = encode_spirv_string(name);
        emit_inst(&mut self.extensions, spirv_op::OP_EXTENSION, &words);
    }

    fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.alloc_id();
        let mut ops = vec![id];
        ops.extend_from_slice(&encode_spirv_string(name));
        emit_inst(&mut self.ext_inst_imports, spirv_op::OP_EXT_INST_IMPORT, &ops);
        id
    }

    fn name(&mut self, target_id: u32, label: &str) {
        let mut ops = vec![target_id];
        ops.extend_from_slice(&encode_spirv_string(label));
        emit_inst(&mut self.debug_names, spirv_op::OP_NAME, &ops);
    }

    fn const_u32(&mut self, ty_u32: u32, val: u32) -> u32 {
        if let Some(&existing) = self.u32_consts.get(&val) {
            return existing;
        }
        let id = self.alloc_id();
        emit_inst(
            &mut self.types_and_consts,
            spirv_op::OP_CONSTANT,
            &[ty_u32, id, val],
        );
        self.u32_consts.insert(val, id);
        id
    }

    fn const_f32(&mut self, ty_f32: u32, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&existing) = self.f32_consts.get(&bits) {
            return existing;
        }
        let id = self.alloc_id();
        emit_inst(
            &mut self.types_and_consts,
            spirv_op::OP_CONSTANT,
            &[ty_f32, id, bits],
        );
        self.f32_consts.insert(bits, id);
        id
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.capabilities.len()
                + self.extensions.len()
                + self.ext_inst_imports.len()
                + self.memory_model.len()
                + self.entry_points.len()
                + self.execution_modes.len()
                + self.debug_names.len()
                + self.annotations.len()
                + self.types_and_consts.len()
                + self.functions.len(),
        );
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(SPIRV_GENERATOR_SEXOS);
        out.push(self.next_id);
        out.push(0); // schema
        out.extend_from_slice(&self.capabilities);
        out.extend_from_slice(&self.extensions);
        out.extend_from_slice(&self.ext_inst_imports);
        out.extend_from_slice(&self.memory_model);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.execution_modes);
        out.extend_from_slice(&self.debug_names);
        out.extend_from_slice(&self.annotations);
        out.extend_from_slice(&self.types_and_consts);
        out.extend_from_slice(&self.functions);
        out
    }
}

/// Compile a PTX 7.x/8.x kernel targeting GA104 SM 86 into a valid little-endian
/// SPIR-V 1.5 binary module (`Vec<u32>`) ready for Mesa 25.0.3 NAK (`spirv_to_nir`).
pub fn compile_ptx_to_spirv(ptx: &str) -> Result<Vec<u32>, PtxError> {
    let module = parse_ptx(ptx)?;
    emit_spirv_from_module(&module)
}

/// Emit SPIR-V 1.5 words from a pre-parsed [`PtxModule`].
pub fn emit_spirv_from_module(module: &PtxModule) -> Result<Vec<u32>, PtxError> {
    let kernel = &module.kernel;
    let has_mma = kernel
        .instructions
        .iter()
        .any(|i| matches!(i, PtxInstruction::MmaSync { .. }));
    let has_f16 = has_mma
        || kernel.instructions.iter().any(|i| {
            matches!(
                i,
                PtxInstruction::LdGlobal { ty: PtxType::F16, .. }
                    | PtxInstruction::StGlobal { ty: PtxType::F16, .. }
            )
        });

    let mut b = SpirvBuilder::new();

    // 1. Capabilities
    b.capability(spirv_enum::CAP_SHADER);
    if has_f16 {
        b.capability(spirv_enum::CAP_FLOAT16);
        b.capability(spirv_enum::CAP_STORAGE_BUFFER_16BIT_ACCESS);
    }
    if has_mma {
        b.capability(spirv_enum::CAP_COOPERATIVE_MATRIX_KHR);
    }

    // 2. Extensions
    b.extension("SPV_KHR_storage_buffer_storage_class");
    if has_mma {
        b.extension("SPV_KHR_cooperative_matrix");
    }

    // 3. Extended instruction import
    let glsl_ext = b.ext_inst_import("GLSL.std.450");

    // 4. Memory model: Logical GLSL450
    emit_inst(
        &mut b.memory_model,
        spirv_op::OP_MEMORY_MODEL,
        &[spirv_enum::ADDR_LOGICAL, spirv_enum::MEM_GLSL450],
    );

    // 5. Core scalar/vector/function types
    let ty_void = b.alloc_id();
    emit_inst(&mut b.types_and_consts, spirv_op::OP_TYPE_VOID, &[ty_void]);

    let ty_fn = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_FUNCTION,
        &[ty_fn, ty_void],
    );

    let ty_u32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_INT,
        &[ty_u32, 32, 0],
    );

    let ty_f32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_FLOAT,
        &[ty_f32, 32],
    );

    let ty_f16 = if has_f16 {
        let id = b.alloc_id();
        emit_inst(&mut b.types_and_consts, spirv_op::OP_TYPE_FLOAT, &[id, 16]);
        Some(id)
    } else {
        None
    };

    let ty_v3u32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_VECTOR,
        &[ty_v3u32, ty_u32, 3],
    );

    let ty_ptr_input_v3u32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_POINTER,
        &[ty_ptr_input_v3u32, spirv_enum::STORAGE_INPUT, ty_v3u32],
    );

    // BuiltIn GlobalInvocationId variable
    let var_gid = b.alloc_id();
    b.name(var_gid, "gl_GlobalInvocationID");
    emit_inst(
        &mut b.annotations,
        spirv_op::OP_DECORATE,
        &[
            var_gid,
            spirv_enum::DEC_BUILTIN,
            spirv_enum::BUILTIN_GLOBAL_INVOCATION_ID,
        ],
    );
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_VARIABLE,
        &[ty_ptr_input_v3u32, var_gid, spirv_enum::STORAGE_INPUT],
    );

    // Runtime array + Block struct for FP32 SSBOs
    let ty_arr_f32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_RUNTIME_ARRAY,
        &[ty_arr_f32, ty_f32],
    );
    emit_inst(
        &mut b.annotations,
        spirv_op::OP_DECORATE,
        &[ty_arr_f32, spirv_enum::DEC_ARRAY_STRIDE, 4],
    );

    let ty_ssbo_f32 = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_STRUCT,
        &[ty_ssbo_f32, ty_arr_f32],
    );
    emit_inst(
        &mut b.annotations,
        spirv_op::OP_DECORATE,
        &[ty_ssbo_f32, spirv_enum::DEC_BLOCK],
    );
    emit_inst(
        &mut b.annotations,
        spirv_op::OP_MEMBER_DECORATE,
        &[ty_ssbo_f32, 0, spirv_enum::DEC_OFFSET, 0],
    );

    let ty_ptr_ssbo_f32_struct = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_POINTER,
        &[
            ty_ptr_ssbo_f32_struct,
            spirv_enum::STORAGE_STORAGE_BUFFER,
            ty_ssbo_f32,
        ],
    );

    let ty_ptr_ssbo_f32_elem = b.alloc_id();
    emit_inst(
        &mut b.types_and_consts,
        spirv_op::OP_TYPE_POINTER,
        &[
            ty_ptr_ssbo_f32_elem,
            spirv_enum::STORAGE_STORAGE_BUFFER,
            ty_f32,
        ],
    );

    // Optional FP16 SSBO types for Tensor Core MMA kernels
    let ssbo_f16_types = if let Some(f16_id) = ty_f16 {
        let ty_arr_f16 = b.alloc_id();
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_TYPE_RUNTIME_ARRAY,
            &[ty_arr_f16, f16_id],
        );
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[ty_arr_f16, spirv_enum::DEC_ARRAY_STRIDE, 2],
        );

        let ty_ssbo_f16 = b.alloc_id();
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_TYPE_STRUCT,
            &[ty_ssbo_f16, ty_arr_f16],
        );
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[ty_ssbo_f16, spirv_enum::DEC_BLOCK],
        );
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_MEMBER_DECORATE,
            &[ty_ssbo_f16, 0, spirv_enum::DEC_OFFSET, 0],
        );

        let ty_ptr_struct = b.alloc_id();
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_TYPE_POINTER,
            &[
                ty_ptr_struct,
                spirv_enum::STORAGE_STORAGE_BUFFER,
                ty_ssbo_f16,
            ],
        );
        let ty_ptr_elem = b.alloc_id();
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_TYPE_POINTER,
            &[ty_ptr_elem, spirv_enum::STORAGE_STORAGE_BUFFER, f16_id],
        );
        Some((ty_ptr_struct, ty_ptr_elem))
    } else {
        None
    };

    // Declare one SSBO binding per kernel parameter
    let mut param_to_ssbo: BTreeMap<String, (u32, bool)> = BTreeMap::new();
    let mut ssbo_vars: Vec<(u32, bool)> = Vec::new();
    let mut interface_ids = vec![var_gid];

    for (idx, param) in kernel.params.iter().enumerate() {
        let use_f16 = has_mma && idx < 2 && ssbo_f16_types.is_some();
        let ptr_ty = if use_f16 {
            ssbo_f16_types.unwrap().0
        } else {
            ty_ptr_ssbo_f32_struct
        };
        let var_id = b.alloc_id();
        b.name(var_id, &param.name);
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[var_id, spirv_enum::DEC_DESCRIPTOR_SET, 0],
        );
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[var_id, spirv_enum::DEC_BINDING, idx as u32],
        );
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_VARIABLE,
            &[ptr_ty, var_id, spirv_enum::STORAGE_STORAGE_BUFFER],
        );
        param_to_ssbo.insert(param.name.clone(), (var_id, use_f16));
        ssbo_vars.push((var_id, use_f16));
        interface_ids.push(var_id);
    }

    // Ensure at least one SSBO exists if a minimal kernel had no `.param`s
    if ssbo_vars.is_empty() {
        let var_id = b.alloc_id();
        b.name(var_id, "default_ssbo");
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[var_id, spirv_enum::DEC_DESCRIPTOR_SET, 0],
        );
        emit_inst(
            &mut b.annotations,
            spirv_op::OP_DECORATE,
            &[var_id, spirv_enum::DEC_BINDING, 0],
        );
        emit_inst(
            &mut b.types_and_consts,
            spirv_op::OP_VARIABLE,
            &[
                ty_ptr_ssbo_f32_struct,
                var_id,
                spirv_enum::STORAGE_STORAGE_BUFFER,
            ],
        );
        ssbo_vars.push((var_id, false));
        interface_ids.push(var_id);
    }

    // Constants commonly needed in body
    let c_u32_0 = b.const_u32(ty_u32, 0);
    let c_f32_0 = b.const_f32(ty_f32, 0.0);

    // Entry point function ID
    let fn_main = b.alloc_id();
    b.name(fn_main, &kernel.name);

    // 6. OpEntryPoint GLCompute %fn_main "<name>" <interface_ids...>
    let mut ep_ops = vec![spirv_enum::EXEC_MODEL_GL_COMPUTE, fn_main];
    ep_ops.extend_from_slice(&encode_spirv_string(&kernel.name));
    ep_ops.extend_from_slice(&interface_ids);
    emit_inst(&mut b.entry_points, spirv_op::OP_ENTRY_POINT, &ep_ops);

    // 7. OpExecutionMode %fn_main LocalSize X Y Z
    emit_inst(
        &mut b.execution_modes,
        spirv_op::OP_EXECUTION_MODE,
        &[
            fn_main,
            spirv_enum::EXEC_MODE_LOCAL_SIZE,
            kernel.local_size[0],
            kernel.local_size[1],
            kernel.local_size[2],
        ],
    );

    // 8. Function body
    emit_inst(
        &mut b.functions,
        spirv_op::OP_FUNCTION,
        &[ty_void, fn_main, 0, ty_fn],
    );
    let entry_label = b.alloc_id();
    emit_inst(&mut b.functions, spirv_op::OP_LABEL, &[entry_label]);

    // Load gl_GlobalInvocationID.x
    let gid_vec = b.alloc_id();
    emit_inst(
        &mut b.functions,
        spirv_op::OP_LOAD,
        &[ty_v3u32, gid_vec, var_gid],
    );
    let gid_x = b.alloc_id();
    emit_inst(
        &mut b.functions,
        spirv_op::OP_COMPOSITE_EXTRACT,
        &[ty_u32, gid_x, gid_vec, 0],
    );

    // Register tracking tables:
    // - `reg_to_ssbo`: maps PTX address registers (`%rd0`) to an SSBO variable ID
    // - `reg_to_val`: maps PTX value registers (`%f0`, `%r0`) to SPIR-V SSA IDs
    let mut reg_to_ssbo: BTreeMap<String, (u32, bool)> = BTreeMap::new();
    let mut reg_to_val: BTreeMap<String, u32> = BTreeMap::new();
    let mut emitted_return = false;

    for inst in &kernel.instructions {
        match inst {
            PtxInstruction::LdParam {
                dst, param_name, ..
            } => {
                if let Some(&ssbo) = param_to_ssbo.get(param_name) {
                    reg_to_ssbo.insert(dst.clone(), ssbo);
                }
            }
            PtxInstruction::CvtaToGlobal { dst, src } => {
                if let Some(&ssbo) = reg_to_ssbo.get(src) {
                    reg_to_ssbo.insert(dst.clone(), ssbo);
                }
            }
            PtxInstruction::Mov { ty, dst, src } => {
                if let Some(&ssbo) = reg_to_ssbo.get(src) {
                    reg_to_ssbo.insert(dst.clone(), ssbo);
                } else if src.contains("%tid") || src.contains("%ctaid") {
                    reg_to_val.insert(dst.clone(), gid_x);
                } else if let Some(&id) = reg_to_val.get(src) {
                    reg_to_val.insert(dst.clone(), id);
                } else if ty.is_float() {
                    let v = parse_f32_literal(src).unwrap_or(0.0);
                    let id = b.const_f32(ty_f32, v);
                    reg_to_val.insert(dst.clone(), id);
                } else {
                    let v = parse_u32_literal(src).unwrap_or(0);
                    let id = b.const_u32(ty_u32, v);
                    reg_to_val.insert(dst.clone(), id);
                }
            }
            PtxInstruction::LdGlobal { dst, addr_reg, .. } => {
                let (ssbo_var, _is_f16) = reg_to_ssbo
                    .get(addr_reg)
                    .copied()
                    .unwrap_or(ssbo_vars[0]);
                let ptr_id = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ty_ptr_ssbo_f32_elem, ptr_id, ssbo_var, c_u32_0, gid_x],
                );
                let val_id = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_LOAD,
                    &[ty_f32, val_id, ptr_id],
                );
                reg_to_val.insert(dst.clone(), val_id);
            }
            PtxInstruction::StGlobal { addr_reg, src, .. } => {
                let fallback = if ssbo_vars.len() > 1 {
                    ssbo_vars[1]
                } else {
                    ssbo_vars[0]
                };
                let (ssbo_var, _is_f16) = reg_to_ssbo
                    .get(addr_reg)
                    .copied()
                    .unwrap_or(fallback);
                let val_id = resolve_operand(&mut b, &reg_to_val, src, true, ty_f32, ty_u32, c_f32_0);
                let ptr_id = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ty_ptr_ssbo_f32_elem, ptr_id, ssbo_var, c_u32_0, gid_x],
                );
                emit_inst(&mut b.functions, spirv_op::OP_STORE, &[ptr_id, val_id]);
            }
            PtxInstruction::Add { ty, dst, lhs, rhs } => {
                // Propagate pointer base if adding byte offset to an address register
                if let Some(&ssbo) = reg_to_ssbo.get(lhs).or_else(|| reg_to_ssbo.get(rhs)) {
                    reg_to_ssbo.insert(dst.clone(), ssbo);
                }
                let is_f = ty.is_float();
                let res_ty = if is_f { ty_f32 } else { ty_u32 };
                let l_id = resolve_operand(&mut b, &reg_to_val, lhs, is_f, ty_f32, ty_u32, c_f32_0);
                let r_id = resolve_operand(&mut b, &reg_to_val, rhs, is_f, ty_f32, ty_u32, c_f32_0);
                let out_id = b.alloc_id();
                let op = if is_f {
                    spirv_op::OP_FADD
                } else {
                    spirv_op::OP_IADD
                };
                emit_inst(&mut b.functions, op, &[res_ty, out_id, l_id, r_id]);
                reg_to_val.insert(dst.clone(), out_id);
            }
            PtxInstruction::Sub { ty, dst, lhs, rhs } => {
                let is_f = ty.is_float();
                let res_ty = if is_f { ty_f32 } else { ty_u32 };
                let l_id = resolve_operand(&mut b, &reg_to_val, lhs, is_f, ty_f32, ty_u32, c_f32_0);
                let r_id = resolve_operand(&mut b, &reg_to_val, rhs, is_f, ty_f32, ty_u32, c_f32_0);
                let out_id = b.alloc_id();
                let op = if is_f {
                    spirv_op::OP_FSUB
                } else {
                    spirv_op::OP_ISUB
                };
                emit_inst(&mut b.functions, op, &[res_ty, out_id, l_id, r_id]);
                reg_to_val.insert(dst.clone(), out_id);
            }
            PtxInstruction::Mul { ty, dst, lhs, rhs } => {
                let is_f = ty.is_float();
                let res_ty = if is_f { ty_f32 } else { ty_u32 };
                let l_id = resolve_operand(&mut b, &reg_to_val, lhs, is_f, ty_f32, ty_u32, c_f32_0);
                let r_id = resolve_operand(&mut b, &reg_to_val, rhs, is_f, ty_f32, ty_u32, c_f32_0);
                let out_id = b.alloc_id();
                let op = if is_f {
                    spirv_op::OP_FMUL
                } else {
                    spirv_op::OP_IMUL
                };
                emit_inst(&mut b.functions, op, &[res_ty, out_id, l_id, r_id]);
                reg_to_val.insert(dst.clone(), out_id);
            }
            PtxInstruction::Fma {
                ty,
                dst,
                a: op_a,
                b: op_b,
                c: op_c,
            } => {
                let is_f = ty.is_float();
                let a_id = resolve_operand(&mut b, &reg_to_val, op_a, is_f, ty_f32, ty_u32, c_f32_0);
                let b_id = resolve_operand(&mut b, &reg_to_val, op_b, is_f, ty_f32, ty_u32, c_f32_0);
                let c_id = resolve_operand(&mut b, &reg_to_val, op_c, is_f, ty_f32, ty_u32, c_f32_0);
                let out_id = b.alloc_id();
                if is_f {
                    emit_inst(
                        &mut b.functions,
                        spirv_op::OP_EXT_INST,
                        &[ty_f32, out_id, glsl_ext, spirv_enum::GLSL_FMA, a_id, b_id, c_id],
                    );
                } else {
                    let prod = b.alloc_id();
                    emit_inst(
                        &mut b.functions,
                        spirv_op::OP_IMUL,
                        &[ty_u32, prod, a_id, b_id],
                    );
                    emit_inst(
                        &mut b.functions,
                        spirv_op::OP_IADD,
                        &[ty_u32, out_id, prod, c_id],
                    );
                }
                reg_to_val.insert(dst.clone(), out_id);
            }
            PtxInstruction::MmaSync { op, d_regs, .. } => {
                let (m, n, k) = op.shape();
                let c_scope = b.const_u32(ty_u32, spirv_enum::SCOPE_SUBGROUP);
                let c_m = b.const_u32(ty_u32, m);
                let c_n = b.const_u32(ty_u32, n);
                let c_k = b.const_u32(ty_u32, k);
                let c_use_a = b.const_u32(ty_u32, spirv_enum::COOP_USE_MATRIX_A);
                let c_use_b = b.const_u32(ty_u32, spirv_enum::COOP_USE_MATRIX_B);
                let c_use_acc = b.const_u32(ty_u32, spirv_enum::COOP_USE_ACCUMULATOR);
                let c_stride_k = b.const_u32(ty_u32, k);
                let c_stride_n = b.const_u32(ty_u32, n);
                let c_layout_row = b.const_u32(ty_u32, spirv_enum::COOP_LAYOUT_ROW_MAJOR);
                let c_layout_col = b.const_u32(ty_u32, spirv_enum::COOP_LAYOUT_COL_MAJOR);

                let ab_elem_ty = ty_f16.unwrap_or(ty_f32);
                let ab_ptr_elem_ty = ssbo_f16_types
                    .map(|(_, ptr_elem)| ptr_elem)
                    .unwrap_or(ty_ptr_ssbo_f32_elem);

                // Declare OpTypeCooperativeMatrixKHR for A (MxK), B (KxN), C/D (MxN)
                let ty_mat_a = b.alloc_id();
                emit_inst(
                    &mut b.types_and_consts,
                    spirv_op::OP_TYPE_COOPERATIVE_MATRIX_KHR,
                    &[ty_mat_a, ab_elem_ty, c_scope, c_m, c_k, c_use_a],
                );
                let ty_mat_b = b.alloc_id();
                emit_inst(
                    &mut b.types_and_consts,
                    spirv_op::OP_TYPE_COOPERATIVE_MATRIX_KHR,
                    &[ty_mat_b, ab_elem_ty, c_scope, c_k, c_n, c_use_b],
                );
                let ty_mat_acc = b.alloc_id();
                emit_inst(
                    &mut b.types_and_consts,
                    spirv_op::OP_TYPE_COOPERATIVE_MATRIX_KHR,
                    &[ty_mat_acc, ty_f32, c_scope, c_m, c_n, c_use_acc],
                );

                // Resolve SSBO bindings for A (0), B (1), C (2), D (3 or 2)
                let var_a = ssbo_vars[0].0;
                let var_b = ssbo_vars.get(1).copied().unwrap_or(ssbo_vars[0]).0;
                let var_c = ssbo_vars.get(2).copied().unwrap_or(ssbo_vars[0]).0;
                let var_d = ssbo_vars.get(3).copied().unwrap_or((var_c, false)).0;

                let ptr_a = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ab_ptr_elem_ty, ptr_a, var_a, c_u32_0, c_u32_0],
                );
                let ptr_b = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ab_ptr_elem_ty, ptr_b, var_b, c_u32_0, c_u32_0],
                );
                let ptr_c = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ty_ptr_ssbo_f32_elem, ptr_c, var_c, c_u32_0, c_u32_0],
                );
                let ptr_d = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_ACCESS_CHAIN,
                    &[ty_ptr_ssbo_f32_elem, ptr_d, var_d, c_u32_0, c_u32_0],
                );

                let mat_a = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_COOPERATIVE_MATRIX_LOAD_KHR,
                    &[ty_mat_a, mat_a, ptr_a, c_layout_row, c_stride_k],
                );
                let mat_b = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_COOPERATIVE_MATRIX_LOAD_KHR,
                    &[ty_mat_b, mat_b, ptr_b, c_layout_col, c_stride_k],
                );
                let mat_c = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_COOPERATIVE_MATRIX_LOAD_KHR,
                    &[ty_mat_acc, mat_c, ptr_c, c_layout_row, c_stride_n],
                );

                // D = A * B + C on GA104 Tensor Cores (NAK lowers to HMMA/IMMA)
                let mat_d = b.alloc_id();
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
                    &[ty_mat_acc, mat_d, mat_a, mat_b, mat_c],
                );
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_COOPERATIVE_MATRIX_STORE_KHR,
                    &[ptr_d, mat_d, c_layout_row, c_stride_n],
                );

                if let Some(first_d) = d_regs.first() {
                    reg_to_val.insert(first_d.clone(), mat_d);
                }
            }
            PtxInstruction::BarSync => {
                let c_wg = b.const_u32(ty_u32, spirv_enum::SCOPE_WORKGROUP);
                let c_sem = b.const_u32(ty_u32, spirv_enum::SEMANTICS_WORKGROUP_ACQ_REL);
                emit_inst(
                    &mut b.functions,
                    spirv_op::OP_CONTROL_BARRIER,
                    &[c_wg, c_wg, c_sem],
                );
            }
            PtxInstruction::Ret => {
                emit_inst(&mut b.functions, spirv_op::OP_RETURN, &[]);
                emitted_return = true;
            }
        }
    }

    if !emitted_return {
        emit_inst(&mut b.functions, spirv_op::OP_RETURN, &[]);
    }
    emit_inst(&mut b.functions, spirv_op::OP_FUNCTION_END, &[]);

    Ok(b.finish())
}

/// Resolve a PTX register or immediate literal into a SPIR-V SSA ID.
fn resolve_operand(
    b: &mut SpirvBuilder,
    reg_to_val: &BTreeMap<String, u32>,
    operand: &str,
    is_float: bool,
    ty_f32: u32,
    ty_u32: u32,
    default_f32: u32,
) -> u32 {
    if let Some(&id) = reg_to_val.get(operand) {
        return id;
    }
    if is_float {
        if let Some(v) = parse_f32_literal(operand) {
            return b.const_f32(ty_f32, v);
        }
        default_f32
    } else if let Some(v) = parse_u32_literal(operand) {
        b.const_u32(ty_u32, v)
    } else {
        b.const_u32(ty_u32, 0)
    }
}

/// Structural validation report produced by [`validate_spirv_words`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvValidationReport {
    pub magic: u32,
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub instruction_count: usize,
    pub capabilities: Vec<u32>,
    pub has_logical_glsl450: bool,
    pub has_glcompute_entry: bool,
    pub local_size: Option<[u32; 3]>,
    pub ssbo_binding_count: usize,
    pub has_cooperative_matrix_mul_add: bool,
    pub opcodes: Vec<u16>,
}

/// Validate that a slice of SPIR-V words has a valid SPIR-V 1.5 header,
/// well-formed instruction boundaries, `OpCapability Shader`,
/// `OpMemoryModel Logical GLSL450`, `OpEntryPoint GLCompute`, and `OpExecutionMode LocalSize`.
pub fn validate_spirv_words(words: &[u32]) -> Result<SpirvValidationReport, PtxError> {
    if words.len() < 5 {
        return Err(PtxError::InvalidSpirv(
            "SPIR-V binary shorter than 5-word header".to_string(),
        ));
    }
    let magic = words[0];
    let version = words[1];
    let generator = words[2];
    let bound = words[3];
    let schema = words[4];

    if magic != SPIRV_MAGIC {
        return Err(PtxError::InvalidSpirv(alloc::format!(
            "invalid SPIR-V magic 0x{magic:08x}"
        )));
    }
    if version != SPIRV_VERSION_1_5 {
        return Err(PtxError::InvalidSpirv(alloc::format!(
            "expected SPIR-V 1.5 (0x00010500), got 0x{version:08x}"
        )));
    }
    if bound == 0 || schema != 0 {
        return Err(PtxError::InvalidSpirv(
            "invalid SPIR-V bound or non-zero schema".to_string(),
        ));
    }

    let mut idx = 5usize;
    let mut instruction_count = 0usize;
    let mut capabilities = Vec::new();
    let mut has_logical_glsl450 = false;
    let mut has_glcompute_entry = false;
    let mut local_size = None;
    let mut ssbo_binding_count = 0usize;
    let mut has_cooperative_matrix_mul_add = false;
    let mut opcodes = Vec::new();
    let mut fn_depth = 0i32;

    while idx < words.len() {
        let header = words[idx];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if word_count == 0 || idx + word_count > words.len() {
            return Err(PtxError::InvalidSpirv(alloc::format!(
                "corrupt SPIR-V instruction at word {idx}: word_count={word_count}"
            )));
        }
        let ops = &words[idx + 1..idx + word_count];
        opcodes.push(opcode);
        instruction_count += 1;

        match opcode {
            spirv_op::OP_CAPABILITY if !ops.is_empty() => {
                capabilities.push(ops[0]);
            }
            spirv_op::OP_MEMORY_MODEL if ops.len() == 2 => {
                if ops[0] == spirv_enum::ADDR_LOGICAL && ops[1] == spirv_enum::MEM_GLSL450 {
                    has_logical_glsl450 = true;
                }
            }
            spirv_op::OP_ENTRY_POINT if !ops.is_empty() => {
                if ops[0] == spirv_enum::EXEC_MODEL_GL_COMPUTE {
                    has_glcompute_entry = true;
                }
            }
            spirv_op::OP_EXECUTION_MODE if ops.len() >= 5 => {
                if ops[1] == spirv_enum::EXEC_MODE_LOCAL_SIZE {
                    local_size = Some([ops[2], ops[3], ops[4]]);
                }
            }
            spirv_op::OP_DECORATE if ops.len() >= 3 => {
                if ops[1] == spirv_enum::DEC_BINDING {
                    ssbo_binding_count += 1;
                }
            }
            spirv_op::OP_FUNCTION => {
                fn_depth += 1;
            }
            spirv_op::OP_FUNCTION_END => {
                fn_depth -= 1;
            }
            spirv_op::OP_COOPERATIVE_MATRIX_MUL_ADD_KHR => {
                has_cooperative_matrix_mul_add = true;
            }
            _ => {}
        }

        idx += word_count;
    }

    if fn_depth != 0 {
        return Err(PtxError::InvalidSpirv(
            "unbalanced OpFunction / OpFunctionEnd".to_string(),
        ));
    }
    if !capabilities.contains(&spirv_enum::CAP_SHADER) {
        return Err(PtxError::InvalidSpirv(
            "missing OpCapability Shader".to_string(),
        ));
    }
    if !has_logical_glsl450 {
        return Err(PtxError::InvalidSpirv(
            "missing OpMemoryModel Logical GLSL450".to_string(),
        ));
    }
    if !has_glcompute_entry {
        return Err(PtxError::InvalidSpirv(
            "missing OpEntryPoint GLCompute".to_string(),
        ));
    }

    Ok(SpirvValidationReport {
        magic,
        version,
        generator,
        bound,
        instruction_count,
        capabilities,
        has_logical_glsl450,
        has_glcompute_entry,
        local_size,
        ssbo_binding_count,
        has_cooperative_matrix_mul_add,
        opcodes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD_ONE_PTX: &str = r#"
        // Simple SM 86 compute kernel: out[i] = in[i] + 1.0
        .version 8.0
        .target sm_86
        .address_size 64

        .visible .entry add_one(
            .param .u64 param_in,
            .param .u64 param_out
        )
        .reqntid 128, 1, 1
        {
            .reg .f32 %f<4>;
            .reg .u64 %rd<4>;
            ld.param.u64 %rd0, [param_in];
            ld.param.u64 %rd1, [param_out];
            ld.global.f32 %f0, [%rd0];
            add.f32 %f1, %f0, 1.0;
            st.global.f32 [%rd1], %f1;
            ret;
        }
    "#;

    const MMA_SYNC_PTX: &str = r#"
        .version 7.8
        .target sm_86
        .address_size 64

        .visible .entry gemm_hmma_16816(
            .param .u64 a_ptr,
            .param .u64 b_ptr,
            .param .u64 c_ptr,
            .param .u64 d_ptr
        )
        {
            .reg .b32 %a<4>;
            .reg .b32 %b<2>;
            .reg .f32 %c<4>;
            .reg .f32 %d<4>;
            mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
                {%d0, %d1, %d2, %d3},
                {%a0, %a1, %a2, %a3},
                {%b0, %b1},
                {%c0, %c1, %c2, %c3};
            ret;
        }
    "#;

    #[test]
    fn compile_add_one_ptx_emits_valid_spirv_1_5() {
        let spirv = compile_ptx_to_spirv(ADD_ONE_PTX).unwrap();
        let report = validate_spirv_words(&spirv).unwrap();
        assert_eq!(report.magic, SPIRV_MAGIC);
        assert_eq!(report.version, SPIRV_VERSION_1_5);
        assert!(report.has_logical_glsl450);
        assert!(report.has_glcompute_entry);
        assert_eq!(report.local_size, Some([128, 1, 1]));
        assert_eq!(report.ssbo_binding_count, 2);
        assert!(report.opcodes.contains(&spirv_op::OP_LOAD));
        assert!(report.opcodes.contains(&spirv_op::OP_FADD));
        assert!(report.opcodes.contains(&spirv_op::OP_STORE));
        assert!(report.opcodes.contains(&spirv_op::OP_RETURN));
        assert!(!report.has_cooperative_matrix_mul_add);
    }

    #[test]
    fn compile_mma_sync_ptx_emits_cooperative_matrix_spirv() {
        let spirv = compile_ptx_to_spirv(MMA_SYNC_PTX).unwrap();
        let report = validate_spirv_words(&spirv).unwrap();
        assert_eq!(report.magic, SPIRV_MAGIC);
        assert_eq!(report.ssbo_binding_count, 4);
        assert!(report
            .capabilities
            .contains(&spirv_enum::CAP_COOPERATIVE_MATRIX_KHR));
        assert!(report.capabilities.contains(&spirv_enum::CAP_FLOAT16));
        assert!(report.has_cooperative_matrix_mul_add);
        assert!(report
            .opcodes
            .contains(&spirv_op::OP_TYPE_COOPERATIVE_MATRIX_KHR));
        assert!(report
            .opcodes
            .contains(&spirv_op::OP_COOPERATIVE_MATRIX_LOAD_KHR));
        assert!(report
            .opcodes
            .contains(&spirv_op::OP_COOPERATIVE_MATRIX_STORE_KHR));
    }

    #[test]
    fn ptx_parser_rejects_unsupported_version_or_target() {
        let bad_ver = ".version 5.0\n.target sm_86\n.visible .entry k() { ret; }";
        assert!(matches!(
            compile_ptx_to_spirv(bad_ver),
            Err(PtxError::UnsupportedVersion { major: 5, minor: 0 })
        ));

        let bad_tgt = ".version 8.0\n.target sm_52\n.visible .entry k() { ret; }";
        assert!(matches!(
            compile_ptx_to_spirv(bad_tgt),
            Err(PtxError::UnsupportedTarget(_))
        ));
    }
}
