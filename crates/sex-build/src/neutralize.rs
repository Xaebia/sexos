// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic post-link byte-triple analyzer and neutralizer for forbidden
//! PKU / XSAVE sequences (`WRPKRU`, `XRSTOR`, `XRSTORS`).
//!
//! Complements the SWAR scanner in [`crate::scan`] (and matches
//! `sex_pdx::program_code::refused` 1:1 by reusing [`classify_after_0f`] and
//! [`scan_slice_swar`] directly — zero duplicated opcode patterns).
//!
//! Security model (strictly **fail-closed**):
//! - Any hit decoded at a real x86_64 instruction boundary, or whose context
//!   cannot be proven accidental, returns
//!   [`NeutralizeError::GenuineForbiddenInstruction`] and is **never** mutated.
//! - Hits inside verified inert alignment padding ([`PaddingRange`]s) are
//!   rewritten in-place with canonical NOPs (`0x90` / `0x66 0x90`).
//! - Hits strictly inside a `rel32` or RIP-relative `disp32` operand payload
//!   produce a deterministic [`LinkerShiftPlan`] (`SECTION_ALIGN_SHIFT` in
//!   `1..=max_shift`, seed `0`, single pass — zero random `SEX_LAYOUT_SEED`
//!   relink retries).
//! - Every rewrite runs a mandatory post-condition re-scan via [`scan_elf_or_raw`]
//!   (or [`scan_raw_bytes`]) and fails closed if any forbidden triple remains.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::scan::{
    classify_after_0f, list_exec_regions, scan_elf_or_raw, scan_raw_bytes, scan_slice_swar,
    ExecRegion, ForbiddenInstruction, ScanError, ScanFinding,
};

/// 4 KiB architectural page size used for cross-page triple detection.
pub const PAGE_SIZE: u64 = 4096;

/// Default upper bound on deterministic linker section-alignment shift (bytes).
pub const DEFAULT_MAX_SHIFT: usize = 16;

/// Kind of inert alignment/slack padding safe for canonical NOP rewriting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingKind {
    /// Single-byte NOP sled (`0x90`).
    NopSled,
    /// Multi-byte NOP fill (`0x66 0x90` / `0x0F 0x1F ...`).
    MultiByteNop,
    /// `INT3` alignment trap fill (`0xCC`).
    Int3Sled,
    /// Zero-byte alignment gap (`0x00`).
    ZeroPad,
}

/// Explicitly verified non-executable padding range inside an executable region
/// (expressed in file offsets `[file_start, file_end)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PaddingRange {
    pub file_start: u64,
    pub file_end: u64,
    pub kind: PaddingKind,
}

impl PaddingRange {
    pub const fn new(file_start: u64, file_end: u64, kind: PaddingKind) -> Self {
        Self {
            file_start,
            file_end,
            kind,
        }
    }

    pub const fn contains_triple(&self, file_offset: u64) -> bool {
        file_offset >= self.file_start && file_offset.saturating_add(3) <= self.file_end
    }
}

/// Kind of x86_64 instruction operand payload containing an accidental hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandKind {
    /// PC-relative 32-bit branch/call offset (`E8`, `E9`, `0F 80..=8F`).
    Rel32,
    /// RIP-relative 32-bit displacement (`[rip + disp32]`).
    RipRelDisp32,
    /// Non-RIP 32-bit memory displacement.
    Disp32,
    /// 8-bit memory displacement.
    Disp8,
    /// 32-bit immediate value.
    Imm32,
    /// 64-bit immediate value.
    Imm64,
    /// 16-bit immediate value.
    Imm16,
    /// 8-bit immediate value.
    Imm8,
    /// 8-bit relative branch offset.
    Rel8,
}

impl OperandKind {
    /// Returns `true` if a deterministic section-alignment shift alters the
    /// encoded 4-byte little-endian value.
    pub const fn is_shiftable_rel32(self) -> bool {
        matches!(self, Self::Rel32 | Self::RipRelDisp32)
    }
}

/// Security classification of a forbidden byte-triple hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitClassification {
    /// Located inside verified inert alignment padding; safe to rewrite to
    /// canonical NOPs in-place.
    InertPadding {
        padding_kind: PaddingKind,
        span_start: u64,
        span_end: u64,
    },
    /// Triple starts strictly inside an operand payload of a decoded preceding
    /// instruction (never at an instruction boundary).
    OperandPayload {
        insn_start: usize,
        insn_len: usize,
        operand_offset: usize,
        operand_len: usize,
        operand_kind: OperandKind,
    },
    /// Genuine instruction at a decoded instruction boundary, or ambiguous
    /// decode context that cannot be proven accidental (fail-closed reject).
    GenuineOrAmbiguous { reason: &'static str },
}

/// Detailed report for a single forbidden byte-triple hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripleHit {
    pub segment_idx: usize,
    pub region: String,
    pub file_offset: u64,
    pub vaddr: u64,
    pub triple_kind: ForbiddenInstruction,
    pub bytes: [u8; 3],
    /// Offset within the 4 KiB page (`vaddr % 4096`).
    pub page_offset: u16,
    /// `true` when the 3-byte triple straddles a 4 KiB page boundary
    /// (e.g., `4094..4097` or `4095..4098`).
    pub crosses_page_boundary: bool,
    pub classification: HitClassification,
}

/// Direction of a deterministic linker displacement shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftDirection {
    /// Target moves forward relative to caller (`d' = d.wrapping_add(delta)`).
    Add,
    /// Caller moves forward relative to target (`d' = d.wrapping_sub(delta)`).
    Sub,
}

impl ShiftDirection {
    pub const fn apply(self, value: i32, delta: usize) -> i32 {
        let d = delta as i32;
        match self {
            Self::Add => value.wrapping_add(d),
            Self::Sub => value.wrapping_sub(d),
        }
    }
}

/// Predicted effect of applying a shift delta to one `rel32`/`disp32` operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShiftPrediction {
    pub file_offset: u64,
    pub operand_file_offset: u64,
    pub vaddr: u64,
    pub operand_kind: OperandKind,
    pub old_value: i32,
    pub new_value: i32,
    pub old_bytes: [u8; 4],
    pub new_bytes: [u8; 4],
    pub verified_clean: bool,
}

/// Deterministic linker shift plan eliminating shiftable `rel32`/`disp32`
/// accidental triples in a single relink pass (seed `0`, zero random retries).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkerShiftPlan {
    /// Exact pad bytes to insert (`1..=max_shift`, preferring `1..=4`).
    pub section_align_shift: usize,
    /// Shift direction applied to the relative displacement(s).
    pub direction: ShiftDirection,
    /// Always `1` for a solved deterministic plan.
    pub attempts_needed: usize,
    /// Always `0` — completely deterministic, no `SEX_LAYOUT_SEED` search.
    pub seed: u64,
    /// Earliest hit virtual address affected by the shift.
    pub insert_before_vaddr: u64,
    /// `wild`/`lld`-compatible linker script fragment expressing the shift.
    pub linker_script_fragment: String,
    /// Per-hit arithmetic proof that the new encoded bytes contain 0 triples.
    pub predictions: Vec<ShiftPrediction>,
}

/// Configuration for [`neutralize_plan`] and [`neutralize_elf_text`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeutralizeConfig {
    /// Verified non-executable padding spans in file offsets.
    pub padding_ranges: Vec<PaddingRange>,
    /// Optional trusted instruction start offsets (region-relative) in addition
    /// to offset `0`.
    pub code_anchors: Vec<(usize, usize)>,
    /// When `true`, triples flanked on both sides by at least 2 identical inert
    /// pad bytes (`0x00` or `0xCC`) are classified as `InertPadding`. Defaults
    /// to `false` (strict fail-closed).
    pub allow_heuristic_pad_rewrite: bool,
    /// Maximum deterministic shift bytes explored when emitting a
    /// [`LinkerShiftPlan`].
    pub max_shift: usize,
}

impl Default for NeutralizeConfig {
    fn default() -> Self {
        Self::strict()
    }
}

impl NeutralizeConfig {
    /// Strict fail-closed configuration: no heuristic padding detection.
    pub const fn strict() -> Self {
        Self {
            padding_ranges: Vec::new(),
            code_anchors: Vec::new(),
            allow_heuristic_pad_rewrite: false,
            max_shift: DEFAULT_MAX_SHIFT,
        }
    }

    /// Strict configuration seeded with explicit linker-verified padding spans.
    pub fn with_padding_ranges(padding_ranges: Vec<PaddingRange>) -> Self {
        Self {
            padding_ranges,
            ..Self::strict()
        }
    }
}

/// Complete deterministic analysis and neutralization plan for a binary buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeutralizePlan {
    pub bytes_scanned: u64,
    pub regions_scanned: usize,
    pub hits: Vec<TripleHit>,
    pub padding_rewrites: Vec<usize>,
    pub shift_plan: Option<LinkerShiftPlan>,
}

impl NeutralizePlan {
    /// Returns `true` when zero forbidden byte triples exist in executable code.
    pub fn is_clean(&self) -> bool {
        self.hits.is_empty()
    }
}

/// Verified output returned by [`neutralize_elf_text`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeutralizeOutput {
    pub bytes: Vec<u8>,
    pub plan: NeutralizePlan,
    pub rewrites_applied: usize,
}

/// Errors produced by [`neutralize_plan`] and [`neutralize_elf_text`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NeutralizeError {
    /// Input starts with `\x7fELF` magic but is shorter than a 64-byte ELF64 header.
    TruncatedElfHeader,
    /// Container parsing failure from [`crate::scan`].
    Scan(ScanError),
    /// Fail-closed rejection: genuine forbidden instruction or ambiguous decode.
    GenuineForbiddenInstruction(TripleHit),
    /// Accidental operand hit cannot be neutralized via in-place NOP rewrite or
    /// deterministic `rel32`/`disp32` shift.
    Unneutralizable {
        hit: TripleHit,
        reason: &'static str,
    },
    /// Deterministic linker shift plan is required before the binary can pass
    /// post-link scanning (returned by [`neutralize_elf_text`] instead of a
    /// dirty buffer).
    RequiresLinkerShift(LinkerShiftPlan),
    /// No shift delta in `1..=max_shift` cleared all shiftable triples.
    ShiftPlanExhausted { attempts: usize },
    /// Mandatory post-neutralization re-scan still reported forbidden hits.
    PostConditionFailed { remaining: Vec<ScanFinding> },
}

impl From<ScanError> for NeutralizeError {
    fn from(err: ScanError) -> Self {
        Self::Scan(err)
    }
}

impl fmt::Display for NeutralizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedElfHeader => write!(f, "truncated ELF64 header (< 64 bytes)"),
            Self::Scan(e) => write!(f, "scan error: {e}"),
            Self::GenuineForbiddenInstruction(hit) => write!(
                f,
                "refused genuine/ambiguous {} at {} file+{:#x} va={:#x}",
                hit.triple_kind, hit.region, hit.file_offset, hit.vaddr
            ),
            Self::Unneutralizable { hit, reason } => write!(
                f,
                "cannot neutralize {} at file+{:#x} va={:#x}: {reason}",
                hit.triple_kind, hit.file_offset, hit.vaddr
            ),
            Self::RequiresLinkerShift(plan) => write!(
                f,
                "deterministic linker shift required: SECTION_ALIGN_SHIFT={} (attempts={}, seed={})",
                plan.section_align_shift, plan.attempts_needed, plan.seed
            ),
            Self::ShiftPlanExhausted { attempts } => {
                write!(f, "no deterministic shift found within {attempts} bytes")
            }
            Self::PostConditionFailed { remaining } => write!(
                f,
                "post-condition scan failed with {} remaining hit(s)",
                remaining.len()
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Tight, conservative, zero-dependency x86_64 instruction-length decoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadSpan {
    start: usize,
    end: usize,
    kind: OperandKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodedInsn {
    len: usize,
    payloads: [Option<PayloadSpan>; 2],
}

impl DecodedInsn {
    const fn simple(len: usize) -> Self {
        Self {
            len,
            payloads: [None, None],
        }
    }

    const fn with_one(len: usize, start: usize, end: usize, kind: OperandKind) -> Self {
        Self {
            len,
            payloads: [Some(PayloadSpan { start, end, kind }), None],
        }
    }

    fn push_payload(&mut self, span: PayloadSpan) {
        if self.payloads[0].is_none() {
            self.payloads[0] = Some(span);
        } else if self.payloads[1].is_none() {
            self.payloads[1] = Some(span);
        }
    }
}

/// Decodes ModRM (+ optional SIB + displacement) starting at `idx`.
/// Returns `(bytes_consumed, optional_disp_payload)`.
fn decode_modrm(code: &[u8], idx: usize) -> Option<(usize, Option<PayloadSpan>)> {
    let modrm = *code.get(idx)?;
    let mod_bits = modrm >> 6;
    let rm = modrm & 7;
    if mod_bits == 3 {
        return Some((1, None));
    }

    let mut pos = idx + 1;
    let mut disp_len = 0usize;
    let mut disp_kind = OperandKind::Disp32;

    if rm == 4 {
        let sib = *code.get(pos)?;
        pos += 1;
        let base = sib & 7;
        match mod_bits {
            0 if base == 5 => {
                disp_len = 4;
                disp_kind = OperandKind::Disp32;
            }
            1 => {
                disp_len = 1;
                disp_kind = OperandKind::Disp8;
            }
            2 => {
                disp_len = 4;
                disp_kind = OperandKind::Disp32;
            }
            _ => {}
        }
    } else {
        match mod_bits {
            0 if rm == 5 => {
                disp_len = 4;
                disp_kind = OperandKind::RipRelDisp32;
            }
            1 => {
                disp_len = 1;
                disp_kind = OperandKind::Disp8;
            }
            2 => {
                disp_len = 4;
                disp_kind = OperandKind::Disp32;
            }
            _ => {}
        }
    }

    let end = pos.checked_add(disp_len)?;
    if end > code.len() {
        return None;
    }
    let span = if disp_len > 0 {
        Some(PayloadSpan {
            start: pos,
            end,
            kind: disp_kind,
        })
    } else {
        None
    };
    Some((end - idx, span))
}

fn imm_operand_size(has_66: bool, rex_w: bool) -> (usize, OperandKind) {
    if rex_w {
        (4, OperandKind::Imm32)
    } else if has_66 {
        (2, OperandKind::Imm16)
    } else {
        (4, OperandKind::Imm32)
    }
}

fn finish_modrm_imm(
    code: &[u8],
    modrm_idx: usize,
    imm_len: usize,
    imm_kind: OperandKind,
) -> Option<DecodedInsn> {
    let (m_len, disp) = decode_modrm(code, modrm_idx)?;
    let imm_start = modrm_idx.checked_add(m_len)?;
    let imm_end = imm_start.checked_add(imm_len)?;
    if imm_end > code.len() {
        return None;
    }
    let mut insn = DecodedInsn::simple(imm_end);
    if let Some(d) = disp {
        insn.push_payload(d);
    }
    if imm_len > 0 {
        insn.push_payload(PayloadSpan {
            start: imm_start,
            end: imm_end,
            kind: imm_kind,
        });
    }
    Some(insn)
}

/// Conservatively decodes one x86_64 instruction at the start of `code`.
///
/// Returns `None` on any unsupported, truncated, or ambiguous encoding so the
/// caller always fails closed.
fn decode_x86_64_insn(code: &[u8]) -> Option<DecodedInsn> {
    if code.is_empty() {
        return None;
    }

    let mut idx = 0usize;
    let mut has_66 = false;
    let mut rex_w = false;

    while idx < code.len() && idx < 14 {
        let b = code[idx];
        match b {
            0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {
                idx += 1;
            }
            0x66 => {
                has_66 = true;
                idx += 1;
            }
            0x67 => {
                // Address-size override alters SIB/RIP-rel rules: stay fail-closed.
                return None;
            }
            0x40..=0x4F => {
                rex_w = (b & 0x08) != 0;
                idx += 1;
                break;
            }
            _ => break,
        }
    }

    let op = *code.get(idx)?;
    idx += 1;

    if op == 0x0F {
        let op2 = *code.get(idx)?;
        idx += 1;
        return match op2 {
            // Two-byte single-purpose instructions with no ModRM/imm.
            0x05 | 0x0B | 0x31 => Some(DecodedInsn::simple(idx)),
            // System / XSAVE escape instructions: leave exact 3-byte decode
            // fail-closed so WRPKRU/XRSTOR/XRSTORS at an instruction boundary
            // are always recognized and rejected.
            0x01 => {
                let b2 = *code.get(idx)?;
                if classify_after_0f(op2, b2).is_some() {
                    Some(DecodedInsn::simple(idx + 1))
                } else {
                    None
                }
            }
            0xAE | 0xC7 => {
                let b2 = *code.get(idx)?;
                let (m_len, disp) = decode_modrm(code, idx)?;
                if classify_after_0f(op2, b2).is_some() {
                    let mut insn = DecodedInsn::simple(idx + m_len);
                    if let Some(d) = disp {
                        insn.push_payload(d);
                    }
                    Some(insn)
                } else if (b2 >> 6) == 3 {
                    // Register forms (e.g., LFENCE/MFENCE/SFENCE) are benign.
                    Some(DecodedInsn::simple(idx + 1))
                } else {
                    let mut insn = DecodedInsn::simple(idx + m_len);
                    if let Some(d) = disp {
                        insn.push_payload(d);
                    }
                    Some(insn)
                }
            }
            // Multi-byte NOP `0F 1F /0`, SSE, CMOVcc, SETcc, IMUL, MOVZX/MOVSX, BSF/BSR, BTx.
            0x1F
            | 0x28..=0x2F
            | 0x40..=0x4F
            | 0x50..=0x5F
            | 0x90..=0x9F
            | 0xA3
            | 0xAB
            | 0xAF
            | 0xB3
            | 0xB6
            | 0xB7
            | 0xBB
            | 0xBC
            | 0xBD
            | 0xBE
            | 0xBF => finish_modrm_imm(code, idx, 0, OperandKind::Imm8),
            // BTx r/m, imm8
            0xBA => finish_modrm_imm(code, idx, 1, OperandKind::Imm8),
            // Near conditional branch `Jcc rel32`
            0x80..=0x8F => {
                let end = idx.checked_add(4)?;
                if end > code.len() {
                    return None;
                }
                Some(DecodedInsn::with_one(end, idx, end, OperandKind::Rel32))
            }
            _ => None,
        };
    }

    match op {
        // 1-byte instructions without operands.
        0x50..=0x5F | 0x90 | 0x98 | 0x99 | 0x9C..=0x9F | 0xC3 | 0xC9 | 0xCB | 0xCC | 0xF4 | 0xFC
        | 0xFD => Some(DecodedInsn::simple(idx)),
        // RET imm16
        0xC2 | 0xCA => {
            let end = idx.checked_add(2)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Imm16))
        }
        // ALU r/m, r / r, r/m
        0x00..=0x03
        | 0x08..=0x0B
        | 0x10..=0x13
        | 0x18..=0x1B
        | 0x20..=0x23
        | 0x28..=0x2B
        | 0x30..=0x33
        | 0x38..=0x3B
        | 0x84..=0x8B
        | 0x8D
        | 0xD0..=0xD3
        | 0xFE
        | 0xFF => finish_modrm_imm(code, idx, 0, OperandKind::Imm8),
        // ALU AL, imm8 / TEST AL, imm8
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 => {
            let end = idx.checked_add(1)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Imm8))
        }
        // ALU EAX/RAX, imm32/imm16 / TEST EAX/RAX, imm32/imm16
        0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 => {
            let (sz, kind) = imm_operand_size(has_66, rex_w);
            let end = idx.checked_add(sz)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, kind))
        }
        // PUSH imm32/imm16, PUSH imm8
        0x68 => {
            let (sz, kind) = imm_operand_size(has_66, rex_w);
            let end = idx.checked_add(sz)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, kind))
        }
        0x6A => {
            let end = idx.checked_add(1)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Imm8))
        }
        // IMUL r, r/m, imm32/imm16 / imm8
        0x69 => {
            let (sz, kind) = imm_operand_size(has_66, rex_w);
            finish_modrm_imm(code, idx, sz, kind)
        }
        0x6B => finish_modrm_imm(code, idx, 1, OperandKind::Imm8),
        // Short Jcc / JMP rel8
        0x70..=0x7F | 0xEB => {
            let end = idx.checked_add(1)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Rel8))
        }
        // Group 1 (ALU r/m, imm) & Shift r/m, imm8
        0x80 | 0x82 | 0x83 | 0xC0 | 0xC1 => finish_modrm_imm(code, idx, 1, OperandKind::Imm8),
        0x81 => {
            let (sz, kind) = imm_operand_size(has_66, rex_w);
            finish_modrm_imm(code, idx, sz, kind)
        }
        // MOV r8, imm8
        0xB0..=0xB7 => {
            let end = idx.checked_add(1)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Imm8))
        }
        // MOV r, imm16/32/64
        0xB8..=0xBF => {
            let (sz, kind) = if rex_w {
                (8, OperandKind::Imm64)
            } else if has_66 {
                (2, OperandKind::Imm16)
            } else {
                (4, OperandKind::Imm32)
            };
            let end = idx.checked_add(sz)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, kind))
        }
        // MOV r/m8, imm8 (/0) & MOV r/m, imm32/imm16 (/0)
        0xC6 => {
            let modrm = *code.get(idx)?;
            if ((modrm >> 3) & 7) != 0 {
                return None;
            }
            finish_modrm_imm(code, idx, 1, OperandKind::Imm8)
        }
        0xC7 => {
            let modrm = *code.get(idx)?;
            if ((modrm >> 3) & 7) != 0 {
                return None;
            }
            let (sz, kind) = imm_operand_size(has_66, rex_w);
            finish_modrm_imm(code, idx, sz, kind)
        }
        // CALL rel32 / JMP rel32
        0xE8 | 0xE9 => {
            let end = idx.checked_add(4)?;
            if end > code.len() {
                return None;
            }
            Some(DecodedInsn::with_one(end, idx, end, OperandKind::Rel32))
        }
        // Group 3: TEST/NOT/NEG/MUL/IMUL/DIV/IDIV
        0xF6 => {
            let modrm = *code.get(idx)?;
            let reg = (modrm >> 3) & 7;
            let imm = if reg <= 1 { 1 } else { 0 };
            finish_modrm_imm(code, idx, imm, OperandKind::Imm8)
        }
        0xF7 => {
            let modrm = *code.get(idx)?;
            let reg = (modrm >> 3) & 7;
            let (sz, kind) = if reg <= 1 {
                imm_operand_size(has_66, rex_w)
            } else {
                (0, OperandKind::Imm8)
            };
            finish_modrm_imm(code, idx, sz, kind)
        }
        _ => None,
    }
}

/// Walks instructions linearly from `anchor` up to `target_pos` to classify a
/// hit conservatively.
fn classify_from_anchor(seg: &[u8], anchor: usize, target_pos: usize) -> Option<HitClassification> {
    if anchor > target_pos || anchor >= seg.len() {
        return None;
    }
    let mut cursor = anchor;
    while cursor <= target_pos {
        let insn = decode_x86_64_insn(&seg[cursor..])?;
        if insn.len == 0 {
            return None;
        }
        if cursor == target_pos {
            return Some(HitClassification::GenuineOrAmbiguous {
                reason: "hit starts at a decoded x86_64 instruction boundary",
            });
        }
        let end = cursor.checked_add(insn.len)?;
        if target_pos < end {
            let rel = target_pos - cursor;
            for payload in insn.payloads.into_iter().flatten() {
                if rel >= payload.start && rel < payload.end {
                    return Some(HitClassification::OperandPayload {
                        insn_start: cursor,
                        insn_len: insn.len,
                        operand_offset: cursor + payload.start,
                        operand_len: payload.end - payload.start,
                        operand_kind: payload.kind,
                    });
                }
            }
            return Some(HitClassification::GenuineOrAmbiguous {
                reason: "hit overlaps instruction prefix/opcode/ModRM bytes",
            });
        }
        cursor = end;
    }
    None
}

/// Checks if a triple at `rel_pos` is strictly flanked by inert `0x00` or `0xCC`
/// padding runs (never `0x90`, since fall-through NOP sleds can precede real
/// instructions).
fn detect_heuristic_inert_pad(seg: &[u8], rel_pos: usize, seg_file_off: u64) -> Option<HitClassification> {
    if rel_pos < 2 || rel_pos + 5 > seg.len() {
        return None;
    }
    let before = seg[rel_pos - 1];
    let after = seg[rel_pos + 3];
    if before != after {
        return None;
    }
    let kind = match before {
        0x00 => PaddingKind::ZeroPad,
        0xCC => PaddingKind::Int3Sled,
        _ => return None,
    };
    if seg[rel_pos - 2] != before || seg[rel_pos + 4] != after {
        return None;
    }
    let mut start = rel_pos;
    while start > 0 && seg[start - 1] == before {
        start -= 1;
    }
    let mut end = rel_pos + 3;
    while end < seg.len() && seg[end] == after {
        end += 1;
    }
    Some(HitClassification::InertPadding {
        padding_kind: kind,
        span_start: seg_file_off.saturating_add(start as u64),
        span_end: seg_file_off.saturating_add(end as u64),
    })
}

fn classify_hit(
    seg: &[u8],
    seg_idx: usize,
    seg_file_off: u64,
    rel_pos: usize,
    config: &NeutralizeConfig,
) -> HitClassification {
    let file_off = seg_file_off.saturating_add(rel_pos as u64);

    // 1. Verified explicit padding spans take highest precedence.
    for pad in &config.padding_ranges {
        if pad.contains_triple(file_off) {
            return HitClassification::InertPadding {
                padding_kind: pad.kind,
                span_start: pad.file_start,
                span_end: pad.file_end,
            };
        }
    }

    // 2. Linear forward decode from trusted code anchors (always includes offset 0).
    let mut saw_operand: Option<HitClassification> = None;
    let mut saw_boundary: Option<HitClassification> = None;
    let anchors = core::iter::once(0usize).chain(
        config
            .code_anchors
            .iter()
            .filter_map(|&(ridx, off)| (ridx == seg_idx).then_some(off)),
    );
    for anchor in anchors {
        if let Some(c) = classify_from_anchor(seg, anchor, rel_pos) {
            match c {
                // Remember boundary hits (fail-closed in strict mode).
                HitClassification::GenuineOrAmbiguous { .. } => {
                    saw_boundary = Some(c);
                    break;
                }
                HitClassification::OperandPayload { .. } => saw_operand = Some(c),
                HitClassification::InertPadding { .. } => return c,
            }
        }
    }
    if let Some(c) = saw_operand {
        return c;
    }

    // 3. Optional conservative heuristic padding check (disabled in strict mode).
    // Only matches triples strictly flanked on BOTH sides by >= 2 identical
    // `0x00` or `0xCC` inert pad bytes (never `0x90` fall-through NOP sleds).
    if config.allow_heuristic_pad_rewrite {
        if let Some(c) = detect_heuristic_inert_pad(seg, rel_pos, seg_file_off) {
            return c;
        }
    }

    if let Some(c) = saw_boundary {
        return c;
    }

    HitClassification::GenuineOrAmbiguous {
        reason: "unable to prove accidental origin (fail-closed)",
    }
}

fn build_triple_hit(
    region: &ExecRegion,
    seg: &[u8],
    rel_pos: usize,
    instruction: ForbiddenInstruction,
    config: &NeutralizeConfig,
) -> TripleHit {
    let file_offset = (region.file_offset as u64).saturating_add(rel_pos as u64);
    let vaddr = region.virtual_address.saturating_add(rel_pos as u64);
    let page_offset = (vaddr & (PAGE_SIZE - 1)) as u16;
    let crosses_page_boundary = page_offset >= (PAGE_SIZE as u16 - 2);
    let bytes = [seg[rel_pos], seg[rel_pos + 1], seg[rel_pos + 2]];
    let classification = classify_hit(seg, region.segment_idx, region.file_offset as u64, rel_pos, config);

    TripleHit {
        segment_idx: region.segment_idx,
        region: region.name.clone(),
        file_offset,
        vaddr,
        triple_kind: instruction,
        bytes,
        page_offset,
        crosses_page_boundary,
        classification,
    }
}

fn load_regions(data: &[u8]) -> Result<(bool, Vec<ExecRegion>), NeutralizeError> {
    if data.starts_with(b"\x7fELF") {
        if data.len() < 64 {
            return Err(NeutralizeError::TruncatedElfHeader);
        }
        let regions = list_exec_regions(data)?;
        Ok((true, regions))
    } else {
        Ok((
            false,
            alloc::vec![ExecRegion {
                segment_idx: 0,
                name: String::from("raw"),
                file_offset: 0,
                size: data.len(),
                virtual_address: 0,
            }],
        ))
    }
}

fn window_has_forbidden_triple(
    seg: &[u8],
    operand_offset: usize,
    new_bytes: [u8; 4],
) -> bool {
    let win_start = operand_offset.saturating_sub(2);
    let win_end = operand_offset.saturating_add(6).min(seg.len());
    let mut window = seg[win_start..win_end].to_vec();
    let local_op = operand_offset - win_start;
    if local_op + 4 > window.len() {
        return true;
    }
    window[local_op..local_op + 4].copy_from_slice(&new_bytes);
    !scan_slice_swar(&window).is_empty()
}

fn solve_shift_plan(
    data: &[u8],
    regions: &[ExecRegion],
    hits: &[TripleHit],
    shift_indices: &[usize],
    max_shift: usize,
) -> Result<LinkerShiftPlan, NeutralizeError> {
    let max_shift = max_shift.max(1);
    for delta in 1..=max_shift {
        for direction in [ShiftDirection::Add, ShiftDirection::Sub] {
            let mut predictions = Vec::with_capacity(shift_indices.len());
            let mut all_clean = true;

            for &hit_idx in shift_indices {
                let hit = &hits[hit_idx];
                let HitClassification::OperandPayload {
                    operand_offset,
                    operand_len: 4,
                    operand_kind,
                    ..
                } = hit.classification
                else {
                    return Err(NeutralizeError::Unneutralizable {
                        hit: hit.clone(),
                        reason: "operand payload is not a 4-byte relative displacement",
                    });
                };

                let Some(region) = regions.iter().find(|r| r.segment_idx == hit.segment_idx) else {
                    return Err(NeutralizeError::Unneutralizable {
                        hit: hit.clone(),
                        reason: "missing executable region metadata",
                    });
                };
                let seg = &data[region.file_offset..region.file_offset + region.size];
                if operand_offset + 4 > seg.len() {
                    return Err(NeutralizeError::Unneutralizable {
                        hit: hit.clone(),
                        reason: "relative operand extends past segment bounds",
                    });
                }

                let old_bytes = [
                    seg[operand_offset],
                    seg[operand_offset + 1],
                    seg[operand_offset + 2],
                    seg[operand_offset + 3],
                ];
                let old_value = i32::from_le_bytes(old_bytes);
                let new_value = direction.apply(old_value, delta);
                let new_bytes = new_value.to_le_bytes();

                let verified_clean = !window_has_forbidden_triple(seg, operand_offset, new_bytes);
                if !verified_clean {
                    all_clean = false;
                    break;
                }

                predictions.push(ShiftPrediction {
                    file_offset: hit.file_offset,
                    operand_file_offset: (region.file_offset + operand_offset) as u64,
                    vaddr: hit.vaddr,
                    operand_kind,
                    old_value,
                    new_value,
                    old_bytes,
                    new_bytes,
                    verified_clean,
                });
            }

            if all_clean {
                let insert_before_vaddr = hits[shift_indices[0]].vaddr;
                let sign = match direction {
                    ShiftDirection::Add => "+",
                    ShiftDirection::Sub => "-",
                };
                let linker_script_fragment = format!(
                    "/* sex-build deterministic PKU triple shift (seed=0, attempts=1, dir={sign}) */\n\
                     SEX_SECTION_ALIGN_SHIFT = {delta};\n\
                     SECTIONS {{ .rodata : ALIGN(16) {{ . = . + {delta}; *(.rodata*) }} }}\n"
                );
                return Ok(LinkerShiftPlan {
                    section_align_shift: delta,
                    direction,
                    attempts_needed: 1,
                    seed: 0,
                    insert_before_vaddr,
                    linker_script_fragment,
                    predictions,
                });
            }
        }
    }

    Err(NeutralizeError::ShiftPlanExhausted {
        attempts: max_shift,
    })
}

/// Checks for any forbidden 3-byte sequence straddling the boundary between two
/// virtually adjacent executable regions (matching `sex_pdx::program_code::Scan::primed`).
fn scan_adjacent_region_seams(
    data: &[u8],
    regions: &[ExecRegion],
    config: &NeutralizeConfig,
    hits: &mut Vec<TripleHit>,
) {
    let mut sorted: Vec<&ExecRegion> = regions.iter().filter(|r| r.size > 0).collect();
    sorted.sort_by_key(|r| r.virtual_address);

    for pair in sorted.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        if prev.virtual_address.saturating_add(prev.size as u64) != next.virtual_address {
            continue;
        }
        let prev_slice = &data[prev.file_offset..prev.file_offset + prev.size];
        let next_slice = &data[next.file_offset..next.file_offset + next.size];
        let file_contiguous = prev.file_offset.saturating_add(prev.size) == next.file_offset;

        let check_seam = |rel_pos: usize, b1: u8, b2: u8, hits: &mut Vec<TripleHit>| {
            let Some(kind) = classify_after_0f(b1, b2) else {
                return;
            };
            let file_offset = (prev.file_offset + rel_pos) as u64;
            let vaddr = prev.virtual_address.saturating_add(rel_pos as u64);
            let page_offset = (vaddr & (PAGE_SIZE - 1)) as u16;

            // Only allow in-place padding classification if both regions are
            // contiguous on disk AND the entire 3-byte span lies in one verified
            // PaddingRange. Otherwise fail closed.
            let classification = if file_contiguous {
                config
                    .padding_ranges
                    .iter()
                    .find(|p| p.contains_triple(file_offset))
                    .map(|p| HitClassification::InertPadding {
                        padding_kind: p.kind,
                        span_start: p.file_start,
                        span_end: p.file_end,
                    })
                    .unwrap_or(HitClassification::GenuineOrAmbiguous {
                        reason: "cross-region seam triple cannot be proven accidental (fail-closed)",
                    })
            } else {
                HitClassification::GenuineOrAmbiguous {
                    reason: "discontiguous cross-region seam triple (fail-closed)",
                }
            };

            hits.push(TripleHit {
                segment_idx: prev.segment_idx,
                region: prev.name.clone(),
                file_offset,
                vaddr,
                triple_kind: kind,
                bytes: [0x0F, b1, b2],
                page_offset,
                crosses_page_boundary: page_offset >= (PAGE_SIZE as u16 - 2),
                classification,
            });
        };

        // Case 1: 0x0F at prev[len - 2], b1 at prev[len - 1], b2 at next[0].
        if prev_slice.len() >= 2
            && !next_slice.is_empty()
            && prev_slice[prev_slice.len() - 2] == 0x0F
        {
            check_seam(
                prev_slice.len() - 2,
                prev_slice[prev_slice.len() - 1],
                next_slice[0],
                hits,
            );
        }
        // Case 2: 0x0F at prev[len - 1], b1 at next[0], b2 at next[1].
        if !prev_slice.is_empty()
            && next_slice.len() >= 2
            && prev_slice[prev_slice.len() - 1] == 0x0F
        {
            check_seam(prev_slice.len() - 1, next_slice[0], next_slice[1], hits);
        }
    }
}

/// Analyzes an ELF64 binary or raw executable byte slice and produces a
/// deterministic neutralization plan without mutating the input.
///
/// Fails closed with [`NeutralizeError::GenuineForbiddenInstruction`] on any
/// genuine instruction or ambiguous hit.
pub fn neutralize_plan(
    data: &[u8],
    config: &NeutralizeConfig,
) -> Result<NeutralizePlan, NeutralizeError> {
    let (_is_elf, regions) = load_regions(data)?;
    let mut hits = Vec::new();
    let mut bytes_scanned = 0u64;

    for region in &regions {
        let seg = &data[region.file_offset..region.file_offset + region.size];
        bytes_scanned = bytes_scanned.saturating_add(seg.len() as u64);
        for (rel_pos, kind) in scan_slice_swar(seg) {
            hits.push(build_triple_hit(region, seg, rel_pos, kind, config));
        }
    }

    scan_adjacent_region_seams(data, &regions, config, &mut hits);

    let mut padding_rewrites = Vec::new();
    let mut shift_indices = Vec::new();

    for (idx, hit) in hits.iter().enumerate() {
        match hit.classification {
            HitClassification::InertPadding { .. } => padding_rewrites.push(idx),
            HitClassification::OperandPayload { operand_kind, operand_len, .. } => {
                if operand_kind.is_shiftable_rel32() && operand_len == 4 {
                    shift_indices.push(idx);
                } else {
                    return Err(NeutralizeError::Unneutralizable {
                        hit: hit.clone(),
                        reason: "operand immediate/displacement is not shifted by section alignment",
                    });
                }
            }
            HitClassification::GenuineOrAmbiguous { .. } => {
                return Err(NeutralizeError::GenuineForbiddenInstruction(hit.clone()));
            }
        }
    }

    let shift_plan = if shift_indices.is_empty() {
        None
    } else {
        Some(solve_shift_plan(
            data,
            &regions,
            &hits,
            &shift_indices,
            config.max_shift,
        )?)
    };

    Ok(NeutralizePlan {
        bytes_scanned,
        regions_scanned: regions.len(),
        hits,
        padding_rewrites,
        shift_plan,
    })
}

/// Fills `slot` with canonical NOP bytes (`0x66 0x90` pairs plus `0x90` for odd
/// length), which can never form any forbidden PKU/XSAVE triple with neighbors.
pub fn write_canonical_nop(slot: &mut [u8]) {
    let mut i = 0usize;
    if slot.len() >= 2 && slot.len() % 2 == 0 {
        while i + 1 < slot.len() {
            slot[i] = 0x66;
            slot[i + 1] = 0x90;
            i += 2;
        }
    } else {
        while i < slot.len() {
            slot[i] = 0x90;
            i += 1;
        }
    }
}

/// Applies the predicted `rel32`/`disp32` shift deltas from `plan` to a mutable
/// copy of the binary and verifies via the canonical scanner that 0 forbidden
/// triples remain.
pub fn apply_rel32_shift(buf: &mut [u8], plan: &NeutralizePlan) -> Result<(), NeutralizeError> {
    let Some(shift) = &plan.shift_plan else {
        return Ok(());
    };
    for pred in &shift.predictions {
        let start = pred.operand_file_offset as usize;
        let end = start.checked_add(4).ok_or(NeutralizeError::ShiftPlanExhausted {
            attempts: shift.section_align_shift,
        })?;
        if end > buf.len() {
            return Err(NeutralizeError::Scan(ScanError::SegmentOutOfBounds));
        }
        buf[start..end].copy_from_slice(&pred.new_bytes);
    }
    verify_clean_postcondition(buf)
}

fn verify_clean_postcondition(buf: &[u8]) -> Result<(), NeutralizeError> {
    let verdict = if buf.starts_with(b"\x7fELF") {
        if buf.len() < 64 {
            return Err(NeutralizeError::TruncatedElfHeader);
        }
        scan_elf_or_raw(buf)?
    } else {
        scan_raw_bytes(buf)
    };
    if !verdict.is_clean() {
        return Err(NeutralizeError::PostConditionFailed {
            remaining: verdict.findings().to_vec(),
        });
    }
    if buf.starts_with(b"\x7fELF") {
        let regions = list_exec_regions(buf)?;
        let mut seam_hits = Vec::new();
        scan_adjacent_region_seams(buf, &regions, &NeutralizeConfig::strict(), &mut seam_hits);
        if !seam_hits.is_empty() {
            let remaining = seam_hits
                .into_iter()
                .map(|h| ScanFinding {
                    region: h.region,
                    file_offset: h.file_offset,
                    virtual_address: h.vaddr,
                    instruction: h.triple_kind,
                    bytes: h.bytes,
                })
                .collect();
            return Err(NeutralizeError::PostConditionFailed { remaining });
        }
    }
    Ok(())
}

/// Deterministically neutralizes verified inert-padding triples in an ELF64
/// binary or raw executable byte slice.
///
/// - Clean input returns a byte-identical copy with `rewrites_applied == 0`.
/// - Genuine or ambiguous hits fail closed with
///   [`NeutralizeError::GenuineForbiddenInstruction`].
/// - Shiftable `rel32`/`disp32` hits fail closed with
///   [`NeutralizeError::RequiresLinkerShift`] carrying the exact 1-pass
///   [`LinkerShiftPlan`].
/// - After rewriting, re-scans the entire output via [`scan_elf_or_raw`] /
///   [`scan_raw_bytes`] and rejects if any forbidden triple remains.
pub fn neutralize_elf_text(
    input: &[u8],
    config: &NeutralizeConfig,
) -> Result<NeutralizeOutput, NeutralizeError> {
    let plan = neutralize_plan(input, config)?;

    if let Some(shift_plan) = &plan.shift_plan {
        return Err(NeutralizeError::RequiresLinkerShift(shift_plan.clone()));
    }

    let mut out = input.to_vec();
    let mut rewrites_applied = 0usize;

    for &hit_idx in &plan.padding_rewrites {
        let hit = &plan.hits[hit_idx];
        let start = hit.file_offset as usize;
        let end = start
            .checked_add(3)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        if end > out.len() {
            return Err(NeutralizeError::Scan(ScanError::SegmentOutOfBounds));
        }
        write_canonical_nop(&mut out[start..end]);
        rewrites_applied += 1;
    }

    verify_clean_postcondition(&out)?;

    Ok(NeutralizeOutput {
        bytes: out,
        plan,
        rewrites_applied,
    })
}
