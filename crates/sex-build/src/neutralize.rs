// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic post-link byte-triple analyzer and neutralizer for forbidden
//! PKU / XSAVE sequences (`WRPKRU`, `XRSTOR`, `XRSTORS`).
//!
//! Complements the SWAR scanner in [`crate::scan`] (and matches
//! `sex_pdx::program_code::refused` 1:1 by reusing [`classify_after_0f`] and
//! [`scan_slice_swar`] directly — zero duplicated opcode patterns).
//!
//! Security model (strictly **fail-closed**):
//! - A bounded CFG walk from offset `0` and all declared `code_anchors` tracks
//!   unconditional terminators and direct branch targets (`70..=7F`, `EB`, `E8`,
//!   `E9`, `0F 80..=8F`). Any hit reachable at an instruction boundary, direct
//!   branch target, prefix/opcode/ModRM overlap, or after CFG budget exhaustion
//!   returns [`NeutralizeError::GenuineForbiddenInstruction`] and is **never**
//!   mutated.
//! - A boundary/branch/anchor finding **always dominates** any operand-payload
//!   classification and any explicit [`PaddingRange`].
//! - Only explicitly linker-verified [`PaddingRange`]s unreachable from any
//!   anchor or branch may be rewritten in-place with canonical NOPs
//!   (`0x90` / `0x66 0x90`); heuristic padding guessing is intentionally absent.
//! - Hits strictly inside a `rel32` or RIP-relative `disp32` operand payload
//!   produce a deterministic [`LinkerShiftPlan`] (`SECTION_ALIGN_SHIFT` in
//!   `1..=max_shift`, seed `0`, single pass — zero random `SEX_LAYOUT_SEED`
//!   relink retries).
//! - Every rewrite runs a mandatory post-condition re-scan via [`scan_elf_or_raw`]
//!   (or [`scan_raw_bytes`]) plus rolling cross-segment seam checking.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::scan::{
    classify_after_0f, list_exec_regions, scan_elf_or_raw, scan_raw_bytes, scan_slice_swar_each,
    ExecRegion, ForbiddenInstruction, ScanError, ScanFinding,
};

/// 4 KiB architectural page size used for cross-page triple detection.
pub const PAGE_SIZE: u64 = 4096;

/// Default upper bound on deterministic linker section-alignment shift (bytes).
pub const DEFAULT_MAX_SHIFT: usize = 16;

/// Architectural x86-64 maximum instruction length in bytes.
const MAX_X86_64_INSN_LEN: usize = 15;

/// Upper bound on instructions visited per anchor during CFG reachability check.
/// Exceeding this bound fails closed as `GenuineOrAmbiguous`.
const MAX_CFG_VISITED_INSNS: usize = 16_384;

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
        match file_offset.checked_add(3) {
            Some(end) => file_offset >= self.file_start && end <= self.file_end,
            None => false,
        }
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
    /// Located inside an explicitly verified, CFG-unreachable inert alignment
    /// padding range; safe to rewrite to canonical NOPs in-place.
    InertPadding {
        padding_kind: PaddingKind,
        span_start: u64,
        span_end: u64,
    },
    /// Triple starts strictly inside an operand payload of a CFG-reachable
    /// instruction (and never at an instruction boundary or branch target).
    OperandPayload {
        insn_start: usize,
        insn_len: usize,
        operand_offset: usize,
        operand_len: usize,
        operand_kind: OperandKind,
    },
    /// Genuine instruction at a decoded instruction boundary / branch target,
    /// or ambiguous decode context that cannot be proven accidental.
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
    /// Minimum virtual address among all affected hits.
    pub insert_before_vaddr: u64,
    /// `wild`/`lld`-compatible linker script fragment expressing the shift.
    pub linker_script_fragment: String,
    /// Per-hit arithmetic proof that the new encoded bytes contain 0 triples.
    pub predictions: Vec<ShiftPrediction>,
}

/// Configuration for [`neutralize_plan`] and [`neutralize_elf_text`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeutralizeConfig {
    /// Explicitly linker-verified non-executable padding spans in file offsets.
    /// Never overrides a `code_anchor`, decoded instruction boundary, or direct
    /// branch target.
    pub padding_ranges: Vec<PaddingRange>,
    /// Optional trusted instruction start offsets `(segment_idx, region_rel_offset)`
    /// in addition to offset `0`.
    pub code_anchors: Vec<(usize, usize)>,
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
    /// Strict fail-closed configuration with no declared padding ranges.
    pub const fn strict() -> Self {
        Self {
            padding_ranges: Vec::new(),
            code_anchors: Vec::new(),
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
// Tight, strict, zero-dependency x86_64 instruction-length & CFG decoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadSpan {
    start: usize,
    end: usize,
    kind: OperandKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchKind {
    None,
    /// Conditional direct branch (`70..=7F`, `0F 80..=8F`): explores target & fall-through.
    CondRel { rel_start: usize, rel_len: usize },
    /// Direct call (`E8`): explores target & fall-through (returns).
    CallRel { rel_start: usize, rel_len: usize },
    /// Unconditional direct jump (`EB`, `E9`): explores target only (no fall-through).
    JmpRel { rel_start: usize, rel_len: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodedInsn {
    len: usize,
    payloads: [Option<PayloadSpan>; 2],
    branch: BranchKind,
    is_terminator: bool,
}

impl DecodedInsn {
    const fn simple(len: usize, is_terminator: bool) -> Self {
        Self {
            len,
            payloads: [None, None],
            branch: BranchKind::None,
            is_terminator,
        }
    }

    const fn with_one(len: usize, start: usize, end: usize, kind: OperandKind, is_terminator: bool) -> Self {
        Self {
            len,
            payloads: [Some(PayloadSpan { start, end, kind }), None],
            branch: BranchKind::None,
            is_terminator,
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
/// Returns `(bytes_consumed, mod_bits, reg_bits, optional_disp_payload)`.
#[inline]
fn decode_modrm(code: &[u8], idx: usize) -> Option<(usize, u8, u8, Option<PayloadSpan>)> {
    let modrm = *code.get(idx)?;
    let mod_bits = modrm >> 6;
    let reg_bits = (modrm >> 3) & 7;
    let rm = modrm & 7;
    if mod_bits == 3 {
        return Some((1, mod_bits, reg_bits, None));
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
    Some((end - idx, mod_bits, reg_bits, span))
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

fn is_lockable_1byte_opcode(op: u8, mod_bits: u8, reg_bits: u8) -> bool {
    if mod_bits == 3 {
        return false;
    }
    matches!(
        op,
        0x00 | 0x01
            | 0x08
            | 0x09
            | 0x10
            | 0x11
            | 0x18
            | 0x19
            | 0x20
            | 0x21
            | 0x28
            | 0x29
            | 0x30
            | 0x31
            | 0x86
            | 0x87
    ) || (matches!(op, 0x80 | 0x81 | 0x83) && reg_bits != 7)
        || (matches!(op, 0xF6 | 0xF7) && matches!(reg_bits, 2 | 3))
        || (matches!(op, 0xFE | 0xFF) && matches!(reg_bits, 0 | 1))
}

fn is_lockable_0f_opcode(op2: u8, mod_bits: u8, reg_bits: u8) -> bool {
    if mod_bits == 3 {
        return false;
    }
    matches!(op2, 0xAB | 0xB3 | 0xBB) || (op2 == 0xBA && reg_bits >= 5)
}

fn finish_modrm_imm(
    code: &[u8],
    modrm_idx: usize,
    imm_len: usize,
    imm_kind: OperandKind,
    is_terminator: bool,
) -> Option<(DecodedInsn, u8, u8)> {
    let (m_len, mod_bits, reg_bits, disp) = decode_modrm(code, modrm_idx)?;
    let imm_start = modrm_idx.checked_add(m_len)?;
    let imm_end = imm_start.checked_add(imm_len)?;
    if imm_end > code.len() || imm_end > MAX_X86_64_INSN_LEN {
        return None;
    }
    let mut insn = DecodedInsn::simple(imm_end, is_terminator);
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
    Some((insn, mod_bits, reg_bits))
}

/// Strictly decodes one x86_64 instruction at the start of `code`.
///
/// Returns `None` on any unsupported, `#UD`, truncated, or `> 15`-byte encoding
/// so the caller always fails closed.
#[inline]
fn decode_x86_64_insn(code: &[u8]) -> Option<DecodedInsn> {
    if code.is_empty() {
        return None;
    }

    let mut idx = 0usize;
    let mut has_66 = false;
    let mut has_lock = false;
    let mut rex_w = false;

    while idx < code.len() && idx < MAX_X86_64_INSN_LEN {
        let b = code[idx];
        match b {
            0xF0 => {
                has_lock = true;
                idx += 1;
            }
            0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 => {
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

    let insn = if op == 0x0F {
        let op2 = *code.get(idx)?;
        idx += 1;
        match op2 {
            // Two-byte single-purpose instructions with no ModRM/imm.
            0x05 | 0x31 if !has_lock => DecodedInsn::simple(idx, false),
            0x0B if !has_lock => DecodedInsn::simple(idx, true), // UD2
            // System / XSAVE escape instructions: recognize forbidden encodings
            // at instruction boundaries so they are always rejected.
            0x01 if !has_lock => {
                let b2 = *code.get(idx)?;
                if classify_after_0f(op2, b2).is_some() {
                    DecodedInsn::simple(idx + 1, false)
                } else {
                    return None;
                }
            }
            0xAE if !has_lock => {
                let b2 = *code.get(idx)?;
                let (m_len, mod_bits, reg_bits, disp) = decode_modrm(code, idx)?;
                if classify_after_0f(op2, b2).is_some() {
                    let mut i = DecodedInsn::simple(idx + m_len, false);
                    if let Some(d) = disp {
                        i.push_payload(d);
                    }
                    i
                } else if mod_bits == 3 && reg_bits >= 5 {
                    // Register forms: LFENCE/MFENCE/SFENCE are benign.
                    DecodedInsn::simple(idx + 1, false)
                } else if mod_bits != 3 {
                    let mut i = DecodedInsn::simple(idx + m_len, false);
                    if let Some(d) = disp {
                        i.push_payload(d);
                    }
                    i
                } else {
                    return None;
                }
            }
            0xC7 if !has_lock => {
                let b2 = *code.get(idx)?;
                let (m_len, mod_bits, reg_bits, disp) = decode_modrm(code, idx)?;
                if classify_after_0f(op2, b2).is_some() {
                    let mut i = DecodedInsn::simple(idx + m_len, false);
                    if let Some(d) = disp {
                        i.push_payload(d);
                    }
                    i
                } else if mod_bits == 3 && reg_bits >= 6 {
                    // RDRAND / RDSEED register forms.
                    DecodedInsn::simple(idx + 1, false)
                } else if mod_bits != 3 {
                    let mut i = DecodedInsn::simple(idx + m_len, false);
                    if let Some(d) = disp {
                        i.push_payload(d);
                    }
                    i
                } else {
                    return None;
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
            | 0xBF => {
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, 0, OperandKind::Imm8, false)?;
                if has_lock && !is_lockable_0f_opcode(op2, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // BTx r/m, imm8
            0xBA => {
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, 1, OperandKind::Imm8, false)?;
                if has_lock && !is_lockable_0f_opcode(op2, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // Near conditional branch `Jcc rel32` (reject 0x66/LOCK prefixes!)
            0x80..=0x8F if !has_66 && !has_lock => {
                let end = idx.checked_add(4)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                let mut i = DecodedInsn::with_one(end, idx, end, OperandKind::Rel32, false);
                i.branch = BranchKind::CondRel {
                    rel_start: idx,
                    rel_len: 4,
                };
                i
            }
            _ => return None,
        }
    } else {
        match op {
            // 1-byte non-terminating instructions without operands.
            0x50..=0x5F | 0x90 | 0x98 | 0x99 | 0x9C..=0x9F | 0xC9 | 0xFC | 0xFD if !has_lock => {
                DecodedInsn::simple(idx, false)
            }
            // 1-byte unconditional terminators: RET, RETF, INT3, HLT.
            0xC3 | 0xCB | 0xCC | 0xF4 if !has_lock => DecodedInsn::simple(idx, true),
            // RET / RETF imm16 (terminators).
            0xC2 | 0xCA if !has_lock => {
                let end = idx.checked_add(2)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, OperandKind::Imm16, true)
            }
            // ALU r/m, r / r, r/m, TEST, XCHG, MOV r/m, shifts.
            0x00..=0x03
            | 0x08..=0x0B
            | 0x10..=0x13
            | 0x18..=0x1B
            | 0x20..=0x23
            | 0x28..=0x2B
            | 0x30..=0x33
            | 0x38..=0x3B
            | 0x84..=0x8B
            | 0xD0..=0xD3 => {
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, 0, OperandKind::Imm8, false)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // LEA r, m (`mod == 3` is #UD; LOCK is invalid).
            0x8D if !has_lock => {
                let (i, mod_bits, _) = finish_modrm_imm(code, idx, 0, OperandKind::Imm8, false)?;
                if mod_bits == 3 {
                    return None;
                }
                i
            }
            // Group 4: 0xFE (only /0 INC and /1 DEC are valid; /2..=/7 are #UD).
            0xFE => {
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, 0, OperandKind::Imm8, false)?;
                if reg_bits >= 2 {
                    return None;
                }
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // Group 5: 0xFF (/7 is #UD; /4 JMP r/m and /5 JMP far are terminators).
            0xFF => {
                let modrm = *code.get(idx)?;
                let reg_bits = (modrm >> 3) & 7;
                if reg_bits == 7 {
                    return None;
                }
                let is_term = matches!(reg_bits, 4 | 5);
                let (i, mod_bits, _) = finish_modrm_imm(code, idx, 0, OperandKind::Imm8, is_term)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // ALU AL, imm8 / TEST AL, imm8
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 if !has_lock => {
                let end = idx.checked_add(1)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, OperandKind::Imm8, false)
            }
            // ALU EAX/RAX, imm32/imm16 / TEST EAX/RAX, imm32/imm16
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 if !has_lock => {
                let (sz, kind) = imm_operand_size(has_66, rex_w);
                let end = idx.checked_add(sz)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, kind, false)
            }
            // PUSH imm32/imm16, PUSH imm8
            0x68 if !has_lock => {
                let (sz, kind) = imm_operand_size(has_66, rex_w);
                let end = idx.checked_add(sz)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, kind, false)
            }
            0x6A if !has_lock => {
                let end = idx.checked_add(1)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, OperandKind::Imm8, false)
            }
            // IMUL r, r/m, imm32/imm16 / imm8
            0x69 if !has_lock => {
                let (sz, kind) = imm_operand_size(has_66, rex_w);
                finish_modrm_imm(code, idx, sz, kind, false)?.0
            }
            0x6B if !has_lock => finish_modrm_imm(code, idx, 1, OperandKind::Imm8, false)?.0,
            // Short conditional branch `Jcc rel8`
            0x70..=0x7F if !has_lock => {
                let end = idx.checked_add(1)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                let mut i = DecodedInsn::with_one(end, idx, end, OperandKind::Rel8, false);
                i.branch = BranchKind::CondRel {
                    rel_start: idx,
                    rel_len: 1,
                };
                i
            }
            // Short unconditional jump `JMP rel8` (terminator)
            0xEB if !has_lock => {
                let end = idx.checked_add(1)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                let mut i = DecodedInsn::with_one(end, idx, end, OperandKind::Rel8, true);
                i.branch = BranchKind::JmpRel {
                    rel_start: idx,
                    rel_len: 1,
                };
                i
            }
            // Group 1 (0x82 is invalid in 64-bit mode!) & Shift r/m, imm8
            0x80 | 0x83 => {
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, 1, OperandKind::Imm8, false)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            0xC0 | 0xC1 if !has_lock => finish_modrm_imm(code, idx, 1, OperandKind::Imm8, false)?.0,
            0x81 => {
                let (sz, kind) = imm_operand_size(has_66, rex_w);
                let (i, mod_bits, reg_bits) = finish_modrm_imm(code, idx, sz, kind, false)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            // MOV r8, imm8
            0xB0..=0xB7 if !has_lock => {
                let end = idx.checked_add(1)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, OperandKind::Imm8, false)
            }
            // MOV r, imm16/32/64
            0xB8..=0xBF if !has_lock => {
                let (sz, kind) = if rex_w {
                    (8, OperandKind::Imm64)
                } else if has_66 {
                    (2, OperandKind::Imm16)
                } else {
                    (4, OperandKind::Imm32)
                };
                let end = idx.checked_add(sz)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                DecodedInsn::with_one(end, idx, end, kind, false)
            }
            // MOV r/m8, imm8 (/0) & MOV r/m, imm32/imm16 (/0)
            0xC6 if !has_lock => {
                let modrm = *code.get(idx)?;
                if ((modrm >> 3) & 7) != 0 {
                    return None;
                }
                finish_modrm_imm(code, idx, 1, OperandKind::Imm8, false)?.0
            }
            0xC7 if !has_lock => {
                let modrm = *code.get(idx)?;
                if ((modrm >> 3) & 7) != 0 {
                    return None;
                }
                let (sz, kind) = imm_operand_size(has_66, rex_w);
                finish_modrm_imm(code, idx, sz, kind, false)?.0
            }
            // CALL rel32 (reject 0x66/LOCK prefixes: `66 E8` is 4-byte CALL rel16!)
            0xE8 if !has_66 && !has_lock => {
                let end = idx.checked_add(4)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                let mut i = DecodedInsn::with_one(end, idx, end, OperandKind::Rel32, false);
                i.branch = BranchKind::CallRel {
                    rel_start: idx,
                    rel_len: 4,
                };
                i
            }
            // JMP rel32 (terminator; reject 0x66/LOCK prefixes!)
            0xE9 if !has_66 && !has_lock => {
                let end = idx.checked_add(4)?;
                if end > code.len() || end > MAX_X86_64_INSN_LEN {
                    return None;
                }
                let mut i = DecodedInsn::with_one(end, idx, end, OperandKind::Rel32, true);
                i.branch = BranchKind::JmpRel {
                    rel_start: idx,
                    rel_len: 4,
                };
                i
            }
            // Group 3: TEST/NOT/NEG/MUL/IMUL/DIV/IDIV
            0xF6 => {
                let modrm = *code.get(idx)?;
                let reg = (modrm >> 3) & 7;
                let imm = if reg <= 1 { 1 } else { 0 };
                let (i, mod_bits, reg_bits) =
                    finish_modrm_imm(code, idx, imm, OperandKind::Imm8, false)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            0xF7 => {
                let modrm = *code.get(idx)?;
                let reg = (modrm >> 3) & 7;
                let (sz, kind) = if reg <= 1 {
                    imm_operand_size(has_66, rex_w)
                } else {
                    (0, OperandKind::Imm8)
                };
                let (i, mod_bits, reg_bits) = finish_modrm_imm(code, idx, sz, kind, false)?;
                if has_lock && !is_lockable_1byte_opcode(op, mod_bits, reg_bits) {
                    return None;
                }
                i
            }
            _ => return None,
        }
    };

    if insn.len == 0 || insn.len > MAX_X86_64_INSN_LEN {
        return None;
    }
    Some(insn)
}

fn compute_branch_target(seg: &[u8], insn_start: usize, insn_end: usize, rel_start: usize, rel_len: usize) -> Option<usize> {
    let abs_start = insn_start.checked_add(rel_start)?;
    let abs_end = abs_start.checked_add(rel_len)?;
    let slice = seg.get(abs_start..abs_end)?;
    let disp: i64 = match rel_len {
        1 => i8::from_le_bytes([slice[0]]) as i64,
        4 => i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as i64,
        _ => return None,
    };
    let target = (insn_end as i128).checked_add(disp as i128)?;
    if target >= 0 && target < seg.len() as i128 {
        Some(target as usize)
    } else {
        None
    }
}

/// Compact O(1) bitset for visited instruction offsets during CFG walks.
struct VisitedBitset {
    words: Vec<u64>,
}

impl VisitedBitset {
    fn new(bits: usize) -> Self {
        Self {
            words: vec![0u64; bits.div_ceil(64)],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn insert(&mut self, bit: usize) -> bool {
        let w = bit >> 6;
        let m = 1u64 << (bit & 63);
        let slot = &mut self.words[w];
        let fresh = (*slot & m) == 0;
        *slot |= m;
        fresh
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        (self.words[bit >> 6] & (1u64 << (bit & 63))) != 0
    }
}

/// Single-pass batched bounded CFG reachability walk across all sorted
/// `rel_positions` in `seg`, reusing one [`VisitedBitset`] and worklist across
/// every anchor.
///
/// Semantically identical to running a per-hit CFG walk: `GenuineOrAmbiguous`
/// always dominates `OperandPayload`, and budget exhaustion fails closed for
/// every hit not already classified as `GenuineOrAmbiguous`.
fn classify_region_hits_via_cfg(
    seg: &[u8],
    anchors: &[usize],
    rel_positions: &[usize],
    out: &mut [Option<HitClassification>],
) {
    if seg.is_empty() || rel_positions.is_empty() {
        return;
    }

    let min_target = rel_positions[0];
    let max_target = *rel_positions.last().unwrap();
    let mut visited = VisitedBitset::new(seg.len());
    let mut worklist: Vec<usize> = Vec::with_capacity(64);

    for &anchor in anchors {
        if anchor >= seg.len() {
            continue;
        }
        if out
            .iter()
            .all(|c| matches!(c, Some(HitClassification::GenuineOrAmbiguous { .. })))
        {
            break;
        }

        visited.clear();
        worklist.clear();
        worklist.push(anchor);
        let mut visited_count = 0usize;
        let mut budget_exceeded = false;

        while let Some(cursor) = worklist.pop() {
            if !visited.insert(cursor) {
                continue;
            }
            visited_count += 1;
            if visited_count > MAX_CFG_VISITED_INSNS {
                budget_exceeded = true;
                break;
            }

            if cursor >= min_target && cursor <= max_target {
                if let Ok(hi) = rel_positions.binary_search(&cursor) {
                    if !matches!(out[hi], Some(HitClassification::GenuineOrAmbiguous { .. })) {
                        out[hi] = Some(HitClassification::GenuineOrAmbiguous {
                            reason: "hit starts at a CFG-reachable x86_64 instruction boundary",
                        });
                    }
                }
            }

            let Some(insn) = decode_x86_64_insn(&seg[cursor..]) else {
                continue;
            };
            let Some(end) = cursor.checked_add(insn.len) else {
                for slot in out.iter_mut() {
                    if !matches!(slot, Some(HitClassification::GenuineOrAmbiguous { .. })) {
                        *slot = Some(HitClassification::GenuineOrAmbiguous {
                            reason: "instruction offset overflow (fail-closed)",
                        });
                    }
                }
                break;
            };

            // Check any target strictly inside `(cursor, end)`.
            if end > min_target && cursor < max_target {
                let start_idx = rel_positions.partition_point(|&p| p <= cursor);
                let mut hi = start_idx;
                while hi < rel_positions.len() && rel_positions[hi] < end {
                    if !matches!(out[hi], Some(HitClassification::GenuineOrAmbiguous { .. })) {
                        let rel = rel_positions[hi] - cursor;
                        let mut in_payload = None;
                        for payload in insn.payloads.into_iter().flatten() {
                            if rel >= payload.start && rel < payload.end {
                                in_payload = Some(HitClassification::OperandPayload {
                                    insn_start: cursor,
                                    insn_len: insn.len,
                                    operand_offset: cursor + payload.start,
                                    operand_len: payload.end - payload.start,
                                    operand_kind: payload.kind,
                                });
                                break;
                            }
                        }
                        match in_payload {
                            Some(p) => out[hi] = Some(p),
                            None => {
                                out[hi] = Some(HitClassification::GenuineOrAmbiguous {
                                    reason: "hit overlaps instruction prefix/opcode/ModRM bytes",
                                });
                            }
                        }
                    }
                    hi += 1;
                }
            }

            // Follow direct branch target if in-bounds.
            let (branch_target, follow_fallthrough) = match insn.branch {
                BranchKind::None => (None, !insn.is_terminator),
                BranchKind::CondRel { rel_start, rel_len }
                | BranchKind::CallRel { rel_start, rel_len } => (
                    compute_branch_target(seg, cursor, end, rel_start, rel_len),
                    true,
                ),
                BranchKind::JmpRel { rel_start, rel_len } => (
                    compute_branch_target(seg, cursor, end, rel_start, rel_len),
                    false,
                ),
            };

            if let Some(t) = branch_target {
                if t >= min_target && t <= max_target {
                    if let Ok(hi) = rel_positions.binary_search(&t) {
                        if !matches!(out[hi], Some(HitClassification::GenuineOrAmbiguous { .. })) {
                            out[hi] = Some(HitClassification::GenuineOrAmbiguous {
                                reason: "hit starts at a direct branch target",
                            });
                        }
                    }
                }
                if !visited.contains(t) {
                    worklist.push(t);
                }
            }

            if follow_fallthrough && end < seg.len() && !visited.contains(end) {
                worklist.push(end);
            }
        }

        if budget_exceeded {
            for slot in out.iter_mut() {
                if !matches!(slot, Some(HitClassification::GenuineOrAmbiguous { .. })) {
                    *slot = Some(HitClassification::GenuineOrAmbiguous {
                        reason: "CFG walk budget exceeded (fail-closed)",
                    });
                }
            }
        }
    }
}

fn anchor_overlaps_triple(anchor: usize, rel_pos: usize) -> bool {
    match rel_pos.checked_add(3) {
        Some(triple_end) => anchor >= rel_pos && anchor < triple_end,
        None => false,
    }
}

fn collect_region_anchors(seg_idx: usize, config: &NeutralizeConfig) -> Vec<usize> {
    let mut anchors = Vec::with_capacity(1 + config.code_anchors.len());
    anchors.push(0usize);
    for &(ridx, off) in &config.code_anchors {
        if ridx == seg_idx && off != 0 {
            anchors.push(off);
        }
    }
    anchors
}

fn classify_and_push_region_hits(
    region: &ExecRegion,
    seg: &[u8],
    raw_hits: &[(usize, ForbiddenInstruction)],
    config: &NeutralizeConfig,
    hits: &mut Vec<TripleHit>,
) -> Result<(), NeutralizeError> {
    if raw_hits.is_empty() {
        return Ok(());
    }

    let rel_positions: Vec<usize> = raw_hits.iter().map(|&(pos, _)| pos).collect();
    let mut classifications: Vec<Option<HitClassification>> = vec![None; raw_hits.len()];

    // 1. Explicit `code_anchor` overlapping any triple ALWAYS fails closed.
    for (hi, &rel_pos) in rel_positions.iter().enumerate() {
        for &(ridx, off) in &config.code_anchors {
            if ridx == region.segment_idx && anchor_overlaps_triple(off, rel_pos) {
                classifications[hi] = Some(HitClassification::GenuineOrAmbiguous {
                    reason: "hit overlaps a declared code_anchor",
                });
                break;
            }
        }
    }

    // 2. Single batched bounded CFG walk from offset 0 and every declared code_anchor.
    let anchors = collect_region_anchors(region.segment_idx, config);
    classify_region_hits_via_cfg(seg, &anchors, &rel_positions, &mut classifications);

    // 3. Finalize each hit (only CFG-unreachable hits may use explicit PaddingRange).
    for (hi, &(rel_pos, instruction)) in raw_hits.iter().enumerate() {
        let file_offset = (region.file_offset as u64)
            .checked_add(rel_pos as u64)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        let vaddr = region
            .virtual_address
            .checked_add(rel_pos as u64)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        let page_offset = (vaddr & (PAGE_SIZE - 1)) as u16;
        let crosses_page_boundary = page_offset >= (PAGE_SIZE as u16 - 2);
        let bytes = [seg[rel_pos], seg[rel_pos + 1], seg[rel_pos + 2]];

        let classification = match classifications[hi] {
            Some(c) => c,
            None => config
                .padding_ranges
                .iter()
                .find(|p| p.contains_triple(file_offset))
                .map(|p| HitClassification::InertPadding {
                    padding_kind: p.kind,
                    span_start: p.file_start,
                    span_end: p.file_end,
                })
                .unwrap_or(HitClassification::GenuineOrAmbiguous {
                    reason: "unable to prove accidental origin (fail-closed)",
                }),
        };

        hits.push(TripleHit {
            segment_idx: region.segment_idx,
            region: region.name.clone(),
            file_offset,
            vaddr,
            triple_kind: instruction,
            bytes,
            page_offset,
            crosses_page_boundary,
            classification,
        });
    }

    Ok(())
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

#[inline]
fn window_has_forbidden_triple(
    seg: &[u8],
    operand_offset: usize,
    new_bytes: [u8; 4],
) -> bool {
    let win_start = operand_offset.saturating_sub(2);
    let win_end = operand_offset.saturating_add(6).min(seg.len());
    let win_len = win_end - win_start;
    if win_len < 3 || win_len > 8 {
        return true;
    }
    let local_op = operand_offset - win_start;
    if local_op + 4 > win_len {
        return true;
    }
    let mut window = [0u8; 8];
    window[..win_len].copy_from_slice(&seg[win_start..win_end]);
    window[local_op..local_op + 4].copy_from_slice(&new_bytes);
    for i in 0..win_len - 2 {
        if window[i] == 0x0F && classify_after_0f(window[i + 1], window[i + 2]).is_some() {
            return true;
        }
    }
    false
}

fn build_linker_script_fragment(
    delta: usize,
    direction: ShiftDirection,
    insert_before_vaddr: u64,
    predictions: &[ShiftPrediction],
) -> String {
    let sign = match direction {
        ShiftDirection::Add => "+",
        ShiftDirection::Sub => "-",
    };
    let has_rel32 = predictions.iter().any(|p| p.operand_kind == OperandKind::Rel32);
    let has_rip_rel = predictions
        .iter()
        .any(|p| p.operand_kind == OperandKind::RipRelDisp32);

    match (has_rel32, has_rip_rel, direction) {
        (false, true, ShiftDirection::Add) => format!(
            "/* sex-build deterministic PKU triple shift (seed=0, attempts=1, target=.rodata, dir={sign}, min_va={insert_before_vaddr:#x}) */\n\
             SEX_SECTION_ALIGN_SHIFT = {delta};\n\
             SECTIONS {{ .rodata : SUBALIGN(1) {{ . = . + {delta}; *(.rodata*) }} }}\n"
        ),
        (true, false, ShiftDirection::Sub) => format!(
            "/* sex-build deterministic PKU triple shift (seed=0, attempts=1, target=.text-before-caller, dir={sign}, min_va={insert_before_vaddr:#x}) */\n\
             SEX_SECTION_ALIGN_SHIFT = {delta};\n\
             SECTIONS {{ .text.pkushift : SUBALIGN(1) {{ . = . + {delta}; FILL(0x90); }} .text : SUBALIGN(1) {{ *(.text*) }} }}\n"
        ),
        (true, false, ShiftDirection::Add) => format!(
            "/* sex-build deterministic PKU triple shift (seed=0, attempts=1, target=.text-before-target, dir={sign}, min_va={insert_before_vaddr:#x}) */\n\
             SEX_SECTION_ALIGN_SHIFT = {delta};\n\
             SECTIONS {{ .text.callee.pkushift : SUBALIGN(1) {{ . = . + {delta}; FILL(0x90); }} .text.callee : SUBALIGN(1) {{ *(.text*) }} }}\n"
        ),
        _ => format!(
            "/* sex-build deterministic PKU triple shift (seed=0, attempts=1, target=.text+.rodata, dir={sign}, min_va={insert_before_vaddr:#x}) */\n\
             SEX_SECTION_ALIGN_SHIFT = {delta};\n\
             SECTIONS {{ .text.pkushift : SUBALIGN(1) {{ . = . + {delta}; FILL(0x90); }} .text : SUBALIGN(1) {{ *(.text*) }} .rodata : SUBALIGN(1) {{ . = . + {delta}; *(.rodata*) }} }}\n"
        ),
    }
}

fn solve_shift_plan(
    data: &[u8],
    regions: &[ExecRegion],
    hits: &[TripleHit],
    shift_indices: &[usize],
    max_shift: usize,
) -> Result<LinkerShiftPlan, NeutralizeError> {
    // Pre-resolve each shiftable hit's region & operand metadata once.
    struct ShiftTarget<'a> {
        hit_idx: usize,
        seg: &'a [u8],
        operand_offset: usize,
        operand_file_offset: u64,
        operand_kind: OperandKind,
        old_bytes: [u8; 4],
        old_value: i32,
    }

    let mut targets = Vec::with_capacity(shift_indices.len());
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
        let operand_file_offset = (region.file_offset as u64)
            .checked_add(operand_offset as u64)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        targets.push(ShiftTarget {
            hit_idx,
            seg,
            operand_offset,
            operand_file_offset,
            operand_kind,
            old_bytes,
            old_value,
        });
    }

    let max_shift = max_shift.max(1);
    let mut predictions = Vec::with_capacity(targets.len());
    for delta in 1..=max_shift {
        for direction in [ShiftDirection::Add, ShiftDirection::Sub] {
            predictions.clear();
            let mut all_clean = true;

            for t in &targets {
                let new_value = direction.apply(t.old_value, delta);
                let new_bytes = new_value.to_le_bytes();

                let verified_clean = !window_has_forbidden_triple(t.seg, t.operand_offset, new_bytes);
                if !verified_clean {
                    all_clean = false;
                    break;
                }

                let hit = &hits[t.hit_idx];
                predictions.push(ShiftPrediction {
                    file_offset: hit.file_offset,
                    operand_file_offset: t.operand_file_offset,
                    vaddr: hit.vaddr,
                    operand_kind: t.operand_kind,
                    old_value: t.old_value,
                    new_value,
                    old_bytes: t.old_bytes,
                    new_bytes,
                    verified_clean,
                });
            }

            if all_clean {
                let insert_before_vaddr = shift_indices
                    .iter()
                    .map(|&i| hits[i].vaddr)
                    .min()
                    .unwrap_or(0);
                let linker_script_fragment =
                    build_linker_script_fragment(delta, direction, insert_before_vaddr, &predictions);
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

#[derive(Clone, Copy, Debug)]
struct ByteOrigin {
    byte: u8,
    region_pos: usize,
    segment_idx: usize,
    file_offset: u64,
    vaddr: u64,
    rel_pos: usize,
}

/// Checks for any forbidden 3-byte sequence straddling boundaries between
/// virtually adjacent executable regions using a 2-byte rolling history across
/// each contiguous VA chain (catching 2-segment seams and 3-segment 1-byte
/// seams like `[0x0F]`, `[0x01]`, `[0xEF]`).
fn scan_adjacent_region_seams(
    data: &[u8],
    regions: &[ExecRegion],
    config: &NeutralizeConfig,
    hits: &mut Vec<TripleHit>,
) -> Result<(), NeutralizeError> {
    if regions.len() < 2 {
        return Ok(());
    }
    let mut sorted: Vec<(usize, &ExecRegion)> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| r.size > 0)
        .collect();
    if sorted.len() < 2 {
        return Ok(());
    }
    sorted.sort_unstable_by_key(|(_, r)| r.virtual_address);

    let mut history: [Option<ByteOrigin>; 2] = [None; 2];
    let mut history_len = 0usize;
    let mut prev_va_end: Option<u64> = None;

    for (region_pos, region) in sorted {
        let seg_end = region
            .file_offset
            .checked_add(region.size)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        let slice = data
            .get(region.file_offset..seg_end)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        let va_end = region
            .virtual_address
            .checked_add(region.size as u64)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;

        let contiguous_va = prev_va_end == Some(region.virtual_address);
        if !contiguous_va {
            history_len = 0;
        }

        // Build seam window on the stack: up to 2 history bytes + up to 2 leading bytes.
        if history_len > 0 {
            let lead = slice.len().min(2);
            let mut window: [Option<ByteOrigin>; 4] = [None; 4];
            let mut win_len = 0usize;
            for item in history.iter().take(history_len) {
                window[win_len] = *item;
                win_len += 1;
            }
            for (i, &b) in slice[..lead].iter().enumerate() {
                window[win_len] = Some(ByteOrigin {
                    byte: b,
                    region_pos,
                    segment_idx: region.segment_idx,
                    file_offset: (region.file_offset as u64)
                        .checked_add(i as u64)
                        .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?,
                    vaddr: region
                        .virtual_address
                        .checked_add(i as u64)
                        .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?,
                    rel_pos: i,
                });
                win_len += 1;
            }

            // Only emit triples that START inside `history`.
            for start in 0..history_len {
                if start + 3 > win_len {
                    break;
                }
                let b0 = window[start].unwrap();
                let b1 = window[start + 1].unwrap();
                let b2 = window[start + 2].unwrap();
                if b0.byte != 0x0F {
                    continue;
                }
                let Some(kind) = classify_after_0f(b1.byte, b2.byte) else {
                    continue;
                };
                let page_offset = (b0.vaddr & (PAGE_SIZE - 1)) as u16;

                let anchor_hit = config.code_anchors.iter().any(|&(ridx, off)| {
                    (ridx == b0.segment_idx && off == b0.rel_pos)
                        || (ridx == b1.segment_idx && off == b1.rel_pos)
                        || (ridx == b2.segment_idx && off == b2.rel_pos)
                });

                let file_contiguous = b0.file_offset.checked_add(1) == Some(b1.file_offset)
                    && b1.file_offset.checked_add(1) == Some(b2.file_offset);

                let b0_reachable = if file_contiguous {
                    let r = &regions[b0.region_pos];
                    let end = r.file_offset.checked_add(r.size);
                    if let Some(seg) = end.and_then(|e| data.get(r.file_offset..e)) {
                        let anchors = collect_region_anchors(r.segment_idx, config);
                        let mut out = [None];
                        classify_region_hits_via_cfg(seg, &anchors, &[b0.rel_pos], &mut out);
                        matches!(out[0], Some(HitClassification::GenuineOrAmbiguous { .. }))
                    } else {
                        false
                    }
                } else {
                    false
                };

                let classification = if anchor_hit || b0_reachable {
                    HitClassification::GenuineOrAmbiguous {
                        reason: "cross-region seam triple is CFG-reachable or overlaps a code_anchor",
                    }
                } else if file_contiguous {
                    config
                        .padding_ranges
                        .iter()
                        .find(|p| p.contains_triple(b0.file_offset))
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
                    segment_idx: b0.segment_idx,
                    region: regions[b0.region_pos].name.clone(),
                    file_offset: b0.file_offset,
                    vaddr: b0.vaddr,
                    triple_kind: kind,
                    bytes: [b0.byte, b1.byte, b2.byte],
                    page_offset,
                    crosses_page_boundary: page_offset >= (PAGE_SIZE as u16 - 2),
                    classification,
                });
            }
        }

        // Update rolling 2-byte history with the trailing bytes of this region.
        let tail_start = slice.len().saturating_sub(2);
        for (idx_off, &b) in slice[tail_start..].iter().enumerate() {
            let rel_pos = tail_start + idx_off;
            let origin = ByteOrigin {
                byte: b,
                region_pos,
                segment_idx: region.segment_idx,
                file_offset: (region.file_offset as u64)
                    .checked_add(rel_pos as u64)
                    .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?,
                vaddr: region
                    .virtual_address
                    .checked_add(rel_pos as u64)
                    .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?,
                rel_pos,
            };
            if history_len < 2 {
                history[history_len] = Some(origin);
                history_len += 1;
            } else {
                history[0] = history[1];
                history[1] = Some(origin);
            }
        }

        prev_va_end = Some(va_end);
    }

    Ok(())
}

/// Analyzes an ELF64 binary or raw executable byte slice and produces a
/// deterministic neutralization plan without mutating the input.
///
/// Fails closed with [`NeutralizeError::GenuineForbiddenInstruction`] on any
/// genuine instruction or ambiguous hit (always checked across ALL hits before
/// reporting [`NeutralizeError::Unneutralizable`]).
pub fn neutralize_plan(
    data: &[u8],
    config: &NeutralizeConfig,
) -> Result<NeutralizePlan, NeutralizeError> {
    let (_is_elf, regions) = load_regions(data)?;
    let mut hits = Vec::new();
    let mut raw_hits: Vec<(usize, ForbiddenInstruction)> = Vec::new();
    let mut bytes_scanned = 0u64;

    for region in &regions {
        let seg_end = region
            .file_offset
            .checked_add(region.size)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        let seg = data
            .get(region.file_offset..seg_end)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        bytes_scanned = bytes_scanned
            .checked_add(seg.len() as u64)
            .ok_or(NeutralizeError::Scan(ScanError::SegmentOutOfBounds))?;
        raw_hits.clear();
        scan_slice_swar_each(seg, |rel_pos, kind| raw_hits.push((rel_pos, kind)));
        classify_and_push_region_hits(region, seg, &raw_hits, config, &mut hits)?;
    }

    scan_adjacent_region_seams(data, &regions, config, &mut hits)?;

    // P2: Always reject genuine/ambiguous hits across ALL hits first so an
    // earlier non-shiftable operand hit can never mask a genuine WRPKRU.
    if let Some(hit) = hits
        .iter()
        .find(|h| matches!(h.classification, HitClassification::GenuineOrAmbiguous { .. }))
    {
        return Err(NeutralizeError::GenuineForbiddenInstruction(hit.clone()));
    }

    let mut padding_rewrites = Vec::new();
    let mut shift_indices = Vec::new();

    for (idx, hit) in hits.iter().enumerate() {
        match hit.classification {
            HitClassification::InertPadding { .. } => padding_rewrites.push(idx),
            HitClassification::OperandPayload {
                operand_kind,
                operand_len,
                ..
            } => {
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

/// Simulation and verification helper that writes the predicted `rel32`/`disp32`
/// shift deltas from `plan` into `buf` and asserts via the canonical scanner
/// (plus rolling cross-segment seam check) that zero forbidden triples remain.
///
/// NOTE: This helper does **not** relocate actual target addresses or fixups;
/// production builds must apply [`LinkerShiftPlan::linker_script_fragment`]
/// during relinking.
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
        scan_adjacent_region_seams(buf, &regions, &NeutralizeConfig::strict(), &mut seam_hits)?;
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

/// Deterministically neutralizes explicitly verified inert-padding triples in
/// an ELF64 binary or raw executable byte slice.
///
/// - Clean input returns a byte-identical copy with `rewrites_applied == 0`.
/// - Genuine or ambiguous hits fail closed with
///   [`NeutralizeError::GenuineForbiddenInstruction`].
/// - Shiftable `rel32`/`disp32` hits fail closed with
///   [`NeutralizeError::RequiresLinkerShift`] carrying the exact 1-pass
///   [`LinkerShiftPlan`].
/// - After rewriting, re-scans the entire output via [`scan_elf_or_raw`] /
///   [`scan_raw_bytes`] plus rolling seam checking and rejects if any forbidden
///   triple remains.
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
