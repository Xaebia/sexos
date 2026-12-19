// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! RDNA 3.5 (GFX11.5.1, `gfx1151`, Radeon 8060S / Strix Halo) machine code,
//! encoder, LLVM-compatible disassembly listing, and `COMPUTE_PGM_RSRC1/2/3`
//! kernel descriptor builder for Wave32 compute shaders.
//!
//! Instruction encodings and field positions follow AMD's RDNA 3.5 ISA / LLVM
//! AMDGPU backend (`llvm-mc --arch=amdgcn --mcpu=gfx1151`, Apache-2.0 WITH
//! LLVM-exception), `gc_11_5_0_sh_mask.h`, and Mesa AMDHSA descriptors, verified
//! instruction-for-instruction against `llvm-mc` in `tests/gfx1151.rs`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

/// Special scalar register encodings (`SSRC` / `SDST`, 0..255).
pub const VCC_LO: u8 = 106;
pub const VCC_HI: u8 = 107;
pub const NULL: u8 = 124;
pub const M0: u8 = 125;
pub const EXEC_LO: u8 = 126;
pub const EXEC_HI: u8 = 127;

/// Inline constant encoding helpers (shared by scalar and vector sources).
fn encode_inline_const(val: u32) -> Option<u8> {
    if val <= 64 {
        return Some(128 + val as u8);
    }
    let signed = val as i32;
    if (-16..=-1).contains(&signed) {
        return Some((192 - signed) as u8);
    }
    match val {
        0x3f00_0000 => Some(240), // 0.5
        0xbf00_0000 => Some(241), // -0.5
        0x3f80_0000 => Some(242), // 1.0
        0xbf80_0000 => Some(243), // -1.0
        0x4000_0000 => Some(244), // 2.0
        0xc000_0000 => Some(245), // -2.0
        0x4080_0000 => Some(246), // 4.0
        0xc080_0000 => Some(247), // -4.0
        0x3e22_f983 => Some(248), // 1/(2*pi)
        _ => None,
    }
}

fn format_inline_const(code: u8, f: &mut String) {
    match code {
        128..=192 => {
            let _ = write!(f, "{}", code - 128);
        }
        193..=208 => {
            let _ = write!(f, "{}", 192 - code as i32);
        }
        240 => f.push_str("0.5"),
        241 => f.push_str("-0.5"),
        242 => f.push_str("1.0"),
        243 => f.push_str("-1.0"),
        244 => f.push_str("2.0"),
        245 => f.push_str("-2.0"),
        246 => f.push_str("4.0"),
        247 => f.push_str("-4.0"),
        248 => f.push_str("0.15915494"),
        _ => {
            let _ = write!(f, "{code}");
        }
    }
}

/// Scalar register identifier (`s0..s105` or special scalar registers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SReg(pub u8);

impl SReg {
    pub const fn s(n: u8) -> Self {
        SReg(n)
    }
    pub const VCC_LO: Self = SReg(VCC_LO);
    pub const NULL: Self = SReg(NULL);
    pub const M0: Self = SReg(M0);
    pub const EXEC_LO: Self = SReg(EXEC_LO);
}

/// Vector register identifier (`v0..v255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VReg(pub u8);

/// Source operand for RDNA 3.5 instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    S(SReg),
    V(VReg),
    /// 32-bit immediate (encoded as inline constant when possible, else literal `0xff`).
    Imm(u32),
}

impl Src {
    /// 9-bit encoding (0..255 scalar/const/literal, 256..511 VGPR) + optional 32-bit literal.
    fn encode9(self) -> (u16, Option<u32>) {
        match self {
            Src::S(s) => (s.0 as u16, None),
            Src::V(v) => (256 + v.0 as u16, None),
            Src::Imm(k) => match encode_inline_const(k) {
                Some(c) => (c as u16, None),
                None => (0xff, Some(k)),
            },
        }
    }

    /// 8-bit scalar/constant encoding (cannot be a VGPR).
    fn encode8_scalar(self) -> (u8, Option<u32>) {
        let (v, lit) = self.encode9();
        debug_assert!(v < 256, "VGPR not valid in scalar operand");
        (v as u8, lit)
    }
}

/// Comparison predicate matching VOP3 / VOPC opcode offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

impl Cmp {
    fn u32_name(self) -> &'static str {
        match self {
            Cmp::Lt => "lt",
            Cmp::Eq => "eq",
            Cmp::Le => "le",
            Cmp::Gt => "gt",
            Cmp::Ne => "ne",
            Cmp::Ge => "ge",
        }
    }
    fn f32_name(self) -> &'static str {
        match self {
            Cmp::Lt => "lt",
            Cmp::Eq => "eq",
            Cmp::Le => "le",
            Cmp::Gt => "gt",
            Cmp::Ne => "neq",
            Cmp::Ge => "ge",
        }
    }
    fn vop3_op_i32(self, signed: bool) -> u16 {
        (if signed { 0x40 } else { 0x48 }) + self as u16
    }
    fn vop3_op_f32(self) -> u16 {
        match self {
            Cmp::Ne => 0x1d, // unordered/not-equal (neq)
            _ => 0x10 + self as u16,
        }
    }
}

/// Global memory access width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemWidth {
    B32,
    B64,
    B128,
}

impl MemWidth {
    pub fn suffix(self) -> &'static str {
        match self {
            MemWidth::B32 => "b32",
            MemWidth::B64 => "b64",
            MemWidth::B128 => "b128",
        }
    }
}

/// `s_waitcnt` counter thresholds (`None` means wait disabled = max threshold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitCnt {
    pub vmcnt: Option<u8>,
    pub expcnt: Option<u8>,
    pub lgkmcnt: Option<u8>,
}

impl WaitCnt {
    pub const VMCNT0: Self = WaitCnt { vmcnt: Some(0), expcnt: None, lgkmcnt: None };
    pub const LGKMCNT0: Self = WaitCnt { vmcnt: None, expcnt: None, lgkmcnt: Some(0) };
    pub const ALL0: Self = WaitCnt { vmcnt: Some(0), expcnt: None, lgkmcnt: Some(0) };

    pub const fn encode(self) -> u16 {
        let vm = match self.vmcnt {
            Some(v) => v as u16 & 0x3f,
            None => 0x3f,
        };
        let exp = match self.expcnt {
            Some(e) => e as u16 & 0x7,
            None => 0x7,
        };
        let lgkm = match self.lgkmcnt {
            Some(l) => l as u16 & 0x3f,
            None => 0x3f,
        };
        (vm << 10) | (lgkm << 4) | exp
    }
}

/// VOP1 unary operations (`e32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vop1Op {
    Mov = 0x01,
    CvtI32F32 = 0x08,
    CvtF32I32 = 0x05,
    CvtF32U32 = 0x06,
    CvtU32F32 = 0x07,
    CvtF32F16 = 0x0b,
    TruncF32 = 0x21,
    FloorF32 = 0x24,
    ExpF32 = 0x25,
    LogF32 = 0x27,
    RcpF32 = 0x2a,
    RsqF32 = 0x2e,
    SinF32 = 0x35,
    CosF32 = 0x36,
    NotB32 = 0x37,
}

impl Vop1Op {
    fn name(self) -> &'static str {
        match self {
            Vop1Op::Mov => "v_mov_b32_e32",
            Vop1Op::CvtF32I32 => "v_cvt_f32_i32_e32",
            Vop1Op::CvtF32U32 => "v_cvt_f32_u32_e32",
            Vop1Op::CvtU32F32 => "v_cvt_u32_f32_e32",
            Vop1Op::CvtI32F32 => "v_cvt_i32_f32_e32",
            Vop1Op::CvtF32F16 => "v_cvt_f32_f16_e32",
            Vop1Op::TruncF32 => "v_trunc_f32_e32",
            Vop1Op::FloorF32 => "v_floor_f32_e32",
            Vop1Op::ExpF32 => "v_exp_f32_e32",
            Vop1Op::LogF32 => "v_log_f32_e32",
            Vop1Op::RcpF32 => "v_rcp_f32_e32",
            Vop1Op::RsqF32 => "v_rsq_f32_e32",
            Vop1Op::SinF32 => "v_sin_f32_e32",
            Vop1Op::CosF32 => "v_cos_f32_e32",
            Vop1Op::NotB32 => "v_not_b32_e32",
        }
    }
}

/// VOP2 binary operations (available both as `_e32` when `src1` is a VGPR and `_e64` VOP3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vop2Op {
    CndMaskB32 = 0x01,
    AddF32 = 0x03,
    SubF32 = 0x04,
    SubRevF32 = 0x05,
    MulF32 = 0x08,
    MinF32 = 0x0f,
    MaxF32 = 0x10,
    LshlRevB32 = 0x18,
    LshrRevB32 = 0x19,
    AshrRevI32 = 0x1a,
    AndB32 = 0x1b,
    OrB32 = 0x1c,
    XorB32 = 0x1d,
    AddNcU32 = 0x25,
    SubNcU32 = 0x26,
    SubRevNcU32 = 0x27,
}

impl Vop2Op {
    fn base_name(self) -> &'static str {
        match self {
            Vop2Op::CndMaskB32 => "v_cndmask_b32",
            Vop2Op::AddF32 => "v_add_f32",
            Vop2Op::SubF32 => "v_sub_f32",
            Vop2Op::SubRevF32 => "v_subrev_f32",
            Vop2Op::MulF32 => "v_mul_f32",
            Vop2Op::MinF32 => "v_min_f32",
            Vop2Op::MaxF32 => "v_max_f32",
            Vop2Op::LshlRevB32 => "v_lshlrev_b32",
            Vop2Op::LshrRevB32 => "v_lshrrev_b32",
            Vop2Op::AshrRevI32 => "v_ashrrev_i32",
            Vop2Op::AndB32 => "v_and_b32",
            Vop2Op::OrB32 => "v_or_b32",
            Vop2Op::XorB32 => "v_xor_b32",
            Vop2Op::AddNcU32 => "v_add_nc_u32",
            Vop2Op::SubNcU32 => "v_sub_nc_u32",
            Vop2Op::SubRevNcU32 => "v_subrev_nc_u32",
        }
    }
}

/// SOP1 unary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sop1Op {
    MovB32 = 0x00,
    NotB32 = 0x1e,
    AndSaveExecB32 = 0x20,
}

impl Sop1Op {
    fn name(self) -> &'static str {
        match self {
            Sop1Op::MovB32 => "s_mov_b32",
            Sop1Op::NotB32 => "s_not_b32",
            Sop1Op::AndSaveExecB32 => "s_and_saveexec_b32",
        }
    }
}

/// SOP2 binary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sop2Op {
    AddU32 = 0x00,
    SubU32 = 0x01,
    AddI32 = 0x02,
    SubI32 = 0x03,
    LshlB32 = 0x08,
    LshrB32 = 0x09,
    AshrI32 = 0x0a,
    AndB32 = 0x16,
    OrB32 = 0x18,
    XorB32 = 0x1a,
    AndNot1B32 = 0x22,
    MulI32 = 0x2c,
}

impl Sop2Op {
    fn name(self) -> &'static str {
        match self {
            Sop2Op::AddU32 => "s_add_u32",
            Sop2Op::SubU32 => "s_sub_u32",
            Sop2Op::AddI32 => "s_add_i32",
            Sop2Op::SubI32 => "s_sub_i32",
            Sop2Op::LshlB32 => "s_lshl_b32",
            Sop2Op::LshrB32 => "s_lshr_b32",
            Sop2Op::AshrI32 => "s_ashr_i32",
            Sop2Op::AndB32 => "s_and_b32",
            Sop2Op::OrB32 => "s_or_b32",
            Sop2Op::XorB32 => "s_xor_b32",
            Sop2Op::AndNot1B32 => "s_and_not1_b32",
            Sop2Op::MulI32 => "s_mul_i32",
        }
    }
}

/// RDNA 3.5 (`gfx1151`, Wave32) instruction set subset for compute shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    // ---- SOPP (32-bit) ----
    Nop(u16),
    CodeEnd,
    Endpgm,
    Barrier,
    WaitCnt(WaitCnt),
    /// `s_waitcnt_vscnt null, 0x0`: wait for outstanding global stores.
    WaitVsCnt0,
    /// Relative dword offset from next instruction (`simm16`).
    Branch(i16),
    CBranchScc0(i16),
    CBranchScc1(i16),
    CBranchVccz(i16),
    CBranchVccnz(i16),
    CBranchExecz(i16),
    CBranchExecnz(i16),

    // ---- SOP1 / SOP2 / SOPC ----
    Sop1 { op: Sop1Op, d: SReg, s0: Src },
    Sop2 { op: Sop2Op, d: SReg, s0: Src, s1: Src },
    SCmp { cmp: Cmp, signed: bool, s0: Src, s1: Src },

    // ---- SMEM (64-bit) ----
    /// `s_load_b{32,64,128} s[d..], s[base:base+1], offset` (24-bit signed byte offset).
    SLoad { width: MemWidth, d: SReg, sbase: SReg, offset: i32 },

    // ---- VOP1 / VOP2 / VOP3 / VOPC ----
    Vop1 { op: Vop1Op, d: VReg, s0: Src },
    /// `v_readfirstlane_b32 sd, src0`
    ReadFirstLane { d: SReg, s0: VReg },
    /// VOP2 `_e32`: `s1` must be a VGPR.
    Vop2 { op: Vop2Op, d: VReg, s0: Src, s1: VReg },
    /// VOP2 encoded as VOP3 `_e64` (supports any `Src` for `s0`/`s1`, and `s2` for `CndMaskB32`).
    Vop2E64 { op: Vop2Op, d: VReg, s0: Src, s1: Src, s2: Option<Src> },
    /// `v_cvt_f32_f16_e64 vd, vs.h op_sel:[1,0]` (unpack high 16-bit half to f32).
    CvtF32F16High { d: VReg, s0: VReg },
    /// `v_fma_f32 vd, s0, s1, s2` (with optional source negation).
    VFmaF32 { d: VReg, s0: Src, s1: Src, s2: Src, neg: [bool; 3] },
    /// `v_add3_u32 vd, s0, s1, s2`.
    VAdd3U32 { d: VReg, s0: Src, s1: Src, s2: Src },
    /// `v_mul_lo_u32 vd, s0, s1` or `v_mul_hi_u32 vd, s0, s1`.
    VMulU32 { high: bool, d: VReg, s0: Src, s1: Src },
    /// `v_bfe_u32 vd, s0, offset, width`.
    VBfeU32 { d: VReg, s0: Src, offset: Src, width: Src },
    /// `v_mbcnt_lo_u32_b32 vd, -1, 0` -> lane id (0..31) in Wave32.
    VMbcntLo { d: VReg, s0: Src, s1: Src },
    /// `v_cmp_*_e64 sd, s0, s1` (Wave32 predicate into SGPR `sd`).
    VCmp { cmp: Cmp, signed: bool, float: bool, d: SReg, s0: Src, s1: Src },

    // ---- GLOBAL (64-bit) ----
    /// `global_load_b{32,64,128} v[d..], vaddr, s[saddr:saddr+1] offset:off`.
    /// When `saddr == SReg::NULL`, `vaddr` is a VGPR pair `v[vaddr:vaddr+1]`.
    GlobalLoad { width: MemWidth, d: VReg, vaddr: VReg, saddr: SReg, offset: i16 },
    /// `global_store_b{32,64,128} vaddr, v[data..], s[saddr:saddr+1] offset:off`.
    GlobalStore { width: MemWidth, vaddr: VReg, vdata: VReg, saddr: SReg, offset: i16 },

    // ---- DS (64-bit, LDS / swizzle) ----
    DsLoadB32 { d: VReg, vaddr: VReg, offset: u16 },
    DsStoreB32 { vaddr: VReg, vdata: VReg, offset: u16 },
    /// `ds_swizzle_b32 vd, vsrc offset:swizzle(SWAP, swap_mask)` (`offset = (swap_mask << 10) | 0x1f`).
    DsSwizzleSwap { d: VReg, vsrc: VReg, swap: u8 },
    /// `ds_swizzle_b32 vd, vsrc offset:swizzle(QUAD_PERM, q0, q1, q2, q3)`.
    DsSwizzleQuad { d: VReg, vsrc: VReg, quad: [u8; 4] },
    /// `v_bfe_i32 vd, s0, offset, width`.
    VBfeI32 { d: VReg, s0: Src, offset: Src, width: Src },
    /// `v_bcnt_u32_b32 vd, s0, s1` (`d = popcount(s0) + s1`).
    VBcntU32B32 { d: VReg, s0: Src, s1: Src },
    /// `v_cmp_{o,u}_f32_e64 sd, s0, s1`.
    VCmpF32Special { ordered: bool, d: SReg, s0: Src, s1: Src },
    /// `v_dot4_{i32_i8,i32_iu8,u32_u8} vd, s0, s1, s2`.
    VDot4 { signed_a: bool, signed_b: bool, d: VReg, s0: Src, s1: Src, s2: Src },
    /// `global_atomic_* vdst, vaddr, vdata, saddr offset:off glc`.
    GlobalAtomic { op: GlobalAtomicOp, d: VReg, vaddr: VReg, vdata: VReg, saddr: SReg, offset: i16 },
    /// `ds_*_rtn_* vdst, vaddr, vdata[, vdata2] offset:off`.
    DsAtomic { op: DsAtomicOp, d: VReg, vaddr: VReg, vdata: VReg, vdata2: VReg, offset: u16 },
    /// `lds_param_load vd, attr{attr}.{chan} wait_vdst:{wait_vdst}`.
    LdsParamLoad { d: VReg, attr: u8, chan: u8, wait_vdst: u8 },
    /// `v_interp_p10_f32 vd, p, attr, j wait_exp:{wait_exp}`.
    VInterpP10F32 { d: VReg, p: VReg, attr: VReg, j: VReg, wait_exp: u8 },
    /// `v_interp_p2_f32 vd, p, attr_hi, p10 wait_exp:{wait_exp}`.
    VInterpP2F32 { d: VReg, p: VReg, attr_hi: VReg, p10: VReg, wait_exp: u8 },
    /// `exp target, v0, v1, v2, v3 [done]`.
    Exp { target: ExpTarget, chans: [VReg; 4], en: u8, done: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalAtomicOp {
    Swap = 0x33,
    CmpSwap = 0x34,
    AddU32 = 0x35,
    MinI32 = 0x38,
    MinU32 = 0x39,
    MaxI32 = 0x3a,
    MaxU32 = 0x3b,
    AndB32 = 0x3c,
    OrB32 = 0x3d,
    XorB32 = 0x3e,
}

impl GlobalAtomicOp {
    fn mnemonic(self) -> &'static str {
        match self {
            GlobalAtomicOp::Swap => "global_atomic_swap_b32",
            GlobalAtomicOp::CmpSwap => "global_atomic_cmpswap_b32",
            GlobalAtomicOp::AddU32 => "global_atomic_add_u32",
            GlobalAtomicOp::MinI32 => "global_atomic_min_i32",
            GlobalAtomicOp::MinU32 => "global_atomic_min_u32",
            GlobalAtomicOp::MaxI32 => "global_atomic_max_i32",
            GlobalAtomicOp::MaxU32 => "global_atomic_max_u32",
            GlobalAtomicOp::AndB32 => "global_atomic_and_b32",
            GlobalAtomicOp::OrB32 => "global_atomic_or_b32",
            GlobalAtomicOp::XorB32 => "global_atomic_xor_b32",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsAtomicOp {
    AddU32 = 0x20,
    MinI32 = 0x25,
    MaxI32 = 0x26,
    MinU32 = 0x27,
    MaxU32 = 0x28,
    AndB32 = 0x29,
    OrB32 = 0x2a,
    XorB32 = 0x2b,
    XchgB32 = 0x2d,
    CmpXchgB32 = 0x30,
}

impl DsAtomicOp {
    fn mnemonic(self) -> &'static str {
        match self {
            DsAtomicOp::AddU32 => "ds_add_rtn_u32",
            DsAtomicOp::MinI32 => "ds_min_rtn_i32",
            DsAtomicOp::MaxI32 => "ds_max_rtn_i32",
            DsAtomicOp::MinU32 => "ds_min_rtn_u32",
            DsAtomicOp::MaxU32 => "ds_max_rtn_u32",
            DsAtomicOp::AndB32 => "ds_and_rtn_b32",
            DsAtomicOp::OrB32 => "ds_or_rtn_b32",
            DsAtomicOp::XorB32 => "ds_xor_rtn_b32",
            DsAtomicOp::XchgB32 => "ds_storexchg_rtn_b32",
            DsAtomicOp::CmpXchgB32 => "ds_cmpstore_rtn_b32",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpTarget {
    Mrt(u8),
    Pos(u8),
    Null,
}

impl ExpTarget {
    fn code(self) -> u8 {
        match self {
            ExpTarget::Mrt(i) => i & 7,
            ExpTarget::Pos(i) => 12 + (i & 3),
            ExpTarget::Null => 9,
        }
    }
}

fn sopp(op: u32, simm16: u16) -> u32 {
    0xbf80_0000 | ((op & 0x7f) << 16) | simm16 as u32
}

fn vop3(
    op: u16,
    d: u8,
    s0: Src,
    s1: Option<Src>,
    s2: Option<Src>,
    op_sel: u8,
    neg: u8,
) -> ([u32; 3], usize) {
    let (e0, l0) = s0.encode9();
    // Unused src1/src2 slots in VOP3 must be 0 (not 0x80 inline zero),
    // matching LLVM TableGen's `!if(P.HasSrc{1,2}, src{1,2}, 0)` in LLVM 20/21.
    let (e1, l1) = match s1 {
        Some(s) => s.encode9(),
        None => (0, None),
    };
    let (e2, l2) = match s2 {
        Some(s) => s.encode9(),
        None => (0, None),
    };
    let w0 = (0b110101 << 26)
        | ((op as u32 & 0x3ff) << 16)
        | ((op_sel as u32 & 0xf) << 11)
        | d as u32;
    let w1 = ((neg as u32 & 0x7) << 29)
        | ((e2 as u32 & 0x1ff) << 18)
        | ((e1 as u32 & 0x1ff) << 9)
        | (e0 as u32 & 0x1ff);
    let lit = l0.or(l1).or(l2);
    if let Some(k) = lit {
        debug_assert!(
            l0.into_iter().chain(l1).chain(l2).all(|x| x == k),
            "at most one distinct literal per VOP3 instruction"
        );
        ([w0, w1, k], 3)
    } else {
        ([w0, w1, 0], 2)
    }
}

/// Encode a single instruction into 1..3 little-endian 32-bit words.
#[inline(never)]
pub fn encode(ins: &Instr) -> ([u32; 3], usize) {
    match *ins {
        Instr::Nop(imm) => ([sopp(0x00, imm), 0, 0], 1),
        Instr::CodeEnd => ([sopp(0x1f, 0), 0, 0], 1),
        Instr::Endpgm => ([sopp(0x30, 0), 0, 0], 1),
        Instr::Barrier => ([sopp(0x3d, 0), 0, 0], 1),
        Instr::WaitCnt(w) => ([sopp(0x09, w.encode()), 0, 0], 1),
        Instr::WaitVsCnt0 => ([0xbc7c_0000, 0, 0], 1),
        Instr::Branch(rel) => ([sopp(0x20, rel as u16), 0, 0], 1),
        Instr::CBranchScc0(rel) => ([sopp(0x21, rel as u16), 0, 0], 1),
        Instr::CBranchScc1(rel) => ([sopp(0x22, rel as u16), 0, 0], 1),
        Instr::CBranchVccz(rel) => ([sopp(0x23, rel as u16), 0, 0], 1),
        Instr::CBranchVccnz(rel) => ([sopp(0x24, rel as u16), 0, 0], 1),
        Instr::CBranchExecz(rel) => ([sopp(0x25, rel as u16), 0, 0], 1),
        Instr::CBranchExecnz(rel) => ([sopp(0x26, rel as u16), 0, 0], 1),

        Instr::Sop1 { op, d, s0 } => {
            let (e0, lit) = s0.encode8_scalar();
            let w0 = (0b1011_1110_1 << 23) | ((d.0 as u32 & 0x7f) << 16) | ((op as u32 & 0xff) << 8) | e0 as u32;
            match lit {
                Some(k) => ([w0, k, 0], 2),
                None => ([w0, 0, 0], 1),
            }
        }
        Instr::Sop2 { op, d, s0, s1 } => {
            let (e0, l0) = s0.encode8_scalar();
            let (e1, l1) = s1.encode8_scalar();
            let w0 = (0b10 << 30)
                | ((op as u32 & 0x3f) << 23)
                | ((d.0 as u32 & 0x7f) << 16)
                | ((e1 as u32) << 8)
                | e0 as u32;
            match l0.or(l1) {
                Some(k) => ([w0, k, 0], 2),
                None => ([w0, 0, 0], 1),
            }
        }
        Instr::SCmp { cmp, signed, s0, s1 } => {
            let op = (if signed { 0 } else { 6 })
                + match cmp {
                    Cmp::Eq => 0,
                    Cmp::Ne => 1,
                    Cmp::Gt => 2,
                    Cmp::Ge => 3,
                    Cmp::Lt => 4,
                    Cmp::Le => 5,
                };
            let (e0, l0) = s0.encode8_scalar();
            let (e1, l1) = s1.encode8_scalar();
            let w0 = (0b1011_1111_0 << 23) | ((op as u32 & 0x7f) << 16) | ((e1 as u32) << 8) | e0 as u32;
            match l0.or(l1) {
                Some(k) => ([w0, k, 0], 2),
                None => ([w0, 0, 0], 1),
            }
        }
        Instr::SLoad { width, d, sbase, offset } => {
            let op = match width {
                MemWidth::B32 => 0,
                MemWidth::B64 => 1,
                MemWidth::B128 => 2,
            };
            debug_assert!(sbase.0 % 2 == 0);
            let w0 = (0b111101 << 26) | (op << 18) | ((d.0 as u32 & 0x7f) << 6) | ((sbase.0 >> 1) as u32 & 0x3f);
            let w1 = ((NULL as u32) << 25) | (offset as u32 & 0x00ff_ffff);
            ([w0, w1, 0], 2)
        }
        Instr::Vop1 { op, d, s0 } => {
            let (e0, lit) = s0.encode9();
            let w0 = (0b0111_111 << 25) | ((d.0 as u32) << 17) | ((op as u32) << 9) | e0 as u32;
            match lit {
                Some(k) => ([w0, k, 0], 2),
                None => ([w0, 0, 0], 1),
            }
        }
        Instr::ReadFirstLane { d, s0 } => {
            let w0 = (0b0111_111 << 25) | ((d.0 as u32 & 0x7f) << 17) | (0x02 << 9) | (256 + s0.0 as u32);
            ([w0, 0, 0], 1)
        }
        Instr::Vop2 { op, d, s0, s1 } => {
            let (e0, lit) = s0.encode9();
            let w0 = ((op as u32) << 25) | ((d.0 as u32) << 17) | ((s1.0 as u32) << 9) | e0 as u32;
            match lit {
                Some(k) => ([w0, k, 0], 2),
                None => ([w0, 0, 0], 1),
            }
        }
        Instr::Vop2E64 { op, d, s0, s1, s2 } => vop3(0x100 + op as u16, d.0, s0, Some(s1), s2, 0, 0),
        Instr::CvtF32F16High { d, s0 } => vop3(0x18b, d.0, Src::V(s0), None, None, 1, 0),
        Instr::VFmaF32 { d, s0, s1, s2, neg } => {
            let n = (neg[0] as u8) | ((neg[1] as u8) << 1) | ((neg[2] as u8) << 2);
            vop3(0x213, d.0, s0, Some(s1), Some(s2), 0, n)
        }
        Instr::VAdd3U32 { d, s0, s1, s2 } => vop3(0x255, d.0, s0, Some(s1), Some(s2), 0, 0),
        Instr::VMulU32 { high, d, s0, s1 } => {
            vop3(if high { 0x32d } else { 0x32c }, d.0, s0, Some(s1), None, 0, 0)
        }
        Instr::VBfeU32 { d, s0, offset, width } => {
            vop3(0x210, d.0, s0, Some(offset), Some(width), 0, 0)
        }
        Instr::VMbcntLo { d, s0, s1 } => vop3(0x31f, d.0, s0, Some(s1), None, 0, 0),
        Instr::VCmp { cmp, signed, float, d, s0, s1 } => {
            let op = if float { cmp.vop3_op_f32() } else { cmp.vop3_op_i32(signed) };
            vop3(op, d.0, s0, Some(s1), None, 0, 0)
        }
        Instr::GlobalLoad { width, d, vaddr, saddr, offset } => {
            let op = match width {
                MemWidth::B32 => 0x14u32,
                MemWidth::B64 => 0x15,
                MemWidth::B128 => 0x17,
            };
            let w0 = (0b110111 << 26) | (op << 18) | (2 << 16) | (offset as u32 & 0x1fff);
            let w1 = ((d.0 as u32) << 24) | ((saddr.0 as u32 & 0x7f) << 16) | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::GlobalStore { width, vaddr, vdata, saddr, offset } => {
            let op = match width {
                MemWidth::B32 => 0x1au32,
                MemWidth::B64 => 0x1b,
                MemWidth::B128 => 0x1d,
            };
            let w0 = (0b110111 << 26) | (op << 18) | (2 << 16) | (offset as u32 & 0x1fff);
            let w1 = ((saddr.0 as u32 & 0x7f) << 16) | ((vdata.0 as u32) << 8) | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::DsLoadB32 { d, vaddr, offset } => {
            let w0 = (0b110110 << 26) | (0x36 << 18) | offset as u32;
            let w1 = ((d.0 as u32) << 24) | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::DsStoreB32 { vaddr, vdata, offset } => {
            let w0 = (0b110110 << 26) | (0x0d << 18) | offset as u32;
            let w1 = ((vdata.0 as u32) << 8) | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::DsSwizzleSwap { d, vsrc, swap } => {
            let offset = (((swap & 0x1f) as u32) << 10) | 0x1f;
            let w0 = (0b110110 << 26) | (0x35 << 18) | offset;
            let w1 = ((d.0 as u32) << 24) | vsrc.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::DsSwizzleQuad { d, vsrc, quad } => {
            let offset = 0x8000
                | (quad[0] as u32 & 3)
                | ((quad[1] as u32 & 3) << 2)
                | ((quad[2] as u32 & 3) << 4)
                | ((quad[3] as u32 & 3) << 6);
            let w0 = (0b110110 << 26) | (0x35 << 18) | offset;
            let w1 = ((d.0 as u32) << 24) | vsrc.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::VBfeI32 { d, s0, offset, width } => {
            vop3(0x211, d.0, s0, Some(offset), Some(width), 0, 0)
        }
        Instr::VBcntU32B32 { d, s0, s1 } => vop3(0x31e, d.0, s0, Some(s1), None, 0, 0),
        Instr::VCmpF32Special { ordered, d, s0, s1 } => {
            vop3(if ordered { 0x017 } else { 0x018 }, d.0, s0, Some(s1), None, 0, 0)
        }
        Instr::VDot4 { signed_a, signed_b, d, s0, s1, s2 } => {
            let (op, neg, sa, sb) = if signed_a && signed_b {
                (0x16u32, 3u32, s0, s1)
            } else if !signed_a && !signed_b {
                (0x17u32, 0u32, s0, s1)
            } else if signed_a {
                (0x16u32, 0u32, s0, s1)
            } else {
                (0x16u32, 0u32, s1, s0)
            };
            let (e0, l0) = sa.encode9();
            let (e1, l1) = sb.encode9();
            let (e2, l2) = s2.encode9();
            let w0 = (0b110011 << 26) | (op << 16) | (1 << 14) | d.0 as u32;
            let w1 = (neg << 29)
                | (0b11 << 27)
                | ((e2 as u32 & 0x1ff) << 18)
                | ((e1 as u32 & 0x1ff) << 9)
                | (e0 as u32 & 0x1ff);
            match l0.or(l1).or(l2) {
                Some(k) => ([w0, w1, k], 3),
                None => ([w0, w1, 0], 2),
            }
        }
        Instr::GlobalAtomic { op, d, vaddr, vdata, saddr, offset } => {
            let w0 = (0b110111 << 26)
                | ((op as u32) << 18)
                | (2 << 16)
                | (1 << 14)
                | (offset as u32 & 0x1fff);
            let w1 = ((d.0 as u32) << 24)
                | ((saddr.0 as u32 & 0x7f) << 16)
                | ((vdata.0 as u32) << 8)
                | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::DsAtomic { op, d, vaddr, vdata, vdata2, offset } => {
            let d2 = if op == DsAtomicOp::CmpXchgB32 { vdata2.0 as u32 } else { 0 };
            let w0 = (0b110110 << 26) | ((op as u32) << 18) | offset as u32;
            let w1 = ((d.0 as u32) << 24)
                | (d2 << 16)
                | ((vdata.0 as u32) << 8)
                | vaddr.0 as u32;
            ([w0, w1, 0], 2)
        }
        Instr::LdsParamLoad { d, attr, chan, wait_vdst } => {
            let w0 = (0b11001110 << 24)
                | ((wait_vdst as u32 & 0xf) << 16)
                | ((attr as u32 & 0x3f) << 10)
                | ((chan as u32 & 3) << 8)
                | d.0 as u32;
            ([w0, 0, 0], 1)
        }
        Instr::VInterpP10F32 { d, p, attr, j, wait_exp } => {
            let w0 = (0b11001101 << 24) | ((wait_exp as u32 & 7) << 8) | d.0 as u32;
            let w1 = ((256 + j.0 as u32) << 18) | ((256 + attr.0 as u32) << 9) | (256 + p.0 as u32);
            ([w0, w1, 0], 2)
        }
        Instr::VInterpP2F32 { d, p, attr_hi, p10, wait_exp } => {
            let w0 = (0b11001101 << 24) | (1 << 16) | ((wait_exp as u32 & 7) << 8) | d.0 as u32;
            let w1 = ((256 + p10.0 as u32) << 18) | ((256 + attr_hi.0 as u32) << 9) | (256 + p.0 as u32);
            ([w0, w1, 0], 2)
        }
        Instr::Exp { target, chans, en, done } => {
            let w0 = (0b111110 << 26)
                | ((done as u32) << 11)
                | ((target.code() as u32 & 0x3f) << 4)
                | (en as u32 & 0xf);
            let w1 = ((chans[3].0 as u32) << 24)
                | ((chans[2].0 as u32) << 16)
                | ((chans[1].0 as u32) << 8)
                | chans[0].0 as u32;
            ([w0, w1, 0], 2)
        }
    }
}

/// Byte size of an instruction.
pub fn instr_bytes(ins: &Instr) -> usize {
    encode(ins).1 * 4
}

/// Encode a slice of instructions into little-endian machine code bytes.
pub fn assemble(code: &[Instr]) -> Vec<u8> {
    let mut out = Vec::with_capacity(code.len() * 8);
    for ins in code {
        let (words, n) = encode(ins);
        for w in &words[..n] {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

fn fmt_sreg(s: SReg, f: &mut String) {
    match s.0 {
        VCC_LO => f.push_str("vcc_lo"),
        VCC_HI => f.push_str("vcc_hi"),
        NULL => f.push_str("null"),
        M0 => f.push_str("m0"),
        EXEC_LO => f.push_str("exec_lo"),
        EXEC_HI => f.push_str("exec_hi"),
        n => {
            let _ = write!(f, "s{n}");
        }
    }
}

fn fmt_sreg_range(s: SReg, count: u8, f: &mut String) {
    if count == 1 {
        fmt_sreg(s, f);
    } else {
        let _ = write!(f, "s[{}:{}]", s.0, s.0 + count - 1);
    }
}

fn fmt_vreg_range(v: VReg, count: u8, f: &mut String) {
    if count == 1 {
        let _ = write!(f, "v{}", v.0);
    } else {
        let _ = write!(f, "v[{}:{}]", v.0, v.0 + count - 1);
    }
}

fn fmt_src(s: Src, f: &mut String) {
    match s {
        Src::S(r) => fmt_sreg(r, f),
        Src::V(v) => {
            let _ = write!(f, "v{}", v.0);
        }
        Src::Imm(k) => match encode_inline_const(k) {
            Some(c) => format_inline_const(c, f),
            None => {
                let _ = write!(f, "0x{k:x}");
            }
        },
    }
}

/// LLVM `llvm-mc -disassemble --mcpu=gfx1151` text representation of one instruction.
pub fn text(ins: &Instr) -> String {
    let mut s = String::new();
    match *ins {
        Instr::Nop(imm) => {
            let _ = write!(s, "s_nop {imm}");
        }
        Instr::CodeEnd => s.push_str("s_code_end"),
        Instr::Endpgm => s.push_str("s_endpgm"),
        Instr::Barrier => s.push_str("s_barrier"),
        Instr::WaitCnt(w) => {
            s.push_str("s_waitcnt");
            if let Some(v) = w.vmcnt {
                let _ = write!(s, " vmcnt({v})");
            }
            if let Some(e) = w.expcnt {
                let _ = write!(s, " expcnt({e})");
            }
            if let Some(l) = w.lgkmcnt {
                let _ = write!(s, " lgkmcnt({l})");
            }
            if w.vmcnt.is_none() && w.expcnt.is_none() && w.lgkmcnt.is_none() {
                s.push_str(" 0");
            }
        }
        Instr::WaitVsCnt0 => s.push_str("s_waitcnt_vscnt null, 0x0"),
        Instr::Branch(r) => {
            let _ = write!(s, "s_branch {}", r as u16);
        }
        Instr::CBranchScc0(r) => {
            let _ = write!(s, "s_cbranch_scc0 {}", r as u16);
        }
        Instr::CBranchScc1(r) => {
            let _ = write!(s, "s_cbranch_scc1 {}", r as u16);
        }
        Instr::CBranchVccz(r) => {
            let _ = write!(s, "s_cbranch_vccz {}", r as u16);
        }
        Instr::CBranchVccnz(r) => {
            let _ = write!(s, "s_cbranch_vccnz {}", r as u16);
        }
        Instr::CBranchExecz(r) => {
            let _ = write!(s, "s_cbranch_execz {}", r as u16);
        }
        Instr::CBranchExecnz(r) => {
            let _ = write!(s, "s_cbranch_execnz {}", r as u16);
        }
        Instr::Sop1 { op, d, s0 } => {
            let _ = write!(s, "{} ", op.name());
            fmt_sreg(d, &mut s);
            s.push_str(", ");
            fmt_src(s0, &mut s);
        }
        Instr::Sop2 { op, d, s0, s1 } => {
            let _ = write!(s, "{} ", op.name());
            fmt_sreg(d, &mut s);
            s.push_str(", ");
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::SCmp { cmp, signed, s0, s1 } => {
            let cname = match (cmp, signed) {
                (Cmp::Eq, _) => "eq",
                (Cmp::Ne, _) => "lg",
                (Cmp::Gt, _) => "gt",
                (Cmp::Ge, _) => "ge",
                (Cmp::Lt, _) => "lt",
                (Cmp::Le, _) => "le",
            };
            let ty = if signed { "i32" } else { "u32" };
            let _ = write!(s, "s_cmp_{cname}_{ty} ");
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::SLoad { width, d, sbase, offset } => {
            let count = match width {
                MemWidth::B32 => 1,
                MemWidth::B64 => 2,
                MemWidth::B128 => 4,
            };
            let _ = write!(s, "s_load_{} ", width.suffix());
            fmt_sreg_range(d, count, &mut s);
            s.push_str(", ");
            fmt_sreg_range(sbase, 2, &mut s);
            if offset == 0 {
                s.push_str(", null");
            } else {
                let _ = write!(s, ", {offset:#x}");
            }
        }
        Instr::Vop1 { op, d, s0 } => {
            let _ = write!(s, "{} v{}, ", op.name(), d.0);
            fmt_src(s0, &mut s);
            if op == Vop1Op::CvtF32F16 && matches!(s0, Src::V(_)) {
                s.push_str(".l");
            }
        }
        Instr::ReadFirstLane { d, s0 } => {
            s.push_str("v_readfirstlane_b32 ");
            fmt_sreg(d, &mut s);
            let _ = write!(s, ", v{}", s0.0);
        }
        Instr::Vop2 { op, d, s0, s1 } => {
            let _ = write!(s, "{}_e32 v{}, ", op.base_name(), d.0);
            fmt_src(s0, &mut s);
            let _ = write!(s, ", v{}", s1.0);
            if op == Vop2Op::CndMaskB32 {
                s.push_str(", vcc_lo");
            }
        }
        Instr::Vop2E64 { op, d, s0, s1, s2 } => {
            let _ = write!(s, "{}_e64 v{}, ", op.base_name(), d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
            if let Some(c) = s2 {
                s.push_str(", ");
                fmt_src(c, &mut s);
            }
        }
        Instr::CvtF32F16High { d, s0 } => {
            let _ = write!(s, "v_cvt_f32_f16_e64 v{}, v{}.h op_sel:[1,0]", d.0, s0.0);
        }
        Instr::VFmaF32 { d, s0, s1, s2, neg } => {
            let _ = write!(s, "v_fma_f32 v{}, ", d.0);
            for (idx, (opnd, ng)) in [(s0, neg[0]), (s1, neg[1]), (s2, neg[2])].into_iter().enumerate() {
                if idx > 0 {
                    s.push_str(", ");
                }
                if ng {
                    s.push('-');
                }
                fmt_src(opnd, &mut s);
            }
        }
        Instr::VAdd3U32 { d, s0, s1, s2 } => {
            let _ = write!(s, "v_add3_u32 v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
            s.push_str(", ");
            fmt_src(s2, &mut s);
        }
        Instr::VMulU32 { high, d, s0, s1 } => {
            let name = if high { "v_mul_hi_u32" } else { "v_mul_lo_u32" };
            let _ = write!(s, "{name} v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::VBfeU32 { d, s0, offset, width } => {
            let _ = write!(s, "v_bfe_u32 v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(offset, &mut s);
            s.push_str(", ");
            fmt_src(width, &mut s);
        }
        Instr::VMbcntLo { d, s0, s1 } => {
            let _ = write!(s, "v_mbcnt_lo_u32_b32 v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::VCmp { cmp, signed, float, d, s0, s1 } => {
            let (cname, ty) = if float {
                (cmp.f32_name(), "f32")
            } else {
                (cmp.u32_name(), if signed { "i32" } else { "u32" })
            };
            let _ = write!(s, "v_cmp_{cname}_{ty}_e64 ");
            fmt_sreg(d, &mut s);
            s.push_str(", ");
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::GlobalLoad { width, d, vaddr, saddr, offset } => {
            let dcnt = match width {
                MemWidth::B32 => 1,
                MemWidth::B64 => 2,
                MemWidth::B128 => 4,
            };
            let _ = write!(s, "global_load_{} ", width.suffix());
            fmt_vreg_range(d, dcnt, &mut s);
            s.push_str(", ");
            if saddr == SReg::NULL {
                fmt_vreg_range(vaddr, 2, &mut s);
                s.push_str(", off");
            } else {
                let _ = write!(s, "v{}, ", vaddr.0);
                fmt_sreg_range(saddr, 2, &mut s);
            }
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
        }
        Instr::GlobalStore { width, vaddr, vdata, saddr, offset } => {
            let dcnt = match width {
                MemWidth::B32 => 1,
                MemWidth::B64 => 2,
                MemWidth::B128 => 4,
            };
            let _ = write!(s, "global_store_{} ", width.suffix());
            if saddr == SReg::NULL {
                fmt_vreg_range(vaddr, 2, &mut s);
                s.push_str(", ");
                fmt_vreg_range(vdata, dcnt, &mut s);
                s.push_str(", off");
            } else {
                let _ = write!(s, "v{}, ", vaddr.0);
                fmt_vreg_range(vdata, dcnt, &mut s);
                s.push_str(", ");
                fmt_sreg_range(saddr, 2, &mut s);
            }
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
        }
        Instr::DsLoadB32 { d, vaddr, offset } => {
            let _ = write!(s, "ds_load_b32 v{}, v{}", d.0, vaddr.0);
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
        }
        Instr::DsStoreB32 { vaddr, vdata, offset } => {
            let _ = write!(s, "ds_store_b32 v{}, v{}", vaddr.0, vdata.0);
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
        }
        Instr::DsSwizzleSwap { d, vsrc, swap } => {
            let _ = write!(s, "ds_swizzle_b32 v{}, v{} offset:swizzle(SWAP,{})", d.0, vsrc.0, swap);
        }
        Instr::DsSwizzleQuad { d, vsrc, quad } => {
            let _ = write!(
                s,
                "ds_swizzle_b32 v{}, v{} offset:swizzle(QUAD_PERM,{},{},{},{})",
                d.0, vsrc.0, quad[0], quad[1], quad[2], quad[3]
            );
        }
        Instr::VBfeI32 { d, s0, offset, width } => {
            let _ = write!(s, "v_bfe_i32 v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(offset, &mut s);
            s.push_str(", ");
            fmt_src(width, &mut s);
        }
        Instr::VBcntU32B32 { d, s0, s1 } => {
            let _ = write!(s, "v_bcnt_u32_b32 v{}, ", d.0);
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::VCmpF32Special { ordered, d, s0, s1 } => {
            let name = if ordered { "v_cmp_o_f32_e64" } else { "v_cmp_u_f32_e64" };
            let _ = write!(s, "{name} ");
            fmt_sreg(d, &mut s);
            s.push_str(", ");
            fmt_src(s0, &mut s);
            s.push_str(", ");
            fmt_src(s1, &mut s);
        }
        Instr::VDot4 { signed_a, signed_b, d, s0, s1, s2 } => {
            let (name, sa, sb) = if signed_a && signed_b {
                ("v_dot4_i32_i8", s0, s1)
            } else if !signed_a && !signed_b {
                ("v_dot4_u32_u8", s0, s1)
            } else if signed_a {
                ("v_dot4_i32_iu8", s0, s1)
            } else {
                ("v_dot4_i32_iu8", s1, s0)
            };
            let _ = write!(s, "{name} v{}, ", d.0);
            fmt_src(sa, &mut s);
            s.push_str(", ");
            fmt_src(sb, &mut s);
            s.push_str(", ");
            fmt_src(s2, &mut s);
        }
        Instr::GlobalAtomic { op, d, vaddr, vdata, saddr, offset } => {
            let vdata_cnt = if op == GlobalAtomicOp::CmpSwap { 2 } else { 1 };
            let _ = write!(s, "{} v{}, ", op.mnemonic(), d.0);
            if saddr == SReg::NULL {
                fmt_vreg_range(vaddr, 2, &mut s);
                s.push_str(", ");
                fmt_vreg_range(vdata, vdata_cnt, &mut s);
                s.push_str(", off");
            } else {
                let _ = write!(s, "v{}, ", vaddr.0);
                fmt_vreg_range(vdata, vdata_cnt, &mut s);
                s.push_str(", ");
                fmt_sreg_range(saddr, 2, &mut s);
            }
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
            s.push_str(" glc");
        }
        Instr::DsAtomic { op, d, vaddr, vdata, vdata2, offset } => {
            let _ = write!(s, "{} v{}, v{}, v{}", op.mnemonic(), d.0, vaddr.0, vdata.0);
            if op == DsAtomicOp::CmpXchgB32 {
                let _ = write!(s, ", v{}", vdata2.0);
            }
            if offset != 0 {
                let _ = write!(s, " offset:{offset}");
            }
        }
        Instr::LdsParamLoad { d, attr, chan, wait_vdst } => {
            let c = ['x', 'y', 'z', 'w'][chan as usize & 3];
            let _ = write!(s, "lds_param_load v{}, attr{attr}.{c} wait_vdst:{wait_vdst}", d.0);
        }
        Instr::VInterpP10F32 { d, p, attr, j, wait_exp } => {
            let _ = write!(
                s,
                "v_interp_p10_f32 v{}, v{}, v{}, v{} wait_exp:{wait_exp}",
                d.0, p.0, attr.0, j.0
            );
        }
        Instr::VInterpP2F32 { d, p, attr_hi, p10, wait_exp } => {
            let _ = write!(
                s,
                "v_interp_p2_f32 v{}, v{}, v{}, v{} wait_exp:{wait_exp}",
                d.0, p.0, attr_hi.0, p10.0
            );
        }
        Instr::Exp { target, chans, en, done } => {
            s.push_str("exp ");
            match target {
                ExpTarget::Mrt(i) => {
                    let _ = write!(s, "mrt{i}");
                }
                ExpTarget::Pos(i) => {
                    let _ = write!(s, "pos{i}");
                }
                ExpTarget::Null => s.push_str("null"),
            }
            for k in 0..4 {
                if (en >> k) & 1 != 0 {
                    let _ = write!(s, ", v{}", chans[k].0);
                } else {
                    s.push_str(", off");
                }
            }
            if done {
                s.push_str(" done");
            }
        }
    }
    s
}

/// One instruction per line, in the format `llvm-mc -disassemble --mcpu=gfx1151` prints.
pub fn listing(code: &[Instr]) -> String {
    let mut out = String::new();
    for ins in code {
        out.push_str(&text(ins));
        out.push('\n');
    }
    out
}

/// `COMPUTE_PGM_RSRC1/2/3` fields for RDNA 3.5 (`gfx1151`, Wave32) from AMD's
/// `gc_11_5_0_sh_mask.h` / LLVM `AMDHSA` & `Mesa` descriptor layout.
pub fn compute_pgm_rsrc(
    vgprs: u32,
    lds_bytes: u32,
    user_sgprs: u32,
    tgid_mask: u8,
    tidig_comp_cnt: u8,
    ieee: bool,
) -> [u32; 3] {
    // RSRC1:
    //   [5:0]   GRANULATED_WORKITEM_VGPR_COUNT = (vgprs - 1) / 8 (Wave32)
    //   [19:12] FLOAT_MODE = 0xf0 (round-to-nearest-even, denorms preserved)
    //   [21]    DX10_CLAMP = 1
    //   [23]    IEEE_MODE
    //   [29]    WGP_MODE = 1
    //   [30]    MEM_ORDERED = 1
    //   [31]    FWD_PROGRESS = 1
    let vgpr_blocks = (vgprs.max(1) - 1) / 8;
    let rsrc1 = (vgpr_blocks & 0x3f)
        | (0xf0 << 12)
        | (1 << 21)
        | ((ieee as u32) << 23)
        | (1 << 29)
        | (1 << 30)
        | (1 << 31);

    // RSRC2:
    //   [5:1]   USER_SGPR (0..16)
    //   [7]     TGID_X_EN
    //   [8]     TGID_Y_EN
    //   [9]     TGID_Z_EN
    //   [12:11] TIDIG_COMP_CNT (0: X, 1: XY, 2: XYZ packed in v0)
    //   [23:15] LDS_SIZE (in 512-byte = 128-dword blocks on GFX11)
    let lds_blocks = lds_bytes.div_ceil(512);
    let rsrc2 = ((user_sgprs & 0x1f) << 1)
        | (((tgid_mask as u32) & 0x7) << 7)
        | (((tidig_comp_cnt as u32) & 0x3) << 11)
        | ((lds_blocks & 0x1ff) << 15);

    // RSRC3 (GFX11): 0 (no shared VGPRs, no image op, default inst prefetch).
    let rsrc3 = 0u32;
    [rsrc1, rsrc2, rsrc3]
}

/// Compiled RDNA 3.5 (`gfx1151`) compute shader and launch metadata.
#[derive(Clone, Debug)]
pub struct RadeonKernel {
    pub code: Vec<Instr>,
    pub bytes: Vec<u8>,
    /// `COMPUTE_PGM_RSRC1`, `COMPUTE_PGM_RSRC2`, `COMPUTE_PGM_RSRC3`.
    pub rsrc: [u32; 3],
    pub vgprs: u32,
    pub sgprs: u32,
    pub user_sgprs: u32,
    pub tgid_mask: u8,
    pub tidig_comp_cnt: u8,
    pub wave32: bool,
    pub local_size: [u32; 3],
    /// Storage-buffer bindings in descriptor set 0 the root table must fill.
    pub bindings: Vec<u32>,
    pub push_bytes: u32,
    pub shared_bytes: u32,
    pub barriers: u32,
    pub stage: crate::ShaderStage,
    pub input_locations: u32,
    pub output_locations: u32,
    pub uses_kill: bool,
    pub has_position: bool,
}
