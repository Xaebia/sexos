// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SPIR-V compute and graphics shaders to RDNA 3.5 (`gfx1151`, Wave32) machine code.
//!
//! Sources: Khronos SPIR-V Specification v1.6, GLSL.std.450, AMD RDNA 3.5 ISA,
//! and LLVM AMDGPU (`llvm-mc --arch=amdgcn --mcpu=gfx1151`, Apache-2.0 WITH
//! LLVM-exception).
//!
//! ABI with Satin (`crate::abi` and `sex-satin::radeon`):
//! - `COMPUTE_USER_DATA_0..1` (`s[0:1]`): 64-bit GPU address of the Satin root table.
//! - `COMPUTE_PGM_RSRC2.TGID_{X,Y,Z}_EN`: enabled workgroup IDs follow in `s2..`.
//! - `COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT`: `v0` holds packed `local_invocation_id`
//!   (`x` in `[9:0]`, `y` in `[19:10]`, `z` in `[29:20]`).
//! - `CS_W32_EN = 1`: Wave32 execution; control flow masks `exec_lo`, barriers emit
//!   `s_waitcnt lgkmcnt(0)` + `s_barrier`, and `subgroupAdd` uses a 5-step
//!   `ds_swizzle_b32` butterfly.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use crate::abi;
use crate::gfx1151::{
    self, compute_pgm_rsrc, instr_bytes, Cmp, DsAtomicOp, ExpTarget, GlobalAtomicOp, Instr,
    MemWidth, RadeonKernel, SReg, Sop1Op, Sop2Op, Src, VReg, Vop1Op, Vop2Op, WaitCnt,
};
use crate::spirv::{
    builtin, deco, op, storage, Error, Module, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE,
    EXEC_MODEL_VERTEX, EXEC_MODE_LOCAL_SIZE, GLSL_COS, GLSL_EXP, GLSL_FMA, GLSL_FMAX,
    GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_SIN, GLSL_UNPACK_HALF_2X16,
};
use crate::ShaderStage;

const ALL: u32 = u32::MAX;
const DECO_NO_CONTRACTION: u32 = 42;
const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const LOG2E: u32 = 0x3fb8_aa3b;
const INV_2PI: u32 = 0x3e22_f983;
const UNROLL_TRIPS: u32 = 8;
const UNROLL_OPS: usize = 640;

type Body = Vec<(u16, Vec<u32>)>;
type Funcs = BTreeMap<u32, (Vec<u32>, Body)>;

/// Virtual VGPR id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct VV(u32);

/// Virtual SGPR id (or fixed physical SGPR).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VS {
    Virt(u32),
    Phys(SReg),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VSrc {
    V(VV),
    PhysV(VReg),
    S(VS),
    Imm(u32),
}

#[derive(Clone, Copy, Debug)]
enum Opnd {
    V(VV),
    S(VS),
    K(u32),
}

#[derive(Clone, Copy, Debug)]
enum Val {
    V(VV),
    S(VS),
    K(u32),
    Cond(VS),
    BoolConst(bool),
    U64 { lo: VV, hi: VV },
    K64(u64),
    BufPtr { set: u32, binding: u32, index: Opnd, stride: u32, offset: u32 },
    BdaPtr { lo: VV, hi: VV, stride: u32, offset: u32 },
    PushPtr { offset: u32 },
    BuiltinPtr { kind: u32 },
    BuiltinCompPtr { kind: u32, comp: u32 },
    BuiltinVec { kind: u32 },
    StageInPtr { loc: u32, comp: u32 },
    StageOutPtr { is_pos: bool, loc: u32, comp: u32 },
    ImageVar(u32),
    SamplerVar(u32),
    SampledImg(u32),
    VarPtr { var: u32, comp: u32 },
    SharedArr { var: u32 },
    SharedPtr { base: u32, index: Opnd },
    Vec { n: u8, r: [VV; 4] },
}

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int { width: u32 },
    Float { width: u32 },
    Vector { n: u32 },
    Array { elem: u32 },
    Struct { members: Vec<u32> },
    Ptr { pointee: u32 },
    Image,
    Sampler,
    SampledImage,
    Other,
}

#[derive(Default)]
struct Decos {
    binding: Option<u32>,
    set: Option<u32>,
    builtin: Option<u32>,
    stride: Option<u32>,
    location: Option<u32>,
}

/// Virtual RDNA 3.5 instruction prior to register allocation and `s_waitcnt` insertion.
#[derive(Clone, Debug)]
enum VInstr {
    Label(u32),
    Branch(u32),
    CBranchExecz(u32),
    Barrier,
    Endpgm,
    Sop1 { op: Sop1Op, d: VS, s0: VSrc },
    Sop2 { op: Sop2Op, d: VS, s0: VSrc, s1: VSrc },
    SLoad { width: MemWidth, d: VS, sbase: VS, offset: i32 },
    Vop1 { op: Vop1Op, d: VV, s0: VSrc },
    Vop2 { op: Vop2Op, d: VV, s0: VSrc, s1: VSrc, s2: Option<VSrc> },
    CvtF32F16High { d: VV, s0: VV },
    VFmaF32 { d: VV, s0: VSrc, s1: VSrc, s2: VSrc, neg: [bool; 3] },
    VMulU32 { high: bool, d: VV, s0: VSrc, s1: VSrc },
    VBfeU32 { d: VV, s0: VSrc, offset: VSrc, width: VSrc },
    VMbcntLo { d: VV },
    VCmp { cmp: Cmp, signed: bool, float: bool, d: VS, s0: VSrc, s1: VSrc },
    GlobalLoad { width: MemWidth, d: VV, vaddr: VV, saddr: VS, offset: i16 },
    GlobalStore { width: MemWidth, vaddr: VV, vdata: VV, saddr: VS, offset: i16 },
    DsLoadB32 { d: VV, vaddr: VV, offset: u16 },
    DsStoreB32 { vaddr: VV, vdata: VV, offset: u16 },
    DsSwizzleSwap { d: VV, vsrc: VV, swap: u8 },
    DsSwizzleQuad { d: VV, vsrc: VV, quad: [u8; 4] },
    PackPair { pair: VV, lo: VSrc, hi: VSrc },
    ExtractSub { d: VV, base: VV, sub: u8 },
    VBfeI32 { d: VV, s0: VSrc, offset: VSrc, width: VSrc },
    VBcntU32B32 { d: VV, s0: VSrc, s1: VSrc },
    VCmpF32Special { ordered: bool, d: VS, s0: VSrc, s1: VSrc },
    VDot4 { signed_a: bool, signed_b: bool, d: VV, s0: VSrc, s1: VSrc, s2: VSrc },
    GlobalAtomic { op: GlobalAtomicOp, d: VV, vaddr: VV, vdata: VV, saddr: VS, offset: i16 },
    DsAtomic { op: DsAtomicOp, d: VV, vaddr: VV, vdata: VV, vdata2: VV, offset: u16 },
    LdsParamLoad { d: VV, attr: u8, chan: u8, wait_vdst: u8 },
    VInterpP10F32 { d: VV, p: VV, attr: VV, j: VV, wait_exp: u8 },
    VInterpP2F32 { d: VV, p: VV, attr_hi: VV, p10: VV, wait_exp: u8 },
    Exp { target: ExpTarget, chans: [VV; 4], en: u8, done: bool },
}

#[derive(Clone, Debug)]
struct SwitchState {
    sel: VV,
    rem_exec: VS,
    default_lbl: u32,
    cases: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug)]
enum CtrlFrame {
    Selection {
        save: VS,
        t: u32,
        f: u32,
        merge: u32,
        /// Top-level `if (cond) return;` shortcut: cleared `exec_lo` directly.
        early_ret_only: bool,
    },
    Loop {
        save: VS,
        merge: u32,
    },
    Switch {
        idx: usize,
        save: VS,
        merge: u32,
    },
}

struct Lower {
    stage: ShaderStage,
    tys: BTreeMap<u32, Ty>,
    consts: BTreeMap<u32, u32>,
    consts64: BTreeMap<u32, u64>,
    bool_consts: BTreeMap<u32, bool>,
    const_composites: BTreeMap<u32, Vec<u32>>,
    decos: BTreeMap<u32, Decos>,
    member_offsets: BTreeMap<(u32, u32), u32>,
    vars: BTreeMap<u32, (u32, u32)>,
    vals: BTreeMap<u32, Val>,
    val_types: BTreeMap<u32, u32>,
    vec_float: BTreeSet<u32>,
    glsl: Option<u32>,
    local: [u32; 3],
    code: Vec<VInstr>,
    next_vv: u32,
    vv_widths: Vec<u8>,
    next_vs: u32,
    /// Fixed prologue SGPRs assigned for descriptor sets, buffer bases, images, push constants,
    /// and `gl_NumWorkGroups`.
    set_sgprs: BTreeMap<u32, SReg>,
    buf_sgprs: BTreeMap<(u32, u32), SReg>,
    img_sgprs: BTreeMap<u32, SReg>,
    push_sgprs: BTreeMap<u32, SReg>,
    num_groups_sgprs: BTreeMap<u32, SReg>,
    tgid_used: [bool; 3],
    tid_used: [bool; 3],
    tgid_sgprs: [Option<SReg>; 3],
    tid_vregs: [Option<VV>; 3],
    stage_in_vregs: BTreeMap<u8, VV>,
    fs_bary: Option<(VV, VV)>,
    vs_pos: [Option<VV>; 4],
    vs_outs: BTreeMap<u32, [Option<VV>; 4]>,
    fs_mrts: BTreeMap<u32, [Option<VV>; 4]>,
    input_locs: BTreeSet<u32>,
    output_locs: BTreeSet<u32>,
    uses_kill: bool,
    has_position: bool,
    push_bytes: u32,
    fvars: BTreeMap<u32, Vec<VV>>,
    depth: u32,
    shared: BTreeMap<u32, u32>,
    shared_bytes: u32,
    barriers: u32,
    array_len: BTreeMap<u32, u32>,
    signed_zeros: bool,
    no_contract: BTreeSet<u32>,
    exit_lbl: u32,
    pending_merge: Option<u32>,
    ctrl: Vec<CtrlFrame>,
    switches: Vec<SwitchState>,
    in_unrolled_loop: bool,
    /// Fixed SGPR allocation cursor (after `s[0:1]` root pointer & `tgid`).
    next_fixed_sgpr: u8,
    /// `(header_label, merge_label)` of active loops.
    loop_headers: BTreeMap<u32, u32>,
    /// Label id -> code index for branch/liveness passes.
    label_at: BTreeMap<u32, usize>,
    loop_spans: Vec<(usize, usize)>,
    open_loop_starts: Vec<(u32, usize)>,
    sel_spans: Vec<(usize, usize)>,
    open_sel_starts: Vec<(u32, usize)>,
}

impl Lower {
    fn new_vv(&mut self, width: u8) -> VV {
        let id = VV(self.next_vv);
        self.next_vv += 1;
        self.vv_widths.push(width);
        id
    }

    fn new_vs(&mut self) -> VS {
        let id = VS::Virt(self.next_vs);
        self.next_vs += 1;
        id
    }

    fn emit(&mut self, ins: VInstr) {
        self.code.push(ins);
    }

    fn get(&self, id: u32) -> Result<Val, Error> {
        if let Some(&k64) = self.consts64.get(&id) {
            return Ok(Val::K64(k64));
        }
        if let Some(&k) = self.consts.get(&id) {
            return Ok(Val::K(k));
        }
        if let Some(&b) = self.bool_consts.get(&id) {
            return Ok(Val::BoolConst(b));
        }
        if let Some(elems) = self.const_composites.get(&id) {
            if elems.len() <= 4 {
                return Err(Error::Shape("constant composite needs materialization"));
            }
        }
        self.vals.get(&id).copied().ok_or(Error::BadId(id))
    }

    fn get_or_materialize(&mut self, id: u32) -> Result<Val, Error> {
        if let Some(elems) = self.const_composites.get(&id).cloned() {
            if elems.len() <= 4 {
                let mut r = [VV(0); 4];
                for (k, &eid) in elems.iter().enumerate() {
                    let ev = self.get(eid)?;
                    r[k] = self.to_v(ev)?;
                }
                return Ok(Val::Vec { n: elems.len() as u8, r });
            }
        }
        self.get(id)
    }

    fn scalar32(&self, ty: u32) -> Result<(), Error> {
        match self.tys.get(&ty) {
            Some(Ty::Int { width: 32, .. }) | Some(Ty::Float { width: 32 }) => Ok(()),
            _ => Err(Error::Shape("only 32-bit scalars in buffers")),
        }
    }

    fn is_float(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Float { .. }))
    }

    fn is_64(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Int { width: 64 }))
    }

    fn to_u64(&mut self, v: Val) -> Result<(VV, VV), Error> {
        match v {
            Val::U64 { lo, hi } | Val::BdaPtr { lo, hi, .. } => Ok((lo, hi)),
            Val::K64(k) => {
                let lo = self.new_vv(1);
                let hi = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: lo, s0: VSrc::Imm(k as u32) });
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::Imm((k >> 32) as u32) });
                Ok((lo, hi))
            }
            Val::K(k) => {
                let lo = self.new_vv(1);
                let hi = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: lo, s0: VSrc::Imm(k) });
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::Imm(0) });
                Ok((lo, hi))
            }
            Val::V(vv) => {
                let hi = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::Imm(0) });
                Ok((vv, hi))
            }
            Val::S(s) => {
                let lo = self.new_vv(1);
                let hi = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: lo, s0: VSrc::S(s) });
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::Imm(0) });
                Ok((lo, hi))
            }
            _ => Err(Error::Shape("value is not 64-bit integer/pointer")),
        }
    }

    fn zero_vv(&mut self) -> VV {
        let z = self.new_vv(1);
        self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: z, s0: VSrc::Imm(0) });
        z
    }

    fn stage_in_vgpr(&mut self, reg: u8) -> VV {
        if let Some(&vv) = self.stage_in_vregs.get(&reg) {
            return vv;
        }
        let vv = self.new_vv(1);
        self.stage_in_vregs.insert(reg, vv);
        vv
    }

    fn bary(&mut self) -> (VV, VV) {
        if let Some(pair) = self.fs_bary {
            return pair;
        }
        let p = self.stage_in_vgpr(4);
        let j = self.stage_in_vgpr(5);
        self.fs_bary = Some((p, j));
        (p, j)
    }

    fn to_v(&mut self, v: Val) -> Result<VV, Error> {
        match v {
            Val::V(vv) => Ok(vv),
            Val::S(s) => {
                let d = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: VSrc::S(s) });
                Ok(d)
            }
            Val::K(k) => {
                let d = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: VSrc::Imm(k) });
                Ok(d)
            }
            Val::BoolConst(b) => {
                let d = self.new_vv(1);
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: VSrc::Imm(b as u32) });
                Ok(d)
            }
            Val::Cond(s) => {
                let d = self.new_vv(1);
                self.emit(VInstr::Vop2 {
                    op: Vop2Op::CndMaskB32,
                    d,
                    s0: VSrc::Imm(0),
                    s1: VSrc::Imm(1),
                    s2: Some(VSrc::S(s)),
                });
                Ok(d)
            }
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }

    fn to_vsrc(&self, v: Val) -> Result<VSrc, Error> {
        match v {
            Val::V(vv) => Ok(VSrc::V(vv)),
            Val::S(s) => Ok(VSrc::S(s)),
            Val::K(k) => Ok(VSrc::Imm(k)),
            Val::BoolConst(b) => Ok(VSrc::Imm(b as u32)),
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }

    fn to_cond(&mut self, v: Val) -> Result<VS, Error> {
        match v {
            Val::Cond(s) => Ok(s),
            Val::BoolConst(b) => {
                let d = self.new_vs();
                self.emit(VInstr::Sop1 {
                    op: Sop1Op::MovB32,
                    d,
                    s0: VSrc::Imm(if b { u32::MAX } else { 0 }),
                });
                Ok(d)
            }
            Val::K(k) => {
                let d = self.new_vs();
                self.emit(VInstr::Sop1 {
                    op: Sop1Op::MovB32,
                    d,
                    s0: VSrc::Imm(if k != 0 { u32::MAX } else { 0 }),
                });
                Ok(d)
            }
            Val::V(_) | Val::S(_) => {
                let d = self.new_vs();
                let s0 = self.to_vsrc(v)?;
                self.emit(VInstr::VCmp { cmp: Cmp::Ne, signed: false, float: false, d, s0, s1: VSrc::Imm(0) });
                Ok(d)
            }
            _ => Err(Error::Shape("expected boolean condition")),
        }
    }

    fn alloc_fixed_sgpr(&mut self, count: u8, align: u8) -> Result<SReg, Error> {
        let aligned = (self.next_fixed_sgpr + align - 1) & !(align - 1);
        if aligned + count > 96 {
            return Err(Error::Shape("too many fixed SGPRs"));
        }
        self.next_fixed_sgpr = aligned + count;
        Ok(SReg(aligned))
    }

    fn set_base(&mut self, set: u32) -> Result<SReg, Error> {
        if let Some(&s) = self.set_sgprs.get(&set) {
            return Ok(s);
        }
        if set == 0 || set > abi::ext::MAX_SETS {
            return Err(Error::Shape("descriptor set out of range"));
        }
        let s = self.alloc_fixed_sgpr(2, 2)?;
        self.set_sgprs.insert(set, s);
        Ok(s)
    }

    fn buf_base(&mut self, set: u32, binding: u32) -> Result<SReg, Error> {
        if set > 0 {
            let _ = self.set_base(set)?;
        }
        if let Some(&s) = self.buf_sgprs.get(&(set, binding)) {
            return Ok(s);
        }
        let s = self.alloc_fixed_sgpr(2, 2)?;
        self.buf_sgprs.insert((set, binding), s);
        Ok(s)
    }

    fn img_desc(&mut self, binding: u32) -> Result<SReg, Error> {
        if binding >= abi::ext::MAX_IMAGES {
            return Err(Error::Shape("image binding above 15"));
        }
        if let Some(&s) = self.img_sgprs.get(&binding) {
            return Ok(s);
        }
        let s = self.alloc_fixed_sgpr(4, 4)?;
        self.img_sgprs.insert(binding, s);
        Ok(s)
    }

    fn push_sgpr(&mut self, offset: u32) -> Result<SReg, Error> {
        if let Some(&s) = self.push_sgprs.get(&offset) {
            return Ok(s);
        }
        let s = self.alloc_fixed_sgpr(1, 1)?;
        self.push_sgprs.insert(offset, s);
        Ok(s)
    }

    fn num_groups_sgpr(&mut self, comp: u32) -> Result<SReg, Error> {
        if let Some(&s) = self.num_groups_sgprs.get(&comp) {
            return Ok(s);
        }
        let s = self.alloc_fixed_sgpr(1, 1)?;
        self.num_groups_sgprs.insert(comp, s);
        Ok(s)
    }

    fn tgid_val(&mut self, comp: u32) -> Result<VS, Error> {
        if comp > 2 {
            return Err(Error::Shape("built-in component"));
        }
        self.tgid_used[comp as usize] = true;
        if let Some(s) = self.tgid_sgprs[comp as usize] {
            return Ok(VS::Phys(s));
        }
        // Assigned lazily: we reserve virtual placeholder or remap after lowering.
        // Actually we know USER_SGPR = 2, and we fix exact SGPRs in prologue patching!
        // Use a dedicated virtual SGPR filled in prologue, OR reserve s2..s4 up front?
        // Using a dedicated VS::Virt initialized in prologue? No, hardware puts TGID
        // directly in s[2..4] without any copy if we reserve s2..s4!
        // Let's reserve `s2`, `s3`, `s4` by fixing `tgid_sgprs` at entry!
        // Wait: if we allocate TGID only for axes used, we patch `Phys(SReg)` after pass 2,
        // or simply reserve `s2..s4` only if used by mapping a fixed sentinel `SReg(200 + comp)`.
        Ok(VS::Phys(SReg(200 + comp as u8)))
    }

    fn tid_vv(&mut self, comp: u32) -> Result<VV, Error> {
        if comp > 2 {
            return Err(Error::Shape("built-in component"));
        }
        self.tid_used[comp as usize] = true;
        if let Some(vv) = self.tid_vregs[comp as usize] {
            return Ok(vv);
        }
        let vv = self.new_vv(1);
        self.tid_vregs[comp as usize] = Some(vv);
        Ok(vv)
    }

    fn builtin_comp(&mut self, kind: u32, comp: u32) -> Result<Val, Error> {
        if comp > 3 || (kind != builtin::FRAG_COORD && comp > 2) {
            return Err(Error::Shape("built-in component"));
        }
        match kind {
            builtin::LOCAL_INVOCATION_ID => Ok(Val::V(self.tid_vv(comp)?)),
            builtin::WORKGROUP_ID => Ok(Val::S(self.tgid_val(comp)?)),
            builtin::GLOBAL_INVOCATION_ID => {
                let tid = self.tid_vv(comp)?;
                let tgid = self.tgid_val(comp)?;
                let lx = self.local[comp as usize];
                let d = self.new_vv(1);
                if lx == 1 {
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: VSrc::S(tgid) });
                } else {
                    let prod = self.new_vv(1);
                    self.emit(VInstr::VMulU32 {
                        high: false,
                        d: prod,
                        s0: VSrc::S(tgid),
                        s1: VSrc::Imm(lx),
                    });
                    self.emit(VInstr::Vop2 {
                        op: Vop2Op::AddNcU32,
                        d,
                        s0: VSrc::V(prod),
                        s1: VSrc::V(tid),
                        s2: None,
                    });
                }
                Ok(Val::V(d))
            }
            builtin::NUM_WORKGROUPS => {
                let s = self.num_groups_sgpr(comp)?;
                Ok(Val::S(VS::Phys(s)))
            }
            builtin::SUBGROUP_LOCAL_INVOCATION_ID => {
                let d = self.new_vv(1);
                self.emit(VInstr::VMbcntLo { d });
                Ok(Val::V(d))
            }
            builtin::VERTEX_INDEX => {
                let vv = self.stage_in_vgpr(0);
                Ok(Val::V(vv))
            }
            builtin::INSTANCE_INDEX => {
                let vv = self.stage_in_vgpr(1);
                Ok(Val::V(vv))
            }
            builtin::FRAG_COORD => {
                if comp > 3 {
                    return Err(Error::Shape("FragCoord component"));
                }
                let vv = self.stage_in_vgpr(comp as u8);
                Ok(Val::V(vv))
            }
            _ => Err(Error::Shape("unsupported built-in")),
        }
    }

    fn shared_address(&mut self, base: u32, index: Opnd) -> (VV, u16) {
        match index {
            Opnd::K(k) => {
                let off = base + 4 * k;
                if off <= u16::MAX as u32 {
                    let z = self.new_vv(1);
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: z, s0: VSrc::Imm(0) });
                    (z, off as u16)
                } else {
                    let z = self.new_vv(1);
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: z, s0: VSrc::Imm(off) });
                    (z, 0)
                }
            }
            Opnd::V(r) => {
                let a = self.new_vv(1);
                self.emit(VInstr::Vop2 {
                    op: Vop2Op::LshlRevB32,
                    d: a,
                    s0: VSrc::Imm(2),
                    s1: VSrc::V(r),
                    s2: None,
                });
                if base <= u16::MAX as u32 {
                    (a, base as u16)
                } else {
                    let a2 = self.new_vv(1);
                    self.emit(VInstr::Vop2 {
                        op: Vop2Op::AddNcU32,
                        d: a2,
                        s0: VSrc::V(a),
                        s1: VSrc::Imm(base),
                        s2: None,
                    });
                    (a2, 0)
                }
            }
            Opnd::S(s) => {
                let a = self.new_vv(1);
                self.emit(VInstr::Vop2 {
                    op: Vop2Op::LshlRevB32,
                    d: a,
                    s0: VSrc::Imm(2),
                    s1: VSrc::S(s),
                    s2: None,
                });
                if base <= u16::MAX as u32 {
                    (a, base as u16)
                } else {
                    let a2 = self.new_vv(1);
                    self.emit(VInstr::Vop2 {
                        op: Vop2Op::AddNcU32,
                        d: a2,
                        s0: VSrc::V(a),
                        s1: VSrc::Imm(base),
                        s2: None,
                    });
                    (a2, 0)
                }
            }
        }
    }

    fn buf_address(&mut self, set: u32, binding: u32, index: Opnd, stride: u32, offset: u32) -> Result<(VV, VS, i16), Error> {
        let base_s = self.buf_base(set, binding)?;
        let saddr = VS::Phys(base_s);
        let fits_imm = |o: u64| o <= 4095;
        match index {
            Opnd::K(k) => {
                let total = (k as u64) * (stride as u64) + (offset as u64);
                let v = self.new_vv(1);
                if fits_imm(total) {
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: v, s0: VSrc::Imm(0) });
                    Ok((v, saddr, total as i16))
                } else {
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: v, s0: VSrc::Imm(total as u32) });
                    Ok((v, saddr, 0))
                }
            }
            Opnd::V(r) => {
                let byte_off = self.scale_stride(VSrc::V(r), stride);
                if fits_imm(offset as u64) {
                    Ok((byte_off, saddr, offset as i16))
                } else {
                    let sum = self.new_vv(1);
                    self.emit(VInstr::Vop2 {
                        op: Vop2Op::AddNcU32,
                        d: sum,
                        s0: VSrc::V(byte_off),
                        s1: VSrc::Imm(offset),
                        s2: None,
                    });
                    Ok((sum, saddr, 0))
                }
            }
            Opnd::S(s) => {
                let byte_off = self.scale_stride(VSrc::S(s), stride);
                if fits_imm(offset as u64) {
                    Ok((byte_off, saddr, offset as i16))
                } else {
                    let sum = self.new_vv(1);
                    self.emit(VInstr::Vop2 {
                        op: Vop2Op::AddNcU32,
                        d: sum,
                        s0: VSrc::V(byte_off),
                        s1: VSrc::Imm(offset),
                        s2: None,
                    });
                    Ok((sum, saddr, 0))
                }
            }
        }
    }

    fn scale_stride(&mut self, idx: VSrc, stride: u32) -> VV {
        let d = self.new_vv(1);
        if stride.is_power_of_two() && stride > 0 {
            let sh = stride.trailing_zeros();
            if sh == 0 {
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: idx });
            } else {
                self.emit(VInstr::Vop2 {
                    op: Vop2Op::LshlRevB32,
                    d,
                    s0: VSrc::Imm(sh),
                    s1: idx,
                    s2: None,
                });
            }
        } else {
            self.emit(VInstr::VMulU32 {
                high: false,
                d,
                s0: idx,
                s1: VSrc::Imm(stride),
            });
        }
        d
    }

    fn load_var(&mut self, var: u32, comp: u32) -> Result<Val, Error> {
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
        let mut out = [VV(0); 4];
        let pick: Vec<usize> = if comp == ALL {
            (0..regs.len()).collect()
        } else {
            vec![comp as usize]
        };
        for (k, &c) in pick.iter().enumerate() {
            let src = *regs.get(c).ok_or(Error::Shape("component"))?;
            let d = self.new_vv(1);
            self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: VSrc::V(src) });
            out[k] = d;
        }
        Ok(if pick.len() == 1 {
            Val::V(out[0])
        } else {
            Val::Vec { n: pick.len() as u8, r: out }
        })
    }

    fn store_var(&mut self, var: u32, comp: u32, v: Val) -> Result<(), Error> {
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
        match (comp, v) {
            (ALL, Val::Vec { n, r }) => {
                if n as usize != regs.len() {
                    return Err(Error::Shape("vector store size"));
                }
                for k in 0..n as usize {
                    self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: regs[k], s0: VSrc::V(r[k]) });
                }
            }
            (c, v) => {
                let c = if c == ALL { 0 } else { c as usize };
                let d = *regs.get(c).ok_or(Error::Shape("component"))?;
                let s0 = self.to_vsrc(v)?;
                self.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0 });
            }
        }
        Ok(())
    }
}

fn fold_int(opc: u16, x: u32, y: u32) -> Option<u32> {
    Some(match opc {
        op::I_ADD => x.wrapping_add(y),
        op::I_SUB => x.wrapping_sub(y),
        op::I_MUL => x.wrapping_mul(y),
        op::BITWISE_AND => x & y,
        op::BITWISE_OR => x | y,
        op::BITWISE_XOR => x ^ y,
        op::SHIFT_LEFT_LOGICAL if y < 32 => x << y,
        op::SHIFT_RIGHT_LOGICAL if y < 32 => x >> y,
        op::SHIFT_RIGHT_ARITHMETIC if y < 32 => ((x as i32) >> y) as u32,
        _ => return None,
    })
}

fn binop_int(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    if let (Val::K(a), Val::K(b)) = (x, y) {
        if let Some(k) = fold_int(opc, a, b) {
            return Ok(Val::K(k));
        }
    }
    let sx = l.to_vsrc(x)?;
    let sy = l.to_vsrc(y)?;
    let d = l.new_vv(1);
    match opc {
        op::I_ADD => l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d, s0: sx, s1: sy, s2: None }),
        op::I_SUB => l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d, s0: sx, s1: sy, s2: None }),
        op::I_MUL => l.emit(VInstr::VMulU32 { high: false, d, s0: sx, s1: sy }),
        op::BITWISE_AND => l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d, s0: sx, s1: sy, s2: None }),
        op::BITWISE_OR => l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d, s0: sx, s1: sy, s2: None }),
        op::BITWISE_XOR => l.emit(VInstr::Vop2 { op: Vop2Op::XorB32, d, s0: sx, s1: sy, s2: None }),
        // Note: RDNA shift ops are *rev(shift_amount, value)!
        op::SHIFT_LEFT_LOGICAL => {
            l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d, s0: sy, s1: sx, s2: None });
        }
        op::SHIFT_RIGHT_LOGICAL => {
            l.emit(VInstr::Vop2 { op: Vop2Op::LshrRevB32, d, s0: sy, s1: sx, s2: None });
        }
        op::SHIFT_RIGHT_ARITHMETIC => {
            l.emit(VInstr::Vop2 { op: Vop2Op::AshrRevI32, d, s0: sy, s1: sx, s2: None });
        }
        _ => return Err(Error::Unsupported(opc)),
    }
    Ok(Val::V(d))
}

fn udiv(l: &mut Lower, x: Val, y: Val, rem: bool) -> Result<Val, Error> {
    if let Val::K(k) = y {
        if k.is_power_of_two() && k > 0 {
            let sx = l.to_vsrc(x)?;
            let d = l.new_vv(1);
            if rem {
                l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d, s0: sx, s1: VSrc::Imm(k - 1), s2: None });
            } else if k == 1 {
                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0: sx });
            } else {
                l.emit(VInstr::Vop2 {
                    op: Vop2Op::LshrRevB32,
                    d,
                    s0: VSrc::Imm(k.trailing_zeros()),
                    s1: sx,
                    s2: None,
                });
            }
            return Ok(Val::V(d));
        }
    }
    let n = l.to_v(x)?;
    let dv = l.to_v(y)?;
    let f = l.new_vv(1);
    let rc = l.new_vv(1);
    let t = l.new_vv(1);
    let e = l.new_vv(1);
    // Guarantee f >= dv (in float32) by adding 1 ULP so rcp is strictly <= 1/dv.
    l.emit(VInstr::Vop1 { op: Vop1Op::CvtF32U32, d: f, s0: VSrc::V(dv) });
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: f, s0: VSrc::Imm(1), s1: VSrc::V(f), s2: None });
    l.emit(VInstr::Vop1 { op: Vop1Op::RcpF32, d: rc, s0: VSrc::V(f) });
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: t, s0: VSrc::Imm(0x0fff_fffe), s1: VSrc::V(rc), s2: None });
    l.emit(VInstr::Vop1 { op: Vop1Op::CvtU32F32, d: e, s0: VSrc::V(t) });

    let ne = l.new_vv(1);
    let m = l.new_vv(1);
    let h = l.new_vv(1);
    let e2 = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: ne, s0: VSrc::Imm(0), s1: VSrc::V(e), s2: None });
    l.emit(VInstr::VMulU32 { high: false, d: m, s0: VSrc::V(ne), s1: VSrc::V(dv) });
    l.emit(VInstr::VMulU32 { high: true, d: h, s0: VSrc::V(e), s1: VSrc::V(m) });
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: e2, s0: VSrc::V(e), s1: VSrc::V(h), s2: None });

    let q = l.new_vv(1);
    let qd = l.new_vv(1);
    let r = l.new_vv(1);
    l.emit(VInstr::VMulU32 { high: true, d: q, s0: VSrc::V(e2), s1: VSrc::V(n) });
    l.emit(VInstr::VMulU32 { high: false, d: qd, s0: VSrc::V(q), s1: VSrc::V(dv) });
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: r, s0: VSrc::V(n), s1: VSrc::V(qd), s2: None });

    let mut cur_q = q;
    let mut cur_r = r;
    for last in [false, true] {
        let p = l.new_vs();
        l.emit(VInstr::VCmp {
            cmp: Cmp::Ge,
            signed: false,
            float: false,
            d: p,
            s0: VSrc::V(cur_r),
            s1: VSrc::V(dv),
        });
        if !last || rem {
            let r_sub = l.new_vv(1);
            let r_next = l.new_vv(1);
            l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: r_sub, s0: VSrc::V(cur_r), s1: VSrc::V(dv), s2: None });
            l.emit(VInstr::Vop2 {
                op: Vop2Op::CndMaskB32,
                d: r_next,
                s0: VSrc::V(cur_r),
                s1: VSrc::V(r_sub),
                s2: Some(VSrc::S(p)),
            });
            cur_r = r_next;
        }
        if !rem {
            let q_inc = l.new_vv(1);
            let q_next = l.new_vv(1);
            l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: q_inc, s0: VSrc::Imm(1), s1: VSrc::V(cur_q), s2: None });
            l.emit(VInstr::Vop2 {
                op: Vop2Op::CndMaskB32,
                d: q_next,
                s0: VSrc::V(cur_q),
                s1: VSrc::V(q_inc),
                s2: Some(VSrc::S(p)),
            });
            cur_q = q_next;
        }
    }
    Ok(Val::V(if rem { cur_r } else { cur_q }))
}

fn add64(l: &mut Lower, alo: VV, ahi: VV, blo: VV, bhi: VV) -> (VV, VV) {
    let lo = l.new_vv(1);
    let hi = l.new_vv(1);
    let carry_p = l.new_vs();
    let carry_v = l.new_vv(1);
    l.emit(VInstr::Vop2 {
        op: Vop2Op::AddNcU32,
        d: lo,
        s0: VSrc::V(alo),
        s1: VSrc::V(blo),
        s2: None,
    });
    l.emit(VInstr::VCmp {
        cmp: Cmp::Lt,
        signed: false,
        float: false,
        d: carry_p,
        s0: VSrc::V(lo),
        s1: VSrc::V(alo),
    });
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: carry_v,
        s0: VSrc::Imm(0),
        s1: VSrc::Imm(1),
        s2: Some(VSrc::S(carry_p)),
    });
    // a_hi + b_hi + carry via two AddNcU32
    let t = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: t, s0: VSrc::V(ahi), s1: VSrc::V(bhi), s2: None });
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: hi, s0: VSrc::V(t), s1: VSrc::V(carry_v), s2: None });
    (lo, hi)
}

fn sub64(l: &mut Lower, alo: VV, ahi: VV, blo: VV, bhi: VV) -> (VV, VV) {
    let lo = l.new_vv(1);
    let hi = l.new_vv(1);
    let borrow_p = l.new_vs();
    let borrow_v = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: lo, s0: VSrc::V(alo), s1: VSrc::V(blo), s2: None });
    l.emit(VInstr::VCmp {
        cmp: Cmp::Lt,
        signed: false,
        float: false,
        d: borrow_p,
        s0: VSrc::V(alo),
        s1: VSrc::V(blo),
    });
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: borrow_v,
        s0: VSrc::Imm(0),
        s1: VSrc::Imm(1),
        s2: Some(VSrc::S(borrow_p)),
    });
    let t = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: t, s0: VSrc::V(ahi), s1: VSrc::V(bhi), s2: None });
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: hi, s0: VSrc::V(t), s1: VSrc::V(borrow_v), s2: None });
    (lo, hi)
}

fn abs32_with_sign(l: &mut Lower, x: Val) -> Result<(VV, VV, VS), Error> {
    let xv = l.to_v(x)?;
    let neg_x = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: neg_x, s0: VSrc::Imm(0), s1: VSrc::V(xv), s2: None });
    let is_neg = l.new_vs();
    l.emit(VInstr::VCmp { cmp: Cmp::Lt, signed: true, float: false, d: is_neg, s0: VSrc::V(xv), s1: VSrc::Imm(0) });
    let abs_x = l.new_vv(1);
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: abs_x,
        s0: VSrc::V(xv),
        s1: VSrc::V(neg_x),
        s2: Some(VSrc::S(is_neg)),
    });
    Ok((xv, abs_x, is_neg))
}

fn sdiv_mod_rem(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    if let (Val::K(a), Val::K(b)) = (x, y) {
        let (ai, bi) = (a as i32, b as i32);
        if bi != 0 {
            let r = match opc {
                op::S_DIV => ai.wrapping_div(bi) as u32,
                op::S_REM => ai.wrapping_rem(bi) as u32,
                op::S_MOD => {
                    let rem = ai.wrapping_rem(bi);
                    (if rem != 0 && ((rem ^ bi) < 0) { rem.wrapping_add(bi) } else { rem }) as u32
                }
                _ => unreachable!(),
            };
            return Ok(Val::K(r));
        }
    }
    let rem = opc != op::S_DIV;
    let (xv, ax, neg_x) = abs32_with_sign(l, x)?;
    let (yv, ay, neg_y) = abs32_with_sign(l, y)?;
    let mag_v = udiv(l, Val::V(ax), Val::V(ay), rem)?;
    let mag = l.to_v(mag_v)?;
    let neg_mag = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: neg_mag, s0: VSrc::Imm(0), s1: VSrc::V(mag), s2: None });
    let flip = if opc == op::S_DIV {
        let f = l.new_vs();
        l.emit(VInstr::Sop2 { op: Sop2Op::XorB32, d: f, s0: VSrc::S(neg_x), s1: VSrc::S(neg_y) });
        f
    } else {
        neg_x
    };
    let signed_res = l.new_vv(1);
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: signed_res,
        s0: VSrc::V(mag),
        s1: VSrc::V(neg_mag),
        s2: Some(VSrc::S(flip)),
    });
    if opc != op::S_MOD {
        let _ = (xv, yv);
        return Ok(Val::V(signed_res));
    }
    // SPIR-V OpSMod: if (rem != 0 && (rem ^ y) < 0) rem += y
    let sum_y = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: sum_y, s0: VSrc::V(signed_res), s1: VSrc::V(yv), s2: None });
    let nz = l.new_vs();
    l.emit(VInstr::VCmp { cmp: Cmp::Ne, signed: false, float: false, d: nz, s0: VSrc::V(signed_res), s1: VSrc::Imm(0) });
    let xr = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::XorB32, d: xr, s0: VSrc::V(signed_res), s1: VSrc::V(yv), s2: None });
    let opp = l.new_vs();
    l.emit(VInstr::VCmp { cmp: Cmp::Lt, signed: true, float: false, d: opp, s0: VSrc::V(xr), s1: VSrc::Imm(0) });
    let need_add = l.new_vs();
    l.emit(VInstr::Sop2 { op: Sop2Op::AndB32, d: need_add, s0: VSrc::S(nz), s1: VSrc::S(opp) });
    let out = l.new_vv(1);
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: out,
        s0: VSrc::V(signed_res),
        s1: VSrc::V(sum_y),
        s2: Some(VSrc::S(need_add)),
    });
    Ok(Val::V(out))
}

fn emit_bit_reverse32(l: &mut Lower, x: VV) -> VV {
    let mut v = x;
    for (mask, sh) in [
        (0x5555_5555u32, 1u32),
        (0x3333_3333u32, 2),
        (0x0f0f_0f0fu32, 4),
        (0x00ff_00ffu32, 8),
    ] {
        let hi_m = l.new_vv(1);
        let hi = l.new_vv(1);
        let lo_s = l.new_vv(1);
        let lo = l.new_vv(1);
        let comb = l.new_vv(1);
        l.emit(VInstr::Vop2 { op: Vop2Op::LshrRevB32, d: hi_m, s0: VSrc::Imm(sh), s1: VSrc::V(v), s2: None });
        l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: hi, s0: VSrc::Imm(mask), s1: VSrc::V(hi_m), s2: None });
        l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: lo_s, s0: VSrc::Imm(mask), s1: VSrc::V(v), s2: None });
        l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: lo, s0: VSrc::Imm(sh), s1: VSrc::V(lo_s), s2: None });
        l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d: comb, s0: VSrc::V(hi), s1: VSrc::V(lo), s2: None });
        v = comb;
    }
    let hi16 = l.new_vv(1);
    let lo16 = l.new_vv(1);
    let out = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::LshrRevB32, d: hi16, s0: VSrc::Imm(16), s1: VSrc::V(v), s2: None });
    l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: lo16, s0: VSrc::Imm(16), s1: VSrc::V(v), s2: None });
    l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d: out, s0: VSrc::V(hi16), s1: VSrc::V(lo16), s2: None });
    out
}

fn emit_deriv_f32(l: &mut Lower, x: VV, quad: [u8; 4], bit_mask: u32) -> VV {
    let other = l.new_vv(1);
    l.emit(VInstr::DsSwizzleQuad { d: other, vsrc: x, quad });
    let lane = l.new_vv(1);
    l.emit(VInstr::VMbcntLo { d: lane });
    let bit = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: bit, s0: VSrc::Imm(bit_mask), s1: VSrc::V(lane), s2: None });
    let is_hi = l.new_vs();
    l.emit(VInstr::VCmp { cmp: Cmp::Ne, signed: false, float: false, d: is_hi, s0: VSrc::V(bit), s1: VSrc::Imm(0) });
    let d_lo = l.new_vv(1);
    let d_hi = l.new_vv(1);
    let out = l.new_vv(1);
    l.emit(VInstr::Vop2 { op: Vop2Op::SubF32, d: d_lo, s0: VSrc::V(other), s1: VSrc::V(x), s2: None });
    l.emit(VInstr::Vop2 { op: Vop2Op::SubF32, d: d_hi, s0: VSrc::V(x), s1: VSrc::V(other), s2: None });
    l.emit(VInstr::Vop2 {
        op: Vop2Op::CndMaskB32,
        d: out,
        s0: VSrc::V(d_lo),
        s1: VSrc::V(d_hi),
        s2: Some(VSrc::S(is_hi)),
    });
    out
}

fn emit_clear_exec_all(l: &mut Lower, clear_until_switch: Option<usize>) {
    for (idx, frame) in l.ctrl.clone().into_iter().enumerate().rev() {
        match frame {
            CtrlFrame::Selection { save, early_ret_only: false, .. } => {
                l.emit(VInstr::Sop2 {
                    op: Sop2Op::AndNot1B32,
                    d: save,
                    s0: VSrc::S(save),
                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
            }
            CtrlFrame::Loop { save, .. } => {
                if clear_until_switch.is_none() {
                    l.emit(VInstr::Sop2 {
                        op: Sop2Op::AndNot1B32,
                        d: save,
                        s0: VSrc::S(save),
                        s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                    });
                }
            }
            CtrlFrame::Switch { idx: sw_idx, save, .. } => {
                if clear_until_switch == Some(idx) {
                    break;
                }
                let rem = l.switches[sw_idx].rem_exec;
                l.emit(VInstr::Sop2 {
                    op: Sop2Op::AndNot1B32,
                    d: rem,
                    s0: VSrc::S(rem),
                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
                l.emit(VInstr::Sop2 {
                    op: Sop2Op::AndNot1B32,
                    d: save,
                    s0: VSrc::S(save),
                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
            }
            _ => {}
        }
    }
    l.emit(VInstr::Sop1 {
        op: Sop1Op::MovB32,
        d: VS::Phys(SReg::EXEC_LO),
        s0: VSrc::Imm(0),
    });
}

fn binop_float(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    let zero = |v: Val| matches!(v, Val::K(0) | Val::K(0x8000_0000));
    let one = |v: Val| matches!(v, Val::K(0x3f80_0000));
    if !l.signed_zeros {
        match opc {
            op::F_ADD if zero(x) && matches!(y, Val::V(_) | Val::S(_)) => return Ok(y),
            op::F_ADD | op::F_SUB if zero(y) && matches!(x, Val::V(_) | Val::S(_)) => return Ok(x),
            _ => {}
        }
    }
    match opc {
        op::F_MUL if one(x) && matches!(y, Val::V(_) | Val::S(_)) => return Ok(y),
        op::F_MUL if one(y) && matches!(x, Val::V(_) | Val::S(_)) => return Ok(x),
        _ => {}
    }
    let sx = l.to_vsrc(x)?;
    let sy = l.to_vsrc(y)?;
    let d = l.new_vv(1);
    let op2 = match opc {
        op::F_ADD => Vop2Op::AddF32,
        op::F_SUB => Vop2Op::SubF32,
        op::F_MUL => Vop2Op::MulF32,
        _ => return Err(Error::Unsupported(opc)),
    };
    l.emit(VInstr::Vop2 { op: op2, d, s0: sx, s1: sy, s2: None });
    Ok(Val::V(d))
}

fn compare(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    let (cmp, signed, float) = match opc {
        op::I_EQUAL => (Cmp::Eq, false, false),
        op::I_NOT_EQUAL => (Cmp::Ne, false, false),
        op::U_LESS_THAN => (Cmp::Lt, false, false),
        op::S_LESS_THAN => (Cmp::Lt, true, false),
        op::U_LESS_THAN_EQUAL => (Cmp::Le, false, false),
        op::S_LESS_THAN_EQUAL => (Cmp::Le, true, false),
        op::U_GREATER_THAN => (Cmp::Gt, false, false),
        op::S_GREATER_THAN => (Cmp::Gt, true, false),
        op::U_GREATER_THAN_EQUAL => (Cmp::Ge, false, false),
        op::S_GREATER_THAN_EQUAL => (Cmp::Ge, true, false),
        op::F_ORD_LESS_THAN => (Cmp::Lt, false, true),
        op::F_ORD_EQUAL => (Cmp::Eq, false, true),
        op::F_ORD_LESS_THAN_EQUAL => (Cmp::Le, false, true),
        op::F_ORD_GREATER_THAN => (Cmp::Gt, false, true),
        op::F_ORD_NOT_EQUAL => (Cmp::Ne, false, true),
        op::F_ORD_GREATER_THAN_EQUAL => (Cmp::Ge, false, true),
        _ => return Err(Error::Unsupported(opc)),
    };
    let d = l.new_vs();
    let s0 = l.to_vsrc(x)?;
    let s1 = l.to_vsrc(y)?;
    l.emit(VInstr::VCmp { cmp, signed, float, d, s0, s1 });
    Ok(Val::Cond(d))
}

fn plan_unroll(l: &Lower, body: &[(u16, Vec<u32>)], headers: &BTreeMap<u32, u32>, at: usize) -> Option<(usize, u32, usize)> {
    let (o, a) = &body[at];
    if *o != op::LABEL {
        return None;
    }
    let merge = *headers.get(a.first()?)?;
    let end = (at + 1..body.len()).find(|&k| body[k].0 == op::LABEL && body[k].1.first() == Some(&merge))?;
    let range = &body[at + 1..end];
    let count = |want: u16| range.iter().filter(|(o, _)| *o == want).count();
    if count(op::LOOP_MERGE) != 1 || count(op::BRANCH_CONDITIONAL) != 1 {
        return None;
    }
    let refused = [op::SELECTION_MERGE, op::RETURN, op::RETURN_VALUE, op::FUNCTION_CALL, op::CONTROL_BARRIER];
    if range.iter().any(|(o, _)| refused.contains(o)) {
        return None;
    }
    let def = |id: u32| range.iter().find(|(o, a)| *o != op::STORE && *o != op::BRANCH_CONDITIONAL && a.get(1) == Some(&id));
    let load_of = |id: u32| match def(id) {
        Some((op::LOAD, a)) => a.get(2).copied(),
        _ => None,
    };
    let bc = range.iter().position(|(o, _)| *o == op::BRANCH_CONDITIONAL)?;
    let br = &range[bc].1;
    let label_after = |k: usize| range.get(k + 1).filter(|(o, _)| *o == op::LABEL).and_then(|(_, a)| a.first().copied());
    if br.get(2) != Some(&merge) || br.get(1).copied() != label_after(bc) {
        return None;
    }
    for (k, (o, b)) in range.iter().enumerate() {
        if *o == op::BRANCH && b.first().copied() != label_after(k) && !(b.first() == a.first() && k + 1 == range.len()) {
            return None;
        }
    }
    let (cmp, ca) = def(*br.first()?)?;
    let var = load_of(*ca.get(2)?)?;
    let limit = *l.consts.get(ca.get(3)?)?;
    let scalar = body.iter().any(|(o, a)| {
        *o == op::VARIABLE
            && a.get(1) == Some(&var)
            && a.get(2) == Some(&storage::FUNCTION)
            && match a.first().and_then(|t| l.tys.get(t)) {
                Some(Ty::Ptr { pointee }) => matches!(l.tys.get(pointee), Some(Ty::Int { width: 32, .. })),
                _ => false,
            }
    });
    if !scalar {
        return None;
    }
    let names_var = |(o, a): &(u16, Vec<u32>)| *o == op::ACCESS_CHAIN && a.get(2) == Some(&var);
    if range.iter().any(names_var) {
        return None;
    }
    let stores: Vec<(usize, &Vec<u32>)> =
        range.iter().enumerate().filter(|(_, (o, a))| *o == op::STORE && a.first() == Some(&var)).map(|(k, (_, a))| (k, a)).collect();
    let [(st_at, st)] = stores.as_slice() else { return None };
    if *st_at < bc {
        return None;
    }
    let (add, aa) = def(*st.get(1)?)?;
    let step = match *add {
        op::I_ADD if load_of(*aa.get(2)?) == Some(var) => *l.consts.get(aa.get(3)?)?,
        op::I_ADD if load_of(*aa.get(3)?) == Some(var) => *l.consts.get(aa.get(2)?)?,
        op::I_SUB if load_of(*aa.get(2)?) == Some(var) => l.consts.get(aa.get(3)?)?.wrapping_neg(),
        _ => return None,
    };
    if !matches!(body.get(at.checked_sub(1)?), Some((op::BRANCH, b)) if b.first() == a.first()) {
        return None;
    }
    let mut start = None;
    for k in (0..at).rev() {
        let (o, b) = &body[k];
        if *o == op::LABEL {
            break;
        }
        if *o == op::FUNCTION_CALL || (*o == op::ACCESS_CHAIN && b.get(2) == Some(&var)) {
            return None;
        }
        if *o == op::STORE && b.first() == Some(&var) {
            start = Some(*l.consts.get(b.get(1)?)?);
            break;
        }
    }
    let mut v = start?;
    let holds = |v: u32| match *cmp {
        op::U_LESS_THAN => Some(v < limit),
        op::U_LESS_THAN_EQUAL => Some(v <= limit),
        op::U_GREATER_THAN => Some(v > limit),
        op::U_GREATER_THAN_EQUAL => Some(v >= limit),
        op::S_LESS_THAN => Some((v as i32) < limit as i32),
        op::S_LESS_THAN_EQUAL => Some((v as i32) <= limit as i32),
        op::S_GREATER_THAN => Some((v as i32) > limit as i32),
        op::S_GREATER_THAN_EQUAL => Some((v as i32) >= limit as i32),
        op::I_NOT_EQUAL => Some(v != limit),
        _ => None,
    };
    let mut trips = 0u32;
    while holds(v)? {
        trips += 1;
        if trips > UNROLL_TRIPS || trips as usize * (end - at) > UNROLL_OPS {
            return None;
        }
        v = v.wrapping_add(step);
    }
    (trips > 0).then_some((end, trips, at + 1 + bc))
}

fn block_is_only_return(body: &[(u16, Vec<u32>)], label: u32) -> bool {
    let Some(pos) = body.iter().position(|(o, a)| *o == op::LABEL && a.first() == Some(&label)) else {
        return false;
    };
    matches!(body.get(pos + 1), Some((op::RETURN, _)))
}

fn emit_phi_copies_rdna(
    l: &mut Lower,
    copies: &[(u32, u32, u32)],
    phi_slots: &BTreeMap<u32, Val>,
) -> Result<(), Error> {
    let mut vals = Vec::with_capacity(copies.len());
    for &(phi_id, val_id, _) in copies {
        let Some(&dst) = phi_slots.get(&phi_id) else { continue };
        let src = l.get_or_materialize(val_id)?;
        vals.push((dst, src));
    }
    for (dst, src) in vals {
        match (dst, src) {
            (Val::V(d), other) => {
                let s0 = l.to_vsrc(other)?;
                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d, s0 });
            }
            (Val::Vec { n, r: dr }, Val::Vec { r: sr, .. }) => {
                for k in 0..n as usize {
                    l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: dr[k], s0: VSrc::V(sr[k]) });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn run_body(l: &mut Lower, funcs: &Funcs, body: &[(u16, Vec<u32>)], callee: bool) -> Result<Option<Val>, Error> {
    let order: Vec<u32> = body.iter().filter(|(o, _)| *o == op::LABEL).filter_map(|(_, a)| a.first().copied()).collect();
    let mut headers: BTreeMap<u32, u32> = BTreeMap::new();
    let mut cur_label = 0u32;
    let mut phi_in: BTreeMap<(u32, u32), Vec<(u32, u32, u32)>> = BTreeMap::new();
    let mut phi_slots: BTreeMap<u32, Val> = BTreeMap::new();
    for (o, a) in body {
        match *o {
            op::LABEL => cur_label = a.first().copied().unwrap_or(0),
            op::LOOP_MERGE => {
                let merge = a.first().copied().ok_or(Error::Truncated)?;
                headers.insert(cur_label, merge);
                l.loop_headers.insert(cur_label, merge);
            }
            op::PHI if a.len() >= 2 => {
                let (ty, id) = (a[0], a[1]);
                let slot = if let Some(Ty::Vector { n }) = l.tys.get(&ty).cloned() {
                    let mut r = [VV(0); 4];
                    for k in 0..(n as usize).min(4) {
                        r[k] = l.new_vv(1);
                    }
                    Val::Vec { n: n as u8, r }
                } else {
                    Val::V(l.new_vv(1))
                };
                phi_slots.insert(id, slot);
                l.vals.insert(id, slot);
                for pair in a[2..].chunks_exact(2) {
                    phi_in.entry((pair[1], cur_label)).or_default().push((id, pair[0], ty));
                }
            }
            _ => {}
        }
    }

    let mut label_no = Vec::with_capacity(body.len());
    let mut n = 0usize;
    for (o, _) in body {
        n += (*o == op::LABEL) as usize;
        label_no.push(n);
    }

    let mut seq: Vec<(usize, bool)> = Vec::with_capacity(body.len());
    let mut i = 0;
    while i < body.len() {
        if let Some((end, trips, test)) = plan_unroll(l, body, &headers, i) {
            for _ in 0..trips {
                seq.extend((i..end).map(|k| (k, true)));
            }
            seq.extend((i..=test).map(|k| (k, true)));
            i = end;
        } else {
            seq.push((i, false));
            i += 1;
        }
    }

    let mut state = RdnaBodyState {
        block: 0,
        cur_blk_lbl: 0,
        first_label: true,
    };
    let ctx = RdnaBodyCtx {
        order: &order,
        headers: &headers,
        phi_in: &phi_in,
        phi_slots: &phi_slots,
        label_no: &label_no,
        callee,
    };
    for &(at, unrolled) in &seq {
        if let RdnaStep::Return(val) = lower_rdna_op(l, funcs, body, &ctx, &mut state, at, unrolled)? {
            return Ok(val);
        }
    }
    Ok(None)
}

enum RdnaStep {
    Next,
    Return(Option<Val>),
}

struct RdnaBodyCtx<'a> {
    order: &'a [u32],
    headers: &'a BTreeMap<u32, u32>,
    phi_in: &'a BTreeMap<(u32, u32), Vec<(u32, u32, u32)>>,
    phi_slots: &'a BTreeMap<u32, Val>,
    label_no: &'a [usize],
    callee: bool,
}

struct RdnaBodyState {
    block: usize,
    cur_blk_lbl: u32,
    first_label: bool,
}

#[inline(never)]
fn lower_rdna_op(
    l: &mut Lower,
    funcs: &Funcs,
    body: &[(u16, Vec<u32>)],
    ctx: &RdnaBodyCtx<'_>,
    state: &mut RdnaBodyState,
    at: usize,
    unrolled: bool,
) -> Result<RdnaStep, Error> {
    if let Some(step) = lower_rdna_cfg_op(l, body, ctx, state, at, unrolled)? {
        return Ok(step);
    }
    let (opc, a) = &body[at];
    let opc = *opc;
    if lower_rdna_mem_op(l, opc, a)? {
        return Ok(RdnaStep::Next);
    }
    if lower_rdna_img_atom_vec_op(l, opc, a)? {
        return Ok(RdnaStep::Next);
    }
    lower_rdna_alu_op(l, funcs, opc, a)?;
    Ok(RdnaStep::Next)
}

#[inline(never)]
fn lower_rdna_cfg_op(
    l: &mut Lower,
    body: &[(u16, Vec<u32>)],
    ctx: &RdnaBodyCtx<'_>,
    state: &mut RdnaBodyState,
    at: usize,
    unrolled: bool,
) -> Result<Option<RdnaStep>, Error> {
    let RdnaBodyCtx { order, headers, phi_in, phi_slots, label_no, callee } = *ctx;
    let RdnaBodyState { block, cur_blk_lbl, first_label } = state;
    {
        let (opc, a) = &body[at];
        let opc = *opc;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        let next = order.get(*block).copied();
        if unrolled {
            match opc {
                op::LABEL => {
                    *cur_blk_lbl = a.first().copied().unwrap_or(0);
                    *block = label_no[at];
                    return Ok(Some(RdnaStep::Next));
                }
                op::LOOP_MERGE | op::BRANCH_CONDITIONAL | op::BRANCH => return Ok(Some(RdnaStep::Next)),
                _ => {}
            }
        }
        match opc {
            op::LABEL => {
                let id = arg(0)?;
                *cur_blk_lbl = id;
                *block = label_no[at];
                if *first_label {
                    *first_label = false;
                    return Ok(Some(RdnaStep::Next));
                }
                if callee {
                    return Err(Error::Shape("called function with branches"));
                }
                l.label_at.insert(id, l.code.len());
                l.emit(VInstr::Label(id));

                // Handle selection else / merge transitions at label entry.
                if let Some(CtrlFrame::Selection { save, t, f, merge, early_ret_only }) = l.ctrl.last().copied() {
                    if id == merge {
                        l.ctrl.pop();
                        if !early_ret_only {
                            l.emit(VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: VS::Phys(SReg::EXEC_LO),
                                s0: VSrc::S(save),
                            });
                            if let Some((_, start)) = l.open_sel_starts.pop() {
                                l.sel_spans.push((start, l.code.len().saturating_sub(1)));
                            }
                        }
                    } else if id == f && t != merge {
                        // Flip EXEC to the false arm: (old & cond) ^ old == old & !cond.
                        l.emit(VInstr::Sop2 {
                            op: Sop2Op::XorB32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                            s1: VSrc::S(save),
                        });
                        l.emit(VInstr::CBranchExecz(merge));
                    }
                }

                // Loop header / merge transitions.
                if let Some(&merge) = headers.get(&id) {
                    if !l.in_unrolled_loop {
                        let save = l.new_vs();
                        // Save EXEC before entering the loop; inserted right before the header label!
                        let lbl_pos = l.code.len() - 1;
                        l.code.insert(
                            lbl_pos,
                            VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: save,
                                s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                            },
                        );
                        l.label_at.insert(id, lbl_pos + 1);
                        l.open_loop_starts.push((merge, lbl_pos));
                        l.ctrl.push(CtrlFrame::Loop { save, merge });
                    }
                } else if let Some(CtrlFrame::Loop { save, merge, .. }) = l.ctrl.last().copied() {
                    if id == merge {
                        l.ctrl.pop();
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::MovB32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(save),
                        });
                        if let Some((_, start)) = l.open_loop_starts.pop() {
                            l.loop_spans.push((start, l.code.len().saturating_sub(1)));
                        }
                    }
                } else if let Some(CtrlFrame::Switch { idx, save, merge }) = l.ctrl.last().copied() {
                    if id == merge {
                        l.ctrl.pop();
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::MovB32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(save),
                        });
                        if let Some((_, start)) = l.open_sel_starts.pop() {
                            l.sel_spans.push((start, l.code.len().saturating_sub(1)));
                        }
                    } else {
                        let sw = l.switches[idx].clone();
                        let fall = l.new_vs();
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::MovB32,
                            d: fall,
                            s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                        });
                        if id == sw.default_lbl {
                            let taken = l.new_vs();
                            l.emit(VInstr::Sop2 {
                                op: Sop2Op::OrB32,
                                d: taken,
                                s0: VSrc::S(fall),
                                s1: VSrc::S(sw.rem_exec),
                            });
                            l.emit(VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: VS::Phys(SReg::EXEC_LO),
                                s0: VSrc::S(taken),
                            });
                            l.emit(VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: sw.rem_exec,
                                s0: VSrc::Imm(0),
                            });
                        } else if sw.cases.iter().any(|&(_, tgt)| tgt == id) {
                            l.emit(VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: VS::Phys(SReg::EXEC_LO),
                                s0: VSrc::S(sw.rem_exec),
                            });
                            let mut case_cond = l.new_vs();
                            l.emit(VInstr::Sop1 { op: Sop1Op::MovB32, d: case_cond, s0: VSrc::Imm(0) });
                            for &(val, tgt) in &sw.cases {
                                if tgt == id {
                                    let eq = l.new_vs();
                                    l.emit(VInstr::VCmp {
                                        cmp: Cmp::Eq,
                                        signed: false,
                                        float: false,
                                        d: eq,
                                        s0: VSrc::V(sw.sel),
                                        s1: VSrc::Imm(val),
                                    });
                                    let next_c = l.new_vs();
                                    l.emit(VInstr::Sop2 {
                                        op: Sop2Op::OrB32,
                                        d: next_c,
                                        s0: VSrc::S(case_cond),
                                        s1: VSrc::S(eq),
                                    });
                                    case_cond = next_c;
                                }
                            }
                            let act = l.new_vs();
                            l.emit(VInstr::Sop2 {
                                op: Sop2Op::AndB32,
                                d: act,
                                s0: VSrc::S(sw.rem_exec),
                                s1: VSrc::S(case_cond),
                            });
                            let combined = l.new_vs();
                            l.emit(VInstr::Sop2 {
                                op: Sop2Op::OrB32,
                                d: combined,
                                s0: VSrc::S(fall),
                                s1: VSrc::S(act),
                            });
                            l.emit(VInstr::Sop1 {
                                op: Sop1Op::MovB32,
                                d: VS::Phys(SReg::EXEC_LO),
                                s0: VSrc::S(combined),
                            });
                            l.emit(VInstr::Sop2 {
                                op: Sop2Op::AndNot1B32,
                                d: sw.rem_exec,
                                s0: VSrc::S(sw.rem_exec),
                                s1: VSrc::S(case_cond),
                            });
                        }
                        if let Some(next_lbl) = order.get(*block).copied() {
                            l.emit(VInstr::CBranchExecz(next_lbl));
                        }
                    }
                }
            }
            op::LOOP_MERGE => {}
            op::SELECTION_MERGE => {
                l.pending_merge = Some(arg(0)?);
            }
            op::PHI => {}
            op::BRANCH_CONDITIONAL => {
                let cond_v = l.get(arg(0)?)?;
                let cond = l.to_cond(cond_v)?;
                let (t, f) = (arg(1)?, arg(2)?);
                if let Some(merge) = l.pending_merge.take() {
                    if t == merge {
                        if let Some(copies) = phi_in.get(&(*cur_blk_lbl, merge)) {
                            emit_phi_copies_rdna(l, copies, &phi_slots)?;
                        }
                    } else if f == merge {
                        if let Some(copies) = phi_in.get(&(*cur_blk_lbl, merge)) {
                            emit_phi_copies_rdna(l, copies, &phi_slots)?;
                        }
                    }
                    if t != merge && f == merge && l.ctrl.is_empty() && block_is_only_return(body, t) {
                        // Top-level `if (cond) return;` -> mask returning lanes out of EXEC.
                        l.emit(VInstr::Sop2 {
                            op: Sop2Op::AndNot1B32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                            s1: VSrc::S(cond),
                        });
                        l.emit(VInstr::CBranchExecz(l.exit_lbl));
                        l.ctrl.push(CtrlFrame::Selection {
                            save: VS::Phys(SReg::NULL),
                            t,
                            f,
                            merge,
                            early_ret_only: true,
                        });
                    } else if t != merge {
                        let save = l.new_vs();
                        l.open_sel_starts.push((merge, l.code.len()));
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::AndSaveExecB32,
                            d: save,
                            s0: VSrc::S(cond),
                        });
                        let skip_t = if f != merge { f } else { merge };
                        l.emit(VInstr::CBranchExecz(skip_t));
                        l.ctrl.push(CtrlFrame::Selection {
                            save,
                            t,
                            f,
                            merge,
                            early_ret_only: false,
                        });
                    } else if f != merge {
                        let inv = l.new_vs();
                        let save = l.new_vs();
                        l.open_sel_starts.push((merge, l.code.len()));
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::NotB32,
                            d: inv,
                            s0: VSrc::S(cond),
                        });
                        l.emit(VInstr::Sop1 {
                            op: Sop1Op::AndSaveExecB32,
                            d: save,
                            s0: VSrc::S(inv),
                        });
                        l.emit(VInstr::CBranchExecz(merge));
                        l.ctrl.push(CtrlFrame::Selection {
                            save,
                            t,
                            f,
                            merge,
                            early_ret_only: false,
                        });
                    } else {
                        l.ctrl.push(CtrlFrame::Selection {
                            save: VS::Phys(SReg::NULL),
                            t,
                            f,
                            merge,
                            early_ret_only: true,
                        });
                    }
                } else {
                    // Loop exit test: stay in loop for lanes where branch goes into loop,
                    // exit to merge when no lanes remain.
                    let Some(CtrlFrame::Loop { merge, .. }) = l.ctrl.iter().rev().find(|c| matches!(c, CtrlFrame::Loop { .. })).copied() else {
                        return Err(Error::Shape("unstructured conditional branch"));
                    };
                    if f == merge {
                        l.emit(VInstr::Sop2 {
                            op: Sop2Op::AndB32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                            s1: VSrc::S(cond),
                        });
                        l.emit(VInstr::CBranchExecz(merge));
                        if Some(t) != next {
                            l.emit(VInstr::Branch(t));
                        }
                    } else if t == merge {
                        l.emit(VInstr::Sop2 {
                            op: Sop2Op::AndNot1B32,
                            d: VS::Phys(SReg::EXEC_LO),
                            s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                            s1: VSrc::S(cond),
                        });
                        l.emit(VInstr::CBranchExecz(merge));
                        if Some(f) != next {
                            l.emit(VInstr::Branch(f));
                        }
                    } else {
                        return Err(Error::Shape("unsupported loop branch target"));
                    }
                }
            }
            op::BRANCH => {
                let target = arg(0)?;
                if let Some(copies) = phi_in.get(&(*cur_blk_lbl, target)) {
                    emit_phi_copies_rdna(l, copies, &phi_slots)?;
                }
                // Selection arm ends with `OpBranch merge`; fall through into else/merge.
                let is_sel_end = matches!(l.ctrl.last(), Some(CtrlFrame::Selection { merge, .. }) if *merge == target);
                let switch_pos = l.ctrl.iter().rposition(|f| matches!(f, CtrlFrame::Switch { merge, .. } if *merge == target));
                if let Some(sw_pos) = switch_pos {
                    emit_clear_exec_all(l, Some(sw_pos));
                    if sw_pos + 1 == l.ctrl.len() {
                        if let Some(next_lbl) = next {
                            if next_lbl != target {
                                l.emit(VInstr::Branch(next_lbl));
                            }
                        }
                    }
                } else if !is_sel_end && Some(target) != next {
                    l.emit(VInstr::Branch(target));
                }
            }
            op::SWITCH => {
                let sel_v = l.get(arg(0)?)?;
                let sel = l.to_v(sel_v)?;
                let default_lbl = arg(1)?;
                let merge = l.pending_merge.take().ok_or(Error::Shape("OpSwitch without SelectionMerge"))?;
                let mut cases = Vec::new();
                for pair in a[2..].chunks_exact(2) {
                    cases.push((pair[0], pair[1]));
                }
                let save = l.new_vs();
                let rem_exec = l.new_vs();
                l.open_sel_starts.push((merge, l.code.len()));
                l.emit(VInstr::Sop1 {
                    op: Sop1Op::MovB32,
                    d: save,
                    s0: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
                l.emit(VInstr::Sop1 {
                    op: Sop1Op::MovB32,
                    d: rem_exec,
                    s0: VSrc::S(save),
                });
                l.emit(VInstr::Sop1 {
                    op: Sop1Op::MovB32,
                    d: VS::Phys(SReg::EXEC_LO),
                    s0: VSrc::Imm(0),
                });
                let idx = l.switches.len();
                l.switches.push(SwitchState { sel, rem_exec, default_lbl, cases });
                l.ctrl.push(CtrlFrame::Switch { idx, save, merge });
            }
            op::KILL | op::TERMINATE_INVOCATION | op::DEMOTE_TO_HELPER_INVOCATION => {
                l.uses_kill = true;
                emit_clear_exec_all(l, None);
                if l.ctrl.is_empty() {
                    l.emit(VInstr::Branch(l.exit_lbl));
                }
            }
            op::RETURN if callee => return Ok(Some(RdnaStep::Return(None))),
            op::RETURN_VALUE => {
                if !callee {
                    return Err(Error::Shape("OpReturnValue in entry point"));
                }
                return Ok(Some(RdnaStep::Return(Some(l.get(arg(0)?)?))));
            }
            op::RETURN => {
                if let Some(CtrlFrame::Selection { early_ret_only: true, merge, .. }) = l.ctrl.last().copied() {
                    // Already masked out in `BRANCH_CONDITIONAL`; jump over any remaining blocks.
                    let _ = merge;
                } else if l.ctrl.is_empty() {
                    if next.is_some() {
                        l.emit(VInstr::Branch(l.exit_lbl));
                    }
                } else {
                    // Clear returning lanes from all enclosing saved EXEC masks, then zero EXEC.
                    for frame in l.ctrl.clone() {
                        let save = match frame {
                            CtrlFrame::Selection { save, early_ret_only: false, .. } => save,
                            CtrlFrame::Loop { save, .. } => save,
                            CtrlFrame::Switch { idx, save, .. } => {
                                let rem = l.switches[idx].rem_exec;
                                l.emit(VInstr::Sop2 {
                                    op: Sop2Op::AndNot1B32,
                                    d: rem,
                                    s0: VSrc::S(rem),
                                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                                });
                                save
                            }
                            _ => continue,
                        };
                        l.emit(VInstr::Sop2 {
                            op: Sop2Op::AndNot1B32,
                            d: save,
                            s0: VSrc::S(save),
                            s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                        });
                    }
                    l.emit(VInstr::Sop1 {
                        op: Sop1Op::MovB32,
                        d: VS::Phys(SReg::EXEC_LO),
                        s0: VSrc::Imm(0),
                    });
                }
            }
            op::CONTROL_BARRIER => {
                l.emit(VInstr::Barrier);
                l.barriers = 1;
            }
            op::GROUP_NON_UNIFORM_ELECT => {
                let d = l.new_vs();
                let lane = l.new_vv(1);
                l.emit(VInstr::VMbcntLo { d: lane });
                l.emit(VInstr::VCmp { cmp: Cmp::Eq, signed: false, float: false, d, s0: VSrc::V(lane), s1: VSrc::Imm(0) });
                l.vals.insert(arg(1)?, Val::Cond(d));
            }
            op::GROUP_NON_UNIFORM_ALL | op::GROUP_NON_UNIFORM_ANY => {
                let cv = l.get(arg(3)?)?;
                let cond = l.to_cond(cv)?;
                let masked = l.new_vs();
                l.emit(VInstr::Sop2 {
                    op: Sop2Op::AndB32,
                    d: masked,
                    s0: VSrc::S(cond),
                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
                let res = l.new_vs();
                if opc == op::GROUP_NON_UNIFORM_ALL {
                    // All active lanes true iff (cond & exec) == exec -> check via xor == 0
                    let diff = l.new_vs();
                    l.emit(VInstr::Sop2 {
                        op: Sop2Op::XorB32,
                        d: diff,
                        s0: VSrc::S(masked),
                        s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                    });
                    l.emit(VInstr::VCmp { cmp: Cmp::Eq, signed: false, float: false, d: res, s0: VSrc::S(diff), s1: VSrc::Imm(0) });
                } else {
                    l.emit(VInstr::VCmp { cmp: Cmp::Ne, signed: false, float: false, d: res, s0: VSrc::S(masked), s1: VSrc::Imm(0) });
                }
                l.vals.insert(arg(1)?, Val::Cond(res));
            }
            op::GROUP_NON_UNIFORM_BALLOT => {
                let cv = l.get(arg(3)?)?;
                let pred = l.to_cond(cv)?;
                let masked = l.new_vs();
                l.emit(VInstr::Sop2 {
                    op: Sop2Op::AndB32,
                    d: masked,
                    s0: VSrc::S(pred),
                    s1: VSrc::S(VS::Phys(SReg::EXEC_LO)),
                });
                let b0 = l.new_vv(1);
                let z = l.zero_vv();
                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: b0, s0: VSrc::S(masked) });
                l.vals.insert(arg(1)?, Val::Vec { n: 4, r: [b0, z, z, z] });
            }
            op::GROUP_NON_UNIFORM_I_ADD | op::GROUP_NON_UNIFORM_F_ADD
            | op::GROUP_NON_UNIFORM_S_MIN | op::GROUP_NON_UNIFORM_U_MIN | op::GROUP_NON_UNIFORM_F_MIN
            | op::GROUP_NON_UNIFORM_S_MAX | op::GROUP_NON_UNIFORM_U_MAX | op::GROUP_NON_UNIFORM_F_MAX
            | op::GROUP_NON_UNIFORM_BITWISE_AND | op::GROUP_NON_UNIFORM_BITWISE_OR
            | op::GROUP_NON_UNIFORM_BITWISE_XOR => {
                let (scope, group) = (l.consts.get(&arg(2)?).copied(), arg(3)?);
                if scope != Some(3) || group != 0 {
                    return Err(Error::Shape("subgroup op (only subgroup scope, reduce)"));
                }
                if l.local.iter().product::<u32>() % 32 != 0 {
                    return Err(Error::Shape("subgroup reduce needs whole 32-lane waves"));
                }
                let x = l.get(arg(4)?)?;
                let mut v = l.to_v(x)?;
                for swap in [16u8, 8, 4, 2, 1] {
                    let t = l.new_vv(1);
                    l.emit(VInstr::DsSwizzleSwap { d: t, vsrc: v, swap });
                    let out = l.new_vv(1);
                    match opc {
                        op::GROUP_NON_UNIFORM_F_ADD => l.emit(VInstr::Vop2 { op: Vop2Op::AddF32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_F_MIN => l.emit(VInstr::Vop2 { op: Vop2Op::MinF32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_F_MAX => l.emit(VInstr::Vop2 { op: Vop2Op::MaxF32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_I_ADD => l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_BITWISE_AND => l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_BITWISE_OR => l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        op::GROUP_NON_UNIFORM_BITWISE_XOR => l.emit(VInstr::Vop2 { op: Vop2Op::XorB32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: None }),
                        _ => {
                            let (cmp, signed) = match opc {
                                op::GROUP_NON_UNIFORM_S_MIN => (Cmp::Lt, true),
                                op::GROUP_NON_UNIFORM_U_MIN => (Cmp::Lt, false),
                                op::GROUP_NON_UNIFORM_S_MAX => (Cmp::Gt, true),
                                _ => (Cmp::Gt, false),
                            };
                            let p = l.new_vs();
                            l.emit(VInstr::VCmp { cmp, signed, float: false, d: p, s0: VSrc::V(t), s1: VSrc::V(v) });
                            l.emit(VInstr::Vop2 { op: Vop2Op::CndMaskB32, d: out, s0: VSrc::V(v), s1: VSrc::V(t), s2: Some(VSrc::S(p)) });
                        }
                    }
                    v = out;
                }
                l.vals.insert(arg(1)?, Val::V(v));
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(RdnaStep::Next))
}

#[inline(never)]
fn lower_rdna_mem_op(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    match opc {
        op::LOAD => lower_rdna_load(l, a)?,
        op::STORE => lower_rdna_store(l, a)?,
        op::COPY_MEMORY => lower_rdna_copy_memory(l, a)?,
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN => {
            lower_rdna_access_chain(l, opc, a)?
        }
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn lower_rdna_load(l: &mut Lower, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    if true {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let v = match l.get(ptr)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        if l.is_64(ty) {
                            let pair = l.new_vv(2);
                            l.emit(VInstr::GlobalLoad { width: MemWidth::B64, d: pair, vaddr, saddr, offset: off });
                            let lo = l.new_vv(1);
                            let hi = l.new_vv(1);
                            l.emit(VInstr::ExtractSub { d: lo, base: pair, sub: 0 });
                            l.emit(VInstr::ExtractSub { d: hi, base: pair, sub: 1 });
                            Val::U64 { lo, hi }
                        } else {
                            l.scalar32(ty)?;
                            let d = l.new_vv(1);
                            l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d, vaddr, saddr, offset: off });
                            Val::V(d)
                        }
                    }
                    Val::BdaPtr { lo, hi, stride, offset } => {
                        let _ = stride;
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        if l.is_64(ty) {
                            let dpair = l.new_vv(2);
                            l.emit(VInstr::GlobalLoad {
                                width: MemWidth::B64,
                                d: dpair,
                                vaddr: pair_addr,
                                saddr: VS::Phys(SReg::NULL),
                                offset: 0,
                            });
                            let rlo = l.new_vv(1);
                            let rhi = l.new_vv(1);
                            l.emit(VInstr::ExtractSub { d: rlo, base: dpair, sub: 0 });
                            l.emit(VInstr::ExtractSub { d: rhi, base: dpair, sub: 1 });
                            Val::U64 { lo: rlo, hi: rhi }
                        } else {
                            let d = l.new_vv(1);
                            l.emit(VInstr::GlobalLoad {
                                width: MemWidth::B32,
                                d,
                                vaddr: pair_addr,
                                saddr: VS::Phys(SReg::NULL),
                                offset: 0,
                            });
                            Val::V(d)
                        }
                    }
                    Val::PushPtr { offset } => {
                        if let Some(Ty::Vector { n }) = l.tys.get(&ty).cloned() {
                            if n == 0 || n > 4 {
                                return Err(Error::Shape("push vector length > 4"));
                            }
                            if offset + n * 4 > abi::PUSH_MAX {
                                return Err(Error::Shape("push constants above 128 bytes"));
                            }
                            l.push_bytes = l.push_bytes.max(offset + n * 4);
                            let mut r = [VV(0); 4];
                            for k in 0..n {
                                let s = l.push_sgpr(offset + k * 4)?;
                                let v = l.new_vv(1);
                                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: v, s0: VSrc::S(VS::Phys(s)) });
                                r[k as usize] = v;
                            }
                            Val::Vec { n: n as u8, r }
                        } else if l.is_64(ty) {
                            if offset + 8 > abi::PUSH_MAX {
                                return Err(Error::Shape("push constants above 128 bytes"));
                            }
                            l.push_bytes = l.push_bytes.max(offset + 8);
                            let slo = l.push_sgpr(offset)?;
                            let shi = l.push_sgpr(offset + 4)?;
                            let lo = l.new_vv(1);
                            let hi = l.new_vv(1);
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: lo, s0: VSrc::S(VS::Phys(slo)) });
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::S(VS::Phys(shi)) });
                            Val::U64 { lo, hi }
                        } else {
                            l.scalar32(ty)?;
                            if offset + 4 > abi::PUSH_MAX {
                                return Err(Error::Shape("push constants above 128 bytes"));
                            }
                            l.push_bytes = l.push_bytes.max(offset + 4);
                            let s = l.push_sgpr(offset)?;
                            Val::S(VS::Phys(s))
                        }
                    }
                    Val::BuiltinPtr { kind: builtin::SUBGROUP_LOCAL_INVOCATION_ID } => {
                        l.builtin_comp(builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)?
                    }
                    Val::BuiltinPtr { kind: builtin::VERTEX_INDEX } => {
                        l.builtin_comp(builtin::VERTEX_INDEX, 0)?
                    }
                    Val::BuiltinPtr { kind: builtin::INSTANCE_INDEX } => {
                        l.builtin_comp(builtin::INSTANCE_INDEX, 0)?
                    }
                    Val::BuiltinPtr { kind: builtin::FRAG_COORD } => {
                        let mut r = [VV(0); 4];
                        for c in 0..4 {
                            r[c] = l.stage_in_vgpr(c as u8);
                        }
                        Val::Vec { n: 4, r }
                    }
                    Val::BuiltinPtr { kind } => Val::BuiltinVec { kind },
                    Val::StageInPtr { loc, comp } => {
                        let comps = if comp == ALL {
                            match l.tys.get(&ty) {
                                Some(Ty::Vector { n }) => *n,
                                _ => 1,
                            }
                        } else {
                            1
                        };
                        let read_comp = |l: &mut Lower, c: u32| -> VV {
                            if l.stage == ShaderStage::Fragment {
                                let (p, j) = l.bary();
                                let attr = l.new_vv(1);
                                let p10 = l.new_vv(1);
                                let out = l.new_vv(1);
                                l.emit(VInstr::LdsParamLoad {
                                    d: attr,
                                    attr: loc as u8,
                                    chan: c as u8,
                                    wait_vdst: 0,
                                });
                                l.emit(VInstr::VInterpP10F32 { d: p10, p, attr, j, wait_exp: 0 });
                                l.emit(VInstr::VInterpP2F32 { d: out, p, attr_hi: attr, p10, wait_exp: 0 });
                                out
                            } else {
                                l.stage_in_vgpr((2 + loc * 4 + c) as u8)
                            }
                        };
                        if comp == ALL && comps > 1 {
                            let mut r = [VV(0); 4];
                            for c in 0..comps.min(4) {
                                r[c as usize] = read_comp(l, c);
                            }
                            Val::Vec { n: comps.min(4) as u8, r }
                        } else {
                            let c = if comp == ALL { 0 } else { comp };
                            Val::V(read_comp(l, c))
                        }
                    }
                    Val::ImageVar(b) => Val::ImageVar(b),
                    Val::SamplerVar(b) => Val::SamplerVar(b),
                    Val::SharedPtr { base, index } => {
                        let (vaddr, off) = l.shared_address(base, index);
                        let d = l.new_vv(1);
                        l.emit(VInstr::DsLoadB32 { d, vaddr, offset: off });
                        Val::V(d)
                    }
                    Val::BuiltinCompPtr { kind, comp } => l.builtin_comp(kind, comp)?,
                    Val::VarPtr { var, comp } => l.load_var(var, comp)?,
                    _ => return Err(Error::Shape("load")),
                };
                l.vals.insert(id, v);
    }
    Ok(())
}

#[inline(never)]
fn lower_rdna_store(l: &mut Lower, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    if true {
                let (ptr, obj) = (arg(0)?, arg(1)?);
                match l.get(ptr)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let v = l.get(obj)?;
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        if matches!(v, Val::U64 { .. } | Val::K64(_) | Val::BdaPtr { .. }) {
                            let (lo, hi) = l.to_u64(v)?;
                            let dpair = l.new_vv(2);
                            l.emit(VInstr::PackPair { pair: dpair, lo: VSrc::V(lo), hi: VSrc::V(hi) });
                            l.emit(VInstr::GlobalStore { width: MemWidth::B64, vaddr, vdata: dpair, saddr, offset: off });
                        } else {
                            let vdata = l.to_v(v)?;
                            l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr, vdata, saddr, offset: off });
                        }
                    }
                    Val::BdaPtr { lo, hi, stride: _, offset } => {
                        let v = l.get(obj)?;
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        if matches!(v, Val::U64 { .. } | Val::K64(_) | Val::BdaPtr { .. }) {
                            let (dlo, dhi) = l.to_u64(v)?;
                            let dpair = l.new_vv(2);
                            l.emit(VInstr::PackPair { pair: dpair, lo: VSrc::V(dlo), hi: VSrc::V(dhi) });
                            l.emit(VInstr::GlobalStore {
                                width: MemWidth::B64,
                                vaddr: pair_addr,
                                vdata: dpair,
                                saddr: VS::Phys(SReg::NULL),
                                offset: 0,
                            });
                        } else {
                            let vdata = l.to_v(v)?;
                            l.emit(VInstr::GlobalStore {
                                width: MemWidth::B32,
                                vaddr: pair_addr,
                                vdata,
                                saddr: VS::Phys(SReg::NULL),
                                offset: 0,
                            });
                        }
                    }
                    Val::StageOutPtr { is_pos, loc, comp } => {
                        let val = l.get_or_materialize(obj)?;
                        let alloc_slot = |l: &mut Lower, k: usize| -> VV {
                            let existing = if is_pos {
                                l.has_position = true;
                                l.vs_pos[k]
                            } else {
                                l.output_locs.insert(loc);
                                if l.stage == ShaderStage::Vertex {
                                    l.vs_outs.get(&loc).and_then(|s| s[k])
                                } else {
                                    l.fs_mrts.get(&loc).and_then(|s| s[k])
                                }
                            };
                            if let Some(v) = existing {
                                return v;
                            }
                            let v = l.new_vv(1);
                            if is_pos {
                                l.vs_pos[k] = Some(v);
                            } else if l.stage == ShaderStage::Vertex {
                                l.vs_outs.entry(loc).or_insert([None; 4])[k] = Some(v);
                            } else {
                                l.fs_mrts.entry(loc).or_insert([None; 4])[k] = Some(v);
                            }
                            v
                        };
                        match (comp, val) {
                            (ALL, Val::Vec { n, r }) => {
                                for k in 0..(n as usize).min(4) {
                                    let dst = alloc_slot(l, k);
                                    l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: dst, s0: VSrc::V(r[k]) });
                                }
                            }
                            (c, v) => {
                                let c = if c == ALL { 0 } else { c as usize };
                                let s0 = l.to_vsrc(v)?;
                                let dst = alloc_slot(l, c);
                                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: dst, s0 });
                            }
                        }
                    }
                    Val::VarPtr { var, comp } => {
                        let v = l.get_or_materialize(obj)?;
                        l.store_var(var, comp, v)?;
                    }
                    Val::SharedPtr { base, index } => {
                        let v = l.get(obj)?;
                        let vdata = l.to_v(v)?;
                        let (vaddr, off) = l.shared_address(base, index);
                        l.emit(VInstr::DsStoreB32 { vaddr, vdata, offset: off });
                    }
                    _ => return Err(Error::Shape("store target")),
                }
    }
    Ok(())
}

#[inline(never)]
fn lower_rdna_copy_memory(l: &mut Lower, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    if true {
                let (dst_id, src_id) = (arg(0)?, arg(1)?);
                let src_v = match l.get(src_id)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        let d = l.new_vv(1);
                        l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d, vaddr, saddr, offset: off });
                        Val::V(d)
                    }
                    Val::BdaPtr { lo, hi, offset, .. } => {
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        let d = l.new_vv(1);
                        l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d, vaddr: pair_addr, saddr: VS::Phys(SReg::NULL), offset: 0 });
                        Val::V(d)
                    }
                    Val::SharedPtr { base, index } => {
                        let (vaddr, off) = l.shared_address(base, index);
                        let d = l.new_vv(1);
                        l.emit(VInstr::DsLoadB32 { d, vaddr, offset: off });
                        Val::V(d)
                    }
                    Val::VarPtr { var, comp } => l.load_var(var, comp)?,
                    _ => return Err(Error::Shape("copy_memory source")),
                };
                match l.get(dst_id)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let vdata = l.to_v(src_v)?;
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr, vdata, saddr, offset: off });
                    }
                    Val::BdaPtr { lo, hi, offset, .. } => {
                        let vdata = l.to_v(src_v)?;
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr: pair_addr, vdata, saddr: VS::Phys(SReg::NULL), offset: 0 });
                    }
                    Val::SharedPtr { base, index } => {
                        let vdata = l.to_v(src_v)?;
                        let (vaddr, off) = l.shared_address(base, index);
                        l.emit(VInstr::DsStoreB32 { vaddr, vdata, offset: off });
                    }
                    Val::VarPtr { var, comp } => l.store_var(var, comp, src_v)?,
                    _ => return Err(Error::Shape("copy_memory target")),
                }
    }
    Ok(())
}

#[inline(never)]
fn lower_rdna_access_chain(l: &mut Lower, opc: u16, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    if true {
                let (ty, id, base) = (arg(0)?, arg(1)?, arg(2)?);
                let is_ptr_ac = matches!(opc, op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN);
                let idx = &a[3..];
                let v = match l.get(base)? {
                    Val::BufPtr { set, binding, .. } => {
                        let var_ty = l.vars.get(&base).map(|v| v.0).ok_or(Error::Shape("buffer chain base"))?;
                        let member = *idx.first().and_then(|i| l.consts.get(i)).ok_or(Error::Shape("buffer member"))?;
                        let mty = match l.tys.get(&var_ty) {
                            Some(Ty::Struct { members }) => *members.get(member as usize).ok_or(Error::Shape("member"))?,
                            _ => return Err(Error::Shape("buffer block")),
                        };
                        let offset = l.member_offsets.get(&(var_ty, member)).copied().unwrap_or(0);
                        match (l.tys.get(&mty).cloned(), idx.len()) {
                            (_, 1) => Val::BufPtr { set, binding, index: Opnd::K(0), stride: 0, offset },
                            (Some(Ty::Array { elem }), 2) => {
                                let stride = l.decos.get(&mty).and_then(|d| d.stride).ok_or(Error::Shape("ArrayStride"))?;
                                let _ = elem;
                                let index = match l.get(idx[1])? {
                                    Val::K(k) => Opnd::K(k),
                                    Val::V(vv) => Opnd::V(vv),
                                    Val::S(s) => Opnd::S(s),
                                    other => Opnd::V(l.to_v(other)?),
                                };
                                Val::BufPtr { set, binding, index, stride, offset }
                            }
                            _ => return Err(Error::Shape("buffer access chain")),
                        }
                    }
                    Val::BdaPtr { lo, hi, stride, offset } => {
                        let ptr_ty = l.val_types.get(&base).copied().unwrap_or(0);
                        let pointee = match l.tys.get(&ptr_ty) {
                            Some(Ty::Ptr { pointee }) => *pointee,
                            _ => 0,
                        };
                        let mut cur_lo = lo;
                        let mut cur_hi = hi;
                        let mut cur_off = offset;
                        let mut cur_ty = pointee;
                        let mut cur_stride = l.decos.get(&ptr_ty).and_then(|d| d.stride).unwrap_or(stride.max(4));
                        for (pos, &ix_id) in idx.iter().enumerate() {
                            if is_ptr_ac && pos == 0 {
                                let iv = l.to_vsrc(l.get(ix_id)?)?;
                                let byte_off = l.scale_stride(iv, cur_stride);
                                let z = l.zero_vv();
                                (cur_lo, cur_hi) = add64(l, cur_lo, cur_hi, byte_off, z);
                                continue;
                            }
                            match l.tys.get(&cur_ty).cloned() {
                                Some(Ty::Struct { members }) => {
                                    let m = *l.consts.get(&ix_id).ok_or(Error::Shape("bda member"))?;
                                    cur_off += l.member_offsets.get(&(cur_ty, m)).copied().unwrap_or(0);
                                    cur_ty = *members.get(m as usize).ok_or(Error::Shape("bda member"))?;
                                }
                                Some(Ty::Array { elem }) => {
                                    let s = l.decos.get(&cur_ty).and_then(|d| d.stride).unwrap_or(4);
                                    let iv = l.to_vsrc(l.get(ix_id)?)?;
                                    let byte_off = l.scale_stride(iv, s);
                                    let z = l.zero_vv();
                                    (cur_lo, cur_hi) = add64(l, cur_lo, cur_hi, byte_off, z);
                                    cur_ty = elem;
                                    cur_stride = s;
                                }
                                _ => {
                                    let iv = l.to_vsrc(l.get(ix_id)?)?;
                                    let byte_off = l.scale_stride(iv, 4);
                                    let z = l.zero_vv();
                                    (cur_lo, cur_hi) = add64(l, cur_lo, cur_hi, byte_off, z);
                                }
                            }
                        }
                        let _ = ty;
                        Val::BdaPtr { lo: cur_lo, hi: cur_hi, stride: cur_stride, offset: cur_off }
                    }
                    Val::PushPtr { .. } => {
                        let var_ty = l.vars.get(&base).map(|v| v.0).ok_or(Error::Shape("push chain base"))?;
                        if idx.len() != 1 {
                            return Err(Error::Shape("push constant chain"));
                        }
                        let member = *l.consts.get(&idx[0]).ok_or(Error::Shape("push member"))?;
                        let offset = l.member_offsets.get(&(var_ty, member)).copied().unwrap_or(0);
                        Val::PushPtr { offset }
                    }
                    Val::BuiltinPtr { kind } => {
                        let comp = *idx.first().and_then(|i| l.consts.get(i)).ok_or(Error::Shape("built-in index"))?;
                        Val::BuiltinCompPtr { kind, comp }
                    }
                    Val::StageInPtr { loc, comp: ALL } if idx.len() == 1 => {
                        let comp = *l.consts.get(&idx[0]).ok_or(Error::Shape("stage-in index"))?;
                        Val::StageInPtr { loc, comp }
                    }
                    Val::StageOutPtr { is_pos, loc, comp: ALL } if idx.len() == 1 => {
                        let comp = *l.consts.get(&idx[0]).ok_or(Error::Shape("stage-out index"))?;
                        Val::StageOutPtr { is_pos, loc, comp }
                    }
                    Val::SharedArr { var } if idx.len() == 1 => {
                        let base = *l.shared.get(&var).ok_or(Error::BadId(var))?;
                        let index = match l.get(idx[0])? {
                            Val::K(k) => Opnd::K(k),
                            Val::V(vv) => Opnd::V(vv),
                            Val::S(s) => Opnd::S(s),
                            other => Opnd::V(l.to_v(other)?),
                        };
                        Val::SharedPtr { base, index }
                    }
                    Val::VarPtr { var, comp: ALL } if idx.len() == 1 => {
                        let comp = *l.consts.get(&idx[0]).ok_or(Error::Shape("dynamic index into local vector"))?;
                        Val::VarPtr { var, comp }
                    }
                    _ => return Err(Error::Shape("access chain base")),
                };
                l.val_types.insert(id, ty);
                l.vals.insert(id, v);
    }
    Ok(())
}

#[inline(never)]
fn lower_rdna_img_atom_vec_op(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::COMPOSITE_EXTRACT => {
                let (id, comp, k) = (arg(1)?, arg(2)?, arg(3)?);
                let v = match l.get_or_materialize(comp)? {
                    Val::BuiltinVec { kind } => l.builtin_comp(kind, k)?,
                    Val::Vec { n, r } if k < n as u32 => Val::V(r[k as usize]),
                    _ => return Err(Error::Shape("composite extract")),
                };
                l.vals.insert(id, v);
            }
            op::COMPOSITE_CONSTRUCT => {
                let id = arg(1)?;
                let comps = &a[2..];
                let mut r = [VV(0); 4];
                for (k, &cid) in comps.iter().take(4).enumerate() {
                    let cv = l.get_or_materialize(cid)?;
                    r[k] = l.to_v(cv)?;
                }
                l.vals.insert(id, Val::Vec { n: comps.len().min(4) as u8, r });
            }
            op::VECTOR_SHUFFLE => {
                let (id, v1_id, v2_id) = (arg(1)?, arg(2)?, arg(3)?);
                let (n1, r1) = match l.get_or_materialize(v1_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorShuffle operand")),
                };
                let (_, r2) = match l.get_or_materialize(v2_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorShuffle operand")),
                };
                let mut out = [VV(0); 4];
                let comps = &a[4..];
                for (k, &idx) in comps.iter().take(4).enumerate() {
                    out[k] = if idx == u32::MAX {
                        l.new_vv(1)
                    } else if (idx as u8) < n1 {
                        r1[idx as usize]
                    } else {
                        r2[idx as usize - n1 as usize]
                    };
                }
                l.vals.insert(id, Val::Vec { n: comps.len().min(4) as u8, r: out });
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let (id, vec_id, idx_id) = (arg(1)?, arg(2)?, arg(3)?);
                let (n, r) = match l.get_or_materialize(vec_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorExtractDynamic")),
                };
                let idx = l.to_vsrc(l.get(idx_id)?)?;
                let mut cur = r[0];
                for k in 1..n as usize {
                    let p = l.new_vs();
                    l.emit(VInstr::VCmp { cmp: Cmp::Eq, signed: false, float: false, d: p, s0: idx, s1: VSrc::Imm(k as u32) });
                    let nxt = l.new_vv(1);
                    l.emit(VInstr::Vop2 {
                        op: Vop2Op::CndMaskB32,
                        d: nxt,
                        s0: VSrc::V(cur),
                        s1: VSrc::V(r[k]),
                        s2: Some(VSrc::S(p)),
                    });
                    cur = nxt;
                }
                l.vals.insert(id, Val::V(cur));
            }
            op::VECTOR_INSERT_DYNAMIC => {
                let (id, vec_id, ins_id, idx_id) = (arg(1)?, arg(2)?, arg(3)?, arg(4)?);
                let (n, r) = match l.get_or_materialize(vec_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorInsertDynamic")),
                };
                let ins = l.to_vsrc(l.get(ins_id)?)?;
                let idx = l.to_vsrc(l.get(idx_id)?)?;
                let mut out = [VV(0); 4];
                for k in 0..n as usize {
                    let p = l.new_vs();
                    l.emit(VInstr::VCmp { cmp: Cmp::Eq, signed: false, float: false, d: p, s0: idx, s1: VSrc::Imm(k as u32) });
                    let d = l.new_vv(1);
                    l.emit(VInstr::Vop2 {
                        op: Vop2Op::CndMaskB32,
                        d,
                        s0: VSrc::V(r[k]),
                        s1: ins,
                        s2: Some(VSrc::S(p)),
                    });
                    out[k] = d;
                }
                l.vals.insert(id, Val::Vec { n, r: out });
            }
            op::SELECT => {
                let (id, cond_id, t_id, f_id) = (arg(1)?, arg(2)?, arg(3)?, arg(4)?);
                let cv = l.get(cond_id)?;
                let p = l.to_cond(cv)?;
                let tv = l.get_or_materialize(t_id)?;
                let fv = l.get_or_materialize(f_id)?;
                let res = match (tv, fv) {
                    (Val::Vec { n, r: tr }, Val::Vec { r: fr, .. }) => {
                        let mut out = [VV(0); 4];
                        for k in 0..n as usize {
                            let d = l.new_vv(1);
                            l.emit(VInstr::Vop2 {
                                op: Vop2Op::CndMaskB32,
                                d,
                                s0: VSrc::V(fr[k]),
                                s1: VSrc::V(tr[k]),
                                s2: Some(VSrc::S(p)),
                            });
                            out[k] = d;
                        }
                        Val::Vec { n, r: out }
                    }
                    (tv, fv) => {
                        let ts = l.to_vsrc(tv)?;
                        let fs = l.to_vsrc(fv)?;
                        let d = l.new_vv(1);
                        l.emit(VInstr::Vop2 {
                            op: Vop2Op::CndMaskB32,
                            d,
                            s0: fs,
                            s1: ts,
                            s2: Some(VSrc::S(p)),
                        });
                        Val::V(d)
                    }
                };
                l.vals.insert(id, res);
            }
            op::BITCAST => {
                let v = l.get(arg(2)?)?;
                l.vals.insert(arg(1)?, v);
            }
            op::U_DIV | op::U_MOD => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = udiv(l, x, y, opc == op::U_MOD)?;
                l.vals.insert(arg(1)?, v);
            }
            op::S_DIV | op::S_REM | op::S_MOD => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = sdiv_mod_rem(l, opc, x, y)?;
                l.vals.insert(arg(1)?, v);
            }
            op::BIT_COUNT | op::BIT_REVERSE => {
                let x = l.get(arg(2)?)?;
                let xv = l.to_v(x)?;
                let out = if opc == op::BIT_COUNT {
                    let d = l.new_vv(1);
                    l.emit(VInstr::VBcntU32B32 { d, s0: VSrc::V(xv), s1: VSrc::Imm(0) });
                    d
                } else {
                    emit_bit_reverse32(l, xv)
                };
                l.vals.insert(arg(1)?, Val::V(out));
            }
            op::BIT_FIELD_S_EXTRACT | op::BIT_FIELD_U_EXTRACT => {
                let base = l.to_vsrc(l.get(arg(2)?)?)?;
                let off = l.to_vsrc(l.get(arg(3)?)?)?;
                let cnt = l.to_vsrc(l.get(arg(4)?)?)?;
                let d = l.new_vv(1);
                if opc == op::BIT_FIELD_S_EXTRACT {
                    l.emit(VInstr::VBfeI32 { d, s0: base, offset: off, width: cnt });
                } else {
                    l.emit(VInstr::VBfeU32 { d, s0: base, offset: off, width: cnt });
                }
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::BIT_FIELD_INSERT => {
                let base = l.to_v(l.get(arg(2)?)?)?;
                let ins = l.to_v(l.get(arg(3)?)?)?;
                let off = l.to_v(l.get(arg(4)?)?)?;
                let cnt = l.to_v(l.get(arg(5)?)?)?;
                let shl1 = l.new_vv(1);
                let sub1 = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: shl1, s0: VSrc::V(cnt), s1: VSrc::Imm(1), s2: None });
                l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: sub1, s0: VSrc::V(shl1), s1: VSrc::Imm(1), s2: None });
                let full_p = l.new_vs();
                l.emit(VInstr::VCmp { cmp: Cmp::Ge, signed: false, float: false, d: full_p, s0: VSrc::V(cnt), s1: VSrc::Imm(32) });
                let mask = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::CndMaskB32, d: mask, s0: VSrc::V(sub1), s1: VSrc::Imm(u32::MAX), s2: Some(VSrc::S(full_p)) });
                let field_mask = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: field_mask, s0: VSrc::V(off), s1: VSrc::V(mask), s2: None });
                let not_fm = l.new_vv(1);
                l.emit(VInstr::Vop1 { op: Vop1Op::NotB32, d: not_fm, s0: VSrc::V(field_mask) });
                let cleared = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: cleared, s0: VSrc::V(base), s1: VSrc::V(not_fm), s2: None });
                let ins_m = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: ins_m, s0: VSrc::V(ins), s1: VSrc::V(mask), s2: None });
                let ins_sh = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: ins_sh, s0: VSrc::V(off), s1: VSrc::V(ins_m), s2: None });
                let d = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d, s0: VSrc::V(cleared), s1: VSrc::V(ins_sh), s2: None });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::S_DOT | op::U_DOT | op::S_U_DOT
            | op::S_DOT_ACC_SAT | op::U_DOT_ACC_SAT | op::S_U_DOT_ACC_SAT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let signed_a = !matches!(opc, op::U_DOT | op::U_DOT_ACC_SAT);
                let signed_b = matches!(opc, op::S_DOT | op::S_DOT_ACC_SAT);
                let has_acc = matches!(opc, op::S_DOT_ACC_SAT | op::U_DOT_ACC_SAT | op::S_U_DOT_ACC_SAT);
                let v1 = l.get_or_materialize(arg(2)?)?;
                let v2 = l.get_or_materialize(arg(3)?)?;
                let acc_v = if has_acc { Some(l.to_vsrc(l.get(arg(4)?)?)?) } else { None };
                let pack_vec = |l: &mut Lower, val: Val| -> Result<VSrc, Error> {
                    match val {
                        Val::Vec { n, r } => {
                            let mut acc = l.zero_vv();
                            for k in 0..n as usize {
                                let masked = l.new_vv(1);
                                let sh = l.new_vv(1);
                                let nxt = l.new_vv(1);
                                l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: masked, s0: VSrc::Imm(0xff), s1: VSrc::V(r[k]), s2: None });
                                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: sh, s0: VSrc::Imm((k as u32) * 8), s1: VSrc::V(masked), s2: None });
                                l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d: nxt, s0: VSrc::V(acc), s1: VSrc::V(sh), s2: None });
                                acc = nxt;
                            }
                            Ok(VSrc::V(acc))
                        }
                        other => l.to_vsrc(other),
                    }
                };
                let s0 = pack_vec(l, v1)?;
                let s1 = pack_vec(l, v2)?;
                let d = l.new_vv(1);
                l.emit(VInstr::VDot4 {
                    signed_a,
                    signed_b,
                    d,
                    s0,
                    s1,
                    s2: acc_v.unwrap_or(VSrc::Imm(0)),
                });
                l.vals.insert(id, Val::V(d));
            }
            op::D_PDX | op::D_PDX_FINE | op::D_PDX_COARSE
            | op::D_PDY | op::D_PDY_FINE | op::D_PDY_COARSE
            | op::F_WIDTH => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x = l.to_v(l.get(arg(2)?)?)?;
                let d = match opc {
                    op::D_PDX | op::D_PDX_FINE | op::D_PDX_COARSE => emit_deriv_f32(l, x, [1, 0, 3, 2], 1),
                    op::D_PDY | op::D_PDY_FINE | op::D_PDY_COARSE => emit_deriv_f32(l, x, [2, 3, 0, 1], 2),
                    _ => {
                        let dx = emit_deriv_f32(l, x, [1, 0, 3, 2], 1);
                        let dy = emit_deriv_f32(l, x, [2, 3, 0, 1], 2);
                        let adx = l.new_vv(1);
                        let ady = l.new_vv(1);
                        let sum = l.new_vv(1);
                        l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: adx, s0: VSrc::Imm(0x7fff_ffff), s1: VSrc::V(dx), s2: None });
                        l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: ady, s0: VSrc::Imm(0x7fff_ffff), s1: VSrc::V(dy), s2: None });
                        l.emit(VInstr::Vop2 { op: Vop2Op::AddF32, d: sum, s0: VSrc::V(adx), s1: VSrc::V(ady), s2: None });
                        sum
                    }
                };
                l.vals.insert(id, Val::V(d));
            }
            op::ATOMIC_LOAD => {
                let (ty, id, ptr_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let d = l.new_vv(1);
                match l.get(ptr_id)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d, vaddr, saddr, offset: off });
                    }
                    Val::BdaPtr { lo, hi, offset, .. } => {
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d, vaddr: pair_addr, saddr: VS::Phys(SReg::NULL), offset: 0 });
                    }
                    Val::SharedPtr { base, index } => {
                        let (vaddr, off) = l.shared_address(base, index);
                        l.emit(VInstr::DsLoadB32 { d, vaddr, offset: off });
                    }
                    _ => return Err(Error::Shape("atomic_load pointer")),
                }
                l.vals.insert(id, Val::V(d));
            }
            op::ATOMIC_STORE => {
                let (ptr_id, v_id) = (arg(0)?, arg(3)?);
                let vdata = l.to_v(l.get(v_id)?)?;
                match l.get(ptr_id)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr, vdata, saddr, offset: off });
                    }
                    Val::BdaPtr { lo, hi, offset, .. } => {
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr: pair_addr, vdata, saddr: VS::Phys(SReg::NULL), offset: 0 });
                    }
                    Val::SharedPtr { base, index } => {
                        let (vaddr, off) = l.shared_address(base, index);
                        l.emit(VInstr::DsStoreB32 { vaddr, vdata, offset: off });
                    }
                    _ => return Err(Error::Shape("atomic_store pointer")),
                }
            }
            op::ATOMIC_EXCHANGE | op::ATOMIC_COMPARE_EXCHANGE | op::ATOMIC_I_INCREMENT
            | op::ATOMIC_I_DECREMENT | op::ATOMIC_I_ADD | op::ATOMIC_I_SUB
            | op::ATOMIC_S_MIN | op::ATOMIC_U_MIN | op::ATOMIC_S_MAX | op::ATOMIC_U_MAX
            | op::ATOMIC_AND | op::ATOMIC_OR | op::ATOMIC_XOR => {
                let (ty, id, ptr_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let (vdata_val, cmp_val) = match opc {
                    op::ATOMIC_I_INCREMENT => (Val::K(1), None),
                    op::ATOMIC_I_DECREMENT => (Val::K(u32::MAX), None),
                    op::ATOMIC_COMPARE_EXCHANGE => (l.get(arg(6)?)?, Some(l.get(arg(7)?)?)),
                    op::ATOMIC_I_SUB => {
                        let neg = binop_int(l, op::I_SUB, Val::K(0), l.get(arg(5)?)?)?;
                        (neg, None)
                    }
                    _ => (l.get(arg(5)?)?, None),
                };
                let d = l.new_vv(1);
                let dv = l.to_v(vdata_val)?;
                match l.get(ptr_id)? {
                    Val::BufPtr { set, binding, index, stride, offset } => {
                        let (vaddr, saddr, off) = l.buf_address(set, binding, index, stride, offset)?;
                        if let Some(cv) = cmp_val {
                            let c_vv = l.to_v(cv)?;
                            let pair = l.new_vv(2);
                            l.emit(VInstr::PackPair { pair, lo: VSrc::V(dv), hi: VSrc::V(c_vv) });
                            l.emit(VInstr::GlobalAtomic { op: GlobalAtomicOp::CmpSwap, d, vaddr, vdata: pair, saddr, offset: off });
                        } else {
                            let gop = match opc {
                                op::ATOMIC_EXCHANGE => GlobalAtomicOp::Swap,
                                op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT | op::ATOMIC_I_ADD | op::ATOMIC_I_SUB => GlobalAtomicOp::AddU32,
                                op::ATOMIC_S_MIN => GlobalAtomicOp::MinI32,
                                op::ATOMIC_U_MIN => GlobalAtomicOp::MinU32,
                                op::ATOMIC_S_MAX => GlobalAtomicOp::MaxI32,
                                op::ATOMIC_U_MAX => GlobalAtomicOp::MaxU32,
                                op::ATOMIC_AND => GlobalAtomicOp::AndB32,
                                op::ATOMIC_OR => GlobalAtomicOp::OrB32,
                                _ => GlobalAtomicOp::XorB32,
                            };
                            l.emit(VInstr::GlobalAtomic { op: gop, d, vaddr, vdata: dv, saddr, offset: off });
                        }
                    }
                    Val::BdaPtr { lo, hi, offset, .. } => {
                        let (alo, ahi) = if offset != 0 {
                            let ok = l.new_vv(1);
                            let z = l.zero_vv();
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                            add64(l, lo, hi, ok, z)
                        } else {
                            (lo, hi)
                        };
                        let pair_addr = l.new_vv(2);
                        l.emit(VInstr::PackPair { pair: pair_addr, lo: VSrc::V(alo), hi: VSrc::V(ahi) });
                        if let Some(cv) = cmp_val {
                            let c_vv = l.to_v(cv)?;
                            let pair = l.new_vv(2);
                            l.emit(VInstr::PackPair { pair, lo: VSrc::V(dv), hi: VSrc::V(c_vv) });
                            l.emit(VInstr::GlobalAtomic { op: GlobalAtomicOp::CmpSwap, d, vaddr: pair_addr, vdata: pair, saddr: VS::Phys(SReg::NULL), offset: 0 });
                        } else {
                            let gop = match opc {
                                op::ATOMIC_EXCHANGE => GlobalAtomicOp::Swap,
                                op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT | op::ATOMIC_I_ADD | op::ATOMIC_I_SUB => GlobalAtomicOp::AddU32,
                                op::ATOMIC_S_MIN => GlobalAtomicOp::MinI32,
                                op::ATOMIC_U_MIN => GlobalAtomicOp::MinU32,
                                op::ATOMIC_S_MAX => GlobalAtomicOp::MaxI32,
                                op::ATOMIC_U_MAX => GlobalAtomicOp::MaxU32,
                                op::ATOMIC_AND => GlobalAtomicOp::AndB32,
                                op::ATOMIC_OR => GlobalAtomicOp::OrB32,
                                _ => GlobalAtomicOp::XorB32,
                            };
                            l.emit(VInstr::GlobalAtomic { op: gop, d, vaddr: pair_addr, vdata: dv, saddr: VS::Phys(SReg::NULL), offset: 0 });
                        }
                    }
                    Val::SharedPtr { base, index } => {
                        let (vaddr, off) = l.shared_address(base, index);
                        if let Some(cv) = cmp_val {
                            let c_vv = l.to_v(cv)?;
                            l.emit(VInstr::DsAtomic { op: DsAtomicOp::CmpXchgB32, d, vaddr, vdata: c_vv, vdata2: dv, offset: off });
                        } else {
                            let dop = match opc {
                                op::ATOMIC_EXCHANGE => DsAtomicOp::XchgB32,
                                op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT | op::ATOMIC_I_ADD | op::ATOMIC_I_SUB => DsAtomicOp::AddU32,
                                op::ATOMIC_S_MIN => DsAtomicOp::MinI32,
                                op::ATOMIC_U_MIN => DsAtomicOp::MinU32,
                                op::ATOMIC_S_MAX => DsAtomicOp::MaxI32,
                                op::ATOMIC_U_MAX => DsAtomicOp::MaxU32,
                                op::ATOMIC_AND => DsAtomicOp::AndB32,
                                op::ATOMIC_OR => DsAtomicOp::OrB32,
                                _ => DsAtomicOp::XorB32,
                            };
                            l.emit(VInstr::DsAtomic { op: dop, d, vaddr, vdata: dv, vdata2: dv, offset: off });
                        }
                    }
                    _ => return Err(Error::Shape("atomic pointer")),
                }
                l.vals.insert(id, Val::V(d));
            }
            op::SAMPLED_IMAGE | op::IMAGE => {
                let id = arg(1)?;
                let b = match l.get(arg(2)?)? {
                    Val::ImageVar(b) | Val::SampledImg(b) => b,
                    _ => return Err(Error::Shape("image operand")),
                };
                l.vals.insert(id, Val::SampledImg(b));
            }
            op::IMAGE_READ | op::IMAGE_FETCH | op::IMAGE_SAMPLE_EXPLICIT_LOD | op::IMAGE_SAMPLE_IMPLICIT_LOD => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let b = match l.get(arg(2)?)? {
                    Val::ImageVar(b) | Val::SampledImg(b) => b,
                    _ => return Err(Error::Shape("image read target")),
                };
                let desc = l.img_desc(b)?;
                let coord = l.get_or_materialize(arg(3)?)?;
                let (cx, cy) = match coord {
                    Val::Vec { r, .. } => (r[0], r[1]),
                    _ => return Err(Error::Shape("image coord must be vec2")),
                };
                let (ix, iy) = if matches!(opc, op::IMAGE_SAMPLE_EXPLICIT_LOD | op::IMAGE_SAMPLE_IMPLICIT_LOD) {
                    let dims = SReg(desc.0 + 2);
                    let wf = l.new_vv(1);
                    let hf = l.new_vv(1);
                    let wi = l.new_vv(1);
                    let hi = l.new_vv(1);
                    l.emit(VInstr::VBfeU32 { d: wi, s0: VSrc::S(VS::Phys(dims)), offset: VSrc::Imm(0), width: VSrc::Imm(16) });
                    l.emit(VInstr::VBfeU32 { d: hi, s0: VSrc::S(VS::Phys(dims)), offset: VSrc::Imm(16), width: VSrc::Imm(16) });
                    l.emit(VInstr::Vop1 { op: Vop1Op::CvtF32U32, d: wf, s0: VSrc::V(wi) });
                    l.emit(VInstr::Vop1 { op: Vop1Op::CvtF32U32, d: hf, s0: VSrc::V(hi) });
                    let sx = l.new_vv(1);
                    let sy = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: sx, s0: VSrc::V(cx), s1: VSrc::V(wf), s2: None });
                    l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: sy, s0: VSrc::V(cy), s1: VSrc::V(hf), s2: None });
                    let px = l.new_vv(1);
                    let py = l.new_vv(1);
                    l.emit(VInstr::Vop1 { op: Vop1Op::CvtU32F32, d: px, s0: VSrc::V(sx) });
                    l.emit(VInstr::Vop1 { op: Vop1Op::CvtU32F32, d: py, s0: VSrc::V(sy) });
                    let wm1 = l.new_vv(1);
                    let hm1 = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: wm1, s0: VSrc::V(wi), s1: VSrc::Imm(1), s2: None });
                    l.emit(VInstr::Vop2 { op: Vop2Op::SubNcU32, d: hm1, s0: VSrc::V(hi), s1: VSrc::Imm(1), s2: None });
                    let px_p = l.new_vs();
                    let py_p = l.new_vs();
                    l.emit(VInstr::VCmp { cmp: Cmp::Lt, signed: false, float: false, d: px_p, s0: VSrc::V(px), s1: VSrc::V(wi) });
                    l.emit(VInstr::VCmp { cmp: Cmp::Lt, signed: false, float: false, d: py_p, s0: VSrc::V(py), s1: VSrc::V(hi) });
                    let cx_c = l.new_vv(1);
                    let cy_c = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::CndMaskB32, d: cx_c, s0: VSrc::V(wm1), s1: VSrc::V(px), s2: Some(VSrc::S(px_p)) });
                    l.emit(VInstr::Vop2 { op: Vop2Op::CndMaskB32, d: cy_c, s0: VSrc::V(hm1), s1: VSrc::V(py), s2: Some(VSrc::S(py_p)) });
                    (cx_c, cy_c)
                } else {
                    (cx, cy)
                };
                let pitch = l.new_vv(1);
                l.emit(VInstr::VBfeU32 { d: pitch, s0: VSrc::S(VS::Phys(SReg(desc.0 + 3))), offset: VSrc::Imm(0), width: VSrc::Imm(24) });
                let yoff = l.new_vv(1);
                let xoff = l.new_vv(1);
                let addr = l.new_vv(1);
                l.emit(VInstr::VMulU32 { high: false, d: yoff, s0: VSrc::V(iy), s1: VSrc::V(pitch) });
                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: xoff, s0: VSrc::Imm(2), s1: VSrc::V(ix), s2: None });
                l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: addr, s0: VSrc::V(yoff), s1: VSrc::V(xoff), s2: None });
                let px = l.new_vv(1);
                l.emit(VInstr::GlobalLoad { width: MemWidth::B32, d: px, vaddr: addr, saddr: VS::Phys(desc), offset: 0 });
                let want_float = matches!(l.tys.get(&ty), Some(Ty::Vector { .. }) | Some(Ty::Float { .. }))
                    && !matches!(opc, op::IMAGE_FETCH) || matches!(opc, op::IMAGE_SAMPLE_EXPLICIT_LOD | op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_READ);
                let mut r = [VV(0); 4];
                for c in 0..4usize {
                    let ch = l.new_vv(1);
                    l.emit(VInstr::VBfeU32 { d: ch, s0: VSrc::V(px), offset: VSrc::Imm((c * 8) as u32), width: VSrc::Imm(8) });
                    if want_float {
                        let f = l.new_vv(1);
                        let norm = l.new_vv(1);
                        l.emit(VInstr::Vop1 { op: Vop1Op::CvtF32U32, d: f, s0: VSrc::V(ch) });
                        l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: norm, s0: VSrc::Imm((1.0f32 / 255.0).to_bits()), s1: VSrc::V(f), s2: None });
                        r[c] = norm;
                    } else {
                        r[c] = ch;
                    }
                }
                l.vals.insert(id, Val::Vec { n: 4, r });
            }
            op::IMAGE_WRITE => {
                let b = match l.get(arg(0)?)? {
                    Val::ImageVar(b) | Val::SampledImg(b) => b,
                    _ => return Err(Error::Shape("image write target")),
                };
                let desc = l.img_desc(b)?;
                let (cx, cy) = match l.get_or_materialize(arg(1)?)? {
                    Val::Vec { r, .. } => (r[0], r[1]),
                    _ => return Err(Error::Shape("image write coord")),
                };
                let texel = l.get_or_materialize(arg(2)?)?;
                let mut bytes = [VV(0); 4];
                match texel {
                    Val::Vec { n, r } => {
                        for k in 0..n as usize {
                            let scaled = l.new_vv(1);
                            let plus_half = l.new_vv(1);
                            let ui = l.new_vv(1);
                            let m = l.new_vv(1);
                            l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: scaled, s0: VSrc::Imm(255.0f32.to_bits()), s1: VSrc::V(r[k]), s2: None });
                            l.emit(VInstr::Vop2 { op: Vop2Op::AddF32, d: plus_half, s0: VSrc::V(scaled), s1: VSrc::Imm(0.5f32.to_bits()), s2: None });
                            l.emit(VInstr::Vop1 { op: Vop1Op::CvtU32F32, d: ui, s0: VSrc::V(plus_half) });
                            l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: m, s0: VSrc::Imm(0xff), s1: VSrc::V(ui), s2: None });
                            bytes[k] = m;
                        }
                    }
                    other => {
                        let v = l.to_v(other)?;
                        bytes = [v, v, v, v];
                    }
                }
                let mut packed = bytes[0];
                for c in 1..4usize {
                    let sh = l.new_vv(1);
                    let orv = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: sh, s0: VSrc::Imm((c * 8) as u32), s1: VSrc::V(bytes[c]), s2: None });
                    l.emit(VInstr::Vop2 { op: Vop2Op::OrB32, d: orv, s0: VSrc::V(packed), s1: VSrc::V(sh), s2: None });
                    packed = orv;
                }
                let pitch = l.new_vv(1);
                l.emit(VInstr::VBfeU32 { d: pitch, s0: VSrc::S(VS::Phys(SReg(desc.0 + 3))), offset: VSrc::Imm(0), width: VSrc::Imm(24) });
                let yoff = l.new_vv(1);
                let xoff = l.new_vv(1);
                let addr = l.new_vv(1);
                l.emit(VInstr::VMulU32 { high: false, d: yoff, s0: VSrc::V(cy), s1: VSrc::V(pitch) });
                l.emit(VInstr::Vop2 { op: Vop2Op::LshlRevB32, d: xoff, s0: VSrc::Imm(2), s1: VSrc::V(cx), s2: None });
                l.emit(VInstr::Vop2 { op: Vop2Op::AddNcU32, d: addr, s0: VSrc::V(yoff), s1: VSrc::V(xoff), s2: None });
                l.emit(VInstr::GlobalStore { width: MemWidth::B32, vaddr: addr, vdata: packed, saddr: VS::Phys(desc), offset: 0 });
            }
            op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_SIZE_LOD => {
                let id = arg(1)?;
                let b = match l.get(arg(2)?)? {
                    Val::ImageVar(b) | Val::SampledImg(b) => b,
                    _ => return Err(Error::Shape("image query size target")),
                };
                let desc = l.img_desc(b)?;
                let w = l.new_vv(1);
                let h = l.new_vv(1);
                l.emit(VInstr::VBfeU32 { d: w, s0: VSrc::S(VS::Phys(SReg(desc.0 + 2))), offset: VSrc::Imm(0), width: VSrc::Imm(16) });
                l.emit(VInstr::VBfeU32 { d: h, s0: VSrc::S(VS::Phys(SReg(desc.0 + 2))), offset: VSrc::Imm(16), width: VSrc::Imm(16) });
                l.vals.insert(id, Val::Vec { n: 2, r: [w, h, VV(0), VV(0)] });
            }
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn lower_rdna_alu_op(l: &mut Lower, funcs: &Funcs, opc: u16, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::S_NEGATE => {
                let x = l.get(arg(2)?)?;
                let v = binop_int(l, op::I_SUB, Val::K(0), x)?;
                l.vals.insert(arg(1)?, v);
            }
            op::NOT => {
                let sx = l.to_vsrc(l.get(arg(2)?)?)?;
                let d = l.new_vv(1);
                l.emit(VInstr::Vop1 { op: Vop1Op::NotB32, d, s0: sx });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::F_NEGATE => {
                let xv = l.get(arg(2)?)?;
                let sx = l.to_vsrc(xv)?;
                let d = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::SubF32, d, s0: VSrc::Imm(0), s1: sx, s2: None });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::LOGICAL_NOT => {
                let cv = l.get(arg(2)?)?;
                let s = l.to_cond(cv)?;
                let d = l.new_vs();
                l.emit(VInstr::Sop1 { op: Sop1Op::NotB32, d, s0: VSrc::S(s) });
                l.vals.insert(arg(1)?, Val::Cond(d));
            }
            op::LOGICAL_AND | op::LOGICAL_OR => {
                let (cv1, cv2) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let (s1, s2) = (l.to_cond(cv1)?, l.to_cond(cv2)?);
                let d = l.new_vs();
                let op = if opc == op::LOGICAL_AND { Sop2Op::AndB32 } else { Sop2Op::OrB32 };
                l.emit(VInstr::Sop2 { op, d, s0: VSrc::S(s1), s1: VSrc::S(s2) });
                l.vals.insert(arg(1)?, Val::Cond(d));
            }
            op::I_ADD | op::I_SUB | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR
            | op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = if l.is_64(ty) && matches!(opc, op::I_ADD | op::I_SUB) {
                    let (alo, ahi) = l.to_u64(x)?;
                    let (blo, bhi) = l.to_u64(y)?;
                    let (lo, hi) = if opc == op::I_ADD {
                        add64(l, alo, ahi, blo, bhi)
                    } else {
                        sub64(l, alo, ahi, blo, bhi)
                    };
                    Val::U64 { lo, hi }
                } else {
                    binop_int(l, opc, x, y)?
                };
                l.vals.insert(id, v);
            }
            op::F_DIV | op::F_MOD => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let sy = l.to_vsrc(y)?;
                let r = l.new_vv(1);
                l.emit(VInstr::Vop1 { op: Vop1Op::RcpF32, d: r, s0: sy });
                let q = if matches!(x, Val::K(0x3f80_0000)) {
                    r
                } else {
                    let sx = l.to_vsrc(x)?;
                    let prod = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: prod, s0: sx, s1: VSrc::V(r), s2: None });
                    prod
                };
                let out = if opc == op::F_MOD {
                    let fl = l.new_vv(1);
                    l.emit(VInstr::Vop1 { op: Vop1Op::FloorF32, d: fl, s0: VSrc::V(q) });
                    let sx = l.to_vsrc(x)?;
                    let d = l.new_vv(1);
                    l.emit(VInstr::VFmaF32 {
                        d,
                        s0: VSrc::V(fl),
                        s1: sy,
                        s2: sx,
                        neg: [true, false, false],
                    });
                    d
                } else {
                    q
                };
                l.vals.insert(id, Val::V(out));
            }
            op::IS_NAN | op::IS_INF => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x = l.to_vsrc(l.get(arg(2)?)?)?;
                let d = l.new_vs();
                if opc == op::IS_NAN {
                    l.emit(VInstr::VCmpF32Special { ordered: false, d, s0: x, s1: x });
                } else {
                    let ab = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::AndB32, d: ab, s0: VSrc::Imm(0x7fff_ffff), s1: x, s2: None });
                    l.emit(VInstr::VCmp { cmp: Cmp::Eq, signed: false, float: false, d, s0: VSrc::V(ab), s1: VSrc::Imm(0x7f80_0000) });
                }
                l.vals.insert(id, Val::Cond(d));
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && matches!(arg(3)?, GLSL_EXP | GLSL_INVERSE_SQRT) => {
                let v = l.get(arg(4)?)?;
                let sx = l.to_vsrc(v)?;
                let d = l.new_vv(1);
                if arg(3)? == GLSL_EXP {
                    let t = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: t, s0: sx, s1: VSrc::Imm(LOG2E), s2: None });
                    l.emit(VInstr::Vop1 { op: Vop1Op::ExpF32, d, s0: VSrc::V(t) });
                } else {
                    l.emit(VInstr::Vop1 { op: Vop1Op::RsqF32, d, s0: sx });
                }
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && matches!(arg(3)?, GLSL_FMAX | GLSL_FMIN) => {
                let (x, y) = (l.get(arg(4)?)?, l.get(arg(5)?)?);
                let (sx, sy) = (l.to_vsrc(x)?, l.to_vsrc(y)?);
                let d = l.new_vv(1);
                let op2 = if arg(3)? == GLSL_FMAX { Vop2Op::MaxF32 } else { Vop2Op::MinF32 };
                l.emit(VInstr::Vop2 { op: op2, d, s0: sx, s1: sy, s2: None });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::F_ADD | op::F_SUB | op::F_MUL => {
                if !l.is_float(arg(0)?) {
                    return Err(Error::Shape("float op type"));
                }
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = binop_float(l, opc, x, y)?;
                l.vals.insert(arg(1)?, v);
            }
            op::I_EQUAL | op::I_NOT_EQUAL | op::U_LESS_THAN | op::S_LESS_THAN | op::U_LESS_THAN_EQUAL
            | op::S_LESS_THAN_EQUAL | op::U_GREATER_THAN | op::S_GREATER_THAN | op::U_GREATER_THAN_EQUAL
            | op::S_GREATER_THAN_EQUAL | op::F_ORD_LESS_THAN | op::F_ORD_EQUAL | op::F_ORD_LESS_THAN_EQUAL
            | op::F_ORD_GREATER_THAN | op::F_ORD_NOT_EQUAL | op::F_ORD_GREATER_THAN_EQUAL => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = compare(l, opc, x, y)?;
                l.vals.insert(arg(1)?, v);
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && arg(3)? == GLSL_UNPACK_HALF_2X16 => {
                let v = l.get(arg(4)?)?;
                let x = l.to_v(v)?;
                let lo = l.new_vv(1);
                let hi = l.new_vv(1);
                l.emit(VInstr::Vop1 { op: Vop1Op::CvtF32F16, d: lo, s0: VSrc::V(x) });
                l.emit(VInstr::CvtF32F16High { d: hi, s0: x });
                l.vals.insert(arg(1)?, Val::Vec { n: 2, r: [lo, hi, VV(0), VV(0)] });
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && matches!(arg(3)?, GLSL_SIN | GLSL_COS) => {
                let v = l.get(arg(4)?)?;
                let sx = l.to_vsrc(v)?;
                let rev = l.new_vv(1);
                l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: rev, s0: sx, s1: VSrc::Imm(INV_2PI), s2: None });
                let d = l.new_vv(1);
                let op1 = if arg(3)? == GLSL_SIN { Vop1Op::SinF32 } else { Vop1Op::CosF32 };
                l.emit(VInstr::Vop1 { op: op1, d, s0: VSrc::V(rev) });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::EXT_INST => {
                if Some(arg(2)?) != l.glsl || arg(3)? != GLSL_FMA {
                    return Err(Error::Unsupported(opc));
                }
                let (x, y, z) = (l.get(arg(4)?)?, l.get(arg(5)?)?, l.get(arg(6)?)?);
                let (sx, sy, sz) = (l.to_vsrc(x)?, l.to_vsrc(y)?, l.to_vsrc(z)?);
                let d = l.new_vv(1);
                l.emit(VInstr::VFmaF32 { d, s0: sx, s1: sy, s2: sz, neg: [false; 3] });
                l.vals.insert(arg(1)?, Val::V(d));
            }
            op::VARIABLE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                if arg(2)? != storage::FUNCTION || a.len() > 3 {
                    return Err(Error::Shape("local variable"));
                }
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee }) => *pointee,
                    _ => return Err(Error::Shape("variable type")),
                };
                let n = match l.tys.get(&pointee) {
                    Some(Ty::Vector { n }) => *n,
                    Some(Ty::Int { width: 32, .. }) | Some(Ty::Float { width: 32 }) => 1,
                    _ => return Err(Error::Shape("local variable type")),
                };
                if !(1..=4).contains(&n) {
                    return Err(Error::Shape("vector size"));
                }
                let regs: Vec<VV> = (0..n).map(|_| l.new_vv(1)).collect();
                l.fvars.insert(id, regs);
                l.vals.insert(id, Val::VarPtr { var: id, comp: ALL });
            }
            op::FUNCTION_CALL => {
                let (id, f) = (arg(1)?, arg(2)?);
                let (params, callee_body) = funcs.get(&f).ok_or(Error::BadId(f))?;
                if params.len() != a.len() - 3 {
                    return Err(Error::Shape("call arguments"));
                }
                if l.depth >= 8 {
                    return Err(Error::Shape("calls nested too deep"));
                }
                for (p, arg_id) in params.iter().zip(&a[3..]) {
                    let v = l.get(*arg_id)?;
                    l.vals.insert(*p, v);
                }
                l.depth += 1;
                let r = run_body(l, funcs, callee_body, true)?;
                l.depth -= 1;
                if let Some(v) = r {
                    l.vals.insert(id, v);
                }
            }
            op::CONVERT_U_TO_F | op::CONVERT_S_TO_F | op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
                let v = l.get(arg(2)?)?;
                let r = match (opc, v) {
                    (op::CONVERT_U_TO_F, Val::K(k)) => Val::K((k as f32).to_bits()),
                    (op::CONVERT_S_TO_F, Val::K(k)) => Val::K(((k as i32) as f32).to_bits()),
                    (op::CONVERT_F_TO_U, Val::K(k)) => Val::K(f32::from_bits(k) as u32),
                    (op::CONVERT_F_TO_S, Val::K(k)) => Val::K((f32::from_bits(k) as i32) as u32),
                    _ => {
                        let s0 = l.to_vsrc(v)?;
                        let d = l.new_vv(1);
                        let op1 = match opc {
                            op::CONVERT_U_TO_F => Vop1Op::CvtF32U32,
                            op::CONVERT_S_TO_F => Vop1Op::CvtF32I32,
                            op::CONVERT_F_TO_U => Vop1Op::CvtU32F32,
                            _ => Vop1Op::CvtI32F32,
                        };
                        l.emit(VInstr::Vop1 { op: op1, d, s0 });
                        Val::V(d)
                    }
                };
                l.vals.insert(arg(1)?, r);
            }
            op::U_CONVERT | op::S_CONVERT | op::F_CONVERT | op::CONVERT_U_TO_PTR | op::CONVERT_PTR_TO_U => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let v = l.get(arg(2)?)?;
                let res = match opc {
                    op::CONVERT_U_TO_PTR => {
                        let (lo, hi) = l.to_u64(v)?;
                        Val::BdaPtr { lo, hi, stride: 4, offset: 0 }
                    }
                    op::CONVERT_PTR_TO_U => {
                        let (lo, hi) = match v {
                            Val::BufPtr { set, binding, offset, .. } => {
                                let sb = l.buf_base(set, binding)?;
                                let lo = l.new_vv(1);
                                let hi = l.new_vv(1);
                                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: lo, s0: VSrc::S(VS::Phys(sb)) });
                                l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::S(VS::Phys(SReg(sb.0 + 1))) });
                                if offset != 0 {
                                    let ok = l.new_vv(1);
                                    let z = l.zero_vv();
                                    l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: ok, s0: VSrc::Imm(offset) });
                                    add64(l, lo, hi, ok, z)
                                } else {
                                    (lo, hi)
                                }
                            }
                            other => l.to_u64(other)?,
                        };
                        Val::U64 { lo, hi }
                    }
                    op::U_CONVERT | op::S_CONVERT if l.is_64(ty) => {
                        let lo = l.to_v(v)?;
                        let hi = l.new_vv(1);
                        if opc == op::S_CONVERT {
                            l.emit(VInstr::Vop2 {
                                op: Vop2Op::AshrRevI32,
                                d: hi,
                                s0: VSrc::Imm(31),
                                s1: VSrc::V(lo),
                                s2: None,
                            });
                        } else {
                            l.emit(VInstr::Vop1 { op: Vop1Op::Mov, d: hi, s0: VSrc::Imm(0) });
                        }
                        Val::U64 { lo, hi }
                    }
                    op::U_CONVERT | op::S_CONVERT => match v {
                        Val::U64 { lo, .. } => Val::V(lo),
                        Val::K64(k) => Val::K(k as u32),
                        other => other,
                    },
                    _ => v,
                };
                l.vals.insert(id, res);
            }
            op::SOURCE | op::SOURCE_EXTENSION | op::NAME | op::MEMBER_NAME | op::LINE | op::NO_LINE
            | op::CAPABILITY | op::EXTENSION | op::MEMORY_MODEL => {}
            other => return Err(Error::Unsupported(other)),
        }
    Ok(())
}

/// Linear scan over virtual intervals `(first, last)` in `slots` physical registers.
fn linear_scan(
    ranges: &[Option<(usize, usize)>],
    widths: &[u8],
    slots: usize,
    len: usize,
) -> Result<(Vec<u8>, u32), Error> {
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
    for (v, r) in ranges.iter().enumerate() {
        if let Some((a, _)) = r {
            starts[*a].push(v);
        }
    }
    let mut phys = vec![0u8; ranges.len()];
    let mut owner: Vec<Option<usize>> = vec![None; slots];
    let mut high = 0usize;
    for (i, st) in starts.iter().enumerate() {
        for o in owner.iter_mut() {
            if let Some(v) = *o {
                if ranges[v].map_or(true, |r| r.1 <= i && r.0 != i) {
                    *o = None;
                }
            }
        }
        for &v in st {
            let w = widths[v] as usize;
            let align = if w >= 2 { w.min(4) } else { 1 };
            let mut r = 0;
            let mut found = None;
            while r + w <= slots {
                if (r..r + w).all(|x| owner[x].is_none()) {
                    found = Some(r);
                    break;
                }
                r += align;
            }
            let r = found.ok_or(Error::Shape("out of registers"))?;
            for x in r..r + w {
                owner[x] = Some(v);
            }
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high as u32))
}

fn collect_refs(
    ins: &VInstr,
    vv: &mut dyn FnMut(VV, bool),
    vs: &mut dyn FnMut(VS, bool),
) {
    let mut src = |s: VSrc| match s {
        VSrc::V(v) => vv(v, false),
        VSrc::S(x) => vs(x, false),
        VSrc::Imm(_) | VSrc::PhysV(_) => {}
    };
    match *ins {
        VInstr::Label(_) | VInstr::Branch(_) | VInstr::CBranchExecz(_) | VInstr::Barrier
        | VInstr::Endpgm => {}
        VInstr::Sop1 { d, s0, .. } => {
            src(s0);
            vs(d, true);
        }
        VInstr::Sop2 { d, s0, s1, .. } => {
            src(s0);
            src(s1);
            vs(d, true);
        }
        VInstr::SLoad { d, sbase, .. } => {
            vs(sbase, false);
            vs(d, true);
        }
        VInstr::Vop1 { d, s0, .. } => {
            src(s0);
            vv(d, true);
        }
        VInstr::Vop2 { d, s0, s1, s2, .. } => {
            src(s0);
            src(s1);
            if let Some(c) = s2 {
                src(c);
            }
            vv(d, true);
        }
        VInstr::CvtF32F16High { d, s0 } => {
            vv(s0, false);
            vv(d, true);
        }
        VInstr::VFmaF32 { d, s0, s1, s2, .. } => {
            src(s0);
            src(s1);
            src(s2);
            vv(d, true);
        }
        VInstr::VMulU32 { d, s0, s1, .. } => {
            src(s0);
            src(s1);
            vv(d, true);
        }
        VInstr::VBfeU32 { d, s0, offset, width } => {
            src(s0);
            src(offset);
            src(width);
            vv(d, true);
        }
        VInstr::VMbcntLo { d } => vv(d, true),
        VInstr::VCmp { d, s0, s1, .. } => {
            src(s0);
            src(s1);
            vs(d, true);
        }
        VInstr::GlobalLoad { d, vaddr, saddr, .. } => {
            vv(vaddr, false);
            vs(saddr, false);
            vv(d, true);
        }
        VInstr::GlobalStore { vaddr, vdata, saddr, .. } => {
            vv(vaddr, false);
            vv(vdata, false);
            vs(saddr, false);
        }
        VInstr::DsLoadB32 { d, vaddr, .. } => {
            vv(vaddr, false);
            vv(d, true);
        }
        VInstr::DsStoreB32 { vaddr, vdata, .. } => {
            vv(vaddr, false);
            vv(vdata, false);
        }
        VInstr::DsSwizzleSwap { d, vsrc, .. } => {
            vv(vsrc, false);
            vv(d, true);
        }
        VInstr::DsSwizzleQuad { d, vsrc, .. } => {
            vv(vsrc, false);
            vv(d, true);
        }
        VInstr::PackPair { pair, lo, hi } => {
            src(lo);
            src(hi);
            vv(pair, true);
        }
        VInstr::ExtractSub { d, base, .. } => {
            vv(base, false);
            vv(d, true);
        }
        VInstr::VBfeI32 { d, s0, offset, width } => {
            src(s0);
            src(offset);
            src(width);
            vv(d, true);
        }
        VInstr::VBcntU32B32 { d, s0, s1 } => {
            src(s0);
            src(s1);
            vv(d, true);
        }
        VInstr::VCmpF32Special { d, s0, s1, .. } => {
            src(s0);
            src(s1);
            vs(d, true);
        }
        VInstr::VDot4 { d, s0, s1, s2, .. } => {
            src(s0);
            src(s1);
            src(s2);
            vv(d, true);
        }
        VInstr::GlobalAtomic { d, vaddr, vdata, saddr, .. } => {
            vv(vaddr, false);
            vv(vdata, false);
            vs(saddr, false);
            vv(d, true);
        }
        VInstr::DsAtomic { d, vaddr, vdata, vdata2, .. } => {
            vv(vaddr, false);
            vv(vdata, false);
            vv(vdata2, false);
            vv(d, true);
        }
        VInstr::LdsParamLoad { d, .. } => {
            vv(d, true);
        }
        VInstr::VInterpP10F32 { d, p, attr, j, .. } => {
            vv(p, false);
            vv(attr, false);
            vv(j, false);
            vv(d, true);
        }
        VInstr::VInterpP2F32 { d, p, attr_hi, p10, .. } => {
            vv(p, false);
            vv(attr_hi, false);
            vv(p10, false);
            vv(d, true);
        }
        VInstr::Exp { chans, en, .. } => {
            for k in 0..4 {
                if (en >> k) & 1 != 0 {
                    vv(chans[k], false);
                }
            }
        }
    }
}

fn build_ranges(
    n: usize,
    refs: &mut Vec<(usize, usize, bool)>,
    spans: &[(usize, usize)],
) -> Vec<Option<(usize, usize)>> {
    refs.sort_by_key(|&(v, i, read)| (v, i, !read));
    let mut r: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut slices: Vec<(usize, usize)> = vec![(0, 0); n];
    let mut k = 0;
    while k < refs.len() {
        let v = refs[k].0;
        let start = k;
        while k < refs.len() && refs[k].0 == v {
            k += 1;
        }
        slices[v] = (start, k);
        r[v] = Some((refs[start].1, refs[k - 1].1));
    }
    let mut sp = spans.to_vec();
    sp.sort_by_key(|&(s, e)| (e - s, s));
    for &(s, e) in &sp {
        for v in 0..n {
            let Some((first, last)) = r[v] else { continue };
            if last < s || first > e {
                continue;
            }
            let (a, b) = slices[v];
            let Some(inside) = refs[a..b].iter().find(|x| x.1 >= s && x.1 <= e) else { continue };
            if first < s {
                r[v] = Some((first, last.max(e)));
            } else if inside.2 || last > e {
                r[v] = Some((s, last.max(e)));
            }
        }
    }
    r
}

/// Compile SPIR-V compute words to RDNA 3.5 (`gfx1151`, Wave32) machine code.
pub fn compile_gfx1151(words: &[u32]) -> Result<RadeonKernel, Error> {
    compile_gfx1151_stage(words, Some(ShaderStage::Compute))
}

/// Compile a SPIR-V Compute, Vertex, or Fragment shader to RDNA 3.5 (`gfx1151`, Wave32).
pub fn compile_gfx1151_stage(words: &[u32], want_stage: Option<ShaderStage>) -> Result<RadeonKernel, Error> {
    let m = Module::parse(words)?;
    let mut l = Lower {
        stage: want_stage.unwrap_or(ShaderStage::Compute),
        tys: BTreeMap::new(),
        consts: BTreeMap::new(),
        consts64: BTreeMap::new(),
        bool_consts: BTreeMap::new(),
        const_composites: BTreeMap::new(),
        decos: BTreeMap::new(),
        member_offsets: BTreeMap::new(),
        vars: BTreeMap::new(),
        vals: BTreeMap::new(),
        val_types: BTreeMap::new(),
        vec_float: BTreeSet::new(),
        glsl: None,
        local: [1, 1, 1],
        code: Vec::new(),
        next_vv: 0,
        vv_widths: Vec::new(),
        next_vs: 0,
        set_sgprs: BTreeMap::new(),
        buf_sgprs: BTreeMap::new(),
        img_sgprs: BTreeMap::new(),
        push_sgprs: BTreeMap::new(),
        num_groups_sgprs: BTreeMap::new(),
        tgid_used: [false; 3],
        tid_used: [false; 3],
        tgid_sgprs: [None; 3],
        tid_vregs: [None; 3],
        stage_in_vregs: BTreeMap::new(),
        fs_bary: None,
        vs_pos: [None; 4],
        vs_outs: BTreeMap::new(),
        fs_mrts: BTreeMap::new(),
        input_locs: BTreeSet::new(),
        output_locs: BTreeSet::new(),
        uses_kill: false,
        has_position: false,
        push_bytes: 0,
        fvars: BTreeMap::new(),
        depth: 0,
        shared: BTreeMap::new(),
        shared_bytes: 0,
        barriers: 0,
        array_len: BTreeMap::new(),
        signed_zeros: false,
        no_contract: BTreeSet::new(),
        exit_lbl: 999_999,
        pending_merge: None,
        ctrl: Vec::new(),
        switches: Vec::new(),
        in_unrolled_loop: false,
        next_fixed_sgpr: 5, // Reserve s[0:1] (root) and up to s2..s4 (tgid x/y/z)
        loop_headers: BTreeMap::new(),
        label_at: BTreeMap::new(),
        loop_spans: Vec::new(),
        open_loop_starts: Vec::new(),
        sel_spans: Vec::new(),
        open_sel_starts: Vec::new(),
    };

    let mut entry = None;
    let mut detected_stage = None;
    let mut in_fn = false;
    let mut funcs: Funcs = BTreeMap::new();
    let mut cur = 0u32;

    for i in m.insts() {
        let a = i.args;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        if in_fn {
            let f = funcs.get_mut(&cur).ok_or(Error::Truncated)?;
            match i.op {
                op::FUNCTION_END => in_fn = false,
                op::FUNCTION_PARAMETER => f.0.push(arg(1)?),
                _ => f.1.push((i.op, a.to_vec())),
            }
            continue;
        }
        match i.op {
            op::ENTRY_POINT => {
                let model = arg(0)?;
                let stg = match model {
                    EXEC_MODEL_GL_COMPUTE => Some(ShaderStage::Compute),
                    EXEC_MODEL_VERTEX => Some(ShaderStage::Vertex),
                    EXEC_MODEL_FRAGMENT => Some(ShaderStage::Fragment),
                    _ => None,
                };
                if let Some(s) = stg {
                    if want_stage.is_none_or(|w| w == s) && entry.is_none() {
                        entry = Some(arg(1)?);
                        detected_stage = Some(s);
                    }
                }
            }
            op::EXECUTION_MODE => {
                if arg(1)? == EXEC_MODE_LOCAL_SIZE {
                    l.local = [arg(2)?, arg(3)?, arg(4)?];
                }
                if arg(1)? == EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE {
                    l.signed_zeros = true;
                }
            }
            op::EXT_INST_IMPORT => {
                if crate::spirv::string_words("GLSL.std.450").as_slice() == &a[1..] {
                    l.glsl = Some(arg(0)?);
                }
            }
            op::DECORATE => {
                let d = l.decos.entry(arg(0)?).or_default();
                match arg(1)? {
                    deco::BINDING => d.binding = Some(arg(2)?),
                    deco::DESCRIPTOR_SET => d.set = Some(arg(2)?),
                    deco::BUILT_IN => d.builtin = Some(arg(2)?),
                    deco::ARRAY_STRIDE => d.stride = Some(arg(2)?),
                    deco::LOCATION => d.location = Some(arg(2)?),
                    DECO_NO_CONTRACTION => {
                        l.no_contract.insert(arg(0)?);
                    }
                    _ => {}
                }
            }
            op::MEMBER_DECORATE => {
                if arg(2)? == deco::OFFSET {
                    l.member_offsets.insert((arg(0)?, arg(1)?), arg(3)?);
                }
            }
            op::TYPE_VOID => {
                l.tys.insert(arg(0)?, Ty::Void);
            }
            op::TYPE_BOOL => {
                l.tys.insert(arg(0)?, Ty::Bool);
            }
            op::TYPE_INT => {
                l.tys.insert(arg(0)?, Ty::Int { width: arg(1)? });
            }
            op::TYPE_FLOAT => {
                l.tys.insert(arg(0)?, Ty::Float { width: arg(1)? });
            }
            op::TYPE_VECTOR => {
                if l.is_float(arg(1)?) {
                    l.vec_float.insert(arg(0)?);
                }
                l.tys.insert(arg(0)?, Ty::Vector { n: arg(2)? });
            }
            op::TYPE_IMAGE => {
                l.tys.insert(arg(0)?, Ty::Image);
            }
            op::TYPE_SAMPLER => {
                l.tys.insert(arg(0)?, Ty::Sampler);
            }
            op::TYPE_SAMPLED_IMAGE => {
                l.tys.insert(arg(0)?, Ty::SampledImage);
            }
            op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY => {
                l.tys.insert(arg(0)?, Ty::Array { elem: arg(1)? });
                if i.op == op::TYPE_ARRAY {
                    let n = *l.consts.get(&arg(2)?).ok_or(Error::Shape("array length"))?;
                    l.array_len.insert(arg(0)?, n);
                }
            }
            op::TYPE_STRUCT => {
                l.tys.insert(arg(0)?, Ty::Struct { members: a[1..].to_vec() });
            }
            op::TYPE_POINTER => {
                l.tys.insert(arg(0)?, Ty::Ptr { pointee: arg(2)? });
            }
            op::TYPE_FUNCTION => {
                l.tys.insert(arg(0)?, Ty::Other);
            }
            op::CONSTANT | op::SPEC_CONSTANT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                if l.is_64(ty) && a.len() >= 4 {
                    let v64 = (a[2] as u64) | ((a[3] as u64) << 32);
                    l.consts64.insert(id, v64);
                } else {
                    l.consts.insert(id, arg(2)?);
                }
            }
            op::CONSTANT_TRUE | op::SPEC_CONSTANT_TRUE => {
                l.bool_consts.insert(arg(1)?, true);
            }
            op::CONSTANT_FALSE | op::SPEC_CONSTANT_FALSE => {
                l.bool_consts.insert(arg(1)?, false);
            }
            op::CONSTANT_NULL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                if matches!(l.tys.get(&ty), Some(Ty::Bool)) {
                    l.bool_consts.insert(id, false);
                } else if l.is_64(ty) {
                    l.consts64.insert(id, 0);
                } else {
                    l.consts.insert(id, 0);
                }
            }
            op::CONSTANT_COMPOSITE | op::SPEC_CONSTANT_COMPOSITE => {
                let id = arg(1)?;
                l.const_composites.insert(id, a[2..].to_vec());
            }
            op::SPEC_CONSTANT_OP => {
                let (ty, id, sop) = (arg(0)?, arg(1)?, arg(2)? as u16);
                let ops = &a[3..];
                let get_u = |idx: usize| ops.get(idx).and_then(|x| l.consts.get(x).copied());
                let get_b = |idx: usize| ops.get(idx).and_then(|x| l.bool_consts.get(x).copied());
                match sop {
                    op::I_ADD => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x.wrapping_add(y)); },
                    op::I_SUB => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x.wrapping_sub(y)); },
                    op::I_MUL => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x.wrapping_mul(y)); },
                    op::U_DIV => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { if y != 0 { l.consts.insert(id, x / y); } },
                    op::U_MOD => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { if y != 0 { l.consts.insert(id, x % y); } },
                    op::S_DIV => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { if y != 0 { l.consts.insert(id, (x as i32).wrapping_div(y as i32) as u32); } },
                    op::S_REM => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { if y != 0 { l.consts.insert(id, (x as i32).wrapping_rem(y as i32) as u32); } },
                    op::BITWISE_AND => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x & y); },
                    op::BITWISE_OR => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x | y); },
                    op::BITWISE_XOR => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x ^ y); },
                    op::SHIFT_LEFT_LOGICAL => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x.wrapping_shl(y & 31)); },
                    op::SHIFT_RIGHT_LOGICAL => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, x.wrapping_shr(y & 31)); },
                    op::SHIFT_RIGHT_ARITHMETIC => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.consts.insert(id, ((x as i32).wrapping_shr(y & 31)) as u32); },
                    op::I_EQUAL => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.bool_consts.insert(id, x == y); },
                    op::I_NOT_EQUAL => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.bool_consts.insert(id, x != y); },
                    op::U_LESS_THAN => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.bool_consts.insert(id, x < y); },
                    op::S_LESS_THAN => if let (Some(x), Some(y)) = (get_u(0), get_u(1)) { l.bool_consts.insert(id, (x as i32) < (y as i32)); },
                    op::LOGICAL_AND => if let (Some(x), Some(y)) = (get_b(0), get_b(1)) { l.bool_consts.insert(id, x && y); },
                    op::LOGICAL_OR => if let (Some(x), Some(y)) = (get_b(0), get_b(1)) { l.bool_consts.insert(id, x || y); },
                    op::LOGICAL_NOT => if let Some(x) = get_b(0) { l.bool_consts.insert(id, !x); },
                    op::SELECT => if let Some(c) = get_b(0) {
                        if let (Some(t), Some(f)) = (get_u(1), get_u(2)) {
                            l.consts.insert(id, if c { t } else { f });
                        } else if let (Some(t), Some(f)) = (get_b(1), get_b(2)) {
                            l.bool_consts.insert(id, if c { t } else { f });
                        }
                    },
                    op::S_CONVERT | op::U_CONVERT => if let Some(x) = get_u(0) { l.consts.insert(id, x); },
                    _ => {}
                }
                let _ = ty;
            }
            op::VARIABLE => {
                let (ty, id, class) = (arg(0)?, arg(1)?, arg(2)?);
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee }) => *pointee,
                    _ => return Err(Error::Shape("variable type")),
                };
                l.vars.insert(id, (pointee, class));
            }
            op::FUNCTION => {
                cur = arg(1)?;
                funcs.insert(cur, (Vec::new(), Vec::new()));
                in_fn = true;
            }
            _ => {}
        }
    }
    if entry.is_none() {
        return Err(Error::NoComputeEntry);
    }
    l.stage = detected_stage.unwrap_or(ShaderStage::Compute);

    let mut bindings = Vec::new();
    let vars: Vec<(u32, (u32, u32))> = l.vars.iter().map(|(k, v)| (*k, *v)).collect();
    for (id, (pointee, class)) in vars {
        let d = l.decos.get(&id);
        match class {
            storage::STORAGE_BUFFER | storage::UNIFORM => {
                let binding = d.and_then(|d| d.binding).ok_or(Error::Shape("buffer without binding"))?;
                let set = d.and_then(|d| d.set).unwrap_or(0);
                if set > abi::ext::MAX_SETS {
                    return Err(Error::Shape("descriptor set above MAX_SETS"));
                }
                if binding >= abi::MAX_BINDINGS {
                    return Err(Error::Shape("binding above 31"));
                }
                if set == 0 {
                    bindings.push(binding);
                }
                l.vals.insert(id, Val::BufPtr { set, binding, index: Opnd::K(0), stride: 0, offset: 0 });
                let _ = pointee;
            }
            storage::UNIFORM_CONSTANT => {
                let binding = d.and_then(|d| d.binding).ok_or(Error::Shape("image/sampler without binding"))?;
                match l.tys.get(&pointee) {
                    Some(Ty::Sampler) => {
                        l.vals.insert(id, Val::SamplerVar(binding));
                    }
                    _ => {
                        l.vals.insert(id, Val::ImageVar(binding));
                    }
                }
            }
            storage::PUSH_CONSTANT => {
                l.vals.insert(id, Val::PushPtr { offset: 0 });
            }
            storage::INPUT => {
                if let Some(kind) = d.and_then(|d| d.builtin) {
                    l.vals.insert(id, Val::BuiltinPtr { kind });
                } else if let Some(loc) = d.and_then(|d| d.location) {
                    l.input_locs.insert(loc);
                    l.vals.insert(id, Val::StageInPtr { loc, comp: ALL });
                } else {
                    return Err(Error::Shape("input without BuiltIn or Location"));
                }
            }
            storage::OUTPUT => {
                if let Some(builtin::POSITION) = d.and_then(|d| d.builtin) {
                    l.has_position = true;
                    l.vals.insert(id, Val::StageOutPtr { is_pos: true, loc: 0, comp: ALL });
                } else if let Some(loc) = d.and_then(|d| d.location) {
                    l.output_locs.insert(loc);
                    l.vals.insert(id, Val::StageOutPtr { is_pos: false, loc, comp: ALL });
                } else {
                    return Err(Error::Shape("output without BuiltIn or Location"));
                }
            }
            storage::WORKGROUP => {
                let (elem, n) = match l.tys.get(&pointee) {
                    Some(Ty::Array { elem }) => (*elem, *l.array_len.get(&pointee).ok_or(Error::Shape("shared array length"))?),
                    Some(Ty::Int { width: 32 }) | Some(Ty::Float { width: 32 }) => (pointee, 1),
                    _ => return Err(Error::Shape("shared variable must be 32-bit scalar or array")),
                };
                l.scalar32(elem)?;
                let base = l.shared_bytes;
                l.shared.insert(id, base);
                l.shared_bytes = (l.shared_bytes + 4 * n + 15) & !15;
                if matches!(l.tys.get(&pointee), Some(Ty::Array { .. })) {
                    l.vals.insert(id, Val::SharedArr { var: id });
                } else {
                    l.vals.insert(id, Val::SharedPtr { base, index: Opnd::K(0) });
                }
            }
            _ => return Err(Error::Shape("unsupported storage class")),
        }
    }

    let (_, body) = funcs.get(&entry.unwrap_or(0)).ok_or(Error::NoComputeEntry)?;
    run_body(&mut l, &funcs, body, false)?;
    let exit_lbl = l.exit_lbl;
    l.label_at.insert(exit_lbl, l.code.len());
    l.emit(VInstr::Label(exit_lbl));
    if l.stage == ShaderStage::Vertex {
        let vs_outs: Vec<(u32, [Option<VV>; 4])> = l.vs_outs.iter().map(|(&k, &v)| (k, v)).collect();
        for (loc, comps) in vs_outs {
            for (c, opt_v) in comps.iter().enumerate() {
                if let Some(vdata) = *opt_v {
                    let z = l.zero_vv();
                    l.emit(VInstr::DsStoreB32 {
                        vaddr: z,
                        vdata,
                        offset: (loc * 16 + c as u32 * 4) as u16,
                    });
                }
            }
        }
        let mut en = 0u8;
        let mut chans = [VV(0); 4];
        for c in 0..4 {
            if let Some(vv) = l.vs_pos[c] {
                en |= 1 << c;
                chans[c] = vv;
            }
        }
        if en != 0 {
            l.emit(VInstr::Exp { target: ExpTarget::Pos(0), chans, en, done: true });
        }
    } else if l.stage == ShaderStage::Fragment {
        let mrts: Vec<(u32, [Option<VV>; 4])> = l.fs_mrts.iter().map(|(&k, &v)| (k, v)).collect();
        let total = mrts.len();
        for (idx, (loc, comps)) in mrts.into_iter().enumerate() {
            let mut en = 0u8;
            let mut chans = [VV(0); 4];
            for c in 0..4 {
                if let Some(vv) = comps[c] {
                    en |= 1 << c;
                    chans[c] = vv;
                }
            }
            if en != 0 {
                l.emit(VInstr::Exp {
                    target: ExpTarget::Mrt(loc as u8),
                    chans,
                    en,
                    done: idx + 1 == total,
                });
            }
        }
    }
    l.emit(VInstr::Endpgm);

    // Build prologue: SMEM loads for root table fields + unpack v0 local_invocation_id / stage inputs.
    let mut prologue = Vec::new();
    let ext_sreg = if !l.set_sgprs.is_empty() || !l.img_sgprs.is_empty() {
        let s = l.alloc_fixed_sgpr(2, 2)?;
        prologue.push(VInstr::SLoad {
            width: MemWidth::B64,
            d: VS::Phys(s),
            sbase: VS::Phys(SReg(0)),
            offset: abi::EXT_PTR as i32,
        });
        Some(s)
    } else {
        None
    };
    for (&set, &s) in &l.set_sgprs {
        prologue.push(VInstr::SLoad {
            width: MemWidth::B64,
            d: VS::Phys(s),
            sbase: VS::Phys(ext_sreg.unwrap()),
            offset: (abi::ext::SETS + 8 * (set - 1) as u16) as i32,
        });
    }
    for (&(set, binding), &s) in &l.buf_sgprs {
        if set == 0 {
            prologue.push(VInstr::SLoad {
                width: MemWidth::B64,
                d: VS::Phys(s),
                sbase: VS::Phys(SReg(0)),
                offset: (abi::BUFFERS + 8 * binding as u16) as i32,
            });
        } else {
            let set_s = l.set_sgprs[&set];
            prologue.push(VInstr::SLoad {
                width: MemWidth::B64,
                d: VS::Phys(s),
                sbase: VS::Phys(set_s),
                offset: (binding * 16) as i32,
            });
        }
    }
    for (&binding, &s) in &l.img_sgprs {
        prologue.push(VInstr::SLoad {
            width: MemWidth::B128,
            d: VS::Phys(s),
            sbase: VS::Phys(ext_sreg.unwrap()),
            offset: (abi::ext::IMAGES + 16 * binding as u16) as i32,
        });
    }
    for (&off, &s) in &l.push_sgprs {
        prologue.push(VInstr::SLoad {
            width: MemWidth::B32,
            d: VS::Phys(s),
            sbase: VS::Phys(SReg(0)),
            offset: (abi::PUSH + off as u16) as i32,
        });
    }
    for (&comp, &s) in &l.num_groups_sgprs {
        prologue.push(VInstr::SLoad {
            width: MemWidth::B32,
            d: VS::Phys(s),
            sbase: VS::Phys(SReg(0)),
            offset: (abi::NUM_GROUPS + 4 * comp as u16) as i32,
        });
    }
    for comp in 0..3 {
        if let Some(vv) = l.tid_vregs[comp] {
            if comp == 0 {
                prologue.push(VInstr::Vop2 {
                    op: Vop2Op::AndB32,
                    d: vv,
                    s0: VSrc::Imm(0x3ff),
                    s1: VSrc::PhysV(VReg(0)),
                    s2: None,
                });
            } else {
                prologue.push(VInstr::VBfeU32 {
                    d: vv,
                    s0: VSrc::PhysV(VReg(0)),
                    offset: VSrc::Imm((comp as u32) * 10),
                    width: VSrc::Imm(10),
                });
            }
        }
    }

    for (&phys_reg, &vv) in &l.stage_in_vregs {
        prologue.push(VInstr::Vop1 {
            op: Vop1Op::Mov,
            d: vv,
            s0: VSrc::PhysV(VReg(phys_reg)),
        });
    }

    let p_len = prologue.len();
    let mut all_code = prologue;
    all_code.extend(l.code);

    // Resolve sentinel TGID SGPRs (`SReg(200 + c)`) sequentially starting at `s2`.
    let mut tgid_mask = 0u8;
    let mut next_tgid = 2u8;
    let mut tgid_map = [SReg(0); 3];
    for c in 0..3 {
        if l.tgid_used[c] {
            tgid_mask |= 1 << c;
            tgid_map[c] = SReg(next_tgid);
            next_tgid += 1;
        }
    }
    let tidig_comp_cnt = if l.tid_used[2] {
        2
    } else if l.tid_used[1] {
        1
    } else {
        0
    };

    let patch_s = |s: VS| -> VS {
        match s {
            VS::Phys(SReg(n)) if (200..203).contains(&n) => VS::Phys(tgid_map[(n - 200) as usize]),
            other => other,
        }
    };
    for ins in &mut all_code {
        match ins {
            VInstr::Sop1 { d, s0, .. } => {
                *d = patch_s(*d);
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
            }
            VInstr::Sop2 { d, s0, s1, .. } => {
                *d = patch_s(*d);
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s1 {
                    *x = patch_s(*x);
                }
            }
            VInstr::SLoad { d, sbase, .. } => {
                *d = patch_s(*d);
                *sbase = patch_s(*sbase);
            }
            VInstr::Vop1 { s0, .. } => {
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
            }
            VInstr::Vop2 { s0, s1, s2, .. } => {
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s1 {
                    *x = patch_s(*x);
                }
                if let Some(VSrc::S(x)) = s2 {
                    *x = patch_s(*x);
                }
            }
            VInstr::VFmaF32 { s0, s1, s2, .. } => {
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s1 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s2 {
                    *x = patch_s(*x);
                }
            }
            VInstr::VMulU32 { s0, s1, .. } => {
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s1 {
                    *x = patch_s(*x);
                }
            }
            VInstr::VBfeU32 { s0, offset, width, .. } => {
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = offset {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = width {
                    *x = patch_s(*x);
                }
            }
            VInstr::VCmp { d, s0, s1, .. } => {
                *d = patch_s(*d);
                if let VSrc::S(x) = s0 {
                    *x = patch_s(*x);
                }
                if let VSrc::S(x) = s1 {
                    *x = patch_s(*x);
                }
            }
            VInstr::GlobalLoad { saddr, .. }
            | VInstr::GlobalStore { saddr, .. }
            | VInstr::GlobalAtomic { saddr, .. } => {
                *saddr = patch_s(*saddr);
            }
            VInstr::PackPair { lo, hi, .. } => {
                if let VSrc::S(x) = lo { *x = patch_s(*x); }
                if let VSrc::S(x) = hi { *x = patch_s(*x); }
            }
            VInstr::VBfeI32 { s0, offset, width, .. } => {
                if let VSrc::S(x) = s0 { *x = patch_s(*x); }
                if let VSrc::S(x) = offset { *x = patch_s(*x); }
                if let VSrc::S(x) = width { *x = patch_s(*x); }
            }
            VInstr::VBcntU32B32 { s0, s1, .. } => {
                if let VSrc::S(x) = s0 { *x = patch_s(*x); }
                if let VSrc::S(x) = s1 { *x = patch_s(*x); }
            }
            VInstr::VCmpF32Special { d, s0, s1, .. } => {
                *d = patch_s(*d);
                if let VSrc::S(x) = s0 { *x = patch_s(*x); }
                if let VSrc::S(x) = s1 { *x = patch_s(*x); }
            }
            VInstr::VDot4 { s0, s1, s2, .. } => {
                if let VSrc::S(x) = s0 { *x = patch_s(*x); }
                if let VSrc::S(x) = s1 { *x = patch_s(*x); }
                if let VSrc::S(x) = s2 { *x = patch_s(*x); }
            }
            _ => {}
        }
    }

    // Shift spans by prologue length and add selection/loop intervals for liveness.
    let mut spans: Vec<(usize, usize)> = l
        .loop_spans
        .iter()
        .chain(l.sel_spans.iter())
        .map(|&(s, e)| (s + p_len, e + p_len))
        .collect();
    // Also mark multi-def virtual registers across any enclosing block.
    let mut vrefs = Vec::new();
    let mut srefs = Vec::new();
    for (i, ins) in all_code.iter().enumerate() {
        collect_refs(
            ins,
            &mut |vv, def| vrefs.push((vv.0 as usize, i, !def)),
            &mut |vs, def| {
                if let VS::Virt(id) = vs {
                    srefs.push((id as usize, i, !def));
                }
            },
        );
    }

    // Any virtual register written more than once is kept live over its whole def..last_use span.
    let v_ranges = build_ranges(l.next_vv as usize, &mut vrefs, &spans);
    let s_ranges = build_ranges(l.next_vs as usize, &mut srefs, &spans);
    let _ = &mut spans;

    // Reserve v0 until the prologue unpacks `tid_vregs` (first `p_len` instructions);
    // start VGPR allocation at `v1` if any `tid_vregs` exists, or `v0` otherwise?
    // Simplest & cleanest: reserve v0 for hardware packed TID (`v1..` for allocated VGPRs,
    // or allow `v0` only after `p_len` by offsetting or keeping `v0` as input!).
    // Keeping `v0` dedicated during prologue means `phys_v = v_idx + 1` (if `tid` used)
    // or starting at `v0` if we model `v0` as live from `0..p_len`!
    let tid_unpack_end = all_code[..p_len]
        .iter()
        .rposition(|ins| matches!(
            ins,
            VInstr::Vop2 { s1: VSrc::PhysV(_), .. }
            | VInstr::VBfeU32 { s0: VSrc::PhysV(_), .. }
            | VInstr::Vop1 { s0: VSrc::PhysV(_), .. }
        ))
        .map(|pos| pos + 1)
        .unwrap_or(0);
    let max_in_vgpr = if tid_unpack_end == 0 {
        0
    } else {
        let mut m = if l.tid_used.iter().any(|&b| b) { 1usize } else { 0usize };
        if let Some(&k) = l.stage_in_vregs.keys().max() {
            m = m.max(k as usize + 1);
        }
        m.max(1)
    };
    let (v_map, v_high) = allocate_with_reserved(
        &v_ranges,
        &l.vv_widths,
        255,
        all_code.len(),
        if tid_unpack_end > 0 { Some((0, max_in_vgpr, tid_unpack_end)) } else { None },
    )?;

    let s_base = l.next_fixed_sgpr as usize;
    let s_slots = 104usize.saturating_sub(s_base);
    let (s_map_rel, s_high_rel) = linear_scan(&s_ranges, &vec![1u8; l.next_vs as usize], s_slots, all_code.len())?;
    let sgprs = (s_base as u32 + s_high_rel).max(2);
    let vgprs = v_high.max(1);

    let map_v = |vv: VV| VReg(v_map[vv.0 as usize]);
    let map_s = |vs: VS| -> SReg {
        match vs {
            VS::Virt(id) => SReg(s_base as u8 + s_map_rel[id as usize]),
            VS::Phys(s) => s,
        }
    };
    let map_src = |s: VSrc| -> Src {
        match s {
            VSrc::V(vv) => Src::V(map_v(vv)),
            VSrc::PhysV(v) => Src::V(v),
            VSrc::S(vs) => Src::S(map_s(vs)),
            VSrc::Imm(k) => Src::Imm(k),
        }
    };

    // Lower virtual instructions into concrete `gfx1151::Instr` with `s_waitcnt` & literal-bus legalization.
    // We also reserve one scratch VGPR (`v_scratch = VReg(vgprs)`) if two literal-bus operands collide
    // (rare; bump `vgprs` by 1 only if actually used).
    let scratch_v = VReg(vgprs as u8);
    let mut used_scratch_v = false;
    let mut st = EmitState::new(all_code.len() * 2);

    let is_lit = |s: Src| matches!(s, Src::Imm(k) if !matches!(gfx1151::encode(&Instr::Vop1 { op: Vop1Op::Mov, d: VReg(0), s0: Src::Imm(k) }).1, 1));

    for ins in &all_code {
        match *ins {
            VInstr::Label(id) => {
                // Flush outstanding loads before branch targets so loops/branches see coherent state.
                st.flush_all_loads();
                st.concrete.push((Some(id), None, Instr::Nop(0)));
            }
            VInstr::Branch(t) => {
                st.flush_all_loads();
                st.concrete.push((None, Some(t), Instr::Branch(0)));
            }
            VInstr::CBranchExecz(t) => {
                st.flush_all_loads();
                st.concrete.push((None, Some(t), Instr::CBranchExecz(0)));
            }
            VInstr::Barrier => {
                st.flush_all_loads();
                if st.pend_gl_store {
                    st.concrete.push((None, None, Instr::WaitVsCnt0));
                    st.pend_gl_store = false;
                }
                st.concrete.push((None, None, Instr::Barrier));
            }
            VInstr::Endpgm => {
                st.concrete.push((None, None, Instr::Endpgm));
            }
            VInstr::Sop1 { op, d, s0 } => {
                let s0 = map_src(s0);
                let (_, need_lgkm) = st.check_src(s0);
                st.flush_waits(false, need_lgkm);
                st.concrete.push((None, None, Instr::Sop1 { op, d: map_s(d), s0 }));
            }
            VInstr::Sop2 { op, d, s0, s1 } => {
                let (s0, s1) = (map_src(s0), map_src(s1));
                let (_, l0) = st.check_src(s0);
                let (_, l1) = st.check_src(s1);
                st.flush_waits(false, l0 || l1);
                let s1 = if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    let sd = map_s(d);
                    st.concrete.push((None, None, Instr::Sop1 { op: Sop1Op::MovB32, d: sd, s0: s1 }));
                    Src::S(sd)
                } else {
                    s1
                };
                st.concrete.push((None, None, Instr::Sop2 { op, d: map_s(d), s0, s1 }));
            }
            VInstr::SLoad { width, d, sbase, offset } => {
                let d = map_s(d);
                let sbase = map_s(sbase);
                let cnt = match width {
                    MemWidth::B32 => 1,
                    MemWidth::B64 => 2,
                    MemWidth::B128 => 4,
                };
                if st.pend_lgkm_s.contains(&sbase.0) || st.pend_lgkm_s.contains(&(sbase.0 + 1)) {
                    st.flush_waits(false, true);
                }
                st.concrete.push((None, None, Instr::SLoad { width, d, sbase, offset }));
                for k in 0..cnt {
                    st.pend_lgkm_s.insert(d.0 + k);
                }
            }
            VInstr::Vop1 { op, d, s0 } => {
                let s0 = map_src(s0);
                let (vm, lg) = st.check_src(s0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::Vop1 { op, d: map_v(d), s0 }));
            }
            VInstr::Vop2 { op, d, s0, s1, s2 } => {
                let (s0, mut s1, s2) = (map_src(s0), map_src(s1), s2.map(map_src));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(s1);
                let (v2, l2) = s2.map_or((false, false), |c| st.check_src(c));
                st.flush_waits(v0 || v1 || v2, l0 || l1 || l2);
                let d = map_v(d);
                if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: s1 }));
                    s1 = Src::V(scratch_v);
                }
                if s2.is_none() {
                    if let Src::V(v1) = s1 {
                        st.concrete.push((None, None, Instr::Vop2 { op, d, s0, s1: v1 }));
                    } else if matches!(s0, Src::V(_))
                        && matches!(
                            op,
                            Vop2Op::AddF32
                                | Vop2Op::MulF32
                                | Vop2Op::MinF32
                                | Vop2Op::MaxF32
                                | Vop2Op::AndB32
                                | Vop2Op::OrB32
                                | Vop2Op::XorB32
                                | Vop2Op::AddNcU32
                                | Vop2Op::SubF32
                                | Vop2Op::SubNcU32
                        )
                    {
                        let Src::V(v0) = s0 else { unreachable!() };
                        let comm_op = match op {
                            Vop2Op::SubF32 => Vop2Op::SubRevF32,
                            Vop2Op::SubNcU32 => Vop2Op::SubRevNcU32,
                            other => other,
                        };
                        st.concrete.push((None, None, Instr::Vop2 { op: comm_op, d, s0: s1, s1: v0 }));
                    } else {
                        st.concrete.push((None, None, Instr::Vop2E64 { op, d, s0, s1, s2: None }));
                    }
                } else if let Some(mut c) = s2 {
                    if (is_lit(s0) && is_lit(c) && s0 != c) || (is_lit(s1) && is_lit(c) && s1 != c) {
                        used_scratch_v = true;
                        st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: c }));
                        c = Src::V(scratch_v);
                    }
                    st.concrete.push((None, None, Instr::Vop2E64 { op, d, s0, s1, s2: Some(c) }));
                }
            }
            VInstr::CvtF32F16High { d, s0 } => {
                let s0 = map_v(s0);
                let (vm, lg) = (st.pend_vm_v.contains(&s0.0), st.pend_lgkm_v.contains(&s0.0));
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::CvtF32F16High { d: map_v(d), s0 }));
            }
            VInstr::VFmaF32 { d, s0, mut s1, mut s2, neg } => {
                let s0 = map_src(s0);
                let mut rs1 = map_src(s1);
                let mut rs2 = map_src(s2);
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(rs1);
                let (v2, l2) = st.check_src(rs2);
                st.flush_waits(v0 || v1 || v2, l0 || l1 || l2);
                let _ = (&mut s1, &mut s2);
                let lit0 = is_lit(s0).then_some(s0);
                if is_lit(rs1) && lit0.is_some_and(|k| k != rs1) {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: rs1 }));
                    rs1 = Src::V(scratch_v);
                }
                if is_lit(rs2) && (lit0.is_some_and(|k| k != rs2) || (is_lit(rs1) && rs1 != rs2)) {
                    let d_v = map_v(d);
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: d_v, s0: rs2 }));
                    rs2 = Src::V(d_v);
                }
                st.concrete.push((None, None, Instr::VFmaF32 { d: map_v(d), s0, s1: rs1, s2: rs2, neg }));
            }
            VInstr::VMulU32 { high, d, s0, s1 } => {
                let (s0, mut s1) = (map_src(s0), map_src(s1));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(s1);
                st.flush_waits(v0 || v1, l0 || l1);
                if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: s1 }));
                    s1 = Src::V(scratch_v);
                }
                st.concrete.push((None, None, Instr::VMulU32 { high, d: map_v(d), s0, s1 }));
            }
            VInstr::VBfeU32 { d, s0, offset, width } => {
                let (s0, offset, width) = (map_src(s0), map_src(offset), map_src(width));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(offset);
                let (v2, l2) = st.check_src(width);
                st.flush_waits(v0 || v1 || v2, l0 || l1 || l2);
                st.concrete.push((None, None, Instr::VBfeU32 { d: map_v(d), s0, offset, width }));
            }
            VInstr::VMbcntLo { d } => {
                st.concrete.push((
                    None,
                    None,
                    Instr::VMbcntLo {
                        d: map_v(d),
                        s0: Src::Imm(u32::MAX),
                        s1: Src::Imm(0),
                    },
                ));
            }
            VInstr::VCmp { cmp, signed, float, d, s0, s1 } => {
                let (s0, mut s1) = (map_src(s0), map_src(s1));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(s1);
                st.flush_waits(v0 || v1, l0 || l1);
                if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: s1 }));
                    s1 = Src::V(scratch_v);
                }
                st.concrete.push((
                    None,
                    None,
                    Instr::VCmp { cmp, signed, float, d: map_s(d), s0, s1 },
                ));
            }
            VInstr::GlobalLoad { width, d, vaddr, saddr, offset } => {
                let d = map_v(d);
                let vaddr = map_v(vaddr);
                let saddr = map_s(saddr);
                let vm = st.pend_vm_v.contains(&vaddr.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0)
                    || st.pend_lgkm_s.contains(&saddr.0)
                    || st.pend_lgkm_s.contains(&(saddr.0 + 1));
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::GlobalLoad { width, d, vaddr, saddr, offset }));
                let cnt = match width {
                    MemWidth::B32 => 1,
                    MemWidth::B64 => 2,
                    MemWidth::B128 => 4,
                };
                for k in 0..cnt {
                    st.pend_vm_v.insert(d.0 + k);
                }
            }
            VInstr::GlobalStore { width, vaddr, vdata, saddr, offset } => {
                let vaddr = map_v(vaddr);
                let vdata = map_v(vdata);
                let saddr = map_s(saddr);
                let vm = st.pend_vm_v.contains(&vaddr.0) || st.pend_vm_v.contains(&vdata.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0)
                    || st.pend_lgkm_v.contains(&vdata.0)
                    || st.pend_lgkm_s.contains(&saddr.0)
                    || st.pend_lgkm_s.contains(&(saddr.0 + 1));
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::GlobalStore { width, vaddr, vdata, saddr, offset }));
                st.pend_gl_store = true;
            }
            VInstr::DsLoadB32 { d, vaddr, offset } => {
                let (d, vaddr) = (map_v(d), map_v(vaddr));
                let vm = st.pend_vm_v.contains(&vaddr.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::DsLoadB32 { d, vaddr, offset }));
                st.pend_lgkm_v.insert(d.0);
            }
            VInstr::DsStoreB32 { vaddr, vdata, offset } => {
                let (vaddr, vdata) = (map_v(vaddr), map_v(vdata));
                let vm = st.pend_vm_v.contains(&vaddr.0) || st.pend_vm_v.contains(&vdata.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0) || st.pend_lgkm_v.contains(&vdata.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::DsStoreB32 { vaddr, vdata, offset }));
                st.pend_ds_store = true;
            }
            VInstr::DsSwizzleSwap { d, vsrc, swap } => {
                let (d, vsrc) = (map_v(d), map_v(vsrc));
                let vm = st.pend_vm_v.contains(&vsrc.0);
                let lg = st.pend_lgkm_v.contains(&vsrc.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::DsSwizzleSwap { d, vsrc, swap }));
                st.pend_lgkm_v.insert(d.0);
            }
            VInstr::DsSwizzleQuad { d, vsrc, quad } => {
                let (d, vsrc) = (map_v(d), map_v(vsrc));
                let vm = st.pend_vm_v.contains(&vsrc.0);
                let lg = st.pend_lgkm_v.contains(&vsrc.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::DsSwizzleQuad { d, vsrc, quad }));
                st.pend_lgkm_v.insert(d.0);
            }
            VInstr::PackPair { pair, lo, hi } => {
                let base = map_v(pair);
                let (lo, hi) = (map_src(lo), map_src(hi));
                let (v0, l0) = st.check_src(lo);
                let (v1, l1) = st.check_src(hi);
                st.flush_waits(v0 || v1, l0 || l1);
                let dst_hi = VReg(base.0 + 1);
                if hi == Src::V(base) && lo == Src::V(dst_hi) {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: hi }));
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: base, s0: lo }));
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: dst_hi, s0: Src::V(scratch_v) }));
                } else if hi == Src::V(base) {
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: dst_hi, s0: hi }));
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: base, s0: lo }));
                } else {
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: base, s0: lo }));
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: dst_hi, s0: hi }));
                }
            }
            VInstr::ExtractSub { d, base, sub } => {
                let (d, base) = (map_v(d), map_v(base));
                let src_v = VReg(base.0 + sub);
                let vm = st.pend_vm_v.contains(&src_v.0);
                let lg = st.pend_lgkm_v.contains(&src_v.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d, s0: Src::V(src_v) }));
            }
            VInstr::VBfeI32 { d, s0, offset, width } => {
                let (s0, offset, width) = (map_src(s0), map_src(offset), map_src(width));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(offset);
                let (v2, l2) = st.check_src(width);
                st.flush_waits(v0 || v1 || v2, l0 || l1 || l2);
                st.concrete.push((None, None, Instr::VBfeI32 { d: map_v(d), s0, offset, width }));
            }
            VInstr::VBcntU32B32 { d, s0, s1 } => {
                let (s0, mut s1) = (map_src(s0), map_src(s1));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(s1);
                st.flush_waits(v0 || v1, l0 || l1);
                if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: s1 }));
                    s1 = Src::V(scratch_v);
                }
                st.concrete.push((None, None, Instr::VBcntU32B32 { d: map_v(d), s0, s1 }));
            }
            VInstr::VCmpF32Special { ordered, d, s0, s1 } => {
                let (s0, mut s1) = (map_src(s0), map_src(s1));
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(s1);
                st.flush_waits(v0 || v1, l0 || l1);
                if is_lit(s0) && is_lit(s1) && s0 != s1 {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: s1 }));
                    s1 = Src::V(scratch_v);
                }
                st.concrete.push((None, None, Instr::VCmpF32Special { ordered, d: map_s(d), s0, s1 }));
            }
            VInstr::VDot4 { signed_a, signed_b, d, s0, s1, s2 } => {
                let s0 = map_src(s0);
                let mut rs1 = map_src(s1);
                let mut rs2 = map_src(s2);
                let (v0, l0) = st.check_src(s0);
                let (v1, l1) = st.check_src(rs1);
                let (v2, l2) = st.check_src(rs2);
                st.flush_waits(v0 || v1 || v2, l0 || l1 || l2);
                let lit0 = is_lit(s0).then_some(s0);
                if is_lit(rs1) && lit0.is_some_and(|k| k != rs1) {
                    used_scratch_v = true;
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: scratch_v, s0: rs1 }));
                    rs1 = Src::V(scratch_v);
                }
                if is_lit(rs2) && (lit0.is_some_and(|k| k != rs2) || (is_lit(rs1) && rs1 != rs2)) {
                    let dv = map_v(d);
                    st.concrete.push((None, None, Instr::Vop1 { op: Vop1Op::Mov, d: dv, s0: rs2 }));
                    rs2 = Src::V(dv);
                }
                st.concrete.push((None, None, Instr::VDot4 { signed_a, signed_b, d: map_v(d), s0, s1: rs1, s2: rs2 }));
            }
            VInstr::GlobalAtomic { op, d, vaddr, vdata, saddr, offset } => {
                let (d, vaddr, vdata, saddr) = (map_v(d), map_v(vaddr), map_v(vdata), map_s(saddr));
                let vm = st.pend_vm_v.contains(&vaddr.0)
                    || st.pend_vm_v.contains(&(vaddr.0 + 1))
                    || st.pend_vm_v.contains(&vdata.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0)
                    || st.pend_lgkm_v.contains(&vdata.0)
                    || (saddr != SReg::NULL && (st.pend_lgkm_s.contains(&saddr.0) || st.pend_lgkm_s.contains(&(saddr.0 + 1))));
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::GlobalAtomic { op, d, vaddr, vdata, saddr, offset }));
                st.pend_vm_v.insert(d.0);
            }
            VInstr::DsAtomic { op, d, vaddr, vdata, vdata2, offset } => {
                let (d, vaddr, vdata, vdata2) = (map_v(d), map_v(vaddr), map_v(vdata), map_v(vdata2));
                let vm = st.pend_vm_v.contains(&vaddr.0) || st.pend_vm_v.contains(&vdata.0) || st.pend_vm_v.contains(&vdata2.0);
                let lg = st.pend_lgkm_v.contains(&vaddr.0) || st.pend_lgkm_v.contains(&vdata.0) || st.pend_lgkm_v.contains(&vdata2.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::DsAtomic { op, d, vaddr, vdata, vdata2, offset }));
                st.pend_lgkm_v.insert(d.0);
            }
            VInstr::LdsParamLoad { d, attr, chan, wait_vdst } => {
                let d = map_v(d);
                st.concrete.push((None, None, Instr::LdsParamLoad { d, attr, chan, wait_vdst }));
                st.pend_lgkm_v.insert(d.0);
            }
            VInstr::VInterpP10F32 { d, p, attr, j, wait_exp } => {
                let (d, p, attr, j) = (map_v(d), map_v(p), map_v(attr), map_v(j));
                let vm = st.pend_vm_v.contains(&p.0) || st.pend_vm_v.contains(&attr.0) || st.pend_vm_v.contains(&j.0);
                let lg = st.pend_lgkm_v.contains(&p.0) || st.pend_lgkm_v.contains(&attr.0) || st.pend_lgkm_v.contains(&j.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::VInterpP10F32 { d, p, attr, j, wait_exp }));
            }
            VInstr::VInterpP2F32 { d, p, attr_hi, p10, wait_exp } => {
                let (d, p, attr_hi, p10) = (map_v(d), map_v(p), map_v(attr_hi), map_v(p10));
                let vm = st.pend_vm_v.contains(&p.0) || st.pend_vm_v.contains(&attr_hi.0) || st.pend_vm_v.contains(&p10.0);
                let lg = st.pend_lgkm_v.contains(&p.0) || st.pend_lgkm_v.contains(&attr_hi.0) || st.pend_lgkm_v.contains(&p10.0);
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::VInterpP2F32 { d, p, attr_hi, p10, wait_exp }));
            }
            VInstr::Exp { target, chans, en, done } => {
                let c = [map_v(chans[0]), map_v(chans[1]), map_v(chans[2]), map_v(chans[3])];
                let vm = (0..4).any(|k| ((en >> k) & 1 != 0) && st.pend_vm_v.contains(&c[k].0));
                let lg = (0..4).any(|k| ((en >> k) & 1 != 0) && st.pend_lgkm_v.contains(&c[k].0));
                st.flush_waits(vm, lg);
                st.concrete.push((None, None, Instr::Exp { target, chans: c, en, done }));
            }
        }
    }

    let concrete = st.concrete;

    // Compute byte offsets of labels, strip label placeholders, and resolve branch `simm16`.
    let mut lbl_byte_pos: BTreeMap<u32, usize> = BTreeMap::new();
    let mut byte_pos = 0usize;
    let mut code: Vec<Instr> = Vec::with_capacity(concrete.len());
    let mut branch_targets: Vec<(usize, usize, u32)> = Vec::new();
    for (lbl, target, ins) in concrete {
        if let Some(id) = lbl {
            lbl_byte_pos.insert(id, byte_pos);
            continue;
        }
        let idx = code.len();
        if let Some(t) = target {
            branch_targets.push((idx, byte_pos, t));
        }
        byte_pos += instr_bytes(&ins);
        code.push(ins);
    }
    for (idx, br_byte, t) in branch_targets {
        let tgt_byte = *lbl_byte_pos.get(&t).ok_or(Error::BadId(t))?;
        let rel_dwords = (tgt_byte as isize - (br_byte as isize + 4)) / 4;
        let simm16 = i16::try_from(rel_dwords).map_err(|_| Error::Shape("branch offset overflow"))?;
        code[idx] = match code[idx] {
            Instr::Branch(_) => Instr::Branch(simm16),
            Instr::CBranchExecz(_) => Instr::CBranchExecz(simm16),
            other => other,
        };
    }

    // Pad with `s_code_end` to 256-byte boundary (AMD GFX11 instruction prefetch / cache line).
    let mut bytes = gfx1151::assemble(&code);
    while bytes.len() % 256 != 0 {
        code.push(Instr::CodeEnd);
        bytes.extend_from_slice(&gfx1151::encode(&Instr::CodeEnd).0[0].to_le_bytes());
    }

    let final_vgprs = vgprs + u32::from(used_scratch_v);
    let rsrc = compute_pgm_rsrc(final_vgprs, l.shared_bytes, 2, tgid_mask, tidig_comp_cnt, true);
    bindings.sort_unstable();
    bindings.dedup();
    Ok(RadeonKernel {
        code,
        bytes,
        rsrc,
        vgprs: final_vgprs,
        sgprs,
        user_sgprs: 2,
        tgid_mask,
        tidig_comp_cnt,
        wave32: true,
        local_size: l.local,
        bindings,
        push_bytes: l.push_bytes,
        shared_bytes: l.shared_bytes,
        barriers: l.barriers,
        stage: l.stage,
        input_locations: l.input_locs.len() as u32,
        output_locations: l.output_locs.len() as u32,
        uses_kill: l.uses_kill,
        has_position: l.has_position,
    })
}

struct EmitState {
    concrete: Vec<(Option<u32>, Option<u32>, Instr)>,
    pend_lgkm_s: BTreeSet<u8>,
    pend_lgkm_v: BTreeSet<u8>,
    pend_vm_v: BTreeSet<u8>,
    pend_ds_store: bool,
    pend_gl_store: bool,
}

impl EmitState {
    fn new(cap: usize) -> Self {
        Self {
            concrete: Vec::with_capacity(cap),
            pend_lgkm_s: BTreeSet::new(),
            pend_lgkm_v: BTreeSet::new(),
            pend_vm_v: BTreeSet::new(),
            pend_ds_store: false,
            pend_gl_store: false,
        }
    }

    fn flush_waits(&mut self, need_vm: bool, need_lgkm: bool) {
        if need_vm && need_lgkm {
            self.concrete.push((None, None, Instr::WaitCnt(WaitCnt::ALL0)));
            self.pend_vm_v.clear();
            self.pend_lgkm_s.clear();
            self.pend_lgkm_v.clear();
            self.pend_ds_store = false;
        } else if need_vm {
            self.concrete.push((None, None, Instr::WaitCnt(WaitCnt::VMCNT0)));
            self.pend_vm_v.clear();
        } else if need_lgkm {
            self.concrete.push((None, None, Instr::WaitCnt(WaitCnt::LGKMCNT0)));
            self.pend_lgkm_s.clear();
            self.pend_lgkm_v.clear();
            self.pend_ds_store = false;
        }
    }

    fn flush_all_loads(&mut self) {
        let need_vm = !self.pend_vm_v.is_empty();
        let need_lgkm = !self.pend_lgkm_s.is_empty() || !self.pend_lgkm_v.is_empty() || self.pend_ds_store;
        self.flush_waits(need_vm, need_lgkm);
    }

    fn check_src(&self, s: Src) -> (bool, bool) {
        match s {
            Src::S(r) => (false, self.pend_lgkm_s.contains(&r.0)),
            Src::V(v) => (self.pend_vm_v.contains(&v.0), self.pend_lgkm_v.contains(&v.0)),
            Src::Imm(_) => (false, false),
        }
    }
}

fn allocate_with_reserved(
    ranges: &[Option<(usize, usize)>],
    widths: &[u8],
    slots: usize,
    len: usize,
    reserved: Option<(usize, usize, usize)>,
) -> Result<(Vec<u8>, u32), Error> {
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); len + 1];
    for (v, r) in ranges.iter().enumerate() {
        if let Some((a, _)) = r {
            starts[*a].push(v);
        }
    }
    let mut phys = vec![0u8; ranges.len()];
    let mut owner: Vec<Option<usize>> = vec![None; slots];
    let mut high = if let Some((reg, count, end)) = reserved {
        if end > 0 && count > 0 {
            for r in reg..reg + count {
                owner[r] = Some(usize::MAX);
            }
            reg + count
        } else {
            0
        }
    } else {
        0
    };
    for (i, st) in starts.iter().enumerate() {
        if let Some((reg, count, end)) = reserved {
            if i >= end {
                for r in reg..reg + count {
                    if owner[r] == Some(usize::MAX) {
                        owner[r] = None;
                    }
                }
            }
        }
        for o in owner.iter_mut() {
            if let Some(v) = *o {
                if v != usize::MAX && ranges[v].map_or(true, |r| r.1 <= i && r.0 != i) {
                    *o = None;
                }
            }
        }
        for &v in st {
            let w = widths[v] as usize;
            let align = if w >= 2 { w.min(4) } else { 1 };
            let mut r = 0;
            let mut found = None;
            while r + w <= slots {
                if (r..r + w).all(|x| owner[x].is_none()) {
                    found = Some(r);
                    break;
                }
                r += align;
            }
            let r = found.ok_or(Error::Shape("out of VGPRs"))?;
            for x in r..r + w {
                owner[x] = Some(v);
            }
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high as u32))
}
