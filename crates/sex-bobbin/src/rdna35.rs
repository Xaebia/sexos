// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SPIR-V compute shaders to RDNA 3.5 (`gfx1151`, Wave32) machine code.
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
    self, compute_pgm_rsrc, instr_bytes, Cmp, Instr, MemWidth, RadeonKernel, SReg, Sop1Op,
    Sop2Op, Src, VReg, Vop1Op, Vop2Op, WaitCnt,
};
use crate::spirv::{
    builtin, deco, op, storage, Error, Module, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE,
    GLSL_COS, GLSL_EXP, GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_SIN,
    GLSL_UNPACK_HALF_2X16,
};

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
    BufPtr { binding: u32, index: Opnd, stride: u32, offset: u32 },
    PushPtr { offset: u32 },
    BuiltinPtr { kind: u32 },
    BuiltinCompPtr { kind: u32, comp: u32 },
    BuiltinVec { kind: u32 },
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
    Other,
}

#[derive(Default)]
struct Decos {
    binding: Option<u32>,
    set: Option<u32>,
    builtin: Option<u32>,
    stride: Option<u32>,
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
}

struct Lower {
    tys: BTreeMap<u32, Ty>,
    consts: BTreeMap<u32, u32>,
    bool_consts: BTreeMap<u32, bool>,
    const_composites: BTreeMap<u32, Vec<u32>>,
    decos: BTreeMap<u32, Decos>,
    member_offsets: BTreeMap<(u32, u32), u32>,
    vars: BTreeMap<u32, (u32, u32)>,
    vals: BTreeMap<u32, Val>,
    glsl: Option<u32>,
    local: [u32; 3],
    code: Vec<VInstr>,
    next_vv: u32,
    vv_widths: Vec<u8>,
    next_vs: u32,
    /// Fixed prologue SGPRs assigned for buffer bases (64-bit pairs), push constants,
    /// and `gl_NumWorkGroups`.
    buf_sgprs: BTreeMap<u32, SReg>,
    push_sgprs: BTreeMap<u32, SReg>,
    num_groups_sgprs: BTreeMap<u32, SReg>,
    tgid_used: [bool; 3],
    tid_used: [bool; 3],
    tgid_sgprs: [Option<SReg>; 3],
    tid_vregs: [Option<VV>; 3],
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

    fn buf_base(&mut self, binding: u32) -> Result<SReg, Error> {
        if let Some(&s) = self.buf_sgprs.get(&binding) {
            return Ok(s);
        }
        let s = self.alloc_fixed_sgpr(2, 2)?;
        self.buf_sgprs.insert(binding, s);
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
        if comp > 2 {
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

    fn buf_address(&mut self, binding: u32, index: Opnd, stride: u32, offset: u32) -> Result<(VV, VS, i16), Error> {
        let base_s = self.buf_base(binding)?;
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

    let mut block = 0usize;
    let mut cur_blk_lbl = 0u32;
    let mut first_label = true;
    for &(at, unrolled) in &seq {
        let (opc, a) = &body[at];
        let opc = *opc;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        let next = order.get(block).copied();
        if unrolled {
            match opc {
                op::LABEL => {
                    cur_blk_lbl = a.first().copied().unwrap_or(0);
                    block = label_no[at];
                    continue;
                }
                op::LOOP_MERGE | op::BRANCH_CONDITIONAL | op::BRANCH => continue,
                _ => {}
            }
        }
        match opc {
            op::LABEL => {
                let id = arg(0)?;
                cur_blk_lbl = id;
                block = label_no[at];
                if first_label {
                    first_label = false;
                    continue;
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
                        if let Some(copies) = phi_in.get(&(cur_blk_lbl, merge)) {
                            emit_phi_copies_rdna(l, copies, &phi_slots)?;
                        }
                    } else if f == merge {
                        if let Some(copies) = phi_in.get(&(cur_blk_lbl, merge)) {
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
                if let Some(copies) = phi_in.get(&(cur_blk_lbl, target)) {
                    emit_phi_copies_rdna(l, copies, &phi_slots)?;
                }
                // Selection arm ends with `OpBranch merge`; fall through into else/merge.
                let is_sel_end = matches!(l.ctrl.last(), Some(CtrlFrame::Selection { merge, .. }) if *merge == target);
                if !is_sel_end && Some(target) != next {
                    l.emit(VInstr::Branch(target));
                }
            }
            op::RETURN if callee => return Ok(None),
            op::RETURN_VALUE => {
                if !callee {
                    return Err(Error::Shape("OpReturnValue in entry point"));
                }
                return Ok(Some(l.get(arg(0)?)?));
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
            op::GROUP_NON_UNIFORM_F_ADD => {
                let (scope, group) = (l.consts.get(&arg(2)?).copied(), arg(3)?);
                if scope != Some(3) || group != 0 {
                    return Err(Error::Shape("subgroup add (only subgroup scope, reduce)"));
                }
                if l.local.iter().product::<u32>() % 32 != 0 {
                    return Err(Error::Shape("subgroup add needs whole 32-lane waves"));
                }
                let x = l.get(arg(4)?)?;
                let mut v = l.to_v(x)?;
                for swap in [16u8, 8, 4, 2, 1] {
                    let t = l.new_vv(1);
                    l.emit(VInstr::DsSwizzleSwap { d: t, vsrc: v, swap });
                    let sum = l.new_vv(1);
                    l.emit(VInstr::Vop2 {
                        op: Vop2Op::AddF32,
                        d: sum,
                        s0: VSrc::V(v),
                        s1: VSrc::V(t),
                        s2: None,
                    });
                    v = sum;
                }
                l.vals.insert(arg(1)?, Val::V(v));
            }
            op::LOAD => {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                let v = match l.get(ptr)? {
                    Val::BufPtr { binding, index, stride, offset } => {
                        l.scalar32(ty)?;
                        let (vaddr, saddr, off) = l.buf_address(binding, index, stride, offset)?;
                        let d = l.new_vv(1);
                        l.emit(VInstr::GlobalLoad {
                            width: MemWidth::B32,
                            d,
                            vaddr,
                            saddr,
                            offset: off,
                        });
                        Val::V(d)
                    }
                    Val::PushPtr { offset } => {
                        l.scalar32(ty)?;
                        if offset + 4 > abi::PUSH_MAX {
                            return Err(Error::Shape("push constants above 128 bytes"));
                        }
                        l.push_bytes = l.push_bytes.max(offset + 4);
                        let s = l.push_sgpr(offset)?;
                        Val::S(VS::Phys(s))
                    }
                    Val::BuiltinPtr { kind: builtin::SUBGROUP_LOCAL_INVOCATION_ID } => {
                        l.builtin_comp(builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)?
                    }
                    Val::BuiltinPtr { kind } => Val::BuiltinVec { kind },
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
            op::STORE => {
                let (ptr, obj) = (arg(0)?, arg(1)?);
                match l.get(ptr)? {
                    Val::BufPtr { binding, index, stride, offset } => {
                        let v = l.get(obj)?;
                        let vdata = l.to_v(v)?;
                        let (vaddr, saddr, off) = l.buf_address(binding, index, stride, offset)?;
                        l.emit(VInstr::GlobalStore {
                            width: MemWidth::B32,
                            vaddr,
                            vdata,
                            saddr,
                            offset: off,
                        });
                    }
                    Val::VarPtr { var, comp } => {
                        let v = l.get(obj)?;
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
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
                let (id, base) = (arg(1)?, arg(2)?);
                let idx = &a[3..];
                let v = match l.get(base)? {
                    Val::BufPtr { binding, .. } => {
                        let var_ty = l.vars.get(&base).map(|v| v.0).ok_or(Error::Shape("buffer chain base"))?;
                        let member = *idx.first().and_then(|i| l.consts.get(i)).ok_or(Error::Shape("buffer member"))?;
                        let mty = match l.tys.get(&var_ty) {
                            Some(Ty::Struct { members }) => *members.get(member as usize).ok_or(Error::Shape("member"))?,
                            _ => return Err(Error::Shape("buffer block")),
                        };
                        let offset = l.member_offsets.get(&(var_ty, member)).copied().unwrap_or(0);
                        match (l.tys.get(&mty).cloned(), idx.len()) {
                            (_, 1) => Val::BufPtr { binding, index: Opnd::K(0), stride: 0, offset },
                            (Some(Ty::Array { elem }), 2) => {
                                let stride = l.decos.get(&mty).and_then(|d| d.stride).ok_or(Error::Shape("ArrayStride"))?;
                                l.scalar32(elem)?;
                                let index = match l.get(idx[1])? {
                                    Val::K(k) => Opnd::K(k),
                                    Val::V(vv) => Opnd::V(vv),
                                    Val::S(s) => Opnd::S(s),
                                    other => Opnd::V(l.to_v(other)?),
                                };
                                Val::BufPtr { binding, index, stride, offset }
                            }
                            _ => return Err(Error::Shape("buffer access chain")),
                        }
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
                l.vals.insert(id, v);
            }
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
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = binop_int(l, opc, x, y)?;
                l.vals.insert(arg(1)?, v);
            }
            op::F_DIV => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let sy = l.to_vsrc(y)?;
                let r = l.new_vv(1);
                l.emit(VInstr::Vop1 { op: Vop1Op::RcpF32, d: r, s0: sy });
                let d = if matches!(x, Val::K(0x3f80_0000)) {
                    r
                } else {
                    let sx = l.to_vsrc(x)?;
                    let prod = l.new_vv(1);
                    l.emit(VInstr::Vop2 { op: Vop2Op::MulF32, d: prod, s0: sx, s1: VSrc::V(r), s2: None });
                    prod
                };
                l.vals.insert(arg(1)?, Val::V(d));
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
            op::U_CONVERT | op::S_CONVERT | op::F_CONVERT => {
                let v = l.get(arg(2)?)?;
                l.vals.insert(arg(1)?, v);
            }
            op::SOURCE | op::SOURCE_EXTENSION | op::NAME | op::MEMBER_NAME | op::LINE | op::NO_LINE => {}
            other => return Err(Error::Unsupported(other)),
        }
    }
    Ok(None)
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
    let m = Module::parse(words)?;
    let mut l = Lower {
        tys: BTreeMap::new(),
        consts: BTreeMap::new(),
        bool_consts: BTreeMap::new(),
        const_composites: BTreeMap::new(),
        decos: BTreeMap::new(),
        member_offsets: BTreeMap::new(),
        vars: BTreeMap::new(),
        vals: BTreeMap::new(),
        glsl: None,
        local: [1, 1, 1],
        code: Vec::new(),
        next_vv: 0,
        vv_widths: Vec::new(),
        next_vs: 0,
        buf_sgprs: BTreeMap::new(),
        push_sgprs: BTreeMap::new(),
        num_groups_sgprs: BTreeMap::new(),
        tgid_used: [false; 3],
        tid_used: [false; 3],
        tgid_sgprs: [None; 3],
        tid_vregs: [None; 3],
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
                if arg(0)? == EXEC_MODEL_GL_COMPUTE && entry.is_none() {
                    entry = Some(arg(1)?);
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
                l.tys.insert(arg(0)?, Ty::Vector { n: arg(2)? });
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
            op::CONSTANT => {
                l.consts.insert(arg(1)?, arg(2)?);
            }
            op::CONSTANT_TRUE => {
                l.bool_consts.insert(arg(1)?, true);
            }
            op::CONSTANT_FALSE => {
                l.bool_consts.insert(arg(1)?, false);
            }
            op::CONSTANT_NULL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                if matches!(l.tys.get(&ty), Some(Ty::Bool)) {
                    l.bool_consts.insert(id, false);
                } else {
                    l.consts.insert(id, 0);
                }
            }
            op::CONSTANT_COMPOSITE => {
                let id = arg(1)?;
                l.const_composites.insert(id, a[2..].to_vec());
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

    let mut bindings = Vec::new();
    let vars: Vec<(u32, (u32, u32))> = l.vars.iter().map(|(k, v)| (*k, *v)).collect();
    for (id, (pointee, class)) in vars {
        let d = l.decos.get(&id);
        match class {
            storage::STORAGE_BUFFER | storage::UNIFORM => {
                let binding = d.and_then(|d| d.binding).ok_or(Error::Shape("buffer without binding"))?;
                if d.and_then(|d| d.set).unwrap_or(0) != 0 {
                    return Err(Error::Shape("only descriptor set 0"));
                }
                if binding >= abi::MAX_BINDINGS {
                    return Err(Error::Shape("binding above 31"));
                }
                bindings.push(binding);
                l.vals.insert(id, Val::BufPtr { binding, index: Opnd::K(0), stride: 0, offset: 0 });
                let _ = pointee;
            }
            storage::PUSH_CONSTANT => {
                l.vals.insert(id, Val::PushPtr { offset: 0 });
            }
            storage::INPUT => {
                let kind = d.and_then(|d| d.builtin).ok_or(Error::Shape("input without BuiltIn"))?;
                l.vals.insert(id, Val::BuiltinPtr { kind });
            }
            storage::WORKGROUP => {
                let (elem, n) = match l.tys.get(&pointee) {
                    Some(Ty::Array { elem }) => (*elem, *l.array_len.get(&pointee).ok_or(Error::Shape("shared array length"))?),
                    _ => return Err(Error::Shape("shared variable must be array of 32-bit scalars")),
                };
                l.scalar32(elem)?;
                l.shared.insert(id, l.shared_bytes);
                l.shared_bytes = (l.shared_bytes + 4 * n + 15) & !15;
                l.vals.insert(id, Val::SharedArr { var: id });
            }
            _ => return Err(Error::Shape("unsupported storage class")),
        }
    }

    let (_, body) = funcs.get(&entry.unwrap_or(0)).ok_or(Error::NoComputeEntry)?;
    run_body(&mut l, &funcs, body, false)?;
    let exit_lbl = l.exit_lbl;
    l.label_at.insert(exit_lbl, l.code.len());
    l.emit(VInstr::Label(exit_lbl));
    l.emit(VInstr::Endpgm);

    // Build prologue: SMEM loads for root table fields + unpack v0 local_invocation_id.
    let mut prologue = Vec::new();
    for (&binding, &s) in &l.buf_sgprs {
        prologue.push(VInstr::SLoad {
            width: MemWidth::B64,
            d: VS::Phys(s),
            sbase: VS::Phys(SReg(0)),
            offset: (abi::BUFFERS + 8 * binding as u16) as i32,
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
            VInstr::GlobalLoad { saddr, .. } | VInstr::GlobalStore { saddr, .. } => {
                *saddr = patch_s(*saddr);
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
        .rposition(|ins| matches!(ins, VInstr::Vop2 { s1: VSrc::PhysV(VReg(0)), .. } | VInstr::VBfeU32 { s0: VSrc::PhysV(VReg(0)), .. }))
        .map(|pos| pos + 1)
        .unwrap_or(0);
    // Allocate VGPRs in 0..255; if `tid_unpack_end > 0`, reserve `v0` across `0..tid_unpack_end`
    // by adding a dummy slot or shifting `phys_v` by 1 during `0..tid_unpack_end`.
    let (v_map, v_high) = allocate_with_reserved(
        &v_ranges,
        &l.vv_widths,
        255,
        all_code.len(),
        if tid_unpack_end > 0 { Some((0, 0, tid_unpack_end)) } else { None },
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
    let mut high = if let Some((reg, _, end)) = reserved {
        if end > 0 {
            owner[reg] = Some(usize::MAX);
            reg + 1
        } else {
            0
        }
    } else {
        0
    };
    for (i, st) in starts.iter().enumerate() {
        if let Some((reg, _, end)) = reserved {
            if i >= end && owner[reg] == Some(usize::MAX) {
                owner[reg] = None;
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
