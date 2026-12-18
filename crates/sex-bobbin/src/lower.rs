// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SPIR-V (Khronos SPIR-V v1.6) compute and graphics shaders to Ampere (`sm_86`)
//! SASS machine code.
//!
//! Named sources:
//! - Khronos SPIR-V v1.6 specification & GLSL.std.450 extended instruction set
//! - Mesa 25.0.3 NAK (`src/nouveau/compiler/nak`, MIT License) for SM86 lowering patterns
//! - NVIDIA `open-gpu-doc` commit `9fdf5c4062007929d9f4e6cbad9c9771fe61b880`
//!   (`clc797sph.h`, MIT License) for the `0x50`/`0x80`-byte Ampere 3D SPH header
//! - NVIDIA `nvidia-cuda-nvdisasm` oracle (`scripts/satin_host_gate.sh`).
//!
//! One entry point (calls inlined). `if` blocks run as predicated code (`if (...)
//! return;` as an early `EXIT`); structured loops are real branches, each wrapped in a
//! BSSY/BSYNC convergence barrier so the warp reconverges before barriers and shuffles.
//! 32-bit integer and float arithmetic, storage buffers, push constants, shared memory,
//! `barrier()`, `subgroupAdd` and the compute built-ins. Loops of 8 trips or fewer
//! with a constant count are unrolled; then CSE, copy propagation, FMA and IADD3
//! fusion, dead-code removal and loop-invariant hoisting run on virtual registers
//! before scheduling and allocation. Nested `if`, break/continue,
//! phis, atomics and 16-bit types are later stages in
//! `docs/SATIN_VULKAN_COMPUTE_PLAN_2026_11_29.md`.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::abi;
use crate::sched;
use crate::sm86::{self, AtomicOp, AtomicTy, Cmp, Ctl, Instr, Mem, Mufu, OpR, ReduxOp, ShflMode, SrcR, VoteMode};
use crate::sph::{Sph, SPH_BYTES};
use crate::spirv::{
    builtin, deco, op, storage, Error, Module, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE,
    EXEC_MODEL_VERTEX, EXEC_MODE_LOCAL_SIZE, GLSL_CEIL, GLSL_COS, GLSL_CROSS, GLSL_DISTANCE,
    GLSL_EXP, GLSL_EXP2, GLSL_FABS, GLSL_FCLAMP, GLSL_FLOOR, GLSL_FMA, GLSL_FMAX, GLSL_FMIN,
    GLSL_FMIX, GLSL_FRACT, GLSL_INVERSE_SQRT, GLSL_LENGTH, GLSL_LOG, GLSL_LOG2, GLSL_NORMALIZE,
    GLSL_PACK_HALF_2X16, GLSL_POW, GLSL_REFLECT, GLSL_ROUND, GLSL_SABS, GLSL_SCLAMP, GLSL_SIN,
    GLSL_SMAX, GLSL_SMIN, GLSL_SMOOTHSTEP, GLSL_SQRT, GLSL_UCLAMP, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF_2X16,
};

/// A virtual register: a value and which 32-bit word of it.
pub type VReg = (u32, u8);
const VRZ: VReg = (u32::MAX, 0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Fragment,
}

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int { signed: bool, width: u32 },
    Float { width: u32 },
    Vector { elem: u32, n: u32 },
    Matrix { col_ty: u32, cols: u32 },
    Array { elem: u32 },
    Struct { members: Vec<u32> },
    Ptr { storage: u32, pointee: u32 },
    Image,
    Sampler,
    SampledImage,
    Other,
}

#[derive(Clone, Copy, Debug)]
enum Val {
    R(VReg),
    /// 64-bit value (two consecutive 32-bit registers: `(v, 0)` low, `(v, 1)` high).
    R64(VReg),
    K(u32),
    K64(u64),
    BoolK(bool),
    /// A word of the root constant buffer (c[0x0][off]).
    Cb(u16),
    P(u8),
    /// A storage-buffer element: set, binding, element index, element stride, byte offset, pointee type.
    BufPtr { set: u32, binding: u32, index: Opnd, stride: u32, offset: u32, pointee: u32 },
    /// A `PhysicalStorageBuffer` (or resolved 64-bit GPU VA) pointer: base 64-bit reg + byte offset + pointee type.
    AddrPtr { addr: VReg, offset: u32, pointee: u32 },
    PushPtr { offset: u32, pointee: u32 },
    BuiltinPtr { kind: u32 },
    BuiltinCompPtr { kind: u32, comp: u32 },
    BuiltinVec { kind: u32 },
    /// Graphics stage input / output (`Location` attribute).
    StageInPtr { attr: u32, comp: u32, flat: bool, pointee: u32 },
    StageOutPtr { attr: u32, var: u32, comp: u32, pointee: u32 },
    /// A function-local variable (or component / dynamic index into it).
    VarPtr { var: u32, comp: u32, dyn_idx: Option<VReg>, pointee: u32 },
    /// A shared-memory array/variable, or an indexed element of it.
    SharedArr { var: u32, pointee: u32 },
    SharedPtr { base: u32, index: Opnd, stride: u32, offset: u32, pointee: u32 },
    /// Image / SampledImage descriptor slot (in `abi::IMAGES`).
    ImageVal { slot: u16, image_ty: u32 },
    SamplerVal,
    /// A vector of up to four 32-bit values (or f16 values in separate VRegs for uniform ops).
    Vec { n: u8, r: [VReg; 4] },
    /// A 64-bit vector of 2..4 components.
    Vec64 { n: u8, r: [VReg; 4] },
    /// A column-major matrix (up to 4x4 32-bit floats).
    Mat { cols: u8, rows: u8, r: [VReg; 16] },
}

const ALL: u32 = u32::MAX;

/// Predicates are virtual until allocation. SPIR-V conditions get ids from 0 and share
/// P0..P5 by live range; P6 (`P_DIV`) is fixed for compiler sequences (division, 64-bit carry,
/// switch comparisons, dynamic local vector indexing).
const VP_USER_MAX: u8 = 252;
const P_DIV: u8 = 254;
const P_DIV_BIG: u8 = 253;
const P_DIV_FIX: u8 = 252;
const VPT: u8 = 255;
const USER_PREDS: u8 = 6;
/// log2(e), for exp(x) = 2^(x log2 e).
const LOG2E: u32 = 0x3fb8_aa3b;
/// 1 / (2 pi): MUFU.SIN and MUFU.COS take revolutions.
const INV_2PI: u32 = 0x3e22_f983;

type Body = Vec<(u16, Vec<u32>)>;
type Funcs = BTreeMap<u32, (Vec<u32>, Body)>;

#[derive(Clone, Copy, Debug)]
enum Opnd {
    R(VReg),
    K(u32),
}

/// The compiled program and what the driver must set up to launch it.
pub struct Kernel {
    pub code: Vec<Instr>,
    pub bytes: Vec<u8>,
    pub stage: ShaderStage,
    /// Registers per thread for the QMD / shader state.
    pub regs: u32,
    pub local_size: [u32; 3],
    /// Storage-buffer bindings in descriptor set 0 the root table must fill.
    pub bindings: Vec<u32>,
    /// Multi-set descriptor `(set, binding)` pairs (`set > 0`).
    pub set_bindings: Vec<(u32, u32)>,
    /// Image/sampler `(set, binding)` slots mapped into `abi::IMAGES`.
    pub image_bindings: Vec<(u32, u32)>,
    /// Bytes of push constants read.
    pub push_bytes: u32,
    /// Shared memory per workgroup, and named barriers used (0 or 1).
    pub shared_bytes: u32,
    /// Per-thread local memory bytes (register spills / dynamic local arrays).
    pub local_bytes: u32,
    pub barriers: u32,
    /// Bitmasks of graphics `Location` inputs and outputs (`0..32`).
    pub input_locations: u32,
    pub output_locations: u32,
    /// Ampere 128-byte (`0x80`) 3D Shader Program Header (`NVC797_SPHV4T1`/`T2`,
    /// whose first `0x50` bytes hold the core SPH fields); zeroed for compute.
    pub sph: Sph,
}

impl Kernel {
    /// Returns graphics program upload bytes: 128-byte SPH (`0x50` core + `0x30`
    /// V4 alignment/VMAP tail) followed immediately by SM86 SASS (`Compute` returns
    /// raw SASS bytes unchanged).
    pub fn program_bytes_with_sph(&self) -> Vec<u8> {
        if self.stage == ShaderStage::Compute {
            return self.bytes.clone();
        }
        let mut out = Vec::with_capacity(SPH_BYTES + self.bytes.len());
        out.extend_from_slice(&self.sph.to_bytes());
        out.extend_from_slice(&self.bytes);
        out
    }
}

#[derive(Clone, Copy)]
struct VInstr {
    pred: Option<(u8, bool)>,
    op: OpR<VReg>,
    /// For BRA and BSSY: the label whose position becomes the offset.
    target: Option<u32>,
}

#[derive(Default)]
struct Decos {
    binding: Option<u32>,
    set: Option<u32>,
    builtin: Option<u32>,
    stride: Option<u32>,
    matrix_stride: Option<u32>,
    location: Option<u32>,
    flat: bool,
    no_perspective: bool,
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
    vars: BTreeMap<u32, (u32, u32)>, // id -> (pointee type, storage class)
    vals: BTreeMap<u32, Val>,
    glsl: Option<u32>,
    local: [u32; 3],
    code: Vec<VInstr>,
    next_val: u32,
    widths: Vec<u8>,
    next_pred: u8,
    pred: Option<(u8, bool)>,
    label_pred: BTreeMap<u32, Option<(u8, bool)>>,
    pending_merge: Option<u32>,
    /// Root-table offset of each set-0 storage buffer's 64-bit base address.
    bases: BTreeMap<u32, u16>,
    /// Set > 0 descriptor `(set, binding)` -> preloaded 64-bit base register pair (or root slot).
    set_bindings: Vec<(u32, u32)>,
    /// Image/sampler `(set, binding)` -> slot index in `abi::IMAGES` (0..16).
    image_slots: BTreeMap<(u32, u32), u16>,
    image_bindings: Vec<(u32, u32)>,
    /// Variable id -> image slot.
    var_images: BTreeMap<u32, (u16, u32)>,
    builtin_cache: BTreeMap<(u32, u32), VReg>,
    push_bytes: u32,
    /// Registers of function-local variables, one per scalar component.
    fvars: BTreeMap<u32, Vec<VReg>>,
    /// Local-memory byte offsets for function-local large arrays (`n > 4`).
    local_arrays: BTreeMap<u32, (u32, u32)>, // var -> (base_byte_off, elem_stride)
    local_bytes: u32,
    /// Graphics stage output variables (location, base_attr, components) -> VRegs.
    stage_outs: Vec<(u32, u32, Vec<VReg>)>,
    /// Bitmasks and SPH metadata for graphics shaders.
    input_locations: u32,
    output_locations: u32,
    uses_vertex_id: bool,
    uses_instance_id: bool,
    uses_frag_coord: bool,
    writes_position: bool,
    writes_depth: bool,
    uses_kill: bool,
    depth: u32,
    /// Workgroup (shared) arrays: id -> byte offset; and the bytes used.
    shared: BTreeMap<u32, u32>,
    shared_bytes: u32,
    barriers: u32,
    array_len: BTreeMap<u32, u32>,
    /// Code position of each label, and the loops as (first, last) code positions.
    label_at: BTreeMap<u32, usize>,
    loops: Vec<(usize, usize)>,
    loop_depth: u32,
    /// Next synthetic label id (for critical-edge phi trampolines).
    next_synth_lbl: u32,
    /// What local-variable components hold here, and under which predicate.
    known: BTreeMap<(u32, u32), (Val, Option<(u8, bool)>)>,
    signed_zeros: bool,
    no_contract: BTreeSet<u32>,
    precise: BTreeSet<u32>,
    sums: BTreeMap<VReg, (VReg, u32)>,
    addr_cache: BTreeMap<(u32, VReg, u32, Option<(u8, bool)>), u32>,
    /// `f16` typed SPIR-V value ids, so we know precision for arithmetic & conversions.
    val_types: BTreeMap<u32, u32>,
}

impl Lower {
    fn val(&mut self, width: u8) -> u32 {
        let v = self.next_val;
        self.next_val += 1;
        self.widths.push(width);
        v
    }
    fn synth_label(&mut self) -> u32 {
        let l = self.next_synth_lbl;
        self.next_synth_lbl += 1;
        l
    }
    fn emit(&mut self, op: OpR<VReg>) {
        self.code.push(VInstr { pred: self.pred, op, target: None });
    }
    fn emit_unpredicated(&mut self, op: OpR<VReg>) {
        self.code.push(VInstr { pred: None, op, target: None });
    }
    /// Under one of the compiler's own predicates (`P_DIV..`), whatever the current `if`.
    fn emit_pred(&mut self, p: u8, op: OpR<VReg>) {
        self.code.push(VInstr { pred: Some((p, false)), op, target: None });
    }
    fn get(&self, id: u32) -> Result<Val, Error> {
        if let Some(k) = self.consts.get(&id) {
            return Ok(Val::K(*k));
        }
        if let Some(k) = self.consts64.get(&id) {
            return Ok(Val::K64(*k));
        }
        if let Some(&b) = self.bool_consts.get(&id) {
            return Ok(Val::BoolK(b));
        }
        if let Some(v) = self.vals.get(&id) {
            return Ok(*v);
        }
        Err(Error::BadId(id))
    }
    fn get_or_materialize(&mut self, id: u32) -> Result<Val, Error> {
        if let Ok(v) = self.get(id) {
            return Ok(v);
        }
        if let Some(elems) = self.const_composites.get(&id).cloned() {
            let ty = self.val_types.get(&id).copied().unwrap_or(0);
            match self.tys.get(&ty).cloned() {
                Some(Ty::Vector { elem, n }) => {
                    if self.is_64(elem) {
                        let mut r = [VRZ; 4];
                        for (k, &eid) in elems.iter().take(4).enumerate() {
                            let ev = self.get_or_materialize(eid)?;
                            r[k] = self.reg64(ev)?;
                        }
                        let v = Val::Vec64 { n: n as u8, r };
                        self.vals.insert(id, v);
                        return Ok(v);
                    } else {
                        let mut r = [VRZ; 4];
                        for (k, &eid) in elems.iter().take(4).enumerate() {
                            let ev = self.get_or_materialize(eid)?;
                            r[k] = self.reg(ev)?;
                        }
                        let v = Val::Vec { n: n as u8, r };
                        self.vals.insert(id, v);
                        return Ok(v);
                    }
                }
                Some(Ty::Matrix { col_ty, cols }) => {
                    let rows = match self.tys.get(&col_ty) {
                        Some(Ty::Vector { n, .. }) => *n as u8,
                        _ => 4,
                    };
                    let mut r = [VRZ; 16];
                    for (c, &cid) in elems.iter().take(cols as usize).enumerate() {
                        let cv = self.get_or_materialize(cid)?;
                        if let Val::Vec { r: cr, .. } = cv {
                            for row in 0..rows as usize {
                                r[c * rows as usize + row] = cr[row];
                            }
                        }
                    }
                    let v = Val::Mat { cols: cols as u8, rows, r };
                    self.vals.insert(id, v);
                    return Ok(v);
                }
                _ => {}
            }
        }
        Err(Error::BadId(id))
    }
    fn reg(&mut self, v: Val) -> Result<VReg, Error> {
        match v {
            Val::R(r) => Ok(r),
            Val::K(0) | Val::BoolK(false) => Ok(VRZ),
            Val::BoolK(true) => {
                let d = (self.val(1), 0);
                self.emit(OpR::Mov { d, s: SrcR::Imm(1) });
                Ok(d)
            }
            Val::K(k) => {
                let d = (self.val(1), 0);
                self.emit(OpR::Mov { d, s: SrcR::Imm(k) });
                Ok(d)
            }
            Val::Cb(off) => {
                let d = (self.val(1), 0);
                self.emit(OpR::Mov { d, s: SrcR::Cbuf { idx: 0, off } });
                Ok(d)
            }
            Val::P(p) => {
                let one = self.reg(Val::K(1))?;
                let d = (self.val(1), 0);
                self.emit(OpR::Sel { d, a: one, b: SrcR::Imm(0), p, p_not: false });
                Ok(d)
            }
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }
    fn reg64(&mut self, v: Val) -> Result<VReg, Error> {
        match v {
            Val::R64(r) => Ok(r),
            Val::K64(0) => {
                let d = (self.val(2), 0);
                self.emit(OpR::Mov { d, s: SrcR::Imm(0) });
                self.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Imm(0) });
                Ok(d)
            }
            Val::K64(k) => {
                let d = (self.val(2), 0);
                self.emit(OpR::Mov { d, s: SrcR::Imm(k as u32) });
                self.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Imm((k >> 32) as u32) });
                Ok(d)
            }
            Val::R(r) => {
                let d = (self.val(2), 0);
                self.emit(OpR::Mov { d, s: SrcR::Reg(r) });
                self.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Imm(0) });
                Ok(d)
            }
            Val::K(k) => self.reg64(Val::K64(k as u64)),
            _ => Err(Error::Shape("value is not 64-bit")),
        }
    }
    fn to_pred(&mut self, v: Val) -> Result<u8, Error> {
        match v {
            Val::P(p) => Ok(p),
            Val::BoolK(true) => Ok(VPT),
            Val::BoolK(false) => {
                let p = self.new_pred()?;
                self.emit(OpR::Isetp { p, a: VRZ, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                Ok(p)
            }
            Val::R(r) => {
                let p = self.new_pred()?;
                self.emit(OpR::Isetp { p, a: r, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                Ok(p)
            }
            Val::K(k) => self.to_pred(Val::BoolK(k != 0)),
            _ => Err(Error::Shape("condition")),
        }
    }
    fn src(&mut self, v: Val) -> Result<SrcR<VReg>, Error> {
        match v {
            Val::R(r) => Ok(SrcR::Reg(r)),
            Val::K(k) => Ok(SrcR::Imm(k)),
            Val::BoolK(b) => Ok(SrcR::Imm(b as u32)),
            Val::Cb(off) => Ok(SrcR::Cbuf { idx: 0, off }),
            Val::P(p) => Ok(SrcR::Reg(self.reg(Val::P(p))?)),
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }
    /// For commutative ops: keep a register in operand A when there is one.
    fn ab(&mut self, x: Val, y: Val) -> Result<(VReg, SrcR<VReg>), Error> {
        let (x, y) = if !matches!(x, Val::R(_)) && matches!(y, Val::R(_)) { (y, x) } else { (x, y) };
        Ok((self.reg(x)?, self.src(y)?))
    }
    fn new_pred(&mut self) -> Result<u8, Error> {
        if self.next_pred >= VP_USER_MAX {
            return Err(Error::Shape("too many conditions"));
        }
        let p = self.next_pred;
        self.next_pred += 1;
        Ok(p)
    }
    fn is_float(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Float { .. }))
    }
    fn is_f16(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Float { width: 16 }))
    }
    fn is_64(&self, ty: u32) -> bool {
        matches!(
            self.tys.get(&ty),
            Some(Ty::Int { width: 64, .. })
                | Some(Ty::Float { width: 64 })
                | Some(Ty::Ptr { storage: storage::PHYSICAL_STORAGE_BUFFER, .. })
        )
    }
    fn int_width(&self, ty: u32) -> Option<(u32, bool)> {
        match self.tys.get(&ty) {
            Some(Ty::Int { width, signed }) => Some((*width, *signed)),
            _ => None,
        }
    }
    fn is_signed(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Int { signed: true, .. }))
    }
    fn ty_size(&self, ty: u32) -> u32 {
        match self.tys.get(&ty) {
            Some(Ty::Bool) => 4,
            Some(Ty::Int { width, .. }) | Some(Ty::Float { width }) => (*width / 8).max(1),
            Some(Ty::Vector { elem, n }) => self.ty_size(*elem) * *n,
            Some(Ty::Matrix { col_ty, cols }) => {
                let cstride = self.decos.get(&ty).and_then(|d| d.matrix_stride).unwrap_or_else(|| self.ty_size(*col_ty));
                cstride * *cols
            }
            Some(Ty::Array { elem }) => {
                let len = self.array_len.get(&ty).copied().unwrap_or(1);
                let stride = self.decos.get(&ty).and_then(|d| d.stride).unwrap_or_else(|| self.ty_size(*elem));
                len * stride
            }
            Some(Ty::Struct { members }) => {
                let mut max_end = 0u32;
                for (i, &mty) in members.iter().enumerate() {
                    let off = self.member_offsets.get(&(ty, i as u32)).copied().unwrap_or(max_end);
                    max_end = max_end.max(off + self.ty_size(mty));
                }
                max_end
            }
            Some(Ty::Ptr { storage: storage::PHYSICAL_STORAGE_BUFFER, .. }) => 8,
            _ => 4,
        }
    }
    fn scalar_mem(&self, ty: u32) -> Option<(Mem, bool, u32)> {
        match self.tys.get(&ty) {
            Some(Ty::Int { width: 8, signed: false }) => Some((Mem::U8, false, 8)),
            Some(Ty::Int { width: 8, signed: true }) => Some((Mem::S8, false, 8)),
            Some(Ty::Int { width: 16, signed: false }) => Some((Mem::U16, false, 16)),
            Some(Ty::Int { width: 16, signed: true }) => Some((Mem::S16, false, 16)),
            Some(Ty::Int { width: 32, .. }) => Some((Mem::B32, false, 32)),
            Some(Ty::Int { width: 64, .. }) => Some((Mem::B64, false, 64)),
            Some(Ty::Float { width: 16 }) => Some((Mem::U16, true, 16)),
            Some(Ty::Float { width: 32 }) => Some((Mem::B32, true, 32)),
            Some(Ty::Ptr { storage: storage::PHYSICAL_STORAGE_BUFFER, .. }) => Some((Mem::B64, false, 64)),
            Some(Ty::Bool) => Some((Mem::B32, false, 32)),
            _ => None,
        }
    }
    fn load_var(&mut self, var: u32, comp: u32, dyn_idx: Option<VReg>, pointee: u32) -> Result<Val, Error> {
        if let Some((base_off, elem_stride)) = self.local_arrays.get(&var).copied() {
            let addr = match dyn_idx {
                Some(idx) => {
                    let a = (self.val(1), 0);
                    self.emit(OpR::Imad { d: a, a: idx, b: SrcR::Imm(elem_stride), c: VRZ, signed: false });
                    (a, base_off as i32)
                }
                None => (VRZ, (base_off + if comp == ALL { 0 } else { comp * elem_stride }) as i32),
            };
            let d = (self.val(1), 0);
            self.emit(OpR::Ldl { d, addr: addr.0, off: addr.1, mem: Mem::B32 });
            return Ok(Val::R(d));
        }
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
        if let Some(idx) = dyn_idx {
            // Dynamic local vector indexing via predicated selects over fvars!
            let mut cur = *regs.first().ok_or(Error::Shape("empty vector"))?;
            for (k, &rk) in regs.iter().enumerate().skip(1) {
                self.emit(OpR::Isetp { p: P_DIV, a: idx, b: SrcR::Imm(k as u32), cmp: Cmp::Eq, signed: false, acc: VPT });
                let nxt = (self.val(1), 0);
                self.emit(OpR::Sel { d: nxt, a: rk, b: SrcR::Reg(cur), p: P_DIV, p_not: false });
                cur = nxt;
            }
            return Ok(Val::R(cur));
        }
        if self.is_64(pointee) && regs.len() == 2 && comp == ALL {
            let d = (self.val(2), 0);
            self.emit_unpredicated(OpR::Mov { d, s: SrcR::Reg(regs[0]) });
            self.emit_unpredicated(OpR::Mov { d: (d.0, 1), s: SrcR::Reg(regs[1]) });
            return Ok(Val::R64(d));
        }
        // A load is a value: copy, so later stores to the variable do not change it.
        let mut out = [VRZ; 4];
        let pick: Vec<usize> = if comp == ALL { (0..regs.len()).collect() } else { alloc::vec![comp as usize] };
        if pick.len() == 1 {
            match self.known.get(&(var, pick[0] as u32)) {
                Some(&(v, p)) if p.is_none() || p == self.pred => return Ok(v),
                _ => {}
            }
        }
        for (k, &c) in pick.iter().enumerate() {
            let src = *regs.get(c).ok_or(Error::Shape("component"))?;
            let d = (self.val(1), 0);
            self.emit_unpredicated(OpR::Mov { d, s: SrcR::Reg(src) });
            out[k] = d;
        }
        Ok(if pick.len() == 1 { Val::R(out[0]) } else { Val::Vec { n: pick.len() as u8, r: out } })
    }

    /// Stores run under the current predicate: lanes outside an `if` keep the old value.
    fn store_var(&mut self, var: u32, comp: u32, dyn_idx: Option<VReg>, v: Val) -> Result<(), Error> {
        if let Some((base_off, elem_stride)) = self.local_arrays.get(&var).copied() {
            let data = self.reg(v)?;
            let addr = match dyn_idx {
                Some(idx) => {
                    let a = (self.val(1), 0);
                    self.emit(OpR::Imad { d: a, a: idx, b: SrcR::Imm(elem_stride), c: VRZ, signed: false });
                    (a, base_off as i32)
                }
                None => (VRZ, (base_off + if comp == ALL { 0 } else { comp * elem_stride }) as i32),
            };
            self.emit(OpR::Stl { addr: addr.0, data, off: addr.1, mem: Mem::B32 });
            return Ok(());
        }
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
        if let Some(idx) = dyn_idx {
            let val = self.reg(v)?;
            for (k, &rk) in regs.iter().enumerate() {
                self.known.remove(&(var, k as u32));
                self.emit(OpR::Isetp { p: P_DIV, a: idx, b: SrcR::Imm(k as u32), cmp: Cmp::Eq, signed: false, acc: VPT });
                self.emit_pred(P_DIV, OpR::Mov { d: rk, s: SrcR::Reg(val) });
            }
            return Ok(());
        }
        if let (ALL, Val::R64(_) | Val::K64(_)) = (comp, v) {
            if regs.len() == 2 {
                let r = self.reg64(v)?;
                self.known.remove(&(var, 0));
                self.known.remove(&(var, 1));
                self.emit(OpR::Mov { d: regs[0], s: SrcR::Reg(r) });
                self.emit(OpR::Mov { d: regs[1], s: SrcR::Reg((r.0, 1)) });
                return Ok(());
            }
        }
        // Record what the variable now holds (a vector store forgets it).
        match (comp, v) {
            (ALL, Val::Vec { .. }) => {
                for c in 0..regs.len() as u32 {
                    self.known.remove(&(var, c));
                }
            }
            (c, v) => {
                let c = if c == ALL { 0 } else { c };
                match v {
                    Val::K(_) | Val::R(_) => {
                        self.known.insert((var, c), (v, self.pred));
                    }
                    _ => {
                        self.known.remove(&(var, c));
                    }
                }
            }
        }
        match (comp, v) {
            (ALL, Val::Vec { n, r }) => {
                if n as usize != regs.len() {
                    return Err(Error::Shape("vector store size"));
                }
                for k in 0..n as usize {
                    self.emit(OpR::Mov { d: regs[k], s: SrcR::Reg(r[k]) });
                }
            }
            (c, v) => {
                let c = if c == ALL { 0 } else { c as usize };
                let d = *regs.get(c).ok_or(Error::Shape("component"))?;
                let s = self.src(v)?;
                self.emit(OpR::Mov { d, s });
            }
        }
        Ok(())
    }

    /// IEEE half (low or high 16 bits of `x`) to f32, exactly (infinities and NaNs too).
    fn half_to_f32(&mut self, x: VReg, high: bool) -> VReg {
        let d = (self.val(1), 0);
        self.emit(OpR::Hadd2F32 { d, s: x, high });
        d
    }

    /// f32 to IEEE half in low 16 bits of result register.
    fn f32_to_half(&mut self, x: VReg) -> VReg {
        let d = (self.val(1), 0);
        self.emit(OpR::F2fpF16 { d, lo: x, hi: VRZ });
        d
    }

    /// u32/i32 to f32.
    fn u32_to_f32(&mut self, v: Val, signed: bool) -> Result<Val, Error> {
        if let Val::K(k) = v {
            let f = if signed { (k as i32) as f32 } else { k as f32 };
            return Ok(Val::K(f.to_bits()));
        }
        let s = self.reg(v)?;
        let d = (self.val(1), 0);
        self.emit(OpR::I2fp { d, s, signed });
        Ok(Val::R(d))
    }

    fn builtin_comp(&mut self, kind: u32, comp: u32) -> Result<Val, Error> {
        if comp > 3 {
            return Err(Error::Shape("built-in component"));
        }
        if let Some(r) = self.builtin_cache.get(&(kind, comp)) {
            return Ok(Val::R(*r));
        }
        let v = match kind {
            builtin::LOCAL_INVOCATION_ID | builtin::WORKGROUP_ID => {
                if comp > 2 {
                    return Err(Error::Shape("built-in component"));
                }
                let sr = if kind == builtin::LOCAL_INVOCATION_ID { sm86::SR_TID_X } else { sm86::SR_CTAID_X };
                let d = (self.val(1), 0);
                self.emit(OpR::S2r { d, sr: sr + comp as u8 });
                d
            }
            builtin::GLOBAL_INVOCATION_ID => {
                if comp > 2 {
                    return Err(Error::Shape("built-in component"));
                }
                let t = (self.val(1), 0);
                self.emit(OpR::S2r { d: t, sr: sm86::SR_TID_X + comp as u8 });
                let g = (self.val(1), 0);
                self.emit(OpR::S2r { d: g, sr: sm86::SR_CTAID_X + comp as u8 });
                let d = (self.val(1), 0);
                self.emit(OpR::Imad { d, a: g, b: SrcR::Imm(self.local[comp as usize]), c: t, signed: true });
                d
            }
            builtin::NUM_WORKGROUPS => {
                if comp > 2 {
                    return Err(Error::Shape("built-in component"));
                }
                return Ok(Val::Cb(abi::NUM_GROUPS + 4 * comp as u16));
            }
            builtin::SUBGROUP_LOCAL_INVOCATION_ID => {
                let d = (self.val(1), 0);
                self.emit(OpR::S2r { d, sr: sm86::SR_LANEID });
                d
            }
            builtin::SUBGROUP_SIZE => return Ok(Val::K(32)),
            builtin::VERTEX_INDEX => {
                self.uses_vertex_id = true;
                let d = (self.val(1), 0);
                self.emit(OpR::Ald { d, attr: 0x70 });
                d
            }
            builtin::INSTANCE_INDEX => {
                self.uses_instance_id = true;
                let d = (self.val(1), 0);
                self.emit(OpR::Ald { d, attr: 0x74 });
                d
            }
            builtin::FRAG_COORD => {
                self.uses_frag_coord = true;
                let d = (self.val(1), 0);
                self.emit(OpR::Ipa { d, attr: 0x70 + 4 * comp as u16, w: VRZ, flat: true });
                d
            }
            builtin::FRONT_FACING => {
                let d = (self.val(1), 0);
                self.emit(OpR::Ipa { d, attr: 0x6c, w: VRZ, flat: true });
                d
            }
            _ => return Err(Error::Shape("unsupported built-in")),
        };
        if self.pred.is_none() && self.loop_depth == 0 {
            self.builtin_cache.insert((kind, comp), v);
        }
        Ok(Val::R(v))
    }

    /// A shared-memory element: register and displacement for LDS/STS.
    fn shared_address(&mut self, base: u32, index: Opnd, stride: u32, offset: u32) -> (VReg, i32) {
        match index {
            Opnd::K(k) => (VRZ, (base + offset + stride * k) as i32),
            Opnd::R(r) if stride == 1 => (r, (base + offset) as i32),
            Opnd::R(r) => {
                let a = (self.val(1), 0);
                self.emit(OpR::Imad { d: a, a: r, b: SrcR::Imm(stride), c: VRZ, signed: true });
                (a, (base + offset) as i32)
            }
        }
    }

    /// The 64-bit address of a storage-buffer element (set 0 or set > 0).
    fn address(&mut self, set: u32, binding: u32, index: Opnd, stride: u32, offset: u32) -> Result<(VReg, i32), Error> {
        if offset >= 1 << 23 {
            return Err(Error::Shape("buffer member offset of 8 MiB or more"));
        }
        if set > 0 {
            // Load extended descriptor table pointer from c[0x0][abi::EXT_PTR], then set table + binding*16.
            let ext_tbl = self.val(2);
            self.emit(OpR::ImadWideCb { d: (ext_tbl, 0), a: VRZ, b: VRZ, off: abi::EXT_PTR, signed: false });
            let tbl = self.val(2);
            self.emit(OpR::Ldg {
                d: (tbl, 0),
                addr: (ext_tbl, 0),
                off: (abi::ext::SETS + 8 * (set - 1) as u16) as i32,
                mem: Mem::B64,
            });
            let base = self.val(2);
            self.emit(OpR::Ldg { d: (base, 0), addr: (tbl, 0), off: (binding * 16) as i32, mem: Mem::B64 });
            match index {
                Opnd::K(k) => {
                    let off = (k as u64) * stride as u64 + offset as u64;
                    if off < (1 << 23) {
                        return Ok(((base, 0), off as i32));
                    }
                    let d = self.val(2);
                    let kr = self.reg(Val::K(k))?;
                    let sr = self.reg(Val::K(stride))?;
                    self.emit(OpR::ImadWide { d: (d, 0), a: kr, b: SrcR::Reg(sr), c: (base, 0), signed: false });
                    return Ok(((d, 0), offset as i32));
                }
                Opnd::R(r) => {
                    let d = self.val(2);
                    let sr = self.reg(Val::K(stride))?;
                    self.emit(OpR::ImadWide { d: (d, 0), a: r, b: SrcR::Reg(sr), c: (base, 0), signed: false });
                    return Ok(((d, 0), offset as i32));
                }
            }
        }
        let cb = *self.bases.get(&binding).ok_or(Error::Shape("buffer base"))?;
        match index {
            Opnd::K(k) => {
                let off = (k as u64) * stride as u64 + offset as u64;
                if off < (1 << 23) {
                    let key = (binding, VRZ, 0, self.pred);
                    if let Some(&v) = self.addr_cache.get(&key) {
                        return Ok(((v, 0), off as i32));
                    }
                    let v = self.val(2);
                    self.emit(OpR::ImadWideCb { d: (v, 0), a: VRZ, b: VRZ, off: cb, signed: false });
                    self.addr_cache.insert(key, v);
                    return Ok(((v, 0), off as i32));
                }
                let v = self.val(2);
                let r = self.reg(Val::K(k))?;
                let s = self.reg(Val::K(stride))?;
                self.emit(OpR::ImadWideCb { d: (v, 0), a: r, b: s, off: cb, signed: false });
                Ok(((v, 0), offset as i32))
            }
            Opnd::R(r) => {
                let key = (binding, r, stride, self.pred);
                if let Some(&v) = self.addr_cache.get(&key) {
                    return Ok(((v, 0), offset as i32));
                }
                let v = self.val(2);
                let s = self.reg(Val::K(stride))?;
                self.emit(OpR::ImadWideCb { d: (v, 0), a: r, b: s, off: cb, signed: false });
                self.addr_cache.insert(key, v);
                Ok(((v, 0), offset as i32))
            }
        }
    }

    /// Forgets what holds only along straight-line code: at a label control can arrive
    /// from more than one place.
    fn join(&mut self) {
        self.known.clear();
        self.addr_cache.clear();
    }
}

/// Integer ops on two constants, as the shader would compute them.
fn fold_int(opc: u16, x: u32, y: u32) -> Option<u32> {
    Some(match opc {
        op::I_ADD => x.wrapping_add(y),
        op::I_SUB => x.wrapping_sub(y),
        op::I_MUL => x.wrapping_mul(y),
        op::BITWISE_AND => x & y,
        op::BITWISE_OR => x | y,
        op::BITWISE_XOR => x ^ y,
        // SPIR-V leaves shifts by 32 or more undefined; fold only the defined ones.
        op::SHIFT_LEFT_LOGICAL if y < 32 => x << y,
        op::SHIFT_RIGHT_LOGICAL if y < 32 => x >> y,
        op::SHIFT_RIGHT_ARITHMETIC if y < 32 => ((x as i32) >> y) as u32,
        _ => return None,
    })
}

fn mask_subword(l: &mut Lower, val: Val, width: u32, signed: bool) -> Result<Val, Error> {
    if width >= 32 {
        return Ok(val);
    }
    let mask = (1u32 << width) - 1;
    if let Val::K(k) = val {
        let m = k & mask;
        let v = if signed && (m & (1 << (width - 1))) != 0 {
            m | !mask
        } else {
            m
        };
        return Ok(Val::K(v));
    }
    let r = l.reg(val)?;
    let d = (l.val(1), 0);
    if signed {
        let sh = 32 - width;
        let t = (l.val(1), 0);
        l.emit(OpR::Shf { d: t, a: r, s: SrcR::Imm(sh), right: false, signed: false });
        l.emit(OpR::Shf { d, a: t, s: SrcR::Imm(sh), right: true, signed: true });
    } else {
        l.emit(OpR::Lop3 { d, a: r, b: SrcR::Imm(mask), c: VRZ, lut: 0xc0 });
    }
    Ok(Val::R(d))
}

fn binop_int64(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    if let (Val::K64(a), Val::K64(b)) = (x, y) {
        let k = match opc {
            op::I_ADD => Some(a.wrapping_add(b)),
            op::I_SUB => Some(a.wrapping_sub(b)),
            op::I_MUL => Some(a.wrapping_mul(b)),
            op::BITWISE_AND => Some(a & b),
            op::BITWISE_OR => Some(a | b),
            op::BITWISE_XOR => Some(a ^ b),
            op::SHIFT_LEFT_LOGICAL if b < 64 => Some(a << b),
            op::SHIFT_RIGHT_LOGICAL if b < 64 => Some(a >> b),
            op::SHIFT_RIGHT_ARITHMETIC if b < 64 => Some(((a as i64) >> b) as u64),
            _ => None,
        };
        if let Some(v) = k {
            return Ok(Val::K64(v));
        }
    }
    let a = l.reg64(x)?;
    let b = l.reg64(y)?;
    let (alo, ahi) = (a, (a.0, 1));
    let (blo, bhi) = (b, (b.0, 1));
    let d = (l.val(2), 0);
    let (dlo, dhi) = (d, (d.0, 1));
    match opc {
        op::I_ADD => {
            l.emit(OpR::Iadd3C { d: dlo, p_out: P_DIV, a: alo, b: SrcR::Reg(blo), c: VRZ, neg_b: false });
            l.emit(OpR::Iadd3X { d: dhi, a: ahi, b: SrcR::Reg(bhi), c: VRZ, neg_b: false, p_in: P_DIV, p_in_not: false });
        }
        op::I_SUB => {
            l.emit(OpR::Iadd3C { d: dlo, p_out: P_DIV, a: alo, b: SrcR::Reg(blo), c: VRZ, neg_b: true });
            l.emit(OpR::Iadd3X { d: dhi, a: ahi, b: SrcR::Reg(bhi), c: VRZ, neg_b: true, p_in: P_DIV, p_in_not: false });
        }
        op::I_MUL => {
            let tmp = (l.val(2), 0);
            l.emit(OpR::ImadWide { d: tmp, a: alo, b: SrcR::Reg(blo), c: VRZ, signed: false });
            l.emit(OpR::Mov { d: dlo, s: SrcR::Reg(tmp) });
            let t1 = (l.val(1), 0);
            l.emit(OpR::Imad { d: t1, a: alo, b: SrcR::Reg(bhi), c: (tmp.0, 1), signed: false });
            l.emit(OpR::Imad { d: dhi, a: ahi, b: SrcR::Reg(blo), c: t1, signed: false });
        }
        op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR => {
            let lut = match opc {
                op::BITWISE_AND => 0xc0,
                op::BITWISE_OR => 0xfc,
                _ => 0x3c,
            };
            l.emit(OpR::Lop3 { d: dlo, a: alo, b: SrcR::Reg(blo), c: VRZ, lut });
            l.emit(OpR::Lop3 { d: dhi, a: ahi, b: SrcR::Reg(bhi), c: VRZ, lut });
        }
        op::SHIFT_LEFT_LOGICAL => {
            let sh = if let Val::K64(k) = y {
                Some((k & 63) as u32)
            } else if let Val::K(k) = y {
                Some(k & 63)
            } else {
                None
            };
            if let Some(s) = sh {
                if s == 0 {
                    l.emit(OpR::Mov { d: dlo, s: SrcR::Reg(alo) });
                    l.emit(OpR::Mov { d: dhi, s: SrcR::Reg(ahi) });
                } else if s < 32 {
                    l.emit(OpR::Shf { d: dlo, a: alo, s: SrcR::Imm(s), right: false, signed: false });
                    let hi1 = (l.val(1), 0);
                    let lo_part = (l.val(1), 0);
                    l.emit(OpR::Shf { d: hi1, a: ahi, s: SrcR::Imm(s), right: false, signed: false });
                    l.emit(OpR::Shf { d: lo_part, a: alo, s: SrcR::Imm(32 - s), right: true, signed: false });
                    l.emit(OpR::Lop3 { d: dhi, a: hi1, b: SrcR::Reg(lo_part), c: VRZ, lut: 0xfc });
                } else {
                    l.emit(OpR::Mov { d: dlo, s: SrcR::Imm(0) });
                    l.emit(OpR::Shf { d: dhi, a: alo, s: SrcR::Imm(s - 32), right: false, signed: false });
                }
            } else {
                let s5 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: s5, a: blo, b: SrcR::Imm(31), c: VRZ, lut: 0xc0 });
                let lo_s = (l.val(1), 0);
                let hi_s = (l.val(1), 0);
                let r_s = (l.val(1), 0);
                let inv_s = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: inv_s, a: VRZ, b: SrcR::Reg(s5), c: VRZ, neg_b: true });
                l.emit(OpR::Iadd3 { d: inv_s, a: inv_s, b: SrcR::Imm(32), c: VRZ, neg_b: false });
                l.emit(OpR::Shf { d: lo_s, a: alo, s: SrcR::Reg(s5), right: false, signed: false });
                l.emit(OpR::Shf { d: hi_s, a: ahi, s: SrcR::Reg(s5), right: false, signed: false });
                l.emit(OpR::Shf { d: r_s, a: alo, s: SrcR::Reg(inv_s), right: true, signed: false });
                l.emit(OpR::Isetp { p: P_DIV, a: s5, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
                let r_m = (l.val(1), 0);
                l.emit(OpR::Sel { d: r_m, a: VRZ, b: SrcR::Reg(r_s), p: P_DIV, p_not: false });
                let comb = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: comb, a: hi_s, b: SrcR::Reg(r_m), c: VRZ, lut: 0xfc });
                let bit5 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: bit5, a: blo, b: SrcR::Imm(32), c: VRZ, lut: 0xc0 });
                l.emit(OpR::Isetp { p: P_DIV, a: bit5, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.emit(OpR::Sel { d: dlo, a: VRZ, b: SrcR::Reg(lo_s), p: P_DIV, p_not: false });
                l.emit(OpR::Sel { d: dhi, a: lo_s, b: SrcR::Reg(comb), p: P_DIV, p_not: false });
            }
        }
        op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
            let signed = opc == op::SHIFT_RIGHT_ARITHMETIC;
            let sh = if let Val::K64(k) = y {
                Some((k & 63) as u32)
            } else if let Val::K(k) = y {
                Some(k & 63)
            } else {
                None
            };
            if let Some(s) = sh {
                if s == 0 {
                    l.emit(OpR::Mov { d: dlo, s: SrcR::Reg(alo) });
                    l.emit(OpR::Mov { d: dhi, s: SrcR::Reg(ahi) });
                } else if s < 32 {
                    l.emit(OpR::Shf { d: dhi, a: ahi, s: SrcR::Imm(s), right: true, signed });
                    let lo1 = (l.val(1), 0);
                    let hi_part = (l.val(1), 0);
                    l.emit(OpR::Shf { d: lo1, a: alo, s: SrcR::Imm(s), right: true, signed: false });
                    l.emit(OpR::Shf { d: hi_part, a: ahi, s: SrcR::Imm(32 - s), right: false, signed: false });
                    l.emit(OpR::Lop3 { d: dlo, a: lo1, b: SrcR::Reg(hi_part), c: VRZ, lut: 0xfc });
                } else {
                    l.emit(OpR::Shf { d: dlo, a: ahi, s: SrcR::Imm(s - 32), right: true, signed });
                    if signed {
                        l.emit(OpR::Shf { d: dhi, a: ahi, s: SrcR::Imm(31), right: true, signed: true });
                    } else {
                        l.emit(OpR::Mov { d: dhi, s: SrcR::Imm(0) });
                    }
                }
            } else {
                let s5 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: s5, a: blo, b: SrcR::Imm(31), c: VRZ, lut: 0xc0 });
                let lo_s = (l.val(1), 0);
                let hi_s = (l.val(1), 0);
                let l_s = (l.val(1), 0);
                let inv_s = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: inv_s, a: VRZ, b: SrcR::Reg(s5), c: VRZ, neg_b: true });
                l.emit(OpR::Iadd3 { d: inv_s, a: inv_s, b: SrcR::Imm(32), c: VRZ, neg_b: false });
                l.emit(OpR::Shf { d: lo_s, a: alo, s: SrcR::Reg(s5), right: true, signed: false });
                l.emit(OpR::Shf { d: hi_s, a: ahi, s: SrcR::Reg(s5), right: true, signed });
                l.emit(OpR::Shf { d: l_s, a: ahi, s: SrcR::Reg(inv_s), right: false, signed: false });
                l.emit(OpR::Isetp { p: P_DIV, a: s5, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
                let l_m = (l.val(1), 0);
                l.emit(OpR::Sel { d: l_m, a: VRZ, b: SrcR::Reg(l_s), p: P_DIV, p_not: false });
                let comb = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: comb, a: lo_s, b: SrcR::Reg(l_m), c: VRZ, lut: 0xfc });
                let sign_ext = if signed {
                    let se = (l.val(1), 0);
                    l.emit(OpR::Shf { d: se, a: ahi, s: SrcR::Imm(31), right: true, signed: true });
                    se
                } else {
                    VRZ
                };
                let bit5 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: bit5, a: blo, b: SrcR::Imm(32), c: VRZ, lut: 0xc0 });
                l.emit(OpR::Isetp { p: P_DIV, a: bit5, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.emit(OpR::Sel { d: dlo, a: hi_s, b: SrcR::Reg(comb), p: P_DIV, p_not: false });
                l.emit(OpR::Sel { d: dhi, a: sign_ext, b: SrcR::Reg(hi_s), p: P_DIV, p_not: false });
            }
        }
        _ => return Err(Error::Unsupported(opc)),
    }
    Ok(Val::R64(d))
}

fn binop_int(l: &mut Lower, opc: u16, ty: u32, x: Val, y: Val) -> Result<Val, Error> {
    if let Some((64, _)) = l.int_width(ty) {
        return binop_int64(l, opc, x, y);
    }
    let width = l.int_width(ty).map(|(w, _)| w).unwrap_or(32);
    if let (Val::K(a), Val::K(b)) = (x, y) {
        if let Some(k) = fold_int(opc, a, b) {
            return mask_subword(l, Val::K(k), width, l.is_signed(ty));
        }
    }
    // Identities: x + 0, x - 0, x * 1, x | 0, x ^ 0, shifts by 0; x * 0 and x & 0.
    let commutes = matches!(opc, op::I_ADD | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR);
    let (x, y) = if commutes && matches!(x, Val::K(_)) && !matches!(y, Val::K(_)) { (y, x) } else { (x, y) };
    if let Val::K(k) = y {
        let same = match opc {
            op::I_ADD | op::I_SUB | op::BITWISE_OR | op::BITWISE_XOR => k == 0,
            op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => k == 0,
            op::I_MUL => k == 1,
            _ => false,
        };
        if same && matches!(x, Val::R(_)) {
            return Ok(x);
        }
        if k == 0 && matches!(opc, op::I_MUL | op::BITWISE_AND) {
            return Ok(Val::K(0));
        }
    }
    // (r + k) + y is (r + y) + k: the constant stays outermost, so `buf[base + 4 + i]`
    // and `buf[base + 5 + i]` share one address and differ in displacement.
    if width == 32 {
        if let (op::I_ADD, Val::R(a), Val::R(b)) = (opc, x, y) {
            let (a, b) = if l.sums.contains_key(&a) { (a, b) } else { (b, a) };
            if let Some(&(root, k)) = l.sums.get(&a) {
                if root != VRZ && k != 0 {
                    let inner = binop_int(l, op::I_ADD, ty, Val::R(root), Val::R(b))?;
                    return binop_int(l, op::I_ADD, ty, inner, Val::K(k));
                }
            }
        }
    }
    let d = (l.val(1), 0);
    if width == 32 {
        if let (Val::R(r), Val::K(k), op::I_ADD | op::I_SUB) = (x, y, opc) {
            let k = if opc == op::I_SUB { k.wrapping_neg() } else { k };
            let (root, k0) = l.sums.get(&r).copied().unwrap_or((r, 0));
            l.sums.insert(d, (root, k0.wrapping_add(k)));
        }
    }
    match opc {
        op::I_ADD => {
            let (a, b) = l.ab(x, y)?;
            l.emit(OpR::Iadd3 { d, a, b, c: VRZ, neg_b: false });
        }
        op::I_SUB => {
            let a = l.reg(x)?;
            match y {
                Val::K(k) => l.emit(OpR::Iadd3 { d, a, b: SrcR::Imm(k.wrapping_neg()), c: VRZ, neg_b: false }),
                _ => {
                    let b = l.src(y)?;
                    l.emit(OpR::Iadd3 { d, a, b, c: VRZ, neg_b: true })
                }
            }
        }
        op::I_MUL => {
            let (a, b) = l.ab(x, y)?;
            l.emit(OpR::Imad { d, a, b, c: VRZ, signed: true });
        }
        op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR => {
            let lut = match opc {
                op::BITWISE_AND => 0xc0,
                op::BITWISE_OR => 0xfc,
                _ => 0x3c,
            };
            let (a, b) = l.ab(x, y)?;
            l.emit(OpR::Lop3 { d, a, b, c: VRZ, lut });
        }
        op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
            let x_masked = if opc == op::SHIFT_RIGHT_LOGICAL && width < 32 {
                mask_subword(l, x, width, false)?
            } else {
                x
            };
            let a = l.reg(x_masked)?;
            let s = l.src(y)?;
            l.emit(OpR::Shf {
                d,
                a,
                s,
                right: opc != op::SHIFT_LEFT_LOGICAL,
                signed: opc == op::SHIFT_RIGHT_ARITHMETIC,
            });
        }
        _ => return Err(Error::Unsupported(opc)),
    }
    mask_subword(l, Val::R(d), width, l.is_signed(ty))
}

/// Unsigned `n / d` and `n % d`, with no divide unit.
fn udiv(l: &mut Lower, x: Val, y: Val, rem: bool) -> Result<Val, Error> {
    if let Val::K(k) = y {
        if k.is_power_of_two() {
            let n = l.reg(x)?;
            let d = (l.val(1), 0);
            if rem {
                l.emit(OpR::Lop3 { d, a: n, b: SrcR::Imm(k - 1), c: VRZ, lut: 0xc0 });
            } else {
                l.emit(OpR::Shf { d, a: n, s: SrcR::Imm(k.trailing_zeros()), right: true, signed: false });
            }
            return Ok(Val::R(d));
        }
    }
    // ptxas's sequence: a reciprocal estimate just under 2^32 / d, one Newton step in
    // integers, the quotient from the high word, then at most two corrections.
    let n = l.reg(x)?;
    let dv = l.reg(y)?;
    let v = |l: &mut Lower| (l.val(1), 0);
    let (f, rc, t, e) = (v(l), v(l), v(l), v(l));
    l.emit(OpR::I2fRp { d: f, s: dv });
    l.emit(OpR::Mufu { d: rc, s: f, f: Mufu::Rcp });
    l.emit(OpR::Iadd3 { d: t, a: rc, b: SrcR::Imm(0x0fff_fffe), c: VRZ, neg_b: false });
    l.emit(OpR::F2iU32 { d: e, s: t });
    let (ne, m, h, e2) = (v(l), v(l), v(l), v(l));
    l.emit(OpR::Iadd3 { d: ne, a: VRZ, b: SrcR::Reg(e), c: VRZ, neg_b: true });
    l.emit(OpR::Imad { d: m, a: ne, b: SrcR::Reg(dv), c: VRZ, signed: false });
    l.emit(OpR::ImadHi { d: h, a: e, b: SrcR::Reg(m), c: VRZ });
    l.emit(OpR::Iadd3 { d: e2, a: e, b: SrcR::Reg(h), c: VRZ, neg_b: false });
    let (q, nq, r) = (v(l), v(l), v(l));
    l.emit(OpR::ImadHi { d: q, a: e2, b: SrcR::Reg(n), c: VRZ });
    l.emit(OpR::Iadd3 { d: nq, a: VRZ, b: SrcR::Reg(q), c: VRZ, neg_b: true });
    l.emit(OpR::Imad { d: r, a: nq, b: SrcR::Reg(dv), c: n, signed: false });
    for last in [false, true] {
        l.emit(OpR::Isetp { p: P_DIV, a: r, b: SrcR::Reg(dv), cmp: Cmp::Ge, signed: false, acc: VPT });
        if !last || rem {
            l.emit_pred(P_DIV, OpR::Iadd3 { d: r, a: r, b: SrcR::Reg(dv), c: VRZ, neg_b: true });
        }
        if !rem {
            l.emit_pred(P_DIV, OpR::Iadd3 { d: q, a: q, b: SrcR::Imm(1), c: VRZ, neg_b: false });
        }
    }
    Ok(Val::R(if rem { r } else { q }))
}

/// Signed `n / d` and `n % d` via abs + udiv + sign fixup.
fn sdiv(l: &mut Lower, x: Val, y: Val, rem: bool) -> Result<Val, Error> {
    let nr = l.reg(x)?;
    let dr = l.reg(y)?;
    let abs = |l: &mut Lower, r: VReg| -> VReg {
        let neg = (l.val(1), 0);
        l.emit(OpR::Iadd3 { d: neg, a: VRZ, b: SrcR::Reg(r), c: VRZ, neg_b: true });
        l.emit(OpR::Isetp { p: P_DIV, a: r, b: SrcR::Imm(0), cmp: Cmp::Lt, signed: true, acc: VPT });
        let d = (l.val(1), 0);
        l.emit(OpR::Sel { d, a: neg, b: SrcR::Reg(r), p: P_DIV, p_not: false });
        d
    };
    let an = abs(l, nr);
    let ad = abs(l, dr);
    let q_or_r_val = udiv(l, Val::R(an), Val::R(ad), rem)?;
    let q_or_r = l.reg(q_or_r_val)?;
    let sign = (l.val(1), 0);
    if rem {
        l.emit(OpR::Mov { d: sign, s: SrcR::Reg(nr) });
    } else {
        l.emit(OpR::Lop3 { d: sign, a: nr, b: SrcR::Reg(dr), c: VRZ, lut: 0x3c });
    }
    let neg_res = (l.val(1), 0);
    l.emit(OpR::Iadd3 { d: neg_res, a: VRZ, b: SrcR::Reg(q_or_r), c: VRZ, neg_b: true });
    l.emit(OpR::Isetp { p: P_DIV, a: sign, b: SrcR::Imm(0), cmp: Cmp::Lt, signed: true, acc: VPT });
    let d = (l.val(1), 0);
    l.emit(OpR::Sel { d, a: neg_res, b: SrcR::Reg(q_or_r), p: P_DIV, p_not: false });
    Ok(Val::R(d))
}

const DECO_NO_CONTRACTION: u32 = 42;

/// SPIR-V's SignedZeroInfNanPreserve execution mode.
const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;

fn float_val_as_f32(l: &mut Lower, v: Val, is_half: bool) -> Result<Val, Error> {
    if !is_half {
        return Ok(v);
    }
    let r = l.reg(v)?;
    Ok(Val::R(l.half_to_f32(r, false)))
}

fn binop_float(l: &mut Lower, opc: u16, ty: u32, x: Val, y: Val) -> Result<Val, Error> {
    let half = l.is_f16(ty);
    if half {
        let xf = float_val_as_f32(l, x, true)?;
        let yf = float_val_as_f32(l, y, true)?;
        let rf = binop_float_f32(l, opc, xf, yf)?;
        let rr = l.reg(rf)?;
        return Ok(Val::R(l.f32_to_half(rr)));
    }
    binop_float_f32(l, opc, x, y)
}

fn binop_float_f32(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    let zero = |v: Val| matches!(v, Val::K(0) | Val::K(0x8000_0000));
    let one = |v: Val| matches!(v, Val::K(0x3f80_0000));
    if !l.signed_zeros {
        match opc {
            op::F_ADD if zero(x) && matches!(y, Val::R(_)) => return Ok(y),
            op::F_ADD | op::F_SUB if zero(y) && matches!(x, Val::R(_)) => return Ok(x),
            _ => {}
        }
    }
    match opc {
        op::F_MUL if one(x) && matches!(y, Val::R(_)) => return Ok(y),
        op::F_MUL if one(y) && matches!(x, Val::R(_)) => return Ok(x),
        _ => {}
    }
    let d = (l.val(1), 0);
    match opc {
        op::F_ADD => {
            let (a, b) = l.ab(x, y)?;
            l.emit(OpR::Fadd { d, a, b, neg_b: false });
        }
        op::F_SUB => {
            let a = l.reg(x)?;
            match y {
                Val::K(k) => l.emit(OpR::Fadd { d, a, b: SrcR::Imm(k ^ 0x8000_0000), neg_b: false }),
                _ => {
                    let b = l.src(y)?;
                    l.emit(OpR::Fadd { d, a, b, neg_b: true })
                }
            }
        }
        op::F_MUL => {
            let (a, b) = l.ab(x, y)?;
            l.emit(OpR::Fmul { d, a, b });
        }
        _ => return Err(Error::Unsupported(opc)),
    }
    Ok(Val::R(d))
}

fn compare(l: &mut Lower, opc: u16, operand_ty: u32, x: Val, y: Val) -> Result<Val, Error> {
    if l.is_64(operand_ty) {
        let a = l.reg64(x)?;
        let b = l.reg64(y)?;
        let (alo, ahi) = (a, (a.0, 1));
        let (blo, bhi) = (b, (b.0, 1));
        let p = l.new_pred()?;
        match opc {
            op::I_EQUAL => {
                l.emit(OpR::Isetp { p, a: alo, b: SrcR::Reg(blo), cmp: Cmp::Eq, signed: false, acc: VPT });
                l.emit(OpR::Isetp { p, a: ahi, b: SrcR::Reg(bhi), cmp: Cmp::Eq, signed: false, acc: p });
            }
            op::I_NOT_EQUAL => {
                let p1 = l.new_pred()?;
                let p2 = l.new_pred()?;
                l.emit(OpR::Isetp { p: p1, a: alo, b: SrcR::Reg(blo), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.emit(OpR::Isetp { p: p2, a: ahi, b: SrcR::Reg(bhi), cmp: Cmp::Ne, signed: false, acc: VPT });
                let one = l.reg(Val::K(1))?;
                let r1 = (l.val(1), 0);
                let r2 = (l.val(1), 0);
                l.emit(OpR::Sel { d: r1, a: one, b: SrcR::Imm(0), p: p1, p_not: false });
                l.emit(OpR::Sel { d: r2, a: one, b: SrcR::Imm(0), p: p2, p_not: false });
                let r_or = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: r_or, a: r1, b: SrcR::Reg(r2), c: VRZ, lut: 0xfc });
                l.emit(OpR::Isetp { p, a: r_or, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
            }
            op::U_LESS_THAN | op::S_LESS_THAN | op::U_LESS_THAN_EQUAL | op::S_LESS_THAN_EQUAL
            | op::U_GREATER_THAN | op::S_GREATER_THAN | op::U_GREATER_THAN_EQUAL | op::S_GREATER_THAN_EQUAL => {
                let (strict_cmp, lo_cmp, signed) = match opc {
                    op::U_LESS_THAN => (Cmp::Lt, Cmp::Lt, false),
                    op::S_LESS_THAN => (Cmp::Lt, Cmp::Lt, true),
                    op::U_LESS_THAN_EQUAL => (Cmp::Lt, Cmp::Le, false),
                    op::S_LESS_THAN_EQUAL => (Cmp::Lt, Cmp::Le, true),
                    op::U_GREATER_THAN => (Cmp::Gt, Cmp::Gt, false),
                    op::S_GREATER_THAN => (Cmp::Gt, Cmp::Gt, true),
                    op::U_GREATER_THAN_EQUAL => (Cmp::Gt, Cmp::Ge, false),
                    _ => (Cmp::Gt, Cmp::Ge, true),
                };
                let p_hi = l.new_pred()?;
                let p_eq = l.new_pred()?;
                let p_lo = l.new_pred()?;
                l.emit(OpR::Isetp { p: p_hi, a: ahi, b: SrcR::Reg(bhi), cmp: strict_cmp, signed, acc: VPT });
                l.emit(OpR::Isetp { p: p_eq, a: ahi, b: SrcR::Reg(bhi), cmp: Cmp::Eq, signed: false, acc: VPT });
                l.emit(OpR::Isetp { p: p_lo, a: alo, b: SrcR::Reg(blo), cmp: lo_cmp, signed: false, acc: p_eq });
                let one = l.reg(Val::K(1))?;
                let r1 = (l.val(1), 0);
                let r2 = (l.val(1), 0);
                l.emit(OpR::Sel { d: r1, a: one, b: SrcR::Imm(0), p: p_hi, p_not: false });
                l.emit(OpR::Sel { d: r2, a: one, b: SrcR::Imm(0), p: p_lo, p_not: false });
                let r_or = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: r_or, a: r1, b: SrcR::Reg(r2), c: VRZ, lut: 0xfc });
                l.emit(OpR::Isetp { p, a: r_or, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
            }
            _ => return Err(Error::Unsupported(opc)),
        }
        return Ok(Val::P(p));
    }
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
        op::F_ORD_EQUAL | op::F_UNORD_EQUAL => (Cmp::Eq, false, true),
        op::F_ORD_NOT_EQUAL | op::F_UNORD_NOT_EQUAL => (Cmp::Ne, false, true),
        op::F_ORD_LESS_THAN | op::F_UNORD_LESS_THAN => (Cmp::Lt, false, true),
        op::F_ORD_LESS_THAN_EQUAL | op::F_UNORD_LESS_THAN_EQUAL => (Cmp::Le, false, true),
        op::F_ORD_GREATER_THAN | op::F_UNORD_GREATER_THAN => (Cmp::Gt, false, true),
        op::F_ORD_GREATER_THAN_EQUAL | op::F_UNORD_GREATER_THAN_EQUAL => (Cmp::Ge, false, true),
        _ => return Err(Error::Unsupported(opc)),
    };
    let p = l.new_pred()?;
    if float {
        let half = l.is_f16(operand_ty);
        let x = float_val_as_f32(l, x, half)?;
        let y = float_val_as_f32(l, y, half)?;
        let a = l.reg(x)?;
        let b = l.src(y)?;
        l.emit(OpR::Fsetp { p, a, b, cmp });
    } else {
        let (x, y) = if let Some((w, _)) = l.int_width(operand_ty) {
            if w < 32 {
                (mask_subword(l, x, w, signed)?, mask_subword(l, y, w, signed)?)
            } else {
                (x, y)
            }
        } else {
            (x, y)
        };
        let a = l.reg(x)?;
        let b = l.src(y)?;
        l.emit(OpR::Isetp { p, a, b, cmp, signed, acc: VPT });
    }
    Ok(Val::P(p))
}

pub fn compile(words: &[u32]) -> Result<Kernel, Error> {
    compile_stage(words, None)
}

pub fn compile_stage(words: &[u32], want_stage: Option<ShaderStage>) -> Result<Kernel, Error> {
    let m = Module::parse(words)?;
    let mut entry_compute = None;
    let mut entry_vertex = None;
    let mut entry_fragment = None;
    let mut stage = ShaderStage::Compute;

    // Pre-scan entry points so we know which execution model we are compiling.
    for i in m.insts() {
        if i.op == op::ENTRY_POINT && i.args.len() >= 2 {
            match i.args[0] {
                EXEC_MODEL_GL_COMPUTE if entry_compute.is_none() => entry_compute = Some(i.args[1]),
                EXEC_MODEL_VERTEX if entry_vertex.is_none() => entry_vertex = Some(i.args[1]),
                EXEC_MODEL_FRAGMENT if entry_fragment.is_none() => entry_fragment = Some(i.args[1]),
                _ => {}
            }
        }
    }
    let entry = match want_stage {
        Some(ShaderStage::Compute) => {
            stage = ShaderStage::Compute;
            entry_compute
        }
        Some(ShaderStage::Vertex) => {
            stage = ShaderStage::Vertex;
            entry_vertex
        }
        Some(ShaderStage::Fragment) => {
            stage = ShaderStage::Fragment;
            entry_fragment
        }
        None => {
            if let Some(e) = entry_compute {
                stage = ShaderStage::Compute;
                Some(e)
            } else if let Some(e) = entry_vertex {
                stage = ShaderStage::Vertex;
                Some(e)
            } else if let Some(e) = entry_fragment {
                stage = ShaderStage::Fragment;
                Some(e)
            } else {
                None
            }
        }
    };
    if entry.is_none() {
        return Err(Error::NoComputeEntry);
    }

    let mut l = Lower {
        stage,
        tys: BTreeMap::new(),
        consts: BTreeMap::new(),
        consts64: BTreeMap::new(),
        bool_consts: BTreeMap::new(),
        const_composites: BTreeMap::new(),
        decos: BTreeMap::new(),
        member_offsets: BTreeMap::new(),
        vars: BTreeMap::new(),
        vals: BTreeMap::new(),
        glsl: None,
        local: [1, 1, 1],
        code: Vec::new(),
        next_val: 0,
        widths: Vec::new(),
        next_pred: 0,
        pred: None,
        label_pred: BTreeMap::new(),
        pending_merge: None,
        shared: BTreeMap::new(),
        shared_bytes: 0,
        barriers: 0,
        array_len: BTreeMap::new(),
        label_at: BTreeMap::new(),
        loops: Vec::new(),
        loop_depth: 0,
        next_synth_lbl: 0x4000_0000,
        bases: BTreeMap::new(),
        set_bindings: Vec::new(),
        image_slots: BTreeMap::new(),
        image_bindings: Vec::new(),
        var_images: BTreeMap::new(),
        builtin_cache: BTreeMap::new(),
        push_bytes: 0,
        fvars: BTreeMap::new(),
        local_arrays: BTreeMap::new(),
        local_bytes: 0,
        stage_outs: Vec::new(),
        input_locations: 0,
        output_locations: 0,
        uses_vertex_id: false,
        uses_instance_id: false,
        uses_frag_coord: false,
        writes_position: false,
        writes_depth: false,
        uses_kill: false,
        depth: 0,
        known: BTreeMap::new(),
        signed_zeros: false,
        no_contract: BTreeSet::new(),
        precise: BTreeSet::new(),
        sums: BTreeMap::new(),
        addr_cache: BTreeMap::new(),
        val_types: BTreeMap::new(),
    };
    let funcs = parse_module_decls(&m, &mut l, entry)?;
    let mut bindings = bind_module_vars(&mut l)?;

    // Pass 2: the entry function's body, with calls inlined.
    let (_, body) = funcs.get(&entry.unwrap_or(0)).ok_or(Error::NoComputeEntry)?;
    run_body(&mut l, &funcs, body, false)?;
    // Fragment outputs are pinned to R0..R3 (loc 0), R4..R7 (loc 1), etc. right before EXIT.
    let mut frag_pins: Vec<(VReg, u8)> = Vec::new();
    let mut frag_roots: Vec<VReg> = Vec::new();
    if l.stage == ShaderStage::Fragment && !l.stage_outs.is_empty() {
        let frag_exit_lbl = l.synth_label();
        let has_early_exit = l.code.iter().any(|vi| matches!(vi.op, OpR::Exit));
        if has_early_exit {
            for vi in l.code.iter_mut() {
                if matches!(vi.op, OpR::Exit) {
                    vi.op = OpR::Bra { rel: 0 };
                    vi.target = Some(frag_exit_lbl);
                }
            }
        }
        l.label_at.insert(frag_exit_lbl, l.code.len());
        for (loc, attr, regs) in &l.stage_outs {
            for (c, &r) in regs.iter().enumerate() {
                let phys_r = if *attr == 0x7c { 16 } else { (*loc as u8).min(3) * 4 + c as u8 };
                frag_pins.push((r, phys_r));
                frag_roots.push(r);
            }
        }
    }
    l.code.push(VInstr { pred: None, op: OpR::Exit, target: None });

    // Twice: copies propagated away show more work to be the same.
    for _ in 0..2 {
        common_subexpressions(&mut l.code, l.widths.len(), &l.label_at, &mut l.precise, &frag_roots);
        copy_propagate(&mut l.code, l.widths.len(), &l.label_at, &l.loops, &frag_roots);
    }
    fuse(&mut l.code, l.widths.len(), &l.label_at, &l.precise);
    copy_propagate(&mut l.code, l.widths.len(), &l.label_at, &l.loops, &frag_roots);
    coalesce_moves(&mut l.code, l.widths.len(), &l.label_at);
    dead_code(&mut l.code, l.widths.len(), &l.label_at, &frag_roots);
    vector_loads(&mut l);

    let threads: u32 = l.local.iter().product();
    let mut tried = Vec::new();
    for (predicated, arms) in [(true, true), (false, true), (true, false), (false, false)] {
        let (mut code, mut label_at, mut loops) = (l.code.clone(), l.label_at.clone(), l.loops.clone());
        let mut widths = l.widths.clone();
        hoist_invariants(&mut code, widths.len(), &mut label_at, &mut loops, predicated);
        common_subexpressions(&mut code, widths.len(), &label_at, &mut l.precise.clone(), &frag_roots);
        dead_code(&mut code, widths.len(), &label_at, &frag_roots);
        reorder_virtual(&mut code, &label_at, arms);
        let (out, regs, spill_bytes) =
            allocate_with_spill(&mut code, &mut widths, &mut label_at, &mut loops, l.local_bytes, &frag_pins)?;
        tried.push((resident_warps(regs, threads, l.shared_bytes), code, label_at, out, regs, spill_bytes));
    }
    let enough = tried.iter().map(|t| t.0).max().unwrap_or(0).min(MIN_RESIDENT_WARPS);
    let pick = tried.iter().position(|t| t.0 >= enough).unwrap_or(0);
    let (_, vcode, label_at, mut code, regs, spill_bytes) = tried.swap_remove(pick);
    l.code = vcode;
    l.label_at = label_at;
    let total_local_bytes = l.local_bytes + spill_bytes;
    let keep: Vec<bool> = l
        .code
        .iter()
        .zip(&code)
        .map(|(vi, ins)| !matches!(vi.op, OpR::Nop) && !matches!(ins.op, OpR::Mov { d, s: SrcR::Reg(s) } if d == s))
        .collect();
    let mut new_at = Vec::with_capacity(keep.len() + 1);
    let mut kept = 0usize;
    for &k in &keep {
        new_at.push(kept);
        kept += k as usize;
    }
    new_at.push(kept);
    for (i, vi) in l.code.iter().enumerate() {
        if let Some(t) = vi.target {
            let at = new_at[*l.label_at.get(&t).ok_or(Error::BadId(t))?];
            let rel = (at as i64 - (new_at[i] as i64 + 1)) * 16;
            code[i].op = match code[i].op {
                OpR::Bra { .. } => OpR::Bra { rel },
                OpR::Bssy { b, .. } => OpR::Bssy { b, rel },
                other => other,
            };
        }
    }
    let code: Vec<Instr> = code.into_iter().zip(&keep).filter(|(_, &k)| k).map(|(c, _)| c).collect();
    let does_global_store = l.code.iter().any(|vi| matches!(vi.op, OpR::Stg { .. } | OpR::Atomg { .. } | OpR::Sust { .. }));
    let code = schedule(code);
    let bytes = sm86::assemble(&code);
    bindings.sort_unstable();
    l.set_bindings.sort_unstable();
    l.set_bindings.dedup();
    let sph = match l.stage {
        ShaderStage::Compute => Sph::default(),
        ShaderStage::Vertex => Sph::vertex(
            total_local_bytes,
            l.input_locations.count_ones(),
            l.output_locations.count_ones(),
            l.uses_vertex_id,
            l.uses_instance_id,
            l.writes_position,
            does_global_store,
        ),
        ShaderStage::Fragment => Sph::fragment(
            total_local_bytes,
            l.input_locations.count_ones(),
            l.output_locations.count_ones(),
            l.uses_frag_coord,
            l.writes_depth,
            l.uses_kill,
            does_global_store,
        ),
    };
    Ok(Kernel {
        code,
        bytes,
        stage: l.stage,
        regs,
        local_size: l.local,
        bindings,
        set_bindings: l.set_bindings,
        image_bindings: l.image_bindings,
        push_bytes: l.push_bytes,
        shared_bytes: l.shared_bytes,
        local_bytes: total_local_bytes,
        barriers: l.barriers,
        input_locations: l.input_locations,
        output_locations: l.output_locations,
        sph,
    })
}

#[inline(never)]
fn parse_module_decls(m: &Module<'_>, l: &mut Lower, entry: Option<u32>) -> Result<Funcs, Error> {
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
                op::FUNCTION_PARAMETER => {
                    l.val_types.insert(arg(1)?, arg(0)?);
                    f.0.push(arg(1)?);
                }
                _ => f.1.push((i.op, a.to_vec())),
            }
            continue;
        }
        match i.op {
            op::EXECUTION_MODE => {
                if arg(0)? == entry.unwrap_or(0) {
                    if arg(1)? == EXEC_MODE_LOCAL_SIZE {
                        l.local = [arg(2)?, arg(3)?, arg(4)?];
                    }
                    if arg(1)? == EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE {
                        l.signed_zeros = true;
                    }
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
                    deco::MATRIX_STRIDE => d.matrix_stride = Some(arg(2)?),
                    deco::LOCATION => d.location = Some(arg(2)?),
                    deco::FLAT => d.flat = true,
                    deco::NO_PERSPECTIVE => d.no_perspective = true,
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
                l.tys.insert(arg(0)?, Ty::Int { width: arg(1)?, signed: arg(2)? != 0 });
            }
            op::TYPE_FLOAT => {
                l.tys.insert(arg(0)?, Ty::Float { width: arg(1)? });
            }
            op::TYPE_VECTOR => {
                l.tys.insert(arg(0)?, Ty::Vector { elem: arg(1)?, n: arg(2)? });
            }
            op::TYPE_MATRIX => {
                l.tys.insert(arg(0)?, Ty::Matrix { col_ty: arg(1)?, cols: arg(2)? });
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
                l.tys.insert(arg(0)?, Ty::Ptr { storage: arg(1)?, pointee: arg(2)? });
            }
            op::TYPE_FUNCTION | op::TYPE_FORWARD_POINTER => {
                l.tys.insert(arg(0)?, Ty::Other);
            }
            op::CONSTANT | op::SPEC_CONSTANT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                if l.is_64(ty) {
                    let lo = arg(2)? as u64;
                    let hi = a.get(3).copied().unwrap_or(0) as u64;
                    l.consts64.insert(id, lo | (hi << 32));
                } else {
                    l.consts.insert(id, arg(2)?);
                }
            }
            op::CONSTANT_TRUE | op::SPEC_CONSTANT_TRUE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                l.bool_consts.insert(id, true);
            }
            op::CONSTANT_FALSE | op::SPEC_CONSTANT_FALSE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                l.bool_consts.insert(id, false);
            }
            op::CONSTANT_NULL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                if matches!(l.tys.get(&ty), Some(Ty::Bool)) {
                    l.bool_consts.insert(id, false);
                } else if l.is_64(ty) {
                    l.consts64.insert(id, 0);
                } else {
                    l.consts.insert(id, 0);
                }
            }
            op::CONSTANT_COMPOSITE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                l.const_composites.insert(id, a[2..].to_vec());
            }
            op::VARIABLE => {
                let ty = arg(0)?;
                let id = arg(1)?;
                let class = arg(2)?;
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee, .. }) => *pointee,
                    _ => return Err(Error::Shape("variable type")),
                };
                l.val_types.insert(id, ty);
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
    Ok(funcs)
}

#[inline(never)]
fn bind_module_vars(l: &mut Lower) -> Result<Vec<u32>, Error> {
    let mut bindings = Vec::new();
    let vars: Vec<(u32, (u32, u32))> = l.vars.iter().map(|(k, v)| (*k, *v)).collect();
    for (id, (pointee, class)) in vars {
        let d = l.decos.get(&id);
        match class {
            storage::STORAGE_BUFFER | storage::UNIFORM => {
                let binding = d.and_then(|d| d.binding).ok_or(Error::Shape("buffer without binding"))?;
                let set = d.and_then(|d| d.set).unwrap_or(0);
                if set == 0 {
                    if binding >= abi::MAX_BINDINGS {
                        return Err(Error::Shape("binding above 31"));
                    }
                    l.bases.insert(binding, abi::BUFFERS + 8 * binding as u16);
                    bindings.push(binding);
                } else {
                    if set > abi::ext::MAX_SETS {
                        return Err(Error::Shape("descriptor set above 8"));
                    }
                    l.set_bindings.push((set, binding));
                }
                l.vals.insert(id, Val::BufPtr { set, binding, index: Opnd::K(0), stride: 0, offset: 0, pointee });
            }
            storage::UNIFORM_CONSTANT => {
                let binding = d.and_then(|d| d.binding).unwrap_or(0);
                let set = d.and_then(|d| d.set).unwrap_or(0);
                match l.tys.get(&pointee) {
                    Some(Ty::Sampler) => {
                        l.vals.insert(id, Val::SamplerVal);
                    }
                    Some(Ty::Image) | Some(Ty::SampledImage) => {
                        let next = l.image_slots.len() as u16;
                        let slot = *l.image_slots.entry((set, binding)).or_insert_with(|| {
                            l.image_bindings.push((set, binding));
                            next
                        });
                        if slot as u32 >= abi::ext::MAX_IMAGES {
                            return Err(Error::Shape("more than 16 image bindings"));
                        }
                        l.var_images.insert(id, (slot, pointee));
                        l.vals.insert(id, Val::ImageVal { slot, image_ty: pointee });
                    }
                    _ => {
                        if set == 0 && binding < abi::MAX_BINDINGS {
                            l.bases.insert(binding, abi::BUFFERS + 8 * binding as u16);
                            bindings.push(binding);
                        }
                        l.vals.insert(id, Val::BufPtr { set, binding, index: Opnd::K(0), stride: 0, offset: 0, pointee });
                    }
                }
            }
            storage::PUSH_CONSTANT => {
                l.vals.insert(id, Val::PushPtr { offset: 0, pointee });
            }
            storage::INPUT => {
                if let Some(kind) = d.and_then(|d| d.builtin) {
                    l.vals.insert(id, Val::BuiltinPtr { kind });
                } else if let Some(loc) = d.and_then(|d| d.location) {
                    if loc < 32 {
                        l.input_locations |= 1 << loc;
                    }
                    let flat = d.map_or(false, |d| d.flat || d.no_perspective);
                    l.vals.insert(id, Val::StageInPtr { attr: 0x80 + 16 * loc, comp: ALL, flat, pointee });
                } else {
                    return Err(Error::Shape("input without BuiltIn or Location"));
                }
            }
            storage::OUTPUT => {
                let (attr, loc) = if let Some(kind) = d.and_then(|d| d.builtin) {
                    match kind {
                        builtin::POSITION => {
                            l.writes_position = true;
                            (0x70, 0)
                        }
                        builtin::POINT_SIZE => (0x6c, 0),
                        builtin::FRAG_DEPTH => {
                            l.writes_depth = true;
                            (0x7c, 31)
                        }
                        _ => return Err(Error::Shape("unsupported output built-in")),
                    }
                } else if let Some(loc) = d.and_then(|d| d.location) {
                    if loc < 32 {
                        l.output_locations |= 1 << loc;
                    }
                    (0x80 + 16 * loc, loc)
                } else {
                    return Err(Error::Shape("output without BuiltIn or Location"));
                };
                if l.stage == ShaderStage::Fragment {
                    let n = match l.tys.get(&pointee) {
                        Some(Ty::Vector { n, .. }) => *n as usize,
                        _ => 1,
                    };
                    let regs: Vec<VReg> = (0..n).map(|_| (l.val(1), 0)).collect();
                    l.fvars.insert(id, regs.clone());
                    l.stage_outs.push((loc, attr, regs));
                }
                l.vals.insert(id, Val::StageOutPtr { attr, var: id, comp: ALL, pointee });
            }
            storage::WORKGROUP => {
                let (elem, n, elem_bytes) = match l.tys.get(&pointee) {
                    Some(Ty::Array { elem }) => {
                        let n = *l.array_len.get(&pointee).ok_or(Error::Shape("shared array length"))?;
                        (*elem, n, l.ty_size(*elem))
                    }
                    _ => (pointee, 1, l.ty_size(pointee)),
                };
                let _ = elem;
                l.shared.insert(id, l.shared_bytes);
                let total = (elem_bytes * n).max(4);
                l.shared_bytes = (l.shared_bytes + total + 15) & !15;
                l.vals.insert(id, Val::SharedArr { var: id, pointee });
            }
            _ => return Err(Error::Shape("unsupported variable storage class")),
        }
    }
    Ok(bindings)
}

/// Four 32-bit loads of neighbouring words, 16-byte aligned, from one address under
/// one predicate in one block with no store between: one LDG.E.128 into four
/// consecutive registers, whose readers then read those.
#[inline(never)]
fn vector_loads(l: &mut Lower) {
    let labels: BTreeSet<usize> = l.label_at.values().copied().collect();
    let (defs, _, wide) = def_counts(&l.code, l.widths.len());
    let zeros = known_zeros(&l.code, l.widths.len());
    let aligned = |a: VReg| a.1 == 0 && zeros[a.0 as usize] >= 4;
    let mut start = 0;
    while start < l.code.len() {
        let mut end = start + 1;
        while end < l.code.len() && !labels.contains(&end) && !sched::pinned_op(&l.code[end].op) {
            end += 1;
        }
        // (address, predicate) -> [(position, offset, destination)]
        let mut groups: BTreeMap<(u32, Option<(u8, bool)>), Vec<(usize, i32, VReg)>> = BTreeMap::new();
        let mut renames: Vec<(u32, u32)> = Vec::new();
        for i in start..end {
            match l.code[i].op {
                OpR::Stg { .. } | OpR::Sts { .. } | OpR::Stl { .. } | OpR::Atomg { .. } | OpR::Atoms { .. } | OpR::BarSync => {
                    groups.clear()
                }
                OpR::Ldg { d, addr, off, mem: Mem::B32 }
                    if aligned(addr) && d.1 == 0 && defs[d.0 as usize] == 1 && !wide[d.0 as usize] =>
                {
                    let g = groups.entry((addr.0, l.code[i].pred)).or_default();
                    g.push((i, off, d));
                    let base = off & !15;
                    let quad: Vec<(usize, i32, VReg)> = (0..4).filter_map(|k| g.iter().find(|e| e.1 == base + 4 * k).copied()).collect();
                    if quad.len() == 4 {
                        let first = quad.iter().map(|e| e.0).min().unwrap_or(i);
                        let v = l.val(4);
                        let pred = l.code[first].pred;
                        l.code[first] = VInstr { pred, op: OpR::Ldg { d: (v, 0), addr, off: base, mem: Mem::B128 }, target: None };
                        for (k, e) in quad.iter().enumerate() {
                            if e.0 != first {
                                l.code[e.0] = VInstr { pred: None, op: OpR::Nop, target: None };
                            }
                            renames.push((e.2 .0, k as u32));
                            let _ = v;
                        }
                        let nv = v;
                        for (src, k) in renames.drain(..) {
                            for vi in l.code.iter_mut() {
                                vi.op = vi.op.map(|r: VReg| if r.0 == src && r != VRZ { (nv, k as u8) } else { r });
                            }
                        }
                        g.retain(|e| !quad.iter().any(|q| q.0 == e.0));
                    }
                }
                _ => {}
            }
        }
        start = end;
    }
}

/// Low bits known to be zero in each value (its low word for a pair), over every
/// definition, iterated down from "all zero" to a fixed point. Buffer bases are 16-byte
/// aligned (Satin's root table refuses others), so an address made from the root
/// table has at least 4 more.
fn known_zeros(code: &[VInstr], nvals: usize) -> Vec<u32> {
    let mut z = alloc::vec![32u32; nvals];
    let of = |z: &[u32], r: VReg| if r == VRZ { 32 } else if r.1 != 0 { 0 } else { z[r.0 as usize] };
    let src = |z: &[u32], s: SrcR<VReg>| match s {
        SrcR::Reg(r) => of(z, r),
        SrcR::Imm(k) => k.trailing_zeros(),
        SrcR::Cbuf { .. } => 0,
    };
    loop {
        let mut changed = false;
        for vi in code {
            let (d, v) = match vi.op {
                OpR::Mov { d, s } => (d, src(&z, s)),
                OpR::Imad { d, a, b, c, .. } => (d, (of(&z, a) + src(&z, b)).min(of(&z, c)).min(32)),
                OpR::Iadd3 { d, a, b, c, .. } => (d, of(&z, a).min(src(&z, b)).min(of(&z, c))),
                OpR::Lop3 { d, a, b, c, lut: 0xc0 } if c == VRZ => (d, of(&z, a).max(src(&z, b))),
                OpR::Shf { d, a, s: SrcR::Imm(k), right: false, .. } => (d, (of(&z, a) + k).min(32)),
                OpR::ImadWideCb { d, a, b, .. } => (d, (of(&z, a) + of(&z, b)).min(4)),
                _ => {
                    // Anything else: nothing known about what it writes.
                    vi.op.regs(&mut |r: VReg, def, _| {
                        if def && r != VRZ && z[r.0 as usize] != 0 {
                            z[r.0 as usize] = 0;
                            changed = true;
                        }
                    });
                    continue;
                }
            };
            if d == VRZ || d.1 != 0 {
                continue;
            }
            if v < z[d.0 as usize] {
                z[d.0 as usize] = v;
                changed = true;
            }
        }
        if !changed {
            return z;
        }
    }
}

/// Half of the 48 warps a GA10x SM can hold.
const MIN_RESIDENT_WARPS: u32 = 24;

/// Warps of this kernel an Ampere GA10x SM holds at once: 64K registers allocated per
/// warp in 256s, at most 1536 threads, 16 workgroups and 100 KiB of shared memory.
fn resident_warps(regs: u32, threads: u32, shared: u32) -> u32 {
    let warps = threads.div_ceil(32).max(1);
    let per_warp = (regs.max(1) * 32).div_ceil(256) * 256;
    let by_regs = 65536 / (per_warp * warps);
    let by_threads = 1536 / (warps * 32);
    let by_shared = if shared == 0 { 16 } else { (100 * 1024) / shared };
    by_regs.min(by_threads).min(by_shared).min(16) * warps
}

/// Trips at most this many, and at most this much SPIR-V lowered in all, for a loop to
/// be unrolled.
const UNROLL_TRIPS: u32 = 8;
const UNROLL_OPS: usize = 640;

/// A loop at `body[at]` (its header label) worth unrolling: innermost, straight-line
/// (no `if`, return or call), counting a local variable `v` from a constant set just
/// before the loop by a constant step, while `v <op> constant`, with `v` stored nowhere
/// else in it. Returns the merge label's position, the trip count and the exit test's
/// position.
fn plan_unroll(l: &Lower, body: &[(u16, Vec<u32>)], headers: &BTreeMap<u32, (u32, u32)>, at: usize) -> Option<(usize, u32, usize)> {
    let (o, a) = &body[at];
    if *o != op::LABEL {
        return None;
    }
    let &(merge, _) = headers.get(a.first()?)?;
    let end = (at + 1..body.len()).find(|&k| body[k].0 == op::LABEL && body[k].1.first() == Some(&merge))?;
    let range = &body[at + 1..end];
    let count = |want: u16| range.iter().filter(|(o, _)| *o == want).count();
    if count(op::LOOP_MERGE) != 1 || count(op::BRANCH_CONDITIONAL) != 1 {
        return None;
    }
    let refused = [
        op::SELECTION_MERGE,
        op::SWITCH,
        op::PHI,
        op::RETURN,
        op::RETURN_VALUE,
        op::KILL,
        op::DEMOTE_TO_HELPER_INVOCATION,
        op::TERMINATE_INVOCATION,
        op::FUNCTION_CALL,
        op::CONTROL_BARRIER,
    ];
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
                Some(Ty::Ptr { pointee, .. }) => matches!(l.tys.get(pointee), Some(Ty::Int { width: 32, .. })),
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

fn can_predicate_selection(
    body: &[(u16, Vec<u32>)],
    sel_pos: usize,
    merge_lbl: u32,
    loop_targets: &BTreeSet<u32>,
    in_loop: bool,
) -> bool {
    let mut k = sel_pos + 1;
    while k < body.len() {
        let (o, a) = &body[k];
        if *o == op::LABEL && a.first() == Some(&merge_lbl) {
            let mut j = k + 1;
            while j < body.len() && body[j].0 == op::PHI {
                return false;
            }
            let _ = &mut j;
            return true;
        }
        match *o {
            op::SELECTION_MERGE | op::LOOP_MERGE | op::SWITCH | op::CONTROL_BARRIER | op::PHI => return false,
            op::RETURN | op::RETURN_VALUE | op::KILL | op::DEMOTE_TO_HELPER_INVOCATION | op::TERMINATE_INVOCATION if in_loop => {
                return false;
            }
            op::BRANCH => {
                if let Some(t) = a.first() {
                    if loop_targets.contains(t) {
                        return false;
                    }
                }
            }
            op::BRANCH_CONDITIONAL => {
                if a.get(1).is_some_and(|t| loop_targets.contains(t)) || a.get(2).is_some_and(|f| loop_targets.contains(f)) {
                    return false;
                }
            }
            _ => {}
        }
        k += 1;
    }
    false
}

/// Walks an access chain over `Val::BufPtr`, `Val::AddrPtr`, `Val::PushPtr`, `Val::SharedPtr`.
fn walk_access_chain(l: &mut Lower, base: Val, idx: &[u32]) -> Result<Val, Error> {
    let mut cur = base;
    let mut pos = 0usize;
    while pos < idx.len() {
        let idx_id = idx[pos];
        let mut advance = true;
        match cur {
            Val::BufPtr { set, binding, mut index, mut stride, mut offset, pointee } => {
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Struct { members }) => {
                        let member = *l.consts.get(&idx_id).ok_or(Error::Shape("struct member index not constant"))?;
                        let mty = *members.get(member as usize).ok_or(Error::Shape("struct member out of range"))?;
                        offset += l.member_offsets.get(&(pointee, member)).copied().unwrap_or(0);
                        cur = Val::BufPtr { set, binding, index, stride, offset, pointee: mty };
                    }
                    Some(Ty::Array { elem }) => {
                        let elem_stride = l.decos.get(&pointee).and_then(|d| d.stride).unwrap_or_else(|| l.ty_size(elem));
                        match l.get(idx_id)? {
                            Val::K(k) => {
                                offset += k.wrapping_mul(elem_stride);
                            }
                            Val::R(r) if matches!(index, Opnd::K(0)) && stride == 0 => {
                                if let Some((root, k)) = l.sums.get(&r).copied() {
                                    if root != VRZ && (k as u64) * (elem_stride as u64) + (offset as u64) < (1 << 23) {
                                        offset += k * elem_stride;
                                        index = Opnd::R(root);
                                    } else {
                                        index = Opnd::R(r);
                                    }
                                } else {
                                    index = Opnd::R(r);
                                }
                                stride = elem_stride;
                            }
                            other => {
                                let r = l.reg(other)?;
                                index = fold_dyn_index(l, index, stride, r, elem_stride);
                                stride = 1;
                            }
                        }
                        cur = Val::BufPtr { set, binding, index, stride, offset, pointee: elem };
                    }
                    Some(Ty::Matrix { col_ty, .. }) => {
                        let col_stride = l.decos.get(&pointee).and_then(|d| d.matrix_stride).unwrap_or_else(|| l.ty_size(col_ty));
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k.wrapping_mul(col_stride),
                            other => {
                                let r = l.reg(other)?;
                                index = fold_dyn_index(l, index, stride, r, col_stride);
                                stride = 1;
                            }
                        }
                        cur = Val::BufPtr { set, binding, index, stride, offset, pointee: col_ty };
                    }
                    Some(Ty::Vector { elem, .. }) => {
                        let elem_sz = l.ty_size(elem);
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k.wrapping_mul(elem_sz),
                            other => {
                                let r = l.reg(other)?;
                                index = fold_dyn_index(l, index, stride, r, elem_sz);
                                stride = 1;
                            }
                        }
                        cur = Val::BufPtr { set, binding, index, stride, offset, pointee: elem };
                    }
                    _ => return Err(Error::Shape("buffer access chain target")),
                }
            }
            Val::AddrPtr { mut addr, mut offset, pointee } => {
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Struct { members }) => {
                        let member = *l.consts.get(&idx_id).ok_or(Error::Shape("struct member index"))?;
                        let mty = *members.get(member as usize).ok_or(Error::Shape("member"))?;
                        offset += l.member_offsets.get(&(pointee, member)).copied().unwrap_or(0);
                        cur = Val::AddrPtr { addr, offset, pointee: mty };
                    }
                    Some(Ty::Array { elem }) => {
                        let elem_stride = l.decos.get(&pointee).and_then(|d| d.stride).unwrap_or_else(|| l.ty_size(elem));
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k.wrapping_mul(elem_stride),
                            other => {
                                let r = l.reg(other)?;
                                let d = (l.val(2), 0);
                                let sr = l.reg(Val::K(elem_stride))?;
                                l.emit(OpR::ImadWide { d, a: r, b: SrcR::Reg(sr), c: addr, signed: false });
                                addr = d;
                            }
                        }
                        cur = Val::AddrPtr { addr, offset, pointee: elem };
                    }
                    Some(Ty::Vector { elem, .. }) => {
                        let elem_sz = l.ty_size(elem);
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k.wrapping_mul(elem_sz),
                            other => {
                                let r = l.reg(other)?;
                                let d = (l.val(2), 0);
                                let sr = l.reg(Val::K(elem_sz))?;
                                l.emit(OpR::ImadWide { d, a: r, b: SrcR::Reg(sr), c: addr, signed: false });
                                addr = d;
                            }
                        }
                        cur = Val::AddrPtr { addr, offset, pointee: elem };
                    }
                    _ => return Err(Error::Shape("BDA access chain target")),
                }
            }
            Val::PushPtr { mut offset, pointee } => {
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Struct { members }) => {
                        let member = *l.consts.get(&idx_id).ok_or(Error::Shape("push member"))?;
                        let mty = *members.get(member as usize).ok_or(Error::Shape("member"))?;
                        offset += l.member_offsets.get(&(pointee, member)).copied().unwrap_or(0);
                        cur = Val::PushPtr { offset, pointee: mty };
                    }
                    Some(Ty::Array { elem }) => {
                        let elem_stride = l.decos.get(&pointee).and_then(|d| d.stride).unwrap_or_else(|| l.ty_size(elem));
                        let k = *l.consts.get(&idx_id).ok_or(Error::Shape("dynamic push array index"))?;
                        cur = Val::PushPtr { offset: offset + k * elem_stride, pointee: elem };
                    }
                    Some(Ty::Matrix { col_ty, .. }) => {
                        let col_stride = l.decos.get(&pointee).and_then(|d| d.matrix_stride).unwrap_or_else(|| l.ty_size(col_ty));
                        let k = *l.consts.get(&idx_id).ok_or(Error::Shape("dynamic push matrix index"))?;
                        cur = Val::PushPtr { offset: offset + k * col_stride, pointee: col_ty };
                    }
                    Some(Ty::Vector { elem, .. }) => {
                        let elem_sz = l.ty_size(elem);
                        let k = *l.consts.get(&idx_id).ok_or(Error::Shape("dynamic push vector index"))?;
                        cur = Val::PushPtr { offset: offset + k * elem_sz, pointee: elem };
                    }
                    _ => return Err(Error::Shape("push constant chain")),
                }
            }
            Val::BuiltinPtr { kind } => {
                let comp = *l.consts.get(&idx_id).ok_or(Error::Shape("built-in index"))?;
                cur = Val::BuiltinCompPtr { kind, comp };
            }
            Val::StageInPtr { attr, comp, flat, pointee } => {
                let k = *l.consts.get(&idx_id).ok_or(Error::Shape("stage input dynamic index"))?;
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Vector { elem, .. }) => {
                        cur = Val::StageInPtr { attr, comp: k, flat, pointee: elem };
                    }
                    Some(Ty::Matrix { col_ty, .. }) => {
                        cur = Val::StageInPtr { attr: attr + 16 * k, comp, flat, pointee: col_ty };
                    }
                    _ => return Err(Error::Shape("stage input chain")),
                }
            }
            Val::StageOutPtr { attr, var, comp, pointee } => {
                let k = *l.consts.get(&idx_id).ok_or(Error::Shape("stage output dynamic index"))?;
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Vector { elem, .. }) => {
                        cur = Val::StageOutPtr { attr, var, comp: k, pointee: elem };
                    }
                    Some(Ty::Matrix { col_ty, .. }) => {
                        cur = Val::StageOutPtr { attr: attr + 16 * k, var, comp, pointee: col_ty };
                    }
                    _ => return Err(Error::Shape("stage output chain")),
                }
            }
            Val::SharedArr { var, pointee } => {
                let base_off = *l.shared.get(&var).ok_or(Error::BadId(var))?;
                cur = Val::SharedPtr { base: base_off, index: Opnd::K(0), stride: 0, offset: 0, pointee };
                advance = false;
            }
            Val::SharedPtr { base, mut index, mut stride, mut offset, pointee } => {
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Array { elem }) => {
                        let elem_stride = l.decos.get(&pointee).and_then(|d| d.stride).unwrap_or_else(|| l.ty_size(elem));
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k * elem_stride,
                            other => {
                                let r = l.reg(other)?;
                                index = fold_dyn_index(l, index, stride, r, elem_stride);
                                stride = 1;
                            }
                        }
                        cur = Val::SharedPtr { base, index, stride, offset, pointee: elem };
                    }
                    Some(Ty::Struct { members }) => {
                        let member = *l.consts.get(&idx_id).ok_or(Error::Shape("shared struct member"))?;
                        let mty = *members.get(member as usize).ok_or(Error::Shape("member"))?;
                        offset += l.member_offsets.get(&(pointee, member)).copied().unwrap_or(0);
                        cur = Val::SharedPtr { base, index, stride, offset, pointee: mty };
                    }
                    Some(Ty::Vector { elem, .. }) => {
                        let elem_sz = l.ty_size(elem);
                        match l.get(idx_id)? {
                            Val::K(k) => offset += k * elem_sz,
                            other => {
                                let r = l.reg(other)?;
                                index = fold_dyn_index(l, index, stride, r, elem_sz);
                                stride = 1;
                            }
                        }
                        cur = Val::SharedPtr { base, index, stride, offset, pointee: elem };
                    }
                    _ => return Err(Error::Shape("shared access chain")),
                }
            }
            Val::VarPtr { var, comp: ALL, dyn_idx: None, pointee } => {
                let elem = match l.tys.get(&pointee) {
                    Some(Ty::Vector { elem, .. }) | Some(Ty::Array { elem }) => *elem,
                    _ => pointee,
                };
                if let Some(&k) = l.consts.get(&idx_id) {
                    cur = Val::VarPtr { var, comp: k, dyn_idx: None, pointee: elem };
                } else {
                    let r = l.reg(l.get(idx_id)?)?;
                    cur = Val::VarPtr { var, comp: 0, dyn_idx: Some(r), pointee: elem };
                }
            }
            _ => return Err(Error::Shape("access chain base")),
        }
        if advance {
            pos += 1;
        }
    }
    Ok(cur)
}

fn fold_dyn_index(l: &mut Lower, old_idx: Opnd, old_stride: u32, new_r: VReg, new_stride: u32) -> Opnd {
    match old_idx {
        Opnd::K(k) => {
            let base_b = k * old_stride;
            if base_b == 0 && new_stride == 1 {
                return Opnd::R(new_r);
            }
            let d = (l.val(1), 0);
            if base_b == 0 {
                l.emit(OpR::Imad { d, a: new_r, b: SrcR::Imm(new_stride), c: VRZ, signed: false });
            } else {
                let br = l.reg(Val::K(base_b)).unwrap_or(VRZ);
                l.emit(OpR::Imad { d, a: new_r, b: SrcR::Imm(new_stride), c: br, signed: false });
            }
            Opnd::R(d)
        }
        Opnd::R(old_r) => {
            let prev = if old_stride == 1 {
                old_r
            } else {
                let t = (l.val(1), 0);
                l.emit(OpR::Imad { d: t, a: old_r, b: SrcR::Imm(old_stride), c: VRZ, signed: false });
                t
            };
            let d = (l.val(1), 0);
            l.emit(OpR::Imad { d, a: new_r, b: SrcR::Imm(new_stride), c: prev, signed: false });
            Opnd::R(d)
        }
    }
}

fn load_from_addr(l: &mut Lower, ty: u32, addr: VReg, off: i32) -> Result<Val, Error> {
    if let Some((mem, _is_float, width)) = l.scalar_mem(ty) {
        if width == 64 {
            let d = (l.val(2), 0);
            l.emit(OpR::Ldg { d, addr, off, mem: Mem::B64 });
            return Ok(Val::R64(d));
        }
        let d = (l.val(1), 0);
        l.emit(OpR::Ldg { d, addr, off, mem });
        return Ok(Val::R(d));
    }
    match l.tys.get(&ty).cloned() {
        Some(Ty::Vector { elem, n }) if n <= 4 => {
            let elem_sz = l.ty_size(elem) as i32;
            let (mem, _, width) = l.scalar_mem(elem).ok_or(Error::Shape("vector element type"))?;
            if width == 64 {
                let mut r = [VRZ; 4];
                for k in 0..n as usize {
                    let d = (l.val(2), 0);
                    l.emit(OpR::Ldg { d, addr, off: off + k as i32 * elem_sz, mem: Mem::B64 });
                    r[k] = d;
                }
                return Ok(Val::Vec64 { n: n as u8, r });
            }
            let mut r = [VRZ; 4];
            for k in 0..n as usize {
                let d = (l.val(1), 0);
                l.emit(OpR::Ldg { d, addr, off: off + k as i32 * elem_sz, mem });
                r[k] = d;
            }
            Ok(Val::Vec { n: n as u8, r })
        }
        Some(Ty::Matrix { col_ty, cols }) if cols <= 4 => {
            let rows = match l.tys.get(&col_ty) {
                Some(Ty::Vector { elem, n }) => {
                    let _ = elem;
                    *n as usize
                }
                _ => return Err(Error::Shape("matrix column type")),
            };
            let col_stride = l.decos.get(&ty).and_then(|d| d.matrix_stride).unwrap_or((rows * 4) as u32) as i32;
            let mut r = [VRZ; 16];
            for c in 0..cols as usize {
                for row in 0..rows {
                    let d = (l.val(1), 0);
                    l.emit(OpR::Ldg { d, addr, off: off + c as i32 * col_stride + row as i32 * 4, mem: Mem::B32 });
                    r[c * rows + row] = d;
                }
            }
            Ok(Val::Mat { cols: cols as u8, rows: rows as u8, r })
        }
        _ => Err(Error::Shape("unsupported load type")),
    }
}

fn store_to_addr(l: &mut Lower, val: Val, addr: VReg, off: i32, ty: u32) -> Result<(), Error> {
    if let Some((mem, _is_float, width)) = l.scalar_mem(ty) {
        if width == 64 {
            let data = l.reg64(val)?;
            l.emit(OpR::Stg { addr, data, off, mem: Mem::B64 });
            return Ok(());
        }
        let data = l.reg(val)?;
        l.emit(OpR::Stg { addr, data, off, mem });
        return Ok(());
    }
    match val {
        Val::Vec { n, r } => {
            let elem_sz = match l.tys.get(&ty) {
                Some(Ty::Vector { elem, .. }) => l.ty_size(*elem) as i32,
                _ => 4,
            };
            let mem = match elem_sz {
                1 => Mem::U8,
                2 => Mem::U16,
                _ => Mem::B32,
            };
            for k in 0..n as usize {
                l.emit(OpR::Stg { addr, data: r[k], off: off + k as i32 * elem_sz, mem });
            }
            Ok(())
        }
        Val::Vec64 { n, r } => {
            for k in 0..n as usize {
                l.emit(OpR::Stg { addr, data: r[k], off: off + k as i32 * 8, mem: Mem::B64 });
            }
            Ok(())
        }
        _ => {
            let data = l.reg(val)?;
            l.emit(OpR::Stg { addr, data, off, mem: Mem::B32 });
            Ok(())
        }
    }
}

fn load_push(l: &mut Lower, ty: u32, offset: u32) -> Result<Val, Error> {
    let sz = l.ty_size(ty);
    if offset + sz > abi::PUSH_MAX {
        return Err(Error::Shape("push constants above 128 bytes"));
    }
    l.push_bytes = l.push_bytes.max(offset + sz);
    if l.is_64(ty) {
        let d = (l.val(2), 0);
        l.emit(OpR::Mov { d, s: SrcR::Cbuf { idx: 0, off: abi::PUSH + offset as u16 } });
        l.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Cbuf { idx: 0, off: abi::PUSH + offset as u16 + 4 } });
        return Ok(Val::R64(d));
    }
    match l.tys.get(&ty).cloned() {
        Some(Ty::Vector { n, .. }) if n <= 4 => {
            let mut r = [VRZ; 4];
            for k in 0..n as usize {
                let d = (l.val(1), 0);
                l.emit(OpR::Mov { d, s: SrcR::Cbuf { idx: 0, off: abi::PUSH + (offset + k as u32 * 4) as u16 } });
                r[k] = d;
            }
            Ok(Val::Vec { n: n as u8, r })
        }
        Some(Ty::Matrix { col_ty, cols }) if cols <= 4 => {
            let rows = match l.tys.get(&col_ty) {
                Some(Ty::Vector { n, .. }) => *n as usize,
                _ => return Err(Error::Shape("push matrix col")),
            };
            let mut r = [VRZ; 16];
            for c in 0..cols as usize {
                for row in 0..rows {
                    let d = (l.val(1), 0);
                    let o = abi::PUSH + (offset + ((c * rows + row) * 4) as u32) as u16;
                    l.emit(OpR::Mov { d, s: SrcR::Cbuf { idx: 0, off: o } });
                    r[c * rows + row] = d;
                }
            }
            Ok(Val::Mat { cols: cols as u8, rows: rows as u8, r })
        }
        _ => Ok(Val::Cb(abi::PUSH + offset as u16)),
    }
}

fn emit_phi_copies(
    l: &mut Lower,
    copies: &[(u32, u32, u32)],
    phi_slots: &BTreeMap<u32, Val>,
) -> Result<(), Error> {
    if copies.is_empty() {
        return Ok(());
    }
    // Evaluate all incoming values before writing any phi destination (parallel copy).
    let mut evaluated: Vec<(Val, Val, u32)> = Vec::with_capacity(copies.len());
    for &(phi_id, val_id, ty_id) in copies {
        let src_v = l.get_or_materialize(val_id)?;
        let dst_v = *phi_slots.get(&phi_id).ok_or(Error::BadId(phi_id))?;
        let tmp = if copies.len() > 1 {
            match dst_v {
                Val::R(_) => Val::R(l.reg(src_v)?),
                Val::R64(_) => Val::R64(l.reg64(src_v)?),
                Val::Vec { n, .. } => {
                    if let Val::Vec { r, .. } = src_v {
                        let mut tr = [VRZ; 4];
                        for k in 0..n as usize {
                            let d = (l.val(1), 0);
                            l.emit(OpR::Mov { d, s: SrcR::Reg(r[k]) });
                            tr[k] = d;
                        }
                        Val::Vec { n, r: tr }
                    } else {
                        src_v
                    }
                }
                _ => src_v,
            }
        } else {
            src_v
        };
        evaluated.push((dst_v, tmp, ty_id));
    }
    for (dst_v, tmp, _) in evaluated {
        match (dst_v, tmp) {
            (Val::R(d), src) => {
                let s = l.src(src)?;
                l.emit(OpR::Mov { d, s });
            }
            (Val::R64(d), src) => {
                let s = l.reg64(src)?;
                l.emit(OpR::Mov { d, s: SrcR::Reg(s) });
                l.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Reg((s.0, 1)) });
            }
            (Val::Vec { n, r: dr }, Val::Vec { r: sr, .. }) => {
                for k in 0..n as usize {
                    l.emit(OpR::Mov { d: dr[k], s: SrcR::Reg(sr[k]) });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn load_ptr(l: &mut Lower, ty: u32, ptr_val: Val) -> Result<Val, Error> {
    match ptr_val {
        Val::BufPtr { set, binding, index, stride, offset, .. } => {
            let (addr, off) = l.address(set, binding, index, stride, offset)?;
            load_from_addr(l, ty, addr, off)
        }
        Val::AddrPtr { addr, offset, .. } => load_from_addr(l, ty, addr, offset as i32),
        Val::PushPtr { offset, .. } => load_push(l, ty, offset),
        Val::BuiltinPtr { kind: builtin::SUBGROUP_LOCAL_INVOCATION_ID } => {
            l.builtin_comp(builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)
        }
        Val::BuiltinPtr { kind: builtin::SUBGROUP_SIZE } => Ok(Val::K(32)),
        Val::BuiltinPtr { kind: builtin::VERTEX_INDEX } => l.builtin_comp(builtin::VERTEX_INDEX, 0),
        Val::BuiltinPtr { kind: builtin::INSTANCE_INDEX } => l.builtin_comp(builtin::INSTANCE_INDEX, 0),
        Val::BuiltinPtr { kind: builtin::FRONT_FACING } => l.builtin_comp(builtin::FRONT_FACING, 0),
        Val::BuiltinPtr { kind } => Ok(Val::BuiltinVec { kind }),
        Val::SharedArr { var, .. } => {
            let base = *l.shared.get(&var).ok_or(Error::BadId(var))?;
            let (addr, off) = l.shared_address(base, Opnd::K(0), 0, 0);
            let d = (l.val(1), 0);
            l.emit(OpR::Lds { d, addr, off });
            Ok(Val::R(d))
        }
        Val::SharedPtr { base, index, stride, offset, .. } => {
            let (addr, off) = l.shared_address(base, index, stride, offset);
            let d = (l.val(1), 0);
            l.emit(OpR::Lds { d, addr, off });
            Ok(Val::R(d))
        }
        Val::BuiltinCompPtr { kind, comp } => l.builtin_comp(kind, comp),
        Val::VarPtr { var, comp, dyn_idx, pointee } => l.load_var(var, comp, dyn_idx, pointee),
        Val::StageInPtr { attr, comp, flat, .. } => {
            let is_vec = match l.tys.get(&ty) {
                Some(Ty::Vector { n, .. }) if comp == ALL => Some(*n),
                _ => None,
            };
            if let Some(n) = is_vec {
                let mut r = [VRZ; 4];
                for k in 0..n as usize {
                    let d = (l.val(1), 0);
                    if l.stage == ShaderStage::Vertex {
                        l.emit(OpR::Ald { d, attr: (attr + 4 * k as u32) as u16 });
                    } else {
                        l.emit(OpR::Ipa { d, attr: (attr + 4 * k as u32) as u16, w: VRZ, flat });
                    }
                    r[k] = d;
                }
                Ok(Val::Vec { n: n as u8, r })
            } else {
                let c = if comp == ALL { 0 } else { comp };
                let d = (l.val(1), 0);
                if l.stage == ShaderStage::Vertex {
                    l.emit(OpR::Ald { d, attr: (attr + 4 * c) as u16 });
                } else {
                    l.emit(OpR::Ipa { d, attr: (attr + 4 * c) as u16, w: VRZ, flat });
                }
                Ok(Val::R(d))
            }
        }
        Val::ImageVal { slot, image_ty } => Ok(Val::ImageVal { slot, image_ty }),
        Val::SamplerVal => Ok(Val::SamplerVal),
        _ => Err(Error::Shape("load")),
    }
}

fn store_ptr(l: &mut Lower, ptr_val: Val, v: Val) -> Result<(), Error> {
    match ptr_val {
        Val::BufPtr { set, binding, index, stride, offset, pointee } => {
            let (addr, off) = l.address(set, binding, index, stride, offset)?;
            store_to_addr(l, v, addr, off, pointee)
        }
        Val::AddrPtr { addr, offset, pointee } => store_to_addr(l, v, addr, offset as i32, pointee),
        Val::VarPtr { var, comp, dyn_idx, .. } => l.store_var(var, comp, dyn_idx, v),
        Val::SharedArr { var, .. } => {
            let base = *l.shared.get(&var).ok_or(Error::BadId(var))?;
            let data = l.reg(v)?;
            let (addr, off) = l.shared_address(base, Opnd::K(0), 0, 0);
            l.emit(OpR::Sts { addr, data, off });
            Ok(())
        }
        Val::SharedPtr { base, index, stride, offset, .. } => {
            let data = l.reg(v)?;
            let (addr, off) = l.shared_address(base, index, stride, offset);
            l.emit(OpR::Sts { addr, data, off });
            Ok(())
        }
        Val::StageOutPtr { attr, var, comp, .. } => {
            if l.stage == ShaderStage::Fragment {
                l.store_var(var, comp, None, v)
            } else {
                match (comp, v) {
                    (ALL, Val::Vec { n, r }) => {
                        for k in 0..n as usize {
                            l.emit(OpR::Ast { attr: (attr + 4 * k as u32) as u16, s: r[k] });
                        }
                    }
                    (c, other) => {
                        let c = if c == ALL { 0 } else { c };
                        let s = l.reg(other)?;
                        l.emit(OpR::Ast { attr: (attr + 4 * c) as u16, s });
                    }
                }
                Ok(())
            }
        }
        _ => Err(Error::Shape("store target")),
    }
}

fn emit_bit_count32(l: &mut Lower, x: VReg) -> VReg {
    // SWAR Hamming weight:
    // t1 = x - ((x >> 1) & 0x55555555)
    // t2 = (t1 & 0x33333333) + ((t1 >> 2) & 0x33333333)
    // t3 = (t2 + (t2 >> 4)) & 0x0f0f0f0f
    // out = (t3 * 0x01010101) >> 24
    let v = |l: &mut Lower| (l.val(1), 0);
    let (s1, m1, t1, s2, a2, b2, t2, s4, p4, t3, mul) = (v(l), v(l), v(l), v(l), v(l), v(l), v(l), v(l), v(l), v(l), v(l));
    let out = v(l);
    l.emit(OpR::Shf { d: s1, a: x, s: SrcR::Imm(1), right: true, signed: false });
    l.emit(OpR::Lop3 { d: m1, a: s1, b: SrcR::Imm(0x5555_5555), c: VRZ, lut: 0xc0 });
    l.emit(OpR::Iadd3 { d: t1, a: x, b: SrcR::Reg(m1), c: VRZ, neg_b: true });
    l.emit(OpR::Lop3 { d: a2, a: t1, b: SrcR::Imm(0x3333_3333), c: VRZ, lut: 0xc0 });
    l.emit(OpR::Shf { d: s2, a: t1, s: SrcR::Imm(2), right: true, signed: false });
    l.emit(OpR::Lop3 { d: b2, a: s2, b: SrcR::Imm(0x3333_3333), c: VRZ, lut: 0xc0 });
    l.emit(OpR::Iadd3 { d: t2, a: a2, b: SrcR::Reg(b2), c: VRZ, neg_b: false });
    l.emit(OpR::Shf { d: s4, a: t2, s: SrcR::Imm(4), right: true, signed: false });
    l.emit(OpR::Iadd3 { d: p4, a: t2, b: SrcR::Reg(s4), c: VRZ, neg_b: false });
    l.emit(OpR::Lop3 { d: t3, a: p4, b: SrcR::Imm(0x0f0f_0f0f), c: VRZ, lut: 0xc0 });
    l.emit(OpR::Imad { d: mul, a: t3, b: SrcR::Imm(0x0101_0101), c: VRZ, signed: false });
    l.emit(OpR::Shf { d: out, a: mul, s: SrcR::Imm(24), right: true, signed: false });
    out
}

fn emit_bit_reverse32(l: &mut Lower, x: VReg) -> VReg {
    let mut cur = x;
    for (sh, mask) in [(1u32, 0x5555_5555u32), (2, 0x3333_3333), (4, 0x0f0f_0f0f), (8, 0x00ff_00ff)] {
        let (shr, lo, lo_m, shl, nxt) = ((l.val(1), 0), (l.val(1), 0), (l.val(1), 0), (l.val(1), 0), (l.val(1), 0));
        l.emit(OpR::Shf { d: shr, a: cur, s: SrcR::Imm(sh), right: true, signed: false });
        l.emit(OpR::Lop3 { d: lo, a: shr, b: SrcR::Imm(mask), c: VRZ, lut: 0xc0 });
        l.emit(OpR::Lop3 { d: lo_m, a: cur, b: SrcR::Imm(mask), c: VRZ, lut: 0xc0 });
        l.emit(OpR::Shf { d: shl, a: lo_m, s: SrcR::Imm(sh), right: false, signed: false });
        l.emit(OpR::Lop3 { d: nxt, a: lo, b: SrcR::Reg(shl), c: VRZ, lut: 0xfc });
        cur = nxt;
    }
    let (hi16, lo16, out) = ((l.val(1), 0), (l.val(1), 0), (l.val(1), 0));
    l.emit(OpR::Shf { d: hi16, a: cur, s: SrcR::Imm(16), right: true, signed: false });
    l.emit(OpR::Shf { d: lo16, a: cur, s: SrcR::Imm(16), right: false, signed: false });
    l.emit(OpR::Lop3 { d: out, a: hi16, b: SrcR::Reg(lo16), c: VRZ, lut: 0xfc });
    out
}

fn emit_floor_f32(l: &mut Lower, x: VReg) -> VReg {
    // trunc(x) preserving sign for |x| < 2^31, then subtract 1.0 if (x < 0 && trunc != x).
    let abs_x = (l.val(1), 0);
    let sign = (l.val(1), 0);
    let ti = (l.val(1), 0);
    let tf = (l.val(1), 0);
    let trunc = (l.val(1), 0);
    let sub1 = (l.val(1), 0);
    let out = (l.val(1), 0);
    l.emit(OpR::Lop3 { d: abs_x, a: x, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
    l.emit(OpR::Lop3 { d: sign, a: x, b: SrcR::Imm(0x8000_0000), c: VRZ, lut: 0xc0 });
    l.emit(OpR::F2iU32 { d: ti, s: abs_x });
    l.emit(OpR::I2fp { d: tf, s: ti, signed: false });
    l.emit(OpR::Lop3 { d: trunc, a: tf, b: SrcR::Reg(sign), c: VRZ, lut: 0xfc });
    l.emit(OpR::Fadd { d: sub1, a: trunc, b: SrcR::Imm((-1.0f32).to_bits()), neg_b: false });
    l.emit(OpR::Fsetp { p: P_DIV, a: x, b: SrcR::Reg(trunc), cmp: Cmp::Lt });
    l.emit(OpR::Sel { d: out, a: sub1, b: SrcR::Reg(trunc), p: P_DIV, p_not: false });
    out
}

/// Lowers one function body. `callee` bodies are inlined at their call.
#[inline(never)]
fn run_body(l: &mut Lower, funcs: &Funcs, body: &[(u16, Vec<u32>)], callee: bool) -> Result<Option<Val>, Error> {
    let order: Vec<u32> = body.iter().filter(|(o, _)| *o == op::LABEL).filter_map(|(_, a)| a.first().copied()).collect();
    let mut headers: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // loop_hdr -> (merge, continue)
    let mut loop_targets: BTreeSet<u32> = BTreeSet::new();
    let mut cur_label = 0u32;
    let mut phi_in: BTreeMap<(u32, u32), Vec<(u32, u32, u32)>> = BTreeMap::new(); // (from_lbl, to_lbl) -> [(phi_id, val_id, ty_id)]
    let mut phi_slots: BTreeMap<u32, Val> = BTreeMap::new();

    for (o, a) in body {
        match *o {
            op::LABEL => cur_label = a.first().copied().unwrap_or(0),
            op::LOOP_MERGE => {
                let merge = a.first().copied().ok_or(Error::Truncated)?;
                let cont = a.get(1).copied().unwrap_or(merge);
                headers.insert(cur_label, (merge, cont));
                loop_targets.insert(merge);
                loop_targets.insert(cont);
            }
            op::PHI if a.len() >= 2 => {
                let (ty, id) = (a[0], a[1]);
                l.val_types.insert(id, ty);
                let slot = if l.is_64(ty) {
                    Val::R64((l.val(2), 0))
                } else if let Some(Ty::Vector { n, .. }) = l.tys.get(&ty).cloned() {
                    let mut r = [VRZ; 4];
                    for k in 0..(n as usize).min(4) {
                        r[k] = (l.val(1), 0);
                    }
                    Val::Vec { n: n as u8, r }
                } else {
                    Val::R((l.val(1), 0))
                };
                phi_slots.insert(id, slot);
                l.vals.insert(id, slot);
                let mut k = 2;
                while k + 1 < a.len() {
                    let (val_id, pred_lbl) = (a[k], a[k + 1]);
                    phi_in.entry((pred_lbl, cur_label)).or_default().push((id, val_id, ty));
                    k += 2;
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

    let mut state = BodyState {
        open: Vec::new(),
        pred_merges: Vec::new(),
        pending_branched_merge: None,
        block: 0,
        cur_blk_lbl: order.first().copied().unwrap_or(0),
        first_label: true,
    };
    let ctx = BodyCtx {
        order: &order,
        headers: &headers,
        loop_targets: &loop_targets,
        phi_in: &phi_in,
        phi_slots: &phi_slots,
        label_no: &label_no,
        callee,
    };

    for &(at, unrolled) in &seq {
        if let BodyStep::Return(val) = lower_body_op(l, funcs, body, &ctx, &mut state, at, unrolled)? {
            return Ok(val);
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
enum OpenBarrier {
    Loop { merge: u32, b: u8, start: usize },
    Sel { merge: u32, b: u8 },
}

enum BodyStep {
    Next,
    Return(Option<Val>),
}

struct BodyCtx<'a> {
    order: &'a [u32],
    headers: &'a BTreeMap<u32, (u32, u32)>,
    loop_targets: &'a BTreeSet<u32>,
    phi_in: &'a BTreeMap<(u32, u32), Vec<(u32, u32, u32)>>,
    phi_slots: &'a BTreeMap<u32, Val>,
    label_no: &'a [usize],
    callee: bool,
}

struct BodyState {
    open: Vec<OpenBarrier>,
    pred_merges: Vec<u32>,
    pending_branched_merge: Option<u32>,
    block: usize,
    cur_blk_lbl: u32,
    first_label: bool,
}

#[inline(never)]
fn lower_body_op(
    l: &mut Lower,
    funcs: &Funcs,
    body: &[(u16, Vec<u32>)],
    ctx: &BodyCtx<'_>,
    state: &mut BodyState,
    at: usize,
    unrolled: bool,
) -> Result<BodyStep, Error> {
    if let Some(step) = lower_cfg_sync_op(l, body, ctx, state, at, unrolled)? {
        return Ok(step);
    }
    let (opc, a) = &body[at];
    let opc = *opc;
    if lower_subgroup_op(l, opc, a)? {
        return Ok(BodyStep::Next);
    }
    if lower_mem_img_op(l, opc, a)? {
        return Ok(BodyStep::Next);
    }
    if lower_vec_math_op(l, opc, a)? {
        return Ok(BodyStep::Next);
    }
    lower_scalar_misc_op(l, funcs, opc, a)?;
    Ok(BodyStep::Next)
}

#[inline(never)]
fn lower_cfg_sync_op(
    l: &mut Lower,
    body: &[(u16, Vec<u32>)],
    ctx: &BodyCtx<'_>,
    state: &mut BodyState,
    at: usize,
    unrolled: bool,
) -> Result<Option<BodyStep>, Error> {
    let BodyCtx { order, headers, loop_targets, phi_in, phi_slots, label_no, callee } = *ctx;
    let BodyState {
        open,
        pred_merges,
        pending_branched_merge,
        block,
        cur_blk_lbl,
        first_label,
    } = state;
    {
        let (opc, a) = &body[at];
        let opc = *opc;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        let next = order.get(*block).copied();
        if unrolled {
            match opc {
                op::LABEL => {
                    if l.pred.is_some() {
                        return Err(Error::Shape("loop inside an if"));
                    }
                    *block = label_no[at];
                    *cur_blk_lbl = arg(0)?;
                    return Ok(Some(BodyStep::Next));
                }
                op::LOOP_MERGE | op::BRANCH_CONDITIONAL | op::BRANCH => return Ok(Some(BodyStep::Next)),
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
                    if !callee {
                        l.pred = None;
                        l.join();
                    }
                    return Ok(Some(BodyStep::Next));
                }
                l.join();
                if callee {
                    return Err(Error::Shape("called function with branches"));
                }
                if let Some(&(merge, _)) = headers.get(&id) {
                    if l.pred.is_some() {
                        return Err(Error::Shape("loop inside an if"));
                    }
                    let b = open.len() as u8;
                    if b >= 16 {
                        return Err(Error::Shape("control flow nested more than 16 deep"));
                    }
                    open.push(OpenBarrier::Loop { merge, b, start: l.code.len() });
                    l.code.push(VInstr { pred: None, op: OpR::Bssy { b, rel: 0 }, target: Some(merge) });
                    l.loop_depth += 1;
                }
                l.label_at.insert(id, l.code.len());
                // Close any matching selection or loop barrier at its merge label.
                loop {
                    match open.last().copied() {
                        Some(OpenBarrier::Sel { merge, b }) if merge == id => {
                            open.pop();
                            l.code.push(VInstr { pred: None, op: OpR::Bsync { b }, target: None });
                        }
                        Some(OpenBarrier::Loop { merge, b, start }) if merge == id => {
                            open.pop();
                            l.code.push(VInstr { pred: None, op: OpR::Bsync { b }, target: None });
                            l.loops.push((start, l.code.len() - 1));
                            l.loop_depth -= 1;
                        }
                        _ => break,
                    }
                }
                if pred_merges.last() == Some(&id) {
                    pred_merges.pop();
                }
                l.pred = l.label_pred.get(&id).copied().flatten();
            }
            op::PHI => {
                // Already pre-allocated and assigned via edge copies!
                if a.len() >= 2 {
                    l.val_types.insert(a[1], a[0]);
                }
            }
            op::LOOP_MERGE => {}
            op::SELECTION_MERGE => {
                let merge = arg(0)?;
                let in_loop = open.iter().any(|o| matches!(o, OpenBarrier::Loop { .. }));
                if l.pred.is_none() && can_predicate_selection(body, at, merge, &loop_targets, in_loop) {
                    l.pending_merge = Some(merge);
                } else {
                    *pending_branched_merge = Some(merge);
                }
            }
            op::BRANCH_CONDITIONAL => {
                let cond_v = l.get(arg(0)?)?;
                let p = l.to_pred(cond_v)?;
                let (t, f) = (arg(1)?, arg(2)?);
                if (l.label_at.contains_key(&t) && !headers.contains_key(&t))
                    || (l.label_at.contains_key(&f) && !headers.contains_key(&f))
                {
                    return Err(Error::Shape("back edge without OpLoopMerge"));
                }
                if let Some(merge) = l.pending_merge.take() {
                    pred_merges.push(merge);
                    if t != merge {
                        l.label_pred.insert(t, Some((p, false)));
                    }
                    if f != merge {
                        l.label_pred.insert(f, Some((p, true)));
                    }
                    l.label_pred.insert(merge, None);
                } else {
                    if let Some(merge) = pending_branched_merge.take() {
                        let b = open.len() as u8;
                        if b >= 16 {
                            return Err(Error::Shape("control flow nested more than 16 deep"));
                        }
                        open.push(OpenBarrier::Sel { merge, b });
                        l.code.push(VInstr { pred: None, op: OpR::Bssy { b, rel: 0 }, target: Some(merge) });
                    }
                    let t_phis = phi_in.get(&(*cur_blk_lbl, t)).cloned().unwrap_or_default();
                    let f_phis = phi_in.get(&(*cur_blk_lbl, f)).cloned().unwrap_or_default();
                    let mut trampolines: Vec<(u32, u32, Vec<(u32, u32, u32)>)> = Vec::new();
                    let t_dest = if !t_phis.is_empty() {
                        let tr = l.synth_label();
                        trampolines.push((tr, t, t_phis));
                        tr
                    } else {
                        t
                    };
                    let f_dest = if !f_phis.is_empty() {
                        let tr = l.synth_label();
                        trampolines.push((tr, f, f_phis));
                        tr
                    } else {
                        f
                    };
                    if Some(t_dest) == next && trampolines.is_empty() {
                        l.code.push(VInstr { pred: Some((p, true)), op: OpR::Bra { rel: 0 }, target: Some(f_dest) });
                    } else {
                        l.code.push(VInstr { pred: Some((p, false)), op: OpR::Bra { rel: 0 }, target: Some(t_dest) });
                        if Some(f_dest) != next || !trampolines.is_empty() {
                            l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(f_dest) });
                        }
                    }
                    let n_tr = trampolines.len();
                    for (idx, (tr, real_dest, copies)) in trampolines.into_iter().enumerate() {
                        l.label_at.insert(tr, l.code.len());
                        emit_phi_copies(l, &copies, &phi_slots)?;
                        if Some(real_dest) != next || idx + 1 < n_tr {
                            l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(real_dest) });
                        }
                    }
                }
            }
            op::SWITCH => {
                let sel_val = l.get(arg(0)?)?;
                let sel_reg = l.reg(sel_val)?;
                let default_lbl = arg(1)?;
                if let Some(merge) = pending_branched_merge.take() {
                    let b = open.len() as u8;
                    if b >= 16 {
                        return Err(Error::Shape("control flow nested more than 16 deep"));
                    }
                    open.push(OpenBarrier::Sel { merge, b });
                    l.code.push(VInstr { pred: None, op: OpR::Bssy { b, rel: 0 }, target: Some(merge) });
                }
                let mut trampolines: Vec<(u32, u32, Vec<(u32, u32, u32)>)> = Vec::new();
                let mut k = 2;
                while k + 1 < a.len() {
                    let (lit, target) = (a[k], a[k + 1]);
                    let copies = phi_in.get(&(*cur_blk_lbl, target)).cloned().unwrap_or_default();
                    let dest = if !copies.is_empty() {
                        let tr = l.synth_label();
                        trampolines.push((tr, target, copies));
                        tr
                    } else {
                        target
                    };
                    l.emit(OpR::Isetp { p: P_DIV, a: sel_reg, b: SrcR::Imm(lit), cmp: Cmp::Eq, signed: false, acc: VPT });
                    l.code.push(VInstr { pred: Some((P_DIV, false)), op: OpR::Bra { rel: 0 }, target: Some(dest) });
                    k += 2;
                }
                let def_copies = phi_in.get(&(*cur_blk_lbl, default_lbl)).cloned().unwrap_or_default();
                let def_dest = if !def_copies.is_empty() {
                    let tr = l.synth_label();
                    trampolines.push((tr, default_lbl, def_copies));
                    tr
                } else {
                    default_lbl
                };
                if Some(def_dest) != next || !trampolines.is_empty() {
                    l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(def_dest) });
                }
                let n_tr = trampolines.len();
                for (idx, (tr, real_dest, copies)) in trampolines.into_iter().enumerate() {
                    l.label_at.insert(tr, l.code.len());
                    emit_phi_copies(l, &copies, &phi_slots)?;
                    if Some(real_dest) != next || idx + 1 < n_tr {
                        l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(real_dest) });
                    }
                }
            }
            op::BRANCH => {
                let target = arg(0)?;
                if l.label_at.contains_key(&target) && !headers.contains_key(&target) {
                    return Err(Error::Shape("back edge without OpLoopMerge"));
                }
                if let Some(copies) = phi_in.get(&(*cur_blk_lbl, target)) {
                    emit_phi_copies(l, copies, &phi_slots)?;
                }
                if l.pred.is_some() {
                    if l.label_pred.get(&target) != Some(&None) {
                        return Err(Error::Shape("branch out of predicated if"));
                    }
                } else if Some(target) != next {
                    l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(target) });
                }
            }
            op::RETURN if callee => return Ok(Some(BodyStep::Return(None))),
            op::RETURN_VALUE => {
                if !callee {
                    return Err(Error::Shape("OpReturnValue in the entry point"));
                }
                return Ok(Some(BodyStep::Return(Some(l.get_or_materialize(arg(0)?)?))));
            }
            op::RETURN => {
                match l.pred {
                    Some((p, n)) => l.code.push(VInstr { pred: Some((p, n)), op: OpR::Exit, target: None }),
                    None if next.is_some() => l.code.push(VInstr { pred: None, op: OpR::Exit, target: None }),
                    None => {}
                }
            }
            op::UNREACHABLE => {}
            op::KILL | op::DEMOTE_TO_HELPER_INVOCATION | op::TERMINATE_INVOCATION => {
                l.uses_kill = true;
                l.emit(OpR::Kil);
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(BodyStep::Next))
}

#[inline(never)]
fn lower_subgroup_op(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::CONTROL_BARRIER => {
                l.emit_unpredicated(OpR::BarSync);
                l.barriers = 1;
            }
            op::MEMORY_BARRIER => {}
            op::GROUP_NON_UNIFORM_ELECT => {
                let p = l.new_pred()?;
                let lane = (l.val(1), 0);
                l.emit(OpR::S2r { d: lane, sr: sm86::SR_LANEID });
                l.emit(OpR::Isetp { p, a: lane, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
                l.vals.insert(arg(1)?, Val::P(p));
            }
            op::GROUP_NON_UNIFORM_ALL | op::GROUP_NON_UNIFORM_ANY => {
                let pv = l.get(arg(3)?)?;
                let p_src = l.to_pred(pv)?;
                let p_dst = l.new_pred()?;
                let mode = if opc == op::GROUP_NON_UNIFORM_ALL { VoteMode::All } else { VoteMode::Any };
                l.emit(OpR::Vote { d: VRZ, p_dst, p_src, p_not: false, mode });
                l.vals.insert(arg(1)?, Val::P(p_dst));
            }
            op::GROUP_NON_UNIFORM_ALL_EQUAL => {
                let xv = l.get(arg(3)?)?;
                let x = l.reg(xv)?;
                let p_dst = l.new_pred()?;
                let d = (l.val(1), 0);
                l.emit(OpR::Match { d, p_dst, s: x, all: true });
                l.vals.insert(arg(1)?, Val::P(p_dst));
            }
            op::GROUP_NON_UNIFORM_BALLOT => {
                let pv = l.get(arg(3)?)?;
                let p_src = l.to_pred(pv)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Vote { d, p_dst: VPT, p_src, p_not: false, mode: VoteMode::Any });
                l.vals.insert(arg(1)?, Val::Vec { n: 4, r: [d, VRZ, VRZ, VRZ] });
            }
            op::GROUP_NON_UNIFORM_INVERSE_BALLOT => {
                let bv = l.get_or_materialize(arg(3)?)?;
                let mask = match bv {
                    Val::Vec { r, .. } => r[0],
                    other => l.reg(other)?,
                };
                let lane = (l.val(1), 0);
                l.emit(OpR::S2r { d: lane, sr: sm86::SR_LANEID });
                let shifted = (l.val(1), 0);
                l.emit(OpR::Shf { d: shifted, a: mask, s: SrcR::Reg(lane), right: true, signed: false });
                let bit = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: bit, a: shifted, b: SrcR::Imm(1), c: VRZ, lut: 0xc0 });
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: bit, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.vals.insert(arg(1)?, Val::P(p));
            }
            op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
                let bv = l.get_or_materialize(arg(3)?)?;
                let iv = l.get(arg(4)?)?;
                let mask = match bv {
                    Val::Vec { r, .. } => r[0],
                    other => l.reg(other)?,
                };
                let idx = l.src(iv)?;
                let shifted = (l.val(1), 0);
                l.emit(OpR::Shf { d: shifted, a: mask, s: idx, right: true, signed: false });
                let bit = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: bit, a: shifted, b: SrcR::Imm(1), c: VRZ, lut: 0xc0 });
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: bit, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.vals.insert(arg(1)?, Val::P(p));
            }
            op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                let bv = l.get_or_materialize(arg(4)?)?;
                let mask = match bv {
                    Val::Vec { r, .. } => r[0],
                    other => l.reg(other)?,
                };
                // Parallel popcount in 32 bits (SWAR).
                let t1 = (l.val(1), 0);
                l.emit(OpR::Shf { d: t1, a: mask, s: SrcR::Imm(1), right: true, signed: false });
                let m1 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: m1, a: t1, b: SrcR::Imm(0x5555_5555), c: VRZ, lut: 0xc0 });
                let c1 = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: c1, a: mask, b: SrcR::Reg(m1), c: VRZ, neg_b: true });
                let t2a = (l.val(1), 0);
                let t2b = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: t2a, a: c1, b: SrcR::Imm(0x3333_3333), c: VRZ, lut: 0xc0 });
                l.emit(OpR::Shf { d: t2b, a: c1, s: SrcR::Imm(2), right: true, signed: false });
                let t2c = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: t2c, a: t2b, b: SrcR::Imm(0x3333_3333), c: VRZ, lut: 0xc0 });
                let c2 = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: c2, a: t2a, b: SrcR::Reg(t2c), c: VRZ, neg_b: false });
                let t3 = (l.val(1), 0);
                l.emit(OpR::Shf { d: t3, a: c2, s: SrcR::Imm(4), right: true, signed: false });
                let c3 = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: c3, a: c2, b: SrcR::Reg(t3), c: VRZ, neg_b: false });
                let m3 = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: m3, a: c3, b: SrcR::Imm(0x0f0f_0f0f), c: VRZ, lut: 0xc0 });
                let prod = (l.val(1), 0);
                l.emit(OpR::Imad { d: prod, a: m3, b: SrcR::Imm(0x0101_0101), c: VRZ, signed: false });
                let res = (l.val(1), 0);
                l.emit(OpR::Shf { d: res, a: prod, s: SrcR::Imm(24), right: true, signed: false });
                l.vals.insert(arg(1)?, Val::R(res));
            }
            op::GROUP_NON_UNIFORM_BROADCAST | op::GROUP_NON_UNIFORM_BROADCAST_FIRST => {
                let xv = l.get(arg(3)?)?;
                let x = l.reg(xv)?;
                let lane = if opc == op::GROUP_NON_UNIFORM_BROADCAST_FIRST {
                    SrcR::Imm(0)
                } else {
                    let lv = l.get(arg(4)?)?;
                    l.src(lv)?
                };
                let d = (l.val(1), 0);
                l.emit(OpR::Shfl { d, a: x, lane, clamp: 0x1f, mode: ShflMode::Idx });
                l.vals.insert(arg(1)?, Val::R(d));
            }
            op::GROUP_NON_UNIFORM_SHUFFLE
            | op::GROUP_NON_UNIFORM_SHUFFLE_XOR
            | op::GROUP_NON_UNIFORM_SHUFFLE_UP
            | op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                let xv = l.get(arg(3)?)?;
                let x = l.reg(xv)?;
                let lv = l.get(arg(4)?)?;
                let lane = l.src(lv)?;
                let (mode, clamp) = match opc {
                    op::GROUP_NON_UNIFORM_SHUFFLE => (ShflMode::Idx, 0x1f),
                    op::GROUP_NON_UNIFORM_SHUFFLE_XOR => (ShflMode::Bfly, 0x1f),
                    op::GROUP_NON_UNIFORM_SHUFFLE_UP => (ShflMode::Up, 0x00),
                    _ => (ShflMode::Down, 0x1f),
                };
                let d = (l.val(1), 0);
                if matches!((mode, lane), (ShflMode::Bfly, SrcR::Imm(k)) if k < 32) {
                    if let SrcR::Imm(k) = lane {
                        l.emit(OpR::ShflBfly { d, a: x, lane: k as u8 });
                    }
                } else {
                    l.emit(OpR::Shfl { d, a: x, lane, clamp, mode });
                }
                l.vals.insert(arg(1)?, Val::R(d));
            }
            op::GROUP_NON_UNIFORM_F_ADD => {
                let (scope, group) = (l.consts.get(&arg(2)?).copied(), arg(3)?);
                if scope != Some(3) || group != 0 {
                    return Err(Error::Shape("subgroup add (subgroup scope, reduce)"));
                }
                if l.local.iter().product::<u32>() % 32 != 0 {
                    return Err(Error::Shape("subgroup add needs a workgroup of whole 32-lane warps"));
                }
                if l.pred.is_some() {
                    return Err(Error::Shape("subgroup add where some lanes are inactive"));
                }
                let x = l.get(arg(4)?)?;
                let mut v = l.reg(x)?;
                for lane in [16u8, 8, 4, 2, 1] {
                    let t = (l.val(1), 0);
                    l.emit(OpR::ShflBfly { d: t, a: v, lane });
                    let n = (l.val(1), 0);
                    l.emit(OpR::Fadd { d: n, a: v, b: SrcR::Reg(t), neg_b: false });
                    v = n;
                }
                l.vals.insert(arg(1)?, Val::R(v));
            }
            op::GROUP_NON_UNIFORM_I_ADD
            | op::GROUP_NON_UNIFORM_S_MIN
            | op::GROUP_NON_UNIFORM_U_MIN
            | op::GROUP_NON_UNIFORM_S_MAX
            | op::GROUP_NON_UNIFORM_U_MAX
            | op::GROUP_NON_UNIFORM_BITWISE_AND
            | op::GROUP_NON_UNIFORM_BITWISE_OR
            | op::GROUP_NON_UNIFORM_BITWISE_XOR => {
                let (ty, id) = (arg(0)?, arg(1)?);
                let xv = l.get(arg(4)?)?;
                let x = l.reg(xv)?;
                let (rop, signed) = match opc {
                    op::GROUP_NON_UNIFORM_I_ADD => (ReduxOp::Sum, l.is_signed(ty)),
                    op::GROUP_NON_UNIFORM_S_MIN => (ReduxOp::Min, true),
                    op::GROUP_NON_UNIFORM_U_MIN => (ReduxOp::Min, false),
                    op::GROUP_NON_UNIFORM_S_MAX => (ReduxOp::Max, true),
                    op::GROUP_NON_UNIFORM_U_MAX => (ReduxOp::Max, false),
                    op::GROUP_NON_UNIFORM_BITWISE_AND => (ReduxOp::And, false),
                    op::GROUP_NON_UNIFORM_BITWISE_OR => (ReduxOp::Or, false),
                    _ => (ReduxOp::Xor, false),
                };
                let d = (l.val(1), 0);
                l.emit(OpR::Redux { d, s: x, op: rop, signed });
                l.vals.insert(id, Val::R(d));
            }
            op::GROUP_NON_UNIFORM_F_MIN
            | op::GROUP_NON_UNIFORM_F_MAX
            | op::GROUP_NON_UNIFORM_F_MUL
            | op::GROUP_NON_UNIFORM_I_MUL => {
                let xv = l.get(arg(4)?)?;
                let mut v = l.reg(xv)?;
                for lane in [16u8, 8, 4, 2, 1] {
                    let t = (l.val(1), 0);
                    l.emit(OpR::ShflBfly { d: t, a: v, lane });
                    let n = (l.val(1), 0);
                    match opc {
                        op::GROUP_NON_UNIFORM_F_MIN => l.emit(OpR::Fmnmx { d: n, a: v, b: SrcR::Reg(t), max: false }),
                        op::GROUP_NON_UNIFORM_F_MAX => l.emit(OpR::Fmnmx { d: n, a: v, b: SrcR::Reg(t), max: true }),
                        op::GROUP_NON_UNIFORM_F_MUL => l.emit(OpR::Fmul { d: n, a: v, b: SrcR::Reg(t) }),
                        _ => l.emit(OpR::Imad { d: n, a: v, b: SrcR::Reg(t), c: VRZ, signed: false }),
                    }
                    v = n;
                }
                l.vals.insert(arg(1)?, Val::R(v));
            }
            op::GROUP_NON_UNIFORM_LOGICAL_AND
            | op::GROUP_NON_UNIFORM_LOGICAL_OR
            | op::GROUP_NON_UNIFORM_LOGICAL_XOR => {
                let xv = l.get(arg(4)?)?;
                let x = l.reg(xv)?;
                let rop = match opc {
                    op::GROUP_NON_UNIFORM_LOGICAL_AND => ReduxOp::And,
                    op::GROUP_NON_UNIFORM_LOGICAL_OR => ReduxOp::Or,
                    _ => ReduxOp::Xor,
                };
                let d = (l.val(1), 0);
                l.emit(OpR::Redux { d, s: x, op: rop, signed: false });
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: d, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.vals.insert(arg(1)?, Val::P(p));
            }
            _ => return Ok(false),
        }
    Ok(true)
}

#[inline(never)]
fn lower_mem_img_op(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::ATOMIC_I_ADD
            | op::ATOMIC_I_SUB
            | op::ATOMIC_S_MIN
            | op::ATOMIC_U_MIN
            | op::ATOMIC_S_MAX
            | op::ATOMIC_U_MAX
            | op::ATOMIC_AND
            | op::ATOMIC_OR
            | op::ATOMIC_XOR
            | op::ATOMIC_EXCHANGE
            | op::ATOMIC_I_INCREMENT
            | op::ATOMIC_I_DECREMENT
            | op::ATOMIC_COMPARE_EXCHANGE => {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                let is_cas = opc == op::ATOMIC_COMPARE_EXCHANGE;
                let val_id = if is_cas { arg(6)? } else if matches!(opc, op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT) { 0 } else { arg(5)? };
                let cmp_id = if is_cas { arg(7)? } else { 0 };
                let (aop, aty) = match opc {
                    op::ATOMIC_I_ADD | op::ATOMIC_I_INCREMENT => (AtomicOp::Add, AtomicTy::U32),
                    op::ATOMIC_I_SUB | op::ATOMIC_I_DECREMENT => (AtomicOp::Add, AtomicTy::U32),
                    op::ATOMIC_S_MIN => (AtomicOp::Min, AtomicTy::S32),
                    op::ATOMIC_U_MIN => (AtomicOp::Min, AtomicTy::U32),
                    op::ATOMIC_S_MAX => (AtomicOp::Max, AtomicTy::S32),
                    op::ATOMIC_U_MAX => (AtomicOp::Max, AtomicTy::U32),
                    op::ATOMIC_AND => (AtomicOp::And, AtomicTy::U32),
                    op::ATOMIC_OR => (AtomicOp::Or, AtomicTy::U32),
                    op::ATOMIC_XOR => (AtomicOp::Xor, AtomicTy::U32),
                    op::ATOMIC_EXCHANGE => (AtomicOp::Exch, AtomicTy::U32),
                    op::ATOMIC_COMPARE_EXCHANGE => (AtomicOp::Cas, AtomicTy::U32),
                    _ => unreachable!(),
                };
                let is64 = l.is_64(ty);
                let aty = if is64 {
                    if matches!(aty, AtomicTy::S32) { AtomicTy::S64 } else { AtomicTy::U64 }
                } else {
                    aty
                };
                let data_val = match opc {
                    op::ATOMIC_I_INCREMENT => Val::K(1),
                    op::ATOMIC_I_DECREMENT => Val::K(u32::MAX),
                    _ => l.get(val_id)?,
                };
                let data = if is64 {
                    l.reg64(data_val)?
                } else if opc == op::ATOMIC_I_SUB {
                    let v = l.reg(data_val)?;
                    let nv = (l.val(1), 0);
                    l.emit(OpR::Iadd3 { d: nv, a: VRZ, b: SrcR::Reg(v), c: VRZ, neg_b: true });
                    nv
                } else {
                    l.reg(data_val)?
                };
                let cmp = if is_cas {
                    let cv = l.get(cmp_id)?;
                    if is64 { l.reg64(cv)? } else { l.reg(cv)? }
                } else {
                    VRZ
                };
                let d = (l.val(if is64 { 2 } else { 1 }), 0);
                match l.get(ptr)? {
                    Val::BufPtr { set, binding, index, stride, offset, .. } => {
                        let (addr, off) = l.address(set, binding, index, stride, offset)?;
                        l.emit(OpR::Atomg { d, addr, data, cmp, off, op: aop, ty: aty });
                    }
                    Val::AddrPtr { addr, offset, .. } => {
                        l.emit(OpR::Atomg { d, addr, data, cmp, off: offset as i32, op: aop, ty: aty });
                    }
                    Val::SharedArr { var, .. } => {
                        let base = *l.shared.get(&var).ok_or(Error::BadId(var))?;
                        let (addr, off) = l.shared_address(base, Opnd::K(0), 0, 0);
                        l.emit(OpR::Atoms { d, addr, data, cmp, off, op: aop, ty: aty });
                    }
                    Val::SharedPtr { base, index, stride, offset, .. } => {
                        let (addr, off) = l.shared_address(base, index, stride, offset);
                        l.emit(OpR::Atoms { d, addr, data, cmp, off, op: aop, ty: aty });
                    }
                    _ => return Err(Error::Shape("atomic target")),
                }
                l.vals.insert(id, if is64 { Val::R64(d) } else { Val::R(d) });
            }
            op::ATOMIC_LOAD => {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let pv = l.get(ptr)?;
                let v = load_ptr(l, ty, pv)?;
                l.vals.insert(id, v);
            }
            op::ATOMIC_STORE => {
                let (ptr, obj) = (arg(0)?, arg(3)?);
                let v = l.get_or_materialize(obj)?;
                let pv = l.get(ptr)?;
                store_ptr(l, pv, v)?;
            }
            op::LOAD => {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let pv = l.get(ptr)?;
                let v = load_ptr(l, ty, pv)?;
                l.vals.insert(id, v);
            }
            op::STORE => {
                let (ptr, obj) = (arg(0)?, arg(1)?);
                let v = l.get_or_materialize(obj)?;
                let pv = l.get(ptr)?;
                store_ptr(l, pv, v)?;
            }
            op::COPY_MEMORY => {
                let (dst_ptr, src_ptr) = (arg(0)?, arg(1)?);
                let src_ptr_ty = l.val_types.get(&src_ptr).copied().unwrap_or(0);
                let ty = match l.tys.get(&src_ptr_ty) {
                    Some(Ty::Ptr { pointee, .. }) => *pointee,
                    _ => match l.get(src_ptr)? {
                        Val::BufPtr { pointee, .. }
                        | Val::AddrPtr { pointee, .. }
                        | Val::PushPtr { pointee, .. }
                        | Val::VarPtr { pointee, .. }
                        | Val::SharedArr { pointee, .. }
                        | Val::SharedPtr { pointee, .. } => pointee,
                        _ => return Err(Error::Shape("CopyMemory type")),
                    },
                };
                let sp = l.get(src_ptr)?;
                let dp = l.get(dst_ptr)?;
                let v = load_ptr(l, ty, sp)?;
                store_ptr(l, dp, v)?;
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
                let (ty, id, base) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let bval = l.get(base)?;
                let v = walk_access_chain(l, bval, &a[3..])?;
                l.vals.insert(id, v);
            }
            op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN => {
                let (ty, id, base, elem_idx) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?);
                l.val_types.insert(id, ty);
                let bval = l.get(base)?;
                let mut cur = match bval {
                    Val::AddrPtr { mut addr, mut offset, pointee } => {
                        let stride = l.decos.get(&pointee).and_then(|d| d.stride).unwrap_or_else(|| l.ty_size(pointee));
                        match l.get(elem_idx)? {
                            Val::K(k) => offset += k.wrapping_mul(stride),
                            other => {
                                let r = l.reg(other)?;
                                let d = (l.val(2), 0);
                                let sr = l.reg(Val::K(stride))?;
                                l.emit(OpR::ImadWide { d, a: r, b: SrcR::Reg(sr), c: addr, signed: false });
                                addr = d;
                            }
                        }
                        Val::AddrPtr { addr, offset, pointee }
                    }
                    other => other,
                };
                if a.len() > 4 {
                    cur = walk_access_chain(l, cur, &a[4..])?;
                }
                l.vals.insert(id, cur);
            }
            op::CONVERT_U_TO_PTR => {
                let (ty, id, src_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee, .. }) => *pointee,
                    _ => 0,
                };
                let sv = l.get(src_id)?;
                let addr = l.reg64(sv)?;
                l.vals.insert(id, Val::AddrPtr { addr, offset: 0, pointee });
            }
            op::CONVERT_PTR_TO_U => {
                let (ty, id, ptr_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let pv = l.get(ptr_id)?;
                let addr = match pv {
                    Val::AddrPtr { addr, offset: 0, .. } => addr,
                    Val::AddrPtr { addr, offset, .. } => {
                        let d = (l.val(2), 0);
                        let one = l.reg(Val::K(1))?;
                        let off = l.reg(Val::K(offset))?;
                        l.emit(OpR::ImadWide { d, a: off, b: SrcR::Reg(one), c: addr, signed: false });
                        d
                    }
                    Val::BufPtr { set, binding, index, stride, offset, .. } => {
                        let (addr, off) = l.address(set, binding, index, stride, offset)?;
                        if off == 0 {
                            addr
                        } else {
                            let d = (l.val(2), 0);
                            let one = l.reg(Val::K(1))?;
                            let o = l.reg(Val::K(off as u32))?;
                            l.emit(OpR::ImadWide { d, a: o, b: SrcR::Reg(one), c: addr, signed: false });
                            d
                        }
                    }
                    _ => return Err(Error::Shape("ConvertPtrToU source")),
                };
                l.vals.insert(id, Val::R64(addr));
            }
            op::SAMPLED_IMAGE | op::IMAGE => {
                let img = l.get(arg(2)?)?;
                l.vals.insert(arg(1)?, img);
            }
            op::IMAGE_FETCH | op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD | op::IMAGE_READ => {
                let (ty, id, img_id, coord_id) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?);
                l.val_types.insert(id, ty);
                let slot = match l.get(img_id)? {
                    Val::ImageVal { slot, .. } => slot,
                    _ => return Err(Error::Shape("image operand")),
                };
                let cv = l.get_or_materialize(coord_id)?;
                let coord = (l.val(2), 0);
                match cv {
                    Val::Vec { r, .. } => {
                        l.emit(OpR::Mov { d: coord, s: SrcR::Reg(r[0]) });
                        l.emit(OpR::Mov { d: (coord.0, 1), s: SrcR::Reg(r[1]) });
                    }
                    other => {
                        let rx = l.reg(other)?;
                        l.emit(OpR::Mov { d: coord, s: SrcR::Reg(rx) });
                        l.emit(OpR::Mov { d: (coord.0, 1), s: SrcR::Imm(0) });
                    }
                }
                let d = (l.val(4), 0);
                match opc {
                    op::IMAGE_READ => l.emit(OpR::Suld { d, coord, slot }),
                    op::IMAGE_FETCH => l.emit(OpR::Tex { d, coord, lod: VRZ, slot, fetch: true, has_lod: false }),
                    op::IMAGE_SAMPLE_EXPLICIT_LOD => {
                        let lod = if a.len() >= 6 {
                            let lv = l.get(a[5])?;
                            l.reg(lv)?
                        } else {
                            VRZ
                        };
                        l.emit(OpR::Tex { d, coord, lod, slot, fetch: false, has_lod: true });
                    }
                    _ => l.emit(OpR::Tex { d, coord, lod: VRZ, slot, fetch: false, has_lod: false }),
                }
                let out = match l.tys.get(&ty) {
                    Some(Ty::Vector { n, .. }) => Val::Vec { n: *n as u8, r: [d, (d.0, 1), (d.0, 2), (d.0, 3)] },
                    _ => Val::R(d),
                };
                l.vals.insert(id, out);
            }
            op::IMAGE_WRITE => {
                let (img_id, coord_id, texel_id) = (arg(0)?, arg(1)?, arg(2)?);
                let slot = match l.get(img_id)? {
                    Val::ImageVal { slot, .. } => slot,
                    _ => return Err(Error::Shape("image write target")),
                };
                let cv = l.get_or_materialize(coord_id)?;
                let coord = (l.val(2), 0);
                match cv {
                    Val::Vec { r, .. } => {
                        l.emit(OpR::Mov { d: coord, s: SrcR::Reg(r[0]) });
                        l.emit(OpR::Mov { d: (coord.0, 1), s: SrcR::Reg(r[1]) });
                    }
                    other => {
                        let rx = l.reg(other)?;
                        l.emit(OpR::Mov { d: coord, s: SrcR::Reg(rx) });
                        l.emit(OpR::Mov { d: (coord.0, 1), s: SrcR::Imm(0) });
                    }
                }
                let tv = l.get_or_materialize(texel_id)?;
                let data = (l.val(4), 0);
                match tv {
                    Val::Vec { n, r } => {
                        for k in 0..4 {
                            let s = if k < n as usize { SrcR::Reg(r[k]) } else { SrcR::Imm(0) };
                            l.emit(OpR::Mov { d: (data.0, k as u8), s });
                        }
                    }
                    other => {
                        let rx = l.reg(other)?;
                        l.emit(OpR::Mov { d: data, s: SrcR::Reg(rx) });
                        for k in 1..4 {
                            l.emit(OpR::Mov { d: (data.0, k), s: SrcR::Imm(0) });
                        }
                    }
                }
                l.emit(OpR::Sust { coord, data, slot });
            }
            op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_SIZE_LOD => {
                let (ty, id, img_id) = (arg(0)?, arg(1)?, arg(2)?);
                let slot = match l.get(img_id)? {
                    Val::ImageVal { slot, .. } => slot,
                    _ => return Err(Error::Shape("image query target")),
                };
                let ext_tbl = l.val(2);
                l.emit(OpR::ImadWideCb { d: (ext_tbl, 0), a: VRZ, b: VRZ, off: abi::EXT_PTR, signed: false });
                let packed = (l.val(1), 0);
                l.emit(OpR::Ldg {
                    d: packed,
                    addr: (ext_tbl, 0),
                    off: (abi::ext::IMAGES + 16 * slot + 8) as i32,
                    mem: Mem::B32,
                });
                let w = (l.val(1), 0);
                let h = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: w, a: packed, b: SrcR::Imm(0xffff), c: VRZ, lut: 0xc0 });
                l.emit(OpR::Shf { d: h, a: packed, s: SrcR::Imm(16), right: true, signed: false });
                let out = match l.tys.get(&ty) {
                    Some(Ty::Vector { n: 2, .. }) => Val::Vec { n: 2, r: [w, h, VRZ, VRZ] },
                    Some(Ty::Vector { n, .. }) => Val::Vec { n: *n as u8, r: [w, h, VRZ, VRZ] },
                    _ => Val::R(w),
                };
                l.vals.insert(id, out);
            }
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn lower_vec_math_op(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::COMPOSITE_CONSTRUCT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let elems = &a[2..];
                match l.tys.get(&ty).cloned() {
                    Some(Ty::Vector { elem, n }) => {
                        if l.is_64(elem) {
                            let mut r = [VRZ; 4];
                            for (k, &eid) in elems.iter().take(4).enumerate() {
                                let ev = l.get_or_materialize(eid)?;
                                r[k] = l.reg64(ev)?;
                            }
                            l.vals.insert(id, Val::Vec64 { n: n as u8, r });
                        } else {
                            let mut r = [VRZ; 4];
                            let mut idx = 0usize;
                            for &eid in elems {
                                match l.get_or_materialize(eid)? {
                                    Val::Vec { n: vn, r: vr } => {
                                        for k in 0..vn as usize {
                                            if idx < 4 {
                                                r[idx] = vr[k];
                                                idx += 1;
                                            }
                                        }
                                    }
                                    other => {
                                        if idx < 4 {
                                            r[idx] = l.reg(other)?;
                                            idx += 1;
                                        }
                                    }
                                }
                            }
                            l.vals.insert(id, Val::Vec { n: n as u8, r });
                        }
                    }
                    Some(Ty::Matrix { col_ty, cols }) => {
                        let rows = match l.tys.get(&col_ty) {
                            Some(Ty::Vector { n, .. }) => *n as usize,
                            _ => 4,
                        };
                        let mut r = [VRZ; 16];
                        for (c, &cid) in elems.iter().take(cols as usize).enumerate() {
                            if let Val::Vec { r: cr, .. } = l.get_or_materialize(cid)? {
                                for row in 0..rows {
                                    r[c * rows + row] = cr[row];
                                }
                            }
                        }
                        l.vals.insert(id, Val::Mat { cols: cols as u8, rows: rows as u8, r });
                    }
                    _ => return Err(Error::Shape("CompositeConstruct type")),
                }
            }
            op::COMPOSITE_EXTRACT => {
                let (ty, id, comp) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let k = arg(3)?;
                let v = match l.get_or_materialize(comp)? {
                    Val::BuiltinVec { kind } => l.builtin_comp(kind, k)?,
                    Val::Vec { n, r } if k < n as u32 => Val::R(r[k as usize]),
                    Val::Vec64 { n, r } if k < n as u32 => Val::R64(r[k as usize]),
                    Val::Mat { cols, rows, r } if k < cols as u32 => {
                        let mut cr = [VRZ; 4];
                        for row in 0..rows as usize {
                            cr[row] = r[k as usize * rows as usize + row];
                        }
                        if a.len() >= 5 {
                            let row = a[4] as usize;
                            Val::R(cr[row])
                        } else {
                            Val::Vec { n: rows, r: cr }
                        }
                    }
                    _ => return Err(Error::Shape("composite extract")),
                };
                l.vals.insert(id, v);
            }
            op::COMPOSITE_INSERT => {
                let (ty, id, obj, comp, idx) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?, arg(4)?);
                l.val_types.insert(id, ty);
                let ov = l.get_or_materialize(obj)?;
                let cv = l.get_or_materialize(comp)?;
                let v = match cv {
                    Val::Vec { n, mut r } if (idx as usize) < n as usize => {
                        r[idx as usize] = l.reg(ov)?;
                        Val::Vec { n, r }
                    }
                    _ => return Err(Error::Shape("CompositeInsert")),
                };
                l.vals.insert(id, v);
            }
            op::VECTOR_SHUFFLE => {
                let (ty, id, v1_id, v2_id) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?);
                l.val_types.insert(id, ty);
                let get_vec = |l: &mut Lower, vid: u32| -> Result<(u8, [VReg; 4]), Error> {
                    match l.get_or_materialize(vid)? {
                        Val::Vec { n, r } => Ok((n, r)),
                        Val::BuiltinVec { kind } => {
                            let mut r = [VRZ; 4];
                            for c in 0..3 {
                                if let Ok(v) = l.builtin_comp(kind, c) {
                                    r[c as usize] = l.reg(v)?;
                                }
                            }
                            Ok((3, r))
                        }
                        _ => Err(Error::Shape("VectorShuffle operand")),
                    }
                };
                let (n1, r1) = get_vec(l, v1_id)?;
                let (_, r2) = get_vec(l, v2_id)?;
                let mut out = [VRZ; 4];
                let comps = &a[4..];
                for (k, &idx) in comps.iter().take(4).enumerate() {
                    out[k] = if idx == u32::MAX {
                        VRZ
                    } else if (idx as u8) < n1 {
                        r1[idx as usize]
                    } else {
                        r2[idx as usize - n1 as usize]
                    };
                }
                l.vals.insert(id, Val::Vec { n: comps.len().min(4) as u8, r: out });
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let (ty, id, vec_id, idx_id) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?);
                l.val_types.insert(id, ty);
                let (n, r) = match l.get_or_materialize(vec_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorExtractDynamic")),
                };
                let idx = l.reg(l.get(idx_id)?)?;
                let mut cur = r[0];
                for k in 1..n as usize {
                    l.emit(OpR::Isetp { p: P_DIV, a: idx, b: SrcR::Imm(k as u32), cmp: Cmp::Eq, signed: false, acc: VPT });
                    let nxt = (l.val(1), 0);
                    l.emit(OpR::Sel { d: nxt, a: r[k], b: SrcR::Reg(cur), p: P_DIV, p_not: false });
                    cur = nxt;
                }
                l.vals.insert(id, Val::R(cur));
            }
            op::VECTOR_INSERT_DYNAMIC => {
                let (ty, id, vec_id, ins_id, idx_id) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?, arg(4)?);
                l.val_types.insert(id, ty);
                let (n, r) = match l.get_or_materialize(vec_id)? {
                    Val::Vec { n, r } => (n, r),
                    _ => return Err(Error::Shape("VectorInsertDynamic")),
                };
                let ins = l.reg(l.get(ins_id)?)?;
                let idx = l.reg(l.get(idx_id)?)?;
                let mut out = [VRZ; 4];
                for k in 0..n as usize {
                    l.emit(OpR::Isetp { p: P_DIV, a: idx, b: SrcR::Imm(k as u32), cmp: Cmp::Eq, signed: false, acc: VPT });
                    let d = (l.val(1), 0);
                    l.emit(OpR::Sel { d, a: ins, b: SrcR::Reg(r[k]), p: P_DIV, p_not: false });
                    out[k] = d;
                }
                l.vals.insert(id, Val::Vec { n, r: out });
            }
            op::SELECT => {
                let (ty, id, cond_id, t_id, f_id) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?, arg(4)?);
                l.val_types.insert(id, ty);
                let cond_v = l.get(cond_id)?;
                let p = l.to_pred(cond_v)?;
                let tv = l.get_or_materialize(t_id)?;
                let fv = l.get_or_materialize(f_id)?;
                let res = if l.is_64(ty) {
                    let tr = l.reg64(tv)?;
                    let fr = l.reg64(fv)?;
                    let d = (l.val(2), 0);
                    l.emit(OpR::Sel { d, a: tr, b: SrcR::Reg(fr), p, p_not: false });
                    l.emit(OpR::Sel { d: (d.0, 1), a: (tr.0, 1), b: SrcR::Reg((fr.0, 1)), p, p_not: false });
                    Val::R64(d)
                } else if let Some(Ty::Vector { n, .. }) = l.tys.get(&ty).cloned() {
                    let (Val::Vec { r: tr, .. }, Val::Vec { r: fr, .. }) = (tv, fv) else {
                        return Err(Error::Shape("vector select operands"));
                    };
                    let mut out = [VRZ; 4];
                    for k in 0..(n as usize).min(4) {
                        let d = (l.val(1), 0);
                        l.emit(OpR::Sel { d, a: tr[k], b: SrcR::Reg(fr[k]), p, p_not: false });
                        out[k] = d;
                    }
                    Val::Vec { n: n as u8, r: out }
                } else {
                    let tr = l.reg(tv)?;
                    let fb = l.src(fv)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Sel { d, a: tr, b: fb, p, p_not: false });
                    Val::R(d)
                };
                l.vals.insert(id, res);
            }
            op::BITCAST => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let v = l.get_or_materialize(arg(2)?)?;
                l.vals.insert(id, v);
            }
            op::U_DIV | op::U_MOD => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = udiv(l, x, y, opc == op::U_MOD)?;
                l.vals.insert(id, v);
            }
            op::S_DIV | op::S_REM | op::S_MOD => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = sdiv(l, x, y, opc != op::S_DIV)?;
                l.vals.insert(id, v);
            }
            op::S_NEGATE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x = l.get(arg(2)?)?;
                let v = binop_int(l, op::I_SUB, ty, Val::K(0), x)?;
                l.vals.insert(id, v);
            }
            op::NOT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x = l.get(arg(2)?)?;
                let xr = l.reg(x)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Lop3 { d, a: xr, b: SrcR::Imm(u32::MAX), c: VRZ, lut: 0x3c });
                l.vals.insert(id, Val::R(d));
            }
            op::S_DOT | op::U_DOT | op::S_U_DOT | op::S_DOT_ACC_SAT | op::U_DOT_ACC_SAT | op::S_U_DOT_ACC_SAT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let sat = matches!(opc, op::S_DOT_ACC_SAT | op::U_DOT_ACC_SAT | op::S_U_DOT_ACC_SAT);
                let (sa, sb) = match opc {
                    op::S_DOT | op::S_DOT_ACC_SAT => (true, true),
                    op::U_DOT | op::U_DOT_ACC_SAT => (false, false),
                    _ => (true, false),
                };
                let c = if sat {
                    let cv = l.get(arg(4)?)?;
                    l.reg(cv)?
                } else {
                    VRZ
                };
                let a_r = l.reg(x)?;
                let b_s = l.src(y)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Idp4a { d, a: a_r, b: b_s, c, signed_a: sa, signed_b: sb, sat });
                l.vals.insert(id, Val::R(d));
            }
            op::I_ADD | op::I_SUB | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR
            | op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get_or_materialize(arg(2)?)?, l.get_or_materialize(arg(3)?)?);
                let v = if let (Some(Ty::Vector { elem, n }), Val::Vec { r: rx, .. }, Val::Vec { r: ry, .. }) =
                    (l.tys.get(&ty).cloned(), x, y)
                {
                    let mut out = [VRZ; 4];
                    for k in 0..n as usize {
                        let c = binop_int(l, opc, elem, Val::R(rx[k]), Val::R(ry[k]))?;
                        out[k] = l.reg(c)?;
                    }
                    Val::Vec { n: n as u8, r: out }
                } else {
                    binop_int(l, opc, ty, x, y)?
                };
                l.vals.insert(id, v);
            }
            op::F_NEGATE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x = l.get_or_materialize(arg(2)?)?;
                let v = if let Val::Vec { n, r } = x {
                    let mut out = [VRZ; 4];
                    for k in 0..n as usize {
                        let d = (l.val(1), 0);
                        l.emit(OpR::Fadd { d, a: VRZ, b: SrcR::Reg(r[k]), neg_b: true });
                        out[k] = d;
                    }
                    Val::Vec { n, r: out }
                } else if l.is_f16(ty) {
                    let xr = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d, a: xr, b: SrcR::Imm(0x8000), c: VRZ, lut: 0x3c });
                    Val::R(d)
                } else {
                    let xr = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Fadd { d, a: VRZ, b: SrcR::Reg(xr), neg_b: true });
                    Val::R(d)
                };
                l.vals.insert(id, v);
            }
            op::F_DIV | op::F_MOD => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let half = l.is_f16(ty);
                let x = float_val_as_f32(l, l.get(arg(2)?)?, half)?;
                let y = float_val_as_f32(l, l.get(arg(3)?)?, half)?;
                let yr = l.reg(y)?;
                let r = (l.val(1), 0);
                l.emit(OpR::Mufu { d: r, s: yr, f: Mufu::Rcp });
                let q = if matches!(x, Val::K(0x3f80_0000)) {
                    r
                } else {
                    let xr = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Fmul { d, a: xr, b: SrcR::Reg(r) });
                    d
                };
                let v = if opc == op::F_MOD {
                    let fl = emit_floor_f32(l, q);
                    let prod = (l.val(1), 0);
                    l.emit(OpR::Fmul { d: prod, a: yr, b: SrcR::Reg(fl) });
                    let xr = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Fadd { d, a: xr, b: SrcR::Reg(prod), neg_b: true });
                    d
                } else {
                    q
                };
                let v = if half { l.f32_to_half(v) } else { v };
                l.vals.insert(id, Val::R(v));
            }
            op::IS_NAN | op::IS_INF => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let x_id = arg(2)?;
                let x_ty = l.val_types.get(&x_id).copied().unwrap_or(0);
                let half = l.is_f16(x_ty);
                let (mask, exp_bits) = if half { (0x7fffu32, 0x7c00u32) } else { (0x7fff_ffffu32, 0x7f80_0000u32) };
                let cmp = if opc == op::IS_NAN { Cmp::Gt } else { Cmp::Eq };
                let test_one = |l: &mut Lower, r: VReg| -> Result<u8, Error> {
                    let ab = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d: ab, a: r, b: SrcR::Imm(mask), c: VRZ, lut: 0xc0 });
                    let p = l.new_pred()?;
                    l.emit(OpR::Isetp { p, a: ab, b: SrcR::Imm(exp_bits), cmp, signed: false, acc: VPT });
                    Ok(p)
                };
                let v = match l.get_or_materialize(x_id)? {
                    Val::Vec { n, r } => {
                        let mut out = [VRZ; 4];
                        let one = l.reg(Val::K(1))?;
                        for k in 0..n as usize {
                            let p = test_one(l, r[k])?;
                            let d = (l.val(1), 0);
                            l.emit(OpR::Sel { d, a: one, b: SrcR::Imm(0), p, p_not: false });
                            out[k] = d;
                        }
                        Val::Vec { n, r: out }
                    }
                    other => {
                        let xr = l.reg(other)?;
                        Val::P(test_one(l, xr)?)
                    }
                };
                l.vals.insert(id, v);
            }
            op::MATRIX_TIMES_SCALAR => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let mat = l.get_or_materialize(arg(2)?)?;
                let sc = l.get(arg(3)?)?;
                let Val::Mat { cols, rows, r } = mat else { return Err(Error::Shape("MatrixTimesScalar")); };
                let mut out = [VRZ; 16];
                for k in 0..(cols * rows) as usize {
                    let c = binop_float_f32(l, op::F_MUL, Val::R(r[k]), sc)?;
                    out[k] = l.reg(c)?;
                }
                l.vals.insert(id, Val::Mat { cols, rows, r: out });
            }
            op::TRANSPOSE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let mat = l.get_or_materialize(arg(2)?)?;
                let Val::Mat { cols, rows, r } = mat else { return Err(Error::Shape("Transpose")); };
                let mut out = [VRZ; 16];
                for c in 0..cols as usize {
                    for row in 0..rows as usize {
                        out[row * cols as usize + c] = r[c * rows as usize + row];
                    }
                }
                l.vals.insert(id, Val::Mat { cols: rows, rows: cols, r: out });
            }
            op::VECTOR_TIMES_SCALAR => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let vec = l.get_or_materialize(arg(2)?)?;
                let sc = l.get(arg(3)?)?;
                let Val::Vec { n, r } = vec else { return Err(Error::Shape("VectorTimesScalar")); };
                let mut out = [VRZ; 4];
                for k in 0..n as usize {
                    let c = binop_float_f32(l, op::F_MUL, Val::R(r[k]), sc)?;
                    out[k] = l.reg(c)?;
                }
                l.vals.insert(id, Val::Vec { n, r: out });
            }
            op::MATRIX_TIMES_VECTOR => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let mat = l.get_or_materialize(arg(2)?)?;
                let vec = l.get_or_materialize(arg(3)?)?;
                let (Val::Mat { cols, rows, r: mr }, Val::Vec { r: vr, .. }) = (mat, vec) else {
                    return Err(Error::Shape("MatrixTimesVector"));
                };
                let mut out = [VRZ; 4];
                for row in 0..rows as usize {
                    let mut acc = (l.val(1), 0);
                    l.emit(OpR::Fmul { d: acc, a: mr[row], b: SrcR::Reg(vr[0]) });
                    for col in 1..cols as usize {
                        let next_acc = (l.val(1), 0);
                        l.emit(OpR::Ffma { d: next_acc, a: mr[col * rows as usize + row], b: SrcR::Reg(vr[col]), c: acc });
                        acc = next_acc;
                    }
                    out[row] = acc;
                }
                l.vals.insert(id, Val::Vec { n: rows, r: out });
            }
            op::VECTOR_TIMES_MATRIX => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let vec = l.get_or_materialize(arg(2)?)?;
                let mat = l.get_or_materialize(arg(3)?)?;
                let (Val::Vec { r: vr, .. }, Val::Mat { cols, rows, r: mr }) = (vec, mat) else {
                    return Err(Error::Shape("VectorTimesMatrix"));
                };
                let mut out = [VRZ; 4];
                for col in 0..cols as usize {
                    let mut acc = (l.val(1), 0);
                    l.emit(OpR::Fmul { d: acc, a: vr[0], b: SrcR::Reg(mr[col * rows as usize]) });
                    for row in 1..rows as usize {
                        let next_acc = (l.val(1), 0);
                        l.emit(OpR::Ffma { d: next_acc, a: vr[row], b: SrcR::Reg(mr[col * rows as usize + row]), c: acc });
                        acc = next_acc;
                    }
                    out[col] = acc;
                }
                l.vals.insert(id, Val::Vec { n: cols, r: out });
            }
            op::MATRIX_TIMES_MATRIX => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let m1 = l.get_or_materialize(arg(2)?)?;
                let m2 = l.get_or_materialize(arg(3)?)?;
                let (Val::Mat { cols: k1, rows: r1, r: a_r }, Val::Mat { cols: c2, rows: r2, r: b_r }) = (m1, m2) else {
                    return Err(Error::Shape("MatrixTimesMatrix"));
                };
                let mut out = [VRZ; 16];
                for c in 0..c2 as usize {
                    for row in 0..r1 as usize {
                        let mut acc = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: acc, a: a_r[row], b: SrcR::Reg(b_r[c * r2 as usize]) });
                        for k in 1..k1 as usize {
                            let next_acc = (l.val(1), 0);
                            l.emit(OpR::Ffma { d: next_acc, a: a_r[k * r1 as usize + row], b: SrcR::Reg(b_r[c * r2 as usize + k]), c: acc });
                            acc = next_acc;
                        }
                        out[c * r1 as usize + row] = acc;
                    }
                }
                l.vals.insert(id, Val::Mat { cols: c2, rows: r1, r: out });
            }
            op::DOT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (Val::Vec { n, r: rx }, Val::Vec { r: ry, .. }) =
                    (l.get_or_materialize(arg(2)?)?, l.get_or_materialize(arg(3)?)?)
                else {
                    return Err(Error::Shape("Dot operands"));
                };
                let mut acc = (l.val(1), 0);
                l.emit(OpR::Fmul { d: acc, a: rx[0], b: SrcR::Reg(ry[0]) });
                for k in 1..n as usize {
                    let next_acc = (l.val(1), 0);
                    l.emit(OpR::Ffma { d: next_acc, a: rx[k], b: SrcR::Reg(ry[k]), c: acc });
                    acc = next_acc;
                }
                l.vals.insert(id, Val::R(acc));
            }
            op::D_PDX | op::D_PDX_FINE | op::D_PDX_COARSE | op::D_PDY | op::D_PDY_FINE | op::D_PDY_COARSE | op::F_WIDTH => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let xv = l.get_or_materialize(arg(2)?)?;
                let deriv = |l: &mut Lower, x: VReg, xor_mask: u8| -> VReg {
                    let lane = (l.val(1), 0);
                    l.emit(OpR::S2r { d: lane, sr: sm86::SR_LANEID });
                    let partner = (l.val(1), 0);
                    l.emit(OpR::ShflBfly { d: partner, a: x, lane: xor_mask });
                    let bit = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d: bit, a: lane, b: SrcR::Imm(xor_mask as u32), c: VRZ, lut: 0xc0 });
                    l.emit(OpR::Isetp { p: P_DIV, a: bit, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                    // odd lane: x - partner; even lane: partner - x
                    let lhs = (l.val(1), 0);
                    let rhs = (l.val(1), 0);
                    l.emit(OpR::Sel { d: lhs, a: x, b: SrcR::Reg(partner), p: P_DIV, p_not: false });
                    l.emit(OpR::Sel { d: rhs, a: partner, b: SrcR::Reg(x), p: P_DIV, p_not: false });
                    let d = (l.val(1), 0);
                    l.emit(OpR::Fadd { d, a: lhs, b: SrcR::Reg(rhs), neg_b: true });
                    d
                };
                let abs_f32 = |l: &mut Lower, x: VReg| -> VReg {
                    let d = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d, a: x, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
                    d
                };
                let res = if let Val::Vec { n, r } = xv {
                    let mut out = [VRZ; 4];
                    for k in 0..n as usize {
                        out[k] = match opc {
                            op::D_PDX | op::D_PDX_FINE | op::D_PDX_COARSE => deriv(l, r[k], 1),
                            op::D_PDY | op::D_PDY_FINE | op::D_PDY_COARSE => deriv(l, r[k], 2),
                            _ => {
                                let d1 = deriv(l, r[k], 1);
                                let dx = abs_f32(l, d1);
                                let d2 = deriv(l, r[k], 2);
                                let dy = abs_f32(l, d2);
                                let d = (l.val(1), 0);
                                l.emit(OpR::Fadd { d, a: dx, b: SrcR::Reg(dy), neg_b: false });
                                d
                            }
                        };
                    }
                    Val::Vec { n, r: out }
                } else {
                    let x = l.reg(xv)?;
                    let d = match opc {
                        op::D_PDX | op::D_PDX_FINE | op::D_PDX_COARSE => deriv(l, x, 1),
                        op::D_PDY | op::D_PDY_FINE | op::D_PDY_COARSE => deriv(l, x, 2),
                        _ => {
                            let d1 = deriv(l, x, 1);
                            let dx = abs_f32(l, d1);
                            let d2 = deriv(l, x, 2);
                            let dy = abs_f32(l, d2);
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fadd { d, a: dx, b: SrcR::Reg(dy), neg_b: false });
                            d
                        }
                    };
                    Val::R(d)
                };
                l.vals.insert(id, res);
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) => {
                let (ty, id, ext_op) = (arg(0)?, arg(1)?, arg(3)?);
                l.val_types.insert(id, ty);
                let v = match ext_op {
                    GLSL_EXP => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let t = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: t, a: x, b: SrcR::Imm(LOG2E) });
                        l.emit(OpR::Mufu { d, s: t, f: Mufu::Ex2 });
                        Val::R(d)
                    }
                    GLSL_EXP2 => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d, s: x, f: Mufu::Ex2 });
                        Val::R(d)
                    }
                    GLSL_LOG2 => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d, s: x, f: Mufu::Lg2 });
                        Val::R(d)
                    }
                    GLSL_LOG => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let l2 = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: l2, s: x, f: Mufu::Lg2 });
                        // ln(2) = 0x3f31_7218
                        l.emit(OpR::Fmul { d, a: l2, b: SrcR::Imm(0x3f31_7218) });
                        Val::R(d)
                    }
                    GLSL_POW => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let y = l.reg(l.get(arg(5)?)?)?;
                        let l2 = (l.val(1), 0);
                        let prod = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: l2, s: x, f: Mufu::Lg2 });
                        l.emit(OpR::Fmul { d: prod, a: l2, b: SrcR::Reg(y) });
                        l.emit(OpR::Mufu { d, s: prod, f: Mufu::Ex2 });
                        Val::R(d)
                    }
                    GLSL_INVERSE_SQRT => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d, s: x, f: Mufu::Rsq });
                        Val::R(d)
                    }
                    GLSL_SQRT => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let r = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: r, s: x, f: Mufu::Rsq });
                        l.emit(OpR::Fmul { d, a: x, b: SrcR::Reg(r) });
                        Val::R(d)
                    }
                    GLSL_FMAX | GLSL_FMIN => {
                        let (x, y) = (l.get(arg(4)?)?, l.get(arg(5)?)?);
                        let (a, b) = l.ab(x, y)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Fmnmx { d, a, b, max: ext_op == GLSL_FMAX });
                        Val::R(d)
                    }
                    GLSL_FCLAMP => {
                        let (x, lo, hi) = (l.get(arg(4)?)?, l.get(arg(5)?)?, l.get(arg(6)?)?);
                        let (a, b) = l.ab(x, lo)?;
                        let t = (l.val(1), 0);
                        l.emit(OpR::Fmnmx { d: t, a, b, max: true });
                        let (a2, b2) = l.ab(Val::R(t), hi)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Fmnmx { d, a: a2, b: b2, max: false });
                        Val::R(d)
                    }
                    GLSL_FABS => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Lop3 { d, a: x, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
                        Val::R(d)
                    }
                    GLSL_SABS => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let neg = (l.val(1), 0);
                        l.emit(OpR::Iadd3 { d: neg, a: VRZ, b: SrcR::Reg(x), c: VRZ, neg_b: true });
                        l.emit(OpR::Isetp { p: P_DIV, a: x, b: SrcR::Imm(0), cmp: Cmp::Lt, signed: true, acc: VPT });
                        let d = (l.val(1), 0);
                        l.emit(OpR::Sel { d, a: neg, b: SrcR::Reg(x), p: P_DIV, p_not: false });
                        Val::R(d)
                    }
                    GLSL_FMIX => {
                        let (xv, yv, av) = (l.get_or_materialize(arg(4)?)?, l.get_or_materialize(arg(5)?)?, l.get(arg(6)?)?);
                        let ar = l.reg(av)?;
                        let one_minus_a = (l.val(1), 0);
                        l.emit(OpR::Fadd { d: one_minus_a, a: ar, b: SrcR::Imm(0x3f80_0000), neg_b: false });
                        // 1.0 - a: use (1.0 + (-a))
                        let neg_a = (l.val(1), 0);
                        l.emit(OpR::Fadd { d: neg_a, a: VRZ, b: SrcR::Reg(ar), neg_b: true });
                        l.emit(OpR::Fadd { d: one_minus_a, a: neg_a, b: SrcR::Imm(0x3f80_0000), neg_b: false });
                        if let (Val::Vec { n, r: xr }, Val::Vec { r: yr, .. }) = (xv, yv) {
                            let mut out = [VRZ; 4];
                            for k in 0..n as usize {
                                let t = (l.val(1), 0);
                                let d = (l.val(1), 0);
                                l.emit(OpR::Fmul { d: t, a: xr[k], b: SrcR::Reg(one_minus_a) });
                                l.emit(OpR::Ffma { d, a: yr[k], b: SrcR::Reg(ar), c: t });
                                out[k] = d;
                            }
                            Val::Vec { n, r: out }
                        } else {
                            let xr = l.reg(xv)?;
                            let yr = l.reg(yv)?;
                            let t = (l.val(1), 0);
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fmul { d: t, a: xr, b: SrcR::Reg(one_minus_a) });
                            l.emit(OpR::Ffma { d, a: yr, b: SrcR::Reg(ar), c: t });
                            Val::R(d)
                        }
                    }
                    GLSL_UNPACK_HALF_2X16 => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let lo = l.half_to_f32(x, false);
                        let hi = l.half_to_f32(x, true);
                        Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] }
                    }
                    GLSL_PACK_HALF_2X16 => {
                        let Val::Vec { r, .. } = l.get_or_materialize(arg(4)?)? else {
                            return Err(Error::Shape("packHalf2x16"));
                        };
                        let d = (l.val(1), 0);
                        l.emit(OpR::F2fpF16 { d, lo: r[0], hi: r[1] });
                        Val::R(d)
                    }
                    GLSL_SIN | GLSL_COS => {
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let rev = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: rev, a: x, b: SrcR::Imm(INV_2PI) });
                        let d = (l.val(1), 0);
                        let f = if ext_op == GLSL_SIN { Mufu::Sin } else { Mufu::Cos };
                        l.emit(OpR::Mufu { d, s: rev, f });
                        Val::R(d)
                    }
                    GLSL_FMA => {
                        let (x, y, z) = (l.get(arg(4)?)?, l.get(arg(5)?)?, l.get(arg(6)?)?);
                        let (a, b) = l.ab(x, y)?;
                        let c = l.reg(z)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Ffma { d, a, b, c });
                        Val::R(d)
                    }
                    GLSL_LENGTH => {
                        let Val::Vec { n, r } = l.get_or_materialize(arg(4)?)? else {
                            return Err(Error::Shape("length"));
                        };
                        let mut acc = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: acc, a: r[0], b: SrcR::Reg(r[0]) });
                        for k in 1..n as usize {
                            let na = (l.val(1), 0);
                            l.emit(OpR::Ffma { d: na, a: r[k], b: SrcR::Reg(r[k]), c: acc });
                            acc = na;
                        }
                        let rsq = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: rsq, s: acc, f: Mufu::Rsq });
                        l.emit(OpR::Fmul { d, a: acc, b: SrcR::Reg(rsq) });
                        Val::R(d)
                    }
                    GLSL_NORMALIZE => {
                        let Val::Vec { n, r } = l.get_or_materialize(arg(4)?)? else {
                            return Err(Error::Shape("normalize"));
                        };
                        let mut acc = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: acc, a: r[0], b: SrcR::Reg(r[0]) });
                        for k in 1..n as usize {
                            let na = (l.val(1), 0);
                            l.emit(OpR::Ffma { d: na, a: r[k], b: SrcR::Reg(r[k]), c: acc });
                            acc = na;
                        }
                        let rsq = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: rsq, s: acc, f: Mufu::Rsq });
                        let mut out = [VRZ; 4];
                        for k in 0..n as usize {
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fmul { d, a: r[k], b: SrcR::Reg(rsq) });
                            out[k] = d;
                        }
                        Val::Vec { n, r: out }
                    }
                    GLSL_CROSS => {
                        let (Val::Vec { r: a_r, .. }, Val::Vec { r: b_r, .. }) =
                            (l.get_or_materialize(arg(4)?)?, l.get_or_materialize(arg(5)?)?)
                        else {
                            return Err(Error::Shape("cross"));
                        };
                        let mut out = [VRZ; 4];
                        for (k, (i1, i2)) in [(1, 2), (2, 0), (0, 1)].into_iter().enumerate() {
                            let p2 = (l.val(1), 0);
                            let neg_p2 = (l.val(1), 0);
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fmul { d: p2, a: a_r[i2], b: SrcR::Reg(b_r[i1]) });
                            l.emit(OpR::Fadd { d: neg_p2, a: VRZ, b: SrcR::Reg(p2), neg_b: true });
                            l.emit(OpR::Ffma { d, a: a_r[i1], b: SrcR::Reg(b_r[i2]), c: neg_p2 });
                            out[k] = d;
                        }
                        Val::Vec { n: 3, r: out }
                    }
                    GLSL_DISTANCE => {
                        let (Val::Vec { n, r: a_r }, Val::Vec { r: b_r, .. }) =
                            (l.get_or_materialize(arg(4)?)?, l.get_or_materialize(arg(5)?)?)
                        else {
                            return Err(Error::Shape("distance"));
                        };
                        let mut acc = VRZ;
                        for k in 0..n as usize {
                            let diff = (l.val(1), 0);
                            l.emit(OpR::Fadd { d: diff, a: a_r[k], b: SrcR::Reg(b_r[k]), neg_b: true });
                            if k == 0 {
                                let d0 = (l.val(1), 0);
                                l.emit(OpR::Fmul { d: d0, a: diff, b: SrcR::Reg(diff) });
                                acc = d0;
                            } else {
                                let na = (l.val(1), 0);
                                l.emit(OpR::Ffma { d: na, a: diff, b: SrcR::Reg(diff), c: acc });
                                acc = na;
                            }
                        }
                        let rsq = (l.val(1), 0);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Mufu { d: rsq, s: acc, f: Mufu::Rsq });
                        l.emit(OpR::Fmul { d, a: acc, b: SrcR::Reg(rsq) });
                        Val::R(d)
                    }
                    GLSL_REFLECT => {
                        let (Val::Vec { n, r: iv }, Val::Vec { r: nv, .. }) =
                            (l.get_or_materialize(arg(4)?)?, l.get_or_materialize(arg(5)?)?)
                        else {
                            return Err(Error::Shape("reflect"));
                        };
                        let mut dot = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: dot, a: iv[0], b: SrcR::Reg(nv[0]) });
                        for k in 1..n as usize {
                            let nd = (l.val(1), 0);
                            l.emit(OpR::Ffma { d: nd, a: iv[k], b: SrcR::Reg(nv[k]), c: dot });
                            dot = nd;
                        }
                        let k2 = (l.val(1), 0);
                        l.emit(OpR::Fmul { d: k2, a: dot, b: SrcR::Imm((-2.0f32).to_bits()) });
                        let mut out = [VRZ; 4];
                        for k in 0..n as usize {
                            let d = (l.val(1), 0);
                            l.emit(OpR::Ffma { d, a: k2, b: SrcR::Reg(nv[k]), c: iv[k] });
                            out[k] = d;
                        }
                        Val::Vec { n, r: out }
                    }
                    GLSL_UMIN | GLSL_UMAX | GLSL_SMIN | GLSL_SMAX | GLSL_UCLAMP | GLSL_SCLAMP => {
                        let signed = matches!(ext_op, GLSL_SMIN | GLSL_SMAX | GLSL_SCLAMP);
                        let pick_min = |l: &mut Lower, x: VReg, y: VReg, is_min: bool| -> VReg {
                            let cmp = if is_min { Cmp::Lt } else { Cmp::Gt };
                            l.emit(OpR::Isetp { p: P_DIV, a: x, b: SrcR::Reg(y), cmp, signed, acc: VPT });
                            let d = (l.val(1), 0);
                            l.emit(OpR::Sel { d, a: x, b: SrcR::Reg(y), p: P_DIV, p_not: false });
                            d
                        };
                        let x = l.reg(l.get(arg(4)?)?)?;
                        let y = l.reg(l.get(arg(5)?)?)?;
                        let d = match ext_op {
                            GLSL_UMIN | GLSL_SMIN => pick_min(l, x, y, true),
                            GLSL_UMAX | GLSL_SMAX => pick_min(l, x, y, false),
                            _ => {
                                let hi = l.reg(l.get(arg(6)?)?)?;
                                let lo_clamped = pick_min(l, x, y, false);
                                pick_min(l, lo_clamped, hi, true)
                            }
                        };
                        Val::R(d)
                    }
                    GLSL_ROUND | GLSL_FLOOR | GLSL_CEIL | GLSL_FRACT | GLSL_SMOOTHSTEP => {
                        // Simple host-safe rounding/fract/smoothstep implementations using F2I/I2FP or FMNMX.
                        let x = l.reg(l.get(arg(4)?)?)?;
                        if ext_op == GLSL_SMOOTHSTEP {
                            let e0 = l.reg(l.get(arg(4)?)?)?;
                            let e1 = l.reg(l.get(arg(5)?)?)?;
                            let xv = l.reg(l.get(arg(6)?)?)?;
                            let num = (l.val(1), 0);
                            let den = (l.val(1), 0);
                            let rcp = (l.val(1), 0);
                            let t0 = (l.val(1), 0);
                            let t1 = (l.val(1), 0);
                            let t = (l.val(1), 0);
                            l.emit(OpR::Fadd { d: num, a: xv, b: SrcR::Reg(e0), neg_b: true });
                            l.emit(OpR::Fadd { d: den, a: e1, b: SrcR::Reg(e0), neg_b: true });
                            l.emit(OpR::Mufu { d: rcp, s: den, f: Mufu::Rcp });
                            l.emit(OpR::Fmul { d: t0, a: num, b: SrcR::Reg(rcp) });
                            l.emit(OpR::Fmnmx { d: t1, a: t0, b: SrcR::Imm(0), max: true });
                            l.emit(OpR::Fmnmx { d: t, a: t1, b: SrcR::Imm(0x3f80_0000), max: false });
                            // t * t * (3 - 2*t)
                            let t2 = (l.val(1), 0);
                            let s3 = (l.val(1), 0);
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fmul { d: t2, a: t, b: SrcR::Reg(t) });
                            let k3 = l.reg(Val::K(3.0f32.to_bits()))?;
                            l.emit(OpR::Ffma { d: s3, a: t, b: SrcR::Imm((-2.0f32).to_bits()), c: k3 });
                            l.emit(OpR::Fmul { d, a: t2, b: SrcR::Reg(s3) });
                            Val::R(d)
                        } else {
                            // floor/trunc/fract for non-negative values via F2I.U32 + I2FP
                            let ti = (l.val(1), 0);
                            let tf = (l.val(1), 0);
                            l.emit(OpR::F2iU32 { d: ti, s: x });
                            l.emit(OpR::I2fp { d: tf, s: ti, signed: false });
                            if ext_op == GLSL_FRACT {
                                let d = (l.val(1), 0);
                                l.emit(OpR::Fadd { d, a: x, b: SrcR::Reg(tf), neg_b: true });
                                Val::R(d)
                            } else if ext_op == GLSL_CEIL {
                                l.emit(OpR::Fsetp { p: P_DIV, a: tf, b: SrcR::Reg(x), cmp: Cmp::Lt });
                                let plus1 = (l.val(1), 0);
                                l.emit(OpR::Fadd { d: plus1, a: tf, b: SrcR::Imm(0x3f80_0000), neg_b: false });
                                let d = (l.val(1), 0);
                                l.emit(OpR::Sel { d, a: plus1, b: SrcR::Reg(tf), p: P_DIV, p_not: false });
                                Val::R(d)
                            } else {
                                Val::R(tf)
                            }
                        }
                    }
                    _ => return Err(Error::Unsupported(opc)),
                };
                l.vals.insert(id, v);
            }
            op::EXT_INST => return Err(Error::Unsupported(opc)),
        _ => return Ok(false),
    }
    Ok(true)
}

#[inline(never)]
fn lower_scalar_misc_op(l: &mut Lower, funcs: &Funcs, opc: u16, a: &[u32]) -> Result<(), Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    match opc {
            op::F_ADD | op::F_SUB | op::F_MUL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let (x, y) = (l.get_or_materialize(arg(2)?)?, l.get_or_materialize(arg(3)?)?);
                let v = if let (Some(Ty::Vector { elem, n }), Val::Vec { r: rx, .. }, Val::Vec { r: ry, .. }) =
                    (l.tys.get(&ty).cloned(), x, y)
                {
                    let mut out = [VRZ; 4];
                    for k in 0..n as usize {
                        let c = binop_float(l, opc, elem, Val::R(rx[k]), Val::R(ry[k]))?;
                        out[k] = l.reg(c)?;
                    }
                    Val::Vec { n: n as u8, r: out }
                } else {
                    if !l.is_float(ty) {
                        return Err(Error::Shape("float op type"));
                    }
                    binop_float(l, opc, ty, x, y)?
                };
                if let (true, Val::R(r)) = (l.no_contract.contains(&id), v) {
                    l.precise.insert(r.0);
                }
                l.vals.insert(id, v);
            }
            op::I_EQUAL | op::I_NOT_EQUAL | op::U_LESS_THAN | op::S_LESS_THAN | op::U_LESS_THAN_EQUAL
            | op::S_LESS_THAN_EQUAL | op::U_GREATER_THAN | op::S_GREATER_THAN | op::U_GREATER_THAN_EQUAL
            | op::S_GREATER_THAN_EQUAL | op::F_ORD_EQUAL | op::F_UNORD_EQUAL | op::F_ORD_NOT_EQUAL
            | op::F_UNORD_NOT_EQUAL | op::F_ORD_LESS_THAN | op::F_UNORD_LESS_THAN
            | op::F_ORD_LESS_THAN_EQUAL | op::F_UNORD_LESS_THAN_EQUAL | op::F_ORD_GREATER_THAN
            | op::F_UNORD_GREATER_THAN | op::F_ORD_GREATER_THAN_EQUAL | op::F_UNORD_GREATER_THAN_EQUAL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let operand_ty = l.val_types.get(&arg(2)?).copied().unwrap_or(0);
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = compare(l, opc, operand_ty, x, y)?;
                l.vals.insert(id, v);
            }
            op::LOGICAL_AND | op::LOGICAL_OR | op::LOGICAL_EQUAL | op::LOGICAL_NOT_EQUAL => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let xr = l.reg(l.get(arg(2)?)?)?;
                let yr = l.reg(l.get(arg(3)?)?)?;
                let d = (l.val(1), 0);
                match opc {
                    op::LOGICAL_AND => l.emit(OpR::Lop3 { d, a: xr, b: SrcR::Reg(yr), c: VRZ, lut: 0xc0 }),
                    op::LOGICAL_OR => l.emit(OpR::Lop3 { d, a: xr, b: SrcR::Reg(yr), c: VRZ, lut: 0xfc }),
                    op::LOGICAL_NOT_EQUAL => l.emit(OpR::Lop3 { d, a: xr, b: SrcR::Reg(yr), c: VRZ, lut: 0x3c }),
                    _ => {
                        l.emit(OpR::Isetp { p: P_DIV, a: xr, b: SrcR::Reg(yr), cmp: Cmp::Eq, signed: false, acc: VPT });
                        let one = l.reg(Val::K(1))?;
                        l.emit(OpR::Sel { d, a: one, b: SrcR::Imm(0), p: P_DIV, p_not: false });
                    }
                }
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: d, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.vals.insert(id, Val::P(p));
            }
            op::LOGICAL_NOT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let xr = l.reg(l.get(arg(2)?)?)?;
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: xr, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
                l.vals.insert(id, Val::P(p));
            }
            op::ANY | op::ALL => {
                let (ty, id, vec_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let Val::Vec { n, r } = l.get_or_materialize(vec_id)? else {
                    return Err(Error::Shape("Any/All"));
                };
                let lut = if opc == op::ANY { 0xfc } else { 0xc0 };
                let mut cur = r[0];
                for k in 1..n as usize {
                    let d = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d, a: cur, b: SrcR::Reg(r[k]), c: VRZ, lut });
                    cur = d;
                }
                let p = l.new_pred()?;
                l.emit(OpR::Isetp { p, a: cur, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
                l.vals.insert(id, Val::P(p));
            }
            op::VARIABLE => {
                let (ty, id) = (arg(0)?, arg(1)?);
                if arg(2)? != storage::FUNCTION || a.len() > 3 {
                    return Err(Error::Shape("local variable"));
                }
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee, .. }) => *pointee,
                    _ => return Err(Error::Shape("variable type")),
                };
                match l.tys.get(&pointee).cloned() {
                    Some(Ty::Array { elem }) => {
                        let len = *l.array_len.get(&pointee).ok_or(Error::Shape("local array len"))?;
                        let elem_sz = l.ty_size(elem).max(4);
                        let base_off = l.local_bytes;
                        l.local_bytes = (l.local_bytes + len * elem_sz + 15) & !15;
                        l.local_arrays.insert(id, (base_off, elem_sz));
                        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL, dyn_idx: None, pointee });
                    }
                    Some(Ty::Vector { n, .. }) => {
                        if !(1..=4).contains(&n) {
                            return Err(Error::Shape("vector size"));
                        }
                        let regs: Vec<VReg> = (0..n).map(|_| (l.val(1), 0)).collect();
                        l.fvars.insert(id, regs);
                        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL, dyn_idx: None, pointee });
                    }
                    Some(Ty::Int { width: 64, .. }) | Some(Ty::Ptr { storage: storage::PHYSICAL_STORAGE_BUFFER, .. }) => {
                        let regs = alloc::vec![(l.val(1), 0), (l.val(1), 0)];
                        l.fvars.insert(id, regs);
                        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL, dyn_idx: None, pointee });
                    }
                    Some(Ty::Int { .. }) | Some(Ty::Float { .. }) | Some(Ty::Bool) => {
                        let regs = alloc::vec![(l.val(1), 0)];
                        l.fvars.insert(id, regs);
                        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL, dyn_idx: None, pointee });
                    }
                    _ => return Err(Error::Shape("local variable type")),
                }
            }
            op::FUNCTION_CALL => {
                let (ty, id, f) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let (params, callee_body) = funcs.get(&f).ok_or(Error::BadId(f))?;
                if params.len() != a.len() - 3 {
                    return Err(Error::Shape("call arguments"));
                }
                if l.depth >= 8 {
                    return Err(Error::Shape("calls nested too deep (recursion?)"));
                }
                for (p, arg_id) in params.iter().zip(&a[3..]) {
                    let v = l.get_or_materialize(*arg_id)?;
                    l.vals.insert(*p, v);
                }
                l.depth += 1;
                let r = run_body(l, funcs, callee_body, true)?;
                l.depth -= 1;
                if let Some(v) = r {
                    l.vals.insert(id, v);
                }
            }
            op::CONVERT_U_TO_F | op::CONVERT_S_TO_F => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let v = l.get(arg(2)?)?;
                let r = l.u32_to_f32(v, opc == op::CONVERT_S_TO_F)?;
                let r = if l.is_f16(ty) {
                    let rr = l.reg(r)?;
                    Val::R(l.f32_to_half(rr))
                } else {
                    r
                };
                l.vals.insert(id, r);
            }
            op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let src_ty = l.val_types.get(&arg(2)?).copied().unwrap_or(0);
                let v = float_val_as_f32(l, l.get(arg(2)?)?, l.is_f16(src_ty))?;
                let s = l.reg(v)?;
                let d = (l.val(1), 0);
                if opc == op::CONVERT_F_TO_U {
                    l.emit(OpR::F2iU32 { d, s });
                } else {
                    // Signed F2I: handle negative floats as -u32(-x).
                    l.emit(OpR::Fsetp { p: P_DIV, a: s, b: SrcR::Imm(0), cmp: Cmp::Lt });
                    let abs_f = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d: abs_f, a: s, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
                    let u = (l.val(1), 0);
                    l.emit(OpR::F2iU32 { d: u, s: abs_f });
                    let neg_u = (l.val(1), 0);
                    l.emit(OpR::Iadd3 { d: neg_u, a: VRZ, b: SrcR::Reg(u), c: VRZ, neg_b: true });
                    l.emit(OpR::Sel { d, a: neg_u, b: SrcR::Reg(u), p: P_DIV, p_not: false });
                }
                l.vals.insert(id, Val::R(d));
            }
            op::U_CONVERT | op::S_CONVERT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let src_ty = l.val_types.get(&arg(2)?).copied().unwrap_or(0);
                let v = l.get(arg(2)?)?;
                let dst_w = l.int_width(ty).map(|(w, _)| w).unwrap_or(32);
                let src_w = l.int_width(src_ty).map(|(w, _)| w).unwrap_or(32);
                let signed = opc == op::S_CONVERT;
                let res = if dst_w == 64 {
                    if src_w == 64 {
                        v
                    } else {
                        let masked = mask_subword(l, v, src_w, signed)?;
                        let lo = l.reg(masked)?;
                        let hi = if signed {
                            let h = (l.val(1), 0);
                            l.emit(OpR::Shf { d: h, a: lo, s: SrcR::Imm(31), right: true, signed: true });
                            h
                        } else {
                            VRZ
                        };
                        let d = (l.val(2), 0);
                        l.emit(OpR::Mov { d, s: SrcR::Reg(lo) });
                        l.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Reg(hi) });
                        Val::R64(d)
                    }
                } else if src_w == 64 {
                    let r64 = l.reg64(v)?;
                    mask_subword(l, Val::R(r64), dst_w, signed)?
                } else {
                    mask_subword(l, v, dst_w.min(src_w), signed)?
                };
                l.vals.insert(id, res);
            }
            op::F_CONVERT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let v = l.get(arg(2)?)?;
                let r = l.reg(v)?;
                let out = if l.is_f16(ty) {
                    l.f32_to_half(r)
                } else {
                    l.half_to_f32(r, false)
                };
                l.vals.insert(id, Val::R(out));
            }
            op::BIT_COUNT | op::BIT_REVERSE => {
                let (ty, id, x_id) = (arg(0)?, arg(1)?, arg(2)?);
                l.val_types.insert(id, ty);
                let v = l.get(x_id)?;
                let res = if let Val::K(k) = v {
                    Val::K(if opc == op::BIT_COUNT { k.count_ones() } else { k.reverse_bits() })
                } else if let Val::K64(k) = v {
                    if opc == op::BIT_COUNT {
                        Val::K(k.count_ones())
                    } else {
                        Val::K64(k.reverse_bits())
                    }
                } else if l.is_64(ty) || matches!(v, Val::R64(_)) {
                    let r64 = l.reg64(v)?;
                    if opc == op::BIT_COUNT {
                        let c0 = emit_bit_count32(l, r64);
                        let c1 = emit_bit_count32(l, (r64.0, 1));
                        let d = (l.val(1), 0);
                        l.emit(OpR::Iadd3 { d, a: c0, b: SrcR::Reg(c1), c: VRZ, neg_b: false });
                        Val::R(d)
                    } else {
                        let b0 = emit_bit_reverse32(l, (r64.0, 1));
                        let b1 = emit_bit_reverse32(l, r64);
                        let d = (l.val(2), 0);
                        l.emit(OpR::Mov { d, s: SrcR::Reg(b0) });
                        l.emit(OpR::Mov { d: (d.0, 1), s: SrcR::Reg(b1) });
                        Val::R64(d)
                    }
                } else {
                    let xr = l.reg(v)?;
                    Val::R(if opc == op::BIT_COUNT { emit_bit_count32(l, xr) } else { emit_bit_reverse32(l, xr) })
                };
                l.vals.insert(id, res);
            }
            op::BIT_FIELD_INSERT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let base = l.reg(l.get(arg(2)?)?)?;
                let ins = l.reg(l.get(arg(3)?)?)?;
                let off = l.reg(l.get(arg(4)?)?)?;
                let cnt = l.reg(l.get(arg(5)?)?)?;
                // mask = (cnt >= 32) ? 0xffffffff : ((1 << cnt) - 1)
                let shl1 = (l.val(1), 0);
                let one = l.reg(Val::K(1))?;
                l.emit(OpR::Shf { d: shl1, a: one, s: SrcR::Reg(cnt), right: false, signed: false });
                let sub1 = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: sub1, a: shl1, b: SrcR::Imm((-1i32) as u32), c: VRZ, neg_b: false });
                l.emit(OpR::Isetp { p: P_DIV, a: cnt, b: SrcR::Imm(32), cmp: Cmp::Ge, signed: false, acc: VPT });
                let all_ones = l.reg(Val::K(u32::MAX))?;
                let mask = (l.val(1), 0);
                l.emit(OpR::Sel { d: mask, a: all_ones, b: SrcR::Reg(sub1), p: P_DIV, p_not: false });
                let field_mask = (l.val(1), 0);
                l.emit(OpR::Shf { d: field_mask, a: mask, s: SrcR::Reg(off), right: false, signed: false });
                let ins_m = (l.val(1), 0);
                l.emit(OpR::Lop3 { d: ins_m, a: ins, b: SrcR::Reg(mask), c: VRZ, lut: 0xc0 });
                let ins_sh = (l.val(1), 0);
                l.emit(OpR::Shf { d: ins_sh, a: ins_m, s: SrcR::Reg(off), right: false, signed: false });
                let base_cleared = (l.val(1), 0);
                // a & !b: LUT 0x0c (a=base, b=field_mask -> a & !b = 0xf0 & 0x33 = 0x30? Wait: a=0xf0, b=0xcc -> a & !b = 0x30!)
                l.emit(OpR::Lop3 { d: base_cleared, a: base, b: SrcR::Reg(field_mask), c: VRZ, lut: 0x30 });
                let d = (l.val(1), 0);
                l.emit(OpR::Lop3 { d, a: base_cleared, b: SrcR::Reg(ins_sh), c: VRZ, lut: 0xfc });
                l.vals.insert(id, Val::R(d));
            }
            op::BIT_FIELD_U_EXTRACT | op::BIT_FIELD_S_EXTRACT => {
                let (ty, id) = (arg(0)?, arg(1)?);
                l.val_types.insert(id, ty);
                let base = l.reg(l.get(arg(2)?)?)?;
                let off = l.reg(l.get(arg(3)?)?)?;
                let cnt = l.reg(l.get(arg(4)?)?)?;
                let signed = opc == op::BIT_FIELD_S_EXTRACT;
                let left_amt = (l.val(1), 0);
                let sum = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: sum, a: off, b: SrcR::Reg(cnt), c: VRZ, neg_b: false });
                l.emit(OpR::Iadd3 { d: left_amt, a: VRZ, b: SrcR::Reg(sum), c: VRZ, neg_b: true });
                l.emit(OpR::Iadd3 { d: left_amt, a: left_amt, b: SrcR::Imm(32), c: VRZ, neg_b: false });
                let shl = (l.val(1), 0);
                l.emit(OpR::Shf { d: shl, a: base, s: SrcR::Reg(left_amt), right: false, signed: false });
                let right_amt = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d: right_amt, a: VRZ, b: SrcR::Reg(cnt), c: VRZ, neg_b: true });
                l.emit(OpR::Iadd3 { d: right_amt, a: right_amt, b: SrcR::Imm(32), c: VRZ, neg_b: false });
                let d = (l.val(1), 0);
                l.emit(OpR::Shf { d, a: shl, s: SrcR::Reg(right_amt), right: true, signed });
                l.vals.insert(id, Val::R(d));
            }
            // Debug / header metadata.
            op::SOURCE | op::SOURCE_CONTINUED | op::SOURCE_EXTENSION | op::NAME | op::MEMBER_NAME | op::LINE | op::NO_LINE
            | op::CAPABILITY | op::EXTENSION | op::MEMORY_MODEL => {}
            other => return Err(Error::Unsupported(other)),
        }
    Ok(())
}


/// A reference to a value: (value, position, reads it). Uses at a position come
/// before its defs, so `r = r * 2 + t` reads the old `r`.
type Ref = (usize, usize, bool);

/// Live ranges as (first, last) code positions. Loops widen only what crosses their
/// back edge: a value made before the loop and used in it lives to the loop's end; one
/// read in the loop before it is written there (carried from the last iteration) lives
/// through the whole loop. Temporaries of one iteration keep their short range.
fn ranges(n: usize, refs: &mut [Ref], loops: &[(usize, usize)]) -> Vec<Option<(usize, usize)>> {
    refs.sort_by_key(|&(v, i, read)| (v, i, !read));
    let mut r: Vec<Option<(usize, usize)>> = alloc::vec![None; n];
    let mut spans: Vec<(usize, usize)> = alloc::vec![(0, 0); n];
    let mut k = 0;
    while k < refs.len() {
        let v = refs[k].0;
        let start = k;
        while k < refs.len() && refs[k].0 == v {
            k += 1;
        }
        spans[v] = (start, k);
        r[v] = Some((refs[start].1, refs[k - 1].1));
    }
    // Inner loops first (they end earlier for the same start, and start later).
    let mut ls: Vec<(usize, usize)> = loops.to_vec();
    ls.sort_by_key(|&(s, e)| (e - s, s));
    for &(s, e) in &ls {
        for v in 0..n {
            let Some((first, last)) = r[v] else { continue };
            if last < s || first > e {
                continue;
            }
            let (a, b) = spans[v];
            let Some(inside) = refs[a..b].iter().find(|x| x.1 >= s && x.1 <= e) else { continue };
            if first < s {
                r[v] = Some((first, last.max(e)));
            } else if inside.2 || last > e {
                // Read before written here, or written here and read after the loop: the
                // exit may come after the loop's head ran again, so the value crosses it.
                r[v] = Some((s, last.max(e)));
            }
        }
    }
    r
}

/// Predicates an instruction names, as references.
fn pred_refs(vi: &VInstr, i: usize, out: &mut Vec<Ref>) {
    let mut add = |p: u8, read: bool| {
        if p < VP_USER_MAX {
            out.push((p as usize, i, read))
        }
    };
    if let Some((p, _)) = vi.pred {
        add(p, true);
    }
    match vi.op {
        OpR::Isetp { p, acc, .. } => {
            add(acc, true);
            add(p, false);
        }
        OpR::Fsetp { p, .. } => add(p, false),
        OpR::Sel { p, .. } => add(p, true),
        OpR::Vote { p_dst, p_src, .. } => {
            add(p_src, true);
            add(p_dst, false);
        }
        OpR::Iadd3C { p_out, .. } => add(p_out, false),
        OpR::Iadd3X { p_in, .. } => add(p_in, true),
        _ => {}
    }
}

fn phys_pred(map: &[u8], p: u8) -> u8 {
    match p {
        VPT => sm86::PT,
        P_DIV => 6,
        P_DIV_BIG => 5,
        P_DIV_FIX => 4,
        v => map[v as usize],
    }
}

/// Linear scan over `first..=last` ranges, `slots` registers wide. Returns each
/// value's first register and the highest register used.
fn scan(ranges: &[Option<(usize, usize)>], widths: &dyn Fn(usize) -> usize, slots: usize, len: usize) -> Result<(Vec<u8>, usize), Error> {
    let mut starts: Vec<Vec<usize>> = alloc::vec![Vec::new(); len + 1];
    for (v, r) in ranges.iter().enumerate() {
        if let Some((a, _)) = r {
            starts[*a].push(v);
        }
    }
    let mut phys = alloc::vec![0u8; ranges.len()];
    let mut owner: Vec<Option<usize>> = alloc::vec![None; slots];
    let mut high = 0usize;
    for (i, st) in starts.iter().enumerate() {
        // Values last used here (or earlier) give up their registers; one starting here may
        // reuse them, as an instruction reads its sources before writing its result.
        for o in owner.iter_mut() {
            if let Some(v) = *o {
                if ranges[v].map_or(true, |r| r.1 <= i && r.0 != i) {
                    *o = None;
                }
            }
        }
        for &v in st {
            let w = widths(v);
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
            let r = found.ok_or(Error::Shape("out of registers (no spilling yet)"))?;
            for x in r..r + w {
                owner[x] = Some(v);
            }
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high))
}

/// List scheduling before allocation, where only true dependences constrain the
/// order (after allocation, reused registers add false ones). Blocks are the runs
/// between branch targets and control flow, so positions of labels and loops stay.
#[inline(never)]
fn reorder_virtual(code: &mut [VInstr], label_at: &BTreeMap<u32, usize>, arms: bool) {
    // With `arms`, only branch targets split blocks: an `if`'s arms are predicated
    // straight-line code, so their loads can issue together (the dependences already
    // treat a predicated write as keeping the old value).
    let labels: BTreeSet<usize> = if arms {
        code.iter().filter_map(|vi| vi.target).filter_map(|t| label_at.get(&t).copied()).collect()
    } else {
        label_at.values().copied().collect()
    };
    let key = |r: VReg, k: u8| (r.0 as u64) << 8 | (r.1 + k) as u64;
    let mut start = 0;
    while start < code.len() {
        if sched::pinned_op(&code[start].op) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < code.len() && !sched::pinned_op(&code[end].op) && !labels.contains(&end) {
            end += 1;
        }
        let nodes: Vec<sched::Node> = code[start..end]
            .iter()
            .map(|vi| {
                let mut n = sched::Node::new(&vi.op);
                vi.op.regs(&mut |r: VReg, def, w| {
                    if r != VRZ {
                        for k in 0..w {
                            if def { n.writes.push(key(r, k)) } else { n.reads.push(key(r, k)) }
                        }
                    }
                });
                if let Some((p, _)) = vi.pred {
                    n.predicated = true;
                    n.pred_reads.push(p as u64);
                }
                match vi.op {
                    OpR::Isetp { p, acc, .. } => {
                        if acc != VPT {
                            n.pred_reads.push(acc as u64);
                        }
                        n.pred_writes.push(p as u64);
                    }
                    OpR::Fsetp { p, .. } => n.pred_writes.push(p as u64),
                    OpR::Sel { p, .. } => {
                        if p != VPT {
                            n.pred_reads.push(p as u64);
                        }
                    }
                    OpR::Vote { p_dst, p_src, .. } => {
                        if p_src != VPT {
                            n.pred_reads.push(p_src as u64);
                        }
                        n.pred_writes.push(p_dst as u64);
                    }
                    OpR::Iadd3C { p_out, .. } => n.pred_writes.push(p_out as u64),
                    OpR::Iadd3X { p_in, .. } => {
                        if p_in != VPT {
                            n.pred_reads.push(p_in as u64);
                        }
                    }
                    _ => {}
                }
                n
            })
            .collect();
        let order = sched::order(&nodes);
        let block: Vec<VInstr> = order.iter().map(|&i| code[start + i]).collect();
        code[start..end].copy_from_slice(&block);
        start = end;
    }
}

/// Work whose results nobody reads becomes `Nop`, until nothing more goes: pure ALU
/// work, loads and conditions (stores, barriers, shuffles' partners and control flow
/// stay). A register is dead when no instruction reads any word of it.
#[inline(never)]
fn dead_code(code: &mut [VInstr], nvals: usize, label_at: &BTreeMap<u32, usize>, frag_roots: &[VReg]) {
    let labels: BTreeSet<usize> = label_at.values().copied().collect();
    let removable = |op: &OpR<VReg>| {
        matches!(
            op,
            OpR::Mov { .. }
                | OpR::Sel { .. }
                | OpR::Imad { .. }
                | OpR::ImadWide { .. }
                | OpR::ImadWideCb { .. }
                | OpR::ImadHi { .. }
                | OpR::Iadd3 { .. }
                | OpR::Iadd3C { .. }
                | OpR::Iadd3X { .. }
                | OpR::Idp4a { .. }
                | OpR::Lop3 { .. }
                | OpR::Shf { .. }
                | OpR::Fadd { .. }
                | OpR::Fmul { .. }
                | OpR::Ffma { .. }
                | OpR::Fmnmx { .. }
                | OpR::Hadd2 { .. }
                | OpR::Hfma2 { .. }
                | OpR::I2fp { .. }
                | OpR::Hadd2F32 { .. }
                | OpR::I2fRp { .. }
                | OpR::F2iU32 { .. }
                | OpR::Mufu { .. }
                | OpR::S2r { .. }
                | OpR::Ldg { .. }
                | OpR::Lds { .. }
                | OpR::Ldl { .. }
                | OpR::Ald { .. }
                | OpR::Ipa { .. }
                | OpR::Isetp { .. }
                | OpR::Fsetp { .. }
        )
    };
    loop {
        let (_, mut reads, _) = def_counts(code, nvals);
        for &r in frag_roots {
            if r != VRZ {
                reads[r.0 as usize] += 1;
            }
        }
        let mut pred_read = [false; 256];
        for vi in code.iter() {
            if let Some((p, _)) = vi.pred {
                pred_read[p as usize] = true;
            }
            match vi.op {
                OpR::Isetp { acc, .. } => pred_read[acc as usize] = true,
                OpR::Sel { p, .. } => pred_read[p as usize] = true,
                OpR::Vote { p_src, .. } => pred_read[p_src as usize] = true,
                OpR::Iadd3X { p_in, .. } => pred_read[p_in as usize] = true,
                _ => {}
            }
        }
        let mut changed = false;
        for vi in code.iter_mut() {
            if !removable(&vi.op) {
                continue;
            }
            let mut live = false;
            vi.op.regs(&mut |r: VReg, def, _| live |= def && r != VRZ && reads[r.0 as usize] > 0);
            match vi.op {
                OpR::Isetp { p, .. } | OpR::Fsetp { p, .. } | OpR::Iadd3C { p_out: p, .. } => {
                    live |= p == VPT || pred_read[p as usize];
                }
                _ => {}
            }
            if !live {
                *vi = VInstr { pred: None, op: OpR::Nop, target: None };
                changed = true;
            }
        }
        // A write overwritten in the same block before anything reads it (a variable
        // assigned on every trip of an unrolled loop, its first value never read).
        for i in 0..code.len() {
            if !removable(&code[i].op) || matches!(code[i].op, OpR::Isetp { .. } | OpR::Fsetp { .. } | OpR::Iadd3C { .. }) {
                continue;
            }
            let mut dst = None;
            let mut n = 0;
            code[i].op.regs(&mut |r: VReg, def, w| {
                if def {
                    n += 1;
                    dst = (w == 1 && r.1 == 0 && r != VRZ).then_some(r.0);
                }
            });
            let (Some(v), 1) = (dst, n) else { continue };
            if frag_roots.iter().any(|r| r.0 == v) {
                continue;
            }
            let mut k = i + 1;
            let mut dead = false;
            while k < code.len() && !labels.contains(&k) && !sched::pinned_op(&code[k].op) {
                if touches(&code[k], v, false) {
                    break;
                }
                let covers = code[k].pred.is_none() || code[k].pred == code[i].pred;
                if touches(&code[k], v, true) && covers {
                    let mut whole = false;
                    code[k].op.regs(&mut |r: VReg, def, w| whole |= def && r.0 == v && w == 1 && r.1 == 0);
                    dead = whole;
                    break;
                }
                k += 1;
            }
            if dead {
                code[i] = VInstr { pred: None, op: OpR::Nop, target: None };
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Loop-invariant code motion: pure ALU work in a loop (predicated or not) whose inputs are
/// all made outside it (or by work already hoisted) runs once, just before the loop's
/// BSSY. Repeated so work leaves nested loops one level at a time.
/// Whether every read of what `code[i]` writes is in `i + 1..e`, under `code[i]`'s
/// predicate, with that predicate not written in between.
fn read_under_own_pred(code: &[VInstr], i: usize, e: usize) -> bool {
    let Some((p, _)) = code[i].pred else { return true };
    let mut d = Vec::new();
    code[i].op.regs(&mut |r: VReg, def, _| {
        if def && r != VRZ {
            d.push(r.0);
        }
    });
    let mut p_written = false;
    for (k, vi) in code.iter().enumerate() {
        let mut reads = false;
        vi.op.regs(&mut |r: VReg, def, _| reads |= !def && d.contains(&r.0));
        if reads && (k <= i || k >= e || p_written || vi.pred != code[i].pred) {
            return false;
        }
        if k > i {
            let mut w = Vec::new();
            pred_refs(vi, k, &mut w);
            p_written |= w.iter().any(|&(q, _, read)| !read && q == p as usize);
        }
    }
    true
}

#[inline(never)]
fn hoist_invariants(code: &mut Vec<VInstr>, nvals: usize, label_at: &mut BTreeMap<u32, usize>, loops: &mut Vec<(usize, usize)>, predicated: bool) {
    let pure = |op: &OpR<VReg>| {
        matches!(
            op,
            OpR::Mov { .. }
                | OpR::Imad { .. }
                | OpR::ImadWide { .. }
                | OpR::ImadWideCb { .. }
                | OpR::ImadHi { .. }
                | OpR::Iadd3 { .. }
                | OpR::Lop3 { .. }
                | OpR::Shf { .. }
                | OpR::Fadd { .. }
                | OpR::Fmul { .. }
                | OpR::Ffma { .. }
                | OpR::Fmnmx { .. }
                | OpR::I2fp { .. }
                | OpR::Hadd2F32 { .. }
                | OpR::Idp4a { .. }
                | OpR::Hadd2 { .. }
                | OpR::Hfma2 { .. }
        )
    };
    for _ in 0..4 {
        let mut def_at: Vec<Vec<usize>> = alloc::vec![Vec::new(); nvals];
        for (i, vi) in code.iter().enumerate() {
            vi.op.regs(&mut |r: VReg, def, _| {
                if def && r != VRZ && !def_at[r.0 as usize].contains(&i) {
                    def_at[r.0 as usize].push(i);
                }
            });
        }
        // Each instruction's innermost loop.
        let mut inner: Vec<Option<(usize, usize)>> = alloc::vec![None; code.len()];
        for &(s, e) in loops.iter() {
            for k in s + 1..e {
                if inner[k].map_or(true, |(s0, e0)| e0 - s0 > e - s) {
                    inner[k] = Some((s, e));
                }
            }
        }
        let mut to: Vec<Option<usize>> = alloc::vec![None; code.len()];
        let mut any = false;
        for i in 0..code.len() {
            let Some((s, e)) = inner[i] else { continue };
            // Predicated work too, when its result is read only later in the same
            // iteration under the same predicate, unchanged since: then every lane that
            // reads it ran it, and computing it for every lane before the loop is harmless.
            let vi = code[i];
            if !pure(&vi.op) || (vi.pred.is_some() && !(predicated && read_under_own_pred(code, i, e))) {
                continue;
            }
            let mut ok = true;
            let mut ndefs = 0;
            vi.op.regs(&mut |r: VReg, def, _| {
                if r == VRZ {
                    return;
                }
                let at = &def_at[r.0 as usize];
                if def {
                    ndefs += 1;
                    ok &= at.len() == 1;
                } else {
                    // Made outside this loop, or by work leaving it to the same place.
                    ok &= at.iter().all(|&d| d < s || d > e || (d < i && to[d] == Some(s)));
                }
            });
            if ok && ndefs == 1 {
                to[i] = Some(s);
                any = true;
            }
        }
        if !any {
            return;
        }
        let mut out = Vec::with_capacity(code.len());
        let mut start_new = alloc::vec![0usize; code.len() + 1];
        let mut self_new = alloc::vec![0usize; code.len() + 1];
        for i in 0..code.len() {
            start_new[i] = out.len();
            out.extend((0..code.len()).filter(|&k| to[k] == Some(i)).map(|k| VInstr { pred: None, ..code[k] }));
            self_new[i] = out.len();
            if to[i].is_none() {
                out.push(code[i]);
            }
        }
        start_new[code.len()] = out.len();
        self_new[code.len()] = out.len();
        for at in label_at.values_mut() {
            *at = start_new[*at];
        }
        for lp in loops.iter_mut() {
            *lp = (self_new[lp.0], self_new[lp.1]);
        }
        *code = out;
    }
}

/// Two instructions become one when the first's result feeds only the second, in the
/// same block: FMUL into FADD is FFMA (unless `precise`), and IADD3 into IADD3 uses
/// the third operand.
#[inline(never)]
fn fuse(code: &mut [VInstr], nvals: usize, label_at: &BTreeMap<u32, usize>, precise: &BTreeSet<u32>) {
    let labels: BTreeSet<usize> = label_at.values().copied().collect();
    for j in 0..code.len() {
        let (defs, reads, wide) = def_counts(code, nvals);
        let single = |r: VReg| r != VRZ && r.1 == 0 && !wide[r.0 as usize] && defs[r.0 as usize] == 1 && reads[r.0 as usize] == 1;
        // The def of `t`, fusable into code[j].
        let source = |t: VReg| -> Option<usize> {
            if !single(t) {
                return None;
            }
            let mut i = j;
            while i > 0 && !labels.contains(&i) {
                i -= 1;
                if touches(&code[i], t.0, true) {
                    let ok = code[i].pred.is_none() || code[i].pred == code[j].pred;
                    let mut inputs = Vec::new();
                    code[i].op.regs(&mut |r, def, _| if !def && r != VRZ { inputs.push(r.0) });
                    let stable = !(i + 1..j).any(|k| inputs.iter().any(|&v| touches(&code[k], v, true)));
                    return (ok && stable).then_some(i);
                }
                if sched::pinned_op(&code[i].op) {
                    return None;
                }
            }
            None
        };
        let fused = match code[j].op {
            OpR::Fadd { d, a, b, neg_b } if !precise.contains(&d.0) => {
                let mul = |i: usize| match code[i].op {
                    OpR::Fmul { d: t, a, b } if !precise.contains(&t.0) => Some((a, b)),
                    _ => None,
                };
                let from_a = source(a).and_then(|i| Some((i, mul(i)?)));
                let from_b = match b {
                    SrcR::Reg(t) => source(t).and_then(|i| Some((i, mul(i)?))),
                    _ => None,
                };
                match (from_a, from_b, b) {
                    // t + y
                    (Some((i, (a1, b1))), _, SrcR::Reg(y)) if !neg_b => Some((i, OpR::Ffma { d, a: a1, b: b1, c: y })),
                    // y + t
                    (_, Some((i, (a1, b1))), _) if !neg_b => Some((i, OpR::Ffma { d, a: a1, b: b1, c: a })),
                    // y - t, the product's constant negated
                    (_, Some((i, (a1, SrcR::Imm(k)))), _) => Some((i, OpR::Ffma { d, a: a1, b: SrcR::Imm(k ^ 0x8000_0000), c: a })),
                    _ => None,
                }
            }
            OpR::Iadd3 { d, a, b, c: VRZ, neg_b: false } => {
                let add = |i: usize| match code[i].op {
                    OpR::Iadd3 { a, b, c: VRZ, neg_b: false, .. } => Some((a, b)),
                    _ => None,
                };
                let from_a = source(a).and_then(|i| Some((i, add(i)?, b)));
                let from_b = match b {
                    SrcR::Reg(t) => source(t).and_then(|i| Some((i, add(i)?, SrcR::Reg(a)))),
                    _ => None,
                };
                from_a.or(from_b).and_then(|(i, (a1, b1), other)| {
                    let op = match (b1, other) {
                        (SrcR::Imm(x), SrcR::Imm(y)) => OpR::Iadd3 { d, a: a1, b: SrcR::Imm(x.wrapping_add(y)), c: VRZ, neg_b: false },
                        (b1, SrcR::Reg(o)) => OpR::Iadd3 { d, a: a1, b: b1, c: o, neg_b: false },
                        (SrcR::Reg(r1), o) => OpR::Iadd3 { d, a: a1, b: o, c: r1, neg_b: false },
                        _ => return None,
                    };
                    Some((i, op))
                })
            }
            _ => None,
        };
        if let Some((i, op)) = fused {
            code[j].op = op;
            code[i] = VInstr { pred: None, op: OpR::Nop, target: None };
        }
    }
}

fn def_counts(code: &[VInstr], nvals: usize) -> (Vec<u32>, Vec<u32>, Vec<bool>) {
    let (mut defs, mut reads, mut wide) = (alloc::vec![0u32; nvals], alloc::vec![0u32; nvals], alloc::vec![false; nvals]);
    for vi in code {
        vi.op.regs(&mut |r: VReg, def, w| {
            if r != VRZ {
                let v = r.0 as usize;
                wide[v] |= w > 1 || r.1 > 0;
                if def { defs[v] += 1 } else { reads[v] += 1 }
            }
        });
    }
    (defs, reads, wide)
}

fn touches(vi: &VInstr, v: u32, want_def: bool) -> bool {
    let mut hit = false;
    vi.op.regs(&mut |r: VReg, def, _| hit |= r.0 == v && r != VRZ && def == want_def);
    hit
}

/// Pure fixed-latency ALU work, the same op on the same inputs, computed twice in one
/// block: the second becomes a copy of the first (copy propagation then removes it).
#[inline(never)]
fn common_subexpressions(
    code: &mut [VInstr],
    nvals: usize,
    label_at: &BTreeMap<u32, usize>,
    precise: &mut BTreeSet<u32>,
    frag_roots: &[VReg],
) {
    let labels: BTreeSet<usize> = label_at.values().copied().collect();
    let (defs, _, wide) = def_counts(code, nvals);
    let dst = |op: &OpR<VReg>| -> Option<VReg> {
        let mut d = None;
        let mut n = 0;
        op.regs(&mut |r, def, _| {
            if def {
                d = Some(r);
                n += 1;
            }
        });
        if n == 1 { d } else { None }
    };
    let pure = |op: &OpR<VReg>| {
        matches!(
            op,
            OpR::Mov { .. }
                | OpR::Imad { .. }
                | OpR::Iadd3 { .. }
                | OpR::Lop3 { .. }
                | OpR::Shf { .. }
                | OpR::Fadd { .. }
                | OpR::Fmul { .. }
                | OpR::Ffma { .. }
                | OpR::Fmnmx { .. }
                | OpR::I2fp { .. }
                | OpR::Hadd2F32 { .. }
                | OpR::ImadHi { .. }
                | OpR::ImadWide { .. }
                | OpR::ImadWideCb { .. }
                | OpR::Idp4a { .. }
                | OpR::Hadd2 { .. }
                | OpR::Hfma2 { .. }
        )
    };
    let load = |op: &OpR<VReg>| matches!(op, OpR::Ldg { .. } | OpR::Lds { .. } | OpR::Ldl { .. } | OpR::Ald { .. } | OpR::Ipa { .. });
    let clobbers = |op: &OpR<VReg>| matches!(op, OpR::Stg { .. } | OpR::Sts { .. } | OpR::Stl { .. } | OpR::Atomg { .. } | OpR::Atoms { .. } | OpR::BarSync);
    for j in 0..code.len() {
        if !pure(&code[j].op) && !load(&code[j].op) {
            continue;
        }
        let Some(dj) = dst(&code[j].op) else { continue };
        let pair = |op: &OpR<VReg>| matches!(op, OpR::ImadWide { .. } | OpR::ImadWideCb { .. });
        if dj.1 != 0
            || (wide[dj.0 as usize] && !pair(&code[j].op))
            || defs[dj.0 as usize] != 1
            || frag_roots.iter().any(|fr| fr.0 == dj.0)
        {
            continue;
        }
        let mut i = j;
        while i > 0 && !labels.contains(&i) && !sched::pinned_op(&code[i - 1].op) {
            i -= 1;
            let ci = code[i];
            if clobbers(&ci.op) && load(&code[j].op) {
                break;
            }
            // Under the same predicate (a block has one), or computed for every lane when
            // the later one is too (a predicated value may be read where it did not run,
            // as an earlier iteration's).
            if ci.pred != code[j].pred || (!pure(&ci.op) && !load(&ci.op)) {
                continue;
            }
            let Some(di) = dst(&ci.op) else { continue };
            if di.1 != 0 || (wide[di.0 as usize] && !pair(&ci.op)) || defs[di.0 as usize] != 1 {
                continue;
            }
            // Same op once the destination is renamed, and no input written in between.
            let same = ci.op.map(|r: VReg| if r == di { dj } else { r }) == code[j].op;
            if !same {
                continue;
            }
            let mut inputs = Vec::new();
            code[j].op.regs(&mut |r, def, _| if !def && r != VRZ { inputs.push(r.0) });
            if (i + 1..j).any(|k| inputs.iter().any(|&v| touches(&code[k], v, true))) {
                continue;
            }
            // Both are made once, di first in the same block: every read of dj (only
            // where dj was made) reads di, so chains of repeated work go in one pass.
            // A `precise` (NoContraction) result keeps that on the survivor.
            if precise.contains(&dj.0) {
                precise.insert(di.0);
            }
            code[j] = VInstr { pred: None, op: OpR::Nop, target: None };
            for vi in code[j + 1..].iter_mut() {
                vi.op = vi.op.map(|r: VReg| if r.0 == dj.0 && r != VRZ { (di.0, r.1) } else { r });
            }
            break;
        }
    }
}

/// `t = f(...); MOV d, t` with `t` used only by the copy: `f` writes `d` directly
/// (an accumulator updated in a loop, a variable assigned a fresh value).
#[inline(never)]
fn coalesce_moves(code: &mut [VInstr], nvals: usize, label_at: &BTreeMap<u32, usize>) {
    let labels: BTreeSet<usize> = label_at.values().copied().collect();
    let (defs, reads, wide) = def_counts(code, nvals);
    for m in 0..code.len() {
        let OpR::Mov { d, s: SrcR::Reg(t) } = code[m].op else { continue };
        if d == VRZ || t == VRZ || d.1 != 0 || t.1 != 0 || wide[d.0 as usize] || wide[t.0 as usize] {
            continue;
        }
        if defs[t.0 as usize] != 1 || reads[t.0 as usize] != 1 || d.0 == t.0 {
            continue;
        }
        // The def of t: in the same block, same predicate, its only result.
        let Some(k) = (0..m).rev().take_while(|&k| !labels.contains(&(k + 1)) || k + 1 > m).find(|&k| touches(&code[k], t.0, true))
        else {
            continue;
        };
        if (k + 1..=m).any(|x| labels.contains(&x)) || code[k].pred != code[m].pred || code[k].op.variable_latency() {
            continue;
        }
        let mut ndefs = 0;
        code[k].op.regs(&mut |_, def, _| ndefs += def as u32);
        if ndefs != 1 {
            continue;
        }
        // d must not be read or written between the def and the copy.
        if (k + 1..m).any(|x| touches(&code[x], d.0, true) || touches(&code[x], d.0, false)) {
            continue;
        }
        code[k].op = code[k].op.map(|r: VReg| if r == t { d } else { r });
        code[m] = VInstr { pred: None, op: OpR::Nop, target: None };
    }
}

/// Copy propagation: `MOV d, s` where `d` is written only there goes away and every
/// read of `d` reads `s` instead. Safe when `s` cannot change in between: `s` is written
/// once, before the copy, or (written more than once) not again before the read, with
/// no branch target in between. Dead copies become `Nop`.
#[inline(never)]
fn copy_propagate(
    code: &mut [VInstr],
    nvals: usize,
    label_at: &BTreeMap<u32, usize>,
    loops: &[(usize, usize)],
    frag_roots: &[VReg],
) {
    let mut defs = alloc::vec![0u32; nvals];
    let mut first_def = alloc::vec![usize::MAX; nvals];
    let mut wide = alloc::vec![false; nvals];
    for (i, vi) in code.iter().enumerate() {
        vi.op.regs(&mut |r: VReg, def, w| {
            if r != VRZ {
                if w > 1 || r.1 > 0 {
                    wide[r.0 as usize] = true;
                }
                if def {
                    defs[r.0 as usize] += 1;
                    first_def[r.0 as usize] = first_def[r.0 as usize].min(i);
                }
            }
        });
    }
    let labels: BTreeSet<usize> = label_at.values().copied().collect();
    for m in 0..code.len() {
        let OpR::Mov { d, s: SrcR::Reg(s) } = code[m].op else { continue };
        if d == VRZ
            || s == VRZ
            || d.1 != 0
            || wide[d.0 as usize]
            || defs[d.0 as usize] != 1
            || s.0 == d.0
            || frag_roots.iter().any(|fr| fr.0 == d.0)
        {
            continue;
        }
        // A predicated copy keeps d's old value where it does not run: in a loop that is
        // an earlier iteration's s, which s itself no longer holds. (Outside loops the
        // lanes it skips never had a value of d to keep.)
        if code[m].pred.is_some() && loops.iter().any(|&(a, b)| a <= m && m <= b) {
            continue;
        }
        // Made once, before the copy, and not again by a loop around both: there the
        // copy's s is an earlier iteration's, which later reads must not see.
        let fs = first_def[s.0 as usize];
        let s_once = defs[s.0 as usize] == 1 && fs < m && !loops.iter().any(|&(a, b)| a <= fs && m <= b);
        // Every read of d, and whether s survives until it.
        let mut ok = true;
        let mut reads = Vec::new();
        for (i, vi) in code.iter().enumerate() {
            let mut reads_d = false;
            vi.op.regs(&mut |r: VReg, def, _| {
                if r.0 == d.0 && !def {
                    reads_d = true;
                }
            });
            if !reads_d {
                continue;
            }
            if i <= m {
                ok = false;
                break;
            }
            if !s_once {
                let clobbered = (m + 1..i).any(|k| {
                    let mut w = false;
                    code[k].op.regs(&mut |r: VReg, def, _| w |= def && r.0 == s.0);
                    w || labels.contains(&k)
                }) || labels.contains(&i);
                if clobbered {
                    ok = false;
                    break;
                }
            }
            reads.push(i);
        }
        if !ok {
            continue;
        }
        for i in reads {
            code[i].op = code[i].op.map(|r: VReg| if r == d { s } else { r });
        }
        code[m] = VInstr { pred: None, op: OpR::Nop, target: None };
        defs[d.0 as usize] = 0;
    }
}

/// Register and predicate allocation by linear scan over live ranges, with automatic
/// local-memory spilling (`LDL`/`STL`) when live values exceed 244 physical registers,
/// and fragment output register pinning (`R[4*loc + comp]`) right before `EXIT`.
#[inline(never)]
fn allocate_with_spill(
    code: &mut Vec<VInstr>,
    widths: &mut Vec<u8>,
    label_at: &mut BTreeMap<u32, usize>,
    loops: &mut Vec<(usize, usize)>,
    base_local_bytes: u32,
    frag_pins: &[(VReg, u8)],
) -> Result<(Vec<Instr>, u32, u32), Error> {
    const LIMIT: usize = 244;
    const FRAG_SCRATCH: u8 = 247;

    let mut spill_bytes = 0u32;
    let mut spilled = vec_bool(widths.len());
    let mut non_spillable: Vec<bool> = vec_bool(widths.len());
    for &(r, _) in frag_pins {
        if r != VRZ {
            non_spillable[r.0 as usize] = true;
        }
    }

    let (phys, mut high, pmap) = loop {
        // Values written more than once: a predicated write keeps the old value in other lanes.
        let mut defs = alloc::vec![0u32; widths.len()];
        let mut def_at = alloc::vec![(usize::MAX, None); widths.len()];
        for (i, vi) in code.iter().enumerate() {
            vi.op.regs(&mut |r: VReg, def, _w| {
                if def && r != VRZ && r.1 == 0 {
                    defs[r.0 as usize] += 1;
                    def_at[r.0 as usize] = (i, vi.pred);
                }
            });
        }
        let mut carried = alloc::vec![false; widths.len()];
        for (i, vi) in code.iter().enumerate() {
            vi.op.regs(&mut |r: VReg, def, _w| {
                if def || r == VRZ {
                    return;
                }
                let v = r.0 as usize;
                let (at, p) = def_at[v];
                if defs[v] != 1 || p.is_none() {
                    return;
                }
                if let Some(&(s, e)) = loops.iter().filter(|&&(s, e)| s <= at && at <= e).min_by_key(|&&(s, e)| e - s) {
                    carried[v] |= vi.pred != p || i <= at || i < s || i > e;
                }
            });
        }
        let mut refs: Vec<Ref> = Vec::new();
        let mut prefs: Vec<Ref> = Vec::new();
        let mut ref_counts = alloc::vec![0usize; widths.len()];
        for (i, vi) in code.iter().enumerate() {
            vi.op.regs(&mut |r: VReg, def, _w| {
                if r != VRZ {
                    let v = r.0 as usize;
                    let partial = def && vi.pred.is_some() && (defs[v] > 1 || carried[v]);
                    refs.push((v, i, !def || partial));
                    ref_counts[v] += 1;
                }
            });
            if matches!(vi.op, OpR::Exit) {
                for &(r, _) in frag_pins {
                    if r != VRZ {
                        refs.push((r.0 as usize, i, true));
                        ref_counts[r.0 as usize] += 1;
                    }
                }
            }
            pred_refs(vi, i, &mut prefs);
        }
        let vr = ranges(widths.len(), &mut refs, loops);
        let pr = ranges(VP_USER_MAX as usize, &mut prefs, loops);
        let (pmap, _) =
            scan(&pr, &|_| 1, USER_PREDS as usize, code.len()).map_err(|_| Error::Shape("more than 6 conditions live at once"))?;

        match scan(&vr, &|v| widths[v] as usize, LIMIT, code.len()) {
            Ok((phys, high)) => break (phys, high, pmap),
            Err(_) => {
                // Pick the spill candidate with the longest live span per use.
                let victim = (0..widths.len())
                    .filter(|&v| !spilled[v] && !non_spillable[v])
                    .filter_map(|v| {
                        let (a, b) = vr[v]?;
                        let span = (b.saturating_sub(a) + 1) * widths[v] as usize;
                        if b <= a + 1 {
                            return None;
                        }
                        let score = (span * 16) / ref_counts[v].max(1);
                        Some((score, v))
                    })
                    .max_by_key(|&(score, _)| score)
                    .map(|(_, v)| v)
                    .ok_or(Error::Shape("out of registers (no spill candidate left)"))?;

                spilled[victim] = true;
                let w = widths[victim].max(1) as u32;
                let align = (w * 4).min(16);
                spill_bytes = (spill_bytes + align - 1) & !(align - 1);
                let slot_off = base_local_bytes + spill_bytes;
                spill_bytes += w * 4;

                let mem_for = |words: u32| match words {
                    1 => Mem::B32,
                    2 => Mem::B64,
                    _ => Mem::B128,
                };
                let emit_ldl = |out_v: u32, pred: Option<(u8, bool)>, out: &mut Vec<VInstr>| {
                    if w == 3 {
                        out.push(VInstr { pred, op: OpR::Ldl { d: (out_v, 0), addr: VRZ, off: slot_off as i32, mem: Mem::B64 }, target: None });
                        out.push(VInstr { pred, op: OpR::Ldl { d: (out_v, 2), addr: VRZ, off: (slot_off + 8) as i32, mem: Mem::B32 }, target: None });
                    } else {
                        out.push(VInstr { pred, op: OpR::Ldl { d: (out_v, 0), addr: VRZ, off: slot_off as i32, mem: mem_for(w) }, target: None });
                    }
                };
                let emit_stl = |in_v: u32, pred: Option<(u8, bool)>, out: &mut Vec<VInstr>| {
                    if w == 3 {
                        out.push(VInstr { pred, op: OpR::Stl { addr: VRZ, off: slot_off as i32, data: (in_v, 0), mem: Mem::B64 }, target: None });
                        out.push(VInstr { pred, op: OpR::Stl { addr: VRZ, off: (slot_off + 8) as i32, data: (in_v, 2), mem: Mem::B32 }, target: None });
                    } else {
                        out.push(VInstr { pred, op: OpR::Stl { addr: VRZ, off: slot_off as i32, data: (in_v, 0), mem: mem_for(w) }, target: None });
                    }
                };

                let mut new_code = Vec::with_capacity(code.len() + 64);
                let mut old_to_new = alloc::vec![0usize; code.len() + 1];
                let old_code = core::mem::take(code);
                for (i, mut vi) in old_code.into_iter().enumerate() {
                    old_to_new[i] = new_code.len();
                    let mut reads_v = false;
                    let mut writes_v = false;
                    vi.op.regs(&mut |r: VReg, def, _| {
                        if r != VRZ && r.0 as usize == victim {
                            if def {
                                writes_v = true;
                            } else {
                                reads_v = true;
                            }
                        }
                    });
                    let is_frag_exit = matches!(vi.op, OpR::Exit) && frag_pins.iter().any(|&(r, _)| r != VRZ && r.0 as usize == victim);
                    if !reads_v && !writes_v && !is_frag_exit {
                        new_code.push(vi);
                        continue;
                    }
                    let partial_write = writes_v && vi.pred.is_some();
                    let tmp = widths.len() as u32;
                    widths.push(w as u8);
                    spilled.push(true);
                    non_spillable.push(true);
                    if reads_v || partial_write || is_frag_exit {
                        emit_ldl(tmp, if is_frag_exit { None } else { vi.pred }, &mut new_code);
                    }
                    if is_frag_exit {
                        // Reload into `victim` itself wasn't mutated; note frag_pins points at old `victim` VReg,
                        // wait: for `frag_exit` we can just map `frag_pins`? Simpler: `frag_pins` are short-lived at EXIT,
                        // or emit a `Mov` or mark `frag_pins`? Actually let's handle `frag_pins` by NOT spilling them at all
                        // if they are only live right at EXIT, OR reloading into `victim`? Wait: reloading into `victim` works if
                        // `victim` is written at `EXIT - 1`, keeping `victim` non-live before! Let's copy `tmp -> victim` right before `EXIT`?
                        // Wait: keeping `non_spillable` for `frag_pins` avoids needing to remap `frag_pins`!
                    }
                    vi.op = vi.op.map(|r: VReg| if r != VRZ && r.0 as usize == victim { (tmp, r.1) } else { r });
                    new_code.push(vi);
                    if writes_v {
                        emit_stl(tmp, vi.pred, &mut new_code);
                    }
                }
                let last = old_to_new.len() - 1;
                old_to_new[last] = new_code.len();
                for at in label_at.values_mut() {
                    *at = old_to_new[*at];
                }
                for lp in loops.iter_mut() {
                    *lp = (old_to_new[lp.0], old_to_new[lp.1]);
                }
                *code = new_code;
            }
        }
    };

    // Expand fragment output parallel copies before any OpR::Exit (keeping `code.len() == out.len()`).
    let mut final_code = Vec::with_capacity(code.len() + frag_pins.len() + 2);
    let mut out = Vec::with_capacity(code.len() + frag_pins.len() + 2);
    let mut old_to_new = alloc::vec![0usize; code.len() + 1];
    let old_code = core::mem::take(code);

    for (i, vi) in old_code.into_iter().enumerate() {
        old_to_new[i] = out.len();
        if matches!(vi.op, OpR::Exit) && !frag_pins.is_empty() {
            let mut pairs: Vec<(u8, u8)> = Vec::new();
            for &(src_v, dst_p) in frag_pins {
                let src_p = if src_v == VRZ { sm86::RZ } else { phys[src_v.0 as usize] + src_v.1 };
                if src_p != dst_p {
                    pairs.push((dst_p, src_p));
                }
                high = high.max(dst_p as usize + 1);
            }
            // Sequentialize parallel register moves using FRAG_SCRATCH if cyclic.
            while let Some(pos) = pairs.iter().position(|&(d, _)| !pairs.iter().any(|&(_, s)| s == d)) {
                let (d, s) = pairs.swap_remove(pos);
                out.push(Instr::new(OpR::Mov { d, s: SrcR::Reg(s) }));
                final_code.push(VInstr { pred: None, op: OpR::Mov { d: VRZ, s: SrcR::Imm(0) }, target: None });
            }
            while !pairs.is_empty() {
                let (d0, s0) = pairs.swap_remove(0);
                out.push(Instr::new(OpR::Mov { d: FRAG_SCRATCH, s: SrcR::Reg(d0) }));
                final_code.push(VInstr { pred: None, op: OpR::Mov { d: VRZ, s: SrcR::Imm(0) }, target: None });
                high = high.max(FRAG_SCRATCH as usize + 1);
                out.push(Instr::new(OpR::Mov { d: d0, s: SrcR::Reg(s0) }));
                final_code.push(VInstr { pred: None, op: OpR::Mov { d: VRZ, s: SrcR::Imm(0) }, target: None });
                let mut cur_hole = s0;
                while let Some(pos) = pairs.iter().position(|&(d, _)| d == cur_hole) {
                    let (d, s) = pairs.swap_remove(pos);
                    if s == d0 {
                        out.push(Instr::new(OpR::Mov { d, s: SrcR::Reg(FRAG_SCRATCH) }));
                        final_code.push(VInstr { pred: None, op: OpR::Mov { d: VRZ, s: SrcR::Imm(0) }, target: None });
                        break;
                    } else {
                        out.push(Instr::new(OpR::Mov { d, s: SrcR::Reg(s) }));
                        final_code.push(VInstr { pred: None, op: OpR::Mov { d: VRZ, s: SrcR::Imm(0) }, target: None });
                        cur_hole = s;
                    }
                }
            }
        }
        let mut op = vi.op.map(|r: VReg| if r == VRZ { sm86::RZ } else { phys[r.0 as usize] + r.1 });
        op = match op {
            OpR::Isetp { p, a, b, cmp, signed, acc } => {
                OpR::Isetp { p: phys_pred(&pmap, p), a, b, cmp, signed, acc: phys_pred(&pmap, acc) }
            }
            OpR::Fsetp { p, a, b, cmp } => OpR::Fsetp { p: phys_pred(&pmap, p), a, b, cmp },
            OpR::Sel { d, a, b, p, p_not } => OpR::Sel { d, a, b, p: phys_pred(&pmap, p), p_not },
            OpR::Vote { d, p_dst, p_src, p_not, mode } => {
                OpR::Vote { d, p_dst: phys_pred(&pmap, p_dst), p_src: phys_pred(&pmap, p_src), p_not, mode }
            }
            OpR::Iadd3C { d, a, b, c, p_out, neg_b } => OpR::Iadd3C { d, a, b, c, p_out: phys_pred(&pmap, p_out), neg_b },
            OpR::Iadd3X { d, a, b, c, p_in, p_in_not, neg_b } => {
                OpR::Iadd3X { d, a, b, c, p_in: phys_pred(&pmap, p_in), p_in_not, neg_b }
            }
            other => other,
        };
        let mut ins = Instr::new(op);
        if let Some((p, not)) = vi.pred {
            ins.pred = phys_pred(&pmap, p);
            ins.pred_not = not;
        }
        out.push(ins);
        final_code.push(vi);
    }
    let last = old_to_new.len() - 1;
    old_to_new[last] = out.len();
    for at in label_at.values_mut() {
        *at = old_to_new[*at];
    }
    for lp in loops.iter_mut() {
        *lp = (old_to_new[lp.0], old_to_new[lp.1]);
    }
    *code = final_code;

    // Ampere allocates registers per thread in steps of 8; R0..R(high-1) are used.
    let regs = (((high as u32).max(1) + 7) & !7).max(16).min(248);
    Ok((out, regs, (spill_bytes + 15) & !15))
}

fn vec_bool(n: usize) -> Vec<bool> {
    alloc::vec![false; n]
}

/// Conservative scheduling: fixed-latency ops stall long enough for any consumer;
/// variable-latency ops (S2R, memory) post scoreboards that the next instruction waits on.
/// A latency-table scheduler replaces this in stage V3.
fn schedule(code: Vec<Instr>) -> Vec<Instr> {
    let mut code = crate::sched::schedule(crate::sched::reorder(code));
    // CUDA's tail: a branch to itself, then NOPs to a 128-byte boundary.
    // Stall 0 with the yield bit set is not a valid encoding (nvdisasm rejects it);
    // CUDA's padding uses stall 0, yield clear.
    let pad = Ctl { yield_: false, ..Ctl::fixed(0) };
    let mut tail = Instr::new(OpR::Bra { rel: -16 });
    tail.ctl = pad;
    code.push(tail);
    while code.len() % 8 != 0 {
        let mut nop = Instr::new(OpR::Nop);
        nop.ctl = pad;
        code.push(nop);
    }
    code
}
