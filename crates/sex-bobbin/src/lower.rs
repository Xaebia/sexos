// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SPIR-V compute shaders to Ampere instructions.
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

use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap};
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::iter::FromIterator;
use core::ops::Index;

/// Upper bound on direct-indexed SPIR-V ID table slots to prevent OOM from spoofed headers.
const MAX_DENSE_IDS: usize = 65_536;

#[inline]
fn dense_cap(bound: u32, words_len: usize) -> usize {
    (bound as usize)
        .min(words_len.saturating_mul(2).max(256))
        .min(MAX_DENSE_IDS)
}

/// Drop-in O(1) dense ID-indexed map with lazy growth and sorted `BTreeMap` overflow
/// for sparse/out-of-range IDs. Preserves ascending ID iteration order.
#[derive(Clone)]
struct DenseIdMap<V> {
    cap: usize,
    dense: Vec<Option<(u32, V)>>,
    overflow: BTreeMap<u32, V>,
}

enum DenseEntry<'a, V> {
    Dense(&'a mut Option<(u32, V)>, u32),
    Overflow(alloc::collections::btree_map::Entry<'a, u32, V>),
}

impl<'a, V: Default> DenseEntry<'a, V> {
    #[inline]
    fn or_default(self) -> &'a mut V {
        match self {
            DenseEntry::Dense(slot, id) => {
                let (_, v) = slot.get_or_insert_with(|| (id, V::default()));
                v
            }
            DenseEntry::Overflow(e) => e.or_default(),
        }
    }
}

impl<V> DenseIdMap<V> {
    #[inline]
    fn with_cap(cap: usize) -> Self {
        Self { cap, dense: Vec::new(), overflow: BTreeMap::new() }
    }

    #[inline]
    fn ensure_slot(&mut self, id: u32) -> bool {
        let idx = id as usize;
        if idx >= self.cap {
            return false;
        }
        if idx >= self.dense.len() {
            let need = idx + 1;
            let grow = need.next_power_of_two().min(self.cap).max(need);
            self.dense.resize_with(grow, || None);
        }
        true
    }

    #[inline]
    fn get(&self, id: &u32) -> Option<&V> {
        let idx = *id as usize;
        if idx < self.dense.len() {
            return self.dense[idx].as_ref().map(|(_, v)| v);
        }
        if idx >= self.cap {
            return self.overflow.get(id);
        }
        None
    }

    #[inline]
    fn contains_key(&self, id: &u32) -> bool {
        self.get(id).is_some()
    }

    #[inline]
    fn insert(&mut self, id: u32, value: V) -> Option<V> {
        if self.ensure_slot(id) {
            self.dense[id as usize].replace((id, value)).map(|(_, old)| old)
        } else {
            self.overflow.insert(id, value)
        }
    }

    #[inline]
    fn remove(&mut self, id: &u32) -> Option<V> {
        let idx = *id as usize;
        if idx < self.dense.len() {
            self.dense[idx].take().map(|(_, old)| old)
        } else if idx >= self.cap {
            self.overflow.remove(id)
        } else {
            None
        }
    }

    #[inline]
    fn entry(&mut self, id: u32) -> DenseEntry<'_, V> {
        if self.ensure_slot(id) {
            DenseEntry::Dense(&mut self.dense[id as usize], id)
        } else {
            DenseEntry::Overflow(self.overflow.entry(id))
        }
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&u32, &V)> {
        self.dense
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(k, v)| (k, v)))
            .chain(self.overflow.iter())
    }

    #[inline]
    fn values(&self) -> impl Iterator<Item = &V> {
        self.dense
            .iter()
            .filter_map(|slot| slot.as_ref().map(|(_, v)| v))
            .chain(self.overflow.values())
    }

    #[inline]
    fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.dense
            .iter_mut()
            .filter_map(|slot| slot.as_mut().map(|(_, v)| v))
            .chain(self.overflow.values_mut())
    }
}

impl Index<&u32> for DenseIdMap<u32> {
    type Output = u32;
    #[inline]
    fn index(&self, key: &u32) -> &u32 {
        static ZERO: u32 = 0;
        self.get(key).unwrap_or(&ZERO)
    }
}

/// Drop-in dense bitset for SPIR-V IDs with lazy growth and `BTreeSet` overflow.
#[derive(Clone)]
struct DenseIdSet {
    cap: usize,
    words: Vec<u64>,
    overflow: BTreeSet<u32>,
}

impl DenseIdSet {
    #[inline]
    fn with_cap(cap: usize) -> Self {
        Self { cap, words: Vec::new(), overflow: BTreeSet::new() }
    }

    #[inline]
    fn contains(&self, id: &u32) -> bool {
        let idx = *id as usize;
        if idx < self.cap {
            let w = idx >> 6;
            if w < self.words.len() {
                (self.words[w] & (1u64 << (idx & 63))) != 0
            } else {
                false
            }
        } else {
            self.overflow.contains(id)
        }
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let idx = id as usize;
        if idx < self.cap {
            let w = idx >> 6;
            if w >= self.words.len() {
                self.words.resize(w + 1, 0);
            }
            let bit = 1u64 << (idx & 63);
            let was = (self.words[w] & bit) != 0;
            self.words[w] |= bit;
            !was
        } else {
            self.overflow.insert(id)
        }
    }

    #[inline]
    fn remove(&mut self, id: &u32) -> bool {
        let idx = *id as usize;
        if idx < self.cap {
            let w = idx >> 6;
            if w < self.words.len() {
                let bit = 1u64 << (idx & 63);
                let was = (self.words[w] & bit) != 0;
                self.words[w] &= !bit;
                was
            } else {
                false
            }
        } else {
            self.overflow.remove(id)
        }
    }
}

impl FromIterator<u32> for DenseIdSet {
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut s = Self::with_cap(1024);
        for id in iter {
            s.insert(id);
        }
        s
    }
}

/// Compact bitset over virtual predicates (`0..VP_USER_MAX` plus fixed `0xfff0..=0xffff`).
struct PredReadSet {
    user: Vec<u64>,
    high: u16,
}

impl PredReadSet {
    fn new() -> Self {
        Self { user: Vec::new(), high: 0 }
    }
    #[inline]
    fn clear(&mut self) {
        self.user.fill(0);
        self.high = 0;
    }
    #[inline]
    fn set(&mut self, p: Pred) {
        if p >= VP_USER_MAX {
            self.high |= 1u16 << (p - VP_USER_MAX);
        } else {
            let idx = p as usize;
            let w = idx >> 6;
            if w >= self.user.len() {
                self.user.resize(w + 1, 0);
            }
            self.user[w] |= 1u64 << (idx & 63);
        }
    }
    #[inline]
    fn get(&self, p: Pred) -> bool {
        if p >= VP_USER_MAX {
            (self.high & (1u16 << (p - VP_USER_MAX))) != 0
        } else {
            let idx = p as usize;
            let w = idx >> 6;
            w < self.user.len() && (self.user[w] & (1u64 << (idx & 63))) != 0
        }
    }
}

/// Flat O(1) label-boundary mask for instruction positions `0..len`.
#[inline]
fn label_mask(len: usize, label_at: &DenseIdMap<usize>) -> Vec<bool> {
    let mut mask = alloc::vec![false; len];
    for &at in label_at.values() {
        if at < len {
            mask[at] = true;
        }
    }
    mask
}

/// Prefix sum over a `label_mask` so range queries `has_label(a, b)` are O(1).
#[inline]
fn label_prefix(labels: &[bool]) -> Vec<u32> {
    let mut pref = Vec::with_capacity(labels.len() + 1);
    pref.push(0);
    let mut acc = 0u32;
    for &b in labels {
        acc += b as u32;
        pref.push(acc);
    }
    pref
}

use crate::inline::{Funcs, Inliner, REGION_MERGE};
use crate::abi;
use crate::rays::{TRACE_GO, TRACE_LOAD, TRACE_STORE};
use crate::sched;

#[path = "expand.rs"]
mod expand;
#[path = "images.rs"]
mod images;
pub use images::{ImageKind, ImagePair, ImageSlot};
use crate::graphics::{self, Io, Spread, Stage, HEADER_WORDS};
use crate::sm86::{self, TRACE_IN, TRACE_OUT, Fence, Pred, H2, AtomOp, Cmp, Ctl, Instr, Mem, Mufu, OpR, Round, SrcR};
use crate::spirv::{builtin, deco, glsl, op, storage, Error, Module, EXEC_MODE_LOCAL_SIZE, GLSL_COS, GLSL_EXP, GLSL_FMA, GLSL_FMAX, GLSL_INVERSE_SQRT, GLSL_SIN, GLSL_UNPACK_HALF_2X16};

/// A virtual register: a value and which 32-bit word of it.
pub type VReg = (u32, u8);
const VRZ: VReg = (u32::MAX, 0);

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int { signed: bool, width: u32 },
    Float { width: u32 },
    Vector { n: u32 },
    Array { elem: u32 },
    Struct { members: Vec<u32> },
    Ptr { pointee: u32, class: u32 },
    /// `storage`: written with imageStore, not sampled.
    Image { dim: u32, arrayed: bool, multisampled: bool, storage: bool },
    Sampler,
    SampledImage { image: u32 },
    Other,
}

#[derive(Clone, Copy, Debug)]
enum Val {
    R(VReg),
    K(u32),
    /// A word of the root constant buffer (c[0x0][off]).
    Cb(u16),
    /// A condition: virtual predicate and whether it is negated. `P(VPT, false)` is
    /// `true`, `P(VPT, true)` is `false`.
    P(Pred, bool),
    /// A storage-buffer element: binding, element index, element size, byte offset.
    BufPtr { binding: u32, index: Opnd, stride: u32, offset: u32 },
    PushPtr { offset: u32 },
    /// A descriptor that is a 64-bit address: a tree of [`crate::rays`].
    AddrPtr { slot: u32 },
    BuiltinPtr { kind: u32 },
    /// A block of outputs (`gl_PerVertex`), whose members are variables of their own.
    OutBlock { var: u32 },
    BuiltinCompPtr { kind: u32, comp: u32 },
    /// A function-local variable (or one component of it; `ALL` for the whole).
    VarPtr { var: u32, comp: u32 },
    /// A function-local vector's component picked at run time.
    VarDyn { var: u32, index: VReg },
    /// A shared-memory array, or one 32-bit element of it (byte offset + index * 4).
    SharedArr { var: u32 },
    SharedPtr { base: u32, index: Opnd },
    /// A vector of up to four 32-bit values.
    Vec { n: u8, r: [VReg; 4] },
    /// A place in a function-local array in local memory: its type, a byte offset, and
    /// a dynamic byte offset (VRZ for none). Every element takes 4 bytes per component.
    LocalPtr { ty: u32, off: u32, dynamic: VReg },
    /// An image or sampler variable, and one loaded from it: its root-table slot.
    ImgPtr { slot: u32, dim: sm86::TexDim },
    Img { slot: u32, dim: sm86::TexDim },
    /// A texel of a storage image, for atomics (`OpImageTexelPointer`): the registers
    /// that hold its place.
    TexelPtr { slot: u32, dim: sm86::TexDim, addr: VReg },
}

const ALL: u32 = u32::MAX;

/// Predicates are virtual until allocation. SPIR-V conditions get ids from 0 and share
/// P0..P3 by live range; the ids below are fixed: P4..P6 belong to sequences the
/// compiler expands (division), which never outlive the instruction they implement.
const VP_USER_MAX: Pred = 0xfff0;
const P_DIV: Pred = 0xfffe;
const P_DIV_BIG: Pred = 0xfffd;
const P_DIV_FIX: Pred = 0xfffc;
const VPT: Pred = 0xffff;
const USER_PREDS: u8 = 7;
/// log2(e), for exp(x) = 2^(x log2 e).
const LOG2E: u32 = 0x3fb8_aa3b;
/// Fragment outputs leave in registers; these stand for their addresses.
const COLOR_OUT: u16 = 0x1000;
/// Locations 0 to 7 follow [`COLOR_OUT`].
const DEPTH_OUT: u16 = 0x1008;
/// 1 / (2 pi): MUFU.SIN and MUFU.COS take revolutions.
const INV_2PI: u32 = 0x3e22_f983;


#[derive(Clone, Copy, Debug)]
enum Opnd {
    R(VReg),
    K(u32),
}

/// The compiled program and what the driver must set up to launch it.
pub struct Kernel {
    pub code: Vec<Instr>,
    pub bytes: Vec<u8>,
    /// Registers per thread for the QMD.
    pub regs: u32,
    pub local_size: [u32; 3],
    /// Root-table buffer slots the kernel reads, sorted.
    pub bindings: Vec<u32>,
    /// Where each buffer's descriptor lives: (set, binding, root-table slot), sorted.
    /// Set 0's binding `b` is slot `b`; the other sets' buffers take the slots after
    /// set 0's highest binding, in (set, binding) order.
    pub sets: Vec<(u32, u32, u32)>,
    /// Image and sampler descriptors; their slots follow the same rule as buffers'.
    pub images: Vec<ImageSlot>,
    /// Slots that combine a separate texture with a separate sampler.
    pub pairs: Vec<ImagePair>,
    /// Bytes of push constants read.
    pub push_bytes: u32,
    /// Shared memory per workgroup, and named barriers used (0 or 1).
    pub shared_bytes: u32,
    pub barriers: u32,
    pub stage: Stage,
    /// A graphics shader's inputs and outputs, and the header that goes in front of its
    /// code. Empty and zero for compute.
    pub io: Io,
    pub header: [u32; HEADER_WORDS],
    /// Local memory per thread in bytes (register spills); the QMD's
    /// SHADER_LOCAL_MEMORY_LOW_SIZE. 0 when every value fits in registers.
    pub local_bytes: u32,
}

impl Kernel {
    /// The root-table slot of descriptor (`set`, `binding`), if the kernel reads it.
    pub fn slot(&self, set: u32, binding: u32) -> Option<u32> {
        self.sets.iter().find(|e| e.0 == set && e.1 == binding).map(|e| e.2)
    }
}

/// Compiler limits, for tests that want spills without a 254-register kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// The kernel's register count, as ptxas -maxrregcount: R0..R(max-3) hold values (the
    /// count names two past the last one used); 16 to 255.
    pub max_regs: u32,
    /// These choices instead of Bobbin's own guess. Every one gives a kernel that
    /// computes the same bits; which is fastest only the GPU can tell (Satin's `tune`).
    pub tuning: Option<Tuning>,
    /// Ray queries walk their scenes on the GPU's ray tracing cores.
    pub ray_cores: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { max_regs: 255, tuning: None, ray_cores: false }
    }
}

/// Choices that change a kernel's speed and nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Move an `if`'s loop-invariant work out of the loop too.
    pub hoist_ifs: bool,
    /// Schedule an `if`'s arms together.
    pub join_arms: bool,
    /// Leave cheap invariant work in the loop where hoisting it would cost a register.
    pub light: bool,
    /// Cycles a memory load is taken to need, when ordering instructions.
    pub load_latency: u16,
    /// Most trips of a counted loop to unroll; 0 for never.
    pub unroll: u8,
    /// An `if` with more SPIR-V instructions in its arms than this is branched over by the
    /// lanes not in it; the arms of a shorter one run as predicated code.
    pub long_if: u16,
}

impl Tuning {
    /// The choices one step away from this one: a search tries these, keeps the best and
    /// starts again from it.
    pub fn around(self) -> Vec<Tuning> {
        let mut v = alloc::vec![
            Tuning { hoist_ifs: !self.hoist_ifs, ..self },
            Tuning { join_arms: !self.join_arms, ..self },
            Tuning { light: !self.light, ..self },
        ];
        v.extend([20, 60, 300, 1000].map(|load_latency| Tuning { load_latency, ..self }));
        v.extend([0, 4, 8, 16, 32].map(|unroll| Tuning { unroll, ..self }));
        v.extend([16, 64, u16::MAX].map(|long_if| Tuning { long_if, ..self }));
        v.retain(|t| *t != self);
        v
    }
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning { hoist_ifs: true, join_arms: true, light: false, load_latency: sched::LOAD_LATENCY as u16, unroll: UNROLL_TRIPS as u8, long_if: LONG_IF }
    }
}

#[derive(Clone, Copy)]
struct VInstr {
    pred: Option<(Pred, bool)>,
    op: OpR<VReg>,
    /// For BRA and BSSY: the label whose position becomes the offset.
    target: Option<u32>,
}

#[derive(Clone, Copy, Default)]
struct Decos {
    binding: Option<u32>,
    set: Option<u32>,
    builtin: Option<u32>,
    stride: Option<u32>,
    location: Option<u32>,
    component: Option<u32>,
    /// The second color of dual-source blending has 1.
    index: Option<u32>,
    flat: bool,
    linear: bool,
}

struct Lower {
    /// Matrix types; in `tys` they are arrays of their columns.
    matrices: DenseIdSet,
    /// Bytes between the columns of a struct's matrix member.
    matrix_strides: BTreeMap<(u32, u32), u32>,
    stage: Stage,
    io: Io,
    /// A fragment shader's w, once an input needed it.
    frag_w: Option<VReg>,
    /// Output variables: address, registers' variable, words.
    outs: Vec<(u16, u32, u32)>,
    /// What the next stage reads, by attribute address, when that is known.
    next_reads: Option<Vec<u16>>,
    /// Members of an output block that are built-ins: (type, member) -> built-in.
    member_builtin: BTreeMap<(u32, u32), u32>,
    tys: DenseIdMap<Ty>,
    consts: DenseIdMap<u32>,
    decos: DenseIdMap<Decos>,
    member_offsets: BTreeMap<(u32, u32), u32>,
    vars: DenseIdMap<(u32, u32)>, // id -> (pointee type, storage class)
    vals: DenseIdMap<Val>,
    glsl: Option<u32>,
    local: [u32; 3],
    code: Vec<VInstr>,
    next_val: u32,
    widths: Vec<u8>,
    next_pred: Pred,
    pred: Option<(Pred, bool)>,
    label_pred: DenseIdMap<Option<(Pred, bool)>>,
    pending_merge: Option<u32>,
    /// Where an `if`'s arms meet with phis that no arm has written yet.
    fresh_phis: DenseIdSet,
    /// Root-table offset of each storage buffer's 64-bit base address.
    bases: BTreeMap<u32, u16>,
    builtin_cache: BTreeMap<(u32, u32), VReg>,
    push_bytes: u32,
    /// Registers of function-local variables, one per component.
    fvars: DenseIdMap<Vec<VReg>>,
    depth: u32,
    /// Workgroup (shared) arrays: id -> byte offset; and the bytes used.
    shared: DenseIdMap<u32>,
    shared_bytes: u32,
    /// Local memory per thread taken by function-local arrays (spills go above).
    local_arr_bytes: u32,
    barriers: u32,
    array_len: DenseIdMap<u32>,
    /// Code position of each label, and the loops as (first, last) code positions.
    label_at: DenseIdMap<usize>,
    loops: Vec<(usize, usize)>,
    loop_depth: u32,
    /// Open loops and regions entered under an `if`: inside them some lanes are missing.
    entered_by_some: u32,
    /// What local-variable components hold here, and under which predicate: a constant
    /// or the value last stored (straight-line code only, forgotten at every label), so
    /// a load under the same predicate needs no copy.
    known: BTreeMap<(u32, u32), (Val, Option<(Pred, bool)>)>,
    /// The shader asked for signed zeros to be kept (SignedZeroInfNanPreserve), so
    /// `x + 0.0` stays an add.
    signed_zeros: bool,
    /// Most trips of a loop to unroll.
    unroll: u32,
    long_if: usize,
    /// Ids decorated NoContraction (`precise`), and the values they became: no FMA.
    no_contract: DenseIdSet,
    precise: DenseIdSet,
    /// Values made as `r + k` (k a constant), so `buf[i + k]` can share `buf[i]`'s
    /// address and put `k * stride` in the load's displacement.
    sums: BTreeMap<VReg, (VReg, u32)>,
    /// 64-bit element addresses already made in this block, by (binding, index,
    /// stride, predicate).
    addr_cache: BTreeMap<(u32, VReg, u32, Option<(Pred, bool)>), u32>,
    /// Boolean constants, and each OpPhi's value (made by the first edge into its block).
    bconsts: DenseIdMap<bool>,
    phi_vals: DenseIdMap<Val>,
    /// Vector constants: their component ids.
    cconsts: DenseIdMap<Vec<u32>>,
    /// 64-bit integer constants: (low word, high word).
    consts64: DenseIdMap<(u32, u32)>,
    /// Buffer addresses as (adjacent register pair, displacement); see `addr_of`.
    addrs: DenseIdMap<(VReg, i32)>,
    /// Each vector type's component type.
    elem_ty: DenseIdMap<u32>,
    /// Result type of each id (from instructions whose first operand is a type).
    id_ty: DenseIdMap<u32>,
    /// Texture and sampler pairs met so far, and the next free root-table slot.
    pairs: Vec<ImagePair>,
    next_slot: u32,
    /// What the next trace stores, and where in `code` the last one is.
    trace_in: [VReg; 8],
    trace_at: Option<usize>,
}

impl Lower {
    fn val(&mut self, width: u8) -> u32 {
        let v = self.next_val;
        self.next_val += 1;
        self.widths.push(width);
        v
    }
    fn emit(&mut self, op: OpR<VReg>) {
        self.code.push(VInstr { pred: self.pred, op, target: None });
    }
    fn emit_unpredicated(&mut self, op: OpR<VReg>) {
        self.code.push(VInstr { pred: None, op, target: None });
    }
    /// Under one of the compiler's own predicates (`P_DIV..`), whatever the current `if`.
    fn emit_pred(&mut self, p: Pred, op: OpR<VReg>) {
        self.code.push(VInstr { pred: Some((p, false)), op, target: None });
    }
    fn get(&self, id: u32) -> Result<Val, Error> {
        if let Some(k) = self.consts.get(&id) {
            return Ok(Val::K(*k));
        }
        if let Some(b) = self.bconsts.get(&id) {
            return Ok(Val::P(VPT, !b));
        }
        self.vals.get(&id).copied().ok_or(Error::BadId(id))
    }
    fn reg(&mut self, v: Val) -> Result<VReg, Error> {
        match v {
            Val::R(r) => Ok(r),
            Val::K(0) => Ok(VRZ),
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
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }
    fn src(&mut self, v: Val) -> Result<SrcR<VReg>, Error> {
        match v {
            Val::R(r) => Ok(SrcR::Reg(r)),
            Val::K(k) => Ok(SrcR::Imm(k)),
            Val::Cb(off) => Ok(SrcR::Cbuf { idx: 0, off }),
            _ => Err(Error::Shape("value is not a 32-bit scalar")),
        }
    }
    /// For commutative ops: keep a register in operand A when there is one.
    fn ab(&mut self, x: Val, y: Val) -> Result<(VReg, SrcR<VReg>), Error> {
        let (x, y) = if !matches!(x, Val::R(_)) && matches!(y, Val::R(_)) { (y, x) } else { (x, y) };
        Ok((self.reg(x)?, self.src(y)?))
    }
    fn new_pred(&mut self) -> Result<Pred, Error> {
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
    /// A 32-bit scalar, or a 16-bit float (kept in a register's low half; buffers of
    /// them are read and written with LDG/STG.U16).
    fn scalar32_or_f16(&self, ty: u32) -> Result<(), Error> {
        if self.is_f16(ty) || self.narrow(ty).is_some() {
            return Ok(());
        }
        self.scalar32(ty)
    }
    /// An 8- or 16-bit integer type: (bits, signed). Such values live in a 32-bit
    /// register zero-extended (unsigned) or sign-extended (signed), as SPIR-V spells
    /// their constants.
    /// Bytes a value of this type takes in local memory: 4 per scalar component.
    fn local_size_of(&self, ty: u32) -> Result<u32, Error> {
        match self.tys.get(&ty) {
            Some(Ty::Int { width: 64, .. }) => Ok(8),
            Some(Ty::Int { .. } | Ty::Float { .. } | Ty::Bool) => Ok(4),
            Some(Ty::Vector { n }) => Ok(4 * n),
            Some(Ty::Array { elem }) => {
                let len = *self.array_len.get(&ty).ok_or(Error::Shape("local array length"))?;
                len.checked_mul(self.local_size_of(*elem)?).ok_or(Error::Shape("local array size"))
            }
            Some(Ty::Struct { members }) => {
                let mut sum = 0u32;
                for &m in members {
                    sum = sum.checked_add(self.local_size_of(m)?).ok_or(Error::Shape("local array size"))?;
                }
                Ok(sum)
            }
            _ => Err(Error::Shape("local variable of this type")),
        }
    }
    /// A constant composite's scalar words, nested composites flattened.
    fn flatten_const(&self, comps: &[u32], out: &mut Vec<u32>) -> Result<(), Error> {
        for c in comps {
            if let Some(k) = self.consts.get(c) {
                out.push(*k);
            } else if let Some(inner) = self.cconsts.get(c) {
                self.flatten_const(inner, out)?;
            } else {
                return Err(Error::Shape("constant initializer"));
            }
        }
        Ok(())
    }
    /// A 64-bit value held as a register pair: a 64-bit integer or a buffer address
    /// (PhysicalStorageBuffer pointer).
    fn is_i64(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Int { width: 64, .. }) | Some(Ty::Ptr { class: storage::PHYSICAL_STORAGE_BUFFER, .. }))
    }
    /// Whether `id` is a buffer address.
    fn is_addr(&self, id: u32) -> bool {
        self.id_ty.get(&id).is_some_and(|t| matches!(self.tys.get(t), Some(Ty::Ptr { class: storage::PHYSICAL_STORAGE_BUFFER, .. })))
    }
    /// What `id`, a pointer, points at.
    fn pointee(&self, id: u32) -> Result<u32, Error> {
        if let Some(v) = self.vars.get(&id) {
            return Ok(v.0);
        }
        match self.id_ty.get(&id).and_then(|t| self.tys.get(t)) {
            Some(Ty::Ptr { pointee, .. }) => Ok(*pointee),
            _ => Err(Error::Shape("pointer type")),
        }
    }
    /// Bytes one scalar of `ty` (a scalar or a vector) takes in a buffer.
    fn scalar_bytes(&self, ty: u32) -> u32 {
        match self.narrow(ty) {
            Some((bits, _)) => bits / 8,
            None if self.is_f16(ty) || self.elem_ty.get(&ty).is_some_and(|&e| self.is_f16(e)) => 2,
            None => 4,
        }
    }
    /// How LDG/STG move one scalar of `ty` (a scalar or a vector).
    fn mem_of(&self, ty: u32) -> Mem {
        match (self.scalar_bytes(ty), self.narrow(ty)) {
            (1, Some((_, true))) => Mem::S8,
            (1, _) => Mem::U8,
            (2, Some((_, true))) => Mem::S16,
            (2, _) => Mem::U16,
            _ => Mem::B32,
        }
    }
    /// Scalars in `ty` if a buffer load or store moves it scalar by scalar: 8-, 16- or
    /// 32-bit, alone or in a vector.
    fn scalars(&self, ty: u32) -> Result<u32, Error> {
        match self.tys.get(&ty) {
            Some(Ty::Vector { n }) if (2..=4).contains(n) => {
                self.scalar32_or_f16(*self.elem_ty.get(&ty).ok_or(Error::Shape("vector type"))?)?;
                Ok(*n)
            }
            _ => self.scalar32_or_f16(ty).map(|_| 1),
        }
    }
    /// Loads `ty` from `addr + off`, known to be `align`-byte aligned.
    fn load_mem(&mut self, ty: u32, addr: VReg, off: i32, align: u32) -> Result<Val, Error> {
        let n = self.scalars(ty)?;
        let (mem, bytes) = (self.mem_of(ty), self.scalar_bytes(ty));
        let mut r = [VRZ; 4];
        if bytes == 4 && ((n == 4 && align >= 16) || (n == 2 && align >= 8)) {
            let v = self.val(n as u8);
            self.emit(OpR::Ldg { d: (v, 0), addr, off, mem: if n == 4 { Mem::B128 } else { Mem::B64 } });
            for (k, x) in r.iter_mut().enumerate().take(n as usize) {
                *x = (v, k as u8);
            }
        } else {
            for (k, x) in r.iter_mut().enumerate().take(n as usize) {
                *x = (self.val(1), 0);
                self.emit(OpR::Ldg { d: *x, addr, off: off + k as i32 * bytes as i32, mem });
            }
        }
        Ok(if n == 1 { Val::R(r[0]) } else { Val::Vec { n: n as u8, r } })
    }
    fn store_mem(&mut self, ty: u32, v: Val, addr: VReg, off: i32) -> Result<(), Error> {
        let n = self.scalars(ty)?;
        let bytes = self.scalar_bytes(ty);
        let mem = match bytes {
            1 => Mem::U8,
            2 => Mem::U16,
            _ => Mem::B32,
        };
        for k in 0..n {
            let x = if n == 1 { v } else { Lower::comp(v, k as usize) };
            let data = self.reg(x)?;
            self.emit(OpR::Stg { addr, data, off: off + (k * bytes) as i32, mem });
        }
        Ok(())
    }
    /// Walks an access chain's indices from type `ty`: the type reached, the constant
    /// byte offset, and the dynamic part as (index, stride, index is signed).
    fn walk(&mut self, mut ty: u32, idx: &[u32]) -> Result<(u32, i64, Vec<(VReg, u32, bool)>), Error> {
        let (mut off, mut dynamic) = (0i64, Vec::new());
        for &ix in idx {
            let (elem, stride) = match self.tys.get(&ty).cloned() {
                Some(Ty::Struct { members }) => {
                    let k = *self.consts.get(&ix).ok_or(Error::Shape("struct member index"))?;
                    off += self.member_offsets.get(&(ty, k)).copied().unwrap_or(0) as i64;
                    ty = *members.get(k as usize).ok_or(Error::Shape("member"))?;
                    continue;
                }
                Some(Ty::Array { elem }) => (elem, self.decos.get(&ty).and_then(|d| d.stride).ok_or(Error::Shape("ArrayStride"))?),
                Some(Ty::Vector { .. }) => (*self.elem_ty.get(&ty).ok_or(Error::Shape("vector"))?, self.scalar_bytes(ty)),
                _ => return Err(Error::Shape("access chain into this type")),
            };
            self.step(ix, stride, &mut off, &mut dynamic)?;
            ty = elem;
        }
        Ok((ty, off, dynamic))
    }
    /// One index of `stride` bytes.
    fn step(&mut self, ix: u32, stride: u32, off: &mut i64, dynamic: &mut Vec<(VReg, u32, bool)>) -> Result<(), Error> {
        let signed = self.id_ty.get(&ix).is_some_and(|&t| self.is_signed(t));
        match self.get(ix)? {
            Val::K(k) => *off += if signed { k as i32 as i64 } else { k as i64 } * stride as i64,
            v => {
                let r = self.reg(v)?;
                dynamic.push((r, stride, signed));
            }
        }
        Ok(())
    }
    /// A buffer address as an adjacent register pair plus a byte displacement for
    /// LDG/STG (access chains with constant offsets keep them out of the pair).
    fn addr_of(&mut self, id: u32) -> Result<(VReg, i32), Error> {
        if let Some(&a) = self.addrs.get(&id) {
            return Ok(a);
        }
        let (lo, hi) = self.w64(id)?;
        if lo.0 == hi.0 && hi.1 == lo.1 + 1 {
            return Ok((lo, 0));
        }
        let v = self.val(2);
        self.emit(OpR::Mov { d: (v, 0), s: SrcR::Reg(lo) });
        self.emit(OpR::Mov { d: (v, 1), s: SrcR::Reg(hi) });
        // Not remembered: the moves may run under a predicate, and inlined or unrolled
        // code gives the id a new value.
        Ok(((v, 0), 0))
    }
    /// A 64-bit integer value's (low, high) registers.
    fn w64(&mut self, id: u32) -> Result<(VReg, VReg), Error> {
        match self.get(id)? {
            Val::Vec { n: 2, r } => Ok((r[0], r[1])),
            _ => Err(Error::Shape("64-bit integer value")),
        }
    }
    fn type_of(&self, id: u32) -> Result<u32, Error> {
        self.id_ty.get(&id).copied().ok_or(Error::Shape("operand type"))
    }
    fn narrow(&self, ty: u32) -> Option<(u32, bool)> {
        let ty = match self.tys.get(&ty) {
            Some(Ty::Vector { .. }) => *self.elem_ty.get(&ty)?,
            _ => ty,
        };
        match self.tys.get(&ty) {
            Some(Ty::Int { width, signed }) if *width == 8 || *width == 16 => Some((*width, *signed)),
            _ => None,
        }
    }
    /// `x` cut to its low `bits` and zero- or sign-extended back to 32.
    fn extend(&mut self, x: Val, bits: u32, signed: bool) -> Result<Val, Error> {
        if let Val::Vec { n, r } = x {
            let mut out = [VRZ; 4];
            for k in 0..n as usize {
                let e = self.extend(Val::R(r[k]), bits, signed)?;
                out[k] = self.reg(e)?;
            }
            return Ok(Val::Vec { n, r: out });
        }
        if let Val::K(k) = x {
            let sh = 32 - bits;
            return Ok(Val::K(if signed { ((k << sh) as i32 >> sh) as u32 } else { k & ((1u32 << bits) - 1) }));
        }
        let a = self.reg(x)?;
        let d = (self.val(1), 0);
        if signed {
            let t = (self.val(1), 0);
            self.emit(OpR::Shf { d: t, a, s: SrcR::Imm(32 - bits), right: false, signed: false });
            self.emit(OpR::Shf { d, a: t, s: SrcR::Imm(32 - bits), right: true, signed: true });
        } else {
            self.emit(OpR::Lop3 { d, a, b: SrcR::Imm((1u32 << bits) - 1), c: VRZ, lut: 0xc0 });
        }
        Ok(Val::R(d))
    }
    /// `d = op(a, b(, c))` on halves in the low 16 bits (HADD2/HMUL2/HFMA2 with every
    /// source's low half broadcast, as ptxas does for scalar `.f16`).
    fn half_op(&mut self, op: H2, a: Val, b: Val, c: Option<Val>) -> Result<Val, Error> {
        let (a, b) = (self.reg(a)?, self.reg(b)?);
        let c = match c {
            Some(c) => self.reg(c)?,
            None => a,
        };
        let d = (self.val(1), 0);
        self.emit(OpR::Hop2 { d, a, b, c, op, sw: [sm86::H0_H0; 3] });
        Ok(Val::R(d))
    }
    fn half_neg(&mut self, x: Val) -> Result<Val, Error> {
        if let Val::K(k) = x {
            return Ok(Val::K(k ^ 0x8000));
        }
        let r = self.reg(x)?;
        let d = (self.val(1), 0);
        self.emit(OpR::Lop3 { d, a: r, b: SrcR::Imm(0x8000), c: VRZ, lut: 0x3c });
        Ok(Val::R(d))
    }
    fn is_signed(&self, ty: u32) -> bool {
        matches!(self.tys.get(&ty), Some(Ty::Int { signed: true, .. }))
    }
    fn scalar32(&self, ty: u32) -> Result<(), Error> {
        match self.tys.get(&ty) {
            Some(Ty::Int { width: 32, .. }) | Some(Ty::Float { width: 32 }) => Ok(()),
            _ => Err(Error::Shape("only 32-bit scalars in buffers (stage V1)")),
        }
    }

    fn load_var(&mut self, var: u32, comp: u32) -> Result<Val, Error> {
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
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
            // Unpredicated: the copy is fresh and read only under this predicate, and
            // copy propagation then removes it even inside a loop.
            self.emit_unpredicated(OpR::Mov { d, s: SrcR::Reg(src) });
            out[k] = d;
        }
        Ok(if pick.len() == 1 { Val::R(out[0]) } else { Val::Vec { n: pick.len() as u8, r: out } })
    }

    /// Stores run under the current predicate: lanes outside an `if` keep the old value.
    fn store_var(&mut self, var: u32, comp: u32, v: Val) -> Result<(), Error> {
        let regs = self.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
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

    /// u32 to f32, correctly rounded, without a conversion unit: each 16-bit half becomes
    /// exact through the 2^23 magic number, and one FFMA (hi * 65536 + lo) rounds once.
    fn u32_to_f32(&mut self, v: Val) -> Result<Val, Error> {
        if let Val::K(k) = v {
            return Ok(Val::K((k as f32).to_bits()));
        }
        let s = self.reg(v)?;
        let d = (self.val(1), 0);
        self.emit(OpR::I2fp { d, s, signed: false });
        Ok(Val::R(d))
    }

    /// How far a memory scope reaches. CrossDevice is past what Vulkan's own shaders may
    /// ask for; Satin's request ring uses it to talk to the CPU.
    fn fence_scope(&self, scope: u32) -> Fence {
        match self.consts.get(&scope) {
            Some(0) => Fence::System,
            Some(2..=4) => Fence::Workgroup,
            _ => Fence::Gpu,
        }
    }
    /// A memory fence, as ptxas writes `fence.acq_rel`.
    fn fence(&mut self, scope: Fence) {
        self.emit(OpR::Membar { scope });
        if scope != Fence::Workgroup {
            self.emit(OpR::Errbar);
            self.emit(OpR::CctlIvall);
        }
    }
    fn builtin_comp(&mut self, kind: u32, comp: u32) -> Result<Val, Error> {
        if comp > 2 {
            return Err(Error::Shape("built-in component"));
        }
        if let Some(r) = self.builtin_cache.get(&(kind, comp)) {
            return Ok(Val::R(*r));
        }
        let v = match kind {
            builtin::LOCAL_INVOCATION_ID | builtin::WORKGROUP_ID => {
                let sr = if kind == builtin::LOCAL_INVOCATION_ID { sm86::SR_TID_X } else { sm86::SR_CTAID_X };
                let d = (self.val(1), 0);
                self.emit(OpR::S2r { d, sr: sr + comp as u8 });
                d
            }
            builtin::GLOBAL_INVOCATION_ID => {
                let t = (self.val(1), 0);
                self.emit(OpR::S2r { d: t, sr: sm86::SR_TID_X + comp as u8 });
                let g = (self.val(1), 0);
                self.emit(OpR::S2r { d: g, sr: sm86::SR_CTAID_X + comp as u8 });
                let d = (self.val(1), 0);
                self.emit(OpR::Imad { d, a: g, b: SrcR::Imm(self.local[comp as usize]), c: t, signed: true });
                d
            }
            builtin::NUM_WORKGROUPS => return Ok(Val::Cb(abi::NUM_GROUPS + 4 * comp as u16)),
            builtin::SUBGROUP_LOCAL_INVOCATION_ID => {
                let d = (self.val(1), 0);
                self.emit(OpR::S2r { d, sr: sm86::SR_LANEID });
                d
            }
            // x + size.x * (y + size.y * z), skipping the sides that are 1 long.
            builtin::LOCAL_INVOCATION_INDEX => {
                let (mut at, local) = (Val::K(0), self.local);
                for side in (0..3u32).rev().filter(|&s| local[s as usize] > 1) {
                    let id = self.builtin_comp(builtin::LOCAL_INVOCATION_ID, side)?;
                    at = if matches!(at, Val::K(_)) {
                        id
                    } else {
                        let (a, c, d) = (self.reg(at)?, self.reg(id)?, (self.val(1), 0));
                        self.emit(OpR::Imad { d, a, b: SrcR::Imm(local[side as usize]), c, signed: false });
                        Val::R(d)
                    };
                }
                match at {
                    Val::R(d) => d,
                    v => return Ok(v),
                }
            }
            builtin::SUBGROUP_SIZE => return Ok(Val::K(32)),
            builtin::NUM_SUBGROUPS => return Ok(Val::K(self.local.iter().product::<u32>().div_ceil(32))),
            // Warps take the workgroup's threads 32 at a time, in index order.
            builtin::SUBGROUP_ID => {
                let index = self.builtin_comp(builtin::LOCAL_INVOCATION_INDEX, 0)?;
                let (a, d) = (self.reg(index)?, (self.val(1), 0));
                self.emit(OpR::Shf { d, a, s: SrcR::Imm(5), right: true, signed: false });
                d
            }
            _ => return Err(Error::Shape("unsupported built-in")),
        };
        // A value made inside a loop or an `if` may not exist on every path after it.
        if self.pred.is_none() && self.loop_depth == 0 {
            self.builtin_cache.insert((kind, comp), v);
        }
        Ok(Val::R(v))
    }

    /// A shared-memory element: register and displacement for LDS/STS.
    fn shared_address(&mut self, base: u32, index: Opnd) -> (VReg, i32) {
        match index {
            Opnd::K(k) => (VRZ, (base + 4 * k) as i32),
            Opnd::R(r) => {
                let a = (self.val(1), 0);
                self.emit(OpR::Imad { d: a, a: r, b: SrcR::Imm(4), c: VRZ, signed: true });
                (a, base as i32)
            }
        }
    }

    /// The 64-bit address of a storage-buffer element.
    fn address(&mut self, binding: u32, index: Opnd, stride: u32, offset: u32) -> Result<(VReg, i32), Error> {
        let cb = *self.bases.get(&binding).ok_or(Error::Shape("buffer base"))?;
        // LDG/STG carry a signed 24-bit displacement; larger member offsets are refused
        // rather than silently truncated (folding them into the address is stage V2).
        if offset >= 1 << 23 {
            return Err(Error::Shape("buffer member offset of 8 MiB or more (stage V2)"));
        }
        match index {
            Opnd::K(k) => {
                let off = (k as u64) * stride as u64 + offset as u64;
                if off < (1 << 23) {
                    // The base itself: 0 * 0 + c[base].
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

    /// A SPIR-V boolean as a condition.
    fn cond(&self, id: u32) -> Result<Cond, Error> {
        match self.get(id)? {
            Val::P(p, n) => Ok((p, n)),
            _ => Err(Error::Shape("condition")),
        }
    }

    /// `f(a, b, c)` over three conditions as one PLOP3, folded when all are constant.
    /// Unpredicated: the result is a new condition, so lanes outside an `if` may hold
    /// anything (no reader there looks at it).
    fn plop(&mut self, a: Cond, b: Cond, c: Cond, f: impl Fn(bool, bool, bool) -> bool) -> Result<Cond, Error> {
        let k = |x: Cond| (x.0 == VPT).then_some(!x.1);
        if let (Some(x), Some(y), Some(z)) = (k(a), k(b), k(c)) {
            return Ok((VPT, !f(x, y, z)));
        }
        let mut lut = 0u8;
        for i in 0..8 {
            if f(i >> 2 & 1 == 1, i >> 1 & 1 == 1, i & 1 == 1) {
                lut |= 1 << i;
            }
        }
        let p = self.new_pred()?;
        self.emit_unpredicated(OpR::Plop3 { p, a, b, c, lut });
        Ok((p, false))
    }

    /// `x && y`, where `x` is the current `if` (none: always).
    fn and(&mut self, x: Option<Cond>, y: Cond) -> Result<Cond, Error> {
        match x {
            None => Ok(y),
            Some(x) if y == TRUE => Ok(x),
            Some(x) => self.plop(x, y, TRUE, |a, b, _| a && b),
        }
    }

    /// Under a given condition, whatever the current `if`.
    fn emit_if(&mut self, c: Option<Cond>, op: OpR<VReg>) {
        self.code.push(VInstr { pred: c, op, target: None });
    }

    /// One component of a value: vector components, or the scalar itself.
    fn comp(v: Val, k: usize) -> Val {
        match v {
            Val::Vec { r, .. } if r[k] == VRZ => Val::K(0),
            Val::Vec { r, .. } => Val::R(r[k]),
            other => other,
        }
    }

    /// Applies `f` to each component when either operand is a vector.
    fn lanes(&mut self, x: Val, y: Val, mut f: impl FnMut(&mut Lower, Val, Val) -> Result<Val, Error>) -> Result<Val, Error> {
        let n = match (x, y) {
            (Val::Vec { n, .. }, _) | (_, Val::Vec { n, .. }) => n,
            _ => return f(self, x, y),
        };
        let mut r = [VRZ; 4];
        for k in 0..n as usize {
            let v = f(self, Self::comp(x, k), Self::comp(y, k))?;
            r[k] = self.reg(v)?;
        }
        Ok(Val::Vec { n, r })
    }

    /// The register(s) or condition an OpPhi's result lives in, made on first use.
    fn phi_val(&mut self, id: u32, ty: u32) -> Result<Val, Error> {
        if let Some(v) = self.phi_vals.get(&id) {
            return Ok(*v);
        }
        let v = match self.tys.get(&ty).cloned() {
            Some(Ty::Bool) => Val::P(self.new_pred()?, false),
            Some(Ty::Vector { n }) if (1..=4).contains(&n) => {
                let mut r = [VRZ; 4];
                for x in r.iter_mut().take(n as usize) {
                    *x = (self.val(1), 0);
                }
                Val::Vec { n: n as u8, r }
            }
            Some(Ty::Int { width: 8 | 16 | 32, .. } | Ty::Float { width: 16 | 32 }) => Val::R((self.val(1), 0)),
            Some(Ty::Int { width: 64, .. }) => Val::Vec { n: 2, r: [(self.val(1), 0), (self.val(1), 0), VRZ, VRZ] },
            _ => return Err(Error::Shape("OpPhi of this type")),
        };
        self.phi_vals.insert(id, v);
        Ok(v)
    }

    /// Control leaving block `from` for block `to` (lanes where `c` holds): the phis of
    /// `to` take their values from `from`, as a parallel copy (all read, then all written).
    fn edge(&mut self, phis: &Phis, from: u32, to: u32, c: Option<Cond>) -> Result<(), Error> {
        let Some(list) = phis.get(&to) else { return Ok(()) };
        // The first arm writes for all lanes: the others' own arms are still to come.
        let c = if self.fresh_phis.remove(&to) { None } else { c };
        let mut tmps = Vec::with_capacity(list.len());
        for (res, ty, inc) in list {
            let Some(&(v, _)) = inc.iter().find(|x| x.1 == from) else {
                return Err(Error::Shape("OpPhi without this predecessor"));
            };
            let t = match self.get(v)? {
                Val::P(p, n) => {
                    let c = self.plop((p, n), TRUE, TRUE, |a, _, _| a)?;
                    Val::P(c.0, c.1)
                }
                Val::Vec { n, r } => {
                    let mut o = [VRZ; 4];
                    for k in 0..n as usize {
                        o[k] = (self.val(1), 0);
                        self.emit_unpredicated(OpR::Mov { d: o[k], s: SrcR::Reg(r[k]) });
                    }
                    Val::Vec { n, r: o }
                }
                other => {
                    let s = self.src(other)?;
                    let d = (self.val(1), 0);
                    self.emit_unpredicated(OpR::Mov { d, s });
                    Val::R(d)
                }
            };
            tmps.push((*res, *ty, t));
        }
        for (res, ty, t) in tmps {
            match (self.phi_val(res, ty)?, t) {
                (Val::P(p, _), Val::P(a, n)) => self.emit_if(c, OpR::Plop3 { p, a: (a, n), b: TRUE, c: TRUE, lut: 0xf0 }),
                (Val::Vec { n, r }, Val::Vec { r: s, .. }) => {
                    for k in 0..n as usize {
                        self.emit_if(c, OpR::Mov { d: r[k], s: SrcR::Reg(s[k]) });
                    }
                }
                (Val::R(d), Val::R(s)) => self.emit_if(c, OpR::Mov { d, s: SrcR::Reg(s) }),
                _ => return Err(Error::Shape("OpPhi operand types")),
            }
        }
        Ok(())
    }
}

/// A condition: virtual predicate, negated.
type Cond = (Pred, bool);
const TRUE: Cond = (VPT, false);
/// Each block's OpPhis: (result id, type, [(value, predecessor block)]).
type Phis = BTreeMap<u32, Vec<(u32, u32, Vec<(u32, u32)>)>>;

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

fn binop_int(l: &mut Lower, opc: u16, ty: u32, x: Val, y: Val) -> Result<Val, Error> {
    if let (Val::K(a), Val::K(b)) = (x, y) {
        if let Some(k) = fold_int(opc, a, b) {
            return Ok(Val::K(k));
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
    // and `buf[base + 5 + i]` share one address and differ in displacement. The
    // inner sum is a new value; the outer add is still made for other readers.
    if let (op::I_ADD, Val::R(a), Val::R(b)) = (opc, x, y) {
        let (a, b) = if l.sums.contains_key(&a) { (a, b) } else { (b, a) };
        if let Some(&(root, k)) = l.sums.get(&a) {
            if root != VRZ && k != 0 {
                let inner = binop_int(l, op::I_ADD, ty, Val::R(root), Val::R(b))?;
                return binop_int(l, op::I_ADD, ty, inner, Val::K(k));
            }
        }
    }
    let d = (l.val(1), 0);
    if let (Val::R(r), Val::K(k), op::I_ADD | op::I_SUB) = (x, y, opc) {
        let k = if opc == op::I_SUB { k.wrapping_neg() } else { k };
        let (root, k0) = l.sums.get(&r).copied().unwrap_or((r, 0));
        l.sums.insert(d, (root, k0.wrapping_add(k)));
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
            let a = l.reg(x)?;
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
    let _ = ty;
    Ok(Val::R(d))
}

/// Unsigned `n / d` and `n % d`, with no divide unit: 32 restoring steps over the
/// pair (r, q), q starting as n and shifting the quotient in from the right. A divisor
/// of 2^31 or more would overflow `2r + bit`, so that case (quotient 0 or 1) is fixed
/// up after the loop. Division by zero gives 0xffffffff, which Vulkan leaves undefined.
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

const DECO_NO_CONTRACTION: u32 = 42;

/// SPIR-V's SignedZeroInfNanPreserve execution mode.
const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;

fn binop_float(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    // x + 0, x - 0 and x * 1 are x: Vulkan keeps the sign of zero only when the shader
    // asks for it (a running sum starting at 0.0 then needs no add).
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
        op::F_ORD_GREATER_THAN => (Cmp::Gt, false, true),
        op::F_ORD_EQUAL => (Cmp::Eq, false, true),
        op::F_ORD_NOT_EQUAL => (Cmp::Ne, false, true),
        op::F_ORD_LESS_THAN_EQUAL => (Cmp::Le, false, true),
        op::F_ORD_GREATER_THAN_EQUAL => (Cmp::Ge, false, true),
        op::F_UNORD_EQUAL => (Cmp::Equ, false, true),
        op::F_UNORD_NOT_EQUAL => (Cmp::Neu, false, true),
        op::F_UNORD_LESS_THAN => (Cmp::Ltu, false, true),
        op::F_UNORD_LESS_THAN_EQUAL => (Cmp::Leu, false, true),
        op::F_UNORD_GREATER_THAN => (Cmp::Gtu, false, true),
        op::F_UNORD_GREATER_THAN_EQUAL => (Cmp::Geu, false, true),
        _ => return Err(Error::Unsupported(opc)),
    };
    // Integers compared as constants fold (the shader's own arithmetic, done here).
    if let (false, Val::K(a), Val::K(b)) = (float, x, y) {
        let o = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
        use core::cmp::Ordering::*;
        let v = match cmp {
            Cmp::Lt => o == Less,
            Cmp::Le => o != Greater,
            Cmp::Gt => o == Greater,
            Cmp::Ge => o != Less,
            Cmp::Eq => o == Equal,
            _ => o != Equal,
        };
        return Ok(Val::P(VPT, !v));
    }
    // A constant first operand: swap, mirroring the comparison.
    let (x, y, cmp) = if matches!(x, Val::K(_) | Val::Cb(_)) && matches!(y, Val::R(_)) {
        let m = match cmp {
            Cmp::Lt => Cmp::Gt,
            Cmp::Gt => Cmp::Lt,
            Cmp::Le => Cmp::Ge,
            Cmp::Ge => Cmp::Le,
            Cmp::Ltu => Cmp::Gtu,
            Cmp::Gtu => Cmp::Ltu,
            Cmp::Leu => Cmp::Geu,
            Cmp::Geu => Cmp::Leu,
            c => c,
        };
        (y, x, m)
    } else {
        (x, y, cmp)
    };
    let p = l.new_pred()?;
    let a = l.reg(x)?;
    let b = l.src(y)?;
    if float {
        l.emit(OpR::Fsetp { p, a, b, cmp });
    } else {
        l.emit(OpR::Isetp { p, a, b, cmp, signed, acc: VPT });
    }
    Ok(Val::P(p, false))
}

pub fn compile(words: &[u32]) -> Result<Kernel, Error> {
    compile_with(words, &Options::default())
}

/// [`compile`] under explicit limits.
pub fn compile_with(words: &[u32], opts: &Options) -> Result<Kernel, Error> {
    compile_module(words, opts, None)
}

/// A vertex or fragment shader by itself; see [`crate::graphics`].
pub fn compile_graphics(words: &[u32], opts: &Options) -> Result<Kernel, Error> {
    compile_stage(words, opts, Some(None))
}

/// The two shaders of a pipeline. The vertex shader leaves out what the fragment shader
/// does not read, and everything that shader reads must be there.
pub fn compile_pair(vertex: &[u32], fragment: &[u32], opts: &Options) -> Result<(Kernel, Kernel), Error> {
    let f = compile_stage(fragment, opts, Some(None))?;
    let reads: Vec<u16> = f.io.inputs.iter().map(|i| i.0).collect();
    let v = compile_stage(vertex, opts, Some(Some(&reads)))?;
    if (v.stage, f.stage) != (Stage::Vertex, Stage::Fragment) {
        return Err(Error::Shape("a pipeline takes a vertex and a fragment shader"));
    }
    if reads.iter().any(|a| graphics::is_generic(*a) && !v.io.outputs.contains(a)) {
        return Err(Error::Shape("the fragment shader reads what the vertex shader does not write"));
    }
    Ok((v, f))
}

fn compile_stage(words: &[u32], opts: &Options, linked: Option<Option<&[u16]>>) -> Result<Kernel, Error> {
    let k = compile_module(words, opts, linked)?;
    if k.stage == Stage::Compute {
        return Err(Error::Shape("a compute shader where a graphics one belongs"));
    }
    Ok(k)
}

/// `linked` is set for graphics shaders; inside, the inputs of the next stage, if known.
fn compile_module(words: &[u32], opts: &Options, linked: Option<Option<&[u16]>>) -> Result<Kernel, Error> {
    let graphics = linked.is_some();
    // The count names two registers past the last one used (see `allocate`).
    let limit = opts.max_regs.clamp(16, 255) as usize - 2;
    let load_latency = opts.tuning.map_or(sched::LOAD_LATENCY, |t| t.load_latency as u32);
    let named = crate::rays::cores(words)?;
    let words = named.as_deref().unwrap_or(words);
    let without_rays = crate::rays::link(words, opts.ray_cores)?;
    let src_words = without_rays.as_deref().unwrap_or(words);
    let m = Module::parse(src_words)?;
    // Guard against huge spoofed `bound` overflowing `Inliner::next_id` arithmetic.
    if m.bound > 0xffff_0000 {
        return Err(Error::BadId(m.bound));
    }
    let cap = dense_cap(m.bound, src_words.len());
    let mut l = Lower {
        matrices: DenseIdSet::with_cap(cap),
        matrix_strides: BTreeMap::new(),
        stage: Stage::Compute,
        io: Io::default(),
        frag_w: None,
        outs: Vec::new(),
        next_reads: linked.flatten().map(<[u16]>::to_vec),
        member_builtin: BTreeMap::new(),
        tys: DenseIdMap::with_cap(cap),
        consts: DenseIdMap::with_cap(cap),
        decos: DenseIdMap::with_cap(cap),
        member_offsets: BTreeMap::new(),
        vars: DenseIdMap::with_cap(cap),
        vals: DenseIdMap::with_cap(cap),
        glsl: None,
        local: [1, 1, 1],
        code: Vec::with_capacity(src_words.len()),
        next_val: 0,
        widths: Vec::with_capacity(src_words.len()),
        next_pred: 0,
        pred: None,
        label_pred: DenseIdMap::with_cap(cap),
        pending_merge: None,
        fresh_phis: DenseIdSet::with_cap(cap),
        shared: DenseIdMap::with_cap(cap),
        shared_bytes: 0,
        local_arr_bytes: 0,
        barriers: 0,
        array_len: DenseIdMap::with_cap(cap),
        label_at: DenseIdMap::with_cap(cap),
        loops: Vec::new(),
        loop_depth: 0,
        entered_by_some: 0,
        bases: BTreeMap::new(),
        builtin_cache: BTreeMap::new(),
        push_bytes: 0,
        fvars: DenseIdMap::with_cap(cap),
        depth: 0,
        known: BTreeMap::new(),
        signed_zeros: false,
        unroll: opts.tuning.map_or(UNROLL_TRIPS, |t| t.unroll as u32),
        long_if: opts.tuning.map_or(LONG_IF, |t| t.long_if) as usize,
        no_contract: DenseIdSet::with_cap(cap),
        precise: DenseIdSet::with_cap(cap),
        sums: BTreeMap::new(),
        addr_cache: BTreeMap::new(),
        bconsts: DenseIdMap::with_cap(cap),
        phi_vals: DenseIdMap::with_cap(cap),
        cconsts: DenseIdMap::with_cap(cap),
        consts64: DenseIdMap::with_cap(cap),
        addrs: DenseIdMap::with_cap(cap),
        elem_ty: DenseIdMap::with_cap(cap),
        id_ty: DenseIdMap::with_cap(cap),
        pairs: Vec::new(),
        next_slot: 0,
        trace_in: [VRZ; 8],
        trace_at: None,
    };
    let mut entry = None;
    let mut in_fn = false;
    let mut funcs: Funcs = BTreeMap::new();
    let mut cur = 0u32;

    let mut nulls = Vec::new();
    // Module variables: the entry function's locals.
    let mut private: Vec<(u16, Vec<u32>)> = Vec::new();

    // Pass 1: everything outside the function body.
    for i in m.insts() {
        let a = i.args;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        let typed = matches!(i.op, op::CONSTANT | op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::CONSTANT_NULL | op::CONSTANT_COMPOSITE | op::VARIABLE | op::UNDEF);
        if let (true, Some(&t), Some(&id)) = (typed && !in_fn, a.first(), a.get(1)) {
            l.id_ty.insert(id, t);
        }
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
                if let (Some(stage), None) = (Stage::of(arg(0)?), entry) {
                    if stage != Stage::Compute && !graphics {
                        continue;
                    }
                    l.stage = stage;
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
                let id = arg(0)?;
                if crate::spirv::string_words("GLSL.std.450").as_slice() == &a[1..] {
                    l.glsl = Some(id);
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
                    deco::COMPONENT => d.component = Some(arg(2)?),
                    deco::INDEX => d.index = Some(arg(2)?),
                    deco::FLAT => d.flat = true,
                    deco::NO_PERSPECTIVE => d.linear = true,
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
                if arg(2)? == deco::MATRIX_STRIDE {
                    l.matrix_strides.insert((arg(0)?, arg(1)?), arg(3)?);
                }
                if arg(2)? == deco::ROW_MAJOR {
                    return Err(Error::Shape("row_major matrix"));
                }
                if arg(2)? == deco::BUILT_IN {
                    l.member_builtin.insert((arg(0)?, arg(1)?), arg(3)?);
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
                l.tys.insert(arg(0)?, Ty::Vector { n: arg(2)? });
                l.elem_ty.insert(arg(0)?, arg(1)?);
            }
            op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY => {
                l.tys.insert(arg(0)?, Ty::Array { elem: arg(1)? });
                if i.op == op::TYPE_ARRAY {
                    let n = *l.consts.get(&arg(2)?).ok_or(Error::Shape("array length"))?;
                    l.array_len.insert(arg(0)?, n);
                }
            }
            op::TYPE_MATRIX => {
                l.tys.insert(arg(0)?, Ty::Array { elem: arg(1)? });
                l.array_len.insert(arg(0)?, arg(2)?);
                l.matrices.insert(arg(0)?);
            }
            op::TYPE_STRUCT => {
                let sid = arg(0)?;
                for (k, &m) in a[1..].iter().enumerate() {
                    let Some(&stride) = l.matrix_strides.get(&(sid, k as u32)) else { continue };
                    let mut t = m;
                    while let (false, Some(Ty::Array { elem })) = (l.matrices.contains(&t), l.tys.get(&t)) {
                        t = *elem;
                    }
                    // The column stride belongs to the type here.
                    if l.decos.entry(t).or_default().stride.replace(stride).is_some_and(|s| s != stride) {
                        return Err(Error::Shape("one matrix type with two strides"));
                    }
                }
                l.tys.insert(sid, Ty::Struct { members: a[1..].to_vec() });
            }
            op::TYPE_POINTER => {
                l.tys.insert(arg(0)?, Ty::Ptr { pointee: arg(2)?, class: arg(1)? });
            }
            op::TYPE_IMAGE => {
                l.tys.insert(arg(0)?, Ty::Image { dim: arg(2)?, arrayed: arg(4)? != 0, multisampled: arg(5)? != 0, storage: arg(6)? == 2 });
            }
            op::TYPE_SAMPLER => {
                l.tys.insert(arg(0)?, Ty::Sampler);
            }
            op::TYPE_SAMPLED_IMAGE => {
                l.tys.insert(arg(0)?, Ty::SampledImage { image: arg(1)? });
            }
            op::TYPE_FUNCTION => {
                l.tys.insert(arg(0)?, Ty::Other);
            }
            op::CONSTANT if l.is_i64(arg(0)?) => {
                l.consts64.insert(arg(1)?, (arg(2)?, a.get(3).copied().unwrap_or(0)));
            }
            op::CONSTANT => {
                l.consts.insert(arg(1)?, arg(2)?);
            }
            op::CONSTANT_TRUE | op::CONSTANT_FALSE => {
                l.bconsts.insert(arg(1)?, i.op == op::CONSTANT_TRUE);
            }
            op::CONSTANT_NULL => match l.tys.get(&arg(0)?) {
                Some(Ty::Bool) => {
                    l.bconsts.insert(arg(1)?, false);
                }
                Some(Ty::Int { width: 64, .. }) => {
                    l.consts64.insert(arg(1)?, (0, 0));
                }
                Some(Ty::Int { .. } | Ty::Float { .. }) => {
                    l.consts.insert(arg(1)?, 0);
                }
                Some(Ty::Vector { .. } | Ty::Array { .. } | Ty::Struct { .. }) => nulls.push((arg(1)?, arg(0)?)),
                _ => return Err(Error::Shape("OpConstantNull of this type")),
            },
            op::CONSTANT_COMPOSITE => {
                let id = arg(1)?;
                l.cconsts.insert(id, a[2..].to_vec());
            }
            op::VARIABLE => {
                let ty = arg(0)?;
                let id = arg(1)?;
                let class = arg(2)?;
                let pointee = match l.tys.get(&ty) {
                    Some(Ty::Ptr { pointee, .. }) => *pointee,
                    _ => return Err(Error::Shape("variable type")),
                };
                if class == storage::PRIVATE {
                    let mut v = a.to_vec();
                    v[2] = storage::FUNCTION;
                    private.push((op::VARIABLE, v));
                    continue;
                }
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

    // Variables become pointer values; buffer base addresses load once up front.
    let mut bindings = Vec::new();
    let vars: Vec<(u32, (u32, u32))> = l.vars.iter().map(|(k, v)| (*k, *v)).collect();
    // Descriptor sets: set 0 keeps slot = binding (the stage V1 ABI); the other sets
    // follow it in (set, binding) order.
    let mut sets: Vec<(u32, u32, u32)> = Vec::new();
    for (id, (_, class)) in &vars {
        if matches!(*class, storage::STORAGE_BUFFER | storage::UNIFORM | storage::UNIFORM_CONSTANT) {
            let d = l.decos.get(id);
            let binding = d.and_then(|d| d.binding).ok_or(Error::Shape("buffer without binding"))?;
            sets.push((d.and_then(|d| d.set).unwrap_or(0), binding, 0));
        }
    }
    sets.sort_unstable();
    sets.dedup_by_key(|e| (e.0, e.1));
    let mut next = sets.iter().filter(|e| e.0 == 0).map(|e| e.1 + 1).max().unwrap_or(0);
    for e in sets.iter_mut() {
        if e.0 == 0 {
            e.2 = e.1;
        } else {
            e.2 = next;
            next += 1;
        }
    }
    l.next_slot = next;
    let mut images: Vec<ImageSlot> = Vec::new();
    for (id, (pointee, class)) in vars {
        let d = l.decos.get(&id);
        match class {
            storage::STORAGE_BUFFER | storage::UNIFORM => {
                let (set, b) = (d.and_then(|d| d.set).unwrap_or(0), d.and_then(|d| d.binding).unwrap_or(0));
                // From here on `binding` names the root-table slot.
                let binding = sets.iter().find(|e| e.0 == set && e.1 == b).map(|e| e.2).ok_or(Error::Shape("buffer without binding"))?;
                if binding >= abi::MAX_BINDINGS {
                    return Err(Error::Shape("more than 32 buffers across descriptor sets"));
                }
                if bindings.contains(&binding) {
                    return Err(Error::Shape("two buffers share one descriptor binding"));
                }
                // The base stays in the root table: each address reads it as an
                // IMAD.WIDE constant operand, so no register pair holds it all kernel.
                l.bases.insert(binding, abi::BUFFERS + 8 * binding as u16);
                bindings.push(binding);
                l.vals.insert(id, Val::BufPtr { binding, index: Opnd::K(0), stride: 0, offset: 0 });
                let _ = pointee;
            }
            storage::UNIFORM_CONSTANT => {
                let (set, binding) = (d.and_then(|d| d.set).unwrap_or(0), d.and_then(|d| d.binding).unwrap_or(0));
                let slot = sets.iter().find(|e| e.0 == set && e.1 == binding).map(|e| e.2).ok_or(Error::Shape("image without binding"))?;
                if slot >= abi::MAX_BINDINGS {
                    return Err(Error::Shape("more than 32 descriptors"));
                }
                if images.iter().any(|i| i.slot == slot) {
                    return Err(Error::Shape("two images share one descriptor binding"));
                }
                if l.is_i64(pointee) {
                    if bindings.contains(&slot) {
                        return Err(Error::Shape("two buffers share one descriptor binding"));
                    }
                    bindings.push(slot);
                    l.vals.insert(id, Val::AddrPtr { slot });
                    continue;
                }
                let (kind, dim) = images::kind_of(&l, pointee)?;
                let seen = if kind == ImageKind::Storage && dim.cube() { sm86::TexDim::D2Array } else { dim };
                images.push(ImageSlot { set, binding, slot, kind, dim: seen });
                l.vals.insert(id, Val::ImgPtr { slot, dim });
            }
            storage::PUSH_CONSTANT => {
                l.vals.insert(id, Val::PushPtr { offset: 0 });
            }
            storage::INPUT if l.stage != Stage::Compute => stage_input(&mut l, id, pointee)?,
            storage::OUTPUT if l.stage != Stage::Compute => stage_output(&mut l, id, pointee)?,
            storage::INPUT => {
                let kind = d.and_then(|d| d.builtin).ok_or(Error::Shape("input without BuiltIn"))?;
                l.vals.insert(id, Val::BuiltinPtr { kind });
            }
            storage::WORKGROUP => {
                let (elem, n) = match l.tys.get(&pointee) {
                    Some(Ty::Array { elem }) => (*elem, *l.array_len.get(&pointee).ok_or(Error::Shape("shared array length"))?),
                    _ => return Err(Error::Shape("shared variable (stage V2: arrays of 32-bit scalars)")),
                };
                l.scalar32(elem)?;
                l.shared.insert(id, l.shared_bytes);
                let size = n.checked_mul(4).and_then(|b| b.checked_add(15)).map(|b| b & !15)
                    .ok_or(Error::Shape("shared memory overflow"))?;
                l.shared_bytes = l.shared_bytes.checked_add(size).ok_or(Error::Shape("shared memory overflow"))?;
                l.vals.insert(id, Val::SharedArr { var: id });
            }
            _ => return Err(Error::Shape("unsupported variable storage class")),
        }
    }

    images.sort_unstable_by_key(|i| i.slot);
    if images.iter().any(|i| bindings.contains(&i.slot)) {
        return Err(Error::Shape("an image and a buffer share one descriptor binding"));
    }
    // `sets` lists the buffers only, as before images.
    sets.retain(|e| !images.iter().any(|i| i.slot == e.2));

    let mut next_id = m.bound;
    for (id, ty) in nulls {
        expand::null(&mut l, ty, id, &mut next_id)?;
    }
    // Vector constants live in registers, made once up front (dead code drops the unused).
    let cc: Vec<(u32, Vec<u32>)> = l.cconsts.iter().map(|(k, v)| (*k, v.clone())).collect();
    for (id, comps) in cc {
        if comps.is_empty() || comps.len() > 4 || !comps.iter().all(|c| l.consts.contains_key(c)) {
            continue;
        }
        let mut r = [VRZ; 4];
        for (k, c) in comps.iter().enumerate() {
            let v = l.consts[c];
            r[k] = l.reg(Val::K(v))?;
        }
        l.vals.insert(id, Val::Vec { n: comps.len() as u8, r });
    }
    // 64-bit integers are register pairs, as a two-word vector: low word first.
    let c64: Vec<(u32, (u32, u32))> = l.consts64.iter().map(|(k, v)| (*k, *v)).collect();
    for (id, (lo, hi)) in c64 {
        let r = [l.reg(Val::K(lo))?, l.reg(Val::K(hi))?, VRZ, VRZ];
        l.vals.insert(id, Val::Vec { n: 2, r });
    }

    // Pass 2: the entry function's body, with calls inlined.
    let entry = entry.filter(|e| funcs.contains_key(e)).ok_or(Error::NoComputeEntry)?;
    let expand = !private.is_empty() || funcs.values().any(|(_, body)| expand::used(&l, body));
    let mut inliner = Inliner::new(&funcs, next_id);
    inliner.all = expand;
    let mut body = inliner.expand(entry, 0)?;
    for &(new, old) in &inliner.copies {
        if l.no_contract.contains(&old) {
            l.no_contract.insert(new);
        }
    }
    for &(ptr, pointee) in &inliner.pointers {
        l.tys.insert(ptr, Ty::Ptr { pointee, class: storage::FUNCTION });
    }
    if expand {
        let at = body.iter().position(|i| i.0 == op::LABEL).map_or(0, |k| k + 1);
        body.splice(at..at, private);
        let mut next = inliner.next_id;
        body = expand::expand(&mut l, body, &mut next)?;
    }
    run_body(&mut l, &funcs, &body, false)?;
    end_shader(&mut l, None)?;

    // Twice: copies propagated away show more work to be the same.
    for _ in 0..2 {
        common_subexpressions(&mut l.code, l.widths.len(), &l.label_at, &mut l.precise);
        copy_propagate(&mut l.code, l.widths.len(), &l.label_at, &l.loops);
    }
    fuse(&mut l.code, l.widths.len(), &l.label_at, &l.precise);
    copy_propagate(&mut l.code, l.widths.len(), &l.label_at, &l.loops);
    coalesce_moves(&mut l.code, l.widths.len(), &l.label_at);
    dead_code(&mut l.code, l.widths.len(), &l.label_at);
    vector_loads(&mut l);
    // Hoisting predicated work out of loops, and scheduling an `if`'s arms together,
    // save issue slots and latency but keep more values live. Of the four ways to do
    // that, take the one with the most of them that still leaves half an SM's warps
    // resident (or as many as any does): past that, latency is hidden by the warps and by
    // the loads issued together. On the RTX a shorter register file bought with worse
    // latency cost Zebra and ray queries 2 to 3% (x17 v640), so the orders that save
    // registers first are tried only when that choice spills, parks conditions in
    // registers, or stays under half the warps, and kept only when they help with it.
    let threads: u32 = l
        .local
        .iter()
        .try_fold(1u32, |acc, &x| acc.checked_mul(x))
        .ok_or(Error::Shape("local size overflow"))?;
    let has_loops = !l.loops.is_empty();
    let mut configs: Vec<(bool, bool, bool, Reorder)> = alloc::vec![
        (true, true, true, Reorder::Latency),
        (true, false, true, Reorder::Latency),
        (true, true, false, Reorder::Latency),
        (true, false, false, Reorder::Latency),
        (true, true, true, Reorder::Pressure(13)),
        (true, false, false, Reorder::Pressure(13)),
        (true, true, true, Reorder::None),
        (true, false, false, Reorder::None),
    ];
    if has_loops {
        configs.push((false, false, false, Reorder::None));
    }
    let mut tried = Vec::with_capacity(configs.len());
    let vars: BTreeSet<u32> = l.fvars.values().flatten().map(|r| r.0).chain(l.phi_vals.values().flat_map(|v| match v {
        Val::R(r) => alloc::vec![r.0],
        Val::Vec { n, r } => r[..*n as usize].iter().map(|r| r.0).collect(),
        _ => Vec::new(),
    })).collect();
    if let Some(t) = opts.tuning {
        configs = alloc::vec![(true, t.hoist_ifs, t.join_arms, Reorder::Latency)];
    }
    let light = opts.tuning.is_some_and(|t| t.light);
    // Cache post-hoist/CSE/DCE lowering keyed by (hoist, predicated) so `arms=true/false`
    // and no-op `hoist_invariants` do not repeat expensive IR passes.
    type Prep = (Vec<VInstr>, DenseIdMap<usize>, Vec<(usize, usize)>, bool);
    let mut prep_hoist_pred: Option<Prep> = None;
    let mut prep_hoist_nopred: Option<Prep> = None;
    let mut prep_nohoist: Option<Prep> = None;
    // Track (prep_key, reorder_arms_is_distinct) to skip identical Latency reorders.
    let mut ran_latency_masks: Vec<(u8, bool)> = Vec::new();
    let mut quick_decided = false;
    let mut ran_fallback = false;
    let mut quick = 0;
    let run_prep = |base_code: &[VInstr], base_labels: &DenseIdMap<usize>, base_loops: &[(usize, usize)], base_precise: &DenseIdSet, hoist: bool, predicated: bool| -> Prep {
        let mut code = base_code.to_vec();
        let mut label_at = base_labels.clone();
        let mut loops = base_loops.to_vec();
        let moved = if hoist {
            hoist_invariants(&mut code, l.widths.len(), &mut label_at, &mut loops, predicated, light)
        } else {
            false
        };
        // Work hoisted from different blocks now shares one: the same constants and
        // offsets made in each `if` arm become one.
        common_subexpressions(&mut code, l.widths.len(), &label_at, &mut base_precise.clone());
        dead_code(&mut code, l.widths.len(), &label_at);
        (code, label_at, loops, moved)
    };
    let all_labels_are_targets = |code: &[VInstr], label_at: &DenseIdMap<usize>| -> bool {
        let all = label_mask(code.len(), label_at);
        let mut tgts = alloc::vec![false; code.len()];
        for vi in code {
            if let Some(t) = vi.target {
                if let Some(&at) = label_at.get(&t) {
                    if at < code.len() {
                        tgts[at] = true;
                    }
                }
            }
        }
        all == tgts
    };
    for (hoist, predicated, arms, mode) in configs {
        if !quick_decided && !matches!(mode, Reorder::Latency) {
            quick_decided = true;
            quick = latency_pick(&tried);
            let (spilled, warps, demoted, ..) = tried[quick];
            if spilled == 0 && demoted == 0 && warps >= MIN_RESIDENT_WARPS {
                break;
            }
            ran_fallback = true;
        }
        let prep_key: u8 = if !hoist {
            2
        } else if predicated && has_loops {
            0
        } else {
            1
        };
        let (canonical_key, base_code, base_labels, base_loops) = match prep_key {
            0 => {
                let p = prep_hoist_pred.get_or_insert_with(|| {
                    run_prep(&l.code, &l.label_at, &l.loops, &l.precise, true, true)
                });
                (0u8, &p.0, &p.1, &p.2)
            }
            1 => {
                let can_reuse = has_loops && prep_hoist_pred.as_ref().is_some_and(|p| !p.3);
                if can_reuse {
                    let p = prep_hoist_pred.get_or_insert_with(|| {
                        run_prep(&l.code, &l.label_at, &l.loops, &l.precise, true, true)
                    });
                    (0u8, &p.0, &p.1, &p.2)
                } else {
                    let p = prep_hoist_nopred.get_or_insert_with(|| {
                        run_prep(&l.code, &l.label_at, &l.loops, &l.precise, true, false)
                    });
                    (1u8, &p.0, &p.1, &p.2)
                }
            }
            _ => {
                let p = prep_nohoist.get_or_insert_with(|| {
                    run_prep(&l.code, &l.label_at, &l.loops, &l.precise, false, false)
                });
                (2u8, &p.0, &p.1, &p.2)
            }
        };
        if matches!(mode, Reorder::Latency) {
            let eff_arms = if all_labels_are_targets(base_code, base_labels) { true } else { arms };
            if ran_latency_masks.contains(&(canonical_key, eff_arms)) {
                continue;
            }
            ran_latency_masks.push((canonical_key, eff_arms));
        }
        let (mut code, mut label_at, mut loops) = (base_code.clone(), base_labels.clone(), base_loops.clone());
        match mode {
            Reorder::Latency => reorder_virtual(&mut code, &label_at, &loops, arms, load_latency, None),
            Reorder::Pressure(reg_limit) => reorder_virtual(&mut code, &label_at, &loops, arms, load_latency, Some(reg_limit)),
            Reorder::None => {}
        }
        // Too many conditions live at once: the longest-lived waits in a register.
        let mut widths = l.widths.clone();
        let mut next_pred = l.next_pred;
        let mut demoted = 0u32;
        // Too many values live at once: the cheapest long-lived one waits in local memory.
        let (mut slots, mut temps, mut spills) = (0u32, BTreeSet::new(), 0u32);
        // Spill slots go above the local arrays.
        let arr_words = l.local_arr_bytes.div_ceil(4);
        let (out, regs) = loop {
            match allocate(&code, &widths, &label_at, &vars, limit) {
                Err(Error::Shape(TOO_MANY_PREDS)) if demoted < 4096 => {
                    demote_pred(&mut code, &mut widths, &mut label_at, &mut loops, &mut next_pred)?;
                    demoted += 1;
                }
                Err(Error::Shape(OUT_OF_REGS)) if slots < MAX_SPILLS && spills < 4 * MAX_SPILLS => {
                    spills += 1;
                    slots += spill_reg(&mut code, &mut widths, &mut label_at, &mut loops, &mut temps, &vars, arr_words + slots)?;
                }
                r => break r?,
            }
        };
        let ops = code.iter().filter(|vi| !matches!(vi.op, OpR::Nop)).count();
        tried.push((slots * 4, resident_warps(regs, threads, l.shared_bytes), demoted, regs, ops, code, label_at, out));
    }
    if !quick_decided {
        quick = latency_pick(&tried);
    }
    let tight = (0..tried.len())
        .min_by_key(|&i| (tried[i].0, core::cmp::Reverse(tried[i].1), tried[i].2, tried[i].3, tried[i].4, i))
        .unwrap_or(0);
    // Less spilling, a quarter more warps, or 5% fewer instructions.
    let (t, q) = (&tried[tight], &tried[quick]);
    let helps = t.0 < q.0 || t.0 == q.0 && (t.1 * 4 >= q.1 * 5 || t.2 < q.2 && t.4 * 20 <= q.4 * 19 && t.1 >= q.1);
    let pick = if helps && ran_fallback { tight } else { quick };
    let (local_bytes, _, _, regs, _, vcode, label_at, mut code) = tried.swap_remove(pick);
    l.code = vcode;
    l.label_at = label_at;
    let regs = place_results(&mut l, &mut code, regs)?;
    // Drop the copies propagated away and the moves allocation made no-ops, then point
    // branches at the compacted positions.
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
    let code = schedule(code, load_latency);
    let bytes = sm86::assemble(&code);
    bindings.sort_unstable();
    let local_bytes = if local_bytes > 0 || l.local_arr_bytes > 0 { l.local_arr_bytes.div_ceil(4) * 4 + local_bytes } else { 0 };
    let mut header = [0; HEADER_WORDS];
    if l.stage != Stage::Compute {
        // Only the inputs whose reads survived count.
        l.io.inputs.retain(|&(addr, _)| code.iter().any(|i| matches!(i.op, OpR::Ald { addr: a, .. } | OpR::Ipa { addr: a, .. } if a == addr)));
        let stores = code.iter().any(|i| matches!(i.op, OpR::Stg { .. } | OpR::Atomg { .. } | OpR::AtomgCas { .. } | OpR::Red { .. } | OpR::Sust { .. } | OpR::Suatom { .. }));
        let loads = stores || code.iter().any(|i| matches!(i.op, OpR::Ldg { .. }));
        header = graphics::header(l.stage, &l.io, local_bytes, loads, stores);
    }
    Ok(Kernel {
        stage: l.stage,
        io: l.io,
        header,
        code,
        bytes,
        regs,
        local_size: l.local,
        bindings,
        push_bytes: l.push_bytes,
        shared_bytes: l.shared_bytes,
        barriers: l.barriers,
        local_bytes,
        sets,
        images,
        pairs: l.pairs,
    })
}

/// Turns each run of `MovOut`s, which happen at once, into moves one after the other: one
/// goes when nobody still waits for what it overwrites, and a ring of them is opened
/// through a spare register. Returns how many registers the shader needs then.
fn place_results(l: &mut Lower, code: &mut Vec<Instr>, regs: u32) -> Result<u32, Error> {
    // The count names two past the last one used, in steps of 8, as in `allocate`.
    let count = |last: u32| ((last + 3 + 7) & !7).min(255);
    let mut most = regs;
    let mut i = 0;
    while i < code.len() {
        let mut left: Vec<(u8, u8)> = Vec::new();
        while let Some(OpR::MovOut { slot, s }) = code.get(i + left.len()).map(|c| c.op) {
            left.push((slot, s));
        }
        if left.is_empty() {
            i += 1;
            continue;
        }
        let n = left.len();
        let highest = left.iter().map(|m| u32::from(m.0)).max().unwrap_or(0);
        most = most.max(count(highest));
        let spare = (regs - 2).max(highest + 1);
        let mut moves: Vec<(u8, u8)> = Vec::new();
        left.retain(|m| m.0 != m.1);
        while !left.is_empty() {
            match left.iter().position(|m| left.iter().all(|o| o.1 != m.0)) {
                Some(k) => moves.push(left.remove(k)),
                None => {
                    if spare > 252 {
                        return Err(Error::Shape(OUT_OF_REGS));
                    }
                    most = most.max(count(spare));
                    let from = left[0].0;
                    moves.push((spare as u8, from));
                    left.iter_mut().filter(|m| m.1 == from).for_each(|m| m.1 = spare as u8);
                }
            }
        }
        let (pred, blank) = (code[i], l.code[i].clone());
        let mut new: Vec<Instr> = moves.iter().map(|&(d, s)| Instr { op: OpR::Mov { d, s: SrcR::Reg(s) }, ..pred }).collect();
        // The virtual code keeps its positions, which labels point at: only a run that got
        // longer moves them.
        while new.len() < n {
            new.push(Instr { op: OpR::Mov { d: 0, s: SrcR::Reg(0) }, ..pred });
        }
        let more = new.len() - n;
        if more > 0 {
            l.code.splice(i + n..i + n, (0..more).map(|_| blank.clone()));
            l.label_at.values_mut().filter(|at| **at >= i + n).for_each(|at| *at += more);
        }
        let len = new.len();
        code.splice(i..i + n, new);
        i += len;
    }
    Ok(most)
}

/// The variable that holds member `m` of output block `var`.
fn out_member(var: u32, m: u32) -> u32 {
    0x8000_0000 | var << 4 | m
}

/// How many words a stage's input or output of type `ty` takes.
fn stage_words(l: &Lower, ty: u32) -> Result<u32, Error> {
    match l.tys.get(&ty) {
        Some(Ty::Vector { n }) => Ok(*n),
        Some(Ty::Int { width: 32, .. } | Ty::Float { width: 32 } | Ty::Bool) => Ok(1),
        _ => Err(Error::Shape("shader input or output of this type")),
    }
}

/// Reads an input into the registers of a variable; dead code drops the words nobody uses.
fn stage_input(l: &mut Lower, id: u32, ty: u32) -> Result<(), Error> {
    let d = l.decos.get(&id).copied().unwrap_or_default();
    let words = stage_words(l, ty)?;
    let at = graphics::address(l.stage, false, d.builtin, d.location, d.component.unwrap_or(0))?;
    let spread = match (d.flat, d.linear, d.builtin) {
        (_, _, Some(builtin::FRONT_FACING)) | (true, _, _) => Spread::Constant,
        (_, _, Some(_)) | (_, true, _) => Spread::Screen,
        _ => Spread::Perspective,
    };
    let regs: Vec<VReg> = (0..words).map(|_| (l.val(1), 0)).collect();
    for (k, &r) in regs.iter().enumerate() {
        let addr = at + 4 * k as u16;
        l.io.inputs.push((addr, spread));
        if l.stage != Stage::Fragment || spread != Spread::Perspective {
            l.emit(graphics::read(l.stage, r, addr, spread));
            continue;
        }
        // IPA gives a perspective input divided by w (NAK multiplies it back too).
        let w = match l.frag_w {
            Some(w) => w,
            None => {
                let (over_w, w) = ((l.val(1), 0), (l.val(1), 0));
                l.emit(graphics::read(l.stage, over_w, graphics::OVER_W, Spread::Screen));
                l.io.inputs.push((graphics::OVER_W, Spread::Screen));
                l.emit(OpR::Mufu { d: w, s: over_w, f: Mufu::Rcp });
                *l.frag_w.insert(w)
            }
        };
        let part = (l.val(1), 0);
        l.emit(graphics::read(l.stage, part, addr, spread));
        l.emit(OpR::Fmul { d: r, a: part, b: SrcR::Reg(w) });
    }
    // FragCoord.w is 1/w, which is what the attribute holds.
    l.fvars.insert(id, regs);
    l.vals.insert(id, Val::VarPtr { var: id, comp: ALL });
    Ok(())
}

/// Gives an output, or each member of a block of them that has a place, its registers.
fn stage_output(l: &mut Lower, id: u32, ty: u32) -> Result<(), Error> {
    let d = l.decos.get(&id).copied().unwrap_or_default();
    let mut parts = Vec::new();
    if let Some(Ty::Struct { members }) = l.tys.get(&ty) {
        for (m, &t) in members.iter().enumerate() {
            // Clip and cull distances are arrays; blocks list them whether used or not.
            if matches!(l.tys.get(&t), Some(Ty::Array { .. })) {
                continue;
            }
            let kind = l.member_builtin.get(&(ty, m as u32)).copied();
            parts.push((out_member(id, m as u32), graphics::address(l.stage, true, kind, None, 0)?, stage_words(l, t)?));
        }
        l.vals.insert(id, Val::OutBlock { var: id });
    } else if l.stage == Stage::Fragment {
        let words = stage_words(l, ty)?;
        match (d.builtin, d.location) {
            (Some(builtin::FRAG_DEPTH), _) => (l.io.depth, _) = (true, parts.push((id, DEPTH_OUT, words))),
            (None, Some(at @ 0..8)) if d.component.unwrap_or(0) == 0 && d.index.unwrap_or(0) == 0 && l.io.colors >> at & 1 == 0 => {
                l.io.colors |= 1 << at;
                parts.push((id, COLOR_OUT + at as u16, words));
            }
            _ => return Err(Error::Shape("fragment output other than eight whole colors and a depth")),
        }
        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL });
    } else {
        parts.push((id, graphics::address(l.stage, true, d.builtin, d.location, d.component.unwrap_or(0))?, stage_words(l, ty)?));
        l.vals.insert(id, Val::VarPtr { var: id, comp: ALL });
    }
    for (var, at, words) in parts {
        let regs: Vec<VReg> = (0..words).map(|_| (l.val(1), 0)).collect();
        l.fvars.insert(var, regs);
        l.outs.push((at, var, words));
    }
    Ok(())
}

/// Hands the outputs over and ends the shader, for the lanes of `pred`.
fn end_shader(l: &mut Lower, pred: Option<(Pred, bool)>) -> Result<(), Error> {
    let written = |l: &Lower, var: u32| {
        let Some(regs) = l.fvars.get(&var) else {
            return false;
        };
        l.code.iter().any(|vi| {
            let mut hit = false;
            vi.op.regs(&mut |r: VReg, def, _| hit |= def && regs.contains(&r));
            hit
        })
    };
    // Colors first, in the order of their locations; then a word for the sample mask, and
    // the depth. All of them are copied to where they go at once ([`place_results`]).
    let mut results: Vec<(u8, VReg)> = Vec::new();
    let mut outs = l.outs.clone();
    outs.sort_by_key(|o| o.0);
    for (at, var, words) in outs {
        let color = (COLOR_OUT..COLOR_OUT + 8).contains(&at);
        // A block's members that the shader never touches are not outputs. A color is one
        // wherever the shader ends: the next ones' places depend on it.
        let set = written(l, var);
        if !set && !color {
            continue;
        }
        // Nor is what the next stage never reads.
        let words = match &l.next_reads {
            Some(reads) if graphics::is_generic(at) => (0..words).rev().find(|k| reads.contains(&(at + 4 * *k as u16))).map_or(0, |k| k + 1),
            _ => words,
        };
        if words == 0 {
            continue;
        }
        let regs = l.fvars.get(&var).cloned().ok_or(Error::BadId(var))?;
        let quad = l.val(4);
        for k in 0..4 {
            let s = regs.get(k as usize).copied().filter(|_| set).unwrap_or(VRZ);
            if k < words as u8 || color {
                l.emit(OpR::Mov { d: (quad, k), s: SrcR::Reg(s) });
            }
        }
        if color {
            let before = (l.io.colors as u32 & ((1 << (at - COLOR_OUT)) - 1)).count_ones() as u8;
            results.extend((0..4).map(|k| (4 * before + k, (quad, k))));
        } else if at == DEPTH_OUT {
            results.push((4 * l.io.colors.count_ones() as u8 + 1, (quad, 0)));
        } else {
            l.emit(OpR::Ast { data: (quad, 0), addr: at, words: words as u8 });
            for k in 0..words as u16 {
                if !l.io.outputs.contains(&(at + 4 * k)) {
                    l.io.outputs.push(at + 4 * k);
                }
            }
        }
    }
    for &(slot, s) in &results {
        l.emit(OpR::MovOut { slot, s });
    }
    let results = results.last().map_or(0, |r| r.0 + 1);
    let op = if results > 0 { OpR::ExitWith { results } } else { OpR::Exit };
    l.code.push(VInstr { pred, op, target: None });
    Ok(())
}

/// Four 32-bit loads of neighbouring words, 16-byte aligned, from one address under
/// one predicate in one block with no store between: one LDG.E.128 into four
/// consecutive registers, whose readers then read those.
fn vector_loads(l: &mut Lower) {
    let labels = label_mask(l.code.len(), &l.label_at);
    let (defs, _, wide) = def_counts(&l.code, l.widths.len());
    let zeros = known_zeros(&l.code, l.widths.len());
    let aligned = |a: VReg| a.1 == 0 && zeros[a.0 as usize] >= 4;
    let mut rename: Vec<Option<VReg>> = Vec::new();
    let mut start = 0;
    while start < l.code.len() {
        let mut end = start + 1;
        while end < l.code.len() && !labels[end] && !sched::pinned_op(&l.code[end].op) {
            end += 1;
        }
        // (address, predicate) -> [(position, offset, destination)]
        let mut groups: BTreeMap<(u32, Option<(Pred, bool)>), Vec<(usize, i32, VReg)>> = BTreeMap::new();
        for i in start..end {
            match l.code[i].op {
                OpR::Stg { .. } | OpR::Sts { .. } | OpR::BarSync | OpR::Membar { .. } | OpR::CctlIvall | OpR::Atomg { .. } | OpR::AtomgCas { .. } | OpR::Red { .. } | OpR::Atoms { .. } | OpR::AtomsCas { .. } | OpR::Sust { .. } | OpR::Suatom { .. } => groups.clear(),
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
                        if rename.len() < l.widths.len() {
                            rename.resize(l.widths.len(), None);
                        }
                        for (k, e) in quad.iter().enumerate() {
                            if e.0 != first {
                                l.code[e.0] = VInstr { pred: None, op: OpR::Nop, target: None };
                            }
                            rename[e.2 .0 as usize] = Some((v, k as u8));
                        }
                        g.retain(|e| !quad.iter().any(|q| q.0 == e.0));
                    }
                }
                _ => {}
            }
        }
        start = end;
    }
    if !rename.is_empty() {
        for vi in l.code.iter_mut() {
            vi.op = vi.op.map(|r: VReg| {
                if r != VRZ {
                    if let Some(Some(dst)) = rename.get(r.0 as usize) {
                        return *dst;
                    }
                }
                r
            });
        }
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
fn plan_unroll(l: &Lower, body: &[(u16, Vec<u32>)], headers: &BTreeMap<u32, u32>, at: usize) -> Option<(usize, u32, usize)> {
    let (o, a) = &body[at];
    if *o != op::LABEL {
        return None;
    }
    let merge = *headers.get(a.first()?)?;
    let end = (at + 1..body.len()).find(|&k| body[k].0 == op::LABEL && body[k].1.first() == Some(&merge))?;
    let range = &body[at + 1..end];
    // Values merged after the loop come over its exit edge, which unrolling drops.
    if body.get(end + 1).map_or(false, |(o, _)| *o == op::PHI) {
        return None;
    }
    let count = |want: u16| range.iter().filter(|(o, _)| *o == want).count();
    if count(op::LOOP_MERGE) != 1 || count(op::BRANCH_CONDITIONAL) != 1 {
        return None;
    }
    let refused = [op::SELECTION_MERGE, op::RETURN, op::RETURN_VALUE, op::FUNCTION_CALL, op::CONTROL_BARRIER, op::PHI];
    if range.iter().any(|(o, _)| refused.contains(o)) {
        return None;
    }
    let def = |id: u32| range.iter().find(|(o, a)| *o != op::STORE && *o != op::BRANCH_CONDITIONAL && a.get(1) == Some(&id));
    let load_of = |id: u32| match def(id) {
        Some((op::LOAD, a)) => a.get(2).copied(),
        _ => None,
    };
    // The exit test: `v <op> limit`, true into the next block, false to the merge.
    let bc = range.iter().position(|(o, _)| *o == op::BRANCH_CONDITIONAL)?;
    let br = &range[bc].1;
    let label_after = |k: usize| range.get(k + 1).filter(|(o, _)| *o == op::LABEL).and_then(|(_, a)| a.first().copied());
    if br.get(2) != Some(&merge) || br.get(1).copied() != label_after(bc) {
        return None;
    }
    // Blocks run in the order written: each branch goes to the next block, except the
    // one back edge, which ends the loop's code.
    for (k, (o, b)) in range.iter().enumerate() {
        if *o == op::BRANCH && b.first().copied() != label_after(k) && !(b.first() == a.first() && k + 1 == range.len()) {
            return None;
        }
    }
    let (cmp, ca) = def(*br.first()?)?;
    let var = load_of(*ca.get(2)?)?;
    let limit = *l.consts.get(ca.get(3)?)?;
    // A scalar local variable of this function.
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
    // `v` is reached only through itself: no access chains into it.
    let names_var = |(o, a): &(u16, Vec<u32>)| *o == op::ACCESS_CHAIN && a.get(2) == Some(&var);
    if range.iter().any(names_var) {
        return None;
    }
    // One store to v in the loop, after the exit test (the trip count below assumes
    // the test reads the value from before the step): v + step.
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
    // The start: the last store to v in the block that branches into the header.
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
        if trips > l.unroll || trips as usize * (end - at) > UNROLL_OPS * l.unroll.max(UNROLL_TRIPS) as usize / UNROLL_TRIPS as usize {
            return None;
        }
        v = v.wrapping_add(step);
    }
    (trips > 0).then_some((end, trips, at + 1 + bc))
}

/// [`Tuning::long_if`] unless told otherwise.
const LONG_IF: u16 = 64;

/// An open loop, region or long `if`: control joins again at the BSYNC at `merge`.
struct Open {
    merge: u32,
    /// A loop's continue block.
    next: Option<u32>,
    /// Its convergence barrier.
    b: u8,
    /// Where its BSSY is.
    start: usize,
    is_loop: bool,
    /// Entered under an `if`.
    by_some: bool,
}

/// Before the lanes where `c` holds branch to `to`: when that is the end or the next trip
/// of something with more open inside it, they leave the barriers of everything open inside it, whose BSYNC would
/// otherwise wait for them for ever.
fn leave(l: &mut Lower, open: &[Open], to: u32, c: Option<Cond>) {
    if let Some(k) = open.iter().rposition(|o| o.merge == to || o.next == Some(to)) {
        for o in open[k + 1..].iter().rev() {
            l.code.push(VInstr { pred: c, op: OpR::Break { b: o.b }, target: None });
        }
    }
}

/// Lowers one function body. `callee` bodies are lowered at their call: a single block,
/// run under the caller's predicate, ending in `OpReturn` or `OpReturnValue`. (Callees
/// with branches were inlined into the entry function's body before, see `inline`.)
fn run_body(l: &mut Lower, funcs: &Funcs, body: &[(u16, Vec<u32>)], callee: bool) -> Result<Option<Val>, Error> {
    // Block order and loop structure, so branches know which block comes next and loop
    // headers get their BSSY before the header's code.
    let order: Vec<u32> = body.iter().filter(|(o, _)| *o == op::LABEL).filter_map(|(_, a)| a.first().copied()).collect();
    let mut headers: BTreeMap<u32, u32> = BTreeMap::new();
    // Header -> continue block.
    let mut continues: BTreeMap<u32, u32> = BTreeMap::new();
    // Regions made by inlining: headers without a back edge.
    let mut regions: BTreeSet<u32> = BTreeSet::new();
    let mut phis: Phis = BTreeMap::new();
    let mut cur_label = 0u32;
    for (o, a) in body {
        match *o {
            op::LABEL => cur_label = a.first().copied().unwrap_or(0),
            op::LOOP_MERGE => {
                headers.insert(cur_label, a.first().copied().ok_or(Error::Truncated)?);
                continues.insert(cur_label, a.get(1).copied().ok_or(Error::Truncated)?);
            }
            REGION_MERGE => {
                headers.insert(cur_label, a.first().copied().ok_or(Error::Truncated)?);
                regions.insert(cur_label);
            }
            op::PHI => {
                let (ty, id) = (a.first().copied().ok_or(Error::Truncated)?, a.get(1).copied().ok_or(Error::Truncated)?);
                let inc: Vec<(u32, u32)> = a[2..].chunks_exact(2).map(|c| (c[0], c[1])).collect();
                phis.entry(cur_label).or_default().push((id, ty, inc));
            }
            _ => {}
        }
    }
    // Loop merges, continue targets and headers: where a branch out of an `if` may go.
    let loop_targets: BTreeSet<u32> = headers.values().copied().chain(continues.values().copied()).chain(headers.keys().copied()).collect();
    l.fresh_phis = phis.keys().copied().filter(|b| !loop_targets.contains(b)).collect();
    let mut cur_label = 0u32;
    // Labels up to and including each position, and the order the body is lowered
    // in: small loops with a fixed trip count are lowered once per trip.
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
            // The header runs once more, for the test that ends the loop: its values
            // may be used after it.
            seq.extend((i..=test).map(|k| (k, true)));
            i = end;
        } else {
            seq.push((i, false));
            i += 1;
        }
    }
    let mut open: Vec<Open> = Vec::new();
    // Case labels of the switches lowered so far, with their merges.
    let mut switch_cases: BTreeMap<u32, u32> = BTreeMap::new();
    let mut block = 0usize;
    let mut first_label = true;
    for &(at, unrolled) in &seq {
        let (opc, a) = &body[at];
        let opc = *opc;
        let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
        if let (Some(&t), Some(&id)) = (a.first(), a.get(1)) {
            if l.tys.contains_key(&t) {
                l.id_ty.insert(id, t);
            }
        }
        let next = order.get(block).copied();
        if unrolled {
            // One trip of an unrolled loop: straight-line code, so its labels, loop
            // merge, exit test and back edge are not lowered.
            match opc {
                op::LABEL => {
                    if let Some(&merge) = headers.get(&arg(0)?) {
                        // Under an `if` every trip is predicated code, as the rest of it.
                        l.pred = l.label_pred.get(&arg(0)?).copied().flatten();
                        l.label_pred.insert(merge, l.pred);
                    }
                    block = label_no[at];
                    continue;
                }
                op::LOOP_MERGE | op::BRANCH_CONDITIONAL | op::BRANCH => continue,
                _ => {}
            }
        }
        if int64(l, opc, a)? || images::lower(l, opc, a)? {
            continue;
        }
        match opc {
            op::LABEL => {
                let id = arg(0)?;
                block = label_no[at];
                cur_label = id;
                if first_label {
                    // A callee's entry continues the caller's straight-line code.
                    first_label = false;
                    if !callee {
                        l.pred = None;
                        l.join();
                    }
                    continue;
                }
                l.join();
                if callee {
                    return Err(Error::Shape("called function with branches"));
                }
                l.pred = l.label_pred.get(&id).copied().flatten();
                if let Some(&merge) = headers.get(&id) {
                    let b = open.len() as u8;
                    if b >= 16 {
                        return Err(Error::Shape("loops nested more than 16 deep"));
                    }
                    let outside = l.pred.take();
                    open.push(Open { merge, next: continues.get(&id).copied(), b, start: l.code.len(), is_loop: !regions.contains(&id), by_some: outside.is_some() });
                    l.code.push(VInstr { pred: None, op: OpR::Bssy { b, rel: 0 }, target: Some(merge) });
                    if let Some((p, n)) = outside {
                        // Inside an `if`: the lanes not in it wait at the end, so the
                        // loop itself needs no predicate, and has it back after.
                        l.code.push(VInstr { pred: Some((p, !n)), op: OpR::Bra { rel: 0 }, target: Some(merge) });
                        l.entered_by_some += 1;
                    }
                    l.label_pred.insert(merge, outside);
                    l.loop_depth += 1;
                }
                l.label_at.insert(id, l.code.len());
                if let Some(o) = open.pop_if(|o| o.merge == id) {
                    l.code.push(VInstr { pred: None, op: OpR::Bsync { b: o.b }, target: None });
                    if o.is_loop {
                        l.loops.push((o.start, l.code.len() - 1));
                    }
                    l.loop_depth -= 1;
                    l.entered_by_some -= o.by_some as u32;
                }
            }
            op::LOOP_MERGE | REGION_MERGE => {}
            // No lane gets here.
            op::UNREACHABLE => {}
            op::SELECTION_MERGE => {
                l.pending_merge = Some(arg(0)?);
            }
            op::BRANCH_CONDITIONAL => {
                let p = l.cond(arg(0)?)?;
                let not = (p.0, !p.1);
                let (t, f) = (arg(1)?, arg(2)?);
                let cur = l.pred;
                let merge = l.pending_merge.take();
                let arms = |m: u32| body[at..].iter().take_while(move |(o, a)| *o != op::LABEL || a.first() != Some(&m));
                // A session with the ray tracing cores is all of a warp's lanes or none.
                let long = |m: u32| arms(m).nth(l.long_if).is_some() || arms(m).any(|i| i.0 == TRACE_GO);
                if let Some(merge) = merge.filter(|&m| !callee && open.len() < 16 && long(m)) {
                    // The lanes of the first arm fall into it, the others jump over it, and
                    // no arm needs a predicate.
                    let (pt, pf) = (l.and(cur, p)?, l.and(cur, not)?);
                    l.edge(&phis, cur_label, t, Some(pt))?;
                    l.edge(&phis, cur_label, f, Some(pf))?;
                    let b = open.len() as u8;
                    open.push(Open { merge, next: None, b, start: l.code.len(), is_loop: false, by_some: true });
                    l.code.push(VInstr { pred: None, op: OpR::Bssy { b, rel: 0 }, target: Some(merge) });
                    if let Some((p, n)) = cur {
                        l.code.push(VInstr { pred: Some((p, !n)), op: OpR::Bra { rel: 0 }, target: Some(merge) });
                    }
                    let (over, to) = if Some(t) == next { (not, f) } else if Some(f) == next { (p, t) } else {
                        return Err(Error::Shape("an if with neither arm next"));
                    };
                    l.code.push(VInstr { pred: Some(over), op: OpR::Bra { rel: 0 }, target: Some(to) });
                    l.pred = None;
                    l.entered_by_some += 1;
                    l.loop_depth += 1;
                    l.label_pred.insert(merge, cur);
                } else if let Some(merge) = merge {
                    // A selection: both arms run as predicated code, under the enclosing
                    // `if`'s condition too when nested.
                    let (pt, pf) = (l.and(cur, p)?, l.and(cur, not)?);
                    if t != merge {
                        l.label_pred.insert(t, Some(pt));
                    }
                    if f != merge {
                        l.label_pred.insert(f, Some(pf));
                    }
                    l.label_pred.insert(merge, cur);
                    l.edge(&phis, cur_label, t, Some(pt))?;
                    l.edge(&phis, cur_label, f, Some(pf))?;
                } else if cur.is_none() && Some(t) != next && Some(f) != next {
                    // Both elsewhere: a branch for each.
                    l.edge(&phis, cur_label, t, Some(p))?;
                    l.edge(&phis, cur_label, f, Some(not))?;
                    leave(l, &open, t, Some(p));
                    l.code.push(VInstr { pred: Some(p), op: OpR::Bra { rel: 0 }, target: Some(t) });
                    leave(l, &open, f, None);
                    l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(f) });
                } else {
                    // A loop's exit test, or a conditional break/continue: the lanes that
                    // leave take a real branch, the rest fall through into the next block.
                    let (exit, stay, ce, cs) = if Some(t) == next { (f, t, not, p) } else if Some(f) == next { (t, f, p, not) } else {
                        return Err(Error::Shape("conditional branch with neither target next, inside an if"));
                    };
                    if cur.is_some() && !loop_targets.contains(&exit) {
                        return Err(Error::Shape("conditional branch out of an if to a block that is not a loop's"));
                    }
                    let (ce, cs) = (l.and(cur, ce)?, l.and(cur, cs)?);
                    l.edge(&phis, cur_label, exit, Some(ce))?;
                    l.edge(&phis, cur_label, stay, Some(cs))?;
                    leave(l, &open, exit, Some(ce));
                    l.code.push(VInstr { pred: Some(ce), op: OpR::Bra { rel: 0 }, target: Some(exit) });
                    if cur.is_some() {
                        l.label_pred.insert(stay, cur);
                    }
                }
            }
            op::SWITCH => {
                // A selection with many arms: each case block runs as predicated code
                // under `selector == literal` (any of its literals), the default under
                // none of them. Fallthrough from one case into another is refused.
                let merge = l.pending_merge.take().ok_or(Error::Shape("OpSwitch without OpSelectionMerge"))?;
                let cur = l.pred;
                let sel = l.get(arg(0)?)?;
                let default = arg(1)?;
                let pairs: Vec<(u32, u32)> = a[2..].chunks(2).map(|c| (c[0], *c.get(1).unwrap_or(&merge))).collect();
                let mut targets: Vec<(u32, Cond)> = Vec::new();
                let mut any = (VPT, true);
                for &(lit, label) in &pairs {
                    let hit = match sel {
                        Val::K(k) => (VPT, k != lit),
                        v => {
                            let r = l.reg(v)?;
                            let p = l.new_pred()?;
                            l.emit_unpredicated(OpR::Isetp { p, a: r, b: SrcR::Imm(lit), cmp: Cmp::Eq, signed: false, acc: VPT });
                            (p, false)
                        }
                    };
                    any = l.plop(any, hit, TRUE, |a, b, _| a || b)?;
                    match targets.iter_mut().find(|t| t.0 == label) {
                        Some(t) => t.1 = l.plop(t.1, hit, TRUE, |a, b, _| a || b)?,
                        None => targets.push((label, hit)),
                    }
                }
                let none = (any.0, !any.1);
                match targets.iter_mut().find(|t| t.0 == default) {
                    Some(t) => t.1 = l.plop(t.1, none, TRUE, |a, b, _| a || b)?,
                    None => targets.push((default, none)),
                }
                let mut to_merge = (VPT, true);
                for (label, c) in targets {
                    let c = l.and(cur, c)?;
                    if label == merge {
                        to_merge = l.plop(to_merge, c, TRUE, |a, b, _| a || b)?;
                    } else {
                        if l.label_pred.contains_key(&label) {
                            return Err(Error::Shape("switch case reached twice"));
                        }
                        l.label_pred.insert(label, Some(c));
                        l.edge(&phis, cur_label, label, Some(c))?;
                        switch_cases.insert(label, merge);
                    }
                }
                if to_merge != (VPT, true) {
                    l.edge(&phis, cur_label, merge, Some(to_merge))?;
                }
                l.label_pred.insert(merge, cur);
            }
            op::BRANCH => {
                let target = arg(0)?;
                if switch_cases.contains_key(&target) {
                    // Case labels are reached only from their OpSwitch.
                    return Err(Error::Shape("switch case falling through into another"));
                }
                l.edge(&phis, cur_label, target, l.pred)?;
                leave(l, &open, target, l.pred);
                if l.pred.is_some() {
                    if Some(target) == next && headers.contains_key(&target) {
                        // Into a loop inside the `if`.
                        l.label_pred.insert(target, l.pred);
                    } else if l.label_pred.contains_key(&target) && !loop_targets.contains(&target) {
                        // The end of a predicated arm, into its merge.
                    } else if loop_targets.contains(&target) {
                        // `break` or `continue` inside an `if`: those lanes leave.
                        l.code.push(VInstr { pred: l.pred, op: OpR::Bra { rel: 0 }, target: Some(target) });
                    } else {
                        return Err(Error::Shape("branch out of an if to a block that is not its merge or a loop's"));
                    }
                } else if Some(target) != next {
                    // Backward only to a loop header (the continue block's back edge).
                    if l.label_at.contains_key(&target) && !headers.contains_key(&target) {
                        return Err(Error::Shape("unstructured back edge"));
                    }
                    l.code.push(VInstr { pred: None, op: OpR::Bra { rel: 0 }, target: Some(target) });
                }
            }
            op::PHI => {
                let v = l.phi_val(arg(1)?, arg(0)?)?;
                l.vals.insert(arg(1)?, v);
            }
            op::RETURN if callee => return Ok(None),
            op::RETURN_VALUE => {
                if !callee {
                    return Err(Error::Shape("OpReturnValue in the entry point"));
                }
                return Ok(Some(l.get(arg(0)?)?));
            }
            op::RETURN => {
                // Inside a loop too: EXIT leaves the convergence barrier's mask.
                match l.pred {
                    Some((p, n)) => end_shader(l, Some((p, n)))?,
                    // The last block falls into the final EXIT.
                    None if next.is_some() => end_shader(l, None)?,
                    None => {}
                }
            }
            // Demoted fragments may end here: nothing looks at their neighbours' use of
            // them after this, as derivatives of values made later are not taken.
            op::KILL | op::TERMINATE_INVOCATION | op::DEMOTE_TO_HELPER => {
                if l.stage != Stage::Fragment {
                    return Err(Error::Shape("discard outside a fragment shader"));
                }
                l.io.discards = true;
                l.emit(OpR::Kil);
                if opc != op::DEMOTE_TO_HELPER {
                    l.code.push(VInstr { pred: l.pred, op: OpR::Exit, target: None });
                }
            }
            op::MEMORY_BARRIER => {
                let scope = l.fence_scope(arg(0)?);
                l.fence(scope);
            }
            op::CONTROL_BARRIER => {
                let scope = l.fence_scope(arg(1)?);
                if scope != Fence::Workgroup {
                    l.fence(scope);
                }
                // Inside an `if`: GLSL wants the condition the same for the whole
                // workgroup, so every lane waits here or none does.
                l.emit(OpR::BarSync);
                l.barriers = 1;
            }
            o if o != op::GROUP_NON_UNIFORM_F_ADD && (op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_LOGICAL_XOR).contains(&o)
                || (o == op::GROUP_NON_UNIFORM_F_ADD && a.get(3) != Some(&0)) =>
            {
                let v = subgroup(l, o, a)?;
                l.vals.insert(arg(1)?, v);
            }
            op::BIT_COUNT | op::BIT_REVERSE => {
                let x = l.get(arg(2)?)?;
                let v = l.lanes(x, Val::K(0), |l, x, _| {
                    let s = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(if opc == op::BIT_COUNT { OpR::Popc { d, s } } else { OpR::Brev { d, s } });
                    Ok(Val::R(d))
                })?;
                l.vals.insert(arg(1)?, v);
            }
            op::GROUP_NON_UNIFORM_F_ADD => {
                let (scope, group) = (l.consts.get(&arg(2)?).copied(), arg(3)?);
                if scope != Some(3) || group != 0 {
                    return Err(Error::Shape("subgroup add (stage V2: subgroup scope, reduce)"));
                }
                // The butterfly reads all 32 lanes, so every lane of the warp must be here:
                // full warps only, and not inside an `if`. An earlier `return` must be
                // warp-uniform (Zebra's matvec returns whole rows, one warp each); Bobbin
                // cannot prove that yet, so it is the shader's contract until V2.1.
                if l.local.iter().product::<u32>() % 32 != 0 {
                    return Err(Error::Shape("subgroup add needs a workgroup of whole 32-lane warps"));
                }
                if l.pred.is_some() || l.entered_by_some > 0 {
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
            op::LOAD => {
                let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
                let v = match l.get(ptr)? {
                    Val::BufPtr { binding, index, stride, offset } => {
                        let (addr, off) = l.address(binding, index, stride, offset)?;
                        l.load_mem(ty, addr, off, 1)?
                    }
                    Val::PushPtr { offset } => {
                        let n = l.scalars(ty)?;
                        if l.scalar_bytes(ty) != 4 {
                            return Err(Error::Shape("8- or 16-bit push constants"));
                        }
                        if offset % 4 != 0 || offset + 4 * n > abi::PUSH_MAX {
                            return Err(Error::Shape("push constants above 128 bytes"));
                        }
                        l.push_bytes = l.push_bytes.max(offset + 4 * n);
                        let at = abi::PUSH + offset as u16;
                        if n == 1 {
                            Val::Cb(at)
                        } else {
                            let mut r = [VRZ; 4];
                            for k in 0..n as usize {
                                r[k] = l.reg(Val::Cb(at + 4 * k as u16))?;
                            }
                            Val::Vec { n: n as u8, r }
                        }
                    }
                    Val::BuiltinPtr { kind } if !matches!(l.tys.get(&ty), Some(Ty::Vector { .. })) => {
                        l.builtin_comp(kind, 0)?
                    }
                    // All of it: dead code drops the components nobody reads.
                    Val::BuiltinPtr { kind } => {
                        let mut r = [VRZ; 4];
                        for (k, x) in r.iter_mut().enumerate().take(3) {
                            let v = l.builtin_comp(kind, k as u32)?;
                            *x = l.reg(v)?;
                        }
                        Val::Vec { n: 3, r }
                    }
                    Val::SharedPtr { base, index } => {
                        let (addr, off) = l.shared_address(base, index);
                        let d = (l.val(1), 0);
                        l.emit(OpR::Lds { d, addr, off });
                        Val::R(d)
                    }
                    Val::BuiltinCompPtr { kind, comp } => l.builtin_comp(kind, comp)?,
                    Val::VarPtr { var, comp } => l.load_var(var, comp)?,
                    Val::VarDyn { var, index } => {
                        let v = l.load_var(var, ALL)?;
                        pick(l, v, index)?
                    }
                    Val::LocalPtr { ty, off, dynamic } => {
                        let n = l.local_size_of(ty)? / 4;
                        if !(1..=4).contains(&n) || matches!(l.tys.get(&ty), Some(Ty::Array { .. })) {
                            return Err(Error::Shape("load of a whole local array"));
                        }
                        let mut r = [VRZ; 4];
                        for (k, x) in r.iter_mut().enumerate().take(n as usize) {
                            *x = (l.val(1), 0);
                            l.emit(OpR::Ldl { d: *x, addr: dynamic, off: (off + 4 * k as u32) as i32 });
                        }
                        if n == 1 { Val::R(r[0]) } else { Val::Vec { n: n as u8, r } }
                    }
                    _ => return Err(Error::Shape("load")),
                };
                let v = if matches!(l.tys.get(&ty), Some(Ty::Bool)) && !matches!(v, Val::P(..)) {
                    compare(l, op::I_NOT_EQUAL, v, Val::K(0))?
                } else {
                    v
                };
                l.vals.insert(id, v);
            }
            op::STORE => {
                let (ptr, obj) = (arg(0)?, arg(1)?);
                match l.get(ptr)? {
                    Val::BufPtr { binding, index, stride, offset } => {
                        let v = l.get(obj)?;
                        let ty = l.type_of(obj)?;
                        let (addr, off) = l.address(binding, index, stride, offset)?;
                        l.store_mem(ty, v, addr, off)?;
                    }
                    Val::VarDyn { var, index } => {
                        let old = l.load_var(var, ALL)?;
                        let v = l.get(obj)?;
                        let new = put(l, old, index, v)?;
                        l.store_var(var, ALL, new)?;
                    }
                    Val::VarPtr { var, comp } => {
                        let v = l.get(obj)?;
                        let v = word_of(l, v)?;
                        l.store_var(var, comp, v)?;
                    }
                    Val::LocalPtr { ty, off, dynamic } => {
                        // A whole array from a constant composite (an initializer), or one element.
                        let mut words = Vec::new();
                        if let Some(c) = l.cconsts.get(&obj).cloned() {
                            l.flatten_const(&c, &mut words)?;
                            if words.len() as u32 * 4 != l.local_size_of(ty)? {
                                return Err(Error::Shape("local array initializer size"));
                            }
                            for (k, w) in words.into_iter().enumerate() {
                                let data = l.reg(Val::K(w))?;
                                l.emit(OpR::Stl { addr: dynamic, data, off: (off + 4 * k as u32) as i32 });
                            }
                        } else {
                            let regs = match l.get(obj)? {
                                Val::Vec { n, r } => r[..n as usize].to_vec(),
                                v => {
                                    let v = word_of(l, v)?;
                                    alloc::vec![l.reg(v)?]
                                }
                            };
                            for (k, data) in regs.into_iter().enumerate() {
                                l.emit(OpR::Stl { addr: dynamic, data, off: (off + 4 * k as u32) as i32 });
                            }
                        }
                    }
                    Val::SharedPtr { base, index } => {
                        let v = l.get(obj)?;
                        let data = l.reg(v)?;
                        let (addr, off) = l.shared_address(base, index);
                        l.emit(OpR::Sts { addr, data, off });
                    }
                    _ => return Err(Error::Shape("store target")),
                }
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => {
                let (id, base) = (arg(1)?, arg(2)?);
                let idx = &a[3..];
                let v = match l.get(base)? {
                    // Anything but `struct { scalar data[]; }`: vectors, arrays of
                    // structs, chains on chains.
                    Val::BufPtr { binding, index, stride, offset } if !plain_buffer(l, base, idx) => {
                        let ty = l.pointee(base)?;
                        let (_, off, mut dynamic) = l.walk(ty, idx)?;
                        let mut off = off + offset as i64;
                        match index {
                            Opnd::K(k) => off += k as i64 * stride as i64,
                            Opnd::R(r) => dynamic.insert(0, (r, stride, false)),
                        }
                        let (index, stride) = match dynamic.as_slice() {
                            [] => (Opnd::K(0), 0),
                            [(r, stride, _)] => (Opnd::R(*r), *stride),
                            // Several run-time indices: their sum in bytes.
                            many => {
                                let mut sum = VRZ;
                                for &(r, stride, _) in many {
                                    let d = (l.val(1), 0);
                                    l.emit(OpR::Imad { d, a: r, b: SrcR::Imm(stride), c: sum, signed: false });
                                    sum = d;
                                }
                                (Opnd::R(sum), 1)
                            }
                        };
                        let offset = u32::try_from(off).map_err(|_| Error::Shape("negative buffer offset"))?;
                        Val::BufPtr { binding, index, stride, offset }
                    }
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
                                if !l.is_i64(elem) {
                                    l.scalar32_or_f16(elem)?;
                                }
                                let mut offset = offset;
                                let index = match l.get(idx[1])? {
                                    Val::K(k) => Opnd::K(k),
                                    // `buf[r + k]`: `buf[r]`'s address, k elements on. (The
                                    // shader's 32-bit index wrapping past 2^32 elements is
                                    // out of bounds either way.)
                                    Val::R(r) => match l.sums.get(&r).copied() {
                                        Some((root, k)) if root != VRZ && (k as u64) * (stride as u64) + (offset as u64) < 1 << 23 => {
                                            offset += k * stride;
                                            Opnd::R(root)
                                        }
                                        _ => Opnd::R(r),
                                    },
                                    other => Opnd::R(l.reg(other)?),
                                };
                                Val::BufPtr { binding, index, stride, offset }
                            }
                            _ => return Err(Error::Shape("buffer access chain (stage V1: struct { T data[]; })")),
                        }
                    }
                    Val::PushPtr { offset } => {
                        let ty = l.pointee(base)?;
                        let (_, off, dynamic) = l.walk(ty, idx)?;
                        if !dynamic.is_empty() {
                            return Err(Error::Shape("run-time index into push constants"));
                        }
                        Val::PushPtr { offset: u32::try_from(off).ok().and_then(|o| o.checked_add(offset)).ok_or(Error::Shape("push constant offset"))? }
                    }
                    Val::BuiltinPtr { kind } => {
                        let comp = *idx.first().and_then(|i| l.consts.get(i)).ok_or(Error::Shape("built-in index"))?;
                        Val::BuiltinCompPtr { kind, comp }
                    }
                    Val::OutBlock { var } => {
                        let m = *idx.first().and_then(|i| l.consts.get(i)).ok_or(Error::Shape("output block member"))?;
                        let var = out_member(var, m);
                        if !l.fvars.contains_key(&var) {
                            return Err(Error::Shape("this member of an output block"));
                        }
                        match idx.get(1).map(|&i| l.get(i)).transpose()? {
                            None => Val::VarPtr { var, comp: ALL },
                            Some(Val::K(comp)) => Val::VarPtr { var, comp },
                            Some(v) => Val::VarDyn { var, index: l.reg(v)? },
                        }
                    }
                    Val::SharedArr { var } if idx.len() == 1 => {
                        let base = *l.shared.get(&var).ok_or(Error::BadId(var))?;
                        let index = match l.get(idx[0])? {
                            Val::K(k) => Opnd::K(k),
                            other => Opnd::R(l.reg(other)?),
                        };
                        Val::SharedPtr { base, index }
                    }
                    Val::VarPtr { var, comp: ALL } if idx.len() == 1 => {
                        match l.get(idx[0])? {
                            Val::K(comp) => Val::VarPtr { var, comp },
                            v => Val::VarDyn { var, index: l.reg(v)? },
                        }
                    }
                    Val::LocalPtr { mut ty, mut off, mut dynamic } => {
                        for &i in idx {
                            let elem = match l.tys.get(&ty) {
                                Some(Ty::Struct { members }) => {
                                    let k = *l.consts.get(&i).ok_or(Error::Shape("struct member index"))? as usize;
                                    let members = members.clone();
                                    ty = *members.get(k).ok_or(Error::Shape("member"))?;
                                    for &m in &members[..k] {
                                        off += l.local_size_of(m)?;
                                    }
                                    continue;
                                }
                                Some(Ty::Array { elem }) => *elem,
                                Some(Ty::Vector { .. }) => *l.elem_ty.get(&ty).ok_or(Error::Shape("vector type"))?,
                                _ => return Err(Error::Shape("access chain into a local of this type")),
                            };
                            let stride = l.local_size_of(elem)?;
                            match l.get(i)? {
                                Val::K(k) => off = off.checked_add(k.checked_mul(stride).ok_or(Error::Shape("local index"))?).ok_or(Error::Shape("local index"))?,
                                v => {
                                    let r = l.reg(v)?;
                                    let d = (l.val(1), 0);
                                    l.emit(OpR::Imad { d, a: r, b: SrcR::Imm(stride), c: dynamic, signed: false });
                                    dynamic = d;
                                }
                            }
                            ty = elem;
                        }
                        Val::LocalPtr { ty, off, dynamic }
                    }
                    _ => return Err(Error::Shape("access chain base")),
                };
                l.vals.insert(id, v);
            }
            op::COMPOSITE_EXTRACT => {
                let (id, comp) = (arg(1)?, arg(2)?);
                let k = arg(3)?;
                let v = match l.get(comp)? {
                    Val::Vec { n, r } if k < n as u32 => Val::R(r[k as usize]),
                    _ => return Err(Error::Shape("composite extract (stage V1: built-ins only)")),
                };
                l.vals.insert(id, v);
            }
            op::BITCAST => {
                let v = l.get(arg(2)?)?;
                l.vals.insert(arg(1)?, v);
            }
            op::U_DIV | op::U_MOD => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = l.lanes(x, y, |l, x, y| udiv(l, x, y, opc == op::U_MOD))?;
                l.vals.insert(arg(1)?, v);
            }
            op::I_ADD | op::I_SUB | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR
            | op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
                let ty = arg(0)?;
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let _ = l.is_signed(ty);
                let v = l.lanes(x, y, |l, x, y| binop_int(l, opc, ty, x, y))?;
                l.vals.insert(arg(1)?, v);
            }
            op::F_DIV => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = l.lanes(x, y, |l, x, y| {
                    let yr = l.reg(y)?;
                    let r = (l.val(1), 0);
                    l.emit(OpR::Mufu { d: r, s: yr, f: Mufu::Rcp });
                    Ok(Val::R(if matches!(x, Val::K(0x3f80_0000)) {
                        r
                    } else {
                        let xr = l.reg(x)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Fmul { d, a: xr, b: SrcR::Reg(r) });
                        d
                    }))
                })?;
                l.vals.insert(arg(1)?, v);
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && matches!(arg(3)?, GLSL_EXP | GLSL_INVERSE_SQRT) => {
                let v = l.get(arg(4)?)?;
                let x = l.reg(v)?;
                let d = (l.val(1), 0);
                if arg(3)? == GLSL_EXP {
                    let t = (l.val(1), 0);
                    l.emit(OpR::Fmul { d: t, a: x, b: SrcR::Imm(LOG2E) });
                    l.emit(OpR::Mufu { d, s: t, f: Mufu::Ex2 });
                } else {
                    l.emit(OpR::Mufu { d, s: x, f: Mufu::Rsq });
                }
                l.vals.insert(arg(1)?, Val::R(d));
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && arg(3)? == GLSL_FMAX => {
                let (x, y) = (l.get(arg(4)?)?, l.get(arg(5)?)?);
                let (a, b) = l.ab(x, y)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Fmnmx { d, a, b, max: true });
                l.vals.insert(arg(1)?, Val::R(d));
            }
            op::F_ADD | op::F_SUB | op::F_MUL if l.is_f16(arg(0)?) => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = match opc {
                    op::F_ADD => l.half_op(H2::Add, x, y, None)?,
                    op::F_MUL => l.half_op(H2::Mul, x, y, None)?,
                    _ => {
                        let ny = l.half_neg(y)?;
                        l.half_op(H2::Add, x, ny, None)?
                    }
                };
                l.vals.insert(arg(1)?, v);
            }
            op::F_NEGATE if l.is_f16(arg(0)?) => {
                let x = l.get(arg(2)?)?;
                let v = l.half_neg(x)?;
                l.vals.insert(arg(1)?, v);
            }
            op::F_CONVERT => {
                let (to16, x) = (l.is_f16(arg(0)?), l.get(arg(2)?)?);
                let v = match (to16, x) {
                    (true, Val::K(k)) => Val::K(crate::tensor::f32_to_f16(f32::from_bits(k)) as u32),
                    (false, Val::K(k)) => Val::K(match crate::tensor::f16_to_f32(k as u16) {
                        // As HADD2.F32 does at run time: NVIDIA's canonical NaN.
                        v if v.is_nan() => 0x7fff_ffff,
                        v => v.to_bits(),
                    }),
                    (true, x) => {
                        let s = l.reg(x)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::F2fpF16 { d, lo: s, hi: VRZ });
                        Val::R(d)
                    }
                    (false, x) => {
                        let s = l.reg(x)?;
                        let d = (l.val(1), 0);
                        l.emit(OpR::Hadd2F32 { d, s, high: false });
                        Val::R(d)
                    }
                };
                l.vals.insert(arg(1)?, v);
            }
            op::F_ADD | op::F_SUB | op::F_MUL => {
                if !l.is_float(arg(0)?) && !matches!(l.tys.get(&arg(0)?), Some(Ty::Vector { .. })) {
                    return Err(Error::Shape("float op type"));
                }
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = l.lanes(x, y, |l, x, y| binop_float(l, opc, x, y))?;
                if let (true, Val::R(r)) = (l.no_contract.contains(&arg(1)?), v) {
                    l.precise.insert(r.0);
                }
                l.vals.insert(arg(1)?, v);
            }
            op::I_EQUAL | op::I_NOT_EQUAL | op::U_LESS_THAN | op::S_LESS_THAN | op::U_LESS_THAN_EQUAL
            | op::S_LESS_THAN_EQUAL | op::U_GREATER_THAN | op::S_GREATER_THAN | op::U_GREATER_THAN_EQUAL
            | op::S_GREATER_THAN_EQUAL | op::F_ORD_LESS_THAN | op::F_ORD_GREATER_THAN
            | op::F_ORD_EQUAL | op::F_UNORD_EQUAL | op::F_ORD_NOT_EQUAL | op::F_UNORD_NOT_EQUAL
            | op::F_UNORD_LESS_THAN | op::F_UNORD_GREATER_THAN | op::F_ORD_LESS_THAN_EQUAL
            | op::F_UNORD_LESS_THAN_EQUAL | op::F_ORD_GREATER_THAN_EQUAL | op::F_UNORD_GREATER_THAN_EQUAL => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = compare(l, opc, x, y)?;
                l.vals.insert(arg(1)?, v);
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && arg(3)? == GLSL_UNPACK_HALF_2X16 => {
                let v = l.get(arg(4)?)?;
                let x = l.reg(v)?;
                let lo = l.half_to_f32(x, false);
                let hi = l.half_to_f32(x, true);
                l.vals.insert(arg(1)?, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && matches!(arg(3)?, GLSL_SIN | GLSL_COS) => {
                let v = l.get(arg(4)?)?;
                let x = l.reg(v)?;
                let rev = (l.val(1), 0);
                l.emit(OpR::Fmul { d: rev, a: x, b: SrcR::Imm(INV_2PI) });
                let d = (l.val(1), 0);
                let f = if arg(3)? == GLSL_SIN { Mufu::Sin } else { Mufu::Cos };
                l.emit(OpR::Mufu { d, s: rev, f });
                l.vals.insert(arg(1)?, Val::R(d));
            }
            op::EXT_INST if l.glsl == Some(arg(2)?) && glsl_v4(arg(3)?) => {
                let f = arg(3)?;
                let xs: Vec<Val> = a[4..].iter().map(|&i| l.get(i)).collect::<Result<_, _>>()?;
                let n = xs.iter().find_map(|v| if let Val::Vec { n, .. } = v { Some(*n) } else { None });
                let v = match n {
                    None => ext_v4(l, f, &xs)?,
                    Some(n) => {
                        let mut r = [VRZ; 4];
                        for k in 0..n as usize {
                            let c: Vec<Val> = xs.iter().map(|v| Lower::comp(*v, k)).collect();
                            let v = ext_v4(l, f, &c)?;
                            r[k] = l.reg(v)?;
                        }
                        Val::Vec { n, r }
                    }
                };
                l.vals.insert(arg(1)?, v);
            }
            op::UNDEF => {
                let v = match l.tys.get(&arg(0)?) {
                    Some(Ty::Vector { n }) => Val::Vec { n: (*n).min(4) as u8, r: [VRZ; 4] },
                    Some(Ty::Bool) => Val::P(VPT, true),
                    _ => Val::K(0),
                };
                l.vals.insert(arg(1)?, v);
            }
            op::SELECT => {
                let c = l.get(arg(2)?)?;
                let (x, y) = (l.get(arg(3)?)?, l.get(arg(4)?)?);
                let Val::P(p, n) = c else { return Err(Error::Shape("select on a vector of conditions")) };
                let v = l.lanes(x, y, |l, x, y| select(l, (p, n), x, y))?;
                l.vals.insert(arg(1)?, v);
            }
            op::LOGICAL_AND | op::LOGICAL_OR | op::LOGICAL_EQUAL | op::LOGICAL_NOT_EQUAL => {
                let (x, y) = (l.cond(arg(2)?)?, l.cond(arg(3)?)?);
                let c = match opc {
                    op::LOGICAL_AND => l.plop(x, y, TRUE, |a, b, _| a && b)?,
                    op::LOGICAL_OR => l.plop(x, y, TRUE, |a, b, _| a || b)?,
                    op::LOGICAL_EQUAL => l.plop(x, y, TRUE, |a, b, _| a == b)?,
                    _ => l.plop(x, y, TRUE, |a, b, _| a != b)?,
                };
                l.vals.insert(arg(1)?, Val::P(c.0, c.1));
            }
            op::LOGICAL_NOT => {
                let (p, n) = l.cond(arg(2)?)?;
                l.vals.insert(arg(1)?, Val::P(p, !n));
            }
            op::NOT | op::S_NEGATE | op::F_NEGATE => {
                let x = l.get(arg(2)?)?;
                let v = l.lanes(x, x, |l, x, _| {
                    if let Val::K(k) = x {
                        return Ok(Val::K(match opc {
                            op::NOT => !k,
                            op::S_NEGATE => k.wrapping_neg(),
                            _ => k ^ 0x8000_0000,
                        }));
                    }
                    let r = l.reg(x)?;
                    let d = (l.val(1), 0);
                    match opc {
                        op::NOT => l.emit(OpR::Lop3 { d, a: r, b: SrcR::Imm(0), c: VRZ, lut: 0x0f }),
                        op::S_NEGATE => l.emit(OpR::Iadd3 { d, a: VRZ, b: SrcR::Reg(r), c: VRZ, neg_b: true }),
                        // The sign bit flipped, NaNs too (SPIR-V's OpFNegate).
                        _ => l.emit(OpR::Lop3 { d, a: r, b: SrcR::Imm(0x8000_0000), c: VRZ, lut: 0x3c }),
                    }
                    Ok(Val::R(d))
                })?;
                l.vals.insert(arg(1)?, v);
            }
            op::S_DIV | op::S_REM | op::S_MOD => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = l.lanes(x, y, |l, x, y| sdiv(l, opc, x, y))?;
                l.vals.insert(arg(1)?, v);
            }
            op::CONVERT_F_TO_U | op::CONVERT_F_TO_S | op::CONVERT_S_TO_F => {
                let x = l.get(arg(2)?)?;
                let v = l.lanes(x, x, |l, x, _| {
                    if let Val::K(k) = x {
                        let f = f32::from_bits(k);
                        return Ok(Val::K(match opc {
                            op::CONVERT_F_TO_U => f as u32,
                            op::CONVERT_F_TO_S => f as i32 as u32,
                            _ => (k as i32 as f32).to_bits(),
                        }));
                    }
                    let s = l.reg(x)?;
                    let d = (l.val(1), 0);
                    l.emit(match opc {
                        op::CONVERT_F_TO_U => OpR::F2iU32 { d, s },
                        op::CONVERT_F_TO_S => OpR::F2iS32 { d, s },
                        _ => OpR::I2fp { d, s, signed: true },
                    });
                    Ok(Val::R(d))
                })?;
                l.vals.insert(arg(1)?, v);
            }
            // The difference to the neighbour across (or down); every kind of derivative
            // is taken as finely as this.
            op::DPDX..=op::FWIDTH_COARSE => {
                if l.stage != Stage::Fragment {
                    return Err(Error::Shape("derivative outside a fragment shader"));
                }
                let v = l.get(arg(2)?)?;
                let v = l.lanes(v, v, |l, x, _| {
                    let b = l.reg(x)?;
                    let mut slope = |lane: u8, ops: u8| {
                        let (a, d) = ((l.val(1), 0), (l.val(1), 0));
                        l.emit(OpR::ShflBfly { d: a, a: b, lane });
                        l.emit(OpR::Fswzadd { d, a, b, ops });
                        d
                    };
                    Ok(Val::R(match (opc - op::DPDX) % 3 {
                        0 => slope(1, 0b01_10_01_10),
                        1 => slope(2, 0b01_01_10_10),
                        _ => {
                            let (x, y) = (slope(1, 0b01_10_01_10), slope(2, 0b01_01_10_10));
                            let size = |l: &mut Lower, s: VReg| unary(l, Val::R(s), |d, s| OpR::Lop3 { d, a: s, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
                            let (x, y) = (size(l, x)?, size(l, y)?);
                            let d = (l.val(1), 0);
                            l.emit(OpR::Fadd { d, a: x, b: SrcR::Reg(y), neg_b: false });
                            d
                        }
                    }))
                })?;
                l.vals.insert(arg(1)?, v);
            }
            op::IS_NAN | op::IS_INF => {
                let x = l.get(arg(2)?)?;
                let r = l.reg(x)?;
                let p = l.new_pred()?;
                if opc == op::IS_NAN {
                    l.emit(OpR::Fsetp { p, a: r, b: SrcR::Reg(r), cmp: Cmp::Nan });
                } else {
                    let t = (l.val(1), 0);
                    l.emit(OpR::Lop3 { d: t, a: r, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 });
                    l.emit(OpR::Isetp { p, a: t, b: SrcR::Imm(0x7f80_0000), cmp: Cmp::Eq, signed: false, acc: VPT });
                }
                l.vals.insert(arg(1)?, Val::P(p, false));
            }
            op::VECTOR_SHUFFLE => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let width = |v: Val| if let Val::Vec { n, .. } = v { n as u32 } else { 1 };
                let nx = width(x);
                let sel = &a[4..];
                if sel.len() > 4 {
                    return Err(Error::Shape("vector of more than 4"));
                }
                let mut r = [VRZ; 4];
                for (k, &c) in sel.iter().enumerate() {
                    let v = match c {
                        u32::MAX => Val::K(0),
                        c if c < nx => Lower::comp(x, c as usize),
                        c if c < nx + width(y) => Lower::comp(y, (c - nx) as usize),
                        _ => return Err(Error::Shape("shuffle component")),
                    };
                    r[k] = l.reg(v)?;
                }
                l.vals.insert(arg(1)?, Val::Vec { n: sel.len() as u8, r });
            }
            op::COMPOSITE_CONSTRUCT => {
                let mut r = Vec::new();
                for &c in &a[2..] {
                    match l.get(c)? {
                        Val::Vec { n, r: s } => r.extend_from_slice(&s[..n as usize]),
                        v => r.push(l.reg(v)?),
                    }
                }
                if r.is_empty() || r.len() > 4 {
                    return Err(Error::Shape("composite of more than 4 (stage V4: vectors only)"));
                }
                let mut out = [VRZ; 4];
                out[..r.len()].copy_from_slice(&r);
                l.vals.insert(arg(1)?, Val::Vec { n: r.len() as u8, r: out });
            }
            op::COMPOSITE_INSERT => {
                let (obj, comp) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let k = arg(4)? as usize;
                let Val::Vec { n, mut r } = comp else { return Err(Error::Shape("insert into a non-vector")) };
                if k >= n as usize || a.len() != 5 {
                    return Err(Error::Shape("insert index"));
                }
                r[k] = l.reg(obj)?;
                l.vals.insert(arg(1)?, Val::Vec { n, r });
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let v = l.get(arg(2)?)?;
                let v = match l.get(arg(3)?)? {
                    Val::K(k) => match v {
                        Val::Vec { n, .. } => Lower::comp(v, k.min(n as u32 - 1) as usize),
                        _ => return Err(Error::Shape("extract from a non-vector")),
                    },
                    i => {
                        let i = l.reg(i)?;
                        pick(l, v, i)?
                    }
                };
                l.vals.insert(arg(1)?, v);
            }
            op::VECTOR_INSERT_DYNAMIC => {
                let (v, x, i) = (l.get(arg(2)?)?, l.get(arg(3)?)?, l.get(arg(4)?)?);
                let i = l.reg(i)?;
                let v = put(l, v, i, x)?;
                l.vals.insert(arg(1)?, v);
            }
            op::ARRAY_LENGTH => {
                // (bytes bound - the array's offset) / stride.
                let (base, member) = (arg(2)?, arg(3)?);
                let Val::BufPtr { binding, .. } = l.get(base)? else { return Err(Error::Shape("arrayLength of this")) };
                let st = l.pointee(base)?;
                let arr = match l.tys.get(&st) {
                    Some(Ty::Struct { members }) => *members.get(member as usize).ok_or(Error::Shape("member"))?,
                    _ => return Err(Error::Shape("arrayLength of this")),
                };
                let stride = l.decos.get(&arr).and_then(|d| d.stride).ok_or(Error::Shape("ArrayStride"))?;
                let off = l.member_offsets.get(&(st, member)).copied().unwrap_or(0);
                let size = l.reg(Val::Cb(abi::BUFFER_SIZES + 4 * binding as u16))?;
                let d = (l.val(1), 0);
                l.emit(OpR::Iadd3 { d, a: size, b: SrcR::Imm(off.wrapping_neg()), c: VRZ, neg_b: false });
                let v = udiv(l, Val::R(d), Val::K(stride), false)?;
                l.vals.insert(arg(1)?, v);
            }
            op::VECTOR_TIMES_SCALAR => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let v = l.lanes(x, y, |l, x, y| binop_float(l, op::F_MUL, x, y))?;
                l.vals.insert(arg(1)?, v);
            }
            op::DOT => {
                let (x, y) = (l.get(arg(2)?)?, l.get(arg(3)?)?);
                let (Val::Vec { n, .. }, Val::Vec { .. }) = (x, y) else { return Err(Error::Shape("dot of non-vectors")) };
                let mut acc = binop_float(l, op::F_MUL, Lower::comp(x, 0), Lower::comp(y, 0))?;
                for k in 1..n as usize {
                    let (a1, b1) = l.ab(Lower::comp(x, k), Lower::comp(y, k))?;
                    let c = l.reg(acc)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Ffma { d, a: a1, b: b1, c });
                    acc = Val::R(d);
                }
                l.vals.insert(arg(1)?, acc);
            }
            op::ATOMIC_I_ADD | op::ATOMIC_I_SUB | op::ATOMIC_S_MIN | op::ATOMIC_U_MIN | op::ATOMIC_S_MAX | op::ATOMIC_U_MAX
            | op::ATOMIC_EXCHANGE | op::ATOMIC_LOAD | op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT | op::ATOMIC_AND | op::ATOMIC_OR
            | op::ATOMIC_XOR => {
                l.scalar32(arg(0)?)?;
                let v = match opc {
                    op::ATOMIC_LOAD => Val::K(0),
                    op::ATOMIC_I_INCREMENT => Val::K(1),
                    op::ATOMIC_I_DECREMENT => Val::K(u32::MAX),
                    _ => l.get(arg(5)?)?,
                };
                let (aop, signed, v) = match opc {
                    op::ATOMIC_I_SUB => (AtomOp::Add, false, match v {
                        Val::K(k) => Val::K(k.wrapping_neg()),
                        v => {
                            let r = l.reg(v)?;
                            let d = (l.val(1), 0);
                            l.emit(OpR::Iadd3 { d, a: VRZ, b: SrcR::Reg(r), c: VRZ, neg_b: true });
                            Val::R(d)
                        }
                    }),
                    op::ATOMIC_S_MIN => (AtomOp::Min, true, v),
                    op::ATOMIC_U_MIN => (AtomOp::Min, false, v),
                    op::ATOMIC_S_MAX => (AtomOp::Max, true, v),
                    op::ATOMIC_U_MAX => (AtomOp::Max, false, v),
                    op::ATOMIC_EXCHANGE => (AtomOp::Exch, false, v),
                    op::ATOMIC_AND => (AtomOp::And, false, v),
                    op::ATOMIC_OR => (AtomOp::Or, false, v),
                    op::ATOMIC_XOR => (AtomOp::Xor, false, v),
                    _ => (AtomOp::Add, false, v),
                };
                let r = atomic(l, arg(2)?, aop, signed, v, None)?;
                l.vals.insert(arg(1)?, r);
            }
            op::ATOMIC_COMPARE_EXCHANGE => {
                l.scalar32(arg(0)?)?;
                let (new, cmp) = (l.get(arg(6)?)?, l.get(arg(7)?)?);
                let r = atomic(l, arg(2)?, AtomOp::Exch, false, new, Some(cmp))?;
                l.vals.insert(arg(1)?, r);
            }
            op::ATOMIC_STORE => {
                let v = l.get(arg(3)?)?;
                atomic(l, arg(0)?, AtomOp::Exch, false, v, None)?;
            }
            op::EXT_INST => {
                if Some(arg(2)?) != l.glsl || arg(3)? != GLSL_FMA {
                    return Err(Error::Unsupported(opc));
                }
                let (x, y, z) = (l.get(arg(4)?)?, l.get(arg(5)?)?, l.get(arg(6)?)?);
                if l.is_f16(arg(0)?) {
                    let v = l.half_op(H2::Fma, x, y, Some(z))?;
                    l.vals.insert(arg(1)?, v);
                } else {
                    let (a, b) = l.ab(x, y)?;
                    let c = l.reg(z)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Ffma { d, a, b, c });
                    l.vals.insert(arg(1)?, Val::R(d));
                }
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
                if let Some(Ty::Array { .. } | Ty::Struct { .. }) = l.tys.get(&pointee) {
                    // Arrays live in local memory (LDL/STL), where an index may be dynamic.
                    let bytes = l.local_size_of(pointee)?;
                    let off = l.local_arr_bytes;
                    l.local_arr_bytes = off.checked_add(bytes).filter(|&b| b <= 1 << 20).ok_or(Error::Shape("local arrays over 1 MiB"))?;
                    l.vals.insert(id, Val::LocalPtr { ty: pointee, off, dynamic: VRZ });
                    continue;
                }
                let n = match l.tys.get(&pointee) {
                    Some(Ty::Vector { n }) => *n,
                    // A condition is kept as 0 or 1.
                    Some(Ty::Int { width: 8 | 16 | 32, .. }) | Some(Ty::Float { width: 16 | 32 }) | Some(Ty::Bool) => 1,
                    // 64-bit integers and buffer addresses.
                    _ if l.is_i64(pointee) => 2,
                    _ => return Err(Error::Shape("local variable of this type (stage V2)")),
                };
                if !(1..=4).contains(&n) {
                    return Err(Error::Shape("vector size"));
                }
                // Inlined callees reuse ids: a second call gets fresh registers.
                let regs: Vec<VReg> = (0..n).map(|_| (l.val(1), 0)).collect();
                l.fvars.insert(id, regs);
                l.vals.insert(id, Val::VarPtr { var: id, comp: ALL });
            }
            TRACE_STORE => {
                let slot = l.consts.get(&arg(2)?).and_then(|s| TRACE_IN.iter().position(|t| u32::from(*t) == *s));
                let v = l.get(arg(3)?)?;
                let q = l.val(4);
                for k in 0..4 {
                    let s = l.src(Lower::comp(v, k as usize))?;
                    l.emit(OpR::Mov { d: (q, k), s });
                }
                l.trace_in[slot.ok_or(Error::Shape("a slot of the ray tracing cores"))?] = (q, 0);
            }
            TRACE_GO => {
                if l.pred.is_some() {
                    return Err(Error::Shape("a trace under a condition"));
                }
                let first = l.cond(arg(2)?)?;
                l.trace_at = Some(l.code.len());
                let s = core::mem::replace(&mut l.trace_in, [VRZ; 8]);
                l.emit(OpR::Trace { s, d: [VRZ; 6], first });
            }
            TRACE_LOAD => {
                let slot = l.consts.get(&arg(2)?).and_then(|s| TRACE_OUT.iter().position(|t| u32::from(*t) == *s));
                let bad = Error::Shape("a slot of the ray tracing cores");
                let (slot, at) = (slot.ok_or(bad)?, l.trace_at.ok_or(bad)?);
                let q = l.val(4);
                if let OpR::Trace { d, .. } = &mut l.code[at].op {
                    d[slot] = (q, 0);
                }
                l.vals.insert(arg(1)?, Val::Vec { n: 4, r: [0, 1, 2, 3].map(|k| (q, k)) });
            }
            op::FUNCTION_CALL => {
                let (id, f) = (arg(1)?, arg(2)?);
                let (params, callee_body) = funcs.get(&f).ok_or(Error::BadId(f))?;
                if params.len() != a.len() - 3 {
                    return Err(Error::Shape("call arguments"));
                }
                if l.depth >= 8 {
                    return Err(Error::Shape("calls nested too deep (recursion?)"));
                }
                for (p, arg_id) in params.iter().zip(&a[3..]) {
                    let v = l.get(*arg_id)?;
                    l.vals.insert(*p, v);
                    if let Some(&t) = l.id_ty.get(arg_id) {
                        l.id_ty.insert(*p, t);
                    }
                    match l.addrs.get(arg_id).copied() {
                        Some(at) => l.addrs.insert(*p, at),
                        None => l.addrs.remove(p),
                    };
                }
                l.depth += 1;
                let r = run_body(l, funcs, callee_body, true)?;
                l.depth -= 1;
                if let Some(v) = r {
                    l.vals.insert(id, v);
                }
            }
            op::U_CONVERT | op::S_CONVERT => {
                // Integer width changes. Narrow values are already extended by their own
                // signedness; widening re-extends by the instruction's, narrowing cuts.
                let (to, from) = (l.narrow(arg(0)?), l.narrow(l.type_of(arg(2)?)?));
                let x = l.get(arg(2)?)?;
                let signed = opc == op::S_CONVERT;
                let v = match (from, to) {
                    // Widening by the value's own extension: already in its register.
                    (Some((_, s)), None) if s == signed => x,
                    (Some((fb, s)), Some((tb, ts))) if tb > fb && s == signed && ts == signed => x,
                    (Some((bits, _)), None) => l.extend(x, bits, signed)?,
                    (Some((fb, _)), Some((tb, ts))) if tb > fb => {
                        let w = l.extend(x, fb, signed)?;
                        l.extend(w, tb, ts)?
                    }
                    (_, Some((bits, s))) => l.extend(x, bits, s)?,
                    (None, None) => x,
                };
                l.vals.insert(arg(1)?, v);
            }
            op::CONVERT_U_TO_F => {
                let v = l.get(arg(2)?)?;
                let r = l.lanes(v, v, |l, x, _| l.u32_to_f32(x))?;
                l.vals.insert(arg(1)?, r);
            }
            // Debug information.
            op::SOURCE | op::SOURCE_EXTENSION | op::NAME | op::MEMBER_NAME | op::LINE | op::NO_LINE => {}
            other => return Err(Error::Unsupported(other)),
        }
        // 8- and 16-bit results wrap at their width: back to the canonical extension.
        if matches!(
            opc,
            op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::SHIFT_LEFT_LOGICAL
                | op::NOT
                | op::S_NEGATE
                | op::BITCAST
                | op::S_DIV
                | op::S_REM
                | op::S_MOD
        ) {
            if let Some((bits, signed)) = l.narrow(arg(0)?) {
                let v = l.get(arg(1)?)?;
                let v = l.extend(v, bits, signed)?;
                l.vals.insert(arg(1)?, v);
            }
        }
        if matches!(opc, op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC) {
            if let Some((_, signed)) = l.narrow(arg(0)?) {
                if signed != (opc == op::SHIFT_RIGHT_ARITHMETIC) {
                    return Err(Error::Shape("8/16-bit shift right of the other signedness"));
                }
            }
        }
    }
    Ok(None)
}


/// Predicates an instruction names, as [`hulls`] wants them. A predicated write keeps the
/// old value where it does not run; only a boolean phi (`@c PLOP3 p = a`) is written so
/// where a lane may read that.
fn pred_refs(vi: &VInstr, f: &mut dyn FnMut(usize, Option<bool>)) {
    let mut add = |p: Pred, r: Option<bool>| {
        if p < VP_USER_MAX {
            f(p as usize, r)
        }
    };
    if let Some((p, _)) = vi.pred {
        add(p, Some(true));
    }
    let partial = vi.pred.is_some() && matches!(vi.op, OpR::Plop3 { lut: 0xf0, .. });
    vi.op.preds(&mut |p, def| add(p, if !def { Some(true) } else { (!partial).then_some(false) }));
}

fn phys_pred(map: &[u8], p: Pred) -> Pred {
    match p {
        VPT => sm86::PT,
        P_DIV => 6,
        P_DIV_BIG => 5,
        P_DIV_FIX => 4,
        v => map[v as usize] as Pred,
    }
}

/// Bitset tracking free physical register slots with an inline 256-slot fast path
/// (covers all 255 SM86 GPRs and 7 predicates with zero heap allocation).
enum FreeWords {
    Inline([u64; 4], usize),
    Heap(Vec<u64>),
}

impl FreeWords {
    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline(arr, n) => &arr[..*n],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(arr, n) => &mut arr[..*n],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

struct FreeSet {
    words: FreeWords,
    slots: usize,
    /// Lower bound: every word strictly below `hint` is known to be `0` (all occupied).
    hint: usize,
}

impl FreeSet {
    fn new(slots: usize) -> Self {
        let nwords = slots.div_ceil(64);
        let mut words = if nwords <= 4 {
            FreeWords::Inline([u64::MAX; 4], nwords)
        } else {
            FreeWords::Heap(alloc::vec![u64::MAX; nwords])
        };
        if nwords > 0 {
            let rem = slots & 63;
            if rem != 0 {
                words.as_mut_slice()[nwords - 1] = (1u64 << rem) - 1;
            }
        }
        Self { words, slots, hint: 0 }
    }

    #[inline]
    fn find_aligned(&mut self, w: usize, align: usize) -> Option<usize> {
        let words = self.words.as_slice();
        match w {
            1 => {
                for (off, &m) in words[self.hint..].iter().enumerate() {
                    if m != 0 {
                        let wi = self.hint + off;
                        self.hint = wi;
                        return Some((wi << 6) + m.trailing_zeros() as usize);
                    }
                }
                self.hint = words.len();
                None
            }
            2 => {
                for (off, &m) in words[self.hint..].iter().enumerate() {
                    let pairs = m & (m >> 1) & 0x5555_5555_5555_5555;
                    if pairs != 0 {
                        return Some(((self.hint + off) << 6) + pairs.trailing_zeros() as usize);
                    }
                }
                None
            }
            4 => {
                for (off, &m) in words[self.hint..].iter().enumerate() {
                    let p2 = m & (m >> 1);
                    let quads = p2 & (p2 >> 2) & 0x1111_1111_1111_1111;
                    if quads != 0 {
                        return Some(((self.hint + off) << 6) + quads.trailing_zeros() as usize);
                    }
                }
                None
            }
            _ => {
                let start = self.hint << 6;
                let mut r = start.div_ceil(align) * align;
                while r + w <= self.slots {
                    if self.is_range_free(r, w) {
                        return Some(r);
                    }
                    r += align;
                }
                None
            }
        }
    }

    #[inline]
    fn is_range_free(&self, r: usize, w: usize) -> bool {
        let words = self.words.as_slice();
        let mut rem = w;
        let mut pos = r;
        while rem > 0 {
            let wi = pos >> 6;
            let bit = pos & 63;
            let take = rem.min(64 - bit);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            if (words[wi] & mask) != mask {
                return false;
            }
            pos += take;
            rem -= take;
        }
        true
    }

    #[inline]
    fn mark_used(&mut self, r: usize, w: usize) {
        let words = self.words.as_mut_slice();
        if w == 1 {
            words[r >> 6] &= !(1u64 << (r & 63));
            return;
        }
        if w == 2 && (r & 63) <= 62 {
            words[r >> 6] &= !(0b11u64 << (r & 63));
            return;
        }
        if w == 4 && (r & 63) <= 60 {
            words[r >> 6] &= !(0b1111u64 << (r & 63));
            return;
        }
        let mut rem = w;
        let mut pos = r;
        while rem > 0 {
            let wi = pos >> 6;
            let bit = pos & 63;
            let take = rem.min(64 - bit);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            words[wi] &= !mask;
            pos += take;
            rem -= take;
        }
    }

    #[inline]
    fn mark_free(&mut self, r: usize, w: usize) {
        let wi0 = r >> 6;
        if wi0 < self.hint {
            self.hint = wi0;
        }
        let words = self.words.as_mut_slice();
        if w == 1 {
            words[wi0] |= 1u64 << (r & 63);
            return;
        }
        if w == 2 && (r & 63) <= 62 {
            words[wi0] |= 0b11u64 << (r & 63);
            return;
        }
        if w == 4 && (r & 63) <= 60 {
            words[wi0] |= 0b1111u64 << (r & 63);
            return;
        }
        let mut rem = w;
        let mut pos = r;
        while rem > 0 {
            let wi = pos >> 6;
            let bit = pos & 63;
            let take = rem.min(64 - bit);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            words[wi] |= mask;
            pos += take;
            rem -= take;
        }
    }
}

/// Linear scan over `first..=last` ranges, `slots` registers wide. Uses a flat
/// intrusive start list (`head` + `next`), min-heap expiration, and inline 4x`u64`
/// free-slot bitset with exact register-assignment parity.
fn scan_with_fn<F: Fn(usize) -> usize>(
    ranges: &[Option<(usize, usize)>],
    widths: F,
    slots: usize,
    len: usize,
) -> Result<(Vec<u8>, usize), Error> {
    const NONE: u32 = u32::MAX;
    let n = ranges.len();
    if n == 0 {
        return Ok((Vec::new(), 0));
    }
    assert!(n < NONE as usize, "too many virtual registers");

    let mut head = alloc::vec![NONE; len + 1];
    let mut next = alloc::vec![NONE; n];
    // Push in reverse so walking `head[pc]` via `next[v]` visits virtual regs in ascending order.
    for v in (0..n).rev() {
        if let Some((a, _)) = ranges[v] {
            next[v] = head[a];
            head[a] = v as u32;
        }
    }

    let mut phys = alloc::vec![0u8; n];
    let mut free = FreeSet::new(slots);
    // Pack `(expire_pc, r, w)` into a single `u64` when `r, w < 4096` (covers all
    // GPU register files up to 4095 slots with 1-instruction heap comparisons).
    assert!(slots <= 4095 && len < (1usize << 39), "linear scan dimensions out of range");
    let mut expire: BinaryHeap<Reverse<u64>> =
        BinaryHeap::with_capacity(slots.min(n.saturating_add(1)));
    let mut high = 0usize;

    for (i, &h) in head.iter().enumerate() {
        if h == NONE {
            continue;
        }
        // Values last used here (or earlier) give up their registers; one starting here may
        // reuse them, as an instruction reads its sources before writing its result.
        while let Some(&Reverse(packed)) = expire.peek() {
            let exp = (packed >> 24) as usize;
            if exp > i {
                break;
            }
            expire.pop();
            let r = ((packed >> 12) & 0xfff) as usize;
            let w = (packed & 0xfff) as usize;
            free.mark_free(r, w);
        }
        let mut cur = h;
        while cur != NONE {
            let v = cur as usize;
            cur = next[v];
            let w = widths(v);
            if w == 0 {
                continue;
            }
            let align = if w >= 2 { w.min(4) } else { 1 };
            let r = free.find_aligned(w, align).ok_or(Error::Shape(OUT_OF_REGS))?;
            free.mark_used(r, w);
            let Some((a, b)) = ranges[v] else { continue };
            let expire_pc = b.max(a.saturating_add(1));
            let packed = ((expire_pc as u64) << 24) | ((r as u64) << 12) | (w as u64);
            expire.push(Reverse(packed));
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high))
}

/// Linear scan over `first..=last` ranges, `slots` registers wide. Returns each
/// value's first register and the highest register used.
#[doc(hidden)]
pub fn scan(ranges: &[Option<(usize, usize)>], widths: &dyn Fn(usize) -> usize, slots: usize, len: usize) -> Result<(Vec<u8>, usize), Error> {
    scan_with_fn(ranges, widths, slots, len)
}

#[derive(Clone, Copy)]
enum Reorder {
    Latency,
    Pressure(usize),
    None,
}

/// Half of the 48 warps a GA10x SM can hold.
const MIN_RESIDENT_WARPS: u32 = 24;

/// One lowering of a kernel: bytes spilled, resident warps, conditions kept in registers,
/// registers, instructions, and the code itself.
type Tried = (u32, u32, u32, u32, usize, Vec<VInstr>, DenseIdMap<usize>, Vec<Instr>);

/// The first of `tried` that spills least and leaves enough warps resident.
fn latency_pick(tried: &[Tried]) -> usize {
    let least = tried.iter().map(|t| t.0).min().unwrap_or(0);
    let enough = tried.iter().filter(|t| t.0 == least).map(|t| t.1).max().unwrap_or(0).min(MIN_RESIDENT_WARPS);
    tried.iter().position(|t| t.0 == least && t.1 >= enough).unwrap_or(0)
}

/// List scheduling before allocation, where only true dependences constrain the
/// order (after allocation, reused registers add false ones). Blocks are the runs
/// between branch targets and control flow, so positions of labels and loops stay.
fn reorder_virtual(
    code: &mut [VInstr],
    label_at: &DenseIdMap<usize>,
    loops: &[(usize, usize)],
    arms: bool,
    load_latency: u32,
    reg_limit: Option<usize>,
) {
    // With `arms`, only branch targets split blocks: an `if`'s arms are predicated
    // straight-line code, so their loads can issue together (the dependences already
    // treat a predicated write as keeping the old value).
    let labels: Vec<bool> = if arms {
        let mut m = alloc::vec![false; code.len()];
        for vi in code.iter() {
            if let Some(t) = vi.target {
                if let Some(&at) = label_at.get(&t) {
                    if at < code.len() {
                        m[at] = true;
                    }
                }
            }
        }
        m
    } else {
        label_mask(code.len(), label_at)
    };
    let key = |r: VReg, k: u8| (r.0 as u64) << 8 | (r.1 + k) as u64;

    // Precompute sorted register/predicate touch spans once when pressure-aware scheduling
    // is active, replacing per-block O(N) `BTreeSet` rebuilds with O(1) span checks.
    struct RegSpan {
        key: u64,
        first_touch: usize,
        last_read: usize,
        read_off: u32,
        read_end: u32,
    }
    struct PredSpan {
        key: u64,
        first_touch: usize,
        last_read: Option<usize>,
    }
    let mut r_spans: Vec<RegSpan> = Vec::new();
    let mut r_read_pcs: Vec<u32> = Vec::new();
    let mut p_spans: Vec<PredSpan> = Vec::new();
    let mut block_r_mark: Vec<u32> = Vec::new();
    let mut block_p_mark: Vec<u32> = Vec::new();
    let mut block_stamp = 0u32;
    let mut lor: Vec<u64> = Vec::new();
    let mut lop: Vec<u64> = Vec::new();

    if reg_limit.is_some() {
        let mut r_ev: Vec<(u64, u32, bool)> = Vec::with_capacity(code.len().saturating_mul(3));
        let mut p_ev: Vec<(u64, u32, bool)> = Vec::with_capacity(code.len());
        for (pc, vi) in code.iter().enumerate() {
            let pc32 = pc as u32;
            vi.op.regs(&mut |r: VReg, def, w| {
                if r != VRZ {
                    for k in 0..w {
                        r_ev.push((key(r, k), pc32, !def));
                    }
                }
            });
            if let Some((p, _)) = vi.pred {
                if p < VP_USER_MAX {
                    p_ev.push((p as u64, pc32, true));
                }
            }
            vi.op.preds(&mut |p, def| {
                if p < VP_USER_MAX {
                    p_ev.push((p as u64, pc32, !def));
                }
            });
        }
        r_ev.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut idx = 0;
        while idx < r_ev.len() {
            let k = r_ev[idx].0;
            let first_touch = r_ev[idx].1 as usize;
            let read_off = r_read_pcs.len() as u32;
            let mut last_read = 0usize;
            while idx < r_ev.len() && r_ev[idx].0 == k {
                let pc = r_ev[idx].1;
                if r_ev[idx].2 {
                    if r_read_pcs.len() as u32 == read_off || r_read_pcs.last().copied() != Some(pc) {
                        r_read_pcs.push(pc);
                    }
                    last_read = pc as usize;
                }
                idx += 1;
            }
            let read_end = r_read_pcs.len() as u32;
            r_spans.push(RegSpan { key: k, first_touch, last_read, read_off, read_end });
        }
        p_ev.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut idx = 0;
        while idx < p_ev.len() {
            let k = p_ev[idx].0;
            let first_touch = p_ev[idx].1 as usize;
            let mut last_read = None;
            while idx < p_ev.len() && p_ev[idx].0 == k {
                if p_ev[idx].2 {
                    last_read = Some(p_ev[idx].1 as usize);
                }
                idx += 1;
            }
            p_spans.push(PredSpan { key: k, first_touch, last_read });
        }
        block_r_mark.resize(r_spans.len(), 0);
        block_p_mark.resize(p_spans.len(), 0);
    }

    let mut start = 0;
    while start < code.len() {
        if sched::pinned_op(&code[start].op) {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < code.len() && !sched::pinned_op(&code[end].op) && !labels[end] {
            end += 1;
        }
        if end - start < 2 {
            start = end;
            continue;
        }
        let nodes: Vec<sched::Node> = code[start..end]
            .iter()
            .map(|vi| {
                let mut n = sched::Node::new(&vi.op, load_latency);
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
                vi.op.preds(&mut |p, def| {
                    if p != VPT {
                        if def {
                            n.pred_writes.push(p as u64);
                            if vi.pred.is_some() {
                                n.pred_reads.push(p as u64);
                            }
                        } else {
                            n.pred_reads.push(p as u64);
                        }
                    }
                });
                n
            })
            .collect();
        let order = match reg_limit {
            None => sched::order(&nodes),
            Some(limit) => {
                block_stamp += 1;
                for nd in &nodes {
                    for &k in nd.reads.iter().chain(&nd.writes) {
                        if let Ok(pos) = r_spans.binary_search_by_key(&k, |s| s.key) {
                            block_r_mark[pos] = block_stamp;
                        }
                    }
                    for &k in nd.pred_reads.iter().chain(&nd.pred_writes) {
                        if k < VP_USER_MAX as u64 {
                            if let Ok(pos) = p_spans.binary_search_by_key(&k, |s| s.key) {
                                block_p_mark[pos] = block_stamp;
                            }
                        }
                    }
                }
                let min_loop_ls = loops
                    .iter()
                    .filter(|&&(ls, le)| ls <= start && end <= le)
                    .map(|&(ls, _)| ls)
                    .min()
                    .unwrap_or(start);
                let mut live_through_r = 0usize;
                lor.clear();
                for (pos, sp) in r_spans.iter().enumerate() {
                    let in_block = block_r_mark[pos] == block_stamp;
                    let in_before = sp.first_touch < start;
                    if (!in_block && !in_before) || sp.read_off == sp.read_end {
                        continue;
                    }
                    let in_after = sp.last_read >= end
                        || (min_loop_ls < start && {
                            let pcs = &r_read_pcs[sp.read_off as usize..sp.read_end as usize];
                            let idx = pcs.partition_point(|&pc| (pc as usize) < min_loop_ls);
                            idx < pcs.len() && (pcs[idx] as usize) < start
                        });
                    if in_after {
                        if in_block {
                            lor.push(sp.key);
                        } else {
                            live_through_r += 1;
                        }
                    }
                }
                let mut live_through_p = 0usize;
                lop.clear();
                for (pos, sp) in p_spans.iter().enumerate() {
                    let in_block = block_p_mark[pos] == block_stamp;
                    let in_before = sp.first_touch < start;
                    if !in_block && !in_before {
                        continue;
                    }
                    if sp.last_read.is_some_and(|lr| lr >= end) {
                        if in_block {
                            lop.push(sp.key);
                        } else {
                            live_through_p += 1;
                        }
                    }
                }
                sched::order_pressured(&nodes, limit, USER_PREDS as usize, live_through_r, live_through_p, &lor, &lop)
            }
        };
        let block: Vec<VInstr> = order.iter().map(|&i| code[start + i]).collect();
        code[start..end].copy_from_slice(&block);
        start = end;
    }
}

/// Work whose results nobody reads becomes `Nop`, until nothing more goes: pure ALU
/// work, loads and conditions (stores, barriers, shuffles' partners and control flow
/// stay). A register is dead when no instruction reads any word of it.
fn dead_code(code: &mut [VInstr], nvals: usize, label_at: &DenseIdMap<usize>) {
    let labels = label_mask(code.len(), label_at);
    let removable = |op: &OpR<VReg>| {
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
                | OpR::I2fRp { .. }
                | OpR::F2iU32 { .. }
                | OpR::Mufu { .. }
                | OpR::S2r { .. }
                | OpR::Ald { .. }
                | OpR::Ipa { .. }
                | OpR::Fswzadd { .. }
                | OpR::Ldg { .. }
                | OpR::Lds { .. }
                | OpR::Isetp { .. }
                | OpR::Fsetp { .. }
                | OpR::Plop3 { .. }
                | OpR::Sel { .. }
                | OpR::Imnmx { .. }
                | OpR::F2iS32 { .. }
                | OpR::Frnd { .. }
                | OpR::Ldl { .. }
                | OpR::Iadd3Co { .. }
                | OpR::ImadX { .. }
                | OpR::IsetpEx { .. }
                | OpR::Shf64 { .. }
                | OpR::Tex { .. }
                | OpR::Txq { .. }
                | OpR::Suld { .. }
        )
    };
    let mut defs = alloc::vec![0u32; nvals];
    let mut reads = alloc::vec![0u32; nvals];
    let mut wide = alloc::vec![false; nvals];
    let mut pred_read = PredReadSet::new();
    // Per-block backward dead-overwrite state: 0=none, 1=uncond, 2=single pred, 3=ambiguous.
    let mut ow_stamp = alloc::vec![0u32; nvals];
    let mut ow_kind = alloc::vec![0u8; nvals];
    let mut ow_pred = alloc::vec![(0u16, false); nvals];
    let mut stamp = 0u32;
    loop {
        def_counts_into(code, &mut defs, &mut reads, &mut wide);
        pred_read.clear();
        for vi in code.iter() {
            if let Some((p, _)) = vi.pred {
                pred_read.set(p);
            }
            vi.op.preds(&mut |p, def| {
                if !def {
                    pred_read.set(p);
                }
            });
        }
        let mut changed = false;
        for vi in code.iter_mut() {
            // An atomic add, min or max whose old value nobody reads is a reduction.
            if let OpR::Atomg { d, addr, off, data, op, signed } = vi.op {
                if d != VRZ && reads[d.0 as usize] == 0 && op != AtomOp::Exch {
                    vi.op = OpR::Red { addr, data, off, op, signed };
                    changed = true;
                }
            }
            if !removable(&vi.op) {
                continue;
            }
            let mut live = false;
            vi.op.regs(&mut |r: VReg, def, _| live |= def && r != VRZ && reads[r.0 as usize] > 0);
            vi.op.preds(&mut |p, def| {
                if def {
                    live |= p == VPT || pred_read.get(p);
                }
            });
            if !live {
                *vi = VInstr { pred: None, op: OpR::Nop, target: None };
                changed = true;
            }
        }
        // A write overwritten in the same block before anything reads it (a variable
        // assigned on every trip of an unrolled loop, its first value never read).
        let mut start = 0;
        while start < code.len() {
            if sched::pinned_op(&code[start].op) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < code.len() && !labels[end] && !sched::pinned_op(&code[end].op) {
                end += 1;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                ow_stamp.fill(0);
                stamp = 1;
            }
            for i in (start..end).rev() {
                let eligible = removable(&code[i].op)
                    && !matches!(
                        code[i].op,
                        OpR::Isetp { .. } | OpR::Fsetp { .. } | OpR::Plop3 { .. } | OpR::Iadd3Co { .. } | OpR::IsetpEx { .. }
                    );
                if eligible {
                    let mut dst = None;
                    let mut n = 0;
                    code[i].op.regs(&mut |r: VReg, def, w| {
                        if def {
                            n += 1;
                            dst = (w == 1 && r.1 == 0 && r != VRZ).then_some(r.0);
                        }
                    });
                    if let (Some(v), 1) = (dst, n) {
                        let vi_pred = code[i].pred;
                        let st = if ow_stamp[v as usize] == stamp { ow_kind[v as usize] } else { 0 };
                        let dead = match st {
                            1 => true,
                            2 => vi_pred == Some(ow_pred[v as usize]),
                            3 => {
                                let mut k = i + 1;
                                let mut d = false;
                                while k < end {
                                    if touches(&code[k], v, false) {
                                        break;
                                    }
                                    let covers = code[k].pred.is_none() || code[k].pred == vi_pred;
                                    if touches(&code[k], v, true) && covers {
                                        let mut whole = false;
                                        code[k].op.regs(&mut |r: VReg, def, w| whole |= def && r.0 == v && w == 1 && r.1 == 0);
                                        d = whole;
                                        break;
                                    }
                                    k += 1;
                                }
                                d
                            }
                            _ => false,
                        };
                        if dead {
                            code[i] = VInstr { pred: None, op: OpR::Nop, target: None };
                            changed = true;
                            continue;
                        }
                    }
                }
                let p_opt = code[i].pred;
                code[i].op.regs(&mut |r: VReg, def, w| {
                    if !def || r == VRZ {
                        return;
                    }
                    let vi = r.0 as usize;
                    if w == 1 && r.1 == 0 {
                        match p_opt {
                            None => {
                                ow_stamp[vi] = stamp;
                                ow_kind[vi] = 1;
                            }
                            Some(p) => {
                                let cur = if ow_stamp[vi] == stamp { ow_kind[vi] } else { 0 };
                                match cur {
                                    0 => {
                                        ow_stamp[vi] = stamp;
                                        ow_kind[vi] = 2;
                                        ow_pred[vi] = p;
                                    }
                                    2 if ow_pred[vi] != p => {
                                        ow_kind[vi] = 3;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    } else {
                        ow_stamp[vi] = stamp;
                        ow_kind[vi] = 0;
                    }
                });
                code[i].op.regs(&mut |r: VReg, def, _| {
                    if !def && r != VRZ {
                        ow_stamp[r.0 as usize] = stamp;
                        ow_kind[r.0 as usize] = 0;
                    }
                });
            }
            start = end;
        }
        if !changed {
            break;
        }
    }
}

/// code[i], in the loop s..e, has its result read once, and each register it reads is
/// made before the loop and read again elsewhere in it: then keeping it in the loop costs
/// no register at all.
fn stays_cheap(code: &[VInstr], def_at: &[Vec<usize>], read_pcs: &[Vec<usize>], i: usize, s: usize, e: usize) -> bool {
    let mut d = None;
    let mut ins = Vec::new();
    code[i].op.regs(&mut |r: VReg, def, _| {
        if r != VRZ {
            if def { d = Some(r.0) } else { ins.push(r.0) }
        }
    });
    let Some(d) = d else { return false };
    let mut d_reads = 0usize;
    for &pc in &read_pcs[d as usize] {
        code[pc].op.regs(&mut |r: VReg, def, _| d_reads += (!def && r.0 == d && r != VRZ) as usize);
    }
    if d_reads != 1 {
        return false;
    }
    ins.iter().all(|&v| {
        def_at[v as usize].iter().all(|&k| k < s)
            && read_pcs[v as usize].iter().any(|&pc| pc >= s && pc <= e && pc != i)
    })
}

/// Loop-invariant code motion: pure ALU work in a loop (predicated or not) whose inputs are
/// all made outside it (or by work already hoisted) runs once, just before the loop's
/// BSSY. Repeated so work leaves nested loops one level at a time.
/// Whether every read of what `code[i]` writes is in `i + 1..e`, under `code[i]`'s
/// predicate, with that predicate not written in between.
fn read_under_own_pred(code: &[VInstr], read_pcs: &[Vec<usize>], i: usize, e: usize) -> bool {
    let Some((p, _)) = code[i].pred else { return true };
    let mut d = Vec::new();
    code[i].op.regs(&mut |r: VReg, def, _| {
        if def && r != VRZ {
            d.push(r.0);
        }
    });
    // Track prefix count of predicate writes to avoid re-scanning `i+1..k` per read.
    let mut max_read = i;
    for &v in &d {
        for &k in &read_pcs[v as usize] {
            if k <= i || k >= e || code[k].pred != code[i].pred {
                return false;
            }
            if k > max_read {
                max_read = k;
            }
        }
    }
    let pu = p as usize;
    for vi in &code[i + 1..=max_read] {
        let mut p_written = false;
        pred_refs(vi, &mut |q, read| p_written |= read != Some(true) && q == pu);
        if p_written {
            return false;
        }
    }
    true
}

fn hoist_invariants(code: &mut Vec<VInstr>, nvals: usize, label_at: &mut DenseIdMap<usize>, loops: &mut Vec<(usize, usize)>, predicated: bool, light: bool) -> bool {
    // `light`: leave in the loop cheap work read once whose inputs stay live across the
    // loop anyway. Hoisted, it would hold one more register through the whole loop for
    // one instruction saved per trip.
    let cheap = |op: &OpR<VReg>| {
        matches!(op, OpR::Mov { .. } | OpR::Iadd3 { .. } | OpR::Lop3 { .. } | OpR::Shf { .. } | OpR::Imad { .. })
    };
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
                | OpR::Imnmx { .. }
        )
    };
    if loops.is_empty() {
        return false;
    }
    let mut moved_any = false;
    let mut def_at: Vec<Vec<usize>> = alloc::vec![Vec::new(); nvals];
    let mut read_pcs: Vec<Vec<usize>> = alloc::vec![Vec::new(); nvals];
    let mut last_read = alloc::vec![0usize; nvals];
    for _ in 0..4 {
        for v in def_at.iter_mut() {
            v.clear();
        }
        for v in read_pcs.iter_mut() {
            v.clear();
        }
        last_read.fill(0);
        for (i, vi) in code.iter().enumerate() {
            vi.op.regs(&mut |r: VReg, def, _| {
                if r == VRZ {
                    return;
                }
                let idx = r.0 as usize;
                if def {
                    if def_at[idx].last().copied() != Some(i) {
                        def_at[idx].push(i);
                    }
                } else {
                    if read_pcs[idx].last().copied() != Some(i) {
                        read_pcs[idx].push(i);
                    }
                    last_read[idx] = i;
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
        let skip = skips(code, label_at);
        let mut to: Vec<Option<usize>> = alloc::vec![None; code.len()];
        let mut any = false;
        for i in 0..code.len() {
            let Some((s, e)) = inner[i] else { continue };
            let vi = code[i];
            if !pure(&vi.op) || (vi.pred.is_some() && !(predicated && read_under_own_pred(code, &read_pcs, i, e))) {
                continue;
            }
            if light && cheap(&vi.op) && stays_cheap(code, &def_at, &read_pcs, i, s, e) {
                continue;
            }
            let mut ok = true;
            let mut ndefs = 0;
            let nested = loops.iter().any(|&(a, b)| a < s && e < b);
            vi.op.regs(&mut |r: VReg, def, _| {
                if r == VRZ {
                    return;
                }
                let at = &def_at[r.0 as usize];
                if def {
                    ndefs += 1;
                    ok &= at.len() == 1 && !(nested && skip[i] <= last_read[r.0 as usize]);
                } else {
                    ok &= at.iter().all(|&d| d < s || d > e || (d < i && to[d] == Some(s)));
                }
            });
            if ok && ndefs == 1 {
                to[i] = Some(s);
                any = true;
            }
        }
        if !any {
            return moved_any;
        }
        moved_any = true;
        // Intrusive bucket lists preserve ascending k order in O(N) instead of O(N^2).
        const NONE: u32 = u32::MAX;
        let mut head = alloc::vec![NONE; code.len()];
        let mut next = alloc::vec![NONE; code.len()];
        for k in (0..code.len()).rev() {
            if let Some(s) = to[k] {
                next[k] = head[s];
                head[s] = k as u32;
            }
        }
        let mut out = Vec::with_capacity(code.len());
        let mut start_new = alloc::vec![0usize; code.len() + 1];
        let mut self_new = alloc::vec![0usize; code.len() + 1];
        for i in 0..code.len() {
            start_new[i] = out.len();
            let mut cur = head[i];
            while cur != NONE {
                out.push(VInstr { pred: None, ..code[cur as usize] });
                cur = next[cur as usize];
            }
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
    moved_any
}

/// Two instructions become one when the first's result feeds only the second, in the
/// same block: FMUL into FADD is FFMA (unless `precise`), and IADD3 into IADD3 uses
/// the third operand.
fn fuse(code: &mut [VInstr], nvals: usize, label_at: &DenseIdMap<usize>, precise: &DenseIdSet) {
    let labels = label_mask(code.len(), label_at);
    let (mut defs, mut reads, wide) = def_counts(code, nvals);
    let mut def_stamp = alloc::vec![0u32; nvals];
    let mut last_def = alloc::vec![0usize; nvals];
    let mut stamp = 1u32;
    for j in 0..code.len() {
        if labels[j] {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                def_stamp.fill(0);
                stamp = 1;
            }
        }
        let source = |t: VReg, defs: &[u32], reads: &[u32], def_stamp: &[u32], last_def: &[usize], stamp: u32, code: &[VInstr]| -> Option<usize> {
            if t == VRZ || t.1 != 0 || wide[t.0 as usize] || defs[t.0 as usize] != 1 || reads[t.0 as usize] != 1 {
                return None;
            }
            let ti = t.0 as usize;
            if def_stamp[ti] != stamp {
                return None;
            }
            let i = last_def[ti];
            let ok = code[i].pred.is_none() || code[i].pred == code[j].pred;
            if !ok {
                return None;
            }
            let mut stable = true;
            code[i].op.regs(&mut |r, def, _| {
                if !def && r != VRZ {
                    let ri = r.0 as usize;
                    if def_stamp[ri] == stamp && last_def[ri] > i {
                        stable = false;
                    }
                }
            });
            stable.then_some(i)
        };
        let fused = match code[j].op {
            OpR::Fadd { d, a, b, neg_b } if !precise.contains(&d.0) => {
                let mul = |i: usize| match code[i].op {
                    OpR::Fmul { d: t, a, b } if !precise.contains(&t.0) => Some((a, b)),
                    _ => None,
                };
                let from_a = source(a, &defs, &reads, &def_stamp, &last_def, stamp, code)
                    .and_then(|i| Some((i, a.0, mul(i)?)));
                let from_b = match b {
                    SrcR::Reg(t) => source(t, &defs, &reads, &def_stamp, &last_def, stamp, code)
                        .and_then(|i| Some((i, t.0, mul(i)?))),
                    _ => None,
                };
                match (from_a, from_b, b) {
                    (Some((i, tv, (a1, b1))), _, SrcR::Reg(y)) if !neg_b => Some((i, tv, OpR::Ffma { d, a: a1, b: b1, c: y })),
                    (_, Some((i, tv, (a1, b1))), _) if !neg_b => Some((i, tv, OpR::Ffma { d, a: a1, b: b1, c: a })),
                    (_, Some((i, tv, (a1, SrcR::Imm(k)))), _) => Some((i, tv, OpR::Ffma { d, a: a1, b: SrcR::Imm(k ^ 0x8000_0000), c: a })),
                    _ => None,
                }
            }
            OpR::Iadd3 { d, a, b, c: VRZ, neg_b: false } => {
                let add = |i: usize| match code[i].op {
                    OpR::Iadd3 { a, b, c: VRZ, neg_b: false, .. } => Some((a, b)),
                    _ => None,
                };
                let from_a = source(a, &defs, &reads, &def_stamp, &last_def, stamp, code)
                    .and_then(|i| Some((i, a.0, add(i)?, b)));
                let from_b = match b {
                    SrcR::Reg(t) => source(t, &defs, &reads, &def_stamp, &last_def, stamp, code)
                        .and_then(|i| Some((i, t.0, add(i)?, SrcR::Reg(a)))),
                    _ => None,
                };
                from_a.or(from_b).and_then(|(i, tv, (a1, b1), other)| {
                    let op = match (b1, other) {
                        (SrcR::Imm(x), SrcR::Imm(y)) => OpR::Iadd3 { d, a: a1, b: SrcR::Imm(x.wrapping_add(y)), c: VRZ, neg_b: false },
                        (b1, SrcR::Reg(o)) => OpR::Iadd3 { d, a: a1, b: b1, c: o, neg_b: false },
                        (SrcR::Reg(r1), o) => OpR::Iadd3 { d, a: a1, b: o, c: r1, neg_b: false },
                        _ => return None,
                    };
                    Some((i, tv, op))
                })
            }
            _ => None,
        };
        if let Some((i, tv, op)) = fused {
            code[j].op = op;
            code[i] = VInstr { pred: None, op: OpR::Nop, target: None };
            defs[tv as usize] = 0;
            reads[tv as usize] = 0;
        }
        if sched::pinned_op(&code[j].op) {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                def_stamp.fill(0);
                stamp = 1;
            }
        } else {
            code[j].op.regs(&mut |r: VReg, def, _| {
                if def && r != VRZ {
                    let ri = r.0 as usize;
                    def_stamp[ri] = stamp;
                    last_def[ri] = j;
                }
            });
        }
    }
}

fn def_counts_into(code: &[VInstr], defs: &mut [u32], reads: &mut [u32], wide: &mut [bool]) {
    defs.fill(0);
    reads.fill(0);
    wide.fill(false);
    for vi in code {
        vi.op.regs(&mut |r: VReg, def, w| {
            if r != VRZ {
                let v = r.0 as usize;
                wide[v] |= w > 1 || r.1 > 0;
                if def { defs[v] += 1 } else { reads[v] += 1 }
            }
        });
    }
}

fn def_counts(code: &[VInstr], nvals: usize) -> (Vec<u32>, Vec<u32>, Vec<bool>) {
    let (mut defs, mut reads, mut wide) = (alloc::vec![0u32; nvals], alloc::vec![0u32; nvals], alloc::vec![false; nvals]);
    def_counts_into(code, &mut defs, &mut reads, &mut wide);
    (defs, reads, wide)
}

fn touches(vi: &VInstr, v: u32, want_def: bool) -> bool {
    let mut hit = false;
    vi.op.regs(&mut |r: VReg, def, _| hit |= r.0 == v && r != VRZ && def == want_def);
    hit
}

/// Fast 64-bit hash of `(pred, opcode, normalized operands)` for block-local CSE.
#[inline]
fn cse_hash(pred: Option<(Pred, bool)>, op: &OpR<VReg>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    match pred {
        None => mix(&mut h, 0),
        Some((p, n)) => mix(&mut h, 1 | ((p as u64) << 2) | ((n as u64) << 1)),
    }
    let tag: u64 = match op {
        OpR::Mov { .. } => 1,
        OpR::Imad { signed, .. } => 2 | ((*signed as u64) << 8),
        OpR::Iadd3 { neg_b, .. } => 3 | ((*neg_b as u64) << 8),
        OpR::Lop3 { lut, .. } => 4 | ((*lut as u64) << 8),
        OpR::Shf { right, signed, .. } => 5 | ((*right as u64) << 8) | ((*signed as u64) << 9),
        OpR::Fadd { neg_b, .. } => 6 | ((*neg_b as u64) << 8),
        OpR::Fmul { .. } => 7,
        OpR::Ffma { .. } => 8,
        OpR::Fmnmx { max, .. } => 9 | ((*max as u64) << 8),
        OpR::I2fp { signed, .. } => 10 | ((*signed as u64) << 8),
        OpR::Hadd2F32 { high, .. } => 11 | ((*high as u64) << 8),
        OpR::ImadHi { .. } => 12,
        OpR::ImadWide { signed, .. } => 13 | ((*signed as u64) << 8),
        OpR::ImadWideCb { off, signed, .. } => 14 | ((*signed as u64) << 8) | ((*off as u64) << 16),
        OpR::Imnmx { max, signed, .. } => 15 | ((*max as u64) << 8) | ((*signed as u64) << 9),
        OpR::Ldg { off, mem, .. } => 16 | ((*mem as u64) << 8) | ((*off as u32 as u64) << 16),
        OpR::Lds { off, .. } => 17 | ((*off as u32 as u64) << 16),
        _ => 0,
    };
    mix(&mut h, tag);
    let mix_src = |h: &mut u64, s: &SrcR<VReg>| match *s {
        SrcR::Reg(r) => mix(h, 1 | ((r.0 as u64) << 10) | ((r.1 as u64) << 2)),
        SrcR::Imm(k) => mix(h, 2 | ((k as u64) << 2)),
        SrcR::Cbuf { idx, off } => mix(h, 3 | ((idx as u64) << 2) | ((off as u64) << 18)),
    };
    match op {
        OpR::Mov { s, .. } => mix_src(&mut h, s),
        OpR::Imad { a, b, c, .. } | OpR::Iadd3 { a, b, c, .. } | OpR::Lop3 { a, b, c, .. } | OpR::ImadWide { a, b, c, .. } | OpR::ImadHi { a, b, c, .. } => {
            mix(&mut h, ((a.0 as u64) << 8) | (a.1 as u64));
            mix_src(&mut h, b);
            mix(&mut h, ((c.0 as u64) << 8) | (c.1 as u64));
        }
        OpR::ImadWideCb { a, b, .. } => {
            mix(&mut h, ((a.0 as u64) << 8) | (a.1 as u64));
            mix(&mut h, ((b.0 as u64) << 8) | (b.1 as u64));
        }
        OpR::Shf { a, s, .. } => {
            mix(&mut h, ((a.0 as u64) << 8) | (a.1 as u64));
            mix_src(&mut h, s);
        }
        OpR::Fadd { a, b, .. } | OpR::Fmul { a, b, .. } | OpR::Fmnmx { a, b, .. } | OpR::Imnmx { a, b, .. } => {
            mix(&mut h, ((a.0 as u64) << 8) | (a.1 as u64));
            mix_src(&mut h, b);
        }
        OpR::Ffma { a, b, c, .. } => {
            mix(&mut h, ((a.0 as u64) << 8) | (a.1 as u64));
            mix_src(&mut h, b);
            mix(&mut h, ((c.0 as u64) << 8) | (c.1 as u64));
        }
        OpR::I2fp { s, .. } | OpR::Hadd2F32 { s, .. } => {
            mix(&mut h, ((s.0 as u64) << 8) | (s.1 as u64));
        }
        OpR::Ldg { addr, .. } | OpR::Lds { addr, .. } => {
            mix(&mut h, ((addr.0 as u64) << 8) | (addr.1 as u64));
        }
        _ => {}
    }
    h
}

/// Pure fixed-latency ALU work, the same op on the same inputs, computed twice in one
/// block: the second becomes a copy of the first (copy propagation then removes it).
fn common_subexpressions(code: &mut [VInstr], nvals: usize, label_at: &DenseIdMap<usize>, precise: &mut DenseIdSet) {
    let labels = label_mask(code.len(), label_at);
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
                | OpR::Imnmx { .. }
        )
    };
    let load = |op: &OpR<VReg>| matches!(op, OpR::Ldg { .. } | OpR::Lds { .. });
    let pair = |op: &OpR<VReg>| matches!(op, OpR::ImadWide { .. } | OpR::ImadWideCb { .. });
    let clobbers = |op: &OpR<VReg>| {
        matches!(
            op,
            OpR::Stg { .. } | OpR::Sts { .. } | OpR::BarSync | OpR::Membar { .. } | OpR::CctlIvall | OpR::Atomg { .. } | OpR::AtomgCas { .. } | OpR::Red { .. } | OpR::Atoms { .. } | OpR::AtomsCas { .. } | OpR::Sust { .. } | OpR::Suatom { .. }
        )
    };

    const NONE: u32 = u32::MAX;
    let nbuckets = (code.len().next_power_of_two()).max(64).min(4096);
    let bmask = nbuckets - 1;
    let mut b_stamp = alloc::vec![0u32; nbuckets];
    let mut b_head = alloc::vec![NONE; nbuckets];
    let mut next_cand = alloc::vec![NONE; code.len()];
    let mut cand_dst = alloc::vec![VRZ; code.len()];
    let mut def_stamp = alloc::vec![0u32; nvals];
    let mut last_def = alloc::vec![0usize; nvals];
    let mut rename = alloc::vec![NONE; nvals];
    let mut has_rename = false;
    let mut stamp = 1u32;
    let mut last_clobber: Option<usize> = None;

    for j in 0..code.len() {
        if has_rename {
            code[j].op = code[j].op.map(|r: VReg| {
                if r != VRZ {
                    let t = rename[r.0 as usize];
                    if t != NONE {
                        return (t, r.1);
                    }
                }
                r
            });
        }
        if labels[j] {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                b_stamp.fill(0);
                def_stamp.fill(0);
                stamp = 1;
            }
            last_clobber = None;
        }
        let cj = code[j];
        let is_load = load(&cj.op);
        let is_pure = pure(&cj.op);
        let mut eliminated = false;
        if is_pure || is_load {
            if let Some(dj) = dst(&cj.op) {
                if dj.1 == 0 && (!wide[dj.0 as usize] || pair(&cj.op)) && defs[dj.0 as usize] == 1 {
                    let b = (cse_hash(cj.pred, &cj.op) as usize) & bmask;
                    let mut cur = if b_stamp[b] == stamp { b_head[b] } else { NONE };
                    while cur != NONE {
                        let i = cur as usize;
                        cur = next_cand[i];
                        if is_load && last_clobber.is_some_and(|c| i <= c) {
                            continue;
                        }
                        let ci = code[i];
                        if ci.pred != cj.pred {
                            continue;
                        }
                        let di = cand_dst[i];
                        if ci.op.map(|r: VReg| if r == di { dj } else { r }) != cj.op {
                            continue;
                        }
                        let mut stable = true;
                        cj.op.regs(&mut |r, def, _| {
                            if !def && r != VRZ {
                                let ri = r.0 as usize;
                                if def_stamp[ri] == stamp && last_def[ri] > i {
                                    stable = false;
                                }
                            }
                        });
                        if !stable {
                            continue;
                        }
                        if precise.contains(&dj.0) {
                            precise.insert(di.0);
                        }
                        code[j] = VInstr { pred: None, op: OpR::Nop, target: None };
                        rename[dj.0 as usize] = di.0;
                        has_rename = true;
                        eliminated = true;
                        break;
                    }
                    if !eliminated {
                        cand_dst[j] = dj;
                        if b_stamp[b] != stamp {
                            b_stamp[b] = stamp;
                            b_head[b] = NONE;
                        }
                        next_cand[j] = b_head[b];
                        b_head[b] = j as u32;
                    }
                }
            }
        }
        if !eliminated {
            if clobbers(&cj.op) {
                last_clobber = Some(j);
            }
            if sched::pinned_op(&cj.op) {
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    b_stamp.fill(0);
                    def_stamp.fill(0);
                    stamp = 1;
                }
                last_clobber = None;
            } else {
                cj.op.regs(&mut |r: VReg, def, _| {
                    if def && r != VRZ {
                        let ri = r.0 as usize;
                        def_stamp[ri] = stamp;
                        last_def[ri] = j;
                    }
                });
            }
        }
    }
}

/// `t = f(...); MOV d, t` with `t` used only by the copy: `f` writes `d` directly
/// (an accumulator updated in a loop, a variable assigned a fresh value).
fn coalesce_moves(code: &mut [VInstr], nvals: usize, label_at: &DenseIdMap<usize>) {
    let labels = label_mask(code.len(), label_at);
    let (defs, reads, wide) = def_counts(code, nvals);
    let mut def_stamp = alloc::vec![0u32; nvals];
    let mut last_def = alloc::vec![0usize; nvals];
    let mut touch_stamp = alloc::vec![0u32; nvals];
    let mut last_touch = alloc::vec![0usize; nvals];
    let mut stamp = 1u32;
    for m in 0..code.len() {
        if labels[m] {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                def_stamp.fill(0);
                touch_stamp.fill(0);
                stamp = 1;
            }
        }
        let mut coalesced_k: Option<usize> = None;
        if let OpR::Mov { d, s: SrcR::Reg(t) } = code[m].op {
            if d != VRZ
                && t != VRZ
                && d.1 == 0
                && t.1 == 0
                && !wide[d.0 as usize]
                && !wide[t.0 as usize]
                && defs[t.0 as usize] == 1
                && reads[t.0 as usize] == 1
                && d.0 != t.0
                && def_stamp[t.0 as usize] == stamp
            {
                let k = last_def[t.0 as usize];
                let d_touched_after = touch_stamp[d.0 as usize] == stamp && last_touch[d.0 as usize] > k;
                if !d_touched_after && code[k].pred == code[m].pred && !code[k].op.variable_latency() {
                    let mut ndefs = 0;
                    code[k].op.regs(&mut |_, def, _| ndefs += def as u32);
                    if ndefs == 1 {
                        code[k].op = code[k].op.map(|r: VReg| if r == t { d } else { r });
                        code[m] = VInstr { pred: None, op: OpR::Nop, target: None };
                        def_stamp[d.0 as usize] = stamp;
                        last_def[d.0 as usize] = k;
                        touch_stamp[d.0 as usize] = stamp;
                        last_touch[d.0 as usize] = k;
                        coalesced_k = Some(k);
                    }
                }
            }
        }
        if coalesced_k.is_none() {
            code[m].op.regs(&mut |r: VReg, def, _| {
                if r != VRZ {
                    let ri = r.0 as usize;
                    touch_stamp[ri] = stamp;
                    last_touch[ri] = m;
                    if def {
                        def_stamp[ri] = stamp;
                        last_def[ri] = m;
                    }
                }
            });
        }
    }
}

/// Copy propagation: `MOV d, s` where `d` is written only there goes away and every
/// read of `d` reads `s` instead. Safe when `s` cannot change in between: `s` is written
/// once, before the copy, or (written more than once) not again before the read, with
/// no branch target in between. Dead copies become `Nop`.
fn copy_propagate(code: &mut [VInstr], nvals: usize, label_at: &DenseIdMap<usize>, loops: &[(usize, usize)]) {
    let mut defs = alloc::vec![0u32; nvals];
    let mut first_def = alloc::vec![usize::MAX; nvals];
    let mut wide = alloc::vec![false; nvals];
    let mut def_pcs: Vec<Vec<usize>> = alloc::vec![Vec::new(); nvals];
    let mut reads_of: Vec<Vec<usize>> = alloc::vec![Vec::new(); nvals];
    for (i, vi) in code.iter().enumerate() {
        vi.op.regs(&mut |r: VReg, def, w| {
            if r == VRZ {
                return;
            }
            let ri = r.0 as usize;
            if w > 1 || r.1 > 0 {
                wide[ri] = true;
            }
            if def {
                defs[ri] += 1;
                first_def[ri] = first_def[ri].min(i);
                if def_pcs[ri].last().copied() != Some(i) {
                    def_pcs[ri].push(i);
                }
            } else if reads_of[ri].last().copied() != Some(i) {
                reads_of[ri].push(i);
            }
        });
    }
    let labels = label_mask(code.len(), label_at);
    let pref = label_prefix(&labels);
    let skip = skips(code, label_at);
    let mut ok_reads: Vec<usize> = Vec::new();
    for m in 0..code.len() {
        let OpR::Mov { d, s: SrcR::Reg(s) } = code[m].op else { continue };
        if d == VRZ || s == VRZ || d.1 != 0 || wide[d.0 as usize] || defs[d.0 as usize] != 1 || s.0 == d.0 {
            continue;
        }
        let in_loop = loops.iter().any(|&(a, b)| a <= m && m <= b);
        if code[m].pred.is_some() && in_loop {
            continue;
        }
        let fs = first_def[s.0 as usize];
        let s_once = defs[s.0 as usize] == 1 && fs < m && !loops.iter().any(|&(a, b)| a <= fs && m <= b);
        let mut ok = true;
        ok_reads.clear();
        for &i in &reads_of[d.0 as usize] {
            let mut reads_d = false;
            code[i].op.regs(&mut |r: VReg, def, _| {
                if r.0 == d.0 && !def {
                    reads_d = true;
                }
            });
            if !reads_d {
                continue;
            }
            if i <= m || (in_loop && skip[m] <= i) {
                ok = false;
                break;
            }
            if !s_once {
                let has_label = pref[i + 1] > pref[m + 1];
                let s_written = if has_label {
                    true
                } else {
                    let sdefs = &def_pcs[s.0 as usize];
                    let start_idx = sdefs.partition_point(|&pc| pc <= m);
                    sdefs[start_idx..].iter().take_while(|&&pc| pc < i).any(|&k| touches(&code[k], s.0, true))
                };
                if s_written {
                    ok = false;
                    break;
                }
            }
            ok_reads.push(i);
        }
        if !ok {
            continue;
        }
        for &i in &ok_reads {
            code[i].op = code[i].op.map(|r: VReg| if r == d { s } else { r });
        }
        if !ok_reads.is_empty() {
            reads_of[s.0 as usize].extend_from_slice(&ok_reads);
        }
        code[m] = VInstr { pred: None, op: OpR::Nop, target: None };
        defs[d.0 as usize] = 0;
    }
}

/// Register and predicate allocation by linear scan over live ranges. Multi-word values get an aligned run.
fn allocate(code: &[VInstr], widths: &[u8], label_at: &DenseIdMap<usize>, vars: &BTreeSet<u32>, limit: usize) -> Result<(Vec<Instr>, u32), Error> {
    let vr = live_ranges(code, widths, label_at, vars);
    let (phys, high) = scan_with_fn(&vr, |v| widths[v] as usize, limit, code.len())?;
    let pr = live_preds(code, label_at);
    let (pmap, _) = scan_with_fn(&pr, |_| 1, user_preds(code), code.len()).map_err(|_| Error::Shape(TOO_MANY_PREDS))?;

    let mut out = Vec::with_capacity(code.len() + 2);
    for vi in code {
        let op = vi.op.map(|r: VReg| if r == VRZ { sm86::RZ } else { phys[r.0 as usize] + r.1 });
        let op = op.map_preds(|p| phys_pred(&pmap, p));
        let mut ins = Instr::new(op);
        if let Some((p, not)) = vi.pred {
            ins.pred = phys_pred(&pmap, p);
            ins.pred_not = not;
        }
        out.push(ins);
    }
    let regs = sched::reg_count_for_high(high);
    Ok((out, regs))
}


/// For each position, the nearest place after it that a branch from before it jumps to:
/// from there on, a lane may be reading what an earlier trip of a loop left in a
/// register this position writes. `usize::MAX`: nothing jumps over it.
fn skips(code: &[VInstr], label_at: &DenseIdMap<usize>) -> Vec<usize> {
    let mut skip = alloc::vec![usize::MAX; code.len()];
    let mut over: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    let mut in_heap = alloc::vec![false; code.len() + 1];
    for (i, vi) in code.iter().enumerate() {
        while let Some(&Reverse(top)) = over.peek() {
            if top > i {
                break;
            }
            over.pop();
            if top < in_heap.len() {
                in_heap[top] = false;
            }
        }
        skip[i] = over.peek().map_or(usize::MAX, |r| r.0);
        if let (OpR::Bra { .. }, Some(&t)) = (&vi.op, vi.target.and_then(|t| label_at.get(&t))) {
            if t > i && t < in_heap.len() && !in_heap[t] {
                in_heap[t] = true;
                over.push(Reverse(t));
            }
        }
    }
    skip
}

/// Live ranges as (first, last) code positions, from the paths a lane can take: a value is
/// live where some path leads to a read of it before a write of all of it. `refs` lists,
/// for each instruction, (value, reads it); a write that may leave the old value in place
/// is given as `None`. Every lane has registers of its own, so only its own path counts.
fn hulls(code: &[VInstr], label_at: &DenseIdMap<usize>, n: usize, refs: &dyn Fn(usize, &mut dyn FnMut(usize, Option<bool>))) -> Vec<Option<(usize, usize)>> {
    if code.is_empty() {
        return alloc::vec![None; n];
    }
    let target = |vi: &VInstr| match vi.op {
        OpR::Bra { .. } => vi.target.and_then(|t| label_at.get(&t).copied()),
        _ => None,
    };
    let mut is_start = alloc::vec![false; code.len()];
    is_start[0] = true;
    for (i, vi) in code.iter().enumerate() {
        if matches!(vi.op, OpR::Bra { .. } | OpR::Exit | OpR::ExitWith { .. }) {
            if i + 1 < code.len() {
                is_start[i + 1] = true;
            }
            if let Some(t) = target(vi) {
                if t < code.len() {
                    is_start[t] = true;
                }
            }
        }
    }
    let mut starts: Vec<usize> = Vec::new();
    let mut block_of = alloc::vec![u32::MAX; code.len()];
    for (i, &s) in is_start.iter().enumerate() {
        if s {
            block_of[i] = starts.len() as u32;
            starts.push(i);
        }
    }
    let nb = starts.len();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(code.len());
    // Precompute up to two successor blocks per basic block for O(1) dataflow edges.
    let mut succs: Vec<(u32, u32)> = Vec::with_capacity(nb);
    for b in 0..nb {
        let e = end(b);
        let last = &code[e - 1];
        let s0 = target(last)
            .filter(|&at| at < code.len())
            .map_or(u32::MAX, |at| block_of[at]);
        let fall = last.pred.is_some() || !matches!(last.op, OpR::Bra { .. } | OpR::Exit | OpR::ExitWith { .. });
        let s1 = if fall && e < code.len() { block_of[e] } else { u32::MAX };
        succs.push((s0, s1));
    }
    let words = n.div_ceil(64);
    let mut live_in = alloc::vec![0u64; words * nb];
    let through = |b: usize, live: &mut [u64], see: &mut dyn FnMut(usize, usize)| {
        for i in (starts[b]..end(b)).rev() {
            refs(i, &mut |v, r| {
                see(v, i);
                if r == Some(false) {
                    live[v / 64] &= !(1 << (v % 64));
                }
            });
            refs(i, &mut |v, r| {
                if r == Some(true) {
                    live[v / 64] |= 1 << (v % 64);
                }
            });
        }
    };
    let out_of = |b: usize, live_in: &[u64], live: &mut [u64]| {
        live.fill(0);
        let (s0, s1) = succs[b];
        if s0 != u32::MAX {
            let k = s0 as usize * words;
            live.iter_mut().zip(&live_in[k..]).for_each(|(l, x)| *l |= x);
        }
        if s1 != u32::MAX && s1 != s0 {
            let k = s1 as usize * words;
            live.iter_mut().zip(&live_in[k..]).for_each(|(l, x)| *l |= x);
        }
    };
    let mut live = alloc::vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            out_of(b, &live_in, &mut live);
            through(b, &mut live, &mut |_, _| {});
            if live_in[b * words..][..words] != live[..] {
                live_in[b * words..][..words].copy_from_slice(&live);
                changed = true;
            }
        }
    }
    let mut hull: Vec<Option<(usize, usize)>> = alloc::vec![None; n];
    let mut widen = |v: usize, i: usize| {
        let h = hull[v].get_or_insert((i, i));
        *h = (h.0.min(i), h.1.max(i));
    };
    let each = |live: &[u64], i: usize, widen: &mut dyn FnMut(usize, usize)| {
        for (k, &w) in live.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                widen(k * 64 + w.trailing_zeros() as usize, i);
                w &= w - 1;
            }
        }
    };
    for b in 0..nb {
        out_of(b, &live_in, &mut live);
        each(&live, end(b) - 1, &mut widen);
        through(b, &mut live, &mut widen);
        each(&live, starts[b].saturating_sub(1), &mut widen);
    }
    hull
}

/// Each virtual register's live range, as positions in `code`. `vars` are the registers
/// of local variables and phis. Any other one written once is a value of the program: a
/// lane that did not make it has no use for what is in the register.
fn live_ranges(code: &[VInstr], widths: &[u8], label_at: &DenseIdMap<usize>, vars: &BTreeSet<u32>) -> Vec<Option<(usize, usize)>> {
    let mut first = Vec::with_capacity(widths.len());
    let mut n = 0;
    for &w in widths {
        first.push(n);
        n += w as usize;
    }
    let mut defs = alloc::vec![0u32; n];
    for vi in code {
        vi.op.regs(&mut |r: VReg, def, w| {
            if def && r != VRZ {
                (0..w).for_each(|k| defs[first[r.0 as usize] + (r.1 + k) as usize] += 1);
            }
        });
    }
    let parts = hulls(code, label_at, n, &|i, f| {
        code[i].op.regs(&mut |r: VReg, def, w| {
            if r == VRZ {
                return;
            }
            for k in 0..w {
                let v = first[r.0 as usize] + (r.1 + k) as usize;
                let whole = code[i].pred.is_none() || defs[v] == 1 && !vars.contains(&r.0);
                f(v, if !def { Some(true) } else if whole { Some(false) } else { None });
            }
        });
    });
    let mut ranges: Vec<Option<(usize, usize)>> = widths
        .iter()
        .zip(&first)
        .map(|(&w, &at)| parts[at..at + w as usize].iter().flatten().copied().reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))))
        .collect();
    // No instruction of a session with the ray tracing cores can wait for another, so
    // what it loads may not land in what it has just stored.
    for (i, vi) in code.iter().enumerate() {
        if let OpR::Trace { s, .. } = vi.op {
            for r in s.into_iter().filter(|&r| r != VRZ) {
                if let Some((_, last)) = &mut ranges[r.0 as usize] {
                    *last = (*last).max(i + 1);
                }
            }
        }
    }
    ranges
}

/// How many predicates values may take: those kept for division only where it is used.
fn user_preds(code: &[VInstr]) -> usize {
    let mut n = USER_PREDS;
    for vi in code {
        let mut see = |p: Pred| {
            if matches!(p, P_DIV | P_DIV_BIG | P_DIV_FIX) {
                n = n.min(phys_pred(&[], p) as u8);
            }
        };
        if let Some((p, _)) = vi.pred {
            see(p);
        }
        vi.op.preds(&mut |p, _| see(p));
    }
    n as usize
}

/// Each virtual predicate's live range.
fn live_preds(code: &[VInstr], label_at: &DenseIdMap<usize>) -> Vec<Option<(usize, usize)>> {
    let mut defs: Vec<u32> = Vec::new();
    for vi in code {
        pred_refs(vi, &mut |p, read| {
            defs.resize(defs.len().max(p + 1), 0);
            defs[p] += (read != Some(true)) as u32;
        });
    }
    // Written once, by a copy or not: no lane reads what was there before.
    hulls(code, label_at, defs.len(), &|i, f| pred_refs(&code[i], &mut |p, r| f(p, if defs[p] == 1 { r.or(Some(false)) } else { r })))
}

/// Conservative scheduling: fixed-latency ops stall long enough for any consumer;
/// variable-latency ops (S2R, memory) post scoreboards that the next instruction waits on.
/// A latency-table scheduler replaces this in stage V3.
fn schedule(code: Vec<Instr>, load_latency: u32) -> Vec<Instr> {
    let mut code = crate::sched::schedule(crate::sched::reorder(crate::sched::open_traces(code), load_latency));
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

#[allow(dead_code)]
fn unused(_: &Ty) {
    let _ = (Ty::Void, Ty::Bool, Ty::Other);
}

// ---- Stage V4: the rest of the shader language ----

/// ln 2, for log(x) = log2(x) ln 2.
const LN2: u32 = 0x3f31_7218;

fn glsl_v4(f: u32) -> bool {
    matches!(
        f,
        glsl::TRUNC
            | glsl::ROUND
            | glsl::ROUND_EVEN
            | glsl::FIND_I_LSB
            | glsl::FIND_S_MSB
            | glsl::FIND_U_MSB
            | glsl::F_ABS
            | glsl::S_ABS
            | glsl::FLOOR
            | glsl::CEIL
            | glsl::FRACT
            | glsl::TANH
            | glsl::POW
            | glsl::LOG
            | glsl::EXP2
            | glsl::LOG2
            | glsl::SQRT
            | glsl::F_MIN
            | glsl::U_MIN
            | glsl::S_MIN
            | glsl::U_MAX
            | glsl::S_MAX
            | glsl::F_CLAMP
            | glsl::U_CLAMP
            | glsl::S_CLAMP
            | glsl::F_MIX
    )
}

fn unary(l: &mut Lower, x: Val, op: impl FnOnce(VReg, VReg) -> OpR<VReg>) -> Result<VReg, Error> {
    let s = l.reg(x)?;
    let d = (l.val(1), 0);
    l.emit(op(d, s));
    Ok(d)
}

fn fminmax(l: &mut Lower, x: Val, y: Val, max: bool) -> Result<Val, Error> {
    let (a, b) = l.ab(x, y)?;
    let d = (l.val(1), 0);
    l.emit(OpR::Fmnmx { d, a, b, max });
    Ok(Val::R(d))
}

fn iminmax(l: &mut Lower, x: Val, y: Val, signed: bool, max: bool) -> Result<Val, Error> {
    if let (Val::K(a), Val::K(b)) = (x, y) {
        let v = if signed {
            let (a, b) = (a as i32, b as i32);
            (if max { a.max(b) } else { a.min(b) }) as u32
        } else if max {
            a.max(b)
        } else {
            a.min(b)
        };
        return Ok(Val::K(v));
    }
    let (a, b) = l.ab(x, y)?;
    let d = (l.val(1), 0);
    l.emit(OpR::Imnmx { d, a, b, signed, max });
    Ok(Val::R(d))
}

/// `(x ^ s) - s`: negates `x` where `s` is all ones, keeps it where `s` is 0.
fn neg_where(l: &mut Lower, x: VReg, s: VReg) -> VReg {
    let t = (l.val(1), 0);
    l.emit(OpR::Lop3 { d: t, a: x, b: SrcR::Reg(s), c: VRZ, lut: 0x3c });
    let d = (l.val(1), 0);
    l.emit(OpR::Iadd3 { d, a: t, b: SrcR::Reg(s), c: VRZ, neg_b: true });
    d
}

/// All ones where `x` is negative, else 0.
fn sign_mask(l: &mut Lower, x: VReg) -> VReg {
    let d = (l.val(1), 0);
    l.emit(OpR::Shf { d, a: x, s: SrcR::Imm(31), right: true, signed: true });
    d
}

/// One GLSL.std.450 instruction on scalars.
fn ext_v4(l: &mut Lower, f: u32, xs: &[Val]) -> Result<Val, Error> {
    let arg = |n: usize| xs.get(n).copied().ok_or(Error::Truncated);
    let x = arg(0)?;
    let fl = f32::from_bits;
    Ok(match f {
        glsl::F_ABS => match x {
            Val::K(k) => Val::K(k & 0x7fff_ffff),
            _ => Val::R(unary(l, x, |d, s| OpR::Lop3 { d, a: s, b: SrcR::Imm(0x7fff_ffff), c: VRZ, lut: 0xc0 })?),
        },
        // All three give -1 when there is no such bit, as FLO does.
        glsl::FIND_I_LSB => {
            let r = unary(l, x, |d, s| OpR::Brev { d, s })?;
            Val::R(unary(l, Val::R(r), |d, s| OpR::Flo { d, s, sh: true })?)
        }
        glsl::FIND_U_MSB => Val::R(unary(l, x, |d, s| OpR::Flo { d, s, sh: false })?),
        // The highest bit unlike the sign bit.
        glsl::FIND_S_MSB => {
            let r = l.reg(x)?;
            let s = sign_mask(l, r);
            let t = (l.val(1), 0);
            l.emit(OpR::Lop3 { d: t, a: r, b: SrcR::Reg(s), c: VRZ, lut: 0x3c });
            Val::R(unary(l, Val::R(t), |d, s| OpR::Flo { d, s, sh: false })?)
        }
        glsl::S_ABS => match x {
            Val::K(k) => Val::K((k as i32).wrapping_abs() as u32),
            _ => {
                let r = l.reg(x)?;
                let s = sign_mask(l, r);
                Val::R(neg_where(l, r, s))
            }
        },
        glsl::FLOOR | glsl::CEIL | glsl::TRUNC | glsl::ROUND | glsl::ROUND_EVEN => {
            let mode = match f {
                glsl::ROUND | glsl::ROUND_EVEN => Round::Even,
                glsl::FLOOR => Round::Floor,
                glsl::CEIL => Round::Ceil,
                _ => Round::Trunc,
            };
            Val::R(unary(l, x, |d, s| OpR::Frnd { d, s, mode })?)
        }
        glsl::FRACT => {
            let s = l.reg(x)?;
            let fl = (l.val(1), 0);
            l.emit(OpR::Frnd { d: fl, s, mode: Round::Floor });
            let d = (l.val(1), 0);
            l.emit(OpR::Fadd { d, a: s, b: SrcR::Reg(fl), neg_b: true });
            Val::R(d)
        }
        // tanh x = 1 - 2 / (e^2x + 1): exact at both ends (e^2x overflowing to infinity
        // gives 1, underflowing to 0 gives -1).
        glsl::TANH => {
            let s = l.reg(x)?;
            let t = (l.val(1), 0);
            l.emit(OpR::Fmul { d: t, a: s, b: SrcR::Imm((2.0 * fl(LOG2E)).to_bits()) });
            let e = (l.val(1), 0);
            l.emit(OpR::Mufu { d: e, s: t, f: Mufu::Ex2 });
            let u = (l.val(1), 0);
            l.emit(OpR::Fadd { d: u, a: e, b: SrcR::Imm(0x3f80_0000), neg_b: false });
            let r = (l.val(1), 0);
            l.emit(OpR::Mufu { d: r, s: u, f: Mufu::Rcp });
            let one = l.reg(Val::K(0x3f80_0000))?;
            let d = (l.val(1), 0);
            l.emit(OpR::Ffma { d, a: r, b: SrcR::Imm((-2.0f32).to_bits()), c: one });
            Val::R(d)
        }
        // pow(x, y) = 2^(y log2 x), what GLSL defines for x > 0.
        glsl::POW => {
            let lg = unary(l, x, |d, s| OpR::Mufu { d, s, f: Mufu::Lg2 })?;
            let y = arg(1)?;
            let m = binop_float(l, op::F_MUL, Val::R(lg), y)?;
            Val::R(unary(l, m, |d, s| OpR::Mufu { d, s, f: Mufu::Ex2 })?)
        }
        glsl::LOG => {
            let lg = unary(l, x, |d, s| OpR::Mufu { d, s, f: Mufu::Lg2 })?;
            binop_float(l, op::F_MUL, Val::R(lg), Val::K(LN2))?
        }
        glsl::EXP2 => Val::R(unary(l, x, |d, s| OpR::Mufu { d, s, f: Mufu::Ex2 })?),
        glsl::LOG2 => Val::R(unary(l, x, |d, s| OpR::Mufu { d, s, f: Mufu::Lg2 })?),
        glsl::SQRT => Val::R(unary(l, x, |d, s| OpR::Mufu { d, s, f: Mufu::Sqrt })?),
        glsl::F_MIN => fminmax(l, x, arg(1)?, false)?,
        glsl::U_MIN => iminmax(l, x, arg(1)?, false, false)?,
        glsl::S_MIN => iminmax(l, x, arg(1)?, true, false)?,
        glsl::U_MAX => iminmax(l, x, arg(1)?, false, true)?,
        glsl::S_MAX => iminmax(l, x, arg(1)?, true, true)?,
        glsl::F_CLAMP => {
            let lo = fminmax(l, x, arg(1)?, true)?;
            fminmax(l, lo, arg(2)?, false)?
        }
        glsl::U_CLAMP | glsl::S_CLAMP => {
            let signed = f == glsl::S_CLAMP;
            let lo = iminmax(l, x, arg(1)?, signed, true)?;
            iminmax(l, lo, arg(2)?, signed, false)?
        }
        // mix(x, y, a) = x + a (y - x).
        glsl::F_MIX => {
            let t = binop_float(l, op::F_SUB, arg(1)?, x)?;
            let (a1, b1) = l.ab(arg(2)?, t)?;
            let c = l.reg(x)?;
            let d = (l.val(1), 0);
            l.emit(OpR::Ffma { d, a: a1, b: b1, c });
            Val::R(d)
        }
        _ => return Err(Error::Unsupported(op::EXT_INST)),
    })
}

/// Whether a chain is `struct { scalar data[]; }` from the buffer variable itself, the
/// shape whose index arithmetic folds into the address.
fn plain_buffer(l: &Lower, base: u32, idx: &[u32]) -> bool {
    let Some(&(st, _)) = l.vars.get(&base) else { return false };
    let member = idx.first().and_then(|i| l.consts.get(i));
    let mty = match (l.tys.get(&st), member) {
        (Some(Ty::Struct { members }), Some(&m)) => members.get(m as usize).copied(),
        _ => None,
    };
    match (mty.and_then(|t| l.tys.get(&t)), idx.len()) {
        (_, 1) => true,
        (Some(Ty::Array { elem }), 2) => l.is_i64(*elem) || l.scalar32_or_f16(*elem).is_ok(),
        _ => false,
    }
}

/// `index == k` as a fresh condition.
fn index_is(l: &mut Lower, index: VReg, k: u32) -> Result<Pred, Error> {
    let p = l.new_pred()?;
    l.emit(OpR::Isetp { p, a: index, b: SrcR::Imm(k), cmp: Cmp::Eq, signed: false, acc: VPT });
    Ok(p)
}

/// `v[index]`, component 0 for an index out of range (undefined in GLSL).
fn pick(l: &mut Lower, v: Val, index: VReg) -> Result<Val, Error> {
    let Val::Vec { n, r } = v else { return Err(Error::Shape("run-time index into this value")) };
    let mut out = r[0];
    for k in 1..n as usize {
        let p = index_is(l, index, k as u32)?;
        let d = (l.val(1), 0);
        l.emit(OpR::Sel { d, a: r[k], b: SrcR::Reg(out), p, not: false });
        out = d;
    }
    Ok(Val::R(out))
}

/// `v` with component `index` replaced by `x`.
fn put(l: &mut Lower, v: Val, index: VReg, x: Val) -> Result<Val, Error> {
    let Val::Vec { n, mut r } = v else { return Err(Error::Shape("run-time index into this value")) };
    let x = l.reg(x)?;
    for k in 0..n as usize {
        let p = index_is(l, index, k as u32)?;
        let d = (l.val(1), 0);
        l.emit(OpR::Sel { d, a: x, b: SrcR::Reg(r[k]), p, not: false });
        r[k] = d;
    }
    Ok(Val::Vec { n, r })
}

/// `c ? x : y` for one component.
/// A condition as the word memory and variables keep it in, 1 or 0; other values as they
/// are.
fn word_of(l: &mut Lower, v: Val) -> Result<Val, Error> {
    match v {
        Val::P(p, n) => select(l, (p, n), Val::K(1), Val::K(0)),
        v => Ok(v),
    }
}

fn select(l: &mut Lower, c: Cond, x: Val, y: Val) -> Result<Val, Error> {
    if c.0 == VPT {
        return Ok(if c.1 { y } else { x });
    }
    if let (Val::P(a, na), Val::P(b, nb)) = (x, y) {
        let p = l.plop(c, (a, na), (b, nb), |c, a, b| if c { a } else { b })?;
        return Ok(Val::P(p.0, p.1));
    }
    // SEL takes a register first: swap the arms (and the condition) when only y is one.
    let (x, y, c) = if !matches!(x, Val::R(_)) && matches!(y, Val::R(_)) { (y, x, (c.0, !c.1)) } else { (x, y, c) };
    let a = l.reg(x)?;
    let b = l.src(y)?;
    let d = (l.val(1), 0);
    l.emit(OpR::Sel { d, a, b, p: c.0, not: c.1 });
    Ok(Val::R(d))
}

/// Signed `/`, `%` (sign of the dividend) and `mod` (sign of the divisor) on the
/// unsigned division of the magnitudes.
fn sdiv(l: &mut Lower, opc: u16, x: Val, y: Val) -> Result<Val, Error> {
    if let (Val::K(a), Val::K(b)) = (x, y) {
        if b != 0 {
            let (a, b) = (a as i32, b as i32);
            let r = a.wrapping_rem(b);
            return Ok(Val::K(match opc {
                op::S_DIV => a.wrapping_div(b),
                op::S_REM => r,
                _ if r != 0 && (r < 0) != (b < 0) => r.wrapping_add(b),
                _ => r,
            } as u32));
        }
    }
    let (xr, yr) = (l.reg(x)?, l.reg(y)?);
    let (sx, sy) = (sign_mask(l, xr), sign_mask(l, yr));
    let (ax, ay) = (neg_where(l, xr, sx), neg_where(l, yr, sy));
    if opc == op::S_DIV {
        let q = udiv(l, Val::R(ax), Val::R(ay), false)?;
        let q = l.reg(q)?;
        let s = (l.val(1), 0);
        l.emit(OpR::Lop3 { d: s, a: sx, b: SrcR::Reg(sy), c: VRZ, lut: 0x3c });
        return Ok(Val::R(neg_where(l, q, s)));
    }
    let r = udiv(l, Val::R(ax), Val::R(ay), true)?;
    let r = l.reg(r)?;
    let r = neg_where(l, r, sx);
    if opc == op::S_REM {
        return Ok(Val::R(r));
    }
    // mod: a nonzero remainder whose sign differs from the divisor's moves by y.
    let t = (l.val(1), 0);
    l.emit(OpR::Lop3 { d: t, a: r, b: SrcR::Reg(yr), c: VRZ, lut: 0x3c });
    let m = sign_mask(l, t);
    let adj = (l.val(1), 0);
    l.emit(OpR::Lop3 { d: adj, a: yr, b: SrcR::Reg(m), c: VRZ, lut: 0xc0 });
    let sum = (l.val(1), 0);
    l.emit(OpR::Iadd3 { d: sum, a: r, b: SrcR::Reg(adj), c: VRZ, neg_b: false });
    l.emit(OpR::Isetp { p: P_DIV_FIX, a: r, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
    let d = (l.val(1), 0);
    l.emit(OpR::Sel { d, a: sum, b: SrcR::Reg(r), p: P_DIV_FIX, not: false });
    Ok(Val::R(d))
}

/// An atomic on a storage-buffer or shared element; `cmp` makes it a compare-and-swap.
/// Returns the old value.
fn atomic(l: &mut Lower, ptr: u32, op: AtomOp, signed: bool, v: Val, cmp: Option<Val>) -> Result<Val, Error> {
    let data = l.reg(v)?;
    let cmp = match cmp {
        Some(c) => Some(l.reg(c)?),
        None => None,
    };
    let d = (l.val(1), 0);
    if l.is_addr(ptr) {
        let (addr, off) = l.addr_of(ptr)?;
        l.emit(match cmp {
            Some(c) => OpR::AtomgCas { d, addr, off, cmp: c, new: data },
            None => OpR::Atomg { d, addr, off, data, op, signed },
        });
        return Ok(Val::R(d));
    }
    match l.get(ptr)? {
        Val::BufPtr { binding, index, stride, offset } => {
            let (addr, off) = l.address(binding, index, stride, offset)?;
            match cmp {
                Some(c) => l.emit(OpR::AtomgCas { d, addr, off, cmp: c, new: data }),
                None => l.emit(OpR::Atomg { d, addr, off, data, op, signed }),
            }
        }
        Val::SharedPtr { base, index } => {
            let (addr, off) = l.shared_address(base, index);
            match cmp {
                Some(c) => l.emit(OpR::AtomsCas { d, addr, off, cmp: c, new: data }),
                None => l.emit(OpR::Atoms { d, addr, off, data, op, signed }),
            }
        }
        Val::TexelPtr { slot, dim, addr } => {
            let (data, cas) = match cmp {
                Some(c) => (images::run(l, &[Val::R(c), Val::R(data)])?, true),
                // Not RZ: the RTX refuses that as an illegal encoding (x17 v628).
                None => (images::run(l, &[Val::R(data)])?, false),
            };
            let handle = l.reg(Val::Cb(images::handle(slot)))?;
            l.emit(OpR::Suatom { d, addr, data, handle, dim, op, signed, cas });
        }
        _ => return Err(Error::Shape("atomic on this kind of pointer (storage buffers, shared arrays and storage images only)")),
    }
    Ok(Val::R(d))
}

const TOO_MANY_PREDS: &str = "more than 4 conditions live at once";
const OUT_OF_REGS: &str = "out of registers";
/// Spill slots (4 bytes each) a kernel may use before Bobbin gives up.
const MAX_SPILLS: u32 = 1024;

/// Keeps the condition with the longest live range in a register (0 or 1) instead of
/// a predicate: a SEL after each write, and an ISETP into a fresh, short-lived predicate
/// before each read. Positions move as `hoist_invariants`' do.
fn demote_pred(code: &mut Vec<VInstr>, widths: &mut Vec<u8>, label_at: &mut DenseIdMap<usize>, loops: &mut Vec<(usize, usize)>, next_pred: &mut Pred) -> Result<(), Error> {
    let pr = live_preds(code, label_at);
    // Where too many are live first; of those, the longest-lived for its uses.
    let mut delta = alloc::vec![0i32; code.len() + 2];
    for (a, b) in pr.iter().flatten() {
        delta[*a] += 1;
        delta[*b] -= 1;
    }
    let mut live = 0;
    let at = delta.iter().position(|d| {
        live += d;
        live > user_preds(code) as i32
    });
    let mut uses = alloc::vec![0usize; pr.len()];
    for vi in code.iter() {
        pred_refs(vi, &mut |p, _| uses[p] += 1);
    }
    let covers = |a: usize, b: usize| at.map_or(true, |at| a <= at && at <= b);
    let victim = pr
        .iter()
        .enumerate()
        .filter_map(|(p, r)| r.filter(|&(a, b)| b > a + 1 && covers(a, b)).map(|(a, b)| ((b - a) * 256 / uses[p].max(1), p)))
        .max()
        .map(|(_, p)| p as Pred)
        .ok_or(Error::Shape(TOO_MANY_PREDS))?;
    let r = (widths.len() as u32, 0u8);
    widths.push(1);
    let mut fresh = || -> Result<Pred, Error> {
        if *next_pred >= VP_USER_MAX {
            return Err(Error::Shape("too many conditions"));
        }
        *next_pred += 1;
        Ok(*next_pred - 1)
    };
    let mut out = Vec::with_capacity(code.len() + 8);
    let mut start_new = alloc::vec![0usize; code.len() + 1];
    let mut self_new = alloc::vec![0usize; code.len() + 1];
    for (i, vi) in code.iter().enumerate() {
        start_new[i] = out.len();
        let (mut reads, mut writes) = (false, false);
        if vi.pred.map(|g| g.0) == Some(victim) {
            reads = true;
        }
        vi.op.preds(&mut |p, def| {
            if p == victim {
                if def { writes = true } else { reads = true }
            }
        });
        let mut vi = *vi;
        if reads {
            let q = fresh()?;
            out.push(VInstr { pred: None, op: OpR::Isetp { p: q, a: r, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT }, target: None });
            if let Some((g, n)) = vi.pred {
                if g == victim {
                    vi.pred = Some((q, n));
                }
            }
            vi.op = match vi.op {
                OpR::Isetp { p, a, b, cmp, signed, acc } if acc == victim => OpR::Isetp { p, a, b, cmp, signed, acc: q },
                OpR::Sel { d, a, b, p, not } if p == victim => OpR::Sel { d, a, b, p: q, not },
                OpR::Vote { d, p, src, mode } if src.0 == victim => OpR::Vote { d, p, src: (q, src.1), mode },
                OpR::ImadX { d, a, b, c, not_c, ci } if ci == victim => OpR::ImadX { d, a, b, c, not_c, ci: q },
                OpR::IsetpEx { p, a, b, cmp, signed, ci } if ci == victim => OpR::IsetpEx { p, a, b, cmp, signed, ci: q },
                OpR::Plop3 { p, a, b, c, lut } => {
                    let m = |x: (Pred, bool)| if x.0 == victim { (q, x.1) } else { x };
                    OpR::Plop3 { p, a: m(a), b: m(b), c: m(c), lut }
                }
                other => other,
            };
        }
        let q = if writes { fresh()? } else { victim };
        vi.op = vi.op.map_preds(|p| if p == victim { q } else { p });
        self_new[i] = out.len();
        out.push(vi);
        if writes {
            out.push(VInstr { pred: vi.pred, op: OpR::Sel { d: r, a: VRZ, b: SrcR::Imm(1), p: q, not: true }, target: None });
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
    Ok(())
}

/// Moves one value to local memory: of those live across the point of most pressure,
/// the one with the longest range per reference (32-bit values first). After each
/// write it is stored to its slots (`STL`, one per 32-bit part); each instruction that
/// reads it, writes it under a guard (other lanes keep the old value) or writes only
/// part of it first loads it into fresh registers (`LDL`). Returns the slots used.
fn spill_reg(
    code: &mut Vec<VInstr>,
    widths: &mut Vec<u8>,
    label_at: &mut DenseIdMap<usize>,
    loops: &mut Vec<(usize, usize)>,
    temps: &mut BTreeSet<u32>,
    vars: &BTreeSet<u32>,
    slot: u32,
) -> Result<u32, Error> {
    let vr = live_ranges(code, widths, label_at, vars);
    let n = widths.len();
    let (mut wide, mut nrefs) = (alloc::vec![false; n], alloc::vec![0u32; n]);
    for vi in code.iter() {
        vi.op.regs(&mut |r: VReg, _, w| {
            if r != VRZ {
                wide[r.0 as usize] |= w != 1 || r.1 != 0;
                nrefs[r.0 as usize] += 1;
            }
        });
    }
    let mut delta = alloc::vec![0i64; code.len() + 2];
    for (v, r) in vr.iter().enumerate() {
        if let Some((a, b)) = r {
            delta[*a] += widths[v] as i64;
            delta[*b + 1] -= widths[v] as i64;
        }
    }
    let (mut live, mut peak, mut at) = (0i64, -1i64, 0usize);
    for (i, d) in delta.iter().enumerate().take(code.len()) {
        live += d;
        if live > peak {
            peak = live;
            at = i;
        }
    }
    let victim = vr
        .iter()
        .enumerate()
        .filter_map(|(v, r)| {
            let (a, b) = (*r)?;
            let ok = a <= at && at <= b && b > a + 1 && !temps.contains(&(v as u32));
            let plain = widths[v] == 1 && !wide[v];
            ok.then(|| (plain, ((b - a) as u64) * 1024 / nrefs[v].max(1) as u64, v as u32))
        })
        .max()
        .map(|(_, _, v)| v)
        .ok_or(Error::Shape(OUT_OF_REGS))?;
    let w = widths[victim as usize];
    let plain = w == 1 && !wide[victim as usize];
    let off = (slot * 4) as i32;
    // A constant is made again where it is read instead of kept in memory.
    let mut defs = code.iter().enumerate().filter(|(_, vi)| {
        let mut d = false;
        vi.op.regs(&mut |r: VReg, def, _| d |= def && r.0 == victim && r != VRZ);
        d
    });
    let remat = match (defs.next(), defs.next()) {
        (Some((at, vi)), None) if plain && vi.pred.is_none() => match vi.op {
            OpR::Mov { s: SrcR::Imm(k), .. } => Some((at, k)),
            _ => None,
        },
        _ => None,
    };
    let mut out = Vec::with_capacity(code.len() + 16);
    let mut start_new = alloc::vec![0usize; code.len() + 1];
    let mut self_new = alloc::vec![0usize; code.len() + 1];
    for (i, vi) in code.iter().enumerate() {
        start_new[i] = out.len();
        let (mut reads, mut writes) = (false, false);
        vi.op.regs(&mut |r: VReg, def, _| {
            if r.0 == victim && r != VRZ {
                if def { writes = true } else { reads = true }
            }
        });
        let mut vi = *vi;
        if let Some((def_at, k)) = remat {
            self_new[i] = out.len();
            if i == def_at {
                out.push(VInstr { pred: vi.pred, op: OpR::Nop, target: None });
                continue;
            }
            if reads {
                let t = widths.len() as u32;
                widths.push(1);
                temps.insert(t);
                out.push(VInstr { pred: None, op: OpR::Mov { d: (t, 0), s: SrcR::Imm(k) }, target: None });
                self_new[i] = out.len();
                vi.op = vi.op.map(|r: VReg| if r.0 == victim && r != VRZ { (t, r.1) } else { r });
            }
            out.push(vi);
            continue;
        }
        if reads || writes {
            let t = widths.len() as u32;
            widths.push(w);
            temps.insert(t);
            if reads || vi.pred.is_some() || !plain {
                for k in 0..w {
                    out.push(VInstr { pred: None, op: OpR::Ldl { d: (t, k), addr: VRZ, off: off + 4 * k as i32 }, target: None });
                }
            }
            vi.op = vi.op.map(|r: VReg| if r.0 == victim && r != VRZ { (t, r.1) } else { r });
            self_new[i] = out.len();
            out.push(vi);
            if writes {
                for k in 0..w {
                    out.push(VInstr { pred: None, op: OpR::Stl { addr: VRZ, data: (t, k), off: off + 4 * k as i32 }, target: None });
                }
            }
        } else {
            self_new[i] = out.len();
            out.push(vi);
        }
    }
    start_new[code.len()] = out.len();
    self_new[code.len()] = out.len();
    for at in label_at.values_mut() {
        *at = start_new[*at];
    }
    for lp in loops.iter_mut() {
        *lp = (start_new[lp.0], self_new[lp.1]);
    }
    *code = out;
    Ok(if remat.is_some() { 0 } else { w as u32 })
}

// ---- Subgroups: votes, ballots, shuffles, reductions and scans on 32-lane warps ----

/// One subgroup operation (SPIR-V 1.3 GroupNonUniform*). Like subgroupAdd, every lane of
/// the warp must take part: whole warps, not inside an `if`.
fn subgroup(l: &mut Lower, o: u16, a: &[u32]) -> Result<Val, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    if l.consts.get(&arg(2)?).copied() != Some(3) {
        return Err(Error::Shape("subgroup operation at a scope other than the subgroup"));
    }
    if l.local.iter().product::<u32>() % 32 != 0 {
        return Err(Error::Shape("subgroup operation needs a workgroup of whole 32-lane warps"));
    }
    if l.pred.is_some() || l.entered_by_some > 0 {
        return Err(Error::Shape("subgroup operation where some lanes are inactive"));
    }
    let ty = arg(0)?;
    let float = l.is_float(ty);
    let signed = l.is_signed(ty);
    use op::*;
    match o {
        GROUP_NON_UNIFORM_ALL | GROUP_NON_UNIFORM_ANY => {
            let c = l.cond(arg(3)?)?;
            Ok(vote_pred(l, c, o == GROUP_NON_UNIFORM_ANY)?)
        }
        GROUP_NON_UNIFORM_BALLOT => {
            let c = l.cond(arg(3)?)?;
            let b = ballot(l, c)?;
            Ok(Val::Vec { n: 4, r: [b, VRZ, VRZ, VRZ] })
        }
        GROUP_NON_UNIFORM_ELECT => {
            // The lowest active lane: all lanes are active here, so lane 0.
            let lane = l.builtin_comp(crate::spirv::builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)?;
            let lane = l.reg(lane)?;
            let p = l.new_pred()?;
            l.emit(OpR::Isetp { p, a: lane, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
            Ok(Val::P(p, false))
        }
        GROUP_NON_UNIFORM_BALLOT_BIT_COUNT | GROUP_NON_UNIFORM_BALLOT_FIND_LSB | GROUP_NON_UNIFORM_BALLOT_FIND_MSB | GROUP_NON_UNIFORM_INVERSE_BALLOT => {
            let at = if o == GROUP_NON_UNIFORM_BALLOT_BIT_COUNT { 4 } else { 3 };
            let x = match l.get(arg(at)?)? {
                Val::Vec { r, .. } => Val::R(r[0]),
                v => v,
            };
            let s = l.reg(x)?;
            let d = (l.val(1), 0);
            match o {
                GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                    if arg(3)? != 0 {
                        return Err(Error::Shape("ballot bit count other than reduce"));
                    }
                    l.emit(OpR::Popc { d, s });
                }
                GROUP_NON_UNIFORM_BALLOT_FIND_MSB => l.emit(OpR::Flo { d, s, sh: false }),
                GROUP_NON_UNIFORM_BALLOT_FIND_LSB => {
                    let r = (l.val(1), 0);
                    l.emit(OpR::Brev { d: r, s });
                    l.emit(OpR::Flo { d, s: r, sh: true });
                }
                _ => {
                    // This lane's bit of the mask.
                    let lane = l.builtin_comp(crate::spirv::builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)?;
                    let lane = l.reg(lane)?;
                    l.emit(OpR::Shf { d, a: s, s: SrcR::Reg(lane), right: true, signed: false });
                    return bit0(l, d);
                }
            }
            Ok(Val::R(d))
        }
        GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
            let x = match l.get(arg(3)?)? {
                Val::Vec { r, .. } => Val::R(r[0]),
                v => v,
            };
            let s = l.reg(x)?;
            let i = l.get(arg(4)?)?;
            let i = match i {
                Val::K(k) => SrcR::Imm(k & 31),
                v => SrcR::Reg(l.reg(v)?),
            };
            let d = (l.val(1), 0);
            l.emit(OpR::Shf { d, a: s, s: i, right: true, signed: false });
            bit0(l, d)
        }
        GROUP_NON_UNIFORM_BROADCAST | GROUP_NON_UNIFORM_SHUFFLE | GROUP_NON_UNIFORM_SHUFFLE_XOR | GROUP_NON_UNIFORM_SHUFFLE_UP | GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
            let (mode, clamp) = match o {
                GROUP_NON_UNIFORM_SHUFFLE_XOR => (3, 0x1f),
                GROUP_NON_UNIFORM_SHUFFLE_UP => (1, 0),
                GROUP_NON_UNIFORM_SHUFFLE_DOWN => (2, 0x1f),
                _ => (0, 0x1f),
            };
            let x = l.get(arg(3)?)?;
            let lane = match l.get(arg(4)?)? {
                Val::K(k) => SrcR::Imm(k & 31),
                v => SrcR::Reg(l.reg(v)?),
            };
            l.lanes(x, Val::K(0), |l, x, _| {
                let a = l.reg(x)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Shfl { d, a, lane, mode, clamp });
                Ok(Val::R(d))
            })
        }
        GROUP_NON_UNIFORM_BROADCAST_FIRST => {
            // Every lane is active here: lane 0.
            let x = l.get(arg(3)?)?;
            l.lanes(x, Val::K(0), |l, x, _| {
                let a = l.reg(x)?;
                let d = (l.val(1), 0);
                l.emit(OpR::Shfl { d, a, lane: SrcR::Imm(0), mode: 0, clamp: 0x1f });
                Ok(Val::R(d))
            })
        }
        GROUP_NON_UNIFORM_LOGICAL_AND | GROUP_NON_UNIFORM_LOGICAL_OR | GROUP_NON_UNIFORM_LOGICAL_XOR => {
            if arg(3)? != 0 {
                return Err(Error::Shape("boolean subgroup scan"));
            }
            let c = l.cond(arg(4)?)?;
            match o {
                GROUP_NON_UNIFORM_LOGICAL_AND => vote_pred(l, c, false),
                GROUP_NON_UNIFORM_LOGICAL_OR => vote_pred(l, c, true),
                _ => {
                    let b = ballot(l, c)?;
                    let d = (l.val(1), 0);
                    l.emit(OpR::Popc { d, s: b });
                    bit0(l, d)
                }
            }
        }
        _ => {
            // Arithmetic: reduce (0), inclusive scan (1), exclusive scan (2).
            let group = arg(3)?;
            if group > 2 || a.len() > 5 {
                return Err(Error::Shape("clustered or partitioned subgroup operation"));
            }
            let x = l.get(arg(4)?)?;
            l.lanes(x, Val::K(0), |l, x, _| {
                let v = l.reg(x)?;
                let v = if group == 0 { warp_reduce(l, o, v, float, signed)? } else { warp_scan(l, o, v, group == 2)? };
                Ok(Val::R(v))
            })
        }
    }
}

/// `d & 1 != 0` as a condition.
fn bit0(l: &mut Lower, d: VReg) -> Result<Val, Error> {
    let m = (l.val(1), 0);
    l.emit(OpR::Lop3 { d: m, a: d, b: SrcR::Imm(1), c: VRZ, lut: 0xc0 });
    let p = l.new_pred()?;
    l.emit(OpR::Isetp { p, a: m, b: SrcR::Imm(0), cmp: Cmp::Ne, signed: false, acc: VPT });
    Ok(Val::P(p, false))
}

/// The warp's mask of lanes where `c` holds.
fn ballot(l: &mut Lower, c: Cond) -> Result<VReg, Error> {
    let d = (l.val(1), 0);
    l.emit(OpR::Vote { d, p: VPT, src: c, mode: 1 });
    Ok(d)
}

fn vote_pred(l: &mut Lower, c: Cond, any: bool) -> Result<Val, Error> {
    let p = l.new_pred()?;
    l.emit(OpR::Vote { d: VRZ, p, src: c, mode: any as u8 });
    Ok(Val::P(p, false))
}

/// `d = a <op> b` for a subgroup arithmetic op.
fn combine(l: &mut Lower, o: u16, a: VReg, b: VReg) -> Result<VReg, Error> {
    use op::*;
    let d = (l.val(1), 0);
    let rb = SrcR::Reg(b);
    l.emit(match o {
        GROUP_NON_UNIFORM_I_ADD => OpR::Iadd3 { d, a, b: rb, c: VRZ, neg_b: false },
        GROUP_NON_UNIFORM_F_ADD => OpR::Fadd { d, a, b: rb, neg_b: false },
        GROUP_NON_UNIFORM_I_MUL => OpR::Imad { d, a, b: rb, c: VRZ, signed: false },
        GROUP_NON_UNIFORM_F_MUL => OpR::Fmul { d, a, b: rb },
        GROUP_NON_UNIFORM_S_MIN => OpR::Imnmx { d, a, b: rb, signed: true, max: false },
        GROUP_NON_UNIFORM_U_MIN => OpR::Imnmx { d, a, b: rb, signed: false, max: false },
        GROUP_NON_UNIFORM_S_MAX => OpR::Imnmx { d, a, b: rb, signed: true, max: true },
        GROUP_NON_UNIFORM_U_MAX => OpR::Imnmx { d, a, b: rb, signed: false, max: true },
        GROUP_NON_UNIFORM_F_MIN => OpR::Fmnmx { d, a, b: rb, max: false },
        GROUP_NON_UNIFORM_F_MAX => OpR::Fmnmx { d, a, b: rb, max: true },
        GROUP_NON_UNIFORM_BITWISE_AND => OpR::Lop3 { d, a, b: rb, c: VRZ, lut: 0xc0 },
        GROUP_NON_UNIFORM_BITWISE_OR => OpR::Lop3 { d, a, b: rb, c: VRZ, lut: 0xfc },
        GROUP_NON_UNIFORM_BITWISE_XOR => OpR::Lop3 { d, a, b: rb, c: VRZ, lut: 0x3c },
        _ => return Err(Error::Unsupported(o)),
    });
    Ok(d)
}

/// The op's identity, for an exclusive scan's lane 0.
fn identity(o: u16) -> Result<u32, Error> {
    use op::*;
    Ok(match o {
        GROUP_NON_UNIFORM_I_ADD | GROUP_NON_UNIFORM_F_ADD | GROUP_NON_UNIFORM_BITWISE_OR | GROUP_NON_UNIFORM_BITWISE_XOR | GROUP_NON_UNIFORM_U_MAX => 0,
        GROUP_NON_UNIFORM_I_MUL => 1,
        GROUP_NON_UNIFORM_F_MUL => 0x3f80_0000,
        GROUP_NON_UNIFORM_S_MIN => 0x7fff_ffff,
        GROUP_NON_UNIFORM_U_MIN | GROUP_NON_UNIFORM_BITWISE_AND => u32::MAX,
        GROUP_NON_UNIFORM_S_MAX => 0x8000_0000,
        GROUP_NON_UNIFORM_F_MIN => 0x7f80_0000,
        GROUP_NON_UNIFORM_F_MAX => 0xff80_0000,
        _ => return Err(Error::Unsupported(o)),
    })
}

/// A butterfly over the 32 lanes: every lane ends with the whole warp's result.
fn warp_reduce(l: &mut Lower, o: u16, mut v: VReg, _float: bool, _signed: bool) -> Result<VReg, Error> {
    for lane in [16u8, 8, 4, 2, 1] {
        let t = (l.val(1), 0);
        l.emit(OpR::ShflBfly { d: t, a: v, lane });
        v = combine(l, o, v, t)?;
    }
    Ok(v)
}

/// Hillis-Steele: lane i combines lane i - k for k = 1, 2, 4, 8, 16 (inclusive); an
/// exclusive scan then shifts up by one, lane 0 taking the identity.
fn warp_scan(l: &mut Lower, o: u16, mut v: VReg, exclusive: bool) -> Result<VReg, Error> {
    let lane = l.builtin_comp(crate::spirv::builtin::SUBGROUP_LOCAL_INVOCATION_ID, 0)?;
    let lane = l.reg(lane)?;
    for k in [1u32, 2, 4, 8, 16] {
        let t = (l.val(1), 0);
        l.emit(OpR::Shfl { d: t, a: v, lane: SrcR::Imm(k), mode: 1, clamp: 0 });
        let n = combine(l, o, v, t)?;
        let p = l.new_pred()?;
        l.emit(OpR::Isetp { p, a: lane, b: SrcR::Imm(k), cmp: Cmp::Ge, signed: false, acc: VPT });
        let d = (l.val(1), 0);
        l.emit(OpR::Sel { d, a: n, b: SrcR::Reg(v), p, not: false });
        v = d;
    }
    if exclusive {
        let t = (l.val(1), 0);
        l.emit(OpR::Shfl { d: t, a: v, lane: SrcR::Imm(1), mode: 1, clamp: 0 });
        let p = l.new_pred()?;
        l.emit(OpR::Isetp { p, a: lane, b: SrcR::Imm(0), cmp: Cmp::Eq, signed: false, acc: VPT });
        let d = (l.val(1), 0);
        l.emit(OpR::Sel { d, a: t, b: SrcR::Imm(identity(o)?), p, not: true });
        v = d;
    }
    Ok(v)
}

/// 64-bit integers, as register pairs (`Val::Vec { n: 2 }`, low word first), in the
/// sequences ptxas 13.5 emits for `add.s64`, `mul.lo.s64`, `shl.b64`, `setp.*.u64`...
/// Returns false for an instruction with no 64-bit integer in it, and for the ones the
/// generic code already handles word by word (phi, select, copies, function variables
/// and local memory); refuses any other 64-bit operation rather than lower it as a
/// two-lane vector.
fn int64(l: &mut Lower, opc: u16, a: &[u32]) -> Result<bool, Error> {
    let arg = |n: usize| a.get(n).copied().ok_or(Error::Truncated);
    let ty64 = |l: &Lower, n: usize| a.get(n).is_some_and(|&id| l.id_ty.get(&id).is_some_and(|&t| l.is_i64(t)));
    let result64 = a.first().is_some_and(|&t| l.tys.contains_key(&t) && l.is_i64(t));
    match opc {
        op::CONVERT_U_TO_PTR | op::CONVERT_PTR_TO_U => {
            let v = l.get(arg(2)?)?;
            if !matches!(v, Val::Vec { n: 2, .. }) {
                return Err(Error::Shape("pointer conversion of a non-64-bit value"));
            }
            match l.addrs.get(&arg(2)?).copied() {
                Some(a) => l.addrs.insert(arg(1)?, a),
                None => l.addrs.remove(&arg(1)?),
            };
            l.vals.insert(arg(1)?, v);
        }
        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN if l.is_addr(arg(2)?) => {
            let (id, base) = (arg(1)?, arg(2)?);
            let ty = l.pointee(base)?;
            let (mut pair, off) = l.addr_of(base)?;
            let (mut off, mut dynamic, mut idx) = (off as i64, Vec::new(), &a[3..]);
            if matches!(opc, op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN) {
                // The first index steps the pointer itself, by its type's ArrayStride.
                let pt = *l.id_ty.get(&base).ok_or(Error::Shape("pointer type"))?;
                let stride = l.decos.get(&pt).and_then(|d| d.stride).ok_or(Error::Shape("pointer arithmetic without ArrayStride"))?;
                l.step(arg(3)?, stride, &mut off, &mut dynamic)?;
                idx = &a[4..];
            }
            let (_, k, more) = l.walk(ty, idx)?;
            off += k;
            dynamic.extend(more);
            for (r, stride, signed) in dynamic {
                let d = l.val(2);
                l.emit(OpR::ImadWide { d: (d, 0), a: r, b: SrcR::Imm(stride), c: pair, signed });
                pair = (d, 0);
            }
            let off = i32::try_from(off).map_err(|_| Error::Shape("buffer address offset"))?;
            if !(-(1 << 23)..1 << 23).contains(&off) {
                return Err(Error::Shape("buffer address offset of 8 MiB or more"));
            }
            l.addrs.insert(id, (pair, off));
            // The pointer as a value (for phis, stores, conversions); dead code drops it
            // when only loads and stores use the address.
            let v = if off == 0 {
                Val::Vec { n: 2, r: [pair, (pair.0, pair.1 + 1), VRZ, VRZ] }
            } else {
                let k = l.reg(Val::K(off as u32))?;
                let kh = if off < 0 { l.reg(Val::K(u32::MAX))? } else { VRZ };
                let (lo, hi) = ((l.val(1), 0), (l.val(1), 0));
                let c = l.new_pred()?;
                l.emit(OpR::Iadd3Co { d: lo, co: c, a: pair, b: SrcR::Reg(k), neg_b: false });
                l.emit(OpR::ImadX { d: hi, a: (pair.0, pair.1 + 1), b: SrcR::Imm(1), c: kh, not_c: false, ci: c });
                Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] }
            };
            l.vals.insert(id, v);
        }
        op::LOAD if l.is_addr(arg(2)?) => {
            let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
            let (addr, off) = l.addr_of(ptr)?;
            if l.is_i64(ty) {
                let d = l.val(2);
                l.emit(OpR::Ldg { d: (d, 0), addr, off, mem: Mem::B64 });
                l.vals.insert(id, Val::Vec { n: 2, r: [(d, 0), (d, 1), VRZ, VRZ] });
            } else {
                // Memory operands: `Aligned n`.
                let align = if a.get(3).is_some_and(|m| m & 2 != 0) { a.get(4).copied().unwrap_or(1) } else { 1 };
                let v = l.load_mem(ty, addr, off, align)?;
                l.vals.insert(id, v);
            }
        }
        op::STORE if l.is_addr(arg(0)?) => {
            let (ptr, obj) = (arg(0)?, arg(1)?);
            let (addr, off) = l.addr_of(ptr)?;
            let ty = *l.id_ty.get(&obj).ok_or(Error::Shape("stored value type"))?;
            if l.is_i64(ty) {
                let (lo, hi) = l.w64(obj)?;
                let d = l.val(2);
                l.emit(OpR::Mov { d: (d, 0), s: SrcR::Reg(lo) });
                l.emit(OpR::Mov { d: (d, 1), s: SrcR::Reg(hi) });
                l.emit(OpR::Stg { addr, data: (d, 0), off, mem: Mem::B64 });
            } else {
                let v = l.get(obj)?;
                l.store_mem(ty, v, addr, off)?;
            }
        }
        op::I_ADD | op::I_SUB | op::I_MUL | op::BITWISE_AND | op::BITWISE_OR | op::BITWISE_XOR if result64 => {
            let ((xl, xh), (yl, yh)) = (l.w64(arg(2)?)?, l.w64(arg(3)?)?);
            let (lo, hi) = ((l.val(1), 0), (l.val(1), 0));
            match opc {
                op::I_ADD | op::I_SUB => {
                    let c = l.new_pred()?;
                    let sub = opc == op::I_SUB;
                    l.emit(OpR::Iadd3Co { d: lo, co: c, a: xl, b: SrcR::Reg(yl), neg_b: sub });
                    l.emit(OpR::ImadX { d: hi, a: xh, b: SrcR::Imm(1), c: yh, not_c: sub, ci: c });
                }
                op::I_MUL => {
                    // lo*lo in full, plus the two cross products into the high word.
                    let w = l.val(2);
                    l.emit(OpR::ImadWide { d: (w, 0), a: xl, b: SrcR::Reg(yl), c: VRZ, signed: false });
                    // A zero high word (a widened 32-bit value) drops its product.
                    let mut t2 = VRZ;
                    if xh != VRZ {
                        let t = (l.val(1), 0);
                        l.emit(OpR::Imad { d: t, a: xh, b: SrcR::Reg(yl), c: VRZ, signed: true });
                        t2 = t;
                    }
                    if yh != VRZ {
                        let t = (l.val(1), 0);
                        l.emit(OpR::Imad { d: t, a: xl, b: SrcR::Reg(yh), c: t2, signed: true });
                        t2 = t;
                    }
                    l.emit(OpR::Mov { d: lo, s: SrcR::Reg((w, 0)) });
                    l.emit(OpR::Iadd3 { d: hi, a: (w, 1), b: SrcR::Reg(t2), c: VRZ, neg_b: false });
                }
                _ => {
                    let lut = match opc {
                        op::BITWISE_AND => 0xc0,
                        op::BITWISE_OR => 0xfc,
                        _ => 0x3c,
                    };
                    l.emit(OpR::Lop3 { d: lo, a: xl, b: SrcR::Reg(yl), c: VRZ, lut });
                    l.emit(OpR::Lop3 { d: hi, a: xh, b: SrcR::Reg(yh), c: VRZ, lut });
                }
            }
            l.vals.insert(arg(1)?, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
        }
        op::NOT | op::S_NEGATE if result64 => {
            let (xl, xh) = l.w64(arg(2)?)?;
            let (lo, hi) = ((l.val(1), 0), (l.val(1), 0));
            if opc == op::NOT {
                l.emit(OpR::Lop3 { d: lo, a: xl, b: SrcR::Imm(0), c: VRZ, lut: 0x0f });
                l.emit(OpR::Lop3 { d: hi, a: xh, b: SrcR::Imm(0), c: VRZ, lut: 0x0f });
            } else {
                let c = l.new_pred()?;
                l.emit(OpR::Iadd3Co { d: lo, co: c, a: VRZ, b: SrcR::Reg(xl), neg_b: true });
                l.emit(OpR::ImadX { d: hi, a: VRZ, b: SrcR::Reg(VRZ), c: xh, not_c: true, ci: c });
            }
            l.vals.insert(arg(1)?, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
        }
        op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC if result64 => {
            let (xl, xh) = l.w64(arg(2)?)?;
            // The shift amount: its low word (SPIR-V leaves 64 and up undefined).
            let s = if let Some(&(k, _)) = l.consts64.get(&arg(3)?) {
                Val::K(k & 63)
            } else if ty64(l, 3) {
                Val::R(l.w64(arg(3)?)?.0)
            } else {
                match l.get(arg(3)?)? {
                    Val::K(k) => Val::K(k & 63),
                    v => v,
                }
            };
            let (lo, hi) = ((l.val(1), 0), (l.val(1), 0));
            let left = opc == op::SHIFT_LEFT_LOGICAL;
            let signed = opc == op::SHIFT_RIGHT_ARITHMETIC;
            match s {
                Val::K(k) if k >= 32 => {
                    // One word moves across; the other is zero or the sign.
                    let k = SrcR::Imm(k - 32);
                    if left {
                        l.emit(OpR::Shf { d: hi, a: xl, s: k, right: false, signed: false });
                        l.emit(OpR::Mov { d: lo, s: SrcR::Imm(0) });
                    } else {
                        l.emit(OpR::Shf { d: lo, a: xh, s: k, right: true, signed });
                        if signed {
                            l.emit(OpR::Shf { d: hi, a: xh, s: SrcR::Imm(31), right: true, signed: true });
                        } else {
                            l.emit(OpR::Mov { d: hi, s: SrcR::Imm(0) });
                        }
                    }
                }
                s => {
                    // SHF clamps its amount (to 32 for the 32-bit types): ptxas's own pairs.
                    let s = l.src(s)?;
                    if left {
                        l.emit(OpR::Shf { d: lo, a: xl, s, right: false, signed: false });
                        l.emit(OpR::Shf64 { d: hi, lo: xl, s, hi: xh, mode: 0 });
                    } else {
                        l.emit(OpR::Shf64 { d: lo, lo: xl, s, hi: xh, mode: if signed { 2 } else { 1 } });
                        l.emit(OpR::Shf { d: hi, a: xh, s, right: true, signed });
                    }
                }
            }
            l.vals.insert(arg(1)?, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
        }
        op::I_EQUAL..=op::S_LESS_THAN_EQUAL if ty64(l, 2) || ty64(l, 3) => {
            let ((xl, xh), (yl, yh)) = (l.w64(arg(2)?)?, l.w64(arg(3)?)?);
            // As ptxas: EQ is !NE and LE is !GT; the low words compare unsigned.
            let (cmp, signed, neg) = match opc {
                op::I_EQUAL => (Cmp::Ne, false, true),
                op::I_NOT_EQUAL => (Cmp::Ne, false, false),
                op::U_GREATER_THAN | op::S_GREATER_THAN => (Cmp::Gt, opc == op::S_GREATER_THAN, false),
                op::U_GREATER_THAN_EQUAL | op::S_GREATER_THAN_EQUAL => (Cmp::Ge, opc == op::S_GREATER_THAN_EQUAL, false),
                op::U_LESS_THAN | op::S_LESS_THAN => (Cmp::Lt, opc == op::S_LESS_THAN, false),
                _ => (Cmp::Gt, opc == op::S_LESS_THAN_EQUAL, true),
            };
            let q = l.new_pred()?;
            l.emit(OpR::Isetp { p: q, a: xl, b: SrcR::Reg(yl), cmp, signed: false, acc: VPT });
            let p = l.new_pred()?;
            l.emit(OpR::IsetpEx { p, a: xh, b: SrcR::Reg(yh), cmp, signed, ci: q });
            l.vals.insert(arg(1)?, Val::P(p, neg));
        }
        op::U_CONVERT | op::S_CONVERT if result64 || ty64(l, 2) => {
            let signed = opc == op::S_CONVERT;
            let v = match (result64, ty64(l, 2)) {
                (true, true) => l.get(arg(2)?)?,
                (true, false) => {
                    // Narrow values already sit zero- or sign-extended in their word.
                    let x = l.get(arg(2)?)?;
                    let lo = l.reg(x)?;
                    let hi = if signed {
                        let h = (l.val(1), 0);
                        l.emit(OpR::Shf { d: h, a: lo, s: SrcR::Imm(31), right: true, signed: true });
                        h
                    } else {
                        VRZ
                    };
                    Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] }
                }
                _ => {
                    let lo = Val::R(l.w64(arg(2)?)?.0);
                    match l.narrow(arg(0)?) {
                        Some((bits, s)) => l.extend(lo, bits, s)?,
                        None => lo,
                    }
                }
            };
            l.vals.insert(arg(1)?, v);
        }
        op::BITCAST if result64 || ty64(l, 2) => {
            // Between 64-bit integers, or a 64-bit integer and a two-word vector.
            let v = l.get(arg(2)?)?;
            if !matches!(v, Val::Vec { n: 2, .. }) {
                return Err(Error::Shape("bitcast of a 64-bit integer"));
            }
            l.vals.insert(arg(1)?, v);
        }
        op::LOAD if result64 => {
            let (ty, id, ptr) = (arg(0)?, arg(1)?, arg(2)?);
            match l.get(ptr)? {
                Val::BufPtr { binding, index, stride, offset } => {
                    let (addr, off) = l.address(binding, index, stride, offset)?;
                    let w = l.val(2);
                    l.emit(OpR::Ldg { d: (w, 0), addr, off, mem: Mem::B64 });
                    l.vals.insert(id, Val::Vec { n: 2, r: [(w, 0), (w, 1), VRZ, VRZ] });
                }
                Val::PushPtr { offset } => {
                    // A 64-bit push constant (a buffer address, typically): two words of
                    // the root table.
                    if offset % 8 != 0 || offset + 8 > abi::PUSH_MAX {
                        return Err(Error::Shape("64-bit push constant placement"));
                    }
                    l.push_bytes = l.push_bytes.max(offset + 8);
                    let lo = l.reg(Val::Cb(abi::PUSH + offset as u16))?;
                    let hi = l.reg(Val::Cb(abi::PUSH + offset as u16 + 4))?;
                    l.vals.insert(id, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
                }
                Val::AddrPtr { slot } => {
                    let at = abi::BUFFERS + 8 * slot as u16;
                    let (lo, hi) = (l.reg(Val::Cb(at))?, l.reg(Val::Cb(at + 4))?);
                    l.vals.insert(id, Val::Vec { n: 2, r: [lo, hi, VRZ, VRZ] });
                }
                Val::VarPtr { .. } | Val::LocalPtr { .. } => return Ok(false),
                _ => return Err(Error::Shape("64-bit load from this storage")),
            }
            let _ = ty;
        }
        op::STORE if ty64(l, 1) => {
            let (ptr, obj) = (arg(0)?, arg(1)?);
            match l.get(ptr)? {
                Val::BufPtr { binding, index, stride, offset } => {
                    // STG.E.64 takes an aligned register pair.
                    let (xl, xh) = l.w64(obj)?;
                    let w = l.val(2);
                    l.emit(OpR::Mov { d: (w, 0), s: SrcR::Reg(xl) });
                    l.emit(OpR::Mov { d: (w, 1), s: SrcR::Reg(xh) });
                    let (addr, off) = l.address(binding, index, stride, offset)?;
                    l.emit(OpR::Stg { addr, data: (w, 0), off, mem: Mem::B64 });
                }
                Val::VarPtr { .. } | Val::LocalPtr { .. } => return Ok(false),
                _ => return Err(Error::Shape("64-bit store to this storage")),
            }
        }
        op::PHI | op::SELECT | op::VARIABLE | op::LOAD | op::STORE | op::FUNCTION_CALL => return Ok(false),
        // An operation that reads a 64-bit operand into a 32-bit result (a float
        // conversion, say) fails in the generic code, which takes no register pair.
        _ if result64 => {
            return Err(Error::Shape("this 64-bit integer operation"));
        }
        _ => return Ok(false),
    }
    Ok(true)
}
