// SPDX-License-Identifier: GPL-3.0-only
//! Tier-2 Optimizing SSA IR, Polymorphic Inline Cache & OSR (On-Stack Replacement) Engine.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate dependencies.
//!
//! Architecture:
//! - **Typed SSA IR** ([`SsaFunction`], [`BasicBlock`], [`SsaDef`], [`SsaInst`], [`SsaType`]):
//!   Explicitly typed SSA values (`Int32`, `Float64`, `Bool`, `Object`, `Any`) with checked
//!   32-bit integer arithmetic, speculative shape/type guards, polymorphic IC property ops,
//!   `Phi` nodes, and structured control flow.
//! - **Optimization Pipeline** ([`optimize_ssa`]):
//!   1. **Constant Folding & Algebraic Simplification** (`x + 0 -> x`, `x * 1 -> x`,
//!      `x * 0 -> 0`, `x - 0 -> x`, `x - x -> 0`, constant arithmetic & branch folding).
//!   2. **Global Value Numbering (GVN) & Redundant Guard Elimination (RGE)** over the
//!      computed dominator tree (Cooper–Harvey–Kennedy), eliminating duplicate
//!      `GuardShape(obj, shape_id)` and `GuardInt32(val)` in dominated blocks while
//!      respecting `StorePropIc` shape-mutation invalidation.
//!   3. **Loop-Invariant Code Motion (LICM)** hoisting invariant constants and loop-header
//!      `GuardShape` / pure expressions into single-entry loop preheaders.
//!   4. **Dead Code Elimination (DCE)** via backward worklist liveness sweep.
//! - **Polymorphic Inline Cache** ([`PolyIc`]):
//!   `Uninitialized` -> `Monomorphic(1)` -> `Polymorphic(2..=4)` -> `Megamorphic` with
//!   bounded fallback table and hit/miss telemetry.
//! - **OSR & Speculative Deoptimization** ([`OsrManager`], [`DeoptFrame`], [`exec_ssa`]):
//!   Hot-loop back-edge profiling (`OSR_THRESHOLD`), Tier-2 SSA execution, and lossless
//!   deoptimization bailout capturing full architectural register state.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Unique identifier for an SSA value.
pub type ValueId = u32;

/// Unique identifier for a basic block within an [`SsaFunction`].
pub type BlockId = u32;

/// Hidden-class shape identifier (aligned with `shape_ic::ShapeId`).
pub type ShapeId = u32;

/// Direct object property slot index (aligned with `shape_ic::SlotIdx`).
pub type SlotIdx = u16;

/// Deterministic 64-bit property key hash (e.g. FNV-1a).
pub type PropKey = u64;

/// Index into a function's inline-cache table.
pub type IcId = u16;

/// Baseline bytecode program counter used for OSR entry and deoptimization resume.
pub type OsrPc = u32;

/// Object handle inside [`Tier2Heap`].
pub type ObjId = u32;

/// Default hot-loop back-edge invocation threshold for triggering OSR tier-up.
pub const OSR_THRESHOLD: u32 = 64;

/// Maximum number of distinct shapes held inline in [`PolyIcState::Polymorphic`].
pub const POLY_IC_MAX_ENTRIES: usize = 4;

/// Maximum bounded entries retained in a megamorphic IC lookup table.
pub const MEGAMORPHIC_TABLE_CAP: usize = 64;

/// Static/speculative type of an SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SsaType {
    Int32,
    Float64,
    Bool,
    Object,
    Any,
}

/// Runtime value manipulated by [`exec_ssa`] and captured in [`DeoptFrame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SsaValue {
    Int32(i32),
    Float64(f64),
    Bool(bool),
    Object(ObjId),
    Undefined,
}

impl SsaValue {
    /// Returns the runtime [`SsaType`] corresponding to this value.
    #[inline]
    pub const fn ssa_type(self) -> SsaType {
        match self {
            Self::Int32(_) => SsaType::Int32,
            Self::Float64(_) => SsaType::Float64,
            Self::Bool(_) => SsaType::Bool,
            Self::Object(_) => SsaType::Object,
            Self::Undefined => SsaType::Any,
        }
    }

    #[inline]
    pub const fn as_i32(self) -> Option<i32> {
        match self {
            Self::Int32(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_f64(self) -> Option<f64> {
        match self {
            Self::Float64(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_obj(self) -> Option<ObjId> {
        match self {
            Self::Object(id) => Some(id),
            _ => None,
        }
    }
}

/// Reason a Tier-2 execution bailed out to baseline via [`DeoptFrame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeoptReason {
    ShapeMismatch { expected: ShapeId, actual: ShapeId },
    NotInt32 { actual_type: SsaType },
    NotFloat64 { actual_type: SsaType },
    NotBool { actual_type: SsaType },
    NotObject { actual_type: SsaType },
    Int32Overflow,
    MissingProperty { key: PropKey },
    InvalidObject { obj: ObjId },
    ExplicitDeopt,
    FuelExhausted,
}

/// SSA instruction set for the Tier-2 optimizing compiler.
#[derive(Clone, Debug, PartialEq)]
pub enum SsaInst {
    ConstI32(i32),
    ConstF64(f64),
    /// Checked 32-bit integer addition; deoptimizes on signed overflow or non-Int32 operand.
    AddI32 { lhs: ValueId, rhs: ValueId, deopt_pc: OsrPc },
    /// Checked 32-bit integer subtraction; deoptimizes on signed overflow or non-Int32 operand.
    SubI32 { lhs: ValueId, rhs: ValueId, deopt_pc: OsrPc },
    /// Checked 32-bit integer multiplication; deoptimizes on signed overflow or non-Int32 operand.
    MulI32 { lhs: ValueId, rhs: ValueId, deopt_pc: OsrPc },
    AddF64 { lhs: ValueId, rhs: ValueId },
    MulF64 { lhs: ValueId, rhs: ValueId },
    CmpLtI32 { lhs: ValueId, rhs: ValueId },
    LoadPropIc { obj: ValueId, key: PropKey, ic_id: IcId, deopt_pc: OsrPc },
    StorePropIc { obj: ValueId, key: PropKey, val: ValueId, ic_id: IcId, deopt_pc: OsrPc },
    GuardShape { obj: ValueId, expected_shape: ShapeId, deopt_pc: OsrPc },
    GuardInt32 { val: ValueId, deopt_pc: OsrPc },
    Phi { incoming: Vec<(BlockId, ValueId)> },
    Jump { target: BlockId },
    Branch { cond: ValueId, then_bb: BlockId, else_bb: BlockId },
    Return { val: Option<ValueId> },
    Deopt { pc: OsrPc, reason: DeoptReason },
}

impl SsaInst {
    /// Returns `true` if this instruction terminates a basic block.
    #[inline]
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Jump { .. } | Self::Branch { .. } | Self::Return { .. } | Self::Deopt { .. }
        )
    }

    /// Returns `true` if this instruction has no observable side effects and may be
    /// removed by Dead Code Elimination when its result is unused.
    #[inline]
    pub const fn is_pure_for_dce(&self) -> bool {
        matches!(
            self,
            Self::ConstI32(_)
                | Self::ConstF64(_)
                | Self::AddI32 { .. }
                | Self::SubI32 { .. }
                | Self::MulI32 { .. }
                | Self::AddF64 { .. }
                | Self::MulF64 { .. }
                | Self::CmpLtI32 { .. }
                | Self::Phi { .. }
        )
    }

    /// Appends every [`ValueId`] read by this instruction into `out`.
    pub fn collect_uses(&self, out: &mut Vec<ValueId>) {
        self.for_each_use(|v| out.push(v));
    }

    /// Visits every [`ValueId`] read by this instruction without allocating.
    #[inline]
    fn for_each_use<F: FnMut(ValueId)>(&self, mut f: F) {
        match self {
            Self::ConstI32(_) | Self::ConstF64(_) | Self::Jump { .. } | Self::Deopt { .. } => {}
            Self::AddI32 { lhs, rhs, .. }
            | Self::SubI32 { lhs, rhs, .. }
            | Self::MulI32 { lhs, rhs, .. }
            | Self::AddF64 { lhs, rhs }
            | Self::MulF64 { lhs, rhs }
            | Self::CmpLtI32 { lhs, rhs } => {
                f(*lhs);
                f(*rhs);
            }
            Self::LoadPropIc { obj, .. } | Self::GuardShape { obj, .. } => {
                f(*obj);
            }
            Self::StorePropIc { obj, val, .. } => {
                f(*obj);
                f(*val);
            }
            Self::GuardInt32 { val, .. } => {
                f(*val);
            }
            Self::Phi { incoming } => {
                for &(_, v) in incoming {
                    f(v);
                }
            }
            Self::Branch { cond, .. } => {
                f(*cond);
            }
            Self::Return { val } => {
                if let Some(v) = val {
                    f(*v);
                }
            }
        }
    }

    /// Returns `true` if `pred` holds for every [`ValueId`] read by this instruction.
    #[inline]
    fn all_uses<F: FnMut(ValueId) -> bool>(&self, mut pred: F) -> bool {
        match self {
            Self::ConstI32(_) | Self::ConstF64(_) | Self::Jump { .. } | Self::Deopt { .. } => true,
            Self::AddI32 { lhs, rhs, .. }
            | Self::SubI32 { lhs, rhs, .. }
            | Self::MulI32 { lhs, rhs, .. }
            | Self::AddF64 { lhs, rhs }
            | Self::MulF64 { lhs, rhs }
            | Self::CmpLtI32 { lhs, rhs } => pred(*lhs) && pred(*rhs),
            Self::LoadPropIc { obj, .. } | Self::GuardShape { obj, .. } => pred(*obj),
            Self::StorePropIc { obj, val, .. } => pred(*obj) && pred(*val),
            Self::GuardInt32 { val, .. } => pred(*val),
            Self::Phi { incoming } => incoming.iter().all(|&(_, v)| pred(v)),
            Self::Branch { cond, .. } => pred(*cond),
            Self::Return { val } => match val {
                Some(v) => pred(*v),
                None => true,
            },
        }
    }

    /// Rewrites operand [`ValueId`]s using `resolve`.
    pub fn rewrite_uses<F: Fn(ValueId) -> ValueId>(&mut self, resolve: F) {
        match self {
            Self::ConstI32(_) | Self::ConstF64(_) | Self::Jump { .. } | Self::Deopt { .. } => {}
            Self::AddI32 { lhs, rhs, .. }
            | Self::SubI32 { lhs, rhs, .. }
            | Self::MulI32 { lhs, rhs, .. }
            | Self::AddF64 { lhs, rhs }
            | Self::MulF64 { lhs, rhs }
            | Self::CmpLtI32 { lhs, rhs } => {
                *lhs = resolve(*lhs);
                *rhs = resolve(*rhs);
            }
            Self::LoadPropIc { obj, .. } | Self::GuardShape { obj, .. } => {
                *obj = resolve(*obj);
            }
            Self::StorePropIc { obj, val, .. } => {
                *obj = resolve(*obj);
                *val = resolve(*val);
            }
            Self::GuardInt32 { val, .. } => {
                *val = resolve(*val);
            }
            Self::Phi { incoming } => {
                for (_, v) in incoming.iter_mut() {
                    *v = resolve(*v);
                }
            }
            Self::Branch { cond, .. } => {
                *cond = resolve(*cond);
            }
            Self::Return { val } => {
                if let Some(v) = val.as_mut() {
                    *v = resolve(*v);
                }
            }
        }
    }
}

/// A single typed SSA instruction binding `id: ty = inst`.
#[derive(Clone, Debug, PartialEq)]
pub struct SsaDef {
    pub id: ValueId,
    pub ty: SsaType,
    pub inst: SsaInst,
}

/// A basic block of SSA definitions terminated by a control-flow [`SsaInst`].
#[derive(Clone, Debug, PartialEq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub defs: Vec<SsaDef>,
    pub is_loop_header: bool,
}

impl BasicBlock {
    pub fn new(id: BlockId) -> Self {
        Self {
            id,
            defs: Vec::new(),
            is_loop_header: false,
        }
    }

    /// Returns the successor [`BlockId`]s of this block's terminator.
    pub fn successors(&self) -> Vec<BlockId> {
        let (succs, len) = self.successors_inline();
        succs[..len].to_vec()
    }

    /// Zero-allocation stack array of successor [`BlockId`]s (`0..=2`).
    #[inline]
    fn successors_inline(&self) -> ([BlockId; 2], usize) {
        match self.defs.last().map(|d| &d.inst) {
            Some(SsaInst::Jump { target }) => ([*target, 0], 1),
            Some(SsaInst::Branch { then_bb, else_bb, .. }) => {
                if then_bb == else_bb {
                    ([*then_bb, 0], 1)
                } else {
                    ([*then_bb, *else_bb], 2)
                }
            }
            _ => ([0, 0], 0),
        }
    }
}

/// A complete Tier-2 SSA function with typed parameters, basic blocks, and IC slots.
#[derive(Clone, Debug, PartialEq)]
pub struct SsaFunction {
    pub name: String,
    pub params: Vec<(ValueId, SsaType)>,
    pub blocks: Vec<BasicBlock>,
    pub next_value: ValueId,
    pub ic_count: usize,
}

impl SsaFunction {
    /// Creates an empty [`SsaFunction`] with no parameters or blocks.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
            blocks: Vec::new(),
            next_value: 0,
            ic_count: 0,
        }
    }

    /// Allocates a new function parameter (or OSR live-in variable).
    pub fn add_param(&mut self, ty: SsaType) -> ValueId {
        let id = self.next_value;
        self.next_value += 1;
        self.params.push((id, ty));
        id
    }

    /// Allocates a new basic block and returns its [`BlockId`].
    pub fn add_block(&mut self) -> BlockId {
        let id = self.blocks.len() as BlockId;
        self.blocks.push(BasicBlock::new(id));
        id
    }

    /// Allocates a new inline-cache slot and returns its [`IcId`].
    pub fn add_ic(&mut self) -> IcId {
        let id = self.ic_count as IcId;
        self.ic_count += 1;
        id
    }

    /// Appends an SSA instruction to `block` and returns its [`ValueId`].
    pub fn push_inst(&mut self, block: BlockId, ty: SsaType, inst: SsaInst) -> ValueId {
        let id = self.next_value;
        self.next_value += 1;
        self.blocks[block as usize].defs.push(SsaDef { id, ty, inst });
        id
    }

    /// Inserts an SSA instruction into `block` right before its terminator (or at end).
    pub fn insert_before_terminator(&mut self, block: BlockId, def: SsaDef) {
        let defs = &mut self.blocks[block as usize].defs;
        if defs.last().is_some_and(|d| d.inst.is_terminator()) {
            let idx = defs.len() - 1;
            defs.insert(idx, def);
        } else {
            defs.push(def);
        }
    }

    /// Returns the total number of SSA instructions across all blocks.
    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(|b| b.defs.len()).sum()
    }

    /// Builds a lookup table from [`ValueId`] to its static [`SsaType`].
    pub fn value_types(&self) -> BTreeMap<ValueId, SsaType> {
        let mut map = BTreeMap::new();
        for &(id, ty) in &self.params {
            map.insert(id, ty);
        }
        for bb in &self.blocks {
            for d in &bb.defs {
                map.insert(d.id, d.ty);
            }
        }
        map
    }
}

// ============================================================================
// Optimization Pipeline (`optimize_ssa`)
// ============================================================================

/// Telemetry counters returned by [`optimize_ssa`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptStats {
    pub constants_folded: usize,
    pub algebraic_simplified: usize,
    pub branches_folded: usize,
    pub guards_eliminated: usize,
    pub gvn_eliminated: usize,
    pub licm_hoisted: usize,
    pub dead_eliminated: usize,
    pub iterations: usize,
}

impl OptStats {
    fn total_changes(&self) -> usize {
        self.constants_folded
            + self.algebraic_simplified
            + self.branches_folded
            + self.guards_eliminated
            + self.gvn_eliminated
            + self.licm_hoisted
            + self.dead_eliminated
    }
}

const NO_VAL: ValueId = u32::MAX;

/// Reusable scratch allocations across fixed-point iterations of [`optimize_ssa`].
struct OptScratch {
    types: Vec<Option<SsaType>>,
    consts: Vec<ConstVal>,
    subst: Vec<ValueId>,
    int_table: Vec<Option<(ValueId, ValueId)>>,
    int_undo: Vec<u32>,
    gvn_table: Vec<Option<(GvnKey, ValueId)>>,
    gvn_undo: Vec<u32>,
    shape_table: Vec<Option<((ValueId, ShapeId), ValueId)>>,
    shape_active: Vec<u32>,
    shape_undo: Vec<ShapeUndo>,
    in_body: Vec<bool>,
    defined_in_loop: Vec<bool>,
    def_map: Vec<(BlockId, u32)>,
    live_bits: Vec<u64>,
    worklist: Vec<ValueId>,
}

impl OptScratch {
    fn new(num_vals: usize, num_blocks: usize) -> Self {
        Self {
            types: vec![None; num_vals],
            consts: vec![ConstVal::None; num_vals],
            subst: vec![NO_VAL; num_vals],
            int_table: Vec::new(),
            int_undo: Vec::new(),
            gvn_table: Vec::new(),
            gvn_undo: Vec::new(),
            shape_table: Vec::new(),
            shape_active: Vec::new(),
            shape_undo: Vec::new(),
            in_body: vec![false; num_blocks],
            defined_in_loop: vec![false; num_vals],
            def_map: vec![(NO_VAL, 0); num_vals],
            live_bits: vec![0u64; (num_vals + 63) / 64],
            worklist: Vec::new(),
        }
    }
}

enum ShapeUndo {
    Insert(u32),
    Cleared(Vec<(u32, ((ValueId, ShapeId), ValueId))>),
}

fn max_value_id_plus_one(func: &SsaFunction) -> usize {
    let mut max_id = func.next_value as usize;
    for &(id, _) in &func.params {
        let next = (id as usize).saturating_add(1);
        if next > max_id {
            max_id = next;
        }
    }
    for bb in &func.blocks {
        for def in &bb.defs {
            let next = (def.id as usize).saturating_add(1);
            if next > max_id {
                max_id = next;
            }
        }
    }
    max_id
}

/// Runs the Tier-2 SSA optimization pipeline to a fixed point (bounded at 6 passes):
/// 1. Constant Folding & Algebraic Simplification
/// 2. Global Value Numbering (GVN) & Redundant Guard Elimination (RGE)
/// 3. Loop-Invariant Code Motion (LICM)
/// 4. Dead Code Elimination (DCE)
pub fn optimize_ssa(func: &mut SsaFunction) -> OptStats {
    let mut stats = OptStats::default();
    if func.blocks.is_empty() {
        return stats;
    }

    let num_vals = max_value_id_plus_one(func);
    let mut scratch = OptScratch::new(num_vals, func.blocks.len());
    let mut dom: Option<DomInfo> = None;
    let mut prev_branches_folded = 0usize;

    for _ in 0..6 {
        let before = stats.total_changes();
        stats.iterations += 1;

        pass_const_fold_and_simplify(func, &mut scratch, &mut stats);
        if dom.is_none() || stats.branches_folded != prev_branches_folded {
            dom = Some(DomInfo::compute(func));
            prev_branches_folded = stats.branches_folded;
        }
        let dom_ref = dom.as_ref().unwrap();
        pass_gvn_and_rge(func, dom_ref, &mut scratch, &mut stats);
        pass_licm(func, dom_ref, &mut scratch, &mut stats);
        pass_dce(func, dom_ref, &mut scratch, &mut stats);

        if stats.total_changes() == before {
            break;
        }
    }

    stats
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ConstVal {
    None,
    I32(i32),
    F64(f64),
    Bool(bool),
}

#[inline]
fn resolve_subst_flat(subst: &[ValueId], mut v: ValueId) -> ValueId {
    let mut hops = 0u32;
    while let Some(&next) = subst.get(v as usize) {
        if next == NO_VAL || next == v || hops > 64 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

/// Pass 1: Constant folding, algebraic identities, trivial phi folding, and constant branch folding.
fn pass_const_fold_and_simplify(
    func: &mut SsaFunction,
    scratch: &mut OptScratch,
    stats: &mut OptStats,
) {
    let types = &mut scratch.types;
    let consts = &mut scratch.consts;
    let subst = &mut scratch.subst;
    types.fill(None);
    consts.fill(ConstVal::None);
    subst.fill(NO_VAL);

    for &(id, ty) in &func.params {
        if let Some(slot) = types.get_mut(id as usize) {
            *slot = Some(ty);
        }
    }
    for bb in &func.blocks {
        for d in &bb.defs {
            if let Some(slot) = types.get_mut(d.id as usize) {
                *slot = Some(d.ty);
            }
        }
    }

    let mut has_subst = false;

    for bb in &mut func.blocks {
        for def in &mut bb.defs {
            if has_subst {
                def.inst.rewrite_uses(|v| resolve_subst_flat(subst, v));
            }

            let id_idx = def.id as usize;
            match &def.inst {
                SsaInst::ConstI32(n) => {
                    consts[id_idx] = ConstVal::I32(*n);
                }
                SsaInst::ConstF64(f) => {
                    consts[id_idx] = ConstVal::F64(*f);
                }
                SsaInst::AddI32 { lhs, rhs, .. } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    let lc = consts.get(lhs as usize).copied().unwrap_or(ConstVal::None);
                    let rc = consts.get(rhs as usize).copied().unwrap_or(ConstVal::None);
                    match (lc, rc) {
                        (ConstVal::I32(a), ConstVal::I32(b)) => {
                            if let Some(sum) = a.checked_add(b) {
                                def.inst = SsaInst::ConstI32(sum);
                                def.ty = SsaType::Int32;
                                consts[id_idx] = ConstVal::I32(sum);
                                stats.constants_folded += 1;
                            }
                        }
                        (_, ConstVal::I32(0))
                            if types.get(lhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            subst[id_idx] = lhs;
                            has_subst = true;
                            stats.algebraic_simplified += 1;
                        }
                        (ConstVal::I32(0), _)
                            if types.get(rhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            subst[id_idx] = rhs;
                            has_subst = true;
                            stats.algebraic_simplified += 1;
                        }
                        _ => {}
                    }
                }
                SsaInst::SubI32 { lhs, rhs, .. } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    let lc = consts.get(lhs as usize).copied().unwrap_or(ConstVal::None);
                    let rc = consts.get(rhs as usize).copied().unwrap_or(ConstVal::None);
                    match (lc, rc) {
                        (ConstVal::I32(a), ConstVal::I32(b)) => {
                            if let Some(diff) = a.checked_sub(b) {
                                def.inst = SsaInst::ConstI32(diff);
                                def.ty = SsaType::Int32;
                                consts[id_idx] = ConstVal::I32(diff);
                                stats.constants_folded += 1;
                            }
                        }
                        (_, ConstVal::I32(0))
                            if types.get(lhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            subst[id_idx] = lhs;
                            has_subst = true;
                            stats.algebraic_simplified += 1;
                        }
                        _ if lhs == rhs
                            && types.get(lhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            def.inst = SsaInst::ConstI32(0);
                            def.ty = SsaType::Int32;
                            consts[id_idx] = ConstVal::I32(0);
                            stats.algebraic_simplified += 1;
                        }
                        _ => {}
                    }
                }
                SsaInst::MulI32 { lhs, rhs, .. } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    let lc = consts.get(lhs as usize).copied().unwrap_or(ConstVal::None);
                    let rc = consts.get(rhs as usize).copied().unwrap_or(ConstVal::None);
                    match (lc, rc) {
                        (ConstVal::I32(a), ConstVal::I32(b)) => {
                            if let Some(prod) = a.checked_mul(b) {
                                def.inst = SsaInst::ConstI32(prod);
                                def.ty = SsaType::Int32;
                                consts[id_idx] = ConstVal::I32(prod);
                                stats.constants_folded += 1;
                            }
                        }
                        (_, ConstVal::I32(1))
                            if types.get(lhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            subst[id_idx] = lhs;
                            has_subst = true;
                            stats.algebraic_simplified += 1;
                        }
                        (ConstVal::I32(1), _)
                            if types.get(rhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            subst[id_idx] = rhs;
                            has_subst = true;
                            stats.algebraic_simplified += 1;
                        }
                        (_, ConstVal::I32(0))
                            if types.get(lhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            def.inst = SsaInst::ConstI32(0);
                            def.ty = SsaType::Int32;
                            consts[id_idx] = ConstVal::I32(0);
                            stats.algebraic_simplified += 1;
                        }
                        (ConstVal::I32(0), _)
                            if types.get(rhs as usize).copied().flatten()
                                == Some(SsaType::Int32) =>
                        {
                            def.inst = SsaInst::ConstI32(0);
                            def.ty = SsaType::Int32;
                            consts[id_idx] = ConstVal::I32(0);
                            stats.algebraic_simplified += 1;
                        }
                        _ => {}
                    }
                }
                SsaInst::AddF64 { lhs, rhs } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    if let (ConstVal::F64(a), ConstVal::F64(b)) = (
                        consts.get(lhs as usize).copied().unwrap_or(ConstVal::None),
                        consts.get(rhs as usize).copied().unwrap_or(ConstVal::None),
                    ) {
                        let sum = a + b;
                        def.inst = SsaInst::ConstF64(sum);
                        def.ty = SsaType::Float64;
                        consts[id_idx] = ConstVal::F64(sum);
                        stats.constants_folded += 1;
                    }
                }
                SsaInst::MulF64 { lhs, rhs } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    if let (ConstVal::F64(a), ConstVal::F64(b)) = (
                        consts.get(lhs as usize).copied().unwrap_or(ConstVal::None),
                        consts.get(rhs as usize).copied().unwrap_or(ConstVal::None),
                    ) {
                        let prod = a * b;
                        def.inst = SsaInst::ConstF64(prod);
                        def.ty = SsaType::Float64;
                        consts[id_idx] = ConstVal::F64(prod);
                        stats.constants_folded += 1;
                    }
                }
                SsaInst::CmpLtI32 { lhs, rhs } => {
                    let (lhs, rhs) = (*lhs, *rhs);
                    if let (ConstVal::I32(a), ConstVal::I32(b)) = (
                        consts.get(lhs as usize).copied().unwrap_or(ConstVal::None),
                        consts.get(rhs as usize).copied().unwrap_or(ConstVal::None),
                    ) {
                        consts[id_idx] = ConstVal::Bool(a < b);
                    }
                }
                SsaInst::Phi { incoming } => {
                    // If all incoming operands (excluding self-loops) resolve to one value, simplify.
                    let mut unique: Option<ValueId> = None;
                    let mut all_same = true;
                    for &(_, v) in incoming {
                        if v == def.id {
                            continue;
                        }
                        match unique {
                            None => unique = Some(v),
                            Some(prev) if prev == v => {}
                            Some(_) => {
                                all_same = false;
                                break;
                            }
                        }
                    }
                    if all_same {
                        if let Some(u) = unique {
                            subst[id_idx] = u;
                            has_subst = true;
                            let cu = consts.get(u as usize).copied().unwrap_or(ConstVal::None);
                            if cu != ConstVal::None {
                                consts[id_idx] = cu;
                            }
                            stats.algebraic_simplified += 1;
                        }
                    }
                }
                SsaInst::Branch { cond, then_bb, else_bb } => {
                    if let ConstVal::Bool(b) =
                        consts.get(*cond as usize).copied().unwrap_or(ConstVal::None)
                    {
                        let target = if b { *then_bb } else { *else_bb };
                        def.inst = SsaInst::Jump { target };
                        stats.branches_folded += 1;
                    }
                }
                _ => {}
            }
        }
    }

    if has_subst {
        for bb in &mut func.blocks {
            for def in &mut bb.defs {
                def.inst.rewrite_uses(|v| resolve_subst_flat(subst, v));
            }
        }
    }
}

/// Control-flow graph and dominator tree computed via Cooper–Harvey–Kennedy,
/// augmented with Euler-tour timestamps for O(1) dominance queries.
struct DomInfo {
    reachable: Vec<bool>,
    preds: Vec<Vec<BlockId>>,
    rpo: Vec<BlockId>,
    rpo_num: Vec<u32>,
    dom_children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomInfo {
    fn compute(func: &SsaFunction) -> Self {
        let n = func.blocks.len();
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);

        // Iterative DFS to compute postorder from entry block 0 (zero-alloc successors).
        if n > 0 {
            let mut stack: Vec<(BlockId, u8)> = Vec::with_capacity(n.min(64));
            stack.push((0, 0));
            reachable[0] = true;
            while let Some((bb, idx)) = stack.last_mut() {
                let (succs, succ_len) = func.blocks[*bb as usize].successors_inline();
                let cur_idx = *idx as usize;
                if cur_idx < succ_len {
                    let next = succs[cur_idx];
                    *idx += 1;
                    if (next as usize) < n && !reachable[next as usize] {
                        reachable[next as usize] = true;
                        stack.push((next, 0));
                    }
                } else {
                    postorder.push(*bb);
                    stack.pop();
                }
            }
        }

        let mut rpo = postorder;
        rpo.reverse();
        let mut rpo_num = vec![u32::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_num[b as usize] = i as u32;
        }

        let mut preds = vec![Vec::new(); n];
        for bb in &func.blocks {
            if !reachable[bb.id as usize] {
                continue;
            }
            let (succs, succ_len) = bb.successors_inline();
            for &s in &succs[..succ_len] {
                if (s as usize) < n && reachable[s as usize] {
                    preds[s as usize].push(bb.id);
                }
            }
        }

        let mut idom: Vec<BlockId> = vec![NO_VAL; n];
        if n > 0 {
            idom[0] = 0;
        }

        let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[BlockId]| -> BlockId {
            while b1 != b2 {
                while rpo_num[b1 as usize] > rpo_num[b2 as usize] {
                    let next = idom[b1 as usize];
                    b1 = if next == NO_VAL { 0 } else { next };
                }
                while rpo_num[b2 as usize] > rpo_num[b1 as usize] {
                    let next = idom[b2 as usize];
                    b2 = if next == NO_VAL { 0 } else { next };
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom = NO_VAL;
                for &p in &preds[b as usize] {
                    if idom[p as usize] != NO_VAL {
                        new_idom = if new_idom == NO_VAL {
                            p
                        } else {
                            intersect(p, new_idom, &idom)
                        };
                    }
                }
                if idom[b as usize] != new_idom {
                    idom[b as usize] = new_idom;
                    changed = true;
                }
            }
        }

        let mut dom_children = vec![Vec::new(); n];
        for &b in rpo.iter().skip(1) {
            let parent = idom[b as usize];
            if parent != NO_VAL && parent != b {
                dom_children[parent as usize].push(b);
            }
        }

        // Iterative Euler tour on the dominator tree for O(1) `dominates(a, b)`.
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 && reachable[0] {
            let mut timer = 0u32;
            let mut stack: Vec<(BlockId, usize)> = Vec::with_capacity(n.min(64));
            tin[0] = timer;
            timer += 1;
            stack.push((0, 0));
            while let Some((node, idx)) = stack.last_mut() {
                let children = &dom_children[*node as usize];
                if *idx < children.len() {
                    let child = children[*idx];
                    *idx += 1;
                    tin[child as usize] = timer;
                    timer += 1;
                    stack.push((child, 0));
                } else {
                    tout[*node as usize] = timer;
                    stack.pop();
                }
            }
        }

        Self {
            reachable,
            preds,
            rpo,
            rpo_num,
            dom_children,
            tin,
            tout,
        }
    }

    /// Returns `true` if block `a` dominates block `b` in O(1) time.
    #[inline]
    fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let ai = a as usize;
        let bi = b as usize;
        self.reachable[ai]
            && self.reachable[bi]
            && self.tin[ai] <= self.tin[bi]
            && self.tout[bi] <= self.tout[ai]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GvnKey {
    ConstI32(i32),
    ConstF64(u64),
    AddI32(ValueId, ValueId),
    SubI32(ValueId, ValueId),
    MulI32(ValueId, ValueId),
    AddF64(ValueId, ValueId),
    MulF64(ValueId, ValueId),
    CmpLtI32(ValueId, ValueId),
}

#[inline]
fn hash_gvn_key(key: GvnKey) -> usize {
    let (tag, a, b): (u64, u64, u64) = match key {
        GvnKey::ConstI32(n) => (1, n as u32 as u64, 0),
        GvnKey::ConstF64(bits) => (2, bits, bits >> 32),
        GvnKey::AddI32(x, y) => (3, x as u64, y as u64),
        GvnKey::SubI32(x, y) => (4, x as u64, y as u64),
        GvnKey::MulI32(x, y) => (5, x as u64, y as u64),
        GvnKey::AddF64(x, y) => (6, x as u64, y as u64),
        GvnKey::MulF64(x, y) => (7, x as u64, y as u64),
        GvnKey::CmpLtI32(x, y) => (8, x as u64, y as u64),
    };
    let mut h = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= a.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= b.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn hash_shape_key(obj: ValueId, shape: ShapeId) -> usize {
    let mut h = (obj as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (shape as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 31)) as usize
}

#[inline]
fn gvn_key(inst: &SsaInst) -> Option<GvnKey> {
    let norm = |a: ValueId, b: ValueId| if a <= b { (a, b) } else { (b, a) };
    match *inst {
        SsaInst::ConstI32(n) => Some(GvnKey::ConstI32(n)),
        SsaInst::ConstF64(f) => Some(GvnKey::ConstF64(f.to_bits())),
        SsaInst::AddI32 { lhs, rhs, .. } => {
            let (a, b) = norm(lhs, rhs);
            Some(GvnKey::AddI32(a, b))
        }
        SsaInst::SubI32 { lhs, rhs, .. } => Some(GvnKey::SubI32(lhs, rhs)),
        SsaInst::MulI32 { lhs, rhs, .. } => {
            let (a, b) = norm(lhs, rhs);
            Some(GvnKey::MulI32(a, b))
        }
        SsaInst::AddF64 { lhs, rhs } => {
            let (a, b) = norm(lhs, rhs);
            Some(GvnKey::AddF64(a, b))
        }
        SsaInst::MulF64 { lhs, rhs } => {
            let (a, b) = norm(lhs, rhs);
            Some(GvnKey::MulF64(a, b))
        }
        SsaInst::CmpLtI32 { lhs, rhs } => Some(GvnKey::CmpLtI32(lhs, rhs)),
        _ => None,
    }
}

#[inline]
fn hash_val_id(v: ValueId) -> usize {
    let mut h = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h ^ (h >> 31)) as usize
}

/// Pass 2: Dominator-tree Global Value Numbering (GVN) & Redundant Guard Elimination (RGE).
///
/// Uses scoped open-addressed tables with LIFO undo logs instead of cloning maps per block.
fn pass_gvn_and_rge(
    func: &mut SsaFunction,
    dom: &DomInfo,
    scratch: &mut OptScratch,
    stats: &mut OptStats,
) {
    if func.blocks.is_empty() || !dom.reachable[0] {
        return;
    }

    let mut total_insts = 0usize;
    let mut shape_guard_count = 0usize;
    let mut int_guard_count = 0usize;
    for &bb_id in &dom.rpo {
        let defs = &func.blocks[bb_id as usize].defs;
        total_insts += defs.len();
        for def in defs {
            match def.inst {
                SsaInst::GuardShape { .. } => shape_guard_count += 1,
                SsaInst::GuardInt32 { .. } => int_guard_count += 1,
                _ => {}
            }
        }
    }

    let gvn_cap = total_insts.saturating_mul(2).next_power_of_two().max(16);
    if scratch.gvn_table.len() < gvn_cap {
        scratch.gvn_table.resize(gvn_cap, None);
    }
    scratch.gvn_undo.clear();

    let shape_cap = if shape_guard_count > 0 {
        shape_guard_count.saturating_mul(2).next_power_of_two().max(16)
    } else {
        0
    };
    if scratch.shape_table.len() < shape_cap {
        scratch.shape_table.resize(shape_cap, None);
    }
    scratch.shape_active.clear();
    scratch.shape_undo.clear();

    let int_cap = if int_guard_count > 0 {
        int_guard_count.saturating_mul(2).next_power_of_two().max(16)
    } else {
        0
    };
    if scratch.int_table.len() < int_cap {
        scratch.int_table.resize(int_cap, None);
    }
    scratch.int_undo.clear();
    scratch.subst.fill(NO_VAL);

    struct GvnCtx<'a> {
        func: &'a mut SsaFunction,
        dom: &'a DomInfo,
        gvn_table: &'a mut [Option<(GvnKey, ValueId)>],
        gvn_mask: usize,
        gvn_undo: &'a mut Vec<u32>,
        shape_table: &'a mut [Option<((ValueId, ShapeId), ValueId)>],
        shape_mask: usize,
        shape_active: &'a mut Vec<u32>,
        shape_undo: &'a mut Vec<ShapeUndo>,
        int_table: &'a mut [Option<(ValueId, ValueId)>],
        int_mask: usize,
        int_undo: &'a mut Vec<u32>,
        subst: &'a mut [ValueId],
        has_subst: bool,
        stats: &'a mut OptStats,
    }

    fn visit(bb_id: BlockId, ctx: &mut GvnCtx<'_>) {
        let gvn_mark = ctx.gvn_undo.len();
        let shape_mark = ctx.shape_undo.len();
        let int_mark = ctx.int_undo.len();

        let defs = &mut ctx.func.blocks[bb_id as usize].defs;
        let mut write = 0usize;
        for read in 0..defs.len() {
            let def = &mut defs[read];
            if ctx.has_subst {
                let subst_ref: &[ValueId] = ctx.subst;
                def.inst.rewrite_uses(|v| resolve_subst_flat(subst_ref, v));
            }

            let mut remove = false;
            match &def.inst {
                SsaInst::GuardShape {
                    obj,
                    expected_shape,
                    ..
                } => {
                    let key = (*obj, *expected_shape);
                    let mut idx = hash_shape_key(key.0, key.1) & ctx.shape_mask;
                    loop {
                        match ctx.shape_table[idx] {
                            Some((k, prev)) if k == key => {
                                ctx.subst[def.id as usize] = prev;
                                ctx.has_subst = true;
                                remove = true;
                                ctx.stats.guards_eliminated += 1;
                                break;
                            }
                            Some(_) => {
                                idx = (idx + 1) & ctx.shape_mask;
                            }
                            None => {
                                ctx.shape_table[idx] = Some((key, def.id));
                                ctx.shape_active.push(idx as u32);
                                ctx.shape_undo.push(ShapeUndo::Insert(idx as u32));
                                break;
                            }
                        }
                    }
                }
                SsaInst::GuardInt32 { val, .. } => {
                    let v = *val;
                    let mut idx = hash_val_id(v) & ctx.int_mask;
                    loop {
                        match ctx.int_table[idx] {
                            Some((k, prev)) if k == v => {
                                ctx.subst[def.id as usize] = prev;
                                ctx.has_subst = true;
                                remove = true;
                                ctx.stats.guards_eliminated += 1;
                                break;
                            }
                            Some(_) => {
                                idx = (idx + 1) & ctx.int_mask;
                            }
                            None => {
                                ctx.int_table[idx] = Some((v, def.id));
                                ctx.int_undo.push(idx as u32);
                                break;
                            }
                        }
                    }
                }
                SsaInst::StorePropIc { .. } => {
                    // Conservatively invalidate shape facts after property stores in case
                    // an object transitions shape or aliases another reference.
                    if !ctx.shape_active.is_empty() {
                        let mut saved = Vec::with_capacity(ctx.shape_active.len());
                        for slot in ctx.shape_active.drain(..) {
                            if let Some(entry) = ctx.shape_table[slot as usize].take() {
                                saved.push((slot, entry));
                            }
                        }
                        ctx.shape_undo.push(ShapeUndo::Cleared(saved));
                    }
                }
                _ => {
                    if let Some(key) = gvn_key(&def.inst) {
                        let mut idx = hash_gvn_key(key) & ctx.gvn_mask;
                        loop {
                            match ctx.gvn_table[idx] {
                                Some((k, prev)) if k == key => {
                                    ctx.subst[def.id as usize] = prev;
                                    ctx.has_subst = true;
                                    remove = true;
                                    ctx.stats.gvn_eliminated += 1;
                                    break;
                                }
                                Some(_) => {
                                    idx = (idx + 1) & ctx.gvn_mask;
                                }
                                None => {
                                    ctx.gvn_table[idx] = Some((key, def.id));
                                    ctx.gvn_undo.push(idx as u32);
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if !remove {
                if write != read {
                    defs.swap(write, read);
                }
                write += 1;
            }
        }
        defs.truncate(write);

        let child_count = ctx.dom.dom_children[bb_id as usize].len();
        for ci in 0..child_count {
            let child = ctx.dom.dom_children[bb_id as usize][ci];
            visit(child, ctx);
        }

        // Unwind scoped tables in strict LIFO order so parent/sibling blocks see exact facts.
        while ctx.gvn_undo.len() > gvn_mark {
            let slot = ctx.gvn_undo.pop().unwrap() as usize;
            ctx.gvn_table[slot] = None;
        }
        while ctx.int_undo.len() > int_mark {
            let slot = ctx.int_undo.pop().unwrap() as usize;
            ctx.int_table[slot] = None;
        }
        while ctx.shape_undo.len() > shape_mark {
            match ctx.shape_undo.pop().unwrap() {
                ShapeUndo::Insert(slot) => {
                    ctx.shape_table[slot as usize] = None;
                    ctx.shape_active.pop();
                }
                ShapeUndo::Cleared(saved) => {
                    for (slot, entry) in saved {
                        ctx.shape_table[slot as usize] = Some(entry);
                        ctx.shape_active.push(slot);
                    }
                }
            }
        }
    }

    let mut ctx = GvnCtx {
        func,
        dom,
        gvn_table: &mut scratch.gvn_table[..gvn_cap],
        gvn_mask: gvn_cap - 1,
        gvn_undo: &mut scratch.gvn_undo,
        shape_table: &mut scratch.shape_table[..shape_cap],
        shape_mask: shape_cap.saturating_sub(1),
        shape_active: &mut scratch.shape_active,
        shape_undo: &mut scratch.shape_undo,
        int_table: &mut scratch.int_table[..int_cap],
        int_mask: int_cap.saturating_sub(1),
        int_undo: &mut scratch.int_undo,
        subst: &mut scratch.subst,
        has_subst: false,
        stats,
    };

    visit(0, &mut ctx);
    let has_subst = ctx.has_subst;

    if has_subst {
        let subst_ref: &[ValueId] = &scratch.subst;
        for bb in &mut func.blocks {
            for def in &mut bb.defs {
                def.inst.rewrite_uses(|v| resolve_subst_flat(subst_ref, v));
            }
        }
    }
}

/// Pass 3: Loop-Invariant Code Motion (LICM) for single-entry natural loops.
fn pass_licm(
    func: &mut SsaFunction,
    dom: &DomInfo,
    scratch: &mut OptScratch,
    stats: &mut OptStats,
) {
    if func.blocks.is_empty() {
        return;
    }

    // Discover natural loop back-edges `latch -> header` where `header` dominates `latch`.
    let mut back_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &u in &dom.rpo {
        let (succs, succ_len) = func.blocks[u as usize].successors_inline();
        for &s in &succs[..succ_len] {
            if (s as usize) < func.blocks.len() && dom.dominates(s, u) {
                back_edges.push((s, u));
            }
        }
    }
    if back_edges.is_empty() {
        return;
    }
    // Sort by ascending header BlockId to preserve deterministic processing order.
    back_edges.sort_unstable_by_key(|&(h, _)| h);

    let in_body = &mut scratch.in_body;
    let defined_in_loop = &mut scratch.defined_in_loop;
    let mut body_blocks: Vec<BlockId> = Vec::new();
    let mut defined_ids: Vec<ValueId> = Vec::new();
    let mut worklist: Vec<BlockId> = Vec::new();
    let mut to_hoist: Vec<SsaDef> = Vec::new();
    let mut block_hoist_idx: Vec<usize> = Vec::new();

    let mut edge_i = 0usize;
    while edge_i < back_edges.len() {
        let header = back_edges[edge_i].0;
        body_blocks.clear();
        worklist.clear();

        in_body[header as usize] = true;
        body_blocks.push(header);

        while edge_i < back_edges.len() && back_edges[edge_i].0 == header {
            let latch = back_edges[edge_i].1;
            if !in_body[latch as usize] {
                in_body[latch as usize] = true;
                body_blocks.push(latch);
            }
            worklist.push(latch);
            edge_i += 1;
        }

        while let Some(curr) = worklist.pop() {
            if curr == header {
                continue;
            }
            for &p in &dom.preds[curr as usize] {
                if !in_body[p as usize] {
                    in_body[p as usize] = true;
                    body_blocks.push(p);
                    worklist.push(p);
                }
            }
        }

        func.blocks[header as usize].is_loop_header = true;

        // Require a single outside preheader that jumps unconditionally to `header`.
        let mut outside_count = 0usize;
        let mut preheader = 0 as BlockId;
        for &p in &dom.preds[header as usize] {
            if !in_body[p as usize] {
                outside_count += 1;
                preheader = p;
                if outside_count > 1 {
                    break;
                }
            }
        }
        let valid_preheader = outside_count == 1
            && matches!(
                func.blocks[preheader as usize].defs.last().map(|d| &d.inst),
                Some(SsaInst::Jump { target }) if *target == header
            );
        if !valid_preheader {
            for &b in &body_blocks {
                in_body[b as usize] = false;
            }
            continue;
        }

        // Order loop body blocks by RPO so invariant chains hoist cleanly in one pass.
        if body_blocks.len() > 1 {
            body_blocks.sort_unstable_by_key(|&b| dom.rpo_num[b as usize]);
        }

        // Collect all ValueIds defined inside the loop body and check for shape-mutating stores.
        defined_ids.clear();
        let mut has_store_in_loop = false;
        for &bb_id in &body_blocks {
            for def in &func.blocks[bb_id as usize].defs {
                defined_in_loop[def.id as usize] = true;
                defined_ids.push(def.id);
                if matches!(def.inst, SsaInst::StorePropIc { .. }) {
                    has_store_in_loop = true;
                }
            }
        }

        to_hoist.clear();
        for &bb_id in &body_blocks {
            let executes_unconditionally_on_entry = bb_id == header;
            block_hoist_idx.clear();
            {
                let defs = &func.blocks[bb_id as usize].defs;
                for (idx, def) in defs.iter().enumerate() {
                    let can_hoist = match &def.inst {
                        SsaInst::ConstI32(_) | SsaInst::ConstF64(_) => true,
                        SsaInst::GuardShape { obj, .. } => {
                            executes_unconditionally_on_entry
                                && !has_store_in_loop
                                && !defined_in_loop.get(*obj as usize).copied().unwrap_or(false)
                        }
                        SsaInst::GuardInt32 { val, .. } => {
                            executes_unconditionally_on_entry
                                && !defined_in_loop.get(*val as usize).copied().unwrap_or(false)
                        }
                        SsaInst::AddF64 { .. }
                        | SsaInst::MulF64 { .. }
                        | SsaInst::CmpLtI32 { .. } => def
                            .inst
                            .all_uses(|u| !defined_in_loop.get(u as usize).copied().unwrap_or(false)),
                        _ => false,
                    };

                    if can_hoist {
                        block_hoist_idx.push(idx);
                        // Once hoisted, it is no longer defined inside the loop.
                        defined_in_loop[def.id as usize] = false;
                    }
                }
            }

            if !block_hoist_idx.is_empty() {
                let old_defs = core::mem::take(&mut func.blocks[bb_id as usize].defs);
                let mut kept = Vec::with_capacity(old_defs.len() - block_hoist_idx.len());
                let mut hi = 0usize;
                for (idx, def) in old_defs.into_iter().enumerate() {
                    if hi < block_hoist_idx.len() && idx == block_hoist_idx[hi] {
                        to_hoist.push(def);
                        hi += 1;
                    } else {
                        kept.push(def);
                    }
                }
                func.blocks[bb_id as usize].defs = kept;
            }
        }

        if !to_hoist.is_empty() {
            let hoisted_n = to_hoist.len();
            let pre_defs = &mut func.blocks[preheader as usize].defs;
            let term = if pre_defs.last().is_some_and(|d| d.inst.is_terminator()) {
                pre_defs.pop()
            } else {
                None
            };
            pre_defs.append(&mut to_hoist);
            if let Some(t) = term {
                pre_defs.push(t);
            }
            stats.licm_hoisted += hoisted_n;
        }

        // Reset sparse flags in O(|loop|) instead of clearing entire function arrays.
        for &id in &defined_ids {
            defined_in_loop[id as usize] = false;
        }
        for &b in &body_blocks {
            in_body[b as usize] = false;
        }
    }
}

/// Pass 4: Worklist-based Dead Code Elimination (DCE) using flat bitsets and zero-alloc use visits.
fn pass_dce(
    func: &mut SsaFunction,
    dom: &DomInfo,
    scratch: &mut OptScratch,
    stats: &mut OptStats,
) {
    let def_map = &mut scratch.def_map;
    let num_vals = def_map.len();
    let live_bits = &mut scratch.live_bits;
    let worklist = &mut scratch.worklist;
    def_map.fill((NO_VAL, 0));
    live_bits.fill(0);
    worklist.clear();

    #[inline]
    fn mark_live(live_bits: &mut [u64], num_vals: usize, id: ValueId) -> bool {
        let idx = id as usize;
        if idx >= num_vals {
            return false;
        }
        let word_idx = idx >> 6;
        let mask = 1u64 << (idx & 63);
        let w = &mut live_bits[word_idx];
        if (*w & mask) == 0 {
            *w |= mask;
            return true;
        }
        false
    }

    #[inline]
    fn is_live(live_bits: &[u64], id: ValueId) -> bool {
        let word_idx = (id as usize) >> 6;
        let mask = 1u64 << ((id as usize) & 63);
        live_bits.get(word_idx).is_some_and(|w| (*w & mask) != 0)
    }

    for bb in &func.blocks {
        if !dom.reachable[bb.id as usize] {
            continue;
        }
        for (idx, def) in bb.defs.iter().enumerate() {
            def_map[def.id as usize] = (bb.id, idx as u32);
            if !def.inst.is_pure_for_dce() && mark_live(live_bits, num_vals, def.id) {
                worklist.push(def.id);
            }
        }
    }

    while let Some(v) = worklist.pop() {
        if let Some(&(bb_id, idx)) = def_map.get(v as usize) {
            if bb_id != NO_VAL {
                func.blocks[bb_id as usize].defs[idx as usize]
                    .inst
                    .for_each_use(|u| {
                        if mark_live(live_bits, num_vals, u) {
                            worklist.push(u);
                        }
                    });
            }
        }
    }

    for bb in &mut func.blocks {
        if !dom.reachable[bb.id as usize] {
            let removed = bb.defs.len();
            if removed > 0 {
                bb.defs.clear();
                stats.dead_eliminated += removed;
            }
            continue;
        }
        let before = bb.defs.len();
        bb.defs.retain(|d| is_live(live_bits, d.id));
        stats.dead_eliminated += before - bb.defs.len();
    }
}

// ============================================================================
// Polymorphic Inline Cache (`PolyIc`)
// ============================================================================

/// Cached `(shape_id -> slot)` mapping inside a [`PolyIc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IcEntry {
    pub shape_id: ShapeId,
    pub slot: SlotIdx,
}

impl IcEntry {
    const EMPTY: Self = Self {
        shape_id: u32::MAX,
        slot: u16::MAX,
    };
}

/// Inline-cache polymorphism state machine:
/// `Uninitialized` -> `Monomorphic(1)` -> `Polymorphic(2..=4)` -> `Megamorphic`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyIcState {
    Uninitialized,
    Monomorphic(IcEntry),
    Polymorphic {
        entries: [IcEntry; POLY_IC_MAX_ENTRIES],
        len: u8,
    },
    Megamorphic,
}

const MEGA_INDEX_SIZE: usize = 128;
const MEGA_INDEX_MASK: usize = MEGA_INDEX_SIZE - 1;
const MEGA_INDEX_EMPTY: u8 = u8::MAX;

#[inline]
const fn mega_hash(shape_id: ShapeId) -> usize {
    ((shape_id.wrapping_mul(0x9E37_79B9)) >> 25) as usize & MEGA_INDEX_MASK
}

fn rebuild_mega_index(table: &[IcEntry], index: &mut [u8; MEGA_INDEX_SIZE]) {
    index.fill(MEGA_INDEX_EMPTY);
    for (pos, entry) in table.iter().enumerate() {
        let mut h = mega_hash(entry.shape_id);
        while index[h] != MEGA_INDEX_EMPTY {
            h = (h + 1) & MEGA_INDEX_MASK;
        }
        index[h] = pos as u8;
    }
}

/// Polymorphic Inline Cache with bounded megamorphic fallback and hit/miss telemetry.
#[derive(Clone, Debug)]
pub struct PolyIc {
    pub state: PolyIcState,
    pub hits: u64,
    pub misses: u64,
    mega_table: Vec<IcEntry>,
    mega_index: Option<Box<[u8; MEGA_INDEX_SIZE]>>,
    mega_cursor: usize,
}

impl Default for PolyIc {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyIc {
    /// Creates a fresh [`PolyIc`] in the `Uninitialized` state.
    pub fn new() -> Self {
        Self {
            state: PolyIcState::Uninitialized,
            hits: 0,
            misses: 0,
            mega_table: Vec::new(),
            mega_index: None,
            mega_cursor: 0,
        }
    }

    /// Performs a fast shape-to-slot lookup, updating hit/miss counters.
    #[inline]
    pub fn lookup(&mut self, shape_id: ShapeId) -> Option<SlotIdx> {
        let found = match &self.state {
            PolyIcState::Monomorphic(e) => (e.shape_id == shape_id).then_some(e.slot),
            PolyIcState::Uninitialized => None,
            PolyIcState::Polymorphic { entries, len } => {
                let mut res = None;
                for e in &entries[..(*len as usize)] {
                    if e.shape_id == shape_id {
                        res = Some(e.slot);
                        break;
                    }
                }
                res
            }
            PolyIcState::Megamorphic => {
                if let Some(ref idx_tbl) = self.mega_index {
                    let mut h = mega_hash(shape_id);
                    loop {
                        let pos = idx_tbl[h];
                        if pos == MEGA_INDEX_EMPTY {
                            break None;
                        }
                        let entry = self.mega_table[pos as usize];
                        if entry.shape_id == shape_id {
                            break Some(entry.slot);
                        }
                        h = (h + 1) & MEGA_INDEX_MASK;
                    }
                } else {
                    self.mega_table
                        .iter()
                        .find(|e| e.shape_id == shape_id)
                        .map(|e| e.slot)
                }
            }
        };
        if found.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        found
    }

    /// Records a `(shape_id -> slot)` observation, advancing the IC state machine as needed.
    pub fn record(&mut self, shape_id: ShapeId, slot: SlotIdx) {
        let entry = IcEntry { shape_id, slot };
        match &mut self.state {
            PolyIcState::Uninitialized => {
                self.state = PolyIcState::Monomorphic(entry);
            }
            PolyIcState::Monomorphic(existing) => {
                if existing.shape_id == shape_id {
                    existing.slot = slot;
                } else {
                    let mut entries = [IcEntry::EMPTY; POLY_IC_MAX_ENTRIES];
                    entries[0] = *existing;
                    entries[1] = entry;
                    self.state = PolyIcState::Polymorphic { entries, len: 2 };
                }
            }
            PolyIcState::Polymorphic { entries, len } => {
                let count = *len as usize;
                for existing in &mut entries[..count] {
                    if existing.shape_id == shape_id {
                        existing.slot = slot;
                        return;
                    }
                }
                if count < POLY_IC_MAX_ENTRIES {
                    entries[count] = entry;
                    *len += 1;
                } else {
                    // Transition to Megamorphic, seeding the bounded lookup table with prior entries.
                    self.mega_table.clear();
                    self.mega_table.reserve(count + 1);
                    for &e in &entries[..count] {
                        self.mega_table.push(e);
                    }
                    self.mega_table.push(entry);
                    let mut idx_tbl = Box::new([MEGA_INDEX_EMPTY; MEGA_INDEX_SIZE]);
                    rebuild_mega_index(&self.mega_table, &mut idx_tbl);
                    self.mega_index = Some(idx_tbl);
                    self.mega_cursor = 0;
                    self.state = PolyIcState::Megamorphic;
                }
            }
            PolyIcState::Megamorphic => {
                let idx_tbl = self
                    .mega_index
                    .get_or_insert_with(|| {
                        let mut tbl = Box::new([MEGA_INDEX_EMPTY; MEGA_INDEX_SIZE]);
                        rebuild_mega_index(&self.mega_table, &mut tbl);
                        tbl
                    });
                let mut h = mega_hash(shape_id);
                loop {
                    let pos = idx_tbl[h];
                    if pos == MEGA_INDEX_EMPTY {
                        break;
                    }
                    if self.mega_table[pos as usize].shape_id == shape_id {
                        self.mega_table[pos as usize].slot = slot;
                        return;
                    }
                    h = (h + 1) & MEGA_INDEX_MASK;
                }
                if self.mega_table.len() < MEGAMORPHIC_TABLE_CAP {
                    let new_pos = self.mega_table.len() as u8;
                    self.mega_table.push(entry);
                    idx_tbl[h] = new_pos;
                } else {
                    self.mega_table[self.mega_cursor] = entry;
                    self.mega_cursor = (self.mega_cursor + 1) % MEGAMORPHIC_TABLE_CAP;
                    rebuild_mega_index(&self.mega_table, idx_tbl);
                }
            }
        }
    }

    /// Returns the number of cached entries currently tracked.
    pub fn entry_count(&self) -> usize {
        match &self.state {
            PolyIcState::Uninitialized => 0,
            PolyIcState::Monomorphic(_) => 1,
            PolyIcState::Polymorphic { len, .. } => *len as usize,
            PolyIcState::Megamorphic => self.mega_table.len(),
        }
    }

    #[inline]
    pub const fn is_uninitialized(&self) -> bool {
        matches!(self.state, PolyIcState::Uninitialized)
    }

    #[inline]
    pub const fn is_monomorphic(&self) -> bool {
        matches!(self.state, PolyIcState::Monomorphic(_))
    }

    #[inline]
    pub const fn is_polymorphic(&self) -> bool {
        matches!(self.state, PolyIcState::Polymorphic { .. })
    }

    #[inline]
    pub const fn is_megamorphic(&self) -> bool {
        matches!(self.state, PolyIcState::Megamorphic)
    }

    /// Returns the cache hit ratio in `[0.0, 1.0]`.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

// ============================================================================
// Lightweight Object Heap for Tier-2 SSA Execution
// ============================================================================

/// A hidden-class shaped object with dense property slots.
#[derive(Clone, Debug, PartialEq)]
pub struct HeapObject {
    pub shape_id: ShapeId,
    pub slots: Vec<SsaValue>,
    pub prop_map: Vec<(PropKey, SlotIdx)>,
}

/// Arena-backed object heap used by [`exec_ssa`].
#[derive(Clone, Debug, Default)]
pub struct Tier2Heap {
    objects: Vec<HeapObject>,
}

impl Tier2Heap {
    pub fn new() -> Self {
        Self {
            objects: Vec::new(),
        }
    }

    /// Allocates a new object with `shape_id` and returns its [`ObjId`].
    pub fn alloc_object(&mut self, shape_id: ShapeId) -> ObjId {
        let id = self.objects.len() as ObjId;
        self.objects.push(HeapObject {
            shape_id,
            slots: Vec::new(),
            prop_map: Vec::new(),
        });
        id
    }

    /// Defines or updates property `key` on `obj`, transitioning its shape to `new_shape`.
    pub fn define_prop(
        &mut self,
        obj: ObjId,
        key: PropKey,
        val: SsaValue,
        new_shape: ShapeId,
    ) -> Option<SlotIdx> {
        let o = self.objects.get_mut(obj as usize)?;
        if let Some(&(_, slot)) = o.prop_map.iter().find(|&&(k, _)| k == key) {
            o.slots[slot as usize] = val;
            o.shape_id = new_shape;
            return Some(slot);
        }
        let slot = o.slots.len() as SlotIdx;
        o.slots.push(val);
        o.prop_map.push((key, slot));
        o.shape_id = new_shape;
        Some(slot)
    }

    #[inline]
    pub fn shape_of(&self, obj: ObjId) -> Option<ShapeId> {
        self.objects.get(obj as usize).map(|o| o.shape_id)
    }

    #[inline]
    pub fn get_slot(&self, obj: ObjId, slot: SlotIdx) -> Option<SsaValue> {
        self.objects
            .get(obj as usize)
            .and_then(|o| o.slots.get(slot as usize))
            .copied()
    }

    #[inline]
    pub fn set_slot(&mut self, obj: ObjId, slot: SlotIdx, val: SsaValue) -> bool {
        if let Some(slot_ref) = self
            .objects
            .get_mut(obj as usize)
            .and_then(|o| o.slots.get_mut(slot as usize))
        {
            *slot_ref = val;
            true
        } else {
            false
        }
    }

    /// Slow-path property lookup used on IC miss.
    pub fn lookup_prop_slow(&self, obj: ObjId, key: PropKey) -> Option<SlotIdx> {
        self.objects
            .get(obj as usize)?
            .prop_map
            .iter()
            .find(|&&(k, _)| k == key)
            .map(|&(_, slot)| slot)
    }
}

// ============================================================================
// Tier-2 SSA Register VM & OSR / Speculative Deoptimization
// ============================================================================

/// Architectural state snapshot returned when Tier-2 speculatively deoptimizes.
#[derive(Clone, Debug, PartialEq)]
pub struct DeoptFrame {
    /// Baseline bytecode PC where execution must resume.
    pub pc: OsrPc,
    /// Root cause of the deoptimization bailout.
    pub reason: DeoptReason,
    /// Exact architectural values of all materialized SSA registers at bailout.
    pub locals: Vec<(ValueId, SsaValue)>,
    /// Number of SSA instructions executed before deoptimization.
    pub steps_executed: u64,
}

impl DeoptFrame {
    /// Looks up the materialized value of SSA register `id` at the bailout point.
    pub fn get_local(&self, id: ValueId) -> Option<SsaValue> {
        self.locals
            .binary_search_by_key(&id, |&(k, _)| k)
            .ok()
            .map(|idx| self.locals[idx].1)
    }
}

/// Outcome of executing a Tier-2 [`SsaFunction`].
#[derive(Clone, Debug, PartialEq)]
pub enum ExecOutcome {
    Return(SsaValue),
    Deopt(DeoptFrame),
}

#[cold]
fn build_deopt(
    pc: OsrPc,
    reason: DeoptReason,
    regs: &[Option<SsaValue>],
    sparse: &Option<BTreeMap<ValueId, SsaValue>>,
    steps_executed: u64,
) -> ExecOutcome {
    let mut locals: Vec<(ValueId, SsaValue)> = Vec::new();
    for (idx, slot) in regs.iter().enumerate() {
        if let Some(val) = *slot {
            locals.push((idx as ValueId, val));
        }
    }
    if let Some(ref map) = sparse {
        for (&k, &v) in map {
            locals.push((k, v));
        }
    }
    ExecOutcome::Deopt(DeoptFrame {
        pc,
        reason,
        locals,
        steps_executed,
    })
}

#[inline(always)]
fn reg_get(
    regs: &[Option<SsaValue>],
    sparse: &Option<BTreeMap<ValueId, SsaValue>>,
    id: ValueId,
) -> SsaValue {
    let idx = id as usize;
    if idx < regs.len() {
        regs[idx].unwrap_or(SsaValue::Undefined)
    } else {
        sparse
            .as_ref()
            .and_then(|m| m.get(&id).copied())
            .unwrap_or(SsaValue::Undefined)
    }
}

#[inline(always)]
fn reg_set(
    regs: &mut [Option<SsaValue>],
    sparse: &mut Option<BTreeMap<ValueId, SsaValue>>,
    id: ValueId,
    val: SsaValue,
) {
    let idx = id as usize;
    if idx < regs.len() {
        regs[idx] = Some(val);
    } else {
        sparse.get_or_insert_with(BTreeMap::new).insert(id, val);
    }
}

/// Executes an [`SsaFunction`] (either unoptimized or optimized) in the Tier-2 SSA register VM.
///
/// Never panics on type/shape mismatch, integer overflow, missing properties, or fuel exhaustion;
/// instead returns [`ExecOutcome::Deopt`] with an exact [`DeoptFrame`] snapshot.
pub fn exec_ssa(
    func: &SsaFunction,
    args: &[SsaValue],
    heap: &mut Tier2Heap,
    ics: &mut [PolyIc],
    fuel: u64,
) -> ExecOutcome {
    if func.blocks.is_empty() {
        return ExecOutcome::Return(SsaValue::Undefined);
    }

    const INLINE_REGS: usize = 64;
    if (func.next_value as usize) <= INLINE_REGS {
        let mut inline_regs = [None; INLINE_REGS];
        exec_ssa_with_regs(func, args, heap, ics, fuel, &mut inline_regs)
    } else {
        let mut heap_regs = vec![None; func.next_value as usize];
        exec_ssa_with_regs(func, args, heap, ics, fuel, &mut heap_regs)
    }
}

fn exec_ssa_with_regs(
    func: &SsaFunction,
    args: &[SsaValue],
    heap: &mut Tier2Heap,
    ics: &mut [PolyIc],
    mut fuel: u64,
    regs: &mut [Option<SsaValue>],
) -> ExecOutcome {
    let mut sparse: Option<BTreeMap<ValueId, SsaValue>> = None;
    for (idx, &(param_id, _)) in func.params.iter().enumerate() {
        let val = args.get(idx).copied().unwrap_or(SsaValue::Undefined);
        reg_set(regs, &mut sparse, param_id, val);
    }

    let blocks = func.blocks.as_slice();
    let initial_fuel = fuel;
    let mut cur_bb: BlockId = 0;
    let mut prev_bb: Option<BlockId> = None;

    // Zero-allocation stack scratch for Phi updates (falls back to Vec only if > 8 Phis in a block).
    let mut phi_stack = [(0 as ValueId, SsaValue::Undefined); 8];
    let mut phi_overflow: Vec<(ValueId, SsaValue)> = Vec::new();

    // Per-block Phi layout cache for blocks 0..64:
    // 0 = unknown, 1 = no Phis, 2 = contiguous leading Phis [0..end], 3 = scattered Phis.
    let mut block_phi_kind = [0u8; 64];
    let mut block_phi_end = [0u16; 64];

    loop {
        let Some(bb) = blocks.get(cur_bb as usize) else {
            return build_deopt(
                0,
                DeoptReason::ExplicitDeopt,
                regs,
                &sparse,
                initial_fuel - fuel,
            );
        };
        let defs = bb.defs.as_slice();

        // Classify block Phi layout on first visit for fast hot-loop dispatch.
        let (phi_kind, phi_end) = if (cur_bb as usize) < 64 {
            let mut k = block_phi_kind[cur_bb as usize];
            let mut end = block_phi_end[cur_bb as usize] as usize;
            if k == 0 {
                let mut lead = 0usize;
                while lead < defs.len() && matches!(defs[lead].inst, SsaInst::Phi { .. }) {
                    lead += 1;
                }
                let has_later = defs[lead..]
                    .iter()
                    .any(|d| matches!(d.inst, SsaInst::Phi { .. }));
                if lead == 0 && !has_later {
                    k = 1;
                    end = 0;
                } else if !has_later && lead <= u16::MAX as usize {
                    k = 2;
                    end = lead;
                } else {
                    k = 3;
                    end = 0;
                }
                block_phi_kind[cur_bb as usize] = k;
                block_phi_end[cur_bb as usize] = end as u16;
            }
            (k, end)
        } else {
            (3u8, 0usize)
        };

        // Evaluate all Phi nodes simultaneously from the previous block's register state
        // so cyclic phis in loops do not clobber each other.
        let exec_slice: &[SsaDef] = match phi_kind {
            1 => defs,
            2 => {
                let mut stack_len = 0usize;
                phi_overflow.clear();
                for def in &defs[..phi_end] {
                    if let SsaInst::Phi { incoming } = &def.inst {
                        let chosen = match prev_bb {
                            Some(p) => {
                                let mut found = None;
                                for &(b, v) in incoming {
                                    if b == p {
                                        found = Some(v);
                                        break;
                                    }
                                }
                                found
                                    .or_else(|| incoming.first().map(|&(_, v)| v))
                                    .map(|v| reg_get(regs, &sparse, v))
                                    .unwrap_or(SsaValue::Undefined)
                            }
                            None => incoming
                                .first()
                                .map(|&(_, v)| reg_get(regs, &sparse, v))
                                .unwrap_or(SsaValue::Undefined),
                        };
                        if stack_len < phi_stack.len() {
                            phi_stack[stack_len] = (def.id, chosen);
                            stack_len += 1;
                        } else {
                            phi_overflow.push((def.id, chosen));
                        }
                    }
                }
                for &(id, val) in &phi_stack[..stack_len] {
                    reg_set(regs, &mut sparse, id, val);
                }
                for &(id, val) in &phi_overflow {
                    reg_set(regs, &mut sparse, id, val);
                }
                &defs[phi_end..]
            }
            _ => {
                let mut stack_len = 0usize;
                phi_overflow.clear();
                for def in defs {
                    if let SsaInst::Phi { incoming } = &def.inst {
                        let chosen = prev_bb
                            .and_then(|p| incoming.iter().find(|&&(b, _)| b == p))
                            .or_else(|| incoming.first())
                            .map(|&(_, v)| reg_get(regs, &sparse, v))
                            .unwrap_or(SsaValue::Undefined);
                        if stack_len < phi_stack.len() {
                            phi_stack[stack_len] = (def.id, chosen);
                            stack_len += 1;
                        } else {
                            phi_overflow.push((def.id, chosen));
                        }
                    }
                }
                for &(id, val) in &phi_stack[..stack_len] {
                    reg_set(regs, &mut sparse, id, val);
                }
                for &(id, val) in &phi_overflow {
                    reg_set(regs, &mut sparse, id, val);
                }
                defs
            }
        };

        let mut next_bb: Option<BlockId> = None;
        for def in exec_slice {
            if phi_kind == 3 && matches!(def.inst, SsaInst::Phi { .. }) {
                continue;
            }
            if fuel == 0 {
                return build_deopt(
                    0,
                    DeoptReason::FuelExhausted,
                    regs,
                    &sparse,
                    initial_fuel - fuel,
                );
            }
            fuel -= 1;

            match &def.inst {
                SsaInst::ConstI32(n) => {
                    reg_set(regs, &mut sparse, def.id, SsaValue::Int32(*n));
                }
                SsaInst::ConstF64(f) => {
                    reg_set(regs, &mut sparse, def.id, SsaValue::Float64(*f));
                }
                SsaInst::AddI32 { lhs, rhs, deopt_pc } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Int32(a), SsaValue::Int32(b)) = (lv, rv) else {
                        let actual_type = if lv.as_i32().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotInt32 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    match a.checked_add(b) {
                        Some(sum) => {
                            reg_set(regs, &mut sparse, def.id, SsaValue::Int32(sum));
                        }
                        None => {
                            return build_deopt(
                                *deopt_pc,
                                DeoptReason::Int32Overflow,
                                regs,
                                &sparse,
                                initial_fuel - fuel,
                            );
                        }
                    }
                }
                SsaInst::SubI32 { lhs, rhs, deopt_pc } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Int32(a), SsaValue::Int32(b)) = (lv, rv) else {
                        let actual_type = if lv.as_i32().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotInt32 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    match a.checked_sub(b) {
                        Some(diff) => {
                            reg_set(regs, &mut sparse, def.id, SsaValue::Int32(diff));
                        }
                        None => {
                            return build_deopt(
                                *deopt_pc,
                                DeoptReason::Int32Overflow,
                                regs,
                                &sparse,
                                initial_fuel - fuel,
                            );
                        }
                    }
                }
                SsaInst::MulI32 { lhs, rhs, deopt_pc } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Int32(a), SsaValue::Int32(b)) = (lv, rv) else {
                        let actual_type = if lv.as_i32().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotInt32 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    match a.checked_mul(b) {
                        Some(prod) => {
                            reg_set(regs, &mut sparse, def.id, SsaValue::Int32(prod));
                        }
                        None => {
                            return build_deopt(
                                *deopt_pc,
                                DeoptReason::Int32Overflow,
                                regs,
                                &sparse,
                                initial_fuel - fuel,
                            );
                        }
                    }
                }
                SsaInst::AddF64 { lhs, rhs } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Float64(a), SsaValue::Float64(b)) = (lv, rv) else {
                        let actual_type = if lv.as_f64().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            0,
                            DeoptReason::NotFloat64 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    reg_set(regs, &mut sparse, def.id, SsaValue::Float64(a + b));
                }
                SsaInst::MulF64 { lhs, rhs } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Float64(a), SsaValue::Float64(b)) = (lv, rv) else {
                        let actual_type = if lv.as_f64().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            0,
                            DeoptReason::NotFloat64 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    reg_set(regs, &mut sparse, def.id, SsaValue::Float64(a * b));
                }
                SsaInst::CmpLtI32 { lhs, rhs } => {
                    let lv = reg_get(regs, &sparse, *lhs);
                    let rv = reg_get(regs, &sparse, *rhs);
                    let (SsaValue::Int32(a), SsaValue::Int32(b)) = (lv, rv) else {
                        let actual_type = if lv.as_i32().is_none() {
                            lv.ssa_type()
                        } else {
                            rv.ssa_type()
                        };
                        return build_deopt(
                            0,
                            DeoptReason::NotInt32 { actual_type },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    reg_set(regs, &mut sparse, def.id, SsaValue::Bool(a < b));
                }
                SsaInst::GuardShape {
                    obj,
                    expected_shape,
                    deopt_pc,
                } => {
                    let ov = reg_get(regs, &sparse, *obj);
                    let Some(oid) = ov.as_obj() else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotObject {
                                actual_type: ov.ssa_type(),
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let Some(actual) = heap.shape_of(oid) else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::InvalidObject { obj: oid },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    if actual != *expected_shape {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::ShapeMismatch {
                                expected: *expected_shape,
                                actual,
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    }
                    reg_set(regs, &mut sparse, def.id, ov);
                }
                SsaInst::GuardInt32 { val, deopt_pc } => {
                    let v = reg_get(regs, &sparse, *val);
                    if v.as_i32().is_none() {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotInt32 {
                                actual_type: v.ssa_type(),
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    }
                    reg_set(regs, &mut sparse, def.id, v);
                }
                SsaInst::LoadPropIc {
                    obj,
                    key,
                    ic_id,
                    deopt_pc,
                } => {
                    let ov = reg_get(regs, &sparse, *obj);
                    let Some(oid) = ov.as_obj() else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotObject {
                                actual_type: ov.ssa_type(),
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let Some(shape_id) = heap.shape_of(oid) else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::InvalidObject { obj: oid },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let slot = if let Some(ic) = ics.get_mut(*ic_id as usize) {
                        if let Some(hit_slot) = ic.lookup(shape_id) {
                            hit_slot
                        } else if let Some(slow_slot) = heap.lookup_prop_slow(oid, *key) {
                            ic.record(shape_id, slow_slot);
                            slow_slot
                        } else {
                            return build_deopt(
                                *deopt_pc,
                                DeoptReason::MissingProperty { key: *key },
                                regs,
                                &sparse,
                                initial_fuel - fuel,
                            );
                        }
                    } else if let Some(slow_slot) = heap.lookup_prop_slow(oid, *key) {
                        slow_slot
                    } else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::MissingProperty { key: *key },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let val = heap.get_slot(oid, slot).unwrap_or(SsaValue::Undefined);
                    reg_set(regs, &mut sparse, def.id, val);
                }
                SsaInst::StorePropIc {
                    obj,
                    key,
                    val,
                    ic_id,
                    deopt_pc,
                } => {
                    let ov = reg_get(regs, &sparse, *obj);
                    let Some(oid) = ov.as_obj() else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::NotObject {
                                actual_type: ov.ssa_type(),
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let Some(shape_id) = heap.shape_of(oid) else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::InvalidObject { obj: oid },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let slot = if let Some(ic) = ics.get_mut(*ic_id as usize) {
                        if let Some(hit_slot) = ic.lookup(shape_id) {
                            hit_slot
                        } else if let Some(slow_slot) = heap.lookup_prop_slow(oid, *key) {
                            ic.record(shape_id, slow_slot);
                            slow_slot
                        } else {
                            return build_deopt(
                                *deopt_pc,
                                DeoptReason::MissingProperty { key: *key },
                                regs,
                                &sparse,
                                initial_fuel - fuel,
                            );
                        }
                    } else if let Some(slow_slot) = heap.lookup_prop_slow(oid, *key) {
                        slow_slot
                    } else {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::MissingProperty { key: *key },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    let store_val = reg_get(regs, &sparse, *val);
                    if !heap.set_slot(oid, slot, store_val) {
                        return build_deopt(
                            *deopt_pc,
                            DeoptReason::InvalidObject { obj: oid },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    }
                    reg_set(regs, &mut sparse, def.id, store_val);
                }
                SsaInst::Jump { target } => {
                    next_bb = Some(*target);
                    break;
                }
                SsaInst::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let cv = reg_get(regs, &sparse, *cond);
                    let Some(b) = cv.as_bool() else {
                        return build_deopt(
                            0,
                            DeoptReason::NotBool {
                                actual_type: cv.ssa_type(),
                            },
                            regs,
                            &sparse,
                            initial_fuel - fuel,
                        );
                    };
                    next_bb = Some(if b { *then_bb } else { *else_bb });
                    break;
                }
                SsaInst::Return { val } => {
                    let ret = val
                        .map(|v| reg_get(regs, &sparse, v))
                        .unwrap_or(SsaValue::Undefined);
                    return ExecOutcome::Return(ret);
                }
                SsaInst::Deopt { pc, reason } => {
                    return build_deopt(*pc, *reason, regs, &sparse, initial_fuel - fuel);
                }
                SsaInst::Phi { .. } => {}
            }
        }

        match next_bb {
            Some(target) => {
                prev_bb = Some(cur_bb);
                cur_bb = target;
            }
            None => return ExecOutcome::Return(SsaValue::Undefined),
        }
    }
}

/// Compiled Tier-2 OSR entry installed inside [`OsrManager`].
#[derive(Clone, Debug)]
pub struct OsrUnit {
    pub func: SsaFunction,
    pub ics: Vec<PolyIc>,
    pub opt_stats: OptStats,
}

/// Manages loop back-edge profiling, OSR tier-up compilation, and deoptimization tracking.
#[derive(Clone, Debug)]
pub struct OsrManager {
    pub threshold: u32,
    back_edge_counts: BTreeMap<OsrPc, u32>,
    units: BTreeMap<OsrPc, OsrUnit>,
    pub tier_up_count: u64,
    pub osr_entries: u64,
    pub deopt_count: u64,
}

impl Default for OsrManager {
    fn default() -> Self {
        Self::new(OSR_THRESHOLD)
    }
}

impl OsrManager {
    /// Creates an [`OsrManager`] with a custom hot-loop back-edge threshold.
    pub fn new(threshold: u32) -> Self {
        Self {
            threshold: threshold.max(1),
            back_edge_counts: BTreeMap::new(),
            units: BTreeMap::new(),
            tier_up_count: 0,
            osr_entries: 0,
            deopt_count: 0,
        }
    }

    /// Records a loop back-edge hit at `loop_pc`.
    /// Returns `true` when the invocation count reaches or exceeds `self.threshold`.
    pub fn record_back_edge(&mut self, loop_pc: OsrPc) -> bool {
        let count = self.back_edge_counts.entry(loop_pc).or_insert(0);
        *count = count.saturating_add(1);
        *count >= self.threshold
    }

    /// Returns the recorded back-edge invocation count for `loop_pc`.
    pub fn back_edge_count(&self, loop_pc: OsrPc) -> u32 {
        self.back_edge_counts.get(&loop_pc).copied().unwrap_or(0)
    }

    /// Returns `true` if a Tier-2 OSR unit is already compiled for `loop_pc`.
    pub fn is_compiled(&self, loop_pc: OsrPc) -> bool {
        self.units.contains_key(&loop_pc)
    }

    /// Runs [`optimize_ssa`] on `func` and installs the resulting Tier-2 unit for `loop_pc`.
    pub fn compile_and_install(&mut self, loop_pc: OsrPc, mut func: SsaFunction) -> OptStats {
        let opt_stats = optimize_ssa(&mut func);
        let ics = vec![PolyIc::new(); func.ic_count];
        self.units.insert(
            loop_pc,
            OsrUnit {
                func,
                ics,
                opt_stats,
            },
        );
        self.tier_up_count += 1;
        opt_stats
    }

    /// Returns a shared reference to the installed [`OsrUnit`] for `loop_pc`.
    pub fn unit(&self, loop_pc: OsrPc) -> Option<&OsrUnit> {
        self.units.get(&loop_pc)
    }

    /// Enters Tier-2 OSR execution at `loop_pc` with baseline `live_state`.
    ///
    /// Returns `None` if `loop_pc` has not been compiled yet. On speculative bailout,
    /// increments `deopt_count` and returns `Some(ExecOutcome::Deopt(frame))` so baseline
    /// execution can resume cleanly with exact architectural state.
    pub fn enter_osr(
        &mut self,
        loop_pc: OsrPc,
        live_state: &[SsaValue],
        heap: &mut Tier2Heap,
        fuel: u64,
    ) -> Option<ExecOutcome> {
        let unit = self.units.get_mut(&loop_pc)?;
        self.osr_entries += 1;
        let outcome = exec_ssa(&unit.func, live_state, heap, &mut unit.ics, fuel);
        if matches!(outcome, ExecOutcome::Deopt(_)) {
            self.deopt_count += 1;
        }
        Some(outcome)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: builds a loop computing `sum_{i=0..n} (i + obj.x)` with an explicit
    /// `GuardShape` inside the loop header so LICM can hoist it.
    fn build_sum_loop_with_shape_guard(expected_shape: ShapeId, prop_key: PropKey) -> SsaFunction {
        let mut f = SsaFunction::new("sum_loop");
        let n_param = f.add_param(SsaType::Int32);
        let obj_param = f.add_param(SsaType::Object);
        let ic = f.add_ic();

        let bb_entry = f.add_block();
        let bb_header = f.add_block();
        let bb_body = f.add_block();
        let bb_exit = f.add_block();

        // Entry / preheader: init i = 0, acc = 0, jump to header.
        let c0 = f.push_inst(bb_entry, SsaType::Int32, SsaInst::ConstI32(0));
        let c1 = f.push_inst(bb_entry, SsaType::Int32, SsaInst::ConstI32(1));
        f.push_inst(bb_entry, SsaType::Any, SsaInst::Jump { target: bb_header });

        // Header: phi(i), phi(acc), guard shape on loop-invariant obj, check i < n.
        let i_phi = f.push_inst(bb_header, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        let acc_phi = f.push_inst(bb_header, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        let _guard = f.push_inst(
            bb_header,
            SsaType::Object,
            SsaInst::GuardShape {
                obj: obj_param,
                expected_shape,
                deopt_pc: 100,
            },
        );
        let cond = f.push_inst(
            bb_header,
            SsaType::Bool,
            SsaInst::CmpLtI32 {
                lhs: i_phi,
                rhs: n_param,
            },
        );
        f.push_inst(
            bb_header,
            SsaType::Any,
            SsaInst::Branch {
                cond,
                then_bb: bb_body,
                else_bb: bb_exit,
            },
        );

        // Body: redundant GuardShape(obj_param, expected_shape), load obj.x, acc += i + x, i += 1.
        let _dup_guard = f.push_inst(
            bb_body,
            SsaType::Object,
            SsaInst::GuardShape {
                obj: obj_param,
                expected_shape,
                deopt_pc: 104,
            },
        );
        let prop_val = f.push_inst(
            bb_body,
            SsaType::Any,
            SsaInst::LoadPropIc {
                obj: obj_param,
                key: prop_key,
                ic_id: ic,
                deopt_pc: 108,
            },
        );
        let prop_i32 = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::GuardInt32 {
                val: prop_val,
                deopt_pc: 112,
            },
        );
        let term = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: prop_i32,
                deopt_pc: 116,
            },
        );
        let next_acc = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: acc_phi,
                rhs: term,
                deopt_pc: 120,
            },
        );
        let next_i = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: c1,
                deopt_pc: 124,
            },
        );
        f.push_inst(bb_body, SsaType::Any, SsaInst::Jump { target: bb_header });

        // Wire Phi incoming edges.
        f.blocks[bb_header as usize].defs[0].inst = SsaInst::Phi {
            incoming: vec![(bb_entry, c0), (bb_body, next_i)],
        };
        f.blocks[bb_header as usize].defs[1].inst = SsaInst::Phi {
            incoming: vec![(bb_entry, c0), (bb_body, next_acc)],
        };

        // Exit: return acc.
        f.push_inst(
            bb_exit,
            SsaType::Int32,
            SsaInst::Return { val: Some(acc_phi) },
        );

        f
    }

    #[test]
    fn test_constant_folding_and_algebraic_simplification() {
        let mut f = SsaFunction::new("const_fold");
        let x = f.add_param(SsaType::Int32);
        let bb = f.add_block();

        let c0 = f.push_inst(bb, SsaType::Int32, SsaInst::ConstI32(0));
        let c1 = f.push_inst(bb, SsaType::Int32, SsaInst::ConstI32(1));
        let c10 = f.push_inst(bb, SsaType::Int32, SsaInst::ConstI32(10));
        let c32 = f.push_inst(bb, SsaType::Int32, SsaInst::ConstI32(32));
        // 10 + 32 -> 42
        let sum = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: c10,
                rhs: c32,
                deopt_pc: 1,
            },
        );
        // x + 0 -> x
        let x_plus_0 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: x,
                rhs: c0,
                deopt_pc: 2,
            },
        );
        // (x + 0) * 1 -> x
        let x_mul_1 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: x_plus_0,
                rhs: c1,
                deopt_pc: 3,
            },
        );
        // x * 0 -> 0
        let x_mul_0 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: x,
                rhs: c0,
                deopt_pc: 4,
            },
        );
        // (x + 42) + 0 -> x + 42
        let res1 = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: x_mul_1,
                rhs: sum,
                deopt_pc: 5,
            },
        );
        let res = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: res1,
                rhs: x_mul_0,
                deopt_pc: 6,
            },
        );
        f.push_inst(bb, SsaType::Int32, SsaInst::Return { val: Some(res) });

        let unopt = f.clone();
        let stats = optimize_ssa(&mut f);
        assert!(stats.constants_folded >= 1);
        assert!(stats.algebraic_simplified >= 3);
        assert!(f.inst_count() < unopt.inst_count());

        let mut heap = Tier2Heap::new();
        let r_unopt = exec_ssa(&unopt, &[SsaValue::Int32(8)], &mut heap, &mut [], 1000);
        let r_opt = exec_ssa(&f, &[SsaValue::Int32(8)], &mut heap, &mut [], 1000);
        assert_eq!(r_unopt, ExecOutcome::Return(SsaValue::Int32(50)));
        assert_eq!(r_opt, r_unopt);
    }

    #[test]
    fn test_constant_branch_folding_eliminates_dead_branch() {
        let mut f = SsaFunction::new("const_branch");
        let bb0 = f.add_block();
        let bb_then = f.add_block();
        let bb_else = f.add_block();

        let c3 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(3));
        let c9 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(9));
        let cmp = f.push_inst(bb0, SsaType::Bool, SsaInst::CmpLtI32 { lhs: c3, rhs: c9 });
        f.push_inst(
            bb0,
            SsaType::Any,
            SsaInst::Branch {
                cond: cmp,
                then_bb: bb_then,
                else_bb: bb_else,
            },
        );

        let v_then = f.push_inst(bb_then, SsaType::Int32, SsaInst::ConstI32(111));
        f.push_inst(
            bb_then,
            SsaType::Int32,
            SsaInst::Return { val: Some(v_then) },
        );

        let v_else = f.push_inst(bb_else, SsaType::Int32, SsaInst::ConstI32(999));
        f.push_inst(
            bb_else,
            SsaType::Int32,
            SsaInst::Return { val: Some(v_else) },
        );

        let stats = optimize_ssa(&mut f);
        assert_eq!(stats.branches_folded, 1);
        assert!(matches!(
            f.blocks[bb0 as usize].defs.last().map(|d| &d.inst),
            Some(SsaInst::Jump { target }) if *target == bb_then
        ));
        // Unreachable else block should be swept empty by DCE.
        assert!(f.blocks[bb_else as usize].defs.is_empty());

        let mut heap = Tier2Heap::new();
        assert_eq!(
            exec_ssa(&f, &[], &mut heap, &mut [], 100),
            ExecOutcome::Return(SsaValue::Int32(111))
        );
    }

    #[test]
    fn test_redundant_guard_shape_elimination_across_dominated_blocks() {
        let mut f = SsaFunction::new("rge_dom");
        let obj = f.add_param(SsaType::Object);
        let flag = f.add_param(SsaType::Bool);

        let bb0 = f.add_block();
        let bb1 = f.add_block();
        let bb2 = f.add_block();

        let _g0 = f.push_inst(
            bb0,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 7,
                deopt_pc: 10,
            },
        );
        f.push_inst(
            bb0,
            SsaType::Any,
            SsaInst::Branch {
                cond: flag,
                then_bb: bb1,
                else_bb: bb2,
            },
        );

        // Both bb1 and bb2 are dominated by bb0; their duplicate GuardShape(obj, 7) must be removed.
        let _g1 = f.push_inst(
            bb1,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 7,
                deopt_pc: 20,
            },
        );
        let c1 = f.push_inst(bb1, SsaType::Int32, SsaInst::ConstI32(1));
        f.push_inst(bb1, SsaType::Int32, SsaInst::Return { val: Some(c1) });

        let _g2 = f.push_inst(
            bb2,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 7,
                deopt_pc: 30,
            },
        );
        let c2 = f.push_inst(bb2, SsaType::Int32, SsaInst::ConstI32(2));
        f.push_inst(bb2, SsaType::Int32, SsaInst::Return { val: Some(c2) });

        let stats = optimize_ssa(&mut f);
        assert_eq!(stats.guards_eliminated, 2);

        let total_guards: usize = f
            .blocks
            .iter()
            .flat_map(|b| b.defs.iter())
            .filter(|d| matches!(d.inst, SsaInst::GuardShape { .. }))
            .count();
        assert_eq!(total_guards, 1);
    }

    #[test]
    fn test_licm_hoists_invariant_guard_and_constants_to_preheader() {
        let mut f = build_sum_loop_with_shape_guard(5, 0xCAFE);
        let unopt = f.clone();

        let stats = optimize_ssa(&mut f);
        // The duplicate GuardShape in bb_body is eliminated by RGE, and the loop-header
        // GuardShape is hoisted into bb_entry (the preheader) by LICM!
        assert!(stats.guards_eliminated >= 1);
        assert!(stats.licm_hoisted >= 1);
        assert!(f.blocks[1].is_loop_header);

        // Preheader (block 0) now contains the hoisted GuardShape.
        assert!(f.blocks[0]
            .defs
            .iter()
            .any(|d| matches!(d.inst, SsaInst::GuardShape { expected_shape: 5, .. })));
        // Neither loop header (block 1) nor loop body (block 2) has any GuardShape left.
        assert!(!f.blocks[1]
            .defs
            .iter()
            .any(|d| matches!(d.inst, SsaInst::GuardShape { .. })));
        assert!(!f.blocks[2]
            .defs
            .iter()
            .any(|d| matches!(d.inst, SsaInst::GuardShape { .. })));

        // Verify semantic equivalence between unoptimized and optimized execution.
        let mut heap = Tier2Heap::new();
        let oid = heap.alloc_object(0);
        heap.define_prop(oid, 0xCAFE, SsaValue::Int32(10), 5);
        let mut ics_unopt = vec![PolyIc::new(); unopt.ic_count];
        let mut ics_opt = vec![PolyIc::new(); f.ic_count];

        let r_unopt = exec_ssa(
            &unopt,
            &[SsaValue::Int32(5), SsaValue::Object(oid)],
            &mut heap,
            &mut ics_unopt,
            10_000,
        );
        let r_opt = exec_ssa(
            &f,
            &[SsaValue::Int32(5), SsaValue::Object(oid)],
            &mut heap,
            &mut ics_opt,
            10_000,
        );
        // sum_{i=0..5} (i + 10) = 10 + 11 + 12 + 13 + 14 = 60
        assert_eq!(r_unopt, ExecOutcome::Return(SsaValue::Int32(60)));
        assert_eq!(r_opt, r_unopt);
    }

    #[test]
    fn test_dce_removes_unused_pure_ssa_chains() {
        let mut f = SsaFunction::new("dce_test");
        let a = f.add_param(SsaType::Float64);
        let b = f.add_param(SsaType::Float64);
        let bb = f.add_block();

        // Live chain: a + b
        let live = f.push_inst(bb, SsaType::Float64, SsaInst::AddF64 { lhs: a, rhs: b });
        // Dead chain: c1, c2, mul, add (never referenced by Return)
        let d1 = f.push_inst(bb, SsaType::Float64, SsaInst::ConstF64(3.5));
        let d2 = f.push_inst(bb, SsaType::Float64, SsaInst::ConstF64(2.0));
        let d3 = f.push_inst(bb, SsaType::Float64, SsaInst::MulF64 { lhs: a, rhs: d1 });
        let _d4 = f.push_inst(bb, SsaType::Float64, SsaInst::AddF64 { lhs: d3, rhs: d2 });

        f.push_inst(bb, SsaType::Float64, SsaInst::Return { val: Some(live) });

        let stats = optimize_ssa(&mut f);
        assert_eq!(stats.dead_eliminated, 4);
        assert_eq!(f.blocks[0].defs.len(), 2); // only `live` and `Return`

        let mut heap = Tier2Heap::new();
        assert_eq!(
            exec_ssa(
                &f,
                &[SsaValue::Float64(1.5), SsaValue::Float64(2.5)],
                &mut heap,
                &mut [],
                100
            ),
            ExecOutcome::Return(SsaValue::Float64(4.0))
        );
    }

    #[test]
    fn test_poly_ic_state_transitions_uninit_mono_poly_mega() {
        let mut ic = PolyIc::new();
        assert!(ic.is_uninitialized());
        assert_eq!(ic.lookup(10), None);
        assert_eq!(ic.misses, 1);

        // 1st shape -> Monomorphic(1)
        ic.record(10, 0);
        assert!(ic.is_monomorphic());
        assert_eq!(ic.entry_count(), 1);
        assert_eq!(ic.lookup(10), Some(0));
        assert_eq!(ic.hits, 1);

        // 2nd, 3rd, 4th shapes -> Polymorphic(2..=4)
        ic.record(20, 1);
        assert!(ic.is_polymorphic());
        assert_eq!(ic.entry_count(), 2);

        ic.record(30, 2);
        ic.record(40, 3);
        assert!(ic.is_polymorphic());
        assert_eq!(ic.entry_count(), 4);
        assert_eq!(ic.lookup(30), Some(2));
        assert_eq!(ic.lookup(40), Some(3));

        // 5th distinct shape -> Megamorphic
        ic.record(50, 4);
        assert!(ic.is_megamorphic());
        assert_eq!(ic.entry_count(), 5);
        assert_eq!(ic.lookup(10), Some(0));
        assert_eq!(ic.lookup(50), Some(4));
        assert!(ic.hit_rate() > 0.7);
    }

    #[test]
    fn test_poly_ic_megamorphic_table_is_strictly_bounded() {
        let mut ic = PolyIc::new();
        for shape in 0..(MEGAMORPHIC_TABLE_CAP as u32 + 32) {
            ic.record(shape, (shape % 16) as SlotIdx);
        }
        assert!(ic.is_megamorphic());
        assert_eq!(ic.entry_count(), MEGAMORPHIC_TABLE_CAP);
    }

    #[test]
    fn test_exec_ssa_equivalence_on_arithmetic_loop_workload() {
        // Computes sum_{i=0..n} (i * 3 - 1) using loop phi nodes and arithmetic.
        let mut f = SsaFunction::new("arith_loop");
        let n = f.add_param(SsaType::Int32);

        let bb0 = f.add_block();
        let bb_hdr = f.add_block();
        let bb_body = f.add_block();
        let bb_exit = f.add_block();

        let c0 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(0));
        let c1 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(1));
        let c3 = f.push_inst(bb0, SsaType::Int32, SsaInst::ConstI32(3));
        f.push_inst(bb0, SsaType::Any, SsaInst::Jump { target: bb_hdr });

        let i_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        let acc_phi = f.push_inst(bb_hdr, SsaType::Int32, SsaInst::Phi { incoming: Vec::new() });
        let cond = f.push_inst(bb_hdr, SsaType::Bool, SsaInst::CmpLtI32 { lhs: i_phi, rhs: n });
        f.push_inst(
            bb_hdr,
            SsaType::Any,
            SsaInst::Branch {
                cond,
                then_bb: bb_body,
                else_bb: bb_exit,
            },
        );

        // Redundant expressions + algebraic identities inside loop body.
        let i_plus_0 = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: c0,
                deopt_pc: 10,
            },
        );
        let scaled = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::MulI32 {
                lhs: i_plus_0,
                rhs: c3,
                deopt_pc: 11,
            },
        );
        let term = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::SubI32 {
                lhs: scaled,
                rhs: c1,
                deopt_pc: 12,
            },
        );
        let next_acc = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: acc_phi,
                rhs: term,
                deopt_pc: 13,
            },
        );
        let next_i = f.push_inst(
            bb_body,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: i_phi,
                rhs: c1,
                deopt_pc: 14,
            },
        );
        f.push_inst(bb_body, SsaType::Any, SsaInst::Jump { target: bb_hdr });

        f.blocks[bb_hdr as usize].defs[0].inst = SsaInst::Phi {
            incoming: vec![(bb0, c0), (bb_body, next_i)],
        };
        f.blocks[bb_hdr as usize].defs[1].inst = SsaInst::Phi {
            incoming: vec![(bb0, c0), (bb_body, next_acc)],
        };

        f.push_inst(bb_exit, SsaType::Int32, SsaInst::Return { val: Some(acc_phi) });

        let unopt = f.clone();
        let _stats = optimize_ssa(&mut f);

        let mut heap = Tier2Heap::new();
        for n_val in [0, 1, 5, 25] {
            let expected: i32 = (0..n_val).map(|i| i * 3 - 1).sum();
            let r_unopt = exec_ssa(&unopt, &[SsaValue::Int32(n_val)], &mut heap, &mut [], 10_000);
            let r_opt = exec_ssa(&f, &[SsaValue::Int32(n_val)], &mut heap, &mut [], 10_000);
            assert_eq!(r_unopt, ExecOutcome::Return(SsaValue::Int32(expected)));
            assert_eq!(r_opt, r_unopt);
        }
    }

    #[test]
    fn test_osr_manager_triggers_at_threshold_and_executes_hot_loop() {
        let mut osr = OsrManager::default();
        let loop_pc: OsrPc = 0x0040;

        // Back-edge count below OSR_THRESHOLD does not trigger tier-up.
        for _ in 0..(OSR_THRESHOLD - 1) {
            assert!(!osr.record_back_edge(loop_pc));
        }
        assert_eq!(osr.back_edge_count(loop_pc), OSR_THRESHOLD - 1);
        assert!(!osr.is_compiled(loop_pc));

        // Hitting OSR_THRESHOLD triggers tier-up!
        assert!(osr.record_back_edge(loop_pc));
        let func = build_sum_loop_with_shape_guard(3, 0x1234);
        let opt_stats = osr.compile_and_install(loop_pc, func);
        assert!(osr.is_compiled(loop_pc));
        assert_eq!(osr.tier_up_count, 1);
        assert!(opt_stats.licm_hoisted >= 1);

        let mut heap = Tier2Heap::new();
        let oid = heap.alloc_object(0);
        heap.define_prop(oid, 0x1234, SsaValue::Int32(7), 3);

        let outcome = osr
            .enter_osr(loop_pc, &[SsaValue::Int32(4), SsaValue::Object(oid)], &mut heap, 5000)
            .expect("OSR unit must be installed");
        // sum_{i=0..4} (i + 7) = 7 + 8 + 9 + 10 = 34
        assert_eq!(outcome, ExecOutcome::Return(SsaValue::Int32(34)));
        assert_eq!(osr.osr_entries, 1);
        assert_eq!(osr.deopt_count, 0);
        // Confirm the PolyIc inside the OSR unit warmed up to Monomorphic with hits!
        let ic = &osr.unit(loop_pc).unwrap().ics[0];
        assert!(ic.is_monomorphic());
        assert_eq!(ic.hits, 3);
        assert_eq!(ic.misses, 1);
    }

    #[test]
    fn test_speculative_deopt_on_shape_mismatch_preserves_exact_state() {
        let mut osr = OsrManager::new(4);
        let loop_pc: OsrPc = 0x0080;
        let func = build_sum_loop_with_shape_guard(99, 0xBEEF);
        osr.compile_and_install(loop_pc, func);

        let mut heap = Tier2Heap::new();
        // Object has shape 42 instead of speculated shape 99!
        let wrong_obj = heap.alloc_object(0);
        heap.define_prop(wrong_obj, 0xBEEF, SsaValue::Int32(5), 42);

        let outcome = osr
            .enter_osr(
                loop_pc,
                &[SsaValue::Int32(10), SsaValue::Object(wrong_obj)],
                &mut heap,
                5000,
            )
            .unwrap();

        match outcome {
            ExecOutcome::Deopt(frame) => {
                assert_eq!(frame.pc, 100);
                assert_eq!(
                    frame.reason,
                    DeoptReason::ShapeMismatch {
                        expected: 99,
                        actual: 42
                    }
                );
                // Exact architectural state of params (n=10, obj=wrong_obj) preserved!
                assert_eq!(frame.get_local(0), Some(SsaValue::Int32(10)));
                assert_eq!(frame.get_local(1), Some(SsaValue::Object(wrong_obj)));
            }
            other => panic!("expected Deopt on shape mismatch, got {:?}", other),
        }
        assert_eq!(osr.deopt_count, 1);
    }

    #[test]
    fn test_checked_int32_overflow_deoptimizes_cleanly_without_panicking() {
        let mut f = SsaFunction::new("overflow_test");
        let a = f.add_param(SsaType::Int32);
        let b = f.add_param(SsaType::Int32);
        let bb = f.add_block();

        let sum = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::AddI32 {
                lhs: a,
                rhs: b,
                deopt_pc: 0x0200,
            },
        );
        f.push_inst(bb, SsaType::Int32, SsaInst::Return { val: Some(sum) });

        optimize_ssa(&mut f);
        let mut heap = Tier2Heap::new();
        let outcome = exec_ssa(
            &f,
            &[SsaValue::Int32(i32::MAX), SsaValue::Int32(1)],
            &mut heap,
            &mut [],
            100,
        );

        match outcome {
            ExecOutcome::Deopt(frame) => {
                assert_eq!(frame.pc, 0x0200);
                assert_eq!(frame.reason, DeoptReason::Int32Overflow);
                assert_eq!(frame.get_local(a), Some(SsaValue::Int32(i32::MAX)));
                assert_eq!(frame.get_local(b), Some(SsaValue::Int32(1)));
            }
            other => panic!("expected Int32Overflow deopt, got {:?}", other),
        }
    }

    #[test]
    fn test_guard_int32_deopt_and_store_prop_ic_invalidation() {
        let mut f = SsaFunction::new("store_and_guard");
        let obj = f.add_param(SsaType::Object);
        let val = f.add_param(SsaType::Any);
        let ic = f.add_ic();
        let bb = f.add_block();

        // Guard shape 1, store property, then guard shape 1 again:
        // Because StorePropIc may mutate shapes, RGE must NOT eliminate the second guard.
        let _g1 = f.push_inst(
            bb,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 1,
                deopt_pc: 10,
            },
        );
        let checked = f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::GuardInt32 { val, deopt_pc: 15 },
        );
        f.push_inst(
            bb,
            SsaType::Int32,
            SsaInst::StorePropIc {
                obj,
                key: 0xAAAA,
                val: checked,
                ic_id: ic,
                deopt_pc: 20,
            },
        );
        let _g2 = f.push_inst(
            bb,
            SsaType::Object,
            SsaInst::GuardShape {
                obj,
                expected_shape: 1,
                deopt_pc: 25,
            },
        );
        let loaded = f.push_inst(
            bb,
            SsaType::Any,
            SsaInst::LoadPropIc {
                obj,
                key: 0xAAAA,
                ic_id: ic,
                deopt_pc: 30,
            },
        );
        f.push_inst(bb, SsaType::Any, SsaInst::Return { val: Some(loaded) });

        let stats = optimize_ssa(&mut f);
        assert_eq!(stats.guards_eliminated, 0);

        let mut heap = Tier2Heap::new();
        let oid = heap.alloc_object(0);
        heap.define_prop(oid, 0xAAAA, SsaValue::Int32(0), 1);
        let mut ics = vec![PolyIc::new(); f.ic_count];

        // Passing Float64 triggers GuardInt32 deopt at pc 15.
        let bad = exec_ssa(
            &f,
            &[SsaValue::Object(oid), SsaValue::Float64(3.14)],
            &mut heap,
            &mut ics,
            100,
        );
        match bad {
            ExecOutcome::Deopt(frame) => {
                assert_eq!(frame.pc, 15);
                assert_eq!(
                    frame.reason,
                    DeoptReason::NotInt32 {
                        actual_type: SsaType::Float64
                    }
                );
            }
            other => panic!("expected NotInt32 deopt, got {:?}", other),
        }

        // Passing Int32 succeeds, writes 77, and reads 77 back via IC hit.
        let ok = exec_ssa(
            &f,
            &[SsaValue::Object(oid), SsaValue::Int32(77)],
            &mut heap,
            &mut ics,
            100,
        );
        assert_eq!(ok, ExecOutcome::Return(SsaValue::Int32(77)));
        assert_eq!(ics[0].hits, 1);
        assert_eq!(ics[0].misses, 1);
    }
}
