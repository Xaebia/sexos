// SPDX-License-Identifier: GPL-3.0-only
//! Node tree to [`Program`] compiler (see the module docs of `shader`).
use super::color::Blend;
use super::ops::{MapInterp, MappingType, MathOp, VecOp};
use super::tex::{NoiseType, VoronoiFeature, VoronoiMetric, WaveType};
use super::vm::{self, Implicit, Op, PRINCIPLED_INS};
use super::{ClosureKind, Instr, Program, Reg, ShadeCtx, ShaderOp, V4};
use crate::nodes::{new_node, Link, Node, NodeTree, Prop, Socket, SocketType, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(K);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Float,
    Vector,
    Color,
}

#[derive(Clone, Copy, Debug)]
enum Src {
    Data(Reg, Kind),
    Shader(Option<u32>),
    None,
}

/// Stack-allocated return buffer for a compiled node's outputs (avoids heap
/// `Vec<Src>` per node for all standard shader nodes; max is LightPath = 14).
enum NodeOuts {
    Inline([Src; 14], u8),
    Heap(Vec<Src>),
}

impl NodeOuts {
    #[inline]
    fn one(s: Src) -> Self {
        let mut a = [Src::None; 14];
        a[0] = s;
        NodeOuts::Inline(a, 1)
    }

    #[inline]
    fn two(s0: Src, s1: Src) -> Self {
        let mut a = [Src::None; 14];
        a[0] = s0;
        a[1] = s1;
        NodeOuts::Inline(a, 2)
    }

    #[inline]
    fn three(s0: Src, s1: Src, s2: Src) -> Self {
        let mut a = [Src::None; 14];
        a[0] = s0;
        a[1] = s1;
        a[2] = s2;
        NodeOuts::Inline(a, 3)
    }

    #[inline]
    fn data(out: Reg, kinds: &[Kind]) -> Self {
        debug_assert!(kinds.len() <= 14);
        let mut a = [Src::None; 14];
        for (i, &k) in kinds.iter().enumerate() {
            a[i] = Src::Data(out + i as Reg, k);
        }
        NodeOuts::Inline(a, kinds.len() as u8)
    }

    #[inline]
    fn none(n: usize) -> Self {
        if n <= 14 {
            NodeOuts::Inline([Src::None; 14], n as u8)
        } else {
            NodeOuts::Heap(vec![Src::None; n])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Src] {
        match self {
            NodeOuts::Inline(a, len) => &a[..*len as usize],
            NodeOuts::Heap(v) => v.as_slice(),
        }
    }
}

/// Cached canonical registry metadata for one `bl_idname` (built at most once
/// per thread, eliminating repeated `new_node` and `String` clones per node).
struct CanonEntry {
    output_ids: Vec<String>,
    inputs: Vec<(String, String, bool, Value)>,
}

impl CanonEntry {
    fn from_node(n: Node) -> Self {
        let output_ids = n.outputs.into_iter().map(|s| s.identifier).collect();
        let inputs = n.inputs.into_iter().map(|s| (s.identifier, s.name, s.enabled, s.value)).collect();
        CanonEntry { output_ids, inputs }
    }

    fn input_value(&self, id: &str) -> Option<&Value> {
        self.inputs
            .iter()
            .find(|(ident, _, _, _)| ident == id)
            .or_else(|| self.inputs.iter().find(|(_, name, enabled, _)| *enabled && name == id))
            .map(|(_, _, _, v)| v)
    }
}

thread_local! {
    static CANON_CACHE: RefCell<FxMap<Box<str>, Option<CanonEntry>>> = RefCell::new(FxMap::default());
}

fn with_canon<R>(idname: &str, f: impl FnOnce(Option<&CanonEntry>) -> R) -> R {
    CANON_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if !map.contains_key(idname) {
            let entry = new_node(idname).map(CanonEntry::from_node);
            map.insert(idname.into(), entry);
        }
        f(map.get(idname).and_then(|e| e.as_ref()))
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CseKey {
    tag: u8,
    p0: u64,
    p1: u64,
    variant: u8,
    n_ins: u8,
    ins: [Reg; 10],
}

fn cse_key(op: &Op, ins: &[Reg], variant: u8) -> Option<CseKey> {
    if ins.len() > 10 {
        return None;
    }
    let (tag, p0, p1): (u8, u64, u64) = match op {
        Op::ColorToFloat => (1, 0, 0),
        Op::VecToFloat => (2, 0, 0),
        Op::FloatToVec => (3, 0, 0),
        Op::ToColor => (4, 0, 0),
        Op::Math { op, clamp } => (5, (*op as u64) | ((*clamp as u64) << 16), 0),
        Op::VecMath(op) => (6, *op as u64, 0),
        Op::MixFloat { clamp } => (7, *clamp as u64, 0),
        Op::MixVec { clamp, non_uniform } => (8, (*clamp as u64) | ((*non_uniform as u64) << 1), 0),
        Op::MixColor { blend, clamp_fac, clamp_result } => (9, (*blend as u64) | ((*clamp_fac as u64) << 16) | ((*clamp_result as u64) << 17), 0),
        Op::MixRgb { blend, use_alpha, clamp } => (10, (*blend as u64) | ((*use_alpha as u64) << 16) | ((*clamp as u64) << 17), 0),
        Op::MapRange { interp, clamp, vector } => (11, (*interp as u64) | ((*clamp as u64) << 16) | ((*vector as u64) << 17), 0),
        Op::Clamp { range } => (12, *range as u64, 0),
        Op::Mapping(ty) => (13, *ty as u64, 0),
        Op::VecRotate { ty, invert } => (14, (*ty as u64) | ((*invert as u64) << 8), 0),
        Op::CombineXyz => (15, 0, 0),
        Op::SeparateXyz => (16, 0, 0),
        Op::CombineColor(m) => (17, *m as u64, 0),
        Op::SeparateColor(m) => (18, *m as u64, 0),
        Op::RgbToBw => (19, 0, 0),
        Op::Invert => (20, 0, 0),
        Op::Gamma => (21, 0, 0),
        Op::BrightContrast => (22, 0, 0),
        Op::HueSat => (23, 0, 0),
        Op::Blackbody => (24, 0, 0),
        Op::Wavelength => (25, 0, 0),
        Op::NormalDot => (26, 0, 0),
        Op::Noise { dims, ty, normalize } => (27, (*dims as u64) | ((*ty as u64) << 8) | ((*normalize as u64) << 16), 0),
        Op::Musgrave { dims, ty } => (28, (*dims as u64) | ((*ty as u64) << 8), 0),
        Op::Voronoi { dims, feature, metric, normalize } => (29, (*dims as u64) | ((*feature as u64) << 8) | ((*metric as u64) << 16) | ((*normalize as u64) << 24), 0),
        Op::Wave { ty, direction, profile } => (30, (*ty as u64) | ((*direction as u64) << 8) | ((*profile as u64) << 16), 0),
        Op::Magic { depth } => (31, *depth as u32 as u64, 0),
        Op::Brick { offset, offset_frequency, squash, squash_frequency } => (
            32,
            (offset.to_bits() as u64) | ((*offset_frequency as u32 as u64) << 32),
            (squash.to_bits() as u64) | ((*squash_frequency as u32 as u64) << 32),
        ),
        Op::Checker => (33, 0, 0),
        Op::Gradient(ty) => (34, *ty as u64, 0),
        Op::WhiteNoise { dims } => (35, *dims as u64, 0),
        Op::Gabor { three_d } => (36, *three_d as u64, 0),
        _ => return None,
    };
    let mut regs = [0u32; 10];
    regs[..ins.len()].copy_from_slice(ins);
    Some(CseKey { tag, p0, p1, variant, n_ins: ins.len() as u8, ins: regs })
}

fn op_n_out(op: &Op) -> usize {
    match op {
        Op::ColorToFloat
        | Op::VecToFloat
        | Op::FloatToVec
        | Op::ToColor
        | Op::Implicit(_)
        | Op::Math { .. }
        | Op::MixFloat { .. }
        | Op::MixVec { .. }
        | Op::MixColor { .. }
        | Op::MixRgb { .. }
        | Op::Clamp { .. }
        | Op::Mapping(_)
        | Op::VecRotate { .. }
        | Op::CombineXyz
        | Op::CombineColor(_)
        | Op::RgbToBw
        | Op::Invert
        | Op::Gamma
        | Op::BrightContrast
        | Op::HueSat
        | Op::RgbCurve(_)
        | Op::VecCurve(_)
        | Op::FloatCurve(_)
        | Op::Blackbody
        | Op::Wavelength
        | Op::Musgrave { .. }
        | Op::Environment { .. }
        | Op::Sky(_)
        | Op::Bump { .. }
        | Op::NormalMap { .. }
        | Op::Displacement { .. }
        | Op::VecDisplacement { .. }
        | Op::VecTransform { .. }
        | Op::Fresnel
        | Op::TangentNode { .. }
        | Op::Wireframe { .. } => 1,
        Op::VecMath(_)
        | Op::MapRange { .. }
        | Op::Ramp(_)
        | Op::NormalDot
        | Op::Noise { .. }
        | Op::Wave { .. }
        | Op::Magic { .. }
        | Op::Brick { .. }
        | Op::Checker
        | Op::Gradient(_)
        | Op::WhiteNoise { .. }
        | Op::Image { .. }
        | Op::LayerWeight
        | Op::VertexColor
        | Op::Ao { .. } => 2,
        Op::SeparateXyz | Op::SeparateColor(_) | Op::Gabor { .. } | Op::LightFalloff | Op::CameraData => 3,
        Op::Attribute { .. } => 4,
        Op::Voronoi { .. } => 5,
        Op::ObjectInfo => 6,
        Op::TexCoord { .. } => 7,
        Op::Geometry => 9,
        Op::LightPath => 14,
    }
}

fn kind_of(t: SocketType) -> Option<Kind> {
    match t {
        SocketType::Float | SocketType::Int | SocketType::Bool => Some(Kind::Float),
        SocketType::Vector | SocketType::Rotation => Some(Kind::Vector),
        SocketType::Color => Some(Kind::Color),
        _ => None,
    }
}

fn value_v4(v: &Value, k: Kind) -> V4 {
    match k {
        Kind::Float => {
            let f = v.as_float();
            [f, f, f, 1.0]
        }
        Kind::Vector => {
            let a = v.as_vector();
            [a[0], a[1], a[2], 0.0]
        }
        Kind::Color => v.as_color(),
    }
}

const NO_LINK: u32 = u32::MAX;
const MEMO_UNVISITED: u32 = u32::MAX;
const MEMO_BUSY: u32 = u32::MAX - 1;

struct Frame<'a> {
    tree: &'a NodeTree,
    /// (parent frame, group node in it).
    parent: Option<(usize, usize)>,
    /// Prefix-sum base offset into `in_links` for each node (`len = nodes.len() + 1`).
    in_base: Vec<u32>,
    /// First non-muted link index feeding `(node, sock)`, or `NO_LINK`.
    in_links: Vec<u32>,
    /// Per-variant memoization slots indexed by `node`: `(pool_offset, len)`.
    /// Lazily populated per variant (0..3); `MEMO_UNVISITED` / `MEMO_BUSY` sentinels.
    memo: [Vec<(u32, u16)>; 3],
}

impl<'a> Frame<'a> {
    fn new(tree: &'a NodeTree, parent: Option<(usize, usize)>) -> Self {
        let n = tree.nodes.len();
        let mut in_base = Vec::with_capacity(n + 1);
        let mut total = 0u32;
        in_base.push(0);
        for node in &tree.nodes {
            total = total.saturating_add(node.inputs.len() as u32);
            in_base.push(total);
        }
        let mut in_links = vec![NO_LINK; total as usize];
        for (li, l) in tree.links.iter().enumerate() {
            if !l.muted && l.to_node < n {
                let b = in_base[l.to_node] as usize;
                let e = in_base[l.to_node + 1] as usize;
                if l.to_socket < e - b && in_links[b + l.to_socket] == NO_LINK {
                    in_links[b + l.to_socket] = li as u32;
                }
            }
        }
        Frame { tree, parent, in_base, in_links, memo: [Vec::new(), Vec::new(), Vec::new()] }
    }

    #[inline]
    fn input_link(&self, node: usize, sock: usize) -> Option<&'a Link> {
        let b = *self.in_base.get(node)? as usize;
        let e = self.in_base[node + 1] as usize;
        if sock >= e - b {
            return None;
        }
        let li = self.in_links[b + sock];
        if li == NO_LINK { None } else { self.tree.links.get(li as usize) }
    }

    #[inline]
    fn ensure_memo(&mut self, v: u8) -> &mut [(u32, u16)] {
        let vi = (v as usize).min(2);
        if self.memo[vi].is_empty() && !self.tree.nodes.is_empty() {
            self.memo[vi].resize(self.tree.nodes.len(), (MEMO_UNVISITED, 0));
        }
        &mut self.memo[vi]
    }
}

struct Compiler<'a> {
    groups: &'a [NodeTree],
    world: bool,
    prog: Program,
    konst: Vec<bool>,
    const_map: FxMap<[u32; 4], Reg>,
    cse_map: FxMap<CseKey, Reg>,
    frames: Vec<Frame<'a>>,
    frame_map: FxMap<(usize, usize), usize>,
    memo_pool: Vec<Src>,
    implicit: [[Option<Reg>; 3]; 4],
    fold_ins: Vec<Reg>,
    folded_any: bool,
    to_disp: bool,
}

/// Compile a material tree. Returns `None` when the tree has no usable
/// output (the renderer then falls back to the legacy fields).
pub(crate) fn compile_material(tree: &NodeTree, groups: &[NodeTree]) -> Option<Program> {
    let out = active_output(tree, "ShaderNodeOutputMaterial")?;
    let mut c = Compiler::new(tree, groups, false);
    let node = &tree.nodes[out];
    if let Some(si) = node.input("Displacement") {
        if c.linked(0, out, si) {
            c.to_disp = true;
            let d: [Reg; 3] = core::array::from_fn(|v| c.get(0, out, "Displacement", v as u8, Kind::Vector));
            c.prog.disp_out = Some(d);
            c.to_disp = false;
            c.clear_phase_caches();
        }
    }
    c.prog.surface = node.input("Surface").and_then(|s| c.shader(0, out, s, 0));
    c.prog.volume = node.input("Volume").and_then(|s| c.shader(0, out, s, 0));
    Some(c.finish())
}

/// Compile a world tree.
pub(crate) fn compile_world(tree: &NodeTree, groups: &[NodeTree]) -> Option<Program> {
    let out = active_output(tree, "ShaderNodeOutputWorld")?;
    let mut c = Compiler::new(tree, groups, true);
    let node = &tree.nodes[out];
    c.prog.surface = node.input("Surface").and_then(|s| c.shader(0, out, s, 0));
    c.prog.volume = node.input("Volume").and_then(|s| c.shader(0, out, s, 0));
    Some(c.finish())
}

/// The output node Cycles renders: target All or Cycles, the active one first.
fn active_output(tree: &NodeTree, idname: &str) -> Option<usize> {
    let ok = |n: &Node| n.idname == idname && matches!(n.enum_prop("target"), "" | "ALL" | "CYCLES");
    let mut first = None;
    for (i, n) in tree.nodes.iter().enumerate() {
        if ok(n) {
            if n.bool_prop("is_active_output") {
                return Some(i);
            }
            first.get_or_insert(i);
        }
    }
    first
}

fn prop_i(n: &Node, k: &str, d: i32) -> i32 {
    match n.prop(k) {
        Some(Prop::Int(i)) => *i,
        Some(Prop::Float(f)) => *f as i32,
        _ => d,
    }
}

fn prop_f(n: &Node, k: &str, d: f32) -> f32 {
    match n.prop(k) {
        Some(Prop::Float(f)) => *f,
        Some(Prop::Int(i)) => *i as f32,
        _ => d,
    }
}

fn prop_v(n: &Node, k: &str, d: [f32; 3]) -> [f32; 3] {
    match n.prop(k) {
        Some(Prop::Vector(v)) => *v,
        _ => d,
    }
}

fn prop_id(n: &Node, k: &str) -> Option<usize> {
    match n.prop(k) {
        Some(Prop::Id(i)) => *i,
        _ => None,
    }
}

fn dims(s: &str) -> u8 {
    match s {
        "1D" => 1,
        "2D" => 2,
        "4D" => 4,
        _ => 3,
    }
}

impl<'a> Compiler<'a> {
    fn new(tree: &'a NodeTree, groups: &'a [NodeTree], world: bool) -> Compiler<'a> {
        Compiler {
            groups,
            world,
            prog: Program::default(),
            konst: Vec::new(),
            const_map: FxMap::default(),
            cse_map: FxMap::default(),
            frames: vec![Frame::new(tree, None)],
            frame_map: FxMap::default(),
            memo_pool: Vec::new(),
            implicit: [[None; 3]; 4],
            fold_ins: Vec::new(),
            folded_any: false,
            to_disp: false,
        }
    }

    fn clear_phase_caches(&mut self) {
        for f in &mut self.frames {
            for m in &mut f.memo {
                m.clear();
            }
        }
        self.memo_pool.clear();
        self.implicit = [[None; 3]; 4];
        self.cse_map.clear();
    }

    fn finish(mut self) -> Program {
        self.prog.info = self.info();
        if self.folded_any {
            self.compact_registers();
        }
        self.prog
    }

    /// Strip dead intermediate constant registers produced by constant folding
    /// so `Program::eval_surface` copies only live registers on every hit.
    fn compact_registers(&mut self) {
        let n_regs = self.prog.init.len();
        if n_regs == 0 {
            return;
        }
        let mut used = vec![false; n_regs];
        if let Some(d) = self.prog.disp_out {
            for r in d {
                if (r as usize) < n_regs {
                    used[r as usize] = true;
                }
            }
        }
        for ins in self.prog.disp.iter().chain(&self.prog.surf) {
            for &r in &ins.ins {
                if (r as usize) < n_regs {
                    used[r as usize] = true;
                }
            }
            let no = op_n_out(&ins.op);
            let base = ins.out as usize;
            for k in 0..no {
                if base + k < n_regs {
                    used[base + k] = true;
                }
            }
        }
        for sh in &self.prog.shaders {
            match sh {
                ShaderOp::Mix { fac, .. } => {
                    if (*fac as usize) < n_regs {
                        used[*fac as usize] = true;
                    }
                }
                ShaderOp::Closure { ins, .. } => {
                    for &r in ins {
                        if (r as usize) < n_regs {
                            used[r as usize] = true;
                        }
                    }
                }
                ShaderOp::Add { .. } => {}
            }
        }
        let live = used.iter().filter(|&&u| u).count();
        if live == n_regs {
            return;
        }
        let mut remap = vec![0u32; n_regs];
        let mut new_init = Vec::with_capacity(live);
        for (r, &u) in used.iter().enumerate() {
            if u {
                remap[r] = new_init.len() as Reg;
                new_init.push(self.prog.init[r]);
            }
        }
        if let Some(d) = &mut self.prog.disp_out {
            for r in d.iter_mut() {
                *r = remap[*r as usize];
            }
        }
        for ins in self.prog.disp.iter_mut().chain(&mut self.prog.surf) {
            for r in &mut ins.ins {
                *r = remap[*r as usize];
            }
            ins.out = remap[ins.out as usize];
        }
        for sh in &mut self.prog.shaders {
            match sh {
                ShaderOp::Mix { fac, .. } => *fac = remap[*fac as usize],
                ShaderOp::Closure { ins, .. } => {
                    for r in ins {
                        *r = remap[*r as usize];
                    }
                }
                ShaderOp::Add { .. } => {}
            }
        }
        self.prog.init = new_init;
    }

    fn info(&self) -> super::ProgramInfo {
        let mut info = super::ProgramInfo::default();
        let mut stack: Vec<u32> = self.prog.surface.into_iter().collect();
        let mut seen = vec![false; self.prog.shaders.len()];
        let zero = |r: Reg| self.konst.get(r as usize).copied().unwrap_or(false) && self.prog.init[r as usize][..3].iter().all(|x| *x == 0.0);
        let is_one = |r: Reg| self.konst.get(r as usize).copied().unwrap_or(false) && self.prog.init[r as usize][0] >= 1.0;
        while let Some(s) = stack.pop() {
            let si = s as usize;
            if si >= seen.len() || seen[si] {
                continue;
            }
            seen[si] = true;
            match &self.prog.shaders[si] {
                ShaderOp::Mix { a, b, .. } | ShaderOp::Add { a, b } => stack.extend(a.iter().chain(b.iter())),
                ShaderOp::Closure { kind, ins } => match kind {
                    ClosureKind::Emission => info.emission |= !(zero(ins[0]) || zero(ins[1])),
                    ClosureKind::Principled { .. } => {
                        info.emission |= !(zero(ins[25]) || zero(ins[26]));
                        info.transparent |= !is_one(ins[4]);
                        info.subsurface |= !zero(ins[6]);
                    }
                    ClosureKind::Transparent => info.transparent = true,
                    ClosureKind::Subsurface => info.subsurface = true,
                    _ => {}
                },
            }
        }
        info.volume = self.prog.volume.is_some();
        if info.volume && self.prog.surface.is_none() {
            info.transparent = true;
        }
        info.uv_tangent = self.prog.surf.iter().chain(&self.prog.disp).any(|i| matches!(i.op, Op::NormalMap { space: 0 } | Op::VecDisplacement { space: 0 } | Op::TangentNode { axis: None }));
        info
    }

    #[inline]
    fn tree(&self, fr: usize) -> &'a NodeTree {
        self.frames[fr].tree
    }

    fn alloc(&mut self, n: usize) -> Reg {
        let r = self.prog.init.len() as Reg;
        let count = n.max(1);
        self.prog.init.resize(self.prog.init.len() + count, [0.0; 4]);
        self.konst.resize(self.konst.len() + count, false);
        r
    }

    fn konst(&mut self, v: V4) -> Reg {
        let key = v.map(f32::to_bits);
        if let Some(&r) = self.const_map.get(&key) {
            return r;
        }
        let r = self.alloc(1);
        self.prog.init[r as usize] = v;
        self.konst[r as usize] = true;
        self.const_map.insert(key, r);
        r
    }

    /// Fold a pure instruction whose inputs are all constant into `vals`,
    /// reusing `self.fold_ins` so no `Vec<Reg>` is allocated on the heap.
    fn fold_into(&mut self, op: Op, ins: &[Reg], n_out: usize, variant: u8) -> [V4; 14] {
        let count = n_out.max(1);
        debug_assert!(count <= 14);
        let old_len = self.prog.init.len();
        self.prog.init.resize(old_len + count, [0.0; 4]);
        let mut fold_ins = core::mem::take(&mut self.fold_ins);
        fold_ins.clear();
        fold_ins.extend_from_slice(ins);
        let instr = Instr { op, ins: fold_ins, out: old_len as Reg, variant };
        vm::exec(&instr, &ShadeCtx::default(), &mut self.prog.init);
        self.fold_ins = instr.ins;
        let mut vals = [[0.0; 4]; 14];
        vals[..count].copy_from_slice(&self.prog.init[old_len..old_len + count]);
        self.prog.init.truncate(old_len);
        self.folded_any = true;
        vals
    }

    /// Emit a single-output instruction, with constant folding and CSE.
    fn emit_one(&mut self, op: Op, ins: &[Reg], variant: u8) -> Reg {
        if op.pure() {
            if ins.iter().all(|&r| self.konst[r as usize]) {
                let vals = self.fold_into(op, ins, 1, variant);
                return self.konst(vals[0]);
            }
            if let Some(key) = cse_key(&op, ins, variant) {
                if let Some(&r) = self.cse_map.get(&key) {
                    return r;
                }
                let out = self.alloc(1);
                let instr = Instr { op, ins: ins.to_vec(), out, variant };
                if self.to_disp {
                    self.prog.disp.push(instr);
                } else {
                    self.prog.surf.push(instr);
                }
                self.cse_map.insert(key, out);
                return out;
            }
        }
        let out = self.alloc(1);
        let instr = Instr { op, ins: ins.to_vec(), out, variant };
        if self.to_disp {
            self.prog.disp.push(instr);
        } else {
            self.prog.surf.push(instr);
        }
        out
    }

    /// Emit a data instruction producing `kinds.len()` outputs, with constant
    /// folding (interning each folded output independently) and CSE.
    fn emit_data(&mut self, op: Op, ins: &[Reg], kinds: &[Kind], variant: u8) -> NodeOuts {
        let n_out = kinds.len();
        if op.pure() {
            if ins.iter().all(|&r| self.konst[r as usize]) {
                let vals = self.fold_into(op, ins, n_out, variant);
                let mut a = [Src::None; 14];
                for (i, &k) in kinds.iter().enumerate() {
                    a[i] = Src::Data(self.konst(vals[i]), k);
                }
                return NodeOuts::Inline(a, n_out as u8);
            }
            if let Some(key) = cse_key(&op, ins, variant) {
                if let Some(&out) = self.cse_map.get(&key) {
                    return NodeOuts::data(out, kinds);
                }
                let out = self.alloc(n_out);
                let instr = Instr { op, ins: ins.to_vec(), out, variant };
                if self.to_disp {
                    self.prog.disp.push(instr);
                } else {
                    self.prog.surf.push(instr);
                }
                self.cse_map.insert(key, out);
                return NodeOuts::data(out, kinds);
            }
        }
        let out = self.alloc(n_out);
        let instr = Instr { op, ins: ins.to_vec(), out, variant };
        if self.to_disp {
            self.prog.disp.push(instr);
        } else {
            self.prog.surf.push(instr);
        }
        NodeOuts::data(out, kinds)
    }

    fn implicit(&mut self, k: Implicit, v: u8) -> Reg {
        let ki = k as usize;
        let vi = (v as usize).min(2);
        if let Some(r) = self.implicit[ki][vi] {
            return r;
        }
        let r = self.emit_one(Op::Implicit(k), &[], v);
        self.implicit[ki][vi] = Some(r);
        r
    }

    fn convert(&mut self, s: Src, k: Kind, v: u8) -> Reg {
        match s {
            Src::Data(r, from) => match (from, k) {
                (a, b) if a == b => r,
                (Kind::Color, Kind::Vector) => r,
                (Kind::Float, _) => self.emit_one(Op::FloatToVec, &[r], v),
                (Kind::Color, Kind::Float) => self.emit_one(Op::ColorToFloat, &[r], v),
                (Kind::Vector, Kind::Float) => self.emit_one(Op::VecToFloat, &[r], v),
                (Kind::Vector, Kind::Color) => self.emit_one(Op::ToColor, &[r], v),
                _ => r,
            },
            _ => self.konst(if k == Kind::Color { [0.0, 0.0, 0.0, 1.0] } else { [0.0; 4] }),
        }
    }

    #[inline]
    fn linked(&self, fr: usize, node: usize, sock: usize) -> bool {
        self.frames[fr].input_link(node, sock).is_some()
    }

    /// What feeds input `sock` of `node` (`Src::None` when unlinked).
    fn input(&mut self, fr: usize, node: usize, sock: usize, v: u8) -> Src {
        let link = self.frames[fr].input_link(node, sock).copied();
        match link {
            Some(l) if l.from_node < self.tree(fr).nodes.len() => self.output(fr, l.from_node, l.from_socket, v),
            _ => Src::None,
        }
    }

    /// The input's link or its own value.
    fn input_or_value(&mut self, fr: usize, node: usize, sock: usize, v: u8) -> Src {
        match self.input(fr, node, sock, v) {
            Src::None => {
                let Some(s) = self.tree(fr).nodes[node].inputs.get(sock) else { return Src::None };
                if s.ty == SocketType::Shader {
                    return Src::Shader(None);
                }
                match kind_of(s.ty) {
                    Some(k) => {
                        let val = value_v4(&s.value, k);
                        Src::Data(self.konst(val), k)
                    }
                    None => Src::None,
                }
            }
            s => s,
        }
    }

    fn output(&mut self, fr: usize, node: usize, sock: usize, v: u8) -> Src {
        let tree = self.tree(fr);
        let Some(n) = tree.nodes.get(node) else { return Src::None };
        let Some(os) = n.outputs.get(sock) else { return Src::None };
        if n.idname == "NodeReroute" {
            let slot = self.frames[fr].ensure_memo(v)[node];
            if slot.0 == MEMO_BUSY {
                return Src::None; // cycle through reroutes
            }
            if slot.0 != MEMO_UNVISITED {
                return self.memo_pool[slot.0 as usize];
            }
            self.frames[fr].ensure_memo(v)[node] = (MEMO_BUSY, 0);
            let res = self.input_or_value(fr, node, 0, v);
            let off = self.memo_pool.len() as u32;
            self.memo_pool.push(res);
            self.frames[fr].ensure_memo(v)[node] = (off, 1);
            return res;
        }
        if n.mute {
            let slot = self.frames[fr].ensure_memo(v)[node];
            if slot.0 == MEMO_BUSY {
                return Src::None; // cycle through muted nodes
            }
            // Blender's internal links: the first input of the same type, else
            // the first data input for a data output.
            let ty = os.ty;
            let pick = n.inputs.iter().position(|s| s.enabled && s.ty == ty).or_else(|| {
                if ty == SocketType::Shader {
                    None
                } else {
                    n.inputs.iter().position(|s| s.enabled && kind_of(s.ty).is_some() && kind_of(ty).is_some())
                }
            });
            return match pick {
                Some(i) => {
                    self.frames[fr].ensure_memo(v)[node] = (MEMO_BUSY, 0);
                    let res = self.input_or_value(fr, node, i, v);
                    self.frames[fr].ensure_memo(v)[node] = (MEMO_UNVISITED, 0);
                    res
                }
                None => Src::None,
            };
        }
        match n.idname.as_str() {
            "NodeGroupInput" => {
                return match self.frames[fr].parent {
                    Some((pf, gn)) => self.input_or_value(pf, gn, sock, v),
                    None => match tree.inputs.get(sock) {
                        Some(i) => match kind_of(i.ty) {
                            Some(k) => {
                                let val = value_v4(&i.default, k);
                                Src::Data(self.konst(val), k)
                            }
                            None => Src::Shader(None),
                        },
                        None => Src::None,
                    },
                };
            }
            "ShaderNodeGroup" => {
                let Some(g) = prop_id(n, "node_tree").and_then(|g| self.groups.get(g)) else { return Src::None };
                if self.frames.len() > 256 || self.depth(fr) > 32 {
                    return Src::None;
                }
                let f = match self.frame_map.get(&(fr, node)) {
                    Some(&f) => f,
                    None => {
                        self.frames.push(Frame::new(g, Some((fr, node))));
                        let f = self.frames.len() - 1;
                        self.frame_map.insert((fr, node), f);
                        f
                    }
                };
                let Some(out) = active_group_output(g) else { return Src::None };
                return self.input_or_value(f, out, sock, v);
            }
            _ => {}
        }
        let slot = self.frames[fr].ensure_memo(v)[node];
        if slot.0 == MEMO_BUSY {
            return Src::None; // a cycle
        }
        if slot.0 != MEMO_UNVISITED {
            return if sock < slot.1 as usize {
                self.memo_pool[slot.0 as usize + sock]
            } else {
                Src::None
            };
        }
        self.frames[fr].ensure_memo(v)[node] = (MEMO_BUSY, 0);
        let outs = self.node(fr, node, v);
        let outs_slice = outs.as_slice();
        let n = &self.tree(fr).nodes[node];
        let off = self.memo_pool.len() as u32;
        let len = n.outputs.len();
        map_outputs_into(&n.idname, &n.outputs, outs_slice, &mut self.memo_pool);
        self.frames[fr].ensure_memo(v)[node] = (off, len.min(u16::MAX as usize) as u16);
        if sock < len {
            self.memo_pool[off as usize + sock]
        } else {
            Src::None
        }
    }

    fn depth(&self, mut fr: usize) -> usize {
        let mut d = 0;
        while let Some((p, _)) = self.frames[fr].parent {
            fr = p;
            d += 1;
        }
        d
    }

    /// The socket index of input `id` on `node` (identifier, then name).
    #[inline]
    fn sock(&self, fr: usize, node: usize, id: &str) -> Option<usize> {
        self.tree(fr).nodes[node].input(id)
    }

    /// Input `id` as a register of kind `k`: its link, its value, or the
    /// canonical default.
    fn get(&mut self, fr: usize, node: usize, id: &str, v: u8, k: Kind) -> Reg {
        match self.sock(fr, node, id) {
            Some(s) => {
                let src = self.input_or_value(fr, node, s, v);
                self.convert(src, k, v)
            }
            None => {
                let idname = self.tree(fr).nodes[node].idname.as_str();
                let val = with_canon(idname, |c| {
                    c.and_then(|c| c.input_value(id))
                        .map_or_else(|| value_v4(&Value::None, k), |v| value_v4(v, k))
                });
                self.konst(val)
            }
        }
    }

    /// Like `get`, with an implicit context value when unlinked.
    fn get_or(&mut self, fr: usize, node: usize, id: &str, v: u8, k: Kind, imp: Implicit) -> Reg {
        if let Some(s) = self.sock(fr, node, id) {
            let src = self.input(fr, node, s, v);
            if !matches!(src, Src::None) {
                return self.convert(src, k, v);
            }
        }
        self.implicit(imp, v)
    }

    #[inline]
    fn f(&mut self, fr: usize, node: usize, id: &str, v: u8) -> Reg {
        self.get(fr, node, id, v, Kind::Float)
    }

    #[inline]
    fn vec(&mut self, fr: usize, node: usize, id: &str, v: u8) -> Reg {
        self.get(fr, node, id, v, Kind::Vector)
    }

    #[inline]
    fn col(&mut self, fr: usize, node: usize, id: &str, v: u8) -> Reg {
        self.get(fr, node, id, v, Kind::Color)
    }

    #[inline]
    fn normal(&mut self, fr: usize, node: usize, id: &str, v: u8) -> Reg {
        self.get_or(fr, node, id, v, Kind::Vector, Implicit::Normal)
    }

    /// Texture vector input: generated coordinates when unlinked.
    #[inline]
    fn texco(&mut self, fr: usize, node: usize, v: u8, imp: Implicit) -> Reg {
        self.get_or(fr, node, "Vector", v, Kind::Vector, imp)
    }

    /// A shader input as a closure-tree index.
    fn shader(&mut self, fr: usize, node: usize, sock: usize, v: u8) -> Option<u32> {
        match self.input(fr, node, sock, v) {
            Src::Shader(s) => s,
            // A colour linked into a shader socket emits (as in Blender).
            Src::Data(r, k) => {
                let c = self.convert(Src::Data(r, k), Kind::Color, v);
                let one = self.konst([1.0; 4]);
                let kind = if self.world { ClosureKind::Background } else { ClosureKind::Emission };
                Some(self.push_shader(ShaderOp::Closure { kind, ins: vec![c, one] }))
            }
            Src::None => None,
        }
    }

    fn shader_id(&mut self, fr: usize, node: usize, id: &str, v: u8) -> Option<u32> {
        let s = self.sock(fr, node, id)?;
        self.shader(fr, node, s, v)
    }

    fn push_shader(&mut self, s: ShaderOp) -> u32 {
        self.prog.shaders.push(s);
        self.prog.shaders.len() as u32 - 1
    }

    fn closure(&mut self, kind: ClosureKind, ins: Vec<Reg>) -> NodeOuts {
        let s = self.push_shader(ShaderOp::Closure { kind, ins });
        NodeOuts::one(Src::Shader(Some(s)))
    }

    /// Compile one node; outputs in the registry's socket order.
    fn node(&mut self, fr: usize, ni: usize, v: u8) -> NodeOuts {
        use Kind::{Color as C, Float as F, Vector as V};
        let n: &'a Node = &self.tree(fr).nodes[ni];
        let ms = |n: &Node| matches!(n.enum_prop("distribution"), "MULTI_GGX" | "");
        match n.idname.as_str() {
            // ---- Shaders
            "ShaderNodeBsdfPrincipled" => {
                let mut ins = Vec::with_capacity(PRINCIPLED_INS.len());
                for &id in &PRINCIPLED_INS {
                    ins.push(match id {
                        "Normal" | "Coat Normal" => self.normal(fr, ni, id, v),
                        "Tangent" => self.get_or(fr, ni, id, v, V, Implicit::Tangent),
                        "Base Color" | "Specular Tint" | "Coat Tint" | "Sheen Tint" | "Emission Color" => self.col(fr, ni, id, v),
                        "Subsurface Radius" => self.vec(fr, ni, id, v),
                        _ => self.f(fr, ni, id, v),
                    });
                }
                self.closure(ClosureKind::Principled { ms: ms(n) }, ins)
            }
            "ShaderNodeBsdfDiffuse" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Roughness", v), self.normal(fr, ni, "Normal", v)];
                self.closure(ClosureKind::Diffuse, ins)
            }
            "ShaderNodeEmission" | "ShaderNodeBackground" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Strength", v)];
                let k = if n.idname == "ShaderNodeBackground" || self.world { ClosureKind::Background } else { ClosureKind::Emission };
                self.closure(k, ins)
            }
            "ShaderNodeBsdfGlass" | "ShaderNodeBsdfRefraction" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Roughness", v), self.f(fr, ni, "IOR", v), self.normal(fr, ni, "Normal", v)];
                let k = if n.idname == "ShaderNodeBsdfGlass" { ClosureKind::Glass { ms: ms(n) } } else { ClosureKind::Refraction { ms: ms(n) } };
                self.closure(k, ins)
            }
            "ShaderNodeBsdfAnisotropic" => {
                let ins = vec![
                    self.col(fr, ni, "Color", v),
                    self.f(fr, ni, "Roughness", v),
                    self.f(fr, ni, "Anisotropy", v),
                    self.f(fr, ni, "Rotation", v),
                    self.normal(fr, ni, "Normal", v),
                    self.get_or(fr, ni, "Tangent", v, V, Implicit::Tangent),
                ];
                self.closure(ClosureKind::Glossy { ms: ms(n) }, ins)
            }
            "ShaderNodeBsdfGlossy" => {
                let zero = self.konst([0.0; 4]);
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Roughness", v), zero, zero, self.normal(fr, ni, "Normal", v), zero];
                self.closure(ClosureKind::Glossy { ms: n.enum_prop("distribution") == "MULTI_GGX" }, ins)
            }
            "ShaderNodeBsdfSheen" | "ShaderNodeBsdfVelvet" => {
                let r = if n.idname == "ShaderNodeBsdfVelvet" { "Sigma" } else { "Roughness" };
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, r, v), self.normal(fr, ni, "Normal", v)];
                self.closure(ClosureKind::Sheen, ins)
            }
            "ShaderNodeBsdfTranslucent" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.normal(fr, ni, "Normal", v)];
                self.closure(ClosureKind::Translucent, ins)
            }
            "ShaderNodeBsdfTransparent" => {
                let ins = vec![self.col(fr, ni, "Color", v)];
                self.closure(ClosureKind::Transparent, ins)
            }
            "ShaderNodeHoldout" => self.closure(ClosureKind::Holdout, Vec::new()),
            "ShaderNodeBsdfToon" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Size", v), self.f(fr, ni, "Smooth", v), self.normal(fr, ni, "Normal", v)];
                self.closure(ClosureKind::Toon { glossy: n.enum_prop("component") == "GLOSSY" }, ins)
            }
            "ShaderNodeSubsurfaceScattering" => {
                let ins = vec![
                    self.col(fr, ni, "Color", v),
                    self.f(fr, ni, "Scale", v),
                    self.vec(fr, ni, "Radius", v),
                    self.f(fr, ni, "IOR", v),
                    self.f(fr, ni, "Roughness", v),
                    self.f(fr, ni, "Anisotropy", v),
                    self.normal(fr, ni, "Normal", v),
                ];
                self.closure(ClosureKind::Subsurface, ins)
            }
            "ShaderNodeBsdfHair" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Offset", v), self.f(fr, ni, "RoughnessU", v), self.f(fr, ni, "RoughnessV", v), self.get_or(fr, ni, "Tangent", v, V, Implicit::Tangent)];
                self.closure(ClosureKind::Hair, ins)
            }
            "ShaderNodeBsdfHairPrincipled" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Roughness", v)];
                self.closure(ClosureKind::HairPrincipled, ins)
            }
            "ShaderNodeVolumePrincipled" => {
                let ins = vec![
                    self.col(fr, ni, "Color", v),
                    self.f(fr, ni, "Density", v),
                    self.f(fr, ni, "Anisotropy", v),
                    self.col(fr, ni, "Absorption Color", v),
                    self.f(fr, ni, "Emission Strength", v),
                    self.col(fr, ni, "Emission Color", v),
                    self.f(fr, ni, "Blackbody Intensity", v),
                    self.col(fr, ni, "Blackbody Tint", v),
                    self.f(fr, ni, "Temperature", v),
                ];
                self.closure(ClosureKind::VolumePrincipled, ins)
            }
            "ShaderNodeVolumeAbsorption" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Density", v)];
                self.closure(ClosureKind::VolumeAbsorption, ins)
            }
            "ShaderNodeVolumeScatter" => {
                let ins = vec![self.col(fr, ni, "Color", v), self.f(fr, ni, "Density", v), self.f(fr, ni, "Anisotropy", v)];
                self.closure(ClosureKind::VolumeScatter, ins)
            }
            "ShaderNodeMixShader" => {
                let fac = self.f(fr, ni, "Fac", v);
                let a = self.shader_id(fr, ni, "Shader", v);
                let b = self.shader_id(fr, ni, "Shader_001", v);
                NodeOuts::one(Src::Shader(Some(self.push_shader(ShaderOp::Mix { fac, a, b }))))
            }
            "ShaderNodeAddShader" => {
                let a = self.shader_id(fr, ni, "Shader", v);
                let b = self.shader_id(fr, ni, "Shader_001", v);
                NodeOuts::one(Src::Shader(Some(self.push_shader(ShaderOp::Add { a, b }))))
            }
            // ---- Inputs
            "ShaderNodeValue" => {
                let val = n.outputs.first().map_or_else(|| value_v4(&Value::Float(0.0), F), |s| value_v4(&s.value, F));
                NodeOuts::one(Src::Data(self.konst(val), F))
            }
            "ShaderNodeRGB" => {
                let val = n.outputs.first().map_or_else(|| value_v4(&Value::Color([0.5, 0.5, 0.5, 1.0]), C), |s| value_v4(&s.value, C));
                NodeOuts::one(Src::Data(self.konst(val), C))
            }
            "ShaderNodeFresnel" => {
                let ins = [self.f(fr, ni, "IOR", v), self.normal(fr, ni, "Normal", v)];
                self.emit_data(Op::Fresnel, &ins, &[F], v)
            }
            "ShaderNodeLayerWeight" => {
                let ins = [self.f(fr, ni, "Blend", v), self.normal(fr, ni, "Normal", v)];
                self.emit_data(Op::LayerWeight, &ins, &[F, F], v)
            }
            "ShaderNodeLightPath" => self.emit_data(Op::LightPath, &[], &[F; 14], v),
            "ShaderNodeNewGeometry" => self.emit_data(Op::Geometry, &[], &[V, V, V, V, V, V, F, F, F], v),
            "ShaderNodeTexCoord" => self.emit_data(Op::TexCoord { object: prop_id(n, "object") }, &[], &[V; 7], v),
            "ShaderNodeUVMap" => NodeOuts::one(Src::Data(self.implicit(Implicit::Uv, v), V)),
            "ShaderNodeObjectInfo" => self.emit_data(Op::ObjectInfo, &[], &[V, C, F, F, F, F], v),
            "ShaderNodeAttribute" => {
                let uv = match n.prop("attribute_name") {
                    Some(Prop::String(s)) => s.as_bytes().windows(2).any(|w| w.eq_ignore_ascii_case(b"uv")),
                    _ => false,
                };
                self.emit_data(Op::Attribute { uv }, &[], &[C, V, F, F], v)
            }
            "ShaderNodeTangent" => {
                let axis = if n.enum_prop("direction_type") == "UV_MAP" {
                    None
                } else {
                    Some(match n.enum_prop("axis") {
                        "X" => 0,
                        "Y" => 1,
                        _ => 2,
                    })
                };
                self.emit_data(Op::TangentNode { axis }, &[], &[V], v)
            }
            "ShaderNodeCameraData" => self.emit_data(Op::CameraData, &[], &[V, F, F], v),
            "ShaderNodeWireframe" => {
                let ins = [self.f(fr, ni, "Size", v)];
                self.emit_data(Op::Wireframe { pixel: n.bool_prop("use_pixel_size") }, &ins, &[F], v)
            }
            "ShaderNodeAmbientOcclusion" => {
                let ins = [self.col(fr, ni, "Color", v), self.f(fr, ni, "Distance", v), self.normal(fr, ni, "Normal", v)];
                self.emit_data(Op::Ao { samples: prop_i(n, "samples", 16).max(1) as u32, inside: n.bool_prop("inside") }, &ins, &[C, F], v)
            }
            "ShaderNodeBevel" => NodeOuts::one(Src::Data(self.normal(fr, ni, "Normal", v), V)),
            "ShaderNodeVertexColor" => self.emit_data(Op::VertexColor, &[], &[C, F], v),
            "ShaderNodeHairInfo" | "ShaderNodeParticleInfo" | "ShaderNodePointInfo" | "ShaderNodeVolumeInfo" | "ShaderNodeShaderToRGB" => {
                let z = self.konst([0.0; 4]);
                if n.outputs.len() <= 14 {
                    let mut a = [Src::None; 14];
                    for (i, s) in n.outputs.iter().enumerate() {
                        a[i] = Src::Data(z, kind_of(s.ty).unwrap_or(F));
                    }
                    NodeOuts::Inline(a, n.outputs.len() as u8)
                } else {
                    NodeOuts::Heap(n.outputs.iter().map(|s| Src::Data(z, kind_of(s.ty).unwrap_or(F))).collect())
                }
            }
            "ShaderNodeLightFalloff" => {
                let ins = [self.f(fr, ni, "Strength", v), self.f(fr, ni, "Smooth", v)];
                self.emit_data(Op::LightFalloff, &ins, &[F, F, F], v)
            }
            // ---- Textures
            "ShaderNodeTexImage" => {
                let ins = [self.texco(fr, ni, v, Implicit::Uv)];
                let projection = match n.enum_prop("projection") {
                    "BOX" => 1,
                    "SPHERE" => 2,
                    "TUBE" => 3,
                    _ => 0,
                };
                let op = Op::Image { image: prop_id(n, "image"), interp: vm::image_interp(n.enum_prop("interpolation")), ext: vm::image_ext(n.enum_prop("extension")), projection, blend: prop_f(n, "projection_blend", 0.0).clamp(0.0, 1.0) };
                self.emit_data(op, &ins, &[C, F], v)
            }
            "ShaderNodeTexEnvironment" => {
                let ins = [self.texco(fr, ni, v, Implicit::Generated)];
                let op = Op::Environment { image: prop_id(n, "image"), interp: vm::image_interp(n.enum_prop("interpolation")), mirror_ball: n.enum_prop("projection") == "MIRROR_BALL" };
                self.emit_data(op, &ins, &[C], v)
            }
            "ShaderNodeTexSky" => {
                let ins = [self.texco(fr, ni, v, Implicit::Generated)];
                let sky = match n.enum_prop("sky_type") {
                    "PREETHAM" | "HOSEK_WILKIE" => super::sky::Sky::Preetham(super::sky::Preetham::new(crate::math::Vec3::from_array(prop_v(n, "sun_direction", [0.0, 0.0, 1.0])), prop_f(n, "turbidity", 2.2))),
                    _ => super::sky::Sky::Nishita(Box::new(super::sky::Nishita::new(
                        prop_f(n, "sun_elevation", 0.2618),
                        prop_f(n, "sun_rotation", 0.0),
                        prop_f(n, "sun_size", 0.009_512),
                        prop_f(n, "sun_intensity", 1.0),
                        !matches!(n.prop("sun_disc"), Some(Prop::Bool(false))),
                        prop_f(n, "altitude", 0.0),
                        prop_f(n, "air_density", 1.0),
                        prop_f(n, "dust_density", 1.0),
                        prop_f(n, "ozone_density", 1.0),
                    ))),
                };
                self.emit_data(Op::Sky(Arc::new(sky)), &ins, &[C], v)
            }
            "ShaderNodeTexNoise" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.f(fr, ni, "W", v),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Detail", v),
                    self.f(fr, ni, "Roughness", v),
                    self.f(fr, ni, "Lacunarity", v),
                    self.f(fr, ni, "Offset", v),
                    self.f(fr, ni, "Gain", v),
                    self.f(fr, ni, "Distortion", v),
                ];
                let op = Op::Noise { dims: dims(n.enum_prop("noise_dimensions")), ty: NoiseType::from_name(n.enum_prop("noise_type")), normalize: !matches!(n.prop("normalize"), Some(Prop::Bool(false))) };
                self.emit_data(op, &ins, &[F, C], v)
            }
            "ShaderNodeTexMusgrave" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.f(fr, ni, "W", v),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Detail", v),
                    self.f(fr, ni, "Dimension", v),
                    self.f(fr, ni, "Lacunarity", v),
                    self.f(fr, ni, "Offset", v),
                    self.f(fr, ni, "Gain", v),
                ];
                let op = Op::Musgrave { dims: dims(n.enum_prop("musgrave_dimensions")), ty: NoiseType::from_name(n.enum_prop("musgrave_type")) };
                self.emit_data(op, &ins, &[F], v)
            }
            "ShaderNodeTexVoronoi" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.f(fr, ni, "W", v),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Detail", v),
                    self.f(fr, ni, "Roughness", v),
                    self.f(fr, ni, "Lacunarity", v),
                    self.f(fr, ni, "Smoothness", v),
                    self.f(fr, ni, "Exponent", v),
                    self.f(fr, ni, "Randomness", v),
                ];
                let feature = match n.enum_prop("feature") {
                    "F2" => VoronoiFeature::F2,
                    "SMOOTH_F1" => VoronoiFeature::SmoothF1,
                    "DISTANCE_TO_EDGE" => VoronoiFeature::DistanceToEdge,
                    "N_SPHERE_RADIUS" => VoronoiFeature::NSphereRadius,
                    _ => VoronoiFeature::F1,
                };
                let metric = match n.enum_prop("distance") {
                    "MANHATTAN" => VoronoiMetric::Manhattan,
                    "CHEBYCHEV" => VoronoiMetric::Chebychev,
                    "MINKOWSKI" => VoronoiMetric::Minkowski,
                    _ => VoronoiMetric::Euclidean,
                };
                let op = Op::Voronoi { dims: dims(n.enum_prop("voronoi_dimensions")), feature, metric, normalize: n.bool_prop("normalize") };
                self.emit_data(op, &ins, &[F, C, V, F, F], v)
            }
            "ShaderNodeTexWave" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Distortion", v),
                    self.f(fr, ni, "Detail", v),
                    self.f(fr, ni, "Detail Scale", v),
                    self.f(fr, ni, "Detail Roughness", v),
                    self.f(fr, ni, "Phase Offset", v),
                ];
                let rings = n.enum_prop("wave_type") == "RINGS";
                let direction = if rings {
                    match n.enum_prop("rings_direction") {
                        "Y" => 1,
                        "Z" => 2,
                        "SPHERICAL" => 3,
                        _ => 0,
                    }
                } else {
                    match n.enum_prop("bands_direction") {
                        "Y" => 1,
                        "Z" => 2,
                        "DIAGONAL" => 3,
                        _ => 0,
                    }
                };
                let profile = match n.enum_prop("wave_profile") {
                    "SAW" => 1,
                    "TRI" => 2,
                    _ => 0,
                };
                let op = Op::Wave { ty: if rings { WaveType::Rings } else { WaveType::Bands }, direction, profile };
                self.emit_data(op, &ins, &[C, F], v)
            }
            "ShaderNodeTexMagic" => {
                let ins = [self.texco(fr, ni, v, Implicit::Generated), self.f(fr, ni, "Scale", v), self.f(fr, ni, "Distortion", v)];
                self.emit_data(Op::Magic { depth: prop_i(n, "turbulence_depth", 2) }, &ins, &[C, F], v)
            }
            "ShaderNodeTexBrick" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.col(fr, ni, "Color1", v),
                    self.col(fr, ni, "Color2", v),
                    self.col(fr, ni, "Mortar", v),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Mortar Size", v),
                    self.f(fr, ni, "Mortar Smooth", v),
                    self.f(fr, ni, "Bias", v),
                    self.f(fr, ni, "Brick Width", v),
                    self.f(fr, ni, "Row Height", v),
                ];
                let op = Op::Brick { offset: prop_f(n, "offset", 0.5), offset_frequency: prop_i(n, "offset_frequency", 2), squash: prop_f(n, "squash", 1.0), squash_frequency: prop_i(n, "squash_frequency", 2) };
                self.emit_data(op, &ins, &[C, F], v)
            }
            "ShaderNodeTexChecker" => {
                let ins = [self.texco(fr, ni, v, Implicit::Generated), self.col(fr, ni, "Color1", v), self.col(fr, ni, "Color2", v), self.f(fr, ni, "Scale", v)];
                self.emit_data(Op::Checker, &ins, &[C, F], v)
            }
            "ShaderNodeTexGradient" => {
                let ty = match n.enum_prop("gradient_type") {
                    "QUADRATIC" => 1,
                    "EASING" => 2,
                    "DIAGONAL" => 3,
                    "SPHERICAL" => 4,
                    "QUADRATIC_SPHERE" => 5,
                    "RADIAL" => 6,
                    _ => 0,
                };
                let ins = [self.texco(fr, ni, v, Implicit::Generated)];
                self.emit_data(Op::Gradient(ty), &ins, &[C, F], v)
            }
            "ShaderNodeTexWhiteNoise" => {
                let ins = [self.texco(fr, ni, v, Implicit::Generated), self.f(fr, ni, "W", v)];
                self.emit_data(Op::WhiteNoise { dims: dims(n.enum_prop("noise_dimensions")) }, &ins, &[F, C], v)
            }
            "ShaderNodeTexGabor" => {
                let ins = [
                    self.texco(fr, ni, v, Implicit::Generated),
                    self.f(fr, ni, "Scale", v),
                    self.f(fr, ni, "Frequency", v),
                    self.f(fr, ni, "Anisotropy", v),
                    self.f(fr, ni, "Orientation 2D", v),
                    self.vec(fr, ni, "Orientation 3D", v),
                ];
                self.emit_data(Op::Gabor { three_d: n.enum_prop("gabor_type") == "3D" }, &ins, &[F, F, F], v)
            }
            "ShaderNodeTexIES" => {
                // No IES data: a uniform profile.
                NodeOuts::one(Src::Data(self.f(fr, ni, "Strength", v), F))
            }
            // ---- Color
            "ShaderNodeBrightContrast" => {
                let ins = [self.col(fr, ni, "Color", v), self.f(fr, ni, "Bright", v), self.f(fr, ni, "Contrast", v)];
                self.emit_data(Op::BrightContrast, &ins, &[C], v)
            }
            "ShaderNodeGamma" => {
                let ins = [self.col(fr, ni, "Color", v), self.f(fr, ni, "Gamma", v)];
                self.emit_data(Op::Gamma, &ins, &[C], v)
            }
            "ShaderNodeHueSaturation" => {
                let ins = [self.f(fr, ni, "Hue", v), self.f(fr, ni, "Saturation", v), self.f(fr, ni, "Value", v), self.f(fr, ni, "Fac", v), self.col(fr, ni, "Color", v)];
                self.emit_data(Op::HueSat, &ins, &[C], v)
            }
            "ShaderNodeInvert" => {
                let ins = [self.f(fr, ni, "Fac", v), self.col(fr, ni, "Color", v)];
                self.emit_data(Op::Invert, &ins, &[C], v)
            }
            "ShaderNodeMix" => {
                let data_type = n.enum_prop("data_type");
                let non_uniform = n.enum_prop("factor_mode") == "NON_UNIFORM";
                let clamp_fac = !matches!(n.prop("clamp_factor"), Some(Prop::Bool(false)));
                let z = self.konst([0.0; 4]);
                match data_type {
                    "FLOAT" => {
                        let ins = [self.f(fr, ni, "Factor_Float", v), self.f(fr, ni, "A_Float", v), self.f(fr, ni, "B_Float", v)];
                        let r = self.emit_one(Op::MixFloat { clamp: clamp_fac }, &ins, v);
                        NodeOuts::three(Src::Data(r, F), Src::Data(z, V), Src::Data(z, C))
                    }
                    "VECTOR" => {
                        let fac = if non_uniform { self.vec(fr, ni, "Factor_Vector", v) } else { self.f(fr, ni, "Factor_Float", v) };
                        let ins = [fac, self.vec(fr, ni, "A_Vector", v), self.vec(fr, ni, "B_Vector", v)];
                        let r = self.emit_one(Op::MixVec { clamp: clamp_fac, non_uniform }, &ins, v);
                        NodeOuts::three(Src::Data(z, F), Src::Data(r, V), Src::Data(z, C))
                    }
                    _ => {
                        let ins = [self.f(fr, ni, "Factor_Float", v), self.col(fr, ni, "A_Color", v), self.col(fr, ni, "B_Color", v)];
                        let op = Op::MixColor { blend: Blend::from_name(n.enum_prop("blend_type")), clamp_fac, clamp_result: n.bool_prop("clamp_result") };
                        let r = self.emit_one(op, &ins, v);
                        NodeOuts::three(Src::Data(z, F), Src::Data(z, V), Src::Data(r, C))
                    }
                }
            }
            "ShaderNodeMixRGB" => {
                let ins = [self.f(fr, ni, "Fac", v), self.col(fr, ni, "Color1", v), self.col(fr, ni, "Color2", v)];
                let op = Op::MixRgb { blend: Blend::from_name(n.enum_prop("blend_type")), use_alpha: n.bool_prop("use_alpha"), clamp: n.bool_prop("use_clamp") };
                self.emit_data(op, &ins, &[C], v)
            }
            "ShaderNodeRGBCurve" | "ShaderNodeVectorCurve" | "ShaderNodeFloatCurve" => {
                let cm = match n.prop("mapping") {
                    Some(Prop::Curve(c)) => Arc::new(c.clone()),
                    _ => return NodeOuts::none(n.outputs.len()),
                };
                match n.idname.as_str() {
                    "ShaderNodeRGBCurve" => {
                        let ins = [self.f(fr, ni, "Fac", v), self.col(fr, ni, "Color", v)];
                        self.emit_data(Op::RgbCurve(cm), &ins, &[C], v)
                    }
                    "ShaderNodeVectorCurve" => {
                        let ins = [self.f(fr, ni, "Fac", v), self.vec(fr, ni, "Vector", v)];
                        self.emit_data(Op::VecCurve(cm), &ins, &[V], v)
                    }
                    _ => {
                        let ins = [self.f(fr, ni, "Factor", v), self.f(fr, ni, "Value", v)];
                        self.emit_data(Op::FloatCurve(cm), &ins, &[F], v)
                    }
                }
            }
            // ---- Vector
            "ShaderNodeBump" => {
                let s = self.f(fr, ni, "Strength", v);
                let d = self.f(fr, ni, "Distance", v);
                let hc = self.f(fr, ni, "Height", v);
                let (vx, vy) = if v == 0 { (1, 2) } else { (v, v) };
                let hx = self.f(fr, ni, "Height", vx);
                let hy = self.f(fr, ni, "Height", vy);
                let nn = self.normal(fr, ni, "Normal", v);
                self.emit_data(Op::Bump { invert: n.bool_prop("invert") }, &[s, d, hc, hx, hy, nn], &[V], v)
            }
            "ShaderNodeDisplacement" => {
                let ins = [self.f(fr, ni, "Height", v), self.f(fr, ni, "Midlevel", v), self.f(fr, ni, "Scale", v), self.normal(fr, ni, "Normal", v)];
                self.emit_data(Op::Displacement { object_space: n.enum_prop("space") != "WORLD" }, &ins, &[V], v)
            }
            "ShaderNodeVectorDisplacement" => {
                let ins = [self.col(fr, ni, "Vector", v), self.f(fr, ni, "Midlevel", v), self.f(fr, ni, "Scale", v)];
                let space = match n.enum_prop("space") {
                    "OBJECT" => 1,
                    "WORLD" => 2,
                    _ => 0,
                };
                self.emit_data(Op::VecDisplacement { space }, &ins, &[V], v)
            }
            "ShaderNodeMapping" => {
                let ty = MappingType::from_name(n.enum_prop("vector_type"));
                let ins = [self.vec(fr, ni, "Vector", v), self.vec(fr, ni, "Location", v), self.vec(fr, ni, "Rotation", v), self.vec(fr, ni, "Scale", v)];
                self.emit_data(Op::Mapping(ty), &ins, &[V], v)
            }
            "ShaderNodeNormal" => {
                let dir = n.outputs.first().map_or_else(|| value_v4(&Value::Vector([0.0, 0.0, 1.0]), V), |s| value_v4(&s.value, V));
                let ins = [self.konst(dir), self.vec(fr, ni, "Normal", v)];
                self.emit_data(Op::NormalDot, &ins, &[V, F], v)
            }
            "ShaderNodeNormalMap" => {
                let space = match n.enum_prop("space") {
                    "OBJECT" => 1,
                    "WORLD" => 2,
                    "BLENDER_OBJECT" => 3,
                    "BLENDER_WORLD" => 4,
                    _ => 0,
                };
                let ins = [self.f(fr, ni, "Strength", v), self.col(fr, ni, "Color", v)];
                self.emit_data(Op::NormalMap { space }, &ins, &[V], v)
            }
            "ShaderNodeVectorRotate" => {
                let ty = match n.enum_prop("rotation_type") {
                    "X_AXIS" => 1,
                    "Y_AXIS" => 2,
                    "Z_AXIS" => 3,
                    "EULER_XYZ" => 4,
                    _ => 0,
                };
                let ins = [self.vec(fr, ni, "Vector", v), self.vec(fr, ni, "Center", v), self.vec(fr, ni, "Axis", v), self.f(fr, ni, "Angle", v), self.vec(fr, ni, "Rotation", v)];
                self.emit_data(Op::VecRotate { ty, invert: n.bool_prop("invert") }, &ins, &[V], v)
            }
            "ShaderNodeVectorTransform" => {
                let sp = |s: &str| match s {
                    "OBJECT" => 1,
                    "CAMERA" => 2,
                    _ => 0,
                };
                let ty = match n.enum_prop("vector_type") {
                    "POINT" => 0,
                    "NORMAL" => 2,
                    _ => 1,
                };
                let ins = [self.vec(fr, ni, "Vector", v)];
                self.emit_data(Op::VecTransform { ty, from: sp(n.enum_prop("convert_from")), to: sp(n.enum_prop("convert_to")) }, &ins, &[V], v)
            }
            // ---- Converter
            "ShaderNodeBlackbody" => {
                let ins = [self.f(fr, ni, "Temperature", v)];
                self.emit_data(Op::Blackbody, &ins, &[C], v)
            }
            "ShaderNodeWavelength" => {
                let ins = [self.f(fr, ni, "Wavelength", v)];
                self.emit_data(Op::Wavelength, &ins, &[C], v)
            }
            "ShaderNodeClamp" => {
                let ins = [self.f(fr, ni, "Value", v), self.f(fr, ni, "Min", v), self.f(fr, ni, "Max", v)];
                self.emit_data(Op::Clamp { range: n.enum_prop("clamp_type") == "RANGE" }, &ins, &[F], v)
            }
            "ShaderNodeValToRGB" => {
                let ramp = match n.prop("color_ramp") {
                    Some(Prop::Ramp(r)) => Arc::new(r.clone()),
                    _ => return NodeOuts::two(Src::None, Src::None),
                };
                let ins = [self.f(fr, ni, "Fac", v)];
                self.emit_data(Op::Ramp(ramp), &ins, &[C, F], v)
            }
            "ShaderNodeCombineColor" | "ShaderNodeCombineRGB" | "ShaderNodeCombineHSV" => {
                let (ids, mode) = match n.idname.as_str() {
                    "ShaderNodeCombineRGB" => (["R", "G", "B"], 0),
                    "ShaderNodeCombineHSV" => (["H", "S", "V"], 1),
                    _ => (
                        ["Red", "Green", "Blue"],
                        match n.enum_prop("mode") {
                            "HSV" => 1,
                            "HSL" => 2,
                            _ => 0,
                        },
                    ),
                };
                let ins = [self.f(fr, ni, ids[0], v), self.f(fr, ni, ids[1], v), self.f(fr, ni, ids[2], v)];
                self.emit_data(Op::CombineColor(mode), &ins, &[C], v)
            }
            "ShaderNodeSeparateColor" | "ShaderNodeSeparateRGB" | "ShaderNodeSeparateHSV" => {
                let (id, mode) = match n.idname.as_str() {
                    "ShaderNodeSeparateRGB" => ("Image", 0),
                    "ShaderNodeSeparateHSV" => ("Color", 1),
                    _ => (
                        "Color",
                        match n.enum_prop("mode") {
                            "HSV" => 1,
                            "HSL" => 2,
                            _ => 0,
                        },
                    ),
                };
                let ins = [self.col(fr, ni, id, v)];
                self.emit_data(Op::SeparateColor(mode), &ins, &[F, F, F], v)
            }
            "ShaderNodeCombineXYZ" => {
                let ins = [self.f(fr, ni, "X", v), self.f(fr, ni, "Y", v), self.f(fr, ni, "Z", v)];
                self.emit_data(Op::CombineXyz, &ins, &[V], v)
            }
            "ShaderNodeSeparateXYZ" => {
                let ins = [self.vec(fr, ni, "Vector", v)];
                self.emit_data(Op::SeparateXyz, &ins, &[F, F, F], v)
            }
            "ShaderNodeMapRange" => {
                let vector = n.enum_prop("data_type") == "FLOAT_VECTOR";
                let ins = if vector {
                    [
                        self.vec(fr, ni, "Vector", v),
                        self.vec(fr, ni, "From_Min_FLOAT3", v),
                        self.vec(fr, ni, "From_Max_FLOAT3", v),
                        self.vec(fr, ni, "To_Min_FLOAT3", v),
                        self.vec(fr, ni, "To_Max_FLOAT3", v),
                        self.vec(fr, ni, "Steps_FLOAT3", v),
                    ]
                } else {
                    [
                        self.f(fr, ni, "Value", v),
                        self.f(fr, ni, "From Min", v),
                        self.f(fr, ni, "From Max", v),
                        self.f(fr, ni, "To Min", v),
                        self.f(fr, ni, "To Max", v),
                        self.f(fr, ni, "Steps", v),
                    ]
                };
                let op = Op::MapRange { interp: MapInterp::from_name(n.enum_prop("interpolation_type")), clamp: !matches!(n.prop("clamp"), Some(Prop::Bool(false))), vector };
                self.emit_data(op, &ins, &[F, V], v)
            }
            "ShaderNodeMath" => {
                let op = MathOp::from_name(n.enum_prop("operation"));
                let ins = [self.f(fr, ni, "Value", v), self.f(fr, ni, "Value_001", v), self.f(fr, ni, "Value_002", v)];
                self.emit_data(Op::Math { op, clamp: n.bool_prop("use_clamp") }, &ins, &[F], v)
            }
            "ShaderNodeVectorMath" => {
                let op = VecOp::from_name(n.enum_prop("operation"));
                let ins = [self.vec(fr, ni, "Vector", v), self.vec(fr, ni, "Vector_001", v), self.vec(fr, ni, "Vector_002", v), self.f(fr, ni, "Scale", v)];
                self.emit_data(Op::VecMath(op), &ins, &[V, F], v)
            }
            "ShaderNodeRGBToBW" => {
                let ins = [self.col(fr, ni, "Color", v)];
                self.emit_data(Op::RgbToBw, &ins, &[F], v)
            }
            _ => NodeOuts::none(n.outputs.len()),
        }
    }
}

fn map_outputs_into(idname: &str, node_outputs: &[Socket], outs: &[Src], pool: &mut Vec<Src>) {
    pool.reserve(node_outputs.len());
    with_canon(idname, |canon| match canon {
        Some(c) => {
            // Fast path: socket identifiers already match canonical order.
            if c.output_ids.len() == node_outputs.len() && c.output_ids.iter().zip(node_outputs).all(|(cid, s)| cid == &s.identifier) {
                for i in 0..node_outputs.len() {
                    pool.push(outs.get(i).copied().unwrap_or(Src::None));
                }
            } else {
                for (i, s) in node_outputs.iter().enumerate() {
                    let k = c.output_ids.iter().position(|id| *id == s.identifier).unwrap_or(i);
                    pool.push(outs.get(k).copied().unwrap_or(Src::None));
                }
            }
        }
        None => {
            for i in 0..node_outputs.len() {
                pool.push(outs.get(i).copied().unwrap_or(Src::None));
            }
        }
    });
}

fn active_group_output(g: &NodeTree) -> Option<usize> {
    let mut first = None;
    for (i, n) in g.nodes.iter().enumerate() {
        if n.idname == "NodeGroupOutput" {
            if n.bool_prop("is_active_output") {
                return Some(i);
            }
            first.get_or_insert(i);
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use super::super::{Closures, Scratch};
    use super::*;
    use crate::math::Vec3;
    use crate::nodes::TreeKind;

    fn tree() -> (NodeTree, usize) {
        let mut t = NodeTree::new("T", TreeKind::Shader);
        let out = t.add("ShaderNodeOutputMaterial", [300.0, 0.0]).unwrap();
        (t, out)
    }

    fn eval(t: &NodeTree, groups: &[NodeTree], ctx: &mut ShadeCtx) -> (Program, Closures) {
        let p = compile_material(t, groups).expect("program");
        let c = p.eval_surface(ctx, &mut Scratch::default());
        (p, c)
    }

    #[test]
    fn constant_math_folds_away() {
        let (mut t, out) = tree();
        let e = t.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        let m = t.add("ShaderNodeMath", [-200.0, 0.0]).unwrap();
        t.nodes[m].set_prop("operation", Prop::Enum("MULTIPLY".into()));
        t.nodes[m].inputs[0].value = Value::Float(3.0);
        t.nodes[m].inputs[1].value = Value::Float(4.0);
        t.link(m, "Value", e, "Strength").unwrap();
        t.link(e, "Emission", out, "Surface").unwrap();
        let (p, c) = eval(&t, &[], &mut ShadeCtx::default());
        assert!(p.surf.is_empty(), "{:?}", p.surf);
        assert!(p.info.emission);
        assert!((c.emission.x - 12.0).abs() < 1e-5, "{:?}", c.emission);
        // Dead folded inputs (3.0 and 4.0) are compacted out of `init`.
        assert!(p.init.len() <= 2, "expected compacted init, got {}", p.init.len());
    }

    #[test]
    fn mix_shader_weights_and_muted_nodes() {
        let (mut t, out) = tree();
        let a = t.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        let b = t.add("ShaderNodeBsdfDiffuse", [0.0, 0.0]).unwrap();
        let m = t.add("ShaderNodeMixShader", [0.0, 0.0]).unwrap();
        t.nodes[m].inputs[0].value = Value::Float(0.25);
        t.link(a, "Emission", m, "Shader").unwrap();
        t.link(b, "BSDF", m, "Shader_001").unwrap();
        t.link(m, "Shader", out, "Surface").unwrap();
        let (_, c) = eval(&t, &[], &mut ShadeCtx::default());
        assert!((c.emission.x - 0.75).abs() < 1e-5);
        assert_eq!(c.lobes.len(), 1);
        assert!((c.lobes[0].weight.x - 0.25 * 0.8).abs() < 1e-5);
        // Muting the mix passes its first shader input through.
        t.nodes[m].mute = true;
        let (_, c) = eval(&t, &[], &mut ShadeCtx::default());
        assert!((c.emission.x - 1.0).abs() < 1e-5 && c.lobes.is_empty());
    }

    #[test]
    fn groups_are_inlined() {
        let mut g = NodeTree::new("G", TreeKind::Shader);
        g.inputs.push(crate::nodes::InterfaceSocket { name: "In".into(), ty: SocketType::Float, default: Value::Float(1.0), min: f32::MIN, max: f32::MAX });
        g.outputs.push(crate::nodes::InterfaceSocket { name: "Out".into(), ty: SocketType::Float, default: Value::Float(0.0), min: f32::MIN, max: f32::MAX });
        let gi = g.add("NodeGroupInput", [0.0, 0.0]).unwrap();
        let go = g.add("NodeGroupOutput", [0.0, 0.0]).unwrap();
        let (gi_n, go_n) = (g.nodes[gi].clone(), g.nodes[go].clone());
        let mut gi_n = gi_n;
        let mut go_n = go_n;
        crate::nodes::sync_group_sockets(&mut gi_n, &g);
        crate::nodes::sync_group_sockets(&mut go_n, &g);
        g.nodes[gi] = gi_n;
        g.nodes[go] = go_n;
        let m = g.add("ShaderNodeMath", [0.0, 0.0]).unwrap();
        g.nodes[m].set_prop("operation", Prop::Enum("ADD".into()));
        g.nodes[m].inputs[1].value = Value::Float(2.0);
        g.link_sockets(gi, 0, m, 0).unwrap();
        g.link_sockets(m, 0, go, 0).unwrap();

        let (mut t, out) = tree();
        let gn = t.add("ShaderNodeGroup", [0.0, 0.0]).unwrap();
        t.nodes[gn].set_prop("node_tree", Prop::Id(Some(0)));
        let mut node = t.nodes[gn].clone();
        crate::nodes::sync_group_sockets(&mut node, &g);
        t.nodes[gn] = node;
        t.nodes[gn].inputs[0].value = Value::Float(5.0);
        let e = t.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        t.link_sockets(gn, 0, e, 1).unwrap();
        t.link(e, "Emission", out, "Surface").unwrap();
        let (_, c) = eval(&t, &[g], &mut ShadeCtx::default());
        assert!((c.emission.x - 7.0).abs() < 1e-5, "{:?}", c.emission);
    }

    #[test]
    fn checker_reads_generated_coordinates() {
        let (mut t, out) = tree();
        let d = t.add("ShaderNodeBsdfDiffuse", [0.0, 0.0]).unwrap();
        let c = t.add("ShaderNodeTexChecker", [0.0, 0.0]).unwrap();
        t.nodes[c].set_input("Scale", Value::Float(2.0));
        t.link(c, "Color", d, "Color").unwrap();
        t.link(d, "BSDF", out, "Surface").unwrap();
        let mut ctx = ShadeCtx { p: Vec3::new(0.1, 0.1, 0.1), ..Default::default() };
        let (_, a) = eval(&t, &[], &mut ctx);
        let mut ctx = ShadeCtx { p: Vec3::new(0.6, 0.1, 0.1), ..Default::default() };
        let (_, b) = eval(&t, &[], &mut ctx);
        assert!((a.lobes[0].weight.x - b.lobes[0].weight.x).abs() > 0.3);
    }

    #[test]
    fn bump_tilts_the_normal() {
        let (mut t, out) = tree();
        let d = t.add("ShaderNodeBsdfDiffuse", [0.0, 0.0]).unwrap();
        let bump = t.add("ShaderNodeBump", [0.0, 0.0]).unwrap();
        let geo = t.add("ShaderNodeSeparateXYZ", [0.0, 0.0]).unwrap();
        let pos = t.add("ShaderNodeNewGeometry", [0.0, 0.0]).unwrap();
        t.link(pos, "Position", geo, "Vector").unwrap();
        t.link(geo, "X", bump, "Height").unwrap();
        t.link(bump, "Normal", d, "Normal").unwrap();
        t.link(d, "BSDF", out, "Surface").unwrap();
        let mut ctx = ShadeCtx { dpdx: Vec3::new(1e-3, 0.0, 0.0), dpdy: Vec3::new(0.0, 1e-3, 0.0), ..Default::default() };
        let (_, c) = eval(&t, &[], &mut ctx);
        let n = c.lobes[0].n;
        // Height rises along +X, so the normal leans to -X (45 degrees).
        assert!((n.x + core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3, "{n:?}");
    }

    #[test]
    fn reroute_and_muted_cycles_terminate_safely() {
        let (mut t, out) = tree();
        let e = t.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        let r1 = t.add("NodeReroute", [-100.0, 0.0]).unwrap();
        let r2 = t.add("NodeReroute", [-200.0, 0.0]).unwrap();
        // Force a reroute cycle bypassing NodeTree::link cycle check (like imported data).
        t.links.push(Link { from_node: r1, from_socket: 0, to_node: r2, to_socket: 0, muted: false });
        t.links.push(Link { from_node: r2, from_socket: 0, to_node: r1, to_socket: 0, muted: false });
        t.links.push(Link { from_node: r1, from_socket: 0, to_node: e, to_socket: 1, muted: false });
        t.link(e, "Emission", out, "Surface").unwrap();
        let (_, c) = eval(&t, &[], &mut ShadeCtx::default());
        assert_eq!(c.emission, Vec3::ZERO);

        // Muted node cycle.
        let (mut t2, out2) = tree();
        let e2 = t2.add("ShaderNodeEmission", [0.0, 0.0]).unwrap();
        let m1 = t2.add("ShaderNodeMath", [-100.0, 0.0]).unwrap();
        let m2 = t2.add("ShaderNodeMath", [-200.0, 0.0]).unwrap();
        t2.nodes[m1].mute = true;
        t2.nodes[m2].mute = true;
        t2.links.push(Link { from_node: m1, from_socket: 0, to_node: m2, to_socket: 0, muted: false });
        t2.links.push(Link { from_node: m2, from_socket: 0, to_node: m1, to_socket: 0, muted: false });
        t2.links.push(Link { from_node: m1, from_socket: 0, to_node: e2, to_socket: 1, muted: false });
        t2.link(e2, "Emission", out2, "Surface").unwrap();
        let (_, c2) = eval(&t2, &[], &mut ShadeCtx::default());
        // Muted cycle breaks cleanly and falls back to Math's unlinked default (0.5).
        assert!((c2.emission.x - 0.5).abs() < 1e-5, "{:?}", c2.emission);
    }

    #[test]
    fn cse_deduplicates_identical_pure_ops() {
        let (mut t, out) = tree();
        let pos = t.add("ShaderNodeNewGeometry", [-400.0, 0.0]).unwrap();
        let sep1 = t.add("ShaderNodeSeparateXYZ", [-300.0, 50.0]).unwrap();
        let sep2 = t.add("ShaderNodeSeparateXYZ", [-300.0, -50.0]).unwrap();
        let m1 = t.add("ShaderNodeMath", [-200.0, 50.0]).unwrap();
        let m2 = t.add("ShaderNodeMath", [-200.0, -50.0]).unwrap();
        let add = t.add("ShaderNodeMath", [-100.0, 0.0]).unwrap();
        let e = t.add("ShaderNodeEmission", [100.0, 0.0]).unwrap();
        for m in [m1, m2] {
            t.nodes[m].set_prop("operation", Prop::Enum("SINE".into()));
        }
        t.nodes[add].set_prop("operation", Prop::Enum("ADD".into()));
        t.link(pos, "Position", sep1, "Vector").unwrap();
        t.link(pos, "Position", sep2, "Vector").unwrap();
        t.link(sep1, "X", m1, "Value").unwrap();
        t.link(sep2, "X", m2, "Value").unwrap();
        t.link(m1, "Value", add, "Value").unwrap();
        t.link(m2, "Value", add, "Value_001").unwrap();
        t.link(add, "Value", e, "Strength").unwrap();
        t.link(e, "Emission", out, "Surface").unwrap();

        let mut ctx = ShadeCtx { p: Vec3::new(1.2, 0.3, -0.5), ..Default::default() };
        let (p, c) = eval(&t, &[], &mut ctx);
        // Geometry + 1 SeparateXYZ (CSE'd) + 1 Sine (CSE'd) + 1 Add = 4 instructions (instead of 6).
        assert_eq!(p.surf.len(), 4, "expected CSE to merge duplicate subgraphs: {:?}", p.surf);
        assert!((c.emission.x - 2.0 * 1.2f32.sin()).abs() < 1e-5, "{:?}", c.emission);
    }
}
