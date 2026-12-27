// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere (sm_86, GA10x) machine code: 128-bit instructions, scheduling control bits,
//! and nvdisasm-style text for the same instructions.
//!
//! Field positions follow the Volta-and-later layout as Mesa's NAK documents it (MIT),
//! cross-checked against CUDA-built kernels. Every instruction this module emits is
//! disassembled by NVIDIA's own `nvdisasm` in the CI oracle gate
//! (`scripts/satin_host_gate.sh`), so a wrong bit fails CI before it ever reaches a GPU.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

/// The zero register.
/// A predicate: P0..P6 and PT here, any number of virtual ones before allocation.
pub type Pred = u16;
pub const RZ: u8 = 255;
/// The always-true predicate.
pub const PT: Pred = 7;

/// Special registers read by S2R.
pub const SR_LANEID: u8 = 0x00;
pub const SR_TID_X: u8 = 0x21;
pub const SR_CTAID_X: u8 = 0x25;
pub const SR_CTAID_Y: u8 = 0x26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrcR<R> {
    Reg(R),
    Imm(u32),
    /// `c[idx][off]`, byte offset, 4-aligned.
    Cbuf { idx: u8, off: u16 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    /// Float only: ordered (neither is NaN), unordered, and the unordered forms (true
    /// when either is NaN).
    Num = 7,
    Nan = 8,
    Ltu = 9,
    Equ = 10,
    Leu = 11,
    Gtu = 12,
    Neu = 13,
    Geu = 14,
}

impl Cmp {
    fn name(self) -> &'static str {
        match self {
            Cmp::Lt => "LT",
            Cmp::Eq => "EQ",
            Cmp::Le => "LE",
            Cmp::Gt => "GT",
            Cmp::Ne => "NE",
            Cmp::Ge => "GE",
            Cmp::Num => "NUM",
            Cmp::Nan => "NAN",
            Cmp::Ltu => "LTU",
            Cmp::Equ => "EQU",
            Cmp::Leu => "LEU",
            Cmp::Gtu => "GTU",
            Cmp::Neu => "NEU",
            Cmp::Geu => "GEU",
        }
    }
}

/// MUFU functions. SIN and COS take their argument in revolutions (x / 2pi).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mufu {
    Cos = 0,
    Sin = 1,
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
    Sqrt = 8,
}

impl Mufu {
    fn name(self) -> &'static str {
        match self {
            Mufu::Cos => "COS",
            Mufu::Sin => "SIN",
            Mufu::Ex2 => "EX2",
            Mufu::Lg2 => "LG2",
            Mufu::Rcp => "RCP",
            Mufu::Rsq => "RSQ",
            Mufu::Sqrt => "SQRT",
        }
    }
}

/// Memory access width for LDG/STG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mem {
    /// 8 bits, zero- or sign-extended on load (`.U8`, `.S8`; ptxas 13.5 field values).
    U8 = 0,
    S8 = 1,
    /// 16 bits, zero-extended on load (`.U16`; half floats).
    U16 = 2,
    /// 16 bits, sign-extended on load.
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

impl Mem {
    pub fn words(self) -> u8 {
        match self {
            Mem::U8 | Mem::S8 | Mem::U16 | Mem::S16 | Mem::B32 => 1,
            Mem::B64 => 2,
            Mem::B128 => 4,
        }
    }
}

/// Atomic read-modify-write operations (ATOMG, ATOMS, RED), as ptxas 13.5 encodes them
/// at bits 87..90; `.S32` (bit 73) makes MIN and MAX signed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomOp {
    Add = 0,
    Min = 1,
    Max = 2,
    And = 5,
    Or = 6,
    Xor = 7,
    Exch = 8,
}

impl AtomOp {
    fn name(self) -> &'static str {
        match self {
            AtomOp::Add => "ADD",
            AtomOp::Min => "MIN",
            AtomOp::Max => "MAX",
            AtomOp::And => "AND",
            AtomOp::Or => "OR",
            AtomOp::Xor => "XOR",
            AtomOp::Exch => "EXCH",
        }
    }
}

/// FRND rounding modes (bits 78..79).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// To nearest, ties to even.
    Even = 0,
    Floor = 1,
    Ceil = 2,
    Trunc = 3,
}

/// What a texture or image instruction is told about the shape of its image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexDim {
    D1 = 0,
    D2 = 1,
    D3 = 2,
    Cube = 3,
    D1Array = 4,
    D2Array = 5,
    CubeArray = 7,
}

impl TexDim {
    pub fn arrayed(self) -> bool {
        matches!(self, TexDim::D1Array | TexDim::D2Array | TexDim::CubeArray)
    }
    pub fn cube(self) -> bool {
        matches!(self, TexDim::Cube | TexDim::CubeArray)
    }
    /// Coordinates without the layer.
    pub fn coords(self) -> u8 {
        match self {
            TexDim::D1 | TexDim::D1Array => 1,
            TexDim::D2 | TexDim::D2Array => 2,
            _ => 3,
        }
    }
    fn name(self) -> &'static str {
        match self {
            TexDim::D1 => "1D",
            TexDim::D2 => "2D",
            TexDim::D3 => "3D",
            TexDim::Cube => "CUBE",
            TexDim::D1Array => "ARRAY_1D",
            TexDim::D2Array => "ARRAY_2D",
            TexDim::CubeArray => "ARRAY_CUBE",
        }
    }
    /// SULD and SUST number the shapes differently, and see a cube as an array of its
    /// faces: (field value, name).
    fn surface(self) -> (u64, &'static str) {
        match self {
            TexDim::D1 => (0, "1D"),
            TexDim::D1Array => (2, "1D_ARRAY"),
            TexDim::D2 => (3, "2D"),
            TexDim::D3 => (5, "3D"),
            _ => (4, "2D_ARRAY"),
        }
    }
    /// Registers in a SULD or SUST address: the coordinates, then the layer. A quad has
    /// a spare fourth.
    pub fn address_words(self) -> u8 {
        match self {
            TexDim::D1 => 1,
            TexDim::D2 | TexDim::D1Array => 2,
            _ => 4,
        }
    }
}

/// What the texture unit does with a bound texture ([`OpR::Tex`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexOp {
    /// `TEX.SCR.LZ`: filtered sample at level 0, float coordinates.
    Sample,
    /// `TEX.SCR.LL`: filtered sample at the level in `b`.
    SampleLod,
    /// `TEX.SCR`: filtered sample at the level the neighbouring pixels' places ask for
    /// (fragment shaders).
    SampleAuto,
    /// `TEX.SCR.LB`: that level plus the one in `b`.
    SampleBias,
    /// `TLD.SCR.LZ`: one texel of level 0, integer coordinates.
    Fetch,
    /// `TLD.SCR.LL.CL`: one texel of the level in `b`.
    FetchLod,
    /// `TLD4.SCR.<R|G|B|A>`: one component of the four texels a linear filter would use.
    Gather(u8),
    /// `TXD`: filtered sample at the level the gradients in `b` ask for.
    Grad,
}

impl TexOp {
    /// `.CL`, which ptxas gives every fetch that has a level or a layer to clamp.
    fn clamps(self, dim: TexDim) -> bool {
        self == TexOp::FetchLod || (self == TexOp::Fetch && dim.arrayed())
    }
    fn has_level(self) -> bool {
        matches!(self, TexOp::SampleLod | TexOp::SampleBias | TexOp::FetchLod)
    }
    /// How many values the instruction takes: layer, coordinates, level, packed offsets.
    /// Up to four go in two scalar operands (`.SCR`), the first half in `a`; five do not
    /// fit, and `a` holds the layer and coordinates alone.
    pub fn scalar(self, dim: TexDim, offset: bool) -> bool {
        self != TexOp::Grad && dim.arrayed() as u8 + dim.coords() + self.has_level() as u8 + offset as u8 <= 4
    }
    /// Registers in operands `a` and `b` (0 = RZ). Three values take a quad.
    pub fn words(self, dim: TexDim, offset: bool) -> (u8, u8) {
        let quad = |n: u8| if n == 3 { 4 } else { n };
        let place = dim.arrayed() as u8 + dim.coords();
        if self == TexOp::Grad {
            return (quad(place), 2 * dim.coords());
        }
        let extra = self.has_level() as u8 + offset as u8;
        if !self.scalar(dim, offset) {
            return (quad(place), extra);
        }
        let n = place + extra;
        (n.div_ceil(2), n / 2)
    }
}

pub type Src = SrcR<u8>;

/// Packed half operation of [`OpR::Hop2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H2 {
    Add,
    Mul,
    Fma,
}

/// Half swizzles of [`OpR::Hop2`] sources (ptxas 13.5 field values).
pub const H1_H0: u8 = 0;
pub const H0_H0: u8 = 2;
pub const H1_H1: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpR<R> {
    Mov { d: R, s: SrcR<R> },
    S2r { d: R, sr: u8 },
    /// `d = a * b + c` (low 32 bits).
    Imad { d: R, a: R, b: SrcR<R>, c: R, signed: bool },
    /// `d:d+1 = a * b + c:c+1` (64-bit result).
    ImadWide { d: R, a: R, b: SrcR<R>, c: R, signed: bool },
    /// `d:d+1 = a * b + c[0x0][off]:off+4`: a buffer element's address straight from
    /// the root table, so no register pair holds the base.
    ImadWideCb { d: R, a: R, b: R, off: u16, signed: bool },
    /// `d = a + b + c`; `neg_b` subtracts b.
    Iadd3 { d: R, a: R, b: SrcR<R>, c: R, neg_b: bool },
    Lop3 { d: R, a: R, b: SrcR<R>, c: R, lut: u8 },
    /// Left: `d = a << s`. Right: `d = a >> s` (logical or arithmetic).
    Shf { d: R, a: R, s: SrcR<R>, right: bool, signed: bool },
    Fadd { d: R, a: R, b: SrcR<R>, neg_b: bool },
    Fmul { d: R, a: R, b: SrcR<R> },
    Ffma { d: R, a: R, b: SrcR<R>, c: R },
    /// `p = (a cmp b) && acc`.
    Isetp { p: Pred, a: R, b: SrcR<R>, cmp: Cmp, signed: bool, acc: Pred },
    Fsetp { p: Pred, a: R, b: SrcR<R>, cmp: Cmp },
    /// Multi-function unit: `d = f(s)`, about 22 bits of precision.
    Mufu { d: R, s: R, f: Mufu },
    /// `d = hi32(a * b + c:c+1)`, unsigned.
    ImadHi { d: R, a: R, b: SrcR<R>, c: R },
    /// `d = float(s)`, 32-bit integer to f32, round to nearest (fixed latency).
    I2fp { d: R, s: R, signed: bool },
    /// `d = f32(half)`: the low or high 16 bits of `s` as an IEEE half, exactly
    /// (`HADD2.F32 d, -RZ, s.H0_H0` / `.H1_H1`; fixed latency).
    Hadd2F32 { d: R, s: R, high: bool },
    /// Packed half math (`HADD2` / `HMUL2` / `HFMA2`, `add/mul/fma.rn.f16x2`):
    /// `d.lo/hi = op(a', b', c')` where each source is swizzled by `sw` (a, b, c):
    /// [`H1_H0`] keeps both halves, [`H0_H0`] / [`H1_H1`] broadcast one half (a scalar
    /// f16 is the low half, as ptxas keeps it). `c` is read by `Fma` only; for `Add`
    /// and `Mul` pass `c = a`.
    Hop2 { d: R, a: R, b: R, c: R, op: H2, sw: [u8; 3] },
    /// `d = pack_f16x2(f16(lo), f16(hi))`: packs two FP32 registers into one FP16x2
    /// register (`F2FP.F16.F32.PACK_AB d, hi, lo`; fixed latency), used to feed `HMMA`.
    F2fpF16 { d: R, lo: R, hi: R },
    /// Ampere tensor-core warp MMA (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`):
    /// `d:d+3 = a:a+3 * b:b+1 + c:c+3` (4-reg FP32 accum, 4-reg FP16x2 A, 2-reg FP16x2 B).
    Hmma16816 { d: R, a: R, b: R, c: R },
    /// Ampere int8 tensor-core warp MMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`):
    /// `d:d+3 = a:a+3 * b:b+1 + c:c+3` (4-reg s32 accum, 4 regs of 4 x s8 for A, 2 for B).
    Imma16832 { d: R, a: R, b: R, c: R },
    /// `d = c + dot(a as 4 x s8, b as 4 x s8)` (`dp4a.s32.s32`, `IDP.4A.S8.S8`).
    Idp4a { d: R, a: R, b: R, c: R },
    /// `d = float(s)` for an unsigned s, rounded up (the division's reciprocal seed).
    I2fRp { d: R, s: R },
    /// `d = u32(s)`, truncated toward zero, denormals flushed.
    F2iU32 { d: R, s: R },
    /// `d = max(a, b)` or `min`.
    Fmnmx { d: R, a: R, b: SrcR<R>, max: bool },
    /// Butterfly shuffle across the warp: `d = a` from lane `laneid ^ lane`.
    ShflBfly { d: R, a: R, lane: u8 },
    /// Shared memory, 32-bit, byte address `addr + off`.
    Lds { d: R, addr: R, off: i32 },
    Sts { addr: R, data: R, off: i32 },
    /// `barrier()`: every thread of the workgroup, barrier 0.
    BarSync,
    /// Convergence barrier: threads that split after it reconverge at `rel` (BSYNC).
    Bssy { b: u8, rel: i64 },
    Bsync { b: u8 },
    /// BREAK: these lanes leave barrier `b` without reaching its BSYNC.
    Break { b: u8 },
    Ldg { d: R, addr: R, off: i32, mem: Mem },
    Stg { addr: R, data: R, off: i32, mem: Mem },
    Exit,
    /// Branch, offset in bytes relative to the next instruction.
    Bra { rel: i64 },
    Nop,
    // Stage V4 (shader language coverage): selects, predicate logic, integer min/max,
    // signed conversions, rounding, atomics and local memory.
    /// `d = p ? a : b` (`p` negated when `not`).
    Sel { d: R, a: R, b: SrcR<R>, p: Pred, not: bool },
    /// `p = lut(a, b, c)` over three predicates, each possibly negated.
    Plop3 { p: Pred, a: (Pred, bool), b: (Pred, bool), c: (Pred, bool), lut: u8 },
    /// `d = max(a, b)` or `min`, signed or unsigned.
    Imnmx { d: R, a: R, b: SrcR<R>, signed: bool, max: bool },
    /// `d = i32(s)`, truncated toward zero (NaN 0, saturating).
    F2iS32 { d: R, s: R },
    /// `d = round(s)` to an integral float.
    Frnd { d: R, s: R, mode: Round },
    /// Global atomic: `d = *addr; *addr = op(*addr, data)` (64-bit address pair).
    Atomg { d: R, addr: R, off: i32, data: R, op: AtomOp, signed: bool },
    /// Global compare-and-swap: `d = *addr; if d == cmp { *addr = new }`.
    AtomgCas { d: R, addr: R, off: i32, cmp: R, new: R },
    /// Global reduction, no result.
    Red { addr: R, data: R, off: i32, op: AtomOp, signed: bool },
    /// Shared atomic at byte address `addr + off`.
    Atoms { d: R, addr: R, off: i32, data: R, op: AtomOp, signed: bool },
    /// Shared compare-and-swap.
    AtomsCas { d: R, addr: R, off: i32, cmp: R, new: R },
    /// Per-thread local memory, 32-bit, byte address `addr + off` (register spills).
    Ldl { d: R, addr: R, off: i32 },
    Stl { addr: R, data: R, off: i32 },
    /// `SHFL.<mode> PT, d, a, lane, clamp`: mode 0 IDX, 1 UP, 2 DOWN, 3 BFLY; a lane
    /// register or immediate, an immediate clamp (0x1f, or 0 for UP).
    Shfl { d: R, a: R, lane: SrcR<R>, mode: u8, clamp: u8 },
    /// `VOTE.<ALL|ANY> d, p, [!]src`: mode 0 ALL, 1 ANY. `d` gets the ballot (RZ for
    /// none), `p` the vote (PT for none).
    Vote { d: R, p: Pred, src: (Pred, bool), mode: u8 },
    Popc { d: R, s: R },
    Brev { d: R, s: R },
    /// `FLO.U32`: index of the highest set bit (0xffffffff for 0); `.SH`: 31 - that.
    Flo { d: R, s: R, sh: bool },
    /// 64-bit integer pieces, bits read off ptxas 13.5 (`add.s64`, `setp.lt.u64`,
    /// `shl.b64`...). IADD3 with a carry out: `d = a + b` (b negated), carry into `co`.
    Iadd3Co { d: R, co: Pred, a: R, b: SrcR<R>, neg_b: bool },
    /// IMAD.X: `d = a * b + c` (`~c` when `not_c`) plus the carry in `ci`.
    ImadX { d: R, a: R, b: SrcR<R>, c: R, not_c: bool, ci: Pred },
    /// The high word of a 64-bit compare, chained on the low word's unsigned result `ci`.
    IsetpEx { p: Pred, a: R, b: SrcR<R>, cmp: Cmp, signed: bool, ci: Pred },
    /// Funnel shifts of `{hi:lo}` by `s` (0..63): SHF.L.U64.HI (mode 0, the high word),
    /// SHF.R.U64 (1) and SHF.R.S64 (2) (the low word).
    Shf64 { d: R, lo: R, s: SrcR<R>, hi: R, mode: u8 },
    /// Texture access; bits read off ptxas 13.5 (`tex.2d`, `tex.level.3d`, `tld4.r.2d`,
    /// `tex.grad.a2d`...). `offset`: the last value is a packed texel offset. Red and green land in `d:d+1`, blue and alpha in `d2:d2+1`. The
    /// handle (texture header index | sampler index << 20) is read from `c[0x0][cb]`.
    Tex { d: R, d2: R, a: R, b: R, cb: u16, op: TexOp, dim: TexDim, offset: bool },
    /// `TXQ` of an image's size at level `lod`: width (`comp` 0), height (1), depth or
    /// layers (2; a cube's layers are its faces / 6), or the number of levels (3).
    Txq { d: R, lod: R, cb: u16, comp: u8 },
    /// Formatted load from a 2D storage image: `d:d+3 = image[addr, addr+1]`. ptxas has
    /// no such instruction; the bits are SUST.P's with NAK's opcode (MIT, `OpSuLd`).
    Suld { d: R, addr: R, cb: u16, dim: TexDim },
    /// Formatted store to a 2D storage image (`sust.p.2d.v4.b32`).
    Sust { addr: R, data: R, cb: u16, dim: TexDim },
    /// Atomic on a 32-bit texel of a storage image; `d` is the old value. `cas`: compare
    /// and swap, `data` the texel to expect and `data+1` the new one. NAK's `OpSuAtom`
    /// (MIT): the image's `handle` comes in a register. The RTX refuses the form that
    /// names it in a constant buffer (illegal instruction encoding, x17 v621), though
    /// nvdisasm prints it; ptxas only has the form without a result (`sured.b`).
    Suatom { d: R, addr: R, data: R, handle: R, dim: TexDim, op: AtomOp, signed: bool, cas: bool },
    /// `FSWZADD`: in lane k of a quad, a + b, a - b (1), b - a (2) or a (3), as the k-th pair
    /// of bits of `ops` from the top says.
    Fswzadd { d: R, a: R, b: R, ops: u8 },
    /// `ALD`: one word of a vertex shader's input. `AST`: 1 to 4 words of its output, from
    /// consecutive registers. `IPA`: one word of a fragment shader's input, spread over the
    /// triangle as the header says, or the provoking vertex's. As NAK encodes them (MIT).
    Ald { d: R, addr: u16 },
    Ast { data: R, addr: u16, words: u8 },
    Ipa { d: R, addr: u16, constant: bool },
    /// `discard`: the fragment ends here for good.
    Kil,
    /// A fragment's result: `MOV` into the register the 3D engine takes it from. Only
    /// allocation knows the other registers, so it writes `slot` behind their back, right
    /// before the end.
    MovOut { slot: u8, s: R },
    /// `EXIT` of a fragment shader whose results are R0 up to `results`.
    ExitWith { results: u8 },
    /// Memory fence (`fence.acq_rel.cta` / `.gpu`): `MEMBAR.ALL.CTA` or `.GPU`. ptxas
    /// follows the GPU-wide one with ERRBAR and CCTL.IVALL, which drops this SM's
    /// cached global memory so later loads see what other SMs wrote.
    Membar { scope: Fence },
    Errbar,
    CctlIvall,
    /// One question to the ray tracing cores (NVIDIA's TTU), from [`TRACE_IN`]'s slots to
    /// [`TRACE_OUT`]'s, four registers each and RZ for one left out. The slots that go on
    /// with a walk are for the lanes where `first` does not hold, the one that starts it
    /// for the others. [`crate::sched::open_traces`] turns it into the instructions below.
    Trace { s: [R; 8], d: [R; 6], first: (Pred, bool) },
    /// A session with the cores: open it (`dual`: slot 0x08 is used too), say how many
    /// instructions belong to it, store and load slots of 16 bytes as two register pairs,
    /// start. The last load closes it. As NAK encodes them (MIT).
    TtuOpen { dual: bool },
    TtuFuse { n: u8 },
    TtuSt { slot: u8, a: R, b: R },
    TtuGo,
    TtuLd { d: R, d2: R, slot: u8, close: bool },
}

/// The slots a trace stores: control, origin and least t, direction and greatest t, more
/// control, three to go on with, where to start.
pub const TRACE_IN: [u8; 8] = [0x00, 0x04, 0x05, 0x08, 0x10, 0x18, 0x19, 0x20];
/// The slots a trace loads: three to go on with, two about the hit, the hit.
pub const TRACE_OUT: [u8; 6] = [0x38, 0x3c, 0x3d, 0x32, 0x31, 0x30];

/// Who must see the memory written before a fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fence {
    Workgroup = 0,
    Gpu = 2,
    /// The CPU too, while the dispatch still runs.
    System = 3,
}

pub type Op = OpR<u8>;

impl<R: Copy> OpR<R> {
    /// Results arrive late (memory, special registers): a scoreboard covers them.
    pub fn variable_latency(&self) -> bool {
        matches!(
            self,
            OpR::S2r { .. }
                | OpR::Mufu { .. }
                | OpR::I2fRp { .. }
                | OpR::F2iU32 { .. }
                | OpR::ShflBfly { .. }
                | OpR::Lds { .. }
                | OpR::Sts { .. }
                | OpR::Ldg { .. }
                | OpR::Stg { .. }
                | OpR::F2iS32 { .. }
                | OpR::Frnd { .. }
                | OpR::Atomg { .. }
                | OpR::AtomgCas { .. }
                | OpR::Red { .. }
                | OpR::Atoms { .. }
                | OpR::AtomsCas { .. }
                | OpR::Ldl { .. }
                | OpR::Stl { .. }
                | OpR::Shfl { .. }
                | OpR::Popc { .. }
                | OpR::Brev { .. }
                | OpR::Flo { .. }
                | OpR::Tex { .. }
                | OpR::Txq { .. }
                | OpR::Suld { .. }
                | OpR::Sust { .. }
                | OpR::Suatom { .. }
                | OpR::Ald { .. }
                | OpR::Ast { .. }
                | OpR::Ipa { .. }
                | OpR::Trace { .. }
                | OpR::TtuSt { .. }
                | OpR::TtuLd { .. }
        )
    }
    /// Predicates the op reads or writes beyond its guard: `(pred, is_def)`. PT (7) and
    /// the compiler's fixed ones are reported too; callers skip what they do not track.
    pub fn preds(&self, f: &mut dyn FnMut(Pred, bool)) {
        match *self {
            OpR::Isetp { p, acc, .. } => {
                f(acc, false);
                f(p, true)
            }
            OpR::Fsetp { p, .. } => f(p, true),
            OpR::Sel { p, .. } => f(p, false),
            OpR::Iadd3Co { co, .. } => f(co, true),
            OpR::ImadX { ci, .. } => f(ci, false),
            OpR::IsetpEx { p, ci, .. } => {
                f(ci, false);
                f(p, true)
            }
            OpR::Vote { p, src, .. } => {
                f(src.0, false);
                f(p, true)
            }
            OpR::Plop3 { p, a, b, c, .. } => {
                f(a.0, false);
                f(b.0, false);
                f(c.0, false);
                f(p, true)
            }
            OpR::Trace { first, .. } => f(first.0, false),
            _ => {}
        }
    }
    /// The same op with every predicate (beyond the guard) renamed.
    pub fn map_preds(self, mut m: impl FnMut(Pred) -> Pred) -> OpR<R> {
        match self {
            OpR::Isetp { p, a, b, cmp, signed, acc } => OpR::Isetp { p: m(p), a, b, cmp, signed, acc: m(acc) },
            OpR::Fsetp { p, a, b, cmp } => OpR::Fsetp { p: m(p), a, b, cmp },
            OpR::Sel { d, a, b, p, not } => OpR::Sel { d, a, b, p: m(p), not },
            OpR::Iadd3Co { d, co, a, b, neg_b } => OpR::Iadd3Co { d, co: m(co), a, b, neg_b },
            OpR::ImadX { d, a, b, c, not_c, ci } => OpR::ImadX { d, a, b, c, not_c, ci: m(ci) },
            OpR::IsetpEx { p, a, b, cmp, signed, ci } => OpR::IsetpEx { p: m(p), a, b, cmp, signed, ci: m(ci) },
            OpR::Vote { d, p, src, mode } => OpR::Vote { d, p: m(p), src: (m(src.0), src.1), mode },
            OpR::Plop3 { p, a, b, c, lut } => OpR::Plop3 { p: m(p), a: (m(a.0), a.1), b: (m(b.0), b.1), c: (m(c.0), c.1), lut },
            OpR::Trace { s, d, first } => OpR::Trace { s, d, first: (m(first.0), first.1) },
            other => other,
        }
    }
    pub fn writes_reg(&self) -> bool {
        !matches!(
            self,
            OpR::Stg { .. }
                | OpR::Sts { .. }
                | OpR::BarSync
                | OpR::Bssy { .. }
                | OpR::Bsync { .. }
                | OpR::Break { .. }
                | OpR::Exit
                | OpR::ExitWith { .. }
                | OpR::Kil
                | OpR::MovOut { .. }
                | OpR::Ast { .. }
                | OpR::Bra { .. }
                | OpR::Nop
                | OpR::Isetp { .. }
                | OpR::IsetpEx { .. }
                | OpR::Fsetp { .. }
                | OpR::Plop3 { .. }
                | OpR::Red { .. }
                | OpR::Stl { .. }
                | OpR::Sust { .. }
                | OpR::Membar { .. }
                | OpR::Errbar
                | OpR::CctlIvall
                | OpR::TtuOpen { .. }
                | OpR::TtuFuse { .. }
                | OpR::TtuSt { .. }
                | OpR::TtuGo
        )
    }

    /// Every register the op names: `(reg, is_def, width_in_registers)`.
    pub fn regs(&self, f: &mut dyn FnMut(R, bool, u8)) {
        let b = |s: &SrcR<R>, f: &mut dyn FnMut(R, bool, u8)| {
            if let SrcR::Reg(r) = s {
                f(*r, false, 1)
            }
        };
        match self {
            OpR::Mov { d, s } => {
                b(s, f);
                f(*d, true, 1)
            }
            OpR::S2r { d, .. } => f(*d, true, 1),
            OpR::Imad { d, a, b: x, c, .. }
            | OpR::Iadd3 { d, a, b: x, c, .. }
            | OpR::Lop3 { d, a, b: x, c, .. }
            | OpR::Ffma { d, a, b: x, c }
            | OpR::ImadX { d, a, b: x, c, .. }
            | OpR::Shf64 { d, lo: a, s: x, hi: c, .. } => {
                f(*a, false, 1);
                b(x, f);
                f(*c, false, 1);
                f(*d, true, 1)
            }
            OpR::ImadWideCb { d, a, b, .. } => {
                f(*a, false, 1);
                f(*b, false, 1);
                f(*d, true, 2)
            }
            OpR::ImadWide { d, a, b: x, c, .. } => {
                f(*a, false, 1);
                b(x, f);
                f(*c, false, 2);
                f(*d, true, 2)
            }
            OpR::Shf { d, a, s, .. } => {
                f(*a, false, 1);
                b(s, f);
                f(*d, true, 1)
            }
            OpR::Fadd { d, a, b: x, .. } | OpR::Fmul { d, a, b: x } => {
                f(*a, false, 1);
                b(x, f);
                f(*d, true, 1)
            }
            OpR::Iadd3Co { d, a, b: x, .. } => {
                f(*a, false, 1);
                b(x, f);
                f(*d, true, 1)
            }
            OpR::Isetp { a, b: x, .. } | OpR::Fsetp { a, b: x, .. } | OpR::IsetpEx { a, b: x, .. } => {
                f(*a, false, 1);
                b(x, f)
            }
            OpR::ImadHi { d, a, b: x, c } => {
                f(*a, false, 1);
                b(x, f);
                f(*c, false, 2);
                f(*d, true, 1)
            }
            OpR::I2fp { d, s, .. } | OpR::I2fRp { d, s } | OpR::F2iU32 { d, s } | OpR::Hadd2F32 { d, s, .. } => {
                f(*s, false, 1);
                f(*d, true, 1)
            }
            OpR::F2fpF16 { d, lo, hi } => {
                f(*lo, false, 1);
                f(*hi, false, 1);
                f(*d, true, 1)
            }
            OpR::Hmma16816 { d, a, b, c } | OpR::Imma16832 { d, a, b, c } => {
                f(*a, false, 4);
                f(*b, false, 2);
                f(*c, false, 4);
                f(*d, true, 4)
            }
            OpR::Idp4a { d, a, b, c } => {
                f(*a, false, 1);
                f(*b, false, 1);
                f(*c, false, 1);
                f(*d, true, 1)
            }
            OpR::Hop2 { d, a, b, c, op, .. } => {
                f(*a, false, 1);
                f(*b, false, 1);
                if *op == H2::Fma {
                    f(*c, false, 1);
                }
                f(*d, true, 1)
            }
            OpR::Shfl { d, a, lane, .. } => {
                f(*a, false, 1);
                b(lane, f);
                f(*d, true, 1)
            }
            OpR::Vote { d, .. } => f(*d, true, 1),
            OpR::Popc { d, s } | OpR::Brev { d, s } | OpR::Flo { d, s, .. } => {
                f(*s, false, 1);
                f(*d, true, 1)
            }
            OpR::Mufu { d, s, .. } | OpR::ShflBfly { d, a: s, .. } | OpR::Lds { d, addr: s, .. } => {
                f(*s, false, 1);
                f(*d, true, 1)
            }
            OpR::Fmnmx { d, a, b: x, .. } => {
                f(*a, false, 1);
                b(x, f);
                f(*d, true, 1)
            }
            OpR::Sts { addr, data, .. } => {
                f(*addr, false, 1);
                f(*data, false, 1)
            }
            OpR::BarSync | OpR::Bssy { .. } | OpR::Bsync { .. } | OpR::Break { .. } | OpR::Membar { .. } | OpR::Errbar | OpR::CctlIvall => {}
            OpR::Ldg { d, addr, mem, .. } => {
                f(*addr, false, 2);
                f(*d, true, mem.words())
            }
            OpR::Stg { addr, data, mem, .. } => {
                f(*addr, false, 2);
                f(*data, false, mem.words())
            }
            OpR::Exit | OpR::ExitWith { .. } | OpR::Kil | OpR::Bra { .. } | OpR::Nop | OpR::Plop3 { .. } => {}
            OpR::Fswzadd { d, a, b, .. } => {
                f(*a, false, 1);
                f(*b, false, 1);
                f(*d, true, 1);
            }
            OpR::Ald { d, .. } | OpR::Ipa { d, .. } => f(*d, true, 1),
            OpR::Ast { data, words, .. } => f(*data, false, *words),
            OpR::MovOut { s, .. } => f(*s, false, 1),
            OpR::Sel { d, a, b: x, .. } | OpR::Imnmx { d, a, b: x, .. } => {
                f(*a, false, 1);
                b(x, f);
                f(*d, true, 1)
            }
            OpR::F2iS32 { d, s } | OpR::Frnd { d, s, .. } | OpR::Ldl { d, addr: s, .. } => {
                f(*s, false, 1);
                f(*d, true, 1)
            }
            OpR::Atomg { d, addr, data, .. } => {
                f(*addr, false, 2);
                f(*data, false, 1);
                f(*d, true, 1)
            }
            OpR::AtomgCas { d, addr, cmp, new, .. } => {
                f(*addr, false, 2);
                f(*cmp, false, 1);
                f(*new, false, 1);
                f(*d, true, 1)
            }
            OpR::Red { addr, data, .. } => {
                f(*addr, false, 2);
                f(*data, false, 1)
            }
            OpR::Atoms { d, addr, data, .. } => {
                f(*addr, false, 1);
                f(*data, false, 1);
                f(*d, true, 1)
            }
            OpR::AtomsCas { d, addr, cmp, new, .. } => {
                f(*addr, false, 1);
                f(*cmp, false, 1);
                f(*new, false, 1);
                f(*d, true, 1)
            }
            OpR::Stl { addr, data, .. } => {
                f(*addr, false, 1);
                f(*data, false, 1)
            }
            OpR::Tex { d, d2, a, b, op, dim, offset, .. } => {
                let (na, nb) = op.words(*dim, *offset);
                f(*a, false, na);
                if nb > 0 {
                    f(*b, false, nb);
                }
                f(*d, true, 2);
                f(*d2, true, 2)
            }
            OpR::Txq { d, lod, .. } => {
                f(*lod, false, 1);
                f(*d, true, 1)
            }
            OpR::Suld { d, addr, dim, .. } => {
                f(*addr, false, dim.address_words());
                f(*d, true, 4)
            }
            OpR::Sust { addr, data, dim, .. } => {
                f(*addr, false, dim.address_words());
                f(*data, false, 4)
            }
            OpR::Suatom { d, addr, data, handle, dim, cas, .. } => {
                f(*handle, false, 1);
                f(*addr, false, dim.address_words());
                f(*data, false, 1 + *cas as u8);
                f(*d, true, 1)
            }
            OpR::Trace { s, d, .. } => {
                s.iter().for_each(|r| f(*r, false, 4));
                d.iter().for_each(|r| f(*r, true, 4))
            }
            OpR::TtuOpen { .. } | OpR::TtuFuse { .. } | OpR::TtuGo => {}
            OpR::TtuSt { a, b, .. } => {
                f(*a, false, 2);
                f(*b, false, 2)
            }
            OpR::TtuLd { d, d2, .. } => {
                f(*d, true, 2);
                f(*d2, true, 2)
            }
        }
    }

    /// The same op with every register renamed.
    pub fn map<S: Copy>(self, mut f: impl FnMut(R) -> S) -> OpR<S> {
        let m = |s: SrcR<R>, f: &mut dyn FnMut(R) -> S| match s {
            SrcR::Reg(r) => SrcR::Reg(f(r)),
            SrcR::Imm(i) => SrcR::Imm(i),
            SrcR::Cbuf { idx, off } => SrcR::Cbuf { idx, off },
        };
        match self {
            OpR::Mov { d, s } => OpR::Mov { s: m(s, &mut f), d: f(d) },
            OpR::S2r { d, sr } => OpR::S2r { d: f(d), sr },
            OpR::Imad { d, a, b, c, signed } => OpR::Imad { a: f(a), b: m(b, &mut f), c: f(c), d: f(d), signed },
            OpR::ImadWide { d, a, b, c, signed } => OpR::ImadWide { a: f(a), b: m(b, &mut f), c: f(c), d: f(d), signed },
            OpR::ImadWideCb { d, a, b, off, signed } => OpR::ImadWideCb { a: f(a), b: f(b), d: f(d), off, signed },
            OpR::Iadd3 { d, a, b, c, neg_b } => OpR::Iadd3 { a: f(a), b: m(b, &mut f), c: f(c), d: f(d), neg_b },
            OpR::Lop3 { d, a, b, c, lut } => OpR::Lop3 { a: f(a), b: m(b, &mut f), c: f(c), d: f(d), lut },
            OpR::Shf { d, a, s, right, signed } => OpR::Shf { a: f(a), s: m(s, &mut f), d: f(d), right, signed },
            OpR::Fadd { d, a, b, neg_b } => OpR::Fadd { a: f(a), b: m(b, &mut f), d: f(d), neg_b },
            OpR::Fmul { d, a, b } => OpR::Fmul { a: f(a), b: m(b, &mut f), d: f(d) },
            OpR::Ffma { d, a, b, c } => OpR::Ffma { a: f(a), b: m(b, &mut f), c: f(c), d: f(d) },
            OpR::Isetp { p, a, b, cmp, signed, acc } => OpR::Isetp { p, a: f(a), b: m(b, &mut f), cmp, signed, acc },
            OpR::Mufu { d, s, f: func } => OpR::Mufu { s: f(s), d: f(d), f: func },
            OpR::ImadHi { d, a, b, c } => OpR::ImadHi { a: f(a), b: m(b, &mut f), c: f(c), d: f(d) },
            OpR::I2fp { d, s, signed } => OpR::I2fp { s: f(s), d: f(d), signed },
            OpR::Hadd2F32 { d, s, high } => OpR::Hadd2F32 { s: f(s), d: f(d), high },
            OpR::F2fpF16 { d, lo, hi } => OpR::F2fpF16 { lo: f(lo), hi: f(hi), d: f(d) },
            OpR::Hmma16816 { d, a, b, c } => OpR::Hmma16816 { a: f(a), b: f(b), c: f(c), d: f(d) },
            OpR::Imma16832 { d, a, b, c } => OpR::Imma16832 { a: f(a), b: f(b), c: f(c), d: f(d) },
            OpR::Idp4a { d, a, b, c } => OpR::Idp4a { a: f(a), b: f(b), c: f(c), d: f(d) },
            OpR::Hop2 { d, a, b, c, op, sw } => OpR::Hop2 { a: f(a), b: f(b), c: f(c), d: f(d), op, sw },
            OpR::I2fRp { d, s } => OpR::I2fRp { s: f(s), d: f(d) },
            OpR::F2iU32 { d, s } => OpR::F2iU32 { s: f(s), d: f(d) },
            OpR::Fmnmx { d, a, b, max } => OpR::Fmnmx { a: f(a), b: m(b, &mut f), d: f(d), max },
            OpR::ShflBfly { d, a, lane } => OpR::ShflBfly { a: f(a), d: f(d), lane },
            OpR::Shfl { d, a, lane, mode, clamp } => OpR::Shfl { a: f(a), lane: m(lane, &mut f), d: f(d), mode, clamp },
            OpR::Vote { d, p, src, mode } => OpR::Vote { d: f(d), p, src, mode },
            OpR::Popc { d, s } => OpR::Popc { s: f(s), d: f(d) },
            OpR::Brev { d, s } => OpR::Brev { s: f(s), d: f(d) },
            OpR::Flo { d, s, sh } => OpR::Flo { s: f(s), d: f(d), sh },
            OpR::Iadd3Co { d, co, a, b, neg_b } => OpR::Iadd3Co { a: f(a), b: m(b, &mut f), d: f(d), co, neg_b },
            OpR::ImadX { d, a, b, c, not_c, ci } => OpR::ImadX { a: f(a), b: m(b, &mut f), c: f(c), d: f(d), not_c, ci },
            OpR::IsetpEx { p, a, b, cmp, signed, ci } => OpR::IsetpEx { p, a: f(a), b: m(b, &mut f), cmp, signed, ci },
            OpR::Shf64 { d, lo, s, hi, mode } => OpR::Shf64 { lo: f(lo), s: m(s, &mut f), hi: f(hi), d: f(d), mode },
            OpR::Lds { d, addr, off } => OpR::Lds { addr: f(addr), d: f(d), off },
            OpR::Sts { addr, data, off } => OpR::Sts { addr: f(addr), data: f(data), off },
            OpR::BarSync => OpR::BarSync,
            OpR::Membar { scope } => OpR::Membar { scope },
            OpR::Errbar => OpR::Errbar,
            OpR::CctlIvall => OpR::CctlIvall,
            OpR::Bssy { b, rel } => OpR::Bssy { b, rel },
            OpR::Bsync { b } => OpR::Bsync { b },
            OpR::Break { b } => OpR::Break { b },
            OpR::Fsetp { p, a, b, cmp } => OpR::Fsetp { p, a: f(a), b: m(b, &mut f), cmp },
            OpR::Ldg { d, addr, off, mem } => OpR::Ldg { addr: f(addr), d: f(d), off, mem },
            OpR::Stg { addr, data, off, mem } => OpR::Stg { addr: f(addr), data: f(data), off, mem },
            OpR::Exit => OpR::Exit,
            OpR::ExitWith { results } => OpR::ExitWith { results },
            OpR::Kil => OpR::Kil,
            OpR::Fswzadd { d, a, b, ops } => OpR::Fswzadd { a: f(a), b: f(b), d: f(d), ops },
            OpR::Ald { d, addr } => OpR::Ald { d: f(d), addr },
            OpR::Ast { data, addr, words } => OpR::Ast { data: f(data), addr, words },
            OpR::Ipa { d, addr, constant } => OpR::Ipa { d: f(d), addr, constant },
            OpR::MovOut { slot, s } => OpR::MovOut { slot, s: f(s) },
            OpR::Bra { rel } => OpR::Bra { rel },
            OpR::Nop => OpR::Nop,
            OpR::Sel { d, a, b, p, not } => OpR::Sel { a: f(a), b: m(b, &mut f), d: f(d), p, not },
            OpR::Plop3 { p, a, b, c, lut } => OpR::Plop3 { p, a, b, c, lut },
            OpR::Imnmx { d, a, b, signed, max } => OpR::Imnmx { a: f(a), b: m(b, &mut f), d: f(d), signed, max },
            OpR::F2iS32 { d, s } => OpR::F2iS32 { s: f(s), d: f(d) },
            OpR::Frnd { d, s, mode } => OpR::Frnd { s: f(s), d: f(d), mode },
            OpR::Atomg { d, addr, off, data, op, signed } => OpR::Atomg { addr: f(addr), data: f(data), d: f(d), off, op, signed },
            OpR::AtomgCas { d, addr, off, cmp, new } => OpR::AtomgCas { addr: f(addr), cmp: f(cmp), new: f(new), d: f(d), off },
            OpR::Red { addr, data, off, op, signed } => OpR::Red { addr: f(addr), data: f(data), off, op, signed },
            OpR::Atoms { d, addr, off, data, op, signed } => OpR::Atoms { addr: f(addr), data: f(data), d: f(d), off, op, signed },
            OpR::AtomsCas { d, addr, off, cmp, new } => OpR::AtomsCas { addr: f(addr), cmp: f(cmp), new: f(new), d: f(d), off },
            OpR::Ldl { d, addr, off } => OpR::Ldl { addr: f(addr), d: f(d), off },
            OpR::Stl { addr, data, off } => OpR::Stl { addr: f(addr), data: f(data), off },
            OpR::Tex { d, d2, a, b, cb, op, dim, offset } => OpR::Tex { a: f(a), b: f(b), d: f(d), d2: f(d2), cb, op, dim, offset },
            OpR::Txq { d, lod, cb, comp } => OpR::Txq { lod: f(lod), d: f(d), cb, comp },
            OpR::Suld { d, addr, cb, dim } => OpR::Suld { addr: f(addr), d: f(d), cb, dim },
            OpR::Sust { addr, data, cb, dim } => OpR::Sust { addr: f(addr), data: f(data), cb, dim },
            OpR::Suatom { d, addr, data, handle, dim, op, signed, cas } => OpR::Suatom { addr: f(addr), data: f(data), handle: f(handle), d: f(d), dim, op, signed, cas },
            OpR::Trace { s, d, first } => OpR::Trace { s: s.map(&mut f), d: d.map(&mut f), first },
            OpR::TtuOpen { dual } => OpR::TtuOpen { dual },
            OpR::TtuFuse { n } => OpR::TtuFuse { n },
            OpR::TtuSt { slot, a, b } => OpR::TtuSt { a: f(a), b: f(b), slot },
            OpR::TtuGo => OpR::TtuGo,
            OpR::TtuLd { d, d2, slot, close } => OpR::TtuLd { d: f(d), d2: f(d2), slot, close },
        }
    }
}

/// Scheduling control (bits 105..126 of every instruction).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ctl {
    pub stall: u8,
    pub yield_: bool,
    /// Scoreboard set when the result is written (7 = none).
    pub wr: u8,
    /// Scoreboard set when the sources have been read (7 = none).
    pub rd: u8,
    /// Scoreboards to wait on before issuing.
    pub wait: u8,
    pub reuse: u8,
}

impl Ctl {
    pub const fn fixed(stall: u8) -> Ctl {
        Ctl { stall, yield_: true, wr: 7, rd: 7, wait: 0, reuse: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instr {
    /// Guard predicate and whether it is negated (`@!P0`).
    pub pred: Pred,
    pub pred_not: bool,
    pub op: Op,
    pub ctl: Ctl,
}

impl Instr {
    pub fn new(op: Op) -> Instr {
        Instr { pred: PT, pred_not: false, op, ctl: Ctl::fixed(15) }
    }
}

struct W(u128);

impl W {
    fn set(&mut self, lo: u32, bits: u32, v: u64) {
        let mask: u128 = (1u128 << bits) - 1;
        debug_assert!((v as u128) <= mask, "field {lo}+{bits} overflow {v:#x}");
        self.0 &= !(mask << lo);
        self.0 |= ((v as u128) & mask) << lo;
    }
    fn bit(&mut self, b: u32, on: bool) {
        self.set(b, 1, on as u64)
    }
}

/// Puts operand B (bits 32..63) and returns the opcode form (reg 1, imm 4, cbuf 5).
fn src_b(w: &mut W, s: Src) -> u64 {
    match s {
        Src::Reg(r) => {
            w.set(32, 8, r as u64);
            1
        }
        Src::Imm(i) => {
            w.set(32, 32, i as u64);
            4
        }
        Src::Cbuf { idx, off } => {
            debug_assert!(off % 4 == 0);
            w.set(38, 16, off as u64);
            w.set(54, 5, idx as u64);
            5
        }
    }
}

/// Predicate output fields that must read PT when unused, and the `!PT` carry input.
fn pt_dst(w: &mut W) {
    w.set(81, 3, PT as u64);
}
fn not_pt_src(w: &mut W, at: u32) {
    w.set(at, 3, PT as u64);
    w.bit(at + 3, true);
}

/// A texture or image handle in constant buffer 0: its word index.
fn tex_handle(w: &mut W, cb: u16) {
    debug_assert!(cb % 4 == 0);
    w.set(40, 14, cb as u64 / 4);
}
/// SULD.P and SUST.P: all four components, `.STRONG.SM.IGN`.
fn surface(w: &mut W, cb: u16, dim: TexDim) {
    tex_handle(w, cb);
    w.set(61, 3, dim.surface().0);
    w.set(72, 4, 0xf);
    w.bit(77, true);
    w.bit(79, true);
    w.bit(84, true);
}

pub fn encode(i: &Instr) -> u128 {
    let mut w = W(0);
    w.set(12, 3, i.pred as u64);
    w.bit(15, i.pred_not);
    let base: u64;
    let form: u64;
    match i.op {
        Op::Mov { d, s } => {
            base = 0x002;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, s);
            w.set(72, 4, 0xf);
        }
        Op::S2r { d, sr } => {
            base = 0x119;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(72, 8, sr as u64);
        }
        // The c-slot constant form (3), as ptxas emits `IMAD.WIDE.U32 R2, R3, R34,
        // c[0x0][0x160]`: the constant in b's field, register b in c's.
        Op::ImadWideCb { d, a, b, off, signed } => {
            base = 0x025;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            src_b(&mut w, Src::Cbuf { idx: 0, off });
            form = 3;
            w.set(64, 8, b as u64);
            w.bit(73, signed);
            pt_dst(&mut w);
            not_pt_src(&mut w, 87);
        }
        Op::Imad { d, a, b, c, signed } | Op::ImadWide { d, a, b, c, signed } => {
            base = if matches!(i.op, Op::Imad { .. }) { 0x024 } else { 0x025 };
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(64, 8, c as u64);
            w.bit(73, signed);
            pt_dst(&mut w);
            not_pt_src(&mut w, 87);
        }
        Op::Iadd3 { d, a, b, c, neg_b } => {
            base = 0x010;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            if !matches!(b, SrcR::Imm(_)) {
                // Bit 63 is the immediate's sign bit in the immediate form: negate the value instead.
                w.bit(63, neg_b);
            } else {
                debug_assert!(!neg_b, "negate immediates before encoding");
            }
            w.set(64, 8, c as u64);
            not_pt_src(&mut w, 77);
            pt_dst(&mut w);
            w.set(84, 3, PT as u64);
            not_pt_src(&mut w, 87);
        }
        Op::Iadd3Co { d, co, a, b, neg_b } => {
            base = 0x010;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            if !matches!(b, SrcR::Imm(_)) {
                w.bit(63, neg_b);
            } else {
                debug_assert!(!neg_b, "negate immediates before encoding");
            }
            w.set(64, 8, RZ as u64);
            not_pt_src(&mut w, 77);
            w.set(81, 3, co as u64);
            w.set(84, 3, PT as u64);
            not_pt_src(&mut w, 87);
        }
        Op::ImadX { d, a, b, c, not_c, ci } => {
            base = 0x024;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(64, 8, c as u64);
            w.bit(73, true);
            w.bit(74, true);
            w.bit(75, not_c);
            pt_dst(&mut w);
            w.set(87, 3, ci as u64);
        }
        Op::IsetpEx { p, a, b, cmp, signed, ci } => {
            base = 0x00c;
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(68, 3, ci as u64);
            w.bit(72, true);
            w.bit(73, signed);
            w.set(76, 3, cmp as u64);
            w.set(81, 3, p as u64);
            w.set(84, 3, PT as u64);
            w.set(87, 3, PT as u64);
        }
        Op::Shf64 { d, lo, s, hi, mode } => {
            base = 0x019;
            w.set(16, 8, d as u64);
            w.set(24, 8, lo as u64);
            form = src_b(&mut w, s);
            w.set(64, 8, hi as u64);
            // Type at 73..75: S64 0, U64 1; right at 76; the high word (.HI) at 80.
            w.set(73, 3, if mode == 2 { 0 } else { 1 });
            w.bit(76, mode != 0);
            w.bit(80, mode == 0);
        }
        Op::Lop3 { d, a, b, c, lut } => {
            base = 0x012;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(64, 8, c as u64);
            w.set(72, 8, lut as u64);
            pt_dst(&mut w);
            not_pt_src(&mut w, 87);
        }
        Op::Shf { d, a, s, right, signed } => {
            base = 0x019;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, s);
            // Funnel shift of {hi:lo}. Left takes lo = a, hi = RZ (low word);
            // right takes lo = RZ, hi = a and keeps the high word.
            if right {
                w.set(24, 8, RZ as u64);
                w.set(64, 8, a as u64);
                w.bit(80, true);
            } else {
                w.set(24, 8, a as u64);
                w.set(64, 8, RZ as u64);
            }
            w.set(73, 3, if signed { 2 } else { 3 });
            w.bit(76, right);
        }
        Op::Fadd { d, a, b, neg_b } => {
            base = 0x021;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            // FADD takes its second operand in FFMA's `c` slot, so its forms are the c-slot
            // ones: immediate 0x421 (form 2) and constant 0x621 (form 3), not the 0x8xx/0xaxx
            // the other ALU ops use; nvdisasm rejects 0x821 and 0xa21.
            form = match src_b(&mut w, b) {
                4 => 2,
                5 => 3,
                f => f,
            };
            if !matches!(b, SrcR::Imm(_)) {
                // Bit 63 is the immediate's sign bit in the immediate form: negate the value instead.
                w.bit(63, neg_b);
            } else {
                debug_assert!(!neg_b, "negate immediates before encoding");
            }
        }
        Op::Fmul { d, a, b } => {
            base = 0x020;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            // Multiply scale (.D2/.M2/...): 4 = none. Zero is not a valid scale.
            w.set(84, 3, 4);
        }
        Op::Ffma { d, a, b, c } => {
            base = 0x023;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(64, 8, c as u64);
        }
        Op::Isetp { p, a, b, cmp, signed, acc } => {
            base = 0x00c;
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(68, 3, PT as u64);
            w.bit(73, signed);
            w.set(76, 3, cmp as u64);
            w.set(81, 3, p as u64);
            w.set(84, 3, PT as u64);
            w.set(87, 3, acc as u64);
        }
        Op::ImadHi { d, a, b, c } => {
            base = 0x027;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(64, 8, c as u64);
            pt_dst(&mut w);
            not_pt_src(&mut w, 87);
        }
        // Conversions, field values read off ptxas 13.5 output: source and destination
        // sizes 32-bit (bits 75..76, 84..85), rounding at 78..79, FTZ 80, signed 74.
        Op::I2fp { d, s, signed } => {
            base = 0x045;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.bit(74, signed);
            w.bit(76, true);
            w.bit(85, true);
        }
        // HADD2.F32 d, -RZ, s.Hx_Hx, as ptxas 13.5 emits it for `cvt.f32.f16`: the
        // b swizzle at 60..61 (2 = H0_H0, 3 = H1_H1); bits 72 and 78 as ptxas sets them.
        Op::Hadd2F32 { d, s, high } => {
            base = 0x030;
            w.set(16, 8, d as u64);
            w.set(24, 8, RZ as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.set(60, 2, if high { 3 } else { 2 });
            w.bit(72, true);
            w.bit(78, true);
        }
        // F2FP.F16.F32.PACK_AB d, hi, lo: packs two f32 regs into one f16x2 reg.
        Op::F2fpF16 { d, lo, hi } => {
            base = 0x03e;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, hi as u64);
            w.set(32, 8, lo as u64);
            w.bit(72, true);
        }
        // Ampere SM86 tensor-core HMMA.16816.F32 d, a, b, c (row.col, f32 accum, f16 inputs).
        Op::Hmma16816 { d, a, b, c } => {
            base = 0x03c;
            form = 1;
            debug_assert!(d == RZ || d % 4 == 0, "HMMA dst must be 4-aligned");
            debug_assert!(a == RZ || a % 4 == 0, "HMMA src A must be 4-aligned");
            debug_assert!(b == RZ || b % 2 == 0, "HMMA src B must be 2-aligned");
            debug_assert!(c == RZ || c % 4 == 0, "HMMA src C must be 4-aligned");
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, b as u64);
            w.set(64, 8, c as u64);
            // Modifier byte as ptxas 13.5 emits it for m16n8k16.row.col.f32.f16.f16.f32
            // (nvdisasm: 0x000000141010723c 0x004fe20000001818 for R16, R16, R20, R24).
            w.set(72, 8, 0x18);
        }
        // IMMA.16832.S8.S8 d, a.ROW, b.COL, c (ptxas 13.5, m16n8k32.row.col.s32.s8.s8.s32:
        // 0x0000001604047237 0x008fe20000405c08 for R4, R4, R22, R8).
        Op::Imma16832 { d, a, b, c } => {
            base = 0x037;
            form = 1;
            debug_assert!(d % 4 == 0 && a % 4 == 0 && b % 2 == 0 && c % 4 == 0, "IMMA register alignment");
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, b as u64);
            w.set(64, 8, c as u64);
            w.set(72, 8, 0x5c);
            w.set(80, 8, 0x40);
        }
        // IDP.4A.S8.S8 d, a, b, c (ptxas 13.5, dp4a.s32.s32:
        // 0x0000000d0c0d7226 0x010fca000000060e for R13, R12, R13, R14).
        Op::Idp4a { d, a, b, c } => {
            base = 0x026;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, b as u64);
            w.set(64, 8, c as u64);
            w.set(72, 8, 0x06);
        }
        // HADD2 / HMUL2 / HFMA2 d, a, b(, c), ptxas 13.5 (`add/mul/fma.rn.f16x2`):
        // 0x0000000500067230 0x004fc80000000000 for HADD2 R6, R0, R5; swizzles a at
        // 74..75, b at 60..61, c at 81..82 (0x3000000606007230 0x000fc80000000800 for
        // HADD2 R0, R6.H0_H0, R6.H1_H1).
        Op::Hop2 { d, a, b, c, op, sw } => {
            base = match op {
                H2::Add => 0x030,
                H2::Fma => 0x031,
                H2::Mul => 0x032,
            };
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, b as u64);
            w.set(74, 2, sw[0] as u64);
            w.set(60, 2, sw[1] as u64);
            if op == H2::Fma {
                w.set(64, 8, c as u64);
                w.set(81, 2, sw[2] as u64);
            }
        }
        Op::I2fRp { d, s } => {
            base = 0x106;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.bit(76, true);
            w.set(78, 2, 2);
            w.bit(85, true);
        }
        Op::F2iU32 { d, s } => {
            base = 0x105;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.set(76, 2, 3);
            w.set(78, 2, 3);
            w.bit(80, true);
            w.bit(85, true);
        }
        Op::Mufu { d, s, f } => {
            base = 0x108;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.set(74, 4, f as u64);
        }
        Op::Fsetp { p, a, b, cmp } => {
            base = 0x00b;
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(76, 4, cmp as u64);
            w.set(81, 3, p as u64);
            w.set(84, 3, PT as u64);
            w.set(87, 3, PT as u64);
        }
        Op::Fmnmx { d, a, b, max } => {
            base = 0x009;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            // The select predicate: !PT picks the larger value.
            w.set(87, 3, PT as u64);
            w.bit(90, max);
        }
        Op::Shfl { d, a, lane, mode, clamp } => {
            base = 0x189;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(40, 13, clamp as u64);
            w.set(58, 2, mode as u64);
            w.set(81, 3, PT as u64);
            form = match lane {
                Src::Reg(r) => {
                    w.set(32, 8, r as u64);
                    2
                }
                Src::Imm(i) => {
                    w.set(53, 5, (i & 31) as u64);
                    7
                }
                Src::Cbuf { .. } => unreachable!("SHFL lane from the constant bank"),
            };
        }
        Op::Vote { d, p, src, mode } => {
            base = 0x006;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(72, 2, mode as u64);
            w.set(81, 3, p as u64);
            w.set(87, 3, src.0 as u64);
            w.bit(90, src.1);
        }
        Op::Popc { d, s } => {
            base = 0x109;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(32, 8, s as u64);
        }
        Op::Brev { d, s } => {
            base = 0x101;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(32, 8, s as u64);
        }
        Op::Flo { d, s, sh } => {
            base = 0x100;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(32, 8, s as u64);
            w.bit(74, sh);
            w.set(81, 3, PT as u64);
        }
        Op::ShflBfly { d, a, lane } => {
            // Immediate lane and immediate clamp (0x1f: the whole warp).
            base = 0x189;
            form = 7;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(40, 13, 0x1f);
            w.set(53, 5, lane as u64);
            w.set(58, 2, 3);
            w.set(81, 3, PT as u64);
        }
        Op::Lds { d, addr, off } => {
            base = 0x184;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(73, 3, Mem::B32 as u64);
        }
        Op::Sts { addr, data, off } => {
            base = 0x188;
            form = 1;
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(73, 3, Mem::B32 as u64);
        }
        Op::BarSync => {
            base = 0x11d;
            form = 5;
            w.bit(80, true);
        }
        Op::Membar { scope } => {
            base = 0x192;
            form = 4;
            w.set(76, 3, scope as u64);
            w.bit(79, true); // .ALL
        }
        Op::Errbar => {
            base = 0x1ab;
            form = 4;
        }
        Op::CctlIvall => {
            base = 0x18f;
            form = 4;
            w.set(24, 8, RZ as u64);
            w.set(87, 4, 4);
        }
        Op::Bssy { b, rel } => {
            base = 0x145;
            form = 4;
            debug_assert!(rel % 4 == 0);
            w.set(16, 4, b as u64);
            w.set(34, 30, ((rel >> 2) as u64) & ((1u64 << 30) - 1));
            w.set(87, 3, PT as u64);
        }
        Op::Break { b } => {
            base = 0x142;
            form = 4;
            w.set(16, 4, b as u64);
            w.set(87, 3, PT as u64);
        }
        Op::Bsync { b } => {
            base = 0x141;
            form = 4;
            w.set(16, 4, b as u64);
            w.set(87, 3, PT as u64);
        }
        Op::Ldg { d, addr, off, mem } => {
            base = 0x181;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.bit(72, true);
            w.set(73, 3, mem as u64);
            w.bit(76, true);
            w.set(81, 3, PT as u64);
            w.bit(84, true);
        }
        Op::Stg { addr, data, off, mem } => {
            base = 0x186;
            form = 1;
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.bit(72, true);
            w.set(73, 3, mem as u64);
            w.bit(76, true);
            w.bit(84, true);
        }
        Op::Fswzadd { d, a, b, ops } => {
            base = 0x022;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, ops as u64);
            w.set(64, 8, b as u64);
        }
        Op::Ald { d, addr } => {
            base = 0x121;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, RZ as u64); // no offset
            w.set(32, 8, RZ as u64); // this vertex
            w.set(40, 10, addr as u64);
        }
        Op::Ast { data, addr, words } => {
            base = 0x122;
            form = 1;
            w.set(24, 8, RZ as u64);
            w.set(32, 8, data as u64);
            w.set(40, 10, addr as u64);
            w.set(64, 8, RZ as u64);
            w.set(74, 2, words as u64 - 1);
        }
        Op::Ipa { d, addr, constant } => {
            base = 0x126;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(32, 8, RZ as u64); // no offset
            w.set(64, 8, addr as u64 / 4);
            w.set(78, 2, constant as u64);
            w.set(81, 3, PT as u64);
        }
        Op::Kil => {
            base = 0x15b;
            form = 4;
            w.set(87, 3, PT as u64);
        }
        // `lower` turns these into MOV before they get here.
        Op::MovOut { .. } => unreachable!("fragment result left as a pseudo instruction"),
        Op::Exit | Op::ExitWith { .. } => {
            base = 0x14d;
            form = 4;
            w.set(87, 3, PT as u64);
        }
        Op::Bra { rel } => {
            base = 0x147;
            form = 4;
            debug_assert!(rel % 4 == 0);
            w.set(34, 48, ((rel >> 2) as u64) & ((1u64 << 48) - 1));
            w.set(87, 3, PT as u64);
        }
        Op::Nop => {
            base = 0x118;
            form = 4;
        }
        // Stage V4 encodings, each read off ptxas 13.5 output for sm_86 and checked by
        // nvdisasm in the oracle gate.
        Op::Sel { d, a, b, p, not } => {
            base = 0x007;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.set(87, 3, p as u64);
            w.bit(90, not);
        }
        Op::Plop3 { p, a, b, c, lut } => {
            base = 0x01c;
            form = 4;
            w.set(64, 3, (lut & 7) as u64);
            w.set(72, 5, (lut >> 3) as u64);
            w.set(68, 3, c.0 as u64);
            w.bit(71, c.1);
            w.set(77, 3, b.0 as u64);
            w.bit(80, b.1);
            w.set(87, 3, a.0 as u64);
            w.bit(90, a.1);
            w.set(81, 3, p as u64);
            w.set(84, 3, PT as u64);
        }
        Op::Imnmx { d, a, b, signed, max } => {
            base = 0x017;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            form = src_b(&mut w, b);
            w.bit(73, signed);
            // Like FMNMX: !PT selects the larger.
            w.set(87, 3, PT as u64);
            w.bit(90, max);
        }
        Op::F2iS32 { d, s } => {
            base = 0x105;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.bit(72, true);
            w.set(76, 2, 3);
            w.set(78, 2, 3);
            w.bit(85, true);
        }
        Op::Frnd { d, s, mode } => {
            base = 0x107;
            w.set(16, 8, d as u64);
            form = src_b(&mut w, Src::Reg(s));
            w.bit(76, true);
            w.set(78, 2, mode as u64);
            w.bit(85, true);
        }
        // ATOMG.E.<op>.STRONG.GPU PT, d, [addr.64], data. Bits 64..71 as ptxas leaves
        // them (no uniform-register offset), memory order at 77..79, PT result at 81.
        Op::Atomg { d, addr, off, data, op, signed } => {
            base = 0x1a8;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(64, 8, 0xc4);
            w.bit(72, true);
            w.bit(73, signed);
            w.set(77, 3, 7);
            w.set(81, 3, PT as u64);
            w.bit(84, true);
            w.set(87, 4, op as u64);
            w.bit(91, true);
        }
        Op::AtomgCas { d, addr, off, cmp, new } => {
            base = 0x1a9;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(32, 8, cmp as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(64, 8, new as u64);
            w.bit(72, true);
            w.set(77, 3, 7);
            w.set(81, 3, PT as u64);
            w.bit(84, true);
        }
        Op::Red { addr, data, off, op, signed } => {
            base = 0x18e;
            form = 4;
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(64, 8, 0x84);
            w.bit(72, true);
            w.bit(73, signed);
            w.set(77, 3, 7);
            w.bit(84, true);
            w.set(87, 3, op as u64);
            w.bit(90, true);
            w.bit(91, true);
        }
        // ATOMS.<op> d, [addr+off], data (byte address: bits 78..79 scale stay 0; 1 = .X4).
        Op::Atoms { d, addr, off, data, op, signed } => {
            base = 0x18c;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.bit(73, signed);
            w.set(87, 4, op as u64);
        }
        Op::AtomsCas { d, addr, off, cmp, new } => {
            base = 0x18d;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(32, 8, cmp as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(64, 8, new as u64);
        }
        Op::Ldl { d, addr, off } => {
            base = 0x183;
            form = 4;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(73, 3, Mem::B32 as u64);
            w.bit(84, true);
        }
        Op::Stl { addr, data, off } => {
            base = 0x187;
            form = 1;
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(40, 24, (off as u32 & 0xff_ffff) as u64);
            w.set(73, 3, Mem::B32 as u64);
            w.bit(84, true);
        }
        Op::Tex { d, d2, a, b, cb, op, dim, offset } => {
            base = match op {
                TexOp::Sample | TexOp::SampleLod | TexOp::SampleAuto | TexOp::SampleBias => 0x160,
                TexOp::Fetch | TexOp::FetchLod => 0x166,
                TexOp::Gather(_) => 0x163,
                TexOp::Grad => 0x16c,
            };
            form = 5;
            w.set(16, 8, d as u64);
            w.set(24, 8, a as u64);
            w.set(32, 8, b as u64);
            tex_handle(&mut w, cb);
            w.bit(60, op.scalar(dim, offset)); // .SCR: scalar operands
            w.set(61, 3, dim as u64);
            w.set(64, 8, d2 as u64);
            w.set(72, 4, 0xf);
            w.bit(76, offset); // .AOFFI
            w.bit(77, op.clamps(dim)); // .CL
            w.set(81, 3, PT as u64);
            w.bit(84, true);
            w.set(87, 2, match op {
                TexOp::Sample | TexOp::Fetch => 1,
                TexOp::SampleLod | TexOp::FetchLod => 3,
                TexOp::SampleBias => 2,
                TexOp::Gather(c) => c as u64,
                TexOp::SampleAuto | TexOp::Grad => 0,
            });
        }
        Op::Txq { d, lod, cb, comp } => {
            base = 0x16f;
            form = 5;
            w.set(16, 8, d as u64);
            w.set(24, 8, lod as u64);
            tex_handle(&mut w, cb);
            w.set(64, 8, RZ as u64);
            w.set(72, 4, 1 << comp);
        }
        Op::Suld { d, addr, cb, dim } => {
            base = 0x197;
            form = 5;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            surface(&mut w, cb, dim);
            w.set(81, 3, PT as u64);
        }
        Op::Sust { addr, data, cb, dim } => {
            base = 0x19b;
            form = 5;
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            surface(&mut w, cb, dim);
        }
        // SUATOM.D.<shape>.<op>.STRONG.GPU.IGN, memory order at 77..79 as in ATOMG.
        Op::Suatom { d, addr, data, handle, dim, op, signed, cas } => {
            base = if cas { 0x196 } else { 0x194 };
            form = 1;
            w.set(16, 8, d as u64);
            w.set(24, 8, addr as u64);
            w.set(32, 8, data as u64);
            w.set(64, 8, handle as u64);
            w.set(61, 3, dim.surface().0);
            w.set(77, 3, 7);
            w.set(81, 3, PT as u64);
            w.bit(84, true);
            if !cas {
                w.bit(73, signed);
                w.set(87, 4, op as u64);
            }
        }
        Op::Trace { .. } => unreachable!("a trace left as a pseudo instruction"),
        Op::TtuOpen { dual } => {
            base = 0x1d0;
            form = 1;
            w.bit(72, dual);
        }
        Op::TtuFuse { n } => {
            base = 0x1d4;
            form = 4;
            w.set(40, 5, n as u64);
        }
        Op::TtuSt { slot, a, b } => {
            base = 0x1d1;
            form = 1;
            w.set(32, 8, b as u64);
            w.set(40, 16, slot as u64 * 16);
            w.set(64, 8, a as u64);
        }
        Op::TtuGo => {
            base = 0x1d3;
            form = 1;
        }
        Op::TtuLd { d, d2, slot, close } => {
            base = 0x1d2;
            form = 1;
            w.set(16, 8, d as u64);
            w.set(40, 16, slot as u64 * 16);
            w.set(64, 8, d2 as u64);
            w.bit(74, close);
            pt_dst(&mut w);
        }
    }
    w.set(0, 12, (form << 9) | base);
    let c = i.ctl;
    w.set(105, 4, c.stall as u64);
    w.bit(109, c.yield_);
    w.set(110, 3, c.wr as u64);
    w.set(113, 3, c.rd as u64);
    w.set(116, 6, c.wait as u64);
    w.set(122, 4, c.reuse as u64);
    w.0
}

/// Little-endian bytes for a list of instructions (what the GPU fetches).
pub fn assemble(code: &[Instr]) -> Vec<u8> {
    let mut out = Vec::with_capacity(code.len() * 16);
    for i in code {
        out.extend_from_slice(&encode(i).to_le_bytes());
    }
    out
}

fn reg(r: u8) -> String {
    if r == RZ { "RZ".into() } else { alloc::format!("R{r}") }
}

fn src(s: Src) -> String {
    match s {
        Src::Reg(r) => reg(r),
        Src::Imm(i) => alloc::format!("{i:#x}"),
        Src::Cbuf { idx, off } => alloc::format!("c[{idx:#x}][{off:#x}]"),
    }
}

fn fsrc(s: Src) -> String {
    match s {
        // nvdisasm prints float immediates as decimal floats.
        Src::Imm(i) => float_text(f32::from_bits(i)),
        other => src(other),
    }
}

fn float_text(f: f32) -> String {
    if f == f32::INFINITY {
        return "+INF".into();
    }
    if f == f32::NEG_INFINITY {
        return "-INF".into();
    }
    if f == (f as i32) as f32 && f.abs() < 1e7 {
        return alloc::format!("{}", f as i32);
    }
    // nvdisasm 13: 20 significant digits (`%.20g`; `%.20e` for very large or small
    // values), trailing zeros dropped: 0.012000000104308128357, 1.4426950216293334961,
    // 5.19229685853482762853e+33.
    let x = f as f64;
    let trim = |t: String| -> String {
        if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').into() } else { t }
    };
    if x.abs() >= 1e-4 && x.abs() < 1e16 {
        let whole = if x.abs() >= 1.0 { alloc::format!("{}", x.abs() as u64).len() } else { 0 };
        let zeros = [0.1, 0.01, 0.001].iter().filter(|p| x.abs() < **p).count();
        let places = (20 + zeros).saturating_sub(whole);
        return trim(alloc::format!("{x:.places$}"));
    }
    let e = alloc::format!("{x:.20e}");
    let (m, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    alloc::format!("{}e{}{:02}", trim(m.into()), if exp < 0 { '-' } else { '+' }, exp.abs())
}

fn pred(p: Pred) -> String {
    if p == PT { "PT".into() } else { alloc::format!("P{p}") }
}

fn mem_suffix(m: Mem) -> &'static str {
    match m {
        Mem::U8 => ".U8",
        Mem::S8 => ".S8",
        Mem::U16 => ".U16",
        Mem::S16 => ".S16",
        Mem::B32 => "",
        Mem::B64 => ".64",
        Mem::B128 => ".128",
    }
}

/// A 64-bit global address. nvdisasm 13 prints the A64 form as plain `[R2]` (the
/// oracle separately checks that clearing the A64 bit changes the text).
fn addr(r: u8, off: i32) -> String {
    if off == 0 {
        alloc::format!("[{}]", reg(r))
    } else if off > 0 {
        alloc::format!("[{}+{off:#x}]", reg(r))
    } else {
        alloc::format!("[{}-{:#x}]", reg(r), -off)
    }
}

/// How nvdisasm prints an atomic's 64-bit address: `[R2.64+0x8]`.
fn addr64(r: u8, off: i32) -> String {
    match off {
        0 => alloc::format!("[{}.64]", reg(r)),
        o if o > 0 => alloc::format!("[{}.64+{o:#x}]", reg(r)),
        o => alloc::format!("[{}.64-{:#x}]", reg(r), -o),
    }
}

/// A shared-memory address (32-bit): `[R3]`, `[R3+0x400]`, or `[0x400]` from RZ.
/// Local memory: nvdisasm spells an RZ base as the bare offset, `[0x40]`.
fn saddr(r: u8, off: i32) -> String {
    match (r == RZ, off) {
        (true, 0) => "[RZ]".into(),
        (true, o) => alloc::format!("[{o:#x}]"),
        (false, 0) => alloc::format!("[{}]", reg(r)),
        (false, o) if o > 0 => alloc::format!("[{}+{o:#x}]", reg(r)),
        (false, o) => alloc::format!("[{}-{:#x}]", reg(r), -o),
    }
}

/// IADD3 and ISETP print their 32-bit immediate as signed (`-0x5`, not `0xfffffffb`).
fn ssrc(s: Src) -> String {
    match s {
        Src::Imm(i) if (i as i32) < 0 => alloc::format!("-{:#x}", (i as i32).unsigned_abs()),
        other => src(other),
    }
}

/// nvdisasm's text for one instruction at byte address `pc` (no trailing `;`).
pub fn text(i: &Instr, pc: u64) -> String {
    let mut s = String::new();
    if i.pred != PT || i.pred_not {
        let _ = write!(s, "@{}{} ", if i.pred_not { "!" } else { "" }, pred(i.pred));
    }
    let body = match i.op {
        Op::Mov { d, s } => alloc::format!("MOV {}, {}", reg(d), src(s)),
        Op::S2r { d, sr } => {
            let name = match sr {
                0x00 => "SR_LANEID",
                0x21 => "SR_TID.X",
                0x22 => "SR_TID.Y",
                0x23 => "SR_TID.Z",
                0x25 => "SR_CTAID.X",
                0x26 => "SR_CTAID.Y",
                0x27 => "SR_CTAID.Z",
                _ => "SR_?",
            };
            alloc::format!("S2R {}, {name}", reg(d))
        }
        Op::Imad { d, a, b, c, signed } => {
            // nvdisasm names a multiply by 2^n with no addend IMAD.SHL.
            let shl = matches!(b, SrcR::Imm(k) if k.is_power_of_two() && k > 1) && c == RZ;
            alloc::format!(
                "IMAD{}{} {}, {}, {}, {}",
                if shl { ".SHL" } else { "" },
                if signed { "" } else { ".U32" },
                reg(d),
                reg(a),
                match b {
                    // A signed multiply's constant prints with its sign.
                    SrcR::Imm(k) if signed && k > i32::MAX as u32 => alloc::format!("-{:#x}", k.wrapping_neg()),
                    b => src(b),
                },
                reg(c)
            )
        }
        Op::ImadWideCb { d, a, b, off, signed } => {
            alloc::format!("IMAD.WIDE{} {}, {}, {}, c[0x0][{:#x}]", if signed { "" } else { ".U32" }, reg(d), reg(a), reg(b), off)
        }
        Op::ImadWide { d, a, b, c, signed } => {
            alloc::format!("IMAD.WIDE{} {}, {}, {}, {}", if signed { "" } else { ".U32" }, reg(d), reg(a), src(b), reg(c))
        }
        Op::Iadd3 { d, a, b, c, neg_b } => {
            alloc::format!("IADD3 {}, {}, {}{}, {}", reg(d), reg(a), if neg_b { "-" } else { "" }, ssrc(b), reg(c))
        }
        Op::Lop3 { d, a, b, c, lut } => {
            alloc::format!("LOP3.LUT {}, {}, {}, {}, {lut:#x}, !PT", reg(d), reg(a), src(b), reg(c))
        }
        Op::Shf { d, a, s, right, signed } => {
            let ty = if signed { "S32" } else { "U32" };
            if right {
                alloc::format!("SHF.R.{ty}.HI {}, RZ, {}, {}", reg(d), src(s), reg(a))
            } else {
                alloc::format!("SHF.L.{ty} {}, {}, {}, RZ", reg(d), reg(a), src(s))
            }
        }
        Op::Fadd { d, a, b, neg_b } => {
            alloc::format!("FADD {}, {}, {}{}", reg(d), reg(a), if neg_b { "-" } else { "" }, fsrc(b))
        }
        Op::Fmul { d, a, b } => alloc::format!("FMUL {}, {}, {}", reg(d), reg(a), fsrc(b)),
        Op::Ffma { d, a, b, c } => alloc::format!("FFMA {}, {}, {}, {}", reg(d), reg(a), fsrc(b), reg(c)),
        Op::Isetp { p, a, b, cmp, signed, acc } => alloc::format!(
            "ISETP.{}{}.AND {}, PT, {}, {}, {}",
            cmp.name(),
            if signed { "" } else { ".U32" },
            pred(p),
            reg(a),
            ssrc(b),
            pred(acc)
        ),
        Op::Mufu { d, s, f } => alloc::format!("MUFU.{} {}, {}", f.name(), reg(d), reg(s)),
        Op::ImadHi { d, a, b, c } => alloc::format!("IMAD.HI.U32 {}, {}, {}, {}", reg(d), reg(a), src(b), reg(c)),
        Op::Hadd2F32 { d, s, high } => alloc::format!("HADD2.F32 {}, -RZ, {}.{}", reg(d), reg(s), if high { "H1_H1" } else { "H0_H0" }),
        // nvdisasm drops the type pair when the high half is RZ.
        Op::F2fpF16 { d, lo, hi } => alloc::format!("F2FP{}.PACK_AB {}, {}, {}", if hi == RZ { "" } else { ".F16.F32" }, reg(d), reg(hi), reg(lo)),
        Op::Hmma16816 { d, a, b, c } => alloc::format!("HMMA.16816.F32 {}, {}, {}, {}", reg(d), reg(a), reg(b), reg(c)),
        Op::Imma16832 { d, a, b, c } => alloc::format!("IMMA.16832.S8.S8 {}, {}.ROW, {}.COL, {}", reg(d), reg(a), reg(b), reg(c)),
        Op::Hop2 { d, a, b, c, op, sw } => {
            let h = |r: u8, w: u8| match w {
                H0_H0 => alloc::format!("{}.H0_H0", reg(r)),
                H1_H1 => alloc::format!("{}.H1_H1", reg(r)),
                _ => reg(r),
            };
            match op {
                H2::Add => alloc::format!("HADD2 {}, {}, {}", reg(d), h(a, sw[0]), h(b, sw[1])),
                H2::Mul => alloc::format!("HMUL2 {}, {}, {}", reg(d), h(a, sw[0]), h(b, sw[1])),
                H2::Fma => alloc::format!("HFMA2 {}, {}, {}, {}", reg(d), h(a, sw[0]), h(b, sw[1]), h(c, sw[2])),
            }
        }
        Op::Idp4a { d, a, b, c } => alloc::format!("IDP.4A.S8.S8 {}, {}, {}, {}", reg(d), reg(a), reg(b), reg(c)),
        Op::I2fp { d, s, signed } => alloc::format!("I2FP.F32.{} {}, {}", if signed { "S32" } else { "U32" }, reg(d), reg(s)),
        Op::I2fRp { d, s } => alloc::format!("I2F.U32.RP {}, {}", reg(d), reg(s)),
        Op::F2iU32 { d, s } => alloc::format!("F2I.FTZ.U32.TRUNC.NTZ {}, {}", reg(d), reg(s)),
        Op::Fsetp { p, a, b, cmp } => {
            alloc::format!("FSETP.{}.AND {}, PT, {}, {}, PT", cmp.name(), pred(p), reg(a), fsrc(b))
        }
        Op::Fmnmx { d, a, b, max } => {
            alloc::format!("FMNMX {}, {}, {}, {}PT", reg(d), reg(a), fsrc(b), if max { "!" } else { "" })
        }
        Op::ShflBfly { d, a, lane } => alloc::format!("SHFL.BFLY PT, {}, {}, {lane:#x}, 0x1f", reg(d), reg(a)),
        Op::Shfl { d, a, lane, mode, clamp } => {
            let m = ["IDX", "UP", "DOWN", "BFLY"][mode as usize & 3];
            let l = match lane {
                Src::Reg(r) => reg(r),
                Src::Imm(i) => alloc::format!("{:#x}", i & 31),
                Src::Cbuf { .. } => alloc::string::String::from("?"),
            };
            alloc::format!("SHFL.{m} PT, {}, {}, {l}, {clamp:#x}", reg(d), reg(a))
        }
        Op::Vote { d, p, src, mode } => {
            let m = if mode == 0 { "ALL" } else { "ANY" };
            let sp = alloc::format!("{}{}", if src.1 { "!" } else { "" }, pred(src.0));
            if d == RZ {
                alloc::format!("VOTE.{m} {}, {sp}", pred(p))
            } else {
                alloc::format!("VOTE.{m} {}, {}, {sp}", reg(d), pred(p))
            }
        }
        Op::Popc { d, s } => alloc::format!("POPC {}, {}", reg(d), reg(s)),
        Op::Brev { d, s } => alloc::format!("BREV {}, {}", reg(d), reg(s)),
        Op::Iadd3Co { d, co, a, b, neg_b } => {
            alloc::format!("IADD3 {}, {}, {}, {}{}, RZ", reg(d), pred(co), reg(a), if neg_b { "-" } else { "" }, ssrc(b))
        }
        Op::ImadX { d, a, b, c, not_c, ci } => {
            alloc::format!("IMAD.X {}, {}, {}, {}{}, {}", reg(d), reg(a), src(b), if not_c { "~" } else { "" }, reg(c), pred(ci))
        }
        Op::IsetpEx { p, a, b, cmp, signed, ci } => alloc::format!(
            "ISETP.{}{}.AND.EX {}, PT, {}, {}, PT, {}",
            cmp.name(),
            if signed { "" } else { ".U32" },
            pred(p),
            reg(a),
            ssrc(b),
            pred(ci)
        ),
        Op::Shf64 { d, lo, s, hi, mode } => {
            let name = ["SHF.L.U64.HI", "SHF.R.U64", "SHF.R.S64"][mode as usize];
            alloc::format!("{name} {}, {}, {}, {}", reg(d), reg(lo), src(s), reg(hi))
        }
        Op::Flo { d, s, sh } => alloc::format!("FLO.U32{} {}, {}", if sh { ".SH" } else { "" }, reg(d), reg(s)),
        Op::Lds { d, addr: a, off } => alloc::format!("LDS {}, {}", reg(d), saddr(a, off)),
        Op::Sts { addr: a, data, off } => alloc::format!("STS {}, {}", saddr(a, off), reg(data)),
        Op::BarSync => "BAR.SYNC.DEFER_BLOCKING 0x0".into(),
        Op::Membar { scope } => alloc::format!("MEMBAR.ALL.{}", ["CTA", "", "GPU", "SYS"][scope as usize]),
        Op::Errbar => "ERRBAR".into(),
        Op::CctlIvall => "CCTL.IVALL".into(),
        Op::Bssy { b, rel } => alloc::format!("BSSY B{b}, {:#x}", (pc as i64 + 16 + rel) as u64),
        Op::Bsync { b } => alloc::format!("BSYNC B{b}"),
        Op::Break { b } => alloc::format!("BREAK B{b}"),
        Op::Ldg { d, addr: a, off, mem } => alloc::format!("LDG.E{} {}, {}", mem_suffix(mem), reg(d), addr(a, off)),
        Op::Stg { addr: a, data, off, mem } => alloc::format!("STG.E{} {}, {}", mem_suffix(mem), addr(a, off), reg(data)),
        Op::Exit | Op::ExitWith { .. } => "EXIT".into(),
        Op::Fswzadd { d, a, b, ops } => {
            // P is +, N is -, for each operand of each lane.
            let sign: String = (0..4).map(|k| ["PP", "PN", "NP", "ZP"][ops as usize >> (6 - 2 * k) & 3]).collect();
            alloc::format!("FSWZADD {}, {}, {}, {sign}", reg(d), reg(a), reg(b))
        }
        Op::Ald { d, addr } => alloc::format!("ALD {}, a[{:#x}]", reg(d), addr),
        Op::Ast { data, addr, words } => alloc::format!("AST{} a[{:#x}], {}", ["", ".64", ".96", ".128"][words as usize - 1 & 3], addr, reg(data)),
        Op::Ipa { d, addr, constant } => alloc::format!("IPA{} {}, a[{:#x}]", if constant { ".CONSTANT" } else { ".PASS" }, reg(d), addr),
        Op::Kil => "KILL".into(),
        Op::MovOut { slot, s } => alloc::format!("MOV R{slot}, {}", reg(s)),
        Op::Bra { rel } => alloc::format!("BRA {:#x}", (pc as i64 + 16 + rel) as u64),
        Op::Nop => "NOP".into(),
        Op::Sel { d, a, b, p, not } => alloc::format!("SEL {}, {}, {}, {}{}", reg(d), reg(a), src(b), if not { "!" } else { "" }, pred(p)),
        Op::Plop3 { p, a, b, c, lut } => {
            let t = |x: (Pred, bool)| alloc::format!("{}{}", if x.1 { "!" } else { "" }, pred(x.0));
            alloc::format!("PLOP3.LUT {}, PT, {}, {}, {}, {lut:#x}, 0x0", pred(p), t(a), t(b), t(c))
        }
        Op::Imnmx { d, a, b, signed, max } => alloc::format!(
            "IMNMX{} {}, {}, {}, {}PT",
            if signed { "" } else { ".U32" },
            reg(d),
            reg(a),
            ssrc(b),
            if max { "!" } else { "" }
        ),
        Op::F2iS32 { d, s } => alloc::format!("F2I.TRUNC.NTZ {}, {}", reg(d), reg(s)),
        Op::Frnd { d, s, mode } => {
            let m = match mode {
                Round::Even => "",
                Round::Floor => ".FLOOR",
                Round::Ceil => ".CEIL",
                Round::Trunc => ".TRUNC",
            };
            alloc::format!("FRND{m} {}, {}", reg(d), reg(s))
        }
        Op::Atomg { d, addr: a, off, data, op, signed } => alloc::format!(
            "ATOMG.E.{}{}.STRONG.GPU PT, {}, {}, {}",
            op.name(),
            if signed { ".S32" } else { "" },
            reg(d),
            addr64(a, off),
            reg(data)
        ),
        Op::AtomgCas { d, addr: a, off, cmp, new } => {
            alloc::format!("ATOMG.E.CAS.STRONG.GPU PT, {}, {}, {}, {}", reg(d), saddr(a, off), reg(cmp), reg(new))
        }
        Op::Red { addr: a, data, off, op, signed } => {
            alloc::format!("RED.E.{}{}.STRONG.GPU {}, {}", op.name(), if signed { ".S32" } else { "" }, addr64(a, off), reg(data))
        }
        Op::Atoms { d, addr: a, off, data, op, signed } => {
            alloc::format!("ATOMS.{}{} {}, {}, {}", op.name(), if signed { ".S32" } else { "" }, reg(d), saddr(a, off), reg(data))
        }
        Op::AtomsCas { d, addr: a, off, cmp, new } => {
            alloc::format!("ATOMS.CAS {}, {}, {}, {}", reg(d), saddr(a, off), reg(cmp), reg(new))
        }
        Op::Ldl { d, addr: a, off } => alloc::format!("LDL {}, {}", reg(d), saddr(a, off)),
        Op::Stl { addr: a, data, off } => alloc::format!("STL {}, {}", saddr(a, off), reg(data)),
        Op::Tex { d, d2, a, b, cb, op, dim, offset } => {
            let name = match op {
                TexOp::Sample | TexOp::SampleLod | TexOp::SampleAuto | TexOp::SampleBias => "TEX",
                TexOp::Fetch | TexOp::FetchLod => "TLD",
                TexOp::Gather(_) => "TLD4",
                TexOp::Grad => "TXD",
            };
            let mode = match op {
                TexOp::Sample | TexOp::Fetch => ".LZ",
                TexOp::SampleLod | TexOp::FetchLod => ".LL",
                TexOp::Gather(c) => [".R", ".G", ".B", ".A"][c as usize & 3],
                TexOp::SampleBias => ".LB",
                TexOp::SampleAuto | TexOp::Grad => "",
            };
            let scr = if op.scalar(dim, offset) { ".SCR" } else { "" };
            let off = if offset { ".AOFFI" } else { "" };
            let cl = if op.clamps(dim) { ".CL" } else { "" };
            // An operand that is not there is not printed.
            let b = if b == RZ { String::new() } else { alloc::format!(", {}", reg(b)) };
            alloc::format!("{name}{scr}{mode}{off}{cl} {}, {}, {}{b}, 0x0, {:#x}, {}", reg(d2), reg(d), reg(a), cb / 4, dim.name())
        }
        Op::Txq { d, lod, cb, comp } => {
            alloc::format!("TXQ RZ, {}, {}, TEX_HEADER_DIMENSION, 0x0, {:#x}, {:#x}", reg(d), reg(lod), cb / 4, 1u32 << comp)
        }
        Op::Suld { d, addr: a, cb, dim } => alloc::format!("SULD.P.{}.STRONG.SM.IGN {}, [{}], 0x0, {:#x}", dim.surface().1, reg(d), reg(a), cb / 4),
        Op::Sust { addr: a, data, cb, dim } => alloc::format!("SUST.P.{}.STRONG.SM.IGN [{}], {}, 0x0, {:#x}", dim.surface().1, reg(a), reg(data), cb / 4),
        Op::Suatom { d, addr: a, data, handle, dim, op, signed, cas } => alloc::format!(
            "SUATOM.D.{}.{}{}.STRONG.GPU.IGN {}, [{}], {}, {}",
            dim.surface().1,
            if cas { "CAS" } else { op.name() },
            if signed && !cas { ".S32" } else { "" },
            reg(d),
            reg(a),
            reg(data),
            reg(handle)
        ),
        Op::Trace { .. } => "TRACE".into(),
        Op::TtuOpen { dual } => alloc::format!("TTUOPEN{}", if dual { ".DUAL" } else { "" }),
        Op::TtuFuse { n } => alloc::format!("TTUMACROFUSE {n:#x}"),
        Op::TtuSt { slot, a, b } => alloc::format!("TTUST [{:#x}], {}, {}", slot as u32 * 16, reg(a), reg(b)),
        Op::TtuGo => "TTUGO".into(),
        Op::TtuLd { d, d2, slot, close } => alloc::format!("TTULD{} {}, {}, [{:#x}]", if close { ".CLOSE" } else { "" }, reg(d), reg(d2), slot as u32 * 16),
    };
    s.push_str(&body);
    s
}

/// The whole listing, one instruction per line, as the oracle gate compares it.
pub fn listing(code: &[Instr]) -> String {
    let mut out = String::new();
    for (n, i) in code.iter().enumerate() {
        out.push_str(&text(i, n as u64 * 16));
        out.push('\n');
    }
    out
}
