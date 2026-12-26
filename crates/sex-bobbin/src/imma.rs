// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Int8 tensor-core kernels written straight in sm_86 machine code (SPIR-V has no
//! cooperative-matrix path in Bobbin yet).
//!
//! [`residue_gemm_imma`]: one residue slice of an Ozaki-II GEMM (`crates/sex-ozaki`) on
//! the tensor cores. `C = A * B` with A row-major M x K signed bytes (binding 0), B
//! column-major (each column's K bytes contiguous, binding 1) and C row-major M x N
//! i32 (binding 2); push constants `k` (bytes per row, a multiple of 32) and `n`.
//! One warp (workgroup of 32) per 16 x 8 tile of C: workgroups `[n / 8, m / 16, 1]`.
//! Each 32-wide step of K is one `IMMA.16832.S8.S8` (`mma.sync.m16n8k32.row.col.s32.s8`),
//! fragments as the PTX ISA lays them out (group g = lane / 4, t = lane % 4):
//! A rows g and g + 8, bytes 4t..4t+3 and +16; B column g, the same bytes; C row g
//! and g + 8, columns 2t and 2t + 1. Encodings are ptxas 13.5's (tests/tensor_8b.rs).

use alloc::vec;
use alloc::vec::Vec;

use crate::abi;
use crate::lower::Kernel;
use crate::sched;
use crate::sm86::{self, Instr, Mem, Op, Src, RZ};

/// Unrolled K steps the kernel accepts (K up to 32 * this).
pub const MAX_K_STEPS: u32 = 16;

/// The tensor-core op a tile kernel runs per 32 bytes of K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mma {
    /// `IMMA.16832.S8.S8`: 32 signed bytes of K, i32 accumulators.
    S8,
    /// `HMMA.16816.F32`: 16 halves of K, f32 accumulators.
    F16,
}

/// The kernel for K = 32 * `k_steps` (1 ..= [`MAX_K_STEPS`]).
pub fn residue_gemm_imma(k_steps: u32) -> Option<Kernel> {
    tile_mma(Mma::S8, k_steps)
}

/// `C = A * B` on the tensor cores, one warp per 16 x 8 tile of C. A row-major, B
/// column-major, both with `k` bytes per row/column (push constant 0; 32 * `k_steps`
/// bytes are read), C row-major 32-bit (i32 for [`Mma::S8`], f32 for [`Mma::F16`]) with
/// `n` columns (push constant 1). The PTX fragments of m16n8k32.s8 and m16n8k16.f16
/// put the same bytes in the same registers: row g / g + 8, bytes 4t..4t+3 and +16.
pub fn tile_mma(kind: Mma, k_steps: u32) -> Option<Kernel> {
    if k_steps == 0 || k_steps > MAX_K_STEPS {
        return None;
    }
    let k_cb = Src::Cbuf { idx: 0, off: abi::PUSH };
    let n_cb = Src::Cbuf { idx: 0, off: abi::PUSH + 4 };
    let mut raw: Vec<Instr> = Vec::new();
    let mut push = |op: Op| raw.push(Instr::new(op));
    // Register layout (packed below R28 so k_steps >= 2 fits in 32 regs and k_steps == 1 in 24;
    // MMA requires 4-aligned d/a/c and 2-aligned b, and 64-bit addresses require 2-aligned pairs):
    //   R0:      lane -> 4t -> epilogue 2t
    //   R1:      tile column (tn, live to epilogue)
    //   R2:      tile row (tm) -> (row + 8)*k + 4t -> epilogue column
    //   R3:      g -> col -> col*k + 4t -> epilogue row*n + column
    //   R4:      t (live to epilogue)
    //   R5:      row (live to epilogue)
    //   R6..R7:  A0 ptr; epilogue const 4 (R6) and 8n (R7)
    //   R8..R9:  A1 ptr; epilogue C0 ptr
    //   R10..11: B ptr; epilogue (row + 8)*n + column (R10)
    //   R12..15: C accumulator (4-aligned)
    //   R16..19: A even (4-aligned); epilogue C1 ptr (R16..17)
    //   R20..21: B even (2-aligned)   [k_steps == 1 ends here: maxR=21 -> 24 regs]
    //   R22..23: B odd  (2-aligned)
    //   R24..27: A odd  (4-aligned)   [k_steps >= 2 ends here: maxR=27 -> 32 regs]
    // Coordinates.
    push(Op::S2r { d: 0, sr: sm86::SR_TID_X }); // lane
    push(Op::S2r { d: 1, sr: sm86::SR_CTAID_X }); // tile column
    push(Op::S2r { d: 2, sr: sm86::SR_CTAID_Y }); // tile row
    push(Op::Shf { d: 3, a: 0, s: Src::Imm(2), right: true, signed: false }); // g
    push(Op::Lop3 { d: 4, a: 0, b: Src::Imm(3), c: RZ, lut: 0xc0 }); // t
    push(Op::Shf { d: 0, a: 4, s: Src::Imm(2), right: false, signed: false }); // 4t
    push(Op::Mov { d: 12, s: k_cb });
    push(Op::Shf { d: 12, a: 12, s: Src::Imm(3), right: false, signed: false }); // 8k
    push(Op::Mov { d: 15, s: Src::Imm(1) });
    // A rows g and g + 8 of this tile, B column g: byte offsets of their first word.
    push(Op::Imad { d: 5, a: 2, b: Src::Imm(16), c: 3, signed: false }); // row = 16 * tm + g
    push(Op::Imad { d: 14, a: 5, b: k_cb, c: 0, signed: false }); // row * k + 4t
    push(Op::Iadd3 { d: 2, a: 14, b: Src::Reg(12), c: RZ, neg_b: false }); // (row + 8) * k + 4t
    push(Op::Imad { d: 3, a: 1, b: Src::Imm(8), c: 3, signed: false }); // col = 8 * tn + g
    push(Op::Imad { d: 3, a: 3, b: k_cb, c: 0, signed: false }); // col * k + 4t
    push(Op::ImadWideCb { d: 6, a: 14, b: 15, off: abi::BUFFERS, signed: false });
    push(Op::ImadWideCb { d: 8, a: 2, b: 15, off: abi::BUFFERS, signed: false });
    push(Op::ImadWideCb { d: 10, a: 3, b: 15, off: abi::BUFFERS + 8, signed: false });
    for r in 12..16u8 {
        push(Op::Mov { d: r, s: Src::Imm(0) });
    }
    // K in steps of 32: two register sets so a step's loads overlap the previous IMMA.
    for s in 0..k_steps {
        let base = s as i32 * 32;
        let (a, b) = if s % 2 == 0 { (16u8, 20u8) } else { (24u8, 22u8) };
        push(Op::Ldg { d: a, addr: 6, off: base, mem: Mem::B32 });
        push(Op::Ldg { d: a + 1, addr: 8, off: base, mem: Mem::B32 });
        push(Op::Ldg { d: a + 2, addr: 6, off: base + 16, mem: Mem::B32 });
        push(Op::Ldg { d: a + 3, addr: 8, off: base + 16, mem: Mem::B32 });
        push(Op::Ldg { d: b, addr: 10, off: base, mem: Mem::B32 });
        push(Op::Ldg { d: b + 1, addr: 10, off: base + 16, mem: Mem::B32 });
        push(match kind {
            Mma::S8 => Op::Imma16832 { d: 12, a, b, c: 12 },
            Mma::F16 => Op::Hmma16816 { d: 12, a, b, c: 12 },
        });
    }
    // C rows g and g + 8, columns 8 * tn + 2t and + 1 (reusing dead prologue/loop regs).
    push(Op::Shf { d: 0, a: 4, s: Src::Imm(1), right: false, signed: false }); // 2t
    push(Op::Imad { d: 2, a: 1, b: Src::Imm(8), c: 0, signed: false }); // column
    push(Op::Imad { d: 3, a: 5, b: n_cb, c: 2, signed: false }); // row * n + column
    push(Op::Mov { d: 6, s: Src::Imm(4) });
    push(Op::ImadWideCb { d: 8, a: 3, b: 6, off: abi::BUFFERS + 16, signed: false });
    push(Op::Mov { d: 7, s: n_cb });
    push(Op::Shf { d: 7, a: 7, s: Src::Imm(3), right: false, signed: false }); // 8n
    push(Op::Iadd3 { d: 10, a: 3, b: Src::Reg(7), c: RZ, neg_b: false }); // (row + 8) * n + column
    push(Op::ImadWideCb { d: 16, a: 10, b: 6, off: abi::BUFFERS + 16, signed: false });
    push(Op::Stg { addr: 8, data: 12, off: 0, mem: Mem::B32 });
    push(Op::Stg { addr: 8, data: 13, off: 4, mem: Mem::B32 });
    push(Op::Stg { addr: 16, data: 14, off: 0, mem: Mem::B32 });
    push(Op::Stg { addr: 16, data: 15, off: 4, mem: Mem::B32 });
    push(Op::Exit);
    let mut code = sched::schedule(raw);
    let regs = sched::reg_count(&code);
    // CUDA's tail: a branch to itself, then NOPs to 128 bytes, stall 0 with yield clear.
    let pad = sm86::Ctl { yield_: false, ..sm86::Ctl::fixed(0) };
    for op in core::iter::once(Op::Bra { rel: -16 }).chain(core::iter::repeat(Op::Nop)) {
        if matches!(op, Op::Nop) && code.len() % 8 == 0 {
            break;
        }
        let mut i = Instr::new(op);
        i.ctl = pad;
        code.push(i);
    }
    let bytes = sm86::assemble(&code);
    Some(Kernel {
        stage: Default::default(),
        io: Default::default(),
        header: Default::default(),
        code,
        bytes,
        regs,
        local_size: [32, 1, 1],
        bindings: vec![0, 1, 2],
        images: Vec::new(),
        pairs: Vec::new(),
        push_bytes: 8,
        shared_bytes: 0,
        barriers: 0,
        local_bytes: 0,
        sets: vec![(0, 0, 0), (0, 1, 1), (0, 2, 2)],
    })
}
