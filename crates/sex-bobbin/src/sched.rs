// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Scheduling control bits and basic-block list scheduling for sm_86: how long each
//! instruction stalls the warp, which scoreboards guard results that arrive late, and
//! how straight-line blocks are reordered to hide fixed and variable latency.
//!
//! Ampere does not interlock fixed-latency results: the compiler must stall the warp
//! until a result is ready. Memory, MUFU, S2R and shuffles have variable latency and
//! signal a scoreboard instead; a consumer waits on it. [`reorder`] partitions straight-
//! line basic blocks and schedules an exact sm_86 dependence DAG to hide latency without
//! increasing register pressure. [`schedule`] assigns idle-first, latency-class-aware
//! scoreboards and CFG-exact wait/stall control bits from a latency table calibrated on
//! ptxas 13.5 output. [`verify`] walks every control-flow path and proves no instruction
//! reads or overwrites a register before it may. Every kernel Bobbin compiles passes it
//! in the tests.

use alloc::boxed::Box;
use alloc::collections::BinaryHeap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::sm86::{Ctl, Instr, Op, OpR, Pred, PT, RZ, TRACE_IN, TRACE_OUT};

/// Cycles until a fixed-latency result may be read by most instructions: the slowest
/// pair in NVIDIA's Ampere table, as Mesa publishes it (NAK sm80_instr_latencies.rs,
/// MIT). [`allowance`] holds the pairs that differ.
pub fn latency(op: &Op) -> u8 {
    match op {
        // HADD2.F32 / F2FP.F16.F32: ptxas leaves 6 cycles before the first use.
        OpR::ImadWide { .. }
        | OpR::ImadWideCb { .. }
        | OpR::ImadHi { .. }
        | OpR::Hadd2F32 { .. }
        | OpR::F2fpF16 { .. } => 6,
        // HMMA / IMMA: fixed latency on sm_86 (ptxas sets no scoreboard and waits 24
        // cycles before any use, an accumulator chain included). More than one
        // instruction's stall (15): [`schedule`] stretches the instructions before it.
        OpR::Hmma16816 { .. } | OpR::Imma16832 { .. } => 24,
        _ => 5,
    }
}

/// Cycles HMMA and IMMA need beyond [`latency`] for a source a shorter op wrote (7 after
/// FADD, MOV, IADD3 and the like).
const MMA_EXTRA: u8 = 2;

/// Who wrote a register, as far as its readers' wait depends on it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    /// FP32 add, multiply or fused: one cycle sooner for another of them, and only
    /// for them. An x17 run read FMUL's old destination with SEL four cycles after it.
    Fp32,
    /// HMMA / IMMA.
    Mma,
    Other,
}

fn writer(op: &Op) -> Writer {
    match op {
        OpR::Fadd { .. } | OpR::Fmul { .. } | OpR::Ffma { .. } | OpR::Fswzadd { .. } => Writer::Fp32,
        OpR::Hmma16816 { .. } | OpR::Imma16832 { .. } => Writer::Mma,
        _ => Writer::Other,
    }
}

/// How many cycles before `latency + MMA_EXTRA` `reader` may issue.
fn allowance(from: Writer, reader: &Op) -> u8 {
    match (from, writer(reader)) {
        (Writer::Fp32, Writer::Fp32) => MMA_EXTRA + 1,
        (Writer::Mma, _) => MMA_EXTRA,
        (_, Writer::Mma) => 0,
        _ => MMA_EXTRA,
    }
}

/// Cycles before a register's `latency` that `i` may overwrite it, landing after it.
fn overwrite_allowance(i: &Instr) -> u8 {
    if i.op.variable_latency() {
        0
    } else if matches!(i.op, OpR::ImadWide { .. } | OpR::ImadWideCb { .. }) {
        // The low half lands early: 3 cycles after a predicated MOV or IADD3.
        2
    } else {
        latency(&i.op) - 1
    }
}

/// Cycles from ISETP/FSETP to any use of the predicate (ptxas always waits 13).
pub const PRED_LATENCY: u8 = 13;

/// Scoreboards for results (write) and for sources that a late-issuing op still has
/// to read (read): kept apart so a WAR wait never waits for a load's data.
const WR_SBS: [u8; 4] = [0, 1, 2, 3];
const RD_SBS: [u8; 2] = [4, 5];
const ALL_SBS: u8 = 0x3f;

fn is_control(op: &Op) -> bool {
    matches!(op, OpR::Bra { .. } | OpR::Exit | OpR::ExitWith { .. } | OpR::Kil | OpR::Bsync { .. } | OpR::Break { .. } | OpR::BarSync) || is_fence(op)
}

fn is_fence<R>(op: &OpR<R>) -> bool {
    matches!(op, OpR::Membar { .. } | OpR::Errbar | OpR::CctlIvall)
}

/// The fewest cycles an instruction holds the issue slot (ptxas: branches, EXIT, BSYNC
/// and BAR 5; ops that set a scoreboard 2, so the next instruction may wait on it).
fn min_stall(op: &Op) -> u8 {
    if matches!(op, OpR::Membar { .. } | OpR::TtuOpen { .. }) {
        6
    } else if matches!(op, OpR::TtuFuse { .. }) {
        4
    } else if is_control(op) {
        5
    } else if op.variable_latency() {
        2
    } else {
        1
    }
}

const INLINE_REGS: usize = 32;

/// Stack-backed register operand list (zero heap allocations for all SM86 instructions
/// up to 32 regs, with automatic spill fallback for wide `ExitWith`).
struct SmallRegs {
    buf: [u8; INLINE_REGS],
    len: u8,
    spilled: bool,
    extra: Vec<u8>,
}

impl SmallRegs {
    #[inline]
    fn new() -> Self {
        Self { buf: [0; INLINE_REGS], len: 0, spilled: false, extra: Vec::new() }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        if self.spilled {
            self.extra.clear();
            self.spilled = false;
        }
    }

    #[inline]
    fn push(&mut self, v: u8) {
        if !self.spilled {
            let l = self.len as usize;
            if l < INLINE_REGS {
                self.buf[l] = v;
                self.len += 1;
                return;
            }
            self.extra.clear();
            self.extra.extend_from_slice(&self.buf);
            self.spilled = true;
        }
        self.extra.push(v);
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.spilled { &self.extra } else { &self.buf[..self.len as usize] }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        if self.spilled { self.extra.is_empty() } else { self.len == 0 }
    }
}

struct Uses {
    reads: SmallRegs,
    writes: SmallRegs,
    pred_reads: [Pred; 8],
    pred_reads_len: u8,
    pred_writes: [Pred; 4],
    pred_writes_len: u8,
}

impl Uses {
    #[inline]
    fn new() -> Self {
        Self {
            reads: SmallRegs::new(),
            writes: SmallRegs::new(),
            pred_reads: [0; 8],
            pred_reads_len: 0,
            pred_writes: [0; 4],
            pred_writes_len: 0,
        }
    }

    #[inline]
    fn reads(&self) -> &[u8] {
        self.reads.as_slice()
    }

    #[inline]
    fn writes(&self) -> &[u8] {
        self.writes.as_slice()
    }

    #[inline]
    fn pred_reads(&self) -> &[Pred] {
        &self.pred_reads[..self.pred_reads_len as usize]
    }

    #[inline]
    fn pred_writes(&self) -> &[Pred] {
        &self.pred_writes[..self.pred_writes_len as usize]
    }
}

#[inline]
fn fill_uses(i: &Instr, u: &mut Uses) {
    u.reads.clear();
    u.writes.clear();
    u.pred_reads_len = 0;
    u.pred_writes_len = 0;
    i.op.regs(&mut |r, def, w| {
        if r == RZ {
            return;
        }
        for k in 0..w {
            if let Some(reg) = r.checked_add(k) {
                if reg != RZ {
                    if def {
                        u.writes.push(reg);
                    } else {
                        u.reads.push(reg);
                    }
                }
            }
        }
    });
    // The results have to have landed.
    if let OpR::ExitWith { results } = i.op {
        for r in 0..results {
            u.reads.push(r);
        }
    }
    if i.pred != PT && (i.pred as usize) < 8 && (u.pred_reads_len as usize) < u.pred_reads.len() {
        u.pred_reads[u.pred_reads_len as usize] = i.pred;
        u.pred_reads_len += 1;
    }
    i.op.preds(&mut |p, def| {
        if p != PT && (p as usize) < 8 {
            if def {
                if (u.pred_writes_len as usize) < u.pred_writes.len() {
                    u.pred_writes[u.pred_writes_len as usize] = p;
                    u.pred_writes_len += 1;
                }
            } else if (u.pred_reads_len as usize) < u.pred_reads.len() {
                u.pred_reads[u.pred_reads_len as usize] = p;
                u.pred_reads_len += 1;
            }
        }
    });
}

/// Dense boolean mask of instruction indices that a branch can reach.
fn target_mask(code: &[Instr]) -> Vec<bool> {
    let mut mask = vec![false; code.len()];
    for (n, i) in code.iter().enumerate() {
        if let OpR::Bra { rel } = i.op {
            let to = n as i64 + 1 + rel / 16;
            if to >= 0 && (to as usize) < code.len() {
                mask[to as usize] = true;
            }
        }
    }
    mask
}

/// One past the highest physical register index touched by `code` (at most 256).
fn max_reg_bound(code: &[Instr]) -> usize {
    let mut hi = 0usize;
    for i in code {
        i.op.regs(&mut |r, _, w| {
            if r != RZ {
                hi = hi.max((r as usize + w as usize).min(256));
            }
        });
        if let OpR::ExitWith { results } = i.op {
            hi = hi.max(results as usize);
        }
    }
    hi
}

fn yield_for(stall: u8, op: &Op) -> bool {
    // ptxas sets the yield bit on short stalls and control flow; nvdisasm refuses it
    // with stall 0 or 15.
    (1..=4).contains(&stall) || (is_control(op) && stall < 15)
}

/// Cycles a fixed-latency result needs beyond one stall field (15).
fn long_latency(op: &Op) -> bool {
    !op.variable_latency() && latency(op) > 15
}

/// Puts a NOP straight after a long fixed-latency op (HMMA/IMMA, 24 cycles) whose result
/// the next instruction reads, so the two stalls between them can cover it. Branch and
/// BSSY offsets are rewritten for the moved code.
fn pad_long_latency(code: Vec<Instr>) -> Vec<Instr> {
    let n = code.len();
    let mut insert_after = vec![false; n];
    let mut any = false;
    let mut u_cur = Uses::new();
    let mut u_nxt = Uses::new();
    for j in 0..n.saturating_sub(1) {
        if long_latency(&code[j].op) {
            fill_uses(&code[j], &mut u_cur);
            fill_uses(&code[j + 1], &mut u_nxt);
            let w = u_cur.writes();
            if u_nxt.reads().iter().chain(u_nxt.writes().iter()).any(|r| w.contains(r)) {
                insert_after[j] = true;
                any = true;
            }
        }
    }
    if !any {
        return code;
    }
    // New index of each old instruction.
    let mut at = vec![0usize; n + 1];
    let mut k = 0;
    for j in 0..n {
        at[j] = k;
        k += 1 + insert_after[j] as usize;
    }
    at[n] = k;
    let mut out = Vec::with_capacity(k);
    for (j, i) in code.iter().enumerate() {
        out.push(*i);
        if insert_after[j] {
            out.push(Instr::new(OpR::Nop));
        }
    }
    move_branches(&code, &at, &mut out);
    out
}

/// Writes out every [`OpR::Trace`] as a session with the ray tracing cores.
pub fn open_traces(code: Vec<Instr>) -> Vec<Instr> {
    let mut at = Vec::with_capacity(code.len() + 1);
    let mut out: Vec<Instr> = Vec::with_capacity(code.len());
    for i in &code {
        at.push(out.len());
        let OpR::Trace { s, d, first } = i.op else {
            out.push(*i);
            continue;
        };
        let pair = |r: u8| if r == RZ { RZ } else { r + 2 };
        let start = out.len();
        out.push(Instr::new(OpR::TtuOpen { dual: s[3] != RZ }));
        out.push(Instr::new(OpR::Nop));
        out.push(Instr::new(OpR::TtuFuse { n: 0 }));
        for (slot, a) in TRACE_IN.into_iter().zip(s).filter(|x| x.1 != RZ) {
            let (pred, pred_not) = match slot {
                0x10 | 0x18 | 0x19 => (first.0, !first.1),
                0x20 => first,
                _ => (PT, false),
            };
            out.push(Instr { pred, pred_not, ..Instr::new(OpR::TtuSt { slot, a, b: pair(a) }) });
        }
        out.push(Instr::new(OpR::TtuGo));
        for (slot, d) in TRACE_OUT.into_iter().zip(d) {
            let close = slot == 0x30;
            if d != RZ || close {
                out.push(Instr::new(OpR::TtuLd { d, d2: pair(d), slot, close }));
            }
        }
        out[start + 2].op = OpR::TtuFuse { n: (out.len() - start - 3) as u8 };
    }
    at.push(out.len());
    move_branches(&code, &at, &mut out);
    out
}

/// Points the branches of `code` right again in `out`, where instruction `k` is at `at[k]`.
fn move_branches(code: &[Instr], at: &[usize], out: &mut [Instr]) {
    for (j, i) in code.iter().enumerate() {
        if let OpR::Bra { rel } | OpR::Bssy { rel, .. } = i.op {
            let to = at[(j as i64 + 1 + rel / 16) as usize];
            if let OpR::Bra { rel } | OpR::Bssy { rel, .. } = &mut out[at[j]].op {
                *rel = (to as i64 - at[j] as i64 - 1) * 16;
            }
        }
    }
}

/// Expected latency (in cycles) for a read-barrier (`RD_SBS`) to drain on sm_86.
const READ_BARRIER_LAT: u32 = 10;

/// Expected scoreboard latency tier for a variable-latency op (used for ETA-aware
/// scoreboard allocation so short MUFU/S2R/SHFL/LDS ops do not alias long LDG/TEX ops).
#[inline]
fn sb_op_latency(op: &Op) -> u32 {
    expected_latency(op, LOAD_LATENCY)
}

#[inline]
fn sb_is_active(sb_regs: &[[u64; 4]; 6], sb_hint_active: u8, sb: usize) -> bool {
    (sb_hint_active & (1u8 << sb)) != 0
        || (sb_regs[sb][0] | sb_regs[sb][1] | sb_regs[sb][2] | sb_regs[sb][3]) != 0
}

/// Picks an idle scoreboard (LRU) if available, otherwise the active scoreboard whose
/// live completion-ETA range minimizes the worst-case false-wait spread with `my_eta`.
#[inline]
fn pick_scoreboard(
    pool: &[u8],
    sb_regs: &[[u64; 4]; 6],
    sb_hint_active: u8,
    sb_eta: &[u32; 6],
    sb_min_eta: &[u32; 6],
    sb_last_use: &[u32; 6],
    sim_t: u32,
    my_eta: u32,
) -> u8 {
    let mut best_idle: Option<(u32, u8)> = None;
    for &sb in pool {
        let s = sb as usize;
        if !sb_is_active(sb_regs, sb_hint_active, s) {
            let key = sb_last_use[s];
            if best_idle.map_or(true, |(bk, _)| key < bk) {
                best_idle = Some((key, sb));
            }
        }
    }
    if let Some((_, sb)) = best_idle {
        return sb;
    }
    let mut best: Option<((u32, u32, u32), u8)> = None;
    for &sb in pool {
        let s = sb as usize;
        let eff_max = sb_eta[s].max(sim_t);
        let eff_min = sb_min_eta[s].min(eff_max).max(sim_t);
        let spread = eff_max.max(my_eta) - eff_min.min(my_eta);
        let key = (spread, eff_max, sb_last_use[s]);
        if best.map_or(true, |(bk, _)| key < bk) {
            best = Some((key, sb));
        }
    }
    best.unwrap().1
}

/// Compact forward-branch scoreboard liveness hint so the allocator avoids aliasing
/// scoreboards that remain live across `if`/`else` diamonds.
#[derive(Clone, Copy)]
struct FwdSbHint {
    active: u8,
    eta: [u32; 6],
    min_eta: [u32; 6],
}

impl FwdSbHint {
    fn empty() -> Self {
        Self { active: 0, eta: [0; 6], min_eta: [u32::MAX; 6] }
    }
}

/// Sets every instruction's control bits. Branch offsets must already be final.
///
/// Phase 1 assigns idle-first, ETA-spread-minimizing write/read scoreboards and
/// intra-block fixed-latency stalls (with exact per-register unready stretching for
/// 24-cycle HMMA/IMMA). Phase 2 (when branches exist) runs an exact CFG dataflow
/// fixpoint matching [`verify`] to place minimal `wait` masks and cross-branch stalls
/// without pessimistic `ALL_SBS` stalls at branch targets. `CTL.reuse` stays `0` so
/// `sm86::text` remains 100% compatible with NVIDIA's `nvdisasm` oracle.
pub fn schedule(code: Vec<Instr>) -> Vec<Instr> {
    let mut code = pad_long_latency(code);
    let n = code.len();
    if n == 0 {
        return code;
    }
    let is_target = target_mask(&code);
    let has_bra = code.iter().any(|i| matches!(i.op, OpR::Bra { .. }));
    let max_reg = max_reg_bound(&code);
    // Last instruction index of a short variable-latency op (MUFU/LDS/S2R/SHFL/F2I/etc.).
    // While short ops remain ahead, reserve WR_SBS[3] as an express lane so concurrent
    // long LDG/TEX/SULD ops never force a 380+ cycle false wait on a 20-cycle op.
    let last_short_var_pc = code
        .iter()
        .rposition(|i| i.op.variable_latency() && sb_op_latency(&i.op) < 100)
        .unwrap_or(0);
    let has_long_var = code
        .iter()
        .any(|i| i.op.variable_latency() && sb_op_latency(&i.op) >= 100);

    // Map branch target PCs to compact hint slots (O(targets) memory).
    let mut target_slot = if has_bra { vec![u32::MAX; n] } else { Vec::new() };
    let mut fwd_hints: Vec<FwdSbHint> = Vec::new();
    if has_bra {
        for j in 0..n {
            if is_target[j] {
                target_slot[j] = fwd_hints.len() as u32;
                fwd_hints.push(FwdSbHint::empty());
            }
        }
    }

    // Absolute cycle at which each register / predicate may be read.
    let mut ready = [0u32; 256];
    let mut pready = [0u32; 8];
    // Scoreboards still pending on each register: its result (write) or a read of it.
    let mut pend_w = [0u8; 256];
    let mut pend_r = [0u8; 256];
    // Per-scoreboard 256-bit register masks and ETA tracking (0..4 WR, 4..6 RD).
    let mut sb_regs = [[0u64; 4]; 6];
    let mut sb_hint_active: u8 = 0;
    let mut sb_eta = [0u32; 6];
    let mut sb_min_eta = [u32::MAX; 6];
    let mut sb_last_use = [0u32; 6];
    let mut sb_clock = 0u32;
    // Which instruction last wrote each register / predicate (for long-latency spreads).
    let mut prod = [usize::MAX; 256];
    let mut pprod = [usize::MAX; 8];
    let mut u = Uses::new();
    let mut t = 0u32;
    let mut sim_t = 0u32;
    let mut block_start = 0usize;

    for j in 0..n {
        let prev_uncond_term = j > 0
            && code[j - 1].pred == PT
            && matches!(code[j - 1].op, OpR::Bra { .. } | OpR::Exit | OpR::ExitWith { .. });
        if prev_uncond_term {
            let st = min_stall(&code[j - 1].op);
            code[j - 1].ctl.stall = st;
            code[j - 1].ctl.yield_ = yield_for(st, &code[j - 1].op);
            ready[..max_reg].fill(0);
            pready.fill(0);
            pend_w[..max_reg].fill(0);
            pend_r[..max_reg].fill(0);
            prod[..max_reg].fill(usize::MAX);
            pprod.fill(usize::MAX);
            sb_regs = [[0u64; 4]; 6];
            sb_hint_active = 0;
            sb_eta = [0u32; 6];
            sb_min_eta = [u32::MAX; 6];
            block_start = j;
        }
        if has_bra && is_target[j] {
            block_start = j;
            let h = &fwd_hints[target_slot[j] as usize];
            if h.active != 0 {
                sb_hint_active |= h.active;
                for s in 0..6 {
                    if (h.active & (1u8 << s)) != 0 {
                        sb_eta[s] = sb_eta[s].max(h.eta[s]);
                        sb_min_eta[s] = sb_min_eta[s].min(h.min_eta[s]);
                    }
                }
            }
        }

        fill_uses(&code[j], &mut u);
        let lat = latency(&code[j].op) as u32;
        let var = code[j].op.variable_latency();
        let mut need = if j == 0 || prev_uncond_term { t } else { t + min_stall(&code[j - 1].op) as u32 };
        let mut wait = 0u8;
        if matches!(code[j].op, OpR::CctlIvall | OpR::TtuOpen { .. }) {
            // As ptxas: only once every earlier access has finished. (A session with the
            // cores starts with everything it stores at hand.)
            wait = ALL_SBS;
        }
        for &r in u.reads() {
            let r = r as usize;
            let from = if prod[r] == usize::MAX { Writer::Mma } else { writer(&code[prod[r]].op) };
            need = need.max((ready[r] + MMA_EXTRA as u32).saturating_sub(allowance(from, &code[j].op) as u32));
            wait |= pend_w[r];
        }
        for &r in u.writes() {
            let r = r as usize;
            // A later write must land after the earlier one.
            need = need.max(ready[r].saturating_sub(overwrite_allowance(&code[j]) as u32));
            wait |= pend_w[r] | pend_r[r];
        }
        for &p in u.pred_reads() {
            need = need.max(pready[p as usize]);
        }
        if j > 0 && !prev_uncond_term {
            let st = (need - t).min(15) as u8;
            code[j - 1].ctl.stall = st;
            code[j - 1].ctl.yield_ = yield_for(st, &code[j - 1].op);
            t += st as u32;
            sim_t += st as u32;
            // A wait longer than one stall field (HMMA/IMMA, 24 cycles): stretch the
            // instructions before this one. Only operands still unready after `t` bound
            // the stretch floor so an unrelated ready source cannot block stretching.
            let mut excess = need.saturating_sub(t);
            if excess > 0 {
                let mut floor = block_start;
                for &r in u.reads() {
                    let ru = r as usize;
                    if prod[ru] != usize::MAX {
                        let from = writer(&code[prod[ru]].op);
                        let req = (ready[ru] + MMA_EXTRA as u32).saturating_sub(allowance(from, &code[j].op) as u32);
                        if req > t {
                            floor = floor.max(prod[ru]);
                        }
                    }
                }
                for &r in u.writes() {
                    let ru = r as usize;
                    if prod[ru] != usize::MAX {
                        let req = ready[ru].saturating_sub(overwrite_allowance(&code[j]) as u32);
                        if req > t {
                            floor = floor.max(prod[ru]);
                        }
                    }
                }
                for &p in u.pred_reads() {
                    let pu = p as usize;
                    if pprod[pu] != usize::MAX && pready[pu] > t {
                        floor = floor.max(pprod[pu]);
                    }
                }
                let mut m = j - 1;
                while excess > 0 && m > floor {
                    m -= 1;
                    let add = (15 - code[m].ctl.stall as u32).min(excess);
                    if add == 0 {
                        continue;
                    }
                    code[m].ctl.stall += add as u8;
                    code[m].ctl.yield_ = yield_for(code[m].ctl.stall, &code[m].op);
                    for r in 0..max_reg {
                        if prod[r] != usize::MAX && prod[r] > m {
                            ready[r] += add;
                        }
                    }
                    for p in 0..8 {
                        if pprod[p] != usize::MAX && pprod[p] > m {
                            pready[p] += add;
                        }
                    }
                    t += add;
                    sim_t += add;
                    excess = need.saturating_sub(t);
                }
            }
        }
        // Waiting on a scoreboard waits for everything counted on it (O(popcount)).
        if wait != 0 {
            let mut w = wait;
            while w != 0 {
                let sb = w.trailing_zeros() as usize;
                w &= w - 1;
                let clear_bit = !(1u8 << sb);
                let arr = if sb < 4 { &mut pend_w } else { &mut pend_r };
                for word_idx in 0..4 {
                    let mut bits = sb_regs[sb][word_idx];
                    if bits != 0 {
                        sb_regs[sb][word_idx] = 0;
                        let base = word_idx * 64;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            arr[base + tz] &= clear_bit;
                        }
                    }
                }
                sim_t = sim_t.max(sb_eta[sb]);
                sb_eta[sb] = 0;
                sb_min_eta[sb] = u32::MAX;
                sb_hint_active &= clear_bit;
            }
        }
        let mut c = Ctl { stall: 0, yield_: false, wr: 7, rd: 7, wait, reuse: 0 };
        if var {
            if !u.writes.is_empty() {
                let op_lat = sb_op_latency(&code[j].op);
                let my_eta = sim_t.saturating_add(op_lat);
                const WR_LONG: [u8; 3] = [0, 1, 2];
                const WR_SHORT_PREF: [u8; 4] = [3, 0, 1, 2];
                let pool: &[u8] = if has_long_var && j < last_short_var_pc {
                    if op_lat >= 100 {
                        &WR_LONG
                    } else if !sb_is_active(&sb_regs, sb_hint_active, 3) {
                        &WR_SBS[3..4]
                    } else {
                        &WR_SHORT_PREF
                    }
                } else {
                    &WR_SBS
                };
                c.wr = pick_scoreboard(
                    pool,
                    &sb_regs,
                    sb_hint_active,
                    &sb_eta,
                    &sb_min_eta,
                    &sb_last_use,
                    sim_t,
                    my_eta,
                );
                let s = c.wr as usize;
                sb_clock += 1;
                sb_last_use[s] = sb_clock;
                sb_eta[s] = sb_eta[s].max(my_eta);
                sb_min_eta[s] = sb_min_eta[s].min(my_eta);
                let bit = 1u8 << c.wr;
                for &r in u.writes() {
                    let ru = r as usize;
                    pend_w[ru] |= bit;
                    sb_regs[s][ru >> 6] |= 1u64 << (ru & 63);
                    ready[ru] = t;
                }
            }
            if !u.reads.is_empty() {
                let my_rd_eta = sim_t.saturating_add(READ_BARRIER_LAT);
                c.rd = pick_scoreboard(
                    &RD_SBS,
                    &sb_regs,
                    sb_hint_active,
                    &sb_eta,
                    &sb_min_eta,
                    &sb_last_use,
                    sim_t,
                    my_rd_eta,
                );
                let s = c.rd as usize;
                sb_clock += 1;
                sb_last_use[s] = sb_clock;
                sb_eta[s] = sb_eta[s].max(my_rd_eta);
                sb_min_eta[s] = sb_min_eta[s].min(my_rd_eta);
                let bit = 1u8 << c.rd;
                for &r in u.reads() {
                    let ru = r as usize;
                    pend_r[ru] |= bit;
                    sb_regs[s][ru >> 6] |= 1u64 << (ru & 63);
                }
            }
        } else {
            for &r in u.writes() {
                ready[r as usize] = t + lat;
            }
        }
        for &r in u.writes() {
            prod[r as usize] = j;
        }
        for &p in u.pred_writes() {
            pready[p as usize] = t + PRED_LATENCY as u32;
            pprod[p as usize] = j;
        }
        code[j].ctl = c;

        // Propagate live scoreboard hints to forward branch targets.
        if let OpR::Bra { rel } = code[j].op {
            let to = j as i64 + 1 + rel / 16;
            if to > j as i64 && (to as usize) < n && target_slot[to as usize] != u32::MAX {
                let h = &mut fwd_hints[target_slot[to as usize] as usize];
                for s in 0..6 {
                    if sb_is_active(&sb_regs, sb_hint_active, s) {
                        h.active |= 1u8 << s;
                        h.eta[s] = h.eta[s].max(sb_eta[s]);
                        h.min_eta[s] = h.min_eta[s].min(sb_min_eta[s]);
                    }
                }
            }
        }
    }
    if let Some(last) = code.last_mut() {
        last.ctl.stall = min_stall(&last.op);
        last.ctl.yield_ = yield_for(last.ctl.stall, &last.op);
    }
    if has_bra {
        cfg_finalize(&mut code, &is_target, max_reg);
    }
    code
}

/// Computes the fixed-latency cycle deficit (`early`) of `instr` under incoming `s`.
#[inline]
fn fixed_deficit(instr: &Instr, u: &Uses, s: &State) -> u8 {
    let mut early = 0u8;
    for &r in u.reads() {
        let e = s.rem[r as usize].saturating_sub(allowance(s.from[r as usize], &instr.op));
        if e > early {
            early = e;
        }
    }
    for &p in u.pred_reads() {
        let e = s.prem[p as usize];
        if e > early {
            early = e;
        }
    }
    let ow = MMA_EXTRA + overwrite_allowance(instr);
    for &r in u.writes() {
        let e = s.rem[r as usize].saturating_sub(ow);
        if e > early {
            early = e;
        }
    }
    early
}

/// Computes the exact CFG predecessors of each instruction in `code`.
fn build_cfg_preds(code: &[Instr]) -> (Vec<u32>, Vec<u32>) {
    let n = code.len();
    let mut deg = vec![0u32; n];
    for (j, i) in code.iter().enumerate() {
        match i.op {
            OpR::Exit | OpR::ExitWith { .. } if i.pred == PT => {}
            OpR::Bra { rel } => {
                let to = j as i64 + 1 + rel / 16;
                if to >= 0 && (to as usize) < n {
                    deg[to as usize] += 1;
                }
                if i.pred != PT && j + 1 < n {
                    deg[j + 1] += 1;
                }
            }
            _ => {
                if j + 1 < n {
                    deg[j + 1] += 1;
                }
            }
        }
    }
    let mut off = vec![0u32; n + 1];
    for k in 0..n {
        off[k + 1] = off[k] + deg[k];
    }
    let mut data = vec![0u32; off[n] as usize];
    let mut cur = off[..n].to_vec();
    for (j, i) in code.iter().enumerate() {
        let ju = j as u32;
        match i.op {
            OpR::Exit | OpR::ExitWith { .. } if i.pred == PT => {}
            OpR::Bra { rel } => {
                let to = j as i64 + 1 + rel / 16;
                if to >= 0 && (to as usize) < n {
                    let tu = to as usize;
                    let pos = cur[tu] as usize;
                    cur[tu] += 1;
                    data[pos] = ju;
                }
                if i.pred != PT && j + 1 < n {
                    let pos = cur[j + 1] as usize;
                    cur[j + 1] += 1;
                    data[pos] = ju;
                }
            }
            _ => {
                if j + 1 < n {
                    let pos = cur[j + 1] as usize;
                    cur[j + 1] += 1;
                    data[pos] = ju;
                }
            }
        }
    }
    (off, data)
}

/// Phase 2 of [`schedule`]: exact CFG dataflow fixpoint matching [`verify`].
/// Only allocates persistent `State` entries at block headers (`j == 0 || is_target[j]`),
/// stepping straight-line runs in-place on the stack.
fn cfg_finalize(code: &mut [Instr], is_target: &[bool], max_reg: usize) {
    const NO_SLOT: u32 = u32::MAX;
    let n = code.len();
    let (pred_off, pred_data) = build_cfg_preds(code);

    let mut hdr_slot = vec![NO_SLOT; n];
    let mut num_hdrs = 0usize;
    for j in 0..n {
        if j == 0 || is_target[j] {
            hdr_slot[j] = num_hdrs as u32;
            num_hdrs += 1;
        }
    }

    let mut hdr_into: Vec<Option<Box<State>>> = (0..num_hdrs).map(|_| None).collect();
    let mut work: Vec<usize> = Vec::with_capacity(num_hdrs);
    let mut in_work = vec![false; num_hdrs];
    let mut reachable = vec![false; n];
    let mut edge_inc = vec![0u8; n];
    let mut join_def = vec![0u8; n];
    let mut stretch_stack: Vec<(usize, u8)> = Vec::new();
    let mut stretch_seen = vec![0u32; n];
    let mut stretch_epoch = 0u32;
    let mut u_cur = Uses::new();
    let mut u_nxt = Uses::new();

    for _iter in 0..64 {
        for slot in &mut hdr_into {
            *slot = None;
        }
        in_work.fill(false);
        reachable.fill(false);
        edge_inc.fill(0);
        join_def.fill(0);
        work.clear();

        hdr_into[0] = Some(Box::new(State::empty()));
        work.push(0);
        in_work[0] = true;

        let mut wait_changed = false;
        let mut any_stall = false;

        while let Some(start) = work.pop() {
            let h = hdr_slot[start] as usize;
            in_work[h] = false;
            let mut s = *hdr_into[h].as_ref().unwrap().as_ref();
            let mut j = start;

            loop {
                reachable[j] = true;
                fill_uses(&code[j], &mut u_cur);

                // Required wait bits at `j` under incoming state `s`.
                let mut need_wait = 0u8;
                if matches!(code[j].op, OpR::CctlIvall | OpR::TtuOpen { .. }) {
                    need_wait = ALL_SBS;
                }
                for &r in u_cur.reads() {
                    need_wait |= s.pend_w[r as usize];
                }
                for &r in u_cur.writes() {
                    let ru = r as usize;
                    need_wait |= s.pend_w[ru] | s.pend_r[ru];
                }
                if !matches!(code[j].op, OpR::TtuSt { .. } | OpR::TtuGo | OpR::TtuLd { .. })
                    && (need_wait & !code[j].ctl.wait) != 0
                {
                    code[j].ctl.wait |= need_wait;
                    wait_changed = true;
                }

                let c = code[j].ctl;
                if c.wait != 0 {
                    let keep = !c.wait;
                    for k in 0..max_reg {
                        s.pend_w[k] &= keep;
                        s.pend_r[k] &= keep;
                    }
                }

                let jd = fixed_deficit(&code[j], &u_cur, &s);
                if jd > join_def[j] {
                    join_def[j] = jd;
                    any_stall = true;
                }

                let i = &code[j];
                let var = i.op.variable_latency();
                let lat = latency(&i.op);
                if var {
                    if c.wr < 6 {
                        for &r in u_cur.writes() {
                            let ru = r as usize;
                            s.pend_w[ru] |= 1 << c.wr;
                            s.rem[ru] = 0;
                            s.from[ru] = Writer::Other;
                        }
                    }
                    if c.rd < 6 {
                        for &r in u_cur.reads() {
                            s.pend_r[r as usize] |= 1 << c.rd;
                        }
                    }
                } else {
                    let w_kind = writer(&i.op);
                    let rem_v = lat + MMA_EXTRA;
                    for &r in u_cur.writes() {
                        let ru = r as usize;
                        s.rem[ru] = rem_v;
                        s.from[ru] = w_kind;
                    }
                }
                for &p in u_cur.pred_writes() {
                    s.prem[p as usize] = PRED_LATENCY;
                }
                if c.stall > 0 {
                    for k in 0..max_reg {
                        s.rem[k] = s.rem[k].saturating_sub(c.stall);
                    }
                    for p in 0..8 {
                        s.prem[p] = s.prem[p].saturating_sub(c.stall);
                    }
                }

                let fallthrough = match i.op {
                    OpR::Exit | OpR::ExitWith { .. } if i.pred == PT => None,
                    OpR::Bra { rel } => {
                        let to = j as i64 + 1 + rel / 16;
                        if to >= 0 && (to as usize) < n {
                            let k = to as usize;
                            fill_uses(&code[k], &mut u_nxt);
                            let ed = fixed_deficit(&code[k], &u_nxt, &s);
                            if ed > edge_inc[j] {
                                edge_inc[j] = ed;
                                any_stall = true;
                            }
                            let kh = hdr_slot[k] as usize;
                            match &mut hdr_into[kh] {
                                Some(old) => {
                                    if old.join(&s, max_reg) && !in_work[kh] {
                                        in_work[kh] = true;
                                        work.push(k);
                                    }
                                }
                                slot => {
                                    *slot = Some(Box::new(s));
                                    if !in_work[kh] {
                                        in_work[kh] = true;
                                        work.push(k);
                                    }
                                }
                            }
                        }
                        if i.pred != PT { Some(j + 1) } else { None }
                    }
                    _ => Some(j + 1),
                };

                let Some(k) = fallthrough else {
                    break;
                };
                if k >= n {
                    break;
                }
                fill_uses(&code[k], &mut u_nxt);
                let ed = fixed_deficit(&code[k], &u_nxt, &s);
                if ed > edge_inc[j] {
                    edge_inc[j] = ed;
                    any_stall = true;
                }
                let kh = hdr_slot[k];
                if kh != NO_SLOT {
                    let khu = kh as usize;
                    match &mut hdr_into[khu] {
                        Some(old) => {
                            if old.join(&s, max_reg) && !in_work[khu] {
                                in_work[khu] = true;
                                work.push(k);
                            }
                        }
                        slot => {
                            *slot = Some(Box::new(s));
                            if !in_work[khu] {
                                in_work[khu] = true;
                                work.push(k);
                            }
                        }
                    }
                    break;
                }
                j = k;
            }
        }

        if !wait_changed && !any_stall {
            break;
        }

        // Walks CFG predecessors backwards from `start_p`, distributing `need` stall cycles
        // across unsaturated predecessors (needed for 24-cycle HMMA/IMMA crossing branches
        // and Writer-downgrade joins when an immediate predecessor is already at stall 15).
        let mut stretch_from = |start_p: usize, need: u8, code: &mut [Instr]| -> bool {
            let mut did = false;
            stretch_epoch += 1;
            stretch_stack.clear();
            stretch_stack.push((start_p, need));
            while let Some((cur, rem)) = stretch_stack.pop() {
                if rem == 0 || stretch_seen[cur] == stretch_epoch {
                    continue;
                }
                stretch_seen[cur] = stretch_epoch;
                let cap = 15u8.saturating_sub(code[cur].ctl.stall);
                let add = cap.min(rem);
                if add > 0 {
                    code[cur].ctl.stall += add;
                    code[cur].ctl.yield_ = yield_for(code[cur].ctl.stall, &code[cur].op);
                    did = true;
                }
                let left = rem - add;
                if left > 0 {
                    let s = pred_off[cur] as usize;
                    let e = pred_off[cur + 1] as usize;
                    for &pp in &pred_data[s..e] {
                        let ppu = pp as usize;
                        if reachable[ppu] {
                            stretch_stack.push((ppu, left));
                        }
                    }
                }
            }
            did
        };

        // Apply stall increases on offending edges first.
        let mut applied = false;
        for p in 0..n {
            let need = edge_inc[p];
            if need != 0 && stretch_from(p, need, code) {
                applied = true;
            }
        }

        // Handle join-only deficits (e.g. Writer::Mma + Writer::Other or Fp32 + Other
        // downgrading allowance at a merge), walking past any saturated predecessors.
        if !applied && any_stall {
            for k in 0..n {
                let need = join_def[k];
                if need == 0 {
                    continue;
                }
                let s = pred_off[k] as usize;
                let e = pred_off[k + 1] as usize;
                for &pp in &pred_data[s..e] {
                    let ppu = pp as usize;
                    if reachable[ppu] {
                        let _ = stretch_from(ppu, need, code);
                    }
                }
            }
        }
    }
}

/// What is outstanding on one path into an instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    /// Cycles until each register / predicate is ready (registers: for any reader).
    rem: [u8; 256],
    from: [Writer; 256],
    prem: [u8; 8],
    pend_w: [u8; 256],
    pend_r: [u8; 256],
}

impl State {
    #[inline]
    fn empty() -> Self {
        Self {
            rem: [0; 256],
            from: [Writer::Other; 256],
            prem: [0; 8],
            pend_w: [0; 256],
            pend_r: [0; 256],
        }
    }

    #[inline]
    fn join(&mut self, o: &State, max_reg: usize) -> bool {
        let mut changed = false;
        for k in 0..max_reg {
            let r = self.rem[k].max(o.rem[k]);
            if r != self.rem[k] {
                self.rem[k] = r;
                changed = true;
            }
            if self.from[k] != o.from[k] && self.from[k] != Writer::Other {
                self.from[k] = Writer::Other;
                changed = true;
            }
            let pw = self.pend_w[k] | o.pend_w[k];
            if pw != self.pend_w[k] {
                self.pend_w[k] = pw;
                changed = true;
            }
            let pr = self.pend_r[k] | o.pend_r[k];
            if pr != self.pend_r[k] {
                self.pend_r[k] = pr;
                changed = true;
            }
        }
        for k in 0..8 {
            let p = self.prem[k].max(o.prem[k]);
            if p != self.prem[k] {
                self.prem[k] = p;
                changed = true;
            }
        }
        changed
    }
}

/// Proves the control bits safe on every path: no register or predicate read before
/// its latency or scoreboard allows, no write that could land before an earlier one or
/// clobber a source a late op has yet to read. Code after the final EXIT is padding.
pub fn verify(code: &[Instr]) -> Result<(), String> {
    const NO_SLOT: u32 = u32::MAX;
    let n = code.len();
    if n == 0 {
        return Ok(());
    }
    let max_reg = max_reg_bound(code);
    let is_target = target_mask(code);
    let mut hdr_slot = vec![NO_SLOT; n];
    let mut num_hdrs = 0usize;
    for j in 0..n {
        if j == 0 || is_target[j] {
            hdr_slot[j] = num_hdrs as u32;
            num_hdrs += 1;
        }
    }

    let mut hdr_into: Vec<Option<Box<State>>> = (0..num_hdrs).map(|_| None).collect();
    hdr_into[0] = Some(Box::new(State::empty()));
    let mut work: Vec<usize> = Vec::with_capacity(num_hdrs);
    let mut in_work = vec![false; num_hdrs];
    work.push(0);
    in_work[0] = true;
    let mut u = Uses::new();

    while let Some(start) = work.pop() {
        let h = hdr_slot[start] as usize;
        in_work[h] = false;
        let mut s = *hdr_into[h].as_ref().unwrap().as_ref();
        let mut j = start;

        loop {
            let i = &code[j];
            fill_uses(i, &mut u);
            let c = i.ctl;
            let at = |what: &str| format!("{j:#06x}: {what} ({:?})", i.op);
            if c.wait != 0 && matches!(i.op, OpR::TtuSt { .. } | OpR::TtuGo | OpR::TtuLd { .. }) {
                // nvdisasm refuses it.
                return Err(at("waits inside a session with the ray tracing cores"));
            }
            if c.wait != 0 {
                let keep = !c.wait;
                for k in 0..max_reg {
                    s.pend_w[k] &= keep;
                    s.pend_r[k] &= keep;
                }
            }
            for &r in u.reads() {
                let early = s.rem[r as usize].saturating_sub(allowance(s.from[r as usize], &i.op));
                if early > 0 {
                    return Err(at(&format!("reads R{r} {early} cycles early")));
                }
                if s.pend_w[r as usize] != 0 {
                    return Err(at(&format!("reads R{r} without waiting on its scoreboard")));
                }
            }
            for &p in u.pred_reads() {
                if s.prem[p as usize] > 0 {
                    return Err(at(&format!("reads P{p} {} cycles early", s.prem[p as usize])));
                }
            }
            let var = i.op.variable_latency();
            let lat = latency(&i.op);
            let ow = MMA_EXTRA + overwrite_allowance(i);
            for &r in u.writes() {
                let r = r as usize;
                if s.pend_w[r] != 0 || s.pend_r[r] != 0 {
                    return Err(at(&format!("overwrites R{r} while a late op still owns it")));
                }
                if s.rem[r] > ow {
                    return Err(at(&format!("write to R{r} could land before the earlier one")));
                }
            }
            if var {
                if c.wr >= 6 && !u.writes.is_empty() {
                    return Err(at("late result without a write scoreboard"));
                }
                if c.stall < 2 {
                    return Err(at("sets a scoreboard with stall < 2"));
                }
                if c.wr < 6 {
                    for &r in u.writes() {
                        let ru = r as usize;
                        s.pend_w[ru] |= 1 << c.wr;
                        s.rem[ru] = 0;
                        s.from[ru] = Writer::Other;
                    }
                }
                if c.rd < 6 {
                    for &r in u.reads() {
                        s.pend_r[r as usize] |= 1 << c.rd;
                    }
                }
            } else {
                let w_kind = writer(&i.op);
                let rem_v = lat + MMA_EXTRA;
                for &r in u.writes() {
                    let ru = r as usize;
                    s.rem[ru] = rem_v;
                    s.from[ru] = w_kind;
                }
            }
            for &p in u.pred_writes() {
                s.prem[p as usize] = PRED_LATENCY;
            }
            if c.stall > 0 {
                for k in 0..max_reg {
                    s.rem[k] = s.rem[k].saturating_sub(c.stall);
                }
                for p in 0..8 {
                    s.prem[p] = s.prem[p].saturating_sub(c.stall);
                }
            }

            let fallthrough = match i.op {
                OpR::Exit | OpR::ExitWith { .. } if i.pred == PT => None,
                OpR::Bra { rel } => {
                    let to = j as i64 + 1 + rel / 16;
                    if to < 0 || (to as usize) >= n {
                        return Err(at("falls off the end"));
                    }
                    let k = to as usize;
                    let kh = hdr_slot[k] as usize;
                    match &mut hdr_into[kh] {
                        Some(old) => {
                            if old.join(&s, max_reg) && !in_work[kh] {
                                in_work[kh] = true;
                                work.push(k);
                            }
                        }
                        slot => {
                            *slot = Some(Box::new(s));
                            if !in_work[kh] {
                                in_work[kh] = true;
                                work.push(k);
                            }
                        }
                    }
                    if i.pred != PT { Some(j + 1) } else { None }
                }
                _ => Some(j + 1),
            };

            let Some(k) = fallthrough else {
                break;
            };
            if k >= n {
                return Err(at("falls off the end"));
            }
            let kh = hdr_slot[k];
            if kh != NO_SLOT {
                let khu = kh as usize;
                match &mut hdr_into[khu] {
                    Some(old) => {
                        if old.join(&s, max_reg) && !in_work[khu] {
                            in_work[khu] = true;
                            work.push(k);
                        }
                    }
                    slot => {
                        *slot = Some(Box::new(s));
                        if !in_work[khu] {
                            in_work[khu] = true;
                            work.push(k);
                        }
                    }
                }
                break;
            }
            j = k;
        }
    }
    Ok(())
}

/// Cycles a load from global memory is taken to need unless a [`Tuning`](crate::Tuning)
/// says otherwise.
pub const LOAD_LATENCY: u32 = 300;

/// Expected cycles until a result can be used, for ordering only (the stalls and
/// scoreboards [`schedule`] sets are what make the code correct).
fn expected_latency<R: Copy>(op: &OpR<R>, load: u32) -> u32 {
    match op {
        OpR::Ldg { .. } | OpR::Atomg { .. } | OpR::AtomgCas { .. } | OpR::Tex { .. } | OpR::Suld { .. } | OpR::Suatom { .. } => load,
        OpR::Ldl { .. } => 100,
        OpR::Atoms { .. } | OpR::AtomsCas { .. } => 30,
        OpR::Lds { .. } | OpR::ShflBfly { .. } | OpR::Shfl { .. } => 30,
        OpR::Hmma16816 { .. } | OpR::Imma16832 { .. } => 24,
        o if o.variable_latency() => 20,
        OpR::Fadd { .. } | OpR::Fmul { .. } | OpR::Ffma { .. } | OpR::Fswzadd { .. } => 4,
        // HADD2.F32 / F2FP.F16.F32: ptxas leaves 6 cycles before the first use.
        OpR::ImadWide { .. }
        | OpR::ImadWideCb { .. }
        | OpR::ImadHi { .. }
        | OpR::Hadd2F32 { .. }
        | OpR::F2fpF16 { .. } => 6,
        _ => 5,
    }
}

/// Instructions that stay where they are: control flow, convergence and barriers.
fn pinned(i: &Instr) -> bool {
    pinned_op(&i.op)
}

/// Control flow, convergence and barriers never move.
pub fn pinned_op<R>(op: &OpR<R>) -> bool {
    matches!(
        op,
        OpR::Bra { .. } | OpR::Exit | OpR::ExitWith { .. } | OpR::Kil | OpR::MovOut { .. } | OpR::Bssy { .. } | OpR::Bsync { .. } | OpR::Break { .. } | OpR::BarSync
            | OpR::Trace { .. } | OpR::TtuOpen { .. } | OpR::TtuFuse { .. } | OpR::TtuSt { .. } | OpR::TtuGo | OpR::TtuLd { .. }
    ) || is_fence(op)
}

/// Global (0), shared (1), local (2), or vertex-attribute output (3) memory, and whether
/// the op writes it.
fn memory<R>(op: &OpR<R>) -> Option<(u8, bool)> {
    match op {
        OpR::Ldg { .. } => Some((0, false)),
        OpR::Stg { .. } => Some((0, true)),
        OpR::Lds { .. } => Some((1, false)),
        OpR::Sts { .. } => Some((1, true)),
        OpR::Atomg { .. } | OpR::AtomgCas { .. } | OpR::Red { .. } => Some((0, true)),
        OpR::Atoms { .. } | OpR::AtomsCas { .. } => Some((1, true)),
        OpR::Ldl { .. } => Some((2, false)),
        OpR::Stl { .. } => Some((2, true)),
        // Image texels may also be a buffer's bytes: one order for all of global memory.
        OpR::Tex { .. } | OpR::Suld { .. } => Some((0, false)),
        OpR::Sust { .. } | OpR::Suatom { .. } => Some((0, true)),
        OpR::Ast { .. } => Some((3, true)),
        _ => None,
    }
}

/// List scheduling inside each basic block: instructions move earlier when their
/// inputs are ready, longest remaining path first, so independent work fills the
/// cycles a dependent chain would stall. Register, predicate and memory order is kept
/// (physical registers, after allocation). Block boundaries and branches stay put, so
/// branch offsets do not change.
pub fn reorder(code: Vec<Instr>, load_latency: u32) -> Vec<Instr> {
    let is_target = target_mask(&code);
    let mut out = Vec::with_capacity(code.len());
    let mut start = 0;
    while start < code.len() {
        if pinned(&code[start]) {
            out.push(code[start]);
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < code.len() && !pinned(&code[end]) && !is_target[end] {
            end += 1;
        }
        out.extend(reorder_block(&code[start..end], load_latency));
        start = end;
    }
    out
}

/// Exact Ampere SM86 physical-register basic-block list scheduler.
///
/// Builds the dependence DAG directly on physical `u8` registers (`0..255`) and
/// predicates (`0..7`) with zero `KeyInterner`/`Node` heap overhead, modeling:
/// - Exact cross-pipe fixed RAW latencies (`latency + MMA_EXTRA - allowance`)
/// - Exact WAW latencies (`overwrite_allowance`, variable-latency write-barrier WAW)
/// - Read-barrier WAR latency (`READ_BARRIER_LAT = 10` after variable-latency readers)
/// - Per-instruction `min_stall` issue advance (`2` for variable-latency ops)
fn reorder_block(b: &[Instr], load_latency: u32) -> Vec<Instr> {
    const NONE: u32 = u32::MAX;
    let n = b.len();
    if n < 2 {
        return b.to_vec();
    }

    let mut reg_last_w = [NONE; 256];
    let mut reg_read_head = [NONE; 256];
    let mut reg_read_pool: Vec<(u32, u32)> = Vec::with_capacity(n.saturating_mul(2));

    let mut pred_last_w = [NONE; 8];
    let mut pred_read_head = [NONE; 8];
    let mut pred_read_pool: Vec<(u32, u32)> = Vec::with_capacity(n);

    // 4 memory spaces: 0 global/image, 1 shared, 2 local, 3 vertex AST.
    let mut mem_last_w = [NONE; 4];
    let mut mem_read_head = [NONE; 4];
    let mut mem_read_pool: Vec<(u32, u32)> = Vec::new();

    let mut pred_stamp = vec![0u32; n];
    let mut pred_lat = vec![0u32; n];
    let mut pred_list: Vec<u32> = Vec::with_capacity(16);

    let mut out_deg = vec![0u32; n];
    let mut preds = vec![0u32; n];
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(n.saturating_mul(3));

    let mut u = Uses::new();
    let raw_reg_lat = |i_idx: usize, j_idx: usize| -> u32 {
        let src = &b[i_idx].op;
        if src.variable_latency() {
            expected_latency(src, load_latency)
        } else {
            (latency(src) + MMA_EXTRA).saturating_sub(allowance(writer(src), &b[j_idx].op)) as u32
        }
    };

    for j in 0..n {
        fill_uses(&b[j], &mut u);
        let stamp = j as u32 + 1;
        let j_pred = b[j].pred != PT;

        let mut add_pred = |i_u32: u32, lat: u32| {
            let i = i_u32 as usize;
            if pred_stamp[i] != stamp {
                pred_stamp[i] = stamp;
                pred_lat[i] = lat;
                pred_list.push(i_u32);
            } else if lat > pred_lat[i] {
                pred_lat[i] = lat;
            }
        };

        // 1. Register RAW
        for &r in u.reads() {
            let w = reg_last_w[r as usize];
            if w != NONE {
                add_pred(w, raw_reg_lat(w as usize, j));
            }
        }
        // 2. Register WAR + WAW + predicated partial-write RAW
        for &r in u.writes() {
            let ru = r as usize;
            let mut cur = reg_read_head[ru];
            while cur != NONE {
                let (rd, nxt) = reg_read_pool[cur as usize];
                let rdu = rd as usize;
                let war_lat = if b[rdu].op.variable_latency() { READ_BARRIER_LAT } else { 1 };
                add_pred(rd, war_lat);
                cur = nxt;
            }
            let w = reg_last_w[ru];
            if w != NONE {
                let wu = w as usize;
                let waw_lat = if j_pred {
                    raw_reg_lat(wu, j)
                } else if b[wu].op.variable_latency() {
                    expected_latency(&b[wu].op, load_latency)
                } else {
                    latency(&b[wu].op).saturating_sub(overwrite_allowance(&b[j])).max(1) as u32
                };
                add_pred(w, waw_lat);
            }
        }
        // 3. Predicate RAW
        for &p in u.pred_reads() {
            let w = pred_last_w[p as usize];
            if w != NONE {
                add_pred(w, PRED_LATENCY as u32);
            }
        }
        // 4. Predicate WAR + WAW
        for &p in u.pred_writes() {
            let pu = p as usize;
            let mut cur = pred_read_head[pu];
            while cur != NONE {
                let (rd, nxt) = pred_read_pool[cur as usize];
                add_pred(rd, 1);
                cur = nxt;
            }
            let w = pred_last_w[pu];
            if w != NONE {
                let pw_lat = if j_pred { PRED_LATENCY as u32 } else { 1 };
                add_pred(w, pw_lat);
            }
        }
        // 5. Memory ordering per address space
        if let Some((sp, is_w)) = memory(&b[j].op) {
            let spu = sp as usize;
            let lw = mem_last_w[spu];
            if lw != NONE {
                add_pred(lw, min_stall(&b[lw as usize].op) as u32);
            }
            if is_w {
                let mut cur = mem_read_head[spu];
                while cur != NONE {
                    let (rd, nxt) = mem_read_pool[cur as usize];
                    add_pred(rd, min_stall(&b[rd as usize].op) as u32);
                    cur = nxt;
                }
                mem_last_w[spu] = j as u32;
                mem_read_head[spu] = NONE;
            } else {
                let h = mem_read_head[spu];
                let idx = mem_read_pool.len() as u32;
                mem_read_pool.push((j as u32, h));
                mem_read_head[spu] = idx;
            }
        }

        // 6. Emit deduplicated edges
        preds[j] = pred_list.len() as u32;
        for &i_u32 in &pred_list {
            let i = i_u32 as usize;
            edges.push((i_u32, j as u32, pred_lat[i]));
            out_deg[i] += 1;
        }
        pred_list.clear();

        // 7. Update last_readers / last_writer (writes override reads on the same resource)
        let j_u32 = j as u32;
        for &r in u.reads() {
            let ru = r as usize;
            let h = reg_read_head[ru];
            if h == NONE || reg_read_pool[h as usize].0 != j_u32 {
                let idx = reg_read_pool.len() as u32;
                reg_read_pool.push((j_u32, h));
                reg_read_head[ru] = idx;
            }
        }
        for &r in u.writes() {
            let ru = r as usize;
            reg_last_w[ru] = j_u32;
            reg_read_head[ru] = NONE;
        }
        for &p in u.pred_reads() {
            let pu = p as usize;
            let h = pred_read_head[pu];
            if h == NONE || pred_read_pool[h as usize].0 != j_u32 {
                let idx = pred_read_pool.len() as u32;
                pred_read_pool.push((j_u32, h));
                pred_read_head[pu] = idx;
            }
        }
        for &p in u.pred_writes() {
            let pu = p as usize;
            pred_last_w[pu] = j_u32;
            pred_read_head[pu] = NONE;
        }
    }

    // Scatter into flat CSR.
    let mut succ_off = vec![0u32; n + 1];
    for i in 0..n {
        succ_off[i + 1] = succ_off[i] + out_deg[i];
    }
    let total_e = succ_off[n] as usize;
    let mut succ_to = vec![0u32; total_e];
    let mut succ_lat = vec![0u32; total_e];
    let mut cursor = succ_off[..n].to_vec();
    for &(src, dst, lat) in &edges {
        let pos = cursor[src as usize] as usize;
        cursor[src as usize] += 1;
        succ_to[pos] = dst;
        succ_lat[pos] = lat;
    }

    // Critical-path height weighted by exact edge latencies and issue slots.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let s = succ_off[i] as usize;
        let e = succ_off[i + 1] as usize;
        let mut best = 0u32;
        for k in s..e {
            let h = succ_lat[k] + height[succ_to[k] as usize];
            if h > best {
                best = h;
            }
        }
        height[i] = best + min_stall(&b[i].op) as u32;
    }

    // Two-heap latency-hiding list scheduler with exact `min_stall` issue advance.
    let mut earliest = vec![0u32; n];
    let mut out = Vec::with_capacity(n);
    let mut avail: BinaryHeap<(u32, Reverse<u32>)> = BinaryHeap::with_capacity(n);
    let mut pending: BinaryHeap<Reverse<(u32, Reverse<u32>, u32)>> = BinaryHeap::new();

    for i in 0..n {
        if preds[i] == 0 {
            avail.push((height[i], Reverse(i as u32)));
        }
    }

    let mut t = 0u32;
    while out.len() < n {
        while let Some(&Reverse((e, _, idx))) = pending.peek() {
            if e <= t {
                pending.pop();
                avail.push((height[idx as usize], Reverse(idx)));
            } else {
                break;
            }
        }
        let pick = if let Some((_, Reverse(idx))) = avail.pop() {
            idx as usize
        } else {
            let Reverse((_, _, idx)) = pending.pop().unwrap();
            idx as usize
        };
        let issue = t.max(earliest[pick]);
        t = issue + min_stall(&b[pick].op) as u32;
        out.push(b[pick]);

        let s = succ_off[pick] as usize;
        let e = succ_off[pick + 1] as usize;
        for k in s..e {
            let j = succ_to[k] as usize;
            let next_e = issue + succ_lat[k];
            if next_e > earliest[j] {
                earliest[j] = next_e;
            }
            preds[j] -= 1;
            if preds[j] == 0 {
                if earliest[j] <= t {
                    avail.push((height[j], Reverse(j as u32)));
                } else {
                    pending.push(Reverse((earliest[j], Reverse(height[j]), j as u32)));
                }
            }
        }
    }
    out
}

/// One instruction as the list scheduler sees it: registers and predicates by any
/// name (physical, or virtual before allocation).
pub struct Node {
    pub reads: Vec<u64>,
    pub writes: Vec<u64>,
    pub pred_reads: Vec<u64>,
    pub pred_writes: Vec<u64>,
    pub predicated: bool,
    pub mem: Option<(u8, bool)>,
    pub lat: u32,
}

impl Node {
    pub fn new<R: Copy>(op: &OpR<R>, load_latency: u32) -> Node {
        Node { reads: Vec::new(), writes: Vec::new(), pred_reads: Vec::new(), pred_writes: Vec::new(), predicated: false, mem: memory(op), lat: expected_latency(op, load_latency) }
    }
}

/// Ampere QMD register count for `high` registers (`R0..R(high-1)` used). Like ptxas
/// (its "Used N registers" is highest `Rn + 3` on sm_70+: `-maxrregcount 48` gives
/// `R45` at most), the count names two registers past the last one used; Ampere
/// allocates in steps of 8, between 16 and 255.
pub(crate) fn reg_count_for_high(high: usize) -> u32 {
    (((high as u32).max(1) + 2 + 7) & !7).clamp(16, 255)
}

/// Computes the Ampere QMD register count directly from emitted instructions so no
/// emitter can drift out of sync with the hardware `+2` padding invariant.
pub fn reg_count(code: &[Instr]) -> u32 {
    let mut high = 0usize;
    for i in code {
        i.op.regs(&mut |r, _, w| {
            if r != RZ {
                high = high.max(r as usize + w as usize);
            }
        });
    }
    reg_count_for_high(high)
}

const EMPTY_ID: u32 = u32::MAX;

/// Flat open-addressed hash table mapping arbitrary `u64` register/predicate keys
/// to dense `0..len` `u32` ids. Uses `EMPTY_ID` as the empty sentinel so every
/// `u64` value (including `0` and `u64::MAX`) is valid.
struct KeyInterner {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    len: u32,
}

impl KeyInterner {
    fn with_capacity(expected: usize) -> Self {
        let cap = expected.saturating_mul(2).next_power_of_two().max(16);
        Self {
            keys: vec![0u64; cap],
            vals: vec![EMPTY_ID; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    #[inline]
    fn hash(k: u64) -> usize {
        let mut x = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x ^ (x >> 27)) as usize
    }

    fn grow(&mut self) {
        let new_cap = self.vals.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u64; new_cap];
        let mut new_vals = vec![EMPTY_ID; new_cap];
        for (&k, &v) in self.keys.iter().zip(&self.vals) {
            if v != EMPTY_ID {
                let mut idx = Self::hash(k) & new_mask;
                while new_vals[idx] != EMPTY_ID {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = v;
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    fn intern(&mut self, k: u64) -> u32 {
        if (self.len as usize + 1) * 2 > self.vals.len() {
            self.grow();
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let v = self.vals[idx];
            if v == EMPTY_ID {
                let id = self.len;
                self.len += 1;
                self.keys[idx] = k;
                self.vals[idx] = id;
                return id;
            }
            if self.keys[idx] == k {
                return v;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }
}

/// Dense-id CSR representation of a basic block's register and predicate operands.
struct InternedBlock {
    num_r: usize,
    num_p: usize,
    r_reads_off: Vec<u32>,
    r_reads: Vec<u32>,
    r_writes_off: Vec<u32>,
    r_writes: Vec<u32>,
    p_reads_off: Vec<u32>,
    p_reads: Vec<u32>,
    p_writes_off: Vec<u32>,
    p_writes: Vec<u32>,
    live_out_r: Vec<u32>,
    live_out_p: Vec<u32>,
}

fn intern_block(g: &[Node], live_out_r: &[u64], live_out_p: &[u64]) -> InternedBlock {
    let n = g.len();
    let mut tot_rr = 0usize;
    let mut tot_rw = 0usize;
    let mut tot_pr = 0usize;
    let mut tot_pw = 0usize;
    for nd in g {
        tot_rr += nd.reads.len();
        tot_rw += nd.writes.len();
        tot_pr += nd.pred_reads.len();
        tot_pw += nd.pred_writes.len();
    }
    let mut r_int = KeyInterner::with_capacity((tot_rw + live_out_r.len()).max(tot_rr / 2));
    let mut p_int = KeyInterner::with_capacity((tot_pw + live_out_p.len()).max(8));

    let mut r_reads_off = Vec::with_capacity(n + 1);
    let mut r_reads = Vec::with_capacity(tot_rr);
    let mut r_writes_off = Vec::with_capacity(n + 1);
    let mut r_writes = Vec::with_capacity(tot_rw);
    let mut p_reads_off = Vec::with_capacity(n + 1);
    let mut p_reads = Vec::with_capacity(tot_pr);
    let mut p_writes_off = Vec::with_capacity(n + 1);
    let mut p_writes = Vec::with_capacity(tot_pw);

    r_reads_off.push(0);
    r_writes_off.push(0);
    p_reads_off.push(0);
    p_writes_off.push(0);

    for nd in g {
        for &r in &nd.reads {
            r_reads.push(r_int.intern(r));
        }
        r_reads_off.push(r_reads.len() as u32);
        for &r in &nd.writes {
            r_writes.push(r_int.intern(r));
        }
        r_writes_off.push(r_writes.len() as u32);
        for &p in &nd.pred_reads {
            p_reads.push(p_int.intern(p));
        }
        p_reads_off.push(p_reads.len() as u32);
        for &p in &nd.pred_writes {
            p_writes.push(p_int.intern(p));
        }
        p_writes_off.push(p_writes.len() as u32);
    }

    let mut lor = Vec::with_capacity(live_out_r.len());
    for &r in live_out_r {
        lor.push(r_int.intern(r));
    }
    let mut lop = Vec::with_capacity(live_out_p.len());
    for &p in live_out_p {
        lop.push(p_int.intern(p));
    }

    InternedBlock {
        num_r: r_int.len(),
        num_p: p_int.len(),
        r_reads_off,
        r_reads,
        r_writes_off,
        r_writes,
        p_reads_off,
        p_reads,
        p_writes_off,
        p_writes,
        live_out_r: lor,
        live_out_p: lop,
    }
}

/// Flat CSR dependence DAG for a single basic block.
struct Dag {
    succ_off: Vec<u32>,
    succ_to: Vec<u32>,
    succ_lat: Vec<u32>,
    preds: Vec<u32>,
    height: Vec<u32>,
}

/// Builds the dependence DAG in O(N + operands) via per-resource `last_writer` and
/// intrusive flat `last_readers` pools, covering exact RAW, WAR, WAW, predicated
/// partial writes, predicate hazards, and per-space memory ordering.
fn build_dag(ib: &InternedBlock, g: &[Node]) -> Dag {
    const NONE: u32 = u32::MAX;
    let n = g.len();

    let mut reg_last_w = vec![NONE; ib.num_r];
    let mut reg_was_read = vec![false; ib.num_r];
    // Most recent unread writer of `r` with `lat > g[reg_last_w[r]].lat + 1`, if any.
    // Preserves exact height/earliest parity when a dead high-latency write (e.g. an
    // unread `SUATOM` destination) is overwritten before the register is later read.
    let mut reg_dead_hi_w = vec![NONE; ib.num_r];
    let mut reg_read_head = vec![NONE; ib.num_r];
    let mut reg_read_pool: Vec<(u32, u32)> = Vec::with_capacity(ib.r_reads.len());

    let mut pred_last_w = vec![NONE; ib.num_p];
    let mut pred_read_head = vec![NONE; ib.num_p];
    let mut pred_read_pool: Vec<(u32, u32)> = Vec::with_capacity(ib.p_reads.len());

    // Usually <= 3 distinct memory spaces (0: global, 1: shared, 2: local).
    let mut mem_spaces: Vec<(u8, u32, u32)> = Vec::with_capacity(4);
    let mut mem_read_pool: Vec<(u32, u32)> = Vec::new();

    // Per-node predecessor deduplication with exact latency-precedence flags:
    // bit 0: WAR/WAW/mem (lat = 1), bit 1: raw_r | partial (lat = x.lat), bit 2: raw_p (PRED_LATENCY).
    let mut pred_stamp = vec![0u32; n];
    let mut pred_kind = vec![0u8; n];
    let mut pred_list: Vec<u32> = Vec::with_capacity(16);

    let mut out_deg = vec![0u32; n];
    let mut preds = vec![0u32; n];
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(n.saturating_mul(3));

    for j in 0..n {
        let stamp = j as u32 + 1;
        let rr = &ib.r_reads[ib.r_reads_off[j] as usize..ib.r_reads_off[j + 1] as usize];
        let rw = &ib.r_writes[ib.r_writes_off[j] as usize..ib.r_writes_off[j + 1] as usize];
        let pr = &ib.p_reads[ib.p_reads_off[j] as usize..ib.p_reads_off[j + 1] as usize];
        let pw = &ib.p_writes[ib.p_writes_off[j] as usize..ib.p_writes_off[j + 1] as usize];

        let mut add_pred = |i_u32: u32, kind: u8| {
            let i = i_u32 as usize;
            if pred_stamp[i] != stamp {
                pred_stamp[i] = stamp;
                pred_kind[i] = kind;
                pred_list.push(i_u32);
            } else {
                pred_kind[i] |= kind;
            }
        };

        // 1. Register RAW
        for &r in rr {
            let ru = r as usize;
            let w = reg_last_w[ru];
            if w != NONE {
                add_pred(w, 2);
            }
            let dh = reg_dead_hi_w[ru];
            if dh != NONE {
                add_pred(dh, 2);
            }
        }
        // 2. Register WAR + WAW + predicated partial-write RAW
        let write_kind = if g[j].predicated { 2 } else { 1 };
        for &r in rw {
            let ru = r as usize;
            let mut cur = reg_read_head[ru];
            while cur != NONE {
                let (rd, nxt) = reg_read_pool[cur as usize];
                add_pred(rd, 1);
                cur = nxt;
            }
            let w = reg_last_w[ru];
            if w != NONE {
                add_pred(w, write_kind);
            }
            if g[j].predicated {
                let dh = reg_dead_hi_w[ru];
                if dh != NONE {
                    add_pred(dh, 2);
                }
            }
        }
        // 3. Predicate RAW
        for &p in pr {
            let w = pred_last_w[p as usize];
            if w != NONE {
                add_pred(w, 4);
            }
        }
        // 4. Predicate WAR + WAW
        for &p in pw {
            let pu = p as usize;
            let mut cur = pred_read_head[pu];
            while cur != NONE {
                let (rd, nxt) = pred_read_pool[cur as usize];
                add_pred(rd, 1);
                cur = nxt;
            }
            let w = pred_last_w[pu];
            if w != NONE {
                add_pred(w, 1);
            }
        }
        // 5. Memory ordering (per address space: RAW/WAR/WAW)
        if let Some((sp, is_w)) = g[j].mem {
            let slot = if let Some(idx) = mem_spaces.iter().position(|e| e.0 == sp) {
                idx
            } else {
                mem_spaces.push((sp, NONE, NONE));
                mem_spaces.len() - 1
            };
            let lw = mem_spaces[slot].1;
            if lw != NONE {
                add_pred(lw, 1);
            }
            if is_w {
                let mut cur = mem_spaces[slot].2;
                while cur != NONE {
                    let (rd, nxt) = mem_read_pool[cur as usize];
                    add_pred(rd, 1);
                    cur = nxt;
                }
                mem_spaces[slot].1 = j as u32;
                mem_spaces[slot].2 = NONE;
            } else {
                let h = mem_spaces[slot].2;
                let idx = mem_read_pool.len() as u32;
                mem_read_pool.push((j as u32, h));
                mem_spaces[slot].2 = idx;
            }
        }

        // 6. Emit deduplicated edges for `j`
        preds[j] = pred_list.len() as u32;
        for &i_u32 in &pred_list {
            let i = i_u32 as usize;
            let k = pred_kind[i];
            let lat = if (k & 4) != 0 {
                PRED_LATENCY as u32
            } else if (k & 2) != 0 {
                g[i].lat
            } else {
                1
            };
            edges.push((i_u32, j as u32, lat));
            out_deg[i] += 1;
        }
        pred_list.clear();

        // 7. Update last_readers / last_writer (writes override reads on the same resource)
        let j_u32 = j as u32;
        for &r in rr {
            let ru = r as usize;
            let h = reg_read_head[ru];
            if h == NONE || reg_read_pool[h as usize].0 != j_u32 {
                let idx = reg_read_pool.len() as u32;
                reg_read_pool.push((j_u32, h));
                reg_read_head[ru] = idx;
            }
            reg_was_read[ru] = true;
        }
        let j_lat = g[j].lat;
        let j_pred = g[j].predicated;
        for &r in rw {
            let ru = r as usize;
            let prev = reg_last_w[ru];
            if prev == j_u32 {
                continue;
            }
            let new_dh = if j_pred || reg_was_read[ru] {
                NONE
            } else {
                let dh = reg_dead_hi_w[ru];
                let cand = match (prev != NONE, dh != NONE) {
                    (true, true) => {
                        if g[prev as usize].lat >= g[dh as usize].lat { prev } else { dh }
                    }
                    (true, false) => prev,
                    (false, true) => dh,
                    (false, false) => NONE,
                };
                if cand != NONE && g[cand as usize].lat > j_lat.saturating_add(1) {
                    cand
                } else {
                    NONE
                }
            };
            reg_last_w[ru] = j_u32;
            reg_was_read[ru] = false;
            reg_dead_hi_w[ru] = new_dh;
            reg_read_head[ru] = NONE;
        }
        for &p in pr {
            let pu = p as usize;
            let h = pred_read_head[pu];
            if h == NONE || pred_read_pool[h as usize].0 != j_u32 {
                let idx = pred_read_pool.len() as u32;
                pred_read_pool.push((j_u32, h));
                pred_read_head[pu] = idx;
            }
        }
        for &p in pw {
            let pu = p as usize;
            pred_last_w[pu] = j_u32;
            pred_read_head[pu] = NONE;
        }
    }

    // Scatter edges into flat CSR `succ_off` / `succ_to` / `succ_lat`.
    let mut succ_off = vec![0u32; n + 1];
    for i in 0..n {
        succ_off[i + 1] = succ_off[i] + out_deg[i];
    }
    let total_e = succ_off[n] as usize;
    let mut succ_to = vec![0u32; total_e];
    let mut succ_lat = vec![0u32; total_e];
    let mut cursor = succ_off[..n].to_vec();
    for &(u, v, lat) in &edges {
        let pos = cursor[u as usize] as usize;
        cursor[u as usize] += 1;
        succ_to[pos] = v;
        succ_lat[pos] = lat;
    }

    // Priority: the longest latency path from each instruction to the block's end.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let s = succ_off[i] as usize;
        let e = succ_off[i + 1] as usize;
        let mut best = 0u32;
        for k in s..e {
            let h = succ_lat[k] + height[succ_to[k] as usize];
            if h > best {
                best = h;
            }
        }
        height[i] = best + 1;
    }

    Dag { succ_off, succ_to, succ_lat, preds, height }
}

/// The issue order for one basic block (a permutation of `0..g.len()`).
pub fn order(g: &[Node]) -> Vec<usize> {
    let n = g.len();
    if n < 2 {
        return (0..n).collect();
    }
    let ib = intern_block(g, &[], &[]);
    let mut dag = build_dag(&ib, g);
    let mut earliest = vec![0u32; n];
    let mut out = Vec::with_capacity(n);

    // Ready nodes with `earliest[i] <= t`: max `(height[i], Reverse(i))`.
    let mut avail: BinaryHeap<(u32, Reverse<u32>)> = BinaryHeap::with_capacity(n);
    // Ready nodes with `earliest[i] > t`: min `(earliest[i], Reverse(height[i]), i)`.
    let mut pending: BinaryHeap<Reverse<(u32, Reverse<u32>, u32)>> = BinaryHeap::new();

    for i in 0..n {
        if dag.preds[i] == 0 {
            avail.push((dag.height[i], Reverse(i as u32)));
        }
    }

    let mut t = 0u32;
    while out.len() < n {
        while let Some(&Reverse((e, _, idx))) = pending.peek() {
            if e <= t {
                pending.pop();
                avail.push((dag.height[idx as usize], Reverse(idx)));
            } else {
                break;
            }
        }
        let pick = if let Some((_, Reverse(idx))) = avail.pop() {
            idx as usize
        } else {
            let Reverse((_, _, idx)) = pending.pop().unwrap();
            idx as usize
        };
        let issue = t.max(earliest[pick]);
        t = issue + 1;
        out.push(pick);

        let s = dag.succ_off[pick] as usize;
        let e = dag.succ_off[pick + 1] as usize;
        for k in s..e {
            let j = dag.succ_to[k] as usize;
            let next_e = issue + dag.succ_lat[k];
            if next_e > earliest[j] {
                earliest[j] = next_e;
            }
            dag.preds[j] -= 1;
            if dag.preds[j] == 0 {
                if earliest[j] <= t {
                    avail.push((dag.height[j], Reverse(j as u32)));
                } else {
                    pending.push(Reverse((earliest[j], Reverse(dag.height[j]), j as u32)));
                }
            }
        }
    }
    out
}

/// Compact deduplicated operand CSR + reverse user index for one resource class
/// (registers or predicates) in [`order_pressured`].
struct ResourceIndex {
    /// Per-node deduplicated reads: `(id, (cnt << 1) | also_written_bit)`.
    ur_off: Vec<u32>,
    ur_data: Vec<(u32, u32)>,
    /// Per-node deduplicated writes.
    uw_off: Vec<u32>,
    uw_data: Vec<u32>,
    /// Reverse CSR: all nodes touching resource `id` (read or write).
    users_off: Vec<u32>,
    users_data: Vec<u32>,
    /// Largest single-node multiplicity `cnt` across all readers of resource `id`.
    max_rcnt: Vec<u32>,
    /// Largest `uw` count of any single node (upper bound on positive delta).
    max_node_writes: i32,
}

fn build_resource_index(
    n: usize,
    num_res: usize,
    reads_off: &[u32],
    reads: &[u32],
    writes_off: &[u32],
    writes: &[u32],
) -> ResourceIndex {
    let mut ur_off = Vec::with_capacity(n + 1);
    let mut ur_data: Vec<(u32, u32)> = Vec::with_capacity(reads.len());
    let mut uw_off = Vec::with_capacity(n + 1);
    let mut uw_data: Vec<u32> = Vec::with_capacity(writes.len());
    ur_off.push(0);
    uw_off.push(0);

    let mut w_stamp = vec![0u32; num_res];
    let mut r_stamp = vec![0u32; num_res];
    let mut r_pos = vec![0u32; num_res];
    let mut max_rcnt = vec![0u32; num_res];
    let mut user_deg = vec![0u32; num_res];
    let mut max_node_writes = 0i32;

    for i in 0..n {
        let stamp = i as u32 + 1;
        let w_start = uw_data.len();
        for &id in &writes[writes_off[i] as usize..writes_off[i + 1] as usize] {
            let iu = id as usize;
            if w_stamp[iu] != stamp {
                w_stamp[iu] = stamp;
                uw_data.push(id);
            }
        }
        uw_off.push(uw_data.len() as u32);
        let nw = (uw_data.len() - w_start) as i32;
        if nw > max_node_writes {
            max_node_writes = nw;
        }

        let r_start = ur_data.len();
        for &id in &reads[reads_off[i] as usize..reads_off[i + 1] as usize] {
            let iu = id as usize;
            if r_stamp[iu] != stamp {
                r_stamp[iu] = stamp;
                r_pos[iu] = ur_data.len() as u32;
                let aw = (w_stamp[iu] == stamp) as u32;
                ur_data.push((id, (1u32 << 1) | aw));
            } else {
                ur_data[r_pos[iu] as usize].1 += 2;
            }
        }
        ur_off.push(ur_data.len() as u32);

        for &(id, cf) in &ur_data[r_start..] {
            let iu = id as usize;
            let cnt = cf >> 1;
            if cnt > max_rcnt[iu] {
                max_rcnt[iu] = cnt;
            }
            user_deg[iu] += 1;
        }
        for &id in &uw_data[w_start..] {
            let iu = id as usize;
            if r_stamp[iu] != stamp {
                user_deg[iu] += 1;
            }
        }
    }

    let mut users_off = vec![0u32; num_res + 1];
    for r in 0..num_res {
        users_off[r + 1] = users_off[r] + user_deg[r];
    }
    let mut users_data = vec![0u32; users_off[num_res] as usize];
    let mut cursor = users_off[..num_res].to_vec();
    for i in 0..n {
        let i_u32 = i as u32;
        let ur = &ur_data[ur_off[i] as usize..ur_off[i + 1] as usize];
        let uw = &uw_data[uw_off[i] as usize..uw_off[i + 1] as usize];
        for &(id, _) in ur {
            let iu = id as usize;
            users_data[cursor[iu] as usize] = i_u32;
            cursor[iu] += 1;
        }
        for &id in uw {
            let iu = id as usize;
            // Only scatter writes that were not already scattered via `ur`.
            if !ur.iter().any(|&(rid, _)| rid == id) {
                users_data[cursor[iu] as usize] = i_u32;
                cursor[iu] += 1;
            }
        }
    }

    ResourceIndex {
        ur_off,
        ur_data,
        uw_off,
        uw_data,
        users_off,
        users_data,
        max_rcnt,
        max_node_writes,
    }
}

impl ResourceIndex {
    #[inline]
    fn eval_delta(&self, i: usize, cur: &[bool], rem: &[u32]) -> i32 {
        let ur = &self.ur_data[self.ur_off[i] as usize..self.ur_off[i + 1] as usize];
        let uw = &self.uw_data[self.uw_off[i] as usize..self.uw_off[i + 1] as usize];
        let mut d = 0i32;
        for &(id, cf) in ur {
            if (cf & 1) == 0 {
                let iu = id as usize;
                if cur[iu] && rem[iu] == (cf >> 1) {
                    d -= 1;
                }
            }
        }
        for &id in uw {
            let iu = id as usize;
            if !cur[iu] && rem[iu] > 0 {
                d += 1;
            }
        }
        d
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pressured_key(
    i: usize,
    dr: i32,
    dp: i32,
    earliest_i: u32,
    height_i: u32,
    t: u32,
    tot_r: usize,
    tot_p: usize,
    reg_limit: usize,
    pred_limit: usize,
) -> (bool, bool, i32, i32, i32, bool, Reverse<u32>, u32, usize) {
    let p_over = dp > 0 && tot_p as i32 + dp > pred_limit as i32;
    let r_over = dr > 0 && tot_r as i32 + dr > reg_limit as i32;
    let wait = earliest_i > t;
    if tot_r >= reg_limit || r_over || p_over {
        (p_over, r_over, dr.max(0), dr, dp, wait, Reverse(0u32), i as u32, i)
    } else {
        (false, false, 0, 0, 0, wait, Reverse(height_i), earliest_i, i)
    }
}

/// Pressure-aware issue order for one basic block before register/predicate allocation.
/// Uses the same dependence DAG and latency heights as [`order`], but tracks live
/// registers and predicates (including values live-out of or live-through the block):
/// avoids pushing live predicates past `pred_limit` (preventing `demote_pred` bloat)
/// and, once live registers reach `reg_limit`, prefers pressure-neutral/reducing work
/// in source order instead of pulling unrelated ops forward across load waits.
pub fn order_pressured(
    g: &[Node],
    reg_limit: usize,
    pred_limit: usize,
    live_through_r: usize,
    live_through_p: usize,
    live_out_r: &[u64],
    live_out_p: &[u64],
) -> Vec<usize> {
    let n = g.len();
    if n < 2 {
        return (0..n).collect();
    }
    let ib = intern_block(g, live_out_r, live_out_p);
    let mut dag = build_dag(&ib, g);
    let r_idx = build_resource_index(n, ib.num_r, &ib.r_reads_off, &ib.r_reads, &ib.r_writes_off, &ib.r_writes);
    let p_idx = build_resource_index(n, ib.num_p, &ib.p_reads_off, &ib.p_reads, &ib.p_writes_off, &ib.p_writes);

    // Remaining unscheduled reads for each dense register / predicate id.
    let mut rem_r = vec![0u32; ib.num_r];
    let mut rem_p = vec![0u32; ib.num_p];
    for &id in &ib.live_out_r {
        rem_r[id as usize] += 1;
    }
    for &id in &ib.live_out_p {
        rem_p[id as usize] += 1;
    }
    for &id in &ib.r_reads {
        rem_r[id as usize] += 1;
    }
    for &id in &ib.p_reads {
        rem_p[id as usize] += 1;
    }

    // Live entering the block: read here (or live-out) before being written here.
    let mut written_r = vec![false; ib.num_r];
    let mut written_p = vec![false; ib.num_p];
    let mut cur_r = vec![false; ib.num_r];
    let mut cur_p = vec![false; ib.num_p];
    let mut cur_r_len = 0usize;
    let mut cur_p_len = 0usize;
    for i in 0..n {
        for &(id, _) in &r_idx.ur_data[r_idx.ur_off[i] as usize..r_idx.ur_off[i + 1] as usize] {
            let ru = id as usize;
            if !written_r[ru] && !cur_r[ru] {
                cur_r[ru] = true;
                cur_r_len += 1;
            }
        }
        for &(id, _) in &p_idx.ur_data[p_idx.ur_off[i] as usize..p_idx.ur_off[i + 1] as usize] {
            let pu = id as usize;
            if !written_p[pu] && !cur_p[pu] {
                cur_p[pu] = true;
                cur_p_len += 1;
            }
        }
        for &id in &r_idx.uw_data[r_idx.uw_off[i] as usize..r_idx.uw_off[i + 1] as usize] {
            written_r[id as usize] = true;
        }
        for &id in &p_idx.uw_data[p_idx.uw_off[i] as usize..p_idx.uw_off[i + 1] as usize] {
            written_p[id as usize] = true;
        }
    }
    for &id in &ib.live_out_r {
        let ru = id as usize;
        if !written_r[ru] && !cur_r[ru] {
            cur_r[ru] = true;
            cur_r_len += 1;
        }
    }
    for &id in &ib.live_out_p {
        let pu = id as usize;
        if !written_p[pu] && !cur_p[pu] {
            cur_p[pu] = true;
            cur_p_len += 1;
        }
    }

    let mut earliest = vec![0u32; n];
    let mut done = vec![false; n];
    let mut is_ready = vec![false; n];
    let mut in_avail = vec![false; n];
    let mut dr = vec![0i32; n];
    let mut dp = vec![0i32; n];
    let mut ver = vec![0u32; n];
    let mut ready: Vec<u32> = Vec::with_capacity(n);
    let mut ready_pos = vec![0u32; n];

    // Time boundary heap for moving ready nodes from `pending` to `avail` as `t` grows.
    let mut pending_time: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    // Unpressured priority: max `height[i]`, then min `earliest[i]`, then min `i`.
    let mut unp_avail: BinaryHeap<(u32, Reverse<u32>, Reverse<u32>)> = BinaryHeap::with_capacity(n);
    let mut unp_pending: BinaryHeap<(u32, Reverse<u32>, Reverse<u32>)> = BinaryHeap::new();
    // Pressured priority (when `p_over` cannot fire): min `(dr, dp, i)` with lazy `ver`.
    let mut press_avail: BinaryHeap<Reverse<(i32, i32, u32, u32)>> = BinaryHeap::with_capacity(n);
    let mut press_pending: BinaryHeap<Reverse<(i32, i32, u32, u32)>> = BinaryHeap::new();

    for i in 0..n {
        if dag.preds[i] == 0 {
            let i_u32 = i as u32;
            is_ready[i] = true;
            in_avail[i] = true;
            ready_pos[i] = ready.len() as u32;
            ready.push(i_u32);
            let r_d = r_idx.eval_delta(i, &cur_r, &rem_r);
            let p_d = p_idx.eval_delta(i, &cur_p, &rem_p);
            dr[i] = r_d;
            dp[i] = p_d;
            unp_avail.push((dag.height[i], Reverse(0), Reverse(i_u32)));
            press_avail.push(Reverse((r_d, p_d, i_u32, 0)));
        }
    }

    let mut changed_r: Vec<u32> = Vec::with_capacity(16);
    let mut changed_p: Vec<u32> = Vec::with_capacity(8);
    let mut dirty_stamp = vec![0u32; n];
    let mut step_no = 0u32;
    let mut out = Vec::with_capacity(n);
    let mut t = 0u32;

    while out.len() < n {
        step_no += 1;
        while let Some(&Reverse((e, u))) = pending_time.peek() {
            if e <= t {
                pending_time.pop();
                let uu = u as usize;
                if !done[uu] && !in_avail[uu] {
                    in_avail[uu] = true;
                    unp_avail.push((dag.height[uu], Reverse(earliest[uu]), Reverse(u)));
                    press_avail.push(Reverse((dr[uu], dp[uu], u, ver[uu])));
                }
            } else {
                break;
            }
        }

        let tot_r = cur_r_len + live_through_r;
        let tot_p = cur_p_len + live_through_p;

        let pick = if tot_r < reg_limit {
            while let Some(&(_, _, Reverse(u))) = unp_avail.peek() {
                if done[u as usize] {
                    unp_avail.pop();
                } else {
                    break;
                }
            }
            let fast = if let Some(&(_, _, Reverse(u))) = unp_avail.peek() {
                let uu = u as usize;
                let r_over = dr[uu] > 0 && tot_r as i32 + dr[uu] > reg_limit as i32;
                let p_over = dp[uu] > 0 && tot_p as i32 + dp[uu] > pred_limit as i32;
                if !r_over && !p_over {
                    unp_avail.pop();
                    Some(uu)
                } else {
                    None
                }
            } else {
                while let Some(&(_, _, Reverse(u))) = unp_pending.peek() {
                    let uu = u as usize;
                    if done[uu] || in_avail[uu] {
                        unp_pending.pop();
                    } else {
                        break;
                    }
                }
                if let Some(&(_, _, Reverse(u))) = unp_pending.peek() {
                    let uu = u as usize;
                    let r_over = dr[uu] > 0 && tot_r as i32 + dr[uu] > reg_limit as i32;
                    let p_over = dp[uu] > 0 && tot_p as i32 + dp[uu] > pred_limit as i32;
                    if !r_over && !p_over {
                        unp_pending.pop();
                        Some(uu)
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            fast.unwrap_or_else(|| {
                *ready
                    .iter()
                    .min_by_key(|&&u| {
                        let uu = u as usize;
                        pressured_key(uu, dr[uu], dp[uu], earliest[uu], dag.height[uu], t, tot_r, tot_p, reg_limit, pred_limit)
                    })
                    .unwrap() as usize
            })
        } else if tot_p as i32 + p_idx.max_node_writes <= pred_limit as i32 {
            while let Some(&Reverse((_, _, u, v))) = press_avail.peek() {
                let uu = u as usize;
                if done[uu] || ver[uu] != v {
                    press_avail.pop();
                } else {
                    break;
                }
            }
            while let Some(&Reverse((_, _, u, v))) = press_pending.peek() {
                let uu = u as usize;
                if done[uu] || in_avail[uu] || ver[uu] != v {
                    press_pending.pop();
                } else {
                    break;
                }
            }
            let ca = press_avail.peek().map(|&Reverse((_, _, u, _))| u as usize);
            let cp = press_pending.peek().map(|&Reverse((_, _, u, _))| u as usize);
            match (ca, cp) {
                (Some(a), Some(b)) => {
                    let ka = pressured_key(a, dr[a], dp[a], earliest[a], dag.height[a], t, tot_r, tot_p, reg_limit, pred_limit);
                    let kb = pressured_key(b, dr[b], dp[b], earliest[b], dag.height[b], t, tot_r, tot_p, reg_limit, pred_limit);
                    if ka <= kb {
                        press_avail.pop();
                        a
                    } else {
                        press_pending.pop();
                        b
                    }
                }
                (Some(a), None) => {
                    press_avail.pop();
                    a
                }
                (None, Some(b)) => {
                    press_pending.pop();
                    b
                }
                (None, None) => unreachable!(),
            }
        } else {
            *ready
                .iter()
                .min_by_key(|&&u| {
                    let uu = u as usize;
                    pressured_key(uu, dr[uu], dp[uu], earliest[uu], dag.height[uu], t, tot_r, tot_p, reg_limit, pred_limit)
                })
                .unwrap() as usize
        };

        let issue = t.max(earliest[pick]);
        t = issue + 1;
        done[pick] = true;
        is_ready[pick] = false;
        let pos = ready_pos[pick] as usize;
        let last = ready.pop().unwrap();
        if pos < ready.len() {
            ready[pos] = last;
            ready_pos[last as usize] = pos as u32;
        }
        out.push(pick);

        // Update live counts and remaining-use counts, collecting only resources whose
        // change can alter another ready node's delta.
        changed_r.clear();
        for &(id, cf) in &r_idx.ur_data[r_idx.ur_off[pick] as usize..r_idx.ur_off[pick + 1] as usize] {
            let ru = id as usize;
            let old_rem = rem_r[ru];
            let old_cur = cur_r[ru];
            let new_rem = old_rem - (cf >> 1);
            rem_r[ru] = new_rem;
            if new_rem == 0 && old_cur {
                cur_r[ru] = false;
                cur_r_len -= 1;
            }
            if cur_r[ru] != old_cur
                || (old_rem > 0 && new_rem == 0)
                || old_rem <= r_idx.max_rcnt[ru]
                || new_rem <= r_idx.max_rcnt[ru]
            {
                changed_r.push(id);
            }
        }
        for &id in &r_idx.uw_data[r_idx.uw_off[pick] as usize..r_idx.uw_off[pick + 1] as usize] {
            let ru = id as usize;
            if rem_r[ru] > 0 && !cur_r[ru] {
                cur_r[ru] = true;
                cur_r_len += 1;
                changed_r.push(id);
            }
        }

        changed_p.clear();
        for &(id, cf) in &p_idx.ur_data[p_idx.ur_off[pick] as usize..p_idx.ur_off[pick + 1] as usize] {
            let pu = id as usize;
            let old_rem = rem_p[pu];
            let old_cur = cur_p[pu];
            let new_rem = old_rem - (cf >> 1);
            rem_p[pu] = new_rem;
            if new_rem == 0 && old_cur {
                cur_p[pu] = false;
                cur_p_len -= 1;
            }
            if cur_p[pu] != old_cur
                || (old_rem > 0 && new_rem == 0)
                || old_rem <= p_idx.max_rcnt[pu]
                || new_rem <= p_idx.max_rcnt[pu]
            {
                changed_p.push(id);
            }
        }
        for &id in &p_idx.uw_data[p_idx.uw_off[pick] as usize..p_idx.uw_off[pick + 1] as usize] {
            let pu = id as usize;
            if rem_p[pu] > 0 && !cur_p[pu] {
                cur_p[pu] = true;
                cur_p_len += 1;
                changed_p.push(id);
            }
        }

        // Incrementally refresh `(dr[u], dp[u])` for affected currently-ready nodes.
        for &id in &changed_r {
            let s = r_idx.users_off[id as usize] as usize;
            let e = r_idx.users_off[id as usize + 1] as usize;
            for &u in &r_idx.users_data[s..e] {
                let uu = u as usize;
                if is_ready[uu] && dirty_stamp[uu] != step_no {
                    dirty_stamp[uu] = step_no;
                    let ndr = r_idx.eval_delta(uu, &cur_r, &rem_r);
                    let ndp = p_idx.eval_delta(uu, &cur_p, &rem_p);
                    if ndr != dr[uu] || ndp != dp[uu] {
                        dr[uu] = ndr;
                        dp[uu] = ndp;
                        ver[uu] += 1;
                        if in_avail[uu] {
                            press_avail.push(Reverse((ndr, ndp, u, ver[uu])));
                        } else {
                            press_pending.push(Reverse((ndr, ndp, u, ver[uu])));
                        }
                    }
                }
            }
        }
        for &id in &changed_p {
            let s = p_idx.users_off[id as usize] as usize;
            let e = p_idx.users_off[id as usize + 1] as usize;
            for &u in &p_idx.users_data[s..e] {
                let uu = u as usize;
                if is_ready[uu] && dirty_stamp[uu] != step_no {
                    dirty_stamp[uu] = step_no;
                    let ndr = r_idx.eval_delta(uu, &cur_r, &rem_r);
                    let ndp = p_idx.eval_delta(uu, &cur_p, &rem_p);
                    if ndr != dr[uu] || ndp != dp[uu] {
                        dr[uu] = ndr;
                        dp[uu] = ndp;
                        ver[uu] += 1;
                        if in_avail[uu] {
                            press_avail.push(Reverse((ndr, ndp, u, ver[uu])));
                        } else {
                            press_pending.push(Reverse((ndr, ndp, u, ver[uu])));
                        }
                    }
                }
            }
        }

        // Release newly ready successors.
        let s = dag.succ_off[pick] as usize;
        let e = dag.succ_off[pick + 1] as usize;
        for k in s..e {
            let j = dag.succ_to[k] as usize;
            let next_e = issue + dag.succ_lat[k];
            if next_e > earliest[j] {
                earliest[j] = next_e;
            }
            dag.preds[j] -= 1;
            if dag.preds[j] == 0 {
                let j_u32 = j as u32;
                is_ready[j] = true;
                ready_pos[j] = ready.len() as u32;
                ready.push(j_u32);
                let ndr = r_idx.eval_delta(j, &cur_r, &rem_r);
                let ndp = p_idx.eval_delta(j, &cur_p, &rem_p);
                dr[j] = ndr;
                dp[j] = ndp;
                if earliest[j] <= t {
                    in_avail[j] = true;
                    unp_avail.push((dag.height[j], Reverse(earliest[j]), Reverse(j_u32)));
                    press_avail.push(Reverse((ndr, ndp, j_u32, ver[j])));
                } else {
                    in_avail[j] = false;
                    pending_time.push(Reverse((earliest[j], j_u32)));
                    unp_pending.push((dag.height[j], Reverse(earliest[j]), Reverse(j_u32)));
                    press_pending.push(Reverse((ndr, ndp, j_u32, ver[j])));
                }
            }
        }
    }
    out
}
