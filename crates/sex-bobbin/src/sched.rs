// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Scheduling control bits for sm_86: how long each instruction stalls the warp, and
//! which scoreboards guard results that arrive late.
//!
//! Ampere does not interlock fixed-latency results: the compiler must stall the warp
//! until a result is ready. Memory, MUFU, S2R and shuffles have variable latency and
//! signal a scoreboard instead; a consumer waits on it. [`schedule`] sets both from a
//! latency table calibrated on ptxas 13.5 output for the same instructions. [`verify`]
//! walks every control-flow path and proves no instruction reads or overwrites a
//! register before it may. Every kernel Bobbin compiles passes it in the tests.
//!
//! Instructions are not reordered yet (V3 step 2).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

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

struct Uses {
    reads: Vec<u8>,
    writes: Vec<u8>,
    pred_reads: Vec<Pred>,
    pred_writes: Vec<Pred>,
}

fn uses(i: &Instr) -> Uses {
    let mut u = Uses { reads: Vec::new(), writes: Vec::new(), pred_reads: Vec::new(), pred_writes: Vec::new() };
    i.op.regs(&mut |r, def, w| {
        if r == RZ {
            return;
        }
        for k in 0..w {
            if def { u.writes.push(r + k) } else { u.reads.push(r + k) }
        }
    });
    // The results have to have landed.
    if let OpR::ExitWith { results } = i.op {
        u.reads.extend(0..results);
    }
    if i.pred != PT {
        u.pred_reads.push(i.pred);
    }
    i.op.preds(&mut |p, def| {
        if p != PT {
            if def { u.pred_writes.push(p) } else { u.pred_reads.push(p) }
        }
    });
    u
}

/// Instruction indices that a branch can reach.
fn labels(code: &[Instr]) -> BTreeSet<usize> {
    let mut s = BTreeSet::new();
    for (n, i) in code.iter().enumerate() {
        if let OpR::Bra { rel } = i.op {
            s.insert((n as i64 + 1 + rel / 16) as usize);
        }
    }
    s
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
    for j in 0..n.saturating_sub(1) {
        if long_latency(&code[j].op) {
            let w = uses(&code[j]).writes;
            let next = uses(&code[j + 1]);
            if next.reads.iter().chain(next.writes.iter()).any(|r| w.contains(r)) {
                insert_after[j] = true;
            }
        }
    }
    if !insert_after.iter().any(|&b| b) {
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

/// Sets every instruction's control bits. Branch offsets must already be final.
pub fn schedule(code: Vec<Instr>) -> Vec<Instr> {
    let mut code = pad_long_latency(code);
    let n = code.len();
    let targets = labels(&code);
    // Absolute cycle at which each register / predicate may be read.
    let mut ready = [0u32; 256];
    let mut pready = [0u32; 8];
    // Scoreboards still pending on each register: its result (write) or a read of it.
    let mut pend_w = [0u8; 256];
    let mut pend_r = [0u8; 256];
    let (mut wr_next, mut rd_next) = (0usize, 0usize);
    // Which instruction last wrote each register / predicate (for long-latency spreads).
    let mut prod = [usize::MAX; 256];
    let mut pprod = [usize::MAX; 8];
    let mma = code.iter().any(|i| writer(&i.op) == Writer::Mma);
    let mut t = 0u32;
    for j in 0..n {
        let u = uses(&code[j]);
        let lat = latency(&code[j].op) as u32;
        let var = code[j].op.variable_latency();
        let mut need = if j == 0 { 0 } else { t + min_stall(&code[j - 1].op) as u32 };
        let mut wait = 0u8;
        let max_ready = ready.iter().chain(pready.iter()).copied().max().unwrap_or(0) + if mma { MMA_EXTRA as u32 } else { 0 };
        if targets.contains(&j) {
            // Arrivals from a branch: every result is ready and every scoreboard clear.
            need = need.max(max_ready);
            wait = ALL_SBS;
        }
        if matches!(code[j].op, OpR::CctlIvall | OpR::TtuOpen { .. }) {
            // As ptxas: only once every earlier access has finished. (A session with the
            // cores starts with everything it stores at hand.)
            wait = ALL_SBS;
        }
        if j > 0 && matches!(code[j - 1].op, OpR::Bra { .. }) {
            // The branch's stall also covers whatever its target reads.
            need = need.max(max_ready);
        }
        for &r in &u.reads {
            let r = r as usize;
            let from = if prod[r] == usize::MAX { Writer::Mma } else { writer(&code[prod[r]].op) };
            need = need.max((ready[r] + MMA_EXTRA as u32).saturating_sub(allowance(from, &code[j].op) as u32));
            wait |= pend_w[r];
        }
        for &r in &u.writes {
            let r = r as usize;
            // A later write must land after the earlier one.
            need = need.max(ready[r].saturating_sub(overwrite_allowance(&code[j]) as u32));
            wait |= pend_w[r] | pend_r[r];
        }
        for &p in &u.pred_reads {
            need = need.max(pready[p as usize]);
        }
        if j > 0 {
            let st = (need - t).min(15) as u8;
            code[j - 1].ctl.stall = st;
            code[j - 1].ctl.yield_ = yield_for(st, &code[j - 1].op);
            t += st as u32;
            // A wait longer than one stall field (HMMA/IMMA, 24 cycles): stretch the
            // instructions before this one. Everything issued after a stretched one
            // moves later, so its results' ready times move with it.
            let mut excess = need.saturating_sub(t);
            // Only instructions after the latest producer of what this one reads help.
            let floor = u.reads.iter().chain(u.writes.iter()).map(|&r| prod[r as usize]).filter(|&p| p != usize::MAX).max().unwrap_or(0);
            let mut m = j - 1;
            while excess > 0 && m > floor {
                m -= 1;
                let add = (15 - code[m].ctl.stall as u32).min(excess);
                if add == 0 {
                    continue;
                }
                code[m].ctl.stall += add as u8;
                code[m].ctl.yield_ = yield_for(code[m].ctl.stall, &code[m].op);
                for r in 0..256 {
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
                excess = need.saturating_sub(t);
            }
        }
        // Waiting on a scoreboard waits for everything counted on it.
        if wait != 0 {
            for m in pend_w.iter_mut().chain(pend_r.iter_mut()) {
                *m &= !wait;
            }
        }
        let mut c = Ctl { stall: 0, yield_: false, wr: 7, rd: 7, wait, reuse: 0 };
        if var {
            if !u.writes.is_empty() {
                c.wr = WR_SBS[wr_next % WR_SBS.len()];
                wr_next += 1;
                for &r in &u.writes {
                    pend_w[r as usize] |= 1 << c.wr;
                    ready[r as usize] = t;
                }
            }
            if !u.reads.is_empty() {
                c.rd = RD_SBS[rd_next % RD_SBS.len()];
                rd_next += 1;
                for &r in &u.reads {
                    pend_r[r as usize] |= 1 << c.rd;
                }
            }
        } else {
            for &r in &u.writes {
                ready[r as usize] = t + lat;
            }
        }
        for &r in &u.writes {
            prod[r as usize] = j;
        }
        for &p in &u.pred_writes {
            pready[p as usize] = t + PRED_LATENCY as u32;
            pprod[p as usize] = j;
        }
        code[j].ctl = c;
    }
    if let Some(last) = code.last_mut() {
        last.ctl.stall = min_stall(&last.op);
        last.ctl.yield_ = yield_for(last.ctl.stall, &last.op);
    }
    code
}

/// What is outstanding on one path into an instruction.
#[derive(Clone, PartialEq, Eq)]
struct State {
    /// Cycles until each register / predicate is ready (registers: for any reader).
    rem: Vec<u8>,
    from: Vec<Writer>,
    prem: [u8; 8],
    pend_w: Vec<u8>,
    pend_r: Vec<u8>,
}

impl State {
    fn join(&mut self, o: &State) -> bool {
        let before = self.clone();
        for k in 0..256 {
            self.rem[k] = self.rem[k].max(o.rem[k]);
            if self.from[k] != o.from[k] {
                self.from[k] = Writer::Other;
            }
            self.pend_w[k] |= o.pend_w[k];
            self.pend_r[k] |= o.pend_r[k];
        }
        for k in 0..8 {
            self.prem[k] = self.prem[k].max(o.prem[k]);
        }
        *self != before
    }
}

/// Proves the control bits safe on every path: no register or predicate read before
/// its latency or scoreboard allows, no write that could land before an earlier one or
/// clobber a source a late op has yet to read. Code after the final EXIT is padding.
pub fn verify(code: &[Instr]) -> Result<(), String> {
    let n = code.len();
    let empty = State { rem: vec![0; 256], from: vec![Writer::Other; 256], prem: [0; 8], pend_w: vec![0; 256], pend_r: vec![0; 256] };
    let mut into: Vec<Option<State>> = vec![None; n];
    into[0] = Some(empty);
    let mut work: Vec<usize> = vec![0];
    while let Some(j) = work.pop() {
        let mut s = into[j].clone().unwrap();
        let i = &code[j];
        let u = uses(i);
        let c = i.ctl;
        let at = |what: &str| format!("{j:#06x}: {what} ({:?})", i.op);
        if c.wait != 0 && matches!(i.op, OpR::TtuSt { .. } | OpR::TtuGo | OpR::TtuLd { .. }) {
            // nvdisasm refuses it.
            return Err(at("waits inside a session with the ray tracing cores"));
        }
        for m in s.pend_w.iter_mut().chain(s.pend_r.iter_mut()) {
            *m &= !c.wait;
        }
        for &r in &u.reads {
            let early = s.rem[r as usize].saturating_sub(allowance(s.from[r as usize], &i.op));
            if early > 0 {
                return Err(at(&format!("reads R{r} {early} cycles early")));
            }
            if s.pend_w[r as usize] != 0 {
                return Err(at(&format!("reads R{r} without waiting on its scoreboard")));
            }
        }
        for &p in &u.pred_reads {
            if s.prem[p as usize] > 0 {
                return Err(at(&format!("reads P{p} {} cycles early", s.prem[p as usize])));
            }
        }
        let var = i.op.variable_latency();
        let lat = latency(&i.op);
        for &r in &u.writes {
            let r = r as usize;
            if s.pend_w[r] != 0 || s.pend_r[r] != 0 {
                return Err(at(&format!("overwrites R{r} while a late op still owns it")));
            }
            if s.rem[r] > MMA_EXTRA + overwrite_allowance(i) {
                return Err(at(&format!("write to R{r} could land before the earlier one")));
            }
        }
        if var {
            if c.wr == 7 && !u.writes.is_empty() {
                return Err(at("late result without a write scoreboard"));
            }
            if c.stall < 2 {
                return Err(at("sets a scoreboard with stall < 2"));
            }
            for &r in &u.writes {
                s.pend_w[r as usize] |= 1 << c.wr;
                s.rem[r as usize] = 0;
                s.from[r as usize] = Writer::Other;
            }
            if c.rd != 7 {
                for &r in &u.reads {
                    s.pend_r[r as usize] |= 1 << c.rd;
                }
            }
        } else {
            for &r in &u.writes {
                s.rem[r as usize] = lat + MMA_EXTRA;
                s.from[r as usize] = writer(&i.op);
            }
        }
        for &p in &u.pred_writes {
            s.prem[p as usize] = PRED_LATENCY;
        }
        for x in s.rem.iter_mut().chain(s.prem.iter_mut()) {
            *x = x.saturating_sub(c.stall);
        }
        let mut next = Vec::new();
        match i.op {
            OpR::Exit | OpR::ExitWith { .. } if i.pred == PT => {}
            OpR::Bra { rel } => {
                next.push((j as i64 + 1 + rel / 16) as usize);
                if i.pred != PT {
                    next.push(j + 1);
                }
            }
            _ => next.push(j + 1),
        }
        for k in next {
            if k >= n {
                return Err(at("falls off the end"));
            }
            match &mut into[k] {
                Some(old) => {
                    if old.join(&s) {
                        work.push(k);
                    }
                }
                slot => {
                    *slot = Some(s.clone());
                    work.push(k);
                }
            }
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

/// Global (0) or shared (1) memory, and whether the op writes it.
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
        _ => None,
    }
}

/// List scheduling inside each basic block: instructions move earlier when their
/// inputs are ready, longest remaining path first, so independent work fills the
/// cycles a dependent chain would stall. Register, predicate and memory order is kept
/// (physical registers, after allocation). Block boundaries and branches stay put, so
/// branch offsets do not change.
pub fn reorder(code: Vec<Instr>, load_latency: u32) -> Vec<Instr> {
    let targets = labels(&code);
    let mut out = Vec::with_capacity(code.len());
    let mut start = 0;
    while start < code.len() {
        if pinned(&code[start]) {
            out.push(code[start]);
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < code.len() && !pinned(&code[end]) && !targets.contains(&end) {
            end += 1;
        }
        out.extend(reorder_block(&code[start..end], load_latency));
        start = end;
    }
    out
}

fn reorder_block(b: &[Instr], load_latency: u32) -> Vec<Instr> {
    let g: Vec<Node> = b
        .iter()
        .map(|i| {
            let u = uses(i);
            Node {
                reads: u.reads.iter().map(|&r| r as u64).collect(),
                writes: u.writes.iter().map(|&r| r as u64).collect(),
                pred_reads: u.pred_reads.iter().map(|&p| p as u64).collect(),
                pred_writes: u.pred_writes.iter().map(|&p| p as u64).collect(),
                predicated: i.pred != PT,
                mem: memory(&i.op),
                lat: expected_latency(&i.op, load_latency),
            }
        })
        .collect();
    order(&g).into_iter().map(|i| b[i]).collect()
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

fn build_dag(g: &[Node]) -> (Vec<Vec<(usize, u32)>>, Vec<usize>, Vec<u32>) {
    let n = g.len();
    // succ[i]: (j, cycles j must wait after i issues).
    let mut succ: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut preds = vec![0usize; n];
    let hit = |a: &[u64], b: &[u64]| a.iter().any(|x| b.contains(x));
    for j in 0..n {
        for i in 0..j {
            let (x, y) = (&g[i], &g[j]);
            let raw_r = hit(&y.reads, &x.writes);
            let raw_p = hit(&y.pred_reads, &x.pred_writes);
            let war = hit(&y.writes, &x.reads) || hit(&y.pred_writes, &x.pred_reads);
            let waw = hit(&y.writes, &x.writes) || hit(&y.pred_writes, &x.pred_writes);
            let mem = match (x.mem, y.mem) {
                (Some((si, wi)), Some((sj, wj))) => si == sj && (wi || wj),
                _ => false,
            };
            // A predicated write keeps the old value in other lanes: it reads it too.
            let partial = y.predicated && hit(&y.writes, &x.writes);
            if raw_r || raw_p || war || waw || mem || partial {
                let lat = if raw_p {
                    PRED_LATENCY as u32
                } else if raw_r || partial {
                    x.lat
                } else {
                    1
                };
                succ[i].push((j, lat));
                preds[j] += 1;
            }
        }
    }
    // Priority: the longest latency path from each instruction to the block's end.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        height[i] = succ[i].iter().map(|&(j, l)| l + height[j]).max().unwrap_or(0) + 1;
    }
    (succ, preds, height)
}

/// The issue order for one basic block (a permutation of `0..g.len()`).
pub fn order(g: &[Node]) -> Vec<usize> {
    let n = g.len();
    if n < 2 {
        return (0..n).collect();
    }
    let (succ, mut preds, height) = build_dag(g);
    let mut earliest = vec![0u32; n];
    let mut done = vec![false; n];
    let mut out = Vec::with_capacity(n);
    let mut t = 0u32;
    while out.len() < n {
        let ready = (0..n).filter(|&i| !done[i] && preds[i] == 0);
        // Among those ready, the ones that can issue now; else the soonest.
        let pick = ready
            .clone()
            .filter(|&i| earliest[i] <= t)
            .max_by_key(|&i| (height[i], core::cmp::Reverse(i)))
            .or_else(|| ready.min_by_key(|&i| (earliest[i], core::cmp::Reverse(height[i]), i)))
            .unwrap();
        t = t.max(earliest[pick]) + 1;
        done[pick] = true;
        out.push(pick);
        for &(j, l) in &succ[pick] {
            preds[j] -= 1;
            earliest[j] = earliest[j].max(t - 1 + l);
        }
    }
    out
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
    let (succ, mut preds, height) = build_dag(g);
    let mut rem_r: BTreeMap<u64, usize> = BTreeMap::new();
    let mut rem_p: BTreeMap<u64, usize> = BTreeMap::new();
    for &r in live_out_r {
        *rem_r.entry(r).or_insert(0) += 1;
    }
    for &p in live_out_p {
        *rem_p.entry(p).or_insert(0) += 1;
    }
    for nd in g {
        for &r in &nd.reads {
            *rem_r.entry(r).or_insert(0) += 1;
        }
        for &p in &nd.pred_reads {
            *rem_p.entry(p).or_insert(0) += 1;
        }
    }
    // Live entering the block: read here (or live-out) before being written here.
    let (mut written_r, mut written_p) = (BTreeSet::new(), BTreeSet::new());
    let (mut cur_r, mut cur_p) = (BTreeSet::new(), BTreeSet::new());
    for nd in g {
        for &r in &nd.reads {
            if !written_r.contains(&r) {
                cur_r.insert(r);
            }
        }
        for &p in &nd.pred_reads {
            if !written_p.contains(&p) {
                cur_p.insert(p);
            }
        }
        for &r in &nd.writes {
            written_r.insert(r);
        }
        for &p in &nd.pred_writes {
            written_p.insert(p);
        }
    }
    for &r in live_out_r {
        if !written_r.contains(&r) {
            cur_r.insert(r);
        }
    }
    for &p in live_out_p {
        if !written_p.contains(&p) {
            cur_p.insert(p);
        }
    }
    let delta = |i: usize, cur_r: &BTreeSet<u64>, cur_p: &BTreeSet<u64>, rem_r: &BTreeMap<u64, usize>, rem_p: &BTreeMap<u64, usize>| -> (i32, i32) {
        let nd = &g[i];
        let step = |reads: &[u64], writes: &[u64], cur: &BTreeSet<u64>, rem: &BTreeMap<u64, usize>| -> i32 {
            let mut kill = BTreeSet::new();
            for &x in reads {
                let cnt = reads.iter().filter(|&&y| y == x).count();
                if rem.get(&x).copied().unwrap_or(0) == cnt && cur.contains(&x) {
                    kill.insert(x);
                }
            }
            let mut add = BTreeSet::new();
            for &x in writes {
                if (!cur.contains(&x) || kill.contains(&x)) && rem.get(&x).copied().unwrap_or(0) > 0 {
                    add.insert(x);
                }
            }
            add.len() as i32 - kill.len() as i32
        };
        (
            step(&nd.reads, &nd.writes, cur_r, rem_r),
            step(&nd.pred_reads, &nd.pred_writes, cur_p, rem_p),
        )
    };
    let mut earliest = vec![0u32; n];
    let mut done = vec![false; n];
    let mut out = Vec::with_capacity(n);
    let mut t = 0u32;
    while out.len() < n {
        let tot_r = cur_r.len() + live_through_r;
        let tot_p = cur_p.len() + live_through_p;
        let pick = (0..n)
            .filter(|&i| !done[i] && preds[i] == 0)
            .min_by_key(|&i| {
                let (dr, dp) = delta(i, &cur_r, &cur_p, &rem_r, &rem_p);
                let p_over = dp > 0 && tot_p as i32 + dp > pred_limit as i32;
                let r_over = dr > 0 && tot_r as i32 + dr > reg_limit as i32;
                let wait = earliest[i] > t;
                if tot_r >= reg_limit || r_over || p_over {
                    (p_over, r_over, dr.max(0), dr, dp, wait, core::cmp::Reverse(0u32), i as u32, i)
                } else {
                    (false, false, 0, 0, 0, wait, core::cmp::Reverse(height[i]), earliest[i], i)
                }
            })
            .unwrap();
        t = t.max(earliest[pick]) + 1;
        done[pick] = true;
        out.push(pick);
        let nd = &g[pick];
        for &r in &nd.reads {
            if let Some(c) = rem_r.get_mut(&r) {
                *c -= 1;
                if *c == 0 {
                    cur_r.remove(&r);
                }
            }
        }
        for &p in &nd.pred_reads {
            if let Some(c) = rem_p.get_mut(&p) {
                *c -= 1;
                if *c == 0 {
                    cur_p.remove(&p);
                }
            }
        }
        for &r in &nd.writes {
            if rem_r.get(&r).copied().unwrap_or(0) > 0 {
                cur_r.insert(r);
            }
        }
        for &p in &nd.pred_writes {
            if rem_p.get(&p).copied().unwrap_or(0) > 0 {
                cur_p.insert(p);
            }
        }
        for &(j, l) in &succ[pick] {
            preds[j] -= 1;
            earliest[j] = earliest[j].max(t - 1 + l);
        }
    }
    out
}
