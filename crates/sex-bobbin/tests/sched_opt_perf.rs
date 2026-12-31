// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Verification, adversarial soundness proofs, GPU cycle-model BEFORE vs AFTER
//! comparisons, and `--release` compile-time microbenchmarks for Bobbin's SM86
//! instruction scheduler (`sched::reorder`, `sched::schedule`, `sched::verify`).

use sex_bobbin::imma::{self, Mma};
use sex_bobbin::samples;
use sex_bobbin::sched::{
    self, latency, order, pinned_op, reg_count, reorder, schedule, verify, Node, LOAD_LATENCY,
    PRED_LATENCY,
};
use sex_bobbin::sm86::{self, Cmp, Ctl, Instr, Mem, Mufu, Op, OpR, Pred, Src, PT, RZ};
use sex_bobbin::spirv::words_from_bytes;
use sex_bobbin::tensor::{
    emit_hmma_tile_kernel, gqa_attention_score_spv, plan_sm86_tile, swiglu_spv, QuantFormat,
    Sm86Limits,
};
use sex_bobbin::{compile, compile_graphics, compile_with, Kernel, Options};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Verbatim origin/master baseline implementations for exact BEFORE vs AFTER
// ---------------------------------------------------------------------------

const BASE_MMA_EXTRA: u8 = 2;
const BASE_WR_SBS: [u8; 4] = [0, 1, 2, 3];
const BASE_RD_SBS: [u8; 2] = [4, 5];
const BASE_ALL_SBS: u8 = 0x3f;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseWriter {
    Fp32,
    Mma,
    Other,
}

fn base_writer(op: &Op) -> BaseWriter {
    match op {
        OpR::Fadd { .. } | OpR::Fmul { .. } | OpR::Ffma { .. } | OpR::Fswzadd { .. } => {
            BaseWriter::Fp32
        }
        OpR::Hmma16816 { .. } | OpR::Imma16832 { .. } => BaseWriter::Mma,
        _ => BaseWriter::Other,
    }
}

fn base_allowance(from: BaseWriter, reader: &Op) -> u8 {
    match (from, base_writer(reader)) {
        (BaseWriter::Fp32, BaseWriter::Fp32) => BASE_MMA_EXTRA + 1,
        (BaseWriter::Mma, _) => BASE_MMA_EXTRA,
        (_, BaseWriter::Mma) => 0,
        _ => BASE_MMA_EXTRA,
    }
}

fn base_overwrite_allowance(i: &Instr) -> u8 {
    if i.op.variable_latency() {
        0
    } else if matches!(i.op, OpR::ImadWide { .. } | OpR::ImadWideCb { .. }) {
        2
    } else {
        latency(&i.op) - 1
    }
}

fn base_is_fence<R>(op: &OpR<R>) -> bool {
    matches!(op, OpR::Membar { .. } | OpR::Errbar | OpR::CctlIvall)
}

fn base_is_control(op: &Op) -> bool {
    matches!(
        op,
        OpR::Bra { .. }
            | OpR::Exit
            | OpR::ExitWith { .. }
            | OpR::Kil
            | OpR::Bsync { .. }
            | OpR::Break { .. }
            | OpR::BarSync
    ) || base_is_fence(op)
}

fn base_min_stall(op: &Op) -> u8 {
    if matches!(op, OpR::Membar { .. } | OpR::TtuOpen { .. }) {
        6
    } else if matches!(op, OpR::TtuFuse { .. }) {
        4
    } else if base_is_control(op) {
        5
    } else if op.variable_latency() {
        2
    } else {
        1
    }
}

fn base_yield_for(stall: u8, op: &Op) -> bool {
    (1..=4).contains(&stall) || (base_is_control(op) && stall < 15)
}

struct BaseUses {
    reads: Vec<u8>,
    writes: Vec<u8>,
    pred_reads: Vec<Pred>,
    pred_writes: Vec<Pred>,
}

fn base_uses(i: &Instr) -> BaseUses {
    let mut u = BaseUses {
        reads: Vec::new(),
        writes: Vec::new(),
        pred_reads: Vec::new(),
        pred_writes: Vec::new(),
    };
    i.op.regs(&mut |r, def, w| {
        if r == RZ {
            return;
        }
        for k in 0..w {
            if def {
                u.writes.push(r + k);
            } else {
                u.reads.push(r + k);
            }
        }
    });
    if let OpR::ExitWith { results } = i.op {
        u.reads.extend(0..results);
    }
    if i.pred != PT {
        u.pred_reads.push(i.pred);
    }
    i.op.preds(&mut |p, def| {
        if p != PT {
            if def {
                u.pred_writes.push(p);
            } else {
                u.pred_reads.push(p);
            }
        }
    });
    u
}

fn base_labels(code: &[Instr]) -> BTreeSet<usize> {
    let mut s = BTreeSet::new();
    for (n, i) in code.iter().enumerate() {
        if let OpR::Bra { rel } = i.op {
            s.insert((n as i64 + 1 + rel / 16) as usize);
        }
    }
    s
}

fn base_move_branches(code: &[Instr], at: &[usize], out: &mut [Instr]) {
    for (j, i) in code.iter().enumerate() {
        if let OpR::Bra { rel } | OpR::Bssy { rel, .. } = i.op {
            let to = at[(j as i64 + 1 + rel / 16) as usize];
            if let OpR::Bra { rel } | OpR::Bssy { rel, .. } = &mut out[at[j]].op {
                *rel = (to as i64 - at[j] as i64 - 1) * 16;
            }
        }
    }
}

fn base_pad_long_latency(code: Vec<Instr>) -> Vec<Instr> {
    let n = code.len();
    let mut insert_after = vec![false; n];
    for j in 0..n.saturating_sub(1) {
        if !code[j].op.variable_latency() && latency(&code[j].op) > 15 {
            let w = base_uses(&code[j]).writes;
            let next = base_uses(&code[j + 1]);
            if next.reads.iter().chain(next.writes.iter()).any(|r| w.contains(r)) {
                insert_after[j] = true;
            }
        }
    }
    if !insert_after.iter().any(|&b| b) {
        return code;
    }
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
    base_move_branches(&code, &at, &mut out);
    out
}

/// Verbatim `origin/master` `sched::schedule`.
fn schedule_baseline(code: Vec<Instr>) -> Vec<Instr> {
    let mut code = base_pad_long_latency(code);
    let n = code.len();
    let targets = base_labels(&code);
    let mut ready = [0u32; 256];
    let mut pready = [0u32; 8];
    let mut pend_w = [0u8; 256];
    let mut pend_r = [0u8; 256];
    let (mut wr_next, mut rd_next) = (0usize, 0usize);
    let mut prod = [usize::MAX; 256];
    let mut pprod = [usize::MAX; 8];
    let mma = code.iter().any(|i| base_writer(&i.op) == BaseWriter::Mma);
    let mut t = 0u32;
    for j in 0..n {
        let u = base_uses(&code[j]);
        let lat = latency(&code[j].op) as u32;
        let var = code[j].op.variable_latency();
        let mut need = if j == 0 { 0 } else { t + base_min_stall(&code[j - 1].op) as u32 };
        let mut wait = 0u8;
        let max_ready = ready.iter().chain(pready.iter()).copied().max().unwrap_or(0)
            + if mma { BASE_MMA_EXTRA as u32 } else { 0 };
        if targets.contains(&j) {
            need = need.max(max_ready);
            wait = BASE_ALL_SBS;
        }
        if matches!(code[j].op, OpR::CctlIvall | OpR::TtuOpen { .. }) {
            wait = BASE_ALL_SBS;
        }
        if j > 0 && matches!(code[j - 1].op, OpR::Bra { .. }) {
            need = need.max(max_ready);
        }
        for &r in &u.reads {
            let r = r as usize;
            let from = if prod[r] == usize::MAX {
                BaseWriter::Mma
            } else {
                base_writer(&code[prod[r]].op)
            };
            need = need.max(
                (ready[r] + BASE_MMA_EXTRA as u32)
                    .saturating_sub(base_allowance(from, &code[j].op) as u32),
            );
            wait |= pend_w[r];
        }
        for &r in &u.writes {
            let r = r as usize;
            need = need.max(ready[r].saturating_sub(base_overwrite_allowance(&code[j]) as u32));
            wait |= pend_w[r] | pend_r[r];
        }
        for &p in &u.pred_reads {
            need = need.max(pready[p as usize]);
        }
        if j > 0 {
            let st = (need - t).min(15) as u8;
            code[j - 1].ctl.stall = st;
            code[j - 1].ctl.yield_ = base_yield_for(st, &code[j - 1].op);
            t += st as u32;
            let mut excess = need.saturating_sub(t);
            let floor = u
                .reads
                .iter()
                .chain(u.writes.iter())
                .map(|&r| prod[r as usize])
                .filter(|&p| p != usize::MAX)
                .max()
                .unwrap_or(0);
            let mut m = j - 1;
            while excess > 0 && m > floor {
                m -= 1;
                let add = (15 - code[m].ctl.stall as u32).min(excess);
                if add == 0 {
                    continue;
                }
                code[m].ctl.stall += add as u8;
                code[m].ctl.yield_ = base_yield_for(code[m].ctl.stall, &code[m].op);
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
        if wait != 0 {
            for m in pend_w.iter_mut().chain(pend_r.iter_mut()) {
                *m &= !wait;
            }
        }
        let mut c = Ctl { stall: 0, yield_: false, wr: 7, rd: 7, wait, reuse: 0 };
        if var {
            if !u.writes.is_empty() {
                c.wr = BASE_WR_SBS[wr_next % BASE_WR_SBS.len()];
                wr_next += 1;
                for &r in &u.writes {
                    pend_w[r as usize] |= 1 << c.wr;
                    ready[r as usize] = t;
                }
            }
            if !u.reads.is_empty() {
                c.rd = BASE_RD_SBS[rd_next % BASE_RD_SBS.len()];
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
        last.ctl.stall = base_min_stall(&last.op);
        last.ctl.yield_ = base_yield_for(last.ctl.stall, &last.op);
    }
    code
}

/// Verbatim `origin/master` `sched::reorder`.
fn reorder_baseline(code: Vec<Instr>, load_latency: u32) -> Vec<Instr> {
    let targets = base_labels(&code);
    let mut out = Vec::with_capacity(code.len());
    let mut start = 0;
    while start < code.len() {
        if pinned_op(&code[start].op) {
            out.push(code[start]);
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < code.len() && !pinned_op(&code[end].op) && !targets.contains(&end) {
            end += 1;
        }
        let b = &code[start..end];
        let g: Vec<Node> = b
            .iter()
            .map(|i| {
                let u = base_uses(i);
                let mut nd = Node::new(&i.op, load_latency);
                nd.reads = u.reads.iter().map(|&r| r as u64).collect();
                nd.writes = u.writes.iter().map(|&r| r as u64).collect();
                nd.pred_reads = u.pred_reads.iter().map(|&p| p as u64).collect();
                nd.pred_writes = u.pred_writes.iter().map(|&p| p as u64).collect();
                nd.predicated = i.pred != PT;
                nd
            })
            .collect();
        out.extend(order(&g).into_iter().map(|idx| b[idx]));
        start = end;
    }
    out
}

#[derive(Clone, PartialEq, Eq)]
struct BaseState {
    rem: Vec<u8>,
    from: Vec<BaseWriter>,
    prem: [u8; 8],
    pend_w: Vec<u8>,
    pend_r: Vec<u8>,
}

impl BaseState {
    fn join(&mut self, o: &BaseState) -> bool {
        let before = self.clone();
        for k in 0..256 {
            self.rem[k] = self.rem[k].max(o.rem[k]);
            if self.from[k] != o.from[k] {
                self.from[k] = BaseWriter::Other;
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

/// Verbatim `origin/master` `sched::verify` (independent oracle proving zero check weakening).
fn verify_baseline(code: &[Instr]) -> Result<(), String> {
    let n = code.len();
    let empty = BaseState {
        rem: vec![0; 256],
        from: vec![BaseWriter::Other; 256],
        prem: [0; 8],
        pend_w: vec![0; 256],
        pend_r: vec![0; 256],
    };
    let mut into: Vec<Option<BaseState>> = vec![None; n];
    into[0] = Some(empty);
    let mut work: Vec<usize> = vec![0];
    while let Some(j) = work.pop() {
        let mut s = into[j].clone().unwrap();
        let i = &code[j];
        let u = base_uses(i);
        let c = i.ctl;
        let at = |what: &str| format!("{j:#06x}: {what} ({:?})", i.op);
        if c.wait != 0 && matches!(i.op, OpR::TtuSt { .. } | OpR::TtuGo | OpR::TtuLd { .. }) {
            return Err(at("waits inside a session with the ray tracing cores"));
        }
        for m in s.pend_w.iter_mut().chain(s.pend_r.iter_mut()) {
            *m &= !c.wait;
        }
        for &r in &u.reads {
            let early =
                s.rem[r as usize].saturating_sub(base_allowance(s.from[r as usize], &i.op));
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
            if s.rem[r] > BASE_MMA_EXTRA + base_overwrite_allowance(i) {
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
                s.from[r as usize] = BaseWriter::Other;
            }
            if c.rd != 7 {
                for &r in &u.reads {
                    s.pend_r[r as usize] |= 1 << c.rd;
                }
            }
        } else {
            for &r in &u.writes {
                s.rem[r as usize] = lat + BASE_MMA_EXTRA;
                s.from[r as usize] = base_writer(&i.op);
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

// ---------------------------------------------------------------------------
// Ampere SM86 Single-Warp Cycle & Scoreboard-Aliasing Model
// (matches scripts/satin_ptxas_compare.py latencies + exact false-wait tracking)
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy, Debug)]
struct CycleMetrics {
    instrs: usize,
    fixed_stalls: u64,
    warp_latency: u64,
    false_sb_wait: u64,
    sb_waits: u64,
    sb_wait_bits: u64,
    rd_sb_waits: u64,
    all_sbs_waits: u64,
    nop_count: u64,
}

fn sim_var_lat(op: &Op) -> u64 {
    match op {
        OpR::Ldg { .. }
        | OpR::Atomg { .. }
        | OpR::AtomgCas { .. }
        | OpR::Tex { .. }
        | OpR::Suld { .. }
        | OpR::Suatom { .. } => 400,
        OpR::Ldl { .. } => 100,
        OpR::Lds { .. } | OpR::Atoms { .. } | OpR::AtomsCas { .. } | OpR::ShflBfly { .. } | OpR::Shfl { .. } => 30,
        _ => 20,
    }
}

fn strip_tail(code: &[Instr]) -> &[Instr] {
    let mut n = code.len();
    while n > 0 {
        match code[n - 1].op {
            OpR::Nop if code[n - 1].ctl.stall == 0 => n -= 1,
            OpR::Bra { rel: -16 } if code[n - 1].ctl.stall == 0 => n -= 1,
            _ => break,
        }
    }
    &code[..n]
}

fn strip_ctl(code: &[Instr]) -> Vec<Instr> {
    code.iter()
        .map(|i| Instr { ctl: Ctl::fixed(15), ..*i })
        .collect()
}

fn measure_cycles(code: &[Instr]) -> CycleMetrics {
    let body = strip_tail(code);
    let mut m = CycleMetrics { instrs: body.len(), ..Default::default() };
    let mut sb_ready = [0u64; 6];
    let mut reg_w_ready = [0u64; 256];
    let mut reg_r_ready = [0u64; 256];
    let mut t = 0u64;
    let mut end = 0u64;

    for i in body {
        let u = base_uses(i);
        let c = i.ctl;
        if matches!(i.op, OpR::Nop) {
            m.nop_count += 1;
        }
        m.fixed_stalls += c.stall as u64;
        if c.wait != 0 {
            m.sb_waits += 1;
            m.sb_wait_bits += c.wait.count_ones() as u64;
            if (c.wait & 0x30) != 0 {
                m.rd_sb_waits += 1;
            }
            if c.wait == BASE_ALL_SBS {
                m.all_sbs_waits += 1;
            }
        }
        // True earliest cycle required by `i`'s actual register dependencies.
        let mut true_need = t;
        if matches!(i.op, OpR::CctlIvall | OpR::TtuOpen { .. }) {
            for &r in &sb_ready {
                true_need = true_need.max(r);
            }
        } else {
            for &r in &u.reads {
                true_need = true_need.max(reg_w_ready[r as usize]);
            }
            for &r in &u.writes {
                true_need = true_need.max(reg_w_ready[r as usize]).max(reg_r_ready[r as usize]);
            }
        }

        let mut at = t;
        for sb in 0..6 {
            if (c.wait >> sb) & 1 != 0 {
                at = at.max(sb_ready[sb]);
            }
        }
        if at > true_need {
            m.false_sb_wait += at - true_need;
        }
        if c.wr < 6 {
            let done = at + sim_var_lat(&i.op);
            sb_ready[c.wr as usize] = sb_ready[c.wr as usize].max(done);
            for &r in &u.writes {
                reg_w_ready[r as usize] = reg_w_ready[r as usize].max(done);
            }
        }
        if c.rd < 6 {
            let done = at + 10;
            sb_ready[c.rd as usize] = sb_ready[c.rd as usize].max(done);
            for &r in &u.reads {
                reg_r_ready[r as usize] = reg_r_ready[r as usize].max(done);
            }
        }
        t = at + c.stall as u64;
        end = end.max(t);
    }
    m.warp_latency = end.max(sb_ready.into_iter().max().unwrap_or(0));
    m
}

// ---------------------------------------------------------------------------
// Corpus helper (all 50 real SPIR-V shaders)
// ---------------------------------------------------------------------------

enum ShaderKind {
    Compute,
    ComputeRayCores,
    Graphics,
}

fn real_shader_corpus() -> Vec<(&'static str, ShaderKind, Vec<u32>)> {
    let spv = |b: &[u8]| words_from_bytes(b).unwrap();
    vec![
        ("matrices", ShaderKind::Compute, samples::matrices()),
        ("math", ShaderKind::Compute, samples::math()),
        ("vector_index", ShaderKind::Compute, samples::vector_index()),
        ("function_branches", ShaderKind::Compute, samples::function_branches()),
        ("buffer_vectors", ShaderKind::Compute, samples::buffer_vectors()),
        ("buffer_atomics", ShaderKind::Compute, samples::buffer_atomics()),
        ("pointer_steps", ShaderKind::Compute, samples::pointer_steps()),
        ("image_sample", ShaderKind::Compute, samples::image_sample()),
        ("image_separate", ShaderKind::Compute, samples::image_separate()),
        ("image_store", ShaderKind::Compute, samples::image_store()),
        ("texture_shapes", ShaderKind::Compute, samples::texture_shapes()),
        ("texture_store", ShaderKind::Compute, samples::texture_store()),
        ("texture_atomics", ShaderKind::Compute, samples::texture_atomics()),
        ("texture_gradients", ShaderKind::Compute, samples::texture_gradients()),
        ("texture_formats", ShaderKind::Compute, samples::texture_formats()),
        ("texture_speed", ShaderKind::Compute, samples::texture_speed()),
        ("copy_words", ShaderKind::Compute, samples::copy_words()),
        ("ray_queries", ShaderKind::Compute, samples::ray_queries()),
        ("ray_closest", ShaderKind::Compute, samples::ray_closest()),
        ("ray_slots", ShaderKind::Compute, samples::ray_slots()),
        ("ray_picture", ShaderKind::Compute, samples::ray_picture()),
        ("ray_speed", ShaderKind::Compute, samples::ray_speed()),
        ("requests", ShaderKind::Compute, samples::requests()),
        ("shared_tree", ShaderKind::Compute, samples::shared_tree()),
        ("ray_queries_cores", ShaderKind::ComputeRayCores, samples::ray_queries()),
        ("ray_closest_cores", ShaderKind::ComputeRayCores, samples::ray_closest()),
        ("ray_picture_cores", ShaderKind::ComputeRayCores, samples::ray_picture()),
        ("ray_speed_cores", ShaderKind::ComputeRayCores, samples::ray_speed()),
        ("scene_vert", ShaderKind::Graphics, samples::scene_vert()),
        ("scene_frag", ShaderKind::Graphics, samples::scene_frag()),
        ("poster_frag", ShaderKind::Graphics, samples::poster_frag()),
        ("resolve_vert", ShaderKind::Graphics, samples::resolve_vert()),
        ("resolve_frag", ShaderKind::Graphics, samples::resolve_frag()),
        ("targets_frag", ShaderKind::Graphics, samples::targets_frag()),
        ("textured_frag", ShaderKind::Graphics, samples::textured_frag()),
        ("zebra_add", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/add.spv"))),
        ("zebra_attention", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/attention.spv"))),
        ("zebra_copy", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/copy.spv"))),
        ("zebra_dequant_q4k", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/dequant_q4k.spv"))),
        ("zebra_kv_store", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/kv_store.spv"))),
        ("zebra_matvec_a4", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/matvec_a4.spv"))),
        ("zebra_matvec_affine", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/matvec_affine.spv"))),
        ("zebra_matvec_q4k", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv"))),
        ("zebra_matvec_q6k", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/matvec_q6k.spv"))),
        ("zebra_rms_norm", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv"))),
        ("zebra_rope", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/rope.spv"))),
        ("zebra_silu_mul", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/silu_mul.spv"))),
        ("zebra_softmax", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/zebra/softmax.spv"))),
        ("regress_pred_copy", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/regress/pred_copy_in_loop.spv"))),
        ("regress_unroll_fold", ShaderKind::Compute, spv(include_bytes!("../../sex-satin/tests/regress/unroll_fold_fuse.spv"))),
    ]
}

fn compile_shader(kind: &ShaderKind, words: &[u32]) -> Kernel {
    match kind {
        ShaderKind::Compute => compile(words).unwrap(),
        ShaderKind::ComputeRayCores => {
            compile_with(words, &Options { ray_cores: true, ..Options::default() }).unwrap()
        }
        ShaderKind::Graphics => compile_graphics(words, &Options::default()).unwrap(),
    }
}

fn stats_us(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    (samples[0], samples[n / 2], samples[(n * 99) / 100])
}

fn bench_us<F: FnMut()>(warmup: usize, runs: usize, mut f: F) -> (f64, f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    stats_us(times)
}

// ---------------------------------------------------------------------------
// 1. Adversarial synthetic soundness & optimization proofs
// ---------------------------------------------------------------------------

#[test]
fn adversarial_hmma_interleaved_alu_and_double_buffered_imma() {
    // Case A: HMMA -> independent MOV R10 -> FADD reading BOTH R0 (HMMA, 24c) and R10 (MOV, 5c).
    // The old `schedule_baseline` raised `floor` to `prod[R10]` (the MOV), blocking stretch of HMMA
    // and failing `verify`! Our per-register unready floor stretches HMMA cleanly and passes both verifiers.
    let raw_interleaved = vec![
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Mov { d: 10, s: Src::Imm(0x3f80_0000) }),
        Instr::new(Op::Fadd { d: 12, a: 0, b: Src::Reg(10), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let bad_before = schedule_baseline(raw_interleaved.clone());
    assert!(
        verify_baseline(&bad_before).is_err(),
        "baseline scheduler is known to under-stretch HMMA when an ALU consumer intervenes"
    );
    let fixed_after = schedule(raw_interleaved.clone());
    verify(&fixed_after).unwrap();
    verify_baseline(&fixed_after).unwrap();
    assert_eq!(reg_count(&fixed_after), reg_count(&raw_interleaved));

    // Case A2: Conditional HMMA merge where Path 1 (HMMA -> BRA k) joins Path 2 (R0 untouched),
    // downgrading Writer::Mma -> Writer::Other at merge k while BRA is already saturated at stall 15.
    // `cfg_finalize`'s join_def stretch must walk past saturated BRA to stretch HMMA itself.
    let cond_hmma_merge = vec![
        Instr { pred: 0, pred_not: false, ..Instr::new(Op::Bra { rel: 32 }) }, // -> idx 3
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Bra { rel: 0 }), // -> idx 3
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Exit),
    ];
    let sched_cond_hmma = schedule(cond_hmma_merge.clone());
    verify(&sched_cond_hmma).unwrap();
    verify_baseline(&sched_cond_hmma).unwrap();
    assert_eq!(reg_count(&sched_cond_hmma), reg_count(&cond_hmma_merge));

    // Case A3: Fallthrough conditional HMMA -> HMMA merge (pad_long_latency inserts NOP + rewrites BRA)
    let cond_hmma_fall = vec![
        Instr { pred: 0, pred_not: false, ..Instr::new(Op::Bra { rel: 16 }) }, // -> idx 2
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Hmma16816 { d: 0, a: 4, b: 8, c: 0 }),
        Instr::new(Op::Exit),
    ];
    let sched_cond_fall = schedule(cond_hmma_fall.clone());
    verify(&sched_cond_fall).unwrap();
    verify_baseline(&sched_cond_fall).unwrap();
    assert_eq!(reg_count(&sched_cond_fall), reg_count(&cond_hmma_fall));

    // Case B: Double-buffered 4-step IMMA.16832 loop body (two register banks A/B).
    let mut raw_imma = Vec::new();
    for s in 0..4i32 {
        let (a, b) = if s % 2 == 0 { (16u8, 20u8) } else { (24u8, 22u8) };
        let base = s * 32;
        raw_imma.push(Instr::new(Op::Ldg { d: a, addr: 6, off: base, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Ldg { d: a + 1, addr: 8, off: base, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Ldg { d: a + 2, addr: 6, off: base + 16, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Ldg { d: a + 3, addr: 8, off: base + 16, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Ldg { d: b, addr: 10, off: base, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Ldg { d: b + 1, addr: 10, off: base + 16, mem: Mem::B32 }));
        raw_imma.push(Instr::new(Op::Imma16832 { d: 12, a, b, c: 12 }));
    }
    raw_imma.push(Instr::new(Op::Stg { addr: 2, data: 12, off: 0, mem: Mem::B128 }));
    raw_imma.push(Instr::new(Op::Exit));

    let before_imma = schedule_baseline(raw_imma.clone());
    let after_imma = schedule(reorder(raw_imma.clone(), LOAD_LATENCY));
    verify(&after_imma).unwrap();
    verify_baseline(&after_imma).unwrap();
    assert_eq!(reg_count(&after_imma), reg_count(&raw_imma));
    let mb = measure_cycles(&before_imma);
    let ma = measure_cycles(&after_imma);
    assert!(
        ma.warp_latency < mb.warp_latency && ma.sb_waits < mb.sb_waits,
        "double-buffered IMMA should overlap LDG batches and slash warp latency + waits: before={mb:?} after={ma:?}"
    );
}

#[test]
fn adversarial_predicated_diamond_carry_chain_memory_aliasing_ttu_and_loops() {
    // 1. Predicated diamond + outer LDG live across branch target:
    //    Old `schedule_baseline` emits `wait = ALL_SBS` at the merge label (stalling 400c early!).
    //    New `schedule` defers `wait` until the actual FADD consumer!
    let diamond = vec![
        Instr::new(Op::Ldg { d: 10, addr: 2, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Isetp { p: 0, a: 4, b: Src::Imm(0), cmp: Cmp::Eq, signed: false, acc: PT }),
        Instr { pred: 0, pred_not: false, ..Instr::new(Op::Bra { rel: 32 }) }, // -> idx 5
        Instr { pred: 0, pred_not: true, ..Instr::new(Op::Iadd3 { d: 5, a: 5, b: Src::Imm(1), c: RZ, neg_b: false }) },
        Instr { pred: 0, pred_not: true, ..Instr::new(Op::Iadd3 { d: 5, a: 5, b: Src::Imm(2), c: RZ, neg_b: false }) },
        // idx 5 (branch target!): independent ALU before finally consuming R10
        Instr::new(Op::Imad { d: 6, a: 5, b: Src::Imm(3), c: 7, signed: false }),
        Instr::new(Op::Imad { d: 8, a: 6, b: Src::Imm(5), c: 7, signed: false }),
        Instr::new(Op::Fadd { d: 11, a: 10, b: Src::Reg(8), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let b_dia = schedule_baseline(diamond.clone());
    let a_dia = schedule(reorder(diamond.clone(), LOAD_LATENCY));
    verify(&a_dia).unwrap();
    verify_baseline(&a_dia).unwrap();
    assert_eq!(a_dia[5].ctl.wait, 0, "merge label must not stall early on outer LDG");
    assert_ne!(a_dia[7].ctl.wait, 0, "actual consumer FADD must wait on LDG scoreboard");
    assert!(measure_cycles(&a_dia).all_sbs_waits < measure_cycles(&b_dia).all_sbs_waits);

    // 2. 64-bit carry chain (Iadd3Co -> ImadX -> IsetpEx) interleaved with independent FMA/LDG
    let carry = vec![
        Instr::new(Op::Iadd3Co { d: 2, co: 1, a: 4, b: Src::Reg(6), neg_b: false }),
        Instr::new(Op::ImadX { d: 3, a: 5, b: Src::Imm(1), c: 7, not_c: false, ci: 1 }),
        Instr::new(Op::IsetpEx { p: 2, a: 3, b: Src::Reg(9), cmp: Cmp::Lt, signed: false, ci: 1 }),
        Instr::new(Op::Ffma { d: 12, a: 14, b: Src::Reg(15), c: 16 }),
        Instr::new(Op::Ffma { d: 13, a: 14, b: Src::Reg(16), c: 15 }),
        Instr::new(Op::Sel { d: 18, a: 12, b: Src::Reg(13), p: 2, not: false }),
        Instr::new(Op::Exit),
    ];
    let a_carry = schedule(reorder(carry.clone(), LOAD_LATENCY));
    verify(&a_carry).unwrap();
    verify_baseline(&a_carry).unwrap();
    // Verify Iadd3Co strictly precedes ImadX and IsetpEx, and IsetpEx precedes Sel
    let p_co = a_carry.iter().position(|i| matches!(i.op, Op::Iadd3Co { .. })).unwrap();
    let p_imadx = a_carry.iter().position(|i| matches!(i.op, Op::ImadX { .. })).unwrap();
    let p_isetp = a_carry.iter().position(|i| matches!(i.op, Op::IsetpEx { .. })).unwrap();
    let p_sel = a_carry.iter().position(|i| matches!(i.op, Op::Sel { .. })).unwrap();
    assert!(p_co < p_imadx && p_co < p_isetp && p_isetp < p_sel);

    // 3. Aliasing STG -> LDG and STS -> LDS memory ordering must never invert
    let aliasing = vec![
        Instr::new(Op::Stg { addr: 2, data: 4, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Ldg { d: 5, addr: 6, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Sts { addr: 8, data: 9, off: 0 }),
        Instr::new(Op::Lds { d: 10, addr: 11, off: 0 }),
        Instr::new(Op::Ffma { d: 12, a: 13, b: Src::Reg(14), c: 15 }),
        Instr::new(Op::Ffma { d: 16, a: 12, b: Src::Reg(14), c: 15 }),
        Instr::new(Op::Fadd { d: 17, a: 5, b: Src::Reg(10), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let a_alias = schedule(reorder(aliasing.clone(), LOAD_LATENCY));
    verify(&a_alias).unwrap();
    verify_baseline(&a_alias).unwrap();
    let p_stg = a_alias.iter().position(|i| matches!(i.op, Op::Stg { .. })).unwrap();
    let p_ldg = a_alias.iter().position(|i| matches!(i.op, Op::Ldg { .. })).unwrap();
    let p_sts = a_alias.iter().position(|i| matches!(i.op, Op::Sts { .. })).unwrap();
    let p_lds = a_alias.iter().position(|i| matches!(i.op, Op::Lds { .. })).unwrap();
    assert!(p_stg < p_ldg, "global STG -> LDG order violated");
    assert!(p_sts < p_lds, "shared STS -> LDS order violated");

    // 4. TTU ray-query session boundary: zero waits inside TtuSt/TtuGo/TtuLd
    let ttu = vec![
        Instr::new(Op::Ldg { d: 4, addr: 2, off: 0, mem: Mem::B128 }),
        Instr::new(Op::TtuOpen { dual: false }),
        Instr::new(Op::Nop),
        Instr::new(Op::TtuFuse { n: 3 }),
        Instr::new(Op::TtuSt { slot: 0x04, a: 4, b: 6 }),
        Instr::new(Op::TtuGo),
        Instr::new(Op::TtuLd { d: 8, d2: 10, slot: 0x30, close: true }),
        Instr::new(Op::Fadd { d: 12, a: 8, b: Src::Reg(9), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let a_ttu = schedule(reorder(ttu.clone(), LOAD_LATENCY));
    verify(&a_ttu).unwrap();
    verify_baseline(&a_ttu).unwrap();
    for i in &a_ttu {
        if matches!(i.op, Op::TtuSt { .. } | Op::TtuGo | Op::TtuLd { .. }) {
            assert_eq!(i.ctl.wait, 0, "TTU session op must have wait == 0");
        }
    }

    // 5. Scoreboard-pressure stress kernel: 4 concurrent LDGs + short MUFU/S2R/LDS ops.
    //    Round-robin aliases MUFU onto LDG's scoreboard (+380c false wait!).
    //    Idle-first + ETA-spread keeps short MUFU isolated from 400c LDGs!
    let sb_stress = vec![
        Instr::new(Op::Ldg { d: 10, addr: 2, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Ldg { d: 11, addr: 2, off: 4, mem: Mem::B32 }),
        Instr::new(Op::Ldg { d: 12, addr: 2, off: 8, mem: Mem::B32 }),
        Instr::new(Op::Mufu { d: 13, s: 4, f: Mufu::Rcp }),
        Instr::new(Op::Mufu { d: 14, s: 5, f: Mufu::Rsq }),
        Instr::new(Op::Fadd { d: 15, a: 13, b: Src::Reg(14), neg_b: false }),
        Instr::new(Op::Fadd { d: 16, a: 10, b: Src::Reg(11), neg_b: false }),
        Instr::new(Op::Fadd { d: 17, a: 16, b: Src::Reg(12), neg_b: false }),
        Instr::new(Op::Fadd { d: 18, a: 17, b: Src::Reg(15), neg_b: false }),
        Instr::new(Op::Exit),
    ];
    let b_sb = schedule_baseline(sb_stress.clone());
    let a_sb = schedule(sb_stress.clone());
    verify(&a_sb).unwrap();
    verify_baseline(&a_sb).unwrap();
    let mb_sb = measure_cycles(&b_sb);
    let ma_sb = measure_cycles(&a_sb);
    assert_eq!(ma_sb.false_sb_wait, 0, "ETA-aware allocator should have zero false LDG/MUFU wait");
    assert!(
        mb_sb.false_sb_wait >= 350,
        "baseline round-robin should exhibit >=350c false wait (got {})",
        mb_sb.false_sb_wait
    );

    // 6. Loop with back-edge read & write barriers
    let loop_code = vec![
        Instr::new(Op::Mov { d: 4, s: Src::Imm(0) }),
        // idx 1 (loop header)
        Instr::new(Op::Ldg { d: 6, addr: 2, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Iadd3 { d: 4, a: 4, b: Src::Imm(1), c: RZ, neg_b: false }),
        Instr::new(Op::Fadd { d: 8, a: 6, b: Src::Reg(7), neg_b: false }),
        Instr::new(Op::Stg { addr: 10, data: 8, off: 0, mem: Mem::B32 }),
        Instr::new(Op::Isetp { p: 0, a: 4, b: Src::Imm(16), cmp: Cmp::Lt, signed: false, acc: PT }),
        Instr { pred: 0, pred_not: false, ..Instr::new(Op::Bra { rel: -96 }) }, // -> idx 1
        Instr::new(Op::Exit),
    ];
    let a_loop = schedule(reorder(loop_code.clone(), LOAD_LATENCY));
    verify(&a_loop).unwrap();
    verify_baseline(&a_loop).unwrap();

    // 7. Edge & malformed inputs: empty, single Exit, out-of-range Bra, corrupt wr >= 6
    assert!(schedule(Vec::new()).is_empty());
    assert!(reorder(Vec::new(), LOAD_LATENCY).is_empty());
    assert!(verify(&[]).is_ok());
    let single = schedule(vec![Instr::new(Op::Exit)]);
    verify(&single).unwrap();
    let bad_bra = vec![Instr { ctl: Ctl::fixed(5), ..Instr::new(Op::Bra { rel: -1024 }) }];
    assert!(verify(&bad_bra).is_err());
    let bad_wr = vec![
        Instr {
            ctl: Ctl { stall: 2, yield_: true, wr: 7, rd: 7, wait: 0, reuse: 0 },
            ..Instr::new(Op::Ldg { d: 2, addr: 4, off: 0, mem: Mem::B32 })
        },
        Instr::new(Op::Exit),
    ];
    assert!(verify(&bad_wr).is_err());
}

// ---------------------------------------------------------------------------
// 2. Full 50-shader + tensor/IMMA verification, BEFORE vs AFTER cycle report,
//    and `--release` compile-time benchmarks
// ---------------------------------------------------------------------------

#[test]
fn sm86_sched_opt_corpus_proof_and_perf() {
    let corpus = real_shader_corpus();
    let mut compiled: Vec<(&'static str, Kernel)> = Vec::with_capacity(corpus.len());

    let mut tot_b_stalls = 0u64;
    let mut tot_a_stalls = 0u64;
    let mut tot_b_lat = 0u64;
    let mut tot_a_lat = 0u64;
    let mut tot_b_false = 0u64;
    let mut tot_a_false = 0u64;
    let mut tot_b_waits = 0u64;
    let mut tot_a_waits = 0u64;
    let mut tot_b_allsbs = 0u64;
    let mut tot_a_allsbs = 0u64;

    eprintln!(
        "\n{:<22} {:>5} | {:>11} {:>11} | {:>11} {:>11} | {:>9} {:>9} | {:>6}",
        "shader", "ops", "stall_B/A", "d_stall", "lat_B/A", "d_lat", "false_B/A", "allSB_B/A", "regs"
    );
    eprintln!("{}", "-".repeat(108));

    let mut raw_bodies: Vec<Vec<Instr>> = Vec::with_capacity(corpus.len());

    for (name, kind, words) in &corpus {
        let k = compile_shader(kind, words);
        // Every compiled shader must pass BOTH the new verifier AND the verbatim origin/master oracle!
        verify(&k.code).unwrap_or_else(|e| panic!("{name}: sched::verify failed: {e}"));
        verify_baseline(&k.code)
            .unwrap_or_else(|e| panic!("{name}: verbatim baseline verify failed: {e}"));
        assert_eq!(k.regs, reg_count(&k.code), "{name}: reg_count mismatch");
        assert!(
            k.code.iter().all(|i| i.ctl.reuse == 0),
            "{name}: CTL.reuse must stay 0 for nvdisasm oracle compliance"
        );

        let raw = strip_ctl(strip_tail(&k.code));
        let before = schedule_baseline(raw.clone());
        let after = schedule(raw.clone());
        verify(&after).unwrap_or_else(|e| panic!("{name}: resched verify failed: {e}"));
        verify_baseline(&after)
            .unwrap_or_else(|e| panic!("{name}: resched baseline verify failed: {e}"));
        assert_eq!(reg_count(&after), reg_count(&before), "{name}: reg_count changed");

        let mb = measure_cycles(&before);
        let ma = measure_cycles(&after);

        tot_b_stalls += mb.fixed_stalls;
        tot_a_stalls += ma.fixed_stalls;
        tot_b_lat += mb.warp_latency;
        tot_a_lat += ma.warp_latency;
        tot_b_false += mb.false_sb_wait;
        tot_a_false += ma.false_sb_wait;
        tot_b_waits += mb.sb_waits;
        tot_a_waits += ma.sb_waits;
        tot_b_allsbs += mb.all_sbs_waits;
        tot_a_allsbs += ma.all_sbs_waits;

        let notable = matches!(
            *name,
            "ray_queries"
                | "ray_picture"
                | "ray_picture_cores"
                | "shared_tree"
                | "image_sample"
                | "math"
                | "matrices"
                | "scene_vert"
                | "scene_frag"
                | "resolve_frag"
                | "texture_gradients"
                | "zebra_attention"
                | "zebra_matvec_q4k"
                | "zebra_softmax"
        );
        if notable {
            let ds = ma.fixed_stalls as i64 - mb.fixed_stalls as i64;
            let dl = ma.warp_latency as i64 - mb.warp_latency as i64;
            eprintln!(
                "{:<22} {:>5} | {:>5}/{:<5} {:>+11} | {:>5}/{:<5} {:>+11} | {:>4}/{:<4} | {:>4}/{:<4} | {:>6}",
                name,
                ma.instrs,
                mb.fixed_stalls,
                ma.fixed_stalls,
                ds,
                mb.warp_latency,
                ma.warp_latency,
                dl,
                mb.false_sb_wait,
                ma.false_sb_wait,
                mb.all_sbs_waits,
                ma.all_sbs_waits,
                k.regs,
            );
        }

        raw_bodies.push(raw);
        compiled.push((name, k));
    }

    // Also verify tensor-core IMMA/HMMA + fused LLM shaders
    let limits = Sm86Limits::rtx_3070_laptop();
    let plan = plan_sm86_tile(16, 4096, 4096, QuantFormat::Q4K, &limits);
    let extra_kernels: Vec<(&str, Kernel)> = vec![
        ("imma_k4", imma::residue_gemm_imma(4).unwrap()),
        ("hmma_tile_k4", imma::tile_mma(Mma::F16, 4).unwrap()),
        ("tensor_hmma_q4k", emit_hmma_tile_kernel(&plan)),
        ("tensor_swiglu", compile(&swiglu_spv(128)).unwrap()),
        ("tensor_gqa", compile(&gqa_attention_score_spv()).unwrap()),
    ];
    for (name, k) in &extra_kernels {
        verify(&k.code).unwrap_or_else(|e| panic!("{name}: sched::verify failed: {e}"));
        verify_baseline(&k.code)
            .unwrap_or_else(|e| panic!("{name}: baseline verify failed: {e}"));
        let raw = strip_ctl(strip_tail(&k.code));
        let mb = measure_cycles(&schedule_baseline(raw.clone()));
        let ma = measure_cycles(&schedule(raw));
        eprintln!(
            "{:<22} {:>5} | {:>5}/{:<5} {:>+11} | {:>5}/{:<5} {:>+11} | {:>4}/{:<4} | {:>4}/{:<4} | {:>6}",
            name,
            ma.instrs,
            mb.fixed_stalls,
            ma.fixed_stalls,
            ma.fixed_stalls as i64 - mb.fixed_stalls as i64,
            mb.warp_latency,
            ma.warp_latency,
            ma.warp_latency as i64 - mb.warp_latency as i64,
            mb.false_sb_wait,
            ma.false_sb_wait,
            mb.all_sbs_waits,
            ma.all_sbs_waits,
            k.regs,
        );
    }

    eprintln!("{}", "-".repeat(108));
    eprintln!(
        "TOTAL 50 SHADERS: stalls {} -> {} ({:+.1}%) | warp_lat {} -> {} ({:+.1}%) | false_sb {} -> {} ({:+.1}%) | waits {} -> {} | all_sbs {} -> {}",
        tot_b_stalls,
        tot_a_stalls,
        100.0 * (tot_a_stalls as f64 - tot_b_stalls as f64) / tot_b_stalls.max(1) as f64,
        tot_b_lat,
        tot_a_lat,
        100.0 * (tot_a_lat as f64 - tot_b_lat as f64) / tot_b_lat.max(1) as f64,
        tot_b_false,
        tot_a_false,
        100.0 * (tot_a_false as f64 - tot_b_false as f64) / tot_b_false.max(1) as f64,
        tot_b_waits,
        tot_a_waits,
        tot_b_allsbs,
        tot_a_allsbs,
    );

    assert!(
        tot_a_stalls < tot_b_stalls,
        "expected lower total fixed stalls: before={tot_b_stalls} after={tot_a_stalls}"
    );
    assert!(
        tot_a_lat < tot_b_lat,
        "expected lower total single-warp latency: before={tot_b_lat} after={tot_a_lat}"
    );
    assert!(
        tot_a_false < tot_b_false,
        "expected lower false scoreboard wait cycles: before={tot_b_false} after={tot_a_false}"
    );
    assert!(
        tot_a_allsbs < tot_b_allsbs,
        "expected fewer ALL_SBS target barriers: before={tot_b_allsbs} after={tot_a_allsbs}"
    );

    // Compile-time benchmarks (matched load, BEFORE vs AFTER across all 50 shaders)
    let (warmup, runs) = if cfg!(debug_assertions) { (0, 1) } else { (3, 15) };

    let (b_rs_min, b_rs_p50, b_rs_p99) = bench_us(warmup, runs, || {
        let mut acc = 0usize;
        for raw in &raw_bodies {
            let out = schedule_baseline(reorder_baseline(black_box(raw.clone()), LOAD_LATENCY));
            acc ^= out.len();
        }
        black_box(acc);
    });
    let (a_rs_min, a_rs_p50, a_rs_p99) = bench_us(warmup, runs, || {
        let mut acc = 0usize;
        for raw in &raw_bodies {
            let out = schedule(reorder(black_box(raw.clone()), LOAD_LATENCY));
            acc ^= out.len();
        }
        black_box(acc);
    });

    let (b_v_min, b_v_p50, b_v_p99) = bench_us(warmup, runs, || {
        let mut acc = 0usize;
        for (_, k) in &compiled {
            verify_baseline(black_box(&k.code)).unwrap();
            acc += k.code.len();
        }
        black_box(acc);
    });
    let (a_v_min, a_v_p50, a_v_p99) = bench_us(warmup, runs, || {
        let mut acc = 0usize;
        for (_, k) in &compiled {
            verify(black_box(&k.code)).unwrap();
            acc += k.code.len();
        }
        black_box(acc);
    });

    eprintln!(
        "\nBENCH reorder+schedule (50 shaders): BEFORE p50={b_rs_p50:8.1} us (min={b_rs_min:7.1}, p99={b_rs_p99:7.1}) | AFTER p50={a_rs_p50:8.1} us (min={a_rs_min:7.1}, p99={a_rs_p99:7.1}) | {:.2}x",
        b_rs_p50 / a_rs_p50.max(0.1)
    );
    eprintln!(
        "BENCH verify           (50 shaders): BEFORE p50={b_v_p50:8.1} us (min={b_v_min:7.1}, p99={b_v_p99:7.1}) | AFTER p50={a_v_p50:8.1} us (min={a_v_min:7.1}, p99={a_v_p99:7.1}) | {:.2}x",
        b_v_p50 / a_v_p50.max(0.1)
    );
    let _ = sm86::PT;
    let _ = sched::LOAD_LATENCY;
}
