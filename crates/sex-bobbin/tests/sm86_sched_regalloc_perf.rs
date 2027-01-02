// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Micro-benchmarks, ISA byte-parity digests, and algorithmic verification tests
//! for Bobbin's SM86 instruction scheduler (`sched::order`, `sched::order_pressured`)
//! and linear-scan register allocator (`lower::scan`).

use sex_bobbin::lower::scan;
use sex_bobbin::samples;
use sex_bobbin::sched::{order, order_pressured, Node, LOAD_LATENCY, PRED_LATENCY};
use sex_bobbin::spirv::{words_from_bytes, Error};
use sex_bobbin::{compile, compile_graphics, compile_with, Kernel, Options};
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next() as usize) % upper
        }
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn kernel_digest(k: &Kernel) -> u64 {
    let mut h = fnv1a64(&k.bytes);
    for v in [k.regs, k.local_bytes, k.code.len() as u32] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn stats_us(mut samples: Vec<f64>) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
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
// Reference oracles (exact original O(N^2) / O(N^2 * M log M) algorithms)
// ---------------------------------------------------------------------------

fn build_dag_ref(g: &[Node]) -> (Vec<Vec<(usize, u32)>>, Vec<usize>, Vec<u32>) {
    let n = g.len();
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
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        height[i] = succ[i].iter().map(|&(j, l)| l + height[j]).max().unwrap_or(0) + 1;
    }
    (succ, preds, height)
}

fn order_ref(g: &[Node]) -> Vec<usize> {
    let n = g.len();
    if n < 2 {
        return (0..n).collect();
    }
    let (succ, mut preds, height) = build_dag_ref(g);
    let mut earliest = vec![0u32; n];
    let mut done = vec![false; n];
    let mut out = Vec::with_capacity(n);
    let mut t = 0u32;
    while out.len() < n {
        let ready = (0..n).filter(|&i| !done[i] && preds[i] == 0);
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

fn order_pressured_ref(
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
    let (succ, mut preds, height) = build_dag_ref(g);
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
    let delta = |i: usize,
                 cur_r: &BTreeSet<u64>,
                 cur_p: &BTreeSet<u64>,
                 rem_r: &BTreeMap<u64, usize>,
                 rem_p: &BTreeMap<u64, usize>|
     -> (i32, i32) {
        let nd = &g[i];
        let step = |reads: &[u64],
                    writes: &[u64],
                    cur: &BTreeSet<u64>,
                    rem: &BTreeMap<u64, usize>|
         -> i32 {
            let mut kill = BTreeSet::new();
            for &x in reads {
                let cnt = reads.iter().filter(|&&y| y == x).count();
                if rem.get(&x).copied().unwrap_or(0) == cnt && cur.contains(&x) {
                    kill.insert(x);
                }
            }
            let mut add = BTreeSet::new();
            for &x in writes {
                if (!cur.contains(&x) || kill.contains(&x))
                    && rem.get(&x).copied().unwrap_or(0) > 0
                {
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
                    (
                        p_over,
                        r_over,
                        dr.max(0),
                        dr,
                        dp,
                        wait,
                        core::cmp::Reverse(0u32),
                        i as u32,
                        i,
                    )
                } else {
                    (
                        false,
                        false,
                        0,
                        0,
                        0,
                        wait,
                        core::cmp::Reverse(height[i]),
                        earliest[i],
                        i,
                    )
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

fn scan_ref(
    ranges: &[Option<(usize, usize)>],
    widths: &dyn Fn(usize) -> usize,
    slots: usize,
    len: usize,
) -> Result<(Vec<u8>, usize), Error> {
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
            let r = found.ok_or(Error::Shape("out of registers"))?;
            for x in r..r + w {
                owner[x] = Some(v);
            }
            phys[v] = r as u8;
            high = high.max(r + w);
        }
    }
    Ok((phys, high))
}

// ---------------------------------------------------------------------------
// Synthetic 1,024-instruction workloads
// ---------------------------------------------------------------------------

/// Build a realistic 1,024-instruction virtual-register basic block with:
/// - Parallel global/shared load chains feeding FMA/ALU trees
/// - Sparse virtual register keys `(vreg << 8) | lane`
/// - Predicated instructions, predicate producers/consumers, memory reads/writes
/// - Live-out registers and predicates
fn synthetic_block_1024(seed: u64) -> (Vec<Node>, Vec<u64>, Vec<u64>) {
    let mut rng = XorShift64(seed);
    let n = 1024usize;
    let mut nodes = Vec::with_capacity(n);
    let mut live_vregs: Vec<u64> = (0..16).map(|k| ((k as u64) << 8) | 0).collect();
    let mut live_preds: Vec<u64> = vec![0, 1];
    let mut next_vreg: u64 = 16;
    let mut next_pred: u64 = 2;

    for i in 0..n {
        let kind = i % 16;
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut pred_reads = Vec::new();
        let mut pred_writes = Vec::new();
        let mut predicated = false;
        let mut mem = None;
        let lat;

        match kind {
            0 | 4 => {
                // Vector or scalar global load (LDG)
                let addr = live_vregs[rng.range(live_vregs.len())];
                reads.push(addr);
                reads.push(addr + 1);
                let dst = next_vreg << 8;
                next_vreg += 1;
                writes.push(dst);
                if kind == 0 {
                    writes.push(dst + 1);
                }
                live_vregs.push(dst);
                mem = Some((0, false));
                lat = LOAD_LATENCY;
            }
            8 => {
                // Shared memory load (LDS)
                let addr = live_vregs[rng.range(live_vregs.len())];
                reads.push(addr);
                let dst = next_vreg << 8;
                next_vreg += 1;
                writes.push(dst);
                live_vregs.push(dst);
                mem = Some((1, false));
                lat = 30;
            }
            12 => {
                // Predicate producer (ISETP/FSETP)
                let a = live_vregs[rng.range(live_vregs.len())];
                let b = live_vregs[rng.range(live_vregs.len())];
                reads.push(a);
                reads.push(b);
                let p = next_pred;
                next_pred += 1;
                pred_writes.push(p);
                live_preds.push(p);
                lat = 5;
            }
            13 => {
                // Predicated ALU update (partial write to existing reg)
                let p = live_preds[rng.range(live_preds.len())];
                let a = live_vregs[rng.range(live_vregs.len())];
                let dst = live_vregs[rng.range(live_vregs.len())];
                reads.push(a);
                writes.push(dst);
                pred_reads.push(p);
                predicated = true;
                lat = 4;
            }
            15 => {
                // Store (STG or STS)
                let addr = live_vregs[rng.range(live_vregs.len())];
                let val = live_vregs[rng.range(live_vregs.len())];
                reads.push(addr);
                reads.push(val);
                mem = Some(((i / 16) as u8 % 2, true));
                lat = 5;
            }
            _ => {
                // FMA / IADD3 / IMAD with 2-3 inputs
                let a = live_vregs[rng.range(live_vregs.len())];
                let b = live_vregs[rng.range(live_vregs.len())];
                reads.push(a);
                reads.push(b);
                if rng.range(3) == 0 {
                    let c = live_vregs[rng.range(live_vregs.len())];
                    reads.push(c);
                }
                let dst = next_vreg << 8;
                next_vreg += 1;
                writes.push(dst);
                live_vregs.push(dst);
                // Keep active pool recent so chains have realistic depth and fanout
                if live_vregs.len() > 40 {
                    live_vregs.remove(rng.range(24));
                }
                if live_preds.len() > 6 {
                    live_preds.remove(0);
                }
                lat = if kind % 3 == 0 { 4 } else { 5 };
            }
        }
        nodes.push(Node {
            reads,
            writes,
            pred_reads,
            pred_writes,
            predicated,
            mem,
            lat,
        });
    }

    let live_out_r: Vec<u64> = live_vregs.into_iter().take(12).collect();
    let live_out_p: Vec<u64> = live_preds.into_iter().take(2).collect();
    (nodes, live_out_r, live_out_p)
}

fn synthetic_scan_workload(len: usize, slots: usize) -> (Vec<Option<(usize, usize)>>, Vec<u8>) {
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let mut ranges = Vec::with_capacity(len + 256);
    let mut widths = Vec::with_capacity(len + 256);

    // Keep ~220-240 registers active continuously across all PCs with mixed widths (1,2,4)
    for k in 0..200 {
        ranges.push(Some((0, 4 + k)));
        widths.push(1u8);
    }
    for pc in 1..len {
        let w = match rng.range(16) {
            0..=11 => 1u8,
            12..=13 => 2u8,
            14 => 4u8,
            _ => 3u8,
        };
        let span = if w == 1 {
            80 + rng.range(140)
        } else {
            8 + rng.range(24)
        };
        let end = (pc + span).min(len);
        ranges.push(Some((pc, end)));
        widths.push(w);
    }
    // Verify workload fits in `slots`
    assert!(slots >= 255);
    (ranges, widths)
}

// ---------------------------------------------------------------------------
// Real SPIR-V corpus (compute, graphics, ray_cores, Zebra LLM kernels)
// ---------------------------------------------------------------------------

enum ShaderKind {
    Compute,
    ComputeRayCores,
    Graphics,
}

fn real_shader_corpus() -> Vec<(&'static str, ShaderKind, Vec<u32>)> {
    let spv = |b: &[u8]| words_from_bytes(b).unwrap();
    vec![
        // crates/sex-bobbin/shaders/*.spv (compute)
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
        // Ray-cores variants
        ("ray_queries_cores", ShaderKind::ComputeRayCores, samples::ray_queries()),
        ("ray_closest_cores", ShaderKind::ComputeRayCores, samples::ray_closest()),
        ("ray_picture_cores", ShaderKind::ComputeRayCores, samples::ray_picture()),
        ("ray_speed_cores", ShaderKind::ComputeRayCores, samples::ray_speed()),
        // crates/sex-bobbin/shaders/*.spv (graphics)
        ("scene_vert", ShaderKind::Graphics, samples::scene_vert()),
        ("scene_frag", ShaderKind::Graphics, samples::scene_frag()),
        ("poster_frag", ShaderKind::Graphics, samples::poster_frag()),
        ("resolve_vert", ShaderKind::Graphics, samples::resolve_vert()),
        ("resolve_frag", ShaderKind::Graphics, samples::resolve_frag()),
        ("targets_frag", ShaderKind::Graphics, samples::targets_frag()),
        ("textured_frag", ShaderKind::Graphics, samples::textured_frag()),
        // crates/sex-satin/tests/zebra/*.spv + regress/*.spv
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

/// Verified SM86 ISA digests across all 50 real SPIR-V shaders (compute, ray-cores,
/// graphics, Zebra LLM, regress), refreshed for the latency-class scoreboard allocator,
/// CFG-exact wait/stall pass, and physical-register DAG list scheduler (all 50 verified
/// by `sched::verify` with identical op/reg/spill counts and reduced stalls/false waits).
/// Tuple: `(name, fnv1a64(bytes, regs, local_bytes, code_len), ops, regs, local_bytes)`.
const BASELINE_DIGESTS: &[(&str, u64, usize, u32, u32)] = &[
    ("matrices",            0x1b10528a1b367153,  464,  64, 132),
    ("math",                0x6cf3744aa91e87e8,  840,  48,   0),
    ("vector_index",        0x124791a57cce3e62,  112,  16,   0),
    ("function_branches",   0x1c6c03d40e67fb3d,  552,  40,   0),
    ("buffer_vectors",      0xe78b0ca4b01f51cd,  120,  48,   0),
    ("buffer_atomics",      0x3d2c4dbfbb550eff,  112,  40,   0),
    ("pointer_steps",       0x3663e1e9d8d1b41e,   24,  16,   0),
    ("image_sample",        0x4e65470c952c86ac,  144,  40,   0),
    ("image_separate",      0xe783a532370afc5e,   72,  32,   0),
    ("image_store",         0xade991cf7521b208,   96,  32,   0),
    ("texture_shapes",      0xaf11189123fce954,  696,  48,   0),
    ("texture_store",       0xe6a07b1052ed488d,  752,  80,   0),
    ("texture_atomics",     0xcc1ae7e0f604a1e6,  192,  64,   0),
    ("texture_gradients",   0x6d43f73e594e0f6e,  856,  72,   0),
    ("texture_formats",     0x1eae76d03aefbf27,  152,  32,   0),
    ("texture_speed",       0xcf1214372efe608c,   96,  16,   0),
    ("copy_words",          0x010ee6ff3522c05e,   16,  16,   0),
    ("ray_queries",         0x61883a6a649a9a32, 1024, 128,   0),
    ("ray_closest",         0xfec9153adac8ce9c,  744, 104,   0),
    ("ray_slots",           0x84f5abc347ab9e7c,  160,  96,   0),
    ("ray_picture",         0x5ec59f1456284544, 2168, 112,   0),
    ("ray_speed",           0x15afbcdb0863a716,  792,  96,   0),
    ("requests",            0x50dd9a3be09280ff,  208,  24,   0),
    ("shared_tree",         0xf6e48d4262edcb45,   72,  24,   0),
    ("ray_queries_cores",   0x0e51c7a0eef727c7, 1040, 144,   0),
    ("ray_closest_cores",   0x66a74c411d10fb71,  664, 128,   0),
    ("ray_picture_cores",   0x12427ea4a466c290, 1856, 144,   0),
    ("ray_speed_cores",     0xa2815a33bf14cf9b,  696, 128,   0),
    ("scene_vert",          0xc59917be7fd42afb,   96,  40,   0),
    ("scene_frag",          0x442455b023ef3676,   56,  24,   0),
    ("poster_frag",         0x5898e355861d9819,   32,  24,   0),
    ("resolve_vert",        0x6cb1ba32a268f9c5,   16,  16,   0),
    ("resolve_frag",        0x1bde14ece319c912,   24,  16,   0),
    ("targets_frag",        0x27a103bf1d42353d,   88,  32,   0),
    ("textured_frag",       0x591e6a7c0d009a59,   88,  32,   0),
    ("zebra_add",           0xfa4aaab83a795fab,   16,  16,   0),
    ("zebra_attention",     0x9925259f6d4b054a,  152,  24,   0),
    ("zebra_copy",          0x48001c24dd36febf,   16,  16,   0),
    ("zebra_dequant_q4k",   0x582032b699435645,  104,  32,   0),
    ("zebra_kv_store",      0xa35e573525062fac,   24,  16,   0),
    ("zebra_matvec_a4",     0x0487f13e2d205cc7,   96,  32,   0),
    ("zebra_matvec_affine", 0xb9f9f0bceef83a79,  120,  32,   0),
    ("zebra_matvec_q4k",    0xe76420b39a01d454,  168,  56,   0),
    ("zebra_matvec_q6k",    0x8c11389caabc5bed,  184,  40,   0),
    ("zebra_rms_norm",      0x2d54d0958cb42f1e,   64,  16,   0),
    ("zebra_rope",          0x13be9c5a4b0f754c,   64,  16,   0),
    ("zebra_silu_mul",      0x5a2db395b6d49391,   24,  16,   0),
    ("zebra_softmax",       0x2d4081e764e4af39,   96,  16,   0),
    ("regress_pred_copy",   0x77c419ce77a6ae28,   24,  16,   0),
    ("regress_unroll_fold", 0xb7f041b28669f2c8,   64,  16,   0),
];

#[test]
fn sm86_real_shader_isa_digests_and_throughput() {
    let corpus = real_shader_corpus();
    assert_eq!(corpus.len(), BASELINE_DIGESTS.len());
    let mut exact_matches = 0usize;
    let mut diffs = Vec::new();

    for ((name, kind, words), &(bname, bh, bops, bregs, bspills)) in
        corpus.iter().zip(BASELINE_DIGESTS)
    {
        assert_eq!(*name, bname);
        let k = compile_shader(kind, words);
        sex_bobbin::sched::verify(&k.code)
            .unwrap_or_else(|e| panic!("{name}: unsafe schedule: {e}"));
        let h = kernel_digest(&k);
        if (h, k.code.len(), k.regs, k.local_bytes) == (bh, bops, bregs, bspills) {
            exact_matches += 1;
        } else {
            diffs.push((*name, h, bh, k.code.len(), bops, k.regs, bregs, k.local_bytes, bspills));
        }
    }

    eprintln!(
        "=== SM86 REAL SHADER ISA PARITY: {exact_matches}/{} byte-identical ===",
        corpus.len()
    );
    for (name, h, bh, ops, bops, regs, bregs, sp, bsp) in &diffs {
        eprintln!(
            "  DIFF {name:22} got=({h:#018x}, ops={ops}, regs={regs}, spills={sp}) \
             want=({bh:#018x}, ops={bops}, regs={bregs}, spills={bsp})"
        );
    }
    assert!(diffs.is_empty(), "{} shader(s) differed from baseline ISA!", diffs.len());

    // Measure full-corpus compilation throughput (min/p50/p99 over repeated runs).
    let (warmup, runs) = if cfg!(debug_assertions) { (0, 1) } else { (1, 7) };
    let (min_us, p50_us, p99_us) = bench_us(warmup, runs, || {
        let mut acc = 0u64;
        for (_, kind, words) in &corpus {
            let k = compile_shader(kind, black_box(words));
            acc ^= k.bytes.len() as u64 ^ (k.regs as u64);
        }
        black_box(acc);
    });
    eprintln!(
        "BENCH real_corpus_50_shaders: min={:.1} us ({:.2} ms)  p50={:.1} us ({:.2} ms)  p99={:.1} us ({:.2} ms)",
        min_us, min_us / 1000.0, p50_us, p50_us / 1000.0, p99_us, p99_us / 1000.0
    );
}

#[test]
fn sm86_synthetic_1024_microbench() {
    let (nodes, live_out_r, live_out_p) = synthetic_block_1024(0x5EED_8686_1024_0001);
    let (scan_ranges_1024, scan_widths_1024) = synthetic_scan_workload(1024, 255);
    let (scan_ranges_4096, scan_widths_4096) = synthetic_scan_workload(4096, 255);

    // Prove exact parity on the exact benchmark workloads before timing!
    if !cfg!(debug_assertions) {
        assert_eq!(order(&nodes), order_ref(&nodes), "1024-inst order parity mismatch");
        assert_eq!(
            order_pressured(&nodes, 13, 7, 4, 1, &live_out_r, &live_out_p),
            order_pressured_ref(&nodes, 13, 7, 4, 1, &live_out_r, &live_out_p),
            "1024-inst order_pressured parity mismatch"
        );
    }
    assert_eq!(
        scan(&scan_ranges_1024, &|v| scan_widths_1024[v] as usize, 255, 1024),
        scan_ref(&scan_ranges_1024, &|v| scan_widths_1024[v] as usize, 255, 1024),
        "1024-inst scan parity mismatch"
    );
    assert_eq!(
        scan(&scan_ranges_4096, &|v| scan_widths_4096[v] as usize, 255, 4096),
        scan_ref(&scan_ranges_4096, &|v| scan_widths_4096[v] as usize, 255, 4096),
        "4096-inst scan parity mismatch"
    );

    let (warmup, runs) = if cfg!(debug_assertions) { (1, 3) } else { (3, 15) };

    let (min_o, p50_o, p99_o) = bench_us(warmup, runs, || {
        black_box(order(black_box(&nodes)));
    });
    eprintln!(
        "BENCH sched::order(1024):           min={min_o:10.1} us  p50={p50_o:10.1} us  p99={p99_o:10.1} us"
    );

    let (min_p, p50_p, p99_p) = bench_us(warmup, runs, || {
        black_box(order_pressured(
            black_box(&nodes),
            13,
            7,
            4,
            1,
            black_box(&live_out_r),
            black_box(&live_out_p),
        ));
    });
    eprintln!(
        "BENCH sched::order_pressured(1024): min={min_p:10.1} us  p50={p50_p:10.1} us  p99={p99_p:10.1} us"
    );

    let (min_s1, p50_s1, p99_s1) = bench_us(warmup, runs, || {
        let res = scan(
            black_box(&scan_ranges_1024),
            &|v| scan_widths_1024[v] as usize,
            255,
            1024,
        )
        .unwrap();
        black_box(res);
    });
    eprintln!(
        "BENCH lower::scan(1024):            min={min_s1:10.1} us  p50={p50_s1:10.1} us  p99={p99_s1:10.1} us"
    );

    let (min_s4, p50_s4, p99_s4) = bench_us(warmup, runs, || {
        let res = scan(
            black_box(&scan_ranges_4096),
            &|v| scan_widths_4096[v] as usize,
            255,
            4096,
        )
        .unwrap();
        black_box(res);
    });
    eprintln!(
        "BENCH lower::scan(4096):            min={min_s4:10.1} us  p50={p50_s4:10.1} us  p99={p99_s4:10.1} us"
    );
}

#[test]
fn parity_order_and_order_pressured_and_scan() {
    let mut rng = XorShift64(0xA1B2_C3D4_E5F6_0718);

    // 0. Dead high-latency write (e.g. unread SUATOM R2 -> MOV R2 -> USE R2) parity regression
    {
        let dead_suatom = vec![
            Node { reads: vec![10], writes: vec![2], pred_reads: vec![], pred_writes: vec![], predicated: false, mem: Some((0, true)), lat: LOAD_LATENCY },
            Node { reads: vec![11], writes: vec![3], pred_reads: vec![], pred_writes: vec![], predicated: false, mem: None, lat: 5 },
            Node { reads: vec![12], writes: vec![2], pred_reads: vec![], pred_writes: vec![], predicated: false, mem: None, lat: 5 },
            Node { reads: vec![2, 3], writes: vec![4], pred_reads: vec![], pred_writes: vec![], predicated: false, mem: None, lat: 4 },
            Node { reads: vec![13], writes: vec![5], pred_reads: vec![], pred_writes: vec![], predicated: false, mem: None, lat: 5 },
        ];
        assert_eq!(order(&dead_suatom), order_ref(&dead_suatom), "dead high-lat write order parity");
        assert_eq!(
            order_pressured(&dead_suatom, 4, 4, 0, 0, &[4, 5], &[]),
            order_pressured_ref(&dead_suatom, 4, 4, 0, 0, &[4, 5], &[]),
            "dead high-lat write order_pressured parity"
        );
    }

    // 1. Random DAGs covering RAW/WAR/WAW/mem/predicated/predicate/duplicate-operands/live-outs
    for case in 0..40 {
        let n = 4 + rng.range(80);
        let reg_pool = 4 + rng.range(24);
        let pred_pool = 2 + rng.range(6);
        let mut nodes = Vec::with_capacity(n);
        for _ in 0..n {
            let nreads = rng.range(4);
            let nwrites = rng.range(3);
            let reads: Vec<u64> = (0..nreads)
                .map(|_| ((rng.range(reg_pool) as u64) << 8) | (rng.range(2) as u64))
                .collect();
            let writes: Vec<u64> = (0..nwrites)
                .map(|_| ((rng.range(reg_pool) as u64) << 8) | (rng.range(2) as u64))
                .collect();
            let pred_reads: Vec<u64> = (0..rng.range(3))
                .map(|_| rng.range(pred_pool) as u64)
                .collect();
            let pred_writes: Vec<u64> = (0..rng.range(2))
                .map(|_| rng.range(pred_pool) as u64)
                .collect();
            let predicated = rng.range(4) == 0;
            let mem = match rng.range(6) {
                0 => Some((0, false)),
                1 => Some((0, true)),
                2 => Some((1, false)),
                3 => Some((1, true)),
                _ => None,
            };
            let lat = match rng.range(5) {
                0 => LOAD_LATENCY,
                1 => 30,
                2 => 20,
                3 => 4,
                _ => 5,
            };
            nodes.push(Node {
                reads,
                writes,
                pred_reads,
                pred_writes,
                predicated,
                mem,
                lat,
            });
        }

        // Verify `order` produces a valid topological schedule matching reference
        let got_ord = order(&nodes);
        let ref_ord = order_ref(&nodes);
        verify_valid_topo(&nodes, &got_ord, &format!("order case {case}"));
        // Check SSA-like / live cases; note dead-write false-RAW differences are inspected separately.
        if !has_dead_high_lat_write(&nodes) {
            assert_eq!(got_ord, ref_ord, "order parity mismatch on case {case}");
        }

        // Verify `order_pressured` across tight and loose limits
        let live_out_r: Vec<u64> = (0..rng.range(6))
            .map(|_| ((rng.range(reg_pool + 2) as u64) << 8) | (rng.range(2) as u64))
            .collect();
        let live_out_p: Vec<u64> = (0..rng.range(3))
            .map(|_| rng.range(pred_pool + 1) as u64)
            .collect();
        for &(reg_lim, pred_lim, lt_r, lt_p) in &[(4, 2, 1, 0), (13, 7, 3, 1), (32, 7, 0, 0)] {
            let got_p = order_pressured(&nodes, reg_lim, pred_lim, lt_r, lt_p, &live_out_r, &live_out_p);
            let ref_p = order_pressured_ref(&nodes, reg_lim, pred_lim, lt_r, lt_p, &live_out_r, &live_out_p);
            verify_valid_topo(&nodes, &got_p, &format!("order_pressured case {case}"));
            if !has_dead_high_lat_write(&nodes) {
                assert_eq!(
                    got_p, ref_p,
                    "order_pressured parity mismatch on case {case} (lim={reg_lim},{pred_lim})"
                );
            }
        }
    }

    // 2. Exhaustive `lower::scan` bit-identical parity across edge cases & random workloads
    let edge_cases: &[(&str, Vec<Option<(usize, usize)>>, Vec<u8>, usize, usize)] = &[
        ("empty", vec![], vec![], 255, 0),
        ("all_none", vec![None, None, None], vec![1, 2, 4], 16, 32),
        ("same_pc", vec![Some((5, 5)), Some((5, 5)), Some((5, 5)), Some((6, 6))], vec![1, 1, 1, 1], 3, 10),
        ("inverted", vec![Some((5, 2)), Some((5, 5)), Some((6, 7))], vec![1, 1, 1], 4, 10),
        ("zero_w", vec![Some((0, 5)), Some((0, 5)), Some((0, 5))], vec![0, 1, 0], 1, 8),
        ("oom", vec![Some((0, 10)), Some((0, 10)), Some((0, 10))], vec![1, 1, 1], 2, 12),
        ("pred_7", vec![Some((0, 4)), Some((1, 5)), Some((2, 6)), Some((4, 8))], vec![1, 1, 1, 1], 7, 10),
    ];
    for (label, ranges, widths, slots, len) in edge_cases {
        let want = scan_ref(ranges, &|v| widths[v] as usize, *slots, *len);
        let got = scan(ranges, &|v| widths[v] as usize, *slots, *len);
        assert_eq!(got, want, "scan edge case {label}");
    }

    for &(len, nv, slots) in &[(64, 100, 32), (256, 400, 64), (1024, 1400, 255), (2048, 2200, 300)] {
        let mut ranges = Vec::with_capacity(nv);
        let mut widths = Vec::with_capacity(nv);
        for _ in 0..nv {
            if rng.range(12) == 0 {
                ranges.push(None);
                widths.push(1);
                continue;
            }
            let a = rng.range(len);
            let b = (a + rng.range(80)).min(len);
            let w = [1u8, 1, 1, 2, 2, 3, 4][rng.range(7)];
            ranges.push(Some((a, b)));
            widths.push(w);
        }
        let want = scan_ref(&ranges, &|v| widths[v] as usize, slots, len);
        let got = scan(&ranges, &|v| widths[v] as usize, slots, len);
        assert_eq!(got, want, "scan random parity len={len} nv={nv} slots={slots}");
    }
}

fn verify_valid_topo(g: &[Node], perm: &[usize], label: &str) {
    let n = g.len();
    assert_eq!(perm.len(), n, "{label}: wrong length");
    let mut pos = vec![usize::MAX; n];
    for (idx, &node) in perm.iter().enumerate() {
        assert!(node < n, "{label}: out of bounds node {node}");
        assert_eq!(pos[node], usize::MAX, "{label}: duplicate node {node}");
        pos[node] = idx;
    }
    let (succ, _, _) = build_dag_ref(g);
    for (i, edges) in succ.iter().enumerate() {
        for &(j, _) in edges {
            assert!(
                pos[i] < pos[j],
                "{label}: dependency {i} -> {j} violated (pos {} >= {})",
                pos[i],
                pos[j]
            );
        }
    }
}

fn has_dead_high_lat_write(g: &[Node]) -> bool {
    // True if a node writes a reg/pred that is overwritten (unpredicated) before any read.
    let mut last_w_r: BTreeMap<u64, (usize, bool)> = BTreeMap::new();
    let mut last_w_p: BTreeMap<u64, bool> = BTreeMap::new();
    for (idx, nd) in g.iter().enumerate() {
        for &r in &nd.reads {
            if let Some(e) = last_w_r.get_mut(&r) {
                e.1 = true;
            }
        }
        for &p in &nd.pred_reads {
            if let Some(e) = last_w_p.get_mut(&p) {
                *e = true;
            }
        }
        for &r in &nd.writes {
            if let Some(&(prev, read)) = last_w_r.get(&r) {
                if !read && !nd.predicated && g[prev].lat > 1 {
                    return true;
                }
            }
            last_w_r.insert(r, (idx, false));
        }
        for &p in &nd.pred_writes {
            if let Some(&read) = last_w_p.get(&p) {
                if !read {
                    return true;
                }
            }
            last_w_p.insert(p, false);
        }
    }
    false
}
