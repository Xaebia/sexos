// SPDX-License-Identifier: GPL-3.0-only
//! Zebra's whole model on Satin's simulated GA104: a tiny llama with Q4_K and Q6_K
//! weights runs token by token through `SatinModel`, and every position's logits are
//! checked against Zebra's CPU float reference (`zebra::cpu::set_exact`).
#[allow(dead_code, unused_imports, clippy::all)]
#[path = "../../sex-satin/tests/sim.rs"]
mod sim;

use sex_satin::device::Queue;
use zebra::gguf::Gguf;
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra_cli::{GpuBackend, ModelFile};
use zebra_satin::{Direct, Platform, Region, SatinModel};
use sex_elope::{Got, Source};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Every memory the back end asks for is a slice of the simulator's one flat range.
struct Sim {
    q: sim::SimQueue,
    next: u64,
}

impl Queue for Sim {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.q.write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.q.read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.q.execute(va, words)
    }
}

impl Sim {
    fn take(&mut self, pages: u64) -> Result<Region, String> {
        let bytes = pages * 4096;
        let va = (self.next + 0xffff) & !0xffff;
        if va + bytes > sim::VA + sim::SIZE as u64 {
            return Err(format!("simulator memory full ({pages} pages at {va:#x})"));
        }
        self.next = va + bytes;
        Ok(Region { va, bytes })
    }
}

impl Platform for Sim {
    fn sysmem(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn vram(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn sizes(&self) -> (u64, u64) {
        (512, 64)
    }
}

// --- A tiny GGUF, written here (llama layout, K-quant blocks of random bits) ---

const F32: u32 = 0;
const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
/// `zebra import`'s MLX 4-bit blocks (f16 scale, f16 bias, 32 bytes of nibbles per 64).
const A4: u32 = zebra::quant::A4_64_ID;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn f16(v: f32) -> [u8; 2] {
    zebra::f16::f32_to_f16(v).to_le_bytes()
}

/// `rows x cols` of random K-quant blocks with sensible scales (as Zebra's fixtures do).
fn kquant(r: &mut Rng, ty: u32, rows: usize, cols: usize) -> Vec<u8> {
    let (be, bb, scales): (usize, usize, &[(usize, f32)]) = match ty {
        Q4_K => (256, 144, &[(0, 0.0002), (2, 0.0003)]),
        Q6_K => (256, 210, &[(208, 0.00003)]),
        A4 => (64, 36, &[(0, 0.004), (2, -0.03)]),
        _ => return affine(r, ty, rows, cols),
    };
    let mut out = Vec::new();
    for _ in 0..rows * cols / be {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        for &(at, mag) in scales {
            b[at..at + 2].copy_from_slice(&f16((0.5 + r.unit()) * mag));
        }
        out.extend(b);
    }
    out
}

/// Rows of `zebra import`'s Affine blocks (`ty` an Affine type id).
fn affine(r: &mut Rng, ty: u32, rows: usize, cols: usize) -> Vec<u8> {
    use zebra::quant::{GgmlType, Head};
    let Some(GgmlType::Affine(a)) = GgmlType::from_u32(ty) else { unreachable!() };
    let mut out = Vec::new();
    for _ in 0..rows * cols / a.group as usize {
        let mut b: Vec<u8> = (0..a.block_bytes()).map(|_| r.next() as u8).collect();
        let scale = (0.5 + r.unit()) * 0.06 / (1u32 << a.bits) as f32;
        let bias = -(0.5 + r.unit()) * 0.03;
        match a.head {
            Head::F16 => {
                b[0..2].copy_from_slice(&f16(scale));
                b[2..4].copy_from_slice(&f16(bias));
            }
            Head::BF16 => {
                b[0..2].copy_from_slice(&((scale.to_bits() >> 16) as u16).to_le_bytes());
                b[2..4].copy_from_slice(&((bias.to_bits() >> 16) as u16).to_le_bytes());
            }
            Head::F32 => {
                b[0..4].copy_from_slice(&scale.to_le_bytes());
                b[4..8].copy_from_slice(&bias.to_le_bytes());
            }
        }
        out.extend(b);
    }
    out
}

struct Writer {
    kv: Vec<u8>,
    kvs: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

fn s(out: &mut Vec<u8>, v: &str) {
    out.extend((v.len() as u64).to_le_bytes());
    out.extend(v.as_bytes());
}

impl Writer {
    fn u32(&mut self, k: &str, v: u32) {
        s(&mut self.kv, k);
        self.kv.extend(4u32.to_le_bytes());
        self.kv.extend(v.to_le_bytes());
        self.kvs += 1;
    }
    fn f32(&mut self, k: &str, v: f32) {
        s(&mut self.kv, k);
        self.kv.extend(6u32.to_le_bytes());
        self.kv.extend(v.to_le_bytes());
        self.kvs += 1;
    }
    fn str(&mut self, k: &str, v: &str) {
        s(&mut self.kv, k);
        self.kv.extend(8u32.to_le_bytes());
        s(&mut self.kv, v);
        self.kvs += 1;
    }
    /// A matrix of `rows` outputs over `cols` inputs.
    fn mat(&mut self, name: &str, ty: u32, rows: usize, cols: usize, r: &mut Rng) {
        let data = kquant(r, ty, rows, cols);
        self.tensors.push((name.into(), vec![cols as u64, rows as u64], ty, data));
    }
    fn norm(&mut self, name: &str, n: usize, r: &mut Rng) {
        let data = (0..n).flat_map(|_| (0.8 + 0.4 * r.unit()).to_le_bytes()).collect();
        self.tensors.push((name.into(), vec![n as u64], F32, data));
    }
    fn bytes(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend(self.kvs.to_le_bytes());
        out.extend(&self.kv);
        let mut off = 0u64;
        for (name, dims, ty, data) in &self.tensors {
            s(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(ty.to_le_bytes());
            out.extend(off.to_le_bytes());
            off = (off + data.len() as u64 + 31) & !31;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &self.tensors {
            out.extend(data);
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out
    }
}

const DIM: usize = 256;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const FF: usize = 512;
const LAYERS: usize = 2;
const VOCAB: usize = 320;

/// `[embedding/output, q, k, v, o, gate, up, down]` weight types.
fn tiny_llama(t: [u32; 8]) -> Vec<u8> {
    tiny("llama", t)
}

/// `arch` llama, or qwen3 (NeoX RoPE, per-head q/k norms).
fn tiny(arch: &str, t: [u32; 8]) -> Vec<u8> {
    let mut r = Rng(0x5a7_1e5_2026);
    let mut w = Writer { kv: Vec::new(), kvs: 0, tensors: Vec::new() };
    w.str("general.architecture", arch);
    w.u32("general.alignment", 32);
    w.u32(&format!("{arch}.context_length"), 64);
    w.u32(&format!("{arch}.embedding_length"), DIM as u32);
    w.u32(&format!("{arch}.block_count"), LAYERS as u32);
    w.u32(&format!("{arch}.feed_forward_length"), FF as u32);
    w.u32(&format!("{arch}.attention.head_count"), HEADS as u32);
    w.u32(&format!("{arch}.attention.head_count_kv"), KV_HEADS as u32);
    w.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
    w.f32(&format!("{arch}.rope.freq_base"), 10000.0);
    // Tied: the Q6_K embedding is the output layer too (as Llama 3.2 1B ships).
    w.mat("token_embd.weight", t[0], VOCAB, DIM, &mut r);
    w.norm("output_norm.weight", DIM, &mut r);
    let hd = DIM / HEADS;
    for l in 0..LAYERS {
        let n = |x: &str| format!("blk.{l}.{x}");
        w.norm(&n("attn_norm.weight"), DIM, &mut r);
        w.mat(&n("attn_q.weight"), t[1], HEADS * hd, DIM, &mut r);
        w.mat(&n("attn_k.weight"), t[2], KV_HEADS * hd, DIM, &mut r);
        w.mat(&n("attn_v.weight"), t[3], KV_HEADS * hd, DIM, &mut r);
        w.mat(&n("attn_output.weight"), t[4], DIM, HEADS * hd, &mut r);
        if arch == "qwen3" {
            w.norm(&n("attn_q_norm.weight"), hd, &mut r);
            w.norm(&n("attn_k_norm.weight"), hd, &mut r);
        }
        w.norm(&n("ffn_norm.weight"), DIM, &mut r);
        w.mat(&n("ffn_gate.weight"), t[5], FF, DIM, &mut r);
        w.mat(&n("ffn_up.weight"), t[6], FF, DIM, &mut r);
        w.mat(&n("ffn_down.weight"), t[7], DIM, FF, &mut r);
    }
    w.bytes()
}

#[test]
fn a_tiny_llama_runs_on_the_simulated_gpu_like_the_cpu() {
    same_logits(tiny_llama([Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]));
}

#[test]
fn an_imported_mlx_4bit_llama_runs_on_the_simulated_gpu_like_the_cpu() {
    same_logits(tiny_llama([A4; 8]));
}

#[test]
fn a_mixed_bit_qwen3_runs_on_the_simulated_gpu_like_the_cpu() {
    use zebra::quant::{Affine, Head};
    let id = |bits, group, head| Affine::new(bits, group, head).unwrap().id();
    // As Fnords' imports: BF16 headers, mostly 4-bit/64, wider where it matters.
    let a4 = id(4, 64, Head::BF16);
    same_logits(tiny("qwen3", [id(6, 64, Head::BF16), a4, a4, id(8, 64, Head::BF16), a4, a4, id(3, 32, Head::F16), id(5, 128, Head::F32)]));
}

/// The simulated GPU with a drive beside it that writes the model file into its memory.
struct WithDrive {
    sim: Arc<Mutex<Sim>>,
    file: Arc<Vec<u8>>,
    /// Reads the drive still answers.
    good: usize,
}

impl Queue for WithDrive {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.sim.lock().unwrap().write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.sim.lock().unwrap().read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.sim.lock().unwrap().execute(va, words)
    }
}

const SLOT: u64 = 16 * 4096;

impl Platform for WithDrive {
    fn sysmem(&mut self, pages: u64) -> Result<Region, String> {
        self.sim.lock().unwrap().take(pages)
    }
    fn vram(&mut self, pages: u64) -> Result<Region, String> {
        self.sim.lock().unwrap().take(pages)
    }
    fn sizes(&self) -> (u64, u64) {
        (512, 64)
    }
    fn direct(&mut self, path: &str) -> Result<Option<Direct>, String> {
        assert_eq!(path, "tiny.gguf");
        let slots = vec![self.sysmem(SLOT / 4096)?, self.sysmem(SLOT / 4096)?];
        let source = Drive { sim: self.sim.clone(), file: self.file.clone(), slots: slots.clone(), good: self.good };
        Ok(Some(Direct { slots, source: Box::new(source) }))
    }
}

struct Drive {
    sim: Arc<Mutex<Sim>>,
    file: Arc<Vec<u8>>,
    slots: Vec<Region>,
    good: usize,
}

impl Source for Drive {
    fn read(&mut self, offset: u64, slot: usize, bytes: u64, raw: bool, sums: &mut [u8]) -> Result<Got, u64> {
        self.good = self.good.checked_sub(1).ok_or(7u64)?;
        let from = &self.file[offset as usize..];
        let from = &from[..from.len().min(bytes as usize)];
        let words: Vec<u32> = from.chunks(4).map(|c| { let mut b = [0; 4]; b[..c.len()].copy_from_slice(c); u32::from_le_bytes(b) }).collect();
        self.sim.lock().unwrap().write(self.slots[slot].va, &words);
        if !raw {
            return Ok(Got::Checked(from.len() as u64));
        }
        for (b, sum) in from.chunks(4096).zip(sums.chunks_mut(8)) {
            sum.copy_from_slice(&sex_pdx::fs::block_sum(b).to_le_bytes());
        }
        Ok(Got::Raw(from.len() as u64))
    }
}

/// `bytes` with everything the drive should bring left out of memory (zeroes), run from a
/// drive that answers `good` reads. How often the matrices were asked into memory.
fn from_drive(bytes: Vec<u8>, good: usize) -> usize {
    let mut part = bytes.clone();
    for t in &Gguf::parse(&bytes).expect("gguf").tensors {
        if t.n_dims == 2 && t.name != "token_embd.weight" {
            part[t.start..t.start + t.len].fill(0);
        }
    }
    let part: &'static [u8] = part.leak();
    let brought = AtomicUsize::new(0);
    let g = Gguf::parse(part).expect("gguf");
    let mut m = Model::load(&g).expect("model");
    let whole = &bytes;
    m.absent = Some(Box::new(|| {
        brought.fetch_add(1, Ordering::Relaxed);
        // SAFETY: leaked memory that nobody reads during this call (one thread).
        unsafe { core::ptr::copy_nonoverlapping(whole.as_ptr(), part.as_ptr().cast_mut(), part.len()) };
    }));
    let sim = Sim { q: sim::SimQueue(sim::Gpu::new()), next: sim::VA };
    let platform = WithDrive { sim: Arc::new(Mutex::new(sim)), file: Arc::new(bytes.clone()), good };
    let gpu = SatinModel::from_file(&m, &ModelFile { path: "tiny.gguf", bytes: part }, platform).expect("onto the GPU");
    let asked = brought.load(Ordering::Relaxed);
    drop(m);
    // The CPU's reference has the whole file.
    let g = Gguf::parse(&bytes).expect("gguf");
    let m = Model::load(&g).expect("model");
    agree(&m, gpu);
    asked
}

#[test]
fn the_weights_come_from_the_drive_without_the_cpu() {
    let types = [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K];
    assert_eq!(from_drive(tiny_llama(types), usize::MAX), 0);
}

#[test]
fn an_imported_qwen3_comes_from_the_drive_too() {
    use zebra::quant::{Affine, Head};
    let a4 = Affine::new(4, 64, Head::BF16).unwrap().id();
    assert_eq!(from_drive(tiny("qwen3", [a4; 8]), usize::MAX), 0);
}

#[test]
fn a_drive_that_fails_midway_leaves_the_usual_way() {
    let types = [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K];
    assert_eq!(from_drive(tiny_llama(types), 3), 1);
}

fn same_logits(bytes: Vec<u8>) {
    let g = Gguf::parse(&bytes).expect("gguf");
    let m = Model::load(&g).expect("model");
    let gpu = SatinModel::new(&m, Sim { q: sim::SimQueue(sim::Gpu::new()), next: sim::VA }).expect("onto the GPU");
    agree(&m, gpu);
}

fn agree(m: &Model<'_>, gpu: Arc<dyn GpuBackend>) {
    zebra::cpu::set_exact(true);
    let tokens = [1u32, 300, 17, 42, 299, 3, 260, 5, 5, 128];
    let ctx = 32;
    let mut cpu = State::new(m, ctx);
    let mut dev = State::with_accel(m, ctx, gpu.seq(ctx).expect("sequence"));
    for (pos, &t) in tokens.iter().enumerate() {
        let want = m.forward(&Serial, &mut cpu, t).to_vec();
        let got = m.forward(&Serial, &mut dev, t).to_vec();
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let err = want.iter().zip(&got).fold(0f32, |a, (w, g)| a.max((w - g).abs()));
        let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        eprintln!("pos {pos}: max |logit| {scale:.4} max err {err:.2e} argmax cpu {} gpu {}", argmax(&want), argmax(&got));
        assert!(got.iter().all(|v| v.is_finite()), "pos {pos}: non-finite logits");
        assert!(err <= 2e-3 * scale.max(1.0), "pos {pos}: max err {err} against max |logit| {scale}");
        assert_eq!(argmax(&want), argmax(&got), "pos {pos}: greedy tokens differ");
    }
}

#[test]
fn greedy_batch_16_matches_sequential_on_simulated_gpu() {
    let bytes = tiny_llama([Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]);
    let g = Gguf::parse(&bytes).expect("gguf");
    let m = Model::load(&g).expect("model");
    let ctx = 64;
    let prompt = [1u32, 300, 17, 42];
    let steps = 16usize;
    let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a))).unwrap() as u32;

    // Sequential single-token GPU decode.
    let gpu_seq = SatinModel::new(&m, Sim { q: sim::SimQueue(sim::Gpu::new()), next: sim::VA }).expect("onto the GPU");
    let mut seq = State::with_accel(&m, ctx, gpu_seq.seq(ctx).expect("seq"));
    let mut logits = m.prefill(&Serial, &mut seq, &prompt).to_vec();
    let first = argmax(&logits);
    let mut want = Vec::with_capacity(steps);
    let mut cur = first;
    for _ in 0..steps {
        logits = m.forward(&Serial, &mut seq, cur).to_vec();
        cur = argmax(&logits);
        want.push(cur);
    }

    // Batched 16-token single-submit GPU decode + timing check.
    let gpu_bat = SatinModel::new(&m, Sim { q: sim::SimQueue(sim::Gpu::new()), next: sim::VA }).expect("onto the GPU");
    let mut bat = State::with_accel(&m, ctx, gpu_bat.seq(ctx).expect("seq"));
    assert_eq!(bat.greedy_batch(), zebra::model::GREEDY_BATCH);
    m.prefill(&Serial, &mut bat, &prompt);
    bat.set_timing(true);
    let mut got = Vec::with_capacity(steps);
    let res = bat.run_greedy_batch(prompt.len(), first, steps, &[], &mut got).expect("batch supported");
    assert_eq!(res.ran, steps);
    assert!(!res.stopped);
    assert_eq!(got, want, "16-token batched greedy output must match sequential GPU decode bit-for-bit");
    let t = bat.take_timing();
    assert_eq!(t.batches, 1);
    assert_eq!(t.tokens, steps);
    assert_eq!(bat.take_timing(), zebra::model::StepTiming::default());

    // Stop-token truncation mid-batch: pick the first token in `want` that does not
    // appear earlier (random tiny_llama weights repeat want[0] across several steps,
    // so picking an arbitrary index like want[5] without checking uniqueness stops at
    // step 0 instead of mid-batch).
    let (stop_idx, &stop_tok) = want
        .iter()
        .enumerate()
        .skip(1)
        .find(|&(i, tok)| !want[..i].contains(tok))
        .expect("16-step decode must emit at least one distinct token after step 0");
    assert!(stop_idx > 0 && stop_idx < steps);
    let mut bat2 = State::with_accel(&m, ctx, SatinModel::new(&m, Sim { q: sim::SimQueue(sim::Gpu::new()), next: sim::VA }).expect("onto the GPU").seq(ctx).expect("seq"));
    m.prefill(&Serial, &mut bat2, &prompt);
    bat2.set_timing(true);
    let mut got2 = Vec::with_capacity(steps);
    let res2 = bat2.run_greedy_batch(prompt.len(), first, steps, &[stop_tok], &mut got2).expect("batch supported");
    assert!(res2.stopped);
    assert_eq!(res2.ran, stop_idx + 1);
    assert_eq!(got2, &want[..stop_idx]);
    let t2 = bat2.take_timing();
    assert_eq!(t2.batches, 1);
    assert_eq!(t2.tokens, stop_idx + 1);

    // Stop-token at step 0 stops immediately with ran == 1 and zero emitted tokens.
    let mut got0 = Vec::with_capacity(4);
    let res0 = bat2.run_greedy_batch(prompt.len(), first, 4, &[want[0]], &mut got0).expect("batch supported");
    assert!(res0.stopped);
    assert_eq!(res0.ran, 1);
    assert!(got0.is_empty());
    let t0 = bat2.take_timing();
    assert_eq!(t0.batches, 1);
    assert_eq!(t0.tokens, 1);
}
