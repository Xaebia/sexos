// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive tests for:
//! 1. `zebra_satin::prefill`: bounded tile/chunk planner, edge-case error handling,
//!    fused host reference batched matmul / causal attention-mask equivalence (<= 1e-4),
//!    and real `SatinModel` / `SatinSeq` batched GPU execution + submit reduction (`N -> ceil(N/B)`).
//! 2. `zebra_satin::elope_loader`: 16/32 MiB `Elope` chunk planning, GGUF unaligned
//!    head/tail routing, hardware/alignment/checksum fallback to `copy.comp` staging,
//!    and end-to-end `SatinModel::build_with_elope` on Satin's simulated GA104.
//! 3. `--release` micro-bench reporting dispatch reduction and prefill throughput.

#[allow(dead_code, unused_imports, clippy::all)]
#[path = "../../sex-satin/tests/sim.rs"]
mod sim;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use sex_elope::{Elope, Got, Source, BLOCK, SLOT_MAX};
use sex_satin::device::{Buffer, Device, Queue};
use sex_satin::push::ComputeSetup;
use zebra::gguf::Gguf;
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra_cli::GpuBackend;
use zebra_satin::elope_loader::{
    plan_tensor_transfer, ElopeChunkSize, ElopeWeightLoader, FallbackReason, TransferRoute,
};
use zebra_satin::prefill::{
    ref_layer_batched, ref_layer_sequential, PrefillConfig, PrefillError, PrefillPlanner,
    RefLayerWeights,
};
use zebra_satin::{ElopeOptions, Platform, Region, SatinModel};

// --- Simulator Platform & MockDrive Helpers ---

struct CountingSim {
    q: sim::SimQueue,
    next: u64,
    executes: Arc<AtomicU64>,
    supports_elope: bool,
}

impl CountingSim {
    fn new(supports_elope: bool) -> Self {
        Self {
            q: sim::SimQueue(sim::Gpu::new()),
            next: sim::VA,
            executes: Arc::new(AtomicU64::new(0)),
            supports_elope,
        }
    }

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

impl Queue for CountingSim {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.q.write(va, words)
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.q.read(va, out)
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.executes.fetch_add(1, Ordering::Relaxed);
        self.q.execute(va, words)
    }
}

impl Platform for CountingSim {
    fn sysmem(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn vram(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn sizes(&self) -> (u64, u64) {
        (512, 64)
    }
    fn supports_elope(&self) -> bool {
        self.supports_elope
    }
}

fn block_sum(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ data.len() as u64;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap()))
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(29);
    }
    for b in chunks.remainder() {
        h = (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^ (h >> 31)
}

struct SharedLate {
    sim: sim::SimQueue,
}

type SharedGpu = Arc<Mutex<SharedLate>>;

struct SharedPlatform {
    gpu: SharedGpu,
    next: u64,
    supports_elope: bool,
}

impl SharedPlatform {
    fn new(supports_elope: bool) -> (Self, SharedGpu) {
        let gpu = Arc::new(Mutex::new(SharedLate {
            sim: sim::SimQueue(sim::Gpu::new()),
        }));
        let p = Self {
            gpu: gpu.clone(),
            next: sim::VA,
            supports_elope,
        };
        (p, gpu)
    }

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

impl Queue for SharedPlatform {
    fn write(&mut self, va: u64, words: &[u32]) {
        self.gpu.lock().unwrap().sim.write(va, words);
    }
    fn read(&mut self, va: u64, out: &mut [u32]) {
        self.gpu.lock().unwrap().sim.read(va, out);
    }
    fn execute(&mut self, va: u64, words: u32) -> Result<(), &'static str> {
        self.gpu.lock().unwrap().sim.execute(va, words)
    }
}

impl Platform for SharedPlatform {
    fn sysmem(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn vram(&mut self, pages: u64) -> Result<Region, String> {
        self.take(pages)
    }
    fn sizes(&self) -> (u64, u64) {
        (512, 64)
    }
    fn supports_elope(&self) -> bool {
        self.supports_elope
    }
}

struct GpuDrive {
    gpu: SharedGpu,
    slots: Vec<Buffer>,
    file: Vec<u8>,
    corrupt_at: Vec<u64>,
    transient_flips: Vec<(u64, u32)>,
}

impl Source for GpuDrive {
    fn read(
        &mut self,
        offset: u64,
        slot: usize,
        bytes: u64,
        raw: bool,
        sums: &mut [u8],
    ) -> Result<Got, u64> {
        let left = self.file.len() as u64 - offset.min(self.file.len() as u64);
        let mut n = bytes.min(left);
        if raw {
            n &= !(BLOCK - 1);
        }
        if !raw && self.corrupt_at.iter().any(|r| (offset..offset + n).contains(r)) {
            return Err(77);
        }
        let mut data = self.file[offset as usize..(offset + n) as usize].to_vec();
        if raw {
            for (b, s) in data.chunks(BLOCK as usize).zip(sums.chunks_mut(8)) {
                s.copy_from_slice(&block_sum(b).to_le_bytes());
            }
            for &at in &self.corrupt_at {
                if (offset..offset + n).contains(&at) {
                    data[(at - offset) as usize] ^= 0x55;
                }
            }
            for (at, times) in &mut self.transient_flips {
                if *times > 0 && (offset..offset + n).contains(at) {
                    data[(*at - offset) as usize] ^= 0x11;
                    *times -= 1;
                }
            }
        }
        while data.len() % 4 != 0 {
            data.push(0);
        }
        let words: Vec<u32> = data
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        self.gpu.lock().unwrap().sim.write(self.slots[slot].va, &words);
        Ok(if raw { Got::Raw(n) } else { Got::Checked(n) })
    }
}

// --- Tiny GGUF generator (supports custom general.alignment for BLOCK-aligned tensors) ---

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

fn kquant(r: &mut Rng, ty: u32, rows: usize, cols: usize) -> Vec<u8> {
    let (be, bb, scales): (usize, usize, &[(usize, f32)]) = match ty {
        12 => (256, 144, &[(0, 0.0002), (2, 0.0003)]), // Q4_K
        14 => (256, 210, &[(208, 0.00003)]),           // Q6_K
        _ => unreachable!(),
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

struct GgufBuilder {
    kv: Vec<u8>,
    kvs: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    rng: Rng,
}

impl GgufBuilder {
    fn push_s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }
    fn u32_kv(&mut self, k: &str, v: u32) {
        Self::push_s(&mut self.kv, k);
        self.kv.extend(4u32.to_le_bytes());
        self.kv.extend(v.to_le_bytes());
        self.kvs += 1;
    }
    fn f32_kv(&mut self, k: &str, v: f32) {
        Self::push_s(&mut self.kv, k);
        self.kv.extend(6u32.to_le_bytes());
        self.kv.extend(v.to_le_bytes());
        self.kvs += 1;
    }
    fn str_kv(&mut self, k: &str, v: &str) {
        Self::push_s(&mut self.kv, k);
        self.kv.extend(8u32.to_le_bytes());
        Self::push_s(&mut self.kv, v);
        self.kvs += 1;
    }
    fn add_mat(&mut self, name: String, ty: u32, rows: usize, cols: usize) {
        let data = kquant(&mut self.rng, ty, rows, cols);
        self.tensors.push((name, vec![cols as u64, rows as u64], ty, data));
    }
    fn add_norm(&mut self, name: String, n: usize) {
        let data = (0..n).flat_map(|_| (0.8 + 0.4 * self.rng.unit()).to_le_bytes()).collect();
        self.tensors.push((name, vec![n as u64], 0, data));
    }
}

fn build_tiny_llama(alignment: usize, ff: usize) -> Vec<u8> {
    build_tiny_llama_layers(alignment, ff, 2)
}

fn build_tiny_llama_layers(alignment: usize, ff: usize, layers: usize) -> Vec<u8> {
    build_tiny_llama_with_vocab(alignment, ff, layers, 320)
}

fn build_tiny_llama_with_vocab(alignment: usize, ff: usize, layers: usize, vocab: usize) -> Vec<u8> {
    const DIM: usize = 256;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    let hd = DIM / HEADS;
    let mut b = GgufBuilder {
        kv: Vec::new(),
        kvs: 0,
        tensors: Vec::new(),
        rng: Rng(0x5a7_1e5_2026),
    };

    b.str_kv("general.architecture", "llama");
    b.u32_kv("general.alignment", alignment as u32);
    b.u32_kv("llama.context_length", 128);
    b.u32_kv("llama.embedding_length", DIM as u32);
    b.u32_kv("llama.block_count", layers as u32);
    b.u32_kv("llama.feed_forward_length", ff as u32);
    b.u32_kv("llama.attention.head_count", HEADS as u32);
    b.u32_kv("llama.attention.head_count_kv", KV_HEADS as u32);
    b.f32_kv("llama.attention.layer_norm_rms_epsilon", 1e-5);
    b.f32_kv("llama.rope.freq_base", 10000.0);

    b.add_mat("token_embd.weight".into(), 14, vocab, DIM);
    b.add_norm("output_norm.weight".into(), DIM);
    for l in 0..layers {
        let n = |x: &str| format!("blk.{l}.{x}");
        b.add_norm(n("attn_norm.weight"), DIM);
        b.add_mat(n("attn_q.weight"), 12, HEADS * hd, DIM);
        b.add_mat(n("attn_k.weight"), 12, KV_HEADS * hd, DIM);
        b.add_mat(n("attn_v.weight"), 14, KV_HEADS * hd, DIM);
        b.add_mat(n("attn_output.weight"), 12, DIM, HEADS * hd);
        b.add_norm(n("ffn_norm.weight"), DIM);
        b.add_mat(n("ffn_gate.weight"), 12, ff, DIM);
        b.add_mat(n("ffn_up.weight"), 12, ff, DIM);
        b.add_mat(n("ffn_down.weight"), 14, DIM, ff);
    }

    let mut out = Vec::new();
    out.extend(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((b.tensors.len() as u64).to_le_bytes());
    out.extend(b.kvs.to_le_bytes());
    out.extend(&b.kv);

    let align_mask = alignment - 1;
    let mut off = 0u64;
    for (name, dims, ty, data) in &b.tensors {
        GgufBuilder::push_s(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(ty.to_le_bytes());
        out.extend(off.to_le_bytes());
        off = (off + data.len() as u64 + align_mask as u64) & !(align_mask as u64);
    }
    while out.len() & align_mask != 0 {
        out.push(0);
    }
    for (_, _, _, data) in &b.tensors {
        out.extend(data);
        while out.len() & align_mask != 0 {
            out.push(0);
        }
    }
    out
}

// --- 1. Prefill Planner Validation & Edge-Case Tests ---

#[test]
fn prefill_planner_rejects_invalid_inputs_cleanly() {
    let base = PrefillConfig {
        max_batch_tokens: 64,
        tile_align: 16,
        kv_page_tokens: 16,
        vram_budget: 1 << 20,
        scratch_bytes_per_token: 4096,
        min_tile_bytes: 4096,
        max_ctx: 2048,
        align_kv_pages: true,
    };

    assert_eq!(PrefillPlanner::plan(&base, 0, 0), Err(PrefillError::ZeroPromptLen));
    assert_eq!(
        PrefillPlanner::plan(&PrefillConfig { max_batch_tokens: 0, ..base }, 0, 8),
        Err(PrefillError::ZeroBatchSize)
    );
    assert_eq!(
        PrefillPlanner::plan(&PrefillConfig { scratch_bytes_per_token: 0, ..base }, 0, 8),
        Err(PrefillError::ZeroScratchPerToken)
    );
    assert_eq!(
        PrefillPlanner::plan(&PrefillConfig { kv_page_tokens: 0, ..base }, 0, 8),
        Err(PrefillError::ZeroKvPageTokens)
    );
    assert_eq!(
        PrefillPlanner::plan(&PrefillConfig { tile_align: 0, ..base }, 0, 8),
        Err(PrefillError::InvalidTileAlign(0))
    );
    assert_eq!(
        PrefillPlanner::plan(&PrefillConfig { tile_align: 24, ..base }, 0, 8),
        Err(PrefillError::InvalidTileAlign(24))
    );
    assert_eq!(
        PrefillPlanner::plan(
            &PrefillConfig {
                vram_budget: 2048,
                min_tile_bytes: 4096,
                ..base
            },
            0,
            8
        ),
        Err(PrefillError::InsufficientVram {
            vram_budget: 2048,
            min_tile_bytes: 4096,
        })
    );
    assert_eq!(
        PrefillPlanner::plan(&base, u64::MAX - 2, 10),
        Err(PrefillError::ArithmeticOverflow)
    );
    assert_eq!(
        PrefillPlanner::plan(&base, 2000, 64),
        Err(PrefillError::ContextOverflow {
            start_pos: 2000,
            prompt_len: 64,
            max_ctx: 2048,
        })
    );
}

#[test]
fn prefill_planner_preserves_decode_and_splits_kv_pages_and_tiles() {
    let cfg = PrefillConfig {
        max_batch_tokens: 64,
        tile_align: 32,
        kv_page_tokens: 16,
        vram_budget: 16 * 1024 * 1024,
        scratch_bytes_per_token: 4096,
        min_tile_bytes: 4096,
        max_ctx: 8192,
        align_kv_pages: true,
    };

    // P == 1 decode path stays 100% untouched.
    let dec = PrefillPlanner::plan(&cfg, 7, 1).unwrap();
    assert_eq!(dec.chunks.len(), 1);
    assert!(dec.chunks[0].is_decode);
    assert_eq!(dec.chunks[0].token_count, 1);
    assert_eq!(dec.chunks[0].padded_tokens, 1);
    assert_eq!(dec.submits_saved(), 0);

    // Aligned 128-token prompt -> ceil(128 / 64) = 2 submits.
    let p128 = PrefillPlanner::plan(&cfg, 0, 128).unwrap();
    assert_eq!(p128.effective_batch_tokens, 64);
    assert_eq!(p128.sequential_submits(), 128);
    assert_eq!(p128.batched_submits(), 2);
    assert_eq!(p128.chunks[0].token_count, 64);
    assert_eq!(p128.chunks[1].token_count, 64);

    // Unaligned start_pos = 5 with kv_page_tokens = 16 -> aligns first chunk to page boundary (pos 16).
    let p_unaligned = PrefillPlanner::plan(&cfg, 5, 75).unwrap();
    assert_eq!(p_unaligned.chunks[0].start_pos, 5);
    assert_eq!(p_unaligned.chunks[0].token_count, 11); // 5..16
    assert_eq!(p_unaligned.chunks[1].start_pos, 16);
    assert_eq!(p_unaligned.chunks[1].token_count, 64); // 16..80
    assert_eq!(p_unaligned.chunks.iter().map(|c| c.token_count as u64).sum::<u64>(), 75);

    // Tight VRAM budget (< tile_align * scratch_per_token, >= min_tile_bytes): bounded to fit!
    let tight = PrefillConfig {
        max_batch_tokens: 64,
        tile_align: 32,
        kv_page_tokens: 16,
        vram_budget: 10 * 4096,
        scratch_bytes_per_token: 4096,
        min_tile_bytes: 4096,
        max_ctx: 1024,
        align_kv_pages: false,
    };
    let ptight = PrefillPlanner::plan(&tight, 0, 25).unwrap();
    assert_eq!(ptight.effective_batch_tokens, 10);
    assert_eq!(ptight.batched_submits(), 3); // ceil(25 / 10) = 3
    assert!(ptight.chunks.iter().all(|c| c.scratch_bytes <= tight.vram_budget));
}

// --- 2. Fused Host Reference Batched Matmul + Causal Attention-Mask Equivalence ---

#[test]
fn host_reference_batched_prefill_matches_sequential_within_1e4() {
    let dim = 32;
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 8;
    let ff = 48;
    let ctx = 128;

    let mut rng = Rng(0xfeed_face_cafe_babe);
    let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect()
    };

    let attn_norm = rand_vec(dim, 1.0);
    let wq = rand_vec(heads * head_dim * dim, 0.25);
    let wk = rand_vec(kv_heads * head_dim * dim, 0.25);
    let wv = rand_vec(kv_heads * head_dim * dim, 0.25);
    let wo = rand_vec(dim * heads * head_dim, 0.25);
    let ffn_norm = rand_vec(dim, 1.0);
    let gate = rand_vec(ff * dim, 0.25);
    let up = rand_vec(ff * dim, 0.25);
    let down = rand_vec(dim * ff, 0.25);

    let weights = RefLayerWeights {
        dim,
        heads,
        kv_heads,
        head_dim,
        ff,
        eps: 1e-5,
        attn_scale: 1.0 / (head_dim as f32).sqrt(),
        attn_norm: &attn_norm,
        wq: &wq,
        wk: &wk,
        wv: &wv,
        wo: &wo,
        ffn_norm: &ffn_norm,
        gate: &gate,
        up: &up,
        down: &down,
    };

    for &tile_align in &[16u32, 32, 64] {
        for &(start_pos, prompt_len) in &[(0usize, 1usize), (0, 15), (0, 17), (5, 33), (3, 65)] {
            let x_init = rand_vec((start_pos + prompt_len) * dim, 0.5);
            let k_seed = rand_vec(ctx * kv_heads * head_dim, 0.2);
            let v_seed = rand_vec(ctx * kv_heads * head_dim, 0.2);

            let cfg = PrefillConfig {
                max_batch_tokens: 64,
                tile_align,
                kv_page_tokens: 16,
                vram_budget: 16 << 20,
                scratch_bytes_per_token: 4096,
                min_tile_bytes: 4096,
                max_ctx: ctx as u64,
                align_kv_pages: true,
            };
            let plan = PrefillPlanner::plan(&cfg, start_pos as u64, prompt_len as u64).unwrap();

            let mut x_batched = x_init[start_pos * dim..(start_pos + prompt_len) * dim].to_vec();
            let mut k_batched = k_seed.clone();
            let mut v_batched = v_seed.clone();
            ref_layer_batched(&weights, &plan, &mut x_batched, &mut k_batched, &mut v_batched);

            let mut x_seq = x_init[start_pos * dim..(start_pos + prompt_len) * dim].to_vec();
            let mut k_seq = k_seed.clone();
            let mut v_seq = v_seed.clone();
            ref_layer_sequential(&weights, start_pos, prompt_len, &mut x_seq, &mut k_seq, &mut v_seq);

            let max_x_err = x_batched
                .iter()
                .zip(&x_seq)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let max_k_err = k_batched
                .iter()
                .zip(&k_seq)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let max_v_err = v_batched
                .iter()
                .zip(&v_seq)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));

            assert!(
                max_x_err <= 1e-4,
                "tile={tile_align} start={start_pos} len={prompt_len}: max_x_err={max_x_err}"
            );
            assert!(max_k_err <= 1e-4, "max_k_err={max_k_err}");
            assert!(max_v_err <= 1e-4, "max_v_err={max_v_err}");
        }
    }
}

// --- 3. Real SatinModel / SatinSeq GPU Batched Prefill Equivalence + Submit Reduction ---

#[test]
fn satin_gpu_batched_prefill_matches_sequential_1tok_and_reduces_submits() {
    zebra::cpu::set_exact(true);
    let bytes = build_tiny_llama(32, 512);
    let gguf = Gguf::parse(&bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let ctx = 64;
    let prompt_len = if cfg!(debug_assertions) { 6 } else { 20 };
    let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 37 + 1) % 300) as u32).collect();

    // Sequential 1-token GPU path (P == 1 decode loop)
    let sim_seq = CountingSim::new(false);
    let exec_seq = sim_seq.executes.clone();
    let gpu_seq = SatinModel::build(&model, sim_seq).expect("gpu_seq");
    let seq_exec_after_load = exec_seq.load(Ordering::Relaxed);
    let mut state_seq = State::with_accel(&model, ctx, gpu_seq.seq(ctx).expect("seq1"));
    let mut logits_seq = Vec::with_capacity(prompt.len() * model.cfg.vocab);
    for &t in &prompt {
        logits_seq.extend_from_slice(model.forward(&Serial, &mut state_seq, t));
    }
    let seq_gpu_submits = exec_seq.load(Ordering::Relaxed) - seq_exec_after_load;
    let seq_stats = gpu_seq.dispatch_stats();
    assert_eq!(seq_stats.decode_tokens, prompt.len() as u64);
    assert_eq!(seq_stats.prefill_tokens, 0);
    assert_eq!(seq_stats.sequential_submits, prompt.len() as u64);
    assert_eq!(seq_stats.batched_submits, prompt.len() as u64);

    // Batched prefill GPU path (`verify` exercises `all = Some(...)` across full prompt!)
    let sim_bat = CountingSim::new(false);
    let exec_bat = sim_bat.executes.clone();
    let gpu_bat = SatinModel::build(&model, sim_bat).expect("gpu_bat");
    let bat_exec_after_load = exec_bat.load(Ordering::Relaxed);
    let mut state_bat = State::with_accel(&model, ctx, gpu_bat.seq(ctx).expect("seq2"));
    let logits_bat = model.verify(&Serial, &mut state_bat, &prompt);
    let bat_gpu_submits = exec_bat.load(Ordering::Relaxed) - bat_exec_after_load;
    let bat_stats = gpu_bat.dispatch_stats();

    assert_eq!(bat_stats.prefill_tokens, prompt.len() as u64);
    assert_eq!(bat_stats.decode_tokens, 0);
    assert_eq!(bat_stats.sequential_submits, prompt.len() as u64);
    assert!(
        bat_gpu_submits < seq_gpu_submits,
        "expected batched GPU executes ({bat_gpu_submits}) < sequential ({seq_gpu_submits})"
    );
    assert_eq!(bat_gpu_submits, bat_stats.batched_submits);

    // Exact fp32 equivalence between batched GPU prefill and sequential 1-token GPU decode
    let max_err = logits_seq
        .iter()
        .zip(&logits_bat)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_err <= 1e-4, "GPU batched vs sequential max fp32 err = {max_err}");

    // Now run 1 decode token (P == 1) after prefill and confirm decode path remains untouched
    let next_tok = 42u32;
    let want_next = model.forward(&Serial, &mut state_seq, next_tok).to_vec();
    let got_next = model.forward(&Serial, &mut state_bat, next_tok).to_vec();
    let dec_err = want_next
        .iter()
        .zip(&got_next)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(dec_err <= 1e-4, "post-prefill decode err = {dec_err}");
    assert_eq!(gpu_bat.dispatch_stats().decode_tokens, 1);
}

// --- 4. ElopeWeightLoader Planner, Fallback & End-to-End Simulated GA104 Tests ---

#[test]
fn elope_planner_chunks_16_and_32_mib_and_handles_gguf_alignment_and_fallbacks() {
    // 50 MiB tensor at BLOCK-aligned offset with 16 MiB chunks -> 16 + 16 + 16 + 2 MiB = 4 Elope chunks
    let fifty_mib = 50 * 1024 * 1024;
    let segs16 = plan_tensor_transfer(4096, fifty_mib, 0x1000_0000, ElopeChunkSize::MiB16, true).unwrap();
    assert_eq!(segs16.len(), 4);
    assert!(segs16.iter().all(|s| s.route == TransferRoute::ElopeDirect));
    assert_eq!(segs16[0].len, SLOT_MAX / 2);
    assert_eq!(segs16[3].len, 2 * 1024 * 1024);

    // 50 MiB tensor with 32 MiB chunks -> 32 + 18 MiB = 2 Elope chunks
    let segs32 = plan_tensor_transfer(4096, fifty_mib, 0x1000_0000, ElopeChunkSize::MiB32, true).unwrap();
    assert_eq!(segs32.len(), 2);
    assert_eq!(segs32[0].len, SLOT_MAX);
    assert_eq!(segs32[1].len, 18 * 1024 * 1024);

    // Real GGUF 32-byte-aligned tensor (file_offset = 0x20, len = 16 MiB + 128)
    let len = (16 << 20) + 128;
    let segs_gguf = plan_tensor_transfer(32, len, 0x1000_0000, ElopeChunkSize::MiB16, true).unwrap();
    assert_eq!(segs_gguf[0].route, TransferRoute::CopyStaging(FallbackReason::UnalignedSource));
    assert_eq!(segs_gguf[0].len, BLOCK - 32);
    assert_eq!(segs_gguf[1].route, TransferRoute::ElopeDirect);
    assert_eq!(segs_gguf[2].route, TransferRoute::CopyStaging(FallbackReason::SubBlockTail));
    assert_eq!(segs_gguf.iter().map(|s| s.len).sum::<u64>(), len);

    // Unsupported hardware routes 100% through CopyStaging
    let segs_no_hw = plan_tensor_transfer(4096, 8 << 20, 0x1000_0000, ElopeChunkSize::MiB16, false).unwrap();
    assert_eq!(
        segs_no_hw,
        vec![zebra_satin::elope_loader::TransferSegment {
            file_offset: 4096,
            vram_offset: 0,
            len: 8 << 20,
            route: TransferRoute::CopyStaging(FallbackReason::UnsupportedHardware),
        }]
    );

    // Unaligned target VA routes safely through CopyStaging
    let segs_unaligned_va =
        plan_tensor_transfer(4096, 8 << 20, 0x1000_0008, ElopeChunkSize::MiB16, true).unwrap();
    assert_eq!(
        segs_unaligned_va[0].route,
        TransferRoute::CopyStaging(FallbackReason::UnalignedTarget)
    );

    // u64 overflow returns Err cleanly (zero panic)
    assert!(plan_tensor_transfer(u64::MAX - 10, 64, 0x1000_0000, ElopeChunkSize::MiB16, true).is_err());
}

#[test]
fn satin_model_loads_weights_via_real_sex_elope_and_falls_back_on_corruption() {
    zebra::cpu::set_exact(true);
    // Use 4096-byte GGUF tensor alignment and ff=1024 so multiple weight matrices are >= 4096 bytes and BLOCK-aligned.
    let gguf_bytes = build_tiny_llama(4096, 1024);
    let gguf = Gguf::parse(&gguf_bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let ctx = 32;

    // 1. Clean Elope direct-load path on simulated GA104
    let (mut plat, gpu) = SharedPlatform::new(true);
    let slot_bytes = 16 * BLOCK; // 64 KiB slots in simulator range
    let slot_reg = plat.take((2 * slot_bytes).div_ceil(4096)).expect("slots");
    let slots = [
        Buffer { va: slot_reg.va, bytes: slot_bytes },
        Buffer { va: slot_reg.va + slot_bytes, bytes: slot_bytes },
    ];
    let mut drive = GpuDrive {
        gpu: gpu.clone(),
        slots: slots.to_vec(),
        file: gguf_bytes.clone(),
        corrupt_at: Vec::new(),
        transient_flips: Vec::new(),
    };

    let satin_elope = SatinModel::build_with_elope(
        &model,
        plat,
        Some(ElopeOptions {
            source: &mut drive,
            slots: &slots,
            gguf_bytes: &gguf_bytes,
            chunk_size: ElopeChunkSize::MiB16,
        }),
    )
    .expect("build_with_elope");

    let stats = satin_elope.elope_stats();
    assert!(stats.elope_chunks > 0, "expected real Elope chunks > 0, got {stats:?}");
    assert!(stats.elope_bytes > 0, "expected Elope bytes > 0");
    assert!(
        stats.extra_cpu_copies_avoided >= stats.elope_chunks,
        "expected extra_cpu_copies_avoided >= elope_chunks, got {stats:?}"
    );
    assert_eq!(stats.checksum_fallbacks, 0);

    // Compare logits against CPU reference
    let tokens: &[u32] = if cfg!(debug_assertions) {
        &[1u32, 42, 199]
    } else {
        &[1u32, 42, 199, 7, 15, 299]
    };
    let mut cpu_state = State::new(&model, ctx);
    let mut gpu_state = State::with_accel(&model, ctx, satin_elope.seq(ctx).expect("seq"));
    let cpu_logits = model.verify(&Serial, &mut cpu_state, tokens);
    let gpu_logits = model.verify(&Serial, &mut gpu_state, tokens);
    let err = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err <= 2e-3, "Elope-loaded model logits err = {err}");

    // 2. Permanent checksum mismatch on a tensor block -> clean fallback to copy.comp staging!
    let (mut plat2, gpu2) = SharedPlatform::new(true);
    let slot_reg2 = plat2.take((2 * slot_bytes).div_ceil(4096)).expect("slots2");
    let slots2 = [
        Buffer { va: slot_reg2.va, bytes: slot_bytes },
        Buffer { va: slot_reg2.va + slot_bytes, bytes: slot_bytes },
    ];
    // Corrupt an offset inside the first large BLOCK-aligned weight tensor (`token_embd.weight`)
    let corrupt_off = (model.embed.data.as_ptr() as usize - gguf_bytes.as_ptr() as usize) as u64;
    let mut drive2 = GpuDrive {
        gpu: gpu2.clone(),
        slots: slots2.to_vec(),
        file: gguf_bytes.clone(),
        corrupt_at: vec![corrupt_off + 128],
        transient_flips: Vec::new(),
    };

    let satin_fallback = SatinModel::build_with_elope(
        &model,
        plat2,
        Some(ElopeOptions {
            source: &mut drive2,
            slots: &slots2,
            gguf_bytes: &gguf_bytes,
            chunk_size: ElopeChunkSize::MiB32,
        }),
    )
    .expect("build_with_elope fallback");

    let fb_stats = satin_fallback.elope_stats();
    assert!(
        fb_stats.checksum_fallbacks >= 1,
        "expected checksum fallback on corrupted block, got {fb_stats:?}"
    );
    assert!(
        fb_stats.fallback_bytes >= model.embed.data.len() as u64,
        "expected fallback_bytes >= corrupted tensor size, got {fb_stats:?}"
    );
    assert!(fb_stats.elope_chunks > 0, "uncorrupted tensors still streamed via Elope");

    // Verify 100% #1704 integrity: logits STILL match CPU despite drive corruption!
    let mut gpu_fb_state = State::with_accel(&model, ctx, satin_fallback.seq(ctx).expect("seq_fb"));
    let gpu_fb_logits = model.verify(&Serial, &mut gpu_fb_state, tokens);
    let fb_err = cpu_logits
        .iter()
        .zip(&gpu_fb_logits)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(fb_err <= 2e-3, "corrupt-fallback model logits err = {fb_err}");
}

#[test]
fn elope_weight_loader_fallback_telemetry_when_unsupported_hw() {
    let (plat, gpu) = SharedPlatform::new(false);
    let setup = ComputeSetup {
        local_memory: sim::VA + (6 << 20),
        local_memory_bytes: 1 << 20,
        local_per_tpc: 0,
        max_sm_count: 40,
    };
    let mut dev = Device::new(plat, sim::VA, 1 << 20, setup).unwrap();
    let mut loader = ElopeWeightLoader::new(None, ElopeChunkSize::MiB16, 64 * BLOCK);
    let dst = Buffer {
        va: sim::VA + (2 << 20),
        bytes: 8 * BLOCK,
    };
    let payload: Vec<u8> = (0..(8 * BLOCK as usize)).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
    let mut staged_copy_calls = 0u64;

    struct DummySrc;
    impl Source for DummySrc {
        fn read(&mut self, _: u64, _: usize, _: u64, _: bool, _: &mut [u8]) -> Result<Got, u64> {
            Err(0)
        }
    }

    loader
        .stream_tensor(
            &mut dev,
            None::<&mut DummySrc>,
            Some(0),
            dst,
            &payload,
            |d, seg_dst, seg_bytes| {
                staged_copy_calls += 1;
                let words: Vec<u32> = seg_bytes
                    .chunks(4)
                    .map(|c| {
                        let mut b = [0u8; 4];
                        b[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(b)
                    })
                    .collect();
                d.queue.write(seg_dst.va, &words);
                Ok(())
            },
        )
        .unwrap();

    let stats = loader.stats();
    assert_eq!(staged_copy_calls, 1);
    assert_eq!(stats.elope_chunks, 0);
    assert_eq!(stats.elope_bytes, 0);
    assert_eq!(stats.extra_cpu_copies_avoided, 0);
    assert_eq!(stats.fallback_bytes, payload.len() as u64);
    assert_eq!(stats.unsupported_hw_fallbacks, 1);

    let mut out_words = vec![0u32; payload.len() / 4];
    gpu.lock().unwrap().sim.read(dst.va, &mut out_words);
    let out_bytes: Vec<u8> = out_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(out_bytes, payload);
    loader.close(&mut dev).unwrap();

    // End-to-end SatinModel::build with odd-block Q6_K embedding/output (319 * 210 = 66,990 B)
    let odd_gguf_bytes = build_tiny_llama_with_vocab(32, 512, 1, 319);
    let odd_gguf = Gguf::parse(&odd_gguf_bytes).expect("odd gguf");
    let odd_model = Model::load(&odd_gguf).expect("odd model");
    assert_eq!(odd_model.output.data.len(), 66_990);
    let odd_satin = SatinModel::build(&odd_model, CountingSim::new(false))
        .expect("SatinModel::build must handle 66,990-byte Q6_K tensor via Vram::take");
    assert!(odd_satin.elope_stats().fallback_bytes >= 66_990);
}

#[test]
fn bench_batched_prefill_dispatch_reduction_and_throughput() {
    // 1. Host reference batched matmul / causal attention dispatch reduction (N=256, B=64 -> 4 submits)
    let dim = 64;
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 16;
    let ff = 128;
    let prompt_len = 256usize;
    let ctx = 256usize;
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect()
    };
    let w = RefLayerWeights {
        dim,
        heads,
        kv_heads,
        head_dim,
        ff,
        eps: 1e-5,
        attn_scale: 1.0 / (head_dim as f32).sqrt(),
        attn_norm: &rand_vec(dim, 1.0),
        wq: &rand_vec(heads * head_dim * dim, 0.2),
        wk: &rand_vec(kv_heads * head_dim * dim, 0.2),
        wv: &rand_vec(kv_heads * head_dim * dim, 0.2),
        wo: &rand_vec(dim * heads * head_dim, 0.2),
        ffn_norm: &rand_vec(dim, 1.0),
        gate: &rand_vec(ff * dim, 0.2),
        up: &rand_vec(ff * dim, 0.2),
        down: &rand_vec(dim * ff, 0.2),
    };
    let cfg = PrefillConfig {
        max_batch_tokens: 64,
        tile_align: 64,
        kv_page_tokens: 16,
        vram_budget: 64 << 20,
        scratch_bytes_per_token: 4096,
        min_tile_bytes: 4096,
        max_ctx: ctx as u64,
        align_kv_pages: true,
    };
    let plan = PrefillPlanner::plan(&cfg, 0, prompt_len as u64).unwrap();
    assert_eq!(plan.sequential_submits(), 256);
    assert_eq!(plan.batched_submits(), 4); // ceil(256 / 64)

    let mut x_bat = rand_vec(prompt_len * dim, 0.5);
    let mut k_bat = vec![0.0f32; ctx * kv_heads * head_dim];
    let mut v_bat = vec![0.0f32; ctx * kv_heads * head_dim];
    let t0 = Instant::now();
    ref_layer_batched(&w, &plan, &mut x_bat, &mut k_bat, &mut v_bat);
    let ref_bat_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Real SatinModel GPU submit-reduction micro-bench (N=32 in release, N=6 in debug)
    zebra::cpu::set_exact(true);
    let bytes = build_tiny_llama(32, 512);
    let gguf = Gguf::parse(&bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let n_tokens = if cfg!(debug_assertions) { 6usize } else { 32usize };
    let prompt: Vec<u32> = (0..n_tokens).map(|i| ((i * 19 + 3) % 300) as u32).collect();

    let sim_bat = CountingSim::new(false);
    let exec_bat = sim_bat.executes.clone();
    let gpu_bat = SatinModel::build(&model, sim_bat).expect("gpu_bat");
    let base_exec = exec_bat.load(Ordering::Relaxed);
    let mut state_bat = State::with_accel(&model, 64, gpu_bat.seq(64).expect("seq"));
    let t_gpu = Instant::now();
    let _logits = model.prefill(&Serial, &mut state_bat, &prompt);
    let gpu_bat_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
    let bat_submits = exec_bat.load(Ordering::Relaxed) - base_exec;
    let stats = gpu_bat.dispatch_stats();
    assert_eq!(stats.sequential_submits, n_tokens as u64);
    assert_eq!(stats.batched_submits, bat_submits);
    assert!(bat_submits <= 2, "expected <= 2 batched submits for 32 tokens, got {bat_submits}");

    eprintln!(
        "[bench] ref_batched_256tok={ref_bat_ms:.2}ms submits=256->4 | sim_gpu_32tok={gpu_bat_ms:.2}ms submits={}->{} ({:.1}x submit reduction)",
        stats.sequential_submits,
        stats.batched_submits,
        stats.submit_reduction_ratio()
    );
}

#[test]
fn satin_gpu_multi_chunk_kv_page_boundary_preserves_logits_and_kv_cache() {
    zebra::cpu::set_exact(true);
    let bytes = build_tiny_llama_layers(32, 512, 2);
    let gguf = Gguf::parse(&bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let ctx = 64;
    let prime: Vec<u32> = (0..12).map(|i| ((i * 11 + 5) % 300) as u32).collect();
    let tail: Vec<u32> = (0..10).map(|i| ((i * 23 + 9) % 300) as u32).collect();

    let sim_seq = CountingSim::new(false);
    let gpu_seq = SatinModel::build(&model, sim_seq).expect("gpu_seq");
    let mut state_seq = State::with_accel(&model, ctx, gpu_seq.seq(ctx).expect("seq1"));
    for &t in &prime {
        model.forward(&Serial, &mut state_seq, t);
    }
    let mut want_logits = Vec::with_capacity(tail.len() * model.cfg.vocab);
    for &t in &tail {
        want_logits.extend_from_slice(model.forward(&Serial, &mut state_seq, t));
    }

    let sim_bat = CountingSim::new(false);
    let exec_bat = sim_bat.executes.clone();
    let gpu_bat = SatinModel::build(&model, sim_bat).expect("gpu_bat");
    let mut state_bat = State::with_accel(&model, ctx, gpu_bat.seq(ctx).expect("seq2"));
    for &t in &prime {
        model.forward(&Serial, &mut state_bat, t);
    }
    let before_exec = exec_bat.load(Ordering::Relaxed);
    let before_submits = gpu_bat.dispatch_stats().batched_submits;
    // pos = 12, n = 10 with kv_page_tokens = 16 -> splits at page boundary into [12..16) + [16..22) = 2 submits!
    let got_logits = model.verify(&Serial, &mut state_bat, &tail);
    let exec_delta = exec_bat.load(Ordering::Relaxed) - before_exec;
    let submit_delta = gpu_bat.dispatch_stats().batched_submits - before_submits;
    assert_eq!(exec_delta, 2, "expected 2 submits for [12..16) + [16..22)");
    assert_eq!(submit_delta, 2);

    let max_err = want_logits
        .iter()
        .zip(&got_logits)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(max_err <= 1e-4, "KV-page split logits err = {max_err}");

    let (layers, _) = state_seq.kv_shape();
    let total_pos = prime.len() + tail.len();
    let (mut k_seq, mut v_seq, mut k_bat, mut v_bat) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for l in 0..layers {
        state_seq.save_layer(l, total_pos, &mut k_seq, &mut v_seq);
        state_bat.save_layer(l, total_pos, &mut k_bat, &mut v_bat);
    }
    assert_eq!(k_seq, k_bat, "KV key cache mismatch across KV-page split");
    assert_eq!(v_seq, v_bat, "KV value cache mismatch across KV-page split");
}

#[test]
fn satin_gpu_prefill_and_all_plus_last_match_sequential_forward() {
    zebra::cpu::set_exact(true);
    let bytes = build_tiny_llama_layers(32, 512, 2);
    let gguf = Gguf::parse(&bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let ctx = 64;
    let prompt: Vec<u32> = [3u32, 77, 15, 240, 19, 101].to_vec();

    // Sequential reference
    let gpu_seq = SatinModel::build(&model, CountingSim::new(false)).expect("gpu_seq");
    let mut state_seq = State::with_accel(&model, ctx, gpu_seq.seq(ctx).expect("seq1"));
    let mut want_all = Vec::with_capacity(prompt.len() * model.cfg.vocab);
    for &t in &prompt {
        want_all.extend_from_slice(model.forward(&Serial, &mut state_seq, t));
    }
    let want_last = &want_all[(prompt.len() - 1) * model.cfg.vocab..];

    // 1. model.prefill (`all = None, last = Some`)
    let gpu_pre = SatinModel::build(&model, CountingSim::new(false)).expect("gpu_pre");
    let mut state_pre = State::with_accel(&model, ctx, gpu_pre.seq(ctx).expect("seq2"));
    let got_last = model.prefill(&Serial, &mut state_pre, &prompt);
    let pre_err = want_last
        .iter()
        .zip(got_last)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(pre_err <= 1e-4, "model.prefill last-logit err = {pre_err}");
    assert_eq!(gpu_pre.dispatch_stats().batched_submits, 1);

    // 2. Direct Accel::run(`all = Some, last = Some`)
    let gpu_both = SatinModel::build(&model, CountingSim::new(false)).expect("gpu_both");
    let mut accel = gpu_both.seq(ctx).expect("seq3");
    let dim = model.cfg.dim;
    let vocab = model.cfg.vocab;
    let mut x = vec![0.0f32; prompt.len() * dim];
    for (i, &tok) in prompt.iter().enumerate() {
        model.embed.row_f32(tok as usize, &mut x[i * dim..(i + 1) * dim]);
    }
    let mut got_all = vec![0.0f32; prompt.len() * vocab];
    let mut got_last_both = vec![0.0f32; vocab];
    accel.run(0, &x, Some(&mut got_all), Some(&mut got_last_both));
    let all_err = want_all
        .iter()
        .zip(&got_all)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(all_err <= 1e-4, "Accel::run(all=Some, last=Some) all err = {all_err}");
    assert_eq!(got_last_both, got_all[(prompt.len() - 1) * vocab..]);
}

#[test]
fn satin_gpu_4_layer_tight_heap_prefill_does_not_oom() {
    zebra::cpu::set_exact(true);
    // 4 layers => 68 dispatches/token * 2048 B = 139,264 B/token.
    // On Sim's 2 MiB device heap, old 13 * 1408 underestimated by 1.76x and hit OutOfMemory;
    // exact accounting bounds chunks to fit cleanly without OOM.
    let bytes = build_tiny_llama_layers(32, 512, 4);
    let gguf = Gguf::parse(&bytes).expect("gguf");
    let model = Model::load(&gguf).expect("model");
    let ctx = 64;
    let prompt: Vec<u32> = (0..12).map(|i| ((i * 29 + 7) % 300) as u32).collect();

    let gpu_seq = SatinModel::build(&model, CountingSim::new(false)).expect("gpu_seq");
    let mut state_seq = State::with_accel(&model, ctx, gpu_seq.seq(ctx).expect("seq1"));
    let mut want_last = Vec::new();
    for &t in &prompt {
        want_last = model.forward(&Serial, &mut state_seq, t).to_vec();
    }

    let gpu_bat = SatinModel::build(&model, CountingSim::new(false)).expect("gpu_bat");
    let mut state_bat = State::with_accel(&model, ctx, gpu_bat.seq(ctx).expect("seq2"));
    let got_last = model.prefill(&Serial, &mut state_bat, &prompt);
    let err = want_last
        .iter()
        .zip(got_last)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err <= 1e-4, "4-layer tight-heap prefill err = {err}");
    let stats = gpu_bat.dispatch_stats();
    assert!(stats.batched_submits >= 2 && stats.batched_submits < prompt.len() as u64);
}

#[test]
fn elope_edge_cases_partial_fallback_and_32_aligned_gguf() {
    // 1. Overflow & zero-byte planning checks
    assert!(plan_tensor_transfer(0, 8192, u64::MAX - 4096, ElopeChunkSize::MiB16, true).is_err());
    assert!(plan_tensor_transfer(0, 0, 0x1000_0000, ElopeChunkSize::MiB16, true)
        .unwrap()
        .is_empty());

    // 2. Undersized dst, zero-byte stream_tensor, ElopeError::Read, ElopeError::Gpu, and multi-chunk partial fallback
    let (mut plat, gpu) = SharedPlatform::new(true);
    let slot_bytes = 4 * BLOCK;
    let slot_reg = plat.take((2 * slot_bytes).div_ceil(4096)).expect("slots");
    let slots = [
        Buffer { va: slot_reg.va, bytes: slot_bytes },
        Buffer { va: slot_reg.va + slot_bytes, bytes: slot_bytes },
    ];
    let compute = ComputeSetup {
        local_memory: sim::VA + (6 << 20),
        local_memory_bytes: 1 << 20,
        local_per_tpc: 0,
        max_sm_count: 40,
    };
    let sysmem_reg = plat.take(128).expect("dev_sysmem");
    let mut dev = Device::new(plat, sysmem_reg.va, sysmem_reg.bytes, compute).unwrap();

    // 16 * BLOCK payload split into 2 chunks of 8 * BLOCK each
    let payload: Vec<u8> = (0..(16 * BLOCK as usize))
        .map(|i| ((i.wrapping_mul(37) + 11) & 0xff) as u8)
        .collect();
    let dst_va = sim::VA + (4 << 20);
    let dst = Buffer {
        va: dst_va,
        bytes: payload.len() as u64,
    };

    // Multi-chunk partial fallback: chunk 0 [0..8*BLOCK) succeeds via Elope, chunk 1 [8*BLOCK..16*BLOCK) corrupt!
    let elope = Elope::new(&mut dev, &slots).unwrap();
    let mut loader = ElopeWeightLoader::with_chunk_bytes(Some(elope), 8 * BLOCK, 4 * BLOCK).unwrap();
    let mut drive = GpuDrive {
        gpu: gpu.clone(),
        slots: slots.to_vec(),
        file: payload.clone(),
        corrupt_at: vec![9 * BLOCK + 17],
        transient_flips: Vec::new(),
    };

    // Zero-byte tensor is a clean no-op
    loader
        .stream_tensor(&mut dev, Some(&mut drive), Some(0), dst, &[], |_, _, _| {
            panic!("zero-byte tensor must not copy")
        })
        .unwrap();

    // Undersized dst is cleanly rejected before any GPU write
    assert!(loader
        .stream_tensor(
            &mut dev,
            Some(&mut drive),
            Some(0),
            Buffer { va: dst_va, bytes: 4096 },
            &payload[..8192],
            |_, _, _| panic!("undersized dst must not copy")
        )
        .is_err());

    let mut fallback_calls = 0u64;
    let mut fallback_ranges = Vec::new();
    loader
        .stream_tensor(&mut dev, Some(&mut drive), Some(0), dst, &payload, |d, seg_dst, seg_bytes| {
            fallback_calls += 1;
            fallback_ranges.push((seg_dst.va - dst_va, seg_bytes.len() as u64));
            let words: Vec<u32> = seg_bytes
                .chunks(4)
                .map(|c| {
                    let mut b = [0u8; 4];
                    b[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(b)
                })
                .collect();
            d.queue.write(seg_dst.va, &words);
            Ok(())
        })
        .unwrap();

    let st = loader.stats();
    assert_eq!(st.elope_chunks, 1, "chunk 0 must succeed via Elope");
    assert_eq!(st.elope_bytes, 8 * BLOCK);
    assert_eq!(st.checksum_fallbacks, 1, "chunk 1 must trigger 1 checksum fallback");
    assert_eq!(st.read_fallbacks, 0);
    assert_eq!(st.fallback_bytes, 8 * BLOCK);
    assert_eq!(fallback_calls, 1, "chunk 0 must NOT be double-copied");
    assert_eq!(fallback_ranges, vec![(8 * BLOCK, 8 * BLOCK)]);

    let mut vram_words = vec![0u32; payload.len() / 4];
    gpu.lock().unwrap().sim.read(dst_va, &mut vram_words);
    let vram_bytes: Vec<u8> = vram_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(vram_bytes, payload, "VRAM must match payload 100% after partial fallback");

    // ElopeError::Read increments read_fallbacks (NOT checksum_fallbacks)
    struct ReadErrSrc;
    impl Source for ReadErrSrc {
        fn read(&mut self, _: u64, _: usize, _: u64, _: bool, _: &mut [u8]) -> Result<Got, u64> {
            Err(5)
        }
    }
    let mut read_err_src = ReadErrSrc;
    loader
        .stream_tensor(
            &mut dev,
            Some(&mut read_err_src),
            Some(0),
            Buffer { va: dst_va, bytes: 8 * BLOCK },
            &payload[..8 * BLOCK as usize],
            |_, _, _| Ok(()),
        )
        .unwrap();
    let st2 = loader.stats();
    assert_eq!(st2.read_fallbacks, 1);
    assert_eq!(st2.checksum_fallbacks, 1);

    // ElopeError::Gpu must propagate as Err and NOT run fallback_copy
    // Trigger Queue error via failing Queue wrapper
    struct FailQueue;
    impl Queue for FailQueue {
        fn write(&mut self, _: u64, _: &[u32]) {}
        fn read(&mut self, _: u64, _: &mut [u32]) {}
        fn execute(&mut self, _: u64, _: u32) -> Result<(), &'static str> {
            Err("simulated GPU reset")
        }
    }
    let mut fail_dev = Device::new(FailQueue, sim::VA, 1 << 20, compute).unwrap();
    let fail_elope = Elope::new(&mut fail_dev, &slots).unwrap();
    let mut fail_loader = ElopeWeightLoader::with_chunk_bytes(Some(fail_elope), 8 * BLOCK, 4 * BLOCK).unwrap();
    let mut dummy_ok = GpuDrive {
        gpu: gpu.clone(),
        slots: slots.to_vec(),
        file: payload.clone(),
        corrupt_at: Vec::new(),
        transient_flips: Vec::new(),
    };
    let gpu_res = fail_loader.stream_tensor(
        &mut fail_dev,
        Some(&mut dummy_ok),
        Some(0),
        Buffer { va: dst_va, bytes: 8 * BLOCK },
        &payload[..8 * BLOCK as usize],
        |_, _, _| panic!("ElopeError::Gpu must propagate without calling fallback_copy"),
    );
    assert!(gpu_res.is_err(), "expected ElopeError::Gpu propagation");
    drop(fail_loader);

    // Odd-block Q6_K tensor regression (210 B and 319 * 210 = 66,990 B, where len % 4 == 2):
    // Vram::take rounds allocation to 4-byte multiple (212 B / 66,992 B), so stream_tensor succeeds.
    for &q6k_len in &[210usize, 66_990usize] {
        let odd_q6k: Vec<u8> = (0..q6k_len).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
        let alloc_bytes = (q6k_len as u64).max(4).next_multiple_of(4);
        let odd_dst = Buffer {
            va: dst_va,
            bytes: alloc_bytes,
        };
        let mut wrote_len = 0usize;
        loader
            .stream_tensor(
                &mut dev,
                None::<&mut GpuDrive>,
                Some(32),
                odd_dst,
                &odd_q6k,
                |d, seg_dst, seg_bytes| {
                    wrote_len = seg_bytes.len();
                    let words: Vec<u32> = seg_bytes
                        .chunks(4)
                        .map(|c| {
                            let mut b = [0u8; 4];
                            b[..c.len()].copy_from_slice(c);
                            u32::from_le_bytes(b)
                        })
                        .collect();
                    d.queue.write(seg_dst.va, &words);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(wrote_len, q6k_len);
        let mut out_w = vec![0u32; q6k_len.div_ceil(4)];
        gpu.lock().unwrap().sim.read(dst_va, &mut out_w);
        let out_b: Vec<u8> = out_w.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(&out_b[..q6k_len], &odd_q6k[..]);
    }
    loader.close(&mut dev).unwrap();

    // End-to-end SatinModel::build with odd-block Q6_K embedding/output (319 * 210 = 66,990 B)
    let odd_gguf_bytes = build_tiny_llama_with_vocab(32, 512, 1, 319);
    let odd_gguf = Gguf::parse(&odd_gguf_bytes).expect("odd gguf");
    let odd_model = Model::load(&odd_gguf).expect("odd model");
    assert_eq!(odd_model.output.data.len(), 66_990);
    let odd_satin = SatinModel::build(&odd_model, CountingSim::new(false))
        .expect("SatinModel::build must handle 66,990-byte Q6_K tensor via Vram::take");
    assert!(odd_satin.elope_stats().fallback_bytes >= 66_990);

    // 3. End-to-end SatinModel::build_with_elope on a 32-byte-aligned GGUF
    zebra::cpu::set_exact(true);
    let gguf_32 = build_tiny_llama_layers(32, 1024, 2);
    let g32 = Gguf::parse(&gguf_32).expect("gguf32");
    let m32 = Model::load(&g32).expect("model32");
    let (mut plat32, gpu32) = SharedPlatform::new(true);
    let s32_bytes = 16 * BLOCK;
    let s32_reg = plat32.take((2 * s32_bytes).div_ceil(4096)).expect("slots32");
    let slots32 = [
        Buffer { va: s32_reg.va, bytes: s32_bytes },
        Buffer { va: s32_reg.va + s32_bytes, bytes: s32_bytes },
    ];
    let mut drv32 = GpuDrive {
        gpu: gpu32,
        slots: slots32.to_vec(),
        file: gguf_32.clone(),
        corrupt_at: Vec::new(),
        transient_flips: Vec::new(),
    };
    let satin32 = SatinModel::build_with_elope(
        &m32,
        plat32,
        Some(ElopeOptions {
            source: &mut drv32,
            slots: &slots32,
            gguf_bytes: &gguf_32,
            chunk_size: ElopeChunkSize::MiB16,
        }),
    )
    .expect("build_with_elope 32-aligned GGUF");
    let st32 = satin32.elope_stats();
    assert!(st32.alignment_fallbacks > 0, "expected GGUF unaligned head/tail fallbacks, got {st32:?}");
    assert!(st32.elope_chunks > 0, "expected Elope chunks on BLOCK-aligned tensor bodies, got {st32:?}");
    let mut cpu32 = State::new(&m32, 32);
    let mut gpu32_st = State::with_accel(&m32, 32, satin32.seq(32).expect("seq32"));
    let want32 = m32.forward(&Serial, &mut cpu32, 42).to_vec();
    let got32 = m32.forward(&Serial, &mut gpu32_st, 42).to_vec();
    let err32 = want32.iter().zip(&got32).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err32 <= 2e-3, "32-byte aligned GGUF Elope err = {err32}");
}
