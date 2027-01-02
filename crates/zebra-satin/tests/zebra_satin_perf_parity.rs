// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial hardening, and `--release` `black_box` BEFORE -> AFTER benchmarks
//! for `zebra-satin` (RTX 3070 GPU bridge on Satin + Bobbin + Elope).

#[allow(dead_code, unused_imports, clippy::all)]
#[path = "../../sex-satin/tests/sim.rs"]
mod sim;

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use sex_elope::{Got, Source, BLOCK, SLOT_MAX};
use sex_satin::device::{Buffer, Device, Queue};
use sex_satin::push::ComputeSetup;
use zebra::gguf::Gguf;
use zebra::model::{Model, State};
use zebra::ops::Serial;
use zebra_cli::GpuBackend;
use zebra_satin::elope_loader::{
    plan_tensor_transfer_bytes, ElopeChunkSize, ElopeWeightLoader,
};
use zebra_satin::prefill::{
    ref_causal_attention, ref_layer_batched, ref_layer_sequential, ref_matmul_tiled,
    ref_rmsnorm_rows, PrefillConfig, PrefillError, PrefillPlanner, RefLayerWeights,
};
use zebra_satin::{Platform, Region, SatinModel};

struct CountingSim {
    q: sim::SimQueue,
    next: u64,
    executes: Arc<AtomicU64>,
    dev_pages: u64,
    stage_pages: u64,
}

impl CountingSim {
    fn new() -> Self {
        Self {
            q: sim::SimQueue(sim::Gpu::new()),
            next: sim::VA,
            executes: Arc::new(AtomicU64::new(0)),
            dev_pages: 512,
            stage_pages: 64,
        }
    }

    fn take(&mut self, pages: u64) -> Result<Region, String> {
        let bytes = pages
            .checked_mul(4096)
            .ok_or_else(|| "page byte overflow".to_string())?;
        let va = (self.next + 0xffff) & !0xffff;
        if va.checked_add(bytes).map_or(true, |end| end > sim::VA + sim::SIZE as u64) {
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
        (self.dev_pages, self.stage_pages)
    }
    fn log(&self, _line: &str) {}
}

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

const F32: u32 = 0;
const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
const A4: u32 = zebra::quant::A4_64_ID;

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

fn affine(r: &mut Rng, ty: u32, rows: usize, cols: usize) -> Vec<u8> {
    use zebra::quant::{GgmlType, Head};
    let Some(GgmlType::Affine(a)) = GgmlType::from_u32(ty) else {
        unreachable!()
    };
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

fn push_s(out: &mut Vec<u8>, v: &str) {
    out.extend((v.len() as u64).to_le_bytes());
    out.extend(v.as_bytes());
}

fn tiny_model(arch: &str, layers: usize, t: [u32; 8]) -> Vec<u8> {
    struct Builder {
        kv: Vec<u8>,
        kvs: u64,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }
    impl Builder {
        fn u32_kv(&mut self, k: &str, v: u32) {
            push_s(&mut self.kv, k);
            self.kv.extend(4u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.kvs += 1;
        }
        fn f32_kv(&mut self, k: &str, v: f32) {
            push_s(&mut self.kv, k);
            self.kv.extend(6u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.kvs += 1;
        }
        fn str_kv(&mut self, k: &str, v: &str) {
            push_s(&mut self.kv, k);
            self.kv.extend(8u32.to_le_bytes());
            push_s(&mut self.kv, v);
            self.kvs += 1;
        }
        fn add_mat(&mut self, name: String, ty: u32, rows: usize, cols: usize, rng: &mut Rng) {
            let data = kquant(rng, ty, rows, cols);
            self.tensors.push((name, vec![cols as u64, rows as u64], ty, data));
        }
        fn add_norm(&mut self, name: String, n: usize, rng: &mut Rng) {
            let data = (0..n)
                .flat_map(|_| (0.8 + 0.4 * rng.unit()).to_le_bytes())
                .collect();
            self.tensors.push((name, vec![n as u64], F32, data));
        }
    }

    const DIM: usize = 256;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const FF: usize = 512;
    const VOCAB: usize = 320;
    let hd = DIM / HEADS;
    let mut r = Rng(0x5a7_1e5_2026);
    let mut b = Builder {
        kv: Vec::new(),
        kvs: 0,
        tensors: Vec::new(),
    };

    b.str_kv("general.architecture", arch);
    b.u32_kv("general.alignment", 32);
    b.u32_kv(&format!("{arch}.context_length"), 64);
    b.u32_kv(&format!("{arch}.embedding_length"), DIM as u32);
    b.u32_kv(&format!("{arch}.block_count"), layers as u32);
    b.u32_kv(&format!("{arch}.feed_forward_length"), FF as u32);
    b.u32_kv(&format!("{arch}.attention.head_count"), HEADS as u32);
    b.u32_kv(&format!("{arch}.attention.head_count_kv"), KV_HEADS as u32);
    b.f32_kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
    b.f32_kv(&format!("{arch}.rope.freq_base"), 10000.0);

    b.add_mat("token_embd.weight".into(), t[0], VOCAB, DIM, &mut r);
    b.add_norm("output_norm.weight".into(), DIM, &mut r);
    for l in 0..layers {
        let n = |x: &str| format!("blk.{l}.{x}");
        b.add_norm(n("attn_norm.weight"), DIM, &mut r);
        b.add_mat(n("attn_q.weight"), t[1], HEADS * hd, DIM, &mut r);
        b.add_mat(n("attn_k.weight"), t[2], KV_HEADS * hd, DIM, &mut r);
        b.add_mat(n("attn_v.weight"), t[3], KV_HEADS * hd, DIM, &mut r);
        b.add_mat(n("attn_output.weight"), t[4], DIM, HEADS * hd, &mut r);
        if arch == "qwen3" {
            b.add_norm(n("attn_q_norm.weight"), hd, &mut r);
            b.add_norm(n("attn_k_norm.weight"), hd, &mut r);
        }
        b.add_norm(n("ffn_norm.weight"), DIM, &mut r);
        b.add_mat(n("ffn_gate.weight"), t[5], FF, DIM, &mut r);
        b.add_mat(n("ffn_up.weight"), t[6], FF, DIM, &mut r);
        b.add_mat(n("ffn_down.weight"), t[7], DIM, FF, &mut r);
    }

    let mut out = Vec::new();
    out.extend(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((b.tensors.len() as u64).to_le_bytes());
    out.extend(b.kvs.to_le_bytes());
    out.extend(&b.kv);
    let mut off = 0u64;
    for (name, dims, ty, data) in &b.tensors {
        push_s(&mut out, name);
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
    for (_, _, _, data) in &b.tensors {
        out.extend(data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    out
}

// --- 1. Exact Parity Tests ---

#[test]
fn exact_greedy_parity_across_layouts_and_batched_kv_save_restore() {
    zebra::cpu::set_exact(true);
    use zebra::quant::{Affine, Head};
    let a4_bf16 = Affine::new(4, 64, Head::BF16).unwrap().id();
    let cases = [
        ("llama_q4k_q6k", tiny_model("llama", 2, [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K])),
        ("llama_a4_64", tiny_model("llama", 2, [A4; 8])),
        ("qwen3_affine", tiny_model("qwen3", 2, [a4_bf16; 8])),
    ];
    let argmax = |v: &[f32]| {
        (0..v.len())
            .max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a)))
            .unwrap() as u32
    };

    for (label, bytes) in cases {
        let g = Gguf::parse(&bytes).expect("gguf");
        let m = Model::load(&g).expect("model");
        let ctx = 64;
        let prompt: &[u32] = if cfg!(debug_assertions) {
            &[1u32, 300, 17]
        } else {
            &[1u32, 300, 17, 42, 99, 7]
        };
        let decode_steps = if cfg!(debug_assertions) { 1usize } else { 3usize };

        let mut cpu = State::new(&m, ctx);
        let cpu_pre = m.prefill(&Serial, &mut cpu, &prompt).to_vec();

        let sim = CountingSim::new();
        let exec = sim.executes.clone();
        let gpu = SatinModel::build(&m, sim).expect("build");
        let mut dev = State::with_accel(&m, ctx, gpu.seq(ctx).expect("seq"));
        let gpu_pre = m.prefill(&Serial, &mut dev, &prompt).to_vec();

        let scale = cpu_pre.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let err = cpu_pre
            .iter()
            .zip(&gpu_pre)
            .fold(0.0f32, |a, (w, g)| a.max((w - g).abs()));
        assert!(
            err <= 2e-3 * scale.max(1.0),
            "{label}: prefill err {err} > 2e-3 * {scale}"
        );
        assert_eq!(argmax(&cpu_pre), argmax(&gpu_pre), "{label}: prefill greedy mismatch");

        // Batched multi-layer kv_save -> fresh model kv_restore -> bit-exact next-token logits!
        let exec_before_save = exec.load(Ordering::Relaxed);
        let saved = dev.save(prompt.len());
        let save_submits = exec.load(Ordering::Relaxed) - exec_before_save;
        assert_eq!(
            save_submits, 1,
            "{label}: 2-layer kv_save must batch K+V into 1 GPU submit, got {save_submits}"
        );

        let sim2 = CountingSim::new();
        let exec2 = sim2.executes.clone();
        let gpu2 = SatinModel::build(&m, sim2).expect("build2");
        let mut dev2 = State::with_accel(&m, ctx, gpu2.seq(ctx).expect("seq2"));
        let exec_before_restore = exec2.load(Ordering::Relaxed);
        dev2.restore(&saved);
        let restore_submits = exec2.load(Ordering::Relaxed) - exec_before_restore;
        assert_eq!(
            restore_submits, 1,
            "{label}: 2-layer kv_restore must batch K+V into 1 GPU submit, got {restore_submits}"
        );

        // Next tokens must match CPU greedy AND restored GPU bit-for-bit!
        let mut tok = argmax(&gpu_pre);
        for step in 0..decode_steps {
            let cpu_next = m.forward(&Serial, &mut cpu, tok).to_vec();
            let gpu_next = m.forward(&Serial, &mut dev, tok).to_vec();
            let rest_next = m.forward(&Serial, &mut dev2, tok).to_vec();
            assert_eq!(
                gpu_next, rest_next,
                "{label} step {step}: restored KV logits must match live GPU bit-for-bit"
            );
            assert_eq!(
                argmax(&cpu_next),
                argmax(&gpu_next),
                "{label} step {step}: greedy mismatch vs CPU"
            );
            tok = argmax(&gpu_next);
        }
    }
}

#[test]
fn ref_matmul_tiled_4x4_is_bit_exact_vs_naive_across_shapes() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let shapes = [
        (1usize, 1usize, 1usize, 1usize),
        (3, 7, 5, 16),
        (4, 16, 4, 16),
        (7, 33, 11, 16),
        (15, 31, 19, 16),
        (17, 64, 31, 32),
        (37, 48, 29, 32),
        (64, 64, 64, 64),
    ];
    for (m, k, n, tm) in shapes {
        let a: Vec<f32> = (0..m * k).map(|_| rng.unit() - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.unit() - 0.5).collect();
        let mut got = vec![0.0f32; m * n];
        let mut want = vec![0.0f32; m * n];

        ref_matmul_tiled(&mut got, &a, &w, m, k, n, tm);
        for row_w in 0..n {
            for tok in 0..m {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += a[tok * k + c] * w[row_w * k + c];
                }
                want[tok * n + row_w] = acc;
            }
        }
        for i in 0..m * n {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "shape ({m},{k},{n},tm={tm}) idx {i}: got={} want={}",
                got[i],
                want[i]
            );
        }
    }
}

// --- 2. Adversarial Malformed-Header / Overflow / Zero-Dim / NaN-Inf Tests ---

#[test]
fn adversarial_malformed_model_configs_and_nan_weights_rejected_cleanly() {
    let bytes = tiny_model("llama", 2, [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]);
    let g = Gguf::parse(&bytes).expect("gguf");
    let base = Model::load(&g).expect("model");

    let check_err = |mutate: fn(&mut Model<'_>), label: &str| {
        let mut m = Model::load(&g).expect("model");
        mutate(&mut m);
        assert!(
            SatinModel::build(&m, CountingSim::new()).is_err(),
            "expected Err for malformed model: {label}"
        );
    };

    check_err(|m| m.cfg.dim = 0, "dim=0");
    check_err(|m| m.cfg.layers = 0, "layers=0");
    check_err(|m| m.cfg.heads = 0, "heads=0");
    check_err(|m| m.cfg.kv_heads = 0, "kv_heads=0");
    check_err(|m| m.cfg.head_dim = 0, "head_dim=0");
    check_err(|m| m.cfg.ff = 0, "ff=0");
    check_err(|m| m.cfg.vocab = 0, "vocab=0");
    check_err(|m| m.cfg.heads = 5, "heads not multiple of kv_heads");
    check_err(|m| m.cfg.rope_dim = 3, "odd rope_dim");
    check_err(|m| m.cfg.rope_dim = m.cfg.head_dim + 2, "rope_dim > head_dim");
    check_err(|m| m.cfg.eps = f32::NAN, "NaN eps");
    check_err(|m| m.cfg.eps = -1e-5, "negative eps");
    check_err(|m| m.cfg.eps = f32::INFINITY, "Inf eps");
    check_err(|m| m.cfg.attn_scale = f32::NAN, "NaN attn_scale");
    check_err(|m| m.cfg.embed_scale = f32::NEG_INFINITY, "Inf embed_scale");
    check_err(|m| m.cfg.residual_scale = 2.0, "residual_scale != 1");
    check_err(|m| m.out_norm[0] = f32::NAN, "NaN out_norm");
    check_err(|m| m.layers[0].attn_norm[1] = f32::INFINITY, "Inf attn_norm");
    check_err(|m| m.layers[1].ffn_norm[0] = f32::NEG_INFINITY, "NegInf ffn_norm");
    check_err(|m| m.freqs[0] = f32::NAN, "NaN freqs");
    check_err(|m| m.freqs.truncate(1), "truncated freqs");
    check_err(|m| { m.out_norm.pop(); }, "short out_norm");

    // Undersized device sysmem (<= 64 KiB) rejected cleanly without underflow.
    let mut tiny_plat = CountingSim::new();
    tiny_plat.dev_pages = 8; // 32 KiB < 64 KiB local memory reserve
    assert!(SatinModel::build(&base, tiny_plat).is_err());
}

#[test]
fn adversarial_nan_inf_input_activations_and_greedy_pos_overflow() {
    let bytes = tiny_model("llama", 2, [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]);
    let g = Gguf::parse(&bytes).expect("gguf");
    let m = Model::load(&g).expect("model");
    let ctx = 32;
    let gpu = SatinModel::build(&m, CountingSim::new()).expect("build");
    let mut accel = gpu.seq(ctx).expect("seq");
    let (dim, vocab) = (m.cfg.dim, m.cfg.vocab);

    // Single-token decode with NaN / +Inf / -Inf activations must not poison logits.
    let mut poison = vec![0.1f32; dim];
    poison[0] = f32::NAN;
    poison[1] = f32::INFINITY;
    poison[2] = f32::NEG_INFINITY;
    let mut logits = vec![0.0f32; vocab];
    accel.run(0, &poison, None, Some(&mut logits));
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "single-token decode leaked non-finite logits"
    );

    // Batched prefill with mixed NaN/Inf tokens must produce strictly finite logits.
    let mut batch_x = vec![0.05f32; 4 * dim];
    batch_x[dim + 3] = f32::NAN;
    batch_x[2 * dim + 7] = f32::INFINITY;
    batch_x[3 * dim + 11] = f32::NEG_INFINITY;
    let mut all_logits = vec![0.0f32; 4 * vocab];
    let mut last_logits = vec![0.0f32; vocab];
    accel.run(1, &batch_x, Some(&mut all_logits), Some(&mut last_logits));
    assert!(all_logits.iter().all(|v| v.is_finite()));
    assert!(last_logits.iter().all(|v| v.is_finite()));
    assert_eq!(last_logits, all_logits[3 * vocab..4 * vocab]);

    // Greedy batch pos + steps overflow or past model max_ctx must return None cleanly.
    let mut out = Vec::new();
    assert!(accel.run_greedy_batch(usize::MAX - 1, 1, 4, &[], &mut out).is_none());
    assert!(accel.run_greedy_batch(gpu.max_ctx(), 1, 1, &[], &mut out).is_none());
    assert!(accel.run_greedy_batch(gpu.max_ctx() - 2, 1, 4, &[], &mut out).is_none());
    assert!(out.is_empty());
}

#[test]
fn adversarial_elope_and_prefill_overflow_oom_and_nan_kernels() {
    // 1. Elope invalid chunk sizes, VA/file overflows, and OOM-DoS huge segment count.
    assert!(plan_tensor_transfer_bytes(0, 8192, 0x1000, 0, true).is_err());
    assert!(plan_tensor_transfer_bytes(0, 8192, 0x1000, 4095, true).is_err());
    assert!(plan_tensor_transfer_bytes(0, 8192, 0x1000, SLOT_MAX + BLOCK, true).is_err());
    assert!(plan_tensor_transfer_bytes(u64::MAX - 16, 64, 0x1000, BLOCK, true).is_err());
    assert!(plan_tensor_transfer_bytes(0, 64, u64::MAX - 16, BLOCK, true).is_err());
    // OOM DoS guard: 2^60 bytes / 4096 B = 2^48 segments must return Err, not abort!
    assert!(plan_tensor_transfer_bytes(0, 1u64 << 60, 0x1000, BLOCK, true).is_err());

    // ElopeWeightLoader VA range overflow rejected cleanly.
    let sim = CountingSim::new();
    let setup = ComputeSetup {
        local_memory: sim::VA + (6 << 20),
        local_memory_bytes: 1 << 20,
        local_per_tpc: 0,
        max_sm_count: 40,
    };
    let mut dev = Device::new(sim, sim::VA, 1 << 20, setup).unwrap();
    let mut loader = ElopeWeightLoader::new(None, ElopeChunkSize::MiB16, 64 * BLOCK);
    struct NullSrc;
    impl Source for NullSrc {
        fn read(&mut self, _: u64, _: usize, _: u64, _: bool, _: &mut [u8]) -> Result<Got, u64> {
            Err(0)
        }
    }
    let payload = [0xABu8; 64];
    assert!(loader
        .stream_tensor(
            &mut dev,
            None::<&mut NullSrc>,
            Some(0),
            Buffer {
                va: u64::MAX - 32,
                bytes: 64
            },
            &payload,
            |_, _, _| panic!("must not copy on VA overflow"),
        )
        .is_err());
    loader.close(&mut dev).unwrap();

    // 2. PrefillPlanner OOM-DoS guard returns AllocationFailed cleanly (zero abort).
    let dos_cfg = PrefillConfig {
        max_batch_tokens: 1,
        tile_align: 1,
        kv_page_tokens: 1,
        vram_budget: 4096,
        scratch_bytes_per_token: 4096,
        min_tile_bytes: 4096,
        max_ctx: u64::MAX,
        align_kv_pages: false,
    };
    assert_eq!(
        PrefillPlanner::plan(&dos_cfg, 0, u64::MAX / 2),
        Err(PrefillError::AllocationFailed)
    );

    // 3. Host reference kernels handle zero dims, undersized slices, and NaN/Inf cleanly.
    let mut empty = [];
    ref_rmsnorm_rows(&mut empty, &[], &[], 0, 0, 1e-5);
    ref_rmsnorm_rows(&mut empty, &[], &[], 4, 0, f32::NAN);
    ref_matmul_tiled(&mut empty, &[], &[], 0, 4, 4, 16);
    ref_causal_attention(&mut empty, &[], &[], &[], 0, 1, 4, 0, 8, 1.0);

    // NaN/Inf inputs in causal attention must produce finite (zeroed) outputs, never NaN!
    let q_nan = [f32::NAN; 8];
    let k_nan = [f32::INFINITY; 8];
    let v_ok = [1.0f32; 8];
    let mut att_out = [99.0f32; 8];
    ref_causal_attention(&mut att_out, &q_nan, &k_nan, &v_ok, 0, 1, 1, 1, 8, 0.25);
    assert!(att_out.iter().all(|v| v.is_finite()));

    let bad_w = RefLayerWeights {
        dim: 0,
        heads: 0,
        kv_heads: 0,
        head_dim: 0,
        ff: 0,
        eps: f32::NAN,
        attn_scale: f32::INFINITY,
        attn_norm: &[],
        wq: &[],
        wk: &[],
        wv: &[],
        wo: &[],
        ffn_norm: &[],
        gate: &[],
        up: &[],
        down: &[],
    };
    let (mut e1, mut e2, mut e3) = ([], [], []);
    ref_layer_sequential(&bad_w, 0, 4, &mut e1, &mut e2, &mut e3);
    let ok_plan = PrefillPlanner::plan(
        &PrefillConfig {
            max_batch_tokens: 16,
            tile_align: 16,
            kv_page_tokens: 16,
            vram_budget: 1 << 20,
            scratch_bytes_per_token: 4096,
            min_tile_bytes: 4096,
            max_ctx: 64,
            align_kv_pages: false,
        },
        0,
        4,
    )
    .unwrap();
    ref_layer_batched(&bad_w, &ok_plan, &mut e1, &mut e2, &mut e3);
}

// --- 3. `--release` `black_box` BEFORE -> AFTER Benchmarks ---

/// Exact pre-optimization naive `ref_matmul_tiled` (1x1 scalar inner loop).
fn before_naive_matmul_tiled(
    out: &mut [f32],
    a: &[f32],
    w: &[f32],
    m: usize,
    k: usize,
    n: usize,
    tile_m: usize,
) {
    let tm = tile_m.max(1);
    for t0 in (0..m).step_by(tm) {
        let t_end = (t0 + tm).min(m);
        for row_w in 0..n {
            let w_row = &w[row_w * k..(row_w + 1) * k];
            for tok in t0..t_end {
                let a_row = &a[tok * k..(tok + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += a_row[c] * w_row[c];
                }
                out[tok * n + row_w] = acc;
            }
        }
    }
}

fn before_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-88.0, 88.0);
    const LN2: f32 = core::f32::consts::LN_2;
    const INV_LN2: f32 = 1.442_695_04;
    let k_f = (xc * INV_LN2 + if xc >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let r = xc - (k_f as f32) * LN2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((k_f + 127) as u32) << 23)
}

#[allow(clippy::too_many_arguments)]
fn before_causal_attention(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_pos: usize,
    seq_len: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    let qd = heads * head_dim;
    let kvd = kv_heads * head_dim;
    let group = (heads / kv_heads).max(1);
    let mut scores = vec![0.0f32; start_pos + seq_len];
    for t in 0..seq_len {
        let pos = start_pos + t;
        let q_tok = &q[t * qd..(t + 1) * qd];
        let o_tok = &mut out[t * qd..(t + 1) * qd];
        for h in 0..heads {
            let kv_h = h / group;
            let qh = &q_tok[h * head_dim..(h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..=pos {
                let kh = &k_cache[p * kvd + kv_h * head_dim..p * kvd + (kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * kh[d];
                }
                let s = dot * scale;
                scores[p] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in scores.iter_mut().take(pos + 1) {
                let e = before_exp_f32(*s - max_s);
                *s = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e;
            let oh = &mut o_tok[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                oh[d] = 0.0;
            }
            for (p, &prob) in scores.iter().enumerate().take(pos + 1) {
                let w = prob * inv_sum;
                let vh = &v_cache[p * kvd + kv_h * head_dim..p * kvd + (kv_h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += w * vh[d];
                }
            }
        }
    }
}

/// Exact pre-optimization `ref_layer_batched` (8 per-chunk Vec allocs + naive 1x1 GEMM + naive attention).
fn before_ref_layer_batched(
    w: &RefLayerWeights<'_>,
    plan: &zebra_satin::prefill::PrefillPlan,
    x: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    let d = w.dim;
    let qd = w.heads * w.head_dim;
    let kvd = w.kv_heads * w.head_dim;
    for chunk in &plan.chunks {
        let n = chunk.token_count as usize;
        let tm = chunk.padded_tokens as usize;
        let x_slice = &mut x[chunk.token_offset * d..(chunk.token_offset + n) * d];
        let mut xb = vec![0.0f32; n * d];
        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * kvd];
        let mut v = vec![0.0f32; n * kvd];
        let mut att = vec![0.0f32; n * qd];
        let mut xb2 = vec![0.0f32; n * d];
        let mut hb = vec![0.0f32; n * w.ff];
        let mut hb2 = vec![0.0f32; n * w.ff];

        ref_rmsnorm_rows(&mut xb, x_slice, w.attn_norm, n, d, w.eps);
        before_naive_matmul_tiled(&mut q, &xb, w.wq, n, d, qd, tm);
        before_naive_matmul_tiled(&mut k, &xb, w.wk, n, d, kvd, tm);
        before_naive_matmul_tiled(&mut v, &xb, w.wv, n, d, kvd, tm);

        let p0 = chunk.start_pos as usize;
        k_cache[p0 * kvd..(p0 + n) * kvd].copy_from_slice(&k);
        v_cache[p0 * kvd..(p0 + n) * kvd].copy_from_slice(&v);

        before_causal_attention(
            &mut att,
            &q,
            k_cache,
            v_cache,
            p0,
            n,
            w.heads,
            w.kv_heads,
            w.head_dim,
            w.attn_scale,
        );
        before_naive_matmul_tiled(&mut xb2, &att, w.wo, n, qd, d, tm);
        for i in 0..n * d {
            x_slice[i] += xb2[i];
        }

        ref_rmsnorm_rows(&mut xb, x_slice, w.ffn_norm, n, d, w.eps);
        before_naive_matmul_tiled(&mut hb, &xb, w.gate, n, d, w.ff, tm);
        before_naive_matmul_tiled(&mut hb2, &xb, w.up, n, d, w.ff, tm);
        for i in 0..n * w.ff {
            let g = hb[i];
            let silu = g / (1.0 + before_exp_f32(-g));
            hb[i] = silu * hb2[i];
        }
        before_naive_matmul_tiled(&mut xb2, &hb, w.down, n, w.ff, d, tm);
        for i in 0..n * d {
            x_slice[i] += xb2[i];
        }
    }
}

/// Exact pre-optimization uncached compilation of all 13 SPIR-V shaders per model load.
fn before_uncached_compile_all_13() -> usize {
    const SHADERS: [&[u8]; 13] = [
        include_bytes!("../../sex-satin/tests/zebra/rms_norm.spv"),
        include_bytes!("../../sex-satin/tests/zebra/matvec_q4k.spv"),
        include_bytes!("../../sex-satin/tests/zebra/matvec_q6k.spv"),
        include_bytes!("../../sex-satin/tests/zebra/matvec_a4.spv"),
        include_bytes!("../../sex-satin/tests/zebra/matvec_affine.spv"),
        include_bytes!("../../sex-satin/tests/zebra/rope.spv"),
        include_bytes!("../../sex-satin/tests/zebra/kv_store.spv"),
        include_bytes!("../../sex-satin/tests/zebra/attention.spv"),
        include_bytes!("../../sex-satin/tests/zebra/silu_mul.spv"),
        include_bytes!("../../sex-satin/tests/zebra/add.spv"),
        include_bytes!("../../sex-satin/tests/zebra/copy.spv"),
        include_bytes!("../../sex-satin/tests/zebra/argmax.spv"),
        include_bytes!("../../sex-satin/tests/zebra/embed_row.spv"),
    ];
    let opts = sex_bobbin::Options {
        ray_cores: true,
        ..Default::default()
    };
    let mut total_bytes = 0usize;
    for spv in SHADERS {
        let words = sex_bobbin::spirv::words_from_bytes(black_box(spv)).unwrap();
        let k = sex_bobbin::compile_with(&words, &opts).unwrap();
        total_bytes += k.bytes.len();
    }
    total_bytes
}

#[test]
fn bench_before_after_zebra_satin_speedups() {
    // 1. Model build: uncached 13-shader Bobbin compile + load vs cached+lazy+batched SatinModel::build
    let bytes = tiny_model("llama", 2, [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]);
    let g = Gguf::parse(&bytes).expect("gguf");
    let m = Model::load(&g).expect("model");

    // Warm the global cache with one build first so we measure steady-state model load.
    let _warm = SatinModel::build(&m, CountingSim::new()).expect("warm");

    let compile_iters = if cfg!(debug_assertions) { 1 } else { 3 };
    let t0 = Instant::now();
    let mut code_bytes = 0usize;
    for _ in 0..compile_iters {
        code_bytes += black_box(before_uncached_compile_all_13());
    }
    let before_compile_ms = (t0.elapsed().as_secs_f64() * 1000.0) / compile_iters as f64;
    assert!(code_bytes > 0);

    let after_iters = if cfg!(debug_assertions) { 1 } else { 5 };
    let mut load_executes = 0u64;
    let t1 = Instant::now();
    for _ in 0..after_iters {
        let sim = CountingSim::new();
        let exec = sim.executes.clone();
        let model_gpu = SatinModel::build(black_box(&m), sim).expect("after build");
        load_executes = exec.load(Ordering::Relaxed);
        black_box(model_gpu.weight_bytes());
    }
    let after_build_ms = (t1.elapsed().as_secs_f64() * 1000.0) / after_iters as f64;
    // BEFORE full build = uncached 13-shader compile + GPU uploads (>= after_build_ms + before_compile_ms).
    let before_total_build_ms = before_compile_ms + after_build_ms;
    let load_speedup = before_total_build_ms / after_build_ms.max(1e-6);

    // 2. Host reference tiled GEMM: naive 1x1 vs 4x4 register-blocked (bit-exact)
    let (bm, bk, bn) = if cfg!(debug_assertions) {
        (32usize, 64usize, 64usize)
    } else {
        (64usize, 128usize, 256usize)
    };
    let mut rng = Rng(0xfeed_babe_1234_5678);
    let a: Vec<f32> = (0..bm * bk).map(|_| rng.unit() - 0.5).collect();
    let w: Vec<f32> = (0..bn * bk).map(|_| rng.unit() - 0.5).collect();
    let mut out_before = vec![0.0f32; bm * bn];
    let mut out_after = vec![0.0f32; bm * bn];
    let gemm_iters = if cfg!(debug_assertions) { 2 } else { 40 };

    let tg0 = Instant::now();
    for _ in 0..gemm_iters {
        before_naive_matmul_tiled(black_box(&mut out_before), black_box(&a), black_box(&w), bm, bk, bn, 32);
    }
    let before_gemm_us = (tg0.elapsed().as_secs_f64() * 1e6) / gemm_iters as f64;

    let tg1 = Instant::now();
    for _ in 0..gemm_iters {
        ref_matmul_tiled(black_box(&mut out_after), black_box(&a), black_box(&w), bm, bk, bn, 32);
    }
    let after_gemm_us = (tg1.elapsed().as_secs_f64() * 1e6) / gemm_iters as f64;
    assert_eq!(out_before, out_after, "4x4 tiled GEMM must stay bit-exact");
    let gemm_speedup = before_gemm_us / after_gemm_us.max(1e-6);

    // 3. Full host reference prefill layer (alloc-per-chunk + naive GEMM -> reusable scratch + 4x4 GEMM)
    let (ldim, lheads, lkv, lhd, lff, lprompt) = if cfg!(debug_assertions) {
        (32usize, 4usize, 2usize, 8usize, 64usize, 32usize)
    } else {
        (64usize, 4usize, 2usize, 16usize, 128usize, 128usize)
    };
    let mut rand_vec = |len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect()
    };
    let lw = RefLayerWeights {
        dim: ldim,
        heads: lheads,
        kv_heads: lkv,
        head_dim: lhd,
        ff: lff,
        eps: 1e-5,
        attn_scale: 1.0 / (lhd as f32).sqrt(),
        attn_norm: &rand_vec(ldim, 1.0),
        wq: &rand_vec(lheads * lhd * ldim, 0.2),
        wk: &rand_vec(lkv * lhd * ldim, 0.2),
        wv: &rand_vec(lkv * lhd * ldim, 0.2),
        wo: &rand_vec(ldim * lheads * lhd, 0.2),
        ffn_norm: &rand_vec(ldim, 1.0),
        gate: &rand_vec(lff * ldim, 0.2),
        up: &rand_vec(lff * ldim, 0.2),
        down: &rand_vec(ldim * lff, 0.2),
    };
    let lplan = PrefillPlanner::plan(
        &PrefillConfig {
            max_batch_tokens: 32,
            tile_align: 32,
            kv_page_tokens: 16,
            vram_budget: 64 << 20,
            scratch_bytes_per_token: 4096,
            min_tile_bytes: 4096,
            max_ctx: lprompt as u64,
            align_kv_pages: true,
        },
        0,
        lprompt as u64,
    )
    .unwrap();
    let x_seed = rand_vec(lprompt * ldim, 0.5);
    let layer_iters = if cfg!(debug_assertions) { 1 } else { 12 };

    let mut xb_out = x_seed.clone();
    let mut kb_out = vec![0.0f32; lprompt * lkv * lhd];
    let mut vb_out = vec![0.0f32; lprompt * lkv * lhd];
    let tl0 = Instant::now();
    for _ in 0..layer_iters {
        xb_out.copy_from_slice(&x_seed);
        before_ref_layer_batched(&lw, &lplan, black_box(&mut xb_out), &mut kb_out, &mut vb_out);
    }
    let before_layer_us = (tl0.elapsed().as_secs_f64() * 1e6) / layer_iters as f64;

    let mut xa_out = x_seed.clone();
    let mut ka_out = vec![0.0f32; lprompt * lkv * lhd];
    let mut va_out = vec![0.0f32; lprompt * lkv * lhd];
    let tl1 = Instant::now();
    for _ in 0..layer_iters {
        xa_out.copy_from_slice(&x_seed);
        ref_layer_batched(&lw, &lplan, black_box(&mut xa_out), &mut ka_out, &mut va_out);
    }
    let after_layer_us = (tl1.elapsed().as_secs_f64() * 1e6) / layer_iters as f64;
    let layer_err = xb_out
        .iter()
        .zip(&xa_out)
        .fold(0.0f32, |m, (u, v)| m.max((u - v).abs()));
    assert!(layer_err <= 1e-4, "ref_layer_batched parity err {layer_err}");
    let layer_speedup = before_layer_us / after_layer_us.max(1e-6);

    // 4. Elope transfer planning: Vec<TransferSegment> per tensor vs zero-alloc stream_tensor
    let elope_iters = if cfg!(debug_assertions) { 1_000 } else { 50_000 };
    let te0 = Instant::now();
    let mut seg_total = 0usize;
    for i in 0..elope_iters {
        let segs = plan_tensor_transfer_bytes(
            black_box(32 + (i as u64 % 8) * 32),
            black_box(4096),
            black_box(0x1000_0000),
            ElopeChunkSize::MiB16.bytes(),
            false,
        )
        .unwrap();
        seg_total += segs.len();
    }
    let before_elope_us = te0.elapsed().as_secs_f64() * 1e6;
    black_box(seg_total);

    let sim_e = CountingSim::new();
    let setup = ComputeSetup {
        local_memory: sim::VA + (6 << 20),
        local_memory_bytes: 1 << 20,
        local_per_tpc: 0,
        max_sm_count: 40,
    };
    let mut dev_e = Device::new(sim_e, sim::VA, 1 << 20, setup).unwrap();
    let mut loader = ElopeWeightLoader::new(None, ElopeChunkSize::MiB16, 64 * BLOCK);
    let tiny_tensor = [0u8; 4096];
    let dst_buf = Buffer {
        va: sim::VA + (2 << 20),
        bytes: 4096,
    };
    struct DummySrc;
    impl Source for DummySrc {
        fn read(&mut self, _: u64, _: usize, _: u64, _: bool, _: &mut [u8]) -> Result<Got, u64> {
            Err(0)
        }
    }
    let te1 = Instant::now();
    let mut cb_bytes = 0usize;
    for i in 0..elope_iters {
        loader
            .stream_tensor(
                &mut dev_e,
                None::<&mut DummySrc>,
                Some(black_box(32 + (i as u64 % 8) * 32)),
                dst_buf,
                black_box(&tiny_tensor),
                |_, _, seg| {
                    cb_bytes += seg.len();
                    Ok(())
                },
            )
            .unwrap();
    }
    let after_elope_us = te1.elapsed().as_secs_f64() * 1e6;
    black_box(cb_bytes);
    loader.close(&mut dev_e).unwrap();
    let elope_speedup = before_elope_us / after_elope_us.max(1e-6);

    // 5. Multi-layer KV save+restore submit & allocation reduction (4 layers: 16 old -> 2 batched submits!)
    let bytes4 = tiny_model("llama", 4, [Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K]);
    let g4 = Gguf::parse(&bytes4).expect("gguf4");
    let m4 = Model::load(&g4).expect("model4");
    let sim4 = CountingSim::new();
    let exec4 = sim4.executes.clone();
    let gpu4 = SatinModel::build(&m4, sim4).expect("build4");
    let mut accel4 = gpu4.seq(64).expect("seq4");
    let dim4 = m4.cfg.dim;
    let mut x4 = vec![0.0f32; 4 * dim4];
    for (i, &tok) in [1u32, 17, 42, 99].iter().enumerate() {
        m4.embed.row_f32(tok as usize, &mut x4[i * dim4..(i + 1) * dim4]);
    }
    accel4.run(0, &x4, None, None);

    let kv_iters = if cfg!(debug_assertions) { 1 } else { 10 };
    let (mut k_buf, mut v_buf) = (Vec::new(), Vec::new());
    let tk0 = Instant::now();
    let exec_b0 = exec4.load(Ordering::Relaxed);
    for _ in 0..kv_iters {
        k_buf.clear();
        v_buf.clear();
        for l in 0..4 {
            accel4.kv_save_layer(l, 4, &mut k_buf, &mut v_buf);
        }
        let per = 4 * accel4.kv_shape().1;
        for l in 0..4 {
            accel4.kv_restore_layer(l, 4, &k_buf[l * per..(l + 1) * per], &v_buf[l * per..(l + 1) * per]);
        }
    }
    let layer_submits = (exec4.load(Ordering::Relaxed) - exec_b0) / kv_iters as u64;
    let per_layer_us = (tk0.elapsed().as_secs_f64() * 1e6) / kv_iters as f64;

    let tk1 = Instant::now();
    let exec_a0 = exec4.load(Ordering::Relaxed);
    for _ in 0..kv_iters {
        k_buf.clear();
        v_buf.clear();
        accel4.kv_save(4, &mut k_buf, &mut v_buf);
        accel4.kv_restore(4, 4, &k_buf, &v_buf);
        black_box(k_buf.len());
    }
    let batched_submits = (exec4.load(Ordering::Relaxed) - exec_a0) / kv_iters as u64;
    let batched_kv_us = (tk1.elapsed().as_secs_f64() * 1e6) / kv_iters as f64;
    assert_eq!(batched_submits, 2, "4-layer kv_save+kv_restore must run in 2 total GPU submits");
    let kv_speedup = per_layer_us / batched_kv_us.max(1e-6);

    eprintln!(
        "[zebra-satin BEFORE->AFTER]\n  \
         1. model_load (uncached 13-shader compile + load -> cached+lazy+batched SatinModel::build): {before_total_build_ms:.2}ms (compile alone {before_compile_ms:.2}ms) -> {after_build_ms:.2}ms ({load_speedup:.2}x) | load_gpu_executes={load_executes}\n  \
         2. ref_matmul_tiled ({bm}x{bk}x{bn}, naive 1x1 -> 4x4 bit-exact): {before_gemm_us:.1}us -> {after_gemm_us:.1}us ({gemm_speedup:.2}x)\n  \
         3. ref_layer_batched (P={lprompt} d={ldim} ff={lff}, alloc/chunk+1x1 -> scratch+4x4): {before_layer_us:.1}us -> {after_layer_us:.1}us ({layer_speedup:.2}x, err={layer_err:.2e})\n  \
         4. elope_stream_plan ({elope_iters} tensors, Vec plan -> zero-alloc visitor): {before_elope_us:.1}us -> {after_elope_us:.1}us ({elope_speedup:.2}x)\n  \
         5. kv_save+restore_4L (per-layer {layer_submits} submits -> batched {batched_submits} submits; 16->2 vs baseline): {per_layer_us:.1}us -> {batched_kv_us:.1}us ({kv_speedup:.2}x)"
    );
}
