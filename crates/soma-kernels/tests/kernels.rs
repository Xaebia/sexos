// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive unit & numerical accuracy tests for `soma-kernels`.

use soma_kernels::math::{
    bf16_to_f32, exp_f32, f16_to_f32, f32_to_bf16, f32_to_f16, ln_f32, pow_f32, rsqrt_f32,
    sin_cos_f32, sqrt_f32,
};
use soma_kernels::spirv::{cap, op, SPIRV_MAGIC, SPIRV_VERSION_1_5};
use soma_kernels::{
    dispatch_fnords_recover, dispatch_lora_bwd, dispatch_lora_fwd, dispatch_q4k_gemv,
    dispatch_q6k_gemv, f32_slice_to_bf16, f32_slice_to_f16, fnords_recover_step, gemm_bf16,
    gemm_f16, gemv_bf16, gemv_f16, gemv_q4k, gemv_q6k, pack_q4k_gpu_words, pack_q6k_gpu_words,
    rms_norm, rms_norm_batch, rope_inplace, rope_inv_freqs, spv_fnords_recover, spv_lora_bwd,
    spv_lora_fwd, spv_q4k_gemv, spv_q6k_gemv, validate_spirv_1_5, BaseWeights, BlockQ4K, BlockQ6K,
    BufferAccess, GpuTarget, KernelError, LoraCraftAdapter, LoraGradAccum, MemoryDomain, RopeMode,
    SpvValidationError, Q4K_BLOCK_BYTES, Q4K_BLOCK_WORDS, Q6K_BLOCK_BYTES, Q6K_GPU_WORDS, QK_K,
};

/// Deterministic xorshift64 PRNG producing values in `[-1.0, 1.0]`.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        2.0 * u - 1.0
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn rel_l2_err(approx: &[f32], exact: &[f32]) -> f32 {
    assert_eq!(approx.len(), exact.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &e) in approx.iter().zip(exact.iter()) {
        let d = (a as f64) - (e as f64);
        diff_sq += d * d;
        ref_sq += (e as f64) * (e as f64);
    }
    (diff_sq.sqrt() / ref_sq.sqrt()) as f32
}

#[test]
fn fp16_bf16_and_nostd_math_accuracy() {
    // FP16 special and normal values.
    assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
    assert_eq!(f16_to_f32(f32_to_f16(-0.0)).to_bits(), (-0.0f32).to_bits());
    assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    // Subnormal round-trip: 2^-20 = 9.536743e-7.
    let sub = 2.0f32.powi(-20);
    let sub_rt = f16_to_f32(f32_to_f16(sub));
    assert!((sub_rt - sub).abs() < 1e-8);

    for &v in &[-65504.0f32, -13.375, -1.0, -0.0001, 0.25, 1.5, 42.0, 1024.0] {
        let rt = f16_to_f32(f32_to_f16(v));
        let rel = (rt - v).abs() / v.abs().max(1e-6);
        assert!(rel < 1e-3, "fp16 mismatch for {v}: got {rt}");

        let bf_rt = bf16_to_f32(f32_to_bf16(v));
        let bf_rel = (bf_rt - v).abs() / v.abs().max(1e-6);
        assert!(bf_rel < 5e-3, "bf16 mismatch for {v}: got {bf_rt}");
    }

    // Compare no_std elementary functions against stdlib.
    for i in 1..200 {
        let x = (i as f32) * 0.137;
        assert!((sqrt_f32(x) - x.sqrt()).abs() < 1e-6);
        assert!((rsqrt_f32(x) - 1.0 / x.sqrt()).abs() < 1e-6);
        let (s, c) = sin_cos_f32(x - 10.0);
        assert!((s - (x - 10.0).sin()).abs() < 1e-6);
        assert!((c - (x - 10.0).cos()).abs() < 1e-6);
        assert!((ln_f32(x) - x.ln()).abs() < 1e-5);
        if x < 10.0 {
            assert!((exp_f32(x - 5.0) - (x - 5.0).exp()).abs() / (x - 5.0).exp() < 1e-5);
        }
    }
    let p = pow_f32(10_000.0, -0.5);
    assert!((p - 0.01).abs() < 1e-6);
}

#[test]
fn q4k_layout_roundtrip_and_gemv_accuracy() {
    // 1. Scale/min 6-bit packing round-trip across all 8 sub-blocks.
    let sc = [0u8, 17, 31, 63, 4, 29, 48, 63];
    let mn = [63u8, 42, 19, 0, 15, 37, 55, 62];
    let packed = BlockQ4K::pack_scales_mins(&sc, &mn);
    let blk = BlockQ4K {
        d: f32_to_f16(0.25),
        dmin: f32_to_f16(0.125),
        scales: packed,
        qs: [0x5a; 128],
    };
    for sub in 0..8 {
        assert_eq!(blk.unpack_scale_min(sub), (sc[sub], mn[sub]));
    }
    let bytes = blk.to_bytes();
    assert_eq!(bytes.len(), Q4K_BLOCK_BYTES);
    assert_eq!(BlockQ4K::from_bytes(&bytes), blk);
    let words = blk.to_u32_words();
    assert_eq!(words.len(), Q4K_BLOCK_WORDS);
    assert_eq!(BlockQ4K::from_u32_words(&words), blk);

    // 2. Multi-row, multi-block Q4_K GEMV vs f32 reference.
    let mut rng = Rng::new(0x504d_4151_344b_0001);
    let rows = 12;
    let cols = 512; // 2 super-blocks per row
    let mut w_f32 = vec![0.0f32; rows * cols];
    for v in &mut w_f32 {
        *v = rng.next_f32() * 1.75;
    }
    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = rng.next_f32();
    }

    let mut q_blocks = Vec::with_capacity(rows * (cols / QK_K));
    for r in 0..rows {
        for b in 0..(cols / QK_K) {
            let mut slice = [0.0f32; QK_K];
            slice.copy_from_slice(&w_f32[r * cols + b * QK_K..r * cols + (b + 1) * QK_K]);
            let qblk = BlockQ4K::quantize(&slice);
            // Verify fused dot_f32 matches explicit dequantize + dot.
            let mut deq = [0.0f32; QK_K];
            qblk.dequantize(&mut deq);
            let mut x_blk = [0.0f32; QK_K];
            x_blk.copy_from_slice(&x[b * QK_K..(b + 1) * QK_K]);
            let ref_dot: f32 = deq.iter().zip(x_blk.iter()).map(|(a, b)| a * b).sum();
            assert!((qblk.dot_f32(&x_blk) - ref_dot).abs() < 1e-4);
            q_blocks.push(qblk);
        }
    }
    assert_eq!(pack_q4k_gpu_words(&q_blocks).len(), q_blocks.len() * Q4K_BLOCK_WORDS);

    let mut y_q4k = vec![0.0f32; rows];
    gemv_q4k(&q_blocks, rows, cols, &x, &mut y_q4k).unwrap();

    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        y_ref[r] = (0..cols).map(|c| w_f32[r * cols + c] * x[c]).sum();
    }

    let sim = cosine_sim(&y_q4k, &y_ref);
    let err = rel_l2_err(&y_q4k, &y_ref);
    assert!(sim > 0.995, "Q4_K cosine similarity too low: {sim}");
    assert!(err < 0.08, "Q4_K relative L2 error too high: {err}");

    // Unaligned dimension rejected cleanly.
    assert_eq!(gemv_q4k(&q_blocks, rows, 300, &x[..300], &mut y_q4k), Err(KernelError::UnalignedDimension));
}

#[test]
fn q6k_layout_roundtrip_and_gemv_accuracy() {
    let mut rng = Rng::new(0x504d_4151_364b_0002);
    let rows = 12;
    let cols = 512;
    let mut w_f32 = vec![0.0f32; rows * cols];
    for v in &mut w_f32 {
        *v = rng.next_f32() * 2.5;
    }
    let mut x = vec![0.0f32; cols];
    for v in &mut x {
        *v = rng.next_f32();
    }

    let mut q6_blocks = Vec::with_capacity(rows * (cols / QK_K));
    let mut q4_blocks = Vec::with_capacity(rows * (cols / QK_K));
    for r in 0..rows {
        for b in 0..(cols / QK_K) {
            let mut slice = [0.0f32; QK_K];
            slice.copy_from_slice(&w_f32[r * cols + b * QK_K..r * cols + (b + 1) * QK_K]);
            let blk6 = BlockQ6K::quantize(&slice);
            let bytes = blk6.to_bytes();
            assert_eq!(bytes.len(), Q6K_BLOCK_BYTES);
            assert_eq!(BlockQ6K::from_bytes(&bytes), blk6);
            let words = blk6.to_u32_words_padded();
            assert_eq!(words.len(), Q6K_GPU_WORDS);
            assert_eq!(BlockQ6K::from_u32_words_padded(&words), blk6);

            let mut deq = [0.0f32; QK_K];
            blk6.dequantize(&mut deq);
            let mut x_blk = [0.0f32; QK_K];
            x_blk.copy_from_slice(&x[b * QK_K..(b + 1) * QK_K]);
            let ref_dot: f32 = deq.iter().zip(x_blk.iter()).map(|(a, b)| a * b).sum();
            assert!((blk6.dot_f32(&x_blk) - ref_dot).abs() < 1e-4);

            q6_blocks.push(blk6);
            q4_blocks.push(BlockQ4K::quantize(&slice));
        }
    }
    assert_eq!(pack_q6k_gpu_words(&q6_blocks).len(), q6_blocks.len() * Q6K_GPU_WORDS);

    let mut y_q6k = vec![0.0f32; rows];
    let mut y_q4k = vec![0.0f32; rows];
    gemv_q6k(&q6_blocks, rows, cols, &x, &mut y_q6k).unwrap();
    gemv_q4k(&q4_blocks, rows, cols, &x, &mut y_q4k).unwrap();

    let mut y_ref = vec![0.0f32; rows];
    for r in 0..rows {
        y_ref[r] = (0..cols).map(|c| w_f32[r * cols + c] * x[c]).sum();
    }

    let err6 = rel_l2_err(&y_q6k, &y_ref);
    let err4 = rel_l2_err(&y_q4k, &y_ref);
    assert!(cosine_sim(&y_q6k, &y_ref) > 0.9995, "Q6_K cosine sim too low");
    assert!(err6 < 0.02, "Q6_K relative L2 error too high: {err6}");
    assert!(err6 < err4, "Q6_K ({err6}) should be strictly more accurate than Q4_K ({err4})");
}

#[test]
fn fp16_and_bf16_gemv_and_gemm_accuracy() {
    let mut rng = Rng::new(0x16bf_0003);
    let (m, k, n) = (6, 32, 8);
    let a_f32: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b_f32: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
    let x_f32: Vec<f32> = (0..k).map(|_| rng.next_f32()).collect();

    let a_f16 = f32_slice_to_f16(&a_f32);
    let b_f16 = f32_slice_to_f16(&b_f32);
    let a_bf16 = f32_slice_to_bf16(&a_f32);
    let b_bf16 = f32_slice_to_bf16(&b_f32);

    let mut y_f16 = vec![0.0f32; m];
    let mut y_bf16 = vec![0.0f32; m];
    gemv_f16(&a_f16, m, k, &x_f32, &mut y_f16).unwrap();
    gemv_bf16(&a_bf16, m, k, &x_f32, &mut y_bf16).unwrap();

    let mut y_ref = vec![0.0f32; m];
    for r in 0..m {
        y_ref[r] = (0..k).map(|c| a_f32[r * k + c] * x_f32[c]).sum();
    }
    assert!(rel_l2_err(&y_f16, &y_ref) < 1e-3);
    assert!(rel_l2_err(&y_bf16, &y_ref) < 5e-3);

    let mut c_f16 = vec![0.0f32; m * n];
    let mut c_bf16 = vec![0.0f32; m * n];
    gemm_f16(&a_f16, &b_f16, m, k, n, &mut c_f16).unwrap();
    gemm_bf16(&a_bf16, &b_bf16, m, k, n, &mut c_bf16).unwrap();

    let mut c_ref = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            c_ref[r * n + c] = (0..k).map(|kk| a_f32[r * k + kk] * b_f32[kk * n + c]).sum();
        }
    }
    assert!(rel_l2_err(&c_f16, &c_ref) < 2e-3);
    assert!(rel_l2_err(&c_bf16, &c_ref) < 8e-3);
}

#[test]
fn rms_norm_and_rope_invariants() {
    // RMSNorm with unit weights produces mean-square ~= 1.
    let x = [3.0f32, -4.0, 5.0, -6.0, 1.0, 2.0, -3.0, 4.0];
    let w = [1.0f32; 8];
    let mut y = [0.0f32; 8];
    rms_norm(&x, &w, 1e-6, &mut y).unwrap();
    let ms: f32 = y.iter().map(|v| v * v).sum::<f32>() / (y.len() as f32);
    assert!((ms - 1.0).abs() < 1e-5);

    // Batched RMSNorm matches single-vector RMSNorm.
    let mut x_batch = Vec::new();
    x_batch.extend_from_slice(&x);
    x_batch.extend_from_slice(&x.map(|v| v * 2.5));
    let mut y_batch = vec![0.0f32; 16];
    rms_norm_batch(&x_batch, &w, 2, 8, 1e-6, &mut y_batch).unwrap();
    for i in 0..8 {
        assert!((y_batch[i] - y[i]).abs() < 1e-6);
        assert!((y_batch[8 + i] - y[i]).abs() < 1e-5);
    }

    // RoPE: norm preservation, pos=0 identity, partial rotation, and additivity for both modes.
    let heads = 3;
    let head_dim = 16;
    let rot_dim = 12; // last 4 dims per head stay unrotated
    let freqs = rope_inv_freqs(rot_dim, 10_000.0).unwrap();
    assert_eq!(freqs.len(), rot_dim / 2);

    let mut rng = Rng::new(0x526f_5045);
    let orig: Vec<f32> = (0..heads * head_dim).map(|_| rng.next_f32()).collect();

    for mode in [RopeMode::AdjacentPairs, RopeMode::SplitHalves] {
        // pos == 0 is exact identity.
        let mut x0 = orig.clone();
        rope_inplace(&mut x0, &freqs, heads, head_dim, rot_dim, 0, mode).unwrap();
        for (a, b) in x0.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Composition: rope(pos=5) then rope(pos=7) == rope(pos=12).
        let mut x_comp = orig.clone();
        rope_inplace(&mut x_comp, &freqs, heads, head_dim, rot_dim, 5, mode).unwrap();
        rope_inplace(&mut x_comp, &freqs, heads, head_dim, rot_dim, 7, mode).unwrap();

        let mut x_direct = orig.clone();
        rope_inplace(&mut x_direct, &freqs, heads, head_dim, rot_dim, 12, mode).unwrap();

        for (a, b) in x_comp.iter().zip(x_direct.iter()) {
            assert!((a - b).abs() < 1e-4, "RoPE composition mismatch ({mode:?}): {a} vs {b}");
        }

        // Norm preserved and unrotated tail untouched.
        let norm_orig: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_rot: f32 = x_direct.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_orig - norm_rot).abs() < 1e-4);
        for h in 0..heads {
            for d in rot_dim..head_dim {
                assert_eq!(x_direct[h * head_dim + d], orig[h * head_dim + d]);
            }
        }
    }
}

#[test]
fn lora_craft_forward_backward_finite_diff_and_ro_pku_immutability() {
    let mut rng = Rng::new(0x4c6f_5241_0004);
    let out_dim = 8;
    let in_dim = 256;
    let rank = 4;
    let alpha = 8.0f32;

    // Create RO PKU Q4_K base weights and snapshot their bytes.
    let mut w_f32 = vec![0.0f32; out_dim * in_dim];
    for v in &mut w_f32 {
        *v = rng.next_f32() * 0.5;
    }
    let w_q4k: Vec<BlockQ4K> = (0..out_dim)
        .map(|r| {
            let mut blk = [0.0f32; QK_K];
            blk.copy_from_slice(&w_f32[r * QK_K..(r + 1) * QK_K]);
            BlockQ4K::quantize(&blk)
        })
        .collect();
    let w_q4k_snapshot = w_q4k.clone();

    let a_init: Vec<f32> = (0..rank * in_dim).map(|_| rng.next_f32() * 0.2).collect();
    let b_init: Vec<f32> = (0..out_dim * rank).map(|_| rng.next_f32() * 0.2).collect();
    let mut adapter = LoraCraftAdapter::new(42, in_dim, out_dim, rank, alpha, a_init, b_init).unwrap();

    let x: Vec<f32> = (0..in_dim).map(|_| rng.next_f32()).collect();
    let target_y: Vec<f32> = (0..out_dim).map(|_| rng.next_f32()).collect();

    // 1. Verify forward_fused == W_base * x + forward_delta(x).
    let mut y_base = vec![0.0f32; out_dim];
    gemv_q4k(&w_q4k, out_dim, in_dim, &x, &mut y_base).unwrap();
    let mut delta = vec![0.0f32; out_dim];
    adapter.forward_delta(&x, &mut delta).unwrap();
    let mut y_fused = vec![0.0f32; out_dim];
    adapter.forward_fused(BaseWeights::Q4K(&w_q4k), &x, &mut y_fused).unwrap();
    for i in 0..out_dim {
        assert!((y_fused[i] - (y_base[i] + delta[i])).abs() < 1e-5);
    }

    // 2. Finite-difference gradient check on squared loss L = 0.5 * ||y_fused - target_y||^2.
    let grad_y: Vec<f32> = y_fused.iter().zip(target_y.iter()).map(|(y, t)| y - t).collect();
    let mut accum = LoraGradAccum::zeros_for(&adapter);
    let (h, g_h) = accum.backward_accumulate(&adapter, &x, &grad_y).unwrap();
    assert_eq!(h.len(), rank);
    assert_eq!(g_h.len(), rank);

    let loss_fn = |ad: &LoraCraftAdapter| -> f64 {
        let mut y = vec![0.0f32; out_dim];
        ad.forward_fused(BaseWeights::Q4K(&w_q4k), &x, &mut y).unwrap();
        0.5 * y
            .iter()
            .zip(target_y.iter())
            .map(|(&yi, &ti)| {
                let d = (yi as f64) - (ti as f64);
                d * d
            })
            .sum::<f64>()
    };

    let eps = 5e-3f32;
    // Check every element of B and a strided sample of A against central differences.
    for idx in 0..adapter.b.len() {
        let mut ad_p = adapter.clone();
        let mut ad_m = adapter.clone();
        ad_p.b[idx] += eps;
        ad_m.b[idx] -= eps;
        let num_g = ((loss_fn(&ad_p) - loss_fn(&ad_m)) / (2.0 * eps as f64)) as f32;
        assert!(
            (accum.grad_b[idx] - num_g).abs() < 2e-3,
            "grad_b[{idx}] mismatch: analytical={} numeric={num_g}",
            accum.grad_b[idx]
        );
    }
    for idx in (0..adapter.a.len()).step_by(17) {
        let mut ad_p = adapter.clone();
        let mut ad_m = adapter.clone();
        ad_p.a[idx] += eps;
        ad_m.a[idx] -= eps;
        let num_g = ((loss_fn(&ad_p) - loss_fn(&ad_m)) / (2.0 * eps as f64)) as f32;
        assert!(
            (accum.grad_a[idx] - num_g).abs() < 2e-3,
            "grad_a[{idx}] mismatch: analytical={} numeric={num_g}",
            accum.grad_a[idx]
        );
    }

    // 3. Training steps reduce loss strictly while RO PKU W_base stays 100% immutable!
    let loss_before = loss_fn(&adapter);
    for _ in 0..10 {
        let mut y = vec![0.0f32; out_dim];
        adapter.forward_fused(BaseWeights::Q4K(&w_q4k), &x, &mut y).unwrap();
        let gy: Vec<f32> = y.iter().zip(target_y.iter()).map(|(yi, ti)| yi - ti).collect();
        accum.zero();
        accum.backward_accumulate(&adapter, &x, &gy).unwrap();
        accum.apply_sgd(&mut adapter, 1e-2, 1e-4, 5.0).unwrap();
    }
    let loss_after = loss_fn(&adapter);
    assert!(loss_after < loss_before * 0.5, "LoRA training did not converge: {loss_before} -> {loss_after}");
    assert_eq!(w_q4k, w_q4k_snapshot, "RO PKU W_base must NEVER be mutated");
}

#[test]
fn fnords_egm_recovery_clamps_spikes_and_anchors() {
    let mut weights = [1.0f32, -2.0, 0.5, 3.0];
    let anchor = [0.0f32, 0.0, 0.5, 1.0];
    // Element 0 has a huge anomalous "fnord" gradient spike (+500.0); element 1 has -500.0.
    let grad = [500.0f32, -500.0, 0.0, 0.0];
    let fisher = [1.0f32, 1.0, 2.0, 2.0];
    let lr = 0.1;
    let lambda = 0.5;
    let clip_val = 1.0;

    fnords_recover_step(&mut weights, &anchor, &grad, &fisher, lr, lambda, clip_val).unwrap();

    // Element 0: g = 500 + 0.5 >= 1.0 -> clamped to +1.0 -> w = 1.0 - 0.1 * 1.0 = 0.9
    assert!((weights[0] - 0.9).abs() < 1e-6);
    // Element 1: g = -500 - 1.0 <= -1.0 -> clamped to -1.0 -> w = -2.0 - 0.1 * (-1.0) = -1.9
    assert!((weights[1] - (-1.9)).abs() < 1e-6);
    // Element 2: at anchor with zero grad -> unchanged (0.5)
    assert!((weights[2] - 0.5).abs() < 1e-6);
    // Element 3: elastic pull g = 0 + 0.5 * 2.0 * (3.0 - 1.0) = 2.0 -> clamped to 1.0 -> 2.9
    assert!((weights[3] - 2.9).abs() < 1e-6);
}

#[test]
fn all_five_spirv_1_5_kernels_validate_and_match_dispatch_contracts() {
    let q4k = spv_q4k_gemv();
    let info_q4k = validate_spirv_1_5(&q4k).expect("spv_q4k_gemv must be valid SPIR-V 1.5");
    assert_eq!(info_q4k.version, SPIRV_VERSION_1_5);
    assert_eq!(info_q4k.entry_name, "main");
    assert_eq!(info_q4k.local_size, [32, 4, 1]);
    assert_eq!(info_q4k.storage_bindings, vec![0, 1, 2]);
    assert_eq!(info_q4k.readonly_bindings, vec![0, 1]);
    assert_eq!(info_q4k.push_constant_members, 2);
    assert!(info_q4k.uses_subgroup_ops);
    assert!(info_q4k.capabilities.contains(&cap::SHADER));
    assert!(info_q4k.capabilities.contains(&cap::GROUP_NON_UNIFORM));
    assert!(info_q4k.capabilities.contains(&cap::GROUP_NON_UNIFORM_ARITHMETIC));

    let q6k = spv_q6k_gemv();
    let info_q6k = validate_spirv_1_5(&q6k).expect("spv_q6k_gemv must be valid SPIR-V 1.5");
    assert_eq!(info_q6k.version, SPIRV_VERSION_1_5);
    assert_eq!(info_q6k.local_size, [32, 4, 1]);
    assert_eq!(info_q6k.storage_bindings, vec![0, 1, 2]);
    assert_eq!(info_q6k.readonly_bindings, vec![0, 1]);
    assert_eq!(info_q6k.push_constant_members, 2);
    assert!(info_q6k.uses_subgroup_ops);

    let lora_fwd = spv_lora_fwd();
    let info_lf = validate_spirv_1_5(&lora_fwd).expect("spv_lora_fwd must be valid SPIR-V 1.5");
    assert_eq!(info_lf.version, SPIRV_VERSION_1_5);
    assert_eq!(info_lf.local_size, [32, 4, 1]);
    assert_eq!(info_lf.storage_bindings, vec![0, 1, 2, 3, 4]);
    assert_eq!(info_lf.readonly_bindings, vec![0, 1, 2, 3]); // y_base is NonWritable!
    assert_eq!(info_lf.push_constant_members, 4);
    assert!(info_lf.uses_subgroup_ops);

    let lora_bwd = spv_lora_bwd();
    let info_lb = validate_spirv_1_5(&lora_bwd).expect("spv_lora_bwd must be valid SPIR-V 1.5");
    assert_eq!(info_lb.version, SPIRV_VERSION_1_5);
    assert_eq!(info_lb.local_size, [64, 1, 1]);
    assert_eq!(info_lb.storage_bindings, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(info_lb.readonly_bindings, vec![0, 1, 2, 3]);
    assert_eq!(info_lb.push_constant_members, 4);
    assert!(!info_lb.uses_subgroup_ops);

    let fnords = spv_fnords_recover();
    let info_fn = validate_spirv_1_5(&fnords).expect("spv_fnords_recover must be valid SPIR-V 1.5");
    assert_eq!(info_fn.version, SPIRV_VERSION_1_5);
    assert_eq!(info_fn.local_size, [64, 1, 1]);
    assert_eq!(info_fn.storage_bindings, vec![0, 1, 2, 3]);
    assert_eq!(info_fn.readonly_bindings, vec![1, 2, 3]);
    assert_eq!(info_fn.push_constant_members, 4);
    assert!(!info_fn.uses_subgroup_ops);

    // Every emitted SPIR-V module header checks out.
    for spv in [&q4k, &q6k, &lora_fwd, &lora_bwd, &fnords] {
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(spv[1], SPIRV_VERSION_1_5);
        assert!(spv[3] > 10);
        assert_eq!(spv[4], 0);
    }
}

#[test]
fn spirv_validator_rejects_malformed_modules() {
    let base = spv_fnords_recover();

    // Bad magic.
    let mut bad = base.clone();
    bad[0] = 0xdead_beef;
    assert_eq!(validate_spirv_1_5(&bad), Err(SpvValidationError::BadMagic));

    // Wrong SPIR-V version (1.3 instead of 1.5).
    let mut bad_ver = base.clone();
    bad_ver[1] = 0x0001_0300;
    assert_eq!(validate_spirv_1_5(&bad_ver), Err(SpvValidationError::UnsupportedVersion(0x0001_0300)));

    // Non-zero reserved schema word.
    let mut bad_schema = base.clone();
    bad_schema[4] = 1;
    assert_eq!(validate_spirv_1_5(&bad_schema), Err(SpvValidationError::NonZeroSchema));

    // Dropping final OpFunctionEnd triggers UnbalancedFunction.
    assert_eq!(
        validate_spirv_1_5(&base[..base.len() - 1]),
        Err(SpvValidationError::UnbalancedFunction)
    );

    // Truncating mid-instruction (header + partial OpCapability) triggers TruncatedInstruction.
    assert!(matches!(
        validate_spirv_1_5(&base[..6]),
        Err(SpvValidationError::TruncatedInstruction(_))
    ));

    // ID bound too small.
    let mut small_bound = base.clone();
    small_bound[3] = 5;
    assert!(matches!(validate_spirv_1_5(&small_bound), Err(SpvValidationError::IdOutOfBounds(_))));

    // Out-of-order section (Capability after MemoryModel).
    let mut bad_order = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, 10, 0];
    bad_order.push((3u32 << 16) | (op::MEMORY_MODEL as u32));
    bad_order.push(0);
    bad_order.push(1);
    bad_order.push((2u32 << 16) | (op::CAPABILITY as u32));
    bad_order.push(cap::SHADER);
    assert!(matches!(
        validate_spirv_1_5(&bad_order),
        Err(SpvValidationError::InvalidSectionOrder { opcode: op::CAPABILITY, .. })
    ));
}

#[test]
fn unified_memory_zero_pcie_copies_on_tuf_a14_and_discrete_staging_on_x17() {
    let tuf = GpuTarget::AmdTufA14Gfx1151;
    let x17 = GpuTarget::AlienwareX17Sm86;

    assert_eq!(tuf.profile().subgroup_size, 32);
    assert!(tuf.profile().unified_memory);
    assert_eq!(tuf.profile().memory_pool_bytes, 32u64 * 1024 * 1024 * 1024);

    assert_eq!(x17.profile().subgroup_size, 32);
    assert!(!x17.profile().unified_memory);
    assert_eq!(x17.profile().memory_pool_bytes, 8u64 * 1024 * 1024 * 1024);

    let tuf_dispatches = [
        dispatch_q4k_gemv(tuf, 4096, 4096).unwrap(),
        dispatch_q6k_gemv(tuf, 4096, 4096).unwrap(),
        dispatch_lora_fwd(tuf, 4096, 4096, 16, 32.0).unwrap(),
        dispatch_lora_bwd(tuf, 4096, 4096, 16, 32.0).unwrap(),
        dispatch_fnords_recover(tuf, 65536, 1e-4, 0.25, 1.0).unwrap(),
    ];
    for d in &tuf_dispatches {
        d.validate().unwrap();
        assert!(d.wave32_mode);
        assert_eq!(d.pcie_copy_count, 0, "TUF A14 gfx1151 must do 0 PCIe copies for {:?}", d.kernel);
        assert_eq!(d.pcie_copy_bytes, 0, "TUF A14 gfx1151 must transfer 0 PCIe bytes for {:?}", d.kernel);
        for b in &d.bindings {
            assert_eq!(b.domain, MemoryDomain::UnifiedZeroCopy);
            assert!(!b.requires_pcie_copy);
        }
    }

    let x17_q4k = dispatch_q4k_gemv(x17, 4096, 4096).unwrap();
    x17_q4k.validate().unwrap();
    assert!(x17_q4k.wave32_mode);
    // W_base is resident ReadOnlyPku in DeviceLocalVram; x and y stage over PCIe.
    assert_eq!(x17_q4k.bindings[0].access, BufferAccess::ReadOnlyPku);
    assert_eq!(x17_q4k.bindings[0].domain, MemoryDomain::DeviceLocalVram);
    assert!(!x17_q4k.bindings[0].requires_pcie_copy);
    assert_eq!(x17_q4k.pcie_copy_count, 2);
    assert_eq!(x17_q4k.pcie_copy_bytes, 4096 * 4 + 4096 * 4);

    let x17_dispatches = [
        x17_q4k,
        dispatch_q6k_gemv(x17, 4096, 4096).unwrap(),
        dispatch_lora_fwd(x17, 4096, 4096, 16, 32.0).unwrap(),
        dispatch_lora_bwd(x17, 4096, 4096, 16, 32.0).unwrap(),
        dispatch_fnords_recover(x17, 65536, 1e-4, 0.25, 1.0).unwrap(),
    ];
    for d in &x17_dispatches {
        d.validate().unwrap();
        assert!(d.pcie_copy_count > 0);
    }
}
