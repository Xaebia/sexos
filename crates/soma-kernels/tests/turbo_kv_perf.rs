// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Quality, parity, compression-ratio, and throughput tests for hoisted RoPE,
//! zero-copy 4-row `gemv_q4k`/`gemv_q6k`, and Fast-TurboQuant (`turbo_kv`).

use std::hint::black_box;
use std::time::Instant;

use soma_kernels::math::sin_cos_f32;
use soma_kernels::{
    fwht_inplace, fwht_normalized_inplace, gemv_q4k, gemv_q6k, rope_inplace, rope_inv_freqs,
    BlockQ4K, BlockQ6K, KernelError, RopeMode, TurboKvCodec, TurboKvMode, QK_K,
};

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
    /// Approximate standard normal via Box-Muller (good enough for deterministic test vectors).
    fn next_normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 + 1.0) / (((1u32 << 24) + 1) as f32);
        let u2 = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        let r = (-2.0 * u1.ln()).sqrt();
        r * (2.0 * core::f32::consts::PI * u2).cos()
    }
}

fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot(a, b) / (na * nb)
}

fn rope_naive_ref(
    x: &mut [f32],
    freqs: &[f32],
    heads: usize,
    head_dim: usize,
    rot_dim: usize,
    pos: u32,
    mode: RopeMode,
) {
    let half = rot_dim / 2;
    let pos_f = pos as f32;
    for h in 0..heads {
        let base = h * head_dim;
        for i in 0..half {
            let (a, b) = match mode {
                RopeMode::AdjacentPairs => (base + 2 * i, base + 2 * i + 1),
                RopeMode::SplitHalves => (base + i, base + i + half),
            };
            let (s, c) = sin_cos_f32(pos_f * freqs[i]);
            let x0 = x[a];
            let x1 = x[b];
            x[a] = x0 * c - x1 * s;
            x[b] = x0 * s + x1 * c;
        }
    }
}

#[test]
fn rope_hoisted_bit_exact_parity_stack_and_heap() {
    let mut rng = Rng::new(0x524f_5045_0000_0001);
    for &(heads, head_dim, rot_dim, pos) in &[
        (0, 128, 128, 42),
        (32, 128, 128, 137),
        (32, 128, 64, 999),
        (4, 512, 512, 17), // half = 256 > 128 (exercises Vec fallback path)
    ] {
        let freqs = rope_inv_freqs(rot_dim, 10_000.0).unwrap();
        let src: Vec<f32> = (0..heads * head_dim).map(|_| rng.next_f32()).collect();
        for mode in [RopeMode::AdjacentPairs, RopeMode::SplitHalves] {
            let mut got = src.clone();
            let mut expected = src.clone();
            rope_inplace(&mut got, &freqs, heads, head_dim, rot_dim, pos, mode).unwrap();
            rope_naive_ref(&mut expected, &freqs, heads, head_dim, rot_dim, pos, mode);
            assert_eq!(got.len(), expected.len());
            for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bit mismatch at idx={i} for heads={heads} head_dim={head_dim} rot_dim={rot_dim} mode={mode:?}"
                );
            }
        }
    }
}

#[test]
fn gemv_q4k_and_q6k_4row_tiled_parity_all_tails() {
    let mut rng = Rng::new(0x4745_4d56_0000_0004);
    let cols = 1024; // 4 super-blocks per row
    let bpr = cols / QK_K;
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();

    for &rows in &[1usize, 2, 3, 4, 5, 7, 8, 9, 13, 16] {
        let mut q4 = Vec::with_capacity(rows * bpr);
        let mut q6 = Vec::with_capacity(rows * bpr);
        let mut buf = [0.0f32; QK_K];
        for _ in 0..(rows * bpr) {
            for v in &mut buf {
                *v = rng.next_f32() * 1.5;
            }
            q4.push(BlockQ4K::quantize(&buf));
            q6.push(BlockQ6K::quantize(&buf));
        }

        let mut out_q4 = vec![0.0f32; rows];
        let mut out_q6 = vec![0.0f32; rows];
        gemv_q4k(&q4, rows, cols, &x, &mut out_q4).unwrap();
        gemv_q6k(&q6, rows, cols, &x, &mut out_q6).unwrap();

        for r in 0..rows {
            let mut ref4 = 0.0f32;
            let mut ref6 = 0.0f32;
            for b in 0..bpr {
                let x_blk: &[f32; QK_K] = x[b * QK_K..(b + 1) * QK_K].try_into().unwrap();
                ref4 += q4[r * bpr + b].dot_f32(x_blk);
                ref6 += q6[r * bpr + b].dot_f32(x_blk);
            }
            let e4 = (out_q4[r] - ref4).abs();
            let e6 = (out_q6[r] - ref6).abs();
            assert!(e4 <= 1e-4, "Q4_K mismatch rows={rows} r={r}: {e4}");
            assert!(e6 <= 1e-4, "Q6_K mismatch rows={rows} r={r}: {e6}");
        }
    }
}

#[test]
fn fwht_involution_and_orthogonality() {
    let mut rng = Rng::new(0x4657_4854_1234_5678);
    assert_eq!(fwht_inplace(&mut []), Err(KernelError::UnalignedDimension));
    assert_eq!(fwht_inplace(&mut [1.0, 2.0, 3.0]), Err(KernelError::UnalignedDimension));

    for &dim in &[32usize, 64, 128, 256] {
        let orig: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let mut x = orig.clone();
        fwht_inplace(&mut x).unwrap();
        fwht_inplace(&mut x).unwrap();
        let inv_d = 1.0 / (dim as f32);
        let mut max_err = 0.0f32;
        for (&a, &b) in x.iter().zip(orig.iter()) {
            let err = (a * inv_d - b).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1e-5, "FWHT involution err={max_err} for dim={dim}");

        // Orthonormality check: <H_norm(u), H_norm(v)> == <u, v>.
        let mut u: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let mut v: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let ip_before = dot(&u, &v);
        fwht_normalized_inplace(&mut u).unwrap();
        fwht_normalized_inplace(&mut v).unwrap();
        let ip_after = dot(&u, &v);
        assert!(
            (ip_after - ip_before).abs() < 1e-4,
            "FWHT orthogonality drift={}",
            (ip_after - ip_before).abs()
        );
    }
}

#[test]
fn turbo_kv_compression_ratios_and_edge_cases() {
    assert_eq!(
        TurboKvCodec::new(96, TurboKvMode::Bits3Qjl1, 1),
        Err(KernelError::UnalignedDimension)
    );

    let c2 = TurboKvCodec::new(128, TurboKvMode::Bits2Qjl1, 0xCAFE_BABE).unwrap();
    let c3 = TurboKvCodec::new(128, TurboKvMode::Bits3Qjl1, 0xCAFE_BABE).unwrap();
    let c4 = TurboKvCodec::new(128, TurboKvMode::Bits4Qjl1, 0xCAFE_BABE).unwrap();

    assert_eq!(c2.compressed_bytes(), 56);
    assert_eq!(c3.compressed_bytes(), 72);
    assert_eq!(c4.compressed_bytes(), 88);
    assert_eq!(c3.fp16_bytes(), 256);
    assert_eq!(c3.fp32_bytes(), 512);

    assert!(c3.compression_ratio_vs_fp16() >= 3.5);
    assert!(c3.compression_ratio_vs_fp32() >= 7.0);
    assert!(c2.compression_ratio_vs_fp16() >= 4.5);

    // Zero-vector edge case across all supported dims.
    for &dim in &[32usize, 64, 128, 256] {
        let codec = TurboKvCodec::new(dim, TurboKvMode::Bits3Qjl1, 7).unwrap();
        let z = vec![0.0f32; dim];
        let mut buf = vec![0xFFu8; codec.compressed_bytes()];
        codec.compress(&z, &mut buf).unwrap();
        let q = vec![1.0f32; dim];
        assert_eq!(codec.dot_compressed_query(&q, &buf).unwrap(), 0.0);
        let mut dec = vec![1.0f32; dim];
        codec.dequantize(&buf, &mut dec).unwrap();
        assert!(dec.iter().all(|&v| v == 0.0));
    }
}

fn run_quality_suite(mode: TurboKvMode, outlier: bool) -> (f32, f32, f32, f32, f32) {
    let dim = 128;
    let n_vecs = 1000;
    let codec = TurboKvCodec::new(dim, mode, 0x5455_5242_4f5f_4b56).unwrap();
    let mut rng = Rng::new(if outlier { 0xBAD0_0001 } else { 0x600D_0001 });
    let mut packed = vec![0u8; codec.compressed_bytes()];
    let mut dec = vec![0.0f32; dim];

    let mut cos_sum = 0.0f64;
    let mut mse_sq = 0.0f64;
    let mut qjl_sq = 0.0f64;
    let mut mse_bias = 0.0f64;
    let mut qjl_bias = 0.0f64;

    for _ in 0..n_vecs {
        let mut k: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        if outlier {
            for &idx in &[3usize, 17, 64, 111] {
                k[idx] *= 30.0;
            }
        }
        normalize(&mut k);

        // Aligned query (cos(q, k) ~ 0.75) mirrors real attention peaks where shrinkage bias hurts.
        let mut q: Vec<f32> = (0..dim)
            .map(|i| 0.75 * k[i] + 0.66 * rng.next_normal() / (dim as f32).sqrt())
            .collect();
        normalize(&mut q);

        let exact = dot(&q, &k);
        codec.compress(&k, &mut packed).unwrap();
        codec.dequantize(&packed, &mut dec).unwrap();
        cos_sum += cosine(&k, &dec) as f64;

        let pq = codec.prepare_query(&q).unwrap();
        let d_mse = codec.dot_mse_only(&pq, &packed).unwrap();
        let d_qjl = codec.dot_prepared(&pq, &packed).unwrap();

        let e_mse = (d_mse - exact) as f64;
        let e_qjl = (d_qjl - exact) as f64;
        mse_sq += e_mse * e_mse;
        qjl_sq += e_qjl * e_qjl;
        mse_bias += e_mse;
        qjl_bias += e_qjl;
    }

    let n = n_vecs as f64;
    (
        (cos_sum / n) as f32,
        (mse_sq / n).sqrt() as f32,
        (qjl_sq / n).sqrt() as f32,
        (mse_bias / n) as f32,
        (qjl_bias / n) as f32,
    )
}

#[test]
fn turbo_kv_quality_unit_and_outlier_1000_vectors() {
    for &(mode, min_cos) in &[
        (TurboKvMode::Bits2Qjl1, 0.90f32),
        (TurboKvMode::Bits3Qjl1, 0.97f32),
        (TurboKvMode::Bits4Qjl1, 0.99f32),
    ] {
        for outlier in [false, true] {
            let (cos, mse_rmse, qjl_rmse, mse_bias, qjl_bias) = run_quality_suite(mode, outlier);
            eprintln!(
                "Fast-TurboQuant {mode:?} outlier={outlier:5}: cos={cos:.4} | MSE rmse={mse_rmse:.5} bias={mse_bias:+.5} | QJL rmse={qjl_rmse:.5} bias={qjl_bias:+.5}"
            );
            assert!(cos >= min_cos, "{mode:?} outlier={outlier} cos={cos} < {min_cos}");
            assert!(
                qjl_rmse < mse_rmse,
                "{mode:?} outlier={outlier}: expected QJL RMSE ({qjl_rmse}) < MSE-only RMSE ({mse_rmse})"
            );
            assert!(
                qjl_bias.abs() < mse_bias.abs(),
                "{mode:?} outlier={outlier}: expected |QJL bias| ({qjl_bias}) < |MSE bias| ({mse_bias})"
            );
        }
    }
}

#[test]
fn turbo_kv_and_kernel_throughput_report() {
    let mut rng = Rng::new(0xBEEF_CAFE_0000_0001);
    let dim = 128;
    let n_keys = 1000;
    let codec = TurboKvCodec::new(dim, TurboKvMode::Bits3Qjl1, 0xCAFE_BABE).unwrap();
    let stride = codec.compressed_bytes();
    let keys: Vec<f32> = (0..n_keys * dim).map(|_| rng.next_normal()).collect();
    let mut arena = vec![0u8; n_keys * stride];

    let t0 = Instant::now();
    for i in 0..n_keys {
        codec
            .compress(
                black_box(&keys[i * dim..(i + 1) * dim]),
                black_box(&mut arena[i * stride..(i + 1) * stride]),
            )
            .unwrap();
    }
    let compress_s = t0.elapsed().as_secs_f64();

    let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
    let pq = codec.prepare_query(&q).unwrap();
    let rounds = 200;
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..rounds {
        for i in 0..n_keys {
            acc += codec
                .dot_prepared(black_box(&pq), black_box(&arena[i * stride..(i + 1) * stride]))
                .unwrap();
        }
    }
    black_box(acc);
    let dot_s = t0.elapsed().as_secs_f64();

    eprintln!(
        "Fast-TurboQuant 3b+1b (D=128, {stride}B): compress={:.0} vec/s, dot_prepared={:.0} vec/s",
        (n_keys as f64) / compress_s,
        ((n_keys * rounds) as f64) / dot_s
    );
}
