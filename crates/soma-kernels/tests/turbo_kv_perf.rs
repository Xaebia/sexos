// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Quality, parity, compression-ratio, and throughput tests for hoisted RoPE,
//! zero-copy 4-row `gemv_q4k`/`gemv_q6k`, and Fast-TurboQuant (`turbo_kv`).

use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

/// Serializes only the wall-clock micro-benchmark loops inside this integration test binary
/// so parallel `cargo test` threads cannot contend on shared L2/L3 caches or P-cores during
/// throughput measurements. All correctness/parity assertions still execute concurrently.
static PERF_BENCH_LOCK: Mutex<()> = Mutex::new(());

use soma_kernels::math::{sin_cos_f32, sqrt_f32};
use soma_kernels::{
    fwht_inplace, fwht_normalized_inplace, gemv_q4k, gemv_q6k, rope_inplace, rope_inv_freqs,
    BlockQ4K, BlockQ6K, KernelError, RopeMode, TurboKvCodec, TurboKvMode, QK_K,
    TURBO_KV_HEADER_BYTES,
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

    for &rows in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16] {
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

fn bench_stats_ns(samples_ns: &mut [f64; 5]) -> (f64, f64, f64) {
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples_ns[0], samples_ns[2], samples_ns[4])
}

#[test]
fn turbo_kv_and_kernel_throughput_report() {
    let _bench_guard = PERF_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0xBEEF_CAFE_0000_0001);
    let dim = 128;
    let n_keys = 1000;
    let keys: Vec<f32> = (0..n_keys * dim).map(|_| rng.next_normal()).collect();
    let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();

    for mode in [
        TurboKvMode::Bits2Qjl1,
        TurboKvMode::Bits3Qjl1,
        TurboKvMode::Bits4Qjl1,
    ] {
        let codec = TurboKvCodec::new(dim, mode, 0xCAFE_BABE).unwrap();
        let stride = codec.compressed_bytes();
        let mut arena = vec![0u8; n_keys * stride];

        // Warmup + 5 measured runs for `compress`.
        let compress_rounds = 10usize;
        for _ in 0..compress_rounds {
            for i in 0..n_keys {
                codec
                    .compress(
                        black_box(&keys[i * dim..(i + 1) * dim]),
                        black_box(&mut arena[i * stride..(i + 1) * stride]),
                    )
                    .unwrap();
            }
        }
        let mut compress_ns = [0.0f64; 5];
        for sample in &mut compress_ns {
            let t0 = Instant::now();
            for _ in 0..compress_rounds {
                for i in 0..n_keys {
                    codec
                        .compress(
                            black_box(&keys[i * dim..(i + 1) * dim]),
                            black_box(&mut arena[i * stride..(i + 1) * stride]),
                        )
                        .unwrap();
                }
            }
            let elapsed = t0.elapsed().as_nanos() as f64;
            *sample = elapsed / ((n_keys * compress_rounds) as f64);
        }
        let (c_min, c_p50, c_p99) = bench_stats_ns(&mut compress_ns);

        // Warmup + 5 measured runs for `dot_prepared`.
        let pq = codec.prepare_query(&q).unwrap();
        let dot_rounds = 200usize;
        let mut acc = 0.0f32;
        for i in 0..n_keys {
            acc += codec
                .dot_prepared(black_box(&pq), black_box(&arena[i * stride..(i + 1) * stride]))
                .unwrap();
        }
        black_box(acc);
        let mut dot_ns = [0.0f64; 5];
        let mut last_acc = 0.0f32;
        for sample in &mut dot_ns {
            let t0 = Instant::now();
            let mut sum = 0.0f32;
            for _ in 0..dot_rounds {
                for i in 0..n_keys {
                    sum += codec
                        .dot_prepared(
                            black_box(&pq),
                            black_box(&arena[i * stride..(i + 1) * stride]),
                        )
                        .unwrap();
                }
            }
            last_acc = black_box(sum);
            let elapsed = t0.elapsed().as_nanos() as f64;
            *sample = elapsed / ((n_keys * dot_rounds) as f64);
        }
        let (d_min, d_p50, d_p99) = bench_stats_ns(&mut dot_ns);

        // Warmup + 5 measured runs for `dot_mse_only`.
        let mut mse_ns = [0.0f64; 5];
        let mut last_mse = 0.0f32;
        for _ in 0..10 {
            let mut sum = 0.0f32;
            for i in 0..n_keys {
                sum += codec
                    .dot_mse_only(
                        black_box(&pq),
                        black_box(&arena[i * stride..(i + 1) * stride]),
                    )
                    .unwrap();
            }
            black_box(sum);
        }
        for sample in &mut mse_ns {
            let t0 = Instant::now();
            let mut sum = 0.0f32;
            for _ in 0..dot_rounds {
                for i in 0..n_keys {
                    sum += codec
                        .dot_mse_only(
                            black_box(&pq),
                            black_box(&arena[i * stride..(i + 1) * stride]),
                        )
                        .unwrap();
                }
            }
            last_mse = black_box(sum);
            let elapsed = t0.elapsed().as_nanos() as f64;
            *sample = elapsed / ((n_keys * dot_rounds) as f64);
        }
        let (m_min, m_p50, m_p99) = bench_stats_ns(&mut mse_ns);

        eprintln!(
            "Fast-TurboQuant {mode:?} (D={dim}, {stride}B) | compress min/p50/p99: {:.0}/{:.0}/{:.0} vec/s ({c_min:.1}/{c_p50:.1}/{c_p99:.1} ns/vec) | dot_prepared min/p50/p99: {:.0}/{:.0}/{:.0} vec/s ({d_min:.1}/{d_p50:.1}/{d_p99:.1} ns/vec) | dot_mse min/p50/p99: {:.0}/{:.0}/{:.0} vec/s ({m_min:.1}/{m_p50:.1}/{m_p99:.1} ns/vec) | chk=({last_acc:.6}, {last_mse:.6})",
            1e9 / c_p99,
            1e9 / c_p50,
            1e9 / c_min,
            1e9 / d_p99,
            1e9 / d_p50,
            1e9 / d_min,
            1e9 / m_p99,
            1e9 / m_p50,
            1e9 / m_min,
        );
    }

    // Warmup + 5 measured runs for `fwht_inplace` (D=128) and `prepare_query` (D=128).
    let mut fwht_buf = [0.0f32; 128];
    fwht_buf.copy_from_slice(&keys[..128]);
    let fwht_iters = 100_000usize;
    for _ in 0..10_000 {
        fwht_inplace(black_box(&mut fwht_buf)).unwrap();
        fwht_buf[0] *= 1e-6;
    }
    let mut fwht_ns = [0.0f64; 5];
    for sample in &mut fwht_ns {
        let mut work = keys[..128].to_vec();
        let t0 = Instant::now();
        for _ in 0..fwht_iters {
            fwht_inplace(black_box(&mut work)).unwrap();
            fwht_inplace(black_box(&mut work)).unwrap();
            for v in work.iter_mut() {
                *v *= 1.0 / 128.0;
            }
        }
        black_box(&work);
        *sample = t0.elapsed().as_nanos() as f64 / ((fwht_iters * 2) as f64);
    }
    let (f_min, f_p50, f_p99) = bench_stats_ns(&mut fwht_ns);
    eprintln!(
        "fwht_inplace (D=128, incl 1/128 rescale every 2 calls) min/p50/p99: {f_min:.1}/{f_p50:.1}/{f_p99:.1} ns/call ({:.0}/{:.0}/{:.0} call/s)",
        1e9 / f_min,
        1e9 / f_p50,
        1e9 / f_p99,
    );

    let codec3 = TurboKvCodec::new(dim, TurboKvMode::Bits3Qjl1, 0xCAFE_BABE).unwrap();
    let pq_iters = 50_000usize;
    for _ in 0..5_000 {
        black_box(codec3.prepare_query(black_box(&q)).unwrap());
    }
    let mut pq_ns = [0.0f64; 5];
    for sample in &mut pq_ns {
        let t0 = Instant::now();
        let mut s = 0.0f32;
        for _ in 0..pq_iters {
            let p = codec3.prepare_query(black_box(&q)).unwrap();
            s += p.q_rot[0] + p.q_qjl[0];
        }
        black_box(s);
        *sample = t0.elapsed().as_nanos() as f64 / (pq_iters as f64);
    }
    let (p_min, p_p50, p_p99) = bench_stats_ns(&mut pq_ns);
    eprintln!(
        "prepare_query (D=128) min/p50/p99: {p_min:.1}/{p_p50:.1}/{p_p99:.1} ns/call ({:.0}/{:.0}/{:.0} call/s)",
        1e9 / p_min,
        1e9 / p_p50,
        1e9 / p_p99,
    );

    // Deterministic checksum over compressed bytes across dims/modes (parity anchor).
    for mode in [
        TurboKvMode::Bits2Qjl1,
        TurboKvMode::Bits3Qjl1,
        TurboKvMode::Bits4Qjl1,
    ] {
        for &d in &[32usize, 64, 128, 256] {
            let codec = TurboKvCodec::new(d, mode, 0xCAFE_BABE).unwrap();
            let stride = codec.compressed_bytes();
            let mut out = vec![0u8; stride];
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mut max_idx = 0usize;
            for i in 0..16 {
                let start = (i * d) % (keys.len() - d);
                codec.compress(&keys[start..start + d], &mut out).unwrap();
                // Hash packed bytes (skip raw f32 rounding? keep full bytes to detect bit-exactness!)
                for &b in &out {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x1000_0000_1b3);
                }
                max_idx += out[TURBO_KV_HEADER_BYTES] as usize;
            }
            let pq = codec.prepare_query(&keys[..d]).unwrap();
            let mut out_q = vec![0u8; stride];
            codec.compress(&keys[d..2 * d], &mut out_q).unwrap();
            let dp = codec.dot_prepared(&pq, &out_q).unwrap();
            eprintln!("parity {mode:?} D={d}: fnv={h:#018x} dot={dp:.8} b8sum={max_idx}");
        }
    }
}

#[test]
fn sqrt_f32_special_and_subnormal_values() {
    // 0.0 / -0.0 -> +0.0
    assert_eq!(sqrt_f32(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(sqrt_f32(-0.0).to_bits(), 0.0f32.to_bits());

    // negative / NaN -> NaN
    for &bad in &[-1.0f32, -f32::MIN_POSITIVE, -f32::from_bits(1), f32::NEG_INFINITY, f32::NAN] {
        assert!(sqrt_f32(bad).is_nan(), "expected NaN for sqrt_f32({bad:e})");
    }

    // +inf -> +inf
    assert_eq!(sqrt_f32(f32::INFINITY), f32::INFINITY);

    // Subnormal, boundary, and extreme finite positive f32s.
    let cases = [
        f32::from_bits(1),          // smallest subnormal (2^-149)
        f32::from_bits(0x0000_00ff),
        1.28e-42f32,                // P2-1 audit case
        f32::from_bits(0x007f_ffff), // largest subnormal
        f32::MIN_POSITIVE,          // 2^-126
        1e-30f32,
        1e-25f32,
        1e-22f32,
        1e20f32,
        1e30f32,
        f32::MAX,
    ];
    for &x in &cases {
        let got = sqrt_f32(x);
        let want = x.sqrt();
        assert!(got.is_finite(), "non-finite sqrt_f32({x:e}) = {got:e}");
        let rel = (got - want).abs() / want;
        assert!(rel <= 1e-6, "sqrt_f32({x:e}): got={got:e} want={want:e} rel={rel:e}");
    }
}

#[test]
fn turbo_kv_extreme_norms_and_non_finite_rejection() {
    let dim = 128;
    let mut rng = Rng::new(0x5032_5f31_5032_5f32);
    let mut base_k: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
    normalize(&mut base_k);
    let mut q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
    normalize(&mut q);

    let scales = [
        1e20f32,
        1e30f32,
        1e-22f32,
        1e-25f32,
        1e-30f32,
        f32::MIN_POSITIVE,
    ];
    for mode in [
        TurboKvMode::Bits2Qjl1,
        TurboKvMode::Bits3Qjl1,
        TurboKvMode::Bits4Qjl1,
    ] {
        let codec = TurboKvCodec::new(dim, mode, 0xCAFE_BABE).unwrap();
        let pq = codec.prepare_query(&q).unwrap();

        let mut ref_packed = vec![0u8; codec.compressed_bytes()];
        codec.compress(&base_k, &mut ref_packed).unwrap();
        let ref_k_scale = f32::from_le_bytes(ref_packed[0..4].try_into().unwrap());
        let ref_r_scale = f32::from_le_bytes(ref_packed[4..8].try_into().unwrap());
        let ref_dot = codec.dot_prepared(&pq, &ref_packed).unwrap();

        let mut packed = vec![0u8; codec.compressed_bytes()];
        for &s in &scales {
            let scaled_k: Vec<f32> = base_k.iter().map(|&v| v * s).collect();
            codec.compress(&scaled_k, &mut packed).unwrap();

            let k_scale = f32::from_le_bytes(packed[0..4].try_into().unwrap());
            let r_scale = f32::from_le_bytes(packed[4..8].try_into().unwrap());
            let dot_v = codec.dot_prepared(&pq, &packed).unwrap();

            assert!(k_scale.is_finite() && k_scale > 0.0, "{mode:?} s={s:e} k_scale={k_scale:e}");
            assert!(r_scale.is_finite() && r_scale >= 0.0, "{mode:?} s={s:e} r_scale={r_scale:e}");
            assert!(dot_v.is_finite(), "{mode:?} s={s:e} dot={dot_v:e}");

            let k_rel = (k_scale - ref_k_scale * s).abs() / (ref_k_scale * s);
            let r_rel = (r_scale - ref_r_scale * s).abs() / (ref_r_scale * s);
            let d_rel = (dot_v - ref_dot * s).abs() / (ref_dot * s).abs().max(f32::MIN_POSITIVE);
            assert!(k_rel <= 1e-4, "{mode:?} s={s:e} k_rel={k_rel:e}");
            assert!(r_rel <= 1e-2, "{mode:?} s={s:e} r_rel={r_rel:e}");
            assert!(d_rel <= 1e-2, "{mode:?} s={s:e} d_rel={d_rel:e}");
        }

        // Uniform MIN_POSITIVE vector (subnormal residuals possible).
        let min_k = vec![f32::MIN_POSITIVE; dim];
        codec.compress(&min_k, &mut packed).unwrap();
        let ks = f32::from_le_bytes(packed[0..4].try_into().unwrap());
        let rs = f32::from_le_bytes(packed[4..8].try_into().unwrap());
        let d_min = codec.dot_prepared(&pq, &packed).unwrap();
        assert!(ks.is_finite() && ks > 0.0 && rs.is_finite() && d_min.is_finite());

        // Non-finite input rejection and FWHT overflow guard; `out` must stay untouched.
        let bad_cases: [Vec<f32>; 6] = [
            {
                let mut v = base_k.clone();
                v[7] = f32::NAN;
                v
            },
            vec![f32::NAN; dim],
            {
                let mut v = base_k.clone();
                v[19] = f32::INFINITY;
                v
            },
            {
                let mut v = base_k.clone();
                v[63] = f32::NEG_INFINITY;
                v
            },
            vec![f32::INFINITY; dim],
            vec![1e38f32; dim], // finite inputs that overflow FWHT
        ];
        for (idx, bad) in bad_cases.iter().enumerate() {
            packed.fill(0xA5);
            assert_eq!(
                codec.compress(bad, &mut packed),
                Err(KernelError::InvalidParameter),
                "{mode:?} bad case {idx}"
            );
            assert!(
                packed.iter().all(|&b| b == 0xA5),
                "{mode:?} bad case {idx} mutated output buffer"
            );
        }

        // `prepare_query` rejects non-finite inputs and FWHT overflow, matching `compress`.
        for (idx, bad) in bad_cases.iter().enumerate() {
            assert_eq!(
                codec.prepare_query(bad).unwrap_err(),
                KernelError::InvalidParameter,
                "{mode:?} prepare_query bad case {idx}"
            );
        }

        // `dot_prepared`, `dot_mse_only`, and `dequantize_rotated` reject non-finite header floats.
        let zero_buf = vec![0u8; codec.compressed_bytes()];
        assert_eq!(codec.dot_prepared(&pq, &zero_buf).unwrap(), 0.0);

        let ff_buf = vec![0xFFu8; codec.compressed_bytes()];
        assert_eq!(codec.dot_prepared(&pq, &ff_buf), Err(KernelError::InvalidParameter));
        assert_eq!(codec.dot_mse_only(&pq, &ff_buf), Err(KernelError::InvalidParameter));
        let mut dec = vec![0.0f32; dim];
        assert_eq!(codec.dequantize_rotated(&ff_buf, &mut dec), Err(KernelError::InvalidParameter));

        let mut hdr_buf = ref_packed.clone();
        for &bad_hdr in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            hdr_buf[0..4].copy_from_slice(&bad_hdr.to_le_bytes());
            hdr_buf[4..8].copy_from_slice(&0.0f32.to_le_bytes());
            assert_eq!(codec.dot_prepared(&pq, &hdr_buf), Err(KernelError::InvalidParameter));
            assert_eq!(codec.dot_mse_only(&pq, &hdr_buf), Err(KernelError::InvalidParameter));
            assert_eq!(codec.dequantize_rotated(&hdr_buf, &mut dec), Err(KernelError::InvalidParameter));

            hdr_buf[0..4].copy_from_slice(&0.0f32.to_le_bytes());
            hdr_buf[4..8].copy_from_slice(&bad_hdr.to_le_bytes());
            assert_eq!(codec.dot_prepared(&pq, &hdr_buf), Err(KernelError::InvalidParameter));
        }

        // Overflowing product with finite header scales is also rejected.
        hdr_buf[0..4].copy_from_slice(&f32::MAX.to_le_bytes());
        hdr_buf[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        let big_q = vec![10.0f32; dim];
        let big_pq = codec.prepare_query(&big_q).unwrap();
        assert_eq!(codec.dot_prepared(&big_pq, &hdr_buf), Err(KernelError::InvalidParameter));
        assert_eq!(codec.dot_mse_only(&big_pq, &hdr_buf), Err(KernelError::InvalidParameter));
    }
}

#[test]
fn q6k_dot_f32_4x_fused_parity_and_throughput() {
    let mut rng = Rng::new(0x5136_4b34_585f_3031);
    let n_groups = 1024usize; // 4096 Q6_K super-blocks (~860 KB)
    let mut blocks = Vec::with_capacity(n_groups * 4);
    let mut w = [0.0f32; QK_K];
    for _ in 0..(n_groups * 4) {
        for v in &mut w {
            *v = rng.next_f32() * 2.0;
        }
        blocks.push(BlockQ6K::quantize(&w));
    }
    let mut x = [0.0f32; QK_K];
    for v in &mut x {
        *v = rng.next_f32();
    }

    // Exact numeric parity <= 1e-4 vs 4 separate `dot_f32` calls.
    let mut max_err = 0.0f32;
    for g in blocks.chunks_exact(4) {
        let got = BlockQ6K::dot_f32_4x(&g[0], &g[1], &g[2], &g[3], &x);
        let want = [
            g[0].dot_f32(&x),
            g[1].dot_f32(&x),
            g[2].dot_f32(&x),
            g[3].dot_f32(&x),
        ];
        for i in 0..4 {
            let err = (got[i] - want[i]).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(err <= 1e-4, "Q6_K dot_f32_4x parity err={err} got={} want={}", got[i], want[i]);
        }
    }

    // Zero-weight and zero-input edge check.
    let zblk = BlockQ6K::quantize(&[0.0f32; QK_K]);
    assert_eq!(BlockQ6K::dot_f32_4x(&zblk, &zblk, &zblk, &zblk, &x), [0.0; 4]);
    assert_eq!(
        BlockQ6K::dot_f32_4x(&blocks[0], &blocks[1], &blocks[2], &blocks[3], &[0.0f32; QK_K]),
        [0.0; 4]
    );

    // Extreme-scale |x| > 1e34 with tiny subnormal FP16 `d = 2^-24` (0x0001) must not overflow.
    // Uniform `1e37` overflows unscaled 16-element sums (`16 * 31 * 1e37 = 4.96e39 > f32::MAX`)
    // while the true scaled dot product (~6.0e35) fits cleanly in `f32`.
    let big_x = [1e37f32; QK_K];
    let tiny_blk = BlockQ6K {
        ql: [0xFFu8; 128],
        qh: [0xFFu8; 64],
        scales: [127i8; 16],
        d: 0x0001, // FP16 smallest positive subnormal: 2^-24 ~= 5.96e-8
    };
    let mut deq_tiny = [0.0f32; QK_K];
    tiny_blk.dequantize(&mut deq_tiny);
    let ref_tiny: f32 = deq_tiny.iter().zip(big_x.iter()).map(|(a, b)| a * b).sum();
    let got_tiny = BlockQ6K::dot_f32_4x(&tiny_blk, &tiny_blk, &tiny_blk, &zblk, &big_x);
    assert!(ref_tiny.is_finite());
    for i in 0..3 {
        assert!(got_tiny[i].is_finite(), "tiny_blk row {i} overflowed: {}", got_tiny[i]);
        let rel = (got_tiny[i] - ref_tiny).abs() / ref_tiny.abs();
        assert!(rel <= 1e-4, "tiny_blk row {i} rel={rel:e} got={} want={ref_tiny}", got_tiny[i]);
        let s = tiny_blk.dot_f32(&big_x);
        assert!(s.is_finite() && (s - ref_tiny).abs() / ref_tiny.abs() <= 1e-4);
    }
    assert_eq!(got_tiny[3], 0.0); // d == 0.0 with |x| = 1e36 must not become NaN!

    // Micro-bench: before (4 separate `dot_f32` calls) vs after (fused `dot_f32_4x`).
    let _bench_guard = PERF_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rounds = 400usize;
    let total_blocks = (n_groups * 4 * rounds) as f64;

    let t0 = Instant::now();
    let mut acc_sep = [0.0f32; 4];
    for _ in 0..rounds {
        for g in blocks.chunks_exact(4) {
            let bx = black_box(&x);
            acc_sep[0] += black_box(&g[0]).dot_f32(bx);
            acc_sep[1] += black_box(&g[1]).dot_f32(bx);
            acc_sep[2] += black_box(&g[2]).dot_f32(bx);
            acc_sep[3] += black_box(&g[3]).dot_f32(bx);
        }
    }
    black_box(acc_sep);
    let sep_s = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut acc_fused = [0.0f32; 4];
    for _ in 0..rounds {
        for g in blocks.chunks_exact(4) {
            let r = BlockQ6K::dot_f32_4x(
                black_box(&g[0]),
                black_box(&g[1]),
                black_box(&g[2]),
                black_box(&g[3]),
                black_box(&x),
            );
            acc_fused[0] += r[0];
            acc_fused[1] += r[1];
            acc_fused[2] += r[2];
            acc_fused[3] += r[3];
        }
    }
    black_box(acc_fused);
    let fused_s = t0.elapsed().as_secs_f64();

    let before_mblk = total_blocks / sep_s / 1e6;
    let after_mblk = total_blocks / fused_s / 1e6;
    let speedup = after_mblk / before_mblk;
    eprintln!(
        "Q6_K dot_f32_4x: max_err={max_err:.2e} | before(4x dot_f32)={before_mblk:.2} Mblk/s ({:.2} GB/s) | after(fused)={after_mblk:.2} Mblk/s ({:.2} GB/s) | speedup={speedup:.2}x",
        before_mblk * (210.0 / 1000.0),
        after_mblk * (210.0 / 1000.0),
    );
}

#[test]
fn q4k_extreme_scale_no_overflow() {
    let big_x = [1e37f32; QK_K];
    let huge_x = [1e38f32; QK_K];
    let tiny_blk = BlockQ4K {
        d: 0x0001,    // FP16 smallest positive subnormal: 2^-24 ~= 5.96e-8
        dmin: 0x0001, // 2^-24
        scales: [0xFFu8; 12],
        qs: [0xFFu8; 128],
    };
    let d_zero_blk = BlockQ4K {
        d: 0x0000,
        dmin: 0x0001,
        scales: [0xFFu8; 12],
        qs: [0xFFu8; 128],
    };
    let zblk = BlockQ4K {
        d: 0x0000,
        dmin: 0x0000,
        scales: [0xFFu8; 12],
        qs: [0xFFu8; 128],
    };

    let ref_of = |blk: &BlockQ4K, x: &[f32; QK_K]| -> f32 {
        let mut deq = [0.0f32; QK_K];
        blk.dequantize(&mut deq);
        deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
    };

    for x in [&big_x, &huge_x] {
        let ref_tiny = ref_of(&tiny_blk, x);
        let ref_d_zero = ref_of(&d_zero_blk, x);
        assert!(ref_tiny.is_finite());
        assert!(ref_d_zero.is_finite());

        let got_4x = BlockQ4K::dot_f32_4x(&tiny_blk, &tiny_blk, &d_zero_blk, &zblk, x);
        for &i in &[0usize, 1] {
            assert!(got_4x[i].is_finite(), "tiny_blk row {i} overflowed: {}", got_4x[i]);
            let rel = (got_4x[i] - ref_tiny).abs() / ref_tiny.abs();
            assert!(rel <= 1e-4, "tiny_blk row {i} rel={rel:e} got={} want={ref_tiny}", got_4x[i]);
        }
        assert!(got_4x[2].is_finite(), "d_zero_blk row 2 overflowed: {}", got_4x[2]);
        let rel_dz = (got_4x[2] - ref_d_zero).abs() / ref_d_zero.abs();
        assert!(rel_dz <= 1e-4, "d_zero_blk rel={rel_dz:e} got={} want={ref_d_zero}", got_4x[2]);
        assert_eq!(got_4x[3], 0.0, "d=0,dmin=0 must not produce NaN");

        let s_tiny = tiny_blk.dot_f32(x);
        assert!(s_tiny.is_finite() && (s_tiny - ref_tiny).abs() / ref_tiny.abs() <= 1e-4);
        let s_d_zero = d_zero_blk.dot_f32(x);
        assert!(s_d_zero.is_finite() && (s_d_zero - ref_d_zero).abs() / ref_d_zero.abs() <= 1e-4);
        assert_eq!(zblk.dot_f32(x), 0.0);
    }
}

#[test]
fn q4k_dot_f32_4x_fused_parity_and_throughput() {
    let mut rng = Rng::new(0x5134_4b34_585f_3031);
    let n_groups = 1024usize; // 4096 Q4_K super-blocks (~590 KB)
    let mut blocks = Vec::with_capacity(n_groups * 4);
    let mut w = [0.0f32; QK_K];
    for _ in 0..(n_groups * 4) {
        for v in &mut w {
            *v = rng.next_f32() * 2.0;
        }
        blocks.push(BlockQ4K::quantize(&w));
    }
    let mut x = [0.0f32; QK_K];
    for v in &mut x {
        *v = rng.next_f32();
    }

    // Exact numeric parity <= 1e-4 vs 4 separate `dot_f32` scalar oracle calls.
    let mut max_err = 0.0f32;
    for g in blocks.chunks_exact(4) {
        let got = BlockQ4K::dot_f32_4x(&g[0], &g[1], &g[2], &g[3], &x);
        let want = [
            g[0].dot_f32(&x),
            g[1].dot_f32(&x),
            g[2].dot_f32(&x),
            g[3].dot_f32(&x),
        ];
        for i in 0..4 {
            let err = (got[i] - want[i]).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err <= 1e-4,
                "Q4_K dot_f32_4x parity err={err} got={} want={}",
                got[i],
                want[i]
            );
        }
    }

    // Zero-weight and zero-input edge check.
    let zblk = BlockQ4K::quantize(&[0.0f32; QK_K]);
    assert_eq!(BlockQ4K::dot_f32_4x(&zblk, &zblk, &zblk, &zblk, &x), [0.0; 4]);
    assert_eq!(
        BlockQ4K::dot_f32_4x(&blocks[0], &blocks[1], &blocks[2], &blocks[3], &[0.0f32; QK_K]),
        [0.0; 4]
    );

    // 5-run median micro-bench: 4 separate `dot_f32` calls vs fused `dot_f32_4x`.
    let _bench_guard = PERF_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rounds = 400usize;
    let total_blocks = (n_groups * 4 * rounds) as f64;
    let mut sep_runs = [0.0f64; 5];
    let mut fused_runs = [0.0f64; 5];

    for run in 0..5 {
        let t0 = Instant::now();
        let mut acc_sep = [0.0f32; 4];
        for _ in 0..rounds {
            for g in blocks.chunks_exact(4) {
                let bx = black_box(&x);
                acc_sep[0] += black_box(&g[0]).dot_f32(bx);
                acc_sep[1] += black_box(&g[1]).dot_f32(bx);
                acc_sep[2] += black_box(&g[2]).dot_f32(bx);
                acc_sep[3] += black_box(&g[3]).dot_f32(bx);
            }
        }
        black_box(acc_sep);
        sep_runs[run] = t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        let mut acc_fused = [0.0f32; 4];
        for _ in 0..rounds {
            for g in blocks.chunks_exact(4) {
                let r = BlockQ4K::dot_f32_4x(
                    black_box(&g[0]),
                    black_box(&g[1]),
                    black_box(&g[2]),
                    black_box(&g[3]),
                    black_box(&x),
                );
                acc_fused[0] += r[0];
                acc_fused[1] += r[1];
                acc_fused[2] += r[2];
                acc_fused[3] += r[3];
            }
        }
        black_box(acc_fused);
        fused_runs[run] = t0.elapsed().as_secs_f64();
    }

    sep_runs.sort_by(|a, b| a.total_cmp(b));
    fused_runs.sort_by(|a, b| a.total_cmp(b));
    let before_mblk = total_blocks / sep_runs[2] / 1e6;
    let after_mblk = total_blocks / fused_runs[2] / 1e6;
    let speedup = after_mblk / before_mblk;
    eprintln!(
        "Q4_K dot_f32_4x (5-run median): max_err={max_err:.2e} | before(4x dot_f32)={before_mblk:.2} Mblk/s ({:.2} GB/s) | after(fused)={after_mblk:.2} Mblk/s ({:.2} GB/s) | speedup={speedup:.2}x",
        before_mblk * (144.0 / 1000.0),
        after_mblk * (144.0 / 1000.0),
    );
}

fn ref_fwht_scalar(x: &mut [f32]) {
    let n = x.len();
    let mut half = 1usize;
    while half < n {
        let stride = half << 1;
        let mut start = 0usize;
        while start < n {
            let (left, right) = x[start..start + stride].split_at_mut(half);
            for j in 0..half {
                let u = left[j];
                let v = right[j];
                left[j] = u + v;
                right[j] = u - v;
            }
            start += stride;
        }
        half = stride;
    }
}

fn ref_apply_signs(x: &mut [f32], seed: u64) {
    let sm = |mut v: u64| {
        v = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    };
    let mask = [
        sm(seed ^ 0x0123_4567_89ab_cdef),
        sm(seed ^ 0xfedc_ba98_7654_3210),
        sm(seed ^ 0xa5a5_5a5a_f0f0_0f0f),
        sm(seed ^ 0x5555_aaaa_3333_cccc),
    ];
    for (w, chunk) in x.chunks_mut(64).enumerate() {
        let mut bits = mask[w];
        for v in chunk.iter_mut() {
            if (bits & 1) != 0 {
                *v = -*v;
            }
            bits >>= 1;
        }
    }
}

fn ref_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[test]
fn turbo_kv_vectorized_parity_vs_scalar_ref() {
    use soma_kernels::{LLOYD_MAX_2BIT, LLOYD_MAX_3BIT, LLOYD_MAX_4BIT};
    let bounds2 = [-0.981_598_82f32, 0.0, 0.981_598_82];
    let bounds3 = [
        -1.747_927_49f32, -1.049_957_28, -0.500_549_73, 0.0, 0.500_549_73, 1.049_957_28,
        1.747_927_49,
    ];
    let bounds4 = [
        -2.401_130_51f32, -1.843_882_35, -1.437_482_64, -1.099_596_97, -0.799_805_43,
        -0.522_585_23, -0.258_315_86, 0.0, 0.258_315_86, 0.522_585_23, 0.799_805_43,
        1.099_596_97, 1.437_482_64, 1.843_882_35, 2.401_130_51,
    ];
    let seed = 0xCAFE_BABEu64;
    let qjl_seed = ref_splitmix64(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut rng = Rng::new(0xBEEF_CAFE_0000_0001);

    // 1. Bit-exact `fwht_inplace` parity across all power-of-2 sizes 1..=256 and 512.
    for &dim in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let src: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
        let mut got = src.clone();
        let mut want = src.clone();
        fwht_inplace(&mut got).unwrap();
        ref_fwht_scalar(&mut want);
        for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "fwht bit mismatch dim={dim} idx={i}: {a} vs {b}");
        }
    }

    // 2. Full `compress` / `prepare_query` / `dot_prepared` / `dot_mse_only` parity across dims & modes.
    for &dim in &[32usize, 64, 128, 256] {
        let inv_sqrt_d = 1.0 / sqrt_f32(dim as f32);
        let qjl_r_factor = 1.253_314_137_315_500_1f32 / (dim as f32);
        let q: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();

        // Reference prepared query
        let mut rq_rot = q.clone();
        ref_apply_signs(&mut rq_rot, seed);
        ref_fwht_scalar(&mut rq_rot);
        for v in &mut rq_rot {
            *v *= inv_sqrt_d;
        }
        let mut rq_qjl = rq_rot.clone();
        ref_apply_signs(&mut rq_qjl, qjl_seed);
        ref_fwht_scalar(&mut rq_qjl);

        for mode in [
            TurboKvMode::Bits2Qjl1,
            TurboKvMode::Bits3Qjl1,
            TurboKvMode::Bits4Qjl1,
        ] {
            let codec = TurboKvCodec::new(dim, mode, seed).unwrap();
            let pq = codec.prepare_query(&q).unwrap();
            for i in 0..dim {
                assert_eq!(pq.q_rot[i].to_bits(), rq_rot[i].to_bits(), "q_rot bit mismatch");
                assert_eq!(pq.q_qjl[i].to_bits(), rq_qjl[i].to_bits(), "q_qjl bit mismatch");
            }

            let mut max_dot_err = 0.0f32;
            let mut max_mse_err = 0.0f32;
            let mut max_k_rel = 0.0f32;
            let mut max_r_rel = 0.0f32;
            let mut got_packed = vec![0u8; codec.compressed_bytes()];

            for _ in 0..32 {
                let k: Vec<f32> = (0..dim).map(|_| rng.next_normal()).collect();
                codec.compress(&k, &mut got_packed).unwrap();

                let mut y = k.clone();
                ref_apply_signs(&mut y, seed);
                ref_fwht_scalar(&mut y);
                let mut max_abs = 0.0f32;
                for v in &mut y {
                    *v *= inv_sqrt_d;
                    max_abs = max_abs.max(v.abs());
                }
                let inv_max = 1.0 / max_abs;
                let norm_sq: f32 = y.iter().map(|&v| (v * inv_max) * (v * inv_max)).sum();
                let k_scale = (sqrt_f32(norm_sq) * inv_sqrt_d) * max_abs;
                let inv_k = 1.0 / k_scale;

                let mut mse_dot = 0.0f32;
                let mut r_max = 0.0f32;
                for i in 0..dim {
                    let z = y[i] * inv_k;
                    let c = match mode {
                        TurboKvMode::Bits2Qjl1 => {
                            let idx = bounds2.iter().filter(|&&b| z > b).count();
                            LLOYD_MAX_2BIT[idx]
                        }
                        TurboKvMode::Bits3Qjl1 => {
                            let idx = bounds3.iter().filter(|&&b| z > b).count();
                            LLOYD_MAX_3BIT[idx]
                        }
                        TurboKvMode::Bits4Qjl1 => {
                            let idx = bounds4.iter().filter(|&&b| z > b).count();
                            LLOYD_MAX_4BIT[idx]
                        }
                    };
                    mse_dot += rq_rot[i] * c;
                    let r = y[i] - k_scale * c;
                    y[i] = r;
                    r_max = r_max.max(r.abs());
                }
                let inv_rm = 1.0 / r_max;
                let r_sq: f32 = y
                    .iter_mut()
                    .map(|r| {
                        let t = *r * inv_rm;
                        *r = t;
                        t * t
                    })
                    .sum();
                let r_scale = (sqrt_f32(r_sq) * qjl_r_factor) * r_max;
                ref_apply_signs(&mut y, qjl_seed);
                ref_fwht_scalar(&mut y);
                let mut qjl_dot = 0.0f32;
                for i in 0..dim {
                    qjl_dot += if y[i] >= 0.0 { rq_qjl[i] } else { -rq_qjl[i] };
                }

                let ref_mse = k_scale * mse_dot;
                let ref_dot = ref_mse + r_scale * qjl_dot;
                let got_k = f32::from_le_bytes(got_packed[0..4].try_into().unwrap());
                let got_r = f32::from_le_bytes(got_packed[4..8].try_into().unwrap());
                let got_mse = codec.dot_mse_only(&pq, &got_packed).unwrap();
                let got_dot = codec.dot_prepared(&pq, &got_packed).unwrap();

                max_k_rel = max_k_rel.max((got_k - k_scale).abs() / k_scale);
                max_r_rel = max_r_rel.max((got_r - r_scale).abs() / r_scale);
                let mse_tol = (got_mse - ref_mse).abs() / (1.0 + ref_mse.abs());
                let dot_tol = (got_dot - ref_dot).abs() / (1.0 + ref_dot.abs());
                max_mse_err = max_mse_err.max(mse_tol);
                max_dot_err = max_dot_err.max(dot_tol);
            }
            assert!(max_k_rel <= 1e-6, "{mode:?} D={dim} max_k_rel={max_k_rel:e}");
            assert!(max_r_rel <= 1e-6, "{mode:?} D={dim} max_r_rel={max_r_rel:e}");
            assert!(max_mse_err <= 1e-5, "{mode:?} D={dim} max_mse_rel={max_mse_err:e}");
            assert!(max_dot_err <= 1e-5, "{mode:?} D={dim} max_dot_rel={max_dot_err:e}");
        }
    }

    // 3. Also diagnose the Bits2Qjl1 D=128 1000-key bench set (`chk.0` sign-boundary sensitivity).
    let mut brng = Rng::new(0xBEEF_CAFE_0000_0001);
    let dim = 128usize;
    let n_keys = 1000usize;
    let keys: Vec<f32> = (0..n_keys * dim).map(|_| brng.next_normal()).collect();
    let codec = TurboKvCodec::new(dim, TurboKvMode::Bits2Qjl1, seed).unwrap();
    let inv_sqrt_d = 1.0 / sqrt_f32(dim as f32);
    let mut packed = vec![0u8; codec.compressed_bytes()];
    let mut qjl_flips = 0usize;
    let mut min_flip_mag = f32::INFINITY;
    for i in 0..n_keys {
        let k = &keys[i * dim..(i + 1) * dim];
        codec.compress(k, &mut packed).unwrap();
        let mut y = k.to_vec();
        ref_apply_signs(&mut y, seed);
        ref_fwht_scalar(&mut y);
        let mut max_abs = 0.0f32;
        for v in &mut y {
            *v *= inv_sqrt_d;
            max_abs = max_abs.max(v.abs());
        }
        let inv_max = 1.0 / max_abs;
        let norm_sq: f32 = y.iter().map(|&v| (v * inv_max) * (v * inv_max)).sum();
        let k_scale = (sqrt_f32(norm_sq) * inv_sqrt_d) * max_abs;
        let inv_k = 1.0 / k_scale;
        let mut r_max = 0.0f32;
        for j in 0..dim {
            let z = y[j] * inv_k;
            let idx = bounds2.iter().filter(|&&b| z > b).count();
            let r = y[j] - k_scale * LLOYD_MAX_2BIT[idx];
            y[j] = r;
            r_max = r_max.max(r.abs());
        }
        let inv_rm = 1.0 / r_max;
        for r in &mut y {
            *r *= inv_rm;
        }
        ref_apply_signs(&mut y, qjl_seed);
        ref_fwht_scalar(&mut y);
        let qjl_got = &packed[TURBO_KV_HEADER_BYTES + TurboKvMode::Bits2Qjl1.mse_bytes(dim)..];
        for j in 0..dim {
            let want_bit = (y[j] >= 0.0) as u8;
            let got_bit = (qjl_got[j / 8] >> (j % 8)) & 1;
            if want_bit != got_bit {
                qjl_flips += 1;
                min_flip_mag = min_flip_mag.min(y[j].abs());
                assert!(
                    y[j].abs() <= 1e-4,
                    "unexpected QJL sign flip key={i} j={j}: ref_val={:e}",
                    y[j]
                );
            }
        }
    }
    eprintln!("Bits2Qjl1 1000-key QJL boundary flips={qjl_flips} (min|ref|={min_flip_mag:e})");
}

#[test]
fn gemm_q4k_m5_parity_overflow_and_bench() {
    use soma_kernels::quant::{gemm_q4k_batch, gemm_q4k_m5, Q4K_BLOCK_BYTES};

    let mut rng = Rng::new(0x5742_315f_4d35_3031);

    // 1. Parity across rows (including non-multiple-of-4 tails) and batch sizes 0..=7.
    let cols = 512usize;
    let bpr = cols / QK_K;
    let xs_vec: Vec<Vec<f32>> = (0..7)
        .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
        .collect();
    for &rows in &[0usize, 1, 2, 3, 4, 5, 7, 13] {
        let mut weights = Vec::with_capacity(rows * bpr);
        let mut buf = [0.0f32; QK_K];
        for _ in 0..(rows * bpr) {
            for v in &mut buf {
                *v = rng.next_f32() * 1.5;
            }
            weights.push(BlockQ4K::quantize(&buf));
        }

        // Reference: sequential `gemv_q4k`.
        let mut ref_outs = vec![vec![0.0f32; rows]; 7];
        for m in 0..7 {
            gemv_q4k(&weights, rows, cols, &xs_vec[m], &mut ref_outs[m]).unwrap();
        }

        // Direct `gemm_q4k_m5` check.
        let mut m5_outs = vec![vec![0.0f32; rows]; 5];
        let [o0, o1, o2, o3, o4] = m5_outs.as_mut_slice() else {
            unreachable!()
        };
        let mut out_arr: [&mut [f32]; 5] = [o0, o1, o2, o3, o4];
        let x_arr: [&[f32]; 5] = [
            &xs_vec[0], &xs_vec[1], &xs_vec[2], &xs_vec[3], &xs_vec[4],
        ];
        gemm_q4k_m5(&mut out_arr, &weights, &x_arr, rows, cols).unwrap();
        for m in 0..5 {
            for r in 0..rows {
                let err = (m5_outs[m][r] - ref_outs[m][r]).abs();
                let rel = err / (1.0 + ref_outs[m][r].abs());
                assert!(rel <= 1e-5, "gemm_q4k_m5 rows={rows} m={m} r={r}: rel={rel:e} abs={err:e}");
            }
        }

        // Generic `gemm_q4k_batch` check for 0..=7.
        for batch_m in 0..=7 {
            let mut b_outs = vec![vec![0.0f32; rows]; batch_m];
            let mut o_refs: Vec<&mut [f32]> =
                b_outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            let x_refs: Vec<&[f32]> = xs_vec[..batch_m]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            gemm_q4k_batch(&mut o_refs, &weights, &x_refs, rows, cols).unwrap();
            for m in 0..batch_m {
                for r in 0..rows {
                    let err = (b_outs[m][r] - ref_outs[m][r]).abs();
                    let rel = err / (1.0 + ref_outs[m][r].abs());
                    assert!(
                        rel <= 1e-5,
                        "gemm_q4k_batch M={batch_m} rows={rows} m={m} r={r}: rel={rel:e} abs={err:e}"
                    );
                }
            }
        }
    }

    // 2. Overflow safety for `dot_f32_m5`, `dot_f32_4x_m5`, and `gemm_q4k_batch` (`M = 3, 4, 5`).
    let big_x = [1e37f32; QK_K];
    let huge_x = [1e38f32; QK_K];
    let normal_x = [0.5f32; QK_K];
    let tiny_blk = BlockQ4K {
        d: 0x0001,
        dmin: 0x0001,
        scales: [0xFFu8; 12],
        qs: [0xFFu8; 128],
    };
    let zblk = BlockQ4K {
        d: 0,
        dmin: 0,
        scales: [0xFFu8; 12],
        qs: [0xFFu8; 128],
    };
    // Cancellation-overflow block: `w[i] = 2.0` for all 256 elements (`d = 1.0`, `sc = 1`, `q = 2`).
    // With `x[0..32] = +1e38`, `x[32..64] = -1e38`, `x[64..96] = 1.0`, `dot256_acc_v4` overflows
    // its 4-wide lanes (`2e38 + 2e38 = +inf`) while `dot_f32_scaled_safe` pairs `(l, 32 + l)`
    // and recovers the exact finite sum `64.0`.
    let cancel_blk = BlockQ4K {
        d: 0x3C00, // FP16 1.0
        dmin: 0,
        scales: BlockQ4K::pack_scales_mins(&[1u8; 8], &[0u8; 8]),
        qs: [0x22u8; 128],
    };
    let mut cancel_x = [0.0f32; QK_K];
    cancel_x[..32].fill(1e38);
    cancel_x[32..64].fill(-1e38);
    cancel_x[64..96].fill(1.0);

    let mut deq_tiny = [0.0f32; QK_K];
    tiny_blk.dequantize(&mut deq_tiny);
    let ref_big: f32 = deq_tiny.iter().zip(big_x.iter()).map(|(a, b)| a * b).sum();
    let got_m5 = tiny_blk.dot_f32_m5(&big_x, &normal_x, &big_x, &normal_x, &big_x);
    let got_4x = BlockQ4K::dot_f32_4x_m5(
        &tiny_blk, &zblk, &tiny_blk, &zblk, &big_x, &normal_x, &big_x, &normal_x, &big_x,
    );
    for &m in &[0usize, 2, 4] {
        assert!(got_m5[m].is_finite() && (got_m5[m] - ref_big).abs() / ref_big.abs() <= 1e-4);
        assert!(got_4x[0][m].is_finite() && (got_4x[0][m] - ref_big).abs() / ref_big.abs() <= 1e-4);
        assert_eq!(got_4x[1][m], 0.0);
    }

    // Extreme-scale `gemm_q4k_batch` overflow parity for `M = 3`, `M = 4` (`gemm_q4k_m5_partial`),
    // and `M = 5` (`gemm_q4k_m5`) on multi-block rows (cols = 512) matching `dot_f32` / `dot_f32_scaled_safe`.
    let ov_weights = [
        cancel_blk, tiny_blk, // row 0: lane-overflow cancellation + tiny subnormal scale
        tiny_blk, tiny_blk,   // row 1: tiny subnormal scale across both blocks
        zblk, zblk,           // row 2: zero weights against 1e38 (must stay 0.0, not NaN)
    ];
    let ov_rows = 3usize;
    let ov_cols = 2 * QK_K;
    let mut x_ov0 = Vec::with_capacity(ov_cols);
    x_ov0.extend_from_slice(&cancel_x);
    x_ov0.extend_from_slice(&huge_x);
    let mut x_ov1 = Vec::with_capacity(ov_cols);
    x_ov1.extend_from_slice(&cancel_x);
    x_ov1.extend_from_slice(&big_x);
    let mut x_ov2 = Vec::with_capacity(ov_cols);
    x_ov2.extend_from_slice(&cancel_x);
    x_ov2.extend_from_slice(&normal_x);
    let mut x_ov3 = Vec::with_capacity(ov_cols);
    x_ov3.extend_from_slice(&cancel_x);
    x_ov3.extend_from_slice(&huge_x);
    let mut x_ov4 = Vec::with_capacity(ov_cols);
    x_ov4.extend_from_slice(&normal_x);
    x_ov4.extend_from_slice(&huge_x);
    let ov_xs: [&[f32]; 5] = [&x_ov0, &x_ov1, &x_ov2, &x_ov3, &x_ov4];

    // Expected outputs from per-block `BlockQ4K::dot_f32` (uses `dot_f32_scaled_safe` on overflow).
    let mut ov_ref = [[0.0f32; 3]; 5];
    for m in 0..5 {
        let b0: &[f32; QK_K] = ov_xs[m][..QK_K].try_into().unwrap();
        let b1: &[f32; QK_K] = ov_xs[m][QK_K..].try_into().unwrap();
        for r in 0..ov_rows {
            ov_ref[m][r] =
                ov_weights[r * 2].dot_f32(b0) + ov_weights[r * 2 + 1].dot_f32(b1);
            assert!(
                ov_ref[m][r].is_finite(),
                "overflow reference itself must be finite for m={m} r={r}: {}",
                ov_ref[m][r]
            );
        }
        assert_eq!(ov_ref[m][2], 0.0);
    }

    for &batch_m in &[3usize, 4, 5] {
        let mut outs = vec![vec![0.0f32; ov_rows]; batch_m];
        let mut o_refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        gemm_q4k_batch(&mut o_refs, &ov_weights, &ov_xs[..batch_m], ov_rows, ov_cols).unwrap();
        for m in 0..batch_m {
            for r in 0..ov_rows {
                let got = outs[m][r];
                let want = ov_ref[m][r];
                assert!(
                    got.is_finite(),
                    "gemm_q4k_batch M={batch_m} overflowed at m={m} r={r}: got={got} want={want}"
                );
                if want == 0.0 {
                    assert_eq!(got, 0.0, "gemm_q4k_batch M={batch_m} zero row mismatch m={m} r={r}");
                } else {
                    let rel = (got - want).abs() / want.abs();
                    assert!(
                        rel <= 1e-4,
                        "gemm_q4k_batch M={batch_m} m={m} r={r}: got={got:e} want={want:e} rel={rel:e}"
                    );
                }
            }
        }
    }

    // Dimension / alignment rejection.
    let mut dummy_out = vec![vec![0.0f32; 4]; 5];
    let [d0, d1, d2, d3, d4] = dummy_out.as_mut_slice() else {
        unreachable!()
    };
    let mut d_arr: [&mut [f32]; 5] = [d0, d1, d2, d3, d4];
    let x_bad = [&normal_x[..128]; 5];
    assert_eq!(
        gemm_q4k_m5(&mut d_arr, &[], &x_bad, 4, 128),
        Err(KernelError::UnalignedDimension)
    );

    // 3. HOST_PROTOTYPE_ONLY WB1 benchmark: 1024x1024 (0.56 MiB) and 4096x4096 (9.00 MiB).
    let bench_matrix = |rows: usize, cols: usize, reps: usize| -> (f64, f64, f64, f32) {
        let mut mrng = Rng::new(0x5742_3100_0000_0000 ^ (rows as u64));
        let mbpr = cols / QK_K;
        let mut weights = Vec::with_capacity(rows * mbpr);
        let mut buf = [0.0f32; QK_K];
        for _ in 0..(rows * mbpr) {
            for v in &mut buf {
                *v = mrng.next_f32() * 1.25;
            }
            weights.push(BlockQ4K::quantize(&buf));
        }
        let xs_v: Vec<Vec<f32>> = (0..5)
            .map(|_| (0..cols).map(|_| mrng.next_f32()).collect())
            .collect();
        let mut ref_o = vec![vec![0.0f32; rows]; 5];
        let mut got_o = vec![vec![0.0f32; rows]; 5];
        let mut got_1r = vec![vec![0.0f32; rows]; 5];

        // Reference + accuracy check.
        for m in 0..5 {
            gemv_q4k(&weights, rows, cols, &xs_v[m], &mut ref_o[m]).unwrap();
        }
        {
            let [o0, o1, o2, o3, o4] = got_o.as_mut_slice() else {
                unreachable!()
            };
            let mut oa: [&mut [f32]; 5] = [o0, o1, o2, o3, o4];
            let xa: [&[f32]; 5] = [&xs_v[0], &xs_v[1], &xs_v[2], &xs_v[3], &xs_v[4]];
            gemm_q4k_m5(&mut oa, &weights, &xa, rows, cols).unwrap();
        }
        // Also compare 1r×5m (`dot_f32_m5`) against `gemv_q4k` (`dot_f32_4x` SIMD order)
        // and scalar `dot_f32` (relative FP32 reassociation) on first 64 rows.
        let mut max_err_1r = 0.0f32;
        let mut max_err_1r_scalar = 0.0f32;
        for r in 0..rows.min(64) {
            let rb = &weights[r * mbpr..(r + 1) * mbpr];
            let mut a = [0.0f32; 5];
            let mut aref = [0.0f32; 5];
            for b in 0..mbpr {
                let off = b * QK_K;
                let x0: &[f32; QK_K] = xs_v[0][off..off + QK_K].try_into().unwrap();
                let x1: &[f32; QK_K] = xs_v[1][off..off + QK_K].try_into().unwrap();
                let x2: &[f32; QK_K] = xs_v[2][off..off + QK_K].try_into().unwrap();
                let x3: &[f32; QK_K] = xs_v[3][off..off + QK_K].try_into().unwrap();
                let x4: &[f32; QK_K] = xs_v[4][off..off + QK_K].try_into().unwrap();
                let d = rb[b].dot_f32_m5(x0, x1, x2, x3, x4);
                for m in 0..5 {
                    a[m] += d[m];
                }
                aref[0] += rb[b].dot_f32(x0);
                aref[1] += rb[b].dot_f32(x1);
                aref[2] += rb[b].dot_f32(x2);
                aref[3] += rb[b].dot_f32(x3);
                aref[4] += rb[b].dot_f32(x4);
            }
            for m in 0..5 {
                got_1r[m][r] = a[m];
                max_err_1r = max_err_1r.max((a[m] - ref_o[m][r]).abs());
                max_err_1r_scalar = max_err_1r_scalar.max((a[m] - aref[m]).abs());
            }
        }
        // Verify against `f64` exact dequantized dot product (`<= 1e-5` rel) and `gemv_q4k`.
        let mut max_err = 0.0f32;
        let mut max_rel = 0.0f32;
        for m in 0..5 {
            for r in 0..rows {
                let err = (got_o[m][r] - ref_o[m][r]).abs();
                let rel = err / (1.0 + ref_o[m][r].abs());
                max_err = max_err.max(err);
                max_rel = max_rel.max(rel);
            }
        }
        let mut max_f64_err = 0.0f32;
        let mut max_f64_rel = 0.0f32;
        let mut dq = [0.0f32; QK_K];
        for r in 0..rows.min(16) {
            let rb = &weights[r * mbpr..(r + 1) * mbpr];
            for m in 0..5 {
                let mut acc64 = 0.0f64;
                for b in 0..mbpr {
                    rb[b].dequantize(&mut dq);
                    let off = b * QK_K;
                    for i in 0..QK_K {
                        acc64 += (dq[i] as f64) * (xs_v[m][off + i] as f64);
                    }
                }
                let e = (got_o[m][r] - (acc64 as f32)).abs();
                let rel = e / (1.0 + (acc64 as f32).abs());
                max_f64_err = max_f64_err.max(e);
                max_f64_rel = max_f64_rel.max(rel);
            }
        }
        assert!(
            max_f64_rel <= 1e-5,
            "rows={rows} cols={cols} gemm_q4k_m5 vs f64 oracle max_rel={max_f64_rel:e} (max_abs={max_f64_err:e})"
        );
        assert!(
            max_rel <= 5e-5,
            "rows={rows} cols={cols} gemm_q4k_m5 vs gemv max_rel={max_rel:e} (max_abs={max_err:e})"
        );
        assert!(
            max_err_1r <= 1e-4,
            "rows={rows} cols={cols} dot_f32_m5 vs gemv max_err={max_err_1r:e}"
        );
        assert!(
            max_err_1r_scalar <= 1e-4,
            "rows={rows} cols={cols} dot_f32_m5 vs scalar max_err={max_err_1r_scalar:e}"
        );

        let _bench_guard = PERF_BENCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // Steady-state warmup (~10-25ms) so heterogeneous P/E-core promotion and DVFS
        // settle before timed runs begin, preventing unpaired P-core vs E-core skew.
        let warmup_iters = if rows <= 1024 { 8usize } else { 2usize };
        for _ in 0..warmup_iters {
            for m in 0..5 {
                gemv_q4k(
                    black_box(&weights),
                    rows,
                    cols,
                    black_box(&xs_v[m]),
                    black_box(&mut ref_o[m]),
                )
                .unwrap();
            }
            let [o0, o1, o2, o3, o4] = got_o.as_mut_slice() else {
                unreachable!()
            };
            let mut oa: [&mut [f32]; 5] = [o0, o1, o2, o3, o4];
            let xa: [&[f32]; 5] = [&xs_v[0], &xs_v[1], &xs_v[2], &xs_v[3], &xs_v[4]];
            gemm_q4k_m5(&mut oa, black_box(&weights), black_box(&xa), rows, cols).unwrap();
        }

        const RUNS: usize = 9;
        let mut base_ms = [0.0f64; RUNS];
        let mut m5_ms = [0.0f64; RUNS];
        let mut paired_ratios = [0.0f64; RUNS];
        for run in 0..RUNS {
            let measure_base = |ref_o: &mut [Vec<f32>]| {
                let t0 = Instant::now();
                for _ in 0..reps {
                    for m in 0..5 {
                        gemv_q4k(
                            black_box(&weights),
                            rows,
                            cols,
                            black_box(&xs_v[m]),
                            black_box(&mut ref_o[m]),
                        )
                        .unwrap();
                    }
                }
                t0.elapsed().as_secs_f64() * 1e3 / (reps as f64)
            };
            let measure_m5 = |got_o: &mut [Vec<f32>]| {
                let t1 = Instant::now();
                for _ in 0..reps {
                    let [o0, o1, o2, o3, o4] = got_o else {
                        unreachable!()
                    };
                    let mut oa: [&mut [f32]; 5] = [o0, o1, o2, o3, o4];
                    let xa: [&[f32]; 5] = [&xs_v[0], &xs_v[1], &xs_v[2], &xs_v[3], &xs_v[4]];
                    gemm_q4k_m5(&mut oa, black_box(&weights), black_box(&xa), rows, cols).unwrap();
                }
                t1.elapsed().as_secs_f64() * 1e3 / (reps as f64)
            };
            // Alternate order across runs to cancel cache-state and boost-decay bias.
            if run % 2 == 0 {
                base_ms[run] = measure_base(&mut ref_o);
                m5_ms[run] = measure_m5(&mut got_o);
            } else {
                m5_ms[run] = measure_m5(&mut got_o);
                base_ms[run] = measure_base(&mut ref_o);
            }
            paired_ratios[run] = base_ms[run] / m5_ms[run];
        }
        base_ms.sort_by(|a, b| a.total_cmp(b));
        m5_ms.sort_by(|a, b| a.total_cmp(b));
        paired_ratios.sort_by(|a, b| a.total_cmp(b));
        let weight_mib = (weights.len() * Q4K_BLOCK_BYTES) as f64 / (1024.0 * 1024.0);
        let (base_min, base_med, base_max) = (base_ms[0], base_ms[RUNS / 2], base_ms[RUNS - 1]);
        let (m5_min, m5_med, m5_max) = (m5_ms[0], m5_ms[RUNS / 2], m5_ms[RUNS - 1]);
        let best_ratio = base_min / m5_min;
        let median_ratio = base_med / m5_med;
        let paired_med = paired_ratios[RUNS / 2];
        eprintln!(
            "BENCH WB1 gemm_q4k_m5 (HOST_PROTOTYPE_ONLY) {rows}x{cols} ({weight_mib:.2} MiB): 5xgemv min/med/max={base_min:.4}/{base_med:.4}/{base_max:.4}ms | gemm_m5 min/med/max={m5_min:.4}/{m5_med:.4}/{m5_max:.4}ms | best_ratio={best_ratio:.2}x median_ratio={median_ratio:.2}x paired_med={paired_med:.2}x | vs_f64_rel={max_f64_rel:.2e} vs_f64_abs={max_f64_err:.2e} vs_gemv_abs={max_err:.2e} vs_gemv_rel={max_rel:.2e} (1r_err={max_err_1r:.2e})",
        );
        (weight_mib, best_ratio, median_ratio, max_f64_rel)
    };

    let (_, best1024, med1024, err1024) = bench_matrix(1024, 1024, 5);
    let (_, best4096, med4096, err4096) = bench_matrix(4096, 4096, 1);
    assert!(err1024 <= 1e-5 && err4096 <= 1e-5);
    assert!(
        best1024 >= 1.85 && med1024 >= 1.50,
        "expected gemm_q4k_m5 speedup on 1024x1024: best_ratio >= 1.85x and median >= 1.50x, got best={best1024:.2}x median={med1024:.2}x"
    );
    assert!(
        best4096 >= 1.85 && med4096 >= 1.50,
        "expected gemm_q4k_m5 speedup on 4096x4096: best_ratio >= 1.85x and median >= 1.50x, got best={best4096:.2}x median={med4096:.2}x"
    );
}
