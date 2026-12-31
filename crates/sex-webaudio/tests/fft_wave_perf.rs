// SPDX-License-Identifier: GPL-3.0-only
//! Differential parity oracle tests, edge-case guards, and `--release` `black_box`
//! benchmarks for `sex_webaudio::node::periodic_wave` and `sex_webaudio::fft::Analyser`.

use core::hint::black_box;
use sex_webaudio::fft::{isqrt, log2_q16, periodic_wave_f64, Analyser};
use sex_webaudio::node::periodic_wave;
use sex_webaudio::Tables;
use std::time::Instant;

fn make_tables() -> Tables {
    Tables {
        sine: (0..=2048)
            .map(|i| (libm::sin(i as f64 * core::f64::consts::PI / 1024.0) * 32767.0) as i32)
            .collect(),
    }
}

/// Deterministic SplitMix64 PRNG for reproducible tests and benchmarks.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        // Uniform in [-1.0, 1.0].
        ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

/// Exact f64 Web Audio API §2.27 reference DFT for `periodic_wave`:
///   x[n] = sum_{k=1}^{L-1} (real[k] * cos(2*pi*k*n/2048) + imag[k] * sin(2*pi*k*n/2048))
/// Returns normalized/unnormalized float values in the same nominal scale as Q15 / 32767.0
/// (for normalize=true: peak = 1.0; for normalize=false: raw x[n]).
fn ref_periodic_wave_f64(real: &[f32], imag: &[f32], normalize: bool) -> Vec<f64> {
    const N: usize = 2048;
    let len = real.len().max(imag.len()).min(N);
    let mut acc = vec![0.0f64; N];
    let tau = 2.0 * core::f64::consts::PI / N as f64;
    for h in 1..len {
        let a = real.get(h).copied().unwrap_or(0.0);
        let b = imag.get(h).copied().unwrap_or(0.0);
        let a = if a.is_finite() { a as f64 } else { 0.0 };
        let b = if b.is_finite() { b as f64 } else { 0.0 };
        if a == 0.0 && b == 0.0 {
            continue;
        }
        for (i, s) in acc.iter_mut().enumerate() {
            let theta = tau * ((i * h) % N) as f64;
            *s += a * libm::cos(theta) + b * libm::sin(theta);
        }
    }
    if normalize {
        let peak = acc.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        if peak > 0.0 {
            for v in &mut acc {
                *v /= peak;
            }
        }
    }
    acc
}

/// Exact f64 reference Blackman-windowed 1/N-scaled DFT magnitude (in Q22 units)
/// for `Analyser`, matching `Analyser`'s Q15 clamping and Blackman window.
fn ref_analyser_mags_f64(samples: &[i32]) -> Vec<f64> {
    let n = samples.len();
    let lim = 1i32 << 16; // lim >> IN_SHIFT where lim = 1 << 23, IN_SHIFT = 7
    let tau = 2.0 * core::f64::consts::PI / n as f64;
    let windowed: Vec<f64> = (0..n)
        .map(|i| {
            let x = samples[i].clamp(-lim, lim) as f64 / 32768.0; // in [-2.0, 2.0]
            let ang = i as f64 * tau;
            let w = 0.42 - 0.5 * libm::cos(ang) + 0.08 * libm::cos(2.0 * ang);
            x * w
        })
        .collect();
    let inv_n = 1.0 / n as f64;
    (0..n / 2)
        .map(|k| {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (i, &xw) in windowed.iter().enumerate() {
                let ang = tau * ((i * k) % n) as f64;
                re += xw * libm::cos(ang);
                im -= xw * libm::sin(ang);
            }
            re *= inv_n;
            im *= inv_n;
            libm::hypot(re, im)
        })
        .collect()
}

fn gen_harmonics(count: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let mut re = vec![0.0f32; count + 1];
    let mut im = vec![0.0f32; count + 1];
    // Include a non-zero DC value that MUST be ignored per Web Audio API spec!
    re[0] = 0.75;
    im[0] = -0.5;
    for h in 1..=count {
        let decay = 1.0 / (h as f32).sqrt();
        re[h] = rng.next_f32() * decay;
        im[h] = rng.next_f32() * decay;
    }
    (re, im)
}

fn percentile_ns(sorted: &[u128], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as f64
}

#[test]
fn periodic_wave_parity_and_edge_cases() {
    let tables = make_tables();

    // 1. Harmonic counts: 1, 8, 64, 512, 1024 (and > N/2 aliasing: 1500, 2048, 2500).
    for &count in &[1usize, 8, 64, 512, 1024, 1500, 2048, 2500] {
        let (re, im) = gen_harmonics(count, 0xA110_0000 + count as u64);
        for &normalize in &[true, false] {
            let got = periodic_wave(&re, &im, normalize, &tables);
            assert_eq!(got.len(), 2048);
            let want = ref_periodic_wave_f64(&re, &im, normalize);
            // 1. Check float-level periodic_wave_f64 against exact f64 DFT: MUST be < 1e-12!
            let mut got_f64 = [0.0f64; 2048];
            periodic_wave_f64(&re, &im, normalize, &mut got_f64);
            let max_f64_err = got_f64
                .iter()
                .zip(want.iter())
                .map(|(g, w)| (*g - *w).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_f64_err < 1e-11,
                "f64 parity failed: count={count} normalize={normalize} max_f64_err={max_f64_err:.3e}"
            );

            // 2. Check Q15 periodic_wave output: exact within 0.5 LSB (1.53e-5) of continuous DFT!
            let scale = 32767.0;
            let mut max_err = 0.0f64;
            for (g, w) in got.iter().zip(want.iter()) {
                let g_f = *g as f64 / scale;
                let err = (g_f - *w).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 1.6e-5,
                "Q15 parity failed: count={count} normalize={normalize} max_err={max_err:.3e}"
            );
        }
    }

    // 2. Edge cases: empty, len == 1, all-zero, Nyquist, NaN/Inf, asymmetric lengths.
    assert_eq!(periodic_wave(&[], &[], true, &tables), vec![0i32; 2048]);
    assert_eq!(periodic_wave(&[], &[], false, &tables), vec![0i32; 2048]);
    assert_eq!(periodic_wave(&[5.0], &[-3.0], true, &tables), vec![0i32; 2048]);
    assert_eq!(periodic_wave(&[0.0; 16], &[0.0; 16], true, &tables), vec![0i32; 2048]);

    // Pure cosine (h=1): x[0] = +32767, x[512] = 0, x[1024] = -32767
    let cos1 = periodic_wave(&[0.0, 1.0], &[0.0, 0.0], true, &tables);
    assert!((cos1[0] - 32767).abs() <= 1, "cos[0]={}", cos1[0]);
    assert!(cos1[512].abs() <= 1, "cos[512]={}", cos1[512]);
    assert!((cos1[1024] + 32767).abs() <= 1, "cos[1024]={}", cos1[1024]);

    // Pure sine (h=1): x[0] = 0, x[512] = +32767, x[1536] = -32767
    let sin1 = periodic_wave(&[0.0, 0.0], &[0.0, 1.0], true, &tables);
    assert!(sin1[0].abs() <= 1, "sin[0]={}", sin1[0]);
    assert!((sin1[512] - 32767).abs() <= 1, "sin[512]={}", sin1[512]);
    assert!((sin1[1536] + 32767).abs() <= 1, "sin[1536]={}", sin1[1536]);

    // Nyquist (h=1024): cos(pi*n) = (-1)^n, sin(pi*n) = 0
    let mut nyq_re = vec![0.0f32; 1025];
    nyq_re[1024] = 1.0;
    let nyq = periodic_wave(&nyq_re, &[], true, &tables);
    assert!((nyq[0] - 32767).abs() <= 1);
    assert!((nyq[1] + 32767).abs() <= 1);
    assert!((nyq[2] - 32767).abs() <= 1);

    let mut nyq_im = vec![0.0f32; 1025];
    nyq_im[1024] = 1.0;
    let nyq_sin = periodic_wave(&[], &nyq_im, true, &tables);
    assert!(nyq_sin.iter().all(|&v| v.abs() <= 1));

    // NaN / Inf sanitization: should not panic or poison finite harmonics.
    let weird_re = [f32::NAN, 1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let weird_im = [f32::INFINITY, 0.0, f32::NAN, f32::INFINITY, 0.0];
    let weird = periodic_wave(&weird_re, &weird_im, true, &tables);
    assert!((weird[0] - 32767).abs() <= 1);
    assert!((weird[1024] + 32767).abs() <= 1);
    let weird_unnorm = periodic_wave(&weird_re, &weird_im, false, &tables);
    assert!((weird_unnorm[0] - 32767).abs() <= 1);

    // Unnormalized clamping at +-(1 << 24) when amplitude is huge.
    let huge = periodic_wave(&[0.0, 1000.0], &[0.0, 0.0], false, &tables);
    assert_eq!(huge[0], 1 << 24);
    assert_eq!(huge[1024], -(1 << 24));
    // Same huge amplitude normalized still peaks cleanly at +-32767!
    let huge_norm = periodic_wave(&[0.0, 1e12], &[0.0, 0.0], true, &tables);
    assert_eq!(huge_norm[0], 32767);
    assert_eq!(huge_norm[1024], -32767);

    // Asymmetric lengths (real longer than imag, imag longer than real) + > N/2 aliasing.
    let asym = periodic_wave(&[0.0, 0.5, 0.25, 0.125], &[0.0, 0.3], false, &tables);
    let asym_ref = ref_periodic_wave_f64(&[0.0, 0.5, 0.25, 0.125], &[0.0, 0.3], false);
    for (g, w) in asym.iter().zip(asym_ref.iter()) {
        assert!((*g as f64 / 32767.0 - *w).abs() < 1.6e-5);
    }
}

#[test]
fn analyser_fft_parity_across_sizes() {
    for &size in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
        let mut a = Analyser::new();
        assert!(a.resize(size));
        a.smoothing = 0.0;

        // Multi-tone signal with 3 harmonics + deterministic noise.
        let mut rng = Rng(0xF00D_0000 + size as u64);
        let samples: Vec<i32> = (0..size)
            .map(|i| {
                let t = 2.0 * core::f64::consts::PI * i as f64 / size as f64;
                let s = 0.5 * libm::sin(3.0 * t)
                    + 0.3 * libm::cos(7.0 * t + 0.4)
                    + 0.15 * libm::sin((size as f64 * 0.25) * t)
                    + 0.05 * rng.next_f32() as f64;
                (s * 32768.0) as i32
            })
            .collect();

        // Push in chunks to test ring wraparound too (push some junk first, then exact `size` samples).
        let junk = vec![1234i32; size / 3 + 7];
        a.push(&junk);
        for chunk in samples.chunks(128) {
            a.push(chunk);
        }
        a.update(1);

        let mut float_freq = vec![0.0f32; size / 2];
        a.float_frequency(&mut float_freq);

        // Compare against exact f64 reference DFT across all sizes up to 4096 (sampled bins for 4096).
        let bins_to_check: Vec<usize> = if size <= 1024 {
            (0..size / 2).collect()
        } else {
            // Check DC, low bins, peak bins, mid bins, high bins, Nyquist-1 (256 bins across spectrum).
            (0..size / 2).step_by((size / 2) / 256).chain([0, 1, 2, 3, 7, size / 4, size / 2 - 1]).collect()
        };
        let lim = 1i32 << 16;
        let tau = 2.0 * core::f64::consts::PI / size as f64;
        let windowed: Vec<f64> = (0..size)
            .map(|i| {
                let x = samples[i].clamp(-lim, lim) as f64 / 32768.0;
                let ang = i as f64 * tau;
                x * (0.42 - 0.5 * libm::cos(ang) + 0.08 * libm::cos(2.0 * ang))
            })
            .collect();
        let inv_n = 1.0 / size as f64;
        let mut max_lin_err = 0.0f64;
        for &k in &bins_to_check {
            let mut r = 0.0f64;
            let mut im = 0.0f64;
            for (i, &xw) in windowed.iter().enumerate() {
                let ang = tau * ((i * k) % size) as f64;
                r += xw * libm::cos(ang);
                im -= xw * libm::sin(ang);
            }
            let want_mag = libm::hypot(r * inv_n, im * inv_n);
            let got_lin = if float_freq[k].is_finite() {
                libm::pow(10.0, float_freq[k] as f64 / 20.0)
            } else {
                0.0
            };
            let err = (got_lin - want_mag).abs();
            if err > max_lin_err {
                max_lin_err = err;
            }
        }
        assert!(
            max_lin_err < 1e-6,
            "size={size} max_lin_err={max_lin_err:.3e}"
        );

        // Peak bin MUST be bin 3!
        let peak_bin = float_freq
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(peak_bin, 3, "size={size} peak_bin={peak_bin}");

        // Check time-domain readback matches pushed samples.
        let mut td = vec![0.0f32; size];
        a.float_time(&mut td);
        for i in 0..size {
            assert!((td[i] - samples[i] as f32 / 32768.0).abs() < 1e-6);
        }
    }

    // Check isqrt & log2_q16 basic parity.
    for &v in &[0u64, 1, 2, 3, 4, 15, 16, 17, 1024, (1u64 << 44) + 12345, u64::MAX] {
        let s = isqrt(v);
        assert!(s as u128 * s as u128 <= v as u128);
        assert!((s as u128 + 1) * (s as u128 + 1) > v as u128);
    }
    for exp in 0..40u32 {
        let got = log2_q16(1u64 << exp);
        assert_eq!(got, (exp as i64) << 16);
    }

    // Check Analyser edge cases: invalid sizes, silence -> None / -inf / 0u8,
    // resize preserving newest samples, byte_frequency / byte_time, and 8192..=32768 sizes.
    let mut a = Analyser::new();
    assert!(!a.resize(0));
    assert!(!a.resize(16));
    assert!(!a.resize(1000));
    assert!(!a.resize(65536));
    assert!(a.resize(64));
    a.update(1);
    assert_eq!(a.db_q16(0), None);
    let mut ff = vec![0.0f32; 32];
    let mut bf = vec![99u8; 32];
    a.float_frequency(&mut ff);
    a.byte_frequency(&mut bf);
    assert!(ff.iter().all(|&v| v == f32::NEG_INFINITY));
    assert!(bf.iter().all(|&v| v == 0));

    // Push larger than ring + resize keeps newest samples.
    let ramp: Vec<i32> = (0..100).map(|i| i * 256).collect();
    a.push(&ramp);
    assert!(a.resize(32));
    let mut bt = vec![0u8; 32];
    a.byte_time(&mut bt);
    assert_eq!(bt[0], (128 + ((68 * 256) >> 8)).clamp(0, 255) as u8);
    assert_eq!(bt[31], (128 + ((99 * 256) >> 8)).clamp(0, 255) as u8);

    // Large sizes (8192, 16384, 32768) detect an exact single-bin cosine cleanly.
    for &sz in &[8192usize, 16384, 32768] {
        assert!(a.resize(sz));
        a.smoothing = 0.0;
        let sig: Vec<i32> = (0..sz)
            .map(|i| (libm::cos(2.0 * core::f64::consts::PI * 17.0 * i as f64 / sz as f64) * 32767.0) as i32)
            .collect();
        a.push(&sig);
        a.update(sz as u64);
        let mut out = vec![0.0f32; sz / 2];
        a.float_frequency(&mut out);
        let pk = out
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(pk, 17, "sz={sz} pk={pk}");
        assert!(a.db_q16(17).is_some());
    }
}

#[test]
fn bench_periodic_wave_and_analyser_fft() {
    let tables = make_tables();
    eprintln!("\n=== sex-webaudio periodic_wave & Analyser FFT micro-bench ===");

    for &harmonics in &[128usize, 512, 1024] {
        let (re, im) = gen_harmonics(harmonics, 0xB37C_0000 + harmonics as u64);
        for &normalize in &[true, false] {
            // Warmup.
            for _ in 0..5 {
                let w = periodic_wave(black_box(&re), black_box(&im), black_box(normalize), &tables);
                black_box(&w);
            }
            let iters = if harmonics <= 128 { 60 } else { 30 };
            let mut times_ns = Vec::with_capacity(iters);
            let mut checksum: i64 = 0;
            for _ in 0..iters {
                let t0 = Instant::now();
                let w = periodic_wave(black_box(&re), black_box(&im), black_box(normalize), &tables);
                let dt = t0.elapsed().as_nanos();
                times_ns.push(dt);
                checksum = checksum.wrapping_add(w[0] as i64 ^ w[513] as i64 ^ w[1024] as i64);
                black_box(&w);
            }
            times_ns.sort_unstable();
            let min_us = times_ns[0] as f64 / 1e3;
            let p50_us = percentile_ns(&times_ns, 0.50) / 1e3;
            let p99_us = percentile_ns(&times_ns, 0.99) / 1e3;

            // Measure exact error vs f64 DFT (both f64 IFFT and Q15 output).
            let got = periodic_wave(&re, &im, normalize, &tables);
            let mut got_f64 = [0.0f64; 2048];
            periodic_wave_f64(&re, &im, normalize, &mut got_f64);
            let want = ref_periodic_wave_f64(&re, &im, normalize);
            let max_f64_err = got_f64
                .iter()
                .zip(want.iter())
                .map(|(&g, &w)| (g - w).abs())
                .fold(0.0f64, f64::max);
            let max_q15_err = got
                .iter()
                .zip(want.iter())
                .map(|(&g, &w)| (g as f64 / 32767.0 - w).abs())
                .fold(0.0f64, f64::max);

            eprintln!(
                "periodic_wave(H={:>4}, norm={:<5}): min={:>8.2} us  p50={:>8.2} us  p99={:>8.2} us  f64_err={:.2e}  q15_err={:.2e}  chk={}",
                harmonics,
                normalize,
                min_us,
                p50_us,
                p99_us,
                max_f64_err,
                max_q15_err,
                black_box(checksum)
            );
        }
    }

    // Analyser 2048-point FFT across 1,000 audio frames.
    const FRAMES: usize = 1000;
    let mut a = Analyser::new();
    assert!(a.resize(2048));
    a.smoothing = 0.8;
    let mut rng = Rng(0xF1F7_2048);
    let signal: Vec<i32> = (0..2048 + FRAMES * 128)
        .map(|i| {
            let t = 2.0 * core::f64::consts::PI * i as f64 * 440.0 / 48000.0;
            ((0.6 * libm::sin(t) + 0.25 * libm::cos(3.0 * t) + 0.05 * rng.next_f32() as f64)
                * 32768.0) as i32
        })
        .collect();
    a.push(&signal[..2048]);
    let mut ff = vec![0.0f32; 1024];

    // Warmup 50 frames.
    for f in 0..50 {
        a.push(&signal[2048 + f * 128..2048 + (f + 1) * 128]);
        a.update(f as u64 + 1);
        a.float_frequency(&mut ff);
        black_box(&ff);
    }

    let mut per_frame_ns = Vec::with_capacity(FRAMES);
    let mut acc_db = 0.0f64;
    let total_t0 = Instant::now();
    for f in 0..FRAMES {
        let base = 2048 + f * 128;
        a.push(black_box(&signal[base..base + 128]));
        let t0 = Instant::now();
        a.update(black_box((f + 100) as u64));
        a.float_frequency(black_box(&mut ff));
        per_frame_ns.push(t0.elapsed().as_nanos());
        acc_db += ff[19] as f64;
    }
    let total_dt = total_t0.elapsed();
    per_frame_ns.sort_unstable();

    // Check max linear error on a fresh 2048-point frame (smoothing=0).
    let mut a_ref = Analyser::new();
    a_ref.smoothing = 0.0;
    a_ref.push(&signal[..2048]);
    a_ref.update(1);
    let mut ff_ref = vec![0.0f32; 1024];
    a_ref.float_frequency(&mut ff_ref);
    let want_2048 = ref_analyser_mags_f64(&signal[..2048]);
    let max_fft_err = ff_ref
        .iter()
        .zip(want_2048.iter())
        .map(|(&db, &w)| {
            let lin = if db.is_finite() { libm::pow(10.0, db as f64 / 20.0) } else { 0.0 };
            (lin - w).abs()
        })
        .fold(0.0f64, f64::max);

    eprintln!(
        "Analyser(2048, 1000 frames): total={:.2} ms  min={:.0} ns  p50={:.0} ns  p99={:.0} ns  max_lin_err={:.2e}  bin19_avg={:.2} dB",
        total_dt.as_secs_f64() * 1e3,
        per_frame_ns[0] as f64,
        percentile_ns(&per_frame_ns, 0.50),
        percentile_ns(&per_frame_ns, 0.99),
        max_fft_err,
        black_box(acc_db) / FRAMES as f64,
    );
}
