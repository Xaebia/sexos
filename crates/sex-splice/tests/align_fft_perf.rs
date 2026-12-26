// SPDX-License-Identifier: GPL-3.0-only
//! Exact parity (`0 µs` lag diff, `0 ppb` score diff) and `--release` performance
//! verification for the FFT-accelerated `sync_offset_by_envelope` implementation in
//! `sex-splice`.

use sex_splice::align::{sync_offset_by_envelope, LevelEnvelope};
use sex_splice::{Micros, Range};
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Reference Brute-Force Oracle (exact original O(N * L) algorithm + score)
// ============================================================================

fn ref_resample_rms(env: &LevelEnvelope, step_us: Micros) -> Vec<u16> {
    if env.bucket_us == step_us || env.rms.is_empty() || step_us <= 0 {
        return env.rms.clone();
    }
    let total_us = (env.rms.len() as Micros).saturating_mul(env.bucket_us);
    let count = ((total_us + step_us - 1) / step_us) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let r = Range::new(i as Micros * step_us, (i as Micros + 1) * step_us);
        out.push(env.mean_rms_in(r));
    }
    out
}

/// Exact original brute-force `sync_offset_by_envelope`, returning `(best_lag_us, best_score_ppb)`.
fn reference_sync_with_score(
    reference: &LevelEnvelope,
    target: &LevelEnvelope,
    max_lag_us: Micros,
) -> (Micros, i128) {
    if reference.rms.len() < 2
        || target.rms.len() < 2
        || reference.bucket_us <= 0
        || target.bucket_us <= 0
    {
        return (0, i128::MIN);
    }

    let step_us = reference.bucket_us.min(target.bucket_us);
    let ref_cow;
    let tgt_cow;
    let ref_rms: &[u16] = if reference.bucket_us == step_us {
        &reference.rms
    } else {
        ref_cow = ref_resample_rms(reference, step_us);
        &ref_cow
    };
    let tgt_rms: &[u16] = if target.bucket_us == step_us {
        &target.rms
    } else {
        tgt_cow = ref_resample_rms(target, step_us);
        &tgt_cow
    };

    if ref_rms.len() < 2 || tgt_rms.len() < 2 {
        return (0, i128::MIN);
    }

    let ref_sum: i64 = ref_rms.iter().map(|&v| (v as i64) * 4).sum();
    let tgt_sum: i64 = tgt_rms.iter().map(|&v| (v as i64) * 4).sum();
    let ref_mean = ref_sum / ref_rms.len() as i64;
    let tgt_mean = tgt_sum / tgt_rms.len() as i64;

    let ref_centered: Vec<i64> = ref_rms.iter().map(|&v| (v as i64) * 4 - ref_mean).collect();
    let tgt_centered: Vec<i64> = tgt_rms.iter().map(|&v| (v as i64) * 4 - tgt_mean).collect();

    let max_lag_steps = (max_lag_us.max(0) / step_us) as isize;
    let ref_len = ref_centered.len() as isize;
    let tgt_len = tgt_centered.len() as isize;
    let min_overlap = (ref_centered.len().min(tgt_centered.len()) / 4).max(2);

    let mut best_lag: isize = 0;
    let mut best_score: i128 = i128::MIN;

    for lag in -max_lag_steps..=max_lag_steps {
        let j_start = (-lag).max(0) as usize;
        let j_end = (ref_len - lag).min(tgt_len).max(0) as usize;
        if j_end <= j_start || (j_end - j_start) < min_overlap {
            continue;
        }

        let i_start = (j_start as isize + lag) as usize;
        let overlap = j_end - j_start;
        let r_slice = &ref_centered[i_start..i_start + overlap];
        let t_slice = &tgt_centered[j_start..j_end];

        let mut dot: i128 = 0;
        let mut norm_r: u128 = 0;
        let mut norm_t: u128 = 0;
        for k in 0..overlap {
            let rv = r_slice[k];
            let tv = t_slice[k];
            dot += rv as i128 * tv as i128;
            norm_r += (rv * rv) as u128;
            norm_t += (tv * tv) as u128;
        }

        let denom = (norm_r * norm_t).isqrt();
        if denom == 0 {
            continue;
        }

        let score = (dot * 1_000_000_000i128) / denom as i128;
        if score > best_score || (score == best_score && lag.abs() < best_lag.abs()) {
            best_score = score;
            best_lag = lag;
        }
    }

    (best_lag as Micros * step_us, best_score)
}

/// Evaluates the exact fixed-point correlation score (ppb) at a specific `lag_us`.
fn exact_score_at_lag(
    reference: &LevelEnvelope,
    target: &LevelEnvelope,
    lag_us: Micros,
) -> i128 {
    if reference.rms.len() < 2
        || target.rms.len() < 2
        || reference.bucket_us <= 0
        || target.bucket_us <= 0
    {
        return i128::MIN;
    }
    let step_us = reference.bucket_us.min(target.bucket_us);
    let ref_cow;
    let tgt_cow;
    let ref_rms: &[u16] = if reference.bucket_us == step_us {
        &reference.rms
    } else {
        ref_cow = ref_resample_rms(reference, step_us);
        &ref_cow
    };
    let tgt_rms: &[u16] = if target.bucket_us == step_us {
        &target.rms
    } else {
        tgt_cow = ref_resample_rms(target, step_us);
        &tgt_cow
    };
    if ref_rms.len() < 2 || tgt_rms.len() < 2 {
        return i128::MIN;
    }

    let ref_sum: i64 = ref_rms.iter().map(|&v| (v as i64) * 4).sum();
    let tgt_sum: i64 = tgt_rms.iter().map(|&v| (v as i64) * 4).sum();
    let ref_mean = ref_sum / ref_rms.len() as i64;
    let tgt_mean = tgt_sum / tgt_rms.len() as i64;

    let ref_centered: Vec<i64> = ref_rms.iter().map(|&v| (v as i64) * 4 - ref_mean).collect();
    let tgt_centered: Vec<i64> = tgt_rms.iter().map(|&v| (v as i64) * 4 - tgt_mean).collect();

    let lag = (lag_us / step_us) as isize;
    let ref_len = ref_centered.len() as isize;
    let tgt_len = tgt_centered.len() as isize;
    let min_overlap = (ref_centered.len().min(tgt_centered.len()) / 4).max(2);

    let j_start = (-lag).max(0) as usize;
    let j_end = (ref_len - lag).min(tgt_len).max(0) as usize;
    if j_end <= j_start || (j_end - j_start) < min_overlap {
        return i128::MIN;
    }
    let i_start = (j_start as isize + lag) as usize;
    let overlap = j_end - j_start;
    let mut dot: i128 = 0;
    let mut norm_r: u128 = 0;
    let mut norm_t: u128 = 0;
    for k in 0..overlap {
        let rv = ref_centered[i_start + k];
        let tv = tgt_centered[j_start + k];
        dot += rv as i128 * tv as i128;
        norm_r += (rv * rv) as u128;
        norm_t += (tv * tv) as u128;
    }
    let denom = (norm_r * norm_t).isqrt();
    if denom == 0 {
        return i128::MIN;
    }
    (dot * 1_000_000_000i128) / denom as i128
}

fn assert_exact_parity(
    label: &str,
    reference: &LevelEnvelope,
    target: &LevelEnvelope,
    max_lag_us: Micros,
) {
    let (want_lag, want_score) = reference_sync_with_score(reference, target, max_lag_us);
    let got_lag = sync_offset_by_envelope(reference, target, max_lag_us);
    assert_eq!(
        got_lag, want_lag,
        "[{label}] lag mismatch: got={got_lag} µs, want={want_lag} µs (diff={} µs)",
        got_lag - want_lag
    );
    if want_score != i128::MIN {
        let got_score = exact_score_at_lag(reference, target, got_lag);
        assert_eq!(
            got_score, want_score,
            "[{label}] score mismatch: got={got_score} ppb, want={want_score} ppb"
        );
    }
}

// ============================================================================
// Deterministic Signal Generators
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_range(&mut self, max_excl: u64) -> u64 {
        self.next_u64() % max_excl.max(1)
    }
}

fn env_from_rms(rms: Vec<u16>, bucket_us: Micros) -> LevelEnvelope {
    LevelEnvelope {
        bucket_us,
        peak: rms.clone(),
        rms,
    }
}

/// Generates a realistic speech-cadence RMS envelope (voiced syllables + pauses + room tone).
fn gen_speech_rms(len: usize, seed: u64) -> Vec<u16> {
    let mut rng = XorShift64::new(seed);
    let mut rms = vec![0u16; len];
    let mut i = 0;
    while i < len {
        let is_speech = rng.next_range(100) < 62;
        let run = if is_speech {
            (8 + rng.next_range(55)) as usize
        } else {
            (5 + rng.next_range(40)) as usize
        };
        let end = (i + run).min(len);
        if is_speech {
            let base = (900 + rng.next_range(7000)) as i32;
            for (k, slot) in rms[i..end].iter_mut().enumerate() {
                let jitter = (rng.next_range(900) as i32) - 450;
                let contour = if k < 2 || i + k + 2 >= end {
                    base / 2
                } else {
                    base
                };
                *slot = (contour + jitter).clamp(60, 32768) as u16;
            }
        } else {
            for slot in &mut rms[i..end] {
                *slot = (35 + rng.next_range(55)) as u16;
            }
        }
        i = end;
    }
    rms
}

/// Shifts a base RMS track by `true_lag` buckets (`t_ref = t_tgt + true_lag`), applies gain
/// scaling and additive noise to simulate an independent secondary microphone.
fn derive_shifted_target(
    ref_rms: &[u16],
    tgt_len: usize,
    true_lag: isize,
    gain_num: i64,
    gain_den: i64,
    noise_amp: i64,
    seed: u64,
) -> Vec<u16> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(tgt_len);
    for j in 0..tgt_len {
        let ri = j as isize + true_lag;
        let base = if ri >= 0 && (ri as usize) < ref_rms.len() {
            (ref_rms[ri as usize] as i64 * gain_num) / gain_den
        } else {
            (40 + rng.next_range(120)) as i64
        };
        let n = if noise_amp > 0 {
            (rng.next_range((noise_amp * 2 + 1) as u64) as i64) - noise_amp
        } else {
            0
        };
        out.push((base + n).clamp(0, 32768) as u16);
    }
    out
}

// ============================================================================
// 1. Exact 0 µs / 0 ppb Parity Suite across All Edge & Adversarial Regimes
// ============================================================================

#[test]
fn parity_random_speech_and_chirp_envelopes() {
    let bucket_us = 10_000;

    // 1a. Pure random signals across positive, zero, and negative lags.
    for &(seed, lag) in &[(0x101, 137isize), (0x202, -189), (0x303, 0), (0x404, 249)] {
        let mut rng = XorShift64::new(seed);
        let r_rms: Vec<u16> = (0..1200).map(|_| rng.next_range(32769) as u16).collect();
        let t_rms = derive_shifted_target(&r_rms, 1200, lag, 7, 10, 400, seed ^ 0x9999);
        let env_r = env_from_rms(r_rms, bucket_us);
        let env_t = env_from_rms(t_rms, bucket_us);
        assert_exact_parity(&format!("random lag={lag}"), &env_r, &env_t, 3_000_000);
        assert_eq!(sync_offset_by_envelope(&env_r, &env_t, 3_000_000), lag as Micros * bucket_us);
    }

    // 1b. Speech cadence with different preamp gains + room noise.
    for &(seed, lag) in &[(0xA11CE, 214isize), (0xB0B, -163), (0xC0DE, 311)] {
        let r_rms = gen_speech_rms(1600, seed);
        let t_rms = derive_shifted_target(&r_rms, 1600, lag, 13, 10, 220, seed ^ 0x5555);
        let env_r = env_from_rms(r_rms, bucket_us);
        let env_t = env_from_rms(t_rms, bucket_us);
        assert_exact_parity(&format!("speech lag={lag}"), &env_r, &env_t, 4_000_000);
        assert_eq!(sync_offset_by_envelope(&env_r, &env_t, 4_000_000), lag as Micros * bucket_us);
    }

    // 1c. Swept-frequency chirp envelope (non-stationary autocorrelation).
    let n = 1500usize;
    let chirp: Vec<u16> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let phase = 2.0 * std::f64::consts::PI * (4.0 * t + 60.0 * t * t);
            (12_000.0 + 10_000.0 * phase.sin()) as u16
        })
        .collect();
    for &lag in &[-211isize, 0, 173] {
        let t_rms = derive_shifted_target(&chirp, n, lag, 4, 5, 150, 0xC123 + lag.unsigned_abs() as u64);
        let env_r = env_from_rms(chirp.clone(), bucket_us);
        let env_t = env_from_rms(t_rms, bucket_us);
        assert_exact_parity(&format!("chirp lag={lag}"), &env_r, &env_t, 3_500_000);
        assert_eq!(sync_offset_by_envelope(&env_r, &env_t, 3_500_000), lag as Micros * bucket_us);
    }
}

#[test]
fn parity_silence_clipped_anticorrelated_and_negative_ramp() {
    let bucket_us = 10_000;

    // 2a. Pure digital silence & constant DC envelopes (zero variance -> denom == 0).
    let silent = env_from_rms(vec![0u16; 800], bucket_us);
    let constant = env_from_rms(vec![1234u16; 800], bucket_us);
    let speech = env_from_rms(gen_speech_rms(800, 0x777), bucket_us);
    assert_exact_parity("silence vs silence", &silent, &silent, 2_000_000);
    assert_exact_parity("constant vs constant", &constant, &constant, 2_000_000);
    assert_exact_parity("silence vs speech", &silent, &speech, 2_000_000);
    assert_exact_parity("speech vs constant", &speech, &constant, 2_000_000);

    // 2b. Clipped full-scale `32768` (and extreme `u16::MAX = 65535`) bursts!
    let mut rng = XorShift64::new(0xC11F);
    let clipped_r: Vec<u16> = (0..1024)
        .map(|_| if rng.next_range(3) == 0 { 32768 } else { 0 })
        .collect();
    let clipped_t = derive_shifted_target(&clipped_r, 1024, -88, 1, 1, 0, 0xC120);
    assert_exact_parity(
        "clipped 32768",
        &env_from_rms(clipped_r, bucket_us),
        &env_from_rms(clipped_t, bucket_us),
        2_500_000,
    );

    let u16max_r: Vec<u16> = (0..1024)
        .map(|_| if rng.next_range(2) == 0 { u16::MAX } else { 0 })
        .collect();
    let u16max_t: Vec<u16> = (0..1024)
        .map(|j| u16max_r[(j + 77).min(1023)])
        .collect();
    assert_exact_parity(
        "u16::MAX alternating",
        &env_from_rms(u16max_r, bucket_us),
        &env_from_rms(u16max_t, bucket_us),
        2_500_000,
    );

    // 2c. Strictly anti-correlated signals (inverted envelope: `32768 - x`).
    let base = gen_speech_rms(1000, 0xAA11);
    let inv: Vec<u16> = base.iter().map(|&v| 32768u16.saturating_sub(v)).collect();
    assert_exact_parity(
        "anti-correlated",
        &env_from_rms(base, bucket_us),
        &env_from_rms(inv, bucket_us),
        3_000_000,
    );

    // 2d. Negative-only correlation ramp (monotonically rising vs monotonically falling
    // within `±150` buckets so EVERY valid lag has a strictly NEGATIVE correlation score!).
    let up_ramp: Vec<u16> = (0..900).map(|i| (i * 36) as u16).collect();
    let down_ramp: Vec<u16> = (0..900).map(|i| ((899 - i) * 36) as u16).collect();
    let env_up = env_from_rms(up_ramp, bucket_us);
    let env_dn = env_from_rms(down_ramp, bucket_us);
    let (_, best_neg_score) = reference_sync_with_score(&env_up, &env_dn, 1_500_000);
    assert!(
        best_neg_score < 0,
        "expected strictly negative best score on opposite ramps, got {best_neg_score}"
    );
    assert_exact_parity("negative-only ramp", &env_up, &env_dn, 1_500_000);
}

#[test]
fn parity_periodic_exact_ties_beyond_64_contenders_and_sign_tiebreak() {
    let bucket_us = 10_000;

    // 3a. Strictly periodic pattern with period 8 across 1200 buckets, max_lag = 800
    // -> >190 exact `score == +1_000_000_000` ties! Must pick `lag = 0`!
    let pat = [100u16, 4500, 12000, 8000, 200, 1500, 9500, 300];
    let periodic: Vec<u16> = (0..1200).map(|i| pat[i % pat.len()]).collect();
    let env_p = env_from_rms(periodic.clone(), bucket_us);
    assert_exact_parity("periodic >190 ties at 0", &env_p, &env_p, 8_000_000);
    assert_eq!(sync_offset_by_envelope(&env_p, &env_p, 8_000_000), 0);

    // 3b. Half-period shifted periodic signal (`shift = 4`, period 8):
    // Lags `-4, +4, -12, +12, ...` (>180 ties!) ALL achieve exact `score == +1_000_000_000`!
    // Exact tie-breaker requires smallest `|lag|`, then NEGATIVE `lag` -> MUST pick `-4` (`-40_000` µs)!
    let shifted: Vec<u16> = (0..1200).map(|i| pat[(i + 4) % pat.len()]).collect();
    let env_s = env_from_rms(shifted, bucket_us);
    assert_exact_parity("periodic >180 ties -4 vs +4", &env_p, &env_s, 8_000_000);
    assert_eq!(sync_offset_by_envelope(&env_p, &env_s, 8_000_000), -40_000);

    // 3c. Periodic with sub-billion identical ties (all peaks tie at exact same score < 1e9
    // with >100 contenders, testing Pass 2b branch-and-bound when `exact_best < 1e9`).
    let mut noisy_shifted = vec![0u16; 1200];
    for i in 0..1200 {
        // Period 10, shifted by 5, with a constant symmetric harmonic perturbation that
        // preserves exact periodicity of period 10 while capping correlation < 1e9.
        let p = pat[i % pat.len()];
        let q = [1000u16, 2000, 1000, 2000, 1000, 2000, 1000, 2000][i % 8];
        noisy_shifted[i] = ((p as u32 + q as u32) / 2) as u16;
    }
    let env_ns = env_from_rms(noisy_shifted, bucket_us);
    assert_exact_parity("periodic sub-1e9 >100 ties", &env_p, &env_ns, 8_000_000);
}

#[test]
fn parity_giant_spike_plus_noise_and_extreme_amplitude_ratio() {
    let bucket_us = 10_000;

    // 4a. Giant spike(s) at start + tiny correlated noise everywhere else!
    // When lag shifts past the giant spike, local `denom` drops by ~10^6x while global
    // FFT energy stays huge -> `err_ppb` inflates and Pass 2 exact verification MUST catch
    // the exact winner with 0 µs / 0 ppb diff!
    let mut rng = XorShift64::new(0x5F1CE);
    let n = 1000usize;
    let mut r_rms: Vec<u16> = (0..n).map(|_| (20 + rng.next_range(15)) as u16).collect();
    let mut t_rms = derive_shifted_target(&r_rms, n, 120, 1, 1, 1, 0x5F1CF);
    // Plant giant full-scale spikes at indices 0..10 of `ref` and `n-10..n` of `tgt` so they
    // NEVER overlap at positive lags, yet dominate global `acc_r` and `acc_t`!
    for i in 0..10 {
        r_rms[i] = 32768;
        t_rms[n - 1 - i] = 32768;
    }
    assert_exact_parity(
        "giant-spike+noise",
        &env_from_rms(r_rms, bucket_us),
        &env_from_rms(t_rms, bucket_us),
        3_000_000,
    );

    // 4b. Extreme dynamic range mismatch: `ref` at 32768 scale, `tgt` at 0..=2 scale!
    // Exercises exact power-of-two `scale_b` balancing inside the 2-for-1 FFT.
    let big_r = gen_speech_rms(1200, 0xE111);
    let tiny_t: Vec<u16> = (0..1200)
        .map(|j| {
            let ri = j as isize + 95;
            if ri >= 0 && (ri as usize) < big_r.len() {
                if big_r[ri as usize] > 2000 { 2 } else { 1 }
            } else {
                1
            }
        })
        .collect();
    assert_exact_parity(
        "extreme amplitude ratio 32768 vs 1..2",
        &env_from_rms(big_r, bucket_us),
        &env_from_rms(tiny_t, bucket_us),
        3_000_000,
    );
}

#[test]
fn parity_asymmetric_lengths_mixed_buckets_and_forced_multiblock() {
    let bucket_us = 10_000;

    // 5a. Asymmetric lengths (short ref / long tgt and long ref / short tgt, plus huge max_lag).
    let long_r = gen_speech_rms(2400, 0xA511);
    let short_t = derive_shifted_target(&long_r, 600, 950, 1, 1, 120, 0xA512);
    assert_exact_parity(
        "asymmetric long ref / short tgt",
        &env_from_rms(long_r.clone(), bucket_us),
        &env_from_rms(short_t.clone(), bucket_us),
        15_000_000,
    );
    assert_exact_parity(
        "asymmetric short ref / long tgt",
        &env_from_rms(short_t, bucket_us),
        &env_from_rms(long_r, bucket_us),
        15_000_000,
    );

    // 5b. Mixed bucket widths (10 ms vs 20 ms, and 10 ms vs 15 ms).
    let r_10 = gen_speech_rms(1200, 0xB100);
    let t_20: Vec<u16> = r_10[120..]
        .chunks(2)
        .map(|c| (c.iter().map(|&x| x as u32).sum::<u32>() / c.len() as u32) as u16)
        .collect();
    assert_exact_parity(
        "mixed bucket 10ms vs 20ms",
        &env_from_rms(r_10.clone(), 10_000),
        &env_from_rms(t_20, 20_000),
        3_000_000,
    );
    assert_exact_parity(
        "mixed bucket 15ms vs 10ms",
        &env_from_rms(r_10[..800].to_vec(), 15_000),
        &env_from_rms(r_10[50..].to_vec(), 10_000),
        3_000_000,
    );

    // 5c. Forced multi-block overlap-accumulate (`N = 24_000`, `max_lag = 200` -> `span = 400`,
    // `B = 16_384`, `step = 15_984`, forces 2 blocks; and `N = 36_000` forces 3 blocks!).
    // Test both positive and negative lags across block boundaries.
    for &(n, true_lag, max_lag) in &[
        (24_000usize, 137isize, 200isize),
        (24_000, -183, 200),
        (36_000, 191, 200),
    ] {
        let r = gen_speech_rms(n, 0xF00D + n as u64 + true_lag.unsigned_abs() as u64);
        let t = derive_shifted_target(&r, n, true_lag, 9, 10, 300, 0xBEEF + n as u64);
        let env_r = env_from_rms(r, bucket_us);
        let env_t = env_from_rms(t, bucket_us);
        let max_lag_us = max_lag as Micros * bucket_us;
        assert_exact_parity(
            &format!("forced multi-block N={n} lag={true_lag}"),
            &env_r,
            &env_t,
            max_lag_us,
        );
        assert_eq!(
            sync_offset_by_envelope(&env_r, &env_t, max_lag_us),
            true_lag as Micros * bucket_us
        );
    }

    // 5d. Degenerate & boundary `max_lag_us` values (`0`, negative, `i64::MAX`, tiny `len=2`).
    let small_r = env_from_rms(vec![100, 5000], bucket_us);
    let small_t = env_from_rms(vec![200, 4000], bucket_us);
    assert_exact_parity("len=2", &small_r, &small_t, 500_000);
    let med_r = env_from_rms(gen_speech_rms(500, 0xD1), bucket_us);
    let med_t = env_from_rms(gen_speech_rms(500, 0xD2), bucket_us);
    assert_exact_parity("max_lag=0", &med_r, &med_t, 0);
    assert_exact_parity("max_lag=-1000", &med_r, &med_t, -1_000);
    // `max_lag_us = i64::MAX` must finish instantaneously (clamped to valid overlap span)
    // and match the full-span brute-force oracle (`500 * bucket_us`) with 0 µs diff!
    let (want_full_lag, want_full_score) =
        reference_sync_with_score(&med_r, &med_t, 500 * bucket_us);
    let got_huge_lag = sync_offset_by_envelope(&med_r, &med_t, i64::MAX);
    assert_eq!(got_huge_lag, want_full_lag, "[max_lag=i64::MAX] lag mismatch");
    assert_eq!(
        exact_score_at_lag(&med_r, &med_t, got_huge_lag),
        want_full_score,
        "[max_lag=i64::MAX] score mismatch"
    );
}

#[test]
fn parity_randomized_fuzz_sweep_50_cases() {
    let mut rng = XorShift64::new(0xDEAD_BEEF_1234_5678);
    let bucket_us = 10_000;
    for case in 0..50usize {
        let r_len = (180 + rng.next_range(900)) as usize;
        let t_len = (180 + rng.next_range(900)) as usize;
        let max_lag_steps = (10 + rng.next_range(r_len.min(t_len) as u64 / 2)) as isize;
        let true_lag =
            (rng.next_range((max_lag_steps * 2 + 1) as u64) as isize) - max_lag_steps;

        let r_rms: Vec<u16> = match case % 4 {
            0 => gen_speech_rms(r_len, rng.next_u64()),
            1 => (0..r_len).map(|_| rng.next_range(32769) as u16).collect(),
            2 => (0..r_len)
                .map(|_| if rng.next_range(20) == 0 { 32768 } else { rng.next_range(80) as u16 })
                .collect(),
            _ => (0..r_len)
                .map(|i| ((i as u64 * 17 + rng.next_range(500)) % 32769) as u16)
                .collect(),
        };
        let t_rms = derive_shifted_target(
            &r_rms,
            t_len,
            true_lag,
            (5 + rng.next_range(15)) as i64,
            10,
            rng.next_range(800) as i64,
            rng.next_u64(),
        );
        let env_r = env_from_rms(r_rms, bucket_us);
        let env_t = env_from_rms(t_rms, bucket_us);
        assert_exact_parity(
            &format!("fuzz case={case} r={r_len} t={t_len} max_lag={max_lag_steps}"),
            &env_r,
            &env_t,
            max_lag_steps as Micros * bucket_us,
        );
    }
}

// ============================================================================
// 2. Release Micro-Benchmarks: 5 min (`N=30,000`) & 15 min (`N=90,000`)
// ============================================================================

#[test]
fn bench_5min_and_15min_fft_vs_bruteforce() {
    let bucket_us = 10_000; // 10 ms buckets -> 100 buckets/sec

    // (label, N buckets, max_lag_buckets, planted_lag_buckets, fft_iters)
    // 5 min = 300s = 30,000 buckets (±10s, ±30s, ±60s sync windows)
    // 15 min = 900s = 90,000 buckets (±10s, ±30s, ±60s sync windows)
    let cases: &[(&str, usize, isize, isize, u32)] = &[
        ("5min  (N=30,000, ±10s lag=±1000)", 30_000, 1_000, 427, 20),
        ("5min  (N=30,000, ±30s lag=±3000)", 30_000, 3_000, -1_283, 20),
        ("5min  (N=30,000, ±60s lag=±6000)", 30_000, 6_000, 4_119, 10),
        ("15min (N=90,000, ±10s lag=±1000)", 90_000, 1_000, 613, 10),
        ("15min (N=90,000, ±30s lag=±3000)", 90_000, 3_000, -1_977, 10),
        ("15min (N=90,000, ±60s lag=±6000)", 90_000, 6_000, 4_871, 10),
    ];

    for &(label, n, max_lag, planted_lag, fft_iters) in cases {
        let r = gen_speech_rms(n, 0x5011_0000 + n as u64);
        let t = derive_shifted_target(&r, n, planted_lag, 11, 10, 280, 0x5011_9999 + n as u64);
        let env_r = env_from_rms(r, bucket_us);
        let env_t = env_from_rms(t, bucket_us);
        let max_lag_us = max_lag as Micros * bucket_us;

        let got_lag = sync_offset_by_envelope(&env_r, &env_t, max_lag_us);
        assert_eq!(
            got_lag,
            planted_lag as Micros * bucket_us,
            "[{label}] wrong planted lag"
        );

        // In debug builds skip the multi-second O(N*L) brute-force timing loop so `cargo test`
        // stays fast; in `--release` verify full brute-force parity and measure exact speedup.
        if cfg!(debug_assertions) {
            continue;
        }

        let t0 = Instant::now();
        let (want_lag, want_score) = reference_sync_with_score(
            black_box(&env_r),
            black_box(&env_t),
            black_box(max_lag_us),
        );
        let brute_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(got_lag, want_lag, "[{label}] lag mismatch");
        assert_eq!(
            exact_score_at_lag(&env_r, &env_t, got_lag),
            want_score,
            "[{label}] score mismatch"
        );

        // Warm up caches once, then average `fft_iters` runs.
        black_box(sync_offset_by_envelope(&env_r, &env_t, max_lag_us));
        let t1 = Instant::now();
        for _ in 0..fft_iters {
            let res = sync_offset_by_envelope(
                black_box(&env_r),
                black_box(&env_t),
                black_box(max_lag_us),
            );
            black_box(res);
        }
        let fft_ms = (t1.elapsed().as_secs_f64() * 1_000.0) / fft_iters as f64;
        let speedup = brute_ms / fft_ms;

        eprintln!(
            "[BENCH] {label}: brute={brute_ms:.2} ms, fft={fft_ms:.3} ms, speedup={speedup:.1}x (lag={got_lag} µs, diff=0 µs, score_diff=0 ppb)"
        );
    }
}
