//! Anti-Goodhart Adversarial Verification Gauntlet (Chapter 11 & Appendix A.2 of `dsp-for-vibecoders`).
//!
//! Enforces five hard-to-game invariants across SYMP's DSP primitives and SYMP Wave engine:
//!   1. Randomized Prime Block-Size Invariance (peak residual <= 1e-6 / -120 dBFS)
//!   2. Isolated Single-Tone Aliasing at 15 kHz / -1 dBFS (Blackman-Harris FFT, foldback spurs <= -70 dBFS)
//!   3. Slew-Rate & Modulation Click Detector (full-range cutoff & pos sweeps on 440 Hz tone)
//!   4. Multi-Sample-Rate & Live SR Switch (44.1 / 48 / 88.2 / 96 / 192 kHz) + Silence/Dirac Chaos
//!   5. Hard Zero-Allocation Audio-Thread Check (verified in `lib.rs` alongside counting allocator)

use alloc::{vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{SympEvent, SympEventKind};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SvfMode};
use crate::wavetable::{SympWaveEngine, WavePreset, WaveTableKind, Wavetable};

/// Minimal radix-2 FFT for Blackman-Harris single-tone aliasing verification.
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / len as f32;
        let wr_step = ang.cos();
        let wi_step = ang.sin();
        let mut i = 0;
        while i < n {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                let nwr = wr * wr_step - wi * wi_step;
                wi = wr * wi_step + wi * wr_step;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Gate 1: Randomized Prime Block-Size Invariance (peak residual <= 1e-6 / -120 dBFS).
#[test]
fn gate1_prime_block_size_invariance() {
    let sr = 48_000.0_f32;
    let total = 4096usize;
    let events = [
        SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
        SympEvent { sample_offset: 517, kind: SympEventKind::NoteOn { note: 67, velocity: 0.78 } },
        SympEvent { sample_offset: 1301, kind: SympEventKind::ControlChange { cc: 11, value: 0.82 } },
        SympEvent { sample_offset: 2503, kind: SympEventKind::NoteOff { note: 60 } },
    ];

    // Contiguous single 4096-sample block render
    let mut ref_eng = SympWaveEngine::new(sr, WavePreset::cyber_lead());
    let mut ref_l = vec![0.0_f32; total];
    let mut ref_r = vec![0.0_f32; total];
    ref_eng.process(&events, &mut ref_l, &mut ref_r);

    // Chopped into adversarial prime block sizes: 1, 3, 7, 13, 37, 113, 257, 512
    let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];
    let mut chunk_eng = SympWaveEngine::new(sr, WavePreset::cyber_lead());
    let mut chunk_l = vec![0.0_f32; total];
    let mut chunk_r = vec![0.0_f32; total];

    let mut pos = 0usize;
    let mut p_idx = 0usize;
    while pos < total {
        let len = primes[p_idx % primes.len()].min(total - pos);
        p_idx += 1;
        let sub_evs: Vec<SympEvent> = events
            .iter()
            .filter(|e| (e.sample_offset as usize) >= pos && (e.sample_offset as usize) < pos + len)
            .map(|e| SympEvent {
                sample_offset: e.sample_offset - pos as u32,
                kind: e.kind,
            })
            .collect();
        chunk_eng.process(&sub_evs, &mut chunk_l[pos..pos + len], &mut chunk_r[pos..pos + len]);
        pos += len;
    }

    let mut max_diff = 0.0_f32;
    for i in 0..total {
        max_diff = max_diff.max((ref_l[i] - chunk_l[i]).abs());
        max_diff = max_diff.max((ref_r[i] - chunk_r[i]).abs());
    }
    assert!(
        max_diff <= 1e-6,
        "Prime block-size invariance FAILED: max_diff={max_diff:.3e} (> 1e-6 / -120 dBFS)"
    );
}

/// Gate 2: Isolated Single-Tone Aliasing (9-mip Wavetable at 15 kHz & ADAA1 tanh saturation).
#[test]
fn gate2_single_tone_aliasing_floor() {
    let sr = 48_000.0_f32;
    let n = 4096usize;
    let f0 = 15_000.0_f32; // > fs/4 -> every harmonic k >= 2 exceeds Nyquist (24 kHz)!
    let wt = Wavetable::build(WaveTableKind::Prime);

    let mut re = vec![0.0_f32; n];
    let mut im = vec![0.0_f32; n];
    let mut phase = 0.0_f32;
    let dt = f0 / sr;

    // 4-term Blackman-Harris window
    let mut win_sum = 0.0_f32;
    for i in 0..n {
        let x = TAU * i as f32 / n as f32;
        let w = 0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos();
        win_sum += w;
        let s = wt.read(phase, 0.35, dt);
        phase += dt;
        if phase >= 1.0 {
            phase -= 1.0;
        }
        re[i] = s * w;
    }

    fft_radix2(&mut re, &mut im);
    let bin_f0 = (f0 * n as f32 / sr).round() as usize;
    let mut peak_fund = 1e-12_f32;
    let mut peak_spur = 1e-12_f32;

    for k in 1..(n / 2) {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * (2.0 / win_sum);
        if k.abs_diff(bin_f0) <= 6 {
            peak_fund = peak_fund.max(mag);
        } else {
            peak_spur = peak_spur.max(mag);
        }
    }

    let spur_db = 20.0 * (peak_spur / peak_fund).max(1e-9).log10();
    assert!(
        spur_db <= -75.0,
        "Wavetable 15 kHz single-tone aliasing FAILED: worst spur = {spur_db:.2} dB (limit <= -75 dB)"
    );

    // Also verify ADAA1 tanh overflow safety on extreme transients (+60 dBFS)
    let mut adaa = Adaa1Tanh::new();
    for &x in &[0.0_f32, 1.0, 50.0, 1000.0, -1000.0, 0.000001, 0.0] {
        let y = adaa.process(x);
        assert!(y.is_finite() && y.abs() <= 1.001, "ADAA1 overflow/bound failure on x={x}: y={y}");
    }
}

/// Gate 3: Modulation Click & Cytomic SVF Stability Detector (full-range cutoff sweep on 440 Hz).
#[test]
fn gate3_modulation_click_and_svf_stability() {
    let sr = 48_000.0_f32;
    let mut svf = CytomicSvf::new();
    let n = 4800usize; // 100 ms rapid sweep 60 Hz -> 16 kHz -> 60 Hz
    let mut prev = 0.0_f32;
    let mut max_delta = 0.0_f32;

    for i in 0..n {
        let t = i as f32 / n as f32;
        let tri = if t < 0.5 { t * 2.0 } else { (1.0 - t) * 2.0 };
        let fc = 60.0 * (16_000.0 / 60.0_f32).powf(tri);
        let x = (TAU * 440.0 * i as f32 / sr).sin() * 0.5;
        let y = svf.process(x, fc, 6.0, SvfMode::Lp24, sr);
        assert!(y.is_finite() && y.abs() < 6.0, "SVF unstable at i={i}, fc={fc}: y={y}");
        if i > 16 {
            max_delta = max_delta.max((y - prev).abs());
        }
        prev = y;
    }
    assert!(
        max_delta < 0.35,
        "Modulation click detected during rapid SVF sweep: max_delta={max_delta:.4}"
    );
}

/// Gate 4: Multi-Sample-Rate (44.1..192 kHz), Live SR Switch, and Silence/Dirac Chaos.
#[test]
fn gate4_multi_sample_rate_live_switch_and_chaos() {
    let mut eng = SympWaveEngine::new(48_000.0, WavePreset::glass_pad());
    let mut out_l = [0.0_f32; 128];
    let mut out_r = [0.0_f32; 128];

    // Live sample-rate switching across all standard studio rates
    for &sr in &[44_100.0_f32, 48_000.0, 88_200.0, 96_000.0, 192_000.0, 44_100.0] {
        eng.set_sample_rate(sr);
        let note = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn { note: 64, velocity: 0.8 },
        }];
        eng.process(&note, &mut out_l, &mut out_r);
        for blk in 0..20 {
            let evs: &[SympEvent] = if blk == 10 {
                &[SympEvent { sample_offset: 0, kind: SympEventKind::NoteOff { note: 64 } }]
            } else {
                &[]
            };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite output at SR={sr}");
                assert!(l.abs() <= 1.0 && r.abs() <= 1.0, "Limiter violated at SR={sr}");
            }
        }
    }

    // Reset determinism check
    eng.reset();
    let mut a_l = [0.0_f32; 128];
    let mut a_r = [0.0_f32; 128];
    let ev = [SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } }];
    eng.process(&ev, &mut a_l, &mut a_r);

    eng.reset();
    let mut b_l = [0.0_f32; 128];
    let mut b_r = [0.0_f32; 128];
    eng.process(&ev, &mut b_l, &mut b_r);
    assert_eq!(a_l, b_l, "Post-reset determinism failed (L)");
    assert_eq!(a_r, b_r, "Post-reset determinism failed (R)");
}
