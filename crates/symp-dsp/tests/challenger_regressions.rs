// SPDX-License-Identifier: GPL-3.0-only
//! Gate 2 adversarial challenger regression tests for reproducible bugs in
//! `SympBowedV3Engine`, `SympWindsV3Engine`, `SympDdspEngine`, and `SympUnsampledGrandEngine`.

use core::f32::consts::TAU;
use symp_dsp::ddsp_neural::{DdspPreset, SympDdspEngine};
use symp_dsp::{
    BowedInstrument, SympBowedV3Engine, SympInstrument, SympWindsV3Engine,
};
use symp_model::{midi_note_to_hz, SympEvent, SympEventKind};

fn fft_mag_bh(samples: &[f32]) -> Vec<f32> {
    let n = samples.len();
    assert!(n.is_power_of_two());
    let mut re = vec![0.0_f32; n];
    let mut im = vec![0.0_f32; n];
    for i in 0..n {
        let x = TAU * i as f32 / (n - 1) as f32;
        let w = 0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos()
            - 0.01168 * (3.0 * x).cos();
        re[i] = samples[i] * w;
    }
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
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -TAU / len as f32;
        let (wlen_i, wlen_r) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let (mut wr, mut wi) = (1.0_f32, 0.0_f32);
            for k in 0..half {
                let e = i + k;
                let o = e + half;
                let tr = wr * re[o] - wi * im[o];
                let ti = wr * im[o] + wi * re[o];
                re[o] = re[e] - tr;
                im[o] = im[e] - ti;
                re[e] += tr;
                im[e] += ti;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
    (0..=n / 2)
        .map(|b| (re[b] * re[b] + im[b] * im[b]).sqrt())
        .collect()
}

fn upper_bloom_rel_f0_db(samples: &[f32], f0_hz: f32, fs: f32) -> f32 {
    let n = 8192usize;
    let mag = fft_mag_bh(&samples[..n]);
    let bin_hz = fs / n as f32;
    let lo_b = ((0.80 * f0_hz / bin_hz) as usize).max(1);
    let hi_b = ((1.20 * f0_hz / bin_hz) as usize).min(n / 2);
    let mut f0_e = 1e-18_f32;
    for &m in &mag[lo_b..=hi_b] {
        f0_e += m * m;
    }
    let up_lo = ((3.0 * f0_hz / bin_hz) as usize).max(hi_b + 1);
    let up_hi = ((16_000.0 / bin_hz) as usize).min(n / 2);
    let mut up_e = 1e-18_f32;
    for &m in &mag[up_lo..=up_hi] {
        up_e += m * m;
    }
    10.0 * (up_e / f0_e).max(1e-12).log10()
}

fn estimate_pitch_cents_err(samples: &[f32], target_hz: f32, fs: f32) -> f32 {
    let n = samples.len();
    let expected_lag = fs / target_hz;
    let lag_min = ((expected_lag * 0.70).floor() as usize).max(4);
    let lag_max = ((expected_lag * 1.30).ceil() as usize).min(n / 2);
    let mut best_lag = lag_min;
    let mut best_corr = f32::NEG_INFINITY;
    let win = n - lag_max - 2;
    for lag in lag_min..=lag_max {
        let (mut num, mut d1, mut d2) = (0.0_f32, 0.0_f32, 0.0_f32);
        for i in 0..win {
            let (a, b) = (samples[i], samples[i + lag]);
            num += a * b;
            d1 += a * a;
            d2 += b * b;
        }
        let corr = num / (d1 * d2).sqrt().max(1e-12);
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
    }
    1200.0 * ((fs / best_lag as f32) / target_hz).log2()
}

#[test]
fn tenor_sax_pp_to_ff_stability_bloom_and_pitch_accuracy() {
    let fs = 48_000.0_f32;
    for &note in &[58u8, 62, 65] {
        let f0 = midi_note_to_hz(note as f32);
        let render = |vel: f32| -> Vec<f32> {
            let mut eng = SympWindsV3Engine::from_preset(fs, 0);
            eng.set_param(7, 0.0);
            eng.set_param(17, 0.0);
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: vel,
                },
            }];
            let mut l = vec![0.0_f32; 24_000];
            let mut r = vec![0.0_f32; 24_000];
            eng.process(&ev, &mut l, &mut r);
            l
        };
        let pp = render(0.25);
        let ff = render(0.95);
        let rms_pp = (pp[12_000..20_192].iter().map(|s| s * s).sum::<f32>() / 8192.0).sqrt();
        let rms_ff = (ff[12_000..20_192].iter().map(|s| s * s).sum::<f32>() / 8192.0).sqrt();
        assert!(
            rms_ff >= rms_pp,
            "Tenor Sax note {note} ff RMS ({rms_ff:.4}) dropped below pp RMS ({rms_pp:.4})"
        );
        let bloom_pp = upper_bloom_rel_f0_db(&pp[12_000..20_192], f0, fs);
        let bloom_ff = upper_bloom_rel_f0_db(&ff[12_000..20_192], f0, fs);
        assert!(
            bloom_ff > bloom_pp,
            "Tenor Sax note {note} expected positive pp->ff upper-harmonic bloom, got pp={bloom_pp:.2} dB ff={bloom_ff:.2} dB"
        );
        let cents = estimate_pitch_cents_err(&ff[12_000..20_192], f0, fs);
        assert!(
            cents.abs() <= 15.0,
            "Tenor Sax note {note} pitch error out of 15-cent spec: {cents:+.1} cents"
        );
    }
}

#[test]
fn trumpet_pp_with_low_cc11_still_oscillates_cleanly() {
    let fs = 48_000.0_f32;
    let mut eng = SympWindsV3Engine::from_preset(fs, 7);
    eng.set_param(7, 0.0);
    eng.set_param(17, 0.0);
    let evs = [
        SympEvent {
            sample_offset: 0,
            kind: SympEventKind::ControlChange { cc: 11, value: 0.25 },
        },
        SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.25,
            },
        },
    ];
    let mut l = vec![0.0_f32; 24_000];
    let mut r = vec![0.0_f32; 24_000];
    eng.process(&evs, &mut l, &mut r);
    let rms = (l[12_000..20_192].iter().map(|s| s * s).sum::<f32>() / 8192.0).sqrt();
    assert!(
        rms > 0.01,
        "Trumpet C4 pp (vel=0.25, cc11=0.25) failed to self-oscillate: rms={rms:.6}"
    );
}

#[test]
fn bowed_violin_a4_has_positive_pp_to_ff_harmonic_bloom() {
    let fs = 48_000.0_f32;
    let f0 = 440.0_f32;
    let render = |vel: f32| -> Vec<f32> {
        let mut eng = SympBowedV3Engine::new(fs, BowedInstrument::Violin);
        eng.set_param(7, 0.0);
        eng.set_param(14, 0.0);
        let evs = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::ControlChange { cc: 11, value: vel },
            },
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 69,
                    velocity: vel,
                },
            },
        ];
        let mut l = vec![0.0_f32; 24_000];
        let mut r = vec![0.0_f32; 24_000];
        eng.process(&evs, &mut l, &mut r);
        l
    };
    let pp = render(0.25);
    let ff = render(0.95);
    let bloom_pp = upper_bloom_rel_f0_db(&pp[12_000..20_192], f0, fs);
    let bloom_ff = upper_bloom_rel_f0_db(&ff[12_000..20_192], f0, fs);
    assert!(
        bloom_ff > bloom_pp + 0.5,
        "Bowed Violin A4 expected positive pp->ff upper-harmonic bloom (>0.5 dB), got pp={bloom_pp:.2} dB ff={bloom_ff:.2} dB"
    );
}

#[test]
fn ddsp_flagship_cello_and_sax_have_positive_vel_bloom() {
    let fs = 48_000.0_f32;
    for (preset, note, name) in [
        (DdspPreset::SoloCelloNeural, 43u8, "SoloCelloNeural"),
        (DdspPreset::TenorSaxNeural, 58u8, "TenorSaxNeural"),
    ] {
        let f0 = midi_note_to_hz(note as f32);
        let render = |vel: f32| -> Vec<f32> {
            let mut eng = SympDdspEngine::new(fs, preset);
            eng.set_param(9, 0.0);
            eng.set_param(12, 0.0);
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: vel,
                },
            }];
            let mut l = vec![0.0_f32; 24_000];
            let mut r = vec![0.0_f32; 24_000];
            eng.process(&ev, &mut l, &mut r);
            l
        };
        let pp = render(0.25);
        let ff = render(0.95);
        let bloom_pp = upper_bloom_rel_f0_db(&pp[12_000..20_192], f0, fs);
        let bloom_ff = upper_bloom_rel_f0_db(&ff[12_000..20_192], f0, fs);
        assert!(
            bloom_ff > bloom_pp,
            "{name} note {note} expected positive vel pp->ff upper-harmonic bloom, got pp={bloom_pp:.2} dB ff={bloom_ff:.2} dB"
        );
    }
}
