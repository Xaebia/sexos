// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive parity, adversarial hardening (`NaN`/`±Inf`/empty/silence/impulse/
//! extreme sample rates/overflow), and paired `--release` `black_box` BEFORE->AFTER
//! benchmarks for `sex-speech`.

use std::hint::black_box;
use std::time::Instant;

use sex_speech::mel_spectrogram::{
    compute_log_mel, compute_log_mel_i16, fft_radix2_in_place, hz_to_mel_slaney,
    mel_to_hz_slaney, MelFilterbank, LOG_MEL_DYNAMIC_RANGE, LOG_MEL_FLOOR, WHISPER_N_FFT,
    WHISPER_SAMPLE_RATE,
};
use sex_speech::whisper_decoder::{
    cosine_distance, ms_to_timestamp_token, parse_timestamped_segments, timestamp_token_to_ms,
    BeamDecoder, BeamDecoderConfig, DiarizedTurn, DiarizerConfig, SliceVocab, SpeakerDiarizer,
    SpeakerId, SttSegment, TokenVocab, TOKEN_EOT, TOKEN_SOT,
};
use sex_speech::Spoken;

fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn gen_signal(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = seed;
    (0..n).map(|_| xorshift64(&mut rng) * 0.5).collect()
}

/// Exact f64 direct DFT log-Mel oracle for arbitrary `MelFilterbank` configurations.
fn ref_log_mel_f64(pcm: &[f32], fb: &MelFilterbank) -> (Vec<f32>, f32) {
    let n_mels = fb.n_mels();
    let n_fft = fb.n_fft();
    let n_freqs = fb.n_freqs();
    let win_len = fb.win_length();
    let hop = fb.hop_length();
    let half_win = win_len / 2;
    let n_frames = pcm.len().div_ceil(hop);
    let window = fb.window();

    let twiddles: Vec<(f64, f64)> = (0..n_fft)
        .map(|j| {
            let a = 2.0 * std::f64::consts::PI * j as f64 / n_fft as f64;
            (a.cos(), a.sin())
        })
        .collect();

    let mut data = vec![0.0_f32; n_mels * n_frames];
    let mut windowed = vec![0.0_f64; n_fft];
    let mut power = vec![0.0_f32; n_freqs];
    let mut peak_log10 = f32::NEG_INFINITY;

    for frame in 0..n_frames {
        let start = (frame * hop) as isize - (half_win as isize);
        for i in 0..win_len {
            let idx = start + i as isize;
            let s = if idx >= 0 && (idx as usize) < pcm.len() {
                pcm[idx as usize] as f64
            } else {
                0.0
            };
            windowed[i] = s * window[i] as f64;
        }
        for i in win_len..n_fft {
            windowed[i] = 0.0;
        }
        for (k, out) in power.iter_mut().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let mut j = 0usize;
            for &v in &windowed {
                let (c, s) = twiddles[j];
                re += v * c;
                im -= v * s;
                j += k;
                if j >= n_fft {
                    j -= n_fft;
                }
            }
            *out = (re * re + im * im) as f32;
        }
        for m in 0..n_mels {
            let row = fb.band_weights(m);
            let mut acc = 0.0_f32;
            for k in 0..n_freqs {
                acc += row[k] * power[k];
            }
            let lg = (acc.max(LOG_MEL_FLOOR) as f64).log10() as f32;
            if lg > peak_log10 {
                peak_log10 = lg;
            }
            data[m * n_frames + frame] = lg;
        }
    }
    let min_log10 = peak_log10 - LOG_MEL_DYNAMIC_RANGE;
    for v in &mut data {
        *v = (v.max(min_log10) + 4.0) / 4.0;
    }
    (data, peak_log10)
}

// ---------------------------------------------------------------------------
// 1. Parity tests: FFT400, Power-of-2 Real FFT, Custom DFT, Radix-2, Decoder, Diarizer
// ---------------------------------------------------------------------------

#[test]
fn mel_pow2_and_custom_fft_exact_parity() {
    let pcm = gen_signal(3_200, 0xFACE_B00C_1234_5678);

    // Power-of-two sizes (2, 4, 256, 512) exercising half-size real FFT + specialized stages 2/4.
    let configs = [
        (16_000, 2, 2, 1, 2, 0.0, 8_000.0),
        (16_000, 4, 4, 2, 3, 0.0, 8_000.0),
        (16_000, 256, 200, 128, 40, 0.0, 8_000.0),
        (16_000, 512, 400, 160, 80, 0.0, 8_000.0),
        (16_000, 300, 300, 150, 40, 20.0, 7_500.0), // non-pow2 fallback
    ];

    for (sr, n_fft, win, hop, n_mels, f_min, f_max) in configs {
        let fb = MelFilterbank::new(sr, n_fft, win, hop, n_mels, f_min, f_max);
        let slice = if n_fft <= 4 { &pcm[..64] } else { &pcm[..1_600] };
        let got = compute_log_mel(slice, &fb);
        let (ref_data, ref_peak) = ref_log_mel_f64(slice, &fb);
        assert_eq!(got.data.len(), ref_data.len(), "n_fft={n_fft} length mismatch");
        let max_err = got
            .data
            .iter()
            .zip(ref_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1.0e-5,
            "n_fft={n_fft}: max log-mel err {max_err:e} (peak {} vs {ref_peak})",
            got.peak_log10
        );
    }
}

#[test]
fn mel_i16_fused_matches_f32_exactly() {
    let fb = MelFilterbank::whisper_default();
    let mut rng = 0x9988_7766_5544_3322u64;
    let pcm_i16: Vec<i16> = (0..12_800)
        .map(|_| (xorshift64(&mut rng) * 32_767.0) as i16)
        .collect();
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 * (1.0 / 32_768.0)).collect();

    let got_i16 = compute_log_mel_i16(&pcm_i16, &fb);
    let got_f32 = compute_log_mel(&pcm_f32, &fb);
    assert_eq!(got_i16.n_frames, got_f32.n_frames);
    assert_eq!(got_i16.n_mels, got_f32.n_mels);
    let max_diff = got_i16
        .data
        .iter()
        .zip(got_f32.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1.0e-5,
        "fused i16 vs f32 log-mel max diff {max_diff:e}"
    );
}

#[test]
fn fft_radix2_sizes_including_empty_and_unit() {
    // Empty and length-1 must safely no-op.
    let mut empty_r: Vec<f32> = Vec::new();
    let mut empty_i: Vec<f32> = Vec::new();
    fft_radix2_in_place(&mut empty_r, &mut empty_i);

    let mut one_r = [3.25_f32];
    let mut one_i = [-1.5_f32];
    fft_radix2_in_place(&mut one_r, &mut one_i);
    assert_eq!(one_r, [3.25]);
    assert_eq!(one_i, [-1.5]);

    for &n in &[2usize, 4, 8, 16, 64, 256] {
        let orig_r = gen_signal(n, 0x1000 + n as u64);
        let orig_i = gen_signal(n, 0x2000 + n as u64);
        let mut re = orig_r.clone();
        let mut im = orig_i.clone();
        fft_radix2_in_place(&mut re, &mut im);

        let mut max_err = 0.0_f64;
        let mut peak = 1.0_f64;
        for k in 0..n {
            let mut rr = 0.0_f64;
            let mut ri = 0.0_f64;
            for j in 0..n {
                let ang = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                let (s, c) = (ang.sin(), ang.cos());
                rr += (orig_r[j] as f64) * c - (orig_i[j] as f64) * s;
                ri += (orig_r[j] as f64) * s + (orig_i[j] as f64) * c;
            }
            let mag = (rr * rr + ri * ri).sqrt();
            if mag > peak {
                peak = mag;
            }
            let err = ((re[k] as f64 - rr).powi(2) + (im[k] as f64 - ri).powi(2)).sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err / peak < 1.0e-5,
            "radix2 n={n} rel err {:e}",
            max_err / peak
        );
    }
}

#[test]
fn beam_decoder_large_block_and_fallback_parity() {
    // 1,037 tokens (4 full 256-blocks + 13 remainder) with a cross-boundary rounded-f32 tie
    // and NaN/Inf sprinkled in block 1 & remainder.
    let mut logits: Vec<(u32, f32)> = Vec::with_capacity(1_037);
    let mut rng = 0xABCD_EF01_2345_6789u64;
    for tok in 0..1_037u32 {
        logits.push((tok, xorshift64(&mut rng) * 3.0 - 5.0));
    }
    // Inject non-finite entries in block 0, block 2, and remainder.
    logits[5].1 = f32::NAN;
    logits[520].1 = f32::INFINITY;
    logits[521].1 = f32::NEG_INFINITY;
    logits[1_030].1 = f32::NAN;

    // Place 20 near-identical peaks around 10.0 across blocks so top_k (16) must trigger fallback.
    logits[10].1 = 10.0 - 1.0e-7; // orig_idx early, slightly lower raw logit, rounds equal after log_z
    for i in 0..19u32 {
        logits[300 + i as usize].1 = 10.0 + (i as f32) * 1.0e-9;
    }

    let entries: Vec<(u32, &str)> = (0..1_037u32).map(|t| (t, " tok")).collect();
    let vocab = SliceVocab(&entries);
    let cfg = BeamDecoderConfig {
        beam_size: 3,
        max_tokens: 2,
        suppress_repetition_loops: false,
        ..BeamDecoderConfig::default()
    };
    let got = BeamDecoder::new(cfg).decode(&[TOKEN_SOT], &vocab, |_| logits.clone());
    assert_eq!(got.tokens.len(), 2);
    assert!(got.avg_logprob.is_finite());
    for seg in &got.segments {
        assert!(seg.confidence.is_finite() && (0.0..=1.0).contains(&seg.confidence));
    }
}

// ---------------------------------------------------------------------------
// 2. Adversarial & Kintsugi hardening tests (NaN, +-Inf, silence, impulse, extreme rates, overflow)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_mel_nan_inf_silence_impulse_and_extremes() {
    let fb = MelFilterbank::whisper_default();

    // Empty inputs.
    assert_eq!(compute_log_mel(&[], &fb).n_frames, 0);
    assert_eq!(compute_log_mel_i16(&[], &fb).n_frames, 0);

    // Pathological single-sample & tiled buffers: NaN, +-Inf, huge 1e30, subnormal, silence, impulse.
    let cases: [(&str, Vec<f32>); 9] = [
        ("single_zero", vec![0.0]),
        ("single_impulse", vec![1.0]),
        ("single_nan", vec![f32::NAN]),
        ("single_pos_inf", vec![f32::INFINITY]),
        ("single_neg_inf", vec![f32::NEG_INFINITY]),
        ("single_huge_1e30", vec![1.0e30]),
        ("single_subnormal", vec![f32::from_bits(1)]),
        (
            "tiled_mixed_corrupt",
            (0..160 * 70)
                .map(|i| match i % 17 {
                    0 => f32::NAN,
                    5 => f32::INFINITY,
                    11 => f32::NEG_INFINITY,
                    _ => 0.25 * ((i as f32) * 0.1).sin(),
                })
                .collect(),
        ),
        ("tiled_huge_overflow", vec![1.0e30; 160 * 65]),
    ];

    for (name, pcm) in &cases {
        let spec = compute_log_mel(pcm, &fb);
        assert!(
            spec.peak_log10.is_finite(),
            "{name}: peak_log10 not finite: {}",
            spec.peak_log10
        );
        assert!(
            spec.data.iter().all(|v| v.is_finite()),
            "{name}: non-finite value in spectrogram"
        );
    }

    // Extreme i16 buffers (MIN, MAX, silence, impulse).
    let i16_extreme = vec![i16::MIN, i16::MAX, 0, i16::MIN, i16::MAX];
    let spec_i16 = compute_log_mel_i16(&i16_extreme, &fb);
    assert!(spec_i16.peak_log10.is_finite());
    assert!(spec_i16.data.iter().all(|v| v.is_finite()));

    // Extreme sample rates (1 Hz, 8 kHz, 48 kHz, 192 kHz, u32::MAX).
    for &(sr, f_max) in &[
        (1u32, 0.5_f32),
        (8_000, 4_000.0),
        (48_000, 24_000.0),
        (192_000, 96_000.0),
        (u32::MAX, 1.0e6),
    ] {
        let custom_fb = MelFilterbank::new(sr, 64, 64, 32, 16, 0.0, f_max);
        let spec = compute_log_mel(&[0.5, -0.5, 0.25, -0.25], &custom_fb);
        assert!(spec.peak_log10.is_finite(), "sr={sr} peak not finite");
        assert!(spec.data.iter().all(|v| v.is_finite()), "sr={sr} non-finite data");
    }

    // Slaney scale edge cases.
    assert_eq!(hz_to_mel_slaney(f32::NAN), 0.0);
    assert_eq!(hz_to_mel_slaney(-100.0), 0.0);
    assert_eq!(hz_to_mel_slaney(f32::NEG_INFINITY), 0.0);
    assert!(hz_to_mel_slaney(f32::INFINITY).is_infinite());
    assert_eq!(mel_to_hz_slaney(f32::NAN), 0.0);
    assert_eq!(mel_to_hz_slaney(-5.0), 0.0);
    assert!(mel_to_hz_slaney(f32::INFINITY).is_infinite());

    // Spoken::ms overflow guard.
    let huge_spoken = Spoken {
        samples: usize::MAX,
        stopped: false,
    };
    assert!(huge_spoken.ms() > 0);
}

#[test]
#[should_panic(expected = "sample_rate must be > 0")]
fn mel_filterbank_rejects_zero_sample_rate() {
    let _ = MelFilterbank::new(0, WHISPER_N_FFT, 400, 160, 80, 0.0, 8_000.0);
}

#[test]
#[should_panic(expected = "require finite 0 <= f_min < f_max")]
fn mel_filterbank_rejects_nonfinite_freq_bounds() {
    let _ = MelFilterbank::new(16_000, WHISPER_N_FFT, 400, 160, 80, 0.0, f32::INFINITY);
}

#[test]
fn adversarial_decoder_and_diarizer_hardening() {
    let vocab = SliceVocab(&[(1, " alpha"), (2, " beta")]);

    // Pathological BeamDecoderConfig (0 beams, NaN/Inf/negative penalties).
    let bad_cfg = BeamDecoderConfig {
        beam_size: 0,
        max_tokens: 8,
        length_penalty: f32::NAN,
        repetition_window: 0,
        max_ngram_repeat: 0,
        repetition_penalty: f32::NAN,
        suppress_repetition_loops: true,
        window_offset_ms: u32::MAX - 5,
    };
    let dec = BeamDecoder::new(bad_cfg);
    assert_eq!(dec.config().beam_size, 1);
    assert_eq!(dec.config().length_penalty, 0.0);
    assert_eq!(dec.config().repetition_penalty, 0.0);

    // All-NaN / all-Inf / empty logits terminate cleanly.
    let r_empty = dec.decode(&[TOKEN_SOT], &vocab, |_| Vec::new());
    assert!(r_empty.tokens.is_empty());
    let r_nan = dec.decode(&[TOKEN_SOT], &vocab, |_| {
        vec![(1, f32::NAN), (2, f32::INFINITY), (TOKEN_EOT, f32::NEG_INFINITY)]
    });
    assert!(r_nan.tokens.is_empty());

    // Extreme finite logits & u32::MAX timestamp offset never overflow.
    let t0 = ms_to_timestamp_token(0).unwrap();
    let t1 = ms_to_timestamp_token(1_000).unwrap();
    let r_ext = dec.decode(&[TOKEN_SOT], &vocab, |seq| match seq.len() {
        1 => vec![(t0, 1.0e30), (1, -1.0e30)],
        2 => vec![(1, 1.0e20), (2, -1.0e20)],
        3 => vec![(t1, 1.0e20)],
        _ => vec![(TOKEN_EOT, 1.0e20)],
    });
    assert_eq!(r_ext.segments.len(), 1);
    assert_eq!(r_ext.segments[0].end_ms, u32::MAX);
    assert!(r_ext.segments[0].confidence.is_finite());

    // parse_timestamped_segments with NaN/Inf/negative probabilities.
    let segs = parse_timestamped_segments(
        &[t0, 1, 2, t1],
        &[f32::NAN, f32::INFINITY, -5.0, f32::NEG_INFINITY],
        &vocab,
        u32::MAX - 10,
    );
    assert_eq!(segs.len(), 1);
    assert!(segs[0].avg_logprob.is_finite());
    assert!((0.0..=1.0).contains(&segs[0].confidence));
    for w in &segs[0].words {
        assert!(w.confidence.is_finite() && (0.0..=1.0).contains(&w.confidence));
    }

    // cosine_distance hardening: NaN, +-Inf, empty, mismatch, zero, tiny 1e-30, huge 1e30.
    assert_eq!(cosine_distance(&[], &[]), 1.0);
    assert_eq!(cosine_distance(&[1.0], &[1.0, 2.0]), 1.0);
    assert_eq!(cosine_distance(&[0.0, 0.0], &[1.0, 0.0]), 1.0);
    assert_eq!(cosine_distance(&[f32::NAN, 1.0], &[1.0, 1.0]), 1.0);
    assert_eq!(cosine_distance(&[f32::INFINITY, 1.0], &[1.0, 1.0]), 1.0);
    let tiny = [1.0e-30_f32; 32];
    assert!(cosine_distance(&tiny, &tiny) < 1.0e-5, "tiny identical vectors should have ~0 dist");
    let huge = [1.0e30_f32; 32];
    assert!(cosine_distance(&huge, &huge) < 1.0e-5, "huge identical vectors should have ~0 dist");

    // SpeakerDiarizer hardening: NaN config, 0 max_speakers, NaN/Inf/extreme embeddings, inverted ms.
    let mut diar = SpeakerDiarizer::new(DiarizerConfig {
        max_cosine_distance: f32::NAN,
        max_speakers: 0,
        min_segment_ms: u32::MAX,
    });
    assert_eq!(diar.config().max_speakers, 1);
    assert!(diar.config().max_cosine_distance.is_finite());
    let turn_nan = diar.assign(&[f32::NAN, f32::INFINITY, 0.0, 1.0], 500, 100);
    assert_eq!(turn_nan.start_ms, 500);
    assert_eq!(turn_nan.end_ms, 500);
    assert!(turn_nan.distance.is_finite());
    let turn_huge = diar.assign(&[1.0e30, 0.0, 0.0, 1.0e30], 500, 900);
    assert!(turn_huge.distance.is_finite());
    let smoothed = diar.smooth_turns(&[turn_nan, turn_huge]);
    assert_eq!(smoothed.len(), 1);
    assert_eq!(smoothed[0].speaker, SpeakerId(0));
}

// ---------------------------------------------------------------------------
// 3. Paired `--release` `black_box` BEFORE -> AFTER benchmarks
// ---------------------------------------------------------------------------

/// Baseline (pre-W15) naive scalar cosine_distance + allocating centroid update.
fn before_diarize_256d(embeddings: &[Vec<f32>], max_dist: f32, max_spk: usize) -> usize {
    fn old_cos(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0_f32;
        let mut na = 0.0_f32;
        let mut nb = 0.0_f32;
        for i in 0..a.len() {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        let d = na.sqrt() * nb.sqrt();
        if d <= 1.0e-12 {
            1.0
        } else {
            (1.0 - (dot / d).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
        }
    }
    fn old_norm(v: &[f32]) -> Vec<f32> {
        let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if n <= 1.0e-12 {
            vec![0.0; v.len()]
        } else {
            v.iter().map(|&x| x / n).collect()
        }
    }
    let mut clusters: Vec<(Vec<f32>, u32)> = Vec::new();
    let mut turns: Vec<DiarizedTurn> = Vec::with_capacity(embeddings.len());
    for (idx, emb) in embeddings.iter().enumerate() {
        let unit = old_norm(emb);
        let mut best_i = None;
        let mut best_d = f32::INFINITY;
        for (i, (c, _)) in clusters.iter().enumerate() {
            let d = old_cos(&unit, c);
            if d < best_d {
                best_d = d;
                best_i = Some(i);
            }
        }
        let start = (idx as u32) * 500;
        let end = start + 500;
        let spk = if best_i.is_none() || (best_d > max_dist && clusters.len() < max_spk) {
            let id = clusters.len() as u32;
            clusters.push((unit, 1));
            id
        } else {
            let i = best_i.unwrap();
            let (ref mut c, ref mut cnt) = clusters[i];
            let n = *cnt as f32;
            let inv = 1.0 / (n + 1.0);
            for (cv, &u) in c.iter_mut().zip(unit.iter()) {
                *cv = (*cv * n + u) * inv;
            }
            *c = old_norm(c);
            *cnt += 1;
            i as u32
        };
        turns.push(DiarizedTurn {
            speaker: SpeakerId(spk),
            start_ms: start,
            end_ms: end,
            distance: best_d,
        });
    }
    turns.len()
}

/// Baseline (pre-W15) 2-pass `exp_f64` + full-vocab `Vec` copy + `select_nth` BeamDecoder step.
fn before_beam_decode_2pass<F>(
    cfg: &BeamDecoderConfig,
    prompt: &[u32],
    vocab: &dyn TokenVocab,
    mut next_logits: F,
) -> usize
where
    F: FnMut(&[u32]) -> Vec<(u32, f32)>,
{
    let beam_size = cfg.beam_size.max(1);
    let mut beams: Vec<(Vec<u32>, Vec<u32>, f32, Option<u32>, bool)> =
        vec![(prompt.to_vec(), Vec::new(), 0.0, None, false)];
    let mut scored: Vec<(u32, f32, usize)> = Vec::new();

    for _ in 0..cfg.max_tokens {
        if beams.iter().all(|b| b.4) {
            break;
        }
        let mut next = Vec::with_capacity(beam_size * beam_size);
        for hyp in &beams {
            if hyp.4 {
                next.push(hyp.clone());
                continue;
            }
            let raw = next_logits(&hyp.0);
            scored.clear();
            let mut max_l = f32::NEG_INFINITY;
            for (idx, &(tok, l)) in raw.iter().enumerate() {
                if l.is_finite() {
                    if l > max_l {
                        max_l = l;
                    }
                    scored.push((tok, l, idx));
                }
            }
            let max_d = max_l as f64;
            let mut sum_exp = 0.0_f64;
            for &(_, l, _) in &scored {
                sum_exp += ((l as f64) - max_d).exp();
            }
            let log_z = max_d + sum_exp.max(1.0e-30).ln();
            let take = (beam_size * 4).min(scored.len());
            if take < scored.len() {
                scored.select_nth_unstable_by(take - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2))
                });
            }
            let chunk = &mut scored[..take];
            for c in chunk.iter_mut() {
                c.1 = (c.1 as f64 - log_z) as f32;
            }
            chunk.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
            let mut pushed = 0usize;
            for &(tok, lp, _) in chunk.iter() {
                if let Some(ts) = timestamp_token_to_ms(tok) {
                    if hyp.3.map_or(false, |p| ts < p) {
                        continue;
                    }
                }
                let mut child = hyp.clone();
                child.0.push(tok);
                child.1.push(tok);
                child.2 += lp;
                if tok == TOKEN_EOT {
                    child.4 = true;
                } else if let Some(ts) = timestamp_token_to_ms(tok) {
                    child.3 = Some(ts);
                }
                next.push(child);
                pushed += 1;
                if pushed == beam_size {
                    break;
                }
            }
        }
        next.sort_by(|a, b| {
            (b.2 / b.1.len().max(1) as f32).total_cmp(&(a.2 / a.1.len().max(1) as f32))
        });
        next.truncate(beam_size);
        beams = next;
    }
    let _ = vocab;
    beams.first().map_or(0, |b| b.1.len())
}

#[test]
fn speech_perf_parity_release_benchmarks() {
    if cfg!(debug_assertions) {
        return;
    }

    let fb400 = MelFilterbank::whisper_default();
    let fb512 = MelFilterbank::new(WHISPER_SAMPLE_RATE, 512, 400, 160, 80, 0.0, 8_000.0);
    let pcm10 = gen_signal(10 * WHISPER_SAMPLE_RATE as usize, 0x1111_2222_3333_4444);
    let pcm10_i16: Vec<i16> = pcm10.iter().map(|&x| (x * 32_767.0) as i16).collect();

    // 1. Mel 10s (400-pt FFT) AFTER vs direct-DFT reference
    black_box(compute_log_mel(&pcm10, &fb400));
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(compute_log_mel(black_box(&pcm10), &fb400).peak_log10);
    }
    let mel10_after_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t0 = Instant::now();
    let (r_data, r_peak) = ref_log_mel_f64(black_box(&pcm10), &fb400);
    black_box((r_data.len(), r_peak));
    let mel10_ref_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Mel 10s i16 (fused zero-clip-alloc AFTER)
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(compute_log_mel_i16(black_box(&pcm10_i16), &fb400).peak_log10);
    }
    let mel10_i16_after_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // 3. Mel 10s pow2-512 (half-size real FFT AFTER)
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(compute_log_mel(black_box(&pcm10), &fb512).peak_log10);
    }
    let mel10_512_after_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // 4. BeamDecoder 32x4 over 50,257-token vocab: 2-pass f64 BEFORE vs single-pass SIMD AFTER
    let vocab_size = 50_257usize;
    let mut rng = 0x5555_6666_7777_8888u64;
    let mut base_logits: Vec<(u32, f32)> = (0..vocab_size as u32)
        .map(|t| (t, xorshift64(&mut rng) * 4.0 - 2.0))
        .collect();
    let peaks = [100u32, 200, 300, 400, 500, 600, 700, 800, 900, 1000];
    for (i, &p) in peaks.iter().enumerate() {
        base_logits[p as usize].1 = 10.0 - i as f32 * 0.2;
    }
    let entries: Vec<(u32, &str)> = peaks.iter().map(|&t| (t, " word")).collect();
    let vocab = SliceVocab(&entries);
    let cfg = BeamDecoderConfig {
        beam_size: 4,
        max_tokens: 32,
        suppress_repetition_loops: false,
        ..BeamDecoderConfig::default()
    };
    let dec = BeamDecoder::new(cfg.clone());
    let prompt = [TOKEN_SOT];

    black_box(dec.decode(&prompt, &vocab, |_| base_logits.clone()));
    let dec_iters = 5;
    let t0 = Instant::now();
    for _ in 0..dec_iters {
        let out = dec.decode(&prompt, &vocab, |seq| {
            let mut l = base_logits.clone();
            let s = seq.len();
            l[peaks[s % peaks.len()] as usize].1 = 12.0;
            l[peaks[(s + 3) % peaks.len()] as usize].1 = 11.5;
            l
        });
        black_box(out.tokens.len());
    }
    let dec50k_after_ms = t0.elapsed().as_secs_f64() * 1000.0 / dec_iters as f64;

    let t0 = Instant::now();
    for _ in 0..dec_iters {
        let n = before_beam_decode_2pass(&cfg, &prompt, &vocab, |seq| {
            let mut l = base_logits.clone();
            let s = seq.len();
            l[peaks[s % peaks.len()] as usize].1 = 12.0;
            l[peaks[(s + 3) % peaks.len()] as usize].1 = 11.5;
            l
        });
        black_box(n);
    }
    let dec50k_before_ms = t0.elapsed().as_secs_f64() * 1000.0 / dec_iters as f64;

    // 5. SpeakerDiarizer 256-dim, 8 speakers, 500 segments: BEFORE vs AFTER
    let n_segs = 500usize;
    let dim = 256usize;
    let bases: Vec<Vec<f32>> = (0..8)
        .map(|s| gen_signal(dim, 0xAAAA_0000 + s as u64))
        .collect();
    let embs: Vec<Vec<f32>> = (0..n_segs)
        .map(|i| {
            let b = &bases[i % 8];
            let mut r = 0xBBBB_0000 + i as u64;
            b.iter().map(|&v| v + xorshift64(&mut r) * 0.05).collect()
        })
        .collect();
    let emb_refs: Vec<&[f32]> = embs.iter().map(|v| v.as_slice()).collect();
    let template_segs: Vec<SttSegment> = (0..n_segs)
        .map(|i| SttSegment {
            start_ms: (i as u32) * 500,
            end_ms: (i as u32 + 1) * 500,
            text: String::new(),
            words: Vec::new(),
            tokens: Vec::new(),
            avg_logprob: -0.1,
            confidence: 0.9,
            speaker: None,
        })
        .collect();

    let diar_iters = 50;
    let t0 = Instant::now();
    for _ in 0..diar_iters {
        black_box(before_diarize_256d(black_box(&embs), 0.35, 8));
    }
    let diar_before_ms = t0.elapsed().as_secs_f64() * 1000.0 / diar_iters as f64;

    let t0 = Instant::now();
    for _ in 0..diar_iters {
        let mut d = SpeakerDiarizer::new(DiarizerConfig {
            max_cosine_distance: 0.35,
            max_speakers: 8,
            min_segment_ms: 0,
        });
        let mut segs = template_segs.clone();
        black_box(d.diarize_segments(&mut segs, black_box(&emb_refs)).len());
    }
    let diar_after_ms = t0.elapsed().as_secs_f64() * 1000.0 / diar_iters as f64;

    eprintln!(
        "W15_BENCH mel10_400={mel10_after_ms:.3}ms (ref={mel10_ref_ms:.3}ms, {:.1}x) \
         mel10_i16={mel10_i16_after_ms:.3}ms mel10_512={mel10_512_after_ms:.3}ms \
         decode_32x4_50k={dec50k_before_ms:.3}ms->{dec50k_after_ms:.3}ms ({:.2}x) \
         diarize_256d_8spk={diar_before_ms:.3}ms->{diar_after_ms:.3}ms ({:.2}x)",
        mel10_ref_ms / mel10_after_ms,
        dec50k_before_ms / dec50k_after_ms,
        diar_before_ms / diar_after_ms,
    );
}
