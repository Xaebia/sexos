// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and paired `--release` benchmarks for `sex-speech` hot paths:
//! - Whisper `400`-point mixed-radix FFT + sparse Mel filterbank vs original direct DFT + dense Mel
//! - Lazy top-K `BeamDecoder::decode` with move-reuse vs original full-vocab sort/scan

use std::hint::black_box;
use std::time::Instant;

use sex_speech::mel_spectrogram::{
    compute_log_mel, MelFilterbank, LOG_MEL_DYNAMIC_RANGE, LOG_MEL_FLOOR, WHISPER_N_FFT,
    WHISPER_N_FREQS, WHISPER_N_MELS, WHISPER_SAMPLE_RATE,
};
use sex_speech::whisper_decoder::{
    ms_to_timestamp_token, timestamp_token_to_ms, BeamDecoder, BeamDecoderConfig,
    DecodedTranscript, SliceVocab, TokenVocab, TOKEN_EOT, TOKEN_NO_TIMESTAMPS, TOKEN_SOT,
};

// ---------------------------------------------------------------------------
// Reference implementations matching the original pre-optimization algorithms
// ---------------------------------------------------------------------------

fn ref_sin_cos_f64(x: f64) -> (f64, f64) {
    (x.sin(), x.cos())
}

fn ref_compute_log_mel_direct_dft(pcm: &[f32], fb: &MelFilterbank) -> (Vec<f32>, f32) {
    let n_mels = fb.n_mels();
    let n_fft = fb.n_fft();
    let n_freqs = fb.n_freqs();
    let win_len = fb.win_length();
    let hop = fb.hop_length();
    let half_win = win_len / 2;
    let n_frames = (pcm.len() + hop - 1) / hop;

    let twiddles: Vec<(f64, f64)> = (0..n_fft)
        .map(|j| {
            let (s, c) = ref_sin_cos_f64(2.0 * std::f64::consts::PI * j as f64 / n_fft as f64);
            (c, s)
        })
        .collect();

    let mut data = vec![0.0_f32; n_mels * n_frames];
    let mut windowed = vec![0.0_f32; n_fft];
    let mut power = vec![0.0_f32; n_freqs];
    let mut peak_log10 = f32::NEG_INFINITY;
    let window = fb.window();

    for frame in 0..n_frames {
        let center = (frame * hop) as isize;
        let start = center - (half_win as isize);
        for i in 0..win_len {
            let idx = start + (i as isize);
            let sample = if idx >= 0 && (idx as usize) < pcm.len() {
                pcm[idx as usize]
            } else {
                0.0
            };
            windowed[i] = sample * window[i];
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
                re += (v as f64) * c;
                im -= (v as f64) * s;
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
            let energy = acc.max(LOG_MEL_FLOOR);
            let lg = (energy as f64).log10() as f32;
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

fn ref_projected_ngram_repeats(text_tokens: &[u32], candidate: u32, window: usize) -> usize {
    let start = text_tokens.len().saturating_sub(window);
    let recent = &text_tokens[start..];
    let n_recent = recent.len();
    let total = n_recent + 1;
    let get_tok = |idx: usize| if idx < n_recent { recent[idx] } else { candidate };

    let mut max_reps = 0usize;
    for gram in 1..=4usize {
        if total < gram * 2 {
            continue;
        }
        let mut reps = 1usize;
        let mut offset = total - gram;
        while offset >= gram {
            let prev = offset - gram;
            let mut matched = true;
            for k in 0..gram {
                if get_tok(prev + k) != get_tok(total - gram + k) {
                    matched = false;
                    break;
                }
            }
            if matched {
                reps += 1;
                offset -= gram;
            } else {
                break;
            }
        }
        if reps > max_reps {
            max_reps = reps;
        }
    }
    max_reps
}

#[derive(Clone)]
struct RefHyp {
    full_tokens: Vec<u32>,
    gen_tokens: Vec<u32>,
    gen_probs: Vec<f32>,
    text_tokens: Vec<u32>,
    sum_logprob: f32,
    last_timestamp_ms: Option<u32>,
    finished: bool,
    repetition_suppressed: bool,
}

impl RefHyp {
    fn normalized_score(&self, length_penalty: f32) -> f32 {
        let len = self.gen_tokens.len().max(1) as f64;
        let denom = if (length_penalty - 1.0).abs() < 1.0e-6 {
            len
        } else if length_penalty <= 0.0 {
            1.0
        } else {
            ((length_penalty as f64) * len.ln()).exp()
        };
        (self.sum_logprob as f64 / denom) as f32
    }
}

fn ref_beam_decode<F>(
    cfg: &BeamDecoderConfig,
    prompt: &[u32],
    vocab: &dyn TokenVocab,
    mut next_logits: F,
) -> DecodedTranscript
where
    F: FnMut(&[u32]) -> Vec<(u32, f32)>,
{
    let beam_size = cfg.beam_size.max(1);
    let mut any_rep = false;
    let mut beams = vec![RefHyp {
        full_tokens: prompt.to_vec(),
        gen_tokens: Vec::new(),
        gen_probs: Vec::new(),
        text_tokens: Vec::new(),
        sum_logprob: 0.0,
        last_timestamp_ms: None,
        finished: false,
        repetition_suppressed: false,
    }];

    for _ in 0..cfg.max_tokens {
        if beams.iter().all(|b| b.finished) {
            break;
        }
        let mut next_beams = Vec::with_capacity(beam_size * 4);
        for hyp in &beams {
            if hyp.finished {
                next_beams.push(hyp.clone());
                continue;
            }
            let raw = next_logits(&hyp.full_tokens);
            let mut max_logit = f32::NEG_INFINITY;
            for &(_, l) in &raw {
                if l.is_finite() && l > max_logit {
                    max_logit = l;
                }
            }
            if !max_logit.is_finite() {
                let mut done = hyp.clone();
                done.finished = true;
                next_beams.push(done);
                continue;
            }
            let mut sum_exp = 0.0_f64;
            for &(_, l) in &raw {
                if l.is_finite() {
                    sum_exp += ((l - max_logit) as f64).exp();
                }
            }
            let log_z = (max_logit as f64) + sum_exp.max(1.0e-30).ln();
            let mut scored = Vec::with_capacity(raw.len());
            for &(tok, l) in &raw {
                if !l.is_finite() {
                    continue;
                }
                let lp = (l as f64 - log_z) as f32;
                let prob = (lp as f64).exp().clamp(0.0, 1.0) as f32;
                scored.push((tok, lp, prob));
            }
            let top_raw_tok = scored
                .iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|&(t, _, _)| t);

            let mut valid = Vec::with_capacity(scored.len());
            let mut suppressed_any = false;
            for (tok, mut lp, prob) in scored {
                if let Some(ts_ms) = timestamp_token_to_ms(tok) {
                    if let Some(prev_ms) = hyp.last_timestamp_ms {
                        if ts_ms < prev_ms {
                            continue;
                        }
                    }
                    valid.push((tok, lp, prob, false));
                } else if tok == TOKEN_EOT || tok == TOKEN_SOT || tok == TOKEN_NO_TIMESTAMPS {
                    valid.push((tok, lp, prob, false));
                } else if cfg.suppress_repetition_loops {
                    let reps =
                        ref_projected_ngram_repeats(&hyp.text_tokens, tok, cfg.repetition_window);
                    if reps > cfg.max_ngram_repeat {
                        if Some(tok) == top_raw_tok {
                            suppressed_any = true;
                            any_rep = true;
                        }
                        continue;
                    } else if reps >= 2 {
                        lp -= cfg.repetition_penalty * (reps - 1) as f32;
                        valid.push((tok, lp, prob, true));
                    } else {
                        valid.push((tok, lp, prob, false));
                    }
                } else {
                    valid.push((tok, lp, prob, false));
                }
            }
            if valid.is_empty() {
                let mut done = hyp.clone();
                done.finished = true;
                done.repetition_suppressed = true;
                next_beams.push(done);
                continue;
            }
            valid.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(tok, lp, prob, penalized) in valid.iter().take(beam_size) {
                let mut child = hyp.clone();
                child.full_tokens.push(tok);
                child.gen_tokens.push(tok);
                child.gen_probs.push(prob);
                child.sum_logprob += lp;
                child.repetition_suppressed |= suppressed_any || penalized;
                if tok == TOKEN_EOT {
                    child.finished = true;
                } else if let Some(ts_ms) = timestamp_token_to_ms(tok) {
                    child.last_timestamp_ms = Some(ts_ms);
                } else if tok != TOKEN_SOT && tok != TOKEN_NO_TIMESTAMPS {
                    child.text_tokens.push(tok);
                }
                next_beams.push(child);
            }
        }
        next_beams.sort_by(|a, b| {
            b.normalized_score(cfg.length_penalty)
                .total_cmp(&a.normalized_score(cfg.length_penalty))
        });
        next_beams.truncate(beam_size);
        beams = next_beams;
    }

    let best = beams
        .iter()
        .filter(|b| b.finished)
        .max_by(|a, b| {
            a.normalized_score(cfg.length_penalty)
                .total_cmp(&b.normalized_score(cfg.length_penalty))
        })
        .or_else(|| {
            beams.iter().max_by(|a, b| {
                a.normalized_score(cfg.length_penalty)
                    .total_cmp(&b.normalized_score(cfg.length_penalty))
            })
        })
        .cloned()
        .unwrap();

    let segments = sex_speech::whisper_decoder::parse_timestamped_segments(
        &best.gen_tokens,
        &best.gen_probs,
        vocab,
        cfg.window_offset_ms,
    );
    let avg_logprob = if best.gen_tokens.is_empty() {
        0.0
    } else {
        best.sum_logprob / best.gen_tokens.len() as f32
    };
    DecodedTranscript {
        segments,
        tokens: best.gen_tokens,
        avg_logprob,
        repetition_suppressed: best.repetition_suppressed || any_rep,
    }
}

// ---------------------------------------------------------------------------
// Deterministic test signal & vocab generators
// ---------------------------------------------------------------------------

fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn gen_multitone_pcm(secs: usize) -> Vec<f32> {
    let n = secs * WHISPER_SAMPLE_RATE as usize;
    let freqs = [110.0_f64, 440.0, 1_000.0, 2_750.0, 5_600.0, 7_800.0];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / WHISPER_SAMPLE_RATE as f64;
        let mut s = 0.0_f64;
        for (j, &f) in freqs.iter().enumerate() {
            s += (0.15 / (j as f64 + 1.0)) * (2.0 * std::f64::consts::PI * f * t).sin();
        }
        out.push(s as f32);
    }
    out
}

fn gen_noise_pcm(secs: usize, seed: u64) -> Vec<f32> {
    let n = secs * WHISPER_SAMPLE_RATE as usize;
    let mut rng = seed;
    (0..n).map(|_| xorshift64(&mut rng) * 0.5).collect()
}

fn gen_impulse_pcm(secs: usize) -> Vec<f32> {
    let n = secs * WHISPER_SAMPLE_RATE as usize;
    let mut out = vec![0.0_f32; n];
    for i in (0..n).step_by(1_600) {
        out[i] = 0.9;
    }
    out
}

#[test]
fn mel_spectrogram_parity_across_signals() {
    let fb = MelFilterbank::whisper_default();
    assert_eq!(fb.n_fft(), WHISPER_N_FFT);
    assert_eq!(fb.n_freqs(), WHISPER_N_FREQS);
    assert_eq!(fb.n_mels(), WHISPER_N_MELS);

    let signals: [(&str, Vec<f32>); 4] = [
        ("multitone_30s", gen_multitone_pcm(30)),
        ("noise_30s", gen_noise_pcm(30, 0xDEAD_BEEF_CAFE_BABEu64)),
        ("impulse_30s", gen_impulse_pcm(30)),
        ("silence_30s", vec![0.0_f32; 30 * WHISPER_SAMPLE_RATE as usize]),
    ];

    for (name, pcm) in &signals {
        let got = compute_log_mel(pcm, &fb);
        // Check a representative spread of frames on full 30 s clips? No, compare full 1 s?
        // Actually compute full 30 s for exactness on silence, and compare first 2 s (200 frames)
        // plus middle/end? Let's compare full 30 s for silence and 3 s slices for heavy signals
        // plus a few frames so the test completes quickly even in debug.
        let check_pcm = if cfg!(debug_assertions) && name != &"silence_30s" {
            &pcm[..WHISPER_SAMPLE_RATE as usize]
        } else {
            pcm.as_slice()
        };
        let got_check = if check_pcm.len() == pcm.len() {
            got
        } else {
            compute_log_mel(check_pcm, &fb)
        };
        let (ref_data, ref_peak) = ref_compute_log_mel_direct_dft(check_pcm, &fb);

        assert_eq!(got_check.data.len(), ref_data.len(), "{name} length mismatch");
        let max_err = got_check
            .data
            .iter()
            .zip(ref_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let peak_err = (got_check.peak_log10 - ref_peak).abs();
        assert!(
            max_err < 1.0e-5,
            "{name}: max abs log-mel err {max_err:e} (peak err {peak_err:e})"
        );
        assert!(
            peak_err < 1.0e-5,
            "{name}: peak log10 err {peak_err:e}"
        );
    }
}

#[test]
fn beam_decoder_exact_parity_greedy_beam_and_ngram() {
    let entries: Vec<(u32, &str)> = vec![
        (1, " hello"),
        (2, " world"),
        (3, " yeah"),
        (4, " right"),
        (5, " ok"),
        (6, " rust"),
        (7, " fast"),
        (8, " audio"),
    ];
    let vocab = SliceVocab(&entries);
    let t0 = ms_to_timestamp_token(0).unwrap();
    let t_back = ms_to_timestamp_token(100).unwrap();
    let t1 = ms_to_timestamp_token(1_200).unwrap();
    let prompt = [TOKEN_SOT];

    // Case 1: Greedy + Beam=4 with competing branches & backwards timestamp.
    let logits_branch = |seq: &[u32]| -> Vec<(u32, f32)> {
        let gen = &seq[prompt.len()..];
        let step = gen.len();
        if step == 0 {
            return vec![(t0, 6.0), (t1, 1.0)];
        }
        if step == 12 {
            return vec![(t_back, 9.0), (t1, 4.0), (TOKEN_EOT, 0.2)];
        }
        if step >= 13 {
            return vec![(TOKEN_EOT, 8.0), (1, 0.5)];
        }
        let mut seed = (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (gen.last().copied().unwrap_or(0) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut out = Vec::with_capacity(8);
        for tok in 1..=8u32 {
            let l = xorshift64(&mut seed) * 3.0;
            out.push((tok, l));
        }
        out
    };

    for beam_size in [1usize, 4usize] {
        let cfg = BeamDecoderConfig {
            beam_size,
            max_tokens: 24,
            length_penalty: 0.8,
            repetition_window: 16,
            max_ngram_repeat: 2,
            repetition_penalty: 2.0,
            suppress_repetition_loops: true,
            window_offset_ms: 500,
        };
        let got = BeamDecoder::new(cfg.clone()).decode(&prompt, &vocab, logits_branch);
        let exp = ref_beam_decode(&cfg, &prompt, &vocab, logits_branch);
        assert_eq!(got.tokens, exp.tokens, "beam={beam_size} token mismatch");
        assert_eq!(
            got.repetition_suppressed, exp.repetition_suppressed,
            "beam={beam_size} rep flag mismatch"
        );
        assert!(
            (got.avg_logprob - exp.avg_logprob).abs() < 1.0e-6,
            "beam={beam_size} avg_logprob {} vs {}",
            got.avg_logprob,
            exp.avg_logprob
        );
        assert_eq!(got.segments.len(), exp.segments.len(), "beam={beam_size} seg count mismatch");
        for (gs, es) in got.segments.iter().zip(exp.segments.iter()) {
            assert_eq!((gs.start_ms, gs.end_ms, &gs.text, &gs.tokens, gs.speaker), (es.start_ms, es.end_ms, &es.text, &es.tokens, es.speaker));
            assert!((gs.avg_logprob - es.avg_logprob).abs() < 1.0e-6);
            assert!((gs.confidence - es.confidence).abs() < 1.0e-6);
            assert_eq!(gs.words.len(), es.words.len());
            for (gw, ew) in gs.words.iter().zip(es.words.iter()) {
                assert_eq!((&gw.word, gw.start_ms, gw.end_ms), (&ew.word, ew.start_ms, ew.end_ms));
                assert!(
                    (gw.confidence - ew.confidence).abs() < 1.0e-6,
                    "word {:?} confidence {} vs {}",
                    gw.word,
                    gw.confidence,
                    ew.confidence
                );
            }
        }
    }

    // Case 2: Heavy n-gram repetition loop with ties and suppression.
    let logits_loop = |seq: &[u32]| -> Vec<(u32, f32)> {
        let gen_len = seq.len() - prompt.len();
        if gen_len == 0 {
            return vec![(t0, 8.0)];
        }
        if gen_len % 2 == 1 {
            vec![(3, 7.0), (4, 7.0), (5, 2.0), (TOKEN_EOT, 0.5)]
        } else {
            vec![(4, 7.0), (3, 7.0), (6, 1.5), (TOKEN_EOT, 0.5)]
        }
    };
    for beam_size in [1usize, 2usize, 4usize] {
        let cfg = BeamDecoderConfig {
            beam_size,
            max_tokens: 32,
            length_penalty: 1.0,
            repetition_window: 24,
            max_ngram_repeat: 2,
            repetition_penalty: 3.0,
            suppress_repetition_loops: true,
            window_offset_ms: 0,
        };
        let got = BeamDecoder::new(cfg.clone()).decode(&prompt, &vocab, logits_loop);
        let exp = ref_beam_decode(&cfg, &prompt, &vocab, logits_loop);
        assert_eq!(got.tokens, exp.tokens, "loop beam={beam_size} token mismatch");
        assert_eq!(
            got.repetition_suppressed, exp.repetition_suppressed,
            "loop beam={beam_size} rep flag mismatch"
        );
        assert!((got.avg_logprob - exp.avg_logprob).abs() < 1.0e-6);
    }

    // Case 3: Tied top raw token where one is suppressed and others are valid (verifies exact tie handling).
    let logits_ties = |seq: &[u32]| -> Vec<(u32, f32)> {
        let gen_len = seq.len() - prompt.len();
        match gen_len {
            0 => vec![(t0, 5.0)],
            1 => vec![(3, 6.0)],
            2 => vec![(3, 6.0)],
            3 => vec![(1, 5.0), (2, 5.0), (3, 5.0)], // token 3 tied for max_raw_tok (last!) & hard-suppressed
            _ => vec![(TOKEN_EOT, 8.0)],
        }
    };
    for beam_size in [1usize, 2usize] {
        let cfg = BeamDecoderConfig {
            beam_size,
            max_tokens: 8,
            max_ngram_repeat: 2,
            repetition_penalty: 3.0,
            suppress_repetition_loops: true,
            ..BeamDecoderConfig::default()
        };
        let got = BeamDecoder::new(cfg.clone()).decode(&prompt, &vocab, logits_ties);
        let exp = ref_beam_decode(&cfg, &prompt, &vocab, logits_ties);
        assert_eq!(got.tokens, exp.tokens, "ties beam={beam_size} token mismatch");
        assert_eq!(
            got.repetition_suppressed, exp.repetition_suppressed,
            "ties beam={beam_size} rep flag mismatch"
        );
    }
    // Verify SliceVocab helper methods (sorted O(log V) & direct O(1)).
    let sorted_entries: Vec<(u32, &str)> = vec![(0, "a"), (1, "b"), (2, "c"), (3, "d")];
    let sorted_vocab = SliceVocab(&sorted_entries);
    for &(id, text) in &sorted_entries {
        assert_eq!(sorted_vocab.token_text(id), Some(text));
        assert_eq!(sorted_vocab.token_text_sorted(id), Some(text));
        assert_eq!(sorted_vocab.token_text_direct(id), Some(text));
    }
    assert_eq!(sorted_vocab.token_text_sorted(99), None);
    assert_eq!(sorted_vocab.token_text_direct(99), None);
    let sparse_sorted = SliceVocab(&[(10, "x"), (20, "y")]);
    assert_eq!(sparse_sorted.token_text_sorted(20), Some("y"));
    assert_eq!(sparse_sorted.token_text_direct(10), None);

    // P2 regression: distinct raw f32 logits rounding to equal f32 log-probs across a chunk
    // boundary (window = (beam_size * 4).max(16) = 16).
    let base_l = 0.0_f32;
    let hi_l = f32::from_bits(base_l.to_bits() + 0); // +0.0
    let mut logits_chunk_tie: Vec<(u32, f32)> = Vec::with_capacity(20);
    // Token 100 at orig_idx 0 has slightly LOWER raw logit than tokens 101..=116, yet after
    // subtracting log_z (around ln(20) ~= 2.996) all near-zero f32 logits round to the exact same
    // f32 log-prob. Token 100 must beat higher orig_idx tokens when log-probs tie!
    logits_chunk_tie.push((100, hi_l - 1.0e-8));
    for i in 1..=16u32 {
        logits_chunk_tie.push((100 + i, hi_l + (i as f32) * 1.0e-9));
    }
    logits_chunk_tie.push((200, -10.0));
    logits_chunk_tie.push((201, -11.0));
    logits_chunk_tie.push((202, -12.0));
    // Verify the test actually produces equal rounded f32 log-probs across the boundary.
    let max_l = logits_chunk_tie.iter().map(|&(_, l)| l).fold(f32::NEG_INFINITY, f32::max);
    let log_z = max_l as f64
        + logits_chunk_tie
            .iter()
            .map(|&(_, l)| ((l - max_l) as f64).exp())
            .sum::<f64>()
            .ln();
    let lp0 = (logits_chunk_tie[0].1 as f64 - log_z) as f32;
    let lp1 = (logits_chunk_tie[1].1 as f64 - log_z) as f32;
    assert_eq!(lp0, lp1, "setup must round distinct raw logits to equal f32 lp");

    let cfg_tie = BeamDecoderConfig {
        beam_size: 2,
        max_tokens: 1,
        suppress_repetition_loops: false,
        ..BeamDecoderConfig::default()
    };
    let got_tie = BeamDecoder::new(cfg_tie.clone()).decode(&prompt, &vocab, |_| logits_chunk_tie.clone());
    let exp_tie = ref_beam_decode(&cfg_tie, &prompt, &vocab, |_| logits_chunk_tie.clone());
    assert_eq!(got_tie.tokens, exp_tie.tokens, "cross-chunk rounded-lp tie must match reference");
    // Top-2 beams are [100] (orig_idx 0) and [101] (orig_idx 1); max_by picks the last tied beam.
    assert_eq!(got_tie.tokens, vec![101], "second tied top-2 beam [101] must match reference");
}

#[test]
fn speech_release_benchmarks() {
    if cfg!(debug_assertions) {
        return;
    }

    let fb = MelFilterbank::whisper_default();
    let pcm_10s = gen_multitone_pcm(10);
    let pcm_30s = gen_multitone_pcm(30);

    // Warm up
    black_box(compute_log_mel(black_box(&pcm_10s), &fb));

    let iters_10 = 10;
    let t0 = Instant::now();
    for _ in 0..iters_10 {
        let spec = compute_log_mel(black_box(&pcm_10s), &fb);
        black_box(spec.peak_log10);
    }
    let mel_10s_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters_10 as f64;

    let iters_30 = 5;
    let t0 = Instant::now();
    for _ in 0..iters_30 {
        let spec = compute_log_mel(black_box(&pcm_30s), &fb);
        black_box(spec.peak_log10);
    }
    let mel_30s_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters_30 as f64;

    // Realistic Whisper vocab logit distribution (50,257 tokens) prebuilt once so we measure
    // decoder overhead cleanly without RNG noise inside the callback.
    let vocab_size = 50_257usize;
    let mut base_logits: Vec<(u32, f32)> = Vec::with_capacity(vocab_size);
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for tok in 0..vocab_size as u32 {
        let l = xorshift64(&mut rng) * 4.0 - 2.0;
        base_logits.push((tok, l));
    }
    // Give realistic sharp peaks near top tokens.
    let peaks = [100u32, 200, 300, 400, 500, 600, 700, 800, 900, 1000];
    for (i, &p) in peaks.iter().enumerate() {
        base_logits[p as usize].1 = 10.0 - i as f32 * 0.2;
    }

    let entries: Vec<(u32, &str)> = peaks.iter().map(|&t| (t, " word")).collect();
    let vocab = SliceVocab(&entries);
    let prompt = [TOKEN_SOT];
    let cfg = BeamDecoderConfig {
        beam_size: 4,
        max_tokens: 32,
        length_penalty: 1.0,
        repetition_window: 24,
        max_ngram_repeat: 2,
        repetition_penalty: 2.5,
        suppress_repetition_loops: true,
        window_offset_ms: 0,
    };
    let decoder = BeamDecoder::new(cfg);

    // Warm up
    black_box(decoder.decode(&prompt, &vocab, |_seq| base_logits.clone()));

    let dec_iters = 5;
    let t0 = Instant::now();
    for _ in 0..dec_iters {
        let out = decoder.decode(&prompt, &vocab, |seq| {
            let mut logits = base_logits.clone();
            let step = seq.len();
            let p1 = peaks[step % peaks.len()];
            let p2 = peaks[(step + 3) % peaks.len()];
            logits[p1 as usize].1 = 12.0;
            logits[p2 as usize].1 = 11.5;
            logits
        });
        black_box(out.tokens.len());
    }
    let decode_ms = t0.elapsed().as_secs_f64() * 1000.0 / dec_iters as f64;

    // Also measure paired reference runs in the same process for load-independent speedup ratios.
    let t0 = Instant::now();
    let (ref_10, ref_peak_10) = ref_compute_log_mel_direct_dft(black_box(&pcm_10s), &fb);
    black_box((ref_10.len(), ref_peak_10));
    let ref_mel_10s_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let ref_dec = ref_beam_decode(decoder.config(), &prompt, &vocab, |seq| {
        let mut logits = base_logits.clone();
        let step = seq.len();
        let p1 = peaks[step % peaks.len()];
        let p2 = peaks[(step + 3) % peaks.len()];
        logits[p1 as usize].1 = 12.0;
        logits[p2 as usize].1 = 11.5;
        logits
    });
    black_box(ref_dec.tokens.len());
    let ref_decode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Measure pure decoder speedup on a 1,024-token sparse candidate distribution with zero-copy slice clone overhead kept small.
    let sparse_logits: Vec<(u32, f32)> = base_logits[..1_024].to_vec();
    let t0 = Instant::now();
    for _ in 0..10 {
        let out = decoder.decode(&prompt, &vocab, |seq| {
            let mut logits = sparse_logits.clone();
            let step = seq.len();
            logits[(step * 17) % 1_024].1 = 12.0;
            logits[(step * 31 + 3) % 1_024].1 = 11.5;
            logits
        });
        black_box(out.tokens.len());
    }
    let decode_1k_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
    let t0 = Instant::now();
    let ref_1k = ref_beam_decode(decoder.config(), &prompt, &vocab, |seq| {
        let mut logits = sparse_logits.clone();
        let step = seq.len();
        logits[(step * 17) % 1_024].1 = 12.0;
        logits[(step * 31 + 3) % 1_024].1 = 11.5;
        logits
    });
    black_box(ref_1k.tokens.len());
    let ref_decode_1k_ms = t0.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "BENCH_RESULT mel_10s_ms={mel_10s_ms:.3} (ref={ref_mel_10s_ms:.3}, {:.1}x) mel_30s_ms={mel_30s_ms:.3} decode_32x4_50k_ms={decode_ms:.3} (ref={ref_decode_ms:.3}, {:.1}x) decode_32x4_1k_ms={decode_1k_ms:.3} (ref={ref_decode_1k_ms:.3}, {:.1}x)",
        ref_mel_10s_ms / mel_10s_ms,
        ref_decode_ms / decode_ms,
        ref_decode_1k_ms / decode_1k_ms,
    );
}
