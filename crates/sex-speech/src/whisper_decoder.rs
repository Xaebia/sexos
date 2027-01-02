// SPDX-License-Identifier: GPL-3.0-only
//! Whisper-style timestamped STT segment decoder and online speaker diarizer
//! (`#![no_std]` + `alloc`).
//!
//! Includes:
//! - [`BeamDecoder`]: greedy (`beam_size = 1`) and bounded beam-search decoder with
//!   Whisper timestamp token parsing (`<|0.00|>..=<|30.00|>`), monotonic timestamp
//!   enforcement, n-gram repetition-loop suppression, and word-level confidence scores.
//! - [`SpeakerDiarizer`]: online cosine-distance voice-embedding clustering into
//!   `SpeakerId(0..N)` turns with minimum-segment smoothing for podcasts & interviews.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::mel_spectrogram::{exp_f32_neg, exp_f64, ln_f64, sqrt_f32};

/// End-of-transcript special token (Whisper multilingual/English convention).
pub const TOKEN_EOT: u32 = 50_257;
/// Start-of-transcript special token.
pub const TOKEN_SOT: u32 = 50_258;
/// Suppress-timestamps control token.
pub const TOKEN_NO_TIMESTAMPS: u32 = 50_363;
/// First Whisper timestamp token: `<|0.00|>`.
pub const TOKEN_TIMESTAMP_BEGIN: u32 = 50_364;
/// Last Whisper timestamp token: `<|30.00|>` (1500 steps of 20 ms).
pub const TOKEN_TIMESTAMP_END: u32 = TOKEN_TIMESTAMP_BEGIN + 1_500;
/// Milliseconds per Whisper timestamp step (`0.02 s`).
pub const TIMESTAMP_STEP_MS: u32 = 20;

/// Returns `true` if `token_id` is in `<|0.00|>..=<|30.00|>`.
#[inline]
pub fn is_timestamp_token(token_id: u32) -> bool {
    (TOKEN_TIMESTAMP_BEGIN..=TOKEN_TIMESTAMP_END).contains(&token_id)
}

/// Converts a Whisper timestamp token id to milliseconds (`0..=30_000`).
#[inline]
pub fn timestamp_token_to_ms(token_id: u32) -> Option<u32> {
    if is_timestamp_token(token_id) {
        Some((token_id - TOKEN_TIMESTAMP_BEGIN) * TIMESTAMP_STEP_MS)
    } else {
        None
    }
}

/// Converts milliseconds (`0..=30_000`, rounded to nearest 20 ms step) to a timestamp token id.
#[inline]
pub fn ms_to_timestamp_token(ms: u32) -> Option<u32> {
    if ms > 30_000 {
        return None;
    }
    let step = (ms + TIMESTAMP_STEP_MS / 2) / TIMESTAMP_STEP_MS;
    Some(TOKEN_TIMESTAMP_BEGIN + step.min(1_500))
}

/// Formats a timestamp token id as Whisper notation, e.g. `"<|1.24|>"`.
pub fn format_timestamp_token(token_id: u32) -> Option<String> {
    let ms = timestamp_token_to_ms(token_id)?;
    let secs = ms / 1_000;
    let centis = (ms % 1_000) / 10;
    Some(format!("<|{secs}.{centis:02}|>"))
}

// ---------------------------------------------------------------------------
// Vocabulary & Transcript Types
// ---------------------------------------------------------------------------

/// Identifier assigned to a clustered speaker turn (`0..N`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpeakerId(pub u32);

/// Word-level timing and probability-derived confidence score within an [`SttSegment`].
#[derive(Clone, Debug, PartialEq)]
pub struct WordTiming {
    pub word: String,
    pub start_ms: u32,
    pub end_ms: u32,
    /// Confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// A decoded, timestamped speech-to-text segment.
#[derive(Clone, Debug, PartialEq)]
pub struct SttSegment {
    pub start_ms: u32,
    pub end_ms: u32,
    pub text: String,
    pub words: Vec<WordTiming>,
    /// Raw text token ids inside this segment (excluding boundary timestamps).
    pub tokens: Vec<u32>,
    pub avg_logprob: f32,
    /// Segment confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    pub speaker: Option<SpeakerId>,
}

/// Full output returned by [`BeamDecoder::decode`].
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedTranscript {
    pub segments: Vec<SttSegment>,
    /// Winning raw token sequence (excluding initial prompt tokens).
    pub tokens: Vec<u32>,
    pub avg_logprob: f32,
    pub repetition_suppressed: bool,
}

/// Token-id to UTF-8 text lookup used to assemble words and segment text.
pub trait TokenVocab {
    fn token_text(&self, token_id: u32) -> Option<&str>;
}

/// Simple slice-backed `(token_id, text)` vocabulary table.
///
/// [`TokenVocab::token_text`] performs a linear scan so unsorted, sparse tables work
/// out of the box. When the caller guarantees ordering or dense indexing, prefer
/// [`Self::token_text_sorted`] (`O(log V)`) or [`Self::token_text_direct`] (`O(1)`).
pub struct SliceVocab<'a>(pub &'a [(u32, &'a str)]);

impl<'a> SliceVocab<'a> {
    /// `O(log V)` binary-search lookup when the backing slice is sorted ascending by `token_id`.
    #[inline]
    pub fn token_text_sorted(&self, token_id: u32) -> Option<&'a str> {
        self.0
            .binary_search_by_key(&token_id, |&(id, _)| id)
            .ok()
            .map(|idx| self.0[idx].1)
    }

    /// `O(1)` direct-index lookup when `token_id` matches its slice position.
    ///
    /// Falls back to `None` safely if the index is out of bounds or holds a different id.
    #[inline]
    pub fn token_text_direct(&self, token_id: u32) -> Option<&'a str> {
        self.0
            .get(token_id as usize)
            .filter(|&&(id, _)| id == token_id)
            .map(|&(_, s)| s)
    }
}

impl<'a> TokenVocab for SliceVocab<'a> {
    fn token_text(&self, token_id: u32) -> Option<&str> {
        self.0
            .iter()
            .find(|(id, _)| *id == token_id)
            .map(|(_, s)| *s)
    }
}

// ---------------------------------------------------------------------------
// BeamDecoder
// ---------------------------------------------------------------------------

/// Configuration for [`BeamDecoder`].
#[derive(Clone, Debug, PartialEq)]
pub struct BeamDecoderConfig {
    /// `1` for greedy decoding; `> 1` for bounded beam search.
    pub beam_size: usize,
    /// Maximum number of generated tokens per decode call.
    pub max_tokens: usize,
    /// Length penalty exponent (`score = sum_logprob / len^length_penalty`).
    pub length_penalty: f32,
    /// Number of recent text tokens inspected for repetition loops.
    pub repetition_window: usize,
    /// Maximum consecutive repeats of any 1..=4-gram before hard suppression.
    pub max_ngram_repeat: usize,
    /// Log-probability penalty applied to tokens that repeat a recent n-gram.
    pub repetition_penalty: f32,
    /// Enable repetition-loop detection and suppression.
    pub suppress_repetition_loops: bool,
    /// Base millisecond offset added to decoded segment timestamps (for chunked audio).
    pub window_offset_ms: u32,
}

impl Default for BeamDecoderConfig {
    fn default() -> Self {
        Self {
            beam_size: 4,
            max_tokens: 224,
            length_penalty: 1.0,
            repetition_window: 24,
            max_ngram_repeat: 2,
            repetition_penalty: 2.5,
            suppress_repetition_loops: true,
            window_offset_ms: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct Hypothesis {
    /// Full sequence including prompt (passed back to the logit provider).
    full_tokens: Vec<u32>,
    /// Generated tokens after the prompt.
    gen_tokens: Vec<u32>,
    /// Per-generated-token probabilities in `[0.0, 1.0]`.
    gen_probs: Vec<f32>,
    /// Only non-special, non-timestamp text tokens (used for repetition detection).
    text_tokens: Vec<u32>,
    sum_logprob: f32,
    last_timestamp_ms: Option<u32>,
    finished: bool,
    repetition_suppressed: bool,
}

impl Hypothesis {
    fn normalized_score(&self, length_penalty: f32) -> f32 {
        normalized_score_for(self.sum_logprob, self.gen_tokens.len(), length_penalty)
    }
}

/// Counts how many consecutive trailing repeats of an n-gram (length `1..=4`)
/// would exist if `candidate` were appended to `text_tokens`.
fn projected_ngram_repeats(text_tokens: &[u32], candidate: u32, window: usize) -> usize {
    let start = text_tokens.len().saturating_sub(window);
    let recent = &text_tokens[start..];
    let n_recent = recent.len();
    let total = n_recent + 1;

    let get_tok = |idx: usize| -> u32 {
        if idx < n_recent {
            recent[idx]
        } else {
            candidate
        }
    };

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

/// Raw finite candidate produced by [`sparse_log_softmax_into`].
#[derive(Clone, Copy)]
struct ScoredCand {
    tok: u32,
    lp: f32,
    orig_idx: usize,
}

/// Accepted top-`beam_size` candidate for one hypothesis before child materialization.
#[derive(Clone, Copy)]
struct AcceptedCand {
    tok: u32,
    adj_lp: f32,
    raw_lp: f32,
    orig_idx: usize,
    penalized: bool,
}

/// Deferred child hypothesis awaiting final top-`beam_size` pruning.
#[derive(Clone, Copy)]
enum PendingChild {
    /// Keep an existing finished (or terminated) beam as-is.
    Keep {
        parent_idx: usize,
        norm_score: f32,
        mark_finished: bool,
        mark_suppressed: bool,
    },
    /// Extend an active beam with one accepted token.
    Extend {
        parent_idx: usize,
        tok: u32,
        adj_lp: f32,
        raw_lp: f32,
        suppressed: bool,
        norm_score: f32,
    },
}

impl PendingChild {
    #[inline]
    fn norm_score(&self) -> f32 {
        match *self {
            PendingChild::Keep { norm_score, .. } | PendingChild::Extend { norm_score, .. } => {
                norm_score
            }
        }
    }

    #[inline]
    fn parent_idx(&self) -> usize {
        match *self {
            PendingChild::Keep { parent_idx, .. } | PendingChild::Extend { parent_idx, .. } => {
                parent_idx
            }
        }
    }
}

#[inline]
fn normalized_score_for(sum_logprob: f32, gen_len: usize, length_penalty: f32) -> f32 {
    let len = gen_len.max(1) as f64;
    let denom = if !length_penalty.is_finite() || length_penalty <= 0.0 {
        1.0
    } else if (length_penalty - 1.0).abs() < 1.0e-6 {
        len
    } else {
        exp_f64((length_penalty as f64) * ln_f64(len))
    };
    (sum_logprob as f64 / denom) as f32
}

#[cold]
#[inline(never)]
fn insert_top_k(top_k: &mut Vec<ScoredCand>, cand: ScoredCand, k_cap: usize, max_rejected: &mut f32) {
    if top_k.len() < k_cap {
        let mut pos = top_k.len();
        while pos > 0 && cmp_scored_desc(&cand, &top_k[pos - 1]) == core::cmp::Ordering::Less {
            pos -= 1;
        }
        top_k.insert(pos, cand);
    } else {
        let last = top_k[k_cap - 1];
        if cand.lp > last.lp {
            if last.lp > *max_rejected {
                *max_rejected = last.lp;
            }
            let mut pos = k_cap - 1;
            while pos > 0 && cmp_scored_desc(&cand, &top_k[pos - 1]) == core::cmp::Ordering::Less {
                top_k[pos] = top_k[pos - 1];
                pos -= 1;
            }
            top_k[pos] = cand;
        } else if cand.lp > *max_rejected {
            *max_rejected = cand.lp;
        }
    }
}

/// Dedicated zero-spill SIMD leaf kernel extracting 256 logits into a contiguous buffer,
/// finding the block maximum across 4 independent lanes (breaking serial FP latency), and
/// checking finiteness via associative bitwise OR.
#[inline(never)]
fn extract_block256(chunk: &[(u32, f32)], vals: &mut [f32; 256]) -> (f32, u32) {
    for (dst, &(_, l)) in vals.iter_mut().zip(chunk.iter()) {
        *dst = l;
    }
    let mut m0 = f32::NEG_INFINITY;
    let mut m1 = f32::NEG_INFINITY;
    let mut m2 = f32::NEG_INFINITY;
    let mut m3 = f32::NEG_INFINITY;
    let mut nf0 = 0u32;
    let mut nf1 = 0u32;
    let mut nf2 = 0u32;
    let mut nf3 = 0u32;
    for w in vals.chunks_exact(4) {
        let a = w[0];
        let b = w[1];
        let c = w[2];
        let d = w[3];
        if a > m0 { m0 = a; }
        if b > m1 { m1 = b; }
        if c > m2 { m2 = c; }
        if d > m3 { m3 = d; }
        nf0 |= ((a.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
        nf1 |= ((b.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
        nf2 |= ((c.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
        nf3 |= ((d.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
    }
    let m01 = if m0 > m1 { m0 } else { m1 };
    let m23 = if m2 > m3 { m2 } else { m3 };
    let bmax = if m01 > m23 { m01 } else { m23 };
    (bmax, nf0 | nf1 | nf2 | nf3)
}

/// Dedicated zero-spill SIMD leaf kernel summing `exp(v - max_val)` over 256 finite logits.
/// Kept out-of-line with a pure in-place map pass followed by a 4-lane horizontal sum so
/// LLVM auto-vectorizes 4-wide and hoists all polynomial constants into vector registers.
#[inline(never)]
fn sum_exp_block256(vals: &mut [f32; 256], max_val: f32) -> f64 {
    for v in vals.iter_mut() {
        *v = exp_f32_neg(*v - max_val);
    }
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    for w in vals.chunks_exact(4) {
        s0 += w[0];
        s1 += w[1];
        s2 += w[2];
        s3 += w[3];
    }
    ((s0 + s1) + (s2 + s3)) as f64
}

/// Summary returned by single-pass fused online softmax + top-K scan.
struct OnlineSoftmaxTopK {
    log_z: f64,
    top_raw_tok: u32,
    n_finite: usize,
    max_rejected_logit: f32,
}

/// Single-pass read-only fused online block softmax (4-wide SIMD `exp_f32_neg`) + top-K
/// candidate extractor. Avoids copying the full vocabulary into a scratch buffer on the
/// fast path while tracking the exact `max_rejected_logit` bound so callers can prove
/// whether any outside candidate could possibly enter or tie the top `beam_size`.
fn single_pass_online_softmax_topk(
    logits: &[(u32, f32)],
    k_cap: usize,
    top_k: &mut Vec<ScoredCand>,
) -> Option<OnlineSoftmaxTopK> {
    top_k.clear();
    if logits.is_empty() {
        return None;
    }

    let mut running_max = f32::NEG_INFINITY;
    let mut running_sum = 0.0_f64;
    let mut top_raw_tok = 0u32;
    let mut max_rejected = f32::NEG_INFINITY;
    let mut orig_idx = 0usize;
    let mut vals = [0.0_f32; 256];

    let mut chunks = logits.chunks_exact(256);
    for chunk in &mut chunks {
        let (bmax, non_finite) = extract_block256(chunk, &mut vals);

        if non_finite == 0 {
            let prev_max = running_max;
            if bmax > running_max {
                if running_sum > 0.0 {
                    running_sum *= exp_f64(running_max as f64 - bmax as f64);
                }
                running_max = bmax;
            }

            let need_scan = top_k.len() < k_cap
                || bmax >= prev_max
                || bmax > top_k[k_cap - 1].lp;

            if need_scan {
                let mut seen_max = prev_max;
                for (i, &(tok, l)) in chunk.iter().enumerate() {
                    let oi = orig_idx + i;
                    if l > seen_max {
                        seen_max = l;
                        top_raw_tok = tok;
                    } else if l == seen_max {
                        top_raw_tok = tok;
                    }
                    if top_k.len() < k_cap || l > top_k[k_cap - 1].lp {
                        insert_top_k(
                            top_k,
                            ScoredCand { tok, lp: l, orig_idx: oi },
                            k_cap,
                            &mut max_rejected,
                        );
                    } else if l > max_rejected {
                        max_rejected = l;
                    }
                }
            } else if bmax > max_rejected {
                max_rejected = bmax;
            }

            // Skip negligible blocks (256 * exp(-42) < f64::EPSILON).
            if bmax - running_max >= -42.0 {
                running_sum += sum_exp_block256(&mut vals, running_max);
            }
            orig_idx += 256;
        } else {
            // Scalar fallback for chunks containing NaN or +-Inf.
            for &(tok, l) in chunk {
                if !l.is_finite() {
                    continue;
                }
                if l > running_max {
                    if running_sum > 0.0 {
                        running_sum *= exp_f64(running_max as f64 - l as f64);
                    }
                    running_max = l;
                    top_raw_tok = tok;
                } else if l == running_max {
                    top_raw_tok = tok;
                }
                running_sum += exp_f32_neg(l - running_max) as f64;
                insert_top_k(top_k, ScoredCand { tok, lp: l, orig_idx }, k_cap, &mut max_rejected);
                orig_idx += 1;
            }
        }
    }

    for &(tok, l) in chunks.remainder() {
        if !l.is_finite() {
            continue;
        }
        if l > running_max {
            if running_sum > 0.0 {
                running_sum *= exp_f64(running_max as f64 - l as f64);
            }
            running_max = l;
            top_raw_tok = tok;
        } else if l == running_max {
            top_raw_tok = tok;
        }
        running_sum += exp_f32_neg(l - running_max) as f64;
        insert_top_k(top_k, ScoredCand { tok, lp: l, orig_idx }, k_cap, &mut max_rejected);
        orig_idx += 1;
    }

    if orig_idx == 0 || !running_max.is_finite() {
        top_k.clear();
        return None;
    }

    let log_z = running_max as f64 + ln_f64(running_sum.max(1.0e-30));
    Some(OnlineSoftmaxTopK {
        log_z,
        top_raw_tok,
        n_finite: orig_idx,
        max_rejected_logit: max_rejected,
    })
}

/// Populates full finite `ScoredCand` slice for the rare fallback path when the top-K
/// prefix cannot mathematically rule out lower-logit candidates (e.g. heavy suppression
/// or cross-boundary rounded-f32 ties).
fn collect_finite_logits_into(logits: &[(u32, f32)], out: &mut Vec<ScoredCand>) {
    out.clear();
    out.reserve(logits.len());
    let mut orig_idx = 0usize;
    for &(tok, l) in logits {
        if l.is_finite() {
            out.push(ScoredCand { tok, lp: l, orig_idx });
            orig_idx += 1;
        }
    }
}

#[inline]
fn cmp_scored_desc(a: &ScoredCand, b: &ScoredCand) -> core::cmp::Ordering {
    b.lp.total_cmp(&a.lp).then_with(|| a.orig_idx.cmp(&b.orig_idx))
}

#[inline]
fn cmp_accepted_desc(adj_a: f32, idx_a: usize, adj_b: f32, idx_b: usize) -> core::cmp::Ordering {
    adj_b.total_cmp(&adj_a).then_with(|| idx_a.cmp(&idx_b))
}

#[inline]
fn insert_accepted(accepted: &mut Vec<AcceptedCand>, cand: AcceptedCand, beam_size: usize) {
    let mut pos = accepted.len();
    while pos > 0
        && cmp_accepted_desc(cand.adj_lp, cand.orig_idx, accepted[pos - 1].adj_lp, accepted[pos - 1].orig_idx)
            == core::cmp::Ordering::Less
    {
        pos -= 1;
    }
    if pos < beam_size {
        if accepted.len() < beam_size {
            accepted.insert(pos, cand);
        } else {
            accepted.pop();
            accepted.insert(pos, cand);
        }
    }
}

/// Whisper-compatible greedy and bounded beam-search STT decoder.
#[derive(Clone, Debug)]
pub struct BeamDecoder {
    config: BeamDecoderConfig,
}

impl BeamDecoder {
    pub fn new(config: BeamDecoderConfig) -> Self {
        let mut cfg = config;
        if cfg.beam_size == 0 {
            cfg.beam_size = 1;
        }
        if !cfg.length_penalty.is_finite() || cfg.length_penalty < 0.0 {
            cfg.length_penalty = 0.0;
        }
        if !cfg.repetition_penalty.is_finite() || cfg.repetition_penalty < 0.0 {
            cfg.repetition_penalty = 0.0;
        }
        Self { config: cfg }
    }

    /// Creates a greedy decoder (`beam_size = 1`).
    pub fn greedy() -> Self {
        Self::new(BeamDecoderConfig {
            beam_size: 1,
            ..BeamDecoderConfig::default()
        })
    }

    /// Creates a bounded beam-search decoder with the given `beam_size`.
    pub fn beam(beam_size: usize) -> Self {
        Self::new(BeamDecoderConfig {
            beam_size: beam_size.max(1),
            ..BeamDecoderConfig::default()
        })
    }

    pub fn config(&self) -> &BeamDecoderConfig {
        &self.config
    }

    /// Runs greedy or bounded beam-search decoding using a sparse logit callback.
    ///
    /// `next_logits` receives the current full token sequence (prompt + generated so far)
    /// and returns candidate `(token_id, raw_logit)` pairs for the next decoding step.
    pub fn decode<F>(
        &self,
        prompt: &[u32],
        vocab: &dyn TokenVocab,
        mut next_logits: F,
    ) -> DecodedTranscript
    where
        F: FnMut(&[u32]) -> Vec<(u32, f32)>,
    {
        let beam_size = self.config.beam_size;
        let lp_exp = self.config.length_penalty;
        let suppress_reps = self.config.suppress_repetition_loops;
        let rep_window = self.config.repetition_window;
        let max_ngram_repeat = self.config.max_ngram_repeat;
        let rep_penalty = self.config.repetition_penalty;

        let mut any_repetition_suppressed = false;
        let mut beams = vec![Hypothesis {
            full_tokens: prompt.to_vec(),
            gen_tokens: Vec::new(),
            gen_probs: Vec::new(),
            text_tokens: Vec::new(),
            sum_logprob: 0.0,
            last_timestamp_ms: None,
            finished: false,
            repetition_suppressed: false,
        }];

        // Reused scratch buffers across all beam steps.
        let k_cap = (beam_size * 4).max(16);
        let mut top_k: Vec<ScoredCand> = Vec::with_capacity(k_cap);
        let mut scored: Vec<ScoredCand> = Vec::new();
        let mut accepted: Vec<AcceptedCand> = Vec::with_capacity(beam_size);
        let mut pending: Vec<PendingChild> = Vec::with_capacity(beam_size * beam_size);
        let mut next_beams: Vec<Hypothesis> = Vec::with_capacity(beam_size);
        let mut parent_uses: Vec<usize> = Vec::with_capacity(beam_size);

        for _step in 0..self.config.max_tokens {
            if beams.iter().all(|b| b.finished) {
                break;
            }

            pending.clear();

            for (parent_idx, hyp) in beams.iter().enumerate() {
                if hyp.finished {
                    pending.push(PendingChild::Keep {
                        parent_idx,
                        norm_score: hyp.normalized_score(lp_exp),
                        mark_finished: false,
                        mark_suppressed: false,
                    });
                    continue;
                }

                let raw = next_logits(&hyp.full_tokens);
                let Some(summary) = single_pass_online_softmax_topk(&raw, k_cap, &mut top_k) else {
                    pending.push(PendingChild::Keep {
                        parent_idx,
                        norm_score: hyp.normalized_score(lp_exp),
                        mark_finished: true,
                        mark_suppressed: false,
                    });
                    continue;
                };
                let log_z = summary.log_z;
                let top_raw_tok = summary.top_raw_tok;

                // Check whether the model's unpenalized top-1 choice triggers hard suppression,
                // preserving exact telemetry even if a tie fills the beam earlier.
                let mut suppressed_any = false;
                if suppress_reps
                    && timestamp_token_to_ms(top_raw_tok).is_none()
                    && top_raw_tok != TOKEN_EOT
                    && top_raw_tok != TOKEN_SOT
                    && top_raw_tok != TOKEN_NO_TIMESTAMPS
                {
                    let reps = projected_ngram_repeats(&hyp.text_tokens, top_raw_tok, rep_window);
                    if reps > max_ngram_repeat {
                        suppressed_any = true;
                        any_repetition_suppressed = true;
                    }
                }

                accepted.clear();

                // Fast path: evaluate the <= k_cap candidates already extracted in a single pass.
                for c in top_k.iter_mut() {
                    c.lp = (c.lp as f64 - log_z) as f32;
                }
                top_k.sort_unstable_by(cmp_scored_desc);

                for &cand in &top_k {
                    if accepted.len() == beam_size && cand.lp < accepted[beam_size - 1].adj_lp {
                        break;
                    }
                    let tok = cand.tok;
                    if let Some(ts_ms) = timestamp_token_to_ms(tok) {
                        if let Some(prev_ms) = hyp.last_timestamp_ms {
                            if ts_ms < prev_ms {
                                continue;
                            }
                        }
                        insert_accepted(
                            &mut accepted,
                            AcceptedCand {
                                tok,
                                adj_lp: cand.lp,
                                raw_lp: cand.lp,
                                orig_idx: cand.orig_idx,
                                penalized: false,
                            },
                            beam_size,
                        );
                    } else if tok == TOKEN_EOT
                        || tok == TOKEN_SOT
                        || tok == TOKEN_NO_TIMESTAMPS
                        || !suppress_reps
                    {
                        insert_accepted(
                            &mut accepted,
                            AcceptedCand {
                                tok,
                                adj_lp: cand.lp,
                                raw_lp: cand.lp,
                                orig_idx: cand.orig_idx,
                                penalized: false,
                            },
                            beam_size,
                        );
                    } else {
                        let reps = projected_ngram_repeats(&hyp.text_tokens, tok, rep_window);
                        if reps > max_ngram_repeat {
                            continue;
                        }
                        let (adj_lp, penalized) = if reps >= 2 {
                            (cand.lp - rep_penalty * (reps - 1) as f32, true)
                        } else {
                            (cand.lp, false)
                        };
                        insert_accepted(
                            &mut accepted,
                            AcceptedCand {
                                tok,
                                adj_lp,
                                raw_lp: cand.lp,
                                orig_idx: cand.orig_idx,
                                penalized,
                            },
                            beam_size,
                        );
                    }
                }

                // Exact mathematical completeness check: if any finite candidate outside `top_k`
                // could match or beat `accepted[beam_size - 1].adj_lp` (including f32-rounded ties),
                // fall back to full chunked selection over all finite logits.
                let outside_possible = top_k.len() < summary.n_finite
                    && (accepted.len() < beam_size
                        || ((summary.max_rejected_logit as f64 - log_z) as f32)
                            >= accepted[beam_size - 1].adj_lp);

                if outside_possible {
                    accepted.clear();
                    collect_finite_logits_into(&raw, &mut scored);
                    let total = scored.len();
                    let mut pos = 0usize;
                    let mut window = k_cap;

                    'scan: while pos < total {
                        let rem = total - pos;
                        let take = window.min(rem);
                        if take < rem {
                            scored[pos..].select_nth_unstable_by(take - 1, cmp_scored_desc);
                        }
                        let chunk = &mut scored[pos..pos + take];
                        for c in chunk.iter_mut() {
                            c.lp = (c.lp as f64 - log_z) as f32;
                        }
                        chunk.sort_unstable_by(cmp_scored_desc);

                        for &cand in chunk.iter() {
                            if accepted.len() == beam_size
                                && cand.lp < accepted[beam_size - 1].adj_lp
                            {
                                break 'scan;
                            }

                            let tok = cand.tok;
                            if let Some(ts_ms) = timestamp_token_to_ms(tok) {
                                if let Some(prev_ms) = hyp.last_timestamp_ms {
                                    if ts_ms < prev_ms {
                                        continue;
                                    }
                                }
                                insert_accepted(
                                    &mut accepted,
                                    AcceptedCand {
                                        tok,
                                        adj_lp: cand.lp,
                                        raw_lp: cand.lp,
                                        orig_idx: cand.orig_idx,
                                        penalized: false,
                                    },
                                    beam_size,
                                );
                            } else if tok == TOKEN_EOT
                                || tok == TOKEN_SOT
                                || tok == TOKEN_NO_TIMESTAMPS
                                || !suppress_reps
                            {
                                insert_accepted(
                                    &mut accepted,
                                    AcceptedCand {
                                        tok,
                                        adj_lp: cand.lp,
                                        raw_lp: cand.lp,
                                        orig_idx: cand.orig_idx,
                                        penalized: false,
                                    },
                                    beam_size,
                                );
                            } else {
                                let reps = projected_ngram_repeats(&hyp.text_tokens, tok, rep_window);
                                if reps > max_ngram_repeat {
                                    continue;
                                }
                                let (adj_lp, penalized) = if reps >= 2 {
                                    (cand.lp - rep_penalty * (reps - 1) as f32, true)
                                } else {
                                    (cand.lp, false)
                                };
                                insert_accepted(
                                    &mut accepted,
                                    AcceptedCand {
                                        tok,
                                        adj_lp,
                                        raw_lp: cand.lp,
                                        orig_idx: cand.orig_idx,
                                        penalized,
                                    },
                                    beam_size,
                                );
                            }
                        }

                        pos += take;
                        window = window.saturating_mul(2);
                    }
                }

                if accepted.is_empty() {
                    pending.push(PendingChild::Keep {
                        parent_idx,
                        norm_score: hyp.normalized_score(lp_exp),
                        mark_finished: true,
                        mark_suppressed: true,
                    });
                    continue;
                }

                let next_gen_len = hyp.gen_tokens.len() + 1;
                for &acc in &accepted {
                    let sum_lp = hyp.sum_logprob + acc.adj_lp;
                    pending.push(PendingChild::Extend {
                        parent_idx,
                        tok: acc.tok,
                        adj_lp: acc.adj_lp,
                        raw_lp: acc.raw_lp,
                        suppressed: suppressed_any || acc.penalized,
                        norm_score: normalized_score_for(sum_lp, next_gen_len, lp_exp),
                    });
                }
            }

            // Prune to top `beam_size` pending children BEFORE materializing/cloning any Vecs.
            pending.sort_by(|a, b| b.norm_score().total_cmp(&a.norm_score()));
            pending.truncate(beam_size);

            // Count surviving children per parent so the last child moves the parent
            // directly (zero clones for unshared parents, k-1 clones for k siblings).
            parent_uses.clear();
            parent_uses.resize(beams.len(), 0);
            for item in &pending {
                parent_uses[item.parent_idx()] += 1;
            }
            next_beams.clear();

            for &item in &pending {
                let p_idx = item.parent_idx();
                parent_uses[p_idx] -= 1;
                let mut child = if parent_uses[p_idx] == 0 {
                    core::mem::replace(
                        &mut beams[p_idx],
                        Hypothesis {
                            full_tokens: Vec::new(),
                            gen_tokens: Vec::new(),
                            gen_probs: Vec::new(),
                            text_tokens: Vec::new(),
                            sum_logprob: 0.0,
                            last_timestamp_ms: None,
                            finished: false,
                            repetition_suppressed: false,
                        },
                    )
                } else {
                    beams[p_idx].clone()
                };

                match item {
                    PendingChild::Keep {
                        mark_finished,
                        mark_suppressed,
                        ..
                    } => {
                        child.finished |= mark_finished;
                        child.repetition_suppressed |= mark_suppressed;
                    }
                    PendingChild::Extend {
                        tok,
                        adj_lp,
                        raw_lp,
                        suppressed,
                        ..
                    } => {
                        let prob = exp_f64(raw_lp as f64).clamp(0.0, 1.0) as f32;
                        child.full_tokens.push(tok);
                        child.gen_tokens.push(tok);
                        child.gen_probs.push(prob);
                        child.sum_logprob += adj_lp;
                        child.repetition_suppressed |= suppressed;
                        if tok == TOKEN_EOT {
                            child.finished = true;
                        } else if let Some(ts_ms) = timestamp_token_to_ms(tok) {
                            child.last_timestamp_ms = Some(ts_ms);
                        } else if tok != TOKEN_SOT && tok != TOKEN_NO_TIMESTAMPS {
                            child.text_tokens.push(tok);
                        }
                    }
                }
                next_beams.push(child);
            }

            core::mem::swap(&mut beams, &mut next_beams);
        }

        // Prefer the best finished hypothesis if one exists, else the best active hypothesis.
        let best = beams
            .iter()
            .filter(|b| b.finished)
            .max_by(|a, b| {
                a.normalized_score(lp_exp)
                    .total_cmp(&b.normalized_score(lp_exp))
            })
            .or_else(|| {
                beams.iter().max_by(|a, b| {
                    a.normalized_score(lp_exp)
                        .total_cmp(&b.normalized_score(lp_exp))
                })
            })
            .cloned()
            .unwrap_or_else(|| Hypothesis {
                full_tokens: prompt.to_vec(),
                gen_tokens: Vec::new(),
                gen_probs: Vec::new(),
                text_tokens: Vec::new(),
                sum_logprob: 0.0,
                last_timestamp_ms: None,
                finished: true,
                repetition_suppressed: false,
            });

        let segments = parse_timestamped_segments(
            &best.gen_tokens,
            &best.gen_probs,
            vocab,
            self.config.window_offset_ms,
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
            repetition_suppressed: best.repetition_suppressed || any_repetition_suppressed,
        }
    }
}

/// Parses Whisper-style `<|start|> text... <|end|>` token runs into timestamped [`SttSegment`]s
/// with interpolated [`WordTiming`]s and word-level confidence scores.
pub fn parse_timestamped_segments(
    tokens: &[u32],
    probs: &[f32],
    vocab: &dyn TokenVocab,
    window_offset_ms: u32,
) -> Vec<SttSegment> {
    let mut segments = Vec::new();
    let mut cur_start: Option<u32> = None;
    let mut cur_tokens: Vec<u32> = Vec::new();
    let mut cur_probs: Vec<f32> = Vec::new();

    let flush_segment = |start_ms: u32,
                         end_ms: u32,
                         seg_tokens: &[u32],
                         seg_probs: &[f32],
                         out: &mut Vec<SttSegment>| {
        if seg_tokens.is_empty() {
            return;
        }
        let abs_start = window_offset_ms.saturating_add(start_ms);
        let abs_end = window_offset_ms.saturating_add(end_ms.max(start_ms));

        let mut text = String::new();
        let mut raw_pieces: Vec<(&str, f32)> = Vec::with_capacity(seg_tokens.len());
        let mut sum_lp = 0.0_f64;

        for (&tok, &prob) in seg_tokens.iter().zip(seg_probs.iter()) {
            let p = if prob.is_finite() {
                prob.clamp(1.0e-7, 1.0)
            } else {
                1.0e-7
            };
            sum_lp += ln_f64(p as f64);
            if let Some(piece) = vocab.token_text(tok) {
                text.push_str(piece);
                raw_pieces.push((piece, p));
            }
        }

        let words = build_word_timings(&raw_pieces, abs_start, abs_end);
        let avg_logprob = (sum_lp / seg_tokens.len() as f64) as f32;
        let confidence = exp_f64(avg_logprob as f64).clamp(0.0, 1.0) as f32;

        out.push(SttSegment {
            start_ms: abs_start,
            end_ms: abs_end,
            text: text.trim().to_string(),
            words,
            tokens: seg_tokens.to_vec(),
            avg_logprob,
            confidence,
            speaker: None,
        });
    };

    for (i, &tok) in tokens.iter().enumerate() {
        let prob = probs.get(i).copied().unwrap_or(1.0);
        if tok == TOKEN_EOT {
            break;
        }
        if tok == TOKEN_SOT || tok == TOKEN_NO_TIMESTAMPS {
            continue;
        }

        if let Some(ts_ms) = timestamp_token_to_ms(tok) {
            match cur_start {
                None => {
                    cur_start = Some(ts_ms);
                }
                Some(start_ms) => {
                    if !cur_tokens.is_empty() {
                        flush_segment(start_ms, ts_ms, &cur_tokens, &cur_probs, &mut segments);
                        cur_tokens.clear();
                        cur_probs.clear();
                        cur_start = None;
                    } else {
                        // Consecutive timestamps: advance start marker.
                        cur_start = Some(ts_ms);
                    }
                }
            }
        } else {
            if cur_start.is_none() {
                cur_start = Some(0);
            }
            cur_tokens.push(tok);
            cur_probs.push(prob);
        }
    }

    // Flush any trailing unclosed segment.
    if let Some(start_ms) = cur_start {
        if !cur_tokens.is_empty() {
            let tok_count = cur_tokens.len().min(u32::MAX as usize) as u32;
            let est_end = start_ms.saturating_add(tok_count.saturating_mul(160));
            flush_segment(start_ms, est_end, &cur_tokens, &cur_probs, &mut segments);
        }
    }

    segments
}

/// Groups subword token pieces into whitespace-delimited words, interpolating
/// `[start_ms, end_ms]` proportionally to character length and computing per-word
/// geometric-mean confidence.
fn build_word_timings(pieces: &[(&str, f32)], seg_start_ms: u32, seg_end_ms: u32) -> Vec<WordTiming> {
    let mut words_acc: Vec<(String, f64, usize)> = Vec::new();

    for &(piece, prob) in pieces {
        let p = if prob.is_finite() {
            prob.clamp(1.0e-7, 1.0)
        } else {
            1.0e-7
        };
        let lp = ln_f64(p as f64);
        let starts_with_ws = piece.starts_with(char::is_whitespace);
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Handle pieces that contain internal whitespace as separate words.
        let mut sub_iter = trimmed.split_whitespace();
        if let Some(first) = sub_iter.next() {
            if starts_with_ws || words_acc.is_empty() {
                words_acc.push((first.to_string(), lp, 1));
            } else if let Some(last) = words_acc.last_mut() {
                last.0.push_str(first);
                last.1 += lp;
                last.2 += 1;
            }
            for extra in sub_iter {
                words_acc.push((extra.to_string(), lp, 1));
            }
        }
    }

    if words_acc.is_empty() {
        return Vec::new();
    }

    let total_chars: usize = words_acc.iter().map(|(w, _, _)| w.chars().count().max(1)).sum();
    let span_ms = seg_end_ms.saturating_sub(seg_start_ms) as f64;
    let mut cursor_chars = 0usize;
    let mut out = Vec::with_capacity(words_acc.len());

    for (word, sum_lp, count) in words_acc {
        let w_chars = word.chars().count().max(1);
        let w_start = seg_start_ms
            .saturating_add(((span_ms * cursor_chars as f64) / total_chars as f64) as u32);
        cursor_chars += w_chars;
        let w_end = seg_start_ms
            .saturating_add(((span_ms * cursor_chars as f64) / total_chars as f64) as u32);
        let confidence = exp_f64(sum_lp / count.max(1) as f64).clamp(0.0, 1.0) as f32;
        out.push(WordTiming {
            word,
            start_ms: w_start,
            end_ms: w_end.max(w_start),
            confidence,
        });
    }

    out
}

// ---------------------------------------------------------------------------
// Online Cosine-Distance Speaker Diarizer
// ---------------------------------------------------------------------------

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut d0 = 0.0_f32;
    let mut d1 = 0.0_f32;
    let mut d2 = 0.0_f32;
    let mut d3 = 0.0_f32;
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        d0 += x[0] * y[0];
        d1 += x[1] * y[1];
        d2 += x[2] * y[2];
        d3 += x[3] * y[3];
    }
    let mut sum = (d0 + d1) + (d2 + d3);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// Computes cosine distance `1.0 - cos(a, b)` in `[0.0, 2.0]`.
///
/// Returns `1.0` if either vector is empty, mismatched in length, zero-norm, or non-finite.
/// Uses a 4-way unrolled `f32` fast path and automatically falls back to scaled `f64` for
/// extreme magnitudes (`1e-30` or `1e30`) so overflow/underflow never yields `NaN`.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 1.0;
    }
    let mut dot0 = 0.0_f32;
    let mut dot1 = 0.0_f32;
    let mut dot2 = 0.0_f32;
    let mut dot3 = 0.0_f32;
    let mut na0 = 0.0_f32;
    let mut na1 = 0.0_f32;
    let mut na2 = 0.0_f32;
    let mut na3 = 0.0_f32;
    let mut nb0 = 0.0_f32;
    let mut nb1 = 0.0_f32;
    let mut nb2 = 0.0_f32;
    let mut nb3 = 0.0_f32;

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        dot0 += x[0] * y[0];
        dot1 += x[1] * y[1];
        dot2 += x[2] * y[2];
        dot3 += x[3] * y[3];
        na0 += x[0] * x[0];
        na1 += x[1] * x[1];
        na2 += x[2] * x[2];
        na3 += x[3] * x[3];
        nb0 += y[0] * y[0];
        nb1 += y[1] * y[1];
        nb2 += y[2] * y[2];
        nb3 += y[3] * y[3];
    }
    let mut dot = (dot0 + dot1) + (dot2 + dot3);
    let mut na = (na0 + na1) + (na2 + na3);
    let mut nb = (nb0 + nb1) + (nb2 + nb3);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }

    if dot.is_finite() && na.is_finite() && nb.is_finite() && na > 1.0e-24 && nb > 1.0e-24 {
        let denom = sqrt_f32(na) * sqrt_f32(nb);
        if denom > 1.0e-12 && denom.is_finite() {
            return (1.0 - (dot / denom).clamp(-1.0, 1.0)).clamp(0.0, 2.0);
        }
    }

    // Safe f64 fallback for non-finite inputs, subnormal norms, or extreme magnitudes.
    let mut max_a = 0.0_f64;
    let mut max_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 1.0;
        }
        let ax = (x as f64).abs();
        let ay = (y as f64).abs();
        if ax > max_a { max_a = ax; }
        if ay > max_b { max_b = ay; }
    }
    if max_a == 0.0 || max_b == 0.0 {
        return 1.0;
    }
    let inv_a = 1.0 / max_a;
    let inv_b = 1.0 / max_b;
    let mut d64 = 0.0_f64;
    let mut na64 = 0.0_f64;
    let mut nb64 = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let sx = (x as f64) * inv_a;
        let sy = (y as f64) * inv_b;
        d64 += sx * sy;
        na64 += sx * sx;
        nb64 += sy * sy;
    }
    let denom = (sqrt_f32(na64 as f32) as f64) * (sqrt_f32(nb64 as f32) as f64);
    if denom <= 1.0e-12 || !denom.is_finite() {
        return 1.0;
    }
    (1.0 - (d64 / denom).clamp(-1.0, 1.0)).clamp(0.0, 2.0) as f32
}

/// Normalizes `src` into `dst` (reusing allocation), returning `true` when non-zero unit length.
fn l2_normalize_into(src: &[f32], dst: &mut Vec<f32>) -> bool {
    dst.clear();
    dst.reserve(src.len());
    let mut norm_sq = 0.0_f32;
    for &x in src {
        norm_sq += x * x;
    }
    if norm_sq.is_finite() && norm_sq > 1.0e-24 {
        let inv = 1.0 / sqrt_f32(norm_sq);
        if inv.is_finite() {
            for &x in src {
                dst.push(x * inv);
            }
            return true;
        }
    }
    // Safe fallback for non-finite / tiny / huge embeddings.
    let mut max_abs = 0.0_f64;
    for &x in src {
        if x.is_finite() {
            let ax = (x as f64).abs();
            if ax > max_abs { max_abs = ax; }
        }
    }
    if max_abs <= 1.0e-30 {
        dst.resize(src.len(), 0.0);
        return false;
    }
    let inv_max = 1.0 / max_abs;
    let mut sq64 = 0.0_f64;
    for &x in src {
        let s = if x.is_finite() { (x as f64) * inv_max } else { 0.0 };
        sq64 += s * s;
    }
    let inv_norm = 1.0 / (sqrt_f32(sq64 as f32) as f64);
    for &x in src {
        let s = if x.is_finite() { (x as f64) * inv_max } else { 0.0 };
        dst.push((s * inv_norm) as f32);
    }
    true
}

/// Normalizes `v` in place with zero heap allocation, returning `true` when non-zero unit length.
fn l2_normalize_in_place(v: &mut [f32]) -> bool {
    let mut norm_sq = 0.0_f32;
    for &x in v.iter() {
        norm_sq += x * x;
    }
    if norm_sq.is_finite() && norm_sq > 1.0e-24 {
        let inv = 1.0 / sqrt_f32(norm_sq);
        if inv.is_finite() {
            for x in v.iter_mut() {
                *x *= inv;
            }
            return true;
        }
    }
    let mut max_abs = 0.0_f64;
    for &x in v.iter() {
        if x.is_finite() {
            let ax = (x as f64).abs();
            if ax > max_abs { max_abs = ax; }
        }
    }
    if max_abs <= 1.0e-30 {
        for x in v.iter_mut() {
            *x = 0.0;
        }
        return false;
    }
    let inv_max = 1.0 / max_abs;
    let mut sq64 = 0.0_f64;
    for &x in v.iter() {
        let s = if x.is_finite() { (x as f64) * inv_max } else { 0.0 };
        sq64 += s * s;
    }
    let inv_norm = 1.0 / (sqrt_f32(sq64 as f32) as f64);
    for x in v.iter_mut() {
        let s = if x.is_finite() { (*x as f64) * inv_max } else { 0.0 };
        *x = (s * inv_norm) as f32;
    }
    true
}

/// Configuration for [`SpeakerDiarizer`].
#[derive(Clone, Debug, PartialEq)]
pub struct DiarizerConfig {
    /// Maximum cosine distance to join an existing speaker cluster (`0.0..=2.0`).
    pub max_cosine_distance: f32,
    /// Maximum number of distinct speakers `SpeakerId(0..max_speakers)`.
    pub max_speakers: usize,
    /// Minimum turn duration (ms) retained during smoothing (shorter glitches are absorbed).
    pub min_segment_ms: u32,
}

impl Default for DiarizerConfig {
    fn default() -> Self {
        Self {
            max_cosine_distance: 0.35,
            max_speakers: 8,
            min_segment_ms: 600,
        }
    }
}

/// A diarized speaker turn with millisecond bounds and centroid distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiarizedTurn {
    pub speaker: SpeakerId,
    pub start_ms: u32,
    pub end_ms: u32,
    pub distance: f32,
}

impl DiarizedTurn {
    #[inline]
    pub fn duration_ms(&self) -> u32 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

#[derive(Clone, Debug)]
struct SpeakerCluster {
    id: SpeakerId,
    centroid: Vec<f32>,
    is_unit: bool,
    count: u32,
}

/// Online cosine-distance speaker diarizer with minimum-segment smoothing.
#[derive(Clone, Debug)]
pub struct SpeakerDiarizer {
    config: DiarizerConfig,
    clusters: Vec<SpeakerCluster>,
    unit_scratch: Vec<f32>,
}

impl SpeakerDiarizer {
    pub fn new(config: DiarizerConfig) -> Self {
        let mut cfg = config;
        if cfg.max_speakers == 0 {
            cfg.max_speakers = 1;
        }
        if !cfg.max_cosine_distance.is_finite() {
            cfg.max_cosine_distance = DiarizerConfig::default().max_cosine_distance;
        } else {
            cfg.max_cosine_distance = cfg.max_cosine_distance.clamp(0.0, 2.0);
        }
        Self {
            config: cfg,
            clusters: Vec::new(),
            unit_scratch: Vec::new(),
        }
    }

    pub fn config(&self) -> &DiarizerConfig {
        &self.config
    }

    /// Number of speakers discovered so far.
    pub fn speaker_count(&self) -> usize {
        self.clusters.len()
    }

    /// Resets all learned speaker centroids.
    pub fn reset(&mut self) {
        self.clusters.clear();
    }

    /// Assigns a voice-embedding vector covering `[start_ms, end_ms]` to an existing or
    /// newly allocated `SpeakerId(0..N)`, updating the matched speaker's L2-normalized centroid
    /// in place with zero per-call heap allocations once clusters are established.
    pub fn assign(&mut self, embedding: &[f32], start_ms: u32, end_ms: u32) -> DiarizedTurn {
        let unit_valid = l2_normalize_into(embedding, &mut self.unit_scratch);

        let mut best_idx: Option<usize> = None;
        let mut best_dist = f32::INFINITY;
        for (i, cluster) in self.clusters.iter().enumerate() {
            let d = if unit_valid
                && cluster.is_unit
                && self.unit_scratch.len() == cluster.centroid.len()
            {
                let dot = dot_f32_unrolled(&self.unit_scratch, &cluster.centroid);
                if dot.is_finite() {
                    (1.0 - dot.clamp(-1.0, 1.0)).clamp(0.0, 2.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            if d < best_dist {
                best_dist = d;
                best_idx = Some(i);
            }
        }

        let should_create = match best_idx {
            None => true,
            Some(_) => {
                best_dist > self.config.max_cosine_distance
                    && self.clusters.len() < self.config.max_speakers
            }
        };

        if should_create {
            let id = SpeakerId(self.clusters.len() as u32);
            self.clusters.push(SpeakerCluster {
                id,
                centroid: self.unit_scratch.clone(),
                is_unit: unit_valid,
                count: 1,
            });
            DiarizedTurn {
                speaker: id,
                start_ms,
                end_ms: end_ms.max(start_ms),
                distance: 0.0,
            }
        } else {
            let idx = best_idx.unwrap();
            let cluster = &mut self.clusters[idx];
            if cluster.centroid.len() == self.unit_scratch.len() {
                let n = cluster.count as f32;
                let inv = 1.0 / (n + 1.0);
                for (c, &u) in cluster.centroid.iter_mut().zip(self.unit_scratch.iter()) {
                    *c = (*c * n + u) * inv;
                }
                cluster.is_unit = l2_normalize_in_place(&mut cluster.centroid);
            }
            cluster.count = cluster.count.saturating_add(1);
            DiarizedTurn {
                speaker: cluster.id,
                start_ms,
                end_ms: end_ms.max(start_ms),
                distance: best_dist,
            }
        }
    }

    /// Applies minimum-segment smoothing to a sequence of turns:
    /// 1. Merges adjacent turns belonging to the same speaker.
    /// 2. Reassigns any turn shorter than `min_segment_ms` to its surrounding speaker
    ///    (when sandwiched between identical speakers) or to the longer adjacent turn.
    /// 3. Re-merges adjacent turns of the same speaker (in place, zero extra allocations).
    pub fn smooth_turns(&self, turns: &[DiarizedTurn]) -> Vec<DiarizedTurn> {
        if turns.is_empty() {
            return Vec::new();
        }
        let mut merged = merge_adjacent_turns(turns);
        if self.config.min_segment_ms == 0 || merged.len() <= 1 {
            return merged;
        }

        // Iteratively absorb short turns until none remain (bounded by merged.len()).
        for _ in 0..merged.len() {
            let mut changed = false;
            let len = merged.len();
            for i in 0..len {
                if merged[i].duration_ms() >= self.config.min_segment_ms {
                    continue;
                }
                let replacement = if i > 0 && i + 1 < len {
                    if merged[i - 1].speaker == merged[i + 1].speaker {
                        merged[i - 1].speaker
                    } else if merged[i - 1].duration_ms() >= merged[i + 1].duration_ms() {
                        merged[i - 1].speaker
                    } else {
                        merged[i + 1].speaker
                    }
                } else if i > 0 {
                    merged[i - 1].speaker
                } else if i + 1 < len {
                    merged[i + 1].speaker
                } else {
                    merged[i].speaker
                };

                if merged[i].speaker != replacement {
                    merged[i].speaker = replacement;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            merge_adjacent_turns_in_place(&mut merged);
            if merged.len() <= 1 {
                break;
            }
        }
        merged
    }

    /// Diarizes a slice of [`SttSegment`]s given one voice embedding per segment,
    /// writes the smoothed [`SpeakerId`] onto each segment, and returns the smoothed turns.
    pub fn diarize_segments(
        &mut self,
        segments: &mut [SttSegment],
        embeddings: &[&[f32]],
    ) -> Vec<DiarizedTurn> {
        let count = segments.len().min(embeddings.len());
        let mut raw_turns = Vec::with_capacity(count);
        for i in 0..count {
            let turn = self.assign(embeddings[i], segments[i].start_ms, segments[i].end_ms);
            raw_turns.push(turn);
        }
        let smoothed = self.smooth_turns(&raw_turns);
        for seg in segments.iter_mut().take(count) {
            let mid = seg.start_ms + seg.end_ms.saturating_sub(seg.start_ms) / 2;
            if let Some(turn) = smoothed
                .iter()
                .find(|t| mid >= t.start_ms && mid <= t.end_ms)
            {
                seg.speaker = Some(turn.speaker);
            }
        }
        smoothed
    }
}

fn merge_adjacent_turns(turns: &[DiarizedTurn]) -> Vec<DiarizedTurn> {
    let mut out: Vec<DiarizedTurn> = Vec::with_capacity(turns.len());
    for &t in turns {
        if let Some(last) = out.last_mut() {
            if last.speaker == t.speaker {
                last.end_ms = last.end_ms.max(t.end_ms);
                last.distance = 0.5 * (last.distance + t.distance);
                continue;
            }
        }
        out.push(t);
    }
    out
}

fn merge_adjacent_turns_in_place(turns: &mut Vec<DiarizedTurn>) {
    if turns.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 1..turns.len() {
        let t = turns[read];
        if turns[write].speaker == t.speaker {
            turns[write].end_ms = turns[write].end_ms.max(t.end_ms);
            turns[write].distance = 0.5 * (turns[write].distance + t.distance);
        } else {
            write += 1;
            turns[write] = t;
        }
    }
    turns.truncate(write + 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beam_decoder_timestamp_extraction_and_word_confidences() {
        // Vocab with BPE-style leading-space tokens and subword continuation.
        let vocab = SliceVocab(&[
            (10, " Hello"),
            (11, " world"),
            (12, "!"),
            (20, " Sex"),
            (21, "OS"),
            (22, " speech"),
        ]);

        let t0 = ms_to_timestamp_token(0).unwrap();
        let t1 = ms_to_timestamp_token(1_200).unwrap();
        let t2 = ms_to_timestamp_token(2_500).unwrap();
        assert_eq!(format_timestamp_token(t1).as_deref(), Some("<|1.20|>"));

        // Scripted sequence: <|0.00|> Hello world! <|1.20|> <|1.20|> SexOS speech <|2.50|> <|eot|>
        let script = [t0, 10, 11, 12, t1, t1, 20, 21, 22, t2, TOKEN_EOT];
        let prompt = [TOKEN_SOT];

        let decoder = BeamDecoder::beam(3);
        let result = decoder.decode(&prompt, &vocab, |seq| {
            let step = seq.len() - prompt.len();
            if step >= script.len() {
                return vec![(TOKEN_EOT, 10.0)];
            }
            let target = script[step];
            // Provide a competing lower-probability token to exercise beam ranking.
            let alt = if target == 10 { 20 } else { 10 };
            vec![(target, 6.0), (alt, 1.0)]
        });

        assert!(!result.repetition_suppressed);
        assert_eq!(result.segments.len(), 2);

        let s0 = &result.segments[0];
        assert_eq!(s0.start_ms, 0);
        assert_eq!(s0.end_ms, 1_200);
        assert_eq!(s0.text, "Hello world!");
        assert_eq!(s0.words.len(), 2);
        assert_eq!(s0.words[0].word, "Hello");
        assert_eq!(s0.words[1].word, "world!");
        assert!(s0.words[0].end_ms <= s0.words[1].start_ms);
        assert!(s0.words[0].confidence > 0.95 && s0.words[0].confidence <= 1.0);
        assert!(s0.confidence > 0.95 && s0.confidence <= 1.0);

        let s1 = &result.segments[1];
        assert_eq!(s1.start_ms, 1_200);
        assert_eq!(s1.end_ms, 2_500);
        assert_eq!(s1.text, "SexOS speech");
        assert_eq!(s1.words.len(), 2);
        assert_eq!(s1.words[0].word, "SexOS");
        assert_eq!(s1.words[1].word, "speech");
    }

    #[test]
    fn beam_decoder_repetition_loop_suppression() {
        let vocab = SliceVocab(&[(100, " yeah"), (101, " right"), (102, " ok")]);
        let t0 = ms_to_timestamp_token(0).unwrap();
        let prompt = [TOKEN_SOT];

        // Pathological model that tries to emit " yeah right" forever unless suppressed.
        let decoder = BeamDecoder::new(BeamDecoderConfig {
            beam_size: 2,
            max_tokens: 40,
            max_ngram_repeat: 2,
            repetition_penalty: 3.0,
            suppress_repetition_loops: true,
            ..BeamDecoderConfig::default()
        });

        let result = decoder.decode(&prompt, &vocab, |seq| {
            let gen_len = seq.len() - prompt.len();
            if gen_len == 0 {
                return vec![(t0, 8.0)];
            }
            if gen_len % 2 == 1 {
                // Strongly prefers looping token 100, with EOT as fallback.
                vec![(100, 7.0), (TOKEN_EOT, 0.5)]
            } else {
                vec![(101, 7.0), (TOKEN_EOT, 0.5)]
            }
        });

        assert!(result.repetition_suppressed, "repetition guard must activate");
        // Must terminate well before max_tokens (40) instead of looping forever.
        assert!(
            result.tokens.len() <= 10,
            "decoder should halt loop early, got {} tokens: {:?}",
            result.tokens.len(),
            result.tokens
        );
    }

    #[test]
    fn speaker_diarizer_two_speaker_clustering_and_smoothing() {
        let mut diarizer = SpeakerDiarizer::new(DiarizerConfig {
            max_cosine_distance: 0.30,
            max_speakers: 4,
            min_segment_ms: 600,
        });

        // Two well-separated 4D voice embeddings (Host A and Guest B) with small natural jitter,
        // plus one brief 200 ms cross-talk glitch inside Host A's turn to verify smoothing.
        let host_base = [0.92_f32, 0.25, 0.10, 0.05];
        let guest_base = [0.10_f32, -0.15, 0.90, 0.35];

        let samples: &[([f32; 4], u32, u32, usize)] = &[
            ([host_base[0], host_base[1] + 0.03, host_base[2], host_base[3]], 0, 1_500, 0),
            ([host_base[0] - 0.02, host_base[1], host_base[2] + 0.02, host_base[3]], 1_500, 2_800, 0),
            // Short 200 ms glitch with guest-like vector sandwiched inside host speech.
            ([guest_base[0], guest_base[1], guest_base[2], guest_base[3]], 2_800, 3_000, 0),
            ([host_base[0] + 0.01, host_base[1] - 0.02, host_base[2], host_base[3]], 3_000, 4_400, 0),
            // Guest B takes the floor for 3 seconds.
            ([guest_base[0] + 0.02, guest_base[1], guest_base[2] - 0.01, guest_base[3]], 4_400, 6_000, 1),
            ([guest_base[0], guest_base[1] + 0.03, guest_base[2], guest_base[3] - 0.02], 6_000, 7_400, 1),
            // Host A resumes.
            ([host_base[0], host_base[1] + 0.01, host_base[2] - 0.01, host_base[3]], 7_400, 9_000, 0),
        ];

        let mut segments: Vec<SttSegment> = samples
            .iter()
            .map(|&(_, start_ms, end_ms, _)| SttSegment {
                start_ms,
                end_ms,
                text: String::new(),
                words: Vec::new(),
                tokens: Vec::new(),
                avg_logprob: -0.1,
                confidence: 0.9,
                speaker: None,
            })
            .collect();
        let emb_refs: Vec<&[f32]> = samples.iter().map(|(e, _, _, _)| e.as_slice()).collect();

        let turns = diarizer.diarize_segments(&mut segments, &emb_refs);

        assert_eq!(diarizer.speaker_count(), 2, "should discover exactly 2 speakers");
        // After smoothing the 200 ms glitch, there must be 3 clean turns: A -> B -> A.
        assert_eq!(turns.len(), 3, "expected 3 smoothed turns (A, B, A), got {turns:?}");
        assert_eq!(turns[0].speaker, SpeakerId(0));
        assert_eq!((turns[0].start_ms, turns[0].end_ms), (0, 4_400));
        assert_eq!(turns[1].speaker, SpeakerId(1));
        assert_eq!((turns[1].start_ms, turns[1].end_ms), (4_400, 7_400));
        assert_eq!(turns[2].speaker, SpeakerId(0));
        assert_eq!((turns[2].start_ms, turns[2].end_ms), (7_400, 9_000));

        // 100% clustering accuracy against ground-truth speaker labels after smoothing.
        let correct = segments
            .iter()
            .zip(samples.iter())
            .filter(|(seg, &(_, _, _, expected))| seg.speaker == Some(SpeakerId(expected as u32)))
            .count();
        assert_eq!(correct, samples.len(), "expected 100% 2-speaker diarization accuracy");
    }

    #[test]
    fn beam_search_outperforms_greedy_and_enforces_monotonic_timestamps() {
        let vocab = SliceVocab(&[(1, " cat"), (2, " dog"), (3, " runs"), (4, " sleeps")]);
        let t0 = ms_to_timestamp_token(1_000).unwrap();
        let t_back = ms_to_timestamp_token(500).unwrap(); // invalid backwards timestamp
        let t1 = ms_to_timestamp_token(2_000).unwrap();
        let prompt = [TOKEN_SOT];

        // Step 0: <|1.00|>
        // Step 1: token 1 (" cat") slightly beats token 2 (" dog") locally (logit 2.0 vs 1.8)
        // Step 2: after token 1, model is uncertain (3: 0.5, 4: 0.5);
        //         after token 2, model is very confident (3: 6.0, 4: -2.0).
        // Step 3: offers an invalid backwards timestamp <|0.50|> with huge logit (10.0)
        //         alongside valid <|2.00|> (2.0); decoder must reject <|0.50|>.
        // Step 4: <|eot|>
        let logits_fn = |seq: &[u32]| -> Vec<(u32, f32)> {
            let gen = &seq[prompt.len()..];
            match gen.len() {
                0 => vec![(t0, 5.0)],
                1 => vec![(1, 2.0), (2, 1.8)],
                2 => {
                    if gen[1] == 1 {
                        vec![(3, 0.5), (4, 0.5)]
                    } else {
                        vec![(3, 6.0), (4, -2.0)]
                    }
                }
                3 => vec![(t_back, 10.0), (t1, 2.0)],
                _ => vec![(TOKEN_EOT, 8.0)],
            }
        };

        let greedy = BeamDecoder::greedy().decode(&prompt, &vocab, logits_fn);
        let beam = BeamDecoder::beam(2).decode(&prompt, &vocab, logits_fn);

        assert_eq!(greedy.segments[0].text, "cat runs");
        assert_eq!(beam.segments[0].text, "dog runs");
        assert!(
            beam.avg_logprob > greedy.avg_logprob,
            "beam search ({}) should beat greedy ({})",
            beam.avg_logprob,
            greedy.avg_logprob
        );
        // Backwards timestamp <|0.50|> must have been rejected in favor of <|2.00|>.
        assert_eq!(beam.segments[0].start_ms, 1_000);
        assert_eq!(beam.segments[0].end_ms, 2_000);
    }
}
