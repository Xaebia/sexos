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

use crate::mel_spectrogram::{exp_f64, ln_f64, sqrt_f32};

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
        let len = self.gen_tokens.len().max(1) as f64;
        let denom = if (length_penalty - 1.0).abs() < 1.0e-6 {
            len
        } else if length_penalty <= 0.0 {
            1.0
        } else {
            exp_f64((length_penalty as f64) * ln_f64(len))
        };
        (self.sum_logprob as f64 / denom) as f32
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
    let denom = if (length_penalty - 1.0).abs() < 1.0e-6 {
        len
    } else if length_penalty <= 0.0 {
        1.0
    } else {
        exp_f64((length_penalty as f64) * ln_f64(len))
    };
    (sum_logprob as f64 / denom) as f32
}

/// Numerically stable log-softmax into a caller-owned scratch buffer.
///
/// Stores raw finite `(tok, logit, orig_idx)` entries without a third rewrite pass over
/// the whole vocab; callers compute `lp = (logit as f64 - log_z) as f32` and
/// `prob = exp_f64(lp)` only for the small top-K prefix actually inspected.
/// Returns `Some((log_z, top_raw_tok, first_max_idx))`.
fn sparse_log_softmax_into(
    logits: &[(u32, f32)],
    out: &mut Vec<ScoredCand>,
) -> Option<(f64, u32, usize)> {
    out.clear();
    if logits.is_empty() {
        return None;
    }

    out.reserve(logits.len());
    let mut max_logit = f32::NEG_INFINITY;
    let mut first_max_idx = 0usize;
    let mut top_raw_tok = 0u32;
    let mut orig_idx = 0usize;
    for &(tok, l) in logits {
        if l.is_finite() {
            if l > max_logit {
                max_logit = l;
                first_max_idx = orig_idx;
                top_raw_tok = tok;
            } else if l == max_logit {
                // Match Iterator::max_by last-element tie behavior.
                top_raw_tok = tok;
            }
            out.push(ScoredCand { tok, lp: l, orig_idx });
            orig_idx += 1;
        }
    }
    if out.is_empty() || !max_logit.is_finite() {
        out.clear();
        return None;
    }

    let mut sum_exp = 0.0_f64;
    let max_d = max_logit as f64;
    for c in out.iter() {
        sum_exp += exp_f64(c.lp as f64 - max_d);
    }
    let log_z = max_d + ln_f64(sum_exp.max(1.0e-30));

    Some((log_z, top_raw_tok, first_max_idx))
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
                let Some((log_z, top_raw_tok, first_max_idx)) =
                    sparse_log_softmax_into(&raw, &mut scored)
                else {
                    pending.push(PendingChild::Keep {
                        parent_idx,
                        norm_score: hyp.normalized_score(lp_exp),
                        mark_finished: true,
                        mark_suppressed: false,
                    });
                    continue;
                };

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

                // Fast path for greedy decoding: evaluate only the single highest-raw-lp token first.
                let mut greedy_done = false;
                if beam_size == 1 {
                    let cand = scored[first_max_idx];
                    let cand_lp = (cand.lp as f64 - log_z) as f32;
                    if let Some(ts_ms) = timestamp_token_to_ms(cand.tok) {
                        if hyp.last_timestamp_ms.map_or(true, |prev| ts_ms >= prev) {
                            accepted.push(AcceptedCand {
                                tok: cand.tok,
                                adj_lp: cand_lp,
                                raw_lp: cand_lp,
                                orig_idx: cand.orig_idx,
                                penalized: false,
                            });
                            greedy_done = true;
                        }
                    } else if cand.tok == TOKEN_EOT
                        || cand.tok == TOKEN_SOT
                        || cand.tok == TOKEN_NO_TIMESTAMPS
                        || !suppress_reps
                    {
                        accepted.push(AcceptedCand {
                            tok: cand.tok,
                            adj_lp: cand_lp,
                            raw_lp: cand_lp,
                            orig_idx: cand.orig_idx,
                            penalized: false,
                        });
                        greedy_done = true;
                    } else {
                        let reps = projected_ngram_repeats(&hyp.text_tokens, cand.tok, rep_window);
                        if reps < 2 {
                            accepted.push(AcceptedCand {
                                tok: cand.tok,
                                adj_lp: cand_lp,
                                raw_lp: cand_lp,
                                orig_idx: cand.orig_idx,
                                penalized: false,
                            });
                            greedy_done = true;
                        }
                    }
                }

                if !greedy_done {
                    // Chunked partial selection in descending raw logit order (monotonic with
                    // log-probability). Compute `lp = (logit - log_z) as f32` only for the
                    // inspected prefix, and stop once raw_lp drops below the beam_size-th
                    // adjusted score.
                    let total = scored.len();
                    let mut pos = 0usize;
                    let mut window = (beam_size * 4).max(16);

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
                            if accepted.len() == beam_size {
                                let kth = accepted[beam_size - 1];
                                if cand.lp < kth.adj_lp
                                    || (cand.lp == kth.adj_lp && cand.orig_idx > kth.orig_idx)
                                {
                                    break 'scan;
                                }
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
            let p = prob.clamp(1.0e-7, 1.0);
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
            let est_end = start_ms.saturating_add((cur_tokens.len() as u32) * 160);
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
        let lp = ln_f64(prob.clamp(1.0e-7, 1.0) as f64);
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
        let w_start = seg_start_ms + ((span_ms * cursor_chars as f64) / total_chars as f64) as u32;
        cursor_chars += w_chars;
        let w_end = seg_start_ms + ((span_ms * cursor_chars as f64) / total_chars as f64) as u32;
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

/// Computes cosine distance `1.0 - cos(a, b)` in `[0.0, 2.0]`.
///
/// Returns `1.0` if either vector is empty, mismatched in length, or zero-norm.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 1.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = sqrt_f32(na) * sqrt_f32(nb);
    if denom <= 1.0e-12 {
        return 1.0;
    }
    (1.0 - (dot / denom).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut norm_sq = 0.0_f32;
    for &x in v {
        norm_sq += x * x;
    }
    let norm = sqrt_f32(norm_sq);
    if norm <= 1.0e-12 {
        return vec![0.0; v.len()];
    }
    let inv = 1.0 / norm;
    v.iter().map(|&x| x * inv).collect()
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
    count: u32,
}

/// Online cosine-distance speaker diarizer with minimum-segment smoothing.
#[derive(Clone, Debug)]
pub struct SpeakerDiarizer {
    config: DiarizerConfig,
    clusters: Vec<SpeakerCluster>,
}

impl SpeakerDiarizer {
    pub fn new(config: DiarizerConfig) -> Self {
        let mut cfg = config;
        if cfg.max_speakers == 0 {
            cfg.max_speakers = 1;
        }
        Self {
            config: cfg,
            clusters: Vec::new(),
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
    /// newly allocated `SpeakerId(0..N)`, updating the matched speaker's L2-normalized centroid.
    pub fn assign(&mut self, embedding: &[f32], start_ms: u32, end_ms: u32) -> DiarizedTurn {
        let unit = l2_normalize(embedding);

        let mut best_idx: Option<usize> = None;
        let mut best_dist = f32::INFINITY;
        for (i, cluster) in self.clusters.iter().enumerate() {
            let d = cosine_distance(&unit, &cluster.centroid);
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
                centroid: unit,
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
            let n = cluster.count as f32;
            let inv = 1.0 / (n + 1.0);
            for (c, &u) in cluster.centroid.iter_mut().zip(unit.iter()) {
                *c = (*c * n + u) * inv;
            }
            cluster.centroid = l2_normalize(&cluster.centroid);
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
    /// 3. Re-merges adjacent turns of the same speaker.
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
            merged = merge_adjacent_turns(&merged);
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
