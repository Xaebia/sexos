// SPDX-License-Identifier: GPL-3.0-only
//! Cross-architecture bit-exact parity tests, adversarial edge-case coverage, and paired
//! `--release` microbenchmarks comparing `sex_splice::align` against the verbatim
//! `origin/master` baseline implementation.

use sex_splice::align::{
    ctc_align_words, detect_acoustic_hesitations, find_unexplained_speech_holes, snap_cut_edges,
    snap_cut_to_quiet_frames, sync_offset_by_envelope, word_ctc_labels, AudibleEdgeRefusal,
    EdgeSnapReport, LevelEnvelope, CTC_ALPHABET, CTC_BLANK, CTC_SEP, DEFAULT_CTC_FRAME_US,
};
use sex_splice::transcript::{SourceCut, Transcript, Word};
use sex_splice::{Micros, Range, SECOND};
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Deterministic PRNG & Synthetic Audio Generators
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
    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 16) as u16
    }
    fn next_i16(&mut self) -> i16 {
        self.next_u16() as i16
    }
    fn next_range(&mut self, max_excl: u64) -> u64 {
        self.next_u64() % max_excl.max(1)
    }
}

fn synth_triangle_tone(out: &mut [i16], sample_rate: u32, freq_hz: u32, amp: i32) {
    let sr = sample_rate as u64;
    let f = freq_hz.max(1) as u64;
    for (i, s) in out.iter_mut().enumerate() {
        let p = (i as u64 * 4 * f) % (4 * sr);
        let tri = if p < sr {
            (p as i64 * amp as i64) / sr as i64
        } else if p < 3 * sr {
            amp as i64 - ((p - sr) as i64 * amp as i64) / sr as i64
        } else {
            -amp as i64 + ((p - 3 * sr) as i64 * amp as i64) / sr as i64
        };
        *s = (*s as i32 + tri as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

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

fn env_from_rms(rms: Vec<u16>, bucket_us: Micros) -> LevelEnvelope {
    LevelEnvelope {
        bucket_us,
        peak: rms.clone(),
        rms,
    }
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

// ============================================================================
// Verbatim `origin/master` Baseline Implementations (for exact parity & paired benches)
// ============================================================================

mod baseline {
    use super::*;

    const MIN_NOISE_FLOOR: u16 = 32;
    const MIN_HOLE_SPEECH_US: Micros = 120_000;
    const MIN_HESITATION_US: Micros = 120_000;
    const MAX_HESITATION_US: Micros = 1_200_000;
    const HESITATION_BUCKET_US: Micros = 10_000;

    const CTC_ASCII_LUT: [u8; 128] = {
        let mut lut = [0u8; 128];
        let mut i = 0usize;
        while i < CTC_ALPHABET.len() {
            let ch = CTC_ALPHABET[i];
            let cls = (5 + i) as u8;
            lut[ch as usize] = cls;
            if ch >= b'A' && ch <= b'Z' {
                lut[(ch + 32) as usize] = cls;
            }
            i += 1;
        }
        lut
    };

    pub fn from_mono_i16(pcm: &[i16], sample_rate: u32, bucket_us: Micros) -> LevelEnvelope {
        let safe_bucket = bucket_us.max(1);
        if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
            return LevelEnvelope {
                bucket_us: safe_bucket,
                rms: Vec::new(),
                peak: Vec::new(),
            };
        }
        let sr = sample_rate as u128;
        let bus = safe_bucket as u128;
        let sec = SECOND as u128;
        let est_buckets = (((pcm.len() as u128 * sec) / (sr * bus)) as usize + 1).min(pcm.len());
        let mut rms = Vec::with_capacity(est_buckets);
        let mut peak = Vec::with_capacity(est_buckets);
        let mut b: u128 = 0;
        let mut start = 0usize;
        while start < pcm.len() {
            let raw_end = (((b + 1) * bus * sr) / sec) as usize;
            let end = raw_end.max(start + 1).min(pcm.len());
            let slice = &pcm[start..end];
            let count = slice.len();
            let mut s0: u64 = 0;
            let mut s1: u64 = 0;
            let mut s2: u64 = 0;
            let mut s3: u64 = 0;
            let mut m0: u16 = 0;
            let mut m1: u16 = 0;
            let mut m2: u16 = 0;
            let mut m3: u16 = 0;
            let mut chunks = slice.chunks_exact(4);
            for c in chunks.by_ref() {
                let a0 = c[0].unsigned_abs();
                let a1 = c[1].unsigned_abs();
                let a2 = c[2].unsigned_abs();
                let a3 = c[3].unsigned_abs();
                if a0 > m0 { m0 = a0; }
                if a1 > m1 { m1 = a1; }
                if a2 > m2 { m2 = a2; }
                if a3 > m3 { m3 = a3; }
                s0 += (a0 as u32 * a0 as u32) as u64;
                s1 += (a1 as u32 * a1 as u32) as u64;
                s2 += (a2 as u32 * a2 as u32) as u64;
                s3 += (a3 as u32 * a3 as u32) as u64;
            }
            let mut sum_sq = s0 + s1 + s2 + s3;
            let mut max_a = m0.max(m1).max(m2.max(m3));
            for &s in chunks.remainder() {
                let a = s.unsigned_abs();
                if a > max_a { max_a = a; }
                sum_sq += (a as u32 * a as u32) as u64;
            }
            rms.push((sum_sq / count as u64).isqrt() as u16);
            peak.push(max_a);
            start = end;
            b += 1;
        }
        LevelEnvelope {
            bucket_us: safe_bucket,
            rms,
            peak,
        }
    }

    pub fn from_stereo_i16(pcm: &[[i16; 2]], sample_rate: u32, bucket_us: Micros) -> LevelEnvelope {
        let safe_bucket = bucket_us.max(1);
        if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
            return LevelEnvelope {
                bucket_us: safe_bucket,
                rms: Vec::new(),
                peak: Vec::new(),
            };
        }
        let sr = sample_rate as u128;
        let bus = safe_bucket as u128;
        let sec = SECOND as u128;
        let est_buckets = (((pcm.len() as u128 * sec) / (sr * bus)) as usize + 1).min(pcm.len());
        let mut rms = Vec::with_capacity(est_buckets);
        let mut peak = Vec::with_capacity(est_buckets);
        let mut b: u128 = 0;
        let mut start = 0usize;
        while start < pcm.len() {
            let raw_end = (((b + 1) * bus * sr) / sec) as usize;
            let end = raw_end.max(start + 1).min(pcm.len());
            let slice = &pcm[start..end];
            let count = slice.len();
            let mut s0: u64 = 0;
            let mut s1: u64 = 0;
            let mut m0: u16 = 0;
            let mut m1: u16 = 0;
            let mut chunks = slice.chunks_exact(2);
            for c in chunks.by_ref() {
                let al0 = c[0][0].unsigned_abs();
                let ar0 = c[0][1].unsigned_abs();
                let al1 = c[1][0].unsigned_abs();
                let ar1 = c[1][1].unsigned_abs();
                m0 = m0.max(al0.max(ar0));
                m1 = m1.max(al1.max(ar1));
                s0 += (al0 as u32 * al0 as u32) as u64 + (ar0 as u32 * ar0 as u32) as u64;
                s1 += (al1 as u32 * al1 as u32) as u64 + (ar1 as u32 * ar1 as u32) as u64;
            }
            let mut sum_sq = s0 + s1;
            let mut max_a = m0.max(m1);
            for &[l, r] in chunks.remainder() {
                let al = l.unsigned_abs();
                let ar = r.unsigned_abs();
                max_a = max_a.max(al.max(ar));
                sum_sq += (al as u32 * al as u32) as u64 + (ar as u32 * ar as u32) as u64;
            }
            rms.push((sum_sq / (count as u64 * 2)).isqrt() as u16);
            peak.push(max_a);
            start = end;
            b += 1;
        }
        LevelEnvelope {
            bucket_us: safe_bucket,
            rms,
            peak,
        }
    }

    pub fn noise_floor(env: &LevelEnvelope) -> u16 {
        let len = env.rms.len();
        if len == 0 {
            return MIN_NOISE_FLOOR;
        }
        let idx = (len / 5).min(49).min(len - 1);
        let k = idx + 1;
        if k == 1 {
            return env.rms.iter().copied().min().unwrap_or(0).max(MIN_NOISE_FLOOR);
        }
        #[inline(always)]
        fn sift_down(heap: &mut [u16; 50], len: usize, mut i: usize) {
            let val = heap[i];
            loop {
                let left = i * 2 + 1;
                if left >= len { break; }
                let right = left + 1;
                let largest = if right < len && heap[right] > heap[left] { right } else { left };
                if heap[largest] <= val { break; }
                heap[i] = heap[largest];
                i = largest;
            }
            heap[i] = val;
        }
        let mut heap = [0u16; 50];
        heap[..k].copy_from_slice(&env.rms[..k]);
        for p in (0..k / 2).rev() {
            sift_down(&mut heap, k, p);
        }
        let mut top = heap[0];
        for &v in &env.rms[k..] {
            if v < top {
                heap[0] = v;
                sift_down(&mut heap, k, 0);
                top = heap[0];
            }
        }
        top.max(MIN_NOISE_FLOOR)
    }

    fn duration_us(env: &LevelEnvelope) -> Micros {
        if env.bucket_us <= 0 { 0 } else { (env.rms.len() as Micros).saturating_mul(env.bucket_us) }
    }

    fn bucket_bounds(env: &LevelEnvelope, range: Range) -> Option<(usize, usize)> {
        if range.is_empty() || env.rms.is_empty() || env.bucket_us <= 0 || range.end <= 0 {
            return None;
        }
        let b0 = (range.start.max(0) / env.bucket_us) as usize;
        let end = range.end.max(0);
        let b1 = ((end / env.bucket_us).saturating_add(i64::from(end % env.bucket_us != 0)) as usize)
            .min(env.rms.len());
        if b0 >= b1 || b0 >= env.rms.len() { None } else { Some((b0, b1)) }
    }

    fn rms_at(env: &LevelEnvelope, at_us: Micros) -> u16 {
        if env.rms.is_empty() || env.bucket_us <= 0 { return 0; }
        let idx = (at_us.max(0) / env.bucket_us) as usize;
        env.rms[idx.min(env.rms.len() - 1)]
    }

    fn frame_time_us(frame_idx: i64, fps_num: u32, fps_den: u32) -> Micros {
        if frame_idx <= 0 { return 0; }
        ((frame_idx as i128 * fps_den.max(1) as i128 * SECOND as i128) / fps_num.max(1) as i128) as Micros
    }

    fn floor_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
        if t <= 0 { return 0; }
        let num = fps_num.max(1) as i128;
        let den = fps_den.max(1) as i128;
        let mut k = ((t as i128 * num) / (den * SECOND as i128)) as i64;
        while frame_time_us(k + 1, fps_num, fps_den) <= t { k += 1; }
        while k > 0 && frame_time_us(k, fps_num, fps_den) > t { k -= 1; }
        k
    }

    fn ceil_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
        if t <= 0 { return 0; }
        let k = floor_frame_idx(t, fps_num, fps_den);
        if frame_time_us(k, fps_num, fps_den) < t { k + 1 } else { k }
    }

    #[derive(Clone, Copy)]
    struct QuietRun { b0: usize, b1: usize, start_us: Micros, end_us: Micros }

    fn collect_quiet_runs(env: &LevelEnvelope, qt: u16) -> Vec<QuietRun> {
        let mut runs = Vec::new();
        let mut i = 0;
        while i < env.rms.len() {
            if env.rms[i] <= qt {
                let b0 = i;
                while i < env.rms.len() && env.rms[i] <= qt { i += 1; }
                runs.push(QuietRun {
                    b0, b1: i,
                    start_us: b0 as Micros * env.bucket_us,
                    end_us: i as Micros * env.bucket_us,
                });
            } else {
                i += 1;
            }
        }
        runs
    }

    fn valley_rms_at(env: &LevelEnvelope, run: &QuietRun, t_f: Micros) -> u16 {
        let b_right = ((t_f / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1);
        let b_left = if t_f > 0 {
            (((t_f - 1) / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1)
        } else { b_right };
        ((env.rms[b_left] as u32 + env.rms[b_right] as u32) / 2) as u16
    }

    #[allow(clippy::too_many_arguments)]
    fn snap_single_edge(
        env: &LevelEnvelope, runs: &[QuietRun], fps_num: u32, fps_den: u32,
        edge_us: Micros, win_lo: Micros, win_hi: Micros,
        min_frame_us: Option<Micros>, is_end_edge: bool, qt: u16,
    ) -> Result<Micros, AudibleEdgeRefusal> {
        let env_end = duration_us(env);
        let first = runs.partition_point(|r| r.end_us < win_lo);
        let mut best: Option<(i64, Micros)> = None;
        let mut any_overlap = false;
        for run in &runs[first..] {
            if run.start_us > win_hi { break; }
            let lo = run.start_us.max(win_lo);
            let hi = run.end_us.min(win_hi);
            if !(hi > lo || (win_lo == win_hi && run.start_us <= win_lo && win_lo <= run.end_us)) {
                continue;
            }
            any_overlap = true;
            let k_start = ceil_frame_idx(run.start_us, fps_num, fps_den);
            let k_end = floor_frame_idx(run.end_us, fps_num, fps_den);
            if k_start <= k_end {
                for k in k_start..=k_end {
                    let t_f = frame_time_us(k, fps_num, fps_den);
                    if let Some(min_t) = min_frame_us {
                        if t_f <= min_t { continue; }
                    }
                    let outside = if t_f < win_lo || t_f > win_hi { 500_000i64 } else { 0 };
                    let bpen = if (t_f == run.start_us && run.b0 > 0) || (t_f == run.end_us && run.b1 < env.rms.len()) { 50_000i64 } else { 0 };
                    let cost = outside + bpen + valley_rms_at(env, run, t_f) as i64 * 1_000 + (t_f - edge_us).abs() / 1_000;
                    if best.is_none_or(|(bc, _)| cost < bc) { best = Some((cost, t_f)); }
                }
            } else {
                let k_out = if is_end_edge { ceil_frame_idx(run.start_us, fps_num, fps_den) } else { floor_frame_idx(run.end_us, fps_num, fps_den) };
                let t_f = frame_time_us(k_out, fps_num, fps_den).clamp(0, env_end);
                if min_frame_us.is_none_or(|min_t| t_f > min_t) {
                    let cost = 1_000_000i64 + valley_rms_at(env, run, run.start_us) as i64 * 1_000 + (t_f - edge_us).abs() / 1_000;
                    if best.is_none_or(|(bc, _)| cost < bc) { best = Some((cost, t_f)); }
                }
            }
        }
        if !any_overlap {
            return Err(AudibleEdgeRefusal { at_source: edge_us, is_end_edge, rms_at_edge: rms_at(env, edge_us), quiet_threshold: qt });
        }
        best.map(|(_, t)| t).ok_or(AudibleEdgeRefusal { at_source: edge_us, is_end_edge, rms_at_edge: rms_at(env, edge_us), quiet_threshold: qt })
    }

    pub fn snap_cut_edges(
        env: &LevelEnvelope, fps_num: u32, fps_den: u32, cuts: &[SourceCut], max_search_us: Micros,
    ) -> Result<Vec<(SourceCut, EdgeSnapReport)>, AudibleEdgeRefusal> {
        let mut out = Vec::with_capacity(cuts.len());
        if cuts.is_empty() { return Ok(out); }
        let fps_num = fps_num.max(1);
        let fps_den = fps_den.max(1);
        if env.rms.is_empty() || env.bucket_us <= 0 {
            for &cut in cuts {
                let s_idx = floor_frame_idx(cut.range.start.max(0), fps_num, fps_den);
                let e_idx = ceil_frame_idx(cut.range.end.max(0), fps_num, fps_den).max(s_idx + 1);
                let snapped = Range::new(frame_time_us(s_idx, fps_num, fps_den), frame_time_us(e_idx, fps_num, fps_den));
                out.push((
                    SourceCut { media: cut.media, range: snapped },
                    EdgeSnapReport {
                        original: cut.range, snapped,
                        start_moved_us: snapped.start - cut.range.start,
                        end_moved_us: snapped.end - cut.range.end,
                    },
                ));
            }
            return Ok(out);
        }
        let qt = (noise_floor(env) as u32 * 2).max(180).min(u16::MAX as u32) as u16;
        let runs = collect_quiet_runs(env, qt);
        let search = max_search_us.max(0);
        let env_end = duration_us(env);
        for &cut in cuts {
            let original = cut.range;
            let mut start_hi_cap = original.end.min(env_end);
            let mut end_lo_cap = original.start.max(0);
            if let Some((b0, b1)) = bucket_bounds(env, original) {
                let fl = (b0..b1).find(|&b| env.rms[b] > qt);
                let ll = (b0..b1).rev().find(|&b| env.rms[b] > qt);
                if let (Some(fl), Some(ll)) = (fl, ll) {
                    start_hi_cap = start_hi_cap.min((ll + 1) as Micros * env.bucket_us);
                    end_lo_cap = end_lo_cap.max(fl as Micros * env.bucket_us);
                }
            }
            let start_lo = original.start.saturating_sub(search).max(0).min(env_end);
            let start_hi = original.start.saturating_add(search).clamp(start_lo, start_hi_cap.max(start_lo));
            let ss = snap_single_edge(env, &runs, fps_num, fps_den, original.start, start_lo, start_hi, None, false, qt)?;
            let end_lo_raw = original.end.saturating_sub(search).max(end_lo_cap).max(0).min(env_end);
            let end_hi = original.end.saturating_add(search).max(end_lo_raw).min(env_end);
            let se = snap_single_edge(env, &runs, fps_num, fps_den, original.end, end_lo_raw, end_hi, Some(ss), true, qt)?;
            let snapped = Range::new(ss, se);
            out.push((
                SourceCut { media: cut.media, range: snapped },
                EdgeSnapReport {
                    original, snapped,
                    start_moved_us: snapped.start - original.start,
                    end_moved_us: snapped.end - original.end,
                },
            ));
        }
        Ok(out)
    }

    pub fn word_ctc_labels(text: &str) -> Option<Vec<usize>> {
        let trimmed = text.trim();
        if trimmed.is_empty() { return None; }
        if (trimmed.starts_with('[') && trimmed.ends_with(']'))
            || (trimmed.starts_with('<') && trimmed.ends_with('>'))
        {
            return None;
        }
        let mut last_letter_end = 0usize;
        for (idx, ch) in trimmed.char_indices() {
            if ch.is_ascii_alphabetic() { last_letter_end = idx; }
        }
        if !trimmed.as_bytes().iter().any(|b| b.is_ascii_alphabetic()) { return None; }
        let mut out = Vec::with_capacity(trimmed.len());
        let mut prev_was_letter = false;
        for (idx, ch) in trimmed.char_indices() {
            if ch.is_ascii_alphabetic() {
                let cls = CTC_ASCII_LUT[ch as usize];
                if cls != 0 { out.push(cls as usize); }
                prev_was_letter = true;
            } else if ch == '\'' || ch == '\u{2019}' {
                if prev_was_letter && idx < last_letter_end {
                    let cls = CTC_ASCII_LUT[b'\'' as usize];
                    if cls != 0 { out.push(cls as usize); }
                }
                prev_was_letter = false;
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }

    fn trim_trailing_silence(range: Range, min_len_us: Micros, env: &LevelEnvelope, qt: u16) -> Range {
        if range.is_empty() || env.rms.is_empty() || env.bucket_us <= 0 { return range; }
        let Some((b0, b1)) = bucket_bounds(env, range) else { return range; };
        if let Some(last) = (b0..b1).rev().find(|&b| env.rms[b] > qt) {
            let audible_end = ((last + 1) as Micros * env.bucket_us).min(range.end);
            let floor_end = (range.start + min_len_us.max(1)).min(range.end);
            Range::new(range.start, audible_end.max(floor_end))
        } else { range }
    }

    /// Verbatim `origin/master` interleaved `i64` CTC Viterbi solver.
    pub fn ctc_align_words(
        log_probs: &[[i16; 32]], frame_us: Micros, media: u32, words: &[Word], env: Option<&LevelEnvelope>,
    ) -> Transcript {
        if words.is_empty() || frame_us <= 0 {
            return Transcript { media, words: words.to_vec() };
        }
        let env_qt = env.map(|e| (noise_floor(e) as u32 * 2).max(180).min(u16::MAX as u32) as u16);
        let mut tok_class: Vec<u8> = Vec::with_capacity(words.len() * 6);
        let mut tok_owner: Vec<u32> = Vec::with_capacity(words.len() * 6);
        let mut any_alignable = false;
        for (wi, w) in words.iter().enumerate() {
            if let Some(labels) = word_ctc_labels(&w.text) {
                if any_alignable {
                    tok_class.push(CTC_SEP as u8);
                    tok_owner.push(u32::MAX);
                }
                any_alignable = true;
                for c in labels {
                    tok_class.push(c as u8);
                    tok_owner.push(wi as u32);
                }
            }
        }
        if tok_class.is_empty() {
            let mut fallback = words.to_vec();
            if let (Some(e), Some(qt)) = (env, env_qt) {
                for w in &mut fallback { w.source = trim_trailing_silence(w.source, frame_us, e, qt); }
            }
            return Transcript { media, words: fallback };
        }
        let k_len = tok_class.len();
        let mut min_frames = 1usize;
        let mut can_skip = vec![false; k_len];
        for k in 1..k_len {
            if tok_class[k] == tok_class[k - 1] { min_frames += 2; } else { min_frames += 1; can_skip[k] = true; }
        }
        let t_len = log_probs.len();
        if t_len < min_frames {
            return Transcript { media, words: words.to_vec() };
        }
        let l_len = k_len * 2 + 1;
        let mut min_rem = vec![0usize; l_len];
        if l_len >= 3 {
            for s in (0..l_len - 2).rev() {
                let mut best_next = min_rem[s + 1];
                if (s & 1) == 1 && s + 2 < l_len && can_skip[(s + 2) >> 1] {
                    best_next = best_next.min(min_rem[s + 2]);
                }
                min_rem[s] = best_next + 1;
            }
        }
        const NEG_INF: i64 = i64::MIN / 4;
        const REACHABLE_FLOOR: i64 = NEG_INF / 2;
        let mut prev_dp = vec![NEG_INF; l_len];
        let mut curr_dp = vec![NEG_INF; l_len];
        let mut bp = vec![0u8; t_len * l_len];
        prev_dp[0] = log_probs[0][CTC_BLANK] as i64;
        if l_len > 1 { prev_dp[1] = log_probs[0][tok_class[0] as usize] as i64; }
        let mut s_min = 0usize;
        for t in 1..t_len {
            let probs = &log_probs[t];
            let rem = t_len - 1 - t;
            while s_min < l_len && min_rem[s_min] > rem { s_min += 1; }
            let s_max = (2 * t + 1).min(l_len - 1);
            if s_min > s_max { break; }
            for g in &mut curr_dp[s_min.saturating_sub(2)..s_min] { *g = NEG_INF; }
            for g in &mut curr_dp[(s_max + 1)..(s_max + 3).min(l_len)] { *g = NEG_INF; }
            let bp_row = &mut bp[t * l_len..(t + 1) * l_len];
            let emit_blank = probs[CTC_BLANK] as i64;
            let mut s = s_min;
            if s == 0 {
                let p0 = prev_dp[0];
                curr_dp[0] = if p0 > REACHABLE_FLOOR { p0 + emit_blank } else { NEG_INF };
                bp_row[0] = 0;
                s = 1;
            }
            if s <= s_max && (s & 1) == 1 {
                let k = s >> 1;
                let mut best = prev_dp[s];
                let mut step = 0u8;
                if prev_dp[s - 1] > best { best = prev_dp[s - 1]; step = 1; }
                if can_skip[k] && prev_dp[s - 2] > best { best = prev_dp[s - 2]; step = 2; }
                curr_dp[s] = if best > REACHABLE_FLOOR { best + probs[tok_class[k] as usize] as i64 } else { NEG_INF };
                bp_row[s] = step;
                s += 1;
            }
            while s + 1 <= s_max {
                let pe0 = prev_dp[s];
                let pe1 = prev_dp[s - 1];
                let (eb, es) = if pe1 > pe0 { (pe1, 1u8) } else { (pe0, 0u8) };
                curr_dp[s] = if eb > REACHABLE_FLOOR { eb + emit_blank } else { NEG_INF };
                bp_row[s] = es;
                let so = s + 1;
                let k = so >> 1;
                let mut ob = prev_dp[so];
                let mut os = 0u8;
                if pe0 > ob { ob = pe0; os = 1; }
                if can_skip[k] && pe1 > ob { ob = pe1; os = 2; }
                curr_dp[so] = if ob > REACHABLE_FLOOR { ob + probs[tok_class[k] as usize] as i64 } else { NEG_INF };
                bp_row[so] = os;
                s += 2;
            }
            if s == s_max {
                let pe0 = prev_dp[s];
                let pe1 = prev_dp[s - 1];
                let (eb, es) = if pe1 > pe0 { (pe1, 1u8) } else { (pe0, 0u8) };
                curr_dp[s] = if eb > REACHABLE_FLOOR { eb + emit_blank } else { NEG_INF };
                bp_row[s] = es;
            }
            std::mem::swap(&mut prev_dp, &mut curr_dp);
        }
        let end_state = if l_len >= 2 && prev_dp[l_len - 2] > prev_dp[l_len - 1] { l_len - 2 } else { l_len - 1 };
        if prev_dp[end_state] <= REACHABLE_FLOOR {
            return Transcript { media, words: words.to_vec() };
        }
        let mut first_frame: Vec<Option<usize>> = vec![None; words.len()];
        let mut last_frame: Vec<Option<usize>> = vec![None; words.len()];
        let mut s = end_state;
        for t in (0..t_len).rev() {
            if (s & 1) == 1 {
                let owner = tok_owner[s >> 1];
                if owner != u32::MAX {
                    let wi = owner as usize;
                    first_frame[wi] = Some(first_frame[wi].map_or(t, |f| f.min(t)));
                    last_frame[wi] = Some(last_frame[wi].map_or(t, |l| l.max(t)));
                }
            }
            if t > 0 { s -= bp[t * l_len + s] as usize; }
        }
        let mut aligned_words = Vec::with_capacity(words.len());
        for (wi, w) in words.iter().enumerate() {
            let mut range = match (first_frame[wi], last_frame[wi]) {
                (Some(f0), Some(f1)) => Range::new(f0 as Micros * frame_us, (f1 + 1) as Micros * frame_us),
                _ => w.source,
            };
            if let (Some(e), Some(qt)) = (env, env_qt) {
                range = trim_trailing_silence(range, frame_us, e, qt);
            }
            aligned_words.push(Word { text: w.text.clone(), source: range });
        }
        let mut next_aligned_start: Option<Micros> = None;
        let mut hi_bound = vec![None; aligned_words.len()];
        for wi in (0..aligned_words.len()).rev() {
            hi_bound[wi] = next_aligned_start;
            if first_frame[wi].is_some() { next_aligned_start = Some(aligned_words[wi].source.start); }
        }
        for wi in 0..aligned_words.len() {
            if first_frame[wi].is_none() {
                let lo = if wi > 0 { aligned_words[wi - 1].source.end } else { 0 };
                let mut r = aligned_words[wi].source;
                if r.start < lo { r.start = lo; }
                if let Some(me) = hi_bound[wi] { if r.end > me { r.end = me; } }
                if r.end < r.start { r.end = r.start; }
                aligned_words[wi].source = r;
            }
        }
        Transcript { media, words: aligned_words }
    }

    fn wordless_gaps(tr: &Transcript, dur: Micros) -> Vec<Range> {
        if dur <= 0 { return Vec::new(); }
        if tr.words.is_empty() { return vec![Range::new(0, dur)]; }
        let mut gaps = Vec::with_capacity(tr.words.len() + 1);
        let f0 = tr.words[0].source.start.clamp(0, dur);
        if f0 > 0 { gaps.push(Range::new(0, f0)); }
        for p in tr.words.windows(2) {
            let a = p[0].source.end.clamp(0, dur);
            let b = p[1].source.start.clamp(0, dur);
            if b > a { gaps.push(Range::new(a, b)); }
        }
        let le = tr.words.last().map(|w| w.source.end.clamp(0, dur)).unwrap_or(0);
        if dur > le { gaps.push(Range::new(le, dur)); }
        gaps
    }

    pub fn find_unexplained_speech_holes(
        tr: &Transcript, env: &LevelEnvelope, dur: Micros, min_gap_us: Micros,
    ) -> Vec<Range> {
        if env.rms.is_empty() || env.bucket_us <= 0 || dur <= 0 { return Vec::new(); }
        let thresh = (noise_floor(env) as u32 * 4).clamp(400, 16_000) as u16;
        let min_gap = min_gap_us.max(0);
        let max_bridge = (30_000 / env.bucket_us).max(0) as usize;
        let mut holes = Vec::new();
        for gap in wordless_gaps(tr, dur) {
            if gap.len() < min_gap { continue; }
            let Some((b0, b1)) = bucket_bounds(env, gap) else { continue; };
            let mut i = b0;
            while i < b1 {
                if env.rms[i] > thresh {
                    let rs = i;
                    let mut re = i + 1;
                    let mut j = re;
                    while j < b1 {
                        if env.rms[j] > thresh { re = j + 1; j += 1; }
                        else if j - re < max_bridge { j += 1; }
                        else { break; }
                    }
                    let su = (rs as Micros * env.bucket_us).max(gap.start);
                    let eu = (re as Micros * env.bucket_us).min(gap.end);
                    if eu - su >= MIN_HOLE_SPEECH_US { holes.push(Range::new(su, eu)); }
                    i = re;
                } else { i += 1; }
            }
        }
        holes
    }

    pub fn detect_acoustic_hesitations(pcm: &[i16], sr: u32, tr: &Transcript) -> Vec<SourceCut> {
        if pcm.is_empty() || sr == 0 { return Vec::new(); }
        let env = from_mono_i16(pcm, sr, HESITATION_BUCKET_US);
        if env.rms.is_empty() { return Vec::new(); }
        let dur = ((pcm.len() as i128 * SECOND as i128) / sr as i128) as Micros;
        let voiced_min = (noise_floor(&env) as u32 * 3).clamp(250, 12_000) as u16;
        let max_zcr = (sr / 6) as u64;
        let mut cuts = Vec::new();
        for gap in wordless_gaps(tr, dur) {
            if gap.len() < MIN_HESITATION_US { continue; }
            let Some((b0, b1)) = bucket_bounds(&env, gap) else { continue; };
            let mut i = b0;
            while i < b1 {
                if env.rms[i] >= voiced_min {
                    let rb0 = i;
                    let mut rb1 = i + 1;
                    let mut j = rb1;
                    while j < b1 {
                        if env.rms[j] >= voiced_min { rb1 = j + 1; j += 1; }
                        else if j == rb1 && j + 1 < b1 && env.rms[j + 1] >= voiced_min { j += 1; }
                        else { break; }
                    }
                    let su = (rb0 as Micros * HESITATION_BUCKET_US).max(gap.start);
                    let eu = (rb1 as Micros * HESITATION_BUCKET_US).min(gap.end);
                    let du = eu - su;
                    if (MIN_HESITATION_US..=MAX_HESITATION_US).contains(&du) {
                        let s0 = ((su as u128 * sr as u128) / SECOND as u128) as usize;
                        let s1 = (((eu as u128 * sr as u128) / SECOND as u128) as usize).min(pcm.len());
                        if s1 > s0 + 1 {
                            let seg = &pcm[s0..s1];
                            let mut crossings: u64 = 0;
                            let mut prev = seg[0];
                            for &cur in &seg[1..] {
                                crossings += (((prev ^ cur) as u16) >> 15) as u64;
                                prev = cur;
                            }
                            let zcr = crossings * sr as u64 / (s1 - s0) as u64;
                            if crossings > 0 && zcr < max_zcr {
                                let slice = &env.rms[rb0..rb1];
                                let core = if slice.len() >= 4 { &slice[1..slice.len() - 1] } else { slice };
                                let mean = core.iter().map(|&v| v as u64).sum::<u64>() / core.len().max(1) as u64;
                                if mean > 0 {
                                    let var = core.iter().map(|&v| { let d = v as i64 - mean as i64; (d * d) as u64 }).sum::<u64>() / core.len() as u64;
                                    if var.isqrt() * 1_000 / mean <= 450 {
                                        cuts.push(SourceCut { media: tr.media, range: Range::new(su, eu) });
                                    }
                                }
                            }
                        }
                    }
                    i = rb1;
                } else { i += 1; }
            }
        }
        cuts
    }

    // Verbatim `origin/master` Stockham FFT `sync_offset_by_envelope` baseline (5-iter bisection,
    // `u128` prefixes, `Vec<i32>` centered arrays, 6 separate FFT `Vec`s, `fdiv` Pass 1a).
    #[inline]
    fn inv_sqrt_f64_5(x: f64) -> f64 {
        if x <= 0.0 { return 0.0; }
        let hx = 0.5 * x;
        let mut y = f64::from_bits(0x5fe6_eb50_c7b5_37a9u64 - (x.to_bits() >> 1));
        for _ in 0..5 { y *= 1.5 - hx * y * y; }
        y
    }

    fn build_quarter_cos_orig(n: usize) -> Vec<f64> {
        let q = n / 4;
        let mut cos_q = vec![0.0f64; q + 1];
        cos_q[0] = 1.0;
        cos_q[q] = 0.0;
        if q >= 2 {
            cos_q[q / 2] = std::f64::consts::FRAC_1_SQRT_2;
            let half_q = q / 2;
            let mut step = half_q;
            while step >= 2 {
                let half = step / 2;
                let mut i0 = 0;
                while i0 < half_q {
                    let i1 = i0 + step;
                    let mid = i0 + half;
                    let cx = cos_q[i0] + cos_q[i1];
                    let sx = cos_q[q - i0] + cos_q[q - i1];
                    let il = inv_sqrt_f64_5(cx * cx + sx * sx);
                    cos_q[mid] = cx * il;
                    cos_q[q - mid] = sx * il;
                    i0 += step;
                }
                step = half;
            }
        }
        cos_q
    }

    fn fft_orig(
        buf_re: &mut [f64], buf_im: &mut [f64], tmp_re: &mut [f64], tmp_im: &mut [f64],
        cos_q: &[f64], table_n: usize,
    ) -> bool {
        let n = buf_re.len();
        let q_tbl = table_n / 4;
        let mut src_re = buf_re;
        let mut src_im = buf_im;
        let mut dst_re = tmp_re;
        let mut dst_im = tmp_im;
        let mut in_buf = true;
        {
            let m = n / 4;
            let tw_step = table_n / n;
            let (x0r, rest) = src_re.split_at(m);
            let (x1r, rest) = rest.split_at(m);
            let (x2r, x3r) = rest.split_at(m);
            let (x0i, rest) = src_im.split_at(m);
            let (x1i, rest) = rest.split_at(m);
            let (x2i, x3i) = rest.split_at(m);
            let mut k1 = 0usize;
            for (k, (yr, yi)) in dst_re.chunks_exact_mut(4).zip(dst_im.chunks_exact_mut(4)).enumerate() {
                let a0r = x0r[k] + x2r[k]; let a0i = x0i[k] + x2i[k];
                let a1r = x0r[k] - x2r[k]; let a1i = x0i[k] - x2i[k];
                let a2r = x1r[k] + x3r[k]; let a2i = x1i[k] + x3i[k];
                let a3r = x1r[k] - x3r[k]; let a3i = x1i[k] - x3i[k];
                let w1r = cos_q[k1]; let w1i = -cos_q[q_tbl - k1]; k1 += tw_step;
                let w2r = w1r * w1r - w1i * w1i; let w2i = 2.0 * w1r * w1i;
                let w3r = w1r * w2r - w1i * w2i; let w3i = w1r * w2i + w1i * w2r;
                yr[0] = a0r + a2r; yi[0] = a0i + a2i;
                let t1r = a1r + a3i; let t1i = a1i - a3r;
                yr[1] = w1r * t1r - w1i * t1i; yi[1] = w1r * t1i + w1i * t1r;
                let t2r = a0r - a2r; let t2i = a0i - a2i;
                yr[2] = w2r * t2r - w2i * t2i; yi[2] = w2r * t2i + w2i * t2r;
                let t3r = a1r - a3i; let t3i = a1i + a3r;
                yr[3] = w3r * t3r - w3i * t3i; yi[3] = w3r * t3i + w3i * t3r;
            }
            std::mem::swap(&mut src_re, &mut dst_re);
            std::mem::swap(&mut src_im, &mut dst_im);
            in_buf = !in_buf;
        }
        let mut s = 4usize;
        while s * 4 <= n {
            let m = n / (s * 4);
            let q_stride = n / 4;
            let (q0r, rest) = src_re.split_at(q_stride);
            let (q1r, rest) = rest.split_at(q_stride);
            let (q2r, q3r) = rest.split_at(q_stride);
            let (q0i, rest) = src_im.split_at(q_stride);
            let (q1i, rest) = rest.split_at(q_stride);
            let (q2i, q3i) = rest.split_at(q_stride);
            if m == 1 {
                let (y0r, rest) = dst_re.split_at_mut(s);
                let (y1r, rest) = rest.split_at_mut(s);
                let (y2r, y3r) = rest.split_at_mut(s);
                let (y0i, rest) = dst_im.split_at_mut(s);
                let (y1i, rest) = rest.split_at_mut(s);
                let (y2i, y3i) = rest.split_at_mut(s);
                for j in 0..s {
                    let a0r = q0r[j] + q2r[j]; let a0i = q0i[j] + q2i[j];
                    let a1r = q0r[j] - q2r[j]; let a1i = q0i[j] - q2i[j];
                    let a2r = q1r[j] + q3r[j]; let a2i = q1i[j] + q3i[j];
                    let a3r = q1r[j] - q3r[j]; let a3i = q1i[j] - q3i[j];
                    y0r[j] = a0r + a2r; y0i[j] = a0i + a2i;
                    y1r[j] = a1r + a3i; y1i[j] = a1i - a3r;
                    y2r[j] = a0r - a2r; y2i[j] = a0i - a2i;
                    y3r[j] = a1r - a3i; y3i[j] = a1i + a3r;
                }
            } else {
                let tw_step = table_n / (m * 4);
                let mut k1 = 0usize;
                for (k, (out_r, out_i)) in dst_re.chunks_exact_mut(4 * s).zip(dst_im.chunks_exact_mut(4 * s)).enumerate() {
                    let off = k * s;
                    let x0r = &q0r[off..off + s]; let x1r = &q1r[off..off + s];
                    let x2r = &q2r[off..off + s]; let x3r = &q3r[off..off + s];
                    let x0i = &q0i[off..off + s]; let x1i = &q1i[off..off + s];
                    let x2i = &q2i[off..off + s]; let x3i = &q3i[off..off + s];
                    let (y0r, rest) = out_r.split_at_mut(s);
                    let (y1r, rest) = rest.split_at_mut(s);
                    let (y2r, y3r) = rest.split_at_mut(s);
                    let (y0i, rest) = out_i.split_at_mut(s);
                    let (y1i, rest) = rest.split_at_mut(s);
                    let (y2i, y3i) = rest.split_at_mut(s);
                    let w1r = cos_q[k1]; let w1i = -cos_q[q_tbl - k1]; k1 += tw_step;
                    let w2r = w1r * w1r - w1i * w1i; let w2i = 2.0 * w1r * w1i;
                    let w3r = w1r * w2r - w1i * w2i; let w3i = w1r * w2i + w1i * w2r;
                    for j in 0..s {
                        let a0r = x0r[j] + x2r[j]; let a0i = x0i[j] + x2i[j];
                        let a1r = x0r[j] - x2r[j]; let a1i = x0i[j] - x2i[j];
                        let a2r = x1r[j] + x3r[j]; let a2i = x1i[j] + x3i[j];
                        let a3r = x1r[j] - x3r[j]; let a3i = x1i[j] - x3i[j];
                        y0r[j] = a0r + a2r; y0i[j] = a0i + a2i;
                        let t1r = a1r + a3i; let t1i = a1i - a3r;
                        y1r[j] = w1r * t1r - w1i * t1i; y1i[j] = w1r * t1i + w1i * t1r;
                        let t2r = a0r - a2r; let t2i = a0i - a2i;
                        y2r[j] = w2r * t2r - w2i * t2i; y2i[j] = w2r * t2i + w2i * t2r;
                        let t3r = a1r - a3i; let t3i = a1i + a3r;
                        y3r[j] = w3r * t3r - w3i * t3i; y3i[j] = w3r * t3i + w3i * t3r;
                    }
                }
            }
            std::mem::swap(&mut src_re, &mut dst_re);
            std::mem::swap(&mut src_im, &mut dst_im);
            in_buf = !in_buf;
            s *= 4;
        }
        if s < n {
            let (x0r, x1r) = src_re.split_at(s);
            let (x0i, x1i) = src_im.split_at(s);
            let (y0r, y1r) = dst_re.split_at_mut(s);
            let (y0i, y1i) = dst_im.split_at_mut(s);
            for j in 0..s {
                y0r[j] = x0r[j] + x1r[j]; y0i[j] = x0i[j] + x1i[j];
                y1r[j] = x0r[j] - x1r[j]; y1i[j] = x0i[j] - x1i[j];
            }
            in_buf = !in_buf;
        }
        in_buf
    }

    pub fn sync_offset_by_envelope(
        reference: &LevelEnvelope, target: &LevelEnvelope, max_lag_us: Micros,
    ) -> Micros {
        if reference.rms.len() < 2 || target.rms.len() < 2 || reference.bucket_us <= 0 || target.bucket_us <= 0 {
            return 0;
        }
        let step_us = reference.bucket_us.min(target.bucket_us);
        let resample = |env: &LevelEnvelope| -> Vec<u16> {
            let total_us = duration_us(env);
            let count = ((total_us + step_us - 1) / step_us) as usize;
            let mut prefix = Vec::with_capacity(env.rms.len() + 1);
            prefix.push(0u64);
            let mut acc = 0u64;
            for &v in &env.rms { acc += v as u64; prefix.push(acc); }
            (0..count).map(|i| {
                let r = Range::new(i as Micros * step_us, (i as Micros + 1) * step_us);
                match bucket_bounds(env, r) {
                    Some((b0, b1)) => ((prefix[b1] - prefix[b0]) / (b1 - b0) as u64) as u16,
                    None => 0,
                }
            }).collect()
        };
        let ref_cow;
        let tgt_cow;
        let ref_rms: &[u16] = if reference.bucket_us == step_us { &reference.rms } else { ref_cow = resample(reference); &ref_cow };
        let tgt_rms: &[u16] = if target.bucket_us == step_us { &target.rms } else { tgt_cow = resample(target); &tgt_cow };
        if ref_rms.len() < 2 || tgt_rms.len() < 2 { return 0; }
        let min_overlap = (ref_rms.len().min(tgt_rms.len()) / 4).max(2);
        let max_lag_steps = ((max_lag_us.max(0) / step_us) as u64).min(ref_rms.len().max(tgt_rms.len()) as u64) as isize;
        let lag_lo = -(max_lag_steps.min((tgt_rms.len() - min_overlap) as isize));
        let lag_hi = max_lag_steps.min((ref_rms.len() - min_overlap) as isize);
        if lag_lo > lag_hi { return 0; }
        let ref_mean = ((ref_rms.iter().map(|&v| v as u64).sum::<u64>() * 4) / ref_rms.len() as u64) as i32;
        let tgt_mean = ((tgt_rms.iter().map(|&v| v as u64).sum::<u64>() * 4) / tgt_rms.len() as u64) as i32;
        let r_eff = ref_rms.len().min((tgt_rms.len() as isize + lag_hi) as usize);
        let t_eff = tgt_rms.len().min((ref_rms.len() as isize - lag_lo) as usize);
        let ref_c: Vec<i32> = ref_rms[..r_eff].iter().map(|&v| ((v as i32) << 2) - ref_mean).collect();
        let mut pr = Vec::with_capacity(r_eff + 1); pr.push(0u128);
        let mut acc_r = 0u128;
        pr.extend(ref_c.iter().map(|&c| { let c64 = c as i64; acc_r += (c64 * c64) as u128; acc_r }));
        let tgt_c: Vec<i32> = tgt_rms[..t_eff].iter().map(|&v| ((v as i32) << 2) - tgt_mean).collect();
        let mut pt = Vec::with_capacity(t_eff + 1); pt.push(0u128);
        let mut acc_t = 0u128;
        pt.extend(tgt_c.iter().map(|&c| { let c64 = c as i64; acc_t += (c64 * c64) as u128; acc_t }));
        if acc_r == 0 || acc_t == 0 { return 0; }
        let span = (lag_hi - lag_lo) as usize;
        let num_lags = span + 1;
        let is_better = |s: i128, l: isize, bs: i128, bl: isize| {
            s > bs || (s == bs && (l.abs() < bl.abs() || (l.abs() == bl.abs() && l < bl)))
        };
        let exact_score = |lag: isize| -> Option<i128> {
            let is = lag.max(0) as usize;
            let js = (-lag).max(0) as usize;
            let ov = (r_eff - is).min(t_eff - js);
            let denom = ((pr[is + ov] - pr[is]) * (pt[js + ov] - pt[js])).isqrt();
            if denom == 0 { return None; }
            let mut dot = 0i128;
            for (rc, tc) in ref_c[is..is + ov].chunks(65_536).zip(tgt_c[js..js + ov].chunks(65_536)) {
                let mut a = 0i64;
                for (&rv, &tv) in rc.iter().zip(tc.iter()) { a += rv as i64 * tv as i64; }
                dot += a as i128;
            }
            Some((dot * 1_000_000_000i128) / denom as i128)
        };
        if num_lags <= 4 || (num_lags as u128) * (r_eff.max(t_eff) as u128) <= 16_384 {
            let mut bl = 0isize;
            let mut bs = i128::MIN;
            for lag in lag_lo..=lag_hi {
                if let Some(sc) = exact_score(lag) {
                    if is_better(sc, lag, bs, bl) { bs = sc; bl = lag; }
                }
            }
            return bl as Micros * step_us;
        }
        let min_eff_b = (span * 2 + 1).max(8).next_power_of_two();
        let pref_b = (span * 4).clamp(16_384, 65_536).next_power_of_two();
        let single_b = (t_eff + span).max(8).next_power_of_two();
        let block_b = pref_b.max(min_eff_b).min(single_b);
        let step = block_b - span;
        let half_b = block_b / 2;
        let q = block_b / 4;
        let shift = (acc_r.ilog2() as i32 - acc_t.ilog2() as i32) / 2;
        let scale_b = f64::from_bits(((1023 + shift) as u64) << 52);
        let inv_scale = f64::from_bits(((1023 - shift) as u64) << 52);
        let cos_q = build_quarter_cos_orig(block_b);
        let mut buf_re = vec![0.0f64; block_b];
        let mut buf_im = vec![0.0f64; block_b];
        let mut tmp_re = vec![0.0f64; block_b];
        let mut tmp_im = vec![0.0f64; block_b];
        let mut acc_re = vec![0.0f64; half_b + 1];
        let mut acc_im = vec![0.0f64; half_b + 1];
        let mut num_blocks = 0usize;
        let mut p = 0usize;
        while p < t_eff {
            let ro = p as isize + lag_lo;
            if ro >= r_eff as isize { break; }
            num_blocks += 1;
            if ro >= 0 {
                let rs = ro as usize;
                let cl = (r_eff - rs).min(block_b);
                for (d, &s) in buf_re[..cl].iter_mut().zip(&ref_c[rs..rs + cl]) { *d = s as f64; }
                buf_re[cl..].fill(0.0);
            } else {
                let nz = (-ro) as usize;
                if nz < block_b {
                    buf_re[..nz].fill(0.0);
                    let cl = r_eff.min(block_b - nz);
                    for (d, &s) in buf_re[nz..nz + cl].iter_mut().zip(&ref_c[..cl]) { *d = s as f64; }
                    buf_re[nz + cl..].fill(0.0);
                } else { buf_re.fill(0.0); }
            }
            let tc = (t_eff - p).min(step);
            for (d, &s) in buf_im[..tc].iter_mut().zip(&tgt_c[p..p + tc]) { *d = s as f64 * scale_b; }
            buf_im[tc..].fill(0.0);
            let ib = fft_orig(&mut buf_re, &mut buf_im, &mut tmp_re, &mut tmp_im, &cos_q, block_b);
            let (zr, zi) = if ib { (&buf_re[..], &buf_im[..]) } else { (&tmp_re[..], &tmp_im[..]) };
            acc_re[0] += 4.0 * zr[0] * zi[0];
            acc_re[half_b] += 4.0 * zr[half_b] * zi[half_b];
            for ((((&r1, &x1), (&r2, &x2)), ar), ai) in zr[1..half_b].iter().zip(zi[1..half_b].iter())
                .zip(zr[half_b + 1..block_b].iter().rev().zip(zi[half_b + 1..block_b].iter().rev()))
                .zip(acc_re[1..half_b].iter_mut()).zip(acc_im[1..half_b].iter_mut())
            {
                let ar2 = r1 + r2; let ai2 = x1 - x2; let br2 = x1 + x2; let bi2 = r2 - r1;
                *ar += ar2 * br2 + ai2 * bi2;
                *ai += ai2 * br2 - ar2 * bi2;
            }
            p += step;
        }
        for k in 0..=q {
            let mk = half_b - k;
            let er = acc_re[k] + acc_re[mk]; let ei = acc_im[k] - acc_im[mk];
            let or = acc_re[k] - acc_re[mk]; let oi = acc_im[k] + acc_im[mk];
            let c = cos_q[k]; let s = cos_q[q - k];
            buf_re[k] = er - s * or - c * oi;
            buf_im[k] = -(ei + c * or - s * oi);
        }
        for k in (q + 1)..half_b {
            let mk = half_b - k;
            let er = acc_re[k] + acc_re[mk]; let ei = acc_im[k] - acc_im[mk];
            let or = acc_re[k] - acc_re[mk]; let oi = acc_im[k] + acc_im[mk];
            let c = -cos_q[mk]; let s = cos_q[k - q];
            buf_re[k] = er - s * or - c * oi;
            buf_im[k] = -(ei + c * or - s * oi);
        }
        let oib = fft_orig(&mut buf_re[..half_b], &mut buf_im[..half_b], &mut tmp_re[..half_b], &mut tmp_im[..half_b], &cos_q, block_b);
        let (or, oi) = if oib { (&buf_re[..half_b], &buf_im[..half_b]) } else { (&tmp_re[..half_b], &tmp_im[..half_b]) };
        let out_scale = inv_scale / (4.0 * block_b as f64);
        let energy_geom = (acc_r.isqrt() + 1).saturating_mul(acc_t.isqrt() + 1);
        let dot_err = (energy_geom / 100_000_000_000u128).saturating_mul((1 + num_blocks / 64) as u128).saturating_add(16);
        let dot_err_sc = dot_err.saturating_mul(1_000_000_000u128);
        let dot_err_f = (dot_err as f64) * (1.0 + 1e-12) + 2.0;
        let dot_at = |s: usize| if (s & 1) == 0 { or[s >> 1] * out_scale } else { -oi[s >> 1] * out_scale };
        let norms_at = |lag: isize| {
            let is = lag.max(0) as usize; let js = (-lag).max(0) as usize;
            let ov = (r_eff - is).min(t_eff - js);
            (pr[is + ov] - pr[is], pt[js + ov] - pt[js])
        };
        let score_iv = |s: usize, nr: u128, nt: u128| -> Option<(i128, i128)> {
            let d = (nr * nt).isqrt();
            if d == 0 { return None; }
            let v = dot_at(s);
            let da = if v >= 0.0 { (v + 0.5) as i128 } else { (v - 0.5) as i128 };
            let mid = (da * 1_000_000_000i128) / d as i128;
            let ep = if dot_err_sc < d { 1 } else { (dot_err_sc / d + 1) as i128 };
            Some(((mid - ep).max(-1_000_000_000), (mid + ep).min(1_000_000_000)))
        };
        let mut best_r2 = -2.0f64;
        let mut scout_s = None;
        for s in 0..=span {
            let (nr, nt) = norms_at(lag_lo + s as isize);
            if nr == 0 || nt == 0 { continue; }
            let d = dot_at(s);
            let sd2 = if d >= 0.0 { d * d } else { -(d * d) };
            let r2 = sd2 / ((nr as f64) * (nt as f64));
            if r2 > best_r2 { best_r2 = r2; scout_s = Some(s); }
        }
        let Some(s_init) = scout_s else { return 0; };
        let ilag = lag_lo + s_init as isize;
        let (inr, int) = norms_at(ilag);
        let Some((mut best_lo, init_hi)) = score_iv(s_init, inr, int) else { return 0; };
        let mut best_lag = ilag;
        let mut top1_hi = init_hi; let mut top1_lag = ilag; let mut top2_hi = i128::MIN;
        let sts = |f: i128| { let t = (f - 4) as f64 * 1e-9 * 0.999_999; t * t };
        let mut tsq = if best_lo > 4 { sts(best_lo) } else { 0.0 };
        for s in 0..=span {
            if s == s_init { continue; }
            let lag = lag_lo + s as isize;
            let (nr, nt) = norms_at(lag);
            if nr == 0 || nt == 0 { continue; }
            if best_lo > 4 {
                let du = dot_at(s) + dot_err_f;
                if du <= 0.0 { continue; }
                let prod = (nr as f64) * (nt as f64);
                if prod >= 1e14 && prod.is_finite() && du * du < tsq * prod { continue; }
            }
            let Some((lo, hi)) = score_iv(s, nr, nt) else { continue; };
            if is_better(lo, lag, best_lo, best_lag) {
                best_lo = lo; best_lag = lag;
                if best_lo > 4 { tsq = sts(best_lo); }
            }
            if hi > top1_hi { top2_hi = top1_hi; top1_hi = hi; top1_lag = lag; }
            else if hi > top2_hi { top2_hi = hi; }
        }
        let max_other = if best_lag == top1_lag { top2_hi } else { top1_hi };
        if best_lo > max_other { return best_lag as Micros * step_us; }
        let mut eb = exact_score(best_lag).unwrap_or(i128::MIN);
        let mut el = best_lag;
        if eb >= best_lo && eb > max_other { return el as Micros * step_us; }
        let etsq = if eb > 4 { sts(eb) } else { 0.0 };
        let mut cands = Vec::new();
        for s in 0..=span {
            let lag = lag_lo + s as isize;
            if lag == el { continue; }
            let (nr, nt) = norms_at(lag);
            if nr == 0 || nt == 0 { continue; }
            if eb > 4 {
                let du = dot_at(s) + dot_err_f;
                if du <= 0.0 { continue; }
                let prod = (nr as f64) * (nt as f64);
                if prod >= 1e14 && prod.is_finite() && du * du < etsq * prod { continue; }
            }
            let Some((_, hi)) = score_iv(s, nr, nt) else { continue; };
            if is_better(hi, lag, eb, el) { cands.push((hi, lag)); }
        }
        cands.sort_unstable_by(|&(ha, la), &(hb, lb)| hb.cmp(&ha).then_with(|| la.abs().cmp(&lb.abs())).then_with(|| la.cmp(&lb)));
        for (hi, lag) in cands {
            if !is_better(hi, lag, eb, el) { break; }
            if let Some(sc) = exact_score(lag) {
                if is_better(sc, lag, eb, el) { eb = sc; el = lag; }
            }
        }
        el as Micros * step_us
    }
}

// ============================================================================
// 1. Cross-Arch Exact Parity Tests vs Verbatim `origin/master` Baseline
// ============================================================================

#[test]
fn parity_envelope_mono_stereo_and_noise_floor_all_ratios() {
    let mut rng = XorShift64::new(0xA116_0001_2026);
    // Test integral (`r == 0`), fractional (`r > 0`, e.g. 44.1k @ 7ms, 48k @ 3333us), and
    // single-bucket / sub-sample (`q == 0`) ratios across mono and stereo.
    for &(sr, bus) in &[
        (16_000u32, 10_000i64),
        (48_000, 10_000),
        (44_100, 7_000),
        (44_100, 13_333),
        (48_000, 3_333),
        (8_000, 1_000_000),
        (16_000, 1), // sub-sample bucket (`q == 0`): 1 sample per bucket, no OOM!
    ] {
        for &n in &[0usize, 1, 2, 7, 159, 160, 161, 1023, 4097] {
            let mono: Vec<i16> = (0..n)
                .map(|i| if i % 83 == 0 { i16::MIN } else { rng.next_i16() })
                .collect();
            let got_m = LevelEnvelope::from_mono_i16(&mono, sr, bus);
            let want_m = baseline::from_mono_i16(&mono, sr, bus);
            assert_eq!(got_m, want_m, "mono mismatch sr={sr} bus={bus} n={n}");
            assert_eq!(
                got_m.noise_floor(),
                baseline::noise_floor(&want_m),
                "mono noise_floor mismatch sr={sr} bus={bus} n={n}"
            );

            let stereo: Vec<[i16; 2]> = (0..n)
                .map(|i| {
                    if i % 71 == 0 {
                        [i16::MIN, i16::MAX]
                    } else {
                        [rng.next_i16(), rng.next_i16()]
                    }
                })
                .collect();
            let got_s = LevelEnvelope::from_stereo_i16(&stereo, sr, bus);
            let want_s = baseline::from_stereo_i16(&stereo, sr, bus);
            assert_eq!(got_s, want_s, "stereo mismatch sr={sr} bus={bus} n={n}");
            assert_eq!(
                got_s.noise_floor(),
                baseline::noise_floor(&want_s),
                "stereo noise_floor mismatch sr={sr} bus={bus} n={n}"
            );
        }
    }
}

#[test]
fn parity_snap_cut_edges_including_long_silence_noisy_room_and_subframe() {
    // 1. Standard multi-cut + sub-frame + refusal parity across 24/29.97/30/60 fps.
    let mut rms = vec![3200u16; 3000];
    for c in 0..25 {
        let base = c * 110 + 15;
        for b in base..(base + 14) {
            rms[b] = 55 + ((b * 13) % 40) as u16;
        }
        for b in (base + 55)..(base + 70) {
            rms[b] = 45 + ((b * 17) % 35) as u16;
        }
    }
    rms[1234] = 35; // sub-frame 10ms quiet island
    let env = env_from_rms(rms, 10_000);
    let cuts: Vec<SourceCut> = (0..25)
        .map(|c| {
            let base = c * 110 + 15;
            SourceCut {
                media: 1,
                range: Range::new((base + 13) as Micros * 10_000, (base + 56) as Micros * 10_000),
            }
        })
        .collect();

    for &(fps_n, fps_d) in &[(24u32, 1u32), (30, 1), (30_000, 1_001), (60, 1)] {
        let got = snap_cut_edges(&env, fps_n, fps_d, &cuts, 150_000);
        let want = baseline::snap_cut_edges(&env, fps_n, fps_d, &cuts, 150_000);
        assert_eq!(got, want, "batch snap mismatch fps={fps_n}/{fps_d}");
        for (i, &c) in cuts.iter().enumerate() {
            assert_eq!(
                snap_cut_to_quiet_frames(&env, fps_n, fps_d, c, 150_000),
                Ok(want.as_ref().unwrap()[i]),
                "single snap mismatch cut={i} fps={fps_n}/{fps_d}"
            );
        }
    }

    // 2. Noisy-room long quiet run where an outside-window deeper valley beats an inside-window
    //    high-RMS frame (`best_cost >= 500_000` — tests exactness of our out-of-window bound!).
    let mut noisy_rms = vec![3500u16; 2000];
    // Long quiet run from 0..1000 (10 seconds!):
    //   - `noise_floor` = 450 -> `quiet_threshold` = 900.
    //   - Around window `500..530`: rms = 880 (inside window, `cost = 880_000`).
    //   - Outside window at `450..460`: rms = 120 (`cost = 500_000 + 120_000 + ~500 < 880_000`!).
    for b in 0..1000 {
        noisy_rms[b] = 880;
    }
    for b in 450..460 {
        noisy_rms[b] = 120;
    }
    for b in 0..45 {
        noisy_rms[b] = 450; // anchors 50th-quietest floor around 450
    }
    for b in 1500..1600 {
        noisy_rms[b] = 450;
    }
    let noisy_env = env_from_rms(noisy_rms, 10_000);
    let cut_noisy = SourceCut {
        media: 2,
        range: Range::new(5_150_000, 15_500_000),
    };
    let got_n = snap_cut_edges(&noisy_env, 30, 1, &[cut_noisy], 100_000);
    let want_n = baseline::snap_cut_edges(&noisy_env, 30, 1, &[cut_noisy], 100_000);
    assert_eq!(got_n, want_n, "noisy-room outside-window deeper valley mismatch");
}

#[test]
fn parity_ctc_align_words_i32_fast_path_and_i64_long_path() {
    let mut rng = XorShift64::new(0xC7C7_0001_9999);

    // 1. `word_ctc_labels` parity across ASCII, Unicode apostrophes, tags, punctuation.
    for sample in [
        "", " ", "[music]", "<laugh>", "don't", "can\u{2019}t!", "'quoted'", "a'b'c",
        "HELLO-WORLD!", "12345", "a\u{2019}b\u{2019}", "'''a'''", "caf\u{00e9}",
    ] {
        assert_eq!(
            word_ctc_labels(sample),
            baseline::word_ctc_labels(sample),
            "word_ctc_labels mismatch for {sample:?}"
        );
    }

    // 2. Standard `i32` path (`t_len <= 8_191`) with repeated letters, tags, extreme `i16::MIN/MAX`.
    let vocab = [
        "hello", "world", "don't", "[music]", "better", "letter", "can\u{2019}t",
        "soon", "noon", "<cough>", "a", "zz",
    ];
    let words: Vec<Word> = (0..36)
        .map(|i| Word {
            text: vocab[i % vocab.len()].into(),
            source: Range::new(i as Micros * 200_000, i as Micros * 200_000 + 180_000),
        })
        .collect();
    let mut probs_small = vec![[-300i16; 32]; 420];
    for frame in &mut probs_small {
        for c in 0..32 {
            frame[c] = -((rng.next_u16() % 500) as i16);
        }
        frame[CTC_BLANK] = -((rng.next_u16() % 40) as i16);
    }
    let env = env_from_rms(gen_speech_rms(900, 0xE777), 10_000);
    assert_eq!(
        ctc_align_words(&probs_small, DEFAULT_CTC_FRAME_US, 3, &words, Some(&env)),
        baseline::ctc_align_words(&probs_small, DEFAULT_CTC_FRAME_US, 3, &words, Some(&env)),
        "ctc i32 path parity mismatch"
    );

    // Extreme `i16::MIN` / `i16::MAX` logits (tests no overflow in `i32` DP!).
    let mut probs_extreme = vec![[i16::MIN; 32]; 60];
    for (t, frame) in probs_extreme.iter_mut().enumerate() {
        frame[CTC_BLANK] = if t % 3 == 0 { i16::MAX } else { -1000 };
        frame[5 + (t % 27)] = if t % 2 == 0 { i16::MAX } else { i16::MIN + 1 };
    }
    let short_words = &words[..4];
    assert_eq!(
        ctc_align_words(&probs_extreme, DEFAULT_CTC_FRAME_US, 4, short_words, None),
        baseline::ctc_align_words(&probs_extreme, DEFAULT_CTC_FRAME_US, 4, short_words, None),
        "ctc extreme i16::MIN/MAX parity mismatch"
    );

    // 3. Long `i64` fallback path (`t_len = 8_220 > 8_191`) — fast because `words` is small!
    let long_words = vec![
        Word { text: "start".into(), source: Range::new(0, 500_000) },
        Word { text: "middle".into(), source: Range::new(80_000_000, 81_000_000) },
        Word { text: "end".into(), source: Range::new(160_000_000, 164_000_000) },
    ];
    let mut probs_long = vec![[-120i16; 32]; 8_220];
    for frame in &mut probs_long {
        frame[CTC_BLANK] = -5;
    }
    for (idx, &cls) in word_ctc_labels("start").unwrap().iter().enumerate() {
        probs_long[100 + idx * 2][cls] = 10;
    }
    probs_long[150][CTC_SEP] = 10;
    for (idx, &cls) in word_ctc_labels("middle").unwrap().iter().enumerate() {
        probs_long[4_100 + idx * 2][cls] = 10;
    }
    probs_long[4_200][CTC_SEP] = 10;
    for (idx, &cls) in word_ctc_labels("end").unwrap().iter().enumerate() {
        probs_long[8_100 + idx * 2][cls] = 10;
    }
    assert_eq!(
        ctc_align_words(&probs_long, DEFAULT_CTC_FRAME_US, 9, &long_words, None),
        baseline::ctc_align_words(&probs_long, DEFAULT_CTC_FRAME_US, 9, &long_words, None),
        "ctc i64 long path parity mismatch"
    );
}

#[test]
fn parity_holes_and_acoustic_hesitations_and_sync() {
    let sr = 16_000u32;
    let mut pcm = vec![0i16; sr as usize * 8];
    let mut rng = XorShift64::new(0x5A11_7777);
    for s in &mut pcm {
        *s = ((rng.next_range(91) as i32) - 45) as i16;
    }
    // Word 1: 200ms..600ms
    synth_triangle_tone(&mut pcm[3_200..9_600], sr, 190, 5000);
    // Steady voiced hesitation 1: 1000ms..1350ms (350ms)
    synth_triangle_tone(&mut pcm[16_000..21_600], sr, 130, 2600);
    // Unvoiced hiss: 1800ms..2100ms
    synth_triangle_tone(&mut pcm[28_800..33_600], sr, 3600, 2500);
    // Modulated speech hole: 2500ms..3200ms
    for (k, amp) in [6200, 400, 6400, 350, 6000, 400, 5800].into_iter().enumerate() {
        let s0 = 40_000 + k * 1_600;
        synth_triangle_tone(&mut pcm[s0..s0 + 1_600], sr, 175, amp);
    }
    // Word 2: 4000ms..4500ms
    synth_triangle_tone(&mut pcm[64_000..72_000], sr, 200, 5200);
    // Steady voiced hesitation 2: 5500ms..5900ms
    synth_triangle_tone(&mut pcm[88_000..94_400], sr, 145, 2900);

    let tr = Transcript {
        media: 11,
        words: vec![
            Word { text: "alpha".into(), source: Range::new(200_000, 600_000) },
            Word { text: "beta".into(), source: Range::new(4_000_000, 4_500_000) },
        ],
    };

    let env = LevelEnvelope::from_mono_i16(&pcm, sr, 10_000);
    assert_eq!(
        find_unexplained_speech_holes(&tr, &env, 8_000_000, 300_000),
        baseline::find_unexplained_speech_holes(&tr, &env, 8_000_000, 300_000),
        "speech holes parity mismatch"
    );
    assert_eq!(
        detect_acoustic_hesitations(&pcm, sr, &tr),
        baseline::detect_acoustic_hesitations(&pcm, sr, &tr),
        "hesitations parity mismatch"
    );

    // Multi-clip waveform sync parity vs verbatim `origin/master` FFT baseline.
    for &(n_r, n_t, true_lag, max_lag, bus_r, bus_t) in &[
        (2_400usize, 2_400usize, 187isize, 500isize, 10_000i64, 10_000i64),
        (2_400, 2_400, -231, 500, 10_000, 10_000),
        (3_600, 1_800, 912, 1_500, 10_000, 10_000),
        (2_000, 2_000, 140, 400, 10_000, 20_000),
        (12_000, 12_000, -419, 1_200, 10_000, 10_000),
    ] {
        let r = gen_speech_rms(n_r, 0x51C0 + n_r as u64 + true_lag.unsigned_abs() as u64);
        let t_raw = derive_shifted_target(&r, n_t, true_lag, 9, 10, 240, 0x51C9 + n_t as u64);
        let t = if bus_t == bus_r {
            t_raw
        } else {
            t_raw.chunks(2).map(|c| (c.iter().map(|&v| v as u32).sum::<u32>() / c.len() as u32) as u16).collect()
        };
        let env_r = env_from_rms(r, bus_r);
        let env_t = env_from_rms(t, bus_t);
        let max_lag_us = max_lag as Micros * bus_r;
        assert_eq!(
            sync_offset_by_envelope(&env_r, &env_t, max_lag_us),
            baseline::sync_offset_by_envelope(&env_r, &env_t, max_lag_us),
            "sync_offset parity mismatch n_r={n_r} n_t={n_t} lag={true_lag}"
        );
    }
}

// ============================================================================
// 2. Adversarial & Latent Edge-Case Tests
// ============================================================================

#[test]
fn edge_cases_empty_zero_sr_overflow_and_extremes() {
    // 1. Empty / zero sample rate / non-positive bucket_us / huge bucket_us.
    assert!(LevelEnvelope::from_mono_i16(&[], 16_000, 10_000).rms.is_empty());
    assert!(LevelEnvelope::from_mono_i16(&[100, -200], 0, 10_000).rms.is_empty());
    assert!(LevelEnvelope::from_mono_i16(&[100, -200], 16_000, 0).rms.is_empty());
    assert!(LevelEnvelope::from_mono_i16(&[100, -200], 16_000, -50).rms.is_empty());
    assert!(LevelEnvelope::from_stereo_i16(&[], 48_000, 10_000).rms.is_empty());
    assert!(LevelEnvelope::from_stereo_i16(&[[100, -200]], 0, 10_000).rms.is_empty());

    // Single-sample buffer & `i16::MIN` & huge `bucket_us = i64::MAX`.
    let single = LevelEnvelope::from_mono_i16(&[i16::MIN], 16_000, 10_000);
    assert_eq!(single.rms, vec![32768]);
    assert_eq!(single.peak, vec![32768]);
    let huge_bus = LevelEnvelope::from_mono_i16(&[i16::MIN, i16::MIN], 48_000, i64::MAX);
    assert_eq!(huge_bus.rms, vec![32768]);
    assert_eq!(huge_bus.peak, vec![32768]);

    // Sub-sample `bucket_us = 1` with 16k samples MUST NOT over-allocate 62.5x!
    let sub = LevelEnvelope::from_mono_i16(&vec![1234i16; 16_000], 16_000, 1);
    assert_eq!(sub.rms.len(), 16_000);
    assert!(sub.rms.capacity() <= 32_768);

    // `range.end = i64::MAX` MUST NOT overflow `bucket_bounds`.
    let env = env_from_rms(vec![50, 500, 2000], 10_000);
    assert_eq!(env.max_peak_in(Range::new(0, i64::MAX)), 2000);
    assert_eq!(env.mean_rms_in(Range::new(0, i64::MAX)), 850);
    assert_eq!(env.max_peak_in(Range::new(-100, -50)), 0);

    // `snap_cut_to_quiet_frames` with `max_search_us = i64::MAX`, negative search, zero fps.
    let mut rms = vec![50u16; 200];
    for b in 60..140 { rms[b] = 3000; }
    let snap_env = env_from_rms(rms, 10_000);
    let cut = SourceCut { media: 1, range: Range::new(600_000, 1_400_000) };
    let (snapped_max, _) = snap_cut_to_quiet_frames(&snap_env, 0, 0, cut, i64::MAX)
        .expect("max_search_us=i64::MAX and fps=0/0 must not overflow or panic");
    assert!(snapped_max.range.start < snapped_max.range.end);
    let (snapped_neg, _) = snap_cut_to_quiet_frames(&snap_env, 30, 1, cut, -50_000)
        .expect("negative max_search_us clamps to 0");
    assert!(snapped_neg.range.start < snapped_neg.range.end);

    // `ctc_align_words` degenerate inputs.
    assert!(ctc_align_words(&[], DEFAULT_CTC_FRAME_US, 1, &[], None).words.is_empty());
    let w = [Word { text: "ok".into(), source: Range::new(0, 100_000) }];
    assert_eq!(ctc_align_words(&[[0; 32]; 10], 0, 1, &w, None).words, w);
    assert_eq!(ctc_align_words(&[[0; 32]; 10], -100, 1, &w, None).words, w);

    // `find_unexplained_speech_holes` & `detect_acoustic_hesitations` degenerate inputs.
    let empty_tr = Transcript { media: 1, words: Vec::new() };
    assert!(find_unexplained_speech_holes(&empty_tr, &env, 0, 0).is_empty());
    assert!(find_unexplained_speech_holes(&empty_tr, &env, -100, 0).is_empty());
    assert!(detect_acoustic_hesitations(&[], 16_000, &empty_tr).is_empty());
    assert!(detect_acoustic_hesitations(&[500; 16_000], 0, &empty_tr).is_empty());

    // `sync_offset_by_envelope` degenerate & huge lag inputs.
    let tiny = env_from_rms(vec![100], 10_000);
    assert_eq!(sync_offset_by_envelope(&tiny, &env, 100_000), 0);
    assert_eq!(sync_offset_by_envelope(&env, &env, -50_000), 0);
    assert_eq!(sync_offset_by_envelope(&env, &env, i64::MAX), 0);
}

// ============================================================================
// 3. Paired `--release` Wall-Clock Microbenchmarks (Median of Trials, No Brittle Asserts)
// ============================================================================

#[test]
fn bench_align_paired_release_speedups() {
    let trials: usize = if cfg!(debug_assertions) { 1 } else { 9 };
    let mut rng = XorShift64::new(0xA116_BE4C_2026_0001);

    let mut report_rows: Vec<(String, f64, f64)> = Vec::new();

    // 1. `LevelEnvelope::from_mono_i16` (5 min @ 16 kHz = 4.8M samples -> 30k buckets)
    {
        let n = if cfg!(debug_assertions) { 16_000 * 2 } else { 16_000 * 300 };
        let pcm: Vec<i16> = (0..n).map(|_| rng.next_i16() / 2).collect();
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::from_mono_i16(black_box(&pcm), 16_000, 10_000);
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = LevelEnvelope::from_mono_i16(black_box(&pcm), 16_000, 10_000);
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("from_mono_i16 (5min 16kHz)".into(), median_us(tb), median_us(to)));
    }

    // 2. `LevelEnvelope::from_stereo_i16` (2 min @ 48 kHz = 5.76M stereo frames -> 12k buckets)
    {
        let n = if cfg!(debug_assertions) { 48_000 } else { 48_000 * 120 };
        let pcm: Vec<[i16; 2]> = (0..n).map(|_| [rng.next_i16() / 2, rng.next_i16() / 2]).collect();
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::from_stereo_i16(black_box(&pcm), 48_000, 10_000);
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = LevelEnvelope::from_stereo_i16(black_box(&pcm), 48_000, 10_000);
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("from_stereo_i16 (2min 48kHz)".into(), median_us(tb), median_us(to)));
    }

    // 3. `LevelEnvelope::noise_floor` (1 hour @ 10 ms = 360k buckets)
    {
        let n = if cfg!(debug_assertions) { 4_000 } else { 360_000 };
        let env = env_from_rms(gen_speech_rms(n, 0xF100_0001), 10_000);
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = black_box(baseline::noise_floor(black_box(&env)));
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = black_box(black_box(&env).noise_floor());
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("noise_floor (1hr 360k bkt)".into(), median_us(tb), median_us(to)));
    }

    // 4. `snap_cut_edges` (200 cuts on 60k buckets + long-silence 10-min run stress)
    {
        let n_bkt = if cfg!(debug_assertions) { 3_000 } else { 60_000 };
        let n_cuts = if cfg!(debug_assertions) { 10 } else { 200 };
        let mut rms = vec![3000u16; n_bkt];
        let mut cuts = Vec::with_capacity(n_cuts);
        for c in 0..n_cuts {
            let base = c * 250 + 50;
            for b in base..(base + 15) { rms[b] = 60; }
            for b in (base + 80)..(base + 95) { rms[b] = 60; }
            cuts.push(SourceCut {
                media: 1,
                range: Range::new((base + 14) as Micros * 10_000, (base + 81) as Micros * 10_000),
            });
        }
        let env = env_from_rms(rms, 10_000);
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::snap_cut_edges(black_box(&env), 30, 1, black_box(&cuts), 150_000).unwrap();
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = snap_cut_edges(black_box(&env), 30, 1, black_box(&cuts), 150_000).unwrap();
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("snap_cut_edges (200/60k)".into(), median_us(tb), median_us(to)));

        // Long-silence adversarial case: 10-min silent intro + 10-min silent outro around 10 cuts.
        let s_bkt = if cfg!(debug_assertions) { 2_000 } else { 120_000 };
        let mut s_rms = vec![50u16; s_bkt];
        let mid = s_bkt / 2;
        for b in (mid - 40)..(mid + 40) { s_rms[b] = 3200; }
        let s_env = env_from_rms(s_rms, 10_000);
        let s_cuts = vec![
            SourceCut {
                media: 1,
                range: Range::new((mid - 40) as Micros * 10_000, (mid + 40) as Micros * 10_000),
            };
            10
        ];
        let mut tb2 = Vec::with_capacity(trials);
        let mut to2 = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::snap_cut_edges(black_box(&s_env), 30, 1, black_box(&s_cuts), 150_000).unwrap();
            tb2.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = snap_cut_edges(black_box(&s_env), 30, 1, black_box(&s_cuts), 150_000).unwrap();
            to2.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("snap_cut_edges (long silence)".into(), median_us(tb2), median_us(to2)));
    }

    // 5. `ctc_align_words` (800x90w & 2400x250w)
    for &(label, t_len, n_words) in &[
        ("ctc_align_words (800f x 90w)", if cfg!(debug_assertions) { 180usize } else { 800usize }, if cfg!(debug_assertions) { 18usize } else { 90usize }),
        ("ctc_align_words (2400f x 250w)", if cfg!(debug_assertions) { 240usize } else { 2400usize }, if cfg!(debug_assertions) { 24usize } else { 250usize }),
    ] {
        let vocab = ["hello", "world", "audio", "video", "splice", "frame", "quiet", "better"];
        let words: Vec<Word> = (0..n_words)
            .map(|i| Word {
                text: vocab[i % vocab.len()].into(),
                source: Range::new(i as Micros * 180_000, i as Micros * 180_000 + 160_000),
            })
            .collect();
        let mut probs = vec![[-100i16; 32]; t_len];
        for frame in &mut probs {
            for c in 0..32 { frame[c] = -((rng.next_u16() % 300) as i16); }
            frame[CTC_BLANK] = -((rng.next_u16() % 30) as i16);
        }
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::ctc_align_words(black_box(&probs), DEFAULT_CTC_FRAME_US, 1, black_box(&words), None);
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = ctc_align_words(black_box(&probs), DEFAULT_CTC_FRAME_US, 1, black_box(&words), None);
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push((label.into(), median_us(tb), median_us(to)));
    }

    // 6. `detect_acoustic_hesitations` (2 min @ 16 kHz = 1.92M samples)
    {
        let secs = if cfg!(debug_assertions) { 4usize } else { 120usize };
        let sr = 16_000u32;
        let mut pcm = vec![0i16; sr as usize * secs];
        for s in &mut pcm { *s = ((rng.next_range(81) as i32) - 40) as i16; }
        let mut words = Vec::new();
        for s in (0..secs).step_by(4) {
            let w0 = s * sr as usize + 1_600;
            synth_triangle_tone(&mut pcm[w0..w0 + 6_400], sr, 185, 4800);
            words.push(Word {
                text: "word".into(),
                source: Range::new((s as Micros) * SECOND + 100_000, (s as Micros) * SECOND + 500_000),
            });
            if s + 2 < secs {
                let u0 = (s + 1) * sr as usize + 3_200;
                synth_triangle_tone(&mut pcm[u0..u0 + 4_800], sr, 135, 2500);
                let h0 = (s + 2) * sr as usize + 3_200;
                synth_triangle_tone(&mut pcm[h0..h0 + 4_800], sr, 3500, 2600);
            }
        }
        let tr = Transcript { media: 1, words };
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::detect_acoustic_hesitations(black_box(&pcm), sr, black_box(&tr));
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = detect_acoustic_hesitations(black_box(&pcm), sr, black_box(&tr));
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b);
        }
        report_rows.push(("detect_hesitations (2min 16kHz)".into(), median_us(tb), median_us(to)));
    }

    // 7. `sync_offset_by_envelope` vs verbatim `origin/master` Stockham FFT baseline
    let sync_cases: &[(&str, usize, isize, isize)] = if cfg!(debug_assertions) {
        &[("sync_offset (debug 2k ±200)", 2_000, 200, 73)]
    } else {
        &[
            ("sync_offset 5min ±10s", 30_000, 1_000, 427),
            ("sync_offset 5min ±30s", 30_000, 3_000, -1_283),
            ("sync_offset 5min ±60s", 30_000, 6_000, 4_119),
            ("sync_offset 15min ±10s", 90_000, 1_000, 613),
            ("sync_offset 15min ±30s", 90_000, 3_000, -1_977),
            ("sync_offset 15min ±60s", 90_000, 6_000, 4_871),
        ]
    };
    for &(label, n, max_lag, planted) in sync_cases {
        let r = gen_speech_rms(n, 0x5011_0000 + n as u64);
        let t = derive_shifted_target(&r, n, planted, 11, 10, 280, 0x5011_9999 + n as u64);
        let env_r = env_from_rms(r, 10_000);
        let env_t = env_from_rms(t, 10_000);
        let max_lag_us = max_lag as Micros * 10_000;
        let mut tb = Vec::with_capacity(trials);
        let mut to = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let b = baseline::sync_offset_by_envelope(black_box(&env_r), black_box(&env_t), max_lag_us);
            tb.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            let o = sync_offset_by_envelope(black_box(&env_r), black_box(&env_t), max_lag_us);
            to.push(t1.elapsed().as_secs_f64() * 1e6);
            assert_eq!(o, b, "sync_offset mismatch on {label}");
            assert_eq!(o, planted as Micros * 10_000);
        }
        report_rows.push((label.into(), median_us(tb), median_us(to)));
    }

    eprintln!("\n=== sex-splice::align Wave 13 Paired Benchmarks (median of {trials}) ===");
    for (name, base_us, opt_us) in report_rows {
        let speedup = base_us / opt_us.max(1e-6);
        eprintln!("  {name:<34} {base_us:>9.2} us -> {opt_us:>9.2} us  ({speedup:.2}x)");
    }
}
