// SPDX-License-Identifier: GPL-3.0-only
//! Acoustic alignment, adaptive room-tone valley snapping, Viterbi CTC word timing,
//! skipped-speech hole detection, acoustic hesitation (`"uhm"`) detection, and
//! cross-correlation waveform sync.
//!
//! Adapted from Scarlet's `ctcAlign.ts`, `dialogue-join.ts`, `gap-sound.ts`,
//! `transcriptHoles.ts`, and `uhm.ts` (MIT) and Rook's `MulticamSyncMethod::Waveform`
//! / `SyncAudio` (GPL-3.0), implemented in deterministic `#![no_std]` integer arithmetic.

use crate::transcript::{SourceCut, Transcript, Word};
use crate::{Micros, Range, SECOND};
use alloc::vec;
use alloc::vec::Vec;

/// Minimum noise floor on the `0..=32768` `i16` scale so pure digital silence never
/// collapses adaptive thresholds to zero.
const MIN_NOISE_FLOOR: u16 = 32;

/// Minimum contiguous duration above [`LevelEnvelope::speech_threshold`] inside a
/// transcript gap to report an unexplained speech hole (`120 ms`).
const MIN_HOLE_SPEECH_US: Micros = 120_000;

/// Minimum duration of a voiced acoustic hesitation filler (`120 ms`).
const MIN_HESITATION_US: Micros = 120_000;

/// Maximum duration of a voiced acoustic hesitation filler (`1_200 ms`).
const MAX_HESITATION_US: Micros = 1_200_000;

/// Analysis bucket width (`10 ms`) used when scanning raw PCM for `"uh"` / `"umm"` fillers.
const HESITATION_BUCKET_US: Micros = 10_000;

// ============================================================================
// 1. Audio Level Envelope & Adaptive Room-Tone Floor
// ============================================================================

/// Bucketed RMS and peak amplitude envelope on the `0..=32768` signed-16-bit PCM scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelEnvelope {
    pub bucket_us: Micros,
    pub rms: Vec<u16>,
    pub peak: Vec<u16>,
}

/// Auto-vectorizable integer RMS and peak over a non-empty `i16` PCM slice.
#[inline]
fn slice_rms_and_peak(slice: &[i16]) -> (u16, u16) {
    let count = slice.len();
    if count <= (1usize << 32) {
        let mut max_a: u16 = 0;
        for &s in slice {
            max_a = max_a.max(s.unsigned_abs());
        }
        let mut sum_sq: u64 = 0;
        for &s in slice {
            let x = s as i32;
            sum_sq += (x * x) as u32 as u64;
        }
        // `sum_sq / count <= 32768^2 = 2^30 < u32::MAX`, so `u32::isqrt` is exact and 2x faster.
        (((sum_sq / count as u64) as u32).isqrt() as u16, max_a)
    } else {
        let mut sum_sq: u128 = 0;
        let mut max_a: u16 = 0;
        for &s in slice {
            let a = s.unsigned_abs();
            max_a = max_a.max(a);
            let au = a as u128;
            sum_sq += au * au;
        }
        (((sum_sq / count as u128) as u32).isqrt() as u16, max_a)
    }
}

/// Auto-vectorizable integer RMS (without peak) over a non-empty `i16` PCM slice.
#[inline]
fn slice_rms_only(slice: &[i16]) -> u16 {
    let count = slice.len();
    if count <= (1usize << 32) {
        let mut sum_sq: u64 = 0;
        for &s in slice {
            let x = s as i32;
            sum_sq += (x * x) as u32 as u64;
        }
        ((sum_sq / count as u64) as u32).isqrt() as u16
    } else {
        let mut sum_sq: u128 = 0;
        for &s in slice {
            let au = s.unsigned_abs() as u128;
            sum_sq += au * au;
        }
        ((sum_sq / count as u128) as u32).isqrt() as u16
    }
}

/// Exact zero-division bucket partitioner shared by mono, mono-RMS-only, and stereo
/// envelope builders (`r == 0` constant-stride `chunks_exact`, `q == 0` 1-sample buckets,
/// and exact Bresenham stepping for non-integral ratios).
#[inline(always)]
fn for_each_pcm_bucket<T>(
    pcm: &[T],
    sample_rate: u32,
    safe_bucket: Micros,
    mut on_bucket: impl FnMut(&[T]),
) {
    let sr = sample_rate as u128;
    let bus = safe_bucket as u128;
    let sec = SECOND as u128;
    let step_num = bus * sr;

    if step_num >= (pcm.len() as u128) * sec {
        on_bucket(pcm);
        return;
    }

    let q = step_num / sec;
    let r = step_num % sec;

    if q == 0 {
        for i in 0..pcm.len() {
            on_bucket(&pcm[i..i + 1]);
        }
        return;
    }

    let q_usize = q as usize;
    if r == 0 {
        let mut chunks = pcm.chunks_exact(q_usize);
        for slice in chunks.by_ref() {
            on_bucket(slice);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            on_bucket(rem);
        }
    } else {
        let mut start = 0usize;
        let mut pos = 0usize;
        let mut rem: u128 = 0;
        while start < pcm.len() {
            pos = pos.saturating_add(q_usize);
            rem += r;
            if rem >= sec {
                pos = pos.saturating_add(1);
                rem -= sec;
            }
            let end = pos.min(pcm.len());
            on_bucket(&pcm[start..end]);
            start = end;
        }
    }
}

/// Safe pre-allocation estimate for bucket count, strictly bounded by `pcm_len`.
#[inline]
fn estimate_bucket_count(pcm_len: usize, sample_rate: u32, safe_bucket: Micros) -> usize {
    let step_num = (safe_bucket as u128) * (sample_rate as u128);
    if step_num == 0 {
        return 0;
    }
    (((pcm_len as u128 * SECOND as u128) / step_num) + 1).min(pcm_len as u128) as usize
}

impl LevelEnvelope {
    /// Builds a deterministic integer RMS and peak envelope from mono 16-bit PCM.
    pub fn from_mono_i16(pcm: &[i16], sample_rate: u32, bucket_us: Micros) -> Self {
        let safe_bucket = bucket_us.max(1);
        if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
            return Self {
                bucket_us: safe_bucket,
                rms: Vec::new(),
                peak: Vec::new(),
            };
        }

        let est = estimate_bucket_count(pcm.len(), sample_rate, safe_bucket);
        let mut rms = Vec::with_capacity(est);
        let mut peak = Vec::with_capacity(est);
        for_each_pcm_bucket(pcm, sample_rate, safe_bucket, |slice| {
            let (br, bp) = slice_rms_and_peak(slice);
            rms.push(br);
            peak.push(bp);
        });

        Self {
            bucket_us: safe_bucket,
            rms,
            peak,
        }
    }

    /// Internal helper building an RMS-only `LevelEnvelope` (`peak` left empty) for
    /// detectors such as [`detect_acoustic_hesitations`] that never inspect `peak`.
    fn from_mono_i16_rms_only(pcm: &[i16], sample_rate: u32, bucket_us: Micros) -> Self {
        let safe_bucket = bucket_us.max(1);
        if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
            return Self {
                bucket_us: safe_bucket,
                rms: Vec::new(),
                peak: Vec::new(),
            };
        }

        let est = estimate_bucket_count(pcm.len(), sample_rate, safe_bucket);
        let mut rms = Vec::with_capacity(est);
        for_each_pcm_bucket(pcm, sample_rate, safe_bucket, |slice| {
            rms.push(slice_rms_only(slice));
        });

        Self {
            bucket_us: safe_bucket,
            rms,
            peak: Vec::new(),
        }
    }

    /// Builds a deterministic integer RMS and peak envelope from stereo 16-bit PCM.
    ///
    /// Stereo RMS is computed over combined channel power `((L^2 + R^2) / 2)`, while
    /// peak tracks the maximum absolute sample across both channels.
    pub fn from_stereo_i16(pcm: &[[i16; 2]], sample_rate: u32, bucket_us: Micros) -> Self {
        let safe_bucket = bucket_us.max(1);
        if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
            return Self {
                bucket_us: safe_bucket,
                rms: Vec::new(),
                peak: Vec::new(),
            };
        }

        let est = estimate_bucket_count(pcm.len(), sample_rate, safe_bucket);
        let mut rms = Vec::with_capacity(est);
        let mut peak = Vec::with_capacity(est);
        for_each_pcm_bucket(pcm, sample_rate, safe_bucket, |slice| {
            let (br, bp) = slice_rms_and_peak(slice.as_flattened());
            rms.push(br);
            peak.push(bp);
        });

        Self {
            bucket_us: safe_bucket,
            rms,
            peak,
        }
    }

    /// Adaptive room-tone noise floor adapted from Scarlet's `gap-sound.ts`:
    /// selects the quietest 20th-percentile bucket capped at the 50th-quietest bucket
    /// (index `49`), clamped to at least `32`, using a zero-allocation `O(N)` 50-element
    /// stack max-heap with 16-wide SIMD chunk-min skipping.
    pub fn noise_floor(&self) -> u16 {
        let len = self.rms.len();
        if len == 0 {
            return MIN_NOISE_FLOOR;
        }
        let idx = (len / 5).min(49).min(len - 1);
        let k = idx + 1;
        if k == 1 {
            return self.rms.iter().copied().min().unwrap_or(0).max(MIN_NOISE_FLOOR);
        }

        #[inline(always)]
        fn sift_down(heap: &mut [u16; 50], len: usize, mut i: usize) {
            let val = heap[i];
            loop {
                let left = i * 2 + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let largest = if right < len && heap[right] > heap[left] {
                    right
                } else {
                    left
                };
                if heap[largest] <= val {
                    break;
                }
                heap[i] = heap[largest];
                i = largest;
            }
            heap[i] = val;
        }

        let mut heap = [0u16; 50];
        heap[..k].copy_from_slice(&self.rms[..k]);
        for p in (0..k / 2).rev() {
            sift_down(&mut heap, k, p);
        }

        let mut top = heap[0];
        let mut chunks = self.rms[k..].chunks_exact(16);
        for chunk in chunks.by_ref() {
            // Auto-vectorizes to NEON/AVX2 `umin`; skips scalar heap work on ~95%+ of chunks.
            let mut cmin = u16::MAX;
            for &v in chunk {
                cmin = cmin.min(v);
            }
            if cmin < top {
                for &v in chunk {
                    if v < top {
                        heap[0] = v;
                        sift_down(&mut heap, k, 0);
                        top = heap[0];
                    }
                }
            }
        }
        for &v in chunks.remainder() {
            if v < top {
                heap[0] = v;
                sift_down(&mut heap, k, 0);
                top = heap[0];
            }
        }
        top.max(MIN_NOISE_FLOOR)
    }

    /// Adaptive RMS threshold above which buckets are treated as active speech.
    pub fn speech_threshold(&self) -> u16 {
        (self.noise_floor() as u32 * 4).clamp(400, 16_000) as u16
    }

    /// Maximum peak sample amplitude overlapping `range`.
    pub fn max_peak_in(&self, range: Range) -> u16 {
        let Some((b0, b1)) = self.bucket_bounds(range) else {
            return 0;
        };
        self.peak[b0..b1].iter().copied().max().unwrap_or(0)
    }

    /// Mean bucket RMS across all buckets overlapping `range`.
    pub fn mean_rms_in(&self, range: Range) -> u16 {
        let Some((b0, b1)) = self.bucket_bounds(range) else {
            return 0;
        };
        let sum: u64 = self.rms[b0..b1].iter().map(|&v| v as u64).sum();
        (sum / (b1 - b0) as u64) as u16
    }

    /// Total duration covered by this envelope in [`Micros`].
    fn duration_us(&self) -> Micros {
        if self.bucket_us <= 0 {
            return 0;
        }
        (self.rms.len() as Micros).saturating_mul(self.bucket_us)
    }

    /// Half-open bucket index slice `(start_idx, end_idx)` overlapping `range`.
    fn bucket_bounds(&self, range: Range) -> Option<(usize, usize)> {
        if range.is_empty() || self.rms.is_empty() || self.bucket_us <= 0 || range.end <= 0 {
            return None;
        }
        let b0 = (range.start.max(0) / self.bucket_us) as usize;
        let end = range.end.max(0);
        let b1_i64 = (end / self.bucket_us).saturating_add(i64::from(end % self.bucket_us != 0));
        let b1 = (b1_i64 as usize).min(self.rms.len());
        if b0 >= b1 || b0 >= self.rms.len() {
            None
        } else {
            Some((b0, b1))
        }
    }

    /// RMS at source timestamp `at_us`, clamping to the nearest valid bucket.
    fn rms_at(&self, at_us: Micros) -> u16 {
        if self.rms.is_empty() || self.bucket_us <= 0 {
            return 0;
        }
        let idx = (at_us.max(0) / self.bucket_us) as usize;
        self.rms[idx.min(self.rms.len() - 1)]
    }
}

// ============================================================================
// 2. Room-Tone Valley Snapping, Whole-Frame Placement & Audible-Edge Refusal
// ============================================================================

/// Refusal returned when a proposed cut edge lies inside continuous audible speech and
/// no room-tone valley exists within `max_search_us`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudibleEdgeRefusal {
    pub at_source: Micros,
    pub is_end_edge: bool,
    pub rms_at_edge: u16,
    pub quiet_threshold: u16,
}

/// Summary of how far [`snap_cut_to_quiet_frames`] moved a cut's start and end edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeSnapReport {
    pub original: Range,
    pub snapped: Range,
    /// Signed delta `snapped.start - original.start`.
    pub start_moved_us: Micros,
    /// Signed delta `snapped.end - original.end`.
    pub end_moved_us: Micros,
}

/// Exact source timestamp of whole video frame `frame_idx`:
/// `frame_idx * fps_den * SECOND / fps_num`.
#[inline]
fn frame_time_us(frame_idx: i64, fps_num: u32, fps_den: u32) -> Micros {
    if frame_idx <= 0 {
        return 0;
    }
    let num = fps_num.max(1) as u64;
    let den_sec = (fps_den.max(1) as u64).checked_mul(SECOND as u64);
    if let Some(ds) = den_sec {
        if let Some(prod) = (frame_idx as u64).checked_mul(ds) {
            return (prod / num) as Micros;
        }
    }
    let num128 = fps_num.max(1) as i128;
    let den128 = fps_den.max(1) as i128;
    ((frame_idx as i128 * den128 * SECOND as i128) / num128) as Micros
}

/// Largest `frame_idx >= 0` such that `frame_time_us(frame_idx) <= t`.
///
/// Exact closed-form: `floor(k * D / N) <= t  <=>  k * D <= (t + 1) * N - 1`.
#[inline]
fn floor_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
    if t <= 0 {
        return 0;
    }
    let num = fps_num.max(1) as u64;
    let den_sec = (fps_den.max(1) as u64).checked_mul(SECOND as u64);
    if let Some(ds) = den_sec {
        if let Some(t1) = (t as u64).checked_add(1) {
            if let Some(prod) = t1.checked_mul(num) {
                return ((prod - 1) / ds) as i64;
            }
        }
    }
    let num128 = fps_num.max(1) as i128;
    let den_sec128 = fps_den.max(1) as i128 * SECOND as i128;
    (((t as i128 + 1) * num128 - 1) / den_sec128) as i64
}

/// Smallest `frame_idx >= 0` such that `frame_time_us(frame_idx) >= t`.
///
/// Exact closed-form: `floor(k * D / N) >= t  <=>  k * D >= t * N`.
#[inline]
fn ceil_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
    if t <= 0 {
        return 0;
    }
    let num = fps_num.max(1) as u64;
    let den_sec = (fps_den.max(1) as u64).checked_mul(SECOND as u64);
    if let Some(ds) = den_sec {
        if let Some(prod) = (t as u64).checked_mul(num) {
            if let Some(numer) = prod.checked_add(ds - 1) {
                return (numer / ds) as i64;
            }
        }
    }
    let num128 = fps_num.max(1) as i128;
    let den_sec128 = fps_den.max(1) as i128 * SECOND as i128;
    ((t as i128 * num128 + den_sec128 - 1) / den_sec128) as i64
}

/// Contiguous run `[b0..b1)` of quiet buckets (`rms <= quiet_threshold`).
#[derive(Clone, Copy, Debug)]
struct QuietRun {
    b0: usize,
    b1: usize,
    start_us: Micros,
    end_us: Micros,
}

fn collect_quiet_runs(env: &LevelEnvelope, quiet_threshold: u16) -> Vec<QuietRun> {
    let mut runs = Vec::new();
    let mut i = 0;
    let len = env.rms.len();
    let bus = env.bucket_us;
    while i < len {
        if env.rms[i] <= quiet_threshold {
            let b0 = i;
            i += 1;
            while i < len && env.rms[i] <= quiet_threshold {
                i += 1;
            }
            runs.push(QuietRun {
                b0,
                b1: i,
                start_us: b0 as Micros * bus,
                end_us: i as Micros * bus,
            });
        } else {
            i += 1;
        }
    }
    runs
}

/// Zero-allocation quiet-run visitor over `[win_lo, win_hi]`, invoking `visit` once per
/// contiguous quiet run overlapping the search window.
#[inline]
fn for_each_quiet_run_in_window(
    env: &LevelEnvelope,
    quiet_threshold: u16,
    win_lo: Micros,
    win_hi: Micros,
    mut visit: impl FnMut(QuietRun),
) {
    let len = env.rms.len();
    if len == 0 || env.bucket_us <= 0 {
        return;
    }
    let bus = env.bucket_us;
    let scan_lo = ((win_lo.max(0) / bus) as usize).saturating_sub(1).min(len);
    let scan_hi = (((win_hi.max(0) / bus) as usize).saturating_add(2)).min(len);

    let mut i = scan_lo;
    while i < scan_hi {
        if env.rms[i] <= quiet_threshold {
            let mut b0 = i;
            while b0 > 0 && env.rms[b0 - 1] <= quiet_threshold {
                b0 -= 1;
            }
            let mut b1 = i + 1;
            while b1 < len && env.rms[b1] <= quiet_threshold {
                b1 += 1;
            }
            visit(QuietRun {
                b0,
                b1,
                start_us: b0 as Micros * bus,
                end_us: b1 as Micros * bus,
            });
            i = b1;
        } else {
            i += 1;
        }
    }
}

/// Local RMS around candidate time `t_f` clamped inside `run`.
#[inline]
fn valley_rms_at(env: &LevelEnvelope, run: &QuietRun, t_f: Micros) -> u16 {
    let b_right = ((t_f / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1);
    let b_left = if t_f > 0 {
        (((t_f - 1) / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1)
    } else {
        b_right
    };
    ((env.rms[b_left] as u32 + env.rms[b_right] as u32) >> 1) as u16
}

/// Evaluates frame indices `k_lo..=k_hi` inside `run` using division-free Bresenham frame
/// timestamp stepping and order-independent exact tie-breaking (`smaller t_f` wins ties).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_frame_range(
    env: &LevelEnvelope,
    run: &QuietRun,
    k_lo: i64,
    k_hi: i64,
    fps_num: u32,
    fps_den: u32,
    edge_us: Micros,
    win_lo: Micros,
    win_hi: Micros,
    min_frame_us: Option<Micros>,
    best: &mut Option<(i64, Micros)>,
) {
    if k_lo > k_hi {
        return;
    }
    let num = fps_num as i128;
    let step_num = fps_den as i128 * SECOND as i128;
    let q = (step_num / num) as Micros;
    let r = step_num % num;

    let total0 = k_lo as i128 * step_num;
    let mut t_f = (total0 / num) as Micros;
    let mut rem = total0 % num;
    let rms_len = env.rms.len();

    for _ in k_lo..=k_hi {
        if min_frame_us.is_none_or(|min_t| t_f > min_t) {
            let outside_win_penalty = if t_f < win_lo || t_f > win_hi {
                500_000i64
            } else {
                0
            };
            let touches_left_loud = t_f == run.start_us && run.b0 > 0;
            let touches_right_loud = t_f == run.end_us && run.b1 < rms_len;
            let boundary_penalty = if touches_left_loud || touches_right_loud {
                50_000i64
            } else {
                0
            };
            let local_rms = valley_rms_at(env, run, t_f) as i64;
            let dist_cost = (t_f - edge_us).abs() / 1_000;
            let cost = outside_win_penalty + boundary_penalty + local_rms * 1_000 + dist_cost;

            match *best {
                None => *best = Some((cost, t_f)),
                Some((best_cost, best_t))
                    if cost < best_cost || (cost == best_cost && t_f < best_t) =>
                {
                    *best = Some((cost, t_f));
                }
                _ => {}
            }
        }

        t_f += q;
        rem += r;
        if rem >= num {
            t_f += 1;
            rem -= num;
        }
    }
}

/// Evaluates a single overlapping `QuietRun`, scanning in-window frames first and pruning
/// out-of-window frames via the exact `outside_win_penalty = 500_000` cost lower bound.
#[allow(clippy::too_many_arguments)]
#[inline]
fn score_quiet_run(
    env: &LevelEnvelope,
    run: QuietRun,
    env_end: Micros,
    fps_num: u32,
    fps_den: u32,
    edge_us: Micros,
    win_lo: Micros,
    win_hi: Micros,
    min_frame_us: Option<Micros>,
    is_end_edge: bool,
    any_overlap: &mut bool,
    best: &mut Option<(i64, Micros)>,
) {
    let lo = run.start_us.max(win_lo);
    let hi = run.end_us.min(win_hi);
    if !(hi > lo || (win_lo == win_hi && run.start_us <= win_lo && win_lo <= run.end_us)) {
        return;
    }
    *any_overlap = true;

    let k_start = ceil_frame_idx(run.start_us, fps_num, fps_den);
    let k_end = floor_frame_idx(run.end_us, fps_num, fps_den);

    if k_start <= k_end {
        // 1. Evaluate frames strictly inside `[win_lo, win_hi]` first so `best` starts tight.
        let k_win_lo = ceil_frame_idx(win_lo, fps_num, fps_den).max(k_start);
        let k_win_hi = floor_frame_idx(win_hi, fps_num, fps_den).min(k_end);
        if k_win_lo <= k_win_hi {
            eval_frame_range(
                env,
                &run,
                k_win_lo,
                k_win_hi,
                fps_num,
                fps_den,
                edge_us,
                win_lo,
                win_hi,
                min_frame_us,
                best,
            );
        }

        // 2. Out-of-window frames carry `outside_win_penalty = 500_000 + |t_f - edge_us| / 1000`.
        //    Skip all out-of-window frames whenever `best_cost < 500_000`, otherwise clamp to
        //    the exact reachable distance band so multi-minute silent runs stay `O(window)`.
        let (out_lo_k, out_hi_k) = match *best {
            Some((best_cost, _)) if best_cost < 500_000 => return,
            Some((best_cost, _)) => {
                let max_dist = (best_cost - 500_000).saturating_mul(1_000).saturating_add(999);
                let reach_lo = edge_us.saturating_sub(max_dist).max(0);
                let reach_hi = edge_us.saturating_add(max_dist);
                (
                    ceil_frame_idx(reach_lo, fps_num, fps_den).max(k_start),
                    floor_frame_idx(reach_hi, fps_num, fps_den).min(k_end),
                )
            }
            None => (k_start, k_end),
        };

        if k_win_lo <= k_win_hi {
            if out_lo_k < k_win_lo {
                eval_frame_range(
                    env,
                    &run,
                    out_lo_k,
                    k_win_lo - 1,
                    fps_num,
                    fps_den,
                    edge_us,
                    win_lo,
                    win_hi,
                    min_frame_us,
                    best,
                );
            }
            if out_hi_k > k_win_hi {
                eval_frame_range(
                    env,
                    &run,
                    k_win_hi + 1,
                    out_hi_k,
                    fps_num,
                    fps_den,
                    edge_us,
                    win_lo,
                    win_hi,
                    min_frame_us,
                    best,
                );
            }
        } else {
            eval_frame_range(
                env,
                &run,
                out_lo_k,
                out_hi_k,
                fps_num,
                fps_den,
                edge_us,
                win_lo,
                win_hi,
                min_frame_us,
                best,
            );
        }
    } else {
        // Sub-frame quiet run: round OUTWARD from the cut so inward rounding never
        // leaves a fraction of a cut word audible at the join (`edgeOnFrame`).
        let k_out = if is_end_edge {
            ceil_frame_idx(run.start_us, fps_num, fps_den)
        } else {
            floor_frame_idx(run.end_us, fps_num, fps_den)
        };
        let t_f = frame_time_us(k_out, fps_num, fps_den).clamp(0, env_end);
        if min_frame_us.is_none_or(|min_t| t_f > min_t) {
            let local_rms = valley_rms_at(env, &run, run.start_us) as i64;
            let dist_cost = (t_f - edge_us).abs() / 1_000;
            let cost = 1_000_000i64 + local_rms * 1_000 + dist_cost;
            match *best {
                None => *best = Some((cost, t_f)),
                Some((best_cost, best_t))
                    if cost < best_cost || (cost == best_cost && t_f < best_t) =>
                {
                    *best = Some((cost, t_f));
                }
                _ => {}
            }
        }
    }
}

/// Searches `[win_lo, win_hi]` around `edge_us` for the quietest room-tone valley and
/// selects an exact whole-frame boundary inside that quiet run (`edgeOnFrame`).
#[allow(clippy::too_many_arguments)]
fn snap_single_edge(
    env: &LevelEnvelope,
    runs: Option<&[QuietRun]>,
    fps_num: u32,
    fps_den: u32,
    edge_us: Micros,
    win_lo: Micros,
    win_hi: Micros,
    min_frame_us: Option<Micros>,
    is_end_edge: bool,
    quiet_threshold: u16,
) -> Result<Micros, AudibleEdgeRefusal> {
    let env_end = env.duration_us();
    let mut best: Option<(i64, Micros)> = None;
    let mut any_overlap = false;

    match runs {
        Some(runs) => {
            let first = runs.partition_point(|r| r.end_us < win_lo);
            for &run in &runs[first..] {
                if run.start_us > win_hi {
                    break;
                }
                score_quiet_run(
                    env,
                    run,
                    env_end,
                    fps_num,
                    fps_den,
                    edge_us,
                    win_lo,
                    win_hi,
                    min_frame_us,
                    is_end_edge,
                    &mut any_overlap,
                    &mut best,
                );
            }
        }
        None => {
            for_each_quiet_run_in_window(env, quiet_threshold, win_lo, win_hi, |run| {
                score_quiet_run(
                    env,
                    run,
                    env_end,
                    fps_num,
                    fps_den,
                    edge_us,
                    win_lo,
                    win_hi,
                    min_frame_us,
                    is_end_edge,
                    &mut any_overlap,
                    &mut best,
                );
            });
        }
    }

    if !any_overlap {
        return Err(AudibleEdgeRefusal {
            at_source: edge_us,
            is_end_edge,
            rms_at_edge: env.rms_at(edge_us),
            quiet_threshold,
        });
    }

    best.map(|(_, t_f)| t_f).ok_or(AudibleEdgeRefusal {
        at_source: edge_us,
        is_end_edge,
        rms_at_edge: env.rms_at(edge_us),
        quiet_threshold,
    })
}

fn snap_cut_with_precomputed(
    env: &LevelEnvelope,
    runs: Option<&[QuietRun]>,
    quiet_threshold: u16,
    fps_num: u32,
    fps_den: u32,
    cut: SourceCut,
    max_search_us: Micros,
) -> Result<(SourceCut, EdgeSnapReport), AudibleEdgeRefusal> {
    let search = max_search_us.max(0);
    let original = cut.range;
    let env_end = env.duration_us();

    // Prevent `start` from jumping forward over the loud cut body into post-cut silence,
    // and prevent `end` from jumping backward over the loud cut body into pre-cut silence.
    let mut start_hi_cap = original.end.min(env_end);
    let mut end_lo_cap = original.start.max(0);
    if let Some((b0, b1)) = env.bucket_bounds(original) {
        let first_loud = (b0..b1).find(|&b| env.rms[b] > quiet_threshold);
        if let Some(fl) = first_loud {
            let ll = (fl..b1).rev().find(|&b| env.rms[b] > quiet_threshold).unwrap_or(fl);
            let loud_end_us = (ll + 1) as Micros * env.bucket_us;
            let loud_start_us = fl as Micros * env.bucket_us;
            start_hi_cap = start_hi_cap.min(loud_end_us);
            end_lo_cap = end_lo_cap.max(loud_start_us);
        }
    }

    let start_lo = original.start.saturating_sub(search).max(0).min(env_end);
    let start_hi = original
        .start
        .saturating_add(search)
        .clamp(start_lo, start_hi_cap.max(start_lo));

    let snapped_start = snap_single_edge(
        env,
        runs,
        fps_num,
        fps_den,
        original.start,
        start_lo,
        start_hi,
        None,
        false,
        quiet_threshold,
    )?;

    let end_lo_raw = original
        .end
        .saturating_sub(search)
        .max(end_lo_cap)
        .max(0)
        .min(env_end);
    let end_hi = original
        .end
        .saturating_add(search)
        .max(end_lo_raw)
        .min(env_end);

    let snapped_end = snap_single_edge(
        env,
        runs,
        fps_num,
        fps_den,
        original.end,
        end_lo_raw,
        end_hi,
        Some(snapped_start),
        true,
        quiet_threshold,
    )?;

    let snapped = Range::new(snapped_start, snapped_end);
    let report = EdgeSnapReport {
        original,
        snapped,
        start_moved_us: snapped.start - original.start,
        end_moved_us: snapped.end - original.end,
    };
    Ok((
        SourceCut {
            media: cut.media,
            range: snapped,
        },
        report,
    ))
}

/// Snaps both edges of `cut` into the quietest room-tone valley within `±max_search_us`,
/// placing both edges on exact whole-frame boundaries (`frame_idx * fps_den * SECOND / fps_num`)
/// inside the quiet run so inward rounding never leaves a frame of a cut word sounding at
/// the join (`edgeOnFrame` from Scarlet).
///
/// Returns `Err(AudibleEdgeRefusal)` if either edge sits in continuous loud speech with no
/// quiet bucket within `max_search_us`.
pub fn snap_cut_to_quiet_frames(
    env: &LevelEnvelope,
    fps_num: u32,
    fps_den: u32,
    cut: SourceCut,
    max_search_us: Micros,
) -> Result<(SourceCut, EdgeSnapReport), AudibleEdgeRefusal> {
    let fps_num = fps_num.max(1);
    let fps_den = fps_den.max(1);
    let original = cut.range;

    if env.rms.is_empty() || env.bucket_us <= 0 {
        let s_idx = floor_frame_idx(original.start.max(0), fps_num, fps_den);
        let e_idx = ceil_frame_idx(original.end.max(0), fps_num, fps_den).max(s_idx + 1);
        let snapped = Range::new(
            frame_time_us(s_idx, fps_num, fps_den),
            frame_time_us(e_idx, fps_num, fps_den),
        );
        return Ok((
            SourceCut {
                media: cut.media,
                range: snapped,
            },
            EdgeSnapReport {
                original,
                snapped,
                start_moved_us: snapped.start - original.start,
                end_moved_us: snapped.end - original.end,
            },
        ));
    }

    let quiet_threshold = (env.noise_floor() as u32 * 2).max(180).min(u16::MAX as u32) as u16;
    snap_cut_with_precomputed(env, None, quiet_threshold, fps_num, fps_den, cut, max_search_us)
}

/// Batch helper applying [`snap_cut_to_quiet_frames`] to a slice of [`SourceCut`]s.
///
/// Precomputes the adaptive room-tone floor once across the entire batch, and chooses
/// between zero-allocation window scanning (for sparse cuts on long recordings) and a
/// shared quiet-run index (for dense cut lists).
pub fn snap_cut_edges(
    env: &LevelEnvelope,
    fps_num: u32,
    fps_den: u32,
    cuts: &[SourceCut],
    max_search_us: Micros,
) -> Result<Vec<(SourceCut, EdgeSnapReport)>, AudibleEdgeRefusal> {
    let mut out = Vec::with_capacity(cuts.len());
    if cuts.is_empty() {
        return Ok(out);
    }
    if env.rms.is_empty() || env.bucket_us <= 0 {
        for &cut in cuts {
            out.push(snap_cut_to_quiet_frames(env, fps_num, fps_den, cut, max_search_us)?);
        }
        return Ok(out);
    }

    let fps_num = fps_num.max(1);
    let fps_den = fps_den.max(1);
    let quiet_threshold = (env.noise_floor() as u32 * 2).max(180).min(u16::MAX as u32) as u16;
    let win_buckets = ((max_search_us.max(0) / env.bucket_us) as u128)
        .saturating_mul(4)
        .saturating_add(16);
    let est_scan = (cuts.len() as u128).saturating_mul(win_buckets);
    let precomputed_runs = if est_scan >= (env.rms.len() as u128).saturating_mul(2) {
        Some(collect_quiet_runs(env, quiet_threshold))
    } else {
        None
    };
    for &cut in cuts {
        out.push(snap_cut_with_precomputed(
            env,
            precomputed_runs.as_deref(),
            quiet_threshold,
            fps_num,
            fps_den,
            cut,
            max_search_us,
        )?);
    }
    Ok(out)
}

// ============================================================================
// 3. Viterbi CTC Forced Word Alignment
// ============================================================================

/// wav2vec2 CTC `<pad>` / blank token index.
pub const CTC_BLANK: usize = 0;

/// wav2vec2 CTC `|` word-separator token index.
pub const CTC_SEP: usize = 4;

/// wav2vec2 27-character uppercase + apostrophe alphabet mapped to class indices `5..32`.
pub const CTC_ALPHABET: &[u8] = b"ETAONIHSRDLUMWCFGYPBVK'XJQZ";

/// Default wav2vec2 acoustic frame stride (`20 ms` = `20_000` µs, 50 Hz).
pub const DEFAULT_CTC_FRAME_US: Micros = 20_000;

/// O(1) compile-time ASCII -> CTC class lookup (`5..32`, or `0` if unmapped).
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

/// Zero-allocation visitor emitting wav2vec2 CTC class indices (`5..32`) for a single word.
#[inline(always)]
fn for_each_word_ctc_class(text: &str, mut emit: impl FnMut(u8)) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let bytes = trimmed.as_bytes();
    if (bytes[0] == b'[' && bytes[bytes.len() - 1] == b']')
        || (bytes[0] == b'<' && bytes[bytes.len() - 1] == b'>')
    {
        return;
    }

    let Some(last_letter_end) = bytes.iter().rposition(|b| b.is_ascii_alphabetic()) else {
        return;
    };

    let mut prev_was_letter = false;
    if trimmed.is_ascii() {
        for (idx, &b) in bytes.iter().enumerate() {
            if b.is_ascii_alphabetic() {
                let cls = CTC_ASCII_LUT[b as usize];
                if cls != 0 {
                    emit(cls);
                }
                prev_was_letter = true;
            } else if b == b'\'' {
                if prev_was_letter && idx < last_letter_end {
                    let cls = CTC_ASCII_LUT[b'\'' as usize];
                    if cls != 0 {
                        emit(cls);
                    }
                }
                prev_was_letter = false;
            }
        }
    } else {
        for (idx, ch) in trimmed.char_indices() {
            if ch.is_ascii_alphabetic() {
                let cls = CTC_ASCII_LUT[ch as usize];
                if cls != 0 {
                    emit(cls);
                }
                prev_was_letter = true;
            } else if ch == '\'' || ch == '\u{2019}' {
                if prev_was_letter && idx < last_letter_end {
                    let cls = CTC_ASCII_LUT[b'\'' as usize];
                    if cls != 0 {
                        emit(cls);
                    }
                }
                prev_was_letter = false;
            }
        }
    }
}

/// Pushes wav2vec2 CTC class indices (`5 + idx` in [`CTC_ALPHABET`]) for a single transcript
/// word directly into `out` without intermediate heap allocations. Returns `true` if at least
/// one class was pushed.
#[inline]
fn push_word_ctc_labels_u8(text: &str, out: &mut Vec<u8>) -> bool {
    let start_len = out.len();
    for_each_word_ctc_class(text, |cls| out.push(cls));
    out.len() > start_len
}

/// Converts a transcript word into wav2vec2 CTC class indices (`5 + idx` in [`CTC_ALPHABET`]).
///
/// Keeps ASCII letters (uppercased) and internal apostrophes (`'` flanked by letters, such
/// as `"don't"`), returning `None` for punctuation-only tokens, numbers, or bracketed tags
/// such as `"[music]"` or `"<laughter>"`.
pub fn word_ctc_labels(text: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for_each_word_ctc_class(text, |cls| {
        if out.is_empty() {
            out.reserve(text.len());
        }
        out.push(cls as usize);
    });
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Trims trailing room-tone silence buckets off a word's `Range` using a precomputed
/// `quiet_thresh`, avoiding per-word `noise_floor()` recomputation.
#[inline]
fn trim_trailing_silence_with_thresh(
    range: Range,
    min_len_us: Micros,
    env: &LevelEnvelope,
    quiet_thresh: u16,
) -> Range {
    if range.is_empty() || env.rms.is_empty() || env.bucket_us <= 0 {
        return range;
    }
    let Some((b0, b1)) = env.bucket_bounds(range) else {
        return range;
    };

    if let Some(last_audible) = (b0..b1).rev().find(|&b| env.rms[b] > quiet_thresh) {
        let audible_end = ((last_audible + 1) as Micros * env.bucket_us).min(range.end);
        let floor_end = (range.start + min_len_us.max(1)).min(range.end);
        Range::new(range.start, audible_end.max(floor_end))
    } else {
        range
    }
}

/// Split-state (SoA) branchless Viterbi CTC forward-backward solver parameterized by score
/// width (`i32` for `t_len <= 8_191`, `i64` for longer inputs).
///
/// Separates blank states (`prev_blank[k]`, state `2k`) and token states (`prev_tok[k]`,
/// state `2k + 1`) so the blank recurrence auto-vectorizes cleanly with zero gathers,
/// eliminates per-cell `REACHABLE_FLOOR` branches via overflow-proof `NEG_INF` separation,
/// and packs both backpointers into 1 byte per active-band `(t, k)` cell.
macro_rules! run_ctc_viterbi_soa {
    (
        $score_ty:ty,
        $neg_inf:expr,
        $reachable_floor:expr,
        $score_min:expr,
        $log_probs:expr,
        $tok_class:expr,
        $tok_owner:expr,
        $can_skip:expr,
        $min_rem:expr,
        $n_words:expr
    ) => {{
        let t_len = $log_probs.len();
        let k_len = $tok_class.len();
        let l_len = k_len * 2 + 1;

        // Precompute exact active band `(row_off, row_kbase, s_min)` per frame `t` in a single
        // compact Vec so backpointers only allocate and touch reachable cells (~4x smaller).
        let mut rows = Vec::with_capacity(t_len);
        rows.push((0usize, 0usize, 0usize));

        let mut total_bp = 0usize;
        let mut s_min = 0usize;
        for t in 1..t_len {
            let rem = t_len - 1 - t;
            while s_min < l_len && $min_rem[s_min] > rem {
                s_min += 1;
            }
            let s_max = (2 * t + 1).min(l_len - 1);
            if s_min > s_max {
                rows.push((total_bp, 0, s_min));
            } else {
                let kt_lo = s_min >> 1;
                let kb_hi = s_max >> 1;
                rows.push((total_bp, kt_lo, s_min));
                total_bp += kb_hi - kt_lo + 1;
            }
        }

        let mut prev_blank = vec![$neg_inf; k_len + 1];
        let mut curr_blank = vec![$neg_inf; k_len + 1];
        let mut prev_tok = vec![$neg_inf; k_len];
        let mut curr_tok = vec![$neg_inf; k_len];
        let mut bp = vec![0u8; total_bp];

        prev_blank[0] = $log_probs[0][CTC_BLANK] as $score_ty;
        prev_tok[0] = $log_probs[0][$tok_class[0] as usize] as $score_ty;

        for t in 1..t_len {
            let (r_off, kt_lo, s_min) = rows[t];
            let s_max = (2 * t + 1).min(l_len - 1);
            if s_min > s_max {
                break;
            }

            let kb_lo = (s_min + 1) >> 1;
            let kb_hi = s_max >> 1;
            let kt_hi = (s_max - 1) >> 1;

            // Poison guard cells immediately outside the active band so stale scores from
            // `t - 2` can never leak into `t + 1`.
            if kb_lo > 0 {
                curr_blank[kb_lo - 1] = $neg_inf;
            }
            if kb_hi + 1 < k_len + 1 {
                curr_blank[kb_hi + 1] = $neg_inf;
                if kb_hi + 2 < k_len + 1 {
                    curr_blank[kb_hi + 2] = $neg_inf;
                }
            }
            if kt_lo > 0 {
                curr_tok[kt_lo - 1] = $neg_inf;
            }
            if kt_hi + 1 < k_len {
                curr_tok[kt_hi + 1] = $neg_inf;
                if kt_hi + 2 < k_len {
                    curr_tok[kt_hi + 2] = $neg_inf;
                }
            }

            let probs = &$log_probs[t];
            let emit_blank = probs[CTC_BLANK] as $score_ty;
            let bp_w = kb_hi - kt_lo + 1;
            let bp_row = &mut bp[r_off..r_off + bp_w];

            // 1. Blank states (`2 * k`): pure contiguous SIMD max + add, zero gathers!
            if kb_lo == 0 {
                curr_blank[0] = prev_blank[0] + emit_blank;
                bp_row[0] = 0;
            }
            let b_start = kb_lo.max(1);
            if b_start <= kb_hi {
                let len_b = kb_hi + 1 - b_start;
                let pb = &prev_blank[b_start..b_start + len_b];
                let pt = &prev_tok[b_start - 1..b_start - 1 + len_b];
                let cb = &mut curr_blank[b_start..b_start + len_b];
                let bpr = &mut bp_row[b_start - kt_lo..b_start - kt_lo + len_b];
                for i in 0..len_b {
                    let p0 = pb[i];
                    let p1 = pt[i];
                    let take1 = p1 > p0;
                    cb[i] = (if take1 { p1 } else { p0 }) + emit_blank;
                    bpr[i] = take1 as u8;
                }
            }

            // 2. Token states (`2 * k + 1`): branchless 3-way max with exact tie-breaking.
            if kt_lo == 0 {
                let p0 = prev_tok[0];
                let p1 = prev_blank[0];
                let take1 = p1 > p0;
                curr_tok[0] =
                    (if take1 { p1 } else { p0 }) + probs[$tok_class[0] as usize] as $score_ty;
                bp_row[0] |= (take1 as u8) << 1;
            }
            let t_start = kt_lo.max(1);
            if t_start <= kt_hi {
                let len_t = kt_hi + 1 - t_start;
                let pt0 = &prev_tok[t_start..t_start + len_t];
                let pb0 = &prev_blank[t_start..t_start + len_t];
                let pt1 = &prev_tok[t_start - 1..t_start - 1 + len_t];
                let cs = &$can_skip[t_start..t_start + len_t];
                let tc = &$tok_class[t_start..t_start + len_t];
                let ct = &mut curr_tok[t_start..t_start + len_t];
                let bpr = &mut bp_row[t_start - kt_lo..t_start - kt_lo + len_t];
                for i in 0..len_t {
                    let p0 = pt0[i];
                    let p1 = pb0[i];
                    let p2 = if cs[i] != 0 { pt1[i] } else { $score_min };
                    let take1 = p1 > p0;
                    let m1 = if take1 { p1 } else { p0 };
                    let take2 = p2 > m1;
                    let best = if take2 { p2 } else { m1 };
                    let step = if take2 { 2u8 } else { take1 as u8 };
                    ct[i] = best + probs[tc[i] as usize] as $score_ty;
                    bpr[i] |= step << 1;
                }
            }

            core::mem::swap(&mut prev_blank, &mut curr_blank);
            core::mem::swap(&mut prev_tok, &mut curr_tok);
        }

        let (mut is_tok, mut k, end_score) = if prev_tok[k_len - 1] > prev_blank[k_len] {
            (true, k_len - 1, prev_tok[k_len - 1])
        } else {
            (false, k_len, prev_blank[k_len])
        };

        if end_score <= $reachable_floor {
            None
        } else {
            let mut first_frame = vec![usize::MAX; $n_words];
            let mut last_frame = vec![usize::MAX; $n_words];
            for t in (0..t_len).rev() {
                if is_tok {
                    let owner = $tok_owner[k];
                    if owner != u32::MAX {
                        let wi = owner as usize;
                        first_frame[wi] = t;
                        if last_frame[wi] == usize::MAX {
                            last_frame[wi] = t;
                        }
                    }
                }
                if t > 0 {
                    let (r_off, r_kbase, _) = rows[t];
                    let code = bp[r_off + (k - r_kbase)];
                    if !is_tok {
                        if (code & 1) != 0 {
                            is_tok = true;
                            k -= 1;
                        }
                    } else {
                        match code >> 1 {
                            1 => {
                                is_tok = false;
                            }
                            2 => {
                                k -= 1;
                            }
                            _ => {}
                        }
                    }
                }
            }
            Some((first_frame, last_frame))
        }
    }};
}

/// Runs exact integer Viterbi CTC forced word alignment over `log_probs` (`32` classes per
/// acoustic frame of `frame_us` microseconds), backtracking the exact first and last
/// non-blank emission frame of each word.
///
/// If `env` is provided, trailing quiet room-tone buckets are trimmed off stretched or
/// unconfirmed word tails (preventing Whisper's multi-second silence stretch bug).
/// Falls back gracefully to original word timestamps when `log_probs` is shorter than the
/// minimum CTC frame count required by `words`.
pub fn ctc_align_words(
    log_probs: &[[i16; 32]],
    frame_us: Micros,
    media: u32,
    words: &[Word],
    env: Option<&LevelEnvelope>,
) -> Transcript {
    if words.is_empty() || frame_us <= 0 {
        return Transcript {
            media,
            words: words.to_vec(),
        };
    }

    let env_quiet_thresh =
        env.map(|e| (e.noise_floor() as u32 * 2).max(180).min(u16::MAX as u32) as u16);

    // Build compact `(class_u8, owner_word_idx)` arrays directly with zero per-word `Vec` allocs.
    let mut tok_class: Vec<u8> = Vec::with_capacity(words.len() * 6);
    let mut tok_owner: Vec<u32> = Vec::with_capacity(words.len() * 6);
    let mut any_alignable = false;
    for (wi, w) in words.iter().enumerate() {
        let sep_pos = tok_class.len();
        if any_alignable {
            tok_class.push(CTC_SEP as u8);
            tok_owner.push(u32::MAX);
        }
        let before = tok_class.len();
        if push_word_ctc_labels_u8(&w.text, &mut tok_class) {
            let added = tok_class.len() - before;
            tok_owner.resize(tok_owner.len() + added, wi as u32);
            any_alignable = true;
        } else if any_alignable {
            tok_class.truncate(sep_pos);
            tok_owner.truncate(sep_pos);
        }
    }

    if tok_class.is_empty() {
        let mut fallback = words.to_vec();
        if let (Some(e), Some(qt)) = (env, env_quiet_thresh) {
            for w in &mut fallback {
                w.source = trim_trailing_silence_with_thresh(w.source, frame_us, e, qt);
            }
        }
        return Transcript {
            media,
            words: fallback,
        };
    }

    // Minimum frames needed by CTC: 1 per token plus 1 mandatory blank frame between
    // identical adjacent non-blank tokens.
    let k_len = tok_class.len();
    let mut min_frames = 1usize;
    let mut can_skip = vec![0u8; k_len];
    for k in 1..k_len {
        if tok_class[k] == tok_class[k - 1] {
            min_frames += 2;
        } else {
            min_frames += 1;
            can_skip[k] = 1;
        }
    }
    let t_len = log_probs.len();
    if t_len < min_frames {
        return Transcript {
            media,
            words: words.to_vec(),
        };
    }

    // Exact suffix minimum steps `min_rem[s]` needed to reach valid end states `{l_len - 2, l_len - 1}`.
    let l_len = k_len * 2 + 1;
    let mut min_rem = vec![0usize; l_len];
    if l_len >= 3 {
        for s in (0..l_len - 2).rev() {
            let mut best_next = min_rem[s + 1];
            if (s & 1) == 1 && s + 2 < l_len && can_skip[(s + 2) >> 1] != 0 {
                best_next = best_next.min(min_rem[s + 2]);
            }
            min_rem[s] = best_next + 1;
        }
    }

    // Use 32-bit scores when `t_len <= 8_191` (2x SIMD width & half DP bandwidth, mathematically
    // guaranteed overflow-free since `8191 * 32768 = 268M < 2^29`), falling back to `i64` above.
    let decoded = if t_len <= 8_191 {
        run_ctc_viterbi_soa!(
            i32,
            -1_073_741_824i32,
            -536_870_912i32,
            i32::MIN,
            log_probs,
            tok_class,
            tok_owner,
            can_skip,
            min_rem,
            words.len()
        )
    } else {
        run_ctc_viterbi_soa!(
            i64,
            i64::MIN / 4,
            i64::MIN / 8,
            i64::MIN,
            log_probs,
            tok_class,
            tok_owner,
            can_skip,
            min_rem,
            words.len()
        )
    };

    let Some((first_frame, last_frame)) = decoded else {
        return Transcript {
            media,
            words: words.to_vec(),
        };
    };

    let mut aligned_words: Vec<Word> = Vec::with_capacity(words.len());
    let mut any_unaligned = false;
    for (wi, w) in words.iter().enumerate() {
        let mut range = if first_frame[wi] != usize::MAX {
            Range::new(
                first_frame[wi] as Micros * frame_us,
                (last_frame[wi] + 1) as Micros * frame_us,
            )
        } else {
            any_unaligned = true;
            w.source
        };
        if let (Some(e), Some(qt)) = (env, env_quiet_thresh) {
            range = trim_trailing_silence_with_thresh(range, frame_us, e, qt);
        }
        aligned_words.push(Word {
            text: w.text.clone(),
            source: range,
        });
    }

    // Keep unaligned tags (e.g. `[music]`) monotonic and non-overlapping with neighbors in O(W).
    if any_unaligned {
        let mut next_aligned_start: Option<Micros> = None;
        let mut hi_bound: Vec<Option<Micros>> = vec![None; aligned_words.len()];
        for wi in (0..aligned_words.len()).rev() {
            hi_bound[wi] = next_aligned_start;
            if first_frame[wi] != usize::MAX {
                next_aligned_start = Some(aligned_words[wi].source.start);
            }
        }
        for wi in 0..aligned_words.len() {
            if first_frame[wi] == usize::MAX {
                let lo = if wi > 0 {
                    aligned_words[wi - 1].source.end
                } else {
                    0
                };
                let mut r = aligned_words[wi].source;
                if r.start < lo {
                    r.start = lo;
                }
                if let Some(max_end) = hi_bound[wi] {
                    if r.end > max_end {
                        r.end = max_end;
                    }
                }
                if r.end < r.start {
                    r.end = r.start;
                }
                aligned_words[wi].source = r;
            }
        }
    }

    Transcript {
        media,
        words: aligned_words,
    }
}

// ============================================================================
// 4. Transcript Holes & Acoustic Hesitation (`uhm`) Detection
// ============================================================================

/// Zero-allocation visitor over wordless source spans (`0..first`, inter-word gaps, and
/// `last..media_duration`).
#[inline]
fn for_each_wordless_gap(
    transcript: &Transcript,
    media_duration: Micros,
    mut visit: impl FnMut(Range),
) {
    if media_duration <= 0 {
        return;
    }
    if transcript.words.is_empty() {
        visit(Range::new(0, media_duration));
        return;
    }

    let first_start = transcript.words[0].source.start.clamp(0, media_duration);
    if first_start > 0 {
        visit(Range::new(0, first_start));
    }
    for pair in transcript.words.windows(2) {
        let a = pair[0].source.end.clamp(0, media_duration);
        let b = pair[1].source.start.clamp(0, media_duration);
        if b > a {
            visit(Range::new(a, b));
        }
    }
    if let Some(last) = transcript.words.last() {
        let last_end = last.source.end.clamp(0, media_duration);
        if media_duration > last_end {
            visit(Range::new(last_end, media_duration));
        }
    }
}

/// Scans transcript gaps `>= min_gap_us` (including `0..first` and `last..media_duration`)
/// and returns sub-spans where `env` exceeds [`LevelEnvelope::speech_threshold`] for at
/// least `120_000` µs (`120 ms`), catching spoken remarks Whisper skipped after long pauses.
pub fn find_unexplained_speech_holes(
    transcript: &Transcript,
    env: &LevelEnvelope,
    media_duration: Micros,
    min_gap_us: Micros,
) -> Vec<Range> {
    if env.rms.is_empty() || env.bucket_us <= 0 || media_duration <= 0 {
        return Vec::new();
    }

    let thresh = env.speech_threshold();
    let min_gap = min_gap_us.max(0);
    // Allow bridging brief stop-consonant closures (`<= 30 ms`) inside a single remark.
    let max_bridge_buckets = (30_000 / env.bucket_us).max(0) as usize;

    let mut holes = Vec::new();
    for_each_wordless_gap(transcript, media_duration, |gap| {
        if gap.len() < min_gap {
            return;
        }
        let Some((b0, b1)) = env.bucket_bounds(gap) else {
            return;
        };

        let mut i = b0;
        while i < b1 {
            if env.rms[i] > thresh {
                let run_start = i;
                let mut run_end = i + 1;
                let mut j = run_end;
                while j < b1 {
                    if env.rms[j] > thresh {
                        run_end = j + 1;
                        j += 1;
                    } else if j - run_end < max_bridge_buckets {
                        j += 1;
                    } else {
                        break;
                    }
                }

                let start_us = (run_start as Micros * env.bucket_us).max(gap.start);
                let end_us = (run_end as Micros * env.bucket_us).min(gap.end);
                if end_us - start_us >= MIN_HOLE_SPEECH_US {
                    holes.push(Range::new(start_us, end_us));
                }
                i = run_end;
            } else {
                i += 1;
            }
        }
    });

    holes
}

/// Auto-vectorizable sign-change counter (`(a ^ b) < 0`) over adjacent PCM samples.
#[inline]
fn count_zero_crossings(seg: &[i16]) -> u64 {
    if seg.len() < 2 {
        return 0;
    }
    let lhs = &seg[..seg.len() - 1];
    let rhs = &seg[1..];
    let mut total: u64 = 0;
    // Chunk into 256-sample blocks so the inner `u16` accumulator never overflows and
    // auto-vectorizes cleanly to 8-wide SIMD (`eor` + `ushr #15` + `add`).
    let mut l_chunks = lhs.chunks_exact(256);
    let mut r_chunks = rhs.chunks_exact(256);
    for (lc, rc) in l_chunks.by_ref().zip(r_chunks.by_ref()) {
        let mut c: u16 = 0;
        for i in 0..256 {
            c += ((lc[i] ^ rc[i]) as u16) >> 15;
        }
        total += c as u64;
    }
    let mut rem_c: u64 = 0;
    for (&a, &b) in l_chunks.remainder().iter().zip(r_chunks.remainder()) {
        rem_c += (((a ^ b) as u16) >> 15) as u64;
    }
    total + rem_c
}

/// Scans wordless gaps in `transcript` for sustained voiced hesitation fillers (`"uh"`,
/// `"umm"`, `"er"` that ASR omitted), returning [`SourceCut`] candidates.
///
/// Candidate islands must satisfy all four acoustic criteria adapted from Scarlet's `uhm.ts`:
/// 1. Duration in `120 ms ..= 1_200 ms`.
/// 2. Moderate sustained voiced energy well above the adaptive room-tone floor.
/// 3. Low zero-crossing rate (`< sample_rate / 6`), separating voiced vowels/nasals from
///    unvoiced sibilants, breath hiss, and clicks.
/// 4. Low bucket-to-bucket amplitude variance (`CV <= 450` per-mille), separating steady
///    hesitation vowels from multi-syllable speech and transient impacts.
pub fn detect_acoustic_hesitations(
    pcm: &[i16],
    sample_rate: u32,
    transcript: &Transcript,
) -> Vec<SourceCut> {
    if pcm.is_empty() || sample_rate == 0 {
        return Vec::new();
    }

    let env = LevelEnvelope::from_mono_i16_rms_only(pcm, sample_rate, HESITATION_BUCKET_US);
    if env.rms.is_empty() {
        return Vec::new();
    }

    let media_duration = ((pcm.len() as i128 * SECOND as i128) / sample_rate as i128) as Micros;
    let voiced_min_rms = (env.noise_floor() as u32 * 3).clamp(250, 12_000) as u16;
    let max_zcr = (sample_rate / 6) as u64;

    let mut cuts = Vec::new();

    for_each_wordless_gap(transcript, media_duration, |gap| {
        if gap.len() < MIN_HESITATION_US {
            return;
        }
        let Some((b0, b1)) = env.bucket_bounds(gap) else {
            return;
        };

        let mut i = b0;
        while i < b1 {
            if env.rms[i] >= voiced_min_rms {
                let run_b0 = i;
                let mut run_b1 = i + 1;
                let mut j = run_b1;
                // Bridge at most 1 single `10 ms` bucket micro-dip if immediately resumed.
                while j < b1 {
                    if env.rms[j] >= voiced_min_rms {
                        run_b1 = j + 1;
                        j += 1;
                    } else if j == run_b1 && j + 1 < b1 && env.rms[j + 1] >= voiced_min_rms {
                        j += 1;
                    } else {
                        break;
                    }
                }

                let start_us = (run_b0 as Micros * HESITATION_BUCKET_US).max(gap.start);
                let end_us = (run_b1 as Micros * HESITATION_BUCKET_US).min(gap.end);
                let dur_us = end_us - start_us;

                if (MIN_HESITATION_US..=MAX_HESITATION_US).contains(&dur_us) {
                    // Check cheap `10..120`-bucket amplitude variance FIRST before scanning
                    // thousands of raw PCM samples for zero-crossing rate.
                    let slice = &env.rms[run_b0..run_b1];
                    let core = if slice.len() >= 4 {
                        &slice[1..slice.len() - 1]
                    } else {
                        slice
                    };
                    let mean = core.iter().map(|&v| v as u64).sum::<u64>()
                        / core.len().max(1) as u64;
                    if mean > 0 {
                        let var = core
                            .iter()
                            .map(|&v| {
                                let d = v as i64 - mean as i64;
                                (d * d) as u64
                            })
                            .sum::<u64>()
                            / core.len() as u64;
                        let std_dev = var.isqrt();
                        let cv_permille = std_dev * 1_000 / mean;
                        if cv_permille <= 450 {
                            let s0 =
                                ((start_us as u128 * sample_rate as u128) / SECOND as u128) as usize;
                            let s1 = (((end_us as u128 * sample_rate as u128) / SECOND as u128)
                                as usize)
                                .min(pcm.len());
                            if s1 > s0 + 1 {
                                let crossings = count_zero_crossings(&pcm[s0..s1]);
                                let zcr = crossings * sample_rate as u64 / (s1 - s0) as u64;
                                if crossings > 0 && zcr < max_zcr {
                                    cuts.push(SourceCut {
                                        media: transcript.media,
                                        range: Range::new(start_us, end_us),
                                    });
                                }
                            }
                        }
                    }
                }

                i = run_b1;
            } else {
                i += 1;
            }
        }
    });

    cuts
}

// ============================================================================
// 5. Waveform Cross-Correlation Audio Sync (`MulticamSyncMethod::Waveform`)
// ============================================================================

/// Resamples an envelope's RMS series onto `step_us` buckets when two envelopes use
/// different bucket widths, using an `O(1)` prefix-sum query per output bucket.
fn resample_rms(env: &LevelEnvelope, step_us: Micros) -> Vec<u16> {
    if env.bucket_us == step_us || env.rms.is_empty() || step_us <= 0 {
        return env.rms.clone();
    }
    let total_us = env.duration_us();
    let count = ((total_us / step_us).saturating_add(i64::from(total_us % step_us != 0))) as usize;
    let mut prefix = Vec::with_capacity(env.rms.len() + 1);
    prefix.push(0u64);
    let mut acc = 0u64;
    for &v in &env.rms {
        acc += v as u64;
        prefix.push(acc);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let r = Range::new(i as Micros * step_us, (i as Micros + 1) * step_us);
        let mean = match env.bucket_bounds(r) {
            Some((b0, b1)) => ((prefix[b1] - prefix[b0]) / (b1 - b0) as u64) as u16,
            None => 0,
        };
        out.push(mean);
    }
    out
}

/// Strict total ordering matching the ascending-lag brute-force tie-breaker:
/// higher `score` wins; exact ties prefer smaller `|lag|`, then smaller (negative) `lag`.
#[inline]
fn is_better_lag(score: i128, lag: isize, best_score: i128, best_lag: isize) -> bool {
    score > best_score
        || (score == best_score
            && (lag.abs() < best_lag.abs()
                || (lag.abs() == best_lag.abs() && lag < best_lag)))
}

/// Exact integer dot product of two centered `u16` RMS slices (`((v << 2) - mean)` in
/// `[-262_140, +262_140]`), chunked into overflow-free `i64` accumulators before folding
/// into `i128` without allocating intermediate `Vec<i32>` buffers.
#[inline]
fn exact_dot_rms_i128(r: &[u16], r_mean: i32, t: &[u16], t_mean: i32) -> i128 {
    debug_assert_eq!(r.len(), t.len());
    const CHUNK: usize = 65_536;
    let mut dot: i128 = 0;
    for (rc, tc) in r.chunks(CHUNK).zip(t.chunks(CHUNK)) {
        let mut acc: i64 = 0;
        for (&rv, &tv) in rc.iter().zip(tc.iter()) {
            let r_c = ((rv as i32) << 2) - r_mean;
            let t_c = ((tv as i32) << 2) - t_mean;
            acc += r_c as i64 * t_c as i64;
        }
        dot += acc as i128;
    }
    dot
}

/// Exact normalized fixed-point correlation score (`[-1e9, +1e9]` ppb) at `lag`, using
/// `O(1)` `u64` prefix squared-energy norms and zero-allocation exact `i128` dot product.
#[inline]
fn exact_score_for_lag_u64(
    ref_rms: &[u16],
    ref_mean: i32,
    tgt_rms: &[u16],
    tgt_mean: i32,
    prefix_r: &[u64],
    prefix_t: &[u64],
    lag: isize,
) -> Option<i128> {
    let i_start = lag.max(0) as usize;
    let j_start = (-lag).max(0) as usize;
    let overlap = (ref_rms.len() - i_start).min(tgt_rms.len() - j_start);
    let norm_r = (prefix_r[i_start + overlap] - prefix_r[i_start]) as u128;
    let norm_t = (prefix_t[j_start + overlap] - prefix_t[j_start]) as u128;
    let denom = (norm_r * norm_t).isqrt();
    if denom == 0 {
        return None;
    }
    let dot = exact_dot_rms_i128(
        &ref_rms[i_start..i_start + overlap],
        ref_mean,
        &tgt_rms[j_start..j_start + overlap],
        tgt_mean,
    );
    Some((dot * 1_000_000_000i128) / denom as i128)
}

/// Pure `#![no_std]` IEEE-754 inverse square root (`1 / sqrt(x)`) with zero divisions:
/// bit-halved initial approximation followed by 4 Newton-Raphson iterations
/// (quadratically converges past full 53-bit `f64` precision).
#[inline]
fn inv_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f64::from_bits(0x5fe6_eb50_c7b5_37a9u64 - (x.to_bits() >> 1));
    for _ in 0..4 {
        y *= 1.5 - half_x * y * y;
    }
    y
}

/// Pure `#![no_std]` round-to-nearest integer conversion for finite `f64` dot estimates.
#[inline]
fn round_f64_to_i128(v: f64) -> i128 {
    if v >= 0.0 {
        (v + 0.5) as i128
    } else {
        (v - 0.5) as i128
    }
}

/// Builds quarter-wave cosine table `cos_q[k] = cos(2*pi*k / n)` for `k = 0..=n/4` using
/// pure `#![no_std]` coarse half-angle bisection (anchors every 32 entries) followed by
/// unit-step complex rotation within each 32-entry span (~15x fewer `inv_sqrt_f64` calls
/// with `< 4e-15` max error).
fn build_quarter_cos(n: usize) -> Vec<f64> {
    debug_assert!(n >= 4 && n.is_power_of_two());
    let q = n / 4;
    let mut cos_q = vec![0.0f64; q + 1];
    cos_q[0] = 1.0;
    cos_q[q] = 0.0;
    if q < 2 {
        return cos_q;
    }

    cos_q[q / 2] = core::f64::consts::FRAC_1_SQRT_2;
    let half_q = q / 2;

    if q <= 64 {
        let mut step = half_q;
        while step >= 2 {
            let half = step / 2;
            let mut i0 = 0;
            while i0 < half_q {
                let i1 = i0 + step;
                let mid = i0 + half;
                let cx = cos_q[i0] + cos_q[i1];
                let sx = cos_q[q - i0] + cos_q[q - i1];
                let inv_len = inv_sqrt_f64(cx * cx + sx * sx);
                cos_q[mid] = cx * inv_len;
                cos_q[q - mid] = sx * inv_len;
                i0 += step;
            }
            step = half;
        }
        return cos_q;
    }

    // 1. Bisect only down to coarse anchor stride `SEG = 32` (`<= q / 64` `inv_sqrt_f64` calls).
    const SEG: usize = 32;
    let mut step = half_q;
    while step > SEG {
        let half = step / 2;
        let mut i0 = 0;
        while i0 < half_q {
            let i1 = i0 + step;
            let mid = i0 + half;
            let cx = cos_q[i0] + cos_q[i1];
            let sx = cos_q[q - i0] + cos_q[q - i1];
            let inv_len = inv_sqrt_f64(cx * cx + sx * sx);
            cos_q[mid] = cx * inv_len;
            cos_q[q - mid] = sx * inv_len;
            i0 += step;
        }
        step = half;
    }

    // 2. Compute exact unit step `(dc, ds) = (cos(2*pi/n), sin(2*pi/n))` in `log2(q)` halvings.
    let mut dc = 0.0f64;
    let mut ds = 1.0f64;
    let mut m = q;
    while m > 1 {
        let cx = 1.0 + dc;
        let sx = ds;
        let inv_len = inv_sqrt_f64(cx * cx + sx * sx);
        dc = cx * inv_len;
        ds = sx * inv_len;
        m >>= 1;
    }

    // 3. Fill each 32-entry span from its exact anchor via complex rotation (zero `inv_sqrt`).
    let mut i0 = 0usize;
    while i0 < half_q {
        let mut c = cos_q[i0];
        let mut s = cos_q[q - i0];
        for j in 1..SEG {
            let nc = c * dc - s * ds;
            let ns = s * dc + c * ds;
            c = nc;
            s = ns;
            cos_q[i0 + j] = c;
            cos_q[q - (i0 + j)] = s;
        }
        i0 += SEG;
    }

    cos_q
}

/// Zero-bit-reversal Stockham auto-sort DIF Radix-4/2 forward complex FFT
/// (`e^{-i 2*pi*k*n / N}`) over split `re`/`im` buffers of power-of-two length `n >= 4`.
///
/// Twiddle factors are hoisted constant across every inner `j in 0..s` unit-stride SIMD loop,
/// with compile-time specialization for `s == 4` and multiplier-free final stages.
/// Returns `true` if the natural-order spectrum resides in `buf_*`, or `false` in `tmp_*`.
fn fft_forward_stockham(
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    tmp_re: &mut [f64],
    tmp_im: &mut [f64],
    cos_q: &[f64],
    table_n: usize,
) -> bool {
    let n = buf_re.len();
    debug_assert_eq!(buf_im.len(), n);
    debug_assert_eq!(tmp_re.len(), n);
    debug_assert_eq!(tmp_im.len(), n);
    debug_assert!(n >= 4 && n.is_power_of_two());
    let q_tbl = table_n / 4;
    assert!(cos_q.len() > q_tbl);

    let mut src_re: &mut [f64] = buf_re;
    let mut src_im: &mut [f64] = buf_im;
    let mut dst_re: &mut [f64] = tmp_re;
    let mut dst_im: &mut [f64] = tmp_im;
    let mut in_buf = true;

    // Stage 0 (`s = 1`, `m = n / 4`): linear sweep across the 4 quarters with `w` advancing
    // monotonically through `cos_q`.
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
        for (k, (yr, yi)) in dst_re
            .chunks_exact_mut(4)
            .zip(dst_im.chunks_exact_mut(4))
            .enumerate()
        {
            let a0r = x0r[k] + x2r[k];
            let a0i = x0i[k] + x2i[k];
            let a1r = x0r[k] - x2r[k];
            let a1i = x0i[k] - x2i[k];
            let a2r = x1r[k] + x3r[k];
            let a2i = x1i[k] + x3i[k];
            let a3r = x1r[k] - x3r[k];
            let a3i = x1i[k] - x3i[k];

            let w1r = cos_q[k1];
            let w1i = -cos_q[q_tbl - k1];
            k1 += tw_step;
            let w2r = w1r * w1r - w1i * w1i;
            let w2i = 2.0 * w1r * w1i;
            let w3r = w1r * w2r - w1i * w2i;
            let w3i = w1r * w2i + w1i * w2r;

            yr[0] = a0r + a2r;
            yi[0] = a0i + a2i;

            let t1r = a1r + a3i;
            let t1i = a1i - a3r;
            yr[1] = w1r * t1r - w1i * t1i;
            yi[1] = w1r * t1i + w1i * t1r;

            let t2r = a0r - a2r;
            let t2i = a0i - a2i;
            yr[2] = w2r * t2r - w2i * t2i;
            yi[2] = w2r * t2i + w2i * t2r;

            let t3r = a1r - a3i;
            let t3i = a1i + a3r;
            yr[3] = w3r * t3r - w3i * t3i;
            yi[3] = w3r * t3i + w3i * t3r;
        }
        core::mem::swap(&mut src_re, &mut dst_re);
        core::mem::swap(&mut src_im, &mut dst_im);
        in_buf = !in_buf;
    }

    // Subsequent Radix-4 stages (`s = 4, 16, 64, ...`, `m = n / (4 * s)`):
    // One `(w1, w2, w3)` tuple is hoisted in registers across all `s` contiguous elements.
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
            // Final Radix-4 stage (`k = 0` only): `w1 = w2 = w3 = 1` -> zero multiplies.
            let (y0r, rest) = dst_re.split_at_mut(s);
            let (y1r, rest) = rest.split_at_mut(s);
            let (y2r, y3r) = rest.split_at_mut(s);
            let (y0i, rest) = dst_im.split_at_mut(s);
            let (y1i, rest) = rest.split_at_mut(s);
            let (y2i, y3i) = rest.split_at_mut(s);
            for j in 0..s {
                let a0r = q0r[j] + q2r[j];
                let a0i = q0i[j] + q2i[j];
                let a1r = q0r[j] - q2r[j];
                let a1i = q0i[j] - q2i[j];
                let a2r = q1r[j] + q3r[j];
                let a2i = q1i[j] + q3i[j];
                let a3r = q1r[j] - q3r[j];
                let a3i = q1i[j] - q3i[j];
                y0r[j] = a0r + a2r;
                y0i[j] = a0i + a2i;
                y1r[j] = a1r + a3i;
                y1i[j] = a1i - a3r;
                y2r[j] = a0r - a2r;
                y2i[j] = a0i - a2i;
                y3r[j] = a1r - a3i;
                y3i[j] = a1i + a3r;
            }
        } else if s == 4 {
            // Compile-time specialized `s = 4` stage (zero `.unwrap()`, zero runtime loop setup).
            let tw_step = table_n / (m * 4);
            let mut k1 = 0usize;
            for (k, (out_r, out_i)) in dst_re
                .chunks_exact_mut(16)
                .zip(dst_im.chunks_exact_mut(16))
                .enumerate()
            {
                let off = k * 4;
                let x0r = &q0r[off..off + 4];
                let x1r = &q1r[off..off + 4];
                let x2r = &q2r[off..off + 4];
                let x3r = &q3r[off..off + 4];
                let x0i = &q0i[off..off + 4];
                let x1i = &q1i[off..off + 4];
                let x2i = &q2i[off..off + 4];
                let x3i = &q3i[off..off + 4];

                let w1r = cos_q[k1];
                let w1i = -cos_q[q_tbl - k1];
                k1 += tw_step;
                let w2r = w1r * w1r - w1i * w1i;
                let w2i = 2.0 * w1r * w1i;
                let w3r = w1r * w2r - w1i * w2i;
                let w3i = w1r * w2i + w1i * w2r;

                for j in 0..4 {
                    let a0r = x0r[j] + x2r[j];
                    let a0i = x0i[j] + x2i[j];
                    let a1r = x0r[j] - x2r[j];
                    let a1i = x0i[j] - x2i[j];
                    let a2r = x1r[j] + x3r[j];
                    let a2i = x1i[j] + x3i[j];
                    let a3r = x1r[j] - x3r[j];
                    let a3i = x1i[j] - x3i[j];

                    out_r[j] = a0r + a2r;
                    out_i[j] = a0i + a2i;

                    let t1r = a1r + a3i;
                    let t1i = a1i - a3r;
                    out_r[4 + j] = w1r * t1r - w1i * t1i;
                    out_i[4 + j] = w1r * t1i + w1i * t1r;

                    let t2r = a0r - a2r;
                    let t2i = a0i - a2i;
                    out_r[8 + j] = w2r * t2r - w2i * t2i;
                    out_i[8 + j] = w2r * t2i + w2i * t2r;

                    let t3r = a1r - a3i;
                    let t3i = a1i + a3r;
                    out_r[12 + j] = w3r * t3r - w3i * t3i;
                    out_i[12 + j] = w3r * t3i + w3i * t3r;
                }
            }
        } else {
            let tw_step = table_n / (m * 4);
            let mut k1 = 0usize;
            for (k, (out_r, out_i)) in dst_re
                .chunks_exact_mut(4 * s)
                .zip(dst_im.chunks_exact_mut(4 * s))
                .enumerate()
            {
                let off = k * s;
                let x0r = &q0r[off..off + s];
                let x1r = &q1r[off..off + s];
                let x2r = &q2r[off..off + s];
                let x3r = &q3r[off..off + s];
                let x0i = &q0i[off..off + s];
                let x1i = &q1i[off..off + s];
                let x2i = &q2i[off..off + s];
                let x3i = &q3i[off..off + s];

                let (y0r, rest) = out_r.split_at_mut(s);
                let (y1r, rest) = rest.split_at_mut(s);
                let (y2r, y3r) = rest.split_at_mut(s);
                let (y0i, rest) = out_i.split_at_mut(s);
                let (y1i, rest) = rest.split_at_mut(s);
                let (y2i, y3i) = rest.split_at_mut(s);

                let w1r = cos_q[k1];
                let w1i = -cos_q[q_tbl - k1];
                k1 += tw_step;
                let w2r = w1r * w1r - w1i * w1i;
                let w2i = 2.0 * w1r * w1i;
                let w3r = w1r * w2r - w1i * w2i;
                let w3i = w1r * w2i + w1i * w2r;

                for j in 0..s {
                    let a0r = x0r[j] + x2r[j];
                    let a0i = x0i[j] + x2i[j];
                    let a1r = x0r[j] - x2r[j];
                    let a1i = x0i[j] - x2i[j];
                    let a2r = x1r[j] + x3r[j];
                    let a2i = x1i[j] + x3i[j];
                    let a3r = x1r[j] - x3r[j];
                    let a3i = x1i[j] - x3i[j];

                    y0r[j] = a0r + a2r;
                    y0i[j] = a0i + a2i;

                    let t1r = a1r + a3i;
                    let t1i = a1i - a3r;
                    y1r[j] = w1r * t1r - w1i * t1i;
                    y1i[j] = w1r * t1i + w1i * t1r;

                    let t2r = a0r - a2r;
                    let t2i = a0i - a2i;
                    y2r[j] = w2r * t2r - w2i * t2i;
                    y2i[j] = w2r * t2i + w2i * t2r;

                    let t3r = a1r - a3i;
                    let t3i = a1i + a3r;
                    y3r[j] = w3r * t3r - w3i * t3i;
                    y3i[j] = w3r * t3i + w3i * t3r;
                }
            }
        }
        core::mem::swap(&mut src_re, &mut dst_re);
        core::mem::swap(&mut src_im, &mut dst_im);
        in_buf = !in_buf;
        s *= 4;
    }

    // Odd log2(n): final multiplier-free Radix-2 stage (`s = n / 2, m = 1, w = 1`).
    if s < n {
        debug_assert_eq!(s * 2, n);
        let (x0r, x1r) = src_re.split_at(s);
        let (x0i, x1i) = src_im.split_at(s);
        let (y0r, y1r) = dst_re.split_at_mut(s);
        let (y0i, y1i) = dst_im.split_at_mut(s);
        for j in 0..s {
            y0r[j] = x0r[j] + x1r[j];
            y0i[j] = x0i[j] + x1i[j];
            y1r[j] = x0r[j] - x1r[j];
            y1i[j] = x0i[j] - x1i[j];
        }
        in_buf = !in_buf;
    }

    in_buf
}

/// Cost-model power-of-two FFT block size selector minimizing total forward + inverse
/// butterfly + load/unpack work across all blocks.
#[inline]
fn choose_fft_block_size(t_eff: usize, span: usize) -> usize {
    let min_b = span.saturating_add(1).max(8).next_power_of_two();
    let single_b = t_eff.saturating_add(span).max(8).next_power_of_two();
    let max_b = single_b.min(65_536).max(min_b);

    let mut best_b = max_b;
    let mut best_cost = u128::MAX;
    let mut b = min_b;
    while b <= max_b {
        let step = b - span;
        if step * 4 >= b || b == max_b {
            let num_blocks = t_eff.div_ceil(step) as u128;
            let log_b = b.trailing_zeros() as u128;
            // Include `+ 2` per block to account for O(B) load + spectral unpack traffic.
            let fft_work =
                num_blocks * (b as u128) * (log_b + 2) + ((b / 2) as u128) * (log_b - 1);
            let cache_num = if b > 32_768 { 103 } else { 100 };
            let cost = fft_work * cache_num / 100;
            if cost < best_cost {
                best_cost = cost;
                best_b = b;
            }
        }
        if b == max_b {
            break;
        }
        b <<= 1;
    }
    best_b
}

/// Direct exact `i128` cross-correlation search over `lag_lo..=lag_hi` (used for tiny
/// inputs where FFT setup overhead outweighs direct evaluation).
#[allow(clippy::too_many_arguments)]
fn sync_offset_direct_u64(
    ref_rms: &[u16],
    ref_mean: i32,
    tgt_rms: &[u16],
    tgt_mean: i32,
    prefix_r: &[u64],
    prefix_t: &[u64],
    lag_lo: isize,
    lag_hi: isize,
) -> isize {
    let mut best_lag: isize = 0;
    let mut best_score: i128 = i128::MIN;
    for lag in lag_lo..=lag_hi {
        if let Some(score) = exact_score_for_lag_u64(
            ref_rms, ref_mean, tgt_rms, tgt_mean, prefix_r, prefix_t, lag,
        ) {
            if is_better_lag(score, lag, best_score, best_lag) {
                best_score = score;
                best_lag = lag;
            }
        }
    }
    best_lag
}

/// Block overlap-accumulate 2-for-1 real-input FFT cross-correlation with:
/// - single cache-line-staggered scratch allocation (eliminating L1 power-of-two aliasing
///   and multi-`mmap` page faults),
/// - zero-allocation on-the-fly `u16 -> centered f64` loading,
/// - native `u64` prefix energy norms (eliminating `__floatuntidf` software calls),
/// - division-free Pass 1a scouting + interval-certified Pass 1b + exact `i128` Pass 2.
#[allow(clippy::too_many_arguments)]
fn sync_offset_fft_blocked_u64(
    ref_rms: &[u16],
    ref_mean: i32,
    tgt_rms: &[u16],
    tgt_mean: i32,
    prefix_r: &[u64],
    prefix_t: &[u64],
    acc_r: u64,
    acc_t: u64,
    lag_lo: isize,
    lag_hi: isize,
    block_b: usize,
) -> isize {
    let r_eff = ref_rms.len();
    let t_eff = tgt_rms.len();
    let span = (lag_hi - lag_lo) as usize;
    debug_assert!(block_b >= 8 && block_b.is_power_of_two() && block_b > span);

    let step = block_b - span;
    let half_b = block_b / 2;
    let q = block_b / 4;

    // Exact IEEE-754 power-of-two balancing (`scale_b = 2^shift`) brings `||tgt||_2` within
    // ~2x of `||ref||_2` inside the 2-for-1 forward FFT without introducing mantissa rounding.
    let shift: i32 = (acc_r.ilog2() as i32 - acc_t.ilog2() as i32) / 2;
    let scale_b = f64::from_bits(((1023 + shift) as u64) << 52);
    let inv_scale = f64::from_bits(((1023 - shift) as u64) << 52);

    let cos_q = build_quarter_cos(block_b);

    // Single padded scratch buffer with 128-byte (16 x f64) cache-line stagger between the
    // 4 FFT buffers (`buf_re`, `buf_im`, `tmp_re`, `tmp_im`) plus `acc_re`, `acc_im`.
    const PAD: usize = 16;
    let stride = block_b + PAD;
    let acc_stride = half_b + 1 + PAD;
    let mut scratch = vec![0.0f64; stride * 4 + acc_stride * 2];
    let (s0, rest) = scratch.split_at_mut(stride);
    let (s1, rest) = rest.split_at_mut(stride);
    let (s2, rest) = rest.split_at_mut(stride);
    let (s3, rest) = rest.split_at_mut(stride);
    let (sa0, sa1) = rest.split_at_mut(acc_stride);
    let buf_re = &mut s0[..block_b];
    let buf_im = &mut s1[..block_b];
    let tmp_re = &mut s2[..block_b];
    let tmp_im = &mut s3[..block_b];
    let acc_re = &mut sa0[..half_b + 1];
    let acc_im = &mut sa1[..half_b + 1];

    let mut num_blocks: usize = 0;
    let mut p: usize = 0;
    while p < t_eff {
        let r_origin = p as isize + lag_lo;
        if r_origin >= r_eff as isize {
            break;
        }
        num_blocks += 1;
        if r_origin >= 0 {
            let r_start = r_origin as usize;
            let copy_len = (r_eff - r_start).min(block_b);
            for (dst, &src) in buf_re[..copy_len]
                .iter_mut()
                .zip(&ref_rms[r_start..r_start + copy_len])
            {
                *dst = (((src as i32) << 2) - ref_mean) as f64;
            }
            buf_re[copy_len..].fill(0.0);
        } else {
            let n_zero = (-r_origin) as usize;
            if n_zero < block_b {
                buf_re[..n_zero].fill(0.0);
                let copy_len = r_eff.min(block_b - n_zero);
                for (dst, &src) in buf_re[n_zero..n_zero + copy_len]
                    .iter_mut()
                    .zip(&ref_rms[..copy_len])
                {
                    *dst = (((src as i32) << 2) - ref_mean) as f64;
                }
                buf_re[n_zero + copy_len..].fill(0.0);
            } else {
                buf_re.fill(0.0);
            }
        }

        let t_copy = (t_eff - p).min(step);
        for (dst, &src) in buf_im[..t_copy]
            .iter_mut()
            .zip(&tgt_rms[p..p + t_copy])
        {
            *dst = ((((src as i32) << 2) - tgt_mean) as f64) * scale_b;
        }
        buf_im[t_copy..].fill(0.0);

        let res_in_buf = fft_forward_stockham(buf_re, buf_im, tmp_re, tmp_im, &cos_q, block_b);
        let (z_re, z_im): (&[f64], &[f64]) = if res_in_buf {
            (buf_re, buf_im)
        } else {
            (tmp_re, tmp_im)
        };

        // Unpack `4 * A[k] * conj(B[k])` for `k = 0..=half_b` and accumulate across blocks.
        acc_re[0] += 4.0 * z_re[0] * z_im[0];
        acc_re[half_b] += 4.0 * z_re[half_b] * z_im[half_b];
        let z_lo_re = &z_re[1..half_b];
        let z_lo_im = &z_im[1..half_b];
        let z_hi_re = &z_re[half_b + 1..block_b];
        let z_hi_im = &z_im[half_b + 1..block_b];
        for ((((&r1, &x1), (&r2, &x2)), ar_dst), ai_dst) in z_lo_re
            .iter()
            .zip(z_lo_im.iter())
            .zip(z_hi_re.iter().rev().zip(z_hi_im.iter().rev()))
            .zip(acc_re[1..half_b].iter_mut())
            .zip(acc_im[1..half_b].iter_mut())
        {
            let ar2 = r1 + r2;
            let ai2 = x1 - x2;
            let br2 = x1 + x2;
            let bi2 = r2 - r1;
            *ar_dst += ar2 * br2 + ai2 * bi2;
            *ai_dst += ai2 * br2 - ar2 * bi2;
        }

        p += step;
    }

    // Single half-size (`B / 2`) real inverse FFT via forward `DFT_{B/2}` on `2 * conj(Y)`.
    for k in 0..=q {
        let mk = half_b - k;
        let er = acc_re[k] + acc_re[mk];
        let ei = acc_im[k] - acc_im[mk];
        let or = acc_re[k] - acc_re[mk];
        let oi = acc_im[k] + acc_im[mk];
        let c = cos_q[k];
        let s = cos_q[q - k];
        buf_re[k] = er - s * or - c * oi;
        buf_im[k] = -(ei + c * or - s * oi);
    }
    for k in (q + 1)..half_b {
        let mk = half_b - k;
        let er = acc_re[k] + acc_re[mk];
        let ei = acc_im[k] - acc_im[mk];
        let or = acc_re[k] - acc_re[mk];
        let oi = acc_im[k] + acc_im[mk];
        let c = -cos_q[mk];
        let s = cos_q[k - q];
        buf_re[k] = er - s * or - c * oi;
        buf_im[k] = -(ei + c * or - s * oi);
    }
    let out_in_buf = fft_forward_stockham(
        &mut buf_re[..half_b],
        &mut buf_im[..half_b],
        &mut tmp_re[..half_b],
        &mut tmp_im[..half_b],
        &cos_q,
        block_b,
    );
    let (out_re, out_im): (&[f64], &[f64]) = if out_in_buf {
        (&buf_re[..half_b], &buf_im[..half_b])
    } else {
        (&tmp_re[..half_b], &tmp_im[..half_b])
    };

    let out_scale = inv_scale / (4.0 * block_b as f64);

    let energy_geom =
        ((acc_r as u128).isqrt() + 1).saturating_mul((acc_t as u128).isqrt() + 1);
    let block_mult = (1 + num_blocks / 64) as u128;
    let dot_err_bound: u128 = (energy_geom / 100_000_000_000u128)
        .saturating_mul(block_mult)
        .saturating_add(16);
    let dot_err_scaled: u128 = dot_err_bound.saturating_mul(1_000_000_000u128);
    let dot_err_f64: f64 = (dot_err_bound as f64) * (1.0 + 1e-12) + 2.0;

    let dot_at = |s: usize| -> f64 {
        if (s & 1) == 0 {
            out_re[s >> 1] * out_scale
        } else {
            -out_im[s >> 1] * out_scale
        }
    };

    let norms_at = |lag: isize| -> (u64, u64) {
        let i_start = lag.max(0) as usize;
        let j_start = (-lag).max(0) as usize;
        let overlap = (r_eff - i_start).min(t_eff - j_start);
        let norm_r = prefix_r[i_start + overlap] - prefix_r[i_start];
        let norm_t = prefix_t[j_start + overlap] - prefix_t[j_start];
        (norm_r, norm_t)
    };

    let score_interval = |s: usize, norm_r: u64, norm_t: u64| -> Option<(i128, i128)> {
        let denom = ((norm_r as u128) * (norm_t as u128)).isqrt();
        if denom == 0 {
            return None;
        }
        let dot_approx = round_f64_to_i128(dot_at(s));
        let score_mid = (dot_approx * 1_000_000_000i128) / denom as i128;
        let err_ppb = if dot_err_scaled < denom {
            1i128
        } else {
            (dot_err_scaled / denom + 1) as i128
        };
        let lo = (score_mid - err_ppb).max(-1_000_000_000);
        let hi = (score_mid + err_ppb).min(1_000_000_000);
        Some((lo, hi))
    };

    // Pass 1a: division-free pure-`f64` scout (native `u64 as f64`, cross-multiplied
    // comparison eliminates `O(span)` `fdiv`s, only dividing on the ~O(log span) new maxima).
    let mut scout_best_r2: f64 = -2.0;
    let mut scout_s: Option<usize> = None;
    for s in 0..=span {
        let lag = lag_lo + s as isize;
        let (norm_r, norm_t) = norms_at(lag);
        if norm_r == 0 || norm_t == 0 {
            continue;
        }
        let d = dot_at(s);
        let signed_d2 = if d >= 0.0 { d * d } else { -(d * d) };
        let denom_sq = (norm_r as f64) * (norm_t as f64);
        if signed_d2 > scout_best_r2 * denom_sq {
            scout_best_r2 = signed_d2 / denom_sq;
            scout_s = Some(s);
        }
    }

    let Some(s_init) = scout_s else {
        return 0;
    };

    // Pass 1b: seed `(best_lo, best_lag)` from `s_init`, then sweep all other lags using a
    // mathematically sound `f64` rejection filter with native `u64 -> f64` conversion.
    let init_lag = lag_lo + s_init as isize;
    let (init_nr, init_nt) = norms_at(init_lag);
    let Some((mut best_lo, init_hi)) = score_interval(s_init, init_nr, init_nt) else {
        return 0;
    };
    let mut best_lag: isize = init_lag;
    let mut top1_hi: i128 = init_hi;
    let mut top1_hi_lag: isize = init_lag;
    let mut top2_hi: i128 = i128::MIN;

    let safe_thresh_sq = |floor_ppb: i128| -> f64 {
        let t = (floor_ppb - 4) as f64 * 1e-9 * 0.999_999;
        t * t
    };
    let mut thresh_sq_safe = if best_lo > 4 {
        safe_thresh_sq(best_lo)
    } else {
        0.0
    };

    for s in 0..=span {
        if s == s_init {
            continue;
        }
        let lag = lag_lo + s as isize;
        let (norm_r, norm_t) = norms_at(lag);
        if norm_r == 0 || norm_t == 0 {
            continue;
        }
        if best_lo > 4 {
            let dot_up = dot_at(s) + dot_err_f64;
            if dot_up <= 0.0 {
                continue;
            }
            let prod = (norm_r as f64) * (norm_t as f64);
            if prod >= 1e14 && prod.is_finite() && dot_up * dot_up < thresh_sq_safe * prod {
                continue;
            }
        }
        let Some((lo, hi)) = score_interval(s, norm_r, norm_t) else {
            continue;
        };
        if is_better_lag(lo, lag, best_lo, best_lag) {
            best_lo = lo;
            best_lag = lag;
            if best_lo > 4 {
                thresh_sq_safe = safe_thresh_sq(best_lo);
            }
        }
        if hi > top1_hi {
            top2_hi = top1_hi;
            top1_hi = hi;
            top1_hi_lag = lag;
        } else if hi > top2_hi {
            top2_hi = hi;
        }
    }

    let max_other_hi = if best_lag == top1_hi_lag {
        top2_hi
    } else {
        top1_hi
    };

    if best_lo > max_other_hi {
        return best_lag;
    }

    // Pass 2a: exact `i128` score of `best_lag` first to tighten the lower floor.
    let mut exact_best_score = exact_score_for_lag_u64(
        ref_rms, ref_mean, tgt_rms, tgt_mean, prefix_r, prefix_t, best_lag,
    )
    .unwrap_or(i128::MIN);
    let mut exact_best_lag = best_lag;

    if exact_best_score >= best_lo && exact_best_score > max_other_hi {
        return exact_best_lag;
    }

    // Pass 2b: collect remaining contenders, sort best-first, and branch-and-bound.
    let exact_thresh_sq = if exact_best_score > 4 {
        safe_thresh_sq(exact_best_score)
    } else {
        0.0
    };
    let mut contenders: Vec<(i128, isize)> = Vec::new();
    for s in 0..=span {
        let lag = lag_lo + s as isize;
        if lag == exact_best_lag {
            continue;
        }
        let (norm_r, norm_t) = norms_at(lag);
        if norm_r == 0 || norm_t == 0 {
            continue;
        }
        if exact_best_score > 4 {
            let dot_up = dot_at(s) + dot_err_f64;
            if dot_up <= 0.0 {
                continue;
            }
            let prod = (norm_r as f64) * (norm_t as f64);
            if prod >= 1e14 && prod.is_finite() && dot_up * dot_up < exact_thresh_sq * prod {
                continue;
            }
        }
        let Some((_, hi)) = score_interval(s, norm_r, norm_t) else {
            continue;
        };
        if is_better_lag(hi, lag, exact_best_score, exact_best_lag) {
            contenders.push((hi, lag));
        }
    }

    contenders.sort_unstable_by(|&(ha, la), &(hb, lb)| {
        hb.cmp(&ha)
            .then_with(|| la.abs().cmp(&lb.abs()))
            .then_with(|| la.cmp(&lb))
    });

    for (hi, lag) in contenders {
        if !is_better_lag(hi, lag, exact_best_score, exact_best_lag) {
            break;
        }
        if let Some(score) = exact_score_for_lag_u64(
            ref_rms, ref_mean, tgt_rms, tgt_mean, prefix_r, prefix_t, lag,
        ) {
            if is_better_lag(score, lag, exact_best_score, exact_best_lag) {
                exact_best_score = score;
                exact_best_lag = lag;
            }
        }
    }

    exact_best_lag
}

/// Fallback `u128`-prefix path for astronomically long envelopes (`> 260_000_000` buckets,
/// i.e. > 30 days at 10 ms/bucket) where `sum(c^2)` could exceed `u64::MAX`.
#[allow(clippy::too_many_arguments)]
fn sync_offset_direct_u128(
    ref_rms: &[u16],
    ref_mean: i32,
    tgt_rms: &[u16],
    tgt_mean: i32,
    lag_lo: isize,
    lag_hi: isize,
) -> isize {
    let mut prefix_r = Vec::with_capacity(ref_rms.len() + 1);
    prefix_r.push(0u128);
    let mut acc_r = 0u128;
    for &v in ref_rms {
        let c = (((v as i32) << 2) - ref_mean) as i64;
        acc_r += (c * c) as u128;
        prefix_r.push(acc_r);
    }
    let mut prefix_t = Vec::with_capacity(tgt_rms.len() + 1);
    prefix_t.push(0u128);
    let mut acc_t = 0u128;
    for &v in tgt_rms {
        let c = (((v as i32) << 2) - tgt_mean) as i64;
        acc_t += (c * c) as u128;
        prefix_t.push(acc_t);
    }
    if acc_r == 0 || acc_t == 0 {
        return 0;
    }
    let mut best_lag = 0isize;
    let mut best_score = i128::MIN;
    for lag in lag_lo..=lag_hi {
        let i_start = lag.max(0) as usize;
        let j_start = (-lag).max(0) as usize;
        let overlap = (ref_rms.len() - i_start).min(tgt_rms.len() - j_start);
        let norm_r = prefix_r[i_start + overlap] - prefix_r[i_start];
        let norm_t = prefix_t[j_start + overlap] - prefix_t[j_start];
        let denom = (norm_r * norm_t).isqrt();
        if denom == 0 {
            continue;
        }
        let dot = exact_dot_rms_i128(
            &ref_rms[i_start..i_start + overlap],
            ref_mean,
            &tgt_rms[j_start..j_start + overlap],
            tgt_mean,
        );
        let score = (dot * 1_000_000_000i128) / denom as i128;
        if is_better_lag(score, lag, best_score, best_lag) {
            best_score = score;
            best_lag = lag;
        }
    }
    best_lag
}

/// Finds the lag in `[-max_lag_us, +max_lag_us]` maximizing normalized integer
/// cross-correlation between mean-centered `reference` and `target` RMS envelopes.
///
/// Sign convention matches [`crate::Timeline`] clip placement: a returned `offset` means an
/// acoustic event at `t_tgt` in `target` corresponds to `t_ref = t_tgt + offset` in
/// `reference` (so placing `target` at timeline `at = offset` aligns external mic audio
/// with a camera clip starting at `0`).
pub fn sync_offset_by_envelope(
    reference: &LevelEnvelope,
    target: &LevelEnvelope,
    max_lag_us: Micros,
) -> Micros {
    if reference.rms.len() < 2
        || target.rms.len() < 2
        || reference.bucket_us <= 0
        || target.bucket_us <= 0
    {
        return 0;
    }

    let step_us = reference.bucket_us.min(target.bucket_us);
    let ref_cow;
    let tgt_cow;
    let ref_rms: &[u16] = if reference.bucket_us == step_us {
        &reference.rms
    } else {
        ref_cow = resample_rms(reference, step_us);
        &ref_cow
    };
    let tgt_rms: &[u16] = if target.bucket_us == step_us {
        &target.rms
    } else {
        tgt_cow = resample_rms(target, step_us);
        &tgt_cow
    };

    if ref_rms.len() < 2 || tgt_rms.len() < 2 {
        return 0;
    }

    let min_overlap = (ref_rms.len().min(tgt_rms.len()) / 4).max(2);
    let max_lag_steps = ((max_lag_us.max(0) / step_us) as u64)
        .min(ref_rms.len().max(tgt_rms.len()) as u64) as isize;
    let lag_lo = -(max_lag_steps.min((tgt_rms.len() - min_overlap) as isize));
    let lag_hi = max_lag_steps.min((ref_rms.len() - min_overlap) as isize);
    if lag_lo > lag_hi {
        return 0;
    }

    // Scale by 4 before integer mean subtraction to preserve quarter-LSB mean precision.
    let ref_sum: u64 = ref_rms.iter().map(|&v| v as u64).sum::<u64>() * 4;
    let tgt_sum: u64 = tgt_rms.iter().map(|&v| v as u64).sum::<u64>() * 4;
    let ref_mean_i32 = (ref_sum / ref_rms.len() as u64) as i32;
    let tgt_mean_i32 = (tgt_sum / tgt_rms.len() as u64) as i32;

    // Only indices `< r_eff` and `< t_eff` can participate in any lag in `[lag_lo, lag_hi]`.
    let r_eff = ref_rms.len().min((tgt_rms.len() as isize + lag_hi) as usize);
    let t_eff = tgt_rms.len().min((ref_rms.len() as isize - lag_lo) as usize);
    let ref_slice = &ref_rms[..r_eff];
    let tgt_slice = &tgt_rms[..t_eff];

    // `|c| <= 262_140` => `c^2 <= 6.872e10`, so `260_000_000` buckets fits strictly in `u64`.
    const MAX_U64_PREFIX_LEN: usize = 260_000_000;
    if r_eff > MAX_U64_PREFIX_LEN || t_eff > MAX_U64_PREFIX_LEN {
        let best_lag = sync_offset_direct_u128(
            ref_slice,
            ref_mean_i32,
            tgt_slice,
            tgt_mean_i32,
            lag_lo,
            lag_hi,
        );
        return best_lag as Micros * step_us;
    }

    // Build `u64` prefix squared-energy norms directly from `&[u16]` (zero `Vec<i32>` alloc!).
    let mut prefix_r = Vec::with_capacity(r_eff + 1);
    prefix_r.push(0u64);
    let mut acc_r: u64 = 0;
    prefix_r.extend(ref_slice.iter().map(|&v| {
        let c = (((v as i32) << 2) - ref_mean_i32) as i64;
        acc_r += (c * c) as u64;
        acc_r
    }));

    let mut prefix_t = Vec::with_capacity(t_eff + 1);
    prefix_t.push(0u64);
    let mut acc_t: u64 = 0;
    prefix_t.extend(tgt_slice.iter().map(|&v| {
        let c = (((v as i32) << 2) - tgt_mean_i32) as i64;
        acc_t += (c * c) as u64;
        acc_t
    }));

    if acc_r == 0 || acc_t == 0 {
        return 0;
    }

    let span = (lag_hi - lag_lo) as usize;
    let num_lags = span + 1;
    let k_eff = r_eff.max(t_eff);

    let best_lag = if num_lags <= 4 || (num_lags as u128) * (k_eff as u128) <= 16_384 {
        sync_offset_direct_u64(
            ref_slice,
            ref_mean_i32,
            tgt_slice,
            tgt_mean_i32,
            &prefix_r,
            &prefix_t,
            lag_lo,
            lag_hi,
        )
    } else {
        let block_b = choose_fft_block_size(t_eff, span);
        sync_offset_fft_blocked_u64(
            ref_slice,
            ref_mean_i32,
            tgt_slice,
            tgt_mean_i32,
            &prefix_r,
            &prefix_t,
            acc_r,
            acc_t,
            lag_lo,
            lag_hi,
            block_b,
        )
    };

    best_lag as Micros * step_us
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    /// Deterministic integer triangle-wave oscillator at `freq_hz` with peak `amp`
    /// (`0..=32767`) — pure integer `#![no_std]` test signal synthesis!
    fn synth_triangle_tone(
        out: &mut [i16],
        sample_rate: u32,
        freq_hz: u32,
        amp: i32,
        phase_num: u64,
    ) {
        let sr = sample_rate as u64;
        let f = freq_hz.max(1) as u64;
        for (i, s) in out.iter_mut().enumerate() {
            // Phase `p` in `0..4*sr` per cycle.
            let p = ((i as u64 * 4 * f) + phase_num) % (4 * sr);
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

    /// Deterministic xorshift32 pseudo-noise bounded to `±amp`.
    fn add_room_noise(out: &mut [i16], amp: i16, mut seed: u32) {
        if amp <= 0 {
            return;
        }
        let span = (amp as i32) * 2 + 1;
        for s in out.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let n = (seed % span as u32) as i32 - amp as i32;
            *s = (*s as i32 + n).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }

    fn word(text: &str, start: Micros, end: Micros) -> Word {
        Word {
            text: String::from(text),
            source: Range::new(start, end),
        }
    }

    // ------------------------------------------------------------------------
    // 1. LevelEnvelope & Adaptive Room-Tone Floor Tests
    // ------------------------------------------------------------------------

    #[test]
    fn adaptive_noise_floor_quiet_vs_noisy_rooms_and_extremes() {
        let sr = 16_000u32;
        let bucket_us = 10_000; // 10 ms -> 160 samples/bucket

        // Pure digital silence clamps to `32` rather than collapsing to `0`.
        let silent = vec![0i16; sr as usize * 2];
        let env_silent = LevelEnvelope::from_mono_i16(&silent, sr, bucket_us);
        assert_eq!(env_silent.rms.len(), 200);
        assert_eq!(env_silent.noise_floor(), 32);
        assert_eq!(env_silent.speech_threshold(), 400);

        // `i16::MIN` (-32768) must never overflow `abs` and yields exact 32768 RMS/peak.
        let full_scale = vec![i16::MIN; 320];
        let env_fs = LevelEnvelope::from_mono_i16(&full_scale, sr, bucket_us);
        assert_eq!(env_fs.rms, vec![32768, 32768]);
        assert_eq!(env_fs.peak, vec![32768, 32768]);

        // Quiet studio room (~60 peak noise) with loud speech bursts (70% speech, 30% pauses).
        let mut quiet_room = vec![0i16; sr as usize * 4]; // 4s = 400 buckets
        add_room_noise(&mut quiet_room, 90, 0x1234_5678);
        synth_triangle_tone(&mut quiet_room[0..sr as usize], sr, 180, 6000, 0);
        synth_triangle_tone(
            &mut quiet_room[(sr as usize * 3 / 2)..(sr as usize * 7 / 2)],
            sr,
            210,
            6500,
            0,
        );
        let env_quiet = LevelEnvelope::from_mono_i16(&quiet_room, sr, bucket_us);

        // Noisy HVAC room (~900 peak noise) with the same speech layout.
        let mut noisy_room = vec![0i16; sr as usize * 4];
        add_room_noise(&mut noisy_room, 900, 0xDEAD_BEEF);
        synth_triangle_tone(&mut noisy_room[0..sr as usize], sr, 180, 6000, 0);
        synth_triangle_tone(
            &mut noisy_room[(sr as usize * 3 / 2)..(sr as usize * 7 / 2)],
            sr,
            210,
            6500,
            0,
        );
        let env_noisy = LevelEnvelope::from_mono_i16(&noisy_room, sr, bucket_us);

        let floor_q = env_quiet.noise_floor();
        let floor_n = env_noisy.noise_floor();
        assert!(
            (40..=80).contains(&floor_q),
            "expected quiet floor ~52, got {floor_q}"
        );
        assert!(
            (450..=600).contains(&floor_n),
            "expected noisy floor ~520, got {floor_n}"
        );
        assert!(env_noisy.speech_threshold() > env_quiet.speech_threshold() * 3);

        // Query helpers `max_peak_in` and `mean_rms_in` distinguish speech vs room-tone gap.
        let speech_rms = env_quiet.mean_rms_in(Range::new(100_000, 900_000));
        let gap_rms = env_quiet.mean_rms_in(Range::new(1_100_000, 1_400_000));
        assert!(speech_rms > 3000, "speech_rms={speech_rms}");
        assert!(gap_rms < 100, "gap_rms={gap_rms}");
        assert!(env_quiet.max_peak_in(Range::new(100_000, 900_000)) >= 5900);
    }

    // ------------------------------------------------------------------------
    // 2. Room-Tone Valley Snapping & Audible-Edge Refusal Tests
    // ------------------------------------------------------------------------

    #[test]
    fn snap_cut_places_edges_on_exact_quiet_frames_and_never_leaks_cut_word() {
        // 30 fps (`frame_idx * 1_000_000 / 30`), 10 ms envelope buckets over 2.0 s.
        let bucket_us = 10_000;
        let mut rms = vec![50u16; 200];
        let mut peak = vec![80u16; 200];

        // Kept word 1: `0..490ms` (`0..49`).
        for b in 0..49 {
            rms[b] = 3200;
            peak[b] = 5500;
        }
        // Pre-cut room-tone pause: `490ms..620ms` (`49..62`), with deepest valley `38`
        // around `560ms..580ms` (near frame 17 = `566_666` µs!).
        for b in 49..62 {
            rms[b] = 110;
        }
        rms[55] = 38;
        rms[56] = 38;
        rms[57] = 38;

        // Filler word `"um"` to remove: `620ms..910ms` (`62..91`).
        for b in 62..91 {
            rms[b] = 3600;
            peak[b] = 6000;
        }

        // Post-cut room-tone pause: `910ms..1050ms` (`91..105`), deepest valley `40`
        // around `990ms..1010ms` (frame 30 = `1_000_000` µs!).
        for b in 91..105 {
            rms[b] = 115;
        }
        rms[99] = 40;
        rms[100] = 40;

        // Kept word 2: `1050ms..1800ms` (`105..180`).
        for b in 105..180 {
            rms[b] = 3400;
            peak[b] = 5800;
        }

        let env = LevelEnvelope {
            bucket_us,
            rms,
            peak,
        };

        // Raw `Transcript::cut_words`-style cut: starts right at `"um"` onset (`620_000`,
        // where naive inward rounding to frame 19 = `633_333` would leak 13.3ms of `"um"`!)
        // and ends slightly inside `"um"` tail (`905_000`, where naive inward floor to
        // frame 27 = `900_000` would leak 5ms of `"um"`!).
        let raw_cut = SourceCut {
            media: 1,
            range: Range::new(620_000, 905_000),
        };

        let (snapped_cut, report) =
            snap_cut_to_quiet_frames(&env, 30, 1, raw_cut, 150_000).expect("should snap cleanly");

        // Verify exact whole-frame alignment at 30 fps (`frame_idx * 1_000_000 / 30`).
        let s_frame = floor_frame_idx(snapped_cut.range.start, 30, 1);
        let e_frame = floor_frame_idx(snapped_cut.range.end, 30, 1);
        assert_eq!(snapped_cut.range.start, frame_time_us(s_frame, 30, 1));
        assert_eq!(snapped_cut.range.end, frame_time_us(e_frame, 30, 1));

        // Must sit strictly inside the two quiet valleys (`490ms..=620ms` and `910ms..=1050ms`)
        // so ZERO microseconds of `"um"` (`620ms..910ms`) survive and neither neighbor word is clipped!
        assert_eq!(snapped_cut.range.start, 566_666); // frame 17 in deepest valley!
        assert_eq!(snapped_cut.range.end, 1_000_000); // frame 30 in deepest valley!
        assert_eq!(
            report.start_moved_us,
            snapped_cut.range.start - raw_cut.range.start
        );
        assert_eq!(
            report.end_moved_us,
            snapped_cut.range.end - raw_cut.range.end
        );
    }

    #[test]
    fn snap_cut_refuses_audible_edge_in_continuous_speech() {
        let bucket_us = 10_000;
        // 30% room tone (`50`) at the end so noise_floor = 50 (`quiet_threshold = 180`),
        // and continuous loud monologue (`3000`) throughout `0..1_400_000`.
        let mut rms = vec![3000u16; 200];
        for r in &mut rms[140..200] {
            *r = 50;
        }
        let env = LevelEnvelope {
            bucket_us,
            peak: rms.clone(),
            rms,
        };

        // Start edge at `500_000` sits inside uninterrupted loud speech -> refuses start edge.
        let bad_start = SourceCut {
            media: 1,
            range: Range::new(500_000, 1_600_000),
        };
        let err = snap_cut_to_quiet_frames(&env, 24, 1, bad_start, 100_000)
            .expect_err("must refuse audible start edge");
        assert_eq!(
            err,
            AudibleEdgeRefusal {
                at_source: 500_000,
                is_end_edge: false,
                rms_at_edge: 3000,
                quiet_threshold: 180,
            }
        );

        // Start edge in quiet (`1_500_000`), end edge in loud speech if we flip layout -> refuses end edge.
        let mut rms2 = vec![3000u16; 200];
        for r in &mut rms2[0..60] {
            *r = 50;
        }
        let env2 = LevelEnvelope {
            bucket_us,
            peak: rms2.clone(),
            rms: rms2,
        };
        let bad_end = SourceCut {
            media: 1,
            range: Range::new(300_000, 1_200_000),
        };
        let err_end = snap_cut_to_quiet_frames(&env2, 24, 1, bad_end, 100_000)
            .expect_err("must refuse audible end edge");
        assert!(err_end.is_end_edge);
        assert_eq!(err_end.at_source, 1_200_000);
        assert_eq!(err_end.rms_at_edge, 3000);
    }

    // ------------------------------------------------------------------------
    // 3. Viterbi CTC Forced Word Alignment Tests
    // ------------------------------------------------------------------------

    #[test]
    fn word_ctc_labels_handles_apostrophes_punctuation_and_tags() {
        // 'E'=0 -> 5, 'T'=1 -> 6, 'A'=2 -> 7
        assert_eq!(word_ctc_labels("Tea!"), Some(vec![6, 5, 7]));
        // Internal apostrophe in "don't" is preserved (`'` is index 22 -> 5 + 22 = 27),
        // while outer single quotes in "'hello'" are stripped.
        let dont = word_ctc_labels("don't,").expect("don't");
        assert_eq!(dont.len(), 5);
        assert_eq!(dont[3], 5 + 22);

        let quoted = word_ctc_labels("'Hi'").expect("quoted Hi");
        assert_eq!(quoted, word_ctc_labels("hi").unwrap());

        assert_eq!(word_ctc_labels("[music]"), None);
        assert_eq!(word_ctc_labels("<laughter>"), None);
        assert_eq!(word_ctc_labels("..."), None);
        assert_eq!(word_ctc_labels("2026"), None);
    }

    #[test]
    fn viterbi_ctc_tightens_drifted_whisper_words_and_trims_stretched_silent_tails() {
        // 100 CTC frames at 20 ms = 2.0 seconds (`0..2_000_000` µs).
        // True acoustics:
        //   - Word 0 `"HELLO"` (note repeated `'L'` testing mandatory blank transition!):
        //     frames `10..=18` (`200_000..380_000` µs)
        //   - Separator / pause: frames `19..=39`
        //   - Word 1 `"WORLD"`: frames `40..=49` (`800_000..1_000_000` µs), where final `'D'`
        //     keeps weak ambiguous logits through frame `69` (`1_400_000` µs) while actual
        //     audio goes completely silent at `1_000_000` µs!
        let mut log_probs = [[-1000i16; 32]; 100];
        for f in &mut log_probs {
            f[CTC_BLANK] = -10;
        }

        let hello_lbls = word_ctc_labels("Hello").unwrap(); // [H, E, L, L, O]
        // Emit H(10), E(11), L(12,13), BLANK(14), L(15,16), O(17,18)
        let schedule_hello = [
            (10, hello_lbls[0]),
            (11, hello_lbls[1]),
            (12, hello_lbls[2]),
            (13, hello_lbls[2]),
            (14, CTC_BLANK),
            (15, hello_lbls[3]),
            (16, hello_lbls[3]),
            (17, hello_lbls[4]),
            (18, hello_lbls[4]),
        ];
        for (fr, cls) in schedule_hello {
            log_probs[fr] = [-1000i16; 32];
            log_probs[fr][cls] = 0;
        }
        log_probs[25][CTC_SEP] = 0;

        let world_lbls = word_ctc_labels("world").unwrap(); // [W, O, R, L, D]
        let schedule_world = [
            (40, world_lbls[0]),
            (41, world_lbls[0]),
            (42, world_lbls[1]),
            (43, world_lbls[1]),
            (44, world_lbls[2]),
            (45, world_lbls[2]),
            (46, world_lbls[3]),
            (47, world_lbls[3]),
            (48, world_lbls[4]),
            (49, world_lbls[4]),
        ];
        for (fr, cls) in schedule_world {
            log_probs[fr] = [-1000i16; 32];
            log_probs[fr][cls] = 0;
        }
        // Simulate stretched CTC tail on `'D'` across silent frames `50..65` (`1.0s..1.32s`).
        for fr in 50..=65 {
            log_probs[fr][world_lbls[4]] = -5;
            log_probs[fr][CTC_BLANK] = -20;
        }

        // Level envelope (10ms buckets, 200 buckets = 2.0s): audible ONLY on `200ms..380ms`
        // and `800ms..1000ms`; pure room tone (`45`) everywhere else!
        let mut rms = vec![45u16; 200];
        for b in 20..38 {
            rms[b] = 2800;
        }
        for b in 80..100 {
            rms[b] = 3100;
        }
        let env = LevelEnvelope {
            bucket_us: 10_000,
            peak: rms.clone(),
            rms,
        };

        // Sloppy/drifted Whisper input timestamps (shifted by hundreds of ms + 2s silence stretch!).
        let drifted_words = vec![
            word("Hello,", 0, 750_000),
            word("world!", 750_000, 2_000_000),
        ];

        let aligned = ctc_align_words(
            &log_probs,
            DEFAULT_CTC_FRAME_US,
            7,
            &drifted_words,
            Some(&env),
        );
        assert_eq!(aligned.media, 7);
        assert_eq!(aligned.words[0].source, Range::new(200_000, 380_000));
        // Even though CTC kept emitting `'D'` through frame 65 (`1_320_000`), `env` trims the
        // silent tail cleanly back to `1_000_000`!
        assert_eq!(aligned.words[1].source, Range::new(800_000, 1_000_000));

        // Graceful fallback when `log_probs` is shorter than the label sequence requires.
        let fallback = ctc_align_words(
            &log_probs[..3],
            DEFAULT_CTC_FRAME_US,
            7,
            &drifted_words,
            Some(&env),
        );
        assert_eq!(fallback.words, drifted_words);
    }

    // ------------------------------------------------------------------------
    // 4. Unexplained Speech Holes & Acoustic Hesitation (`uhm`) Tests
    // ------------------------------------------------------------------------

    #[test]
    fn finds_skipped_speech_holes_in_leading_interword_and_trailing_gaps() {
        // 5.0 seconds (`500` x 10ms buckets), baseline room tone = `50` (`speech_threshold = 400`).
        let mut rms = vec![50u16; 500];
        // Leading skipped remark: `100ms..300ms` (200ms >= 120ms) -> hole!
        for b in 10..30 {
            rms[b] = 2200;
        }
        // Transcribed word 1: `700ms..1_100ms`.
        for b in 70..110 {
            rms[b] = 3000;
        }
        // Brief 60ms mic click at `1_500ms..1_560ms` (< 120ms) -> NOT a speech hole!
        for b in 150..156 {
            rms[b] = 2500;
        }
        // Skipped remark after long pause at `2_000ms..2_350ms` (with a 20ms stop-consonant dip
        // at `2_150ms..2_170ms` bridged into a single 350ms hole!).
        for b in 200..215 {
            rms[b] = 2600;
        }
        for b in 217..235 {
            rms[b] = 2400;
        }
        // Transcribed word 2: `3_000ms..3_400ms`.
        for b in 300..340 {
            rms[b] = 3100;
        }
        // Trailing skipped remark: `4_200ms..4_500ms` (300ms) -> hole!
        for b in 420..450 {
            rms[b] = 1900;
        }

        let env = LevelEnvelope {
            bucket_us: 10_000,
            peak: rms.clone(),
            rms,
        };
        let transcript = Transcript {
            media: 3,
            words: vec![
                word("first", 700_000, 1_100_000),
                word("second", 3_000_000, 3_400_000),
            ],
        };

        let holes = find_unexplained_speech_holes(&transcript, &env, 5_000_000, 500_000);
        assert_eq!(
            holes,
            vec![
                Range::new(100_000, 300_000),
                Range::new(2_000_000, 2_350_000),
                Range::new(4_200_000, 4_500_000),
            ]
        );
    }

    #[test]
    fn detects_voiced_acoustic_hesitations_while_rejecting_clicks_sibilants_and_modulated_speech() {
        let sr = 16_000u32;
        // 5.0 s buffer (`80_000` samples) with gentle room tone.
        let mut pcm = vec![0i16; sr as usize * 5];
        add_room_noise(&mut pcm, 45, 0xCAFE_BABE);

        // Spoken word 1: `200ms..600ms`.
        synth_triangle_tone(
            &mut pcm[(sr as usize / 5)..(sr as usize * 3 / 5)],
            sr,
            190,
            5000,
            0,
        );

        // Gap candidate A (`900ms..1_220ms`, 320 ms): genuine steady voiced `"uhm"`
        // (`f0 = 130 Hz` + nasal formant `390 Hz`, low ZCR, steady envelope) -> DETECT!
        let uhm_range = (sr as usize * 9 / 10)..(sr as usize * 122 / 100);
        synth_triangle_tone(&mut pcm[uhm_range.clone()], sr, 130, 2600, 0);
        synth_triangle_tone(&mut pcm[uhm_range], sr, 390, 900, 0);

        // Gap candidate B (`1_500ms..1_550ms`, 50 ms): short click/pop -> REJECT (< 120 ms)!
        synth_triangle_tone(
            &mut pcm[(sr as usize * 150 / 100)..(sr as usize * 155 / 100)],
            sr,
            150,
            4000,
            0,
        );

        // Gap candidate C (`1_800ms..2_100ms`, 300 ms): unvoiced sibilant `"sss"` / hiss
        // (`3_500 Hz` -> ZCR = `7_000 >= sr / 6 = 2_666`) -> REJECT (high ZCR)!
        synth_triangle_tone(
            &mut pcm[(sr as usize * 180 / 100)..(sr as usize * 210 / 100)],
            sr,
            3500,
            2500,
            0,
        );

        // Gap candidate D (`2_400ms..2_900ms`, 500 ms): strongly amplitude-modulated
        // syllabic speech (`6000 -> 450 -> 6500 -> 450 -> 6000`) -> REJECT (high variance)!
        for (k, amp) in [6000, 450, 6500, 450, 6000].into_iter().enumerate() {
            let s0 = sr as usize * (240 + k * 10) / 100;
            let s1 = sr as usize * (240 + (k + 1) * 10) / 100;
            synth_triangle_tone(&mut pcm[s0..s1], sr, 160, amp, 0);
        }

        // Spoken word 2: `3_400ms..3_900ms`.
        synth_triangle_tone(
            &mut pcm[(sr as usize * 34 / 10)..(sr as usize * 39 / 10)],
            sr,
            185,
            5200,
            0,
        );

        let transcript = Transcript {
            media: 9,
            words: vec![
                word("Well", 200_000, 600_000),
                word("actually", 3_400_000, 3_900_000),
            ],
        };

        let hesitations = detect_acoustic_hesitations(&pcm, sr, &transcript);
        assert_eq!(hesitations.len(), 1, "got: {hesitations:?}");
        assert_eq!(hesitations[0].media, 9);
        assert!(
            (hesitations[0].range.start - 900_000).abs() <= 10_000
                && (hesitations[0].range.end - 1_220_000).abs() <= 10_000,
            "unexpected hesitation span: {:?}",
            hesitations[0].range
        );
    }

    // ------------------------------------------------------------------------
    // 5. Waveform Cross-Correlation Audio Sync Tests
    // ------------------------------------------------------------------------

    #[test]
    fn sync_offset_recovers_exact_positive_and_negative_micros_lag_across_mono_and_stereo() {
        let sr = 16_000u32;
        let bucket_us = 10_000; // 10 ms

        // Build a 3.0s asymmetric speech-like cadence so lag is uniquely identifiable.
        let mut base = vec![0i16; sr as usize * 3];
        add_room_noise(&mut base, 40, 0x1111_2222);
        for &(start_ms, end_ms, freq, amp) in &[
            (350usize, 520usize, 170u32, 3000i32),
            (680, 990, 210, 5200),
            (1320, 1460, 150, 2400),
            (1850, 2280, 195, 4600),
        ] {
            let s0 = sr as usize * start_ms / 1000;
            let s1 = sr as usize * end_ms / 1000;
            synth_triangle_tone(&mut base[s0..s1], sr, freq, amp, 0);
        }

        // Camera scratch mic (`reference`): quiet mono gain (`0.5x`) + noisier camera preamps,
        // starting at `t = 0`.
        let mut cam_mono: Vec<i16> = base.iter().map(|&s| s / 2).collect();
        add_room_noise(&mut cam_mono, 180, 0x9999_AAAA);
        let env_cam = LevelEnvelope::from_mono_i16(&cam_mono, sr, bucket_us);

        // External stereo recorder (`target`) started `230_000` µs (230 ms = 23 buckets) LATER
        // than camera (`t_ref = t_tgt + 230_000`) with louder gain (`1.5x`).
        let shift_samples = (sr as usize * 230) / 1000;
        let ext_stereo: Vec<[i16; 2]> = base[shift_samples..]
            .iter()
            .map(|&s| {
                let hot = ((s as i32 * 3) / 2).clamp(-32767, 32767) as i16;
                [hot, hot]
            })
            .collect();
        let env_ext = LevelEnvelope::from_stereo_i16(&ext_stereo, sr, bucket_us);

        let offset_pos = sync_offset_by_envelope(&env_cam, &env_ext, 600_000);
        assert_eq!(offset_pos, 230_000);

        // Reversing reference and target recovers exact `-230_000` µs lag!
        let offset_neg = sync_offset_by_envelope(&env_ext, &env_cam, 600_000);
        assert_eq!(offset_neg, -230_000);

        // Also recovers exact lag when bucket widths differ (10 ms vs 20 ms).
        let env_ext_20ms = LevelEnvelope::from_stereo_i16(&ext_stereo, sr, 20_000);
        let offset_mixed = sync_offset_by_envelope(&env_cam, &env_ext_20ms, 600_000);
        assert!((offset_mixed - 230_000).abs() <= 10_000, "got {offset_mixed}");
    }

    #[test]
    fn no_std_inv_sqrt_and_quarter_wave_twiddles_match_f64_precision() {
        assert_eq!(inv_sqrt_f64(0.0), 0.0);
        for &x in &[
            1e-12_f64, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 17.5, 1e6, 1e12,
        ] {
            let got = inv_sqrt_f64(x);
            let want = 1.0 / x.sqrt();
            let tol = want.abs() * 1e-15 + 1e-30;
            assert!(
                (got - want).abs() <= tol,
                "inv_sqrt_f64({x}): got={got}, want={want}"
            );
        }

        for &n in &[4usize, 8, 16, 64, 256, 4096, 16384, 65536] {
            let cos_q = build_quarter_cos(n);
            let q = n / 4;
            assert_eq!(cos_q.len(), q + 1);
            let mut max_err = 0.0_f64;
            for (k, &got) in cos_q.iter().enumerate() {
                let theta = core::f64::consts::TAU * (k as f64) / (n as f64);
                let err = (got - theta.cos()).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(max_err < 1e-14, "n={n}: max_err={max_err:e}");
        }
    }

    #[test]
    fn fft_forward_stockham_matches_naive_dft_even_and_odd_log2() {
        for &n in &[4usize, 8, 16, 32, 64, 128] {
            let mut seed = 0x5EED_0001u32 ^ (n as u32);
            let mut next_f64 = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                ((seed as i32) as f64) / 1_000_000.0
            };

            let in_re: Vec<f64> = (0..n).map(|_| next_f64()).collect();
            let in_im: Vec<f64> = (0..n).map(|_| next_f64()).collect();

            // Test both `table_n = n` and half-size `table_n = 2 * n`.
            for &table_n in &[n, n * 2] {
                let cos_q = build_quarter_cos(table_n);
                let mut re = in_re.clone();
                let mut im = in_im.clone();
                let mut tre = vec![0.0f64; n];
                let mut tim = vec![0.0f64; n];
                let in_buf = fft_forward_stockham(&mut re, &mut im, &mut tre, &mut tim, &cos_q, table_n);
                let (out_re, out_im) = if in_buf { (&re, &im) } else { (&tre, &tim) };

                let mut max_err = 0.0_f64;
                let mut scale = 0.0_f64;
                for k in 0..n {
                    let mut sr = 0.0_f64;
                    let mut si = 0.0_f64;
                    for j in 0..n {
                        let ang = -core::f64::consts::TAU * ((k * j) as f64) / (n as f64);
                        let (s, c) = ang.sin_cos();
                        sr += in_re[j] * c - in_im[j] * s;
                        si += in_re[j] * s + in_im[j] * c;
                    }
                    scale = scale.max(sr.abs()).max(si.abs());
                    max_err = max_err
                        .max((out_re[k] - sr).abs())
                        .max((out_im[k] - si).abs());
                }
                assert!(
                    max_err <= scale * 1e-12 + 1e-9,
                    "n={n}, table_n={table_n}: max_err={max_err:e}, scale={scale:e}"
                );
            }
        }
    }

    #[test]
    fn forced_tiny_multiblock_fft_matches_direct_exact() {
        let mut seed = 0xCAFE_1234u32;
        let mut gen = |len: usize| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed % 32_769) as u16
                })
                .collect()
        };

        for &(r_len, t_len, lag_lo, lag_hi, block_b) in &[
            (200usize, 200usize, -10isize, 10isize, 32usize),
            (180, 230, -25, 15, 64),
            (250, 190, -12, 18, 64),
            (150, 150, -3, 3, 8),
        ] {
            let r = gen(r_len);
            let mut t = gen(t_len);
            // Plant a strong shifted copy at lag = 7 (or -2) so there is a clear winner.
            let planted = if lag_hi >= 7 { 7isize } else { -2isize };
            for j in 0..t_len {
                let i = j as isize + planted;
                if i >= 0 && (i as usize) < r_len {
                    t[j] = ((r[i as usize] as u32 / 2) + (t[j] as u32 / 16)) as u16;
                }
            }
            let r_mean = ((r.iter().map(|&v| v as u64).sum::<u64>() * 4) / r_len as u64) as i32;
            let t_mean = ((t.iter().map(|&v| v as u64).sum::<u64>() * 4) / t_len as u64) as i32;
            let mut prefix_r = Vec::with_capacity(r_len + 1);
            let mut acc_r = 0u64;
            prefix_r.push(0);
            for &v in &r {
                let c = (((v as i32) << 2) - r_mean) as i64;
                acc_r += (c * c) as u64;
                prefix_r.push(acc_r);
            }
            let mut prefix_t = Vec::with_capacity(t_len + 1);
            let mut acc_t = 0u64;
            prefix_t.push(0);
            for &v in &t {
                let c = (((v as i32) << 2) - t_mean) as i64;
                acc_t += (c * c) as u64;
                prefix_t.push(acc_t);
            }

            let direct = sync_offset_direct_u64(
                &r, r_mean, &t, t_mean, &prefix_r, &prefix_t, lag_lo, lag_hi,
            );
            let fft = sync_offset_fft_blocked_u64(
                &r, r_mean, &t, t_mean, &prefix_r, &prefix_t, acc_r, acc_t, lag_lo, lag_hi,
                block_b,
            );
            assert_eq!(fft, direct, "block_b={block_b}, planted={planted}");
        }
    }
}
