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

        let sr = sample_rate as u128;
        let bus = safe_bucket as u128;
        let sec = SECOND as u128;
        let est_buckets = ((pcm.len() as u128 * sec) / (sr * bus)) as usize + 1;

        let mut rms = Vec::with_capacity(est_buckets);
        let mut peak = Vec::with_capacity(est_buckets);

        let mut b: u128 = 0;
        let mut start = 0usize;
        while start < pcm.len() {
            let raw_end = (((b + 1) * bus * sr) / sec) as usize;
            let end = raw_end.max(start + 1).min(pcm.len());
            let slice = &pcm[start..end];
            let count = slice.len();

            let (bucket_rms, max_abs) = if count <= (1usize << 32) {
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
                ((sum_sq / count as u64).isqrt() as u16, max_a)
            } else {
                let mut sum_sq: u128 = 0;
                let mut max_a: u16 = 0;
                for &s in slice {
                    let a = s.unsigned_abs();
                    if a > max_a { max_a = a; }
                    let au = a as u128;
                    sum_sq += au * au;
                }
                ((sum_sq / count as u128).isqrt() as u16, max_a)
            };

            rms.push(bucket_rms);
            peak.push(max_abs);

            start = end;
            b += 1;
        }

        Self {
            bucket_us: safe_bucket,
            rms,
            peak,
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

        let sr = sample_rate as u128;
        let bus = safe_bucket as u128;
        let sec = SECOND as u128;
        let est_buckets = ((pcm.len() as u128 * sec) / (sr * bus)) as usize + 1;

        let mut rms = Vec::with_capacity(est_buckets);
        let mut peak = Vec::with_capacity(est_buckets);

        let mut b: u128 = 0;
        let mut start = 0usize;
        while start < pcm.len() {
            let raw_end = (((b + 1) * bus * sr) / sec) as usize;
            let end = raw_end.max(start + 1).min(pcm.len());
            let slice = &pcm[start..end];
            let count = slice.len();

            let (bucket_rms, max_abs) = if count <= (1usize << 31) {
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
                ((sum_sq / (count as u64 * 2)).isqrt() as u16, max_a)
            } else {
                let mut sum_sq: u128 = 0;
                let mut max_a: u16 = 0;
                for &[l, r] in slice {
                    let al = l.unsigned_abs();
                    let ar = r.unsigned_abs();
                    max_a = max_a.max(al.max(ar));
                    let alu = al as u128;
                    let aru = ar as u128;
                    sum_sq += alu * alu + aru * aru;
                }
                ((sum_sq / (count as u128 * 2)).isqrt() as u16, max_a)
            };

            rms.push(bucket_rms);
            peak.push(max_abs);

            start = end;
            b += 1;
        }

        Self {
            bucket_us: safe_bucket,
            rms,
            peak,
        }
    }

    /// Adaptive room-tone noise floor adapted from Scarlet's `gap-sound.ts`:
    /// selects the quietest 20th-percentile bucket capped at the 50th-quietest bucket
    /// (index `49`), clamped to at least `32`, using a zero-allocation `O(N)` 50-element
    /// stack max-heap.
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
        for &v in &self.rms[k..] {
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
        let b1 = ((range.end.max(0) + self.bucket_us - 1) / self.bucket_us) as usize;
        let b1 = b1.min(self.rms.len());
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
    let num = fps_num.max(1) as i128;
    let den = fps_den.max(1) as i128;
    ((frame_idx as i128 * den * SECOND as i128) / num) as Micros
}

/// Largest `frame_idx >= 0` such that `frame_time_us(frame_idx) <= t`.
fn floor_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
    if t <= 0 {
        return 0;
    }
    let num = fps_num.max(1) as i128;
    let den = fps_den.max(1) as i128;
    let mut k = ((t as i128 * num) / (den * SECOND as i128)) as i64;
    while frame_time_us(k + 1, fps_num, fps_den) <= t {
        k += 1;
    }
    while k > 0 && frame_time_us(k, fps_num, fps_den) > t {
        k -= 1;
    }
    k
}

/// Smallest `frame_idx >= 0` such that `frame_time_us(frame_idx) >= t`.
fn ceil_frame_idx(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
    if t <= 0 {
        return 0;
    }
    let k = floor_frame_idx(t, fps_num, fps_den);
    if frame_time_us(k, fps_num, fps_den) < t {
        k + 1
    } else {
        k
    }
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
    while i < env.rms.len() {
        if env.rms[i] <= quiet_threshold {
            let b0 = i;
            while i < env.rms.len() && env.rms[i] <= quiet_threshold {
                i += 1;
            }
            let b1 = i;
            runs.push(QuietRun {
                b0,
                b1,
                start_us: b0 as Micros * env.bucket_us,
                end_us: b1 as Micros * env.bucket_us,
            });
        } else {
            i += 1;
        }
    }
    runs
}

/// Collects full contiguous quiet runs overlapping `[win_lo, win_hi]` in `O(window)` time
/// without scanning the entire envelope.
fn collect_quiet_runs_in_window(
    env: &LevelEnvelope,
    quiet_threshold: u16,
    win_lo: Micros,
    win_hi: Micros,
) -> Vec<QuietRun> {
    let mut runs = Vec::new();
    if env.rms.is_empty() || env.bucket_us <= 0 {
        return runs;
    }
    let len = env.rms.len();
    let scan_lo = ((win_lo.max(0) / env.bucket_us) as usize).saturating_sub(1).min(len);
    let scan_hi = (((win_hi.max(0) / env.bucket_us) as usize) + 2).min(len);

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
            runs.push(QuietRun {
                b0,
                b1,
                start_us: b0 as Micros * env.bucket_us,
                end_us: b1 as Micros * env.bucket_us,
            });
            i = b1;
        } else {
            i += 1;
        }
    }
    runs
}

/// Local RMS around candidate time `t_f` clamped inside `run`.
fn valley_rms_at(env: &LevelEnvelope, run: &QuietRun, t_f: Micros) -> u16 {
    let b_right = ((t_f / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1);
    let b_left = if t_f > 0 {
        (((t_f - 1) / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1)
    } else {
        b_right
    };
    ((env.rms[b_left] as u32 + env.rms[b_right] as u32) / 2) as u16
}

/// Searches `[win_lo, win_hi]` around `edge_us` for the quietest room-tone valley and
/// selects an exact whole-frame boundary inside that quiet run (`edgeOnFrame`).
#[allow(clippy::too_many_arguments)]
fn snap_single_edge(
    env: &LevelEnvelope,
    runs: &[QuietRun],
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

    // `runs` is sorted and disjoint: binary-search the first run with `end_us >= win_lo`
    // and walk directly until `start_us > win_hi` (zero allocation, `O(log R + hits)`).
    let first = runs.partition_point(|r| r.end_us < win_lo);

    // Score whole-frame boundaries `t_f` inside each overlapping quiet run.
    // Lower cost wins:
    //   1. Prefer frames inside `[win_lo, win_hi]`.
    //   2. Prefer frames strictly interior to the quiet run (both sides silent) unless at
    //      media start/end.
    //   3. Minimize local valley RMS (`valley_rms * 1000`), breaking flat room-tone ties by
    //      proximity to `edge_us`.
    let mut best: Option<(i64, Micros)> = None;
    let mut any_overlap = false;

    for run in &runs[first..] {
        if run.start_us > win_hi {
            break;
        }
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
                    if t_f <= min_t {
                        continue;
                    }
                }

                let outside_win_penalty = if t_f < win_lo || t_f > win_hi {
                    500_000i64
                } else {
                    0
                };
                let touches_left_loud = t_f == run.start_us && run.b0 > 0;
                let touches_right_loud = t_f == run.end_us && run.b1 < env.rms.len();
                let boundary_penalty = if touches_left_loud || touches_right_loud {
                    50_000i64
                } else {
                    0
                };
                let local_rms = valley_rms_at(env, run, t_f) as i64;
                let dist_cost = (t_f - edge_us).abs() / 1_000;
                let cost = outside_win_penalty + boundary_penalty + local_rms * 1_000 + dist_cost;

                match best {
                    None => best = Some((cost, t_f)),
                    Some((best_cost, _)) if cost < best_cost => best = Some((cost, t_f)),
                    _ => {}
                }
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
                let local_rms = valley_rms_at(env, run, run.start_us) as i64;
                let dist_cost = (t_f - edge_us).abs() / 1_000;
                let cost = 1_000_000i64 + local_rms * 1_000 + dist_cost;
                match best {
                    None => best = Some((cost, t_f)),
                    Some((best_cost, _)) if cost < best_cost => best = Some((cost, t_f)),
                    _ => {}
                }
            }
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
        let last_loud = (b0..b1).rev().find(|&b| env.rms[b] > quiet_threshold);
        if let (Some(fl), Some(ll)) = (first_loud, last_loud) {
            let loud_end_us = (ll + 1) as Micros * env.bucket_us;
            let loud_start_us = fl as Micros * env.bucket_us;
            start_hi_cap = start_hi_cap.min(loud_end_us);
            end_lo_cap = end_lo_cap.max(loud_start_us);
        }
    }

    let start_lo = (original.start - search).max(0).min(env_end);
    let start_hi = (original.start + search).clamp(start_lo, start_hi_cap.max(start_lo));

    let local_start_runs;
    let start_runs = match runs {
        Some(r) => r,
        None => {
            local_start_runs = collect_quiet_runs_in_window(env, quiet_threshold, start_lo, start_hi);
            &local_start_runs
        }
    };

    let snapped_start = snap_single_edge(
        env,
        start_runs,
        fps_num,
        fps_den,
        original.start,
        start_lo,
        start_hi,
        None,
        false,
        quiet_threshold,
    )?;

    let end_lo_raw = (original.end - search).max(end_lo_cap).max(0).min(env_end);
    let end_hi = (original.end + search).max(end_lo_raw).min(env_end);

    let local_end_runs;
    let end_runs = match runs {
        Some(r) => r,
        None => {
            local_end_runs = collect_quiet_runs_in_window(env, quiet_threshold, end_lo_raw, end_hi);
            &local_end_runs
        }
    };

    let snapped_end = snap_single_edge(
        env,
        end_runs,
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
/// Precomputes the adaptive room-tone floor and quiet-run index once across the entire batch.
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
    let runs = collect_quiet_runs(env, quiet_threshold);
    for &cut in cuts {
        out.push(snap_cut_with_precomputed(
            env,
            Some(&runs),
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

/// Converts a transcript word into wav2vec2 CTC class indices (`5 + idx` in [`CTC_ALPHABET`]).
///
/// Keeps ASCII letters (uppercased) and internal apostrophes (`'` flanked by letters, such
/// as `"don't"`), returning `None` for punctuation-only tokens, numbers, or bracketed tags
/// such as `"[music]"` or `"<laughter>"`.
pub fn word_ctc_labels(text: &str) -> Option<Vec<usize>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('<') && trimmed.ends_with('>'))
    {
        return None;
    }

    // Track last ASCII letter byte offset to keep internal apostrophes in a single pass
    // without allocating an intermediate `cleaned` Vec.
    let mut last_letter_end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_ascii_alphabetic() {
            last_letter_end = idx;
        }
    }
    if !trimmed.as_bytes().iter().any(|b| b.is_ascii_alphabetic()) {
        return None;
    }

    let mut out = Vec::with_capacity(trimmed.len());
    let mut prev_was_letter = false;
    for (idx, ch) in trimmed.char_indices() {
        if ch.is_ascii_alphabetic() {
            let cls = CTC_ASCII_LUT[ch as usize];
            if cls != 0 {
                out.push(cls as usize);
            }
            prev_was_letter = true;
        } else if ch == '\'' || ch == '\u{2019}' {
            if prev_was_letter && idx < last_letter_end {
                let cls = CTC_ASCII_LUT[b'\'' as usize];
                if cls != 0 {
                    out.push(cls as usize);
                }
            }
            prev_was_letter = false;
        }
    }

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

    let env_quiet_thresh = env.map(|e| (e.noise_floor() as u32 * 2).max(180).min(u16::MAX as u32) as u16);

    // Build compact `(class_u8, owner_word_idx)` arrays for alignable words separated by `CTC_SEP`.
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
    let mut can_skip = vec![false; k_len];
    for k in 1..k_len {
        if tok_class[k] == tok_class[k - 1] {
            min_frames += 2;
        } else {
            min_frames += 1;
            can_skip[k] = true;
        }
    }
    let t_len = log_probs.len();
    if t_len < min_frames {
        return Transcript {
            media,
            words: words.to_vec(),
        };
    }

    // Expanded CTC state graph: `[BLANK, tok_0, BLANK, tok_1, ..., tok_{K-1}, BLANK]`.
    // Even states `2*k` are always `CTC_BLANK`; odd states `2*k + 1` hold `tok_class[k]`.
    let l_len = k_len * 2 + 1;

    // Exact suffix minimum steps `min_rem[s]` needed to reach valid end states `{l_len - 2, l_len - 1}`.
    // Prunes all unreachable lower-left DP cells while preserving exact Viterbi optimality.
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
    // Backpointer `bp[t * l_len + s]` stores `s - prev_s` in `{0, 1, 2}`.
    let mut bp = vec![0u8; t_len * l_len];

    prev_dp[0] = log_probs[0][CTC_BLANK] as i64;
    if l_len > 1 {
        prev_dp[1] = log_probs[0][tok_class[0] as usize] as i64;
    }

    let mut s_min = 0usize;
    for t in 1..t_len {
        let probs = &log_probs[t];
        let rem = t_len - 1 - t;
        while s_min < l_len && min_rem[s_min] > rem {
            s_min += 1;
        }
        let s_max = (2 * t + 1).min(l_len - 1);
        if s_min > s_max {
            break;
        }

        // Keep guard cells immediately outside `[s_min..=s_max]` poisoned with `NEG_INF`
        // so the next iteration never reads stale scores from two steps ago.
        let guard_lo = s_min.saturating_sub(2);
        for g in &mut curr_dp[guard_lo..s_min] {
            *g = NEG_INF;
        }
        let guard_hi = (s_max + 3).min(l_len);
        for g in &mut curr_dp[(s_max + 1)..guard_hi] {
            *g = NEG_INF;
        }

        let bp_row = &mut bp[t * l_len..(t + 1) * l_len];
        let emit_blank = probs[CTC_BLANK] as i64;

        let mut s = s_min;
        if s == 0 {
            let p0 = prev_dp[0];
            curr_dp[0] = if p0 > REACHABLE_FLOOR { p0 + emit_blank } else { NEG_INF };
            bp_row[0] = 0;
            s = 1;
        }

        // Align loop to even/odd pairs when starting on an odd state.
        if s <= s_max && (s & 1) == 1 {
            let k = s >> 1;
            let p0 = prev_dp[s];
            let p1 = prev_dp[s - 1];
            let mut best = p0;
            let mut step = 0u8;
            if p1 > best {
                best = p1;
                step = 1;
            }
            if can_skip[k] {
                let p2 = prev_dp[s - 2];
                if p2 > best {
                    best = p2;
                    step = 2;
                }
            }
            curr_dp[s] = if best > REACHABLE_FLOOR {
                best + probs[tok_class[k] as usize] as i64
            } else {
                NEG_INF
            };
            bp_row[s] = step;
            s += 1;
        }

        // Process `(even blank, odd token)` pairs together inside the diagonal band.
        while s + 1 <= s_max {
            // Even state `s` (always `CTC_BLANK`, transitions from `s` or `s - 1`).
            let pe0 = prev_dp[s];
            let pe1 = prev_dp[s - 1];
            let (e_best, e_step) = if pe1 > pe0 { (pe1, 1u8) } else { (pe0, 0u8) };
            curr_dp[s] = if e_best > REACHABLE_FLOOR {
                e_best + emit_blank
            } else {
                NEG_INF
            };
            bp_row[s] = e_step;

            // Odd state `s + 1` (`tok_class[k]`, transitions from `s + 1`, `s`, or `s - 1`).
            let so = s + 1;
            let k = so >> 1;
            let po0 = prev_dp[so];
            let mut o_best = po0;
            let mut o_step = 0u8;
            if pe0 > o_best {
                o_best = pe0;
                o_step = 1;
            }
            if can_skip[k] && pe1 > o_best {
                o_best = pe1;
                o_step = 2;
            }
            curr_dp[so] = if o_best > REACHABLE_FLOOR {
                o_best + probs[tok_class[k] as usize] as i64
            } else {
                NEG_INF
            };
            bp_row[so] = o_step;

            s += 2;
        }

        // Trailing even state if `s_max` is even.
        if s == s_max {
            let pe0 = prev_dp[s];
            let pe1 = prev_dp[s - 1];
            let (e_best, e_step) = if pe1 > pe0 { (pe1, 1u8) } else { (pe0, 0u8) };
            curr_dp[s] = if e_best > REACHABLE_FLOOR {
                e_best + emit_blank
            } else {
                NEG_INF
            };
            bp_row[s] = e_step;
        }

        core::mem::swap(&mut prev_dp, &mut curr_dp);
    }

    let end_state = if l_len >= 2 && prev_dp[l_len - 2] > prev_dp[l_len - 1] {
        l_len - 2
    } else {
        l_len - 1
    };
    if prev_dp[end_state] <= REACHABLE_FLOOR {
        return Transcript {
            media,
            words: words.to_vec(),
        };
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
        if t > 0 {
            s -= bp[t * l_len + s] as usize;
        }
    }

    let mut aligned_words: Vec<Word> = Vec::with_capacity(words.len());
    for (wi, w) in words.iter().enumerate() {
        let mut range = match (first_frame[wi], last_frame[wi]) {
            (Some(f0), Some(f1)) => Range::new(f0 as Micros * frame_us, (f1 + 1) as Micros * frame_us),
            _ => w.source,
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
    let mut next_aligned_start: Option<Micros> = None;
    let mut hi_bound: Vec<Option<Micros>> = vec![None; aligned_words.len()];
    for wi in (0..aligned_words.len()).rev() {
        hi_bound[wi] = next_aligned_start;
        if first_frame[wi].is_some() {
            next_aligned_start = Some(aligned_words[wi].source.start);
        }
    }
    for wi in 0..aligned_words.len() {
        if first_frame[wi].is_none() {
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

    Transcript {
        media,
        words: aligned_words,
    }
}

// ============================================================================
// 4. Transcript Holes & Acoustic Hesitation (`uhm`) Detection
// ============================================================================

/// Collects wordless source spans (`0..first`, inter-word gaps, and `last..media_duration`).
fn wordless_gaps(transcript: &Transcript, media_duration: Micros) -> Vec<Range> {
    if media_duration <= 0 {
        return Vec::new();
    }
    if transcript.words.is_empty() {
        return vec![Range::new(0, media_duration)];
    }

    let mut gaps = Vec::with_capacity(transcript.words.len() + 1);
    let first_start = transcript.words[0].source.start.clamp(0, media_duration);
    if first_start > 0 {
        gaps.push(Range::new(0, first_start));
    }
    for pair in transcript.words.windows(2) {
        let a = pair[0].source.end.clamp(0, media_duration);
        let b = pair[1].source.start.clamp(0, media_duration);
        if b > a {
            gaps.push(Range::new(a, b));
        }
    }
    let last_end = transcript
        .words
        .last()
        .map(|w| w.source.end.clamp(0, media_duration))
        .unwrap_or(0);
    if media_duration > last_end {
        gaps.push(Range::new(last_end, media_duration));
    }
    gaps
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
    for gap in wordless_gaps(transcript, media_duration) {
        if gap.len() < min_gap {
            continue;
        }
        let Some((b0, b1)) = env.bucket_bounds(gap) else {
            continue;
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
    }

    holes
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

    let env = LevelEnvelope::from_mono_i16(pcm, sample_rate, HESITATION_BUCKET_US);
    if env.rms.is_empty() {
        return Vec::new();
    }

    let media_duration = ((pcm.len() as i128 * SECOND as i128) / sample_rate as i128) as Micros;
    let voiced_min_rms = (env.noise_floor() as u32 * 3).clamp(250, 12_000) as u16;
    let max_zcr = (sample_rate / 6) as u64;

    let mut cuts = Vec::new();

    for gap in wordless_gaps(transcript, media_duration) {
        if gap.len() < MIN_HESITATION_US {
            continue;
        }
        let Some((b0, b1)) = env.bucket_bounds(gap) else {
            continue;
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
                    let s0 = ((start_us as u128 * sample_rate as u128) / SECOND as u128) as usize;
                    let s1 = (((end_us as u128 * sample_rate as u128) / SECOND as u128) as usize)
                        .min(pcm.len());

                    if s1 > s0 + 1 {
                        // Branchless sign-bit XOR zero-crossing rate check:
                        // `(a >= 0 && b < 0) || (a < 0 && b >= 0)` <=> `((a ^ b) < 0)`.
                        let seg = &pcm[s0..s1];
                        let mut crossings: u64 = 0;
                        let mut prev = seg[0];
                        for &cur in &seg[1..] {
                            crossings += (((prev ^ cur) as u16) >> 15) as u64;
                            prev = cur;
                        }
                        let zcr = crossings * sample_rate as u64 / (s1 - s0) as u64;

                        if crossings > 0 && zcr < max_zcr {
                            // Low amplitude variance check on core buckets (excluding 1
                            // attack/release edge bucket on each side when long enough).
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
    }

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
    let count = ((total_us + step_us - 1) / step_us) as usize;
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

/// Exact integer dot product of two centered slices (`|v| <= 262_140`), chunked into
/// overflow-free `i64` accumulators (`65_536 * 262_140^2 < 4.51e15 << i64::MAX`) before
/// folding into `i128` for auto-vectorization with zero precision loss.
#[inline]
fn exact_dot_i128(r: &[i32], t: &[i32]) -> i128 {
    debug_assert_eq!(r.len(), t.len());
    const CHUNK: usize = 65_536;
    let mut dot: i128 = 0;
    for (rc, tc) in r.chunks(CHUNK).zip(t.chunks(CHUNK)) {
        let mut acc: i64 = 0;
        for (&rv, &tv) in rc.iter().zip(tc.iter()) {
            acc += rv as i64 * tv as i64;
        }
        dot += acc as i128;
    }
    dot
}

/// Exact normalized fixed-point correlation score (`[-1e9, +1e9]` ppb) at `lag`, using
/// `O(1)` prefix squared-energy norms and chunked exact `i128` dot product.
#[inline]
fn exact_score_for_lag(
    ref_centered: &[i32],
    tgt_centered: &[i32],
    prefix_r: &[u128],
    prefix_t: &[u128],
    lag: isize,
) -> Option<i128> {
    let i_start = lag.max(0) as usize;
    let j_start = (-lag).max(0) as usize;
    let overlap = (ref_centered.len() - i_start).min(tgt_centered.len() - j_start);
    let norm_r = prefix_r[i_start + overlap] - prefix_r[i_start];
    let norm_t = prefix_t[j_start + overlap] - prefix_t[j_start];
    let denom = (norm_r * norm_t).isqrt();
    if denom == 0 {
        return None;
    }
    let dot = exact_dot_i128(
        &ref_centered[i_start..i_start + overlap],
        &tgt_centered[j_start..j_start + overlap],
    );
    Some((dot * 1_000_000_000i128) / denom as i128)
}

/// Pure `#![no_std]` IEEE-754 inverse square root (`1 / sqrt(x)`) with zero divisions:
/// bit-halved initial approximation followed by 5 Newton-Raphson FMA iterations
/// (quadratically converges past full 53-bit `f64` precision).
#[inline]
fn inv_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f64::from_bits(0x5fe6_eb50_c7b5_37a9u64 - (x.to_bits() >> 1));
    for _ in 0..5 {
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
/// pure `#![no_std]` recursive unit-vector half-angle bisection (no libm / `std` trig).
fn build_quarter_cos(n: usize) -> Vec<f64> {
    debug_assert!(n >= 4 && n.is_power_of_two());
    let q = n / 4;
    let mut cos_q = vec![0.0f64; q + 1];
    cos_q[0] = 1.0;
    cos_q[q] = 0.0;
    if q >= 2 {
        cos_q[q / 2] = core::f64::consts::FRAC_1_SQRT_2;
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
                let inv_len = inv_sqrt_f64(cx * cx + sx * sx);
                cos_q[mid] = cx * inv_len;
                cos_q[q - mid] = sx * inv_len;
                i0 += step;
            }
            step = half;
        }
    }
    cos_q
}

/// Zero-bit-reversal Stockham auto-sort DIF Radix-4/2 forward complex FFT
/// (`e^{-i 2*pi*k*n / N}`) over split `re`/`im` buffers of power-of-two length `n >= 4`.
///
/// Twiddle factors are hoisted constant across every inner `j in 0..s` unit-stride SIMD loop,
/// eliminating bit-reversal permutations, branch mispredicts, and auxiliary twiddle tables.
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

/// Selects a cache-friendly power-of-two FFT block size `B > span` for overlap-accumulate
/// cross-correlation (`16384..=65536` sweet spot while keeping block advance `B - span > B/2`
/// and never exceeding the single-block power-of-two size `(t_eff + span).next_power_of_two()`).
#[inline]
fn choose_fft_block_size(t_eff: usize, span: usize) -> usize {
    let min_efficient_b = (span.saturating_mul(2).saturating_add(1))
        .max(8)
        .next_power_of_two();
    let preferred_b = span
        .saturating_mul(4)
        .clamp(16_384, 65_536)
        .next_power_of_two();
    let single_b = t_eff.saturating_add(span).max(8).next_power_of_two();
    preferred_b.max(min_efficient_b).min(single_b)
}

/// Direct exact `i128` cross-correlation search over `lag_lo..=lag_hi` (used for tiny
/// inputs where FFT setup overhead outweighs direct evaluation).
fn sync_offset_direct(
    ref_centered: &[i32],
    tgt_centered: &[i32],
    prefix_r: &[u128],
    prefix_t: &[u128],
    lag_lo: isize,
    lag_hi: isize,
) -> isize {
    let mut best_lag: isize = 0;
    let mut best_score: i128 = i128::MIN;
    for lag in lag_lo..=lag_hi {
        if let Some(score) =
            exact_score_for_lag(ref_centered, tgt_centered, prefix_r, prefix_t, lag)
        {
            if is_better_lag(score, lag, best_score, best_lag) {
                best_score = score;
                best_lag = lag;
            }
        }
    }
    best_lag
}

/// Block overlap-accumulate 2-for-1 real-input FFT cross-correlation with interval-certified
/// Pass 1 scoring and exact `i128` branch-and-bound Pass 2 verification on any contenders.
#[allow(clippy::too_many_arguments)]
fn sync_offset_fft_blocked(
    ref_centered: &[i32],
    tgt_centered: &[i32],
    prefix_r: &[u128],
    prefix_t: &[u128],
    acc_r: u128,
    acc_t: u128,
    lag_lo: isize,
    lag_hi: isize,
    block_b: usize,
) -> isize {
    let r_eff = ref_centered.len();
    let t_eff = tgt_centered.len();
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
    let mut buf_re = vec![0.0f64; block_b];
    let mut buf_im = vec![0.0f64; block_b];
    let mut tmp_re = vec![0.0f64; block_b];
    let mut tmp_im = vec![0.0f64; block_b];
    let mut acc_re = vec![0.0f64; half_b + 1];
    let mut acc_im = vec![0.0f64; half_b + 1];

    let mut num_blocks: usize = 0;
    let mut p: usize = 0;
    while p < t_eff {
        // Load `a[n] = r[p + lag_lo + n]` for `0 <= n < block_b` (0 outside `0..r_eff`).
        let r_origin = p as isize + lag_lo;
        if r_origin >= r_eff as isize {
            // Every remaining block has `r_origin >= r_eff` -> `a` is identically zero.
            break;
        }
        num_blocks += 1;
        if r_origin >= 0 {
            let r_start = r_origin as usize;
            let copy_len = (r_eff - r_start).min(block_b);
            for (dst, &src) in buf_re[..copy_len]
                .iter_mut()
                .zip(&ref_centered[r_start..r_start + copy_len])
            {
                *dst = src as f64;
            }
            buf_re[copy_len..].fill(0.0);
        } else {
            let n_zero = (-r_origin) as usize;
            if n_zero < block_b {
                buf_re[..n_zero].fill(0.0);
                let copy_len = r_eff.min(block_b - n_zero);
                for (dst, &src) in buf_re[n_zero..n_zero + copy_len]
                    .iter_mut()
                    .zip(&ref_centered[..copy_len])
                {
                    *dst = src as f64;
                }
                buf_re[n_zero + copy_len..].fill(0.0);
            } else {
                buf_re.fill(0.0);
            }
        }

        // Load `b[m] = t[p + m] * scale_b` for `0 <= m < min(step, t_eff - p)`, zero-padded.
        let t_copy = (t_eff - p).min(step);
        for (dst, &src) in buf_im[..t_copy]
            .iter_mut()
            .zip(&tgt_centered[p..p + t_copy])
        {
            *dst = src as f64 * scale_b;
        }
        buf_im[t_copy..].fill(0.0);

        // Single 2-for-1 real-input forward FFT of `a + i*b`.
        let res_in_buf = fft_forward_stockham(
            &mut buf_re,
            &mut buf_im,
            &mut tmp_re,
            &mut tmp_im,
            &cos_q,
            block_b,
        );
        let (z_re, z_im): (&[f64], &[f64]) = if res_in_buf {
            (&buf_re, &buf_im)
        } else {
            (&tmp_re, &tmp_im)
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

    // Undo `scale_b` (`inv_scale`), unpacked `4x`, and `2 * (B/2) = B` inverse DFT scaling.
    let out_scale = inv_scale / (4.0 * block_b as f64);

    // Conservative rigorous dot-product error bound covering IEEE-754 FFT rounding across all
    // blocks (`~500x` above worst-case f64 error) + integer rounding margin.
    let energy_geom = (acc_r.isqrt() + 1).saturating_mul(acc_t.isqrt() + 1);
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

    let norms_at = |lag: isize| -> (u128, u128) {
        let i_start = lag.max(0) as usize;
        let j_start = (-lag).max(0) as usize;
        let overlap = (r_eff - i_start).min(t_eff - j_start);
        let norm_r = prefix_r[i_start + overlap] - prefix_r[i_start];
        let norm_t = prefix_t[j_start + overlap] - prefix_t[j_start];
        (norm_r, norm_t)
    };

    // Exact `u128::isqrt()` + `i128` interval `[score_lo, score_hi]` for lag `s`.
    let score_interval = |s: usize, norm_r: u128, norm_t: u128| -> Option<(i128, i128)> {
        let denom = (norm_r * norm_t).isqrt();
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

    // Pass 1a: pure-`f64` branchless scout (zero `isqrt`, zero `i128` div) to locate the
    // peak candidate `s_scout` immediately so Pass 1b starts with a tight `best_lo` floor.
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
        let r2 = signed_d2 / ((norm_r as f64) * (norm_t as f64));
        if r2 > scout_best_r2 {
            scout_best_r2 = r2;
            scout_s = Some(s);
        }
    }

    let Some(s_init) = scout_s else {
        return 0;
    };

    // Pass 1b: seed `(best_lo, best_lag)` from `s_init`, then sweep all other lags using a
    // mathematically sound `f64` rejection filter that proves `score_hi(s) < best_lo`
    // without calling `u128::isqrt()` or `i128` division on clear losers.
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

    // Certified fast exit: `best_lag`'s exact score strictly exceeds every other lag's
    // upper bound -> mathematically guaranteed global winner with 0 exact dot products!
    if best_lo > max_other_hi {
        return best_lag;
    }

    // Pass 2a: compute exact `i128` score of `best_lag` first to tighten the lower floor.
    let mut exact_best_score = exact_score_for_lag(
        ref_centered,
        tgt_centered,
        prefix_r,
        prefix_t,
        best_lag,
    )
    .unwrap_or(i128::MIN);
    let mut exact_best_lag = best_lag;

    if exact_best_score >= best_lo && exact_best_score > max_other_hi {
        return exact_best_lag;
    }

    // Pass 2b: collect every remaining lag whose `score_hi` can still beat or tie-win over
    // `(exact_best_score, exact_best_lag)`, sort in exact best-first order, and branch-and-bound.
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
        if let Some(score) =
            exact_score_for_lag(ref_centered, tgt_centered, prefix_r, prefix_t, lag)
        {
            if is_better_lag(score, lag, exact_best_score, exact_best_lag) {
                exact_best_score = score;
                exact_best_lag = lag;
            }
        }
    }

    exact_best_lag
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
    let ref_sum: i64 = (ref_rms.iter().map(|&v| v as u64).sum::<u64>() * 4) as i64;
    let tgt_sum: i64 = (tgt_rms.iter().map(|&v| v as u64).sum::<u64>() * 4) as i64;
    let ref_mean = ref_sum / ref_rms.len() as i64;
    let tgt_mean = tgt_sum / tgt_rms.len() as i64;

    // Only indices `< r_eff` and `< t_eff` can participate in any lag in `[lag_lo, lag_hi]`.
    let r_eff = ref_rms.len().min((tgt_rms.len() as isize + lag_hi) as usize);
    let t_eff = tgt_rms.len().min((ref_rms.len() as isize - lag_lo) as usize);

    let ref_mean_i32 = ref_mean as i32;
    let ref_centered: Vec<i32> = ref_rms[..r_eff]
        .iter()
        .map(|&v| ((v as i32) << 2) - ref_mean_i32)
        .collect();
    let mut prefix_r = Vec::with_capacity(r_eff + 1);
    prefix_r.push(0u128);
    let mut acc_r: u128 = 0;
    prefix_r.extend(ref_centered.iter().map(|&c| {
        let c64 = c as i64;
        acc_r += (c64 * c64) as u128;
        acc_r
    }));

    let tgt_mean_i32 = tgt_mean as i32;
    let tgt_centered: Vec<i32> = tgt_rms[..t_eff]
        .iter()
        .map(|&v| ((v as i32) << 2) - tgt_mean_i32)
        .collect();
    let mut prefix_t = Vec::with_capacity(t_eff + 1);
    prefix_t.push(0u128);
    let mut acc_t: u128 = 0;
    prefix_t.extend(tgt_centered.iter().map(|&c| {
        let c64 = c as i64;
        acc_t += (c64 * c64) as u128;
        acc_t
    }));

    if acc_r == 0 || acc_t == 0 {
        return 0;
    }

    let span = (lag_hi - lag_lo) as usize;
    let num_lags = span + 1;
    let k_eff = r_eff.max(t_eff);

    let best_lag = if num_lags <= 4 || (num_lags as u128) * (k_eff as u128) <= 16_384 {
        sync_offset_direct(
            &ref_centered,
            &tgt_centered,
            &prefix_r,
            &prefix_t,
            lag_lo,
            lag_hi,
        )
    } else {
        let block_b = choose_fft_block_size(t_eff, span);
        sync_offset_fft_blocked(
            &ref_centered,
            &tgt_centered,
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
        let mut gen = |len: usize| -> Vec<i32> {
            (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    ((seed % 200_000) as i32) - 100_000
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
                    t[j] = r[i as usize] / 2 + (t[j] / 16);
                }
            }
            let mut prefix_r = Vec::with_capacity(r_len + 1);
            let mut acc_r = 0u128;
            prefix_r.push(0);
            for &v in &r {
                acc_r += (v as i64 * v as i64) as u128;
                prefix_r.push(acc_r);
            }
            let mut prefix_t = Vec::with_capacity(t_len + 1);
            let mut acc_t = 0u128;
            prefix_t.push(0);
            for &v in &t {
                acc_t += (v as i64 * v as i64) as u128;
                prefix_t.push(acc_t);
            }

            let direct = sync_offset_direct(&r, &t, &prefix_r, &prefix_t, lag_lo, lag_hi);
            let fft = sync_offset_fft_blocked(
                &r, &t, &prefix_r, &prefix_t, acc_r, acc_t, lag_lo, lag_hi, block_b,
            );
            assert_eq!(fft, direct, "block_b={block_b}, planted={planted}");
        }
    }
}
