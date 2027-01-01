//! Non-destructive audio clip editing operations:
//! trimming, marker splitting, peak normalization, gain, fade curves,
//! DC-offset removal, and silence trimming.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::fast_math::abs_f32;
use crate::meter::dbfs_to_linear;
use crate::SerenadeError;

/// Fade curve characteristic for fade-in / fade-out operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadeCurve {
    /// Linear ramp: $y = t$.
    Linear,
    /// Smooth cosine S-curve: $y = \frac{1 - \cos(\pi t)}{2}$.
    Cosine,
    /// Smooth cubic step: $y = 3t^2 - 2t^3$.
    SmoothStep,
}

impl FadeCurve {
    /// Evaluates the curve factor at normalized progress $t \in [0.0, 1.0]$.
    pub fn factor(&self, t: f32) -> f32 {
        let clamped = if t < 0.0 {
            0.0
        } else if t > 1.0 {
            1.0
        } else {
            t
        };

        match self {
            Self::Linear => clamped,
            Self::Cosine => 0.5 * (1.0 - libm::cosf(PI * clamped)),
            Self::SmoothStep => clamped * clamped * (3.0 - 2.0 * clamped),
        }
    }
}

/// A named, timestamped cue marker placed along an audio clip timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marker {
    /// Unique marker identifier.
    pub id: u32,
    /// Descriptive name or label.
    pub name: String,
    /// Absolute frame offset within the clip.
    pub frame_index: u64,
    /// Timestamp offset in milliseconds.
    pub timestamp_ms: u64,
}

/// An in-memory audio clip representation storing interleaved PCM frames
/// and associated timeline markers.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioClip {
    /// Channel count (1 = mono, 2 = stereo).
    pub channels: u16,
    /// Sample rate in Hz (e.g. 48000).
    pub sample_rate: u32,
    /// Interleaved 32-bit floating point audio samples in range [-1.0, 1.0].
    pub samples: Vec<f32>,
    /// Timeline cue markers.
    pub markers: Vec<Marker>,
}

impl AudioClip {
    /// Creates a new audio clip.
    pub fn new(
        channels: u16,
        sample_rate: u32,
        samples: Vec<f32>,
        markers: Vec<Marker>,
    ) -> Result<Self, SerenadeError> {
        if channels == 0 || channels > 2 {
            return Err(SerenadeError::InvalidFormat("channels must be 1 (mono) or 2 (stereo)"));
        }
        let ch = channels;
        if sample_rate == 0 {
            return Err(SerenadeError::InvalidSampleRate);
        }
        if samples.len() % (ch as usize) != 0 {
            return Err(SerenadeError::InvalidFormat("samples len not aligned to channels"));
        }
        Ok(Self {
            channels: ch,
            sample_rate,
            samples,
            markers,
        })
    }

    /// Total number of multi-channel frames in the clip.
    pub fn frame_count(&self) -> usize {
        let ch = (self.channels as usize).max(1);
        self.samples.len() / ch
    }

    /// Duration of the audio clip in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        let frames = self.frame_count() as u64;
        let sr = (self.sample_rate as u64).max(1);
        frames.saturating_mul(1000) / sr
    }

    /// Non-destructively trims the clip to `[start_frame, end_frame)`.
    ///
    /// Markers within the trimmed window are retained and re-indexed.
    pub fn trim(&self, start_frame: usize, end_frame: usize) -> Result<Self, SerenadeError> {
        let total = self.frame_count();
        if start_frame > end_frame || end_frame > total {
            return Err(SerenadeError::InvalidEditRange {
                start: start_frame,
                end: end_frame,
                total,
            });
        }

        let ch = self.channels as usize;
        let sample_start = start_frame * ch;
        let sample_end = end_frame * ch;
        let trimmed_samples = self.samples[sample_start..sample_end].to_vec();

        let mut trimmed_markers = Vec::new();
        let start_u64 = start_frame as u64;
        let end_u64 = end_frame as u64;

        for m in &self.markers {
            if m.frame_index >= start_u64 && m.frame_index < end_u64 {
                let new_frame = m.frame_index - start_u64;
                let new_ts = (new_frame * 1000) / (self.sample_rate as u64);
                trimmed_markers.push(Marker {
                    id: m.id,
                    name: m.name.clone(),
                    frame_index: new_frame,
                    timestamp_ms: new_ts,
                });
            }
        }

        Ok(Self {
            channels: self.channels,
            sample_rate: self.sample_rate,
            samples: trimmed_samples,
            markers: trimmed_markers,
        })
    }

    /// Splits the clip into multiple clips at the locations of all markers.
    ///
    /// The clips are returned in chronological order.
    pub fn split_at_markers(&self) -> Result<Vec<Self>, SerenadeError> {
        let total = self.frame_count();
        if self.markers.is_empty() || total == 0 {
            return Ok(vec![self.clone()]);
        }

        // Collect and sort marker frame offsets (O(M log M))
        let mut split_points: Vec<usize> = self
            .markers
            .iter()
            .map(|m| (m.frame_index as usize).min(total))
            .collect();
        split_points.sort_unstable();
        split_points.dedup();

        // Pre-sort marker references by (frame_index, original_index) once so partitioning
        // across all segments is O(M log M) total instead of O(M^2).
        let mut marker_order: Vec<(u64, usize)> = self
            .markers
            .iter()
            .enumerate()
            .map(|(idx, m)| (m.frame_index, idx))
            .collect();
        marker_order.sort_unstable();

        let ch = self.channels as usize;
        let sr_u64 = (self.sample_rate as u64).max(1);
        let mut result = Vec::with_capacity(split_points.len() + 1);
        let mut cur = 0usize;
        let mut m_cursor = 0usize;

        let mut push_segment = |start: usize, end: usize| {
            let start_u64 = start as u64;
            let end_u64 = end as u64;
            while m_cursor < marker_order.len() && marker_order[m_cursor].0 < start_u64 {
                m_cursor += 1;
            }
            let seg_m_start = m_cursor;
            while m_cursor < marker_order.len() && marker_order[m_cursor].0 < end_u64 {
                m_cursor += 1;
            }
            let mut seg_markers = Vec::with_capacity(m_cursor - seg_m_start);
            for &(_, orig_idx) in &marker_order[seg_m_start..m_cursor] {
                let m = &self.markers[orig_idx];
                let new_frame = m.frame_index - start_u64;
                let new_ts = (new_frame * 1000) / sr_u64;
                seg_markers.push(Marker {
                    id: m.id,
                    name: m.name.clone(),
                    frame_index: new_frame,
                    timestamp_ms: new_ts,
                });
            }
            let seg_samples = self.samples[start * ch..end * ch].to_vec();
            result.push(Self {
                channels: self.channels,
                sample_rate: self.sample_rate,
                samples: seg_samples,
                markers: seg_markers,
            });
        };

        for &pt in &split_points {
            if pt > cur {
                push_segment(cur, pt);
                cur = pt;
            }
        }

        if cur < total {
            push_segment(cur, total);
        }

        Ok(result)
    }

    /// Normalizes the peak level to `target_linear` (e.g. 1.0 for 0 dBFS or 0.988 for -0.1 dBFS).
    ///
    /// Returns the applied linear gain factor.
    pub fn normalize_peak(&mut self, target_linear: f32) -> Result<f32, SerenadeError> {
        if target_linear <= 0.0 || !target_linear.is_finite() {
            return Err(SerenadeError::InvalidParameter("target_linear must be positive and finite"));
        }

        let mut max0 = 0.0f32;
        let mut max1 = 0.0f32;
        let mut max2 = 0.0f32;
        let mut max3 = 0.0f32;
        let chunks = self.samples.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            let a0 = if c[0].is_finite() { abs_f32(c[0]) } else { 0.0 };
            let a1 = if c[1].is_finite() { abs_f32(c[1]) } else { 0.0 };
            let a2 = if c[2].is_finite() { abs_f32(c[2]) } else { 0.0 };
            let a3 = if c[3].is_finite() { abs_f32(c[3]) } else { 0.0 };
            if a0 > max0 { max0 = a0; }
            if a1 > max1 { max1 = a1; }
            if a2 > max2 { max2 = a2; }
            if a3 > max3 { max3 = a3; }
        }
        let mut max_abs = max0.max(max1).max(max2.max(max3));
        for &s in rem {
            let a = if s.is_finite() { abs_f32(s) } else { 0.0 };
            if a > max_abs {
                max_abs = a;
            }
        }

        if max_abs <= 1e-9 || !max_abs.is_finite() {
            return Ok(1.0);
        }

        let gain = target_linear / max_abs;
        if !gain.is_finite() {
            return Ok(1.0);
        }
        self.apply_gain(gain);
        Ok(gain)
    }

    /// Applies a constant linear gain multiplier to all samples.
    pub fn apply_gain(&mut self, gain_linear: f32) {
        for s in &mut self.samples {
            *s *= gain_linear;
        }
    }

    /// Applies gain specified in dB.
    pub fn apply_gain_db(&mut self, gain_db: f32) {
        let linear = dbfs_to_linear(gain_db);
        self.apply_gain(linear);
    }

    /// Applies a fade-in curve to the first `duration_frames` of the clip.
    pub fn fade_in(&mut self, duration_frames: usize, curve: FadeCurve) -> Result<(), SerenadeError> {
        let total = self.frame_count();
        let n = duration_frames.min(total);
        if n == 0 {
            return Ok(());
        }

        let ch = self.channels as usize;
        apply_fade_range(&mut self.samples[..n * ch], ch, n, curve, false);
        Ok(())
    }

    /// Applies a fade-out curve to the last `duration_frames` of the clip.
    pub fn fade_out(&mut self, duration_frames: usize, curve: FadeCurve) -> Result<(), SerenadeError> {
        let total = self.frame_count();
        let n = duration_frames.min(total);
        if n == 0 {
            return Ok(());
        }

        let ch = self.channels as usize;
        let start_sample = (total - n) * ch;
        apply_fade_range(&mut self.samples[start_sample..], ch, n, curve, true);
        Ok(())
    }

    /// Computes and removes DC offset independently from each audio channel.
    pub fn remove_dc_offset(&mut self) {
        let total_frames = self.frame_count();
        if total_frames == 0 {
            return;
        }

        let ch = self.channels as usize;
        if ch == 1 {
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s3 = 0.0f64;
            let chunks = self.samples.chunks_exact(4);
            let rem = chunks.remainder();
            for c in chunks {
                s0 += if c[0].is_finite() { c[0] as f64 } else { 0.0 };
                s1 += if c[1].is_finite() { c[1] as f64 } else { 0.0 };
                s2 += if c[2].is_finite() { c[2] as f64 } else { 0.0 };
                s3 += if c[3].is_finite() { c[3] as f64 } else { 0.0 };
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for &v in rem {
                if v.is_finite() {
                    sum += v as f64;
                }
            }
            let mean = (sum / total_frames as f64) as f32;
            for v in &mut self.samples {
                *v -= mean;
            }
        } else {
            let mut l0 = 0.0f64;
            let mut r0 = 0.0f64;
            let mut l1 = 0.0f64;
            let mut r1 = 0.0f64;
            let chunks = self.samples.chunks_exact(4);
            let rem = chunks.remainder();
            for c in chunks {
                l0 += if c[0].is_finite() { c[0] as f64 } else { 0.0 };
                r0 += if c[1].is_finite() { c[1] as f64 } else { 0.0 };
                l1 += if c[2].is_finite() { c[2] as f64 } else { 0.0 };
                r1 += if c[3].is_finite() { c[3] as f64 } else { 0.0 };
            }
            let mut sum_l = l0 + l1;
            let mut sum_r = r0 + r1;
            for pair in rem.chunks_exact(2) {
                if pair[0].is_finite() { sum_l += pair[0] as f64; }
                if pair[1].is_finite() { sum_r += pair[1] as f64; }
            }
            let mean_l = (sum_l / total_frames as f64) as f32;
            let mean_r = (sum_r / total_frames as f64) as f32;
            for pair in self.samples.chunks_exact_mut(2) {
                pair[0] -= mean_l;
                pair[1] -= mean_r;
            }
        }
    }

    /// Trims silence from the beginning and end of the clip based on a dBFS threshold.
    pub fn trim_silence(
        &self,
        threshold_dbfs: f32,
        _min_silence_frames: usize,
    ) -> Result<Self, SerenadeError> {
        let total = self.frame_count();
        if total == 0 {
            return Ok(self.clone());
        }

        let threshold_linear = dbfs_to_linear(threshold_dbfs);
        let ch = self.channels as usize;

        let first_audible = if ch == 1 {
            self.samples.iter().position(|&s| abs_f32(s) >= threshold_linear)
        } else {
            self.samples
                .chunks_exact(2)
                .position(|p| abs_f32(p[0]) >= threshold_linear || abs_f32(p[1]) >= threshold_linear)
        };

        let start = match first_audible {
            Some(f) => f,
            None => {
                // Entire clip is silent
                return Ok(Self {
                    channels: self.channels,
                    sample_rate: self.sample_rate,
                    samples: Vec::new(),
                    markers: Vec::new(),
                });
            }
        };

        let last_audible = if ch == 1 {
            self.samples[start..]
                .iter()
                .rposition(|&s| abs_f32(s) >= threshold_linear)
                .map_or(start, |rel| start + rel)
        } else {
            self.samples[start * 2..]
                .chunks_exact(2)
                .rposition(|p| abs_f32(p[0]) >= threshold_linear || abs_f32(p[1]) >= threshold_linear)
                .map_or(start, |rel| start + rel)
        };

        self.trim(start, last_audible + 1)
    }
}

/// Applies a fade-in (`fade_out == false`) or fade-out (`fade_out == true`) across `n` frames.
///
/// For `FadeCurve::Cosine`, replaces per-sample `libm::cosf` with a stable `f64` incremental
/// rotation oscillator resynchronized every 4096 frames (`< 1e-12` error vs exact `cos`).
fn apply_fade_range(samples: &mut [f32], ch: usize, n: usize, curve: FadeCurve, fade_out: bool) {
    if n == 0 {
        return;
    }
    if n == 1 {
        let factor = if fade_out { 1.0 } else { 0.0 };
        for s in &mut samples[..ch] {
            *s *= factor;
        }
        return;
    }

    let inv_denom = 1.0f32 / ((n - 1) as f32);
    match curve {
        FadeCurve::Linear => {
            if ch == 1 {
                for (i, s) in samples[..n].iter_mut().enumerate() {
                    let u = (i as f32) * inv_denom;
                    let f = if fade_out { 1.0 - u } else { u };
                    *s *= f;
                }
            } else {
                for (i, pair) in samples[..n * 2].chunks_exact_mut(2).enumerate() {
                    let u = (i as f32) * inv_denom;
                    let f = if fade_out { 1.0 - u } else { u };
                    pair[0] *= f;
                    pair[1] *= f;
                }
            }
        }
        FadeCurve::SmoothStep => {
            if ch == 1 {
                for (i, s) in samples[..n].iter_mut().enumerate() {
                    let u = (i as f32) * inv_denom;
                    let t = if fade_out { 1.0 - u } else { u };
                    let f = t * t * (3.0 - 2.0 * t);
                    *s *= f;
                }
            } else {
                for (i, pair) in samples[..n * 2].chunks_exact_mut(2).enumerate() {
                    let u = (i as f32) * inv_denom;
                    let t = if fade_out { 1.0 - u } else { u };
                    let f = t * t * (3.0 - 2.0 * t);
                    pair[0] *= f;
                    pair[1] *= f;
                }
            }
        }
        FadeCurve::Cosine => {
            // 4-lane parallel stable incremental rotation oscillator in f64:
            //   angle_k = k * delta, where delta = PI / (n - 1)
            //   fade_in : 0.5 * (1 - cos(angle_k))
            //   fade_out: 0.5 * (1 - cos(PI - angle_k)) = 0.5 * (1 + cos(angle_k))
            // Advancing 4 independent lanes by 4*delta breaks FP loop-carried latency by 4x.
            const RESYNC_INTERVAL: usize = 4096;
            let delta = core::f64::consts::PI / ((n - 1) as f64);
            let step4 = 4.0 * delta;
            let half_sin4 = libm::sin(0.5 * step4);
            let alpha4 = 2.0 * half_sin4 * half_sin4;
            let beta4 = libm::sin(step4);
            let sign = if fade_out { 1.0f64 } else { -1.0f64 };

            let mut frame = 0usize;
            while frame < n {
                let block_end = (frame + RESYNC_INTERVAL).min(n);
                let mut c = [
                    libm::cos((frame as f64) * delta),
                    libm::cos(((frame + 1) as f64) * delta),
                    libm::cos(((frame + 2) as f64) * delta),
                    libm::cos(((frame + 3) as f64) * delta),
                ];
                let mut s = [
                    libm::sin((frame as f64) * delta),
                    libm::sin(((frame + 1) as f64) * delta),
                    libm::sin(((frame + 2) as f64) * delta),
                    libm::sin(((frame + 3) as f64) * delta),
                ];

                let full_end = frame + ((block_end - frame) & !3);
                if ch == 1 {
                    for quad in samples[frame..full_end].chunks_exact_mut(4) {
                        for k in 0..4 {
                            quad[k] *= (0.5 * (1.0 + sign * c[k])) as f32;
                            let dc = alpha4 * c[k] + beta4 * s[k];
                            let ds = beta4 * c[k] - alpha4 * s[k];
                            c[k] -= dc;
                            s[k] += ds;
                        }
                    }
                    for (k, sample) in samples[full_end..block_end].iter_mut().enumerate() {
                        *sample *= (0.5 * (1.0 + sign * c[k])) as f32;
                    }
                } else {
                    for oct in samples[frame * 2..full_end * 2].chunks_exact_mut(8) {
                        for k in 0..4 {
                            let f = (0.5 * (1.0 + sign * c[k])) as f32;
                            oct[k * 2] *= f;
                            oct[k * 2 + 1] *= f;
                            let dc = alpha4 * c[k] + beta4 * s[k];
                            let ds = beta4 * c[k] - alpha4 * s[k];
                            c[k] -= dc;
                            s[k] += ds;
                        }
                    }
                    for (k, pair) in samples[full_end * 2..block_end * 2]
                        .chunks_exact_mut(2)
                        .enumerate()
                    {
                        let f = (0.5 * (1.0 + sign * c[k])) as f32;
                        pair[0] *= f;
                        pair[1] *= f;
                    }
                }
                frame = block_end;
            }
        }
    }
}
