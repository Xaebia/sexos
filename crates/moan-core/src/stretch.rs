// SPDX-License-Identifier: GPL-3.0-only
//! Signalsmith-inspired pitch-preserving elastic time-stretcher & pitch-shifter.
//! Supports `0.25x..=4.0x` tempo scaling and `-12.0..=+12.0` semitone pitch shifting
//! on stereo 48 kHz audio using phase-locked stereo WSOLA with normalized cross-correlation,
//! cubic Catmull-Rom resampling, anti-alias filtering, and optional vocal formant preservation.
//! Pure `#![no_std]` + `alloc`, zero `unsafe`.

use crate::{
    dsp_math::{abs_f32, cos_f32, exp2_f32, floor_f32, round_f32, sin_f32, sqrt_f32, TAU},
    Frame, RATE,
};
use alloc::{vec, vec::Vec};

pub const MIN_TEMPO_RATIO: f32 = 0.25;
pub const MAX_TEMPO_RATIO: f32 = 4.0;
pub const MIN_PITCH_SEMITONES: f32 = -12.0;
pub const MAX_PITCH_SEMITONES: f32 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StretchError {
    InvalidParameter,
    Memory,
}

/// Configuration for [`ElasticStretch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StretchConfig {
    /// Tempo multiplier in `0.25..=4.0`.
    /// `0.5` plays at half speed (2x duration); `2.0` plays at double speed (0.5x duration).
    pub tempo_ratio: f32,
    /// Pitch shift in `-12.0..=+12.0` semitones (`0.0` = pitch-preserving time stretch).
    pub pitch_semitones: f32,
    /// Preserves vocal tract spectral envelope when shifting pitch to avoid chipmunk timbre.
    pub formant_preserve: bool,
    /// Audio sample rate in Hz (default 48,000 Hz).
    pub sample_rate: u32,
}

impl Default for StretchConfig {
    fn default() -> Self {
        Self {
            tempo_ratio: 1.0,
            pitch_semitones: 0.0,
            formant_preserve: false,
            sample_rate: RATE,
        }
    }
}

impl StretchConfig {
    pub fn validate(&self) -> Result<(), StretchError> {
        if !self.tempo_ratio.is_finite()
            || !(MIN_TEMPO_RATIO..=MAX_TEMPO_RATIO).contains(&self.tempo_ratio)
        {
            return Err(StretchError::InvalidParameter);
        }
        if !self.pitch_semitones.is_finite()
            || !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&self.pitch_semitones)
        {
            return Err(StretchError::InvalidParameter);
        }
        if !(8000..=192_000).contains(&self.sample_rate) {
            return Err(StretchError::InvalidParameter);
        }
        Ok(())
    }
}

/// Phase-locked stereo WSOLA time-stretcher & pitch-shifter.
#[derive(Clone, Debug)]
pub struct ElasticStretch {
    config: StretchConfig,
}

impl ElasticStretch {
    pub fn new(tempo_ratio: f32, pitch_semitones: f32) -> Result<Self, StretchError> {
        Self::with_config(StretchConfig {
            tempo_ratio,
            pitch_semitones,
            formant_preserve: false,
            sample_rate: RATE,
        })
    }

    /// Creates a formant-preserving vocal pitch/time processor (prevents chipmunk coloration).
    pub fn vocal(tempo_ratio: f32, pitch_semitones: f32) -> Result<Self, StretchError> {
        Self::with_config(StretchConfig {
            tempo_ratio,
            pitch_semitones,
            formant_preserve: true,
            sample_rate: RATE,
        })
    }

    pub fn with_config(config: StretchConfig) -> Result<Self, StretchError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> StretchConfig {
        self.config
    }

    /// Processes stereo 48 kHz `Frame`s and returns the time-stretched / pitch-shifted result.
    pub fn process_frames(&self, source: &[Frame]) -> Result<Vec<Frame>, StretchError> {
        if source.is_empty() {
            return Ok(Vec::new());
        }
        if abs_f32(self.config.tempo_ratio - 1.0) < 1e-6
            && abs_f32(self.config.pitch_semitones) < 1e-4
        {
            let mut out = Vec::new();
            out.try_reserve_exact(source.len())
                .map_err(|_| StretchError::Memory)?;
            out.extend_from_slice(source);
            return Ok(out);
        }

        let mut f32_in = Vec::new();
        f32_in
            .try_reserve_exact(source.len())
            .map_err(|_| StretchError::Memory)?;
        const INV_I16: f32 = 1.0 / 32768.0;
        for &f in source {
            f32_in.push([f[0] as f32 * INV_I16, f[1] as f32 * INV_I16]);
        }

        let processed = self.process_f32(&f32_in)?;
        let mut out = Vec::new();
        out.try_reserve_exact(processed.len())
            .map_err(|_| StretchError::Memory)?;
        for s in processed {
            out.push([
                round_f32(s[0] * 32768.0).clamp(-32768.0, 32767.0) as i16,
                round_f32(s[1] * 32768.0).clamp(-32768.0, 32767.0) as i16,
            ]);
        }
        Ok(out)
    }

    /// Processes stereo `f32` audio buffers without modifying pitch when `pitch_semitones == 0.0`.
    pub fn process_f32(&self, source: &[[f32; 2]]) -> Result<Vec<[f32; 2]>, StretchError> {
        if source.is_empty() {
            return Ok(Vec::new());
        }
        if abs_f32(self.config.tempo_ratio - 1.0) < 1e-6
            && abs_f32(self.config.pitch_semitones) < 1e-4
        {
            let mut out = Vec::new();
            out.try_reserve_exact(source.len())
                .map_err(|_| StretchError::Memory)?;
            out.extend_from_slice(source);
            return Ok(out);
        }

        let target_len = (round_f32(source.len() as f32 / self.config.tempo_ratio) as usize).max(1);
        let pitch_ratio = exp2_f32(self.config.pitch_semitones / 12.0);
        let pitch_active = abs_f32(pitch_ratio - 1.0) > 1e-4;

        if !pitch_active {
            return wsola_phase_locked(source, target_len);
        }

        // To shift pitch by `pitch_ratio` and finish at `target_len`, first time-stretch to
        // `target_len * pitch_ratio`, then resample at step `pitch_ratio`.
        let pre_len = (round_f32(target_len as f32 * pitch_ratio) as usize).max(1);
        let mut stretched = wsola_phase_locked(source, pre_len)?;

        // Anti-alias low-pass before upward pitch shifting to prevent Nyquist foldback.
        if pitch_ratio > 1.03 {
            let cutoff = (0.44 * self.config.sample_rate as f32 / pitch_ratio)
                .clamp(2000.0, self.config.sample_rate as f32 * 0.45);
            lowpass_2pole_inplace(&mut stretched, cutoff, self.config.sample_rate as f32);
        }

        let mut resampled = resample_cubic(&stretched, pitch_ratio, target_len)?;

        if self.config.formant_preserve {
            match_spectral_envelope(source, &mut resampled, self.config.sample_rate as f32);
        }

        Ok(resampled)
    }
}

/// Phase-locked stereo WSOLA using 75%-overlap Hann grains and coarse-to-fine Normalized
/// Cross-Correlation (NCC) against the natural source continuation (`prev_in + hop`).
fn wsola_phase_locked(source: &[[f32; 2]], target_len: usize) -> Result<Vec<[f32; 2]>, StretchError> {
    if target_len == 0 || source.is_empty() {
        return Ok(Vec::new());
    }
    if source.len() == target_len {
        let mut out = Vec::new();
        out.try_reserve_exact(source.len())
            .map_err(|_| StretchError::Memory)?;
        out.extend_from_slice(source);
        return Ok(out);
    }

    let win_size = if source.len() >= 4096 {
        2048usize
    } else if source.len() >= 2048 {
        1024usize
    } else if source.len() >= 1024 {
        512usize
    } else {
        return resample_cubic_to_len(source, target_len);
    };

    let hop_out = win_size / 4; // 75% overlap: periodic Hann sums to constant 2.0
    let search_range = win_size / 2;

    let mut window = Vec::new();
    window
        .try_reserve_exact(win_size)
        .map_err(|_| StretchError::Memory)?;
    for i in 0..win_size {
        window.push(0.5 * (1.0 - cos_f32(TAU * i as f32 / win_size as f32)));
    }

    // Sanitize stereo channels once; build mono and 8-phase decimated contiguous arrays
    // (`dec8[p][t] = mono[8*t + p]`) with f64 prefix energies (`psq8`). Coarse search (`step=8`
    // candidates, `step=4` samples) maps to two unit-stride `dec8` convolutions (`conv8`), and
    // fine search (`step=2` samples) maps to four unit-stride `dec8` dot products, all with O(1)
    // energy lookup.
    let n_src = source.len();
    let mut mono = Vec::new();
    mono.try_reserve_exact(n_src)
        .map_err(|_| StretchError::Memory)?;
    let mut has_nonfinite = false;
    for &s in source {
        let l = if s[0].is_finite() { s[0] } else { has_nonfinite = true; 0.0 };
        let r = if s[1].is_finite() { s[1] } else { has_nonfinite = true; 0.0 };
        mono.push(0.5 * (l + r));
    }

    let mut dec8: [Vec<f32>; 8] = core::array::from_fn(|_| Vec::new());
    let mut psq8: [Vec<f64>; 8] = core::array::from_fn(|_| Vec::new());
    let mut acc = [0.0f64; 8];
    for p in 0..8 {
        let cap = (n_src.saturating_sub(p) + 7) / 8;
        dec8[p]
            .try_reserve_exact(cap)
            .map_err(|_| StretchError::Memory)?;
        psq8[p]
            .try_reserve_exact(cap + 1)
            .map_err(|_| StretchError::Memory)?;
        psq8[p].push(0.0);
    }
    // Single sequential pass over `mono` (avoids 8x stride-8 cache passes).
    let mut chunks = mono.chunks_exact(8);
    for ch in &mut chunks {
        for p in 0..8 {
            let v = ch[p];
            dec8[p].push(v);
            acc[p] += (v as f64) * (v as f64);
            psq8[p].push(acc[p]);
        }
    }
    for (p, &v) in chunks.remainder().iter().enumerate() {
        dec8[p].push(v);
        acc[p] += (v as f64) * (v as f64);
        psq8[p].push(acc[p]);
    }
    let psq_max = acc.into_iter().fold(0.0f64, f64::max);
    let psq_safe_floor = psq_max * 1e-9;

    let buf_len = target_len + win_size;
    let mut acc_l = vec![0.0f32; buf_len];
    let mut acc_r = vec![0.0f32; buf_len];
    let mut weight = vec![0.0f32; buf_len];

    let max_in = n_src.saturating_sub(win_size);
    let stretch_ratio = target_len as f32 / n_src as f32;

    let mut out_pos = 0usize;
    let mut prev_in = 0usize;
    let corr_len = (win_size / 2).min(512);
    let corr8 = corr_len / 8;
    let mut ref_ev = [0.0f32; 64];
    let mut ref_od = [0.0f32; 64];
    let mut ref_f2 = [0.0f32; 64];
    let mut ref_f6 = [0.0f32; 64];
    let mut dots = [0.0f32; 257];

    while out_pos < target_len {
        let in_nominal = (floor_f32(out_pos as f32 / stretch_ratio) as usize).min(max_in);

        let actual_in = if out_pos == 0 {
            0
        } else {
            let natural_ref = (prev_in + hop_out).min(max_in);
            let lo = in_nominal.saturating_sub(search_range);
            let hi = (in_nominal + search_range).min(max_in);

            if lo >= hi || natural_ref + corr_len > n_src {
                in_nominal
            } else {
                // Precompute 4 strided reference lanes (0, 2, 4, 6 mod 8) once per hop.
                let (mut e0, mut e2, mut e4, mut e6) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..corr8 {
                    let base = natural_ref + k * 8;
                    let (a0, a2, a4, a6) = (mono[base], mono[base + 2], mono[base + 4], mono[base + 6]);
                    ref_ev[k] = a0;
                    ref_f2[k] = a2;
                    ref_od[k] = a4;
                    ref_f6[k] = a6;
                    e0 += a0 * a0;
                    e2 += a2 * a2;
                    e4 += a4 * a4;
                    e6 += a6 * a6;
                }
                let e_ref4 = e0 + e4;
                let e_ref2 = e_ref4 + (e2 + e6);
                let mut best_pos = in_nominal.clamp(lo, hi);
                let mut best_ncc = -2.0f32;

                // Coarse search (`step = 8`): every candidate shares phase `p0 = lo & 7`, `p4 = (lo + 4) & 7`.
                let p0 = lo & 7;
                let p4 = (lo + 4) & 7;
                let t0 = lo >> 3;
                let t4 = (lo + 4) >> 3;
                let n_total = ((hi - lo) >> 3) + 1;
                let max_full0 = dec8[p0].len().saturating_sub(t0 + corr8).saturating_add(1);
                let max_full4 = dec8[p4].len().saturating_sub(t4 + corr8).saturating_add(1);
                let n_full = if t0 + corr8 <= dec8[p0].len() && t4 + corr8 <= dec8[p4].len() {
                    n_total.min(max_full0).min(max_full4)
                } else {
                    0
                };

                if n_full > 0 && n_full <= dots.len() {
                    let ev = &dec8[p0][t0..t0 + n_full + corr8 - 1];
                    let od = &dec8[p4][t4..t4 + n_full + corr8 - 1];
                    conv8_pair(ev, od, &ref_ev[..corr8], &ref_od[..corr8], n_full, &mut dots[..n_full]);

                    let pe = &psq8[p0];
                    let po = &psq8[p4];
                    let mut best_sq = 0.0f32;
                    for c in 0..n_full {
                        let d = dots[c];
                        if best_ncc >= 0.0 && d <= 0.0 { continue; }
                        let ee = pe[t0 + c + corr8] - pe[t0 + c];
                        let eo = po[t4 + c + corr8] - po[t4 + c];
                        let e_cand_f64 = ee + eo;
                        let e_cand = if e_cand_f64 > psq_safe_floor {
                            e_cand_f64 as f32
                        } else {
                            energy_slice(&ev[c..c + corr8]) + energy_slice(&od[c..c + corr8])
                        };
                        if best_ncc >= 0.0 && e_ref4 > 1e-8 && e_cand > 1e-8 {
                            if d * d <= best_sq * (e_ref4 * e_cand) { continue; }
                        }
                        let ncc = score_ncc(d, e_ref4, e_cand);
                        if ncc > best_ncc {
                            best_ncc = ncc;
                            best_pos = lo + (c << 3);
                            best_sq = if ncc > 0.0 { ncc * ncc * 0.99999 } else { 0.0 };
                        }
                    }
                }
                let tail_start = lo + (n_full << 3);
                if tail_start <= hi {
                    let mut pos = tail_start;
                    while pos <= hi {
                        let ncc = normalized_cross_corr(&mono, natural_ref, pos, corr_len, 4);
                        if ncc > best_ncc {
                            best_ncc = ncc;
                            best_pos = pos;
                        }
                        pos += 8;
                    }
                }

                // Fine search (`step = 2` decomposes into four contiguous `dec8` lanes).
                let fine_lo = best_pos.saturating_sub(8).max(lo);
                let fine_hi = (best_pos + 8).min(hi);
                for pos in fine_lo..=fine_hi {
                    let ncc = if pos + corr_len <= n_src {
                        let (l0, s0) = (pos & 7, pos >> 3);
                        let (l2, s2) = ((pos + 2) & 7, (pos + 2) >> 3);
                        let (l4, s4) = ((pos + 4) & 7, (pos + 4) >> 3);
                        let (l6, s6) = ((pos + 6) & 7, (pos + 6) >> 3);
                        let d = dot_unit_stride(&ref_ev[..corr8], &dec8[l0][s0..s0 + corr8])
                            + dot_unit_stride(&ref_f2[..corr8], &dec8[l2][s2..s2 + corr8])
                            + dot_unit_stride(&ref_od[..corr8], &dec8[l4][s4..s4 + corr8])
                            + dot_unit_stride(&ref_f6[..corr8], &dec8[l6][s6..s6 + corr8]);
                        let e_f64 = (psq8[l0][s0 + corr8] - psq8[l0][s0])
                            + (psq8[l2][s2 + corr8] - psq8[l2][s2])
                            + (psq8[l4][s4 + corr8] - psq8[l4][s4])
                            + (psq8[l6][s6 + corr8] - psq8[l6][s6]);
                        let e_cand = if e_f64 > psq_safe_floor {
                            e_f64 as f32
                        } else {
                            energy_slice(&dec8[l0][s0..s0 + corr8])
                                + energy_slice(&dec8[l2][s2..s2 + corr8])
                                + energy_slice(&dec8[l4][s4..s4 + corr8])
                                + energy_slice(&dec8[l6][s6..s6 + corr8])
                        };
                        score_ncc(d, e_ref2, e_cand)
                    } else {
                        normalized_cross_corr(&mono, natural_ref, pos, corr_len, 2)
                    };
                    if ncc > best_ncc {
                        best_ncc = ncc;
                        best_pos = pos;
                    }
                }
                best_pos
            }
        };

        let copy_len = win_size.min(n_src - actual_in);
        let src_s = &source[actual_in..actual_in + copy_len];
        let win_s = &window[..copy_len];
        let al_s = &mut acc_l[out_pos..out_pos + copy_len];
        let ar_s = &mut acc_r[out_pos..out_pos + copy_len];
        let wt_s = &mut weight[out_pos..out_pos + copy_len];
        if !has_nonfinite {
            for k in 0..copy_len {
                let w = win_s[k];
                let s = src_s[k];
                al_s[k] += s[0] * w;
                ar_s[k] += s[1] * w;
                wt_s[k] += w;
            }
        } else {
            for k in 0..copy_len {
                let w = win_s[k];
                let s = src_s[k];
                al_s[k] += (if s[0].is_finite() { s[0] } else { 0.0 }) * w;
                ar_s[k] += (if s[1].is_finite() { s[1] } else { 0.0 }) * w;
                wt_s[k] += w;
            }
        }

        prev_in = actual_in;
        out_pos += hop_out;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(target_len)
        .map_err(|_| StretchError::Memory)?;
    for i in 0..target_len {
        let w = weight[i];
        let inv = if w > 1e-5 { 1.0 / w } else { 1.0 };
        out.push([
            (acc_l[i] * inv).clamp(-1.0, 1.0),
            (acc_r[i] * inv).clamp(-1.0, 1.0),
        ]);
    }
    Ok(out)
}

/// Computes `n_out` consecutive coarse cross-correlation dot products (`step=8` candidate stride,
/// `step=4` sample stride) as two unit-stride `dec8` convolutions, 8 outputs at a time so every
/// reference tap is reused across 8 contiguous outputs (auto-vectorizes to 4-wide SIMD).
#[inline]
fn conv8_pair(
    ev: &[f32],
    od: &[f32],
    ref_ev: &[f32],
    ref_od: &[f32],
    n_out: usize,
    out: &mut [f32],
) {
    let taps = ref_ev.len();
    let mut c = 0usize;
    while c + 8 <= n_out {
        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        for k in 0..taps {
            let re = ref_ev[k];
            let ro = ref_od[k];
            let es = &ev[c + k..c + k + 8];
            let os = &od[c + k..c + k + 8];
            for m in 0..4 {
                a0[m] += re * es[m] + ro * os[m];
                a1[m] += re * es[m + 4] + ro * os[m + 4];
            }
        }
        out[c..c + 4].copy_from_slice(&a0);
        out[c + 4..c + 8].copy_from_slice(&a1);
        c += 8;
    }
    while c < n_out {
        out[c] = dot_unit_stride(ref_ev, &ev[c..c + taps])
            + dot_unit_stride(ref_od, &od[c..c + taps]);
        c += 1;
    }
}

#[inline(always)]
fn dot_unit_stride(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in ca.by_ref().zip(cb.by_ref()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder()) {
        sum += x * y;
    }
    sum
}

#[inline(always)]
fn energy_slice(a: &[f32]) -> f32 {
    dot_unit_stride(a, a)
}

#[inline(always)]
fn score_ncc(dot: f32, e_ref: f32, e_cand: f32) -> f32 {
    let denom = sqrt_f32(e_ref * e_cand);
    if denom > 1e-8 {
        dot / denom
    } else if e_ref < 1e-8 && e_cand < 1e-8 {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn normalized_cross_corr(
    mono: &[f32],
    ref_pos: usize,
    cand_pos: usize,
    len: usize,
    step: usize,
) -> f32 {
    let max_len = len
        .min(mono.len().saturating_sub(ref_pos))
        .min(mono.len().saturating_sub(cand_pos));
    if max_len == 0 {
        return -1.0;
    }
    let mut dot = 0.0f32;
    let mut e_ref = 0.0f32;
    let mut e_cand = 0.0f32;
    let mut i = 0usize;
    while i < max_len {
        let a = mono[ref_pos + i];
        let b = mono[cand_pos + i];
        dot += a * b;
        e_ref += a * a;
        e_cand += b * b;
        i += step;
    }
    let denom = sqrt_f32(e_ref * e_cand);
    if denom > 1e-8 {
        dot / denom
    } else if e_ref < 1e-8 && e_cand < 1e-8 {
        1.0
    } else {
        0.0
    }
}

/// 4-point Catmull-Rom cubic interpolation at fractional index `pos`.
#[inline]
fn sample_cubic(src: &[[f32; 2]], pos: f32) -> [f32; 2] {
    let last = src.len() - 1;
    let i1 = if pos <= 0.0 { 0 } else { (pos as usize).min(last) };
    let t = (pos - i1 as f32).clamp(0.0, 1.0);
    let i0 = i1.saturating_sub(1);
    let i2 = (i1 + 1).min(last);
    let i3 = (i1 + 2).min(last);

    let t2 = t * t;
    let t3 = t2 * t;
    let (p0, p1, p2, p3) = (src[i0], src[i1], src[i2], src[i3]);
    let vl = 0.5
        * ((2.0 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3);
    let vr = 0.5
        * ((2.0 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3);
    [vl.clamp(-1.0, 1.0), vr.clamp(-1.0, 1.0)]
}

fn resample_cubic(
    src: &[[f32; 2]],
    step: f32,
    target_len: usize,
) -> Result<Vec<[f32; 2]>, StretchError> {
    if src.is_empty() || target_len == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(target_len)
        .map_err(|_| StretchError::Memory)?;
    for i in 0..target_len {
        let pos = i as f32 * step;
        out.push(sample_cubic(src, pos));
    }
    Ok(out)
}

fn resample_cubic_to_len(
    src: &[[f32; 2]],
    target_len: usize,
) -> Result<Vec<[f32; 2]>, StretchError> {
    if src.is_empty() || target_len == 0 {
        return Ok(Vec::new());
    }
    if src.len() == 1 {
        let mut out = Vec::new();
        out.try_reserve_exact(target_len)
            .map_err(|_| StretchError::Memory)?;
        out.resize(target_len, src[0]);
        return Ok(out);
    }
    let step = (src.len() - 1) as f32 / (target_len.max(1) as f32);
    resample_cubic(src, step, target_len)
}

fn lowpass_2pole_inplace(buf: &mut [[f32; 2]], cutoff_hz: f32, sample_rate: f32) {
    let w0 = TAU * cutoff_hz / sample_rate;
    let cos_w0 = cos_f32(w0);
    let alpha = sin_f32(w0) / (2.0 * 0.70710678);
    let a0 = 1.0 + alpha;
    let b1 = (1.0 - cos_w0) / a0;
    let b0 = 0.5 * b1;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut z1_l = 0.0f32;
    let mut z2_l = 0.0f32;
    let mut z1_r = 0.0f32;
    let mut z2_r = 0.0f32;
    for f in buf.iter_mut() {
        let xl = f[0];
        let yl = b0 * xl + z1_l;
        z1_l = b1 * xl - a1 * yl + z2_l;
        z2_l = b2 * xl - a2 * yl;
        f[0] = yl;

        let xr = f[1];
        let yr = b0 * xr + z1_r;
        z1_r = b1 * xr - a1 * yr + z2_r;
        z2_r = b2 * xr - a2 * yr;
        f[1] = yr;
    }
}

/// 4-band allpass-aligned Linkwitz-Riley spectral envelope matcher to preserve vocal formants
/// when shifting pitch.
fn match_spectral_envelope(orig: &[[f32; 2]], shifted: &mut [[f32; 2]], sample_rate: f32) {
    if orig.is_empty() || shifted.is_empty() {
        return;
    }
    let env_orig = band_rms_4(orig, sample_rate);
    let env_shift = band_rms_4(shifted, sample_rate);

    let mut gains = [1.0f32; 4];
    for b in 0..4 {
        if env_shift[b] > 1e-5 && env_orig[b] > 1e-5 {
            gains[b] = (env_orig[b] / env_shift[b]).clamp(0.35, 2.8);
        }
    }

    let mut bank = BandSplit4::new(sample_rate);
    for f in shifted.iter_mut() {
        let bands = bank.split(*f);
        f[0] = (bands[0][0] * gains[0]
            + bands[1][0] * gains[1]
            + bands[2][0] * gains[2]
            + bands[3][0] * gains[3])
            .clamp(-1.0, 1.0);
        f[1] = (bands[0][1] * gains[0]
            + bands[1][1] * gains[1]
            + bands[2][1] * gains[2]
            + bands[3][1] * gains[3])
            .clamp(-1.0, 1.0);
    }
}

fn band_rms_4(buf: &[[f32; 2]], sample_rate: f32) -> [f32; 4] {
    let mut bank = BandSplit4::new(sample_rate);
    let mut sum_sq = [0.0f64; 4];
    for &f in buf {
        let bands = bank.split(f);
        for (b, s) in bands.iter().enumerate() {
            sum_sq[b] += 0.5 * ((s[0] as f64) * (s[0] as f64) + (s[1] as f64) * (s[1] as f64));
        }
    }
    let n = (buf.len() as f64).max(1.0);
    core::array::from_fn(|b| sqrt_f32((sum_sq[b] / n) as f32))
}

struct Lr2 {
    lp_b: [f32; 3],
    hp_b: [f32; 3],
    a: [f32; 2],
    lz1: [f32; 2],
    lz2: [f32; 2],
    hz1: [f32; 2],
    hz2: [f32; 2],
}

impl Lr2 {
    fn new(freq_hz: f32, sample_rate: f32) -> Self {
        let fc = freq_hz.clamp(20.0, sample_rate * 0.45);
        let w0 = TAU * fc / sample_rate;
        let cos_w0 = cos_f32(w0);
        let alpha = sin_f32(w0); // Q = 0.5 -> 2*Q = 1.0
        let a0 = 1.0 + alpha;
        let lb1 = (1.0 - cos_w0) / a0;
        let hb0 = (0.5 * (1.0 + cos_w0)) / a0;
        Self {
            lp_b: [0.5 * lb1, lb1, 0.5 * lb1],
            hp_b: [hb0, -(1.0 + cos_w0) / a0, hb0],
            a: [(-2.0 * cos_w0) / a0, (1.0 - alpha) / a0],
            lz1: [0.0; 2],
            lz2: [0.0; 2],
            hz1: [0.0; 2],
            hz2: [0.0; 2],
        }
    }

    #[inline(always)]
    fn split(&mut self, x: [f32; 2]) -> ([f32; 2], [f32; 2]) {
        let (lb0, lb1, lb2) = (self.lp_b[0], self.lp_b[1], self.lp_b[2]);
        let (hb0, hb1, hb2) = (self.hp_b[0], self.hp_b[1], self.hp_b[2]);
        let (a0, a1) = (self.a[0], self.a[1]);

        let vl = x[0];
        let yl0 = lb0 * vl + self.lz1[0];
        self.lz1[0] = lb1 * vl - a0 * yl0 + self.lz2[0];
        self.lz2[0] = lb2 * vl - a1 * yl0;
        let yh0 = hb0 * vl + self.hz1[0];
        self.hz1[0] = hb1 * vl - a0 * yh0 + self.hz2[0];
        self.hz2[0] = hb2 * vl - a1 * yh0;

        let vr = x[1];
        let yl1 = lb0 * vr + self.lz1[1];
        self.lz1[1] = lb1 * vr - a0 * yl1 + self.lz2[1];
        self.lz2[1] = lb2 * vr - a1 * yl1;
        let yh1 = hb0 * vr + self.hz1[1];
        self.hz1[1] = hb1 * vr - a0 * yh1 + self.hz2[1];
        self.hz2[1] = hb2 * vr - a1 * yh1;

        ([yl0, yl1], [-yh0, -yh1])
    }
}

struct BandSplit4 {
    s1200: Lr2,
    s450: Lr2,
    s3500: Lr2,
}

impl BandSplit4 {
    fn new(sample_rate: f32) -> Self {
        Self {
            s1200: Lr2::new(1200.0, sample_rate),
            s450: Lr2::new(450.0, sample_rate),
            s3500: Lr2::new(3500.0, sample_rate),
        }
    }

    #[inline(always)]
    fn split(&mut self, x: [f32; 2]) -> [[f32; 2]; 4] {
        let (l, h) = self.s1200.split(x);
        let (b0, b1) = self.s450.split(l);
        let (b2, b3) = self.s3500.split(h);
        [b0, b1, b2, b3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_sine(len: usize, hz: f32, amp: f32) -> Vec<[f32; 2]> {
        (0..len)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                [amp * sin_f32(TAU * hz * t), amp * cos_f32(TAU * hz * t * 1.01)]
            })
            .collect()
    }

    #[test]
    fn conv8_and_dec8_match_strided_reference() {
        let src = ref_sine(4800, 330.0, 0.5);
        let mono: Vec<f32> = src.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
        let mut dec8: [Vec<f32>; 8] = core::array::from_fn(|_| Vec::new());
        for (i, &v) in mono.iter().enumerate() {
            dec8[i & 7].push(v);
        }
        for lo in [17usize, 1024, 2115] {
            let nat = 1500usize;
            let corr_len = 512usize;
            let corr8 = corr_len / 8;
            let mut ref_ev = [0.0f32; 64];
            let mut ref_od = [0.0f32; 64];
            let mut ref_f2 = [0.0f32; 64];
            let mut ref_f6 = [0.0f32; 64];
            let (mut e0, mut e2, mut e4, mut e6) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..corr8 {
                let base = nat + k * 8;
                ref_ev[k] = mono[base];
                ref_f2[k] = mono[base + 2];
                ref_od[k] = mono[base + 4];
                ref_f6[k] = mono[base + 6];
                e0 += ref_ev[k] * ref_ev[k];
                e2 += ref_f2[k] * ref_f2[k];
                e4 += ref_od[k] * ref_od[k];
                e6 += ref_f6[k] * ref_f6[k];
            }
            let p0 = lo & 7;
            let p4 = (lo + 4) & 7;
            let t0 = lo >> 3;
            let t4 = (lo + 4) >> 3;
            let n_full = 257usize;
            let mut dots = [0.0f32; 257];
            conv8_pair(
                &dec8[p0][t0..t0 + n_full + corr8 - 1],
                &dec8[p4][t4..t4 + n_full + corr8 - 1],
                &ref_ev[..corr8],
                &ref_od[..corr8],
                n_full,
                &mut dots,
            );
            for c in 0..n_full {
                let pos = lo + c * 8;
                let e_cand = energy_slice(&dec8[p0][t0 + c..t0 + c + corr8])
                    + energy_slice(&dec8[p4][t4 + c..t4 + c + corr8]);
                let got = score_ncc(dots[c], e0 + e4, e_cand);
                let expected = normalized_cross_corr(&mono, nat, pos, corr_len, 4);
                assert!((got - expected).abs() < 1e-5, "coarse mismatch lo={lo} c={c}: {got} vs {expected}");
            }
            // Fine step=2 decomposition parity
            for pos in lo..lo + 16 {
                let (l0, s0) = (pos & 7, pos >> 3);
                let (l2, s2) = ((pos + 2) & 7, (pos + 2) >> 3);
                let (l4, s4) = ((pos + 4) & 7, (pos + 4) >> 3);
                let (l6, s6) = ((pos + 6) & 7, (pos + 6) >> 3);
                let d = dot_unit_stride(&ref_ev[..corr8], &dec8[l0][s0..s0 + corr8])
                    + dot_unit_stride(&ref_f2[..corr8], &dec8[l2][s2..s2 + corr8])
                    + dot_unit_stride(&ref_od[..corr8], &dec8[l4][s4..s4 + corr8])
                    + dot_unit_stride(&ref_f6[..corr8], &dec8[l6][s6..s6 + corr8]);
                let e_c = energy_slice(&dec8[l0][s0..s0 + corr8])
                    + energy_slice(&dec8[l2][s2..s2 + corr8])
                    + energy_slice(&dec8[l4][s4..s4 + corr8])
                    + energy_slice(&dec8[l6][s6..s6 + corr8]);
                let got = score_ncc(d, e0 + e2 + e4 + e6, e_c);
                let expected = normalized_cross_corr(&mono, nat, pos, corr_len, 2);
                assert!((got - expected).abs() < 1e-5, "fine mismatch pos={pos}: {got} vs {expected}");
            }
        }
    }

    #[test]
    fn wsola_handles_nonfinite_quiet_after_loud_spike_and_window_tiers() {
        // Early full-scale spike tests psq8 precision guard for quiet tail windows.
        let mut src = ref_sine(12_000, 440.0, 0.0005);
        src[10] = [1.0, -1.0];
        src[500] = [f32::NAN, 0.0];
        src[501] = [0.0, f32::INFINITY];
        src[502] = [f32::NEG_INFINITY, 0.0];
        let out = ElasticStretch::new(0.8, 0.0).unwrap().process_f32(&src).unwrap();
        assert_eq!(out.len(), 15_000);
        assert!(out.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        // Exercise win_size = 512, 1024, 2048 and short cubic fallback (<1024).
        for n in [200usize, 1024, 2048, 4096] {
            let s = ref_sine(n, 220.0, 0.4);
            let o = ElasticStretch::new(1.25, 0.0).unwrap().process_f32(&s).unwrap();
            assert!(!o.is_empty() && o.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
        }
    }

    #[test]
    fn stretch_vocal_pitch_and_identity_bypass() {
        let src = ref_sine(8192, 440.0, 0.35);
        let id = ElasticStretch::new(1.0, 0.0).unwrap().process_f32(&src).unwrap();
        assert_eq!(id, src);
        let voc = ElasticStretch::vocal(0.9, 3.0).unwrap().process_f32(&src).unwrap();
        assert!(voc.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
        assert!(voc.iter().any(|f| abs_f32(f[0]) > 0.05));
    }
}
