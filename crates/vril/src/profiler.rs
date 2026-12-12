//! Zero-dependency pure-Rust Spectral & Loudness Profiler + Auto-Tune Solver.
//!
//! Analyzes stereo audio using 2048-point Hann-windowed Radix-2 FFT frames,
//! computes RMS/Peak/Crest loudness metrics, 8-band Pro-Q spectral energy,
//! comb-notch depth (500 Hz–8 kHz), genre target curves, and a 2-pass
//! calibration solver that auto-tunes [`VolkerChain`]'s 8-band `DynamicEq`
//! and `master_gain_norm`.

use core::f32::consts::PI;

use crate::chain::{SlotId, VolkerChain};
use crate::dsp::{db_to_lin, lin_to_db};
use crate::effect::VoltEffect;
use crate::eq::{freq_to_norm, BandKind};
use crate::ir::{fft_inplace, Complex};

/// The 8 Pro-Q Dynamic EQ center frequencies in Hz.
pub const BAND_FREQS: [f32; 8] = [
    40.0, 110.0, 280.0, 750.0, 1800.0, 4200.0, 8500.0, 14000.0,
];

/// Supported genre names for [`genre_target_curve`].
pub const GENRE_NAMES: &[&str] = &[
    "Funk / Disco",
    "New Wave",
    "Metal",
    "Classic Rock",
    "Blues",
    "Jazz",
    "90s Alternative",
    "Club / Techno",
    "Dub / Reggae",
    "Acoustic / Classical",
    "Bass",
    "Mastering",
];

const PROFILE_FFT_SIZE: usize = 2048;
const PROFILE_HOP_SIZE: usize = 1024;
const SILENCE_DB: f32 = -120.0;

/// Spectral and loudness profile of a stereo audio buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioProfile {
    /// True stereo RMS level in dBFS.
    pub rms_db: f32,
    /// Sample peak level across both channels in dBFS.
    pub peak_db: f32,
    /// Crest factor (`peak_db - rms_db`) in dB.
    pub crest_db: f32,
    /// 8-band octave-normalized spectral energy in dB at [`BAND_FREQS`].
    pub band_db: [f32; 8],
    /// Peak-to-valley comb-notch depth in dB across 500 Hz–8 kHz.
    pub comb_depth_db: f32,
}

impl Default for AudioProfile {
    fn default() -> Self {
        Self {
            rms_db: SILENCE_DB,
            peak_db: SILENCE_DB,
            crest_db: 0.0,
            band_db: [SILENCE_DB; 8],
            comb_depth_db: 0.0,
        }
    }
}

/// Analyze a stereo audio buffer for loudness, 8-band spectrum, and comb-notch depth.
pub fn analyze_stereo(left: &[f32], right: &[f32], sr: f32) -> AudioProfile {
    let n = left.len().min(right.len());
    if n == 0 {
        return AudioProfile::default();
    }
    let sr = sr.max(8000.0);

    // 1. Exact RMS, Peak, and Crest Factor
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f32;
    for i in 0..n {
        let l = left[i];
        let r = right[i];
        sum_sq += (l as f64) * (l as f64) + (r as f64) * (r as f64);
        let a = l.abs().max(r.abs());
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / ((2 * n) as f64)).sqrt() as f32;
    let rms_db = if rms > 1e-6 {
        lin_to_db(rms)
    } else {
        SILENCE_DB
    };
    let peak_db = if peak > 1e-6 {
        lin_to_db(peak)
    } else {
        SILENCE_DB
    };
    let crest_db = if peak > 1e-6 && rms > 1e-6 {
        (peak_db - rms_db).max(0.0)
    } else {
        0.0
    };

    // 2. Averaged 2048-point Hann-windowed FFT power spectrum (L + R power averaged)
    let mut window = [0.0_f32; PROFILE_FFT_SIZE];
    let mut win_pow = 0.0_f64;
    let inv_n_minus_1 = 1.0 / ((PROFILE_FFT_SIZE - 1) as f32);
    for (k, w) in window.iter_mut().enumerate() {
        let v = 0.5 * (1.0 - (2.0 * PI * (k as f32) * inv_n_minus_1).cos());
        *w = v;
        win_pow += (v as f64) * (v as f64);
    }

    let half_bins = PROFILE_FFT_SIZE / 2 + 1;
    let mut avg_power = vec![0.0_f64; half_bins];
    let mut fft_l = vec![Complex::default(); PROFILE_FFT_SIZE];
    let mut fft_r = vec![Complex::default(); PROFILE_FFT_SIZE];

    let mut num_frames = 0usize;
    let mut start = 0usize;
    loop {
        for k in 0..PROFILE_FFT_SIZE {
            let idx = start + k;
            let w = window[k];
            if idx < n {
                fft_l[k] = Complex::new(left[idx] * w, 0.0);
                fft_r[k] = Complex::new(right[idx] * w, 0.0);
            } else {
                fft_l[k] = Complex::default();
                fft_r[k] = Complex::default();
            }
        }
        fft_inplace(&mut fft_l, false);
        fft_inplace(&mut fft_r, false);

        for k in 0..half_bins {
            let pl = (fft_l[k].re as f64) * (fft_l[k].re as f64)
                + (fft_l[k].im as f64) * (fft_l[k].im as f64);
            let pr = (fft_r[k].re as f64) * (fft_r[k].re as f64)
                + (fft_r[k].im as f64) * (fft_r[k].im as f64);
            avg_power[k] += 0.5 * (pl + pr);
        }
        num_frames += 1;

        if start + PROFILE_FFT_SIZE >= n {
            break;
        }
        start += PROFILE_HOP_SIZE;
        if start + PROFILE_FFT_SIZE > n {
            // Avoid trailing mostly-empty frame when we already covered the buffer
            break;
        }
    }

    // Parseval single-sided power normalization
    let scale = 1.0 / ((num_frames as f64) * (PROFILE_FFT_SIZE as f64) * win_pow);
    for (k, p) in avg_power.iter_mut().enumerate() {
        let two_sided = if k == 0 || k == half_bins - 1 { 1.0 } else { 2.0 };
        *p *= scale * two_sided;
    }

    // 3. 8-band spectral energy (geometric midpoints, octave-width normalized so pink noise is flat)
    let bin_hz = sr / (PROFILE_FFT_SIZE as f32);
    let nyquist = sr * 0.49;
    let mut band_db = [SILENCE_DB; 8];

    for b in 0..8 {
        let f_lo = if b == 0 {
            20.0_f32
        } else {
            (BAND_FREQS[b - 1] * BAND_FREQS[b]).sqrt()
        };
        let f_hi = if b == 7 {
            20000.0_f32.min(nyquist)
        } else {
            (BAND_FREQS[b] * BAND_FREQS[b + 1]).sqrt().min(nyquist)
        };
        let f_lo = f_lo.min(nyquist);
        let f_hi = f_hi.max(f_lo + bin_hz);

        let k_lo = ((f_lo / bin_hz).round() as usize).clamp(1, half_bins - 1);
        let k_hi = ((f_hi / bin_hz).round() as usize).clamp(k_lo, half_bins - 1);

        let mut band_pow = 0.0_f64;
        for &p in &avg_power[k_lo..=k_hi] {
            band_pow += p;
        }
        let octaves = ((f_hi / f_lo.max(1.0)).log2() as f64).max(0.25);
        let norm_pow = band_pow / octaves;
        band_db[b] = if norm_pow > 1e-12 {
            (10.0 * norm_pow.log10()) as f32
        } else {
            SILENCE_DB
        };
    }

    // 4. Comb-notch depth: local peak-to-valley dB across 500 Hz–8 kHz (detrended against
    //    local spectral envelope so spectral tilt does not masquerade as comb filtering).
    let k_comb_lo = ((500.0 / bin_hz).ceil() as usize).clamp(1, half_bins - 1);
    let k_comb_hi =
        ((8000.0_f32.min(nyquist) / bin_hz).floor() as usize).clamp(k_comb_lo, half_bins - 1);

    let comb_len = k_comb_hi - k_comb_lo + 1;
    let mut comb_bins_db = Vec::with_capacity(comb_len);
    let mut peak_comb_abs = f32::NEG_INFINITY;
    for &p in &avg_power[k_comb_lo..=k_comb_hi] {
        let db = if p > 1e-12 {
            (10.0 * p.log10()) as f32
        } else {
            SILENCE_DB
        };
        if db > peak_comb_abs {
            peak_comb_abs = db;
        }
        comb_bins_db.push(db);
    }

    let comb_depth_db = if peak_comb_abs > -100.0 && comb_len >= 5 {
        let half_win = 16usize;
        let mut max_dev = f32::NEG_INFINITY;
        let mut min_dev = f32::INFINITY;
        for i in 0..comb_len {
            let lo = i.saturating_sub(half_win);
            let hi = (i + half_win).min(comb_len - 1);
            let mut sum = 0.0_f32;
            for &v in &comb_bins_db[lo..=hi] {
                sum += v;
            }
            let local_env = sum / ((hi - lo + 1) as f32);
            let dev = comb_bins_db[i] - local_env;
            if dev > max_dev {
                max_dev = dev;
            }
            if dev < min_dev {
                min_dev = dev;
            }
        }
        (max_dev - min_dev).clamp(0.0, 60.0)
    } else {
        0.0
    };

    AudioProfile {
        rms_db,
        peak_db,
        crest_db,
        band_db,
        comb_depth_db,
    }
}

/// Relative dB target curve across [`BAND_FREQS`] for studio genres.
///
/// Curves are expressed in relative dB (roughly zero-mean) relative to a flat
/// pink-noise reference.
pub fn genre_target_curve(genre: &str) -> [f32; 8] {
    let g = genre.trim().to_ascii_lowercase();
    match g.as_str() {
        "funk / disco" | "funk" | "disco" => [1.0, 2.0, -2.0, -1.5, 0.0, 1.5, 2.0, 1.0],
        "new wave" | "newwave" | "80s" => [-2.0, -0.5, -2.0, -1.0, 0.5, 2.0, 2.5, 1.5],
        "metal" | "modern metal" => [0.5, 2.5, -1.5, -2.5, 1.5, 2.5, 0.0, -2.0],
        "classic rock" | "rock" => [-0.5, 1.5, 1.0, 0.5, 1.5, 1.0, -0.5, -1.5],
        "blues" => [-1.5, 1.0, 1.5, 2.0, 1.0, 0.0, -1.5, -2.5],
        "jazz" => [-1.0, 1.0, 1.5, 1.0, 0.0, -0.5, -1.0, -1.5],
        "90s alternative" | "alternative" | "grunge" | "90s" => {
            [0.0, 1.5, 1.0, -1.0, 2.0, 1.5, 0.0, -1.0]
        }
        "club / techno" | "club" | "techno" | "edm" => {
            [3.5, 2.5, -2.0, -2.5, -1.0, 0.5, 1.5, 1.0]
        }
        "dub / reggae" | "dub" | "reggae" => [4.5, 3.5, 1.0, -1.0, -1.5, -2.0, -2.5, -3.0],
        "acoustic / classical" | "acoustic" | "classical" => {
            [-1.5, 0.0, 0.5, 0.0, 0.0, 0.5, 1.0, 1.0]
        }
        "bass" => [3.5, 4.0, 1.5, -1.0, 1.0, -1.5, -3.0, -4.5],
        "mastering" | "flat" | _ => [0.5, 0.5, 0.0, -0.5, 0.0, 0.5, 0.5, 0.5],
    }
}

/// Mean absolute relative spectral error (in dB) between a measured profile and a target curve.
pub fn spectral_error_db(measured: &[f32; 8], target_rel_db: &[f32; 8]) -> f32 {
    let m_mean = measured.iter().sum::<f32>() / 8.0;
    let t_mean = target_rel_db.iter().sum::<f32>() / 8.0;
    let mut sum_abs = 0.0_f32;
    for b in 0..8 {
        let m_rel = measured[b] - m_mean;
        let t_rel = target_rel_db[b] - t_mean;
        sum_abs += (t_rel - m_rel).abs();
    }
    sum_abs / 8.0
}

fn process_buffer_through_chain(
    chain: &mut VolkerChain,
    dry_l: &[f32],
    dry_r: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n = dry_l.len().min(dry_r.len());
    let mut wet_l = dry_l[..n].to_vec();
    let mut wet_r = dry_r[..n].to_vec();
    chain.reset();
    let block = 128usize;
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + block).min(n);
        chain.process(&mut wet_l[pos..end], &mut wet_r[pos..end]);
        pos = end;
    }
    (wet_l, wet_r)
}

#[inline]
fn gain_db_to_norm(db: f32) -> f32 {
    ((db + 18.0) / 36.0).clamp(0.0, 1.0)
}

#[inline]
fn norm_to_gain_db(norm: f32) -> f32 {
    -18.0 + norm.clamp(0.0, 1.0) * 36.0
}

/// Adjusts `chain.master_gain_norm` (`-24..+24 dB`) by `delta_db`, overflowing any
/// remainder into `DynamicEq`'s `output_gain` (`-12..+12 dB`). Returns total dB applied.
fn apply_gain_trim(chain: &mut VolkerChain, delta_db: f32) -> f32 {
    let cur_master_db = (chain.master_gain_norm - 0.5) * 48.0;
    let new_master_db = (cur_master_db + delta_db).clamp(-24.0, 24.0);
    let applied_master = new_master_db - cur_master_db;
    chain.master_gain_norm = (new_master_db / 48.0 + 0.5).clamp(0.0, 1.0);

    let rem_db = delta_db - applied_master;
    let mut applied_eq = 0.0_f32;
    if rem_db.abs() > 0.05 {
        let cur_eq_out_db = chain
            .eq
            .get_control("output_gain")
            .map(|n| -12.0 + n * 24.0)
            .unwrap_or(0.0);
        let new_eq_out_db = (cur_eq_out_db + rem_db).clamp(-12.0, 12.0);
        applied_eq = new_eq_out_db - cur_eq_out_db;
        let eq_out_norm = ((new_eq_out_db + 12.0) / 24.0).clamp(0.0, 1.0);
        chain.set_slot_param(SlotId::DynamicEq as usize, 2, eq_out_norm);
    }
    applied_master + applied_eq
}

/// 2-pass measurement + calibration solver that auto-tunes `chain`'s 8-band `DynamicEq`
/// and `master_gain_norm` to match `target_rel_db` and `target_rms_db`.
///
/// - Pass 1: Processes `dry_l`/`dry_r` through `chain`, measures [`AudioProfile`],
///   computes per-band relative dB error `(target_rel_db[b] - measured_rel_db[b])`,
///   applies 75% match strength clamped to `[-9.0, +9.0]` dB on `DynamicEq` (slot 6),
///   and calibrates `master_gain_norm` toward `target_rms_db`.
/// - Pass 2: Re-measures the calibrated chain (trimming `master_gain_norm` for any
///   EQ-induced loudness shift) and returns the tuned [`AudioProfile`].
pub fn auto_tune_to_profile(
    chain: &mut VolkerChain,
    dry_l: &[f32],
    dry_r: &[f32],
    target_rel_db: &[f32; 8],
    target_rms_db: f32,
) -> AudioProfile {
    let n = dry_l.len().min(dry_r.len());
    if n == 0 {
        return AudioProfile::default();
    }
    let sr = chain.sample_rate();

    // Pass 1: Measure current chain output
    let eq_was_bypassed = chain.is_slot_bypassed(SlotId::DynamicEq as usize);
    let (wet_l1, wet_r1) = process_buffer_through_chain(chain, dry_l, dry_r);
    let p1 = analyze_stereo(&wet_l1, &wet_r1, sr);

    // Compute per-band relative error and apply 75% match strength clamped to [-9, +9] dB
    let m_mean = p1.band_db.iter().sum::<f32>() / 8.0;
    let t_mean = target_rel_db.iter().sum::<f32>() / 8.0;

    chain.set_slot_bypass(SlotId::DynamicEq as usize, false);
    for b in 0..8 {
        let measured_rel = p1.band_db[b] - m_mean;
        let target_rel = target_rel_db[b] - t_mean;
        let err_db = target_rel - measured_rel;
        let corr_db = (err_db * 0.75).clamp(-9.0, 9.0);

        // Preserve existing band gain if EQ was already active and band used a gain-supporting type
        let existing_db = if eq_was_bypassed {
            0.0
        } else {
            let id = format!("b{b}_gain");
            chain
                .eq
                .get_control(&id)
                .map(norm_to_gain_db)
                .unwrap_or(0.0)
        };
        let new_gain_db = (existing_db + corr_db).clamp(-9.0, 9.0);

        // Ensure band is enabled, centered on BAND_FREQS[b], and uses a gain-supporting filter type
        let band_kind = match b {
            0 => BandKind::LowShelf,
            7 => BandKind::HighShelf,
            _ => BandKind::Bell,
        };
        let base_idx = 3 + b * 8;
        chain.set_slot_param(SlotId::DynamicEq as usize, base_idx, 1.0); // "on"
        chain.set_slot_param(SlotId::DynamicEq as usize, base_idx + 1, band_kind.to_norm()); // "type"
        chain.set_slot_param(
            SlotId::DynamicEq as usize,
            base_idx + 2,
            freq_to_norm(BAND_FREQS[b]),
        ); // "freq"
        chain.set_slot_param(
            SlotId::DynamicEq as usize,
            base_idx + 3,
            gain_db_to_norm(new_gain_db),
        ); // "gain"
    }

    // Coarse gain calibration from Pass 1 RMS
    if p1.rms_db > SILENCE_DB + 1.0 {
        let delta_db = target_rms_db - p1.rms_db;
        apply_gain_trim(chain, delta_db);
    }

    // Pass 2: Re-measure tuned chain
    let (mut wet_l2, mut wet_r2) = process_buffer_through_chain(chain, dry_l, dry_r);
    let mut p2 = analyze_stereo(&wet_l2, &wet_r2, sr);

    // Fine gain trim (up to 2 iterations to account for EQ loudness shift or ±2.0 output clamp)
    for _ in 0..2 {
        if p2.rms_db <= SILENCE_DB + 1.0 || (target_rms_db - p2.rms_db).abs() <= 0.15 {
            break;
        }
        let trim_db = target_rms_db - p2.rms_db;
        let applied_trim_db = apply_gain_trim(chain, trim_db);
        if applied_trim_db.abs() <= 0.05 {
            break;
        }
        if p2.peak_db + applied_trim_db < 5.5 {
            let g = db_to_lin(applied_trim_db);
            for i in 0..n {
                wet_l2[i] = (wet_l2[i] * g).clamp(-2.0, 2.0);
                wet_r2[i] = (wet_r2[i] * g).clamp(-2.0, 2.0);
            }
            p2 = analyze_stereo(&wet_l2, &wet_r2, sr);
        } else {
            let (wl, wr) = process_buffer_through_chain(chain, dry_l, dry_r);
            wet_l2 = wl;
            wet_r2 = wr;
            p2 = analyze_stereo(&wet_l2, &wet_r2, sr);
        }
    }

    p2
}

/// Generate a deterministic broadband pink-ish stereo test signal for CLI profiling & tests.
pub fn generate_test_signal(num_samples: usize, sr: f32) -> (Vec<f32>, Vec<f32>) {
    let mut l = Vec::with_capacity(num_samples);
    let mut r = Vec::with_capacity(num_samples);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    // Paul Kellet's pink noise filter state
    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) =
        (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for i in 0..num_samples {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Bipolar white noise from the top 32 bits (the old `>> 33` produced a 0..1, DC-heavy signal).
        let white = (((seed >> 32) as u32 as i32) as f32) / (i32::MAX as f32);

        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        let pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.12;
        b6 = white * 0.115926;

        // Add subtle harmonic chord so tonal processors have realistic musical content
        let t = (i as f32) / sr;
        let chord = 0.08 * (2.0 * PI * 110.0 * t).sin()
            + 0.05 * (2.0 * PI * 330.0 * t).sin()
            + 0.03 * (2.0 * PI * 660.0 * t).sin();
        let s = (pink + chord).clamp(-0.95, 0.95);
        l.push(s);
        r.push(s);
    }
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_sine_rms_peak_crest() {
        let sr = 48000.0;
        let n = 16384;
        let amp = 0.5_f32;
        let mut l = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        for i in 0..n {
            let s = amp * (2.0 * PI * 750.0 * (i as f32) / sr).sin();
            l.push(s);
            r.push(s);
        }
        let p = analyze_stereo(&l, &r, sr);
        assert!((p.peak_db - (-6.02)).abs() < 0.1, "peak_db={}", p.peak_db);
        assert!((p.rms_db - (-9.03)).abs() < 0.1, "rms_db={}", p.rms_db);
        assert!((p.crest_db - 3.01).abs() < 0.1, "crest_db={}", p.crest_db);
        // 750 Hz is band 3; it should dominate all other bands
        for b in 0..8 {
            if b != 3 {
                assert!(
                    p.band_db[3] > p.band_db[b] + 20.0,
                    "band 3 ({}) should dominate band {b} ({})",
                    p.band_db[3],
                    p.band_db[b]
                );
            }
        }
    }

    #[test]
    fn analyze_comb_depth_detects_flanger_notches() {
        let sr = 48000.0;
        // Broadband white noise baseline (flat spectrum, low comb depth)
        let n = 24576;
        let mut dry_l = Vec::with_capacity(n);
        let mut dry_r = Vec::with_capacity(n);
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s = (((seed >> 32) as u32 as i32) as f32) / (i32::MAX as f32) * 0.3;
            dry_l.push(s);
            dry_r.push(s);
        }
        let dry_prof = analyze_stereo(&dry_l, &dry_r, sr);

        // Apply a static comb filter (delay = 24 samples -> notch every 2000 Hz)
        let delay = 24usize;
        let mut comb_l = dry_l.clone();
        let mut comb_r = dry_r.clone();
        for i in delay..dry_l.len() {
            comb_l[i] = 0.5 * (dry_l[i] + 0.95 * dry_l[i - delay]);
            comb_r[i] = 0.5 * (dry_r[i] + 0.95 * dry_r[i - delay]);
        }
        let comb_prof = analyze_stereo(&comb_l, &comb_r, sr);
        assert!(
            comb_prof.comb_depth_db > dry_prof.comb_depth_db + 8.0,
            "comb_depth_db={} should exceed dry={}",
            comb_prof.comb_depth_db,
            dry_prof.comb_depth_db
        );
    }

    #[test]
    fn genre_curves_all_finite() {
        for &g in GENRE_NAMES {
            let c = genre_target_curve(g);
            assert!(c.iter().all(|v| v.is_finite()), "genre {g} has non-finite band");
        }
    }

    #[test]
    fn auto_tune_reduces_spectral_error_and_locks_rms() {
        let sr = 48000.0;
        let (dry_l, dry_r) = generate_test_signal(24576, sr);
        let target_rms = -14.0_f32;

        for (preset, genre) in [(0, "Metal"), (2, "Mastering"), (6, "Jazz")] {
            let mut chain = VolkerChain::new(sr);
            chain.load_preset(preset);
            let target_curve = genre_target_curve(genre);

            // Measure before
            let (before_l, before_r) = process_buffer_through_chain(&mut chain, &dry_l, &dry_r);
            let before = analyze_stereo(&before_l, &before_r, sr);
            let err_before = spectral_error_db(&before.band_db, &target_curve);

            // Run auto-tune
            let after = auto_tune_to_profile(&mut chain, &dry_l, &dry_r, &target_curve, target_rms);
            let err_after = spectral_error_db(&after.band_db, &target_curve);

            assert!(
                err_after < err_before,
                "preset {preset} ({genre}): expected err_after ({err_after:.2}) < err_before ({err_before:.2})"
            );
            assert!(
                (after.rms_db - target_rms).abs() <= 1.5,
                "preset {preset} ({genre}): tuned RMS {:.2} dBFS not within ±1.5 dB of {target_rms:.2}",
                after.rms_db
            );

            // Verify chain state actually reproduces the tuned loudness
            let (verify_l, verify_r) = process_buffer_through_chain(&mut chain, &dry_l, &dry_r);
            let verify = analyze_stereo(&verify_l, &verify_r, sr);
            assert!(
                (verify.rms_db - target_rms).abs() <= 1.5,
                "preset {preset} ({genre}): re-processed RMS {:.2} dBFS not within ±1.5 dB of {target_rms:.2}",
                verify.rms_db
            );
        }
    }
}
