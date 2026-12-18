// SPDX-License-Identifier: GPL-3.0-only
//! Closed-loop offline preview WAV renderer, pure-Rust radix-2 FFT, 32-band
//! log spectrogram, timbre metrics, and `match_audio` / `match_partials` /
//! `match_harmonics` evaluators.

use std::f32::consts::TAU;

use crate::engine_traits::{BlockEffect, BlockInstrument, PLUGIN_BLOCK};

use crate::host::{VibeForgeEffect, VibeForgeInstrument};
use crate::opcodes::{ForgeKind, ForgeProgram, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};

/// 32-band logarithmically spaced spectrogram.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrogram32 {
    pub frames: Vec<[f32; 32]>,
    pub band_centers_hz: [f32; 32],
    pub hop_samples: usize,
    pub sample_rate: u32,
}

/// Timbral and temporal descriptors extracted from an audio buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct TimbreMetrics {
    pub spectral_centroid_hz: f32,
    pub spectral_flatness: f32,
    pub spectral_flux: f32,
    pub harmonicity_ratio: f32,
    pub odd_even_harmonic_ratio: f32,
    pub attack_time_ms: f32,
    pub decay_time_ms: f32,
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub zero_crossing_rate: f32,
}

/// Audio-to-audio similarity report produced by [`match_audio`].
#[derive(Clone, Debug, PartialEq)]
pub struct MatchReport {
    pub similarity: f32,
    pub stft_log_distance: f32,
    pub envelope_correlation: f32,
    pub centroid_delta_hz: f32,
    pub band_deltas_db: [f32; 32],
}

/// Partial-matching report produced by [`match_partials`].
#[derive(Clone, Debug, PartialEq)]
pub struct PartialMatchReport {
    pub score: f32,
    pub mean_freq_error_hz: f32,
    pub mean_amp_error_db: f32,
    pub matched_partials: usize,
}

/// Harmonic-profile matching report produced by [`match_harmonics`].
#[derive(Clone, Debug, PartialEq)]
pub struct HarmonicMatchReport {
    pub score: f32,
    pub f0_hz: f32,
    pub harmonic_errors_db: Vec<f32>,
    pub odd_even_error: f32,
}

/// Renders a stereo `f32` preview of `program` deterministically offline.
pub fn render_preview_f32(
    program: &ForgeProgram,
    midi_notes: &[u8],
    duration_secs: f32,
    sample_rate: u32,
) -> (Vec<f32>, Vec<f32>) {
    let sr_f = (sample_rate as f32).clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
    let dur = if duration_secs.is_finite() {
        duration_secs.clamp(0.05, 30.0)
    } else {
        1.0
    };
    let total_frames = ((dur * sr_f).round() as usize).max(PLUGIN_BLOCK);
    let mut out_l = vec![0.0_f32; total_frames];
    let mut out_r = vec![0.0_f32; total_frames];

    match program.kind {
        ForgeKind::Instrument => {
            let Ok(mut inst) = VibeForgeInstrument::new(program.clone(), sr_f) else {
                return (out_l, out_r);
            };
            let notes: &[u8] = if midi_notes.is_empty() {
                &[60]
            } else {
                midi_notes
            };
            for &n in notes {
                inst.note_on(n.min(127), 100);
            }
            let release_frame = (total_frames * 3) / 4;
            let mut released = false;
            let mut pos = 0usize;
            while pos < total_frames {
                if !released && pos >= release_frame {
                    for &n in notes {
                        inst.note_off(n.min(127));
                    }
                    released = true;
                }
                let end = (pos + PLUGIN_BLOCK).min(total_frames);
                inst.render_block(&mut out_l[pos..end], &mut out_r[pos..end]);
                pos = end;
            }
        }
        ForgeKind::Effect => {
            let Ok(mut fx) = VibeForgeEffect::new(program.clone(), sr_f) else {
                return (out_l, out_r);
            };
            // Deterministic harmonic + transient probe
            let f0 = midi_notes
                .first()
                .map(|&n| crate::vm::midi_note_to_hz(n.min(127)))
                .unwrap_or(220.0);
            let mut in_l = vec![0.0_f32; total_frames];
            let mut in_r = vec![0.0_f32; total_frames];
            for i in 0..total_frames {
                let t = i as f32 / sr_f;
                let env = (-2.5 * t).exp();
                let mut sig = 0.0_f32;
                for h in 1..=6 {
                    sig += (TAU * f0 * (h as f32) * t).sin() / (h as f32);
                }
                let s = 0.35 * env * sig;
                in_l[i] = s;
                in_r[i] = s * 0.95;
            }
            let mut pos = 0usize;
            while pos < total_frames {
                let end = (pos + PLUGIN_BLOCK).min(total_frames);
                fx.process(
                    &in_l[pos..end],
                    &in_r[pos..end],
                    &mut out_l[pos..end],
                    &mut out_r[pos..end],
                );
                pos = end;
            }
        }
    }

    (out_l, out_r)
}

/// Renders `program` offline and encodes a standard 16-bit stereo RIFF WAV payload.
pub fn render_preview_wav(
    program: &ForgeProgram,
    midi_notes: &[u8],
    duration_secs: f32,
    sample_rate: u32,
) -> Vec<u8> {
    let sr = sample_rate.clamp(MIN_SAMPLE_RATE as u32, MAX_SAMPLE_RATE as u32);
    let (left, right) = render_preview_f32(program, midi_notes, duration_secs, sr);
    encode_stereo_wav_i16(&left, &right, sr)
}

/// Encodes stereo `f32` buffers as a 16-bit PCM RIFF WAV byte vector.
pub fn encode_stereo_wav_i16(left: &[f32], right: &[f32], sample_rate: u32) -> Vec<u8> {
    let frames = left.len().min(right.len());
    let data_bytes = (frames * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(4);

    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frames {
        let l = if left[i].is_finite() {
            left[i].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let r = if right[i].is_finite() {
            right[i].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let li = (l * 32767.0).round() as i16;
        let ri = (r * 32767.0).round() as i16;
        wav.extend_from_slice(&li.to_le_bytes());
        wav.extend_from_slice(&ri.to_le_bytes());
    }
    wav
}

/// In-place pure-Rust radix-2 Cooley-Tukey FFT (`re.len() == im.len()`, power of 2).
pub fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len().min(im.len());
    if n < 2 || !n.is_power_of_two() {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -TAU / (len as f32);
        let wlen_r = angle.cos();
        let wlen_i = angle.sin();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let even = i + k;
                let odd = even + half;
                let tr = wr * re[odd] - wi * im[odd];
                let ti = wr * im[odd] + wi * re[odd];
                re[odd] = re[even] - tr;
                im[odd] = im[even] - ti;
                re[even] += tr;
                im[even] += ti;

                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn hann_windowed_mag(slice: &[f32], fft_size: usize) -> Vec<f32> {
    let mut re = vec![0.0_f32; fft_size];
    let mut im = vec![0.0_f32; fft_size];
    let n = slice.len().min(fft_size);
    let denom = (n.max(2) - 1) as f32;
    let mut win_sum = 0.0_f32;
    for i in 0..n {
        let w = 0.5 * (1.0 - (TAU * i as f32 / denom).cos());
        let s = if slice[i].is_finite() { slice[i] } else { 0.0 };
        re[i] = s * w;
        win_sum += w;
    }
    fft_radix2(&mut re, &mut im);
    let scale = if win_sum > 1e-9 { 2.0 / win_sum } else { 1.0 };
    let bins = fft_size / 2 + 1;
    let mut mag = Vec::with_capacity(bins);
    for b in 0..bins {
        let m = (re[b] * re[b] + im[b] * im[b]).sqrt() * scale;
        mag.push(m);
    }
    mag
}

fn log_band_centers(sample_rate: u32) -> [f32; 32] {
    let f_min = 30.0_f32;
    let f_max = (sample_rate as f32 * 0.45).clamp(2000.0, 18_000.0);
    let ratio = (f_max / f_min).ln();
    let mut centers = [0.0_f32; 32];
    for (i, c) in centers.iter_mut().enumerate() {
        let t = i as f32 / 31.0;
        *c = f_min * (t * ratio).exp();
    }
    centers
}

/// Computes a 32-band log-frequency spectrogram (`2048`-sample FFT, `512`-sample hop).
pub fn compute_spectrogram_32(samples: &[f32], sample_rate: u32) -> Spectrogram32 {
    let sr = sample_rate.max(8_000);
    let fft_size = 2048usize;
    let hop = 512usize;
    let centers = log_band_centers(sr);
    let mut frames = Vec::new();

    if samples.is_empty() {
        return Spectrogram32 {
            frames,
            band_centers_hz: centers,
            hop_samples: hop,
            sample_rate: sr,
        };
    }

    let bin_hz = sr as f32 / fft_size as f32;
    let mut start = 0usize;
    loop {
        let end = (start + fft_size).min(samples.len());
        let mag = hann_windowed_mag(&samples[start..end], fft_size);
        let mut bands = [0.0_f32; 32];
        for b_idx in 0..32 {
            let f_lo = if b_idx == 0 {
                20.0
            } else {
                0.5 * (centers[b_idx - 1] + centers[b_idx])
            };
            let f_hi = if b_idx == 31 {
                sr as f32 * 0.48
            } else {
                0.5 * (centers[b_idx] + centers[b_idx + 1])
            };
            let bin_lo = ((f_lo / bin_hz).floor() as usize).clamp(1, mag.len() - 1);
            let bin_hi = ((f_hi / bin_hz).ceil() as usize).clamp(bin_lo, mag.len() - 1);
            let mut sum_sq = 0.0_f32;
            let count = (bin_hi - bin_lo + 1) as f32;
            for m in &mag[bin_lo..=bin_hi] {
                sum_sq += m * m;
            }
            bands[b_idx] = (sum_sq / count).sqrt();
        }
        frames.push(bands);
        if end == samples.len() || start + hop >= samples.len() {
            break;
        }
        start += hop;
    }

    Spectrogram32 {
        frames,
        band_centers_hz: centers,
        hop_samples: hop,
        sample_rate: sr,
    }
}

/// Extracts comprehensive spectral, harmonic, and temporal [`TimbreMetrics`].
pub fn analyze_timbre(samples: &[f32], sample_rate: u32) -> TimbreMetrics {
    if samples.is_empty() {
        return TimbreMetrics {
            spectral_centroid_hz: 0.0,
            spectral_flatness: 0.0,
            spectral_flux: 0.0,
            harmonicity_ratio: 0.0,
            odd_even_harmonic_ratio: 1.0,
            attack_time_ms: 0.0,
            decay_time_ms: 0.0,
            rms_dbfs: -120.0,
            peak_dbfs: -120.0,
            zero_crossing_rate: 0.0,
        };
    }

    let sr = sample_rate.max(8_000) as f32;
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f32;
    let mut zcr_count = 0usize;

    for (i, &raw) in samples.iter().enumerate() {
        let s = if raw.is_finite() { raw } else { 0.0 };
        sum_sq += (s as f64) * (s as f64);
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if i > 0 {
            let prev = if samples[i - 1].is_finite() {
                samples[i - 1]
            } else {
                0.0
            };
            if (prev >= 0.0 && s < 0.0) || (prev < 0.0 && s >= 0.0) {
                zcr_count += 1;
            }
        }
    }

    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let rms_dbfs = if rms > 1.0e-6 {
        20.0 * rms.log10()
    } else {
        -120.0
    };
    let peak_dbfs = if peak > 1.0e-6 {
        20.0 * peak.log10()
    } else {
        -120.0
    };
    let zero_crossing_rate = if samples.len() > 1 {
        zcr_count as f32 / (samples.len() - 1) as f32
    } else {
        0.0
    };

    // Envelope attack & decay using 4ms RMS blocks
    let env_win = ((0.004 * sr) as usize).max(16);
    let mut env = Vec::new();
    for chunk in samples.chunks(env_win) {
        let mut c_peak = 0.0_f32;
        for &x in chunk {
            let ax = if x.is_finite() { x.abs() } else { 0.0 };
            if ax > c_peak {
                c_peak = ax;
            }
        }
        env.push(c_peak);
    }

    let (peak_idx, max_env) = env
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or((0, 0.0), |(i, &v)| (i, v));

    let (attack_time_ms, decay_time_ms) = if max_env > 1.0e-6 {
        let t10 = env[..=peak_idx]
            .iter()
            .position(|&v| v >= 0.1 * max_env)
            .unwrap_or(0);
        let t90 = env[..=peak_idx]
            .iter()
            .position(|&v| v >= 0.9 * max_env)
            .unwrap_or(peak_idx);
        let blk_ms = (env_win as f32 / sr) * 1000.0;
        let atk = (t90.saturating_sub(t10) as f32) * blk_ms;

        let decay_target = 0.1 * max_env; // -20 dB below peak
        let decay_rel = env[peak_idx..]
            .iter()
            .position(|&v| v <= decay_target)
            .unwrap_or(env.len().saturating_sub(peak_idx));
        let dec = (decay_rel as f32) * blk_ms;
        (atk, dec)
    } else {
        (0.0, 0.0)
    };

    // Spectral analysis across frames
    let fft_size = 2048usize;
    let hop = 512usize;
    let bin_hz = sr / fft_size as f32;

    let mut centroid_sum = 0.0_f32;
    let mut flatness_sum = 0.0_f32;
    let mut flux_sum = 0.0_f32;
    let mut frame_count = 0usize;
    let mut prev_mag: Option<Vec<f32>> = None;
    let mut avg_mag = vec![0.0_f32; fft_size / 2 + 1];

    let mut start = 0usize;
    loop {
        let end = (start + fft_size).min(samples.len());
        let mag = hann_windowed_mag(&samples[start..end], fft_size);
        let mut mag_sum = 0.0_f32;
        let mut weighted_freq = 0.0_f32;
        let mut log_power_sum = 0.0_f64;
        let mut power_sum = 0.0_f64;
        let mut active_bins = 0usize;

        for (b, &m) in mag.iter().enumerate().skip(1) {
            let f = b as f32 * bin_hz;
            mag_sum += m;
            weighted_freq += f * m;
            let p = (m as f64) * (m as f64) + 1.0e-18;
            log_power_sum += p.ln();
            power_sum += p;
            active_bins += 1;
            avg_mag[b] += m;
        }

        if mag_sum > 1.0e-7 {
            centroid_sum += weighted_freq / mag_sum;
            let geo = (log_power_sum / active_bins as f64).exp();
            let arith = power_sum / active_bins as f64;
            flatness_sum += (geo / arith).clamp(0.0, 1.0) as f32;
            frame_count += 1;
        }

        if let Some(ref prev) = prev_mag {
            let mut flux = 0.0_f32;
            for (m, p) in mag.iter().zip(prev.iter()) {
                let d = *m - *p;
                if d > 0.0 {
                    flux += d * d;
                }
            }
            flux_sum += flux.sqrt();
        }
        prev_mag = Some(mag);

        if end == samples.len() || start + hop >= samples.len() {
            break;
        }
        start += hop;
    }

    let spectral_centroid_hz = if frame_count > 0 {
        centroid_sum / frame_count as f32
    } else {
        0.0
    };
    let spectral_flatness = if frame_count > 0 {
        flatness_sum / frame_count as f32
    } else {
        0.0
    };
    let spectral_flux = if frame_count > 1 {
        flux_sum / (frame_count - 1) as f32
    } else {
        0.0
    };

    // Estimate f0 and harmonicity from average spectrum
    let (harmonicity_ratio, odd_even_harmonic_ratio) = if frame_count > 0 {
        let min_bin = ((40.0 / bin_hz).floor() as usize).max(1);
        let max_bin = ((4000.0 / bin_hz).ceil() as usize).min(avg_mag.len() - 1);
        let mut best_bin = min_bin;
        let mut best_val = 0.0_f32;
        for b in min_bin..=max_bin {
            if avg_mag[b] > best_val {
                best_val = avg_mag[b];
                best_bin = b;
            }
        }
        // Sub-octave check if peak is 2nd harmonic
        let half_bin = best_bin / 2;
        let f0_bin = if half_bin >= min_bin && avg_mag[half_bin] > best_val * 0.4 {
            half_bin
        } else {
            best_bin
        };
        let f0_hz = (f0_bin as f32 * bin_hz).max(40.0);

        let total_energy: f32 = avg_mag.iter().skip(1).map(|m| m * m).sum();
        let mut harm_energy = 0.0_f32;
        let mut odd_energy = 0.0_f32;
        let mut even_energy = 0.0_f32;

        for k in 1..=16 {
            let center_bin = ((k as f32 * f0_hz) / bin_hz).round() as usize;
            if center_bin >= avg_mag.len() {
                break;
            }
            let lo = center_bin.saturating_sub(2).max(1);
            let hi = (center_bin + 2).min(avg_mag.len() - 1);
            let mut local_e = 0.0_f32;
            for &m in &avg_mag[lo..=hi] {
                local_e += m * m;
            }
            harm_energy += local_e;
            if k % 2 == 1 {
                odd_energy += local_e;
            } else {
                even_energy += local_e;
            }
        }

        let harm_ratio = if total_energy > 1.0e-12 {
            (harm_energy / total_energy).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let oe_ratio = if even_energy > 1.0e-12 {
            (odd_energy / even_energy).clamp(0.0, 100.0)
        } else if odd_energy > 1.0e-12 {
            100.0
        } else {
            1.0
        };
        (harm_ratio, oe_ratio)
    } else {
        (0.0, 1.0)
    };

    TimbreMetrics {
        spectral_centroid_hz,
        spectral_flatness,
        spectral_flux,
        harmonicity_ratio,
        odd_even_harmonic_ratio,
        attack_time_ms,
        decay_time_ms,
        rms_dbfs,
        peak_dbfs,
        zero_crossing_rate,
    }
}

fn stft_log_distance_for_size(a: &[f32], b: &[f32], fft_size: usize) -> f32 {
    let hop = fft_size / 2;
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut total_err = 0.0_f32;
    let mut frames = 0usize;
    let mut pos = 0usize;
    loop {
        let end = (pos + fft_size).min(n);
        let ma = hann_windowed_mag(&a[pos..end], fft_size);
        let mb = hann_windowed_mag(&b[pos..end], fft_size);
        let mut frame_err = 0.0_f32;
        for (va, vb) in ma.iter().zip(mb.iter()).skip(1) {
            let la = (*va + 1.0e-5).ln();
            let lb = (*vb + 1.0e-5).ln();
            frame_err += (la - lb).abs();
        }
        total_err += frame_err / (ma.len().saturating_sub(1).max(1) as f32);
        frames += 1;
        if end == n || pos + hop >= n {
            break;
        }
        pos += hop;
    }
    if frames > 0 {
        total_err / frames as f32
    } else {
        0.0
    }
}

fn rms_envelope(samples: &[f32], win: usize) -> Vec<f32> {
    samples
        .chunks(win.max(1))
        .map(|c| {
            let sq: f32 = c
                .iter()
                .map(|&x| {
                    let s = if x.is_finite() { x } else { 0.0 };
                    s * s
                })
                .sum();
            (sq / c.len().max(1) as f32).sqrt()
        })
        .collect()
}

fn pearson_correlation(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 1.0;
    }
    let mean_a = a[..n].iter().sum::<f32>() / n as f32;
    let mean_b = b[..n].iter().sum::<f32>() / n as f32;
    let mut num = 0.0_f32;
    let mut da2 = 0.0_f32;
    let mut db2 = 0.0_f32;
    for i in 0..n {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom > 1.0e-12 {
        (num / denom).clamp(-1.0, 1.0)
    } else if (da2 - db2).abs() < 1.0e-12 {
        1.0
    } else {
        0.0
    }
}

/// Evaluates multi-resolution STFT distance, envelope correlation, centroid delta,
/// and 32-band dB deltas between `candidate` and `reference` audio.
pub fn match_audio(candidate: &[f32], reference: &[f32], sr: u32) -> MatchReport {
    let d_short = stft_log_distance_for_size(candidate, reference, 512);
    let d_long = stft_log_distance_for_size(candidate, reference, 2048);
    let stft_log_distance = 0.5 * (d_short + d_long);

    let env_win = ((sr.max(8_000) as f32) * 0.01) as usize;
    let env_c = rms_envelope(candidate, env_win);
    let env_r = rms_envelope(reference, env_win);
    let envelope_correlation = pearson_correlation(&env_c, &env_r);

    let mc = analyze_timbre(candidate, sr);
    let mr = analyze_timbre(reference, sr);
    let centroid_delta_hz = mc.spectral_centroid_hz - mr.spectral_centroid_hz;

    let sc = compute_spectrogram_32(candidate, sr);
    let sr_spec = compute_spectrogram_32(reference, sr);
    let mut band_deltas_db = [0.0_f32; 32];
    let n_frames = sc.frames.len().min(sr_spec.frames.len());
    if n_frames > 0 {
        for b in 0..32 {
            let mut sum_c = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for f in 0..n_frames {
                sum_c += sc.frames[f][b];
                sum_r += sr_spec.frames[f][b];
            }
            let db_c = 20.0 * (sum_c / n_frames as f32 + 1.0e-6).log10();
            let db_r = 20.0 * (sum_r / n_frames as f32 + 1.0e-6).log10();
            band_deltas_db[b] = db_c - db_r;
        }
    }

    let stft_sim = (-0.5 * stft_log_distance).exp();
    let env_sim = 0.5 * (envelope_correlation + 1.0);
    let centroid_sim = (-centroid_delta_hz.abs() / (mr.spectral_centroid_hz.max(200.0))).exp();
    let similarity = (0.55 * stft_sim + 0.25 * env_sim + 0.20 * centroid_sim).clamp(0.0, 1.0);

    MatchReport {
        similarity,
        stft_log_distance,
        envelope_correlation,
        centroid_delta_hz,
        band_deltas_db,
    }
}

fn average_spectrum(samples: &[f32], fft_size: usize) -> Vec<f32> {
    let bins = fft_size / 2 + 1;
    let mut avg = vec![0.0_f32; bins];
    if samples.is_empty() {
        return avg;
    }
    let hop = fft_size / 2;
    let mut count = 0usize;
    let mut pos = 0usize;
    loop {
        let end = (pos + fft_size).min(samples.len());
        let mag = hann_windowed_mag(&samples[pos..end], fft_size);
        for (a, m) in avg.iter_mut().zip(mag.iter()) {
            *a += *m;
        }
        count += 1;
        if end == samples.len() || pos + hop >= samples.len() {
            break;
        }
        pos += hop;
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        for a in &mut avg {
            *a *= inv;
        }
    }
    avg
}

/// Evaluates how closely `candidate` matches a set of `(frequency_hz, linear_amp)` partials.
pub fn match_partials(
    candidate: &[f32],
    target_partials_hz_amp: &[(f32, f32)],
    sr: u32,
) -> PartialMatchReport {
    if candidate.is_empty() || target_partials_hz_amp.is_empty() {
        return PartialMatchReport {
            score: 0.0,
            mean_freq_error_hz: 0.0,
            mean_amp_error_db: 60.0,
            matched_partials: 0,
        };
    }

    let sample_rate = sr.max(8_000) as f32;
    let fft_size = 4096usize;
    let bin_hz = sample_rate / fft_size as f32;
    let mag = average_spectrum(candidate, fft_size);
    let cand_peak = mag.iter().copied().fold(0.0_f32, f32::max).max(1.0e-9);
    let target_peak = target_partials_hz_amp
        .iter()
        .map(|(_, a)| a.abs())
        .fold(0.0_f32, f32::max)
        .max(1.0e-9);

    let mut freq_err_sum = 0.0_f32;
    let mut amp_err_sum = 0.0_f32;
    let mut matched = 0usize;

    for &(f_target, a_target) in target_partials_hz_amp {
        let center = (f_target / bin_hz).round() as usize;
        if center == 0 || center >= mag.len() {
            amp_err_sum += 48.0;
            freq_err_sum += f_target;
            continue;
        }
        let search_radius = 3usize;
        let lo = center.saturating_sub(search_radius).max(1);
        let hi = (center + search_radius).min(mag.len() - 1);
        let mut best_bin = center;
        let mut best_amp = 0.0_f32;
        for b in lo..=hi {
            if mag[b] > best_amp {
                best_amp = mag[b];
                best_bin = b;
            }
        }
        let f_est = best_bin as f32 * bin_hz;
        let freq_err = (f_est - f_target).abs();
        freq_err_sum += freq_err;

        let norm_cand = (best_amp / cand_peak).max(1.0e-6);
        let norm_tgt = (a_target.abs() / target_peak).max(1.0e-6);
        let db_err = (20.0 * (norm_cand / norm_tgt).log10()).abs().min(48.0);
        amp_err_sum += db_err;

        if freq_err <= (2.5 * bin_hz) && db_err < 18.0 {
            matched += 1;
        }
    }

    let n = target_partials_hz_amp.len() as f32;
    let mean_freq_error_hz = freq_err_sum / n;
    let mean_amp_error_db = amp_err_sum / n;
    let match_frac = matched as f32 / n;
    let amp_score = (-mean_amp_error_db / 18.0).exp();
    let freq_score = (-mean_freq_error_hz / (3.0 * bin_hz)).exp();
    let score = (0.45 * amp_score + 0.35 * freq_score + 0.20 * match_frac).clamp(0.0, 1.0);

    PartialMatchReport {
        score,
        mean_freq_error_hz,
        mean_amp_error_db,
        matched_partials: matched,
    }
}

/// Evaluates how closely `candidate`'s harmonic series at `f0_hz` matches `target_harmonic_amps`.
pub fn match_harmonics(
    candidate: &[f32],
    f0_hz: f32,
    target_harmonic_amps: &[f32],
    sr: u32,
) -> HarmonicMatchReport {
    if candidate.is_empty() || target_harmonic_amps.is_empty() || f0_hz <= 0.0 {
        return HarmonicMatchReport {
            score: 0.0,
            f0_hz,
            harmonic_errors_db: Vec::new(),
            odd_even_error: 1.0,
        };
    }

    let sample_rate = sr.max(8_000) as f32;
    let fft_size = 4096usize;
    let bin_hz = sample_rate / fft_size as f32;
    let mag = average_spectrum(candidate, fft_size);

    let mut cand_harms = Vec::with_capacity(target_harmonic_amps.len());
    for k in 1..=target_harmonic_amps.len() {
        let f = f0_hz * (k as f32);
        let center = (f / bin_hz).round() as usize;
        if center == 0 || center >= mag.len() {
            cand_harms.push(0.0);
            continue;
        }
        let lo = center.saturating_sub(2).max(1);
        let hi = (center + 2).min(mag.len() - 1);
        let peak = mag[lo..=hi].iter().copied().fold(0.0_f32, f32::max);
        cand_harms.push(peak);
    }

    let cand_norm = cand_harms.iter().copied().fold(0.0_f32, f32::max).max(1.0e-9);
    let tgt_norm = target_harmonic_amps
        .iter()
        .map(|a| a.abs())
        .fold(0.0_f32, f32::max)
        .max(1.0e-9);

    let mut errors_db = Vec::with_capacity(target_harmonic_amps.len());
    let mut err_sum = 0.0_f32;
    let mut cand_odd = 0.0_f32;
    let mut cand_even = 0.0_f32;
    let mut tgt_odd = 0.0_f32;
    let mut tgt_even = 0.0_f32;

    for (idx, (&ch, &th)) in cand_harms
        .iter()
        .zip(target_harmonic_amps.iter())
        .enumerate()
    {
        let c = (ch / cand_norm).max(1.0e-6);
        let t = (th.abs() / tgt_norm).max(1.0e-6);
        let db = (20.0 * (c / t).log10()).abs().min(48.0);
        errors_db.push(db);
        err_sum += db;
        if (idx + 1) % 2 == 1 {
            cand_odd += c * c;
            tgt_odd += t * t;
        } else {
            cand_even += c * c;
            tgt_even += t * t;
        }
    }

    let cand_oe = if cand_even > 1.0e-9 {
        cand_odd / cand_even
    } else {
        10.0
    };
    let tgt_oe = if tgt_even > 1.0e-9 {
        tgt_odd / tgt_even
    } else {
        10.0
    };
    let odd_even_error = ((cand_oe + 1.0).ln() - (tgt_oe + 1.0).ln()).abs();

    let mean_db = err_sum / target_harmonic_amps.len() as f32;
    let score = (0.75 * (-mean_db / 16.0).exp() + 0.25 * (-odd_even_error).exp()).clamp(0.0, 1.0);

    HarmonicMatchReport {
        score,
        f0_hz,
        harmonic_errors_db: errors_db,
        odd_even_error,
    }
}
