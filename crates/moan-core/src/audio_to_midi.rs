// SPDX-License-Identifier: GPL-3.0-only
//! Pure DSP pitch & onset detector for offline Extract MIDI.
//! 0 MB AI required: downsampled autocorrelation / YIN-style F0 + energy onset segmentation.

use crate::{
    dsp_math::{log2_f32, round_f32, sqrt_f32},
    midi::{Error, Note, Pattern, Instrument, MAX_FRAMES, MAX_NOTES, MAX_VOICES},
    Frame, RATE,
};
use alloc::vec::Vec;

/// Offline extraction of MIDI notes from audio frames using deterministic DSP.
pub fn extract_midi(frames: &[Frame], bpm: u16) -> Result<Pattern, Error> {
    if !(30..=240).contains(&bpm) {
        return Err(Error::Range);
    }
    let total_frames = frames.len() as u32;
    if total_frames == 0 || total_frames > MAX_FRAMES {
        return Err(Error::Range);
    }

    const BLOCK_SIZE: usize = 512;
    const HOP_SIZE: usize = 256;
    const SILENCE_THRESH: f32 = 250.0; // i16 amplitude threshold

    let num_hops = frames.len() / HOP_SIZE;
    if num_hops == 0 {
        return Ok(Pattern {
            frames: total_frames,
            bpm,
            instrument: Instrument::SilkTriangle,
            notes: Vec::new(),
        });
    }

    let mut detected_pitches: Vec<(usize, u8, u8, bool)> = Vec::new(); // (hop_idx, key, velocity, is_onset)
    detected_pitches
        .try_reserve(num_hops)
        .map_err(|_| Error::Memory)?;

    // Reusable zero-padded stack buffers (`BLOCK_SIZE = 512`, `max_lag <= 510`, max index 1021 < 1024).
    let mut mono = [0.0f32; 1024];
    let mut psq = [0.0f64; BLOCK_SIZE + 1];
    let mut corrs = [0.0f32; BLOCK_SIZE + 2];
    let mut prev_energy = 0.0f32;

    for hop in 0..num_hops {
        let start = hop * HOP_SIZE;
        let end = (start + BLOCK_SIZE).min(frames.len());
        let slice = &frames[start..end];
        let len = slice.len();
        if len < 256 {
            break;
        }

        // Single pass: stereo-to-mono + f64 prefix energy (`psq`) for RMS and O(1) lag energies.
        let mut acc = 0.0f64;
        for i in 0..len {
            let m = (slice[i][0] as f32 + slice[i][1] as f32) * 0.5;
            mono[i] = m;
            acc += (m as f64) * (m as f64);
            psq[i + 1] = acc;
        }
        let rms = sqrt_f32((acc / len as f64) as f32);

        if rms < SILENCE_THRESH {
            prev_energy = rms;
            continue;
        }

        let is_onset = prev_energy > SILENCE_THRESH && (rms - prev_energy) > prev_energy * 0.5;

        // Lag range 50 Hz..1000 Hz at 48 kHz -> lag 48..=min(960, len - 2) (<= 510).
        let max_lag = 960.min(len - 2);
        let min_lag = 48;
        // Zero-pad tail past `len` so 8-lag SIMD autocorrelation needs zero edge branches.
        mono[len..len + max_lag].fill(0.0);

        let mut global_max = -1.0f32;
        let total_sq = psq[len];
        let mut lag = min_lag;
        while lag + 8 <= max_lag + 1 {
            let n_iter = len - lag;
            let mut a0 = [0.0f32; 4];
            let mut a1 = [0.0f32; 4];
            for i in 0..n_iter {
                let x0 = mono[i];
                let y = &mono[i + lag..i + lag + 8];
                for m in 0..4 {
                    a0[m] += x0 * y[m];
                    a1[m] += x0 * y[m + 4];
                }
            }
            for m in 0..8 {
                let l = lag + m;
                let prod = if m < 4 { a0[m] } else { a1[m - 4] };
                let e0 = psq[len - l];
                let e1 = total_sq - psq[l];
                let denom = sqrt_f32((e0 * e1) as f32);
                let r = if denom > 1e-4 { prod / denom } else { 0.0 };
                corrs[l] = r;
                if r > global_max {
                    global_max = r;
                }
            }
            lag += 8;
        }
        while lag <= max_lag {
            let count = len - lag;
            let mut prod = 0.0f32;
            for i in 0..count {
                prod += mono[i] * mono[i + lag];
            }
            let e0 = psq[count];
            let e1 = total_sq - psq[lag];
            let denom = sqrt_f32((e0 * e1) as f32);
            let r = if denom > 1e-4 { prod / denom } else { 0.0 };
            corrs[lag] = r;
            if r > global_max {
                global_max = r;
            }
            lag += 1;
        }

        // Find the first local maximum peak that is close to the global maximum (avoids octave subharmonic errors)
        let mut best_lag = 0usize;
        let peak_threshold = (global_max * 0.85).max(0.4);

        for lag in (min_lag + 1)..max_lag {
            if corrs[lag] > corrs[lag - 1] && corrs[lag] >= corrs[lag + 1] && corrs[lag] >= peak_threshold {
                best_lag = lag;
                break;
            }
        }

        if best_lag == 0 && global_max >= 0.4 {
            for lag in min_lag..=max_lag {
                if corrs[lag] == global_max {
                    best_lag = lag;
                    break;
                }
            }
        }

        if best_lag >= min_lag && best_lag < max_lag {
            // Parabolic interpolation for sub-sample lag accuracy
            let a = corrs[best_lag - 1];
            let b = corrs[best_lag];
            let c = corrs[best_lag + 1];
            let denom = a - 2.0 * b + c;
            let delta = if denom.abs() > 1e-6 {
                (a - c) / (2.0 * denom)
            } else {
                0.0
            };
            let fine_lag = best_lag as f32 + delta.clamp(-0.5, 0.5);

            let freq = RATE as f32 / fine_lag;
            let key_f = 69.0 + 12.0 * log2_f32(freq / 440.0);
            let key = (round_f32(key_f) as i32).clamp(1, 127) as u8;

            // Velocity from RMS amplitude
            let vel = ((rms / 16000.0) * 127.0).clamp(1.0, 127.0) as u8;
            detected_pitches.push((hop, key, vel, is_onset));
        }

        prev_energy = rms;
    }

    // Segment detected hops into notes
    let mut notes: Vec<Note> = Vec::new();
    notes.try_reserve(MAX_NOTES).map_err(|_| Error::Memory)?;

    let mut current_note: Option<(usize, usize, u8, u8)> = None; // (start_hop, end_hop, key, max_vel)

    for &(hop, key, vel, is_onset) in &detected_pitches {
        match current_note {
            None => {
                current_note = Some((hop, hop + 1, key, vel));
            }
            Some((start_hop, end_hop, cur_key, max_vel)) => {
                if !is_onset && hop == end_hop && key == cur_key {
                    // Contiguous and same pitch without onset: extend note
                    current_note = Some((start_hop, hop + 1, cur_key, max_vel.max(vel)));
                } else {
                    // Note ended
                    let start_frame = (start_hop * HOP_SIZE) as u32;
                    let note_frames = ((end_hop - start_hop) * HOP_SIZE) as u32;
                    if note_frames >= 480 && notes.len() < MAX_NOTES {
                        let clamped_frames = note_frames.min(total_frames.saturating_sub(start_frame));
                        if clamped_frames > 0 {
                            notes.push(Note {
                                start: start_frame,
                                frames: clamped_frames,
                                key: cur_key,
                                velocity: max_vel,
                            });
                        }
                    }
                    current_note = Some((hop, hop + 1, key, vel));
                }
            }
        }
    }

    if let Some((start_hop, end_hop, cur_key, max_vel)) = current_note {
        let start_frame = (start_hop * HOP_SIZE) as u32;
        let note_frames = ((end_hop - start_hop) * HOP_SIZE) as u32;
        if note_frames >= 480 && notes.len() < MAX_NOTES {
            let clamped_frames = note_frames.min(total_frames.saturating_sub(start_frame));
            if clamped_frames > 0 {
                notes.push(Note {
                    start: start_frame,
                    frames: clamped_frames,
                    key: cur_key,
                    velocity: max_vel,
                });
            }
        }
    }

    // Validate polyphony constraint (<= MAX_VOICES) in O(N) for sorted non-overlapping notes
    // (or O(N log N) sweep fallback).
    if notes.windows(2).any(|w| w[0].start + w[0].frames > w[1].start) {
        let mut events = Vec::new();
        events
            .try_reserve_exact(notes.len() * 2)
            .map_err(|_| Error::Memory)?;
        for note in &notes {
            events.push((note.start, 1i32));
            events.push((note.start + note.frames, -1i32));
        }
        // Ends (-1) sort before starts (+1) at the same timestamp so touching notes don't overlap.
        events.sort_unstable();
        let mut active = 0i32;
        for (_, delta) in events {
            active += delta;
            if active > MAX_VOICES as i32 {
                return Err(Error::Polyphony);
            }
        }
    }

    let pattern = Pattern {
        frames: total_frames,
        bpm,
        instrument: Instrument::SilkTriangle,
        notes,
    };

    pattern.validate()?;
    Ok(pattern)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp_math::{sin_f32, TAU};

    fn tone(hz: f32, amp: f32, len: usize) -> Vec<Frame> {
        (0..len)
            .map(|i| {
                let s = (amp * sin_f32(TAU * hz * i as f32 / RATE as f32) * 32767.0) as i16;
                [s, s]
            })
            .collect()
    }

    #[test]
    fn extract_midi_autocorr_matches_reference_exact_pitch() {
        let buf = tone(440.0, 0.5, RATE as usize / 2);
        let pat = extract_midi(&buf, 120).unwrap();
        assert_eq!(pat.notes.len(), 1);
        assert_eq!(pat.notes[0].key, 69, "440 Hz must map to MIDI A4 (69)");
    }

    #[test]
    fn extract_midi_handles_silence_short_and_range_errors() {
        assert_eq!(extract_midi(&[], 120), Err(Error::Range));
        assert_eq!(extract_midi(&[[0, 0]; 512], 20), Err(Error::Range));
        let short = extract_midi(&[[1000, 1000]; 100], 120).unwrap();
        assert!(short.notes.is_empty());
        let silent = extract_midi(&[[0, 0]; 4096], 120).unwrap();
        assert!(silent.notes.is_empty());
    }

    #[test]
    fn extract_midi_tracks_multinote_melody_and_partial_tail() {
        let mut buf = tone(261.63, 0.5, 12_000);
        buf.extend_from_slice(&tone(392.0, 0.5, 12_000));
        // Append partial tail (300 frames -> triggers tail lag < 510 path).
        buf.extend_from_slice(&tone(523.25, 0.5, 300));
        let pat = extract_midi(&buf, 120).unwrap();
        assert!(pat.notes.len() >= 2);
        assert_eq!(pat.notes[0].key, 60);
        assert_eq!(pat.notes[1].key, 67);
    }
}
