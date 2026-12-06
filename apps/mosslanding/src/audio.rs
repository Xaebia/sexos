// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust WAV (PCM_16) parser, waveform peak analyzer, and Bell-backed audio player.

use crate::types::GeneratedAudio;

/// Number of waveform amplitude bins generated for the Noir Glass visualizer.
pub const WAVEFORM_BINS: usize = 120;

/// Output sample rate used by SexOS Bell audio mixer.
#[cfg(target_os = "hermit")]
const BELL_RATE: u32 = sex_app::sound::RATE as u32;

/// Parse a standard RIFF/WAVE PCM_16 buffer into `(sample_rate, channels, mono_f32_samples)`.
///
/// Handles arbitrary metadata chunks before or after `fmt ` and `data` (e.g. `JUNK`, `LIST`,
/// `fact`, `bext`), and downmixes multi-channel audio (including stereo) to normalized `-1.0..=1.0`
/// mono `f32` samples.
pub fn parse_wav_pcm16(wav: &[u8]) -> Result<(u32, u16, Vec<f32>), String> {
    if wav.len() < 12 {
        return Err("WAV data too short for RIFF header".to_string());
    }
    if &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("Invalid WAV header: expected RIFF/WAVE".to_string());
    }

    let mut fmt_audio_format: Option<u16> = None;
    let mut fmt_channels: Option<u16> = None;
    let mut fmt_sample_rate: Option<u32> = None;
    let mut fmt_bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset: usize = 12;
    while offset + 8 <= wav.len() {
        let chunk_id = &wav[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            wav[offset + 4],
            wav[offset + 5],
            wav[offset + 6],
            wav[offset + 7],
        ]) as usize;
        offset += 8;

        // Streaming WAV generators sometimes write 0xFFFF_FFFF or 0x7FFF_FFFF for the data chunk size.
        let is_streaming_data =
            chunk_id == b"data" && (chunk_size == 0xFFFF_FFFF || chunk_size == 0x7FFF_FFFF);

        let chunk_end = if is_streaming_data {
            wav.len()
        } else {
            match offset.checked_add(chunk_size) {
                Some(end) if end <= wav.len() => end,
                _ => {
                    return Err(format!(
                        "Truncated WAV chunk '{}': declared {} bytes, {} remaining",
                        String::from_utf8_lossy(chunk_id),
                        chunk_size,
                        wav.len().saturating_sub(offset)
                    ));
                }
            }
        };

        let payload = &wav[offset..chunk_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err("WAV 'fmt ' chunk is shorter than 16 bytes".to_string());
            }
            let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            fmt_audio_format = Some(audio_format);
            fmt_channels = Some(channels);
            fmt_sample_rate = Some(sample_rate);
            fmt_bits_per_sample = Some(bits_per_sample);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are word-aligned (2 bytes): odd-sized chunks have a 1-byte pad.
        let padded = chunk_end.saturating_add(chunk_size & 1);
        offset = padded.min(wav.len());
    }

    let audio_format = fmt_audio_format.ok_or_else(|| "Missing WAV 'fmt ' chunk".to_string())?;
    if audio_format != 1 {
        return Err(format!(
            "Unsupported WAV format code {} (only PCM_16 format 1 is supported)",
            audio_format
        ));
    }

    let channels = fmt_channels.unwrap_or(0);
    if channels == 0 {
        return Err("Invalid WAV channel count: 0".to_string());
    }

    let sample_rate = fmt_sample_rate.unwrap_or(0);
    if sample_rate == 0 {
        return Err("Invalid WAV sample rate: 0".to_string());
    }

    let bits_per_sample = fmt_bits_per_sample.unwrap_or(0);
    if bits_per_sample != 16 {
        return Err(format!(
            "Unsupported WAV bit depth {} (only 16-bit PCM is supported)",
            bits_per_sample
        ));
    }

    let data = data_slice.ok_or_else(|| "Missing WAV 'data' chunk".to_string())?;
    let frame_bytes = (channels as usize) * 2;
    let frame_count = data.len() / frame_bytes;
    let inv_channels = 1.0f32 / (channels as f32);
    let mut mono = Vec::with_capacity(frame_count);

    for frame_idx in 0..frame_count {
        let base = frame_idx * frame_bytes;
        let mut acc = 0.0f32;
        for ch in 0..(channels as usize) {
            let pos = base + ch * 2;
            let raw = i16::from_le_bytes([data[pos], data[pos + 1]]);
            acc += (raw as f32) / 32768.0;
        }
        mono.push((acc * inv_channels).clamp(-1.0, 1.0));
    }

    Ok((sample_rate, channels, mono))
}

/// Compute normalized `0.0..=1.0` peak amplitudes across `bins` evenly spaced buckets
/// for the waveform visualizer.
pub fn compute_peaks(samples: &[f32], bins: usize) -> Vec<f32> {
    if bins == 0 {
        return Vec::new();
    }
    if samples.is_empty() {
        return vec![0.0; bins];
    }

    let len = samples.len();
    let mut peaks = Vec::with_capacity(bins);
    let mut global_max = 0.0f32;

    for i in 0..bins {
        let start = (i * len) / bins;
        let mut end = ((i + 1) * len) / bins;
        if end <= start {
            end = (start + 1).min(len);
        }
        let mut bucket_max = 0.0f32;
        for &s in &samples[start..end] {
            let a = s.abs();
            if a > bucket_max {
                bucket_max = a;
            }
        }
        if bucket_max > global_max {
            global_max = bucket_max;
        }
        peaks.push(bucket_max);
    }

    if global_max > 1e-6 {
        let inv = 1.0 / global_max;
        for p in &mut peaks {
            *p = (*p * inv).clamp(0.0, 1.0);
        }
    } else {
        for p in &mut peaks {
            *p = 0.0;
        }
    }

    peaks
}

/// Parse raw WAV bytes, compute 120 waveform peak bins and duration, and build a `GeneratedAudio`.
pub fn build_generated_audio(
    wav_bytes: Vec<u8>,
    prompt: String,
    suggested_filename: String,
) -> Result<GeneratedAudio, String> {
    let (sample_rate, channels, mono_samples) = parse_wav_pcm16(&wav_bytes)?;
    let peaks = compute_peaks(&mono_samples, WAVEFORM_BINS);
    let duration_secs = if sample_rate > 0 {
        mono_samples.len() as f32 / sample_rate as f32
    } else {
        0.0
    };

    Ok(GeneratedAudio {
        wav_bytes,
        sample_rate,
        channels,
        duration_secs,
        peaks,
        mono_samples,
        prompt,
        suggested_filename,
    })
}

/// Playback state and Bell audio streamer for a single `GeneratedAudio` clip.
pub struct AudioPlayer {
    pub is_playing: bool,
    pub position_secs: f32,
    pub duration_secs: f32,
    pub sample_rate: u32,
    pub mono_samples: Vec<f32>,
    #[cfg(target_os = "hermit")]
    sound: Option<sex_app::sound::Sound>,
    #[cfg(target_os = "hermit")]
    bell_sample_pos: f64,
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPlayer {
    pub fn new() -> Self {
        Self {
            is_playing: false,
            position_secs: 0.0,
            duration_secs: 0.0,
            sample_rate: 24_000,
            mono_samples: Vec::new(),
            #[cfg(target_os = "hermit")]
            sound: sex_app::sound::Sound::open(),
            #[cfg(target_os = "hermit")]
            bell_sample_pos: 0.0,
        }
    }

    /// Load a generated audio clip into the player and reset the playhead to the beginning.
    pub fn load(&mut self, audio: &GeneratedAudio) {
        self.stop();
        self.sample_rate = audio.sample_rate;
        self.duration_secs = audio.duration_secs;
        self.mono_samples = audio.mono_samples.clone();
        self.position_secs = 0.0;
        #[cfg(target_os = "hermit")]
        {
            self.bell_sample_pos = 0.0;
        }
    }

    /// Toggle between playing and paused. Restarts from 0 if currently at the end of the clip.
    pub fn toggle_play(&mut self) {
        if self.mono_samples.is_empty() || self.duration_secs <= 0.0 {
            self.is_playing = false;
            return;
        }
        if !self.is_playing {
            if self.position_secs >= self.duration_secs {
                self.position_secs = 0.0;
            }
            self.is_playing = true;
            #[cfg(target_os = "hermit")]
            {
                self.bell_sample_pos = (self.position_secs as f64) * (self.sample_rate as f64);
                if let Some(sound) = &mut self.sound {
                    sound.reopen();
                    sound.pause(false);
                }
            }
        } else {
            self.is_playing = false;
            #[cfg(target_os = "hermit")]
            {
                if let Some(sound) = &mut self.sound {
                    sound.pause(true);
                    sound.skip();
                }
            }
        }
    }

    /// Stop playback and rewind playhead to 0.0s.
    pub fn stop(&mut self) {
        self.is_playing = false;
        self.position_secs = 0.0;
        #[cfg(target_os = "hermit")]
        {
            self.bell_sample_pos = 0.0;
            if let Some(sound) = &mut self.sound {
                sound.pause(true);
                sound.skip();
            }
        }
    }

    /// Seek to a normalized fraction `0.0..=1.0` of the track duration.
    pub fn seek_fraction(&mut self, frac: f32) {
        let clamped = frac.clamp(0.0, 1.0);
        self.position_secs = clamped * self.duration_secs;
        #[cfg(target_os = "hermit")]
        {
            self.bell_sample_pos = (self.position_secs as f64) * (self.sample_rate as f64);
            if let Some(sound) = &mut self.sound {
                sound.skip();
            }
        }
    }

    /// Advance the playhead by `dt_secs` and, on SexOS (`hermit`), pump resampled 48 kHz
    /// stereo PCM frames to Bell audio if available.
    pub fn tick(&mut self, dt_secs: f32) {
        if !self.is_playing || self.duration_secs <= 0.0 || self.mono_samples.is_empty() {
            return;
        }

        if dt_secs > 0.0 {
            self.position_secs += dt_secs;
        }

        #[cfg(target_os = "hermit")]
        self.pump_bell();

        if self.position_secs >= self.duration_secs {
            self.position_secs = self.duration_secs;
            self.is_playing = false;
        }
    }

    /// Current playback progress as a normalized `0.0..=1.0` fraction.
    pub fn progress_fraction(&self) -> f32 {
        if self.duration_secs <= 0.0 {
            0.0
        } else {
            (self.position_secs / self.duration_secs).clamp(0.0, 1.0)
        }
    }

    #[cfg(target_os = "hermit")]
    fn pump_bell(&mut self) {
        let Some(sound) = &mut self.sound else {
            return;
        };
        if self.sample_rate == 0 || self.mono_samples.is_empty() {
            return;
        }

        // Maintain a ~128 ms cushion (6144 frames at 48 kHz) in Bell's ring buffer so
        // UI repaints never underrun or click.
        let room = sound.room();
        let want = if room > 4096 { room.min(6144) } else { 0 };
        if want == 0 {
            return;
        }

        let step = (self.sample_rate as f64) / (BELL_RATE as f64);
        let len = self.mono_samples.len();
        let mut frames = Vec::with_capacity(want);

        for _ in 0..want {
            let idx = self.bell_sample_pos as usize;
            if idx >= len {
                break;
            }
            let frac = (self.bell_sample_pos - (idx as f64)) as f32;
            let s0 = self.mono_samples[idx];
            let s1 = if idx + 1 < len {
                self.mono_samples[idx + 1]
            } else {
                s0
            };
            let sample = s0 + (s1 - s0) * frac;
            let pcm = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
            frames.push([pcm, pcm]);
            self.bell_sample_pos += step;
        }

        if !frames.is_empty() {
            let written = sound.write(&frames);
            if written < frames.len() {
                // Rewind cursor for any frames that did not fit in the ring.
                let unwritten = (frames.len() - written) as f64;
                self.bell_sample_pos = (self.bell_sample_pos - unwritten * step).max(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(sample_rate: u32, channels: u16, pcm_samples: &[i16], extra_chunk: Option<(&[u8; 4], &[u8])>) -> Vec<u8> {
        let data_bytes = pcm_samples.len() * 2;
        let mut body = Vec::new();

        // fmt chunk (16 bytes)
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&16u32.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes()); // PCM
        body.extend_from_slice(&channels.to_le_bytes());
        body.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * (channels as u32) * 2;
        body.extend_from_slice(&byte_rate.to_le_bytes());
        let block_align = channels * 2;
        body.extend_from_slice(&block_align.to_le_bytes());
        body.extend_from_slice(&16u16.to_le_bytes()); // bits per sample

        // optional extra chunk before data
        if let Some((tag, payload)) = extra_chunk {
            body.extend_from_slice(tag);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0); // RIFF word-alignment pad
            }
        }

        // data chunk
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &s in pcm_samples {
            body.extend_from_slice(&s.to_le_bytes());
        }

        let mut wav = Vec::with_capacity(12 + body.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(&body);
        wav
    }

    #[test]
    fn parse_mono_pcm16_wav() {
        let samples = [0i16, 16384, -16384, 32767, -32768];
        let wav = make_wav(24_000, 1, &samples, None);
        let (sr, ch, mono) = parse_wav_pcm16(&wav).expect("valid mono WAV");
        assert_eq!(sr, 24_000);
        assert_eq!(ch, 1);
        assert_eq!(mono.len(), 5);
        assert!((mono[0] - 0.0).abs() < 1e-5);
        assert!((mono[1] - 0.5).abs() < 1e-4);
        assert!((mono[2] + 0.5).abs() < 1e-4);
        assert!(mono[3] > 0.99);
        assert!((mono[4] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn parse_stereo_wav_with_extra_odd_chunk() {
        // 3 stereo frames: (0.5, -0.5) -> 0.0; (0.5, 0.5) -> 0.5; (-1.0, 0.0) -> -0.5
        let interleaved = [16384i16, -16384, 16384, 16384, -32768, 0];
        let wav = make_wav(48_000, 2, &interleaved, Some((b"JUNK", b"abcde")));
        let (sr, ch, mono) = parse_wav_pcm16(&wav).expect("valid stereo WAV with JUNK");
        assert_eq!(sr, 48_000);
        assert_eq!(ch, 2);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.0).abs() < 1e-4);
        assert!((mono[1] - 0.5).abs() < 1e-4);
        assert!((mono[2] + 0.5).abs() < 1e-4);
    }

    #[test]
    fn reject_invalid_wav_headers() {
        assert!(parse_wav_pcm16(b"short").is_err());
        assert!(parse_wav_pcm16(b"NOT_A_RIFF_FILE_AT_ALL").is_err());

        // Non-PCM format code (3 = IEEE float)
        let mut bad_fmt = make_wav(24_000, 1, &[0, 0], None);
        bad_fmt[20] = 3;
        bad_fmt[21] = 0;
        assert!(parse_wav_pcm16(&bad_fmt).is_err());

        // 8-bit instead of 16-bit
        let mut bad_bits = make_wav(24_000, 1, &[0, 0], None);
        bad_bits[34] = 8;
        bad_bits[35] = 0;
        assert!(parse_wav_pcm16(&bad_bits).is_err());
    }

    #[test]
    fn compute_peaks_normalizes_and_handles_edge_cases() {
        assert!(compute_peaks(&[0.5, 1.0], 0).is_empty());
        assert_eq!(compute_peaks(&[], 4), vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(compute_peaks(&[0.0, 0.0, 0.0, 0.0], 2), vec![0.0, 0.0]);

        let samples = [0.1, -0.25, 0.05, 0.5];
        let peaks = compute_peaks(&samples, 2);
        assert_eq!(peaks.len(), 2);
        assert!((peaks[0] - 0.5).abs() < 1e-5);
        assert!((peaks[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn build_generated_audio_and_player_lifecycle() {
        // 1.0 second of 1000 Hz sample rate audio
        let pcm: Vec<i16> = (0..1000)
            .map(|i| if i % 2 == 0 { 16384 } else { -16384 })
            .collect();
        let wav = make_wav(1000, 1, &pcm, None);
        let audio = build_generated_audio(wav, "Hello world".into(), "hello.wav".into())
            .expect("build_generated_audio");

        assert_eq!(audio.sample_rate, 1000);
        assert_eq!(audio.channels, 1);
        assert!((audio.duration_secs - 1.0).abs() < 1e-4);
        assert_eq!(audio.peaks.len(), WAVEFORM_BINS);
        assert_eq!(audio.suggested_filename, "hello.wav");

        let mut player = AudioPlayer::new();
        assert_eq!(player.progress_fraction(), 0.0);
        player.load(&audio);
        assert!(!player.is_playing);
        assert!((player.duration_secs - 1.0).abs() < 1e-4);

        player.toggle_play();
        assert!(player.is_playing);
        player.tick(0.25);
        assert!((player.position_secs - 0.25).abs() < 1e-4);
        assert!((player.progress_fraction() - 0.25).abs() < 1e-4);

        player.seek_fraction(0.8);
        assert!((player.position_secs - 0.8).abs() < 1e-4);
        player.tick(0.5); // passes end (1.0s)
        assert!(!player.is_playing);
        assert!((player.position_secs - 1.0).abs() < 1e-4);
        assert!((player.progress_fraction() - 1.0).abs() < 1e-4);

        // Toggling play at the end restarts from 0
        player.toggle_play();
        assert!(player.is_playing);
        assert!((player.position_secs - 0.0).abs() < 1e-4);

        player.stop();
        assert!(!player.is_playing);
        assert!((player.position_secs - 0.0).abs() < 1e-4);
    }
}
