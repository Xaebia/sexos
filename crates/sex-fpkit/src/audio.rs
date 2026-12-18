// SPDX-License-Identifier: GPL-3.0-only
//! Stereo `i16` audio ring pumping aligned with SexOS Bell (`sex_app::sound::Sound`)
//! and `crates/sex-sdl/c/SDL_sexosaudio.c`.

use alloc::vec;
use alloc::vec::Vec;

use crate::{DEFAULT_AUDIO_HZ, MAX_AUDIO_HZ, MIN_AUDIO_HZ};

/// Clamps any sample rate into Bell's supported range (`8_000..=192_000 Hz`).
#[inline]
pub const fn clamp_sample_rate(hz: u32) -> u32 {
    if hz == 0 {
        DEFAULT_AUDIO_HZ
    } else if hz < MIN_AUDIO_HZ {
        MIN_AUDIO_HZ
    } else if hz > MAX_AUDIO_HZ {
        MAX_AUDIO_HZ
    } else {
        hz
    }
}

/// Converts a normalized `f32` sample (`-1.0..=1.0`) to signed 16-bit PCM safely by
/// hard-clamping out-of-range samples. Returns `(sample, clipped)`. Non-finite inputs
/// (`NaN`, `Inf`) become `0`. Volume scaling is applied by the backing [`AudioSink`].
#[inline]
pub fn f32_to_i16(sample: f32) -> (i16, bool) {
    if !sample.is_finite() {
        return (0, false);
    }
    let clipped = sample < -1.0 || sample > 1.0;
    let clamped = sample.clamp(-1.0, 1.0);
    let scaled = (clamped * 32767.0).clamp(i16::MIN as f32, i16::MAX as f32);
    (scaled as i16, clipped)
}

/// Audio configuration for a Foreplay game session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioConfig {
    pub sample_rate_hz: u32,
    /// Target buffered latency ahead of playback (defaults to ~250 ms matching SDL backend).
    pub target_ahead_frames: usize,
    pub volume_percent: u8,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: DEFAULT_AUDIO_HZ,
            target_ahead_frames: (DEFAULT_AUDIO_HZ / 4) as usize,
            volume_percent: 100,
        }
    }
}

impl AudioConfig {
    pub const fn new(sample_rate_hz: u32) -> Self {
        let rate = clamp_sample_rate(sample_rate_hz);
        Self {
            sample_rate_hz: rate,
            target_ahead_frames: (rate / 4) as usize,
            volume_percent: 100,
        }
    }
}

/// Platform audio ring sink (implemented by Bell/SDL on SexOS or [`MemoryAudioSink`] in tests).
pub trait AudioSink {
    fn open(&mut self, rate_hz: u32) -> bool;
    fn room(&self) -> usize;
    fn pending(&self) -> u64;
    fn write_frames(&mut self, frames: &[[i16; 2]]) -> usize;
    fn set_volume(&mut self, percent: u8);
    fn set_paused(&mut self, paused: bool);
    fn close(&mut self);
}

/// Cumulative telemetry for [`AudioRingPump`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioPumpStats {
    pub sample_rate_hz: u32,
    pub frames_submitted: u64,
    pub frames_dropped_full: u64,
    pub nonsilent_frames: u64,
    pub clipped_samples: u64,
    pub paused_calls: u64,
    pub open: bool,
}

/// Converts interleaved stereo `f32` frames to `i16` (hard-clamped, NaN-safe) and pumps
/// them into an [`AudioSink`] with backpressure and clipping telemetry. Volume scaling is
/// forwarded to [`AudioSink::set_volume`].
#[derive(Clone, Debug)]
pub struct AudioRingPump {
    cfg: AudioConfig,
    scratch: Vec<[i16; 2]>,
    paused: bool,
    stats: AudioPumpStats,
}

impl AudioRingPump {
    pub fn new(cfg: AudioConfig) -> Self {
        let rate = clamp_sample_rate(cfg.sample_rate_hz);
        Self {
            cfg: AudioConfig {
                sample_rate_hz: rate,
                target_ahead_frames: cfg.target_ahead_frames.max(256),
                volume_percent: cfg.volume_percent.min(100),
            },
            scratch: Vec::new(),
            paused: false,
            stats: AudioPumpStats {
                sample_rate_hz: rate,
                ..AudioPumpStats::default()
            },
        }
    }

    pub fn open<S: AudioSink>(&mut self, sink: &mut S) -> bool {
        let ok = sink.open(self.cfg.sample_rate_hz);
        if ok {
            sink.set_volume(self.cfg.volume_percent);
            sink.set_paused(false);
        }
        self.paused = false;
        self.stats.open = ok;
        ok
    }

    pub fn set_volume<S: AudioSink>(&mut self, sink: &mut S, percent: u8) {
        self.cfg.volume_percent = percent.min(100);
        if self.stats.open {
            sink.set_volume(self.cfg.volume_percent);
        }
    }

    pub fn set_paused<S: AudioSink>(&mut self, sink: &mut S, paused: bool) {
        self.paused = paused;
        if paused {
            self.stats.paused_calls = self.stats.paused_calls.saturating_add(1);
        }
        if self.stats.open {
            sink.set_paused(paused);
        }
    }

    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Submit stereo `i16` frames directly into `sink`, accounting for backpressure.
    pub fn pump_i16<S: AudioSink>(&mut self, sink: &mut S, frames: &[[i16; 2]]) -> usize {
        if !self.stats.open || self.paused || frames.is_empty() {
            return 0;
        }
        Self::submit_slice(&mut self.stats, sink, frames)
    }

    fn submit_slice<S: AudioSink>(
        stats: &mut AudioPumpStats,
        sink: &mut S,
        frames: &[[i16; 2]],
    ) -> usize {
        let room = sink.room();
        let to_write = frames.len().min(room);
        let written = if to_write > 0 {
            sink.write_frames(&frames[..to_write])
        } else {
            0
        };
        for f in &frames[..written] {
            if f[0] != 0 || f[1] != 0 {
                stats.nonsilent_frames = stats.nonsilent_frames.saturating_add(1);
            }
        }
        stats.frames_submitted = stats.frames_submitted.saturating_add(written as u64);
        stats.frames_dropped_full = stats
            .frames_dropped_full
            .saturating_add((frames.len().saturating_sub(written)) as u64);
        written
    }

    /// Convert stereo `f32` frames to `i16` (hard-clamped, NaN-safe) and pump them.
    /// Volume scaling is handled by the backing [`AudioSink`].
    pub fn pump_f32<S: AudioSink>(&mut self, sink: &mut S, frames: &[[f32; 2]]) -> usize {
        if !self.stats.open || self.paused || frames.is_empty() {
            return 0;
        }
        self.scratch.clear();
        self.scratch.reserve(frames.len());
        let mut clipped = 0u64;
        for f in frames {
            let (l, cl) = f32_to_i16(f[0]);
            let (r, cr) = f32_to_i16(f[1]);
            if cl {
                clipped += 1;
            }
            if cr {
                clipped += 1;
            }
            self.scratch.push([l, r]);
        }
        self.stats.clipped_samples = self.stats.clipped_samples.saturating_add(clipped);
        Self::submit_slice(&mut self.stats, sink, &self.scratch)
    }

    /// Target frame count to keep queued ahead of playback.
    pub const fn target_ahead_frames(&self) -> usize {
        self.cfg.target_ahead_frames
    }

    pub fn close<S: AudioSink>(&mut self, sink: &mut S) {
        if self.stats.open {
            sink.close();
            self.stats.open = false;
        }
    }

    pub const fn stats(&self) -> AudioPumpStats {
        self.stats
    }
}

/// Deterministic ring-buffered audio sink simulating Bell for host tests.
#[derive(Clone, Debug)]
pub struct MemoryAudioSink {
    ring: Vec<[i16; 2]>,
    head: usize,
    tail: usize,
    count: usize,
    pub open: bool,
    pub rate_hz: u32,
    pub volume_percent: u8,
    pub paused: bool,
    pub total_written: u64,
    pub total_drained: u64,
    pub underruns: u64,
}

impl MemoryAudioSink {
    pub fn new(capacity_frames: usize) -> Self {
        let cap = capacity_frames.max(64);
        Self {
            ring: vec![[0, 0]; cap],
            head: 0,
            tail: 0,
            count: 0,
            open: false,
            rate_hz: 0,
            volume_percent: 100,
            paused: false,
            total_written: 0,
            total_drained: 0,
            underruns: 0,
        }
    }

    /// Simulate Bell draining `frames` out of the ring toward the sound card.
    pub fn drain_frames(&mut self, frames: usize) -> Vec<[i16; 2]> {
        if self.paused {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(frames.min(self.count));
        for _ in 0..frames {
            if self.count == 0 {
                self.underruns = self.underruns.saturating_add(1);
                break;
            }
            let sample = self.ring[self.head];
            self.head = (self.head + 1) % self.ring.len();
            self.count -= 1;
            self.total_drained = self.total_drained.saturating_add(1);
            out.push([
                ((sample[0] as i32 * self.volume_percent as i32) / 100) as i16,
                ((sample[1] as i32 * self.volume_percent as i32) / 100) as i16,
            ]);
        }
        out
    }
}

impl AudioSink for MemoryAudioSink {
    fn open(&mut self, rate_hz: u32) -> bool {
        self.rate_hz = clamp_sample_rate(rate_hz);
        self.open = true;
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        self.paused = false;
        true
    }

    fn room(&self) -> usize {
        self.ring.len().saturating_sub(self.count)
    }

    fn pending(&self) -> u64 {
        self.count as u64
    }

    fn write_frames(&mut self, frames: &[[i16; 2]]) -> usize {
        if !self.open {
            return 0;
        }
        let n = frames.len().min(self.room());
        for f in &frames[..n] {
            self.ring[self.tail] = *f;
            self.tail = (self.tail + 1) % self.ring.len();
            self.count += 1;
        }
        self.total_written = self.total_written.saturating_add(n as u64);
        n
    }

    fn set_volume(&mut self, percent: u8) {
        self.volume_percent = percent.min(100);
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    fn close(&mut self) {
        self.open = false;
    }
}
