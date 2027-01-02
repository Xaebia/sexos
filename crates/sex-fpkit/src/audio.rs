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
    let abs_bits = sample.to_bits() & 0x7fff_ffff;
    if abs_bits >= 0x7f80_0000 {
        return (0, false);
    }
    if abs_bits <= 0x3f80_0000 {
        return ((sample * 32767.0) as i16, false);
    }
    if sample > 0.0 {
        (i16::MAX, true)
    } else {
        (-32767, true)
    }
}

/// Exact division-free `x / 100` (truncating toward zero) for `|x| <= 3_276_800`.
/// Uses reciprocal multiplier `ceil(2^32 / 100) = 42_949_673`, bit-exact for all
/// `i16 * (0..=100)` products.
#[inline(always)]
const fn div100_i32_exact(x: i32) -> i16 {
    let sign = x >> 31;
    let abs_x = (x ^ sign).wrapping_sub(sign) as u32;
    let q = ((abs_x as u64 * 42_949_673u64) >> 32) as i32;
    ((q ^ sign).wrapping_sub(sign)) as i16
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
            sink.write_frames(&frames[..to_write]).min(to_write)
        } else {
            0
        };
        let mut nonsilent = 0u64;
        for f in &frames[..written] {
            nonsilent += ((f[0] | f[1]) != 0) as u64;
        }
        stats.nonsilent_frames = stats.nonsilent_frames.saturating_add(nonsilent);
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
        let room = sink.room();
        let to_write = frames.len().min(room);
        let mut clipped = 0u64;
        let mut nonsilent_all = 0u64;

        if to_write > 0 {
            self.scratch.resize(to_write, [0, 0]);
            for (dst, src) in self.scratch[..to_write].iter_mut().zip(&frames[..to_write]) {
                let (l, cl) = f32_to_i16(src[0]);
                let (r, cr) = f32_to_i16(src[1]);
                clipped += cl as u64 + cr as u64;
                nonsilent_all += ((l | r) != 0) as u64;
                *dst = [l, r];
            }
        }

        // Count clipping over any overflow tail without allocating or converting into scratch.
        for src in &frames[to_write..] {
            let bl = src[0].to_bits() & 0x7fff_ffff;
            let br = src[1].to_bits() & 0x7fff_ffff;
            clipped += (bl > 0x3f80_0000 && bl < 0x7f80_0000) as u64
                + (br > 0x3f80_0000 && br < 0x7f80_0000) as u64;
        }
        self.stats.clipped_samples = self.stats.clipped_samples.saturating_add(clipped);

        let written = if to_write > 0 {
            sink.write_frames(&self.scratch[..to_write]).min(to_write)
        } else {
            0
        };
        let nonsilent = if written == to_write {
            nonsilent_all
        } else {
            let mut acc = 0u64;
            for f in &self.scratch[..written] {
                acc += ((f[0] | f[1]) != 0) as u64;
            }
            acc
        };
        self.stats.nonsilent_frames = self.stats.nonsilent_frames.saturating_add(nonsilent);
        self.stats.frames_submitted = self.stats.frames_submitted.saturating_add(written as u64);
        self.stats.frames_dropped_full = self
            .stats
            .frames_dropped_full
            .saturating_add((frames.len().saturating_sub(written)) as u64);
        written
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
        let mut out = Vec::new();
        let _ = self.drain_frames_into(frames, &mut out);
        out
    }

    /// Zero-allocation variant of [`Self::drain_frames`] writing into a caller-owned buffer.
    pub fn drain_frames_into(&mut self, frames: usize, out: &mut Vec<[i16; 2]>) -> usize {
        out.clear();
        if self.paused || frames == 0 {
            return 0;
        }
        let n = frames.min(self.count);
        if frames > self.count {
            self.underruns = self.underruns.saturating_add(1);
        }
        if n == 0 {
            return 0;
        }
        let cap = self.ring.len();
        let first = n.min(cap - self.head);
        let second = n - first;
        let vol = self.volume_percent.min(100);

        if vol == 100 {
            out.reserve(n);
            out.extend_from_slice(&self.ring[self.head..self.head + first]);
            if second > 0 {
                out.extend_from_slice(&self.ring[..second]);
            }
        } else if vol == 0 {
            out.resize(n, [0, 0]);
        } else {
            out.resize(n, [0, 0]);
            let v = vol as i32;
            for (dst, src) in out[..first]
                .iter_mut()
                .zip(&self.ring[self.head..self.head + first])
            {
                *dst = [
                    div100_i32_exact(src[0] as i32 * v),
                    div100_i32_exact(src[1] as i32 * v),
                ];
            }
            if second > 0 {
                for (dst, src) in out[first..n].iter_mut().zip(&self.ring[..second]) {
                    *dst = [
                        div100_i32_exact(src[0] as i32 * v),
                        div100_i32_exact(src[1] as i32 * v),
                    ];
                }
            }
        }

        if second > 0 {
            self.head = second;
        } else {
            let next_head = self.head + first;
            self.head = if next_head == cap { 0 } else { next_head };
        }
        self.count -= n;
        self.total_drained = self.total_drained.saturating_add(n as u64);
        n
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
        if !self.open || frames.is_empty() {
            return 0;
        }
        let n = frames.len().min(self.room());
        if n == 0 {
            return 0;
        }
        let cap = self.ring.len();
        let first = n.min(cap - self.tail);
        self.ring[self.tail..self.tail + first].copy_from_slice(&frames[..first]);
        let second = n - first;
        if second > 0 {
            self.ring[..second].copy_from_slice(&frames[first..n]);
            self.tail = second;
        } else {
            let next_tail = self.tail + first;
            self.tail = if next_tail == cap { 0 } else { next_tail };
        }
        self.count += n;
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
