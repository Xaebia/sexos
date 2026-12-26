// SPDX-License-Identifier: GPL-3.0-only
//! Deterministic 64-frame low-latency buffer mode for Moan Studio (`#![no_std]` + `alloc`).
//!
//! At 48 kHz, a 64-frame quantum spans `1.333 ms` (`1_333 us`). All scratch buffers and
//! PDC delay lines live inside the pre-compiled [`AudioGraph`] (`max_block_size = 64`),
//! so [`LowLatencyEngine::process_64`] performs zero heap allocations on the audio path.

use crate::audio_graph::{AudioGraph, GraphError, NodeId, StereoSample};
use moan_core::Frame;

/// Low-latency studio buffer quantum (64 stereo frames = ~1.33 ms at 48 kHz).
pub const BUFFER_FRAMES_64: usize = 64;
/// Standard desktop buffer quantum (512 stereo frames = ~10.67 ms at 48 kHz).
pub const BUFFER_FRAMES_STANDARD: usize = 512;
/// Maximum allowed buffer quantum (2048 stereo frames = ~42.67 ms at 48 kHz).
pub const BUFFER_FRAMES_MAX: usize = 2048;
/// Default studio sample rate in Hz.
pub const SAMPLE_RATE_HZ: u32 = 48_000;
/// Maximum consecutive inter-sample step jump before flagging a glitch/discontinuity.
pub const GLITCH_STEP_THRESHOLD: i32 = 24_576;
/// Deadline budget in milliseconds for one 64-frame quantum at 48 kHz (`floor(64/48) = 1 ms`).
pub const QUANTUM_BUDGET_MS_64: u64 = 1;

/// Validation and authorization errors for low-latency buffer requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowLatencyError {
    /// Caller PD is zero or does not match the authorized Moan studio PD.
    UnauthorizedCaller,
    /// Only the active foreground studio session may hold 64-frame real-time mode.
    NotFocused,
    /// Buffer quantum is out of bounds or not a power of two in `64..=2048`.
    InvalidBufferFrames,
    /// Sample rate is out of supported range (`8_000..=192_000` Hz).
    InvalidSampleRate,
}

/// Validated low-latency configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowLatencyConfig {
    pub buffer_frames: usize,
    pub sample_rate_hz: u32,
    pub budget_ticks: u64,
}

impl LowLatencyConfig {
    /// Default 64-frame low-latency profile at 48 kHz.
    pub const LOW_LATENCY_64: Self = Self {
        buffer_frames: BUFFER_FRAMES_64,
        sample_rate_hz: SAMPLE_RATE_HZ,
        budget_ticks: QUANTUM_BUDGET_MS_64,
    };

    /// Standard 512-frame playback profile at 48 kHz.
    pub const STANDARD_512: Self = Self {
        buffer_frames: BUFFER_FRAMES_STANDARD,
        sample_rate_hz: SAMPLE_RATE_HZ,
        budget_ticks: 10,
    };

    #[inline]
    pub const fn is_low_latency_64(self) -> bool {
        self.buffer_frames == BUFFER_FRAMES_64
    }
}

/// Pure boundary check for buffer quantum sizes (power of two in `64..=2048`).
#[inline]
pub const fn validate_buffer_frames(frames: usize) -> Result<usize, LowLatencyError> {
    if frames >= BUFFER_FRAMES_64
        && frames <= BUFFER_FRAMES_MAX
        && (frames & (frames - 1)) == 0
    {
        Ok(frames)
    } else {
        Err(LowLatencyError::InvalidBufferFrames)
    }
}

/// Pure caller-authorization and boundary check before entering 64-frame mode.
pub const fn authorize_low_latency_session(
    caller_pd: u32,
    studio_pd: u32,
    is_focused: bool,
    frames: usize,
    sample_rate_hz: u32,
) -> Result<LowLatencyConfig, LowLatencyError> {
    if caller_pd == 0 || studio_pd == 0 || caller_pd != studio_pd {
        return Err(LowLatencyError::UnauthorizedCaller);
    }
    if frames == BUFFER_FRAMES_64 && !is_focused {
        return Err(LowLatencyError::NotFocused);
    }
    if sample_rate_hz < 8_000 || sample_rate_hz > 192_000 {
        return Err(LowLatencyError::InvalidSampleRate);
    }
    let valid_frames = match validate_buffer_frames(frames) {
        Ok(f) => f,
        Err(e) => return Err(e),
    };
    let budget = (valid_frames as u64 * 1000) / (sample_rate_hz as u64);
    Ok(LowLatencyConfig {
        buffer_frames: valid_frames,
        sample_rate_hz,
        budget_ticks: if budget == 0 { 1 } else { budget },
    })
}

/// Cumulative deterministic xrun, glitch, and deadline telemetry for low-latency playback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowLatencyMetrics {
    pub blocks_processed: u64,
    pub frames_processed: u64,
    pub underruns: u64,
    pub overruns: u64,
    pub glitches: u64,
    pub deadline_misses: u64,
    pub max_render_ticks: u64,
    pub max_step_delta: i32,
    prev_tail: Frame,
    has_prev: bool,
}

impl LowLatencyMetrics {
    pub const fn new() -> Self {
        Self {
            blocks_processed: 0,
            frames_processed: 0,
            underruns: 0,
            overruns: 0,
            glitches: 0,
            deadline_misses: 0,
            max_render_ticks: 0,
            max_step_delta: 0,
            prev_tail: [0, 0],
            has_prev: false,
        }
    }

    pub fn record_block(
        &mut self,
        pcm: &[Frame],
        overrun: bool,
        render_ticks: u64,
        budget_ticks: u64,
    ) {
        self.blocks_processed = self.blocks_processed.saturating_add(1);
        self.frames_processed = self.frames_processed.saturating_add(pcm.len() as u64);
        if render_ticks > self.max_render_ticks {
            self.max_render_ticks = render_ticks;
        }
        if render_ticks > budget_ticks {
            self.deadline_misses = self.deadline_misses.saturating_add(1);
        }
        if overrun {
            self.overruns = self.overruns.saturating_add(1);
        }
        let mut prev = self.prev_tail;
        let mut check = self.has_prev;
        let mut glitched = false;
        for &f in pcm {
            if check {
                let dl = (f[0] as i32 - prev[0] as i32).abs();
                let dr = (f[1] as i32 - prev[1] as i32).abs();
                let d = if dl > dr { dl } else { dr };
                if d > self.max_step_delta {
                    self.max_step_delta = d;
                }
                if d > GLITCH_STEP_THRESHOLD {
                    glitched = true;
                }
            }
            prev = f;
            check = true;
        }
        if let Some(&last) = pcm.last() {
            self.prev_tail = last;
            self.has_prev = true;
        }
        if glitched {
            self.glitches = self.glitches.saturating_add(1);
        }
    }

    pub fn record_underrun(&mut self, count: u64) {
        self.underruns = self.underruns.saturating_add(count);
    }

    pub fn record_overrun(&mut self, count: u64) {
        self.overruns = self.overruns.saturating_add(count);
    }

    #[inline]
    pub const fn is_glitch_free(&self) -> bool {
        self.underruns == 0 && self.overruns == 0 && self.glitches == 0 && self.deadline_misses == 0
    }
}

/// Deterministic zero-alloc-on-process 64-frame DSP engine wrapping [`AudioGraph`].
pub struct LowLatencyEngine {
    config: LowLatencyConfig,
    graph: AudioGraph,
    input_node: NodeId,
    fx_node: NodeId,
    master_node: NodeId,
    fx_delay_buf: alloc::vec::Vec<StereoSample>,
    fx_delay_pos: usize,
    scratch_in: [StereoSample; BUFFER_FRAMES_64],
    metrics: LowLatencyMetrics,
    pdc_latency: usize,
}

impl LowLatencyEngine {
    /// Build and pre-compile a 64-frame low-latency routing graph (`input -> master`).
    /// `extra_fx_latency_samples` inserts a real pre-allocated delay line on the FX branch
    /// so the parallel dry path's automatic PDC compensation stays phase-coherent.
    pub fn new(config: LowLatencyConfig, extra_fx_latency_samples: usize) -> Result<Self, GraphError> {
        let mut graph = AudioGraph::new();
        // Unity-gain master pass-through so toggling 64f <-> standard (1024f)
        // never introduces a loudness step from soft-clipping.
        graph.set_soft_clip_master(false);
        let input_node = graph.add_node(0);
        let fx_node = graph.add_node(extra_fx_latency_samples);
        let master_node = graph.add_node(0);
        graph.connect(input_node, fx_node, 1.0)?;
        graph.connect(fx_node, master_node, 0.5)?;
        graph.connect(input_node, master_node, 0.5)?;
        graph.set_master(master_node)?;
        let plan = graph.compile(BUFFER_FRAMES_64)?;
        let pdc_latency = plan.total_graph_latency;
        Ok(Self {
            config,
            graph,
            input_node,
            fx_node,
            master_node,
            fx_delay_buf: alloc::vec![[0.0, 0.0]; extra_fx_latency_samples],
            fx_delay_pos: 0,
            scratch_in: [[0.0, 0.0]; BUFFER_FRAMES_64],
            metrics: LowLatencyMetrics::new(),
            pdc_latency,
        })
    }

    #[inline]
    pub const fn config(&self) -> LowLatencyConfig {
        self.config
    }

    #[inline]
    pub const fn metrics(&self) -> LowLatencyMetrics {
        self.metrics
    }

    #[inline]
    pub const fn pdc_latency_samples(&self) -> usize {
        self.pdc_latency
    }

    #[inline]
    pub const fn master_node(&self) -> NodeId {
        self.master_node
    }

    pub fn set_enabled_64(&mut self, on: bool) {
        self.config.buffer_frames = if on {
            BUFFER_FRAMES_64
        } else {
            BUFFER_FRAMES_STANDARD
        };
        self.config.budget_ticks = if on { QUANTUM_BUDGET_MS_64 } else { 10 };
    }

    pub fn reset_metrics(&mut self) {
        self.metrics = LowLatencyMetrics::new();
    }

    /// Run one deterministic zero-alloc 64-frame DSP pass through the compiled [`AudioGraph`],
    /// converting back to linearly clamped S16 stereo PCM (unity gain, matching standard
    /// playback without soft-clip attenuation).
    pub fn process_64_dsp(
        &mut self,
        input_pcm: &[Frame; BUFFER_FRAMES_64],
        out_pcm: &mut [Frame; BUFFER_FRAMES_64],
    ) -> Result<(), GraphError> {
        for (dst, &[l, r]) in self.scratch_in.iter_mut().zip(input_pcm.iter()) {
            *dst = [l as f32 / 32_768.0, r as f32 / 32_768.0];
        }
        let inputs = [(self.input_node, &self.scratch_in[..])];
        let fx_id = self.fx_node;
        let delay_buf = &mut self.fx_delay_buf;
        let delay_pos = &mut self.fx_delay_pos;
        let master = self.graph.process_block(&inputs, BUFFER_FRAMES_64, |id, buf| {
            if id == fx_id && !delay_buf.is_empty() {
                let len = delay_buf.len();
                for s in buf.iter_mut() {
                    let out = delay_buf[*delay_pos];
                    delay_buf[*delay_pos] = *s;
                    *delay_pos += 1;
                    if *delay_pos == len {
                        *delay_pos = 0;
                    }
                    *s = out;
                }
            }
        })?;
        for (dst, &sample) in out_pcm.iter_mut().zip(master.iter()) {
            *dst = [
                (sample[0] * 32_768.0).clamp(-32_768.0, 32_767.0) as i16,
                (sample[1] * 32_768.0).clamp(-32_768.0, 32_767.0) as i16,
            ];
        }
        Ok(())
    }

    /// Run one deterministic zero-alloc 64-frame DSP pass through the compiled [`AudioGraph`],
    /// converting back to linearly clamped S16 stereo PCM and recording xrun/glitch counters.
    pub fn process_64(
        &mut self,
        input_pcm: &[Frame; BUFFER_FRAMES_64],
        out_pcm: &mut [Frame; BUFFER_FRAMES_64],
        ring_room_before: usize,
        render_ticks: u64,
    ) -> Result<LowLatencyMetrics, GraphError> {
        self.process_64_dsp(input_pcm, out_pcm)?;
        let overrun = ring_room_before < BUFFER_FRAMES_64;
        self.metrics
            .record_block(out_pcm, overrun, render_ticks, self.config.budget_ticks);
        Ok(self.metrics)
    }

    /// Record an observed consumer underrun directly from the playback clock.
    pub fn record_underrun(&mut self, count: u64) {
        self.metrics.record_underrun(count);
    }

    /// Record an observed block directly from Moan's live playback ring loop.
    ///
    /// Overrun (producer had insufficient ring room before writing) and underrun
    /// (playback cursor caught up to the write cursor while streaming) are tracked
    /// strictly separately so one condition is never double-counted as both.
    pub fn observe_live_block(
        &mut self,
        pcm: &[Frame],
        ring_room_before: usize,
        ring_underrun: bool,
        render_ticks: u64,
    ) -> LowLatencyMetrics {
        if ring_underrun {
            self.metrics.record_underrun(1);
        }
        let overrun = ring_room_before < pcm.len();
        self.metrics
            .record_block(pcm, overrun, render_ticks, self.config.budget_ticks);
        self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authorize_and_boundary_checks_reject_invalid_callers_and_sizes() {
        assert_eq!(
            authorize_low_latency_session(0, 10, true, 64, 48_000),
            Err(LowLatencyError::UnauthorizedCaller)
        );
        assert_eq!(
            authorize_low_latency_session(11, 10, true, 64, 48_000),
            Err(LowLatencyError::UnauthorizedCaller)
        );
        assert_eq!(
            authorize_low_latency_session(10, 10, false, 64, 48_000),
            Err(LowLatencyError::NotFocused)
        );
        assert_eq!(
            authorize_low_latency_session(10, 10, true, 32, 48_000),
            Err(LowLatencyError::InvalidBufferFrames)
        );
        assert_eq!(
            authorize_low_latency_session(10, 10, true, 96, 48_000),
            Err(LowLatencyError::InvalidBufferFrames)
        );
        assert_eq!(
            authorize_low_latency_session(10, 10, true, 4096, 48_000),
            Err(LowLatencyError::InvalidBufferFrames)
        );
        assert_eq!(
            authorize_low_latency_session(10, 10, true, 64, 4_000),
            Err(LowLatencyError::InvalidSampleRate)
        );
        let cfg = authorize_low_latency_session(10, 10, true, 64, 48_000).unwrap();
        assert!(cfg.is_low_latency_64());
        assert_eq!(cfg.budget_ticks, 1);
        let std_cfg = authorize_low_latency_session(10, 10, false, 512, 48_000).unwrap();
        assert!(!std_cfg.is_low_latency_64());
    }

    #[test]
    fn engine_processes_deterministic_64_frame_blocks_with_pdc_and_xrun_tracking() {
        let cfg = authorize_low_latency_session(7, 7, true, 64, 48_000).unwrap();
        let mut engine = LowLatencyEngine::new(cfg, 16).unwrap();
        assert_eq!(engine.pdc_latency_samples(), 16);

        let mut out = [[0i16; 2]; BUFFER_FRAMES_64];
        let mut all_out = alloc::vec::Vec::new();
        // Feed 128 consecutive 64-frame blocks (8192 frames = 170.7 ms) of smooth triangle wave.
        for blk in 0..128usize {
            let mut input = [[0i16; 2]; BUFFER_FRAMES_64];
            for (i, dst) in input.iter_mut().enumerate() {
                let phase = ((blk * BUFFER_FRAMES_64 + i) % 128) as i32;
                let s = if phase < 64 { phase - 32 } else { 96 - phase } * 300;
                *dst = [s as i16, -s as i16];
            }
            let m = engine.process_64(&input, &mut out, 256, 1).unwrap();
            assert!(m.is_glitch_free(), "unexpected glitch/xrun in block {blk}: {m:?}");
            all_out.extend_from_slice(&out);
        }
        assert_eq!(engine.metrics().blocks_processed, 128);
        assert_eq!(engine.metrics().frames_processed, 128 * 64);
        assert!(all_out[100][0].abs() > 1_000, "expected real audio output after PDC");

        // Trigger overrun + deadline miss + glitch jump -> all counters increment.
        let mut spike = [[30_000i16, -30_000i16]; BUFFER_FRAMES_64];
        spike[32] = [-30_000, 30_000];
        let m = engine.process_64(&spike, &mut out, 32, 3).unwrap();
        assert_eq!(m.overruns, 1);
        assert_eq!(m.underruns, 0);
        assert_eq!(m.deadline_misses, 1);
        assert_eq!(m.glitches, 1);
        assert!(!m.is_glitch_free());
    }

    #[test]
    fn observe_live_block_separates_overrun_and_underrun() {
        let cfg = authorize_low_latency_session(7, 7, true, 64, 48_000).unwrap();
        let mut engine = LowLatencyEngine::new(cfg, 0).unwrap();
        let silent = [[0i16; 2]; BUFFER_FRAMES_64];

        // Steady playback: neither overrun nor underrun.
        let m = engine.observe_live_block(&silent, 64, false, 1);
        assert_eq!((m.overruns, m.underruns), (0, 0));

        // Insufficient room before write -> overrun ONLY (not double-counted as underrun).
        let m = engine.observe_live_block(&silent, 32, false, 1);
        assert_eq!((m.overruns, m.underruns), (1, 0));

        // Consumer drained ring dry with ample write room -> underrun ONLY.
        let m = engine.observe_live_block(&silent, 512, true, 1);
        assert_eq!((m.overruns, m.underruns), (1, 1));
    }

    #[test]
    fn process_64_is_unity_passthrough_matching_standard_1024f() {
        let cfg = authorize_low_latency_session(7, 7, true, 64, 48_000).unwrap();
        let mut engine = LowLatencyEngine::new(cfg, 0).unwrap();
        let mut input = [[0i16; 2]; BUFFER_FRAMES_64];
        // Exercise 0 dBFS, -6 dBFS, -12 dBFS, negative full-scale, and zero.
        let probe: [i16; 8] = [32_767, -32_768, 16_384, -16_384, 8_192, -8_192, 1_000, 0];
        for (i, dst) in input.iter_mut().enumerate() {
            let l = probe[i % probe.len()];
            let r = probe[(i + 3) % probe.len()];
            *dst = [l, r];
        }
        let mut out = [[0i16; 2]; BUFFER_FRAMES_64];
        engine.process_64_dsp(&input, &mut out).unwrap();
        assert_eq!(
            out, input,
            "64f low-latency pass-through must be unity gain matching standard 1024f playback"
        );
    }
}
