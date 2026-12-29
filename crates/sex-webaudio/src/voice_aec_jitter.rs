// SPDX-License-Identifier: GPL-3.0-only
//! Real-time voice DSP pipeline for WebRTC voice calls.
//!
//! `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero-dependency (aside from
//! `libm` float math) implementations of:
//! - **Adaptive Opus Jitter Buffer** ([`AdaptiveJitterBuffer`]): out-of-order RTP
//!   reassembly with 16-bit sequence wrap-around, RFC 3550 inter-arrival jitter
//!   estimation, dynamic target playout delay adaptation in
//!   `[min_delay_ms, max_delay_ms]`, late-packet discarding, and pitch-preserving
//!   fade-out Packet Loss Concealment (PLC).
//! - **NLMS Acoustic Echo Canceller** ([`NlmsEchoCanceller`]): normalized
//!   least-mean-squares adaptive FIR filter with double-talk step-size
//!   attenuation and ERLE tracking.
//! - **Noise Suppressor & Energy/ZCR VAD** ([`NoiseSuppressor`],
//!   [`VoiceActivityDetector`]): adaptive noise-floor tracking, smooth
//!   Wiener-style gain attenuation with per-sample ramp interpolation, and
//!   energy + zero-crossing-rate speech detection with hangover frames.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

const EPSILON: f32 = 1e-12;

/// Sanitizes an audio sample: replaces NaN / ±Inf with `0.0` and clamps to
/// `[-1.0, 1.0]` to prevent downstream filter divergence or digital explosions.
#[inline]
pub fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Sanitizes an audio sample for internal DSP signals that may have headroom
/// beyond `[-1.0, 1.0]` (replaces non-finite values with `0.0` and clamps to
/// `[-4.0, 4.0]`).
#[inline]
fn sanitize_headroom(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-4.0, 4.0)
    } else {
        0.0
    }
}

/// Computes the RMS amplitude of a slice of samples, treating non-finite
/// samples as `0.0`.
#[inline]
pub fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = sanitize_headroom(s) as f64;
        sum_sq += v * v;
    }
    libm::sqrtf((sum_sq / samples.len() as f64) as f32)
}

/// Computes the normalized zero-crossing rate in `[0.0, 1.0]` for a frame.
#[inline]
pub fn frame_zcr(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    let mut prev = sanitize_headroom(samples[0]);
    for &s in &samples[1..] {
        let cur = sanitize_headroom(s);
        if (prev >= 0.0 && cur < 0.0) || (prev < 0.0 && cur >= 0.0) {
            crossings += 1;
        }
        prev = cur;
    }
    crossings as f32 / (samples.len() - 1) as f32
}

// ============================================================================
// 1. Adaptive Opus Jitter Buffer + Pitch-Preserving PLC
// ============================================================================

/// A decoded RTP audio packet queued into [`AdaptiveJitterBuffer`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioPacket {
    /// 16-bit RTP sequence number (wrap-around aware).
    pub seq: u16,
    /// 32-bit RTP media timestamp in sample units (e.g. +960 per 20 ms at 48 kHz).
    pub timestamp: u32,
    /// Local monotonic arrival time in milliseconds.
    pub arrival_ms: f64,
    /// Decoded mono PCM samples (typically 20 ms = 960 samples at 48 kHz).
    pub samples: Vec<f32>,
}

/// Outcome of pushing a packet into [`AdaptiveJitterBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    /// Packet accepted and buffered for playout.
    Accepted,
    /// Packet arrived too late (sequence already played out) and was discarded.
    LateDiscarded,
    /// Duplicate sequence number already present in the buffer.
    DuplicateDiscarded,
    /// Buffer exceeded maximum packet capacity; oldest/overflow packet dropped.
    OverflowDiscarded,
}

impl PushOutcome {
    /// Returns `true` if the packet was buffered for playout.
    #[inline]
    pub const fn is_accepted(self) -> bool {
        matches!(self, Self::Accepted)
    }
}

/// Output frame produced on each playout tick of [`AdaptiveJitterBuffer`].
#[derive(Clone, Debug, PartialEq)]
pub enum PlayoutFrame {
    /// Normal decoded audio packet played in sequence order.
    Audio(Vec<f32>),
    /// Packet-loss-concealed frame synthesized via pitch-preserving repetition
    /// and smooth fade-out.
    PlcConcealed(Vec<f32>),
    /// Comfort silence emitted during initial priming or after prolonged loss.
    Silence(Vec<f32>),
}

impl PlayoutFrame {
    /// Borrows the PCM sample slice of this playout frame.
    #[inline]
    pub fn samples(&self) -> &[f32] {
        match self {
            Self::Audio(s) | Self::PlcConcealed(s) | Self::Silence(s) => s,
        }
    }
}

/// Configuration for [`AdaptiveJitterBuffer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JitterBufferConfig {
    /// Audio sample rate in Hz (default: `48_000`).
    pub sample_rate: u32,
    /// Number of samples per frame (default: `960` = 20 ms at 48 kHz).
    pub frame_samples: usize,
    /// Minimum target playout delay in milliseconds (default: `20.0`).
    pub min_delay_ms: f32,
    /// Maximum target playout delay in milliseconds (default: `200.0`).
    pub max_delay_ms: f32,
    /// Multiplier applied to RFC 3550 jitter estimate when computing target
    /// playout delay (default: `4.0`).
    pub jitter_multiplier: f32,
    /// Maximum consecutive PLC frames before transitioning to `Silence`
    /// (default: `6`, i.e., 120 ms at 20 ms/frame).
    pub max_plc_frames: usize,
    /// Maximum number of packets retained in the reorder map (default: `64`).
    pub max_packets: usize,
}

impl Default for JitterBufferConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 20.0,
            max_delay_ms: 200.0,
            jitter_multiplier: 4.0,
            max_plc_frames: 6,
            max_packets: 64,
        }
    }
}

/// Telemetry counters for [`AdaptiveJitterBuffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitterBufferStats {
    pub packets_received: u64,
    pub packets_played: u64,
    pub late_packets_discarded: u64,
    pub duplicate_packets_discarded: u64,
    pub overflow_packets_discarded: u64,
    pub plc_frames_emitted: u64,
    pub silence_frames_emitted: u64,
}

/// Adaptive Opus / RTP jitter buffer with RFC 3550 inter-arrival jitter
/// tracking, out-of-order reassembly, late-packet discarding, and
/// pitch-preserving fade-out PLC.
pub struct AdaptiveJitterBuffer {
    config: JitterBufferConfig,
    /// Reorder map keyed by unwrapped monotonic sequence number.
    queue: BTreeMap<i64, Vec<f32>>,
    /// Unwrapped sequence number of the next expected playout frame.
    next_playout_seq: Option<i64>,
    /// Reference unwrapped sequence number from the most recently received
    /// packet (used to unwrap 16-bit RTP sequence numbers across wrap-around).
    last_rx_seq: Option<i64>,
    /// Whether initial priming has completed and playout is active.
    started: bool,
    /// RFC 3550 inter-arrival jitter estimate in milliseconds.
    jitter_ms: f64,
    /// Previous packet RTP timestamp and arrival time for RFC 3550 `D(i-1, i)`.
    prev_rtp_timestamp: Option<u32>,
    prev_arrival_ms: Option<f64>,
    /// Current adaptive target playout delay in milliseconds.
    target_delay_ms: f32,
    /// Recent played audio history (up to 2 frames) for pitch-preserving PLC.
    plc_history: Vec<f32>,
    /// Number of consecutive missing frames concealed so far.
    consecutive_plc: usize,
    /// Current PLC attenuation envelope gain (tracks smooth fade-out).
    plc_gain: f32,
    /// Last output sample emitted (used for click-free crossfading).
    last_output_sample: f32,
    /// Whether the previous playout frame was PLC or Silence (triggers smooth
    /// recovery crossfade when real audio resumes).
    last_was_concealed: bool,
    /// RTP sequence number of the last real (not concealed) frame played, for lip sync.
    last_played_seq: Option<u16>,
    stats: JitterBufferStats,
}

impl AdaptiveJitterBuffer {
    /// Creates a new [`AdaptiveJitterBuffer`] with the given configuration.
    pub fn new(mut config: JitterBufferConfig) -> Self {
        config.sample_rate = config.sample_rate.max(8_000);
        config.frame_samples = config.frame_samples.max(16);
        if !config.min_delay_ms.is_finite() || config.min_delay_ms < 0.0 {
            config.min_delay_ms = 20.0;
        }
        if !config.max_delay_ms.is_finite() || config.max_delay_ms < config.min_delay_ms {
            config.max_delay_ms = config.min_delay_ms.max(200.0);
        }
        if !config.jitter_multiplier.is_finite() || config.jitter_multiplier < 0.0 {
            config.jitter_multiplier = 4.0;
        }
        config.max_packets = config.max_packets.max(4);

        let history_len = config.frame_samples.saturating_mul(2);
        Self {
            target_delay_ms: config.min_delay_ms,
            config,
            queue: BTreeMap::new(),
            next_playout_seq: None,
            last_rx_seq: None,
            started: false,
            jitter_ms: 0.0,
            last_played_seq: None,
            prev_rtp_timestamp: None,
            prev_arrival_ms: None,
            plc_history: vec![0.0; history_len],
            consecutive_plc: 0,
            plc_gain: 1.0,
            last_output_sample: 0.0,
            last_was_concealed: false,
            stats: JitterBufferStats::default(),
        }
    }

    /// Frame duration in milliseconds derived from `frame_samples / sample_rate`.
    #[inline]
    pub fn frame_duration_ms(&self) -> f32 {
        (self.config.frame_samples as f32 * 1000.0) / self.config.sample_rate as f32
    }

    /// Current RFC 3550 inter-arrival jitter estimate in milliseconds.
    #[inline]
    pub fn jitter_ms(&self) -> f32 {
        self.jitter_ms as f32
    }

    /// Current dynamically adapted target playout delay in milliseconds,
    /// always clamped to `[min_delay_ms, max_delay_ms]`.
    #[inline]
    pub fn target_delay_ms(&self) -> f32 {
        self.target_delay_ms
    }

    /// RTP sequence number of the last real frame [`Self::pop_frame`] played.
    #[inline]
    pub fn last_played_seq(&self) -> Option<u16> {
        self.last_played_seq
    }

    /// Number of packets currently buffered awaiting playout.
    #[inline]
    pub fn buffered_packets(&self) -> usize {
        self.queue.len()
    }

    /// Returns telemetry counters.
    #[inline]
    pub fn stats(&self) -> JitterBufferStats {
        self.stats
    }

    /// Resets the jitter buffer state while keeping its configuration.
    pub fn reset(&mut self) {
        self.queue.clear();
        self.next_playout_seq = None;
        self.last_rx_seq = None;
        self.started = false;
        self.jitter_ms = 0.0;
        self.prev_rtp_timestamp = None;
        self.last_played_seq = None;
        self.prev_arrival_ms = None;
        self.target_delay_ms = self.config.min_delay_ms;
        for s in &mut self.plc_history {
            *s = 0.0;
        }
        self.consecutive_plc = 0;
        self.plc_gain = 1.0;
        self.last_output_sample = 0.0;
        self.last_was_concealed = false;
        self.stats = JitterBufferStats::default();
    }

    /// Unwraps a 16-bit RTP sequence number relative to a reference unwrapped
    /// sequence number using RFC 3550 signed 16-bit delta arithmetic.
    #[inline]
    fn unwrap_seq(seq: u16, reference: i64) -> i64 {
        let ref_u16 = (reference & 0xFFFF) as u16;
        let delta = seq.wrapping_sub(ref_u16) as i16 as i64;
        reference.wrapping_add(delta)
    }

    /// Updates RFC 3550 inter-arrival jitter `J = J + (|D| - J) / 16` and
    /// adapts `target_delay_ms` within `[min_delay_ms, max_delay_ms]`.
    fn update_jitter(&mut self, timestamp: u32, arrival_ms: f64) {
        if !arrival_ms.is_finite() {
            return;
        }
        if let (Some(prev_ts), Some(prev_arr)) = (self.prev_rtp_timestamp, self.prev_arrival_ms) {
            let rtp_delta_samples = timestamp.wrapping_sub(prev_ts) as i32 as f64;
            let rtp_delta_ms = rtp_delta_samples * 1000.0 / self.config.sample_rate as f64;
            let arrival_delta_ms = arrival_ms - prev_arr;
            let transit_diff = libm::fabs(arrival_delta_ms - rtp_delta_ms);
            if transit_diff.is_finite() {
                // Bound single-packet transit spikes so `jitter_ms` stays finite in f32
                // while remaining far above any plausible network delay (1e9 ms > 11 days).
                let bounded_diff = transit_diff.min(1.0e9);
                self.jitter_ms = (self.jitter_ms + (bounded_diff - self.jitter_ms) / 16.0).max(0.0);
                // Compute desired target delay in f64 before casting to f32 so
                // `0.0 * inf` can never produce NaN.
                let min_d = self.config.min_delay_ms as f64;
                let max_d = self.config.max_delay_ms as f64;
                let desired = (min_d + (self.config.jitter_multiplier as f64) * self.jitter_ms)
                    .clamp(min_d, max_d) as f32;
                if desired.is_finite() {
                    // Fast attack on rising jitter, gentle decay on falling jitter.
                    let alpha = if desired > self.target_delay_ms {
                        0.5
                    } else {
                        0.05
                    };
                    self.target_delay_ms = (self.target_delay_ms
                        + alpha * (desired - self.target_delay_ms))
                        .clamp(self.config.min_delay_ms, self.config.max_delay_ms);
                }
            }
        }
        self.prev_rtp_timestamp = Some(timestamp);
        self.prev_arrival_ms = Some(arrival_ms);
    }

    /// Inserts an incoming RTP audio packet into the jitter buffer.
    pub fn push(&mut self, packet: AudioPacket) -> PushOutcome {
        self.stats.packets_received += 1;

        // Once playout is active, unwrap against the later of `last_rx_seq` and
        // `next_playout_seq` so recovery after a long outage (> 32,767 frames)
        // never permanently wraps behind the playout cursor.
        let reference = if self.started {
            match (self.last_rx_seq, self.next_playout_seq) {
                (Some(r), Some(n)) => Some(r.max(n)),
                (Some(r), None) => Some(r),
                (None, Some(n)) => Some(n),
                (None, None) => None,
            }
        } else {
            self.last_rx_seq
        };
        let unwrapped = match reference {
            Some(r) => Self::unwrap_seq(packet.seq, r),
            None => packet.seq as i64,
        };

        // Validate late, duplicate, and overflow BEFORE mutating sequence state
        // so rejected packets can never poison `last_rx_seq` or `next_playout_seq`.
        if self.started && self.next_playout_seq.is_some_and(|next_seq| unwrapped < next_seq) {
            self.stats.late_packets_discarded += 1;
            return PushOutcome::LateDiscarded;
        }

        if self.queue.contains_key(&unwrapped) {
            self.stats.duplicate_packets_discarded += 1;
            return PushOutcome::DuplicateDiscarded;
        }

        if self.queue.len() >= self.config.max_packets {
            self.stats.overflow_packets_discarded += 1;
            return PushOutcome::OverflowDiscarded;
        }

        if self.last_rx_seq.is_none_or(|r| unwrapped > r) {
            self.last_rx_seq = Some(unwrapped);
        }
        match self.next_playout_seq {
            Some(next_seq) if !self.started && unwrapped < next_seq => {
                // Before playout starts, an earlier out-of-order packet becomes
                // the new starting sequence number.
                self.next_playout_seq = Some(unwrapped);
            }
            None => {
                self.next_playout_seq = Some(unwrapped);
            }
            _ => {}
        }

        // Update RFC 3550 inter-arrival jitter only for accepted, non-duplicate packets.
        self.update_jitter(packet.timestamp, packet.arrival_ms);

        // Sanitize and normalize packet length to `frame_samples`.
        let n = self.config.frame_samples;
        let mut clean = Vec::with_capacity(n);
        for i in 0..n {
            let s = packet.samples.get(i).copied().unwrap_or(0.0);
            clean.push(sanitize_sample(s));
        }

        self.queue.insert(unwrapped, clean);
        PushOutcome::Accepted
    }

    /// Pops the next playout frame for the audio output callback.
    ///
    /// - Before initial priming reaches `target_delay_ms`, emits
    ///   [`PlayoutFrame::Silence`].
    /// - When the expected sequence number is buffered, emits
    ///   [`PlayoutFrame::Audio`] (with click-free crossfade if recovering from
    ///   PLC).
    /// - When the expected sequence number is missing, emits pitch-preserving
    ///   fade-out [`PlayoutFrame::PlcConcealed`] up to `max_plc_frames`, then
    ///   [`PlayoutFrame::Silence`].
    pub fn pop_frame(&mut self) -> PlayoutFrame {
        let frame_len = self.config.frame_samples;

        if !self.started {
            let frame_ms = self.frame_duration_ms().max(1.0);
            let min_primed_packets = (libm::ceilf(self.target_delay_ms / frame_ms).max(1.0)
                as usize)
                .clamp(1, self.config.max_packets);
            if self.queue.len() < min_primed_packets {
                self.stats.silence_frames_emitted += 1;
                self.last_output_sample = 0.0;
                self.last_was_concealed = true;
                return PlayoutFrame::Silence(vec![0.0; frame_len]);
            }
            // Start playout from the lowest buffered sequence number.
            if let Some(&first_seq) = self.queue.keys().next() {
                self.next_playout_seq = Some(first_seq);
            }
            self.started = true;
        }

        let seq = match self.next_playout_seq {
            Some(s) => s,
            None => {
                self.stats.silence_frames_emitted += 1;
                return PlayoutFrame::Silence(vec![0.0; frame_len]);
            }
        };

        // Advance expected playout cursor for the next tick.
        self.next_playout_seq = Some(seq.wrapping_add(1));

        if let Some(mut samples) = self.queue.remove(&seq) {
            // Smooth recovery crossfade if the previous frame was concealed.
            if self.last_was_concealed && !samples.is_empty() {
                let fade_len = (frame_len / 10).clamp(1, 64).min(samples.len());
                let start = self.last_output_sample;
                for (i, sample) in samples.iter_mut().take(fade_len).enumerate() {
                    let t = (i + 1) as f32 / (fade_len + 1) as f32;
                    *sample = sanitize_sample(start * (1.0 - t) + *sample * t);
                }
            }
            self.push_plc_history(&samples);
            self.consecutive_plc = 0;
            self.plc_gain = 1.0;
            self.last_output_sample = samples.last().copied().unwrap_or(0.0);
            self.last_was_concealed = false;
            self.last_played_seq = Some(seq as u16);
            self.stats.packets_played += 1;
            return PlayoutFrame::Audio(samples);
        }

        // Missing packet: synthesize PLC or emit silence if beyond max_plc_frames.
        if self.consecutive_plc < self.config.max_plc_frames {
            let plc = self.synthesize_plc_frame();
            self.consecutive_plc += 1;
            self.last_output_sample = plc.last().copied().unwrap_or(0.0);
            self.last_was_concealed = true;
            self.stats.plc_frames_emitted += 1;
            PlayoutFrame::PlcConcealed(plc)
        } else {
            // Smoothly decay any residual tail to zero on transition to silence.
            let mut silence = vec![0.0; frame_len];
            if libm::fabsf(self.last_output_sample) > 1e-5 {
                let fade_len = (frame_len / 16).clamp(1, 32).min(frame_len);
                let start = self.last_output_sample;
                for (i, sample) in silence.iter_mut().take(fade_len).enumerate() {
                    let t = 1.0 - ((i + 1) as f32 / (fade_len + 1) as f32);
                    *sample = sanitize_sample(start * t);
                }
            }
            self.last_output_sample = 0.0;
            self.last_was_concealed = true;
            self.plc_gain = 0.0;
            self.stats.silence_frames_emitted += 1;
            PlayoutFrame::Silence(silence)
        }
    }

    /// Appends a played audio frame into the rolling PLC history buffer.
    fn push_plc_history(&mut self, frame: &[f32]) {
        let h_len = self.plc_history.len();
        let f_len = frame.len();
        if f_len >= h_len {
            self.plc_history.copy_from_slice(&frame[f_len - h_len..]);
        } else {
            self.plc_history.copy_within(f_len..h_len, 0);
            self.plc_history[h_len - f_len..].copy_from_slice(frame);
        }
    }

    /// Estimates the fundamental pitch period (in samples) from `plc_history`
    /// using normalized autocorrelation over human voice pitch lags.
    fn estimate_pitch_period(&self) -> usize {
        let h_len = self.plc_history.len();
        let sr = self.config.sample_rate as usize;
        // 50 Hz .. 400 Hz pitch range, clamped to fit inside available history.
        let min_lag = (sr / 400).max(8).min(h_len / 4);
        let max_lag = (sr / 50).min(h_len / 2).max(min_lag + 1);
        let window = (sr / 100).clamp(32, 240).min(h_len.saturating_sub(max_lag));
        if window < 8 {
            return min_lag.max(1);
        }

        let tail_start = h_len - window;
        let stride = if window > 120 { 2 } else { 1 };

        let tail = &self.plc_history[tail_start..tail_start + window];
        let mut best_lag = min_lag;
        let mut best_corr = -1.0f32;

        let mut lag = min_lag;
        while lag <= max_lag {
            let ref_start = tail_start - lag;
            let reference = &self.plc_history[ref_start..ref_start + window];
            let mut num = 0.0f32;
            let mut den_a = 0.0f32;
            let mut den_b = 0.0f32;
            let mut i = 0usize;
            while i < window {
                let a = tail[i];
                let b = reference[i];
                num += a * b;
                den_a += a * a;
                den_b += b * b;
                i += stride;
            }
            let denom = libm::sqrtf(den_a * den_b) + EPSILON;
            let corr = num / denom;
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
            lag += stride;
        }

        best_lag.max(1)
    }

    /// Synthesizes one pitch-preserving, fade-out concealed frame with
    /// boundary crossfading so there are never clicks or NaNs.
    fn synthesize_plc_frame(&mut self) -> Vec<f32> {
        let frame_len = self.config.frame_samples;
        let h_len = self.plc_history.len();
        let period = self.estimate_pitch_period().min(h_len);
        let cycle_start = h_len - period;

        let max_plc = self.config.max_plc_frames.max(1) as f32;
        let start_gain = self.plc_gain;
        let end_gain = (1.0 - (self.consecutive_plc + 1) as f32 / max_plc).max(0.0);
        // Slightly stronger exponential feel for natural speech decay.
        let end_gain = end_gain * end_gain;

        let mut out = Vec::with_capacity(frame_len);
        let blend_len = (frame_len / 16).clamp(1, 32).min(frame_len);
        let prev_tail = self.last_output_sample;

        for i in 0..frame_len {
            let t = i as f32 / frame_len as f32;
            let gain = start_gain + (end_gain - start_gain) * t;
            let raw = self.plc_history[cycle_start + (i % period)] * gain;
            let sample = if i < blend_len {
                let bt = (i + 1) as f32 / (blend_len + 1) as f32;
                prev_tail * (1.0 - bt) + raw * bt
            } else {
                raw
            };
            out.push(sanitize_sample(sample));
        }

        self.plc_gain = end_gain;
        out
    }
}

// ============================================================================
// 2. NLMS Acoustic Echo Canceller (with Double-Talk Step-Size Attenuation)
// ============================================================================

/// Configuration for [`NlmsEchoCanceller`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NlmsAecConfig {
    /// Number of adaptive FIR filter taps (default: `128`).
    pub filter_len: usize,
    /// Nominal NLMS step size `mu` in `(0.0, 1.0]` (default: `0.6`).
    pub step_size: f32,
    /// Regularization constant `eps` in denominator `||x||^2 + eps`
    /// (default: `1e-4`).
    pub eps: f32,
    /// Double-talk ratio threshold (`mic_rms > dtd_threshold * far_rms`
    /// triggers step-size attenuation; default: `0.95`).
    pub dtd_threshold: f32,
    /// Step-size attenuation multiplier applied during double-talk
    /// (default: `0.02`).
    pub dtd_step_attenuation: f32,
    /// Minimum far-end energy below which adaptation freezes (default: `1e-6`).
    pub min_far_energy: f32,
}

impl Default for NlmsAecConfig {
    fn default() -> Self {
        Self {
            filter_len: 128,
            step_size: 0.6,
            eps: 1e-4,
            dtd_threshold: 0.95,
            dtd_step_attenuation: 0.02,
            min_far_energy: 1e-6,
        }
    }
}

/// Interval (in samples) between exact resynchronizations of the running
/// NLMS reference-window energy `||x[n]||^2` to prevent long-term drift.
const AEC_ENERGY_RESYNC_INTERVAL: usize = 1024;

/// Contiguous slice dot product with 4-way unrolled accumulators so LLVM can
/// emit packed SIMD FMA instructions without ring-buffer wrap branches.
#[inline]
fn dot_product(weights: &[f32], x: &[f32]) -> f32 {
    let mut w_chunks = weights.chunks_exact(4);
    let mut x_chunks = x.chunks_exact(4);
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (wc, xc) in w_chunks.by_ref().zip(x_chunks.by_ref()) {
        acc0 += wc[0] * xc[0];
        acc1 += wc[1] * xc[1];
        acc2 += wc[2] * xc[2];
        acc3 += wc[3] * xc[3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for (&w, &xi) in w_chunks.remainder().iter().zip(x_chunks.remainder().iter()) {
        sum += w * xi;
    }
    sum
}

/// Contiguous slice NLMS weight update `w[i] = clamp(w[i] + scale * x[i], -4, 4)`.
#[inline]
fn update_weights(weights: &mut [f32], x: &[f32], scale: f32) {
    // Fast path: because `|w| <= 4.0` and `|xi| <= 4.0`, `w + scale * xi` is
    // guaranteed finite whenever `|scale| <= 1e30`, allowing branch-free
    // auto-vectorization.
    if scale.abs() <= 1.0e30 {
        let mut w_chunks = weights.chunks_exact_mut(4);
        let mut x_chunks = x.chunks_exact(4);
        for (wc, xc) in w_chunks.by_ref().zip(x_chunks.by_ref()) {
            wc[0] = (wc[0] + scale * xc[0]).clamp(-4.0, 4.0);
            wc[1] = (wc[1] + scale * xc[1]).clamp(-4.0, 4.0);
            wc[2] = (wc[2] + scale * xc[2]).clamp(-4.0, 4.0);
            wc[3] = (wc[3] + scale * xc[3]).clamp(-4.0, 4.0);
        }
        for (w, &xi) in w_chunks
            .into_remainder()
            .iter_mut()
            .zip(x_chunks.remainder().iter())
        {
            *w = (*w + scale * xi).clamp(-4.0, 4.0);
        }
    } else {
        for (w, &xi) in weights.iter_mut().zip(x.iter()) {
            let updated = *w + scale * xi;
            *w = if updated.is_finite() {
                updated.clamp(-4.0, 4.0)
            } else {
                0.0
            };
        }
    }
}

/// Normalized Least-Mean-Squares (NLMS) Acoustic Echo Canceller with
/// double-talk step-size attenuation.
///
/// Implements the standard NLMS update:
/// - `y[n] = w^T x[n]`
/// - `e[n] = mic[n] - y[n]`
/// - `w <- w + (mu_eff / (||x[n]||^2 + eps)) * e[n] * x[n]`
pub struct NlmsEchoCanceller {
    config: NlmsAecConfig,
    /// Precomputed `dtd_threshold^2` for sqrt-free double-talk detection.
    dtd_threshold_sq: f32,
    weights: Vec<f32>,
    /// Mirrored contiguous delay line of length `2 * filter_len`.
    /// `&ref_ring[head..head + filter_len]` always holds `[x[n], ..., x[n-L+1]]`
    /// contiguously with zero wrap-around branches.
    ref_ring: Vec<f32>,
    head: usize,
    /// Running reference window energy `||x[n]||^2` in `f64` with periodic resync.
    ref_energy: f64,
    energy_resync_countdown: usize,
    far_power: f32,
    mic_power: f32,
    err_power: f32,
    double_talk_active: bool,
    dtd_hold_samples: usize,
}

impl NlmsEchoCanceller {
    /// Creates a new NLMS echo canceller with `filter_len` taps and nominal
    /// step size `step_size`.
    pub fn new(filter_len: usize, step_size: f32) -> Self {
        Self::with_config(NlmsAecConfig {
            filter_len,
            step_size,
            ..NlmsAecConfig::default()
        })
    }

    /// Creates a new NLMS echo canceller from an explicit [`NlmsAecConfig`].
    pub fn with_config(mut config: NlmsAecConfig) -> Self {
        config.filter_len = config.filter_len.max(1);
        if !config.step_size.is_finite() {
            config.step_size = 0.5;
        }
        config.step_size = config.step_size.clamp(0.01, 1.0);
        if !config.eps.is_finite() || config.eps <= 0.0 {
            config.eps = 1e-4;
        }
        if !config.dtd_threshold.is_finite() || config.dtd_threshold <= 0.0 {
            config.dtd_threshold = 0.95;
        }
        if !config.dtd_step_attenuation.is_finite() {
            config.dtd_step_attenuation = 0.02;
        }
        config.dtd_step_attenuation = config.dtd_step_attenuation.clamp(0.0, 1.0);
        if !config.min_far_energy.is_finite() || config.min_far_energy < 0.0 {
            config.min_far_energy = 1e-6;
        }

        let len = config.filter_len;
        let dtd_threshold_sq = config.dtd_threshold * config.dtd_threshold;
        Self {
            config,
            dtd_threshold_sq,
            weights: vec![0.0; len],
            ref_ring: vec![0.0; len.saturating_mul(2)],
            head: 0,
            ref_energy: 0.0,
            energy_resync_countdown: AEC_ENERGY_RESYNC_INTERVAL,
            far_power: 0.0,
            mic_power: 0.0,
            err_power: 0.0,
            double_talk_active: false,
            dtd_hold_samples: 0,
        }
    }

    /// Recomputes `ref_energy` exactly from the active delay-line window.
    #[inline]
    fn resync_ref_energy(&mut self) {
        let len = self.weights.len();
        let x_slice = &self.ref_ring[self.head..self.head + len];
        let mut sum = 0.0f64;
        for &x in x_slice {
            let xd = x as f64;
            sum += xd * xd;
        }
        self.ref_energy = sum;
        self.energy_resync_countdown = AEC_ENERGY_RESYNC_INTERVAL;
    }

    /// Processes a single pair of `(far_end, mic)` samples and returns the
    /// echo-cancelled error signal `e[n] = mic[n] - y[n]`.
    pub fn process_sample(&mut self, far_end: f32, mic: f32) -> f32 {
        let x0 = sanitize_headroom(far_end);
        let d = sanitize_headroom(mic);

        let len = self.weights.len();
        let new_head = if self.head == 0 { len - 1 } else { self.head - 1 };
        let evicted = self.ref_ring[new_head];
        self.ref_ring[new_head] = x0;
        self.ref_ring[new_head + len] = x0;
        self.head = new_head;

        // O(1) running energy recurrence with periodic exact resync.
        let x0_d = x0 as f64;
        let ev_d = evicted as f64;
        self.ref_energy += x0_d * x0_d - ev_d * ev_d;
        self.energy_resync_countdown = self.energy_resync_countdown.saturating_sub(1);
        if self.energy_resync_countdown == 0 || self.ref_energy < 0.0 || !self.ref_energy.is_finite()
        {
            self.resync_ref_energy();
        }
        let x_energy = self.ref_energy as f32;

        // Compute FIR echo estimate y = w^T x over the contiguous mirrored slice.
        let x_slice = &self.ref_ring[self.head..self.head + len];
        let y = dot_product(&self.weights, x_slice);
        let e = sanitize_headroom(d - y);

        // Update smoothed power envelopes for double-talk detection & ERLE.
        const PWR_ALPHA: f32 = 0.02;
        self.far_power += PWR_ALPHA * (x0 * x0 - self.far_power);
        self.mic_power += PWR_ALPHA * (d * d - self.mic_power);
        self.err_power += PWR_ALPHA * (e * e - self.err_power);
        if self.far_power < 1e-24 {
            self.far_power = 0.0;
        }
        if self.mic_power < 1e-24 {
            self.mic_power = 0.0;
        }
        if self.err_power < 1e-24 {
            self.err_power = 0.0;
        }

        // Geigel-style energy-ratio double-talk detector with short hold.
        // Comparing squared powers is algebraically identical to
        // `sqrt(mic_power + EPS) > dtd_threshold * sqrt(far_power + EPS)`
        // without calling `sqrtf` twice per sample.
        if self.far_power > self.config.min_far_energy
            && (self.mic_power + EPSILON) > self.dtd_threshold_sq * (self.far_power + EPSILON)
        {
            self.double_talk_active = true;
            self.dtd_hold_samples = len;
        } else if self.dtd_hold_samples > 0 {
            self.dtd_hold_samples -= 1;
            if self.dtd_hold_samples == 0 {
                self.double_talk_active = false;
            }
        } else {
            self.double_talk_active = false;
        }

        // Adapt FIR weights only when far-end energy is meaningful.
        if x_energy > self.config.min_far_energy {
            let mu_eff = if self.double_talk_active {
                self.config.step_size * self.config.dtd_step_attenuation
            } else {
                self.config.step_size
            };
            let scale = (mu_eff * e) / (x_energy + self.config.eps);
            if scale.is_finite() {
                update_weights(&mut self.weights, x_slice, scale);
            }
        }

        e
    }

    /// Processes a block of `(far_end, mic)` frames into `out`.
    pub fn process_frame(&mut self, far_end: &[f32], mic: &[f32], out: &mut [f32]) {
        let n = far_end.len().min(mic.len()).min(out.len());
        for ((&f, &m), o) in far_end[..n].iter().zip(&mic[..n]).zip(&mut out[..n]) {
            *o = self.process_sample(f, m);
        }
    }

    /// Returns `true` if the double-talk detector is currently attenuating the
    /// adaptation step size.
    #[inline]
    pub fn is_double_talk(&self) -> bool {
        self.double_talk_active
    }

    /// Current Echo Return Loss Enhancement (ERLE) in dB:
    /// `10 * log10(mic_power / err_power)`.
    #[inline]
    pub fn erle_db(&self) -> f32 {
        let ratio = (self.mic_power + EPSILON) / (self.err_power + EPSILON);
        10.0 * libm::log10f(ratio)
    }

    /// Borrows the current adaptive FIR filter weights.
    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Resets filter weights and power estimators to zero.
    pub fn reset(&mut self) {
        for w in &mut self.weights {
            *w = 0.0;
        }
        for x in &mut self.ref_ring {
            *x = 0.0;
        }
        self.head = 0;
        self.ref_energy = 0.0;
        self.energy_resync_countdown = AEC_ENERGY_RESYNC_INTERVAL;
        self.far_power = 0.0;
        self.mic_power = 0.0;
        self.err_power = 0.0;
        self.double_talk_active = false;
        self.dtd_hold_samples = 0;
    }
}

// ============================================================================
// 3. Energy / ZCR Voice Activity Detector & Wiener-Style Noise Suppressor
// ============================================================================

/// Classification returned by [`VoiceActivityDetector`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadDecision {
    /// Active speech detected (including hangover tail frames).
    Speech,
    /// Background noise or silence.
    Silence,
}

/// Configuration for [`VoiceActivityDetector`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadConfig {
    /// Absolute minimum RMS threshold for speech (default: `0.015`).
    pub energy_threshold: f32,
    /// Required ratio `frame_rms / noise_floor_rms` to trigger speech
    /// (default: `2.5`).
    pub snr_threshold: f32,
    /// Maximum zero-crossing rate for moderate-SNR voiced speech
    /// (default: `0.42`). High-SNR frames (> `2 * snr_threshold`) bypass this
    /// cap so unvoiced fricatives are not dropped.
    pub max_speech_zcr: f32,
    /// Number of hangover frames to keep reporting [`VadDecision::Speech`]
    /// after energy drops below threshold (default: `8`).
    pub hangover_frames: usize,
    /// Initial noise-floor RMS estimate (default: `0.005`).
    pub initial_noise_floor: f32,
    /// Smoothing factor for updating noise-floor RMS during silence
    /// (default: `0.1`).
    pub noise_floor_alpha: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.015,
            snr_threshold: 2.5,
            max_speech_zcr: 0.42,
            hangover_frames: 8,
            initial_noise_floor: 0.005,
            noise_floor_alpha: 0.1,
        }
    }
}

/// Energy + Zero-Crossing-Rate Voice Activity Detector with hangover frames
/// to prevent clipping word endings.
pub struct VoiceActivityDetector {
    config: VadConfig,
    noise_floor_rms: f32,
    hangover_remaining: usize,
    last_rms: f32,
    last_zcr: f32,
}

impl Default for VoiceActivityDetector {
    fn default() -> Self {
        Self::new(VadConfig::default())
    }
}

impl VoiceActivityDetector {
    /// Creates a new [`VoiceActivityDetector`] with the given configuration.
    pub fn new(mut config: VadConfig) -> Self {
        if !config.energy_threshold.is_finite() || config.energy_threshold < 0.0 {
            config.energy_threshold = 0.015;
        }
        if !config.snr_threshold.is_finite() || config.snr_threshold < 1.0 {
            config.snr_threshold = 2.5;
        }
        if !config.max_speech_zcr.is_finite() {
            config.max_speech_zcr = 0.42;
        }
        config.max_speech_zcr = config.max_speech_zcr.clamp(0.05, 1.0);
        if !config.initial_noise_floor.is_finite() || config.initial_noise_floor < 1e-6 {
            config.initial_noise_floor = 0.005;
        }
        config.initial_noise_floor = config.initial_noise_floor.min(1.0e6);
        if !config.noise_floor_alpha.is_finite() {
            config.noise_floor_alpha = 0.1;
        }
        config.noise_floor_alpha = config.noise_floor_alpha.clamp(0.005, 0.5);

        Self {
            noise_floor_rms: config.initial_noise_floor,
            config,
            hangover_remaining: 0,
            last_rms: 0.0,
            last_zcr: 0.0,
        }
    }

    /// Classifies an audio frame as [`VadDecision::Speech`] or
    /// [`VadDecision::Silence`], updating the adaptive noise floor and hangover
    /// counter.
    pub fn process_frame(&mut self, frame: &[f32]) -> VadDecision {
        let rms = frame_rms(frame);
        let zcr = frame_zcr(frame);
        self.last_rms = rms;
        self.last_zcr = zcr;

        let adaptive_threshold =
            (self.noise_floor_rms * self.config.snr_threshold).max(self.config.energy_threshold);
        let high_snr_threshold =
            (self.noise_floor_rms * (self.config.snr_threshold * 2.0)).max(self.config.energy_threshold * 2.0);

        let is_active_speech = (rms >= adaptive_threshold && zcr <= self.config.max_speech_zcr)
            || rms >= high_snr_threshold;

        if is_active_speech {
            self.hangover_remaining = self.config.hangover_frames;
            return VadDecision::Speech;
        }

        if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
            return VadDecision::Speech;
        }

        // Update noise floor envelope during confirmed silence.
        let alpha = self.config.noise_floor_alpha;
        self.noise_floor_rms =
            (self.noise_floor_rms + alpha * (rms - self.noise_floor_rms)).max(1e-6);

        VadDecision::Silence
    }

    /// Current estimated background noise-floor RMS.
    #[inline]
    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    /// RMS of the most recently processed frame.
    #[inline]
    pub fn last_frame_rms(&self) -> f32 {
        self.last_rms
    }

    /// Zero-crossing rate of the most recently processed frame.
    #[inline]
    pub fn last_frame_zcr(&self) -> f32 {
        self.last_zcr
    }

    /// Remaining hangover frames before transitioning back to silence.
    #[inline]
    pub fn hangover_remaining(&self) -> usize {
        self.hangover_remaining
    }

    /// Resets the VAD state to its initial configuration.
    pub fn reset(&mut self) {
        self.noise_floor_rms = self.config.initial_noise_floor;
        self.hangover_remaining = 0;
        self.last_rms = 0.0;
        self.last_zcr = 0.0;
    }
}

/// Configuration for [`NoiseSuppressor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseSuppressorConfig {
    /// Minimum Wiener gain floor in `(0.0, 1.0]` applied during pure noise
    /// (default: `0.05`, ≈ −26 dB).
    pub min_gain: f32,
    /// Noise power over-subtraction factor (default: `1.2`).
    pub over_subtraction: f32,
    /// Fast attack smoothing coefficient when gain increases (default: `0.6`).
    pub attack_alpha: f32,
    /// Release smoothing coefficient when gain decreases (default: `0.25`).
    pub release_alpha: f32,
    /// Noise-floor RMS envelope smoothing during silence (default: `0.15`).
    pub noise_alpha: f32,
    /// Initial noise-floor RMS estimate (default: `0.005`).
    pub initial_noise_floor: f32,
    /// Ratio `frame_rms / noise_floor_rms` below which a frame is treated as
    /// silence for noise-floor tracking when no external VAD decision is given
    /// (default: `2.0`).
    pub silence_snr_threshold: f32,
}

impl Default for NoiseSuppressorConfig {
    fn default() -> Self {
        Self {
            min_gain: 0.05,
            over_subtraction: 1.2,
            attack_alpha: 0.6,
            release_alpha: 0.25,
            noise_alpha: 0.15,
            initial_noise_floor: 0.005,
            silence_snr_threshold: 2.0,
        }
    }
}

/// Single-channel Wiener-style noise suppressor with adaptive noise-floor RMS
/// tracking and click-free per-sample gain interpolation.
pub struct NoiseSuppressor {
    config: NoiseSuppressorConfig,
    noise_floor_rms: f32,
    current_gain: f32,
}

impl Default for NoiseSuppressor {
    fn default() -> Self {
        Self::new(NoiseSuppressorConfig::default())
    }
}

impl NoiseSuppressor {
    /// Creates a new [`NoiseSuppressor`] with the given configuration.
    pub fn new(mut config: NoiseSuppressorConfig) -> Self {
        if !config.min_gain.is_finite() {
            config.min_gain = 0.05;
        }
        config.min_gain = config.min_gain.clamp(0.001, 1.0);
        if !config.over_subtraction.is_finite() || config.over_subtraction < 0.0 {
            config.over_subtraction = 1.2;
        }
        config.over_subtraction = config.over_subtraction.min(1.0e6);
        if !config.attack_alpha.is_finite() {
            config.attack_alpha = 0.6;
        }
        config.attack_alpha = config.attack_alpha.clamp(0.01, 1.0);
        if !config.release_alpha.is_finite() {
            config.release_alpha = 0.25;
        }
        config.release_alpha = config.release_alpha.clamp(0.01, 1.0);
        if !config.noise_alpha.is_finite() {
            config.noise_alpha = 0.15;
        }
        config.noise_alpha = config.noise_alpha.clamp(0.01, 0.5);
        if !config.initial_noise_floor.is_finite() || config.initial_noise_floor < 1e-6 {
            config.initial_noise_floor = 0.005;
        }
        config.initial_noise_floor = config.initial_noise_floor.min(1.0e6);
        if !config.silence_snr_threshold.is_finite() || config.silence_snr_threshold < 1.0 {
            config.silence_snr_threshold = 2.0;
        }

        Self {
            noise_floor_rms: config.initial_noise_floor,
            config,
            current_gain: 1.0,
        }
    }

    /// Suppresses background noise in `frame` in-place using an internal
    /// SNR-based silence detector, returning the target smoothed gain applied.
    pub fn process_frame(&mut self, frame: &mut [f32]) -> f32 {
        if frame.is_empty() {
            return self.current_gain;
        }
        let rms = frame_rms(frame);
        let vad = if rms <= self.noise_floor_rms * self.config.silence_snr_threshold {
            VadDecision::Silence
        } else {
            VadDecision::Speech
        };
        self.process_frame_inner(frame, rms, vad)
    }

    /// Suppresses background noise in `frame` in-place using an explicit
    /// [`VadDecision`], returning the smoothed gain applied at the end of the
    /// frame.
    pub fn process_frame_with_vad(&mut self, frame: &mut [f32], vad: VadDecision) -> f32 {
        if frame.is_empty() {
            return self.current_gain;
        }
        let rms = frame_rms(frame);
        self.process_frame_inner(frame, rms, vad)
    }

    fn process_frame_inner(&mut self, frame: &mut [f32], rms: f32, vad: VadDecision) -> f32 {

        // Update noise-floor RMS envelope during silence frames.
        if vad == VadDecision::Silence {
            let alpha = self.config.noise_alpha;
            self.noise_floor_rms =
                (self.noise_floor_rms + alpha * (rms - self.noise_floor_rms)).max(1e-6);
        } else if rms < self.noise_floor_rms {
            // Fast downward tracking if actual signal drops below estimate.
            self.noise_floor_rms = rms.max(1e-6);
        }

        let frame_power = rms * rms;
        let noise_power = self.noise_floor_rms * self.noise_floor_rms;
        let speech_power = (frame_power - self.config.over_subtraction * noise_power).max(0.0);
        let wiener_gain =
            (speech_power / (frame_power + EPSILON)).clamp(self.config.min_gain, 1.0);

        let prev_gain = self.current_gain;
        let smooth_alpha = if wiener_gain > prev_gain {
            self.config.attack_alpha
        } else {
            self.config.release_alpha
        };
        let next_gain = (prev_gain + smooth_alpha * (wiener_gain - prev_gain))
            .clamp(self.config.min_gain, 1.0);

        // Linearly interpolate gain across the frame to avoid boundary clicks.
        let len_f = frame.len() as f32;
        for (i, sample) in frame.iter_mut().enumerate() {
            let t = (i + 1) as f32 / len_f;
            let g = prev_gain + (next_gain - prev_gain) * t;
            *sample = sanitize_sample(sanitize_headroom(*sample) * g);
        }

        self.current_gain = next_gain;
        next_gain
    }

    /// Current tracked noise-floor RMS.
    #[inline]
    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    /// Current smoothed Wiener gain in `[min_gain, 1.0]`.
    #[inline]
    pub fn current_gain(&self) -> f32 {
        self.current_gain
    }

    /// Resets the noise-floor estimate and gain state.
    pub fn reset(&mut self) {
        self.noise_floor_rms = self.config.initial_noise_floor;
        self.current_gain = 1.0;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::TAU;

    /// Deterministic xorshift32 PRNG for reproducible `#![no_std]` tests.
    struct Prng(u32);
    impl Prng {
        fn new(seed: u32) -> Self {
            Self(if seed == 0 { 0xA5A5_1234 } else { seed })
        }
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            // Map to [-1.0, 1.0].
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    fn sine_frame(freq_hz: f32, sample_rate: u32, len: usize, phase_offset: usize, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = (phase_offset + i) as f32 / sample_rate as f32;
                amp * libm::sinf(TAU * freq_hz * t)
            })
            .collect()
    }

    #[test]
    fn jitter_buffer_reorders_out_of_order_packets_and_wraps_u16() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 160,
            min_delay_ms: 1.0,
            max_delay_ms: 200.0,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Push packets out-of-order across the u16 wrap boundary: 65535, 1, 0, 2.
        let seqs = [65535u16, 1, 0, 2];
        let tags = [0.1f32, 0.3, 0.2, 0.4];
        for (&seq, &tag) in seqs.iter().zip(tags.iter()) {
            let offset = seq.wrapping_sub(65535) as u32;
            let outcome = jb.push(AudioPacket {
                seq,
                timestamp: offset * 160,
                arrival_ms: offset as f64 * (160.0 * 1000.0 / 48_000.0),
                samples: vec![tag; 160],
            });
            assert_eq!(outcome, PushOutcome::Accepted);
        }

        // Expect playout strictly in order: 65535 (0.1), 0 (0.2), 1 (0.3), 2 (0.4).
        for expected in [0.1f32, 0.2, 0.3, 0.4] {
            match jb.pop_frame() {
                PlayoutFrame::Audio(samples) => {
                    assert_eq!(samples.len(), 160);
                    assert!(
                        libm::fabsf(samples[80] - expected) < 1e-5,
                        "expected {expected}, got {}",
                        samples[80]
                    );
                }
                other => panic!("expected Audio frame, got {other:?}"),
            }
        }
        assert_eq!(jb.stats().packets_played, 4);
    }

    /// Lip sync reads which packet just played (its RTP timestamp is looked up by sequence).
    #[test]
    fn jitter_buffer_names_the_last_real_packet_played() {
        let cfg = JitterBufferConfig { sample_rate: 48_000, frame_samples: 960, min_delay_ms: 20.0, max_delay_ms: 200.0, ..JitterBufferConfig::default() };
        let mut jb = AdaptiveJitterBuffer::new(cfg);
        assert_eq!(jb.last_played_seq(), None);
        // 65520..=65535 then 1..=20: sequence 0 never comes.
        let seqs: Vec<u16> = (65520u16..=65535).chain(1..=20).collect();
        for &seq in &seqs {
            let n = seq.wrapping_sub(65520) as u32;
            jb.push(AudioPacket { seq, timestamp: n * 960, arrival_ms: n as f64 * 20.0, samples: vec![0.1; 960] });
        }
        let mut played = Vec::new();
        for _ in 0..80 {
            match jb.pop_frame() {
                PlayoutFrame::Audio(_) => played.push(jb.last_played_seq().unwrap()),
                PlayoutFrame::PlcConcealed(_) => assert_eq!(jb.last_played_seq(), played.last().copied(), "concealment keeps the last real one"),
                PlayoutFrame::Silence(_) => {}
            }
        }
        assert_eq!(played, seqs, "every real packet named once, in order");
        jb.reset();
        assert_eq!(jb.last_played_seq(), None);
    }


    #[test]
    fn jitter_buffer_discards_late_and_duplicate_packets() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 480,
            min_delay_ms: 10.0,
            max_delay_ms: 200.0,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Push seq 10 and duplicate seq 10.
        assert_eq!(
            jb.push(AudioPacket {
                seq: 10,
                timestamp: 4800,
                arrival_ms: 100.0,
                samples: vec![0.5; 480],
            }),
            PushOutcome::Accepted
        );
        assert_eq!(
            jb.push(AudioPacket {
                seq: 10,
                timestamp: 4800,
                arrival_ms: 101.0,
                samples: vec![0.5; 480],
            }),
            PushOutcome::DuplicateDiscarded
        );

        // Play out seq 10 and seq 11 (missing -> PLC), advancing cursor to 12.
        assert!(matches!(jb.pop_frame(), PlayoutFrame::Audio(_)));
        assert!(matches!(jb.pop_frame(), PlayoutFrame::PlcConcealed(_)));

        // Seq 11 arrives too late -> must be discarded.
        let late = jb.push(AudioPacket {
            seq: 11,
            timestamp: 5280,
            arrival_ms: 135.0,
            samples: vec![0.25; 480],
        });
        assert_eq!(late, PushOutcome::LateDiscarded);
        assert_eq!(jb.stats().late_packets_discarded, 1);
        assert_eq!(jb.stats().duplicate_packets_discarded, 1);
    }

    #[test]
    fn jitter_buffer_plc_fades_out_smoothly_without_clicks_or_nans() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 20.0,
            max_delay_ms: 200.0,
            max_plc_frames: 4,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Seed 2 clean 200 Hz sine frames (period = 240 samples).
        for i in 0..2u16 {
            let samples = sine_frame(200.0, 48_000, 960, i as usize * 960, 0.8);
            assert_eq!(
                jb.push(AudioPacket {
                    seq: i,
                    timestamp: i as u32 * 960,
                    arrival_ms: i as f64 * 20.0,
                    samples,
                }),
                PushOutcome::Accepted
            );
        }

        // Play out both real frames.
        let f0 = jb.pop_frame();
        let f1 = jb.pop_frame();
        assert!(matches!(f0, PlayoutFrame::Audio(_)));
        assert!(matches!(f1, PlayoutFrame::Audio(_)));
        let mut prev_tail = *f1.samples().last().unwrap();

        // Next 4 frames are missing -> PLC must fade out monotonically with no NaN or click.
        let mut prev_rms = frame_rms(f1.samples());
        for step in 0..4 {
            let frame = jb.pop_frame();
            match &frame {
                PlayoutFrame::PlcConcealed(s) => {
                    assert_eq!(s.len(), 960);
                    assert!(s.iter().all(|v| v.is_finite()));
                    let jump = libm::fabsf(s[0] - prev_tail);
                    assert!(jump < 0.25, "boundary click detected at PLC step {step}: jump={jump}");
                    let rms = frame_rms(s);
                    assert!(
                        rms < prev_rms + 1e-4,
                        "PLC RMS should fade out: step {step} rms={rms}, prev={prev_rms}"
                    );
                    prev_rms = rms;
                    prev_tail = *s.last().unwrap();
                }
                other => panic!("expected PlcConcealed at step {step}, got {other:?}"),
            }
        }

        // After max_plc_frames, buffer must emit Silence.
        let silence = jb.pop_frame();
        assert!(matches!(silence, PlayoutFrame::Silence(_)));
        assert!(silence.samples().iter().all(|v| v.is_finite()));
        assert_eq!(jb.stats().plc_frames_emitted, 4);
    }

    #[test]
    fn jitter_buffer_adapts_target_delay_under_network_jitter() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 20.0,
            max_delay_ms: 160.0,
            jitter_multiplier: 4.0,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);
        assert_eq!(jb.target_delay_ms(), 20.0);

        // Simulate bursty network arrival jitter (±25 ms oscillation on 20 ms frames).
        for i in 0..40u16 {
            let jitter_offset = if i % 2 == 0 { 0.0 } else { 25.0 };
            let arrival = i as f64 * 20.0 + jitter_offset;
            jb.push(AudioPacket {
                seq: i,
                timestamp: i as u32 * 960,
                arrival_ms: arrival,
                samples: vec![0.1; 960],
            });
        }

        assert!(
            jb.jitter_ms() > 10.0,
            "RFC 3550 jitter should rise under bursty arrivals, got {}",
            jb.jitter_ms()
        );
        assert!(
            jb.target_delay_ms() > cfg.min_delay_ms + 20.0,
            "target delay should expand under jitter, got {}",
            jb.target_delay_ms()
        );
        assert!(
            jb.target_delay_ms() <= cfg.max_delay_ms,
            "target delay must never exceed max_delay_ms, got {}",
            jb.target_delay_ms()
        );
    }

    #[test]
    fn nlms_aec_achieves_over_15db_echo_reduction_on_synthetic_echo_path() {
        let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
            filter_len: 64,
            step_size: 0.6,
            eps: 1e-4,
            ..NlmsAecConfig::default()
        });

        // Synthetic room impulse response (multi-tap delayed reflections).
        let mut h = [0.0f32; 64];
        h[4] = 0.50;
        h[11] = -0.25;
        h[19] = 0.14;
        h[31] = -0.08;

        let mut rng = Prng::new(0x1337_CAFE);
        let total = 4000;
        let mut far = vec![0.0f32; total];
        for s in &mut far {
            *s = rng.next_f32() * 0.6;
        }

        let mut mic_power_tail = 0.0f32;
        let mut err_power_tail = 0.0f32;

        for n in 0..total {
            let mut echo = 0.0f32;
            for (k, &hk) in h.iter().enumerate() {
                if n >= k {
                    echo += hk * far[n - k];
                }
            }
            let e = aec.process_sample(far[n], echo);
            assert!(e.is_finite());

            // Measure steady-state ERLE over the final 1000 samples.
            if n >= total - 1000 {
                mic_power_tail += echo * echo;
                err_power_tail += e * e;
            }
        }

        let reduction_db = 10.0 * libm::log10f((mic_power_tail + 1e-12) / (err_power_tail + 1e-12));
        assert!(
            reduction_db >= 15.0,
            "expected >= 15 dB echo reduction, got {reduction_db:.2} dB"
        );
        assert!(
            aec.erle_db() >= 15.0,
            "reported ERLE should be >= 15 dB, got {:.2} dB",
            aec.erle_db()
        );
    }

    #[test]
    fn nlms_aec_double_talk_attenuates_step_size_and_preserves_near_end_speech() {
        let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
            filter_len: 32,
            step_size: 0.6,
            dtd_threshold: 0.9,
            dtd_step_attenuation: 0.01,
            ..NlmsAecConfig::default()
        });

        let mut rng = Prng::new(0xDEAD_BEEF);
        // Phase 1: converge on a single-tap echo (delay 3, gain 0.4).
        let mut far_buf = vec![0.0f32; 2500];
        for s in &mut far_buf {
            *s = rng.next_f32() * 0.4;
        }
        for n in 0..1500 {
            let echo = if n >= 3 { 0.4 * far_buf[n - 3] } else { 0.0 };
            let _ = aec.process_sample(far_buf[n], echo);
        }
        let converged_tap = aec.weights()[3];
        assert!(
            libm::fabsf(converged_tap - 0.4) < 0.05,
            "expected tap[3] ≈ 0.4 after convergence, got {converged_tap}"
        );

        // Phase 2: strong near-end speech simultaneous with far-end echo (double-talk).
        let mut saw_double_talk = false;
        let mut near_err_sq = 0.0f32;
        let mut near_ref_sq = 0.0f32;
        for n in 1500..2500 {
            let echo = 0.4 * far_buf[n - 3];
            let near_speech = 0.7 * libm::sinf(TAU * 440.0 * (n as f32 / 48_000.0));
            let out = aec.process_sample(far_buf[n], echo + near_speech);
            if aec.is_double_talk() {
                saw_double_talk = true;
            }
            let diff = out - near_speech;
            near_err_sq += diff * diff;
            near_ref_sq += near_speech * near_speech;
        }

        assert!(saw_double_talk, "DTD must trigger during strong double-talk");
        // Filter weight must remain close to true echo path (not diverged by near-end speech).
        let post_dtd_tap = aec.weights()[3];
        assert!(
            libm::fabsf(post_dtd_tap - 0.4) < 0.12,
            "filter diverged during double-talk: tap[3]={post_dtd_tap}"
        );
        // Near-end speech fidelity SNR should remain high (> 12 dB).
        let speech_snr_db = 10.0 * libm::log10f((near_ref_sq + 1e-12) / (near_err_sq + 1e-12));
        assert!(
            speech_snr_db > 12.0,
            "near-end speech distorted during double-talk: SNR={speech_snr_db:.2} dB"
        );
    }

    #[test]
    fn nan_and_inf_inputs_are_sanitized_across_all_dsp_components() {
        let poisoned = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.25,
            -0.5,
            f32::NAN,
            1e30,
            -1e30,
        ];

        // 1. Jitter buffer sanitization.
        let mut jb = AdaptiveJitterBuffer::new(JitterBufferConfig {
            frame_samples: 16,
            min_delay_ms: 0.1,
            ..JitterBufferConfig::default()
        });
        jb.push(AudioPacket {
            seq: 0,
            timestamp: 0,
            arrival_ms: f64::NAN,
            samples: poisoned.clone(),
        });
        let played = jb.pop_frame();
        assert!(played.samples().iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(jb.jitter_ms().is_finite());
        assert!(jb.target_delay_ms().is_finite());

        // 2. NLMS AEC sanitization.
        let mut aec = NlmsEchoCanceller::new(16, 0.5);
        let mut out = vec![0.0f32; poisoned.len()];
        aec.process_frame(&poisoned, &poisoned, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(aec.weights().iter().all(|w| w.is_finite()));
        assert!(aec.erle_db().is_finite());

        // 3. NoiseSuppressor & VAD sanitization.
        let mut vad = VoiceActivityDetector::default();
        let _ = vad.process_frame(&poisoned);
        assert!(vad.noise_floor_rms().is_finite());
        assert!(vad.last_frame_rms().is_finite());
        assert!(vad.last_frame_zcr().is_finite());

        let mut ns = NoiseSuppressor::default();
        let mut buf = poisoned;
        let g = ns.process_frame(&mut buf);
        assert!(g.is_finite());
        assert!(buf.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    #[test]
    fn noise_suppressor_attenuates_stationary_background_noise_and_preserves_speech() {
        let mut ns = NoiseSuppressor::new(NoiseSuppressorConfig {
            min_gain: 0.05,
            over_subtraction: 1.2,
            initial_noise_floor: 0.02,
            ..NoiseSuppressorConfig::default()
        });
        let mut rng = Prng::new(0x55AA_9911);

        // Feed 20 frames of stationary low-level background noise (amplitude ~0.03).
        let mut input_noise_rms = 0.0f32;
        let mut output_noise_rms = 0.0f32;
        for _ in 0..20 {
            let mut frame: Vec<f32> = (0..480).map(|_| rng.next_f32() * 0.03).collect();
            input_noise_rms = frame_rms(&frame);
            ns.process_frame_with_vad(&mut frame, VadDecision::Silence);
            output_noise_rms = frame_rms(&frame);
        }

        let attenuation_db =
            20.0 * libm::log10f((input_noise_rms + 1e-12) / (output_noise_rms + 1e-12));
        assert!(
            attenuation_db >= 12.0,
            "expected >= 12 dB noise-floor attenuation, got {attenuation_db:.2} dB"
        );

        // Now feed a loud speech-like tone (amplitude 0.5); gain should rapidly recover near 1.0.
        let mut speech_gain = 0.0f32;
        for k in 0..5 {
            let mut speech = sine_frame(250.0, 48_000, 480, k * 480, 0.5);
            speech_gain = ns.process_frame_with_vad(&mut speech, VadDecision::Speech);
        }
        assert!(
            speech_gain > 0.85,
            "speech frame should pass with high gain (> 0.85), got {speech_gain}"
        );
    }

    #[test]
    fn vad_detects_speech_silence_and_holds_hangover_frames() {
        let hangover = 4;
        let mut vad = VoiceActivityDetector::new(VadConfig {
            energy_threshold: 0.02,
            snr_threshold: 2.5,
            max_speech_zcr: 0.42,
            hangover_frames: hangover,
            initial_noise_floor: 0.004,
            noise_floor_alpha: 0.1,
        });

        let quiet = vec![0.001f32; 480];
        let speech = sine_frame(220.0, 48_000, 480, 0, 0.35);

        // Initial silence.
        assert_eq!(vad.process_frame(&quiet), VadDecision::Silence);
        assert_eq!(vad.hangover_remaining(), 0);

        // Speech onset.
        assert_eq!(vad.process_frame(&speech), VadDecision::Speech);
        assert_eq!(vad.hangover_remaining(), hangover);

        // Immediately after speech stops, exactly `hangover` frames remain Speech.
        for i in 0..hangover {
            assert_eq!(
                vad.process_frame(&quiet),
                VadDecision::Speech,
                "hangover frame {i} must stay Speech to avoid clipping word endings"
            );
        }
        assert_eq!(vad.hangover_remaining(), 0);

        // The next quiet frame transitions cleanly to Silence.
        assert_eq!(vad.process_frame(&quiet), VadDecision::Silence);
    }

    #[test]
    fn vad_rejects_low_snr_high_zcr_hiss_as_silence() {
        let mut vad = VoiceActivityDetector::new(VadConfig {
            energy_threshold: 0.02,
            snr_threshold: 2.5,
            max_speech_zcr: 0.42,
            hangover_frames: 2,
            initial_noise_floor: 0.015,
            noise_floor_alpha: 0.1,
        });

        // Alternating +0.04 / -0.04 signal has ZCR = 1.0 (pure Nyquist hiss) and
        // moderate SNR (~2.67x noise floor, below 2*snr_threshold = 5x).
        let hiss: Vec<f32> = (0..480)
            .map(|i| if i % 2 == 0 { 0.04 } else { -0.04 })
            .collect();
        assert!(frame_zcr(&hiss) > 0.9);
        assert_eq!(vad.process_frame(&hiss), VadDecision::Silence);
    }

    #[test]
    fn jitter_buffer_recovery_after_plc_resumes_cleanly_without_clicks() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 480,
            min_delay_ms: 10.0,
            max_delay_ms: 100.0,
            max_plc_frames: 3,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Packet 0 arrives, packet 1 is lost, packet 2 arrives.
        jb.push(AudioPacket {
            seq: 0,
            timestamp: 0,
            arrival_ms: 0.0,
            samples: sine_frame(300.0, 48_000, 480, 0, 0.7),
        });
        jb.push(AudioPacket {
            seq: 2,
            timestamp: 960,
            arrival_ms: 20.0,
            samples: sine_frame(300.0, 48_000, 480, 960, 0.7),
        });

        assert!(matches!(jb.pop_frame(), PlayoutFrame::Audio(_)));
        let plc = jb.pop_frame();
        assert!(matches!(plc, PlayoutFrame::PlcConcealed(_)));
        let plc_tail = *plc.samples().last().unwrap();

        let recovered = jb.pop_frame();
        match recovered {
            PlayoutFrame::Audio(s) => {
                assert!(s.iter().all(|v| v.is_finite()));
                let jump = libm::fabsf(s[0] - plc_tail);
                assert!(jump < 0.25, "recovery crossfade failed: jump={jump}");
            }
            other => panic!("expected recovered Audio frame, got {other:?}"),
        }
    }

    #[test]
    fn nlms_aec_running_energy_matches_exact_window_across_resyncs_and_transients() {
        let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
            filter_len: 67, // non-multiple of 4 to test remainder path
            step_size: 0.5,
            eps: 1e-4,
            ..NlmsAecConfig::default()
        });
        let mut rng = Prng::new(0xBEEF_1234);

        // Loud burst -> quiet tail -> silence -> loud again, crossing multiple resync intervals.
        for n in 0..5000usize {
            let far = if n < 1500 {
                rng.next_f32() * 3.5
            } else if n < 2500 {
                rng.next_f32() * 0.002
            } else if n < 3500 {
                0.0
            } else {
                rng.next_f32() * 0.8
            };
            let mic = far * 0.35;
            let e = aec.process_sample(far, mic);
            assert!(e.is_finite());

            // Verify mirrored delay line invariant and running energy accuracy.
            let len = aec.weights.len();
            let exact: f64 = aec.ref_ring[aec.head..aec.head + len]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum();
            let diff = libm::fabs(aec.ref_energy - exact);
            assert!(
                diff < 1e-6,
                "running energy drifted at sample {n}: running={}, exact={exact}, diff={diff}",
                aec.ref_energy
            );
            assert_eq!(
                aec.ref_ring[aec.head],
                aec.ref_ring[aec.head + len],
                "mirrored delay line invariant violated"
            );
        }
    }

    #[test]
    fn nlms_aec_handles_extreme_params_and_non_multiple_filter_lengths() {
        for filter_len in [0usize, 1, 2, 3, 4, 5, 17, 127, 128] {
            let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
                filter_len,
                step_size: f32::NAN,
                eps: f32::MIN_POSITIVE,
                dtd_threshold: 1.0e30,
                dtd_step_attenuation: -5.0,
                min_far_energy: 0.0,
            });
            assert_eq!(aec.weights().len(), filter_len.max(1));

            let inputs = [
                (0.0, 0.0),
                (1e-20, 1.0),
                (f32::NAN, f32::INFINITY),
                (f32::NEG_INFINITY, -1e38),
                (0.5, 0.25),
                (-0.5, -0.25),
            ];
            for (far, mic) in inputs {
                let e = aec.process_sample(far, mic);
                assert!(e.is_finite(), "non-finite output for filter_len={filter_len}");
            }
            assert!(aec.weights().iter().all(|w| w.is_finite() && w.abs() <= 4.0));
            assert!(aec.erle_db().is_finite());

            aec.reset();
            assert!(aec.weights().iter().all(|&w| w == 0.0));
            assert_eq!(aec.ref_energy, 0.0);
        }

        // Also exercise ultra-small dtd_threshold (squares to 0.0 in f32).
        let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
            filter_len: 16,
            step_size: 2.5,
            eps: -1.0,
            dtd_threshold: 1.0e-30,
            dtd_step_attenuation: f32::INFINITY,
            min_far_energy: f32::NAN,
        });
        for _ in 0..64 {
            let e = aec.process_sample(0.4, 0.2);
            assert!(e.is_finite());
        }
        assert!(aec.weights().iter().all(|w| w.is_finite()));
    }

    #[test]
    fn nlms_aec_processes_multi_second_48khz_audio_cleanly_and_converges() {
        // 3 seconds at 48 kHz processed in 20 ms (960-sample) frames.
        const SAMPLE_RATE: usize = 48_000;
        const SECONDS: usize = 3;
        const TOTAL_SAMPLES: usize = SAMPLE_RATE * SECONDS;
        const FRAME_LEN: usize = 960;

        let mut aec = NlmsEchoCanceller::with_config(NlmsAecConfig {
            filter_len: 128,
            step_size: 0.6,
            eps: 1e-4,
            ..NlmsAecConfig::default()
        });

        let mut rng = Prng::new(0xC0FF_EE42);
        let mut far = vec![0.0f32; TOTAL_SAMPLES];
        for s in &mut far {
            *s = rng.next_f32() * 0.5;
        }
        let mut mic = vec![0.0f32; TOTAL_SAMPLES];
        for n in 0..TOTAL_SAMPLES {
            let mut echo = 0.0f32;
            if n >= 7 {
                echo += 0.45 * far[n - 7];
            }
            if n >= 23 {
                echo -= 0.22 * far[n - 23];
            }
            if n >= 61 {
                echo += 0.11 * far[n - 61];
            }
            mic[n] = echo;
        }

        let mut out = vec![0.0f32; FRAME_LEN];
        let mut mic_tail_sq = 0.0f64;
        let mut err_tail_sq = 0.0f64;

        for start in (0..TOTAL_SAMPLES).step_by(FRAME_LEN) {
            let end = (start + FRAME_LEN).min(TOTAL_SAMPLES);
            let n = end - start;
            aec.process_frame(&far[start..end], &mic[start..end], &mut out[..n]);
            if start >= TOTAL_SAMPLES - SAMPLE_RATE {
                for i in 0..n {
                    let m = mic[start + i] as f64;
                    let e = out[i] as f64;
                    assert!(e.is_finite());
                    mic_tail_sq += m * m;
                    err_tail_sq += e * e;
                }
            }
        }

        let erle_db = 10.0 * libm::log10((mic_tail_sq + 1e-12) / (err_tail_sq + 1e-12));
        assert!(
            erle_db >= 20.0,
            "expected >= 20 dB ERLE over 3s 48kHz audio, got {erle_db:.2} dB"
        );
        assert!(libm::fabsf(aec.weights()[7] - 0.45) < 0.02);
        assert!(libm::fabsf(aec.weights()[23] - (-0.22)) < 0.02);
        assert!(libm::fabsf(aec.weights()[61] - 0.11) < 0.02);
    }

    #[test]
    fn jitter_buffer_prevents_priming_deadlock_when_delay_exceeds_max_packets() {
        // min_delay_ms = 200ms needs 10 frames of 20ms, but max_packets = 4.
        // Without clamping min_primed_packets <= max_packets, playout would deadlock forever.
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 200.0,
            max_delay_ms: 400.0,
            max_packets: 4,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        for seq in 0..4u16 {
            assert_eq!(
                jb.push(AudioPacket {
                    seq,
                    timestamp: seq as u32 * 960,
                    arrival_ms: seq as f64 * 20.0,
                    samples: vec![0.25; 960],
                }),
                PushOutcome::Accepted
            );
        }
        // Buffer is at capacity; 5th packet overflows.
        assert_eq!(
            jb.push(AudioPacket {
                seq: 4,
                timestamp: 4 * 960,
                arrival_ms: 80.0,
                samples: vec![0.25; 960],
            }),
            PushOutcome::OverflowDiscarded
        );

        // Playout MUST begin rather than emitting Silence forever.
        for expected_seq in 0..4u16 {
            match jb.pop_frame() {
                PlayoutFrame::Audio(_) => assert_eq!(jb.last_played_seq(), Some(expected_seq)),
                other => panic!("expected Audio for seq {expected_seq}, got {other:?}"),
            }
        }
    }

    #[test]
    fn jitter_buffer_recovers_after_long_outage_past_half_u16_epoch() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 20.0,
            max_delay_ms: 200.0,
            max_plc_frames: 2,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Play initial packet seq = 10.
        assert_eq!(
            jb.push(AudioPacket {
                seq: 10,
                timestamp: 10 * 960,
                arrival_ms: 0.0,
                samples: vec![0.3; 960],
            }),
            PushOutcome::Accepted
        );
        assert!(matches!(jb.pop_frame(), PlayoutFrame::Audio(_)));

        // Simulate a prolonged outage of 35,000 frames (> 32,768 half u16 epoch).
        for _ in 0..35_000 {
            let frame = jb.pop_frame();
            assert!(!matches!(frame, PlayoutFrame::Audio(_)));
        }

        // Next expected sequence is (10 + 1 + 35_000) mod 65536 = 35_011.
        let resumed_seq = 10u16.wrapping_add(1).wrapping_add(35_000);
        assert_eq!(
            jb.push(AudioPacket {
                seq: resumed_seq,
                timestamp: resumed_seq as u32 * 960,
                arrival_ms: 700_020.0,
                samples: vec![0.5; 960],
            }),
            PushOutcome::Accepted
        );
        match jb.pop_frame() {
            PlayoutFrame::Audio(_) => assert_eq!(jb.last_played_seq(), Some(resumed_seq)),
            other => panic!("expected Audio after outage recovery, got {other:?}"),
        }
    }

    #[test]
    fn jitter_buffer_overflow_does_not_poison_sequence_state_and_bounds_memory() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 160,
            min_delay_ms: 1.0,
            max_delay_ms: 200.0,
            max_packets: 4,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Fill buffer to max_packets = 4 with seqs 10..14.
        for seq in 10..14u16 {
            assert_eq!(
                jb.push(AudioPacket {
                    seq,
                    timestamp: seq as u32 * 160,
                    arrival_ms: seq as f64 * 3.33,
                    samples: vec![0.1 * (seq - 9) as f32; 160],
                }),
                PushOutcome::Accepted
            );
        }
        assert_eq!(jb.buffered_packets(), 4);

        // Flood with far-future and far-past packets while full -> all rejected,
        // memory remains bounded at 4, and sequence unwrap reference is not poisoned.
        for bad_seq in [30_000u16, 55_000, 5, 65_500] {
            assert_eq!(
                jb.push(AudioPacket {
                    seq: bad_seq,
                    timestamp: bad_seq as u32 * 160,
                    arrival_ms: 9999.0,
                    samples: vec![0.9; 160],
                }),
                PushOutcome::OverflowDiscarded
            );
            assert_eq!(jb.buffered_packets(), 4);
        }

        // Drain 10..14 and push 14 -> must be accepted and played in exact order.
        assert!(matches!(jb.pop_frame(), PlayoutFrame::Audio(_)));
        assert_eq!(jb.last_played_seq(), Some(10));
        assert_eq!(
            jb.push(AudioPacket {
                seq: 14,
                timestamp: 14 * 160,
                arrival_ms: 14.0 * 3.33,
                samples: vec![0.5; 160],
            }),
            PushOutcome::Accepted
        );
        for expected in 11..=14u16 {
            assert!(matches!(jb.pop_frame(), PlayoutFrame::Audio(_)));
            assert_eq!(jb.last_played_seq(), Some(expected));
        }
    }

    #[test]
    fn jitter_buffer_pre_start_u16_wraparound_negative_unwrapped_seq() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 160,
            min_delay_ms: 1.0,
            max_delay_ms: 200.0,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        // Seq 0 arrives first, then earlier packet seq 65535 arrives before playout starts.
        assert_eq!(
            jb.push(AudioPacket {
                seq: 0,
                timestamp: 160,
                arrival_ms: 3.33,
                samples: vec![0.2; 160],
            }),
            PushOutcome::Accepted
        );
        assert_eq!(
            jb.push(AudioPacket {
                seq: 65535,
                timestamp: 0,
                arrival_ms: 0.0,
                samples: vec![0.1; 160],
            }),
            PushOutcome::Accepted
        );

        match jb.pop_frame() {
            PlayoutFrame::Audio(s) => {
                assert_eq!(jb.last_played_seq(), Some(65535));
                assert!(libm::fabsf(s[80] - 0.1) < 1e-5);
            }
            other => panic!("expected seq 65535 first, got {other:?}"),
        }
        match jb.pop_frame() {
            PlayoutFrame::Audio(s) => {
                assert_eq!(jb.last_played_seq(), Some(0));
                assert!(libm::fabsf(s[80] - 0.2) < 1e-5);
            }
            other => panic!("expected seq 0 second, got {other:?}"),
        }
    }

    #[test]
    fn jitter_buffer_extreme_arrival_ms_and_zero_multiplier_never_nan() {
        let cfg = JitterBufferConfig {
            sample_rate: 48_000,
            frame_samples: 960,
            min_delay_ms: 20.0,
            max_delay_ms: 200.0,
            jitter_multiplier: 0.0,
            ..JitterBufferConfig::default()
        };
        let mut jb = AdaptiveJitterBuffer::new(cfg);

        jb.push(AudioPacket {
            seq: 0,
            timestamp: 0,
            arrival_ms: 0.0,
            samples: vec![0.1; 960],
        });
        // Finite f64 that overflows f32 when cast directly; previously `0.0 * inf` produced NaN.
        jb.push(AudioPacket {
            seq: 1,
            timestamp: 960,
            arrival_ms: 1.0e300,
            samples: vec![0.1; 960],
        });

        assert!(jb.jitter_ms().is_finite());
        assert!(jb.target_delay_ms().is_finite());
        assert!(
            jb.target_delay_ms() >= 20.0 && jb.target_delay_ms() <= 200.0,
            "target_delay_ms out of bounds: {}",
            jb.target_delay_ms()
        );
    }

    #[test]
    fn dsp_extreme_zero_and_non_finite_configs_never_panic() {
        let mut jb = AdaptiveJitterBuffer::new(JitterBufferConfig {
            sample_rate: 0,
            frame_samples: 0,
            min_delay_ms: f32::NAN,
            max_delay_ms: -10.0,
            jitter_multiplier: f32::INFINITY,
            max_plc_frames: 0,
            max_packets: 0,
        });
        assert!(matches!(jb.pop_frame(), PlayoutFrame::Silence(_)));
        assert_eq!(
            jb.push(AudioPacket {
                seq: 0,
                timestamp: u32::MAX,
                arrival_ms: f64::INFINITY,
                samples: Vec::new(),
            }),
            PushOutcome::Accepted
        );
        assert!(matches!(jb.pop_frame(), PlayoutFrame::Silence(_) | PlayoutFrame::Audio(_)));

        let mut vad = VoiceActivityDetector::new(VadConfig {
            energy_threshold: f32::NAN,
            snr_threshold: -1.0,
            max_speech_zcr: f32::INFINITY,
            hangover_frames: 0,
            initial_noise_floor: f32::MAX,
            noise_floor_alpha: f32::NEG_INFINITY,
        });
        assert_eq!(vad.process_frame(&[]), VadDecision::Silence);
        assert!(vad.noise_floor_rms().is_finite());

        let mut ns = NoiseSuppressor::new(NoiseSuppressorConfig {
            min_gain: f32::NAN,
            over_subtraction: f32::MAX,
            attack_alpha: -1.0,
            release_alpha: 10.0,
            noise_alpha: f32::INFINITY,
            initial_noise_floor: f32::MAX,
            silence_snr_threshold: 0.0,
        });
        let mut empty: [f32; 0] = [];
        assert!(ns.process_frame(&mut empty).is_finite());
        let mut frame = vec![0.1; 64];
        assert!(ns.process_frame(&mut frame).is_finite());
        assert!(frame.iter().all(|v| v.is_finite()));
    }
}
