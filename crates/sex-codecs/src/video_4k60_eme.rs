// SPDX-License-Identifier: GPL-3.0-only
//! Media pipeline model for 4K60 streams: Hybrid BOLA/EWMA ABR, W3C EME ClearKey (`cenc`) & Zero-Copy `VideoFrame`.
//!
//! Designed for Kaleidoscope's 4K60 HDR10 playback pipeline on SexOS:
//! - Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate dependencies.
//! - **A/V Presentation Clock & VSync Pacer** ([`AvSyncClock`], [`FramePacingDecision`]):
//!   tracks the audio master clock (`audio_pts_us`), playback rate (`0.25x..=4.0x`), PTS/DTS
//!   drift correction, and half-VSync presentation/hold/drop decisions for 60/120/240 Hz displays.
//! - **Hybrid BOLA + EWMA Throughput ABR** ([`AbrLadder`], [`VideoRung`], [`HybridAbrController`]):
//!   combines conservative dual-EWMA throughput estimation with BOLA buffer-occupancy utility,
//!   upswitch hysteresis, and low-buffer panic downswitch (`< 2.0s`) to ramp cleanly to 4K60 HDR10.
//! - **W3C EME ClearKey (`cenc` AES-128-CTR)** ([`MediaKeySystemAccess`], [`MediaKeys`],
//!   [`MediaKeySession`]): parses ISO BMFF `pssh` boxes and ClearKey JWK JSON licenses, binds
//!   `kid -> 128-bit key`, and performs pure-Rust FIPS-197 AES-128-CTR subsample decryption.
//! - **Zero-Copy `VideoFrame` & Qupid `SXCH` Cinema Offload** ([`ZeroCopyVideoFrame`],
//!   [`PixelPlaneLayout`], [`ColorPrimaries`], [`QupidSxchDescriptor`]): validates DMA-BUF /
//!   shared-memory plane strides, non-overlapping bounds, HDR10 metadata, and encodes the
//!   fixed-size `SXCH` handoff descriptor for `sex-gl` / `sexdisplay` / Qupid.

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

// ============================================================================
// Common Constants & Errors
// ============================================================================

/// Minimum supported playback rate (`0.25x`).
pub const MIN_PLAYBACK_RATE: f64 = 0.25;

/// Maximum supported playback rate (`4.0x`).
pub const MAX_PLAYBACK_RATE: f64 = 4.0;

/// Default low-buffer panic threshold in seconds (`2.0s`).
pub const DEFAULT_PANIC_BUFFER_S: f64 = 2.0;

/// Maximum supported video coded width or height for zero-copy frames (8K UHD).
pub const MAX_VIDEO_DIMENSION: u32 = 8_192;

/// W3C EME ClearKey key system identifier.
pub const CLEARKEY_KEY_SYSTEM: &str = "org.w3.clearkey";

/// W3C Common PSSH SystemID (`1077efec-c0b2-4d02-ace3-3c1e52e2fb4b`).
pub const COMMON_PSSH_SYSTEM_ID: [u8; 16] = [
    0x10, 0x77, 0xef, 0xec, 0xc0, 0xb2, 0x4d, 0x02, 0xac, 0xe3, 0x3c, 0x1e, 0x52, 0xe2, 0xfb, 0x4b,
];

/// Qupid `SXCH` cinema offload descriptor magic (`"SXCH"`).
pub const QUPID_SXCH_MAGIC: [u8; 4] = *b"SXCH";

/// Current wire version for [`QupidSxchDescriptor`].
pub const QUPID_SXCH_VERSION: u16 = 1;

/// Fixed wire size in bytes for [`QupidSxchDescriptor`].
pub const QUPID_SXCH_WIRE_BYTES: usize = 96;

/// Unified error type for A/V sync, ABR, EME, and zero-copy frame validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MediaPipelineError {
    /// Invalid display refresh rate (must be in `1..=1000` Hz).
    InvalidRefreshRate(u32),
    /// Invalid playback rate (must be finite and in `0.25..=4.0`).
    InvalidPlaybackRate,
    /// ABR ladder is empty or not strictly ascending by bitrate.
    InvalidAbrLadder(&'static str),
    /// EME subsystem error.
    Eme(EmeError),
    /// Zero-copy frame or `SXCH` descriptor layout error.
    FrameLayout(FrameLayoutError),
}

impl fmt::Display for MediaPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRefreshRate(hz) => write!(f, "invalid refresh rate: {} Hz", hz),
            Self::InvalidPlaybackRate => write!(f, "playback rate must be within 0.25x..=4.0x"),
            Self::InvalidAbrLadder(msg) => write!(f, "invalid ABR ladder: {}", msg),
            Self::Eme(e) => write!(f, "EME error: {}", e),
            Self::FrameLayout(e) => write!(f, "frame layout error: {}", e),
        }
    }
}

impl From<EmeError> for MediaPipelineError {
    fn from(e: EmeError) -> Self {
        Self::Eme(e)
    }
}

impl From<FrameLayoutError> for MediaPipelineError {
    fn from(e: FrameLayoutError) -> Self {
        Self::FrameLayout(e)
    }
}

// ============================================================================
// Pure no_std Math Helpers
// ============================================================================

/// Pure-Rust `ln(x)` for positive finite `f64`, requiring no `std` / `libm`.
///
/// Uses IEEE-754 exponent extraction (`x = m * 2^e`, `m in [1, 2)`) followed by
/// the rapidly converging atanh series `ln(m) = 2 * sum_{k=0..5} y^(2k+1)/(2k+1)`
/// where `y = (m - 1) / (m + 1)` (`|y| < 1/3`, error `< 1e-11`).
fn ln_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    const LN2: f64 = core::f64::consts::LN_2;
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let (e, m) = if exp_bits == 0 {
        // Subnormal: normalize by multiplying by 2^54.
        let norm = (x * 18_014_398_509_481_984.0).to_bits();
        let norm_exp = (((norm >> 52) & 0x7ff) as i32) - 1023 - 54;
        let mant = f64::from_bits((norm & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        (norm_exp, mant)
    } else {
        let e = exp_bits - 1023;
        let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        (e, mant)
    };

    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = term;
    term *= y2;
    sum += term / 3.0;
    term *= y2;
    sum += term / 5.0;
    term *= y2;
    sum += term / 7.0;
    term *= y2;
    sum += term / 9.0;
    term *= y2;
    sum += term / 11.0;

    2.0 * sum + (e as f64) * LN2
}

/// Clamps an `i64` drift delta to `[-limit, limit]`.
#[inline]
fn clamp_i64(val: i64, min_v: i64, max_v: i64) -> i64 {
    if val < min_v {
        min_v
    } else if val > max_v {
        max_v
    } else {
        val
    }
}

// ============================================================================
// 1. A/V Presentation Clock & 60/120/240 Hz VSync Frame Pacer
// ============================================================================

/// Supported panel VSync refresh rates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RefreshRate {
    /// Standard 60 Hz panel (~16,666 us VSync period).
    Hz60,
    /// High-refresh 120 Hz panel (~8,333 us VSync period).
    Hz120,
    /// Ultra-high-refresh 240 Hz panel (~4,166 us VSync period).
    Hz240,
    /// Custom integer refresh rate in Hz (`1..=1000`).
    Custom(u32),
}

impl RefreshRate {
    /// Returns the refresh rate in Hz.
    #[inline]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Hz60 => 60,
            Self::Hz120 => 120,
            Self::Hz240 => 240,
            Self::Custom(hz) => hz,
        }
    }

    /// Returns the VSync interval in microseconds (`1_000_000 / hz`).
    #[inline]
    pub const fn vsync_period_us(self) -> i64 {
        let hz = self.hz();
        if hz == 0 {
            16_666
        } else {
            1_000_000 / (hz as i64)
        }
    }

    /// Returns the half-VSync presentation tolerance in microseconds.
    #[inline]
    pub const fn half_vsync_us(self) -> i64 {
        let half = self.vsync_period_us() / 2;
        if half < 1 {
            1
        } else {
            half
        }
    }
}

/// Frame pacing decision returned by [`AvSyncClock::pace_frame`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FramePacingDecision {
    /// Frame PTS is within half-VSync tolerance of the audio master clock: present now.
    Present,
    /// Frame PTS is behind the audio master clock by more than half-VSync: drop to catch up.
    DropLate,
    /// Frame PTS is ahead of the audio master clock by more than half-VSync: hold for a later VSync.
    HoldEarly,
}

/// Detailed telemetry for a single frame pacing evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FramePacingReport {
    /// The pacing decision (`Present`, `DropLate`, or `HoldEarly`).
    pub decision: FramePacingDecision,
    /// Effective audio master media clock at `host_now_us`, in microseconds.
    pub media_clock_us: i64,
    /// Signed error `frame_pts_us - media_clock_us` (positive = early, negative = late).
    pub pts_delta_us: i64,
    /// Active half-VSync tolerance scaled by playback rate, in microseconds.
    pub tolerance_us: i64,
    /// Smoothed A/V clock drift correction currently applied, in microseconds.
    pub drift_correction_us: i64,
}

/// A/V master presentation clock and VSync frame pacer for 60/120/240 Hz panels.
///
/// Uses the audio stream (`audio_pts_us`) as the master clock, scales elapsed host time by
/// `playback_rate` (`0.25x..=4.0x`), applies smoothed PTS/DTS drift correction, and classifies
/// incoming video frames into [`FramePacingDecision::Present`], [`FramePacingDecision::DropLate`],
/// or [`FramePacingDecision::HoldEarly`] within half-VSync tolerance.
#[derive(Clone, Debug)]
pub struct AvSyncClock {
    refresh_rate: RefreshRate,
    audio_pts_us: i64,
    audio_anchor_host_us: i64,
    audio_initialized: bool,
    playback_rate: f64,
    drift_correction_us: i64,
    max_drift_correction_us: i64,
    last_dts_us: Option<i64>,
    last_presented_pts_us: Option<i64>,
    presented_frames: u64,
    dropped_late_frames: u64,
    held_early_frames: u64,
}

impl AvSyncClock {
    /// Creates a new A/V sync clock for a given display [`RefreshRate`].
    pub fn new(refresh_rate: RefreshRate) -> Result<Self, MediaPipelineError> {
        let hz = refresh_rate.hz();
        if hz == 0 || hz > 1_000 {
            return Err(MediaPipelineError::InvalidRefreshRate(hz));
        }
        Ok(Self {
            refresh_rate,
            audio_pts_us: 0,
            audio_anchor_host_us: 0,
            audio_initialized: false,
            playback_rate: 1.0,
            drift_correction_us: 0,
            max_drift_correction_us: 100_000, // +/- 100 ms cap
            last_dts_us: None,
            last_presented_pts_us: None,
            presented_frames: 0,
            dropped_late_frames: 0,
            held_early_frames: 0,
        })
    }

    /// Creates a new A/V sync clock from an integer refresh rate in Hz (e.g., 60, 120, 240).
    pub fn from_hz(hz: u32) -> Result<Self, MediaPipelineError> {
        let rate = match hz {
            60 => RefreshRate::Hz60,
            120 => RefreshRate::Hz120,
            240 => RefreshRate::Hz240,
            other => RefreshRate::Custom(other),
        };
        Self::new(rate)
    }

    /// Returns the configured display [`RefreshRate`].
    #[inline] pub const fn refresh_rate(&self) -> RefreshRate { self.refresh_rate }
    /// Returns the current playback rate (`0.25..=4.0`).
    #[inline] pub const fn playback_rate(&self) -> f64 { self.playback_rate }
    /// Returns the last reported audio master PTS in microseconds.
    #[inline] pub const fn audio_pts_us(&self) -> i64 { self.audio_pts_us }
    /// Returns the current smoothed drift correction in microseconds.
    #[inline] pub const fn drift_correction_us(&self) -> i64 { self.drift_correction_us }
    /// Returns total presented frame count.
    #[inline] pub const fn presented_frames(&self) -> u64 { self.presented_frames }
    /// Returns total dropped late frame count.
    #[inline] pub const fn dropped_late_frames(&self) -> u64 { self.dropped_late_frames }
    /// Returns total held early frame count.
    #[inline] pub const fn held_early_frames(&self) -> u64 { self.held_early_frames }

    /// Updates the playback rate (clamped/validated to `0.25x..=4.0x`).
    ///
    /// Re-anchors the master clock at `host_now_us` so changing speed never causes a clock jump.
    pub fn set_playback_rate(
        &mut self,
        rate: f64,
        host_now_us: i64,
    ) -> Result<(), MediaPipelineError> {
        if !rate.is_finite() || !(MIN_PLAYBACK_RATE..=MAX_PLAYBACK_RATE).contains(&rate) {
            return Err(MediaPipelineError::InvalidPlaybackRate);
        }
        if self.audio_initialized {
            let current_media = self.effective_media_time_us(host_now_us);
            self.audio_pts_us = current_media;
            self.audio_anchor_host_us = host_now_us;
            self.drift_correction_us = 0;
        }
        self.playback_rate = rate;
        Ok(())
    }

    /// Updates the audio master clock with a newly played audio PTS at `host_now_us`.
    ///
    /// Computes the residual error between the predicted media clock and the true audio PTS,
    /// feeding a 1/8th EWMA drift correction term (resetting cleanly on large seeks > 500 ms).
    pub fn update_audio_clock(&mut self, audio_pts_us: i64, host_now_us: i64) {
        if self.audio_initialized {
            let predicted = self.raw_media_time_us(host_now_us);
            let error = audio_pts_us.saturating_sub(predicted);
            if error.unsigned_abs() > 500_000 {
                // Discontinuity / seek: snap cleanly without residual drift.
                self.drift_correction_us = 0;
                self.last_dts_us = None;
                self.last_presented_pts_us = None;
            } else {
                // Smooth 1/8th EWMA drift filter.
                let next_drift = (self.drift_correction_us * 7 + error) / 8;
                self.drift_correction_us = clamp_i64(
                    next_drift,
                    -self.max_drift_correction_us,
                    self.max_drift_correction_us,
                );
            }
        }
        self.audio_pts_us = audio_pts_us;
        self.audio_anchor_host_us = host_now_us;
        self.audio_initialized = true;
    }

    /// Computes raw extrapolated media time without drift offset.
    #[inline]
    fn raw_media_time_us(&self, host_now_us: i64) -> i64 {
        if !self.audio_initialized {
            return 0;
        }
        let elapsed_host = host_now_us.saturating_sub(self.audio_anchor_host_us);
        let scaled_elapsed = if self.playback_rate == 1.0 {
            elapsed_host
        } else {
            ((elapsed_host as f64) * self.playback_rate) as i64
        };
        self.audio_pts_us.saturating_add(scaled_elapsed)
    }

    /// Computes the effective audio master media clock at `host_now_us` in microseconds.
    #[inline]
    pub fn effective_media_time_us(&self, host_now_us: i64) -> i64 {
        self.raw_media_time_us(host_now_us)
            .saturating_add(self.drift_correction_us)
    }

    /// Returns the half-VSync tolerance in media microseconds (scaled by `playback_rate`).
    #[inline]
    pub fn half_vsync_tolerance_us(&self) -> i64 {
        let base_us = self.refresh_rate.half_vsync_us();
        if self.playback_rate == 1.0 {
            return base_us;
        }
        let scaled = ((base_us as f64) * self.playback_rate) as i64;
        if scaled < 1 {
            1
        } else {
            scaled
        }
    }

    /// Evaluates whether a decoded video frame with `(frame_pts_us, frame_dts_us)` should be
    /// presented, held early, or dropped late at `host_now_us`.
    pub fn pace_frame(
        &mut self,
        frame_pts_us: i64,
        frame_dts_us: i64,
        host_now_us: i64,
    ) -> FramePacingDecision {
        self.pace_frame_detailed(frame_pts_us, frame_dts_us, host_now_us)
            .decision
    }

    /// Evaluates frame pacing and returns a detailed [`FramePacingReport`].
    pub fn pace_frame_detailed(
        &mut self,
        frame_pts_us: i64,
        frame_dts_us: i64,
        host_now_us: i64,
    ) -> FramePacingReport {
        // Track DTS monotonicity for B-frame reorder / stream discontinuity detection.
        if let Some(prev_dts) = self.last_dts_us {
            if frame_dts_us < prev_dts.saturating_sub(500_000) {
                // Backward DTS discontinuity (seek/loop) resets drift tracking.
                self.drift_correction_us = 0;
                self.last_presented_pts_us = None;
            }
        }
        self.last_dts_us = Some(frame_dts_us);

        let media_clock_us = self.effective_media_time_us(host_now_us);
        let tolerance_us = self.half_vsync_tolerance_us();
        let pts_delta_us = frame_pts_us.saturating_sub(media_clock_us);

        let decision = if pts_delta_us > tolerance_us {
            self.held_early_frames = self.held_early_frames.saturating_add(1);
            FramePacingDecision::HoldEarly
        } else if pts_delta_us < -tolerance_us {
            self.dropped_late_frames = self.dropped_late_frames.saturating_add(1);
            FramePacingDecision::DropLate
        } else {
            self.presented_frames = self.presented_frames.saturating_add(1);
            self.last_presented_pts_us = Some(frame_pts_us);
            FramePacingDecision::Present
        };

        FramePacingReport {
            decision,
            media_clock_us,
            pts_delta_us,
            tolerance_us,
            drift_correction_us: self.drift_correction_us,
        }
    }

    /// Resets clock anchors and drift state (e.g. on seek or flush).
    pub fn reset(&mut self) {
        self.audio_pts_us = 0;
        self.audio_anchor_host_us = 0;
        self.audio_initialized = false;
        self.drift_correction_us = 0;
        self.last_dts_us = None;
        self.last_presented_pts_us = None;
    }
}

// ============================================================================
// 2. Hybrid BOLA + EWMA Throughput ABR Controller
// ============================================================================

/// A single video rendition rung in an ABR ladder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VideoRung {
    /// Human-readable rung identifier (e.g. `"4k60_hdr10"`).
    pub id: &'static str,
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Target frame rate in frames per second.
    pub fps: u32,
    /// Average stream bitrate in bits per second.
    pub bitrate_bps: u64,
    /// Whether this rung uses HDR10 (10-bit PQ / BT.2020).
    pub hdr10: bool,
    /// Native decoded pixel plane layout.
    pub pixel_layout: PixelPlaneLayout,
    /// Native color primaries.
    pub color_primaries: ColorPrimaries,
}

/// Ordered ladder of video rungs (strictly ascending by `bitrate_bps`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbrLadder {
    rungs: Vec<VideoRung>,
}

impl AbrLadder {
    /// Constructs a validated ABR ladder. Rungs must be non-empty and strictly ascending by bitrate.
    pub fn new(rungs: Vec<VideoRung>) -> Result<Self, MediaPipelineError> {
        if rungs.is_empty() {
            return Err(MediaPipelineError::InvalidAbrLadder("ladder is empty"));
        }
        for i in 0..rungs.len() {
            if rungs[i].bitrate_bps == 0 {
                return Err(MediaPipelineError::InvalidAbrLadder(
                    "rung bitrate must be > 0",
                ));
            }
            if i > 0 && rungs[i].bitrate_bps <= rungs[i - 1].bitrate_bps {
                return Err(MediaPipelineError::InvalidAbrLadder(
                    "rungs must be strictly ascending by bitrate",
                ));
            }
        }
        Ok(Self { rungs })
    }

    /// Standard 5-rung Kaleidoscope ladder: 480p / 720p / 1080p60 / 1440p60 / 4K60 HDR10.
    pub fn default_4k60_hdr10() -> Self {
        let sdr = |id, width, height, fps, bitrate_bps| VideoRung {
            id, width, height, fps, bitrate_bps, hdr10: false,
            pixel_layout: PixelPlaneLayout::Nv12, color_primaries: ColorPrimaries::Bt709,
        };
        Self {
            rungs: vec![
                sdr("480p30", 854, 480, 30, 1_200_000),
                sdr("720p30", 1280, 720, 30, 3_000_000),
                sdr("1080p60", 1920, 1080, 60, 6_500_000),
                sdr("1440p60", 2560, 1440, 60, 12_000_000),
                VideoRung {
                    id: "4k60_hdr10", width: 3840, height: 2160, fps: 60,
                    bitrate_bps: 25_000_000, hdr10: true,
                    pixel_layout: PixelPlaneLayout::P010Hdr10,
                    color_primaries: ColorPrimaries::Bt2020Pq,
                },
            ],
        }
    }

    /// Returns the rungs slice.
    #[inline]
    pub fn rungs(&self) -> &[VideoRung] {
        &self.rungs
    }

    /// Returns the number of rungs.
    #[inline]
    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    /// Returns `true` if the ladder has no rungs.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rungs.is_empty()
    }
}

/// Reason why the ABR controller chose a particular rung.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AbrSwitchReason {
    /// Staying on the current rung (hysteresis or optimal stability).
    Hold,
    /// Smoothly stepping up one rung after sustained throughput & buffer headroom.
    RampUp,
    /// Stepping down due to BOLA buffer-occupancy utility.
    BolaDownswitch,
    /// Stepping down due to EWMA throughput cap.
    ThroughputCap,
    /// Emergency drop to the lowest rung because buffer occupancy fell below panic threshold (`< 2.0s`).
    LowBufferPanic,
}

/// Output of [`HybridAbrController::select_rung`].
#[derive(Clone, Copy, Debug)]
pub struct AbrDecision {
    /// Selected rung index into [`AbrLadder`].
    pub rung_index: usize,
    /// Selected [`VideoRung`] descriptor.
    pub rung: VideoRung,
    /// Reason for the selection.
    pub reason: AbrSwitchReason,
    /// Conservative EWMA bandwidth estimate in bits per second.
    pub estimated_bandwidth_bps: u64,
    /// Observed buffer level in seconds.
    pub buffer_level_s: f64,
}

/// Hybrid BOLA (Buffer Occupancy based Lyapunov Algorithm) + dual-EWMA throughput ABR controller.
///
/// Features:
/// - Fast (`alpha = 0.35`) and slow (`alpha = 0.15`) EWMA bandwidth estimators, taking the
///   minimum of both multiplied by a `0.85` safety margin to prevent over-optimistic spikes.
/// - BOLA utility maximization `score_m = (V * (ln(S_m / S_0) + gamma_p) - Q) / S_m`.
/// - Smooth `+1` rung-at-a-time ramp-up gated by consecutive-segment hysteresis to avoid
///   rebuffering oscillation.
/// - Immediate panic-drop to rung `0` whenever `buffer_level_s < panic_buffer_s` (default `2.0s`).
#[derive(Clone, Debug)]
pub struct HybridAbrController {
    ladder: AbrLadder,
    /// Precomputed `(v_param * (ln(sm / s0) + gamma_p), sm)` per rung for zero-`ln` BOLA scoring.
    bola_terms: Vec<(f64, f64)>,
    current_index: usize,
    fast_ewma_bps: f64,
    slow_ewma_bps: f64,
    sample_count: u64,
    safety_factor: f64,
    panic_buffer_s: f64,
    upswitch_hysteresis: u32,
    consecutive_upswitch_votes: u32,
}

impl HybridAbrController {
    /// Creates a new hybrid ABR controller starting at rung `0` (safest startup rung).
    pub fn new(ladder: AbrLadder) -> Self {
        let panic_buffer_s = DEFAULT_PANIC_BUFFER_S;
        let max_buffer_s = 20.0;
        let gamma_p = 5.0;
        let rungs = ladder.rungs();
        let initial_bw = rungs[0].bitrate_bps as f64;

        let mut bola_terms = Vec::new();
        if rungs.len() > 1 {
            let s0 = initial_bw;
            let s_max = rungs[rungs.len() - 1].bitrate_bps as f64;
            let v_max = ln_f64(s_max / s0);
            let denom = v_max + gamma_p;
            if denom.is_finite() && denom > 0.0 {
                let q_span = (max_buffer_s - panic_buffer_s).max(1.0);
                let v_param = q_span / denom;
                bola_terms.reserve_exact(rungs.len());
                for rung in rungs {
                    let sm = rung.bitrate_bps as f64;
                    let vm = ln_f64(sm / s0);
                    bola_terms.push((v_param * (vm + gamma_p), sm));
                }
            }
        }

        Self {
            ladder,
            bola_terms,
            current_index: 0,
            fast_ewma_bps: initial_bw,
            slow_ewma_bps: initial_bw,
            sample_count: 0,
            safety_factor: 0.85,
            panic_buffer_s,
            upswitch_hysteresis: 2,
            consecutive_upswitch_votes: 0,
        }
    }

    /// Returns the currently active rung index.
    #[inline]
    pub const fn current_index(&self) -> usize {
        self.current_index
    }

    /// Returns the currently active [`VideoRung`].
    #[inline]
    pub fn current_rung(&self) -> VideoRung {
        self.ladder.rungs()[self.current_index]
    }

    /// Returns the conservative dual-EWMA bandwidth estimate in bits per second.
    #[inline]
    pub fn estimated_bandwidth_bps(&self) -> u64 {
        let conservative = if self.fast_ewma_bps < self.slow_ewma_bps {
            self.fast_ewma_bps
        } else {
            self.slow_ewma_bps
        };
        if conservative <= 0.0 || !conservative.is_finite() {
            0
        } else {
            conservative as u64
        }
    }

    /// Records a completed segment download sample to update fast and slow EWMA throughput.
    pub fn record_download_sample(&mut self, bytes_downloaded: u64, duration_ms: u64) {
        if bytes_downloaded == 0 || duration_ms == 0 {
            return;
        }
        let sample_bps = ((bytes_downloaded as f64) * 8_000.0) / (duration_ms as f64);
        if !sample_bps.is_finite() || sample_bps <= 0.0 {
            return;
        }
        if self.sample_count == 0 {
            self.fast_ewma_bps = sample_bps;
            self.slow_ewma_bps = sample_bps;
        } else {
            const ALPHA_FAST: f64 = 0.35;
            const ALPHA_SLOW: f64 = 0.15;
            self.fast_ewma_bps = ALPHA_FAST * sample_bps + (1.0 - ALPHA_FAST) * self.fast_ewma_bps;
            self.slow_ewma_bps = ALPHA_SLOW * sample_bps + (1.0 - ALPHA_SLOW) * self.slow_ewma_bps;
        }
        self.sample_count = self.sample_count.saturating_add(1);
    }

    /// Computes the optimal BOLA rung index for a given `buffer_level_s`.
    #[inline]
    fn bola_target_index(&self, buffer_level_s: f64) -> usize {
        if self.bola_terms.is_empty() {
            return 0;
        }
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, &(v_term, sm)) in self.bola_terms.iter().enumerate() {
            let score = (v_term - buffer_level_s) / sm;
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }

    /// Computes the highest rung index sustainable by the conservative EWMA bandwidth estimate.
    fn throughput_cap_index(&self) -> usize {
        let safe_bw = (self.estimated_bandwidth_bps() as f64) * self.safety_factor;
        let mut best = 0usize;
        for (idx, rung) in self.ladder.rungs().iter().enumerate() {
            if (rung.bitrate_bps as f64) <= safe_bw {
                best = idx;
            } else {
                break;
            }
        }
        best
    }

    /// Selects the next video rung given the current playback buffer occupancy in seconds.
    pub fn select_rung(&mut self, buffer_level_s: f64) -> AbrDecision {
        let q = if buffer_level_s.is_finite() && buffer_level_s > 0.0 {
            buffer_level_s
        } else {
            0.0
        };
        let bw = self.estimated_bandwidth_bps();

        // 1. Low-buffer panic guard (< 2.0s): immediately drop to safest rung.
        if q < self.panic_buffer_s {
            self.current_index = 0;
            self.consecutive_upswitch_votes = 0;
            return AbrDecision {
                rung_index: 0,
                rung: self.ladder.rungs()[0],
                reason: AbrSwitchReason::LowBufferPanic,
                estimated_bandwidth_bps: bw,
                buffer_level_s: q,
            };
        }

        let bola_idx = self.bola_target_index(q);
        let tp_idx = self.throughput_cap_index();
        let target_idx = bola_idx.min(tp_idx);

        let reason = if target_idx > self.current_index {
            self.consecutive_upswitch_votes = self.consecutive_upswitch_votes.saturating_add(1);
            if self.consecutive_upswitch_votes >= self.upswitch_hysteresis {
                // Smooth ramp-up: at most +1 rung per decision.
                self.current_index += 1;
                self.consecutive_upswitch_votes = 0;
                AbrSwitchReason::RampUp
            } else {
                AbrSwitchReason::Hold
            }
        } else if target_idx < self.current_index {
            self.consecutive_upswitch_votes = 0;
            self.current_index = target_idx;
            if tp_idx < bola_idx {
                AbrSwitchReason::ThroughputCap
            } else {
                AbrSwitchReason::BolaDownswitch
            }
        } else {
            self.consecutive_upswitch_votes = 0;
            AbrSwitchReason::Hold
        };

        AbrDecision {
            rung_index: self.current_index,
            rung: self.ladder.rungs()[self.current_index],
            reason,
            estimated_bandwidth_bps: bw,
            buffer_level_s: q,
        }
    }
}

// ============================================================================
// 3. W3C EME ClearKey (`cenc` AES-128-CTR)
// ============================================================================

/// Errors produced by W3C EME key system negotiation, license parsing, or `cenc` decryption.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EmeError {
    /// Requested key system is unsupported (only `"org.w3.clearkey"` is supported).
    UnsupportedKeySystem,
    /// Requested init data type or codec is unsupported.
    UnsupportedConfiguration(&'static str),
    /// Malformed ISO BMFF `pssh` box.
    InvalidPsshBox(&'static str),
    /// Malformed ClearKey JSON license or keyids payload.
    InvalidLicenseJson(&'static str),
    /// Invalid base64url encoding or decoded key/KID length != 16 bytes.
    InvalidKeyEncoding,
    /// Session is closed and cannot process requests or updates.
    SessionClosed,
    /// Key ID was not found in the session / `MediaKeys` key store.
    UnknownKeyId([u8; 16]),
    /// Invalid `cenc` IV length (must be 8 or 16 bytes).
    InvalidIvLength(usize),
    /// Subsample byte ranges do not match the encrypted sample length.
    InvalidSubsampleLayout,
}

impl fmt::Display for EmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedKeySystem => write!(f, "unsupported key system"),
            Self::UnsupportedConfiguration(m) => write!(f, "unsupported EME config: {}", m),
            Self::InvalidPsshBox(m) => write!(f, "invalid PSSH box: {}", m),
            Self::InvalidLicenseJson(m) => write!(f, "invalid ClearKey JSON: {}", m),
            Self::InvalidKeyEncoding => write!(f, "invalid base64url key or KID"),
            Self::SessionClosed => write!(f, "MediaKeySession is closed"),
            Self::UnknownKeyId(_) => write!(f, "unknown key ID (kid)"),
            Self::InvalidIvLength(n) => write!(f, "invalid cenc IV length: {}", n),
            Self::InvalidSubsampleLayout => write!(f, "cenc subsample ranges mismatch sample len"),
        }
    }
}

/// W3C EME session type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MediaKeySessionType {
    /// Non-persistent temporary license session.
    Temporary,
    /// Persistent license session.
    PersistentLicense,
}

/// Parsed ISO BMFF `pssh` (Protection System Specific Header) box.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PsshBox {
    /// FullBox version (`0` or `1`).
    pub version: u8,
    /// 16-byte protection system identifier.
    pub system_id: [u8; 16],
    /// Key IDs listed in a version-1 `pssh` box.
    pub key_ids: Vec<[u8; 16]>,
    /// Opaque system-specific data payload.
    pub data: Vec<u8>,
}

    /// Parses an ISO BMFF `pssh` box (ISO/IEC 23001-7 §8.1).
pub fn parse_pssh_box(bytes: &[u8]) -> Result<PsshBox, EmeError> {
    if bytes.len() < 32 { return Err(EmeError::InvalidPsshBox("box shorter than 32-byte header")); }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if box_size < 32 || box_size > bytes.len() { return Err(EmeError::InvalidPsshBox("invalid box size")); }
    if &bytes[4..8] != b"pssh" { return Err(EmeError::InvalidPsshBox("missing 'pssh' box type")); }
    let version = bytes[8];
    if version > 1 { return Err(EmeError::InvalidPsshBox("unsupported pssh version")); }
    let mut system_id = [0u8; 16];
    system_id.copy_from_slice(&bytes[12..28]);

    let mut pos = 28usize;
    let mut key_ids = Vec::new();
    if version == 1 {
        if pos + 4 > box_size { return Err(EmeError::InvalidPsshBox("truncated kid_count")); }
        let kid_count = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        pos += 4;
        if kid_count > 64 { return Err(EmeError::InvalidPsshBox("kid_count exceeds 64")); }
        let kids_bytes = kid_count.checked_mul(16).ok_or(EmeError::InvalidPsshBox("kid_count overflow"))?;
        if pos + kids_bytes > box_size { return Err(EmeError::InvalidPsshBox("truncated kid list")); }
        for _ in 0..kid_count {
            let mut kid = [0u8; 16];
            kid.copy_from_slice(&bytes[pos..pos + 16]);
            key_ids.push(kid);
            pos += 16;
        }
    }
    if pos + 4 > box_size { return Err(EmeError::InvalidPsshBox("truncated data_size")); }
    let data_size = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
    pos += 4;
    let data_end = pos
        .checked_add(data_size)
        .ok_or(EmeError::InvalidPsshBox("pssh data_size overflow"))?;
    if data_end > box_size { return Err(EmeError::InvalidPsshBox("truncated pssh data payload")); }
    Ok(PsshBox { version, system_id, key_ids, data: bytes[pos..data_end].to_vec() })
}

/// Builds a version-1 ISO BMFF `pssh` box for testing or license request generation.
pub fn build_pssh_v1_box(system_id: [u8; 16], key_ids: &[[u8; 16]], data: &[u8]) -> Vec<u8> {
    let total_size = 32 + 4 + key_ids.len() * 16 + data.len();
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&(total_size as u32).to_be_bytes());
    out.extend_from_slice(b"pssh");
    out.push(1); // version 1
    out.extend_from_slice(&[0, 0, 0]); // flags
    out.extend_from_slice(&system_id);
    out.extend_from_slice(&(key_ids.len() as u32).to_be_bytes());
    for kid in key_ids {
        out.extend_from_slice(kid);
    }
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
    out
}

/// Encodes raw bytes as unpadded RFC 4648 base64url directly into an ASCII byte buffer.
fn encode_base64url_into(input: &[u8], out: &mut Vec<u8>) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    out.reserve((input.len() * 4).div_ceil(3));
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
        out.push(TABLE[(n & 0x3f) as usize]);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
    }
}

/// Encodes a 16-byte key/KID as unpadded RFC 4648 base64url.
pub fn encode_base64url(input: &[u8]) -> String {
    let mut bytes = Vec::with_capacity((input.len() * 4).div_ceil(3));
    encode_base64url_into(input, &mut bytes);
    // All bytes come from the 64-byte ASCII alphabet `TABLE`.
    String::from_utf8(bytes).unwrap_or_default()
}

/// Constant-time (zero lookup-table, zero-branch) RFC 4648 base64/base64url sextet decoder.
/// Returns `0..=63` for valid chars, or `0xFF` for invalid chars (detectable via `(v & 0xC0) != 0`).
#[inline(always)]
fn decode_b64_sextet_ct(c: u8) -> u8 {
    let x = c as i32;
    let m_upper = ((b'A' as i32 - 1 - x) & (x - (b'Z' as i32 + 1))) >> 31;
    let m_lower = ((b'a' as i32 - 1 - x) & (x - (b'z' as i32 + 1))) >> 31;
    let m_digit = ((b'0' as i32 - 1 - x) & (x - (b'9' as i32 + 1))) >> 31;
    let d_dash = x ^ (b'-' as i32);
    let d_plus = x ^ (b'+' as i32);
    let m_62 = (((d_dash - 1) & !d_dash) | ((d_plus - 1) & !d_plus)) >> 31;
    let d_under = x ^ (b'_' as i32);
    let d_slash = x ^ (b'/' as i32);
    let m_63 = (((d_under - 1) & !d_under) | ((d_slash - 1) & !d_slash)) >> 31;

    let valid = m_upper | m_lower | m_digit | m_62 | m_63;
    let val = (m_upper & (x - b'A' as i32))
        | (m_lower & (x - b'a' as i32 + 26))
        | (m_digit & (x - b'0' as i32 + 52))
        | (m_62 & 62)
        | (m_63 & 63);
    ((val & valid) | (!valid & 0xFF)) as u8
}

/// Decodes RFC 4648 base64url (with optional `=` padding) into raw bytes.
pub fn decode_base64url(s: &str) -> Result<Vec<u8>, EmeError> {
    let trimmed = s.trim_end_matches('=');
    let bytes = trimmed.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(EmeError::InvalidKeyEncoding);
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut err = 0u8;
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        let b0 = decode_b64_sextet_ct(chunk[0]);
        let b1 = decode_b64_sextet_ct(chunk[1]);
        let b2 = decode_b64_sextet_ct(chunk[2]);
        let b3 = decode_b64_sextet_ct(chunk[3]);
        err |= b0 | b1 | b2 | b3;
        out.push((b0 << 2) | (b1 >> 4));
        out.push((b1 << 4) | (b2 >> 2));
        out.push((b2 << 6) | b3);
    }
    let rem = chunks.remainder();
    if rem.len() == 2 {
        let b0 = decode_b64_sextet_ct(rem[0]);
        let b1 = decode_b64_sextet_ct(rem[1]);
        err |= b0 | b1;
        out.push((b0 << 2) | (b1 >> 4));
    } else if rem.len() == 3 {
        let b0 = decode_b64_sextet_ct(rem[0]);
        let b1 = decode_b64_sextet_ct(rem[1]);
        let b2 = decode_b64_sextet_ct(rem[2]);
        err |= b0 | b1 | b2;
        out.push((b0 << 2) | (b1 >> 4));
        out.push((b1 << 4) | (b2 >> 2));
    }
    if (err & 0xC0) != 0 {
        return Err(EmeError::InvalidKeyEncoding);
    }
    Ok(out)
}

/// Zero-allocation, branchless stack decoder for 16-byte base64url keys/KIDs (22 unpadded chars).
#[inline]
fn decode_base64url_16_bytes(mut bytes: &[u8]) -> Result<[u8; 16], EmeError> {
    while let Some(&b'=') = bytes.last() {
        bytes = &bytes[..bytes.len() - 1];
    }
    if bytes.len() != 22 {
        return Err(EmeError::InvalidKeyEncoding);
    }
    let mut out = [0u8; 16];
    let mut err = 0u8;
    let mut di = 0usize;
    let mut si = 0usize;
    while si < 20 {
        let b0 = decode_b64_sextet_ct(bytes[si]);
        let b1 = decode_b64_sextet_ct(bytes[si + 1]);
        let b2 = decode_b64_sextet_ct(bytes[si + 2]);
        let b3 = decode_b64_sextet_ct(bytes[si + 3]);
        err |= b0 | b1 | b2 | b3;
        out[di] = (b0 << 2) | (b1 >> 4);
        out[di + 1] = (b1 << 4) | (b2 >> 2);
        out[di + 2] = (b2 << 6) | b3;
        si += 4;
        di += 3;
    }
    let b0 = decode_b64_sextet_ct(bytes[20]);
    let b1 = decode_b64_sextet_ct(bytes[21]);
    err |= b0 | b1;
    if (err & 0xC0) != 0 {
        return Err(EmeError::InvalidKeyEncoding);
    }
    out[15] = (b0 << 2) | (b1 >> 4);
    Ok(out)
}

/// Maximum allowed JSON container nesting depth in ClearKey license / initData payloads.
pub const MAX_JSON_DEPTH: usize = 64;

/// Container kind tracked on the iterative stack inside [`JsonCursor::skip_value`].
#[derive(Clone, Copy, Eq, PartialEq)]
enum JsonContainer {
    Object,
    Array,
}

/// Borrowed-first JSON byte slice to eliminate heap allocations & UTF-8 rescans for JWK tokens.
enum ParsedBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> ParsedBytes<'a> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s.as_slice(),
        }
    }
}

/// Minimal zero-dependency JSON cursor for ClearKey JWK license objects.
struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn expect(&mut self, ch: u8) -> Result<(), EmeError> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() == Some(ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(EmeError::InvalidLicenseJson("unexpected JSON token"))
        }
    }

    /// Parses a JSON string, borrowing directly from `self.bytes` with zero allocation and zero
    /// UTF-8 rescanning when unescaped (100% of standard ClearKey JWK fields).
    #[inline]
    fn parse_bytes(&mut self) -> Result<ParsedBytes<'a>, EmeError> {
        self.expect(b'"')?;
        let start = self.pos;
        let bytes = self.bytes;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b'"' {
                let slice = &bytes[start..self.pos];
                self.pos += 1;
                return Ok(ParsedBytes::Borrowed(slice));
            }
            if b == b'\\' {
                return self.parse_bytes_escaped_from(start);
            }
            if b < 0x20 {
                return Err(EmeError::InvalidLicenseJson("control char in JSON string"));
            }
            self.pos += 1;
        }
        Err(EmeError::InvalidLicenseJson("unterminated JSON string"))
    }

    #[cold]
    fn parse_bytes_escaped_from(&mut self, start: usize) -> Result<ParsedBytes<'a>, EmeError> {
        let mut out = Vec::with_capacity(self.pos - start + 8);
        out.extend_from_slice(&self.bytes[start..self.pos]);
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(ParsedBytes::Owned(out));
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(EmeError::InvalidLicenseJson("unterminated string escape"));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    _ => return Err(EmeError::InvalidLicenseJson("unsupported escape sequence")),
                }
            } else if b < 0x20 {
                return Err(EmeError::InvalidLicenseJson("control char in JSON string"));
            } else {
                out.push(b);
            }
        }
        Err(EmeError::InvalidLicenseJson("unterminated JSON string"))
    }

    /// Validates and skips a JSON string token without heap allocation.
    fn skip_string(&mut self) -> Result<(), EmeError> {
        self.expect(b'"')?;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(EmeError::InvalidLicenseJson("unterminated string escape"));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                if !matches!(esc, b'"' | b'\\' | b'/' | b'n' | b'r' | b't') {
                    return Err(EmeError::InvalidLicenseJson("unsupported escape sequence"));
                }
            } else if b < 0x20 {
                return Err(EmeError::InvalidLicenseJson("control char in JSON string"));
            }
        }
        Err(EmeError::InvalidLicenseJson("unterminated JSON string"))
    }

    /// Iteratively skips an arbitrary JSON value with a strict [`MAX_JSON_DEPTH`] bound
    /// and zero recursion (immune to call-stack overflow on deeply nested `[` / `{`).
    fn skip_value(&mut self) -> Result<(), EmeError> {
        let mut stack = [JsonContainer::Array; MAX_JSON_DEPTH];
        let mut depth = 0usize;

        loop {
            match self.peek() {
                Some(b'"') => self.skip_string()?,
                Some(b'{') => {
                    if depth >= MAX_JSON_DEPTH {
                        return Err(EmeError::InvalidLicenseJson("JSON nesting depth exceeded"));
                    }
                    self.pos += 1;
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                    } else {
                        stack[depth] = JsonContainer::Object;
                        depth += 1;
                        self.skip_string()?;
                        self.expect(b':')?;
                        continue;
                    }
                }
                Some(b'[') => {
                    if depth >= MAX_JSON_DEPTH {
                        return Err(EmeError::InvalidLicenseJson("JSON nesting depth exceeded"));
                    }
                    self.pos += 1;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                    } else {
                        stack[depth] = JsonContainer::Array;
                        depth += 1;
                        continue;
                    }
                }
                Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                    self.pos += 4;
                }
                Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                    self.pos += 5;
                }
                Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                    self.pos += 4;
                }
                Some(b'-' | b'0'..=b'9') => {
                    while self.pos < self.bytes.len()
                        && matches!(
                            self.bytes[self.pos],
                            b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                        )
                    {
                        self.pos += 1;
                    }
                }
                _ => return Err(EmeError::InvalidLicenseJson("unexpected JSON value")),
            }

            // Unwind completed containers or advance to next sibling item.
            loop {
                if depth == 0 {
                    return Ok(());
                }
                match stack[depth - 1] {
                    JsonContainer::Object => match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            self.skip_string()?;
                            self.expect(b':')?;
                            break;
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            depth -= 1;
                        }
                        _ => return Err(EmeError::InvalidLicenseJson("malformed object")),
                    },
                    JsonContainer::Array => match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                            break;
                        }
                        Some(b']') => {
                            self.pos += 1;
                            depth -= 1;
                        }
                        _ => return Err(EmeError::InvalidLicenseJson("malformed array")),
                    },
                }
            }
        }
    }
}

/// Parses a W3C EME ClearKey JSON license:
/// `{"keys":[{"kty":"oct","kid":"<b64url>","k":"<b64url>"}]}`.
pub fn parse_clearkey_license(json: &[u8]) -> Result<Vec<([u8; 16], [u8; 16])>, EmeError> {
    let mut cur = JsonCursor::new(json);
    cur.expect(b'{')?;
    let mut pairs: Option<Vec<([u8; 16], [u8; 16])>> = None;
    if cur.peek() != Some(b'}') {
        loop {
            let field = cur.parse_bytes()?;
            cur.expect(b':')?;
            if field.as_bytes() == b"keys" {
                cur.expect(b'[')?;
                let mut list = Vec::new();
                if cur.peek() != Some(b']') {
                    loop {
                        cur.expect(b'{')?;
                        let mut kty_ok = false;
                        let mut kid_raw: Option<ParsedBytes<'_>> = None;
                        let mut key_raw: Option<ParsedBytes<'_>> = None;
                        if cur.peek() != Some(b'}') {
                            loop {
                                let k = cur.parse_bytes()?;
                                cur.expect(b':')?;
                                match k.as_bytes() {
                                    b"kty" => {
                                        let v = cur.parse_bytes()?;
                                        kty_ok = v.as_bytes() == b"oct";
                                    }
                                    b"kid" => kid_raw = Some(cur.parse_bytes()?),
                                    b"k" => key_raw = Some(cur.parse_bytes()?),
                                    _ => cur.skip_value()?,
                                }
                                match cur.peek() {
                                    Some(b',') => cur.pos += 1,
                                    Some(b'}') => break,
                                    _ => return Err(EmeError::InvalidLicenseJson("malformed JWK entry")),
                                }
                            }
                        }
                        cur.expect(b'}')?;
                        if !kty_ok {
                            return Err(EmeError::InvalidLicenseJson("JWK kty must be 'oct'"));
                        }
                        let kid_s = kid_raw.ok_or(EmeError::InvalidLicenseJson("missing kid"))?;
                        let key_s = key_raw.ok_or(EmeError::InvalidLicenseJson("missing k"))?;
                        let kid_b = decode_base64url_16_bytes(kid_s.as_bytes())?;
                        let key_b = decode_base64url_16_bytes(key_s.as_bytes())?;
                        list.push((kid_b, key_b));
                        match cur.peek() {
                            Some(b',') => cur.pos += 1,
                            Some(b']') => break,
                            _ => return Err(EmeError::InvalidLicenseJson("malformed keys array")),
                        }
                    }
                }
                cur.expect(b']')?;
                pairs = Some(list);
            } else {
                cur.skip_value()?;
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => break,
                _ => return Err(EmeError::InvalidLicenseJson("malformed root object")),
            }
        }
    }
    cur.expect(b'}')?;
    cur.skip_ws();
    if cur.pos != cur.bytes.len() { return Err(EmeError::InvalidLicenseJson("trailing bytes after JSON")); }
    let result = pairs.ok_or(EmeError::InvalidLicenseJson("missing 'keys' array"))?;
    if result.is_empty() { return Err(EmeError::InvalidLicenseJson("empty 'keys' array")); }
    Ok(result)
}

/// Parses a ClearKey `"keyids"` initData JSON (`{"kids":["<b64url>", ...]}`).
fn parse_keyids_init_data(json: &[u8]) -> Result<Vec<[u8; 16]>, EmeError> {
    let mut cur = JsonCursor::new(json);
    cur.expect(b'{')?;
    let mut kids: Option<Vec<[u8; 16]>> = None;
    if cur.peek() != Some(b'}') {
        loop {
            let field = cur.parse_bytes()?;
            cur.expect(b':')?;
            if field.as_bytes() == b"kids" {
                cur.expect(b'[')?;
                let mut list = Vec::new();
                if cur.peek() != Some(b']') {
                    loop {
                        let s = cur.parse_bytes()?;
                        list.push(decode_base64url_16_bytes(s.as_bytes())?);
                        match cur.peek() {
                            Some(b',') => cur.pos += 1,
                            Some(b']') => break,
                            _ => return Err(EmeError::InvalidLicenseJson("malformed kids array")),
                        }
                    }
                }
                cur.expect(b']')?;
                kids = Some(list);
            } else {
                cur.skip_value()?;
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => break,
                _ => return Err(EmeError::InvalidLicenseJson("malformed keyids object")),
            }
        }
    }
    cur.expect(b'}')?;
    let list = kids.ok_or(EmeError::InvalidLicenseJson("missing 'kids' field"))?;
    if list.is_empty() {
        return Err(EmeError::InvalidLicenseJson("empty 'kids' field"));
    }
    Ok(list)
}

// ----------------------------------------------------------------------------
// Pure-Rust Constant-Time Loop-Vectorized Bitsliced FIPS-197 AES-128 & CTR (`cenc`)
// ----------------------------------------------------------------------------
//
// Zero lookup tables, zero secret-dependent branches, `#![no_std]`, `#![forbid(unsafe_code)]`.
// Uses the Boyar-Peralta (2012) depth-16 minimal-gate S-box circuit (32 AND + 83 XOR + 4 NOT)
// over loop-vectorized full-word bit-planes `[[[u64; N]; 8]; 16]`:
// - `for i in 0..N` inner loops auto-vectorize cleanly to 128-bit NEON (`eor.16b`/`and.16b`),
//   SSE2 (`pxor`/`pand`), or 256-bit AVX2 (`vpxor`/`vpand`) with ZERO register spills!
// - Zero `ShiftRows` shifts/masks (pure cell permutation).
// - Zero `MixColumns` bit-rotates (pure bit-plane XORs).
// - `N = 8` processes 512 AES blocks (8,192 bytes) per batch; `N = 1` processes 64 AES blocks
//   (1,024 bytes) for medium spans; `u16` single-block bitsliced engine handles `encrypt_block`,
//   constant-time key expansion (`SubWord`), and `< 1,024`-byte tails.

/// FIPS-197 AES-128 round constants (rounds 1..=10).
const AES_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// Constant-time 1-bit mask broadcast (`0 -> 0`, `1 -> !0`).
#[inline(always)]
const fn splat_bit_u64(bit: u8) -> u64 {
    0u64.wrapping_sub((bit & 1) as u64)
}

/// Boyar-Peralta (2012) depth-16 constant-time bitsliced AES S-box on a single `u16` block.
#[inline]
fn sub_bytes_u16(q: &mut [u16; 8]) {
    let (x0, x1, x2, x3, x4, x5, x6, x7) = (q[7], q[6], q[5], q[4], q[3], q[2], q[1], q[0]);
    let y14 = x3 ^ x5;
    let y13 = x0 ^ x6;
    let y9 = x0 ^ x3;
    let y8 = x0 ^ x5;
    let t0 = x1 ^ x2;
    let y1 = t0 ^ x7;
    let y4 = y1 ^ x3;
    let y12 = y13 ^ y14;
    let y2 = y1 ^ x0;
    let y5 = y1 ^ x6;
    let y3 = y5 ^ y8;
    let t1 = x4 ^ y12;
    let y15 = t1 ^ x5;
    let y20 = t1 ^ x1;
    let y6 = y15 ^ x7;
    let y10 = y15 ^ t0;
    let y11 = y20 ^ y9;
    let y7 = x7 ^ y11;
    let y17 = y10 ^ y11;
    let y19 = y10 ^ y8;
    let y16 = t0 ^ y11;
    let y21 = y13 ^ y16;
    let y18 = x0 ^ y16;

    let t2 = y12 & y15;
    let t3 = y3 & y6;
    let t4 = t3 ^ t2;
    let t5 = y4 & x7;
    let t6 = t5 ^ t2;
    let t7 = y13 & y16;
    let t8 = y5 & y1;
    let t9 = t8 ^ t7;
    let t10 = y2 & y7;
    let t11 = t10 ^ t7;
    let t12 = y9 & y11;
    let t13 = y14 & y17;
    let t14 = t13 ^ t12;
    let t15 = y8 & y10;
    let t16 = t15 ^ t12;
    let t17 = t4 ^ y20;
    let t18 = t6 ^ t16;
    let t19 = t9 ^ t14;
    let t20 = t11 ^ t16;
    let t21 = t17 ^ t14;
    let t22 = t18 ^ y19;
    let t23 = t19 ^ y21;
    let t24 = t20 ^ y18;
    let t25 = t21 ^ t22;
    let t26 = t21 & t23;
    let t27 = t24 ^ t26;
    let t28 = t25 & t27;
    let t29 = t28 ^ t22;
    let t30 = t23 ^ t24;
    let t31 = t22 ^ t26;
    let t32 = t31 & t30;
    let t33 = t32 ^ t24;
    let t34 = t23 ^ t33;
    let t35 = t27 ^ t33;
    let t36 = t24 & t35;
    let t37 = t36 ^ t34;
    let t38 = t27 ^ t36;
    let t39 = t29 & t38;
    let t40 = t25 ^ t39;
    let t41 = t40 ^ t37;
    let t42 = t29 ^ t33;
    let t43 = t29 ^ t40;
    let t44 = t33 ^ t37;
    let t45 = t42 ^ t41;

    let z0 = t44 & y15;
    let z1 = t37 & y6;
    let z2 = t33 & x7;
    let z3 = t43 & y16;
    let z4 = t40 & y1;
    let z5 = t29 & y7;
    let z6 = t42 & y11;
    let z7 = t45 & y17;
    let z8 = t41 & y10;
    let z9 = t44 & y12;
    let z10 = t37 & y3;
    let z11 = t33 & y4;
    let z12 = t43 & y13;
    let z13 = t40 & y5;
    let z14 = t29 & y2;
    let z15 = t42 & y9;
    let z16 = t45 & y14;
    let z17 = t41 & y8;

    let t46 = z15 ^ z16;
    let t47 = z10 ^ z11;
    let t48 = z5 ^ z13;
    let t49 = z9 ^ z10;
    let t50 = z2 ^ z12;
    let t51 = z2 ^ z5;
    let t52 = z7 ^ z8;
    let t53 = z0 ^ z3;
    let t54 = z6 ^ z7;
    let t55 = z16 ^ z17;
    let t56 = z12 ^ t48;
    let t57 = t50 ^ t53;
    let t58 = z4 ^ t46;
    let t59 = z3 ^ t54;
    let t60 = t46 ^ t57;
    let t61 = z14 ^ t57;
    let t62 = t52 ^ t58;
    let t63 = t49 ^ t58;
    let t64 = z4 ^ t59;
    let t65 = t61 ^ t62;
    let t66 = z1 ^ t63;
    let s0 = t59 ^ t63;
    let s6 = !(t56 ^ t62);
    let s7 = !(t48 ^ t60);
    let t67 = t64 ^ t65;
    let s3 = t53 ^ t66;
    let s4 = t51 ^ t66;
    let s5 = t47 ^ t65;
    let s1 = !(t64 ^ s3);
    let s2 = !(t55 ^ t67);

    *q = [s7, s6, s5, s4, s3, s2, s1, s0];
}

/// Four-row bitsliced state (`4 rows × 4 cols × 8 bit-planes × N u64 lanes = N * 64 blocks`).
/// Splitting the 4 rows into disjoint struct fields allows zero-copy `ShiftRows` via modular
/// column indexing across all 10 rounds without any `unsafe` code or memory copies.
struct BitsliceState<const N: usize> {
    r0: [[[u64; N]; 8]; 4],
    r1: [[[u64; N]; 8]; 4],
    r2: [[[u64; N]; 8]; 4],
    r3: [[[u64; N]; 8]; 4],
}

impl<const N: usize> BitsliceState<N> {
    #[inline]
    fn zeroed() -> Self {
        Self {
            r0: [[[0u64; N]; 8]; 4],
            r1: [[[0u64; N]; 8]; 4],
            r2: [[[0u64; N]; 8]; 4],
            r3: [[[0u64; N]; 8]; 4],
        }
    }
}

/// Boyar-Peralta (2012) depth-16 constant-time bitsliced AES S-box over `N` contiguous `u64` lanes.
/// When `APPLY_AFFINE == false`, omits the 4 NOT gates (outputting `S(x) ^ 0x63`) so the affine
/// constant is folded into the round keys (`MixColumns([0x63; 4]) == [0x63; 4]`) for zero extra ops.
#[inline(never)]
fn sub_bytes_lanes<const N: usize, const APPLY_AFFINE: bool>(q: &mut [[u64; N]; 8]) {
    let [q0, q1, q2, q3, q4, q5, q6, q7] = q;
    for i in 0..N {
        let x0 = q7[i];
        let x1 = q6[i];
        let x2 = q5[i];
        let x3 = q4[i];
        let x4 = q3[i];
        let x5 = q2[i];
        let x6 = q1[i];
        let x7 = q0[i];

        let y14 = x3 ^ x5;
        let y13 = x0 ^ x6;
        let y9 = x0 ^ x3;
        let y8 = x0 ^ x5;
        let t0 = x1 ^ x2;
        let y1 = t0 ^ x7;
        let y4 = y1 ^ x3;
        let y12 = y13 ^ y14;
        let y2 = y1 ^ x0;
        let y5 = y1 ^ x6;
        let y3 = y5 ^ y8;
        let t1 = x4 ^ y12;
        let y15 = t1 ^ x5;
        let y20 = t1 ^ x1;
        let y6 = y15 ^ x7;
        let y10 = y15 ^ t0;
        let y11 = y20 ^ y9;
        let y7 = x7 ^ y11;
        let y17 = y10 ^ y11;
        let y19 = y10 ^ y8;
        let y16 = t0 ^ y11;
        let y21 = y13 ^ y16;
        let y18 = x0 ^ y16;

        let t2 = y12 & y15;
        let t3 = y3 & y6;
        let t4 = t3 ^ t2;
        let t5 = y4 & x7;
        let t6 = t5 ^ t2;
        let t7 = y13 & y16;
        let t8 = y5 & y1;
        let t9 = t8 ^ t7;
        let t10 = y2 & y7;
        let t11 = t10 ^ t7;
        let t12 = y9 & y11;
        let t13 = y14 & y17;
        let t14 = t13 ^ t12;
        let t15 = y8 & y10;
        let t16 = t15 ^ t12;
        let t17 = t4 ^ y20;
        let t18 = t6 ^ t16;
        let t19 = t9 ^ t14;
        let t20 = t11 ^ t16;
        let t21 = t17 ^ t14;
        let t22 = t18 ^ y19;
        let t23 = t19 ^ y21;
        let t24 = t20 ^ y18;
        let t25 = t21 ^ t22;
        let t26 = t21 & t23;
        let t27 = t24 ^ t26;
        let t28 = t25 & t27;
        let t29 = t28 ^ t22;
        let t30 = t23 ^ t24;
        let t31 = t22 ^ t26;
        let t32 = t31 & t30;
        let t33 = t32 ^ t24;
        let t34 = t23 ^ t33;
        let t35 = t27 ^ t33;
        let t36 = t24 & t35;
        let t37 = t36 ^ t34;
        let t38 = t27 ^ t36;
        let t39 = t29 & t38;
        let t40 = t25 ^ t39;
        let t41 = t40 ^ t37;
        let t42 = t29 ^ t33;
        let t43 = t29 ^ t40;
        let t44 = t33 ^ t37;
        let t45 = t42 ^ t41;

        let z0 = t44 & y15;
        let z1 = t37 & y6;
        let z2 = t33 & x7;
        let z3 = t43 & y16;
        let z4 = t40 & y1;
        let z5 = t29 & y7;
        let z6 = t42 & y11;
        let z7 = t45 & y17;
        let z8 = t41 & y10;
        let z9 = t44 & y12;
        let z10 = t37 & y3;
        let z11 = t33 & y4;
        let z12 = t43 & y13;
        let z13 = t40 & y5;
        let z14 = t29 & y2;
        let z15 = t42 & y9;
        let z16 = t45 & y14;
        let z17 = t41 & y8;

        let t46 = z15 ^ z16;
        let t47 = z10 ^ z11;
        let t48 = z5 ^ z13;
        let t49 = z9 ^ z10;
        let t50 = z2 ^ z12;
        let t51 = z2 ^ z5;
        let t52 = z7 ^ z8;
        let t53 = z0 ^ z3;
        let t54 = z6 ^ z7;
        let t55 = z16 ^ z17;
        let t56 = z12 ^ t48;
        let t57 = t50 ^ t53;
        let t58 = z4 ^ t46;
        let t59 = z3 ^ t54;
        let t60 = t46 ^ t57;
        let t61 = z14 ^ t57;
        let t62 = t52 ^ t58;
        let t63 = t49 ^ t58;
        let t64 = z4 ^ t59;
        let t65 = t61 ^ t62;
        let t66 = z1 ^ t63;
        let s0 = t59 ^ t63;
        let t67 = t64 ^ t65;
        let s3 = t53 ^ t66;
        let s4 = t51 ^ t66;
        let s5 = t47 ^ t65;
        let (s1, s2, s6, s7) = if APPLY_AFFINE {
            (!(t64 ^ s3), !(t55 ^ t67), !(t56 ^ t62), !(t48 ^ t60))
        } else {
            (t64 ^ s3, t55 ^ t67, t56 ^ t62, t48 ^ t60)
        };

        q7[i] = s0;
        q6[i] = s1;
        q5[i] = s2;
        q4[i] = s3;
        q3[i] = s4;
        q2[i] = s5;
        q1[i] = s6;
        q0[i] = s7;
    }
}

/// Zero-spill loop-vectorized `AddRoundKey` on one cell (`q[b][i] ^= rk_bit`).
#[inline]
fn add_round_key_cell<const N: usize>(q: &mut [[u64; N]; 8], byte: u8) {
    for b in 0..8 {
        let mask = splat_bit_u64(byte >> b);
        for i in 0..N {
            q[b][i] ^= mask;
        }
    }
}

/// Zero-spill loop-vectorized `MixColumns` on one 4-byte column (peak <= 14 live vector regs).
/// Kept separate from `AddRoundKey` so ARM64/NEON holds every bit-plane in registers with zero spills.
#[inline(never)]
fn mix_column_lanes<const N: usize>(
    c0: &mut [[u64; N]; 8],
    c1: &mut [[u64; N]; 8],
    c2: &mut [[u64; N]; 8],
    c3: &mut [[u64; N]; 8],
) {
    for i in 0..N {
        let (a7, b7, d7, e7) = (c0[7][i], c1[7][i], c2[7][i], c3[7][i]);
        let (t0_7, t1_7, t2_7, t3_7) = (a7 ^ b7, b7 ^ d7, d7 ^ e7, e7 ^ a7);

        let (a0, b0, d0, e0) = (c0[0][i], c1[0][i], c2[0][i], c3[0][i]);
        let (mut pt0, mut pt1, mut pt2, mut pt3) = (a0 ^ b0, b0 ^ d0, d0 ^ e0, e0 ^ a0);
        c0[0][i] = b0 ^ pt2 ^ t0_7;
        c1[0][i] = a0 ^ pt2 ^ t1_7;
        c2[0][i] = e0 ^ pt0 ^ t2_7;
        c3[0][i] = d0 ^ pt0 ^ t3_7;

        let (a, b, d, e) = (c0[1][i], c1[1][i], c2[1][i], c3[1][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[1][i] = b ^ nt2 ^ pt0 ^ t0_7;
        c1[1][i] = a ^ nt2 ^ pt1 ^ t1_7;
        c2[1][i] = e ^ nt0 ^ pt2 ^ t2_7;
        c3[1][i] = d ^ nt0 ^ pt3 ^ t3_7;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        let (a, b, d, e) = (c0[2][i], c1[2][i], c2[2][i], c3[2][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[2][i] = b ^ nt2 ^ pt0;
        c1[2][i] = a ^ nt2 ^ pt1;
        c2[2][i] = e ^ nt0 ^ pt2;
        c3[2][i] = d ^ nt0 ^ pt3;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        let (a, b, d, e) = (c0[3][i], c1[3][i], c2[3][i], c3[3][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[3][i] = b ^ nt2 ^ pt0 ^ t0_7;
        c1[3][i] = a ^ nt2 ^ pt1 ^ t1_7;
        c2[3][i] = e ^ nt0 ^ pt2 ^ t2_7;
        c3[3][i] = d ^ nt0 ^ pt3 ^ t3_7;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        let (a, b, d, e) = (c0[4][i], c1[4][i], c2[4][i], c3[4][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[4][i] = b ^ nt2 ^ pt0 ^ t0_7;
        c1[4][i] = a ^ nt2 ^ pt1 ^ t1_7;
        c2[4][i] = e ^ nt0 ^ pt2 ^ t2_7;
        c3[4][i] = d ^ nt0 ^ pt3 ^ t3_7;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        let (a, b, d, e) = (c0[5][i], c1[5][i], c2[5][i], c3[5][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[5][i] = b ^ nt2 ^ pt0;
        c1[5][i] = a ^ nt2 ^ pt1;
        c2[5][i] = e ^ nt0 ^ pt2;
        c3[5][i] = d ^ nt0 ^ pt3;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        let (a, b, d, e) = (c0[6][i], c1[6][i], c2[6][i], c3[6][i]);
        let (nt0, nt1, nt2, nt3) = (a ^ b, b ^ d, d ^ e, e ^ a);
        c0[6][i] = b ^ nt2 ^ pt0;
        c1[6][i] = a ^ nt2 ^ pt1;
        c2[6][i] = e ^ nt0 ^ pt2;
        c3[6][i] = d ^ nt0 ^ pt3;
        pt0 = nt0; pt1 = nt1; pt2 = nt2; pt3 = nt3;

        c0[7][i] = b7 ^ t2_7 ^ pt0;
        c1[7][i] = a7 ^ t2_7 ^ pt1;
        c2[7][i] = e7 ^ t0_7 ^ pt2;
        c3[7][i] = d7 ^ t0_7 ^ pt3;
    }
}

/// Executes rounds 1..=10 of FIPS-197 AES-128 in-place (general unaligned path; round 0 ARK is
/// fused into `pack_ctr_ark0_lanes`, final ShiftRows permutation is `sh = 10 mod 4 = 2`).
fn aes128_rounds_lanes<const N: usize>(
    state: &mut BitsliceState<N>,
    rk_no_affine: &[[u8; 16]; 11],
) {
    for round in 1..10 {
        for c in 0..4 {
            sub_bytes_lanes::<N, false>(&mut state.r0[c]);
            sub_bytes_lanes::<N, false>(&mut state.r1[c]);
            sub_bytes_lanes::<N, false>(&mut state.r2[c]);
            sub_bytes_lanes::<N, false>(&mut state.r3[c]);
        }
        let rk = &rk_no_affine[round];
        for c in 0..4 {
            let base = c * 4;
            let c1 = (c + round) & 3;
            let c2 = (c + (round << 1)) & 3;
            let c3 = (c + round * 3) & 3;
            mix_column_lanes(
                &mut state.r0[c],
                &mut state.r1[c1],
                &mut state.r2[c2],
                &mut state.r3[c3],
            );
            add_round_key_cell(&mut state.r0[c], rk[base]);
            add_round_key_cell(&mut state.r1[c1], rk[base + 1]);
            add_round_key_cell(&mut state.r2[c2], rk[base + 2]);
            add_round_key_cell(&mut state.r3[c3], rk[base + 3]);
        }
    }
    // Final round 10: affine-free SubBytes + AddRoundKey(10 ^ 0x63) at `sh = 2`.
    let rk10 = &rk_no_affine[10];
    for c in 0..4 {
        let base = c * 4;
        let c2 = (c + 2) & 3;
        sub_bytes_lanes::<N, false>(&mut state.r0[c]);
        add_round_key_cell(&mut state.r0[c], rk10[base]);
        sub_bytes_lanes::<N, false>(&mut state.r1[c2]);
        add_round_key_cell(&mut state.r1[c2], rk10[base + 1]);
        sub_bytes_lanes::<N, false>(&mut state.r2[c]);
        add_round_key_cell(&mut state.r2[c], rk10[base + 2]);
        sub_bytes_lanes::<N, false>(&mut state.r3[c2]);
        add_round_key_cell(&mut state.r3[c2], rk10[base + 3]);
    }
}

/// Executes Round 2 `MixColumns + ARK2` through Round 10 after 2-round CTR constant-prefix
/// collapse (`pack_ctr_2rounds_collapsed`). Final ShiftRows permutation is `sh = 9 mod 4 = 1`.
fn aes128_rounds_from_r2_mixcol<const N: usize>(
    state: &mut BitsliceState<N>,
    rk_no_affine: &[[u8; 16]; 11],
) {
    // Round 2 MixColumns + ARK2 at ShiftRows shift = 1.
    let rk2 = &rk_no_affine[2];
    for c in 0..4 {
        let base = c * 4;
        let c1 = (c + 1) & 3;
        let c2 = (c + 2) & 3;
        let c3 = (c + 3) & 3;
        mix_column_lanes(
            &mut state.r0[c],
            &mut state.r1[c1],
            &mut state.r2[c2],
            &mut state.r3[c3],
        );
        add_round_key_cell(&mut state.r0[c], rk2[base]);
        add_round_key_cell(&mut state.r1[c1], rk2[base + 1]);
        add_round_key_cell(&mut state.r2[c2], rk2[base + 2]);
        add_round_key_cell(&mut state.r3[c3], rk2[base + 3]);
    }

    // Rounds 3..=9 (`sh = round - 1`).
    for round in 3..10 {
        for c in 0..4 {
            sub_bytes_lanes::<N, false>(&mut state.r0[c]);
            sub_bytes_lanes::<N, false>(&mut state.r1[c]);
            sub_bytes_lanes::<N, false>(&mut state.r2[c]);
            sub_bytes_lanes::<N, false>(&mut state.r3[c]);
        }
        let sh = round - 1;
        let rk = &rk_no_affine[round];
        for c in 0..4 {
            let base = c * 4;
            let c1 = (c + sh) & 3;
            let c2 = (c + (sh << 1)) & 3;
            let c3 = (c + sh * 3) & 3;
            mix_column_lanes(
                &mut state.r0[c],
                &mut state.r1[c1],
                &mut state.r2[c2],
                &mut state.r3[c3],
            );
            add_round_key_cell(&mut state.r0[c], rk[base]);
            add_round_key_cell(&mut state.r1[c1], rk[base + 1]);
            add_round_key_cell(&mut state.r2[c2], rk[base + 2]);
            add_round_key_cell(&mut state.r3[c3], rk[base + 3]);
        }
    }

    // Final round 10: affine-free SubBytes + AddRoundKey(10 ^ 0x63) at `sh = 9 mod 4 = 1`.
    let rk10 = &rk_no_affine[10];
    for c in 0..4 {
        let base = c * 4;
        let c1 = (c + 1) & 3;
        let c2 = (c + 2) & 3;
        let c3 = (c + 3) & 3;
        sub_bytes_lanes::<N, false>(&mut state.r0[c]);
        add_round_key_cell(&mut state.r0[c], rk10[base]);
        sub_bytes_lanes::<N, false>(&mut state.r1[c1]);
        add_round_key_cell(&mut state.r1[c1], rk10[base + 1]);
        sub_bytes_lanes::<N, false>(&mut state.r2[c2]);
        add_round_key_cell(&mut state.r2[c2], rk10[base + 2]);
        sub_bytes_lanes::<N, false>(&mut state.r3[c3]);
        add_round_key_cell(&mut state.r3[c3], rk10[base + 3]);
    }
}

/// 8×8 bit-matrix transpose in 15 SWAR ops (Hacker's Delight §7-3, self-inverse).
#[inline(always)]
fn transpose_8x8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Constant-time 4-byte `SubWord` using `transpose_8x8` + bitsliced S-box (zero lookup tables).
#[inline]
fn sub_word_ct(word: [u8; 4]) -> [u8; 4] {
    let packed = transpose_8x8(u64::from_le_bytes([
        word[0], word[1], word[2], word[3], 0, 0, 0, 0,
    ]))
    .to_le_bytes();
    let mut q = [
        packed[0] as u16,
        packed[1] as u16,
        packed[2] as u16,
        packed[3] as u16,
        packed[4] as u16,
        packed[5] as u16,
        packed[6] as u16,
        packed[7] as u16,
    ];
    sub_bytes_u16(&mut q);
    let out = transpose_8x8(u64::from_le_bytes([
        q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8,
        q[4] as u8, q[5] as u8, q[6] as u8, q[7] as u8,
    ]))
    .to_le_bytes();
    [out[0], out[1], out[2], out[3]]
}

/// Packs one column-major 16-byte AES block into row-major `[u16; 8]` bit-planes.
#[inline]
fn pack_block_u16(block: &[u8; 16]) -> [u16; 8] {
    let lo = transpose_8x8(u64::from_le_bytes([
        block[0], block[4], block[8], block[12],
        block[1], block[5], block[9], block[13],
    ]))
    .to_le_bytes();
    let hi = transpose_8x8(u64::from_le_bytes([
        block[2], block[6], block[10], block[14],
        block[3], block[7], block[11], block[15],
    ]))
    .to_le_bytes();
    let mut q = [0u16; 8];
    for b in 0..8 {
        q[b] = (lo[b] as u16) | ((hi[b] as u16) << 8);
    }
    q
}

/// Unpacks row-major `[u16; 8]` bit-planes back into a column-major 16-byte AES block.
#[inline]
fn unpack_block_u16(q: &[u16; 8]) -> [u8; 16] {
    let lo = transpose_8x8(u64::from_le_bytes([
        q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8,
        q[4] as u8, q[5] as u8, q[6] as u8, q[7] as u8,
    ]))
    .to_le_bytes();
    let hi = transpose_8x8(u64::from_le_bytes([
        (q[0] >> 8) as u8, (q[1] >> 8) as u8, (q[2] >> 8) as u8, (q[3] >> 8) as u8,
        (q[4] >> 8) as u8, (q[5] >> 8) as u8, (q[6] >> 8) as u8, (q[7] >> 8) as u8,
    ]))
    .to_le_bytes();
    [
        lo[0], lo[4], hi[0], hi[4],
        lo[1], lo[5], hi[1], hi[5],
        lo[2], lo[6], hi[2], hi[6],
        lo[3], lo[7], hi[3], hi[7],
    ]
}

/// Single-block `ShiftRows` on row-major `u16` bit-plane.
#[inline(always)]
fn shift_rows_u16(x: u16) -> u16 {
    (x & 0x000F)
        | ((x & 0x00E0) >> 1) | ((x & 0x0010) << 3)
        | ((x & 0x0C00) >> 2) | ((x & 0x0300) << 2)
        | ((x & 0x8000) >> 3) | ((x & 0x7000) << 1)
}

/// Single-block `MixColumns` on row-major `[u16; 8]` bit-planes.
#[inline(always)]
fn mix_columns_u16(q: &mut [u16; 8]) {
    let r1 = core::array::from_fn::<u16, 8, _>(|b| q[b].rotate_right(4));
    let s = core::array::from_fn::<u16, 8, _>(|b| q[b] ^ r1[b]);
    q[0] = s[7] ^ r1[0] ^ s[0].rotate_right(8);
    q[1] = s[0] ^ s[7] ^ r1[1] ^ s[1].rotate_right(8);
    q[2] = s[1] ^ r1[2] ^ s[2].rotate_right(8);
    q[3] = s[2] ^ s[7] ^ r1[3] ^ s[3].rotate_right(8);
    q[4] = s[3] ^ s[7] ^ r1[4] ^ s[4].rotate_right(8);
    q[5] = s[4] ^ r1[5] ^ s[5].rotate_right(8);
    q[6] = s[5] ^ r1[6] ^ s[6].rotate_right(8);
    q[7] = s[6] ^ r1[7] ^ s[7].rotate_right(8);
}

/// Computes all 8 bit-planes of 64 consecutive bytes `low0, low0+1, ..., low0+63 (mod 256)`
/// in O(1) using direct bit-rotates (zero transposes), XORed with round-key byte `rk_byte`.
#[inline(always)]
fn ctr_low_byte_planes_64(low0: u8, rk_byte: u8) -> [u64; 8] {
    let rem6 = (low0 & 63) as u32;
    let init6 = splat_bit_u64(low0 >> 6);
    let p6 = if rem6 == 0 {
        init6
    } else {
        let low_mask = (1u64 << (64 - rem6)) - 1;
        init6 ^ !low_mask
    };

    let rem7 = (low0 & 127) as u32;
    let init7 = splat_bit_u64(low0 >> 7);
    let p7 = if rem7 <= 64 {
        init7
    } else {
        let low_mask = (1u64 << (128 - rem7)) - 1;
        init7 ^ !low_mask
    };

    [
        0xAAAA_AAAA_AAAA_AAAAu64.rotate_right((low0 & 1) as u32) ^ splat_bit_u64(rk_byte),
        0xCCCC_CCCC_CCCC_CCCCu64.rotate_right((low0 & 3) as u32) ^ splat_bit_u64(rk_byte >> 1),
        0xF0F0_F0F0_F0F0_F0F0u64.rotate_right((low0 & 7) as u32) ^ splat_bit_u64(rk_byte >> 2),
        0xFF00_FF00_FF00_FF00u64.rotate_right((low0 & 15) as u32) ^ splat_bit_u64(rk_byte >> 3),
        0xFFFF_0000_FFFF_0000u64.rotate_right((low0 & 31) as u32) ^ splat_bit_u64(rk_byte >> 4),
        0xFFFF_FFFF_0000_0000u64.rotate_right(rem6) ^ splat_bit_u64(rk_byte >> 5),
        p6 ^ splat_bit_u64(rk_byte >> 6),
        p7 ^ splat_bit_u64(rk_byte >> 7),
    ]
}

/// Advances a CTR counter block by 64 (`CENC64` wraps lower 64 bits; `!CENC64` wraps full 128 bits).
#[inline(always)]
fn add_ctr_64<const CENC64: bool>(ctr: [u8; 16]) -> [u8; 16] {
    if CENC64 {
        let mut out = ctr;
        let lo = u64::from_be_bytes([
            ctr[8], ctr[9], ctr[10], ctr[11], ctr[12], ctr[13], ctr[14], ctr[15],
        ])
        .wrapping_add(64);
        out[8..16].copy_from_slice(&lo.to_be_bytes());
        out
    } else {
        u128::from_be_bytes(ctr).wrapping_add(64).to_be_bytes()
    }
}

/// Packs `N * 64` consecutive CTR counter blocks into `BitsliceState<N>` with fused `AddRoundKey(0)`
/// in O(1) per lane (zero transposes even across byte-15 carries!).
#[inline]
fn pack_ctr_ark0_lanes<const N: usize, const CENC64: bool>(
    state: &mut BitsliceState<N>,
    mut ctr: [u8; 16],
    rk0: &[u8; 16],
) -> [u8; 16] {
    for lane in 0..N {
        let c0 = ctr;
        let c_next = add_ctr_64::<CENC64>(c0);
        ctr = c_next;

        let low0 = c0[15];
        if low0 <= 192 {
            // No carry into bytes 0..15 across all 64 blocks.
            for c in 0..4 {
                let base = c * 4;
                let v0 = c0[base] ^ rk0[base];
                let v1 = c0[base + 1] ^ rk0[base + 1];
                let v2 = c0[base + 2] ^ rk0[base + 2];
                for b in 0..8 {
                    state.r0[c][b][lane] = splat_bit_u64(v0 >> b);
                    state.r1[c][b][lane] = splat_bit_u64(v1 >> b);
                    state.r2[c][b][lane] = splat_bit_u64(v2 >> b);
                }
                if c < 3 {
                    let v3 = c0[base + 3] ^ rk0[base + 3];
                    for b in 0..8 {
                        state.r3[c][b][lane] = splat_bit_u64(v3 >> b);
                    }
                }
            }
        } else {
            // Single carry occurs at block k = 256 - low0 (1 <= k <= 63).
            let k = 256u32 - (low0 as u32);
            let low_mask = (1u64 << k) - 1;
            let hi_mask = !low_mask;
            let split_plane = |a: u8, b_val: u8, bit: usize| -> u64 {
                (splat_bit_u64(a >> bit) & low_mask) | (splat_bit_u64(b_val >> bit) & hi_mask)
            };
            for c in 0..4 {
                let base = c * 4;
                let (a0, n0) = (c0[base] ^ rk0[base], c_next[base] ^ rk0[base]);
                let (a1, n1) = (c0[base + 1] ^ rk0[base + 1], c_next[base + 1] ^ rk0[base + 1]);
                let (a2, n2) = (c0[base + 2] ^ rk0[base + 2], c_next[base + 2] ^ rk0[base + 2]);
                for b in 0..8 {
                    state.r0[c][b][lane] = split_plane(a0, n0, b);
                    state.r1[c][b][lane] = split_plane(a1, n1, b);
                    state.r2[c][b][lane] = split_plane(a2, n2, b);
                }
                if c < 3 {
                    let (a3, n3) = (c0[base + 3] ^ rk0[base + 3], c_next[base + 3] ^ rk0[base + 3]);
                    for b in 0..8 {
                        state.r3[c][b][lane] = split_plane(a3, n3, b);
                    }
                }
            }
        }

        // Byte 15 (col 3, row 3): O(1) bit-plane generation for 64 consecutive values.
        let p15 = ctr_low_byte_planes_64(low0, rk0[15]);
        for b in 0..8 {
            state.r3[3][b][lane] = p15[b];
        }
    }
    ctr
}

/// Vectorized 3-stage in-place bit-plane transpose across `N` contiguous `u64` lanes.
/// Converts 8 bit-planes `q[0..8][i]` (64 blocks × 1 bit each) into 8 byte-packed words
/// `w[0..8][i]` where byte `g` (`0..8`) of `w[r][i]` is the complete byte for block `8*g + r`.
/// The straight-line `for i in 0..N` loop auto-vectorizes cleanly to NEON/SSE2/AVX2!
#[inline(never)]
fn transpose_cell_lanes<const N: usize>(q: &mut [[u64; N]; 8]) {
    let [w0, w1, w2, w3, w4, w5, w6, w7] = q;
    for i in 0..N {
        let mut a0 = w0[i];
        let mut a1 = w1[i];
        let mut a2 = w2[i];
        let mut a3 = w3[i];
        let mut a4 = w4[i];
        let mut a5 = w5[i];
        let mut a6 = w6[i];
        let mut a7 = w7[i];

        // Stage 1: swap odd/even bits (1-bit stride)
        let t = ((a0 >> 1) ^ a1) & 0x5555_5555_5555_5555; a1 ^= t; a0 ^= t << 1;
        let t = ((a2 >> 1) ^ a3) & 0x5555_5555_5555_5555; a3 ^= t; a2 ^= t << 1;
        let t = ((a4 >> 1) ^ a5) & 0x5555_5555_5555_5555; a5 ^= t; a4 ^= t << 1;
        let t = ((a6 >> 1) ^ a7) & 0x5555_5555_5555_5555; a7 ^= t; a6 ^= t << 1;

        // Stage 2: swap 2-bit pairs (2-bit stride)
        let t = ((a0 >> 2) ^ a2) & 0x3333_3333_3333_3333; a2 ^= t; a0 ^= t << 2;
        let t = ((a1 >> 2) ^ a3) & 0x3333_3333_3333_3333; a3 ^= t; a1 ^= t << 2;
        let t = ((a4 >> 2) ^ a6) & 0x3333_3333_3333_3333; a6 ^= t; a4 ^= t << 2;
        let t = ((a5 >> 2) ^ a7) & 0x3333_3333_3333_3333; a7 ^= t; a5 ^= t << 2;

        // Stage 3: swap 4-bit nibbles (4-bit stride)
        let t = ((a0 >> 4) ^ a4) & 0x0F0F_0F0F_0F0F_0F0F; a4 ^= t; a0 ^= t << 4;
        let t = ((a1 >> 4) ^ a5) & 0x0F0F_0F0F_0F0F_0F0F; a5 ^= t; a1 ^= t << 4;
        let t = ((a2 >> 4) ^ a6) & 0x0F0F_0F0F_0F0F_0F0F; a6 ^= t; a2 ^= t << 4;
        let t = ((a3 >> 4) ^ a7) & 0x0F0F_0F0F_0F0F_0F0F; a7 ^= t; a3 ^= t << 4;

        w0[i] = a0;
        w1[i] = a1;
        w2[i] = a2;
        w3[i] = a3;
        w4[i] = a4;
        w5[i] = a5;
        w6[i] = a6;
        w7[i] = a7;
    }
}

/// Unpacks `N * 64` bitsliced keystream blocks from final round-10 permuted `BitsliceState<N>`
/// using SIMD-vectorized bit-plane transpose, loading each cell word once into registers (`r` outer)
/// and XORing word-wide (`u64`) into `dst`.
#[inline(never)]
fn unpack_xor_lanes<const N: usize, const FINAL_SHIFT: usize>(
    state: &mut BitsliceState<N>,
    dst: &mut [u8],
) {
    debug_assert!(dst.len() >= N * 1024);
    for c in 0..4 {
        transpose_cell_lanes(&mut state.r0[c]);
        transpose_cell_lanes(&mut state.r1[c]);
        transpose_cell_lanes(&mut state.r2[c]);
        transpose_cell_lanes(&mut state.r3[c]);
    }

    let c1_0 = FINAL_SHIFT & 3;
    let c2_0 = (FINAL_SHIFT * 2) & 3;
    let c3_0 = (FINAL_SHIFT * 3) & 3;
    let c1_1 = (1 + FINAL_SHIFT) & 3;
    let c2_1 = (1 + FINAL_SHIFT * 2) & 3;
    let c3_1 = (1 + FINAL_SHIFT * 3) & 3;
    let c1_2 = (2 + FINAL_SHIFT) & 3;
    let c2_2 = (2 + FINAL_SHIFT * 2) & 3;
    let c3_2 = (2 + FINAL_SHIFT * 3) & 3;
    let c1_3 = (3 + FINAL_SHIFT) & 3;
    let c2_3 = (3 + FINAL_SHIFT * 2) & 3;
    let c3_3 = (3 + FINAL_SHIFT * 3) & 3;

    for lane in 0..N {
        let lane_dst = &mut dst[lane * 1024..(lane + 1) * 1024];
        for r in 0..8 {
            let b0 = state.r0[0][r][lane].to_le_bytes();
            let b1 = state.r1[c1_0][r][lane].to_le_bytes();
            let b2 = state.r2[c2_0][r][lane].to_le_bytes();
            let b3 = state.r3[c3_0][r][lane].to_le_bytes();
            let b4 = state.r0[1][r][lane].to_le_bytes();
            let b5 = state.r1[c1_1][r][lane].to_le_bytes();
            let b6 = state.r2[c2_1][r][lane].to_le_bytes();
            let b7 = state.r3[c3_1][r][lane].to_le_bytes();
            let b8 = state.r0[2][r][lane].to_le_bytes();
            let b9 = state.r1[c1_2][r][lane].to_le_bytes();
            let b10 = state.r2[c2_2][r][lane].to_le_bytes();
            let b11 = state.r3[c3_2][r][lane].to_le_bytes();
            let b12 = state.r0[3][r][lane].to_le_bytes();
            let b13 = state.r1[c1_3][r][lane].to_le_bytes();
            let b14 = state.r2[c2_3][r][lane].to_le_bytes();
            let b15 = state.r3[c3_3][r][lane].to_le_bytes();

            for g in 0..8 {
                let off = (g * 8 + r) * 16;
                let lo = u64::from_ne_bytes([
                    b0[g], b1[g], b2[g], b3[g], b4[g], b5[g], b6[g], b7[g],
                ]);
                let hi = u64::from_ne_bytes([
                    b8[g], b9[g], b10[g], b11[g], b12[g], b13[g], b14[g], b15[g],
                ]);
                let d0 = u64::from_ne_bytes([
                    lane_dst[off], lane_dst[off + 1], lane_dst[off + 2], lane_dst[off + 3],
                    lane_dst[off + 4], lane_dst[off + 5], lane_dst[off + 6], lane_dst[off + 7],
                ]) ^ lo;
                let d1 = u64::from_ne_bytes([
                    lane_dst[off + 8], lane_dst[off + 9], lane_dst[off + 10], lane_dst[off + 11],
                    lane_dst[off + 12], lane_dst[off + 13], lane_dst[off + 14], lane_dst[off + 15],
                ]) ^ hi;
                lane_dst[off..off + 8].copy_from_slice(&d0.to_ne_bytes());
                lane_dst[off + 8..off + 16].copy_from_slice(&d1.to_ne_bytes());
            }
        }
    }
}

/// Unpacks 64 bitsliced keystream blocks (`N = 1`) directly into `dst` (overwrite, no read-modify-write).
#[inline(never)]
fn unpack_write_1024<const FINAL_SHIFT: usize>(state: &mut BitsliceState<1>, dst: &mut [u8; 1024]) {
    for c in 0..4 {
        transpose_cell_lanes(&mut state.r0[c]);
        transpose_cell_lanes(&mut state.r1[c]);
        transpose_cell_lanes(&mut state.r2[c]);
        transpose_cell_lanes(&mut state.r3[c]);
    }

    let c1_0 = FINAL_SHIFT & 3;
    let c2_0 = (FINAL_SHIFT * 2) & 3;
    let c3_0 = (FINAL_SHIFT * 3) & 3;
    let c1_1 = (1 + FINAL_SHIFT) & 3;
    let c2_1 = (1 + FINAL_SHIFT * 2) & 3;
    let c3_1 = (1 + FINAL_SHIFT * 3) & 3;
    let c1_2 = (2 + FINAL_SHIFT) & 3;
    let c2_2 = (2 + FINAL_SHIFT * 2) & 3;
    let c3_2 = (2 + FINAL_SHIFT * 3) & 3;
    let c1_3 = (3 + FINAL_SHIFT) & 3;
    let c2_3 = (3 + FINAL_SHIFT * 2) & 3;
    let c3_3 = (3 + FINAL_SHIFT * 3) & 3;

    for r in 0..8 {
        let b0 = state.r0[0][r][0].to_le_bytes();
        let b1 = state.r1[c1_0][r][0].to_le_bytes();
        let b2 = state.r2[c2_0][r][0].to_le_bytes();
        let b3 = state.r3[c3_0][r][0].to_le_bytes();
        let b4 = state.r0[1][r][0].to_le_bytes();
        let b5 = state.r1[c1_1][r][0].to_le_bytes();
        let b6 = state.r2[c2_1][r][0].to_le_bytes();
        let b7 = state.r3[c3_1][r][0].to_le_bytes();
        let b8 = state.r0[2][r][0].to_le_bytes();
        let b9 = state.r1[c1_2][r][0].to_le_bytes();
        let b10 = state.r2[c2_2][r][0].to_le_bytes();
        let b11 = state.r3[c3_2][r][0].to_le_bytes();
        let b12 = state.r0[3][r][0].to_le_bytes();
        let b13 = state.r1[c1_3][r][0].to_le_bytes();
        let b14 = state.r2[c2_3][r][0].to_le_bytes();
        let b15 = state.r3[c3_3][r][0].to_le_bytes();

        for g in 0..8 {
            let off = (g * 8 + r) * 16;
            let block = [
                b0[g], b1[g], b2[g], b3[g], b4[g], b5[g], b6[g], b7[g],
                b8[g], b9[g], b10[g], b11[g], b12[g], b13[g], b14[g], b15[g],
            ];
            dst[off..off + 16].copy_from_slice(&block);
        }
    }
}

/// Pure-Rust constant-time bitsliced FIPS-197 AES-128 block cipher (encryption path for CTR mode).
#[derive(Clone, Copy, Debug)]
pub struct Aes128 {
    round_keys: [[u8; 16]; 11],
    /// Rounds 1..=10 pre-XORed with `0x63` to fold the S-box affine constant out of `sub_bytes_lanes`.
    rk_no_affine: [[u8; 16]; 11],
    round_keys_u16: [[u16; 8]; 11],
}

impl Aes128 {
    /// Expands a 128-bit key into 11 round keys per FIPS-197 §5.2 (constant-time, zero tables).
    pub fn new(key: &[u8; 16]) -> Self {
        let mut w = [[0u8; 4]; 44];
        for i in 0..4 {
            w[i] = [key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]];
        }
        for i in 4..44 {
            let mut temp = w[i - 1];
            if i % 4 == 0 {
                // RotWord + constant-time SubWord + Rcon
                temp = sub_word_ct([temp[1], temp[2], temp[3], temp[0]]);
                temp[0] ^= AES_RCON[(i / 4) - 1];
            }
            w[i] = [
                w[i - 4][0] ^ temp[0],
                w[i - 4][1] ^ temp[1],
                w[i - 4][2] ^ temp[2],
                w[i - 4][3] ^ temp[3],
            ];
        }

        let mut round_keys = [[0u8; 16]; 11];
        let mut rk_no_affine = [[0u8; 16]; 11];
        let mut round_keys_u16 = [[0u16; 8]; 11];
        for r in 0..11 {
            for c in 0..4 {
                round_keys[r][4 * c] = w[4 * r + c][0];
                round_keys[r][4 * c + 1] = w[4 * r + c][1];
                round_keys[r][4 * c + 2] = w[4 * r + c][2];
                round_keys[r][4 * c + 3] = w[4 * r + c][3];
            }
            if r == 0 {
                rk_no_affine[0] = round_keys[0];
            } else {
                for j in 0..16 {
                    rk_no_affine[r][j] = round_keys[r][j] ^ 0x63;
                }
            }
            round_keys_u16[r] = pack_block_u16(&round_keys[r]);
        }
        Self {
            round_keys,
            rk_no_affine,
            round_keys_u16,
        }
    }

    /// Encrypts a single 16-byte block using constant-time bitsliced FIPS-197 AES-128.
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        let mut q = pack_block_u16(&block);
        let rk0 = &self.round_keys_u16[0];
        for b in 0..8 {
            q[b] ^= rk0[b];
        }
        for round in 1..=10 {
            sub_bytes_u16(&mut q);
            for b in 0..8 {
                q[b] = shift_rows_u16(q[b]);
            }
            if round < 10 {
                mix_columns_u16(&mut q);
            }
            let rk = &self.round_keys_u16[round];
            for b in 0..8 {
                q[b] ^= rk[b];
            }
        }
        unpack_block_u16(&q)
    }

    /// 2-round CTR constant-prefix collapse for `N * 64` blocks when `(ctr[15] & 63) == 0`.
    /// Eliminates 15/16 of Round 1 `SubBytes`, 4/4 of Round 1 `MixColumns`, and 12/16 of Round 2
    /// `SubBytes` while remaining 100% constant-time (branching only on public counter bytes).
    #[inline]
    fn pack_ctr_2rounds_collapsed<const N: usize, const CENC64: bool>(
        &self,
        state: &mut BitsliceState<N>,
        mut ctr: [u8; 16],
    ) -> [u8; 16] {
        let mut col0_k_lanes = [[0u8; 4]; N];
        let mut cur_col0_k = [0u8; 4];
        let mut cur_r2_cols = [0u8; 12];

        for lane in 0..N {
            let c0 = ctr;
            ctr = add_ctr_64::<CENC64>(c0);

            // Recompute the single-block constant prefix only when bytes 0..15 change
            // (at most 2-3 times per 8-lane batch instead of 8 times).
            if lane == 0 || c0[15] == 0 {
                let mut q = pack_block_u16(&c0);
                for b in 0..8 {
                    q[b] ^= self.round_keys_u16[0][b];
                }
                sub_bytes_u16(&mut q);
                // Zero cell (r3, c3) = bit 15 so byte 15's linear contribution is added cleanly below.
                for b in 0..8 {
                    q[b] &= 0x7FFF;
                    q[b] = shift_rows_u16(q[b]);
                }
                mix_columns_u16(&mut q);
                for b in 0..8 {
                    q[b] ^= self.round_keys_u16[1][b];
                }
                let r1_base = unpack_block_u16(&q);
                cur_col0_k = [r1_base[0], r1_base[1], r1_base[2], r1_base[3]];

                // Round 2 SubBytes on constant columns 1..=3 (12 cells), stripping affine 0x63
                // so all 16 cells enter Round 2 MixColumns with uniform `^ 0x63` offset.
                sub_bytes_u16(&mut q);
                let r2_base = unpack_block_u16(&q);
                for j in 0..12 {
                    cur_r2_cols[j] = r2_base[j + 4] ^ 0x63;
                }
            }

            col0_k_lanes[lane] = cur_col0_k;

            // Splat precomputed Round 2 SubBytes outputs into columns 1..=3.
            for c in 1..4 {
                let off = (c - 1) * 4;
                let (v0, v1, v2, v3) = (
                    cur_r2_cols[off],
                    cur_r2_cols[off + 1],
                    cur_r2_cols[off + 2],
                    cur_r2_cols[off + 3],
                );
                for b in 0..8 {
                    state.r0[c][b][lane] = splat_bit_u64(v0 >> b);
                    state.r1[c][b][lane] = splat_bit_u64(v1 >> b);
                    state.r2[c][b][lane] = splat_bit_u64(v2 >> b);
                    state.r3[c][b][lane] = splat_bit_u64(v3 >> b);
                }
            }

            // Pack varying byte 15 into temporary cell state.r0[0] for Round 1 SubBytes.
            let p15 = ctr_low_byte_planes_64(c0[15], self.round_keys[0][15]);
            for b in 0..8 {
                state.r0[0][b][lane] = p15[b];
            }
        }

        // Round 1 SubBytes on the single varying cell (exact affine S-box output `v`).
        sub_bytes_lanes::<N, true>(&mut state.r0[0]);

        // Round 1 ShiftRows + MixColumns + ARK1 on Column 0 only:
        // varying byte shifted (r3,c3) -> (r3,c0), so MixColumns adds [v, v, xtime(v)^v, xtime(v)].
        for lane in 0..N {
            let v0 = state.r0[0][0][lane];
            let v1 = state.r0[0][1][lane];
            let v2 = state.r0[0][2][lane];
            let v3 = state.r0[0][3][lane];
            let v4 = state.r0[0][4][lane];
            let v5 = state.r0[0][5][lane];
            let v6 = state.r0[0][6][lane];
            let v7 = state.r0[0][7][lane];
            let v = [v0, v1, v2, v3, v4, v5, v6, v7];
            let x2 = [v7, v0 ^ v7, v1, v2 ^ v7, v3 ^ v7, v4, v5, v6];
            let [k0, k1, k2, k3] = col0_k_lanes[lane];
            for b in 0..8 {
                state.r0[0][b][lane] = v[b] ^ splat_bit_u64(k0 >> b);
                state.r1[0][b][lane] = v[b] ^ splat_bit_u64(k1 >> b);
                state.r2[0][b][lane] = x2[b] ^ v[b] ^ splat_bit_u64(k2 >> b);
                state.r3[0][b][lane] = x2[b] ^ splat_bit_u64(k3 >> b);
            }
        }

        // Round 2 SubBytes on only the 4 varying cells of Column 0 (affine folded into rk2).
        sub_bytes_lanes::<N, false>(&mut state.r0[0]);
        sub_bytes_lanes::<N, false>(&mut state.r1[0]);
        sub_bytes_lanes::<N, false>(&mut state.r2[0]);
        sub_bytes_lanes::<N, false>(&mut state.r3[0]);

        ctr
    }

    /// Generates 1,024 bytes (64 blocks) of CTR keystream into `dst` using the bitsliced engine.
    fn fill_ctr_1024<const CENC64: bool>(&self, counter: &mut [u8; 16], dst: &mut [u8; 1024]) {
        let mut state = BitsliceState::<1>::zeroed();
        if (counter[15] & 63) == 0 {
            *counter = self.pack_ctr_2rounds_collapsed::<1, CENC64>(&mut state, *counter);
            aes128_rounds_from_r2_mixcol::<1>(&mut state, &self.rk_no_affine);
            unpack_write_1024::<1>(&mut state, dst);
        } else {
            *counter = pack_ctr_ark0_lanes::<1, CENC64>(&mut state, *counter, &self.round_keys[0]);
            aes128_rounds_lanes::<1>(&mut state, &self.rk_no_affine);
            unpack_write_1024::<2>(&mut state, dst);
        }
    }

    /// Applies AES-128-CTR in-place over `data` using 2-round-collapsed 512-block (8 KiB) and
    /// 64-block (1 KiB) constant-time bitsliced batches.
    fn ctr_apply_mode<const CENC64: bool>(&self, counter: &mut [u8; 16], data: &mut [u8]) {
        let mut offset = 0usize;

        // If the buffer is large enough to amortize alignment, align counter[15] to a multiple
        // of 64 so every subsequent 8 KiB / 1 KiB batch hits the 2-round-collapsed fast path!
        let misalign = (counter[15] & 63) as usize;
        if misalign != 0 && data.len() >= 2048 {
            let align_bytes = (64 - misalign) * 16;
            if data.len() - align_bytes >= 1024 {
                while offset < align_bytes {
                    let ks = self.encrypt_block(*counter);
                    if CENC64 {
                        increment_cenc_counter64(counter);
                    } else {
                        increment_ctr_128(counter);
                    }
                    xor_bytes_inplace(&mut data[offset..offset + 16], &ks);
                    offset += 16;
                }
            }
        }

        if data.len() - offset >= 8192 {
            let mut state = BitsliceState::<8>::zeroed();
            if (counter[15] & 63) == 0 {
                while data.len() - offset >= 8192 {
                    *counter = self.pack_ctr_2rounds_collapsed::<8, CENC64>(&mut state, *counter);
                    aes128_rounds_from_r2_mixcol::<8>(&mut state, &self.rk_no_affine);
                    unpack_xor_lanes::<8, 1>(&mut state, &mut data[offset..offset + 8192]);
                    offset += 8192;
                }
            } else {
                while data.len() - offset >= 8192 {
                    *counter = pack_ctr_ark0_lanes::<8, CENC64>(
                        &mut state,
                        *counter,
                        &self.round_keys[0],
                    );
                    aes128_rounds_lanes::<8>(&mut state, &self.rk_no_affine);
                    unpack_xor_lanes::<8, 2>(&mut state, &mut data[offset..offset + 8192]);
                    offset += 8192;
                }
            }
        }

        if data.len() - offset >= 1024 {
            let mut state = BitsliceState::<1>::zeroed();
            if (counter[15] & 63) == 0 {
                while data.len() - offset >= 1024 {
                    *counter = self.pack_ctr_2rounds_collapsed::<1, CENC64>(&mut state, *counter);
                    aes128_rounds_from_r2_mixcol::<1>(&mut state, &self.rk_no_affine);
                    unpack_xor_lanes::<1, 1>(&mut state, &mut data[offset..offset + 1024]);
                    offset += 1024;
                }
            } else {
                while data.len() - offset >= 1024 {
                    *counter = pack_ctr_ark0_lanes::<1, CENC64>(
                        &mut state,
                        *counter,
                        &self.round_keys[0],
                    );
                    aes128_rounds_lanes::<1>(&mut state, &self.rk_no_affine);
                    unpack_xor_lanes::<1, 2>(&mut state, &mut data[offset..offset + 1024]);
                    offset += 1024;
                }
            }
        }

        // For 64..1024 byte tails, a single 64-block bitsliced refill outperforms 4..63 scalar blocks.
        if data.len() - offset >= 64 {
            let mut ks = [0u8; 1024];
            let rem = data.len() - offset;
            // Only advance counter by the exact number of blocks actually consumed (`rem.div_ceil(16)`).
            let mut saved_ctr = *counter;
            let blocks_used = rem.div_ceil(16);
            self.fill_ctr_1024::<CENC64>(&mut saved_ctr, &mut ks);
            xor_bytes_inplace(&mut data[offset..], &ks[..rem]);
            if CENC64 {
                let lo = u64::from_be_bytes([
                    counter[8], counter[9], counter[10], counter[11],
                    counter[12], counter[13], counter[14], counter[15],
                ])
                .wrapping_add(blocks_used as u64);
                counter[8..16].copy_from_slice(&lo.to_be_bytes());
            } else {
                *counter = u128::from_be_bytes(*counter)
                    .wrapping_add(blocks_used as u128)
                    .to_be_bytes();
            }
            return;
        }

        while offset < data.len() {
            let keystream = self.encrypt_block(*counter);
            if CENC64 {
                increment_cenc_counter64(counter);
            } else {
                increment_ctr_128(counter);
            }
            let chunk_len = (data.len() - offset).min(16);
            xor_bytes_inplace(&mut data[offset..offset + chunk_len], &keystream[..chunk_len]);
            offset += chunk_len;
        }
    }
}

/// Word-wide XOR of equal-length slices (`dst[i] ^= src[i]`).
#[inline]
fn xor_bytes_inplace(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let mut i = 0usize;
    let len = dst.len();
    while i + 8 <= len {
        let d = u64::from_ne_bytes([
            dst[i], dst[i + 1], dst[i + 2], dst[i + 3],
            dst[i + 4], dst[i + 5], dst[i + 6], dst[i + 7],
        ]);
        let s = u64::from_ne_bytes([
            src[i], src[i + 1], src[i + 2], src[i + 3],
            src[i + 4], src[i + 5], src[i + 6], src[i + 7],
        ]);
        dst[i..i + 8].copy_from_slice(&(d ^ s).to_ne_bytes());
        i += 8;
    }
    while i < len {
        dst[i] ^= src[i];
        i += 1;
    }
}

/// Increments the lower 64-bit big-endian counter of a 16-byte `cenc` counter block
/// (ISO/IEC 23001-7 §9.2).
#[inline]
fn increment_cenc_counter64(ctr: &mut [u8; 16]) {
    let mut lo = u64::from_be_bytes([
        ctr[8], ctr[9], ctr[10], ctr[11], ctr[12], ctr[13], ctr[14], ctr[15],
    ]);
    lo = lo.wrapping_add(1);
    ctr[8..16].copy_from_slice(&lo.to_be_bytes());
}

/// Increments the full 128-bit big-endian counter block (NIST SP 800-38A §B.1).
#[inline]
fn increment_ctr_128(ctr: &mut [u8; 16]) {
    let v = u128::from_be_bytes(*ctr).wrapping_add(1);
    *ctr = v.to_be_bytes();
}

/// Applies FIPS-197 / NIST SP 800-38A AES-128-CTR in-place (encrypt and decrypt are identical).
pub fn aes128_ctr_apply(key: &[u8; 16], initial_counter: [u8; 16], data: &mut [u8]) {
    let cipher = Aes128::new(key);
    let mut counter = initial_counter;
    cipher.ctr_apply_mode::<false>(&mut counter, data);
}

/// ISO BMFF `cenc` subsample encryption range (clear bytes followed by encrypted bytes).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CencSubsample {
    /// Leading unencrypted (clear) bytes (e.g., NAL/OBU header).
    pub clear_bytes: u32,
    /// Trailing AES-128-CTR encrypted bytes.
    pub encrypted_bytes: u32,
}

/// Normalizes an 8-byte or 16-byte `cenc` IV into a 16-byte initial counter block.
fn normalize_cenc_iv(iv: &[u8]) -> Result<[u8; 16], EmeError> {
    let mut block = [0u8; 16];
    match iv.len() {
        8 => {
            block[0..8].copy_from_slice(iv);
            Ok(block)
        }
        16 => {
            block.copy_from_slice(iv);
            Ok(block)
        }
        other => Err(EmeError::InvalidIvLength(other)),
    }
}

/// Internal CENC subsample CTR engine operating on a pre-expanded [`Aes128`] key schedule.
fn cenc_ctr_apply_subsamples_with_cipher(
    cipher: &Aes128,
    iv: &[u8],
    subsamples: &[CencSubsample],
    sample: &mut [u8],
) -> Result<(), EmeError> {
    let mut counter = normalize_cenc_iv(iv)?;

    if subsamples.is_empty() {
        cipher.ctr_apply_mode::<true>(&mut counter, sample);
        return Ok(());
    }

    // Validate exact total length and compute total encrypted bytes before mutating sample.
    let mut total: usize = 0;
    let mut remaining_enc: usize = 0;
    for sub in subsamples {
        let enc = sub.encrypted_bytes as usize;
        total = total
            .checked_add(sub.clear_bytes as usize)
            .and_then(|t| t.checked_add(enc))
            .ok_or(EmeError::InvalidSubsampleLayout)?;
        remaining_enc += enc;
    }
    if total != sample.len() {
        return Err(EmeError::InvalidSubsampleLayout);
    }
    if remaining_enc == 0 {
        return Ok(());
    }

    let mut pos = 0usize;
    let mut ks_buf = [0u8; 1024];
    let mut ks_pos = 0usize;
    let mut ks_len = 0usize;

    for sub in subsamples {
        pos += sub.clear_bytes as usize;
        let enc_len = sub.encrypted_bytes as usize;
        if enc_len == 0 {
            continue;
        }
        let enc_end = pos + enc_len;

        // Drain any buffered keystream first.
        if ks_pos < ks_len {
            let take = (enc_end - pos).min(ks_len - ks_pos);
            xor_bytes_inplace(&mut sample[pos..pos + take], &ks_buf[ks_pos..ks_pos + take]);
            pos += take;
            ks_pos += take;
            remaining_enc -= take;
        }

        // Direct in-place bulk path when keystream buffer is empty and current span is >= 1 KiB.
        if ks_pos == ks_len && enc_end - pos >= 1024 {
            let bulk_len = ((enc_end - pos) / 1024) * 1024;
            cipher.ctr_apply_mode::<true>(&mut counter, &mut sample[pos..pos + bulk_len]);
            pos += bulk_len;
            remaining_enc -= bulk_len;
        }

        // Byte-granular streaming keystream across arbitrary subsample boundaries.
        while pos < enc_end {
            if ks_pos == ks_len {
                if remaining_enc >= 64 {
                    cipher.fill_ctr_1024::<true>(&mut counter, &mut ks_buf);
                    ks_pos = 0;
                    ks_len = 1024;
                } else {
                    let block = cipher.encrypt_block(counter);
                    increment_cenc_counter64(&mut counter);
                    ks_buf[..16].copy_from_slice(&block);
                    ks_pos = 0;
                    ks_len = 16;
                }
            }
            let take = (enc_end - pos).min(ks_len - ks_pos);
            xor_bytes_inplace(&mut sample[pos..pos + take], &ks_buf[ks_pos..ks_pos + take]);
            pos += take;
            ks_pos += take;
            remaining_enc -= take;
        }
    }
    Ok(())
}

/// Applies ISO/IEC 23001-7 `cenc` AES-128-CTR subsample encryption/decryption in-place.
///
/// - Clear spans are preserved verbatim without advancing the AES-CTR keystream.
/// - Encrypted spans consume a continuous byte-granular AES-128-CTR keystream across
///   all subsamples in the sample (per ISO/IEC 23001-7 §9.4.2).
/// - If `subsamples` is empty, the entire `sample` is processed as encrypted.
pub fn cenc_ctr_apply_subsamples(
    key: &[u8; 16],
    iv: &[u8],
    subsamples: &[CencSubsample],
    sample: &mut [u8],
) -> Result<(), EmeError> {
    let cipher = Aes128::new(key);
    cenc_ctr_apply_subsamples_with_cipher(&cipher, iv, subsamples, sample)
}

/// W3C EME `MediaKeySystemAccess` negotiated for ClearKey (`org.w3.clearkey`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MediaKeySystemAccess {
    key_system: String,
    init_data_types: Vec<String>,
    video_codecs: Vec<String>,
}

impl MediaKeySystemAccess {
    /// Negotiates W3C EME key system access (`navigator.requestMediaKeySystemAccess`).
    pub fn request(
        key_system: &str,
        init_data_types: &[&str],
        video_codecs: &[&str],
    ) -> Result<Self, EmeError> {
        if key_system != CLEARKEY_KEY_SYSTEM {
            return Err(EmeError::UnsupportedKeySystem);
        }
        let mut accepted_init = Vec::new();
        for &idt in init_data_types {
            if idt == "cenc" || idt == "keyids" {
                accepted_init.push(idt.to_string());
            }
        }
        if accepted_init.is_empty() {
            return Err(EmeError::UnsupportedConfiguration(
                "no supported initDataType (expected 'cenc' or 'keyids')",
            ));
        }

        let mut accepted_codecs = Vec::new();
        for &codec in video_codecs {
            let ok = codec.starts_with("av01.")
                || codec.starts_with("avc1.")
                || codec.starts_with("hvc1.")
                || codec.starts_with("hev1.")
                || codec.starts_with("vp09.");
            if ok {
                accepted_codecs.push(codec.to_string());
            }
        }
        if accepted_codecs.is_empty() {
            return Err(EmeError::UnsupportedConfiguration(
                "no supported video codec",
            ));
        }

        Ok(Self {
            key_system: key_system.to_string(),
            init_data_types: accepted_init,
            video_codecs: accepted_codecs,
        })
    }

    /// Returns the negotiated key system identifier.
    #[inline] pub fn key_system(&self) -> &str { &self.key_system }
    /// Returns accepted init data types.
    #[inline] pub fn init_data_types(&self) -> &[String] { &self.init_data_types }
    /// Returns accepted video codecs.
    #[inline] pub fn video_codecs(&self) -> &[String] { &self.video_codecs }

    /// Creates a [`MediaKeys`] instance bound to this key system.
    pub fn create_media_keys(&self) -> MediaKeys {
        MediaKeys {
            key_system: self.key_system.clone(),
            next_session_num: 1,
            primary_key: None,
            keys: BTreeMap::new(),
        }
    }
}

/// Raw 128-bit key paired with its pre-expanded constant-time [`Aes128`] schedule.
#[derive(Clone, Copy, Debug)]
struct CachedAesKey {
    raw: [u8; 16],
    cipher: Aes128,
}

impl CachedAesKey {
    #[inline]
    fn new(raw: [u8; 16]) -> Self {
        Self {
            raw,
            cipher: Aes128::new(&raw),
        }
    }
}

/// W3C EME `MediaKeySession` holding parsed `kid -> 128-bit AES key` bindings.
#[derive(Clone, Debug)]
pub struct MediaKeySession {
    session_id: String,
    session_type: MediaKeySessionType,
    requested_kids: Vec<[u8; 16]>,
    primary_key: Option<([u8; 16], CachedAesKey)>,
    keys: BTreeMap<[u8; 16], CachedAesKey>,
    closed: bool,
}

impl MediaKeySession {
    /// Returns the unique session identifier.
    #[inline] pub fn session_id(&self) -> &str { &self.session_id }
    /// Returns the session type.
    #[inline] pub const fn session_type(&self) -> MediaKeySessionType { self.session_type }
    /// Returns the KIDs extracted during [`Self::generate_request`].
    #[inline] pub fn requested_kids(&self) -> &[[u8; 16]] { &self.requested_kids }
    /// Returns the number of usable keys loaded into this session.
    #[inline] pub fn key_count(&self) -> usize { self.keys.len() }

    #[inline]
    fn lookup_cached(&self, kid: &[u8; 16]) -> Option<&CachedAesKey> {
        if let Some((pkid, ref entry)) = self.primary_key {
            if pkid == *kid {
                return Some(entry);
            }
        }
        self.keys.get(kid)
    }

    /// Looks up a 128-bit content key by `kid`.
    #[inline]
    pub fn lookup_key(&self, kid: &[u8; 16]) -> Option<&[u8; 16]> {
        self.lookup_cached(kid).map(|k| &k.raw)
    }

    /// Parses `"cenc"` PSSH or `"keyids"` initData and emits a ClearKey JSON license request.
    pub fn generate_request(
        &mut self,
        init_data_type: &str,
        init_data: &[u8],
    ) -> Result<Vec<u8>, EmeError> {
        if self.closed {
            return Err(EmeError::SessionClosed);
        }
        let kids = match init_data_type {
            "cenc" => {
                let pssh = parse_pssh_box(init_data)?;
                if pssh.key_ids.is_empty() {
                    return Err(EmeError::InvalidPsshBox(
                        "cenc PSSH v1 box contained no key IDs",
                    ));
                }
                pssh.key_ids
            }
            "keyids" => parse_keyids_init_data(init_data)?,
            _ => {
                return Err(EmeError::UnsupportedConfiguration(
                    "unsupported initDataType in generate_request",
                ))
            }
        };
        self.requested_kids = kids;

        let cap = 36 + self.requested_kids.len() * 25;
        let mut req = Vec::with_capacity(cap);
        req.extend_from_slice(b"{\"kids\":[");
        for (i, kid) in self.requested_kids.iter().enumerate() {
            if i > 0 {
                req.push(b',');
            }
            req.push(b'"');
            encode_base64url_into(kid, &mut req);
            req.push(b'"');
        }
        req.extend_from_slice(b"],\"type\":\"");
        match self.session_type {
            MediaKeySessionType::Temporary => req.extend_from_slice(b"temporary"),
            MediaKeySessionType::PersistentLicense => req.extend_from_slice(b"persistent-license"),
        }
        req.extend_from_slice(b"\"}");
        Ok(req)
    }

    /// Parses a ClearKey JSON license response and binds all `(kid -> 128-bit key)` pairs.
    pub fn update(&mut self, license_json: &[u8]) -> Result<usize, EmeError> {
        if self.closed {
            return Err(EmeError::SessionClosed);
        }
        let pairs = parse_clearkey_license(license_json)?;
        let count = pairs.len();
        for (kid, key) in pairs {
            let cached = CachedAesKey::new(key);
            if self.primary_key.is_none() || matches!(self.primary_key, Some((pk, _)) if pk == kid) {
                self.primary_key = Some((kid, cached));
            }
            self.keys.insert(kid, cached);
        }
        Ok(count)
    }

    /// Decrypts (or encrypts) a `cenc` sample in-place using the pre-expanded key bound to `kid`.
    pub fn decrypt_cenc_sample(
        &self,
        kid: &[u8; 16],
        iv: &[u8],
        subsamples: &[CencSubsample],
        sample: &mut [u8],
    ) -> Result<(), EmeError> {
        if self.closed {
            return Err(EmeError::SessionClosed);
        }
        let cached = self.lookup_cached(kid).ok_or(EmeError::UnknownKeyId(*kid))?;
        cenc_ctr_apply_subsamples_with_cipher(&cached.cipher, iv, subsamples, sample)
    }

    /// Closes the session and wipes loaded keys.
    pub fn close(&mut self) {
        self.closed = true;
        self.primary_key = None;
        self.keys.clear();
    }
}

/// W3C EME `MediaKeys` CDM instance attached to a media element / decoder pipeline.
#[derive(Clone, Debug)]
pub struct MediaKeys {
    key_system: String,
    next_session_num: u64,
    primary_key: Option<([u8; 16], CachedAesKey)>,
    keys: BTreeMap<[u8; 16], CachedAesKey>,
}

impl MediaKeys {
    /// Returns the key system name.
    #[inline]
    pub fn key_system(&self) -> &str {
        &self.key_system
    }

    /// Creates a new [`MediaKeySession`].
    pub fn create_session(&mut self, session_type: MediaKeySessionType) -> MediaKeySession {
        let num = self.next_session_num;
        self.next_session_num = self.next_session_num.saturating_add(1);
        let mut session_id = String::from("ck-session-");
        push_u64_decimal(&mut session_id, num);
        MediaKeySession {
            session_id,
            session_type,
            requested_kids: Vec::new(),
            primary_key: None,
            keys: BTreeMap::new(),
            closed: false,
        }
    }

    /// Imports all usable keys from an updated [`MediaKeySession`] into the CDM key table.
    pub fn attach_session_keys(&mut self, session: &MediaKeySession) -> usize {
        let mut added = 0;
        for (&kid, &cached) in &session.keys {
            if self.primary_key.is_none() || matches!(self.primary_key, Some((pk, _)) if pk == kid) {
                self.primary_key = Some((kid, cached));
            }
            self.keys.insert(kid, cached);
            added += 1;
        }
        added
    }

    /// Decrypts a `cenc` video sample in-place using the pre-expanded CDM key table.
    ///
    /// Returns [`EmeError::UnknownKeyId`] if `kid` is not bound.
    pub fn decrypt_cenc_sample(
        &self,
        kid: &[u8; 16],
        iv: &[u8],
        subsamples: &[CencSubsample],
        sample: &mut [u8],
    ) -> Result<(), EmeError> {
        let cached = if let Some((pkid, ref entry)) = self.primary_key {
            if pkid == *kid {
                entry
            } else {
                self.keys.get(kid).ok_or(EmeError::UnknownKeyId(*kid))?
            }
        } else {
            self.keys.get(kid).ok_or(EmeError::UnknownKeyId(*kid))?
        };
        cenc_ctr_apply_subsamples_with_cipher(&cached.cipher, iv, subsamples, sample)
    }
}

fn push_u64_decimal(out: &mut String, mut n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

// ============================================================================
// 4. Zero-Copy `VideoFrame` & Qupid `SXCH` Cinema Offload Descriptor
// ============================================================================

/// Native pixel plane layout for zero-copy GPU / display / Qupid handoff.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum PixelPlaneLayout {
    /// 8-bit 4:2:0 semi-planar Y + interleaved UV (2 planes).
    Nv12 = 1,
    /// 10-bit HDR10 4:2:0 semi-planar Y + interleaved UV in 16-bit LE words (2 planes).
    P010Hdr10 = 2,
    /// 8-bit 4:2:0 planar Y + U + V (3 planes).
    I420 = 3,
    /// 8-bit packed RGBA8888 (1 plane).
    Rgba8 = 4,
}

impl PixelPlaneLayout {
    /// Returns the required number of memory planes for this layout.
    #[inline]
    pub const fn plane_count(self) -> usize {
        match self {
            Self::Rgba8 => 1,
            Self::Nv12 | Self::P010Hdr10 => 2,
            Self::I420 => 3,
        }
    }

    /// Returns whether this layout uses 4:2:0 chroma subsampling (requires even dimensions).
    #[inline]
    pub const fn is_subsampled_420(self) -> bool {
        matches!(self, Self::Nv12 | Self::P010Hdr10 | Self::I420)
    }

    /// Converts a wire byte back into [`PixelPlaneLayout`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Nv12),
            2 => Some(Self::P010Hdr10),
            3 => Some(Self::I420),
            4 => Some(Self::Rgba8),
            _ => None,
        }
    }
}

/// Color primaries / EOTF space for decoded video frames.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ColorPrimaries {
    /// Standard Dynamic Range Rec. 709.
    Bt709 = 1,
    /// High Dynamic Range Rec. 2020 with SMPTE ST 2084 PQ EOTF.
    Bt2020Pq = 2,
}

impl ColorPrimaries {
    /// Converts a wire byte back into [`ColorPrimaries`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Bt709),
            2 => Some(Self::Bt2020Pq),
            _ => None,
        }
    }
}

/// Static HDR10 mastering display & content light level metadata (SMPTE ST 2086 / CTA-861.3).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Hdr10Metadata {
    /// Maximum mastering display luminance in nits (e.g. `1000` or `4000`).
    pub max_luminance_nits: u16,
    /// Minimum mastering display luminance in 0.0001 nits (e.g. `50` = 0.005 nits).
    pub min_luminance_ten_thousandths: u16,
    /// Maximum Content Light Level (`MaxCLL`) in nits.
    pub max_cll_nits: u16,
    /// Maximum Frame-Average Light Level (`MaxFALL`) in nits.
    pub max_fall_nits: u16,
}

impl Hdr10Metadata {
    /// Standard 1000-nit HDR10 mastering preset.
    pub const fn standard_1000_nit() -> Self {
        Self {
            max_luminance_nits: 1000,
            min_luminance_ten_thousandths: 50,
            max_cll_nits: 1000,
            max_fall_nits: 400,
        }
    }
}

/// Memory plane offset and stride descriptor for zero-copy upload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlaneDescriptor {
    /// Byte offset from the start of the DMA-BUF / shared memory region.
    pub offset_bytes: u64,
    /// Row stride in bytes (must be `>= min_row_bytes`).
    pub stride_bytes: u32,
    /// Number of scanlines in this plane.
    pub height_lines: u32,
}

impl PlaneDescriptor {
    /// Total byte span of this plane (`stride_bytes * height_lines`), checked for overflow.
    #[inline]
    pub fn byte_len(&self) -> Option<u64> {
        (self.stride_bytes as u64).checked_mul(self.height_lines as u64)
    }

    /// Exclusive end byte offset (`offset_bytes + byte_len()`), checked for overflow.
    #[inline]
    pub fn end_offset(&self) -> Option<u64> {
        self.offset_bytes.checked_add(self.byte_len()?)
    }
}

/// Underlying zero-copy memory backing handle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BufferHandle {
    /// Linux/SexOS DMA-BUF handle token + DRM format modifier.
    DmaBuf {
        /// Opaque DMA-BUF handle/capability token.
        handle_id: u64,
        /// Format modifier (0 = linear).
        modifier: u64,
    },
    /// Shared-memory region identifier with explicit total capacity in bytes.
    SharedMemory {
        /// Opaque shared-memory region token.
        region_id: u64,
        /// Total mapped size in bytes.
        total_bytes: u64,
    },
}

/// Errors returned when validating [`ZeroCopyVideoFrame`] or [`QupidSxchDescriptor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameLayoutError {
    /// Frame width or height is zero or exceeds [`MAX_VIDEO_DIMENSION`].
    InvalidDimensions { width: u32, height: u32 },
    /// 4:2:0 subsampled format requires even width and height.
    OddDimensionFor420 { width: u32, height: u32 },
    /// Number of supplied planes does not match [`PixelPlaneLayout::plane_count`].
    PlaneCountMismatch { expected: usize, actual: usize },
    /// Plane stride is smaller than the minimum row width in bytes.
    StrideTooSmall {
        plane_index: usize,
        stride: u32,
        min_required: u32,
    },
    /// Plane height does not match expected plane scanlines.
    PlaneHeightMismatch {
        plane_index: usize,
        actual: u32,
        expected: u32,
    },
    /// Plane byte offset/length overflowed `u64`.
    PlaneRangeOverflow(usize),
    /// Two planes overlap in memory.
    OverlappingPlanes { plane_a: usize, plane_b: usize },
    /// A plane extends past the shared-memory buffer capacity.
    ExceedsBufferCapacity { required_end: u64, capacity: u64 },
    /// Malformed `SXCH` wire descriptor.
    InvalidSxchDescriptor(&'static str),
}

impl fmt::Display for FrameLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(f, "invalid dimensions {}x{}", width, height),
            Self::OddDimensionFor420 { width, height } => write!(f, "odd 4:2:0 dimensions {}x{}", width, height),
            Self::PlaneCountMismatch { expected, actual } => write!(f, "plane count expected {} got {}", expected, actual),
            Self::StrideTooSmall { plane_index, stride, min_required } => write!(f, "plane {} stride {} < {}", plane_index, stride, min_required),
            Self::PlaneHeightMismatch { plane_index, actual, expected } => write!(f, "plane {} height {} != {}", plane_index, actual, expected),
            Self::PlaneRangeOverflow(idx) => write!(f, "plane {} range overflow", idx),
            Self::OverlappingPlanes { plane_a, plane_b } => write!(f, "planes {} and {} overlap", plane_a, plane_b),
            Self::ExceedsBufferCapacity { required_end, capacity } => write!(f, "end {} > capacity {}", required_end, capacity),
            Self::InvalidSxchDescriptor(m) => write!(f, "invalid SXCH: {}", m),
        }
    }
}

/// Returns `(min_row_bytes, expected_height_lines)` for each plane of `layout`.
fn expected_plane_geometry(
    layout: PixelPlaneLayout,
    width: u32,
    height: u32,
    plane_index: usize,
) -> Option<(u32, u32)> {
    match (layout, plane_index) {
        (PixelPlaneLayout::Rgba8, 0) => Some((width.checked_mul(4)?, height)),
        (PixelPlaneLayout::Nv12, 0) => Some((width, height)),
        (PixelPlaneLayout::Nv12, 1) => Some((width, height / 2)),
        (PixelPlaneLayout::P010Hdr10, 0) => Some((width.checked_mul(2)?, height)),
        (PixelPlaneLayout::P010Hdr10, 1) => Some((width.checked_mul(2)?, height / 2)),
        (PixelPlaneLayout::I420, 0) => Some((width, height)),
        (PixelPlaneLayout::I420, 1) | (PixelPlaneLayout::I420, 2) => Some((width / 2, height / 2)),
        _ => None,
    }
}

/// Validated zero-copy video frame descriptor for `sex-gl` / `sexdisplay` / Qupid offload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZeroCopyVideoFrame {
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub pts_us: i64,
    /// Decode timestamp in microseconds.
    pub dts_us: i64,
    /// Frame display duration in microseconds.
    pub duration_us: u32,
    /// Native pixel plane layout.
    pub layout: PixelPlaneLayout,
    /// Color primaries / EOTF.
    pub color_primaries: ColorPrimaries,
    /// Optional static HDR10 mastering metadata.
    pub hdr10: Option<Hdr10Metadata>,
    /// Underlying zero-copy buffer handle.
    pub handle: BufferHandle,
    /// Validated plane descriptors (slots `0..plane_count` are `Some`).
    planes: [Option<PlaneDescriptor>; 3],
    plane_count: u8,
}

impl ZeroCopyVideoFrame {
    /// Constructs and rigorously validates a [`ZeroCopyVideoFrame`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: u32, height: u32, pts_us: i64, dts_us: i64, duration_us: u32,
        layout: PixelPlaneLayout, color_primaries: ColorPrimaries,
        hdr10: Option<Hdr10Metadata>, handle: BufferHandle, planes: &[PlaneDescriptor],
    ) -> Result<Self, FrameLayoutError> {
        if width == 0 || height == 0 || width > MAX_VIDEO_DIMENSION || height > MAX_VIDEO_DIMENSION {
            return Err(FrameLayoutError::InvalidDimensions { width, height });
        }
        if layout.is_subsampled_420() && ((width & 1) != 0 || (height & 1) != 0) {
            return Err(FrameLayoutError::OddDimensionFor420 { width, height });
        }
        let expected_planes = layout.plane_count();
        if planes.len() != expected_planes {
            return Err(FrameLayoutError::PlaneCountMismatch { expected: expected_planes, actual: planes.len() });
        }
        let mut stored = [None; 3];
        let mut ranges = [(0u64, 0u64); 3];
        for (idx, &plane) in planes.iter().enumerate() {
            let (min_row, exp_h) = expected_plane_geometry(layout, width, height, idx)
                .ok_or(FrameLayoutError::PlaneRangeOverflow(idx))?;
            if plane.stride_bytes < min_row {
                return Err(FrameLayoutError::StrideTooSmall { plane_index: idx, stride: plane.stride_bytes, min_required: min_row });
            }
            if plane.height_lines != exp_h {
                return Err(FrameLayoutError::PlaneHeightMismatch { plane_index: idx, actual: plane.height_lines, expected: exp_h });
            }
            let end = plane.end_offset().ok_or(FrameLayoutError::PlaneRangeOverflow(idx))?;
            if let BufferHandle::SharedMemory { total_bytes, .. } = handle {
                if end > total_bytes {
                    return Err(FrameLayoutError::ExceedsBufferCapacity { required_end: end, capacity: total_bytes });
                }
            }
            ranges[idx] = (plane.offset_bytes, end);
            stored[idx] = Some(plane);
        }
        for a in 0..expected_planes {
            for b in (a + 1)..expected_planes {
                if ranges[a].0 < ranges[b].1 && ranges[b].0 < ranges[a].1 {
                    return Err(FrameLayoutError::OverlappingPlanes { plane_a: a, plane_b: b });
                }
            }
        }
        Ok(Self {
            width, height, pts_us, dts_us, duration_us, layout, color_primaries, hdr10, handle,
            planes: stored, plane_count: expected_planes as u8,
        })
    }

    /// Returns the number of active planes (`1..=3`).
    #[inline]
    pub const fn plane_count(&self) -> usize {
        self.plane_count as usize
    }

    /// Returns the plane descriptor at `index`.
    #[inline]
    pub const fn plane(&self, index: usize) -> Option<PlaneDescriptor> {
        if index < 3 {
            self.planes[index]
        } else {
            None
        }
    }

    /// Computes total required byte footprint across all planes (maximum end offset).
    pub fn total_footprint_bytes(&self) -> u64 {
        let mut max_end = 0u64;
        for i in 0..self.plane_count() {
            if let Some(p) = self.planes[i] {
                if let Some(end) = p.end_offset() {
                    if end > max_end {
                        max_end = end;
                    }
                }
            }
        }
        max_end
    }

    /// Builds a Qupid `SXCH` cinema offload descriptor for zero-copy IPC handoff.
    pub fn to_qupid_sxch_descriptor(&self) -> QupidSxchDescriptor {
        let mut flags = 0u16;
        if self.hdr10.is_some() || self.color_primaries == ColorPrimaries::Bt2020Pq { flags |= QupidSxchDescriptor::FLAG_HDR10; }
        if matches!(self.handle, BufferHandle::DmaBuf { .. }) { flags |= QupidSxchDescriptor::FLAG_DMABUF; }
        if self.width >= 3840 && self.height >= 2160 { flags |= QupidSxchDescriptor::FLAG_UHD_4K; }

        let (handle_token, modifier_or_size) = match self.handle {
            BufferHandle::DmaBuf { handle_id, modifier } => (handle_id, modifier),
            BufferHandle::SharedMemory { region_id, total_bytes } => (region_id, total_bytes),
        };
        let (mut plane_offsets, mut plane_strides) = ([0u64; 3], [0u32; 3]);
        for i in 0..self.plane_count() {
            if let Some(p) = self.planes[i] {
                plane_offsets[i] = p.offset_bytes;
                plane_strides[i] = p.stride_bytes;
            }
        }
        QupidSxchDescriptor {
            magic: QUPID_SXCH_MAGIC, version: QUPID_SXCH_VERSION, flags,
            width: self.width, height: self.height, pts_us: self.pts_us,
            layout: self.layout, color_primaries: self.color_primaries,
            hdr10: self.hdr10.unwrap_or(Hdr10Metadata {
                max_luminance_nits: 0, min_luminance_ten_thousandths: 0,
                max_cll_nits: 0, max_fall_nits: 0,
            }),
            handle_token, modifier_or_size, plane_offsets, plane_strides,
        }
    }
}

/// Fixed-size 96-byte Qupid `SXCH` cinema offload IPC descriptor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QupidSxchDescriptor {
    /// Magic bytes (`b"SXCH"`).
    pub magic: [u8; 4],
    /// Descriptor format version (`1`).
    pub version: u16,
    /// Bitflags (`FLAG_HDR10`, `FLAG_DMABUF`, `FLAG_UHD_4K`).
    pub flags: u16,
    /// Coded width in pixels.
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Presentation timestamp in microseconds.
    pub pts_us: i64,
    /// Native pixel plane layout.
    pub layout: PixelPlaneLayout,
    /// Color primaries / EOTF.
    pub color_primaries: ColorPrimaries,
    /// Static HDR10 metadata (zeroed for SDR).
    pub hdr10: Hdr10Metadata,
    /// DMA-BUF handle token or shared-memory region ID.
    pub handle_token: u64,
    /// DRM modifier (for DMA-BUF) or total buffer capacity in bytes (for SHM).
    pub modifier_or_size: u64,
    /// Byte offsets for up to 3 planes.
    pub plane_offsets: [u64; 3],
    /// Row strides in bytes for up to 3 planes.
    pub plane_strides: [u32; 3],
}

impl QupidSxchDescriptor {
    /// Flag bit: frame carries HDR10 / BT.2020 PQ content.
    pub const FLAG_HDR10: u16 = 1 << 0;
    /// Flag bit: backing handle is a DMA-BUF (clear = shared memory).
    pub const FLAG_DMABUF: u16 = 1 << 1;
    /// Flag bit: frame is 4K UHD (`>= 3840x2160`).
    pub const FLAG_UHD_4K: u16 = 1 << 2;

    /// Serializes this descriptor into a deterministic 96-byte little-endian wire packet.
    pub fn encode_bytes(&self) -> [u8; QUPID_SXCH_WIRE_BYTES] {
        let mut b = [0u8; QUPID_SXCH_WIRE_BYTES];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.version.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..12].copy_from_slice(&self.width.to_le_bytes());
        b[12..16].copy_from_slice(&self.height.to_le_bytes());
        b[16..24].copy_from_slice(&self.pts_us.to_le_bytes());
        b[24] = self.layout as u8;
        b[25] = self.color_primaries as u8;
        // b[26..28] reserved zero
        b[28..30].copy_from_slice(&self.hdr10.max_luminance_nits.to_le_bytes());
        b[30..32].copy_from_slice(&self.hdr10.min_luminance_ten_thousandths.to_le_bytes());
        b[32..34].copy_from_slice(&self.hdr10.max_cll_nits.to_le_bytes());
        b[34..36].copy_from_slice(&self.hdr10.max_fall_nits.to_le_bytes());
        // b[36..40] reserved zero (8-byte alignment for u64 fields)
        b[40..48].copy_from_slice(&self.handle_token.to_le_bytes());
        b[48..56].copy_from_slice(&self.modifier_or_size.to_le_bytes());
        b[56..64].copy_from_slice(&self.plane_offsets[0].to_le_bytes());
        b[64..72].copy_from_slice(&self.plane_offsets[1].to_le_bytes());
        b[72..80].copy_from_slice(&self.plane_offsets[2].to_le_bytes());
        b[80..84].copy_from_slice(&self.plane_strides[0].to_le_bytes());
        b[84..88].copy_from_slice(&self.plane_strides[1].to_le_bytes());
        b[88..92].copy_from_slice(&self.plane_strides[2].to_le_bytes());
        // b[92..96] reserved zero
        b
    }

    /// Decodes a 96-byte wire packet into a [`QupidSxchDescriptor`].
    pub fn decode_bytes(raw: &[u8]) -> Result<Self, FrameLayoutError> {
        if raw.len() != QUPID_SXCH_WIRE_BYTES {
            return Err(FrameLayoutError::InvalidSxchDescriptor("wrong byte length"));
        }
        if raw[0..4] != QUPID_SXCH_MAGIC {
            return Err(FrameLayoutError::InvalidSxchDescriptor("bad SXCH magic"));
        }
        let u16_at = |i: usize| u16::from_le_bytes([raw[i], raw[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
        let u64_at = |i: usize| {
            u64::from_le_bytes([
                raw[i], raw[i + 1], raw[i + 2], raw[i + 3],
                raw[i + 4], raw[i + 5], raw[i + 6], raw[i + 7],
            ])
        };
        let version = u16_at(4);
        if version != QUPID_SXCH_VERSION {
            return Err(FrameLayoutError::InvalidSxchDescriptor("unsupported SXCH version"));
        }
        let layout = PixelPlaneLayout::from_u8(raw[24])
            .ok_or(FrameLayoutError::InvalidSxchDescriptor("bad pixel layout"))?;
        let color_primaries = ColorPrimaries::from_u8(raw[25])
            .ok_or(FrameLayoutError::InvalidSxchDescriptor("bad color primaries"))?;

        Ok(Self {
            magic: QUPID_SXCH_MAGIC,
            version,
            flags: u16_at(6),
            width: u32_at(8),
            height: u32_at(12),
            pts_us: u64_at(16) as i64,
            layout,
            color_primaries,
            hdr10: Hdr10Metadata {
                max_luminance_nits: u16_at(28),
                min_luminance_ten_thousandths: u16_at(30),
                max_cll_nits: u16_at(32),
                max_fall_nits: u16_at(34),
            },
            handle_token: u64_at(40),
            modifier_or_size: u64_at(48),
            plane_offsets: [u64_at(56), u64_at(64), u64_at(72)],
            plane_strides: [u32_at(80), u32_at(84), u32_at(88)],
        })
    }
}

// ============================================================================
// Unit Tests (>= 10 comprehensive tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // 1. A/V sync hold / present / drop at 60 Hz
    #[test]
    fn test_av_sync_60hz_hold_present_drop() {
        let mut clock = AvSyncClock::new(RefreshRate::Hz60).expect("60 Hz clock");
        assert_eq!(clock.half_vsync_tolerance_us(), 8_333);
        clock.update_audio_clock(100_000, 1_000_000);
        assert_eq!(clock.pace_frame(112_000, 112_000, 1_000_000), FramePacingDecision::HoldEarly);
        assert_eq!(clock.pace_frame(105_000, 105_000, 1_000_000), FramePacingDecision::Present);
        assert_eq!(clock.pace_frame(93_000, 93_000, 1_000_000), FramePacingDecision::Present);
        assert_eq!(clock.pace_frame(90_000, 90_000, 1_000_000), FramePacingDecision::DropLate);
        assert_eq!((clock.held_early_frames(), clock.presented_frames(), clock.dropped_late_frames()), (1, 2, 1));
    }

    // 2. A/V sync tighter half-VSync tolerance at 240 Hz
    #[test]
    fn test_av_sync_240hz_tight_tolerance() {
        let mut clock = AvSyncClock::from_hz(240).expect("240 Hz clock");
        assert_eq!(clock.half_vsync_tolerance_us(), 2_083);
        clock.update_audio_clock(500_000, 2_000_000);
        assert_eq!(clock.pace_frame(503_000, 503_000, 2_000_000), FramePacingDecision::HoldEarly);
        assert_eq!(clock.pace_frame(501_500, 501_500, 2_000_000), FramePacingDecision::Present);
        assert_eq!(clock.pace_frame(497_000, 497_000, 2_000_000), FramePacingDecision::DropLate);
    }

    // 3. Playback rate scaling (0.25x..=4.0x) and out-of-range rejection
    #[test]
    fn test_av_sync_playback_rate_scaling_and_bounds() {
        let mut clock = AvSyncClock::new(RefreshRate::Hz120).expect("120 Hz clock");
        assert!(clock.set_playback_rate(0.1, 0).is_err());
        assert!(clock.set_playback_rate(4.5, 0).is_err());
        assert!(clock.set_playback_rate(f64::NAN, 0).is_err());

        clock.update_audio_clock(1_000_000, 10_000_000);
        clock.set_playback_rate(2.0, 10_000_000).expect("2.0x rate");
        assert_eq!(clock.effective_media_time_us(10_100_000), 1_200_000);
        assert_eq!(clock.pace_frame(1_200_000, 1_200_000, 10_100_000), FramePacingDecision::Present);

        clock.set_playback_rate(0.5, 10_100_000).expect("0.5x rate");
        assert_eq!(clock.effective_media_time_us(10_200_000), 1_250_000);
    }

    // 4. Hybrid BOLA + EWMA ABR smooth ramp-up to 4K60 HDR10 without oscillation
    #[test]
    fn test_hybrid_abr_ramp_up_to_4k60_hdr10() {
        let ladder = AbrLadder::default_4k60_hdr10();
        let mut abr = HybridAbrController::new(ladder);
        assert_eq!(abr.current_rung().id, "480p30");

        // Feed sustained 45 Mbps link samples (5.625 MB per 1000 ms) with healthy 18s buffer.
        let mut prev_idx = 0usize;
        for _ in 0..12 {
            abr.record_download_sample(5_625_000, 1_000);
            let dec = abr.select_rung(18.0);
            // Must never jump more than +1 rung per step (smooth ramp, zero oscillation).
            assert!(dec.rung_index <= prev_idx + 1);
            assert!(dec.rung_index >= prev_idx);
            prev_idx = dec.rung_index;
        }

        let final_rung = abr.current_rung();
        assert_eq!(final_rung.id, "4k60_hdr10");
        assert_eq!(final_rung.width, 3840);
        assert_eq!(final_rung.height, 2160);
        assert_eq!(final_rung.fps, 60);
        assert!(final_rung.hdr10);
        assert_eq!(final_rung.pixel_layout, PixelPlaneLayout::P010Hdr10);
        assert_eq!(final_rung.color_primaries, ColorPrimaries::Bt2020Pq);
    }

    // 5. Hybrid ABR low-buffer panic downswitch (< 2.0s) and throughput drop
    #[test]
    fn test_hybrid_abr_low_buffer_panic_and_throughput_cap() {
        let mut abr = HybridAbrController::new(AbrLadder::default_4k60_hdr10());
        // Ramp up to 4K60 HDR10 first.
        for _ in 0..12 {
            abr.record_download_sample(6_000_000, 1_000);
            let _ = abr.select_rung(19.0);
        }
        assert_eq!(abr.current_rung().id, "4k60_hdr10");

        // Sudden buffer starvation (< 2.0s) triggers immediate panic drop to rung 0.
        let panic = abr.select_rung(1.4);
        assert_eq!(panic.reason, AbrSwitchReason::LowBufferPanic);
        assert_eq!(panic.rung_index, 0);
        assert_eq!(panic.rung.id, "480p30");

        // Recover buffer to 15s, but throttle bandwidth to ~5 Mbps -> capped at 720p30 (3 Mbps).
        for _ in 0..25 {
            abr.record_download_sample(625_000, 1_000); // 5 Mbps
            let _ = abr.select_rung(15.0);
        }
        assert_eq!(abr.current_rung().id, "720p30");
    }

    // 6. EME ClearKey negotiation, PSSH v1 request generation, and JSON license parsing
    #[test]
    fn test_eme_clearkey_pssh_and_json_license_parsing() {
        assert_eq!(
            MediaKeySystemAccess::request("com.widevine.alpha", &["cenc"], &["av01.0.08M.08"]),
            Err(EmeError::UnsupportedKeySystem)
        );
        let access = MediaKeySystemAccess::request(CLEARKEY_KEY_SYSTEM, &["cenc"], &["av01.0.12M.10"])
            .expect("ClearKey access");
        let mut media_keys = access.create_media_keys();
        let mut session = media_keys.create_session(MediaKeySessionType::Temporary);

        let kid: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
        ];
        let pssh = build_pssh_v1_box(COMMON_PSSH_SYSTEM_ID, &[kid], &[]);
        let req_bytes = session.generate_request("cenc", &pssh).expect("generate_request");
        let req_str = core::str::from_utf8(&req_bytes).expect("utf8 request");
        assert!(req_str.contains(&encode_base64url(&kid)));
        assert_eq!(session.requested_kids(), &[kid]);

        let license = alloc::format!(
            "{{\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{}\",\"k\":\"{}\"}}],\"type\":\"temporary\"}}",
            encode_base64url(&kid), encode_base64url(&key)
        );
        assert_eq!(session.update(license.as_bytes()).expect("license update"), 1);
        assert_eq!(session.lookup_key(&kid), Some(&key));
    }

    // 7. NIST SP 800-38A §F.5.1 AES-128-CTR official test vector verification
    #[test]
    fn test_aes128_ctr_nist_sp_800_38a_vector() {
        // NIST SP 800-38A Appendix F.5.1 (CTR-AES128.Encrypt)
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let iv: [u8; 16] = [
            0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
            0xfe, 0xff,
        ];
        let plaintext: [u8; 64] = [
            0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93,
            0x17, 0x2a, 0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c, 0x9e, 0xb7, 0x6f, 0xac,
            0x45, 0xaf, 0x8e, 0x51, 0x30, 0xc8, 0x1c, 0x46, 0xa3, 0x5c, 0xe4, 0x11, 0xe5, 0xfb,
            0xc1, 0x19, 0x1a, 0x0a, 0x52, 0xef, 0xf6, 0x9f, 0x24, 0x45, 0xdf, 0x4f, 0x9b, 0x17,
            0xad, 0x2b, 0x41, 0x7b, 0xe6, 0x6c, 0x37, 0x10,
        ];
        let expected_ciphertext: [u8; 64] = [
            0x87, 0x4d, 0x61, 0x91, 0xb6, 0x20, 0xe3, 0x26, 0x1b, 0xef, 0x68, 0x64, 0x99, 0x0d,
            0xb6, 0xce, 0x98, 0x06, 0xf6, 0x6b, 0x79, 0x70, 0xfd, 0xff, 0x86, 0x17, 0x18, 0x7b,
            0xb9, 0xff, 0xfd, 0xff, 0x5a, 0xe4, 0xdf, 0x3e, 0xdb, 0xd5, 0xd3, 0x5e, 0x5b, 0x4f,
            0x09, 0x02, 0x0d, 0xb0, 0x3e, 0xab, 0x1e, 0x03, 0x1d, 0xda, 0x2f, 0xbe, 0x03, 0xd1,
            0x79, 0x21, 0x70, 0xa0, 0xf3, 0x00, 0x9c, 0xee,
        ];

        let mut buf = plaintext;
        aes128_ctr_apply(&key, iv, &mut buf);
        assert_eq!(buf, expected_ciphertext);

        // Decrypt round-trip
        aes128_ctr_apply(&key, iv, &mut buf);
        assert_eq!(buf, plaintext);
    }

    // 8. ISO BMFF `cenc` subsample clear + encrypted spans round-trip via MediaKeys
    #[test]
    fn test_cenc_subsample_encrypt_decrypt_roundtrip() {
        let access =
            MediaKeySystemAccess::request(CLEARKEY_KEY_SYSTEM, &["cenc"], &["av01.0.12M.10"])
                .expect("ClearKey");
        let mut media_keys = access.create_media_keys();
        let mut session = media_keys.create_session(MediaKeySessionType::Temporary);

        let kid = [0xAA; 16];
        let key = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00];
        let license = alloc::format!(
            "{{\"keys\":[{{\"kty\":\"oct\",\"kid\":\"{}\",\"k\":\"{}\"}}]}}",
            encode_base64url(&kid),
            encode_base64url(&key)
        );
        session.update(license.as_bytes()).expect("update");
        assert_eq!(media_keys.attach_session_keys(&session), 1);

        // 8-byte cenc IV (zero-extended to 16-byte counter block).
        let iv8 = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let original: Vec<u8> = (0u8..50).collect();
        let subsamples = [
            CencSubsample {
                clear_bytes: 5,
                encrypted_bytes: 19,
            },
            CencSubsample {
                clear_bytes: 6,
                encrypted_bytes: 20,
            },
        ];

        let mut sample = original.clone();
        // Encrypt in-place
        media_keys
            .decrypt_cenc_sample(&kid, &iv8, &subsamples, &mut sample)
            .expect("encrypt");

        // Clear spans MUST remain untouched.
        assert_eq!(&sample[0..5], &original[0..5]);
        assert_eq!(&sample[24..30], &original[24..30]);
        // Encrypted spans MUST differ from plaintext.
        assert_ne!(&sample[5..24], &original[5..24]);
        assert_ne!(&sample[30..50], &original[30..50]);

        // Decrypt back to original
        media_keys
            .decrypt_cenc_sample(&kid, &iv8, &subsamples, &mut sample)
            .expect("decrypt");
        assert_eq!(sample, original);
    }

    // 9. Unknown `kid` refusal and malformed subsample rejection
    #[test]
    fn test_eme_unknown_kid_and_invalid_subsamples_refused() {
        let access =
            MediaKeySystemAccess::request(CLEARKEY_KEY_SYSTEM, &["keyids"], &["avc1.640033"])
                .expect("ClearKey");
        let media_keys = access.create_media_keys();

        let unknown_kid = [0xDE; 16];
        let mut payload = [0u8; 32];
        assert_eq!(
            media_keys.decrypt_cenc_sample(&unknown_kid, &[0u8; 8], &[], &mut payload),
            Err(EmeError::UnknownKeyId(unknown_kid))
        );

        // Mismatched subsample sum must be rejected without mutating payload.
        let key = [0x42u8; 16];
        let bad_subs = [CencSubsample {
            clear_bytes: 10,
            encrypted_bytes: 10,
        }];
        assert_eq!(
            cenc_ctr_apply_subsamples(&key, &[0u8; 8], &bad_subs, &mut payload),
            Err(EmeError::InvalidSubsampleLayout)
        );
    }

    // 10. ZeroCopyVideoFrame 4K60 HDR10 P010 validation & Qupid SXCH round-trip
    #[test]
    fn test_zero_copy_4k60_p010_hdr10_and_qupid_sxch_roundtrip() {
        let y_stride = 3840 * 2;
        let y_bytes = (y_stride as u64) * 2160;
        let uv_bytes = (y_stride as u64) * 1080;
        let frame = ZeroCopyVideoFrame::new(
            3840, 2160, 1_016_666, 1_000_000, 16_666,
            PixelPlaneLayout::P010Hdr10, ColorPrimaries::Bt2020Pq,
            Some(Hdr10Metadata::standard_1000_nit()),
            BufferHandle::DmaBuf { handle_id: 0xDEAD_BEEF_0001, modifier: 0 },
            &[
                PlaneDescriptor { offset_bytes: 0, stride_bytes: y_stride, height_lines: 2160 },
                PlaneDescriptor { offset_bytes: y_bytes, stride_bytes: y_stride, height_lines: 1080 },
            ],
        ).expect("valid 4K60 P010 frame");

        assert_eq!(frame.plane_count(), 2);
        assert_eq!(frame.total_footprint_bytes(), y_bytes + uv_bytes);

        let desc = frame.to_qupid_sxch_descriptor();
        assert_eq!(desc.magic, QUPID_SXCH_MAGIC);
        assert_ne!(desc.flags & QupidSxchDescriptor::FLAG_HDR10, 0);
        assert_ne!(desc.flags & QupidSxchDescriptor::FLAG_DMABUF, 0);
        assert_ne!(desc.flags & QupidSxchDescriptor::FLAG_UHD_4K, 0);
        assert_eq!(QupidSxchDescriptor::decode_bytes(&desc.encode_bytes()).expect("decode SXCH"), desc);
    }

    // 11. ZeroCopyVideoFrame plane stride, overlap, odd 4:2:0, and SHM bounds validation
    #[test]
    fn test_zero_copy_frame_stride_and_bounds_validation() {
        let shm = |id, cap| BufferHandle::SharedMemory { region_id: id, total_bytes: cap };
        let pd = |o, s, h| PlaneDescriptor { offset_bytes: o, stride_bytes: s, height_lines: h };

        // Stride too small for P010 (needs >= 3840 * 2 = 7680).
        let err = ZeroCopyVideoFrame::new(
            3840, 2160, 0, 0, 16_666, PixelPlaneLayout::P010Hdr10, ColorPrimaries::Bt2020Pq,
            None, shm(1, 64 * 1024 * 1024), &[pd(0, 3840, 2160), pd(3840 * 2160, 7680, 1080)],
        );
        assert_eq!(err, Err(FrameLayoutError::StrideTooSmall { plane_index: 0, stride: 3840, min_required: 7680 }));

        // Overlapping planes rejected for NV12.
        let overlap = ZeroCopyVideoFrame::new(
            1920, 1080, 0, 0, 16_666, PixelPlaneLayout::Nv12, ColorPrimaries::Bt709,
            None, shm(2, 8 * 1024 * 1024), &[pd(0, 1920, 1080), pd(1920 * 500, 1920, 540)],
        );
        assert_eq!(overlap, Err(FrameLayoutError::OverlappingPlanes { plane_a: 0, plane_b: 1 }));

        // Odd dimensions rejected for I420.
        let odd = ZeroCopyVideoFrame::new(
            1921, 1080, 0, 0, 16_666, PixelPlaneLayout::I420, ColorPrimaries::Bt709,
            None, shm(3, 8 * 1024 * 1024), &[],
        );
        assert_eq!(odd, Err(FrameLayoutError::OddDimensionFor420 { width: 1921, height: 1080 }));

        // Exceeding SHM capacity rejected for RGBA8.
        let oob = ZeroCopyVideoFrame::new(
            1920, 1080, 0, 0, 16_666, PixelPlaneLayout::Rgba8, ColorPrimaries::Bt709,
            None, shm(4, 1024), &[pd(0, 1920 * 4, 1080)],
        );
        assert_eq!(oob, Err(FrameLayoutError::ExceedsBufferCapacity { required_end: 1920 * 4 * 1080, capacity: 1024 }));
    }

    // 12. Pure no_std ln_f64 accuracy check
    #[test]
    fn test_ln_f64_accuracy() {
        let cases = [
            (1.0_f64, 0.0_f64),
            (2.0_f64, core::f64::consts::LN_2),
            (10.0_f64, core::f64::consts::LN_10),
            (25_000_000.0 / 1_200_000.0, 3.036554268074246),
        ];
        for (x, expected) in cases {
            let got = ln_f64(x);
            assert!(
                (got - expected).abs() < 1e-9,
                "ln({}) = {}, expected {}",
                x,
                got,
                expected
            );
        }
    }
}
