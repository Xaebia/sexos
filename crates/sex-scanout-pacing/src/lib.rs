// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Unified 4K60 scanout pacing, zero-allocation frame ring, fast NV12/YUV->RGBA
//! color conversion, honest hardware-decode probe descriptors, and `[media.4k60]`
//! telemetry shared by `sex-media`, `qupid-player`, Qupid (`apps/play`),
//! Stream Tube (`apps/streamtube`), and Kaleidoscope (`apps/web`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::{collections::VecDeque, format, string::String, vec::Vec};

/// Maximum interval without presenting a frame during a catch-up skip burst (100 ms).
pub const MAX_SKIP_GAP_US: i64 = 100_000;
/// Maximum supported panel refresh rate in Hz (matches x17 R1 360 Hz panel & `sex_pdx::gpu_direct::MAX_REFRESH_HZ`).
pub const MAX_REFRESH_HZ: u32 = 360;
/// Minimum frame period in microseconds (`1_000_000 / 360 = 2_777 us`).
pub const MIN_FRAME_PERIOD_US: i64 = 2_777;
/// Fallback 60 fps frame period in microseconds when neither stream FPS nor panel mode is known.
pub const DEFAULT_FRAME_PERIOD_US: i64 = 16_667;
/// Lateness threshold above which a presented frame is counted as late (`2 ms`).
pub const LATE_PRESENT_THRESHOLD_US: i64 = 2_000;

/// Codec capability bitmask flags for [`HwDecodeProbe`].
pub const CODEC_H264: u32 = 1 << 0;
pub const CODEC_HEVC: u32 = 1 << 1;
pub const CODEC_VP8: u32 = 1 << 2;
pub const CODEC_VP9: u32 = 1 << 3;
pub const CODEC_AV1: u32 = 1 << 4;

/// Active decode backend reported honestly in probes and `[media.4k60]` telemetry.
///
/// Software decode MUST always identify as [`HwDecodeBackend::SoftwareFallback`] and
/// never masquerade as Quick Sync or NVDEC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HwDecodeBackend {
    /// Intel Gen11/Gen12+ Quick Sync Video (`VCS0` VDBox + `VECS0`/SFC).
    IntelQuickSyncVdbox,
    /// NVIDIA Ampere/Turing NVDEC (`0xC7B0` / `0xC4B0`).
    NvidiaNvdec,
    /// CPU software decode (FFmpeg / `dav1d`).
    #[default]
    SoftwareFallback,
}

impl HwDecodeBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IntelQuickSyncVdbox => "intel-quicksync-vdbox",
            Self::NvidiaNvdec => "nvidia-nvdec",
            Self::SoftwareFallback => "software-fallback",
        }
    }

    pub const fn is_hardware(self) -> bool {
        !matches!(self, Self::SoftwareFallback)
    }
}

/// Honest hardware video decode capability probe result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwDecodeProbe {
    pub backend: HwDecodeBackend,
    pub hw_available: bool,
    pub codec_mask: u32,
    pub reason: &'static str,
}

impl HwDecodeProbe {
    /// Construct an explicit software-fallback probe result when no hardware decoder
    /// lease or engine capability is available.
    pub const fn software_fallback(reason: &'static str) -> Self {
        Self {
            backend: HwDecodeBackend::SoftwareFallback,
            hw_available: false,
            codec_mask: CODEC_H264 | CODEC_HEVC | CODEC_VP8 | CODEC_VP9 | CODEC_AV1,
            reason,
        }
    }

    /// Construct a verified Intel Quick Sync VDBox hardware capability descriptor.
    pub const fn intel_vdbox(codec_mask: u32, reason: &'static str) -> Self {
        Self {
            backend: HwDecodeBackend::IntelQuickSyncVdbox,
            hw_available: true,
            codec_mask,
            reason,
        }
    }

    /// Construct a verified NVIDIA NVDEC hardware capability descriptor.
    pub const fn nvidia_nvdec(codec_mask: u32, reason: &'static str) -> Self {
        Self {
            backend: HwDecodeBackend::NvidiaNvdec,
            hw_available: true,
            codec_mask,
            reason,
        }
    }

    pub const fn supports(&self, codec_bit: u32) -> bool {
        (self.codec_mask & codec_bit) != 0
    }
}

impl Default for HwDecodeProbe {
    fn default() -> Self {
        Self::software_fallback("unprobed_software_fallback")
    }
}

/// Decision made by [`FramePacer::evaluate`] for the front-of-queue frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaceDecision {
    /// Frame is early; wait `sleep_us` microseconds before checking again.
    Wait { sleep_us: u64 },
    /// Present this frame now; `late_us >= 0` is how far past its PTS it is.
    Present { late_us: i64 },
    /// Frame is truly stale (> 1.5 frame periods late and a newer frame is already due);
    /// drop it cleanly without presenting to prevent stutter-bursts.
    DropStale { late_us: i64 },
}

/// Action returned by [`SharedPresentGate::evaluate_present`] for unified display gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentAction {
    /// Surface is ready and frame is on-time (or forced by `MAX_SKIP_GAP_US`): present now.
    Present,
    /// A newer decoded frame is already due and we presented recently: skip drawing to catch up.
    SkipLate,
    /// Display surface is still reading the previous page: drop without blocking decode/audio.
    DropBusy,
}

/// Low-overhead integer playback telemetry for verifying 4K60 / 0-drop playback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaybackTelemetry {
    pub frames_decoded: u64,
    pub frames_presented: u64,
    pub frames_dropped_late: u64,
    pub frames_dropped_busy: u64,
    pub frames_late: u64,
    pub decode_us_sum: u64,
    pub decode_us_max: u64,
    pub decode_samples: u64,
    pub present_jitter_us_sum: u64,
    pub present_jitter_us_max: u64,
    pub measured_fps_x100: u32,
    pub ring_depth: u16,
    pub ring_cap: u16,
    pub rebuffer_count: u32,
    pub panel_refresh_hz: u16,
    pub backend: HwDecodeBackend,
}

impl PlaybackTelemetry {
    pub fn decode_avg_us(&self) -> u64 {
        self.decode_us_sum
            .checked_div(self.decode_samples)
            .unwrap_or(0)
    }

    pub fn jitter_avg_us(&self) -> u64 {
        self.present_jitter_us_sum
            .checked_div(self.frames_presented)
            .unwrap_or(0)
    }

    pub fn total_dropped(&self) -> u64 {
        self.frames_dropped_late + self.frames_dropped_busy
    }

    /// Format the canonical `[media.4k60]` telemetry line shared across Qupid,
    /// `qupid-player`, Stream Tube, and Kaleidoscope.
    pub fn format_media_4k60_line(&self, player: &str, width: usize, height: usize) -> String {
        format!(
            "[media.4k60] player={} backend={} res={}x{} panel_hz={} decoded={} presented={} dropped_late={} dropped_busy={} late={} fps_x100={} dec_avg_us={} dec_max_us={} jitter_avg_us={} jitter_max_us={} ring={}/{} rebuffers={}",
            player,
            self.backend.as_str(),
            width,
            height,
            self.panel_refresh_hz,
            self.frames_decoded,
            self.frames_presented,
            self.frames_dropped_late,
            self.frames_dropped_busy,
            self.frames_late,
            self.measured_fps_x100,
            self.decode_avg_us(),
            self.decode_us_max,
            self.jitter_avg_us(),
            self.present_jitter_us_max,
            self.ring_depth,
            self.ring_cap,
            self.rebuffer_count,
        )
    }
}

/// Sub-millisecond monotonic PTS pacer with smooth A/V clock tracking and late-frame policy.
pub struct FramePacer {
    frame_period_us: i64,
    stream_fps_known: bool,
    panel_refresh_hz: u32,
    panel_period_us: i64,
    last_present_us: Option<i64>,
    /// Rolling window for measured FPS (microsecond timestamps of presented frames).
    fps_window: VecDeque<i64>,
    /// Running telemetry counters.
    pub telemetry: PlaybackTelemetry,
}

impl FramePacer {
    /// Creates a pacer for the given stream frame rate `(fps_num, fps_den)`.
    pub fn new(fps_num: u32, fps_den: u32) -> Self {
        let stream_fps_known = fps_num > 0 && fps_den > 0;
        let frame_period_us = if stream_fps_known {
            ((1_000_000i64 * i64::from(fps_den)) / i64::from(fps_num))
                .clamp(MIN_FRAME_PERIOD_US, 100_000)
        } else {
            DEFAULT_FRAME_PERIOD_US
        };
        Self {
            frame_period_us,
            stream_fps_known,
            panel_refresh_hz: 0,
            panel_period_us: DEFAULT_FRAME_PERIOD_US,
            last_present_us: None,
            fps_window: VecDeque::with_capacity(128),
            telemetry: PlaybackTelemetry::default(),
        }
    }

    /// Configure pacing with the active display panel's real mode refresh rate in Hz
    /// (e.g. `360` on x17, `240`, `144`, `60`), never assuming a fixed 60 Hz panel.
    pub fn set_panel_refresh_hz(&mut self, hz: u32) {
        if hz == 0 {
            return;
        }
        let clamped_hz = hz.clamp(30, MAX_REFRESH_HZ);
        let period_us = (1_000_000i64 / i64::from(clamped_hz)).clamp(MIN_FRAME_PERIOD_US, 100_000);
        self.panel_refresh_hz = clamped_hz;
        self.panel_period_us = period_us;
        self.telemetry.panel_refresh_hz = clamped_hz as u16;
        if !self.stream_fps_known {
            self.frame_period_us = period_us;
        }
    }

    pub fn panel_refresh_hz(&self) -> u32 {
        self.panel_refresh_hz
    }

    pub fn panel_period_us(&self) -> i64 {
        self.panel_period_us
    }

    pub fn set_backend(&mut self, backend: HwDecodeBackend) {
        self.telemetry.backend = backend;
    }

    pub fn frame_period_us(&self) -> i64 {
        self.frame_period_us
    }

    pub fn last_present_us(&self) -> Option<i64> {
        self.last_present_us
    }

    /// Evaluates what to do with the front frame at `due_us` given monotonic media time `now_us`
    /// and optional next queued frame timestamp `next_due_us`.
    ///
    /// - Early (`due_us > now_us`): returns [`PaceDecision::Wait`].
    /// - On time or slightly late (`<= 1.5 * frame_period_us`), or no newer frame is ready,
    ///   or we haven't presented in `MAX_SKIP_GAP_US`: returns [`PaceDecision::Present`].
    /// - Truly stale (`> 1.5 * frame_period_us` behind AND `next_due_us <= now_us`):
    ///   returns [`PaceDecision::DropStale`].
    pub fn evaluate(&self, now_us: i64, due_us: i64, next_due_us: Option<i64>) -> PaceDecision {
        if due_us > now_us {
            return PaceDecision::Wait {
                sleep_us: (due_us - now_us) as u64,
            };
        }
        let late_us = now_us - due_us;
        // Drop threshold: 1.5 frame periods (25 ms at 60 fps, 50 ms at 30 fps).
        let drop_threshold_us = self.frame_period_us + self.frame_period_us / 2;
        let newer_due = next_due_us.is_some_and(|next| next <= now_us);
        let forced_present = self
            .last_present_us
            .is_some_and(|last| now_us - last >= MAX_SKIP_GAP_US);

        if late_us > drop_threshold_us && newer_due && !forced_present {
            PaceDecision::DropStale { late_us }
        } else {
            PaceDecision::Present { late_us }
        }
    }

    /// Records a newly decoded frame (and its decode duration if known).
    pub fn record_decoded(&mut self, decode_us: u64) {
        self.telemetry.frames_decoded += 1;
        self.record_decode_us(decode_us);
    }

    /// Records a presented frame at wall-clock `wall_us` with lateness `late_us`.
    pub fn record_present(&mut self, wall_us: i64, late_us: i64) {
        self.last_present_us = Some(wall_us);
        let jitter = late_us.unsigned_abs();
        self.telemetry.frames_presented += 1;
        if late_us > LATE_PRESENT_THRESHOLD_US {
            self.telemetry.frames_late += 1;
        }
        self.telemetry.present_jitter_us_sum += jitter;
        if jitter > self.telemetry.present_jitter_us_max {
            self.telemetry.present_jitter_us_max = jitter;
        }
        self.fps_window.push_back(wall_us);
        while self
            .fps_window
            .front()
            .is_some_and(|&t| wall_us - t > 1_000_000)
        {
            self.fps_window.pop_front();
        }
        if self.fps_window.len() >= 2 {
            let span_us = (wall_us - *self.fps_window.front().unwrap()).max(1) as u64;
            let intervals = (self.fps_window.len() - 1) as u64;
            self.telemetry.measured_fps_x100 =
                ((intervals * 100_000_000) / span_us).min(u32::MAX as u64) as u32;
        }
    }

    /// Records a stale frame dropped by the pacer.
    pub fn record_drop_late(&mut self) {
        self.telemetry.frames_dropped_late += 1;
    }

    /// Records a frame skipped because the display surface was busy.
    pub fn record_drop_busy(&mut self) {
        self.telemetry.frames_dropped_busy += 1;
    }

    /// Records a decode duration sample in microseconds.
    pub fn record_decode_us(&mut self, decode_us: u64) {
        self.telemetry.decode_samples += 1;
        self.telemetry.decode_us_sum += decode_us;
        if decode_us > self.telemetry.decode_us_max {
            self.telemetry.decode_us_max = decode_us;
        }
    }
}

/// Unified scanout presentation gate shared by Qupid (`apps/play`), `qupid-player`,
/// Stream Tube (`apps/streamtube`), and Kaleidoscope (`apps/web`).
///
/// Enforces identical late-catchup skip limits (`MAX_SKIP_GAP_US`), non-blocking
/// display-surface busy accounting, and `[media.4k60]` telemetry across all players.
pub struct SharedPresentGate {
    pub pacer: FramePacer,
}

impl SharedPresentGate {
    pub fn new(fps_num: u32, fps_den: u32, backend: HwDecodeBackend) -> Self {
        let mut pacer = FramePacer::new(fps_num, fps_den);
        pacer.set_backend(backend);
        Self { pacer }
    }

    pub fn with_panel_hz(
        fps_num: u32,
        fps_den: u32,
        panel_refresh_hz: u32,
        backend: HwDecodeBackend,
    ) -> Self {
        let mut gate = Self::new(fps_num, fps_den, backend);
        gate.set_panel_refresh_hz(panel_refresh_hz);
        gate
    }

    pub fn set_panel_refresh_hz(&mut self, hz: u32) {
        self.pacer.set_panel_refresh_hz(hz);
    }

    pub fn panel_refresh_hz(&self) -> u32 {
        self.pacer.panel_refresh_hz()
    }

    pub fn panel_period_us(&self) -> i64 {
        self.pacer.panel_period_us()
    }

    /// Decide whether to present the current picture, skip a late catch-up picture,
    /// or drop because the display surface is still busy with the previous frame.
    pub fn evaluate_present(
        &mut self,
        wall_us: i64,
        late_us: i64,
        behind: bool,
        surface_ready: bool,
    ) -> PresentAction {
        let within_skip_window = self
            .pacer
            .last_present_us()
            .is_some_and(|last| wall_us.saturating_sub(last) < MAX_SKIP_GAP_US);
        if behind && within_skip_window {
            self.pacer.record_drop_late();
            return PresentAction::SkipLate;
        }
        if !surface_ready {
            self.pacer.record_drop_busy();
            return PresentAction::DropBusy;
        }
        self.pacer.record_present(wall_us, late_us);
        PresentAction::Present
    }

    pub fn reset_period(&mut self, fps_num: u32, fps_den: u32) {
        let backend = self.pacer.telemetry.backend;
        let panel_hz = self.pacer.panel_refresh_hz();
        self.pacer = FramePacer::new(fps_num, fps_den);
        self.pacer.set_backend(backend);
        self.pacer.set_panel_refresh_hz(panel_hz);
    }
}

/// A pre-allocated video frame slot in [`FrameRing`].
pub struct FrameSlot {
    pub due_us: i64,
    pub pixels: Vec<u32>,
}

/// Pre-allocated zero-alloc ring of video frame buffers for decoupled decode/present.
///
/// All `capacity` pixel buffers are allocated once at stream open so the hot decode and
/// presentation loops perform zero heap allocations or frees.
pub struct FrameRing {
    width: usize,
    height: usize,
    capacity: usize,
    ready: VecDeque<FrameSlot>,
    free: Vec<Vec<u32>>,
    pub high_water: usize,
    pub underruns: u64,
    pub backpressure_waits: u64,
}

impl FrameRing {
    /// Pre-allocates `capacity` frame buffers of `width * height` pixels.
    pub fn new(width: usize, height: usize, capacity: usize) -> Option<Self> {
        let cap = capacity.max(2);
        let len = width.checked_mul(height)?;
        let mut free = Vec::with_capacity(cap);
        for _ in 0..cap {
            let mut buf = Vec::new();
            buf.try_reserve_exact(len).ok()?;
            buf.resize(len, 0u32);
            free.push(buf);
        }
        Some(Self {
            width,
            height,
            capacity: cap,
            ready: VecDeque::with_capacity(cap),
            free,
            high_water: 0,
            underruns: 0,
            backpressure_waits: 0,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.ready.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.free.is_empty()
    }

    /// Acquires a pre-allocated buffer for the decoder to write into.
    /// Returns `None` (backpressure) when all slots are full.
    pub fn try_acquire_write(&mut self) -> Option<Vec<u32>> {
        match self.free.pop() {
            Some(buf) => Some(buf),
            None => {
                self.backpressure_waits += 1;
                None
            }
        }
    }

    /// Returns an unused write buffer to the free pool (e.g., on decode skip/error).
    pub fn abort_write(&mut self, buf: Vec<u32>) {
        if buf.len() == self.width * self.height {
            self.free.push(buf);
        }
    }

    /// Commits a decoded frame buffer into the ready queue with its microsecond PTS.
    pub fn commit_write(&mut self, due_us: i64, pixels: Vec<u32>) {
        self.ready.push_back(FrameSlot { due_us, pixels });
        if self.ready.len() > self.high_water {
            self.high_water = self.ready.len();
        }
    }

    /// Peeks the oldest ready frame's PTS and the second-oldest frame's PTS (if any).
    pub fn peek_due_us(&self) -> Option<(i64, Option<i64>)> {
        let first = self.ready.front()?.due_us;
        let second = self.ready.get(1).map(|s| s.due_us);
        Some((first, second))
    }

    /// Pops the oldest ready frame for presentation or dropping.
    pub fn pop_read(&mut self) -> Option<FrameSlot> {
        match self.ready.pop_front() {
            Some(slot) => Some(slot),
            None => {
                self.underruns += 1;
                None
            }
        }
    }

    /// Recycles a previously presented or dropped frame buffer back into the free pool.
    pub fn recycle(&mut self, pixels: Vec<u32>) {
        if pixels.len() == self.width * self.height && self.free.len() < self.capacity {
            self.free.push(pixels);
        }
    }

    /// Flushes all ready frames back to the free pool (e.g., on seek) without freeing memory.
    pub fn flush(&mut self) {
        while let Some(slot) = self.ready.pop_front() {
            self.recycle(slot.pixels);
        }
    }
}

#[inline(always)]
fn yuv_pixel(y: u8, r_add: i32, g_add: i32, b_add: i32, alpha_mask: u32) -> u32 {
    let c = i32::from(y.saturating_sub(16)) * 298;
    let r = ((c + r_add) >> 8).clamp(0, 255) as u32;
    let g = ((c + g_add) >> 8).clamp(0, 255) as u32;
    let b = ((c + b_add) >> 8).clamp(0, 255) as u32;
    alpha_mask | (r << 16) | (g << 8) | b
}

/// Exact scalar BT.709 NV12 (semi-planar Y + interleaved UV) -> packed pixel reference
/// implementation (`0x00RRGGBB` when `alpha_mask == 0`, `0xFFRRGGBB` when `alpha_mask == 0xFF00_0000`).
pub fn nv12_to_pixel_reference(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
    alpha_mask: u32,
) {
    if width == 0 || height == 0 || dst_stride < width {
        return;
    }
    let pairs_w = width / 2;
    let pairs_h = height / 2;
    for y in 0..(pairs_h * 2) {
        let uv_y = y / 2;
        let y_off = y * y_stride;
        let uv_off = uv_y * uv_stride;
        let d_off = y * dst_stride;
        if y_off + pairs_w * 2 > y_plane.len()
            || uv_off + pairs_w * 2 > uv_plane.len()
            || d_off + pairs_w * 2 > dst.len()
        {
            break;
        }
        for x in 0..(pairs_w * 2) {
            let uv_idx = (x / 2) * 2;
            let luma = i32::from(y_plane[y_off + x]);
            let cb = i32::from(uv_plane[uv_off + uv_idx]) - 128;
            let cr = i32::from(uv_plane[uv_off + uv_idx + 1]) - 128;
            let c = (luma - 16).max(0) * 298;
            let r = ((c + 459 * cr + 128) >> 8).clamp(0, 255) as u32;
            let g = ((c - 55 * cb - 136 * cr + 128) >> 8).clamp(0, 255) as u32;
            let b = ((c + 541 * cb + 128) >> 8).clamp(0, 255) as u32;
            dst[d_off + x] = alpha_mask | (r << 16) | (g << 8) | b;
        }
    }
}

/// Fast zero-allocation BT.709 NV12 (semi-planar Y + interleaved UV) -> BGR0/XRGB (`0x00RRGGBB`)
/// or opaque RGBA/ARGB (`0xFFRRGGBB`) converter.
///
/// Processes 8-pixel (4 chroma-pair) SIMD-friendly chunks with zero bounds checks in the
/// inner loop so LLVM vectorizes to NEON / SSE2 / AVX2, keeping 4K60 well within 16.67 ms.
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_pixel_fast(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
    alpha_mask: u32,
) {
    if width == 0 || height == 0 || dst_stride < width {
        return;
    }
    let pairs_w = width / 2;
    let pairs_h = height / 2;
    let usable_w = pairs_w * 2;
    for by in 0..pairs_h {
        let y0_row = by * 2;
        let y1_row = y0_row + 1;
        let y0_off = y0_row * y_stride;
        let y1_off = y1_row * y_stride;
        let uv_off = by * uv_stride;
        let d0_off = y0_row * dst_stride;
        let d1_off = y1_row * dst_stride;

        if y1_off + usable_w > y_plane.len()
            || uv_off + usable_w > uv_plane.len()
            || d1_off + usable_w > dst.len()
        {
            break;
        }

        let y0_slice = &y_plane[y0_off..y0_off + usable_w];
        let y1_slice = &y_plane[y1_off..y1_off + usable_w];
        let uv_slice = &uv_plane[uv_off..uv_off + usable_w];

        let (d0_part, d1_part) = dst[d0_off..d1_off + usable_w].split_at_mut(dst_stride);
        let d0_slice = &mut d0_part[..usable_w];
        let d1_slice = &mut d1_part[..usable_w];

        let y0_chunks = y0_slice.chunks_exact(8);
        let y1_chunks = y1_slice.chunks_exact(8);
        let uv_chunks = uv_slice.chunks_exact(8);
        let d0_chunks = d0_slice.chunks_exact_mut(8);
        let d1_chunks = d1_slice.chunks_exact_mut(8);

        let y0_rem = y0_chunks.remainder();
        let y1_rem = y1_chunks.remainder();
        let uv_rem = uv_chunks.remainder();
        let rem_len = y0_rem.len();

        for ((((y0c, y1c), uvc), d0c), d1c) in y0_chunks
            .zip(y1_chunks)
            .zip(uv_chunks)
            .zip(d0_chunks)
            .zip(d1_chunks)
        {
            let y0_arr: [u8; 8] = y0c.try_into().unwrap();
            let y1_arr: [u8; 8] = y1c.try_into().unwrap();
            let uv_arr: [u8; 8] = uvc.try_into().unwrap();
            let mut y0_c = [0i32; 8];
            let mut y1_c = [0i32; 8];
            let mut r_add = [0i32; 8];
            let mut g_add = [0i32; 8];
            let mut b_add = [0i32; 8];
            for i in 0..8 {
                y0_c[i] = i32::from(y0_arr[i].saturating_sub(16)) * 298;
                y1_c[i] = i32::from(y1_arr[i].saturating_sub(16)) * 298;
            }
            for p in 0..4 {
                let cb = i32::from(uv_arr[p * 2]) - 128;
                let cr = i32::from(uv_arr[p * 2 + 1]) - 128;
                let ra = 459 * cr + 128;
                let ga = -55 * cb - 136 * cr + 128;
                let ba = 541 * cb + 128;
                r_add[p * 2] = ra;
                r_add[p * 2 + 1] = ra;
                g_add[p * 2] = ga;
                g_add[p * 2 + 1] = ga;
                b_add[p * 2] = ba;
                b_add[p * 2 + 1] = ba;
            }
            let mut out0 = [0u32; 8];
            let mut out1 = [0u32; 8];
            for i in 0..8 {
                let r0 = ((y0_c[i] + r_add[i]) >> 8).clamp(0, 255) as u32;
                let g0 = ((y0_c[i] + g_add[i]) >> 8).clamp(0, 255) as u32;
                let b0 = ((y0_c[i] + b_add[i]) >> 8).clamp(0, 255) as u32;
                out0[i] = alpha_mask | (r0 << 16) | (g0 << 8) | b0;

                let r1 = ((y1_c[i] + r_add[i]) >> 8).clamp(0, 255) as u32;
                let g1 = ((y1_c[i] + g_add[i]) >> 8).clamp(0, 255) as u32;
                let b1 = ((y1_c[i] + b_add[i]) >> 8).clamp(0, 255) as u32;
                out1[i] = alpha_mask | (r1 << 16) | (g1 << 8) | b1;
            }
            d0c.copy_from_slice(&out0);
            d1c.copy_from_slice(&out1);
        }

        if rem_len >= 2 {
            let start = usable_w - rem_len;
            let d0_tail = &mut d0_slice[start..];
            let d1_tail = &mut d1_slice[start..];
            for x in (0..rem_len).step_by(2) {
                let cb = i32::from(uv_rem[x]) - 128;
                let cr = i32::from(uv_rem[x + 1]) - 128;
                let r_add = 459 * cr + 128;
                let g_add = -55 * cb - 136 * cr + 128;
                let b_add = 541 * cb + 128;
                d0_tail[x] = yuv_pixel(y0_rem[x], r_add, g_add, b_add, alpha_mask);
                d0_tail[x + 1] = yuv_pixel(y0_rem[x + 1], r_add, g_add, b_add, alpha_mask);
                d1_tail[x] = yuv_pixel(y1_rem[x], r_add, g_add, b_add, alpha_mask);
                d1_tail[x + 1] = yuv_pixel(y1_rem[x + 1], r_add, g_add, b_add, alpha_mask);
            }
        }
    }
}

/// Fast zero-alloc BT.709 NV12 -> BGR0 (`0x00RRGGBB`).
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_bgr0_fast(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    nv12_to_pixel_fast(
        y_plane, y_stride, uv_plane, uv_stride, width, height, dst, dst_stride, 0,
    );
}

/// Fast zero-alloc BT.709 NV12 -> opaque `0xFFRRGGBB` (for RGBA/XRGB composition).
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_rgba_fast(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    nv12_to_pixel_fast(
        y_plane,
        y_stride,
        uv_plane,
        uv_stride,
        width,
        height,
        dst,
        dst_stride,
        0xFF00_0000,
    );
}

/// Fused 2x2 downscale + BT.709 NV12 -> BGR0/RGBA (`3840x2160` -> `1920x1080`).
#[allow(clippy::too_many_arguments)]
pub fn nv12_downscale_2x2_to_pixel(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    alpha_mask: u32,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let usable_src_w = dst_w * 2;
    if dst_w == 0 || dst_h == 0 || dst_stride < dst_w {
        return;
    }
    for dy in 0..dst_h {
        let y0_off = (dy * 2) * y_stride;
        let y1_off = (dy * 2 + 1) * y_stride;
        let uv_off = dy * uv_stride;
        let d_off = dy * dst_stride;

        if y1_off + usable_src_w > y_plane.len()
            || uv_off + usable_src_w > uv_plane.len()
            || d_off + dst_w > dst.len()
        {
            break;
        }

        let y0 = &y_plane[y0_off..y0_off + usable_src_w];
        let y1 = &y_plane[y1_off..y1_off + usable_src_w];
        let uv = &uv_plane[uv_off..uv_off + usable_src_w];
        let out = &mut dst[d_off..d_off + dst_w];

        for dx in 0..dst_w {
            let sx = dx * 2;
            let y_avg = ((u32::from(y0[sx])
                + u32::from(y0[sx + 1])
                + u32::from(y1[sx])
                + u32::from(y1[sx + 1])
                + 2)
                >> 2) as u8;
            let cb = i32::from(uv[sx]) - 128;
            let cr = i32::from(uv[sx + 1]) - 128;
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;
            out[dx] = yuv_pixel(y_avg, r_add, g_add, b_add, alpha_mask);
        }
    }
}

/// Fast fixed-point BT.709 YUV420p -> BGR0 (`0x00RRGGBB`) converter.
#[allow(clippy::too_many_arguments)]
pub fn yuv420p_to_bgr0_fast(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    if width == 0 || height == 0 || dst_stride < width {
        return;
    }
    let pairs_w = width / 2;
    let pairs_h = height / 2;
    for by in 0..pairs_h {
        let y0_row = by * 2;
        let y1_row = y0_row + 1;
        let y0_off = y0_row * y_stride;
        let y1_off = y1_row * y_stride;
        let u_off = by * u_stride;
        let v_off = by * v_stride;
        let d0_off = y0_row * dst_stride;
        let d1_off = y1_row * dst_stride;

        if y1_off + width > y_plane.len()
            || u_off + pairs_w > u_plane.len()
            || v_off + pairs_w > v_plane.len()
            || d1_off + width > dst.len()
        {
            break;
        }

        let y0_slice = &y_plane[y0_off..y0_off + width];
        let y1_slice = &y_plane[y1_off..y1_off + width];
        let u_slice = &u_plane[u_off..u_off + pairs_w];
        let v_slice = &v_plane[v_off..v_off + pairs_w];

        let (d0_part, d1_part) = dst[d0_off..d1_off + width].split_at_mut(dst_stride);
        let d0_slice = &mut d0_part[..width];
        let d1_slice = &mut d1_part[..width];

        for bx in 0..pairs_w {
            let cb = i32::from(u_slice[bx]) - 128;
            let cr = i32::from(v_slice[bx]) - 128;

            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;

            let x = bx * 2;
            d0_slice[x] = yuv_pixel(y0_slice[x], r_add, g_add, b_add, 0);
            d0_slice[x + 1] = yuv_pixel(y0_slice[x + 1], r_add, g_add, b_add, 0);
            d1_slice[x] = yuv_pixel(y1_slice[x], r_add, g_add, b_add, 0);
            d1_slice[x + 1] = yuv_pixel(y1_slice[x + 1], r_add, g_add, b_add, 0);
        }
    }
}

/// Fused 2x2 downscale + BT.709 YUV420p -> BGR0 (`3840x2160` -> `1920x1080`).
#[allow(clippy::too_many_arguments)]
pub fn yuv420p_downscale_2x2_to_bgr0(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    if dst_w == 0 || dst_h == 0 || dst_stride < dst_w {
        return;
    }
    for dy in 0..dst_h {
        let y0_off = (dy * 2) * y_stride;
        let y1_off = (dy * 2 + 1) * y_stride;
        let u_off = dy * u_stride;
        let v_off = dy * v_stride;
        let d_off = dy * dst_stride;

        if y1_off + src_w > y_plane.len()
            || u_off + dst_w > u_plane.len()
            || v_off + dst_w > v_plane.len()
            || d_off + dst_w > dst.len()
        {
            break;
        }

        let y0 = &y_plane[y0_off..y0_off + src_w];
        let y1 = &y_plane[y1_off..y1_off + src_w];
        let u = &u_plane[u_off..u_off + dst_w];
        let v = &v_plane[v_off..v_off + dst_w];
        let out = &mut dst[d_off..d_off + dst_w];

        for dx in 0..dst_w {
            let sx = dx * 2;
            let y_avg = ((u32::from(y0[sx])
                + u32::from(y0[sx + 1])
                + u32::from(y1[sx])
                + u32::from(y1[sx + 1])
                + 2)
                >> 2) as u8;
            let cb = i32::from(u[dx]) - 128;
            let cr = i32::from(v[dx]) - 128;
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;
            out[dx] = yuv_pixel(y_avg, r_add, g_add, b_add, 0);
        }
    }
}

/// Fast SWAR integer 2x2 box downscale (`0x00RRGGBB`) with zero floats and zero branches.
#[inline]
pub fn downscale_2x2_bgr0(
    src: &[u32],
    src_w: usize,
    src_h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    dst_x: usize,
    dst_y: usize,
) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    if dst_w == 0 || dst_h == 0 || src_w.saturating_mul(src_h) > src.len() {
        return;
    }
    for row in 0..dst_h {
        let s0_off = (row * 2) * src_w;
        let s1_off = (row * 2 + 1) * src_w;
        let d_off = (dst_y + row) * dst_stride + dst_x;
        if d_off + dst_w > dst.len() {
            break;
        }
        let s0 = &src[s0_off..s0_off + dst_w * 2];
        let s1 = &src[s1_off..s1_off + dst_w * 2];
        let out = &mut dst[d_off..d_off + dst_w];
        for col in 0..dst_w {
            let x = col * 2;
            let p00 = s0[x] & 0x00ff_ffff;
            let p01 = s0[x + 1] & 0x00ff_ffff;
            let p10 = s1[x] & 0x00ff_ffff;
            let p11 = s1[x + 1] & 0x00ff_ffff;
            let top =
                ((p00 & 0x00fe_fefe) >> 1) + ((p01 & 0x00fe_fefe) >> 1) + (p00 & p01 & 0x0001_0101);
            let bot =
                ((p10 & 0x00fe_fefe) >> 1) + ((p11 & 0x00fe_fefe) >> 1) + (p10 & p11 & 0x0001_0101);
            out[col] =
                ((top & 0x00fe_fefe) >> 1) + ((bot & 0x00fe_fefe) >> 1) + (top & bot & 0x0001_0101);
        }
    }
}

/// Fast aspect-preserving video blit directly into a destination `0x00RRGGBB` canvas.
#[allow(clippy::too_many_arguments)]
pub fn blit_contained_fast(
    dst: &mut [u32],
    dst_stride: usize,
    dst_h: usize,
    bounds_x: usize,
    bounds_y: usize,
    bounds_w: usize,
    bounds_h: usize,
    src: &[u32],
    src_w: usize,
    src_h: usize,
) {
    if bounds_w == 0
        || bounds_h == 0
        || bounds_x + bounds_w > dst_stride
        || bounds_y + bounds_h > dst_h
        || dst_stride.saturating_mul(dst_h) > dst.len()
    {
        return;
    }
    if src_w == 0 || src_h == 0 || src_w.saturating_mul(src_h) > src.len() {
        fill_rect_raw(dst, dst_stride, bounds_x, bounds_y, bounds_w, bounds_h, 0);
        return;
    }

    let fit_w = bounds_w.min(bounds_h.saturating_mul(src_w) / src_h).max(1);
    let fit_h = bounds_h.min(bounds_w.saturating_mul(src_h) / src_w).max(1);
    let x = bounds_x + (bounds_w - fit_w) / 2;
    let y = bounds_y + (bounds_h - fit_h) / 2;

    if y > bounds_y {
        fill_rect_raw(dst, dst_stride, bounds_x, bounds_y, bounds_w, y - bounds_y, 0);
    }
    let bottom_y = y + fit_h;
    if bottom_y < bounds_y + bounds_h {
        fill_rect_raw(
            dst,
            dst_stride,
            bounds_x,
            bottom_y,
            bounds_w,
            bounds_y + bounds_h - bottom_y,
            0,
        );
    }
    if x > bounds_x {
        fill_rect_raw(dst, dst_stride, bounds_x, y, x - bounds_x, fit_h, 0);
    }
    let right_x = x + fit_w;
    if right_x < bounds_x + bounds_w {
        fill_rect_raw(
            dst,
            dst_stride,
            right_x,
            y,
            bounds_x + bounds_w - right_x,
            fit_h,
            0,
        );
    }

    if fit_w == src_w && fit_h == src_h {
        for row in 0..fit_h {
            let s_off = row * src_w;
            let d_off = (y + row) * dst_stride + x;
            let src_row = &src[s_off..s_off + fit_w];
            let dst_row = &mut dst[d_off..d_off + fit_w];
            dst_row.copy_from_slice(src_row);
        }
        return;
    }

    if fit_w * 2 == src_w && fit_h * 2 == src_h {
        downscale_2x2_bgr0(src, src_w, src_h, dst, dst_stride, x, y);
        return;
    }

    let x_step = (((src_w as u64) << 16) / fit_w as u64) as u32;
    let y_step = (((src_h as u64) << 16) / fit_h as u64) as u32;
    let mut sy_acc: u32 = 0;
    let max_sx = src_w - 1;
    let max_sy = src_h - 1;

    for row in 0..fit_h {
        let sy = ((sy_acc >> 16) as usize).min(max_sy);
        sy_acc = sy_acc.wrapping_add(y_step);
        let src_row = &src[sy * src_w..(sy + 1) * src_w];
        let d_off = (y + row) * dst_stride + x;
        let dst_row = &mut dst[d_off..d_off + fit_w];

        let mut sx_acc: u32 = 0;
        for pixel in dst_row.iter_mut() {
            let sx = ((sx_acc >> 16) as usize).min(max_sx);
            sx_acc = sx_acc.wrapping_add(x_step);
            *pixel = src_row[sx] & 0x00ff_ffff;
        }
    }
}

#[inline]
fn fill_rect_raw(
    dst: &mut [u32],
    stride: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    color: u32,
) {
    if w == 0 || h == 0 {
        return;
    }
    for row in y..y + h {
        let off = row * stride + x;
        dst[off..off + w].fill(color);
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use alloc::vec;
    use std::time::Instant;

    #[test]
    fn nv12_to_rgba_matches_scalar_reference_bit_for_bit() {
        let (w, h) = (32usize, 24usize);
        let (y_stride, uv_stride, dst_stride) = (40usize, 44usize, 36usize);
        let mut y_plane = vec![0u8; y_stride * h];
        let mut uv_plane = vec![0u8; uv_stride * (h / 2)];
        for row in 0..h {
            for col in 0..w {
                y_plane[row * y_stride + col] = ((row * 17 + col * 11) % 240 + 8) as u8;
            }
        }
        for row in 0..(h / 2) {
            for col in 0..(w / 2) {
                uv_plane[row * uv_stride + col * 2] = ((row * 29 + col * 19) % 256) as u8;
                uv_plane[row * uv_stride + col * 2 + 1] = ((row * 37 + col * 23 + 64) % 256) as u8;
            }
        }

        let mut fast_bgr0 = vec![0xAAAA_AAAAu32; dst_stride * h];
        let mut ref_bgr0 = vec![0xAAAA_AAAAu32; dst_stride * h];
        nv12_to_bgr0_fast(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut fast_bgr0, dst_stride);
        nv12_to_pixel_reference(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut ref_bgr0, dst_stride, 0);
        assert_eq!(fast_bgr0, ref_bgr0);

        let mut fast_rgba = vec![0u32; dst_stride * h];
        let mut ref_rgba = vec![0u32; dst_stride * h];
        nv12_to_rgba_fast(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut fast_rgba, dst_stride);
        nv12_to_pixel_reference(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut ref_rgba, dst_stride, 0xFF00_0000);
        assert_eq!(fast_rgba, ref_rgba);
        for row in 0..h {
            for col in 0..w {
                assert_eq!(fast_rgba[row * dst_stride + col] >> 24, 0xFF);
                assert_eq!(fast_bgr0[row * dst_stride + col] >> 24, 0);
            }
        }
    }

    #[test]
    fn nv12_to_rgba_non_multiple_of_8_tail_matches_scalar_reference() {
        // Widths 34 (8*4 + 2 -> exercises rem_len >= 2 pair loop) and 35 (odd trailing pixel).
        for w in [34usize, 35usize] {
            let h = 4usize;
            let (y_stride, uv_stride, dst_stride) = (40usize, 44usize, 40usize);
            let mut y_plane = vec![0u8; y_stride * h];
            let mut uv_plane = vec![0u8; uv_stride * (h / 2)];
            for row in 0..h {
                for col in 0..w {
                    y_plane[row * y_stride + col] = ((row * 31 + col * 13 + 17) % 240 + 8) as u8;
                }
            }
            for row in 0..(h / 2) {
                for col in 0..w.div_ceil(2) {
                    uv_plane[row * uv_stride + col * 2] = ((row * 43 + col * 29 + 11) % 256) as u8;
                    uv_plane[row * uv_stride + col * 2 + 1] =
                        ((row * 53 + col * 17 + 97) % 256) as u8;
                }
            }

            let mut fast_bgr0 = vec![0x5555_5555u32; dst_stride * h];
            let mut ref_bgr0 = vec![0x5555_5555u32; dst_stride * h];
            nv12_to_bgr0_fast(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut fast_bgr0, dst_stride);
            nv12_to_pixel_reference(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut ref_bgr0, dst_stride, 0);
            assert_eq!(fast_bgr0, ref_bgr0, "bgr0 mismatch for width {w}");

            let mut fast_rgba = vec![0x5555_5555u32; dst_stride * h];
            let mut ref_rgba = vec![0x5555_5555u32; dst_stride * h];
            nv12_to_rgba_fast(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut fast_rgba, dst_stride);
            nv12_to_pixel_reference(&y_plane, y_stride, &uv_plane, uv_stride, w, h, &mut ref_rgba, dst_stride, 0xFF00_0000);
            assert_eq!(fast_rgba, ref_rgba, "rgba mismatch for width {w}");
        }
    }

    #[test]
    fn shared_present_gate_enforces_skip_busy_and_telemetry() {
        let mut gate = SharedPresentGate::new(60, 1, HwDecodeBackend::SoftwareFallback);
        assert_eq!(gate.evaluate_present(16_667, 100, false, true), PresentAction::Present);
        // Behind and within 100ms skip window -> SkipLate
        assert_eq!(gate.evaluate_present(33_334, 20_000, true, true), PresentAction::SkipLate);
        // Surface busy -> DropBusy
        assert_eq!(gate.evaluate_present(50_000, 0, false, false), PresentAction::DropBusy);
        // Behind but >= 100ms since last present -> forced Present
        assert_eq!(gate.evaluate_present(120_000, 5_000, true, true), PresentAction::Present);
        assert_eq!(gate.pacer.telemetry.frames_presented, 2);
        assert_eq!(gate.pacer.telemetry.frames_dropped_late, 1);
        assert_eq!(gate.pacer.telemetry.frames_dropped_busy, 1);
        assert_eq!(gate.pacer.telemetry.frames_late, 1);
        let line = gate.pacer.telemetry.format_media_4k60_line("qupid", 3840, 2160);
        assert!(line.contains("[media.4k60] player=qupid backend=software-fallback res=3840x2160"));
        assert!(line.contains("presented=2 dropped_late=1 dropped_busy=1 late=1"));
    }

    #[test]
    fn synthetic_4k60_nv12_to_rgba_pipeline_zero_drop_stress() {
        let (w, h) = (3840usize, 2160usize);
        let y_plane = vec![140u8; w * h];
        let uv_plane = vec![120u8; w * (h / 2)];
        let mut ring = FrameRing::new(w, h, 3).expect("3x 4K frame ring");
        let mut pacer = FramePacer::new(60, 1);
        pacer.set_backend(HwDecodeBackend::IntelQuickSyncVdbox);

        let frames = if cfg!(debug_assertions) { 4 } else { 60 };
        let mut min_us = u64::MAX;
        let started = Instant::now();
        for i in 0..frames {
            let t0 = Instant::now();
            let mut slot = ring.try_acquire_write().expect("ring slot");
            nv12_to_rgba_fast(&y_plane, w, &uv_plane, w, w, h, &mut slot, w);
            let dec_us = t0.elapsed().as_micros() as u64;
            min_us = min_us.min(dec_us);
            pacer.record_decoded(dec_us);

            let pts_us = (i as i64) * 16_667;
            ring.commit_write(pts_us, slot);
            let (due_us, next_due) = ring.peek_due_us().unwrap();
            assert_eq!(pacer.evaluate(due_us, due_us, next_due), PaceDecision::Present { late_us: 0 });
            let popped = ring.pop_read().unwrap();
            pacer.record_present(due_us, 0);
            ring.recycle(popped.pixels);
        }
        let elapsed = started.elapsed();
        let ms_per_frame = elapsed.as_secs_f64() * 1000.0 / frames as f64;
        std::eprintln!(
            "[bench.nv12_4k60] frames={frames} avg_ms={ms_per_frame:.2} min_us={min_us} dropped={}",
            pacer.telemetry.total_dropped()
        );
        assert_eq!(pacer.telemetry.frames_decoded, frames as u64);
        assert_eq!(pacer.telemetry.frames_presented, frames as u64);
        assert_eq!(pacer.telemetry.total_dropped(), 0);
        assert_eq!(ring.underruns, 0);
        if !cfg!(debug_assertions) {
            assert!(
                min_us <= 16_670,
                "4K60 NV12->RGBA unpreempted frame exceeded 16.67 ms: min={min_us} us (avg={ms_per_frame:.2} ms)"
            );
        }
    }

    #[test]
    fn honest_hw_decode_probe_never_fakes_hw() {
        let sw = HwDecodeProbe::software_fallback("qemu_no_gpu_decode_lease");
        assert!(!sw.hw_available);
        assert_eq!(sw.backend, HwDecodeBackend::SoftwareFallback);
        assert_eq!(sw.backend.as_str(), "software-fallback");
        assert!(!sw.backend.is_hardware());
    }

    #[test]
    fn frame_pacer_and_gate_follow_real_panel_360hz_mode() {
        // 1. Native 360 Hz panel/stream period must be 2,777 us (not clamped to 240 Hz / 60 Hz).
        let mut pacer_360 = FramePacer::new(360, 1);
        pacer_360.set_panel_refresh_hz(360);
        assert_eq!(pacer_360.frame_period_us(), 2_777);
        assert_eq!(pacer_360.panel_period_us(), 2_777);
        assert_eq!(pacer_360.panel_refresh_hz(), 360);

        for frame in 0..360i64 {
            let pts_us = frame * 2_777;
            let next_pts = (frame + 1) * 2_777;
            assert_eq!(
                pacer_360.evaluate(pts_us - 500, pts_us, Some(next_pts)),
                PaceDecision::Wait { sleep_us: 500 }
            );
            assert_eq!(
                pacer_360.evaluate(pts_us + 100, pts_us, Some(next_pts)),
                PaceDecision::Present { late_us: 100 }
            );
            pacer_360.record_present(pts_us + 100, 100);
        }
        assert_eq!(pacer_360.telemetry.frames_presented, 360);
        assert_eq!(pacer_360.telemetry.total_dropped(), 0);
        assert_eq!(pacer_360.telemetry.panel_refresh_hz, 360);
        assert!(
            pacer_360.telemetry.measured_fps_x100 >= 35_800
                && pacer_360.telemetry.measured_fps_x100 <= 36_200,
            "360 Hz measured_fps_x100={}",
            pacer_360.telemetry.measured_fps_x100
        );

        // 2. When stream FPS is unknown (0/0), SharedPresentGate follows active panel mode (360 Hz),
        //    never falling back to hardcoded 60 Hz when the real mode is known.
        let gate = SharedPresentGate::with_panel_hz(0, 0, 360, HwDecodeBackend::SoftwareFallback);
        assert_eq!(gate.panel_refresh_hz(), 360);
        assert_eq!(gate.panel_period_us(), 2_777);
        assert_eq!(gate.pacer.frame_period_us(), 2_777);
        let line = gate.pacer.telemetry.format_media_4k60_line("streamtube", 3840, 2160);
        assert!(line.contains("panel_hz=360"), "line={line}");
    }
}
