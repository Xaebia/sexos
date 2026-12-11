// SPDX-License-Identifier: GPL-3.0-only
//! High-throughput, zero-stutter 4K60 playback pipeline primitives for Stream Tube.
//!
//! Pure `no_std + alloc` so the exact same implementation runs in Stream Tube on SexOS
//! and is unit-tested and benchmarked on the host via `apps/streamtube/tests/native`.

#![allow(dead_code)]

use alloc::{collections::VecDeque, vec::Vec};

/// 512 KiB HTTP Range pieces: halves round-trip overhead vs 256 KiB for 4K60 streams.
pub const STREAM_PIECE: u64 = 512 * 1024;
/// 48 MiB read-ahead cache: holds ~8-12 seconds of 4K60 (30-45 Mbps) video.
pub const STREAM_CACHE_BYTES: usize = 48 * 1024 * 1024;
/// 24 MiB prefetch window: keeps 4-6 seconds ahead of the decoder so Wi-Fi jitter
/// never starves mid-GOP.
pub const STREAM_PREFETCH_BYTES: u64 = 24 * 1024 * 1024;
/// Maximum time without presenting a frame during a catch-up burst (100 ms).
pub const MAX_SKIP_GAP_US: i64 = 100_000;
/// Default 60 fps frame period in microseconds (16.667 ms).
pub const DEFAULT_FRAME_PERIOD_US: i64 = 16_667;

/// Decision made by [`FramePacer`] for the front-of-queue frame.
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

/// Sub-millisecond monotonic PTS pacer with smooth A/V clock tracking and late-frame policy.
pub struct FramePacer {
    frame_period_us: i64,
    last_present_us: Option<i64>,
    /// Rolling window for measured FPS (microsecond timestamps of presented frames).
    fps_window: VecDeque<i64>,
    /// Running telemetry counters.
    pub telemetry: PlaybackTelemetry,
}

impl FramePacer {
    /// Creates a pacer for the given stream frame rate `(fps_num, fps_den)`.
    pub fn new(fps_num: u32, fps_den: u32) -> Self {
        let frame_period_us = if fps_num > 0 && fps_den > 0 {
            ((1_000_000i64 * i64::from(fps_den)) / i64::from(fps_num)).clamp(4_166, 100_000)
        } else {
            DEFAULT_FRAME_PERIOD_US
        };
        Self {
            frame_period_us,
            last_present_us: None,
            fps_window: VecDeque::with_capacity(128),
            telemetry: PlaybackTelemetry::default(),
        }
    }

    pub fn frame_period_us(&self) -> i64 {
        self.frame_period_us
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

    /// Records a presented frame at wall-clock `wall_us` with lateness `late_us`.
    pub fn record_present(&mut self, wall_us: i64, late_us: i64) {
        self.last_present_us = Some(wall_us);
        let jitter = late_us.unsigned_abs();
        self.telemetry.frames_presented += 1;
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

/// Low-overhead integer playback telemetry for verifying 4K60 / 0-drop live on hardware.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaybackTelemetry {
    pub frames_presented: u64,
    pub frames_dropped_late: u64,
    pub frames_dropped_busy: u64,
    pub decode_us_sum: u64,
    pub decode_us_max: u64,
    pub decode_samples: u64,
    pub present_jitter_us_sum: u64,
    pub present_jitter_us_max: u64,
    pub measured_fps_x100: u32,
    pub ring_depth: u16,
    pub ring_cap: u16,
    pub rebuffer_count: u32,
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

/// Fast fixed-point BT.709 YUV420p -> BGR0 (`0x00RRGGBB`) converter.
///
/// Processes 2x2 luma/chroma blocks in parallel using integer arithmetic (`>> 8`),
/// writing directly into `dst` with zero heap allocations.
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

            // BT.709 limited-range integer coefficients (scaled by 256):
            // R = (298*(Y-16) + 459*Cr + 128) >> 8
            // G = (298*(Y-16) -  55*Cb - 136*Cr + 128) >> 8
            // B = (298*(Y-16) + 541*Cb + 128) >> 8
            let r_add = 459 * cr + 128;
            let g_add = -55 * cb - 136 * cr + 128;
            let b_add = 541 * cb + 128;

            let x = bx * 2;
            d0_slice[x] = yuv_pixel(y0_slice[x], r_add, g_add, b_add);
            d0_slice[x + 1] = yuv_pixel(y0_slice[x + 1], r_add, g_add, b_add);
            d1_slice[x] = yuv_pixel(y1_slice[x], r_add, g_add, b_add);
            d1_slice[x + 1] = yuv_pixel(y1_slice[x + 1], r_add, g_add, b_add);
        }
    }
}

/// Fused 2x2 downscale + BT.709 YUV420p -> BGR0 (`3840x2160` -> `1920x1080`).
///
/// Averages each 2x2 luma block directly with its matching 4:2:0 chroma sample and writes
/// one BGR0 pixel, avoiding any intermediate 4K RGBA buffer (4x less memory bandwidth).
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
            out[dx] = yuv_pixel(y_avg, r_add, g_add, b_add);
        }
    }
}

#[inline(always)]
fn yuv_pixel(y: u8, r_add: i32, g_add: i32, b_add: i32) -> u32 {
    let c = (i32::from(y) - 16).max(0) * 298;
    let r = ((c + r_add) >> 8).clamp(0, 255) as u32;
    let g = ((c + g_add) >> 8).clamp(0, 255) as u32;
    let b = ((c + b_add) >> 8).clamp(0, 255) as u32;
    (r << 16) | (g << 8) | b
}

/// Fast SWAR integer 2x2 box downscale (`0x00RRGGBB`) with zero floats and zero branches.
///
/// Ideal for exact 2x downscales such as 4K (`3840x2160`) -> 1080p (`1920x1080`) or
/// 1080p -> 540p.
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
            // Two-stage SWAR channel average without overflow between R/G/B lanes.
            let top = ((p00 & 0x00fe_fefe) >> 1) + ((p01 & 0x00fe_fefe) >> 1) + (p00 & p01 & 0x0001_0101);
            let bot = ((p10 & 0x00fe_fefe) >> 1) + ((p11 & 0x00fe_fefe) >> 1) + (p10 & p11 & 0x0001_0101);
            out[col] = ((top & 0x00fe_fefe) >> 1) + ((bot & 0x00fe_fefe) >> 1) + (top & bot & 0x0001_0101);
        }
    }
}

/// Fast aspect-preserving video blit directly into a destination `0x00RRGGBB` canvas.
///
/// Optimizations over scalar `blit_contained`:
/// 1. Margin-only letterbox/pillarbox clearing (never overwrites the video interior twice).
/// 2. Exact 1:1 fast path: row-wise `copy_from_slice` when `fit_w == src_w && fit_h == src_h`.
/// 3. Exact 2:1 downscale fast path: SWAR 2x2 box filter (`4K -> 1080p`, `1080p -> 540p`).
/// 4. General scaling path: incremental fixed-point `u32` stepping with hoisted row slice
///    bounds (no 64-bit multiply per pixel).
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

    // Clear ONLY the letterbox/pillarbox margins, never the interior video pixels.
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

    // Fast path 1: 1:1 exact match (zero scaling, pure row memcpy).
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

    // Fast path 2: exact 2x2 downscale (e.g., 4K -> 1080p or 1080p -> 540p).
    if fit_w * 2 == src_w && fit_h * 2 == src_h {
        downscale_2x2_bgr0(src, src_w, src_h, dst, dst_stride, x, y);
        return;
    }

    // General path: incremental 16.16 fixed-point stepping with hoisted row slice bounds.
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

/// A downloaded byte range in [`ChunkCache`].
pub struct CachedChunk {
    pub start: u64,
    pub bytes: Vec<u8>,
}

impl CachedChunk {
    #[inline]
    pub fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
}

/// Sorted `O(log N)` read-ahead byte cache supporting pipelined Range downloads.
pub struct ChunkCache {
    pieces: Vec<CachedChunk>,
    bytes: usize,
    max_bytes: usize,
    piece_size: u64,
    prefetch_bytes: u64,
    pub total: Option<u64>,
    pub hint: u64,
    pub wanted: Option<u64>,
    pub live: bool,
    pub short: bool,
}

impl ChunkCache {
    pub fn new(live: bool, total: Option<u64>) -> Self {
        Self::with_limits(
            live,
            total,
            STREAM_CACHE_BYTES,
            STREAM_PIECE,
            STREAM_PREFETCH_BYTES,
        )
    }

    pub fn with_limits(
        live: bool,
        total: Option<u64>,
        max_bytes: usize,
        piece_size: u64,
        prefetch_bytes: u64,
    ) -> Self {
        Self {
            pieces: Vec::with_capacity(128),
            bytes: 0,
            max_bytes,
            piece_size: piece_size.max(4096),
            prefetch_bytes,
            total,
            hint: 0,
            wanted: Some(0),
            live,
            short: false,
        }
    }

    pub fn cached_bytes(&self) -> usize {
        self.bytes
    }

    pub fn piece_size(&self) -> u64 {
        self.piece_size
    }

    /// Binary-search lookup for the chunk containing `at` in `O(log N)`.
    pub fn find(&self, at: u64) -> Option<&CachedChunk> {
        let idx = match self.pieces.binary_search_by_key(&at, |c| c.start) {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let chunk = &self.pieces[idx];
        (chunk.start <= at && at < chunk.end()).then_some(chunk)
    }

    /// Contiguous cached byte frontier starting from `at` in `O(log N + k)`.
    pub fn reach(&self, at: u64) -> u64 {
        let mut idx = match self.pieces.binary_search_by_key(&at, |c| c.start) {
            Ok(i) => i,
            Err(0) => return at,
            Err(i) => i - 1,
        };
        let mut end = at;
        while idx < self.pieces.len() {
            let chunk = &self.pieces[idx];
            if chunk.start <= end && end < chunk.end() {
                end = chunk.end();
                idx += 1;
            } else if chunk.start < end {
                idx += 1;
            } else {
                break;
            }
        }
        end
    }

    pub fn want(&mut self, at: u64) {
        if self.total.is_none_or(|total| at < total) {
            self.wanted = Some(at);
        }
    }

    /// Inserts a downloaded range while keeping `pieces` sorted by `start`.
    pub fn insert(&mut self, start: u64, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        match self.pieces.binary_search_by_key(&start, |c| c.start) {
            Ok(idx) => {
                self.bytes -= self.pieces[idx].bytes.len();
                self.bytes += bytes.len();
                self.pieces[idx].bytes = bytes;
            }
            Err(idx) => {
                self.bytes += bytes.len();
                self.pieces.insert(idx, CachedChunk { start, bytes });
            }
        }
        while self.bytes > self.max_bytes && self.pieces.len() > 2 {
            // Keep the container header (start == 0) and the pieces closest to `hint`.
            let furthest = self
                .pieces
                .iter()
                .enumerate()
                .filter(|(_, chunk)| chunk.start != 0 && chunk.start != start)
                .max_by_key(|(_, chunk)| chunk.start.abs_diff(self.hint))
                .map(|(index, _)| index)
                .unwrap_or(0);
            self.bytes -= self.pieces.remove(furthest).bytes.len();
        }
    }

    /// Returns the next byte offset to fetch, skipping any offsets already covered by `in_flight`.
    pub fn next_needed(&mut self, in_flight: &[u64]) -> Option<u64> {
        let is_in_flight = |offset: u64| {
            in_flight
                .iter()
                .any(|&f| offset >= f && offset < f.saturating_add(self.piece_size))
        };

        if let Some(at) = self.wanted.take() {
            let start = if self.live {
                at
            } else {
                at / self.piece_size * self.piece_size
            };
            if self.find(at).is_none()
                && !is_in_flight(start)
                && self.total.is_none_or(|total| start < total)
            {
                return Some(start);
            }
        }

        let mut cursor = self.reach(self.hint);
        let limit = self.hint.saturating_add(self.prefetch_bytes);
        while cursor < limit && self.total.is_none_or(|total| cursor < total) {
            let aligned = if self.live {
                cursor
            } else {
                cursor / self.piece_size * self.piece_size
            };
            if self.find(cursor).is_none() && !is_in_flight(aligned) {
                return Some(aligned);
            }
            let next = aligned.saturating_add(self.piece_size);
            if next <= cursor {
                break;
            }
            cursor = self.reach(next);
        }
        None
    }

    /// Convenience single-request variant.
    pub fn needed(&mut self) -> Option<u64> {
        self.next_needed(&[])
    }
}
