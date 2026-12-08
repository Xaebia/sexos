// SPDX-License-Identifier: GPL-3.0-only
//! Native 360 Hz sub-millisecond TSC direct-scanout & zero-copy `VK_SEXOS_surface`
//! swapchain receiver (`no_std`, zero heap allocation, zero floating-point).
//!
//! This module implements Gap 4 of the SexOS display pipeline:
//! 1. [`ZeroCopyScanoutQueue`]: accepts `dma_lend`-backed or VRAM-direct
//!    [`SwapchainFrame`] descriptors directly from Vulkan (`VK_SEXOS_surface`)
//!    or fullscreen applications, eliminating intermediate 8.3 MB CPU copies.
//! 2. [`SubMsDeadlinePacer`]: microsecond-resolution (`u64`) frame pacer using
//!    exact rational sub-microsecond accumulation for 360 Hz (`2,777 µs`),
//!    240 Hz (`4,166 µs`), 165 Hz (`6,060 µs`), 144 Hz (`6,944 µs`),
//!    120 Hz (`8,333 µs`), and 60 Hz (`16,666 µs`), supporting `Immediate`,
//!    `Mailbox`, `Fifo`, and `Vrr` (e.g. 48–360 Hz adaptive window).
//! 3. [`ScanoutStateMachine`] & [`ScanoutRoute`]: automatic direct-scanout
//!    promotion (`DirectZeroCopy` / `SinglePassMaskedCopy` / `FullComposite`)
//!    with instant fallback when an overlay, lock screen, night light, or
//!    screen capture activates, returning released timeline points for
//!    zero-tear reclamation.

/// Microseconds per second.
pub const US_PER_SEC: u64 = 1_000_000;

/// Minimum supported refresh rate in Hz.
pub const MIN_REFRESH_HZ: u32 = 30;

/// Maximum supported refresh rate in Hz.
pub const MAX_REFRESH_HZ: u32 = 360;

/// Default refresh rate in Hz when display EDID is unavailable.
pub const DEFAULT_REFRESH_HZ: u32 = 60;

/// Default VRR minimum refresh rate (Hz) for high-refresh panels.
pub const DEFAULT_VRR_MIN_HZ: u32 = 48;

/// Default VRR maximum refresh rate (Hz) for high-refresh panels.
pub const DEFAULT_VRR_MAX_HZ: u32 = 360;

/// Exact truncated microsecond intervals for standard refresh rates.
pub const INTERVAL_360_HZ_US: u64 = US_PER_SEC / 360; // 2_777 µs
pub const INTERVAL_240_HZ_US: u64 = US_PER_SEC / 240; // 4_166 µs
pub const INTERVAL_165_HZ_US: u64 = US_PER_SEC / 165; // 6_060 µs
pub const INTERVAL_144_HZ_US: u64 = US_PER_SEC / 144; // 6_944 µs
pub const INTERVAL_120_HZ_US: u64 = US_PER_SEC / 120; // 8_333 µs
pub const INTERVAL_60_HZ_US: u64 = US_PER_SEC / 60; // 16_666 µs

/// Maximum pending frames held in [`ZeroCopyScanoutQueue`].
pub const MAX_QUEUE_DEPTH: usize = 8;

/// Ring capacity for retained released timeline points awaiting producer drain.
pub const MAX_RELEASE_RING: usize = 16;

/// Number of recent frame intervals retained by [`SubMsDeadlinePacer`] for diagnostics.
pub const PACER_HISTORY_LEN: usize = 64;

/// Pixel format of a zero-copy swapchain image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainFormat {
    /// 32-bit opaque SDR (`XRGB8888`, 4 bytes/pixel).
    Xrgb8888,
    /// 32-bit alpha-capable SDR (`ARGB8888`, 4 bytes/pixel).
    Argb8888,
    /// 32-bit packed 10-bit HDR10 PQ / BT.2020 (`A2RGB10`, 4 bytes/pixel).
    A2Rgb10Hdr10,
    /// 64-bit half-float scRGB / Linear Rec.2020 wide-gamut HDR (`FP16x4`, 8 bytes/pixel).
    Fp16LinearRec2020,
}

impl SwapchainFormat {
    /// Bytes per pixel for this swapchain format.
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Xrgb8888 | Self::Argb8888 | Self::A2Rgb10Hdr10 => 4,
            Self::Fp16LinearRec2020 => 8,
        }
    }

    /// Required minimum row stride alignment in bytes.
    #[inline]
    pub const fn stride_alignment(self) -> usize {
        self.bytes_per_pixel()
    }

    /// Returns `true` for high-dynamic-range formats (`A2Rgb10Hdr10`, `Fp16LinearRec2020`).
    #[inline]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::A2Rgb10Hdr10 | Self::Fp16LinearRec2020)
    }

    /// Returns `true` for Rec.2020 wide-gamut formats.
    #[inline]
    pub const fn is_wide_gamut(self) -> bool {
        matches!(self, Self::A2Rgb10Hdr10 | Self::Fp16LinearRec2020)
    }

    /// Returns `true` if the format carries an active alpha channel.
    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::Argb8888 | Self::A2Rgb10Hdr10 | Self::Fp16LinearRec2020)
    }

    /// Returns `true` if the hardware display engine can scan out this format directly.
    #[inline]
    pub const fn supports_direct_scanout(self) -> bool {
        matches!(
            self,
            Self::Xrgb8888 | Self::Argb8888 | Self::A2Rgb10Hdr10 | Self::Fp16LinearRec2020
        )
    }
}

/// Swapchain presentation mode matching Vulkan `VkPresentModeKHR` semantics + VRR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    /// 0-wait tearing presentation: flips immediately without waiting for vblank.
    Immediate,
    /// Latest-frame overwrite: never blocks the producer; supersedes any pending
    /// unpresented frame and latches the newest frame at the next deadline.
    Mailbox,
    /// Strict vsync-locked FIFO queue: presents frames in submission order at
    /// the target refresh cadence and backpressures when full.
    Fifo,
    /// Variable Refresh Rate: presents on-demand within `[min_hz..=max_hz]`
    /// (e.g. 48–360 Hz), respecting the ceiling interval while avoiding fixed-grid stalls.
    Vrr,
}

/// Zero-copy swapchain frame descriptor submitted by `VK_SEXOS_surface` or a
/// fullscreen client via `dma_lend` or direct VRAM addressing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainFrame {
    /// Swapchain image identifier owned by the Vulkan / client swapchain.
    pub image_id: u32,
    /// Physical DMA address (`dma_lend`) or VRAM direct virtual address.
    pub phys_or_va: u64,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row stride in bytes (must be `>= width * bpp` and aligned to `bpp`).
    pub stride_bytes: u32,
    /// Pixel format of the swapchain image.
    pub format: SwapchainFormat,
    /// Presentation mode governing pacing and queue replacement policy.
    pub present_mode: PresentMode,
    /// Timeline semaphore point that must be signaled before scanout reads this image.
    pub acquire_point: u64,
    /// Timeline semaphore point signaled by the display engine once scanout releases this image.
    pub release_point: u64,
}

/// Validation or queue error returned by [`ZeroCopyScanoutQueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanoutError {
    /// `phys_or_va` was zero (null backing buffer).
    NullBackingAddress,
    /// Width or height was zero.
    EmptyGeometry,
    /// Row stride was smaller than `width * bytes_per_pixel` or overflowed.
    StrideTooSmall,
    /// Row stride was not aligned to the pixel format's alignment requirement.
    UnalignedStride,
    /// Total frame byte footprint (`stride_bytes * height`) overflowed `usize`.
    SizeOverflow,
    /// Queue is full under strict ordering (`Fifo` / `Vrr`).
    QueueFull,
}

impl SwapchainFrame {
    /// Validates backing address, non-empty dimensions, stride bounds, alignment,
    /// and byte-size arithmetic.
    #[inline]
    pub const fn validate(&self) -> Result<(), ScanoutError> {
        if self.phys_or_va == 0 {
            return Err(ScanoutError::NullBackingAddress);
        }
        if self.width == 0 || self.height == 0 {
            return Err(ScanoutError::EmptyGeometry);
        }
        let bpp = self.format.bytes_per_pixel();
        let Some(min_stride) = (self.width as usize).checked_mul(bpp) else {
            return Err(ScanoutError::SizeOverflow);
        };
        let stride = self.stride_bytes as usize;
        if stride < min_stride {
            return Err(ScanoutError::StrideTooSmall);
        }
        let align = self.format.stride_alignment();
        if stride % align != 0 {
            return Err(ScanoutError::UnalignedStride);
        }
        if stride.checked_mul(self.height as usize).is_none() {
            return Err(ScanoutError::SizeOverflow);
        }
        Ok(())
    }

    /// Total backing buffer size in bytes (`stride_bytes * height`), if valid.
    #[inline]
    pub const fn frame_bytes(&self) -> Option<usize> {
        (self.stride_bytes as usize).checked_mul(self.height as usize)
    }
}

/// Outcome of enqueuing a frame into [`ZeroCopyScanoutQueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueOutcome {
    /// Frame was appended to the pending queue without dropping any earlier frame.
    Queued { depth: usize },
    /// Frame replaced a previously pending frame (e.g. `PresentMode::Mailbox`);
    /// `released_point` can be reclaimed immediately by the producer.
    Replaced { released_point: u64, depth: usize },
}

/// Result of latching and presenting a pending swapchain frame onto the display engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentCommit {
    /// The newly active scanout frame flipped directly to the display plane.
    pub frame: SwapchainFrame,
    /// Timeline `release_point` of the previously scanned-out front buffer, if any.
    pub released_point: Option<u64>,
    /// Microsecond timestamp at which the present was committed.
    pub present_us: u64,
}

/// Clamp refresh rate to `MIN_REFRESH_HZ..=MAX_REFRESH_HZ`.
#[inline]
pub const fn clamp_refresh_hz(hz: u32) -> u32 {
    if hz < MIN_REFRESH_HZ {
        MIN_REFRESH_HZ
    } else if hz > MAX_REFRESH_HZ {
        MAX_REFRESH_HZ
    } else {
        hz
    }
}

/// Nominal truncated microsecond interval for a given refresh rate (`1_000_000 / hz`).
///
/// Examples:
/// - `360 Hz` -> `2,777 µs`
/// - `240 Hz` -> `4,166 µs`
/// - `165 Hz` -> `6,060 µs`
/// - `144 Hz` -> `6,944 µs`
/// - `120 Hz` -> `8,333 µs`
/// - `60 Hz`  -> `16,666 µs`
#[inline]
pub const fn nominal_interval_us(hz: u32) -> u64 {
    let clamped = clamp_refresh_hz(hz) as u64;
    US_PER_SEC / clamped
}

/// Adaptive VRR refresh window `[min_hz..=max_hz]` (e.g. `48..=360 Hz`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrrWindow {
    /// Minimum VRR floor refresh rate (Hz).
    pub min_hz: u32,
    /// Maximum VRR ceiling refresh rate (Hz).
    pub max_hz: u32,
}

impl VrrWindow {
    /// Creates a validated VRR window clamped to `[MIN_REFRESH_HZ..=MAX_REFRESH_HZ]`.
    #[inline]
    pub const fn new(min_hz: u32, max_hz: u32) -> Self {
        let min_c = clamp_refresh_hz(min_hz);
        let max_c = clamp_refresh_hz(max_hz);
        if max_c < min_c {
            Self { min_hz: min_c, max_hz: min_c }
        } else {
            Self { min_hz: min_c, max_hz: max_c }
        }
    }

    /// Standard high-refresh `48..=360 Hz` VRR window.
    #[inline]
    pub const fn standard_48_360() -> Self {
        Self::new(DEFAULT_VRR_MIN_HZ, DEFAULT_VRR_MAX_HZ)
    }

    /// Shortest allowed interval in µs (corresponds to `max_hz`, e.g. `2,777 µs` at 360 Hz).
    #[inline]
    pub const fn min_interval_us(&self) -> u64 {
        US_PER_SEC / (self.max_hz as u64)
    }

    /// Longest interval in µs before VRR floor timeout / LFC keep-alive (corresponds to `min_hz`).
    #[inline]
    pub const fn max_interval_us(&self) -> u64 {
        US_PER_SEC / (self.min_hz as u64)
    }
}

/// Sub-millisecond microsecond-resolution frame pacer supporting `Immediate`,
/// `Mailbox`, `Fifo`, and `Vrr` up to 360 Hz with exact rational accumulation.
///
/// For fixed-grid modes (`Mailbox`, `Fifo`), deadlines advance in exact
/// `1 / target_hz`-microsecond sub-ticks (`US_PER_SEC` sub-ticks per frame),
/// eliminating cumulative rounding drift across 360 Hz (`2,777.777... µs`),
/// 240 Hz (`4,166.666... µs`), 165 Hz (`6,060.606... µs`), 144 Hz (`6,944.444... µs`),
/// 120 Hz (`8,333.333... µs`), and 60 Hz (`16,666.666... µs`).
#[derive(Clone, Debug)]
pub struct SubMsDeadlinePacer {
    target_hz: u32,
    vrr: VrrWindow,
    /// Next fixed-grid deadline in `1 / target_hz`-µs sub-ticks (`now_us * target_hz`).
    next_deadline_sub: u64,
    /// Timestamp (`µs`) of the most recent presented frame.
    last_present_us: u64,
    /// Whether at least one frame has been presented since start/reset.
    active: bool,
    /// Total frames paced.
    frame_count: u64,
    /// Ring buffer of recent frame-to-frame intervals in µs.
    intervals_us: [u32; PACER_HISTORY_LEN],
    interval_count: usize,
}

impl SubMsDeadlinePacer {
    /// Creates a pacer for `target_hz` with a default VRR window `[48..=target_hz]`.
    #[inline]
    pub const fn new(target_hz: u32) -> Self {
        let hz = clamp_refresh_hz(target_hz);
        let min_vrr = if hz < DEFAULT_VRR_MIN_HZ { hz } else { DEFAULT_VRR_MIN_HZ };
        Self::with_vrr(hz, VrrWindow::new(min_vrr, hz))
    }

    /// Creates a pacer with an explicit fixed target rate and VRR `[min_hz..=max_hz]` window.
    #[inline]
    pub const fn with_vrr(target_hz: u32, vrr: VrrWindow) -> Self {
        Self {
            target_hz: clamp_refresh_hz(target_hz),
            vrr,
            next_deadline_sub: 0,
            last_present_us: 0,
            active: false,
            frame_count: 0,
            intervals_us: [0; PACER_HISTORY_LEN],
            interval_count: 0,
        }
    }

    /// Returns the active fixed-grid target refresh rate in Hz.
    #[inline]
    pub const fn target_hz(&self) -> u32 {
        self.target_hz
    }

    /// Returns the configured VRR window.
    #[inline]
    pub const fn vrr_window(&self) -> VrrWindow {
        self.vrr
    }

    /// Returns the truncated nominal frame interval in microseconds (`1_000_000 / target_hz`).
    #[inline]
    pub const fn nominal_interval_us(&self) -> u64 {
        nominal_interval_us(self.target_hz)
    }

    /// Updates the target refresh rate and rebases the next deadline if active.
    pub fn set_target_hz(&mut self, hz: u32) {
        let clamped = clamp_refresh_hz(hz);
        if self.target_hz == clamped {
            return;
        }
        self.target_hz = clamped;
        if self.active {
            self.next_deadline_sub = self
                .last_present_us
                .saturating_mul(clamped as u64)
                .saturating_add(US_PER_SEC);
        }
    }

    /// Updates the VRR window.
    #[inline]
    pub fn set_vrr_window(&mut self, vrr: VrrWindow) {
        self.vrr = vrr;
    }

    /// Resets pacing state (next frame presents immediately).
    #[inline]
    pub fn reset(&mut self) {
        self.active = false;
        self.next_deadline_sub = 0;
        self.last_present_us = 0;
    }

    /// Returns `true` if a frame in `mode` is due for presentation at `now_us`.
    #[inline]
    pub fn is_due(&self, now_us: u64, mode: PresentMode) -> bool {
        if !self.active {
            return true;
        }
        match mode {
            PresentMode::Immediate => true,
            PresentMode::Mailbox | PresentMode::Fifo => {
                now_us.saturating_mul(self.target_hz as u64) >= self.next_deadline_sub
            }
            PresentMode::Vrr => {
                let elapsed = now_us.saturating_sub(self.last_present_us);
                elapsed >= self.vrr.min_interval_us()
            }
        }
    }

    /// Microseconds to wait until the next frame in `mode` is due (`0` if already due).
    #[inline]
    pub fn wait_us(&self, now_us: u64, mode: PresentMode) -> u64 {
        if !self.active {
            return 0;
        }
        match mode {
            PresentMode::Immediate => 0,
            PresentMode::Mailbox | PresentMode::Fifo => {
                let hz = self.target_hz as u64;
                let now_sub = now_us.saturating_mul(hz);
                if now_sub >= self.next_deadline_sub {
                    0
                } else {
                    // Ceiling division so waiting `wait_us` guarantees `is_due(now + wait_us) == true`.
                    (self.next_deadline_sub - now_sub + hz - 1) / hz
                }
            }
            PresentMode::Vrr => {
                let elapsed = now_us.saturating_sub(self.last_present_us);
                self.vrr.min_interval_us().saturating_sub(elapsed)
            }
        }
    }

    /// Returns `true` when the VRR floor interval (`1_000_000 / vrr.min_hz`) has elapsed
    /// since the last present, indicating the panel needs a keep-alive / LFC refresh.
    #[inline]
    pub fn vrr_floor_expired(&self, now_us: u64) -> bool {
        self.active && now_us.saturating_sub(self.last_present_us) >= self.vrr.max_interval_us()
    }

    /// Next fixed-grid deadline rounded up to whole microseconds (if active).
    #[inline]
    pub fn next_deadline_us(&self) -> Option<u64> {
        if !self.active {
            return None;
        }
        let hz = self.target_hz as u64;
        Some((self.next_deadline_sub + hz - 1) / hz)
    }

    /// Records a frame presentation at `now_us` under `mode`.
    /// Returns the elapsed interval in µs since the previous presentation (`None` on first frame).
    pub fn record_present(&mut self, now_us: u64, mode: PresentMode) -> Option<u64> {
        let interval = if self.active {
            Some(now_us.saturating_sub(self.last_present_us))
        } else {
            None
        };

        let hz = self.target_hz as u64;
        let now_sub = now_us.saturating_mul(hz);

        match mode {
            PresentMode::Mailbox | PresentMode::Fifo => {
                // Advance on the exact rational grid; rebase from `now_us` if we missed a beat.
                self.next_deadline_sub = if self.active
                    && self.next_deadline_sub.saturating_add(US_PER_SEC) > now_sub
                {
                    self.next_deadline_sub.saturating_add(US_PER_SEC)
                } else {
                    now_sub.saturating_add(US_PER_SEC)
                };
            }
            PresentMode::Immediate | PresentMode::Vrr => {
                // Unanchored modes rebase the grid from the actual flip timestamp.
                self.next_deadline_sub = now_sub.saturating_add(US_PER_SEC);
            }
        }

        self.last_present_us = now_us;
        self.active = true;
        self.frame_count = self.frame_count.saturating_add(1);

        if let Some(delta) = interval {
            let clamped = if delta > u32::MAX as u64 {
                u32::MAX
            } else {
                delta as u32
            };
            self.intervals_us[self.interval_count % PACER_HISTORY_LEN] = clamped;
            self.interval_count = self.interval_count.saturating_add(1);
        }

        interval
    }

    /// Total frames recorded by this pacer.
    #[inline]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Last recorded presentation timestamp in microseconds.
    #[inline]
    pub const fn last_present_us(&self) -> u64 {
        self.last_present_us
    }

    /// Returns the most recently recorded frame-to-frame interval in microseconds.
    #[inline]
    pub fn last_interval_us(&self) -> Option<u32> {
        if self.interval_count == 0 {
            None
        } else {
            Some(self.intervals_us[(self.interval_count - 1) % PACER_HISTORY_LEN])
        }
    }
}

/// Zero-copy swapchain frame queue receiving `dma_lend` or VRAM-direct frames
/// from `VK_SEXOS_surface` / fullscreen clients.
#[derive(Clone, Debug)]
pub struct ZeroCopyScanoutQueue {
    pending: [Option<SwapchainFrame>; MAX_QUEUE_DEPTH],
    head: usize,
    tail: usize,
    len: usize,
    active: Option<SwapchainFrame>,
    released_ring: [u64; MAX_RELEASE_RING],
    rel_head: usize,
    rel_tail: usize,
    rel_len: usize,
    enqueued_total: u64,
    presented_total: u64,
    mailbox_overwrites: u64,
    zero_copy_bytes_avoided: u64,
}

impl ZeroCopyScanoutQueue {
    /// Creates an empty zero-copy swapchain queue.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pending: [None; MAX_QUEUE_DEPTH],
            head: 0,
            tail: 0,
            len: 0,
            active: None,
            released_ring: [0; MAX_RELEASE_RING],
            rel_head: 0,
            rel_tail: 0,
            rel_len: 0,
            enqueued_total: 0,
            presented_total: 0,
            mailbox_overwrites: 0,
            zero_copy_bytes_avoided: 0,
        }
    }

    /// Number of pending frames waiting to be presented.
    #[inline]
    pub const fn pending_len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there are no pending frames.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Currently scanned-out front buffer frame, if any.
    #[inline]
    pub const fn active_frame(&self) -> Option<&SwapchainFrame> {
        self.active.as_ref()
    }

    /// Peeks the next pending frame without removing it.
    #[inline]
    pub fn peek_next(&self) -> Option<&SwapchainFrame> {
        if self.len == 0 {
            None
        } else {
            self.pending[self.head].as_ref()
        }
    }

    /// Total frames successfully presented through this queue.
    #[inline]
    pub const fn presented_total(&self) -> u64 {
        self.presented_total
    }

    /// Total frames overwritten by `PresentMode::Mailbox` latest-frame replacement.
    #[inline]
    pub const fn mailbox_overwrites(&self) -> u64 {
        self.mailbox_overwrites
    }

    /// Cumulative payload bytes scanned out directly without CPU copies.
    #[inline]
    pub const fn zero_copy_bytes_avoided(&self) -> u64 {
        self.zero_copy_bytes_avoided
    }

    /// Number of released timeline points currently buffered for producer drain.
    #[inline]
    pub const fn released_pending_count(&self) -> usize {
        self.rel_len
    }

    fn push_released_point(&mut self, point: u64) {
        if self.rel_len == MAX_RELEASE_RING {
            // Overwrite oldest entry to avoid unbounded growth in no_std.
            self.rel_head = (self.rel_head + 1) % MAX_RELEASE_RING;
            self.rel_len -= 1;
        }
        self.released_ring[self.rel_tail] = point;
        self.rel_tail = (self.rel_tail + 1) % MAX_RELEASE_RING;
        self.rel_len += 1;
    }

    /// Pops the next released timeline semaphore point for producer reclamation.
    #[inline]
    pub fn pop_released_point(&mut self) -> Option<u64> {
        if self.rel_len == 0 {
            return None;
        }
        let point = self.released_ring[self.rel_head];
        self.rel_head = (self.rel_head + 1) % MAX_RELEASE_RING;
        self.rel_len -= 1;
        Some(point)
    }

    /// Drains buffered released timeline points into `out`, returning the count written.
    pub fn drain_released_points(&mut self, out: &mut [u64]) -> usize {
        let mut written = 0usize;
        while written < out.len() {
            let Some(point) = self.pop_released_point() else {
                break;
            };
            out[written] = point;
            written += 1;
        }
        written
    }

    /// Submits a zero-copy `SwapchainFrame` from Vulkan (`VK_SEXOS_surface`) or a fullscreen client.
    ///
    /// - `PresentMode::Mailbox`: if a pending frame is already queued, overwrites it
    ///   with the newest frame and immediately releases the superseded frame's `release_point`.
    /// - `PresentMode::Fifo` / `PresentMode::Vrr`: strictly preserves submission order and
    ///   returns `Err(ScanoutError::QueueFull)` when the queue is at capacity.
    /// - `PresentMode::Immediate`: queues for 0-wait flip; if already full, supersedes the
    ///   oldest pending frame and releases its `release_point`.
    pub fn enqueue(&mut self, frame: SwapchainFrame) -> Result<EnqueueOutcome, ScanoutError> {
        frame.validate()?;
        self.enqueued_total = self.enqueued_total.saturating_add(1);

        match frame.present_mode {
            PresentMode::Mailbox => {
                if self.len > 0 {
                    // Replace the newest pending slot (in Mailbox mode depth is kept at 1).
                    let last_idx = (self.tail + MAX_QUEUE_DEPTH - 1) % MAX_QUEUE_DEPTH;
                    let old = self.pending[last_idx].replace(frame);
                    self.mailbox_overwrites = self.mailbox_overwrites.saturating_add(1);
                    if let Some(superseded) = old {
                        self.push_released_point(superseded.release_point);
                        return Ok(EnqueueOutcome::Replaced {
                            released_point: superseded.release_point,
                            depth: self.len,
                        });
                    }
                }
                self.pending[self.tail] = Some(frame);
                self.tail = (self.tail + 1) % MAX_QUEUE_DEPTH;
                self.len += 1;
                Ok(EnqueueOutcome::Queued { depth: self.len })
            }
            PresentMode::Immediate => {
                if self.len == MAX_QUEUE_DEPTH {
                    let old = self.pending[self.head].take();
                    self.head = (self.head + 1) % MAX_QUEUE_DEPTH;
                    self.len -= 1;
                    self.pending[self.tail] = Some(frame);
                    self.tail = (self.tail + 1) % MAX_QUEUE_DEPTH;
                    self.len += 1;
                    if let Some(dropped) = old {
                        self.push_released_point(dropped.release_point);
                        return Ok(EnqueueOutcome::Replaced {
                            released_point: dropped.release_point,
                            depth: self.len,
                        });
                    }
                    return Ok(EnqueueOutcome::Queued { depth: self.len });
                }
                self.pending[self.tail] = Some(frame);
                self.tail = (self.tail + 1) % MAX_QUEUE_DEPTH;
                self.len += 1;
                Ok(EnqueueOutcome::Queued { depth: self.len })
            }
            PresentMode::Fifo | PresentMode::Vrr => {
                if self.len == MAX_QUEUE_DEPTH {
                    return Err(ScanoutError::QueueFull);
                }
                self.pending[self.tail] = Some(frame);
                self.tail = (self.tail + 1) % MAX_QUEUE_DEPTH;
                self.len += 1;
                Ok(EnqueueOutcome::Queued { depth: self.len })
            }
        }
    }

    /// Attempts to latch and present the next pending frame at `now_us` if the
    /// `pacer` reports it is due for its [`PresentMode`].
    ///
    /// On flip, the previously active frame's `release_point` is returned in
    /// [`PresentCommit::released_point`] and also recorded in the release ring.
    pub fn try_present(
        &mut self,
        now_us: u64,
        pacer: &mut SubMsDeadlinePacer,
    ) -> Option<PresentCommit> {
        let next_mode = self.peek_next()?.present_mode;
        if !pacer.is_due(now_us, next_mode) {
            return None;
        }
        let frame = self.pending[self.head].take()?;
        self.head = (self.head + 1) % MAX_QUEUE_DEPTH;
        self.len -= 1;

        let prev = self.active.replace(frame);
        let released_point = prev.map(|old| {
            self.push_released_point(old.release_point);
            old.release_point
        });

        pacer.record_present(now_us, frame.present_mode);
        self.presented_total = self.presented_total.saturating_add(1);
        if let Some(bytes) = frame.frame_bytes() {
            self.zero_copy_bytes_avoided = self
                .zero_copy_bytes_avoided
                .saturating_add(bytes as u64);
        }

        Some(PresentCommit {
            frame,
            released_point,
            present_us: now_us,
        })
    }

    /// Retires the currently active scanout frame and returns its `release_point`.
    pub fn retire_active(&mut self) -> Option<u64> {
        let old = self.active.take()?;
        self.push_released_point(old.release_point);
        Some(old.release_point)
    }

    /// Releases the currently active frame and every pending queued frame,
    /// writing all released timeline points into `released_out` and returning
    /// the number of points written.
    ///
    /// Used on instant fallback from `DirectZeroCopy` to `FullComposite` or on
    /// swapchain teardown so the Vulkan producer can reclaim every buffer with
    /// zero tear and zero deadlock.
    pub fn release_all_for_fallback(&mut self, released_out: &mut [u64]) -> usize {
        let mut count = 0usize;

        if let Some(active) = self.active.take() {
            self.push_released_point(active.release_point);
            if count < released_out.len() {
                released_out[count] = active.release_point;
                count += 1;
            }
        }

        while self.len > 0 {
            if let Some(frame) = self.pending[self.head].take() {
                self.push_released_point(frame.release_point);
                if count < released_out.len() {
                    released_out[count] = frame.release_point;
                    count += 1;
                }
            }
            self.head = (self.head + 1) % MAX_QUEUE_DEPTH;
            self.len -= 1;
        }
        self.head = 0;
        self.tail = 0;

        count
    }
}

/// Active display scanout routing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanoutRoute {
    /// Zero-copy direct flip of a `dma_lend` / VRAM-direct swapchain plane (0 CPU copies).
    DirectZeroCopy,
    /// Fullscreen opaque surface without zero-copy swapchain backing: single-pass
    /// 64-bit masked copy (`fullscreen::copy_masked_xrgb`) directly to scanout back buffer.
    SinglePassMaskedCopy,
    /// Full desktop compositor pass (overlays, lock screen, night light, capture,
    /// accessibility filters, or non-fullscreen geometry).
    FullComposite,
}

/// Reason why a frame could not use [`ScanoutRoute::DirectZeroCopy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    /// Eligible for `DirectZeroCopy`; no fallback occurred.
    None,
    /// An on-screen overlay (menu, popover, notification, software cursor) is active.
    OverlayActive,
    /// Lock screen is active.
    LockScreen,
    /// Night-light color temperature transform is active.
    NightLight,
    /// Screen recording or screen sharing capture is active.
    ScreenCapture,
    /// Accessibility magnifier or color filter is active.
    AccessibilityFilter,
    /// Display is dimmed, sleeping, or in a non-normal power state.
    ScreenPowerMode,
    /// Surface geometry is empty or does not match the output 1:1.
    GeometryMismatch,
    /// Surface is non-opaque and requires alpha blending with desktop behind it.
    NonOpaque,
    /// No zero-copy `dma_lend` / VRAM swapchain frame is bound (eligible for masked copy).
    NoZeroCopyBacking,
    /// Swapchain pixel format is not supported for direct hardware scanout.
    UnsupportedFormat,
}

/// Per-frame compositor state evaluated to choose [`ScanoutRoute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanoutConditions {
    pub output_w: u32,
    pub output_h: u32,
    pub surface_w: u32,
    pub surface_h: u32,
    pub opaque: bool,
    pub has_zero_copy_swapchain: bool,
    pub format: SwapchainFormat,
    pub overlay_active: bool,
    pub lock_screen: bool,
    pub night_light: bool,
    pub screen_capture: bool,
    pub access_view: bool,
    pub screen_normal: bool,
}

/// Pure decision function classifying the optimal [`ScanoutRoute`] and any [`FallbackReason`].
#[inline]
pub const fn classify_route(cond: ScanoutConditions) -> (ScanoutRoute, FallbackReason) {
    if cond.lock_screen {
        return (ScanoutRoute::FullComposite, FallbackReason::LockScreen);
    }
    if cond.overlay_active {
        return (ScanoutRoute::FullComposite, FallbackReason::OverlayActive);
    }
    if cond.night_light {
        return (ScanoutRoute::FullComposite, FallbackReason::NightLight);
    }
    if cond.screen_capture {
        return (ScanoutRoute::FullComposite, FallbackReason::ScreenCapture);
    }
    if cond.access_view {
        return (ScanoutRoute::FullComposite, FallbackReason::AccessibilityFilter);
    }
    if !cond.screen_normal {
        return (ScanoutRoute::FullComposite, FallbackReason::ScreenPowerMode);
    }
    if cond.output_w == 0
        || cond.output_h == 0
        || cond.surface_w != cond.output_w
        || cond.surface_h != cond.output_h
    {
        return (ScanoutRoute::FullComposite, FallbackReason::GeometryMismatch);
    }
    if !cond.opaque {
        return (ScanoutRoute::FullComposite, FallbackReason::NonOpaque);
    }
    if !cond.has_zero_copy_swapchain {
        return (ScanoutRoute::SinglePassMaskedCopy, FallbackReason::NoZeroCopyBacking);
    }
    if !cond.format.supports_direct_scanout() {
        return (ScanoutRoute::FullComposite, FallbackReason::UnsupportedFormat);
    }
    (ScanoutRoute::DirectZeroCopy, FallbackReason::None)
}

/// State transition produced by [`ScanoutStateMachine::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteTransition {
    pub prev: ScanoutRoute,
    pub next: ScanoutRoute,
    pub reason: FallbackReason,
    /// Number of timeline `release_point`s emitted into the caller's slice on fallback.
    pub released_count: usize,
}

impl RouteTransition {
    /// Returns `true` if the route promoted into `DirectZeroCopy`.
    #[inline]
    pub const fn promoted(&self) -> bool {
        !matches!(self.prev, ScanoutRoute::DirectZeroCopy)
            && matches!(self.next, ScanoutRoute::DirectZeroCopy)
    }

    /// Returns `true` if the route fell back out of `DirectZeroCopy`.
    #[inline]
    pub const fn fell_back(&self) -> bool {
        matches!(self.prev, ScanoutRoute::DirectZeroCopy)
            && !matches!(self.next, ScanoutRoute::DirectZeroCopy)
    }
}

/// Direct-scanout promotion and instant-fallback state machine.
#[derive(Clone, Debug)]
pub struct ScanoutStateMachine {
    route: ScanoutRoute,
    last_reason: FallbackReason,
    promotions: u64,
    fallbacks: u64,
    frames_direct: u64,
    frames_masked_copy: u64,
    frames_composited: u64,
}

impl ScanoutStateMachine {
    /// Starts in [`ScanoutRoute::FullComposite`] until an eligible fullscreen
    /// zero-copy swapchain triggers promotion.
    #[inline]
    pub const fn new() -> Self {
        Self {
            route: ScanoutRoute::FullComposite,
            last_reason: FallbackReason::NoZeroCopyBacking,
            promotions: 0,
            fallbacks: 0,
            frames_direct: 0,
            frames_masked_copy: 0,
            frames_composited: 0,
        }
    }

    /// Current active [`ScanoutRoute`].
    #[inline]
    pub const fn route(&self) -> ScanoutRoute {
        self.route
    }

    /// Most recent [`FallbackReason`].
    #[inline]
    pub const fn last_reason(&self) -> FallbackReason {
        self.last_reason
    }

    /// Number of transitions into `DirectZeroCopy`.
    #[inline]
    pub const fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Number of transitions out of `DirectZeroCopy`.
    #[inline]
    pub const fn fallbacks(&self) -> u64 {
        self.fallbacks
    }

    /// Evaluates current frame conditions, updating the active [`ScanoutRoute`].
    ///
    /// Whenever the route leaves `DirectZeroCopy` (e.g. an overlay, lock screen,
    /// night light, or screen capture activates), all active and pending frames
    /// in `queue` are released immediately and their timeline `release_point`s
    /// are written into `released_out` for zero-tear reclamation.
    pub fn evaluate(
        &mut self,
        cond: ScanoutConditions,
        queue: &mut ZeroCopyScanoutQueue,
        released_out: &mut [u64],
    ) -> RouteTransition {
        let prev = self.route;
        let (next, reason) = classify_route(cond);

        let mut released_count = 0usize;
        if matches!(prev, ScanoutRoute::DirectZeroCopy)
            && !matches!(next, ScanoutRoute::DirectZeroCopy)
        {
            released_count = queue.release_all_for_fallback(released_out);
            self.fallbacks = self.fallbacks.saturating_add(1);
        } else if !matches!(prev, ScanoutRoute::DirectZeroCopy)
            && matches!(next, ScanoutRoute::DirectZeroCopy)
        {
            self.promotions = self.promotions.saturating_add(1);
        }

        self.route = next;
        self.last_reason = reason;

        match next {
            ScanoutRoute::DirectZeroCopy => {
                self.frames_direct = self.frames_direct.saturating_add(1);
            }
            ScanoutRoute::SinglePassMaskedCopy => {
                self.frames_masked_copy = self.frames_masked_copy.saturating_add(1);
            }
            ScanoutRoute::FullComposite => {
                self.frames_composited = self.frames_composited.saturating_add(1);
            }
        }

        RouteTransition {
            prev,
            next,
            reason,
            released_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frame(
        image_id: u32,
        format: SwapchainFormat,
        present_mode: PresentMode,
        acquire_point: u64,
        release_point: u64,
    ) -> SwapchainFrame {
        let width = 1920u32;
        let height = 1080u32;
        SwapchainFrame {
            image_id,
            phys_or_va: 0x0000_0001_8000_0000 + (image_id as u64) * 0x0100_0000,
            width,
            height,
            stride_bytes: width * (format.bytes_per_pixel() as u32),
            format,
            present_mode,
            acquire_point,
            release_point,
        }
    }

    fn eligible_conditions() -> ScanoutConditions {
        ScanoutConditions {
            output_w: 1920,
            output_h: 1080,
            surface_w: 1920,
            surface_h: 1080,
            opaque: true,
            has_zero_copy_swapchain: true,
            format: SwapchainFormat::Xrgb8888,
            overlay_active: false,
            lock_screen: false,
            night_light: false,
            screen_capture: false,
            access_view: false,
            screen_normal: true,
        }
    }

    #[test]
    fn exact_nominal_sub_ms_intervals_for_standard_rates() {
        assert_eq!(nominal_interval_us(360), 2_777);
        assert_eq!(nominal_interval_us(240), 4_166);
        assert_eq!(nominal_interval_us(165), 6_060);
        assert_eq!(nominal_interval_us(144), 6_944);
        assert_eq!(nominal_interval_us(120), 8_333);
        assert_eq!(nominal_interval_us(60), 16_666);

        assert_eq!(INTERVAL_360_HZ_US, 2_777);
        assert_eq!(INTERVAL_240_HZ_US, 4_166);
        assert_eq!(INTERVAL_165_HZ_US, 6_060);
        assert_eq!(INTERVAL_144_HZ_US, 6_944);
        assert_eq!(INTERVAL_120_HZ_US, 8_333);
        assert_eq!(INTERVAL_60_HZ_US, 16_666);
    }

    #[test]
    fn pacer_360hz_and_240hz_zero_cumulative_drift_over_one_second() {
        for hz in [60u32, 120, 144, 165, 240, 360] {
            let mut pacer = SubMsDeadlinePacer::new(hz);
            let mut now_us = 0u64;
            let mut presented = 0u32;

            // Present frame 0 at t=0, then step by exact wait_us for `hz` intervals.
            assert!(pacer.is_due(now_us, PresentMode::Fifo));
            assert_eq!(pacer.record_present(now_us, PresentMode::Fifo), None);

            for _ in 0..hz {
                let wait = pacer.wait_us(now_us, PresentMode::Fifo);
                assert!(wait > 0, "expected positive wait for {} Hz", hz);
                assert!(
                    !pacer.is_due(now_us + wait - 1, PresentMode::Fifo),
                    "should not be due 1 us early at {} Hz",
                    hz
                );
                now_us += wait;
                assert!(pacer.is_due(now_us, PresentMode::Fifo));
                pacer.record_present(now_us, PresentMode::Fifo);
                presented += 1;
            }

            assert_eq!(presented, hz);
            // Exact rational sub-µs accumulation lands on 1,000,000 µs with zero drift.
            assert_eq!(
                now_us, US_PER_SEC,
                "expected exact 1s (1_000_000 us) after {} frames at {} Hz, got {}",
                hz, hz, now_us
            );
        }
    }

    #[test]
    fn vrr_48_to_360hz_window_pacing_and_floor_expiry() {
        let vrr = VrrWindow::standard_48_360();
        assert_eq!(vrr.min_interval_us(), 2_777); // 360 Hz ceiling
        assert_eq!(vrr.max_interval_us(), 20_833); // 48 Hz floor

        let mut pacer = SubMsDeadlinePacer::with_vrr(360, vrr);
        assert!(pacer.is_due(0, PresentMode::Vrr));
        pacer.record_present(0, PresentMode::Vrr);

        // Faster than 360 Hz ceiling must wait.
        assert!(!pacer.is_due(2_000, PresentMode::Vrr));
        assert_eq!(pacer.wait_us(2_000, PresentMode::Vrr), 777);
        assert!(!pacer.vrr_floor_expired(2_000));

        // Exactly at 360 Hz ceiling -> due immediately.
        assert!(pacer.is_due(2_777, PresentMode::Vrr));
        assert_eq!(pacer.wait_us(2_777, PresentMode::Vrr), 0);

        // Mid-window adaptive frame at 100 Hz (10,000 us) -> due immediately, floor not expired.
        assert!(pacer.is_due(10_000, PresentMode::Vrr));
        assert!(!pacer.vrr_floor_expired(10_000));
        let delta = pacer.record_present(10_000, PresentMode::Vrr);
        assert_eq!(delta, Some(10_000));

        // After 20,833 us without a new frame, VRR floor expires (keep-alive / LFC needed).
        assert!(!pacer.vrr_floor_expired(10_000 + 20_832));
        assert!(pacer.vrr_floor_expired(10_000 + 20_833));
    }

    #[test]
    fn immediate_mode_zero_wait_presents_without_stalling() {
        let mut pacer = SubMsDeadlinePacer::new(60);
        let mut queue = ZeroCopyScanoutQueue::new();

        for i in 0..4u32 {
            let f = sample_frame(i, SwapchainFormat::Xrgb8888, PresentMode::Immediate, i as u64 + 1, i as u64 + 100);
            queue.enqueue(f).unwrap();
            // Even 100 us apart (10,000 FPS), Immediate presents with 0 wait.
            let now_us = (i as u64) * 100;
            assert_eq!(pacer.wait_us(now_us, PresentMode::Immediate), 0);
            let commit = queue.try_present(now_us, &mut pacer).expect("Immediate must present");
            assert_eq!(commit.frame.image_id, i);
            if i > 0 {
                assert_eq!(commit.released_point, Some((i as u64 - 1) + 100));
            }
        }
        assert_eq!(queue.presented_total(), 4);
    }

    #[test]
    fn mailbox_overwrites_latest_and_releases_superseded_timeline_point() {
        let mut pacer = SubMsDeadlinePacer::new(360);
        let mut queue = ZeroCopyScanoutQueue::new();

        // First frame presents immediately at t=0.
        let f0 = sample_frame(0, SwapchainFormat::Xrgb8888, PresentMode::Mailbox, 1, 10);
        assert_eq!(queue.enqueue(f0), Ok(EnqueueOutcome::Queued { depth: 1 }));
        let c0 = queue.try_present(0, &mut pacer).unwrap();
        assert_eq!(c0.frame.image_id, 0);
        assert_eq!(c0.released_point, None);

        // Producer submits frames 1, 2, 3 before the 360 Hz deadline (2,778 us).
        let f1 = sample_frame(1, SwapchainFormat::Xrgb8888, PresentMode::Mailbox, 2, 11);
        let f2 = sample_frame(2, SwapchainFormat::Xrgb8888, PresentMode::Mailbox, 3, 12);
        let f3 = sample_frame(3, SwapchainFormat::Xrgb8888, PresentMode::Mailbox, 4, 13);

        assert_eq!(queue.enqueue(f1), Ok(EnqueueOutcome::Queued { depth: 1 }));
        assert_eq!(
            queue.enqueue(f2),
            Ok(EnqueueOutcome::Replaced { released_point: 11, depth: 1 })
        );
        assert_eq!(
            queue.enqueue(f3),
            Ok(EnqueueOutcome::Replaced { released_point: 12, depth: 1 })
        );
        assert_eq!(queue.pending_len(), 1);
        assert_eq!(queue.mailbox_overwrites(), 2);

        // Not due yet at 2,000 us.
        assert!(queue.try_present(2_000, &mut pacer).is_none());

        // At 2,778 us (360 Hz deadline), frame 3 is presented and frame 0 (point 10) is released.
        let c1 = queue.try_present(2_778, &mut pacer).unwrap();
        assert_eq!(c1.frame.image_id, 3);
        assert_eq!(c1.released_point, Some(10));

        // Drain released timeline points: superseded 11, 12, then retired front 10.
        let mut released = [0u64; 8];
        let n = queue.drain_released_points(&mut released);
        assert_eq!(n, 3);
        assert_eq!(&released[..3], &[11, 12, 10]);
    }

    #[test]
    fn fifo_preserves_strict_order_and_backpressures_when_full() {
        let mut pacer = SubMsDeadlinePacer::new(240);
        let mut queue = ZeroCopyScanoutQueue::new();

        for i in 0..MAX_QUEUE_DEPTH as u32 {
            let f = sample_frame(i, SwapchainFormat::Xrgb8888, PresentMode::Fifo, i as u64 + 1, i as u64 + 50);
            assert_eq!(queue.enqueue(f), Ok(EnqueueOutcome::Queued { depth: i as usize + 1 }));
        }

        // Next submission must backpressure with QueueFull.
        let overflow = sample_frame(99, SwapchainFormat::Xrgb8888, PresentMode::Fifo, 99, 199);
        assert_eq!(queue.enqueue(overflow), Err(ScanoutError::QueueFull));

        // Present all frames in strict FIFO order on the 240 Hz grid.
        let mut now_us = 0u64;
        for expected_id in 0..MAX_QUEUE_DEPTH as u32 {
            let wait = pacer.wait_us(now_us, PresentMode::Fifo);
            now_us += wait;
            let commit = queue.try_present(now_us, &mut pacer).unwrap();
            assert_eq!(commit.frame.image_id, expected_id);
        }
        assert!(queue.is_empty());
    }

    #[test]
    fn hdr10_and_fp16_linear_rec2020_validation_and_zero_copy_footprint() {
        // 4K HDR10 (A2Rgb10Hdr10: 4 bpp -> 3840 * 4 * 2160 = 33,177,600 bytes)
        let hdr10 = SwapchainFrame {
            image_id: 7,
            phys_or_va: 0x2_0000_0000,
            width: 3840,
            height: 2160,
            stride_bytes: 3840 * 4,
            format: SwapchainFormat::A2Rgb10Hdr10,
            present_mode: PresentMode::Vrr,
            acquire_point: 100,
            release_point: 101,
        };
        assert_eq!(hdr10.validate(), Ok(()));
        assert!(hdr10.format.is_hdr());
        assert!(hdr10.format.is_wide_gamut());
        assert_eq!(hdr10.frame_bytes(), Some(3840 * 2160 * 4));

        // 1080p FP16 Linear Rec.2020 (8 bpp -> 1920 * 8 * 1080 = 16,588,800 bytes)
        let fp16 = SwapchainFrame {
            image_id: 8,
            phys_or_va: 0x2_4000_0000,
            width: 1920,
            height: 1080,
            stride_bytes: 1920 * 8,
            format: SwapchainFormat::Fp16LinearRec2020,
            present_mode: PresentMode::Mailbox,
            acquire_point: 200,
            release_point: 201,
        };
        assert_eq!(fp16.validate(), Ok(()));
        assert!(fp16.format.is_hdr());
        assert!(fp16.format.is_wide_gamut());
        assert_eq!(fp16.format.bytes_per_pixel(), 8);
        assert_eq!(fp16.frame_bytes(), Some(1920 * 1080 * 8));

        // Reject misaligned FP16 stride (4-byte aligned instead of 8-byte aligned).
        let bad_align = SwapchainFrame { stride_bytes: 1920 * 8 + 4, ..fp16 };
        assert_eq!(bad_align.validate(), Err(ScanoutError::UnalignedStride));

        // Reject too-small stride, null address, and empty geometry.
        let bad_stride = SwapchainFrame { stride_bytes: 1920 * 4, ..fp16 };
        assert_eq!(bad_stride.validate(), Err(ScanoutError::StrideTooSmall));

        let null_addr = SwapchainFrame { phys_or_va: 0, ..hdr10 };
        assert_eq!(null_addr.validate(), Err(ScanoutError::NullBackingAddress));

        let zero_dim = SwapchainFrame { width: 0, ..hdr10 };
        assert_eq!(zero_dim.validate(), Err(ScanoutError::EmptyGeometry));

        // Present both and verify zero_copy_bytes_avoided tracks exact byte savings.
        let mut queue = ZeroCopyScanoutQueue::new();
        let mut pacer = SubMsDeadlinePacer::new(360);
        queue.enqueue(hdr10).unwrap();
        queue.try_present(0, &mut pacer).unwrap();
        queue.enqueue(fp16).unwrap();
        queue.try_present(3_000, &mut pacer).unwrap();
        assert_eq!(
            queue.zero_copy_bytes_avoided(),
            (3840 * 2160 * 4 + 1920 * 1080 * 8) as u64
        );
    }

    #[test]
    fn instant_overlay_fallback_releases_all_timeline_points_and_repromotes() {
        let mut sm = ScanoutStateMachine::new();
        let mut queue = ZeroCopyScanoutQueue::new();
        let mut pacer = SubMsDeadlinePacer::new(360);
        let mut released = [0u64; 16];

        assert_eq!(sm.route(), ScanoutRoute::FullComposite);

        // Promote eligible fullscreen Vulkan swapchain to DirectZeroCopy.
        let t_promote = sm.evaluate(eligible_conditions(), &mut queue, &mut released);
        assert!(t_promote.promoted());
        assert_eq!(t_promote.next, ScanoutRoute::DirectZeroCopy);
        assert_eq!(t_promote.reason, FallbackReason::None);
        assert_eq!(t_promote.released_count, 0);
        assert_eq!(sm.promotions(), 1);

        // Present active frame (release=501) and queue two pending FIFO frames (502, 503).
        queue.enqueue(sample_frame(1, SwapchainFormat::A2Rgb10Hdr10, PresentMode::Fifo, 401, 501)).unwrap();
        queue.try_present(0, &mut pacer).unwrap();
        queue.enqueue(sample_frame(2, SwapchainFormat::A2Rgb10Hdr10, PresentMode::Fifo, 402, 502)).unwrap();
        queue.enqueue(sample_frame(3, SwapchainFormat::A2Rgb10Hdr10, PresentMode::Fifo, 403, 503)).unwrap();
        assert!(queue.active_frame().is_some());
        assert_eq!(queue.pending_len(), 2);

        // Instant overlay activates -> must immediately fall back to FullComposite
        // and release active + both pending timeline points (501, 502, 503) for zero-tear reclamation.
        let mut cond = eligible_conditions();
        cond.overlay_active = true;
        let t_fallback = sm.evaluate(cond, &mut queue, &mut released);
        assert!(t_fallback.fell_back());
        assert_eq!(t_fallback.next, ScanoutRoute::FullComposite);
        assert_eq!(t_fallback.reason, FallbackReason::OverlayActive);
        assert_eq!(t_fallback.released_count, 3);
        assert_eq!(&released[..3], &[501, 502, 503]);
        assert!(queue.active_frame().is_none());
        assert!(queue.is_empty());
        assert_eq!(sm.fallbacks(), 1);

        // Clear overlay -> seamlessly re-promotes back to DirectZeroCopy.
        let t_repromote = sm.evaluate(eligible_conditions(), &mut queue, &mut released);
        assert!(t_repromote.promoted());
        assert_eq!(t_repromote.next, ScanoutRoute::DirectZeroCopy);
        assert_eq!(sm.promotions(), 2);
    }

    #[test]
    fn all_fallback_triggers_and_single_pass_masked_copy_route() {
        let base = eligible_conditions();

        assert_eq!(
            classify_route(ScanoutConditions { lock_screen: true, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::LockScreen)
        );
        assert_eq!(
            classify_route(ScanoutConditions { overlay_active: true, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::OverlayActive)
        );
        assert_eq!(
            classify_route(ScanoutConditions { night_light: true, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::NightLight)
        );
        assert_eq!(
            classify_route(ScanoutConditions { screen_capture: true, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::ScreenCapture)
        );
        assert_eq!(
            classify_route(ScanoutConditions { access_view: true, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::AccessibilityFilter)
        );
        assert_eq!(
            classify_route(ScanoutConditions { screen_normal: false, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::ScreenPowerMode)
        );
        assert_eq!(
            classify_route(ScanoutConditions { surface_w: 1280, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::GeometryMismatch)
        );
        assert_eq!(
            classify_route(ScanoutConditions { opaque: false, ..base }),
            (ScanoutRoute::FullComposite, FallbackReason::NonOpaque)
        );
        // Opaque 1:1 fullscreen without zero-copy swapchain backing routes to SinglePassMaskedCopy.
        assert_eq!(
            classify_route(ScanoutConditions { has_zero_copy_swapchain: false, ..base }),
            (ScanoutRoute::SinglePassMaskedCopy, FallbackReason::NoZeroCopyBacking)
        );
        // Fullscreen zero-copy HDR10 / FP16 routes to DirectZeroCopy.
        assert_eq!(
            classify_route(ScanoutConditions { format: SwapchainFormat::Fp16LinearRec2020, ..base }),
            (ScanoutRoute::DirectZeroCopy, FallbackReason::None)
        );
    }
}
