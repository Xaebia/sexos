// SPDX-License-Identifier: GPL-3.0-only
//! Fast scanout pipeline for `sexdisplay`:
//! - [`StripPipelinePlanner`]: 2..=16 cache-line-aligned horizontal DMA strips
//!   that overlap copy-engine upload with active scanout (4K60 HDMI, 1080p120,
//!   and 360 Hz esports presets).
//! - [`TripleBufferSwapchain`]: tear-free `Front | Queued | Drawing` mailbox
//!   state machine that never overwrites the scanning-out front buffer.
//! - [`DirectScanoutGate`]: promotes a single opaque full-screen window to
//!   zero-copy direct scanout and falls back immediately to composited output
//!   whenever SilkBar, Ruffle, toasts, blur/glass, capture, recording, access
//!   view, lock screen, or software cursor overlays are active.
//! - [`VblankLateLatch`]: pure-integer microsecond input-sample and
//!   submit-deadline pacing for 60/120/165/240/360 Hz panels targeting 1-frame
//!   input-to-photon latency.
//!
//! Pure integer arithmetic only (zero floating-point operations, compatible
//! with `x86_64-sex.json` `+soft-float`), `#![forbid(unsafe_code)]`, zero
//! external dependencies, `no_std`-compatible.

#![forbid(unsafe_code)]

/// Minimum number of pipelined horizontal DMA strips when damage covers >= 2 rows.
pub const MIN_STRIPS: usize = 2;
/// Maximum number of pipelined horizontal DMA strips per frame.
pub const MAX_STRIPS: usize = 16;
/// Hardware DMA / CPU cache line alignment in bytes.
pub const CACHE_LINE_BYTES: usize = 64;
/// Bytes per ARGB8888 / XRGB8888 scanout pixel.
pub const BYTES_PER_PIXEL: usize = 4;
/// Number of framebuffers in the triple-buffer swapchain.
pub const SWAPCHAIN_SLOTS: usize = 3;

/// Align `value` upward to a power-of-two `align` boundary using saturating arithmetic.
#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}

// ── 1. Overlapping Copy-Engine Strip Pipeline Planner ────────────────────────

/// Descriptor for one cache-line-aligned horizontal DMA strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripDescriptor {
    /// Zero-based strip index within the frame plan (`0..strip_count`).
    pub index: u8,
    /// First scanline (inclusive).
    pub y_start: u32,
    /// One-past-last scanline (exclusive).
    pub y_end: u32,
    /// Number of scanlines in this strip (`y_end - y_start`).
    pub row_count: u32,
    /// Byte offset from start of framebuffer (64-byte cache-line aligned).
    pub byte_offset: usize,
    /// Byte length of this strip DMA transfer (64-byte cache-line aligned).
    pub byte_len: usize,
    /// Copy-engine ping-pong / ring slot (`index & 1`).
    pub upload_slot: u8,
    /// Cumulative estimated microsecond timestamp when this strip finishes DMA upload.
    pub scanout_ready_us: u32,
}

impl StripDescriptor {
    pub const EMPTY: Self = Self {
        index: 0,
        y_start: 0,
        y_end: 0,
        row_count: 0,
        byte_offset: 0,
        byte_len: 0,
        upload_slot: 0,
        scanout_ready_us: 0,
    };
}

/// Complete horizontal DMA strip plan for a single present operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripPlan {
    pub width: u32,
    pub height: u32,
    pub pitch_pixels: u32,
    pub pitch_bytes: usize,
    pub strip_count: usize,
    pub strips: [StripDescriptor; MAX_STRIPS],
    pub active_y_start: u32,
    pub active_y_end: u32,
    pub total_dma_bytes: usize,
    pub estimated_upload_us: u32,
    /// True when strip 0 upload finishes ahead of scanout beam progression and
    /// total pipelined upload stays within the frame period budget.
    pub overlaps_scanout: bool,
}

impl StripPlan {
    pub const EMPTY: Self = Self {
        width: 0,
        height: 0,
        pitch_pixels: 0,
        pitch_bytes: 0,
        strip_count: 0,
        strips: [StripDescriptor::EMPTY; MAX_STRIPS],
        active_y_start: 0,
        active_y_end: 0,
        total_dma_bytes: 0,
        estimated_upload_us: 0,
        overlaps_scanout: false,
    };

    /// Active strip descriptors for this plan.
    #[inline]
    pub fn as_slice(&self) -> &[StripDescriptor] {
        &self.strips[..self.strip_count]
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.strip_count == 0
    }
}

/// Splits dirty scanlines into `2..=16` cache-line-aligned horizontal DMA strips
/// so the copy engine can upload strip `N + 1` while the display controller
/// scans out strip `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripPipelinePlanner {
    target_strips: usize,
    /// Sustained copy-engine DMA bandwidth in MB/s (1 MB = 1_000_000 bytes).
    dma_bandwidth_mb_per_s: u32,
    /// Target display frame period in microseconds.
    frame_period_us: u32,
}

impl StripPipelinePlanner {
    pub const fn new(target_strips: usize, dma_bandwidth_mb_per_s: u32, frame_period_us: u32) -> Self {
        let clamped_strips = if target_strips < MIN_STRIPS {
            MIN_STRIPS
        } else if target_strips > MAX_STRIPS {
            MAX_STRIPS
        } else {
            target_strips
        };
        let bw = if dma_bandwidth_mb_per_s == 0 { 1 } else { dma_bandwidth_mb_per_s };
        let period = if frame_period_us == 0 { 16_667 } else { frame_period_us };
        Self {
            target_strips: clamped_strips,
            dma_bandwidth_mb_per_s: bw,
            frame_period_us: period,
        }
    }

    /// 4K60 HDMI preset: 8 horizontal strips over a 16.667 ms frame window.
    pub const fn preset_4k60_hdmi() -> Self {
        Self::new(8, 8_000, 16_667)
    }

    /// 1080p120 preset: 4 horizontal strips over an 8.333 ms frame window.
    pub const fn preset_1080p120() -> Self {
        Self::new(4, 8_000, 8_333)
    }

    /// 360 Hz esports preset: 4 horizontal strips over a 2.778 ms frame window.
    pub const fn preset_360hz_esports() -> Self {
        Self::new(4, 12_000, 2_778)
    }

    #[inline]
    pub const fn target_strips(&self) -> usize {
        self.target_strips
    }

    #[inline]
    pub const fn frame_period_us(&self) -> u32 {
        self.frame_period_us
    }

    #[inline]
    pub fn set_frame_period_us(&mut self, frame_period_us: u32) {
        if frame_period_us > 0 {
            self.frame_period_us = frame_period_us;
        }
    }

    /// Plan cache-line-aligned horizontal DMA strips for `dirty_y_start..dirty_y_end`.
    pub fn plan_frame(
        &self,
        width: u32,
        height: u32,
        pitch_pixels: u32,
        dirty_y_start: u32,
        dirty_y_end: u32,
    ) -> StripPlan {
        if width == 0 || height == 0 {
            return StripPlan::EMPTY;
        }
        let y0 = dirty_y_start.min(height);
        let y1 = dirty_y_end.min(height);
        if y0 >= y1 {
            return StripPlan::EMPTY;
        }

        let effective_pitch_px = if pitch_pixels < width { width } else { pitch_pixels };
        let raw_pitch_bytes = (effective_pitch_px as usize).saturating_mul(BYTES_PER_PIXEL);
        let pitch_bytes = align_up(raw_pitch_bytes, CACHE_LINE_BYTES);

        let dirty_rows = (y1 - y0) as usize;
        // Honour 2..=16 when at least 2 rows are dirty; degenerate 1-row damage uses 1 strip.
        let strip_count = if dirty_rows < MIN_STRIPS {
            1
        } else {
            self.target_strips.clamp(MIN_STRIPS, MAX_STRIPS).min(dirty_rows)
        };

        let base_rows = dirty_rows / strip_count;
        let extra_rows = dirty_rows % strip_count;

        let mut plan = StripPlan {
            width,
            height,
            pitch_pixels: effective_pitch_px,
            pitch_bytes,
            strip_count,
            strips: [StripDescriptor::EMPTY; MAX_STRIPS],
            active_y_start: y0,
            active_y_end: y1,
            total_dma_bytes: 0,
            estimated_upload_us: 0,
            overlaps_scanout: false,
        };

        // Bandwidth in bytes/us == dma_bandwidth_mb_per_s (since 1 MB/s = 1_000_000 B / 1_000_000 us = 1 B/us).
        let bytes_per_us = self.dma_bandwidth_mb_per_s as u64;
        let mut cur_y = y0;
        let mut cumulative_us: u32 = 0;

        for i in 0..strip_count {
            let rows = (base_rows + usize::from(i < extra_rows)) as u32;
            let next_y = cur_y + rows;
            let byte_offset = (cur_y as usize).saturating_mul(pitch_bytes);
            let byte_len = align_up((rows as usize).saturating_mul(pitch_bytes), CACHE_LINE_BYTES);
            // Round up to at least 1 us for any non-empty transfer.
            let strip_us = (((byte_len as u64).saturating_add(bytes_per_us - 1)) / bytes_per_us)
                .max(1)
                .min(u32::MAX as u64) as u32;
            cumulative_us = cumulative_us.saturating_add(strip_us);

            plan.strips[i] = StripDescriptor {
                index: i as u8,
                y_start: cur_y,
                y_end: next_y,
                row_count: rows,
                byte_offset,
                byte_len,
                upload_slot: (i & 1) as u8,
                scanout_ready_us: cumulative_us,
            };
            plan.total_dma_bytes = plan.total_dma_bytes.saturating_add(byte_len);
            cur_y = next_y;
        }

        plan.estimated_upload_us = cumulative_us;
        // Overlapping upload + scanout is viable when we have >= 2 strips, strip 0
        // finishes well before its scanout slice, and total upload fits in the frame period.
        let strip0_us = plan.strips[0].scanout_ready_us;
        let per_strip_scanout_us = (self.frame_period_us / (strip_count as u32)).max(1);
        plan.overlaps_scanout =
            strip_count >= MIN_STRIPS && strip0_us <= per_strip_scanout_us && cumulative_us <= self.frame_period_us;

        plan
    }
}

// ── 2. Tear-Free Triple-Buffer Swapchain ─────────────────────────────────────

/// Role of a buffer slot inside [`TripleBufferSwapchain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferRole {
    /// Currently being scanned out by the display engine (immutable until next vblank flip).
    Front,
    /// Rendered and ready to become `Front` at the next vblank.
    Queued,
    /// Currently being drawn into by the compositor / copy engine.
    Drawing,
    /// Idle and available for acquisition.
    Free,
}

/// Metadata tracked for each swapchain slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotState {
    pub index: u8,
    pub role: BufferRole,
    pub generation: u64,
    pub damage_y_start: u32,
    pub damage_y_end: u32,
}

/// Snapshot of swapchain counters and slot assignments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainStats {
    pub front: u8,
    pub queued: Option<u8>,
    pub drawing: Option<u8>,
    pub generation: u64,
    pub flips: u64,
    pub dropped_queued: u64,
}

/// Tear-free `Front | Queued | Drawing` triple-buffer mailbox state machine.
///
/// Invariant: `front` is never handed out for drawing, and `queued` (if present)
/// is distinct from both `front` and `drawing`. If a new frame finishes drawing
/// before the display vblank consumes an older `queued` buffer, the older queued
/// buffer is atomically superseded (mailbox semantics) so latency stays bounded
/// at 1 frame with zero tearing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripleBufferSwapchain {
    front: u8,
    queued: Option<u8>,
    drawing: Option<u8>,
    slots: [SlotState; SWAPCHAIN_SLOTS],
    generation: u64,
    flips: u64,
    dropped_queued: u64,
}

impl TripleBufferSwapchain {
    pub const fn new() -> Self {
        Self {
            front: 0,
            queued: None,
            drawing: None,
            slots: [
                SlotState {
                    index: 0,
                    role: BufferRole::Front,
                    generation: 0,
                    damage_y_start: 0,
                    damage_y_end: 0,
                },
                SlotState {
                    index: 1,
                    role: BufferRole::Free,
                    generation: 0,
                    damage_y_start: 0,
                    damage_y_end: 0,
                },
                SlotState {
                    index: 2,
                    role: BufferRole::Free,
                    generation: 0,
                    damage_y_start: 0,
                    damage_y_end: 0,
                },
            ],
            generation: 0,
            flips: 0,
            dropped_queued: 0,
        }
    }

    #[inline]
    pub const fn front_slot(&self) -> u8 {
        self.front
    }

    #[inline]
    pub const fn queued_slot(&self) -> Option<u8> {
        self.queued
    }

    #[inline]
    pub const fn drawing_slot(&self) -> Option<u8> {
        self.drawing
    }

    #[inline]
    pub const fn role_of(&self, slot: u8) -> BufferRole {
        if (slot as usize) < SWAPCHAIN_SLOTS {
            self.slots[slot as usize].role
        } else {
            BufferRole::Free
        }
    }

    #[inline]
    pub const fn slot_state(&self, slot: u8) -> Option<SlotState> {
        if (slot as usize) < SWAPCHAIN_SLOTS {
            Some(self.slots[slot as usize])
        } else {
            None
        }
    }

    /// Acquire a `Free` slot for rendering and transition it to `Drawing`.
    /// Returns `None` if a draw is already in progress.
    pub fn acquire_draw_slot(&mut self) -> Option<u8> {
        if self.drawing.is_some() {
            return None;
        }
        for i in 0..SWAPCHAIN_SLOTS {
            let idx = i as u8;
            if idx != self.front && self.queued != Some(idx) {
                self.drawing = Some(idx);
                self.slots[i].role = BufferRole::Drawing;
                return Some(idx);
            }
        }
        None
    }

    /// Commit the current `Drawing` slot into `Queued` (mailbox-replacing any
    /// unflipped older `Queued` slot, which returns to `Free`).
    pub fn submit_drawn(&mut self, damage_y_start: u32, damage_y_end: u32) -> Option<u64> {
        let drawn = self.drawing.take()?;
        if let Some(old_queued) = self.queued.replace(drawn) {
            self.slots[old_queued as usize].role = BufferRole::Free;
            self.dropped_queued = self.dropped_queued.wrapping_add(1);
        }
        self.generation = self.generation.wrapping_add(1);
        let slot = &mut self.slots[drawn as usize];
        slot.role = BufferRole::Queued;
        slot.generation = self.generation;
        slot.damage_y_start = damage_y_start;
        slot.damage_y_end = damage_y_end;
        Some(self.generation)
    }

    /// Abort an in-progress draw and return its slot to `Free`.
    pub fn cancel_draw(&mut self) -> bool {
        if let Some(drawn) = self.drawing.take() {
            self.slots[drawn as usize].role = BufferRole::Free;
            true
        } else {
            false
        }
    }

    /// Execute an atomic vblank flip: if a `Queued` buffer exists, promote it
    /// to `Front` and release the previous `Front` to `Free`.
    pub fn on_vblank_flip(&mut self) -> Option<u8> {
        let next_front = self.queued.take()?;
        let old_front = self.front;
        self.slots[old_front as usize].role = BufferRole::Free;
        self.slots[next_front as usize].role = BufferRole::Front;
        self.front = next_front;
        self.flips = self.flips.wrapping_add(1);
        Some(next_front)
    }

    pub const fn stats(&self) -> SwapchainStats {
        SwapchainStats {
            front: self.front,
            queued: self.queued,
            drawing: self.drawing,
            generation: self.generation,
            flips: self.flips,
            dropped_queued: self.dropped_queued,
        }
    }
}

// ── 3. Direct-Scanout Promotion & Immediate Fallback Gate ────────────────────

/// Current scanout output path selected by [`DirectScanoutGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanoutMode {
    /// Standard compositor render + publish path.
    Composited,
    /// Zero-copy direct scanout of a single opaque full-screen client surface.
    DirectScanout { surface_id: u64 },
}

/// Exact reason why direct scanout was not selected or fell back to composited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    None,
    InvalidOutput,
    NoEligibleWindow,
    MultipleVisibleWindows,
    NotFullScreen,
    NonOpaque,
    NoBackingBuffer,
    HysteresisPending,
    SilkBarVisible,
    RuffleOverlayActive,
    ToastActive,
    BlurOrGlassActive,
    AccessViewActive,
    CaptureOrShareActive,
    RecordingActive,
    LockScreenActive,
    SoftwareCursorActive,
}

/// Candidate full-screen surface evaluated for zero-copy direct scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectScanoutCandidate {
    pub surface_id: u64,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub opaque: bool,
    pub has_backing_buffer: bool,
}

/// Overlay and compositor-effect flags that force immediate composited fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneOverlayFlags {
    pub silkbar_visible: bool,
    pub ruffle_active: bool,
    pub toast_active: bool,
    pub blur_or_glass_active: bool,
    pub access_view_active: bool,
    pub capture_or_share_active: bool,
    pub recording_active: bool,
    pub lock_screen_active: bool,
    pub software_cursor_active: bool,
}

impl SceneOverlayFlags {
    /// All overlays/effects inactive — direct scanout permitted if geometry matches.
    pub const CLEAR: Self = Self {
        silkbar_visible: false,
        ruffle_active: false,
        toast_active: false,
        blur_or_glass_active: false,
        access_view_active: false,
        capture_or_share_active: false,
        recording_active: false,
        lock_screen_active: false,
        software_cursor_active: false,
    };

    /// Return the highest-priority overlay blocker, or [`FallbackReason::None`].
    pub const fn first_blocker(&self) -> FallbackReason {
        if self.lock_screen_active {
            FallbackReason::LockScreenActive
        } else if self.silkbar_visible {
            FallbackReason::SilkBarVisible
        } else if self.ruffle_active {
            FallbackReason::RuffleOverlayActive
        } else if self.toast_active {
            FallbackReason::ToastActive
        } else if self.blur_or_glass_active {
            FallbackReason::BlurOrGlassActive
        } else if self.access_view_active {
            FallbackReason::AccessViewActive
        } else if self.capture_or_share_active {
            FallbackReason::CaptureOrShareActive
        } else if self.recording_active {
            FallbackReason::RecordingActive
        } else if self.software_cursor_active {
            FallbackReason::SoftwareCursorActive
        } else {
            FallbackReason::None
        }
    }
}

/// Result of one frame evaluation by [`DirectScanoutGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectScanoutDecision {
    pub mode: ScanoutMode,
    pub reason: FallbackReason,
    /// True if this evaluation changed `mode` (promoted, fell back, or switched surface).
    pub transitioned: bool,
}

/// Promotes a single opaque full-screen window to zero-copy direct scanout and
/// immediately falls back to composited output on any SilkBar/Ruffle/toast/blur
/// or system overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectScanoutGate {
    mode: ScanoutMode,
    last_reason: FallbackReason,
    promotions: u64,
    fallbacks: u64,
    consecutive_eligible_frames: u32,
    promote_after_frames: u32,
}

impl DirectScanoutGate {
    /// Create a gate that promotes on the first eligible frame and falls back immediately.
    pub const fn new() -> Self {
        Self::with_hysteresis(1)
    }

    /// Create a gate requiring `promote_after_frames` (>= 1) consecutive eligible frames
    /// before promotion; fallback is always immediate (0 frames delay).
    pub const fn with_hysteresis(promote_after_frames: u32) -> Self {
        Self {
            mode: ScanoutMode::Composited,
            last_reason: FallbackReason::NoEligibleWindow,
            promotions: 0,
            fallbacks: 0,
            consecutive_eligible_frames: 0,
            promote_after_frames: if promote_after_frames == 0 { 1 } else { promote_after_frames },
        }
    }

    pub fn evaluate(
        &mut self,
        output_w: u32,
        output_h: u32,
        visible_window_count: usize,
        candidate: Option<DirectScanoutCandidate>,
        overlays: SceneOverlayFlags,
    ) -> DirectScanoutDecision {
        let prev = self.mode;

        // 1. Overlays always trigger immediate fallback.
        let blocker = overlays.first_blocker();
        if blocker != FallbackReason::None {
            return self.fallback(prev, blocker);
        }

        // 2. Output dimensions must be valid.
        if output_w == 0 || output_h == 0 {
            return self.fallback(prev, FallbackReason::InvalidOutput);
        }

        // 3. Exactly one visible window is required.
        if visible_window_count == 0 {
            return self.fallback(prev, FallbackReason::NoEligibleWindow);
        }
        if visible_window_count > 1 {
            return self.fallback(prev, FallbackReason::MultipleVisibleWindows);
        }

        let Some(c) = candidate else {
            return self.fallback(prev, FallbackReason::NoEligibleWindow);
        };

        if !c.has_backing_buffer {
            return self.fallback(prev, FallbackReason::NoBackingBuffer);
        }
        if !c.opaque {
            return self.fallback(prev, FallbackReason::NonOpaque);
        }
        if c.x != 0 || c.y != 0 || c.width != output_w || c.height != output_h {
            return self.fallback(prev, FallbackReason::NotFullScreen);
        }

        self.consecutive_eligible_frames = self.consecutive_eligible_frames.saturating_add(1);
        if self.consecutive_eligible_frames < self.promote_after_frames {
            self.mode = ScanoutMode::Composited;
            self.last_reason = FallbackReason::HysteresisPending;
            return DirectScanoutDecision {
                mode: self.mode,
                reason: FallbackReason::HysteresisPending,
                transitioned: prev != self.mode,
            };
        }

        let next = ScanoutMode::DirectScanout {
            surface_id: c.surface_id,
        };
        let transitioned = prev != next;
        if transitioned {
            self.promotions = self.promotions.wrapping_add(1);
        }
        self.mode = next;
        self.last_reason = FallbackReason::None;
        DirectScanoutDecision {
            mode: next,
            reason: FallbackReason::None,
            transitioned,
        }
    }

    fn fallback(&mut self, prev: ScanoutMode, reason: FallbackReason) -> DirectScanoutDecision {
        self.consecutive_eligible_frames = 0;
        self.mode = ScanoutMode::Composited;
        self.last_reason = reason;
        let transitioned = prev != ScanoutMode::Composited;
        if transitioned {
            self.fallbacks = self.fallbacks.wrapping_add(1);
        }
        DirectScanoutDecision {
            mode: ScanoutMode::Composited,
            reason,
            transitioned,
        }
    }

    #[inline]
    pub const fn mode(&self) -> ScanoutMode {
        self.mode
    }

    #[inline]
    pub const fn is_direct(&self) -> bool {
        matches!(self.mode, ScanoutMode::DirectScanout { .. })
    }

    #[inline]
    pub const fn last_reason(&self) -> FallbackReason {
        self.last_reason
    }

    #[inline]
    pub const fn promotions(&self) -> u64 {
        self.promotions
    }

    #[inline]
    pub const fn fallbacks(&self) -> u64 {
        self.fallbacks
    }
}

// ── 4. Vblank Late-Latch Input-Sample & Submit-Deadline Pacer ────────────────

/// Supported display refresh rate presets for 1-frame input-to-photon pacing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefreshPreset {
    Hz60,
    Hz120,
    Hz165,
    Hz240,
    Hz360,
}

impl RefreshPreset {
    /// Nominal refresh rate in Hz.
    #[inline]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Hz60 => 60,
            Self::Hz120 => 120,
            Self::Hz165 => 165,
            Self::Hz240 => 240,
            Self::Hz360 => 360,
        }
    }

    /// Frame period in integer microseconds (`round(1_000_000 / hz)`).
    #[inline]
    pub const fn period_us(self) -> u32 {
        match self {
            Self::Hz60 => 16_667,
            Self::Hz120 => 8_333,
            Self::Hz165 => 6_061,
            Self::Hz240 => 4_167,
            Self::Hz360 => 2_778,
        }
    }

    /// Guard band before vblank in microseconds (`period / 12`, clamped `200..=1200`).
    #[inline]
    pub const fn default_safety_margin_us(self) -> u32 {
        let raw = self.period_us() / 12;
        if raw < 200 {
            200
        } else if raw > 1_200 {
            1_200
        } else {
            raw
        }
    }

    /// Map an arbitrary Hz reading to the nearest supported preset.
    #[inline]
    pub const fn from_hz(hz: u32) -> Self {
        if hz >= 300 {
            Self::Hz360
        } else if hz >= 200 {
            Self::Hz240
        } else if hz >= 145 {
            Self::Hz165
        } else if hz >= 90 {
            Self::Hz120
        } else {
            Self::Hz60
        }
    }
}

/// Computed late-latch schedule for the next vblank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatchSchedule {
    /// Upcoming vblank timestamp (microseconds) targeted for scanout.
    pub vblank_target_us: u64,
    /// Latest safe timestamp to sample input so render + strip upload finishes on time.
    pub input_sample_us: u64,
    /// Deadline by which the frame must be submitted to the flip queue.
    pub submit_deadline_us: u64,
    /// Microseconds to sleep/wait before sampling input (`0` if already inside the window).
    pub slack_us: u64,
    /// True if submitting now still fits inside the 1-frame input-to-photon window.
    pub on_time_for_one_frame_latency: bool,
}

/// Vblank-aligned late-latch pacer for 60/120/165/240/360 Hz panels.
///
/// Delays input sampling as close to the upcoming vblank as the smoothed
/// render+upload duration permits, keeping input-to-photon latency at 1 frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VblankLateLatch {
    preset: RefreshPreset,
    last_vblank_us: u64,
    vblank_seq: u64,
    render_estimate_us: u32,
    safety_margin_us: u32,
    on_time_frames: u64,
    missed_deadlines: u64,
}

impl VblankLateLatch {
    pub const fn new(preset: RefreshPreset) -> Self {
        let period = preset.period_us();
        let margin = preset.default_safety_margin_us();
        // Start with a conservative 35% frame budget estimate until real samples arrive.
        let initial_render = (period * 35) / 100;
        Self {
            preset,
            last_vblank_us: 0,
            vblank_seq: 0,
            render_estimate_us: initial_render,
            safety_margin_us: margin,
            on_time_frames: 0,
            missed_deadlines: 0,
        }
    }

    pub fn set_refresh(&mut self, preset: RefreshPreset) {
        self.preset = preset;
        self.safety_margin_us = preset.default_safety_margin_us();
        let max_est = preset.period_us().saturating_sub(self.safety_margin_us);
        if self.render_estimate_us > max_est {
            self.render_estimate_us = max_est;
        }
    }

    #[inline]
    pub const fn preset(&self) -> RefreshPreset {
        self.preset
    }

    #[inline]
    pub const fn period_us(&self) -> u32 {
        self.preset.period_us()
    }

    #[inline]
    pub const fn render_estimate_us(&self) -> u32 {
        self.render_estimate_us
    }

    #[inline]
    pub const fn safety_margin_us(&self) -> u32 {
        self.safety_margin_us
    }

    #[inline]
    pub const fn vblank_seq(&self) -> u64 {
        self.vblank_seq
    }

    #[inline]
    pub const fn on_time_frames(&self) -> u64 {
        self.on_time_frames
    }

    #[inline]
    pub const fn missed_deadlines(&self) -> u64 {
        self.missed_deadlines
    }

    /// Record an observed vblank timestamp (monotonic microseconds).
    pub fn record_vblank(&mut self, vblank_us: u64) {
        if vblank_us >= self.last_vblank_us {
            self.last_vblank_us = vblank_us;
        }
        self.vblank_seq = self.vblank_seq.wrapping_add(1);
    }

    /// Update the pure-integer EMA render+upload cost estimate and deadline counters.
    pub fn record_frame_cost(
        &mut self,
        render_and_upload_us: u32,
        submitted_us: u64,
        target_vblank_us: u64,
    ) {
        let max_est = self.preset.period_us().saturating_sub(self.safety_margin_us);
        let sample = render_and_upload_us.min(max_est);
        // Integer EMA: 75% previous + 25% new sample.
        let blended = ((self.render_estimate_us as u64) * 3 + (sample as u64) + 2) / 4;
        self.render_estimate_us = (blended as u32).min(max_est);

        let deadline = target_vblank_us.saturating_sub(self.safety_margin_us as u64);
        if submitted_us <= deadline {
            self.on_time_frames = self.on_time_frames.wrapping_add(1);
        } else {
            self.missed_deadlines = self.missed_deadlines.wrapping_add(1);
        }
    }

    /// Compute the next vblank target, late-latch input sample timestamp, and submit deadline.
    pub fn schedule_next(&self, now_us: u64) -> LatchSchedule {
        let period = self.preset.period_us() as u64;
        let vblank_target_us = if self.vblank_seq == 0 || now_us < self.last_vblank_us {
            now_us.saturating_add(period)
        } else {
            let elapsed = now_us - self.last_vblank_us;
            let steps = (elapsed / period).saturating_add(1);
            self.last_vblank_us.saturating_add(steps.saturating_mul(period))
        };

        let submit_deadline_us = vblank_target_us.saturating_sub(self.safety_margin_us as u64);
        let input_sample_us = submit_deadline_us.saturating_sub(self.render_estimate_us as u64);
        let slack_us = input_sample_us.saturating_sub(now_us);
        let on_time_for_one_frame_latency = now_us <= submit_deadline_us;

        LatchSchedule {
            vblank_target_us,
            input_sample_us,
            submit_deadline_us,
            slack_us,
            on_time_for_one_frame_latency,
        }
    }
}

// ── 5. Integrated Live Engine for `sexdisplay` ───────────────────────────────

/// Per-frame plan emitted at the start of a `sexdisplay` frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameScanoutPlan {
    pub decision: DirectScanoutDecision,
    pub schedule: LatchSchedule,
    pub draw_slot: Option<u8>,
}

/// Summary emitted when a frame finishes publishing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentOutcome {
    pub generation: Option<u64>,
    pub flipped_front: Option<u8>,
    pub strip_count: usize,
    pub total_dma_bytes: usize,
    pub overlaps_scanout: bool,
    pub direct_scanout: bool,
}

/// Unified fast-scanout coordinator owned by `sexdisplay`.
pub struct FastScanoutEngine {
    pub planner: StripPipelinePlanner,
    pub swapchain: TripleBufferSwapchain,
    pub direct_gate: DirectScanoutGate,
    pub late_latch: VblankLateLatch,
    active_target_vblank_us: u64,
    last_strip_plan: StripPlan,
}

impl FastScanoutEngine {
    pub const fn new() -> Self {
        Self {
            planner: StripPipelinePlanner::preset_4k60_hdmi(),
            swapchain: TripleBufferSwapchain::new(),
            direct_gate: DirectScanoutGate::new(),
            late_latch: VblankLateLatch::new(RefreshPreset::Hz60),
            active_target_vblank_us: 0,
            last_strip_plan: StripPlan::EMPTY,
        }
    }

    /// Reconfigure refresh rate preset and align strip planner period.
    pub fn configure_refresh(&mut self, preset: RefreshPreset) {
        self.late_latch.set_refresh(preset);
        self.planner.set_frame_period_us(preset.period_us());
    }

    /// Evaluate direct-scanout eligibility, schedule late-latch timestamps, and
    /// acquire a tear-free drawing slot for the upcoming frame.
    pub fn begin_frame(
        &mut self,
        now_us: u64,
        output_w: u32,
        output_h: u32,
        visible_windows: usize,
        candidate: Option<DirectScanoutCandidate>,
        overlays: SceneOverlayFlags,
    ) -> FrameScanoutPlan {
        let decision =
            self.direct_gate
                .evaluate(output_w, output_h, visible_windows, candidate, overlays);
        let schedule = self.late_latch.schedule_next(now_us);
        self.active_target_vblank_us = schedule.vblank_target_us;
        let draw_slot = self
            .swapchain
            .drawing_slot()
            .or_else(|| self.swapchain.acquire_draw_slot());
        FrameScanoutPlan {
            decision,
            schedule,
            draw_slot,
        }
    }

    /// Plan cache-line-aligned horizontal DMA strips for the dirty rows being published.
    pub fn plan_publish_strips(
        &mut self,
        width: u32,
        height: u32,
        pitch_pixels: u32,
        dirty_y_start: u32,
        dirty_y_end: u32,
    ) -> StripPlan {
        let plan = self
            .planner
            .plan_frame(width, height, pitch_pixels, dirty_y_start, dirty_y_end);
        self.last_strip_plan = plan;
        plan
    }

    /// Complete a frame submission, update late-latch timing, and flip on vblank if reached.
    pub fn finish_present(
        &mut self,
        dirty_y_start: u32,
        dirty_y_end: u32,
        render_us: u32,
        now_us: u64,
    ) -> PresentOutcome {
        let generation = self.swapchain.submit_drawn(dirty_y_start, dirty_y_end);
        let total_cost_us = render_us.saturating_add(self.last_strip_plan.estimated_upload_us);
        let target = if self.active_target_vblank_us == 0 {
            now_us.saturating_add(self.late_latch.period_us() as u64)
        } else {
            self.active_target_vblank_us
        };
        self.late_latch.record_frame_cost(total_cost_us, now_us, target);

        let flipped_front = if now_us >= target {
            self.late_latch.record_vblank(now_us);
            self.swapchain.on_vblank_flip()
        } else {
            None
        };

        PresentOutcome {
            generation,
            flipped_front,
            strip_count: self.last_strip_plan.strip_count,
            total_dma_bytes: self.last_strip_plan.total_dma_bytes,
            overlaps_scanout: self.last_strip_plan.overlaps_scanout,
            direct_scanout: self.direct_gate.is_direct(),
        }
    }

    /// Abort an uncommitted frame and release its drawing slot.
    pub fn cancel_frame(&mut self) -> bool {
        self.swapchain.cancel_draw()
    }

    /// Handle an explicit hardware vblank interrupt/notification.
    pub fn on_vblank(&mut self, vblank_us: u64) -> Option<u8> {
        self.late_latch.record_vblank(vblank_us);
        self.swapchain.on_vblank_flip()
    }

    #[inline]
    pub const fn last_strip_plan(&self) -> &StripPlan {
        &self.last_strip_plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_planner_4k60_hdmi_aligns_and_covers_all_rows() {
        let planner = StripPipelinePlanner::preset_4k60_hdmi();
        let plan = planner.plan_frame(3840, 2160, 3840, 0, 2160);
        assert_eq!(plan.strip_count, 8);
        assert_eq!(plan.pitch_bytes % CACHE_LINE_BYTES, 0);
        assert!(plan.overlaps_scanout);

        let mut prev_end = 0u32;
        let mut prev_ready = 0u32;
        let mut total_bytes = 0usize;
        for (idx, s) in plan.as_slice().iter().enumerate() {
            assert_eq!(s.index as usize, idx);
            assert_eq!(s.y_start, prev_end);
            assert_eq!(s.y_end - s.y_start, s.row_count);
            assert_eq!(s.byte_offset % CACHE_LINE_BYTES, 0);
            assert_eq!(s.byte_len % CACHE_LINE_BYTES, 0);
            assert_eq!(s.upload_slot, (idx & 1) as u8);
            assert!(s.scanout_ready_us >= prev_ready);
            prev_end = s.y_end;
            prev_ready = s.scanout_ready_us;
            total_bytes += s.byte_len;
        }
        assert_eq!(prev_end, 2160);
        assert_eq!(total_bytes, plan.total_dma_bytes);
    }

    #[test]
    fn strip_planner_1080p120_preset_overlaps_scanout() {
        let planner = StripPipelinePlanner::preset_1080p120();
        let plan = planner.plan_frame(1920, 1080, 1920, 0, 1080);
        assert_eq!(plan.strip_count, 4);
        assert!(plan.overlaps_scanout);
        assert!(plan.estimated_upload_us <= 8_333);
        assert_eq!(plan.strips[0].y_start, 0);
        assert_eq!(plan.strips[3].y_end, 1080);
    }

    #[test]
    fn strip_planner_clamps_strip_bounds_2_to_16() {
        let low = StripPipelinePlanner::new(0, 8_000, 16_667);
        assert_eq!(low.target_strips(), MIN_STRIPS);
        let p_low = low.plan_frame(1280, 800, 1280, 0, 800);
        assert_eq!(p_low.strip_count, 2);

        let high = StripPipelinePlanner::new(99, 8_000, 16_667);
        assert_eq!(high.target_strips(), MAX_STRIPS);
        let p_high = high.plan_frame(1280, 800, 1280, 0, 800);
        assert_eq!(p_high.strip_count, 16);
    }

    #[test]
    fn strip_planner_handles_padded_pitch_and_partial_damage() {
        let planner = StripPipelinePlanner::new(4, 8_000, 16_667);
        // Unaligned pitch 1366 px -> 5464 bytes -> aligned up to 5504 bytes (multiple of 64).
        let plan = planner.plan_frame(1366, 768, 1366, 100, 120);
        assert_eq!(plan.pitch_bytes, 5504);
        assert_eq!(plan.pitch_bytes % CACHE_LINE_BYTES, 0);
        assert_eq!(plan.strip_count, 4);
        assert_eq!(plan.active_y_start, 100);
        assert_eq!(plan.active_y_end, 120);
        for s in plan.as_slice() {
            assert_eq!(s.row_count, 5);
            assert_eq!(s.byte_offset % CACHE_LINE_BYTES, 0);
            assert_eq!(s.byte_len % CACHE_LINE_BYTES, 0);
        }
    }

    #[test]
    fn strip_planner_handles_empty_and_single_row_damage() {
        let planner = StripPipelinePlanner::preset_4k60_hdmi();
        assert!(planner.plan_frame(0, 1080, 0, 0, 1080).is_empty());
        assert!(planner.plan_frame(1920, 1080, 1920, 500, 500).is_empty());
        assert!(planner.plan_frame(1920, 1080, 1920, 600, 500).is_empty());

        let one_row = planner.plan_frame(1920, 1080, 1920, 42, 43);
        assert_eq!(one_row.strip_count, 1);
        assert_eq!(one_row.strips[0].y_start, 42);
        assert_eq!(one_row.strips[0].y_end, 43);
    }

    #[test]
    fn triple_buffer_front_queued_drawing_transitions_never_overwrite_front() {
        let mut sc = TripleBufferSwapchain::new();
        assert_eq!(sc.front_slot(), 0);
        assert_eq!(sc.role_of(0), BufferRole::Front);
        assert_eq!(sc.role_of(1), BufferRole::Free);
        assert_eq!(sc.role_of(2), BufferRole::Free);

        // Acquire first draw slot -> must not be Front (0).
        let d1 = sc.acquire_draw_slot().expect("draw slot 1");
        assert_ne!(d1, 0);
        assert_eq!(sc.role_of(d1), BufferRole::Drawing);
        // Double acquire rejected while Drawing is active.
        assert_eq!(sc.acquire_draw_slot(), None);

        // Submit d1 -> becomes Queued.
        let g1 = sc.submit_drawn(0, 1080).expect("gen 1");
        assert_eq!(g1, 1);
        assert_eq!(sc.queued_slot(), Some(d1));
        assert_eq!(sc.role_of(d1), BufferRole::Queued);
        assert_eq!(sc.role_of(0), BufferRole::Front);

        // Acquire second draw slot before vblank -> must be the third slot (neither Front nor Queued).
        let d2 = sc.acquire_draw_slot().expect("draw slot 2");
        assert_ne!(d2, 0);
        assert_ne!(d2, d1);
        assert_eq!(sc.role_of(d2), BufferRole::Drawing);

        // Flip on vblank -> Queued (d1) becomes Front, old Front (0) becomes Free, d2 stays Drawing.
        let new_front = sc.on_vblank_flip().expect("vblank flip");
        assert_eq!(new_front, d1);
        assert_eq!(sc.front_slot(), d1);
        assert_eq!(sc.role_of(d1), BufferRole::Front);
        assert_eq!(sc.role_of(0), BufferRole::Free);
        assert_eq!(sc.role_of(d2), BufferRole::Drawing);
    }

    #[test]
    fn triple_buffer_mailbox_supersedes_unflipped_queued_slot() {
        let mut sc = TripleBufferSwapchain::new();
        let d1 = sc.acquire_draw_slot().unwrap();
        assert_eq!(sc.submit_drawn(0, 500), Some(1));

        let d2 = sc.acquire_draw_slot().unwrap();
        assert_ne!(d2, d1);
        assert_eq!(sc.submit_drawn(0, 1080), Some(2));

        // d1 was superseded and returned to Free; d2 is now Queued; 0 is still Front.
        assert_eq!(sc.role_of(0), BufferRole::Front);
        assert_eq!(sc.role_of(d1), BufferRole::Free);
        assert_eq!(sc.role_of(d2), BufferRole::Queued);
        let stats = sc.stats();
        assert_eq!(stats.dropped_queued, 1);
        assert_eq!(stats.flips, 0);

        // Next vblank flips directly to the newest frame (d2).
        assert_eq!(sc.on_vblank_flip(), Some(d2));
        assert_eq!(sc.stats().flips, 1);
        // Second vblank with nothing queued is a no-op.
        assert_eq!(sc.on_vblank_flip(), None);
    }

    #[test]
    fn triple_buffer_cancel_draw_releases_slot() {
        let mut sc = TripleBufferSwapchain::new();
        assert!(!sc.cancel_draw());
        let d = sc.acquire_draw_slot().unwrap();
        assert_eq!(sc.role_of(d), BufferRole::Drawing);
        assert!(sc.cancel_draw());
        assert_eq!(sc.role_of(d), BufferRole::Free);
        assert_eq!(sc.drawing_slot(), None);
    }

    #[test]
    fn direct_scanout_promotes_single_opaque_fullscreen_window() {
        let mut gate = DirectScanoutGate::new();
        let win = DirectScanoutCandidate {
            surface_id: 42,
            x: 0,
            y: 0,
            width: 3840,
            height: 2160,
            opaque: true,
            has_backing_buffer: true,
        };
        let dec = gate.evaluate(3840, 2160, 1, Some(win), SceneOverlayFlags::CLEAR);
        assert_eq!(dec.mode, ScanoutMode::DirectScanout { surface_id: 42 });
        assert_eq!(dec.reason, FallbackReason::None);
        assert!(dec.transitioned);
        assert!(gate.is_direct());
        assert_eq!(gate.promotions(), 1);
    }

    #[test]
    fn direct_scanout_falls_back_immediately_on_silkbar_ruffle_toast_blur() {
        let mut gate = DirectScanoutGate::new();
        let win = DirectScanoutCandidate {
            surface_id: 7,
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            opaque: true,
            has_backing_buffer: true,
        };

        // Promote first.
        assert!(gate.evaluate(1920, 1080, 1, Some(win), SceneOverlayFlags::CLEAR).mode == ScanoutMode::DirectScanout { surface_id: 7 });

        // SilkBar appears -> immediate fallback.
        let mut flags = SceneOverlayFlags::CLEAR;
        flags.silkbar_visible = true;
        let dec = gate.evaluate(1920, 1080, 1, Some(win), flags);
        assert_eq!(dec.mode, ScanoutMode::Composited);
        assert_eq!(dec.reason, FallbackReason::SilkBarVisible);
        assert!(dec.transitioned);

        // Re-promote, then Ruffle overlay -> immediate fallback.
        gate.evaluate(1920, 1080, 1, Some(win), SceneOverlayFlags::CLEAR);
        let mut flags = SceneOverlayFlags::CLEAR;
        flags.ruffle_active = true;
        let dec = gate.evaluate(1920, 1080, 1, Some(win), flags);
        assert_eq!(dec.mode, ScanoutMode::Composited);
        assert_eq!(dec.reason, FallbackReason::RuffleOverlayActive);

        // Re-promote, then Toast -> immediate fallback.
        gate.evaluate(1920, 1080, 1, Some(win), SceneOverlayFlags::CLEAR);
        let mut flags = SceneOverlayFlags::CLEAR;
        flags.toast_active = true;
        let dec = gate.evaluate(1920, 1080, 1, Some(win), flags);
        assert_eq!(dec.mode, ScanoutMode::Composited);
        assert_eq!(dec.reason, FallbackReason::ToastActive);

        // Re-promote, then Blur/Glass -> immediate fallback.
        gate.evaluate(1920, 1080, 1, Some(win), SceneOverlayFlags::CLEAR);
        let mut flags = SceneOverlayFlags::CLEAR;
        flags.blur_or_glass_active = true;
        let dec = gate.evaluate(1920, 1080, 1, Some(win), flags);
        assert_eq!(dec.mode, ScanoutMode::Composited);
        assert_eq!(dec.reason, FallbackReason::BlurOrGlassActive);
        assert_eq!(gate.fallbacks(), 4);
    }

    #[test]
    fn direct_scanout_rejects_multi_window_non_opaque_and_non_fullscreen() {
        let mut gate = DirectScanoutGate::new();
        let win = DirectScanoutCandidate {
            surface_id: 9,
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            opaque: true,
            has_backing_buffer: true,
        };

        let d_multi = gate.evaluate(1920, 1080, 2, Some(win), SceneOverlayFlags::CLEAR);
        assert_eq!(d_multi.reason, FallbackReason::MultipleVisibleWindows);
        assert!(!gate.is_direct());

        let mut partial = win;
        partial.height = 1052;
        let d_partial = gate.evaluate(1920, 1080, 1, Some(partial), SceneOverlayFlags::CLEAR);
        assert_eq!(d_partial.reason, FallbackReason::NotFullScreen);

        let mut alpha = win;
        alpha.opaque = false;
        let d_alpha = gate.evaluate(1920, 1080, 1, Some(alpha), SceneOverlayFlags::CLEAR);
        assert_eq!(d_alpha.reason, FallbackReason::NonOpaque);

        let mut no_buf = win;
        no_buf.has_backing_buffer = false;
        let d_nobuf = gate.evaluate(1920, 1080, 1, Some(no_buf), SceneOverlayFlags::CLEAR);
        assert_eq!(d_nobuf.reason, FallbackReason::NoBackingBuffer);
    }

    #[test]
    fn direct_scanout_hysteresis_delays_promotion_but_not_fallback() {
        let mut gate = DirectScanoutGate::with_hysteresis(3);
        let win = DirectScanoutCandidate {
            surface_id: 12,
            x: 0,
            y: 0,
            width: 2560,
            height: 1440,
            opaque: true,
            has_backing_buffer: true,
        };

        assert_eq!(
            gate.evaluate(2560, 1440, 1, Some(win), SceneOverlayFlags::CLEAR).reason,
            FallbackReason::HysteresisPending
        );
        assert_eq!(
            gate.evaluate(2560, 1440, 1, Some(win), SceneOverlayFlags::CLEAR).reason,
            FallbackReason::HysteresisPending
        );
        let promoted = gate.evaluate(2560, 1440, 1, Some(win), SceneOverlayFlags::CLEAR);
        assert_eq!(promoted.mode, ScanoutMode::DirectScanout { surface_id: 12 });

        // Fallback must still happen in 0 frames.
        let mut flags = SceneOverlayFlags::CLEAR;
        flags.toast_active = true;
        let fb = gate.evaluate(2560, 1440, 1, Some(win), flags);
        assert_eq!(fb.mode, ScanoutMode::Composited);
        assert_eq!(fb.reason, FallbackReason::ToastActive);
    }

    #[test]
    fn vblank_late_latch_all_five_refresh_presets() {
        let expected = [
            (RefreshPreset::Hz60, 60, 16_667),
            (RefreshPreset::Hz120, 120, 8_333),
            (RefreshPreset::Hz165, 165, 6_061),
            (RefreshPreset::Hz240, 240, 4_167),
            (RefreshPreset::Hz360, 360, 2_778),
        ];
        for (preset, hz, period_us) in expected {
            assert_eq!(preset.hz(), hz);
            assert_eq!(preset.period_us(), period_us);
            assert_eq!(RefreshPreset::from_hz(hz), preset);

            let mut latch = VblankLateLatch::new(preset);
            latch.record_vblank(100_000);
            let sched = latch.schedule_next(100_100);
            assert_eq!(sched.vblank_target_us, 100_000 + period_us as u64);
            assert!(sched.input_sample_us < sched.submit_deadline_us);
            assert!(sched.submit_deadline_us < sched.vblank_target_us);
            assert!(sched.on_time_for_one_frame_latency);
        }
    }

    #[test]
    fn vblank_late_latch_360hz_one_frame_latency_and_ema_adaptation() {
        let mut latch = VblankLateLatch::new(RefreshPreset::Hz360);
        latch.record_vblank(1_000_000);

        // Feed fast 800 us render samples -> estimate should converge downward toward 800 us.
        let initial_est = latch.render_estimate_us();
        for i in 0..8u64 {
            let vblank = 1_000_000 + (i + 1) * 2_778;
            latch.record_frame_cost(800, vblank - 400, vblank);
        }
        assert!(latch.render_estimate_us() <= initial_est);
        assert_eq!(latch.on_time_frames(), 8);
        assert_eq!(latch.missed_deadlines(), 0);

        // Late submission past safety margin increments missed_deadlines.
        let vblank = 1_000_000 + 9 * 2_778;
        latch.record_frame_cost(1_500, vblank - 50, vblank);
        assert_eq!(latch.missed_deadlines(), 1);
    }

    #[test]
    fn vblank_late_latch_detects_missed_window_in_schedule() {
        let mut latch = VblankLateLatch::new(RefreshPreset::Hz240);
        latch.record_vblank(50_000);
        // 50 us before the 54_167 us vblank is inside the safety margin -> not on time.
        let late = latch.schedule_next(54_117);
        assert_eq!(late.vblank_target_us, 54_167);
        assert!(!late.on_time_for_one_frame_latency);
        assert_eq!(late.slack_us, 0);
    }

    #[test]
    fn fast_scanout_engine_end_to_end_composited_and_direct_cycle() {
        let mut engine = FastScanoutEngine::new();
        engine.configure_refresh(RefreshPreset::Hz120);
        engine.on_vblank(10_000);

        // Desktop frame with SilkBar visible -> stays Composited, plans strips, submits cleanly.
        let mut desktop_flags = SceneOverlayFlags::CLEAR;
        desktop_flags.silkbar_visible = true;
        let f1 = engine.begin_frame(10_500, 1920, 1080, 1, None, desktop_flags);
        assert_eq!(f1.decision.mode, ScanoutMode::Composited);
        assert!(f1.draw_slot.is_some());
        let strips = engine.plan_publish_strips(1920, 1080, 1920, 0, 1080);
        assert_eq!(strips.strip_count, 8);
        let out1 = engine.finish_present(0, 1080, 1_200, 12_500);
        assert_eq!(out1.generation, Some(1));
        assert!(!out1.direct_scanout);
        assert_eq!(engine.on_vblank(18_333), f1.draw_slot);

        // Fullscreen opaque game frame with SilkBar hidden -> promotes to DirectScanout.
        let game = DirectScanoutCandidate {
            surface_id: 77,
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            opaque: true,
            has_backing_buffer: true,
        };
        let f2 = engine.begin_frame(18_500, 1920, 1080, 1, Some(game), SceneOverlayFlags::CLEAR);
        assert_eq!(f2.decision.mode, ScanoutMode::DirectScanout { surface_id: 77 });
        let out2 = engine.finish_present(0, 1080, 600, 19_500);
        assert_eq!(out2.generation, Some(2));
        assert!(out2.direct_scanout);
    }
}
