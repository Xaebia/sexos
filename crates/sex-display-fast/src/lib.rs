// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! High-throughput display pipeline primitives for SexOS (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, zero heap allocation, zero external dependencies,
//! pure integer arithmetic safe for `+soft-float` targets).
//!
//! Solves two display bottlenecks on high-resolution / high-refresh hardware:
//! 1. **HDMI 4K60 / 1080p120 throughput** ([`StripPipelinePlanner`]): splits a
//!    frame into `2..=16` cache-line-aligned horizontal DMA strips and overlaps
//!    copy-engine upload of strip `k + 1` with GPU/scanout processing of strip `k`.
//! 2. **Tear-free zero-stall buffering** ([`TripleBufferSwapchain`]): 3-slot
//!    (`Front | Queued | Drawing | Free`) swapchain supporting both zero-stall
//!    `Mailbox` (drops unflipped queued frames) and vsync-paced `Fifo` modes,
//!    strictly enforcing that the producer never writes to `Front`.
//! 3. **Zero-copy full-screen presentation** ([`DirectScanoutGate`]): promotes
//!    single opaque full-screen surfaces to `ScanoutMode::DirectScanout(surface_id)`
//!    and immediately falls back to `ScanoutMode::Composited` whenever SilkBar,
//!    Ruffle popups, toasts, glass blur, animations, or software cursors appear.
//! 4. **360 Hz 1-frame input-to-photon latency** ([`VblankLateLatch`]): schedules
//!    late input sampling and frame submission relative to the next vblank with
//!    adaptive safety margins for 60 / 120 / 165 / 240 / 360 Hz outputs.

#![no_std]
#![forbid(unsafe_code)]

// ============================================================================
// Shared Display Geometry & Constants
// ============================================================================

/// Minimum number of horizontal DMA strips in a pipelined frame.
pub const MIN_STRIPS: usize = 2;
/// Maximum number of horizontal DMA strips in a pipelined frame.
pub const MAX_STRIPS: usize = 16;
/// Default CPU/PCIe cache-line alignment in bytes.
pub const DEFAULT_CACHE_LINE_BYTES: u32 = 64;
/// 4K60 frame deadline in microseconds (`1_000_000 / 60` rounded).
pub const DEADLINE_4K60_US: u64 = 16_667;
/// 1080p120 frame deadline in microseconds (`1_000_000 / 120` rounded).
pub const DEADLINE_1080P120_US: u64 = 8_333;
/// 360 Hz frame budget in microseconds (`1_000_000 / 360` rounded).
pub const BUDGET_360HZ_US: u64 = 2_778;

/// Contiguous horizontal row range `[first, end)`, matching `sexdisplay::frame_output::Rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRange {
    pub first: u32,
    pub end: u32,
}

impl RowRange {
    /// Empty row range.
    pub const EMPTY: Self = Self { first: 0, end: 0 };

    /// Constructs a row range `[first, end)`.
    #[inline]
    pub const fn new(first: u32, end: u32) -> Self {
        Self { first, end }
    }

    /// Returns `true` if the range contains zero rows.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.first >= self.end
    }

    /// Number of rows covered by this range.
    #[inline]
    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.first)
    }
}

/// Rounds `value` up to the next multiple of `align` (if `align > 0`), returning
/// `None` on overflow.
#[inline]
pub const fn align_up_u32(value: u32, align: u32) -> Option<u32> {
    if align <= 1 {
        return Some(value);
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

/// Computes `ceil(num / den)` in `u128` and narrows to `u64` (saturating on
/// overflow, returning `0` if `den == 0`).
#[inline]
const fn div_ceil_u128_to_u64(num: u128, den: u128) -> u64 {
    if den == 0 {
        return 0;
    }
    let q = num / den;
    let r = num % den;
    let res = if r > 0 { q.saturating_add(1) } else { q };
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

// ============================================================================
// 1. Overlapping Copy-Engine Strip Scheduler
// ============================================================================

/// Framebuffer layout used by [`StripPipelinePlanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameGeometry {
    pub width: u32,
    pub height: u32,
    pub bpp: u32,
    pub stride_bytes: u32,
    pub cache_line_bytes: u32,
}

impl FrameGeometry {
    /// Creates a cache-line-aligned frame geometry. Returns `None` if any
    /// dimension or `bpp` is zero, or if stride computation overflows.
    #[inline]
    pub const fn new(width: u32, height: u32, bpp: u32, cache_line_bytes: u32) -> Option<Self> {
        if width == 0 || height == 0 || bpp == 0 {
            return None;
        }
        let align = if cache_line_bytes == 0 {
            DEFAULT_CACHE_LINE_BYTES
        } else {
            cache_line_bytes
        };
        let raw_stride = match width.checked_mul(bpp) {
            Some(v) => v,
            None => return None,
        };
        let stride_bytes = match align_up_u32(raw_stride, align) {
            Some(v) => v,
            None => return None,
        };
        Some(Self {
            width,
            height,
            bpp,
            stride_bytes,
            cache_line_bytes: align,
        })
    }

    /// Standard 4K UHD (3840x2160, 32-bit XRGB8888, 64-byte cache-line stride).
    #[inline]
    pub const fn uhd_4k() -> Self {
        Self {
            width: 3840,
            height: 2160,
            bpp: 4,
            stride_bytes: 3840 * 4,
            cache_line_bytes: DEFAULT_CACHE_LINE_BYTES,
        }
    }

    /// Standard 1080p FHD (1920x1080, 32-bit XRGB8888, 64-byte cache-line stride).
    #[inline]
    pub const fn fhd_1080p() -> Self {
        Self {
            width: 1920,
            height: 1080,
            bpp: 4,
            stride_bytes: 1920 * 4,
            cache_line_bytes: DEFAULT_CACHE_LINE_BYTES,
        }
    }

    /// Total framebuffer byte size (`stride_bytes * height`).
    #[inline]
    pub const fn frame_bytes(self) -> Option<u64> {
        (self.stride_bytes as u64).checked_mul(self.height as u64)
    }
}

/// Timing parameters for a two-stage copy-engine DMA + GPU/scanout flip pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripTimingModel {
    /// Full-frame CPU/PCIe copy-engine DMA upload duration in microseconds.
    pub full_frame_upload_us: u64,
    /// Full-frame GPU/scanout processing + flip duration in microseconds.
    pub full_frame_flip_us: u64,
    /// Fixed per-strip descriptor / fence synchronization overhead in microseconds.
    pub per_strip_overhead_us: u64,
    /// Target frame deadline in microseconds (e.g. `16_667` for 60 Hz, `8_333` for 120 Hz).
    pub target_deadline_us: u64,
}

impl StripTimingModel {
    /// Sequential full-frame time with no strip pipelining (`upload + flip`).
    #[inline]
    pub const fn sequential_total_us(self) -> u64 {
        self.full_frame_upload_us.saturating_add(self.full_frame_flip_us)
    }
}

/// Single horizontal DMA strip within a [`StripPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripDescriptor {
    pub index: u8,
    pub rows: RowRange,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub dma_start_us: u64,
    pub dma_end_us: u64,
    pub scanout_start_us: u64,
    pub scanout_end_us: u64,
}

impl StripDescriptor {
    const EMPTY: Self = Self {
        index: 0,
        rows: RowRange::EMPTY,
        byte_offset: 0,
        byte_len: 0,
        dma_start_us: 0,
        dma_end_us: 0,
        scanout_start_us: 0,
        scanout_end_us: 0,
    };

    /// Number of scanlines covered by this strip.
    #[inline]
    pub const fn row_count(self) -> u32 {
        self.rows.len()
    }
}

/// Complete pipelined strip schedule produced by [`StripPipelinePlanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripPlan {
    strip_count: usize,
    strips: [StripDescriptor; MAX_STRIPS],
    pub sequential_total_us: u64,
    pub pipelined_total_us: u64,
    pub overlap_saved_us: u64,
    pub meets_deadline: bool,
    /// Integer speedup in permille (`1000` = 1.000x, `1650` = 1.650x).
    pub speedup_permille: u32,
}

impl StripPlan {
    /// Active strip descriptors in submission order.
    #[inline]
    pub fn strips(&self) -> &[StripDescriptor] {
        &self.strips[..self.strip_count]
    }

    /// Number of horizontal strips in this plan.
    #[inline]
    pub const fn strip_count(&self) -> usize {
        self.strip_count
    }

    /// Verifies that every strip's byte offset and length are aligned to `align_bytes`.
    #[inline]
    pub fn is_cache_aligned(&self, align_bytes: u32) -> bool {
        if align_bytes <= 1 {
            return true;
        }
        let a = align_bytes as u64;
        let mut i = 0;
        while i < self.strip_count {
            let s = self.strips[i];
            if s.byte_offset % a != 0 || s.byte_len % a != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// Stateless planner for overlapping PCIe copy-engine DMA strips with GPU/scanout processing.
pub struct StripPipelinePlanner;

impl StripPipelinePlanner {
    /// Plans a full-frame `strip_count`-strip overlapping DMA + scanout pipeline.
    ///
    /// Returns `None` if `strip_count` is outside `MIN_STRIPS..=MAX_STRIPS`,
    /// geometry is invalid, or `geometry.height < strip_count`.
    pub fn plan(
        geometry: FrameGeometry,
        timing: StripTimingModel,
        strip_count: usize,
    ) -> Option<StripPlan> {
        Self::plan_rows(geometry, RowRange::new(0, geometry.height), timing, strip_count)
    }

    /// Plans an overlapping DMA + scanout pipeline over a specific horizontal
    /// [`RowRange`] (e.g. a damage band).
    pub fn plan_rows(
        geometry: FrameGeometry,
        damage_rows: RowRange,
        timing: StripTimingModel,
        strip_count: usize,
    ) -> Option<StripPlan> {
        if strip_count < MIN_STRIPS || strip_count > MAX_STRIPS {
            return None;
        }
        if geometry.width == 0 || geometry.height == 0 || geometry.bpp == 0 || geometry.stride_bytes == 0 {
            return None;
        }
        let clamped_start = damage_rows.first.min(geometry.height);
        let clamped_end = damage_rows.end.min(geometry.height);
        if clamped_start >= clamped_end {
            return None;
        }
        let total_rows = clamped_end - clamped_start;
        if (total_rows as usize) < strip_count {
            return None;
        }

        let base_rows = total_rows / (strip_count as u32);
        let extra_rows = total_rows % (strip_count as u32);
        let stride = geometry.stride_bytes as u64;
        let frame_h = geometry.height as u128;

        let mut strips = [StripDescriptor::EMPTY; MAX_STRIPS];
        let mut cur_row = clamped_start;
        let mut prev_dma_end: u64 = 0;
        let mut prev_scanout_end: u64 = 0;

        let mut k = 0usize;
        while k < strip_count {
            let rows_k = base_rows + if (k as u32) < extra_rows { 1 } else { 0 };
            let next_row = cur_row.checked_add(rows_k)?;
            let byte_offset = (cur_row as u64).checked_mul(stride)?;
            let byte_len = (rows_k as u64).checked_mul(stride)?;

            // Proportional DMA upload & GPU/scanout durations for this strip.
            let dma_work = div_ceil_u128_to_u64(
                (timing.full_frame_upload_us as u128).saturating_mul(rows_k as u128),
                frame_h,
            );
            let dma_dur = dma_work.saturating_add(timing.per_strip_overhead_us);

            let flip_dur = div_ceil_u128_to_u64(
                (timing.full_frame_flip_us as u128).saturating_mul(rows_k as u128),
                frame_h,
            );

            // Two-stage flow-shop schedule:
            //   Stage 1 (Copy Engine DMA): runs strip k as soon as strip k-1 DMA finishes.
            //   Stage 2 (GPU/Scanout):     runs strip k once strip k DMA AND strip k-1 scanout finish.
            let dma_start_us = prev_dma_end;
            let dma_end_us = dma_start_us.saturating_add(dma_dur);
            let scanout_start_us = if dma_end_us > prev_scanout_end {
                dma_end_us
            } else {
                prev_scanout_end
            };
            let scanout_end_us = scanout_start_us.saturating_add(flip_dur);

            strips[k] = StripDescriptor {
                index: k as u8,
                rows: RowRange::new(cur_row, next_row),
                byte_offset,
                byte_len,
                dma_start_us,
                dma_end_us,
                scanout_start_us,
                scanout_end_us,
            };

            prev_dma_end = dma_end_us;
            prev_scanout_end = scanout_end_us;
            cur_row = next_row;
            k += 1;
        }

        // Sequential time for the covered row range.
        let seq_upload = div_ceil_u128_to_u64(
            (timing.full_frame_upload_us as u128).saturating_mul(total_rows as u128),
            frame_h,
        );
        let seq_flip = div_ceil_u128_to_u64(
            (timing.full_frame_flip_us as u128).saturating_mul(total_rows as u128),
            frame_h,
        );
        let sequential_total_us = seq_upload.saturating_add(seq_flip);
        let pipelined_total_us = prev_scanout_end;
        let overlap_saved_us = sequential_total_us.saturating_sub(pipelined_total_us);
        let meets_deadline = pipelined_total_us <= timing.target_deadline_us;

        let speedup_permille = if pipelined_total_us == 0 {
            1000
        } else {
            let num = (sequential_total_us as u128).saturating_mul(1000);
            let sp = num / (pipelined_total_us as u128);
            if sp > u32::MAX as u128 {
                u32::MAX
            } else {
                sp as u32
            }
        };

        Some(StripPlan {
            strip_count,
            strips,
            sequential_total_us,
            pipelined_total_us,
            overlap_saved_us,
            meets_deadline,
            speedup_permille,
        })
    }

    /// Evaluates every strip count in `MIN_STRIPS..=MAX_STRIPS` and returns the
    /// plan with the lowest `pipelined_total_us` (preferring fewer strips on ties).
    pub fn optimal_plan(geometry: FrameGeometry, timing: StripTimingModel) -> Option<StripPlan> {
        let mut best: Option<StripPlan> = None;
        let mut n = MIN_STRIPS;
        while n <= MAX_STRIPS {
            if let Some(candidate) = Self::plan(geometry, timing, n) {
                let replace = match best {
                    None => true,
                    Some(prev) => candidate.pipelined_total_us < prev.pipelined_total_us,
                };
                if replace {
                    best = Some(candidate);
                }
            }
            n += 1;
        }
        best
    }
}

// ============================================================================
// 2. Triple-Buffered Swapchain State Machine
// ============================================================================

/// Number of buffer slots in a triple-buffered swapchain.
pub const SWAPCHAIN_SLOTS: usize = 3;

/// Presentation pacing mode for [`TripleBufferSwapchain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    /// Zero-stall latest-frame mode: replaces any unflipped `Queued` frame when
    /// a newer frame is submitted, preventing producer stalls.
    Mailbox,
    /// Strict vsync-paced mode: paces the producer when a frame is already
    /// `Queued` for the next vblank.
    Fifo,
}

/// Lifecycle state of a single swapchain buffer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Currently scanned out by the display controller. Producer MUST NEVER write here.
    Front,
    /// Completed frame waiting to flip to `Front` on the next vblank.
    Queued,
    /// Exclusively leased to the producer for CPU/GPU/DMA rendering.
    Drawing,
    /// Idle and available for producer acquisition.
    Free,
}

/// Errors returned by [`TripleBufferSwapchain`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainError {
    /// Producer already holds a `Drawing` slot; commit or cancel it first.
    AlreadyDrawing,
    /// In `Fifo` mode, a frame is already `Queued` waiting for vblank.
    PacedWaitForVblank,
    /// Attempted to commit or cancel a slot that is not in `Drawing` state
    /// (including any attempt to write/commit `Front`).
    InvalidSlotState,
    /// Slot index is out of range (`>= 3`).
    InvalidSlotIndex,
}

/// Lease handle returned when the producer acquires a `Drawing` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferLease {
    pub slot: u8,
    pub frame_seq: u64,
}

/// Result of a vblank flip event on [`TripleBufferSwapchain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipEvent {
    pub flipped: bool,
    pub new_front_slot: u8,
    pub presented_seq: u64,
}

/// Tear-free 3-slot swapchain state machine (`Front | Queued | Drawing | Free`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripleBufferSwapchain {
    mode: PresentMode,
    slots: [SlotState; SWAPCHAIN_SLOTS],
    slot_seq: [u64; SWAPCHAIN_SLOTS],
    front_slot: u8,
    next_seq: u64,
    flips: u64,
    dropped_frames: u64,
    vblanks_without_frame: u64,
}

impl TripleBufferSwapchain {
    /// Initializes a triple-buffered swapchain with slot 0 as `Front` and
    /// slots 1 and 2 as `Free`.
    #[inline]
    pub const fn new(mode: PresentMode) -> Self {
        Self {
            mode,
            slots: [SlotState::Front, SlotState::Free, SlotState::Free],
            slot_seq: [0, 0, 0],
            front_slot: 0,
            next_seq: 1,
            flips: 0,
            dropped_frames: 0,
            vblanks_without_frame: 0,
        }
    }

    /// Returns the active [`PresentMode`].
    #[inline]
    pub const fn mode(&self) -> PresentMode {
        self.mode
    }

    /// Changes the presentation mode (`Mailbox` <-> `Fifo`).
    #[inline]
    pub fn set_mode(&mut self, mode: PresentMode) {
        self.mode = mode;
    }

    /// Index of the slot currently being scanned out (`Front`).
    #[inline]
    pub const fn front_slot(&self) -> u8 {
        self.front_slot
    }

    /// State of a given slot (`0..3`), or `None` if out of range.
    #[inline]
    pub const fn slot_state(&self, slot: u8) -> Option<SlotState> {
        if (slot as usize) < SWAPCHAIN_SLOTS {
            Some(self.slots[slot as usize])
        } else {
            None
        }
    }

    /// Returns the slot currently in `Queued` state, if any.
    #[inline]
    pub const fn queued_slot(&self) -> Option<u8> {
        let mut i = 0;
        while i < SWAPCHAIN_SLOTS {
            if matches!(self.slots[i], SlotState::Queued) {
                return Some(i as u8);
            }
            i += 1;
        }
        None
    }

    /// Returns the slot currently in `Drawing` state, if any.
    #[inline]
    pub const fn drawing_slot(&self) -> Option<u8> {
        let mut i = 0;
        while i < SWAPCHAIN_SLOTS {
            if matches!(self.slots[i], SlotState::Drawing) {
                return Some(i as u8);
            }
            i += 1;
        }
        None
    }

    /// Total completed vblank flips.
    #[inline]
    pub const fn flips(&self) -> u64 {
        self.flips
    }

    /// Total unflipped `Queued` frames superseded in `Mailbox` mode.
    #[inline]
    pub const fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    /// Total vblanks that occurred with no `Queued` frame ready.
    #[inline]
    pub const fn vblanks_without_frame(&self) -> u64 {
        self.vblanks_without_frame
    }

    /// Acquires a non-`Front` slot for producer rendering.
    ///
    /// - In [`PresentMode::Mailbox`], always succeeds as long as no slot is
    ///   already `Drawing` (zero-stall).
    /// - In [`PresentMode::Fifo`], returns `Err(SwapchainError::PacedWaitForVblank)`
    ///   if a frame is already `Queued`.
    pub fn acquire_draw_buffer(&mut self) -> Result<BufferLease, SwapchainError> {
        if self.drawing_slot().is_some() {
            return Err(SwapchainError::AlreadyDrawing);
        }
        if matches!(self.mode, PresentMode::Fifo) && self.queued_slot().is_some() {
            return Err(SwapchainError::PacedWaitForVblank);
        }

        let mut chosen: Option<usize> = None;
        let mut i = 0;
        while i < SWAPCHAIN_SLOTS {
            if matches!(self.slots[i], SlotState::Free) {
                chosen = Some(i);
                break;
            }
            i += 1;
        }
        let idx = match chosen {
            Some(i) => i,
            None => return Err(SwapchainError::PacedWaitForVblank),
        };

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.slots[idx] = SlotState::Drawing;
        self.slot_seq[idx] = seq;

        Ok(BufferLease {
            slot: idx as u8,
            frame_seq: seq,
        })
    }

    /// Submits a finished `Drawing` buffer as the new `Queued` frame.
    ///
    /// In [`PresentMode::Mailbox`], if another slot was already `Queued` and
    /// unflipped, that stale slot is atomically recycled to `Free` and
    /// `dropped_frames` is incremented.
    pub fn submit_draw_buffer(&mut self, slot: u8) -> Result<(), SwapchainError> {
        let idx = slot as usize;
        if idx >= SWAPCHAIN_SLOTS {
            return Err(SwapchainError::InvalidSlotIndex);
        }
        if !matches!(self.slots[idx], SlotState::Drawing) {
            return Err(SwapchainError::InvalidSlotState);
        }

        if let Some(old_q) = self.queued_slot() {
            if matches!(self.mode, PresentMode::Fifo) {
                return Err(SwapchainError::PacedWaitForVblank);
            }
            self.slots[old_q as usize] = SlotState::Free;
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        }

        self.slots[idx] = SlotState::Queued;
        Ok(())
    }

    /// Cancels an in-progress `Drawing` lease, returning the slot to `Free`.
    pub fn cancel_draw_buffer(&mut self, slot: u8) -> Result<(), SwapchainError> {
        let idx = slot as usize;
        if idx >= SWAPCHAIN_SLOTS {
            return Err(SwapchainError::InvalidSlotIndex);
        }
        if !matches!(self.slots[idx], SlotState::Drawing) {
            return Err(SwapchainError::InvalidSlotState);
        }
        self.slots[idx] = SlotState::Free;
        Ok(())
    }

    /// Commits a hardware vblank flip: promotes `Queued -> Front` and recycles
    /// the previous `Front -> Free` without disturbing an active `Drawing` slot.
    pub fn on_vblank(&mut self) -> FlipEvent {
        if let Some(q) = self.queued_slot() {
            let old_front = self.front_slot as usize;
            let new_front = q as usize;
            self.slots[old_front] = SlotState::Free;
            self.slots[new_front] = SlotState::Front;
            self.front_slot = q;
            self.flips = self.flips.saturating_add(1);
            FlipEvent {
                flipped: true,
                new_front_slot: q,
                presented_seq: self.slot_seq[new_front],
            }
        } else {
            self.vblanks_without_frame = self.vblanks_without_frame.saturating_add(1);
            FlipEvent {
                flipped: false,
                new_front_slot: self.front_slot,
                presented_seq: self.slot_seq[self.front_slot as usize],
            }
        }
    }

    /// Verifies the core tear-free swapchain invariants:
    /// - Exactly 1 `Front` slot (matching `front_slot`).
    /// - At most 1 `Queued` slot and at most 1 `Drawing` slot.
    /// - `Front` is never `Drawing` or `Queued`.
    #[inline]
    pub const fn invariants_hold(&self) -> bool {
        let mut fronts = 0u8;
        let mut queueds = 0u8;
        let mut drawings = 0u8;
        let mut i = 0;
        while i < SWAPCHAIN_SLOTS {
            match self.slots[i] {
                SlotState::Front => {
                    if i != self.front_slot as usize {
                        return false;
                    }
                    fronts += 1;
                }
                SlotState::Queued => queueds += 1,
                SlotState::Drawing => drawings += 1,
                SlotState::Free => {}
            }
            i += 1;
        }
        fronts == 1 && queueds <= 1 && drawings <= 1
    }
}

// ============================================================================
// 3. Direct-Scanout Eligibility Gate
// ============================================================================

/// Candidate full-screen surface evaluated for 0-copy direct scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidateSurface {
    /// SexOS display surface identifier (`sexdisplay::surface_lifecycle::Surface::surface_id`).
    pub surface_id: u64,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// True when the surface is 100% opaque (no alpha blending required).
    pub opaque: bool,
    /// True when the buffer pixel format and tiling are directly scanout-compatible.
    pub scanout_compatible_format: bool,
    /// True when no rotation/scaling mismatch requires compositor resampling.
    pub transform_identity: bool,
}

/// Snapshot of compositor scene state used to gate direct scanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneScanoutState {
    pub output_width: u32,
    pub output_height: u32,
    pub visible_window_count: u32,
    pub top_surface: Option<CandidateSurface>,
    /// True when the hardware cursor plane is handling the pointer (does NOT block scanout).
    pub hardware_cursor_plane: bool,
    /// True when a software-composited cursor must be drawn over the frame.
    pub software_cursor_active: bool,
    /// True when SexOS SilkBar is visible over the output.
    pub silkbar_visible: bool,
    /// True when a Ruffle popup/menu overlay is open.
    pub ruffle_popup_active: bool,
    /// True when a notification toast or OSD overlay is visible.
    pub toast_visible: bool,
    /// True when a liquid-glass / frost blur pass is active.
    pub glass_blur_active: bool,
    /// True when window/workspace animations are actively running.
    pub active_animations: bool,
    /// True when screen capture requires a composited framebuffer.
    pub screen_capture_active: bool,
}

/// Reason why direct scanout was bypassed in favor of compositing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    InvalidOutput,
    NoCandidateSurface,
    MultipleWindows,
    NotOpaque,
    NotFullscreen,
    IncompatibleFormat,
    NonIdentityTransform,
    SilkBarVisible,
    RufflePopupActive,
    ToastVisible,
    GlassBlurActive,
    ActiveAnimations,
    SoftwareCursorActive,
    ScreenCaptureActive,
    AwaitingStability,
}

/// Resulting scanout path chosen by [`DirectScanoutGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanoutMode {
    /// Zero-copy hardware scanout directly from `surface_id`.
    DirectScanout(u64),
    /// Standard compositor render pass with the reason direct scanout is inactive.
    Composited(FallbackReason),
}

/// Evaluates [`SceneScanoutState`] to promote eligible full-screen surfaces to
/// 0-copy direct scanout and immediately fall back on any overlay or effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectScanoutGate {
    /// Consecutive eligible frames required before promoting (`0` = immediate).
    promote_stability_frames: u32,
    stable_surface_id: Option<u64>,
    stable_streak: u32,
    current_mode: ScanoutMode,
    promotions: u64,
    fallbacks: u64,
}

impl DirectScanoutGate {
    /// Creates a new gate with `promote_stability_frames` promotion hysteresis.
    /// Fallback to [`ScanoutMode::Composited`] is always immediate (0-frame delay).
    #[inline]
    pub const fn new(promote_stability_frames: u32) -> Self {
        Self {
            promote_stability_frames,
            stable_surface_id: None,
            stable_streak: 0,
            current_mode: ScanoutMode::Composited(FallbackReason::NoCandidateSurface),
            promotions: 0,
            fallbacks: 0,
        }
    }

    /// Creates a gate with immediate promotion and immediate fallback.
    #[inline]
    pub const fn immediate() -> Self {
        Self::new(0)
    }

    /// Current scanout mode.
    #[inline]
    pub const fn current_mode(&self) -> ScanoutMode {
        self.current_mode
    }

    /// Number of transitions from `Composited` into `DirectScanout`.
    #[inline]
    pub const fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Number of immediate transitions from `DirectScanout` back to `Composited`.
    #[inline]
    pub const fn fallbacks(&self) -> u64 {
        self.fallbacks
    }

    /// Pure eligibility check without mutating hysteresis state.
    pub const fn check_eligibility(state: &SceneScanoutState) -> Result<u64, FallbackReason> {
        if state.output_width == 0 || state.output_height == 0 {
            return Err(FallbackReason::InvalidOutput);
        }
        if state.silkbar_visible {
            return Err(FallbackReason::SilkBarVisible);
        }
        if state.ruffle_popup_active {
            return Err(FallbackReason::RufflePopupActive);
        }
        if state.toast_visible {
            return Err(FallbackReason::ToastVisible);
        }
        if state.glass_blur_active {
            return Err(FallbackReason::GlassBlurActive);
        }
        if state.active_animations {
            return Err(FallbackReason::ActiveAnimations);
        }
        if state.software_cursor_active && !state.hardware_cursor_plane {
            return Err(FallbackReason::SoftwareCursorActive);
        }
        if state.screen_capture_active {
            return Err(FallbackReason::ScreenCaptureActive);
        }
        if state.visible_window_count != 1 {
            return if state.visible_window_count == 0 {
                Err(FallbackReason::NoCandidateSurface)
            } else {
                Err(FallbackReason::MultipleWindows)
            };
        }
        let surface = match state.top_surface {
            Some(s) => s,
            None => return Err(FallbackReason::NoCandidateSurface),
        };
        if !surface.opaque {
            return Err(FallbackReason::NotOpaque);
        }
        if !surface.scanout_compatible_format {
            return Err(FallbackReason::IncompatibleFormat);
        }
        if !surface.transform_identity {
            return Err(FallbackReason::NonIdentityTransform);
        }
        if surface.x != 0
            || surface.y != 0
            || surface.width != state.output_width
            || surface.height != state.output_height
        {
            return Err(FallbackReason::NotFullscreen);
        }
        Ok(surface.surface_id)
    }

    /// Evaluates one frame's scene state and updates the active [`ScanoutMode`].
    pub fn evaluate(&mut self, state: &SceneScanoutState) -> ScanoutMode {
        let was_direct = matches!(self.current_mode, ScanoutMode::DirectScanout(_));
        match Self::check_eligibility(state) {
            Ok(surface_id) => {
                if self.stable_surface_id == Some(surface_id) {
                    self.stable_streak = self.stable_streak.saturating_add(1);
                } else {
                    self.stable_surface_id = Some(surface_id);
                    self.stable_streak = 1;
                }
                let required = self.promote_stability_frames.saturating_add(1);
                if self.stable_streak >= required {
                    if !was_direct {
                        self.promotions = self.promotions.saturating_add(1);
                    }
                    self.current_mode = ScanoutMode::DirectScanout(surface_id);
                } else {
                    if was_direct {
                        self.fallbacks = self.fallbacks.saturating_add(1);
                    }
                    self.current_mode = ScanoutMode::Composited(FallbackReason::AwaitingStability);
                }
            }
            Err(reason) => {
                self.stable_surface_id = None;
                self.stable_streak = 0;
                if was_direct {
                    self.fallbacks = self.fallbacks.saturating_add(1);
                }
                self.current_mode = ScanoutMode::Composited(reason);
            }
        }
        self.current_mode
    }
}

// ============================================================================
// 4. Vblank Late-Latching Scheduler (60 / 120 / 165 / 240 / 360 Hz)
// ============================================================================

/// Supported standard high-refresh output presets.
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

    /// Rounded frame period in microseconds (`round(1_000_000 / hz)`).
    #[inline]
    pub const fn period_us(self) -> u64 {
        period_us_for_hz(self.hz())
    }
}

/// Computes the rounded frame period in microseconds for a refresh rate in Hz.
/// Returns `0` if `hz == 0`.
#[inline]
pub const fn period_us_for_hz(hz: u32) -> u64 {
    if hz == 0 {
        return 0;
    }
    let h = hz as u64;
    (1_000_000u64 + h / 2) / h
}

/// Configuration for [`VblankLateLatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LateLatchConfig {
    /// Output refresh rate in Hz (e.g. 60, 120, 165, 240, 360).
    pub refresh_hz: u32,
    /// Minimum adaptive safety margin before vblank (microseconds).
    pub min_margin_us: u64,
    /// Maximum adaptive safety margin before vblank (microseconds).
    pub max_margin_us: u64,
    /// Safety margin increase applied immediately after a missed vblank (microseconds).
    pub miss_bump_us: u64,
    /// Safety margin decrease applied after `decay_streak` consecutive on-time frames.
    pub decay_step_us: u64,
    /// Consecutive on-time frames required before tightening the safety margin.
    pub decay_streak: u32,
}

impl LateLatchConfig {
    /// Builds a sensible default configuration for any standard refresh rate.
    #[inline]
    pub const fn for_preset(preset: RefreshPreset) -> Self {
        let period = preset.period_us();
        // Keep safety margins proportional to the refresh budget.
        let min_margin_us = period / 16; // ~173 us at 360 Hz, ~1041 us at 60 Hz
        let max_margin_us = period / 3; // ~926 us at 360 Hz, ~5555 us at 60 Hz
        let miss_bump_us = period / 12; // ~231 us at 360 Hz
        let decay_step_us = if period / 64 > 0 { period / 64 } else { 1 };
        Self {
            refresh_hz: preset.hz(),
            min_margin_us,
            max_margin_us,
            miss_bump_us,
            decay_step_us,
            decay_streak: 8,
        }
    }
}

/// Computed late-latch schedule for the upcoming vblank interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatchSchedule {
    /// Target vblank presentation timestamp in microseconds.
    pub target_vblank_us: u64,
    /// Optimal timestamp to sample input so it lands on `target_vblank_us`.
    pub input_sample_us: u64,
    /// Latest safe timestamp to submit the completed frame to the display engine.
    pub frame_submit_deadline_us: u64,
    /// Current estimated render + submit time in microseconds.
    pub estimated_render_us: u64,
    /// Current adaptive safety margin in microseconds.
    pub safety_margin_us: u64,
    /// Expected input-to-photon latency (`target_vblank_us - input_sample_us`).
    pub expected_input_to_photon_us: u64,
    /// True when `estimated_render_us + safety_margin_us <= period_us` (1-frame latency).
    pub fits_single_frame: bool,
}

/// Adaptive vblank late-latching scheduler targeting 1-frame input-to-photon latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VblankLateLatch {
    config: LateLatchConfig,
    period_us: u64,
    estimated_render_us: u64,
    safety_margin_us: u64,
    consecutive_hits: u32,
    missed_deadlines: u64,
    samples_recorded: u64,
}

impl VblankLateLatch {
    /// Creates a new late-latching scheduler. Returns `None` if `refresh_hz == 0`.
    #[inline]
    pub const fn new(config: LateLatchConfig, initial_render_us: u64) -> Option<Self> {
        if config.refresh_hz == 0 {
            return None;
        }
        let period_us = period_us_for_hz(config.refresh_hz);
        let min_m = if config.min_margin_us > period_us {
            period_us
        } else {
            config.min_margin_us
        };
        let max_m = if config.max_margin_us < min_m {
            min_m
        } else if config.max_margin_us > period_us {
            period_us
        } else {
            config.max_margin_us
        };
        let mut cfg = config;
        cfg.min_margin_us = min_m;
        cfg.max_margin_us = max_m;
        Some(Self {
            config: cfg,
            period_us,
            estimated_render_us: initial_render_us,
            safety_margin_us: min_m,
            consecutive_hits: 0,
            missed_deadlines: 0,
            samples_recorded: 0,
        })
    }

    /// Convenience constructor for a [`RefreshPreset`].
    #[inline]
    pub const fn for_preset(preset: RefreshPreset, initial_render_us: u64) -> Self {
        let cfg = LateLatchConfig::for_preset(preset);
        let period_us = preset.period_us();
        Self {
            config: cfg,
            period_us,
            estimated_render_us: initial_render_us,
            safety_margin_us: cfg.min_margin_us,
            consecutive_hits: 0,
            missed_deadlines: 0,
            samples_recorded: 0,
        }
    }

    /// Frame period in microseconds.
    #[inline]
    pub const fn period_us(&self) -> u64 {
        self.period_us
    }

    /// Current EWMA render duration estimate in microseconds.
    #[inline]
    pub const fn estimated_render_us(&self) -> u64 {
        self.estimated_render_us
    }

    /// Current adaptive safety margin in microseconds.
    #[inline]
    pub const fn safety_margin_us(&self) -> u64 {
        self.safety_margin_us
    }

    /// Total missed vblank deadlines observed.
    #[inline]
    pub const fn missed_deadlines(&self) -> u64 {
        self.missed_deadlines
    }

    /// Computes the optimal input-sample and frame-submit schedule for the
    /// vblank immediately following `last_vblank_us`.
    #[inline]
    pub const fn schedule_next(&self, last_vblank_us: u64) -> LatchSchedule {
        let target_vblank_us = last_vblank_us.saturating_add(self.period_us);
        let required_lead = self.estimated_render_us.saturating_add(self.safety_margin_us);
        let fits_single_frame = required_lead <= self.period_us;

        // Clamp lead to the current frame interval so input_sample_us never
        // precedes last_vblank_us when aiming for the next vblank.
        let clamped_lead = if required_lead > self.period_us {
            self.period_us
        } else {
            required_lead
        };

        let input_sample_us = target_vblank_us.saturating_sub(clamped_lead);
        let frame_submit_deadline_us = target_vblank_us.saturating_sub(self.safety_margin_us);
        let expected_input_to_photon_us = target_vblank_us.saturating_sub(input_sample_us);

        LatchSchedule {
            target_vblank_us,
            input_sample_us,
            frame_submit_deadline_us,
            estimated_render_us: self.estimated_render_us,
            safety_margin_us: self.safety_margin_us,
            expected_input_to_photon_us,
            fits_single_frame,
        }
    }

    /// Records a completed frame's render duration and whether it missed vblank,
    /// updating the integer EWMA estimate and adaptive safety margin.
    pub fn record_frame(&mut self, actual_render_us: u64, missed_vblank: bool) {
        if self.samples_recorded == 0 {
            self.estimated_render_us = actual_render_us;
        } else {
            // Pure-integer 0.25 EWMA: (3 * est + actual + 2) / 4 using u128 to prevent overflow.
            let weighted = (self.estimated_render_us as u128)
                .saturating_mul(3)
                .saturating_add(actual_render_us as u128)
                .saturating_add(2);
            let next = weighted / 4;
            self.estimated_render_us = if next > u64::MAX as u128 {
                u64::MAX
            } else {
                next as u64
            };
        }
        self.samples_recorded = self.samples_recorded.saturating_add(1);

        if missed_vblank {
            self.missed_deadlines = self.missed_deadlines.saturating_add(1);
            self.consecutive_hits = 0;
            let bumped = self.safety_margin_us.saturating_add(self.config.miss_bump_us);
            self.safety_margin_us = if bumped > self.config.max_margin_us {
                self.config.max_margin_us
            } else {
                bumped
            };
        } else {
            self.consecutive_hits = self.consecutive_hits.saturating_add(1);
            if self.config.decay_streak > 0 && self.consecutive_hits >= self.config.decay_streak {
                self.consecutive_hits = 0;
                let reduced = self.safety_margin_us.saturating_sub(self.config.decay_step_us);
                self.safety_margin_us = if reduced < self.config.min_margin_us {
                    self.config.min_margin_us
                } else {
                    reduced
                };
            }
        }
    }
}

// ============================================================================
// Unit Tests (18 tests covering all subsystems and overflow/edge cases)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn fullscreen_4k_scene(surface_id: u64) -> SceneScanoutState {
        SceneScanoutState {
            output_width: 3840,
            output_height: 2160,
            visible_window_count: 1,
            top_surface: Some(CandidateSurface {
                surface_id,
                x: 0,
                y: 0,
                width: 3840,
                height: 2160,
                opaque: true,
                scanout_compatible_format: true,
                transform_identity: true,
            }),
            hardware_cursor_plane: true,
            software_cursor_active: false,
            silkbar_visible: false,
            ruffle_popup_active: false,
            toast_visible: false,
            glass_blur_active: false,
            active_animations: false,
            screen_capture_active: false,
        }
    }

    #[test]
    fn strip_pipeline_4k60_beats_deadline_vs_27ms_sequential() {
        let geom = FrameGeometry::uhd_4k();
        // Sequential x17 bottleneck: 15,200 us upload + 11,800 us flip = 27,000 us (~37 fps / ~25 fps worst-case).
        let timing = StripTimingModel {
            full_frame_upload_us: 15_200,
            full_frame_flip_us: 11_800,
            per_strip_overhead_us: 15,
            target_deadline_us: DEADLINE_4K60_US,
        };
        assert_eq!(timing.sequential_total_us(), 27_000);

        let plan = StripPipelinePlanner::plan(geom, timing, 12).expect("valid 12-strip 4K plan");
        assert_eq!(plan.strip_count(), 12);
        assert_eq!(plan.sequential_total_us, 27_000);
        assert!(
            plan.pipelined_total_us < DEADLINE_4K60_US,
            "expected < {} us, got {} us",
            DEADLINE_4K60_US,
            plan.pipelined_total_us
        );
        assert!(plan.meets_deadline);
        assert!(plan.overlap_saved_us > 10_000);
        assert!(plan.speedup_permille > 1600);
        assert!(plan.is_cache_aligned(DEFAULT_CACHE_LINE_BYTES));

        // Verify strips partition 0..2160 contiguously with no gaps or overlaps.
        let mut expected_row = 0u32;
        for s in plan.strips() {
            assert_eq!(s.rows.first, expected_row);
            assert!(s.row_count() > 0);
            expected_row = s.rows.end;
        }
        assert_eq!(expected_row, 2160);
    }

    #[test]
    fn strip_pipeline_1080p120_meets_8333us_deadline() {
        let geom = FrameGeometry::fhd_1080p();
        // 1080p sequential: 6,800 us upload + 4,400 us flip = 11,200 us (> 8,333 us).
        let timing = StripTimingModel {
            full_frame_upload_us: 6_800,
            full_frame_flip_us: 4_400,
            per_strip_overhead_us: 12,
            target_deadline_us: DEADLINE_1080P120_US,
        };
        let plan = StripPipelinePlanner::optimal_plan(geom, timing).expect("optimal 1080p plan");
        assert_eq!(plan.sequential_total_us, 11_200);
        assert!(
            plan.pipelined_total_us < DEADLINE_1080P120_US,
            "expected < {} us, got {} us",
            DEADLINE_1080P120_US,
            plan.pipelined_total_us
        );
        assert!(plan.meets_deadline);
        assert!(plan.is_cache_aligned(DEFAULT_CACHE_LINE_BYTES));
    }

    #[test]
    fn strip_pipeline_overlap_and_cache_alignment_on_odd_width() {
        // Odd width (1366 px * 4 B = 5464 B) must pad stride to 64 B (5504 B).
        let geom = FrameGeometry::new(1366, 768, 4, 64).expect("valid odd geometry");
        assert_eq!(geom.stride_bytes, 5504);
        assert_eq!(geom.stride_bytes % 64, 0);

        let timing = StripTimingModel {
            full_frame_upload_us: 4_000,
            full_frame_flip_us: 3_000,
            per_strip_overhead_us: 10,
            target_deadline_us: DEADLINE_1080P120_US,
        };
        let plan = StripPipelinePlanner::plan(geom, timing, 8).expect("8-strip plan");
        assert!(plan.is_cache_aligned(64));

        // Verify strip k+1 DMA starts BEFORE strip k scanout finishes (true overlap).
        let strips = plan.strips();
        assert!(strips[1].dma_start_us < strips[0].scanout_end_us);
    }

    #[test]
    fn strip_pipeline_rejects_invalid_strip_counts_and_tiny_heights() {
        let geom = FrameGeometry::fhd_1080p();
        let timing = StripTimingModel {
            full_frame_upload_us: 4_000,
            full_frame_flip_us: 2_000,
            per_strip_overhead_us: 10,
            target_deadline_us: DEADLINE_1080P120_US,
        };
        assert!(StripPipelinePlanner::plan(geom, timing, 1).is_none());
        assert!(StripPipelinePlanner::plan(geom, timing, 17).is_none());

        let tiny = FrameGeometry::new(64, 3, 4, 64).unwrap();
        assert!(StripPipelinePlanner::plan(tiny, timing, 4).is_none());
        assert!(StripPipelinePlanner::plan(tiny, timing, 3).is_some());
    }

    #[test]
    fn strip_pipeline_partial_damage_rows_scales_duration() {
        let geom = FrameGeometry::uhd_4k();
        let timing = StripTimingModel {
            full_frame_upload_us: 16_000,
            full_frame_flip_us: 11_000,
            per_strip_overhead_us: 10,
            target_deadline_us: DEADLINE_4K60_US,
        };
        // Only bottom 540 rows (quarter screen) damaged.
        let plan = StripPipelinePlanner::plan_rows(geom, RowRange::new(1620, 2160), timing, 4)
            .expect("quarter-screen damage plan");
        assert_eq!(plan.strips()[0].rows.first, 1620);
        assert_eq!(plan.strips()[3].rows.end, 2160);
        assert!(plan.pipelined_total_us < 5_000);
        assert!(plan.meets_deadline);
    }

    #[test]
    fn triple_buffer_mailbox_never_stalls_and_never_writes_front() {
        let mut sc = TripleBufferSwapchain::new(PresentMode::Mailbox);
        assert!(sc.invariants_hold());
        assert_eq!(sc.front_slot(), 0);

        // Producer submits 5 frames before a single vblank arrives.
        let mut last_seq = 0;
        for _ in 0..5 {
            let lease = sc.acquire_draw_buffer().expect("mailbox never stalls");
            assert_ne!(lease.slot, sc.front_slot(), "tear-free: must never write Front");
            assert!(sc.invariants_hold());
            sc.submit_draw_buffer(lease.slot).expect("submit succeeds");
            assert!(sc.invariants_hold());
            last_seq = lease.frame_seq;
        }
        assert_eq!(sc.dropped_frames(), 4);
        assert_eq!(sc.front_slot(), 0);

        // Vblank flips the latest queued frame (seq 5) to Front.
        let flip = sc.on_vblank();
        assert!(flip.flipped);
        assert_eq!(flip.presented_seq, last_seq);
        assert_ne!(flip.new_front_slot, 0);
        assert_eq!(sc.flips(), 1);
        assert!(sc.invariants_hold());
    }

    #[test]
    fn triple_buffer_fifo_paces_producer_until_vblank() {
        let mut sc = TripleBufferSwapchain::new(PresentMode::Fifo);
        let l1 = sc.acquire_draw_buffer().expect("first acquire");
        assert_ne!(l1.slot, sc.front_slot());
        sc.submit_draw_buffer(l1.slot).expect("first submit");

        // Second acquire before vblank must pace (return PacedWaitForVblank).
        assert_eq!(sc.acquire_draw_buffer(), Err(SwapchainError::PacedWaitForVblank));
        assert_eq!(sc.dropped_frames(), 0);

        // Vblank frees old Front and promotes Queued -> Front.
        let flip = sc.on_vblank();
        assert!(flip.flipped);
        assert_eq!(flip.new_front_slot, l1.slot);
        assert!(sc.invariants_hold());

        // Now producer can acquire again, and never gets the new Front.
        let l2 = sc.acquire_draw_buffer().expect("acquire after vblank");
        assert_ne!(l2.slot, sc.front_slot());
        assert!(sc.invariants_hold());
    }

    #[test]
    fn triple_buffer_vblank_while_drawing_preserves_active_draw() {
        let mut sc = TripleBufferSwapchain::new(PresentMode::Mailbox);
        let l1 = sc.acquire_draw_buffer().unwrap();
        sc.submit_draw_buffer(l1.slot).unwrap();

        // Start drawing frame 2 into the 3rd slot while frame 1 is still Queued.
        let l2 = sc.acquire_draw_buffer().unwrap();
        assert_ne!(l2.slot, sc.front_slot());
        assert_ne!(l2.slot, l1.slot);

        // Vblank arrives mid-draw: frame 1 flips to Front, frame 2 stays Drawing.
        let flip = sc.on_vblank();
        assert!(flip.flipped);
        assert_eq!(flip.new_front_slot, l1.slot);
        assert_eq!(sc.slot_state(l2.slot), Some(SlotState::Drawing));
        assert!(sc.invariants_hold());

        // Submitting frame 2 queues it without any drop.
        sc.submit_draw_buffer(l2.slot).unwrap();
        assert_eq!(sc.dropped_frames(), 0);
        assert_eq!(sc.queued_slot(), Some(l2.slot));
        assert!(sc.invariants_hold());
    }

    #[test]
    fn triple_buffer_rejects_front_submit_and_supports_cancel() {
        let mut sc = TripleBufferSwapchain::new(PresentMode::Mailbox);
        // Submitting Front or out-of-range slot must fail.
        assert_eq!(sc.submit_draw_buffer(0), Err(SwapchainError::InvalidSlotState));
        assert_eq!(sc.submit_draw_buffer(3), Err(SwapchainError::InvalidSlotIndex));

        let l = sc.acquire_draw_buffer().unwrap();
        assert_eq!(sc.acquire_draw_buffer(), Err(SwapchainError::AlreadyDrawing));
        sc.cancel_draw_buffer(l.slot).unwrap();
        assert_eq!(sc.slot_state(l.slot), Some(SlotState::Free));

        // Vblank with nothing queued counts as vblanks_without_frame.
        let flip = sc.on_vblank();
        assert!(!flip.flipped);
        assert_eq!(sc.vblanks_without_frame(), 1);
        assert!(sc.invariants_hold());
    }

    #[test]
    fn direct_scanout_promotes_single_opaque_fullscreen_window() {
        let mut gate = DirectScanoutGate::immediate();
        let scene = fullscreen_4k_scene(42);
        assert_eq!(gate.evaluate(&scene), ScanoutMode::DirectScanout(42));
        assert_eq!(gate.promotions(), 1);
        assert_eq!(gate.fallbacks(), 0);
    }

    #[test]
    fn direct_scanout_instant_fallback_on_silkbar_ruffle_toast_blur_and_anim() {
        let mut gate = DirectScanoutGate::immediate();
        let base = fullscreen_4k_scene(7);

        let overlays: [(&str, fn(&mut SceneScanoutState), FallbackReason); 5] = [
            ("silkbar", |s| s.silkbar_visible = true, FallbackReason::SilkBarVisible),
            ("ruffle", |s| s.ruffle_popup_active = true, FallbackReason::RufflePopupActive),
            ("toast", |s| s.toast_visible = true, FallbackReason::ToastVisible),
            ("glass_blur", |s| s.glass_blur_active = true, FallbackReason::GlassBlurActive),
            ("animations", |s| s.active_animations = true, FallbackReason::ActiveAnimations),
        ];

        for (name, mutate, expected_reason) in overlays {
            assert_eq!(gate.evaluate(&base), ScanoutMode::DirectScanout(7), "promote before {name}");
            let mut dirty = base;
            mutate(&mut dirty);
            assert_eq!(
                gate.evaluate(&dirty),
                ScanoutMode::Composited(expected_reason),
                "instant fallback on {name}"
            );
        }
        assert_eq!(gate.promotions(), 5);
        assert_eq!(gate.fallbacks(), 5);
    }

    #[test]
    fn direct_scanout_hysteresis_delays_promotion_but_never_delays_fallback() {
        let mut gate = DirectScanoutGate::new(2);
        let scene = fullscreen_4k_scene(99);

        // Needs 3 consecutive eligible frames (2 stability + 1) to promote.
        assert_eq!(
            gate.evaluate(&scene),
            ScanoutMode::Composited(FallbackReason::AwaitingStability)
        );
        assert_eq!(
            gate.evaluate(&scene),
            ScanoutMode::Composited(FallbackReason::AwaitingStability)
        );
        assert_eq!(gate.evaluate(&scene), ScanoutMode::DirectScanout(99));

        // Toast appears -> immediate 0-frame fallback!
        let mut with_toast = scene;
        with_toast.toast_visible = true;
        assert_eq!(
            gate.evaluate(&with_toast),
            ScanoutMode::Composited(FallbackReason::ToastVisible)
        );
        assert_eq!(gate.fallbacks(), 1);
    }

    #[test]
    fn direct_scanout_rejects_translucent_non_fullscreen_multi_window_and_sw_cursor() {
        let base = fullscreen_4k_scene(11);

        let mut translucent = base;
        translucent.top_surface.as_mut().unwrap().opaque = false;
        assert_eq!(
            DirectScanoutGate::check_eligibility(&translucent),
            Err(FallbackReason::NotOpaque)
        );

        let mut windowed = base;
        windowed.top_surface.as_mut().unwrap().width = 1920;
        assert_eq!(
            DirectScanoutGate::check_eligibility(&windowed),
            Err(FallbackReason::NotFullscreen)
        );

        let mut multi = base;
        multi.visible_window_count = 2;
        assert_eq!(
            DirectScanoutGate::check_eligibility(&multi),
            Err(FallbackReason::MultipleWindows)
        );

        let mut sw_cursor = base;
        sw_cursor.hardware_cursor_plane = false;
        sw_cursor.software_cursor_active = true;
        assert_eq!(
            DirectScanoutGate::check_eligibility(&sw_cursor),
            Err(FallbackReason::SoftwareCursorActive)
        );
    }

    #[test]
    fn vblank_late_latch_360hz_achieves_one_frame_input_to_photon() {
        let latch = VblankLateLatch::for_preset(RefreshPreset::Hz360, 1_400);
        assert_eq!(latch.period_us(), BUDGET_360HZ_US);
        assert_eq!(latch.period_us(), 2_778);

        let sched = latch.schedule_next(100_000);
        assert_eq!(sched.target_vblank_us, 102_778);
        assert!(sched.fits_single_frame);
        assert!(sched.input_sample_us > 100_000);
        assert!(sched.frame_submit_deadline_us > sched.input_sample_us);
        assert!(sched.frame_submit_deadline_us < sched.target_vblank_us);
        assert!(
            sched.expected_input_to_photon_us <= BUDGET_360HZ_US,
            "latency {} must fit in 360 Hz budget {}",
            sched.expected_input_to_photon_us,
            BUDGET_360HZ_US
        );
    }

    #[test]
    fn vblank_late_latch_all_refresh_presets_exact_periods() {
        assert_eq!(RefreshPreset::Hz60.period_us(), 16_667);
        assert_eq!(RefreshPreset::Hz120.period_us(), 8_333);
        assert_eq!(RefreshPreset::Hz165.period_us(), 6_061);
        assert_eq!(RefreshPreset::Hz240.period_us(), 4_167);
        assert_eq!(RefreshPreset::Hz360.period_us(), 2_778);
    }

    #[test]
    fn vblank_late_latch_adaptive_margin_bumps_on_miss_and_decays_on_hits() {
        let mut latch = VblankLateLatch::for_preset(RefreshPreset::Hz240, 2_000);
        let initial_margin = latch.safety_margin_us();

        // Miss a vblank -> safety margin must immediately increase.
        latch.record_frame(3_600, true);
        let bumped_margin = latch.safety_margin_us();
        assert!(bumped_margin > initial_margin);
        assert_eq!(latch.missed_deadlines(), 1);

        // 8 consecutive on-time frames -> safety margin tightens back down.
        for _ in 0..8 {
            latch.record_frame(1_800, false);
        }
        assert!(latch.safety_margin_us() < bumped_margin);
        assert!(latch.safety_margin_us() >= initial_margin);
    }

    #[test]
    fn direct_scanout_allows_hardware_cursor_plane() {
        let mut gate = DirectScanoutGate::immediate();
        let mut scene = fullscreen_4k_scene(55);
        scene.hardware_cursor_plane = true;
        scene.software_cursor_active = true;
        // Hardware cursor plane handles the pointer without compositing.
        assert_eq!(gate.evaluate(&scene), ScanoutMode::DirectScanout(55));
    }

    #[test]
    fn zero_overflow_edge_cases_across_all_engines() {
        // 1. FrameGeometry overflow protection.
        assert!(FrameGeometry::new(u32::MAX, 1080, 4, 64).is_none());
        assert!(FrameGeometry::new(0, 1080, 4, 64).is_none());
        assert!(align_up_u32(u32::MAX, 64).is_none());

        // 2. StripPipelinePlanner with u64::MAX timings does not panic or wrap.
        let geom = FrameGeometry::uhd_4k();
        let extreme_timing = StripTimingModel {
            full_frame_upload_us: u64::MAX,
            full_frame_flip_us: u64::MAX,
            per_strip_overhead_us: u64::MAX,
            target_deadline_us: DEADLINE_4K60_US,
        };
        let plan = StripPipelinePlanner::plan(geom, extreme_timing, 4).expect("no overflow panic");
        assert!(!plan.meets_deadline);
        assert_eq!(plan.sequential_total_us, u64::MAX);

        // 3. VblankLateLatch rejects 0 Hz and saturates near u64::MAX timestamps.
        let zero_cfg = LateLatchConfig {
            refresh_hz: 0,
            min_margin_us: 100,
            max_margin_us: 500,
            miss_bump_us: 100,
            decay_step_us: 10,
            decay_streak: 4,
        };
        assert!(VblankLateLatch::new(zero_cfg, 1000).is_none());

        let mut latch = VblankLateLatch::for_preset(RefreshPreset::Hz360, u64::MAX);
        latch.record_frame(u64::MAX, true);
        let sched = latch.schedule_next(u64::MAX - 10);
        assert_eq!(sched.target_vblank_us, u64::MAX);
        assert!(!sched.fits_single_frame);
    }
}
