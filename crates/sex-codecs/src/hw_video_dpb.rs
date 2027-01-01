// SPDX-License-Identifier: GPL-3.0-only
//! Hardware Video Decode/Encode DPB, Bounded-VRAM Surface Ring Pool & 4K60 Frame Pacing.
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external crate dependencies.
//!
//! Implements the M2 L69 hardware video pipeline core for SexOS:
//! - **Bounded-VRAM Hardware Surface Ring Pool** ([`HwSurfacePool`]):
//!   pre-allocates aligned DMA-BUF surfaces (NV12, P010 HDR10, I420, RGBA8) within a strict
//!   VRAM byte budget, tracks split `dpb_ref_count` and `display_ref_count` ownership, enforces
//!   monotonic decode/present [`SyncFence`] timelines before recycling surfaces, provides explicit
//!   exhaustion backpressure ([`HwVideoError::SurfacePoolExhausted`]), and exports validated
//!   [`ZeroCopyVideoFrame`] / [`QupidSxchDescriptor`] descriptors.
//! - **Decoded Picture Buffer (DPB) & B-Frame POC Reordering** ([`DecodedPictureBuffer`]):
//!   manages short-term, long-term, and AV1 8-slot reference frames (`refresh_frame_flags` +
//!   `show_existing_frame`), constructs H.264/HEVC L0/L1 reference lists, reorders out-of-order
//!   B-frames by Picture Order Count (POC), handles IDR flushes, and preserves exact surface
//!   reference-count integrity across eviction and drain.
//! - **4K60 16.67ms Frame Pacing & Drop-Late-Non-Ref Policy** ([`HwVideoPipeline4k60`]):
//!   evaluates incoming packets against [`AvSyncClock`] to drop late non-reference B-frames
//!   pre-decode, decode late reference frames without display (`DecodeReferenceOnly`), track
//!   16.67 ms 4K60 frame-budget overruns, and immediately reclaim surfaces on display drops.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::fmt;

use crate::video_4k60_eme::{
    AvSyncClock, BufferHandle, ColorPrimaries, FrameLayoutError, FramePacingDecision,
    Hdr10Metadata, MediaPipelineError, PixelPlaneLayout, PlaneDescriptor, QupidSxchDescriptor,
    RefreshRate, ZeroCopyVideoFrame, MAX_VIDEO_DIMENSION,
};

/// Target per-frame decode/present budget for 4K60 video (`1_000_000 / 60` rounded up).
pub const FRAME_BUDGET_4K60_US: u64 = 16_667;

/// Maximum DPB picture slots per ITU-T H.264 / H.265 Level 5.1-6.2.
pub const MAX_DPB_FRAMES: usize = 16;

/// Number of reference frame slots in the AV1 specification (AV1 §7.20).
pub const AV1_NUM_REF_FRAMES: usize = 8;

/// Default GPU/VDEC row-stride alignment in bytes (256-byte linear/tiled pitch).
pub const DEFAULT_STRIDE_ALIGNMENT: u32 = 256;

/// Unified error type for hardware surface pool, DPB, and 4K60 pipeline operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HwVideoError {
    /// Invalid surface pool or DPB configuration.
    InvalidConfig(&'static str),
    /// Configured VRAM budget cannot hold even a single aligned surface.
    VramBudgetTooSmall {
        required_per_surface: u64,
        budget: u64,
    },
    /// All surfaces in the ring pool are currently referenced or awaiting fence completion.
    SurfacePoolExhausted,
    /// Surface handle is out of bounds or its generation no longer matches (stale/ABA handle).
    StaleSurfaceHandle,
    /// Attempted to decrement a zero reference count.
    RefCountUnderflow,
    /// Attempted to increment a reference count past `u32::MAX`.
    RefCountOverflow,
    /// Referenced AV1 slot index (`0..8`) is out of range or currently empty.
    InvalidAv1RefSlot(usize),
    /// Referenced surface was not found in the DPB.
    PictureNotInDpb(SurfaceId),
    /// Underlying zero-copy frame layout validation failed.
    FrameLayout(FrameLayoutError),
    /// Underlying A/V pipeline clock error.
    Pipeline(MediaPipelineError),
    /// Checked integer arithmetic overflow.
    ArithmeticOverflow,
}

impl fmt::Display for HwVideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid hw video config: {msg}"),
            Self::VramBudgetTooSmall {
                required_per_surface,
                budget,
            } => write!(
                f,
                "VRAM budget {budget} bytes too small for surface ({required_per_surface} bytes)"
            ),
            Self::SurfacePoolExhausted => write!(f, "hardware surface ring pool exhausted"),
            Self::StaleSurfaceHandle => write!(f, "stale or invalid hardware surface handle"),
            Self::RefCountUnderflow => write!(f, "surface reference count underflow"),
            Self::RefCountOverflow => write!(f, "surface reference count overflow"),
            Self::InvalidAv1RefSlot(idx) => write!(f, "invalid or empty AV1 ref slot {idx}"),
            Self::PictureNotInDpb(id) => write!(f, "surface {} not present in DPB", id.0),
            Self::FrameLayout(e) => write!(f, "zero-copy frame layout error: {e}"),
            Self::Pipeline(e) => write!(f, "media pipeline error: {e}"),
            Self::ArithmeticOverflow => write!(f, "checked arithmetic overflow"),
        }
    }
}

impl core::error::Error for HwVideoError {}

impl From<FrameLayoutError> for HwVideoError {
    fn from(e: FrameLayoutError) -> Self {
        Self::FrameLayout(e)
    }
}

impl From<MediaPipelineError> for HwVideoError {
    fn from(e: MediaPipelineError) -> Self {
        Self::Pipeline(e)
    }
}

// ============================================================================
// 1. Hardware Surface Ring Pool (Bounded VRAM + Zero-Copy Fence Handoff)
// ============================================================================

/// Zero-based index of a surface slot in [`HwSurfacePool`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SurfaceId(pub u32);

/// Generation-tagged handle preventing stale/ABA reuse of a recycled surface slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SurfaceHandle {
    /// Slot index in [`HwSurfacePool`].
    pub id: SurfaceId,
    /// Monotonic slot generation incremented on every acquisition.
    pub generation: u64,
}

/// Monotonic hardware timeline fence value (`0` = already signalled / no wait).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SyncFence(pub u64);

/// Intended hardware engine usage for an acquired surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceUsage {
    /// Surface is target of hardware video decode engine (NVDEC / VCN / VAAPI).
    Decode,
    /// Surface is input/reconstructed buffer for hardware video encode engine (NVENC / VCE).
    Encode,
}

/// Current lifecycle state of a surface slot in [`HwSurfacePool`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceState {
    /// Unreferenced and fences signalled; ready for immediate acquisition.
    Free,
    /// Currently being written by the hardware decode engine.
    Decoding,
    /// Currently being processed by the hardware encode engine.
    Encoding,
    /// Held by the DPB and/or display compositor.
    InUse,
    /// Unreferenced, but waiting on hardware decode/present fence completion before reuse.
    WaitingOnFence,
}

/// Configuration for [`HwSurfacePool`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfacePoolConfig {
    /// Coded frame width in pixels.
    pub width: u32,
    /// Coded frame height in pixels.
    pub height: u32,
    /// Pixel plane layout (`Nv12`, `P010Hdr10`, `I420`, or `Rgba8`).
    pub layout: PixelPlaneLayout,
    /// Row stride alignment in bytes (must be a non-zero power of two, e.g. `256`).
    pub stride_alignment: u32,
    /// Upper bound on number of ring slots (`1..=64`).
    pub max_surfaces: usize,
    /// Strict total VRAM budget in bytes.
    pub max_vram_bytes: u64,
    /// Starting opaque DMA-BUF handle token assigned to slot 0.
    pub base_dmabuf_handle: u64,
    /// DRM format modifier (`0` = linear).
    pub drm_modifier: u64,
}

impl SurfacePoolConfig {
    /// Standard 4K60 NV12 (8-bit SDR) pool preset with a 256 MiB VRAM ceiling.
    pub const fn preset_4k60_nv12(max_surfaces: usize, max_vram_bytes: u64) -> Self {
        Self {
            width: 3840,
            height: 2160,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: DEFAULT_STRIDE_ALIGNMENT,
            max_surfaces,
            max_vram_bytes,
            base_dmabuf_handle: 0x1000,
            drm_modifier: 0,
        }
    }

    /// Standard 4K60 P010 (10-bit HDR10) pool preset with a configurable VRAM ceiling.
    pub const fn preset_4k60_p010_hdr10(max_surfaces: usize, max_vram_bytes: u64) -> Self {
        Self {
            width: 3840,
            height: 2160,
            layout: PixelPlaneLayout::P010Hdr10,
            stride_alignment: DEFAULT_STRIDE_ALIGNMENT,
            max_surfaces,
            max_vram_bytes,
            base_dmabuf_handle: 0x2000,
            drm_modifier: 0,
        }
    }
}

/// Computes aligned row stride (`round_up(min_row_bytes, alignment)`).
fn align_up_u32(value: u32, alignment: u32) -> Result<u32, HwVideoError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(HwVideoError::InvalidConfig(
            "stride_alignment must be a power of two",
        ));
    }
    let mask = alignment - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(HwVideoError::ArithmeticOverflow)
}

/// Computes non-overlapping aligned [`PlaneDescriptor`]s and total byte size for a surface.
pub fn compute_surface_planes(
    width: u32,
    height: u32,
    layout: PixelPlaneLayout,
    stride_alignment: u32,
) -> Result<([Option<PlaneDescriptor>; 3], usize, u64), HwVideoError> {
    if width == 0 || height == 0 || width > MAX_VIDEO_DIMENSION || height > MAX_VIDEO_DIMENSION {
        return Err(HwVideoError::FrameLayout(
            FrameLayoutError::InvalidDimensions { width, height },
        ));
    }
    if layout.is_subsampled_420() && ((width & 1) != 0 || (height & 1) != 0) {
        return Err(HwVideoError::FrameLayout(
            FrameLayoutError::OddDimensionFor420 { width, height },
        ));
    }

    let raw_planes: [(u32, u32); 3];
    let count: usize;
    match layout {
        PixelPlaneLayout::Rgba8 => {
            let row = width.checked_mul(4).ok_or(HwVideoError::ArithmeticOverflow)?;
            raw_planes = [(row, height), (0, 0), (0, 0)];
            count = 1;
        }
        PixelPlaneLayout::Nv12 => {
            raw_planes = [(width, height), (width, height / 2), (0, 0)];
            count = 2;
        }
        PixelPlaneLayout::P010Hdr10 => {
            let row = width.checked_mul(2).ok_or(HwVideoError::ArithmeticOverflow)?;
            raw_planes = [(row, height), (row, height / 2), (0, 0)];
            count = 2;
        }
        PixelPlaneLayout::I420 => {
            raw_planes = [
                (width, height),
                (width / 2, height / 2),
                (width / 2, height / 2),
            ];
            count = 3;
        }
    }

    let mut out = [None; 3];
    let mut offset: u64 = 0;
    for i in 0..count {
        let (min_row, lines) = raw_planes[i];
        let stride = align_up_u32(min_row, stride_alignment)?;
        let plane = PlaneDescriptor {
            offset_bytes: offset,
            stride_bytes: stride,
            height_lines: lines,
        };
        offset = plane
            .end_offset()
            .ok_or(HwVideoError::ArithmeticOverflow)?;
        out[i] = Some(plane);
    }

    Ok((out, count, offset))
}

#[derive(Clone, Debug)]
struct SurfaceSlot {
    id: SurfaceId,
    generation: u64,
    dmabuf_handle: u64,
    in_flight_decode: bool,
    in_flight_encode: bool,
    dpb_ref_count: u32,
    display_ref_count: u32,
    decode_fence: SyncFence,
    present_fence: SyncFence,
}

/// Snapshot of a single surface slot's ownership and fence state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfaceSlotInfo {
    pub id: SurfaceId,
    pub generation: u64,
    pub dmabuf_handle: u64,
    pub state: SurfaceState,
    pub dpb_ref_count: u32,
    pub display_ref_count: u32,
    pub decode_fence: SyncFence,
    pub present_fence: SyncFence,
}

/// Bounded-VRAM hardware surface ring pool with split DPB/display reference counting
/// and monotonic decode/present timeline fences.
#[derive(Clone, Debug)]
pub struct HwSurfacePool {
    config: SurfacePoolConfig,
    planes: [PlaneDescriptor; 3],
    plane_count: usize,
    bytes_per_surface: u64,
    total_vram_bytes: u64,
    slots: Vec<SurfaceSlot>,
    /// Bit `i` is set iff slot `i` is unreferenced and all hardware fences are signalled.
    free_mask: u64,
    /// Bit `i` is set iff slot `i` is unreferenced but waiting on a decode or present fence.
    waiting_fence_mask: u64,
    total_dpb_refs: u64,
    total_display_refs: u64,
    ring_cursor: usize,
    next_decode_fence: u64,
    next_present_fence: u64,
    completed_decode_fence: u64,
    completed_present_fence: u64,
    acquisitions: u64,
    exhaustion_events: u64,
}

impl HwSurfacePool {
    /// Creates a new bounded-VRAM surface ring pool.
    ///
    /// Allocates `min(config.max_surfaces, config.max_vram_bytes / bytes_per_surface)` slots.
    /// Fails with [`HwVideoError::VramBudgetTooSmall`] if the budget cannot fit even one surface.
    pub fn new(config: SurfacePoolConfig) -> Result<Self, HwVideoError> {
        if config.max_surfaces == 0 || config.max_surfaces > 64 {
            return Err(HwVideoError::InvalidConfig(
                "max_surfaces must be within 1..=64",
            ));
        }
        let (opt_planes, plane_count, bytes_per_surface) = compute_surface_planes(
            config.width,
            config.height,
            config.layout,
            config.stride_alignment,
        )?;
        if bytes_per_surface == 0 {
            return Err(HwVideoError::InvalidConfig("zero surface byte size"));
        }
        let count = (config.max_vram_bytes / bytes_per_surface).min(config.max_surfaces as u64) as usize;
        if count == 0 {
            return Err(HwVideoError::VramBudgetTooSmall {
                required_per_surface: bytes_per_surface,
                budget: config.max_vram_bytes,
            });
        }
        let total_vram_bytes = bytes_per_surface
            .checked_mul(count as u64)
            .ok_or(HwVideoError::ArithmeticOverflow)?;

        let zero_plane = PlaneDescriptor {
            offset_bytes: 0,
            stride_bytes: 0,
            height_lines: 0,
        };
        let planes = [
            opt_planes[0].unwrap_or(zero_plane),
            opt_planes[1].unwrap_or(zero_plane),
            opt_planes[2].unwrap_or(zero_plane),
        ];

        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let dmabuf_handle = config
                .base_dmabuf_handle
                .checked_add(i as u64)
                .ok_or(HwVideoError::ArithmeticOverflow)?;
            slots.push(SurfaceSlot {
                id: SurfaceId(i as u32),
                generation: 0,
                dmabuf_handle,
                in_flight_decode: false,
                in_flight_encode: false,
                dpb_ref_count: 0,
                display_ref_count: 0,
                decode_fence: SyncFence(0),
                present_fence: SyncFence(0),
            });
        }

        let free_mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };

        Ok(Self {
            config,
            planes,
            plane_count,
            bytes_per_surface,
            total_vram_bytes,
            slots,
            free_mask,
            waiting_fence_mask: 0,
            total_dpb_refs: 0,
            total_display_refs: 0,
            ring_cursor: 0,
            next_decode_fence: 1,
            next_present_fence: 1,
            completed_decode_fence: 0,
            completed_present_fence: 0,
            acquisitions: 0,
            exhaustion_events: 0,
        })
    }

    /// Returns the pool configuration.
    #[inline]
    pub const fn config(&self) -> SurfacePoolConfig {
        self.config
    }

    /// Returns the number of allocated surface slots in the ring.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns exact aligned byte size of a single surface.
    #[inline]
    pub const fn bytes_per_surface(&self) -> u64 {
        self.bytes_per_surface
    }

    /// Returns total committed VRAM bytes (`capacity() * bytes_per_surface()`).
    #[inline]
    pub const fn total_vram_bytes(&self) -> u64 {
        self.total_vram_bytes
    }

    /// Returns total successful acquisitions.
    #[inline]
    pub const fn acquisitions(&self) -> u64 {
        self.acquisitions
    }

    /// Returns total pool exhaustion backpressure events.
    #[inline]
    pub const fn exhaustion_events(&self) -> u64 {
        self.exhaustion_events
    }

    /// Returns the highest signalled decode timeline fence.
    #[inline]
    pub const fn completed_decode_fence(&self) -> SyncFence {
        SyncFence(self.completed_decode_fence)
    }

    /// Returns the highest signalled present timeline fence.
    #[inline]
    pub const fn completed_present_fence(&self) -> SyncFence {
        SyncFence(self.completed_present_fence)
    }

    /// Refreshes `free_mask` and `waiting_fence_mask` for a single slot index in O(1).
    #[inline]
    fn refresh_slot_masks(&mut self, idx: usize) {
        let bit = 1u64 << idx;
        let slot = &self.slots[idx];
        let unreferenced = !slot.in_flight_decode
            && !slot.in_flight_encode
            && slot.dpb_ref_count == 0
            && slot.display_ref_count == 0;
        if !unreferenced {
            self.free_mask &= !bit;
            self.waiting_fence_mask &= !bit;
        } else if self.completed_decode_fence >= slot.decode_fence.0
            && self.completed_present_fence >= slot.present_fence.0
        {
            self.free_mask |= bit;
            self.waiting_fence_mask &= !bit;
        } else {
            self.free_mask &= !bit;
            self.waiting_fence_mask |= bit;
        }
    }

    /// Promotes any fence-blocked unreferenced slots whose decode & present fences are now signalled.
    #[inline]
    fn promote_signalled_waiters(&mut self) {
        let mut pending = self.waiting_fence_mask;
        while pending != 0 {
            let idx = pending.trailing_zeros() as usize;
            let bit = 1u64 << idx;
            pending &= pending - 1;
            let slot = &self.slots[idx];
            if self.completed_decode_fence >= slot.decode_fence.0
                && self.completed_present_fence >= slot.present_fence.0
            {
                self.waiting_fence_mask &= !bit;
                self.free_mask |= bit;
            }
        }
    }

    /// Advances the hardware decode completion timeline monotonically.
    pub fn signal_decode_fence(&mut self, fence: SyncFence) {
        if fence.0 > self.completed_decode_fence {
            self.completed_decode_fence = fence.0;
            if self.waiting_fence_mask != 0 {
                self.promote_signalled_waiters();
            }
        }
    }

    /// Advances the display scanout / compositor release timeline monotonically.
    pub fn signal_present_fence(&mut self, fence: SyncFence) {
        if fence.0 > self.completed_present_fence {
            self.completed_present_fence = fence.0;
            if self.waiting_fence_mask != 0 {
                self.promote_signalled_waiters();
            }
        }
    }

    fn slot_state(&self, slot: &SurfaceSlot) -> SurfaceState {
        if slot.in_flight_decode {
            SurfaceState::Decoding
        } else if slot.in_flight_encode {
            SurfaceState::Encoding
        } else if slot.dpb_ref_count > 0 || slot.display_ref_count > 0 {
            SurfaceState::InUse
        } else if self.completed_decode_fence < slot.decode_fence.0
            || self.completed_present_fence < slot.present_fence.0
        {
            SurfaceState::WaitingOnFence
        } else {
            SurfaceState::Free
        }
    }

    /// Returns the number of currently free (immediately acquirable) surfaces in O(1).
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_mask.count_ones() as usize
    }

    /// Returns the number of surfaces currently unavailable (referenced or fence-blocked) in O(1).
    #[inline]
    pub fn busy_count(&self) -> usize {
        self.slots.len().saturating_sub(self.free_count())
    }

    /// Inspects a slot by [`SurfaceId`].
    pub fn inspect_slot(&self, id: SurfaceId) -> Option<SurfaceSlotInfo> {
        let slot = self.slots.get(id.0 as usize)?;
        Some(SurfaceSlotInfo {
            id: slot.id,
            generation: slot.generation,
            dmabuf_handle: slot.dmabuf_handle,
            state: self.slot_state(slot),
            dpb_ref_count: slot.dpb_ref_count,
            display_ref_count: slot.display_ref_count,
            decode_fence: slot.decode_fence,
            present_fence: slot.present_fence,
        })
    }

    #[inline]
    fn slot_index(&self, handle: SurfaceHandle) -> Result<usize, HwVideoError> {
        let idx = handle.id.0 as usize;
        let slot = self.slots.get(idx).ok_or(HwVideoError::StaleSurfaceHandle)?;
        if slot.generation != handle.generation || handle.generation == 0 {
            return Err(HwVideoError::StaleSurfaceHandle);
        }
        Ok(idx)
    }

    /// Pre-validates that `handle` is live and can accept `additional_refs` DPB refs without overflow.
    pub(crate) fn validate_dpb_ref_headroom(
        &self,
        handle: SurfaceHandle,
        additional_refs: u32,
    ) -> Result<(), HwVideoError> {
        let idx = self.slot_index(handle)?;
        self.slots[idx]
            .dpb_ref_count
            .checked_add(additional_refs)
            .ok_or(HwVideoError::RefCountOverflow)?;
        Ok(())
    }

    /// Acquires the next free surface from the ring for [`SurfaceUsage::Decode`] or
    /// [`SurfaceUsage::Encode`] in O(1), returning `(SurfaceHandle, SyncFence)`.
    ///
    /// Returns [`HwVideoError::SurfacePoolExhausted`] if all slots are referenced or still
    /// waiting on unsignalled hardware fences.
    pub fn acquire_surface(
        &mut self,
        usage: SurfaceUsage,
    ) -> Result<(SurfaceHandle, SyncFence), HwVideoError> {
        let free = self.free_mask;
        if free == 0 {
            self.exhaustion_events = self.exhaustion_events.saturating_add(1);
            return Err(HwVideoError::SurfacePoolExhausted);
        }

        // Round-robin selection starting at `ring_cursor`, wrapping to 0 in O(1).
        let hi = free & (!0u64 << self.ring_cursor);
        let idx = if hi != 0 {
            hi.trailing_zeros() as usize
        } else {
            free.trailing_zeros() as usize
        };

        let fence = SyncFence(self.next_decode_fence);
        self.next_decode_fence = self.next_decode_fence.saturating_add(1);

        let bit = 1u64 << idx;
        self.free_mask &= !bit;
        self.waiting_fence_mask &= !bit;

        let slot = &mut self.slots[idx];
        slot.generation = slot.generation.saturating_add(1);
        slot.in_flight_decode = matches!(usage, SurfaceUsage::Decode);
        slot.in_flight_encode = matches!(usage, SurfaceUsage::Encode);
        slot.decode_fence = fence;

        let handle = SurfaceHandle {
            id: slot.id,
            generation: slot.generation,
        };
        let next_cursor = idx + 1;
        self.ring_cursor = if next_cursor == self.slots.len() {
            0
        } else {
            next_cursor
        };
        self.acquisitions = self.acquisitions.saturating_add(1);
        Ok((handle, fence))
    }

    /// Convenience wrapper for [`Self::acquire_surface`] with [`SurfaceUsage::Decode`].
    #[inline]
    pub fn acquire_decode_surface(&mut self) -> Result<(SurfaceHandle, SyncFence), HwVideoError> {
        self.acquire_surface(SurfaceUsage::Decode)
    }

    /// Convenience wrapper for [`Self::acquire_surface`] with [`SurfaceUsage::Encode`].
    #[inline]
    pub fn acquire_encode_surface(&mut self) -> Result<(SurfaceHandle, SyncFence), HwVideoError> {
        self.acquire_surface(SurfaceUsage::Encode)
    }

    /// Clears the in-flight decode/encode flag after submission finishes on the CPU side.
    ///
    /// Note: the surface remains non-reclaimable until its `decode_fence` is also signalled
    /// via [`Self::signal_decode_fence`] and all DPB/display references are released.
    pub fn finish_engine_submission(&mut self, handle: SurfaceHandle) -> Result<(), HwVideoError> {
        let idx = self.slot_index(handle)?;
        self.slots[idx].in_flight_decode = false;
        self.slots[idx].in_flight_encode = false;
        self.refresh_slot_masks(idx);
        Ok(())
    }

    /// Increments the DPB reference count on `handle`.
    pub fn add_dpb_ref(&mut self, handle: SurfaceHandle) -> Result<u32, HwVideoError> {
        let idx = self.slot_index(handle)?;
        let next = self.slots[idx]
            .dpb_ref_count
            .checked_add(1)
            .ok_or(HwVideoError::RefCountOverflow)?;
        self.slots[idx].dpb_ref_count = next;
        self.total_dpb_refs += 1;
        let bit = 1u64 << idx;
        self.free_mask &= !bit;
        self.waiting_fence_mask &= !bit;
        Ok(next)
    }

    /// Decrements the DPB reference count on `handle`.
    pub fn release_dpb_ref(&mut self, handle: SurfaceHandle) -> Result<u32, HwVideoError> {
        let idx = self.slot_index(handle)?;
        let next = self.slots[idx]
            .dpb_ref_count
            .checked_sub(1)
            .ok_or(HwVideoError::RefCountUnderflow)?;
        self.slots[idx].dpb_ref_count = next;
        self.total_dpb_refs -= 1;
        if next == 0 {
            self.refresh_slot_masks(idx);
        }
        Ok(next)
    }

    /// Increments the display/compositor reference count on `handle` and allocates a new
    /// present timeline [`SyncFence`] that must be signalled when scanout completes.
    pub fn add_display_ref(
        &mut self,
        handle: SurfaceHandle,
    ) -> Result<(u32, SyncFence), HwVideoError> {
        let idx = self.slot_index(handle)?;
        let next = self.slots[idx]
            .display_ref_count
            .checked_add(1)
            .ok_or(HwVideoError::RefCountOverflow)?;
        let fence = SyncFence(self.next_present_fence);
        self.next_present_fence = self.next_present_fence.saturating_add(1);
        self.slots[idx].display_ref_count = next;
        self.slots[idx].present_fence = fence;
        self.total_display_refs += 1;
        let bit = 1u64 << idx;
        self.free_mask &= !bit;
        self.waiting_fence_mask &= !bit;
        Ok((next, fence))
    }

    /// Decrements the display/compositor reference count on `handle`.
    pub fn release_display_ref(&mut self, handle: SurfaceHandle) -> Result<u32, HwVideoError> {
        let idx = self.slot_index(handle)?;
        let next = self.slots[idx]
            .display_ref_count
            .checked_sub(1)
            .ok_or(HwVideoError::RefCountUnderflow)?;
        self.slots[idx].display_ref_count = next;
        self.total_display_refs -= 1;
        if next == 0 {
            self.refresh_slot_masks(idx);
        }
        Ok(next)
    }

    /// Releases a display reference and clears its `present_fence` when no display refs remain
    /// (used when a frame is dropped prior to scanout so earlier in-flight scanout fences are
    /// not prematurely signalled).
    pub fn release_display_ref_and_signal(
        &mut self,
        handle: SurfaceHandle,
    ) -> Result<u32, HwVideoError> {
        let idx = self.slot_index(handle)?;
        let remaining = self.slots[idx]
            .display_ref_count
            .checked_sub(1)
            .ok_or(HwVideoError::RefCountUnderflow)?;
        self.slots[idx].display_ref_count = remaining;
        self.total_display_refs -= 1;
        if remaining == 0 {
            self.slots[idx].present_fence = SyncFence(0);
            self.refresh_slot_masks(idx);
        }
        Ok(remaining)
    }

    /// Exports a validated [`ZeroCopyVideoFrame`] pointing directly at the DMA-BUF backing
    /// of `handle` (zero pixel copies, zero heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn export_zero_copy_frame(
        &self,
        handle: SurfaceHandle,
        pts_us: i64,
        dts_us: i64,
        duration_us: u32,
        color_primaries: ColorPrimaries,
        hdr10: Option<Hdr10Metadata>,
    ) -> Result<ZeroCopyVideoFrame, HwVideoError> {
        let idx = self.slot_index(handle)?;
        let slot = &self.slots[idx];
        let frame = ZeroCopyVideoFrame::new(
            self.config.width,
            self.config.height,
            pts_us,
            dts_us,
            duration_us,
            self.config.layout,
            color_primaries,
            hdr10,
            BufferHandle::DmaBuf {
                handle_id: slot.dmabuf_handle,
                modifier: self.config.drm_modifier,
            },
            &self.planes[..self.plane_count],
        )?;
        Ok(frame)
    }

    /// Exports a Qupid `SXCH` 96-byte cinema offload descriptor directly from `handle`.
    #[allow(clippy::too_many_arguments)]
    pub fn export_qupid_sxch(
        &self,
        handle: SurfaceHandle,
        pts_us: i64,
        dts_us: i64,
        duration_us: u32,
        color_primaries: ColorPrimaries,
        hdr10: Option<Hdr10Metadata>,
    ) -> Result<QupidSxchDescriptor, HwVideoError> {
        let frame = self.export_zero_copy_frame(
            handle,
            pts_us,
            dts_us,
            duration_us,
            color_primaries,
            hdr10,
        )?;
        Ok(frame.to_qupid_sxch_descriptor())
    }

    /// Returns total DPB reference counts summed across all slots in O(1).
    #[inline]
    pub fn total_dpb_refs(&self) -> u64 {
        self.total_dpb_refs
    }

    /// Returns total display reference counts summed across all slots in O(1).
    #[inline]
    pub fn total_display_refs(&self) -> u64 {
        self.total_display_refs
    }
}

// ============================================================================
// 2. Decoded Picture Buffer (DPB) & B-Frame POC Reordering (H.264/HEVC/AV1)
// ============================================================================

/// Hardware video codec family managed by [`DecodedPictureBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HwVideoCodec {
    /// ITU-T H.264 / AVC.
    H264,
    /// ITU-T H.265 / HEVC.
    Hevc,
    /// AOMedia Video 1 (AV1, 8-slot reference frame map).
    Av1,
}

/// Picture / slice coding type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PictureSliceType {
    /// Instantaneous Decoder Refresh (clears all prior DPB references).
    Idr,
    /// Intra-coded non-IDR picture.
    I,
    /// Unidirectionally predicted picture.
    P,
    /// Bidirectionally predicted picture (may be reference or non-reference).
    B,
}

/// DPB reference classification for a decoded picture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceKind {
    /// Disposable picture not referenced by any future frame (safe to drop pre-decode if late).
    NonReference,
    /// Short-term reference picture subject to sliding-window eviction.
    ShortTerm,
    /// Long-term reference picture pinned by `long_term_pic_num` until explicitly unmarked or IDR.
    LongTerm(u32),
}

/// Configuration for [`DecodedPictureBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DpbConfig {
    /// Active codec family (`H264`, `Hevc`, or `Av1`).
    pub codec: HwVideoCodec,
    /// Maximum total pictures resident in the DPB (`1..=16`).
    pub max_dpb_frames: usize,
    /// Maximum reference pictures retained simultaneously (`1..=max_dpb_frames`, `<= 8` for AV1).
    pub max_ref_frames: usize,
    /// Maximum B-frame POC reorder latency depth (`0..=max_dpb_frames`).
    pub max_num_reorder_frames: usize,
}

impl DpbConfig {
    /// Standard 4K60 H.264/HEVC High Profile configuration (DPB=8, refs=4, reorder=3).
    pub const fn standard_4k60(codec: HwVideoCodec) -> Self {
        match codec {
            HwVideoCodec::Av1 => Self {
                codec,
                max_dpb_frames: 10,
                max_ref_frames: AV1_NUM_REF_FRAMES,
                max_num_reorder_frames: 2,
            },
            HwVideoCodec::H264 | HwVideoCodec::Hevc => Self {
                codec,
                max_dpb_frames: 8,
                max_ref_frames: 4,
                max_num_reorder_frames: 3,
            },
        }
    }
}

/// Metadata describing a newly decoded picture inserted into [`DecodedPictureBuffer`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodedPictureMeta {
    /// Hardware surface holding the decoded pixels.
    pub surface: SurfaceHandle,
    /// Hardware decode completion fence for `surface`.
    pub decode_fence: SyncFence,
    /// Picture Order Count (display order key).
    pub poc: i32,
    /// Coded `frame_num` (H.264) or decode counter.
    pub frame_num: u32,
    /// Presentation timestamp in microseconds.
    pub pts_us: i64,
    /// Decode timestamp in microseconds.
    pub dts_us: i64,
    /// Frame duration in microseconds.
    pub duration_us: u32,
    /// Picture slice type (`Idr`, `I`, `P`, `B`).
    pub slice_type: PictureSliceType,
    /// Reference classification (`NonReference`, `ShortTerm`, `LongTerm`).
    pub ref_kind: ReferenceKind,
    /// Whether this picture should be emitted to display (`false` for AV1 hidden alt-ref or
    /// late reference frames decoded solely to preserve the reference chain).
    pub needs_output: bool,
    /// AV1 8-bit `refresh_frame_flags` bitmask (ignored for H.264/HEVC).
    pub av1_refresh_frame_flags: u8,
}

/// An entry in an H.264/HEVC L0 or L1 reference picture list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RefPicEntry {
    pub surface: SurfaceHandle,
    pub poc: i32,
    pub frame_num: u32,
    pub ref_kind: ReferenceKind,
}

/// Constructed H.264/HEVC L0 (backward/past) and L1 (forward/future) reference lists.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferencePictureLists {
    pub l0: Vec<RefPicEntry>,
    pub l1: Vec<RefPicEntry>,
}

/// A presentation-ordered picture emitted by [`DecodedPictureBuffer`] for display handoff.
///
/// The caller owns one `display_ref_count` on `surface` in [`HwSurfacePool`] and MUST release it
/// (and signal `present_fence`) once scanout finishes or the frame is dropped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmittedPicture {
    pub surface: SurfaceHandle,
    pub decode_fence: SyncFence,
    pub present_fence: SyncFence,
    pub poc: i32,
    pub pts_us: i64,
    pub dts_us: i64,
    pub duration_us: u32,
    pub slice_type: PictureSliceType,
}

#[derive(Clone, Copy, Debug)]
struct DpbEntry {
    surface: SurfaceHandle,
    decode_fence: SyncFence,
    poc: i32,
    frame_num: u32,
    pts_us: i64,
    dts_us: i64,
    duration_us: u32,
    slice_type: PictureSliceType,
    ref_kind: ReferenceKind,
    needs_output: bool,
    decode_order: u64,
    holds_entry_dpb_ref: bool,
}

impl DpbEntry {
    const EMPTY: Self = Self {
        surface: SurfaceHandle {
            id: SurfaceId(0),
            generation: 0,
        },
        decode_fence: SyncFence(0),
        poc: 0,
        frame_num: 0,
        pts_us: 0,
        dts_us: 0,
        duration_us: 0,
        slice_type: PictureSliceType::P,
        ref_kind: ReferenceKind::NonReference,
        needs_output: false,
        decode_order: 0,
        holds_entry_dpb_ref: false,
    };
}

/// Decoded Picture Buffer managing H.264/HEVC/AV1 reference frames and B-frame POC reordering.
///
/// Uses fixed inline storage (`[DpbEntry; MAX_DPB_FRAMES]`) and O(1) incremental counters for
/// cache-local, zero-temporary-allocation per-frame management.
#[derive(Clone, Debug)]
pub struct DecodedPictureBuffer {
    config: DpbConfig,
    entries: [DpbEntry; MAX_DPB_FRAMES],
    entry_len: usize,
    pending_output_count: usize,
    active_ref_count: usize,
    av1_ref_slots: [Option<(SurfaceHandle, SyncFence, i32)>; AV1_NUM_REF_FRAMES],
    next_decode_order: u64,
    idr_flushes: u64,
    evicted_refs: u64,
}

impl DecodedPictureBuffer {
    /// Creates a new validated [`DecodedPictureBuffer`].
    pub fn new(config: DpbConfig) -> Result<Self, HwVideoError> {
        if config.max_dpb_frames == 0 || config.max_dpb_frames > MAX_DPB_FRAMES {
            return Err(HwVideoError::InvalidConfig(
                "max_dpb_frames must be within 1..=16",
            ));
        }
        if config.max_ref_frames == 0 || config.max_ref_frames > config.max_dpb_frames {
            return Err(HwVideoError::InvalidConfig(
                "max_ref_frames must be within 1..=max_dpb_frames",
            ));
        }
        if config.codec == HwVideoCodec::Av1 && config.max_ref_frames > AV1_NUM_REF_FRAMES {
            return Err(HwVideoError::InvalidConfig(
                "AV1 max_ref_frames must be <= 8",
            ));
        }
        if config.max_num_reorder_frames > config.max_dpb_frames {
            return Err(HwVideoError::InvalidConfig(
                "max_num_reorder_frames must be <= max_dpb_frames",
            ));
        }
        Ok(Self {
            config,
            entries: [DpbEntry::EMPTY; MAX_DPB_FRAMES],
            entry_len: 0,
            pending_output_count: 0,
            active_ref_count: 0,
            av1_ref_slots: [None; AV1_NUM_REF_FRAMES],
            next_decode_order: 0,
            idr_flushes: 0,
            evicted_refs: 0,
        })
    }

    /// Returns the DPB configuration.
    #[inline]
    pub const fn config(&self) -> DpbConfig {
        self.config
    }

    /// Number of pictures currently resident in the DPB.
    #[inline]
    pub fn len(&self) -> usize {
        self.entry_len
    }

    /// Returns `true` if the DPB has no resident pictures.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_len == 0
    }

    /// Number of resident pictures still waiting for POC-ordered output in O(1).
    #[inline]
    pub fn pending_output_count(&self) -> usize {
        self.pending_output_count
    }

    /// Number of active H.264/HEVC reference pictures (short-term + long-term) in O(1).
    #[inline]
    pub fn active_ref_count(&self) -> usize {
        self.active_ref_count
    }

    /// Number of IDR flushes performed.
    #[inline]
    pub const fn idr_flushes(&self) -> u64 {
        self.idr_flushes
    }

    /// Number of sliding-window reference evictions performed.
    #[inline]
    pub const fn evicted_refs(&self) -> u64 {
        self.evicted_refs
    }

    /// Returns the surface currently bound to AV1 reference slot `slot_idx` (`0..8`).
    pub fn av1_ref_slot(&self, slot_idx: usize) -> Option<SurfaceHandle> {
        self.av1_ref_slots.get(slot_idx).and_then(|s| s.map(|x| x.0))
    }

    #[inline]
    fn remove_entry_at(
        &mut self,
        idx: usize,
        pool: &mut HwSurfacePool,
    ) -> Result<(), HwVideoError> {
        let removed = self.entries[idx];
        self.entry_len -= 1;
        if idx < self.entry_len {
            self.entries[idx] = self.entries[self.entry_len];
        }
        if removed.needs_output {
            self.pending_output_count -= 1;
        }
        if removed.ref_kind != ReferenceKind::NonReference {
            self.active_ref_count -= 1;
        }
        if removed.holds_entry_dpb_ref {
            pool.release_dpb_ref(removed.surface)?;
        }
        Ok(())
    }

    /// Inserts a newly decoded picture into the DPB and appends any POC-ordered pictures ready
    /// for presentation into `out` (zero intermediate `Vec` allocations when reusing `out`).
    pub fn insert_picture_into(
        &mut self,
        pool: &mut HwSurfacePool,
        pic: DecodedPictureMeta,
        out: &mut Vec<EmittedPicture>,
    ) -> Result<(), HwVideoError> {
        let keep_in_entries = pic.needs_output
            || (self.config.codec != HwVideoCodec::Av1
                && pic.ref_kind != ReferenceKind::NonReference);

        // Pre-validate handle liveness & DPB ref headroom BEFORE mutating DPB/IDR state so
        // stale handles or ref-count overflow leave the DPB untouched.
        let needed_dpb_refs = if self.config.codec == HwVideoCodec::Av1 {
            pic.av1_refresh_frame_flags.count_ones() + u32::from(keep_in_entries)
        } else {
            u32::from(keep_in_entries)
        };
        if needed_dpb_refs > 0 {
            pool.validate_dpb_ref_headroom(pic.surface, needed_dpb_refs)?;
        }

        // 1. IDR picture flushes all prior pictures in ascending POC order and clears refs.
        if pic.slice_type == PictureSliceType::Idr {
            self.drain_all_into(pool, out)?;
            self.idr_flushes = self.idr_flushes.saturating_add(1);
        }

        // 2. Enforce H.264/HEVC reference window before inserting a new reference picture.
        if self.config.codec != HwVideoCodec::Av1 && pic.ref_kind != ReferenceKind::NonReference {
            while self.active_ref_count >= self.config.max_ref_frames {
                if !self.evict_oldest_short_term_ref(pool)? {
                    break;
                }
            }
        }

        // 3. For AV1, update the 8-slot reference frame map with exact per-slot DPB ref counts.
        if self.config.codec == HwVideoCodec::Av1 && pic.av1_refresh_frame_flags != 0 {
            let mut flags = pic.av1_refresh_frame_flags;
            while flags != 0 {
                let slot_idx = flags.trailing_zeros() as usize;
                flags &= flags - 1;
                // Add ref for incoming surface first so self-replacement never hits 0.
                pool.add_dpb_ref(pic.surface)?;
                if let Some((old_surface, _, _)) = self.av1_ref_slots[slot_idx] {
                    pool.release_dpb_ref(old_surface)?;
                }
                self.av1_ref_slots[slot_idx] = Some((pic.surface, pic.decode_fence, pic.poc));
            }
        }

        // 4. Insert entry into DPB if it needs output or is an H.264/HEVC reference.
        if keep_in_entries {
            let effective_ref_kind = if self.config.codec == HwVideoCodec::Av1 {
                // AV1 reference lifetimes are tracked exclusively in `av1_ref_slots`.
                ReferenceKind::NonReference
            } else {
                pic.ref_kind
            };

            // Fast path: non-reference output frame when reorder depth is 0 and no pending outputs
            // are ahead of it — emit directly without touching DPB slots (even if all slots hold
            // pinned long-term references).
            if effective_ref_kind == ReferenceKind::NonReference
                && pic.needs_output
                && self.config.max_num_reorder_frames == 0
                && self.pending_output_count == 0
            {
                let (_, present_fence) = pool.add_display_ref(pic.surface)?;
                self.next_decode_order = self.next_decode_order.saturating_add(1);
                out.push(EmittedPicture {
                    surface: pic.surface,
                    decode_fence: pic.decode_fence,
                    present_fence,
                    poc: pic.poc,
                    pts_us: pic.pts_us,
                    dts_us: pic.dts_us,
                    duration_us: pic.duration_us,
                    slice_type: pic.slice_type,
                });
                return Ok(());
            }

            // Make room if DPB is at capacity by emitting lowest-POC output, then evicting oldest
            // short-term ref, and finally (under adversarial all-long-term saturation) oldest long-term ref.
            while self.entry_len >= self.config.max_dpb_frames {
                if let Some(out_pic) = self.emit_lowest_poc(pool)? {
                    out.push(out_pic);
                } else if !self.evict_oldest_short_term_ref(pool)?
                    && !self.evict_oldest_long_term_ref(pool)?
                {
                    break;
                }
            }

            pool.add_dpb_ref(pic.surface)?;
            let decode_order = self.next_decode_order;
            self.next_decode_order = self.next_decode_order.saturating_add(1);

            let entry = DpbEntry {
                surface: pic.surface,
                decode_fence: pic.decode_fence,
                poc: pic.poc,
                frame_num: pic.frame_num,
                pts_us: pic.pts_us,
                dts_us: pic.dts_us,
                duration_us: pic.duration_us,
                slice_type: pic.slice_type,
                ref_kind: effective_ref_kind,
                needs_output: pic.needs_output,
                decode_order,
                holds_entry_dpb_ref: true,
            };
            self.entries[self.entry_len] = entry;
            self.entry_len += 1;
            if entry.needs_output {
                self.pending_output_count += 1;
            }
            if entry.ref_kind != ReferenceKind::NonReference {
                self.active_ref_count += 1;
            }
        }

        // 5. Emit lowest-POC pictures whenever pending output exceeds `max_num_reorder_frames`.
        // `emit_lowest_poc` immediately prunes emitted non-reference entries in O(1).
        while self.pending_output_count > self.config.max_num_reorder_frames {
            if let Some(out_pic) = self.emit_lowest_poc(pool)? {
                out.push(out_pic);
            } else {
                break;
            }
        }

        Ok(())
    }

    /// Inserts a newly decoded picture into the DPB, performs IDR flush / sliding-window
    /// reference eviction / AV1 reference map refresh, and emits any POC-ordered pictures
    /// ready for presentation.
    pub fn insert_picture(
        &mut self,
        pool: &mut HwSurfacePool,
        pic: DecodedPictureMeta,
    ) -> Result<Vec<EmittedPicture>, HwVideoError> {
        let expected = if pic.slice_type == PictureSliceType::Idr {
            self.pending_output_count
                .saturating_add(usize::from(pic.needs_output && self.config.max_num_reorder_frames == 0))
        } else if self.pending_output_count + usize::from(pic.needs_output)
            > self.config.max_num_reorder_frames
        {
            1
        } else {
            0
        };
        let mut emitted = if expected > 0 {
            Vec::with_capacity(expected)
        } else {
            Vec::new()
        };
        self.insert_picture_into(pool, pic, &mut emitted)?;
        Ok(emitted)
    }

    /// AV1 `show_existing_frame`: emits an already-decoded reference slot immediately for display
    /// without invoking the hardware decoder.
    pub fn av1_show_existing_frame(
        &mut self,
        pool: &mut HwSurfacePool,
        slot_idx: usize,
        pts_us: i64,
        dts_us: i64,
        duration_us: u32,
    ) -> Result<EmittedPicture, HwVideoError> {
        let Some((surface, decode_fence, poc)) =
            self.av1_ref_slots.get(slot_idx).copied().flatten()
        else {
            return Err(HwVideoError::InvalidAv1RefSlot(slot_idx));
        };
        let (_, present_fence) = pool.add_display_ref(surface)?;
        Ok(EmittedPicture {
            surface,
            decode_fence,
            present_fence,
            poc,
            pts_us,
            dts_us,
            duration_us,
            slice_type: PictureSliceType::P,
        })
    }

    /// Marks an existing H.264/HEVC DPB picture as a long-term reference (`long_term_pic_num`).
    pub fn mark_long_term(
        &mut self,
        surface_id: SurfaceId,
        long_term_pic_num: u32,
    ) -> Result<(), HwVideoError> {
        for entry in &mut self.entries[..self.entry_len] {
            if entry.surface.id == surface_id {
                if entry.ref_kind == ReferenceKind::NonReference {
                    self.active_ref_count += 1;
                }
                entry.ref_kind = ReferenceKind::LongTerm(long_term_pic_num);
                return Ok(());
            }
        }
        Err(HwVideoError::PictureNotInDpb(surface_id))
    }

    /// Unmarks a reference picture (short-term or long-term), pruning it immediately if it has
    /// already been outputted.
    pub fn unmark_reference(
        &mut self,
        pool: &mut HwSurfacePool,
        surface_id: SurfaceId,
    ) -> Result<(), HwVideoError> {
        for idx in 0..self.entry_len {
            if self.entries[idx].surface.id == surface_id {
                if self.entries[idx].ref_kind != ReferenceKind::NonReference {
                    self.entries[idx].ref_kind = ReferenceKind::NonReference;
                    self.active_ref_count -= 1;
                }
                if !self.entries[idx].needs_output {
                    self.remove_entry_at(idx, pool)?;
                }
                return Ok(());
            }
        }
        Err(HwVideoError::PictureNotInDpb(surface_id))
    }

    /// Populates caller-provided `l0` and `l1` buffers with H.264/HEVC reference picture lists
    /// for `current_poc` using compact `u8` index sorting on the stack (48 bytes total, zero
    /// temporary heap allocations).
    pub fn build_ref_lists_into(
        &self,
        current_poc: i32,
        l0: &mut Vec<RefPicEntry>,
        l1: &mut Vec<RefPicEntry>,
    ) {
        l0.clear();
        l1.clear();
        if self.active_ref_count == 0 {
            return;
        }

        let mut st_before = [0u8; MAX_DPB_FRAMES];
        let mut st_before_len = 0usize;
        let mut st_after = [0u8; MAX_DPB_FRAMES];
        let mut st_after_len = 0usize;
        let mut lt_refs = [0u8; MAX_DPB_FRAMES];
        let mut lt_len = 0usize;

        let entries = &self.entries[..self.entry_len];
        for (idx, e) in entries.iter().enumerate() {
            match e.ref_kind {
                ReferenceKind::NonReference => {}
                ReferenceKind::ShortTerm => {
                    if e.poc < current_poc {
                        let mut pos = st_before_len;
                        while pos > 0 {
                            let prev = &entries[st_before[pos - 1] as usize];
                            if e.poc > prev.poc
                                || (e.poc == prev.poc && e.decode_order < prev.decode_order)
                            {
                                st_before[pos] = st_before[pos - 1];
                                pos -= 1;
                            } else {
                                break;
                            }
                        }
                        st_before[pos] = idx as u8;
                        st_before_len += 1;
                    } else {
                        let mut pos = st_after_len;
                        while pos > 0 {
                            let prev = &entries[st_after[pos - 1] as usize];
                            if e.poc < prev.poc
                                || (e.poc == prev.poc && e.decode_order < prev.decode_order)
                            {
                                st_after[pos] = st_after[pos - 1];
                                pos -= 1;
                            } else {
                                break;
                            }
                        }
                        st_after[pos] = idx as u8;
                        st_after_len += 1;
                    }
                }
                ReferenceKind::LongTerm(lt_num) => {
                    let mut pos = lt_len;
                    while pos > 0 {
                        let prev = &entries[lt_refs[pos - 1] as usize];
                        let prev_lt = match prev.ref_kind {
                            ReferenceKind::LongTerm(n) => n,
                            _ => u32::MAX,
                        };
                        if lt_num < prev_lt
                            || (lt_num == prev_lt && e.decode_order < prev.decode_order)
                        {
                            lt_refs[pos] = lt_refs[pos - 1];
                            pos -= 1;
                        } else {
                            break;
                        }
                    }
                    lt_refs[pos] = idx as u8;
                    lt_len += 1;
                }
            }
        }

        let total = st_before_len + st_after_len + lt_len;
        l0.reserve(total);
        l1.reserve(total);

        #[inline(always)]
        fn to_ref_entry(e: &DpbEntry) -> RefPicEntry {
            RefPicEntry {
                surface: e.surface,
                poc: e.poc,
                frame_num: e.frame_num,
                ref_kind: e.ref_kind,
            }
        }

        for &idx in &st_before[..st_before_len] {
            l0.push(to_ref_entry(&entries[idx as usize]));
        }
        for &idx in &st_after[..st_after_len] {
            l0.push(to_ref_entry(&entries[idx as usize]));
        }
        for &idx in &lt_refs[..lt_len] {
            l0.push(to_ref_entry(&entries[idx as usize]));
        }

        for &idx in &st_after[..st_after_len] {
            l1.push(to_ref_entry(&entries[idx as usize]));
        }
        for &idx in &st_before[..st_before_len] {
            l1.push(to_ref_entry(&entries[idx as usize]));
        }
        for &idx in &lt_refs[..lt_len] {
            l1.push(to_ref_entry(&entries[idx as usize]));
        }
    }

    /// Builds H.264/HEVC L0 and L1 reference picture lists for a slice with `current_poc`.
    ///
    /// - **L0**: short-term refs with `poc < current_poc` (descending), then `poc > current_poc`
    ///   (ascending), then long-term refs (ascending `long_term_pic_num`).
    /// - **L1**: short-term refs with `poc > current_poc` (ascending), then `poc < current_poc`
    ///   (descending), then long-term refs (ascending `long_term_pic_num`).
    pub fn build_ref_lists(&self, current_poc: i32) -> ReferencePictureLists {
        let cap = self.active_ref_count;
        let mut l0 = if cap > 0 { Vec::with_capacity(cap) } else { Vec::new() };
        let mut l1 = if cap > 0 { Vec::with_capacity(cap) } else { Vec::new() };
        self.build_ref_lists_into(current_poc, &mut l0, &mut l1);
        ReferencePictureLists { l0, l1 }
    }

    /// Drains all remaining unoutputted pictures in ascending POC order into `out` and releases
    /// every DPB reference (both H.264/HEVC entries and AV1 8-slot map).
    pub fn drain_all_into(
        &mut self,
        pool: &mut HwSurfacePool,
        out: &mut Vec<EmittedPicture>,
    ) -> Result<(), HwVideoError> {
        // Collect pending-output indices on the stack (16 bytes) and insertion-sort by `(poc, decode_order)`.
        if self.pending_output_count > 0 {
            let mut order = [0u8; MAX_DPB_FRAMES];
            let mut order_len = 0usize;
            for idx in 0..self.entry_len {
                let e = &self.entries[idx];
                if !e.needs_output {
                    continue;
                }
                let key = (e.poc, e.decode_order);
                let mut pos = order_len;
                while pos > 0 {
                    let prev = &self.entries[order[pos - 1] as usize];
                    if key < (prev.poc, prev.decode_order) {
                        order[pos] = order[pos - 1];
                        pos -= 1;
                    } else {
                        break;
                    }
                }
                order[pos] = idx as u8;
                order_len += 1;
            }

            out.reserve(order_len);
            for &idx in &order[..order_len] {
                let entry = &mut self.entries[idx as usize];
                let (_, present_fence) = pool.add_display_ref(entry.surface)?;
                entry.needs_output = false;
                self.pending_output_count -= 1;
                out.push(EmittedPicture {
                    surface: entry.surface,
                    decode_fence: entry.decode_fence,
                    present_fence,
                    poc: entry.poc,
                    pts_us: entry.pts_us,
                    dts_us: entry.dts_us,
                    duration_us: entry.duration_us,
                    slice_type: entry.slice_type,
                });
            }
        }

        // Release all remaining DPB entry references.
        let count = self.entry_len;
        self.entry_len = 0;
        self.pending_output_count = 0;
        self.active_ref_count = 0;
        for idx in 0..count {
            let entry = self.entries[idx];
            if entry.holds_entry_dpb_ref {
                pool.release_dpb_ref(entry.surface)?;
            }
        }

        // Release all AV1 reference slots.
        for slot in &mut self.av1_ref_slots {
            if let Some((surface, _, _)) = slot.take() {
                pool.release_dpb_ref(surface)?;
            }
        }

        Ok(())
    }

    /// Drains all remaining unoutputted pictures in ascending POC order and releases every
    /// DPB reference (both H.264/HEVC entries and AV1 8-slot map).
    pub fn drain_all(
        &mut self,
        pool: &mut HwSurfacePool,
    ) -> Result<Vec<EmittedPicture>, HwVideoError> {
        let mut emitted = if self.pending_output_count > 0 {
            Vec::with_capacity(self.pending_output_count)
        } else {
            Vec::new()
        };
        self.drain_all_into(pool, &mut emitted)?;
        Ok(emitted)
    }

    fn emit_lowest_poc(
        &mut self,
        pool: &mut HwSurfacePool,
    ) -> Result<Option<EmittedPicture>, HwVideoError> {
        if self.pending_output_count == 0 {
            return Ok(None);
        }
        let mut best_idx: Option<usize> = None;
        for idx in 0..self.entry_len {
            let entry = &self.entries[idx];
            if !entry.needs_output {
                continue;
            }
            let better = match best_idx {
                None => true,
                Some(b) => {
                    let prev = &self.entries[b];
                    (entry.poc, entry.decode_order) < (prev.poc, prev.decode_order)
                }
            };
            if better {
                best_idx = Some(idx);
            }
        }

        let Some(idx) = best_idx else {
            return Ok(None);
        };
        let entry = self.entries[idx];
        let (_, present_fence) = pool.add_display_ref(entry.surface)?;
        self.entries[idx].needs_output = false;
        self.pending_output_count -= 1;

        // Immediately reclaim entry if it is not referenced.
        if entry.ref_kind == ReferenceKind::NonReference {
            self.remove_entry_at(idx, pool)?;
        }

        Ok(Some(EmittedPicture {
            surface: entry.surface,
            decode_fence: entry.decode_fence,
            present_fence,
            poc: entry.poc,
            pts_us: entry.pts_us,
            dts_us: entry.dts_us,
            duration_us: entry.duration_us,
            slice_type: entry.slice_type,
        }))
    }

    fn evict_oldest_short_term_ref(&mut self, pool: &mut HwSurfacePool) -> Result<bool, HwVideoError> {
        let mut oldest_idx: Option<usize> = None;
        for idx in 0..self.entry_len {
            let entry = &self.entries[idx];
            if entry.ref_kind != ReferenceKind::ShortTerm {
                continue;
            }
            let older = match oldest_idx {
                None => true,
                Some(o) => entry.decode_order < self.entries[o].decode_order,
            };
            if older {
                oldest_idx = Some(idx);
            }
        }
        let Some(idx) = oldest_idx else {
            return Ok(false);
        };
        self.entries[idx].ref_kind = ReferenceKind::NonReference;
        self.active_ref_count -= 1;
        self.evicted_refs = self.evicted_refs.saturating_add(1);
        if !self.entries[idx].needs_output {
            self.remove_entry_at(idx, pool)?;
        }
        Ok(true)
    }

    /// Last-resort eviction when the DPB is 100% saturated with pinned long-term references
    /// and no output frame or short-term reference can be freed.
    fn evict_oldest_long_term_ref(&mut self, pool: &mut HwSurfacePool) -> Result<bool, HwVideoError> {
        let mut oldest_idx: Option<usize> = None;
        for idx in 0..self.entry_len {
            let entry = &self.entries[idx];
            if !matches!(entry.ref_kind, ReferenceKind::LongTerm(_)) {
                continue;
            }
            let older = match oldest_idx {
                None => true,
                Some(o) => entry.decode_order < self.entries[o].decode_order,
            };
            if older {
                oldest_idx = Some(idx);
            }
        }
        let Some(idx) = oldest_idx else {
            return Ok(false);
        };
        self.entries[idx].ref_kind = ReferenceKind::NonReference;
        self.active_ref_count -= 1;
        self.evicted_refs = self.evicted_refs.saturating_add(1);
        if !self.entries[idx].needs_output {
            self.remove_entry_at(idx, pool)?;
        }
        Ok(true)
    }
}

// ============================================================================
// 3. 4K60 16.67ms Frame Pacing & Drop-Late-Non-Ref Policy
// ============================================================================

/// Pre-decode admission decision for an incoming encoded video packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncomingPacketAction {
    /// Packet is on-time or early: decode and emit for display.
    DecodeAndPresent,
    /// Packet is late, but is a reference frame: must decode into DPB to preserve the
    /// reference chain, with `needs_output = false` to skip compositor/scanout work.
    DecodeReferenceOnly,
    /// Packet is late and is a non-reference frame (e.g. disposable B-frame): drop pre-decode.
    DropLateNonRef,
}

/// Telemetry counters for [`HwVideoPipeline4k60`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Pipeline4k60Stats {
    pub decoded_frames: u64,
    pub presented_frames: u64,
    pub held_early_frames: u64,
    pub dropped_non_ref_pre_decode: u64,
    pub decoded_ref_only_frames: u64,
    pub dropped_late_display_frames: u64,
    pub budget_overruns_4k60: u64,
    pub max_decode_time_us: u64,
}

/// Integrated 4K60 hardware decode pipeline combining [`HwSurfacePool`],
/// [`DecodedPictureBuffer`], [`AvSyncClock`], and the drop-late-non-ref pacing policy.
#[derive(Clone, Debug)]
pub struct HwVideoPipeline4k60 {
    pool: HwSurfacePool,
    dpb: DecodedPictureBuffer,
    clock: AvSyncClock,
    frame_budget_us: u64,
    pre_decode_late_threshold_us: i64,
    stats: Pipeline4k60Stats,
}

impl HwVideoPipeline4k60 {
    /// Creates a new 4K60 hardware video pipeline.
    pub fn new(
        pool_config: SurfacePoolConfig,
        dpb_config: DpbConfig,
        refresh_rate: RefreshRate,
    ) -> Result<Self, HwVideoError> {
        let pool = HwSurfacePool::new(pool_config)?;
        let dpb = DecodedPictureBuffer::new(dpb_config)?;
        let clock = AvSyncClock::new(refresh_rate)?;
        let frame_budget_us = refresh_rate.vsync_period_us().max(1) as u64;
        // Drop late non-ref packets when behind by more than 1 full frame period.
        let pre_decode_late_threshold_us = refresh_rate.vsync_period_us().max(1);
        Ok(Self {
            pool,
            dpb,
            clock,
            frame_budget_us,
            pre_decode_late_threshold_us,
            stats: Pipeline4k60Stats::default(),
        })
    }

    /// Returns a reference to the underlying [`HwSurfacePool`].
    #[inline]
    pub fn pool(&self) -> &HwSurfacePool {
        &self.pool
    }

    /// Returns a mutable reference to the underlying [`HwSurfacePool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut HwSurfacePool {
        &mut self.pool
    }

    /// Returns a reference to the underlying [`DecodedPictureBuffer`].
    #[inline]
    pub fn dpb(&self) -> &DecodedPictureBuffer {
        &self.dpb
    }

    /// Returns a mutable reference to the underlying [`DecodedPictureBuffer`].
    #[inline]
    pub fn dpb_mut(&mut self) -> &mut DecodedPictureBuffer {
        &mut self.dpb
    }

    /// Returns a reference to the master [`AvSyncClock`].
    #[inline]
    pub fn clock(&self) -> &AvSyncClock {
        &self.clock
    }

    /// Returns a mutable reference to the master [`AvSyncClock`].
    #[inline]
    pub fn clock_mut(&mut self) -> &mut AvSyncClock {
        &mut self.clock
    }

    /// Returns the configured per-frame budget in microseconds (16,666 us at 60 Hz).
    #[inline]
    pub const fn frame_budget_us(&self) -> u64 {
        self.frame_budget_us
    }

    /// Returns cumulative pipeline telemetry.
    #[inline]
    pub const fn stats(&self) -> Pipeline4k60Stats {
        self.stats
    }

    /// Evaluates whether an incoming packet should be decoded & presented, decoded for
    /// DPB reference integrity only, or dropped pre-decode (late non-reference B-frame).
    pub fn evaluate_incoming_packet(
        &mut self,
        packet_pts_us: i64,
        ref_kind: ReferenceKind,
        host_now_us: i64,
    ) -> IncomingPacketAction {
        let media_now = self.clock.effective_media_time_us(host_now_us);
        let lateness_us = media_now.saturating_sub(packet_pts_us);

        if lateness_us > self.pre_decode_late_threshold_us {
            match ref_kind {
                ReferenceKind::NonReference => {
                    self.stats.dropped_non_ref_pre_decode =
                        self.stats.dropped_non_ref_pre_decode.saturating_add(1);
                    IncomingPacketAction::DropLateNonRef
                }
                ReferenceKind::ShortTerm | ReferenceKind::LongTerm(_) => {
                    self.stats.decoded_ref_only_frames =
                        self.stats.decoded_ref_only_frames.saturating_add(1);
                    IncomingPacketAction::DecodeReferenceOnly
                }
            }
        } else {
            IncomingPacketAction::DecodeAndPresent
        }
    }

    /// Records measured hardware decode duration for a frame and flags 4K60 budget overruns.
    pub fn record_decode_duration_us(&mut self, decode_time_us: u64) {
        self.stats.decoded_frames = self.stats.decoded_frames.saturating_add(1);
        if decode_time_us > self.stats.max_decode_time_us {
            self.stats.max_decode_time_us = decode_time_us;
        }
        if decode_time_us > self.frame_budget_us.min(FRAME_BUDGET_4K60_US) {
            self.stats.budget_overruns_4k60 = self.stats.budget_overruns_4k60.saturating_add(1);
        }
    }

    /// Inserts a decoded picture into the DPB and returns any POC-ordered frames ready to pace.
    pub fn commit_decoded_picture(
        &mut self,
        pic: DecodedPictureMeta,
        decode_time_us: u64,
    ) -> Result<Vec<EmittedPicture>, HwVideoError> {
        self.pool.finish_engine_submission(pic.surface)?;
        self.record_decode_duration_us(decode_time_us);
        self.dpb.insert_picture(&mut self.pool, pic)
    }

    /// Evaluates presentation pacing for an [`EmittedPicture`] against [`AvSyncClock`].
    ///
    /// If the decision is [`FramePacingDecision::DropLate`], this immediately releases the
    /// picture's `display_ref_count` and signals its `present_fence` so the VRAM surface can be
    /// reclaimed without stalling the ring pool.
    pub fn pace_emitted_picture(
        &mut self,
        pic: &EmittedPicture,
        host_now_us: i64,
    ) -> Result<FramePacingDecision, HwVideoError> {
        let decision = self.clock.pace_frame(pic.pts_us, pic.dts_us, host_now_us);
        match decision {
            FramePacingDecision::Present => {
                self.stats.presented_frames = self.stats.presented_frames.saturating_add(1);
            }
            FramePacingDecision::HoldEarly => {
                self.stats.held_early_frames = self.stats.held_early_frames.saturating_add(1);
            }
            FramePacingDecision::DropLate => {
                self.stats.dropped_late_display_frames =
                    self.stats.dropped_late_display_frames.saturating_add(1);
                self.pool.release_display_ref_and_signal(pic.surface)?;
            }
        }
        Ok(decision)
    }

    /// Drains all remaining DPB pictures in POC order and releases all DPB references.
    pub fn drain(&mut self) -> Result<Vec<EmittedPicture>, HwVideoError> {
        self.dpb.drain_all(&mut self.pool)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_meta(
        surface: SurfaceHandle,
        decode_fence: SyncFence,
        poc: i32,
        frame_num: u32,
        slice_type: PictureSliceType,
        ref_kind: ReferenceKind,
    ) -> DecodedPictureMeta {
        DecodedPictureMeta {
            surface,
            decode_fence,
            poc,
            frame_num,
            pts_us: (poc as i64) * 16_667,
            dts_us: (frame_num as i64) * 16_667,
            duration_us: 16_667,
            slice_type,
            ref_kind,
            needs_output: true,
            av1_refresh_frame_flags: 0,
        }
    }

    // 1. Bounded VRAM budget calculation and 4K60 NV12/P010 zero-copy SXCH export
    #[test]
    fn test_surface_pool_vram_budget_and_zero_copy_export() {
        // 4K NV12: 3840 * 2160 * 1.5 = 12,441,600 bytes per surface.
        // 64 MiB budget (67,108,864 bytes) fits at most 5 surfaces.
        let cfg = SurfacePoolConfig::preset_4k60_nv12(16, 64 * 1024 * 1024);
        let mut pool = HwSurfacePool::new(cfg).expect("4K60 NV12 pool");
        assert_eq!(pool.bytes_per_surface(), 12_441_600);
        assert_eq!(pool.capacity(), 5);
        assert_eq!(pool.total_vram_bytes(), 5 * 12_441_600);
        assert!(pool.total_vram_bytes() <= cfg.max_vram_bytes);

        // Budget smaller than one 4K P010 HDR10 surface (24,883,200 bytes) must fail cleanly.
        let tiny_hdr = SurfacePoolConfig::preset_4k60_p010_hdr10(4, 16 * 1024 * 1024);
        assert_eq!(
            HwSurfacePool::new(tiny_hdr).unwrap_err(),
            HwVideoError::VramBudgetTooSmall {
                required_per_surface: 24_883_200,
                budget: 16 * 1024 * 1024,
            }
        );

        // Export zero-copy frame & Qupid SXCH descriptor from an acquired surface.
        let (handle, _fence) = pool.acquire_decode_surface().expect("acquire");
        let zc = pool
            .export_zero_copy_frame(handle, 33_334, 16_667, 16_667, ColorPrimaries::Bt709, None)
            .expect("zero-copy export");
        assert_eq!(zc.width, 3840);
        assert_eq!(zc.height, 2160);
        assert_eq!(zc.plane_count(), 2);
        assert_eq!(zc.total_footprint_bytes(), 12_441_600);

        let sxch = pool
            .export_qupid_sxch(handle, 33_334, 16_667, 16_667, ColorPrimaries::Bt709, None)
            .expect("sxch export");
        let wire = sxch.encode_bytes();
        let decoded = QupidSxchDescriptor::decode_bytes(&wire).expect("sxch decode");
        assert_eq!(decoded, sxch);
        assert_ne!(decoded.flags & QupidSxchDescriptor::FLAG_UHD_4K, 0);
        assert_ne!(decoded.flags & QupidSxchDescriptor::FLAG_DMABUF, 0);
    }

    // 2. Surface pool exhaustion backpressure and monotonic fence gating before reuse
    #[test]
    fn test_surface_pool_exhaustion_backpressure_and_fence_gating() {
        let cfg = SurfacePoolConfig {
            width: 1920,
            height: 1080,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: 256,
            max_surfaces: 2,
            max_vram_bytes: 64 * 1024 * 1024,
            base_dmabuf_handle: 0x5000,
            drm_modifier: 0,
        };
        let mut pool = HwSurfacePool::new(cfg).expect("pool");
        assert_eq!(pool.capacity(), 2);

        let (h0, f0) = pool.acquire_decode_surface().expect("slot 0");
        let (h1, f1) = pool.acquire_encode_surface().expect("slot 1");
        assert_eq!(pool.free_count(), 0);

        // Third acquisition must return explicit backpressure.
        assert_eq!(
            pool.acquire_decode_surface().unwrap_err(),
            HwVideoError::SurfacePoolExhausted
        );
        assert_eq!(pool.exhaustion_events(), 1);

        // Even after CPU finishes submission, unsignalled decode fence blocks recycling.
        pool.finish_engine_submission(h0).expect("finish h0");
        assert_eq!(
            pool.inspect_slot(h0.id).unwrap().state,
            SurfaceState::WaitingOnFence
        );
        assert_eq!(
            pool.acquire_decode_surface().unwrap_err(),
            HwVideoError::SurfacePoolExhausted
        );

        // Once decode fence signals, slot 0 becomes Free and generation increments (ABA guard).
        pool.signal_decode_fence(f0);
        assert_eq!(pool.inspect_slot(h0.id).unwrap().state, SurfaceState::Free);
        let (h0_new, _) = pool.acquire_decode_surface().expect("reacquire slot 0");
        assert_eq!(h0_new.id, h0.id);
        assert_eq!(h0_new.generation, h0.generation + 1);

        // Stale handle h0 must be rejected.
        assert_eq!(
            pool.add_dpb_ref(h0).unwrap_err(),
            HwVideoError::StaleSurfaceHandle
        );

        // Clean up slot 1 as well.
        pool.finish_engine_submission(h1).expect("finish h1");
        pool.signal_decode_fence(f1);
        assert_eq!(pool.free_count(), 1);
    }

    // 3. Out-of-order B-frame POC reordering (H.264/HEVC hierarchical GOP)
    #[test]
    fn test_dpb_out_of_order_b_frame_poc_reordering() {
        let mut pool = HwSurfacePool::new(SurfacePoolConfig {
            width: 1920,
            height: 1080,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: 256,
            max_surfaces: 12,
            max_vram_bytes: 256 * 1024 * 1024,
            base_dmabuf_handle: 0x100,
            drm_modifier: 0,
        })
        .expect("pool");
        let mut dpb = DecodedPictureBuffer::new(DpbConfig {
            codec: HwVideoCodec::Hevc,
            max_dpb_frames: 8,
            max_ref_frames: 4,
            max_num_reorder_frames: 3,
        })
        .expect("dpb");

        // Decode order: I0, P4, B2(ref), B1, B3, P8, B6(ref), B5, B7
        let stream = [
            (0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
            (4, 1, PictureSliceType::P, ReferenceKind::ShortTerm),
            (2, 2, PictureSliceType::B, ReferenceKind::ShortTerm),
            (1, 3, PictureSliceType::B, ReferenceKind::NonReference),
            (3, 4, PictureSliceType::B, ReferenceKind::NonReference),
            (8, 5, PictureSliceType::P, ReferenceKind::ShortTerm),
            (6, 6, PictureSliceType::B, ReferenceKind::ShortTerm),
            (5, 7, PictureSliceType::B, ReferenceKind::NonReference),
            (7, 8, PictureSliceType::B, ReferenceKind::NonReference),
        ];

        let mut output_pocs = Vec::new();
        for &(poc, frame_num, slice_type, ref_kind) in &stream {
            let (surf, fence) = pool.acquire_decode_surface().expect("surface");
            pool.finish_engine_submission(surf).expect("finish");
            pool.signal_decode_fence(fence);

            let meta = make_meta(surf, fence, poc, frame_num, slice_type, ref_kind);
            let emitted = dpb.insert_picture(&mut pool, meta).expect("insert");
            for pic in emitted {
                output_pocs.push(pic.poc);
                // Simulate display scanout releasing the surface.
                pool.release_display_ref_and_signal(pic.surface)
                    .expect("release display");
            }
        }

        // Drain remaining buffered pictures at end of stream.
        for pic in dpb.drain_all(&mut pool).expect("drain") {
            output_pocs.push(pic.poc);
            pool.release_display_ref_and_signal(pic.surface)
                .expect("release display");
        }

        assert_eq!(output_pocs, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(dpb.is_empty());
        assert_eq!(pool.total_dpb_refs(), 0);
        assert_eq!(pool.total_display_refs(), 0);
        assert_eq!(pool.free_count(), pool.capacity());
    }

    // 4. IDR flush drains pending B-frames in POC order and clears all prior references
    #[test]
    fn test_dpb_idr_flush_drains_and_resets_references() {
        let mut pool = HwSurfacePool::new(SurfacePoolConfig {
            width: 1280,
            height: 720,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: 256,
            max_surfaces: 8,
            max_vram_bytes: 64 * 1024 * 1024,
            base_dmabuf_handle: 0x200,
            drm_modifier: 0,
        })
        .expect("pool");
        let mut dpb = DecodedPictureBuffer::new(DpbConfig {
            codec: HwVideoCodec::H264,
            max_dpb_frames: 6,
            max_ref_frames: 3,
            max_num_reorder_frames: 2,
        })
        .expect("dpb");

        // Feed GOP 1: IDR(0), P(2), B(1) -> with reorder=2, all 3 are buffered or 1 emitted.
        let mut gop1_pocs = Vec::new();
        for &(poc, fnum, st, rk) in &[
            (0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
            (2, 1, PictureSliceType::P, ReferenceKind::ShortTerm),
            (1, 2, PictureSliceType::B, ReferenceKind::NonReference),
        ] {
            let (s, f) = pool.acquire_decode_surface().unwrap();
            pool.finish_engine_submission(s).unwrap();
            pool.signal_decode_fence(f);
            for pic in dpb
                .insert_picture(&mut pool, make_meta(s, f, poc, fnum, st, rk))
                .unwrap()
            {
                gop1_pocs.push(pic.poc);
                pool.release_display_ref_and_signal(pic.surface).unwrap();
            }
        }
        // Only POC 0 should have been emitted so far; POC 1 and 2 are still buffered.
        assert_eq!(gop1_pocs, vec![0]);
        assert_eq!(dpb.pending_output_count(), 2);

        // Now GOP 2 starts with a new IDR (POC 0): must flush POC 1, 2 in order and clear refs.
        let (s_idr, f_idr) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s_idr).unwrap();
        pool.signal_decode_fence(f_idr);
        let flushed = dpb
            .insert_picture(
                &mut pool,
                make_meta(s_idr, f_idr, 0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
            )
            .unwrap();
        let flushed_pocs: Vec<i32> = flushed.iter().map(|p| p.poc).collect();
        assert_eq!(flushed_pocs, vec![1, 2]);
        for pic in flushed {
            pool.release_display_ref_and_signal(pic.surface).unwrap();
        }

        // Only the new IDR should remain in DPB.
        assert_eq!(dpb.len(), 1);
        assert_eq!(dpb.active_ref_count(), 1);
        assert_eq!(dpb.idr_flushes(), 2);
        assert_eq!(pool.total_dpb_refs(), 1);
    }

    // 5. Sliding-window DPB eviction, long-term ref preservation, and L0/L1 ref list ordering
    #[test]
    fn test_dpb_sliding_window_eviction_long_term_and_ref_lists() {
        let mut pool = HwSurfacePool::new(SurfacePoolConfig {
            width: 1280,
            height: 720,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: 256,
            max_surfaces: 8,
            max_vram_bytes: 64 * 1024 * 1024,
            base_dmabuf_handle: 0x300,
            drm_modifier: 0,
        })
        .expect("pool");
        let mut dpb = DecodedPictureBuffer::new(DpbConfig {
            codec: HwVideoCodec::H264,
            max_dpb_frames: 6,
            max_ref_frames: 3,
            max_num_reorder_frames: 0,
        })
        .expect("dpb");

        // Insert POC 0 (IDR), mark as long-term #0.
        let (s0, f0) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s0).unwrap();
        pool.signal_decode_fence(f0);
        let out0 = dpb
            .insert_picture(
                &mut pool,
                make_meta(s0, f0, 0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
            )
            .unwrap();
        assert_eq!(out0.len(), 1);
        pool.release_display_ref_and_signal(out0[0].surface).unwrap();
        dpb.mark_long_term(s0.id, 0).unwrap();

        // Insert short-term refs POC 2, 6, 8 -> max_ref_frames=3 so POC 2 (oldest short-term)
        // must be evicted when POC 8 arrives, while long-term POC 0 stays pinned.
        for &(poc, fnum) in &[(2, 1), (6, 2), (8, 3)] {
            let (s, f) = pool.acquire_decode_surface().unwrap();
            pool.finish_engine_submission(s).unwrap();
            pool.signal_decode_fence(f);
            let out = dpb
                .insert_picture(
                    &mut pool,
                    make_meta(s, f, poc, fnum, PictureSliceType::P, ReferenceKind::ShortTerm),
                )
                .unwrap();
            for p in out {
                pool.release_display_ref_and_signal(p.surface).unwrap();
            }
        }

        assert_eq!(dpb.evicted_refs(), 1);
        assert_eq!(dpb.active_ref_count(), 3);
        assert_eq!(pool.total_dpb_refs(), 3);

        // Build L0/L1 for a B-frame at POC 7:
        // Short-term refs are POC 6 (< 7) and POC 8 (> 7); long-term ref is POC 0.
        let lists = dpb.build_ref_lists(7);
        let l0_pocs: Vec<i32> = lists.l0.iter().map(|r| r.poc).collect();
        let l1_pocs: Vec<i32> = lists.l1.iter().map(|r| r.poc).collect();
        assert_eq!(l0_pocs, vec![6, 8, 0]);
        assert_eq!(l1_pocs, vec![8, 6, 0]);

        // Unmark long-term ref POC 0 and verify ref-count drops immediately.
        dpb.unmark_reference(&mut pool, s0.id).unwrap();
        assert_eq!(dpb.active_ref_count(), 2);
        assert_eq!(pool.total_dpb_refs(), 2);
    }

    // 6. AV1 8-slot reference map (`refresh_frame_flags`) & `show_existing_frame` ref-count integrity
    #[test]
    fn test_dpb_av1_ref_slots_and_show_existing_frame() {
        let mut pool = HwSurfacePool::new(SurfacePoolConfig {
            width: 3840,
            height: 2160,
            layout: PixelPlaneLayout::P010Hdr10,
            stride_alignment: 256,
            max_surfaces: 6,
            max_vram_bytes: 256 * 1024 * 1024,
            base_dmabuf_handle: 0x400,
            drm_modifier: 0,
        })
        .expect("4K P010 pool");
        let mut dpb = DecodedPictureBuffer::new(DpbConfig::standard_4k60(HwVideoCodec::Av1))
            .expect("AV1 DPB");

        // Keyframe refreshes all 8 AV1 slots (0xFF).
        let (s_key, f_key) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s_key).unwrap();
        pool.signal_decode_fence(f_key);
        let mut key_meta = make_meta(s_key, f_key, 0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm);
        key_meta.av1_refresh_frame_flags = 0xFF;
        dpb.insert_picture(&mut pool, key_meta).unwrap();
        // Surface s_key holds 8 AV1 slot refs + 1 pending output entry ref = 9.
        assert_eq!(pool.inspect_slot(s_key.id).unwrap().dpb_ref_count, 9);

        // Hidden alt-ref frame (needs_output = false) refreshes slot 4 only (0x10).
        let (s_alt, f_alt) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s_alt).unwrap();
        pool.signal_decode_fence(f_alt);
        let mut alt_meta = make_meta(s_alt, f_alt, 4, 1, PictureSliceType::P, ReferenceKind::ShortTerm);
        alt_meta.needs_output = false;
        alt_meta.av1_refresh_frame_flags = 1 << 4;
        let emitted = dpb.insert_picture(&mut pool, alt_meta).unwrap();
        assert!(emitted.is_empty());
        assert_eq!(dpb.av1_ref_slot(4), Some(s_alt));
        assert_eq!(pool.inspect_slot(s_alt.id).unwrap().dpb_ref_count, 1);
        assert_eq!(pool.inspect_slot(s_key.id).unwrap().dpb_ref_count, 8);

        // Later, `show_existing_frame(slot = 4)` outputs s_alt without re-decoding.
        let shown = dpb
            .av1_show_existing_frame(&mut pool, 4, 66_668, 66_668, 16_667)
            .expect("show_existing_frame");
        assert_eq!(shown.surface, s_alt);
        assert_eq!(pool.inspect_slot(s_alt.id).unwrap().display_ref_count, 1);
        pool.release_display_ref_and_signal(shown.surface).unwrap();

        // Drain releases all 8 slots and all pending output entries cleanly.
        for pic in dpb.drain_all(&mut pool).unwrap() {
            pool.release_display_ref_and_signal(pic.surface).unwrap();
        }
        assert_eq!(pool.total_dpb_refs(), 0);
        assert_eq!(pool.total_display_refs(), 0);
        assert_eq!(pool.free_count(), pool.capacity());
    }

    // 7. 4K60 16.67ms frame pacing, drop-late-non-ref policy & reference-only decode preservation
    #[test]
    fn test_4k60_frame_pacing_drop_late_non_ref_and_budget_overrun() {
        let mut pipeline = HwVideoPipeline4k60::new(
            SurfacePoolConfig::preset_4k60_nv12(8, 128 * 1024 * 1024),
            DpbConfig::standard_4k60(HwVideoCodec::Hevc),
            RefreshRate::Hz60,
        )
        .expect("4K60 pipeline");

        // Master audio clock is at PTS = 100_000 us at host_now = 1_000_000 us.
        pipeline.clock_mut().update_audio_clock(100_000, 1_000_000);

        // Late non-reference B-frame (PTS 70_000 -> 30ms late > 16.67ms): drop pre-decode!
        assert_eq!(
            pipeline.evaluate_incoming_packet(70_000, ReferenceKind::NonReference, 1_000_000),
            IncomingPacketAction::DropLateNonRef
        );

        // Late reference P-frame (PTS 75_000 -> 25ms late): MUST decode for DPB, skip display!
        assert_eq!(
            pipeline.evaluate_incoming_packet(75_000, ReferenceKind::ShortTerm, 1_000_000),
            IncomingPacketAction::DecodeReferenceOnly
        );

        // On-time frame (PTS 100_000): decode and present.
        assert_eq!(
            pipeline.evaluate_incoming_packet(100_000, ReferenceKind::NonReference, 1_000_000),
            IncomingPacketAction::DecodeAndPresent
        );

        // Commit a decoded reference-only frame (exceeding 16.67ms budget) and an on-time frame.
        let (s_ref, f_ref) = pipeline.pool_mut().acquire_decode_surface().unwrap();
        pipeline.pool_mut().signal_decode_fence(f_ref);
        let mut ref_meta = make_meta(s_ref, f_ref, 0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm);
        ref_meta.needs_output = false;
        let out = pipeline.commit_decoded_picture(ref_meta, 19_500).unwrap();
        assert!(out.is_empty());

        // Commit an emitted frame that turns out late at display time -> DropLate must
        // automatically release display_ref_count so VRAM surface is reclaimed.
        let (s_late, f_late) = pipeline.pool_mut().acquire_decode_surface().unwrap();
        pipeline.pool_mut().signal_decode_fence(f_late);
        let mut late_meta = make_meta(s_late, f_late, 1, 1, PictureSliceType::P, ReferenceKind::NonReference);
        late_meta.pts_us = 80_000;
        let _ = pipeline.commit_decoded_picture(late_meta, 6_200).unwrap();
        let drained = pipeline.drain().unwrap();
        assert_eq!(drained.len(), 1);
        assert_eq!(
            pipeline.pace_emitted_picture(&drained[0], 1_000_000).unwrap(),
            FramePacingDecision::DropLate
        );

        let stats = pipeline.stats();
        assert_eq!(stats.dropped_non_ref_pre_decode, 1);
        assert_eq!(stats.decoded_ref_only_frames, 1);
        assert_eq!(stats.dropped_late_display_frames, 1);
        assert_eq!(stats.budget_overruns_4k60, 1);
        assert_eq!(stats.max_decode_time_us, 19_500);
        assert_eq!(pipeline.pool().total_display_refs(), 0);
        assert_eq!(pipeline.pool().total_dpb_refs(), 0);
        assert_eq!(pipeline.pool().free_count(), pipeline.pool().capacity());
    }

    // 8. Surface cannot be recycled while held by display even after DPB eviction
    #[test]
    fn test_dpb_eviction_respects_live_display_ref_and_present_fence() {
        let mut pool = HwSurfacePool::new(SurfacePoolConfig {
            width: 1280,
            height: 720,
            layout: PixelPlaneLayout::Nv12,
            stride_alignment: 256,
            max_surfaces: 2,
            max_vram_bytes: 32 * 1024 * 1024,
            base_dmabuf_handle: 0x900,
            drm_modifier: 0,
        })
        .expect("pool");
        let mut dpb = DecodedPictureBuffer::new(DpbConfig {
            codec: HwVideoCodec::H264,
            max_dpb_frames: 2,
            max_ref_frames: 1,
            max_num_reorder_frames: 0,
        })
        .expect("dpb");

        // Decode & emit POC 0, keeping its display_ref alive (compositor still scanning out).
        let (s0, f0) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s0).unwrap();
        pool.signal_decode_fence(f0);
        let out0 = dpb
            .insert_picture(
                &mut pool,
                make_meta(s0, f0, 0, 0, PictureSliceType::Idr, ReferenceKind::ShortTerm),
            )
            .unwrap();
        assert_eq!(out0.len(), 1);
        let pic0 = out0[0];

        // Decode POC 1 (evicts POC 0 from DPB because max_ref_frames == 1).
        let (s1, f1) = pool.acquire_decode_surface().unwrap();
        pool.finish_engine_submission(s1).unwrap();
        pool.signal_decode_fence(f1);
        let out1 = dpb
            .insert_picture(
                &mut pool,
                make_meta(s1, f1, 1, 1, PictureSliceType::P, ReferenceKind::ShortTerm),
            )
            .unwrap();
        pool.release_display_ref_and_signal(out1[0].surface).unwrap();

        // POC 0 has dpb_ref_count == 0, but display_ref_count == 1 -> MUST NOT be recycled.
        let info0 = pool.inspect_slot(s0.id).unwrap();
        assert_eq!(info0.dpb_ref_count, 0);
        assert_eq!(info0.display_ref_count, 1);
        assert_eq!(info0.state, SurfaceState::InUse);
        assert_eq!(
            pool.acquire_decode_surface().unwrap_err(),
            HwVideoError::SurfacePoolExhausted
        );

        // Release display ref without signalling present fence -> WaitingOnFence.
        pool.release_display_ref(pic0.surface).unwrap();
        assert_eq!(
            pool.inspect_slot(s0.id).unwrap().state,
            SurfaceState::WaitingOnFence
        );
        assert_eq!(
            pool.acquire_decode_surface().unwrap_err(),
            HwVideoError::SurfacePoolExhausted
        );

        // Signal present fence -> slot 0 is finally Free and acquirable.
        pool.signal_present_fence(pic0.present_fence);
        assert_eq!(pool.inspect_slot(s0.id).unwrap().state, SurfaceState::Free);
        let (reused, _) = pool.acquire_decode_surface().expect("reclaim slot 0");
        assert_eq!(reused.id, s0.id);
    }

    // 9. Config validation bounds & 120 Hz HoldEarly/Present pacing
    #[test]
    fn test_config_validation_and_120hz_present_hold() {
        // Non-power-of-two alignment rejected.
        let mut bad_pool = SurfacePoolConfig::preset_4k60_nv12(4, 128 * 1024 * 1024);
        bad_pool.stride_alignment = 300;
        assert!(matches!(
            HwSurfacePool::new(bad_pool),
            Err(HwVideoError::InvalidConfig(_))
        ));

        // AV1 max_ref_frames > 8 rejected.
        assert!(matches!(
            DecodedPictureBuffer::new(DpbConfig {
                codec: HwVideoCodec::Av1,
                max_dpb_frames: 12,
                max_ref_frames: 9,
                max_num_reorder_frames: 2,
            }),
            Err(HwVideoError::InvalidConfig(_))
        ));

        // 120 Hz pipeline: 8_333 us budget, HoldEarly then Present.
        let mut p120 = HwVideoPipeline4k60::new(
            SurfacePoolConfig::preset_4k60_nv12(4, 128 * 1024 * 1024),
            DpbConfig::standard_4k60(HwVideoCodec::H264),
            RefreshRate::Hz120,
        )
        .expect("120Hz pipeline");
        assert_eq!(p120.frame_budget_us(), 8_333);
        p120.clock_mut().update_audio_clock(200_000, 5_000_000);

        let (s, f) = p120.pool_mut().acquire_decode_surface().unwrap();
        p120.pool_mut().signal_decode_fence(f);
        let mut meta = make_meta(s, f, 0, 0, PictureSliceType::Idr, ReferenceKind::NonReference);
        meta.pts_us = 210_000; // 10ms early > 4.166ms half-vsync at 120Hz
        let _ = p120.commit_decoded_picture(meta, 4_000).unwrap();
        let emitted = p120.drain().unwrap();
        assert_eq!(emitted.len(), 1);
        assert_eq!(
            p120.pace_emitted_picture(&emitted[0], 5_000_000).unwrap(),
            FramePacingDecision::HoldEarly
        );
        // 10ms later -> Present.
        assert_eq!(
            p120.pace_emitted_picture(&emitted[0], 5_010_000).unwrap(),
            FramePacingDecision::Present
        );
        p120.pool_mut()
            .release_display_ref_and_signal(emitted[0].surface)
            .unwrap();
        assert_eq!(p120.stats().held_early_frames, 1);
        assert_eq!(p120.stats().presented_frames, 1);
        assert_eq!(p120.stats().budget_overruns_4k60, 0);
    }
}
