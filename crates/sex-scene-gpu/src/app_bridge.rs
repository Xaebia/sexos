// SPDX-License-Identifier: GPL-3.0-only
//! Zero-Copy GPU Compositor Client Bridge (`AppPresentBridge`).
//!
//! Provides a zero-allocation, `#![no_std]` client-side presentation bridge for
//! applications (`sex-app`) talking to the SexOS tile-binned GPU compositor:
//!
//! - Per-window **dirty-rectangle tracking** with automatic coalescing up to
//!   [`MAX_DIRTY_RECTS`] (`16`) and automatic merge-to-full-damage on overflow.
//! - **Surface backing descriptors** covering capability-shared VRAM handles
//!   ([`GpuCapHandle`]), shared-memory pixel regions, or unbound CPU fallback.
//! - **Frame pacing** sequence numbers and in-flight acknowledgement tracking.
//! - **Fullscreen direct-scanout eligibility** that automatically promotes
//!   opaque fullscreen surfaces (e.g. StreamTube, Kaleidoscope video, games)
//!   to zero-copy scanout and cleanly demotes back to composited presentation
//!   the instant an overlay (SilkBar, popup, notification, Spotlight, PiP/OSD)
//!   appears.

use crate::scene::{GpuCapHandle, PixelFormat, RectI32};
use crate::tiler::REFRESH_RATE_360HZ;

/// Maximum number of disjoint dirty rectangles tracked before coalescing to full damage.
pub const MAX_DIRTY_RECTS: usize = 16;

/// Magic tag identifying a serialized [`PresentPacket`] ("SGPP").
pub const PRESENT_PACKET_MAGIC: u32 = 0x5347_5050;

/// Wire version for [`PresentPacket`].
pub const PRESENT_PACKET_VERSION: u16 = 1;

/// Flag: the entire surface is damaged (either explicitly or via dirty-rect overflow).
pub const PRESENT_FLAG_FULL_DAMAGE: u16 = 1 << 0;

/// Flag: this frame is eligible for zero-copy fullscreen direct scanout.
pub const PRESENT_FLAG_DIRECT_SCANOUT: u16 = 1 << 1;

/// Flag: the surface is guaranteed fully opaque across its bounds.
pub const PRESENT_FLAG_OPAQUE: u16 = 1 << 2;

/// Flag: tear-free VSync pacing requested for this present.
pub const PRESENT_FLAG_VSYNC_TEAR_FREE: u16 = 1 << 3;

/// Flag: the packet carries a valid capability-shared VRAM [`GpuCapHandle`].
pub const PRESENT_FLAG_HAS_VRAM_CAP: u16 = 1 << 4;

/// Flag: the window is currently in fullscreen mode.
pub const PRESENT_FLAG_FULLSCREEN: u16 = 1 << 5;

/// Backing storage bound to a window's present bridge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceBacking {
    /// No GPU or SHM bridge surface bound; callers fall back to CPU presentation.
    #[default]
    Unbound,
    /// Capability-shared VRAM / DMA-BUF / NVDEC / Vulkan surface for zero-copy scanout.
    SharedVram {
        cap: GpuCapHandle,
        format: PixelFormat,
        stride_bytes: u32,
    },
    /// Shared-memory `pixel_region` page (compositor uploads or reads from SHM).
    ShmPixelRegion {
        region_id: u32,
        page: u8,
        format: PixelFormat,
        stride_bytes: u32,
    },
}

impl SurfaceBacking {
    /// Returns `true` if a valid capability-shared VRAM handle is bound.
    #[inline]
    pub const fn is_gpu_vram(self) -> bool {
        matches!(self, Self::SharedVram { cap, .. } if cap.is_valid())
    }

    /// Returns `true` if any surface backing (VRAM or SHM) is bound.
    #[inline]
    pub const fn is_bound(self) -> bool {
        !matches!(self, Self::Unbound)
    }

    /// Extract the capability-shared VRAM handle, if bound and valid.
    #[inline]
    pub const fn vram_cap(self) -> Option<GpuCapHandle> {
        match self {
            Self::SharedVram { cap, .. } if cap.is_valid() => Some(cap),
            _ => None,
        }
    }
}

/// Bitmask of compositor overlays currently visible above a fullscreen window.
///
/// Any active bit disqualifies direct scanout and forces clean demotion back
/// to the tile-binned GPU compositor until all overlays are dismissed.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OverlayState(u32);

impl OverlayState {
    /// No overlays visible; screen is unobstructed.
    pub const NONE: Self = Self(0);
    /// Top SilkBar / status bar is revealed.
    pub const SILK_BAR: Self = Self(1 << 0);
    /// Popup menu, context menu, tooltip, or modal sheet is open.
    pub const POPUP: Self = Self(1 << 1);
    /// Notification toast / banner is visible.
    pub const NOTIFICATION: Self = Self(1 << 2);
    /// Voyeur / Spotlight launcher overlay is open.
    pub const SPOTLIGHT: Self = Self(1 << 3);
    /// Picture-in-Picture or another floating window sits above this window.
    pub const PIP_OR_WINDOW: Self = Self(1 << 4);
    /// IME candidate window or volume/brightness OSD is visible.
    pub const IME_OR_OSD: Self = Self(1 << 5);

    /// Construct from raw bitmask.
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Raw bitmask value.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no overlays are present.
    #[inline]
    pub const fn is_clear(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when at least one overlay is present.
    #[inline]
    pub const fn has_any(self) -> bool {
        self.0 != 0
    }

    /// Returns `true` if all bits in `other` are set.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combine two overlay masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Remove `other`'s bits from `self`.
    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Set overlay bits in place.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clear overlay bits in place.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }
}

/// Current direct-scanout eligibility status for a window surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DirectScanoutStatus {
    /// Promoted to zero-copy fullscreen direct scanout (bypasses compositor copy).
    Active,
    /// No surface is bound to the GPU bridge.
    #[default]
    NotBound,
    /// Window is not in fullscreen mode.
    NotFullscreen,
    /// Surface is translucent or has rounded corners requiring alpha blending.
    NotOpaque,
    /// Surface backing is not a valid zero-copy VRAM scanout handle.
    FormatUnsupported,
    /// One or more compositor overlays (SilkBar, popup, etc.) sit above the surface.
    OverlayPresent(OverlayState),
    /// Surface bounds do not match output display dimensions 1:1 at `(0, 0)`.
    ScaleOrTransformMismatch,
}

impl DirectScanoutStatus {
    /// Returns `true` if direct scanout is currently active.
    #[inline]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Result of re-evaluating fullscreen direct-scanout eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DirectScanoutTransition {
    /// Direct scanout state did not change (`true` = still active, `false` = still composited).
    Unchanged(bool),
    /// Window was promoted from composited presentation to zero-copy direct scanout.
    Promoted,
    /// Window was demoted from direct scanout back to composited presentation for `reason`.
    Demoted(DirectScanoutStatus),
}

/// Bounding union of two non-empty rectangles (overflow-safe across full `i32`/`u32` range).
#[inline]
fn union_rect(a: RectI32, b: RectI32) -> RectI32 {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let ax0 = a.x as i64;
    let ay0 = a.y as i64;
    let ax1 = ax0 + (a.w as i64);
    let ay1 = ay0 + (a.h as i64);
    let bx0 = b.x as i64;
    let by0 = b.y as i64;
    let bx1 = bx0 + (b.w as i64);
    let by1 = by0 + (b.h as i64);

    let x0 = if ax0 < bx0 { ax0 } else { bx0 };
    let y0 = if ay0 < by0 { ay0 } else { by0 };
    let x1 = if ax1 > bx1 { ax1 } else { bx1 };
    let y1 = if ay1 > by1 { ay1 } else { by1 };
    let dw = (x1 - x0).min(u32::MAX as i64) as u32;
    let dh = (y1 - y0).min(u32::MAX as i64) as u32;
    RectI32 {
        x: x0 as i32,
        y: y0 as i32,
        w: dw,
        h: dh,
    }
}

/// Returns `true` if `a` and `b` overlap or share a collinear flush edge
/// (so coalescing them introduces zero wasted bounding area).
#[inline]
fn should_coalesce_edges(
    ax0: i64,
    ay0: i64,
    ax1: i64,
    ay1: i64,
    bx0: i64,
    by0: i64,
    bx1: i64,
    by1: i64,
) -> bool {
    // Overlap test.
    if ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1 {
        return true;
    }
    // Vertically adjacent with identical horizontal span.
    if ax0 == bx0 && ax1 == bx1 && (ay1 == by0 || by1 == ay0) {
        return true;
    }
    // Horizontally adjacent with identical vertical span.
    if ay0 == by0 && ay1 == by1 && (ax1 == bx0 || bx1 == ax0) {
        return true;
    }
    false
}

/// Zero-allocation summary of damaged regions for a single presented frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageSummary {
    /// `true` when the entire surface must be considered damaged.
    pub full_damage: bool,
    /// Number of valid entries in [`Self::rects`] (`0..=MAX_DIRTY_RECTS`).
    pub rect_count: u8,
    /// Fixed-size inline array of coalesced dirty rectangles.
    pub rects: [RectI32; MAX_DIRTY_RECTS],
    /// Tight bounding box enclosing all dirty rectangles (`EMPTY` if no damage).
    pub bounding_rect: RectI32,
    /// Total damaged pixel count (clamped to `surface_pixels`).
    pub damaged_pixels: u64,
    /// Total pixel count of the surface (`width * height`).
    pub surface_pixels: u64,
}

impl DamageSummary {
    /// Slice of active dirty rectangles for this frame.
    #[inline]
    pub fn dirty_rects(&self) -> &[RectI32] {
        &self.rects[..(self.rect_count as usize).min(MAX_DIRTY_RECTS)]
    }

    /// Returns `true` if any pixel was marked dirty.
    #[inline]
    pub const fn has_damage(&self) -> bool {
        self.full_damage || self.rect_count > 0
    }

    /// Damaged surface ratio in basis points (`0..=10_000`, where `10_000` = 100%).
    #[inline]
    pub const fn damage_ratio_bps(&self) -> u32 {
        if self.surface_pixels == 0 {
            return 0;
        }
        if self.full_damage {
            return 10_000;
        }
        let bps = self
            .damaged_pixels
            .saturating_mul(10_000)
            / self.surface_pixels;
        if bps > 10_000 {
            10_000
        } else {
            bps as u32
        }
    }
}

/// Zero-allocation per-window dirty-rectangle tracker with automatic coalescing
/// up to [`MAX_DIRTY_RECTS`] (`16`) and overflow fallback to full damage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRectTracker {
    bounds: RectI32,
    rects: [RectI32; MAX_DIRTY_RECTS],
    count: u8,
    full_damage: bool,
    coalesced_merges: u32,
    overflow_count: u32,
}

impl DirtyRectTracker {
    /// Create a new dirty-rect tracker for a surface of `width × height` pixels.
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            bounds: RectI32::new(0, 0, width, height),
            rects: [RectI32::EMPTY; MAX_DIRTY_RECTS],
            count: 0,
            full_damage: false,
            coalesced_merges: 0,
            overflow_count: 0,
        }
    }

    /// Current surface bounds `(0, 0, width, height)`.
    #[inline]
    pub const fn bounds(&self) -> RectI32 {
        self.bounds
    }

    /// Resize the tracked surface and mark full damage.
    #[inline]
    pub fn resize(&mut self, width: u32, height: u32) {
        self.bounds = RectI32::new(0, 0, width, height);
        self.mark_full_damage();
    }

    /// Mark the entire surface as damaged.
    #[inline]
    pub fn mark_full_damage(&mut self) {
        self.full_damage = true;
        self.count = 0;
    }

    /// Clear all recorded damage (typically after emitting a [`PresentPacket`]).
    #[inline]
    pub fn clear(&mut self) {
        self.full_damage = false;
        self.count = 0;
    }

    /// Returns `true` if no damage has been recorded since the last clear.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        !self.full_damage && self.count == 0
    }

    /// Returns `true` if the entire surface is marked damaged.
    #[inline]
    pub const fn is_full_damage(&self) -> bool {
        self.full_damage
    }

    /// Number of stored coalesced dirty rectangles (`0` when `full_damage` or empty).
    #[inline]
    pub const fn count(&self) -> usize {
        self.count as usize
    }

    /// Slice of currently tracked dirty rectangles.
    #[inline]
    pub fn rects(&self) -> &[RectI32] {
        &self.rects[..(self.count as usize).min(MAX_DIRTY_RECTS)]
    }

    /// Total number of coalescing merges performed over this tracker's lifetime.
    #[inline]
    pub const fn coalesced_merges(&self) -> u32 {
        self.coalesced_merges
    }

    /// Total number of overflows that promoted to full damage.
    #[inline]
    pub const fn overflow_count(&self) -> u32 {
        self.overflow_count
    }

    /// Record a dirty rectangle in window-local coordinates.
    ///
    /// Automatically clips to surface bounds, coalesces overlapping or flush
    /// edge-adjacent rectangles transitively, and promotes to full damage if
    /// more than [`MAX_DIRTY_RECTS`] disjoint rectangles accumulate.
    pub fn add_rect(&mut self, rect: RectI32) {
        if self.full_damage || rect.is_empty() || self.bounds.is_empty() {
            return;
        }
        let bw = self.bounds.w as i64;
        let bh = self.bounds.h as i64;
        let mut cx0 = (rect.x as i64).max(0);
        let mut cy0 = (rect.y as i64).max(0);
        let mut cx1 = ((rect.x as i64) + (rect.w as i64)).min(bw);
        let mut cy1 = ((rect.y as i64) + (rect.h as i64)).min(bh);
        if cx1 <= cx0 || cy1 <= cy0 {
            return;
        }
        if cx0 == 0 && cy0 == 0 && cx1 == bw && cy1 == bh {
            self.mark_full_damage();
            return;
        }

        let mut n = self.count as usize;
        if n == 0 {
            self.rects[0] = RectI32 {
                x: cx0 as i32,
                y: cy0 as i32,
                w: (cx1 - cx0) as u32,
                h: (cy1 - cy0) as u32,
            };
            self.count = 1;
            return;
        }

        // Fast check: already fully covered by an existing dirty rect.
        let mut i = 0usize;
        while i < n {
            let e = self.rects[i];
            let ex0 = e.x as i64;
            let ey0 = e.y as i64;
            let ex1 = ex0 + (e.w as i64);
            let ey1 = ey0 + (e.h as i64);
            if ex0 <= cx0 && ey0 <= cy0 && ex1 >= cx1 && ey1 >= cy1 {
                return;
            }
            i += 1;
        }

        // Transitive coalescing loop: merge overlapping or flush edge-adjacent rects.
        loop {
            let mut merged_any = false;
            let mut idx = 0usize;
            while idx < n {
                let existing = self.rects[idx];
                let ex0 = existing.x as i64;
                let ey0 = existing.y as i64;
                let ex1 = ex0 + (existing.w as i64);
                let ey1 = ey0 + (existing.h as i64);
                if should_coalesce_edges(cx0, cy0, cx1, cy1, ex0, ey0, ex1, ey1) {
                    if ex0 < cx0 {
                        cx0 = ex0;
                    }
                    if ey0 < cy0 {
                        cy0 = ey0;
                    }
                    if ex1 > cx1 {
                        cx1 = ex1;
                    }
                    if ey1 > cy1 {
                        cy1 = ey1;
                    }
                    // Swap-remove `idx` so no shifting allocation occurs.
                    n -= 1;
                    if idx < n {
                        self.rects[idx] = self.rects[n];
                    }
                    self.rects[n] = RectI32::EMPTY;
                    self.coalesced_merges = self.coalesced_merges.saturating_add(1);
                    merged_any = true;
                } else {
                    idx += 1;
                }
            }
            if !merged_any {
                break;
            }
        }
        self.count = n as u8;

        if cx0 == 0 && cy0 == 0 && cx1 == bw && cy1 == bh {
            self.mark_full_damage();
            return;
        }

        if n < MAX_DIRTY_RECTS {
            self.rects[n] = RectI32 {
                x: cx0 as i32,
                y: cy0 as i32,
                w: (cx1 - cx0) as u32,
                h: (cy1 - cy0) as u32,
            };
            self.count = (n + 1) as u8;
        } else {
            // Overflow past MAX_DIRTY_RECTS: cleanly coalesce to full-surface damage.
            self.overflow_count = self.overflow_count.saturating_add(1);
            self.mark_full_damage();
        }
    }

    /// Build a zero-allocation [`DamageSummary`] snapshot of current damage.
    pub fn summary(&self) -> DamageSummary {
        let surface_pixels = self.bounds.area();
        let mut out_rects = [RectI32::EMPTY; MAX_DIRTY_RECTS];

        if self.full_damage {
            let rect_count = if self.bounds.is_empty() {
                0
            } else {
                out_rects[0] = self.bounds;
                1
            };
            return DamageSummary {
                full_damage: true,
                rect_count,
                rects: out_rects,
                bounding_rect: self.bounds,
                damaged_pixels: surface_pixels,
                surface_pixels,
            };
        }

        let n = (self.count as usize).min(MAX_DIRTY_RECTS);
        let mut bbox = RectI32::EMPTY;
        let mut pixels = 0u64;
        let mut i = 0usize;
        while i < n {
            let r = self.rects[i];
            out_rects[i] = r;
            bbox = union_rect(bbox, r);
            pixels = pixels.saturating_add(r.area());
            i += 1;
        }
        if pixels > surface_pixels {
            pixels = surface_pixels;
        }

        DamageSummary {
            full_damage: false,
            rect_count: n as u8,
            rects: out_rects,
            bounding_rect: bbox,
            damaged_pixels: pixels,
            surface_pixels,
        }
    }
}

/// Zero-allocation frame pacing state for monotonic presentation sequencing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramePacing {
    /// Monotonically increasing frame sequence number emitted by the client.
    pub sequence: u64,
    /// Last frame sequence acknowledged as scanned out / composited.
    pub completed_sequence: u64,
    /// Target display refresh rate in Hz (e.g. 60, 144, 360).
    pub target_refresh_hz: u32,
    /// Timestamp (in monotonic ticks) of the most recent present emission.
    pub last_present_ticks: u64,
    /// Count of frames skipped/dropped due to backpressure.
    pub dropped_frames: u32,
    /// Request tear-free VSync pacing.
    pub vsync_tear_free: bool,
}

impl FramePacing {
    /// Construct initial frame pacing state targeting `target_refresh_hz`.
    #[inline]
    pub const fn new(target_refresh_hz: u32) -> Self {
        let hz = if target_refresh_hz == 0 {
            60
        } else {
            target_refresh_hz
        };
        Self {
            sequence: 0,
            completed_sequence: 0,
            target_refresh_hz: hz,
            last_present_ticks: 0,
            dropped_frames: 0,
            vsync_tear_free: true,
        }
    }

    /// Number of presented frames not yet acknowledged by the compositor.
    #[inline]
    pub const fn in_flight(&self) -> u64 {
        self.sequence.saturating_sub(self.completed_sequence)
    }

    /// Target frame budget in nanoseconds for `target_refresh_hz`.
    #[inline]
    pub const fn frame_budget_ns(&self) -> u64 {
        let hz = if self.target_refresh_hz == 0 {
            60
        } else {
            self.target_refresh_hz
        };
        1_000_000_000 / hz as u64
    }

    /// Advance the frame sequence and record the presentation timestamp.
    #[inline]
    pub fn next_frame(&mut self, now_ticks: u64) -> u64 {
        self.sequence = self.sequence.wrapping_add(1).max(1);
        self.last_present_ticks = now_ticks;
        self.sequence
    }

    /// Record compositor completion up to `sequence`.
    #[inline]
    pub fn acknowledge(&mut self, sequence: u64) {
        if sequence > self.completed_sequence && sequence <= self.sequence {
            self.completed_sequence = sequence;
        }
    }

    /// Record a skipped/dropped frame.
    #[inline]
    pub fn record_drop(&mut self) {
        self.dropped_frames = self.dropped_frames.saturating_add(1);
    }
}

/// Zero-allocation presentation packet emitted by [`AppPresentBridge`] on every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentPacket {
    pub magic: u32,
    pub version: u16,
    pub flags: u16,
    pub window_id: u32,
    pub surface_id: u64,
    pub sequence: u64,
    pub timestamp_ticks: u64,
    pub surface_width: u32,
    pub surface_height: u32,
    pub backing: SurfaceBacking,
    pub scanout_status: DirectScanoutStatus,
    pub damage: DamageSummary,
}

impl PresentPacket {
    /// Returns `true` if this packet is promoted to zero-copy fullscreen direct scanout.
    #[inline]
    pub const fn is_direct_scanout(&self) -> bool {
        (self.flags & PRESENT_FLAG_DIRECT_SCANOUT) != 0
    }

    /// Returns `true` if this packet carries full-surface damage.
    #[inline]
    pub const fn is_full_damage(&self) -> bool {
        (self.flags & PRESENT_FLAG_FULL_DAMAGE) != 0
    }

    /// Returns `true` if the packet carries any damaged region.
    #[inline]
    pub const fn has_damage(&self) -> bool {
        self.damage.has_damage()
    }

    /// Active dirty rectangles for this frame.
    #[inline]
    pub fn dirty_rects(&self) -> &[RectI32] {
        self.damage.dirty_rects()
    }

    /// Capability-shared VRAM handle carried by this packet, if any.
    #[inline]
    pub const fn vram_cap(&self) -> Option<GpuCapHandle> {
        self.backing.vram_cap()
    }
}

/// Per-window zero-allocation client bridge to the SexOS GPU compositor.
#[derive(Clone, Copy, Debug)]
pub struct AppPresentBridge {
    window_id: u32,
    surface_id: u64,
    backing: SurfaceBacking,
    window_bounds: RectI32,
    output_width: u32,
    output_height: u32,
    fullscreen: bool,
    opaque: bool,
    has_rounded_corners: bool,
    overlays: OverlayState,
    scanout_active: bool,
    scanout_status: DirectScanoutStatus,
    scanout_promotions: u32,
    scanout_demotions: u32,
    dirty: DirtyRectTracker,
    pacing: FramePacing,
}

impl AppPresentBridge {
    /// Create a new unbound presentation bridge for a window of `width × height` pixels.
    #[inline]
    pub const fn new(window_id: u32, surface_id: u64, width: u32, height: u32) -> Self {
        Self {
            window_id,
            surface_id,
            backing: SurfaceBacking::Unbound,
            window_bounds: RectI32::new(0, 0, width, height),
            output_width: 0,
            output_height: 0,
            fullscreen: false,
            opaque: true,
            has_rounded_corners: false,
            overlays: OverlayState::NONE,
            scanout_active: false,
            scanout_status: DirectScanoutStatus::NotBound,
            scanout_promotions: 0,
            scanout_demotions: 0,
            dirty: DirtyRectTracker::new(width, height),
            pacing: FramePacing::new(REFRESH_RATE_360HZ),
        }
    }

    /// Bind a capability-shared VRAM surface for zero-copy GPU presentation / direct scanout.
    pub fn bind_vram_surface(
        &mut self,
        cap: GpuCapHandle,
        format: PixelFormat,
        stride_bytes: u32,
    ) -> DirectScanoutTransition {
        self.backing = SurfaceBacking::SharedVram {
            cap,
            format,
            stride_bytes,
        };
        self.dirty.mark_full_damage();
        self.evaluate_direct_scanout()
    }

    /// Bind a shared-memory `pixel_region` surface.
    pub fn bind_shm_surface(
        &mut self,
        region_id: u32,
        page: u8,
        format: PixelFormat,
        stride_bytes: u32,
    ) -> DirectScanoutTransition {
        self.backing = SurfaceBacking::ShmPixelRegion {
            region_id,
            page,
            format,
            stride_bytes,
        };
        self.dirty.mark_full_damage();
        self.evaluate_direct_scanout()
    }

    /// Unbind the GPU/SHM surface, returning to CPU fallback mode.
    pub fn unbind(&mut self) -> DirectScanoutTransition {
        self.backing = SurfaceBacking::Unbound;
        self.evaluate_direct_scanout()
    }

    /// Returns `true` when a valid capability-shared VRAM handle is bound.
    #[inline]
    pub const fn is_gpu_bound(&self) -> bool {
        self.backing.is_gpu_vram()
    }

    /// Returns `true` when any surface (VRAM or SHM) is bound.
    #[inline]
    pub const fn is_bound(&self) -> bool {
        self.backing.is_bound()
    }

    /// Current surface backing descriptor.
    #[inline]
    pub const fn backing(&self) -> SurfaceBacking {
        self.backing
    }

    /// Window identifier.
    #[inline]
    pub const fn window_id(&self) -> u32 {
        self.window_id
    }

    /// Surface identifier.
    #[inline]
    pub const fn surface_id(&self) -> u64 {
        self.surface_id
    }

    /// Current window bounds in screen space.
    #[inline]
    pub const fn window_bounds(&self) -> RectI32 {
        self.window_bounds
    }

    /// Configure the display output dimensions used to validate 1:1 fullscreen direct scanout.
    pub fn set_output_dimensions(
        &mut self,
        width: u32,
        height: u32,
    ) -> DirectScanoutTransition {
        self.output_width = width;
        self.output_height = height;
        self.evaluate_direct_scanout()
    }

    /// Update the window's screen-space bounds. Resizing marks full damage.
    pub fn set_window_bounds(&mut self, bounds: RectI32) -> DirectScanoutTransition {
        let resized = bounds.w != self.window_bounds.w || bounds.h != self.window_bounds.h;
        self.window_bounds = bounds;
        if resized {
            self.dirty.resize(bounds.w, bounds.h);
        }
        self.evaluate_direct_scanout()
    }

    /// Resize the window surface in place (keeping origin `(x, y)`).
    pub fn resize(&mut self, width: u32, height: u32) -> DirectScanoutTransition {
        let bounds = RectI32::new(self.window_bounds.x, self.window_bounds.y, width, height);
        self.set_window_bounds(bounds)
    }

    /// Toggle fullscreen state and re-evaluate direct-scanout eligibility.
    pub fn set_fullscreen(&mut self, fullscreen: bool) -> DirectScanoutTransition {
        self.fullscreen = fullscreen;
        if fullscreen && self.output_width > 0 && self.output_height > 0 {
            let fs_bounds = RectI32::new(0, 0, self.output_width, self.output_height);
            if self.window_bounds != fs_bounds {
                self.window_bounds = fs_bounds;
                self.dirty.resize(self.output_width, self.output_height);
            }
        }
        self.evaluate_direct_scanout()
    }

    /// Mark whether the window surface is fully opaque.
    pub fn set_opaque(&mut self, opaque: bool) -> DirectScanoutTransition {
        self.opaque = opaque;
        self.evaluate_direct_scanout()
    }

    /// Mark whether the window surface uses rounded corners (disqualifies direct scanout).
    pub fn set_rounded_corners(&mut self, rounded: bool) -> DirectScanoutTransition {
        self.has_rounded_corners = rounded;
        self.evaluate_direct_scanout()
    }

    /// Replace the active compositor overlay mask (e.g. SilkBar / popup / notification).
    pub fn set_overlays(&mut self, overlays: OverlayState) -> DirectScanoutTransition {
        self.overlays = overlays;
        self.evaluate_direct_scanout()
    }

    /// Reveal one or more overlays above this surface (cleanly demotes direct scanout).
    pub fn show_overlay(&mut self, overlay: OverlayState) -> DirectScanoutTransition {
        self.overlays.insert(overlay);
        self.evaluate_direct_scanout()
    }

    /// Dismiss one or more overlays (re-promotes to direct scanout if eligible).
    pub fn hide_overlay(&mut self, overlay: OverlayState) -> DirectScanoutTransition {
        self.overlays.remove(overlay);
        self.evaluate_direct_scanout()
    }

    /// Current active overlay mask.
    #[inline]
    pub const fn overlays(&self) -> OverlayState {
        self.overlays
    }

    /// Configure target refresh rate for frame pacing.
    #[inline]
    pub fn set_target_refresh_hz(&mut self, hz: u32) {
        self.pacing.target_refresh_hz = if hz == 0 { 60 } else { hz };
    }

    /// Configure VSync tear-free pacing preference.
    #[inline]
    pub fn set_vsync_tear_free(&mut self, tear_free: bool) {
        self.pacing.vsync_tear_free = tear_free;
    }

    /// Record a damaged rectangle in window-local coordinates.
    #[inline]
    pub fn mark_dirty(&mut self, rect: RectI32) {
        self.dirty.add_rect(rect);
    }

    /// Mark the entire window surface as damaged.
    #[inline]
    pub fn mark_full_damage(&mut self) {
        self.dirty.mark_full_damage();
    }

    /// Re-evaluate fullscreen direct-scanout eligibility and record any promotion/demotion.
    pub fn evaluate_direct_scanout(&mut self) -> DirectScanoutTransition {
        let new_status = match self.backing {
            SurfaceBacking::Unbound => DirectScanoutStatus::NotBound,
            SurfaceBacking::ShmPixelRegion { .. } => DirectScanoutStatus::FormatUnsupported,
            SurfaceBacking::SharedVram { cap, .. } if !cap.is_valid() => {
                DirectScanoutStatus::FormatUnsupported
            }
            SurfaceBacking::SharedVram { .. } => {
                if !self.fullscreen {
                    DirectScanoutStatus::NotFullscreen
                } else if !self.opaque || self.has_rounded_corners {
                    DirectScanoutStatus::NotOpaque
                } else if self.overlays.has_any() {
                    DirectScanoutStatus::OverlayPresent(self.overlays)
                } else if self.output_width == 0
                    || self.output_height == 0
                    || self.window_bounds.x != 0
                    || self.window_bounds.y != 0
                    || self.window_bounds.w != self.output_width
                    || self.window_bounds.h != self.output_height
                {
                    DirectScanoutStatus::ScaleOrTransformMismatch
                } else {
                    DirectScanoutStatus::Active
                }
            }
        };

        let was_active = self.scanout_active;
        let now_active = new_status.is_active();
        self.scanout_status = new_status;
        self.scanout_active = now_active;

        match (was_active, now_active) {
            (false, true) => {
                self.scanout_promotions = self.scanout_promotions.saturating_add(1);
                DirectScanoutTransition::Promoted
            }
            (true, false) => {
                self.scanout_demotions = self.scanout_demotions.saturating_add(1);
                // Ensure the compositor repaints the full surface cleanly after demotion.
                self.dirty.mark_full_damage();
                DirectScanoutTransition::Demoted(new_status)
            }
            _ => DirectScanoutTransition::Unchanged(now_active),
        }
    }

    /// Emit a zero-allocation [`PresentPacket`] for the current frame and reset
    /// the dirty-rectangle tracker for the next frame.
    pub fn begin_present(&mut self, now_ticks: u64) -> PresentPacket {
        let _ = self.evaluate_direct_scanout();
        let sequence = self.pacing.next_frame(now_ticks);
        let damage = self.dirty.summary();
        self.dirty.clear();

        let mut flags = 0u16;
        if damage.full_damage {
            flags |= PRESENT_FLAG_FULL_DAMAGE;
        }
        if self.scanout_active {
            flags |= PRESENT_FLAG_DIRECT_SCANOUT;
        }
        if self.opaque && !self.has_rounded_corners {
            flags |= PRESENT_FLAG_OPAQUE;
        }
        if self.pacing.vsync_tear_free {
            flags |= PRESENT_FLAG_VSYNC_TEAR_FREE;
        }
        if self.backing.is_gpu_vram() {
            flags |= PRESENT_FLAG_HAS_VRAM_CAP;
        }
        if self.fullscreen {
            flags |= PRESENT_FLAG_FULLSCREEN;
        }

        PresentPacket {
            magic: PRESENT_PACKET_MAGIC,
            version: PRESENT_PACKET_VERSION,
            flags,
            window_id: self.window_id,
            surface_id: self.surface_id,
            sequence,
            timestamp_ticks: now_ticks,
            surface_width: self.window_bounds.w,
            surface_height: self.window_bounds.h,
            backing: self.backing,
            scanout_status: self.scanout_status,
            damage,
        }
    }

    /// Acknowledge completion of a presented frame sequence from the compositor.
    #[inline]
    pub fn acknowledge_present(&mut self, sequence: u64) {
        self.pacing.acknowledge(sequence);
    }

    /// Current monotonic frame sequence number.
    #[inline]
    pub const fn sequence(&self) -> u64 {
        self.pacing.sequence
    }

    /// Returns `true` if fullscreen direct scanout is currently active.
    #[inline]
    pub const fn is_direct_scanout_active(&self) -> bool {
        self.scanout_active
    }

    /// Current direct-scanout eligibility status.
    #[inline]
    pub const fn scanout_status(&self) -> DirectScanoutStatus {
        self.scanout_status
    }

    /// Number of times this bridge was promoted to direct scanout.
    #[inline]
    pub const fn scanout_promotions(&self) -> u32 {
        self.scanout_promotions
    }

    /// Number of times this bridge was demoted from direct scanout.
    #[inline]
    pub const fn scanout_demotions(&self) -> u32 {
        self.scanout_demotions
    }

    /// Current frame pacing state.
    #[inline]
    pub const fn pacing(&self) -> FramePacing {
        self.pacing
    }

    /// Inspect the underlying dirty-rectangle tracker.
    #[inline]
    pub const fn dirty_tracker(&self) -> &DirtyRectTracker {
        &self.dirty
    }
}
