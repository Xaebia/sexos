// SPDX-License-Identifier: GPL-3.0-only
//! Zero-copy GPU compositor presentation bridge for `sex-app` windows.
//!
//! Wraps [`sex_scene_gpu::app_bridge::AppPresentBridge`] with automatic,
//! graceful fallback to the existing CPU `pixel_region` surface present path
//! whenever GPU scene-graph / VRAM presentation is not bound (ensuring zero
//! regressions on QEMU or non-GPU boots).

pub use sex_scene_gpu::app_bridge::{
    AppPresentBridge, DamageSummary, DirectScanoutStatus, DirectScanoutTransition,
    DirtyRectTracker, FramePacing, OverlayState, PresentPacket, SurfaceBacking, MAX_DIRTY_RECTS,
    PRESENT_FLAG_DIRECT_SCANOUT, PRESENT_FLAG_FULLSCREEN, PRESENT_FLAG_FULL_DAMAGE,
    PRESENT_FLAG_HAS_VRAM_CAP, PRESENT_FLAG_OPAQUE, PRESENT_FLAG_VSYNC_TEAR_FREE,
    PRESENT_PACKET_MAGIC, PRESENT_PACKET_VERSION,
};
pub use sex_scene_gpu::scene::{GpuCapHandle, PixelFormat, RectI32};

/// Presentation path selected for a single window frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentPath {
    /// Zero-copy fullscreen direct scanout (bypasses compositor copy).
    GpuDirectScanout(PresentPacket),
    /// Capability-shared VRAM GPU compositor present with coalesced dirty rects.
    GpuComposited(PresentPacket),
    /// Graceful fallback to the existing CPU `pixel_region` present path.
    CpuFallback { width: usize, height: usize },
}

impl PresentPath {
    /// Returns `true` if this frame used the zero-copy fullscreen direct-scanout path.
    #[inline]
    pub const fn is_direct_scanout(&self) -> bool {
        matches!(self, Self::GpuDirectScanout(_))
    }

    /// Returns `true` if this frame used any GPU presentation path.
    #[inline]
    pub const fn is_gpu(&self) -> bool {
        matches!(self, Self::GpuDirectScanout(_) | Self::GpuComposited(_))
    }

    /// Returns `true` if this frame fell back to the CPU `pixel_region` path.
    #[inline]
    pub const fn is_cpu_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback { .. })
    }

    /// Extract the emitted [`PresentPacket`] when a GPU path was taken.
    #[inline]
    pub const fn packet(&self) -> Option<&PresentPacket> {
        match self {
            Self::GpuDirectScanout(pkt) | Self::GpuComposited(pkt) => Some(pkt),
            Self::CpuFallback { .. } => None,
        }
    }
}

/// Per-window GPU presentation controller owned by [`crate::Window`].
///
/// Starts unbound so every existing application continues using the CPU
/// `pixel_region` path unchanged until a capability-shared VRAM surface is
/// explicitly bound.
#[derive(Clone, Copy, Debug)]
pub struct GpuPresenter {
    bridge: AppPresentBridge,
    last_packet: Option<PresentPacket>,
    gpu_presents: u64,
    direct_scanout_presents: u64,
    cpu_fallbacks: u64,
}

impl GpuPresenter {
    /// Create a new unbound presenter for a window of `width × height` pixels.
    #[inline]
    pub const fn new(window_id: u32, surface_id: u64, width: u32, height: u32) -> Self {
        Self {
            bridge: AppPresentBridge::new(window_id, surface_id, width, height),
            last_packet: None,
            gpu_presents: 0,
            direct_scanout_presents: 0,
            cpu_fallbacks: 0,
        }
    }

    /// Bind a capability-shared VRAM surface, enabling zero-copy GPU presentation.
    #[inline]
    pub fn bind_vram_surface(
        &mut self,
        cap: GpuCapHandle,
        format: PixelFormat,
        stride_bytes: u32,
    ) -> DirectScanoutTransition {
        self.bridge.bind_vram_surface(cap, format, stride_bytes)
    }

    /// Unbind the GPU surface and return to graceful CPU `pixel_region` fallback.
    #[inline]
    pub fn unbind(&mut self) -> DirectScanoutTransition {
        self.bridge.unbind()
    }

    /// Returns `true` when a valid capability-shared VRAM surface is bound.
    #[inline]
    pub const fn is_gpu_bound(&self) -> bool {
        self.bridge.is_gpu_bound()
    }

    /// Record a dirty rectangle in window-local pixel coordinates.
    #[inline]
    pub fn mark_dirty(&mut self, rect: RectI32) {
        self.bridge.mark_dirty(rect);
    }

    /// Mark the entire surface damaged for the next present.
    #[inline]
    pub fn mark_full_damage(&mut self) {
        self.bridge.mark_full_damage();
    }

    /// Notify the presenter that the window was resized.
    #[inline]
    pub fn on_resize(&mut self, width: u32, height: u32) -> DirectScanoutTransition {
        self.bridge.resize(width, height)
    }

    /// Configure display output dimensions for 1:1 fullscreen direct-scanout checks.
    #[inline]
    pub fn set_output_dimensions(&mut self, width: u32, height: u32) -> DirectScanoutTransition {
        self.bridge.set_output_dimensions(width, height)
    }

    /// Set fullscreen state and re-evaluate direct-scanout eligibility.
    #[inline]
    pub fn set_fullscreen(&mut self, fullscreen: bool) -> DirectScanoutTransition {
        self.bridge.set_fullscreen(fullscreen)
    }

    /// Set surface opacity and re-evaluate direct-scanout eligibility.
    #[inline]
    pub fn set_opaque(&mut self, opaque: bool) -> DirectScanoutTransition {
        self.bridge.set_opaque(opaque)
    }

    /// Replace the compositor overlay mask (SilkBar, popup, notification, etc.).
    #[inline]
    pub fn set_overlays(&mut self, overlays: OverlayState) -> DirectScanoutTransition {
        self.bridge.set_overlays(overlays)
    }

    /// Reveal an overlay above this window (cleanly demotes direct scanout if active).
    #[inline]
    pub fn show_overlay(&mut self, overlay: OverlayState) -> DirectScanoutTransition {
        self.bridge.show_overlay(overlay)
    }

    /// Dismiss an overlay above this window (re-promotes direct scanout if eligible).
    #[inline]
    pub fn hide_overlay(&mut self, overlay: OverlayState) -> DirectScanoutTransition {
        self.bridge.hide_overlay(overlay)
    }

    /// Prepare a frame for presentation with zero heap allocations.
    ///
    /// When no GPU VRAM surface is bound, returns [`PresentPath::CpuFallback`] so
    /// [`crate::Window`] executes its existing `pixel_region` path unchanged.
    /// When bound, emits a [`PresentPacket`] tagged for either zero-copy
    /// [`PresentPath::GpuDirectScanout`] or [`PresentPath::GpuComposited`].
    pub fn prepare_present(
        &mut self,
        width: usize,
        height: usize,
        now_ticks: u64,
    ) -> PresentPath {
        if !self.bridge.is_gpu_bound() {
            self.cpu_fallbacks = self.cpu_fallbacks.saturating_add(1);
            return PresentPath::CpuFallback { width, height };
        }

        let w = width.min(u32::MAX as usize) as u32;
        let h = height.min(u32::MAX as usize) as u32;
        let bounds = self.bridge.window_bounds();
        if bounds.w != w || bounds.h != h {
            let _ = self.bridge.resize(w, h);
        }

        let packet = self.bridge.begin_present(now_ticks);
        self.last_packet = Some(packet);
        self.gpu_presents = self.gpu_presents.saturating_add(1);

        if packet.is_direct_scanout() {
            self.direct_scanout_presents = self.direct_scanout_presents.saturating_add(1);
            PresentPath::GpuDirectScanout(packet)
        } else {
            PresentPath::GpuComposited(packet)
        }
    }

    /// Acknowledge completion of a presented GPU frame sequence.
    #[inline]
    pub fn acknowledge_present(&mut self, sequence: u64) {
        self.bridge.acknowledge_present(sequence);
    }

    /// Most recent GPU [`PresentPacket`] emitted, if any.
    #[inline]
    pub const fn last_packet(&self) -> Option<PresentPacket> {
        self.last_packet
    }

    /// Underlying [`AppPresentBridge`].
    #[inline]
    pub const fn bridge(&self) -> &AppPresentBridge {
        &self.bridge
    }

    /// Mutable access to the underlying [`AppPresentBridge`].
    #[inline]
    pub fn bridge_mut(&mut self) -> &mut AppPresentBridge {
        &mut self.bridge
    }

    /// Total frames presented through the GPU path.
    #[inline]
    pub const fn gpu_present_count(&self) -> u64 {
        self.gpu_presents
    }

    /// Total frames presented through the zero-copy direct-scanout path.
    #[inline]
    pub const fn direct_scanout_count(&self) -> u64 {
        self.direct_scanout_presents
    }

    /// Total frames that fell back to the CPU `pixel_region` path.
    #[inline]
    pub const fn fallback_count(&self) -> u64 {
        self.cpu_fallbacks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbound_presenter_falls_back_to_cpu_path() {
        let mut presenter = GpuPresenter::new(1, 10, 800, 600);
        assert!(!presenter.is_gpu_bound());

        let path = presenter.prepare_present(800, 600, 100);
        assert_eq!(
            path,
            PresentPath::CpuFallback {
                width: 800,
                height: 600
            }
        );
        assert!(path.is_cpu_fallback());
        assert!(!path.is_gpu());
        assert!(path.packet().is_none());
        assert_eq!(presenter.fallback_count(), 1);
        assert_eq!(presenter.gpu_present_count(), 0);
        assert!(presenter.last_packet().is_none());
    }

    #[test]
    fn bound_presenter_switches_between_composited_direct_scanout_and_cpu_fallback() {
        let mut presenter = GpuPresenter::new(2, 20, 1920, 1080);
        let cap = GpuCapHandle::from_parts(0xBEEF, 4);

        let _ = presenter.set_output_dimensions(1920, 1080);
        let _ = presenter.bind_vram_surface(cap, PixelFormat::Rgba8Unorm, 1920 * 4);
        assert!(presenter.is_gpu_bound());

        // Windowed mode -> GpuComposited with full damage on first frame.
        let p1 = presenter.prepare_present(1920, 1080, 10);
        assert!(matches!(p1, PresentPath::GpuComposited(_)));
        assert!(!p1.is_direct_scanout());
        assert_eq!(p1.packet().unwrap().sequence, 1);
        assert!(p1.packet().unwrap().is_full_damage());

        // Partial dirty rect in windowed mode.
        presenter.mark_dirty(RectI32::new(100, 100, 200, 80));
        let p2 = presenter.prepare_present(1920, 1080, 26);
        assert!(matches!(p2, PresentPath::GpuComposited(_)));
        assert_eq!(
            p2.packet().unwrap().dirty_rects(),
            &[RectI32::new(100, 100, 200, 80)]
        );

        // Fullscreen opaque -> promoted to GpuDirectScanout.
        assert_eq!(
            presenter.set_fullscreen(true),
            DirectScanoutTransition::Promoted
        );
        let p3 = presenter.prepare_present(1920, 1080, 42);
        assert!(p3.is_direct_scanout());
        assert_eq!(presenter.direct_scanout_count(), 1);

        // SilkBar appears -> cleanly demoted to GpuComposited with full damage.
        assert_eq!(
            presenter.show_overlay(OverlayState::SILK_BAR),
            DirectScanoutTransition::Demoted(DirectScanoutStatus::OverlayPresent(
                OverlayState::SILK_BAR
            ))
        );
        let p4 = presenter.prepare_present(1920, 1080, 58);
        assert!(matches!(p4, PresentPath::GpuComposited(_)));
        assert!(p4.packet().unwrap().is_full_damage());

        // SilkBar hides -> re-promoted to GpuDirectScanout.
        assert_eq!(
            presenter.hide_overlay(OverlayState::SILK_BAR),
            DirectScanoutTransition::Promoted
        );
        let p5 = presenter.prepare_present(1920, 1080, 74);
        assert!(p5.is_direct_scanout());
        assert_eq!(presenter.direct_scanout_count(), 2);

        // Unbind -> graceful fallback back to CpuFallback.
        let _ = presenter.unbind();
        let p6 = presenter.prepare_present(1920, 1080, 90);
        assert!(p6.is_cpu_fallback());
        assert_eq!(presenter.fallback_count(), 1);
        assert_eq!(presenter.gpu_present_count(), 5);
    }
}
