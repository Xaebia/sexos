// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive tests for `sex_scene_gpu::app_bridge` (Wave D: Zero-Copy GPU
//! Compositor Client Bridge).

use sex_scene_gpu::{
    AppPresentBridge, DirectScanoutStatus, DirectScanoutTransition, DirtyRectTracker,
    GpuCapHandle, OverlayState, PixelFormat, RectI32, SurfaceBacking, MAX_DIRTY_RECTS,
    PRESENT_FLAG_DIRECT_SCANOUT, PRESENT_FLAG_FULLSCREEN, PRESENT_FLAG_FULL_DAMAGE,
    PRESENT_FLAG_HAS_VRAM_CAP, PRESENT_FLAG_OPAQUE, PRESENT_FLAG_VSYNC_TEAR_FREE,
    PRESENT_PACKET_MAGIC, PRESENT_PACKET_VERSION,
};

#[test]
fn dirty_rect_clipping_containment_and_coalescing() {
    let mut tracker = DirtyRectTracker::new(1920, 1080);
    assert!(tracker.is_empty());

    // Out-of-bounds and empty rects are ignored.
    tracker.add_rect(RectI32::EMPTY);
    tracker.add_rect(RectI32::new(2000, 100, 50, 50));
    tracker.add_rect(RectI32::new(-100, -100, 50, 50));
    assert!(tracker.is_empty());

    // Partially out-of-bounds rect is clipped to surface bounds.
    tracker.add_rect(RectI32::new(-20, 10, 60, 40));
    assert_eq!(tracker.count(), 1);
    assert_eq!(tracker.rects()[0], RectI32::new(0, 10, 40, 40));

    // Contained rect is deduplicated without adding an entry.
    tracker.add_rect(RectI32::new(5, 15, 10, 10));
    assert_eq!(tracker.count(), 1);

    // Overlapping rect coalesces into the union.
    tracker.add_rect(RectI32::new(30, 20, 50, 50));
    assert_eq!(tracker.count(), 1);
    assert_eq!(tracker.rects()[0], RectI32::new(0, 10, 80, 60));
    assert_eq!(tracker.coalesced_merges(), 1);

    // Flush edge-adjacent rect (same vertical span, touching on right edge) coalesces.
    tracker.add_rect(RectI32::new(80, 10, 40, 60));
    assert_eq!(tracker.count(), 1);
    assert_eq!(tracker.rects()[0], RectI32::new(0, 10, 120, 60));
    assert_eq!(tracker.coalesced_merges(), 2);

    // Transitive coalescing: add a disjoint rect, then a bridge rect that connects both.
    tracker.add_rect(RectI32::new(200, 10, 50, 60));
    assert_eq!(tracker.count(), 2);
    tracker.add_rect(RectI32::new(110, 20, 100, 30));
    assert_eq!(tracker.count(), 1);
    assert_eq!(tracker.rects()[0], RectI32::new(0, 10, 250, 60));
    assert!(!tracker.is_full_damage());

    let summary = tracker.summary();
    assert!(!summary.full_damage);
    assert_eq!(summary.rect_count, 1);
    assert_eq!(summary.dirty_rects(), &[RectI32::new(0, 10, 250, 60)]);
    assert_eq!(summary.bounding_rect, RectI32::new(0, 10, 250, 60));
    assert_eq!(summary.damaged_pixels, 250 * 60);
    assert_eq!(summary.surface_pixels, 1920 * 1080);
    assert!(summary.damage_ratio_bps() < 100);
}

#[test]
fn dirty_rect_overflow_merges_to_full_damage() {
    let mut tracker = DirtyRectTracker::new(1920, 1080);

    // Insert exactly MAX_DIRTY_RECTS (16) disjoint 10x10 rects spaced 40px apart.
    for i in 0..MAX_DIRTY_RECTS {
        let x = (i as i32) * 40;
        tracker.add_rect(RectI32::new(x, 0, 10, 10));
    }
    assert_eq!(tracker.count(), MAX_DIRTY_RECTS);
    assert!(!tracker.is_full_damage());
    assert_eq!(tracker.overflow_count(), 0);

    // The 17th disjoint rect triggers overflow -> automatic merge to full damage.
    tracker.add_rect(RectI32::new(1000, 500, 10, 10));
    assert!(tracker.is_full_damage());
    assert_eq!(tracker.count(), 0);
    assert_eq!(tracker.overflow_count(), 1);

    let summary = tracker.summary();
    assert!(summary.full_damage);
    assert_eq!(summary.rect_count, 1);
    assert_eq!(summary.dirty_rects(), &[RectI32::new(0, 0, 1920, 1080)]);
    assert_eq!(summary.bounding_rect, RectI32::new(0, 0, 1920, 1080));
    assert_eq!(summary.damaged_pixels, 1920 * 1080);
    assert_eq!(summary.damage_ratio_bps(), 10_000);

    // Subsequent adds while full_damage is set are no-ops.
    tracker.add_rect(RectI32::new(10, 10, 20, 20));
    assert!(tracker.is_full_damage());

    // Clear resets cleanly for the next frame.
    tracker.clear();
    assert!(tracker.is_empty());
    assert!(!tracker.is_full_damage());
}

#[test]
fn fullscreen_direct_scanout_promotion_and_silkbar_overlay_demotion() {
    let mut bridge = AppPresentBridge::new(7, 42, 1280, 720);
    let cap = GpuCapHandle::from_parts(0xABCD_1234, 3);

    // Initially unbound -> NotBound.
    assert!(!bridge.is_gpu_bound());
    assert_eq!(bridge.scanout_status(), DirectScanoutStatus::NotBound);

    // Bind VRAM surface + set output dimensions (3840x2160 4K display).
    assert_eq!(
        bridge.bind_vram_surface(cap, PixelFormat::Bgra8Unorm, 3840 * 4),
        DirectScanoutTransition::Unchanged(false)
    );
    assert_eq!(bridge.scanout_status(), DirectScanoutStatus::NotFullscreen);
    assert_eq!(
        bridge.set_output_dimensions(3840, 2160),
        DirectScanoutTransition::Unchanged(false)
    );

    // Enter fullscreen (e.g. StreamTube / Kaleidoscope / game): auto-promotes!
    assert_eq!(
        bridge.set_fullscreen(true),
        DirectScanoutTransition::Promoted
    );
    assert!(bridge.is_direct_scanout_active());
    assert_eq!(bridge.scanout_status(), DirectScanoutStatus::Active);
    assert_eq!(bridge.scanout_promotions(), 1);
    assert_eq!(bridge.scanout_demotions(), 0);

    // Emitted PresentPacket has direct-scanout, fullscreen, opaque, and VRAM cap flags.
    let pkt1 = bridge.begin_present(1000);
    assert_eq!(pkt1.magic, PRESENT_PACKET_MAGIC);
    assert_eq!(pkt1.version, PRESENT_PACKET_VERSION);
    assert_eq!(pkt1.sequence, 1);
    assert!(pkt1.is_direct_scanout());
    assert_eq!(pkt1.vram_cap(), Some(cap));
    assert_ne!(pkt1.flags & PRESENT_FLAG_DIRECT_SCANOUT, 0);
    assert_ne!(pkt1.flags & PRESENT_FLAG_FULLSCREEN, 0);
    assert_ne!(pkt1.flags & PRESENT_FLAG_OPAQUE, 0);
    assert_ne!(pkt1.flags & PRESENT_FLAG_HAS_VRAM_CAP, 0);
    assert_ne!(pkt1.flags & PRESENT_FLAG_VSYNC_TEAR_FREE, 0);

    // User reveals SilkBar -> cleanly demotes from direct scanout & marks full damage.
    assert_eq!(
        bridge.show_overlay(OverlayState::SILK_BAR),
        DirectScanoutTransition::Demoted(DirectScanoutStatus::OverlayPresent(
            OverlayState::SILK_BAR
        ))
    );
    assert!(!bridge.is_direct_scanout_active());
    assert_eq!(bridge.scanout_demotions(), 1);
    assert!(bridge.dirty_tracker().is_full_damage());

    let pkt2 = bridge.begin_present(1016);
    assert_eq!(pkt2.sequence, 2);
    assert!(!pkt2.is_direct_scanout());
    assert!(pkt2.is_full_damage());
    assert_eq!(
        pkt2.scanout_status,
        DirectScanoutStatus::OverlayPresent(OverlayState::SILK_BAR)
    );

    // Popup appears while SilkBar is still open -> stays demoted with combined mask.
    assert_eq!(
        bridge.show_overlay(OverlayState::POPUP),
        DirectScanoutTransition::Unchanged(false)
    );
    assert_eq!(
        bridge.scanout_status(),
        DirectScanoutStatus::OverlayPresent(OverlayState::SILK_BAR.union(OverlayState::POPUP))
    );

    // Dismiss SilkBar while popup is still visible -> remains demoted.
    assert_eq!(
        bridge.hide_overlay(OverlayState::SILK_BAR),
        DirectScanoutTransition::Unchanged(false)
    );
    assert!(!bridge.is_direct_scanout_active());
    assert_eq!(
        bridge.scanout_status(),
        DirectScanoutStatus::OverlayPresent(OverlayState::POPUP)
    );

    // Dismiss popup -> overlays are clear -> automatically re-promotes to direct scanout!
    assert_eq!(
        bridge.hide_overlay(OverlayState::POPUP),
        DirectScanoutTransition::Promoted
    );
    assert!(bridge.is_direct_scanout_active());
    assert_eq!(bridge.scanout_promotions(), 2);

    let pkt3 = bridge.begin_present(1032);
    assert_eq!(pkt3.sequence, 3);
    assert!(pkt3.is_direct_scanout());
}

#[test]
fn direct_scanout_disqualified_by_opacity_rounded_corners_shm_and_scale_mismatch() {
    let mut bridge = AppPresentBridge::new(1, 99, 1920, 1080);
    let cap = GpuCapHandle::from_parts(0x100, 1);
    let _ = bridge.set_output_dimensions(1920, 1080);
    let _ = bridge.bind_vram_surface(cap, PixelFormat::Rgba8Unorm, 1920 * 4);
    assert_eq!(bridge.set_fullscreen(true), DirectScanoutTransition::Promoted);

    // Translucent surface demotes.
    assert_eq!(
        bridge.set_opaque(false),
        DirectScanoutTransition::Demoted(DirectScanoutStatus::NotOpaque)
    );
    assert_eq!(bridge.set_opaque(true), DirectScanoutTransition::Promoted);

    // Rounded corners demote.
    assert_eq!(
        bridge.set_rounded_corners(true),
        DirectScanoutTransition::Demoted(DirectScanoutStatus::NotOpaque)
    );
    assert_eq!(
        bridge.set_rounded_corners(false),
        DirectScanoutTransition::Promoted
    );

    // Non-1:1 bounds demote.
    assert_eq!(
        bridge.set_window_bounds(RectI32::new(0, 0, 1280, 720)),
        DirectScanoutTransition::Demoted(DirectScanoutStatus::ScaleOrTransformMismatch)
    );
    assert_eq!(
        bridge.set_window_bounds(RectI32::new(0, 0, 1920, 1080)),
        DirectScanoutTransition::Promoted
    );

    // Switching from VRAM to SHM pixel_region demotes with FormatUnsupported.
    assert_eq!(
        bridge.bind_shm_surface(0x4200, 0, PixelFormat::Rgba8Unorm, 1920 * 4),
        DirectScanoutTransition::Demoted(DirectScanoutStatus::FormatUnsupported)
    );
    assert!(!bridge.is_gpu_bound());
    assert!(bridge.is_bound());
    assert!(matches!(
        bridge.backing(),
        SurfaceBacking::ShmPixelRegion { region_id: 0x4200, page: 0, .. }
    ));

    // Unbinding returns to NotBound.
    assert_eq!(bridge.unbind(), DirectScanoutTransition::Unchanged(false));
    assert!(!bridge.is_bound());
    assert_eq!(bridge.scanout_status(), DirectScanoutStatus::NotBound);
}

#[test]
fn frame_pacing_sequences_and_dirty_reset_across_frames() {
    let mut bridge = AppPresentBridge::new(3, 55, 800, 600);
    let cap = GpuCapHandle::from_parts(0x555, 2);
    let _ = bridge.bind_vram_surface(cap, PixelFormat::Rgba8Unorm, 800 * 4);
    bridge.set_target_refresh_hz(360);

    // Frame 1: binding marked full damage.
    let p1 = bridge.begin_present(10);
    assert_eq!(p1.sequence, 1);
    assert!(p1.is_full_damage());
    assert_ne!(p1.flags & PRESENT_FLAG_FULL_DAMAGE, 0);
    assert_eq!(bridge.pacing().in_flight(), 1);
    assert_eq!(bridge.pacing().frame_budget_ns(), 1_000_000_000 / 360);

    // Frame 2: partial dirty rect only.
    bridge.mark_dirty(RectI32::new(10, 20, 100, 50));
    let p2 = bridge.begin_present(13);
    assert_eq!(p2.sequence, 2);
    assert!(!p2.is_full_damage());
    assert_eq!(p2.dirty_rects(), &[RectI32::new(10, 20, 100, 50)]);
    assert_eq!(bridge.pacing().in_flight(), 2);

    // Compositor acknowledges frame 2.
    bridge.acknowledge_present(2);
    assert_eq!(bridge.pacing().in_flight(), 0);

    // Frame 3: no dirty rects marked -> zero damage.
    let p3 = bridge.begin_present(16);
    assert_eq!(p3.sequence, 3);
    assert!(!p3.has_damage());
    assert!(p3.dirty_rects().is_empty());
}
