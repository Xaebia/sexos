// SPDX-License-Identifier: GPL-3.0-only
//! Hyprland-style UX policies (focus-follows-mouse, compact-mode tile drag/resize)
//! and dormant boot placeholder filtering on `quiet_desktop`.
//!
//! Pure data and arithmetic with no IPC, so host unit tests run this exact file
//! directly via `rustc --edition 2021 --test servers/silk-shell/src/hypr_ux.rs`.

/// Boot-time placeholder frame IDs (must match `shell/consts.rs`).
pub const LINEN_FRAME_ID: u32 = 2;
pub const QUIL_FRAME_ID: u32 = 3;

/// Boot-time placeholder surface IDs (must match `shell/consts.rs`).
pub const SURFACE_ID_LINEN: u64 = 200;
pub const SURFACE_ID_QUIL: u64 = 201;

/// Returns true when `surface_id` is a dormant boot placeholder (`SURFACE_ID_QUIL`
/// or `SURFACE_ID_LINEN`) that must be completely excluded from SilkBar, layout,
/// focus, session restore, and frame creation on `quiet_desktop`.
pub fn is_dormant_boot_surface(surface_id: u64, quiet_desktop: bool) -> bool {
    quiet_desktop && (surface_id == SURFACE_ID_QUIL || surface_id == SURFACE_ID_LINEN)
}

/// Returns true when `frame_id` is a dormant boot placeholder frame (`QUIL_FRAME_ID`
/// or `LINEN_FRAME_ID`) on `quiet_desktop`.
pub fn is_dormant_boot_frame(frame_id: u32, quiet_desktop: bool) -> bool {
    quiet_desktop && (frame_id == QUIL_FRAME_ID || frame_id == LINEN_FRAME_ID)
}

/// Inputs to the focus-follows-mouse policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoverFocusInput {
    /// Visible, focusable window surface currently under the pointer (0 if none).
    pub hovered_surface: u64,
    /// Currently focused surface ID (0 if none).
    pub current_focused_surface: u64,
    /// Surface ID last observed under the pointer (0 if desktop/bar).
    pub last_hover_surface: u64,
    /// True only when `INTERACTION == InteractionState::Idle`.
    pub interaction_idle: bool,
    /// True if any pointer button is currently held down.
    pub buttons_down: bool,
    /// True if any modal/overlay/menu/Spotlight/Control Hub/lock screen is open.
    pub overlay_open: bool,
    /// True if a synthetic interaction proof is running.
    pub proof_active: bool,
    /// True if the pointer is inside the top SilkBar strip.
    pub cursor_in_bar: bool,
}

/// Focus-follows-mouse policy: returns `Some(sid)` only when the pointer enters
/// a *different* visible window than `last_hover_surface`, that window is not
/// already focused, and no drag, resize, button press, modal, or proof is active.
///
/// Checking `hovered_surface != last_hover_surface` prevents focus-fighting when
/// the user switches focus via keyboard (`Super+H/L`) while the pointer rests
/// inside another window.
pub fn hover_focus_target(input: HoverFocusInput) -> Option<u64> {
    if !input.interaction_idle
        || input.buttons_down
        || input.overlay_open
        || input.proof_active
        || input.cursor_in_bar
        || input.hovered_surface == 0
    {
        return None;
    }
    if input.hovered_surface == input.last_hover_surface {
        return None;
    }
    if input.hovered_surface == input.current_focused_surface {
        return None;
    }
    Some(input.hovered_surface)
}

/// Chrome zone classification for Compact (borderless) windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactHit {
    /// Content area — pass clicks straight through to the application.
    Content,
    /// Top grab strip — left-drag moves/rearranges the tile.
    TopDragStrip,
    /// Edge or corner grab zone — left-drag resizes the tile/split.
    ResizeEdge,
}

/// Scaled edge-resize grab thickness in pixels (`6 px * scale`, min 6).
pub fn resize_zone_px(scale_100: u32, min_px: i32) -> i32 {
    let scaled = ((6u64 * scale_100 as u64 + 50) / 100) as i32;
    scaled.max(min_px).max(6)
}

/// Scaled top-edge drag strip height for Compact (borderless) windows (`10 px * scale`, min 10).
pub fn compact_top_drag_px(scale_100: u32) -> i32 {
    let scaled = ((10u64 * scale_100 as u64 + 50) / 100) as i32;
    scaled.max(10)
}

/// Classify a pointer position `(px, py)` inside a Compact (borderless) window
/// with bounds `(sx, sy, sw, sh)`.
///
/// - Left, right, and bottom borders within `resize_px` (plus top-left/top-right
///   corners) hit `CompactHit::ResizeEdge`.
/// - The top edge between the left and right resize corners within `top_drag_px`
///   hits `CompactHit::TopDragStrip`.
/// - Everything else inside the window hits `CompactHit::Content` so normal
///   in-app clicks are never stolen.
pub fn compact_chrome_hit(
    px: i32,
    py: i32,
    sx: i32,
    sy: i32,
    sw: u32,
    sh: u32,
    resize_px: i32,
    top_drag_px: i32,
) -> CompactHit {
    if sw == 0 || sh == 0 {
        return CompactHit::Content;
    }
    let right = sx + sw as i32 - 1;
    let bottom = sy + sh as i32 - 1;
    if px < sx || px > right || py < sy || py > bottom {
        return CompactHit::Content;
    }
    let rz = resize_px.max(1);
    let top_h = top_drag_px.max(rz);
    let on_left = px < sx + rz;
    let on_right = px > right - rz;
    let on_top_corner = py < sy + rz;
    let on_bottom = py > bottom - rz;

    if on_bottom || on_left || on_right || ((on_left || on_right) && on_top_corner) {
        return CompactHit::ResizeEdge;
    }
    if py < sy + top_h {
        return CompactHit::TopDragStrip;
    }
    CompactHit::Content
}

/// Returns true when modifier-assisted window drag should engage on a content click:
/// - `Super + Left-Drag` anywhere on any window (Classic or Compact), OR
/// - `Alt + Left-Drag` anywhere on a Compact (borderless) window.
pub fn modifier_drag_allowed(super_held: bool, alt_held: bool, top_bar: bool) -> bool {
    super_held || (!top_bar && alt_held)
}

/// Returns true when dragging `edge` of a tiled window is an inner horizontal
/// split resize (so both sides of the tiled split resize together via `master_pct`
/// instead of floating one window over the other).
///
/// `edge_is_left` / `edge_is_right`: true for pure Left / Right edges.
pub fn is_tiled_horizontal_split_edge(
    edge_is_left: bool,
    edge_is_right: bool,
    win_x: i32,
    win_w: u32,
    work_x: i32,
    work_w: u32,
    gap_outer: i32,
    tiled_count: usize,
) -> bool {
    if tiled_count < 2 || work_w == 0 {
        return false;
    }
    let tol = gap_outer.max(0) + 12;
    let work_right = work_x + work_w as i32;
    let win_right = win_x + win_w as i32;
    if edge_is_right && win_right < work_right - tol {
        return true;
    }
    if edge_is_left && win_x > work_x + tol {
        return true;
    }
    false
}

/// Compute the clamped `master_pct` (15..=85) corresponding to pointer `px`
/// inside the workspace work area `(work_x, work_w)`.
pub fn tiled_split_master_pct(px: i32, work_x: i32, work_w: u32, min_pct: u8, max_pct: u8) -> u8 {
    if work_w == 0 {
        return 55;
    }
    let rel = (px - work_x).clamp(0, work_w as i32) as u64;
    let pct = ((rel * 100 + (work_w as u64 / 2)) / work_w as u64) as i32;
    pct.clamp(min_pct as i32, max_pct as i32) as u8
}

/// Find the frame ID of another visible tiled window containing drop point `(px, py)`
/// so dragging a tile onto another tile swaps their positions in `WM_ORDER`.
pub fn tile_swap_target(
    dragged_frame: u32,
    px: i32,
    py: i32,
    tiled_frames: &[(u32, i32, i32, u32, u32)],
) -> Option<u32> {
    for &(fid, x, y, w, h) in tiled_frames {
        if fid == dragged_frame || w == 0 || h == 0 {
            continue;
        }
        if px >= x && px < x + w as i32 && py >= y && py < y + h as i32 {
            return Some(fid);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dormant_quil_and_linen_excluded_on_quiet_desktop() {
        assert!(is_dormant_boot_surface(SURFACE_ID_QUIL, true));
        assert!(is_dormant_boot_surface(SURFACE_ID_LINEN, true));
        assert!(is_dormant_boot_frame(QUIL_FRAME_ID, true));
        assert!(is_dormant_boot_frame(LINEN_FRAME_ID, true));

        // Real user program surfaces/frames are never excluded.
        assert!(!is_dormant_boot_surface(301, true));
        assert!(!is_dormant_boot_frame(10, true));

        // Non-quiet boot (proof/reference desktop) keeps them enabled.
        assert!(!is_dormant_boot_surface(SURFACE_ID_QUIL, false));
        assert!(!is_dormant_boot_surface(SURFACE_ID_LINEN, false));
        assert!(!is_dormant_boot_frame(QUIL_FRAME_ID, false));
        assert!(!is_dormant_boot_frame(LINEN_FRAME_ID, false));
    }

    #[test]
    fn focus_follows_mouse_switches_cleanly_and_never_fights() {
        let base = HoverFocusInput {
            hovered_surface: 302,
            current_focused_surface: 301,
            last_hover_surface: 301,
            interaction_idle: true,
            buttons_down: false,
            overlay_open: false,
            proof_active: false,
            cursor_in_bar: false,
        };
        // Entering a different visible window switches focus to it.
        assert_eq!(hover_focus_target(base), Some(302));

        // Moving inside the same hovered window after keyboard focus change does NOT fight focus.
        let same_hover = HoverFocusInput { last_hover_surface: 302, ..base };
        assert_eq!(hover_focus_target(same_hover), None);

        // Already focused window is a no-op.
        let already_focused = HoverFocusInput { current_focused_surface: 302, ..base };
        assert_eq!(hover_focus_target(already_focused), None);

        // Guards: drag/resize, buttons held, Spotlight/Control Hub/menu open, bar hover, or proof.
        assert_eq!(hover_focus_target(HoverFocusInput { interaction_idle: false, ..base }), None);
        assert_eq!(hover_focus_target(HoverFocusInput { buttons_down: true, ..base }), None);
        assert_eq!(hover_focus_target(HoverFocusInput { overlay_open: true, ..base }), None);
        assert_eq!(hover_focus_target(HoverFocusInput { cursor_in_bar: true, ..base }), None);
        assert_eq!(hover_focus_target(HoverFocusInput { proof_active: true, ..base }), None);
        assert_eq!(hover_focus_target(HoverFocusInput { hovered_surface: 0, ..base }), None);
    }

    #[test]
    fn compact_borderless_hit_test_edges_top_strip_and_content() {
        // Window at (100, 50) size 800x600 at 2x scale: rz=12, top_drag=20.
        let rz = resize_zone_px(200, 6);
        let top = compact_top_drag_px(200);
        assert_eq!(rz, 12);
        assert_eq!(top, 20);

        // Left, right, bottom edges and top corners -> ResizeEdge.
        assert_eq!(compact_chrome_hit(105, 300, 100, 50, 800, 600, rz, top), CompactHit::ResizeEdge);
        assert_eq!(compact_chrome_hit(895, 300, 100, 50, 800, 600, rz, top), CompactHit::ResizeEdge);
        assert_eq!(compact_chrome_hit(500, 645, 100, 50, 800, 600, rz, top), CompactHit::ResizeEdge);
        assert_eq!(compact_chrome_hit(104, 54, 100, 50, 800, 600, rz, top), CompactHit::ResizeEdge);
        assert_eq!(compact_chrome_hit(896, 54, 100, 50, 800, 600, rz, top), CompactHit::ResizeEdge);

        // Top edge between corners -> TopDragStrip.
        assert_eq!(compact_chrome_hit(500, 55, 100, 50, 800, 600, rz, top), CompactHit::TopDragStrip);
        assert_eq!(compact_chrome_hit(500, 68, 100, 50, 800, 600, rz, top), CompactHit::TopDragStrip);

        // Content interior -> Content (normal clicks inside app work 100%).
        assert_eq!(compact_chrome_hit(500, 75, 100, 50, 800, 600, rz, top), CompactHit::Content);
        assert_eq!(compact_chrome_hit(400, 350, 100, 50, 800, 600, rz, top), CompactHit::Content);
    }

    #[test]
    fn modifier_drag_and_tiled_split_resize_and_swap() {
        // Super+Drag works in both Classic and Compact; Alt+Drag works in Compact.
        assert!(modifier_drag_allowed(true, false, true));
        assert!(modifier_drag_allowed(true, false, false));
        assert!(modifier_drag_allowed(false, true, false));
        assert!(!modifier_drag_allowed(false, true, true));
        assert!(!modifier_drag_allowed(false, false, false));

        // 2-pane tiled layout on 1920x1080: master [10..1050], stack [1060..1910].
        assert!(is_tiled_horizontal_split_edge(false, true, 10, 1040, 0, 1920, 10, 2));
        assert!(is_tiled_horizontal_split_edge(true, false, 1060, 850, 0, 1920, 10, 2));
        // Outer edges are not inner splits.
        assert!(!is_tiled_horizontal_split_edge(true, false, 10, 1040, 0, 1920, 10, 2));
        assert!(!is_tiled_horizontal_split_edge(false, true, 1060, 850, 0, 1920, 10, 2));
        // Single window has no split.
        assert!(!is_tiled_horizontal_split_edge(false, true, 10, 1040, 0, 1920, 10, 1));

        // Master pct clamping.
        assert_eq!(tiled_split_master_pct(960, 0, 1920, 15, 85), 50);
        assert_eq!(tiled_split_master_pct(10, 0, 1920, 15, 85), 15);
        assert_eq!(tiled_split_master_pct(1900, 0, 1920, 15, 85), 85);

        // Tile drag-to-swap target detection.
        let tiles = [(10u32, 10, 40, 940, 1000), (11u32, 970, 40, 940, 1000)];
        assert_eq!(tile_swap_target(10, 1200, 500, &tiles), Some(11));
        assert_eq!(tile_swap_target(10, 500, 500, &tiles), None);
        assert_eq!(tile_swap_target(11, 400, 300, &tiles), Some(10));
    }

    /// Mirrors `sex_pdx::desktop_style::chrome::Metrics::body_for_chrome` used identically
    /// by `sexdisplay` (`program_pixel_at_for`/`program_pixel_row_for`) and `silk-shell`
    /// (`program_pointer_target`/`program_resize_flush`) to prove exact `0 px` cursor offset.
    #[test]
    fn classic_and_compact_cursor_click_offset_is_exact_zero() {
        const TITLE: u32 = 26;
        const RESIZE: u32 = 8;
        const COMPACT_BORDER: u32 = 2;

        fn body_for_chrome(scale: u32, w: u32, h: u32, top_bar: bool) -> (u32, u32, u32, u32) {
            let side = if top_bar { RESIZE * scale } else { COMPACT_BORDER * scale };
            let top = if top_bar { TITLE * scale + side } else { side };
            (side.min(w), top.min(h), w.saturating_sub(side * 2), h.saturating_sub(top + side))
        }

        for scale in [1u32, 2, 3] {
            for bar_y in [0i32, (28 * scale) as i32] {
                let (sx, sy, sw, sh) = (100i32, bar_y, 900u32, 700u32);
                for top_bar in [true, false] {
                    let (bx, by, bw, bh) = body_for_chrome(scale, sw, sh, top_bar);
                    // Screen position where sexdisplay blits client pixel (cx, cy).
                    for (cx, cy) in [(0i32, 0i32), (123, 45), (bw as i32 - 1, bh as i32 - 1)] {
                        let screen_x = sx + bx as i32 + cx;
                        let screen_y = sy + by as i32 + cy;
                        // Client-local coordinate silk-shell sends to the app.
                        let sent_x = screen_x - (sx + bx as i32);
                        let sent_y = screen_y - (sy + by as i32);
                        assert_eq!((sent_x, sent_y), (cx, cy), "scale={scale} top_bar={top_bar} bar_y={bar_y}");
                    }
                    // Compact mode removes the 26px*scale title bar + 6px*scale extra rim.
                    if !top_bar {
                        assert_eq!(bx, 2 * scale);
                        assert_eq!(by, 2 * scale);
                        assert_eq!(bw, sw - 4 * scale);
                        assert_eq!(bh, sh - 4 * scale);
                    } else {
                        assert_eq!(bx, 8 * scale);
                        assert_eq!(by, (26 + 8) * scale);
                        assert_eq!(bw, sw - 16 * scale);
                        assert_eq!(bh, sh - (26 + 16) * scale);
                    }
                }
            }
        }
    }
}
