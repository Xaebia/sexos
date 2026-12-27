// SPDX-License-Identifier: GPL-3.0-only
//! Desktop metrics, window geometry and tiling of the active scene.
use crate::*;

pub(crate) fn desktop_width() -> i32 {
    DESKTOP_WIDTH.load(core::sync::atomic::Ordering::Acquire) as i32
}
pub(crate) fn chrome_metrics()->sex_pdx::desktop_style::chrome::Metrics {
    sex_pdx::desktop_style::chrome::Metrics::from_pct(sex_pdx::desktop_style::ui_scale_pct())
}
pub(crate) fn desktop_bar_height()->i32 {chrome_metrics().bar_pct()as i32}

/// Collapsible SilkBar auto-hide state mirrored in `silk-shell` for hit-testing & work area.
static mut SILKBAR_AUTOHIDE: silkbar_model::AutoHideState = silkbar_model::AutoHideState::new();
/// True when `OP_SILKBAR_AUTOHIDE` needs to be (re-)sent to `sexdisplay` (e.g. Display was busy at boot).
static mut SILKBAR_AUTOHIDE_OWED: bool = false;

pub(crate) fn silkbar_autohide_enabled() -> bool {
    unsafe { (*core::ptr::addr_of!(SILKBAR_AUTOHIDE)).enabled }
}

/// Top Y of the desktop work area for tiled/maximized windows:
/// `0` when SilkBar auto-hide is enabled (full-height windows, SilkBar overlays on hover),
/// otherwise `desktop_bar_height()`.
pub(crate) fn desktop_work_top() -> i32 {
    if silkbar_autohide_enabled() { 0 } else { desktop_bar_height() }
}

/// True when SilkBar is currently shown and interactive (always true when auto-hide is off).
pub(crate) unsafe fn silkbar_is_visible() -> bool {
    let st = &mut *core::ptr::addr_of_mut!(SILKBAR_AUTOHIDE);
    if !st.enabled {
        return true;
    }
    let bar_h = desktop_bar_height();
    let trigger_h = (4 * chrome_metrics().scale() as i32).max(4);
    let keep_open = TRAY_VIEW.menu != sex_pdx::tray::Menu::None
        || silkbar_menus_glue::is_open()
        || wifi_popover_glue::is_open()
        || bg_apps_glue::is_open()
        || bt_panel::is_open()
        || notify_center_glue::is_open()
        || meta_hub_glue::is_open()
        || (*core::ptr::addr_of!(OVERVIEW)).is_open()
        || LAUNCHER_ACTIVE
        || CLOCK_ACTIVE
        || STATUS_ACTIVE
        || BELL_ACTIVE
        || SCENE_SETTINGS_ACTIVE
        || DESKTOP_RECORDING.stop_target();
    let _ = st.step(sex_pdx::get_ticks(), POINTER_Y, bar_h, trigger_h, keep_open);
    st.is_visible()
}

/// Main-loop tick: flushes any pending `OP_SILKBAR_AUTOHIDE` IPC to Display and steps linger state.
pub(crate) unsafe fn tick_silkbar_autohide() {
    if SILKBAR_AUTOHIDE_OWED {
        let on = silkbar_autohide_enabled();
        let (status, _) = pdx_call(SLOT_DISPLAY, silkbar_model::OP_SILKBAR_AUTOHIDE, on as u64, 0, 0);
        if status == 0 {
            SILKBAR_AUTOHIDE_OWED = false;
        }
    }
    let _ = silkbar_is_visible();
}

/// Apply SilkBar auto-hide setting live: notifies `sexdisplay` and retiles active scene.
pub(crate) unsafe fn set_silkbar_autohide(enabled: bool) {
    let st = &mut *core::ptr::addr_of_mut!(SILKBAR_AUTOHIDE);
    st.set_enabled(enabled, sex_pdx::get_ticks());
    let (status, _) = pdx_call(SLOT_DISPLAY, silkbar_model::OP_SILKBAR_AUTOHIDE, enabled as u64, 0, 0);
    SILKBAR_AUTOHIDE_OWED = status != 0;
    tile_active_scene_frames();
    sex_pdx::serial_record!("[shell.silkbar.autohide] enabled={} ok={}", enabled as u8, (status == 0) as u8);
}

pub(crate) fn frame_height()->i32 {chrome_metrics().title_pct()as i32}
pub(crate) fn frame_rim()->i32 {chrome_metrics().px_pct(sex_pdx::desktop_style::chrome::RESIZE)as i32}
pub(crate) fn frame_controls_end()->i32 {chrome_metrics().controls_end_pct()as i32}
pub(crate) fn desktop_height() -> i32 {
    DESKTOP_HEIGHT.load(core::sync::atomic::Ordering::Acquire) as i32
}

fn layout_left() -> (i32, i32, u32, u32) {
    let top = desktop_work_top();
    (0, top, (desktop_width() as u32) / 2, (desktop_height() - top).max(1) as u32)
}

fn layout_right() -> (i32, i32, u32, u32) {
    let top = desktop_work_top();
    (desktop_width() / 2, top, (desktop_width() as u32) / 2, (desktop_height() - top).max(1) as u32)
}

pub(crate) fn layout_maximize() -> (i32, i32, u32, u32) {
    let top = desktop_work_top();
    (0, top, desktop_width() as u32, (desktop_height() - top).max(1) as u32)
}

/// Clamp surface position to stay within content area.
/// Uses saturating arithmetic so policy drift never panics.
pub(crate) fn clamp_position(x: i32, y: i32, w: u32, h: u32) -> (i32, i32) {
    let top = desktop_bar_height();
    let max_x = (desktop_width() as u32).saturating_sub(w) as i32;
    let max_y = (desktop_height() as u32).saturating_sub(h).max(top as u32) as i32;
    (x.clamp(0, max_x), y.clamp(top, max_y))
}

/// Bottom-right edge position for SnapEnd.
/// Uses saturating arithmetic so policy drift never panics.
fn snap_end_pos(w: u32, h: u32) -> (i32, i32) {
    let x = (desktop_width() as u32).saturating_sub(w) as i32;
    let y = (desktop_height() as u32).saturating_sub(h) as i32;
    (x.max(0), y.max(desktop_bar_height()))
}

/// Deterministic tiling for visible frames in the active scene.
/// Collects non-minimized frames in the active scene, then assigns
/// each frame's active-tab surface a position in the content area
/// below the SilkBar. Called after snap, maximize, close, restore,
/// or scene switch.
/// Layout scheme (V1):
///   1 frame  → full content area
///   2 frames → left/right split
///   3 frames → top-left, top-right, bottom-full
///   4 frames → 2x2 grid
///   5+       → stacked rows (full width, equal height)
/// One window's place on screen: Shell's own record, then Display, then the
/// placeholder fills some built-in frames carry.
pub(crate) unsafe fn apply_window_geometry(sid: u64, rx: i32, ry: i32, rw: u32, rh: u32) {
    update_local_geometry(sid, rx, ry, rw, rh);
    match sid {
        SURFACE_ID_APP => {
            if let Some(w) = WINDOWS.get_mut(1) {
                w.desc.x = rx; w.desc.y = ry;
                w.desc.width = rw; w.desc.height = rh;
            }
        }
        SURFACE_ID_STATIC => {
            SURFACE_101_X = rx; SURFACE_101_Y = ry;
            SURFACE_101_W = rw; SURFACE_101_H = rh;
        }
        SURFACE_ID_TEST3 => {
            SURFACE_102_X = rx; SURFACE_102_Y = ry;
            SURFACE_102_W = rw; SURFACE_102_H = rh;
        }
        SURFACE_ID_TEST4 => {
            SURFACE_103_X = rx; SURFACE_103_Y = ry;
            SURFACE_103_W = rw; SURFACE_103_H = rh;
        }
        SURFACE_ID_LINEN => {
            SURFACE_200_X = rx; SURFACE_200_Y = ry;
            SURFACE_200_W = rw; SURFACE_200_H = rh;
        }
        SURFACE_ID_QUIL => {
            SURFACE_201_X = rx; SURFACE_201_Y = ry;
            SURFACE_201_W = rw; SURFACE_201_H = rh;
        }
        SURFACE_ID_MESH => {
            SURFACE_202_X = rx; SURFACE_202_Y = ry;
            SURFACE_202_W = rw; SURFACE_202_H = rh;
        }
        SURFACE_ID_COLLAR => {
            SURFACE_203_X = rx; SURFACE_203_Y = ry;
            SURFACE_203_W = rw; SURFACE_203_H = rh;
        }
        SURFACE_ID_BELL_PLACEHOLDER => {
            SURFACE_204_X = rx; SURFACE_204_Y = ry;
            SURFACE_204_W = rw; SURFACE_204_H = rh;
        }
        SURFACE_ID_BROWSER => {
            SURFACE_205_X = rx; SURFACE_205_Y = ry;
            SURFACE_205_W = rw; SURFACE_205_H = rh;
        }
        SURFACE_ID_SPINDLE => {
            SURFACE_0x99_X = rx; SURFACE_0x99_Y = ry;
            SURFACE_0x99_W = rw; SURFACE_0x99_H = rh;
        }
        _ => {}
    }

    // Send 0xEC upsert to sexdisplay (A7-proven move/resize primitive).
    pdx_call(SLOT_DISPLAY, 0xEC, sid,
        (ry as u64) << 32 | rx as u64,
        (rh as u64) << 32 | rw as u64);

    // The band between a Spindle frame's title bar and its terminal pane.
    if app_catalog::spindle_views().any(|view|view.frame()==sid) && rw > 16 {
        pdx_call(SLOT_DISPLAY, 0xEF, sid, (28u64 << 32) | 8,
            (LINEN_LIST_BG_COLOR as u64) << 32 | (8u64 << 16) | (rw as u64 - 16));
    }
    // Quil visual placeholder: set distinctive fill rect after geometry update.
    if sid == SURFACE_ID_QUIL {
        pdx_call(SLOT_DISPLAY, 0xEF, SURFACE_ID_QUIL, 0,
            (QUIL_PLACEHOLDER_COLOR as u64) << 32 | ((rh as u64) << 16) | rw as u64);
    }
    // APP_SURFACE_PACK_V1: Mesh visual placeholder, same pattern as Quil.
    if sid == SURFACE_ID_MESH {
        pdx_call(SLOT_DISPLAY, 0xEF, SURFACE_ID_MESH, 0,
            (MESH_PLACEHOLDER_COLOR as u64) << 32 | ((rh as u64) << 16) | rw as u64);
        // MESH_READONLY_PD_GRAPH_V1: live PD/app list text over the fill.
        mesh_render_pd_graph();
        static MESH_VISIBLE_MARK: core::sync::atomic::AtomicBool =
            core::sync::atomic::AtomicBool::new(false);
        if !MESH_VISIBLE_MARK.swap(true, Ordering::Relaxed) {
            serial_println!("[mesh.surface.visible.ok] sid={}", SURFACE_ID_MESH);
        }
    }
}

unsafe fn tile_visible_frames() {
    serial_println!("[shell.tile.delegate] from=tile_visible_frames to=tile_active_scene_frames");
    tile_active_scene_frames();
}

/// B3: Deterministic tiling for the active scene.
/// Layout rules: 1=full, 2=vertical split, 3=master+stack, 4=2x2 grid, 5+=near-square grid.
/// Filters: skips Minimized, Zoomed, Closing, Tombstoned, Destroyed, Hidden,
/// dead surfaces, stale-generation tabs, and lifecyle-non-focusable surfaces.
/// Sends 0xEC (upsert geometry) to sexdisplay for each tiled surface.
/// After tiling, validates current focus — clears if invalid.
pub(crate) unsafe fn tile_active_scene_frames() {
    serial_println!("[shell.tile.begin]");

    // Collect tiling candidates from the active scene.
    let mut tiles: [u64; MAX_FRAMES] = [0; MAX_FRAMES];
    let mut tile_frames: [u32; MAX_FRAMES] = [0; MAX_FRAMES];
    let mut count: usize = 0;

    for frame_slot in FRAMES.iter() {
        if let Some(frame) = frame_slot {
            // Only tile frames in the active scene.
            if frame.scene_id != ACTIVE_SCENE_IDX { continue; }
            // Minimized or background-parked frames are hidden via 0xEE — skip tiling.
            if (frame.flags & FRAME_HIDDEN_FLAGS) != 0 { continue; }
            // Zoomed frames occupy full content area via layout_maximize().
            // Tiling would overwrite the zoomed position.
            if (frame.flags & FRAME_FLAG_ZOOMED) != 0 { continue; }
            // A window the person moved stays where they put it.
            if (frame.flags & FRAME_FLAG_FLOATING) != 0 { continue; }

            if let Some(tab) = &frame.tabs[frame.active_tab as usize] {
                let sid = tab.surface_id;

                // B3: Skip dead surfaces.
                if !surface_is_alive(sid) {
                    serial_println!("[tiling.frame.skip] sid={} reason=dead", sid);
                    serial_println!("[shell.tile.skip_dead] sid={} reason=dead", sid);
                    continue;
                }
                // B3: Skip tombstoned surfaces.
                if is_tombstoned(sid) {
                    serial_println!("[tiling.frame.skip] sid={} reason=tombstoned", sid);
                    serial_println!("[shell.tile.skip_dead] sid={} reason=tombstoned", sid);
                    continue;
                }
                // B3: Skip surfaces in non-focusable lifecycle states
                // (Closing, Destroyed, Hidden, Allocated).
                if !surface_is_lifecycle_focusable(sid) {
                    serial_println!("[tiling.frame.skip] sid={} reason=lifecycle", sid);
                    serial_println!("[shell.tile.skip_dead] sid={} reason=lifecycle", sid);
                    continue;
                }
                // B3: Skip surfaces with stale generation.
                if let Some(fr) = make_focus_ref(sid) {
                    if !focus_ref_is_current(&fr) {
                        serial_println!("[tiling.frame.skip] sid={} reason=generation", sid);
                        serial_println!("[shell.tile.skip_dead] sid={} reason=generation", sid);
                        continue;
                    }
                }

                if count < MAX_FRAMES {
                    tiles[count] = sid;
                    tile_frames[count] = frame.frame_id;
                    count += 1;
                }
            }
        }
    }

    if count == 0 {
        // No tileable frames in active scene — clear stale focus, drag, hover.
        clear_focus_if_dead();
        clear_drag_if_dead();
        clear_hover_if_dead();
        clear_hover_if_wrong_scene();
        HOVERED_FRAME_LIGHT = FRAME_LIGHT_NONE;
        serial_println!("[shell.tile.reject] reason=no_tileable_frames");
        serial_println!("[tiling.done] frames=0");
        return;
    }

    // Hyprland/river style: the workspace's layout, master ratio and gaps,
    // over the windows in their tiling order (Super+Shift+HJKL swaps it).
    // Closed frames leave the order, so a reused frame id starts last.
    WM_ORDER.retain(|id| FRAMES.iter().flatten().any(|f| f.frame_id == id));
    let mut order = tile_frames;
    WM_ORDER.sort(&mut order[..count]);
    let mut ordered = [0u64; MAX_FRAMES];
    for i in 0..count {
        let at = tile_frames[..count].iter().position(|&f| f == order[i]).unwrap_or(i);
        ordered[i] = tiles[at];
    }
    tiles = ordered;
    let tiling = wm_tiling();
    let mut rects = [wm::Rect::default(); MAX_FRAMES];
    wm::tile(&tiling, wm_work_area(), &mut rects[..count]);
    layouts_glue::tile(&tiling, &order[..count], &mut rects[..count]);
    layout_plugin_glue::tile(&tiling, &order[..count], &mut rects[..count]);
    static mut WM_LAYOUT_RECORD_BUDGET: u32 = 256;
    if WM_LAYOUT_RECORD_BUDGET > 0 {
        WM_LAYOUT_RECORD_BUDGET -= 1;
        sex_pdx::serial_record!("[shell.wm.layout] scene={} layout={} windows={} master_pct={} gap_in={} gap_out={}",
            ACTIVE_SCENE_IDX, tiling.layout.name(), count, tiling.master_pct, tiling.gap_inner, tiling.gap_outer);
    }

    for i in 0..count {
        let sid = tiles[i];
        let wm::Rect { x: rx, y: ry, w: rw, h: rh } = rects[i];

        // [shell.tile.apply]: budgeted tiled geometry application proof.
        static mut SHELL_TILE_APPLY_BUDGET: u32 = 4096;
        let b = &mut SHELL_TILE_APPLY_BUDGET;
        if *b > 0 {
            *b -= 1;
            sex_pdx::serial_record!("[shell.tile.apply] sid={} x={} y={} w={} h={}", sid, rx, ry, rw, rh);
        }

        // Update local shadow state.
        apply_window_geometry(sid, rx, ry, rw, rh);
    }

    // B3: After tiling, validate current focus.
    // Current focus survives only if B2 guards still pass.
    let focused = FOCUSED_SURFACE_ID;
    if focused != 0 {
        let still_valid = surface_is_alive(focused)
            && !is_tombstoned(focused)
            && surface_is_lifecycle_focusable(focused)
            && surface_in_active_scene(focused);

        if !still_valid {
            serial_println!("[tiling.focus.clear] sid={} reason=invalid_after_tiling", focused);
            // Delegate to try_set_focus for full guard validation.
            // If no candidate is valid, focus clears to 0.
            if count > 0 {
                try_set_focus(tiles[0]);
            } else {
                try_set_focus(0);
            }
        }
    }

    serial_println!("[shell.tile.after_lifecycle] frames={}", count);
}

// ── B1: Scene/Frame/Tab Core Model (type-safe wrappers) ──────────────────────
// Compact type-safe identifiers for new scene/frame/tab code.
// Existing code continues to use raw u8/u32 for backward compatibility.

/// B1: Type-safe scene identifier (0..WORKSPACE_COUNT-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub(crate) struct SceneId(pub(crate) u8);

/// B1: Type-safe frame identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FrameId(pub(crate) u32);

/// B1: Type-safe tab index within a frame's tab stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct TabIndex(pub(crate) u8);

const HOVER_FRAME_RIM: u32 = 2;     // future: neon rim
const HOVER_TAB_STRIP: u32 = 3;     // future: tab strip

/// Thickness of the neon rim edge band in pixels.
const FRAME_RIM_PX: i32 = SILK_CHROME_TEMPLATE_DEFAULT.rim_px;

/// Pixels from left/right screen edge that trigger drag-to-snap.
const SNAP_EDGE_PX: i32 = 24;
/// Pixels below the SilkBar that trigger drag-to-top-snap (zoom).
const SNAP_TOP_PX: i32 = 16;

// ── Top Bar Geometry Constants (default mode) ─────────────────────────────────
/// Height of the top bar chrome band in default mode (replaces top rim).
/// The 4px neon rim on the top edge is replaced by this taller band.
const FRAME_TOP_BAR_HEIGHT_PX: i32 = SILK_CHROME_TEMPLATE_DEFAULT.top_bar_height_px;

/// X-width of the Frame Lights exclusion zone in default mode.
/// Covers: gap(4) + close(8) + gap(4) + minimize(8) + gap(4) + zoom(8) + gap(4) = 40px.
const FRAME_TOP_BAR_LIGHT_EXCLUSION_PX: i32 = SILK_CHROME_TEMPLATE_DEFAULT.top_bar_light_exclusion_px;

/// State flags for an access node. u16 bitmask.
pub(crate) type AccessStateFlags = u16;

const ACCESS_DISABLED:  AccessStateFlags = 1 << 6;

/// Action flags for an access node. u16 bitmask.
pub(crate) type AccessActionFlags = u16;

const ACT_CYCLE_ACCENT: AccessActionFlags = 1 << 8;
const ACT_TOGGLE_PIN:   AccessActionFlags = 1 << 9;
