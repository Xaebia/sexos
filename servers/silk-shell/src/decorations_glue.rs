// SPDX-License-Identifier: GPL-3.0-only
//! Shell glue for `decorations.rs` (slice S1): title bar buttons (close,
//! maximise, float), double-click to maximise, and the window menu a right
//! click (or Ctrl+click) on a title bar opens, shown by Ruffle, the one
//! context menu. Every action runs the window manager's own
//! path (the frame light close, `toggle_zoom_frame`, the Super+Shift+V float
//! toggle, `reparent_frame_to_scene`); dragging a title still moves the window
//! by the existing drag and snap code. Kept out of main.rs so main.rs only
//! holds hook lines.

use crate::decorations::{self, Action, Button, DoubleClick, TitleHit};

static mut DOUBLE: DoubleClick = DoubleClick::new();
/// The last frame geometry reported (frame, sid, x, y, w, h, scale).
/// A menu row whose action has to wait for the click that chose it to end
/// (Ungroup, which refuses while a press is pending).
static mut DEFERRED: Option<(u32, Action)> = None;
static mut REPORTED: Option<(u32, u64, i32, i32, u32, u32, u32)> = None;

fn scale() -> u32 { crate::chrome_metrics().scale() }

/// The window whose title bar is at (x, y): (frame, active surface, hit).
unsafe fn title_at(x: i32, y: i32) -> Option<(u32, u64, TitleHit)> {
    // Atlas, the overview and a screenshot selection own the pointer while they show.
    if crate::ATLAS_MODE_ENABLED || (*core::ptr::addr_of!(crate::OVERVIEW)).is_open() || (*core::ptr::addr_of!(crate::SCREENSHOT)).is_open() { return None; }
    let frame = match crate::hit_test_at(x, y) {
        crate::HitTarget::FrameChrome { frame_id, kind } if kind == crate::FRAME_CHROME_RIM || kind == crate::FRAME_CHROME_TAB_STRIP => frame_id,
        _ => return None,
    };
    let sid = crate::active_surface_for_frame(frame)?;
    // Compact (borderless) windows have no title bar: their top drag strip,
    // the only rim the hit test calls RIM there, stands in for it, so a
    // double click on a window's top edge maximises and a right click opens
    // the window menu with title bars on or off. It has no buttons.
    if !crate::frame_has_top_bar(frame) { return Some((frame, sid, TitleHit::Title)); }
    let (sx, sy, sw, sh) = crate::get_surface_bounds(sid)?;
    match decorations::title_hit(crate::chrome_metrics(), sw, sh, x - sx, y - sy) {
        TitleHit::Outside => None,
        hit => Some((frame, sid, hit)),
    }
}

/// Whether the window menu shows (Ruffle takes every press while it does).
pub unsafe fn menu_shown() -> bool { crate::ruffle_glue::window_menu_frame().is_some() }

pub unsafe fn menu_close(reason: &str) {
    if menu_shown() { crate::ruffle_glue::close(reason); }
}

/// Opens `frame`'s window menu at (x, y), on the window the person is using.
unsafe fn menu_open(frame: u32, sid: u64, x: i32, y: i32) {
    if crate::FOCUSED_SURFACE_ID != sid { let _ = crate::try_set_focus(sid); }
    let rows = crate::ruffle_glue::open_window(frame, x, y, false);
    sex_pdx::serial_record!("[shell.decor.menu] open=1 frame={} sid={} rows={} x={} y={} via=ruffle", frame, sid, rows, x, y);
}

/// Ruffle's answer for `frame`'s window menu: the row's id, or None.
pub unsafe fn window_menu_answer(frame: u32, id: Option<u16>) {
    use crate::ruffle_glue as r;
    let Some(id) = id else { sex_pdx::serial_record!("[shell.decor.menu] open=0 reason=dismissed"); return };
    let action = match id {
        r::W_MAXIMISE => Some(Action::ToggleMaximise),
        r::W_FLOAT => Some(Action::ToggleFloat),
        r::W_UNGROUP => Some(Action::Ungroup),
        r::W_MINIMISE => Some(Action::Minimise),
        r::W_CLOSE => Some(Action::Close),
        r::W_TILE_LEFT | r::W_TILE_RIGHT => None,
        n if (r::W_WORKSPACE..r::W_WORKSPACE + 9).contains(&n) => Some(Action::MoveToWorkspace((n - r::W_WORKSPACE) as u8)),
        n if (r::W_TINT..=r::W_TINT + sex_pdx::window_menu::SWATCH_COUNT as u16).contains(&n) => Some(Action::SetTint((n - r::W_TINT) as u8)),
        _ => { sex_pdx::serial_record!("[shell.decor.menu] open=0 reason=chose action=unknown id={}", id); return; }
    };
    let Some(action) = action else {
        // Tiling to a side is the SilkBar's own action, on the focused window.
        let left = id == r::W_TILE_LEFT;
        if let Some(sid) = crate::active_surface_for_frame(frame) { if crate::FOCUSED_SURFACE_ID != sid { let _ = crate::try_set_focus(sid); } }
        sex_pdx::serial_record!("[shell.decor.menu] open=0 reason=chose action={}", if left { "tile_left" } else { "tile_right" });
        crate::silkbar_menus_glue::dispatch_action(if left { sex_pdx::silkbar_menus::MenuAction::TileLeft } else { sex_pdx::silkbar_menus::MenuAction::TileRight });
        return;
    };
    sex_pdx::serial_record!("[shell.decor.menu] open=0 reason=chose action={}", action.name());
    // Ungroup runs once the choosing click is over (the main loop's next turn).
    if action == Action::Ungroup { DEFERRED = Some((frame, action)); } else { act(frame, action, "menu"); }
}

/// Runs a button's or a menu row's action on `frame` with the existing paths.
unsafe fn act(frame: u32, action: Action, via: &str) {
    let Some(sid) = crate::active_surface_for_frame(frame) else {
        sex_pdx::serial_record!("[shell.decor.action] frame={} sid=0 action={} via={} ok=0", frame, action.name(), via);
        return;
    };
    // Any action but Close is on the window the person is working with.
    if action != Action::Close && crate::FOCUSED_SURFACE_ID != sid { let _ = crate::try_set_focus(sid); }
    let ok = match action {
        Action::Close => crate::is_closeable_surface(sid) && crate::bg_apps_glue::close_window(sid),
        Action::Minimise => crate::minimize_frame(frame),
        Action::ToggleMaximise => crate::toggle_zoom_frame(frame),
        // The same toggle as Super+Shift+V.
        Action::ToggleFloat => {
            let floating = crate::wm_frame_flags(frame).map_or(false, |f| f & crate::FRAME_FLAG_FLOATING != 0);
            if crate::frame_is_zoomed(frame) { crate::toggle_zoom_frame(frame); }
            crate::set_frame_floating(frame, !floating);
            if !floating { crate::wm_place_floating(frame, 60); }
            crate::tile_active_scene_frames();
            true
        }
        // The same split as Super+Shift+G, on the tab this frame shows (focused above).
        Action::Ungroup => crate::layouts_glue::action(crate::wm::WmAction::Ungroup),
        Action::MoveToWorkspace(n) => n < crate::WORKSPACE_COUNT && crate::reparent_frame_to_scene(frame, n, "window_menu"),
        Action::SetTint(swatch) => crate::set_frame_candy_tint(frame, swatch),
    };
    match action {
        Action::MoveToWorkspace(n) => { sex_pdx::serial_record!("[shell.decor.action] frame={} sid={} action=workspace to={} via={} ok={}", frame, sid, n, via, ok as u8); }
        Action::SetTint(swatch) => { sex_pdx::serial_record!("[shell.decor.action] frame={} sid={} action=tint swatch={} via={} ok={}", frame, sid, swatch, via, ok as u8); }
        _ => { sex_pdx::serial_record!("[shell.decor.action] frame={} sid={} action={} via={} ok={} zoomed={} floating={}", frame, sid, action.name(), via, ok as u8,
            crate::frame_is_zoomed(frame) as u8, crate::wm_frame_flags(frame).map_or(0, |f| (f & crate::FRAME_FLAG_FLOATING != 0) as u8)); }
    }
}

/// A left press, from the click path before its own hit test. True when the
/// decorations took it: a menu row or a dismissing press, a close, maximise
/// or float button, or the second press of a double click on a title bar.
/// Minimise, tabs and title drags keep the existing path.
pub unsafe fn press(x: i32, y: i32) -> bool {
    let Some((frame, sid, hit)) = title_at(x, y) else { (*core::ptr::addr_of_mut!(DOUBLE)).reset(); return false };
    match hit {
        TitleHit::Button(Button::Minimise) => { (*core::ptr::addr_of_mut!(DOUBLE)).reset(); false }
        TitleHit::Button(b) => {
            (*core::ptr::addr_of_mut!(DOUBLE)).reset();
            act(frame, decorations::button_action(b), "button");
            true
        }
        TitleHit::Title => {
            if crate::APP_MODIFIERS.key(0).control {
                (*core::ptr::addr_of_mut!(DOUBLE)).reset();
                menu_open(frame, sid, x, y);
                return true;
            }
            let slop = crate::chrome_metrics().px(decorations::DOUBLE_CLICK_SLOP as u32) as i32;
            if (*core::ptr::addr_of_mut!(DOUBLE)).press(frame, sex_pdx::get_ticks(), x, y, slop) {
                act(frame, Action::ToggleMaximise, "double_click");
                return true;
            }
            false
        }
        TitleHit::Outside => false,
    }
}

/// Every pointer button, before programs see it. A right press on a title
/// bar opens the window menu.
pub unsafe fn button(button: u8, pressed: bool) -> bool {
    if button != 2 || !pressed { return false; }
    let (x, y) = (crate::POINTER_X, crate::POINTER_Y);
    let Some((frame, sid, _)) = title_at(x, y) else { return false };
    menu_open(frame, sid, x, y);
    true
}

/// Main loop: the window menu closes with its window, and
/// the focused window's title bar geometry is reported when it changes.
pub unsafe fn poll() {
    if let Some((frame, action)) = DEFERRED {
        if matches!(crate::INTERACTION, crate::InteractionState::Idle) { DEFERRED = None; act(frame, action, "menu"); }
    }
    if let Some(frame) = crate::ruffle_glue::window_menu_frame() {
        let alive = crate::active_surface_for_frame(frame).map_or(false, |sid| crate::surface_is_alive(sid)) && crate::frame_accepts_input(frame) && !crate::frame_is_parked(frame);
        if !alive { menu_close("window_gone"); }
    }
    // Reported once a drag or resize has settled, not at every step.
    if matches!(crate::INTERACTION, crate::InteractionState::Dragging { .. } | crate::InteractionState::Resizing { .. } | crate::InteractionState::TabDragging { .. }) { return; }
    let sid = crate::FOCUSED_SURFACE_ID;
    let Some(frame) = crate::frame_for_surface(sid) else { return };
    if !crate::frame_has_top_bar(frame) { return; }
    let Some((x, y, w, h)) = crate::get_surface_bounds(sid) else { return };
    let now = Some((frame, sid, x, y, w, h, scale()));
    if *core::ptr::addr_of!(REPORTED) == now { return; }
    REPORTED = now;
    let m = crate::chrome_metrics();
    let c = |b: Button| { let (cx, cy) = decorations::button_centre(m, b); (x + cx as i32, y + cy as i32) };
    let (close, max, float) = (c(Button::Close), c(Button::Maximise), c(Button::Float));
    sex_pdx::serial_record!("[shell.decor.frame] frame={} sid={} x={} y={} w={} h={} title_h={} title_x={} close={},{} max={},{} float={},{}",
        frame, sid, x, y, w, h, m.title(), x + m.title_x() as i32, close.0, close.1, max.0, max.1, float.0, float.1);
}
