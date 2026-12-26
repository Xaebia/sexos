// SPDX-License-Identifier: GPL-3.0-only
//! Shell glue for the OLauncher / macOS Spotlight-style Frosted Candy Lavender
//! App Launcher & Search overlay.
//!
//! Kept in a dedicated module so `servers/silk-shell/src/main.rs` only holds
//! minimal hook calls (preserving passive-wait / self-wait source fingerprints).

use sex_pdx::spotlight::{
    ClickOutcome, ContextMenuHit, ContextMenuLayout, ContextMenuState, Controller, CTX_ROW_NET,
    CTX_ROW_OPEN, CTX_ROW_RESET, KeyOutcome, LaunchTarget, OP_SPOTLIGHT, OP_SPOTLIGHT_CTX,
    OP_SPOTLIGHT_QUERY, OP_SPOTLIGHT_ROW, Query, RESULT_ROWS, resolve_program_alias, row_part,
};
use crate::voyeur::{self, SpotRow};

const FILES_PD: u32 = 11;

static mut CTRL: Controller = Controller::new();
static mut CTX_MENU: ContextMenuState = ContextMenuState::CLOSED;
static mut CTX_PROG: Option<&'static str> = None;
static mut CTX_TARGET: Option<LaunchTarget> = None;
/// The query Voyeur last searched for Spotlight (kept after close so Enter on a
/// result row can still carry it out).
static mut LAST_QUERY: Query = Query::new();
static mut LOGGED_QUERY: Query = Query::new();
/// Result rows Display holds, so only changed rows are sent again.
static mut ROWS: [SpotRow; RESULT_ROWS] = [SpotRow::EMPTY; RESULT_ROWS];
static mut ROWS_SENT: [bool; RESULT_ROWS] = [false; RESULT_ROWS];

/// Spotlight's current search text (what Voyeur's results answer).
pub unsafe fn query() -> Query {
    *core::ptr::addr_of!(LAST_QUERY)
}

/// Asks Voyeur again when the typed query changed, and sends Display the
/// result rows for it (files, windows, settings, clipboard, emoji, answers).
unsafe fn sync_results() {
    let ctrl = &mut *core::ptr::addr_of_mut!(CTRL);
    if !ctrl.is_open() {
        return;
    }
    let q = ctrl.state().query;
    if q != *core::ptr::addr_of!(LAST_QUERY) {
        LAST_QUERY = q;
        if !q.as_str().trim().is_empty() {
            voyeur::refresh(q.as_str());
        }
    }
    let mut rows = [SpotRow::EMPTY; RESULT_ROWS];
    let n = if q.as_str().trim().is_empty() { 0 } else { voyeur::spotlight_rows(&mut rows) };
    let held = &mut *core::ptr::addr_of_mut!(ROWS);
    let sent = &mut *core::ptr::addr_of_mut!(ROWS_SENT);
    for i in 0..n {
        let r = rows[i];
        let same = sent[i] && held[i].title[..held[i].tlen as usize] == r.title[..r.tlen as usize]
            && held[i].sub[..held[i].slen as usize] == r.sub[..r.slen as usize] && held[i].badge == r.badge;
        held[i] = r;
        if same {
            continue;
        }
        let mut ok = true;
        for (field, text) in [(0u8, &r.title[..r.tlen as usize]), (1, &r.sub[..r.slen as usize]), (2, &r.badge[..])] {
            for part in 0..(if text.len() > 16 { 2 } else { 1 }) {
                let (a0, a1, a2) = row_part(i as u8, field, part, text);
                ok &= crate::pdx_call(sex_pdx::SLOT_DISPLAY, OP_SPOTLIGHT_ROW, a0, a1, a2).0 == 0;
            }
        }
        sent[i] = ok;
    }
    ctrl.set_results(n);
    if q != *core::ptr::addr_of!(LOGGED_QUERY) {
        LOGGED_QUERY = q;
        let (order, tiles) = ctrl.filtered();
        sex_pdx::serial_record!("[shell.spotlight.search] query={} tiles={} top={} results={} first={}", q.as_str(), tiles,
            if tiles == 0 { "-" } else { sex_pdx::spotlight::CATALOG[order[0]].id }, n,
            if n == 0 { "-" } else { core::str::from_utf8(&rows[0].title[..rows[0].tlen as usize]).unwrap_or("?") });
    }
}

/// Voyeur merged a program's late answer (Loom files, Kaleidoscope history).
pub unsafe fn results_changed() {
    if is_open() {
        sync_display();
    }
}

/// Carries out result row `row` (Enter or a click) through Voyeur.
unsafe fn run_result(row: u8) {
    let r = (*core::ptr::addr_of!(ROWS))[(row as usize).min(RESULT_ROWS - 1)];
    if !voyeur::select_hit(r.hit) {
        sex_pdx::serial_record!("[shell.spotlight.result] row={} ok=0 reason=stale", row);
        return;
    }
    let ok = match voyeur::enter() {
        voyeur::Enter::Command(i) => crate::launcher_command_at(i),
        voyeur::Enter::Done => true,
        voyeur::Enter::NotShowing => false,
    };
    sex_pdx::serial_record!("[shell.spotlight.result] row={} hit={} ok={}", row, r.hit, ok as u8);
}

fn scale() -> u32 {
    crate::chrome_metrics().scale()
}

unsafe fn sync_ctx() {
    let w0 = (*core::ptr::addr_of!(CTX_MENU)).wire();
    let _ = crate::pdx_call(sex_pdx::SLOT_DISPLAY, OP_SPOTLIGHT_CTX, w0, 0, 0);
}

unsafe fn close_ctx() {
    let ctx = &mut *core::ptr::addr_of_mut!(CTX_MENU);
    if ctx.open {
        *ctx = ContextMenuState::CLOSED;
        CTX_PROG = None;
        CTX_TARGET = None;
        sync_ctx();
    }
}

unsafe fn send_perm_request(prog: &str, verb: u64) -> bool {
    let Some(packed) = sex_pdx::program_store::pack_name(prog.as_bytes()) else {
        return false;
    };
    crate::pdx_call(
        sex_pdx::program_store::SHELL_ROUTE_SLOT,
        sex_pdx::app_permissions::OP,
        packed[0],
        packed[1],
        verb,
    )
    .0 == 0
}

/// Receives tagged `sexfiles` replies for `sex_pdx::app_permissions::OP`.
pub unsafe fn receive_files(msg: &sex_pdx::PdxMessage) -> bool {
    if msg.type_id != 1 || msg.caller_pd != FILES_PD {
        return false;
    }
    let Some(rep) = sex_pdx::app_permissions::decode_reply(msg.arg0) else {
        return false;
    };
    let ctx = &mut *core::ptr::addr_of_mut!(CTX_MENU);
    if ctx.open && rep.ok {
        ctx.net_enabled = rep.effective_net;
        ctx.net_overridden = rep.overridden;
        ctx.default_net = rep.default_net;
        sync_ctx();
    }
    true
}

unsafe fn sync_display() {
    sync_results();
    let ctrl = &*core::ptr::addr_of!(CTRL);
    let (q0, q1, q2) = ctrl.wire_query();
    let _ = crate::pdx_call(sex_pdx::SLOT_DISPLAY, OP_SPOTLIGHT_QUERY, q0, q1, q2);
    let (w0, _, w2) = ctrl.wire();
    // The second word: the tiles this machine has no program for, so Display lists the
    // same tiles the Shell hit-tests (`spotlight::set_absent`).
    let _ = crate::pdx_call(sex_pdx::SLOT_DISPLAY, OP_SPOTLIGHT, w0, sex_pdx::spotlight::absent(), w2);
}

/// Files answered which launcher programs this machine has, and it differs: an open
/// launcher redraws without the missing tiles.
pub unsafe fn catalog_changed() {
    if is_open() { sync_display(); }
}

pub unsafe fn is_open() -> bool {
    (*core::ptr::addr_of!(CTRL)).is_open()
}

/// Whether open Spotlight covers screen point (`px`, `py`).
pub unsafe fn covers(px: i32, py: i32) -> bool {
    if !is_open() {
        return false;
    }
    let (x, y, w, h) = panel_rect();
    let (x, y) = (x as i32, y as i32);
    px >= x && py >= y && px < x + w as i32 && py < y + h as i32
}

/// Screen rectangle of Spotlight when open, used by Meta Control Hub to dock beside it.
pub unsafe fn panel_rect() -> (i16, i16, u16, u16) {
    let (w, h, bar_h) = (
        crate::desktop_width().max(0) as usize,
        crate::desktop_height().max(0) as usize,
        crate::desktop_bar_height().max(0) as usize,
    );
    sex_pdx::spotlight::Layout::new(w, h, bar_h, scale()).map_or((0, 0, 0, 0), |l| {
        (l.panel.0 as i16, l.panel.1 as i16, l.panel.2 as u16, l.panel.3 as u16)
    })
}

pub unsafe fn open() {
    // A graft or prune since the last look changes which tiles can start.
    crate::config_watch::ask_present();
    crate::sexport_titles::refresh();
    // Dismiss any open SilkBar dropdown or tray popup before showing Spotlight.
    crate::silkbar_menus_glue::close("spotlight");
    crate::bg_apps_glue::close("spotlight");
    if crate::TRAY_VIEW.menu != sex_pdx::tray::Menu::None {
        crate::tray_close();
    }
    if crate::COMMAND_PALETTE_OPEN {
        crate::toggle_command_palette();
    }
    crate::notify_center_glue::close("spotlight");
    (*core::ptr::addr_of_mut!(CTRL)).open();
    CTX_MENU = ContextMenuState::CLOSED;
    CTX_PROG = None;
    CTX_TARGET = None;
    LAST_QUERY = Query::new();
    LOGGED_QUERY = Query::new();
    ROWS_SENT = [false; RESULT_ROWS];
    sync_ctx();
    sync_display();
    crate::meta_hub_glue::sync_visibility();
    crate::gamepad_glue::refocus();
    sex_pdx::serial_record!("[shell.spotlight] open=1");
}

pub unsafe fn close(reason: &str) {
    close_ctx();
    if (*core::ptr::addr_of_mut!(CTRL)).close() {
        sync_display();
        crate::meta_hub_glue::sync_visibility();
        crate::gamepad_glue::refocus();
        sex_pdx::serial_record!("[shell.spotlight] open=0 reason={}", reason);
    }
}

pub unsafe fn toggle() -> bool {
    if is_open() {
        close("toggle");
        false
    } else {
        open();
        true
    }
}

/// Starts a shipped program by name (network granted where the program needs it).
pub unsafe fn start_program(name: &str) -> bool {
    launch_named_program(name, program_needs_network(name))
}

unsafe fn launch_named_program(name: &str, network: bool) -> bool {
    let Some(packed) = sex_pdx::program_store::pack_name(name.as_bytes()) else {
        return false;
    };
    let ok = crate::program_start_own(packed);
    if ok && network {
        crate::PROGRAM_NETWORK = true;
    }
    ok
}

pub(crate) fn program_needs_network(name: &str) -> bool {
    sex_pdx::app_permissions::default_network(name)
}

unsafe fn dispatch_launch(target: LaunchTarget) {
    match target {
        LaunchTarget::Browser => {
            let browser = crate::config_watch::default_browser();
            let _ = crate::spotlight_glue::start_program(browser);
        }
        LaunchTarget::Spindle => {
            if !launch_named_program("spindle", program_needs_network("spindle")) {
                let _ = crate::open_spindle_in_active_scene();
            }
        }
        LaunchTarget::Quil => {
            // The Quil program (Kate-style window); the built-in editor only if it is missing.
            if !launch_named_program("quil", program_needs_network("quil")) {
                let _ = crate::open_quil_in_active_scene();
            }
        }
        LaunchTarget::PdGraph => {
            // The Mesh program (system monitor); the Shell's text view only if it cannot start.
            if !launch_named_program("mesh", program_needs_network("mesh")) {
                let _ = crate::open_mesh_in_active_scene();
            }
        }
        LaunchTarget::Files => {
            if sex_pdx::display_boot::quiet_desktop() {
                let _ = crate::open_loom();
            } else if !launch_named_program("loom", program_needs_network("loom")) {
                let _ = crate::open_linen_in_active_scene();
            }
        }
        LaunchTarget::Settings => {
            if !launch_named_program("tatami", program_needs_network("tatami")) {
                crate::toggle_scene_settings_panel();
            }
        }
        LaunchTarget::Audio => {
            let audio = crate::config_watch::default_audio();
            if !launch_named_program(audio, program_needs_network(audio)) {
                crate::tray_toggle(sex_pdx::tray::Menu::Quick);
            }
        }
        LaunchTarget::Program(name) => {
            let resolved = resolve_program_alias(name);
            if !launch_named_program(resolved, program_needs_network(resolved)) {
                if let Some(smaller) = sex_pdx::spotlight::program_fallback(resolved) {
                    let _ = launch_named_program(smaller, program_needs_network(smaller));
                }
            }
        }
        LaunchTarget::Command(name) => {
            let _ = crate::launcher_command(name);
        }
        LaunchTarget::QueryProgram(query) => {
            let name = crate::config_watch::program_for(query.as_str().as_bytes())
                .unwrap_or_else(|| resolve_program_alias(query.as_str()));
            if !name.is_empty() && !launch_named_program(name, program_needs_network(name)) {
                if let Some(smaller) = sex_pdx::spotlight::program_fallback(name) {
                    let _ = launch_named_program(smaller, program_needs_network(smaller));
                }
            }
        }
    }
}

/// Handles keyboard input while Spotlight is open (search typing, arrows, Tab, Enter, Esc).
pub unsafe fn key(code: u8, value: u64) -> bool {
    let ctrl = &mut *core::ptr::addr_of_mut!(CTRL);
    if !ctrl.is_open() {
        return false;
    }
    if (*core::ptr::addr_of!(CTX_MENU)).open {
        if code == 0x01 && value == 1 {
            close_ctx();
            return true;
        }
        if value == 1 {
            close_ctx();
        }
    }
    if (code == 0x1C || code == 0x9C) && value == 1 && ctrl.state().result_sel.is_none() {
        let q = ctrl.state().query;
        if let Some(qcmd) = sex_pdx::meta_hub::parse_quick_command(q.as_str()) {
            ctrl.close();
            sync_display();
            let _ = crate::meta_hub_glue::execute_quick_command(qcmd);
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=quick_control");
            return true;
        }
    }
    let mods = crate::APP_MODIFIERS.key(code);
    match ctrl.handle_key(code, value, mods.control, mods.shift) {
        KeyOutcome::Ignored => false,
        KeyOutcome::Consumed => true,
        KeyOutcome::Redraw => {
            sync_display();
            true
        }
        KeyOutcome::Close => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=escape");
            true
        }
        KeyOutcome::Launch(target) => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=enter");
            dispatch_launch(target);
            true
        }
        KeyOutcome::Result(row) => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=result");
            run_result(row);
            true
        }
        KeyOutcome::ResultTab(row) => {
            let r = (*core::ptr::addr_of!(ROWS))[(row as usize).min(RESULT_ROWS - 1)];
            if voyeur::select_hit(r.hit) {
                voyeur::cycle();
            }
            true
        }
    }
}

/// Handles mouse button events while Spotlight is open (right-click on app tiles
/// opens the inline `+net` permissions popover).
pub unsafe fn button(btn: u8, pressed: bool) -> bool {
    let ctrl = &*core::ptr::addr_of!(CTRL);
    if !ctrl.is_open() || btn != 2 || !pressed {
        return false;
    }
    let (px, py) = (crate::POINTER_X, crate::POINTER_Y);
    let (w, h, bar_h) = (
        crate::desktop_width().max(0) as usize,
        crate::desktop_height().max(0) as usize,
        crate::desktop_bar_height().max(0) as usize,
    );
    if let Some((idx, prog, target)) = ctrl.right_click_tile(px, py, w, h, bar_h, scale()) {
        let def = sex_pdx::app_permissions::default_network(prog);
        CTX_MENU = ContextMenuState {
            open: true,
            tile_index: idx as u8,
            net_enabled: def,
            net_overridden: false,
            default_net: def,
            hover_row: None,
        };
        CTX_PROG = Some(prog);
        CTX_TARGET = Some(target);
        sync_ctx();
        let _ = send_perm_request(prog, sex_pdx::app_permissions::VERB_GET);
        sex_pdx::serial_record!("[shell.spotlight.ctx] open=1 tile={} prog={}", idx, prog);
        return true;
    }
    if (*core::ptr::addr_of!(CTX_MENU)).open {
        close_ctx();
        return true;
    }
    false
}

/// Handles a left mouse press while Spotlight is open (permissions popover, tile launch,
/// category switch, or outside dismiss).
pub unsafe fn press(px: i32, py: i32) -> bool {
    let ctrl = &mut *core::ptr::addr_of_mut!(CTRL);
    if !ctrl.is_open() {
        return false;
    }
    let (w, h, bar_h) = (
        crate::desktop_width().max(0) as usize,
        crate::desktop_height().max(0) as usize,
        crate::desktop_bar_height().max(0) as usize,
    );
    if (*core::ptr::addr_of!(CTX_MENU)).open {
        if let Some(layout) = sex_pdx::spotlight::Layout::new(w, h, bar_h, scale()) {
            let tile_idx = (*core::ptr::addr_of!(CTX_MENU)).tile_index as usize;
            if let Some(cl) = ContextMenuLayout::compute(&layout, tile_idx) {
                match cl.hit(px, py) {
                    ContextMenuHit::Row(CTX_ROW_NET) => {
                        let ctx = &mut *core::ptr::addr_of_mut!(CTX_MENU);
                        let next = !ctx.net_enabled;
                        ctx.net_enabled = next;
                        ctx.net_overridden = next != ctx.default_net;
                        sync_ctx();
                        if let Some(prog) = *core::ptr::addr_of!(CTX_PROG) {
                            let verb = if next {
                                sex_pdx::app_permissions::VERB_SET_NET_ON
                            } else {
                                sex_pdx::app_permissions::VERB_SET_NET_OFF
                            };
                            let _ = send_perm_request(prog, verb);
                            sex_pdx::serial_record!(
                                "[shell.spotlight.ctx.net] prog={} net={}",
                                prog,
                                next as u8
                            );
                        }
                        return true;
                    }
                    ContextMenuHit::Row(CTX_ROW_RESET) => {
                        let ctx = &mut *core::ptr::addr_of_mut!(CTX_MENU);
                        ctx.net_enabled = ctx.default_net;
                        ctx.net_overridden = false;
                        sync_ctx();
                        if let Some(prog) = *core::ptr::addr_of!(CTX_PROG) {
                            let _ = send_perm_request(prog, sex_pdx::app_permissions::VERB_RESET);
                            sex_pdx::serial_record!("[shell.spotlight.ctx.reset] prog={}", prog);
                        }
                        return true;
                    }
                    ContextMenuHit::Row(CTX_ROW_OPEN) => {
                        let target = (*core::ptr::addr_of_mut!(CTX_TARGET)).take();
                        close_ctx();
                        let _ = ctrl.close();
                        sync_display();
                        crate::meta_hub_glue::sync_visibility();
                        if let Some(t) = target {
                            dispatch_launch(t);
                        }
                        return true;
                    }
                    ContextMenuHit::Header => return true,
                    ContextMenuHit::Outside => {
                        close_ctx();
                        return true;
                    }
                    _ => return true,
                }
            }
        }
        close_ctx();
        return true;
    }
    match ctrl.handle_press(px, py, w, h, bar_h, scale()) {
        ClickOutcome::Ignored => false,
        ClickOutcome::Inside => true,
        ClickOutcome::Redraw => {
            sync_display();
            true
        }
        ClickOutcome::Dismiss => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=outside");
            true
        }
        ClickOutcome::Launch(target) => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=click");
            dispatch_launch(target);
            true
        }
        ClickOutcome::Result(row) => {
            sync_display();
            crate::meta_hub_glue::sync_visibility();
            sex_pdx::serial_record!("[shell.spotlight] open=0 reason=result_click");
            run_result(row);
            true
        }
    }
}

/// Main-loop poll: updates hovered tile / category pill highlight.
pub unsafe fn poll() {
    let ctrl = &mut *core::ptr::addr_of_mut!(CTRL);
    if !ctrl.is_open() {
        return;
    }
    let (px, py) = (crate::POINTER_X, crate::POINTER_Y);
    let (w, h, bar_h) = (
        crate::desktop_width().max(0) as usize,
        crate::desktop_height().max(0) as usize,
        crate::desktop_bar_height().max(0) as usize,
    );
    if (*core::ptr::addr_of!(CTX_MENU)).open {
        if let Some(layout) = sex_pdx::spotlight::Layout::new(w, h, bar_h, scale()) {
            let ctx = &mut *core::ptr::addr_of_mut!(CTX_MENU);
            if let Some(cl) = ContextMenuLayout::compute(&layout, ctx.tile_index as usize) {
                let next_hov = match cl.hit(px, py) {
                    ContextMenuHit::Row(r) => Some(r),
                    _ => None,
                };
                if ctx.hover_row != next_hov {
                    ctx.hover_row = next_hov;
                    sync_ctx();
                }
            }
        }
        return;
    }
    if ctrl.handle_hover(px, py, w, h, bar_h, scale()) {
        sync_display();
    }
}
