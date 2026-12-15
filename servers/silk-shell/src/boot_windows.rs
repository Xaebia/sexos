// SPDX-License-Identifier: GPL-3.0-only
//! Seed normal desktop frames minimized, before registration, tiling or first paint.
use super::*;

pub(super) fn quiet() -> bool {
    sex_pdx::display_boot::quiet_desktop() && sex_pdx::crash_log::restarts() == 0
}

/// The first window still owed: Spindle, the everyday terminal program.
static mut SPINDLE_PENDING: bool = false;
/// When the Shell first tried to start Spindle (0 = not yet).
static mut SPINDLE_SINCE: u64 = 0;
/// Spindle must have started by then, or Whorl (the recovery console) opens instead.
const SPINDLE_GIVE_UP_TICKS: u64 = 20_000;
/// The Tether app is owed once Spindle has started: every boot, so the x17 can be
/// reached and its tray shows the link without anyone opening it.
static mut TETHER_PENDING: bool = false;
static mut TETHER_SINCE: u64 = 0;
/// Give up on the Tether app after this long (the Spindle tether is the one that matters).
const TETHER_GIVE_UP_TICKS: u64 = 60_000;

/// On a quiet desktop the kernel never starts the old boot Quil (Linen is gone on the x17)
/// (`[bootgraph.boot.dormant]`). Their Shell frames are empty stand-ins with no program
/// behind them: nothing may bring one back on screen, and closing one only removes it.
pub(crate) fn dormant(sid: u64) -> bool {
    sex_pdx::display_boot::quiet_desktop() && sid == SURFACE_ID_QUIL
}

pub(super) unsafe fn initialize() {
    sex_pdx::serial_record!("[shell.boot.quiet] desktop={} restarts={}",
        sex_pdx::display_boot::quiet_desktop() as u8, sex_pdx::crash_log::restarts());
    // Spindle (and with it the saved tether) and the Tether app start on every boot:
    // after a crash-restart and with a restored session too, not only on a quiet desktop.
    SPINDLE_PENDING = true;
    TETHER_PENDING = true;
    // The BOOT Quil task stays dormant on the physical desktop and gets no frame:
    // its surface is only reserved, never a window or a running app.
    if sex_pdx::display_boot::quiet_desktop() { set_lifecycle_state(SURFACE_ID_QUIL, LifecycleState::Allocated); }
    // A Shell started again after a crash hides the stand-ins too: their programs are
    // as dormant as at boot.
    for sid in [SURFACE_ID_QUIL] {
        if !dormant(sid) { continue; }
        if let Some(frame) = frame_for_surface(sid) {
            set_frame_minimized(frame, true);
            set_lifecycle_state(sid, LifecycleState::Minimized);
        }
    }
    if !quiet() { return; }
    FOCUSED_SURFACE_ID = 0;
}

/// A running Spindle program (the terminal, not Whorl), if any.
unsafe fn spindle_running() -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| !entry.dead && !entry.retired && !entry.close_pending
        && crate::program_notify::name(entry.target) == Some("spindle"))
}

/// A running program by store name.
unsafe fn program_running(name: &str) -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| !entry.dead && !entry.retired && !entry.close_pending
        && crate::program_notify::name(entry.target) == Some(name))
}

/// After Spindle: the Tether app, unless one already runs (a restored session).
unsafe fn poll_tether(now: u64) {
    if !TETHER_PENDING || SPINDLE_PENDING || crate::lock::locked() { return; }
    if TETHER_SINCE == 0 { TETHER_SINCE = now.max(1); }
    if program_running("tether") {
        TETHER_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.tether] open=0 reason=running");
    } else if crate::spotlight_glue::start_program("tether") {
        TETHER_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.tether] open=1 program=tether waited_ms={}", now.wrapping_sub(TETHER_SINCE));
    } else if now.wrapping_sub(TETHER_SINCE) >= TETHER_GIVE_UP_TICKS {
        TETHER_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.tether] open=0 reason=gave_up");
    }
}

/// Boot opens the desktop and Spindle, nothing else. Whorl stays a hidden recovery
/// console (Super+Enter, Scroll Lock). Spindle starts once the settings are read, so
/// its first frame is in the saved theme, and once no other start holds the program
/// store (a restored session's programs take turns with it).
pub(super) unsafe fn poll() {
    if !SPINDLE_PENDING && !TETHER_PENDING { return; }
    let now = sex_pdx::get_ticks();
    poll_tether(now);
    if !SPINDLE_PENDING || crate::lock::locked() || !crate::config_watch::current() { return; }
    if SPINDLE_SINCE == 0 { SPINDLE_SINCE = now.max(1); }
    // A restored session brought Spindle back. Another focused window does not stop
    // it: Spindle carries the saved tether, which must come up on every boot.
    if spindle_running() {
        SPINDLE_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=running");
        return;
    }
    let started = sex_pdx::program_store::pack_name(b"spindle").is_some_and(|name| program_start_own(name));
    if started {
        SPINDLE_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.spindle] open=1 program=spindle waited_ms={}", now.wrapping_sub(SPINDLE_SINCE));
    } else if now.wrapping_sub(SPINDLE_SINCE) >= SPINDLE_GIVE_UP_TICKS && open_spindle_in_active_scene() {
        SPINDLE_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.spindle] open=1 program=whorl reason=spindle_did_not_start surface={}", SURFACE_ID_SPINDLE);
    } else if now.wrapping_sub(SPINDLE_SINCE) >= 3 * SPINDLE_GIVE_UP_TICKS {
        SPINDLE_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=gave_up");
    }
}

/// An existing Loom owns the shortcut even while its window is being created.
pub(super) unsafe fn loom_surface() -> Option<u64> {
    APP_CUSTODY.iter().flatten().find(|entry| {
        !entry.dead && !entry.retired && !entry.close_pending &&
            (crate::program_notify::name(entry.target) == Some("loom") ||
             bg_apps_glue::launch_title(entry.target).is_some_and(|name| name.starts_with(b"Loom\0")))
    }).map(|entry| entry.shell_surface().unwrap_or(entry.surface))
}

pub(super) unsafe fn focus_loom(sid: u64) -> bool {
    if !surface_is_alive(sid) { return false; }
    let Some(frame_id) = frame_for_surface(sid) else { return false; };
    let Some(frame) = FRAMES.iter().flatten().find(|frame| frame.frame_id == frame_id) else {
        return false;
    };
    if frame.flags & FRAME_FLAG_PARKED != 0 { return reopen_parked_surface(sid); }
    if frame.scene_id != ACTIVE_SCENE_IDX && (frame.scene_id as usize) < WORKSPACE_COUNT as usize {
        switch_scene(frame.scene_id);
    }
    if frame_is_minimized(frame_id) { return restore_minimized_frame(frame_id); }
    try_set_focus(sid)
}
