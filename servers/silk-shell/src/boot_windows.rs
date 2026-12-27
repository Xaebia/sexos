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
/// When boot first owed Spindle, and whether the wait was reported.
static mut WAIT_SINCE: u64 = 0;
static mut WAIT_TOLD: u8 = 0;
static mut TANTALIZE_SCHED: Option<sex_init::TantalizeScheduler> = None;

pub(super) unsafe fn initialize() {
    TANTALIZE_SCHED = sex_init::TantalizeScheduler::from_table(&sex_init::default_sexos_table(), sex_pdx::get_ticks()).ok();
    if let Some(sched) = (*core::ptr::addr_of_mut!(TANTALIZE_SCHED)).as_mut() {
        let now = sex_pdx::get_ticks();
        for ready in ["sexdisplay", "sexdrive", "sexinput", "sexfiles", "silk-shell"] {
            sched.mark_ready(ready, now);
        }
        let _ = sched.poll_ready(now);
    }
    sex_pdx::serial_record!("[shell.boot.quiet] desktop={} restarts={}",
        sex_pdx::display_boot::quiet_desktop() as u8, sex_pdx::crash_log::restarts());
    // On a quiet desktop Spindle (and with it the saved tether) starts on every boot:
    // after a crash-restart and with a restored session too. The Tether app is opened
    // by Spindle when it starts a saved tether, so a machine with none (the CI's VMs)
    // gets no extra window.
    if sex_pdx::display_boot::quiet_desktop() { SPINDLE_PENDING = true; }
    if sex_pdx::display_boot::quiet_desktop() {
        for sid in [SURFACE_ID_LINEN, SURFACE_ID_QUIL] {
            if let Some(frame) = frame_for_surface(sid) {
                set_frame_minimized(frame, true);
            }
            set_lifecycle_state(sid, LifecycleState::Minimized);
        }
        FOCUSED_SURFACE_ID = 0;
    }
}

/// While boot still owes Spindle, the Shell's idle wait wakes quickly during the first
/// second (10 ms) so Spindle launches immediately when settings land, then backs off to
/// 25 ms and 100 ms so waiting never busy-spins.
pub(super) unsafe fn next_wake() -> Option<u64> {
    if !SPINDLE_PENDING {
        return None;
    }
    let waited = if WAIT_SINCE == 0 {
        0
    } else {
        sex_pdx::get_ticks().wrapping_sub(WAIT_SINCE)
    };
    Some(if waited < 1_000 {
        10
    } else if waited < 5_000 {
        25
    } else {
        100
    })
}
/// True while boot_windows is still deciding or starting Spindle (so `startup::poll`
/// lets Spindle open first without another startup window stealing initial focus).
pub(super) unsafe fn spindle_pending() -> bool { SPINDLE_PENDING }

/// Records `[boot.desktop.shown]` from authenticated Display (PD 1) and unlocks
/// deferred `PostDesktop` Tantalize services without disturbing Spindle priority.
pub(super) unsafe fn mark_desktop_shown(now_ms: u64) {
    if let Some(sched) = (*core::ptr::addr_of_mut!(TANTALIZE_SCHED)).as_mut() {
        if sched.on_desktop_shown(now_ms) {
            let launched = sched.poll_ready(now_ms);
            sex_pdx::serial_record!(
                "[tantalize.desktop_shown] ms={} released={}",
                now_ms,
                launched.len()
            );
        }
    }
}

/// Packed `(pre, ess, post, desktop_shown)` statistics for authorized callers (`OP_TANTALIZE_STATS`).
pub(super) unsafe fn tantalize_stats_word() -> u64 {
    if let Some(sched) = (*core::ptr::addr_of!(TANTALIZE_SCHED)).as_ref() {
        let (pre, ess, post) = sched.counts_by_stage();
        sex_init::pack_tantalize_stats(pre, ess, post, sched.desktop_shown())
    } else {
        sex_init::pack_tantalize_stats(0, 0, 0, false)
    }
}

/// A running Spindle program (the terminal, not Whorl), if any.
unsafe fn spindle_running() -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| !entry.dead && !entry.retired && !entry.close_pending
        && crate::program_notify::name(entry.target) == Some("spindle"))
}

/// Boot opens the desktop and Spindle, nothing else. Whorl stays a hidden recovery
/// console (Super+Enter, Scroll Lock). Spindle starts once the settings are read, so
/// its first frame is in the saved theme, and once no other start holds the program
/// store (a restored session's programs take turns with it).
pub(super) unsafe fn poll() {
    if !SPINDLE_PENDING { return; }
    let now = sex_pdx::get_ticks();
    if WAIT_SINCE == 0 { WAIT_SINCE = now.max(1); }
    // Once, if Spindle is still owed after a few seconds: what it waits for.
    let waited = now.wrapping_sub(WAIT_SINCE);
    if (WAIT_TOLD == 0 && waited >= 5_000) || (WAIT_TOLD == 1 && waited >= 30_000) {
        WAIT_TOLD += 1;
        program_rows_record();
        sex_pdx::serial_record!("[shell.boot.spindle.wait] locked={} config={} reading={} rebirth={} asker={} records={} free_row={} restricted={}",
            crate::lock::locked() as u8, crate::config_watch::current() as u8, PROGRAM_READING as u8, PROGRAM_REBIRTH.is_some() as u8,
            LAUNCH_ASKER.is_some() as u8, (RECORD_SPAWN_WANTED != 0) as u8, program_free_row().is_some() as u8, restricted_routes::busy() as u8);
    }
    if crate::lock::locked() || !crate::config_watch::current() { return; }
    let startup_mask = sex_config::effective_startup_mask(
        crate::config_watch::value(sex_config::id::STARTUP),
        crate::config_watch::value(sex_config::id::STARTUP_CUSTOMIZED) != 0,
    );
    if !crate::startup::should_boot_spindle(startup_mask) {
        SPINDLE_PENDING = false;
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=disabled_in_settings");
        return;
    }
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
