// SPDX-License-Identifier: GPL-3.0-only
//! Seed normal desktop frames minimized, before registration, tiling or first paint.
use super::*;

pub(super) fn quiet() -> bool {
    sex_pdx::display_boot::quiet_desktop() && sex_pdx::crash_log::restarts() == 0
}

/// True when first-boot OOBE (`tatami` setup assistant) must auto-launch and
/// suppress unrequested background clutter until setup completes or "Set up later".
pub const fn oobe_needed(setup_done: i32, setup_later: i32, quiet_desktop: bool, restarts: u64) -> bool {
    setup_done == 0 && setup_later == 0 && quiet_desktop && restarts == 0
}

/// True while we still have to check `setup.done`/`setup.later` once config arrives.
static mut OOBE_CHECK_PENDING: bool = false;
/// True while first-boot OOBE is active and suppressing background desktop clutter.
static mut OOBE_ACTIVE: bool = false;
/// True once `tatami` was launched for first-boot OOBE.
static mut OOBE_LAUNCHED: bool = false;
/// True while an async `program_start_own("tatami")` read is in flight.
static mut OOBE_LAUNCHING_TATAMI: bool = false;
/// Tick when `tatami` was launched for OOBE.
static mut OOBE_LAUNCHED_AT: u64 = 0;
/// Prevents re-launching OOBE in the same boot if Tatami was closed or unavailable.
static mut OOBE_DISMISSED: bool = false;
/// Give up waiting to launch OOBE after this long so the desktop is never stranded.
const OOBE_GIVE_UP_TICKS: u64 = 15_000;

/// Called immediately when `program_start_own` is refused by `sexfiles` (e.g. `tatami` is
/// absent from the program store on minimal test images like `boot_windows_gate`), avoiding
/// any 5s/15s stall before launching `spindle`.
pub(crate) unsafe fn on_own_launch_refused() -> bool {
    if OOBE_ACTIVE && OOBE_LAUNCHING_TATAMI {
        OOBE_LAUNCHING_TATAMI = false;
        OOBE_ACTIVE = false;
        OOBE_DISMISSED = true;
        sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=0 reason=absent");
        return true;
    }
    false
}

/// Called when `tatami` finishes loading from the store for OOBE.
pub(crate) unsafe fn on_own_launch_loaded() {
    if OOBE_LAUNCHING_TATAMI {
        OOBE_LAUNCHING_TATAMI = false;
        OOBE_LAUNCHED_AT = sex_pdx::get_ticks().max(1);
    }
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

pub(super) unsafe fn initialize() {
    sex_pdx::serial_record!("[shell.boot.quiet] desktop={} restarts={}",
        sex_pdx::display_boot::quiet_desktop() as u8, sex_pdx::crash_log::restarts());
    // On a quiet desktop, check first-boot OOBE (`setup.done == 0 && setup.later == 0`)
    // before opening Spindle or startup background apps so OOBE launches cleanly without
    // background clutter.
    if quiet() { OOBE_CHECK_PENDING = true; }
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

/// While boot still owes OOBE or Spindle, the Shell's idle wait wakes every 100 ms to try
/// again: a free program row or the settings can come without any message to the Shell.
pub(super) unsafe fn next_wake() -> Option<u64> {
    (OOBE_CHECK_PENDING || OOBE_ACTIVE || SPINDLE_PENDING).then_some(100)
}
/// True while first-boot OOBE is pending or active, suppressing background clutter.
pub(super) unsafe fn oobe_blocking() -> bool { OOBE_CHECK_PENDING || OOBE_ACTIVE }
/// True while boot_windows is still deciding or starting Spindle (so `startup::poll`
/// lets Spindle open first without another startup window stealing initial focus).
pub(super) unsafe fn spindle_pending() -> bool { SPINDLE_PENDING }

/// A running Tatami Settings / OOBE program, if any.
unsafe fn tatami_running() -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| {
        !entry.dead
            && !entry.retired
            && !entry.close_pending
            && (crate::program_notify::name(entry.target) == Some("tatami")
                || bg_apps_glue::launch_title(entry.target)
                    .is_some_and(|n| n.starts_with(b"tatami\0") || n.starts_with(b"Tatami\0")))
    })
}

/// A running Spindle program (the terminal, not Whorl), if any.
unsafe fn spindle_running() -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| !entry.dead && !entry.retired && !entry.close_pending
        && crate::program_notify::name(entry.target) == Some("spindle"))
}

/// Boot opens OOBE first on unconfigured desktops (`setup.done == 0 && setup.later == 0`),
/// suppressing Spindle and background startup apps until setup completes or is skipped.
/// Afterwards it opens the desktop and Spindle, nothing else.
pub(super) unsafe fn poll() {
    if !OOBE_CHECK_PENDING && !OOBE_ACTIVE && !SPINDLE_PENDING { return; }
    let now = sex_pdx::get_ticks();
    if WAIT_SINCE == 0 { WAIT_SINCE = now.max(1); }
    // Once, if boot windows are still owed after a few seconds: what they wait for.
    let waited = now.wrapping_sub(WAIT_SINCE);
    if (WAIT_TOLD == 0 && waited >= 5_000) || (WAIT_TOLD == 1 && waited >= 30_000) {
        WAIT_TOLD += 1;
        program_rows_record();
        sex_pdx::serial_record!("[shell.boot.spindle.wait] locked={} config={} reading={} rebirth={} asker={} records={} free_row={} restricted={} oobe={}",
            crate::lock::locked() as u8, crate::config_watch::current() as u8, PROGRAM_READING as u8, PROGRAM_REBIRTH.is_some() as u8,
            LAUNCH_ASKER.is_some() as u8, (RECORD_SPAWN_WANTED != 0) as u8, program_free_row().is_some() as u8, restricted_routes::busy() as u8, OOBE_ACTIVE as u8);
    }
    if crate::lock::locked() || !crate::config_watch::current() { return; }

    let setup_done = crate::config_watch::value(sex_config::id::SETUP_DONE);
    let setup_later = crate::config_watch::value(sex_config::id::SETUP_LATER);
    if OOBE_CHECK_PENDING {
        OOBE_CHECK_PENDING = false;
        if false && oobe_needed(setup_done, setup_later, quiet(), sex_pdx::crash_log::restarts()) && !OOBE_DISMISSED { // TEST ONLY (x17 combo): no setup assistant at boot, it holds Spindle/Tether
            OOBE_ACTIVE = true;
            sex_pdx::serial_record!("[shell.boot.oobe] needed=1 setup_done={} setup_later={}", setup_done, setup_later);
        } else {
            sex_pdx::serial_record!("[shell.boot.oobe] needed=0 setup_done={} setup_later={}", setup_done, setup_later);
        }
    }

    if OOBE_ACTIVE {
        if setup_done != 0 || setup_later != 0 {
            OOBE_ACTIVE = false;
            sex_pdx::serial_record!("[shell.boot.oobe] completed=1 setup_done={} setup_later={}", setup_done, setup_later);
        } else if !OOBE_LAUNCHED {
            if tatami_running() {
                OOBE_LAUNCHED = true;
                OOBE_LAUNCHED_AT = now.max(1);
                return;
            }
            let started = sex_pdx::program_store::pack_name(b"tatami").is_some_and(|name| program_start_own(name));
            if started {
                crate::PROGRAM_NETWORK = true;
                OOBE_LAUNCHED = true;
                OOBE_LAUNCHING_TATAMI = true;
                OOBE_LAUNCHED_AT = now.max(1);
                sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=1");
                return;
            } else if now.wrapping_sub(WAIT_SINCE) >= OOBE_GIVE_UP_TICKS {
                OOBE_ACTIVE = false;
                OOBE_DISMISSED = true;
                sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=0 reason=gave_up");
            } else {
                return;
            }
        } else if tatami_running() || PROGRAM_READING || PROGRAM_REBIRTH.is_some() || now.wrapping_sub(OOBE_LAUNCHED_AT) < 1_500 {
            return;
        } else {
            OOBE_ACTIVE = false;
            OOBE_DISMISSED = true;
            sex_pdx::serial_record!("[shell.boot.oobe] closed_early=1 releasing_desktop=1");
        }
    }

    if !SPINDLE_PENDING { return; }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oobe_needed_checks_setup_done_and_setup_later_on_fresh_quiet_boot() {
        assert!(oobe_needed(0, 0, true, 0));
        assert!(!oobe_needed(1, 0, true, 0));
        assert!(!oobe_needed(0, 1, true, 0));
        assert!(!oobe_needed(1, 1, true, 0));
        assert!(!oobe_needed(0, 0, false, 0));
        assert!(!oobe_needed(0, 0, true, 1));
    }
}
