// SPDX-License-Identifier: GPL-3.0-only
//! Seed normal desktop frames minimized, before registration, tiling or first paint,
//! and coordinate first-boot OOBE (`tatami`) and primary terminal/Tether (`spindle`).
#[cfg(not(test))]
use super::*;

use sex_config::wire::evidence;

/// Give up waiting to launch OOBE after this long so the desktop is never stranded.
pub const OOBE_GIVE_UP_TICKS: u64 = 15_000;
/// Spindle must have started by then, or Whorl (the recovery console) opens instead.
pub const SPINDLE_GIVE_UP_TICKS: u64 = 20_000;

/// Real on-disk evidence gathered from `sexfiles` before deciding whether a machine is a
/// truly fresh install or an upgraded/already-configured system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskEvidence {
    pub has_home: bool,
    pub has_login_or_passkey: bool,
    pub has_settings: bool,
    pub has_tether: bool,
    pub has_wifi: bool,
}

impl DiskEvidence {
    pub const FRESH: Self = Self {
        has_home: false,
        has_login_or_passkey: false,
        has_settings: false,
        has_tether: false,
        has_wifi: false,
    };

    pub const fn from_flags(flags: i32) -> Self {
        Self {
            has_home: flags & evidence::HOME != 0,
            has_login_or_passkey: flags & (evidence::ACCOUNT | evidence::PASSWORD) != 0,
            has_settings: flags & evidence::SETTINGS != 0,
            has_tether: flags & evidence::TETHER != 0,
            has_wifi: flags & evidence::WIFI != 0,
        }
    }

    pub const fn to_flags(self) -> i32 {
        (if self.has_home { evidence::HOME } else { 0 })
            | (if self.has_login_or_passkey {
                evidence::ACCOUNT | evidence::PASSWORD
            } else {
                0
            })
            | (if self.has_settings { evidence::SETTINGS } else { 0 })
            | (if self.has_tether { evidence::TETHER } else { 0 })
            | (if self.has_wifi { evidence::WIFI } else { 0 })
    }

    pub const fn any_existing(self) -> bool {
        self.has_home
            || self.has_login_or_passkey
            || self.has_settings
            || self.has_tether
            || self.has_wifi
    }
}

/// True when first-boot OOBE (`tatami` setup assistant) must auto-launch:
/// only on a genuinely fresh quiet desktop (`setup.done == 0 && setup.later == 0`,
/// `restarts == 0`, and zero existing user/home/settings/Tether evidence on disk).
pub const fn oobe_needed(
    setup_done: i32,
    setup_later: i32,
    quiet_desktop: bool,
    restarts: u64,
    disk: DiskEvidence,
) -> bool {
    setup_done == 0
        && setup_later == 0
        && quiet_desktop
        && restarts == 0
        && !disk.any_existing()
}

/// True when an upgraded or pre-configured system booted with `setup.done == 0 && setup.later == 0`
/// and must silently set `setup.later = 1` without launching `tatami` or touching settings.
pub const fn should_auto_defer(
    setup_done: i32,
    setup_later: i32,
    quiet_desktop: bool,
    restarts: u64,
    disk: DiskEvidence,
) -> bool {
    setup_done == 0
        && setup_later == 0
        && quiet_desktop
        && restarts == 0
        && disk.any_existing()
}

/// Pure boot-window state machine shared between the live Shell and host tests.
#[derive(Clone, Copy, Debug)]
pub struct BootState {
    pub oobe_check_pending: bool,
    pub oobe_active: bool,
    pub oobe_launched: bool,
    pub oobe_launching_tatami: bool,
    pub oobe_launched_at: u64,
    pub oobe_dismissed: bool,
    pub spindle_pending: bool,
    pub spindle_since: u64,
    pub wait_since: u64,
    pub wait_told: u8,
}

impl BootState {
    pub const fn new() -> Self {
        Self {
            oobe_check_pending: false,
            oobe_active: false,
            oobe_launched: false,
            oobe_launching_tatami: false,
            oobe_launched_at: 0,
            oobe_dismissed: false,
            spindle_pending: false,
            spindle_since: 0,
            wait_since: 0,
            wait_told: 0,
        }
    }

    pub fn initialize(&mut self, quiet_desktop: bool, restarts: u64) {
        let quiet = quiet_desktop && restarts == 0;
        if quiet {
            self.oobe_check_pending = true;
        }
        if quiet_desktop {
            self.spindle_pending = true;
        }
    }

    pub const fn next_wake(&self) -> Option<u64> {
        if self.oobe_check_pending || self.oobe_active || self.spindle_pending {
            Some(100)
        } else {
            None
        }
    }

    pub const fn oobe_blocking(&self) -> bool {
        self.oobe_check_pending || self.oobe_active
    }

    pub fn on_own_launch_refused(&mut self) -> bool {
        if self.oobe_active && self.oobe_launching_tatami {
            self.oobe_launching_tatami = false;
            self.oobe_active = false;
            self.oobe_dismissed = true;
            return true;
        }
        false
    }

    pub fn on_own_launch_loaded(&mut self, now: u64) {
        if self.oobe_launching_tatami {
            self.oobe_launching_tatami = false;
            self.oobe_launched_at = now.max(1);
        }
    }

    pub fn step(&mut self, host: &mut impl BootHost) {
        if !self.oobe_check_pending && !self.oobe_active && !self.spindle_pending {
            return;
        }
        let now = host.now();
        if self.wait_since == 0 {
            self.wait_since = now.max(1);
        }
        let waited = now.wrapping_sub(self.wait_since);
        if (self.wait_told == 0 && waited >= 5_000) || (self.wait_told == 1 && waited >= 30_000) {
            self.wait_told += 1;
            host.on_wait_timeout(self.oobe_active);
        }
        if host.locked() || !host.config_current() {
            return;
        }

        let setup_done = host.setup_done();
        let setup_later = host.setup_later();
        let quiet = host.quiet();
        let restarts = host.restarts();

        if self.oobe_check_pending {
            self.oobe_check_pending = false;
            let ev = DiskEvidence::from_flags(host.boot_evidence());
            if should_auto_defer(setup_done, setup_later, quiet, restarts, ev) {
                host.set_setup_later(1);
                self.oobe_active = false;
                self.oobe_dismissed = true;
                host.on_oobe_auto_deferred(ev);
            } else if oobe_needed(setup_done, setup_later, quiet, restarts, ev) && !self.oobe_dismissed {
                self.oobe_active = true;
                host.on_oobe_needed(setup_done, setup_later);
            } else {
                host.on_oobe_not_needed(setup_done, setup_later);
            }
        }

        // Spindle + Tether are NEVER held behind OOBE: start Spindle immediately on boot
        // even when first-boot OOBE (`tatami`) opens on a genuinely fresh disk.
        if self.spindle_pending {
            if !host.should_boot_spindle() {
                self.spindle_pending = false;
                host.on_spindle_disabled();
            } else {
                if self.spindle_since == 0 {
                    self.spindle_since = now.max(1);
                }
                if host.spindle_running() {
                    self.spindle_pending = false;
                    host.on_spindle_already_running();
                } else if host.start_spindle() {
                    self.spindle_pending = false;
                    host.on_spindle_started(now.wrapping_sub(self.spindle_since));
                } else if now.wrapping_sub(self.spindle_since) >= SPINDLE_GIVE_UP_TICKS
                    && host.open_whorl_fallback()
                {
                    self.spindle_pending = false;
                    host.on_whorl_fallback();
                } else if now.wrapping_sub(self.spindle_since) >= 3 * SPINDLE_GIVE_UP_TICKS {
                    self.spindle_pending = false;
                    host.on_spindle_gave_up();
                }
            }
        }

        if self.oobe_active {
            if setup_done != 0 || setup_later != 0 {
                self.oobe_active = false;
                self.oobe_dismissed = true;
                host.on_oobe_completed(setup_done, setup_later);
            } else if !self.oobe_launched {
                if host.tatami_running() {
                    self.oobe_launched = true;
                    self.oobe_launched_at = now.max(1);
                } else if host.start_tatami() {
                    self.oobe_launched = true;
                    self.oobe_launching_tatami = true;
                    self.oobe_launched_at = now.max(1);
                    host.on_oobe_tatami_launched();
                } else if now.wrapping_sub(self.wait_since) >= OOBE_GIVE_UP_TICKS {
                    self.oobe_active = false;
                    self.oobe_dismissed = true;
                    host.on_oobe_gave_up();
                }
            } else if !host.tatami_running()
                && !host.reading_busy()
                && now.wrapping_sub(self.oobe_launched_at) >= 1_500
            {
                self.oobe_active = false;
                self.oobe_dismissed = true;
                host.on_oobe_closed_early();
            }
        }
    }
}

pub trait BootHost {
    fn now(&self) -> u64;
    fn locked(&self) -> bool;
    fn config_current(&self) -> bool;
    fn setup_done(&self) -> i32;
    fn setup_later(&self) -> i32;
    fn boot_evidence(&self) -> i32;
    fn quiet(&self) -> bool;
    fn restarts(&self) -> u64;
    fn reading_busy(&self) -> bool;
    fn tatami_running(&self) -> bool;
    fn spindle_running(&self) -> bool;
    fn should_boot_spindle(&self) -> bool;
    fn set_setup_later(&mut self, value: i32);
    fn start_tatami(&mut self) -> bool;
    fn start_spindle(&mut self) -> bool;
    fn open_whorl_fallback(&mut self) -> bool;

    fn on_wait_timeout(&mut self, _oobe_active: bool) {}
    fn on_oobe_auto_deferred(&mut self, _ev: DiskEvidence) {}
    fn on_oobe_needed(&mut self, _setup_done: i32, _setup_later: i32) {}
    fn on_oobe_not_needed(&mut self, _setup_done: i32, _setup_later: i32) {}
    fn on_oobe_completed(&mut self, _setup_done: i32, _setup_later: i32) {}
    fn on_oobe_tatami_launched(&mut self) {}
    fn on_oobe_gave_up(&mut self) {}
    fn on_oobe_closed_early(&mut self) {}
    fn on_spindle_disabled(&mut self) {}
    fn on_spindle_already_running(&mut self) {}
    fn on_spindle_started(&mut self, _waited_ms: u64) {}
    fn on_whorl_fallback(&mut self) {}
    fn on_spindle_gave_up(&mut self) {}
}

#[cfg(not(test))]
static mut STATE: BootState = BootState::new();

#[cfg(not(test))]
fn state() -> &'static mut BootState {
    unsafe { &mut *core::ptr::addr_of_mut!(STATE) }
}

#[cfg(not(test))]
pub(super) fn quiet() -> bool {
    sex_pdx::display_boot::quiet_desktop() && sex_pdx::crash_log::restarts() == 0
}

#[cfg(not(test))]
pub(crate) unsafe fn on_own_launch_refused() -> bool {
    if state().on_own_launch_refused() {
        sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=0 reason=absent");
        return true;
    }
    false
}

#[cfg(not(test))]
pub(crate) unsafe fn on_own_launch_loaded() {
    state().on_own_launch_loaded(sex_pdx::get_ticks());
}

#[cfg(not(test))]
pub(super) unsafe fn initialize() {
    let quiet_desktop = sex_pdx::display_boot::quiet_desktop();
    let restarts = sex_pdx::crash_log::restarts();
    sex_pdx::serial_record!("[shell.boot.quiet] desktop={} restarts={}", quiet_desktop as u8, restarts);
    state().initialize(quiet_desktop, restarts);
    if quiet_desktop {
        for sid in [SURFACE_ID_LINEN, SURFACE_ID_QUIL] {
            if let Some(frame) = frame_for_surface(sid) {
                set_frame_minimized(frame, true);
            }
            set_lifecycle_state(sid, LifecycleState::Minimized);
        }
        FOCUSED_SURFACE_ID = 0;
    }
}

#[cfg(not(test))]
pub(super) unsafe fn next_wake() -> Option<u64> {
    state().next_wake()
}

#[cfg(not(test))]
pub(super) unsafe fn oobe_blocking() -> bool {
    state().oobe_blocking()
}

#[cfg(not(test))]
pub(super) unsafe fn spindle_pending() -> bool {
    state().spindle_pending
}

#[cfg(not(test))]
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

#[cfg(not(test))]
unsafe fn spindle_running() -> bool {
    APP_CUSTODY.iter().flatten().any(|entry| {
        !entry.dead
            && !entry.retired
            && !entry.close_pending
            && crate::program_notify::name(entry.target) == Some("spindle")
    })
}

#[cfg(not(test))]
struct RealHost;

#[cfg(not(test))]
impl BootHost for RealHost {
    fn now(&self) -> u64 { sex_pdx::get_ticks() }
    fn locked(&self) -> bool { crate::lock::locked() }
    fn config_current(&self) -> bool { crate::config_watch::current() }
    fn setup_done(&self) -> i32 { crate::config_watch::value(sex_config::id::SETUP_DONE) }
    fn setup_later(&self) -> i32 { crate::config_watch::value(sex_config::id::SETUP_LATER) }
    fn boot_evidence(&self) -> i32 { crate::config_watch::boot_evidence() }
    fn quiet(&self) -> bool { quiet() }
    fn restarts(&self) -> u64 { sex_pdx::crash_log::restarts() }
    fn reading_busy(&self) -> bool { unsafe { PROGRAM_READING || PROGRAM_REBIRTH.is_some() } }
    fn tatami_running(&self) -> bool { unsafe { tatami_running() } }
    fn spindle_running(&self) -> bool { unsafe { spindle_running() } }

    fn should_boot_spindle(&self) -> bool {
        let mask = sex_config::effective_startup_mask(
            crate::config_watch::value(sex_config::id::STARTUP),
            crate::config_watch::value(sex_config::id::STARTUP_CUSTOMIZED) != 0,
        );
        crate::startup::should_boot_spindle(mask)
    }

    fn set_setup_later(&mut self, value: i32) {
        crate::config_watch::changed_here(sex_config::id::SETUP_LATER, value);
    }

    fn start_tatami(&mut self) -> bool {
        let started = unsafe {
            sex_pdx::program_store::pack_name(b"tatami")
                .is_some_and(|name| program_start_own(name))
        };
        if started {
            unsafe { crate::PROGRAM_NETWORK = true; }
        }
        started
    }

    fn start_spindle(&mut self) -> bool {
        unsafe {
            sex_pdx::program_store::pack_name(b"spindle")
                .is_some_and(|name| program_start_own(name))
        }
    }

    fn open_whorl_fallback(&mut self) -> bool {
        unsafe { open_spindle_in_active_scene() }
    }

    fn on_wait_timeout(&mut self, oobe_active: bool) {
        unsafe {
            program_rows_record();
            sex_pdx::serial_record!(
                "[shell.boot.spindle.wait] locked={} config={} reading={} rebirth={} asker={} records={} free_row={} restricted={} oobe={}",
                crate::lock::locked() as u8,
                crate::config_watch::current() as u8,
                PROGRAM_READING as u8,
                PROGRAM_REBIRTH.is_some() as u8,
                LAUNCH_ASKER.is_some() as u8,
                (RECORD_SPAWN_WANTED != 0) as u8,
                program_free_row().is_some() as u8,
                restricted_routes::busy() as u8,
                oobe_active as u8
            );
        }
    }

    fn on_oobe_auto_deferred(&mut self, ev: DiskEvidence) {
        sex_pdx::serial_record!(
            "[shell.boot.oobe] needed=0 reason=upgraded_system setup_later=1 evidence={:#x}",
            ev.to_flags()
        );
    }

    fn on_oobe_needed(&mut self, setup_done: i32, setup_later: i32) {
        sex_pdx::serial_record!(
            "[shell.boot.oobe] needed=1 setup_done={} setup_later={}",
            setup_done,
            setup_later
        );
    }

    fn on_oobe_not_needed(&mut self, setup_done: i32, setup_later: i32) {
        sex_pdx::serial_record!(
            "[shell.boot.oobe] needed=0 setup_done={} setup_later={}",
            setup_done,
            setup_later
        );
    }

    fn on_oobe_completed(&mut self, setup_done: i32, setup_later: i32) {
        sex_pdx::serial_record!(
            "[shell.boot.oobe] completed=1 setup_done={} setup_later={}",
            setup_done,
            setup_later
        );
    }

    fn on_oobe_tatami_launched(&mut self) {
        sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=1");
    }

    fn on_oobe_gave_up(&mut self) {
        sex_pdx::serial_record!("[shell.boot.oobe] launch=tatami ok=0 reason=gave_up");
    }

    fn on_oobe_closed_early(&mut self) {
        sex_pdx::serial_record!("[shell.boot.oobe] closed_early=1 releasing_desktop=1");
    }

    fn on_spindle_disabled(&mut self) {
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=disabled_in_settings");
    }

    fn on_spindle_already_running(&mut self) {
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=running");
    }

    fn on_spindle_started(&mut self, waited_ms: u64) {
        sex_pdx::serial_record!(
            "[shell.boot.spindle] open=1 program=spindle waited_ms={}",
            waited_ms
        );
    }

    fn on_whorl_fallback(&mut self) {
        sex_pdx::serial_record!(
            "[shell.boot.spindle] open=1 program=whorl reason=spindle_did_not_start surface={}",
            SURFACE_ID_SPINDLE
        );
    }

    fn on_spindle_gave_up(&mut self) {
        sex_pdx::serial_record!("[shell.boot.spindle] open=0 reason=gave_up");
    }
}

#[cfg(not(test))]
pub(super) unsafe fn poll() {
    let mut host = RealHost;
    state().step(&mut host);
}

#[cfg(not(test))]
/// An existing Loom owns the shortcut even while its window is being created.
pub(super) unsafe fn loom_surface() -> Option<u64> {
    APP_CUSTODY.iter().flatten().find(|entry| {
        !entry.dead && !entry.retired && !entry.close_pending &&
            (crate::program_notify::name(entry.target) == Some("loom") ||
             bg_apps_glue::launch_title(entry.target).is_some_and(|name| name.starts_with(b"Loom\0")))
    }).map(|entry| entry.shell_surface().unwrap_or(entry.surface))
}

#[cfg(not(test))]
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
    use sex_config::{id, Config};

    struct MockHost {
        now: u64,
        locked: bool,
        config_current: bool,
        config: Config,
        evidence: i32,
        quiet: bool,
        restarts: u64,
        reading_busy: bool,
        tatami_running: bool,
        spindle_running: bool,
        tatami_starts: u32,
        spindle_starts: u32,
        whorl_fallbacks: u32,
        set_calls: u32,
    }

    impl MockHost {
        fn new(evidence: i32) -> Self {
            let mut config = Config::new();
            config.set(id::SCALE, 2).unwrap();
            config.set(id::NIGHT_LIGHT, 1).unwrap();
            Self {
                now: 100,
                locked: false,
                config_current: true,
                config,
                evidence,
                quiet: true,
                restarts: 0,
                reading_busy: false,
                tatami_running: false,
                spindle_running: false,
                tatami_starts: 0,
                spindle_starts: 0,
                whorl_fallbacks: 0,
                set_calls: 0,
            }
        }
    }

    impl BootHost for MockHost {
        fn now(&self) -> u64 { self.now }
        fn locked(&self) -> bool { self.locked }
        fn config_current(&self) -> bool { self.config_current }
        fn setup_done(&self) -> i32 { self.config.value(id::SETUP_DONE) }
        fn setup_later(&self) -> i32 { self.config.value(id::SETUP_LATER) }
        fn boot_evidence(&self) -> i32 { self.evidence }
        fn quiet(&self) -> bool { self.quiet }
        fn restarts(&self) -> u64 { self.restarts }
        fn reading_busy(&self) -> bool { self.reading_busy }
        fn tatami_running(&self) -> bool { self.tatami_running }
        fn spindle_running(&self) -> bool { self.spindle_running }
        fn should_boot_spindle(&self) -> bool {
            let mask = self.config.effective_startup_mask();
            let idx = sex_config::program_index(b"spindle").unwrap();
            (mask >> idx) & 1 == 1
        }
        fn set_setup_later(&mut self, value: i32) {
            self.set_calls += 1;
            self.config.set(id::SETUP_LATER, value).unwrap();
        }
        fn start_tatami(&mut self) -> bool {
            if self.reading_busy { return false; }
            self.tatami_starts += 1;
            self.tatami_running = true;
            self.reading_busy = true;
            true
        }
        fn start_spindle(&mut self) -> bool {
            if self.reading_busy { return false; }
            self.spindle_starts += 1;
            self.spindle_running = true;
            self.reading_busy = true;
            true
        }
        fn open_whorl_fallback(&mut self) -> bool {
            self.whorl_fallbacks += 1;
            true
        }
    }

    #[test]
    fn oobe_needed_requires_fresh_disk_and_no_existing_evidence() {
        assert!(oobe_needed(0, 0, true, 0, DiskEvidence::FRESH));
        assert!(!oobe_needed(1, 0, true, 0, DiskEvidence::FRESH));
        assert!(!oobe_needed(0, 1, true, 0, DiskEvidence::FRESH));
        assert!(!oobe_needed(1, 1, true, 0, DiskEvidence::FRESH));
        assert!(!oobe_needed(0, 0, false, 0, DiskEvidence::FRESH));
        assert!(!oobe_needed(0, 0, true, 1, DiskEvidence::FRESH));

        for flag in [
            evidence::HOME,
            evidence::ACCOUNT,
            evidence::PASSWORD,
            evidence::SETTINGS,
            evidence::TETHER,
            evidence::WIFI,
        ] {
            let ev = DiskEvidence::from_flags(flag);
            assert!(!oobe_needed(0, 0, true, 0, ev), "flag {flag:#x} must suppress OOBE");
            assert!(should_auto_defer(0, 0, true, 0, ev), "flag {flag:#x} must auto-defer");
        }
    }

    #[test]
    fn upgraded_system_fixture_skips_oobe_sets_setup_later_and_starts_spindle() {
        let mut host = MockHost::new(evidence::ACCOUNT | evidence::SETTINGS | evidence::TETHER);
        assert_eq!(host.setup_done(), 0);
        assert_eq!(host.setup_later(), 0);

        let mut boot = BootState::new();
        boot.initialize(true, 0);
        boot.step(&mut host);

        // No assistant (`tatami` not launched), SETUP_LATER silently set to 1,
        // existing settings (SCALE=2, NIGHT_LIGHT=1) preserved untouched, and Spindle starts!
        assert_eq!(host.tatami_starts, 0);
        assert!(!host.tatami_running);
        assert!(!boot.oobe_active);
        assert!(boot.oobe_dismissed);
        assert_eq!(host.set_calls, 1);
        assert_eq!(host.setup_done(), 0);
        assert_eq!(host.setup_later(), 1);
        assert_eq!(host.config.value(id::SCALE), 2);
        assert_eq!(host.config.value(id::NIGHT_LIGHT), 1);
        assert_eq!(host.spindle_starts, 1);
        assert!(host.spindle_running);
        assert!(!boot.spindle_pending);
    }

    #[test]
    fn fresh_disk_fixture_launches_oobe_and_starts_spindle_immediately() {
        let mut host = MockHost::new(0);
        host.config = Config::new();
        assert_eq!(host.setup_done(), 0);
        assert_eq!(host.setup_later(), 0);

        let mut boot = BootState::new();
        boot.initialize(true, 0);

        // First tick: Spindle starts immediately (not held behind OOBE / tatami!),
        // even though OOBE is active and `reading_busy` becomes true while Spindle ELF loads.
        boot.step(&mut host);
        assert_eq!(host.spindle_starts, 1);
        assert!(host.spindle_running);
        assert!(!boot.spindle_pending);
        assert!(boot.oobe_active);
        assert_eq!(host.setup_later(), 0);

        // Next tick after Spindle's ELF read completes: Tatami also launches alongside Spindle!
        host.now += 50;
        host.reading_busy = false;
        boot.step(&mut host);
        assert_eq!(host.tatami_starts, 1);
        assert!(host.tatami_running);
        assert!(boot.oobe_active);
        assert_eq!(host.set_calls, 0);

        // While Tatami continues running for a long time, Spindle is already running and unblocked.
        host.now += 10_000;
        host.reading_busy = false;
        boot.step(&mut host);
        assert!(host.spindle_running);
        assert!(host.tatami_running);
        assert!(!boot.spindle_pending);
    }
}
