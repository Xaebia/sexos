// SPDX-License-Identifier: GPL-3.0-only
//! Unified login startup-app planner for `silk-shell`, backed by `sex-init`.
//!
//! Once per boot, when the Shell holds the person's settings and the screen is not
//! locked, it constructs a validated `sex_init::ServiceTable` (seeding from
//! `default_sexos_table()` and merging Settings' effective `startup.programs`
//! bitmask, honoring `startup.customized` safe migration), runs `Doctor::fix` to
//! enforce quiet-desktop hygiene and DAG integrity, computes the topological
//! `BootPlan`, and launches each enabled login `ServiceKind::App` in wave order
//! (leaving `spindle` to `boot_windows` / BOOT surfaces, since the primary
//! terminal window is boot-owned rather than a user startup app). A Shell
//! started again after a crash starts nothing: the programs from before are still
//! running.
use sex_config::PROGRAMS;
#[cfg(not(test))]
use alloc::string::String;
#[cfg(not(test))]
use alloc::vec::Vec;
#[cfg(not(test))]
use sex_config::id;
#[cfg(not(test))]
use sex_init::{
    default_sexos_table, plan_boot_waves, Doctor, RestartPolicy, ServiceEntry, ServiceKind,
    Supervisor,
};

/// True when `program` is ticked ON in the `startup.programs` bitmask.
pub fn is_enabled(mask: i32, program: &str) -> bool {
    sex_config::program_index(program.as_bytes())
        .is_some_and(|idx| idx < 31 && (mask >> idx) & 1 == 1)
}

/// True when `spindle` should be auto-launched at boot according to `startup.programs`.
pub fn should_boot_spindle(mask: i32) -> bool {
    is_enabled(mask, "spindle")
}

/// Effective `startup.programs` mask for `startup::poll`.
///
/// On quiet desktop boots (normal user desktop), uncustomized systems inherit
/// `DEFAULT_STARTUP_MASK` (`tether | spindle`) so Settings and boot agree.
/// On non-quiet reference/proof boots, uncustomized systems stay at `0` so
/// proof boots on small raw disks never probe the program store for `tether`
/// (which would read past the end of a 1 MiB proof disk) or contend with
/// reference proof gates; once `startup.customized` is set (e.g. Tatami saved
/// startup choices), the saved mask is honoured.
pub const fn effective_boot_mask(raw_mask: i32, customized: bool, quiet_desktop: bool) -> i32 {
    if quiet_desktop || customized {
        sex_config::effective_startup_mask(raw_mask, customized)
    } else {
        0
    }
}

/// True when first-boot OOBE (`setup.done == 0 && setup.later == 0`) should suppress
/// background login startup apps on a fresh quiet desktop boot.
pub const fn should_suppress_for_oobe(
    setup_done: i32,
    setup_later: i32,
    quiet_desktop: bool,
    restarts: u32,
) -> bool {
    setup_done == 0 && setup_later == 0 && quiet_desktop && restarts == 0
}

/// Effective `startup.programs` mask considering OOBE clutter suppression.
/// Essential remote/session connectivity (`DEFAULT_STARTUP_MASK`, i.e. `tether` and
/// `spindle`) is NEVER held behind OOBE; only extra user clutter is suppressed.
pub const fn effective_boot_mask_with_oobe(
    raw_mask: i32,
    customized: bool,
    quiet_desktop: bool,
    oobe_blocking: bool,
) -> i32 {
    let base = effective_boot_mask(raw_mask, customized, quiet_desktop);
    if oobe_blocking {
        base & sex_config::DEFAULT_STARTUP_MASK
    } else {
        base
    }
}

/// Remaining startup mask once OOBE finishes: clears any apps already launched
/// during OOBE so `tether` is never started twice while releasing deferred extras.
pub const fn remaining_after_oobe(full_mask: i32, launched_mask: i32) -> i32 {
    full_mask & !launched_mask
}

/// Pure OOBE-aware startup-plan state transition helper shared by `poll()` and host tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StartupProgress {
    pub done: bool,
    pub deferred_for_oobe: bool,
    pub launched_mask: i32,
    pub has_plan: bool,
    pub next: usize,
}

impl StartupProgress {
    pub const fn new() -> Self {
        Self {
            done: false,
            deferred_for_oobe: false,
            launched_mask: 0,
            has_plan: false,
            next: 0,
        }
    }

    /// Prepares `self` for building/continuing the plan at the current `oobe_blocking`
    /// state. Returns `true` if any previously built OOBE plan must be discarded so
    /// deferred non-default apps are planned now that OOBE cleared.
    pub fn begin_poll(&mut self, oobe_blocking: bool) -> bool {
        if self.deferred_for_oobe && !oobe_blocking {
            self.deferred_for_oobe = false;
            self.has_plan = false;
            self.next = 0;
            return true;
        }
        if oobe_blocking {
            self.deferred_for_oobe = true;
        }
        false
    }

    pub fn record_launched(&mut self, program: &str) {
        if let Some(idx) = sex_config::program_index(program.as_bytes()).filter(|&i| i < 31) {
            self.launched_mask |= 1i32 << idx;
        }
        self.next += 1;
    }

    /// Marks completion when the current plan has no remaining entries.
    /// Returns `true` if `done` transitioned to `true`.
    pub fn finish_plan(&mut self, oobe_blocking: bool) -> bool {
        if oobe_blocking {
            self.deferred_for_oobe = true;
            false
        } else {
            self.done = true;
            true
        }
    }
}

/// Next program in [`PROGRAMS`] at or after `from` that `startup::poll` should launch.
/// When `quiet_desktop` is true, `"spindle"` is owned by `boot_windows::poll` (which
/// handles the Whorl fallback) so it is skipped here to avoid launching Spindle twice.
pub fn next_startup_program(mask: i32, from: usize, quiet_desktop: bool) -> Option<(usize, &'static str)> {
    let mut i = from;
    while i < PROGRAMS.len() {
        let enabled = i < 31 && (mask >> i) & 1 == 1;
        let name = PROGRAMS[i];
        if enabled && !(quiet_desktop && name == "spindle") {
            return Some((i, name));
        }
        i += 1;
    }
    None
}

#[cfg(not(test))]
/// Planned program names ready to launch at login, in DAG wave order.
static mut PLAN: Option<Vec<String>> = None;
#[cfg(not(test))]
static mut PROGRESS: StartupProgress = StartupProgress::new();

#[cfg(not(test))]
unsafe fn build_plan(mask: i32) -> Vec<String> {
    let mut table = default_sexos_table();

    // Merge user choices from Settings' effective `startup.programs` bitmask
    // (preserving `startup.customized` safe migration) so existing Settings UI
    // toggles continue working seamlessly alongside `/system/sv.cfg`.
    for (idx, &name) in PROGRAMS.iter().enumerate() {
        let chosen = idx < 31 && (mask >> idx) & 1 == 1;
        if let Some(entry) = table.get_mut(name) {
            if entry.kind == ServiceKind::App {
                entry.enabled = chosen;
            }
        } else if chosen {
            table.upsert(ServiceEntry::new(
                name,
                ServiceKind::App,
                true,
                RestartPolicy::Never,
                &["silk-shell"],
                0,
                0,
            ));
        }
    }

    // Run `sex-init` Doctor to enforce quiet-desktop hygiene (no phantom BOOT
    // placeholders like `quil`/`linen`/`kaleidoscope` on quiet desktop) and DAG health.
    let quiet = crate::boot_windows::quiet();
    let mut sup = Supervisor::from_table(&table);
    let _report = Doctor::fix(&mut table, &mut sup, quiet);

    let mut ordered = Vec::new();
    if let Ok(boot_plan) = plan_boot_waves(&table) {
        for wave in boot_plan.waves {
            for name in wave.entries {
                // `boot_windows` (quiet boot) and BOOT surfaces (non-quiet boot)
                // already own the primary terminal; never auto-spawn an extra
                // `spindle` from the user startup-app planner.
                if name == "spindle" {
                    continue;
                }
                if table
                    .get(&name)
                    .is_some_and(|e| e.kind == ServiceKind::App && e.enabled)
                {
                    ordered.push(name);
                }
            }
        }
    }
    sex_pdx::serial_record!(
        "[shell.startup.plan] apps={} quiet={}",
        ordered.len(),
        quiet as u8
    );
    ordered
}

#[cfg(not(test))]
/// From the main loop.
pub unsafe fn poll() {
    let oobe_blocking = crate::boot_windows::oobe_blocking();
    let progress = &mut *core::ptr::addr_of_mut!(PROGRESS);
    if progress.done || !crate::config_watch::current() || crate::lock::locked() || crate::boot_windows::spindle_pending() {
        return;
    }
    if sex_pdx::crash_log::restarts() > 0 {
        progress.done = true;
        sex_pdx::serial_record!("[shell.startup.skipped] reason=restarted");
        return;
    }
    let mask = effective_boot_mask_with_oobe(
        crate::config_watch::value(id::STARTUP),
        crate::config_watch::value(id::STARTUP_CUSTOMIZED) != 0,
        crate::boot_windows::quiet(),
        oobe_blocking,
    );
    let plan_slot = &mut *core::ptr::addr_of_mut!(PLAN);
    if progress.begin_poll(oobe_blocking) {
        *plan_slot = None;
    }
    let effective = remaining_after_oobe(mask, progress.launched_mask);
    let plan = plan_slot.get_or_insert_with(|| {
        progress.has_plan = true;
        build_plan(effective)
    });
    let Some(name) = plan.get(progress.next) else {
        if progress.finish_plan(oobe_blocking) {
            sex_pdx::serial_record!("[shell.startup.done] chosen={}", mask.count_ones());
        }
        return;
    };
    let Some(packed) = sex_pdx::program_store::pack_name(name.as_bytes()) else {
        progress.next += 1;
        return;
    };
    // Another start is under way (a person's, or the last of these): try again later.
    if !crate::program_start_own(packed) {
        return;
    }
    progress.record_launched(name);
    // Grant default `+net` for network startup apps (e.g. `tether`), matching Spotlight.
    // `program_start_own` sets `PROGRAM_OWN_LAUNCH`, so per-app overrides in
    // `/system/app-permissions.cfg` still take precedence when Files replies.
    if crate::spotlight_glue::program_needs_network(name) {
        crate::PROGRAM_NETWORK = true;
    }
    sex_pdx::serial_record!("[shell.startup.run] program={}", name);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_config::{Config, DEFAULT_STARTUP_MASK, id};

    fn collect(mask: i32, quiet_desktop: bool) -> Vec<&'static str> {
        let mut out = Vec::new();
        let mut from = 0;
        while let Some((idx, name)) = next_startup_program(mask, from, quiet_desktop) {
            out.push(name);
            from = idx + 1;
        }
        out
    }

    #[test]
    fn defaults_enable_tether_and_spindle_without_double_launch() {
        let cfg = Config::new();
        let mask = cfg.value(id::STARTUP);
        assert_eq!(mask, DEFAULT_STARTUP_MASK);
        assert!(is_enabled(mask, "tether"));
        assert!(should_boot_spindle(mask));
        // On quiet desktop, boot_windows launches spindle and startup launches tether.
        assert_eq!(collect(mask, true), vec!["tether"]);
        // On non-quiet desktop, startup lists both tether and spindle.
        assert_eq!(collect(mask, false), vec!["tether", "spindle"]);
    }

    #[test]
    fn unticking_spindle_and_tether_prevents_auto_launch_and_reticking_restores() {
        let mut cfg = Config::new();
        let tether_bit = 1 << sex_config::program_index(b"tether").unwrap();
        let spindle_bit = 1 << sex_config::program_index(b"spindle").unwrap();
        let mesh_bit = 1 << sex_config::program_index(b"mesh").unwrap();

        // Untick spindle only: boot_windows will not launch spindle; tether still launches.
        let no_spindle = cfg.value(id::STARTUP) ^ spindle_bit;
        cfg.set(id::STARTUP, no_spindle).unwrap();
        assert!(!should_boot_spindle(cfg.value(id::STARTUP)));
        assert!(is_enabled(cfg.value(id::STARTUP), "tether"));
        assert_eq!(collect(cfg.value(id::STARTUP), true), vec!["tether"]);

        // Untick tether too: nothing auto-launches at boot.
        let none = cfg.value(id::STARTUP) ^ tether_bit;
        cfg.set(id::STARTUP, none).unwrap();
        assert!(!should_boot_spindle(cfg.value(id::STARTUP)));
        assert!(!is_enabled(cfg.value(id::STARTUP), "tether"));
        assert!(collect(cfg.value(id::STARTUP), true).is_empty());
        assert!(collect(cfg.value(id::STARTUP), false).is_empty());

        // Re-tick spindle + add mesh: both are honoured.
        cfg.set(id::STARTUP, spindle_bit | mesh_bit).unwrap();
        assert!(should_boot_spindle(cfg.value(id::STARTUP)));
        assert_eq!(collect(cfg.value(id::STARTUP), true), vec!["mesh"]);
        assert_eq!(collect(cfg.value(id::STARTUP), false), vec!["mesh", "spindle"]);
    }

    #[test]
    fn legacy_empty_programs_on_disk_still_boots_defaults_until_customized() {
        let mut legacy = Config::new();
        assert_eq!(legacy.read(b"[startup]\nprograms = []\n").invalid, 0);
        let eff = legacy.effective_startup_mask();
        assert_eq!(eff, DEFAULT_STARTUP_MASK);
        assert!(should_boot_spindle(eff));
        assert_eq!(collect(eff, true), vec!["tether"]);

        // Once customized = true, empty list truly disables both.
        legacy.set(id::STARTUP_CUSTOMIZED, 1).unwrap();
        let eff_after = legacy.effective_startup_mask();
        assert_eq!(eff_after, 0);
        assert!(!should_boot_spindle(eff_after));
        assert!(collect(eff_after, true).is_empty());
    }

    #[test]
    fn non_quiet_uncustomized_boot_skips_default_startup_apps() {
        let mesh_bit = 1 << sex_config::program_index(b"mesh").unwrap();
        // Non-quiet proof boot without user customization: mask stays 0.
        assert_eq!(effective_boot_mask(DEFAULT_STARTUP_MASK, false, false), 0);
        assert_eq!(effective_boot_mask(0, false, false), 0);
        // Once customized (e.g. Tatami saved Mesh + defaults), the exact mask is honoured.
        let saved = DEFAULT_STARTUP_MASK | mesh_bit;
        assert_eq!(effective_boot_mask(saved, true, false), saved);
        assert_eq!(effective_boot_mask(saved, true, false).count_ones(), 3);
        // Quiet desktop boot inherits defaults when uncustomized, and honours 0 when customized.
        assert_eq!(effective_boot_mask(0, false, true), DEFAULT_STARTUP_MASK);
        assert_eq!(effective_boot_mask(0, true, true), 0);
    }

    #[test]
    fn first_boot_oobe_triggers_only_when_setup_pending_and_never_holds_tether() {
        let cfg = Config::new();
        assert_eq!(cfg.value(id::SETUP_DONE), 0);
        assert_eq!(cfg.value(id::SETUP_LATER), 0);
        let mesh_bit = 1 << sex_config::program_index(b"mesh").unwrap();

        // First boot on quiet desktop: OOBE auto-launches, keeps tether/spindle enabled,
        // and suppresses non-essential extra startup clutter (e.g. mesh).
        assert!(should_suppress_for_oobe(0, 0, true, 0));
        let during_oobe = effective_boot_mask_with_oobe(
            cfg.value(id::STARTUP) | mesh_bit,
            true,
            true,
            true,
        );
        assert_eq!(during_oobe, DEFAULT_STARTUP_MASK);
        assert_eq!(collect(during_oobe, true), vec!["tether"]);

        // Once user completes setup (SETUP_DONE = 1) or clicks "Set Up Later" (SETUP_LATER = 1),
        // extra startup apps are released too.
        assert!(!should_suppress_for_oobe(1, 0, true, 0));
        assert!(!should_suppress_for_oobe(0, 1, true, 0));
        assert!(!should_suppress_for_oobe(1, 1, true, 0));
        assert_eq!(
            effective_boot_mask_with_oobe(cfg.value(id::STARTUP) | mesh_bit, true, true, false),
            DEFAULT_STARTUP_MASK | mesh_bit
        );
        // After OOBE finishes, already-launched `tether` is masked out so only deferred extras run.
        let tether_bit = 1 << sex_config::program_index(b"tether").unwrap();
        let remaining = remaining_after_oobe(
            effective_boot_mask_with_oobe(cfg.value(id::STARTUP) | mesh_bit, true, true, false),
            tether_bit,
        );
        assert_eq!(collect(remaining, true), vec!["mesh"]);

        // Crash-restarted shell or non-quiet proof VM never auto-launches/blocks OOBE.
        assert!(!should_suppress_for_oobe(0, 0, true, 1));
        assert!(!should_suppress_for_oobe(0, 0, false, 0));
    }

    #[test]
    fn tether_launch_during_oobe_followed_immediately_by_oobe_clear_still_runs_deferred_extras() {
        let mesh_bit = 1 << sex_config::program_index(b"mesh").unwrap();
        let raw_mask = DEFAULT_STARTUP_MASK | mesh_bit;
        let mut p = StartupProgress::new();
        let mut plan: Option<Vec<&'static str>> = None;

        // Poll 1 (`oobe_blocking = true`): builds OOBE plan with `tether` only, launches `tether`
        // (`next` becomes 1), and sets `deferred_for_oobe = true` on the same poll.
        assert!(!p.begin_poll(true));
        assert!(p.deferred_for_oobe);
        let mask1 = effective_boot_mask_with_oobe(raw_mask, true, true, true);
        let list1 = plan.get_or_insert_with(|| {
            p.has_plan = true;
            collect(remaining_after_oobe(mask1, p.launched_mask), true)
        });
        assert_eq!(*list1, vec!["tether"]);
        let name1 = list1[p.next];
        p.record_launched(name1);
        assert_eq!(p.next, 1);
        assert!(!p.done);

        // OOBE clears before Poll 2 (e.g. remote `setup later` or `tatami` exit):
        // Poll 2 MUST rebuild the plan (clearing the exhausted OOBE plan) instead of setting `done`.
        assert!(p.begin_poll(false));
        plan = None;
        let mask2 = effective_boot_mask_with_oobe(raw_mask, true, true, false);
        let list2 = plan.get_or_insert_with(|| {
            p.has_plan = true;
            collect(remaining_after_oobe(mask2, p.launched_mask), true)
        });
        assert_eq!(*list2, vec!["mesh"]);
        let name2 = list2[p.next];
        p.record_launched(name2);
        assert!(list2.get(p.next).is_none());
        assert!(p.finish_plan(false));
        assert!(p.done);
    }
}
