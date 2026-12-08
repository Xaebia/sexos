// SPDX-License-Identifier: GPL-3.0-only
//! Startup programs (Settings' Startup programs page, `startup.programs`).
//!
//! Once per boot, when the Shell holds the person's settings and the screen is not
//! locked, it starts each chosen program from the program store by name, one at a
//! time, as `run NAME` does with no filesystem ticket: the run gets its program row
//! and nothing more (no network, no grants it was not given). A Shell started again
//! after a crash starts nothing: the programs from before are still running.
use sex_config::PROGRAMS;
#[cfg(not(test))]
use sex_config::id;

/// True when `program` is ticked ON in the `startup.programs` bitmask.
pub fn is_enabled(mask: i32, program: &str) -> bool {
    sex_config::program_index(program.as_bytes())
        .is_some_and(|idx| idx < 31 && (mask >> idx) & 1 == 1)
}

/// True when `spindle` should be auto-launched at boot according to `startup.programs`.
pub fn should_boot_spindle(mask: i32) -> bool {
    is_enabled(mask, "spindle")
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
/// The next program to try; PROGRAMS.len() when done.
static mut NEXT: usize = 0;
#[cfg(not(test))]
static mut DONE: bool = false;

#[cfg(not(test))]
/// From the main loop.
pub unsafe fn poll() {
    if DONE || !crate::config_watch::current() || crate::lock::locked() || crate::boot_windows::spindle_pending() { return; }
    if sex_pdx::crash_log::restarts() > 0 { DONE = true; sex_pdx::serial_record!("[shell.startup.skipped] reason=restarted"); return; }
    let mask = sex_config::effective_startup_mask(
        crate::config_watch::value(id::STARTUP),
        crate::config_watch::value(id::STARTUP_CUSTOMIZED) != 0,
    );
    let Some((idx, name)) = next_startup_program(mask, NEXT, crate::boot_windows::quiet()) else {
        NEXT = PROGRAMS.len();
        DONE = true;
        sex_pdx::serial_record!("[shell.startup.done] chosen={}", mask.count_ones());
        return;
    };
    NEXT = idx;
    let Some(packed) = sex_pdx::program_store::pack_name(name.as_bytes()) else { NEXT = idx + 1; return };
    // Another start is under way (a person's, or the last of these): try again later.
    if !crate::program_start_own(packed) { return; }
    sex_pdx::serial_record!("[shell.startup.run] program={}", name);
    NEXT = idx + 1;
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
}
