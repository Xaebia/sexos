// SPDX-License-Identifier: GPL-3.0-only
//! Unified login startup-app planner for `silk-shell`, backed by `sex-init`.
//!
//! Once per boot, when the Shell holds the person's settings and the screen is not
//! locked, it constructs a validated `sex_init::ServiceTable` (seeding from
//! `default_sexos_table()` and merging Settings' `startup.programs`), runs
//! `Doctor::fix` to enforce quiet-desktop hygiene and DAG integrity, computes the
//! topological `BootPlan`, and launches each enabled login `ServiceKind::App` in
//! wave order (leaving `spindle` to `boot_windows` / BOOT surfaces, since the
//! primary terminal window is boot-owned rather than a user startup app). A Shell
//! started again after a crash starts nothing: the programs from before are still
//! running.
use alloc::string::String;
use alloc::vec::Vec;
use sex_config::{id, PROGRAMS};
use sex_init::{
    default_sexos_table, plan_boot_waves, Doctor, RestartPolicy, ServiceEntry, ServiceKind,
    Supervisor,
};

/// Planned program names ready to launch at login, in DAG wave order.
static mut PLAN: Option<Vec<String>> = None;
/// The next index into `PLAN` to launch.
static mut NEXT: usize = 0;
static mut DONE: bool = false;

unsafe fn build_plan() -> Vec<String> {
    let mut table = default_sexos_table();

    // Merge user choices from Settings' `startup.programs` bitmask so existing
    // Settings UI toggles continue working seamlessly alongside `/system/sv.cfg`.
    for (idx, &name) in PROGRAMS.iter().enumerate() {
        let chosen = crate::config_watch::holds(id::STARTUP, idx);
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

/// From the main loop.
pub unsafe fn poll() {
    if DONE || !crate::config_watch::current() || crate::lock::locked() {
        return;
    }
    if sex_pdx::crash_log::restarts() > 0 {
        DONE = true;
        sex_pdx::serial_record!("[shell.startup.skipped] reason=restarted");
        return;
    }
    let plan_slot = &mut *core::ptr::addr_of_mut!(PLAN);
    let plan = plan_slot.get_or_insert_with(|| build_plan());
    let Some(name) = plan.get(NEXT) else {
        DONE = true;
        sex_pdx::serial_record!("[shell.startup.done] chosen={}", plan.len());
        return;
    };
    let Some(packed) = sex_pdx::program_store::pack_name(name.as_bytes()) else {
        NEXT += 1;
        return;
    };
    // Another start is under way (a person's, or the last of these): try again later.
    if !crate::program_start_own(packed) {
        return;
    }
    sex_pdx::serial_record!("[shell.startup.run] program={}", name);
    NEXT += 1;
}
