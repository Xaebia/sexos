// SPDX-License-Identifier: GPL-3.0-only
//! Power menu, laptop state, sleep and lid.
use crate::*;

/// Shut Down and Restart, as the kernel's power capability allows them.
pub(crate) fn power_launcher_status(cmd: Command) -> (bool, &'static str, &'static str) {
    static mut FLAGS: Option<u64> = None;
    let flags = unsafe { *FLAGS.get_or_insert_with(|| sex_pdx::power::info().map_or(0, |i| i.flags)) };
    let need = if cmd == Command::Restart { sex_pdx::power::CAN_RESTART } else { sex_pdx::power::CAN_OFF };
    if flags & need != 0 { (true, "ready", "acpi_power") } else { (false, "NOT ON THIS MACHINE", "acpi_power_unavailable") }
}
/// Brightness and power profiles: offered where the firmware has ACPI backlight, and where
/// the CPU takes an energy-performance preference (HWP or CPPC).
pub(crate) fn laptop_launcher_status(cmd: Command) -> (bool, &'static str, &'static str) {
    let s = power_now().unwrap_or_default();
    let flags = sex_pdx::power::info().map_or(0, |i| i.flags);
    match cmd {
        Command::Sleep => if s.sleeping { (true, "ASLEEP", "sleeping") } else { (true, "SCREEN OFF, WAKE WITH LID OR POWER", "sleep_available") },
        // The firmware's charge modes (Dell and Alienware); elsewhere the request is logged and ignored.
        Command::ChargeStandard | Command::ChargeAdaptive | Command::ChargeLimit => (true, "FIRMWARE CHARGE MODE", "charge_mode"),
        Command::BrightnessUp | Command::BrightnessDown => {
            if s.brightness.is_some() { (true, "SCREEN BRIGHTNESS", "acpi_backlight") } else { (false, "NO ACPI BACKLIGHT", "acpi_backlight_unavailable") }
        }
        _ => {
            let current = match cmd { Command::PowerSaver => sex_pdx::power::PROFILE_SAVER, Command::PowerPerformance => sex_pdx::power::PROFILE_PERFORMANCE, _ => sex_pdx::power::PROFILE_BALANCED };
            if flags & (sex_pdx::power::HWP | sex_pdx::power::CPPC) == 0 { (true, "CPU HAS NO PREFERENCE", "profile_without_hwp") }
            else if s.profile == Some(current) { (true, "IN USE", "profile_current") } else { (true, "CPU POWER PROFILE", "profile_available") }
        }
    }
}
pub(crate) fn laptop_command(cmd: Command) -> bool {
    use sex_pdx::power as p;
    if cmd == Command::Sleep { return unsafe { sleep_enter("launcher") }; }
    let (what, result) = match cmd {
        Command::BrightnessUp => ("brightness_up", p::control(p::CTL_BRIGHTNESS_STEP, 1)),
        Command::BrightnessDown => ("brightness_down", p::control(p::CTL_BRIGHTNESS_STEP, 0xFF)),
        Command::PowerSaver => ("profile_saver", p::control(p::CTL_PROFILE, p::PROFILE_SAVER)),
        Command::PowerPerformance => ("profile_performance", p::control(p::CTL_PROFILE, p::PROFILE_PERFORMANCE)),
        Command::ChargeStandard => ("charge_standard", p::control(p::CTL_CHARGE, p::CHARGE_STANDARD)),
        Command::ChargeAdaptive => ("charge_adaptive", p::control(p::CTL_CHARGE, p::CHARGE_ADAPTIVE)),
        // Custom mode: stop at 80%, start again at 70%.
        Command::ChargeLimit => ("charge_limit_80", p::control(p::CTL_CHARGE, 80)),
        _ => ("profile_balanced", p::control(p::CTL_PROFILE, p::PROFILE_BALANCED)),
    };
    sex_pdx::serial_record!("[shell.laptop.command] what={} ok={} status={:#x}", what, result.is_ok() as u8, result.err().unwrap_or(0));
    result.is_ok()
}

static mut LAPTOP_CLAIMED: bool = false;
static mut LAPTOP_LID: Option<bool> = None;
static mut LAPTOP_MIC_MUTE_EVENTS: Option<u8> = None;
/// A press of the power button `laptop_poll` hasn't acted on yet.
static mut LAPTOP_BUTTON: bool = false;
/// The power readings. The kernel reports a press of the power button to one read only, so
/// every read in the Shell goes through here and keeps it for `laptop_poll`.
pub(crate) fn power_now() -> Result<sex_pdx::power::Sensors, u64> {
    let read = sex_pdx::power::sensors();
    if read.is_ok_and(|s| s.button_pressed) { unsafe { LAPTOP_BUTTON = true; } }
    read
}
pub(crate) unsafe fn laptop_poll() {
    let now = sex_pdx::get_ticks();
    if now < LAPTOP_NEXT_POLL { return; }
    LAPTOP_NEXT_POLL = now + 250;
    if !LAPTOP_CLAIMED {
        LAPTOP_CLAIMED = true;
        let r = sex_pdx::power::control(sex_pdx::power::CTL_CLAIM_BUTTON, 0);
        sex_pdx::serial_record!("[shell.power.button.claim] ok={}", r.is_ok() as u8);
    }
    let Ok(s) = power_now() else { return };
    if LAPTOP_SLEEPING && !s.sleeping {
        LAPTOP_SLEEPING = false;
        sex_pdx::serial_record!("[shell.sleep] enter=0 by=wake ok=1");
    }
    if s.lid_open != LAPTOP_LID {
        if let (Some(was), Some(open)) = (LAPTOP_LID, s.lid_open) {
            if was != open { lid_changed(open, &s); }
        }
        LAPTOP_LID = s.lid_open;
    }
    match LAPTOP_MIC_MUTE_EVENTS {
        None => LAPTOP_MIC_MUTE_EVENTS = Some(s.mic_mute_events),
        Some(prev) if prev != s.mic_mute_events => {
            let delta = s.mic_mute_events.wrapping_sub(prev);
            LAPTOP_MIC_MUTE_EVENTS = Some(s.mic_mute_events);
            for _ in 0..delta.min(4) { mic_volume_key(0); }
        }
        Some(_) => {}
    }
    if core::mem::take(&mut LAPTOP_BUTTON) {
        if LAPTOP_SLEEPING { sleep_exit("power_button"); } else { power_button_dialog(); }
    }
}

/// Suspend to idle: the ACPI service runs the firmware's low-power-idle entry (screen
/// off, then sleep entry), the panel goes dark, the CPUs prefer saving energy. The lid
/// opening or the power button wakes the desktop.
static mut LAPTOP_SLEEPING: bool = false;
pub(crate) unsafe fn sleep_enter(by: &str) -> bool {
    if LAPTOP_SLEEPING { return true; }
    if COMMAND_PALETTE_OPEN { toggle_command_palette(); }
    let r = sex_pdx::power::control(sex_pdx::power::CTL_SLEEP, 1);
    LAPTOP_SLEEPING = r.is_ok();
    sex_pdx::serial_record!("[shell.sleep] enter=1 by={} ok={}", by, r.is_ok() as u8);
    r.is_ok()
}
pub(crate) unsafe fn sleep_exit(by: &str) {
    if !LAPTOP_SLEEPING { return; }
    let r = sex_pdx::power::control(sex_pdx::power::CTL_SLEEP, 0);
    LAPTOP_SLEEPING = false;
    sex_pdx::serial_record!("[shell.sleep] enter=0 by={} ok={}", by, r.is_ok() as u8);
}
/// Lid sleep is on in Settings.
unsafe fn lid_sleep_allowed(_s: &sex_pdx::power::Sensors) -> bool {
    crate::config_watch::value(sex_config::id::SLEEP_ON_LID_CLOSE) != 0
}

#[path = "../lid_policy.rs"]
mod lid_policy;

/// The lid closed or opened. When an external monitor is active on lid close, SexDisplay
/// parks the internal eDP without blanking the external output and Shell stays awake
/// (lid-closed docked mode). Otherwise Shell enters/exits sleep as normal, as Settings'
/// "Sleep when the lid closes" and "Stay awake on an external display" say. Closing the
/// lid is a person's own ask, so sleep blockers (a Tether session, a wake lock) hold off
/// only idle sleep, as on Linux.
unsafe fn lid_changed(open: bool, s: &sex_pdx::power::Sensors) {
    let closed_launcher = !open && COMMAND_PALETTE_OPEN && toggle_command_palette();
    sex_pdx::serial_record!("[shell.lid] open={} launcher_closed={}", open as u8, closed_launcher as u8);
    let docked = sex_pdx::display_monitors::notify_lid_state(open);
    let docked_override = crate::config_watch::value(sex_config::id::SLEEP_DOCKED_LID_OVERRIDE) != 0;
    let mut sleeping = LAPTOP_SLEEPING;
    let (action, _sleep_ctl) = lid_policy::apply_lid_transition(open, docked, &mut sleeping);
    match action {
        lid_policy::LidAction::DockedStayAwake if docked_override || !lid_sleep_allowed(s) => {
            sex_pdx::serial_record!("[shell.lid.docked] open=0 eDP_parked=1 sleeping=0");
        }
        lid_policy::LidAction::DockedStayAwake => {
            sleep_enter("lid");
        }
        lid_policy::LidAction::EnterSleep if !lid_sleep_allowed(s) => {
            sex_pdx::serial_record!(
                "[shell.lid] open=0 sleep_on_lid=0 suspend_suppressed=1"
            );
        }
        lid_policy::LidAction::EnterSleep => {
            sleep_enter("lid");
        }
        lid_policy::LidAction::WakeAndRestore => {
            sleep_exit("lid");
        }
        lid_policy::LidAction::RestoreOnly => {}
    }
}
/// The power dialog: the launcher opens with Shut Down selected (Restart is the next row);
/// Enter shuts down, Esc closes it.
unsafe fn power_button_dialog() {
    if !COMMAND_PALETTE_OPEN { toggle_command_palette(); }
    PALETTE_QUERY.clear();
    if let Some(i) = COMMAND_LIST.iter().position(|c| c.command == Command::ShutDown) { COMMAND_PALETTE_SELECTED = i as u8; }
    palette_render_list();
    sex_pdx::serial_record!("[shell.power.dialog] open=1 selected={}", COMMAND_LIST[COMMAND_PALETTE_SELECTED as usize % COMMAND_LIST.len()].name);
}

/// Runs palette row `index` (a Voyeur result Spotlight carried out).
pub(crate) unsafe fn launcher_command_at(index: u8) -> bool {
    COMMAND_LIST.get(index as usize).map_or(false, |c| launcher_command(c.name))
}
/// Runs a command palette row from the unified launcher (Spotlight's System
/// tiles) by its palette name, as if the person pressed Enter on that row.
pub(crate) unsafe fn launcher_command(name: &str) -> bool {
    // Launcher tiles that open the modern view rather than a palette row.
    // The palette's old text views are not shown from the launcher: each has a modern home.
    let modern = match name {
        "Desktop Overview" | "Open Atlas" => Some(overview_toggle()),
        "Notifications" | "Open Bell" => Some(notify_center_glue::toggle()),
        "Kaleidoscope" | "Open Kaleidoscope" | "Open Browser" => Some(spotlight_glue::start_program(config_watch::default_browser())),
        "Open Mesh" => Some(spotlight_glue::start_program("mesh") || open_mesh_in_active_scene()),
        "Open Loom" => Some(open_loom()),
        "Open Linen" => Some(if sex_pdx::display_boot::quiet_desktop() { open_loom() }
                            else { spotlight_glue::start_program("loom") || open_linen_in_active_scene() }),
        "Open Collar" => Some(spotlight_glue::start_program("tatami")),
        _ => None,
    };
    if let Some(ok) = modern {
        sex_pdx::serial_record!("[shell.launcher.command] name={} ok={} view=modern", name, ok as u8);
        return ok;
    }
    let Some(idx) = COMMAND_LIST.iter().position(|c| c.name == name) else {
        sex_pdx::serial_record!("[shell.launcher.command] name={} ok=0 reason=unknown", name);
        return false;
    };
    let (available, status, _) = palette_item_status(COMMAND_LIST[idx].command);
    if !available {
        sex_pdx::serial_record!("[shell.launcher.command] name={} ok=0 reason={}", name, status);
        notify_panel(status.as_bytes());
        return false;
    }
    COMMAND_PALETTE_SELECTED = idx as u8;
    let ok = palette_execute_from_key();
    COMMAND_PALETTE_SELECTED = 0;
    sex_pdx::serial_record!("[shell.launcher.command] name={} ok={}", name, ok as u8);
    ok
}
