// SPDX-License-Identifier: GPL-3.0-only
//! The Shell's view of the settings Files keeps (`sex_pdx::config`).
//!
//! Whenever the Shell is awake and has not asked for a while, it asks Files for the
//! settings generation; when it grew, it walks the changed keys, keeps them in its
//! own copy and applies the ones it owns (wallpaper, night light, theme, clock zone, volume).
//! Changes the person makes with Shell keys go the other way, to Files, so they
//! last across restarts. Answers come back as tagged replies, one request in
//! flight at a time.
use sex_pdx::config::{self as c, schema::{id, Config}};

/// Files' domain: its replies arrive as `type_id` 1 from here.
const FILES_PD: u32 = 11;
/// Ask at most this often (ms ticks) when nothing is waiting.
const POLL_TICKS: u64 = 500;
/// Changes from Shell keys waiting to be sent.
const QUEUE: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked { Nothing, Generation, Next, Set, Program, Present }
/// Program rows whose program the Shell still has to ask Files about.
const ROWS: usize = 8;

struct Watch {
    copy: Config,
    /// The generation whose changes `copy` holds (None: none walked yet).
    seen: Option<u64>,
    /// The generation Files reported, being walked toward.
    target: u64,
    asked: Asked,
    asked_at: u64,
    last_poll: Option<u64>,
    queue: [(u16, i32); QUEUE],
    queued: usize,
    /// The look from settings still has to reach Display.
    look_owed: bool,
    /// Desktop animations on/off still has to reach Display.
    motion_owed: bool,
    /// Target UI scale factor (`1..=3`) still stepping toward Display.
    scale_target: Option<u32>,
    /// Target UI scale percentage (`100..=300`) when using fractional scaling.
    scale_target_pct: Option<u16>,
    /// Last UI scale before stepping, to detect `fit_scale` clamping.
    scale_prev: u32,
    /// The bar clock's time zone still has to reach Display.
    zone_owed: bool,
    /// The volume from settings still has to reach Bell.
    volume_owed: bool,
    /// The master mute state from settings still has to reach Bell.
    mute_owed: bool,
    /// Network time on/off still has to reach sexnet.
    time_owed: bool,
    /// Fan mode / CPU power cap still to reach the kernel (bit 0 fans, bit 1 cap).
    power_owed: u8,
    power_at: u64,
    /// Sleep policy (`SLEEP_ON_LID_CLOSE`, `SLEEP_DOCKED_LID_OVERRIDE`, `SLEEP_TARGET`) still to reach ACPI.
    sleep_policy_owed: bool,
    /// Tatami's trackpad and mouse settings still have to reach Input.
    pointer_owed: bool,
    /// When the pointer settings were last sent (retries wait `POLL_TICKS`).
    pointer_at: u64,
    /// A whole walk has finished: `copy` holds the person's settings, not defaults.
    walked: bool,
    /// Rows just bound to a run, to ask Files which program it is (`c::PROGRAM`).
    rows: [u32; ROWS],
    row_count: usize,
    /// Halves of the launcher's catalog still to ask Files about (`c::PRESENT`), a bit each.
    present_owed: u8,
    /// Launcher entries whose program Files said this machine lacks.
    absent: u64,
}

static mut WATCH: Watch = Watch {
    copy: Config::new(), seen: None, target: 0, asked: Asked::Nothing, asked_at: 0, last_poll: None,
    queue: [(0, 0); QUEUE], queued: 0, look_owed: false, motion_owed: false, scale_target: None, scale_target_pct: None, scale_prev: 0,
    zone_owed: false, volume_owed: false, mute_owed: false, time_owed: false, sleep_policy_owed: false, pointer_owed: false, pointer_at: 0,
    power_owed: 0, power_at: 0,
    walked: false, rows: [0; ROWS], row_count: 0, present_owed: 0, absent: 0,
};

fn watch() -> &'static mut Watch { unsafe { &mut *core::ptr::addr_of_mut!(WATCH) } }

/// The setting's value as the Shell last heard it (its default before that).
pub fn value(key: u16) -> i32 { watch().copy.value(key) }
/// The chosen option name for a `Kind::Choice` key as the Shell last heard it.
pub fn choice(key: u16) -> Option<&'static str> { watch().copy.choice(key) }
/// The default program configured for a URL or file name (`open.*` settings).
pub fn program_for(target: &[u8]) -> Option<&'static str> { watch().copy.program_for(target) }
/// Configured default web browser (`open.page`), falling back to `"kaleidoscope"`.
pub fn default_browser() -> &'static str { choice(id::OPEN_PAGE).unwrap_or("kaleidoscope") }
/// Configured default music & audio player (`open.audio`), falling back to `"qupid"`.
pub fn default_audio() -> &'static str { choice(id::OPEN_AUDIO).unwrap_or("qupid") }
/// Cancels any pending config-driven scale step (e.g. when the user steps scale via hotkey).
pub fn clear_scale_target() {
    let w = watch();
    w.scale_target = None;
    w.scale_target_pct = None;
}
/// Called when Display confirms a new applied UI scale.
pub fn on_display_scale_applied(applied: u32) {
    let w = watch();
    let applied_pct = sex_pdx::desktop_style::ui_scale_pct();
    if let Some(target_pct) = w.scale_target_pct {
        if applied_pct == target_pct {
            w.scale_target = None;
            w.scale_target_pct = None;
        } else {
            give_scale(w);
        }
        return;
    }
    if let Some(target) = w.scale_target {
        if applied == target || applied == w.scale_prev {
            w.scale_target = None;
        } else {
            give_scale(w);
        }
    }
}
/// True once the Shell holds the person's settings (the first walk ended).
pub fn current() -> bool { watch().walked }
/// True when the set `key` holds item `index`.
pub fn holds(key: u16, index: usize) -> bool { watch().copy.holds(key, index) }
/// A program row now runs something new: ask Files which program (`program_notify`).
pub fn ask_program(row: u32) {
    let w = watch();
    if w.rows[..w.row_count].contains(&row) { return; }
    if w.row_count < ROWS { w.rows[w.row_count] = row; w.row_count += 1; }
    poll();
}

/// Ask Files again which launcher programs this machine has: after each program start
/// (Files works it out then) and each time the launcher opens. Files answers from memory.
pub fn ask_present() {
    watch().present_owed = (1 << sex_pdx::spotlight::CATALOG_LEN.div_ceil(sex_pdx::spotlight::PRESENT_CHUNK)) - 1;
}

fn ask(w: &mut Watch, asked: Asked, verb: u8, key: u16, arg1: u64) {
    let (status, _) = sex_pdx::pdx_call(sex_pdx::program_store::SHELL_ROUTE_SLOT, c::OP, c::request(verb, key), arg1, 0);
    if status == 0 { w.asked = asked; w.asked_at = sex_pdx::get_ticks(); }
}

const fn poll_due(last_poll: Option<u64>, now: u64) -> bool {
    match last_poll {
        None => true,
        Some(last) => now.saturating_sub(last) >= POLL_TICKS,
    }
}

/// Called each time the Shell wakes. Sends at most one request.
pub fn poll() {
    let w = watch();
    let now = sex_pdx::get_ticks();
    if w.look_owed { show_look(w); }
    if w.motion_owed { give_animations(w); }
    if w.scale_target.is_some() { give_scale(w); }
    if w.zone_owed { show_zone(w); }
    if w.volume_owed { give_volume(w); }
    if w.mute_owed { give_mute(w); }
    if w.time_owed { give_network_time(w); }
    if w.sleep_policy_owed { give_sleep_policy(w); }
    // A refused send waits a poll interval (Input may still be starting).
    if w.pointer_owed && now.saturating_sub(w.pointer_at) >= POLL_TICKS { give_pointer(w); }
    if w.power_owed != 0 && now.saturating_sub(w.power_at) >= POLL_TICKS { give_power(w, w.power_owed); }
    // Files restarted or lost the request: ask again after a while.
    if w.asked != Asked::Nothing && now.saturating_sub(w.asked_at) > 5 * POLL_TICKS { w.asked = Asked::Nothing; }
    if w.asked != Asked::Nothing { return; }
    // A lock-screen password check is waiting: its reply must not be overwritten.
    if crate::lock::busy() { return; }
    if w.queued > 0 {
        let (key, value) = w.queue[0];
        ask(w, Asked::Set, c::SET, key, value as u32 as u64);
        return;
    }
    if w.row_count > 0 {
        let row = w.rows[0];
        ask(w, Asked::Program, c::PROGRAM, row as u16, 0);
        return;
    }
    // Never while a program start waits on Files: Files keeps one unsent reply per caller.
    if w.present_owed != 0 && !unsafe { crate::PROGRAM_READING } {
        ask(w, Asked::Present, c::PRESENT, w.present_owed.trailing_zeros() as u16, 0);
        return;
    }
    if !poll_due(w.last_poll, now) { return; }
    w.last_poll = Some(now);
    ask(w, Asked::Generation, c::GENERATION, 0, 0);
}

/// Takes Files' answer to a settings request; false for any other message.
pub fn receive(msg: &sex_pdx::PdxMessage) -> bool {
    if msg.type_id != 1 || msg.caller_pd != FILES_PD { return false; }
    let Some(r) = c::Reply::decode(msg.arg0) else { return false };
    let w = watch();
    match core::mem::replace(&mut w.asked, Asked::Nothing) {
        Asked::Generation if r.status == c::OK => {
            let generation = r.value as u32 as u64;
            // A smaller generation means Files started again: walk everything.
            let since = match w.seen { Some(s) if s <= generation => s, _ => 0 };
            if w.seen != Some(generation) {
                w.target = generation;
                w.seen = Some(since);
                ask(w, Asked::Next, c::NEXT, 0, since);
            }
        }
        Asked::Next => {
            if r.status == c::OK {
                take(w, r.key, r.value);
                ask(w, Asked::Next, c::NEXT, r.key, w.seen.unwrap_or(0));
            } else {
                // A walk from the start (the first, or Files restarted): the keyboard
                // settings hold even where none changed from their defaults.
                if w.seen == Some(0) { keyboard(w); give_pointer(w); give_sleep_policy(w); }
                // The first walk: Display may hold another theme than the
                // person's (the Shell restarted), so show the look once.
                if !w.walked {
                    w.look_owed = true;
                    // Once per start, with the desktop up: the memory still free, for the
                    // editions' memory report (scripts/ram_sizes_gate.py).
                    sex_pdx::serial_record!("[shell.desktop.memory] free_pages={}", sex_pdx::system_stats::overview().map_or(0, |o| o.free_pages));
                    if w.copy.value(id::ANIMATIONS) == 0 { w.motion_owed = true; }
                    if w.copy.value(id::MUTE) != 0 { w.mute_owed = true; }
                    // Only a choice the person made: "auto" and "off" leave the machine's defaults.
                    let power = (w.copy.value(id::POWER_FANS) != 0) as u8 | ((w.copy.value(id::POWER_CPU_CAP) != 0) as u8) << 1;
                    if power != 0 { give_power(w, power); }
                    if w.copy.value(id::SCALE) != 0 { request_scale(w); }
                    if w.copy.value(id::SILKBAR_AUTOHIDE) != 0 {
                        unsafe { crate::set_silkbar_autohide(true); }
                    }
                }
                w.seen = Some(w.target);
                w.walked = true;
                sex_pdx::serial_record!("[shell.config.current] generation={}", w.target);
            }
        }
        Asked::Program => {
            if w.row_count > 0 && w.rows[0] as u16 == r.key { w.rows.copy_within(1..w.row_count, 0); w.row_count -= 1; }
            crate::program_notify::learned(r.key as u32, if r.status == c::OK { r.value } else { -1 });
        }
        Asked::Present => {
            let chunk = r.key as usize;
            if chunk >= 2 { return true; }
            w.present_owed &= !(1 << chunk);
            // An older Files refuses the question: every tile stays.
            if r.status == c::OK {
                let shift = chunk * sex_pdx::spotlight::PRESENT_CHUNK;
                w.absent = w.absent & !(0xFFFF_FFFFu64 << shift) | (r.value as u32 as u64) << shift;
            }
            if w.present_owed == 0 && sex_pdx::spotlight::set_absent(w.absent) {
                sex_pdx::serial_record!("[shell.launcher.present] absent={:#x} hidden={}", sex_pdx::spotlight::absent(), sex_pdx::spotlight::absent().count_ones());
                unsafe { crate::spotlight_glue::catalog_changed(); }
            }
        }
        Asked::Set => {
            sex_pdx::serial_record!("[shell.config.saved] key={} value={} status={}", r.key, r.value, r.status);
            if w.queued > 0 { w.queue.copy_within(1..w.queued, 0); w.queued -= 1; }
            if r.status == c::OK { let _ = w.copy.set(r.key, r.value); }
            // The change came from here; the next poll picks up its generation.
            w.last_poll = None;
        }
        _ => {}
    }
    true
}

/// One changed key from Files: keep it, and apply it if the Shell owns it.
fn take(w: &mut Watch, key: u16, value: i32) {
    // A change made here and not yet saved wins over the older value Files still has.
    if w.queue[..w.queued].iter().any(|(k, _)| *k == key) { return; }
    let before = w.copy.value(key);
    if w.copy.set(key, value).is_err() { return; }
    sex_pdx::serial_record!("[shell.config.changed] key={} value={}", key, value);
    if before == value { return; }
    match key {
        // The theme, and Reduce transparency / High contrast, ride with the look (`theme_glue`).
        id::WALLPAPER | id::NIGHT_LIGHT | id::NIGHT_SCHEDULE | id::THEME | id::ACCENT | id::REDUCE_TRANSPARENCY | id::HIGH_CONTRAST => {
            if key == id::HIGH_CONTRAST {
                unsafe { crate::access_glue::setting(key, value); }
            }
            show_look(w);
        }
        id::ANIMATIONS => give_animations(w),
        id::SCALE => request_scale(w),
        id::ZONE => show_zone(w),
        id::VOLUME => give_volume(w),
        id::MUTE => give_mute(w),
        id::NTP => give_network_time(w),
        id::REPEAT_DELAY | id::REPEAT_RATE | id::CAPS_AS_CTRL => keyboard(w),
        id::LANGUAGE | id::FORMATS => unsafe {
            crate::spotlight_glue::catalog_changed();
            crate::meta_hub_glue::mark_dirty();
        },
        id::BLUETOOTH => crate::bt_panel::set_power(value != 0),
        id::POWER_FANS => give_power(w, 1),
        id::POWER_CPU_CAP => give_power(w, 2),
        id::TRACKPAD_SPEED | id::TRACKPAD_ACCEL | id::SCROLL_SPEED | id::NATURAL_SCROLL | id::TAP_TO_CLICK | id::GESTURES | id::MOUSE_SPEED => give_pointer(w),
        id::WIDGETS => unsafe { crate::widgets_glue::set(value != 0) },
        id::WEATHER => unsafe { crate::widgets_glue::weather(value != 0) },
        id::WINDOW_TITLE_BARS => unsafe {
            crate::set_all_frames_top_bar(value != 0);
            crate::meta_hub_glue::mark_dirty();
        },
        id::WINDOWS_FLOAT_FREELY => unsafe {
            crate::set_all_frames_floating(value != 0);
            crate::meta_hub_glue::mark_dirty();
        },
        id::SILKBAR_AUTOHIDE => unsafe {
            crate::set_silkbar_autohide(value != 0);
            crate::meta_hub_glue::mark_dirty();
        },
        id::SLEEP_ON_LID_CLOSE | id::SLEEP_DOCKED_LID_OVERRIDE | id::SLEEP_TARGET => give_sleep_policy(w),
        id::MAGNIFIER_ZOOM
        | id::COLOUR_FILTER
        | id::STICKY_KEYS
        | id::SLOW_KEYS
        | id::BOUNCE_KEYS
        | id::SCREEN_READER
        | id::FONT_SCALE_PCT
        | id::CURSOR_SCALE_PCT
        | id::READER_VERBOSITY
        | id::STICKY_TIMEOUT_MS
        | id::SLOW_DELAY_MS
        | id::BOUNCE_MS => unsafe { crate::access_glue::setting(key, value) },
        _ => {}
    }
}

/// Fans (bit 0) and the CPU power cap (bit 1) to the kernel; a refusal is tried again
/// a poll interval later (the ACPI service may still be starting).
fn give_power(w: &mut Watch, which: u8) {
    use sex_pdx::power as p;
    let mut owed = w.power_owed & !which;
    if which & 1 != 0 {
        let v = w.copy.value(id::POWER_FANS);
        // "auto" after another mode: back to this machine's default (cool70 where it applies).
        let mode = if v == 0 { p::FANS_COOL70 } else { (v - 1).clamp(0, p::FANS_COOL70 as i32) as u8 };
        let r = p::control(p::CTL_FANS, mode);
        sex_pdx::serial_record!("[shell.power.fans] setting={} mode={} ok={}", v, mode, r.is_ok() as u8);
        if r.is_err() { owed |= 1; }
    }
    if which & 2 != 0 {
        let watts = w.copy.value(id::POWER_CPU_CAP).clamp(0, 90) as u8;
        let r = p::control(p::CTL_CPU_CAP, watts);
        sex_pdx::serial_record!("[shell.power.cpu_cap] watts={} ok={} status={:#x}", watts, r.is_ok() as u8, r.err().unwrap_or(0));
        // Refused for good (locked, not Intel): don't keep asking.
        if matches!(r, Err(e) if e == p::BUSY || e == p::UNAVAILABLE) { owed |= 2; }
    }
    w.power_owed = owed;
    w.power_at = sex_pdx::get_ticks();
}

fn show_look(w: &mut Watch) {
    w.look_owed = !unsafe { crate::desktop_look_apply(w.copy.value(id::WALLPAPER) as u8, w.copy.value(id::NIGHT_LIGHT) as u8) };
}

fn show_zone(w: &mut Watch) {
    let zone = w.copy.value(id::ZONE) as u64;
    w.zone_owed = sex_pdx::pdx_call(sex_pdx::SLOT_DISPLAY, sex_pdx::clock_zone::OP_CLOCK_ZONE, zone, 0, 0).0 != 0;
    sex_pdx::serial_record!("[shell.clock.zone] zone={} ok={}", zone, !w.zone_owed as u8);
    unsafe { crate::weather_glue::zone(zone); }
}

fn keyboard(w: &mut Watch) {
    let v = |k| w.copy.value(k).max(0) as u64;
    unsafe { crate::keyboard_settings(v(id::REPEAT_DELAY), v(id::REPEAT_RATE), v(id::CAPS_AS_CTRL) != 0) };
}

/// Tatami's trackpad and mouse settings, all at once, to Input (no reply).
fn give_pointer(w: &mut Watch) {
    use sex_pdx::pointer_settings::Settings;
    let v = |k| w.copy.value(k).clamp(0, 255) as u8;
    let s = Settings {
        trackpad_speed: v(id::TRACKPAD_SPEED), trackpad_accel: v(id::TRACKPAD_ACCEL), scroll_speed: v(id::SCROLL_SPEED),
        mouse_speed: v(id::MOUSE_SPEED), natural_scroll: v(id::NATURAL_SCROLL) != 0, tap_to_click: v(id::TAP_TO_CLICK) != 0,
        gestures: v(id::GESTURES) != 0,
    };
    let status = sex_pdx::pdx_call(sex_pdx::shell_ready::SLOT_SHELL_INPUT_READY, sex_pdx::pointer_settings::OP_POINTER_SETTINGS, s.encode(), 0, 0).0;
    let was_owed = w.pointer_owed;
    w.pointer_owed = status != 0;
    w.pointer_at = sex_pdx::get_ticks();
    // One line per change; a retry that fails again stays quiet.
    if was_owed && w.pointer_owed { return; }
    sex_pdx::serial_record!("[shell.pointer.settings] speed={} accel={} scroll={} mouse={} natural={} tap={} gestures={} ok={}",
        s.trackpad_speed, s.trackpad_accel, s.scroll_speed, s.mouse_speed, s.natural_scroll as u8, s.tap_to_click as u8, s.gestures as u8, (status == 0) as u8);
}

/// sexnet sets the clock from the network unless the person turned it off.
fn give_network_time(w: &mut Watch) {
    let on = w.copy.value(id::NTP) != 0;
    // sexnet answers in Shell's one reply slot: wait while Bell or sexnet still owe one.
    if unsafe { crate::answer_owed() } { w.time_owed = true; return; }
    let r = sex_pdx::pdx_call(sex_pdx::SLOT_NET, sex_pdx::network_time::OP, sex_pdx::network_time::SET_ENABLED, on as u64, 0).0;
    w.time_owed = r != 0;
    if r == 0 { unsafe { crate::NET_TIME_ASKED = Some(sex_pdx::get_ticks()); } }
    sex_pdx::serial_record!("[shell.network_time] on={} ok={}", on as u8, (r == 0) as u8);
}

fn give_volume(w: &mut Watch) {
    let volume = w.copy.value(id::VOLUME).clamp(0, 100) as u8;
    w.volume_owed = !unsafe { crate::volume_restore(volume) };
    sex_pdx::serial_record!("[shell.volume.restore] volume={} ok={}", volume, !w.volume_owed as u8);
}

fn give_mute(w: &mut Watch) {
    let muted = w.copy.value(id::MUTE) != 0;
    w.mute_owed = !unsafe { crate::mute_restore(muted) };
    sex_pdx::serial_record!("[shell.mute.restore] muted={} ok={}", muted as u8, !w.mute_owed as u8);
}

fn give_animations(w: &mut Watch) {
    let on = w.copy.value(id::ANIMATIONS) != 0;
    w.motion_owed = !unsafe { crate::apply_animations_setting(on) };
    sex_pdx::serial_record!("[shell.animations.config] on={} ok={}", on as u8, !w.motion_owed as u8);
}

fn give_sleep_policy(w: &mut Watch) {
    let on_lid = w.copy.value(id::SLEEP_ON_LID_CLOSE) != 0;
    let docked_override = w.copy.value(id::SLEEP_DOCKED_LID_OVERRIDE) != 0;
    let target = w.copy.value(id::SLEEP_TARGET).clamp(0, 2) as u8;
    let packed = sex_pdx::power::pack_sleep_policy(on_lid, docked_override, target);
    let ok = sex_pdx::power::control(sex_pdx::power::CTL_SLEEP_POLICY, packed).is_ok();
    w.sleep_policy_owed = !ok;
    sex_pdx::serial_record!(
        "[shell.sleep.policy] lid_sleep={} docked_override={} target={} ok={}",
        on_lid as u8, docked_override as u8, target, ok as u8
    );
}

fn request_scale(w: &mut Watch) {
    let width = unsafe { crate::desktop_width().max(0) as u32 };
    let setting = w.copy.value(id::SCALE);
    let raw_pct = sex_pdx::config::schema::resolve_display_scale_pct(setting, width);
    let fitted_pct = sex_pdx::desktop_style::chrome::fit_scale_pct(width, raw_pct, silkbar_model::MIN_CHROME_WIDTH);
    let raw = sex_pdx::config::schema::resolve_display_scale(setting, width);
    let fitted = sex_pdx::desktop_style::chrome::fit_scale(width, raw, silkbar_model::MIN_CHROME_WIDTH);
    w.scale_target = Some(fitted);
    w.scale_target_pct = Some(fitted_pct);
    give_scale(w);
}

fn give_scale(w: &mut Watch) {
    let Some(target) = w.scale_target else { return };
    let target_pct = w.scale_target_pct.unwrap_or((target * 100) as u16);
    let cur = sex_pdx::desktop_style::ui_scale();
    let cur_pct = sex_pdx::desktop_style::ui_scale_pct();
    if cur_pct == target_pct && cur == target {
        w.scale_target = None;
        w.scale_target_pct = None;
        return;
    }
    if unsafe { crate::DISPLAY_SCALE.pending() } { return; }
    let step: i64 = if target_pct > cur_pct { 1 } else if target_pct < cur_pct { -1 } else { 0 };
    w.scale_prev = cur;
    if unsafe { crate::DISPLAY_SCALE.begin_pct(step, target_pct) } {
        unsafe { crate::display_scale_poll(); }
        sex_pdx::serial_record!("[shell.display.scale.config] cur={} cur_pct={} target={} target_pct={} step={}", cur, cur_pct, target, target_pct, step);
    }
}

/// Display started again and knows nothing: show the look, animations, scale and clock zone again.
pub fn display_restarted() {
    let w = watch();
    w.look_owed = true;
    w.motion_owed = true;
    if w.copy.value(id::SCALE) != 0 { request_scale(w); }
    w.zone_owed = w.copy.value(id::ZONE) != 0;
    crate::theme_glue::display_restarted();
}

/// The person changed a setting with a Shell key: tell Files, so it lasts.
pub fn changed_here(key: u16, value: i32) {
    let w = watch();
    if w.copy.value(key) == value && w.seen.is_some() { return; }
    let _ = w.copy.set(key, value);
    if let Some(slot) = w.queue[..w.queued].iter_mut().find(|(k, _)| *k == key) { slot.1 = value; return; }
    if w.queued < QUEUE { w.queue[w.queued] = (key, value); w.queued += 1; }
    poll();
}
