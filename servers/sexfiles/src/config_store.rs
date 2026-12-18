// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Settings: Files keeps the one live table and its text on disk.
//!
//! The table is read from `/system/settings.toml` at the first request and written
//! back whole on every change. The protocol and the rules are in `sex_pdx::config`;
//! who may change settings is decided here from the kernel-named caller.
#[cfg(not(test))]
use sex_pdx::config::{self as c, schema::{id, Config, TEXT_MAX}};
#[cfg(test)]
use sex_config::{id, wire as c};

#[cfg(not(test))]
pub const PATH: &[u8] = b"/system/settings.toml";
/// The Shell's domain (it calls over its program route).
pub const SHELL: u32 = 3;

/// Pure caller authorization check for `c::BOOT_EVIDENCE` (only the Shell PD may read boot evidence).
pub const fn boot_evidence_caller_allowed(caller_pd: u32) -> bool {
    caller_pd == SHELL
}

#[cfg(not(test))]
static mut TABLE: Option<Config> = None;

#[cfg(not(test))]
fn table() -> &'static mut Config {
    let table = unsafe { &mut *core::ptr::addr_of_mut!(TABLE) };
    table.get_or_insert_with(|| {
        let mut config = Config::new();
        let mut text = [0u8; TEXT_MAX];
        match crate::fs_service::read_own(PATH, &mut text) {
            Some(n) => {
                let r = config.read(&text[..n]);
                sex_pdx::serial_record!("[files.config.loaded] bytes={} taken={} unknown={} invalid={}", n, r.taken, r.unknown, r.invalid);
            }
            None => sex_pdx::serial_record!("[files.config.defaults]"),
        }
        config
    })
}

/// Pure authorization rule for `c::SET` requests on `/system/settings.toml`:
/// - Full writers (Shell, live BOOT Whorl/Spindle, and system `tatami`) may write any valid key.
/// - System `/bin/spindle` (`spindle_program`) may ONLY set `id::SETUP_LATER` (`setup later` /
///   Tether auto-defer), never any other key.
pub fn can_write_request(full_writer: bool, spindle_program: bool, arg0: u64) -> bool {
    if full_writer {
        return true;
    }
    spindle_program
        && c::decode_request(arg0)
            .is_some_and(|(verb, key)| verb == c::SET && key == id::SETUP_LATER)
}

#[cfg(not(test))]
fn writer(caller: u32, arg0: u64) -> bool {
    let full = caller == SHELL
        || sex_pdx::app_catalog::SPINDLE_TARGETS.contains(&caller) && crate::spindle_history::live(caller)
        || crate::fs_service::program_is(caller, b"tatami");
    let spindle_program = !full && crate::fs_service::program_is(caller, b"spindle");
    can_write_request(full, spindle_program, arg0)
}

#[cfg(not(test))]
fn non_empty_own(path: &[u8]) -> bool {
    let mut b = [0u8; 1];
    crate::fs_service::read_own(path, &mut b).is_some_and(|n| n > 0)
}

#[cfg(not(test))]
fn has_tether_pairing(path: &[u8]) -> bool {
    let mut buf = [0u8; 256];
    let Some(n) = crate::fs_service::read_own(path, &mut buf) else { return false };
    buf[..n].split(|&b| b == b'\n').any(|raw| {
        let mut s = raw;
        while let [b' ' | b'\t' | b'\r', rest @ ..] = s { s = rest; }
        while let [rest @ .., b' ' | b'\t' | b'\r'] = s { s = rest; }
        !s.is_empty() && s[0] != b'#'
    })
}

#[cfg(not(test))]
fn collect_boot_evidence() -> i32 {
    use sex_pdx::config::evidence;
    let mut flags = 0i32;
    if crate::fs_service::own_path_exists(sex_pdx::home_lock::IMAGE)
        || crate::fs_service::own_path_exists(b"/Machine/Settings/layout")
        || crate::fs_service::own_path_exists(b"/Home")
        || crate::fs_service::own_path_exists(b"/home")
    {
        flags |= evidence::HOME;
    }
    if crate::account_store::has_account() {
        flags |= evidence::ACCOUNT;
    }
    if crate::password_store::is_set() {
        flags |= evidence::PASSWORD;
    }
    if crate::fs_service::own_path_exists(PATH)
        || crate::fs_service::own_path_exists(b"/system/app-permissions.cfg")
        || crate::fs_service::own_path_exists(b"/system/bluetooth.bonds")
        || crate::fs_service::own_path_exists(b"/system/server.toml")
        || crate::fs_service::own_path_exists(b"/system/sv.cfg")
        || crate::fs_service::own_path_exists(b"/system/keychain")
        || crate::fs_service::own_path_exists(b"/system/trousseau")
    {
        flags |= evidence::SETTINGS;
    }
    if has_tether_pairing(b"/data/tether.conf") || has_tether_pairing(sex_pdx::fs::TETHER_HOST) {
        flags |= evidence::TETHER;
    }
    if non_empty_own(b"/data/wifi.conf") {
        flags |= evidence::WIFI;
    }
    flags
}

#[cfg(not(test))]
/// One request; the word to reply with.
pub fn handle(caller: u32, arg0: u64, arg1: u64) -> u64 {
    // The Shell asks which listed program a row runs (`c::PROGRAM`), for per-program settings.
    if let Some((c::PROGRAM, row)) = c::decode_request(arg0) {
        if caller != SHELL { return c::Reply { status: c::DENIED, key: row, value: 0 }.word(); }
        let index = crate::fs_service::program_name(row as u32, sex_pdx::config::schema::program_index).flatten().map_or(-1, |i| i as i32);
        sex_pdx::serial_record!("[files.config.program] row={} program={}", row, index);
        return c::Reply { status: c::OK, key: row, value: index }.word();
    }
    // The Shell asks which of the launcher's programs this machine lacks (`c::PRESENT`).
    if let Some((c::PRESENT, chunk)) = c::decode_request(arg0) {
        if caller != SHELL || chunk > 1 { return c::Reply { status: c::DENIED, key: chunk, value: 0 }.word(); }
        let absent = crate::launcher_present::absent(chunk as usize);
        return c::Reply { status: c::OK, key: chunk, value: absent as i32 }.word();
    }
    // The Shell asks at boot whether any existing user/config/Tether evidence exists on disk.
    if let Some((c::BOOT_EVIDENCE, _)) = c::decode_request(arg0) {
        if !boot_evidence_caller_allowed(caller) { return c::Reply { status: c::DENIED, key: 0, value: 0 }.word(); }
        let flags = collect_boot_evidence();
        sex_pdx::serial_record!("[files.config.evidence] flags={:#x}", flags);
        return c::Reply { status: c::OK, key: 0, value: flags }.word();
    }
    let reply = c::serve(table(), writer(caller, arg0), arg0, arg1, |config| {
        let mut text = [0u8; TEXT_MAX];
        config.write(&mut text).is_some_and(|n| crate::fs_service::replace_own(PATH, &text[..n]))
    });
    if c::decode_request(arg0).is_some_and(|(verb, _)| verb == c::SET) {
        sex_pdx::serial_record!("[files.config.set] caller={} key={} value={} status={}", caller, reply.key, reply.value, reply.status);
    }
    reply.word()
}

#[cfg(not(test))]
/// One value, for Files' own use, without loading the table: until someone has asked
/// for settings (the Shell does at start) the key's default stands. Loading here could
/// re-enter the filesystem in the middle of a request.
pub fn value(id: u16) -> i32 {
    match unsafe { &*core::ptr::addr_of!(TABLE) } {
        Some(t) => t.value(id),
        None => sex_pdx::config::schema::key(id).map_or(0, |k| k.default),
    }
}

#[cfg(not(test))]
/// Whether the live settings table has been loaded from disk (e.g. Shell's boot query).
pub fn is_loaded() -> bool {
    unsafe { (*core::ptr::addr_of!(TABLE)).is_some() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_config::Config;

    #[test]
    fn spindle_program_may_only_set_setup_later_and_never_other_keys() {
        let mut cfg = Config::new();
        let allow_spindle = |arg0| can_write_request(false, true, arg0);

        // /bin/spindle MAY set SETUP_LATER = 1.
        let arg0 = c::request(c::SET, id::SETUP_LATER);
        let r = c::serve(&mut cfg, allow_spindle(arg0), arg0, 1, |_| true);
        assert_eq!(r.status, c::OK);
        assert_eq!(cfg.value(id::SETUP_LATER), 1);

        // /bin/spindle MUST BE DENIED for every other settings key!
        for forbidden_key in [
            id::SETUP_DONE,
            id::GPU_MODE,
            id::NTP,
            id::STARTUP,
            id::WALLPAPER,
            id::SCALE,
            id::LOCK_ON_IDLE,
        ] {
            let before = cfg.value(forbidden_key);
            let a0 = c::request(c::SET, forbidden_key);
            let reply = c::serve(&mut cfg, allow_spindle(a0), a0, 1, |_| true);
            assert_eq!(reply.status, c::DENIED, "key {forbidden_key} must be denied for /bin/spindle");
            assert_eq!(cfg.value(forbidden_key), before);
        }

        // Unprivileged programs are denied even for SETUP_LATER.
        let unpriv = can_write_request(false, false, c::request(c::SET, id::SETUP_LATER));
        assert!(!unpriv);
        assert_eq!(
            c::serve(&mut cfg, unpriv, c::request(c::SET, id::SETUP_LATER), 0, |_| true).status,
            c::DENIED
        );

        // Full writers (Shell / Tatami / live BOOT Whorl) keep full write access.
        assert!(can_write_request(true, false, c::request(c::SET, id::WALLPAPER)));
        assert_eq!(
            c::serve(&mut cfg, true, c::request(c::SET, id::WALLPAPER), 2, |_| true).status,
            c::OK
        );
    }

    #[test]
    fn boot_evidence_is_shell_only() {
        assert!(boot_evidence_caller_allowed(SHELL));
        for caller in [0, 1, 2, 4, 7, 100, u32::MAX] {
            assert!(
                !boot_evidence_caller_allowed(caller),
                "BOOT_EVIDENCE must deny non-Shell PD {caller}"
            );
        }
    }
}
