// SPDX-License-Identifier: GPL-3.0-only
//! Settings: one place for every setting SexOS keeps (`sex-config`).
//!
//! Pages are the schema's sections; typing searches every setting by name. Left and
//! Right change the chosen value and Files saves it at once; the Shell and other
//! parts of the system pick the change up from Files. Files lets this program, run
//! from `/data/settings`, change settings; any other program may only read them.
#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]

extern crate alloc;

mod a11y_settings;
mod about;
mod candy_gui;
mod facts;
mod l10n;
mod grants;
mod model;
mod os_migrator;
mod password_manager;
mod profile_sync;
mod security;
mod setup;
mod updater;
mod updates;
mod wink;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use candy_gui::{Glyphs, GuiState, SidebarView, UiAction, UpdatesField, SIDEBAR_ITEMS};
use model::{Change, Model};
use sex_app::settings;
use sex_app::{Event, Nav, Window};
use sex_config::{id, Config, KEYS};
use sex_pdx::app_pointer::Kind as PointerKind;
use sex_pdx::package as pkg;

const _: () = assert!(grants::GRANTS[0].0 == pkg::NETWORK && grants::GRANTS[1].0 == pkg::MICROPHONE && grants::MACHINE == pkg::MACHINE);

#[cfg(not(test))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[settings.fatal] {}", info);
    sex_pdx::task_finish(1);
}

const TAB: u8 = 0x0F;
const ESC: u8 = 0x01;
const ENTER: u8 = 0x1C;
const BACKSPACE: u8 = 0x0E;
const KEY_A: u8 = 0x1E;
const KEY_P: u8 = 0x19;
const KEY_V: u8 = 0x2F;
const PAGE_UP: u8 = 0x49;
const PAGE_DOWN: u8 = 0x51;

/// Every value as Files holds it now (defaults for any it cannot answer).
fn load() -> (Config, u64) {
    let mut values = Config::new();
    let generation = settings::generation().unwrap_or(0);
    let mut failed = 0;
    for k in KEYS.iter() {
        match settings::get(k.id) { Ok(v) => { let _ = values.set(k.id, v); } Err(_) => failed += 1 }
    }
    sex_pdx::serial_record!("[settings.load] generation={} failed={} night={}", generation, failed, values.value(sex_config::id::NIGHT_LIGHT));
    (values, generation)
}

/// The Privacy page's program rows, from Files. Files lets this program, and no other,
/// list grants and change the person's answers (`sex_pdx::package`).
fn load_app_perms(window: &mut Window, gui: &mut GuiState) {
    let mut buf = [0u8; sex_pdx::app_permissions::MAX_CONFIG_BYTES];
    gui.app_perms = match sex_app::files::read(window, sex_pdx::app_permissions::CONFIG_PATH_AT, &mut buf) {
        Ok(n) => sex_pdx::app_permissions::PermissionTable::parse(&buf[..n]),
        Err(_) => sex_pdx::app_permissions::PermissionTable::new(),
    };
}

fn save_app_perms(window: &mut Window, m: &mut Model, gui: &GuiState, notice: &str) {
    let mut buf = [0u8; sex_pdx::app_permissions::MAX_CONFIG_BYTES];
    let n = gui.app_perms.serialize(&mut buf);
    match sex_app::files::write(window, sex_pdx::app_permissions::CONFIG_PATH_AT, &buf[..n]) {
        Ok(()) => m.say(notice),
        Err(_) => m.say("Could not save Spotlight app permissions."),
    }
}

fn caller_is_keyholder(gui: &GuiState) -> bool {
    security::caller_is_keyholder_allowed(
        gui.account.password_set,
        gui.account.exists,
        gui.account.home_state,
        gui.security.keyholder_verified,
    )
}

fn send_collar_pdx(op: u64, a0: u64, a1: u64, a2: u64) -> Option<u64> {
    match sex_pdx::pdx_call_wait(sex_pdx::SLOT_STORAGE, op, a0, a1, a2) {
        (0, word) => sex_collar::decode_pdx_ok(word),
        _ => None,
    }
}

fn verify_keyholder_password(window: &mut Window, m: &mut Model, gui: &mut GuiState) {
    let n = gui.security.pass_len;
    if n == 0 {
        gui.security.note = b"Enter lock password to authorize Keyholder.";
        gui.security.note_bad = true;
        m.say("Enter lock password first.");
        return;
    }
    let mut tmp = [0u8; 64];
    tmp[..n].copy_from_slice(&gui.security.pass_buf[..n]);
    gui.security.wipe_pass();
    let res = settings::password(sex_config::secret::CHECK, &tmp[..n]);
    for b in tmp.iter_mut() {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    match res {
        Ok(sex_config::secret::OK) | Ok(sex_config::secret::NO_PASSWORD) => {
            gui.security.keyholder_verified = true;
            gui.security.note = b"Keyholder session verified.";
            gui.security.note_bad = false;
            m.say("Keyholder verified.");
        }
        _ => {
            gui.security.keyholder_verified = false;
            gui.security.note = b"Incorrect lock password.";
            gui.security.note_bad = true;
            m.say("Keyholder password verification failed.");
        }
    }
    let _ = window;
}

fn save_choke_rules(window: &mut Window, m: &mut Model, gui: &GuiState, notice: &str) {
    let mut buf = [0u8; sex_pdx::app_permissions::FIREWALL_MAX_BYTES];
    let n = gui.security.firewall.serialize(&mut buf);
    match sex_app::files::write(window, sex_net::firewall::CHOKE_RULES_PATH_AT, &buf[..n]) {
        Ok(()) => m.say(notice),
        Err(_) => m.say("Could not save Choke firewall rules."),
    }
}

fn load_security(window: &mut Window, m: &mut Model, gui: &mut GuiState) {
    let mut gbuf = [0u8; sex_collar::TIMED_GRANTS_MAX_BYTES];
    let mut rbuf = [0u8; 4096];
    let mut dbuf = [0u8; 4096];
    let mut cbuf = [0u8; sex_pdx::app_permissions::FIREWALL_MAX_BYTES];
    let grants_s = sex_app::files::read(window, sex_collar::TIMED_GRANTS_PATH_AT.as_bytes(), &mut gbuf)
        .ok()
        .and_then(|n| core::str::from_utf8(&gbuf[..n]).ok());
    let rules_s = sex_app::files::read(window, b"@/system/collar/rules", &mut rbuf)
        .ok()
        .and_then(|n| core::str::from_utf8(&rbuf[..n]).ok());
    let diary_s = sex_app::files::read(window, sex_collar::DIARY_PATH_AT.as_bytes(), &mut dbuf)
        .ok()
        .and_then(|n| core::str::from_utf8(&dbuf[..n]).ok());
    let choke_s = sex_app::files::read(window, sex_net::firewall::CHOKE_RULES_PATH_AT, &mut cbuf)
        .ok()
        .and_then(|n| core::str::from_utf8(&cbuf[..n]).ok());
    let now_s = sex_pdx::get_ticks() / 1000;
    if gui.security.load(grants_s, rules_s, diary_s, choke_s, now_s) {
        // Trigger authoritative Collar PDX sweep & reload read-only view.
        let _ = send_collar_pdx(sex_collar::OP_KEYHOLDER_REVOKE, 0, 0, 0);
        if let Ok(n) = sex_app::files::read(window, sex_collar::TIMED_GRANTS_PATH_AT.as_bytes(), &mut gbuf) {
            if let Ok(s) = core::str::from_utf8(&gbuf[..n]) {
                let _ = gui.security.load(Some(s), rules_s, diary_s, choke_s, now_s);
            }
        }
        m.say("Auto-revoked expired Keyholder grants.");
    } else {
        let _ = m;
    }
}

fn load_grants(window: &mut Window, m: &mut Model, gui: &mut GuiState, rows: &mut [grants::Row; grants::ROWS_MAX]) -> usize {
    load_app_perms(window, gui);
    load_security(window, m, gui);
    let (status, report) = sex_app::files::package(window, pkg::GRANTS, b"", 0);
    let n = if status == sex_pdx::fs::OK { grants::parse(&report, rows) } else { 0 };
    let defaults = [m.values.value(sex_config::id::FIRST_RUN_NETWORK), m.values.value(sex_config::id::FIRST_RUN_MICROPHONE)];
    let mut text = [0u8; model::EXTRA_MAX];
    let k = grants::render(&rows[..n], defaults, &mut text);
    m.set_extra(&text[..k], n);
    gui.set_grants(&rows[..n]);
    sex_pdx::serial_record!("[settings.grants] status={} rows={}", status, n);
    n
}

/// Left (take away) or Right (give) on a program row: the person's answer, to Files.
fn change_grant(window: &mut Window, m: &mut Model, row: &grants::Row, allow: bool) {
    let (status, _) = sex_app::files::package(window, pkg::CONSENT, row.program(), grants::consent(row, allow));
    let program = core::str::from_utf8(row.program()).unwrap_or("?");
    sex_pdx::serial_record!("[settings.grant] program={} grant={} allow={} status={}", program, row.word(), allow as u8, status);
    m.say(if status != sex_pdx::fs::OK { "Files did not take the change." } else if allow { "Allowed from its next run." } else { "Taken away from its next run." });
}

fn collect_kernel_facts() -> about::Facts {
    use sex_pdx::{mesh_stats as ms, system_stats as ss};
    let overview = ss::overview();
    let memory = ms::memory();
    let kernel = ss::kernel();
    let mut domains = 0;
    let mut at = 0;
    while let Some(pd) = ss::next(at) { if pd <= at || domains >= 4096 { break; } domains += 1; at = pd; }
    about::Facts {
        cores: overview.map(|o| o.cores),
        program_limit: memory.map(|x| x.limit_pages),
        program_lent: memory.map(|x| x.lent_pages),
        free_frames: kernel.map(|k| k.free_frames),
        kernel_heap: kernel.map(|k| k.heap_used),
        domains,
        uptime_s: sex_pdx::get_ticks() / 1000,
    }
}

/// The Updates, Storage or About page's lines: Files' facts (`sex_pdx::facts`, answered
/// to this program alone), and on About the kernel's numbers first. True while Files is
/// still hashing the boot image, a step per request: ask again soon.
fn load_info(window: &mut Window, m: &mut Model, gui: &mut GuiState, page: &str) -> bool {
    use sex_pdx::facts as f;
    let (topic, render): (u64, fn(&[u8], &mut [u8]) -> usize) = match page {
        "updates" => (f::UPDATES, facts::updates),
        "storage" => (f::STORAGE, facts::storage),
        _ => (f::ABOUT, facts::about),
    };
    let mut data = [0u8; 2048];
    let got = sex_app::files::facts(window, topic, &mut data);
    let data = match got { Ok(n) => &data[..n], Err(_) => &[][..] };
    if topic == f::UPDATES {
        gui.updates.local_version = updates::parse_local_version(data);
        if !gui.updates.config_loaded {
            load_dotfiles_config(window, gui);
        }
        if gui.updates.system_status_len == 0 {
            let ufacts = updater::UpdateFacts::parse(data);
            if ufacts.installed {
                let mut sbuf = [0u8; 96];
                let sn = ufacts.format_status_banner(&mut sbuf);
                gui.updates.set_system_status(&sbuf[..sn]);
            }
        }
    }
    let mut text = [0u8; model::INFO_MAX];
    let mut n = if topic == f::ABOUT {
        let k = collect_kernel_facts();
        gui.about.update_about(k, data);
        if gui.about.fs_health_len == 0 {
            let mut sbuf = [0u8; 1024];
            if let Ok(sn) = sex_app::files::facts(window, f::STORAGE, &mut sbuf) {
                gui.about.update_storage(&sbuf[..sn]);
            }
        }
        about_lines(&k, &mut text)
    } else {
        0
    };
    if topic == f::UPDATES {
        gui.about.update_about(gui.about.kernel, data);
    } else if topic == f::STORAGE {
        gui.about.update_storage(data);
    }
    n += render(data, &mut text[n..]);
    m.set_info(&text[..n]);
    let word = |k| facts::field(data, k).and_then(|v| core::str::from_utf8(v).ok()).unwrap_or("-");
    sex_pdx::serial_record!("[settings.facts] page={} status={} slot={} version={} filesystem={} health={} image={}", page, got.err().unwrap_or(0), word("slot"), word("version"), word("filesystem"), word("health"), word("image"));
    facts::hashing(data)
}

/// Bounded HTTP/HTTPS GET following up to `updates::MAX_REDIRECTS` redirects via `sex_app::net::request`.
fn http_get_bounded(
    window: &mut Window,
    initial_url: &str,
    bearer: Option<&str>,
    max_bytes: usize,
) -> Result<(u16, Vec<u8>), &'static str> {
    let mut url = initial_url.to_string();
    let auth_header: Option<String> = bearer
        .filter(|t| !t.is_empty())
        .map(|t| format!("Bearer {}", t));

    for hop in 0..=updates::MAX_REDIRECTS {
        let send_auth = auth_header.is_some()
            && (hop == 0 || url.starts_with("https://raw.githubusercontent.com/"));
        let hdr_with_auth: [(&str, &str); 2];
        let hdr_plain: [(&str, &str); 1] = [("Accept", "*/*")];
        let headers: &[(&str, &str)] = if send_auth {
            let auth = auth_header.as_deref().unwrap_or("");
            hdr_with_auth = [("Accept", "*/*"), ("Authorization", auth)];
            &hdr_with_auth
        } else {
            &hdr_plain
        };
        let req = sex_fetch::Request {
            method: "GET",
            url: &url,
            headers,
            body: &[],
            trusted_origin: false,
            referrer: None,
        };
        let resp = match sex_app::net::request(window, &req, None, max_bytes) {
            Ok(r) => r,
            Err(sex_app::net::Error::TooLarge) => return Err("response exceeds size limit"),
            Err(sex_app::net::Error::NotAllowed) => return Err("network permission denied (+net)"),
            Err(sex_app::net::Error::Offline) => return Err("offline (no network)"),
            Err(sex_app::net::Error::Address) => return Err("invalid URL or host"),
            Err(_) => return Err("network request failed"),
        };
        if resp.head.is_redirect() {
            let loc = resp.head.get("location").unwrap_or("");
            match sex_fetch::join(&url, loc) {
                Some(next) => {
                    url = next;
                    continue;
                }
                None => return Err("invalid redirect URL"),
            }
        }
        return Ok((resp.head.status, resp.body));
    }
    Err("too many redirects")
}

/// Loads Tatami's local dotfiles config from `/data/tatami/dotfiles.conf` (confined `dotfiles.conf` first).
fn load_dotfiles_config(window: &mut Window, gui: &mut GuiState) {
    let mut buf = [0u8; 512];
    for path in updates::DOTFILES_CONF_PATHS {
        if let Ok(n) = sex_app::files::read(window, path.as_bytes(), &mut buf) {
            gui.updates.config = updates::DotfilesConfig::parse(&buf[..n]);
            gui.updates.config_loaded = true;
            sex_pdx::serial_record!(
                "[settings.dotfiles.load] path={} repo={} branch={} has_token={} auto_sync={}",
                path,
                gui.updates.config.repo_str(),
                gui.updates.config.branch_str(),
                (gui.updates.config.token_len > 0) as u8,
                gui.updates.config.auto_sync as u8
            );
            return;
        }
    }
    gui.updates.config_loaded = true;
}

/// Saves Tatami's local dotfiles config to confined `dotfiles.conf` (`/data/tatami/dotfiles.conf`).
fn save_dotfiles_config(window: &mut Window, gui: &mut GuiState, m: &mut Model) -> bool {
    let mut buf = [0u8; 512];
    let n = gui.updates.config.serialize(&mut buf);
    for (idx, path) in updates::DOTFILES_CONF_PATHS.iter().enumerate() {
        if idx == 2 {
            let _ = sex_app::files::mkdir(window, b"/data");
            let _ = sex_app::files::mkdir(window, b"/data/tatami");
        }
        if sex_app::files::write(window, path.as_bytes(), &buf[..n]).is_ok() {
            let _ = sex_app::files::sync(window);
            gui.updates.set_dotfiles_status(b"Saved config to /data/tatami/dotfiles.conf");
            sex_pdx::serial_record!(
                "[settings.dotfiles.save] path={} repo={} branch={} has_token={} auto_sync={}",
                path,
                gui.updates.config.repo_str(),
                gui.updates.config.branch_str(),
                (gui.updates.config.token_len > 0) as u8,
                gui.updates.config.auto_sync as u8
            );
            m.say("Dotfiles configuration saved.");
            return true;
        }
    }
    gui.updates.set_dotfiles_status(b"Could not save dotfiles.conf (disk read-only?)");
    m.say("Could not save dotfiles.conf.");
    false
}

/// Fetches `sexos-update.txt` + signatures, verifies them via `sexfiles`, and updates status.
fn check_system_update(window: &mut Window, gui: &mut GuiState, m: &mut Model) {
    let _ = load_info(window, m, gui, "updates");
    #[cfg(all(not(test), target_os = "none"))]
    updater::live::check_and_verify(window, gui, m, show, http_get_bounded);
}

/// Directly verifies, downloads (Patchwork delta with full-image fallback), and stages the OTA
/// update into the inactive A/B slot via `sexfiles` `w::UPDATE`.
fn install_system_update(window: &mut Window, gui: &mut GuiState, m: &mut Model) {
    let _ = load_info(window, m, gui, "updates");
    #[cfg(all(not(test), target_os = "none"))]
    updater::live::install_direct(window, gui, m, show, http_get_bounded);
    let _ = load_info(window, m, gui, "updates");
}

/// Syncs known dotfiles from `https://raw.githubusercontent.com/<owner>/<repo>/<branch>/<path>`.
fn sync_dotfiles_now(window: &mut Window, gui: &mut GuiState, m: &mut Model) {
    if !gui.updates.config.has_valid_repo() {
        gui.updates.set_dotfiles_status(b"Enter a valid GitHub repo (owner/repo) first.");
        m.say("Enter a valid owner/repo first.");
        return;
    }

    let repo = gui.updates.config.repo_str().to_string();
    let branch = gui.updates.config.branch_str().to_string();
    let token = gui.updates.config.token_str().to_string();
    let bearer = if token.is_empty() { None } else { Some(token.as_str()) };

    gui.updates.set_dotfiles_status(b"Syncing dotfiles from GitHub...");
    m.say("Syncing dotfiles...");
    show(window, m, gui);

    let mut synced = 0usize;
    let mut missing = 0usize;
    let mut write_errors = 0usize;

    for target in updates::DOTFILES_TARGETS {
        let mut url_buf = [0u8; 256];
        let Some(url_len) = updates::build_raw_github_url(&repo, &branch, target.remote_path, &mut url_buf) else {
            continue;
        };
        let url = core::str::from_utf8(&url_buf[..url_len]).unwrap_or("");
        match http_get_bounded(window, url, bearer, updates::DOTFILE_MAX_BYTES) {
            Ok((200, body)) => {
                let mut wrote = false;
                for (idx, path) in target.local_paths.iter().enumerate() {
                    if idx == 1 {
                        let _ = sex_app::files::mkdir(window, b"/data");
                        if let Some(dir) = target.mkdir_dir {
                            let _ = sex_app::files::mkdir(window, dir.as_bytes());
                        }
                    }
                    if sex_app::files::write(window, path.as_bytes(), &body).is_ok() {
                        let _ = sex_app::files::sync(window);
                        wrote = true;
                        break;
                    }
                }
                if wrote {
                    synced += 1;
                } else {
                    write_errors += 1;
                }
            }
            Ok((404, _)) => {
                missing += 1;
            }
            Ok((status @ (401 | 403), _)) => {
                let msg = format!("Auth failed (HTTP {}) - check GitHub token.", status);
                gui.updates.set_dotfiles_status(msg.as_bytes());
                gui.updates.dotfiles_synced = false;
                sex_pdx::serial_record!("[settings.dotfiles.sync] repo={} auth_error={}", repo, status);
                m.say("Dotfiles auth failed (check token).");
                return;
            }
            Ok((status, _)) => {
                let msg = format!("Dotfiles sync failed: HTTP {}", status);
                gui.updates.set_dotfiles_status(msg.as_bytes());
                gui.updates.dotfiles_synced = false;
                sex_pdx::serial_record!("[settings.dotfiles.sync] repo={} http_status={}", repo, status);
                m.say("Dotfiles sync failed.");
                return;
            }
            Err(why) => {
                let msg = format!("Dotfiles sync failed: {}", why);
                gui.updates.set_dotfiles_status(msg.as_bytes());
                gui.updates.dotfiles_synced = false;
                sex_pdx::serial_record!("[settings.dotfiles.sync] repo={} error={}", repo, why);
                m.say("Dotfiles sync failed.");
                return;
            }
        }
    }

    if write_errors > 0 && synced == 0 {
        gui.updates.dotfiles_synced = false;
        gui.updates.set_dotfiles_status(b"Fetched dotfiles but could not write to /data.");
        m.say("Could not write synced dotfiles to /data.");
    } else {
        let mut msg_buf = [0u8; 96];
        let mlen = updates::format_synced_status(synced, &repo, &mut msg_buf);
        gui.updates.dotfiles_synced = synced > 0;
        gui.updates.set_dotfiles_status(&msg_buf[..mlen]);
        m.say(core::str::from_utf8(&msg_buf[..mlen]).unwrap_or("Dotfiles synced."));
    }
    sex_pdx::serial_record!(
        "[settings.dotfiles.sync] repo={} synced={} missing={} write_errors={}",
        repo,
        synced,
        missing,
        write_errors
    );
}

/// The About page's lines from the kernel's numbers (syscall 87); returns their length.
fn about_lines(k: &about::Facts, text: &mut [u8]) -> usize {
    sex_pdx::serial_record!("[settings.about] cores={} domains={} limit_pages={}", k.cores.unwrap_or(0), k.domains, k.program_limit.unwrap_or(0));
    about::render(k, env!("CARGO_PKG_VERSION"), text)
}

/// Queries `sexfiles` for the raw GPT partition table (`INSTALL_LIST | INSTALL_LIST_RAW`).
fn refresh_install_parts_raw(window: &mut Window, gui: &mut GuiState) -> &'static str {
    let mut raw = [0u8; 2048];
    let flags = sex_pdx::fs::INSTALL_LIST | sex_pdx::fs::INSTALL_LIST_RAW;
    match sex_app::files::install(window, b"", 0, flags, &mut raw) {
        Ok(n) => {
            gui.install.parse_raw(&raw[..n]);
            sex_pdx::serial_record!("[settings.install.list] parts={} total_sectors={}", gui.install.part_count, gui.install.total_sectors);
            "Disk partition table refreshed."
        }
        Err(e) => {
            gui.install.loaded = true;
            gui.install.set_report(b"Unable to read disk partitions from Files.");
            sex_pdx::serial_record!("[settings.install.list] error={}", e);
            "Could not read disk partition table."
        }
    }
}

fn refresh_install_parts(window: &mut Window, gui: &mut GuiState, m: &mut Model) {
    let msg = refresh_install_parts_raw(window, gui);
    m.say(msg);
}

/// Dispatches a dry-run (`go = false`) or atomic (`go = true`) install request to `sexfiles`.
fn run_install_raw(window: &mut Window, gui: &mut GuiState, go: bool) -> (bool, &'static str) {
    let Some(row) = gui.install.selected_row().copied() else {
        return (false, "Select a replaceable partition or Free Space first.");
    };
    let (offset, mut flags) = if row.kind == candy_gui::DiskPartKind::FreeSpace {
        (0u64, 0u64)
    } else {
        (row.part_num as u64, sex_pdx::fs::INSTALL_REPLACE)
    };
    if go {
        flags |= sex_pdx::fs::INSTALL_GO;
    }
    let mut out = [0u8; 2048];
    match sex_app::files::install(window, b"", offset, flags, &mut out) {
        Ok(n) => {
            gui.install.set_report(&out[..n]);
            gui.install.plan_ready = !go;
            sex_pdx::serial_record!("[settings.install.run] go={} part={} bytes={}", go as u8, offset, n);
            (true, if go { "Graft completed. Reboot to start SexOS." } else { "Dry-run plan ready. Nothing written yet." })
        }
        Err(e) => {
            gui.install.set_report(b"Graft request was refused by Files.");
            sex_pdx::serial_record!("[settings.install.run] go={} part={} error={}", go as u8, offset, e);
            (false, "Graft request failed.")
        }
    }
}

fn run_install_action(window: &mut Window, gui: &mut GuiState, m: &mut Model, go: bool) {
    if gui.install.selected_row().is_none() {
        m.say("Select a replaceable partition or Free Space first.");
        return;
    }
    if go {
        m.say("Grafting SexOS... Do not power off.");
        show(window, m, gui);
    }
    let (_, msg) = run_install_raw(window, gui, go);
    m.say(msg);
}

/// Probes `/EFI/SEXOS/NVGSP.PAK` (via `facts::UPDATES` `nvgsp=`) and fallback `/firmware/NVGSP.PAK`.
fn probe_nvgsp_status(window: &mut Window, gui: &mut GuiState) -> setup::NvgspStatus {
    let mut buf = [0u8; 1024];
    let on_esp = match sex_app::files::facts(window, sex_pdx::facts::UPDATES, &mut buf) {
        Ok(n) => facts::field(&buf[..n], "nvgsp") == Some(b"1"),
        Err(_) => false,
    };
    let status = if on_esp {
        setup::NvgspStatus::OnEsp
    } else if sex_app::files::size(window, b"/firmware/NVGSP.PAK").is_ok()
        || sex_app::files::size(window, b"/NVGSP.PAK").is_ok()
    {
        setup::NvgspStatus::InStoreOnly
    } else {
        setup::NvgspStatus::Missing
    };
    gui.nvgsp_status = status;
    sex_pdx::serial_record!("[settings.nvgsp] status={}", status.badge());
    status
}

/// Queries encrypted `/home` state (`sex_pdx::home_lock::STATE`) and suggested size from `STORAGE` facts.
fn refresh_home_state(window: &mut Window, gui: &mut GuiState) {
    let mut sbuf = [0u8; 1024];
    if let Ok(sn) = sex_app::files::facts(window, sex_pdx::facts::STORAGE, &mut sbuf) {
        let mut s = setup::Setup::new();
        s.apply_storage_facts(&sbuf[..sn]);
        gui.account.home_mib = s.home_mib;
    }
    match sex_app::files::home_state(window) {
        Ok(st) => {
            gui.account.home_loaded = true;
            gui.account.home_state = st;
            gui.account.home_note_bad = false;
            if st == 1 {
                gui.security.keyholder_verified = false;
                gui.security.wipe_pass();
            }
        }
        Err(e) => {
            gui.account.home_loaded = false;
            sex_pdx::serial_record!("[settings.home] state=err status={}", e);
        }
    }
    sex_pdx::serial_record!(
        "[settings.home] loaded={} state={} mib={}",
        gui.account.home_loaded as u8,
        gui.account.home_state,
        gui.account.home_mib
    );
}

/// Bounded-timeout `sexnet` Wi-Fi status RPC (`sex_pdx::wifi_status`).
fn wifi_rpc(action: u64, a: u64, b: u64) -> Option<u64> {
    use sex_pdx::wifi_status as ws;
    sex_pdx::pdx_call_checked(sex_pdx::SLOT_NET, ws::OP, action, a, b).ok()?;
    let began = sex_pdx::get_ticks();
    while sex_pdx::get_ticks().saturating_sub(began) < 350 {
        if let Some(msg) = sex_pdx::pdx_try_listen_raw(0) {
            if msg.type_id == 1 && msg.caller_pd == 13 && ws::is_reply(msg.arg0) {
                return Some(msg.arg0);
            }
        } else {
            sex_pdx::sys_yield();
        }
    }
    None
}

/// Loads `/data/wifi.conf` (shared with Spindle) into `gui.wifi`.
fn load_wifi_conf(window: &mut Window, gui: &mut GuiState) {
    let mut buf = [0u8; candy_gui::WIFI_CONF_MAX];
    match sex_app::files::read(window, candy_gui::WIFI_CONF_PATH, &mut buf) {
        Ok(n) => {
            gui.wifi.parse_wifi_conf(&buf[..n]);
            sex_pdx::serial_record!("[settings.wifi.load] known={} bytes={}", gui.wifi.known_count, n);
        }
        Err(_) => {
            gui.wifi.known_count = 0;
            gui.wifi.loaded = true;
        }
    }
}

/// Persists `gui.wifi.known` to `/data/wifi.conf` in the multi-network format shared with Spindle.
fn save_wifi_conf_raw(window: &mut Window, gui: &GuiState) -> bool {
    let _ = sex_app::files::mkdir(window, b"/data");
    let mut buf = [0u8; candy_gui::WIFI_CONF_MAX];
    let n = gui.wifi.serialize_wifi_conf(&mut buf);
    match sex_app::files::write(window, candy_gui::WIFI_CONF_PATH, &buf[..n]) {
        Ok(()) => {
            sex_pdx::serial_record!("[settings.wifi.save] known={} bytes={}", gui.wifi.known_count, n);
            true
        }
        Err(_) => false,
    }
}

fn save_wifi_conf(window: &mut Window, gui: &GuiState, m: &mut Model) -> bool {
    if save_wifi_conf_raw(window, gui) {
        true
    } else {
        m.say("Could not write /data/wifi.conf.");
        false
    }
}

/// Queries live Wi-Fi chip status and visible scanned networks from `sexnet`.
fn refresh_wifi_live(gui: &mut GuiState) {
    use sex_pdx::wifi_status as ws;
    let Some(word) = wifi_rpc(ws::STATE, 0, 0) else {
        gui.wifi.connected = false;
        gui.wifi.set_status(b"Wi-Fi service unavailable");
        return;
    };
    let s = ws::State::of(word);
    gui.wifi.connected = matches!(s.phase, ws::ASSOCIATED | ws::CONNECTED);
    match s.phase {
        ws::NONE => gui.wifi.set_status(b"No Intel Wi-Fi hardware detected"),
        ws::STARTING => gui.wifi.set_status(b"Starting Wi-Fi firmware..."),
        ws::SCANNING => gui.wifi.set_status(b"Scanning nearby networks..."),
        ws::READY => gui.wifi.set_status(b"Ready (disconnected)"),
        ws::JOINING | ws::JOINED | ws::ASSOCIATING | ws::HANDSHAKE => gui.wifi.set_status(b"Connecting..."),
        ws::ASSOCIATED => gui.wifi.set_status(b"Connected (Open)"),
        ws::CONNECTED => gui.wifi.set_status(b"Connected (WPA2/WPA3)"),
        _ => gui.wifi.set_status(b"Last join failed - click Scan Wi-Fi"),
    }

    // Fetch up to MAX_WIFI_SCAN visible networks when available.
    gui.wifi.scan_count = 0;
    let limit = (s.networks as usize).min(candy_gui::MAX_WIFI_SCAN);
    for idx in 0..limit {
        let Some(info_word) = wifi_rpc(ws::NETWORK, idx as u64, ws::PART_INFO) else { break };
        if info_word == ws::MISSING || info_word == ws::REFUSED { break; }
        let info = ws::Info::of(info_word);
        let ssid_len = (info.ssid_len as usize).min(32);
        let mut ssid_buf = [0u8; 35];
        let parts = (ssid_len + 6) / 7;
        for p in 0..parts {
            if let Some(w) = wifi_rpc(ws::NETWORK, idx as u64, ws::PART_SSID + p as u64) {
                ws::word_bytes(w, &mut ssid_buf[p * 7..]);
            }
        }
        let mut entry = candy_gui::WifiScanEntry::EMPTY;
        entry.scan_idx = idx as u16;
        entry.ssid[..ssid_len].copy_from_slice(&ssid_buf[..ssid_len]);
        entry.ssid_len = ssid_len;
        entry.rssi = info.rssi;
        entry.channel = info.channel;
        entry.security = info.security;
        gui.wifi.scanned[gui.wifi.scan_count] = entry;
        gui.wifi.scan_count += 1;
    }

    if gui.wifi.connected && gui.wifi.active_ssid_len == 0 && gui.wifi.known_count > 0 {
        let first = gui.wifi.known[0];
        gui.wifi.set_active_ssid(first.ssid_bytes());
    }
    if gui.wifi.active_ssid_len > 0 {
        let cur = gui.wifi.active_ssid;
        let clen = gui.wifi.active_ssid_len;
        for i in 0..gui.wifi.scan_count {
            if gui.wifi.scanned[i].ssid_bytes() == &cur[..clen] {
                gui.wifi.signal_rssi = gui.wifi.scanned[i].rssi;
                break;
            }
        }
    }
}

/// Attempts to join `ssid` using `sexnet` if it appears in the current scan list.
fn wifi_join_raw(gui: &mut GuiState, ssid: &[u8], pass: &[u8]) -> &'static str {
    use sex_pdx::wifi_status as ws;
    let found = (0..gui.wifi.scan_count)
        .find(|&i| gui.wifi.scanned[i].ssid_bytes() == ssid)
        .map(|i| gui.wifi.scanned[i].scan_idx as u64);
    let Some(scan_idx) = found else {
        return "Saved to /data/wifi.conf (auto-connects when in range).";
    };
    if pass.len() >= ws::PASSWORD_MIN {
        let parts = (pass.len() + 6) / 7;
        for p in 0..parts {
            let from = p * 7;
            let word = ws::bytes_word(&pass[from..pass.len().max(from)]);
            let _ = wifi_rpc(ws::PASSWORD, (p as u64) | ((pass.len() as u64) << 8), word);
        }
    }
    let _ = wifi_rpc(ws::JOIN, scan_idx, 0);
    gui.wifi.set_active_ssid(ssid);
    gui.wifi.set_status(b"Connecting...");
    "Saved to /data/wifi.conf and joining Wi-Fi..."
}

fn wifi_join_ssid(gui: &mut GuiState, ssid: &[u8], pass: &[u8], m: &mut Model) {
    m.say(wifi_join_raw(gui, ssid, pass));
}

fn submit_wifi_join(window: &mut Window, gui: &mut GuiState, m: &mut Model) {
    use sex_pdx::wifi_status as ws;
    let ssid_len = gui.wifi.form_ssid_len;
    let pass_len = gui.wifi.form_pass_len;
    if ssid_len == 0 || ssid_len > 32 {
        m.say("Enter an SSID (1-32 characters) first.");
        return;
    }
    if pass_len > 0 && !(ws::PASSWORD_MIN..=ws::PASSWORD_MAX).contains(&pass_len) {
        m.say("Wi-Fi passphrase must be 8-63 characters (or empty for open).");
        return;
    }
    let ssid = gui.wifi.form_ssid;
    let pass = gui.wifi.form_pass;
    gui.wifi.upsert_known(&ssid[..ssid_len], &pass[..pass_len]);
    let _ = save_wifi_conf(window, gui, m);
    wifi_join_ssid(gui, &ssid[..ssid_len], &pass[..pass_len], m);
    gui.wifi.form_pass = [0; 63];
    gui.wifi.form_pass_len = 0;
    gui.wifi.focus = candy_gui::WifiFieldFocus::None;
}

static mut GUI: GuiState = GuiState::new();
static mut GLYPHS: Glyphs = Glyphs::new();

fn show(window: &mut Window, m: &Model, gui: &mut GuiState) {
    let (w, h) = window.size();
    let px = window.pixels();
    let w = w.clamp(64, 4096);
    let h = h.clamp(64, px.len() / w);
    let g = unsafe { &mut *core::ptr::addr_of_mut!(GLYPHS) };
    candy_gui::render_gui(&mut px[..w * h], w, h, g, gui, m);
    window.show_pixels(w, h);
}

fn show_setup(window: &mut Window, gui: &mut GuiState, s: &setup::Setup, status: &[u8]) {
    let (w, h) = window.size();
    let px = window.pixels();
    let w = w.clamp(64, 4096);
    let h = h.clamp(64, px.len() / w);
    let g = unsafe { &mut *core::ptr::addr_of_mut!(GLYPHS) };
    candy_gui::render_setup_gui(&mut px[..w * h], w, h, g, gui, s, status);
    window.show_pixels(w, h);
}

fn apply_gpu_mode_live(choice: i32) {
    use sex_pdx::power as p;
    let dgpu_mode = match choice {
        1 => p::DGPU_ON,
        2 => p::DGPU_OFF,
        _ => p::DGPU_AUTO,
    };
    let r = p::control(p::CTL_DGPU, dgpu_mode);
    sex_pdx::serial_record!(
        "[settings.gpu.mode] choice={} dgpu_mode={} status={}",
        choice,
        dgpu_mode,
        match r { Ok(()) => 0, Err(e) => e }
    );
}

fn persist_setting(
    m: &mut Model,
    live_arena: &model::LiveConfigPublisher,
    key_id: u16,
    value: i32,
    generation: &mut u64,
) -> bool {
    if key_id == id::GPU_MODE {
        apply_gpu_mode_live(value);
    }
    if key_id == id::STARTUP && m.values.value(id::STARTUP_CUSTOMIZED) == 0 {
        let pairs = [(id::STARTUP_CUSTOMIZED, 1), (id::STARTUP, value)];
        return persist_setting_batch(m, live_arena, &pairs, generation);
    }
    let result = settings::set(key_id, value);
    sex_pdx::serial_record!("[settings.set] key={} value={} status={}", key_id, value, result.err().unwrap_or(0));
    let ok = match result {
        Ok(()) => {
            let _ = m.values.set(key_id, value);
            if let Ok(receipt) = live_arena.commit_setting(key_id, value) {
                sex_pdx::serial_record!(
                    "[settings.arena] epoch={} wake_mask={:#x} section_mask={:#x}",
                    receipt.epoch,
                    receipt.wake_mask,
                    receipt.changed_section_mask
                );
            }
            m.say("Saved.");
            true
        }
        Err(e) if e == sex_pdx::config::NOT_SAVED => {
            let _ = m.values.set(key_id, value);
            if let Ok(receipt) = live_arena.commit_setting(key_id, value) {
                sex_pdx::serial_record!(
                    "[settings.arena] epoch={} wake_mask={:#x} section_mask={:#x}",
                    receipt.epoch,
                    receipt.wake_mask,
                    receipt.changed_section_mask
                );
            }
            m.say("Applied live (disk read-only).");
            true
        }
        Err(e) => {
            m.say(settings::message(e));
            false
        }
    };
    *generation = settings::generation().unwrap_or(*generation);
    ok
}

/// Atomically persists a multi-key commit batch to Files and publishes all
/// accepted keys into `SharedConfigArena` in a single epoch.
fn persist_setting_batch(
    m: &mut Model,
    live_arena: &model::LiveConfigPublisher,
    pairs: &[(u16, i32)],
    generation: &mut u64,
) -> bool {
    let mut committed: Vec<(u16, i32)> = Vec::with_capacity(pairs.len() + 1);
    let mut all_ok = true;
    let mut any_readonly = false;
    let mut last_err: Option<sex_app::settings::Error> = None;

    for &(key_id, value) in pairs {
        if key_id == id::GPU_MODE {
            apply_gpu_mode_live(value);
        }
        if key_id == id::STARTUP
            && m.values.value(id::STARTUP_CUSTOMIZED) == 0
            && !committed.iter().any(|&(k, _)| k == id::STARTUP_CUSTOMIZED)
        {
            match settings::set(id::STARTUP_CUSTOMIZED, 1) {
                Ok(()) => {
                    let _ = m.values.set(id::STARTUP_CUSTOMIZED, 1);
                    committed.push((id::STARTUP_CUSTOMIZED, 1));
                }
                Err(e) if e == sex_pdx::config::NOT_SAVED => {
                    let _ = m.values.set(id::STARTUP_CUSTOMIZED, 1);
                    committed.push((id::STARTUP_CUSTOMIZED, 1));
                    any_readonly = true;
                }
                Err(_) => {}
            }
        }
        let result = settings::set(key_id, value);
        sex_pdx::serial_record!(
            "[settings.set] key={} value={} status={}",
            key_id,
            value,
            result.err().unwrap_or(0)
        );
        match result {
            Ok(()) => {
                let _ = m.values.set(key_id, value);
                committed.push((key_id, value));
            }
            Err(e) if e == sex_pdx::config::NOT_SAVED => {
                let _ = m.values.set(key_id, value);
                committed.push((key_id, value));
                any_readonly = true;
            }
            Err(e) => {
                all_ok = false;
                last_err = Some(e);
            }
        }
    }

    if !committed.is_empty() {
        if let Ok(receipt) = live_arena.commit_batch(&committed) {
            sex_pdx::serial_record!(
                "[settings.arena] batch={} epoch={} wake_mask={:#x} section_mask={:#x}",
                committed.len(),
                receipt.epoch,
                receipt.wake_mask,
                receipt.changed_section_mask
            );
        }
    }
    if all_ok {
        m.say(if any_readonly {
            "Applied live (disk read-only)."
        } else {
            "Saved."
        });
    } else if let Some(e) = last_err {
        m.say(settings::message(e));
    }
    *generation = settings::generation().unwrap_or(*generation);
    all_ok
}

/// Reads the account from Files (`sex_config::account`) for the Users & Accounts page
/// and the sidebar card.
/// Where Leeloo Passport keeps sealed backups: `<id hex>` under it, sent and fetched
/// with the access token derived from the recovery phrase.
const PASSPORT_TROUSSEAU: &str = "https://passport.xirtus.com/v1/trousseau/";

fn hex_of(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes { s.push(b"0123456789abcdef"[(b >> 4) as usize] as char); s.push(b"0123456789abcdef"[(b & 15) as usize] as char); }
    s
}

/// (URL, bearer token) of the Passport entry for an access block (id, token).
fn passport_entry(access: &[u8; sex_config::trousseau::ACCESS_BYTES]) -> (String, String) {
    (format!("{}{}", PASSPORT_TROUSSEAU, hex_of(&access[..8])), hex_of(&access[8..]))
}

/// One request to Passport; the status, or why there is none.
fn passport_call(window: &mut Window, method: &str, url: &str, token: &str, body: &[u8], max: usize) -> Result<(u16, Vec<u8>), &'static str> {
    let auth = format!("Bearer {}", token);
    let headers: [(&str, &str); 3] = [("Accept", "application/octet-stream"), ("Authorization", &auth), ("Content-Type", "application/octet-stream")];
    let req = sex_fetch::Request { method, url, headers: &headers, body, trusted_origin: false, referrer: None };
    match sex_app::net::request(window, &req, None, max) {
        Ok(r) => Ok((r.head.status, r.body)),
        Err(sex_app::net::Error::NotAllowed) => Err("no network permission"),
        Err(sex_app::net::Error::Offline) => Err("offline"),
        Err(_) => Err("not reachable"),
    }
}

fn load_backup(gui: &mut GuiState) {
    gui.account.backup = settings::backup::state().ok();
    let b = gui.account.backup;
    sex_pdx::serial_record!("[settings.backup] loaded={} key={} confirmed={} sealed={}", b.is_some() as u8, b.is_some_and(|b| b.key) as u8, b.is_some_and(|b| b.confirmed) as u8, b.map_or(0, |b| b.sealed));
}

fn backup_note(gui: &mut GuiState, note: &'static [u8], bad: bool) { gui.account.backup_note = note; gui.account.backup_note_bad = bad; }

/// Set Up Backup: makes the key and shows its phrase to write down. Nothing is sealed
/// until the owner asks.
fn backup_start(gui: &mut GuiState) {
    let made = settings::backup::make_key();
    sex_pdx::serial_record!("[settings.backup] make_key status={}", match made { Ok(()) => 0, Err(e) => e });
    if made.is_err() { backup_note(gui, b"The backup key could not be made.", true); return; }
    gui.account.phrase = settings::backup::phrase().ok();
    backup_note(gui, b"Write the 24 words down, in order, then press I Wrote It Down.", false);
    load_backup(gui);
}

/// Back Up Now: Files seals the setup into Tatami's own folder; Tatami sends the
/// sealed bundle to Passport under the key's id.
fn backup_now(window: &mut Window, gui: &mut GuiState) {
    let size = match settings::backup::seal() {
        Ok(n) => n,
        Err(e) => { sex_pdx::serial_record!("[settings.backup] seal status={}", e); backup_note(gui, b"The backup could not be made.", true); return; }
    };
    load_backup(gui);
    let mut bundle = alloc::vec![0u8; sex_config::trousseau::BUNDLE_MAX];
    let n = match sex_app::files::read(window, sex_config::trousseau::BUNDLE_OWN, &mut bundle) { Ok(n) => n, Err(_) => 0 };
    let access = settings::backup::access();
    let sent = match access {
        Ok(a) if n > 0 => {
            let (url, token) = passport_entry(&a);
            passport_call(window, "PUT", &url, &token, &bundle[..n], 4096)
        }
        _ => Err("not sealed"),
    };
    for b in bundle.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
    match sent {
        Ok((200..=204, _)) => {
            sex_pdx::serial_record!("[settings.backup] sealed={} passport=ok", size);
            backup_note(gui, b"Backed up to Leeloo Passport.", false);
        }
        Ok((status, _)) => {
            sex_pdx::serial_record!("[settings.backup] sealed={} passport_status={}", size, status);
            backup_note(gui, b"Saved on this computer (trousseau.ltr). Leeloo Passport did not take it yet.", true);
        }
        Err(why) => {
            sex_pdx::serial_record!("[settings.backup] sealed={} passport={}", size, why);
            backup_note(gui, b"Saved on this computer (trousseau.ltr). Leeloo Passport is not reachable.", true);
        }
    }
}

/// Restore: the typed phrase finds the backup on Passport (or a trousseau.ltr copied
/// into Tatami's folder), and Files writes its files back.
fn restore_run(window: &mut Window, gui: &mut GuiState) {
    let (words, known, total) = candy_gui::restore_words(gui.account.restore_bytes());
    if known != 24 || total != 24 { backup_note(gui, b"Type all 24 words of the recovery phrase.", true); return; }
    let put = settings::backup::put_phrase(&words);
    let access = put.and_then(|()| settings::backup::phrase_access());
    let access = match access {
        Ok(a) => a,
        Err(sex_config::trousseau::WRONG_PHRASE) => { backup_note(gui, b"That phrase is not right: check each word and their order.", true); return; }
        Err(e) => { sex_pdx::serial_record!("[settings.restore] access status={}", e); backup_note(gui, b"The restore could not start.", true); return; }
    };
    let (url, token) = passport_entry(&access);
    match passport_call(window, "GET", &url, &token, &[], sex_config::trousseau::BUNDLE_MAX) {
        Ok((200, body)) if !body.is_empty() => {
            let _ = sex_app::files::write(window, sex_config::trousseau::BUNDLE_OWN, &body);
            let _ = sex_app::files::sync(window);
            sex_pdx::serial_record!("[settings.restore] passport=ok bytes={}", body.len());
        }
        Ok((status, _)) => sex_pdx::serial_record!("[settings.restore] passport_status={} local=try", status),
        Err(why) => sex_pdx::serial_record!("[settings.restore] passport={} local=try", why),
    }
    let r = settings::backup::restore();
    sex_pdx::serial_record!("[settings.restore] status={} files={}", match r { Ok(_) => 0, Err(e) => e }, r.unwrap_or(0));
    gui.account.forget_phrases();
    backup_note(gui, match r {
        Ok(_) => b"Restored. Reboot to finish: Wi-Fi, tether, settings and your account come back.",
        Err(sex_config::trousseau::NONE) => b"No backup found for that phrase on Leeloo Passport or this computer.",
        Err(sex_config::trousseau::WRONG_KEY) => b"The backup here belongs to another phrase.",
        Err(sex_config::trousseau::WRONG_PHRASE) => b"That phrase is not right: check each word and their order.",
        Err(_) => b"The backup could not be restored.",
    }, r.is_err());
    load_backup(gui);
}

const TOTP_PREFIX: &str = "totp.";

fn totp_entry_name(name: &str) -> Option<String> {
    let full = alloc::format!("{TOTP_PREFIX}{name}");
    leeloo_keychain::valid_name(full.as_bytes()).then_some(full)
}

fn set_totp_for(name: &str, secret_input: &str) {
    let Some(totp_name) = totp_entry_name(name) else { return };
    if let Some(raw) = password_manager::parse_totp_secret(secret_input) {
        let b32 = leeloo_accounts::totp::base32(&raw);
        let _ = sex_app::keychain::add(&totp_name, "token", "localhost", "tatami", "2fa-totp", &b32);
    }
}

fn remove_totp_for(name: &str) {
    if let Some(totp_name) = totp_entry_name(name) {
        let _ = sex_app::keychain::prune(&totp_name);
    }
}

fn refresh_totp_rows(gui: &mut GuiState) {
    for i in 0..gui.keychain.count {
        let r = &mut gui.keychain.rows[i];
        if !r.has_totp {
            r.totp_code.wipe();
            r.totp_rem = 0;
            continue;
        }
        let name = core::str::from_utf8(r.name.bytes()).unwrap_or("");
        if let Some(totp_name) = totp_entry_name(name) {
            if let Ok((code, rem)) = sex_app::keychain::totp(&totp_name) {
                let code_s = alloc::format!("{code:06}");
                r.totp_code.set(code_s.as_bytes());
                r.totp_rem = rem;
                continue;
            }
        }
        r.totp_code.wipe();
        r.totp_rem = 0;
    }
}

/// The Keychain card: entries (never values) and the three latest uses.
fn load_keychain(gui: &mut GuiState) {
    let k = &mut gui.keychain;
    let mut totp_owners: Vec<String> = Vec::new();
    match sex_app::keychain::list_all() {
        Ok(all) => {
            k.available = true;
            let mut primary = Vec::new();
            for e in all {
                if let Some(owner) = e.item.name.strip_prefix(TOTP_PREFIX) {
                    totp_owners.push(owner.into());
                } else {
                    primary.push(e);
                }
            }
            k.count = primary.len().min(candy_gui::KEY_ROWS);
            k.more = primary.len() - k.count;
            for (row, e) in k.rows.iter_mut().zip(primary.iter()) {
                row.name.set(e.item.name.as_bytes());
                row.kind.set(e.item.kind.as_bytes());
                row.sites.set(e.item.hosts.join(", ").as_bytes());
                row.apps.set(e.programs.join(", ").as_bytes());
                row.last_used = e.last_used;
                row.has_totp = totp_owners.iter().any(|o| o == &e.item.name);
            }
        }
        Err(e) => { k.available = false; k.count = 0; k.more = 0; sex_pdx::serial_record!("[settings.keychain] list=fail status={}", e); }
    }
    refresh_totp_rows(gui);
    let k = &mut gui.keychain;
    k.uses_n = 0;
    if let Ok(log) = sex_app::keychain::uses() {
        for (when, program, name) in log.iter().rev().take(3) {
            let mut t = [0u8; 24];
            let n = candy_gui::civil_text(*when, &mut t);
            let mut line = alloc::vec::Vec::with_capacity(96);
            line.extend_from_slice(&t[..n]);
            line.extend_from_slice(b"   ");
            line.extend_from_slice(program.as_bytes());
            line.extend_from_slice(" used ".as_bytes());
            line.extend_from_slice(name.as_bytes());
            k.uses[k.uses_n].set(&line);
            k.uses_n += 1;
        }
    }
    sex_pdx::serial_record!("[settings.keychain] available={} entries={} uses={}", k.available as u8, k.count + k.more, k.uses_n);
}

/// Adds or updates the form's entry; the typed key is wiped whatever happens.
fn keychain_add(gui: &mut GuiState) {
    let k = &mut gui.keychain;
    fn text(b: &[u8]) -> &str { core::str::from_utf8(b).unwrap_or("") }
    let (kind, _) = candy_gui::KEY_KINDS[k.kind % candy_gui::KEY_KINDS.len()];
    let name_str = String::from(text(k.name.bytes()));
    let totp_str = String::from(text(k.totp.bytes()));
    let was_edit = k.editing_row.is_some();
    let r = sex_app::keychain::add(&name_str, kind, text(k.sites.bytes()), text(k.apps.bytes()), "", text(k.value.bytes()));
    k.value.wipe();
    match r {
        Ok(()) => {
            if !totp_str.trim().is_empty() {
                set_totp_for(&name_str, &totp_str);
            }
            k.clear_form();
            k.note = if was_edit { b"Updated entry. Only the apps and sites listed can use it." } else { b"Added. Only the apps and sites listed can use it." };
            k.note_bad = false;
        }
        Err(sex_app::keychain::k::FULL) => { k.note = b"The keychain is full: prune a key first."; k.note_bad = true; }
        Err(sex_app::keychain::k::INVALID) => { k.note = b"Check the name, the sites and the key: one of them can't be used."; k.note_bad = true; }
        Err(_) => { k.note = b"The key could not be added."; k.note_bad = true; }
    }
    load_keychain(gui);
}

fn keychain_generate(gui: &mut GuiState) {
    let k = &mut gui.keychain;
    let res = if k.gen_passphrase {
        password_manager::generate_passphrase(password_manager::PassphraseOptions::default())
    } else {
        password_manager::generate_password(password_manager::PasswordOptions::default())
    };
    match res {
        Ok(generated) => {
            k.value.set(generated.as_bytes());
            k.note = if k.gen_passphrase {
                b"Generated a 5-word BIP-39 passphrase into Key."
            } else {
                b"Generated a 20-char random password into Key."
            };
            k.note_bad = false;
        }
        Err(_) => {
            k.note = b"Hardware CSPRNG unavailable; cannot generate key.";
            k.note_bad = true;
        }
    }
}

fn keychain_edit(gui: &mut GuiState, row: usize) {
    if row >= gui.keychain.count { return; }
    let r = gui.keychain.rows[row];
    let k = &mut gui.keychain;
    k.name.set(r.name.bytes());
    k.sites.set(r.sites.bytes());
    k.apps.set(r.apps.bytes());
    k.value.wipe();
    k.totp.wipe();
    k.kind = candy_gui::KEY_KINDS.iter().position(|(w, _)| w.as_bytes() == r.kind.bytes()).unwrap_or(2);
    k.editing_row = Some(row);
    k.focus = Some(candy_gui::KeyField::Value);
    k.note = if r.has_totp {
        b"Editing entry: secret & 2FA remain sealed in Keychain unless replaced."
    } else {
        b"Editing entry: update Sites/Apps/2FA and enter or Generate Key, then Save Changes."
    };
    k.note_bad = false;
}

fn keychain_copy_totp(window: &mut Window, gui: &mut GuiState, row: usize) {
    if row >= gui.keychain.count { return; }
    refresh_totp_rows(gui);
    let r = gui.keychain.rows[row];
    if !r.has_totp { return; }
    if let Ok(code) = core::str::from_utf8(r.totp_code.bytes()) {
        let _ = sex_app::clipboard::copy(window, code);
        gui.keychain.note = b"Copied 6-digit 2FA code to clipboard.";
        gui.keychain.note_bad = false;
    }
}

fn collect_vault_entries_for_export(gui: &GuiState) -> Vec<password_manager::VaultEntry> {
    let edited_secret = core::str::from_utf8(gui.keychain.value.bytes()).unwrap_or("").trim();
    let edited_totp = core::str::from_utf8(gui.keychain.totp.bytes()).unwrap_or("").trim();
    let mut out = Vec::new();
    for i in 0..gui.keychain.count {
        let r = &gui.keychain.rows[i];
        let name = core::str::from_utf8(r.name.bytes()).unwrap_or("").to_string();
        let kind = core::str::from_utf8(r.kind.bytes()).unwrap_or("password").to_string();
        let sites = core::str::from_utf8(r.sites.bytes()).unwrap_or("").to_string();
        let apps = core::str::from_utf8(r.apps.bytes()).unwrap_or("").to_string();
        let totp_secret = if gui.keychain.editing_row == Some(i) && !edited_totp.is_empty() {
            edited_totp.to_string()
        } else {
            String::new()
        };
        // Raw keychain secret & 2FA values never leave Leeloo Keychain unless explicitly entered
        // in the editor buffer for the selected row; otherwise export metadata + placeholder.
        let password = if gui.keychain.editing_row == Some(i) && !edited_secret.is_empty() {
            edited_secret.to_string()
        } else {
            String::from(password_manager::SEALED_PLACEHOLDER)
        };
        out.push(password_manager::VaultEntry {
            name,
            kind,
            sites,
            apps,
            username: String::new(),
            password,
            totp_secret,
            note: String::from("Exported from Leeloo Keychain"),
        });
    }
    out
}

fn keychain_export_vault(window: &mut Window, gui: &mut GuiState, kdbx: bool) {
    let pass = core::str::from_utf8(gui.keychain.vault_pass.bytes()).unwrap_or("").to_string();
    if pass.is_empty() {
        gui.keychain.note = b"Type a Vault Key passphrase first to encrypt the export.";
        gui.keychain.note_bad = true;
        return;
    }
    let entries = collect_vault_entries_for_export(gui);
    let Ok(entropy) = password_manager::hardware_entropy_40() else {
        gui.keychain.note = b"Hardware CSPRNG unavailable; export aborted.";
        gui.keychain.note_bad = true;
        return;
    };
    let payload = if kdbx {
        password_manager::export_kdbx(&entries, &pass, entropy)
    } else {
        password_manager::export_encrypted_json(&entries, &pass, entropy).map(|s| s.into_bytes())
    };
    let Ok(bytes) = payload else {
        gui.keychain.note = b"Could not encrypt vault export.";
        gui.keychain.note_bad = true;
        return;
    };
    let default_name: &[u8] = if kdbx { b"leeloo-vault.kdbx" } else { b"leeloo-vault.json" };
    let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
    let Ok(path) = sex_app::files::pick(window, sex_app::files::Pick::Save, default_name, &mut out).map(|p| p.to_vec()) else {
        return;
    };
    match sex_app::files::write(window, &path, &bytes) {
        Ok(()) => {
            gui.keychain.vault_pass.wipe();
            gui.keychain.note = if kdbx {
                b"Exported standard KDBX 4.1 vault (2FA + metadata; sealed keys stay in Keychain)."
            } else {
                b"Exported encrypted JSON vault."
            };
            gui.keychain.note_bad = false;
        }
        Err(_) => {
            gui.keychain.note = b"Could not save vault file.";
            gui.keychain.note_bad = true;
        }
    }
}

fn keychain_import_vault(window: &mut Window, gui: &mut GuiState) {
    let pass = core::str::from_utf8(gui.keychain.vault_pass.bytes()).unwrap_or("").to_string();
    let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
    let Ok(path) = sex_app::files::pick(window, sex_app::files::Pick::Open, b"", &mut out).map(|p| p.to_vec()) else {
        return;
    };
    let Ok(size) = sex_app::files::size(window, &path) else {
        gui.keychain.note = b"Could not read vault file.";
        gui.keychain.note_bad = true;
        return;
    };
    let mut buf = alloc::vec![0u8; (size as usize).min(2 << 20)];
    let Ok(n) = sex_app::files::read_at(window, &path, 0, &mut buf) else {
        gui.keychain.note = b"Could not read vault file.";
        gui.keychain.note_bad = true;
        return;
    };
    buf.truncate(n);
    match password_manager::import_vault_auto(&buf, &pass) {
        Ok(entries) => {
            let mut imported = 0usize;
            let mut sealed_skipped = 0usize;
            let mut totp_updated = 0usize;
            for e in entries {
                if e.is_sealed_placeholder() {
                    sealed_skipped += 1;
                    if !e.totp_secret.is_empty() && leeloo_keychain::valid_name(e.name.as_bytes()) {
                        set_totp_for(&e.name, &e.totp_secret);
                        totp_updated += 1;
                    }
                    continue;
                }
                if !leeloo_keychain::valid_name(e.name.as_bytes()) || !leeloo_keychain::valid_value(e.password.as_bytes()) {
                    continue;
                }
                let kind = if matches!(e.kind.as_str(), "api_key" | "token" | "password") { e.kind.as_str() } else { "password" };
                let sites = if e.sites.is_empty() { e.name.as_str() } else { e.sites.as_str() };
                let apps = if e.apps.is_empty() { "web" } else { e.apps.as_str() };
                if sex_app::keychain::add(&e.name, kind, sites, apps, &e.note, &e.password).is_ok() {
                    if !e.totp_secret.is_empty() {
                        set_totp_for(&e.name, &e.totp_secret);
                    }
                    imported += 1;
                }
            }
            gui.keychain.vault_pass.wipe();
            if imported > 0 {
                gui.keychain.note = b"Imported vault entries into Leeloo Keychain.";
                gui.keychain.note_bad = false;
            } else if sealed_skipped > 0 {
                gui.keychain.note = if totp_updated > 0 {
                    b"Sealed placeholder entries kept unchanged; 2FA secrets restored."
                } else {
                    b"Skipped sealed placeholder entries (use Edit to set or re-enter secrets)."
                };
                gui.keychain.note_bad = false;
            } else {
                gui.keychain.note = b"No compatible entries found in vault.";
                gui.keychain.note_bad = true;
            }
            load_keychain(gui);
        }
        Err(password_manager::VaultError::EmptyPassphrase) => {
            gui.keychain.note = b"Enter the Vault Key passphrase first, then Import Vault.";
            gui.keychain.note_bad = true;
        }
        Err(_) => {
            gui.keychain.note = b"Wrong Vault Key passphrase or unsupported vault format.";
            gui.keychain.note_bad = true;
        }
    }
}

/// `tatami keychain NAME<TAB>SITES<TAB>APPS`: another app (Valentine adding a mail
/// account) opens the Keychain form filled in, with the key field focused. The person
/// types the key here, in Settings; the app that asked never sees it.
fn keychain_from_args(window: &mut Window, m: &mut Model, gui: &mut GuiState) {
    let mut buf = [0u8; sex_pdx::fs::ARGS_MAX];
    let args = sex_app::files::args(window, &mut buf);
    let Some(rest) = args.strip_prefix(b"keychain\t") else { return };
    let mut f = rest.split(|c| *c == b'\t');
    let (name, sites, apps) = (f.next().unwrap_or(b""), f.next().unwrap_or(b""), f.next().unwrap_or(b""));
    if !leeloo_keychain::valid_name(name) { return; }
    gui.view = SidebarView::Accounts;
    sync_page_for_view(m, gui.view);
    load_keychain(gui);
    let k = &mut gui.keychain;
    k.name.set(name);
    k.sites.set(sites);
    k.apps.set(apps);
    k.value.wipe();
    k.kind = candy_gui::KEY_KINDS.iter().position(|(w, _)| *w == "password").unwrap_or(0);
    k.focus = Some(candy_gui::KeyField::Value);
    k.note = b"Type the password, then Add. Only the apps listed may use it, and only with those servers.";
    k.note_bad = false;
    sex_pdx::serial_record!("[settings.keychain] prefill name_len={}", name.len());
}

fn keychain_prune(gui: &mut GuiState, row: usize) {
    if row >= gui.keychain.count { return; }
    let name = gui.keychain.rows[row].name;
    let name_str = core::str::from_utf8(name.bytes()).unwrap_or("");
    let r = sex_app::keychain::prune(name_str);
    if r.is_ok() { remove_totp_for(name_str); }
    gui.keychain.note = if r.is_ok() { b"Pruned. Apps can no longer use it." } else { b"The key could not be pruned." };
    gui.keychain.note_bad = r.is_err();
    load_keychain(gui);
}

fn load_account(gui: &mut GuiState) {
    load_backup(gui);
    load_keychain(gui);
    let a = &mut gui.account;
    a.password_set = settings::password_set().unwrap_or(false);
    match settings::account(&mut a.name) {
        Ok(Some((len, info))) => {
            a.exists = true;
            a.name_len = len;
            a.picture = info.picture;
            a.phone = info.phone;
            a.two_step = info.two_step;
            a.loaded = true;
        }
        Ok(None) => { a.exists = false; a.name_len = 0; a.loaded = true; }
        Err(e) => { a.loaded = false; sex_pdx::serial_record!("[settings.account] load=fail status={}", e); }
    }
    sex_pdx::serial_record!("[settings.account] loaded={} exists={} name_len={} picture={} password={}", a.loaded as u8, a.exists as u8, a.name_len, a.picture.code(), a.password_set as u8);
}

/// Saves the typed name: the first one makes this computer's account.
fn save_account_name(m: &mut Model, gui: &mut GuiState) {
    let mut name = [0u8; sex_config::account::NAME_MAX];
    let trimmed = {
        let e = gui.account.edit_bytes();
        let start = e.iter().position(|c| *c != b' ').unwrap_or(e.len());
        let end = e.iter().rposition(|c| *c != b' ').map_or(start, |i| i + 1);
        let n = end - start;
        name[..n].copy_from_slice(&e[start..end]);
        n
    };
    gui.account.editing = false;
    if trimmed == 0 { m.say("Type a name first."); return; }
    let r = settings::set_account_name(&name[..trimmed]);
    sex_pdx::serial_record!("[settings.account] name_len={} status={}", trimmed, match r { Ok(()) => 0, Err(e) => e });
    m.say(match r { Ok(()) => "Name saved. The lock screen shows it next time it locks.", Err(_) => "The name could not be saved." });
    load_account(gui);
}

/// The "Add your phone" session while its sheet is open.
static mut WINK: Option<wink::Session> = None;

fn wink_open(gui: &mut GuiState, m: &mut Model) {
    if !gui.account.exists { load_account(gui); }
    if !gui.account.exists { m.say("Add your name first, then add your phone."); return; }
    let name = core::str::from_utf8(&gui.account.name[..gui.account.name_len]).unwrap_or("Me");
    let Some(session) = wink::Session::add_phone(wink::random::<16>(), name) else { m.say("The code could not be made."); return; };
    gui.wink = Some(candy_gui::WinkSheet { code: session.code().clone(), shown: session.shown(), left: session.seconds_left() });
    unsafe { *core::ptr::addr_of_mut!(WINK) = Some(session); }
}

fn wink_close(window: &mut Window, gui: &mut GuiState) {
    if let Some(mut s) = unsafe { (*core::ptr::addr_of_mut!(WINK)).take() } { s.cancel(window); }
    let added = gui.wink.take().is_some_and(|w| matches!(w.shown, wink::Shown::Added(_)));
    if added { load_account(gui); }
}

/// One Wink step; true when the sheet changed.
fn wink_poll(window: &mut Window, gui: &mut GuiState) -> bool {
    let Some(s) = (unsafe { (*core::ptr::addr_of_mut!(WINK)).as_mut() }) else { return false };
    let changed = s.poll(window);
    let Some(sheet) = gui.wink.as_mut() else { return false };
    let left = s.seconds_left();
    let tick = left != sheet.left;
    if changed { sheet.code = s.code().clone(); sheet.shown = s.shown(); }
    sheet.left = left;
    if let wink::Shown::Added(_) = sheet.shown { gui.account.phone = true; }
    changed || tick
}

fn save_account_picture(m: &mut Model, gui: &mut GuiState, picture: sex_config::account::Picture) {
    // A name saved a moment ago may not have been read back yet: ask Files again first.
    if !gui.account.exists { load_account(gui); }
    if !gui.account.exists { m.say("Add your name first, then pick a picture."); sex_pdx::serial_record!("[settings.account] picture={} status=no-account", picture.code()); return; }
    let r = settings::set_account_picture(picture);
    sex_pdx::serial_record!("[settings.account] picture={} status={}", picture.code(), match r { Ok(()) => 0, Err(e) => e });
    if r.is_ok() { gui.account.picture = picture; m.say("Picture saved."); } else { m.say("The picture could not be saved."); }
}

fn sync_page_for_view(m: &mut Model, v: SidebarView) {
    let (pages, n) = model::pages();
    match v {
        SidebarView::SystemPage(idx) if idx < n => {
            m.page = idx;
            m.row = 0;
        }
        _ => {
            if let Some(item) = SIDEBAR_ITEMS.iter().find(|it| it.view == v) {
                if let Some(pidx) = pages[..n].iter().position(|&p| p == item.schema_section) {
                    m.page = pidx;
                    m.row = 0;
                }
            }
        }
    }
}

/// "Add Phone..." on the setup's account step: the typed name becomes the account (a
/// phone's passkey is made for it), then the Wink sheet opens. The status line says what
/// is missing instead.
fn setup_add_phone(gui: &mut GuiState, s: &mut setup::Setup) -> &'static [u8] {
    if s.existing_account || gui.account.exists || gui.account.password_set || gui.account.phone {
        return b"Existing account security is managed in Users & Accounts.";
    }
    if s.name_len == 0 { s.focus(setup::Field::Name); return b"Type your name first, then add your phone."; }
    let r = settings::set_account_name(s.name());
    sex_pdx::serial_record!("[settings.setup] add_phone name_len={} status={}", s.name_len, match r { Ok(()) => 0, Err(e) => e });
    if r.is_err() { return b"Your name could not be saved, so no phone can be added yet."; }
    load_account(gui);
    let name = core::str::from_utf8(&gui.account.name[..gui.account.name_len]).unwrap_or("Me");
    let Some(session) = wink::Session::add_phone(wink::random::<16>(), name) else { return b"The code could not be made." };
    gui.wink = Some(candy_gui::WinkSheet { code: session.code().clone(), shown: session.shown(), left: session.seconds_left() });
    unsafe { *core::ptr::addr_of_mut!(WINK) = Some(session); }
    b""
}

fn commit_oobe_live(live_arena: Option<&model::LiveConfigPublisher>, key_id: u16, value: i32) {
    if key_id == id::GPU_MODE {
        apply_gpu_mode_live(value);
    }
    let r = settings::set(key_id, value);
    sex_pdx::serial_record!("[settings.setup.live] key={} value={} status={}", key_id, value, r.err().unwrap_or(0));
    if r.is_ok() || r == Err(sex_pdx::config::NOT_SAVED) {
        if let Some(arena) = live_arena {
            let _ = arena.commit_setting(key_id, value);
        }
    }
}

/// Saves what a setup step answered; false if Files or home_lock did not take it.
fn setup_out(
    window: &mut Window,
    out: setup::Out,
    live_arena: Option<&model::LiveConfigPublisher>,
    gui: &mut GuiState,
) -> (bool, &'static [u8]) {
    match out {
        setup::Out::Nothing | setup::Out::Stay => (true, b""),
        setup::Out::Values(values) => {
            let mut committed: Vec<(u16, i32)> = Vec::new();
            let mut ok = true;
            for &(k, v) in values.iter().filter(|(k, _)| *k != 0) {
                if k == id::GPU_MODE {
                    apply_gpu_mode_live(v);
                }
                match settings::set(k, v) {
                    Ok(()) => committed.push((k, v)),
                    Err(e) if e == sex_pdx::config::NOT_SAVED => committed.push((k, v)),
                    Err(_) => ok = false,
                }
            }
            if !committed.is_empty() {
                if let Some(arena) = live_arena {
                    let _ = arena.commit_batch(&committed);
                }
            }
            (ok, b"")
        }
        setup::Out::Account {
            name,
            name_len,
            mut password,
            password_len,
            encrypt_home,
            home_mib,
        } => {
            // Never overwrite an existing account, password, passkey, or encrypted /home.
            let named = name_len == 0 || gui.account.exists || {
                let r = settings::set_account_name(&name[..name_len]);
                sex_pdx::serial_record!(
                    "[settings.setup] account name_len={} status={}",
                    name_len,
                    match r { Ok(()) => 0, Err(e) => e }
                );
                r.is_ok()
            };
            let locked = password_len == 0
                || gui.account.password_set
                || settings::password(sex_config::secret::SET, &password[..password_len])
                    == Ok(sex_config::secret::OK);
            let mut msg: &'static [u8] = b"";
            let home_ok = if !encrypt_home || password_len < setup::HOME_PASSWORD_MIN {
                true
            } else {
                let cur = sex_app::files::home_state(window).unwrap_or(sex_pdx::home_lock::STATE_NONE);
                if cur != sex_pdx::home_lock::STATE_NONE {
                    refresh_home_state(window, gui);
                    true
                } else {
                    let mib = home_mib.max(16);
                    let r = sex_app::files::home_setup(window, mib, &password[..password_len]);
                    sex_pdx::serial_record!(
                        "[settings.setup.home] mib={} status={}",
                        mib,
                        match r { Ok(()) => 0, Err(e) => e }
                    );
                    if r.is_ok() {
                        refresh_home_state(window, gui);
                        true
                    } else {
                        msg = b"Account saved, but /home encryption failed (retry in Privacy).";
                        false
                    }
                }
            };
            for b in password.iter_mut() {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
            (named && locked && home_ok, msg)
        }
    }
}

fn on_oobe_step_entered(window: &mut Window, gui: &mut GuiState, s: &mut setup::Setup) {
    match s.step {
        setup::Step::Wifi => {
            if !gui.wifi.loaded {
                load_wifi_conf(window, gui);
            }
            refresh_wifi_live(gui);
        }
        setup::Step::Display => {
            s.nvgsp = probe_nvgsp_status(window, gui);
        }
        setup::Step::Install if s.boot_mode.is_live() && !gui.install.loaded => {
            let _ = refresh_install_parts_raw(window, gui);
        }
        _ => {}
    }
}

/// The 8-step setup assistant: runs until its last step, "Set Up Later", or until the
/// window closes. Every choice is a click (or the keys: Up/Down, Tab, Enter, Esc).
fn first_start(window: &mut Window, live_arena: Option<&model::LiveConfigPublisher>) {
    let gui = unsafe { &mut *core::ptr::addr_of_mut!(GUI) };
    // A grafted system carries the language picked before the graft: setup speaks it.
    let mut s = setup::Setup::suggesting(settings::get(id::LANGUAGE).unwrap_or(0));
    if let Ok(v) = settings::get(id::FORMATS) { s.set_formats(v.max(0) as usize); }
    if let Ok(v) = settings::get(id::HOUR24) { s.hour24 = v != 0; }
    if let Ok(v) = settings::get(id::LAYOUT) {
        if v >= 0 && (v as usize) < sex_config::LAYOUTS.len() {
            s.layout = v as usize;
        }
    }
    if let Ok(v) = settings::get(id::ZONE) {
        if v >= 0 && (v as usize) < sex_config::ZONES.len() {
            s.zone = v as usize;
            s.zone_touched = true;
        }
    }
    if let Ok(v) = settings::get(id::NTP) { s.ntp_auto = v != 0; }
    if let Ok(v) = settings::get(id::SCALE) { s.set_display_scale(v); }
    if let Ok(v) = settings::get(id::NIGHT_LIGHT) { s.set_night_light(v); }
    if let Ok(v) = settings::get(id::REFRESH_RATE) { s.set_refresh_rate(v.max(0) as usize); }
    if let Ok(v) = settings::get(id::GPU_MODE) { s.set_gpu_mode(v.max(0) as usize); }

    load_account(gui);
    refresh_home_state(window, gui);
    if gui.account.exists { s.set_name(gui.account.name()); }
    s.mark_existing_account(
        gui.account.exists,
        gui.account.password_set,
        gui.account.phone,
        gui.account.home_state,
    );
    s.home_mib = gui.account.home_mib;
    let initial_done = settings::get(id::SETUP_DONE).unwrap_or(0);
    let initial_later = settings::get(id::SETUP_LATER).unwrap_or(0);

    let mut fbuf = [0u8; 1024];
    if let Ok(n) = sex_app::files::facts(window, sex_pdx::facts::UPDATES, &mut fbuf) {
        s.set_boot_mode_from_facts(&fbuf[..n]);
    }
    if let Ok(n) = sex_app::files::facts(window, sex_pdx::facts::STORAGE, &mut fbuf) {
        s.apply_storage_facts(&fbuf[..n]);
    }
    s.nvgsp = probe_nvgsp_status(window, gui);
    load_wifi_conf(window, gui);
    refresh_wifi_live(gui);
    if s.boot_mode.is_live() {
        let _ = refresh_install_parts_raw(window, gui);
    }

    let mut status: &[u8] = b"";
    sex_pdx::serial_record!("[settings.setup] step=start live={}", s.boot_mode.is_live() as u8);
    let mut dirty = true;
    let mut hover_due: Option<u64> = None;
    loop {
        // Draw once the queued events are taken (a burst of moves is one frame);
        // a hover change waits for the pointer to rest.
        let event = if dirty {
            match window.poll() {
                Some(e) => e,
                None => {
                    show_setup(window, gui, &s, status);
                    dirty = false;
                    hover_due = None;
                    if s.step == setup::Step::Done { return; }
                    continue;
                }
            }
        } else if gui.wink.is_some() {
            // The phone sheet: one Wink step per turn, and the sheet redrawn as it moves.
            if wink_poll(window, gui) { dirty = true; }
            match window.next_within(wink::POLL_MS) { Some(e) => e, None => continue }
        } else if let Some(due) = hover_due {
            let now = sex_pdx::get_ticks();
            if now >= due { dirty = true; continue; }
            match window.next_within(due - now) { Some(e) => e, None => continue }
        } else {
            match window.next_within(1000) {
                Some(e) => e,
                None => {
                    if (initial_done == 0 && settings::get(id::SETUP_DONE).is_ok_and(|v| v != 0))
                        || (initial_later == 0 && settings::get(id::SETUP_LATER).is_ok_and(|v| v != 0))
                    {
                        sex_pdx::serial_record!("[settings.setup] remote_deferred=1");
                        return;
                    }
                    continue;
                }
            }
        };
        if matches!(event, Event::Key(_) | Event::Resize { .. }) { dirty = true; }
        let step = s.step;
        let out = match event {
            Event::Close => window_close(),
            Event::Pointer(p) => {
                let hit = gui.hit_at(p.x as i32, p.y as i32);
                match p.kind {
                    // Redraw only when the hovered button changes (not per motion).
                    PointerKind::Move => {
                        if gui.hovered != hit {
                            gui.hovered = hit;
                            hover_due = Some(sex_pdx::get_ticks() + HOVER_SETTLE_MS);
                        } else if hover_due.is_some() {
                            hover_due = Some(sex_pdx::get_ticks() + HOVER_SETTLE_MS);
                        }
                        continue;
                    }
                    PointerKind::Up { button: 0 } => {
                        if gui.pressed.take().is_some() { dirty = true; }
                        continue;
                    }
                    PointerKind::Down { button: 0 } => {
                        dirty = true;
                        gui.pressed = hit;
                        status = b"";
                        match hit {
                            Some(UiAction::SetupPick(i)) => {
                                s.pick(i);
                                if s.step == setup::Step::Layout {
                                    commit_oobe_live(live_arena, id::LAYOUT, s.layout as i32);
                                }
                                continue;
                            }
                            Some(UiAction::SetupBack) => {
                                s.back();
                                on_oobe_step_entered(window, gui, &mut s);
                                continue;
                            }
                            Some(UiAction::SetupNext) => s.next(),
                            Some(UiAction::SetupSkip) => s.later(),
                            Some(UiAction::SetupFocus(f)) => {
                                s.focus(match f {
                                    0 => setup::Field::Name,
                                    1 => setup::Field::Password,
                                    _ => setup::Field::Confirm,
                                });
                                continue;
                            }
                            Some(UiAction::SetupGoto(i)) => {
                                s.goto(i);
                                on_oobe_step_entered(window, gui, &mut s);
                                continue;
                            }
                            Some(UiAction::SetupFormatsStep(fwd)) => {
                                s.cycle_formats(fwd);
                                commit_oobe_live(live_arena, id::FORMATS, s.formats as i32);
                                continue;
                            }
                            Some(UiAction::SetupToggleHour24) => {
                                s.toggle_hour24();
                                commit_oobe_live(live_arena, id::HOUR24, if s.hour24 { 1 } else { 0 });
                                continue;
                            }
                            Some(UiAction::SetupKeyTestFocus) => {
                                s.focus_key_test(true);
                                continue;
                            }
                            Some(UiAction::WifiScan) => {
                                let _ = wifi_rpc(sex_pdx::wifi_status::SCAN, 0, 0);
                                refresh_wifi_live(gui);
                                status = b"Wi-Fi scan requested.";
                                continue;
                            }
                            Some(UiAction::WifiSelectScan(idx)) => {
                                if idx < gui.wifi.scan_count {
                                    let net = gui.wifi.scanned[idx];
                                    s.set_wifi_network(net.ssid_bytes(), net.security);
                                    gui.wifi.select_scanned(idx);
                                }
                                continue;
                            }
                            Some(UiAction::SetupWifiFocusSsid) => {
                                s.focus_wifi(setup::WifiField::Ssid);
                                continue;
                            }
                            Some(UiAction::SetupWifiFocusPass) => {
                                s.focus_wifi(setup::WifiField::Password);
                                continue;
                            }
                            Some(UiAction::SetupWifiOfflineSkip) => s.skip_wifi(),
                            Some(UiAction::WifiJoinSubmit) => {
                                let ssid = s.wifi_ssid_bytes();
                                let pass = s.wifi_pass_bytes();
                                if ssid.is_empty() || ssid.len() > 32 {
                                    status = b"Enter or pick a Wi-Fi network SSID first.";
                                    continue;
                                }
                                if !pass.is_empty() && !(setup::HOME_PASSWORD_MIN..=63).contains(&pass.len()) {
                                    s.problem = setup::Needs::WifiPassShort;
                                    status = b"WPA2/WPA3 passphrase must be 8-63 characters.";
                                    continue;
                                }
                                gui.wifi.upsert_known(ssid, pass);
                                let _ = save_wifi_conf_raw(window, gui);
                                status = wifi_join_raw(gui, ssid, pass).as_bytes();
                                refresh_wifi_live(gui);
                                continue;
                            }
                            Some(UiAction::SetupToggleNtp) => {
                                s.toggle_ntp();
                                commit_oobe_live(live_arena, id::NTP, if s.ntp_auto { 1 } else { 0 });
                                continue;
                            }
                            Some(UiAction::SetupZoneUseSuggested) => {
                                s.use_suggested_zone();
                                continue;
                            }
                            Some(UiAction::SetupToggleEncryptHome) => {
                                s.toggle_encrypt_home();
                                continue;
                            }
                            Some(UiAction::SetupSetScale(v)) => {
                                s.set_display_scale(v);
                                commit_oobe_live(live_arena, id::SCALE, s.display_scale);
                                continue;
                            }
                            Some(UiAction::SetupSetNightLight(v)) => {
                                s.set_night_light(v);
                                commit_oobe_live(live_arena, id::NIGHT_LIGHT, s.night_light);
                                continue;
                            }
                            Some(UiAction::SetupStepRefreshRate(fwd)) => {
                                s.step_refresh_rate(fwd);
                                commit_oobe_live(live_arena, id::REFRESH_RATE, s.refresh_rate as i32);
                                continue;
                            }
                            Some(UiAction::SetupSetGpuMode(idx)) => {
                                s.set_gpu_mode(idx);
                                commit_oobe_live(live_arena, id::GPU_MODE, s.gpu_mode as i32);
                                continue;
                            }
                            Some(UiAction::SelectInstallPart(idx)) => {
                                status = if gui.install.select_part(idx) {
                                    b"Graft target selected."
                                } else {
                                    b"That partition is protected and cannot be replaced."
                                };
                                continue;
                            }
                            Some(UiAction::InstallRefresh) => {
                                status = refresh_install_parts_raw(window, gui).as_bytes();
                                continue;
                            }
                            Some(UiAction::InstallPlan) => {
                                let (_, msg) = run_install_raw(window, gui, false);
                                status = msg.as_bytes();
                                continue;
                            }
                            Some(UiAction::InstallExecute) => {
                                if gui.install.selected_row().is_none() {
                                    status = b"Select a replaceable partition or Free Space first.";
                                    continue;
                                }
                                show_setup(window, gui, &s, b"Grafting SexOS... Do not power off.");
                                let (ok, msg) = run_install_raw(window, gui, true);
                                if ok {
                                    s.install_done = true;
                                }
                                status = msg.as_bytes();
                                continue;
                            }
                            Some(UiAction::SetupReboot) => {
                                commit_oobe_live(live_arena, id::SETUP_DONE, 1);
                                commit_oobe_live(live_arena, id::SETUP_LATER, 0);
                                let _ = sex_app::files::sync(window);
                                let _ = sex_pdx::power::request(sex_pdx::power::RESTART);
                                status = b"Reboot requested; power-cycle if VM/hardware waits.";
                                continue;
                            }
                            Some(UiAction::WinkAddPhone) => {
                                status = setup_add_phone(gui, &mut s);
                                continue;
                            }
                            Some(UiAction::WinkClose) => {
                                wink_close(window, gui);
                                continue;
                            }
                            _ => continue,
                        }
                    }
                    _ => continue,
                }
            }
            // The Wink sheet is open: Esc closes it, other keys wait.
            Event::Key(key) if gui.wink.is_some() => {
                if key.code == ESC { wink_close(window, gui); }
                continue;
            }
            Event::Key(key) => {
                status = b"";
                match (sex_app::nav(key), key.code) {
                    (Some(Nav::Up), _) => { s.up_down(false); continue; }
                    (Some(Nav::Down), _) => { s.up_down(true); continue; }
                    (_, ESC) => {
                        s.back();
                        on_oobe_step_entered(window, gui, &mut s);
                        continue;
                    }
                    (_, BACKSPACE) => { s.backspace(); continue; }
                    (_, ENTER) => s.enter(),
                    (_, TAB) => { s.tab(); continue; }
                    _ => { if let Some(c) = sex_app::typed(key) { s.typed(c) } continue; }
                }
            }
            _ => continue,
        };
        if matches!(out, setup::Out::Stay) { continue; }
        let pending_account = matches!(out, setup::Out::Account { encrypt_home: true, .. });
        let (mut ok, custom_msg) = setup_out(window, out, live_arena, gui);
        if pending_account {
            s.resolve_account_commit(ok, gui.account.home_state);
        } else if s.step == setup::Step::Account {
            s.home_state = gui.account.home_state;
            s.has_encrypted_home = gui.account.home_state != 0;
        }
        if s.step != step {
            on_oobe_step_entered(window, gui, &mut s);
        }
        sex_pdx::serial_record!("[settings.setup] step={:?} ok={}", step, ok as u8);
        if !custom_msg.is_empty() {
            status = custom_msg;
        } else if !ok {
            status = b"That could not be saved; it can be changed later in Settings.";
        }
    }
}
/// How long the pointer rests before a hover highlight is drawn.
const HOVER_SETTLE_MS: u64 = 60;
fn window_close() -> ! { sex_pdx::task_finish(0) }

fn setup_arg_requested(window: &mut Window) -> bool {
    let mut buf = [0u8; sex_pdx::fs::ARGS_MAX];
    let args = sex_app::files::args(window, &mut buf);
    let trimmed = core::str::from_utf8(args).unwrap_or("").trim();
    trimmed == "--setup" || trimmed == "setup" || trimmed.split_whitespace().any(|a| a == "--setup")
}

#[cfg(not(test))]
#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut window = Window::open();
    window.title(b"Tatami");
    let live_arena = alloc::boxed::Box::new(
        model::LiveConfigPublisher::new().expect("SharedConfigArena initialization failed"),
    );
    let pending_oobe = settings::get(sex_config::id::SETUP_DONE).is_ok_and(|done| done == 0)
        && settings::get(sex_config::id::SETUP_LATER).is_ok_and(|later| later == 0);
    if pending_oobe || setup_arg_requested(&mut window) {
        first_start(&mut window, Some(&live_arena));
    }
    let (values, mut generation) = load();
    let _ = live_arena.sync_from_config(&values);
    let mut m = Model::new(values);
    let gui = unsafe { &mut *core::ptr::addr_of_mut!(GUI) };
    gui.about.kernel = collect_kernel_facts();
    // Without a name yet, the sidebar's account card says "Add your name" (highlighted).
    load_account(gui);
    refresh_home_state(&mut window, gui);
    let _ = probe_nvgsp_status(&mut window, gui);
    let mut rows = [grants::Row::EMPTY; grants::ROWS_MAX];
    let mut hashing = false;
    keychain_from_args(&mut window, &mut m, gui);
    sex_pdx::serial_record!(
        "[settings.open] generation={} arena_epoch={}",
        generation,
        live_arena.epoch()
    );
    show(&mut window, &m, gui);
    // Pointer motion only marks the window stale; it is drawn once the queued
    // events are taken, so a burst of moves costs one frame, not one per move.
    let mut stale = false;
    // A hover change is drawn once the pointer rests (HOVER_SETTLE_MS without a
    // move), so sweeping across the sidebar costs no frames at all.
    let mut hover_due: Option<u64> = None;
    loop {
        // Adding a phone: one step of the Wink session on every pass, so a moving
        // pointer (a steady stream of events) never stalls the tunnel.
        let winking = unsafe { (*core::ptr::addr_of!(WINK)).as_ref().is_some_and(|w| w.running()) };
        if winking && wink_poll(&mut window, gui) { stale = true; }
        let next = if stale {
            match window.poll() {
                Some(e) => Some(e),
                None => { stale = false; hover_due = None; show(&mut window, &m, gui); continue; }
            }
        } else if let Some(due) = hover_due {
            let now = sex_pdx::get_ticks();
            if now >= due {
                hover_due = None;
                show(&mut window, &m, gui);
                continue;
            }
            match window.next_within(due - now) { Some(e) => Some(e), None => continue }
        } else {
            window.next_within(if winking { wink::POLL_MS } else if hashing { 100 } else { 1000 })
        };
        let Some(event) = next else {
            if winking { continue; }
            // About is open and Files has more of the boot image to hash.
            if let Some(info) = m.info_page().filter(|_| hashing) {
                hashing = load_info(&mut window, &mut m, gui, info);
                show(&mut window, &m, gui);
                continue;
            }
            // Someone else changed a setting (a Shell key, say): show it.
            if settings::generation().is_ok_and(|g| g != generation) {
                let (values, g) = load();
                m.values = values;
                generation = g;
                let _ = live_arena.sync_from_config(&m.values);
                show(&mut window, &m, gui);
            } else if gui.view == SidebarView::Accounts && gui.keychain.rows[..gui.keychain.count].iter().any(|r| r.has_totp) {
                refresh_totp_rows(gui);
                show(&mut window, &m, gui);
            } else if gui.view == SidebarView::Privacy && gui.security.loaded {
                let now_s = sex_pdx::get_ticks() / 1000;
                if gui.security.sweep_expired(now_s) {
                    let _ = send_collar_pdx(sex_collar::OP_KEYHOLDER_REVOKE, 0, 0, 0);
                    load_security(&mut window, &mut m, gui);
                    m.say("Auto-revoked expired Keyholder grant.");
                }
                show(&mut window, &m, gui);
            }
            continue;
        };
        match event {
            Event::Close => window.close(),
            Event::Resize { .. } => {
                show(&mut window, &m, gui);
                continue;
            }
            Event::Pointer(p) => {
                let hit = gui.hit_at(p.x as i32, p.y as i32);
                match p.kind {
                    PointerKind::Wheel { steps } => {
                        if gui.menu.is_some() {
                            gui.menu_scroll = (gui.menu_scroll as i32 - steps as i32).max(0) as usize;
                        } else {
                            gui.scroll_by(-steps as i32 * 28);
                        }
                        stale = true;
                        continue;
                    }
                    PointerKind::Move => {
                        if let Some(t) = gui.drag {
                            let v = candy_gui::panes::slider_value(&t, p.x as i32);
                            if v != gui.drag_value {
                                gui.drag_value = v;
                                stale = true;
                            }
                            continue;
                        }
                        if gui.hovered != hit {
                            gui.hovered = hit;
                            hover_due = Some(sex_pdx::get_ticks() + HOVER_SETTLE_MS);
                        } else if hover_due.is_some() {
                            hover_due = Some(sex_pdx::get_ticks() + HOVER_SETTLE_MS);
                        }
                        continue;
                    }
                    PointerKind::Up { button: 0 } => {
                        // A slider is saved once, where it was let go.
                        if let Some(t) = gui.drag.take() {
                            if gui.drag_value != m.values.value(t.key) {
                                persist_setting(&mut m, &live_arena, t.key, gui.drag_value, &mut generation);
                            }
                            gui.pressed = None;
                            gui.hovered = hit;
                            show(&mut window, &m, gui);
                            continue;
                        }
                        if gui.pressed.is_some() || gui.hovered != hit {
                            gui.pressed = None;
                            gui.hovered = hit;
                            show(&mut window, &m, gui);
                        }
                        continue;
                    }
                    PointerKind::Down { button: 0 } => {
                        // An open menu takes the press: a choice, or closing it.
                        if gui.menu.is_some() {
                            let inside = gui.in_menu(p.x as i32, p.y as i32);
                            gui.menu = None;
                            if let (true, Some(UiAction::SetSettingValue(kid, val))) = (inside, hit) {
                                persist_setting(&mut m, &live_arena, kid, val, &mut generation);
                            }
                            gui.hovered = None;
                            show(&mut window, &m, gui);
                            continue;
                        }
                        gui.hovered = hit;
                        gui.pressed = hit;
                        let Some(act) = hit else {
                            let was_editing = core::mem::replace(&mut gui.account.editing, false)
                                | core::mem::replace(&mut gui.account.restore_editing, false)
                                | gui.keychain.focus.take().is_some();
                            if was_editing | gui.updates.focused_field.take().is_some() | (gui.search_focused || gui.search_selected) {
                                gui.search_focused = false;
                                gui.search_selected = false;
                                show(&mut window, &m, gui);
                            }
                            continue;
                        };
                        if !matches!(act, UiAction::FocusUpdatesField(_)) {
                            gui.updates.focused_field = None;
                        }
                        if !matches!(act, UiAction::FocusAccountName | UiAction::SaveAccountName) {
                            gui.account.editing = false;
                        }
                        if !matches!(act, UiAction::RestoreFocus | UiAction::RestoreRun) {
                            gui.account.restore_editing = false;
                        }
                        if !matches!(act, UiAction::KeychainFocus(_) | UiAction::KeychainKind | UiAction::KeychainAdd | UiAction::KeychainGenerate | UiAction::KeychainGenMode | UiAction::KeychainEdit(_) | UiAction::KeychainCancelEdit) {
                            gui.keychain.focus = None;
                        }
                        if !matches!(act, UiAction::KeyholderPassFocus | UiAction::KeyholderPassVerify) {
                            gui.security.pass_focused = false;
                        }
                        if !matches!(act, UiAction::FocusSearch | UiAction::ClearSearch) {
                            gui.search_focused = false;
                            gui.search_selected = false;
                        }
                        let old_page = m.page;
                        match act {
                            UiAction::SelectView(v) => {
                                m.clear_search();
                                gui.view = v;
                                gui.wifi.focus = candy_gui::WifiFieldFocus::None;
                                gui.scroll_y = 0;
                                sync_page_for_view(&mut m, v);
                                if v == SidebarView::Install && !gui.install.loaded {
                                    refresh_install_parts(&mut window, gui, &mut m);
                                } else if v == SidebarView::Wifi {
                                    if !gui.wifi.loaded {
                                        load_wifi_conf(&mut window, gui);
                                    }
                                    refresh_wifi_live(gui);
                                } else if v == SidebarView::Display {
                                    let _ = probe_nvgsp_status(&mut window, gui);
                                } else if matches!(v, SidebarView::Accounts | SidebarView::Privacy) {
                                    refresh_home_state(&mut window, gui);
                                }
                            }
                            UiAction::FocusSearch => {
                                if gui.search_focused && m.query_len > 0 {
                                    gui.search_selected = !gui.search_selected;
                                } else {
                                    gui.search_focused = true;
                                    gui.search_selected = false;
                                }
                            }
                            UiAction::ClearSearch => {
                                m.clear_search();
                                gui.search_focused = true;
                                gui.search_selected = false;
                            }
                            UiAction::SetTheme(val) => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                persist_setting(&mut m, &live_arena, id::THEME, val, &mut generation);
                            }
                            UiAction::SetAccent(rgb) => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                persist_setting(&mut m, &live_arena, id::ACCENT, rgb, &mut generation);
                            }
                            UiAction::ToggleFrostedGlass => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                let next = if m.values.value(id::REDUCE_TRANSPARENCY) == 0 { 1 } else { 0 };
                                persist_setting(&mut m, &live_arena, id::REDUCE_TRANSPARENCY, next, &mut generation);
                            }
                            UiAction::ToggleAnimations => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                let next = if m.values.value(id::ANIMATIONS) == 0 { 1 } else { 0 };
                                persist_setting(&mut m, &live_arena, id::ANIMATIONS, next, &mut generation);
                            }
                            UiAction::ToggleBoolSetting(kid) => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                let next = if m.values.value(kid) == 0 { 1 } else { 0 };
                                if persist_setting(&mut m, &live_arena, kid, next, &mut generation) && m.on_privacy() {
                                    load_grants(&mut window, &mut m, gui, &mut rows);
                                }
                            }
                            UiAction::SetSettingValue(kid, val) => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                if persist_setting(&mut m, &live_arena, kid, val, &mut generation) && m.on_privacy() {
                                    load_grants(&mut window, &mut m, gui, &mut rows);
                                }
                            }
                            UiAction::StepSetting(kid, forward) => {
                                gui.save_undo(&m.values);
                                gui.active_profile = None;
                                if let Some(k) = sex_config::key(kid) {
                                    let next = model::step_value(k, m.values.value(kid), forward, false);
                                    if persist_setting(&mut m, &live_arena, kid, next, &mut generation) && m.on_privacy() {
                                        load_grants(&mut window, &mut m, gui, &mut rows);
                                    }
                                }
                            }
                            UiAction::ToggleSetBit(kid, bit) => {
                                let cur = if kid == id::STARTUP {
                                    m.values.effective_startup_mask()
                                } else {
                                    m.values.value(kid)
                                };
                                let next = cur ^ (1i32 << (bit as u32));
                                persist_setting(&mut m, &live_arena, kid, next, &mut generation);
                            }
                            UiAction::Slider(kid) => {
                                if let Some(t) = gui.track(kid) {
                                    gui.drag = Some(t);
                                    gui.drag_value = candy_gui::panes::slider_value(&t, p.x as i32);
                                }
                            }
                            UiAction::OpenMenu(kid) => {
                                gui.open_menu(kid, m.values.value(kid));
                            }
                            UiAction::CloseMenu
                            | UiAction::SetupPick(_)
                            | UiAction::SetupNext
                            | UiAction::SetupBack
                            | UiAction::SetupSkip
                            | UiAction::SetupFocus(_)
                            | UiAction::SetupGoto(_)
                            | UiAction::SetupFormatsStep(_)
                            | UiAction::SetupToggleHour24
                            | UiAction::SetupKeyTestFocus
                            | UiAction::SetupWifiFocusSsid
                            | UiAction::SetupWifiFocusPass
                            | UiAction::SetupWifiOfflineSkip
                            | UiAction::SetupToggleNtp
                            | UiAction::SetupZoneUseSuggested
                            | UiAction::SetupToggleEncryptHome
                            | UiAction::SetupSetScale(_)
                            | UiAction::SetupSetNightLight(_)
                            | UiAction::SetupStepRefreshRate(_)
                            | UiAction::SetupSetGpuMode(_)
                            | UiAction::SetupReboot => {}
                            UiAction::ResumeSetup => {
                                first_start(&mut window, Some(&live_arena));
                                load_account(gui);
                                refresh_home_state(&mut window, gui);
                                let _ = probe_nvgsp_status(&mut window, gui);
                                let (values, g2) = load();
                                m.values = values;
                                generation = g2;
                                let _ = live_arena.sync_from_config(&m.values);
                                gui.clear_for_window();
                            }
                            UiAction::ApplyProfile(idx) => {
                                let pairs = gui.apply_profile(idx, &m.values);
                                persist_setting_batch(&mut m, &live_arena, &pairs, &mut generation);
                                m.say("Noir profile applied live.");
                            }
                            UiAction::Undo => {
                                if let Some(pairs) = gui.take_undo() {
                                    persist_setting_batch(&mut m, &live_arena, &pairs, &mut generation);
                                    m.say("Reverted previous change.");
                                }
                            }
                            UiAction::ResetDefaults => {
                                let pairs = gui.reset_defaults(&m.values);
                                persist_setting_batch(&mut m, &live_arena, &pairs, &mut generation);
                                m.say("Reset to SexOS Noir Rose defaults.");
                            }
                            UiAction::SelectRow(idx) => {
                                m.row = idx;
                            }
                            UiAction::StepRow(idx, forward) => {
                                m.row = idx;
                                if let Change::Set(k, v) = m.step(forward, false) {
                                    persist_setting(&mut m, &live_arena, k, v, &mut generation);
                                    if m.on_privacy() { load_grants(&mut window, &mut m, gui, &mut rows); }
                                }
                            }
                            UiAction::SetGrant(idx, allow) => {
                                if idx < gui.grant_count {
                                    let row = rows[idx];
                                    change_grant(&mut window, &mut m, &row, allow);
                                    load_grants(&mut window, &mut m, gui, &mut rows);
                                }
                            }
                            UiAction::ToggleAppNet(idx) => {
                                let bin = gui.spotlight_perm_row(idx).map(|(b, _)| {
                                    let mut arr = [0u8; sex_pdx::app_permissions::MAX_NAME_LEN];
                                    let len = b.len().min(arr.len());
                                    arr[..len].copy_from_slice(&b.as_bytes()[..len]);
                                    (arr, len)
                                });
                                if let Some((arr, len)) = bin {
                                    if let Ok(name) = core::str::from_utf8(&arr[..len]) {
                                        let next = !gui.app_perms.effective_network(name);
                                        if gui.app_perms.set_net(name, next) {
                                            save_app_perms(
                                                &mut window,
                                                &mut m,
                                                gui,
                                                if next {
                                                    "Saved +net default for Spotlight launch (live immediately)."
                                                } else {
                                                    "Disabled +net for Spotlight launch (live immediately)."
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                            UiAction::ToggleAppCam(idx) => {
                                let bin = gui.spotlight_perm_row(idx).map(|(b, _)| {
                                    let mut arr = [0u8; sex_pdx::app_permissions::MAX_NAME_LEN];
                                    let len = b.len().min(arr.len());
                                    arr[..len].copy_from_slice(&b.as_bytes()[..len]);
                                    (arr, len)
                                });
                                if let Some((arr, len)) = bin {
                                    if let Ok(name) = core::str::from_utf8(&arr[..len]) {
                                        let next = !gui.app_perms.effective_cam(name);
                                        if gui.app_perms.set_cam(name, next) {
                                            save_app_perms(&mut window, &mut m, gui, if next { "Enabled Camera permission (+cam)." } else { "Denied Camera permission (cam=0)." });
                                        }
                                    }
                                }
                            }
                            UiAction::ToggleAppMic(idx) => {
                                let bin = gui.spotlight_perm_row(idx).map(|(b, _)| {
                                    let mut arr = [0u8; sex_pdx::app_permissions::MAX_NAME_LEN];
                                    let len = b.len().min(arr.len());
                                    arr[..len].copy_from_slice(&b.as_bytes()[..len]);
                                    (arr, len)
                                });
                                if let Some((arr, len)) = bin {
                                    if let Ok(name) = core::str::from_utf8(&arr[..len]) {
                                        let next = !gui.app_perms.effective_mic(name);
                                        if gui.app_perms.set_mic(name, next) {
                                            save_app_perms(&mut window, &mut m, gui, if next { "Enabled Microphone permission (+mic)." } else { "Denied Microphone permission (mic=0)." });
                                        }
                                    }
                                }
                            }
                            UiAction::ResetAppNet(idx) => {
                                let bin = gui.spotlight_perm_row(idx).map(|(b, _)| {
                                    let mut arr = [0u8; sex_pdx::app_permissions::MAX_NAME_LEN];
                                    let len = b.len().min(arr.len());
                                    arr[..len].copy_from_slice(&b.as_bytes()[..len]);
                                    (arr, len)
                                });
                                if let Some((arr, len)) = bin {
                                    if let Ok(name) = core::str::from_utf8(&arr[..len]) {
                                        let cleared = gui.app_perms.clear_net(name) | gui.app_perms.clear_cam(name) | gui.app_perms.clear_mic(name);
                                        if cleared {
                                            save_app_perms(
                                                &mut window,
                                                &mut m,
                                                gui,
                                                "Reset app to built-in Spotlight defaults.",
                                            );
                                        }
                                    }
                                }
                            }
                            UiAction::StartPassword => {
                                m.start_password();
                            }
                            UiAction::HomeEncryptStart => {
                                let b = gui.account.backup;
                                if let Err(msg) = security::can_opt_in_home_encryption(
                                    gui.account.home_state,
                                    b.is_some_and(|s| s.key),
                                    b.is_some_and(|s| s.confirmed),
                                    b.map_or(0, |s| s.sealed),
                                ) {
                                    gui.account.home_note = msg;
                                    gui.account.home_note_bad = true;
                                    m.say("Verified backup required before encrypting /home.");
                                } else {
                                    m.start_home_encrypt();
                                }
                            }
                            UiAction::HomeChangePasswordStart => {
                                m.start_home_change();
                            }
                            UiAction::FocusAccountName => {
                                if !gui.account.editing { gui.account.start_edit(); }
                            }
                            UiAction::SaveAccountName => save_account_name(&mut m, gui),
                            UiAction::WinkAddPhone => wink_open(gui, &mut m),
                            UiAction::WinkClose => wink_close(&mut window, gui),
                            UiAction::ResetCloseOverrides => {
                                persist_setting_batch(
                                    &mut m,
                                    &live_arena,
                                    &[(id::CLOSE_KEEP, 0), (id::CLOSE_QUIT, 0)],
                                    &mut generation,
                                );
                                m.say("Reset all remembered close behaviors.");
                            }
                            UiAction::ResetCloseOverride(bit) => {
                                if bit < 31 {
                                    let mask = !(1i32 << (bit as u32));
                                    let keep = m.values.value(id::CLOSE_KEEP) & mask;
                                    let quit = m.values.value(id::CLOSE_QUIT) & mask;
                                    persist_setting_batch(
                                        &mut m,
                                        &live_arena,
                                        &[(id::CLOSE_KEEP, keep), (id::CLOSE_QUIT, quit)],
                                        &mut generation,
                                    );
                                    m.say("Cleared remembered close behavior.");
                                }
                            }
                            UiAction::SetAvatarColour(c) => {
                                let p = sex_config::account::Picture { colour: c, lips: gui.account.picture.lips };
                                save_account_picture(&mut m, gui, p);
                            }
                            UiAction::SetAvatarLips(lips) => {
                                let p = sex_config::account::Picture { colour: gui.account.picture.colour, lips };
                                save_account_picture(&mut m, gui, p);
                            }
                            UiAction::BackupStart => backup_start(gui),
                            UiAction::BackupNow => backup_now(&mut window, gui),
                            UiAction::BackupShowPhrase => {
                                gui.account.phrase = settings::backup::phrase().ok();
                                if gui.account.phrase.is_none() { backup_note(gui, b"The phrase could not be read.", true); }
                            }
                            UiAction::BackupHidePhrase => {
                                if let Some(p) = gui.account.phrase.as_mut() { for w in p.iter_mut() { unsafe { core::ptr::write_volatile(w, 0) }; } }
                                gui.account.phrase = None;
                            }
                            UiAction::BackupConfirm => {
                                let ok = settings::backup::confirm().is_ok();
                                if let Some(p) = gui.account.phrase.as_mut() { for w in p.iter_mut() { unsafe { core::ptr::write_volatile(w, 0) }; } }
                                gui.account.phrase = None;
                                backup_note(gui, if ok { b"Phrase noted. Press Back Up Now to save your setup to Leeloo Passport." } else { b"Could not save that." }, !ok);
                                load_backup(gui);
                            }
                            UiAction::RestoreFocus => gui.account.restore_editing = true,
                            UiAction::RestoreRun => restore_run(&mut window, gui),
                            UiAction::KeychainFocus(field) => gui.keychain.focus = Some(field),
                            UiAction::KeychainKind => gui.keychain.kind = (gui.keychain.kind + 1) % candy_gui::KEY_KINDS.len(),
                            UiAction::KeychainAdd => keychain_add(gui),
                            UiAction::KeychainGenerate => keychain_generate(gui),
                            UiAction::KeychainGenMode => gui.keychain.gen_passphrase = !gui.keychain.gen_passphrase,
                            UiAction::KeychainEdit(row) => keychain_edit(gui, row),
                            UiAction::KeychainCancelEdit => gui.keychain.clear_form(),
                            UiAction::KeychainCopyTotp(row) => keychain_copy_totp(&mut window, gui, row),
                            UiAction::KeychainExportJson => keychain_export_vault(&mut window, gui, false),
                            UiAction::KeychainExportKdbx => keychain_export_vault(&mut window, gui, true),
                            UiAction::KeychainImportVault => keychain_import_vault(&mut window, gui),
                            UiAction::KeychainPrune(row) => keychain_prune(gui, row),
                            UiAction::CancelPassword => {
                                m.password_key(27);
                            }
                            UiAction::SelectInstallPart(idx) => {
                                if gui.install.select_part(idx) {
                                    m.say("Graft target selected.");
                                } else {
                                    m.say("That partition is protected and cannot be replaced.");
                                }
                            }
                            UiAction::InstallRefresh => {
                                refresh_install_parts(&mut window, gui, &mut m);
                            }
                            UiAction::InstallPlan => {
                                run_install_action(&mut window, gui, &mut m, false);
                            }
                            UiAction::InstallExecute => {
                                run_install_action(&mut window, gui, &mut m, true);
                            }
                            UiAction::FocusUpdatesField(field) => {
                                gui.updates.focused_field = Some(field);
                                m.say(match field {
                                    UpdatesField::FeedUrl => "Editing release feed URL (Enter to check, Esc to finish).",
                                    UpdatesField::DotfilesRepo => "Editing dotfiles repo (owner/repo). Enter saves.",
                                    UpdatesField::DotfilesBranch => "Editing dotfiles branch (default: main). Enter saves.",
                                    UpdatesField::DotfilesToken => "Editing GitHub token (masked). Enter saves.",
                                });
                            }
                            UiAction::CheckSystemUpdate => {
                                check_system_update(&mut window, gui, &mut m);
                            }
                            UiAction::InstallSystemUpdate => {
                                install_system_update(&mut window, gui, &mut m);
                            }
                            UiAction::RefreshUpdates => {
                                gui.updates.system_status_len = 0;
                                let _ = load_info(&mut window, &mut m, gui, "updates");
                                if gui.updates.system_status_len == 0 {
                                    gui.updates.set_system_status(b"A/B slot status refreshed from Files.");
                                }
                                m.say("Update status refreshed.");
                            }
                            UiAction::SaveDotfilesConfig => {
                                save_dotfiles_config(&mut window, gui, &mut m);
                            }
                            UiAction::SyncDotfiles => {
                                sync_dotfiles_now(&mut window, gui, &mut m);
                            }
                            UiAction::ToggleDotfilesAutoSync => {
                                gui.updates.config.auto_sync = !gui.updates.config.auto_sync;
                                sex_pdx::serial_record!("[settings.dotfiles.autosync] enabled={}", gui.updates.config.auto_sync as u8);
                                let _ = save_dotfiles_config(&mut window, gui, &mut m);
                            }
                            UiAction::WifiScan => {
                                let _ = wifi_rpc(sex_pdx::wifi_status::SCAN, 0, 0);
                                refresh_wifi_live(gui);
                                m.say("Wi-Fi scan requested.");
                            }
                            UiAction::WifiRefresh => {
                                load_wifi_conf(&mut window, gui);
                                refresh_wifi_live(gui);
                                m.say("Wi-Fi status and /data/wifi.conf refreshed.");
                            }
                            UiAction::WifiConnectKnown(idx) => {
                                if idx < gui.wifi.known_count {
                                    let entry = gui.wifi.known[idx];
                                    gui.wifi.upsert_known(entry.ssid_bytes(), entry.pass_bytes());
                                    let _ = save_wifi_conf(&mut window, gui, &mut m);
                                    wifi_join_ssid(gui, entry.ssid_bytes(), entry.pass_bytes(), &mut m);
                                }
                            }
                            UiAction::WifiForgetKnown(idx) => {
                                if gui.wifi.forget_known(idx) && save_wifi_conf(&mut window, gui, &mut m) {
                                    m.say("Removed network from /data/wifi.conf.");
                                }
                            }
                            UiAction::WifiSelectScan(idx) => {
                                if gui.wifi.select_scanned(idx) {
                                    m.say("Selected network - enter passphrase if needed, then click Save & Join.");
                                }
                            }
                            UiAction::WifiFocusSsid => {
                                gui.wifi.focus = candy_gui::WifiFieldFocus::Ssid;
                                m.say("Type Wi-Fi SSID (Tab for passphrase, Enter to join).");
                            }
                            UiAction::WifiFocusPass => {
                                gui.wifi.focus = candy_gui::WifiFieldFocus::Password;
                                m.say("Type Wi-Fi passphrase (Enter to Save & Join).");
                            }
                            UiAction::WifiJoinSubmit => {
                                submit_wifi_join(&mut window, gui, &mut m);
                            }
                            UiAction::KeyholderTargetCycle => {
                                gui.security.grant_target_idx = (gui.security.grant_target_idx + 1) % security::GRANT_TARGETS.len();
                            }
                            UiAction::KeyholderRightCycle => {
                                gui.security.grant_right_idx = (gui.security.grant_right_idx + 1) % security::GRANT_RIGHTS.len();
                            }
                            UiAction::KeyholderDurationCycle => {
                                gui.security.grant_dur_idx = (gui.security.grant_dur_idx + 1) % security::GRANT_DURATIONS.len();
                            }
                            UiAction::KeyholderPassFocus => {
                                gui.security.pass_focused = true;
                                m.say("Type lock password and click Verify Keyholder.");
                            }
                            UiAction::KeyholderPassVerify => {
                                verify_keyholder_password(&mut window, &mut m, gui);
                            }
                            UiAction::KeyholderGrantIssue => {
                                if !caller_is_keyholder(gui) {
                                    gui.security.note = b"Verify lock password or unlock /home to authorize Keyholder.";
                                    gui.security.note_bad = true;
                                    m.say("Keyholder authentication required.");
                                } else {
                                    let (a0, a1, a2) = gui.security.selected_grant_args();
                                    if send_collar_pdx(sex_collar::OP_KEYHOLDER_GRANT, a0, a1, a2).is_some() {
                                        load_security(&mut window, &mut m, gui);
                                        gui.security.note = b"Issued timed Keyholder elevation grant over PDX.";
                                        gui.security.note_bad = false;
                                        m.say("Issued timed Keyholder elevation grant.");
                                    } else {
                                        gui.security.note = b"Collar refused timed grant.";
                                        gui.security.note_bad = true;
                                        m.say("Keyholder elevation grant refused.");
                                    }
                                }
                            }
                            UiAction::KeyholderGrantExtend(id) => {
                                if !caller_is_keyholder(gui) {
                                    gui.security.note = b"Verify lock password or unlock /home to authorize Keyholder.";
                                    gui.security.note_bad = true;
                                    m.say("Keyholder authentication required.");
                                } else if send_collar_pdx(sex_collar::OP_KEYHOLDER_EXTEND, id, 300, 0).is_some() {
                                    load_security(&mut window, &mut m, gui);
                                    gui.security.note = b"Extended Keyholder timed grant (+5m).";
                                    gui.security.note_bad = false;
                                    m.say("Extended Keyholder grant (+5m).");
                                } else {
                                    gui.security.note = b"Could not extend Keyholder grant.";
                                    gui.security.note_bad = true;
                                    m.say("Could not extend Keyholder grant.");
                                }
                            }
                            UiAction::KeyholderGrantRevoke(id) => {
                                if !caller_is_keyholder(gui) {
                                    gui.security.note = b"Verify lock password or unlock /home to authorize Keyholder.";
                                    gui.security.note_bad = true;
                                    m.say("Keyholder authentication required.");
                                } else if send_collar_pdx(sex_collar::OP_KEYHOLDER_REVOKE, 0, id, 0).is_some() {
                                    load_security(&mut window, &mut m, gui);
                                    gui.security.note = b"Revoked Keyholder timed grant.";
                                    gui.security.note_bad = false;
                                    m.say("Revoked Keyholder timed grant.");
                                } else {
                                    gui.security.note = b"Could not revoke Keyholder grant.";
                                    gui.security.note_bad = true;
                                    m.say("Could not revoke Keyholder grant.");
                                }
                            }
                            UiAction::ChokeAppCycle => {
                                gui.security.fw_app_idx = (gui.security.fw_app_idx + 1) % security::CHOKE_APPS.len();
                            }
                            UiAction::ChokeActionToggle => {
                                gui.security.fw_allow = !gui.security.fw_allow;
                            }
                            UiAction::ChokeDirToggle => {
                                gui.security.fw_dir_out = !gui.security.fw_dir_out;
                            }
                            UiAction::ChokeTargetCycle => {
                                gui.security.fw_target_idx = (gui.security.fw_target_idx + 1) % security::CHOKE_TARGETS.len();
                            }
                            UiAction::ChokeAddRule => {
                                if gui.security.add_firewall_rule() {
                                    save_choke_rules(&mut window, &mut m, gui, "Saved Choke firewall rule.");
                                } else {
                                    m.say("Could not add Choke firewall rule.");
                                }
                            }
                            UiAction::ChokeResetDefaults => {
                                gui.security.reset_firewall_defaults();
                                save_choke_rules(&mut window, &mut m, gui, "Restored default Choke firewall rules.");
                            }
                            UiAction::ChokeToggleRule(idx) => {
                                if gui.security.toggle_firewall_rule(idx) {
                                    save_choke_rules(&mut window, &mut m, gui, "Updated Choke firewall rule.");
                                } else {
                                    m.say("Protected recovery rule cannot be blocked.");
                                }
                            }
                            UiAction::ChokeRemoveRule(idx) => {
                                if gui.security.remove_firewall_rule(idx) {
                                    save_choke_rules(&mut window, &mut m, gui, "Removed Choke firewall rule.");
                                } else {
                                    m.say("Protected recovery rule cannot be removed.");
                                }
                            }
                        }
                        if m.page != old_page && m.on_privacy() { load_grants(&mut window, &mut m, gui, &mut rows); }
                        if m.page != old_page { hashing = m.info_page().is_some_and(|info| load_info(&mut window, &mut m, gui, info)); }
                        show(&mut window, &m, gui);
                        continue;
                    }
                    _ => continue,
                }
            }
            Event::Key(key) => {
                sex_pdx::serial_record!("[settings.key] code={} page={} row={}", key.code, m.page, m.row);
                if gui.view == SidebarView::Privacy && gui.security.pass_focused {
                    match key.code {
                        ESC => gui.security.wipe_pass(),
                        BACKSPACE => gui.security.backspace_pass(),
                        ENTER => verify_keyholder_password(&mut window, &mut m, gui),
                        _ => {
                            if let Some(c) = sex_app::typed(key) {
                                gui.security.type_pass_char(c);
                            }
                        }
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                if gui.view == SidebarView::Wifi && gui.wifi.focus != candy_gui::WifiFieldFocus::None {
                    match key.code {
                        ESC => gui.wifi.focus = candy_gui::WifiFieldFocus::None,
                        TAB => {
                            gui.wifi.focus = match gui.wifi.focus {
                                candy_gui::WifiFieldFocus::Ssid => candy_gui::WifiFieldFocus::Password,
                                _ => candy_gui::WifiFieldFocus::Ssid,
                            };
                        }
                        BACKSPACE => { gui.wifi.backspace(); }
                        ENTER => {
                            if gui.wifi.focus == candy_gui::WifiFieldFocus::Ssid && gui.wifi.form_pass_len == 0 {
                                gui.wifi.focus = candy_gui::WifiFieldFocus::Password;
                            } else {
                                submit_wifi_join(&mut window, gui, &mut m);
                            }
                        }
                        _ => {
                            if let Some(c) = sex_app::typed(key) {
                                gui.wifi.type_char(c);
                            }
                        }
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                // Typing in the Keychain card's form.
                if let Some(field) = gui.keychain.focus {
                    match key.code {
                        ESC => gui.keychain.focus = None,
                        TAB => gui.keychain.focus = Some(field.next()),
                        BACKSPACE => gui.keychain.backspace(),
                        // API keys are usually pasted: the first line of the clipboard.
                        KEY_V if key.control => if let Ok(clip) = sex_app::clipboard::paste(&mut window) {
                            for b in clip.bytes().take_while(|b| *b != b'\n' && *b != b'\r') { gui.keychain.type_char(b); }
                        },
                        ENTER => { if gui.keychain.ready() { keychain_add(gui); } else { gui.keychain.focus = Some(field.next()); } }
                        _ => if let Some(c) = sex_app::typed(key) { gui.keychain.type_char(c); },
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                // Typing the recovery phrase to restore.
                if gui.account.restore_editing {
                    match key.code {
                        ESC => gui.account.restore_editing = false,
                        BACKSPACE => gui.account.restore_backspace(),
                        ENTER => { if candy_gui::restore_words(gui.account.restore_bytes()).1 == 24 { restore_run(&mut window, gui); } }
                        _ => if let Some(c) = sex_app::typed(key) { gui.account.restore_char(c); },
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                // Typing the account name.
                if gui.account.editing {
                    match key.code {
                        ESC => { gui.account.editing = false; m.say("Name not changed."); }
                        BACKSPACE => gui.account.backspace(),
                        ENTER => save_account_name(&mut m, gui),
                        _ => if let Some(c) = sex_app::typed(key) { gui.account.type_char(c); },
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                // When an editable Updates / Dotfiles text input is focused, route typing directly to it.
                if let Some(field) = gui.updates.focused_field {
                    match key.code {
                        ESC => {
                            gui.updates.focused_field = None;
                            m.say("Stopped editing field.");
                        }
                        TAB => {
                            gui.updates.next_field();
                        }
                        BACKSPACE => {
                            gui.updates.backspace();
                        }
                        ENTER => {
                            gui.updates.focused_field = None;
                            if field == UpdatesField::FeedUrl {
                                check_system_update(&mut window, gui, &mut m);
                            } else {
                                save_dotfiles_config(&mut window, gui, &mut m);
                            }
                        }
                        _ => {
                            if let Some(c) = sex_app::typed(key) {
                                gui.updates.type_char(c);
                            }
                        }
                    }
                    show(&mut window, &m, gui);
                    continue;
                }
                // Ctrl+P: the Shell keeps F-keys and Tab for itself, so Settings uses keys a
                // program receives.
                let page = m.page;
                let program_row = m.extra_row().filter(|_| !m.entering());
                let change = if let (Some(i), Some(nav)) = (program_row, sex_app::nav(key).filter(|n| matches!(n, Nav::Left | Nav::Right)).or((key.code == ENTER).then_some(Nav::Right))) {
                    let row = rows[i];
                    change_grant(&mut window, &mut m, &row, matches!(nav, Nav::Right));
                    load_grants(&mut window, &mut m, gui, &mut rows);
                    Change::None
                } else if m.entering() {
                    let c = match key.code { ENTER => 13, ESC => 27, BACKSPACE => 8, _ => sex_app::typed(key).unwrap_or(0) };
                    m.password_key(c)
                } else if key.control && key.code == KEY_P {
                    m.start_password();
                    Change::None
                } else if key.control && key.code == KEY_A {
                    if m.query_len > 0 {
                        gui.search_focused = true;
                        gui.search_selected = true;
                    }
                    Change::None
                } else if key.control && key.code == KEY_V {
                    if let Ok(clip) = sex_app::clipboard::paste(&mut window) {
                        if gui.search_selected {
                            m.clear_search();
                            gui.search_selected = false;
                        }
                        gui.search_focused = true;
                        for b in clip.bytes() {
                            if b == b'\n' || b == b'\r' { break; }
                            m.type_char(b);
                        }
                        m.say("Pasted.");
                    }
                    Change::None
                } else { match (sex_app::nav(key), key.code) {
                    (Some(Nav::Up), _) => { m.move_row(false); Change::None }
                    (Some(Nav::Down), _) => { m.move_row(true); Change::None }
                    (Some(Nav::Left), _) => m.step(false, key.shift),
                    (Some(Nav::Right), _) | (_, ENTER) => m.step(true, key.shift),
                    (_, TAB) | (_, PAGE_DOWN) => { m.next_page(!(key.shift && key.code == TAB)); Change::None }
                    (_, PAGE_UP) => { m.next_page(false); Change::None }
                    (_, ESC) => { m.clear_search(); gui.search_focused = false; gui.search_selected = false; Change::None }
                    (_, BACKSPACE) => {
                        if gui.search_selected {
                            m.clear_search();
                            gui.search_selected = false;
                        } else {
                            m.backspace();
                        }
                        Change::None
                    }
                    _ => {
                        if let Some(c) = sex_app::typed(key) {
                            if gui.search_selected {
                                m.clear_search();
                                gui.search_selected = false;
                            }
                            m.type_char(c);
                        }
                        Change::None
                    }
                } };
                if m.page != page {
                    let (pages, _) = model::pages();
                    gui.view = SidebarView::from_section(pages[m.page], m.page);
                    gui.scroll_y = 0;
                }
                if m.page != page && m.on_privacy() { load_grants(&mut window, &mut m, gui, &mut rows); }
                if m.page != page { hashing = m.info_page().is_some_and(|info| load_info(&mut window, &mut m, gui, info)); }
                match change {
                    Change::Password(mut typed, n) => {
                        let result = settings::password(sex_config::secret::SET, &typed[..n]);
                        for b in typed.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
                        sex_pdx::serial_record!("[settings.password] status={}", match result { Ok(s) => s, Err(e) => e });
                        m.say(match result { Ok(sex_config::secret::OK) => "Lock password set.", Ok(_) | Err(_) => "The password could not be saved." });
                        gui.account.password_set = settings::password_set().unwrap_or(gui.account.password_set);
                    }
                    Change::HomeEncrypt(mut typed, n) => {
                        let mib = gui.account.home_mib.max(16);
                        let res = sex_app::files::home_setup(&mut window, mib, &typed[..n]);
                        for b in typed.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
                        sex_pdx::serial_record!("[settings.home.setup] mib={} status={}", mib, match res { Ok(()) => 0, Err(e) => e });
                        refresh_home_state(&mut window, gui);
                        match res {
                            Ok(()) => {
                                gui.account.home_note = b"Encrypted /home created (Keyholder/Trousseau recovery escrow active).";
                                gui.account.home_note_bad = false;
                                m.say("Encrypted /home created and unlocked.");
                            }
                            Err(_) => {
                                gui.account.home_note = b"Could not encrypt /home (need 8+ chars and free space).";
                                gui.account.home_note_bad = true;
                                m.say("Could not encrypt /home.");
                            }
                        }
                    }
                    Change::HomeChange { mut old, old_len, mut new, new_len } => {
                        let res = sex_app::files::home_change(&mut window, &old[..old_len], &new[..new_len]);
                        for b in old.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
                        for b in new.iter_mut() { unsafe { core::ptr::write_volatile(b, 0) }; }
                        sex_pdx::serial_record!("[settings.home.change] status={}", match res { Ok(()) => 0, Err(e) => e });
                        refresh_home_state(&mut window, gui);
                        match res {
                            Ok(()) => {
                                gui.account.home_note = b"Encrypted /home passphrase updated.";
                                gui.account.home_note_bad = false;
                                m.say("Encrypted /home passphrase changed.");
                            }
                            Err(_) => {
                                gui.account.home_note = b"Could not change /home passphrase (check old passphrase).";
                                gui.account.home_note_bad = true;
                                m.say("Could not change /home passphrase.");
                            }
                        }
                    }
                    Change::Set(key_id, value) => {
                        if persist_setting(&mut m, &live_arena, key_id, value, &mut generation) && m.on_privacy() {
                            load_grants(&mut window, &mut m, gui, &mut rows);
                        }
                    }
                    Change::None => {}
                }
                show(&mut window, &m, gui);
            }
            _ => continue,
        }
    }
}
