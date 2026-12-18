// SPDX-License-Identifier: GPL-3.0-only
//! The 8-step First-Run Setup Assistant (OOBE): Tatami's centered setup flow while
//! `setup.done` is off (and `setup.later` is off).
//!
//! Steps:
//! 1. Welcome & Mode (detects Live Media vs Installed Disk)
//! 2. Language, Formats & Clock (`LANGUAGE`, `FORMATS`, `HOUR24`)
//! 3. Keyboard Layout (+ interactive keyboard test box)
//! 4. Wi-Fi Onboarding (scan, WPA2/WPA3, captive portal notice, offline skip)
//! 5. Timezone (searchable list + suggested/NTP toggle)
//! 6. Account, Password, `/home` Encryption (`home_lock`) & Leeloo Wink
//! 7. Display & Graphics (Scale, Night Light, Refresh Rate, GPU Mode + `NVGSP.PAK` check)
//! 8. Disk Install / Graft (when on live media; graceful summary when installed) & Finish
//!
//! Host-tested with the model (`scripts/settings_host_gate.sh`).
use sex_config::{id, FORMATS, GPU_MODES, LAYOUTS, REFRESH_RATES, ZONES};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Welcome,
    Language,
    Layout,
    Wifi,
    Zone,
    Account,
    Display,
    Install,
    Done,
}

/// The 8 steps in order, with their catalogue message IDs (`sex_l10n`).
pub const STEPS: [(Step, &str); 8] = [
    (Step::Welcome, "setup-step-welcome"),
    (Step::Language, "setup-step-language"),
    (Step::Layout, "setup-step-keyboard"),
    (Step::Wifi, "setup-step-wifi"),
    (Step::Zone, "setup-step-zone"),
    (Step::Account, "setup-step-account"),
    (Step::Display, "setup-step-display"),
    (Step::Install, "setup-step-install"),
];

/// English fallback labels for the 8-step rail when a catalogue lacks new keys.
pub const fn step_fallback(step: Step) -> &'static str {
    match step {
        Step::Welcome => "Welcome",
        Step::Language => "Language & Clock",
        Step::Layout => "Keyboard",
        Step::Wifi => "Wi-Fi",
        Step::Zone => "Time Zone",
        Step::Account => "Account",
        Step::Display => "Display & GPU",
        Step::Install => "Install & Finish",
        Step::Done => "Done",
    }
}

/// Idle choices: (catalogue id of the label, dim, lock, off) in minutes.
pub const IDLE: [(&str, i32, i32, i32); 3] = [
    ("setup-idle-short", 5, 10, 15),
    ("setup-idle-long", 10, 15, 30),
    ("setup-idle-never", 0, 0, 0),
];

/// Minimum passphrase length for `sex_pdx::home_lock::SETUP` / `CHANGE`.
pub const HOME_PASSWORD_MIN: usize = 8;
/// Default encrypted `/home` container size in MiB when free disk space is unknown.
pub const DEFAULT_HOME_MIB: u64 = 256;

/// Whether the running system booted from Live ISO/USB media or an installed A/B slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootMode {
    Unknown,
    LiveMedia,
    InstalledDisk,
}

impl BootMode {
    pub const fn is_live(self) -> bool {
        matches!(self, Self::LiveMedia)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::LiveMedia => "Live Media (USB / ISO)",
            Self::InstalledDisk => "Installed Disk (A/B System)",
            Self::Unknown => "SexOS Desktop",
        }
    }
}

/// Presence of the NVIDIA GSP firmware pack (`NVGSP.PAK`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvgspStatus {
    Unknown,
    OnEsp,
    InStoreOnly,
    Missing,
}

impl NvgspStatus {
    pub const fn badge(self) -> &'static str {
        match self {
            Self::OnEsp => "NVGSP.PAK READY",
            Self::InStoreOnly => "NVGSP.PAK IN STORE",
            Self::Missing => "NVGSP.PAK MISSING",
            Self::Unknown => "FIRMWARE UNCHECKED",
        }
    }

    pub const fn guidance(self) -> &'static str {
        match self {
            Self::OnEsp => "NVGSP.PAK is present on boot/ESP. Select 'SexOS with NVIDIA GPU' in the boot menu to use RTX 3070.",
            Self::InStoreOnly => "/NVGSP.PAK is in the store. Run 'firmware nvidia' then 'boot once nvidia' in Spindle.",
            Self::Missing => "Missing NVGSP.PAK: in Spindle run 'fetch <url>/NVGSP.PAK /NVGSP.PAK', 'firmware nvidia', then 'boot once nvidia'.",
            Self::Unknown => "NVIDIA RTX 3070 mode requires /EFI/SEXOS/NVGSP.PAK (run 'firmware nvidia' in Spindle after install).",
        }
    }
}

/// The language marked "Suggested" before one is picked (nothing is picked for the
/// person): English, the language every translation falls back to.
pub const SUGGESTED_LANGUAGE: usize = 0;

/// The zone the list starts on, marked "Suggested" (it is not saved unless the
/// person continues with it).
pub const SUGGESTED_ZONE: &str = "America/Chicago";
pub fn suggested_zone() -> usize { zone_index(SUGGESTED_ZONE).unwrap_or(0) }
fn zone_index(zone: &str) -> Option<usize> { ZONES.iter().position(|z| *z == zone) }

/// Which box the keys go to on the Account step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field { Name, Password, Confirm }

/// Which box the keys go to on the Wi-Fi step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiField { None, Ssid, Password }

/// The longest account name (`sex_config::account::NAME_MAX`).
pub const NAME_MAX: usize = sex_config::account::NAME_MAX;

/// How an account step is signed in: a password here, or (also) the phone's passkey
/// through Leeloo Multipass's Wink, added with "Add Phone..." on the account step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignIn { Local, Multipass }

/// What on the current step still needs the person (drawn highlighted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs {
    Nothing,
    Language,
    Zone,
    WifiPassShort,
    PasswordRequired,
    PasswordTooShort,
    Confirm,
    Mismatch,
    HomeEncryptFailed,
}

pub struct Setup {
    pub step: Step,
    /// Detected boot mode (live media vs installed A/B disk).
    pub boot_mode: BootMode,
    /// Running system slot ("a", "b", "none", or empty if unknown).
    pub boot_slot: [u8; 8],
    pub boot_slot_len: usize,
    /// The language picked (index into `sex_config::LANGUAGES`), `None` until picked.
    pub language: Option<usize>,
    /// The language marked "Suggested" and spoken until one is picked.
    pub suggested: usize,
    /// Date/time/number format conventions (`sex_config::FORMATS` index; 0 = Same as language).
    pub formats: usize,
    /// 24-hour clock toggle (`time.hour24`).
    pub hour24: bool,
    /// Keyboard layout (`sex_config::LAYOUTS` index).
    pub layout: usize,
    /// Interactive keyboard test input box text (`Step::Layout`).
    pub key_test: [u8; 48],
    pub key_test_len: usize,
    pub key_test_focused: bool,
    /// Wi-Fi onboarding fields (`Step::Wifi`).
    pub wifi_ssid: [u8; 32],
    pub wifi_ssid_len: usize,
    pub wifi_pass: [u8; 63],
    pub wifi_pass_len: usize,
    pub wifi_focus: WifiField,
    pub wifi_security: u8,
    pub wifi_captive_portal: bool,
    pub wifi_skipped_offline: bool,
    /// Timezone (`sex_config::ZONES` index) and filter.
    pub zone: usize,
    pub zone_touched: bool,
    pub ntp_auto: bool,
    pub filter: [u8; 24],
    pub filter_len: usize,
    /// Account step fields (`Step::Account`).
    pub field: Field,
    pub name: [u8; NAME_MAX],
    pub name_len: usize,
    pub password: [u8; 64],
    pub password_len: usize,
    pub confirm: [u8; 64],
    pub confirm_len: usize,
    pub sign_in: SignIn,
    pub encrypt_home: bool,
    pub home_mib: u64,
    pub home_state: u32,
    pub has_encrypted_home: bool,
    /// Display & GPU step (`Step::Display`).
    pub display_scale: i32,
    pub night_light: i32,
    pub refresh_rate: usize,
    pub gpu_mode: usize,
    pub nvgsp: NvgspStatus,
    /// Disk Install / Graft completion state (`Step::Install`).
    pub install_done: bool,
    /// Set when Continue was refused, so the missing part glows.
    pub problem: Needs,
    /// Steps already answered (rail check marks), by `STEPS` index.
    pub done: [bool; 8],
    /// A password was set during this setup.
    pub has_password: bool,
    /// True when an account, lock password, passkey, or encrypted `/home` already exists on disk;
    /// skips login & home-lock setup steps completely and never overwrites them.
    pub existing_account: bool,
}

/// What finishing a step asks Settings to do.
pub enum Out {
    /// The step did not move (something still needs input, or focus moved).
    Stay,
    Nothing,
    Values([(u16, i32); 6]),
    /// The Account step: account name, lock password, and optional `/home` encryption.
    Account {
        name: [u8; NAME_MAX],
        name_len: usize,
        password: [u8; 64],
        password_len: usize,
        encrypt_home: bool,
        home_mib: u64,
    },
}

fn zone_matches(zone: &str, filter: &[u8]) -> bool {
    filter.is_empty() || zone.as_bytes().windows(filter.len()).any(|w| w.eq_ignore_ascii_case(filter))
}

fn wipe(b: &mut [u8], n: &mut usize) {
    for x in b.iter_mut() { unsafe { core::ptr::write_volatile(x, 0) }; }
    *n = 0;
}

fn facts_field<'a>(data: &'a [u8], key: &str) -> Option<&'a [u8]> {
    data.split(|b| *b == b'\n')
        .filter_map(|l| l.strip_prefix(key.as_bytes())?.strip_prefix(b"="))
        .next()
}

impl Setup {
    pub fn new() -> Self {
        Setup {
            step: Step::Welcome,
            boot_mode: BootMode::Unknown,
            boot_slot: [0; 8],
            boot_slot_len: 0,
            language: None,
            suggested: SUGGESTED_LANGUAGE,
            formats: 0,
            hour24: true,
            layout: 0,
            key_test: [0; 48],
            key_test_len: 0,
            key_test_focused: false,
            wifi_ssid: [0; 32],
            wifi_ssid_len: 0,
            wifi_pass: [0; 63],
            wifi_pass_len: 0,
            wifi_focus: WifiField::None,
            wifi_security: 0,
            wifi_captive_portal: false,
            wifi_skipped_offline: false,
            zone: suggested_zone(),
            zone_touched: false,
            ntp_auto: true,
            filter: [0; 24],
            filter_len: 0,
            field: Field::Name,
            name: [0; NAME_MAX],
            name_len: 0,
            password: [0; 64],
            password_len: 0,
            confirm: [0; 64],
            confirm_len: 0,
            sign_in: SignIn::Local,
            encrypt_home: false,
            home_mib: DEFAULT_HOME_MIB,
            home_state: 0,
            has_encrypted_home: false,
            display_scale: 0,
            night_light: 0,
            refresh_rate: 0,
            gpu_mode: 0,
            nvgsp: NvgspStatus::Unknown,
            install_done: false,
            problem: Needs::Nothing,
            done: [false; 8],
            has_password: false,
            existing_account: false,
        }
    }

    /// Records whether an account, lock password, phone passkey, or encrypted `/home`
    /// already exists on disk. When true, login and home-lock setup are skipped completely.
    pub fn mark_existing_account(
        &mut self,
        has_account: bool,
        has_password: bool,
        has_phone: bool,
        home_state: u32,
    ) {
        self.has_password = has_password;
        self.home_state = home_state;
        self.has_encrypted_home = home_state != 0;
        if home_state != 0 {
            self.encrypt_home = true;
        }
        self.existing_account = has_account || has_password || has_phone || home_state != 0;
        if self.existing_account {
            self.done[5] = true;
            wipe(&mut self.password, &mut self.password_len);
            wipe(&mut self.confirm, &mut self.confirm_len);
            if self.step == Step::Account {
                self.step = Step::Display;
            }
        }
    }

    /// The language the assistant speaks: the one picked, else the suggestion.
    pub fn speaks(&self) -> usize { self.language.unwrap_or(self.suggested) }

    /// A setup that suggests the language now in effect (`locale.language`).
    pub fn suggesting(language: i32) -> Self {
        let mut s = Self::new();
        if (language as usize) < sex_config::LANGUAGES.len() && language >= 0 {
            s.suggested = language as usize;
        }
        s
    }

    /// Updates `boot_mode` and `nvgsp` from `sex_pdx::facts::UPDATES` / `ABOUT` lines.
    pub fn set_boot_mode_from_facts(&mut self, facts_data: &[u8]) {
        if let Some(slot) = facts_field(facts_data, "slot") {
            let n = slot.len().min(self.boot_slot.len());
            self.boot_slot[..n].copy_from_slice(&slot[..n]);
            self.boot_slot_len = n;
            self.boot_mode = if slot == b"none" {
                BootMode::LiveMedia
            } else {
                BootMode::InstalledDisk
            };
        }
        if let Some(nv) = facts_field(facts_data, "nvgsp") {
            if nv == b"1" {
                self.nvgsp = NvgspStatus::OnEsp;
            } else if nv == b"0" && self.nvgsp == NvgspStatus::Unknown {
                self.nvgsp = NvgspStatus::Missing;
            }
        }
    }

    /// Updates `home_mib` safely from `sex_pdx::facts::STORAGE` free 4 KiB blocks.
    pub fn set_home_mib_from_free_blocks(&mut self, free_4k_blocks: u64) {
        let free_mib = free_4k_blocks / 256;
        if free_mib >= 128 {
            self.home_mib = (free_mib / 4).clamp(64, 4096);
        }
    }

    /// Parses `filesystem=sexfs TOTAL FREE` and `home=none|locked|unlocked` from `STORAGE` facts.
    pub fn apply_storage_facts(&mut self, data: &[u8]) {
        if let Some(fs_line) = facts_field(data, "filesystem") {
            let mut parts = fs_line.split(|&b| b == b' ').filter(|p| !p.is_empty());
            let _kind = parts.next();
            let _total = parts.next();
            if let Some(free_b) = parts.next() {
                if let Ok(free_s) = core::str::from_utf8(free_b) {
                    if let Ok(blocks) = free_s.parse::<u64>() {
                        self.set_home_mib_from_free_blocks(blocks);
                    }
                }
            }
        }
        if let Some(home) = facts_field(data, "home") {
            self.home_state = match home {
                b"locked" => 1,
                b"unlocked" => 2,
                _ => 0,
            };
            if self.home_state != 0 {
                self.has_encrypted_home = true;
            }
        }
    }

    /// 1-based step progress `(current, total)` for the progress bar.
    pub fn progress(&self) -> (usize, usize) {
        let idx = self.index();
        if self.existing_account {
            let adj = if idx > 5 { idx.saturating_sub(1) } else { idx };
            let total = STEPS.len() - 1;
            ((adj + 1).min(total), total)
        } else {
            ((idx + 1).min(STEPS.len()), STEPS.len())
        }
    }

    /// The time zone marked "Suggested": the picked language's usual one.
    pub fn suggested_zone(&self) -> usize {
        self.language
            .and_then(|i| sex_l10n::LANGUAGES.get(i))
            .and_then(|l| zone_index(l.zone))
            .unwrap_or_else(suggested_zone)
    }

    /// The keyboard layouts marked "Suggested" (in `LAYOUTS`): the picked language's.
    pub fn suggests_layout(&self, layout: usize) -> bool {
        let Some(l) = self.language.and_then(|i| sex_l10n::LANGUAGES.get(i)) else { return false };
        LAYOUTS.get(layout).is_some_and(|name| l.keyboards.contains(name))
    }

    pub fn index(&self) -> usize {
        STEPS.iter().position(|(s, _)| *s == self.step).unwrap_or(STEPS.len())
    }

    /// Zone indexes the filter lets through.
    pub fn zones(&self) -> impl Iterator<Item = usize> + '_ {
        (0..ZONES.len()).filter(move |i| zone_matches(ZONES[*i], &self.filter[..self.filter_len]))
    }

    fn fix_zone(&mut self) {
        let first = self.zones().next();
        if !self.zones().any(|z| z == self.zone) {
            if let Some(z) = first {
                self.zone = z;
            }
        }
    }

    /// What the current step still needs before Continue (the highlighted part).
    pub fn needs(&self) -> Needs {
        match self.step {
            Step::Language if self.language.is_none() => Needs::Language,
            Step::Wifi if self.wifi_pass_len > 0 && self.wifi_pass_len < HOME_PASSWORD_MIN => Needs::WifiPassShort,
            Step::Zone if self.zones().next().is_none() => Needs::Zone,
            Step::Account if self.existing_account => Needs::Nothing,
            Step::Account if self.encrypt_home && self.home_state == 0 && self.password_len == 0 => {
                Needs::PasswordRequired
            }
            Step::Account if self.encrypt_home && self.home_state == 0 && self.password_len < HOME_PASSWORD_MIN => {
                Needs::PasswordTooShort
            }
            Step::Account if self.password_len > 0 && self.confirm_len == 0 => Needs::Confirm,
            Step::Account if self.password_len > 0 && self.password[..self.password_len] != self.confirm[..self.confirm_len] => {
                Needs::Mismatch
            }
            _ => Needs::Nothing,
        }
    }

    pub fn cycle_formats(&mut self, forward: bool) {
        let n = FORMATS.len();
        if n == 0 { return; }
        self.formats = if forward {
            (self.formats + 1) % n
        } else {
            (self.formats + n - 1) % n
        };
    }

    pub fn set_formats(&mut self, idx: usize) {
        if idx < FORMATS.len() {
            self.formats = idx;
        }
    }

    pub fn toggle_hour24(&mut self) {
        self.hour24 = !self.hour24;
    }

    pub fn focus_key_test(&mut self, focused: bool) {
        if self.step == Step::Layout {
            self.key_test_focused = focused;
        }
    }

    pub fn key_test_bytes(&self) -> &[u8] {
        &self.key_test[..self.key_test_len]
    }

    pub fn set_wifi_network(&mut self, ssid: &[u8], security: u8) {
        let n = ssid.len().min(self.wifi_ssid.len());
        self.wifi_ssid[..n].copy_from_slice(&ssid[..n]);
        self.wifi_ssid_len = n;
        self.wifi_security = security;
        self.wifi_captive_portal = security == 0 && n > 0;
        self.wifi_focus = if security == 0 { WifiField::None } else { WifiField::Password };
        self.problem = Needs::Nothing;
    }

    pub fn wifi_ssid_bytes(&self) -> &[u8] {
        &self.wifi_ssid[..self.wifi_ssid_len]
    }

    pub fn wifi_pass_bytes(&self) -> &[u8] {
        &self.wifi_pass[..self.wifi_pass_len]
    }

    pub fn focus_wifi(&mut self, field: WifiField) {
        if self.step == Step::Wifi {
            self.wifi_focus = field;
        }
    }

    pub fn skip_wifi(&mut self) -> Out {
        if self.step != Step::Wifi {
            return Out::Stay;
        }
        self.wifi_skipped_offline = true;
        self.wifi_focus = WifiField::None;
        wipe(&mut self.wifi_pass, &mut self.wifi_pass_len);
        self.problem = Needs::Nothing;
        let i = self.index();
        if i < self.done.len() { self.done[i] = true; }
        self.step = Step::Zone;
        Out::Nothing
    }

    pub fn use_suggested_zone(&mut self) {
        self.filter_len = 0;
        self.zone = self.suggested_zone();
        self.zone_touched = false;
        self.problem = Needs::Nothing;
    }

    pub fn toggle_ntp(&mut self) {
        self.ntp_auto = !self.ntp_auto;
    }

    pub fn toggle_encrypt_home(&mut self) {
        self.encrypt_home = !self.encrypt_home;
        self.problem = Needs::Nothing;
    }

    pub fn set_display_scale(&mut self, scale: i32) {
        self.display_scale = scale.clamp(0, 3);
    }

    pub fn set_night_light(&mut self, level: i32) {
        self.night_light = level.clamp(0, 3);
    }

    pub fn step_refresh_rate(&mut self, forward: bool) {
        let n = REFRESH_RATES.len();
        if n == 0 { return; }
        self.refresh_rate = if forward {
            (self.refresh_rate + 1) % n
        } else {
            (self.refresh_rate + n - 1) % n
        };
    }

    pub fn set_refresh_rate(&mut self, idx: usize) {
        if idx < REFRESH_RATES.len() {
            self.refresh_rate = idx;
        }
    }

    pub fn set_gpu_mode(&mut self, idx: usize) {
        if idx < GPU_MODES.len() {
            self.gpu_mode = idx;
        }
    }

    pub fn up_down(&mut self, down: bool) {
        let step = |v: usize, n: usize| if down { (v + 1).min(n.saturating_sub(1)) } else { v.saturating_sub(1) };
        match self.step {
            Step::Language => {
                let n = sex_config::LANGUAGES.len();
                self.choose_language(match self.language {
                    None => self.suggested,
                    Some(v) => step(v, n),
                });
            }
            Step::Layout => self.layout = step(self.layout, LAYOUTS.len()),
            Step::Zone => {
                let list: [usize; 64] = {
                    let mut a = [0; 64];
                    for (k, z) in self.zones().take(64).enumerate() { a[k] = z; }
                    a
                };
                let n = self.zones().count().min(64);
                if n == 0 { return; }
                let at = list[..n].iter().position(|z| *z == self.zone).unwrap_or(0);
                self.zone = list[step(at, n)];
                self.zone_touched = true;
            }
            Step::Account => self.field = match (self.field, down) {
                (Field::Name, true) | (Field::Confirm, false) => Field::Password,
                (Field::Password, true) | (Field::Confirm, true) => Field::Confirm,
                (Field::Password, false) | (Field::Name, false) => Field::Name,
            },
            Step::Display => {
                self.gpu_mode = step(self.gpu_mode, GPU_MODES.len());
            }
            _ => {}
        }
    }

    /// A typed character: tests keyboard layout, types Wi-Fi credentials, narrows the
    /// zone list, or adds to an account/password box.
    pub fn typed(&mut self, c: u8) {
        self.problem = Needs::Nothing;
        match self.step {
            Step::Layout if (0x20..0x7F).contains(&c) => {
                self.key_test_focused = true;
                if self.key_test_len < self.key_test.len() {
                    self.key_test[self.key_test_len] = c;
                    self.key_test_len += 1;
                }
            }
            Step::Wifi if (0x20..0x7F).contains(&c) => match self.wifi_focus {
                WifiField::Ssid if self.wifi_ssid_len < self.wifi_ssid.len() => {
                    self.wifi_ssid[self.wifi_ssid_len] = c;
                    self.wifi_ssid_len += 1;
                }
                WifiField::Password if self.wifi_pass_len < self.wifi_pass.len() => {
                    self.wifi_pass[self.wifi_pass_len] = c;
                    self.wifi_pass_len += 1;
                }
                _ => {}
            },
            Step::Zone if self.filter_len < self.filter.len() && (c.is_ascii_graphic() || c == b' ') => {
                self.filter[self.filter_len] = if c == b' ' { b'_' } else { c };
                self.filter_len += 1;
                self.zone_touched = true;
                self.fix_zone();
            }
            Step::Account if (0x20..0x7F).contains(&c) => match self.field {
                Field::Name => {
                    if self.name_len < NAME_MAX && (c != b' ' || self.name_len > 0) {
                        self.name[self.name_len] = c;
                        self.name_len += 1;
                    }
                }
                Field::Password => {
                    if self.password_len < 64 {
                        self.password[self.password_len] = c;
                        self.password_len += 1;
                    }
                }
                Field::Confirm => {
                    if self.confirm_len < 64 {
                        self.confirm[self.confirm_len] = c;
                        self.confirm_len += 1;
                    }
                }
            },
            _ => {}
        }
    }

    /// A click on a row: language, layout, zone, or GPU mode by index.
    pub fn pick(&mut self, index: usize) {
        self.problem = Needs::Nothing;
        match self.step {
            Step::Language if index < sex_config::LANGUAGES.len() => self.choose_language(index),
            Step::Layout if index < LAYOUTS.len() => self.layout = index,
            Step::Zone if index < ZONES.len() => {
                self.zone = index;
                self.zone_touched = true;
            }
            Step::Display if index < GPU_MODES.len() => self.gpu_mode = index,
            _ => {}
        }
    }

    /// Picks a language: the assistant speaks it from the next frame, and, while the
    /// person has not touched the zone list, the zone list starts on its usual zone.
    fn choose_language(&mut self, index: usize) {
        self.language = Some(index);
        self.problem = Needs::Nothing;
        if !self.zone_touched {
            self.zone = self.suggested_zone();
        }
    }

    pub fn focus(&mut self, f: Field) {
        if self.step == Step::Account {
            self.field = f;
        }
    }

    /// Tab: cycles boxes on the current step (Wi-Fi SSID/Password, Account Name/Password/Confirm).
    pub fn tab(&mut self) {
        match self.step {
            Step::Wifi => {
                self.wifi_focus = match self.wifi_focus {
                    WifiField::Ssid => WifiField::Password,
                    _ => WifiField::Ssid,
                };
            }
            Step::Account => {
                self.field = match self.field {
                    Field::Name => Field::Password,
                    Field::Password => Field::Confirm,
                    Field::Confirm => Field::Name,
                };
            }
            _ => {}
        }
    }

    /// Starts the Account step on the name the account already has.
    pub fn set_name(&mut self, name: &[u8]) {
        let n = name.len().min(NAME_MAX);
        self.name[..n].copy_from_slice(&name[..n]);
        self.name_len = n;
    }

    pub fn name(&self) -> &[u8] { &self.name[..self.name_len] }

    /// The rail: jump back to a step already answered.
    pub fn goto(&mut self, index: usize) {
        if self.existing_account && index == 5 {
            return;
        }
        if index < STEPS.len() && (index < self.index() || self.done[index]) {
            self.step = STEPS[index].0;
            self.problem = Needs::Nothing;
        }
    }

    /// Set Up Later: leave every other setting as it is and finish, remembering
    /// that setup still has steps left (`setup.done = 1`, `setup.later = 1`).
    pub fn later(&mut self) -> Out {
        self.step = Step::Done;
        wipe(&mut self.password, &mut self.password_len);
        wipe(&mut self.confirm, &mut self.confirm_len);
        wipe(&mut self.wifi_pass, &mut self.wifi_pass_len);
        Out::Values([
            (id::SETUP_DONE, 1),
            (id::SETUP_LATER, 1),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
        ])
    }

    pub fn backspace(&mut self) {
        self.problem = Needs::Nothing;
        match self.step {
            Step::Layout => {
                while self.key_test_len > 0 {
                    self.key_test_len -= 1;
                    if self.key_test[self.key_test_len] & 0xC0 != 0x80 {
                        break;
                    }
                }
            }
            Step::Wifi => match self.wifi_focus {
                WifiField::Ssid => {
                    self.wifi_ssid_len = self.wifi_ssid_len.saturating_sub(1);
                }
                WifiField::Password => {
                    self.wifi_pass_len = self.wifi_pass_len.saturating_sub(1);
                }
                WifiField::None => {}
            },
            Step::Zone => {
                self.filter_len = self.filter_len.saturating_sub(1);
                self.fix_zone();
            }
            Step::Account => match self.field {
                Field::Name => {
                    while self.name_len > 0 {
                        self.name_len -= 1;
                        if self.name[self.name_len] & 0xC0 != 0x80 {
                            break;
                        }
                    }
                }
                Field::Password => self.password_len = self.password_len.saturating_sub(1),
                Field::Confirm => self.confirm_len = self.confirm_len.saturating_sub(1),
            },
            _ => {}
        }
    }

    pub fn back(&mut self) {
        self.problem = Needs::Nothing;
        self.step = match self.step {
            Step::Language => Step::Welcome,
            Step::Layout => Step::Language,
            Step::Wifi => Step::Layout,
            Step::Zone => Step::Wifi,
            Step::Account => Step::Zone,
            Step::Display => if self.existing_account { Step::Zone } else { Step::Account },
            Step::Install => Step::Display,
            s => s,
        };
    }

    /// Continue (Enter): moves between boxes on Account if appropriate, else calls `next()`.
    pub fn enter(&mut self) -> Out {
        if self.step == Step::Account && self.field == Field::Name && self.name_len > 0 {
            self.field = Field::Password;
            return Out::Stay;
        }
        self.next()
    }

    pub fn next(&mut self) -> Out {
        if self.step == Step::Account
            && self.field == Field::Password
            && self.password_len > 0
            && self.confirm_len == 0
        {
            self.field = Field::Confirm;
            return Out::Stay;
        }
        let needs = self.needs();
        if needs != Needs::Nothing {
            self.problem = needs;
            if needs == Needs::Mismatch {
                wipe(&mut self.confirm, &mut self.confirm_len);
                self.field = Field::Confirm;
            } else if matches!(needs, Needs::PasswordRequired | Needs::PasswordTooShort) {
                self.field = Field::Password;
            } else if needs == Needs::Confirm {
                self.field = Field::Confirm;
            }
            return Out::Stay;
        }
        self.problem = Needs::Nothing;
        let i = self.index();
        if i < self.done.len() {
            self.done[i] = true;
        }
        match self.step {
            Step::Welcome => {
                self.step = Step::Language;
                Out::Nothing
            }
            Step::Language => {
                self.step = Step::Layout;
                let lang = self.language.unwrap_or(self.suggested) as i32;
                Out::Values([
                    (id::LANGUAGE, lang),
                    (id::FORMATS, self.formats as i32),
                    (id::HOUR24, if self.hour24 { 1 } else { 0 }),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ])
            }
            Step::Layout => {
                self.step = Step::Wifi;
                self.key_test_focused = false;
                Out::Values([
                    (id::LAYOUT, self.layout as i32),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ])
            }
            Step::Wifi => {
                self.step = Step::Zone;
                self.wifi_focus = WifiField::None;
                wipe(&mut self.wifi_pass, &mut self.wifi_pass_len);
                Out::Nothing
            }
            Step::Zone => {
                self.step = if self.existing_account { Step::Display } else { Step::Account };
                Out::Values([
                    (id::ZONE, self.zone as i32),
                    (id::NTP, if self.ntp_auto { 1 } else { 0 }),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ])
            }
            Step::Account if self.existing_account => {
                self.step = Step::Display;
                wipe(&mut self.password, &mut self.password_len);
                wipe(&mut self.confirm, &mut self.confirm_len);
                self.field = Field::Name;
                Out::Nothing
            }
            Step::Account => {
                let (password, password_len) = (self.password, self.password_len);
                let mut name_len = self.name_len;
                while name_len > 0 && self.name[name_len - 1] == b' ' {
                    name_len -= 1;
                }
                let encrypt_home = self.encrypt_home && self.home_state == 0 && password_len >= HOME_PASSWORD_MIN;
                if encrypt_home {
                    // Hold `Step::Account` (and keep `password` for retries) until
                    // `home_lock::SETUP` succeeds and `resolve_account_commit` advances.
                    return Out::Account {
                        name: self.name,
                        name_len,
                        password,
                        password_len,
                        encrypt_home: true,
                        home_mib: self.home_mib,
                    };
                }
                self.step = Step::Display;
                wipe(&mut self.password, &mut self.password_len);
                wipe(&mut self.confirm, &mut self.confirm_len);
                self.field = Field::Name;
                if password_len > 0 {
                    self.has_password = true;
                }
                if name_len == 0 && password_len == 0 {
                    Out::Nothing
                } else {
                    Out::Account {
                        name: self.name,
                        name_len,
                        password,
                        password_len,
                        encrypt_home: false,
                        home_mib: self.home_mib,
                    }
                }
            }
            Step::Display => {
                self.step = Step::Install;
                Out::Values([
                    (id::SCALE, self.display_scale),
                    (id::NIGHT_LIGHT, self.night_light),
                    (id::REFRESH_RATE, self.refresh_rate as i32),
                    (id::GPU_MODE, self.gpu_mode as i32),
                    (0, 0),
                    (0, 0),
                ])
            }
            Step::Install => {
                self.step = Step::Done;
                Out::Values([
                    (id::SETUP_DONE, 1),
                    (id::SETUP_LATER, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ])
            }
            Step::Done => Out::Nothing,
        }
    }
}

impl Setup {
    /// Resolves a pending `Step::Account` commit after `home_lock::SETUP` runs.
    ///
    /// When `ok` is false, the wizard stays on `Step::Account`, refreshes `home_state`,
    /// and highlights `Needs::HomeEncryptFailed` so the user can retry or disable `/home` encryption.
    pub fn resolve_account_commit(&mut self, ok: bool, home_state: u32) {
        self.home_state = home_state;
        self.has_encrypted_home = home_state != 0;
        if ok {
            self.has_password = true;
            wipe(&mut self.password, &mut self.password_len);
            wipe(&mut self.confirm, &mut self.confirm_len);
            self.field = Field::Name;
            self.problem = Needs::Nothing;
            self.done[5] = true;
            self.step = Step::Display;
        } else {
            self.done[5] = false;
            self.problem = Needs::HomeEncryptFailed;
            self.step = Step::Account;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_all_8_steps_and_persists_formats_hour24_gpu_and_home_encryption() {
        let mut s = Setup::new();
        assert_eq!(STEPS.len(), 8);
        assert_eq!(s.step, Step::Welcome);
        assert_eq!(s.progress(), (1, 8));

        // 1) Welcome & Mode: detect live media vs installed disk.
        s.set_boot_mode_from_facts(b"slot=none\n");
        assert_eq!(s.boot_mode, BootMode::LiveMedia);
        assert!(s.boot_mode.is_live());
        s.set_boot_mode_from_facts(b"slot=a\nversion=7\nnvgsp=1\n");
        assert_eq!(s.boot_mode, BootMode::InstalledDisk);
        assert_eq!(s.nvgsp, NvgspStatus::OnEsp);
        assert!(matches!(s.next(), Out::Nothing));
        assert_eq!(s.step, Step::Language);

        // 2) Language, Formats & Clock (LANGUAGE, FORMATS, HOUR24).
        assert_eq!(s.language, None);
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::Language);
        let de = sex_config::LANGUAGES.iter().position(|t| *t == "de").unwrap();
        s.pick(de);
        assert_eq!((s.speaks(), s.problem), (de, Needs::Nothing));
        assert_eq!(ZONES[s.zone], "Europe/Berlin");
        let en_fmt = FORMATS.iter().position(|f| *f == "en").unwrap();
        s.set_formats(en_fmt);
        s.toggle_hour24();
        assert!(!s.hour24);
        match s.next() {
            Out::Values(v) => assert_eq!(
                &v[..3],
                &[
                    (id::LANGUAGE, de as i32),
                    (id::FORMATS, en_fmt as i32),
                    (id::HOUR24, 0)
                ]
            ),
            _ => panic!("expected Language/Formats/Hour24 values"),
        }
        assert_eq!(s.step, Step::Layout);

        // 3) Keyboard Layout + interactive test input box.
        for c in b"qwertz test" {
            s.typed(*c);
        }
        assert_eq!(s.key_test_bytes(), b"qwertz test");
        s.backspace();
        assert_eq!(s.key_test_bytes(), b"qwertz tes");
        assert!(matches!(s.next(), Out::Values([(id::LAYOUT, 0), ..])));
        assert_eq!(s.step, Step::Wifi);

        // 4) Wi-Fi Onboarding (WPA2/WPA3 validation + offline skip).
        s.focus_wifi(WifiField::Ssid);
        for c in b"HomeNet" { s.typed(*c); }
        s.tab();
        assert_eq!(s.wifi_focus, WifiField::Password);
        for c in b"short" { s.typed(*c); }
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::WifiPassShort);
        assert!(matches!(s.skip_wifi(), Out::Nothing));
        assert!(s.wifi_skipped_offline);
        assert_eq!(s.wifi_pass_len, 0);
        assert_eq!(s.step, Step::Zone);

        // 5) Timezone (searchable + NTP toggle).
        for c in b"berl" { s.typed(*c); }
        assert_eq!(ZONES[s.zone], "Europe/Berlin");
        s.toggle_ntp();
        assert!(!s.ntp_auto);
        match s.next() {
            Out::Values(v) => {
                assert_eq!((v[0].0, ZONES[v[0].1 as usize]), (id::ZONE, "Europe/Berlin"));
                assert_eq!(v[1], (id::NTP, 0));
            }
            _ => panic!("expected Zone/NTP values"),
        }
        assert_eq!(s.step, Step::Account);

        // 6) Account, Password & REAL /home encryption.
        for c in b" Ann " { s.typed(*c); }
        s.toggle_encrypt_home();
        assert!(s.encrypt_home);
        assert!(matches!(s.enter(), Out::Stay));
        assert_eq!(s.field, Field::Password);
        // Too-short password refused when home encryption is enabled.
        for c in b"abc" { s.typed(*c); }
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.field, Field::Confirm);
        for c in b"abc" { s.typed(*c); }
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::PasswordTooShort);
        for c in b"12345" { s.typed(*c); }
        s.focus(Field::Confirm);
        for c in b"12345" { s.typed(*c); }
        match s.next() {
            Out::Account { name, name_len, password, password_len, encrypt_home, home_mib } => {
                assert_eq!(&name[..name_len], b"Ann");
                assert_eq!(&password[..password_len], b"abc12345");
                assert!(encrypt_home);
                assert_eq!(home_mib, DEFAULT_HOME_MIB);
            }
            _ => panic!("expected Out::Account"),
        }
        // Pending home_setup keeps Step::Account until resolved; failure blocks advance.
        assert_eq!(s.step, Step::Account);
        s.resolve_account_commit(false, 0);
        assert_eq!(s.step, Step::Account);
        assert_eq!(s.problem, Needs::HomeEncryptFailed);
        assert!(!s.done[5]);
        assert_eq!(s.password_len, 8);
        // Retrying and succeeding refreshes home_state synchronously, wipes password, and advances.
        s.resolve_account_commit(true, 2);
        assert_eq!(s.home_state, 2);
        assert!(s.has_encrypted_home);
        assert!(s.done[5]);
        assert_eq!((s.password_len, s.confirm_len), (0, 0));
        assert_eq!(s.step, Step::Display);

        // 7) Display & Graphics (Scale, Night Light, Refresh Rate, GPU Mode).
        s.set_display_scale(2);
        s.set_night_light(1);
        s.set_refresh_rate(2); // 120 Hz
        s.set_gpu_mode(1); // NVIDIA RTX 3070
        match s.next() {
            Out::Values(v) => assert_eq!(
                &v[..4],
                &[
                    (id::SCALE, 2),
                    (id::NIGHT_LIGHT, 1),
                    (id::REFRESH_RATE, 2),
                    (id::GPU_MODE, 1)
                ]
            ),
            _ => panic!("expected Display/GPU values"),
        }
        assert_eq!(s.step, Step::Install);
        assert_eq!(s.progress(), (8, 8));

        // 8) Install & Finish.
        match s.next() {
            Out::Values(v) => assert_eq!(&v[..2], &[(id::SETUP_DONE, 1), (id::SETUP_LATER, 0)]),
            _ => panic!("expected SETUP_DONE=1, SETUP_LATER=0"),
        }
        assert_eq!(s.step, Step::Done);
        assert_eq!(s.done, [true; 8]);
    }

    #[test]
    fn mismatched_passwords_and_encrypt_without_password_stay() {
        let mut s = Setup::new();
        s.step = Step::Account;
        s.toggle_encrypt_home();
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::PasswordRequired);
        s.toggle_encrypt_home();
        s.focus(Field::Password);
        for c in b"abc" { s.typed(*c); }
        s.focus(Field::Confirm);
        for c in b"abd" { s.typed(*c); }
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!((s.problem, s.field, s.confirm_len, s.step), (Needs::Mismatch, Field::Confirm, 0, Step::Account));
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::Confirm);
    }

    #[test]
    fn zone_list_moves_and_filters() {
        let mut s = Setup::new();
        s.step = Step::Zone;
        for c in b"america" { s.typed(*c); }
        assert_eq!(ZONES[s.zone], SUGGESTED_ZONE);
        s.up_down(true);
        assert!(ZONES[s.zone].starts_with("America/") && ZONES[s.zone] != SUGGESTED_ZONE);
        for c in b"zzz" { s.typed(*c); }
        assert_eq!(s.zones().count(), 0);
        assert!(matches!(s.next(), Out::Stay));
        assert_eq!(s.problem, Needs::Zone);
        s.back();
        assert_eq!(s.step, Step::Wifi);
    }

    #[test]
    fn empty_password_sets_none_and_later_remembers() {
        let mut s = Setup::new();
        s.step = Step::Account;
        assert!(matches!(s.enter(), Out::Nothing));
        assert!(!s.has_password);
        let mut s = Setup::new();
        assert!(matches!(s.later(), Out::Values([(id::SETUP_DONE, 1), (id::SETUP_LATER, 1), ..])));
        assert_eq!(s.step, Step::Done);
    }

    #[test]
    fn rail_jumps_only_to_answered_steps() {
        let mut s = Setup::new();
        s.goto(5);
        assert_eq!(s.step, Step::Welcome);
        let _ = s.next(); // -> Language
        s.up_down(true);
        assert_eq!(s.language, Some(SUGGESTED_LANGUAGE));
        let _ = s.next(); // -> Layout
        let _ = s.next(); // -> Wifi
        s.goto(1);
        assert_eq!(s.step, Step::Language);
        s.goto(5);
        assert_eq!(s.step, Step::Language, "Account was never reached");
        s.goto(2);
        assert_eq!(s.step, Step::Layout);
        s.goto(0);
        assert_eq!(s.step, Step::Welcome);
    }

    #[test]
    fn storage_facts_compute_home_mib_and_state() {
        let mut s = Setup::new();
        // 8192 MiB free = 8192 * 256 blocks -> 1/4 = 2048 MiB
        s.apply_storage_facts(b"filesystem=sexfs 4000000 2097152\nhome=unlocked\n");
        assert_eq!(s.home_mib, 2048);
        assert_eq!(s.home_state, 2);
        assert!(s.has_encrypted_home);
    }

    #[test]
    fn existing_account_or_passkey_skips_login_and_home_lock_steps() {
        for (has_account, has_password, has_phone, home_state) in [
            (true, false, false, 0),
            (false, true, false, 0),
            (false, false, true, 0),
            (false, false, false, 1),
        ] {
            let mut s = Setup::new();
            s.mark_existing_account(has_account, has_password, has_phone, home_state);
            assert!(s.existing_account);
            s.step = Step::Zone;
            assert!(matches!(s.next(), Out::Values([(id::ZONE, _), ..])));
            assert_eq!(s.step, Step::Display);
            assert_eq!(s.progress(), (6, 7));

            // Back skips Account too; goto(5) cannot land on Account.
            s.back();
            assert_eq!(s.step, Step::Zone);
            s.goto(5);
            assert_eq!(s.step, Step::Zone);

            // Defensive guard: even if forced onto Step::Account, next() never emits Out::Account.
            s.step = Step::Account;
            assert!(matches!(s.next(), Out::Nothing));
            assert_eq!(s.step, Step::Display);
        }
    }

    #[test]
    fn upgraded_machine_config_keeps_english_and_skips_oobe() {
        // Rule 1: an upgraded machine's settings.toml without [locale] and with setup.done = true
        // keeps English ("en") and never launches the setup assistant.
        let mut cfg = sex_config::Config::new();
        let report = cfg.read(b"[setup]\ndone = true\n[appearance]\ntheme = \"dark\"\n");
        assert_eq!(report.invalid, 0);
        assert_eq!(cfg.language(), "en");
        assert_eq!(cfg.value(id::LANGUAGE), 0);
        assert!(cfg.flag(id::SETUP_DONE));
        assert!(!cfg.flag(id::SETUP_LATER));
        let pending_oobe = cfg.value(id::SETUP_DONE) == 0 && cfg.value(id::SETUP_LATER) == 0;
        assert!(!pending_oobe, "upgraded machine must never auto-launch setup assistant");
    }

    #[test]
    fn arabic_rtl_selection_suggests_ara_keyboard_and_cairo_zone() {
        let mut s = Setup::new();
        s.next(); // -> Language
        let ar = sex_config::LANGUAGES.iter().position(|t| *t == "ar").unwrap();
        s.pick(ar);
        assert_eq!(s.speaks(), ar);
        s.next(); // -> Layout
        let ara = LAYOUTS.iter().position(|&l| l == "ara").unwrap();
        assert!(s.suggests_layout(ara));
        s.pick(ara);
        assert_eq!(LAYOUTS[s.layout], "ara");
        s.next(); // -> Wifi
        s.skip_wifi(); // -> Zone
        assert_eq!(ZONES[s.suggested_zone()], "Africa/Cairo");
    }
}
