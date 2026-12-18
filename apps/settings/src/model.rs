// SPDX-License-Identifier: GPL-3.0-only
//! What Settings shows and how keys change it, apart from the window: pages are
//! the schema's sections, a search over every label replaces the page while it has
//! text, and Left/Right step the chosen value within its range. Host-tested
//! (`scripts/settings_host_gate.sh`).
use sex_config::shared_arena::notify_bit;
use sex_config::{
    ArenaError, ArenaReadError, BatchRead, Config, Key, Kind, PublishReceipt, Report,
    SharedConfigArena, SharedConfigView, COUNT, KEYS, PKU_DEFAULT_CONFIG_KEY,
};

/// Accent colours Left/Right walk through (any `#rrggbb` in the file still works).
pub const ACCENTS: [(&str, i32); 9] = [
    ("SexOS pink", 0xD6336C), ("Blue", 0x3D7EFF), ("Teal", 0x14B8A6), ("Green", 0x22C55E), ("Amber", 0xF59E0B),
    ("Orange", 0xF97316), ("Red", 0xEF4444), ("Pink", 0xEC4899), ("Violet", 0x8B5CF6),
];

/// Curated system theme presets exposed by Tatami's Appearance pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemTheme {
    Noir = 0,
    Alabaster = 1,
    Nord = 2,
    TokyoNight = 3,
    RosePine = 4,
}

impl SystemTheme {
    pub const ALL: [SystemTheme; 5] = [
        SystemTheme::Noir,
        SystemTheme::Alabaster,
        SystemTheme::Nord,
        SystemTheme::TokyoNight,
        SystemTheme::RosePine,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            SystemTheme::Noir => "Noir",
            SystemTheme::Alabaster => "Alabaster",
            SystemTheme::Nord => "Nord",
            SystemTheme::TokyoNight => "Tokyo Night",
            SystemTheme::RosePine => "Rose Pine",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            SystemTheme::Noir => "noir",
            SystemTheme::Alabaster => "alabaster",
            SystemTheme::Nord => "nord",
            SystemTheme::TokyoNight => "tokyo-night",
            SystemTheme::RosePine => "rose-pine",
        }
    }

    pub const fn default_accent(self) -> i32 {
        match self {
            SystemTheme::Noir => 0xF43F5E,
            SystemTheme::Alabaster => 0x3D7EFF,
            SystemTheme::Nord => 0x88C0D0,
            SystemTheme::TokyoNight => 0x7AA2F7,
            SystemTheme::RosePine => 0xEB6F92,
        }
    }

    pub const fn is_light(self) -> bool {
        matches!(self, SystemTheme::Alabaster)
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn from_index(idx: usize) -> Self {
        match idx % Self::ALL.len() {
            0 => SystemTheme::Noir,
            1 => SystemTheme::Alabaster,
            2 => SystemTheme::Nord,
            3 => SystemTheme::TokyoNight,
            _ => SystemTheme::RosePine,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|t| t.label().eq_ignore_ascii_case(name) || t.slug().eq_ignore_ascii_case(name))
    }

    pub const fn step(self, forward: bool) -> Self {
        let n = Self::ALL.len();
        let i = self.index();
        Self::from_index(if forward { (i + 1) % n } else { (i + n - 1) % n })
    }
}

/// Complete Trackpad profile exposed by Tatami's Trackpad & mouse pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackpadProfile {
    pub natural_scroll: bool,
    pub inertial_glide: bool,
    pub three_finger_space_swipe: bool,
    pub palm_rejection: bool,
    /// Pointer speed in tenths (1..=20, where 10 = 1.0x).
    pub pointer_speed: i32,
}

impl TrackpadProfile {
    pub const SPEED_MIN: i32 = 1;
    pub const SPEED_MAX: i32 = 20;

    pub fn from_config(cfg: &Config) -> Self {
        Self {
            natural_scroll: cfg.value(sex_config::id::NATURAL_SCROLL) != 0,
            inertial_glide: cfg.value(sex_config::id::TRACKPAD_ACCEL) != 0,
            three_finger_space_swipe: cfg.value(sex_config::id::GESTURES) != 0,
            palm_rejection: true,
            pointer_speed: cfg
                .value(sex_config::id::TRACKPAD_SPEED)
                .clamp(Self::SPEED_MIN, Self::SPEED_MAX),
        }
    }

    pub fn set_pointer_speed(&mut self, speed: i32) {
        self.pointer_speed = speed.clamp(Self::SPEED_MIN, Self::SPEED_MAX);
    }

    pub fn apply_to_config(&self, cfg: &mut Config) {
        let _ = cfg.set(sex_config::id::NATURAL_SCROLL, self.natural_scroll as i32);
        let _ = cfg.set(sex_config::id::GESTURES, self.three_finger_space_swipe as i32);
        let _ = cfg.set(sex_config::id::TRACKPAD_SPEED, self.pointer_speed);
        if !self.inertial_glide {
            let _ = cfg.set(sex_config::id::TRACKPAD_ACCEL, 0);
        } else if cfg.value(sex_config::id::TRACKPAD_ACCEL) == 0 {
            let _ = cfg.set(sex_config::id::TRACKPAD_ACCEL, 2);
        }
    }
}
pub const QUERY_MAX: usize = 24;
pub const PAGE_MAX: usize = 20;
/// The Privacy page's program rows as text, one line each (`grants.rs` writes them).
pub const EXTRA_MAX: usize = 2048;
/// The page that shows program rows after its settings.
pub const PRIVACY: &str = "privacy";
/// The page that shows what this computer is after its settings (`about.rs`).
pub const ABOUT: &str = "setup";
/// Pages with no settings, after the schema's: what Files knows (`facts.rs`).
pub const INFO_PAGES: [&str; 2] = ["updates", "storage"];
/// About's, Updates' or Storage's lines.
pub const INFO_MAX: usize = 2048;
/// Rows a page or a search can show: every key, and every item of a set.
pub const ROWS_MAX: usize = COUNT + 96;

/// Page names for people, by schema section.
pub fn page_title(section: &str) -> &str {
    match section {
        "appearance" => "Appearance", "desktop" => "Desktop", "display" => "Display",
        "keyboard" => "Keyboard", "pointer" => "Trackpad & mouse", "sound" => "Sound", "time" => "Date & time",
        "session" => "Lock & idle", "setup" => "About", "open" => "Default apps",
        "startup" => "Startup programs", "shortcuts" => "Shortcuts", "notifications" => "Notifications",
        "accessibility" => "Accessibility",
        "privacy" => "Privacy and grants", "bluetooth" => "Bluetooth", "locale" => "Language & Region", "updates" => "Updates", "storage" => "Storage", other => other,
    }
}

/// A line above a page's rows that says how its settings work, or nothing.
pub fn page_note(section: &str) -> &'static str {
    match section {
        "startup" => "  The Shell starts these programs once you are logged in (Right: yes, Left: no).\n\n",
        "shortcuts" => "  Super and this key. \"default\" keeps the key in brackets; a chosen key replaces it.\n\n",
        "notifications" => "  The Shell does not show notifications from a program set to Yes.\n\n",
        _ => "",
    }
}

/// One row: a key, or one item of a set key (`Kind::Set`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row { pub key: usize, pub item: Option<u8> }

/// The schema's sections in order, then the pages with no settings: the pages.
pub fn pages() -> ([&'static str; PAGE_MAX], usize) {
    let mut out = [""; PAGE_MAX];
    let mut n = 0;
    for k in KEYS {
        if n == 0 || out[n - 1] != k.section() { if n < PAGE_MAX { out[n] = k.section(); n += 1; } }
    }
    for p in INFO_PAGES { if n < PAGE_MAX { out[n] = p; n += 1; } }
    (out, n)
}

pub struct Model {
    pub values: Config,
    pub page: usize,
    pub row: usize,
    pub query: [u8; QUERY_MAX],
    pub query_len: usize,
    /// One line about the last change: saved, refused, or why.
    pub status: [u8; 64],
    pub status_len: usize,
    /// Typing a new lock password (Ctrl+P), if under way.
    pub entry: Option<Entry>,
    /// The Privacy page's program rows, one line each, after its settings rows.
    pub extra: [u8; EXTRA_MAX],
    pub extra_len: usize,
    pub extra_rows: usize,
    /// The lines after About's settings, or Updates' or Storage's: what this computer is.
    pub info: [u8; INFO_MAX],
    pub info_len: usize,
    /// Selected curated system theme preset (`Noir`, `Alabaster`, `Nord`, `Tokyo Night`, `Rose Pine`).
    pub theme: SystemTheme,
    /// Trackpad behavior profile (natural scroll, inertial glide, 3-finger Space swipe, palm rejection, pointer speed).
    pub trackpad: TrackpadProfile,
}

/// What kind of password prompt is active in [`Entry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    LockPassword,
    HomeEncrypt,
    HomeChange,
}

/// A new lock password or encrypted-home passphrase prompt.
pub struct Entry {
    pub kind: EntryKind,
    pub typed: [u8; 64],
    pub len: usize,
    pub first: [u8; 64],
    pub first_len: usize,
    pub old: [u8; 64],
    pub old_len: usize,
    pub stage: u8,
    pub confirming: bool,
}
impl Entry {
    fn new(kind: EntryKind) -> Self {
        Entry {
            kind,
            typed: [0; 64],
            len: 0,
            first: [0; 64],
            first_len: 0,
            old: [0; 64],
            old_len: 0,
            stage: 0,
            confirming: false,
        }
    }
    fn wipe(&mut self) {
        self.typed = [0; 64];
        self.first = [0; 64];
        self.old = [0; 64];
        self.len = 0;
        self.first_len = 0;
        self.old_len = 0;
    }
}

/// What a key asks for.
pub enum Change {
    None,
    Set(u16, i32),
    Password([u8; 64], usize),
    HomeEncrypt([u8; 64], usize),
    HomeChange {
        old: [u8; 64],
        old_len: usize,
        new: [u8; 64],
        new_len: usize,
    },
}

/// Live publication helper for `apps/settings` commits backed by [`SharedConfigArena`].
///
/// Publishes single-key and atomic multi-key settings updates into double-buffered
/// RO-sealed (`WD=1, AD=0`) 4 KiB snapshot pages and latches `SYS_NOTIFY` (106)
/// wake bitmasks so apps observe config updates atomically without polling TOML
/// files on disk.
pub struct LiveConfigPublisher {
    arena: SharedConfigArena,
}

impl LiveConfigPublisher {
    /// Creates a publisher initialized with [`Config::new`] defaults and sealed
    /// under [`PKU_DEFAULT_CONFIG_KEY`] (`WD=1, AD=0`).
    pub fn new() -> Result<Self, ArenaError> {
        Self::from_config(&Config::new())
    }

    /// Creates a publisher seeded from `cfg` under [`PKU_DEFAULT_CONFIG_KEY`].
    pub fn from_config(cfg: &Config) -> Result<Self, ArenaError> {
        Self::with_pku_key(cfg, PKU_DEFAULT_CONFIG_KEY)
    }

    /// Creates a publisher seeded from `cfg` under an explicit hardware PKU key (`1..=15`).
    pub fn with_pku_key(cfg: &Config, pku_key: u8) -> Result<Self, ArenaError> {
        Ok(Self {
            arena: SharedConfigArena::from_config(cfg, pku_key)?,
        })
    }

    /// Returns the underlying RO-sealed [`SharedConfigArena`].
    pub fn arena(&self) -> &SharedConfigArena {
        &self.arena
    }

    /// Returns a verified read-only (`WD=1, AD=0`) zero-parse view.
    pub fn ro_view(&self) -> Result<SharedConfigView<'_>, ArenaReadError> {
        self.arena.ro_view()
    }

    /// Returns the current committed epoch.
    pub fn epoch(&self) -> u64 {
        self.arena.epoch()
    }

    /// Registers one or more `SYS_NOTIFY` (106) subscriber wake bits.
    pub fn register_notify_bits(&self, bits: u64) -> u64 {
        self.arena.register_notify_bits(bits)
    }

    /// Registers a `SYS_NOTIFY` subscriber slot (`0..64`).
    pub fn register_notify_slot(&self, slot: u32) -> u64 {
        self.arena.register_notify_bits(notify_bit(slot))
    }

    /// Unregisters one or more `SYS_NOTIFY` subscriber wake bits.
    pub fn unregister_notify_bits(&self, bits: u64) -> u64 {
        self.arena.unregister_notify_bits(bits)
    }

    /// Peeks pending `SYS_NOTIFY` wake bits.
    pub fn pending_notify_mask(&self) -> u64 {
        self.arena.pending_notify_mask()
    }

    /// Atomically acknowledges and clears `bits` from `pending_notify_mask`.
    pub fn ack_notify_bits(&self, bits: u64) -> u64 {
        self.arena.ack_notify_bits(bits)
    }

    /// Atomically commits a single validated setting key in a new epoch.
    pub fn commit_setting(&self, key_id: u16, value: i32) -> Result<PublishReceipt, ArenaError> {
        self.arena.set_key(key_id, value)
    }

    /// Atomically commits a batch of `(key_id, value)` pairs into any [`SharedConfigArena`]
    /// in a single epoch.
    pub fn commit_batch_to_arena(
        arena: &SharedConfigArena,
        pairs: &[(u16, i32)],
    ) -> Result<PublishReceipt, ArenaError> {
        let mut tx = arena.begin_publish()?;
        for &(key_id, value) in pairs {
            tx.set(key_id, value)?;
        }
        Ok(tx.commit())
    }

    /// Atomically commits a batch of `(key_id, value)` pairs in a single epoch
    /// so consumers never observe partial multi-key updates (e.g. profiles, undo,
    /// `startup.programs` + `startup.customized`).
    pub fn commit_batch(&self, pairs: &[(u16, i32)]) -> Result<PublishReceipt, ArenaError> {
        Self::commit_batch_to_arena(&self.arena, pairs)
    }

    /// Synchronizes a full [`Config`] snapshot atomically into a new epoch.
    pub fn sync_from_config(&self, cfg: &Config) -> Result<PublishReceipt, ArenaError> {
        self.arena.publish_config(cfg)
    }

    /// Parses `/system/settings.toml` bytes ONCE on the writer side and publishes
    /// the resulting snapshot atomically.
    pub fn publish_toml_once(
        &self,
        toml_bytes: &[u8],
    ) -> Result<(Report, PublishReceipt), ArenaError> {
        self.arena.publish_toml(toml_bytes)
    }
}

/// Zero-parse consumer handle observing [`SharedConfigArena`] without polling
/// TOML files on disk.
pub struct LiveConfigConsumer<'a> {
    arena: &'a SharedConfigArena,
    wake_bit: u64,
    seen_epoch: u64,
}

impl<'a> LiveConfigConsumer<'a> {
    /// Subscribes a consumer on `notify_slot` (`0..64`), verifies the arena's
    /// RO-sealed header and CRC-32 snapshot integrity, and captures the current epoch.
    pub fn subscribe(arena: &'a SharedConfigArena, notify_slot: u32) -> Result<Self, ArenaReadError> {
        let wake_bit = notify_bit(notify_slot);
        if wake_bit != 0 {
            arena.register_notify_bits(wake_bit);
        }
        let view = arena.ro_view()?;
        view.verify_integrity()?;
        let seen_epoch = view.epoch();
        Ok(Self {
            arena,
            wake_bit,
            seen_epoch,
        })
    }

    /// `SYS_NOTIFY` wake bit assigned to this consumer (`1 << notify_slot`).
    pub fn wake_bit(&self) -> u64 {
        self.wake_bit
    }

    /// Latest epoch observed by this consumer.
    pub fn seen_epoch(&self) -> u64 {
        self.seen_epoch
    }

    /// Returns `true` if a `SYS_NOTIFY` wake bit is pending for this consumer.
    pub fn has_pending_notify(&self) -> bool {
        self.wake_bit != 0 && (self.arena.pending_notify_mask() & self.wake_bit) != 0
    }

    /// Returns `true` if a newer epoch has been published since `seen_epoch`.
    pub fn has_updates(&self) -> bool {
        self.arena.epoch() != self.seen_epoch
    }

    /// Returns a verified RO-sealed (`WD=1, AD=0`) zero-parse view.
    pub fn view(&self) -> Result<SharedConfigView<'a>, ArenaReadError> {
        self.arena.ro_view()
    }

    /// Checks for a new epoch or pending `SYS_NOTIFY` wake bit, verifies
    /// snapshot integrity, acknowledges this consumer's wake bit, and returns
    /// `Ok(Some((new_epoch, changed_section_mask)))` when updated.
    pub fn poll_update(&mut self) -> Result<Option<(u64, u64)>, ArenaReadError> {
        let pending = self.has_pending_notify();
        if !pending && !self.has_updates() {
            return Ok(None);
        }
        let view = self.arena.ro_view()?;
        view.verify_integrity()?;
        if self.wake_bit != 0 {
            self.arena.ack_notify_bits(self.wake_bit);
        }
        let epoch = view.epoch();
        self.seen_epoch = epoch;
        Ok(Some((epoch, view.changed_section_mask())))
    }

    /// Zero-parse O(1) seqlock lookup for key `id`.
    pub fn get(&self, id: u16) -> Result<Option<i32>, ArenaReadError> {
        self.arena.ro_view()?.get(id)
    }

    /// Zero-parse O(1) atomic multi-key batch read from one consistent epoch.
    pub fn read_batch<const N: usize>(&self, ids: [u16; N]) -> Result<BatchRead<N>, ArenaReadError> {
        self.arena.ro_view()?.read_batch(ids)
    }

    /// Materializes a full tear-free [`Config`] snapshot directly from the arena
    /// without touching or parsing `/system/settings.toml`.
    pub fn snapshot_config(&self) -> Result<(Config, u64, u32), ArenaReadError> {
        self.arena.ro_view()?.snapshot_config()
    }

    /// Unregisters this consumer's `SYS_NOTIFY` wake bit from the arena.
    pub fn unsubscribe(self) {
        if self.wake_bit != 0 {
            self.arena.unregister_notify_bits(self.wake_bit);
        }
    }
}

impl Model {
    pub fn new(values: Config) -> Self {
        let trackpad = TrackpadProfile::from_config(&values);
        let theme = if values.value(sex_config::id::THEME) == 1 {
            SystemTheme::Alabaster
        } else {
            SystemTheme::Noir
        };
        Model { values, page: 0, row: 0, query: [0; QUERY_MAX], query_len: 0, status: [0; 64], status_len: 0, entry: None, extra: [0; EXTRA_MAX], extra_len: 0, extra_rows: 0, info: [0; INFO_MAX], info_len: 0, theme, trackpad }
    }
    pub fn set_theme(&mut self, theme: SystemTheme) {
        self.theme = theme;
        let _ = self.values.set(sex_config::id::THEME, if theme.is_light() { 1 } else { 0 });
    }
    pub fn cycle_theme(&mut self, forward: bool) -> SystemTheme {
        let next = self.theme.step(forward);
        self.set_theme(next);
        next
    }
    pub fn sync_trackpad(&mut self) {
        self.trackpad.apply_to_config(&mut self.values);
    }
    pub fn searching(&self) -> bool { self.query_len > 0 }
    /// The rows shown now: keys, and a set key's items in its place.
    pub fn rows(&self) -> ([Row; ROWS_MAX], usize) {
        let mut out = [Row { key: 0, item: None }; ROWS_MAX];
        let mut n = 0;
        let (pages, _) = pages();
        let query = &self.query[..self.query_len];
        for (i, k) in KEYS.iter().enumerate() {
            if k.id == sex_config::id::STARTUP_CUSTOMIZED { continue; }
            let page = !self.searching() && k.section() == pages[self.page];
            let whole = page || self.searching() && matches(k, query);
            match k.kind {
                Kind::Set(names) => for (j, name) in names.iter().enumerate() {
                    if (whole || self.searching() && has(name, query)) && n < ROWS_MAX { out[n] = Row { key: i, item: Some(j as u8) }; n += 1; }
                },
                _ => if whole && n < ROWS_MAX { out[n] = Row { key: i, item: None }; n += 1; },
            }
        }
        (out, n)
    }
    /// True on the Privacy page (not searching): program rows follow its settings.
    pub fn on_privacy(&self) -> bool { !self.searching() && pages().0[self.page] == PRIVACY }
    /// The page being shown (not searching) is About, Updates or Storage: its lines follow.
    pub fn info_page(&self) -> Option<&'static str> {
        let page = pages().0[self.page];
        (!self.searching() && (page == ABOUT || INFO_PAGES.contains(&page))).then_some(page)
    }
    pub fn set_info(&mut self, text: &[u8]) {
        let n = text.len().min(INFO_MAX);
        self.info[..n].copy_from_slice(&text[..n]);
        self.info_len = n;
    }
    /// Program rows' text, `\n` after each line; `rows` lines.
    pub fn set_extra(&mut self, text: &[u8], rows: usize) {
        let n = text.len().min(EXTRA_MAX);
        self.extra[..n].copy_from_slice(&text[..n]);
        self.extra_len = n;
        self.extra_rows = rows;
        let (_, keys) = self.rows();
        self.row = self.row.min((keys + rows).saturating_sub(1));
    }
    fn row_count(&self) -> usize { self.rows().1 + if self.on_privacy() { self.extra_rows } else { 0 } }
    /// The chosen program row, if the choice is past the page's settings.
    pub fn extra_row(&self) -> Option<usize> {
        let (_, keys) = self.rows();
        (self.on_privacy() && self.row >= keys && self.row - keys < self.extra_rows).then(|| self.row - keys)
    }
    pub fn selected_row(&self) -> Option<Row> {
        let (rows, n) = self.rows();
        (self.row < n).then(|| rows[self.row])
    }
    #[cfg(test)]
    pub fn selected(&self) -> Option<&'static Key> { self.selected_row().map(|r| &KEYS[r.key]) }
    pub fn say(&mut self, text: &str) {
        let n = text.len().min(self.status.len());
        self.status[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.status_len = n;
    }
    pub fn next_page(&mut self, forward: bool) {
        let (_, n) = pages();
        self.page = if forward { (self.page + 1) % n } else { (self.page + n - 1) % n };
        self.row = 0;
    }
    pub fn move_row(&mut self, down: bool) {
        let n = self.row_count();
        if n == 0 { self.row = 0; return; }
        self.row = if down { (self.row + 1).min(n - 1) } else { self.row.saturating_sub(1) };
    }
    pub fn type_char(&mut self, c: u8) {
        if self.query_len < QUERY_MAX && c.is_ascii_graphic() || c == b' ' && self.query_len > 0 && self.query_len < QUERY_MAX {
            self.query[self.query_len] = c;
            self.query_len += 1;
            self.row = 0;
        }
    }
    pub fn backspace(&mut self) { self.query_len = self.query_len.saturating_sub(1); self.row = 0; }
    pub fn clear_search(&mut self) { self.query_len = 0; self.row = 0; }
    /// Ctrl+P: start typing a new lock password.
    pub fn start_password(&mut self) { self.entry = Some(Entry::new(EntryKind::LockPassword)); }
    /// Start encrypting `/home` (`home_lock::SETUP`) with an 8+ char passphrase.
    pub fn start_home_encrypt(&mut self) { self.entry = Some(Entry::new(EntryKind::HomeEncrypt)); }
    /// Start changing `/home`'s encryption passphrase (`home_lock::CHANGE`: old -> new -> confirm).
    pub fn start_home_change(&mut self) { self.entry = Some(Entry::new(EntryKind::HomeChange)); }
    pub fn entering(&self) -> bool { self.entry.is_some() }
    /// A key while typing a password: a character, Backspace (8), Esc (27) or Enter (13).
    pub fn password_key(&mut self, c: u8) -> Change {
        let Some(e) = self.entry.as_mut() else { return Change::None };
        match c {
            27 => { e.wipe(); self.entry = None; self.say("Password not changed."); }
            8 => e.len = e.len.saturating_sub(1),
            13 if e.len == 0 => self.say("Type at least one character."),
            13 if e.kind == EntryKind::HomeChange && e.stage == 0 => {
                e.old = e.typed;
                e.old_len = e.len;
                e.typed = [0; 64];
                e.len = 0;
                e.stage = 1;
            }
            13 if matches!(e.kind, EntryKind::HomeEncrypt | EntryKind::HomeChange) && !e.confirming && e.len < 8 => {
                self.say("Home encryption passphrase must be at least 8 characters.");
            }
            13 if !e.confirming => {
                e.first = e.typed;
                e.first_len = e.len;
                e.typed = [0; 64];
                e.len = 0;
                e.confirming = true;
                e.stage += 1;
            }
            13 => {
                let same = e.len == e.first_len && e.typed[..e.len] == e.first[..e.len];
                let out = (e.typed, e.len);
                let old = (e.old, e.old_len);
                let kind = e.kind;
                e.wipe();
                self.entry = None;
                if same {
                    return match kind {
                        EntryKind::LockPassword => Change::Password(out.0, out.1),
                        EntryKind::HomeEncrypt => Change::HomeEncrypt(out.0, out.1),
                        EntryKind::HomeChange => Change::HomeChange {
                            old: old.0,
                            old_len: old.1,
                            new: out.0,
                            new_len: out.1,
                        },
                    };
                }
                self.say("The two passwords differ. Try again.");
            }
            c if (0x20..0x7F).contains(&c) && e.len < 64 => { e.typed[e.len] = c; e.len += 1; }
            _ => {}
        }
        Change::None
    }
    /// Left/Right (or Enter, as Right) on the chosen row.
    /// On a set's item, Right puts the item in and Left takes it out.
    pub fn step(&self, forward: bool, big: bool) -> Change {
        let Some(row) = self.selected_row() else { return Change::None };
        let k = &KEYS[row.key];
        let v = if k.id == sex_config::id::STARTUP {
            self.values.effective_startup_mask()
        } else {
            self.values.value(k.id)
        };
        match row.item {
            Some(i) => Change::Set(k.id, if forward { v | 1 << i } else { v & !(1 << i) }),
            None => Change::Set(k.id, step_value(k, v, forward, big)),
        }
    }
}

fn has(hay: &str, query: &[u8]) -> bool { hay.as_bytes().windows(query.len()).any(|w| w.eq_ignore_ascii_case(query)) }
/// Case-insensitive substring of the label or the TOML name.
fn matches(k: &Key, query: &[u8]) -> bool { has(k.label, query) || has(k.name, query) }

/// The value one step from `v`, staying in range.
pub fn step_value(k: &Key, v: i32, forward: bool, big: bool) -> i32 {
    match k.kind {
        Kind::Bool => 1 - v.clamp(0, 1),
        Kind::Int { min, max } => {
            let span = max - min;
            let unit = if k.name.ends_with("_min") { 1 } else if span >= 500 { 25 } else if span >= 50 { 5 } else { 1 };
            let d = if big { unit * 10 } else { unit };
            (if forward { v.saturating_add(d) } else { v.saturating_sub(d) }).clamp(min, max)
        }
        Kind::Choice(names) => {
            let n = names.len() as i32;
            if forward { (v + 1).rem_euclid(n) } else { (v - 1).rem_euclid(n) }
        }
        Kind::Color => {
            let at = ACCENTS.iter().position(|(_, c)| *c == v);
            let n = ACCENTS.len();
            let i = match (at, forward) { (Some(i), true) => (i + 1) % n, (Some(i), false) => (i + n - 1) % n, (None, _) => 0 };
            ACCENTS[i].1
        }
        // A set changes one item at a time (`Model::step`).
        Kind::Set(_) => v,
    }
}

/// A value as people read it.
pub fn show_value(k: &Key, v: i32, out: &mut [u8; 32]) -> usize {
    let mut w = Out { buf: out, at: 0 };
    match k.kind {
        Kind::Bool => w.put(if v != 0 { "On" } else { "Off" }),
        Kind::Int { .. } => w.int(v),
        Kind::Choice(names) => w.put(names.get(v as usize).copied().unwrap_or("?")),
        Kind::Color => {
            match ACCENTS.iter().find(|(_, c)| *c == v) { Some((name, _)) => w.put(name), None => w.put("Custom") }
            w.put(" #");
            for shift in [20, 16, 12, 8, 4, 0] { w.byte(b"0123456789abcdef"[(v >> shift & 0xF) as usize]); }
        }
        Kind::Set(_) => { w.int(v.count_ones() as i32); w.put(" chosen"); }
    }
    w.at
}

struct Out<'a> { buf: &'a mut [u8], at: usize }
impl Out<'_> {
    fn byte(&mut self, b: u8) { if self.at < self.buf.len() { self.buf[self.at] = b; self.at += 1; } }
    fn put(&mut self, s: &str) { for b in s.bytes() { self.byte(b); } }
    fn int(&mut self, v: i32) {
        if v < 0 { self.byte(b'-'); }
        let mut d = [0u8; 10];
        let mut n = (v as i64).unsigned_abs();
        let mut i = d.len();
        loop { i -= 1; d[i] = b'0' + (n % 10) as u8; n /= 10; if n == 0 { break; } }
        for b in &d[i..] { self.byte(*b); }
    }
}

/// The whole window as text, into `out`; returns its length.
pub fn render(m: &Model, out: &mut [u8]) -> usize {
    let mut w = Out { buf: out, at: 0 };
    w.put("Settings    PgDn/PgUp: pages   type: search   Ctrl+P: lock password   F11: close\n\n");
    if let Some(e) = &m.entry {
        w.put(if e.confirming { "Type the new lock password again: " } else { "New lock password: " });
        for _ in 0..e.len { w.byte(b'*'); }
        w.put("_\n\nEnter: next   Esc: cancel\n");
        for b in &m.status[..m.status_len] { w.byte(*b); }
        return w.at;
    }
    let (pages, n) = pages();
    if m.searching() {
        w.put("Search: ");
        for b in &m.query[..m.query_len] { w.byte(*b); }
        w.put("_   (Esc clears)\n");
    } else {
        for (i, p) in pages[..n].iter().enumerate() {
            if i == m.page { w.put("["); w.put(page_title(p)); w.put("] "); } else { w.put(page_title(p)); w.put("  "); }
        }
        w.byte(b'\n');
    }
    w.put("------------------------------------------------------------\n");
    if !m.searching() { w.put(page_note(pages[m.page])); }
    let (rows, count) = m.rows();
    if count == 0 && m.info_page().is_none() { w.put("  Nothing matches.\n"); }
    for (r, row) in rows[..count].iter().enumerate() {
        let k = &KEYS[row.key];
        w.put(if r == m.row { "> " } else { "  " });
        let start = w.at;
        w.put(&k.label[..k.label.len().min(38)]);
        let mut value = [0u8; 32];
        let len = match (row.item, k.kind) {
            (Some(i), Kind::Set(names)) => {
                w.put(": ");
                w.put(names[i as usize]);
                let on = m.values.holds(k.id, i as usize);
                value[..3].copy_from_slice(if on { b"Yes" } else { b"No " });
                if on { 3 } else { 2 }
            }
            _ => show_value(k, m.values.value(k.id), &mut value),
        };
        for _ in w.at - start..40 { w.byte(b' '); }
        if r == m.row { w.put("< "); }
        for b in &value[..len] { w.byte(*b); }
        if r == m.row { w.put(" >"); }
        w.byte(b'\n');
    }
    if m.on_privacy() {
        w.put("\n  Programs: Left takes a grant away, Right gives it. A change applies from the program's next run.\n");
        if m.extra_rows == 0 { w.put("  No grafted program asks for anything.\n"); }
        for (r, line) in m.extra[..m.extra_len].split(|b| *b == b'\n').take(m.extra_rows).enumerate() {
            let chosen = m.extra_row() == Some(r);
            w.put(if chosen { "> " } else { "  " });
            for b in line { w.byte(*b); }
            if chosen { w.put(" <>"); }
            w.byte(b'\n');
        }
    }
    if m.info_page().is_some() {
        if count > 0 { w.put("\n"); }
        for b in &m.info[..m.info_len] { w.byte(*b); }
    }
    w.put("------------------------------------------------------------\n");
    w.put("Up/Down: choose   Left/Right: change   Shift: bigger steps\n");
    for b in &m.status[..m.status_len] { w.byte(*b); }
    w.at
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_config::id;

    #[test]
    fn pages_follow_the_schema() {
        let (p, n) = pages();
        assert_eq!(&p[..n], &["appearance", "desktop", "display", "keyboard", "pointer", "sound", "time", "session", "accessibility", "setup", "open", "startup", "shortcuts", "notifications", "privacy", "bluetooth", "locale", "updates", "storage"]);
    }

    #[test]
    fn steps_stay_in_range() {
        let night = sex_config::key(id::NIGHT_LIGHT).unwrap();
        assert_eq!(step_value(night, 3, true, false), 3);
        assert_eq!(step_value(night, 0, false, false), 0);
        let delay = sex_config::key(id::REPEAT_DELAY).unwrap();
        assert_eq!(step_value(delay, 400, true, false), 425);
        assert_eq!(step_value(delay, 400, false, true), 150);
        let wall = sex_config::key(id::WALLPAPER).unwrap();
        assert_eq!(step_value(wall, 0, false, false), sex_config::WALLPAPERS.len() as i32 - 1, "choices wrap");
        let accent = sex_config::key(id::ACCENT).unwrap();
        assert_eq!(step_value(accent, 0x3D7EFF, true, false), 0x14B8A6);
        assert_eq!(step_value(accent, 0x123456, true, false), 0xD6336C, "custom goes to the first");
        for k in KEYS {
            for v in [k.default, step_value(k, k.default, true, true), step_value(k, k.default, false, true)] {
                assert!(k.accepts(v), "{} {}", k.name, v);
            }
        }
    }

    #[test]
    fn search_finds_across_pages_and_selects() {
        let mut m = Model::new(Config::new());
        for c in b"repeat" { m.type_char(*c); }
        let (rows, n) = m.rows();
        assert_eq!(n, 2);
        assert_eq!(KEYS[rows[0].key].id, id::REPEAT_DELAY);
        m.move_row(true);
        m.move_row(true);
        assert_eq!(m.selected().unwrap().id, id::REPEAT_RATE);
        match m.step(true, false) { Change::Set(k, v) => assert_eq!((k, v), (id::REPEAT_RATE, 30)), _ => panic!() }
        m.clear_search();
        for c in b"zzz" { m.type_char(*c); }
        assert!(m.selected().is_none());
        let mut buf = [0u8; 4096];
        let n = render(&m, &mut buf);
        assert!(core::str::from_utf8(&buf[..n]).unwrap().contains("Nothing matches."));
    }

    #[test]
    fn password_typed_twice() {
        let mut m = Model::new(Config::new());
        m.start_password();
        for c in b"s3cret" { m.password_key(*c); }
        m.password_key(8);
        m.password_key(b't');
        assert!(matches!(m.password_key(13), Change::None));
        let mut buf = [0u8; 4096];
        let n = render(&m, &mut buf);
        assert!(core::str::from_utf8(&buf[..n]).unwrap().contains("Type the new lock password again: _"));
        for c in b"s3cret" { m.password_key(*c); }
        match m.password_key(13) { Change::Password(p, n) => assert_eq!(&p[..n], b"s3cret"), _ => panic!("no password") }
        assert!(!m.entering());
        m.start_password();
        for c in b"a" { m.password_key(*c); }
        m.password_key(13);
        for c in b"b" { m.password_key(*c); }
        assert!(matches!(m.password_key(13), Change::None));
        assert!(core::str::from_utf8(&m.status[..m.status_len]).unwrap().contains("differ"));
        m.start_password();
        assert!(matches!(m.password_key(13), Change::None), "empty refused");
        m.password_key(27);
        assert!(!m.entering());

        // Home encryption enforces >= 8 chars and emits Change::HomeEncrypt.
        m.start_home_encrypt();
        for c in b"short" { m.password_key(*c); }
        assert!(matches!(m.password_key(13), Change::None));
        assert!(m.entering());
        for c in b"123" { m.password_key(*c); }
        assert!(matches!(m.password_key(13), Change::None));
        for c in b"short123" { m.password_key(*c); }
        match m.password_key(13) {
            Change::HomeEncrypt(p, n) => assert_eq!(&p[..n], b"short123"),
            _ => panic!("expected Change::HomeEncrypt"),
        }

        // Home key change collects old, new (>= 8), confirm -> Change::HomeChange.
        m.start_home_change();
        for c in b"oldpass1" { m.password_key(*c); }
        assert!(matches!(m.password_key(13), Change::None));
        for c in b"newpass9" { m.password_key(*c); }
        assert!(matches!(m.password_key(13), Change::None));
        for c in b"newpass9" { m.password_key(*c); }
        match m.password_key(13) {
            Change::HomeChange { old, old_len, new, new_len } => {
                assert_eq!((&old[..old_len], &new[..new_len]), (&b"oldpass1"[..], &b"newpass9"[..]));
            }
            _ => panic!("expected Change::HomeChange"),
        }
    }

    #[test]
    fn render_shows_the_page_and_the_choice() {
        let mut values = Config::new();
        values.set(id::WALLPAPER, 1).unwrap();
        let mut m = Model::new(values);
        m.next_page(true);
        m.say("Saved.");
        let mut buf = [0u8; 4096];
        let n = render(&m, &mut buf);
        let text = core::str::from_utf8(&buf[..n]).unwrap();
        assert!(text.contains("[Desktop]"), "{text}");
        assert!(text.contains("> Wallpaper"));
        assert!(text.contains("< dusk >"));
        assert!(text.ends_with("Saved."));
        m.next_page(false);
        m.next_page(false);
        assert_eq!(pages().0[m.page], "storage");
    }

    #[test]
    fn updates_and_storage_show_files_lines_without_rows() {
        let mut m = Model::new(Config::new());
        go(&mut m, "updates");
        assert_eq!((m.rows().1, m.info_page()), (0, Some("updates")));
        m.set_info(b"  Running from system slot A.\n");
        let t = text(&m);
        assert!(t.contains("[Updates]") && t.contains("Running from system slot A.") && !t.contains("Nothing matches"), "{t}");
        m.move_row(true);
        assert!(matches!(m.step(true, false), Change::None), "nothing to change");
        go(&mut m, "storage");
        assert!(text(&m).contains("[Storage]"));
        for c in b"slot" { m.type_char(*c); }
        assert!(m.info_page().is_none() && !text(&m).contains("Running from"));
    }

    fn go(m: &mut Model, section: &str) { while pages().0[m.page] != section { m.next_page(true); } }
    fn text(m: &Model) -> String { let mut buf = [0u8; 8192]; let n = render(m, &mut buf); String::from_utf8_lossy(&buf[..n]).into_owned() }

    #[test]
    fn startup_and_notification_pages_have_a_row_per_program() {
        let mut m = Model::new(Config::new());
        go(&mut m, "startup");
        let (rows, n) = m.rows();
        assert_eq!(n, sex_config::PROGRAMS.len());
        assert_eq!(rows[2], Row { key: rows[0].key, item: Some(2) });
        let base = sex_config::DEFAULT_STARTUP_MASK;
        let tether_idx = sex_config::program_index(b"tether").unwrap();
        let spindle_idx = sex_config::program_index(b"spindle").unwrap();
        assert!(m.values.holds(id::STARTUP, tether_idx));
        assert!(m.values.holds(id::STARTUP, spindle_idx));
        m.move_row(true); m.move_row(true);
        assert!(text(&m).contains("> Start at login: mesh"), "{}", text(&m));
        let Change::Set(k, v) = m.step(true, false) else { panic!() };
        assert_eq!((k, v), (id::STARTUP, base | 4));
        m.values.set(k, v).unwrap();
        assert!(text(&m).contains("< Yes >"));
        let Change::Set(k2, v2) = m.step(false, false) else { panic!() };
        assert_eq!((k2, v2), (id::STARTUP, base));
        m.values.set(k2, v2).unwrap();
        // Unticking tether and spindle removes them from the startup mask once customized.
        m.values.set(id::STARTUP_CUSTOMIZED, 1).unwrap();
        m.row = tether_idx;
        let Change::Set(kt, vt) = m.step(false, false) else { panic!() };
        assert_eq!((kt, vt), (id::STARTUP, base & !(1 << tether_idx)));
        m.values.set(kt, vt).unwrap();
        m.row = spindle_idx;
        let Change::Set(ks, vs) = m.step(false, false) else { panic!() };
        assert_eq!((ks, vs), (id::STARTUP, 0));
        // Legacy disk with `programs = []` and `customized = 0` still shows tether & spindle ON,
        // and stepping spindle off produces tether-only (not 0).
        let mut legacy = Config::new();
        assert_eq!(legacy.read(b"[startup]\nprograms = []\n").invalid, 0);
        let mut ml = Model::new(legacy);
        go(&mut ml, "startup");
        assert!(ml.values.holds(id::STARTUP, tether_idx));
        assert!(ml.values.holds(id::STARTUP, spindle_idx));
        ml.row = spindle_idx;
        let Change::Set(lk, lv) = ml.step(false, false) else { panic!() };
        assert_eq!((lk, lv), (id::STARTUP, 1 << tether_idx));
        go(&mut m, "notifications");
        m.move_row(true); m.move_row(true); m.move_row(true);
        assert!(matches!(m.step(true, false), Change::Set(id::NOTIFY_HIDDEN, 8)), "abacus is fourth");
        // Search finds one program's rows on both pages.
        m.clear_search();
        for c in b"abacus" { m.type_char(*c); }
        let (rows, n) = m.rows();
        assert_eq!((n, KEYS[rows[0].key].id, KEYS[rows[1].key].id), (2, id::STARTUP, id::NOTIFY_HIDDEN));
    }

    #[test]
    fn shortcuts_and_about() {
        let mut m = Model::new(Config::new());
        go(&mut m, "shortcuts");
        assert_eq!(m.selected().unwrap().id, id::SHORTCUT_LAUNCHER);
        assert!(text(&m).contains("< default >"));
        assert!(matches!(m.step(true, false), Change::Set(id::SHORTCUT_LAUNCHER, 1)));
        go(&mut m, "setup");
        m.set_info(b"  Processor: 4 cores\n");
        assert!(m.info_page() == Some(ABOUT) && text(&m).contains("[About]") && text(&m).contains("Processor: 4 cores"));
        m.next_page(true);
        assert!(!text(&m).contains("Processor"));
    }

    #[test]
    fn privacy_page_has_program_rows() {
        let mut m = Model::new(Config::new());
        go(&mut m, "privacy");
        assert!(m.on_privacy());
        let mut buf = [0u8; 4096];
        let n = render(&m, &mut buf);
        assert!(core::str::from_utf8(&buf[..n]).unwrap().contains("No grafted program asks for anything."));
        m.set_extra(b"chello  network  allowed\nchello  microphone  not asked yet\n", 2);
        // Two settings (first-run answers), then two program rows.
        assert_eq!(m.selected().unwrap().id, id::FIRST_RUN_NETWORK);
        for _ in 0..5 { m.move_row(true); }
        assert_eq!((m.row, m.extra_row(), m.selected().is_none()), (3, Some(1), true));
        assert!(matches!(m.step(true, false), Change::None));
        m.move_row(false);
        let n = render(&m, &mut buf);
        let text = core::str::from_utf8(&buf[..n]).unwrap();
        assert!(text.contains("[Privacy and grants]"), "{text}");
        assert!(text.contains("> chello  network  allowed <>"), "{text}");
        // Fewer rows later: the choice stays on the page.
        m.set_extra(b"", 0);
        assert_eq!((m.row, m.extra_row()), (1, None));
        // Search hides program rows.
        m.type_char(b'z');
        assert!(!m.on_privacy());
    }

    #[test]
    fn system_theme_selector_covers_all_five_themes() {
        let labels: [&str; 5] = [
            SystemTheme::ALL[0].label(),
            SystemTheme::ALL[1].label(),
            SystemTheme::ALL[2].label(),
            SystemTheme::ALL[3].label(),
            SystemTheme::ALL[4].label(),
        ];
        assert_eq!(labels, ["Noir", "Alabaster", "Nord", "Tokyo Night", "Rose Pine"]);
        assert_eq!(SystemTheme::from_name("tokyo-night"), Some(SystemTheme::TokyoNight));
        assert_eq!(SystemTheme::from_name("Rose Pine"), Some(SystemTheme::RosePine));
        assert!(SystemTheme::Alabaster.is_light());
        assert!(!SystemTheme::Noir.is_light());

        let mut m = Model::new(Config::new());
        assert_eq!(m.theme, SystemTheme::Noir);
        assert_eq!(m.cycle_theme(true), SystemTheme::Alabaster);
        assert_eq!(m.values.value(id::THEME), 1);
        assert_eq!(m.cycle_theme(true), SystemTheme::Nord);
        assert_eq!(m.values.value(id::THEME), 0);
        assert_eq!(m.cycle_theme(true), SystemTheme::TokyoNight);
        assert_eq!(m.cycle_theme(true), SystemTheme::RosePine);
        assert_eq!(m.cycle_theme(true), SystemTheme::Noir);
        assert_eq!(m.cycle_theme(false), SystemTheme::RosePine);
    }

    #[test]
    fn trackpad_profile_exposes_all_five_controls_and_syncs_config() {
        let mut m = Model::new(Config::new());
        assert!(m.trackpad.palm_rejection);
        m.trackpad.natural_scroll = false;
        m.trackpad.inertial_glide = false;
        m.trackpad.three_finger_space_swipe = true;
        m.trackpad.palm_rejection = true;
        m.trackpad.set_pointer_speed(99);
        assert_eq!(m.trackpad.pointer_speed, TrackpadProfile::SPEED_MAX);
        m.trackpad.set_pointer_speed(14);
        m.sync_trackpad();
        assert_eq!(m.values.value(id::NATURAL_SCROLL), 0);
        assert_eq!(m.values.value(id::TRACKPAD_ACCEL), 0);
        assert_eq!(m.values.value(id::GESTURES), 1);
        assert_eq!(m.values.value(id::TRACKPAD_SPEED), 14);
    }

    #[test]
    fn live_config_publisher_commits_atomic_epochs_and_notifies_consumers() {
        use sex_config::shared_arena::{section_bit, SYS_NOTIFY_OP_SIGNAL, SYS_NOTIFY_SYSCALL};

        let publisher = LiveConfigPublisher::new().expect("publisher init");
        let mut shell = LiveConfigConsumer::subscribe(publisher.arena(), 1).expect("shell");
        let mut spindle = LiveConfigConsumer::subscribe(publisher.arena(), 4).expect("spindle");
        let expected_mask = notify_bit(1) | notify_bit(4);

        assert_eq!(shell.seen_epoch(), 0);
        assert!(!shell.has_pending_notify());
        assert_eq!(shell.get(id::NIGHT_LIGHT).unwrap(), Some(0));
        assert_eq!(publisher.ro_view().unwrap().pku_key(), PKU_DEFAULT_CONFIG_KEY);

        // Single-key live commit advances epoch to 1 and latches SYS_NOTIFY bits.
        let r1 = publisher.commit_setting(id::NIGHT_LIGHT, 2).unwrap();
        assert_eq!(r1.epoch, 1);
        assert_eq!(r1.changed_keys, 1);
        assert_eq!(r1.changed_section_mask, section_bit::DESKTOP);
        assert_eq!(r1.wake_mask, expected_mask);
        let dispatch = r1.notify_dispatch().expect("SYS_NOTIFY dispatch");
        assert_eq!(dispatch.syscall_nr, SYS_NOTIFY_SYSCALL);
        assert_eq!(dispatch.op, SYS_NOTIFY_OP_SIGNAL);
        assert_eq!(dispatch.wake_mask, expected_mask);
        assert_eq!(dispatch.epoch, 1);

        assert!(shell.has_pending_notify());
        assert!(shell.has_updates());
        assert_eq!(shell.poll_update().unwrap(), Some((1, section_bit::DESKTOP)));
        assert!(!shell.has_pending_notify());
        assert_eq!(shell.get(id::NIGHT_LIGHT).unwrap(), Some(2));
        assert!(spindle.has_pending_notify());
        assert_eq!(spindle.poll_update().unwrap(), Some((1, section_bit::DESKTOP)));
        assert_eq!(publisher.pending_notify_mask(), 0);

        // Re-committing identical value suppresses spurious SYS_NOTIFY wakeups.
        let r2 = publisher.commit_setting(id::NIGHT_LIGHT, 2).unwrap();
        assert_eq!(r2.epoch, 2);
        assert_eq!(r2.changed_keys, 0);
        assert_eq!(r2.wake_mask, 0);
        assert_eq!(r2.notify_dispatch(), None);
        assert!(!shell.has_pending_notify());

        // Atomic multi-key batch commit updates all keys in one epoch.
        let r3 = publisher
            .commit_batch(&[
                (id::THEME, 1),
                (id::ACCENT, 0x3D7EFF),
                (id::ANIMATIONS, 0),
                (id::STARTUP_CUSTOMIZED, 1),
                (id::STARTUP, 0),
            ])
            .unwrap();
        assert_eq!(r3.epoch, 3);
        assert_eq!(r3.changed_keys, 5);
        assert_eq!(
            r3.changed_section_mask,
            section_bit::APPEARANCE | section_bit::STARTUP
        );
        assert_eq!(
            shell.poll_update().unwrap(),
            Some((3, section_bit::APPEARANCE | section_bit::STARTUP))
        );
        let batch = shell
            .read_batch([id::THEME, id::ACCENT, id::ANIMATIONS])
            .unwrap();
        assert_eq!(batch.epoch, 3);
        assert_eq!(batch.values, [Some(1), Some(0x3D7EFF), Some(0)]);
        assert_eq!(shell.view().unwrap().effective_startup_mask(), 0);

        // Single writer-side TOML parse projects cleanly to zero-parse consumers.
        let toml = b"[desktop]\nwallpaper = \"ocean\"\n[sound]\nvolume = 42\n";
        let (report, r4) = publisher.publish_toml_once(toml).unwrap();
        assert_eq!(report.taken, 2);
        assert_eq!(r4.epoch, 4);
        assert_eq!(spindle.poll_update().unwrap().map(|(e, _)| e), Some(4));
        let (snap, snap_epoch, _retries) = spindle.snapshot_config().unwrap();
        assert_eq!(snap_epoch, 4);
        assert_eq!(snap.choice(id::WALLPAPER), Some("ocean"));
        assert_eq!(snap.value(id::VOLUME), 42);
    }

    #[test]
    fn live_config_publisher_concurrent_readers_never_tear_batches() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};
        use std::thread;

        let arena = Arc::new(SharedConfigArena::new(PKU_DEFAULT_CONFIG_KEY).unwrap());
        // Seed cohort A: Theme=0 (Light), Accent=0xD6336C, Animations=1
        LiveConfigPublisher::commit_batch_to_arena(
            &arena,
            &[(id::THEME, 0), (id::ACCENT, 0xD6336C), (id::ANIMATIONS, 1)],
        )
        .unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for slot in 0..3u32 {
            let a = Arc::clone(&arena);
            let done_flag = Arc::clone(&done);
            let ready_bar = Arc::clone(&ready);
            handles.push(thread::spawn(move || {
                let mut consumer = LiveConfigConsumer::subscribe(&a, slot).unwrap();
                ready_bar.wait();
                let mut last_epoch = 0u64;
                let mut reads = 0u64;
                while !done_flag.load(Ordering::Acquire) || reads < 100 {
                    match consumer.read_batch([id::THEME, id::ACCENT, id::ANIMATIONS]) {
                        Ok(batch) => {
                            assert!(batch.epoch >= last_epoch);
                            last_epoch = batch.epoch;
                            match (batch.values[0], batch.values[1], batch.values[2]) {
                                (Some(0), Some(0xD6336C), Some(1))
                                | (Some(1), Some(0x3D7EFF), Some(0)) => {}
                                other => panic!("torn batch at epoch {}: {:?}", batch.epoch, other),
                            }
                            reads += 1;
                        }
                        Err(ArenaReadError::SeqlockContended) => thread::yield_now(),
                        Err(other) => panic!("unexpected arena read error: {other:?}"),
                    }
                    match consumer.poll_update() {
                        Ok(_) | Err(ArenaReadError::SeqlockContended) => {}
                        Err(other) => panic!("unexpected poll_update error: {other:?}"),
                    }
                }
                assert!(consumer.view().unwrap().verify_integrity().is_ok());
                consumer.unsubscribe();
            }));
        }

        ready.wait();
        for step in 2..=200u64 {
            let pairs = if step % 2 == 0 {
                [(id::THEME, 1), (id::ACCENT, 0x3D7EFF), (id::ANIMATIONS, 0)]
            } else {
                [(id::THEME, 0), (id::ACCENT, 0xD6336C), (id::ANIMATIONS, 1)]
            };
            let receipt = LiveConfigPublisher::commit_batch_to_arena(&arena, &pairs).unwrap();
            assert_eq!(receipt.epoch, step);
        }
        done.store(true, Ordering::Release);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(arena.epoch(), 200);
    }

    #[test]
    fn live_language_switch_leaves_keyboard_layout_untouched() {
        let mut m = Model::new(Config::new());
        let initial_layout = m.values.value(id::LAYOUT);
        go(&mut m, "language");
        assert_eq!(m.selected().unwrap().id, id::LANGUAGE);
        for _ in 0..5 {
            assert!(matches!(m.step(true, false), Change::Set(id::LANGUAGE, _)));
            assert_eq!(
                m.values.value(id::LAYOUT),
                initial_layout,
                "stepping locale.language must never mutate keyboard.layout"
            );
        }
    }
}
