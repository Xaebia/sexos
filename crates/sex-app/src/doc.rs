// SPDX-License-Identifier: GPL-3.0-only
//! What every document program does the same way: KDE Plasma's file shortcuts, Save,
//! Save As and Open through Loom (the system file dialog, [`crate::files::pick`]), and
//! the question a window with unsaved changes asks before it closes.
//!
//! A program keeps its own document and its own drawing; this module only decides. The
//! usual shape:
//!
//! ```ignore
//! match doc::command(key) {
//!     Some(doc::Command::Save) => match doc::save_target(window, current.as_deref(), b"Untitled.txt") { .. },
//!     Some(doc::Command::SaveAs) => match doc::save_as_target(window, b"Untitled.txt") { .. },
//!     Some(doc::Command::Open) => if dirty { ask = Some(doc::Unsaved::Pending(Then::Open)) } else { .. },
//!     ..
//! }
//! ```
//!
//! On `Event::Close` with unsaved changes the program calls [`decline_close`] and shows
//! the question ([`UNSAVED_TITLE`], [`unsaved_message`], [`UNSAVED_BUTTONS`]); keys go
//! to [`unsaved_key`]. Shell's next Close after a decline is final, as in KDE.
use crate::{files, Window};
use alloc::{format, string::String, vec::Vec};
use sex_pdx::app_key::Key;

/// Set-1 scan codes of the letters the shortcuts use (the US position, as KDE's defaults).
pub mod key {
    pub const ESC: u8 = 0x01;
    pub const ENTER: u8 = 0x1C;
    pub const TAB: u8 = 0x0F;
    pub const N: u8 = 0x31;
    pub const O: u8 = 0x18;
    pub const S: u8 = 0x1F;
    pub const W: u8 = 0x11;
    pub const Q: u8 = 0x10;
    pub const D: u8 = 0x20;
    pub const C: u8 = 0x2E;
    pub const LEFT: u8 = 0x4B;
    pub const RIGHT: u8 = 0x4D;
}

/// A file command, from KDE Plasma's standard shortcuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// Ctrl+N
    New,
    /// Ctrl+O
    Open,
    /// Ctrl+S
    Save,
    /// Ctrl+Shift+S
    SaveAs,
    /// Ctrl+W: close the document (the window, for one-document programs).
    Close,
    /// Ctrl+Q
    Quit,
}

/// The file command `k` is, if any.
pub fn command(k: Key) -> Option<Command> {
    if !k.control || k.alt { return None; }
    Some(match (k.code, k.shift) {
        (key::S, true) => Command::SaveAs,
        (key::S, false) => Command::Save,
        (key::O, false) => Command::Open,
        (key::N, false) => Command::New,
        (key::W, false) => Command::Close,
        (key::Q, false) => Command::Quit,
        _ => return None,
    })
}

/// Where Ctrl+S writes: the document's own file when it has one the person chose,
/// otherwise wherever they choose now in the Save As dialog.
pub fn save_target(window: &mut Window, current: Option<&[u8]>, suggestion: &[u8]) -> Result<Vec<u8>, files::Error> {
    match current {
        Some(path) if !path.is_empty() => Ok(path.to_vec()),
        _ => save_as_target(window, suggestion),
    }
}

/// Ctrl+Shift+S: Loom's Save As dialog, with `suggestion` (a name, no folder) filled in.
/// The answer is a path this run may now write (`@/...`). Err when cancelled or invalid grant.
pub fn save_as_target(window: &mut Window, suggestion: &[u8]) -> Result<Vec<u8>, files::Error> {
    let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
    let picked = files::pick(window, files::Pick::Save, suggestion, &mut out)?;
    validate_picked_grant(picked, true, false)
}

/// Ctrl+O: Loom's Open dialog. The answer is a path this run may now read and write.
pub fn open_target(window: &mut Window) -> Result<Vec<u8>, files::Error> {
    let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
    let picked = files::pick(window, files::Pick::Open, b"", &mut out)?;
    validate_picked_grant(picked, true, false)
}

/// Validates a Collar `@/canonical/path` grant returned by Loom's FileChooser portal.
pub fn validate_picked_grant(token: &[u8], writable: bool, is_dir: bool) -> Result<Vec<u8>, files::Error> {
    sex_pdx::file_chooser::CollarGrantToken::new(token, 1, writable, is_dir)
        .map(|g| g.as_bytes().to_vec())
        .ok_or(sex_pdx::fs::DENIED)
}

/// The last part of a path, for titles and the Save As suggestion.
pub fn file_name(path: &[u8]) -> &[u8] { path.rsplit(|b| *b == b'/').next().unwrap_or(path) }

/// The person's light or dark theme, for drawing the unsaved-changes card to match it.
pub fn theme() -> sex_theme::Tokens { crate::settings::theme() }

static CLOSE_CONFIRMED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Remembers the kind of the newest close request (`app_lifecycle::CLOSE_ASK` or `CLOSE_CONFIRMED`).
pub(crate) fn note_close(kind: u64) {
    CLOSE_CONFIRMED.store(kind == sex_pdx::app_lifecycle::CLOSE_CONFIRMED, core::sync::atomic::Ordering::Relaxed);
}
/// Whether the newest [`crate::Event::Close`] is one to ignore: the program already asked
/// about unsaved changes (`declined`) and Shell only repeated its first, asking close.
/// Shell sends a close again until it hears the decline, so a repeat can arrive while the
/// question is on screen; only a close the person confirmed (their second Close) is final.
/// Treating the repeat as final quit the program under its own dialog (x17 image 381).
///
/// A confirmed close can be a repeat too: after the person pressed Cancel on an earlier
/// question, Shell still sends the next close as confirmed, and its resends of that one
/// may arrive just after the program declined it again. A close within
/// [`REPEAT_WINDOW_MS`] of the decline is therefore always a repeat.
pub fn close_repeat(declined: bool) -> bool {
    use core::sync::atomic::Ordering::Relaxed;
    let just_declined = sex_pdx::get_ticks().saturating_sub(DECLINED_AT.load(Relaxed)) < REPEAT_WINDOW_MS;
    declined && (!CLOSE_CONFIRMED.load(Relaxed) || just_declined)
}
/// How soon after a decline another close still counts as Shell's resend.
pub const REPEAT_WINDOW_MS: u64 = 700;
static DECLINED_AT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Shell asked to close while there are unsaved changes: keep the window open this once
/// (the person's next Close is final) so the program can ask.
pub fn decline_close(window: &Window) {
    DECLINED_AT.store(sex_pdx::get_ticks(), core::sync::atomic::Ordering::Relaxed);
    for _ in 0..200 {
        match sex_pdx::pdx_call_checked(sex_pdx::SLOT_SHELL, sex_pdx::app_lifecycle::OP_APP_CLOSE_DECLINED,
            window.target as u64, window.task as u64, sex_pdx::app_lifecycle::DECLINE_UNSAVED) {
            Err(sex_pdx::ERR_SERVICE_NOT_READY) => sex_pdx::sys_yield(),
            _ => return,
        }
    }
}

/// The person's answer to the unsaved-changes question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer { Save, Discard, Cancel }

/// The question's title, message and buttons, worded as KDE's.
pub const UNSAVED_TITLE: &str = "Close Document";
pub fn unsaved_message(name: &str) -> String {
    format!("The document \u{201C}{name}\u{201D} has been modified.\nDo you want to save your changes or discard them?")
}
/// Left to right, the default (Save) last as KDE draws it.
pub const UNSAVED_BUTTONS: [(&str, Answer); 3] = [("Discard", Answer::Discard), ("Cancel", Answer::Cancel), ("Save", Answer::Save)];

/// A key while the question is up: Enter or Ctrl+S saves, Esc cancels, Ctrl+D or Alt+D
/// discards (KDE's accelerator), and the letters S, D, C on their own.
pub fn unsaved_key(k: Key) -> Option<Answer> {
    match k.code {
        key::ENTER => Some(Answer::Save),
        key::ESC => Some(Answer::Cancel),
        key::S => Some(Answer::Save),
        key::D => Some(Answer::Discard),
        key::C if !k.control => Some(Answer::Cancel),
        _ => None,
    }
}

/// Whether documents save changes on their own (autosave, with revision history keeping
/// what each save replaces). On by default; Tatami's Documents switch comes with the
/// Versions browser.
pub fn autosave_on() -> bool { true }

/// When a document program should autosave: `IDLE_MS` after the last edit, or
/// `MAX_MS` after the first unsaved edit while editing goes on. Only documents that
/// already have a file save themselves; an untitled one waits for Save As. Save with
/// `files::save_document(.., files::Saved::Auto)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Autosave { seen: Option<(u64, u64, u64)> }
impl Autosave {
    pub const IDLE_MS: u64 = 2_000;
    pub const MAX_MS: u64 = 30_000;
    pub const fn new() -> Self { Self { seen: None } }
    /// `version` changes with every edit; `dirty` says the document differs from its
    /// file; `now` in milliseconds. True when it should save now.
    pub fn due(&mut self, now: u64, version: u64, dirty: bool) -> bool {
        if !dirty || !autosave_on() { self.seen = None; return false; }
        let (at, first) = match self.seen { Some((v, at, first)) if v == version => (at, first), Some((_, _, first)) => (now, first), None => (now, now) };
        self.seen = Some((version, at, first));
        now.saturating_sub(at) >= Self::IDLE_MS || now.saturating_sub(first) >= Self::MAX_MS
    }
    /// After any save (by hand or auto); a failed autosave calls this too so it waits for
    /// the next rest instead of trying every frame.
    pub fn saved(&mut self) { self.seen = None; }
}
