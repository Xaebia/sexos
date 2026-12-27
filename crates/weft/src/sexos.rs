// SPDX-License-Identifier: GPL-3.0-only
//! Glue to a SexOS program window: Shell's keys and pointer in, pixels out.
//!
//! ```ignore
//! let mut app = weft::sexos::App::open("Abacus", Theme::light(), Strings::new("en"));
//! let ok = app.ui.button(app.ui.root(), "OK");
//! loop { for r in app.next() { if r == Response::Clicked(ok) { /* … */ } } }
//! ```
use alloc::vec::Vec;

use sex_app::{Event as AppEvent, Window};
use sex_pdx::app_pointer::Kind as PKind;

use crate::i18n::Strings;
use crate::input::{Button, Event, Key, Pointer, PointerKind};
use crate::theme::Theme;
use crate::ui::Ui;
use crate::Response;

/// Milliseconds since boot.
pub fn now() -> u64 { sex_pdx::get_ticks() }

/// Shell's event as Weft's; `None` for what Weft has no event for yet (drops and the
/// end of a drag this window started, read with `sex_app::dnd`).
pub fn event(e: AppEvent) -> Option<Event> {
    Some(match e {
        AppEvent::Drop { .. } | AppEvent::DragEnded { .. } | AppEvent::KeyUp(_) | AppEvent::Menu(_) | AppEvent::Hidden(_) | AppEvent::Shown => return None,
        AppEvent::Key(k) => Event::Key(Key { code: k.code, shift: k.shift, control: k.control, text: k.char() }),
        AppEvent::Close => Event::Close,
        AppEvent::Resize { width, height } => Event::Resize { width: width as u32, height: height as u32 },
        AppEvent::Drop { kind, x, y } => Event::Drop { kind, x, y },
        AppEvent::DragEnded { target } => Event::DragEnded { target },
        AppEvent::Pointer(p) => {
            let button = |b: u8| match b { 1 => Button::Middle, 2 => Button::Right, _ => Button::Left };
            let kind = match p.kind {
                PKind::Move => PointerKind::Move,
                PKind::Down { button: b } => PointerKind::Down(button(b)),
                PKind::Up { button: b } => PointerKind::Up(button(b)),
                PKind::Wheel { steps } => PointerKind::Wheel(steps),
                PKind::Leave => PointerKind::Leave,
            };
            Event::Pointer(Pointer { x: p.x as f32, y: p.y as f32, kind })
        }
    })
}

/// A window with a Weft interface.
pub struct App {
    pub window: Window,
    pub ui: Ui,
    /// Frames painted, for gates and logs.
    pub frames: u64,
    /// Tray item and notification events (`sex_app::tray`) taken while waiting; the
    /// program drains them after [`App::next`].
    pub tray: Vec<sex_app::tray::Event>,
    /// The settings generation the theme was last read at, and when to look again.
    settings_seen: Option<u64>,
    theme_look: u64,
    /// The token of the context menu the system shows for this window (0 = none).
    menu_token: u32,
}

impl App {
    pub fn open(title: &str, theme: Theme, strings: Strings) -> App {
        let mut window = Window::open();
        window.title(title.as_bytes());
        // The screen reader gets the tree only if the person turned one on.
        sex_app::a11y::ask();
        let (w, h) = window.size();
        // Settings' theme and accent, so every program matches (`sex_theme`).
        let settings_seen = sex_app::settings::generation().ok();
        // The program's own colour (docs/BRAND.md, App colours), found by its title's first word.
        let mut first = [0u8; 16];
        let word = title.split(|c: char| !c.is_ascii_alphanumeric() && c != '-').next().unwrap_or("");
        let n = word.len().min(first.len());
        for (o, b) in first.iter_mut().zip(word.bytes()) { *o = b.to_ascii_lowercase(); }
        let theme = match core::str::from_utf8(&first[..n]) { Ok(name) if theme.app_accent.is_none() => theme.for_app(name), _ => theme };
        let (t, a) = sex_app::settings::appearance().unwrap_or((0, sex_theme::DEFAULT_ACCENT as i32));
        let hc = sex_app::settings::high_contrast();
        let font_pct = sex_app::settings::font_scale_pct();
        let effective_t = if hc { 2 } else { t };
        let theme = theme.with_settings(effective_t, a).with_font_scale_pct(font_pct);
        sex_icons::set_dark(theme.mode == crate::theme::Mode::Dark);
        let mut ui = Ui::new(w as u32, h as u32, theme, strings);
        // Context menus are the system's (Ruffle): above every window, never clipped.
        ui.set_native_menus(true);
        App { window, ui, frames: 0, tray: Vec::new(), settings_seen, theme_look: now().saturating_add(THEME_LOOK_MS), menu_token: 0 }
    }

    /// Follows a theme, accent, or language change in Settings, looking at most every
    /// [`THEME_LOOK_MS`]. True when the theme or language changed.
    fn follow_settings(&mut self) -> bool {
        if now() < self.theme_look { return false; }
        self.theme_look = now().saturating_add(THEME_LOOK_MS);
        let Ok(g) = sex_app::settings::generation() else { return false };
        if self.settings_seen == Some(g) { return false; }
        self.settings_seen = Some(g);
        let mut changed = false;
        if let Ok(lang_idx) = sex_app::settings::get(sex_app::settings::id::LANGUAGE) {
            if let Some(&tag) = sex_app::settings::schema::LANGUAGES.get(lang_idx.max(0) as usize) {
                if self.ui.strings().language != tag {
                    sex_app::fonts::set_language(tag);
                    self.ui.set_strings(Strings::system(tag));
                    changed = true;
                }
            }
        }
        if let Ok((t, a)) = sex_app::settings::appearance() {
            let hc = sex_app::settings::high_contrast();
            let font_pct = sex_app::settings::font_scale_pct();
            let effective_t = if hc { 2 } else { t };
            let theme = self.ui.theme().clone().with_settings(effective_t, a).with_font_scale_pct(font_pct);
            if theme != *self.ui.theme() {
                sex_pdx::serial_record!("[weft.theme] mode={} accent={:06x} hc={} font_pct={}", effective_t, a as u32 & 0xFF_FFFF, hc as u8, font_pct);
                sex_icons::set_dark(theme.mode == crate::theme::Mode::Dark);
                self.ui.set_theme(theme);
                changed = true;
            }
        }
        changed
    }

    /// Paints if anything changed and shows the pixels.
    pub fn present(&mut self) {
        if !self.ui.needs_paint() { return; }
        let (w, h) = self.ui.size();
        let pixels = self.window.pixels();
        if pixels.len() < (w * h) as usize { return; }
        if self.ui.paint(&mut pixels[..(w * h) as usize]).is_some() {
            self.window.show_pixels(w as usize, h as usize);
            self.frames += 1;
        }
    }

    /// Paints, waits for input or a timer, and returns what the person did (possibly
    /// nothing, after a timer).
    pub fn next(&mut self) -> Vec<Response> { self.next_capped(None) }

    /// Like [`App::next`], but returns after at most `ms` even when nothing happened,
    /// for a program with work of its own between events (a download, a game's clock).
    pub fn next_within(&mut self, ms: u64) -> Vec<Response> { self.next_capped(Some(ms.max(1))) }

    fn next_capped(&mut self, cap: Option<u64>) -> Vec<Response> {
        // A menu the program opened itself (`Ui::popup_menu`) since the last call.
        self.show_menu();
        self.present();
        self.a11y_send();
        let mut wait = self.ui.tick(now());
        if let Some(c) = cap { wait = Some(wait.map_or(c, |w| w.min(c))); }
        // Shell's answer to "is a reader on" arrives with no event of its own: look
        // again now and then while none is, so the tree goes out soon after one starts.
        if sex_app::a11y::asked() && !sex_app::a11y::on() { wait = Some(wait.map_or(A11Y_LOOK_MS, |w| w.min(A11Y_LOOK_MS))); }
        let e = self.wait(wait);
        self.ui.tick(now());
        let mut out = Vec::new();
        if let Some(e) = e {
            self.feed(e, &mut out);
            // Take whatever else is already waiting before painting again.
            for _ in 0..64 {
                let Some(e) = self.window.poll() else { break };
                self.feed(e, &mut out);
            }
        }
        self.show_menu();
        self.present();
        self.a11y_send();
        out
    }

    /// One window event into the interface (menu answers included).
    fn feed(&mut self, e: AppEvent, out: &mut Vec<Response>) {
        if let AppEvent::Menu(m) = e {
            if self.menu_token == 0 || m.token() != self.menu_token { return; }
            self.menu_token = 0;
            match m {
                sex_app::menu::Event::Chosen { id, .. } => {
                    let row = (id as usize).wrapping_sub(1);
                    sex_pdx::serial_record!("[weft.menu] chose={} command={}", id, self.ui.native_command(row).unwrap_or("-"));
                    out.extend(self.ui.native_chosen(row));
                }
                sex_app::menu::Event::Dismissed { .. } => { sex_pdx::serial_record!("[weft.menu] dismissed=1"); self.ui.native_dismissed() }
                sex_app::menu::Event::Refused { .. } => { sex_pdx::serial_record!("[weft.menu] refused=1"); self.ui.native_refused() }
            }
            return;
        }
        if let Some(e) = event(e) { out.extend(self.ui.handle(e)); }
        self.show_menu();
    }

    /// Shows the context menu the interface asked for, through the system.
    fn show_menu(&mut self) {
        let Some(nm) = self.ui.take_native_menu() else { return };
        let m = &mut menu_for(&nm, self.ui.theme());
        if self.menu_token != 0 { let _ = sex_app::menu::close(self.menu_token); }
        self.menu_token = sex_app::menu::show(m);
        sex_pdx::serial_record!("[weft.menu] shown={} rows={} x={} y={}", (self.menu_token != 0) as u8, nm.rows.len(), nm.at.x as i32, nm.at.y as i32);
        if self.menu_token == 0 {
            // No system menu (an older Shell): the window shows its own.
            self.ui.native_refused();
        }
    }

    /// The next window event, or `None` once `ms` passed or a tray event came in
    /// (kept in [`App::tray`]).
    fn wait(&mut self, ms: Option<u64>) -> Option<AppEvent> {
        let end = ms.map(|ms| now().saturating_add(ms.max(1)));
        loop {
            let e = self.window.poll();
            while let Some(t) = sex_app::tray::take() { self.tray.push(t); }
            if e.is_some() || !self.tray.is_empty() { return e; }
            // A new theme repaints at once, as a timer would.
            if self.follow_settings() { return None; }
            let wait = match end {
                Some(end) => { let n = now(); if n >= end { return None; } (end - n).clamp(1, 4) }
                None => 4,
            };
            let _ = sex_pdx::sys_wait_self_ticks(wait);
        }
    }

    /// While a screen reader is on: the whole tree when it starts, then what changed
    /// (`sex_pdx::a11y`). Nothing is built or sent while none is.
    pub fn a11y_send(&mut self) {
        let changed = sex_app::a11y::changed();
        if !sex_app::a11y::on() { return; }
        let update = if changed { Some(self.ui.a11y_tree()) } else { self.ui.a11y_update() };
        if let Some(u) = update {
            let bytes = crate::a11y::encode(&u);
            if !sex_app::a11y::send_update(&bytes) { sex_pdx::serial_record!("[weft.a11y.send.failed] bytes={}", bytes.len()); }
        }
    }

    /// Opens Loom's Open File dialog and validates the returned `@/canonical/path` grant.
    pub fn open_file(&mut self) -> Option<Vec<u8>> {
        sex_app::doc::open_target(&mut self.window).ok()
    }

    /// Opens Loom's Multi-Open FileChooser portal dialog and returns all validated `@/` grants.
    pub fn open_multiple(&mut self) -> Vec<Vec<u8>> {
        let Some(seq) = sex_app::files::start_chooser(
            &self.window,
            sex_pdx::file_chooser::ChooserMode::OpenMultiple,
            b"",
        ) else {
            return self.open_file().into_iter().collect();
        };
        loop {
            if let Some((rseq, _mode, status, tokens)) = sex_app::files::take_chooser_reply() {
                if rseq == seq {
                    if status == sex_pdx::file_chooser::ChooserStatus::Granted {
                        return tokens.into_iter().map(|t| t.as_bytes().to_vec()).collect();
                    }
                    return Vec::new();
                }
            }
            let ev = self.window.next();
            if matches!(ev, sex_app::Event::Close) {
                sex_app::files::cancel_chooser(&self.window, seq);
                return Vec::new();
            }
            if matches!(ev, sex_app::Event::Key(k) if k.code == 0x01 && !k.control && !k.alt) {
                sex_app::files::cancel_chooser(&self.window, seq);
                return Vec::new();
            }
        }
    }

    /// Opens Loom's Save File dialog with `suggested_name` and validates the returned `@/` grant.
    pub fn save_file(&mut self, suggested_name: &[u8]) -> Option<Vec<u8>> {
        sex_app::doc::save_as_target(&mut self.window, suggested_name).ok()
    }

    /// Opens Loom's Folder Picker dialog and validates the returned `@/` directory grant.
    pub fn pick_folder(&mut self) -> Option<Vec<u8>> {
        let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
        let picked = sex_app::files::pick(&mut self.window, sex_app::files::Pick::Folder, b"", &mut out).ok()?;
        sex_app::doc::validate_picked_grant(picked, true, true).ok()
    }
}

/// How often a window looks whether Settings' theme changed (ms).
const THEME_LOOK_MS: u64 = 1000;

/// How often a window looks for Shell's "a reader is on" while none is (ms).
const A11Y_LOOK_MS: u64 = 500;

/// A Weft context menu as the system's (`sex_pdx::ruffle`); row `i` gets id `i + 1`.
pub fn menu_for(nm: &crate::ui::NativeMenu, theme: &Theme) -> sex_app::menu::Menu {
    use sex_app::menu::{Anchor, Menu, TOP};
    let a = nm.at;
    let anchor = if a.w <= 0.0 && a.h <= 0.0 { Anchor::point(a.x as i32, a.y as i32) } else { Anchor::rect(a.x as i32, a.y as i32, a.w.max(1.0) as u32, a.h.max(1.0) as u32) };
    let accent = theme.app_accent.unwrap_or(theme.accent).0 & 0xFF_FFFF;
    let mut m = Menu::new().at(anchor).accent(accent);
    for (i, r) in nm.rows.iter().enumerate() {
        let parent = r.parent.map_or(TOP, |p| p.min(0xFE) as u8);
        if r.separator { m.separator(parent); continue; }
        let id = (i + 1).min(u16::MAX as usize) as u16;
        let row = if r.command.is_none() { m.submenu(parent, &r.label) } else if parent == TOP { m.item(id, &r.label) } else { m.child(parent, id, &r.label) };
        let icon = r.icon.as_deref().map_or(0, sex_pdx::ruffle::icon::by_name);
        let row = row.hint(&r.shortcut).icon(icon).enabled(r.enabled);
        let _ = match r.check { Some(on) => row.checked(on), None => row };
    }
    m
}
