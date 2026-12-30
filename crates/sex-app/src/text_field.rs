// SPDX-License-Identifier: GPL-3.0-only
//! Shared macOS Noir [`RichTextInput`] widget for SexOS pixel-buffer applications (`#![no_std]`).
//!
//! Backs any text well (Tailor, Tether, Settings, Store, etc.) with `RichEditor` + `sex-spell` +
//! Geist Sans/Mono rendering:
//! - Click to place caret, click-and-drag selection, double-click word, triple-click line
//! - Universal `Super` (⌘) and `Ctrl` shortcuts (`A/C/X/V/Z`, `Shift+Z`/`Y`), `Alt` word jump/delete,
//!   `Super+Left/Right` line edges, `Super+Backspace` delete-to-line-start
//! - Red wavy underlines (`#F43F5E`) on misspelled prose (auto-disabled in Code/Password/Url/Terminal)
//! - Dim inline ghost suffix (`rgba(160, 170, 190, 0.45)`) accepted with `Tab` or `Right Arrow`
//! - Optional Space-bar autocorrect with indigo underline (`#6366F1`) and instant 1-`Backspace` revert
//! - Right-click (`button == 2`), `Ctrl + Left-Click`, the Menu key and Shift+F10 open the
//!   system's shared menu (Ruffle, [`crate::menu`]): spelling fixes first, then Cut, Copy,
//!   Paste and Select All. Programs pass [`Event::Menu`] to [`RichTextInput::handle_menu`].
//!   When the Shell has no Ruffle (an older system) the in-window Noir popup is the fallback.

use alloc::string::String;
use alloc::vec::Vec;
use sex_config::Config;
use sex_font::gamma::{contrast_for, enhance_lut, to_linear, to_srgb};
use sex_font::raster::{scratch_len, FX};
use sex_font::{Font, GlyphId, Render, Synthetic};
use sex_pdx::app_key::Key as AppKey;
use sex_pdx::app_pointer::{Kind as PKind, Pointer, CONTROL, SHIFT};
pub use sex_spell::TextMode;
use sex_spell::WordSpan;
use sex_textedit::editor::{ContextAction, Key as EditorKey, Modifiers, RichEditor};
use sex_theme::candy_ui::{fill_rounded_rect, mix_rgb, CandyPalette};

use crate::{clipboard, text as key_text, Event, Window};

const SUPER_LEFT: u8 = 0x5B;
const SUPER_RIGHT: u8 = 0x5C;
const MENU_KEY: u8 = 0x5D;
const F10: u8 = 0x44;

/// Pixel bounding box matching SexOS window coordinates (`0x00RRGGBB`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextFieldRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl TextFieldRect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }
}

/// Colors for a macOS Noir `RichTextInput` and its floating context menu (`0x00RRGGBB`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextFieldPalette {
    pub bg: u32,
    pub border: u32,
    pub border_focus: u32,
    pub text: u32,
    pub placeholder: u32,
    pub selection: u32,
    pub caret: u32,
    pub spell_underline: u32,
    pub autocorrect_underline: u32,
    pub ghost_text: u32,
    pub menu_bg: u32,
    pub menu_border: u32,
    pub menu_hover: u32,
    pub menu_text: u32,
    pub menu_shortcut: u32,
    pub menu_disabled: u32,
    pub menu_divider: u32,
}

impl Default for TextFieldPalette {
    fn default() -> Self {
        Self::noir()
    }
}

impl TextFieldPalette {
    /// Sleek macOS Noir dark surface palette.
    pub const fn noir() -> Self {
        let bg = 0x0011_131B;
        Self {
            bg,
            border: 0x0026_2B3B,
            border_focus: 0x0060_A5FA,
            text: 0x00EC_EEF4,
            placeholder: 0x006E_778F,
            selection: 0x0025_4B7C,
            caret: 0x0060_A5FA,
            spell_underline: 0x00F4_3F5E,
            autocorrect_underline: 0x0063_66F1,
            ghost_text: mix_rgb(bg, 0x00A0_AABE, 115),
            menu_bg: 0x0014_161E,
            menu_border: 0x002D_3244,
            menu_hover: 0x003B_82F6,
            menu_text: 0x00EC_F0F8,
            menu_shortcut: 0x008E_96AA,
            menu_disabled: 0x0064_6C7E,
            menu_divider: 0x0025_2A3A,
        }
    }

    /// Harmonized Noir input well tuned to an active [`CandyPalette`].
    pub const fn from_candy(pal: &CandyPalette) -> Self {
        let mut p = Self::noir();
        p.bg = pal.well;
        p.border = pal.rim;
        p.border_focus = pal.accent;
        p.text = pal.text;
        p.placeholder = pal.text_dim;
        p.selection = pal.selection;
        p.caret = pal.accent;
        p.ghost_text = mix_rgb(pal.well, 0x00A0_AABE, 115);
        p
    }
}

/// Event status returned by keyboard and pointer handlers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextFieldEvent {
    pub handled: bool,
    pub changed: bool,
    pub submitted: bool,
    pub focus_requested: bool,
}

/// Reusable Noir single-line or multi-line pixel-buffer text field.
pub struct RichTextInput {
    pub editor: RichEditor,
    pub placeholder: String,
    pub max_bytes: usize,
    pub font_px: i32,
    pub radius: i32,
    pub padding_x: i32,
    pub rect: TextFieldRect,
    pub focused: bool,
    pub super_down: u8,
    scroll_x: i32,
    last_click_ticks: u64,
    last_click_x: i32,
    last_click_y: i32,
    click_streak: u8,
    dragging: bool,
    menu_pos: (i32, i32),
    menu_rect: TextFieldRect,
    menu_item_rects: Vec<TextFieldRect>,
    menu_hover: Option<usize>,
    /// The Ruffle menu showing for this field (0 = none) and its rows' actions, by id - 1.
    ruffle_token: u32,
    ruffle_actions: Vec<ContextAction>,
    /// Where the menu was asked for (window pixels) and the text offset under it, for
    /// the in-window fallback when the Shell refuses.
    ruffle_at: (i32, i32, usize),
    /// The caret's last drawn place (x, y, line height), for the Menu key.
    caret_px: (i32, i32, i32),
    clipboard_known: bool,
    font_sans: Option<Font<'static>>,
    font_mono: Option<Font<'static>>,
    glyph_cache: TextFieldGlyphCache,
}

impl RichTextInput {
    pub fn new(text: &str, mode: TextMode) -> Self {
        Self {
            editor: RichEditor::from_str(text, mode),
            placeholder: String::new(),
            max_bytes: 4096,
            font_px: 13,
            radius: 8,
            padding_x: 10,
            rect: TextFieldRect::default(),
            focused: false,
            super_down: 0,
            scroll_x: 0,
            last_click_ticks: 0,
            last_click_x: 0,
            last_click_y: 0,
            click_streak: 0,
            dragging: false,
            menu_pos: (0, 0),
            menu_rect: TextFieldRect::default(),
            menu_item_rects: Vec::new(),
            menu_hover: None,
            ruffle_token: 0,
            ruffle_actions: Vec::new(),
            ruffle_at: (0, 0, 0),
            caret_px: (0, 0, 0),
            clipboard_known: true,
            font_sans: sex_font::resolve_font(false, sex_font::Weight::Regular, false),
            font_mono: sex_font::resolve_font(true, sex_font::Weight::Regular, false),
            glyph_cache: TextFieldGlyphCache::new(),
        }
    }

    pub fn with_placeholder(mut self, placeholder: &str) -> Self {
        self.placeholder = String::from(placeholder);
        self
    }

    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes.max(1);
        self
    }

    pub fn apply_config(&mut self, cfg: &Config) {
        self.editor.autocorrect_enabled = cfg.flag(sex_config::id::AUTOCORRECT);
        self.editor.spellcheck_enabled = cfg.flag(sex_config::id::SPELLCHECK);
        self.editor.prediction_enabled = cfg.flag(sex_config::id::INLINE_PREDICT);
    }

    pub fn text(&self) -> &str {
        self.editor.text_str()
    }

    pub fn set_text(&mut self, text: &str) {
        self.editor.set_text(text);
        self.scroll_x = 0;
    }

    pub fn clear(&mut self) {
        self.editor.set_text("");
        self.scroll_x = 0;
    }

    pub fn set_mode(&mut self, mode: TextMode) {
        self.editor.set_mode(mode);
    }

    /// True while the in-window fallback popup shows (a Ruffle menu is drawn by the system).
    pub fn has_context_menu(&self) -> bool {
        self.editor.context_menu.is_some()
    }

    /// True while this field's Ruffle menu shows.
    pub fn has_system_menu(&self) -> bool {
        self.ruffle_token != 0
    }

    pub fn dismiss_context_menu(&mut self) {
        self.editor.close_context_menu();
        self.menu_hover = None;
        if self.ruffle_token != 0 {
            let _ = crate::menu::close(self.ruffle_token);
            self.ruffle_token = 0;
            self.ruffle_actions.clear();
        }
    }

    /// Opens the editor's menu for `byte_idx` at window point (`x`, `y`): through
    /// Ruffle when the Shell takes it, else as the in-window popup.
    fn open_menu(&mut self, x: i32, y: i32, byte_idx: usize, caret: bool) {
        self.menu_pos = (x, y);
        self.menu_hover = None;
        self.ruffle_at = (x, y, byte_idx);
        self.editor.open_context_menu_at(byte_idx, self.clipboard_known);
        if self.show_system_menu(x, y, caret) {
            // The system draws it; the field draws nothing of its own.
            self.editor.close_context_menu();
        }
    }

    /// Builds the Ruffle menu from the editor's context menu and shows it.
    fn show_system_menu(&mut self, x: i32, y: i32, caret: bool) -> bool {
        use sex_pdx::ruffle::icon;
        let Some(cm) = self.editor.context_menu.as_ref() else { return false };
        if self.ruffle_token != 0 {
            let _ = crate::menu::close(self.ruffle_token);
            self.ruffle_token = 0;
        }
        let anchor = if caret {
            crate::menu::Anchor::rect(x, y, 1, self.caret_px.2.max(1) as u32)
        } else {
            crate::menu::Anchor::point(x, y)
        };
        let mut m = crate::menu::Menu::new().at(anchor);
        let mut actions = Vec::new();
        if cm.misspelled {
            let fixes = cm.items.iter().any(|it| matches!(it.action, ContextAction::ReplaceTarget { .. }));
            m.header(crate::menu::TOP, if fixes { "Spelling" } else { "No spelling suggestions" });
        }
        for (i, it) in cm.items.iter().enumerate() {
            let id = (actions.len() + 1) as u16;
            let (hint, ic) = match it.action {
                ContextAction::Cut => ("Ctrl+X", icon::CUT),
                ContextAction::Copy => ("Ctrl+C", icon::COPY),
                ContextAction::Paste => ("Ctrl+V", icon::PASTE),
                ContextAction::SelectAll => ("Ctrl+A", icon::NONE),
                ContextAction::IgnoreWord(_) => ("", icon::EYE),
                ContextAction::LearnWord(_) => ("", icon::PLUS),
                ContextAction::ReplaceTarget { .. } => ("", icon::NONE),
            };
            if matches!(it.action, ContextAction::Cut) && i > 0 {
                m.separator(crate::menu::TOP);
            }
            let row = m.item(id, &it.label).hint(hint).icon(ic).enabled(it.enabled);
            let _ = if it.prominent { row.default() } else { row };
            actions.push(it.action.clone());
        }
        let token = crate::menu::show(&mut m);
        if token == 0 {
            return false;
        }
        self.ruffle_token = token;
        self.ruffle_actions = actions;
        true
    }

    /// Takes the answer to this field's Ruffle menu ([`Event::Menu`]). Returns
    /// `handled` only for this field's own menu; `changed` when a choice edited the text.
    pub fn handle_menu(&mut self, window: &mut Window, e: crate::menu::Event) -> TextFieldEvent {
        let mut ev = TextFieldEvent::default();
        if self.ruffle_token == 0 || e.token() != self.ruffle_token {
            return ev;
        }
        ev.handled = true;
        self.ruffle_token = 0;
        let actions = core::mem::take(&mut self.ruffle_actions);
        match e {
            crate::menu::Event::Chosen { id, .. } => {
                let Some(action) = actions.get((id as usize).wrapping_sub(1)).cloned() else { return ev };
                let clip = if matches!(action, ContextAction::Paste) {
                    clipboard::paste(window).ok().map(|s| s.as_bytes().to_vec())
                } else {
                    None
                };
                let outcome = self.editor.execute_context_action(action, clip.as_deref());
                self.sync_clipboard_out(window, &outcome.copied, &outcome.cut);
                if self.editor.doc.len() > self.max_bytes {
                    self.editor.doc.undo();
                    self.editor.refresh_analysis();
                }
                ev.changed = outcome.text_changed;
            }
            crate::menu::Event::Refused { .. } => {
                // The Shell would not show it (an older Shell, or the window was not
                // in use): fall back to the in-window popup.
                let (x, y, at) = self.ruffle_at;
                self.menu_pos = (x, y);
                self.editor.open_context_menu_at(at, self.clipboard_known);
            }
            crate::menu::Event::Dismissed { .. } => {}
        }
        ev
    }

    /// Updates internal `Super` modifier bits whenever `Key` / `KeyUp` events arrive.
    pub fn observe_event(&mut self, ev: &Event) {
        match ev {
            Event::Key(k) => match k.code {
                SUPER_LEFT => self.super_down |= 1,
                SUPER_RIGHT => self.super_down |= 2,
                _ => {}
            },
            Event::KeyUp(k) => match k.code {
                SUPER_LEFT => self.super_down &= !1,
                SUPER_RIGHT => self.super_down &= !2,
                _ => {}
            },
            _ => {}
        }
    }

    fn active_font(&self) -> Option<&Font<'static>> {
        if self.editor.mode == TextMode::Code || self.editor.mode == TextMode::Terminal {
            self.font_mono.as_ref().or(self.font_sans.as_ref())
        } else {
            self.font_sans.as_ref()
        }
    }

    fn ensure_fonts(&mut self, mono: bool) {
        if mono {
            if self.font_mono.is_none() {
                self.font_mono = sex_font::resolve_font(true, sex_font::Weight::Regular, false);
            }
        } else if self.font_sans.is_none() {
            self.font_sans = sex_font::resolve_font(false, sex_font::Weight::Regular, false);
        }
    }

    /// Translates `window.next()` pointer events (click, drag, double/triple-click, right-click, `Ctrl+Click`).
    pub fn handle_pointer(&mut self, window: &mut Window, p: Pointer) -> TextFieldEvent {
        let px = p.x as i32;
        let py = p.y as i32;
        let mut ev = TextFieldEvent::default();

        // Active context menu intercepts all pointer interactions first.
        if self.editor.context_menu.is_some() {
            match p.kind {
                PKind::Move => {
                    self.menu_hover = self.hit_menu_item(px, py);
                    ev.handled = true;
                }
                PKind::Down { button: 0 } | PKind::Down { button: 2 } => {
                    if let Some(idx) = self.hit_menu_item(px, py) {
                        let item_opt = self
                            .editor
                            .context_menu
                            .as_ref()
                            .and_then(|m| m.items.get(idx))
                            .cloned();
                        if let Some(item) = item_opt {
                            if item.enabled {
                                let clip = if matches!(item.action, ContextAction::Paste) {
                                    clipboard::paste(window).ok().map(|s| s.as_bytes().to_vec())
                                } else {
                                    None
                                };
                                let outcome = self.editor.execute_context_action(item.action, clip.as_deref());
                                self.sync_clipboard_out(window, &outcome.copied, &outcome.cut);
                                ev.changed = outcome.text_changed;
                            } else {
                                self.dismiss_context_menu();
                            }
                        }
                    } else {
                        self.dismiss_context_menu();
                    }
                    self.menu_hover = None;
                    ev.handled = true;
                }
                PKind::Up { .. } | PKind::Leave => {
                    ev.handled = true;
                }
                _ => {}
            }
            return ev;
        }

        match p.kind {
            PKind::Down { button: 0 } => {
                if !self.rect.contains(px, py) {
                    self.dragging = false;
                    return ev;
                }
                self.focused = true;
                ev.focus_requested = true;
                ev.handled = true;

                let now = sex_pdx::get_ticks();
                let dx = (px - self.last_click_x).abs();
                let dy = (py - self.last_click_y).abs();
                if now.saturating_sub(self.last_click_ticks) <= 420 && dx <= 6 && dy <= 6 {
                    self.click_streak = self.click_streak.saturating_add(1).min(3);
                } else {
                    self.click_streak = 1;
                }
                self.last_click_ticks = now;
                self.last_click_x = px;
                self.last_click_y = py;

                let byte_idx = self.byte_at_point(px, py);
                let mods = Modifiers {
                    shift: p.mods & SHIFT != 0,
                    ctrl: p.mods & CONTROL != 0,
                    alt: p.mods & sex_pdx::app_pointer::ALT != 0,
                    super_cmd: self.super_down != 0,
                };
                if mods.ctrl {
                    self.open_menu(px, py, byte_idx, false);
                } else {
                    self.editor
                        .on_primary_click(byte_idx, self.click_streak, mods, self.clipboard_known);
                    self.dragging = true;
                }
            }
            PKind::Down { button: 2 } => {
                if !self.rect.contains(px, py) {
                    return ev;
                }
                self.focused = true;
                ev.focus_requested = true;
                ev.handled = true;
                self.dragging = false;
                let byte_idx = self.byte_at_point(px, py);
                self.open_menu(px, py, byte_idx, false);
            }
            PKind::Move => {
                if self.dragging {
                    let byte_idx = self.byte_at_point(px, py);
                    self.editor.on_primary_drag(byte_idx);
                    ev.handled = true;
                }
            }
            PKind::Up { button: 0 } => {
                if self.dragging {
                    self.dragging = false;
                    ev.handled = true;
                }
            }
            _ => {}
        }
        ev
    }

    /// Processes a hardware `AppKey` event using `Window` clipboard grants for Cut/Copy/Paste.
    pub fn handle_key(&mut self, window: &mut Window, key: AppKey) -> TextFieldEvent {
        match key.code {
            SUPER_LEFT => {
                self.super_down |= 1;
                return TextFieldEvent { handled: true, ..Default::default() };
            }
            SUPER_RIGHT => {
                self.super_down |= 2;
                return TextFieldEvent { handled: true, ..Default::default() };
            }
            _ => {}
        }

        // The Menu key (and Shift+F10, which the Shell sends as the Menu key): the
        // menu at the caret, as a right click there would.
        if key.code == MENU_KEY || (key.code == F10 && key.shift) {
            let (x, y, _) = self.caret_px;
            let at = self.editor.doc.cursor.min(self.editor.doc.len());
            self.open_menu(x, y, at, true);
            return TextFieldEvent { handled: true, ..Default::default() };
        }
        let mods = Modifiers {
            shift: key.shift,
            ctrl: key.control,
            alt: key.alt,
            super_cmd: self.super_down != 0,
        };
        let Some(ed_key) = translate_key(key) else {
            return TextFieldEvent::default();
        };

        // Read Shell clipboard only when a Paste chord arrives so normal typing touches no IPC.
        let wants_paste = mods.primary_cmd() && !mods.alt && matches!(ed_key, EditorKey::Letter(b'v') | EditorKey::Char('v') | EditorKey::Char('V'));
        let clip_owned = if wants_paste {
            clipboard::paste(window).ok().map(|s| s.as_bytes().to_vec())
        } else {
            None
        };

        if matches!(ed_key, EditorKey::Char(_)) && self.editor.doc.len() >= self.max_bytes && self.editor.doc.selection().is_none() {
            return TextFieldEvent { handled: true, ..Default::default() };
        }

        let outcome = self.editor.handle_key(ed_key, mods, clip_owned.as_deref());
        self.sync_clipboard_out(window, &outcome.copied, &outcome.cut);
        if self.editor.doc.len() > self.max_bytes {
            self.editor.doc.undo();
            self.editor.refresh_analysis();
        }
        TextFieldEvent {
            handled: outcome.handled,
            changed: outcome.text_changed,
            submitted: outcome.submitted,
            focus_requested: false,
        }
    }

    fn sync_clipboard_out(&mut self, window: &mut Window, copied: &Option<Vec<u8>>, cut: &Option<Vec<u8>>) {
        let bytes = copied.as_deref().or(cut.as_deref());
        if let Some(data) = bytes {
            if let Ok(s) = core::str::from_utf8(data) {
                if !s.is_empty() {
                    let _ = clipboard::copy(window, s);
                    self.clipboard_known = true;
                }
            }
        }
    }

    /// Renders the input well, selection highlight, red/indigo underlines, ghost completion, and caret.
    pub fn render(
        &mut self,
        buf: &mut [u32],
        bw: usize,
        bh: usize,
        rect: TextFieldRect,
        focused: bool,
        pal: &TextFieldPalette,
    ) {
        self.rect = rect;
        self.focused = focused;

        fill_rounded_rect(buf, bw, bh, rect.x, rect.y, rect.w, rect.h, self.radius, pal.bg);
        let rim = if focused { pal.border_focus } else { pal.border };
        draw_rounded_outline(buf, bw, bh, rect, self.radius, rim);

        let text_x = rect.x + self.padding_x;
        let max_inner_w = (rect.w - self.padding_x * 2).max(8);
        let clip_x0 = text_x;
        let clip_x1 = text_x + max_inner_w;

        let mono = self.editor.mode == TextMode::Code || self.editor.mode == TextMode::Terminal;
        self.ensure_fonts(mono);
        let measure_font = if mono {
            self.font_mono.as_ref().or(self.font_sans.as_ref())
        } else {
            self.font_sans.as_ref()
        };
        let draw_font = if mono { self.font_mono.as_ref() } else { self.font_sans.as_ref() };

        let line_h = line_height_px_with(measure_font, self.font_px);
        let text_y = rect.y + ((rect.h - line_h) / 2).max(2);

        let raw = self.editor.text_str();
        if raw.is_empty() {
            self.scroll_x = 0;
            if !self.placeholder.is_empty() {
                draw_text_span_inner(
                    &mut self.glyph_cache,
                    draw_font,
                    mono,
                    self.font_px,
                    buf,
                    bw,
                    bh,
                    text_x,
                    text_y,
                    clip_x0,
                    clip_x1,
                    &self.placeholder,
                    false,
                    pal.placeholder,
                );
            }
            self.caret_px = (text_x, text_y, line_h);
            if focused {
                draw_caret(buf, bw, bh, text_x, text_y, line_h, pal.caret);
            }
            return;
        }

        let password = self.editor.mode == TextMode::Password;
        let cursor_byte = self.editor.doc.cursor.min(raw.len());
        let selection = self
            .editor
            .doc
            .selection()
            .map(|(a, b)| (a.min(raw.len()), b.min(raw.len())));
        let autocorrect = self
            .editor
            .autocorrect_underline()
            .filter(|&(a, b)| b <= raw.len() && a < b);
        let spell_spans: &[WordSpan] = if self.editor.spellcheck_active() {
            self.editor.misspelled_spans()
        } else {
            &[]
        };

        let mut spell_stack = [(0i32, 0i32); 32];
        let measured = measure_render_offsets(
            measure_font,
            self.font_px,
            raw,
            password,
            cursor_byte,
            selection,
            autocorrect,
            spell_spans,
            &mut spell_stack,
            &mut self.glyph_cache.spell_overflow,
        );
        let caret_rel = measured.caret_rel;

        if !self.editor.mode.is_multiline() {
            if caret_rel - self.scroll_x > max_inner_w - 6 {
                self.scroll_x = caret_rel - (max_inner_w - 6);
            }
            if caret_rel - self.scroll_x < 0 {
                self.scroll_x = caret_rel;
            }
            self.scroll_x = self.scroll_x.max(0);
        } else {
            self.scroll_x = 0;
        }

        let draw_x = text_x - self.scroll_x;

        // 1. Selection highlight
        if let Some((sa_px, sb_px)) = measured.sel_px {
            let x0 = (draw_x + sa_px).max(clip_x0);
            let x1 = (draw_x + sb_px).min(clip_x1);
            if x1 > x0 {
                fill_rect_clipped(buf, bw, bh, x0, text_y - 1, x1 - x0, line_h + 2, pal.selection);
            }
        }

        // 2. Crisp text glyphs
        draw_text_span_inner(
            &mut self.glyph_cache,
            draw_font,
            mono,
            self.font_px,
            buf,
            bw,
            bh,
            draw_x,
            text_y,
            clip_x0,
            clip_x1,
            raw,
            password,
            pal.text,
        );

        // 3. Inline dim ghost-text suffix right after caret
        if focused {
            if let Some(ghost) = self.editor.ghost_suffix() {
                let gx = draw_x + caret_rel;
                if gx < clip_x1 - 4 {
                    draw_text_span_inner(
                        &mut self.glyph_cache,
                        draw_font,
                        mono,
                        self.font_px,
                        buf,
                        bw,
                        bh,
                        gx,
                        text_y,
                        clip_x0,
                        clip_x1,
                        ghost,
                        false,
                        pal.ghost_text,
                    );
                }
            }
        }

        // 4. Red wavy underlines on misspelled words (prose modes only)
        if measured.spell_len > 0 {
            let uy = text_y + line_h - 1;
            let resolved: &[(i32, i32)] = if measured.used_overflow {
                &self.glyph_cache.spell_overflow[..measured.spell_len]
            } else {
                &spell_stack[..measured.spell_len]
            };
            for &(sx0, sx1) in resolved {
                let x0 = (draw_x + sx0).max(clip_x0);
                let x1 = (draw_x + sx1).min(clip_x1);
                if x1 > x0 + 2 {
                    draw_wavy_underline(buf, bw, bh, x0, x1, uy, pal.spell_underline);
                }
            }
        }

        // 5. Blue/indigo underline beneath recent Space-bar autocorrect awaiting possible revert
        if let Some((ax0, ax1)) = measured.ac_px {
            let x0 = (draw_x + ax0).max(clip_x0);
            let x1 = (draw_x + ax1).min(clip_x1);
            if x1 > x0 + 2 {
                let uy = text_y + line_h - 1;
                fill_rect_clipped(buf, bw, bh, x0, uy, x1 - x0, 2, pal.autocorrect_underline);
            }
        }

        // 6. Focused vertical caret
        self.caret_px = ((draw_x + caret_rel).clamp(clip_x0, clip_x1), text_y, line_h);
        if focused {
            let cx = draw_x + caret_rel;
            if cx >= clip_x0 - 1 && cx <= clip_x1 {
                draw_caret(buf, bw, bh, cx, text_y, line_h, pal.caret);
            }
        }
    }

    /// Draws the floating macOS Noir Context Popup above window pixels (`button == 2` / `Ctrl+Click`).
    /// Call this LAST in window rendering so the menu sits cleanly above all panels & controls.
    pub fn render_context_menu(&mut self, buf: &mut [u32], bw: usize, bh: usize, pal: &TextFieldPalette) {
        if self.editor.context_menu.is_none() {
            self.menu_item_rects.clear();
            self.menu_rect = TextFieldRect::default();
            return;
        }

        let mono = self.editor.mode == TextMode::Code || self.editor.mode == TextMode::Terminal;
        self.ensure_fonts(mono);
        let measure_font = if mono {
            self.font_mono.as_ref().or(self.font_sans.as_ref())
        } else {
            self.font_sans.as_ref()
        };
        let draw_font = if mono { self.font_mono.as_ref() } else { self.font_sans.as_ref() };

        let Some(menu) = self.editor.context_menu.as_ref() else {
            return;
        };

        let menu_w = 216i32;
        let row_h = 25i32;
        let div_h = 7i32;
        let pad = 6i32;
        let has_div = menu.divider_after.is_some();
        let menu_h = pad * 2 + (menu.items.len() as i32) * row_h + if has_div { div_h } else { 0 };

        let mx = self.menu_pos.0.min((bw as i32 - menu_w - 6).max(4)).max(4);
        let my = self.menu_pos.1.min((bh as i32 - menu_h - 6).max(4)).max(4);
        let mrect = TextFieldRect::new(mx, my, menu_w, menu_h);
        self.menu_rect = mrect;

        // Subtle dark drop shadow + translucent Noir glass body + crisp 1px rim
        fill_rounded_rect_alpha(buf, bw, bh, mx + 2, my + 4, menu_w, menu_h, 10, 0x0004_0508, 120);
        fill_rounded_rect_alpha(buf, bw, bh, mx, my, menu_w, menu_h, 10, pal.menu_bg, 245);
        draw_rounded_outline(buf, bw, bh, mrect, 10, pal.menu_border);

        self.menu_item_rects.clear();
        let mut cy = my + pad;
        for (idx, item) in menu.items.iter().enumerate() {
            let rrect = TextFieldRect::new(mx + 4, cy, menu_w - 8, row_h);
            self.menu_item_rects.push(rrect);

            let hovered = item.enabled && self.menu_hover == Some(idx);
            if hovered {
                fill_rounded_rect(buf, bw, bh, rrect.x, rrect.y, rrect.w, rrect.h, 6, pal.menu_hover);
            }
            let fg = if !item.enabled {
                pal.menu_disabled
            } else if hovered {
                0x00FF_FFFF
            } else {
                pal.menu_text
            };
            draw_text_span_inner(
                &mut self.glyph_cache,
                draw_font,
                mono,
                self.font_px,
                buf,
                bw,
                bh,
                rrect.x + 10,
                rrect.y + 4,
                rrect.x + 6,
                rrect.x + rrect.w - 42,
                &item.label,
                false,
                fg,
            );
            if !item.shortcut.is_empty() {
                let sc_w = measure_prefix_px_with(measure_font, self.font_px, item.shortcut, item.shortcut.len(), false);
                let sc_col = if hovered { 0x00E6_EEFF } else { pal.menu_shortcut };
                draw_text_span_inner(
                    &mut self.glyph_cache,
                    draw_font,
                    mono,
                    self.font_px,
                    buf,
                    bw,
                    bh,
                    rrect.x + rrect.w - 10 - sc_w,
                    rrect.y + 4,
                    rrect.x + 10,
                    rrect.x + rrect.w - 6,
                    item.shortcut,
                    false,
                    sc_col,
                );
            }
            cy += row_h;

            if menu.divider_after == Some(idx) {
                fill_rect_clipped(buf, bw, bh, mx + 10, cy + 3, menu_w - 20, 1, pal.menu_divider);
                cy += div_h;
            }
        }
    }

    fn hit_menu_item(&self, px: i32, py: i32) -> Option<usize> {
        self.menu_item_rects.iter().position(|r| r.contains(px, py))
    }

    fn byte_at_point(&self, px: i32, _py: i32) -> usize {
        let raw = self.editor.text_str();
        if raw.is_empty() {
            return 0;
        }
        let target_x = px - (self.rect.x + self.padding_x) + self.scroll_x;
        if target_x <= 0 {
            return 0;
        }
        let Some(font) = self.active_font() else {
            return raw.len();
        };
        let password = self.editor.mode == TextMode::Password;
        let size = (self.font_px.max(10) as u32) * 64;
        let fallback_adv = (self.font_px / 2) * FX;
        let mut pen = 0i32;
        let mut prev: Option<GlyphId> = None;
        for (bi, raw_ch) in raw.char_indices() {
            let cx = pen / FX;
            let ch = if password { '•' } else { raw_ch };
            if let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) {
                if let (Some(p), 0) = (prev, gn) {
                    pen += gf.kerning(p, id, size);
                }
                pen += gf.advance(id, size);
                prev = (gn == 0).then_some(id);
            } else {
                pen += fallback_adv;
                prev = None;
            }
            let next_cx = pen / FX;
            let mid = (cx + next_cx) / 2;
            if target_x <= mid {
                return bi;
            }
        }
        raw.len()
    }
}

// ---- Bounded two-generation contiguous-arena glyph cache -------------------

const GLYPH_EMPTY_SLOT: u32 = u32::MAX;
const GLYPH_INITIAL_SLOTS: usize = 64;
/// Per-generation bitmap arena budget (hot + warm = 128 KiB max per field; 0 bytes until drawn).
const GLYPH_GEN_BYTES: usize = 64 * 1024;
/// Per-generation entry cap so zero-byte blank glyphs cannot grow `entries`/`slots` unboundedly.
const GLYPH_GEN_MAX_ENTRIES: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
struct GlyphKey {
    /// Bit 7: `mono` primary selector; bits 0..7: `sex_font::stack::pick` face number (`gn`).
    font_tag: u8,
    /// Bit 0: `render.darken`.
    flags: u8,
    /// Exact fractional pen remainder `pen - (pen / FX) * FX` in `-255..=255`.
    sub_rem: i16,
    glyph: u16,
    /// `size = (px_size * 64) as u16` (always <= 4096 when `line_h <= 64`).
    size: u16,
}

#[inline]
fn hash_glyph_key(k: GlyphKey) -> u64 {
    let v = (k.font_tag as u64)
        | ((k.flags as u64) << 8)
        | (((k.sub_rem as u16) as u64) << 16)
        | ((k.glyph as u64) << 32)
        | ((k.size as u64) << 48);
    let mut h = v ^ 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[derive(Clone, Copy)]
struct GlyphEntry {
    key: GlyphKey,
    offset: u32,
    gw: u8,
    row_start: u8,
    row_end: u8,
}

#[derive(Clone, Copy)]
struct CachedGlyph<'a> {
    gw: usize,
    row_start: usize,
    row_end: usize,
    coverage: &'a [u8],
}

struct GlyphGen {
    slots: Vec<u32>,
    entries: Vec<GlyphEntry>,
    arena: Vec<u8>,
}

impl GlyphGen {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            entries: Vec::new(),
            arena: Vec::new(),
        }
    }

    #[inline]
    fn find_slot(&self, key: GlyphKey) -> (usize, Option<usize>) {
        let mask = self.slots.len() - 1;
        let mut idx = (hash_glyph_key(key) as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == GLYPH_EMPTY_SLOT {
                return (idx, None);
            }
            let entry_idx = slot as usize;
            if self.entries[entry_idx].key == key {
                return (idx, Some(entry_idx));
            }
            idx = (idx + 1) & mask;
        }
    }

    fn ensure_room_for_one(&mut self) -> bool {
        if self.slots.is_empty() {
            self.slots.resize(GLYPH_INITIAL_SLOTS, GLYPH_EMPTY_SLOT);
            return true;
        }
        if (self.entries.len() + 1) * 10 > self.slots.len() * 7 {
            let new_cap = self.slots.len() * 2;
            self.slots.clear();
            self.slots.resize(new_cap, GLYPH_EMPTY_SLOT);
            let mask = new_cap - 1;
            for (ei, e) in self.entries.iter().enumerate() {
                let mut idx = (hash_glyph_key(e.key) as usize) & mask;
                while self.slots[idx] != GLYPH_EMPTY_SLOT {
                    idx = (idx + 1) & mask;
                }
                self.slots[idx] = ei as u32;
            }
            return true;
        }
        false
    }

    #[inline]
    fn insert_at(&mut self, slot_idx: usize, entry: GlyphEntry) -> usize {
        let ei = self.entries.len();
        self.entries.push(entry);
        self.slots[slot_idx] = ei as u32;
        ei
    }

    fn insert(&mut self, entry: GlyphEntry) -> usize {
        self.ensure_room_for_one();
        let (slot_idx, _) = self.find_slot(entry.key);
        self.insert_at(slot_idx, entry)
    }

    #[inline]
    fn get_ref(&self, entry_idx: usize) -> CachedGlyph<'_> {
        let e = self.entries[entry_idx];
        let rows = (e.row_end - e.row_start) as usize;
        let len = rows * (e.gw as usize);
        let start = e.offset as usize;
        CachedGlyph {
            gw: e.gw as usize,
            row_start: e.row_start as usize,
            row_end: e.row_end as usize,
            coverage: &self.arena[start..start + len],
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.arena.clear();
        self.slots.fill(GLYPH_EMPTY_SLOT);
    }
}

struct TextFieldGlyphCache {
    hot: GlyphGen,
    warm: GlyphGen,
    acc: Vec<i32>,
    spell_overflow: Vec<(i32, i32)>,
}

impl TextFieldGlyphCache {
    const fn new() -> Self {
        Self {
            hot: GlyphGen::new(),
            warm: GlyphGen::new(),
            acc: Vec::new(),
            spell_overflow: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_rasterize(
        &mut self,
        key: GlyphKey,
        gf: &Font<'static>,
        id: GlyphId,
        size: u32,
        sub: i32,
        baseline: i32,
        gw: usize,
        line_h: usize,
        render: Render,
    ) -> CachedGlyph<'_> {
        // 1. Hot probe
        let hot_slot = if !self.hot.slots.is_empty() {
            let (slot_idx, hit) = self.hot.find_slot(key);
            if let Some(entry_idx) = hit {
                return self.hot.get_ref(entry_idx);
            }
            Some(slot_idx)
        } else {
            None
        };

        // 2. Warm probe + promotion without re-rasterization
        if !self.warm.slots.is_empty() {
            if let (_, Some(entry_idx)) = self.warm.find_slot(key) {
                let we = self.warm.entries[entry_idx];
                let len = (we.row_end - we.row_start) as usize * we.gw as usize;
                let start = we.offset as usize;
                if self.hot.entries.len() < GLYPH_GEN_MAX_ENTRIES
                    && self.hot.arena.len().checked_add(len).is_some_and(|n| n <= GLYPH_GEN_BYTES)
                {
                    let off = if len == 0 {
                        0u32
                    } else {
                        let o = self.hot.arena.len() as u32;
                        self.hot.arena.extend_from_slice(&self.warm.arena[start..start + len]);
                        o
                    };
                    let promoted = GlyphEntry { offset: off, ..we };
                    let new_idx = if let Some(slot_idx) = hot_slot {
                        if self.hot.ensure_room_for_one() {
                            let (s, _) = self.hot.find_slot(key);
                            self.hot.insert_at(s, promoted)
                        } else {
                            self.hot.insert_at(slot_idx, promoted)
                        }
                    } else {
                        self.hot.insert(promoted)
                    };
                    return self.hot.get_ref(new_idx);
                }
                return self.warm.get_ref(entry_idx);
            }
        }

        // 3. Cold miss: rasterize directly into hot arena and trim empty top/bottom rows
        let need_len = gw * line_h;
        let slen = scratch_len(gw, line_h);
        if self.acc.len() < slen {
            self.acc.resize(slen, 0);
        }
        let rotated = self.hot.arena.len() + need_len > GLYPH_GEN_BYTES
            || self.hot.entries.len() >= GLYPH_GEN_MAX_ENTRIES;
        if rotated {
            core::mem::swap(&mut self.hot, &mut self.warm);
            self.hot.clear();
        }
        let start = self.hot.arena.len();
        self.hot.arena.resize(start + need_len, 0);
        gf.draw_rendered(
            id,
            size,
            sub,
            baseline,
            gw,
            line_h,
            &mut self.acc[..slen],
            &mut self.hot.arena[start..start + need_len],
            Synthetic::NONE,
            render,
        );

        let bitmap = &self.hot.arena[start..start + need_len];
        let mut row_start = 0usize;
        while row_start < line_h && bitmap[row_start * gw..(row_start + 1) * gw].iter().all(|&b| b == 0) {
            row_start += 1;
        }
        let mut row_end = line_h;
        while row_end > row_start && bitmap[(row_end - 1) * gw..row_end * gw].iter().all(|&b| b == 0) {
            row_end -= 1;
        }

        let offset = if row_start == row_end {
            self.hot.arena.truncate(start);
            0u32
        } else {
            let trimmed_len = (row_end - row_start) * gw;
            if row_start > 0 {
                self.hot
                    .arena
                    .copy_within(start + row_start * gw..start + row_end * gw, start);
            }
            self.hot.arena.truncate(start + trimmed_len);
            start as u32
        };

        let entry = GlyphEntry {
            key,
            offset,
            gw: gw as u8,
            row_start: row_start as u8,
            row_end: row_end as u8,
        };
        let entry_idx = if !rotated {
            if let Some(slot_idx) = hot_slot {
                if self.hot.ensure_room_for_one() {
                    let (s, _) = self.hot.find_slot(key);
                    self.hot.insert_at(s, entry)
                } else {
                    self.hot.insert_at(slot_idx, entry)
                }
            } else {
                self.hot.insert(entry)
            }
        } else {
            self.hot.insert(entry)
        };
        self.hot.get_ref(entry_idx)
    }
}

// ---- Single-pass measurement & hoisted glyph blitting ----------------------

fn line_height_px_with(font: Option<&Font<'static>>, font_px: i32) -> i32 {
    let px_size = font_px.max(10);
    let Some(font) = font else {
        return px_size + 4;
    };
    let size = (px_size as u32) * 64;
    ((font.ascender(size) - font.descender(size)) / FX + 2).max(px_size)
}

fn measure_prefix_px_with(
    font: Option<&Font<'static>>,
    font_px: i32,
    text: &str,
    byte_end: usize,
    password: bool,
) -> i32 {
    let Some(font) = font else { return 0 };
    let size = (font_px.max(10) as u32) * 64;
    let fallback_adv = (font_px / 2) * FX;
    let mut pen = 0i32;
    let mut prev: Option<GlyphId> = None;
    for raw_ch in text[..byte_end.min(text.len())].chars() {
        let ch = if password { '•' } else { raw_ch };
        let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) else {
            pen += fallback_adv;
            prev = None;
            continue;
        };
        if let Some(p) = prev {
            if gn == 0 {
                pen += gf.kerning(p, id, size);
            }
        }
        pen += gf.advance(id, size);
        prev = (gn == 0).then_some(id);
    }
    pen / FX
}

struct MeasuredOffsets {
    caret_rel: i32,
    sel_px: Option<(i32, i32)>,
    ac_px: Option<(i32, i32)>,
    spell_len: usize,
    used_overflow: bool,
}

#[inline]
fn push_spell_px(
    stack: &mut [(i32, i32); 32],
    overflow: &mut Vec<(i32, i32)>,
    use_overflow: bool,
    len: &mut usize,
    pair: (i32, i32),
) {
    if use_overflow {
        overflow.push(pair);
    } else {
        stack[*len] = pair;
    }
    *len += 1;
}

#[allow(clippy::too_many_arguments)]
fn measure_render_offsets(
    font: Option<&Font<'static>>,
    font_px: i32,
    raw: &str,
    password: bool,
    cursor_byte: usize,
    selection: Option<(usize, usize)>,
    autocorrect: Option<(usize, usize)>,
    spell_spans: &[WordSpan],
    spell_stack: &mut [(i32, i32); 32],
    spell_overflow: &mut Vec<(i32, i32)>,
) -> MeasuredOffsets {
    let Some(font) = font else {
        return MeasuredOffsets {
            caret_rel: 0,
            sel_px: selection.map(|_| (0, 0)),
            ac_px: autocorrect.map(|_| (0, 0)),
            spell_len: 0,
            used_overflow: false,
        };
    };

    let mut max_byte = cursor_byte;
    if let Some((sa, sb)) = selection {
        max_byte = max_byte.max(sa).max(sb);
    }
    if let Some((aa, ab)) = autocorrect {
        max_byte = max_byte.max(aa).max(ab);
    }
    let mut spell_monotonic = true;
    let mut valid_spell_count = 0usize;
    let mut prev_end = 0usize;
    for sp in spell_spans {
        if sp.end <= raw.len() && sp.start < sp.end {
            valid_spell_count += 1;
            max_byte = max_byte.max(sp.end);
            if sp.start < prev_end {
                spell_monotonic = false;
            }
            prev_end = sp.end;
        }
    }

    let use_overflow = valid_spell_count > spell_stack.len();
    if use_overflow {
        spell_overflow.clear();
    }

    let size = (font_px.max(10) as u32) * 64;
    let fallback_adv = (font_px / 2) * FX;
    let mut pen = 0i32;
    let mut prev: Option<GlyphId> = None;

    let mut caret_rel = 0i32;
    let mut sel_a_px = 0i32;
    let mut sel_b_px = 0i32;
    let mut ac_a_px = 0i32;
    let mut ac_b_px = 0i32;

    let mut sp_idx = 0usize;
    let mut sp_open = false;
    let mut sp_start_px = 0i32;
    if spell_monotonic && valid_spell_count > 0 {
        while sp_idx < spell_spans.len() {
            let sp = spell_spans[sp_idx];
            if sp.end <= raw.len() && sp.start < sp.end {
                break;
            }
            sp_idx += 1;
        }
    }
    let mut spell_len = 0usize;

    for (bi, raw_ch) in raw.char_indices() {
        let cur_px = pen / FX;
        if bi == cursor_byte {
            caret_rel = cur_px;
        }
        if let Some((sa, sb)) = selection {
            if bi == sa {
                sel_a_px = cur_px;
            }
            if bi == sb {
                sel_b_px = cur_px;
            }
        }
        if let Some((aa, ab)) = autocorrect {
            if bi == aa {
                ac_a_px = cur_px;
            }
            if bi == ab {
                ac_b_px = cur_px;
            }
        }
        if spell_monotonic && valid_spell_count > 0 && sp_idx < spell_spans.len() {
            if sp_open && bi >= spell_spans[sp_idx].end {
                push_spell_px(
                    spell_stack,
                    spell_overflow,
                    use_overflow,
                    &mut spell_len,
                    (sp_start_px, cur_px),
                );
                sp_open = false;
                sp_idx += 1;
                while sp_idx < spell_spans.len() {
                    let sp = spell_spans[sp_idx];
                    if sp.end <= raw.len() && sp.start < sp.end {
                        break;
                    }
                    sp_idx += 1;
                }
            }
            if !sp_open && sp_idx < spell_spans.len() && bi >= spell_spans[sp_idx].start {
                sp_start_px = cur_px;
                sp_open = true;
            }
        }
        if bi >= max_byte {
            break;
        }
        let ch = if password { '•' } else { raw_ch };
        if let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) {
            if let Some(p) = prev {
                if gn == 0 {
                    pen += gf.kerning(p, id, size);
                }
            }
            pen += gf.advance(id, size);
            prev = (gn == 0).then_some(id);
        } else {
            pen += fallback_adv;
            prev = None;
        }
    }

    let end_px = pen / FX;
    if cursor_byte == raw.len() {
        caret_rel = end_px;
    }
    if let Some((sa, sb)) = selection {
        if sa == raw.len() {
            sel_a_px = end_px;
        }
        if sb == raw.len() {
            sel_b_px = end_px;
        }
    }
    if let Some((aa, ab)) = autocorrect {
        if aa == raw.len() {
            ac_a_px = end_px;
        }
        if ab == raw.len() {
            ac_b_px = end_px;
        }
    }
    if spell_monotonic && sp_open && sp_idx < spell_spans.len() && spell_spans[sp_idx].end == raw.len() {
        push_spell_px(
            spell_stack,
            spell_overflow,
            use_overflow,
            &mut spell_len,
            (sp_start_px, end_px),
        );
    }
    if !spell_monotonic && valid_spell_count > 0 {
        for sp in spell_spans {
            if sp.end <= raw.len() && sp.start < sp.end {
                let x0 = measure_prefix_px_with(Some(font), font_px, raw, sp.start, password);
                let x1 = measure_prefix_px_with(Some(font), font_px, raw, sp.end, password);
                push_spell_px(spell_stack, spell_overflow, use_overflow, &mut spell_len, (x0, x1));
            }
        }
    }

    MeasuredOffsets {
        caret_rel,
        sel_px: selection.map(|_| (sel_a_px, sel_b_px)),
        ac_px: autocorrect.map(|_| (ac_a_px, ac_b_px)),
        spell_len,
        used_overflow: use_overflow,
    }
}

/// Exact division-free `n / 255` for all `0 <= n <= 16_843_008` (matches `sex_font::gamma`).
#[inline(always)]
const fn div_255(n: u32) -> u32 {
    (((n as u64) * 0x0101_0102u64) >> 32) as u32
}

/// Hoisted linear-light glyph blend matching `sex_font::gamma::blend(fg, dst, a)` bit-for-bit.
#[inline(always)]
fn blend_gamma_hoisted(
    fg: u32,
    fr: u32,
    fg_lin: u32,
    fb: u32,
    dst: u32,
    cov: u8,
    lut: &[u8; 256],
) -> u32 {
    if cov == 255 {
        return fg;
    }
    let a = lut[cov as usize] as u32;
    let inv = 255 - a;
    let r = to_srgb(div_255(fr * a + to_linear((dst >> 16) as u8) * inv + 127)) as u32;
    let g = to_srgb(div_255(fg_lin * a + to_linear((dst >> 8) as u8) * inv + 127)) as u32;
    let b = to_srgb(div_255(fb * a + to_linear(dst as u8) * inv + 127)) as u32;
    (r << 16) | (g << 8) | b
}

#[allow(clippy::too_many_arguments)]
fn draw_text_span_inner(
    cache: &mut TextFieldGlyphCache,
    font: Option<&Font<'static>>,
    mono: bool,
    font_px: i32,
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    clip_x0: i32,
    clip_x1: i32,
    text: &str,
    password: bool,
    color: u32,
) {
    let Some(font) = font else { return };
    if bw == 0 || bh == 0 || buf.is_empty() {
        return;
    }
    let x_lo = clip_x0.max(0);
    let x_hi = clip_x1.min(bw as i32);
    if x_lo >= x_hi {
        return;
    }

    let px_size = font_px.max(10) as usize;
    let size = (px_size * 64) as u32;
    let asc = font.ascender(size);
    let line_h = ((asc - font.descender(size)) / FX + 2).max(px_size as i32) as usize;
    if line_h == 0 || line_h > 64 || y >= bh as i32 || (y as i64) + (line_h as i64) <= 0 {
        return;
    }

    let fg = color & 0x00FF_FFFF;
    let render = Render::ui_for(fg);
    let k = contrast_for(fg);
    let cov_lut = enhance_lut(k);
    let fr = to_linear((fg >> 16) as u8);
    let fg_lin = to_linear((fg >> 8) as u8);
    let fb = to_linear(fg as u8);

    let pad = 2usize;
    let fallback_adv = (font_px / 2) * FX;
    let mono_bit = (mono as u8) << 7;
    let dark_bit = render.darken as u8;
    let size_u16 = size as u16;
    let mut pen = x * FX;
    let mut prev: Option<GlyphId> = None;

    for raw_ch in text.chars() {
        if pen / FX >= clip_x1 {
            break;
        }
        let ch = if password { '•' } else { raw_ch };
        let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) else {
            pen += fallback_adv;
            prev = None;
            continue;
        };
        if let Some(p) = prev {
            if gn == 0 {
                pen += gf.kerning(p, id, size);
            }
        }
        let adv = gf.advance(id, size);
        let pen_px = pen / FX;
        let gx0 = pen_px - pad as i32;
        let gw = ((adv / FX).max(0) as usize + 2 * pad + 2).min(64);
        if gx0 + gw as i32 > x_lo && gx0 < x_hi && gw > 0 {
            let sub_rem = pen - pen_px * FX;
            let key = GlyphKey {
                font_tag: mono_bit | (gn & 0x7F),
                flags: dark_bit,
                sub_rem: sub_rem as i16,
                glyph: id.0,
                size: size_u16,
            };
            let sub = sub_rem + pad as i32 * FX;
            let cached = cache.get_or_rasterize(key, gf, id, size, sub, asc + FX, gw, line_h, render);
            if cached.row_start < cached.row_end {
                let r0 = if y < 0 {
                    let skip = (-(y as i64)).min(cached.row_end as i64) as usize;
                    cached.row_start.max(skip)
                } else {
                    cached.row_start
                };
                let r1 = {
                    let avail = (bh as i64 - y as i64).max(0) as usize;
                    cached.row_end.min(avail)
                };
                let c0 = (x_lo as i64 - gx0 as i64).max(0).min(cached.gw as i64) as usize;
                let c1 = (x_hi as i64 - gx0 as i64).max(0).min(cached.gw as i64) as usize;
                if r0 < r1 && c0 < c1 {
                    let px_start = (gx0 as i64 + c0 as i64) as usize;
                    let span_w = c1 - c0;
                    for r in r0..r1 {
                        let py = (y as i64 + r as i64) as usize;
                        let dst_start = py * bw + px_start;
                        if dst_start >= buf.len() {
                            break;
                        }
                        let count = span_w.min(buf.len() - dst_start);
                        let cov_start = (r - cached.row_start) * cached.gw + c0;
                        let dst_row = &mut buf[dst_start..dst_start + count];
                        let cov_row = &cached.coverage[cov_start..cov_start + count];
                        for (dst, &a) in dst_row.iter_mut().zip(cov_row.iter()) {
                            if a == 0 {
                                continue;
                            }
                            *dst = blend_gamma_hoisted(fg, fr, fg_lin, fb, *dst, a, &cov_lut);
                        }
                    }
                }
            }
        }
        pen += adv;
        prev = (gn == 0).then_some(id);
    }
}

fn draw_caret(buf: &mut [u32], bw: usize, bh: usize, x: i32, y: i32, line_h: i32, color: u32) {
    fill_rect_clipped(buf, bw, bh, x, y, 2, line_h.max(12), color);
}

fn translate_key(key: AppKey) -> Option<EditorKey> {
    if let Some(l) = letter_scancode(key.code) {
        if key.control || key.alt {
            return Some(EditorKey::Letter(l));
        }
    }
    match key.code {
        0x01 => Some(EditorKey::Escape),
        0x0E => Some(EditorKey::Backspace),
        0x0F => Some(EditorKey::Tab),
        0x1C => Some(EditorKey::Enter),
        0x4B | 0x69 => Some(EditorKey::Left),
        0x4D | 0x6A => Some(EditorKey::Right),
        0x48 | 0x67 => Some(EditorKey::Up),
        0x50 | 0x6C => Some(EditorKey::Down),
        0x47 | 0x66 => Some(EditorKey::Home),
        0x4F | 0x6B => Some(EditorKey::End),
        0x49 | 0x68 => Some(EditorKey::PageUp),
        0x51 | 0x6D => Some(EditorKey::PageDown),
        0x53 | 0x6F => Some(EditorKey::Delete),
        _ => {
            if let Some(ch) = key_text(key) {
                Some(EditorKey::Char(ch))
            } else {
                letter_scancode(key.code).map(EditorKey::Letter)
            }
        }
    }
}

fn letter_scancode(code: u8) -> Option<u8> {
    Some(match code {
        0x1E => b'a', 0x30 => b'b', 0x2E => b'c', 0x20 => b'd', 0x12 => b'e', 0x21 => b'f', 0x22 => b'g', 0x23 => b'h',
        0x17 => b'i', 0x24 => b'j', 0x25 => b'k', 0x26 => b'l', 0x32 => b'm', 0x31 => b'n', 0x18 => b'o', 0x19 => b'p',
        0x10 => b'q', 0x13 => b'r', 0x1F => b's', 0x14 => b't', 0x16 => b'u', 0x2F => b'v', 0x11 => b'w', 0x2D => b'x',
        0x15 => b'y', 0x2C => b'z',
        _ => return None,
    })
}

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (64 - n.leading_zeros()).div_ceil(2);
    let mut x = 1u64 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Exact `[lx, rx)` inside span for row `ry` (`0 <= ry < h`) of a rounded rectangle
/// matching `point_in_rounded_rect(rx, ry, w, h, r)` bit-for-bit.
#[inline]
fn rounded_row_span(ry: i32, w: i32, h: i32, r: i32) -> (i32, i32) {
    if r <= 0 || (ry >= r && ry < h - r) {
        return (0, w);
    }
    let cy = if ry < r { r - ry - 1 } else { ry - (h - r) };
    let r2 = (r as u64) * (r as u64);
    let cy2 = (cy as u64) * (cy as u64);
    let half = isqrt_u64(r2 - cy2) as i32;
    let lx = (r - 1 - half).max(0);
    let rx = (w - r + half + 1).min(w);
    (lx, rx)
}

/// Hoisted-constant division-free SWAR RB/G span blend matching `mix_rgb(*p, col, alpha)` bit-for-bit.
#[inline]
fn blend_span_swar(dst: &mut [u32], inv: u32, rb_add: u32, g_add: u32) {
    for p in dst.iter_mut() {
        let a = *p;
        let rb = (a & 0x00FF_00FF) * inv + rb_add;
        let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
        let g = ((a >> 8) & 0xFF) * inv + g_add;
        let g = (g + (g >> 8)) & 0x0000_FF00;
        *p = rb | g;
    }
}

#[inline(always)]
fn blend_pixel_swar(a: u32, inv: u32, rb_add: u32, g_add: u32) -> u32 {
    let rb = (a & 0x00FF_00FF) * inv + rb_add;
    let rb = ((rb + ((rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g = ((a >> 8) & 0xFF) * inv + g_add;
    let g = (g + (g >> 8)) & 0x0000_FF00;
    rb | g
}

fn fill_rect_clipped(buf: &mut [u32], bw: usize, bh: usize, x: i32, y: i32, w: i32, h: i32, color: u32) {
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(bw as i32);
    let y1 = (y + h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let col = color & 0x00FF_FFFF;
    let ux0 = x0 as usize;
    let ux1 = x1 as usize;
    for py in y0..y1 {
        let row = py as usize * bw;
        buf[row + ux0..row + ux1].fill(col);
    }
}

fn fill_rounded_rect_alpha(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    color: u32,
    alpha: u8,
) {
    if alpha >= 250 {
        fill_rounded_rect(buf, bw, bh, x, y, w, h, radius, color);
        return;
    }
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(bw as i32);
    let y1 = (y + h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let r = radius.clamp(0, w.min(h) / 2);
    let col = color & 0x00FF_FFFF;
    let t = alpha as u32;
    let inv = 255 - t;
    let rb_add = (col & 0x00FF_00FF) * t + 0x0080_0080;
    let g_add = ((col >> 8) & 0xFF) * t + 128;

    let mid_y0 = (y + r).clamp(y0, y1);
    let mid_y1 = (y + h - r).clamp(mid_y0, y1);

    // Top rounded band
    for py in y0..mid_y0 {
        let (lx, rx) = rounded_row_span(py - y, w, h, r);
        let sx0 = (x + lx).max(x0);
        let sx1 = (x + rx).min(x1);
        if sx0 < sx1 {
            let row = py as usize * bw;
            blend_span_swar(&mut buf[row + sx0 as usize..row + sx1 as usize], inv, rb_add, g_add);
        }
    }

    // Middle rectangular band: full-width contiguous SWAR blend
    let ux0 = x0 as usize;
    let ux1 = x1 as usize;
    for py in mid_y0..mid_y1 {
        let row = py as usize * bw;
        blend_span_swar(&mut buf[row + ux0..row + ux1], inv, rb_add, g_add);
    }

    // Bottom rounded band
    for py in mid_y1..y1 {
        let (lx, rx) = rounded_row_span(py - y, w, h, r);
        let sx0 = (x + lx).max(x0);
        let sx1 = (x + rx).min(x1);
        if sx0 < sx1 {
            let row = py as usize * bw;
            blend_span_swar(&mut buf[row + sx0 as usize..row + sx1 as usize], inv, rb_add, g_add);
        }
    }
}

fn draw_rounded_outline(buf: &mut [u32], bw: usize, bh: usize, rect: TextFieldRect, radius: i32, color: u32) {
    let x0 = rect.x.max(0);
    let y0 = rect.y.max(0);
    let x1 = (rect.x + rect.w).min(bw as i32);
    let y1 = (rect.y + rect.h).min(bh as i32);
    if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
        return;
    }
    let w = rect.w;
    let h = rect.h;
    let r = radius.clamp(0, w.min(h) / 2);
    let col = color & 0x00FF_FFFF;

    let fill_seg = |buf: &mut [u32], row: usize, a: i32, b: i32| {
        let sx0 = (rect.x + a).max(x0);
        let sx1 = (rect.x + b).min(x1);
        if sx0 < sx1 {
            buf[row + sx0 as usize..row + sx1 as usize].fill(col);
        }
    };

    if w <= 2 || h <= 2 {
        for py in y0..y1 {
            let (ol, or) = rounded_row_span(py - rect.y, w, h, r);
            fill_seg(buf, py as usize * bw, ol, or);
        }
        return;
    }

    let r_in = (r - 1).max(0);
    let band = r.max(1);
    let mid_y0 = (rect.y + band).clamp(y0, y1);
    let mid_y1 = (rect.y + h - band).clamp(mid_y0, y1);

    // Top rim + upper corners
    for py in y0..mid_y0 {
        let ry = py - rect.y;
        let row = py as usize * bw;
        let (ol, or) = rounded_row_span(ry, w, h, r);
        if ry == 0 {
            fill_seg(buf, row, ol, or);
        } else {
            let (il, ir) = rounded_row_span(ry - 1, w - 2, h - 2, r_in);
            fill_seg(buf, row, ol, il + 1);
            fill_seg(buf, row, ir + 1, or);
        }
    }

    // Straight vertical sides (only 2 edge pixels per row; zero interior work)
    let draw_left = rect.x >= x0 && rect.x < x1;
    let draw_right = rect.x + w - 1 >= x0 && rect.x + w - 1 < x1;
    if draw_left && draw_right {
        let lx = rect.x as usize;
        let rx = (rect.x + w - 1) as usize;
        for py in mid_y0..mid_y1 {
            let row = py as usize * bw;
            buf[row + lx] = col;
            buf[row + rx] = col;
        }
    } else if draw_left {
        let lx = rect.x as usize;
        for py in mid_y0..mid_y1 {
            buf[py as usize * bw + lx] = col;
        }
    } else if draw_right {
        let rx = (rect.x + w - 1) as usize;
        for py in mid_y0..mid_y1 {
            buf[py as usize * bw + rx] = col;
        }
    }

    // Bottom rim + lower corners
    for py in mid_y1..y1 {
        let ry = py - rect.y;
        let row = py as usize * bw;
        let (ol, or) = rounded_row_span(ry, w, h, r);
        if ry == h - 1 {
            fill_seg(buf, row, ol, or);
        } else {
            let (il, ir) = rounded_row_span(ry - 1, w - 2, h - 2, r_in);
            fill_seg(buf, row, ol, il + 1);
            fill_seg(buf, row, ir + 1, or);
        }
    }
}

fn draw_wavy_underline(buf: &mut [u32], bw: usize, bh: usize, x0: i32, x1: i32, y_base: i32, color: u32) {
    let sx = x0.max(0);
    let ex = x1.min(bw as i32);
    if sx >= ex || bw == 0 || bh == 0 || y_base + 2 < 0 || y_base - 1 >= bh as i32 {
        return;
    }
    let col = color & 0x00FF_FFFF;
    const WAVE_ALPHA: u32 = 140;
    const WAVE_INV: u32 = 255 - WAVE_ALPHA;
    let rb_add = (col & 0x00FF_00FF) * WAVE_ALPHA + 0x0080_0080;
    let g_add = ((col >> 8) & 0xFF) * WAVE_ALPHA + 128;

    if y_base >= 1 && y_base + 2 < bh as i32 && buf.len() >= bw.saturating_mul(bh) {
        let r_m1 = (y_base - 1) as usize * bw;
        let r_0 = y_base as usize * bw;
        let r_p1 = (y_base + 1) as usize * bw;
        let r_p2 = (y_base + 2) as usize * bw;
        let primary = [r_0, r_m1, r_0, r_p1];
        let secondary = [r_p1, r_0, r_p1, r_p2];
        let mut phase = ((sx - x0) & 3) as usize;
        for px in sx as usize..ex as usize {
            buf[primary[phase] + px] = col;
            let idx2 = secondary[phase] + px;
            buf[idx2] = blend_pixel_swar(buf[idx2], WAVE_INV, rb_add, g_add);
            phase = (phase + 1) & 3;
        }
        return;
    }

    for px in sx..ex {
        let phase = (px - x0) % 4;
        let dy = match phase {
            0 => 0,
            1 => -1,
            2 => 0,
            _ => 1,
        };
        let py = y_base + dy;
        if py >= 0 && py < bh as i32 {
            let idx = py as usize * bw + px as usize;
            if idx < buf.len() {
                buf[idx] = col;
            }
        }
        // Soft anti-aliased thicken vertically for readable red wave
        let py2 = py + 1;
        if py2 >= 0 && py2 < bh as i32 {
            let idx = py2 as usize * bw + px as usize;
            if idx < buf.len() {
                buf[idx] = blend_pixel_swar(buf[idx], WAVE_INV, rb_add, g_add);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use sex_font::gamma::blend;

    fn ref_point_in_rounded_rect(px: i32, py: i32, w: i32, h: i32, r: i32) -> bool {
        if px < 0 || py < 0 || px >= w || py >= h {
            return false;
        }
        if r <= 0 {
            return true;
        }
        let cx = if px < r {
            r - px - 1
        } else if px >= w - r {
            px - (w - r)
        } else {
            return true;
        };
        let cy = if py < r {
            r - py - 1
        } else if py >= h - r {
            py - (h - r)
        } else {
            return true;
        };
        cx * cx + cy * cy <= r * r
    }

    fn ref_draw_rounded_outline(buf: &mut [u32], bw: usize, bh: usize, rect: TextFieldRect, radius: i32, color: u32) {
        let x0 = rect.x.max(0);
        let y0 = rect.y.max(0);
        let x1 = (rect.x + rect.w).min(bw as i32);
        let y1 = (rect.y + rect.h).min(bh as i32);
        if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
            return;
        }
        let r = radius.clamp(0, rect.w.min(rect.h) / 2);
        let col = color & 0x00FF_FFFF;
        for py in y0..y1 {
            let ry = py - rect.y;
            let row = py as usize * bw;
            for px in x0..x1 {
                let rx = px - rect.x;
                if ref_point_in_rounded_rect(rx, ry, rect.w, rect.h, r)
                    && !ref_point_in_rounded_rect(rx - 1, ry - 1, rect.w - 2, rect.h - 2, (r - 1).max(0))
                {
                    buf[row + px as usize] = col;
                }
            }
        }
    }

    fn ref_fill_rounded_rect_alpha(
        buf: &mut [u32],
        bw: usize,
        bh: usize,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: i32,
        color: u32,
        alpha: u8,
    ) {
        if alpha >= 250 {
            fill_rounded_rect(buf, bw, bh, x, y, w, h, radius, color);
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(bw as i32);
        let y1 = (y + h).min(bh as i32);
        if x1 <= x0 || y1 <= y0 || buf.len() < bw.saturating_mul(bh) {
            return;
        }
        let r = radius.clamp(0, w.min(h) / 2);
        let col = color & 0x00FF_FFFF;
        for py in y0..y1 {
            let row = py as usize * bw;
            for px in x0..x1 {
                if ref_point_in_rounded_rect(px - x, py - y, w, h, r) {
                    let idx = row + px as usize;
                    buf[idx] = mix_rgb(buf[idx], col, alpha);
                }
            }
        }
    }

    #[test]
    fn outline_and_alpha_fill_match_reference_zero_lsb() {
        let bw = 48usize;
        let bh = 40usize;
        let bg: Vec<u32> = (0..bw * bh).map(|i| ((i as u32).wrapping_mul(0x0103_070B)) & 0x00FF_FFFF).collect();
        let mut fast = vec![0u32; bw * bh];
        let mut slow = vec![0u32; bw * bh];
        for &ox in &[-4, 0, 5, 38] {
            for &oy in &[-3, 0, 4, 32] {
                for w in [1, 2, 3, 4, 5, 10, 21, 32] {
                    for h in [1, 2, 3, 4, 5, 10, 19, 28] {
                        for r in [0, 1, 2, 3, 5, 8, 15, 25] {
                            let rect = TextFieldRect::new(ox, oy, w, h);
                            fast.copy_from_slice(&bg);
                            slow.copy_from_slice(&bg);
                            draw_rounded_outline(&mut fast, bw, bh, rect, r, 0x0060_A5FA);
                            ref_draw_rounded_outline(&mut slow, bw, bh, rect, r, 0x0060_A5FA);
                            assert_eq!(fast, slow, "outline mismatch rect={rect:?} r={r}");

                            for alpha in [0u8, 1, 120, 245, 249, 250, 255] {
                                fast.copy_from_slice(&bg);
                                slow.copy_from_slice(&bg);
                                fill_rounded_rect_alpha(&mut fast, bw, bh, ox, oy, w, h, r, 0x0014_161E, alpha);
                                ref_fill_rounded_rect_alpha(&mut slow, bw, bh, ox, oy, w, h, r, 0x0014_161E, alpha);
                                assert_eq!(fast, slow, "alpha fill mismatch rect={rect:?} r={r} a={alpha}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hoisted_gamma_blend_matches_sex_font_blend_exhaustively() {
        let colors = [0x0000_0000, 0x0011_131B, 0x0060_A5FA, 0x00EC_EEF4, 0x00FF_FFFF, 0x00F4_3F5E];
        let bgs = [0x0000_0000, 0x0011_131B, 0x0025_4B7C, 0x0080_8080, 0x00FF_FFFF, 0xAA12_3456];
        for &fg in &colors {
            let lut = enhance_lut(contrast_for(fg));
            let fr = to_linear((fg >> 16) as u8);
            let fg_lin = to_linear((fg >> 8) as u8);
            let fb = to_linear(fg as u8);
            for &bg in &bgs {
                for cov in 1u8..=255 {
                    assert_eq!(
                        blend_gamma_hoisted(fg, fr, fg_lin, fb, bg, cov, &lut),
                        blend(fg, bg, cov),
                        "fg={fg:#x} bg={bg:#x} cov={cov}"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_byte_at_point_matches_reference_in_normal_and_password_modes() {
        let ref_byte_at_point = |field: &RichTextInput, px: i32| -> usize {
            let raw = field.editor.text_str();
            if raw.is_empty() {
                return 0;
            }
            let target_x = px - (field.rect.x + field.padding_x) + field.scroll_x;
            if target_x <= 0 {
                return 0;
            }
            let disp: String = if field.editor.mode == TextMode::Password {
                raw.chars().map(|_| '•').collect()
            } else {
                String::from(raw)
            };
            let Some(font) = field.active_font() else { return raw.len(); };
            let size = (field.font_px.max(10) as u32) * 64;
            let mut pen = 0i32;
            let mut prev = None;
            let mut pos = Vec::new();
            for (bi, ch) in disp.char_indices() {
                pos.push((bi, pen / FX));
                if let Some((gf, id, gn)) = sex_font::stack::pick(font, ch, false) {
                    if let (Some(p), 0) = (prev, gn) {
                        pen += gf.kerning(p, id, size);
                    }
                    pen += gf.advance(id, size);
                    prev = (gn == 0).then_some(id);
                } else {
                    pen += (field.font_px / 2) * FX;
                    prev = None;
                }
            }
            pos.push((disp.len(), pen / FX));
            let mut best = pos.len() - 1;
            for w in 0..pos.len() - 1 {
                if target_x <= (pos[w].1 + pos[w + 1].1) / 2 {
                    best = w;
                    break;
                }
            }
            if field.editor.mode == TextMode::Password {
                raw.char_indices().nth(best).map_or(raw.len(), |(i, _)| i)
            } else {
                pos[best].0.min(raw.len())
            }
        };

        for mode in [TextMode::SingleLineProse, TextMode::Password, TextMode::Code] {
            let mut field = RichTextInput::new("AV To café résumé — hello world!", mode);
            field.rect = TextFieldRect::new(10, 10, 260, 32);
            field.scroll_x = 17;
            for px in -20..340 {
                assert_eq!(field.byte_at_point(px, 20), ref_byte_at_point(&field, px), "mode={mode:?} px={px}");
            }
        }
    }

    #[test]
    fn single_pass_measure_handles_utf8_adjacent_overflow_and_unsorted_spans() {
        let font = sex_font::resolve_font(false, sex_font::Weight::Regular, false);
        let mut text = String::new();
        let mut spans = Vec::new();
        for i in 0..40 {
            if i > 0 {
                text.push(' ');
            }
            let start = text.len();
            if i % 5 == 0 {
                text.push_str("café");
            } else {
                text.push_str("zqx");
            }
            spans.push(WordSpan { start, end: text.len() });
        }
        let cursor = spans[17].start;
        let sel = Some((spans[3].start, spans[29].end));
        let ac = Some((spans[39].start, spans[39].end));

        // 1. > 32 monotonic spans (exercises spell_overflow)
        let mut stack = [(0i32, 0i32); 32];
        let mut overflow = Vec::new();
        let m = measure_render_offsets(
            font.as_ref(),
            13,
            &text,
            false,
            cursor,
            sel,
            ac,
            &spans,
            &mut stack,
            &mut overflow,
        );
        assert!(m.used_overflow);
        assert_eq!(m.spell_len, spans.len());
        assert_eq!(m.caret_rel, measure_prefix_px_with(font.as_ref(), 13, &text, cursor, false));
        assert_eq!(
            m.sel_px,
            Some((
                measure_prefix_px_with(font.as_ref(), 13, &text, sel.unwrap().0, false),
                measure_prefix_px_with(font.as_ref(), 13, &text, sel.unwrap().1, false),
            ))
        );
        assert_eq!(
            m.ac_px,
            Some((
                measure_prefix_px_with(font.as_ref(), 13, &text, ac.unwrap().0, false),
                measure_prefix_px_with(font.as_ref(), 13, &text, ac.unwrap().1, false),
            ))
        );
        for (sp, &(x0, x1)) in spans.iter().zip(overflow.iter()) {
            assert_eq!(x0, measure_prefix_px_with(font.as_ref(), 13, &text, sp.start, false));
            assert_eq!(x1, measure_prefix_px_with(font.as_ref(), 13, &text, sp.end, false));
        }

        // 2. Adjacent back-to-back spans + unsorted fallback
        let adj = [
            WordSpan { start: 0, end: 5 },
            WordSpan { start: 5, end: 9 },
        ];
        let m_adj = measure_render_offsets(font.as_ref(), 13, "café zqx", false, 5, None, None, &adj, &mut stack, &mut overflow);
        assert!(!m_adj.used_overflow);
        assert_eq!(m_adj.spell_len, 2);
        assert_eq!(stack[0], (0, measure_prefix_px_with(font.as_ref(), 13, "café zqx", 5, false)));

        let unsorted = [spans[10], spans[2], WordSpan { start: 9999, end: 10000 }];
        let m_uns = measure_render_offsets(font.as_ref(), 13, &text, false, cursor, None, None, &unsorted, &mut stack, &mut overflow);
        assert_eq!(m_uns.spell_len, 2);
        assert_eq!(stack[0].0, measure_prefix_px_with(font.as_ref(), 13, &text, spans[10].start, false));
        assert_eq!(stack[1].1, measure_prefix_px_with(font.as_ref(), 13, &text, spans[2].end, false));
    }

    #[test]
    fn wavy_underline_matches_reference_for_fast_and_edge_clipped_paths() {
        let ref_wavy = |buf: &mut [u32], bw: usize, bh: usize, x0: i32, x1: i32, y_base: i32, color: u32| {
            let col = color & 0x00FF_FFFF;
            for px in x0.max(0)..x1.min(bw as i32) {
                let dy = match (px - x0) % 4 {
                    0 | 2 => 0,
                    1 => -1,
                    _ => 1,
                };
                let py = y_base + dy;
                if py >= 0 && py < bh as i32 {
                    let idx = py as usize * bw + px as usize;
                    if idx < buf.len() {
                        buf[idx] = col;
                    }
                }
                let py2 = py + 1;
                if py2 >= 0 && py2 < bh as i32 {
                    let idx = py2 as usize * bw + px as usize;
                    if idx < buf.len() {
                        buf[idx] = mix_rgb(buf[idx], col, 140);
                    }
                }
            }
        };
        let (bw, bh) = (40usize, 12usize);
        let bg: Vec<u32> = (0..bw * bh).map(|i| ((i as u32).wrapping_mul(0x0305_0701)) & 0x00FF_FFFF).collect();
        let mut fast = vec![0u32; bw * bh];
        let mut slow = vec![0u32; bw * bh];
        for x0 in [-7, -3, 0, 1, 2, 5, 35] {
            for x1 in [0, 12, 38, 45] {
                for y_base in [-2, -1, 0, 1, 5, 9, 10, 11, 12] {
                    fast.copy_from_slice(&bg);
                    slow.copy_from_slice(&bg);
                    draw_wavy_underline(&mut fast, bw, bh, x0, x1, y_base, 0x00F4_3F5E);
                    ref_wavy(&mut slow, bw, bh, x0, x1, y_base, 0x00F4_3F5E);
                    assert_eq!(fast, slow, "wavy mismatch x0={x0} x1={x1} y={y_base}");
                }
            }
        }
    }

    #[test]
    fn glyph_cache_enforces_entry_cap_on_blank_glyphs() {
        let Some(font) = sex_font::resolve_font(false, sex_font::Weight::Regular, false) else {
            return;
        };
        let Some((gf, space_id, _)) = sex_font::stack::pick(&font, ' ', false) else {
            return;
        };
        let mut cache = TextFieldGlyphCache::new();
        for i in 0..(GLYPH_GEN_MAX_ENTRIES + 128) {
            let key = GlyphKey {
                font_tag: 0,
                flags: 0,
                sub_rem: (i % 256) as i16,
                glyph: space_id.0.wrapping_add((i / 256) as u16),
                size: 13 * 64,
            };
            let g = cache.get_or_rasterize(key, gf, space_id, 13 * 64, 512, 13 * 256, 8, 16, Render::UI);
            assert_eq!(g.row_start, g.row_end);
            assert!(g.coverage.is_empty());
        }
        assert!(cache.hot.entries.len() <= GLYPH_GEN_MAX_ENTRIES);
        assert!(cache.warm.entries.len() <= GLYPH_GEN_MAX_ENTRIES);
        assert!(cache.hot.arena.is_empty());
        assert!(cache.warm.arena.is_empty());
    }
}
