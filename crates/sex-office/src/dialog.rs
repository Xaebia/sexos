// SPDX-License-Identifier: GPL-3.0-only
//! A modal question card over a dimmed window, drawn the same way in every office app:
//! the unsaved-changes question before closing or opening another file. Rounded-feel
//! card, bold title, wrapped message, buttons right-aligned with the default one filled
//! with the accent (KDE Breeze / macOS sheet look). The program keeps the state and the
//! keys (`sex_app::doc::unsaved_key`); this only paints and hit-tests.
use crate::{Canvas, Pen};
use alloc::vec::Vec;

const SCRIM: u32 = 0x00000000;
const SHADOW: u32 = 0x00000000;
/// The default button keeps the candy accent in every theme.
const ACCENT: u32 = 0x00d0306a;
const ON_ACCENT: u32 = 0x00ffffff;

/// The card's colours: the light look, or the person's theme ([`Look::from_tokens`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look { pub card: u32, pub edge: u32, pub ink: u32, pub dim: u32, pub button: u32 }

impl Look {
    pub const LIGHT: Look = Look { card: 0x00fcfcfc, edge: 0x00c9ccd1, ink: 0x00232629, dim: 0x005e6369, button: 0x00eff0f1 };
    /// Dialog colours from the theme: a dark card in dark mode, light in light mode.
    pub fn from_tokens(t: &sex_theme::Tokens) -> Look {
        let rgb = |c: u32| c & 0x00FF_FFFF;
        Look { card: rgb(t.surface), edge: rgb(t.border), ink: rgb(t.text), dim: rgb(t.text_dim), button: rgb(t.control) }
    }
}

/// Where the last drawn card put each button: (x, y, width, height), in `buttons` order.
pub struct Drawn { pub buttons: Vec<(i32, i32, i32, i32)> }

impl Drawn {
    /// The button index under (`x`, `y`), if any.
    pub fn hit(&self, x: i32, y: i32) -> Option<usize> {
        self.buttons.iter().position(|&(bx, by, bw, bh)| x >= bx && x < bx + bw && y >= by && y < by + bh)
    }
}

/// Paints the question over the whole canvas in the light look. `default` is the button
/// Enter presses.
pub fn draw(canvas: &mut Canvas, title: &str, message: &str, buttons: &[&str], default: usize) -> Drawn {
    draw_with(canvas, Look::LIGHT, title, message, buttons, default)
}

/// As [`draw`], in `look` (usually [`Look::from_tokens`] of the person's theme).
#[allow(non_snake_case)]
pub fn draw_with(canvas: &mut Canvas, look: Look, title: &str, message: &str, buttons: &[&str], default: usize) -> Drawn {
    let Look { card: CARD, edge: EDGE, ink: INK, dim: DIM, button: BUTTON } = look;
    let (w, h) = (canvas.width as i32, canvas.height as i32);
    canvas.tint(0, 0, w, h, SCRIM, 90);
    let mut bold = Pen::styled(false, sex_font::Style { bold: true, italic: false }, 15);
    let mut pen = Pen::sans(13);
    let card_w = 440.min(w.saturating_sub(32)).max(200);
    let pad = 20;
    let lines = wrap(&mut pen, message, card_w - 2 * pad);
    let lh = pen.line_height();
    let button_h = 30;
    let card_h = pad + bold.line_height() + 10 + lh * lines.len() as i32 + 20 + button_h + pad;
    let (x, y) = ((w - card_w) / 2, ((h - card_h) / 2).max(8));
    canvas.tint(x + 2, y + 6, card_w, card_h, SHADOW, 40);
    canvas.fill(x, y, card_w, card_h, CARD);
    canvas.frame(x, y, card_w, card_h, EDGE);
    let mut ty = y + pad;
    bold.text(canvas, x + pad, ty, title, INK, Some((x + pad, card_w - 2 * pad)));
    ty += bold.line_height() + 10;
    for line in &lines {
        pen.text(canvas, x + pad, ty, line, DIM, Some((x + pad, card_w - 2 * pad)));
        ty += lh;
    }
    // Buttons from the right edge leftwards, last button rightmost.
    let by = y + card_h - pad - button_h;
    let mut right = x + card_w - pad;
    let mut placed = Vec::with_capacity(buttons.len());
    for (i, label) in buttons.iter().enumerate().rev() {
        let lw = pen.measure(label);
        let bw = (lw + 32).max(84);
        let bx = right - bw;
        let primary = i == default;
        canvas.fill(bx, by, bw, button_h, if primary { ACCENT } else { BUTTON });
        if !primary { canvas.frame(bx, by, bw, button_h, EDGE); }
        let tx = bx + (bw - lw) / 2;
        pen.text(canvas, tx, by + (button_h - lh) / 2 + 1, label, if primary { ON_ACCENT } else { INK }, None);
        placed.push((bx, by, bw, button_h));
        right = bx - 8;
    }
    placed.reverse();
    Drawn { buttons: placed }
}

/// `text` broken into lines no wider than `width`, at spaces and at its own newlines.
/// Uses exact 24.8 fixed-point advance accumulation in O(N) with zero candidate allocations.
fn wrap(pen: &mut Pen, text: &str, width: i32) -> Vec<alloc::string::String> {
    let mut out = Vec::new();
    let space_fp = i64::from(pen.advance_of(' '));
    for para in text.split('\n') {
        let mut line = alloc::string::String::new();
        let mut line_fp = 0i64;
        for word in para.split(' ') {
            let word_fp = pen.measure_fp(word);
            if line.is_empty() {
                line.push_str(word);
                line_fp = word_fp;
            } else {
                let cand_fp = line_fp + space_fp + word_fp;
                let cand_px = (cand_fp / 256).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                if cand_px > width {
                    out.push(core::mem::take(&mut line));
                    line.push_str(word);
                    line_fp = word_fp;
                } else {
                    line.push(' ');
                    line.push_str(word);
                    line_fp = cand_fp;
                }
            }
        }
        out.push(line);
    }
    out
}
