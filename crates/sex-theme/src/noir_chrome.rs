// SPDX-License-Identifier: GPL-3.0-only
//! Desktop app chrome in the Noir look Tatami uses, for programs that paint their own
//! pixels: a cached proportional text renderer ([`Ink`]), the SexOS line icons, toolbar
//! icon buttons, document tabs, sidebar tree rows, text fields, menus, floating panels,
//! scroll bars and a status bar.
//!
//! Every widget draws into a [`Canvas`] (a `0x00RRGGBB` pixel slice) and returns the
//! rectangles the caller hit-tests, so the program keeps its own state and layout.
//! Quil is the first user; Linen/Loom keep their browse widgets in their own crate and
//! can switch to these where they fit (metrics match Linen's sidebar: 28 px rows,
//! 16 px icons, 16 px indent, Geist Medium 13 px).

use alloc::vec;
use alloc::vec::Vec;

use sex_font::gamma::{blend_with, contrast_for};
use sex_font::raster::{scratch_len, FX};
use sex_font::{Font, Render, Synthetic, Weight};

use crate::candy_ui::{
    blend_const_rgb_span, draw_candy_button, draw_candy_toolbar, fill_rounded_rect, mix_rgb,
    ButtonState, ButtonStyle, CandyPalette,
};
use crate::noir_ui::draw_noir_shadow;

/// A rectangle in window pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Rect { Rect { x, y, w, h } }
    pub const EMPTY: Rect = Rect { x: 0, y: 0, w: 0, h: 0 };
    pub fn contains(&self, x: i32, y: i32) -> bool {
        self.w > 0
            && self.h > 0
            && (x as i64) >= (self.x as i64)
            && (y as i64) >= (self.y as i64)
            && (x as i64) < (self.x as i64) + (self.w as i64)
            && (y as i64) < (self.y as i64) + (self.h as i64)
    }
    pub fn right(&self) -> i32 { self.x.saturating_add(self.w) }
    pub fn bottom(&self) -> i32 { self.y.saturating_add(self.h) }
    pub fn inset(&self, dx: i32, dy: i32) -> Rect {
        let w = ((self.w as i64) - 2 * (dx as i64)).clamp(0, i32::MAX as i64) as i32;
        let h = ((self.h as i64) - 2 * (dy as i64)).clamp(0, i32::MAX as i64) as i32;
        Rect { x: self.x.saturating_add(dx), y: self.y.saturating_add(dy), w, h }
    }
    pub fn is_empty(&self) -> bool { self.w <= 0 || self.h <= 0 }
}

/// A pixel buffer to draw into.
pub struct Canvas<'a> { pub px: &'a mut [u32], pub w: usize, pub h: usize }

impl<'a> Canvas<'a> {
    pub fn new(px: &'a mut [u32], w: usize, h: usize) -> Option<Canvas<'a>> {
        w.checked_mul(h).filter(|&n| px.len() >= n).map(|_| Canvas { px, w, h })
    }
    #[inline]
    fn clip(&self, r: Rect) -> Option<(usize, usize, usize, usize)> {
        if r.w <= 0 || r.h <= 0 || self.w == 0 || self.h == 0 {
            return None;
        }
        let max_w = self.w.min(i64::MAX as usize) as i64;
        let max_h = self.h.min(i64::MAX as usize) as i64;
        let x0 = (r.x as i64).clamp(0, max_w) as usize;
        let x1 = ((r.x as i64) + (r.w as i64)).clamp(0, max_w) as usize;
        let y0 = (r.y as i64).clamp(0, max_h) as usize;
        let y1 = ((r.y as i64) + (r.h as i64)).clamp(0, max_h) as usize;
        (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
    }
    pub fn fill(&mut self, r: Rect, c: u32) {
        let Some((x0, y0, x1, y1)) = self.clip(r) else { return };
        for y in y0..y1 { self.px[y * self.w + x0..y * self.w + x1].fill(c); }
    }
    /// `c` at `alpha` (of 255) over what is there.
    pub fn tint(&mut self, r: Rect, c: u32, alpha: u8) {
        let Some((x0, y0, x1, y1)) = self.clip(r) else { return };
        if alpha == 0 {
            for y in y0..y1 {
                for p in &mut self.px[y * self.w + x0..y * self.w + x1] { *p &= 0x00FF_FFFF; }
            }
            return;
        }
        for y in y0..y1 {
            blend_const_rgb_span(&mut self.px[y * self.w + x0..y * self.w + x1], c, alpha);
        }
    }
    pub fn round(&mut self, r: Rect, radius: i32, c: u32) { fill_rounded_rect(self.px, self.w, self.h, r.x, r.y, r.w, r.h, radius, c); }
    pub fn hline(&mut self, x: i32, y: i32, w: i32, c: u32) { self.fill(Rect::new(x, y, w, 1), c); }
    pub fn vline(&mut self, x: i32, y: i32, h: i32, c: u32) { self.fill(Rect::new(x, y, 1, h), c); }
    /// A rounded outline `t` pixels thick.
    pub fn ring(&mut self, r: Rect, radius: i32, t: i32, c: u32, inside: u32) {
        self.round(r, radius, c);
        self.round(r.inset(t, t), (radius - t).max(0), inside);
    }
    pub fn shadow(&mut self, r: Rect, radius: i32, spread: i32, strength: u8) {
        draw_noir_shadow(self.px, self.w, self.h, r.x, r.y, r.w, r.h, radius, spread, strength);
    }
}

/// Which Geist face text is drawn in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face { Regular, Medium, SemiBold, Mono }

impl Face {
    fn index(self) -> usize { match self { Face::Regular => 0, Face::Medium => 1, Face::SemiBold => 2, Face::Mono => 3 } }
}

const MAX_GLYPH: usize = 48;

/// SplitMix64 avalanche mixer for O(1) open-addressed cache probing.
#[inline]
const fn mix_hash64(mut k: u64) -> usize {
    k = (k ^ (k >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k = (k ^ (k >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (k ^ (k >> 31)) as usize
}

/// Compact `#![no_std]` + `alloc` open-addressed hash cache (O(1) lookup, zero `unsafe`).
struct FlatCache<K, V> {
    slots: Vec<Option<(K, V)>>,
    len: usize,
    max_entries: usize,
}

impl<K: Copy + Eq, V> FlatCache<K, V> {
    fn new(max_entries: usize) -> Self {
        Self { slots: Vec::new(), len: 0, max_entries }
    }

    #[inline]
    fn find(&self, key: K, hash: usize) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = hash & mask;
        loop {
            match &self.slots[idx] {
                Some((k, _)) if *k == key => return Some(idx),
                None => return None,
                Some(_) => idx = (idx + 1) & mask,
            }
        }
    }

    fn grow(&mut self, hash_fn: fn(K) -> usize) {
        let new_cap = (self.slots.len() * 2).max(64);
        let mut next: Vec<Option<(K, V)>> = Vec::with_capacity(new_cap);
        next.resize_with(new_cap, || None);
        let mask = new_cap - 1;
        for entry in self.slots.drain(..) {
            if let Some((k, v)) = entry {
                let mut idx = hash_fn(k) & mask;
                while next[idx].is_some() {
                    idx = (idx + 1) & mask;
                }
                next[idx] = Some((k, v));
            }
        }
        self.slots = next;
    }

    fn insert(&mut self, key: K, val: V, hash_fn: fn(K) -> usize) -> usize {
        if self.len > self.max_entries {
            for s in &mut self.slots {
                *s = None;
            }
            self.len = 0;
        }
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow(hash_fn);
        }
        let mask = self.slots.len() - 1;
        let mut idx = hash_fn(key) & mask;
        loop {
            match &self.slots[idx] {
                Some((k, _)) if *k == key => {
                    self.slots[idx] = Some((key, val));
                    return idx;
                }
                None => {
                    self.slots[idx] = Some((key, val));
                    self.len += 1;
                    return idx;
                }
                Some(_) => idx = (idx + 1) & mask,
            }
        }
    }
}

#[inline]
fn hash_glyph_key(k: u64) -> usize {
    mix_hash64(k)
}

#[inline]
fn hash_icon_key(k: (u64, usize, u32)) -> usize {
    mix_hash64(k.0 ^ (k.1 as u64).rotate_left(17) ^ ((k.2 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
}

/// Text and icons, with every glyph and icon rasterised once and kept.
pub struct Ink {
    fonts: [Option<Font<'static>>; 4],
    glyphs: FlatCache<u64, Vec<u8>>,
    icons: FlatCache<(u64, usize, u32), Vec<u32>>,
    acc: Vec<i32>,
}

impl Default for Ink { fn default() -> Self { Ink::new() } }

impl Ink {
    pub fn new() -> Ink {
        let f = |w| sex_font::resolve_font(false, w, false);
        Ink {
            fonts: [f(Weight::Regular), f(Weight::Medium), f(Weight::SemiBold), sex_font::resolve_font(true, Weight::Regular, false)],
            glyphs: FlatCache::new(6000),
            icons: FlatCache::new(512),
            acc: vec![0; scratch_len(MAX_GLYPH, MAX_GLYPH)],
        }
    }
    fn font(&self, face: Face) -> Option<&Font<'static>> { self.fonts[face.index()].as_ref().or(self.fonts[0].as_ref()) }

    /// Height of a line of `px` text, top to bottom.
    pub fn line_height(&self, face: Face, px: i32) -> i32 {
        let Some(font) = self.font(face) else { return px + 4 };
        let size = (px.clamp(6, 40) as u32) * 64;
        (((font.ascender(size) - font.descender(size)) / FX) + 2).clamp(px, MAX_GLYPH as i32)
    }

    /// Width of `text` in pixels.
    pub fn measure(&self, face: Face, px: i32, text: &str) -> i32 {
        let Some(font) = self.font(face) else { return text.chars().count() as i32 * px * 6 / 10 };
        let size = (px.clamp(6, 40) as u32) * 64;
        let mut pen = 0i32;
        let mut prev = None;
        let bold = face == Face::SemiBold;
        for ch in text.chars() {
            let Some((f, id, n)) = sex_font::stack::pick(font, ch, bold) else { pen += (px / 2) * FX; prev = None; continue };
            if let Some((pn, p)) = prev { if pn == n { pen += f.kerning(p, id, size); } }
            pen += f.advance(id, size);
            prev = Some((n, id));
        }
        (pen + FX - 1) / FX
    }

    /// Draws `text` with its top-left at (x, y), clipped to `max_w`; returns where it ended.
    #[allow(clippy::too_many_arguments)]
    pub fn text(&mut self, c: &mut Canvas, x: i32, y: i32, max_w: i32, px: i32, face: Face, color: u32, text: &str) -> i32 {
        if max_w <= 2 || text.is_empty() || c.w == 0 || c.h == 0 { return x; }
        let fi = face.index();
        let Some(font) = self.fonts[fi].as_ref().or(self.fonts[0].as_ref()) else { return x };
        let px_size = px.clamp(6, 40) as usize;
        let size = (px_size * 64) as u32;
        let asc = font.ascender(size);
        let line_h = self.line_height(face, px) as usize;
        let cw64 = c.w.min(i32::MAX as usize) as i64;
        let ch64 = c.h.min(i32::MAX as usize) as i64;
        let limit = ((x as i64) + (max_w as i64)).min(cw64);
        let pad = 2usize;
        let render = Render::ui_for(color);
        let k = contrast_for(color);
        let mut pen = (x as i64) * (FX as i64);
        let mut prev = None;
        let font = self.fonts[fi].as_ref().or(self.fonts[0].as_ref()).unwrap();
        let bold = face == Face::SemiBold;
        let y64 = y as i64;
        let r0 = (-y64).clamp(0, line_h as i64) as usize;
        let r1 = (ch64 - y64).clamp(0, line_h as i64) as usize;
        let min_px = (x as i64).max(0);
        for ch in text.chars() {
            if pen / (FX as i64) >= limit - 1 { break; }
            let Some((f, id, n)) = sex_font::stack::pick(font, ch, bold) else { pen += ((px / 2) as i64) * (FX as i64); prev = None; continue };
            if let Some((pn, p)) = prev { if pn == n { pen += f.kerning(p, id, size) as i64; } }
            let adv = f.advance(id, size) as i64;
            if (pen + adv) / (FX as i64) > limit + 1 && pen > (x as i64) * (FX as i64) { break; }
            if ch != ' ' {
                let gx0 = (pen / (FX as i64)) - pad as i64;
                let gw = ((adv / (FX as i64)).max(1) as usize + 2 * pad + 2).min(MAX_GLYPH);
                let frac = (pen - (pen / (FX as i64)) * (FX as i64)).clamp(0, (FX - 1) as i64) as i32;
                let phase = ((frac * 4) / FX).clamp(0, 3) as u64;
                let sub = (phase as i32 * FX / 4) + pad as i32 * FX;
                let key = (fi as u64) << 60 | (render.darken as u64) << 59 | (ch as u64 & 0x1f_ffff) << 32 | (px_size as u64) << 16 | phase << 8 | gw as u64;
                let slot = if let Some(idx) = self.glyphs.find(key, hash_glyph_key(key)) {
                    idx
                } else {
                    let mut out = vec![0u8; gw * line_h];
                    self.acc.fill(0);
                    if !f.draw_rendered(id, size, sub, asc + FX, gw, line_h, &mut self.acc, &mut out, Synthetic::NONE, render) {
                        out.fill(0);
                    }
                    self.glyphs.insert(key, out, hash_glyph_key)
                };
                let cov = &self.glyphs.slots[slot].as_ref().unwrap().1;
                let c0 = (min_px - gx0).clamp(0, gw as i64) as usize;
                let c1 = (limit - gx0).clamp(0, gw as i64) as usize;
                if r0 < r1 && c0 < c1 {
                    let dst_x0 = (gx0 + c0 as i64) as usize;
                    let span_w = c1 - c0;
                    for row in r0..r1 {
                        let off = (y64 + row as i64) as usize * c.w + dst_x0;
                        let grow = row * gw + c0;
                        for (dst, &a) in c.px[off..off + span_w].iter_mut().zip(&cov[grow..grow + span_w]) {
                            if a == 0 { continue; }
                            *dst = blend_with(color, *dst, a, k) & 0x00FF_FFFF;
                        }
                    }
                }
            }
            pen += adv;
            prev = Some((n, id));
        }
        ((pen + (FX as i64) - 1) / (FX as i64)).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }

    /// Like [`Ink::text`], but ends in "…" when it does not fit.
    /// Single-pass O(N) prefix-width scan matching exact kerning and UTF-8 boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn text_fit(&mut self, c: &mut Canvas, x: i32, y: i32, max_w: i32, px: i32, face: Face, color: u32, text: &str) -> i32 {
        if text.is_empty() {
            return x;
        }
        let Some(font) = self.font(face) else {
            let full_w = text.chars().count() as i32 * px * 6 / 10;
            if full_w <= max_w {
                return self.text(c, x, y, max_w, px, face, color, text);
            }
            let ell = px * 6 / 10;
            let mut end = 0usize;
            let mut count = 0i32;
            for (idx, ch) in text.char_indices() {
                let next = idx + ch.len_utf8();
                if next == text.len() { break; }
                count += 1;
                if count * px * 6 / 10 + ell <= max_w {
                    end = next;
                }
            }
            let e = self.text(c, x, y, max_w, px, face, color, &text[..end]);
            return self.text(c, e, y, max_w - (e - x), px, face, color, "…");
        };
        let size = (px.clamp(6, 40) as u32) * 64;
        let bold = face == Face::SemiBold;
        let ell_adv = match sex_font::stack::pick(font, '…', bold) {
            Some((f, id, _)) => f.advance(id, size),
            None => (px / 2) * FX,
        };
        let ell = (ell_adv + FX - 1) / FX;
        let mut pen = 0i32;
        let mut prev = None;
        let mut last_fit = 0usize;
        for (idx, ch) in text.char_indices() {
            let next = idx + ch.len_utf8();
            match sex_font::stack::pick(font, ch, bold) {
                Some((f, id, n)) => {
                    if let Some((pn, p)) = prev {
                        if pn == n { pen += f.kerning(p, id, size); }
                    }
                    pen += f.advance(id, size);
                    prev = Some((n, id));
                }
                None => {
                    pen += (px / 2) * FX;
                    prev = None;
                }
            }
            if next < text.len() && (pen + FX - 1) / FX + ell <= max_w {
                last_fit = next;
            }
        }
        if (pen + FX - 1) / FX <= max_w {
            return self.text(c, x, y, max_w, px, face, color, text);
        }
        let e = self.text(c, x, y, max_w, px, face, color, &text[..last_fit]);
        self.text(c, e, y, max_w - (e - x), px, face, color, "…")
    }

    /// Single-pass O(N) backward suffix scan returning `(start, width)` for the smallest
    /// UTF-8 byte offset `start <= text.len()` where `measure(face, px, &text[start..]) <= limit`.
    fn fit_suffix_start(&self, face: Face, px: i32, text: &str, limit: i32) -> (usize, i32) {
        let Some(font) = self.font(face) else {
            let mut best = (text.len(), 0);
            let mut count = 0i32;
            for (idx, _) in text.char_indices().rev() {
                count += 1;
                let w = count * px * 6 / 10;
                if w <= limit {
                    best = (idx, w);
                }
            }
            return best;
        };
        let size = (px.clamp(6, 40) as u32) * 64;
        let bold = face == Face::SemiBold;
        let mut pen = 0i32;
        let mut next_glyph = None;
        let mut best = (text.len(), 0);
        for (idx, ch) in text.char_indices().rev() {
            match sex_font::stack::pick(font, ch, bold) {
                Some((f, id, n)) => {
                    if let Some((nn, nid)) = next_glyph {
                        if nn == n { pen += f.kerning(id, nid, size); }
                    }
                    pen += f.advance(id, size);
                    next_glyph = Some((n, id));
                }
                None => {
                    pen += (px / 2) * FX;
                    next_glyph = None;
                }
            }
            let w = (pen + FX - 1) / FX;
            if w <= limit {
                best = (idx, w);
            }
        }
        best
    }

    /// Draws `text` vertically centred in `r`, starting at its left plus `pad`.
    #[allow(clippy::too_many_arguments)]
    pub fn label(&mut self, c: &mut Canvas, r: Rect, pad: i32, px: i32, face: Face, color: u32, text: &str) -> i32 {
        let lh = self.line_height(face, px);
        self.text_fit(c, r.x + pad, r.y + (r.h - lh) / 2, r.w - pad, px, face, color, text)
    }

    /// Draws `text` centred in `r`.
    pub fn centered(&mut self, c: &mut Canvas, r: Rect, px: i32, face: Face, color: u32, text: &str) {
        let w = self.measure(face, px, text).min(r.w);
        let lh = self.line_height(face, px);
        self.text_fit(c, r.x + (r.w - w) / 2, r.y + (r.h - lh) / 2, r.w, px, face, color, text);
    }

    /// Draws SexOS icon `name` of `kind` (`sex_icons::Kind::Line` icons in `color`)
    /// `side` pixels square, top-left at (x, y). `false` when the icon is unknown.
    #[allow(clippy::too_many_arguments)]
    pub fn icon(&mut self, c: &mut Canvas, kind: sex_icons::Kind, name: &str, x: i32, y: i32, side: usize, color: u32) -> bool {
        let Some(area) = side.checked_mul(side) else { return false };
        if side == 0 { return false; }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in name.bytes().chain([kind as u8]) { h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3); }
        let key = (h, side, color);
        let slot = if let Some(idx) = self.icons.find(key, hash_icon_key(key)) {
            idx
        } else {
            let (acc_len, mask_len) = sex_icons::scratch(side);
            let mut acc = vec![0i32; acc_len];
            let mut mask = vec![0u8; mask_len];
            let mut out = vec![0u32; area];
            let pal = sex_icons::Palette::with_ink(color);
            if !sex_icons::draw(kind, name, side, &pal, &mut acc, &mut mask, &mut out) {
                return false;
            }
            self.icons.insert(key, out, hash_icon_key)
        };
        let img = &self.icons.slots[slot].as_ref().unwrap().1;
        let x64 = x as i64;
        let y64 = y as i64;
        let cw64 = c.w.min(i64::MAX as usize) as i64;
        let ch64 = c.h.min(i64::MAX as usize) as i64;
        let s64 = side.min(i64::MAX as usize) as i64;
        let r0 = (-y64).clamp(0, s64) as usize;
        let r1 = (ch64 - y64).clamp(0, s64) as usize;
        let c0 = (-x64).clamp(0, s64) as usize;
        let c1 = (cw64 - x64).clamp(0, s64) as usize;
        if r0 < r1 && c0 < c1 {
            let dst_x0 = (x64 + c0 as i64) as usize;
            let span_w = c1 - c0;
            for row in r0..r1 {
                let off = (y64 + row as i64) as usize * c.w + dst_x0;
                let irow = row * side + c0;
                for (dst, &s) in c.px[off..off + span_w].iter_mut().zip(&img[irow..irow + span_w]) {
                    let a = (s >> 24) as u8;
                    if a == 0 { continue; }
                    if a == 255 {
                        *dst = s & 0xFF_FFFF;
                    } else {
                        *dst = mix_rgb(*dst, s & 0xFF_FFFF, a);
                    }
                }
            }
        }
        true
    }
}

/// How a control is being touched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch { pub hover: bool, pub pressed: bool, pub active: bool, pub disabled: bool }

impl Touch {
    pub const REST: Touch = Touch { hover: false, pressed: false, active: false, disabled: false };
    pub fn hover(on: bool) -> Touch { Touch { hover: on, ..Touch::REST } }
    fn state(self) -> ButtonState { if self.pressed { ButtonState::Pressed } else if self.hover { ButtonState::Hover } else { ButtonState::Rest } }
}

/// The top bar behind the toolbar's buttons, with its bottom hairline.
pub fn toolbar(c: &mut Canvas, pal: &CandyPalette, r: Rect) {
    draw_candy_toolbar(c.px, c.w, c.h, r.x, r.y, r.w, r.h, pal);
    c.hline(r.x, r.bottom() - 1, r.w, pal.hairline);
}

/// A square toolbar button showing line icon `icon`.
pub fn icon_button(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, icon: &str, t: Touch) {
    if t.active || t.hover || t.pressed {
        let style = if t.active { ButtonStyle::Active } else { ButtonStyle::Subtle };
        draw_candy_button(c.px, c.w, c.h, r.x, r.y, r.w, r.h, 7, style, t.state(), pal);
    }
    let side = if r.h >= 30 { 18 } else { 16 };
    let color = if t.disabled { pal.text_disabled } else if t.active { pal.text } else if t.hover { pal.text } else { mix_rgb(pal.text_dim, pal.text, 90) };
    ink.icon(c, sex_icons::Kind::Line, icon, r.x + (r.w - side as i32) / 2, r.y + (r.h - side as i32) / 2, side, color);
}

/// A pill button with a text label (and an optional leading icon).
pub fn text_button(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, icon: Option<&str>, label: &str, primary: bool, t: Touch) {
    let style = if t.disabled { ButtonStyle::Disabled } else if primary { ButtonStyle::Primary } else if t.active { ButtonStyle::Active } else { ButtonStyle::Normal };
    draw_candy_button(c.px, c.w, c.h, r.x, r.y, r.w, r.h, 7, style, t.state(), pal);
    let color = if t.disabled { pal.text_disabled } else if primary { pal.text_on_accent } else { pal.text };
    let tw = ink.measure(Face::Medium, 13, label) + if icon.is_some() { 22 } else { 0 };
    let mut x = r.x + (r.w - tw) / 2;
    if let Some(i) = icon { ink.icon(c, sex_icons::Kind::Line, i, x, r.y + (r.h - 16) / 2, 16, color); x += 22; }
    ink.label(c, Rect::new(x, r.y, r.right() - x, r.h), 0, 13, Face::Medium, color, label);
}

/// Width of a text button holding `label`.
pub fn text_button_width(ink: &Ink, icon: bool, label: &str) -> i32 { ink.measure(Face::Medium, 13, label) + 28 + if icon { 22 } else { 0 } }

/// A thin vertical divider between toolbar groups.
pub fn divider(c: &mut Canvas, pal: &CandyPalette, x: i32, y: i32, h: i32) { c.vline(x, y + h / 4, h / 2, pal.hairline); }

/// What a document tab drew where.
#[derive(Clone, Copy, Debug, Default)]
pub struct TabParts { pub tab: Rect, pub close: Rect }

/// Width a document tab wants for `label`.
pub fn tab_width(ink: &Ink, label: &str) -> i32 { (ink.measure(Face::Medium, 13, label) + 30 + 26 + 16).clamp(110, 240) }

/// A document tab: file icon, name, and a close button that shows on hover (a dot
/// when the document has unsaved changes, as KDE and macOS do).
#[allow(clippy::too_many_arguments)]
pub fn doc_tab(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, label: &str, file_icon: &str, active: bool, modified: bool, t: Touch, close_hover: bool) -> TabParts {
    let body = Rect::new(r.x, r.y + 4, r.w, r.h - 4);
    if active {
        c.round(Rect::new(body.x, body.y, body.w, body.h + 8), 8, pal.bg);
        c.fill(Rect::new(body.x + 8, body.y, body.w - 16, 2), pal.accent);
    } else if t.hover {
        c.round(Rect::new(body.x + 2, body.y + 2, body.w - 4, body.h - 6), 7, mix_rgb(pal.panel, pal.text, 14));
    }
    let fg = if active { pal.text } else { pal.text_dim };
    ink.icon(c, sex_icons::Kind::File, file_icon, body.x + 12, body.y + (body.h - 16) / 2, 16, fg);
    let close = Rect::new(body.right() - 28, body.y + (body.h - 20) / 2, 20, 20);
    ink.label(c, Rect::new(body.x + 34, body.y, close.x - body.x - 38, body.h), 0, 13, Face::Medium, fg, label);
    if close_hover {
        c.round(close, 5, mix_rgb(pal.panel, pal.text, 40));
    }
    if t.hover || active && !modified || close_hover {
        if !(modified && !t.hover && !close_hover) {
            ink.icon(c, sex_icons::Kind::Line, "close", close.x + 3, close.y + 3, 14, if close_hover { pal.text } else { pal.text_dim });
        }
    }
    if modified && !t.hover && !close_hover {
        c.round(Rect::new(close.x + 6, close.y + 6, 8, 8), 4, pal.accent);
    }
    if !active { c.vline(r.right() - 1, body.y + 8, body.h - 14, pal.hairline); }
    TabParts { tab: r, close }
}

/// A sidebar section heading in small dim capitals.
pub fn section_header(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, text: &str) {
    ink.label(c, r, 14, 11, Face::SemiBold, pal.text_dim, text);
}

/// Sidebar tree row metrics, shared with Linen.
pub const ROW_H: i32 = 28;
pub const INDENT: i32 = 16;

/// A file tree row: disclosure arrow for folders, file icon, name.
#[allow(clippy::too_many_arguments)]
pub fn tree_row(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, depth: usize, dir: bool, open: bool, name: &str, file_icon: &str, selected: bool, focused: bool, hover: bool) {
    let bar = Rect::new(r.x + 8, r.y + 1, r.w - 16, r.h - 2);
    if selected {
        c.round(bar, 6, mix_rgb(pal.panel, pal.accent, if focused { 84 } else { 44 }));
    } else if hover {
        c.round(bar, 6, mix_rgb(pal.panel, pal.text, 12));
    }
    let x = r.x + 12 + depth as i32 * INDENT;
    let fg = if selected && focused { pal.text } else { mix_rgb(pal.text_dim, pal.text, 150) };
    if dir {
        ink.icon(c, sex_icons::Kind::Line, if open { "chevron-down" } else { "chevron-right" }, x, r.y + (r.h - 12) / 2, 12, pal.text_dim);
    }
    ink.icon(c, sex_icons::Kind::File, if dir { "folder" } else { file_icon }, x + 14, r.y + (r.h - 16) / 2, 16, fg);
    ink.label(c, Rect::new(x + 36, r.y, r.right() - x - 44, r.h), 0, 13, Face::Medium, fg, name);
}

/// A single-line text field. `caret` is the caret's byte offset in `text`, if focused.
#[allow(clippy::too_many_arguments)]
pub fn text_field(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, icon: Option<&str>, text: &str, placeholder: &str, caret: Option<usize>) {
    let focused = caret.is_some();
    c.ring(r, 7, 1, if focused { mix_rgb(pal.rim, pal.text, 110) } else { pal.rim }, pal.well);
    let mut x = r.x + 10;
    if let Some(i) = icon { ink.icon(c, sex_icons::Kind::Line, i, x, r.y + (r.h - 14) / 2, 14, pal.text_dim); x += 22; }
    let inner = Rect::new(x, r.y, r.right() - x - 8, r.h);
    if text.is_empty() {
        ink.label(c, inner, 0, 13, Face::Regular, pal.text_disabled, placeholder);
    } else {
        // Keep the caret in view: drop leading characters until it fits (single O(N) pass).
        let mut at = caret.unwrap_or(text.len()).min(text.len());
        while at > 0 && !text.is_char_boundary(at) {
            at -= 1;
        }
        let (start, caret_w) = ink.fit_suffix_start(Face::Regular, 13, &text[..at], inner.w - 4);
        ink.label(c, inner, 0, 13, Face::Regular, pal.text, &text[start..]);
        if caret.is_some() {
            let cx = inner.x + caret_w;
            c.fill(Rect::new(cx, r.y + 6, 2, r.h - 12), pal.accent);
        }
    }
    if text.is_empty() {
        if focused { c.fill(Rect::new(inner.x, r.y + 6, 2, r.h - 12), pal.accent); }
    }
}

/// A floating card (palette, dialog) with a soft shadow.
pub fn panel(c: &mut Canvas, pal: &CandyPalette, r: Rect) {
    c.shadow(r, 12, 18, 120);
    c.ring(r, 12, 1, pal.rim, pal.card);
}

/// One row of a [`menu`].
#[derive(Clone, Copy, Debug)]
pub struct MenuItem<'a> { pub label: &'a str, pub shortcut: &'a str, pub icon: &'a str, pub checked: bool, pub enabled: bool }

impl<'a> MenuItem<'a> {
    pub const SEPARATOR: MenuItem<'static> = MenuItem { label: "", shortcut: "", icon: "", checked: false, enabled: false };
    pub const fn new(label: &'a str, shortcut: &'a str) -> MenuItem<'a> { MenuItem { label, shortcut, icon: "", checked: false, enabled: true } }
    pub const fn icon(self, icon: &'a str) -> MenuItem<'a> { MenuItem { icon, ..self } }
    pub const fn checked(self, on: bool) -> MenuItem<'a> { MenuItem { checked: on, ..self } }
    pub fn is_separator(&self) -> bool { self.label.is_empty() }
}

pub const MENU_ROW: i32 = 28;
pub const MENU_SEP: i32 = 9;

/// Size of a menu holding `items`.
pub fn menu_size(ink: &Ink, items: &[MenuItem]) -> (i32, i32) {
    let mut w = 160;
    let mut h = 12;
    for it in items {
        if it.is_separator() { h += MENU_SEP; continue; }
        w = w.max(ink.measure(Face::Regular, 13, it.label) + ink.measure(Face::Regular, 12, it.shortcut) + 36 + 28 + 24);
        h += MENU_ROW;
    }
    (w, h)
}

/// The row of `items` at window point (x, y) in a menu drawn at `r`.
pub fn menu_hit(r: Rect, items: &[MenuItem], x: i32, y: i32) -> Option<usize> {
    if !r.contains(x, y) { return None; }
    let mut top = r.y + 6;
    for (i, it) in items.iter().enumerate() {
        let h = if it.is_separator() { MENU_SEP } else { MENU_ROW };
        if y >= top && y < top + h { return (!it.is_separator() && it.enabled).then_some(i); }
        top += h;
    }
    None
}

/// A drop-down or context menu; `hover` is the highlighted row.
pub fn menu(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, r: Rect, items: &[MenuItem], hover: Option<usize>) {
    c.shadow(r, 10, 14, 130);
    c.ring(r, 10, 1, pal.rim, mix_rgb(pal.card, pal.panel, 60));
    let mut y = r.y + 6;
    for (i, it) in items.iter().enumerate() {
        if it.is_separator() { c.hline(r.x + 12, y + MENU_SEP / 2, r.w - 24, pal.hairline); y += MENU_SEP; continue; }
        let row = Rect::new(r.x + 6, y, r.w - 12, MENU_ROW);
        let on = hover == Some(i) && it.enabled;
        if on { c.round(row, 6, pal.accent); }
        let fg = if !it.enabled { pal.text_disabled } else if on { pal.text_on_accent } else { pal.text };
        if it.checked { ink.icon(c, sex_icons::Kind::Line, "check", row.x + 6, row.y + 7, 14, fg); }
        else if !it.icon.is_empty() { ink.icon(c, sex_icons::Kind::Line, it.icon, row.x + 6, row.y + 7, 14, if on { fg } else { pal.text_dim }); }
        ink.label(c, Rect::new(row.x + 28, row.y, row.w - 28, row.h), 0, 13, Face::Regular, fg, it.label);
        if !it.shortcut.is_empty() {
            let sw = ink.measure(Face::Regular, 12, it.shortcut);
            ink.label(c, Rect::new(row.right() - sw - 10, row.y, sw + 4, row.h), 0, 12, Face::Regular, if on { fg } else { pal.text_dim }, it.shortcut);
        }
        y += MENU_ROW;
    }
}

/// A slim overlay scroll bar for `total` rows of which `visible` show from `first`;
/// returns the thumb (empty when everything fits).
pub fn scrollbar(c: &mut Canvas, pal: &CandyPalette, track: Rect, total: usize, visible: usize, first: usize, hover: bool) -> Rect {
    if total <= visible || track.h < 20 { return Rect::EMPTY; }
    let th = ((track.h as u128 * visible as u128 / total as u128) as i32).max(28).min(track.h);
    let span = (total - visible) as u128;
    let ty = track.y.saturating_add((((track.h - th) as u128 * first.min(total - visible) as u128) / span.max(1)) as i32);
    let w = if hover { 8 } else { 6 };
    let thumb = Rect::new(track.right() - w - 2, ty, w, th);
    if hover { c.tint(track, pal.text, 10); }
    c.round(thumb, w / 2, mix_rgb(pal.bg, pal.text, if hover { 120 } else { 70 }));
    thumb
}

/// The status bar along the bottom of a window.
pub fn status_bar(c: &mut Canvas, pal: &CandyPalette, r: Rect) {
    c.fill(r, pal.panel);
    c.hline(r.x, r.y, r.w, pal.hairline);
}

/// A status bar item drawn right-aligned ending at `right`; returns its rectangle.
pub fn status_item(c: &mut Canvas, ink: &mut Ink, pal: &CandyPalette, bar: Rect, right: i32, text: &str, hover: bool) -> Rect {
    let w = ink.measure(Face::Regular, 12, text) + 20;
    let r = Rect::new(right - w, bar.y + 3, w, bar.h - 6);
    if hover { c.round(r, 5, mix_rgb(pal.panel, pal.text, 22)); }
    ink.label(c, r, 10, 12, Face::Regular, if hover { pal.text } else { pal.text_dim }, text);
    r
}
