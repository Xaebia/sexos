// SPDX-License-Identifier: GPL-3.0-only
//! Text: Geist Sans for interface text, Geist Mono for code and numbers, measured and
//! drawn at any size with sex-font's outline rasterizer, glyphs kept once drawn.
//!
//! Characters Geist lacks come from Geist Mono, then (with the `fallback-fonts`
//! feature) from the Noto fallback set: CJK, Arabic, Hebrew, Devanagari, Thai and
//! symbols. Shaping and bidi (sex-shape) join later; interface strings are drawn in
//! logical order with pair kerning.
use alloc::collections::BTreeMap;
#[cfg(feature = "color-emoji")]
use alloc::vec;
use alloc::vec::Vec;

use sex_font::{Font, GlyphId, Render, Style, Synthetic};

/// A typeface: Geist Sans or Geist Mono, regular, bold, italic or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Face { pub mono: bool, pub style: Style }

#[allow(non_upper_case_globals)]
impl Face {
    pub const Sans: Face = Face { mono: false, style: Style::REGULAR };
    pub const Mono: Face = Face { mono: true, style: Style::REGULAR };
    /// This face in bold.
    pub const fn bold(self) -> Face { Face { mono: self.mono, style: Style { bold: true, italic: self.style.italic } } }
    /// This face in italic.
    pub const fn italic(self) -> Face { Face { mono: self.mono, style: Style { bold: self.style.bold, italic: true } } }
    /// This face with `style`.
    pub const fn with(self, style: Style) -> Face { Face { mono: self.mono, style } }
    /// Font id of the Geist file: 0..4 Sans, 4..8 Mono.
    fn id(self) -> u8 { (self.mono as u8) * 4 + self.style.index() as u8 }
}

/// One drawn glyph: coverage bytes and where they sit relative to the pen.
pub struct Glyph {
    pub w: usize,
    pub h: usize,
    /// Pixels from the pen position to the bitmap's left edge (negative: left of it).
    pub left: i32,
    /// Pixels from the baseline up to the bitmap's top edge.
    pub top: i32,
    pub coverage: Vec<u8>,
}

/// Borrowed view of a cached glyph backed directly by the contiguous arena.
#[derive(Clone, Copy, Debug)]
pub struct GlyphRef<'a> {
    pub w: usize,
    pub h: usize,
    /// Pixels from the pen position to the bitmap's left edge (negative: left of it).
    pub left: i32,
    /// Pixels from the baseline up to the bitmap's top edge.
    pub top: i32,
    pub coverage: &'a [u8],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key { font: u8, glyph: u16, size: u32, phase: u8, style: u8, dark: bool }

const EMPTY_SLOT: u32 = u32::MAX;
const INITIAL_SLOTS: usize = 256;

#[inline]
fn hash_key(k: Key) -> u64 {
    let lo = (k.size as u64)
        | ((k.glyph as u64) << 32)
        | ((k.font as u64) << 48)
        | ((k.phase as u64) << 56);
    let hi = (k.style as u64) | ((k.dark as u64) << 8);
    let mut h = lo ^ hi.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[derive(Clone, Copy)]
struct CacheEntry {
    key: Key,
    offset: u32,
    len: u32,
    w: u32,
    h: u32,
    left: i32,
    top: i32,
}

/// One generation of the flat open-addressed, contiguous-arena glyph cache.
struct GlyphGen {
    /// Power-of-two table mapping hash slot -> index in `entries` (or `EMPTY_SLOT`).
    slots: Vec<u32>,
    entries: Vec<CacheEntry>,
    /// Single contiguous bitmap arena holding every cached glyph in this generation.
    arena: Vec<u8>,
}

impl GlyphGen {
    fn new() -> Self {
        Self { slots: Vec::new(), entries: Vec::new(), arena: Vec::new() }
    }

    #[inline]
    fn find_slot(&self, key: Key) -> (usize, Option<usize>) {
        let mask = self.slots.len() - 1;
        let mut idx = (hash_key(key) as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                return (idx, None);
            }
            let entry_idx = slot as usize;
            if self.entries[entry_idx].key == key {
                return (idx, Some(entry_idx));
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Grows `slots` if needed to keep load <= 70%. Returns `true` if `slots` changed.
    fn ensure_room_for_one(&mut self) -> bool {
        if self.slots.is_empty() {
            self.slots.resize(INITIAL_SLOTS, EMPTY_SLOT);
            return true;
        }
        if (self.entries.len() + 1) * 10 > self.slots.len() * 7 {
            let new_cap = self.slots.len() * 2;
            self.slots.clear();
            self.slots.resize(new_cap, EMPTY_SLOT);
            let mask = new_cap - 1;
            for (ei, e) in self.entries.iter().enumerate() {
                let mut idx = (hash_key(e.key) as usize) & mask;
                while self.slots[idx] != EMPTY_SLOT {
                    idx = (idx + 1) & mask;
                }
                self.slots[idx] = ei as u32;
            }
            return true;
        }
        false
    }

    #[inline]
    fn insert_at(&mut self, slot_idx: usize, entry: CacheEntry) -> usize {
        let ei = self.entries.len();
        self.entries.push(entry);
        self.slots[slot_idx] = ei as u32;
        ei
    }

    fn insert(&mut self, entry: CacheEntry) -> usize {
        self.ensure_room_for_one();
        let (slot_idx, _) = self.find_slot(entry.key);
        self.insert_at(slot_idx, entry)
    }

    #[inline]
    fn get_ref(&self, entry_idx: usize) -> GlyphRef<'_> {
        let e = &self.entries[entry_idx];
        let start = e.offset as usize;
        let end = start + e.len as usize;
        GlyphRef {
            w: e.w as usize,
            h: e.h as usize,
            left: e.left,
            top: e.top,
            coverage: &self.arena[start..end],
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.arena.clear();
        self.slots.fill(EMPTY_SLOT);
    }
}

/// Subpixel positions a glyph is drawn at: quarter pixels.
const PHASES: i32 = 4;

pub struct Fonts {
    /// The eight Geist faces, by [`Face::id`].
    geist: [Option<Font<'static>>; 8],
    /// Two-generation arena cache: bounded at `CACHE_BYTES` with smooth promotion
    /// from `warm` to `hot` instead of clearing everything at once.
    hot: GlyphGen,
    warm: GlyphGen,
    /// Scratch bitmap for rare glyphs larger than one generation (`GEN_BYTES`).
    oversize: Vec<u8>,
    /// Reusable buffer backing the legacy `Option<&Glyph>` methods.
    last_glyph: Glyph,
    acc: Vec<i32>,
    /// Colour emoji (Noto Color Emoji), for characters no outline font has.
    #[cfg(feature = "color-emoji")]
    emoji: Option<sex_font::fallback::ColorEmoji<'static>>,
    /// Emoji drawn so far, by (scalar, side in pixels).
    #[cfg_attr(not(feature = "color-emoji"), allow(dead_code))]
    emoji_images: BTreeMap<(u32, u32), Vec<u32>>,
}

/// Total glyph bitmap budget across both generations (a window of text at three
/// sizes fits several times over).
const CACHE_BYTES: usize = 4 << 20;
/// Budget per cache generation.
const GEN_BYTES: usize = CACHE_BYTES / 2;

impl Default for Fonts {
    fn default() -> Self { Self::new() }
}

/// Font ids from here up are faces of the shared stack (`sex_font::stack`).
const STACK: u8 = 200;

fn lookup_font<'a>(geist: &'a [Option<Font<'static>>; 8], id: u8) -> Option<&'a Font<'static>> {
    match id {
        0..=7 => geist[id as usize].as_ref(),
        STACK.. => sex_font::stack::picked(id - STACK),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn glyph_for_ref_parts<'a>(
    geist: &[Option<Font<'static>>; 8],
    hot: &'a mut GlyphGen,
    warm: &'a mut GlyphGen,
    oversize: &'a mut Vec<u8>,
    acc: &mut Vec<i32>,
    id: u8,
    g: GlyphId,
    face: Face,
    px: f32,
    phase: u8,
    ink: u32,
) -> Option<GlyphRef<'a>> {
    let size = Fonts::units(px);
    let synth = Fonts::synth(id, face);
    let render = Render::ui_for(ink);
    let key = Key { font: id, glyph: g.0, size, phase, style: if id < 8 { 0 } else { face.style.index() as u8 }, dark: render.darken };

    // Single open-addressed probe against the hot generation.
    let hot_slot = if !hot.slots.is_empty() {
        let (slot_idx, hit) = hot.find_slot(key);
        if let Some(entry_idx) = hit {
            return Some(hot.get_ref(entry_idx));
        }
        Some(slot_idx)
    } else {
        None
    };

    // On hot miss, check the warm generation and promote without re-rasterizing.
    if !warm.slots.is_empty() {
        if let (_, Some(entry_idx)) = warm.find_slot(key) {
            let we = warm.entries[entry_idx];
            let start = we.offset as usize;
            let end = start + we.len as usize;
            if hot.arena.len().checked_add(we.len as usize).is_some_and(|n| n <= GEN_BYTES) {
                let off = hot.arena.len() as u32;
                hot.arena.extend_from_slice(&warm.arena[start..end]);
                let new_entry = CacheEntry { offset: off, ..we };
                let new_idx = if let Some(slot_idx) = hot_slot {
                    if hot.ensure_room_for_one() {
                        let (s, _) = hot.find_slot(key);
                        hot.insert_at(s, new_entry)
                    } else {
                        hot.insert_at(slot_idx, new_entry)
                    }
                } else {
                    hot.insert(new_entry)
                };
                return Some(hot.get_ref(new_idx));
            }
            return Some(warm.get_ref(entry_idx));
        }
    }

    let font = lookup_font(geist, id)?;
    let asc = font.ascender(size) / 256 + 2;
    let desc = -font.descender(size) / 256 + 2;
    let adv = font.advance_synthetic(g, size, synth) / 256;
    // Room for overhang, and for a synthetic lean (about a fifth of the ascent).
    let pad = (px as i32) / 3 + 2 + if synth.slant != 0 { asc / 4 } else { 0 };
    let w = (adv + 2 * pad).max(1) as usize;
    let h = (asc + desc).max(1) as usize;
    let need_len = w.checked_mul(h)?;
    let need = sex_font::raster::scratch_len(w, h);
    if acc.len() < need { acc.resize(need, 0); }
    let x = pad * 256 + phase as i32 * 256 / PHASES;

    if need_len > GEN_BYTES {
        if oversize.len() < need_len {
            oversize.resize(need_len, 0);
        } else {
            oversize[..need_len].fill(0);
        }
        let drawn = font.draw_rendered(g, size, x, asc * 256, w, h, &mut acc[..need], &mut oversize[..need_len], synth, render);
        if !drawn { return None; }
        return Some(GlyphRef { w, h, left: -pad, top: asc, coverage: &oversize[..need_len] });
    }

    let rotated = hot.arena.len() + need_len > GEN_BYTES;
    if rotated {
        core::mem::swap(hot, warm);
        hot.clear();
    }
    let start = hot.arena.len();
    hot.arena.resize(start + need_len, 0);
    let drawn = font.draw_rendered(
        g,
        size,
        x,
        asc * 256,
        w,
        h,
        &mut acc[..need],
        &mut hot.arena[start..start + need_len],
        synth,
        render,
    );
    if !drawn {
        hot.arena.truncate(start);
        return None;
    }
    let entry = CacheEntry {
        key,
        offset: start as u32,
        len: need_len as u32,
        w: w as u32,
        h: h as u32,
        left: -pad,
        top: asc,
    };
    let entry_idx = if !rotated {
        if let Some(slot_idx) = hot_slot {
            if hot.ensure_room_for_one() {
                let (s, _) = hot.find_slot(key);
                hot.insert_at(s, entry)
            } else {
                hot.insert_at(slot_idx, entry)
            }
        } else {
            hot.insert(entry)
        }
    } else {
        hot.insert(entry)
    };
    Some(hot.get_ref(entry_idx))
}

impl Fonts {
    pub fn new() -> Fonts {
        Fonts {
            geist: core::array::from_fn(|i| {
                let style = Style { bold: i & 1 != 0, italic: i & 2 != 0 };
                sex_font::resolve_geist_style(i >= 4, style).and_then(Font::new)
            }),
            hot: GlyphGen::new(),
            warm: GlyphGen::new(),
            oversize: Vec::new(),
            last_glyph: Glyph { w: 0, h: 0, left: 0, top: 0, coverage: Vec::new() },
            acc: Vec::new(),
            #[cfg(feature = "color-emoji")]
            emoji: sex_font::fallback::ColorEmoji::embedded(),
            emoji_images: BTreeMap::new(),
        }
    }

    /// True when `c` is drawn as a colour emoji (no outline font has it).
    pub fn is_emoji(&self, face: Face, c: char) -> bool {
        #[cfg(feature = "color-emoji")]
        { self.resolve(face, c).is_none() && self.emoji.as_ref().is_some_and(|e| e.has(c as u32)) }
        #[cfg(not(feature = "color-emoji"))]
        { let _ = (face, c); false }
    }

    /// Characters that draw nothing and take no room: variation selectors, the
    /// zero-width joiner and friends.
    pub fn invisible(c: char) -> bool { matches!(c as u32, 0xFE00..=0xFE0F | 0x200B..=0x200D | 0x2060 | 0xFEFF) }

    /// The side of an emoji square at `px` text size, in pixels.
    pub fn emoji_side(px: f32) -> u32 { libm::roundf(px * 1.15).max(1.0) as u32 }

    /// Colour emoji `c` as a square of non-premultiplied `0xAARRGGBB` pixels for text
    /// at `px`, drawn on first use. `None` when it is not an emoji we have.
    pub fn emoji(&mut self, c: char, px: f32) -> Option<(usize, &[u32])> {
        let side = Self::emoji_side(px);
        #[cfg(feature = "color-emoji")]
        {
            let key = (c as u32, side);
            if !self.emoji_images.contains_key(&key) {
                let e = self.emoji.as_ref()?;
                let mut img = vec![0u32; (side * side) as usize];
                if !e.draw(c as u32, side as usize, &mut img) { return None; }
                if self.emoji_images.len() > 512 { self.emoji_images.clear(); }
                self.emoji_images.insert(key, img);
            }
            self.emoji_images.get(&key).map(|v| (side as usize, v.as_slice()))
        }
        #[cfg(not(feature = "color-emoji"))]
        { let _ = (c, side); None }
    }

    fn primary(&self, face: Face) -> Option<&Font<'static>> { self.geist[face.id() as usize].as_ref() }

    #[inline]
    fn has_emoji(&self, c: char) -> bool {
        #[cfg(feature = "color-emoji")]
        { self.emoji.as_ref().is_some_and(|e| e.has(c as u32)) }
        #[cfg(not(feature = "color-emoji"))]
        { let _ = c; false }
    }

    fn font(&self, id: u8) -> Option<&Font<'static>> {
        lookup_font(&self.geist, id)
    }

    /// Which font draws `c` in `face`, and its glyph. Geist fonts come in every
    /// style; the fallbacks are regular and get a synthetic one (see [`Self::synth`]).
    fn resolve(&self, face: Face, c: char) -> Option<(u8, GlyphId)> {
        let first = face.id();
        if let Some(g) = self.primary(face).and_then(|f| f.glyph(c as u32)) { return Some((first, g)); }
        let other = Face { mono: !face.mono, style: face.style }.id();
        if let Some(g) = self.font(other).and_then(|f| f.glyph(c as u32)) { return Some((other, g)); }
        // Colour emoji come before the stack's symbol face (as in sex_font::fallback),
        // so a heart is the emoji, not Symbols 2's outline.
        #[cfg(feature = "color-emoji")]
        if self.emoji.as_ref().is_some_and(|e| e.has(c as u32)) { return None; }
        // The program's shared stack (font pack): Georgian, Greek, Hebrew, Han and
        // Hangul in the reader's shapes.
        let bold = face.style.bold;
        if let Some(primary) = self.primary(face) {
            match sex_font::stack::pick(primary, c, bold) {
                Some((_, g, n)) if n > 0 => Some((STACK + n, g)),
                _ => None,
            }
        } else {
            let n = sex_font::stack::pick_face(c, bold)?;
            let f = sex_font::stack::picked(n)?;
            f.glyph(c as u32).map(|g| (STACK + n, g))
        }
    }

    /// The synthetic style font `id` needs to draw `face`: none for Geist.
    fn synth(id: u8, face: Face) -> Synthetic { if id < 8 || id >= STACK { Synthetic::NONE } else { Synthetic::for_style(face.style) } }

    /// Size in sex-font's units (1/64 pixel per em) for `px` pixels.
    fn units(px: f32) -> u32 { (px * 64.0 + 0.5).max(64.0) as u32 }

    /// Ascent and descent (positive, below the baseline) in pixels.
    pub fn metrics(&self, face: Face, px: f32) -> (f32, f32) {
        let Some(f) = self.primary(face) else { return (px * 0.8, px * 0.2); };
        let s = Self::units(px);
        (f.ascender(s) as f32 / 256.0, -(f.descender(s) as f32) / 256.0)
    }

    /// The height of one line of text in pixels.
    pub fn line_height(&self, face: Face, px: f32) -> f32 {
        let (a, d) = self.metrics(face, px);
        libm::ceilf((a + d) * 1.15)
    }

    /// Single-character advance in pixels with optional kerning against `prev`.
    #[inline]
    fn step_advance(
        &self,
        face: Face,
        px: f32,
        s: u32,
        prev: &mut Option<(u8, GlyphId)>,
        c: char,
    ) -> f32 {
        let r = self.resolve(face, c);
        let (mut adv, font) = match r {
            // Variation selectors and joiners take no room (emoji presentation is the default).
            _ if Self::invisible(c) => (0, r.and_then(|(id, _)| self.font(id))),
            Some((id, g)) => {
                let font = self.font(id);
                (font.map_or(0, |f| f.advance_synthetic(g, s, Self::synth(id, face))), font)
            }
            // An emoji takes its square and a little room.
            None if self.has_emoji(c) => (((Self::emoji_side(px) as f32 + px * 0.1) * 256.0) as i32, None),
            // Missing glyphs take the width of a box.
            None => ((px * 0.6 * 256.0) as i32, None),
        };
        if let (Some((pi, pg)), Some((id, g))) = (*prev, r) {
            if pi == id {
                if let Some(f) = font {
                    adv += f.kerning(pg, g, s);
                }
            }
        }
        *prev = r;
        adv as f32 / 256.0
    }

    /// Visits `(byte_index, ch, advance_px)` for each logical character of `text`,
    /// shaping Arabic contextual forms and Lam-Alef ligatures without allocating on
    /// non-Arabic text.
    #[inline]
    pub fn visit_advances(&self, face: Face, px: f32, text: &str, mut f: impl FnMut(usize, char, f32)) {
        if sex_font::needs_arabic_shaping(text) {
            let (shaped, offsets) = sex_font::shape_arabic_with_offsets(text);
            let s = Self::units(px);
            let mut prev: Option<(u8, GlyphId)> = None;
            let mut shaped_chars = shaped.chars();
            let mut off_idx = 0usize;
            // Map back to 1 advance per logical char (Lam-Alef assigns ligature width to Lam, 0 to Alef).
            for (byte_idx, ch) in text.char_indices() {
                let mut sum = 0.0f32;
                while off_idx < offsets.len() && offsets[off_idx] == byte_idx {
                    if let Some(sc) = shaped_chars.next() {
                        sum += self.step_advance(face, px, s, &mut prev, sc);
                    }
                    off_idx += 1;
                }
                f(byte_idx, ch, sum);
            }
            return;
        }
        self.visit_advances_raw(face, px, text, f);
    }

    /// Visits `(byte_index, ch, advance_px)` for an already-shaped / visual string
    /// with zero heap allocations.
    #[inline]
    pub fn visit_advances_raw(&self, face: Face, px: f32, text: &str, mut f: impl FnMut(usize, char, f32)) {
        let s = Self::units(px);
        let mut prev: Option<(u8, GlyphId)> = None;
        for (byte_idx, c) in text.char_indices() {
            let adv = self.step_advance(face, px, s, &mut prev, c);
            f(byte_idx, c, adv);
        }
    }

    /// The advance of each character of `text` in pixels, kerning included.
    /// Shapes Arabic contextual forms and Lam-Alef ligatures so advances match
    /// rendered glyphs, while keeping `out.len() == text.chars().count()`.
    pub fn advances(&self, face: Face, px: f32, text: &str, out: &mut Vec<f32>) {
        self.visit_advances(face, px, text, |_, _, a| out.push(a));
    }

    /// Raw advances for an already-shaped / visual string.
    pub fn advances_raw(&self, face: Face, px: f32, text: &str, out: &mut Vec<f32>) {
        self.visit_advances_raw(face, px, text, |_, _, a| out.push(a));
    }

    /// The width of `text` in pixels (zero heap allocations on non-Arabic text).
    pub fn measure(&self, face: Face, px: f32, text: &str) -> f32 {
        let mut width = 0.0f32;
        self.visit_advances(face, px, text, |_, _, a| width += a);
        width
    }

    /// Borrowed glyph view for `c` at `px` with quarter-pixel `phase`, backed directly
    /// by the contiguous glyph cache arena (dark ink).
    pub fn glyph_ref(&mut self, face: Face, c: char, px: f32, phase: u8) -> Option<GlyphRef<'_>> {
        self.glyph_for_ref(face, c, px, phase, 0)
    }

    /// [`Fonts::glyph_ref`] for ink of colour `ink` (`0xRRGGBB`), returning a direct
    /// slice into the contiguous arena with zero per-glyph heap allocations.
    pub fn glyph_for_ref(&mut self, face: Face, c: char, px: f32, phase: u8, ink: u32) -> Option<GlyphRef<'_>> {
        let (id, g) = self.resolve(face, c)?;
        glyph_for_ref_parts(
            &self.geist,
            &mut self.hot,
            &mut self.warm,
            &mut self.oversize,
            &mut self.acc,
            id,
            g,
            face,
            px,
            phase,
            ink,
        )
    }

    /// The glyph for `c` at `px` with the pen `phase` quarters of a pixel right of a
    /// whole pixel, drawn on first use, for dark ink (stems darkened).
    pub fn glyph(&mut self, face: Face, c: char, px: f32, phase: u8) -> Option<&Glyph> {
        self.glyph_for(face, c, px, phase, 0)
    }

    /// [`Fonts::glyph`] for ink of colour `ink` (`0xRRGGBB`): light hinting at small
    /// sizes, and stem darkening only for dark ink (`sex_font::Render::ui_for`).
    pub fn glyph_for(&mut self, face: Face, c: char, px: f32, phase: u8, ink: u32) -> Option<&Glyph> {
        let (id, g) = self.resolve(face, c)?;
        let g = glyph_for_ref_parts(
            &self.geist,
            &mut self.hot,
            &mut self.warm,
            &mut self.oversize,
            &mut self.acc,
            id,
            g,
            face,
            px,
            phase,
            ink,
        )?;
        self.last_glyph.w = g.w;
        self.last_glyph.h = g.h;
        self.last_glyph.left = g.left;
        self.last_glyph.top = g.top;
        self.last_glyph.coverage.clear();
        self.last_glyph.coverage.extend_from_slice(g.coverage);
        Some(&self.last_glyph)
    }

    pub fn phase_of(x: f32) -> (i32, u8) {
        let whole = libm::floorf(x);
        let phase = ((x - whole) * PHASES as f32) as i32;
        (whole as i32, phase.clamp(0, PHASES - 1) as u8)
    }

    /// Where to break `text` to fit `width` pixels: byte ranges of each line. Breaks
    /// at spaces and after hyphens; a word longer than the width is cut where it must be.
    pub fn wrap(&self, face: Face, px: f32, text: &str, width: f32) -> Vec<(usize, usize)> {
        let mut lines = Vec::new();
        let mut pending: Vec<(usize, f32)> = Vec::new();
        let emit_line = |lines: &mut Vec<(usize, usize)>, para_start: usize, para: &str, start: usize, cut: usize| {
            let (mut a, mut b) = (start, cut);
            // Spaces at a break belong to no line.
            while b > a && para.as_bytes()[b - 1] == b' ' { b -= 1; }
            while a < b && para.as_bytes()[a] == b' ' && start > 0 { a += 1; }
            lines.push((para_start + a, para_start + b));
        };
        for (para_start, para) in split_keep(text) {
            if para.is_empty() {
                lines.push((para_start, para_start));
                continue;
            }
            pending.clear();
            let mut start = 0usize;
            let mut x = 0.0f32;
            let mut line_len = 0usize;
            let mut last_break: Option<usize> = None;
            self.visit_advances(face, px, para, |byte_idx, c, adv| {
                if line_len > 0 && x + adv > width {
                    if let Some(brk) = last_break {
                        emit_line(&mut lines, para_start, para, start, brk);
                        start = brk;
                        last_break = None;
                        x = 0.0;
                        line_len = 0;
                        for &(pb, padv) in &pending {
                            if line_len > 0 && x + padv > width {
                                emit_line(&mut lines, para_start, para, start, pb);
                                start = pb;
                                x = padv;
                                line_len = 1;
                            } else {
                                x += padv;
                                line_len += 1;
                            }
                        }
                        pending.clear();
                        if line_len > 0 && x + adv > width {
                            emit_line(&mut lines, para_start, para, start, byte_idx);
                            start = byte_idx;
                            x = 0.0;
                            line_len = 0;
                        }
                    } else {
                        emit_line(&mut lines, para_start, para, start, byte_idx);
                        start = byte_idx;
                        x = 0.0;
                        line_len = 0;
                    }
                }
                x += adv;
                line_len += 1;
                if c == ' ' || c == '-' {
                    last_break = Some(byte_idx + 1);
                    pending.clear();
                } else if last_break.is_some() {
                    pending.push((byte_idx, adv));
                }
            });
            if line_len > 0 {
                emit_line(&mut lines, para_start, para, start, para.len());
            }
        }
        lines
    }

    /// `text` cut to `width` pixels with an ellipsis, as a byte length to keep.
    /// Single-pass and zero heap allocations on non-Arabic text.
    pub fn fit(&self, face: Face, px: f32, text: &str, width: f32) -> Option<usize> {
        let mut ell_prev = None;
        let ell = self.step_advance(face, px, Self::units(px), &mut ell_prev, '…');
        let mut x = 0.0f32;
        let mut cut: Option<usize> = None;
        self.visit_advances(face, px, text, |i, _, a| {
            if cut.is_none() && x + a + ell > width {
                cut = Some(i);
            }
            x += a;
        });
        if x <= width { None } else { Some(cut.unwrap_or(text.len())) }
    }
}

/// Shapes Arabic contextual forms + Lam-Alef ligatures and reorders visual runs via UAX #9.
pub fn visual_line(text: &str, base_rtl: bool) -> alloc::string::String {
    if text.is_ascii() {
        return alloc::string::String::from(text);
    }
    let dir = if base_rtl {
        sex_font::BaseDirection::Rtl
    } else {
        sex_font::BaseDirection::Auto
    };
    sex_font::shape_and_reorder_bidi(text, dir)
}

/// Paragraphs of `text` (split at `\n`) with their byte offsets.
fn split_keep(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut at = 0;
    text.split('\n').map(move |p| { let s = at; at += p.len() + 1; (s, p) })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "color-emoji")]
    #[test]
    fn colour_emoji_take_a_square_and_selectors_take_nothing() {
        let mut f = Fonts::new();
        assert!(f.is_emoji(Face::Sans, '💋'));
        assert!(!f.is_emoji(Face::Sans, 'a'));
        let mut adv = Vec::new();
        f.advances(Face::Sans, 20.0, "\u{2764}\u{FE0F}", &mut adv);
        assert!(adv[0] >= 20.0 && adv[1] == 0.0, "{adv:?}");
        let (side, img) = f.emoji('🔥', 20.0).unwrap();
        assert_eq!(side, 23);
        assert!(img.iter().any(|p| p >> 24 == 255 && (p >> 16) & 255 > 200));
    }

    use super::*;
    #[test]
    fn measures_and_draws_geist() {
        let mut f = Fonts::new();
        let w = f.measure(Face::Sans, 14.0, "Hello");
        assert!(w > 25.0 && w < 45.0, "{w}");
        assert!(f.measure(Face::Sans, 28.0, "Hello") > w * 1.9);
        let g = f.glyph(Face::Sans, 'H', 14.0, 0).unwrap();
        assert!(g.coverage.iter().filter(|c| **c > 128).count() > 10);
    }
    #[test]
    fn bold_and_italic_faces() {
        let mut f = Fonts::new();
        let ink = |f: &mut Fonts, face: Face| f.glyph(face, 'n', 20.0, 0).unwrap().coverage.iter().map(|c| *c as u32).sum::<u32>();
        let (r, b) = (ink(&mut f, Face::Sans), ink(&mut f, Face::Sans.bold()));
        assert!(b as f32 > r as f32 * 1.3, "{r} {b}");
        assert!(f.measure(Face::Sans.bold(), 14.0, "Hello") > f.measure(Face::Sans, 14.0, "Hello"));
        assert!(ink(&mut f, Face::Mono.bold().italic()) > ink(&mut f, Face::Mono));
        // Each face caches its own glyphs.
        assert_ne!(ink(&mut f, Face::Sans.italic()), r);
    }
    #[test]
    fn wraps_at_spaces() {
        let f = Fonts::new();
        let text = "one two three four five six seven";
        let lines = f.wrap(Face::Sans, 14.0, text, 80.0);
        assert!(lines.len() >= 3);
        for (a, b) in &lines {
            assert!(f.measure(Face::Sans, 14.0, &text[*a..*b]) <= 80.0, "{:?}", &text[*a..*b]);
            assert!(!text[*a..*b].starts_with(' ') && !text[*a..*b].ends_with(' '));
        }
        assert_eq!(f.wrap(Face::Sans, 14.0, "a\n\nb", 100.0).len(), 3);
    }
    #[test]
    fn fits_with_an_ellipsis() {
        let f = Fonts::new();
        assert_eq!(f.fit(Face::Sans, 14.0, "short", 200.0), None);
        let keep = f.fit(Face::Sans, 14.0, "a rather long tab title here", 80.0).unwrap();
        assert!(keep > 3 && keep < 20);
    }
}
