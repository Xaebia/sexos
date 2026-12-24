// SPDX-License-Identifier: GPL-3.0-only
//! Fast, zero-regex Latin/ASCII + programming-ligature text shaper and line wrapper.
//!
//! Designed for `#![no_std]` + `alloc` environments where full HarfBuzz/OpenType
//! shaping is unnecessary overhead for UI labels, code editors, and terminal rows:
//!
//! - **O(1) ASCII fast path**: direct 128-entry metric table (`metrics[byte as usize]`)
//!   with zero hashing or binary search.
//! - **Pairwise kerning**: [`KernTable`] backed by a flat open-addressed table for
//!   O(1) lookups (with zero-cost empty-table skip), supporting custom tables, curated
//!   Latin defaults (`AV`, `To`, `We`, `fi`, ...), or extraction from a [`crate::Font`].
//! - **Programming ligatures**: optional longest-match byte-prefix substitution for
//!   `->`, `=>`, `!=`, `==`, `<=`, `>=`, `::` (plus caller-defined rules) with a
//!   128-bit first-byte filter mask and precomputed advances.
//! - **Single-pass line wrapping**: [`WrapMode::WordBoundary`] and [`WrapMode::Greedy`]
//!   producing per-line [`LineMetrics`] and baseline-relative [`ShapedGlyph`] runs.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::raster::FX;
use crate::{Font, GlyphId};

/// Synthetic glyph IDs for the built-in programming ligatures.
pub const GLYPH_LIG_ARROW: u16 = 0xF001; // ->
pub const GLYPH_LIG_FAT_ARROW: u16 = 0xF002; // =>
pub const GLYPH_LIG_NOT_EQ: u16 = 0xF003; // !=
pub const GLYPH_LIG_EQ_EQ: u16 = 0xF004; // ==
pub const GLYPH_LIG_LE: u16 = 0xF005; // <=
pub const GLYPH_LIG_GE: u16 = 0xF006; // >=
pub const GLYPH_LIG_DOUBLE_COLON: u16 = 0xF007; // ::

/// Direct-indexed metric entry for an ASCII byte (`0..128`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsciiGlyphMetric {
    /// Font glyph ID (or ASCII code point in synthetic metric mode).
    pub glyph_id: u16,
    /// Horizontal advance in 1/256 px (24.8 fixed point).
    pub x_advance: i32,
}

/// A single positioned glyph produced by [`ShaperFast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapedGlyph {
    /// Font glyph ID (or synthetic ligature glyph ID).
    pub glyph_id: u16,
    /// Byte offset into the input `&str`.
    pub cluster: u32,
    /// Byte length in the input `&str` consumed by this glyph (e.g. `2` for `->`).
    pub cluster_len: u8,
    /// Pen X coordinate from the start of the line, in 1/256 px.
    pub x_pos: i32,
    /// Horizontal advance in 1/256 px (includes kerning applied with the next glyph).
    pub x_advance: i32,
    /// Horizontal draw offset in 1/256 px.
    pub x_offset: i32,
    /// Vertical draw offset in 1/256 px.
    pub y_offset: i32,
    /// `true` when emitted by programming-ligature substitution.
    pub is_ligature: bool,
}

/// A programming-ligature substitution rule (zero-regex byte-prefix match).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LigatureRule {
    /// Exact ASCII byte sequence to match (e.g. `"->"`).
    pub sequence: &'static str,
    /// Replacement glyph ID.
    pub glyph_id: u16,
    /// Optional explicit advance in 1/256 px; when `None`, sums constituent advances.
    pub advance_fx: Option<i32>,
}

/// Default programming-ligature rules (`->`, `=>`, `!=`, `==`, `<=`, `>=`, `::`).
pub const DEFAULT_PROGRAMMING_LIGATURES: [LigatureRule; 7] = [
    LigatureRule {
        sequence: "->",
        glyph_id: GLYPH_LIG_ARROW,
        advance_fx: None,
    },
    LigatureRule {
        sequence: "=>",
        glyph_id: GLYPH_LIG_FAT_ARROW,
        advance_fx: None,
    },
    LigatureRule {
        sequence: "!=",
        glyph_id: GLYPH_LIG_NOT_EQ,
        advance_fx: None,
    },
    LigatureRule {
        sequence: "==",
        glyph_id: GLYPH_LIG_EQ_EQ,
        advance_fx: None,
    },
    LigatureRule {
        sequence: "<=",
        glyph_id: GLYPH_LIG_LE,
        advance_fx: None,
    },
    LigatureRule {
        sequence: ">=",
        glyph_id: GLYPH_LIG_GE,
        advance_fx: None,
    },
    LigatureRule {
        sequence: "::",
        glyph_id: GLYPH_LIG_DOUBLE_COLON,
        advance_fx: None,
    },
];

/// Pairwise horizontal kerning table keyed by `(left_glyph_id, right_glyph_id)`.
///
/// Adjustments are stored in 1/256 px (negative values pull glyphs closer).
/// Backed by a flat open-addressed power-of-2 hash table using `kern_fx == 0`
/// as the empty sentinel (since zero entries are never stored) and Knuth
/// backward-shift deletion (no tombstones).
#[derive(Clone, Debug, Default)]
pub struct KernTable {
    slots: Vec<(u32, i32)>,
    len: usize,
}

impl PartialEq for KernTable {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        for &(k, v) in &self.slots {
            if v != 0 {
                let left = (k >> 16) as u16;
                let right = (k & 0xFFFF) as u16;
                if other.get(left, right) != v {
                    return false;
                }
            }
        }
        true
    }
}

impl Eq for KernTable {}

impl KernTable {
    /// Creates an empty kerning table.
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    fn with_capacity(min_entries: usize) -> Self {
        if min_entries == 0 {
            return Self::new();
        }
        let cap = (min_entries.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![(0u32, 0i32); cap],
            len: 0,
        }
    }

    #[inline(always)]
    fn pack_key(left: u16, right: u16) -> u32 {
        ((left as u32) << 16) | (right as u32)
    }

    #[inline(always)]
    fn hash_key(key: u32) -> usize {
        let h = (key ^ (key >> 16)).wrapping_mul(0x9E37_79B1);
        (h ^ (h >> 16)) as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len().saturating_mul(2)).max(16);
        let mut new_slots = vec![(0u32, 0i32); new_cap];
        let mask = new_cap - 1;
        for &(k, v) in &self.slots {
            if v != 0 {
                let mut idx = Self::hash_key(k) & mask;
                while new_slots[idx].1 != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = (k, v);
            }
        }
        self.slots = new_slots;
    }

    /// Inserts or updates a kerning adjustment (in 1/256 px) for `(left, right)`.
    ///
    /// Passing `0` removes the pair.
    pub fn set(&mut self, left: u16, right: u16, kern_fx: i32) {
        let key = Self::pack_key(left, right);
        if kern_fx == 0 {
            if self.len == 0 {
                return;
            }
            let mask = self.slots.len() - 1;
            let mut idx = Self::hash_key(key) & mask;
            loop {
                let (k, v) = self.slots[idx];
                if v == 0 {
                    return;
                }
                if k == key {
                    self.len -= 1;
                    // Knuth backward-shift deletion keeps probe chains tombstone-free.
                    let mut hole = idx;
                    let mut next = (hole + 1) & mask;
                    loop {
                        let (nk, nv) = self.slots[next];
                        if nv == 0 {
                            self.slots[hole] = (0, 0);
                            return;
                        }
                        let home = Self::hash_key(nk) & mask;
                        if (hole.wrapping_sub(home) & mask) < (next.wrapping_sub(home) & mask) {
                            self.slots[hole] = (nk, nv);
                            hole = next;
                        }
                        next = (next + 1) & mask;
                    }
                }
                idx = (idx + 1) & mask;
            }
        }

        if self.slots.is_empty() || (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash_key(key) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if v == 0 {
                self.slots[idx] = (key, kern_fx);
                self.len += 1;
                return;
            }
            if k == key {
                self.slots[idx].1 = kern_fx;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Returns the kerning adjustment in 1/256 px for `(left, right)`, or `0`.
    #[inline(always)]
    pub fn get(&self, left: u16, right: u16) -> i32 {
        if self.len == 0 {
            return 0;
        }
        let key = Self::pack_key(left, right);
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash_key(key) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if v == 0 {
                return 0;
            }
            if k == key {
                return v;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Number of non-zero kerning pairs stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no kerning pairs are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Builds a curated Latin ASCII kerning table scaled to `px_size` pixels per em.
    ///
    /// Uses ASCII code points as glyph IDs (matching [`ShaperFast::proportional_default`]).
    /// Kerning values are expressed in thousandths of an em and converted to 1/256 px.
    pub fn default_latin(px_size: u32) -> Self {
        // (left, right, kern_in_milli_em)
        const LATIN_PAIRS: &[(u8, u8, i32)] = &[
            (b'A', b'V', -80),
            (b'V', b'A', -80),
            (b'A', b'W', -60),
            (b'W', b'A', -60),
            (b'A', b'T', -70),
            (b'T', b'A', -70),
            (b'A', b'Y', -80),
            (b'Y', b'A', -80),
            (b'T', b'o', -65),
            (b'T', b'e', -65),
            (b'T', b'a', -65),
            (b'T', b'r', -45),
            (b'T', b'u', -45),
            (b'T', b'w', -45),
            (b'T', b'y', -45),
            (b'W', b'e', -45),
            (b'W', b'a', -45),
            (b'W', b'o', -45),
            (b'V', b'a', -55),
            (b'V', b'e', -55),
            (b'V', b'o', -55),
            (b'Y', b'a', -65),
            (b'Y', b'e', -65),
            (b'Y', b'o', -65),
            (b'L', b'T', -70),
            (b'L', b'V', -65),
            (b'L', b'W', -55),
            (b'L', b'Y', -75),
            (b'P', b'A', -60),
            (b'F', b'A', -65),
            (b'f', b'i', -25),
            (b'f', b'l', -20),
            (b'f', b'f', -15),
            (b'r', b't', -15),
            (b'r', b'n', -10),
        ];

        let mut table = Self::with_capacity(LATIN_PAIRS.len());
        let em_fx = (px_size as i64).saturating_mul(FX as i64);
        for &(l, r, milli_em) in LATIN_PAIRS {
            let kern_fx = (em_fx * milli_em as i64 / 1000) as i32;
            table.set(l as u16, r as u16, kern_fx);
        }
        table
    }

    /// Extracts pairwise ASCII kerning from a parsed [`Font`] at `size_q6` (1/64 px).
    pub fn from_font_ascii(font: &Font<'_>, size_q6: u32) -> Self {
        let mut table = Self::new();
        let mut gids = [None; 95];
        for b in 0x20u8..=0x7Eu8 {
            gids[(b - 0x20) as usize] = font.glyph(b as u32);
        }
        for &left in gids.iter().flatten() {
            for &right in gids.iter().flatten() {
                let k = font.kerning(left, right, size_q6);
                if k != 0 {
                    table.set(left.0, right.0, k);
                }
            }
        }
        table
    }
}

/// Line-wrapping strategy for [`ShaperFast::wrap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapMode {
    /// Break at ASCII whitespace boundaries; falls back to character break if a single
    /// word exceeds `max_width_fx`.
    WordBoundary,
    /// Greedy character/glyph-level wrapping at `max_width_fx`.
    Greedy,
}

/// Metrics for a single wrapped line in [`WrappedText`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineMetrics {
    /// Starting byte offset in the source string.
    pub byte_start: usize,
    /// Exclusive ending byte offset in the source string (excluding trailing `\n`).
    pub byte_end: usize,
    /// Starting index in [`WrappedText::glyphs`].
    pub glyph_start: usize,
    /// Exclusive ending index in [`WrappedText::glyphs`].
    pub glyph_end: usize,
    /// Total advance width of this line in 1/256 px.
    pub width_fx: i32,
    /// Vertical offset of this line from the top of the text block, in 1/256 px.
    pub y_offset_fx: i32,
    /// `true` if the line ended at an explicit `\n` newline.
    pub hard_break: bool,
}

/// Output of [`ShaperFast::wrap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrappedText {
    pub glyphs: Vec<ShapedGlyph>,
    pub lines: Vec<LineMetrics>,
    /// Maximum `width_fx` across all wrapped lines, in 1/256 px.
    pub max_line_width_fx: i32,
    /// Total height (`lines.len() * line_height_fx`), in 1/256 px.
    pub total_height_fx: i32,
    /// Line height used during wrapping, in 1/256 px.
    pub line_height_fx: i32,
}

/// Pre-resolved ligature rule storing the computed advance so matching avoids
/// re-summing constituent byte widths on every hit.
#[derive(Clone, Copy, Debug)]
struct CompiledLigature {
    rule: LigatureRule,
    resolved_advance_fx: i32,
}

/// Fast Latin/ASCII + programming-ligature shaper and line wrapper.
#[derive(Clone, Debug)]
pub struct ShaperFast {
    /// O(1) direct-indexed ASCII glyph metrics (`0..128`).
    ascii: [AsciiGlyphMetric; 128],
    /// Fallback advance in 1/256 px for non-ASCII scalars.
    fallback_advance_fx: i32,
    /// Line height in 1/256 px.
    line_height_fx: i32,
    /// Pairwise kerning table.
    kern: KernTable,
    /// Whether programming ligatures are substituted during shaping.
    ligatures_enabled: bool,
    /// 128-bit mask of ASCII bytes (`0..128`) that start at least one ligature rule.
    ligature_first_mask: u128,
    /// `true` if any registered ligature rule starts with a non-ASCII UTF-8 byte (`>= 128`).
    has_non_ascii_ligature: bool,
    /// Registered ligature rules (kept sorted longest-sequence-first).
    ligatures: Vec<CompiledLigature>,
}

impl ShaperFast {
    fn compile_rule(
        ascii: &[AsciiGlyphMetric; 128],
        fallback_advance_fx: i32,
        rule: LigatureRule,
    ) -> CompiledLigature {
        let resolved_advance_fx = rule.advance_fx.unwrap_or_else(|| {
            rule.sequence
                .chars()
                .map(|ch| {
                    let cp = ch as u32;
                    if cp < 128 {
                        ascii[cp as usize].x_advance
                    } else {
                        fallback_advance_fx
                    }
                })
                .fold(0i32, i32::saturating_add)
        });
        CompiledLigature {
            rule,
            resolved_advance_fx,
        }
    }

    fn build_default_ligatures(
        ascii: &[AsciiGlyphMetric; 128],
        fallback_advance_fx: i32,
    ) -> (Vec<CompiledLigature>, u128, bool) {
        let mut ligatures = Vec::with_capacity(DEFAULT_PROGRAMMING_LIGATURES.len());
        let mut mask = 0u128;
        let mut has_non_ascii = false;
        for rule in DEFAULT_PROGRAMMING_LIGATURES {
            if let Some(&b0) = rule.sequence.as_bytes().first() {
                if b0 < 128 {
                    mask |= 1u128 << b0;
                } else {
                    has_non_ascii = true;
                }
            }
            ligatures.push(Self::compile_rule(ascii, fallback_advance_fx, rule));
        }
        (ligatures, mask, has_non_ascii)
    }

    /// Creates a monospace shaper with constant `cell_advance_fx` and `line_height_fx`
    /// (both in 1/256 px). Works without bundled font data (`--no-default-features`).
    pub fn monospace(cell_advance_fx: i32, line_height_fx: i32) -> Self {
        let mut ascii = [AsciiGlyphMetric::default(); 128];
        for b in 0x20u8..=0x7Eu8 {
            ascii[b as usize] = AsciiGlyphMetric {
                glyph_id: b as u16,
                x_advance: cell_advance_fx,
            };
        }
        // Tab advances 4 cells by default.
        ascii[b'\t' as usize] = AsciiGlyphMetric {
            glyph_id: b' ' as u16,
            x_advance: cell_advance_fx.saturating_mul(4),
        };
        let (ligatures, ligature_first_mask, has_non_ascii_ligature) =
            Self::build_default_ligatures(&ascii, cell_advance_fx);
        Self {
            ascii,
            fallback_advance_fx: cell_advance_fx,
            line_height_fx: line_height_fx.max(FX),
            kern: KernTable::new(),
            ligatures_enabled: false,
            ligature_first_mask,
            has_non_ascii_ligature,
            ligatures,
        }
    }

    /// Creates a proportional Latin shaper with realistic ASCII glyph widths and
    /// [`KernTable::default_latin`] scaled to `px_size` pixels per em.
    pub fn proportional_default(px_size: u32) -> Self {
        let em_fx = (px_size.max(1) as i64) * FX as i64;
        let scale = |milli_em: i64| (em_fx * milli_em / 1000) as i32;

        let mut ascii = [AsciiGlyphMetric::default(); 128];
        for b in 0x20u8..=0x7Eu8 {
            let milli = match b {
                b' ' => 280,
                b'!' | b'|' | b'i' | b'l' | b'.' | b',' | b':' | b';' | b'\'' => 280,
                b'I' | b'j' | b'f' | b'r' | b't' | b'(' | b')' | b'[' | b']' => 360,
                b'M' | b'W' | b'@' | b'%' => 840,
                b'm' | b'w' => 780,
                b'A'..=Z_UPPER => 660,
                _ => 540,
            };
            ascii[b as usize] = AsciiGlyphMetric {
                glyph_id: b as u16,
                x_advance: scale(milli),
            };
        }
        ascii[b'\t' as usize] = AsciiGlyphMetric {
            glyph_id: b' ' as u16,
            x_advance: scale(280) * 4,
        };
        let fallback_advance_fx = scale(600);
        let (ligatures, ligature_first_mask, has_non_ascii_ligature) =
            Self::build_default_ligatures(&ascii, fallback_advance_fx);

        Self {
            ascii,
            fallback_advance_fx,
            line_height_fx: scale(1250).max(FX),
            kern: KernTable::default_latin(px_size.max(1)),
            ligatures_enabled: false,
            ligature_first_mask,
            has_non_ascii_ligature,
            ligatures,
        }
    }

    /// Creates a shaper populated directly from a parsed [`Font`] at `size_q6` (1/64 px).
    pub fn from_font(font: &Font<'_>, size_q6: u32) -> Self {
        let mut ascii = [AsciiGlyphMetric::default(); 128];
        for b in 0x20u8..=0x7Eu8 {
            let gid = font.glyph(b as u32).unwrap_or(GlyphId(0));
            let adv = font.advance(gid, size_q6);
            ascii[b as usize] = AsciiGlyphMetric {
                glyph_id: gid.0,
                x_advance: adv,
            };
        }
        let space_adv = ascii[b' ' as usize].x_advance.max(FX);
        ascii[b'\t' as usize] = AsciiGlyphMetric {
            glyph_id: ascii[b' ' as usize].glyph_id,
            x_advance: space_adv.saturating_mul(4),
        };
        let asc = font.ascender(size_q6);
        let desc = font.descender(size_q6);
        let line_height_fx = (asc - desc).max((size_q6 as i32 * 4).max(FX));
        let fallback_advance_fx = ascii[b'M' as usize].x_advance.max(space_adv);
        let (ligatures, ligature_first_mask, has_non_ascii_ligature) =
            Self::build_default_ligatures(&ascii, fallback_advance_fx);

        Self {
            ascii,
            fallback_advance_fx,
            line_height_fx,
            kern: KernTable::from_font_ascii(font, size_q6),
            ligatures_enabled: false,
            ligature_first_mask,
            has_non_ascii_ligature,
            ligatures,
        }
    }

    /// Builder-style toggle for programming-ligature substitution.
    pub fn with_ligatures(mut self, enabled: bool) -> Self {
        self.ligatures_enabled = enabled;
        self
    }

    /// Enables or disables programming-ligature substitution.
    pub fn set_ligatures(&mut self, enabled: bool) {
        self.ligatures_enabled = enabled;
    }

    /// Returns whether programming-ligature substitution is currently enabled.
    pub const fn ligatures_enabled(&self) -> bool {
        self.ligatures_enabled
    }

    /// Replaces the kerning table.
    pub fn with_kern_table(mut self, kern: KernTable) -> Self {
        self.kern = kern;
        self
    }

    /// Shared reference to the active [`KernTable`].
    pub const fn kern_table(&self) -> &KernTable {
        &self.kern
    }

    /// Mutable reference to the active [`KernTable`].
    pub fn kern_table_mut(&mut self) -> &mut KernTable {
        &mut self.kern
    }

    /// Registers a custom ligature rule (or overrides an existing sequence).
    ///
    /// Rules are kept sorted longest-sequence-first so multi-char operators
    /// match greedily without backtracking or regexes.
    pub fn add_ligature(&mut self, rule: LigatureRule) {
        if rule.sequence.is_empty() {
            return;
        }
        let compiled = Self::compile_rule(&self.ascii, self.fallback_advance_fx, rule);
        if let Some(&b0) = rule.sequence.as_bytes().first() {
            if b0 < 128 {
                self.ligature_first_mask |= 1u128 << b0;
            } else {
                self.has_non_ascii_ligature = true;
            }
        }
        if let Some(existing) = self
            .ligatures
            .iter_mut()
            .find(|r| r.rule.sequence == rule.sequence)
        {
            *existing = compiled;
        } else {
            self.ligatures.push(compiled);
        }
        self.ligatures
            .sort_by(|a, b| b.rule.sequence.len().cmp(&a.rule.sequence.len()));
    }

    /// Configured line height in 1/256 px.
    pub const fn line_height_fx(&self) -> i32 {
        self.line_height_fx
    }

    /// O(1) lookup of an ASCII byte's glyph metric.
    #[inline]
    pub fn ascii_metric(&self, byte: u8) -> Option<AsciiGlyphMetric> {
        if (byte as usize) < 128 {
            Some(self.ascii[byte as usize])
        } else {
            None
        }
    }

    /// Shapes a single run of text into a newly allocated `Vec<ShapedGlyph>`.
    pub fn shape(&self, text: &str) -> Vec<ShapedGlyph> {
        let mut out = Vec::with_capacity(text.len());
        self.shape_into(text, &mut out);
        out
    }

    /// Appends shaped glyphs for `text` into `out` and returns the total advance
    /// width in 1/256 px.
    pub fn shape_into(&self, text: &str, out: &mut Vec<ShapedGlyph>) -> i32 {
        self.shape_segment_into(text, 0, out)
    }

    /// Returns the total advance width of `text` in 1/256 px without allocating.
    pub fn measure_width(&self, text: &str) -> i32 {
        let bytes = text.as_bytes();
        let has_kern = !self.kern.is_empty();
        let mut i = 0usize;
        let mut pen_x = 0i32;
        let mut prev_gid: Option<u16> = None;

        while i < bytes.len() {
            let (gid, adv, step, _is_lig) = self.next_token(text, i);
            if has_kern {
                if let Some(prev) = prev_gid {
                    pen_x = pen_x.saturating_add(self.kern.get(prev, gid));
                }
                prev_gid = Some(gid);
            }
            pen_x = pen_x.saturating_add(adv);
            i += step;
        }
        pen_x
    }

    /// Wraps `text` to `max_width_fx` (in 1/256 px) using `mode` and returns
    /// positioned glyphs plus per-line [`LineMetrics`].
    pub fn wrap(&self, text: &str, max_width_fx: i32, mode: WrapMode) -> WrappedText {
        let mut glyphs = Vec::with_capacity(text.len());
        let mut lines = Vec::with_capacity(1 + text.len() / 32);
        let mut max_line_width_fx = 0i32;

        if text.is_empty() {
            return WrappedText {
                glyphs,
                lines,
                max_line_width_fx: 0,
                total_height_fx: 0,
                line_height_fx: self.line_height_fx,
            };
        }

        let limit = max_width_fx.max(1);
        let bytes = text.as_bytes();
        let mut para_start = 0usize;

        loop {
            // Find next explicit '\n'.
            let mut para_end = para_start;
            while para_end < bytes.len() && bytes[para_end] != b'\n' {
                para_end += 1;
            }
            let has_newline = para_end < bytes.len();
            let para = &text[para_start..para_end];

            self.wrap_paragraph(
                para,
                para_start,
                has_newline,
                limit,
                mode,
                &mut glyphs,
                &mut lines,
                &mut max_line_width_fx,
            );

            if !has_newline {
                break;
            }
            para_start = para_end + 1;
            // Trailing newline produces a final empty line.
            if para_start == bytes.len() {
                let y_offset_fx = (lines.len() as i32).saturating_mul(self.line_height_fx);
                let g_idx = glyphs.len();
                lines.push(LineMetrics {
                    byte_start: para_start,
                    byte_end: para_start,
                    glyph_start: g_idx,
                    glyph_end: g_idx,
                    width_fx: 0,
                    y_offset_fx,
                    hard_break: false,
                });
                break;
            }
        }

        let total_height_fx = (lines.len() as i32).saturating_mul(self.line_height_fx);
        WrappedText {
            glyphs,
            lines,
            max_line_width_fx,
            total_height_fx,
            line_height_fx: self.line_height_fx,
        }
    }

    /// Single-pass line wrapper: shapes directly into `glyphs` while measuring,
    /// rolling back only the overflowing word suffix on `WordBoundary` breaks
    /// (zero re-shaping on `Greedy` breaks and non-overflowing lines).
    #[allow(clippy::too_many_arguments)]
    fn wrap_paragraph(
        &self,
        para: &str,
        para_offset: usize,
        ends_with_newline: bool,
        limit: i32,
        mode: WrapMode,
        glyphs: &mut Vec<ShapedGlyph>,
        lines: &mut Vec<LineMetrics>,
        max_line_width_fx: &mut i32,
    ) {
        if para.is_empty() {
            let y_offset_fx = (lines.len() as i32).saturating_mul(self.line_height_fx);
            let g_idx = glyphs.len();
            lines.push(LineMetrics {
                byte_start: para_offset,
                byte_end: para_offset,
                glyph_start: g_idx,
                glyph_end: g_idx,
                width_fx: 0,
                y_offset_fx,
                hard_break: ends_with_newline,
            });
            return;
        }

        let bytes = para.as_bytes();
        let has_kern = !self.kern.is_empty();
        let mut line_start = 0usize;

        while line_start < bytes.len() {
            let glyph_start = glyphs.len();
            let mut cursor = line_start;
            let mut pen_x = 0i32;
            let mut prev_gid: Option<u16> = None;
            let mut prev_raw_adv = 0i32;

            // Start of the current contiguous ASCII whitespace run:
            // `(seg_end, glyph_end, width_fx, prev_glyph_raw_adv)`.
            let mut ws_run: Option<(usize, usize, i32, i32)> = None;
            // Latest valid WordBoundary break opportunity where `seg_end > line_start`:
            // `(seg_end, ws_end_cursor, glyph_end, width_fx, prev_glyph_raw_adv)`.
            let mut last_break: Option<(usize, usize, usize, i32, i32)> = None;
            let mut broke_soft = false;

            while cursor < bytes.len() {
                let b = bytes[cursor];
                let (gid, adv, step, is_ligature) = self.next_token(para, cursor);
                let kern = if has_kern {
                    prev_gid.map_or(0, |p| self.kern.get(p, gid))
                } else {
                    0
                };
                let next_x = pen_x.saturating_add(kern).saturating_add(adv);

                if next_x > limit && cursor > line_start {
                    match mode {
                        WrapMode::WordBoundary => {
                            if !is_ligature && (b == b' ' || b == b'\t') {
                                // Overflow occurred on whitespace: keep everything before
                                // the whitespace run and skip the entire run.
                                let (seg_end, g_end, width_fx, raw_adv) =
                                    ws_run.unwrap_or((cursor, glyphs.len(), pen_x, prev_raw_adv));
                                glyphs.truncate(g_end);
                                if g_end > glyph_start {
                                    glyphs[g_end - 1].x_advance = raw_adv;
                                }
                                let mut next_start = cursor + step;
                                while next_start < bytes.len()
                                    && (bytes[next_start] == b' ' || bytes[next_start] == b'\t')
                                {
                                    next_start += 1;
                                }
                                Self::push_line_metrics(
                                    para_offset + line_start,
                                    para_offset + seg_end,
                                    glyph_start,
                                    g_end,
                                    width_fx,
                                    false,
                                    self.line_height_fx,
                                    lines,
                                    max_line_width_fx,
                                );
                                line_start = next_start;
                                broke_soft = true;
                                break;
                            }
                            if let Some((seg_end, ws_end, g_end, width_fx, raw_adv)) = last_break {
                                glyphs.truncate(g_end);
                                if g_end > glyph_start {
                                    glyphs[g_end - 1].x_advance = raw_adv;
                                }
                                let mut next_start = ws_end;
                                while next_start < bytes.len()
                                    && (bytes[next_start] == b' ' || bytes[next_start] == b'\t')
                                {
                                    next_start += 1;
                                }
                                Self::push_line_metrics(
                                    para_offset + line_start,
                                    para_offset + seg_end,
                                    glyph_start,
                                    g_end,
                                    width_fx,
                                    false,
                                    self.line_height_fx,
                                    lines,
                                    max_line_width_fx,
                                );
                                line_start = next_start;
                                broke_soft = true;
                                break;
                            }
                            // Single word wider than limit -> fall back to char-level break.
                            Self::push_line_metrics(
                                para_offset + line_start,
                                para_offset + cursor,
                                glyph_start,
                                glyphs.len(),
                                pen_x,
                                false,
                                self.line_height_fx,
                                lines,
                                max_line_width_fx,
                            );
                            line_start = cursor;
                            broke_soft = true;
                            break;
                        }
                        WrapMode::Greedy => {
                            Self::push_line_metrics(
                                para_offset + line_start,
                                para_offset + cursor,
                                glyph_start,
                                glyphs.len(),
                                pen_x,
                                false,
                                self.line_height_fx,
                                lines,
                                max_line_width_fx,
                            );
                            line_start = cursor;
                            broke_soft = true;
                            break;
                        }
                    }
                }

                // Track whitespace break opportunity BEFORE mutating previous glyph with kern.
                if mode == WrapMode::WordBoundary {
                    if !is_ligature && (b == b' ' || b == b'\t') {
                        let run =
                            *ws_run.get_or_insert((cursor, glyphs.len(), pen_x, prev_raw_adv));
                        if run.0 > line_start {
                            last_break = Some((run.0, cursor + step, run.1, run.2, run.3));
                        }
                    } else {
                        ws_run = None;
                    }
                }

                if kern != 0 {
                    if let Some(prev) = glyphs.last_mut() {
                        prev.x_advance = prev.x_advance.saturating_add(kern);
                    }
                    pen_x = pen_x.saturating_add(kern);
                }

                glyphs.push(ShapedGlyph {
                    glyph_id: gid,
                    cluster: (para_offset + cursor) as u32,
                    cluster_len: step.min(u8::MAX as usize) as u8,
                    x_pos: pen_x,
                    x_advance: adv,
                    x_offset: 0,
                    y_offset: 0,
                    is_ligature,
                });
                pen_x = pen_x.saturating_add(adv);
                prev_gid = Some(gid);
                prev_raw_adv = adv;
                cursor += step;
            }

            if !broke_soft {
                Self::push_line_metrics(
                    para_offset + line_start,
                    para_offset + bytes.len(),
                    glyph_start,
                    glyphs.len(),
                    pen_x,
                    ends_with_newline,
                    self.line_height_fx,
                    lines,
                    max_line_width_fx,
                );
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn push_line_metrics(
        byte_start: usize,
        byte_end: usize,
        glyph_start: usize,
        glyph_end: usize,
        width_fx: i32,
        hard_break: bool,
        line_height_fx: i32,
        lines: &mut Vec<LineMetrics>,
        max_line_width_fx: &mut i32,
    ) {
        let y_offset_fx = (lines.len() as i32).saturating_mul(line_height_fx);
        if width_fx > *max_line_width_fx {
            *max_line_width_fx = width_fx;
        }
        lines.push(LineMetrics {
            byte_start,
            byte_end,
            glyph_start,
            glyph_end,
            width_fx,
            y_offset_fx,
            hard_break,
        });
    }

    fn shape_segment_into(
        &self,
        seg: &str,
        base_cluster: usize,
        out: &mut Vec<ShapedGlyph>,
    ) -> i32 {
        let bytes = seg.as_bytes();
        let has_kern = !self.kern.is_empty();
        let mut i = 0usize;
        let mut pen_x = 0i32;

        // Fast path: no ligatures and pure ASCII inner loop.
        if !self.ligatures_enabled && !has_kern {
            out.reserve(bytes.len());
            while i < bytes.len() {
                let b = bytes[i];
                if b < 128 {
                    let m = self.ascii[b as usize];
                    out.push(ShapedGlyph {
                        glyph_id: m.glyph_id,
                        cluster: (base_cluster + i) as u32,
                        cluster_len: 1,
                        x_pos: pen_x,
                        x_advance: m.x_advance,
                        x_offset: 0,
                        y_offset: 0,
                        is_ligature: false,
                    });
                    pen_x = pen_x.saturating_add(m.x_advance);
                    i += 1;
                } else {
                    let ch = seg[i..].chars().next().unwrap_or('\u{FFFD}');
                    let gid = u16::try_from(ch as u32).unwrap_or(0);
                    let step = ch.len_utf8();
                    out.push(ShapedGlyph {
                        glyph_id: gid,
                        cluster: (base_cluster + i) as u32,
                        cluster_len: step.min(u8::MAX as usize) as u8,
                        x_pos: pen_x,
                        x_advance: self.fallback_advance_fx,
                        x_offset: 0,
                        y_offset: 0,
                        is_ligature: false,
                    });
                    pen_x = pen_x.saturating_add(self.fallback_advance_fx);
                    i += step;
                }
            }
            return pen_x;
        }

        while i < bytes.len() {
            let (gid, adv, step, is_ligature) = self.next_token(seg, i);
            if has_kern && i > 0 {
                if let Some(prev) = out.last_mut() {
                    let k = self.kern.get(prev.glyph_id, gid);
                    if k != 0 {
                        prev.x_advance = prev.x_advance.saturating_add(k);
                        pen_x = pen_x.saturating_add(k);
                    }
                }
            }
            out.push(ShapedGlyph {
                glyph_id: gid,
                cluster: (base_cluster + i) as u32,
                cluster_len: step.min(u8::MAX as usize) as u8,
                x_pos: pen_x,
                x_advance: adv,
                x_offset: 0,
                y_offset: 0,
                is_ligature,
            });
            pen_x = pen_x.saturating_add(adv);
            i += step;
        }

        pen_x
    }

    /// Returns `(glyph_id, x_advance_fx, byte_len, is_ligature)` for the token at `pos`.
    #[inline(always)]
    fn next_token(&self, text: &str, pos: usize) -> (u16, i32, usize, bool) {
        let b = text.as_bytes()[pos];

        // 1. Optional ligature longest-prefix check (128-bit ASCII mask + non-ASCII flag).
        let may_ligature = self.ligatures_enabled
            && if b < 128 {
                ((self.ligature_first_mask >> b) & 1) != 0
            } else {
                self.has_non_ascii_ligature
            };
        if may_ligature {
            let rest = &text[pos..];
            for compiled in &self.ligatures {
                if rest.starts_with(compiled.rule.sequence) {
                    return (
                        compiled.rule.glyph_id,
                        compiled.resolved_advance_fx,
                        compiled.rule.sequence.len(),
                        true,
                    );
                }
            }
        }

        // 2. O(1) ASCII fast path.
        if b < 128 {
            let m = self.ascii[b as usize];
            return (m.glyph_id, m.x_advance, 1, false);
        }

        // 3. Non-ASCII UTF-8 fallback.
        let ch = text[pos..].chars().next().unwrap_or('\u{FFFD}');
        let gid = u16::try_from(ch as u32).unwrap_or(0);
        (gid, self.fallback_advance_fx, ch.len_utf8(), false)
    }
}

const Z_UPPER: u8 = b'Z';

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_fast_path_shapes_and_measures_accurately() {
        let cell = 8 * FX;
        let shaper = ShaperFast::monospace(cell, 16 * FX);
        let glyphs = shaper.shape("Hello");
        assert_eq!(glyphs.len(), 5);
        for (idx, g) in glyphs.iter().enumerate() {
            assert_eq!(g.cluster, idx as u32);
            assert_eq!(g.cluster_len, 1);
            assert_eq!(g.x_pos, idx as i32 * cell);
            assert_eq!(g.x_advance, cell);
            assert!(!g.is_ligature);
        }
        assert_eq!(shaper.measure_width("Hello"), 5 * cell);
    }

    #[test]
    fn pairwise_kerning_adjusts_advances_for_latin_pairs() {
        let shaper = ShaperFast::proportional_default(16);
        let unkerned = shaper.clone().with_kern_table(KernTable::new());

        for pair in ["AV", "To", "We", "fi", "VA", "LT"] {
            let w_kerned = shaper.measure_width(pair);
            let w_plain = unkerned.measure_width(pair);
            assert!(
                w_kerned < w_plain,
                "expected negative kerning for {:?}: kerned={} plain={}",
                pair,
                w_kerned,
                w_plain
            );

            let shaped = shaper.shape(pair);
            assert_eq!(shaped.len(), 2);
            let b = pair.as_bytes();
            let k = shaper.kern_table().get(b[0] as u16, b[1] as u16);
            assert!(k < 0);
            assert_eq!(
                shaped[1].x_pos,
                shaper.ascii_metric(b[0]).unwrap().x_advance + k
            );
            assert_eq!(shaped[0].x_advance, shaped[1].x_pos);
        }
    }

    #[test]
    fn programming_ligatures_substitute_when_enabled_and_preserve_monospace_width() {
        let cell = 10 * FX;
        let shaper_off = ShaperFast::monospace(cell, 18 * FX);
        let shaper_on = shaper_off.clone().with_ligatures(true);

        let src = "a -> b => c != d == e <= f >= g :: h";
        let plain = shaper_off.shape(src);
        let lig = shaper_on.shape(src);

        // 7 two-char ligatures collapse 7 pairs -> 7 fewer glyphs.
        assert_eq!(plain.len() - lig.len(), 7);
        // Total advance width stays identical to the monospace grid!
        assert_eq!(shaper_on.measure_width(src), shaper_off.measure_width(src));

        let lig_ids: Vec<u16> = lig
            .iter()
            .filter(|g| g.is_ligature)
            .map(|g| g.glyph_id)
            .collect();
        assert_eq!(
            lig_ids,
            alloc::vec![
                GLYPH_LIG_ARROW,
                GLYPH_LIG_FAT_ARROW,
                GLYPH_LIG_NOT_EQ,
                GLYPH_LIG_EQ_EQ,
                GLYPH_LIG_LE,
                GLYPH_LIG_GE,
                GLYPH_LIG_DOUBLE_COLON,
            ]
        );
        for g in lig.iter().filter(|g| g.is_ligature) {
            assert_eq!(g.cluster_len, 2);
            assert_eq!(g.x_advance, 2 * cell);
        }
    }

    #[test]
    fn word_boundary_and_greedy_wrapping_produce_exact_line_metrics() {
        let cell = 10 * FX;
        let line_h = 20 * FX;
        let shaper = ShaperFast::monospace(cell, line_h);
        let text = "hello world foo bar";

        // Max width = 11 cells (110 px): "hello world" fits (11 chars), "foo bar" fits (7 chars).
        let wrapped = shaper.wrap(text, 11 * cell, WrapMode::WordBoundary);
        assert_eq!(wrapped.lines.len(), 2);
        assert_eq!(&text[wrapped.lines[0].byte_start..wrapped.lines[0].byte_end], "hello world");
        assert_eq!(&text[wrapped.lines[1].byte_start..wrapped.lines[1].byte_end], "foo bar");
        assert_eq!(wrapped.lines[0].width_fx, 11 * cell);
        assert_eq!(wrapped.lines[1].width_fx, 7 * cell);
        assert_eq!(wrapped.lines[0].y_offset_fx, 0);
        assert_eq!(wrapped.lines[1].y_offset_fx, line_h);
        assert_eq!(wrapped.max_line_width_fx, 11 * cell);
        assert_eq!(wrapped.total_height_fx, 2 * line_h);

        // Each line's glyphs start at x_pos == 0.
        assert_eq!(wrapped.glyphs[wrapped.lines[0].glyph_start].x_pos, 0);
        assert_eq!(wrapped.glyphs[wrapped.lines[1].glyph_start].x_pos, 0);

        // Tighter width (8 cells): breaks cleanly at word boundaries.
        let tight = shaper.wrap(text, 8 * cell, WrapMode::WordBoundary);
        let tight_strs: Vec<&str> = tight
            .lines
            .iter()
            .map(|l| &text[l.byte_start..l.byte_end])
            .collect();
        assert_eq!(tight_strs, alloc::vec!["hello", "world", "foo bar"]);

        // Greedy wrap at 6 cells splits mid-word.
        let greedy = shaper.wrap("abcdefghij", 6 * cell, WrapMode::Greedy);
        let greedy_strs: Vec<&str> = greedy
            .lines
            .iter()
            .map(|l| &"abcdefghij"[l.byte_start..l.byte_end])
            .collect();
        assert_eq!(greedy_strs, alloc::vec!["abcdef", "ghij"]);

        // Hard newlines are preserved.
        let multi = shaper.wrap("one\ntwo\n", 40 * cell, WrapMode::WordBoundary);
        assert_eq!(multi.lines.len(), 3);
        assert!(multi.lines[0].hard_break);
        assert!(multi.lines[1].hard_break);
        assert!(!multi.lines[2].hard_break);
        assert_eq!(multi.lines[2].width_fx, 0);
    }

    #[test]
    fn custom_longest_match_ligature_and_oversized_word_and_utf8_clusters() {
        let cell = 8 * FX;
        let mut shaper = ShaperFast::monospace(cell, 16 * FX).with_ligatures(true);
        shaper.add_ligature(LigatureRule {
            sequence: "===",
            glyph_id: 0xF100,
            advance_fx: None,
        });

        let glyphs = shaper.shape("a === b == c");
        let ligs: Vec<(u16, u8)> = glyphs
            .iter()
            .filter(|g| g.is_ligature)
            .map(|g| (g.glyph_id, g.cluster_len))
            .collect();
        assert_eq!(ligs, alloc::vec![(0xF100, 3), (GLYPH_LIG_EQ_EQ, 2)]);

        // Oversized single word falls back to character-level break without looping.
        let wrapped = shaper.wrap("supercalifragilistic", 5 * cell, WrapMode::WordBoundary);
        assert_eq!(wrapped.lines.len(), 4);
        for l in &wrapped.lines {
            assert!(l.width_fx <= 5 * cell);
        }

        // Non-ASCII UTF-8 bytes preserve exact byte cluster offsets.
        let utf8 = "aé->b";
        let g = shaper.shape(utf8);
        assert_eq!(g.len(), 4); // 'a' (1), 'é' (2), "->" (2), 'b' (1)
        assert_eq!(g[0].cluster, 0);
        assert_eq!(g[1].cluster, 1);
        assert_eq!(g[1].cluster_len, 2);
        assert_eq!(g[2].cluster, 3);
        assert_eq!(g[2].cluster_len, 2);
        assert!(g[2].is_ligature);
        assert_eq!(g[3].cluster, 5);
    }

    #[cfg(feature = "bundled-fonts")]
    #[test]
    fn from_font_shapes_geist_sans_with_real_kerning() {
        let font = Font::new(crate::GEIST_SANS).expect("parse Geist Sans");
        let shaper = ShaperFast::from_font(&font, 16 * 64);
        assert!(!shaper.kern_table().is_empty(), "Geist Sans has ASCII kerning pairs");
        let glyphs = shaper.shape("AVATAR To We");
        assert_eq!(glyphs.len(), 12);
        assert!(shaper.measure_width("AVATAR To We") > 0);
    }
}
