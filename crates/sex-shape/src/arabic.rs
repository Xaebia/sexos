// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Arabic letters join their neighbours. Drawn a character a cell, each letter takes
//! the presentation form its neighbours call for: medial between two joining
//! letters, initial or final at a word's edges, isolated alone. Harakat and other
//! marks are transparent: letters join across them.
use super::arabic_forms::FORMS;

const TATWEEL: u32 = 0x0640;
const ZWJ: u32 = 0x200D;

/// Direct O(1) lookup table for U+0600..=U+06FF built at compile time from `FORMS`.
/// Each slot holds `(isolated, final, initial, medial)`; all-zero means absent.
const FORMS_LUT: [(u16, u16, u16, u16); 256] = {
    let mut lut = [(0u16, 0u16, 0u16, 0u16); 256];
    let mut i = 0;
    while i < FORMS.len() {
        let (ch, iso, fin, ini, med) = FORMS[i];
        assert!(ch >= 0x0600 && ch <= 0x06FF);
        assert!((iso | fin) != 0);
        let slot = (ch - 0x0600) as usize;
        assert!((lut[slot].0 | lut[slot].1) == 0);
        lut[slot] = (iso, fin, ini, med);
        i += 1;
    }
    lut
};

/// 256-bit membership bitmap for transparent Arabic marks in U+0600..=U+06FF.
const TRANSPARENT_BITS: [u64; 4] = {
    let mut bits = [0u64; 4];
    let mut off = 0u32;
    while off < 256 {
        let c = 0x0600 + off;
        let is_t = matches!(
            c,
            0x0610..=0x061A
                | 0x064B..=0x065F
                | 0x0670
                | 0x06D6..=0x06DC
                | 0x06DF..=0x06E4
                | 0x06E7
                | 0x06E8
                | 0x06EA..=0x06ED
        );
        if is_t {
            bits[(off >> 6) as usize] |= 1u64 << (off & 63);
        }
        off += 1;
    }
    bits
};

#[inline]
fn forms(c: u32) -> Option<(u16, u16, u16, u16)> {
    let idx = c.wrapping_sub(0x0600);
    if idx >= 256 {
        return None;
    }
    let f = FORMS_LUT[idx as usize];
    if (f.0 | f.1) != 0 { Some(f) } else { None }
}

/// Marks that do not break joining (the Arabic harakat, superscript alef, Quranic marks).
#[inline]
pub fn transparent(c: u32) -> bool {
    let idx = c.wrapping_sub(0x0600);
    idx < 256 && ((TRANSPARENT_BITS[(idx >> 6) as usize] >> (idx & 63)) & 1) != 0
}

/// Joins to the letter after it (dual-joining letters, tatweel, ZWJ).
#[inline]
fn joins_forward(c: u32) -> bool {
    c == TATWEEL || c == ZWJ || forms(c).is_some_and(|f| f.2 != 0)
}

/// Joins to the letter before it (dual- and right-joining letters, tatweel, ZWJ).
#[inline]
fn joins_back(c: u32) -> bool {
    c == TATWEEL || c == ZWJ || forms(c).is_some_and(|f| f.1 != 0)
}

#[inline]
fn form_with(before: u32, c: u32, after: u32, (iso, fin, ini, med): (u16, u16, u16, u16)) -> u32 {
    let back = joins_forward(before) && fin != 0;
    let fwd = joins_back(after) && ini != 0;
    let pick = match (back, fwd) {
        (true, true) if med != 0 => med,
        (true, _) => fin,
        (false, true) => ini,
        _ => iso,
    };
    if pick != 0 { pick as u32 } else { c }
}

/// The form of `c` between `before` and `after` (the nearest non-transparent
/// characters, 0 at the line's edges).
#[inline]
pub fn form(before: u32, c: u32, after: u32) -> u32 {
    let Some(entry) = forms(c) else { return c };
    form_with(before, c, after, entry)
}

#[inline]
fn decode(text: &[u8], at: usize) -> Option<(u32, usize)> {
    let b0 = *text.get(at)?;
    if b0 < 0x80 {
        return Some((b0 as u32, at + 1));
    }
    if (0xC2..=0xDF).contains(&b0) {
        let b1 = *text.get(at + 1)?;
        if (b1 & 0xC0) == 0x80 {
            return Some(((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), at + 2));
        }
        return None;
    }
    let n = match b0 {
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return None,
    };
    let s = core::str::from_utf8(text.get(at..at + n)?).ok()?;
    Some((s.chars().next()? as u32, at + n))
}

/// The form of the character starting at byte `at` of UTF-8 `text`, looking past
/// transparent marks to its neighbours on the same line.
pub fn form_at(text: &[u8], at: usize) -> Option<u32> {
    let (c, end) = decode(text, at)?;
    let Some(entry) = forms(c) else { return Some(c) };
    let mut after = 0;
    let mut i = end;
    while let Some((n, e)) = decode(text, i) {
        if n == 10 { break; }
        if !transparent(n) { after = n; break; }
        i = e;
    }
    let mut before = 0;
    let mut j = at;
    while j > 0 {
        let mut k = j - 1;
        while k > 0 && text[k] & 0xC0 == 0x80 { k -= 1; }
        let Some((p, _)) = decode(text, k) else { break };
        if p == 10 { break; }
        if !transparent(p) { before = p; break; }
        j = k;
    }
    Some(form_with(before, c, after, entry))
}
