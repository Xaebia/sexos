// SPDX-License-Identifier: GPL-3.0-only
//! Find and replace over a [`Doc`](crate::Doc): plain text, optionally ignoring ASCII
//! case, wrapping around the end. Replace-all is one undo step.

use crate::Doc;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options { pub ignore_case: bool, pub whole_word: bool }

const LO: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const HI: u64 = 0x8080_8080_8080_8080;

/// Carry-free SWAR zero-byte detector: sets bit 7 (`0x80`) of lane `k` iff byte `k` of `x` is 0.
/// Because `(b & 0x7F) + 0x7F <= 0xFE`, no lane can ever carry into the next byte (zero false positives).
#[inline]
fn zero_bytes(x: u64) -> u64 {
    !(((x & LOW7) + LOW7) | x) & HI
}

const FOLD_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = if i >= b'A' as usize && i <= b'Z' as usize { (i + 32) as u8 } else { i as u8 };
        i += 1;
    }
    lut
};

const WORD_LUT: [bool; 256] = {
    let mut lut = [false; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        lut[i] = b.is_ascii_alphanumeric() || b == b'_';
        i += 1;
    }
    lut
};

#[inline]
fn eq(a: u8, b: u8, o: Options) -> bool {
    if o.ignore_case { FOLD_LUT[a as usize] == FOLD_LUT[b as usize] } else { a == b }
}

#[inline]
fn word(b: u8) -> bool { WORD_LUT[b as usize] }

#[inline]
fn word_boundary(hay: &[u8], pos: usize, len: usize) -> bool {
    (pos == 0 || !word(hay[pos - 1])) && hay.get(pos + len).is_none_or(|&b| !word(b))
}

#[inline]
fn eq_slice(a: &[u8], b: &[u8], ignore_case: bool) -> bool {
    if !ignore_case {
        a == b
    } else {
        a.iter().zip(b).all(|(&x, &y)| FOLD_LUT[x as usize] == FOLD_LUT[y as usize])
    }
}

/// For any ASCII letter `b`, `(x | 0x20) == (b | 0x20)` is exact for ASCII case-insensitive
/// equality; for all other bytes, mask is 0 and `(x | 0) == b` is exact equality.
#[inline]
fn swar_params(b: u8, ignore_case: bool) -> (u64, u64) {
    if ignore_case && b.is_ascii_alphabetic() {
        (0x20u64 * LO, ((b | 0x20) as u64) * LO)
    } else {
        (0, (b as u64) * LO)
    }
}

#[inline]
fn find_first_impl<const IGNORE_CASE: bool>(
    hay: &[u8],
    needle: &[u8],
    start: usize,
    end_excl: usize,
    whole_word: bool,
) -> Option<usize> {
    let n = needle.len();
    let limit = end_excl.min(hay.len() - n + 1);
    if start >= limit { return None; }

    if n == 1 {
        let b0 = needle[0];
        let (m0, t0) = swar_params(b0, IGNORE_CASE);
        let f0 = FOLD_LUT[b0 as usize];
        let mut i = start;
        while i + 8 <= limit {
            let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
            let w = if IGNORE_CASE { w | m0 } else { w };
            let x = w ^ t0;
            let mut hits = zero_bytes(x);
            while hits != 0 {
                let off = (hits.trailing_zeros() >> 3) as usize;
                let pos = i + off;
                if !whole_word || word_boundary(hay, pos, 1) { return Some(pos); }
                hits &= !(0x80u64 << (off * 8));
            }
            i += 8;
        }
        while i < limit {
            let ok = if IGNORE_CASE { FOLD_LUT[hay[i] as usize] == f0 } else { hay[i] == b0 };
            if ok && (!whole_word || word_boundary(hay, i, 1)) { return Some(i); }
            i += 1;
        }
        return None;
    }

    let last_off = n - 1;
    let first = needle[0];
    let last = needle[last_off];
    let (mf, tf) = swar_params(first, IGNORE_CASE);
    let (ml, tl) = swar_params(last, IGNORE_CASE);
    let ff = FOLD_LUT[first as usize];
    let fl = FOLD_LUT[last as usize];
    let mid = &needle[1..last_off];

    let mut i = start;
    while i + 8 <= limit {
        let wf = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let wl = u64::from_le_bytes(hay[i + last_off..i + last_off + 8].try_into().unwrap());
        let wf = if IGNORE_CASE { wf | mf } else { wf };
        let wl = if IGNORE_CASE { wl | ml } else { wl };
        let xf = wf ^ tf;
        let xl = wl ^ tl;
        let mut hits = zero_bytes(xf) & zero_bytes(xl);
        while hits != 0 {
            let off = (hits.trailing_zeros() >> 3) as usize;
            let pos = i + off;
            if eq_slice(&hay[pos + 1..pos + last_off], mid, IGNORE_CASE)
                && (!whole_word || word_boundary(hay, pos, n))
            {
                return Some(pos);
            }
            hits &= !(0x80u64 << (off * 8));
        }
        i += 8;
    }
    while i < limit {
        let fl_ok = if IGNORE_CASE {
            FOLD_LUT[hay[i] as usize] == ff && FOLD_LUT[hay[i + last_off] as usize] == fl
        } else {
            hay[i] == first && hay[i + last_off] == last
        };
        if fl_ok
            && eq_slice(&hay[i + 1..i + last_off], mid, IGNORE_CASE)
            && (!whole_word || word_boundary(hay, i, n))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_last_impl<const IGNORE_CASE: bool>(
    hay: &[u8],
    needle: &[u8],
    start: usize,
    end_excl: usize,
    whole_word: bool,
) -> Option<usize> {
    let n = needle.len();
    let mut hi = end_excl.min(hay.len() - n + 1);
    if start >= hi { return None; }

    if n == 1 {
        let b0 = needle[0];
        let (m0, t0) = swar_params(b0, IGNORE_CASE);
        let f0 = FOLD_LUT[b0 as usize];
        while hi >= start + 8 {
            let base = hi - 8;
            let w = u64::from_le_bytes(hay[base..base + 8].try_into().unwrap());
            let w = if IGNORE_CASE { w | m0 } else { w };
            let x = w ^ t0;
            let mut hits = zero_bytes(x);
            while hits != 0 {
                let off = 7 - ((hits.leading_zeros() >> 3) as usize);
                let pos = base + off;
                if !whole_word || word_boundary(hay, pos, 1) { return Some(pos); }
                hits &= !(0x80u64 << (off * 8));
            }
            hi = base;
        }
        while hi > start {
            hi -= 1;
            let ok = if IGNORE_CASE { FOLD_LUT[hay[hi] as usize] == f0 } else { hay[hi] == b0 };
            if ok && (!whole_word || word_boundary(hay, hi, 1)) { return Some(hi); }
        }
        return None;
    }

    let last_off = n - 1;
    let first = needle[0];
    let last = needle[last_off];
    let (mf, tf) = swar_params(first, IGNORE_CASE);
    let (ml, tl) = swar_params(last, IGNORE_CASE);
    let ff = FOLD_LUT[first as usize];
    let fl = FOLD_LUT[last as usize];
    let mid = &needle[1..last_off];

    while hi >= start + 8 {
        let base = hi - 8;
        let wf = u64::from_le_bytes(hay[base..base + 8].try_into().unwrap());
        let wl = u64::from_le_bytes(hay[base + last_off..base + last_off + 8].try_into().unwrap());
        let wf = if IGNORE_CASE { wf | mf } else { wf };
        let wl = if IGNORE_CASE { wl | ml } else { wl };
        let xf = wf ^ tf;
        let xl = wl ^ tl;
        let mut hits = zero_bytes(xf) & zero_bytes(xl);
        while hits != 0 {
            let off = 7 - ((hits.leading_zeros() >> 3) as usize);
            let pos = base + off;
            if eq_slice(&hay[pos + 1..pos + last_off], mid, IGNORE_CASE)
                && (!whole_word || word_boundary(hay, pos, n))
            {
                return Some(pos);
            }
            hits &= !(0x80u64 << (off * 8));
        }
        hi = base;
    }
    while hi > start {
        hi -= 1;
        let fl_ok = if IGNORE_CASE {
            FOLD_LUT[hay[hi] as usize] == ff && FOLD_LUT[hay[hi + last_off] as usize] == fl
        } else {
            hay[hi] == first && hay[hi + last_off] == last
        };
        if fl_ok
            && eq_slice(&hay[hi + 1..hi + last_off], mid, IGNORE_CASE)
            && (!whole_word || word_boundary(hay, hi, n))
        {
            return Some(hi);
        }
    }
    None
}

#[inline]
fn find_first(hay: &[u8], needle: &[u8], start: usize, end_excl: usize, o: Options) -> Option<usize> {
    if o.ignore_case {
        find_first_impl::<true>(hay, needle, start, end_excl, o.whole_word)
    } else {
        find_first_impl::<false>(hay, needle, start, end_excl, o.whole_word)
    }
}

#[inline]
fn find_last(hay: &[u8], needle: &[u8], start: usize, end_excl: usize, o: Options) -> Option<usize> {
    if o.ignore_case {
        find_last_impl::<true>(hay, needle, start, end_excl, o.whole_word)
    } else {
        find_last_impl::<false>(hay, needle, start, end_excl, o.whole_word)
    }
}

/// True if two occurrences of `needle` can overlap (`needle[d..]` matches `needle[..n-d]`
/// for some `1 <= d < n`). Long needles conservatively return `true` to trigger local
/// clean-break synchronization instead of scanning `O(n^2)`.
fn has_self_overlap(needle: &[u8], ignore_case: bool) -> bool {
    let n = needle.len();
    if n <= 1 { return false; }
    if n > 128 { return true; }
    let first = needle[0];
    let ff = FOLD_LUT[first as usize];
    for d in 1..n {
        let f_ok = if ignore_case { FOLD_LUT[needle[d] as usize] == ff } else { needle[d] == first };
        if f_ok && eq_slice(&needle[d + 1..], &needle[1..n - d], ignore_case) {
            return true;
        }
    }
    false
}

/// Walks backward from a valid match `cur` to the start of its overlapping match chain,
/// landing on a match guaranteed to be selected by greedy left-to-right scanning from 0.
fn clean_break_start(hay: &[u8], needle: &[u8], mut cur: usize, o: Options) -> usize {
    let step = needle.len() - 1;
    while cur > 0 {
        let win_start = cur.saturating_sub(step);
        if let Some(prev) = find_first(hay, needle, win_start, cur, o) {
            cur = prev;
        } else {
            break;
        }
    }
    cur
}

/// Every match of `needle` in `hay`, left to right, not overlapping.
pub fn all(hay: &[u8], needle: &[u8], o: Options) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let n = needle.len();
    if n == 0 || n > hay.len() { return out; }
    let limit = hay.len() - n + 1;
    let mut i = 0;
    while let Some(pos) = find_first(hay, needle, i, limit, o) {
        out.push((pos, pos + n));
        i = pos + n;
    }
    out
}

/// The next match at or after `from` (wrapping), or before it when `back`.
pub fn next(hay: &[u8], needle: &[u8], from: usize, back: bool, o: Options) -> Option<(usize, usize)> {
    let n = needle.len();
    if n == 0 || n > hay.len() { return None; }
    let limit = hay.len() - n + 1;

    if !has_self_overlap(needle, o.ignore_case) {
        let split = from.min(limit);
        let pos = if back {
            find_last(hay, needle, 0, split, o)
                .or_else(|| find_last(hay, needle, split, limit, o))?
        } else {
            find_first(hay, needle, split, limit, o)
                .or_else(|| find_first(hay, needle, 0, split, o))?
        };
        return Some((pos, pos + n));
    }

    // Self-overlapping needle: zero-alloc exact parity with greedy left-to-right `all()`.
    if back {
        let end_lim = from.min(limit);
        if let Some(pos) = find_last(hay, needle, 0, end_lim, o) {
            let cur = clean_break_start(hay, needle, pos, o);
            let mut best = cur;
            let mut i = cur + n;
            while i < end_lim {
                let Some(m) = find_first(hay, needle, i, end_lim, o) else { break; };
                best = m;
                i = m + n;
            }
            return Some((best, best + n));
        }
        let pos = find_last(hay, needle, 0, limit, o)?;
        let cur = clean_break_start(hay, needle, pos, o);
        let mut best = cur;
        let mut i = cur + n;
        while i < limit {
            let Some(m) = find_first(hay, needle, i, limit, o) else { break; };
            best = m;
            i = m + n;
        }
        Some((best, best + n))
    } else {
        let start = from.min(limit);
        if let Some(pos) = find_first(hay, needle, start, limit, o) {
            let cur = clean_break_start(hay, needle, pos, o);
            let mut m = cur;
            loop {
                if m >= from {
                    return Some((m, m + n));
                }
                let Some(nxt) = find_first(hay, needle, m + n, limit, o) else { break; };
                m = nxt;
            }
        }
        let first = find_first(hay, needle, 0, limit, o)?;
        Some((first, first + n))
    }
}

/// Selects the next match after the cursor. False if there is none.
pub fn find_next(doc: &mut Doc, needle: &[u8], back: bool, o: Options) -> bool {
    let from = if back { doc.selection().map_or(doc.cursor, |s| s.0) } else { doc.selection().map_or(doc.cursor, |s| s.0 + 1) };
    match next(doc.text(), needle, from, back, o) {
        Some((a, b)) => { doc.select(a, b); true }
        None => false,
    }
}

/// Replaces the selected match (if the selection is one) and selects the next.
pub fn replace_next(doc: &mut Doc, needle: &[u8], with: &[u8], o: Options) -> bool {
    if let Some((a, b)) = doc.selection() {
        let sel = &doc.text()[a..b];
        if sel.len() == needle.len() && sel.iter().zip(needle).all(|(x, y)| eq(*x, *y, o)) {
            doc.replace(a, b, with);
            doc.seal();
        }
    }
    find_next(doc, needle, false, o)
}

/// Replaces every match; one undo step. Returns how many.
pub fn replace_all(doc: &mut Doc, needle: &[u8], with: &[u8], o: Options) -> usize {
    let hits = all(doc.text(), needle, o);
    if hits.is_empty() { return 0; }
    let (first, last) = (hits[0].0, hits[hits.len() - 1].1);
    let mut out = Vec::with_capacity(last - first);
    let mut at = first;
    for (a, b) in &hits { out.extend_from_slice(&doc.text()[at..*a]); out.extend_from_slice(with); at = *b; }
    doc.seal();
    doc.replace(first, last, &out);
    doc.seal();
    hits.len()
}
