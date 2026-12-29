// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The order a line is shown in. A line with right-to-left letters is laid out by
//! the Unicode Bidirectional Algorithm for one line (UAX #9, rules P2-P3, W1-W7,
//! N1-N2, I1-I2, L1-L2), its direction taken from its first strong letter.
//! Explicit embeddings and isolates are ignored (treated as BN). No allocation: a
//! line of up to [`MAX`] characters; longer lines are shown as stored.
//! Tests check it against the `unicode-bidi` crate.
use super::bidi_classes::RUNS;

pub const MAX: usize = 256;
const MAX_PAIRS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class { L, R, AL, EN, ES, ET, AN, CS, NSM, BN, B, S, WS, ON }
use Class::*;

const ALL: [Class; 14] = [L, R, AL, EN, ES, ET, AN, CS, NSM, BN, B, S, WS, ON];

const fn build_lut<const N: usize>(base: u32) -> [Class; N] {
    let mut table = [ON; N];
    let mut run = 0usize;
    let mut off = 0u32;
    while (off as usize) < N {
        let cp = base + off;
        while run + 1 < RUNS.len() && RUNS[run + 1].0 <= cp {
            run += 1;
        }
        table[off as usize] = ALL[RUNS[run].1 as usize];
        off += 1;
    }
    table
}

/// Direct 128-byte O(1) bidi class lookup table for ASCII `0x00..=0x7F`, derived
/// directly from `RUNS` at compile time.
const ASCII_CLASS: [Class; 128] = build_lut::<128>(0x0000);

/// Direct 368-byte O(1) bidi class LUT for Hebrew + Arabic (`U+0590..=U+06FF`),
/// eliminating binary searches on the primary RTL blocks.
const HEB_ARB_CLASS: [Class; 368] = build_lut::<368>(0x0590);

/// Direct 112-byte O(1) bidi class LUT for General Punctuation & Bidi Controls
/// (`U+2000..=U+206F`: LRM/RLM, ZWSP, ZWJ, isolates, embeddings, spaces, dashes).
const PUNCT_CTRL_CLASS: [Class; 112] = build_lut::<112>(0x2000);

/// First `RUNS` index covering `0x80`, skipping the 24 pure-ASCII runs.
const NON_ASCII_RUN_START: usize = {
    let mut run = 0usize;
    while run + 1 < RUNS.len() && RUNS[run + 1].0 <= 0x80 {
        run += 1;
    }
    run
};

/// Compile-time walls proving:
/// 1. No ASCII byte is R, AL, AN, or NSM (proves SWAR ASCII skip & zero-level fast path).
/// 2. All 6 BD16 brackets have original class `ON` (invariant through W1..W7).
/// 3. Every `R`/`AL` scalar in `RUNS` lies in `0x0590..=0x1EFFF` outside `0x2010..=0xFB1C`.
const _: () = {
    let mut b = 0usize;
    while b < 128 {
        assert!(!matches!(ASCII_CLASS[b], R | AL | AN | NSM));
        b += 1;
    }
    assert!(matches!(ASCII_CLASS[b'(' as usize], ON));
    assert!(matches!(ASCII_CLASS[b')' as usize], ON));
    assert!(matches!(ASCII_CLASS[b'[' as usize], ON));
    assert!(matches!(ASCII_CLASS[b']' as usize], ON));
    assert!(matches!(ASCII_CLASS[b'{' as usize], ON));
    assert!(matches!(ASCII_CLASS[b'}' as usize], ON));

    let mut i = 0usize;
    while i < RUNS.len() {
        let cls = RUNS[i].1;
        if cls == R as u8 || cls == AL as u8 {
            let start = RUNS[i].0;
            let end = if i + 1 < RUNS.len() { RUNS[i + 1].0 - 1 } else { 0x10_FFFF };
            assert!(start >= 0x0590 && end <= 0x1EFFF);
            assert!(end < 0x2010 || start > 0xFB1C);
        }
        i += 1;
    }
};

#[inline]
fn class_non_ascii(u: u32) -> Class {
    let heb_arb = u.wrapping_sub(0x0590);
    if heb_arb < HEB_ARB_CLASS.len() as u32 {
        return HEB_ARB_CLASS[heb_arb as usize];
    }
    let punct = u.wrapping_sub(0x2000);
    if punct < PUNCT_CTRL_CLASS.len() as u32 {
        return PUNCT_CTRL_CLASS[punct as usize];
    }
    let tail = &RUNS[NON_ASCII_RUN_START..];
    let i = tail.partition_point(|r| r.0 <= u).saturating_sub(1);
    ALL[tail[i].1 as usize]
}

#[inline]
pub fn class(c: char) -> Class {
    let u = c as u32;
    if u < 128 {
        return ASCII_CLASS[u as usize];
    }
    class_non_ascii(u)
}

/// Byte offset of the first non-ASCII byte (`>= 0x80`), or `bytes.len()` if pure ASCII.
/// Scans 32 bytes (4× `u64` OR-reduction) and 8 bytes (`u64`) at a time via SWAR.
#[inline]
fn first_non_ascii(bytes: &[u8]) -> usize {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let mut i = 0usize;
    for chunk in bytes.chunks_exact(32) {
        let w0 = u64::from_ne_bytes(chunk[0..8].try_into().unwrap());
        let w1 = u64::from_ne_bytes(chunk[8..16].try_into().unwrap());
        let w2 = u64::from_ne_bytes(chunk[16..24].try_into().unwrap());
        let w3 = u64::from_ne_bytes(chunk[24..32].try_into().unwrap());
        if ((w0 | w1 | w2 | w3) & HIGH_BITS) != 0 {
            break;
        }
        i += 32;
    }
    for chunk in bytes[i..].chunks_exact(8) {
        let w = u64::from_ne_bytes(chunk.try_into().unwrap());
        if (w & HIGH_BITS) != 0 {
            break;
        }
        i += 8;
    }
    while i < bytes.len() && bytes[i] < 0x80 {
        i += 1;
    }
    i
}

/// True if any character could need reordering (Hebrew, Arabic, Syriac, Thaana,
/// NKo, their presentation forms, other right-to-left scripts, direction marks).
pub fn needs_reorder(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        i += first_non_ascii(&bytes[i..]);
        if i >= bytes.len() {
            return false;
        }
        let lead = bytes[i];
        // 2-byte UTF-8 with lead 0xC2..=0xD5 decodes to U+0080..=U+057F (< U+0590),
        // compile-time proven to contain no R, AL, or U+200F.
        if (0xC2..=0xD5).contains(&lead) {
            i += 2;
            continue;
        }
        let Some(c) = text[i..].chars().next() else {
            return false;
        };
        let u = c as u32;
        if u >= 0x0590
            && u <= 0x1EFFF
            && !(0x2010..=0xFB1C).contains(&u)
            && (u == 0x200F || matches!(class_non_ascii(u), R | AL))
        {
            return true;
        }
        i += c.len_utf8();
    }
    false
}

/// The paragraph is right-to-left (its first strong letter is).
pub fn is_rtl(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if ASCII_CLASS[b as usize] == L {
                return false;
            }
            i += 1;
        } else {
            let Some(c) = line[i..].chars().next() else {
                return false;
            };
            match class_non_ascii(c as u32) {
                L => return false,
                R | AL => return true,
                _ => i += c.len_utf8(),
            }
        }
    }
    false
}

#[inline]
fn dir(c: Class) -> Option<Class> {
    match c {
        L => Some(L),
        R | EN | AN => Some(R),
        _ => None,
    }
}

/// O(1)-amortized BD16 bracket matcher (UAX #9 bounded 63-deep stack).
/// Maintains per-kind stack links so closing brackets match in O(1) without linear scan,
/// and writes `pair_close[open] = close` so N0 iterates pairs in ascending `open` order
/// with zero sorting.
struct Bd16Matcher {
    stack: [(u16, u8, u8); 63],
    top_of_kind: [u8; 3],
    depth: usize,
    npairs: usize,
    stopped: bool,
}

impl Bd16Matcher {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [(0, 0, 0); 63],
            top_of_kind: [u8::MAX; 3],
            depth: 0,
            npairs: 0,
            stopped: false,
        }
    }

    #[inline]
    fn step(&mut self, pos: usize, c: char, pair_close: &mut [u16], max_pairs: usize) {
        if self.stopped {
            return;
        }
        match c {
            '(' | '[' | '{' => {
                if self.depth == self.stack.len() {
                    self.stopped = true;
                    return;
                }
                let kind = match c {
                    '(' => 0u8,
                    '[' => 1u8,
                    _ => 2u8,
                };
                self.stack[self.depth] = (pos as u16, kind, self.top_of_kind[kind as usize]);
                self.top_of_kind[kind as usize] = self.depth as u8;
                self.depth += 1;
            }
            ')' | ']' | '}' => {
                let kind = match c {
                    ')' => 0usize,
                    ']' => 1usize,
                    _ => 2usize,
                };
                let k = self.top_of_kind[kind];
                if k != u8::MAX {
                    let k_usize = k as usize;
                    if self.npairs < max_pairs {
                        pair_close[self.stack[k_usize].0 as usize] = pos as u16;
                        self.npairs += 1;
                    }
                    // Each pushed slot is popped at most once across the line: O(N) total.
                    while self.depth > k_usize {
                        self.depth -= 1;
                        let (_, popped_kind, prev) = self.stack[self.depth];
                        self.top_of_kind[popped_kind as usize] = prev;
                    }
                }
            }
            _ => {}
        }
    }
}

#[inline]
const fn cls_bit(c: Class) -> u16 {
    1u16 << (c as u8)
}

/// Strictly-O(N) weak type resolution (W1-W7), skipping passes whose trigger
/// classes are absent from `seen_mask`.
#[inline]
fn resolve_weak(t: &mut [Class], e: Class, seen_mask: u16) {
    let n = t.len();

    // W1: NSM takes the previous non-BN type (sos at start).
    if (seen_mask & cls_bit(NSM)) != 0 {
        let mut prev = e;
        for ti in t.iter_mut() {
            if *ti == BN {
                continue;
            }
            if *ti == NSM {
                *ti = prev;
            }
            prev = *ti;
        }
    }

    // W2: EN after AL is AN. W3: AL is R (fused single pass).
    if (seen_mask & cls_bit(AL)) != 0 {
        let mut strong = e;
        for ti in t.iter_mut() {
            match *ti {
                L | R => strong = *ti,
                AL => {
                    strong = AL;
                    *ti = R;
                }
                EN if strong == AL => *ti = AN,
                _ => {}
            }
        }
    }

    // W4: one separator between two numbers of the same kind joins them.
    // Strictly O(N): tracks `prev_non_bn` in a register and only scans forward across BN
    // on ES/CS; distinct ES/CS forward scans traverse pairwise-disjoint BN runs.
    if (seen_mask & (cls_bit(ES) | cls_bit(CS))) != 0
        && (seen_mask & (cls_bit(EN) | cls_bit(AN))) != 0
    {
        let mut prev_non_bn: Option<Class> = None;
        for i in 0..n {
            let ti = t[i];
            if ti == BN {
                continue;
            }
            if matches!(ti, ES | CS) {
                let mut j = i + 1;
                while j < n && t[j] == BN {
                    j += 1;
                }
                let q = if j < n { Some(t[j]) } else { None };
                match ti {
                    ES if prev_non_bn == Some(EN) && q == Some(EN) => t[i] = EN,
                    CS if prev_non_bn == Some(EN) && q == Some(EN) => t[i] = EN,
                    CS if prev_non_bn == Some(AN) && q == Some(AN) => t[i] = AN,
                    _ => {}
                }
            }
            prev_non_bn = Some(t[i]);
        }
    }

    // W5: a run of ET (and BN) next to EN is EN. Strictly O(N) via `prev_non_bn`.
    if (seen_mask & cls_bit(ET)) != 0 && (seen_mask & cls_bit(EN)) != 0 {
        let mut prev_non_bn: Option<Class> = None;
        let mut i = 0usize;
        while i < n {
            if t[i] == ET {
                let start = i;
                while i < n && (t[i] == ET || t[i] == BN) {
                    i += 1;
                }
                let before = prev_non_bn == Some(EN);
                let after = i < n && t[i] == EN;
                if before || after {
                    for tk in &mut t[start..i] {
                        if *tk == ET {
                            *tk = EN;
                        }
                    }
                    prev_non_bn = Some(EN);
                } else {
                    prev_non_bn = Some(ET);
                }
            } else {
                if t[i] != BN {
                    prev_non_bn = Some(t[i]);
                }
                i += 1;
            }
        }
    }

    // W6: other separators and terminators are neutral.
    // W7: EN after L (or an L paragraph start) is L (fused single pass).
    if (seen_mask & (cls_bit(ES) | cls_bit(ET) | cls_bit(CS) | cls_bit(EN))) != 0 {
        let mut strong = e;
        for ti in t.iter_mut() {
            match *ti {
                ES | ET | CS => *ti = ON,
                L | R => strong = *ti,
                EN if strong == L => *ti = L,
                _ => {}
            }
        }
    }
}

/// Strictly-O(N) N0 paired-bracket resolution (BD16).
/// Because pairs are well-nested and visited in ascending `open` order:
/// - Earlier pairs never mutate inside a later pair's `(open+1..close)`, so O(1) prefix
///   counts answer `inside` queries exactly.
/// - Every earlier mutation lands at indices `>= open_prev`, so a single monotonic
///   `cursor` sweeping `0..open` sees every prior bracket/NSM mutation and tracks the
///   exact dynamic `before` strong type in O(N) total time.
#[inline]
fn resolve_n0_brackets(
    t: &mut [Class],
    orig: &[Class],
    pair_close: &[u16],
    pref: &mut [(u16, u16)],
    e: Class,
) {
    let n = t.len();
    pref[0] = (0, 0);
    let mut ce = 0u16;
    let mut copp = 0u16;
    for idx in 0..n {
        if let Some(d) = dir(t[idx]) {
            if d == e {
                ce += 1;
            } else {
                copp += 1;
            }
        }
        pref[idx + 1] = (ce, copp);
    }
    let opp = if e == L { R } else { L };
    let mut cursor = 0usize;
    let mut last_dir = e;
    for open in 0..n {
        let close = pair_close[open] as usize;
        if close == 0 {
            continue;
        }
        let has_e = pref[close].0 > pref[open + 1].0;
        let has_opp = pref[close].1 > pref[open + 1].1;
        let to = if has_e {
            Some(e)
        } else if has_opp {
            while cursor < open {
                if let Some(d) = dir(t[cursor]) {
                    last_dir = d;
                }
                cursor += 1;
            }
            Some(if last_dir == opp { opp } else { e })
        } else {
            None
        };
        if let Some(d) = to {
            t[open] = d;
            t[close] = d;
            for k in [open, close] {
                let mut j = k + 1;
                while j < n && orig[j] == NSM {
                    t[j] = d;
                    j += 1;
                }
            }
        }
    }
}

/// Strictly-O(N) neutral, implicit level, and whitespace reset passes (N1-N2, I1-I2, L1).
#[inline]
fn resolve_neutral_and_levels(
    t: &mut [Class],
    orig: &[Class],
    para: u8,
    e: Class,
    seen_mask: u16,
    out: &mut [u8],
) {
    const NEUTRAL_MASK: u16 =
        cls_bit(B) | cls_bit(S) | cls_bit(WS) | cls_bit(ON) | cls_bit(BN);
    const LEVEL_LTR: [u8; 14] = [0, 1, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
    const LEVEL_RTL: [u8; 14] = [2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1];

    let n = t.len();

    // N1/N2: neutrals between two strong types of one direction take it, else the paragraph's.
    let is_neutral = |c: Class| ((NEUTRAL_MASK >> (c as u8)) & 1) != 0;
    let mut i = 0usize;
    while i < n {
        if !is_neutral(t[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_neutral(t[i]) {
            i += 1;
        }
        let before = if start == 0 { e } else { dir(t[start - 1]).unwrap_or(e) };
        let after = if i < n { dir(t[i]).unwrap_or(e) } else { e };
        let to = if before == after { before } else { e };
        t[start..i].fill(to);
    }

    // I1/I2: branchless 14-byte LUT (auto-vectorizable).
    let lut = if para == 0 { &LEVEL_LTR } else { &LEVEL_RTL };
    for (o, &cls) in out[..n].iter_mut().zip(&t[..n]) {
        *o = lut[cls as usize];
    }

    // L1: segment separators, and whitespace before them or at the line's end, take
    // the paragraph level (by original type).
    if (seen_mask & (cls_bit(S) | cls_bit(B))) == 0 {
        for i in (0..n).rev() {
            if matches!(orig[i], WS | BN) {
                out[i] = para;
            } else {
                break;
            }
        }
    } else {
        let mut trailing = true;
        for i in (0..n).rev() {
            match orig[i] {
                S | B => {
                    out[i] = para;
                    trailing = true;
                }
                WS | BN if trailing => out[i] = para,
                _ => trailing = false,
            }
        }
    }
}

/// The embedding level of each character of `line` (odd: right to left) into
/// `out`; returns how many, or `None` if the line is longer than `out`.
pub fn levels_into(line: &str, out: &mut [u8]) -> Option<usize> {
    let limit = MAX.min(out.len());
    let bytes = line.as_bytes();
    // Every UTF-8 scalar is at most 4 bytes, so > limit*4 bytes guarantees > limit chars.
    if bytes.len() > limit * 4 {
        return None;
    }
    let ascii_prefix = first_non_ascii(bytes);
    // Pure-ASCII fast path: compile-time proven to contain no R, AL, AN, or NSM, so
    // para = 0, W7 converts every EN to L, and every character resolves to level 0.
    if ascii_prefix == bytes.len() {
        if bytes.len() > limit {
            return None;
        }
        out[..bytes.len()].fill(0);
        return Some(bytes.len());
    }
    if ascii_prefix >= limit {
        return None;
    }

    let mut t = [ON; MAX];
    let mut orig = [ON; MAX];
    let mut pair_close = [0u16; MAX];
    let mut bd16 = Bd16Matcher::new();
    let mut para = 0u8;
    let mut seen_strong = false;
    let mut seen_mask = 0u16;
    let mut n = 0usize;

    // Fast ASCII prefix classification without UTF-8 decoding.
    for &b in &bytes[..ascii_prefix] {
        let cls = ASCII_CLASS[b as usize];
        t[n] = cls;
        orig[n] = cls;
        seen_mask |= cls_bit(cls);
        if !seen_strong && cls == L {
            seen_strong = true;
        }
        if cls == ON {
            bd16.step(n, b as char, &mut pair_close, MAX_PAIRS);
        }
        n += 1;
    }

    // Single-pass UTF-8 decode on remaining tail: classify, paragraph dir, BD16 brackets.
    for c in line[ascii_prefix..].chars() {
        if n == limit {
            return None;
        }
        let cls = class(c);
        t[n] = cls;
        orig[n] = cls;
        seen_mask |= cls_bit(cls);
        if !seen_strong && matches!(cls, L | R | AL) {
            seen_strong = true;
            if cls != L {
                para = 1;
            }
        }
        if cls == ON {
            bd16.step(n, c, &mut pair_close, MAX_PAIRS);
        }
        n += 1;
    }

    let e = if para == 1 { R } else { L };
    resolve_weak(&mut t[..n], e, seen_mask);
    if bd16.npairs > 0 {
        let mut pref = [(0u16, 0u16); MAX + 1];
        resolve_n0_brackets(&mut t[..n], &orig[..n], &pair_close[..n], &mut pref[..n + 1], e);
    }
    resolve_neutral_and_levels(&mut t[..n], &orig[..n], para, e, seen_mask, &mut out[..n]);
    Some(n)
}

/// For a line (no newline), the logical index of the character shown at each
/// visual position, left to right, into `order`; returns how many. `None` when the
/// line needs no reordering or is too long.
pub fn visual_order_into(line: &str, order: &mut [u16]) -> Option<usize> {
    if !needs_reorder(line) { return None; }
    let mut levels = [0u8; MAX];
    let cap = order.len().min(MAX);
    let n = levels_into(line, &mut levels[..cap])?;
    for (i, o) in order[..n].iter_mut().enumerate() { *o = i as u16; }
    // L2: from the highest level to the lowest odd one, reverse every run at or above it.
    let high = levels[..n].iter().copied().max().unwrap_or(0);
    let low_odd = levels[..n].iter().copied().filter(|l| l % 2 == 1).min().unwrap_or(high + 1);
    let mut level = high;
    while level >= low_odd && level > 0 {
        let mut i = 0;
        while i < n {
            if levels[order[i] as usize] >= level {
                let start = i;
                while i < n && levels[order[i] as usize] >= level { i += 1; }
                order[start..i].reverse();
            } else { i += 1; }
        }
        level -= 1;
    }
    Some(n)
}

/// The mirrored glyph a character takes when shown right to left.
pub fn mirror(c: char) -> char {
    match c {
        '(' => ')', ')' => '(', '[' => ']', ']' => '[', '{' => '}', '}' => '{', '<' => '>', '>' => '<',
        '«' => '»', '»' => '«', '‹' => '›', '›' => '‹', '≤' => '≥', '≥' => '≤',
        _ => c,
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    /// Exact reference implementation of original `class`.
    fn class_ref(c: char) -> Class {
        let i = RUNS.partition_point(|r| r.0 <= c as u32).saturating_sub(1);
        ALL[RUNS[i].1 as usize]
    }

    /// Exact reference implementation of original `needs_reorder`.
    fn needs_reorder_ref(text: &str) -> bool {
        text.chars().any(|c| matches!(class_ref(c), R | AL) || c == '\u{200F}')
    }

    /// Exact reference implementation of original `is_rtl`.
    fn is_rtl_ref(line: &str) -> bool {
        line.chars().map(class_ref).find(|c| matches!(c, L | R | AL)).is_some_and(|c| c != L)
    }

    /// Exact reference implementation of original `levels_into` (on arbitrary slice length).
    fn levels_ref_slice(line: &str, max_pairs: usize) -> Vec<u8> {
        let chars: Vec<char> = line.chars().collect();
        let n = chars.len();
        let mut t: Vec<Class> = chars.iter().map(|&c| class_ref(c)).collect();
        let orig = t.clone();
        let para: u8 = if is_rtl_ref(line) { 1 } else { 0 };
        let e = if para == 1 { R } else { L };
        let live = |i: usize, t: &[Class]| t[i] != BN;
        // W1
        let mut prev = e;
        for i in 0..n {
            if !live(i, &t) { continue; }
            if t[i] == NSM { t[i] = prev; }
            prev = t[i];
        }
        // W2 + W3
        let mut strong = e;
        for i in 0..n {
            match t[i] { L | R | AL => strong = t[i], EN if strong == AL => t[i] = AN, _ => {} }
        }
        for i in 0..n { if t[i] == AL { t[i] = R; } }
        // W4
        let neighbours = |i: usize, t: &[Class]| -> (Option<Class>, Option<Class>) {
            let p = (0..i).rev().find(|&j| live(j, t)).map(|j| t[j]);
            let q = (i + 1..n).find(|&j| live(j, t)).map(|j| t[j]);
            (p, q)
        };
        for i in 0..n {
            let (p, q) = neighbours(i, &t);
            match t[i] {
                ES if p == Some(EN) && q == Some(EN) => t[i] = EN,
                CS if p == Some(EN) && q == Some(EN) => t[i] = EN,
                CS if p == Some(AN) && q == Some(AN) => t[i] = AN,
                _ => {}
            }
        }
        // W5
        let mut i = 0;
        while i < n {
            if t[i] == ET || (t[i] == BN && i > 0 && t[i - 1] == ET) {
                let start = i;
                while i < n && (t[i] == ET || t[i] == BN) { i += 1; }
                let before = (0..start).rev().find(|&j| live(j, &t)).map(|j| t[j]) == Some(EN);
                let after = i < n && t[i] == EN;
                if before || after { for k in start..i { if t[k] == ET { t[k] = EN; } } }
            } else { i += 1; }
        }
        // W6 + W7
        for i in 0..n { if matches!(t[i], ES | ET | CS) { t[i] = ON; } }
        let mut strong = e;
        for i in 0..n { match t[i] { L | R => strong = t[i], EN if strong == L => t[i] = L, _ => {} } }
        // N0
        let opening = |c: char| matches!(c, '(' | '[' | '{');
        let closing_for = |c: char| match c { '(' => ')', '[' => ']', '{' => '}', _ => '\0' };
        let mut stack = [(0usize, '\0'); 63];
        let mut depth = 0;
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..n {
            if t[i] != ON { continue; }
            let c = chars[i];
            if opening(c) {
                if depth == stack.len() { break; }
                stack[depth] = (i, closing_for(c));
                depth += 1;
            } else if let Some(k) = (0..depth).rev().find(|&k| stack[k].1 == c) {
                if pairs.len() < max_pairs { pairs.push((stack[k].0, i)); }
                depth = k;
            }
        }
        pairs.sort_unstable();
        for &(open, close) in &pairs {
            let inside = (open + 1..close).filter_map(|j| dir(t[j]));
            let mut found = None;
            for d in inside { if d == e { found = Some(e); break; } found = Some(d); }
            let to = match found {
                Some(d) if d == e => Some(e),
                Some(d) => {
                    let before = (0..open).rev().find_map(|j| dir(t[j])).unwrap_or(e);
                    Some(if before == d { d } else { e })
                }
                None => None,
            };
            if let Some(d) = to {
                t[open] = d;
                t[close] = d;
                for k in [open, close] {
                    let mut j = k + 1;
                    while j < n && orig[j] == NSM { t[j] = d; j += 1; }
                }
            }
        }
        // N1/N2
        let neutral = |c: Class| matches!(c, B | S | WS | ON | BN);
        let mut i = 0;
        while i < n {
            if !neutral(t[i]) { i += 1; continue; }
            let start = i;
            while i < n && neutral(t[i]) { i += 1; }
            let before = if start == 0 { e } else { dir(t[start - 1]).unwrap_or(e) };
            let after = if i < n { dir(t[i]).unwrap_or(e) } else { e };
            let to = if before == after { before } else { e };
            for k in start..i { t[k] = to; }
        }
        // I1/I2
        let mut out = vec![0u8; n];
        for i in 0..n {
            out[i] = match (para, t[i]) {
                (0, R) => 1, (0, AN | EN) => 2, (0, _) => 0,
                (_, L | EN | AN) => 2, _ => 1,
            };
        }
        // L1
        let mut trailing = true;
        for i in (0..n).rev() {
            match orig[i] {
                S | B => { out[i] = para; trailing = true; }
                WS | BN if trailing => out[i] = para,
                _ => trailing = false,
            }
        }
        out
    }

    fn levels_ref(line: &str, out: &mut [u8]) -> Option<usize> {
        let n = line.chars().count();
        if n > MAX || n > out.len() {
            return None;
        }
        let v = levels_ref_slice(line, MAX_PAIRS);
        out[..n].copy_from_slice(&v);
        Some(n)
    }

    fn visual_order_ref(line: &str, order: &mut [u16]) -> Option<usize> {
        if !needs_reorder_ref(line) { return None; }
        let mut levels = [0u8; MAX];
        let n = levels_ref(line, &mut levels)?;
        if order.len() < n { return None; }
        for (i, o) in order[..n].iter_mut().enumerate() { *o = i as u16; }
        let high = levels[..n].iter().copied().max().unwrap_or(0);
        let low_odd = levels[..n].iter().copied().filter(|l| l % 2 == 1).min().unwrap_or(high + 1);
        let mut level = high;
        while level >= low_odd && level > 0 {
            let mut i = 0;
            while i < n {
                if levels[order[i] as usize] >= level {
                    let start = i;
                    while i < n && levels[order[i] as usize] >= level { i += 1; }
                    order[start..i].reverse();
                } else { i += 1; }
            }
            level -= 1;
        }
        Some(n)
    }

    /// Runs our O(N) core engine on arbitrary-length strings (up to 65,535 chars) for N=4096 parity & scaling tests.
    fn levels_core_arbitrary(line: &str, max_pairs: usize) -> Vec<u8> {
        let n = line.chars().count();
        if n == 0 {
            return Vec::new();
        }
        let mut t = vec![ON; n];
        let mut orig = vec![ON; n];
        let mut pair_close = vec![0u16; n];
        let mut bd16 = Bd16Matcher::new();
        let mut para = 0u8;
        let mut seen_strong = false;
        let mut seen_mask = 0u16;
        for (idx, c) in line.chars().enumerate() {
            let cls = class(c);
            t[idx] = cls;
            orig[idx] = cls;
            seen_mask |= cls_bit(cls);
            if !seen_strong && matches!(cls, L | R | AL) {
                seen_strong = true;
                if cls != L {
                    para = 1;
                }
            }
            if cls == ON {
                bd16.step(idx, c, &mut pair_close, max_pairs);
            }
        }
        let e = if para == 1 { R } else { L };
        let mut out = vec![0u8; n];
        resolve_weak(&mut t, e, seen_mask);
        if bd16.npairs > 0 {
            let mut pref = vec![(0u16, 0u16); n + 1];
            resolve_n0_brackets(&mut t, &orig, &pair_close, &mut pref, e);
        }
        resolve_neutral_and_levels(&mut t, &orig, para, e, seen_mask, &mut out);
        out
    }

    fn assert_full_parity(line: &str) {
        assert_eq!(needs_reorder(line), needs_reorder_ref(line), "needs_reorder mismatch: {line:?}");
        assert_eq!(is_rtl(line), is_rtl_ref(line), "is_rtl mismatch: {line:?}");
        let mut got_l = [0xAAu8; MAX];
        let mut want_l = [0xAAu8; MAX];
        let gn = levels_into(line, &mut got_l);
        let wn = levels_ref(line, &mut want_l);
        assert_eq!(gn, wn, "levels_into len mismatch: {line:?}");
        if let Some(n) = gn {
            assert_eq!(&got_l[..n], &want_l[..n], "levels_into values mismatch: {line:?}");
        }
        let mut got_o = [0xFFFFu16; MAX];
        let mut want_o = [0xFFFFu16; MAX];
        let go = visual_order_into(line, &mut got_o);
        let wo = visual_order_ref(line, &mut want_o);
        assert_eq!(go, wo, "visual_order_into len mismatch: {line:?}");
        if let Some(n) = go {
            assert_eq!(&got_o[..n], &want_o[..n], "visual_order_into values mismatch: {line:?}");
        }
    }

    #[test]
    fn exhaustive_all_unicode_scalars_class_needs_reorder_is_rtl() {
        let mut buf = [0u8; 4];
        let mut count = 0u32;
        for u in 0u32..=0x10_FFFF {
            let Some(c) = char::from_u32(u) else { continue };
            assert_eq!(class(c), class_ref(c), "class mismatch at U+{u:04X}");
            let s = c.encode_utf8(&mut buf);
            assert_eq!(needs_reorder(s), needs_reorder_ref(s), "needs_reorder mismatch at U+{u:04X}");
            assert_eq!(is_rtl(s), is_rtl_ref(s), "is_rtl mismatch at U+{u:04X}");
            count += 1;
        }
        assert_eq!(count, 1_112_064);
    }

    #[test]
    fn swar_boundary_lengths_and_positions() {
        // Test every byte length 0..=96 with RTL char at every position + pure ASCII.
        for len in 0..=96 {
            let pure: String = (0..len).map(|i| (b' ' + (i as u8 % 95)) as char).collect();
            assert_full_parity(&pure);
            // Insert non-ASCII non-RTL (2-byte Latin, 3-byte CJK, 4-byte emoji) at start/mid/end.
            for ch in ['é', 'Ω', 'Ж', '日', '—', '😀', '\u{2329}', '\u{3008}', '\u{232A}', '\u{3009}'] {
                let mut s = pure.clone();
                s.push(ch);
                s.push_str("abc123");
                assert_full_parity(&s);
            }
            // Insert RTL char at tail after ASCII prefix of every alignment 0..=96.
            for rtl in ['ש', 'ب', '\u{200F}', '\u{FB50}', '\u{1EE00}'] {
                let mut s = pure.clone();
                s.push(rtl);
                assert_full_parity(&s);
            }
        }
        // Pure ASCII exact boundaries: 255, 256, 257, 4096 bytes.
        for len in [0, 1, 7, 8, 9, 31, 32, 33, 64, 255, 256, 257, 4096] {
            let s: String = "a".repeat(len);
            assert_full_parity(&s);
        }
    }

    #[test]
    fn parity_mixed_rtl_numbers_isolates_and_brackets() {
        let cases = [
            "",
            "plain English (1)",
            "123",
            "٠١٢",
            "abc שלום def",
            "שלום world",
            "שלום 123 עולם",
            "ספר SexOS חדש",
            "hello, שלום!",
            "שלום, hello!",
            "مرحبا بالعالم",
            "العربية 2024 نص",
            "قیمت ۱۲۳ تومان",
            "price: 12.50 שקל",
            "שקל 12.50",
            "a (b) ג (ד) e",
            "גרסה 1.2.3 של SexOS",
            "תאריך 13/11/2026",
            "email: a@b.c בדיקה",
            "  שלום  ",
            "x - y = 5% מ",
            "ש 5% ב",
            "ملف test.txt جديد",
            "١٢٣ عربي",
            "Hebrew: עברית, Arabic: عربي.",
            "עברית\tטאב",
            "a\u{200F}b",
            "1 + 2 = ש",
            // Dynamic N0 `before` dependency cases (earlier pair mutates closing bracket before later pair)
            "a (a א) (א)",
            "a (א a) (א)",
            "א (א a) (a)",
            "א (a א) (a)",
            "a ((א))",
            "a ((\u{0301}א))",
            "a (\u{0301}(א))",
            "a (א)\u{0301}(א)",
            "א (a)\u{05B0}(a)",
            "a [א (b] א)",
            "א { [ (a) ] } b",
            "a () (א) () [ב] {}",
            // Canonical-equivalent angle brackets U+2329/U+3008 & U+232A/U+3009
            "a \u{2329}א\u{232A} b",
            "a \u{3008}א\u{3009} b",
            "a \u{2329}א\u{3009} b",
            "א \u{3008}a\u{232A} ב",
            "א (\u{2329}a\u{3009}) [b] \u{3008}ג\u{232A}",
            // Explicit isolates & embeddings (mapped to BN)
            "a \u{2067}שלום\u{2069} b",
            "\u{202B}שלום \u{202A}abc\u{202C} 123\u{202C}",
            "\u{2068}1\u{2066}.\u{2069}2\u{2069} א",
            "عربي \u{200B}\u{00AD} 1\u{200B}.\u{200B}2 + \u{200B}3%\u{200B}4",
            // W4 / W5 with BN runs between EN/AN/ES/CS/ET
            "א 1\u{200B}+\u{200B}2 1\u{200B},\u{200B}2 ١\u{200B},\u{200B}٢",
            "א #\u{200B}$\u{200B}%\u{200B}1 2\u{200B}%\u{200B}$",
            "א 1\u{200B}++\u{200B}2 1\u{200B},,\u{200B}2 ١\u{200B}.\u{200B}2",
        ];
        for s in cases {
            assert_full_parity(s);
        }
        // Small output buffer truncation parity.
        let mut small_g = [0u8; 4];
        let mut small_w = [0u8; 4];
        assert_eq!(levels_into("שלום world", &mut small_g), levels_ref("שלום world", &mut small_w));
        assert_eq!(levels_into("abcd", &mut small_g), levels_ref("abcd", &mut small_w));
        assert_eq!(levels_into("abcde", &mut small_g), levels_ref("abcde", &mut small_w));
        let mut empty = [];
        assert_eq!(levels_into("", &mut empty), levels_ref("", &mut empty));
        assert_eq!(levels_into("a", &mut empty), levels_ref("a", &mut empty));
    }

    #[test]
    fn parity_adversarial_nested_brackets_63_plus_and_mismatched() {
        // Exactly 63 deep (within BD16 limit)
        let mut d63 = String::from("a ");
        for i in 0..63 { d63.push(['(', '[', '{'][i % 3]); }
        d63.push_str("א 1");
        for i in (0..63).rev() { d63.push([')', ']', '}'][i % 3]); }
        assert!(d63.chars().count() <= MAX);
        assert_full_parity(&d63);

        // 64 deep (hits BD16 63-deep stack cap -> stops pairing)
        let mut d64 = String::from("a (א) ");
        for _ in 0..64 { d64.push('('); }
        d64.push('ב');
        for _ in 0..64 { d64.push(')'); }
        assert!(d64.chars().count() <= MAX);
        assert_full_parity(&d64);

        // 70 flat pairs (exceeds MAX_PAIRS=64 -> verifies exact parity with original cap)
        let mut flat70 = String::from("a ש ");
        for _ in 0..70 { flat70.push_str("(ש)"); }
        assert!(flat70.chars().count() <= MAX);
        assert_full_parity(&flat70);

        // Mismatched / crossing / stray closing brackets
        let mut mismatch = String::from("א ");
        for i in 0..60 { mismatch.push(['(', '[', '{'][i % 3]); }
        mismatch.push_str("a ) ] } ) ] } ב ( [ ) { ] }");
        assert!(mismatch.chars().count() <= MAX);
        assert_full_parity(&mismatch);
    }

    #[test]
    fn parity_adversarial_bn_runs_256_and_4096() {
        // 256-char BN run through public `levels_into` & `visual_order_into`
        let mut bn256 = String::from("א 1");
        for _ in 0..124 { bn256.push('\u{200B}'); }
        bn256.push('.');
        for _ in 0..124 { bn256.push('\u{00AD}'); }
        bn256.push_str("2 ב");
        assert!(bn256.chars().count() <= MAX);
        assert_full_parity(&bn256);

        // 4,096-char BN runs between EN/ES/CS/AN/ET:
        // 1) Public `levels_into` returns None cleanly (length > MAX)
        let mut bn4096 = String::from("عربي 1");
        for _ in 0..1020 { bn4096.push('\u{200B}'); }
        bn4096.push('+');
        for _ in 0..1020 { bn4096.push('\u{00AD}'); }
        bn4096.push_str("2 ١");
        for _ in 0..1020 { bn4096.push('\u{2066}'); }
        bn4096.push(',');
        for _ in 0..1020 { bn4096.push('\x01'); }
        bn4096.push_str("٢ $");
        let mut out = [0u8; MAX];
        assert_eq!(levels_into(&bn4096, &mut out), None);
        assert!(needs_reorder(&bn4096));

        // 2) Core O(N) engine matches O(N^2) reference bit-for-bit on N > 4096!
        assert_eq!(
            levels_core_arbitrary(&bn4096, 2048),
            levels_ref_slice(&bn4096, 2048),
            "4096-char BN run parity mismatch"
        );

        // 3) Core O(N) engine on N > 2000 deeply nested + flat brackets + NSMs!
        let mut br2000 = String::from("a ש ");
        for block in 0..17 {
            for k in 0..60 { br2000.push(['(', '[', '{'][(block + k) % 3]); }
            br2000.push_str(if block % 2 == 0 { "א\u{05B0}1.2" } else { "a\u{0301}ب" });
            for k in (0..60).rev() { br2000.push([')', ']', '}'][(block + k) % 3]); }
            br2000.push('\u{0301}');
        }
        assert!(br2000.chars().count() > 2000);
        assert_eq!(
            levels_core_arbitrary(&br2000, 2048),
            levels_ref_slice(&br2000, 2048),
            "2000-char nested bracket parity mismatch"
        );
    }

    #[test]
    fn parity_deterministic_fuzz_2000_cases() {
        // Deterministic xorshift64 differential fuzzing against original reference across
        // 2,000 random strings mixing ASCII, Hebrew, Arabic, digits, separators, BN, NSM,
        // brackets (including canonical angle brackets), and isolates.
        const ALPHABET: &[char] = &[
            'a', 'Z', ' ', '\t', '0', '9', '+', '-', ',', '.', '$', '%', '(', ')', '[', ']', '{', '}',
            'א', 'ש', 'ب', 'س', '١', '٢', '\u{0301}', '\u{05B0}', '\u{200B}', '\u{00AD}', '\u{200F}',
            '\u{2066}', '\u{2067}', '\u{2069}', '\u{2329}', '\u{3008}', '\u{232A}', '\u{3009}', '日',
        ];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };
        for case in 0..2000 {
            let len = if case < 200 { case } else { next() % (MAX + 16) };
            let mut s = String::with_capacity(len * 2);
            for _ in 0..len {
                s.push(ALPHABET[next() % ALPHABET.len()]);
            }
            assert_full_parity(&s);
        }
    }
}
