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

/// Internal scratch-buffer entry point exercising the strictly-O(N) UAX #9 core
/// passes on arbitrary slice lengths without heap allocation.
#[doc(hidden)]
pub fn resolve_levels_with_scratch(
    line: &str,
    t: &mut [Class],
    orig: &mut [Class],
    pair_close: &mut [u16],
    pref: &mut [(u16, u16)],
    max_pairs: usize,
    out: &mut [u8],
) -> Option<usize> {
    if line.is_empty() {
        return Some(0);
    }
    let limit = t
        .len()
        .min(orig.len())
        .min(pair_close.len())
        .min(out.len())
        .min(u16::MAX as usize);
    if pref.len() < limit + 1 {
        return None;
    }
    pair_close[..limit].fill(0);
    let mut bd16 = Bd16Matcher::new();
    let mut para = 0u8;
    let mut seen_strong = false;
    let mut seen_mask = 0u16;
    let mut n = 0usize;
    for c in line.chars() {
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
            bd16.step(n, c, pair_close, max_pairs);
        }
        n += 1;
    }
    let e = if para == 1 { R } else { L };
    resolve_weak(&mut t[..n], e, seen_mask);
    if bd16.npairs > 0 {
        resolve_n0_brackets(&mut t[..n], &orig[..n], &pair_close[..n], &mut pref[..n + 1], e);
    }
    resolve_neutral_and_levels(&mut t[..n], &orig[..n], para, e, seen_mask, &mut out[..n]);
    Some(n)
}
