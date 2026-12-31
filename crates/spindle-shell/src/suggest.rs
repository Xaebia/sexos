// SPDX-License-Identifier: GPL-3.0-only
//! "Did you mean" by edit distance.

use alloc::vec::Vec;

#[inline]
fn strip_common_bytes<'a>(mut a: &'a [u8], mut b: &'a [u8]) -> (&'a [u8], &'a [u8]) {
    let mut p = 0;
    let lim = a.len().min(b.len());
    while p < lim && a[p] == b[p] {
        p += 1;
    }
    a = &a[p..];
    b = &b[p..];
    while !a.is_empty() && !b.is_empty() && a[a.len() - 1] == b[b.len() - 1] {
        a = &a[..a.len() - 1];
        b = &b[..b.len() - 1];
    }
    (a, b)
}

#[inline]
fn strip_common_chars<'a>(mut a: &'a [char], mut b: &'a [char]) -> (&'a [char], &'a [char]) {
    let mut p = 0;
    let lim = a.len().min(b.len());
    while p < lim && a[p] == b[p] {
        p += 1;
    }
    a = &a[p..];
    b = &b[p..];
    while !a.is_empty() && !b.is_empty() && a[a.len() - 1] == b[b.len() - 1] {
        a = &a[..a.len() - 1];
        b = &b[..b.len() - 1];
    }
    (a, b)
}

/// Myers (1999) bit-parallel Levenshtein distance for ASCII pattern `1 <= m <= 64`.
#[inline]
fn myers_u64(peq: &[u64; 128], m: usize, b: &[u8]) -> usize {
    let hi = 1u64 << (m - 1);
    let mut pv = !0u64;
    let mut mv = 0u64;
    let mut score = m;
    for &c in b {
        let eq = peq[c as usize];
        let xv = eq | mv;
        let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
        let mut ph = mv | !(xh | pv);
        let mut mh = pv & xh;
        score = score + usize::from((ph & hi) != 0) - usize::from((mh & hi) != 0);
        ph = (ph << 1) | 1;
        mh <<= 1;
        pv = mh | !(xv | ph);
        mv = ph & xv;
    }
    score
}

/// Myers (1999) bit-parallel Levenshtein distance for ASCII pattern `65 <= m <= 128`.
#[inline]
fn myers_u128(peq: &[u128; 128], m: usize, b: &[u8]) -> usize {
    let hi = 1u128 << (m - 1);
    let mut pv = !0u128;
    let mut mv = 0u128;
    let mut score = m;
    for &c in b {
        let eq = peq[c as usize];
        let xv = eq | mv;
        let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
        let mut ph = mv | !(xh | pv);
        let mut mh = pv & xh;
        score = score + usize::from((ph & hi) != 0) - usize::from((mh & hi) != 0);
        ph = (ph << 1) | 1;
        mh <<= 1;
        pv = mh | !(xv | ph);
        mv = ph & xv;
    }
    score
}

/// Exact zero-alloc stack DP for short ASCII strings (avoids zeroing a 1 KiB `peq` table).
#[inline]
fn dp_ascii_stack(a: &[u8], b: &[u8]) -> usize {
    if b.len() < 255 {
        let mut row = [0u8; 33];
        for (j, slot) in row.iter_mut().take(a.len() + 1).enumerate() {
            *slot = j as u8;
        }
        for (i, &cb) in b.iter().enumerate() {
            let mut diag = row[0];
            row[0] = (i + 1) as u8;
            for (j, &ca) in a.iter().enumerate() {
                let up = row[j + 1];
                let left = row[j];
                let sub = diag + u8::from(ca != cb);
                let best = sub.min(up + 1).min(left + 1);
                diag = up;
                row[j + 1] = best;
            }
        }
        return row[a.len()] as usize;
    }
    let mut row = [0usize; 33];
    for (j, slot) in row.iter_mut().take(a.len() + 1).enumerate() {
        *slot = j;
    }
    for (i, &cb) in b.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, &ca) in a.iter().enumerate() {
            let up = row[j + 1];
            let left = row[j];
            let sub = diag + usize::from(ca != cb);
            let best = sub.min(up + 1).min(left + 1);
            diag = up;
            row[j + 1] = best;
        }
    }
    row[a.len()]
}

#[inline]
fn dp_chars_bounded(
    a: &[char],
    b: &[char],
    limit: Option<usize>,
    prev: &mut Vec<usize>,
    cur: &mut Vec<usize>,
) -> Option<usize> {
    let (a, b) = strip_common_chars(a, b);
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let m = a.len();
    let n = b.len();
    if let Some(lim) = limit {
        if n - m > lim {
            return None;
        }
    }
    if m == 0 {
        return Some(n);
    }
    prev.clear();
    prev.extend(0..=m);
    cur.resize(m + 1, 0);
    for (i, &cb) in b.iter().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, &ca) in a.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let v = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            cur[j + 1] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if let Some(lim) = limit {
            if row_min > lim {
                return None;
            }
        }
        core::mem::swap(prev, cur);
    }
    let d = prev[m];
    match limit {
        Some(lim) if d > lim => None,
        _ => Some(d),
    }
}

/// Levenshtein distance over characters.
pub fn distance(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.is_ascii() && bb.is_ascii() {
        let (a, b) = strip_common_bytes(ab, bb);
        let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        let m = a.len();
        if m == 0 {
            return b.len();
        }
        if m <= 32 {
            return dp_ascii_stack(a, b);
        }
        if m <= 64 {
            let mut peq = [0u64; 128];
            for (i, &c) in a.iter().enumerate() {
                peq[c as usize] |= 1u64 << i;
            }
            return myers_u64(&peq, m, b);
        }
        if m <= 128 {
            let mut peq = [0u128; 128];
            for (i, &c) in a.iter().enumerate() {
                peq[c as usize] |= 1u128 << i;
            }
            return myers_u128(&peq, m, b);
        }
        let mut prev: Vec<usize> = (0..=m).collect();
        let mut cur = alloc::vec![0; m + 1];
        for (i, &cb) in b.iter().enumerate() {
            cur[0] = i + 1;
            for (j, &ca) in a.iter().enumerate() {
                let cost = usize::from(ca != cb);
                cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            }
            core::mem::swap(&mut prev, &mut cur);
        }
        return prev[m];
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut prev = Vec::new();
    let mut cur = Vec::new();
    dp_chars_bounded(&ac, &bc, None, &mut prev, &mut cur).unwrap_or(0)
}

#[derive(Default)]
struct Scratch {
    word_chars: Vec<char>,
    cand_chars: Vec<char>,
    prev: Vec<usize>,
    cur: Vec<usize>,
    word_ready: bool,
}

impl Scratch {
    #[inline]
    fn ensure_word(&mut self, word: &str) {
        if !self.word_ready {
            self.word_chars.clear();
            self.word_chars.extend(word.chars());
            self.word_ready = true;
        }
    }
}

fn closest_ascii_myers<'a>(
    word: &str,
    candidates: impl Iterator<Item = &'a str>,
    limit: usize,
) -> Option<&'a str> {
    let wb = word.as_bytes();
    let word_len = wb.len();
    let mut peq64 = [0u64; 128];
    for (i, &c) in wb.iter().enumerate() {
        peq64[c as usize] |= 1u64 << i;
    }
    let mut best: Option<(usize, &'a str)> = None;
    let mut cutoff = limit;
    let mut scratch = Scratch::default();

    for c in candidates {
        let cb = c.as_bytes();
        let d = if cb.is_ascii() {
            if cb.len().abs_diff(word_len) > cutoff {
                continue;
            }
            let d = myers_u64(&peq64, word_len, cb);
            if d > cutoff {
                continue;
            }
            d
        } else {
            if cb.len() + cutoff < word_len || cb.len().div_ceil(4) > word_len + cutoff {
                continue;
            }
            scratch.ensure_word(word);
            scratch.cand_chars.clear();
            scratch.cand_chars.extend(c.chars());
            if scratch.cand_chars.len().abs_diff(word_len) > cutoff {
                continue;
            }
            let Some(d) = dp_chars_bounded(
                &scratch.word_chars,
                &scratch.cand_chars,
                Some(cutoff),
                &mut scratch.prev,
                &mut scratch.cur,
            ) else {
                continue;
            };
            d
        };
        if d == 0 {
            return Some(c);
        }
        // Strict `<` matches `Iterator::min_by_key`: earliest candidate wins ties.
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
            cutoff = d - 1;
        }
    }
    best.map(|(_, c)| c)
}

/// The candidate closest to `word`, if it is close enough to be a likely typo.
pub fn closest<'a>(word: &str, candidates: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let wb = word.as_bytes();
    let word_ascii = wb.is_ascii();
    let word_len = if word_ascii { wb.len() } else { word.chars().count() };
    let limit = (word_len / 3).max(1);
    if word_ascii && (1..=64).contains(&word_len) {
        return closest_ascii_myers(word, candidates, limit);
    }

    let mut best: Option<(usize, &'a str)> = None;
    let mut cutoff = limit;
    let mut scratch = Scratch::default();

    for c in candidates {
        let cb = c.as_bytes();
        // Each UTF-8 scalar spans 1..=4 bytes; prune impossible lengths before decoding.
        if cb.len() + cutoff < word_len || cb.len().div_ceil(4) > word_len + cutoff {
            continue;
        }
        scratch.ensure_word(word);
        scratch.cand_chars.clear();
        scratch.cand_chars.extend(c.chars());
        if scratch.cand_chars.len().abs_diff(word_len) > cutoff {
            continue;
        }
        let Some(d) = dp_chars_bounded(
            &scratch.word_chars,
            &scratch.cand_chars,
            Some(cutoff),
            &mut scratch.prev,
            &mut scratch.cur,
        ) else {
            continue;
        };
        if d == 0 {
            return Some(c);
        }
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
            cutoff = d - 1;
        }
    }
    best.map(|(_, c)| c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;

    fn ref_distance(a: &str, b: &str) -> usize {
        let b: Vec<char> = b.chars().collect();
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut cur = vec![0; b.len() + 1];
        for (i, ca) in a.chars().enumerate() {
            cur[0] = i + 1;
            for (j, cb) in b.iter().enumerate() {
                let cost = usize::from(ca != *cb);
                cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
            }
            core::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }

    fn ref_closest<'a>(word: &str, candidates: impl Iterator<Item = &'a str>) -> Option<&'a str> {
        let limit = (word.chars().count() / 3).max(1);
        candidates
            .map(|c| (ref_distance(word, c), c))
            .filter(|(d, _)| *d <= limit)
            .min_by_key(|(d, _)| *d)
            .map(|(_, c)| c)
    }

    #[test]
    fn exact_distance_and_closest_parity() {
        let samples = [
            "",
            "a",
            "ab",
            "kitten",
            "sitting",
            "saturday",
            "sunday",
            "sort-by",
            "sort-vy",
            "café",
            "cafe",
            "straße",
            "strasse",
            "i\u{307}stanbul",
            "istanbul",
            "日本語",
            "日本",
            "变量名",
            "αβγδ",
            "emoji😀",
            "emoji😎",
        ];
        for &a in &samples {
            for &b in &samples {
                assert_eq!(distance(a, b), ref_distance(a, b), "pair ({a:?}, {b:?})");
            }
            assert_eq!(
                closest(a, samples.iter().copied()),
                ref_closest(a, samples.iter().copied()),
                "closest({a:?})"
            );
        }
        // Tie-breaking: earliest candidate at minimum distance wins.
        assert_eq!(closest("cat", ["bat", "hat", "rat"].into_iter()), Some("bat"));
        assert_eq!(closest("", ["ab", "x", ""].into_iter()), Some(""));
        assert_eq!(closest("", ["ab", "z", "y"].into_iter()), Some("z"));
    }

    #[test]
    fn myers_boundaries_and_long_strings() {
        // Exercise stack (<=32), u64 Myers (33..=64), u128 Myers (65..=128), and fallback (>128).
        for len in [1usize, 16, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 160] {
            let mut a = String::with_capacity(len);
            let mut b = String::with_capacity(len + 2);
            for i in 0..len {
                a.push((b'a' + (i % 26) as u8) as char);
                let ch = if i % 11 == 0 {
                    (b'a' + ((i + 3) % 26) as u8) as char
                } else {
                    (b'a' + (i % 26) as u8) as char
                };
                if i % 17 != 5 {
                    b.push(ch);
                }
                if i % 23 == 7 {
                    b.push('Z');
                }
            }
            assert_eq!(distance(&a, &b), ref_distance(&a, &b), "len={len}");
            assert_eq!(distance(&b, &a), ref_distance(&b, &a), "rev len={len}");
        }
    }

    #[test]
    fn fuzz_ascii_and_unicode() {
        let alphabet: [char; 10] = ['a', 'b', 'c', 'd', 'é', 'ß', '中', '😀', '-', '1'];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        let mut pool = Vec::new();
        for _ in 0..120 {
            let ascii_only = (next() & 1) == 0;
            let n = (next() % 18) as usize;
            let mut s = String::new();
            for _ in 0..n {
                let idx = if ascii_only { (next() % 4) as usize } else { (next() % 10) as usize };
                s.push(alphabet[idx]);
            }
            pool.push(s);
        }
        let refs: Vec<&str> = pool.iter().map(String::as_str).collect();
        for (i, a) in refs.iter().enumerate() {
            assert_eq!(
                closest(a, refs[..i].iter().copied()),
                ref_closest(a, refs[..i].iter().copied())
            );
            for b in refs.iter().take(20) {
                assert_eq!(distance(a, b), ref_distance(a, b));
            }
        }
    }
}
