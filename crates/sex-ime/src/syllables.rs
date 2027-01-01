// SPDX-License-Identifier: GPL-3.0-only
//! Splitting a run of Pinyin letters into syllables: `nihao` is `ni` `hao`,
//! `xian` is one syllable, `xi'an` would be typed `xi` then a choice.

/// Every Mandarin syllable is at most six letters (`zhuang`, `shuang`).
const LONGEST: usize = 6;

#[inline]
pub fn is_syllable(s: &str) -> bool {
    crate::dict::is_syllable_bytes(s.as_bytes())
}

/// Ends of the syllables of `letters` into `ends` (fewest syllables, preferring a
/// longer first syllable); returns how many. A trailing part that is no syllable
/// yet (still being typed) counts as one.
pub fn split(letters: &str, ends: &mut [usize]) -> usize {
    let n = letters.len();
    if n == 0 || n > crate::PREEDIT_MAX || ends.is_empty() {
        return 0;
    }
    let bytes = letters.as_bytes();
    // best[i]: fewest syllables covering letters[i..]; next[i]: end of the first.
    let mut best = [u8::MAX; crate::PREEDIT_MAX + 1];
    let mut next = [0u8; crate::PREEDIT_MAX + 1];
    best[n] = 0;
    let mut alpha_run = 0usize;
    for i in (0..n).rev() {
        if !bytes[i].is_ascii_lowercase() {
            alpha_run = 0;
            continue;
        }
        alpha_run += 1;
        let max_len = LONGEST.min(alpha_run);
        let mut best_i = u8::MAX;
        let mut next_i = 0u8;
        for len in (1..=max_len).rev() {
            let j = i + len;
            let cand = best[j];
            if cand < best_i.saturating_sub(1) && crate::dict::is_syllable_bytes(&bytes[i..j]) {
                best_i = cand + 1;
                next_i = j as u8;
                if best_i == 1 {
                    break;
                }
            }
        }
        best[i] = best_i;
        next[i] = next_i;
    }
    let mut count = 0;
    let mut i = 0;
    while i < n && count < ends.len() {
        if best[i] == u8::MAX {
            // The rest is not (yet) syllables: one unfinished part.
            ends[count] = n;
            count += 1;
            break;
        }
        let nxt = next[i] as usize;
        ends[count] = nxt;
        count += 1;
        i = nxt;
    }
    count
}
