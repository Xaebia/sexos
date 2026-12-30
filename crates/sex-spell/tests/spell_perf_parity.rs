// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive parity suite (Unicode, smart apostrophes, hyphenation, casing, code skipping,
//! deterministic suggestion ordering, all 301 autocorrect pairs, prefix prediction, OSA distance)
//! plus same-process BEFORE (`origin/master` #1808) -> AFTER (Wave 9) `--release` `black_box` benchmarks.

use core::hint::black_box;
use sex_spell::{
    active_word_prefix_at, banded_osa, damerau_levenshtein, word_span_at, SpellEngine, TextMode,
    WordBuf, WordSpan,
};
use std::time::Instant;

#[allow(dead_code)]
#[path = "../src/lexicon.rs"]
mod lexicon;

// ============================================================================
// Verbatim `origin/master` (#1808) Baseline Implementation for Same-Process Parity & Bench
// ============================================================================

mod baseline {
    use super::lexicon;
    use sex_spell::{banded_osa, RingWordSet, TextMode, WordBuf, WordSpan, MAX_WORD_BYTES};

    #[derive(Clone, Debug, Default)]
    pub struct BaselineEngine {
        pub learned: RingWordSet<64>,
        pub ignored: RingWordSet<64>,
    }

    impl BaselineEngine {
        pub fn new() -> Self {
            Self { learned: RingWordSet::new(), ignored: RingWordSet::new() }
        }

        pub fn learn_word(&mut self, word: &str) {
            self.learned.insert(strip_edge_punct(word));
        }

        pub fn ignore_word(&mut self, word: &str) {
            self.ignored.insert(strip_edge_punct(word));
        }

        pub fn is_learned_or_ignored(&self, word: &str) -> bool {
            let trimmed = strip_edge_punct(word);
            self.learned.contains(trimmed) || self.ignored.contains(trimmed)
        }

        pub fn check_word(&self, raw: &str) -> bool {
            let trimmed = strip_edge_punct(raw);
            if trimmed.is_empty() || should_skip_token(trimmed) {
                return true;
            }
            let Some(lower) = normalize_ascii_lower(trimmed) else {
                return true;
            };
            if lower.len() < 2 {
                return true;
            }
            if self.learned.contains(lower.as_str()) || self.ignored.contains(lower.as_str()) {
                return true;
            }
            if lookup_autocorrect(lower.as_str()).is_some() {
                return false;
            }
            if is_all_caps_acronym(trimmed) {
                return true;
            }
            self.check_normalized(lower.as_str())
        }

        pub fn suggest(&self, raw: &str, out: &mut [WordBuf; 3]) -> usize {
            *out = [WordBuf::new(); 3];
            let trimmed = strip_edge_punct(raw);
            if trimmed.is_empty() || trimmed.len() >= 30 {
                return 0;
            }
            let Some(lower_buf) = normalize_ascii_lower(trimmed) else { return 0 };
            let lower = lower_buf.as_str();
            let q = lower.as_bytes();
            let q_mask = char_mask(q);
            let q_max_phonetic = max_phonetic_bonus(q);

            let mut top3 = Top3::new();

            if let Some(auto) = lookup_autocorrect(lower) {
                top3.push(trimmed, auto, 90_000, 0);
            }
            for (i, lw) in self.learned.iter().enumerate() {
                if let Some(score) =
                    score_candidate_fast(q, q_mask, lw.as_bytes(), 230, true, 2, q_max_phonetic)
                {
                    top3.push(trimmed, lw, score, 1 + i as u32);
                }
            }

            let lex_cap_d2 = 10_000 + 255 * 25 + q_max_phonetic + 350 + 120;
            let lex_cap_d1 = 20_000 + 255 * 25 + q_max_phonetic + 350 + 120;
            let lex_cap_d0 = 30_000 + 255 * 25 + q_max_phonetic + 350 + 120;

            let idx = baseline_suggest_index();
            let q_len = q.len();
            let entries = lexicon::LEXICON_ENTRIES;
            let base_rem = u32::from((q_mask & (1u32 << 27)) != 0);

            let mut q_cnt = [0u8; 27];
            for &b in q {
                let ch = match b {
                    b'a'..=b'z' => (b - b'a') as usize,
                    b'\'' => 26,
                    _ => continue,
                };
                let r = CHAR_TO_FREQ_RANK[ch] as usize;
                if q_cnt[r] < 2 {
                    q_cnt[r] += 1;
                }
            }

            let mut present = [0u8; 54];
            let mut present_len = 0usize;
            for r in (0..27usize).rev() {
                if q_cnt[r] >= 2 {
                    present[present_len] = (27 + r) as u8;
                    present_len += 1;
                }
            }
            for r in (0..27usize).rev() {
                if q_cnt[r] >= 1 {
                    present[present_len] = r as u8;
                    present_len += 1;
                }
            }
            let mut absent = [0u8; 54];
            let mut absent_len = 0usize;
            for r in 0..27usize {
                if q_cnt[r] == 0 {
                    absent[absent_len] = r as u8;
                    absent_len += 1;
                }
            }
            for r in 0..27usize {
                if q_cnt[r] <= 1 {
                    absent[absent_len] = (27 + r) as u8;
                    absent_len += 1;
                }
            }
            let present = &present[..present_len];
            let absent = &absent[..absent_len];

            const DELTA_ORDER: [isize; 5] = [0, -1, 1, -2, 2];
            for &delta in &DELTA_ORDER {
                let cand_len_i = q_len as isize + delta;
                if cand_len_i < 1 || cand_len_i > MAX_INDEX_LEN as isize {
                    continue;
                }
                let cand_len = cand_len_i as usize;

                let bucket_max_dist = current_max_dist(&top3, lex_cap_d2, lex_cap_d1, lex_cap_d0);
                if delta.unsigned_abs() > bucket_max_dist {
                    continue;
                }
                if bucket_max_dist == 0 {
                    if delta == 0 {
                        if let Ok(orig_idx) = lexicon::LEXICON_ENTRIES
                            .binary_search_by(|&e| entry_word_tier(e).0.cmp(lower))
                        {
                            let (cand, tier) = entry_word_tier(entries[orig_idx]);
                            let base_score = 30_000 + (tier as i32) * 25 + 350 + 120;
                            let order = 1_000 + orig_idx as u32;
                            if top3.count < 3
                                || is_better_rank(
                                    base_score + q_max_phonetic,
                                    order,
                                    top3.scores[2],
                                    top3.orders[2],
                                )
                            {
                                let score = base_score
                                    + if q_max_phonetic > 0 {
                                        phonetic_similarity_bonus(q, cand.as_bytes())
                                    } else {
                                        0
                                    };
                                top3.push(trimmed, cand, score, order);
                            }
                        }
                    }
                    continue;
                }

                let b_start = idx.len_block_offsets[cand_len] as usize;
                let b_end = idx.len_block_offsets[cand_len + 1] as usize;
                if b_start == b_end {
                    continue;
                }
                let e_start = idx.len_entry_offsets[cand_len] as usize;
                let e_end = idx.len_entry_offsets[cand_len + 1] as usize;
                let bucket_entries = &idx.entries[e_start..e_end];

                let mut max_dist = bucket_max_dist;
                let mut bounds = tight_mask_bounds(delta, max_dist);

                for blk in b_start..b_end {
                    let (max_rem, max_add) = bounds;
                    if base_rem > max_rem {
                        break;
                    }
                    let eff_max_rem = max_rem - base_rem;
                    let rel = blk - b_start;
                    let base = rel * 64;
                    let rem_in_bucket = bucket_entries.len() - base;
                    let mut alive = if rem_in_bucket >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << rem_in_bucket) - 1
                    };

                    let bits = &idx.letter_bits[blk];
                    if present.len() > eff_max_rem as usize {
                        match eff_max_rem {
                            0 => {
                                for &slot_idx in present {
                                    alive &= bits[slot_idx as usize];
                                    if alive == 0 {
                                        break;
                                    }
                                }
                            }
                            1 => {
                                let mut ge1 = 0u64;
                                let mut ge2 = 0u64;
                                for (step, &slot_idx) in present.iter().enumerate() {
                                    let miss = !bits[slot_idx as usize];
                                    ge2 |= ge1 & miss;
                                    ge1 |= miss;
                                    if step >= 1 {
                                        alive &= !ge2;
                                        if alive == 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                            _ => {
                                let mut ge1 = 0u64;
                                let mut ge2 = 0u64;
                                let mut ge3 = 0u64;
                                for (step, &slot_idx) in present.iter().enumerate() {
                                    let miss = !bits[slot_idx as usize];
                                    ge3 |= ge2 & miss;
                                    ge2 |= ge1 & miss;
                                    ge1 |= miss;
                                    if step >= 2 {
                                        alive &= !ge3;
                                        if alive == 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if alive == 0 {
                            continue;
                        }
                    }

                    if alive.count_ones() > 1 && absent.len() > max_add as usize {
                        match max_add {
                            0 => {
                                for &slot_idx in absent {
                                    alive &= !bits[slot_idx as usize];
                                    if alive == 0 {
                                        break;
                                    }
                                }
                            }
                            1 => {
                                let mut ge1 = 0u64;
                                let mut ge2 = 0u64;
                                for (step, &slot_idx) in absent.iter().enumerate() {
                                    let has = bits[slot_idx as usize];
                                    ge2 |= ge1 & has;
                                    ge1 |= has;
                                    if (step & 3) == 1 || step + 1 == absent.len() {
                                        alive &= !ge2;
                                        if alive == 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                            _ => {
                                let mut ge1 = 0u64;
                                let mut ge2 = 0u64;
                                let mut ge3 = 0u64;
                                for (step, &slot_idx) in absent.iter().enumerate() {
                                    let has = bits[slot_idx as usize];
                                    ge3 |= ge2 & has;
                                    ge2 |= ge1 & has;
                                    ge1 |= has;
                                    if (step & 3) == 2 || step + 1 == absent.len() {
                                        alive &= !ge3;
                                        if alive == 0 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if alive == 0 {
                        continue;
                    }

                    let mut updated = false;
                    while alive != 0 {
                        let bit = alive.trailing_zeros() as usize;
                        alive &= alive - 1;
                        let orig_idx = bucket_entries[base + bit] as usize;
                        let (cand, tier) = entry_word_tier(entries[orig_idx]);
                        let dist = banded_osa(q, cand.as_bytes(), max_dist);
                        if dist > max_dist {
                            continue;
                        }
                        let base_score = (3 - dist as i32) * 10_000
                            + (tier as i32) * 25
                            + if q.first() == cand.as_bytes().first() { 350 } else { 0 }
                            + if cand_len == q_len { 120 } else { 0 };
                        let order = 1_000 + orig_idx as u32;
                        if top3.count == 3
                            && !is_better_rank(
                                base_score + q_max_phonetic,
                                order,
                                top3.scores[2],
                                top3.orders[2],
                            )
                        {
                            continue;
                        }
                        let score = base_score
                            + if q_max_phonetic > 0 {
                                phonetic_similarity_bonus(q, cand.as_bytes())
                            } else {
                                0
                            };
                        top3.push(trimmed, cand, score, order);
                        updated = true;
                    }
                    if updated {
                        let new_max = current_max_dist(&top3, lex_cap_d2, lex_cap_d1, lex_cap_d0);
                        if new_max != max_dist {
                            max_dist = new_max;
                            if delta.unsigned_abs() > max_dist || max_dist == 0 {
                                break;
                            }
                            bounds = tight_mask_bounds(delta, max_dist);
                        }
                    }
                }
            }

            out[..top3.count].copy_from_slice(&top3.words[..top3.count]);
            top3.count
        }

        pub fn predict_completion(&self, prefix: &str) -> Option<WordBuf> {
            if prefix.len() < 3
                || prefix.len() >= MAX_WORD_BYTES
                || !prefix.bytes().all(|b| b.is_ascii_alphabetic())
            {
                return None;
            }
            let lower_buf = normalize_ascii_lower(prefix)?;
            let lower = lower_buf.as_str();
            let start = lexicon::LEXICON_ENTRIES.partition_point(|&e| entry_word_tier(e).0 < lower);

            let mut exact_tier: u8 = 0;
            let mut best_word: Option<&str> = None;
            let mut best_tier: u8 = 0;
            let mut best_len: usize = usize::MAX;

            for lw in self.learned.iter() {
                if lw == lower {
                    exact_tier = exact_tier.max(235);
                } else if lw.starts_with(lower) && lw.len() > lower.len() {
                    if 235 > best_tier || (235 == best_tier && lw.len() < best_len) {
                        best_tier = 235;
                        best_len = lw.len();
                        best_word = Some(lw);
                    }
                }
            }

            for &entry in &lexicon::LEXICON_ENTRIES[start..] {
                let (word, tier) = entry_word_tier(entry);
                if !word.starts_with(lower) {
                    break;
                }
                if word.len() == lower.len() {
                    exact_tier = exact_tier.max(tier);
                    continue;
                }
                if tier < 180 {
                    continue;
                }
                if tier > best_tier || (tier == best_tier && word.len() < best_len) {
                    best_tier = tier;
                    best_len = word.len();
                    best_word = Some(word);
                }
            }

            let full = best_word?;
            if exact_tier >= best_tier {
                return None;
            }
            let suffix_lower = &full[lower.len()..];
            if suffix_lower.is_empty() {
                return None;
            }
            let canon = canonical_case(full).unwrap_or(full);
            let suffix_canon =
                if canon.len() == full.len() { &canon[lower.len()..] } else { suffix_lower };
            format_prediction_suffix(prefix, suffix_lower, suffix_canon)
        }

        pub fn autocorrect_on_space(&self, raw: &str) -> Option<WordBuf> {
            let trimmed = strip_edge_punct(raw);
            if trimmed.is_empty() {
                return None;
            }
            if self.is_learned_or_ignored(trimmed) {
                return None;
            }
            let lower_buf = normalize_ascii_lower(trimmed)?;
            let repl = lookup_autocorrect(lower_buf.as_str())?;
            let out = format_autocorrect(trimmed, repl);
            if out.as_str() == trimmed { None } else { Some(out) }
        }

        pub fn scan_misspelled(
            &self,
            text: &str,
            mode: TextMode,
            mut on_misspelled: impl FnMut(WordSpan),
        ) {
            if !mode.allows_spellcheck() {
                return;
            }
            let bytes = text.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let chunk_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let chunk = &text[chunk_start..i];
                if chunk.is_empty() || chunk_is_nonprose(chunk) {
                    continue;
                }
                self.scan_chunk_words(chunk, chunk_start, &mut on_misspelled);
            }
        }

        fn scan_chunk_words(
            &self,
            chunk: &str,
            base_offset: usize,
            on_misspelled: &mut impl FnMut(WordSpan),
        ) {
            let bytes = chunk.as_bytes();
            let mut p = 0usize;
            while p < bytes.len() {
                while p < bytes.len() && !is_subtoken_start(chunk, p) {
                    p = next_utf8_boundary(chunk, p);
                }
                let start = p;
                while p < bytes.len() && is_subtoken_continue(chunk, p) {
                    p = next_utf8_boundary(chunk, p);
                }
                let mut end = p;
                while end > start && matches!(bytes[end - 1], b'\'' | b'-' | b'.') {
                    end -= 1;
                }
                while end > start && chunk[start..end].ends_with('\u{2019}') {
                    end -= '\u{2019}'.len_utf8();
                }
                let mut trimmed_start = start;
                while trimmed_start < end && matches!(bytes[trimmed_start], b'\'' | b'-' | b'.') {
                    trimmed_start += 1;
                }
                if trimmed_start < end {
                    let word = &chunk[trimmed_start..end];
                    if !self.check_word(word) {
                        on_misspelled(WordSpan {
                            start: base_offset + trimmed_start,
                            end: base_offset + end,
                        });
                    }
                }
            }
        }

        fn check_normalized(&self, lower: &str) -> bool {
            if lookup_lexicon_tier(lower).is_some() {
                return true;
            }
            for suf in ["'s", "s'", "'"] {
                if let Some(stem) = lower.strip_suffix(suf) {
                    if stem.len() >= 2 && self.check_normalized(stem) {
                        return true;
                    }
                }
            }
            if lower.contains('-') {
                let mut any = false;
                let mut all_ok = true;
                for part in lower.split('-') {
                    if part.is_empty() {
                        all_ok = false;
                        break;
                    }
                    any = true;
                    if part.len() >= 2 && !self.check_normalized(part) {
                        all_ok = false;
                        break;
                    }
                }
                if any && all_ok {
                    return true;
                }
            }
            check_with_suffixes(lower)
        }
    }

    pub fn damerau_levenshtein_baseline(a: &[u8], b: &[u8]) -> usize {
        const CAP: usize = 32;
        let n = a.len().min(CAP - 1);
        let m = b.len().min(CAP - 1);
        let mut prev2 = [0u8; CAP];
        let mut prev = [0u8; CAP];
        let mut curr = [0u8; CAP];
        for j in 0..=m {
            prev[j] = j as u8;
        }
        for i in 1..=n {
            curr[0] = i as u8;
            for j in 1..=m {
                let cost = u8::from(a[i - 1] != b[j - 1]);
                let mut best = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    best = best.min(prev2[j - 2] + cost);
                }
                curr[j] = best;
            }
            prev2[..=m].copy_from_slice(&prev[..=m]);
            prev[..=m].copy_from_slice(&curr[..=m]);
        }
        prev[m] as usize
    }

    #[inline]
    fn entry_word_tier(entry: u32) -> (&'static str, u8) {
        let offset = (entry >> 13) as usize;
        let len = ((entry >> 8) & 0x1F) as usize;
        let tier = (entry & 0xFF) as u8;
        (&lexicon::LEXICON_BLOB[offset..offset + len], tier)
    }

    fn lookup_lexicon_tier(lower: &str) -> Option<u8> {
        let idx = lexicon::LEXICON_ENTRIES
            .binary_search_by(|&e| entry_word_tier(e).0.cmp(lower))
            .ok()?;
        Some(entry_word_tier(lexicon::LEXICON_ENTRIES[idx]).1)
    }

    fn canonical_case(lower: &str) -> Option<&'static str> {
        let idx = lexicon::CANONICAL_CASE.binary_search_by(|&(k, _)| k.cmp(lower)).ok()?;
        Some(lexicon::CANONICAL_CASE[idx].1)
    }

    fn lookup_autocorrect(lower: &str) -> Option<&'static str> {
        let idx = lexicon::AUTOCORRECT_PAIRS.binary_search_by(|&(k, _)| k.cmp(lower)).ok()?;
        Some(lexicon::AUTOCORRECT_PAIRS[idx].1)
    }

    fn has_lexicon_word(s: &str) -> bool {
        lookup_lexicon_tier(s).is_some()
    }

    fn has_with_appended(stem: &str, extra: &str) -> bool {
        let mut buf = String::with_capacity(stem.len() + extra.len());
        buf.push_str(stem);
        buf.push_str(extra);
        buf.len() <= MAX_WORD_BYTES && has_lexicon_word(&buf)
    }

    fn undouble_and_lookup(stem: &str) -> bool {
        let b = stem.as_bytes();
        b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] && has_lexicon_word(&stem[..b.len() - 1])
    }

    fn check_with_suffixes(w: &str) -> bool {
        let len = w.len();
        if let Some(stem) = w.strip_suffix("ies") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix("ves") {
            if stem.len() >= 2 && (has_with_appended(stem, "f") || has_with_appended(stem, "fe")) {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix("es") {
            if stem.len() >= 2
                && ((stem.ends_with('s')
                    || stem.ends_with('x')
                    || stem.ends_with('z')
                    || stem.ends_with("ch")
                    || stem.ends_with("sh")
                    || stem.ends_with('o'))
                    && has_lexicon_word(stem))
            {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix('s') {
            if stem.len() >= 3
                && !stem.ends_with('s')
                && !stem.ends_with('x')
                && !stem.ends_with('z')
                && !stem.ends_with("ch")
                && !stem.ends_with("sh")
                && has_lexicon_word(stem)
            {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix("ied") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if len > 4 {
            if let Some(stem) = w.strip_suffix("ed") {
                if has_lexicon_word(stem)
                    || has_with_appended(stem, "e")
                    || undouble_and_lookup(stem)
                {
                    return true;
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ying") {
            if !stem.is_empty() && has_with_appended(stem, "ie") {
                return true;
            }
        }
        if len > 5 {
            if let Some(stem) = w.strip_suffix("ing") {
                if has_lexicon_word(stem)
                    || has_with_appended(stem, "e")
                    || undouble_and_lookup(stem)
                {
                    return true;
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ier") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if len > 4 {
            if let Some(stem) = w.strip_suffix("er") {
                if has_lexicon_word(stem)
                    || has_with_appended(stem, "e")
                    || undouble_and_lookup(stem)
                {
                    return true;
                }
            }
        }
        if let Some(stem) = w.strip_suffix("iest") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if len > 5 {
            if let Some(stem) = w.strip_suffix("est") {
                if has_lexicon_word(stem)
                    || has_with_appended(stem, "e")
                    || undouble_and_lookup(stem)
                {
                    return true;
                }
            }
        }
        if let Some(stem) = w.strip_suffix("ily") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix("bly") {
            if stem.len() >= 2 && has_with_appended(stem, "ble") {
                return true;
            }
        }
        if let Some(stem) = w.strip_suffix("ally") {
            if stem.len() >= 2 && (has_lexicon_word(stem) || has_with_appended(stem, "al")) {
                return true;
            }
        }
        if len > 4 {
            if let Some(stem) = w.strip_suffix("ly") {
                if has_lexicon_word(stem) {
                    return true;
                }
            }
        }
        if let Some(stem) = w.strip_suffix("iness") {
            if stem.len() >= 2 && has_with_appended(stem, "y") {
                return true;
            }
        }
        if len > 6 {
            if let Some(stem) = w.strip_suffix("ness") {
                if has_lexicon_word(stem) {
                    return true;
                }
            }
            if let Some(stem) = w.strip_suffix("ment") {
                if has_lexicon_word(stem) {
                    return true;
                }
            }
            if let Some(stem) = w.strip_suffix("able") {
                if has_lexicon_word(stem) || has_with_appended(stem, "e") {
                    return true;
                }
            }
        }
        false
    }

    fn should_skip_token(raw: &str) -> bool {
        if raw.len() > 40 {
            return true;
        }
        if raw.contains("://")
            || raw.starts_with("www.")
            || raw.starts_with("mailto:")
            || raw.contains('/')
            || raw.contains('\\')
            || raw.contains('@')
            || raw.contains('_')
            || raw.contains("::")
            || raw.contains("->")
            || raw.contains("=>")
            || raw.bytes().any(|b| {
                b.is_ascii_digit()
                    || matches!(
                        b,
                        b'<' | b'>'
                            | b'{'
                            | b'}'
                            | b'['
                            | b']'
                            | b'='
                            | b'+'
                            | b'*'
                            | b'&'
                            | b'|'
                            | b'^'
                            | b'%'
                            | b'#'
                            | b'$'
                            | b'~'
                            | b'`'
                    )
            })
        {
            return true;
        }
        if raw.contains('.') {
            return true;
        }
        let bytes = raw.as_bytes();
        let has_camel_transition =
            bytes.windows(2).any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
        if has_camel_transition {
            if let Some(lower) = normalize_ascii_lower(raw) {
                if lookup_lexicon_tier(lower.as_str()).is_none() {
                    return true;
                }
            }
        }
        false
    }

    fn is_all_caps_acronym(raw: &str) -> bool {
        let mut count = 0usize;
        for b in raw.bytes() {
            if b.is_ascii_uppercase() {
                count += 1;
            } else if b.is_ascii_alphabetic() {
                return false;
            }
        }
        (2..=6).contains(&count)
    }

    fn chunk_is_nonprose(chunk: &str) -> bool {
        chunk.contains("://")
            || chunk.starts_with("www.")
            || chunk.starts_with("mailto:")
            || chunk.starts_with('/')
            || chunk.starts_with("~/")
            || (chunk.contains('@') && chunk.contains('.'))
    }

    fn strip_edge_punct(mut s: &str) -> &str {
        const TRIM_CHARS: &[char] = &[
            ' ', '\t', '\r', '\n', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}', '<', '>',
            '"', '`', '*', '~',
        ];
        s = s.trim_matches(TRIM_CHARS);
        s = s.trim_matches(|c: char| matches!(c, '\u{201C}' | '\u{201D}' | '\u{2018}' | '\''));
        while s.ends_with('.') && !s.ends_with("..") {
            s = &s[..s.len() - 1];
        }
        s
    }

    fn normalize_ascii_lower(raw: &str) -> Option<WordBuf> {
        let mut s = String::with_capacity(raw.len());
        for ch in raw.chars() {
            if matches!(ch, '\u{2018}' | '\u{2019}' | '\u{02BC}') {
                s.push('\'');
                continue;
            }
            if !ch.is_ascii() {
                return None;
            }
            s.push((ch as u8).to_ascii_lowercase() as char);
        }
        WordBuf::from_str(&s)
    }

    fn is_subtoken_start(s: &str, byte_idx: usize) -> bool {
        let Some(ch) = s[byte_idx..].chars().next() else { return false };
        ch.is_alphanumeric() || ch == '_' || ch == '\'' || ch == '\u{2019}'
    }

    fn is_subtoken_continue(s: &str, byte_idx: usize) -> bool {
        let Some(ch) = s[byte_idx..].chars().next() else { return false };
        ch.is_alphanumeric() || matches!(ch, '_' | '\'' | '\u{2019}' | '-' | '.')
    }

    fn next_utf8_boundary(s: &str, idx: usize) -> usize {
        if idx >= s.len() {
            return s.len();
        }
        s[idx..].chars().next().map_or(s.len(), |c| idx + c.len_utf8())
    }

    fn char_mask(bytes: &[u8]) -> u32 {
        let mut mask = 0u32;
        for &b in bytes {
            let bit = match b {
                b'a'..=b'z' => b - b'a',
                b'\'' => 26,
                _ => 27,
            };
            mask |= 1u32 << bit;
        }
        mask
    }

    const MAX_INDEX_LEN: usize = 31;
    const MAX_BLOCKS: usize = lexicon::LEXICON_COUNT / 64 + MAX_INDEX_LEN + 2;
    const MOST_COMMON_FIRST: [u8; 27] = [
        4, 18, 0, 8, 14, 17, 13, 19, 11, 3, 2, 20, 12, 15, 24, 7, 6, 1, 5, 10, 21, 22, 25, 23, 9,
        16, 26,
    ];
    const CHAR_TO_FREQ_RANK: [u8; 27] = {
        let mut lut = [0u8; 27];
        let mut r = 0usize;
        while r < 27 {
            lut[MOST_COMMON_FIRST[r] as usize] = r as u8;
            r += 1;
        }
        lut
    };

    struct BaselineSuggestIndex {
        len_entry_offsets: [u32; MAX_INDEX_LEN + 2],
        len_block_offsets: [u16; MAX_INDEX_LEN + 2],
        letter_bits: Vec<[u64; 54]>,
        entries: Vec<u16>,
    }

    fn baseline_suggest_index() -> &'static BaselineSuggestIndex {
        static CELL: std::sync::OnceLock<BaselineSuggestIndex> = std::sync::OnceLock::new();
        CELL.get_or_init(|| {
            let mut idx = BaselineSuggestIndex {
                len_entry_offsets: [0; MAX_INDEX_LEN + 2],
                len_block_offsets: [0; MAX_INDEX_LEN + 2],
                letter_bits: vec![[0u64; 54]; MAX_BLOCKS],
                entries: vec![0u16; lexicon::LEXICON_COUNT],
            };
            let mut counts = [0u32; MAX_INDEX_LEN + 1];
            for &entry in lexicon::LEXICON_ENTRIES {
                let len = (((entry >> 8) & 0x1F) as usize).min(MAX_INDEX_LEN);
                counts[len] += 1;
            }
            let mut e_acc = 0u32;
            let mut b_acc = 0u16;
            let mut cursor = [0u32; MAX_INDEX_LEN + 1];
            for len in 0..=MAX_INDEX_LEN {
                idx.len_entry_offsets[len] = e_acc;
                idx.len_block_offsets[len] = b_acc;
                cursor[len] = e_acc;
                e_acc += counts[len];
                b_acc += counts[len].div_ceil(64) as u16;
            }
            idx.len_entry_offsets[MAX_INDEX_LEN + 1] = e_acc;
            idx.len_block_offsets[MAX_INDEX_LEN + 1] = b_acc;
            for (orig_idx, &entry) in lexicon::LEXICON_ENTRIES.iter().enumerate() {
                let (word, _) = entry_word_tier(entry);
                let len = word.len().min(MAX_INDEX_LEN);
                let dst = cursor[len] as usize;
                cursor[len] += 1;
                idx.entries[dst] = orig_idx as u16;
                let rel = dst - idx.len_entry_offsets[len] as usize;
                let blk = idx.len_block_offsets[len] as usize + (rel >> 6);
                let bit = 1u64 << (rel & 63);
                let slot = &mut idx.letter_bits[blk];
                for &b in word.as_bytes() {
                    let ch = match b {
                        b'a'..=b'z' => (b - b'a') as usize,
                        b'\'' => 26,
                        _ => continue,
                    };
                    let r = CHAR_TO_FREQ_RANK[ch] as usize;
                    if (slot[r] & bit) != 0 {
                        slot[27 + r] |= bit;
                    } else {
                        slot[r] |= bit;
                    }
                }
            }
            idx
        })
    }

    fn current_max_dist(top3: &Top3, cap_d2: i32, cap_d1: i32, cap_d0: i32) -> usize {
        if top3.count < 3 || top3.scores[2] <= cap_d2 {
            2
        } else if top3.scores[2] <= cap_d1 {
            1
        } else if top3.scores[2] <= cap_d0 {
            0
        } else {
            usize::MAX
        }
    }

    const fn tight_mask_bounds(delta: isize, max_dist: usize) -> (u32, u32) {
        match (max_dist, delta) {
            (0, 0) => (0, 0),
            (1, 1) => (0, 1),
            (1, 0) => (1, 1),
            (1, -1) => (1, 0),
            (2, 2) => (0, 2),
            (2, 1) => (1, 2),
            (2, 0) => (2, 2),
            (2, -1) => (2, 1),
            (2, -2) => (2, 0),
            _ => (max_dist as u32, max_dist as u32),
        }
    }

    struct Top3 {
        words: [WordBuf; 3],
        scores: [i32; 3],
        orders: [u32; 3],
        count: usize,
    }

    impl Top3 {
        const fn new() -> Self {
            Self {
                words: [WordBuf::new(); 3],
                scores: [i32::MIN; 3],
                orders: [u32::MAX; 3],
                count: 0,
            }
        }

        fn push(&mut self, trimmed: &str, cand: &str, score: i32, order: u32) {
            if self.count == 3 && !is_better_rank(score, order, self.scores[2], self.orders[2]) {
                return;
            }
            let formatted = format_suggestion(trimmed, cand);
            if formatted.as_str() == trimmed {
                return;
            }
            for i in 0..self.count {
                if self.words[i].as_str() == formatted.as_str() {
                    if is_better_rank(score, order, self.scores[i], self.orders[i]) {
                        self.scores[i] = score;
                        self.orders[i] = order;
                        sort_top3(&mut self.words, &mut self.scores, &mut self.orders, self.count);
                    }
                    return;
                }
            }
            if self.count < 3 {
                self.words[self.count] = formatted;
                self.scores[self.count] = score;
                self.orders[self.count] = order;
                self.count += 1;
                sort_top3(&mut self.words, &mut self.scores, &mut self.orders, self.count);
            } else if is_better_rank(score, order, self.scores[2], self.orders[2]) {
                self.words[2] = formatted;
                self.scores[2] = score;
                self.orders[2] = order;
                sort_top3(&mut self.words, &mut self.scores, &mut self.orders, 3);
            }
        }
    }

    fn is_better_rank(score: i32, order: u32, best_score: i32, best_order: u32) -> bool {
        score > best_score || (score == best_score && order < best_order)
    }

    fn max_phonetic_bonus(q: &[u8]) -> i32 {
        if q.starts_with(b"f") || q.starts_with(b"ph") {
            14_000
        } else if q.starts_with(b"n") || q.starts_with(b"r") {
            10_000
        } else if contains_pair(q, b"ie") || contains_pair(q, b"ei") {
            1_500
        } else {
            0
        }
    }

    fn score_candidate_fast(
        q: &[u8],
        q_mask: u32,
        cand: &[u8],
        tier: u8,
        learned: bool,
        max_dist: usize,
        q_max_phonetic: i32,
    ) -> Option<i32> {
        let delta = cand.len() as isize - q.len() as isize;
        if delta.unsigned_abs() > max_dist {
            return None;
        }
        let c_mask = char_mask(cand);
        let (max_rem, max_add) = match delta {
            2 => (0u32, 2u32),
            1 => (1, 2),
            0 => (2, 2),
            -1 => (2, 1),
            _ => (2, 0),
        };
        if (q_mask & !c_mask).count_ones() > max_rem || (c_mask & !q_mask).count_ones() > max_add {
            return None;
        }
        let dist = banded_osa(q, cand, max_dist);
        if dist > max_dist {
            return None;
        }
        let phonetic_bonus =
            if q_max_phonetic > 0 { phonetic_similarity_bonus(q, cand) } else { 0 };
        let mut score = (3 - dist as i32) * 10_000 + (tier as i32) * 25 + phonetic_bonus;
        if q.first() == cand.first() {
            score += 350;
        }
        if q.len() == cand.len() {
            score += 120;
        }
        if learned {
            score += 600;
        }
        Some(score)
    }

    fn phonetic_similarity_bonus(q: &[u8], cand: &[u8]) -> i32 {
        if (q.starts_with(b"f") && cand.starts_with(b"ph"))
            || (q.starts_with(b"ph") && cand.starts_with(b"f"))
        {
            return 14_000;
        }
        if (q.starts_with(b"n") && cand.starts_with(b"kn"))
            || (q.starts_with(b"r") && cand.starts_with(b"wr"))
        {
            return 10_000;
        }
        if (contains_pair(q, b"ie") && contains_pair(cand, b"ei"))
            || (contains_pair(q, b"ei") && contains_pair(cand, b"ie"))
        {
            return 1_500;
        }
        0
    }

    fn contains_pair(s: &[u8], pair: &[u8; 2]) -> bool {
        s.windows(2).any(|w| w == pair)
    }

    fn sort_top3(words: &mut [WordBuf; 3], scores: &mut [i32; 3], orders: &mut [u32; 3], count: usize) {
        for i in 1..count {
            let mut j = i;
            while j > 0 && is_better_rank(scores[j], orders[j], scores[j - 1], orders[j - 1]) {
                scores.swap(j, j - 1);
                orders.swap(j, j - 1);
                words.swap(j, j - 1);
                j -= 1;
            }
        }
    }

    fn format_suggestion(orig: &str, cand_lower: &str) -> WordBuf {
        if let Some(canon) = canonical_case(cand_lower) {
            return WordBuf::from_str(canon).unwrap_or_default();
        }
        format_autocorrect(orig, cand_lower)
    }

    fn format_autocorrect(orig: &str, repl: &str) -> WordBuf {
        if repl.starts_with('I') {
            return WordBuf::from_str(repl).unwrap_or_default();
        }
        let alpha_count = orig.bytes().filter(|b| b.is_ascii_alphabetic()).count();
        let all_upper = alpha_count >= 2
            && orig.bytes().filter(|b| b.is_ascii_alphabetic()).all(|b| b.is_ascii_uppercase());
        let first_upper = orig.bytes().next().is_some_and(|b| b.is_ascii_uppercase());

        if all_upper {
            return WordBuf::from_str(&repl.to_ascii_uppercase()).unwrap_or_default();
        }
        if first_upper {
            let mut s = String::with_capacity(repl.len());
            for (i, b) in repl.bytes().enumerate() {
                s.push(if i == 0 { b.to_ascii_uppercase() as char } else { b as char });
            }
            return WordBuf::from_str(&s).unwrap_or_default();
        }
        WordBuf::from_str(repl).unwrap_or_default()
    }

    fn format_prediction_suffix(
        prefix: &str,
        suffix_lower: &str,
        suffix_canon: &str,
    ) -> Option<WordBuf> {
        let all_upper = prefix.len() >= 2 && prefix.bytes().all(|b| b.is_ascii_uppercase());
        let first_upper = prefix.bytes().next().is_some_and(|b| b.is_ascii_uppercase());
        let out = if all_upper {
            WordBuf::from_str(&suffix_lower.to_ascii_uppercase())?
        } else if first_upper {
            WordBuf::from_str(suffix_canon)?
        } else {
            WordBuf::from_str(suffix_lower)?
        };
        (!out.is_empty()).then_some(out)
    }
}

use baseline::{damerau_levenshtein_baseline, BaselineEngine};

// ============================================================================
// Diverse Test Corpora
// ============================================================================

const CHECK_CORPUS: &[&str] = &[
    // Valid prose & casing
    "hello", "world", "Hello", "WORLD", "preferences", "available", "connection", "algorithm",
    "separate", "receive", "definitely", "immediately", "environment", "performance", "keyboard",
    "window", "terminal", "browser", "library", "function", "message", "package", "settings",
    // Apostrophes (ASCII + Unicode U+2018, U+2019, U+02BC) & possessives
    "don't", "can't", "I'm", "we\u{2019}re", "they\u{2019}ve", "wouldn\u{2019}t", "friend\u{2019}s",
    "friends'", "user'", "user\u{02BC}s", "don\u{2018}t", "can\u{02BC}t", "'hello'", "\u{201C}world\u{201D}",
    "\u{2018}quoted\u{2019}", "\"'nested'\"", "'\"reversed\"'", "word.", "word..", "word...",
    // Inflections & suffixes (covering all 20 suffix branches & orthographic guards)
    "cities", "wolves", "knives", "boxes", "watches", "wishes", "potatoes", "cats", "dogs",
    "thiss", "boxs", "wishs", "watchs", "buzzs", "cried", "stopped", "baked", "walked", "tying",
    "making", "running", "earlier", "bigger", "nicer", "happiest", "biggest", "nicest", "happily",
    "probably", "basically", "quickly", "happiness", "darkness", "movement", "readable", "usable",
    "unreadablez", "makingz", "stoppedz", "happilyz", "darknessz", "movementz", "readablez",
    // Hyphenated compounds
    "well-known", "multi-step", "long-term", "state-of-the-art", "well-knwon", "good--bad",
    "-leading", "trailing-", "a-b", "self-contained", "real-time", "cross-platform",
    // SexOS brand terms & camelCase
    "SexOS", "SilkBar", "Spindle", "Tether", "Tailor", "Quil", "Tatami", "Qupid", "Kaleidoscope",
    "Geist", "silkbar", "sexos", "macOS", "GitHub", "HiDPI", "VirtIO", "BrootLite",
    "camelCaseVar", "myWidgetHelper", "RichTextInput", "SexOS's", "thRu", "toAdy", "wiThe", "woNt",
    "tEh", "aB", "A'", "AB'", "UUID", "SIMD", "ABCDEFG", "TEH", "RECIEVE",
    // Misspellings & autocorrect overlap words
    "teh", "recieve", "adn", "wiht", "dont", "cant", "im", "seperate", "definately", "thier",
    "wierd", "helllo", "wrold", "speling", "thru", "toady", "withe", "wont", "algoritm",
    "occurence", "availabel", "enviroment", "necesary", "foozballz", "xqzvjkwp", "zzyzx",
    // Unicode non-ASCII (accents, CJK, Cyrillic, emoji -> never false-flagged)
    "caf\u{00E9}", "na\u{00EF}ve", "r\u{00E9}sum\u{00E9}", "\u{00FC}ber", "\u{65E5}\u{672C}\u{8A9E}",
    "\u{043F}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}", "hello\u{1F600}", "d\u{00E9}j\u{00E0}-vu",
    // URLs, emails, paths, code operators, digits, long tokens
    "https://example.com/weird_slug/foo", "http://localhost:8080/api/v1", "www.example.org",
    "mailto:user@example.org", "user@example.org", "/usr/local/bin/mytool", "~/Documents/notes.md",
    "C:\\Windows\\System32", "snake_case_ident", "__private_var", "std::vec::Vec", "a->b", "a=>b",
    "a:b", "foo:bar", "main.rs", "v2", "0xdeadbeef", "12345", "`inline_code`", "a+b", "x=1",
    "supercalifragilisticexpialidociousandmorelong", "", " ", "a", "I",
];

const SUGGEST_CORPUS: &[&str] = &[
    // Length 1-2
    "a", "z", "x", "q", "i", "th", "fo", "yr", "im", "iw", "ok", "no", "ab", "ba", "ca",
    // Short (3-4)
    "teh", "adn", "wiht", "wtih", "fone", "cant", "dont", "wont", "tht", "whn", "abtu",
    "Teh", "TEH", "WIHT", "Adn", "FONE", "i'm", "wasnt", "arnt", "wher", "yuo", "mroe",
    "jsut", "hvae", "wnat", "taht", "wht", "fro", "nad", "waht", "wehn", "tyep", "usre",
    "wrod", "txet", "fiel", "dota", "nmae", "knew", "new", "noot", "wrte", "rite", "nife",
    "nock", "faze", "fizz", "phun", "phish", "phat", "phast", "phrog", "knok", "wrot",
    // Medium (5-8)
    "wrold", "helllo", "speling", "recieve", "seperate", "algoritm", "thier", "wierd",
    "adress", "belive", "untill", "occured", "buisness", "calender", "commited", "concious",
    "foriegn", "freind", "goverment", "grammer", "happend", "knowlege", "languge", "liason",
    "libary", "maintain", "neigbor", "noticable", "parliment", "posession", "beacuase",
    "becuase", "betwen", "chaneg", "chagne", "compelte", "deveolp", "doesnt", "dosent",
    "fucntion", "funtion", "havin", "isnt", "lenght", "messaeg", "mesage", "numebr",
    "offiec", "ohter", "peopel", "probelm", "quiek", "realy", "relpy", "reulst", "screne",
    "smaple", "somethign", "stduy", "systme", "thigns", "tihs", "udpate", "upate", "vlaue",
    "whcih", "whihc", "windwo", "wirte", "withe", "withotu", "workign", "writting", "yuor",
    "Recieve", "SEPERATE", "Algoritm", "WROLD", "HelLlo", "SpElInG", "dont'", "can't",
    "we\u{2019}re", "they\u{2019}ve", "wouldn\u{2019}t", "friend\u{2019}s", "it's", "we\u{02BC}re",
    "phisics", "fantom", "fotograf", "frenzy", "nuckle", "noodle", "wraught", "rhythm",
    "rythm", "wromg", "rignht", "neice", "peice", "cheif", "greif", "theif",
    "feild", "yeild", "sheild", "seize", "cease", "cieling", "deceit", "concierge",
    // Non-lexicon chars inside query (hyphens, digits)
    "hel-lo", "hel-o", "he--lo", "w0rld", "wor1d", "t3h", "well-known", "a-b",
    // Long (9-16)
    "occurence", "definately", "preferneces", "availabel", "enviroment", "necesary",
    "independant", "immediatly", "succesful", "accomodate", "embarass", "existance",
    "fourty", "guarentee", "harrass", "mispelling", "persistant", "publically", "questionaire",
    "refered", "religous", "suprise", "tommorow", "truely", "unfortunatly", "internationl",
    "accomodation", "reccomendation", "administraton", "begining", "buisnesses", "categoris",
    "commitee", "compatability", "conscientous", "correspondance", "definatly", "deteriorat",
    "differnce", "disapoint", "embarassment", "exagerate", "familiarit", "forseeable",
    "gaurantee", "grammaticaly", "happendness", "hierarchy", "indispensible", "inoccous",
    "interupt", "irresistable", "liasoning", "manuever", "millenium", "mischievious",
    "neccessary", "noticably", "occasionnally", "occurance", "paralell", "perseverence",
    "playwrite", "posessions", "privelege", "pronounciation", "questionnare", "recieving",
    "recommendaton", "refernce", "resistence", "sacrilegous", "seperated", "supercede",
    "temprature", "threshhold", "tomorow", "transfered", "undersatnd", "vaccuum",
    "phenomenon", "filosofy", "phrenetic", "knickerboker", "wrinkleed",
    // Very long (17-29) & edge cases
    "internationalization", "internationlization", "electroencephalography",
    "counterrevolutionaries", "unconstitutionality", "antidisestablishment",
    "incomprehensibilities", "disproportionately", "characteristically",
    "abcdefghijklmnopqrstuvwxy", "aaaaaaaaaaaaaaaaaaaaaaaaa", "zzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
    // Gibberish / zero-match / punctuation / exact dict / Unicode
    "xqzvjkwp", "zzzzzzzzzz", "qwertyuiopasdf", "bcdfghjklmnp", "jjjjkkkkllll",
    "hello", "world", "preferences", "available", "connection", "algorithm", "separate",
    "receive", "sexos", "SexOS", "silkbar", "SilkBar", "spindle", "tether", "tailor",
    "(recieve)", "\"teh\"", "\u{201C}seperate\u{201D}", "algoritm.", "definately?",
    "caf\u{00E9}", "   ", "", "123456789012345678901234567890",
    // Contractions
    "didnt", "couldnt", "shouldnt", "wouldnt", "havent", "youre", "theyre", "werent",
    "hasnt", "arent", "whats", "wheres", "youd", "youll", "youve", "weve", "ive",
];

const PREDICT_PREFIXES: &[&str] = &[
    "a", "ab", "pr", "pref", "Pref", "PREF", "avail", "Avail", "AVAIL", "connec", "settin",
    "Silk", "silk", "SILK", "Sex", "sex", "SEX", "Spin", "Teth", "Tail", "Kaleid", "the", "with",
    "and", "for", "that", "this", "from", "have", "comp", "comm", "conf", "syst", "appl", "perf",
    "info", "envi", "impo", "diff", "nece", "poss", "prob", "prog", "proj", "ques", "resp", "sear",
    "sele", "serv", "shou", "some", "spen", "stan", "stra", "stru", "succ", "supp", "term", "thou",
    "thro", "toge", "unde", "univ", "upda", "vers", "wind", "work", "writ", "algo", "auto", "back",
    "brow", "busi", "cale", "char", "coll", "cont", "coul", "curr", "defa", "defi", "desk", "deve",
    "docu", "down", "elec", "enab", "exam", "exis", "feat", "file", "fold", "frie", "func", "gove",
    "gram", "happ", "impe", "inde", "inst", "inte", "keyb", "know", "lang", "libr", "main", "mess",
    "netw", "noti", "occu", "pack", "pass", "peop", "pers", "priv", "proc", "publ", "real", "rece",
    "reco", "refe", "rele", "repl", "requ", "resu", "revi", "righ", "runn", "scre", "sepa", "simi",
    "simp", "spel", "stri", "supr", "swit", "than", "ther", "thin", "toda", "tomo", "tran", "usef",
    "valu", "what", "wher", "whic", "witho", "woul", "year", "zzzz", "qqqq", "pre1", "a_b",
];

const PROSE_DOCUMENT: &str = "\
Welcome to SexOS! We\u{2019}re building a fast, zero-allocation spellchecker for SilkBar, \
Spindle, Tether, Tailor, and Quil. Visit https://example.com/bad_slug or mailto:dev@example.org \
or ~/Projects/sexos/main.rs for documentation.\n\
Sometimes writers type teh, recieve, seperate, definately, algoritm, or enviroment when drafting \
well-known multi-step guides. \u{201C}Don\u{2019}t worry,\u{201D} said the editor\u{2019}s assistant \
at the caf\u{00E9} (\u{65E5}\u{672C}\u{8A9E} notes OK!). Code tokens like snake_case_bad, \
myCamelToken, std::vec::Vec, 0xdeadbeef, UUID, and SIMD stay clean, while Recieve, WIHT, \
helllo, wrold, speling, boxs, thiss, and well-knwon are caught with exact byte offsets.\n\
Let\u{2019}s check friend\u{2019}s cities, wolves, stopped running happily in darkness with readable \
movement and usable interfaces. Even fone, fantom, nife, and rite get smart phonetic fixes!\n";

// ============================================================================
// Exhaustive Parity Tests
// ============================================================================

#[test]
fn parity_check_word_unicode_apostrophes_hyphenation_case_and_code() {
    let mut fast = SpellEngine::new();
    let mut base = BaselineEngine::new();

    for &tok in CHECK_CORPUS {
        assert_eq!(
            fast.check_word(tok),
            base.check_word(tok),
            "check_word parity mismatch on {tok:?}"
        );
    }

    // Exercise learned & ignored ring buffers including wraparound eviction and case-insensitivity.
    for w in ["Foozballz", "teh", "wiht", "caf\u{00E9}", "qupidium", "don\u{2019}t", "thRu"] {
        fast.learn_word(w);
        base.learn_word(w);
    }
    for w in ["recieve", "seperate", "toAdy", "wrold"] {
        fast.ignore_word(w);
        base.ignore_word(w);
    }
    for &tok in CHECK_CORPUS {
        assert_eq!(
            fast.check_word(tok),
            base.check_word(tok),
            "check_word parity mismatch (with learned/ignored) on {tok:?}"
        );
        assert_eq!(
            fast.is_learned_or_ignored(tok),
            base.is_learned_or_ignored(tok),
            "is_learned_or_ignored parity mismatch on {tok:?}"
        );
    }
}

#[test]
fn parity_scan_misspelled_all_modes_and_unicode_spans() {
    let fast = SpellEngine::new();
    let base = BaselineEngine::new();

    let modes = [
        TextMode::Prose,
        TextMode::SingleLineProse,
        TextMode::Code,
        TextMode::Password,
        TextMode::Url,
        TextMode::Terminal,
    ];
    for mode in modes {
        let mut f_spans = Vec::new();
        let mut b_spans = Vec::new();
        fast.scan_misspelled(PROSE_DOCUMENT, mode, |s| f_spans.push(s));
        base.scan_misspelled(PROSE_DOCUMENT, mode, |s| b_spans.push(s));
        assert_eq!(f_spans, b_spans, "scan_misspelled mismatch for mode={mode:?}");
        if mode.allows_spellcheck() {
            assert!(f_spans.len() >= 10, "expected misspelled words in prose");
        } else {
            assert!(f_spans.is_empty());
        }
    }
}

#[test]
fn parity_autocorrect_all_301_pairs_and_casing() {
    let mut fast = SpellEngine::new();
    let mut base = BaselineEngine::new();

    for &(typo, _expected) in lexicon::AUTOCORRECT_PAIRS {
        let title = {
            let mut chars = typo.chars();
            let first = chars.next().unwrap().to_ascii_uppercase();
            format!("{first}{}", chars.as_str())
        };
        let upper = typo.to_ascii_uppercase();
        let quoted = format!("\u{201C}{typo}\u{201D}.");
        let parens = format!("({title})!");
        for variant in [typo.to_string(), title, upper, quoted, parens] {
            assert_eq!(
                fast.autocorrect_on_space(&variant),
                base.autocorrect_on_space(&variant),
                "autocorrect mismatch for {variant:?}"
            );
        }
    }
    for &tok in CHECK_CORPUS {
        assert_eq!(
            fast.autocorrect_on_space(tok),
            base.autocorrect_on_space(tok),
            "autocorrect corpus mismatch for {tok:?}"
        );
    }

    // Learned/ignored override parity.
    fast.ignore_word("teh");
    base.ignore_word("teh");
    fast.learn_word("recieve");
    base.learn_word("recieve");
    for w in ["teh", "Teh", "TEH", "recieve", "Recieve", "adn"] {
        assert_eq!(
            fast.autocorrect_on_space(w),
            base.autocorrect_on_space(w),
            "autocorrect override mismatch for {w:?}"
        );
    }
}

#[test]
fn parity_predict_completion_across_all_prefixes() {
    let mut fast = SpellEngine::new();
    let mut base = BaselineEngine::new();

    for &pref in PREDICT_PREFIXES {
        assert_eq!(
            fast.predict_completion(pref),
            base.predict_completion(pref),
            "predict_completion mismatch for {pref:?}"
        );
    }

    fast.learn_word("qupidium");
    base.learn_word("qupidium");
    fast.learn_word("preflight");
    base.learn_word("preflight");
    for &pref in &["qup", "qupi", "Qup", "QUP", "pref", "prefl", "qupidium"] {
        assert_eq!(
            fast.predict_completion(pref),
            base.predict_completion(pref),
            "predict_completion learned mismatch for {pref:?}"
        );
    }
}

#[test]
fn parity_suggest_exact_deterministic_ordering_over_corpus() {
    let mut fast = SpellEngine::new();
    let mut base = BaselineEngine::new();
    let mut f_out = [WordBuf::new(); 3];
    let mut b_out = [WordBuf::new(); 3];
    let mut f_out2 = [WordBuf::new(); 3];

    for &typo in SUGGEST_CORPUS {
        let nf = fast.suggest(typo, &mut f_out);
        let nb = base.suggest(typo, &mut b_out);
        let nf2 = fast.suggest(typo, &mut f_out2);
        assert_eq!(nf, nb, "suggest count mismatch for {typo:?}: fast={f_out:?} base={b_out:?}");
        assert_eq!(f_out[..nf], b_out[..nb], "suggest ordering mismatch for {typo:?}");
        assert_eq!(nf, nf2, "non-deterministic count for {typo:?}");
        assert_eq!(f_out[..nf], f_out2[..nf2], "non-deterministic ordering for {typo:?}");
    }

    // With learned words
    for w in ["qupidium", "spindlebar", "recieve", "zzyzx", "phonometer"] {
        fast.learn_word(w);
        base.learn_word(w);
    }
    for &typo in &["qupidim", "spindlbar", "reciev", "recieve", "zzyxz", "fonomete", "teh", "hel-lo"] {
        let nf = fast.suggest(typo, &mut f_out);
        let nb = base.suggest(typo, &mut b_out);
        assert_eq!(nf, nb, "learned suggest count mismatch for {typo:?}");
        assert_eq!(f_out[..nf], b_out[..nb], "learned suggest ordering mismatch for {typo:?}");
    }
}

#[test]
fn parity_damerau_and_banded_osa_over_3000_pairs() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut a = [0u8; 36];
    let mut b = [0u8; 36];
    for case in 0..3000 {
        let la = (next() % 18) as usize;
        let lb = if case % 3 == 0 {
            la
        } else {
            (la as isize + (next() % 7) as isize - 3).clamp(0, 18) as usize
        };
        let alpha = 2 + (next() % 4) as u8;
        for byte in &mut a[..la] {
            *byte = b'a' + (next() as u8 % alpha);
        }
        for byte in &mut b[..lb] {
            *byte = b'a' + (next() as u8 % alpha);
        }
        let sa = &a[..la];
        let sb = &b[..lb];
        let exact_ref = damerau_levenshtein_baseline(sa, sb);
        let exact_fast = damerau_levenshtein(sa, sb);
        assert_eq!(exact_fast, exact_ref, "damerau_levenshtein mismatch case={case}");
        for max_d in 0..=3 {
            let expected = if exact_ref <= max_d { exact_ref } else { max_d + 1 };
            assert_eq!(banded_osa(sa, sb, max_d), expected, "banded_osa mismatch case={case} max_d={max_d}");
        }
    }
}

#[test]
fn parity_word_span_at_and_active_word_prefix_at() {
    let s = "hello, we\u{2019}re 'quoted' caf\u{00E9} foo_pre pref";
    assert_eq!(word_span_at(s, 0), Some(WordSpan { start: 0, end: 5 }));
    assert_eq!(word_span_at(s, 9), Some(WordSpan { start: 7, end: 14 })); // "we\u{2019}re"
    let q_pos = s.find("quoted").unwrap();
    assert_eq!(word_span_at(s, q_pos + 2), Some(WordSpan { start: q_pos, end: q_pos + 6 }));
    let cafe_pos = s.find("caf").unwrap();
    assert_eq!(word_span_at(s, cafe_pos + 3), Some(WordSpan { start: cafe_pos, end: cafe_pos + 5 }));
    assert_eq!(active_word_prefix_at(s, s.len()), Some((s.len() - 4, "pref")));
    assert_eq!(active_word_prefix_at(s, s.find("foo_pre").unwrap() + 7), None);
}

// ============================================================================
// Same-Process BEFORE (`origin/master` #1808) -> AFTER (Wave 9) Release Benchmarks
// ============================================================================

#[test]
fn bench_before_vs_after_release() {
    let fast = SpellEngine::new();
    let base = BaselineEngine::new();

    // Warm up lazy indices for both engines before timing.
    let mut out = [WordBuf::new(); 3];
    black_box(fast.check_word("hello"));
    black_box(fast.suggest("recieve", &mut out));
    black_box(base.check_word("hello"));
    black_box(base.suggest("recieve", &mut out));

    // 1. check_word (CHECK_CORPUS x 200 iters)
    let check_iters = 200usize;
    let t0 = Instant::now();
    let mut sum_b = 0usize;
    for _ in 0..check_iters {
        for &w in CHECK_CORPUS {
            sum_b += usize::from(base.check_word(black_box(w)));
        }
    }
    let check_before_ns = t0.elapsed().as_nanos() as f64 / (check_iters * CHECK_CORPUS.len()) as f64;
    black_box(sum_b);

    let t0 = Instant::now();
    let mut sum_f = 0usize;
    for _ in 0..check_iters {
        for &w in CHECK_CORPUS {
            sum_f += usize::from(fast.check_word(black_box(w)));
        }
    }
    let check_after_ns = t0.elapsed().as_nanos() as f64 / (check_iters * CHECK_CORPUS.len()) as f64;
    assert_eq!(sum_b, sum_f);

    // 2. scan_misspelled (PROSE_DOCUMENT x 500 iters)
    let scan_iters = 500usize;
    let t0 = Instant::now();
    let mut spans_b = 0usize;
    for _ in 0..scan_iters {
        base.scan_misspelled(black_box(PROSE_DOCUMENT), TextMode::Prose, |s| {
            spans_b += s.end - s.start;
        });
    }
    let scan_before_us = t0.elapsed().as_nanos() as f64 / (scan_iters as f64 * 1000.0);

    let t0 = Instant::now();
    let mut spans_f = 0usize;
    for _ in 0..scan_iters {
        fast.scan_misspelled(black_box(PROSE_DOCUMENT), TextMode::Prose, |s| {
            spans_f += s.end - s.start;
        });
    }
    let scan_after_us = t0.elapsed().as_nanos() as f64 / (scan_iters as f64 * 1000.0);
    assert_eq!(spans_b, spans_f);

    // 3. autocorrect_on_space (CHECK_CORPUS x 400 iters)
    let auto_iters = 400usize;
    let t0 = Instant::now();
    let mut auto_b = 0usize;
    for _ in 0..auto_iters {
        for &w in CHECK_CORPUS {
            auto_b += usize::from(base.autocorrect_on_space(black_box(w)).is_some());
        }
    }
    let auto_before_ns = t0.elapsed().as_nanos() as f64 / (auto_iters * CHECK_CORPUS.len()) as f64;

    let t0 = Instant::now();
    let mut auto_f = 0usize;
    for _ in 0..auto_iters {
        for &w in CHECK_CORPUS {
            auto_f += usize::from(fast.autocorrect_on_space(black_box(w)).is_some());
        }
    }
    let auto_after_ns = t0.elapsed().as_nanos() as f64 / (auto_iters * CHECK_CORPUS.len()) as f64;
    assert_eq!(auto_b, auto_f);

    // 4. predict_completion (PREDICT_PREFIXES x 400 iters)
    let pred_iters = 400usize;
    let t0 = Instant::now();
    let mut pred_b = 0usize;
    for _ in 0..pred_iters {
        for &p in PREDICT_PREFIXES {
            pred_b += base.predict_completion(black_box(p)).map_or(0, |w| w.len());
        }
    }
    let pred_before_ns = t0.elapsed().as_nanos() as f64 / (pred_iters * PREDICT_PREFIXES.len()) as f64;

    let t0 = Instant::now();
    let mut pred_f = 0usize;
    for _ in 0..pred_iters {
        for &p in PREDICT_PREFIXES {
            pred_f += fast.predict_completion(black_box(p)).map_or(0, |w| w.len());
        }
    }
    let pred_after_ns = t0.elapsed().as_nanos() as f64 / (pred_iters * PREDICT_PREFIXES.len()) as f64;
    assert_eq!(pred_b, pred_f);

    // 5. suggest (500 queries, paired BEFORE #1808 vs AFTER Wave 9)
    let mut queries = Vec::with_capacity(500);
    while queries.len() < 500 {
        for &q in SUGGEST_CORPUS {
            queries.push(q);
            if queries.len() == 500 {
                break;
            }
        }
    }
    let mut base_ns = Vec::with_capacity(500);
    let mut best_base_us = u128::MAX;
    for run in 0..3 {
        let t0 = Instant::now();
        for &q in &queries {
            let s0 = Instant::now();
            let n = base.suggest(black_box(q), &mut out);
            if run == 2 {
                base_ns.push(s0.elapsed().as_nanos() as u64);
            }
            black_box((n, out[0].as_str()));
        }
        best_base_us = best_base_us.min(t0.elapsed().as_micros());
    }
    base_ns.sort_unstable();

    let mut fast_ns = Vec::with_capacity(500);
    let mut best_fast_us = u128::MAX;
    for run in 0..5 {
        let t0 = Instant::now();
        for &q in &queries {
            let s0 = Instant::now();
            let n = fast.suggest(black_box(q), &mut out);
            if run == 4 {
                fast_ns.push(s0.elapsed().as_nanos() as u64);
            }
            black_box((n, out[0].as_str()));
        }
        best_fast_us = best_fast_us.min(t0.elapsed().as_micros());
    }
    fast_ns.sort_unstable();

    // 6. damerau_levenshtein (paired common-prefix/suffix words x 2000 iters)
    let dl_pairs: &[(&[u8], &[u8])] = &[
        (b"internationalization", b"internationlization"),
        (b"preferences", b"preferneces"),
        (b"algorithm", b"algoritm"),
        (b"receive", b"recieve"),
        (b"separate", b"seperate"),
        (b"definitely", b"definately"),
        (b"environment", b"enviroment"),
        (b"connection", b"conneciton"),
    ];
    let dl_iters = 5_000usize;
    let t0 = Instant::now();
    let mut dl_b = 0usize;
    for _ in 0..dl_iters {
        for &(a, b) in dl_pairs {
            dl_b += damerau_levenshtein_baseline(black_box(a), black_box(b));
        }
    }
    let dl_before_ns = t0.elapsed().as_nanos() as f64 / (dl_iters * dl_pairs.len()) as f64;

    let t0 = Instant::now();
    let mut dl_f = 0usize;
    for _ in 0..dl_iters {
        for &(a, b) in dl_pairs {
            dl_f += damerau_levenshtein(black_box(a), black_box(b));
        }
    }
    let dl_after_ns = t0.elapsed().as_nanos() as f64 / (dl_iters * dl_pairs.len()) as f64;
    assert_eq!(dl_b, dl_f);

    let base_mean = base_ns.iter().sum::<u64>() as f64 / base_ns.len() as f64;
    let fast_mean = fast_ns.iter().sum::<u64>() as f64 / fast_ns.len() as f64;
    println!("=== Wave 9 sex-spell BEFORE (origin/master #1808) -> AFTER (Wave 9) ===");
    println!(
        "check_word         : {:7.1} ns -> {:6.1} ns ({:5.2}x)",
        check_before_ns,
        check_after_ns,
        check_before_ns / check_after_ns.max(0.1)
    );
    println!(
        "scan_misspelled    : {:7.2} us -> {:6.2} us ({:5.2}x)",
        scan_before_us,
        scan_after_us,
        scan_before_us / scan_after_us.max(0.01)
    );
    println!(
        "autocorrect_space  : {:7.1} ns -> {:6.1} ns ({:5.2}x)",
        auto_before_ns,
        auto_after_ns,
        auto_before_ns / auto_after_ns.max(0.1)
    );
    println!(
        "predict_completion : {:7.1} ns -> {:6.1} ns ({:5.2}x)",
        pred_before_ns,
        pred_after_ns,
        pred_before_ns / pred_after_ns.max(0.1)
    );
    println!(
        "damerau_levenshtein: {:7.1} ns -> {:6.1} ns ({:5.2}x)",
        dl_before_ns,
        dl_after_ns,
        dl_before_ns / dl_after_ns.max(0.1)
    );
    println!(
        "suggest(500) batch : {:7} us -> {:6} us ({:5.2}x) | p50: {}ns -> {}ns ({:.2}x) | mean: {:.0}ns -> {:.0}ns ({:.2}x)",
        best_base_us,
        best_fast_us,
        best_base_us as f64 / best_fast_us.max(1) as f64,
        base_ns[250],
        fast_ns[250],
        base_ns[250] as f64 / fast_ns[250].max(1) as f64,
        base_mean,
        fast_mean,
        base_mean / fast_mean.max(1.0)
    );
}
