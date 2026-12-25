// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]`, zero-allocation English + SexOS spellchecking, Damerau-Levenshtein
//! suggestions, inline ghost-text completion, and Space-bar autocorrect engine.

#![no_std]

mod lexicon;

use core::fmt;

/// Maximum ASCII/UTF-8 word length handled on the stack.
pub const MAX_WORD_BYTES: usize = 48;

/// Stack-allocated UTF-8 word buffer (zero heap allocations).
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct WordBuf {
    buf: [u8; MAX_WORD_BYTES],
    len: u8,
}

impl Default for WordBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl WordBuf {
    pub const fn new() -> Self {
        Self { buf: [0; MAX_WORD_BYTES], len: 0 }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() > MAX_WORD_BYTES {
            return None;
        }
        let mut buf = [0u8; MAX_WORD_BYTES];
        buf[..bytes.len()].copy_from_slice(bytes);
        Some(Self { buf, len: bytes.len() as u8 })
    }

    pub fn as_str(&self) -> &str {
        // Every constructor only copies valid UTF-8 byte slices.
        core::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }

    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push_byte(&mut self, b: u8) -> bool {
        let idx = self.len as usize;
        if idx >= MAX_WORD_BYTES {
            return false;
        }
        self.buf[idx] = b;
        self.len += 1;
        true
    }

    fn push_str(&mut self, s: &str) -> bool {
        let bytes = s.as_bytes();
        let idx = self.len as usize;
        if idx + bytes.len() > MAX_WORD_BYTES {
            return false;
        }
        self.buf[idx..idx + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len() as u8;
        true
    }
}

impl fmt::Debug for WordBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("WordBuf").field(&self.as_str()).finish()
    }
}

impl fmt::Display for WordBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Text input context determining whether spellcheck, prediction, and autocorrect apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextMode {
    #[default]
    Prose,
    SingleLineProse,
    Code,
    Password,
    Url,
    Terminal,
}

impl TextMode {
    pub const fn allows_spellcheck(self) -> bool {
        matches!(self, Self::Prose | Self::SingleLineProse)
    }

    pub const fn allows_prediction(self) -> bool {
        matches!(self, Self::Prose | Self::SingleLineProse)
    }

    pub const fn allows_autocorrect(self) -> bool {
        matches!(self, Self::Prose | Self::SingleLineProse)
    }

    pub const fn is_multiline(self) -> bool {
        matches!(self, Self::Prose | Self::Code | Self::Terminal)
    }
}

/// Byte offset span of a token inside text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordSpan {
    pub start: usize,
    pub end: usize,
}

/// Fixed-capacity ring buffer for user-learned or ignored words (zero allocation).
#[derive(Clone, Debug)]
pub struct RingWordSet<const N: usize> {
    slots: [WordBuf; N],
    head: usize,
    count: usize,
}

impl<const N: usize> Default for RingWordSet<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> RingWordSet<N> {
    pub const fn new() -> Self {
        Self { slots: [WordBuf::new(); N], head: 0, count: 0 }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    pub fn insert(&mut self, word: &str) {
        if N == 0 {
            return;
        }
        let Some(norm) = normalize_ascii_lower(word) else { return };
        if norm.is_empty() || self.contains_norm(norm.as_str()) {
            return;
        }
        if self.count < N {
            let idx = (self.head + self.count) % N;
            self.slots[idx] = norm;
            self.count += 1;
        } else {
            self.slots[self.head] = norm;
            self.head = (self.head + 1) % N;
        }
    }

    pub fn contains(&self, word: &str) -> bool {
        let Some(norm) = normalize_ascii_lower(word) else { return false };
        !norm.is_empty() && self.contains_norm(norm.as_str())
    }

    fn contains_norm(&self, lower: &str) -> bool {
        self.iter().any(|w| w == lower)
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        let head = self.head;
        let count = self.count;
        (0..count).map(move |i| self.slots[(head + i) % N].as_str())
    }
}

/// Tracks the most recent Space-bar autocorrect for instant 1-Backspace revert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AutocorrectRevert {
    /// Byte offset where the autocorrected word begins.
    pub word_start: usize,
    /// Byte offset just after the replacement word (underline end).
    pub corrected_end: usize,
    /// Byte offset right after the Space/trigger byte where Backspace reverts.
    pub trigger_end: usize,
    /// Original typed letters before autocorrect.
    pub original: WordBuf,
    /// Corrected text that replaced `original`.
    pub corrected: WordBuf,
    pub active: bool,
}

impl AutocorrectRevert {
    pub const fn new() -> Self {
        Self {
            word_start: 0,
            corrected_end: 0,
            trigger_end: 0,
            original: WordBuf::new(),
            corrected: WordBuf::new(),
            active: false,
        }
    }

    pub fn record(&mut self, word_start: usize, original: &str, corrected: &str, trigger_len: usize) {
        let Some(orig_buf) = WordBuf::from_str(original) else {
            self.clear();
            return;
        };
        let Some(corr_buf) = WordBuf::from_str(corrected) else {
            self.clear();
            return;
        };
        let corrected_end = word_start + corr_buf.len();
        self.word_start = word_start;
        self.corrected_end = corrected_end;
        self.trigger_end = corrected_end + trigger_len;
        self.original = orig_buf;
        self.corrected = corr_buf;
        self.active = true;
    }

    pub fn clear(&mut self) {
        self.active = false;
    }

    /// True when pressing Backspace at `cursor` should revert the autocorrection.
    pub fn should_revert_at(&self, cursor: usize) -> bool {
        self.active && cursor == self.trigger_end
    }

    /// Active blue/indigo underline byte span `(word_start, corrected_end)` while revertible.
    pub fn underline_span(&self) -> Option<(usize, usize)> {
        self.active.then_some((self.word_start, self.corrected_end))
    }
}

/// Top-level spellchecker, suggestion ranker, ghost-text predictor, and autocorrect engine.
#[derive(Clone, Debug, Default)]
pub struct SpellEngine {
    pub learned: RingWordSet<64>,
    pub ignored: RingWordSet<64>,
}

impl SpellEngine {
    pub const fn new() -> Self {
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

    /// Returns `true` if `raw` is spelled validly or should be skipped (URLs, code, numbers, etc.).
    pub fn check_word(&self, raw: &str) -> bool {
        let trimmed = strip_edge_punct(raw);
        if trimmed.is_empty() || should_skip_token(trimmed) {
            return true;
        }
        let Some(lower) = normalize_ascii_lower(trimmed) else {
            // Non-ASCII letters/words (accents, non-Latin scripts) or very long tokens are never false-flagged.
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

    /// Number of words embedded in the static lexicon.
    pub const fn lexicon_count(&self) -> usize {
        lexicon::LEXICON_COUNT
    }

    /// Compressed ASCII lexicon blob size in bytes.
    pub const fn lexicon_blob_bytes(&self) -> usize {
        lexicon::LEXICON_BLOB_BYTES
    }

    /// Produces up to 3 frequency-ranked corrections within Damerau-Levenshtein distance <= 2
    /// (plus high-confidence autocorrect & phonetic boosts), preserving the input word's casing.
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

        // High-confidence typo table entry gets priority boost (order 0).
        if let Some(auto) = lookup_autocorrect(lower) {
            top3.push(trimmed, auto, 90_000, 0);
        }

        // User learned words can also be suggested (orders 1..).
        for (i, lw) in self.learned.iter().enumerate() {
            if let Some(score) = score_candidate_fast(q, q_mask, lw.as_bytes(), 230, true, 2, q_max_phonetic) {
                top3.push(trimmed, lw, score, 1 + i as u32);
            }
        }

        // Precompute length range and dynamic max_dist from current top-3 cutoff.
        // Max possible lexicon score at dist=2/1/0.
        let lex_cap_d2 = 10_000 + 255 * 25 + q_max_phonetic + 350 + 120;
        let lex_cap_d1 = 20_000 + 255 * 25 + q_max_phonetic + 350 + 120;
        let lex_cap_d0 = 30_000 + 255 * 25 + q_max_phonetic + 350 + 120;

        #[cfg(target_has_atomic = "8")]
        {
            let idx = suggest_index();
            let q_len = q.len();
            let entries = lexicon::LEXICON_ENTRIES;
            let base_rem = u32::from((q_mask & (1u32 << 27)) != 0);

            // Count query letters in MOST_COMMON_FIRST rank order (0='e' .. 26='\''), capped at 2.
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

            // `block_bits[0..27]` = has1 (most-common first), `block_bits[27..54]` = has2 (most-common first).
            // Present slots: put rare `has1` and all `has2` first for fastest pruning.
            // Absent slots: put common `has1` (q_cnt == 0) first, then common `has2` (q_cnt <= 1).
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

            // Best-first delta order tightens `max_dist` immediately via delta=0/±1 matches.
            // Exact tie-breaking parity is preserved by `top3.orders`.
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
                // Fast O(log N) exact lookup when only dist == 0 can beat current top-3.
                if bucket_max_dist == 0 {
                    if delta == 0 {
                        if let Ok(orig_idx) = lexicon::LEXICON_ENTRIES
                            .binary_search_by(|&e| entry_word_tier(e).0.cmp(lower))
                        {
                            let (cand, tier) = entry_word_tier(entries[orig_idx]);
                            let base_score = 30_000 + (tier as i32) * 25 + 350 + 120;
                            let order = 1_000 + orig_idx as u32;
                            if top3.count < 3
                                || is_better_rank(base_score + q_max_phonetic, order, top3.scores[2], top3.orders[2])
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

                    // 64-wide bit-sliced multiset `rem = |q \ cand|` filter (has2 + rare has1 first).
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

                    // If only 1 candidate remains, banded_osa directly beats scanning absent slots.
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
                            && !is_better_rank(base_score + q_max_phonetic, order, top3.scores[2], top3.orders[2])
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
        }

        #[cfg(not(target_has_atomic = "8"))]
        {
            for (orig_idx, &entry) in lexicon::LEXICON_ENTRIES.iter().enumerate() {
                let (cand, tier) = entry_word_tier(entry);
                let max_dist = if top3.count < 3 || top3.scores[2] <= lex_cap_d2 {
                    2
                } else if top3.scores[2] <= lex_cap_d1 {
                    1
                } else if top3.scores[2] <= lex_cap_d0 {
                    0
                } else {
                    break;
                };
                if let Some(score) = score_candidate_fast(q, q_mask, cand.as_bytes(), tier, false, max_dist, q_max_phonetic) {
                    top3.push(trimmed, cand, score, 1_000 + orig_idx as u32);
                }
            }
        }

        out[..top3.count].copy_from_slice(&top3.words[..top3.count]);
        top3.count
    }

    /// Prefix lookup over frequency-ranked common words (>= 3 chars typed).
    /// Returns only the missing suffix (e.g. `"pref"` -> `"erences"`).
    pub fn predict_completion(&self, prefix: &str) -> Option<WordBuf> {
        if prefix.len() < 3 || prefix.len() >= MAX_WORD_BYTES || !prefix.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        let lower_buf = normalize_ascii_lower(prefix)?;
        let lower = lower_buf.as_str();

        // Contiguous binary-search range in the sorted lexicon for words starting with `lower`.
        let start = lexicon::LEXICON_ENTRIES
            .partition_point(|&e| entry_word_tier(e).0 < lower);

        let mut exact_tier: u8 = 0;
        let mut best_word: Option<&str> = None;
        let mut best_tier: u8 = 0;
        let mut best_len: usize = usize::MAX;

        // First check user learned words (treated as tier 235).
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
            // Only surface confident high-frequency vocabulary (>= 180) as ghost completions.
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
        // Avoid distracting suffixes when the typed prefix is already a more common complete word.
        if exact_tier >= best_tier {
            return None;
        }

        let suffix_lower = &full[lower.len()..];
        if suffix_lower.is_empty() {
            return None;
        }
        let canon = canonical_case(full).unwrap_or(full);
        let suffix_canon = if canon.len() == full.len() { &canon[lower.len()..] } else { suffix_lower };
        format_prediction_suffix(prefix, suffix_lower, suffix_canon)
    }

    /// High-confidence Space-bar autocorrect (respects learned & ignored words).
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

    /// Iterates over all misspelled words in `text` for `mode` without heap allocation.
    pub fn scan_misspelled(&self, text: &str, mode: TextMode, mut on_misspelled: impl FnMut(WordSpan)) {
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

    fn scan_chunk_words(&self, chunk: &str, base_offset: usize, on_misspelled: &mut impl FnMut(WordSpan)) {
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
            // Trim trailing apostrophes/hyphens/dots attached to punctuation like `'word'` or `word.`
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
        // Possessive forms (`friends'`, `friend's`, `user'`)
        for suf in ["'s", "s'", "'"] {
            if let Some(stem) = lower.strip_suffix(suf) {
                if stem.len() >= 2 && self.check_normalized(stem) {
                    return true;
                }
            }
        }
        // Hyphenated compounds (`well-known`, `multi-step`)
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

/// Finds the prose/identifier word token spanning or directly ending at `byte_idx`.
pub fn word_span_at(text: &str, byte_idx: usize) -> Option<WordSpan> {
    if text.is_empty() {
        return None;
    }
    let idx = byte_idx.min(text.len());
    let is_word_at = |pos: usize| -> bool {
        if pos >= text.len() {
            return false;
        }
        let slice = &text[pos..];
        let Some(ch) = slice.chars().next() else { return false };
        ch.is_alphanumeric() || ch == '_' || ch == '\'' || ch == '\u{2019}'
    };

    let probe = if idx < text.len() && is_word_at(floor_utf8_boundary(text, idx)) {
        floor_utf8_boundary(text, idx)
    } else if idx > 0 {
        let prev = prev_utf8_boundary(text, idx);
        if is_word_at(prev) { prev } else { return None }
    } else {
        return None;
    };

    let mut start = probe;
    while start > 0 {
        let prev = prev_utf8_boundary(text, start);
        if !is_word_at(prev) {
            break;
        }
        start = prev;
    }
    let mut end = next_utf8_boundary(text, probe);
    while end < text.len() && is_word_at(end) {
        end = next_utf8_boundary(text, end);
    }

    // Trim edge apostrophes (`'quoted'`) so clicking quotes doesn't include them in spell words.
    while start < end && matches!(text.as_bytes()[start], b'\'' | b'_') && text[start..].starts_with('\'') {
        start += 1;
    }
    while end > start && text[start..end].ends_with('\'') {
        end -= 1;
    }
    (start < end).then_some(WordSpan { start, end })
}

/// If `cursor` sits at the immediate end of an alphabetic prose prefix of length >= 3,
/// returns `(word_start, &text[word_start..cursor])`. Returns `None` mid-word or on code identifiers.
pub fn active_word_prefix_at(text: &str, cursor: usize) -> Option<(usize, &str)> {
    if cursor > text.len() || cursor < 3 || !text.is_char_boundary(cursor) {
        return None;
    }
    let bytes = text.as_bytes();
    // Do not predict while cursor is before another word character.
    if cursor < bytes.len() && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'_' | b'\'')) {
        return None;
    }
    let mut start = cursor;
    while start > 0 && bytes[start - 1].is_ascii_alphabetic() {
        start -= 1;
    }
    if cursor - start < 3 {
        return None;
    }
    // Skip snake_case segments, URLs, file paths, domains, and numbers immediately before the prefix.
    if start > 0 && (bytes[start - 1].is_ascii_digit()
        || matches!(bytes[start - 1], b'_' | b'/' | b'\\' | b'.' | b'@' | b':' | b'\'' | b'-'))
    {
        return None;
    }
    Some((start, &text[start..cursor]))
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
    let idx = lexicon::CANONICAL_CASE
        .binary_search_by(|&(k, _)| k.cmp(lower))
        .ok()?;
    Some(lexicon::CANONICAL_CASE[idx].1)
}

fn lookup_autocorrect(lower: &str) -> Option<&'static str> {
    let idx = lexicon::AUTOCORRECT_PAIRS
        .binary_search_by(|&(k, _)| k.cmp(lower))
        .ok()?;
    Some(lexicon::AUTOCORRECT_PAIRS[idx].1)
}

fn has_lexicon_word(s: &str) -> bool {
    lookup_lexicon_tier(s).is_some()
}

fn has_with_appended(stem: &str, extra: &str) -> bool {
    let mut buf = WordBuf::new();
    buf.push_str(stem) && buf.push_str(extra) && has_lexicon_word(buf.as_str())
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
        // Orthographic guard: avoid passing `"thiss"` / `"boxs"` by checking English -s constraints.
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
    // URLs, emails, paths, code operators, numbers, snake_case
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
        || raw.bytes().any(|b| b.is_ascii_digit() || matches!(b, b'<' | b'>' | b'{' | b'}' | b'[' | b']' | b'=' | b'+' | b'*' | b'&' | b'|' | b'^' | b'%' | b'#' | b'$' | b'~' | b'`'))
    {
        return true;
    }
    // Dotted identifiers / filenames (`main.rs`, `example.com`)
    if raw.contains('.') {
        return true;
    }
    // camelCase / internal PascalCase unless present in known canonical SexOS/brand terms
    let bytes = raw.as_bytes();
    let has_camel_transition = bytes.windows(2).any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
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
        ' ', '\t', '\r', '\n', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}',
        '<', '>', '"', '`', '*', '~',
    ];
    s = s.trim_matches(TRIM_CHARS);
    s = s.trim_matches(|c: char| matches!(c, '\u{201C}' | '\u{201D}' | '\u{2018}' | '\''));
    // Strip trailing sentence dot if not preceded by another dot
    while s.ends_with('.') && !s.ends_with("..") {
        s = &s[..s.len() - 1];
    }
    s
}

fn normalize_ascii_lower(raw: &str) -> Option<WordBuf> {
    let mut out = WordBuf::new();
    for ch in raw.chars() {
        if matches!(ch, '\u{2018}' | '\u{2019}' | '\u{02BC}') {
            if !out.push_byte(b'\'') {
                return None;
            }
            continue;
        }
        if !ch.is_ascii() {
            return None;
        }
        let b = (ch as u8).to_ascii_lowercase();
        if !out.push_byte(b) {
            return None;
        }
    }
    Some(out)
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

fn prev_utf8_boundary(s: &str, mut idx: usize) -> usize {
    if idx == 0 {
        return 0;
    }
    idx -= 1;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn floor_utf8_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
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
#[cfg(target_has_atomic = "8")]
const MAX_BLOCKS: usize = lexicon::LEXICON_COUNT / 64 + MAX_INDEX_LEN + 2;

/// English alphabet indices (a=0..z=25, apostrophe=26), most common first.
#[cfg(target_has_atomic = "8")]
const MOST_COMMON_FIRST: [u8; 27] = [
    4, 18, 0, 8, 14, 17, 13, 19, 11, 3, 2, 20, 12, 15, 24, 7, 6, 1, 5, 10, 21, 22, 25, 23, 9, 16, 26,
];

/// Maps `char_id` (0..=26) to its rank in `MOST_COMMON_FIRST` (0=most common .. 26=rarest).
#[cfg(target_has_atomic = "8")]
const CHAR_TO_FREQ_RANK: [u8; 27] = {
    let mut lut = [0u8; 27];
    let mut r = 0usize;
    while r < 27 {
        lut[MOST_COMMON_FIRST[r] as usize] = r as u8;
        r += 1;
    }
    lut
};

#[cfg(target_has_atomic = "8")]
#[inline]
fn current_max_dist(top3: &Top3, cap_d2: i32, cap_d1: i32, cap_d0: i32) -> usize {
    if top3.count < 3 || top3.scores[2] <= cap_d2 {
        2
    } else if top3.scores[2] <= cap_d1 {
        1
    } else if top3.scores[2] <= cap_d0 {
        0
    } else {
        // Unreachable for any valid dist=0..=2 (sentinel > 2 triggers break).
        usize::MAX
    }
}

#[cfg(target_has_atomic = "8")]
#[inline]
const fn tight_mask_bounds(delta: isize, max_dist: usize) -> (u32, u32) {
    // Given #ins - #del = delta and #ins + #del + #sub + #tr <= max_dist:
    //   rem = |q \ cand| <= #del + #sub <= (max_dist - delta) / 2  (for delta >= 0) or max_dist
    //   add = |cand \ q| <= #ins + #sub <= (max_dist + delta) / 2  (for delta <= 0) or max_dist
    // Exact integer tight bounds for max_dist in {0, 1, 2}:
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

#[cfg(target_has_atomic = "8")]
struct SyncSuggestIndex(core::cell::UnsafeCell<SuggestIndex>);

#[cfg(target_has_atomic = "8")]
unsafe impl Sync for SyncSuggestIndex {}

#[cfg(target_has_atomic = "8")]
struct SuggestIndex {
    len_entry_offsets: [u32; MAX_INDEX_LEN + 2],
    len_block_offsets: [u16; MAX_INDEX_LEN + 2],
    /// `[0..27]` = letter appears >= 1x (most-common first), `[27..54]` = >= 2x (most-common first).
    letter_bits: [[u64; 54]; MAX_BLOCKS],
    entries: [u16; lexicon::LEXICON_COUNT],
}

#[cfg(target_has_atomic = "8")]
const _: () = assert!(lexicon::LEXICON_COUNT <= u16::MAX as usize);

#[cfg(target_has_atomic = "8")]
static SUGGEST_INDEX_STATE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_has_atomic = "8")]
static SUGGEST_INDEX_DATA: SyncSuggestIndex = SyncSuggestIndex(core::cell::UnsafeCell::new(SuggestIndex {
    len_entry_offsets: [0; MAX_INDEX_LEN + 2],
    len_block_offsets: [0; MAX_INDEX_LEN + 2],
    letter_bits: [[0; 54]; MAX_BLOCKS],
    entries: [0; lexicon::LEXICON_COUNT],
}));

#[cfg(target_has_atomic = "8")]
#[inline]
fn suggest_index() -> &'static SuggestIndex {
    use core::sync::atomic::Ordering;
    const UNINIT: u8 = 0;
    const INITING: u8 = 1;
    const READY: u8 = 2;

    if SUGGEST_INDEX_STATE.load(Ordering::Acquire) == READY {
        // SAFETY: state transitioned to READY with Release after exclusive init completed.
        return unsafe { &*SUGGEST_INDEX_DATA.0.get() };
    }
    if SUGGEST_INDEX_STATE
        .compare_exchange(UNINIT, INITING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        // SAFETY: CAS winner holds exclusive access while state == INITING.
        unsafe {
            let idx = &mut *SUGGEST_INDEX_DATA.0.get();
            init_suggest_index(idx);
        }
        SUGGEST_INDEX_STATE.store(READY, Ordering::Release);
    } else {
        while SUGGEST_INDEX_STATE.load(Ordering::Acquire) != READY {
            core::hint::spin_loop();
        }
    }
    // SAFETY: state is now READY.
    unsafe { &*SUGGEST_INDEX_DATA.0.get() }
}

#[cfg(target_has_atomic = "8")]
fn init_suggest_index(idx: &mut SuggestIndex) {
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
    debug_assert!((b_acc as usize) <= MAX_BLOCKS);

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
}

/// Optimal String Alignment (restricted Damerau-Levenshtein) bounded by `max_dist`.
pub fn damerau_levenshtein(a: &[u8], b: &[u8]) -> usize {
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

/// Banded early-exit OSA Damerau-Levenshtein distance.
/// Returns the exact `damerau_levenshtein(a, b)` when `<= max_dist`,
/// or `max_dist + 1` whenever the true distance exceeds `max_dist`.
#[inline]
pub fn banded_osa(a: &[u8], b: &[u8], max_dist: usize) -> usize {
    const CAP: usize = 32;
    let mut a = &a[..a.len().min(CAP - 1)];
    let mut b = &b[..b.len().min(CAP - 1)];

    if a.len().abs_diff(b.len()) > max_dist {
        return max_dist + 1;
    }

    // Trim common prefix and suffix (invariant under OSA distance).
    let mut prefix = 0usize;
    let min_len = a.len().min(b.len());
    while prefix < min_len && a[prefix] == b[prefix] {
        prefix += 1;
    }
    a = &a[prefix..];
    b = &b[prefix..];

    let mut n = a.len();
    let mut m = b.len();
    while n > 0 && m > 0 && a[n - 1] == b[m - 1] {
        n -= 1;
        m -= 1;
    }
    a = &a[..n];
    b = &b[..m];

    if n == 0 {
        return if m <= max_dist { m } else { max_dist + 1 };
    }
    if m == 0 {
        return if n <= max_dist { n } else { max_dist + 1 };
    }
    if n == 1 && m == 1 {
        return usize::from(a[0] != b[0]);
    }
    if n == 2 && m == 2 && a[0] == b[1] && a[1] == b[0] {
        return if 1 <= max_dist { 1 } else { max_dist + 1 };
    }
    if max_dist == 0 {
        return 1;
    }
    if max_dist == 1 {
        // After prefix/suffix trim, dist == 1 requires a pure ins/del/sub (handled above) or adj transposition (handled above).
        if n == 1 && m == 2 {
            return if a[0] == b[0] || a[0] == b[1] { 1 } else { 2 };
        }
        if n == 2 && m == 1 {
            return if b[0] == a[0] || b[0] == a[1] { 1 } else { 2 };
        }
        return 2;
    }

    let inf = (max_dist.min(254) + 1) as u8;
    let mut rows = [[inf; CAP]; 3];
    let mut r2 = 0usize;
    let mut r1 = 1usize;
    let mut r0 = 2usize;
    let init_hi = max_dist.min(m);
    for j in 0..=init_hi {
        rows[r1][j] = j as u8;
    }

    for i in 1..=n {
        let j_start = i.saturating_sub(max_dist).max(1);
        let j_end = (i + max_dist).min(m);
        rows[r0][j_start - 1] = if j_start == 1 { i as u8 } else { inf };
        let mut row_min = rows[r0][j_start - 1];
        let ai = a[i - 1];
        let ai_prev = if i > 1 { a[i - 2] } else { 0 };

        for j in j_start..=j_end {
            let bj = b[j - 1];
            let cost = u8::from(ai != bj);
            let mut best = (rows[r1][j] + 1)
                .min(rows[r0][j - 1] + 1)
                .min(rows[r1][j - 1] + cost);
            if i > 1 && j > 1 && ai == b[j - 2] && ai_prev == bj {
                best = best.min(rows[r2][j - 2] + cost);
            }
            rows[r0][j] = best;
            if best < row_min {
                row_min = best;
            }
        }
        if j_end < m {
            rows[r0][j_end + 1] = inf;
        }
        if row_min > max_dist as u8 {
            return max_dist + 1;
        }
        let next_r0 = r2;
        r2 = r1;
        r1 = r0;
        r0 = next_r0;
    }

    let d = rows[r1][m] as usize;
    if d <= max_dist { d } else { max_dist + 1 }
}

struct Top3 {
    words: [WordBuf; 3],
    scores: [i32; 3],
    orders: [u32; 3],
    count: usize,
}

impl Top3 {
    #[inline]
    const fn new() -> Self {
        Self {
            words: [WordBuf::new(); 3],
            scores: [i32::MIN; 3],
            orders: [u32::MAX; 3],
            count: 0,
        }
    }

    #[inline]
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

#[inline]
fn is_better_rank(score: i32, order: u32, best_score: i32, best_order: u32) -> bool {
    score > best_score || (score == best_score && order < best_order)
}

#[inline]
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
    let phonetic_bonus = if q_max_phonetic > 0 {
        phonetic_similarity_bonus(q, cand)
    } else {
        0
    };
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
    if (q.starts_with(b"f") && cand.starts_with(b"ph")) || (q.starts_with(b"ph") && cand.starts_with(b"f")) {
        return 14_000;
    }
    if (q.starts_with(b"n") && cand.starts_with(b"kn")) || (q.starts_with(b"r") && cand.starts_with(b"wr")) {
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
    // Preserve explicit canonical uppercase starts like `"I'm"` / `"I've"`.
    if repl.starts_with('I') {
        return WordBuf::from_str(repl).unwrap_or_default();
    }
    let alpha_count = orig.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    let all_upper = alpha_count >= 2 && orig.bytes().filter(|b| b.is_ascii_alphabetic()).all(|b| b.is_ascii_uppercase());
    let first_upper = orig.bytes().next().is_some_and(|b| b.is_ascii_uppercase());

    let mut out = WordBuf::new();
    if all_upper {
        for b in repl.bytes() {
            out.push_byte(b.to_ascii_uppercase());
        }
        return out;
    }
    if first_upper {
        for (i, b) in repl.bytes().enumerate() {
            out.push_byte(if i == 0 { b.to_ascii_uppercase() } else { b });
        }
        return out;
    }
    let _ = out.push_str(repl);
    out
}

fn format_prediction_suffix(prefix: &str, suffix_lower: &str, suffix_canon: &str) -> Option<WordBuf> {
    let all_upper = prefix.len() >= 2 && prefix.bytes().all(|b| b.is_ascii_uppercase());
    let first_upper = prefix.bytes().next().is_some_and(|b| b.is_ascii_uppercase());
    let mut out = WordBuf::new();
    if all_upper {
        for b in suffix_lower.bytes() {
            out.push_byte(b.to_ascii_uppercase());
        }
    } else if first_upper {
        out.push_str(suffix_canon);
    } else {
        out.push_str(suffix_lower);
    }
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests;
