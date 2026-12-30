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

    #[inline]
    pub fn as_str(&self) -> &str {
        // Every constructor only copies valid UTF-8 byte slices.
        core::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> bool {
        let idx = self.len as usize;
        if idx >= MAX_WORD_BYTES {
            return false;
        }
        self.buf[idx] = b;
        self.len += 1;
        true
    }

    #[inline]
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

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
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
        if norm.is_empty() || self.contains_norm_bytes(norm.as_bytes()) {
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

    #[inline]
    pub fn contains(&self, word: &str) -> bool {
        if self.count == 0 {
            return false;
        }
        let Some(norm) = normalize_ascii_lower(word) else { return false };
        !norm.is_empty() && self.contains_norm_bytes(norm.as_bytes())
    }

    #[inline]
    fn contains_norm_bytes(&self, lower: &[u8]) -> bool {
        let count = self.count;
        if count == 0 {
            return false;
        }
        let head = self.head;
        let len = lower.len();
        for i in 0..count {
            let slot = &self.slots[(head + i) % N];
            if slot.len as usize == len && &slot.buf[..len] == lower {
                return true;
            }
        }
        false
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
        if self.learned.is_empty() && self.ignored.is_empty() {
            return false;
        }
        let trimmed = strip_edge_punct(word);
        let Some(norm) = normalize_ascii_lower(trimmed) else { return false };
        if norm.is_empty() {
            return false;
        }
        let bytes = norm.as_bytes();
        self.learned.contains_norm_bytes(bytes) || self.ignored.contains_norm_bytes(bytes)
    }

    /// Returns `true` if `raw` is spelled validly or should be skipped (URLs, code, numbers, etc.).
    pub fn check_word(&self, raw: &str) -> bool {
        let trimmed = strip_edge_punct(raw);
        if trimmed.is_empty() || trimmed.len() > 40 {
            return true;
        }
        let mut lower_buf = [0u8; MAX_WORD_BYTES];
        let Some(info) = analyze_and_lower(trimmed, &mut lower_buf) else {
            // Skipped (URL, path, code, digits, dotted ident) or non-ASCII / >MAX_WORD_BYTES.
            return true;
        };
        if info.len < 2 {
            return true;
        }
        let lower_bytes = &lower_buf[..info.len];

        // camelCase / internal PascalCase is skipped unless present in the lexicon.
        if info.has_camel {
            if lookup_lexicon_tier_bytes(lower_bytes).is_none() {
                return true;
            }
            // Known lexicon word: only false if it is also an unignored autocorrect entry.
            if self.learned.contains_norm_bytes(lower_bytes)
                || self.ignored.contains_norm_bytes(lower_bytes)
            {
                return true;
            }
            return lookup_autocorrect_bytes(lower_bytes).is_none();
        }

        if self.learned.contains_norm_bytes(lower_bytes)
            || self.ignored.contains_norm_bytes(lower_bytes)
        {
            return true;
        }
        if lookup_autocorrect_bytes(lower_bytes).is_some() {
            return false;
        }
        if info.is_acronym {
            return true;
        }
        self.check_normalized_bytes(lower_bytes)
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
        let q = lower_buf.as_bytes();
        let q_len = q.len();
        let q_mask = char_mask(q);
        let q_max_phonetic = max_phonetic_bonus(q);

        let mut top3 = Top3::new();

        // High-confidence typo table entry gets priority boost (order 0).
        if let Some(auto) = lookup_autocorrect_bytes(q) {
            top3.push(trimmed, auto, 90_000, 0);
        }

        // User learned words can also be suggested (orders 1..).
        if !self.learned.is_empty() {
            for (i, lw) in self.learned.iter().enumerate() {
                if let Some(score) =
                    score_candidate_fast(q, q_mask, lw.as_bytes(), 230, true, 2, q_max_phonetic)
                {
                    top3.push(trimmed, lw, score, 1 + i as u32);
                }
            }
        }

        #[cfg(target_has_atomic = "8")]
        {
            let lex = lexicon_index();
            let entries = lexicon::LEXICON_ENTRIES;
            if q_len <= lex.max_lex_len as usize + 2 {
                let ie_ei_cap = if contains_pair(q, b"ie") || contains_pair(q, b"ei") {
                    1_500
                } else {
                    0
                };

                // Pass 0: evaluate any high-bonus phonetic prefix slice (`f` <-> `ph`, `n` -> `kn`, `r` -> `wr`).
                // After Pass 0, no unvisited lexicon word can exceed `ie_ei_cap` phonetic bonus.
                if q_max_phonetic >= 10_000 {
                    let range = if q.starts_with(b"ph") {
                        lex.phonetic_ranges[1]
                    } else if q.starts_with(b"f") {
                        lex.phonetic_ranges[0]
                    } else if q.starts_with(b"n") {
                        lex.phonetic_ranges[2]
                    } else {
                        lex.phonetic_ranges[3]
                    };
                    let start = range.0 as usize;
                    let end = range.1 as usize;
                    for orig_idx in start..end {
                        let (cand, tier) = entry_word_tier(entries[orig_idx]);
                        let cb = cand.as_bytes();
                        if q_len.abs_diff(cb.len()) > 2 {
                            continue;
                        }
                        let dist = banded_osa(q, cb, 2);
                        if dist > 2 {
                            continue;
                        }
                        let mut score = (3 - dist as i32) * 10_000
                            + (tier as i32) * 25
                            + phonetic_similarity_bonus(q, cb);
                        if q.first() == cb.first() {
                            score += 350;
                        }
                        if q_len == cb.len() {
                            score += 120;
                        }
                        top3.push(trimmed, cand, score, 1_000 + orig_idx as u32);
                    }
                }

                // Pass 1: Zobrist-hashed exact dist == 0 and dist == 1 neighborhood via L1 Bloom + O(1) hash table.
                // For very long queries (>= 16 chars), length buckets are tiny (<= 10 blocks total),
                // so skip the O(27*L) substitution/insertion probes and let the bit-sliced scan handle them.
                let d1_complete = q_len < 16;
                if d1_complete {
                    probe_dist_le_1(lex, trimmed, q, q_max_phonetic, &mut top3);
                } else {
                    probe_dist_0(lex, trimmed, q, q_max_phonetic, &mut top3);
                }

                // Check if any remaining candidate can still beat top3[2].
                let rem_dist_base = if d1_complete { 10_000 } else { 20_000 };
                let hi_cap = rem_dist_base + 255 * 25 + ie_ei_cap + 350 + 120;
                if top3.count < 3 || top3.scores[2] <= hi_cap {
                    let sidx = suggest_index();
                    let base_rem = u32::from((q_mask & (1u32 << 27)) != 0);

                    let mut q_cnt = [0u8; 27];
                    for &b in q {
                        let ch = char_to_id(b);
                        if ch < 27 {
                            let r = CHAR_TO_FREQ_RANK[ch as usize] as usize;
                            if q_cnt[r] < 2 {
                                q_cnt[r] += 1;
                            }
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

                    // Pass 2: High-tier (`tier >= 180`, 2,936 words total) bit-sliced scan.
                    scan_suggest_hi_band(
                        sidx,
                        trimmed,
                        q,
                        q_max_phonetic,
                        ie_ei_cap,
                        rem_dist_base,
                        base_rem,
                        present,
                        absent,
                        &mut top3,
                    );

                    // Pass 3: Low-tier (`tier < 180`, 38,418 words) scan — skipped completely
                    // whenever top3 already beats `max_low_tier`, and otherwise checks
                    // first-char-matching `tier == 20` blocks before skipping the other 25 letters.
                    let lo_cap = rem_dist_base + (sidx.max_low_tier as i32) * 25 + ie_ei_cap + 350 + 120;
                    if top3.count < 3 || top3.scores[2] <= lo_cap {
                        scan_suggest_lo_band(
                            sidx,
                            trimmed,
                            q,
                            q_max_phonetic,
                            ie_ei_cap,
                            rem_dist_base,
                            d1_complete,
                            base_rem,
                            present,
                            absent,
                            &mut top3,
                        );
                    }
                }
            }
        }

        #[cfg(not(target_has_atomic = "8"))]
        {
            let lex_cap_d2 = 10_000 + 255 * 25 + q_max_phonetic + 350 + 120;
            let lex_cap_d1 = 20_000 + 255 * 25 + q_max_phonetic + 350 + 120;
            let lex_cap_d0 = 30_000 + 255 * 25 + q_max_phonetic + 350 + 120;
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
                if let Some(score) = score_candidate_fast(
                    q,
                    q_mask,
                    cand.as_bytes(),
                    tier,
                    false,
                    max_dist,
                    q_max_phonetic,
                ) {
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
        let pb = prefix.as_bytes();
        if pb.len() < 3 || pb.len() >= MAX_WORD_BYTES || !pb.iter().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        let mut lower_buf = [0u8; MAX_WORD_BYTES];
        for (i, &b) in pb.iter().enumerate() {
            lower_buf[i] = b.to_ascii_lowercase();
        }
        let lower_bytes = &lower_buf[..pb.len()];
        let lower = core::str::from_utf8(lower_bytes).ok()?;

        let mut exact_tier: u8 = lookup_lexicon_tier_bytes(lower_bytes).unwrap_or(0);
        let mut best_word: Option<&str> = None;
        let mut best_tier: u8 = 0;
        let mut best_len: usize = usize::MAX;

        // First check user learned words (treated as tier 235).
        if !self.learned.is_empty() {
            for lw in self.learned.iter() {
                let lwb = lw.as_bytes();
                if lwb == lower_bytes {
                    exact_tier = exact_tier.max(235);
                } else if lwb.len() > lower_bytes.len() && lwb.starts_with(lower_bytes) {
                    if 235 > best_tier || (235 == best_tier && lwb.len() < best_len) {
                        best_tier = 235;
                        best_len = lwb.len();
                        best_word = Some(lw);
                    }
                }
            }
        }

        #[cfg(target_has_atomic = "8")]
        {
            let lex = lexicon_index();
            let p2 = (lower_bytes[0] - b'a') as usize * 26 + (lower_bytes[1] - b'a') as usize;
            let start = lex.high_tier_prefix2[p2] as usize;
            let end = lex.high_tier_prefix2[p2 + 1] as usize;
            let slice = &lex.high_tier_entries[start..end];
            let entries = lexicon::LEXICON_ENTRIES;
            let mut pos = slice.partition_point(|&orig| entry_word_tier(entries[orig as usize]).0 < lower);
            while pos < slice.len() {
                let (word, tier) = entry_word_tier(entries[slice[pos] as usize]);
                if !word.as_bytes().starts_with(lower_bytes) {
                    break;
                }
                if word.len() > lower_bytes.len()
                    && (tier > best_tier || (tier == best_tier && word.len() < best_len))
                {
                    best_tier = tier;
                    best_len = word.len();
                    best_word = Some(word);
                }
                pos += 1;
            }
        }

        #[cfg(not(target_has_atomic = "8"))]
        {
            let start = lexicon::LEXICON_ENTRIES.partition_point(|&e| entry_word_tier(e).0 < lower);
            for &entry in &lexicon::LEXICON_ENTRIES[start..] {
                let (word, tier) = entry_word_tier(entry);
                if !word.as_bytes().starts_with(lower_bytes) {
                    break;
                }
                if word.len() == lower_bytes.len() {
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
        }

        let full = best_word?;
        // Avoid distracting suffixes when the typed prefix is already a more common complete word.
        if exact_tier >= best_tier {
            return None;
        }

        let suffix_lower = &full[lower_bytes.len()..];
        if suffix_lower.is_empty() {
            return None;
        }
        let canon = canonical_case(full).unwrap_or(full);
        let suffix_canon = if canon.len() == full.len() {
            &canon[lower_bytes.len()..]
        } else {
            suffix_lower
        };
        format_prediction_suffix(prefix, suffix_lower, suffix_canon)
    }

    /// High-confidence Space-bar autocorrect (respects learned & ignored words).
    pub fn autocorrect_on_space(&self, raw: &str) -> Option<WordBuf> {
        let trimmed = strip_edge_punct(raw);
        if trimmed.is_empty() {
            return None;
        }
        let lower_buf = normalize_ascii_lower(trimmed)?;
        let lower_bytes = lower_buf.as_bytes();
        if self.learned.contains_norm_bytes(lower_bytes)
            || self.ignored.contains_norm_bytes(lower_bytes)
        {
            return None;
        }
        let repl = lookup_autocorrect_bytes(lower_bytes)?;
        let out = format_autocorrect(trimmed, repl);
        if out.as_str() == trimmed { None } else { Some(out) }
    }

    /// Iterates over all misspelled words in `text` for `mode` without heap allocation.
    pub fn scan_misspelled(&self, text: &str, mode: TextMode, mut on_misspelled: impl FnMut(WordSpan)) {
        if !mode.allows_spellcheck() {
            return;
        }
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            while i < len && (BYTE_CLASS[bytes[i] as usize] & BIT_ASCII_WS) != 0 {
                i += 1;
            }
            let chunk_start = i;
            while i < len && (BYTE_CLASS[bytes[i] as usize] & BIT_ASCII_WS) == 0 {
                i += 1;
            }
            if chunk_start == i {
                break;
            }
            let chunk = &text[chunk_start..i];
            if chunk_is_nonprose(chunk.as_bytes()) {
                continue;
            }
            self.scan_chunk_words(chunk, chunk_start, &mut on_misspelled);
        }
    }

    fn scan_chunk_words(&self, chunk: &str, base_offset: usize, on_misspelled: &mut impl FnMut(WordSpan)) {
        let bytes = chunk.as_bytes();
        let len = bytes.len();
        let mut p = 0usize;
        while p < len {
            while p < len {
                let b = bytes[p];
                if b < 0x80 {
                    if (BYTE_CLASS[b as usize] & BIT_SUBTOKEN_START) != 0 {
                        break;
                    }
                    p += 1;
                } else {
                    let Some(ch) = chunk[p..].chars().next() else { break };
                    if ch.is_alphanumeric() || ch == '\u{2019}' {
                        break;
                    }
                    p += ch.len_utf8();
                }
            }
            let start = p;
            while p < len {
                let b = bytes[p];
                if b < 0x80 {
                    if (BYTE_CLASS[b as usize] & BIT_SUBTOKEN_CONT) == 0 {
                        break;
                    }
                    p += 1;
                } else {
                    let Some(ch) = chunk[p..].chars().next() else { break };
                    if !ch.is_alphanumeric() && ch != '\u{2019}' {
                        break;
                    }
                    p += ch.len_utf8();
                }
            }
            let mut end = p;
            // Trim trailing apostrophes/hyphens/dots attached to punctuation like `'word'` or `word.`
            while end > start && matches!(bytes[end - 1], b'\'' | b'-' | b'.') {
                end -= 1;
            }
            while end >= start + 3 && &bytes[end - 3..end] == "\u{2019}".as_bytes() {
                end -= 3;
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

    fn check_normalized_bytes(&self, lower: &[u8]) -> bool {
        if lookup_lexicon_tier_bytes(lower).is_some() {
            return true;
        }
        let len = lower.len();
        // Possessive forms (`friends'`, `friend's`, `user'`)
        if len >= 4 && lower[len - 2] == b'\'' && lower[len - 1] == b's' {
            if self.check_normalized_bytes(&lower[..len - 2]) {
                return true;
            }
        }
        if len >= 4 && lower[len - 2] == b's' && lower[len - 1] == b'\'' {
            if self.check_normalized_bytes(&lower[..len - 2]) {
                return true;
            }
        }
        if len >= 3 && lower[len - 1] == b'\'' {
            if self.check_normalized_bytes(&lower[..len - 1]) {
                return true;
            }
        }
        // Hyphenated compounds (`well-known`, `multi-step`)
        if lower.contains(&b'-') {
            let mut any = false;
            let mut all_ok = true;
            for part in lower.split(|&b| b == b'-') {
                if part.is_empty() {
                    all_ok = false;
                    break;
                }
                any = true;
                if part.len() >= 2 && !self.check_normalized_bytes(part) {
                    all_ok = false;
                    break;
                }
            }
            if any && all_ok {
                return true;
            }
        }
        check_with_suffixes_bytes(lower)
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
        let b = text.as_bytes()[pos];
        if b < 0x80 {
            return (BYTE_CLASS[b as usize] & BIT_SUBTOKEN_START) != 0;
        }
        let Some(ch) = text[pos..].chars().next() else { return false };
        ch.is_alphanumeric() || ch == '\u{2019}'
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
    let bytes = text.as_bytes();
    while start < end && bytes[start] == b'\'' {
        start += 1;
    }
    while end > start && bytes[end - 1] == b'\'' {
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
    if cursor < bytes.len() && (BYTE_CLASS[bytes[cursor] as usize] & BIT_SUBTOKEN_START) != 0 {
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
    if start > 0
        && (bytes[start - 1].is_ascii_digit()
            || matches!(
                bytes[start - 1],
                b'_' | b'/' | b'\\' | b'.' | b'@' | b':' | b'\'' | b'-'
            ))
    {
        return None;
    }
    Some((start, &text[start..cursor]))
}

// ============================================================================
// Byte Classification LUT & Compile-Time O(1) Hash Tables
// ============================================================================

const BIT_TRIM_EDGE: u8 = 1 << 0;
const BIT_SKIP_CHAR: u8 = 1 << 1;
const BIT_SUBTOKEN_START: u8 = 1 << 2;
const BIT_SUBTOKEN_CONT: u8 = 1 << 3;
const BIT_ASCII_WS: u8 = 1 << 4;

const BYTE_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let c = b as u8;
        let mut flags = 0u8;
        if matches!(
            c,
            b' ' | b'\t'
                | b'\r'
                | b'\n'
                | b','
                | b';'
                | b':'
                | b'!'
                | b'?'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'<'
                | b'>'
                | b'"'
                | b'`'
                | b'*'
                | b'~'
        ) {
            flags |= BIT_TRIM_EDGE;
        }
        if c.is_ascii_digit()
            || matches!(
                c,
                b'/' | b'\\'
                    | b'@'
                    | b'_'
                    | b'.'
                    | b'<'
                    | b'>'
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
        {
            flags |= BIT_SKIP_CHAR;
        }
        if c.is_ascii_alphanumeric() || c == b'_' || c == b'\'' {
            flags |= BIT_SUBTOKEN_START | BIT_SUBTOKEN_CONT;
        } else if c == b'-' || c == b'.' {
            flags |= BIT_SUBTOKEN_CONT;
        }
        if matches!(c, b' ' | b'\t' | b'\n' | b'\x0C' | b'\r') {
            flags |= BIT_ASCII_WS;
        }
        t[b] = flags;
        b += 1;
    }
    t
};

#[inline]
const fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

const AUTOCORRECT_HT_CAP: usize = 1024;
const AUTOCORRECT_HT_MASK: usize = AUTOCORRECT_HT_CAP - 1;
const _: () = assert!(lexicon::AUTOCORRECT_PAIRS.len() < 768);

const AUTOCORRECT_HT: [u32; AUTOCORRECT_HT_CAP] = {
    let mut ht = [0u32; AUTOCORRECT_HT_CAP];
    let mut i = 0usize;
    while i < lexicon::AUTOCORRECT_PAIRS.len() {
        let kb = lexicon::AUTOCORRECT_PAIRS[i].0.as_bytes();
        let h = fnv1a_32(kb);
        let tag = ((h >> 16) & 0xFFE0) | ((kb.len() & 0x1F) as u32);
        let mut slot = (h as usize) & AUTOCORRECT_HT_MASK;
        while ht[slot] != 0 {
            slot = (slot + 1) & AUTOCORRECT_HT_MASK;
        }
        ht[slot] = (tag << 16) | ((i + 1) as u32);
        i += 1;
    }
    ht
};

const CANONICAL_HT_CAP: usize = 256;
const CANONICAL_HT_MASK: usize = CANONICAL_HT_CAP - 1;
const _: () = assert!(lexicon::CANONICAL_CASE.len() < 192);

const CANONICAL_HT: [u32; CANONICAL_HT_CAP] = {
    let mut ht = [0u32; CANONICAL_HT_CAP];
    let mut i = 0usize;
    while i < lexicon::CANONICAL_CASE.len() {
        let kb = lexicon::CANONICAL_CASE[i].0.as_bytes();
        let h = fnv1a_32(kb);
        let tag = ((h >> 16) & 0xFFE0) | ((kb.len() & 0x1F) as u32);
        let mut slot = (h as usize) & CANONICAL_HT_MASK;
        while ht[slot] != 0 {
            slot = (slot + 1) & CANONICAL_HT_MASK;
        }
        ht[slot] = (tag << 16) | ((i + 1) as u32);
        i += 1;
    }
    ht
};

#[inline]
fn entry_word_tier(entry: u32) -> (&'static str, u8) {
    let offset = (entry >> 13) as usize;
    let len = ((entry >> 8) & 0x1F) as usize;
    let tier = (entry & 0xFF) as u8;
    (&lexicon::LEXICON_BLOB[offset..offset + len], tier)
}

#[cfg(target_has_atomic = "8")]
#[inline]
const fn entry_tier(entry: u32) -> u8 {
    (entry & 0xFF) as u8
}

#[inline]
fn canonical_case(lower: &str) -> Option<&'static str> {
    let bytes = lower.as_bytes();
    if bytes.is_empty() || bytes.len() > 31 {
        return None;
    }
    let h = fnv1a_32(bytes);
    let want_tag = ((h >> 16) & 0xFFE0) | (bytes.len() as u32);
    let mut slot = (h as usize) & CANONICAL_HT_MASK;
    loop {
        let val = CANONICAL_HT[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let (k, v) = lexicon::CANONICAL_CASE[(val & 0xFFFF) as usize - 1];
            if k.as_bytes() == bytes {
                return Some(v);
            }
        }
        slot = (slot + 1) & CANONICAL_HT_MASK;
    }
}

#[inline]
fn lookup_autocorrect_bytes(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() < 2 || bytes.len() > 31 {
        return None;
    }
    let h = fnv1a_32(bytes);
    let want_tag = ((h >> 16) & 0xFFE0) | (bytes.len() as u32);
    let mut slot = (h as usize) & AUTOCORRECT_HT_MASK;
    loop {
        let val = AUTOCORRECT_HT[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let (k, v) = lexicon::AUTOCORRECT_PAIRS[(val & 0xFFFF) as usize - 1];
            if k.as_bytes() == bytes {
                return Some(v);
            }
        }
        slot = (slot + 1) & AUTOCORRECT_HT_MASK;
    }
}

#[cfg(test)]
#[inline]
fn lookup_autocorrect(lower: &str) -> Option<&'static str> {
    lookup_autocorrect_bytes(lower.as_bytes())
}

// ============================================================================
// Zobrist Hashing, L1 Blocked Bloom Filter & O(1) Lexicon Hash Table
// ============================================================================

const MAX_INDEX_LEN: usize = 31;

#[cfg(target_has_atomic = "8")]
#[inline]
const fn char_to_id(b: u8) -> u8 {
    if b >= b'a' && b <= b'z' {
        b - b'a'
    } else if b == b'\'' {
        26
    } else {
        27
    }
}

#[cfg(target_has_atomic = "8")]
const ID_TO_BYTE: [u8; 27] = [
    b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i', b'j', b'k', b'l', b'm',
    b'n', b'o', b'p', b'q', b'r', b's', b't', b'u', b'v', b'w', b'x', b'y', b'z',
    b'\'',
];

#[cfg(target_has_atomic = "8")]
const fn splitmix32(mut x: u32) -> (u32, u32) {
    x = x.wrapping_add(0x9E37_79B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    (x, z ^ (z >> 16))
}

#[cfg(target_has_atomic = "8")]
const ZOBRIST_TABLES: ([[u32; 27]; 32], [u32; 33]) = {
    let mut seed = 0x5E50_5E11u32;
    let mut z = [[0u32; 27]; 32];
    let mut pos = 0usize;
    while pos < 32 {
        let mut ch = 0usize;
        while ch < 27 {
            let (ns, v) = splitmix32(seed);
            seed = ns;
            z[pos][ch] = v;
            ch += 1;
        }
        pos += 1;
    }
    let mut len_salt = [0u32; 33];
    let mut l = 0usize;
    while l < 33 {
        let (ns, v) = splitmix32(seed);
        seed = ns;
        len_salt[l] = v;
        l += 1;
    }
    (z, len_salt)
};

#[cfg(target_has_atomic = "8")]
const ZOBRIST: [[u32; 27]; 32] = ZOBRIST_TABLES.0;
#[cfg(target_has_atomic = "8")]
const LEN_SALT: [u32; 33] = ZOBRIST_TABLES.1;

#[cfg(target_has_atomic = "8")]
const LEX_HT_CAP: usize = 65536;
#[cfg(target_has_atomic = "8")]
const LEX_HT_MASK: usize = LEX_HT_CAP - 1;
#[cfg(target_has_atomic = "8")]
const BLOOM_WORDS: usize = 8192;
#[cfg(target_has_atomic = "8")]
const BLOOM_MASK: u32 = (BLOOM_WORDS - 1) as u32;
#[cfg(target_has_atomic = "8")]
const MAX_HIGH_TIER: usize = 4096;

#[cfg(target_has_atomic = "8")]
const _: () = assert!(lexicon::LEXICON_COUNT <= u16::MAX as usize);
#[cfg(target_has_atomic = "8")]
const _: () = assert!(lexicon::LEXICON_COUNT < LEX_HT_CAP - 8192);

#[cfg(target_has_atomic = "8")]
struct SyncLexiconIndex(core::cell::UnsafeCell<LexiconIndex>);

#[cfg(target_has_atomic = "8")]
unsafe impl Sync for SyncLexiconIndex {}

#[cfg(target_has_atomic = "8")]
struct LexiconIndex {
    /// 64 KiB L1-resident blocked 3-bit Bloom filter keyed by Zobrist hash.
    bloom: [u64; BLOOM_WORDS],
    /// 256 KiB O(1) open-addressing hash table: `0` = empty, else `(tag16 << 16) | (orig_idx + 1)`.
    hash_table: [u32; LEX_HT_CAP],
    /// Sorted `orig_idx` of all `tier >= 180` words starting with two ASCII letters (for `predict_completion`).
    high_tier_entries: [u16; MAX_HIGH_TIER],
    /// Prefix-2 range offsets into `high_tier_entries` indexed by `(b0 - 'a') * 26 + (b1 - 'a')`.
    high_tier_prefix2: [u16; 26 * 26 + 1],
    /// Exact `[start, end)` ranges in `LEXICON_ENTRIES` for `"ph"`, `"f"`, `"kn"`, `"wr"`.
    phonetic_ranges: [(u16, u16); 4],
    min_lex_len: u8,
    max_lex_len: u8,
}

#[cfg(target_has_atomic = "8")]
static LEXICON_INDEX_STATE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_has_atomic = "8")]
static LEXICON_INDEX_DATA: SyncLexiconIndex = SyncLexiconIndex(core::cell::UnsafeCell::new(LexiconIndex {
    bloom: [0; BLOOM_WORDS],
    hash_table: [0; LEX_HT_CAP],
    high_tier_entries: [0; MAX_HIGH_TIER],
    high_tier_prefix2: [0; 26 * 26 + 1],
    phonetic_ranges: [(0, 0); 4],
    min_lex_len: 2,
    max_lex_len: 23,
}));

#[cfg(target_has_atomic = "8")]
#[inline]
fn lexicon_index() -> &'static LexiconIndex {
    use core::sync::atomic::Ordering;
    const UNINIT: u8 = 0;
    const INITING: u8 = 1;
    const READY: u8 = 2;

    if LEXICON_INDEX_STATE.load(Ordering::Acquire) == READY {
        // SAFETY: state transitioned to READY with Release after exclusive init completed.
        return unsafe { &*LEXICON_INDEX_DATA.0.get() };
    }
    if LEXICON_INDEX_STATE
        .compare_exchange(UNINIT, INITING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        // SAFETY: CAS winner holds exclusive access while state == INITING.
        unsafe {
            let idx = &mut *LEXICON_INDEX_DATA.0.get();
            init_lexicon_index(idx);
        }
        LEXICON_INDEX_STATE.store(READY, Ordering::Release);
    } else {
        while LEXICON_INDEX_STATE.load(Ordering::Acquire) != READY {
            core::hint::spin_loop();
        }
    }
    // SAFETY: state is now READY.
    unsafe { &*LEXICON_INDEX_DATA.0.get() }
}

#[cfg(target_has_atomic = "8")]
#[inline]
fn bloom_test(bloom: &[u64; BLOOM_WORDS], h: u32) -> bool {
    let wi = (h & BLOOM_MASK) as usize;
    let mask = (1u64 << ((h >> 13) & 63))
        | (1u64 << ((h >> 19) & 63))
        | (1u64 << ((h >> 25) & 63));
    (bloom[wi] & mask) == mask
}

#[cfg(target_has_atomic = "8")]
#[inline]
fn bloom_insert(bloom: &mut [u64; BLOOM_WORDS], h: u32) {
    let wi = (h & BLOOM_MASK) as usize;
    let mask = (1u64 << ((h >> 13) & 63))
        | (1u64 << ((h >> 19) & 63))
        | (1u64 << ((h >> 25) & 63));
    bloom[wi] |= mask;
}

#[cfg(target_has_atomic = "8")]
fn init_lexicon_index(idx: &mut LexiconIndex) {
    let entries = lexicon::LEXICON_ENTRIES;
    let mut min_len = 31usize;
    let mut max_len = 0usize;
    let mut hi_count = 0usize;
    let mut p2_counts = [0u16; 26 * 26];

    for (orig_idx, &entry) in entries.iter().enumerate() {
        let (word, tier) = entry_word_tier(entry);
        let wb = word.as_bytes();
        let len = wb.len();
        if len < min_len {
            min_len = len;
        }
        if len > max_len {
            max_len = len;
        }

        if len <= MAX_INDEX_LEN {
            let mut h = LEN_SALT[len];
            let mut valid = true;
            for (i, &b) in wb.iter().enumerate() {
                let cid = char_to_id(b);
                if cid >= 27 {
                    valid = false;
                    break;
                }
                h ^= ZOBRIST[i][cid as usize];
            }
            if valid {
                bloom_insert(&mut idx.bloom, h);
                let tag = ((h >> 16) & 0xFFE0) | (len as u32);
                let mut slot = (h as usize) & LEX_HT_MASK;
                while idx.hash_table[slot] != 0 {
                    slot = (slot + 1) & LEX_HT_MASK;
                }
                idx.hash_table[slot] = (tag << 16) | ((orig_idx + 1) as u32);
            }
        }

        if tier >= 180
            && len >= 2
            && wb[0].is_ascii_lowercase()
            && wb[1].is_ascii_lowercase()
            && hi_count < MAX_HIGH_TIER
        {
            idx.high_tier_entries[hi_count] = orig_idx as u16;
            hi_count += 1;
            let p2 = (wb[0] - b'a') as usize * 26 + (wb[1] - b'a') as usize;
            p2_counts[p2] += 1;
        }
    }

    let mut acc = 0u16;
    for p2 in 0..(26 * 26) {
        idx.high_tier_prefix2[p2] = acc;
        acc += p2_counts[p2];
    }
    idx.high_tier_prefix2[26 * 26] = acc;

    // Precompute sorted ranges for `"ph"`, `"f"`, `"kn"`, `"wr"`.
    const PREFIXES: [&str; 4] = ["ph", "f", "kn", "wr"];
    for (k, &pref) in PREFIXES.iter().enumerate() {
        let start = entries.partition_point(|&e| entry_word_tier(e).0 < pref);
        let mut end = start;
        while end < entries.len() && entry_word_tier(entries[end]).0.starts_with(pref) {
            end += 1;
        }
        idx.phonetic_ranges[k] = (start as u16, end as u16);
    }

    idx.min_lex_len = min_len as u8;
    idx.max_lex_len = max_len as u8;
}

#[cfg(target_has_atomic = "8")]
#[inline]
fn lookup_lexicon_idx_tier(bytes: &[u8]) -> Option<(usize, u8)> {
    let len = bytes.len();
    if len < 2 || len > MAX_INDEX_LEN {
        return None;
    }
    let mut h = LEN_SALT[len];
    for (i, &b) in bytes.iter().enumerate() {
        let cid = char_to_id(b);
        if cid >= 27 {
            return None;
        }
        h ^= ZOBRIST[i][cid as usize];
    }
    let idx = lexicon_index();
    if !bloom_test(&idx.bloom, h) {
        return None;
    }
    let want_tag = ((h >> 16) & 0xFFE0) | (len as u32);
    let mut slot = (h as usize) & LEX_HT_MASK;
    loop {
        let val = idx.hash_table[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let orig_idx = (val & 0xFFFF) as usize - 1;
            let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
            if w.as_bytes() == bytes {
                return Some((orig_idx, tier));
            }
        }
        slot = (slot + 1) & LEX_HT_MASK;
    }
}

#[inline]
fn lookup_lexicon_tier_bytes(bytes: &[u8]) -> Option<u8> {
    #[cfg(target_has_atomic = "8")]
    {
        lookup_lexicon_idx_tier(bytes).map(|(_, tier)| tier)
    }
    #[cfg(not(target_has_atomic = "8"))]
    {
        let s = core::str::from_utf8(bytes).ok()?;
        let idx = lexicon::LEXICON_ENTRIES
            .binary_search_by(|&e| entry_word_tier(e).0.cmp(s))
            .ok()?;
        Some(entry_word_tier(lexicon::LEXICON_ENTRIES[idx]).1)
    }
}

#[inline]
fn has_lexicon_bytes(bytes: &[u8]) -> bool {
    lookup_lexicon_tier_bytes(bytes).is_some()
}

#[inline]
fn has_with_appended_bytes(stem: &[u8], extra: &[u8]) -> bool {
    let total = stem.len() + extra.len();
    if total > MAX_INDEX_LEN {
        return false;
    }
    let mut buf = [0u8; MAX_INDEX_LEN];
    buf[..stem.len()].copy_from_slice(stem);
    buf[stem.len()..total].copy_from_slice(extra);
    has_lexicon_bytes(&buf[..total])
}

#[inline]
fn undouble_and_lookup_bytes(stem: &[u8]) -> bool {
    let len = stem.len();
    len >= 3 && stem[len - 1] == stem[len - 2] && has_lexicon_bytes(&stem[..len - 1])
}

fn check_with_suffixes_bytes(w: &[u8]) -> bool {
    let len = w.len();
    if len < 4 {
        return false;
    }
    // Jump directly by final byte: 19 of 26 letters cannot end any supported English inflection.
    match w[len - 1] {
        b's' => {
            if len >= 5 && &w[len - 3..] == b"ies" && has_with_appended_bytes(&w[..len - 3], b"y") {
                return true;
            }
            if len >= 5
                && &w[len - 3..] == b"ves"
                && (has_with_appended_bytes(&w[..len - 3], b"f")
                    || has_with_appended_bytes(&w[..len - 3], b"fe"))
            {
                return true;
            }
            if len >= 4 && &w[len - 2..] == b"es" {
                let stem = &w[..len - 2];
                let sl = stem.len();
                let last = stem[sl - 1];
                let sibilant_or_o = matches!(last, b's' | b'x' | b'z' | b'o')
                    || (sl >= 2 && last == b'h' && matches!(stem[sl - 2], b'c' | b's'));
                if sibilant_or_o && has_lexicon_bytes(stem) {
                    return true;
                }
            }
            // Orthographic guard: avoid passing `"thiss"` / `"boxs"` by checking English -s constraints.
            let stem = &w[..len - 1];
            let sl = stem.len();
            let last = stem[sl - 1];
            let bad_s = matches!(last, b's' | b'x' | b'z')
                || (sl >= 2 && last == b'h' && matches!(stem[sl - 2], b'c' | b's'));
            if !bad_s && has_lexicon_bytes(stem) {
                return true;
            }
            if len >= 7 && &w[len - 5..] == b"iness" && has_with_appended_bytes(&w[..len - 5], b"y") {
                return true;
            }
            if len > 6 && &w[len - 4..] == b"ness" && has_lexicon_bytes(&w[..len - 4]) {
                return true;
            }
            false
        }
        b'd' => {
            if len >= 5 && &w[len - 3..] == b"ied" && has_with_appended_bytes(&w[..len - 3], b"y") {
                return true;
            }
            if len > 4 && &w[len - 2..] == b"ed" {
                let stem = &w[..len - 2];
                if has_lexicon_bytes(stem)
                    || has_with_appended_bytes(stem, b"e")
                    || undouble_and_lookup_bytes(stem)
                {
                    return true;
                }
            }
            false
        }
        b'g' => {
            if len >= 5 && &w[len - 4..] == b"ying" && has_with_appended_bytes(&w[..len - 4], b"ie") {
                return true;
            }
            if len > 5 && &w[len - 3..] == b"ing" {
                let stem = &w[..len - 3];
                if has_lexicon_bytes(stem)
                    || has_with_appended_bytes(stem, b"e")
                    || undouble_and_lookup_bytes(stem)
                {
                    return true;
                }
            }
            false
        }
        b'r' => {
            if len >= 5 && &w[len - 3..] == b"ier" && has_with_appended_bytes(&w[..len - 3], b"y") {
                return true;
            }
            if len > 4 && &w[len - 2..] == b"er" {
                let stem = &w[..len - 2];
                if has_lexicon_bytes(stem)
                    || has_with_appended_bytes(stem, b"e")
                    || undouble_and_lookup_bytes(stem)
                {
                    return true;
                }
            }
            false
        }
        b't' => {
            if len >= 6 && &w[len - 4..] == b"iest" && has_with_appended_bytes(&w[..len - 4], b"y") {
                return true;
            }
            if len > 5 && &w[len - 3..] == b"est" {
                let stem = &w[..len - 3];
                if has_lexicon_bytes(stem)
                    || has_with_appended_bytes(stem, b"e")
                    || undouble_and_lookup_bytes(stem)
                {
                    return true;
                }
            }
            if len > 6 && &w[len - 4..] == b"ment" && has_lexicon_bytes(&w[..len - 4]) {
                return true;
            }
            false
        }
        b'y' => {
            if len >= 5 && &w[len - 3..] == b"ily" && has_with_appended_bytes(&w[..len - 3], b"y") {
                return true;
            }
            if len >= 5 && &w[len - 3..] == b"bly" && has_with_appended_bytes(&w[..len - 3], b"ble") {
                return true;
            }
            if len >= 6 && &w[len - 4..] == b"ally" {
                let stem = &w[..len - 4];
                if has_lexicon_bytes(stem) || has_with_appended_bytes(stem, b"al") {
                    return true;
                }
            }
            if len > 4 && &w[len - 2..] == b"ly" && has_lexicon_bytes(&w[..len - 2]) {
                return true;
            }
            false
        }
        b'e' => {
            if len > 6 && &w[len - 4..] == b"able" {
                let stem = &w[..len - 4];
                if has_lexicon_bytes(stem) || has_with_appended_bytes(stem, b"e") {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

struct AnalyzedWord {
    len: usize,
    has_camel: bool,
    is_acronym: bool,
}

/// Single-pass fusion of `should_skip_token` + `normalize_ascii_lower` + `is_all_caps_acronym`.
/// Returns `None` if the token should be skipped (URL/code/digits/dotted) or is non-ASCII / too long.
#[inline]
fn analyze_and_lower(trimmed: &str, out: &mut [u8; MAX_WORD_BYTES]) -> Option<AnalyzedWord> {
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    // `mailto:` starts with ASCII `mailto:` (skip check preserved).
    if len >= 7 && bytes[0] == b'm' && &bytes[..7] == b"mailto:" {
        return None;
    }

    let mut out_len = 0usize;
    let mut has_camel = false;
    let mut prev_lower = false;
    let mut prev_colon = false;
    let mut upper_count = 0usize;
    let mut any_lower = false;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if (BYTE_CLASS[b as usize] & BIT_SKIP_CHAR) != 0 {
                return None;
            }
            if b == b':' {
                if prev_colon {
                    return None;
                }
                prev_colon = true;
                prev_lower = false;
            } else {
                prev_colon = false;
                if b >= b'A' && b <= b'Z' {
                    if prev_lower {
                        has_camel = true;
                    }
                    upper_count += 1;
                    prev_lower = false;
                    if out_len >= MAX_WORD_BYTES {
                        return None;
                    }
                    out[out_len] = b + 32;
                    out_len += 1;
                    i += 1;
                    continue;
                } else if b >= b'a' && b <= b'z' {
                    any_lower = true;
                    prev_lower = true;
                } else {
                    prev_lower = false;
                }
            }
            if out_len >= MAX_WORD_BYTES {
                return None;
            }
            out[out_len] = b;
            out_len += 1;
            i += 1;
        } else {
            prev_colon = false;
            prev_lower = false;
            // Smart apostrophes: U+2018 (E2 80 98), U+2019 (E2 80 99), U+02BC (CA BC).
            if b == 0xE2 && i + 2 < len && bytes[i + 1] == 0x80 && matches!(bytes[i + 2], 0x98 | 0x99) {
                if out_len >= MAX_WORD_BYTES {
                    return None;
                }
                out[out_len] = b'\'';
                out_len += 1;
                i += 3;
            } else if b == 0xCA && i + 1 < len && bytes[i + 1] == 0xBC {
                if out_len >= MAX_WORD_BYTES {
                    return None;
                }
                out[out_len] = b'\'';
                out_len += 1;
                i += 2;
            } else {
                return None;
            }
        }
    }

    Some(AnalyzedWord {
        len: out_len,
        has_camel,
        is_acronym: !any_lower && (2..=6).contains(&upper_count),
    })
}

#[inline]
fn chunk_is_nonprose(bytes: &[u8]) -> bool {
    let len = bytes.len();
    if len == 0 {
        return true;
    }
    if bytes[0] == b'/'
        || (len >= 2 && bytes[0] == b'~' && bytes[1] == b'/')
        || (len >= 4 && &bytes[..4] == b"www.")
        || (len >= 7 && &bytes[..7] == b"mailto:")
    {
        return true;
    }
    let mut has_at = false;
    let mut has_dot = false;
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'@' {
            has_at = true;
            if has_dot {
                return true;
            }
        } else if b == b'.' {
            has_dot = true;
            if has_at {
                return true;
            }
        } else if b == b':' && i + 2 < len && bytes[i + 1] == b'/' && bytes[i + 2] == b'/' {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn strip_edge_punct(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut end = bytes.len();

    // Stage 1: trim ASCII `TRIM_CHARS`.
    while start < end && (BYTE_CLASS[bytes[start] as usize] & BIT_TRIM_EDGE) != 0 {
        start += 1;
    }
    while end > start && (BYTE_CLASS[bytes[end - 1] as usize] & BIT_TRIM_EDGE) != 0 {
        end -= 1;
    }

    // Stage 2: trim straight single quote and UTF-8 curly quotes U+201C/U+201D/U+2018.
    while start < end {
        let b = bytes[start];
        if b == b'\'' {
            start += 1;
        } else if b == 0xE2
            && start + 2 < end
            && bytes[start + 1] == 0x80
            && matches!(bytes[start + 2], 0x98 | 0x9C | 0x9D)
        {
            start += 3;
        } else {
            break;
        }
    }
    while end > start {
        let b = bytes[end - 1];
        if b == b'\'' {
            end -= 1;
        } else if end >= start + 3
            && bytes[end - 3] == 0xE2
            && bytes[end - 2] == 0x80
            && matches!(b, 0x98 | 0x9C | 0x9D)
        {
            end -= 3;
        } else {
            break;
        }
    }

    // Stage 3: strip trailing sentence dot if not preceded by another dot.
    while end > start && bytes[end - 1] == b'.' && !(end >= start + 2 && bytes[end - 2] == b'.') {
        end -= 1;
    }

    &s[start..end]
}

#[inline]
fn normalize_ascii_lower(raw: &str) -> Option<WordBuf> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut buf = [0u8; MAX_WORD_BYTES];
    let mut out_len = 0usize;
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if out_len >= MAX_WORD_BYTES {
                return None;
            }
            buf[out_len] = b.to_ascii_lowercase();
            out_len += 1;
            i += 1;
        } else if b == 0xE2 && i + 2 < len && bytes[i + 1] == 0x80 && matches!(bytes[i + 2], 0x98 | 0x99) {
            if out_len >= MAX_WORD_BYTES {
                return None;
            }
            buf[out_len] = b'\'';
            out_len += 1;
            i += 3;
        } else if b == 0xCA && i + 1 < len && bytes[i + 1] == 0xBC {
            if out_len >= MAX_WORD_BYTES {
                return None;
            }
            buf[out_len] = b'\'';
            out_len += 1;
            i += 2;
        } else {
            return None;
        }
    }
    Some(WordBuf { buf, len: out_len as u8 })
}

fn next_utf8_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    if s.as_bytes()[idx] < 0x80 {
        return idx + 1;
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

// ============================================================================
// Zobrist Dist <= 1 Exact Neighborhood Prober
// ============================================================================

#[cfg(target_has_atomic = "8")]
#[inline]
fn push_dist_hit(
    trimmed: &str,
    q: &[u8],
    cand: &str,
    tier: u8,
    orig_idx: usize,
    dist: usize,
    q_max_phonetic: i32,
    top3: &mut Top3,
) {
    let cb = cand.as_bytes();
    let mut score = (3 - dist as i32) * 10_000 + (tier as i32) * 25;
    if q.first() == cb.first() {
        score += 350;
    }
    if q.len() == cb.len() {
        score += 120;
    }
    if q_max_phonetic > 0 {
        score += phonetic_similarity_bonus(q, cb);
    }
    top3.push(trimmed, cand, score, 1_000 + orig_idx as u32);
}

#[cfg(target_has_atomic = "8")]
#[cold]
#[inline(never)]
fn probe_ht_del_slow(
    lex: &LexiconIndex,
    h: u32,
    q: &[u8],
    del_pos: usize,
) -> Option<(usize, &'static str, u8)> {
    let target_len = q.len() - 1;
    let want_tag = ((h >> 16) & 0xFFE0) | (target_len as u32);
    let mut slot = (h as usize) & LEX_HT_MASK;
    loop {
        let val = lex.hash_table[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let orig_idx = (val & 0xFFFF) as usize - 1;
            let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
            let wb = w.as_bytes();
            if wb.len() == target_len
                && wb[..del_pos] == q[..del_pos]
                && wb[del_pos..] == q[del_pos + 1..]
            {
                return Some((orig_idx, w, tier));
            }
        }
        slot = (slot + 1) & LEX_HT_MASK;
    }
}

#[cfg(target_has_atomic = "8")]
#[cold]
#[inline(never)]
fn probe_ht_sub_slow(
    lex: &LexiconIndex,
    h: u32,
    q: &[u8],
    pos: usize,
    rep_byte: u8,
) -> Option<(usize, &'static str, u8)> {
    let target_len = q.len();
    let want_tag = ((h >> 16) & 0xFFE0) | (target_len as u32);
    let mut slot = (h as usize) & LEX_HT_MASK;
    loop {
        let val = lex.hash_table[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let orig_idx = (val & 0xFFFF) as usize - 1;
            let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
            let wb = w.as_bytes();
            if wb.len() == target_len
                && wb[pos] == rep_byte
                && wb[..pos] == q[..pos]
                && wb[pos + 1..] == q[pos + 1..]
            {
                return Some((orig_idx, w, tier));
            }
        }
        slot = (slot + 1) & LEX_HT_MASK;
    }
}

#[cfg(target_has_atomic = "8")]
#[cold]
#[inline(never)]
fn probe_ht_trans_slow(
    lex: &LexiconIndex,
    h: u32,
    q: &[u8],
    pos: usize,
) -> Option<(usize, &'static str, u8)> {
    let target_len = q.len();
    let want_tag = ((h >> 16) & 0xFFE0) | (target_len as u32);
    let mut slot = (h as usize) & LEX_HT_MASK;
    loop {
        let val = lex.hash_table[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let orig_idx = (val & 0xFFFF) as usize - 1;
            let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
            let wb = w.as_bytes();
            if wb.len() == target_len
                && wb[pos] == q[pos + 1]
                && wb[pos + 1] == q[pos]
                && wb[..pos] == q[..pos]
                && wb[pos + 2..] == q[pos + 2..]
            {
                return Some((orig_idx, w, tier));
            }
        }
        slot = (slot + 1) & LEX_HT_MASK;
    }
}

#[cfg(target_has_atomic = "8")]
#[cold]
#[inline(never)]
fn probe_ht_ins_slow(
    lex: &LexiconIndex,
    h: u32,
    q: &[u8],
    pos: usize,
    ins_byte: u8,
) -> Option<(usize, &'static str, u8)> {
    let target_len = q.len() + 1;
    let want_tag = ((h >> 16) & 0xFFE0) | (target_len as u32);
    let mut slot = (h as usize) & LEX_HT_MASK;
    loop {
        let val = lex.hash_table[slot];
        if val == 0 {
            return None;
        }
        if (val >> 16) == want_tag {
            let orig_idx = (val & 0xFFFF) as usize - 1;
            let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
            let wb = w.as_bytes();
            if wb.len() == target_len
                && wb[pos] == ins_byte
                && wb[..pos] == q[..pos]
                && wb[pos + 1..] == q[pos..]
            {
                return Some((orig_idx, w, tier));
            }
        }
        slot = (slot + 1) & LEX_HT_MASK;
    }
}

#[cfg(target_has_atomic = "8")]
fn probe_dist_0(
    lex: &LexiconIndex,
    trimmed: &str,
    q: &[u8],
    q_max_phonetic: i32,
    top3: &mut Top3,
) {
    let q_len = q.len();
    if q_len < lex.min_lex_len as usize || q_len > lex.max_lex_len as usize {
        return;
    }
    let mut h = LEN_SALT[q_len];
    for (i, &b) in q.iter().enumerate() {
        let cid = char_to_id(b);
        if cid >= 27 {
            return;
        }
        h ^= ZOBRIST[i][cid as usize];
    }
    if bloom_test(&lex.bloom, h) {
        let want_tag = ((h >> 16) & 0xFFE0) | (q_len as u32);
        let mut slot = (h as usize) & LEX_HT_MASK;
        loop {
            let val = lex.hash_table[slot];
            if val == 0 {
                break;
            }
            if (val >> 16) == want_tag {
                let orig_idx = (val & 0xFFFF) as usize - 1;
                let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
                if w.as_bytes() == q {
                    push_dist_hit(trimmed, q, w, tier, orig_idx, 0, q_max_phonetic, top3);
                    break;
                }
            }
            slot = (slot + 1) & LEX_HT_MASK;
        }
    }
}

/// Evaluates every lexicon word at OSA distance <= 1 from `q` via Zobrist-hashed L1 Bloom + O(1) HT.
#[cfg(target_has_atomic = "8")]
fn probe_dist_le_1(
    lex: &LexiconIndex,
    trimmed: &str,
    q: &[u8],
    q_max_phonetic: i32,
    top3: &mut Top3,
) {
    let q_len = q.len();
    if q_len == 0 || q_len > MAX_INDEX_LEN {
        return;
    }
    let min_l = lex.min_lex_len as usize;
    let max_l = lex.max_lex_len as usize;
    let bloom = &lex.bloom;

    let mut q_ids = [0u8; 32];
    let mut bad_count = 0usize;
    let mut bad_pos = 0usize;
    for (i, &b) in q.iter().enumerate() {
        let cid = char_to_id(b);
        q_ids[i] = cid;
        if cid >= 27 {
            bad_count += 1;
            bad_pos = i;
        }
    }

    // >= 2 non-lexicon characters cannot be within distance <= 1 of any lexicon word.
    if bad_count >= 2 {
        return;
    }

    // Exactly 1 non-lexicon character: only deleting or substituting that exact position can match.
    if bad_count == 1 {
        if q_len >= min_l + 1 && q_len - 1 <= max_l {
            let mut h = LEN_SALT[q_len - 1];
            for i in 0..bad_pos {
                h ^= ZOBRIST[i][q_ids[i] as usize];
            }
            for i in (bad_pos + 1)..q_len {
                h ^= ZOBRIST[i - 1][q_ids[i] as usize];
            }
            if bloom_test(bloom, h) {
                if let Some((orig_idx, w, tier)) = probe_ht_del_slow(lex, h, q, bad_pos) {
                    push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                }
            }
        }
        if q_len >= min_l && q_len <= max_l {
            let mut base = LEN_SALT[q_len];
            for i in 0..q_len {
                if i != bad_pos {
                    base ^= ZOBRIST[i][q_ids[i] as usize];
                }
            }
            let z_row = &ZOBRIST[bad_pos];
            for c in 0..27usize {
                let h = base ^ z_row[c];
                if bloom_test(bloom, h) {
                    if let Some((orig_idx, w, tier)) = probe_ht_sub_slow(lex, h, q, bad_pos, ID_TO_BYTE[c]) {
                        push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                    }
                }
            }
        }
        return;
    }

    // All characters in `q` are valid lexicon characters (`a..=z`, `'`).
    let mut pref = [0u32; 33];
    for i in 0..q_len {
        pref[i + 1] = pref[i] ^ ZOBRIST[i][q_ids[i] as usize];
    }
    let h_exact = pref[q_len] ^ LEN_SALT[q_len];

    // 1. Exact match (dist == 0)
    if q_len >= min_l && q_len <= max_l && bloom_test(bloom, h_exact) {
        let want_tag = ((h_exact >> 16) & 0xFFE0) | (q_len as u32);
        let mut slot = (h_exact as usize) & LEX_HT_MASK;
        loop {
            let val = lex.hash_table[slot];
            if val == 0 {
                break;
            }
            if (val >> 16) == want_tag {
                let orig_idx = (val & 0xFFFF) as usize - 1;
                let (w, tier) = entry_word_tier(lexicon::LEXICON_ENTRIES[orig_idx]);
                if w.as_bytes() == q {
                    push_dist_hit(trimmed, q, w, tier, orig_idx, 0, q_max_phonetic, top3);
                    break;
                }
            }
            slot = (slot + 1) & LEX_HT_MASK;
        }
    }

    // 2. Adjacent transpositions (dist == 1, same length)
    if q_len >= min_l && q_len <= max_l {
        for i in 0..q_len.saturating_sub(1) {
            let c0 = q_ids[i] as usize;
            let c1 = q_ids[i + 1] as usize;
            if c0 == c1 {
                continue;
            }
            let h = h_exact ^ ZOBRIST[i][c0] ^ ZOBRIST[i + 1][c1] ^ ZOBRIST[i][c1] ^ ZOBRIST[i + 1][c0];
            if bloom_test(bloom, h) {
                if let Some((orig_idx, w, tier)) = probe_ht_trans_slow(lex, h, q, i) {
                    push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                }
            }
        }
    }

    // 3. Single deletions (dist == 1, length q_len - 1)
    if q_len >= min_l + 1 && q_len - 1 <= max_l {
        let mut suf_left = [0u32; 33];
        for i in (1..q_len).rev() {
            suf_left[i] = suf_left[i + 1] ^ ZOBRIST[i - 1][q_ids[i] as usize];
        }
        let salt = LEN_SALT[q_len - 1];
        for i in 0..q_len {
            if i > 0 && q_ids[i] == q_ids[i - 1] {
                continue;
            }
            let h = pref[i] ^ suf_left[i + 1] ^ salt;
            if bloom_test(bloom, h) {
                if let Some((orig_idx, w, tier)) = probe_ht_del_slow(lex, h, q, i) {
                    push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                }
            }
        }
    }

    // 4. Single substitutions (dist == 1, same length)
    if q_len >= min_l && q_len <= max_l {
        for i in 0..q_len {
            let orig_c = q_ids[i] as usize;
            let base = h_exact ^ ZOBRIST[i][orig_c];
            let z_row = &ZOBRIST[i];
            for c in 0..27usize {
                if c == orig_c {
                    continue;
                }
                let h = base ^ z_row[c];
                if bloom_test(bloom, h) {
                    if let Some((orig_idx, w, tier)) = probe_ht_sub_slow(lex, h, q, i, ID_TO_BYTE[c]) {
                        push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                    }
                }
            }
        }
    }

    // 5. Single insertions (dist == 1, length q_len + 1)
    if q_len + 1 >= min_l && q_len + 1 <= max_l {
        let mut suf_right = [0u32; 33];
        for i in (0..q_len).rev() {
            suf_right[i] = suf_right[i + 1] ^ ZOBRIST[i + 1][q_ids[i] as usize];
        }
        let salt = LEN_SALT[q_len + 1];
        for i in 0..=q_len {
            let skip_c = if i > 0 { q_ids[i - 1] as usize } else { 27 };
            let base = pref[i] ^ suf_right[i] ^ salt;
            let z_row = &ZOBRIST[i];
            for c in 0..27usize {
                if c == skip_c {
                    continue;
                }
                let h = base ^ z_row[c];
                if bloom_test(bloom, h) {
                    if let Some((orig_idx, w, tier)) = probe_ht_ins_slow(lex, h, q, i, ID_TO_BYTE[c]) {
                        push_dist_hit(trimmed, q, w, tier, orig_idx, 1, q_max_phonetic, top3);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Tier-Stratified 64-Wide Bit-Sliced SuggestIndex (for dist == 2 fallback)
// ============================================================================

#[cfg(target_has_atomic = "8")]
const MAX_BLOCKS: usize = lexicon::LEXICON_COUNT / 64 + 2 * (MAX_INDEX_LEN + 2) + 8;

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
const fn tight_mask_bounds_d2(delta: isize) -> (u32, u32) {
    match delta {
        2 => (0, 2),
        1 => (1, 2),
        0 => (2, 2),
        -1 => (2, 1),
        -2 => (2, 0),
        _ => (2, 2),
    }
}

#[cfg(target_has_atomic = "8")]
struct SyncSuggestIndex(core::cell::UnsafeCell<SuggestIndex>);

#[cfg(target_has_atomic = "8")]
unsafe impl Sync for SyncSuggestIndex {}

#[cfg(target_has_atomic = "8")]
struct SuggestIndex {
    hi_entry_start: [u32; MAX_INDEX_LEN + 1],
    hi_entry_end: [u32; MAX_INDEX_LEN + 1],
    hi_block_start: [u16; MAX_INDEX_LEN + 1],
    hi_block_end: [u16; MAX_INDEX_LEN + 1],
    lo_entry_start: [u32; MAX_INDEX_LEN + 1],
    lo_entry_end: [u32; MAX_INDEX_LEN + 1],
    lo_block_start: [u16; MAX_INDEX_LEN + 1],
    lo_block_end: [u16; MAX_INDEX_LEN + 1],
    /// End of pure `max_low_tier` blocks inside `lo_block_start..lo_block_end` (all 64 entries have `tier == max_low_tier`).
    lo_top_pure_end: [u16; MAX_INDEX_LEN + 1],
    /// For each `(len, first_char in 0..26)`, contiguous `[start, end)` block range within
    /// `lo_block_start[len]..lo_top_pure_end[len]` containing words starting with `'a' + fc`.
    lo_top_fc_blocks: [[(u16, u16); 26]; MAX_INDEX_LEN + 1],
    /// Highest tier in each block (exact upper bound for all entries in this block and later blocks in band).
    block_max_tier: [u8; MAX_BLOCKS],
    /// Order (`1_000 + orig_idx`) of the first entry in each block (exact lower bound for max-tier ties).
    block_first_order: [u32; MAX_BLOCKS],
    /// `[0..27]` = letter appears >= 1x (most-common first), `[27..54]` = >= 2x (most-common first).
    letter_bits: [[u64; 54]; MAX_BLOCKS],
    entries: [u16; lexicon::LEXICON_COUNT],
    max_low_tier: u8,
}

#[cfg(target_has_atomic = "8")]
static SUGGEST_INDEX_STATE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(target_has_atomic = "8")]
static SUGGEST_INDEX_DATA: SyncSuggestIndex = SyncSuggestIndex(core::cell::UnsafeCell::new(SuggestIndex {
    hi_entry_start: [0; MAX_INDEX_LEN + 1],
    hi_entry_end: [0; MAX_INDEX_LEN + 1],
    hi_block_start: [0; MAX_INDEX_LEN + 1],
    hi_block_end: [0; MAX_INDEX_LEN + 1],
    lo_entry_start: [0; MAX_INDEX_LEN + 1],
    lo_entry_end: [0; MAX_INDEX_LEN + 1],
    lo_block_start: [0; MAX_INDEX_LEN + 1],
    lo_block_end: [0; MAX_INDEX_LEN + 1],
    lo_top_pure_end: [0; MAX_INDEX_LEN + 1],
    lo_top_fc_blocks: [[(0, 0); 26]; MAX_INDEX_LEN + 1],
    block_max_tier: [0; MAX_BLOCKS],
    block_first_order: [0; MAX_BLOCKS],
    letter_bits: [[0; 54]; MAX_BLOCKS],
    entries: [0; lexicon::LEXICON_COUNT],
    max_low_tier: 0,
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
    let entries = lexicon::LEXICON_ENTRIES;
    let mut hi_counts = [0u32; MAX_INDEX_LEN + 1];
    let mut lo_counts = [0u32; MAX_INDEX_LEN + 1];
    let mut max_low_tier = 0u8;

    for &entry in entries {
        let len = (((entry >> 8) & 0x1F) as usize).min(MAX_INDEX_LEN);
        let tier = entry_tier(entry);
        if tier >= 180 {
            hi_counts[len] += 1;
        } else {
            lo_counts[len] += 1;
            if tier > max_low_tier {
                max_low_tier = tier;
            }
        }
    }
    idx.max_low_tier = max_low_tier;

    let mut e_acc = 0u32;
    let mut b_acc = 0u16;
    let mut hi_cursor = [0u32; MAX_INDEX_LEN + 1];
    let mut lo_cursor = [0u32; MAX_INDEX_LEN + 1];
    for len in 0..=MAX_INDEX_LEN {
        idx.hi_entry_start[len] = e_acc;
        hi_cursor[len] = e_acc;
        e_acc += hi_counts[len];
        idx.hi_entry_end[len] = e_acc;
        idx.hi_block_start[len] = b_acc;
        b_acc += hi_counts[len].div_ceil(64) as u16;
        idx.hi_block_end[len] = b_acc;

        idx.lo_entry_start[len] = e_acc;
        lo_cursor[len] = e_acc;
        e_acc += lo_counts[len];
        idx.lo_entry_end[len] = e_acc;
        idx.lo_block_start[len] = b_acc;
        b_acc += lo_counts[len].div_ceil(64) as u16;
        idx.lo_block_end[len] = b_acc;
    }
    debug_assert!((b_acc as usize) <= MAX_BLOCKS);

    for (orig_idx, &entry) in entries.iter().enumerate() {
        let len = (((entry >> 8) & 0x1F) as usize).min(MAX_INDEX_LEN);
        let tier = entry_tier(entry);
        let dst = if tier >= 180 {
            let d = hi_cursor[len] as usize;
            hi_cursor[len] += 1;
            d
        } else {
            let d = lo_cursor[len] as usize;
            lo_cursor[len] += 1;
            d
        };
        idx.entries[dst] = orig_idx as u16;
    }

    // Sort each band by `(Reverse(tier), orig_idx)` so block_max_tier is monotonically non-increasing
    // and tie-breaking `orig_idx` is strictly increasing within each tier.
    for len in 0..=MAX_INDEX_LEN {
        for &(es, ee, bs) in &[
            (idx.hi_entry_start[len] as usize, idx.hi_entry_end[len] as usize, idx.hi_block_start[len] as usize),
            (idx.lo_entry_start[len] as usize, idx.lo_entry_end[len] as usize, idx.lo_block_start[len] as usize),
        ] {
            if es == ee {
                continue;
            }
            let slice = &mut idx.entries[es..ee];
            slice.sort_unstable_by_key(|&orig| (core::cmp::Reverse(entry_tier(entries[orig as usize])), orig));

            for (rel, &orig) in slice.iter().enumerate() {
                let blk = bs + (rel >> 6);
                let lane = rel & 63;
                let entry = entries[orig as usize];
                let (word, tier) = entry_word_tier(entry);
                if lane == 0 {
                    idx.block_max_tier[blk] = tier;
                    idx.block_first_order[blk] = 1_000 + orig as u32;
                }
                let bit = 1u64 << lane;
                let slot = &mut idx.letter_bits[blk];
                for &b in word.as_bytes() {
                    let ch = char_to_id(b);
                    if ch < 27 {
                        let r = CHAR_TO_FREQ_RANK[ch as usize] as usize;
                        if (slot[r] & bit) != 0 {
                            slot[27 + r] |= bit;
                        } else {
                            slot[r] |= bit;
                        }
                    }
                }
            }
        }

        // Compute pure `max_low_tier` block range and per-first-char block spans for `lo` band.
        let lo_es = idx.lo_entry_start[len] as usize;
        let lo_ee = idx.lo_entry_end[len] as usize;
        let lo_bs = idx.lo_block_start[len] as usize;
        let lo_be = idx.lo_block_end[len] as usize;
        let mut pure_end = lo_bs;
        if lo_es < lo_ee {
            let lo_slice = &idx.entries[lo_es..lo_ee];
            for blk in lo_bs..lo_be {
                let rel_start = (blk - lo_bs) * 64;
                let rel_end = (rel_start + 64).min(lo_slice.len());
                let last_tier = entry_tier(entries[lo_slice[rel_end - 1] as usize]);
                if idx.block_max_tier[blk] == max_low_tier && last_tier == max_low_tier {
                    pure_end = blk + 1;
                } else {
                    break;
                }
            }
            idx.lo_top_pure_end[len] = pure_end as u16;
            for fc in 0..26usize {
                idx.lo_top_fc_blocks[len][fc] = (lo_bs as u16, lo_bs as u16);
            }
            for blk in lo_bs..pure_end {
                let rel_start = (blk - lo_bs) * 64;
                let rel_end = (rel_start + 64).min(lo_slice.len());
                for &orig in &lo_slice[rel_start..rel_end] {
                    let (w, _) = entry_word_tier(entries[orig as usize]);
                    let b0 = w.as_bytes()[0];
                    if b0 >= b'a' && b0 <= b'z' {
                        let fc = (b0 - b'a') as usize;
                        let (s, e) = idx.lo_top_fc_blocks[len][fc];
                        if s == e {
                            idx.lo_top_fc_blocks[len][fc] = (blk as u16, (blk + 1) as u16);
                        } else {
                            idx.lo_top_fc_blocks[len][fc] = (s, (blk + 1) as u16);
                        }
                    }
                }
            }
        } else {
            idx.lo_top_pure_end[len] = lo_bs as u16;
        }
    }
}

#[cfg(target_has_atomic = "8")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scan_block_d2(
    idx: &SuggestIndex,
    bucket_entries: &[u16],
    b_start: usize,
    blk: usize,
    trimmed: &str,
    q: &[u8],
    q_max_phonetic: i32,
    same_len_bonus: i32,
    eff_max_rem: u32,
    max_add: u32,
    present: &[u8],
    absent: &[u8],
    top3: &mut Top3,
) {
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
                        return;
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
                            return;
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
                            return;
                        }
                    }
                }
            }
        }
        if alive == 0 {
            return;
        }
    }

    if alive.count_ones() > 1 && absent.len() > max_add as usize {
        match max_add {
            0 => {
                for &slot_idx in absent {
                    alive &= !bits[slot_idx as usize];
                    if alive == 0 {
                        return;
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
                            return;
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
                            return;
                        }
                    }
                }
            }
        }
    }

    if alive == 0 {
        return;
    }

    let entries = lexicon::LEXICON_ENTRIES;
    while alive != 0 {
        let bit = alive.trailing_zeros() as usize;
        alive &= alive - 1;
        let orig_idx = bucket_entries[base + bit] as usize;
        let (cand, tier) = entry_word_tier(entries[orig_idx]);
        let cb = cand.as_bytes();
        let dist = banded_osa(q, cb, 2);
        if dist > 2 {
            continue;
        }
        let base_score = (3 - dist as i32) * 10_000
            + (tier as i32) * 25
            + if q.first() == cb.first() { 350 } else { 0 }
            + same_len_bonus;
        let order = 1_000 + orig_idx as u32;
        if top3.count == 3
            && !is_better_rank(base_score + q_max_phonetic, order, top3.scores[2], top3.orders[2])
        {
            continue;
        }
        let score = base_score
            + if q_max_phonetic > 0 {
                phonetic_similarity_bonus(q, cb)
            } else {
                0
            };
        top3.push(trimmed, cand, score, order);
    }
}

#[cfg(target_has_atomic = "8")]
#[allow(clippy::too_many_arguments)]
fn scan_suggest_hi_band(
    idx: &SuggestIndex,
    trimmed: &str,
    q: &[u8],
    q_max_phonetic: i32,
    ie_ei_cap: i32,
    rem_dist_base: i32,
    base_rem: u32,
    present: &[u8],
    absent: &[u8],
    top3: &mut Top3,
) {
    let q_len = q.len();
    const DELTA_ORDER: [isize; 5] = [0, -1, 1, -2, 2];

    for &delta in &DELTA_ORDER {
        let cand_len_i = q_len as isize + delta;
        if cand_len_i < 1 || cand_len_i > MAX_INDEX_LEN as isize {
            continue;
        }
        let cand_len = cand_len_i as usize;
        let b_start = idx.hi_block_start[cand_len] as usize;
        let b_end = idx.hi_block_end[cand_len] as usize;
        if b_start == b_end {
            continue;
        }

        let (max_rem, max_add) = tight_mask_bounds_d2(delta);
        if base_rem > max_rem {
            continue;
        }
        let eff_max_rem = max_rem - base_rem;
        let same_len_bonus = if delta == 0 { 120 } else { 0 };
        let e_start = idx.hi_entry_start[cand_len] as usize;
        let e_end = idx.hi_entry_end[cand_len] as usize;
        let bucket_entries = &idx.entries[e_start..e_end];

        for blk in b_start..b_end {
            if top3.count == 3 {
                let blk_cap = rem_dist_base
                    + (idx.block_max_tier[blk] as i32) * 25
                    + ie_ei_cap
                    + 350
                    + same_len_bonus;
                if blk_cap < top3.scores[2]
                    || (blk_cap == top3.scores[2] && idx.block_first_order[blk] > top3.orders[2])
                {
                    break;
                }
            }
            scan_block_d2(
                idx,
                bucket_entries,
                b_start,
                blk,
                trimmed,
                q,
                q_max_phonetic,
                same_len_bonus,
                eff_max_rem,
                max_add,
                present,
                absent,
                top3,
            );
        }
    }
}

#[cfg(target_has_atomic = "8")]
#[allow(clippy::too_many_arguments)]
fn scan_suggest_lo_band(
    idx: &SuggestIndex,
    trimmed: &str,
    q: &[u8],
    q_max_phonetic: i32,
    ie_ei_cap: i32,
    rem_dist_base: i32,
    d1_complete: bool,
    base_rem: u32,
    present: &[u8],
    absent: &[u8],
    top3: &mut Top3,
) {
    let q_len = q.len();
    const DELTA_ORDER: [isize; 5] = [0, -1, 1, -2, 2];
    let q0_fc = q.first().copied().filter(|&b| b >= b'a' && b <= b'z').map(|b| (b - b'a') as usize);

    // Pass 3a: scan pure `max_low_tier` blocks matching `q[0]` across all 5 deltas first (~5% of low-tier).
    if d1_complete {
        if let Some(fc) = q0_fc {
            for &delta in &DELTA_ORDER {
                let cand_len_i = q_len as isize + delta;
                if cand_len_i < 1 || cand_len_i > MAX_INDEX_LEN as isize {
                    continue;
                }
                let cand_len = cand_len_i as usize;
                let (fc_s, fc_e) = idx.lo_top_fc_blocks[cand_len][fc];
                let fc_s = fc_s as usize;
                let fc_e = fc_e as usize;
                if fc_s == fc_e {
                    continue;
                }
                let (max_rem, max_add) = tight_mask_bounds_d2(delta);
                if base_rem > max_rem {
                    continue;
                }
                let eff_max_rem = max_rem - base_rem;
                let same_len_bonus = if delta == 0 { 120 } else { 0 };
                let b_start = idx.lo_block_start[cand_len] as usize;
                let e_start = idx.lo_entry_start[cand_len] as usize;
                let e_end = idx.lo_entry_end[cand_len] as usize;
                let bucket_entries = &idx.entries[e_start..e_end];

                for blk in fc_s..fc_e {
                    if top3.count == 3 {
                        let blk_cap = 10_000
                            + (idx.block_max_tier[blk] as i32) * 25
                            + ie_ei_cap
                            + 350
                            + same_len_bonus;
                        if blk_cap < top3.scores[2]
                            || (blk_cap == top3.scores[2] && idx.block_first_order[blk] > top3.orders[2])
                        {
                            break;
                        }
                    }
                    scan_block_d2(
                        idx,
                        bucket_entries,
                        b_start,
                        blk,
                        trimmed,
                        q,
                        q_max_phonetic,
                        same_len_bonus,
                        eff_max_rem,
                        max_add,
                        present,
                        absent,
                        top3,
                    );
                }
            }
        }
    }

    // Pass 3b: remaining low-tier blocks (non-matching first-char pure `max_low_tier` blocks + lower-tier tail).
    for &delta in &DELTA_ORDER {
        let cand_len_i = q_len as isize + delta;
        if cand_len_i < 1 || cand_len_i > MAX_INDEX_LEN as isize {
            continue;
        }
        let cand_len = cand_len_i as usize;
        let b_start = idx.lo_block_start[cand_len] as usize;
        let b_end = idx.lo_block_end[cand_len] as usize;
        if b_start == b_end {
            continue;
        }

        let (max_rem, max_add) = tight_mask_bounds_d2(delta);
        if base_rem > max_rem {
            continue;
        }
        let eff_max_rem = max_rem - base_rem;
        let same_len_bonus = if delta == 0 { 120 } else { 0 };
        let e_start = idx.lo_entry_start[cand_len] as usize;
        let e_end = idx.lo_entry_end[cand_len] as usize;
        let bucket_entries = &idx.entries[e_start..e_end];

        let pure_end = idx.lo_top_pure_end[cand_len] as usize;
        if d1_complete {
            let (fc_s, fc_e) = match q0_fc {
                Some(fc) => {
                    let (s, e) = idx.lo_top_fc_blocks[cand_len][fc];
                    (s as usize, e as usize)
                }
                None => (b_start, b_start),
            };
            // Every word in `(b_start..fc_s)` and `(fc_e..pure_end)` has `tier == max_low_tier` and `first_char != q[0]`.
            let non_fc_cap = 10_000 + (idx.max_low_tier as i32) * 25 + ie_ei_cap + same_len_bonus;
            if top3.count < 3 || top3.scores[2] <= non_fc_cap {
                for &(r_s, r_e) in &[(b_start, fc_s), (fc_e, pure_end)] {
                    for blk in r_s..r_e {
                        if top3.count == 3
                            && (non_fc_cap < top3.scores[2]
                                || (non_fc_cap == top3.scores[2]
                                    && idx.block_first_order[blk] > top3.orders[2]))
                        {
                            break;
                        }
                        scan_block_d2(
                            idx,
                            bucket_entries,
                            b_start,
                            blk,
                            trimmed,
                            q,
                            q_max_phonetic,
                            same_len_bonus,
                            eff_max_rem,
                            max_add,
                            present,
                            absent,
                            top3,
                        );
                    }
                }
            }
            // Tail blocks (`pure_end..b_end`, may contain mixed/lower tiers with matching first_char).
            for blk in pure_end..b_end {
                if top3.count == 3 {
                    let blk_cap = 10_000
                        + (idx.block_max_tier[blk] as i32) * 25
                        + ie_ei_cap
                        + 350
                        + same_len_bonus;
                    if blk_cap < top3.scores[2]
                        || (blk_cap == top3.scores[2] && idx.block_first_order[blk] > top3.orders[2])
                    {
                        break;
                    }
                }
                scan_block_d2(
                    idx,
                    bucket_entries,
                    b_start,
                    blk,
                    trimmed,
                    q,
                    q_max_phonetic,
                    same_len_bonus,
                    eff_max_rem,
                    max_add,
                    present,
                    absent,
                    top3,
                );
            }
        } else {
            for blk in b_start..b_end {
                if top3.count == 3 {
                    let blk_cap = rem_dist_base
                        + (idx.block_max_tier[blk] as i32) * 25
                        + ie_ei_cap
                        + 350
                        + same_len_bonus;
                    if blk_cap < top3.scores[2]
                        || (blk_cap == top3.scores[2] && idx.block_first_order[blk] > top3.orders[2])
                    {
                        break;
                    }
                }
                scan_block_d2(
                    idx,
                    bucket_entries,
                    b_start,
                    blk,
                    trimmed,
                    q,
                    q_max_phonetic,
                    same_len_bonus,
                    eff_max_rem,
                    max_add,
                    present,
                    absent,
                    top3,
                );
            }
        }
    }
}

// ============================================================================
// Optimal String Alignment (Damerau-Levenshtein)
// ============================================================================

/// Optimal String Alignment (restricted Damerau-Levenshtein) distance,
/// using common prefix/suffix trimming and zero-copy rolling 3-row scratch buffer.
pub fn damerau_levenshtein(a: &[u8], b: &[u8]) -> usize {
    const CAP: usize = 32;
    let mut a = &a[..a.len().min(CAP - 1)];
    let mut b = &b[..b.len().min(CAP - 1)];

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
        return m;
    }
    if m == 0 {
        return n;
    }
    if n == 1 && m == 1 {
        return usize::from(a[0] != b[0]);
    }

    let mut rows = [[0u8; CAP]; 3];
    let mut r2 = 0usize;
    let mut r1 = 1usize;
    let mut r0 = 2usize;
    for j in 0..=m {
        rows[r1][j] = j as u8;
    }
    for i in 1..=n {
        rows[r0][0] = i as u8;
        let ai = a[i - 1];
        let ai_prev = if i > 1 { a[i - 2] } else { 0 };
        for j in 1..=m {
            let bj = b[j - 1];
            let cost = u8::from(ai != bj);
            let mut best = (rows[r1][j] + 1)
                .min(rows[r0][j - 1] + 1)
                .min(rows[r1][j - 1] + cost);
            if i > 1 && j > 1 && ai == b[j - 2] && ai_prev == bj {
                best = best.min(rows[r2][j - 2] + cost);
            }
            rows[r0][j] = best;
        }
        let next_r0 = r2;
        r2 = r1;
        r1 = r0;
        r0 = next_r0;
    }
    rows[r1][m] as usize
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

// ============================================================================
// Suggestion Ranking & Formatting
// ============================================================================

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
            if self.words[i].as_bytes() == formatted.as_bytes() {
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

#[inline]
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

#[inline]
fn contains_pair(s: &[u8], pair: &[u8; 2]) -> bool {
    let len = s.len();
    if len < 2 {
        return false;
    }
    let mut i = 0usize;
    while i + 1 < len {
        if s[i] == pair[0] && s[i + 1] == pair[1] {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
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

#[inline]
fn format_suggestion(orig: &str, cand_lower: &str) -> WordBuf {
    if let Some(canon) = canonical_case(cand_lower) {
        return WordBuf::from_str(canon).unwrap_or_default();
    }
    format_autocorrect(orig, cand_lower)
}

#[inline]
fn format_autocorrect(orig: &str, repl: &str) -> WordBuf {
    // Preserve explicit canonical uppercase starts like `"I'm"` / `"I've"`.
    if repl.as_bytes().first() == Some(&b'I') {
        return WordBuf::from_str(repl).unwrap_or_default();
    }
    let mut alpha_count = 0usize;
    let mut all_upper = true;
    for &b in orig.as_bytes() {
        if b.is_ascii_alphabetic() {
            alpha_count += 1;
            if !b.is_ascii_uppercase() {
                all_upper = false;
            }
        }
    }
    let all_upper = alpha_count >= 2 && all_upper;
    let first_upper = orig.as_bytes().first().is_some_and(|b| b.is_ascii_uppercase());

    let mut out = WordBuf::new();
    if all_upper {
        for &b in repl.as_bytes() {
            out.push_byte(b.to_ascii_uppercase());
        }
        return out;
    }
    if first_upper {
        for (i, &b) in repl.as_bytes().iter().enumerate() {
            out.push_byte(if i == 0 { b.to_ascii_uppercase() } else { b });
        }
        return out;
    }
    let _ = out.push_str(repl);
    out
}

#[inline]
fn format_prediction_suffix(prefix: &str, suffix_lower: &str, suffix_canon: &str) -> Option<WordBuf> {
    let pb = prefix.as_bytes();
    let all_upper = pb.len() >= 2 && pb.iter().all(|b| b.is_ascii_uppercase());
    let first_upper = pb.first().is_some_and(|b| b.is_ascii_uppercase());
    let mut out = WordBuf::new();
    if all_upper {
        for &b in suffix_lower.as_bytes() {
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
