// SPDX-License-Identifier: GPL-3.0-only
//! Japanese input method: Romaji -> Hiragana/Katakana + Kanji conversion candidate
//! dictionary (`data/japanese.txt`), pre-edit underline state, and paged candidate selection.
//!
//! No allocation and no IPC: Shell owns one [`Japanese`] and feeds it keys.
//!
//! Dictionary: `data/japanese.txt` is a hand-written seed of about 150 common
//! readings, written for SexOS (GPL-3.0-only like this crate). The full
//! dictionary is to come from Mozc's open-source dictionary
//! (`src/data/dictionary_oss`, BSD-3-Clause, compatible with GPL-3), converted
//! by a script into this same `reading word...` line format with its licence
//! file kept beside it. SKK-JISYO (GPL-2.0-or-later) would also be compatible,
//! but Mozc's carries word costs, which ranking needs.

use crate::{CandidatePopup, Input, Outcome, PreeditUnderline, COMMIT_MAX, PAGE};

static TEXT: &str = include_str!("../data/japanese.txt");

/// Maximum UTF-8 bytes of Hiragana held in the composition buffer.
pub const KANA_MAX: usize = 96;
/// Maximum ASCII Romaji bytes pending conversion into Kana.
pub const ROMAJI_MAX: usize = 8;

/// Sorted/complete Romaji -> Hiragana table (longest/common digraphs + 50-on + small kana).
const ROMAJI: &[(&str, &str)] = &[
    // Vowels & small vowels
    ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
    ("la", "ぁ"), ("li", "ぃ"), ("lu", "ぅ"), ("le", "ぇ"), ("lo", "ぉ"),
    ("xa", "ぁ"), ("xi", "ぃ"), ("xu", "ぅ"), ("xe", "ぇ"), ("xo", "ぉ"),
    // K-row
    ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
    ("kya", "きゃ"), ("kyi", "きぃ"), ("kyu", "きゅ"), ("kye", "きぇ"), ("kyo", "きょ"),
    ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
    ("gya", "ぎゃ"), ("gyi", "ぎぃ"), ("gyu", "ぎゅ"), ("gye", "ぎぇ"), ("gyo", "ぎょ"),
    // S-row
    ("sa", "さ"), ("si", "し"), ("shi", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
    ("sya", "しゃ"), ("syi", "しぃ"), ("syu", "しゅ"), ("sye", "しぇ"), ("syo", "しょ"),
    ("sha", "しゃ"), ("shu", "しゅ"), ("she", "しぇ"), ("sho", "しょ"),
    ("za", "ざ"), ("zi", "じ"), ("ji", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
    ("zya", "じゃ"), ("zyu", "じゅ"), ("zye", "じぇ"), ("zyo", "じょ"),
    ("ja", "じゃ"), ("jya", "じゃ"), ("ju", "じゅ"), ("jyu", "じゅ"), ("je", "じぇ"), ("jo", "じょ"), ("jyo", "じょ"),
    // T-row
    ("ta", "た"), ("ti", "ち"), ("chi", "ち"), ("tu", "つ"), ("tsu", "つ"), ("te", "て"), ("to", "と"),
    ("tya", "ちゃ"), ("tyu", "ちゅ"), ("tye", "ちぇ"), ("tyo", "ちょ"),
    ("cha", "ちゃ"), ("chu", "ちゅ"), ("che", "ちぇ"), ("cho", "ちょ"),
    ("cya", "ちゃ"), ("cyu", "ちゅ"), ("cyo", "ちょ"),
    ("ltu", "っ"), ("ltsu", "っ"), ("xtu", "っ"), ("xtsu", "っ"),
    ("da", "だ"), ("di", "ぢ"), ("du", "づ"), ("de", "で"), ("do", "ど"),
    ("dya", "ぢゃ"), ("dyu", "ぢゅ"), ("dyo", "ぢょ"),
    // N-row
    ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
    ("nya", "にゃ"), ("nyu", "にゅ"), ("nye", "にぇ"), ("nyo", "にょ"),
    ("nn", "ん"), ("n'", "ん"), ("xn", "ん"),
    // H-row
    ("ha", "は"), ("hi", "ひ"), ("hu", "ふ"), ("fu", "ふ"), ("he", "へ"), ("ho", "ほ"),
    ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hye", "ひぇ"), ("hyo", "ひょ"),
    ("fa", "ふぁ"), ("fi", "ふぃ"), ("fe", "ふぇ"), ("fo", "ふぉ"),
    ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
    ("bya", "びゃ"), ("byu", "びゅ"), ("bye", "びぇ"), ("byo", "びょ"),
    ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
    ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pye", "ぴぇ"), ("pyo", "ぴょ"),
    // M-row
    ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
    ("mya", "みゃ"), ("myu", "みゅ"), ("mye", "みぇ"), ("myo", "みょ"),
    // Y-row
    ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
    ("lya", "ゃ"), ("lyu", "ゅ"), ("lyo", "ょ"),
    ("xya", "ゃ"), ("xyu", "ゅ"), ("xyo", "ょ"),
    // R-row
    ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
    ("rya", "りゃ"), ("ryu", "りゅ"), ("rye", "りぇ"), ("ryo", "りょ"),
    // W-row & V
    ("wa", "わ"), ("wi", "うぃ"), ("we", "うぇ"), ("wo", "を"),
    ("va", "ヴぁ"), ("vi", "ヴぃ"), ("vu", "ヴ"), ("ve", "ヴぇ"), ("vo", "ヴぉ"),
    ("lwa", "ゎ"), ("xwa", "ゎ"),
];

#[inline]
const fn pack_romaji(bytes: &[u8]) -> u32 {
    let mut acc = 0u32;
    let mut i = 0;
    while i < bytes.len() {
        acc |= (bytes[i] as u32) << (24 - i * 8);
        i += 1;
    }
    acc
}

const fn build_romaji_index() -> ([(u32, &'static str); ROMAJI.len()], [(u8, u8); 26]) {
    let mut sorted = [(0u32, ""); ROMAJI.len()];
    let mut i = 0;
    while i < ROMAJI.len() {
        let (k, v) = ROMAJI[i];
        let kb = k.as_bytes();
        assert!(!kb.is_empty() && kb.len() <= 4 && kb[0].is_ascii_lowercase());
        sorted[i] = (pack_romaji(kb), v);
        i += 1;
    }
    let mut a = 1;
    while a < ROMAJI.len() {
        let cur = sorted[a];
        let mut b = a;
        while b > 0 && cur.0 < sorted[b - 1].0 {
            sorted[b] = sorted[b - 1];
            b -= 1;
        }
        sorted[b] = cur;
        a += 1;
    }
    let mut buckets = [(0u8, 0u8); 26];
    let mut letter = 0usize;
    while letter < 26 {
        let target = (b'a' as u32 + letter as u32) << 24;
        let mut start = 0usize;
        while start < ROMAJI.len() && (sorted[start].0 & 0xFF00_0000) < target {
            start += 1;
        }
        let mut end = start;
        while end < ROMAJI.len() && (sorted[end].0 & 0xFF00_0000) == target {
            end += 1;
        }
        buckets[letter] = (start as u8, end as u8);
        letter += 1;
    }
    (sorted, buckets)
}

const ROMAJI_INDEX: ([(u32, &'static str); ROMAJI.len()], [(u8, u8); 26]) = build_romaji_index();

#[derive(Clone, Copy)]
struct JpEntry {
    off: u16,
    key_len: u8,
    words_len: u8,
}

const JP_MAX_ENTRIES: usize = 256;

struct JpIndex {
    entries: [JpEntry; JP_MAX_ENTRIES],
    buckets: [(u16, u16); 96],
    max_key_len: usize,
}

#[inline]
const fn first_hiragana_bucket(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 3 || bytes[0] != 0xE3 {
        return None;
    }
    let (b1, b2) = (bytes[1], bytes[2]);
    let idx = if b1 == 0x81 && b2 >= 0x80 && b2 <= 0xBF {
        (b2 - 0x80) as usize
    } else if b1 == 0x82 && b2 >= 0x80 && b2 <= 0x9F {
        64 + (b2 - 0x80) as usize
    } else {
        return None;
    };
    Some(idx)
}

const fn build_jp_index() -> JpIndex {
    let text = TEXT.as_bytes();
    let mut entries = [JpEntry { off: 0, key_len: 0, words_len: 0 }; JP_MAX_ENTRIES];
    let mut buckets = [(0u16, 0u16); 96];
    let mut count = 0usize;
    let mut max_key_len = 0usize;
    let mut pos = 0usize;
    while pos < text.len() {
        let start = pos;
        while pos < text.len() && text[pos] != b'\n' {
            pos += 1;
        }
        let end = pos;
        if pos < text.len() {
            pos += 1;
        }
        if start == end || text[start] == b'#' {
            continue;
        }
        let mut sp = start;
        while sp < end && text[sp] != b' ' {
            sp += 1;
        }
        let key_len = sp - start;
        let words_len = if sp < end { end - (sp + 1) } else { 0 };
        assert!(count < JP_MAX_ENTRIES && start <= u16::MAX as usize && key_len <= u8::MAX as usize && words_len <= u8::MAX as usize);
        if key_len > max_key_len {
            max_key_len = key_len;
        }
        let b = match first_hiragana_bucket(&[text[start], text[start + 1], text[start + 2]]) {
            Some(idx) => idx,
            None => panic!("japanese.txt entry must start with Hiragana"),
        };
        if buckets[b].0 == buckets[b].1 {
            buckets[b] = (count as u16, (count + 1) as u16);
        } else {
            assert!(buckets[b].1 as usize == count, "japanese.txt buckets must be contiguous");
            buckets[b].1 = (count + 1) as u16;
        }
        entries[count] = JpEntry { off: start as u16, key_len: key_len as u8, words_len: words_len as u8 };
        count += 1;
    }
    JpIndex { entries, buckets, max_key_len }
}

static JP_INDEX: JpIndex = build_jp_index();

/// Binary-searches `data/japanese.txt` for space-separated conversion candidates for `kana`.
#[inline]
pub fn lookup(kana: &str) -> Option<&'static str> {
    let kb = kana.as_bytes();
    if kb.is_empty() || kb.len() > JP_INDEX.max_key_len {
        return None;
    }
    let bucket = first_hiragana_bucket(kb)?;
    let (lo, hi) = JP_INDEX.buckets[bucket];
    if lo == hi {
        return None;
    }
    let text = TEXT.as_bytes();
    let slice = &JP_INDEX.entries[lo as usize..hi as usize];
    let idx = slice
        .binary_search_by(|e| {
            let s = e.off as usize;
            text[s..s + e.key_len as usize].cmp(kb)
        })
        .ok()?;
    let e = slice[idx];
    let k_end = e.off as usize + e.key_len as usize;
    if e.words_len == 0 {
        Some("")
    } else {
        Some(&TEXT[k_end + 1..k_end + 1 + e.words_len as usize])
    }
}

/// Converts Hiragana (`ぁ..=ん`) in `src` to Katakana (`ァ..=ン`) into `out`, returning the slice.
pub fn hiragana_to_katakana<'a>(src: &str, out: &'a mut [u8]) -> &'a str {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut n = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 == 0xE3 && i + 2 < bytes.len() {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            if b1 == 0x81 && b2 >= 0x81 && b2 <= 0xBF {
                if n + 3 > out.len() {
                    break;
                }
                out[n] = 0xE3;
                if b2 <= 0x9F {
                    out[n + 1] = 0x82;
                    out[n + 2] = b2 + 0x20;
                } else {
                    out[n + 1] = 0x83;
                    out[n + 2] = b2 - 0x20;
                }
                n += 3;
                i += 3;
                continue;
            } else if b1 == 0x82 && b2 >= 0x80 && b2 <= 0x96 {
                if n + 3 > out.len() {
                    break;
                }
                out[n] = 0xE3;
                out[n + 1] = 0x83;
                out[n + 2] = b2 + 0x20;
                n += 3;
                i += 3;
                continue;
            }
        }
        let clen = if b0 < 0x80 {
            1
        } else if b0 < 0xE0 {
            2
        } else if b0 < 0xF0 {
            3
        } else {
            4
        };
        if i + clen > bytes.len() || n + clen > out.len() {
            break;
        }
        out[n..n + clen].copy_from_slice(&bytes[i..i + clen]);
        n += clen;
        i += clen;
    }
    core::str::from_utf8(&out[..n]).unwrap_or("")
}

#[inline]
fn is_vowel_or_y(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

#[inline]
fn is_geminatable(b: u8) -> bool {
    b.is_ascii_lowercase() && !is_vowel_or_y(b) && b != b'n'
}

enum RomajiMatch {
    Exact(&'static str),
    Prefix,
    None,
}

#[inline]
fn romaji_lookup(r: &[u8]) -> RomajiMatch {
    let len = r.len();
    if len == 0 || len > 4 {
        return RomajiMatch::None;
    }
    let first = r[0].wrapping_sub(b'a');
    if first >= 26 {
        return RomajiMatch::None;
    }
    let (lo, hi) = ROMAJI_INDEX.1[first as usize];
    if lo == hi {
        return RomajiMatch::None;
    }
    let key = pack_romaji(r);
    let mask = !0u32 << ((4 - len) * 8);
    let slice = &ROMAJI_INDEX.0[lo as usize..hi as usize];
    match slice.binary_search_by_key(&key, |&(k, _)| k) {
        Ok(i) => RomajiMatch::Exact(slice[i].1),
        Err(i) => match slice.get(i) {
            Some(&(k, _)) if (k & mask) == key => RomajiMatch::Prefix,
            _ => RomajiMatch::None,
        },
    }
}

/// Japanese Romaji -> Hiragana/Katakana + Kanji conversion input method.
pub struct Japanese {
    kana: [u8; KANA_MAX],
    kana_len: usize,
    romaji: [u8; ROMAJI_MAX],
    romaji_len: usize,
    preedit: [u8; KANA_MAX + ROMAJI_MAX],
    preedit_len: usize,
    katakana_mode: bool,
    page: usize,
    selected: usize,
    commit: [u8; COMMIT_MAX],
    commit_len: usize,
}

impl Japanese {
    pub const fn new() -> Self {
        Self {
            kana: [0; KANA_MAX],
            kana_len: 0,
            romaji: [0; ROMAJI_MAX],
            romaji_len: 0,
            preedit: [0; KANA_MAX + ROMAJI_MAX],
            preedit_len: 0,
            katakana_mode: false,
            page: 0,
            selected: 0,
            commit: [0; COMMIT_MAX],
            commit_len: 0,
        }
    }

    pub fn active(&self) -> bool {
        self.kana_len != 0 || self.romaji_len != 0
    }

    pub fn hiragana(&self) -> &str {
        core::str::from_utf8(&self.kana[..self.kana_len]).unwrap_or("")
    }

    pub fn pending_romaji(&self) -> &str {
        core::str::from_utf8(&self.romaji[..self.romaji_len]).unwrap_or("")
    }

    pub fn preedit(&self) -> &str {
        core::str::from_utf8(&self.preedit[..self.preedit_len]).unwrap_or("")
    }

    pub fn committed(&self) -> &str {
        core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("")
    }

    pub fn page(&self) -> usize {
        self.page
    }

    pub fn selected(&self) -> usize {
        self.selected
    }

    pub fn is_katakana_mode(&self) -> bool {
        self.katakana_mode
    }

    /// Toggles direct Katakana entry mode (or converts active pre-edit mode).
    pub fn set_katakana_mode(&mut self, on: bool) {
        self.katakana_mode = on;
        self.sync_preedit();
    }

    /// Preedit underline spans: `confirmed_end` separates Kana from pending Romaji.
    pub fn preedit_underline(&self) -> PreeditUnderline<'_> {
        PreeditUnderline {
            text: self.preedit(),
            underline_start: 0,
            underline_end: self.preedit_len,
            confirmed_end: self.kana_len,
        }
    }

    fn sync_preedit(&mut self) {
        let mut n = 0usize;
        if self.katakana_mode {
            let mut kbuf = [0u8; KANA_MAX];
            let kt = hiragana_to_katakana(self.hiragana(), &mut kbuf);
            let kb = kt.as_bytes();
            let take = kb.len().min(self.preedit.len());
            self.preedit[..take].copy_from_slice(&kb[..take]);
            n += take;
        } else {
            let take = self.kana_len.min(self.preedit.len());
            self.preedit[..take].copy_from_slice(&self.kana[..take]);
            n += take;
        }
        let rtake = self.romaji_len.min(self.preedit.len() - n);
        self.preedit[n..n + rtake].copy_from_slice(&self.romaji[..rtake]);
        n += rtake;
        self.preedit_len = n;
    }

    fn push_kana(&mut self, s: &str) {
        let b = s.as_bytes();
        if self.kana_len + b.len() <= self.kana.len() {
            self.kana[self.kana_len..self.kana_len + b.len()].copy_from_slice(b);
            self.kana_len += b.len();
        }
    }

    fn flush_trailing_n(&mut self) {
        if self.romaji_len == 1 && self.romaji[0] == b'n' {
            self.push_kana("ん");
            self.romaji_len = 0;
            self.sync_preedit();
        }
    }

    /// Finds the longest Hiragana prefix in `self.kana` with a dictionary entry.
    fn dict_entry(&self) -> Option<(&'static str, usize)> {
        let h = self.hiragana();
        if h.is_empty() {
            return None;
        }
        let mut end = h.len().min(JP_INDEX.max_key_len);
        while end > 0 && !h.is_char_boundary(end) {
            end -= 1;
        }
        while end > 0 {
            if let Some(words) = lookup(&h[..end]) {
                return Some((words, end));
            }
            end = h[..end].char_indices().next_back().map_or(0, |(i, _)| i);
        }
        None
    }

    /// Collects static dictionary candidates + dynamic Hiragana/Katakana fallbacks into `buf`.
    fn fill_candidates<'a>(&'a self, kata_buf: &'a mut [u8; KANA_MAX], list: &mut [&'a str; 16]) -> (usize, usize) {
        let mut n = 0usize;
        let h = self.hiragana();
        if h.is_empty() {
            return (0, 0);
        }
        let mut covered = h.len();
        if let Some((words, cov)) = self.dict_entry() {
            covered = cov;
            for w in words.split(' ').filter(|w| !w.is_empty()) {
                if n < list.len() {
                    list[n] = w;
                    n += 1;
                }
            }
        }
        let target_h = &h[..covered];
        if !list[..n].contains(&target_h) && n < list.len() {
            list[n] = target_h;
            n += 1;
        }
        let kt = hiragana_to_katakana(target_h, kata_buf);
        if !kt.is_empty() && !list[..n].contains(&kt) && n < list.len() {
            list[n] = kt;
            n += 1;
        }
        (n, covered)
    }

    /// Returns the candidate popup for the current page.
    pub fn candidate_popup(&self) -> CandidatePopup {
        let mut kata_buf = [0u8; KANA_MAX];
        let mut all = [""; 16];
        let (total, _) = self.fill_candidates(&mut kata_buf, &mut all);
        let mut popup = CandidatePopup::empty(self.page, self.selected);
        if total == 0 {
            return popup;
        }
        let start = self.page.saturating_mul(PAGE);
        for item in all[..total].iter().skip(start).take(PAGE) {
            popup.push(item);
        }
        popup.total = total;
        popup.has_prev = self.page > 0;
        popup.has_next = start.saturating_add(PAGE) < total;
        popup
    }

    /// Iterator over candidates on the current page (consistent with [`crate::Pinyin::candidates`]).
    pub fn candidates(&self) -> impl Iterator<Item = &'static str> {
        let dict = self.dict_entry().map_or("", |e| e.0);
        dict.split(' ')
            .filter(|w| !w.is_empty())
            .skip(self.page.saturating_mul(PAGE))
            .take(PAGE)
    }

    fn set_commit(&mut self, text: &str) {
        let mut n = text.len().min(COMMIT_MAX);
        while n > 0 && !text.is_char_boundary(n) {
            n -= 1;
        }
        self.commit[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.commit_len = n;
    }

    fn choose(&mut self, index: usize) -> Outcome {
        let mut kata_buf = [0u8; KANA_MAX];
        let mut all = [""; 16];
        let (total, covered) = self.fill_candidates(&mut kata_buf, &mut all);
        let Some(abs_idx) = self.page.checked_mul(PAGE).and_then(|base| base.checked_add(index)) else {
            return Outcome::Changed;
        };
        if abs_idx >= total {
            return Outcome::Changed;
        }
        let chosen = all[abs_idx];
        let mut clen = chosen.len().min(COMMIT_MAX);
        while clen > 0 && !chosen.is_char_boundary(clen) {
            clen -= 1;
        }
        let mut commit_copy = [0u8; COMMIT_MAX];
        commit_copy[..clen].copy_from_slice(&chosen.as_bytes()[..clen]);
        self.commit[..clen].copy_from_slice(&commit_copy[..clen]);
        self.commit_len = clen;

        self.kana.copy_within(covered..self.kana_len, 0);
        self.kana_len -= covered;
        self.page = 0;
        self.selected = 0;
        self.sync_preedit();
        Outcome::Commit
    }

    fn feed_letter(&mut self, ch: u8) -> Outcome {
        let c = ch.to_ascii_lowercase();
        if self.romaji_len == ROMAJI_MAX {
            return Outcome::Changed;
        }

        // 'n' followed by non-vowel/non-y/non-n commits 'ん' before the consonant.
        if self.romaji_len == 1 && self.romaji[0] == b'n' && !is_vowel_or_y(c) && c != b'n' {
            self.push_kana("ん");
            self.romaji_len = 0;
        }

        // Double consonant (e.g. 'kk', 'tt', 'ss', 'pp') emits 'っ' and keeps the second.
        if self.romaji_len == 1 && self.romaji[0] == c && is_geminatable(c) {
            self.push_kana("っ");
            self.page = 0;
            self.selected = 0;
            self.sync_preedit();
            return Outcome::Changed;
        }

        self.romaji[self.romaji_len] = c;
        self.romaji_len += 1;

        match romaji_lookup(&self.romaji[..self.romaji_len]) {
            RomajiMatch::Exact(h) => {
                self.push_kana(h);
                self.romaji_len = 0;
            }
            RomajiMatch::Prefix => {}
            RomajiMatch::None => {
                // Try matching the new letter alone after dropping stale prefix.
                self.romaji[0] = c;
                self.romaji_len = 1;
                if let RomajiMatch::Exact(h) = romaji_lookup(&self.romaji[..1]) {
                    self.push_kana(h);
                    self.romaji_len = 0;
                }
            }
        }
        self.page = 0;
        self.selected = 0;
        self.sync_preedit();
        Outcome::Changed
    }

    pub fn key(&mut self, input: Input) -> Outcome {
        self.commit_len = 0;
        match input {
            Input::Letter(c) if c.is_ascii_alphabetic() => self.feed_letter(c),
            _ if !self.active() => Outcome::Pass,
            Input::Space => {
                self.flush_trailing_n();
                let sel = self.selected;
                self.choose(sel)
            }
            Input::Digit(d @ 1..=9) => {
                self.flush_trailing_n();
                self.choose(d as usize - 1)
            }
            Input::Enter => {
                self.flush_trailing_n();
                let mut tmp = [0u8; KANA_MAX + ROMAJI_MAX];
                let n = self.preedit_len.min(tmp.len());
                tmp[..n].copy_from_slice(&self.preedit[..n]);
                self.set_commit(core::str::from_utf8(&tmp[..n]).unwrap_or(""));
                self.kana_len = 0;
                self.romaji_len = 0;
                self.page = 0;
                self.selected = 0;
                self.sync_preedit();
                Outcome::Commit
            }
            Input::Backspace => {
                if self.romaji_len > 0 {
                    self.romaji_len -= 1;
                } else if self.kana_len > 0 {
                    let h = self.hiragana();
                    let prev = h.char_indices().next_back().map_or(0, |(i, _)| i);
                    self.kana_len = prev;
                }
                self.page = 0;
                self.selected = 0;
                self.sync_preedit();
                Outcome::Changed
            }
            Input::Escape => {
                self.kana_len = 0;
                self.romaji_len = 0;
                self.page = 0;
                self.selected = 0;
                self.sync_preedit();
                Outcome::Changed
            }
            Input::NextPage => {
                let mut kata_buf = [0u8; KANA_MAX];
                let mut all = [""; 16];
                let (total, _) = self.fill_candidates(&mut kata_buf, &mut all);
                let start = self.page.saturating_mul(PAGE);
                if start.saturating_add(PAGE) < total {
                    self.page += 1;
                    self.selected = 0;
                } else {
                    let count = total.saturating_sub(start).min(PAGE);
                    if count > 0 {
                        self.selected = (self.selected + 1) % count;
                    }
                }
                Outcome::Changed
            }
            Input::PrevPage => {
                if self.page > 0 {
                    self.page -= 1;
                    self.selected = 0;
                } else {
                    self.selected = self.selected.saturating_sub(1);
                }
                Outcome::Changed
            }
            Input::Other => Outcome::Changed,
            Input::Letter(_) | Input::Digit(_) => Outcome::Changed,
        }
    }
}

impl Default for Japanese {
    fn default() -> Self {
        Self::new()
    }
}
