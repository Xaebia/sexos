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

/// Binary-searches `data/japanese.txt` for space-separated conversion candidates for `kana`.
pub fn lookup(kana: &str) -> Option<&'static str> {
    if kana.is_empty() {
        return None;
    }
    let text = TEXT.as_bytes();
    let mut lo = 0usize;
    while lo < text.len() && text[lo] == b'#' {
        lo = text[lo..].iter().position(|&b| b == b'\n').map_or(text.len(), |i| lo + i + 1);
    }
    let mut hi = text.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let start = text[..mid].iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1).max(lo);
        let end = text[start..].iter().position(|&b| b == b'\n').map_or(text.len(), |i| start + i);
        let line = &TEXT[start..end];
        let (k, words) = line.split_once(' ').unwrap_or((line, ""));
        match k.as_bytes().cmp(kana.as_bytes()) {
            core::cmp::Ordering::Equal => return Some(words),
            core::cmp::Ordering::Less => lo = end + 1,
            core::cmp::Ordering::Greater => hi = start,
        }
    }
    None
}

/// Converts Hiragana (`ぁ..=ん`) in `src` to Katakana (`ァ..=ン`) into `out`, returning the slice.
pub fn hiragana_to_katakana<'a>(src: &str, out: &'a mut [u8]) -> &'a str {
    let mut n = 0usize;
    for ch in src.chars() {
        let kc = match ch as u32 {
            0x3041..=0x3096 => char::from_u32(ch as u32 + 0x60).unwrap_or(ch),
            _ => ch,
        };
        let mut buf = [0u8; 4];
        let s = kc.encode_utf8(&mut buf);
        if n + s.len() > out.len() {
            break;
        }
        out[n..n + s.len()].copy_from_slice(s.as_bytes());
        n += s.len();
    }
    core::str::from_utf8(&out[..n]).unwrap_or("")
}

fn is_vowel_or_y(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn is_geminatable(b: u8) -> bool {
    b.is_ascii_lowercase() && !is_vowel_or_y(b) && b != b'n'
}

fn romaji_exact(r: &str) -> Option<&'static str> {
    ROMAJI.iter().find(|&&(k, _)| k == r).map(|&(_, v)| v)
}

fn romaji_has_prefix(r: &str) -> bool {
    ROMAJI.iter().any(|&(k, _)| k.starts_with(r))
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
        for (idx, _) in h.char_indices().rev() {
            // Try full string first on the final char's end, then shorter prefixes.
            let _ = idx;
        }
        let mut end = h.len();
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
        let start = self.page * PAGE;
        for item in all[..total].iter().skip(start).take(PAGE) {
            popup.push(item);
        }
        popup.total = total;
        popup.has_prev = self.page > 0;
        popup.has_next = start + PAGE < total;
        popup
    }

    /// Iterator over candidates on the current page (consistent with [`crate::Pinyin::candidates`]).
    pub fn candidates(&self) -> impl Iterator<Item = &'static str> {
        let dict = self.dict_entry().map_or("", |e| e.0);
        dict.split(' ')
            .filter(|w| !w.is_empty())
            .skip(self.page * PAGE)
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
        let abs_idx = self.page * PAGE + index;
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

        let pending = core::str::from_utf8(&self.romaji[..self.romaji_len]).unwrap_or("");
        if let Some(h) = romaji_exact(pending) {
            self.push_kana(h);
            self.romaji_len = 0;
        } else if !romaji_has_prefix(pending) {
            // Try matching the new letter alone after dropping stale prefix.
            self.romaji[0] = c;
            self.romaji_len = 1;
            let single = core::str::from_utf8(&self.romaji[..1]).unwrap_or("");
            if let Some(h) = romaji_exact(single) {
                self.push_kana(h);
                self.romaji_len = 0;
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
                let popup = self.candidate_popup();
                if popup.has_next {
                    self.page += 1;
                    self.selected = 0;
                } else if popup.count > 0 {
                    self.selected = (self.selected + 1) % popup.count;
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
