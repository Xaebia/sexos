// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive differential parity tests against the verbatim `origin/master` baseline
//! plus same-process `--release` `black_box` benchmarks for `sex-ime`.

use core::hint::black_box;
use sex_ime::{
    hangul::{self, Hangul},
    japanese::{self, hiragana_to_katakana, Japanese},
    lookup, syllables,
    telex::Telex,
    CandidatePopup, Input, Pinyin, PREEDIT_MAX,
};
use std::time::Instant;

static PINYIN_TEXT: &str = include_str!("../data/pinyin.txt");
static JAPANESE_TEXT: &str = include_str!("../data/japanese.txt");

// ============================================================================
// Verbatim `origin/master` Baseline Implementation
// ============================================================================

mod baseline {
    use super::{JAPANESE_TEXT, PINYIN_TEXT};
    use sex_ime::{
        hangul::Outcome as HangulOutcome,
        japanese::{KANA_MAX, ROMAJI_MAX},
        CandidatePopup, Input, Outcome, COMMIT_MAX, PAGE, PREEDIT_MAX,
    };

    // --- Pinyin dict + syllables + Pinyin ---

    pub fn pinyin_lookup(key: &str) -> Option<&'static str> {
        let text = PINYIN_TEXT.as_bytes();
        let (mut lo, mut hi) = (0usize, text.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let start = text[..mid].iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1).max(lo);
            let end = text[start..].iter().position(|&b| b == b'\n').map_or(text.len(), |i| start + i);
            let line = &PINYIN_TEXT[start..end];
            let (k, words) = line.split_once(' ').unwrap_or((line, ""));
            match k.as_bytes().cmp(key.as_bytes()) {
                core::cmp::Ordering::Equal => return Some(words),
                core::cmp::Ordering::Less => lo = end.saturating_add(1),
                core::cmp::Ordering::Greater => hi = start,
            }
        }
        None
    }

    pub fn is_syllable(s: &str) -> bool {
        !s.is_empty() && s.len() <= 6 && !s.contains('-') && pinyin_lookup(s).is_some()
    }

    pub fn split(letters: &str, ends: &mut [usize]) -> usize {
        let n = letters.len();
        if n == 0 || n > PREEDIT_MAX || ends.is_empty() {
            return 0;
        }
        let bytes = letters.as_bytes();
        let mut best = [u8::MAX; PREEDIT_MAX + 1];
        let mut next = [0usize; PREEDIT_MAX + 1];
        best[n] = 0;
        for i in (0..n).rev() {
            if !bytes[i].is_ascii_lowercase() {
                continue;
            }
            for len in (1..=6usize.min(n - i)).rev() {
                let j = i + len;
                if best[j] != u8::MAX
                    && bytes[i..j].iter().all(u8::is_ascii_lowercase)
                    && is_syllable(&letters[i..j])
                    && best[j] + 1 < best[i]
                {
                    best[i] = best[j] + 1;
                    next[i] = j;
                }
            }
        }
        let mut count = 0;
        let mut i = 0;
        while i < n && count < ends.len() {
            if best[i] == u8::MAX {
                ends[count] = n;
                count += 1;
                break;
            }
            ends[count] = next[i];
            count += 1;
            i = next[i];
        }
        count
    }

    pub struct BaselinePinyin {
        preedit: [u8; PREEDIT_MAX],
        len: usize,
        page: usize,
        commit: [u8; COMMIT_MAX],
        commit_len: usize,
    }

    impl BaselinePinyin {
        pub const fn new() -> Self {
            Self { preedit: [0; PREEDIT_MAX], len: 0, page: 0, commit: [0; COMMIT_MAX], commit_len: 0 }
        }
        pub fn preedit(&self) -> &str { core::str::from_utf8(&self.preedit[..self.len]).unwrap_or("") }
        pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }
        pub fn page(&self) -> usize { self.page }
        fn entry(&self) -> Option<(&'static str, usize)> {
            let mut ends = [0usize; PREEDIT_MAX];
            let n = split(self.preedit(), &mut ends);
            if n == 0 { return None; }
            let mut key = [0u8; PREEDIT_MAX + 8];
            for take in (1..=n.min(2)).rev() {
                let mut k = 0;
                let mut from = 0;
                for &end in &ends[..take] {
                    if k != 0 { key[k] = b'-'; k += 1; }
                    let part = &self.preedit[from..end];
                    key[k..k + part.len()].copy_from_slice(part);
                    k += part.len();
                    from = end;
                }
                if let Some(words) = pinyin_lookup(core::str::from_utf8(&key[..k]).ok()?) {
                    return Some((words, ends[take - 1]));
                }
            }
            None
        }
        pub fn candidates(&self) -> impl Iterator<Item = &'static str> {
            let words = self.entry().map_or("", |e| e.0);
            words.split(' ').filter(|w| !w.is_empty()).skip(self.page * PAGE).take(PAGE)
        }
        pub fn candidate_popup(&self) -> CandidatePopup {
            let mut popup = CandidatePopup::empty(self.page, 0);
            let words = self.entry().map_or("", |e| e.0);
            let total = words.split(' ').filter(|w| !w.is_empty()).count();
            for w in self.candidates() {
                popup.push(w);
            }
            popup.total = total;
            popup.has_prev = self.page > 0;
            popup.has_next = (self.page + 1) * PAGE < total;
            popup
        }
        fn set_commit(&mut self, text: &str) {
            let mut n = text.len().min(COMMIT_MAX);
            while n > 0 && !text.is_char_boundary(n) { n -= 1; }
            self.commit[..n].copy_from_slice(&text.as_bytes()[..n]);
            self.commit_len = n;
        }
        fn choose(&mut self, index: usize) -> Outcome {
            let Some((words, covered)) = self.entry() else { return Outcome::Changed };
            let Some(pos) = self.page.checked_mul(PAGE).and_then(|base| base.checked_add(index)) else {
                return Outcome::Changed;
            };
            let Some(word) = words.split(' ').filter(|w| !w.is_empty()).nth(pos) else { return Outcome::Changed };
            self.set_commit(word);
            self.preedit.copy_within(covered..self.len, 0);
            self.len -= covered;
            self.page = 0;
            Outcome::Commit
        }
        pub fn key(&mut self, input: Input) -> Outcome {
            self.commit_len = 0;
            match input {
                Input::Letter(c) if c.is_ascii_lowercase() => {
                    if self.len == PREEDIT_MAX { return Outcome::Changed; }
                    self.preedit[self.len] = c; self.len += 1; self.page = 0;
                    Outcome::Changed
                }
                _ if self.len == 0 => Outcome::Pass,
                Input::Space => self.choose(0),
                Input::Digit(d @ 1..=9) => self.choose(d as usize - 1),
                Input::Enter => {
                    let mut letters = [0u8; PREEDIT_MAX];
                    let n = self.len;
                    letters[..n].copy_from_slice(&self.preedit[..n]);
                    self.set_commit(core::str::from_utf8(&letters[..n]).unwrap_or(""));
                    self.len = 0; self.page = 0;
                    Outcome::Commit
                }
                Input::Backspace => { self.len -= 1; self.page = 0; Outcome::Changed }
                Input::Escape => { self.len = 0; self.page = 0; Outcome::Changed }
                Input::NextPage => {
                    if let Some((words, _)) = self.entry() {
                        if let Some(next_start) = self.page.checked_add(1).and_then(|p| p.checked_mul(PAGE)) {
                            if words.split(' ').filter(|w| !w.is_empty()).nth(next_start).is_some() {
                                self.page += 1;
                            }
                        }
                    }
                    Outcome::Changed
                }
                Input::PrevPage => { self.page = self.page.saturating_sub(1); Outcome::Changed }
                _ => Outcome::Changed,
            }
        }
    }

    // --- Hangul ---

    const INITIALS: &[char] = &['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'];
    const VOWELS: &[char] = &['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ'];
    const FINALS: &[char] = &['\0', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'];
    const DOUBLE_FINALS: &[(char, char, char)] = &[
        ('ㄱ', 'ㅅ', 'ㄳ'), ('ㄴ', 'ㅈ', 'ㄵ'), ('ㄴ', 'ㅎ', 'ㄶ'), ('ㄹ', 'ㄱ', 'ㄺ'), ('ㄹ', 'ㅁ', 'ㄻ'), ('ㄹ', 'ㅂ', 'ㄼ'),
        ('ㄹ', 'ㅅ', 'ㄽ'), ('ㄹ', 'ㅌ', 'ㄾ'), ('ㄹ', 'ㅍ', 'ㄿ'), ('ㄹ', 'ㅎ', 'ㅀ'), ('ㅂ', 'ㅅ', 'ㅄ'),
    ];
    const DOUBLE_VOWELS: &[(char, char, char)] = &[
        ('ㅗ', 'ㅏ', 'ㅘ'), ('ㅗ', 'ㅐ', 'ㅙ'), ('ㅗ', 'ㅣ', 'ㅚ'), ('ㅜ', 'ㅓ', 'ㅝ'), ('ㅜ', 'ㅔ', 'ㅞ'), ('ㅜ', 'ㅣ', 'ㅟ'), ('ㅡ', 'ㅣ', 'ㅢ'),
    ];

    pub fn jamo(letter: u8, shift: bool) -> Option<char> {
        let c = letter.to_ascii_lowercase();
        if shift {
            match c { b'q' => return Some('ㅃ'), b'w' => return Some('ㅉ'), b'e' => return Some('ㄸ'), b'r' => return Some('ㄲ'), b't' => return Some('ㅆ'), b'o' => return Some('ㅒ'), b'p' => return Some('ㅖ'), _ => {} }
        }
        Some(match c {
            b'q' => 'ㅂ', b'w' => 'ㅈ', b'e' => 'ㄷ', b'r' => 'ㄱ', b't' => 'ㅅ', b'y' => 'ㅛ', b'u' => 'ㅕ', b'i' => 'ㅑ', b'o' => 'ㅐ', b'p' => 'ㅔ',
            b'a' => 'ㅁ', b's' => 'ㄴ', b'd' => 'ㅇ', b'f' => 'ㄹ', b'g' => 'ㅎ', b'h' => 'ㅗ', b'j' => 'ㅓ', b'k' => 'ㅏ', b'l' => 'ㅣ',
            b'z' => 'ㅋ', b'x' => 'ㅌ', b'c' => 'ㅊ', b'v' => 'ㅍ', b'b' => 'ㅠ', b'n' => 'ㅜ', b'm' => 'ㅡ',
            _ => return None,
        })
    }

    fn h_is_vowel(c: char) -> bool { VOWELS.contains(&c) }
    fn h_pos(list: &[char], c: char) -> Option<usize> { list.iter().position(|&x| x == c) }
    fn h_join(table: &[(char, char, char)], a: char, b: char) -> Option<char> { table.iter().find(|t| t.0 == a && t.1 == b).map(|t| t.2) }
    fn h_split(table: &[(char, char, char)], c: char) -> Option<(char, char)> { table.iter().find(|t| t.2 == c).map(|t| (t.0, t.1)) }

    #[derive(Clone, Copy, Default)]
    struct HSyllable { initial: Option<char>, vowel: Option<char>, last: Option<char> }
    impl HSyllable {
        fn empty(&self) -> bool { self.initial.is_none() && self.vowel.is_none() }
        fn text(&self) -> Option<char> {
            match (self.initial, self.vowel) {
                (Some(l), Some(v)) => {
                    let (l, v) = (h_pos(INITIALS, l)? as u32, h_pos(VOWELS, v)? as u32);
                    let t = self.last.and_then(|t| h_pos(FINALS, t)).unwrap_or(0) as u32;
                    char::from_u32(0xAC00 + (l * 21 + v) * 28 + t)
                }
                (Some(l), None) => Some(l),
                (None, Some(v)) => Some(v),
                (None, None) => None,
            }
        }
    }

    pub struct BaselineHangul {
        now: HSyllable,
        back: [HSyllable; 8],
        depth: usize,
        commit: [u8; 16],
        commit_len: usize,
        preedit: [u8; 4],
        preedit_len: usize,
    }
    impl BaselineHangul {
        pub const fn new() -> Self {
            const E: HSyllable = HSyllable { initial: None, vowel: None, last: None };
            Self { now: E, back: [E; 8], depth: 0, commit: [0; 16], commit_len: 0, preedit: [0; 4], preedit_len: 0 }
        }
        pub fn preedit(&self) -> &str { core::str::from_utf8(&self.preedit[..self.preedit_len]).unwrap_or("") }
        pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }
        fn refresh(&mut self) { self.preedit_len = self.now.text().map_or(0, |c| c.encode_utf8(&mut self.preedit).len()); }
        fn push_commit(&mut self, c: char) {
            let mut b = [0u8; 4];
            let s = c.encode_utf8(&mut b).as_bytes();
            if self.commit_len + s.len() <= self.commit.len() {
                self.commit[self.commit_len..self.commit_len + s.len()].copy_from_slice(s);
                self.commit_len += s.len();
            }
        }
        fn flush(&mut self, next: HSyllable) { if let Some(c) = self.now.text() { self.push_commit(c); } self.now = next; self.depth = 0; }
        fn remember(&mut self) { if self.depth < 8 { self.back[self.depth] = self.now; self.depth += 1; } }
        fn add(&mut self, j: char) -> HangulOutcome {
            let s = self.now;
            if h_is_vowel(j) {
                match (s.initial, s.vowel, s.last) {
                    (_, None, _) => { self.remember(); self.now.vowel = Some(j); }
                    (_, Some(v), None) => match h_join(DOUBLE_VOWELS, v, j) {
                        Some(d) => { self.remember(); self.now.vowel = Some(d); }
                        None => self.flush(HSyllable { vowel: Some(j), ..Default::default() }),
                    },
                    (Some(_), Some(_), Some(t)) => {
                        let (stay, moved) = match h_split(DOUBLE_FINALS, t) { Some((a, b)) => (Some(a), b), None => (None, t) };
                        self.now.last = stay;
                        self.flush(HSyllable { initial: Some(moved), vowel: Some(j), last: None });
                        self.back[0] = HSyllable { initial: Some(moved), ..Default::default() };
                        self.depth = 1;
                    }
                    (None, Some(_), Some(_)) => self.flush(HSyllable { vowel: Some(j), ..Default::default() }),
                }
            } else {
                match (s.initial, s.vowel, s.last) {
                    (None, None, _) => { self.remember(); self.now.initial = Some(j); }
                    (Some(_), None, _) | (None, Some(_), _) => self.flush(HSyllable { initial: Some(j), ..Default::default() }),
                    (Some(_), Some(_), None) if h_pos(FINALS, j).is_some() => { self.remember(); self.now.last = Some(j); }
                    (Some(_), Some(_), None) => self.flush(HSyllable { initial: Some(j), ..Default::default() }),
                    (Some(_), Some(_), Some(t)) => match h_join(DOUBLE_FINALS, t, j) {
                        Some(d) => { self.remember(); self.now.last = Some(d); }
                        None => self.flush(HSyllable { initial: Some(j), ..Default::default() }),
                    },
                }
            }
            self.refresh();
            if self.commit_len > 0 { HangulOutcome::Commit } else { HangulOutcome::Changed }
        }
        pub fn letter(&mut self, letter: u8, shift: bool) -> HangulOutcome {
            self.commit_len = 0;
            match jamo(letter, shift) { Some(j) => self.add(j), None => self.other() }
        }
        pub fn backspace(&mut self) -> HangulOutcome {
            self.commit_len = 0;
            if self.now.empty() { return HangulOutcome::Pass; }
            self.now = if self.depth > 0 { self.depth -= 1; self.back[self.depth] } else { HSyllable::default() };
            self.refresh();
            HangulOutcome::Changed
        }
        pub fn other(&mut self) -> HangulOutcome {
            self.commit_len = 0;
            if self.now.empty() { return HangulOutcome::Pass; }
            self.flush(HSyllable::default());
            self.refresh();
            HangulOutcome::CommitAndPass
        }
    }

    // --- Telex ---

    const TONED: &[(char, [char; 5])] = &[
        ('a', ['á', 'à', 'ả', 'ã', 'ạ']), ('ă', ['ắ', 'ằ', 'ẳ', 'ẵ', 'ặ']), ('â', ['ấ', 'ầ', 'ẩ', 'ẫ', 'ậ']),
        ('e', ['é', 'è', 'ẻ', 'ẽ', 'ẹ']), ('ê', ['ế', 'ề', 'ể', 'ễ', 'ệ']), ('i', ['í', 'ì', 'ỉ', 'ĩ', 'ị']),
        ('o', ['ó', 'ò', 'ỏ', 'õ', 'ọ']), ('ô', ['ố', 'ồ', 'ổ', 'ỗ', 'ộ']), ('ơ', ['ớ', 'ờ', 'ở', 'ỡ', 'ợ']),
        ('u', ['ú', 'ù', 'ủ', 'ũ', 'ụ']), ('ư', ['ứ', 'ừ', 'ử', 'ữ', 'ự']), ('y', ['ý', 'ỳ', 'ỷ', 'ỹ', 'ỵ']),
        ('A', ['Á', 'À', 'Ả', 'Ã', 'Ạ']), ('Ă', ['Ắ', 'Ằ', 'Ẳ', 'Ẵ', 'Ặ']), ('Â', ['Ấ', 'Ầ', 'Ẩ', 'Ẫ', 'Ậ']),
        ('E', ['É', 'È', 'Ẻ', 'Ẽ', 'Ẹ']), ('Ê', ['Ế', 'Ề', 'Ể', 'Ễ', 'Ệ']), ('I', ['Í', 'Ì', 'Ỉ', 'Ĩ', 'Ị']),
        ('O', ['Ó', 'Ò', 'Ỏ', 'Õ', 'Ọ']), ('Ô', ['Ố', 'Ồ', 'Ổ', 'Ỗ', 'Ộ']), ('Ơ', ['Ớ', 'Ờ', 'Ở', 'Ỡ', 'Ợ']),
        ('U', ['Ú', 'Ù', 'Ủ', 'Ũ', 'Ụ']), ('Ư', ['Ứ', 'Ừ', 'Ử', 'Ữ', 'Ự']), ('Y', ['Ý', 'Ỳ', 'Ỷ', 'Ỹ', 'Ỵ']),
    ];

    fn t_is_vowel(c: char) -> bool { TONED.iter().any(|t| t.0 == c) }
    fn t_lower(c: char) -> char { if c.is_ascii() { c.to_ascii_lowercase() } else { match c { 'Ă' => 'ă', 'Â' => 'â', 'Ê' => 'ê', 'Ô' => 'ô', 'Ơ' => 'ơ', 'Ư' => 'ư', 'Đ' => 'đ', c => c } } }
    fn t_upper_if(c: char, up: bool) -> char { if !up { return c; } match c { 'ă' => 'Ă', 'â' => 'Â', 'ê' => 'Ê', 'ô' => 'Ô', 'ơ' => 'Ơ', 'ư' => 'Ư', 'đ' => 'Đ', c => c.to_ascii_uppercase() } }
    fn t_modified(c: char) -> bool { matches!(t_lower(c), 'ă' | 'â' | 'ê' | 'ô' | 'ơ' | 'ư') }
    fn t_tone_of(key: u8) -> Option<u8> { match key.to_ascii_lowercase() { b's' => Some(1), b'f' => Some(2), b'r' => Some(3), b'x' => Some(4), b'j' => Some(5), _ => None } }

    struct TWord { chars: [char; 24], len: usize, tone: u8 }
    impl TWord {
        fn push(&mut self, c: char) { if self.len < 24 { self.chars[self.len] = c; self.len += 1; } }
        fn has_vowel(&self) -> bool { self.chars[..self.len].iter().any(|&c| t_is_vowel(c)) }
        fn last_plain(&self, base: char) -> Option<usize> { (0..self.len).rev().find(|&i| t_lower(self.chars[i]) == base) }
        fn tone_at(&self) -> Option<usize> {
            let c = &self.chars[..self.len];
            let mut first = None;
            let mut last = 0;
            for i in 0..c.len() {
                if !t_is_vowel(c[i]) { if first.is_some() { break; } continue; }
                let glide = i > 0 && i + 1 < c.len() && t_is_vowel(c[i + 1])
                    && ((t_lower(c[i]) == 'u' && t_lower(c[i - 1]) == 'q') || (t_lower(c[i]) == 'i' && t_lower(c[i - 1]) == 'g'));
                if glide && first.is_none() { continue; }
                if first.is_none() { first = Some(i); }
                last = i;
            }
            let first = first?;
            if let Some(i) = (first..=last).rev().find(|&i| t_modified(c[i])) { return Some(i); }
            let n = last - first + 1;
            let closed = last + 1 < c.len();
            Some(match n { 1 => first, _ if closed => last, 2 => first, _ => first + 1 })
        }
        fn write(&self, out: &mut [u8]) -> usize {
            let at = if self.tone > 0 { self.tone_at() } else { None };
            let mut n = 0;
            for (i, &c) in self.chars[..self.len].iter().enumerate() {
                let c = match at {
                    Some(t) if t == i => TONED.iter().find(|v| v.0 == c).map_or(c, |v| v.1[self.tone as usize - 1]),
                    _ => c,
                };
                let mut b = [0u8; 4];
                let s = c.encode_utf8(&mut b).as_bytes();
                if n + s.len() > out.len() { break; }
                out[n..n + s.len()].copy_from_slice(s);
                n += s.len();
            }
            n
        }
    }

    pub struct BaselineTelex {
        keys: [u8; 24],
        len: usize,
        text: [u8; 96],
        text_len: usize,
        commit: [u8; 96],
        commit_len: usize,
    }
    impl BaselineTelex {
        pub const fn new() -> Self { Self { keys: [0; 24], len: 0, text: [0; 96], text_len: 0, commit: [0; 96], commit_len: 0 } }
        pub fn preedit(&self) -> &str { core::str::from_utf8(&self.text[..self.text_len]).unwrap_or("") }
        pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }
        fn word(&self) -> TWord {
            let mut w = TWord { chars: ['\0'; 24], len: 0, tone: 0 };
            for &k in &self.keys[..self.len] {
                let up = k.is_ascii_uppercase();
                let lk = k.to_ascii_lowercase();
                if let Some(t) = t_tone_of(k).filter(|_| w.has_vowel()) {
                    if w.tone == t { w.tone = 0; w.push(k as char); } else { w.tone = t; }
                    continue;
                }
                match lk {
                    b'z' if w.tone != 0 => { w.tone = 0; continue; }
                    b'a' | b'e' | b'o' => {
                        if let Some(i) = w.last_plain(lk as char) {
                            let hat = match lk { b'a' => 'â', b'e' => 'ê', _ => 'ô' };
                            w.chars[i] = t_upper_if(hat, w.chars[i].is_ascii_uppercase());
                            continue;
                        }
                    }
                    b'w' => {
                        let c = &w.chars[..w.len];
                        let uo = (1..c.len()).rev().find(|&i| t_lower(c[i - 1]) == 'u' && t_lower(c[i]) == 'o');
                        if let Some(i) = uo {
                            w.chars[i - 1] = t_upper_if('ư', w.chars[i - 1].is_ascii_uppercase());
                            w.chars[i] = t_upper_if('ơ', w.chars[i].is_ascii_uppercase());
                            continue;
                        }
                        if let Some(i) = (0..w.len).rev().find(|&i| matches!(w.chars[i], 'a' | 'o' | 'u' | 'A' | 'O' | 'U')) {
                            let to = match t_lower(w.chars[i]) { 'a' => 'ă', 'o' => 'ơ', _ => 'ư' };
                            w.chars[i] = t_upper_if(to, w.chars[i].is_ascii_uppercase());
                            continue;
                        }
                        w.push(t_upper_if('ư', up));
                        continue;
                    }
                    b'd' if w.len == 1 && t_lower(w.chars[0]) == 'd' => {
                        w.chars[0] = t_upper_if('đ', w.chars[0].is_ascii_uppercase());
                        continue;
                    }
                    _ => {}
                }
                w.push(k as char);
            }
            w
        }
        fn refresh(&mut self) { let w = self.word(); self.text_len = w.write(&mut self.text); }
        pub fn letter(&mut self, letter: u8) -> HangulOutcome {
            self.commit_len = 0;
            if !letter.is_ascii_alphabetic() { return self.other(); }
            if self.len == 24 {
                self.other();
                let committed = self.commit_len;
                self.keys[0] = letter; self.len = 1; self.refresh();
                self.commit_len = committed;
                return HangulOutcome::Commit;
            }
            self.keys[self.len] = letter; self.len += 1; self.refresh();
            HangulOutcome::Changed
        }
        pub fn backspace(&mut self) -> HangulOutcome {
            self.commit_len = 0;
            if self.len == 0 { return HangulOutcome::Pass; }
            self.len -= 1; self.refresh();
            HangulOutcome::Changed
        }
        pub fn other(&mut self) -> HangulOutcome {
            self.commit_len = 0;
            if self.len == 0 { return HangulOutcome::Pass; }
            self.refresh();
            self.commit[..self.text_len].copy_from_slice(&self.text[..self.text_len]);
            self.commit_len = self.text_len;
            self.len = 0; self.text_len = 0;
            HangulOutcome::CommitAndPass
        }
    }

    // --- Japanese ---

    pub const ROMAJI: &[(&str, &str)] = &[
        ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
        ("la", "ぁ"), ("li", "ぃ"), ("lu", "ぅ"), ("le", "ぇ"), ("lo", "ぉ"),
        ("xa", "ぁ"), ("xi", "ぃ"), ("xu", "ぅ"), ("xe", "ぇ"), ("xo", "ぉ"),
        ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
        ("kya", "きゃ"), ("kyi", "きぃ"), ("kyu", "きゅ"), ("kye", "きぇ"), ("kyo", "きょ"),
        ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
        ("gya", "ぎゃ"), ("gyi", "ぎぃ"), ("gyu", "ぎゅ"), ("gye", "ぎぇ"), ("gyo", "ぎょ"),
        ("sa", "さ"), ("si", "し"), ("shi", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
        ("sya", "しゃ"), ("syi", "しぃ"), ("syu", "しゅ"), ("sye", "しぇ"), ("syo", "しょ"),
        ("sha", "しゃ"), ("shu", "しゅ"), ("she", "しぇ"), ("sho", "しょ"),
        ("za", "ざ"), ("zi", "じ"), ("ji", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
        ("zya", "じゃ"), ("zyu", "じゅ"), ("zye", "じぇ"), ("zyo", "じょ"),
        ("ja", "じゃ"), ("jya", "じゃ"), ("ju", "じゅ"), ("jyu", "じゅ"), ("je", "じぇ"), ("jo", "じょ"), ("jyo", "じょ"),
        ("ta", "た"), ("ti", "ち"), ("chi", "ち"), ("tu", "つ"), ("tsu", "つ"), ("te", "て"), ("to", "と"),
        ("tya", "ちゃ"), ("tyu", "ちゅ"), ("tye", "ちぇ"), ("tyo", "ちょ"),
        ("cha", "ちゃ"), ("chu", "ちゅ"), ("che", "ちぇ"), ("cho", "ちょ"),
        ("cya", "ちゃ"), ("cyu", "ちゅ"), ("cyo", "ちょ"),
        ("ltu", "っ"), ("ltsu", "っ"), ("xtu", "っ"), ("xtsu", "っ"),
        ("da", "だ"), ("di", "ぢ"), ("du", "づ"), ("de", "で"), ("do", "ど"),
        ("dya", "ぢゃ"), ("dyu", "ぢゅ"), ("dyo", "ぢょ"),
        ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
        ("nya", "にゃ"), ("nyu", "にゅ"), ("nye", "にぇ"), ("nyo", "にょ"),
        ("nn", "ん"), ("n'", "ん"), ("xn", "ん"),
        ("ha", "は"), ("hi", "ひ"), ("hu", "ふ"), ("fu", "ふ"), ("he", "へ"), ("ho", "ほ"),
        ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hye", "ひぇ"), ("hyo", "ひょ"),
        ("fa", "ふぁ"), ("fi", "ふぃ"), ("fe", "ふぇ"), ("fo", "ふぉ"),
        ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
        ("bya", "びゃ"), ("byu", "びゅ"), ("bye", "びぇ"), ("byo", "びょ"),
        ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
        ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pye", "ぴぇ"), ("pyo", "ぴょ"),
        ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
        ("mya", "みゃ"), ("myu", "みゅ"), ("mye", "みぇ"), ("myo", "みょ"),
        ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
        ("lya", "ゃ"), ("lyu", "ゅ"), ("lyo", "ょ"),
        ("xya", "ゃ"), ("xyu", "ゅ"), ("xyo", "ょ"),
        ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
        ("rya", "りゃ"), ("ryu", "りゅ"), ("rye", "りぇ"), ("ryo", "りょ"),
        ("wa", "わ"), ("wi", "うぃ"), ("we", "うぇ"), ("wo", "を"),
        ("va", "ヴぁ"), ("vi", "ヴぃ"), ("vu", "ヴ"), ("ve", "ヴぇ"), ("vo", "ヴぉ"),
        ("lwa", "ゎ"), ("xwa", "ゎ"),
    ];

    pub fn jp_lookup(kana: &str) -> Option<&'static str> {
        if kana.is_empty() { return None; }
        let text = JAPANESE_TEXT.as_bytes();
        let mut lo = 0usize;
        while lo < text.len() && text[lo] == b'#' {
            lo = text[lo..].iter().position(|&b| b == b'\n').map_or(text.len(), |i| lo + i + 1);
        }
        let mut hi = text.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let start = text[..mid].iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1).max(lo);
            let end = text[start..].iter().position(|&b| b == b'\n').map_or(text.len(), |i| start + i);
            let line = &JAPANESE_TEXT[start..end];
            let (k, words) = line.split_once(' ').unwrap_or((line, ""));
            match k.as_bytes().cmp(kana.as_bytes()) {
                core::cmp::Ordering::Equal => return Some(words),
                core::cmp::Ordering::Less => lo = end + 1,
                core::cmp::Ordering::Greater => hi = start,
            }
        }
        None
    }

    pub fn jp_hiragana_to_katakana<'a>(src: &str, out: &'a mut [u8]) -> &'a str {
        let mut n = 0usize;
        for ch in src.chars() {
            let kc = match ch as u32 {
                0x3041..=0x3096 => char::from_u32(ch as u32 + 0x60).unwrap_or(ch),
                _ => ch,
            };
            let mut buf = [0u8; 4];
            let s = kc.encode_utf8(&mut buf);
            if n + s.len() > out.len() { break; }
            out[n..n + s.len()].copy_from_slice(s.as_bytes());
            n += s.len();
        }
        core::str::from_utf8(&out[..n]).unwrap_or("")
    }

    fn is_vowel_or_y(b: u8) -> bool { matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y') }
    fn is_geminatable(b: u8) -> bool { b.is_ascii_lowercase() && !is_vowel_or_y(b) && b != b'n' }
    fn romaji_exact(r: &str) -> Option<&'static str> { ROMAJI.iter().find(|&&(k, _)| k == r).map(|&(_, v)| v) }
    fn romaji_has_prefix(r: &str) -> bool { ROMAJI.iter().any(|&(k, _)| k.starts_with(r)) }

    pub struct BaselineJapanese {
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
    impl BaselineJapanese {
        pub const fn new() -> Self {
            Self {
                kana: [0; KANA_MAX], kana_len: 0, romaji: [0; ROMAJI_MAX], romaji_len: 0,
                preedit: [0; KANA_MAX + ROMAJI_MAX], preedit_len: 0, katakana_mode: false,
                page: 0, selected: 0, commit: [0; COMMIT_MAX], commit_len: 0,
            }
        }
        pub fn active(&self) -> bool { self.kana_len != 0 || self.romaji_len != 0 }
        pub fn hiragana(&self) -> &str { core::str::from_utf8(&self.kana[..self.kana_len]).unwrap_or("") }
        pub fn preedit(&self) -> &str { core::str::from_utf8(&self.preedit[..self.preedit_len]).unwrap_or("") }
        pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }
        pub fn set_katakana_mode(&mut self, on: bool) { self.katakana_mode = on; self.sync_preedit(); }
        fn sync_preedit(&mut self) {
            let mut n = 0usize;
            if self.katakana_mode {
                let mut kbuf = [0u8; KANA_MAX];
                let kt = jp_hiragana_to_katakana(self.hiragana(), &mut kbuf);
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
        fn dict_entry(&self) -> Option<(&'static str, usize)> {
            let h = self.hiragana();
            if h.is_empty() { return None; }
            for (idx, _) in h.char_indices().rev() { let _ = idx; }
            let mut end = h.len();
            while end > 0 {
                if let Some(words) = jp_lookup(&h[..end]) { return Some((words, end)); }
                end = h[..end].char_indices().next_back().map_or(0, |(i, _)| i);
            }
            None
        }
        fn fill_candidates<'a>(&'a self, kata_buf: &'a mut [u8; KANA_MAX], list: &mut [&'a str; 16]) -> (usize, usize) {
            let mut n = 0usize;
            let h = self.hiragana();
            if h.is_empty() { return (0, 0); }
            let mut covered = h.len();
            if let Some((words, cov)) = self.dict_entry() {
                covered = cov;
                for w in words.split(' ').filter(|w| !w.is_empty()) {
                    if n < list.len() { list[n] = w; n += 1; }
                }
            }
            let target_h = &h[..covered];
            if !list[..n].contains(&target_h) && n < list.len() { list[n] = target_h; n += 1; }
            let kt = jp_hiragana_to_katakana(target_h, kata_buf);
            if !kt.is_empty() && !list[..n].contains(&kt) && n < list.len() { list[n] = kt; n += 1; }
            (n, covered)
        }
        pub fn candidate_popup(&self) -> CandidatePopup {
            let mut kata_buf = [0u8; KANA_MAX];
            let mut all = [""; 16];
            let (total, _) = self.fill_candidates(&mut kata_buf, &mut all);
            let mut popup = CandidatePopup::empty(self.page, self.selected);
            if total == 0 { return popup; }
            let start = self.page * PAGE;
            for item in all[..total].iter().skip(start).take(PAGE) { popup.push(item); }
            popup.total = total;
            popup.has_prev = self.page > 0;
            popup.has_next = start + PAGE < total;
            popup
        }
        fn set_commit(&mut self, text: &str) {
            let mut n = text.len().min(COMMIT_MAX);
            while n > 0 && !text.is_char_boundary(n) { n -= 1; }
            self.commit[..n].copy_from_slice(&text.as_bytes()[..n]);
            self.commit_len = n;
        }
        fn choose(&mut self, index: usize) -> Outcome {
            let mut kata_buf = [0u8; KANA_MAX];
            let mut all = [""; 16];
            let (total, covered) = self.fill_candidates(&mut kata_buf, &mut all);
            let abs_idx = self.page * PAGE + index;
            if abs_idx >= total { return Outcome::Changed; }
            let chosen = all[abs_idx];
            let mut clen = chosen.len().min(COMMIT_MAX);
            while clen > 0 && !chosen.is_char_boundary(clen) { clen -= 1; }
            let mut commit_copy = [0u8; COMMIT_MAX];
            commit_copy[..clen].copy_from_slice(&chosen.as_bytes()[..clen]);
            self.commit[..clen].copy_from_slice(&commit_copy[..clen]);
            self.commit_len = clen;
            self.kana.copy_within(covered..self.kana_len, 0);
            self.kana_len -= covered;
            self.page = 0; self.selected = 0; self.sync_preedit();
            Outcome::Commit
        }
        fn feed_letter(&mut self, ch: u8) -> Outcome {
            let c = ch.to_ascii_lowercase();
            if self.romaji_len == ROMAJI_MAX { return Outcome::Changed; }
            if self.romaji_len == 1 && self.romaji[0] == b'n' && !is_vowel_or_y(c) && c != b'n' {
                self.push_kana("ん"); self.romaji_len = 0;
            }
            if self.romaji_len == 1 && self.romaji[0] == c && is_geminatable(c) {
                self.push_kana("っ"); self.page = 0; self.selected = 0; self.sync_preedit();
                return Outcome::Changed;
            }
            self.romaji[self.romaji_len] = c; self.romaji_len += 1;
            let pending = core::str::from_utf8(&self.romaji[..self.romaji_len]).unwrap_or("");
            if let Some(h) = romaji_exact(pending) {
                self.push_kana(h); self.romaji_len = 0;
            } else if !romaji_has_prefix(pending) {
                self.romaji[0] = c; self.romaji_len = 1;
                let single = core::str::from_utf8(&self.romaji[..1]).unwrap_or("");
                if let Some(h) = romaji_exact(single) { self.push_kana(h); self.romaji_len = 0; }
            }
            self.page = 0; self.selected = 0; self.sync_preedit();
            Outcome::Changed
        }
        pub fn key(&mut self, input: Input) -> Outcome {
            self.commit_len = 0;
            match input {
                Input::Letter(c) if c.is_ascii_alphabetic() => self.feed_letter(c),
                _ if !self.active() => Outcome::Pass,
                Input::Space => { self.flush_trailing_n(); let sel = self.selected; self.choose(sel) }
                Input::Digit(d @ 1..=9) => { self.flush_trailing_n(); self.choose(d as usize - 1) }
                Input::Enter => {
                    self.flush_trailing_n();
                    let mut tmp = [0u8; KANA_MAX + ROMAJI_MAX];
                    let n = self.preedit_len.min(tmp.len());
                    tmp[..n].copy_from_slice(&self.preedit[..n]);
                    self.set_commit(core::str::from_utf8(&tmp[..n]).unwrap_or(""));
                    self.kana_len = 0; self.romaji_len = 0; self.page = 0; self.selected = 0; self.sync_preedit();
                    Outcome::Commit
                }
                Input::Backspace => {
                    if self.romaji_len > 0 { self.romaji_len -= 1; }
                    else if self.kana_len > 0 {
                        let h = self.hiragana();
                        let prev = h.char_indices().next_back().map_or(0, |(i, _)| i);
                        self.kana_len = prev;
                    }
                    self.page = 0; self.selected = 0; self.sync_preedit();
                    Outcome::Changed
                }
                Input::Escape => {
                    self.kana_len = 0; self.romaji_len = 0; self.page = 0; self.selected = 0; self.sync_preedit();
                    Outcome::Changed
                }
                Input::NextPage => {
                    let popup = self.candidate_popup();
                    if popup.has_next { self.page += 1; self.selected = 0; }
                    else if popup.count > 0 { self.selected = (self.selected + 1) % popup.count; }
                    Outcome::Changed
                }
                Input::PrevPage => {
                    if self.page > 0 { self.page -= 1; self.selected = 0; }
                    else { self.selected = self.selected.saturating_sub(1); }
                    Outcome::Changed
                }
                _ => Outcome::Changed,
            }
        }
    }
}

// ============================================================================
// Exhaustive Differential Parity Tests
// ============================================================================

#[test]
fn parity_pinyin_dict_every_line_and_misses() {
    let mut lines_checked = 0usize;
    for line in PINYIN_TEXT.lines() {
        if line.is_empty() {
            continue;
        }
        let (key, words) = line.split_once(' ').expect("key space words");
        assert_eq!(lookup(key), Some(words), "exact hit failed for {key:?}");
        assert_eq!(lookup(key), baseline::pinyin_lookup(key));
        if !key.contains('-') {
            assert!(syllables::is_syllable(key), "missing single syllable {key:?}");
        }
        lines_checked += 1;
    }
    assert_eq!(lines_checked, 34_963);

    // Misses, malformed keys, C1 >= 0x7F, UTF-8, > MAX_KEY_LEN
    for miss in [
        "", "-", "a-", "-a", "a-a-a", "ni-hao-ma", "zzz", "zh", "sh", "ch", "v", "u", "i",
        "ni-zzz", "zzz-ni", "A", "Ni", "a ", " a", "zhuang-shuang", "aaaaaaaaaaaaaaa",
        "\x7f", "你", "a-你", "é", "a-b", "zuo-zzz", "a-zuo",
    ] {
        assert_eq!(lookup(miss), baseline::pinyin_lookup(miss), "miss mismatch for {miss:?}");
        assert_eq!(syllables::is_syllable(miss), baseline::is_syllable(miss), "is_syllable({miss:?})");
    }
}

#[test]
fn parity_pinyin_syllables_and_stateful_typing() {
    let samples = [
        "", "a", "zh", "nihao", "zhongguoren", "xian", "woaini", "shuangzhuang",
        "beijinghuanyingni", "xuesheng", "changan", "fangan", "tiananmen",
        "qwertzuiop", "nihao你好", "é", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ];
    for s in samples {
        let mut e_new = [0usize; PREEDIT_MAX];
        let mut e_old = [0usize; PREEDIT_MAX];
        let n_new = syllables::split(s, &mut e_new);
        let n_old = baseline::split(s, &mut e_old);
        assert_eq!(&e_new[..n_new], &e_old[..n_old], "split({s:?})");
    }

    // Stateful Pinyin parity
    let mut new_p = Pinyin::new();
    let mut old_p = baseline::BaselinePinyin::new();
    let script: &[Input] = &[
        Input::Space, Input::Digit(1), Input::Backspace,
        Input::Letter(b'z'), Input::Letter(b'h'), Input::Letter(b'o'), Input::Letter(b'n'), Input::Letter(b'g'),
        Input::Letter(b'g'), Input::Letter(b'u'), Input::Letter(b'o'),
        Input::Letter(b'r'), Input::Letter(b'e'), Input::Letter(b'n'),
        Input::NextPage, Input::PrevPage, Input::Space,
        Input::Digit(2),
        Input::Letter(b's'), Input::Letter(b'h'), Input::Letter(b'i'),
        Input::NextPage, Input::NextPage, Input::PrevPage, Input::Digit(5),
        Input::Letter(b'n'), Input::Letter(b'i'), Input::Letter(b'h'), Input::Letter(b'a'), Input::Letter(b'o'),
        Input::Backspace, Input::Enter,
        Input::Letter(b'a'), Input::Letter(b'b'), Input::Escape,
    ];
    for &inp in script {
        assert_eq!(new_p.key(inp), old_p.key(inp), "Pinyin key({inp:?})");
        assert_eq!(new_p.preedit(), old_p.preedit());
        assert_eq!(new_p.committed(), old_p.committed());
        assert_eq!(new_p.page(), old_p.page());
        assert_eq!(new_p.candidate_popup(), old_p.candidate_popup());
        assert_eq!(new_p.candidates().collect::<Vec<_>>(), old_p.candidates().collect::<Vec<_>>());
    }

    // CandidatePopup::push UTF-8 boundary safety (>48 bytes of CJK must stay valid UTF-8!)
    let mut popup = CandidatePopup::empty(0, 0);
    let long_cjk = "漢".repeat(20); // 60 bytes
    popup.push(&long_cjk);
    let got = popup.get(0).expect("must remain valid UTF-8 after truncation");
    assert_eq!(got.len(), 48); // 16 * 3 = 48
    let long_4b = "😀".repeat(15); // 60 bytes
    popup.push(&long_4b);
    let got4 = popup.get(1).expect("4-byte UTF-8 truncation");
    assert_eq!(got4.len(), 48);
    let odd_cjk = format!("a{}", "漢".repeat(20)); // 1 + 60 = 61 bytes; byte 48 is mid-char
    popup.push(&odd_cjk);
    let got_odd = popup.get(2).expect("mid-char boundary snapped cleanly");
    assert_eq!(got_odd.len(), 46); // 1 + 15 * 3 = 46
}

#[test]
fn parity_hangul_and_telex_exhaustive() {
    for b in 0u8..=255 {
        for shift in [false, true] {
            assert_eq!(hangul::jamo(b, shift), baseline::jamo(b, shift), "jamo({b:#x}, {shift})");
        }
    }

    let mut nh = Hangul::new();
    let mut oh = baseline::BaselineHangul::new();
    let h_stream = "gksrmf dkssudgktpdy tkfkdgo dlfrdj dlfrj rhkwp Rk gksrnr djwl rr k gks<<< Ektl Qkrtm";
    for b in h_stream.bytes() {
        let (r1, r2) = if b == b' ' {
            (nh.other(), oh.other())
        } else if b == b'<' {
            (nh.backspace(), oh.backspace())
        } else {
            (nh.letter(b, b.is_ascii_uppercase()), oh.letter(b, b.is_ascii_uppercase()))
        };
        assert_eq!(r1, r2);
        assert_eq!(nh.preedit(), oh.preedit());
        assert_eq!(nh.committed(), oh.committed());
    }
    for b in 0u8..=255 {
        assert_eq!(nh.letter(b, b & 1 != 0), oh.letter(b, b & 1 != 0));
        assert_eq!(nh.preedit(), oh.preedit());
        assert_eq!(nh.committed(), oh.committed());
        if b % 13 == 0 {
            assert_eq!(nh.backspace(), oh.backspace());
        }
        if b % 29 == 0 {
            assert_eq!(nh.other(), oh.other());
        }
    }

    let mut nt = Telex::new();
    let mut ot = baseline::BaselineTelex::new();
    let t_stream = "Vieetj Nam tieengs Vieetj xin chaof nguwowif ddaats nuwowcs hoaf toans quyeenf gias mias ngoaif Ddoongf vieejt ass asz s w vieetj< aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ";
    for b in t_stream.bytes() {
        let (r1, r2) = if b == b' ' {
            (nt.other(), ot.other())
        } else if b == b'<' {
            (nt.backspace(), ot.backspace())
        } else {
            (nt.letter(b), ot.letter(b))
        };
        assert_eq!(r1, r2);
        assert_eq!(nt.preedit(), ot.preedit());
        assert_eq!(nt.committed(), ot.committed());
    }
    for b in 0u8..=255 {
        assert_eq!(nt.letter(b), ot.letter(b));
        assert_eq!(nt.preedit(), ot.preedit());
        assert_eq!(nt.committed(), ot.committed());
    }
}

#[test]
fn parity_japanese_dict_kana_and_stateful_typing() {
    for line in JAPANESE_TEXT.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let key = line.split_once(' ').map_or(line, |(k, _)| k);
        assert_eq!(japanese::lookup(key), baseline::jp_lookup(key), "jp_lookup({key:?})");
    }
    for miss in ["", "#", "a", "あいうえおかきくけこ", "んんん", "アイウ", "日本語", "\x7f"] {
        assert_eq!(japanese::lookup(miss), baseline::jp_lookup(miss), "jp_lookup miss({miss:?})");
    }

    // Exhaustive hiragana_to_katakana across all 0x3040..=0x30A0 + mixed strings + tight out buffers
    let all_hira: String = (0x3040u32..=0x30A0).filter_map(char::from_u32).collect();
    for cap in [0usize, 1, 2, 3, 4, 5, 16, 64, 512] {
        let mut b1 = vec![0u8; cap];
        let mut b2 = vec![0u8; cap];
        assert_eq!(
            hiragana_to_katakana(&all_hira, &mut b1),
            baseline::jp_hiragana_to_katakana(&all_hira, &mut b2),
            "hiragana_to_katakana cap={cap}"
        );
    }
    let mixed = "abcにほんご123日本語😀ぁんゖxyz";
    let mut b1 = [0u8; 128];
    let mut b2 = [0u8; 128];
    assert_eq!(hiragana_to_katakana(mixed, &mut b1), baseline::jp_hiragana_to_katakana(mixed, &mut b2));

    // Type every single Romaji sequence + complex words + katakana_mode + NextPage/PrevPage/Space/Digit/Enter/Backspace/Escape
    let mut nj = Japanese::new();
    let mut oj = baseline::BaselineJapanese::new();
    for &(rom, _) in baseline::ROMAJI {
        if rom.contains('\'') {
            continue;
        }
        for b in rom.bytes() {
            assert_eq!(nj.key(Input::Letter(b)), oj.key(Input::Letter(b)));
            assert_eq!(nj.preedit(), oj.preedit());
        }
        assert_eq!(nj.key(Input::Escape), oj.key(Input::Escape));
    }

    let words = ["nihongo", "watashi", "kitte", "arigatou", "tokyo", "nani", "konnichiwa", "shinkansen", "qqzxa"];
    for (idx, w) in words.iter().enumerate() {
        let km = idx % 2 == 1;
        nj.set_katakana_mode(km);
        oj.set_katakana_mode(km);
        for b in w.bytes() {
            assert_eq!(nj.key(Input::Letter(b)), oj.key(Input::Letter(b)));
            assert_eq!(nj.preedit(), oj.preedit());
            assert_eq!(nj.candidate_popup(), oj.candidate_popup());
        }
        assert_eq!(nj.key(Input::NextPage), oj.key(Input::NextPage));
        assert_eq!(nj.key(Input::NextPage), oj.key(Input::NextPage));
        assert_eq!(nj.key(Input::PrevPage), oj.key(Input::PrevPage));
        let fin = match idx % 3 {
            0 => Input::Space,
            1 => Input::Digit(2),
            _ => Input::Enter,
        };
        assert_eq!(nj.key(fin), oj.key(fin));
        assert_eq!(nj.committed(), oj.committed());
        assert_eq!(nj.preedit(), oj.preedit());
        assert_eq!(nj.key(Input::Escape), oj.key(Input::Escape));
    }
}

// ============================================================================
// Same-Process `--release` Benchmarks
// ============================================================================

#[test]
fn bench_sex_ime_before_vs_after() {
    // 1. Pinyin: typing + candidate_popup across realistic Mandarin phrases
    let phrases = ["nihao", "zhongguoren", "beijing", "xuesheng", "shuangzhuang", "woaini", "tiananmen", "renmin"];
    let iters_py = 2_000usize;

    let t0 = Instant::now();
    let mut py_old = 0usize;
    for _ in 0..iters_py {
        for &p in &phrases {
            let mut ime = baseline::BaselinePinyin::new();
            for b in black_box(p).bytes() {
                let _ = ime.key(Input::Letter(b));
                py_old ^= ime.candidate_popup().total;
            }
            let _ = ime.key(Input::Space);
            py_old ^= ime.committed().len();
        }
    }
    let old_py_ns = t0.elapsed().as_nanos() as f64 / (iters_py * phrases.len()) as f64;

    let t0 = Instant::now();
    let mut py_new = 0usize;
    for _ in 0..iters_py {
        for &p in &phrases {
            let mut ime = Pinyin::new();
            for b in black_box(p).bytes() {
                let _ = ime.key(Input::Letter(b));
                py_new ^= ime.candidate_popup().total;
            }
            let _ = ime.key(Input::Space);
            py_new ^= ime.committed().len();
        }
    }
    let new_py_ns = t0.elapsed().as_nanos() as f64 / (iters_py * phrases.len()) as f64;
    assert_eq!(py_old, py_new);

    // 2. Hangul: typing Korean sentences
    let h_text = b"dkssudgktpdy gksrmf tkfkdgo dlfrdj rhkwp gksrnr djwl ";
    let iters_h = 20_000usize;
    let t0 = Instant::now();
    let mut h_old = 0usize;
    for _ in 0..iters_h {
        let mut h = baseline::BaselineHangul::new();
        for &b in black_box(h_text) {
            if b == b' ' { let _ = h.other(); } else { let _ = h.letter(b, false); }
            h_old ^= h.preedit().len() ^ h.committed().len();
        }
    }
    let old_h_ns = t0.elapsed().as_nanos() as f64 / (iters_h * h_text.len()) as f64;

    let t0 = Instant::now();
    let mut h_new = 0usize;
    for _ in 0..iters_h {
        let mut h = Hangul::new();
        for &b in black_box(h_text) {
            if b == b' ' { let _ = h.other(); } else { let _ = h.letter(b, false); }
            h_new ^= h.preedit().len() ^ h.committed().len();
        }
    }
    let new_h_ns = t0.elapsed().as_nanos() as f64 / (iters_h * h_text.len()) as f64;
    assert_eq!(h_old, h_new);

    // 3. Telex: typing Vietnamese sentences
    let t_text = b"Vieetj Nam tieengs Vieetj xin chaof nguwowif ddaats nuwowcs quyeenf ngoaif ";
    let iters_t = 10_000usize;
    let t0 = Instant::now();
    let mut t_old = 0usize;
    for _ in 0..iters_t {
        let mut t = baseline::BaselineTelex::new();
        for &b in black_box(t_text) {
            if b == b' ' { let _ = t.other(); } else { let _ = t.letter(b); }
            t_old ^= t.preedit().len() ^ t.committed().len();
        }
    }
    let old_t_ns = t0.elapsed().as_nanos() as f64 / (iters_t * t_text.len()) as f64;

    let t0 = Instant::now();
    let mut t_new = 0usize;
    for _ in 0..iters_t {
        let mut t = Telex::new();
        for &b in black_box(t_text) {
            if b == b' ' { let _ = t.other(); } else { let _ = t.letter(b); }
            t_new ^= t.preedit().len() ^ t.committed().len();
        }
    }
    let new_t_ns = t0.elapsed().as_nanos() as f64 / (iters_t * t_text.len()) as f64;
    assert_eq!(t_old, t_new);

    // 4. Japanese: typing Romaji + candidate_popup + NextPage + Space
    let jp_words = ["nihongo", "watashi", "arigatou", "kitte", "ashita", "atarashii", "sensei", "shinkansen"];
    let iters_jp = 5_000usize;
    let t0 = Instant::now();
    let mut jp_old = 0usize;
    for _ in 0..iters_jp {
        for &w in &jp_words {
            let mut j = baseline::BaselineJapanese::new();
            for b in black_box(w).bytes() {
                let _ = j.key(Input::Letter(b));
            }
            jp_old ^= j.candidate_popup().total;
            let _ = j.key(Input::NextPage);
            let _ = j.key(Input::Space);
            jp_old ^= j.committed().len();
        }
    }
    let old_jp_ns = t0.elapsed().as_nanos() as f64 / (iters_jp * jp_words.len()) as f64;

    let t0 = Instant::now();
    let mut jp_new = 0usize;
    for _ in 0..iters_jp {
        for &w in &jp_words {
            let mut j = Japanese::new();
            for b in black_box(w).bytes() {
                let _ = j.key(Input::Letter(b));
            }
            jp_new ^= j.candidate_popup().total;
            let _ = j.key(Input::NextPage);
            let _ = j.key(Input::Space);
            jp_new ^= j.committed().len();
        }
    }
    let new_jp_ns = t0.elapsed().as_nanos() as f64 / (iters_jp * jp_words.len()) as f64;
    assert_eq!(jp_old, jp_new);

    println!(
        "[bench.sex_ime] Pinyin(phrase): {:.1} ns -> {:.1} ns ({:.2}x) | Hangul(key): {:.1} ns -> {:.1} ns ({:.2}x) | Telex(key): {:.1} ns -> {:.1} ns ({:.2}x) | Japanese(word): {:.1} ns -> {:.1} ns ({:.2}x)",
        old_py_ns, new_py_ns, old_py_ns / new_py_ns.max(0.01),
        old_h_ns, new_h_ns, old_h_ns / new_h_ns.max(0.01),
        old_t_ns, new_t_ns, old_t_ns / new_t_ns.max(0.01),
        old_jp_ns, new_jp_ns, old_jp_ns / new_jp_ns.max(0.01),
    );
}
