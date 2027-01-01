// SPDX-License-Identifier: GPL-3.0-only
//! Korean by the standard 2-set (Dubeolsik, KS X 5002) keyboard: consonant and vowel
//! keys build one syllable at a time in the pre-edit; a key that cannot join it
//! commits the syllable and starts the next. `gksrmf` types 한글. A final consonant
//! followed by a vowel moves to the next syllable (`dkssud` → 안녕), double finals
//! split (`dlfrdj` → 읽어). Backspace takes back the last jamo; Space, Enter,
//! digits and punctuation commit the syllable and then do what they always do.
//! No allocation; Shell owns one [`Hangul`].

/// What a key did (see [`Hangul::key`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Not the method's: the program gets the key as usual.
    Pass,
    /// The pre-edit changed.
    Changed,
    /// Text to commit ([`Hangul::committed`]); the pre-edit may hold the next syllable.
    Commit,
    /// Commit the text, then give the program the key as usual.
    CommitAndPass,
}

/// Compatibility jamo: initials U+3131..=U+314E, vowels U+314F..=U+3163, finals (index 0 is "none").
const INITIALS: &[char] = &['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'];
const FINALS: &[char] = &['\0', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'];
const DOUBLE_FINALS: &[(char, char, char)] = &[
    ('ㄱ', 'ㅅ', 'ㄳ'), ('ㄴ', 'ㅈ', 'ㄵ'), ('ㄴ', 'ㅎ', 'ㄶ'), ('ㄹ', 'ㄱ', 'ㄺ'), ('ㄹ', 'ㅁ', 'ㄻ'), ('ㄹ', 'ㅂ', 'ㄼ'),
    ('ㄹ', 'ㅅ', 'ㄽ'), ('ㄹ', 'ㅌ', 'ㄾ'), ('ㄹ', 'ㅍ', 'ㄿ'), ('ㄹ', 'ㅎ', 'ㅀ'), ('ㅂ', 'ㅅ', 'ㅄ'),
];

const CONS_BASE: u32 = 0x3131;
const CONS_SPAN: usize = 30; // U+3131 ('ㄱ')..=U+314E ('ㅎ')
const VOWEL_BASE: u32 = 0x314F;
const VOWEL_SPAN: u32 = 21; // U+314F ('ㅏ')..=U+3163 ('ㅣ')

const JAMO_PLAIN: [char; 26] = [
    'ㅁ', 'ㅠ', 'ㅊ', 'ㅇ', 'ㄷ', 'ㄹ', 'ㅎ', 'ㅗ', 'ㅑ', 'ㅓ', 'ㅏ', 'ㅣ', 'ㅡ',
    'ㅜ', 'ㅐ', 'ㅔ', 'ㅂ', 'ㄱ', 'ㄴ', 'ㅅ', 'ㅕ', 'ㅍ', 'ㅈ', 'ㅌ', 'ㅛ', 'ㅋ',
];
const JAMO_SHIFT: [char; 26] = [
    'ㅁ', 'ㅠ', 'ㅊ', 'ㅇ', 'ㄸ', 'ㄹ', 'ㅎ', 'ㅗ', 'ㅑ', 'ㅓ', 'ㅏ', 'ㅣ', 'ㅡ',
    'ㅜ', 'ㅒ', 'ㅖ', 'ㅃ', 'ㄲ', 'ㄴ', 'ㅆ', 'ㅕ', 'ㅍ', 'ㅉ', 'ㅌ', 'ㅛ', 'ㅋ',
];

const fn build_initial_idx() -> [u8; CONS_SPAN] {
    let mut lut = [0xFFu8; CONS_SPAN];
    let mut i = 0;
    while i < INITIALS.len() {
        lut[(INITIALS[i] as u32 - CONS_BASE) as usize] = i as u8;
        i += 1;
    }
    lut
}

const fn build_final_idx() -> [u8; CONS_SPAN] {
    let mut lut = [0u8; CONS_SPAN];
    let mut i = 1;
    while i < FINALS.len() {
        lut[(FINALS[i] as u32 - CONS_BASE) as usize] = i as u8;
        i += 1;
    }
    lut
}

const fn build_split_final() -> [(char, char); CONS_SPAN] {
    let mut lut = [('\0', '\0'); CONS_SPAN];
    let mut i = 0;
    while i < DOUBLE_FINALS.len() {
        let (a, b, c) = DOUBLE_FINALS[i];
        lut[(c as u32 - CONS_BASE) as usize] = (a, b);
        i += 1;
    }
    lut
}

const INITIAL_IDX: [u8; CONS_SPAN] = build_initial_idx();
const FINAL_IDX: [u8; CONS_SPAN] = build_final_idx();
const SPLIT_FINAL: [(char, char); CONS_SPAN] = build_split_final();

/// The jamo a key types on the 2-set layout (`shift` for the five doubled ones).
#[inline]
pub fn jamo(letter: u8, shift: bool) -> Option<char> {
    let idx = (letter | 0x20).wrapping_sub(b'a');
    if idx < 26 {
        Some(if shift { JAMO_SHIFT[idx as usize] } else { JAMO_PLAIN[idx as usize] })
    } else {
        None
    }
}

#[inline]
fn is_vowel(c: char) -> bool {
    (c as u32).wrapping_sub(VOWEL_BASE) < VOWEL_SPAN
}

#[inline]
fn initial_idx(c: char) -> Option<u32> {
    let off = (c as u32).wrapping_sub(CONS_BASE);
    if off < CONS_SPAN as u32 {
        let v = INITIAL_IDX[off as usize];
        if v != 0xFF {
            return Some(v as u32);
        }
    }
    None
}

#[inline]
fn vowel_idx(c: char) -> Option<u32> {
    let off = (c as u32).wrapping_sub(VOWEL_BASE);
    if off < VOWEL_SPAN { Some(off) } else { None }
}

#[inline]
fn final_idx(c: char) -> u32 {
    let off = (c as u32).wrapping_sub(CONS_BASE);
    if off < CONS_SPAN as u32 { FINAL_IDX[off as usize] as u32 } else { 0 }
}

#[inline]
fn join_vowel(a: char, b: char) -> Option<char> {
    match a {
        'ㅗ' => match b { 'ㅏ' => Some('ㅘ'), 'ㅐ' => Some('ㅙ'), 'ㅣ' => Some('ㅚ'), _ => None },
        'ㅜ' => match b { 'ㅓ' => Some('ㅝ'), 'ㅔ' => Some('ㅞ'), 'ㅣ' => Some('ㅟ'), _ => None },
        'ㅡ' if b == 'ㅣ' => Some('ㅢ'),
        _ => None,
    }
}

#[inline]
fn join_final(a: char, b: char) -> Option<char> {
    match a {
        'ㄱ' if b == 'ㅅ' => Some('ㄳ'),
        'ㄴ' => match b { 'ㅈ' => Some('ㄵ'), 'ㅎ' => Some('ㄶ'), _ => None },
        'ㄹ' => match b {
            'ㄱ' => Some('ㄺ'), 'ㅁ' => Some('ㄻ'), 'ㅂ' => Some('ㄼ'),
            'ㅅ' => Some('ㄽ'), 'ㅌ' => Some('ㄾ'), 'ㅍ' => Some('ㄿ'), 'ㅎ' => Some('ㅀ'),
            _ => None,
        },
        'ㅂ' if b == 'ㅅ' => Some('ㅄ'),
        _ => None,
    }
}

#[inline]
fn split_final(c: char) -> Option<(char, char)> {
    let off = (c as u32).wrapping_sub(CONS_BASE);
    if off < CONS_SPAN as u32 {
        let pair = SPLIT_FINAL[off as usize];
        if pair.0 != '\0' {
            return Some(pair);
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Syllable { initial: Option<char>, vowel: Option<char>, last: Option<char> }

impl Syllable {
    #[inline]
    fn empty(&self) -> bool { self.initial.is_none() && self.vowel.is_none() }
    /// The syllable as one character: a full block, or a lone jamo.
    #[inline]
    fn text(&self) -> Option<char> {
        match (self.initial, self.vowel) {
            (Some(l), Some(v)) => {
                let (l, v) = (initial_idx(l)?, vowel_idx(v)?);
                let t = self.last.map_or(0, final_idx);
                char::from_u32(0xAC00 + (l * 21 + v) * 28 + t)
            }
            (Some(l), None) => Some(l),
            (None, Some(v)) => Some(v),
            (None, None) => None,
        }
    }
}

const HISTORY: usize = 8;

pub struct Hangul {
    now: Syllable,
    /// The syllable before each jamo of `now` was added (Backspace).
    back: [Syllable; HISTORY],
    depth: usize,
    commit: [u8; 16],
    commit_len: usize,
    preedit: [u8; 4],
    preedit_len: usize,
}

impl Default for Hangul {
    fn default() -> Self { Self::new() }
}

impl Hangul {
    pub const fn new() -> Self {
        const E: Syllable = Syllable { initial: None, vowel: None, last: None };
        Self { now: E, back: [E; HISTORY], depth: 0, commit: [0; 16], commit_len: 0, preedit: [0; 4], preedit_len: 0 }
    }
    #[inline]
    pub fn active(&self) -> bool { !self.now.empty() }
    /// The syllable being composed.
    #[inline]
    pub fn preedit(&self) -> &str { core::str::from_utf8(&self.preedit[..self.preedit_len]).unwrap_or("") }
    #[inline]
    pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }

    #[inline]
    fn encode_bmp3(c: char) -> [u8; 3] {
        let u = c as u32;
        [
            0xE0 | ((u >> 12) as u8),
            0x80 | (((u >> 6) & 0x3F) as u8),
            0x80 | ((u & 0x3F) as u8),
        ]
    }
    #[inline]
    fn refresh(&mut self) {
        if let Some(c) = self.now.text() {
            let b = Self::encode_bmp3(c);
            self.preedit[0] = b[0];
            self.preedit[1] = b[1];
            self.preedit[2] = b[2];
            self.preedit_len = 3;
        } else {
            self.preedit_len = 0;
        }
    }
    #[inline]
    fn push_commit(&mut self, c: char) {
        if self.commit_len + 3 <= self.commit.len() {
            let b = Self::encode_bmp3(c);
            self.commit[self.commit_len] = b[0];
            self.commit[self.commit_len + 1] = b[1];
            self.commit[self.commit_len + 2] = b[2];
            self.commit_len += 3;
        }
    }
    /// Commits the current syllable and starts `next`.
    fn flush(&mut self, next: Syllable) {
        if let Some(c) = self.now.text() { self.push_commit(c); }
        self.now = next;
        self.depth = 0;
    }
    fn remember(&mut self) {
        if self.depth < HISTORY { self.back[self.depth] = self.now; self.depth += 1; }
    }

    fn add(&mut self, j: char) -> Outcome {
        let s = self.now;
        if is_vowel(j) {
            match (s.initial, s.vowel, s.last) {
                (_, None, _) => { self.remember(); self.now.vowel = Some(j); }
                (_, Some(v), None) => match join_vowel(v, j) {
                    Some(d) => { self.remember(); self.now.vowel = Some(d); }
                    None => self.flush(Syllable { vowel: Some(j), ..Default::default() }),
                },
                (Some(_), Some(_), Some(t)) => {
                    // The final consonant starts the next syllable.
                    let (stay, moved) = match split_final(t) { Some((a, b)) => (Some(a), b), None => (None, t) };
                    self.now.last = stay;
                    self.flush(Syllable { initial: Some(moved), vowel: Some(j), last: None });
                    self.back[0] = Syllable { initial: Some(moved), ..Default::default() };
                    self.depth = 1;
                }
                (None, Some(_), Some(_)) => self.flush(Syllable { vowel: Some(j), ..Default::default() }),
            }
        } else {
            match (s.initial, s.vowel, s.last) {
                (None, None, _) => { self.remember(); self.now.initial = Some(j); }
                (Some(_), None, _) | (None, Some(_), _) => self.flush(Syllable { initial: Some(j), ..Default::default() }),
                (Some(_), Some(_), None) if final_idx(j) != 0 => { self.remember(); self.now.last = Some(j); }
                (Some(_), Some(_), None) => self.flush(Syllable { initial: Some(j), ..Default::default() }),
                (Some(_), Some(_), Some(t)) => match join_final(t, j) {
                    Some(d) => { self.remember(); self.now.last = Some(d); }
                    None => self.flush(Syllable { initial: Some(j), ..Default::default() }),
                },
            }
        }
        self.refresh();
        if self.commit_len > 0 { Outcome::Commit } else { Outcome::Changed }
    }

    /// A letter key (`a`-`z`, with Shift for the doubled consonants and ㅒ ㅖ).
    #[inline]
    pub fn letter(&mut self, letter: u8, shift: bool) -> Outcome {
        self.commit_len = 0;
        match jamo(letter, shift) { Some(j) => self.add(j), None => self.other() }
    }
    #[inline]
    pub fn backspace(&mut self) -> Outcome {
        self.commit_len = 0;
        if !self.active() { return Outcome::Pass; }
        self.now = if self.depth > 0 { self.depth -= 1; self.back[self.depth] } else { Syllable::default() };
        self.refresh();
        Outcome::Changed
    }
    /// Any other key (Space, Enter, digits, punctuation, Escape): commits the
    /// syllable, then the key does what it always does.
    #[inline]
    pub fn other(&mut self) -> Outcome {
        self.commit_len = 0;
        if !self.active() { return Outcome::Pass; }
        self.flush(Syllable::default());
        self.refresh();
        Outcome::CommitAndPass
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::string::String;

    /// Types `keys` (uppercase = Shift) and returns everything committed plus the pre-edit.
    fn typed(keys: &str) -> String {
        let mut h = Hangul::new();
        let mut out = String::new();
        for k in keys.bytes() {
            let r = if k == b' ' { h.other() } else if k == b'<' { h.backspace() } else { h.letter(k, k.is_ascii_uppercase()) };
            if matches!(r, Outcome::Commit | Outcome::CommitAndPass) { out.push_str(h.committed()); }
            if k == b' ' && r == Outcome::CommitAndPass || k == b' ' && r == Outcome::Pass { out.push(' '); }
        }
        out.push_str(h.preedit());
        out
    }

    #[test]
    fn words() {
        assert_eq!(typed("gksrmf"), "한글");
        assert_eq!(typed("dkssudgktpdy"), "안녕하세요");
        assert_eq!(typed("tkfkdgo"), "사랑해");
        assert_eq!(typed("dlfrdj"), "읽어");
        assert_eq!(typed("dlfrj"), "일거", "a double final splits before a vowel");
        assert_eq!(typed("rhkwp"), "과제", "ㅗ+ㅏ joins to ㅘ");
        assert_eq!(typed("Rk"), "까", "Shift doubles");
        assert_eq!(typed("gksrnr djwl"), "한국 어지");
    }

    #[test]
    fn lone_jamo_and_backspace() {
        assert_eq!(typed("rr"), "ㄱㄱ");
        assert_eq!(typed("k"), "ㅏ");
        assert_eq!(typed("gks<"), "하");
        assert_eq!(typed("gks<<"), "ㅎ");
        assert_eq!(typed("gks<<<"), "");
        let mut h = Hangul::new();
        assert_eq!(h.backspace(), Outcome::Pass, "nothing composing: Backspace is the program's");
        assert_eq!(h.other(), Outcome::Pass);
    }
}
