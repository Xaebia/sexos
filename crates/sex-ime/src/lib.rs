// SPDX-License-Identifier: GPL-3.0-only
//! Input methods: letters typed become a pre-edit string, the method offers
//! candidates for it, and choosing one commits text to the program.
//!
//! [`Pinyin`]: Mandarin by Pinyin. `nihao` offers 你好; Space takes the first
//! candidate, 1-9 take another, `-`/`=` page through them, Enter commits the
//! letters as typed, Escape drops them, Backspace takes one back. A syllable
//! string with no word for all of it offers words for its first syllables and
//! keeps the rest in the pre-edit.
//!
//! [`hangul::Hangul`]: Korean by the 2-set keyboard. [`telex::Telex`]: Vietnamese
//! by Telex.
//!
//! No allocation and no IPC: Shell owns one of each and feeds it keys.
#![no_std]

mod dict;
pub mod hangul;
pub mod japanese;
pub mod syllables;
pub mod telex;

pub use dict::lookup;
pub use japanese::Japanese;

/// Letters a pre-edit may hold.
pub const PREEDIT_MAX: usize = 48;
/// Candidates shown at once.
pub const PAGE: usize = 9;
/// Bytes a commit may hold (a word of up to eight characters, or the letters).
pub const COMMIT_MAX: usize = 64;

/// A key as the input method sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input { Letter(u8), Digit(u8), Space, Enter, Backspace, Escape, PrevPage, NextPage, Other }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Not the method's: the program gets the key as usual.
    Pass,
    /// The method took the key; the pre-edit or candidates changed.
    Changed,
    /// The method took the key and commits this text (see [`Pinyin::committed`]).
    Commit,
}

/// Preedit underline state for an active IME composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreeditUnderline<'a> {
    pub text: &'a str,
    /// Byte range inside `text` that should be underlined.
    pub underline_start: usize,
    pub underline_end: usize,
    /// End byte offset of converted/kana portion before raw pending keystrokes.
    pub confirmed_end: usize,
}

/// Fixed-capacity candidate popup slice for a single page (no allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandidatePopup {
    buf: [[u8; 48]; PAGE],
    lens: [u8; PAGE],
    pub count: usize,
    pub page: usize,
    pub selected: usize,
    pub total: usize,
    pub has_prev: bool,
    pub has_next: bool,
}

impl CandidatePopup {
    pub const fn empty(page: usize, selected: usize) -> Self {
        Self {
            buf: [[0; 48]; PAGE],
            lens: [0; PAGE],
            count: 0,
            page,
            selected,
            total: 0,
            has_prev: false,
            has_next: false,
        }
    }

    pub fn push(&mut self, word: &str) {
        if self.count >= PAGE {
            return;
        }
        let n = word.len().min(48);
        self.buf[self.count][..n].copy_from_slice(&word.as_bytes()[..n]);
        self.lens[self.count] = n as u8;
        self.count += 1;
    }

    pub fn get(&self, idx: usize) -> Option<&str> {
        if idx >= self.count {
            return None;
        }
        core::str::from_utf8(&self.buf[idx][..self.lens[idx] as usize]).ok()
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.count).filter_map(move |i| self.get(i))
    }
}

pub struct Pinyin {
    preedit: [u8; PREEDIT_MAX],
    len: usize,
    page: usize,
    commit: [u8; COMMIT_MAX],
    commit_len: usize,
}

impl Pinyin {
    pub const fn new() -> Self { Self { preedit: [0; PREEDIT_MAX], len: 0, page: 0, commit: [0; COMMIT_MAX], commit_len: 0 } }
    pub fn preedit(&self) -> &str { core::str::from_utf8(&self.preedit[..self.len]).unwrap_or("") }
    pub fn active(&self) -> bool { self.len != 0 }
    pub fn committed(&self) -> &str { core::str::from_utf8(&self.commit[..self.commit_len]).unwrap_or("") }
    pub fn page(&self) -> usize { self.page }

    pub fn preedit_underline(&self) -> PreeditUnderline<'_> {
        PreeditUnderline {
            text: self.preedit(),
            underline_start: 0,
            underline_end: self.len,
            confirmed_end: 0,
        }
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

    /// The dictionary entry the candidates come from: the longest run of leading
    /// syllables (at most two) that has words, and how many letters it covers.
    fn entry(&self) -> Option<(&'static str, usize)> {
        let mut ends = [0usize; PREEDIT_MAX];
        let n = syllables::split(self.preedit(), &mut ends);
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
            if let Some(words) = lookup(core::str::from_utf8(&key[..k]).ok()?) { return Some((words, ends[take - 1])); }
        }
        None
    }

    /// The candidates on the current page, in order (up to [`PAGE`]).
    pub fn candidates(&self) -> impl Iterator<Item = &'static str> {
        let words = self.entry().map_or("", |e| e.0);
        words.split(' ').filter(|w| !w.is_empty()).skip(self.page * PAGE).take(PAGE)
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
            // While composing, other keys wait (as in other input methods).
            _ => Outcome::Changed,
        }
    }
}

impl Default for Pinyin { fn default() -> Self { Self::new() } }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_commit_truncates_on_utf8_char_boundary() {
        let mut p = Pinyin::new();
        let long_cjk = "你".repeat(30); // 90 bytes > COMMIT_MAX (64)
        p.set_commit(&long_cjk);
        assert!(p.committed().len() <= COMMIT_MAX);
        assert_eq!(p.committed().len(), 63); // 21 whole 3-byte chars, never empty
        assert!(p.committed().chars().all(|c| c == '你'));
    }
}
