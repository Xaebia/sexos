// SPDX-License-Identifier: GPL-3.0-only
//! Text editing for SexOS programs, apart from any window: a document buffer whose every
//! change goes through an undo tree, find and replace, and syntax colouring for the
//! languages people edit most (Rust, C, JavaScript, Markdown, TOML). Jot draws it; the
//! host tests prove it.
#![no_std]
extern crate alloc;

pub mod editor;
pub mod encoding;
pub mod find;
pub mod markdown;
pub mod session;
pub mod wrap;
pub mod highlight;
pub mod undo;

use alloc::vec::Vec;
use undo::{Edit, UndoTree};

const SWAR_LO: u64 = 0x0101_0101_0101_0101;
const SWAR_LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const SWAR_HI: u64 = 0x8080_8080_8080_8080;
const SWAR_NL: u64 = (b'\n' as u64) * SWAR_LO;

/// Carry-free SWAR zero-byte detector: sets bit 7 (`0x80`) of lane `k` iff byte `k` of `x` is 0.
/// Because `(b & 0x7F) + 0x7F <= 0xFE`, no lane can ever carry into the next byte (zero false positives).
#[inline(always)]
fn swar_zero_bytes(x: u64) -> u64 {
    !(((x & SWAR_LOW7) + SWAR_LOW7) | x) & SWAR_HI
}

#[inline(always)]
fn drain_nl_mask(mut mask: u64, base: usize, out: &mut Vec<usize>) {
    while mask != 0 {
        let off = (mask.trailing_zeros() >> 3) as usize;
        out.push(base + off);
        mask &= mask - 1;
    }
}

/// Scans `bytes` for every `b'\n'` using 32-byte unrolled carry-free SWAR (4x 8-byte words)
/// and pushes `base + idx` into `out` in strictly ascending order.
fn push_newlines_swar(bytes: &[u8], base: usize, out: &mut Vec<usize>) {
    let mut i = 0;
    let len = bytes.len();
    while i + 32 <= len {
        let w0 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(bytes[i + 16..i + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(bytes[i + 24..i + 32].try_into().unwrap());
        let m0 = swar_zero_bytes(w0 ^ SWAR_NL);
        let m1 = swar_zero_bytes(w1 ^ SWAR_NL);
        let m2 = swar_zero_bytes(w2 ^ SWAR_NL);
        let m3 = swar_zero_bytes(w3 ^ SWAR_NL);
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 { drain_nl_mask(m0, base + i, out); }
            if m1 != 0 { drain_nl_mask(m1, base + i + 8, out); }
            if m2 != 0 { drain_nl_mask(m2, base + i + 16, out); }
            if m3 != 0 { drain_nl_mask(m3, base + i + 24, out); }
        }
        i += 32;
    }
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let m = swar_zero_bytes(w ^ SWAR_NL);
        if m != 0 {
            drain_nl_mask(m, base + i, out);
        }
        i += 8;
    }
    while i < len {
        if bytes[i] == b'\n' {
            out.push(base + i);
        }
        i += 1;
    }
}

/// A document: UTF-8 bytes, a cursor and an optional selection anchor, all byte offsets
/// on character boundaries.
pub struct Doc {
    text: Vec<u8>,
    /// Authoritative sorted byte indices of every `b'\n'` in `text` (empty for single-line docs).
    /// Maintained incrementally by `apply_splice` on every mutation so it can never drift.
    newlines: Vec<usize>,
    pub cursor: usize,
    /// The other end of the selection, when there is one.
    pub anchor: Option<usize>,
    undo: UndoTree,
    /// The undo-tree node that matches what is on disk.
    saved_at: usize,
    /// The column Up and Down try to keep.
    want_col: Option<usize>,
    /// Changes to the text so far, counting undo and redo: a cheap "did it change?".
    edits: u64,
}

impl Doc {
    pub fn new(text: Vec<u8>) -> Doc {
        let mut newlines = Vec::new();
        push_newlines_swar(&text, 0, &mut newlines);
        Doc { text, newlines, cursor: 0, anchor: None, undo: UndoTree::new(), saved_at: 0, want_col: None, edits: 0 }
    }
    pub fn text(&self) -> &[u8] { &self.text }
    pub fn text_str(&self) -> &str { core::str::from_utf8(&self.text).unwrap_or("") }
    pub fn len(&self) -> usize { self.text.len() }
    pub fn is_empty(&self) -> bool { self.text.is_empty() }
    /// Changed since the last [`Doc::mark_saved`] (undoing back to it counts as unchanged).
    pub fn modified(&self) -> bool { self.undo.current() != self.saved_at }
    pub fn mark_saved(&mut self) { self.saved_at = self.undo.current(); }
    pub fn undo_tree(&self) -> &UndoTree { &self.undo }
    /// Grows with every change to the text, by any path (typing, replace, undo, redo).
    pub fn edits(&self) -> u64 { self.edits }

    /// Single authoritative mutation path for `self.text` + `self.newlines`.
    fn apply_splice(&mut self, from: usize, to: usize, with: &[u8]) {
        let old_len = to - from;
        let new_len = with.len();

        // Fast O(1) append when inserting at end of buffer.
        if from == to && from == self.text.len() {
            self.text.extend_from_slice(with);
        } else {
            self.text.splice(from..to, with.iter().copied());
        }

        // Locate newline indices falling inside `from..to`.
        // Fast O(1) path when editing on or past the last line.
        let (lo, hi) = if self.newlines.last().is_none_or(|&last| last < from) {
            let n = self.newlines.len();
            (n, n)
        } else {
            let lo = self.newlines.partition_point(|&nl| nl < from);
            let hi = if from == to {
                lo
            } else {
                lo + self.newlines[lo..].partition_point(|&nl| nl < to)
            };
            (lo, hi)
        };

        // Small edits (<= 32 bytes, covering all typing, Enter+indent, backspace/delete):
        // scan into a stack buffer with zero temporary heap allocation.
        if new_len <= 32 {
            let mut stack = [0usize; 32];
            let mut count = 0usize;
            for (idx, &b) in with.iter().enumerate() {
                if b == b'\n' {
                    stack[count] = from + idx;
                    count += 1;
                }
            }
            self.patch_newlines(lo, hi, old_len, new_len, &stack[..count]);
        } else {
            let mut inserted = Vec::new();
            push_newlines_swar(with, from, &mut inserted);
            self.patch_newlines(lo, hi, old_len, new_len, &inserted);
        }
        debug_assert!(self.newlines.len() <= self.text.len());
    }

    fn patch_newlines(&mut self, lo: usize, hi: usize, old_len: usize, new_len: usize, inserted: &[usize]) {
        if new_len > old_len {
            let add = new_len - old_len;
            for nl in &mut self.newlines[hi..] {
                *nl += add;
            }
        } else if old_len > new_len {
            let sub = old_len - new_len;
            for nl in &mut self.newlines[hi..] {
                *nl -= sub;
            }
        }

        let removed_count = hi - lo;
        if removed_count == inserted.len() {
            self.newlines[lo..hi].copy_from_slice(inserted);
        } else {
            self.newlines.splice(lo..hi, inserted.iter().copied());
        }
    }

    // ---- Lines ----

    #[inline]
    pub fn line_start(&self, at: usize) -> usize {
        let line = self.line_of(at);
        if line == 0 { 0 } else { self.newlines[line - 1] + 1 }
    }
    #[inline]
    pub fn line_end(&self, at: usize) -> usize {
        let line = self.line_of(at);
        self.newlines.get(line).copied().unwrap_or(self.text.len())
    }
    /// Zero-based line number of a byte offset.
    #[inline]
    pub fn line_of(&self, at: usize) -> usize {
        let clamped = at.min(self.text.len());
        self.newlines.partition_point(|&nl| nl < clamped)
    }
    #[inline]
    pub fn line_count(&self) -> usize { self.newlines.len() + 1 }
    /// Byte offset where line `n` starts (the end of the text past the last line).
    #[inline]
    pub fn offset_of_line(&self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            self.newlines.get(n - 1).map_or(self.text.len(), |&nl| nl + 1)
        }
    }
    /// Characters from the line start to `at`.
    pub fn column(&self, at: usize) -> usize {
        let clamped = at.min(self.text.len());
        chars(&self.text[self.line_start(clamped)..clamped])
    }
    fn at_column(&self, start: usize, col: usize) -> usize {
        let end = self.line_end(start);
        let mut at = start;
        for _ in 0..col { if at >= end { break; } at = next_char(&self.text, at); }
        at
    }

    // ---- Selection ----

    pub fn selection(&self) -> Option<(usize, usize)> {
        let len = self.text.len();
        let a = self.anchor?.min(len);
        let c = self.cursor.min(len);
        (a != c).then(|| (a.min(c), a.max(c)))
    }
    pub fn selected(&self) -> &[u8] { self.selection().map_or(&[][..], |(a, b)| &self.text[a..b]) }
    pub fn select_all(&mut self) { self.anchor = Some(0); self.cursor = self.text.len(); }
    pub fn select(&mut self, from: usize, to: usize) { self.anchor = Some(from.min(self.text.len())); self.cursor = to.min(self.text.len()); }
    pub fn word_bounds_at(&self, at: usize) -> (usize, usize) { word_bounds_in(&self.text, at) }
    pub fn line_bounds_at(&self, at: usize) -> (usize, usize) {
        let clamped = floor_char(&self.text, at.min(self.text.len()));
        let line = self.line_of(clamped);
        let start = if line == 0 { 0 } else { self.newlines[line - 1] + 1 };
        let end = self.newlines.get(line).copied().unwrap_or(self.text.len());
        (start, end)
    }
    pub fn select_word_at(&mut self, at: usize) {
        let (a, b) = self.word_bounds_at(at);
        self.select(a, b);
    }
    pub fn select_line_at(&mut self, at: usize) {
        let (a, b) = self.line_bounds_at(at);
        self.select(a, b);
    }
    pub fn click_at(&mut self, at: usize, extend: bool) {
        let cur = self.cursor.min(self.text.len());
        let pos = floor_char(&self.text, at.min(self.text.len()));
        if extend {
            self.anchor.get_or_insert(cur);
        } else {
            self.anchor = None;
        }
        self.cursor = pos;
        self.want_col = None;
    }
    pub fn drag_to(&mut self, at: usize) {
        let cur = self.cursor.min(self.text.len());
        self.anchor.get_or_insert(cur);
        self.cursor = floor_char(&self.text, at.min(self.text.len()));
        self.want_col = None;
    }

    // ---- Moving ----

    /// Moves the cursor; `extend` keeps (or starts) the selection, as Shift does.
    pub fn move_to(&mut self, motion: Motion, extend: bool) {
        let cur = self.cursor.min(self.text.len());
        if extend { self.anchor.get_or_insert(cur); } else if let Some((a, b)) = self.selection() {
            // Left or Right on a selection lands on its edge, like every editor.
            self.anchor = None;
            match motion { Motion::Left => { self.cursor = a; return; } Motion::Right => { self.cursor = b; return; } _ => {} }
        } else { self.anchor = None; }
        let keep_col = matches!(motion, Motion::Up | Motion::Down | Motion::PageUp(_) | Motion::PageDown(_));
        let col = if keep_col { *self.want_col.get_or_insert(self.column(cur)) } else { 0 };
        self.cursor = match motion {
            Motion::Left => prev_char(&self.text, cur),
            Motion::Right => next_char(&self.text, cur),
            Motion::WordLeft => word_left(&self.text, cur),
            Motion::WordRight => word_right(&self.text, cur),
            Motion::Home => {
                // Home goes to the first non-blank, then to the very start.
                let line = self.line_of(cur);
                let start = if line == 0 { 0 } else { self.newlines[line - 1] + 1 };
                let end = self.newlines.get(line).copied().unwrap_or(self.text.len());
                let indent = start + self.text[start..end].iter().take_while(|b| **b == b' ' || **b == b'\t').count();
                if cur == indent { start } else { indent }
            }
            Motion::End => self.line_end(cur),
            Motion::LineStart => self.line_start(cur),
            Motion::LineEnd => self.line_end(cur),
            Motion::Up | Motion::PageUp(_) => {
                let n = if let Motion::PageUp(n) = motion { n.max(1) } else { 1 };
                let line = self.line_of(cur);
                if line == 0 { 0 } else { self.at_column(self.offset_of_line(line.saturating_sub(n)), col) }
            }
            Motion::Down | Motion::PageDown(_) => {
                let n = if let Motion::PageDown(n) = motion { n.max(1) } else { 1 };
                let line = self.line_of(cur);
                if line + 1 >= self.line_count() { self.text.len() } else { self.at_column(self.offset_of_line(line.saturating_add(n).min(self.line_count() - 1)), col) }
            }
            Motion::Start => 0,
            Motion::End_ => self.text.len(),
            Motion::To(at) => floor_char(&self.text, at.min(self.text.len())),
        };
        if !keep_col { self.want_col = None; }
    }

    // ---- Changing ----

    /// Replaces `from..to` with `with`, as one undoable step (merged with the step before
    /// when it continues the same typing).
    pub fn replace(&mut self, from: usize, to: usize, with: &[u8]) {
        let len = self.text.len();
        let from = from.min(len);
        let to = to.clamp(from, len);
        let removed = self.text[from..to].to_vec();
        self.apply_splice(from, to, with);
        self.edits += 1;
        self.undo.record(Edit { at: from, removed, inserted: with.to_vec(), cursor_before: self.cursor.min(len) });
        self.cursor = from + with.len();
        self.anchor = None;
        self.want_col = None;
    }
    /// Typing: replaces the selection, if any, with `s`.
    pub fn insert(&mut self, s: &[u8]) {
        let c = self.cursor.min(self.text.len());
        let (a, b) = self.selection().unwrap_or((c, c));
        self.replace(a, b, s);
    }
    /// Enter: a newline keeping the current line's indentation.
    pub fn newline(&mut self) {
        let c = self.cursor.min(self.text.len());
        let start = self.line_start(c);
        let indent: Vec<u8> = self.text[start..c].iter().copied().take_while(|b| *b == b' ' || *b == b'\t').collect();
        let mut s = alloc::vec![b'\n'];
        s.extend_from_slice(&indent);
        self.insert(&s);
        self.undo.seal();
    }
    pub fn backspace(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        if c == 0 { return; }
        let p = prev_char(&self.text, c);
        self.replace(p, c, b"");
    }
    pub fn delete(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        if c >= self.text.len() { return; }
        let n = next_char(&self.text, c);
        self.replace(c, n, b"");
        self.cursor = c;
    }
    pub fn delete_word_back(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        let w = word_left(&self.text, c);
        if w < c { self.replace(w, c, b""); self.undo.seal(); }
    }
    pub fn delete_word_forward(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        let w = word_right(&self.text, c);
        if w > c { self.replace(c, w, b""); self.cursor = c; self.undo.seal(); }
    }
    pub fn delete_to_line_start(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        let start = self.line_start(c);
        if start < c { self.replace(start, c, b""); self.undo.seal(); }
    }
    pub fn delete_to_line_end(&mut self) {
        if let Some((a, b)) = self.selection() { self.replace(a, b, b""); return; }
        let c = self.cursor.min(self.text.len());
        let end = self.line_end(c);
        if end > c { self.replace(c, end, b""); self.cursor = c; self.undo.seal(); }
    }
    /// Cut: the selection removed, its bytes returned.
    pub fn cut(&mut self) -> Vec<u8> {
        let Some((a, b)) = self.selection() else { return Vec::new() };
        let out = self.text[a..b].to_vec();
        self.replace(a, b, b"");
        self.undo.seal();
        out
    }
    /// Ends the current undo step, so the next change starts a new one.
    pub fn seal(&mut self) { self.undo.seal(); }

    /// Steps back one change. False if there was none.
    pub fn undo(&mut self) -> bool {
        let Some(e) = self.undo.undo() else { return false };
        self.apply_splice(e.at, e.at + e.inserted.len(), &e.removed);
        self.edits += 1;
        self.cursor = floor_char(&self.text, e.cursor_before.min(self.text.len()));
        self.anchor = None;
        self.want_col = None;
        true
    }
    /// Steps forward again, along the most recent branch.
    pub fn redo(&mut self) -> bool {
        let Some(e) = self.undo.redo() else { return false };
        self.apply_splice(e.at, e.at + e.removed.len(), &e.inserted);
        self.edits += 1;
        self.cursor = floor_char(&self.text, (e.at + e.inserted.len()).min(self.text.len()));
        self.anchor = None;
        self.want_col = None;
        true
    }
    /// Moves to the other branch at this point of the tree (after an undo), as `g-`/`g+`.
    pub fn switch_branch(&mut self) -> bool { self.undo.switch_branch() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion { Left, Right, WordLeft, WordRight, Up, Down, Home, End, LineStart, LineEnd, PageUp(usize), PageDown(usize), Start, End_, To(usize) }

/// FNV-1a, for checksums and save markers.
pub fn fnv(bytes: &[u8]) -> u64 { bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3)) }
pub fn chars(s: &[u8]) -> usize { s.iter().filter(|b| (**b & 0xC0) != 0x80).count() }
pub fn next_char(s: &[u8], at: usize) -> usize {
    if at >= s.len() { return s.len(); }
    let mut i = at + 1;
    while i < s.len() && (s[i] & 0xC0) == 0x80 { i += 1; }
    i
}
pub fn prev_char(s: &[u8], at: usize) -> usize {
    let at = at.min(s.len());
    if at == 0 { return 0; }
    let mut i = at - 1;
    while i > 0 && (s[i] & 0xC0) == 0x80 { i -= 1; }
    i
}
pub(crate) fn floor_char(s: &[u8], mut at: usize) -> usize { while at > 0 && at < s.len() && (s[at] & 0xC0) == 0x80 { at -= 1; } at }
fn is_word(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80 }
fn word_left(s: &[u8], at: usize) -> usize {
    let mut at = floor_char(s, at.min(s.len()));
    while at > 0 && !is_word(s[at - 1]) { at -= 1; }
    while at > 0 && is_word(s[at - 1]) { at -= 1; }
    at
}
fn word_right(s: &[u8], at: usize) -> usize {
    let mut at = floor_char(s, at.min(s.len()));
    while at < s.len() && !is_word(s[at]) { at += 1; }
    while at < s.len() && is_word(s[at]) { at += 1; }
    at
}
fn is_apostrophe_between_words(s: &[u8], idx: usize) -> bool {
    idx > 0 && idx + 1 < s.len() && s[idx] == b'\'' && is_word(s[idx - 1]) && is_word(s[idx + 1])
}
fn word_bounds_in(s: &[u8], raw_at: usize) -> (usize, usize) {
    if s.is_empty() { return (0, 0); }
    let mut probe = floor_char(s, raw_at.min(s.len()));
    if probe == s.len() { probe = prev_char(s, s.len()); }
    if is_word(s[probe]) || is_apostrophe_between_words(s, probe) {
        let mut start = probe;
        while start > 0 {
            let p = prev_char(s, start);
            if is_word(s[p]) || is_apostrophe_between_words(s, p) { start = p; } else { break; }
        }
        let mut end = next_char(s, probe);
        while end < s.len() {
            if is_word(s[end]) || is_apostrophe_between_words(s, end) { end = next_char(s, end); } else { break; }
        }
        (start, end)
    } else if s[probe] == b' ' || s[probe] == b'\t' {
        let mut start = probe;
        while start > 0 && matches!(s[start - 1], b' ' | b'\t') { start -= 1; }
        let mut end = probe + 1;
        while end < s.len() && matches!(s[end], b' ' | b'\t') { end += 1; }
        (start, end)
    } else {
        (probe, next_char(s, probe))
    }
}

#[cfg(test)]
mod tests;
